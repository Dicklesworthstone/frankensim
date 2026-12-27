//! Deterministic, safe-Rust rigid-body and articulated dynamics.
//!
//! The legacy single-body lane owns smooth unconstrained motion. The
//! [`articulated`] lane adds validated spatial inertia, scalar joint models,
//! Lie-group forward kinematics, recursive Newton-Euler inverse dynamics, and
//! linear-time Featherstone articulated-body forward dynamics over the
//! canonical `fs-ga` geometry types. The [`robot_models`] catalog provides
//! provenance-bound builders for selected physical robot trees without adding
//! another pose or spatial-vector representation. Contact, impacts, loop
//! constraints, and free-floating-base equilibrium remain owned by their
//! dedicated lanes.
//!
//! The fixed-step integrator uses a deterministic midpoint update: translation
//! under a piecewise-constant world force, an implicit body-momentum midpoint,
//! and a matching Cayley attitude update. Torque-free asymmetric rotation keeps
//! kinetic energy and world angular momentum to solve tolerance and roundoff.
//! Constant-axis spin retains the exact exponential. This is not a claim of
//! variational, contact, or constraint preservation.

#![deny(unsafe_code)]
#![warn(missing_docs)]

/// Joint generalized fluid added-mass assembly for hinged and articulated rigid bodies.
pub mod added_mass;
/// Offline cross-term added-mass extraction panel.
pub mod added_mass_panel;
pub mod articulated;
pub mod articulated_contacts;
pub mod articulated_impact;
/// Full-inertia rigid assembly, separation, and inelastic latching.
pub mod assembly;
/// Atomic fixed-step composition of declared multi-channel mechanical wrenches.
pub mod channel_mechanics;
/// Typed multi-channel mechanical composition declarations and exactly-once energy receipts.
pub mod channel_ports;
/// Replay-to-native cinematic trajectory export and content-addressed manifest.
pub mod cinematic_export;
pub mod component;
/// Confined compression and interface shear of compressible ground under a lugged drum.
pub mod compressible_ground;
/// Crossover-class human-in-the-loop neuromuscular/remanent pilot controller.
pub mod crossover_pilot;
pub mod daimler;
pub mod davinci;
/// Bounded dynamic unilateral-contact rigid-disc solver over FRep geometry and tribology.
pub mod disc_contact;
/// Coupled normal/Coulomb events on native rigid-body momenta.
pub mod frictional_impact;
pub mod goddard;
/// Conservative uniform and spatial gravity on the native rigid-body state.
/// Type-adapter seam between `fs-mbd` rigid-body state and `fs-geom` frames.
pub mod geom_adapter;
pub mod gravity;
pub mod howe;
/// Commercial kitchen multi-agent crew, `20.5" x 26"` speed-rack & dynamic door-swing spatial-contact flow (`KM6.4`).
pub mod kitchen_flow;
/// Anthropometric 3D commercial kitchen staff whole-body IK, two-handed tool-grasp manipulation,
/// bidirectional physics coupling, zero-collision locomotion & `fldt.catering.sim_replay.v2` (`KM10.6`).
pub mod kitchen_human;
/// Exact held linear drag, spherical spin decay and integrated source work.
/// Unilateral launch-rail constraint with force-based release.
pub mod launch_rail;
pub mod linear_drag;
/// Rigid multibody core: PGA canonicalization, certified inertia, Krawczyk enclosures, and 3 integrator lanes.
pub mod mbd_core;
/// Shared `Arc<ArticulatedModel>` and per-world mutable `ArticulatedData`.
pub mod model_data;
/// Persistent Moreau--Jean Signorini--Coulomb contact stepper with witness migration.
pub mod moreau_jean;
/// Coordinate and admission adapter for finite-patch normal contact laws.
pub mod normal_contact;
pub mod otis;
pub mod otto;
/// Partitioned integrator, time-scale certificates, and articulated contact/impact/stops.
pub mod partitioned;
/// Finite-patch contact kinematics, curvature metadata, and surface-order creepage.
pub mod patch_kinematics;
/// Deterministic multi-cue perceptual sensor/delay model over rigid-body motion.
pub mod pilot_perception;
pub mod planar_drive;
/// Terrain heightfield grid and launch-rail clearance pre-launch support.
pub mod prelaunch;
/// Fixed-step 6-DOF Lie-group rigid-body spine and geared/passive rotor dynamics.
pub mod rigid_spine;
/// Full-inertia RATTLE projection for rigid material-point constraints.
pub mod rigid_rattle;
pub mod robot_models;
pub mod rocket;
/// Generic world-frame rolling and contour-loss contact wrench adapter over `fs-tribo`.
pub mod rolling_contact;
/// Ideal-conservative contact-constrained rolling-disc rigid-body baseline.
pub mod rolling_disc_baseline;
pub mod roomba;
/// Full-mass rotor-bearing spectra, forced response and momentum-aware trajectories.
pub mod rotordynamics;
pub mod salisbury;
/// A floor of reciprocating slats that walks a load off itself.
pub mod slat_floor;
/// Deterministic state ring buffer and record/replay ledger.
pub mod state_replay;
/// Finite-patch tangential partial-slip and smooth friction contact adapter.
pub mod tangential_contact;
/// Three-stage robotics sensors, lazy `rne_post_constraint`, and `ContactSensor`.
pub mod sensors;
/// World-held torques and forces at rotating material points.
pub mod spatial_loads;
/// Complete finite-mass sphere-pair flight, frictional impact, and recoil.
pub mod sphere_pair;
/// Ballistic sphere/plane impacts, sustained support, sliding, and rolling.
pub mod sphere_plane;
/// Canonical 15-bit `StateMask` (including `SLEEP`) and packed `extract_state`.
pub mod state_mask;
/// Coupled finite-patch friction on native rigid-body momenta.
pub mod tangential_friction;
/// Studio/RL telemetry, warning/timer ledgers, branching `SimHistory`, and `StepControl` pacemaker.
pub mod telemetry;
pub mod tri_wheel_cluster;
pub mod versatran;

mod point_motion;
pub use point_motion::{PreparedRigidPointMotion, RigidPointMotion};

mod kinetic_energy;
use kinetic_energy::MomentumWork;

mod verlet;
pub use verlet::VerletStage;

mod work;
pub use work::StepWorkDiagnostics;

use core::fmt;
use fs_math::dd::Dd;

/// A three-dimensional vector in an explicitly documented frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    /// x component.
    pub x: f64,
    /// y component.
    pub y: f64,
    /// z component.
    pub z: f64,
}

impl Vec3 {
    /// The zero vector.
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);

    /// Creates a vector.
    #[must_use]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    /// Returns whether every component is finite.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    /// Dot product.
    #[must_use]
    pub fn dot(self, other: Self) -> f64 {
        self.x
            .mul_add(other.x, self.y.mul_add(other.y, self.z * other.z))
    }

    /// Cross product, preserving the operand order.
    ///
    /// Both product roundoffs are retained. A one-sided FMA would turn
    /// `v cross v` into its product's rounding error and can erase a small
    /// moment between nearly parallel vectors. No collinearity tolerance or
    /// torque clamp is applied.
    #[must_use]
    pub fn cross(self, other: Self) -> Self {
        #[inline]
        fn difference_of_products(a: f64, b: f64, c: f64, d: f64) -> f64 {
            let ab = a * b;
            let cd = c * d;
            let difference = ab - cd;
            if !difference.is_finite() {
                // Preserve the original fused operation's range when its
                // first product alone overflows but its difference does not.
                return a.mul_add(b, -cd);
            }
            // Symmetric TwoProd tails preserve antisymmetry as well as exact
            // cancellation. Near parallelism, ab-cd is exact by Sterbenz's
            // lemma; the tails recover the otherwise lost physical moment.
            difference
                + (fs_math::eft::two_prod_tail(a, b, ab) - fs_math::eft::two_prod_tail(c, d, cd))
        }
        Self::new(
            difference_of_products(self.y, other.z, self.z, other.y),
            difference_of_products(self.z, other.x, self.x, other.z),
            difference_of_products(self.x, other.y, self.y, other.x),
        )
    }

    /// Squared Euclidean norm.
    #[must_use]
    pub fn norm_squared(self) -> f64 {
        self.dot(self)
    }

    fn stable_norm(self, field: &'static str) -> Result<f64, DynamicsError> {
        if !self.is_finite() {
            return Err(DynamicsError::NonFinite(field));
        }
        let scale = self.x.abs().max(self.y.abs()).max(self.z.abs());
        if scale == 0.0 {
            return Ok(0.0);
        }
        let scaled = Self::new(self.x / scale, self.y / scale, self.z / scale);
        let magnitude = scale * scaled.dot(scaled).sqrt();
        if !magnitude.is_finite() {
            return Err(DynamicsError::UnrepresentableMagnitude(field));
        }
        Ok(magnitude)
    }

    fn normalized(self, field: &'static str) -> Result<Self, DynamicsError> {
        if !self.is_finite() {
            return Err(DynamicsError::NonFinite(field));
        }
        let scale = self.x.abs().max(self.y.abs()).max(self.z.abs());
        if scale == 0.0 {
            return Err(DynamicsError::InvalidOrientation);
        }
        let scaled = Self::new(self.x / scale, self.y / scale, self.z / scale);
        let inverse_norm = scaled.dot(scaled).sqrt().recip();
        Ok(scaled.scale(inverse_norm))
    }

    /// Scalar multiplication.
    #[must_use]
    pub fn scale(self, scalar: f64) -> Self {
        Self::new(scalar * self.x, scalar * self.y, scalar * self.z)
    }

    /// Componentwise sum.
    #[must_use]
    pub fn add(self, other: Self) -> Self {
        Self::new(self.x + other.x, self.y + other.y, self.z + other.z)
    }

    /// Componentwise difference.
    #[must_use]
    pub fn sub(self, other: Self) -> Self {
        Self::new(self.x - other.x, self.y - other.y, self.z - other.z)
    }
}

/// An input or state error that prevents an admitted dynamics step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DynamicsError {
    /// A named scalar or vector contained a NaN or infinity.
    NonFinite(&'static str),
    /// Mass must be finite and strictly positive.
    InvalidMass,
    /// A principal moment must be finite and strictly positive.
    InvalidPrincipalInertia,
    /// The full body inertia is not a finite symmetric positive-definite form.
    InvalidInertiaTensor,
    /// Principal moments fail a rigid-body triangle inequality.
    InconsistentPrincipalInertia,
    /// A quaternion with zero or non-finite norm cannot define an orientation.
    InvalidOrientation,
    /// A finite vector's mathematical magnitude cannot be represented in `f64`.
    UnrepresentableMagnitude(&'static str),
    /// A direction used for an effective-mass query must be finite and nonzero.
    InvalidDirection,
    /// A directional effective-mass denominator must be finite and positive.
    InvalidEffectiveMass,
    /// This core admits center-of-mass reference frames only.
    UnsupportedReferenceOffset,
    /// A step duration must be finite and strictly positive.
    InvalidStepDuration,
    /// A per-second damping loss fraction must be finite and lie in `[0, 1]`.
    InvalidDampingFraction,
    /// The bounded implicit rotational solve did not converge; reduce the step.
    RotationalSolveFailed,
}

impl fmt::Display for DynamicsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite(field) => write!(formatter, "{field} must be finite"),
            Self::InvalidMass => formatter.write_str("mass must be finite and positive"),
            Self::InvalidPrincipalInertia => {
                formatter.write_str("each principal moment must be finite and positive")
            }
            Self::InvalidInertiaTensor => {
                formatter.write_str("body inertia must be finite, symmetric and positive definite")
            }
            Self::InconsistentPrincipalInertia => formatter
                .write_str("principal moments must satisfy rigid-body triangle inequalities"),
            Self::InvalidOrientation => {
                formatter.write_str("orientation must have a finite nonzero norm")
            }
            Self::UnrepresentableMagnitude(field) => {
                write!(formatter, "{field} magnitude is not representable as f64")
            }
            Self::InvalidDirection => formatter.write_str("direction must be finite and nonzero"),
            Self::InvalidEffectiveMass => {
                formatter.write_str("directional effective mass must be finite and positive")
            }
            Self::UnsupportedReferenceOffset => formatter
                .write_str("this rigid-body core requires a center-of-mass reference point"),
            Self::InvalidStepDuration => {
                formatter.write_str("step duration must be finite and positive")
            }
            Self::InvalidDampingFraction => formatter
                .write_str("damping loss fraction per second must be finite and lie in [0, 1]"),
            Self::RotationalSolveFailed => formatter.write_str(
                "implicit rotational midpoint did not converge; reduce the step duration",
            ),
        }
    }
}

impl std::error::Error for DynamicsError {}

/// A normalized quaternion mapping body-frame vectors into the world frame.
///
/// Its fields are private so an invalid orientation cannot enter a body state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnitQuaternion {
    w: f64,
    x: f64,
    y: f64,
    z: f64,
}

impl UnitQuaternion {
    /// The identity orientation.
    pub const IDENTITY: Self = Self {
        w: 1.0,
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    /// Normalizes and canonically signs a quaternion.
    ///
    /// The first nonzero component in `(w, x, y, z)` is always positive,
    /// providing a deterministic representative of the double cover.
    pub fn new(w: f64, x: f64, y: f64, z: f64) -> Result<Self, DynamicsError> {
        if !w.is_finite() || !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return Err(DynamicsError::InvalidOrientation);
        }
        let scale = w.abs().max(x.abs()).max(y.abs()).max(z.abs());
        if scale == 0.0 {
            return Err(DynamicsError::InvalidOrientation);
        }
        let scaled_w = w / scale;
        let scaled_x = x / scale;
        let scaled_y = y / scale;
        let scaled_z = z / scale;
        let inverse_norm = scaled_w
            .mul_add(
                scaled_w,
                scaled_x.mul_add(scaled_x, scaled_y.mul_add(scaled_y, scaled_z * scaled_z)),
            )
            .sqrt()
            .recip();
        Ok(Self::canonical(
            scaled_w * inverse_norm,
            scaled_x * inverse_norm,
            scaled_y * inverse_norm,
            scaled_z * inverse_norm,
        ))
    }

    /// Admits already-normalized, canonically signed components without
    /// changing any component bits.
    ///
    /// This constructor is intended for canonical transport and replay. It
    /// refuses appreciable norm drift and the negative representative of the
    /// quaternion double cover, but deliberately does not renormalize valid
    /// input: binary64 normalization is not bit-idempotent. General callers
    /// with arbitrary finite components should use [`Self::new`].
    pub fn from_canonical_components(components: [f64; 4]) -> Result<Self, DynamicsError> {
        let [w, x, y, z] = components;
        if components.iter().any(|component| !component.is_finite()) {
            return Err(DynamicsError::InvalidOrientation);
        }
        let scale = components
            .iter()
            .fold(0.0_f64, |maximum, component| maximum.max(component.abs()));
        if scale == 0.0 {
            return Err(DynamicsError::InvalidOrientation);
        }
        let scaled = components.map(|component| component / scale);
        let norm = scale
            * scaled[0]
                .mul_add(
                    scaled[0],
                    scaled[1].mul_add(
                        scaled[1],
                        scaled[2].mul_add(scaled[2], scaled[3] * scaled[3]),
                    ),
                )
                .sqrt();
        if !norm.is_finite() || (norm - 1.0).abs() > 64.0 * f64::EPSILON {
            return Err(DynamicsError::InvalidOrientation);
        }
        let canonical = Self::canonical(w, x, y, z);
        if canonical
            .components()
            .iter()
            .zip(components)
            .any(|(canonical, supplied)| canonical.to_bits() != supplied.to_bits())
        {
            return Err(DynamicsError::InvalidOrientation);
        }
        Ok(Self { w, x, y, z })
    }

    /// Builds an orientation from a body-frame axis and angle in radians.
    pub fn from_axis_angle(axis_body: Vec3, angle_radians: f64) -> Result<Self, DynamicsError> {
        if !axis_body.is_finite() || !angle_radians.is_finite() {
            return Err(DynamicsError::NonFinite("axis or angle"));
        }
        let axis = axis_body.normalized("axis_body")?;
        let half_angle = 0.5 * angle_radians;
        Self::new(
            half_angle.cos(),
            half_angle.sin() * axis.x,
            half_angle.sin() * axis.y,
            half_angle.sin() * axis.z,
        )
    }

    /// Returns quaternion components in `(w, x, y, z)` order.
    #[must_use]
    pub const fn components(self) -> [f64; 4] {
        [self.w, self.x, self.y, self.z]
    }

    /// Rotates a body-frame vector into the world frame.
    #[must_use]
    pub fn rotate_body_to_world(self, vector_body: Vec3) -> Vec3 {
        let vector_quaternion = Self {
            w: 0.0,
            x: vector_body.x,
            y: vector_body.y,
            z: vector_body.z,
        };
        let rotated = self.multiply(vector_quaternion).multiply(self.conjugate());
        Vec3::new(rotated.x, rotated.y, rotated.z)
    }

    /// Rotates a world-frame vector into the body frame.
    ///
    /// This is the inverse of [`Self::rotate_body_to_world`]. Callers that
    /// require input refusal should use a checked operation such as
    /// [`Pose::point_body_from_world`] or the rigid-body event APIs below.
    #[must_use]
    pub fn rotate_world_to_body(self, vector_world: Vec3) -> Vec3 {
        let vector_quaternion = Self {
            w: 0.0,
            x: vector_world.x,
            y: vector_world.y,
            z: vector_world.z,
        };
        let rotated = self.conjugate().multiply(vector_quaternion).multiply(self);
        Vec3::new(rotated.x, rotated.y, rotated.z)
    }

    /// Right-composes a body-frame rotation vector through the exponential map.
    #[must_use]
    pub fn right_exp(self, rotation_vector_body: Vec3) -> Result<Self, DynamicsError> {
        if !rotation_vector_body.is_finite() {
            return Err(DynamicsError::NonFinite("rotation_vector_body"));
        }
        let half = rotation_vector_body.scale(0.5);
        let theta = half.stable_norm("rotation_vector_body")?;
        let (cosine, sine_over_theta) = if theta < 1e-6 {
            let theta_squared = theta * theta;
            (
                1.0 - 0.5 * theta_squared + theta_squared * theta_squared / 24.0,
                1.0 - theta_squared / 6.0 + theta_squared * theta_squared / 120.0,
            )
        } else {
            (theta.cos(), theta.sin() / theta)
        };
        let step = Self {
            w: cosine,
            x: sine_over_theta * half.x,
            y: sine_over_theta * half.y,
            z: sine_over_theta * half.z,
        };
        let product = self.multiply(step);
        Self::new(product.w, product.x, product.y, product.z)
    }

    fn canonical(w: f64, x: f64, y: f64, z: f64) -> Self {
        let sign = if w < 0.0
            || (w == 0.0 && (x < 0.0 || (x == 0.0 && (y < 0.0 || (y == 0.0 && z < 0.0)))))
        {
            -1.0
        } else {
            1.0
        };
        Self {
            w: sign * w,
            x: sign * x,
            y: sign * y,
            z: sign * z,
        }
    }

    fn conjugate(self) -> Self {
        Self {
            w: self.w,
            x: -self.x,
            y: -self.y,
            z: -self.z,
        }
    }

    fn multiply(self, other: Self) -> Self {
        Self {
            w: self.w.mul_add(
                other.w,
                -(self.x * other.x) - self.y * other.y - self.z * other.z,
            ),
            x: self.w.mul_add(
                other.x,
                self.x
                    .mul_add(other.w, self.y.mul_add(other.z, -(self.z * other.y))),
            ),
            y: self.w.mul_add(
                other.y,
                self.y
                    .mul_add(other.w, self.z.mul_add(other.x, -(self.x * other.z))),
            ),
            z: self.w.mul_add(
                other.z,
                self.z
                    .mul_add(other.w, self.x.mul_add(other.y, -(self.y * other.x))),
            ),
        }
    }
}

/// The world position and body-to-world orientation of a body reference point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    /// Reference-point location in the world frame.
    position_world: Vec3,
    /// Body-to-world orientation.
    orientation: UnitQuaternion,
}

impl Pose {
    /// Constructs a center-of-mass pose from a finite world position and a
    /// previously validated body-to-world orientation.
    pub fn new(position_world: Vec3, orientation: UnitQuaternion) -> Result<Self, DynamicsError> {
        if !position_world.is_finite() {
            return Err(DynamicsError::NonFinite("pose.position_world"));
        }
        Ok(Self {
            position_world,
            orientation,
        })
    }

    /// The world-origin pose.
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            position_world: Vec3::ZERO,
            orientation: UnitQuaternion::IDENTITY,
        }
    }

    /// Returns the center-of-mass position in the world frame.
    #[must_use]
    pub const fn position_world(self) -> Vec3 {
        self.position_world
    }

    /// Returns the body-to-world orientation.
    #[must_use]
    pub const fn orientation(self) -> UnitQuaternion {
        self.orientation
    }

    /// Maps a centre-of-mass-relative body point into the world frame.
    pub fn point_world_from_body(self, point_body: Vec3) -> Result<Vec3, DynamicsError> {
        self.validate()?;
        if !point_body.is_finite() {
            return Err(DynamicsError::NonFinite("point_body"));
        }
        let point_world = self
            .position_world
            .add(self.orientation.rotate_body_to_world(point_body));
        if !point_world.is_finite() {
            return Err(DynamicsError::NonFinite("pose.point_world"));
        }
        Ok(point_world)
    }

    /// Maps a world point into centre-of-mass-relative body coordinates.
    pub fn point_body_from_world(self, point_world: Vec3) -> Result<Vec3, DynamicsError> {
        self.validate()?;
        if !point_world.is_finite() {
            return Err(DynamicsError::NonFinite("point_world"));
        }
        let point_body = self
            .orientation
            .rotate_world_to_body(point_world.sub(self.position_world));
        if !point_body.is_finite() {
            return Err(DynamicsError::NonFinite("pose.point_body"));
        }
        Ok(point_body)
    }

    fn validate(self) -> Result<(), DynamicsError> {
        if !self.position_world.is_finite() {
            return Err(DynamicsError::NonFinite("pose.position_world"));
        }
        Ok(())
    }
}

/// Validated mass and rotational inertia about the body-frame centre of mass.
///
/// Principal moments and their fixed body-frame orientation are prepared once.
/// Point mechanics, contact mobility and both rotation integrators retain the
/// full tensor without eigensolves or allocations in their stepping loops.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MassProperties {
    mass: f64,
    center_of_mass_body: Vec3,
    principal_inertia_body: Vec3,
    principal_to_body: UnitQuaternion,
}

impl MassProperties {
    /// Validates mass, center of mass, and principal moments.
    ///
    /// This foundation admits only a center-of-mass reference point, so
    /// `center_of_mass_body` must be exactly zero. Offset-reference spatial
    /// inertia is intentionally deferred rather than silently mishandled.
    pub fn new(
        mass: f64,
        center_of_mass_body: Vec3,
        principal_inertia_body: Vec3,
    ) -> Result<Self, DynamicsError> {
        if !mass.is_finite() || mass <= 0.0 {
            return Err(DynamicsError::InvalidMass);
        }
        if !center_of_mass_body.is_finite() {
            return Err(DynamicsError::NonFinite("center_of_mass_body"));
        }
        if center_of_mass_body != Vec3::ZERO {
            return Err(DynamicsError::UnsupportedReferenceOffset);
        }
        if !principal_inertia_body.is_finite()
            || principal_inertia_body.x <= 0.0
            || principal_inertia_body.y <= 0.0
            || principal_inertia_body.z <= 0.0
        {
            return Err(DynamicsError::InvalidPrincipalInertia);
        }
        let moments = principal_inertia_body;
        if moments.x > moments.y + moments.z
            || moments.y > moments.x + moments.z
            || moments.z > moments.x + moments.y
        {
            return Err(DynamicsError::InconsistentPrincipalInertia);
        }
        Ok(Self {
            mass,
            center_of_mass_body,
            principal_inertia_body,
            principal_to_body: UnitQuaternion::IDENTITY,
        })
    }

    /// Admit known principal moments in an arbitrary fixed body frame.
    ///
    /// `principal_to_body` maps principal components into the coordinates used
    /// by poses, contact arms, angular momenta and applied torques. It is fixed
    /// for the life of these properties; changing mass distributions need an
    /// explicit momentum-transfer model. No diagonalization is performed.
    pub fn from_principal_frame(
        mass: f64,
        center_of_mass_body: Vec3,
        principal_moments: Vec3,
        principal_to_body: UnitQuaternion,
    ) -> Result<Self, DynamicsError> {
        let mut properties = Self::new(mass, center_of_mass_body, principal_moments)?;
        properties.principal_to_body = principal_to_body;
        Ok(properties)
    }

    /// Admit a full centre-of-mass inertia tensor in the supplied body frame.
    ///
    /// The shared `fs-time` tensor owner performs one bounded principal-frame
    /// decomposition and checks its reconstruction. Rigid-body triangle
    /// inequalities are additionally required here. This is floating-point
    /// admission, not an interval certificate or a material-density inference.
    pub fn from_inertia_tensor(
        mass: f64,
        center_of_mass_body: Vec3,
        inertia_body: fs_ga::Mat3,
    ) -> Result<Self, DynamicsError> {
        let tensor = fs_time::lie::gyrostat::InertiaTensor3::new(inertia_body)
            .map_err(|_| DynamicsError::InvalidInertiaTensor)?;
        let moments = tensor.principal_moments();
        let principal_to_body = tensor.principal_to_body();
        let q = principal_to_body.as_quat();
        Self::from_principal_frame(
            mass,
            center_of_mass_body,
            Vec3::new(moments.x, moments.y, moments.z),
            UnitQuaternion::from_canonical_components([q.w, q.x, q.y, q.z])?,
        )
    }

    /// Returns mass in kilograms.
    #[must_use]
    pub const fn mass(self) -> f64 {
        self.mass
    }

    /// Returns the declared center of mass in the body frame.
    #[must_use]
    pub const fn center_of_mass_body(self) -> Vec3 {
        self.center_of_mass_body
    }

    /// Returns principal moments in kg m². For a nonprincipal body frame these
    /// are eigenvalues, not the diagonal entries of its body-frame tensor;
    /// [`Self::principal_axes_to_body`] supplies the associated axes.
    #[must_use]
    pub const fn principal_inertia_body(self) -> Vec3 {
        self.principal_inertia_body
    }

    /// Fixed principal-to-body orientation; identity for [`Self::new`].
    #[must_use]
    pub const fn principal_axes_to_body(self) -> UnitQuaternion {
        self.principal_to_body
    }

    /// Full symmetric inertia reconstructed in the actual body coordinates.
    #[must_use]
    pub fn inertia_tensor_body(self) -> fs_ga::Mat3 {
        let columns = [
            self.principal_to_body
                .rotate_body_to_world(Vec3::new(1.0, 0.0, 0.0)),
            self.principal_to_body
                .rotate_body_to_world(Vec3::new(0.0, 1.0, 0.0)),
            self.principal_to_body
                .rotate_body_to_world(Vec3::new(0.0, 0.0, 1.0)),
        ]
        .map(|v| [v.x, v.y, v.z]);
        let d = self.principal_inertia_body;
        let diagonal = [d.x, d.y, d.z];
        let mut matrix = [0.0; 9];
        for row in 0..3 {
            for column in row..3 {
                let value = (0..3)
                    .map(|k| diagonal[k] * columns[k][row] * columns[k][column])
                    .sum();
                matrix[3 * row + column] = value;
                matrix[3 * column + row] = value;
            }
        }
        fs_ga::Mat3 { m: matrix }
    }

    /// Converts body angular momentum into body angular velocity.
    #[must_use]
    pub fn angular_velocity_body(self, angular_momentum_body: Vec3) -> Vec3 {
        let principal = self.to_principal(angular_momentum_body);
        self.from_principal(Vec3::new(
            principal.x / self.principal_inertia_body.x,
            principal.y / self.principal_inertia_body.y,
            principal.z / self.principal_inertia_body.z,
        ))
    }

    /// Convert body angular velocity to body angular momentum with the same
    /// admitted full tensor used by dynamics and contact response.
    pub fn angular_momentum_body_checked(self, omega_body: Vec3) -> Result<Vec3, DynamicsError> {
        if !omega_body.is_finite() {
            return Err(DynamicsError::NonFinite("angular_velocity_body"));
        }
        let principal = self.to_principal(omega_body);
        let momentum = self.from_principal(Vec3::new(
            self.principal_inertia_body.x * principal.x,
            self.principal_inertia_body.y * principal.y,
            self.principal_inertia_body.z * principal.z,
        ));
        if !momentum.is_finite() {
            return Err(DynamicsError::NonFinite("angular_momentum_body"));
        }
        Ok(momentum)
    }

    fn to_principal(self, body: Vec3) -> Vec3 {
        if self.principal_to_body == UnitQuaternion::IDENTITY {
            body
        } else {
            self.principal_to_body.rotate_world_to_body(body)
        }
    }

    fn from_principal(self, principal: Vec3) -> Vec3 {
        if self.principal_to_body == UnitQuaternion::IDENTITY {
            principal
        } else {
            self.principal_to_body.rotate_body_to_world(principal)
        }
    }

    // Contact rows require a factor F with F^T F = I_body^-1. The rows of
    // diag(1/sqrt(I_principal)) Q^T retain all products of inertia and keep
    // the existing Gram-matrix mobility assembly symmetric by construction.
    fn angular_mobility_factor(self, body: Vec3) -> Vec3 {
        let p = self.to_principal(body);
        Vec3::new(
            p.x / self.principal_inertia_body.x.sqrt(),
            p.y / self.principal_inertia_body.y.sqrt(),
            p.z / self.principal_inertia_body.z.sqrt(),
        )
    }

    fn principal_properties(self) -> Self {
        Self {
            principal_to_body: UnitQuaternion::IDENTITY,
            ..self
        }
    }

    fn increment_in_body(self, principal: UnitQuaternion) -> Result<UnitQuaternion, DynamicsError> {
        let vector = self.from_principal(Vec3::new(principal.x, principal.y, principal.z));
        UnitQuaternion::new(principal.w, vector.x, vector.y, vector.z)
    }

    /// Converts finite body angular momentum into finite body angular velocity.
    ///
    /// Unlike [`Self::angular_velocity_body`], this boundary refuses a derived
    /// non-finite result caused by an extreme but finite input.
    pub fn angular_velocity_body_checked(
        self,
        angular_momentum_body: Vec3,
    ) -> Result<Vec3, DynamicsError> {
        self.validate()?;
        if !angular_momentum_body.is_finite() {
            return Err(DynamicsError::NonFinite("angular_momentum_body"));
        }
        let angular_velocity_body = self.angular_velocity_body(angular_momentum_body);
        if !angular_velocity_body.is_finite() {
            return Err(DynamicsError::NonFinite("angular_velocity_body"));
        }
        Ok(angular_velocity_body)
    }

    fn validate(self) -> Result<(), DynamicsError> {
        Self::new(
            self.mass,
            self.center_of_mass_body,
            self.principal_inertia_body,
        )
        .map(|_| ())
    }
}

/// Relative principal-inertia conditioning ratio floor (`32 * f64::EPSILON`).
///
/// Scale-free: a micro-scale MEMS or watch-gear body with principal moments
/// around `1e-18 kg·m^2` passes conditioning as long as `I_min > 32 * eps * I_max`,
/// without any dimensional absolute cutoff.
pub const PRINCIPAL_INERTIA_RELATIVE_FLOOR: f64 = 32.0 * f64::EPSILON;

/// Compute inverse principal inertia `[1/I_x, 1/I_y, 1/I_z]` under a scale-free
/// relative conditioning test `I_min > 0 && I_min > 32 * f64::EPSILON * I_max`.
///
/// Refuses non-finite, non-positive, or relatively singular tensors with
/// [`DynamicsError::InvalidPrincipalInertia`] while admitting well-conditioned
/// micro-scale bodies (e.g. `1e-18 kg·m^2`) cleanly.
pub fn principal_inverse_inertia_conditioned(
    principal_moments: [f64; 3],
) -> Result<[f64; 3], DynamicsError> {
    if principal_moments.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Err(DynamicsError::InvalidPrincipalInertia);
    }
    let i_max = principal_moments[0]
        .max(principal_moments[1])
        .max(principal_moments[2]);
    let i_min = principal_moments[0]
        .min(principal_moments[1])
        .min(principal_moments[2]);
    if !(i_min > PRINCIPAL_INERTIA_RELATIVE_FLOOR * i_max) {
        return Err(DynamicsError::InvalidPrincipalInertia);
    }
    let inv = [
        1.0 / principal_moments[0],
        1.0 / principal_moments[1],
        1.0 / principal_moments[2],
    ];
    if inv.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Err(DynamicsError::InvalidPrincipalInertia);
    }
    Ok(inv)
}

/// Opt-in mass properties for explicitly admitted degenerate point-mass or
/// collinear-line sub-models where one or more principal rotational axes have
/// zero or relatively singular moment of inertia.
///
/// Unlike [`MassProperties`] (which remains strictly symmetric positive-definite
/// for 3D solid volumes), [`LockedAxisMassProperties`] locks each singular
/// principal axis (`I_k == 0` or `I_k <= 32 * eps * I_max`) to exact `0.0`
/// inverse inertia rather than inventing a fictitious unit-sphere inertia.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LockedAxisMassProperties {
    mass: f64,
    principal_moments: [f64; 3],
    inverse_principal_moments: [f64; 3],
    locked_axes: [bool; 3],
    principal_to_body: UnitQuaternion,
}

impl LockedAxisMassProperties {
    /// Validate mass and principal moments (`>= 0`), locking any zero or
    /// relatively singular principal axis to exact `0.0` inverse inertia.
    pub fn new(
        mass: f64,
        principal_moments: [f64; 3],
        principal_to_body: UnitQuaternion,
    ) -> Result<Self, DynamicsError> {
        if !mass.is_finite() || mass <= 0.0 {
            return Err(DynamicsError::InvalidMass);
        }
        if principal_moments.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(DynamicsError::InvalidPrincipalInertia);
        }
        let i_max = principal_moments[0]
            .max(principal_moments[1])
            .max(principal_moments[2]);
        let mut inverse_principal_moments = [0.0; 3];
        let mut locked_axes = [false; 3];
        for k in 0..3 {
            let ik = principal_moments[k];
            if ik == 0.0 || (i_max > 0.0 && ik <= PRINCIPAL_INERTIA_RELATIVE_FLOOR * i_max) {
                locked_axes[k] = true;
                inverse_principal_moments[k] = 0.0;
            } else {
                let inv = 1.0 / ik;
                if !inv.is_finite() || inv <= 0.0 {
                    return Err(DynamicsError::InvalidPrincipalInertia);
                }
                inverse_principal_moments[k] = inv;
            }
        }
        Ok(Self {
            mass,
            principal_moments,
            inverse_principal_moments,
            locked_axes,
            principal_to_body,
        })
    }

    /// Mass in kilograms (`> 0`).
    #[must_use]
    pub const fn mass(self) -> f64 {
        self.mass
    }

    /// Principal moments `[I_x, I_y, I_z]` in kg·m² (`>= 0`).
    #[must_use]
    pub const fn principal_moments(self) -> [f64; 3] {
        self.principal_moments
    }

    /// Inverse principal moments `[1/I_x, 1/I_y, 1/I_z]` (`0.0` on locked axes).
    #[must_use]
    pub const fn inverse_principal_moments(self) -> [f64; 3] {
        self.inverse_principal_moments
    }

    /// Per-axis lock mask (`true` where the principal axis has exact `0.0` inverse inertia).
    #[must_use]
    pub const fn locked_axes(self) -> [bool; 3] {
        self.locked_axes
    }

    /// Fixed orientation mapping principal coordinates into body coordinates.
    #[must_use]
    pub const fn principal_axes_to_body(self) -> UnitQuaternion {
        self.principal_to_body
    }

    /// Convert body-frame angular momentum into body-frame angular velocity,
    /// producing exact zero angular velocity along every locked principal axis.
    #[must_use]
    pub fn angular_velocity_body(self, angular_momentum_body: Vec3) -> Vec3 {
        let p = self
            .principal_to_body
            .rotate_world_to_body(angular_momentum_body);
        let omega_principal = Vec3::new(
            p.x * self.inverse_principal_moments[0],
            p.y * self.inverse_principal_moments[1],
            p.z * self.inverse_principal_moments[2],
        );
        self.principal_to_body
            .rotate_body_to_world(omega_principal)
    }
}

/// Convert a physical 1-second velocity loss fraction `c in [0, 1]` into an
/// effective per-step linear damping rate `r_eff` \[1/s\] such that applying
/// `v_{k+1} = v_k * (1 - r_eff * dt_s)` over `N = 1 / dt_s` substeps yields
/// `v(1.0) = v_0 * (1 - c)` identically across arbitrary step sizes `dt_s`.
///
/// Uses a 4-term Maclaurin expansion for `c < 1e-8` (avoiding `1 - c`
/// cancellation) and composes with `fs_math::det::ln` +
/// `fs_math::decay::decayed_fraction` for cross-ISA determinism. Saturates at
/// `1 / dt_s` when `c == 1.0`.
pub fn step_invariant_damping_rate(
    fraction_lost_per_sec: f64,
    dt_s: f64,
) -> Result<f64, DynamicsError> {
    if !fraction_lost_per_sec.is_finite() {
        return Err(DynamicsError::NonFinite("fraction_lost_per_sec"));
    }
    if !(0.0..=1.0).contains(&fraction_lost_per_sec) {
        return Err(DynamicsError::InvalidDampingFraction);
    }
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(DynamicsError::InvalidStepDuration);
    }
    if fraction_lost_per_sec == 0.0 {
        return Ok(0.0);
    }
    if fraction_lost_per_sec == 1.0 {
        let rate = 1.0 / dt_s;
        if !rate.is_finite() {
            return Err(DynamicsError::InvalidStepDuration);
        }
        return Ok(rate);
    }
    let f = fraction_lost_per_sec;
    let neg_ln_1m = if f < 1.0e-8 {
        // Exact 4-term Maclaurin series for -ln(1 - f) = f + f^2/2 + f^3/3 + f^4/4
        // (truncation error <= f^5 / 5 < 2e-41 for f < 1e-8).
        f * (1.0 + f * (0.5 + f * ((1.0 / 3.0) + f * 0.25)))
    } else {
        -fs_math::det::ln(1.0 - f)
    };
    let exposure = dt_s * neg_ln_1m;
    if !exposure.is_finite() || exposure < 0.0 {
        return Err(DynamicsError::InvalidStepDuration);
    }
    let decayed = fs_math::decay::decayed_fraction(exposure);
    let rate = decayed / dt_s;
    if !rate.is_finite() || rate < 0.0 {
        return Err(DynamicsError::InvalidStepDuration);
    }
    Ok(rate)
}

/// Apply one substep of exact step-size-invariant exponential damping to a
/// scalar velocity component using [`step_invariant_damping_rate`].
pub fn apply_step_invariant_damping(
    velocity: f64,
    fraction_lost_per_sec: f64,
    dt_s: f64,
) -> Result<f64, DynamicsError> {
    if !velocity.is_finite() {
        return Err(DynamicsError::NonFinite("velocity"));
    }
    let rate = step_invariant_damping_rate(fraction_lost_per_sec, dt_s)?;
    if fraction_lost_per_sec == 1.0 {
        return Ok(0.0);
    }
    let next = velocity * (1.0 - rate * dt_s);
    if !next.is_finite() {
        return Err(DynamicsError::NonFinite("damped velocity"));
    }
    Ok(next)
}

/// Momentum-form state of one unconstrained rigid body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidBodyState {
    /// Center-of-mass pose.
    pose: Pose,
    /// Linear momentum in kg m/s, expressed in the world frame.
    linear_momentum_world: Vec3,
    /// Angular momentum in kg m²/s, expressed in the actual body frame.
    angular_momentum_body: Vec3,
}

impl RigidBodyState {
    /// Validates a state with an already-valid pose.
    pub fn new(
        pose: Pose,
        linear_momentum_world: Vec3,
        angular_momentum_body: Vec3,
    ) -> Result<Self, DynamicsError> {
        pose.validate()?;
        if !linear_momentum_world.is_finite() {
            return Err(DynamicsError::NonFinite("linear_momentum_world"));
        }
        if !angular_momentum_body.is_finite() {
            return Err(DynamicsError::NonFinite("angular_momentum_body"));
        }
        Ok(Self {
            pose,
            linear_momentum_world,
            angular_momentum_body,
        })
    }

    /// Returns the center-of-mass pose.
    #[must_use]
    pub const fn pose(self) -> Pose {
        self.pose
    }

    /// Returns world-frame linear momentum.
    #[must_use]
    pub const fn linear_momentum_world(self) -> Vec3 {
        self.linear_momentum_world
    }

    /// Returns body-frame angular momentum.
    #[must_use]
    pub const fn angular_momentum_body(self) -> Vec3 {
        self.angular_momentum_body
    }

    fn validate(self) -> Result<(), DynamicsError> {
        Self::new(
            self.pose,
            self.linear_momentum_world,
            self.angular_momentum_body,
        )
        .map(|_| ())
    }

    /// Returns the centre-of-mass velocity in the world frame.
    pub fn center_of_mass_velocity_world(
        self,
        properties: MassProperties,
    ) -> Result<Vec3, DynamicsError> {
        self.validate()?;
        properties.validate()?;
        let velocity_world = self.linear_momentum_world.scale(properties.mass.recip());
        if !velocity_world.is_finite() {
            return Err(DynamicsError::NonFinite("center_of_mass_velocity_world"));
        }
        Ok(velocity_world)
    }

    /// Returns kinematics for a centre-of-mass-relative body point.
    ///
    /// The returned velocity is `v_com + omega_world cross r_world`. It is a
    /// kinematic query only: it neither detects contact nor imposes a
    /// constraint.
    pub fn point_kinematics(
        self,
        properties: MassProperties,
        arm_body: Vec3,
    ) -> Result<PointKinematics, DynamicsError> {
        self.validate()?;
        properties.validate()?;
        if !arm_body.is_finite() {
            return Err(DynamicsError::NonFinite("arm_body"));
        }
        let orientation = self.pose.orientation;
        let arm_world = orientation.rotate_body_to_world(arm_body);
        if !arm_world.is_finite() {
            return Err(DynamicsError::NonFinite("arm_world"));
        }
        let point_world = self.pose.point_world_from_body(arm_body)?;
        let center_of_mass_velocity_world = self.center_of_mass_velocity_world(properties)?;
        let angular_velocity_body =
            properties.angular_velocity_body_checked(self.angular_momentum_body)?;
        let angular_velocity_world = orientation.rotate_body_to_world(angular_velocity_body);
        if !angular_velocity_world.is_finite() {
            return Err(DynamicsError::NonFinite("angular_velocity_world"));
        }
        let point_velocity_world =
            center_of_mass_velocity_world.add(angular_velocity_world.cross(arm_world));
        if !point_velocity_world.is_finite() {
            return Err(DynamicsError::NonFinite("point_velocity_world"));
        }
        Ok(PointKinematics {
            arm_body,
            arm_world,
            point_world,
            center_of_mass_velocity_world,
            angular_velocity_body,
            angular_velocity_world,
            relative_point_velocity_world: Vec3::ZERO,
            point_velocity_world,
        })
    }

    /// Computes the scalar effective mass for a point and world direction.
    ///
    /// The direction is normalized internally. The result describes only the
    /// free rigid-body velocity response to an impulse along that direction;
    /// it does not select an impulse, test a gap, or model friction.
    pub fn directional_effective_mass(
        self,
        properties: MassProperties,
        arm_body: Vec3,
        direction_world: Vec3,
    ) -> Result<DirectionalEffectiveMass, DynamicsError> {
        self.validate()?;
        properties.validate()?;
        if !arm_body.is_finite() {
            return Err(DynamicsError::NonFinite("arm_body"));
        }
        let unit_direction_world = unit_direction(direction_world)?;
        let unit_direction_body = self
            .pose
            .orientation
            .rotate_world_to_body(unit_direction_world);
        if !unit_direction_body.is_finite() {
            return Err(DynamicsError::NonFinite("direction_body"));
        }
        let angular_impulse_body = arm_body.cross(unit_direction_body);
        let angular_velocity_change_body =
            properties.angular_velocity_body_checked(angular_impulse_body)?;
        let rotational_point_velocity_change_body = angular_velocity_change_body.cross(arm_body);
        let inverse_mass_kg_inverse = finite_derived(
            properties.mass.recip()
                + unit_direction_body.dot(rotational_point_velocity_change_body),
            "directional_inverse_effective_mass",
        )?;
        if inverse_mass_kg_inverse <= 0.0 {
            return Err(DynamicsError::InvalidEffectiveMass);
        }
        let effective_mass_kg = finite_derived(
            inverse_mass_kg_inverse.recip(),
            "directional_effective_mass",
        )?;
        if effective_mass_kg <= 0.0 {
            return Err(DynamicsError::InvalidEffectiveMass);
        }
        Ok(DirectionalEffectiveMass {
            unit_direction_world,
            unit_direction_body,
            inverse_mass_kg_inverse,
            effective_mass_kg,
        })
    }

    /// Applies one instantaneous impulse at a centre-of-mass-relative body
    /// point and returns a complete event receipt.
    ///
    /// The event does not move the pose. It updates world linear momentum by
    /// `J` and body angular momentum by `r_body cross J_body`. It is not an
    /// impact law and performs no restitution, complementarity, gap, or
    /// friction calculation.
    pub fn apply_impulse_at_body_point(
        self,
        properties: MassProperties,
        arm_body: Vec3,
        impulse_world: Vec3,
    ) -> Result<ImpulseReceipt, DynamicsError> {
        self.validate()?;
        properties.validate()?;
        if !arm_body.is_finite() {
            return Err(DynamicsError::NonFinite("arm_body"));
        }
        if !impulse_world.is_finite() {
            return Err(DynamicsError::NonFinite("impulse_world"));
        }
        let impulse_body = self.pose.orientation.rotate_world_to_body(impulse_world);
        if !impulse_body.is_finite() {
            return Err(DynamicsError::NonFinite("impulse_body"));
        }
        let angular_impulse_body = arm_body.cross(impulse_body);
        if !angular_impulse_body.is_finite() {
            return Err(DynamicsError::NonFinite("angular_impulse_body"));
        }
        let momentum =
            self.apply_momentum_impulse(properties, impulse_world, angular_impulse_body)?;
        let state_after = momentum.state_after;
        let point_kinematics_before = self.point_kinematics(properties, arm_body)?;
        let point_kinematics_after = state_after.point_kinematics(properties, arm_body)?;
        let kinetic_energy_before = momentum.work.kinetic_energy_before_j;
        let kinetic_energy_after = momentum.work.kinetic_energy_after_j;
        let kinetic_energy_change_j = momentum.work.kinetic_energy_change_j;
        let point_work = midpoint_impulse_pairing(
            point_kinematics_before.point_velocity_world,
            point_kinematics_after.point_velocity_world,
            impulse_world,
        );
        let resultant_work = midpoint_impulse_pairing(
            point_kinematics_before.center_of_mass_velocity_world,
            point_kinematics_after.center_of_mass_velocity_world,
            impulse_world,
        ) + midpoint_impulse_pairing(
            point_kinematics_before.angular_velocity_body,
            point_kinematics_after.angular_velocity_body,
            angular_impulse_body,
        );
        let impulse_work_j = finite_derived(point_work.to_f64(), "impulse.work_j")?;
        let work_energy_residual_j = finite_derived(
            ((resultant_work - point_work) + Dd::from_f64(momentum.work.work_energy_residual_j))
                .to_f64(),
            "impulse.work_energy_residual_j",
        )?;
        Ok(ImpulseReceipt {
            state_before: self,
            state_after,
            arm_body,
            impulse_world,
            impulse_body,
            angular_impulse_body,
            point_kinematics_before,
            point_kinematics_after,
            work: ImpulseWorkDiagnostics {
                kinetic_energy_before_j: kinetic_energy_before,
                kinetic_energy_after_j: kinetic_energy_after,
                kinetic_energy_change_j,
                impulse_work_j,
                work_energy_residual_j,
            },
        })
    }

    /// Apply a simultaneous resultant linear and central angular impulse.
    ///
    /// Contact assemblers sum all point impulses and their ORIGINAL body-frame
    /// moments before calling this operation once per body. The pose is fixed;
    /// no fictitious application point or force couple is introduced. The
    /// supplied angular impulse is about the COM, in this body's coordinates.
    /// This is a native momentum update, not a contact law or an acceptance gate.
    /// Receipts distinguish commanded impulses from representable increments.
    /// Kinetic change uses actual momentum increments and the fixed mass and
    /// inertia form. Commanded work retains native midpoint velocities; their
    /// rounding defect remains visible in the independent energy residual.
    pub fn apply_momentum_impulse(
        self,
        properties: MassProperties,
        linear_impulse_world: Vec3,
        angular_impulse_body: Vec3,
    ) -> Result<MomentumImpulseReceipt, DynamicsError> {
        self.validate()?;
        properties.validate()?;
        if !linear_impulse_world.is_finite() || !angular_impulse_body.is_finite() {
            return Err(DynamicsError::NonFinite("momentum_impulse"));
        }
        let state_after = Self::new(
            self.pose,
            self.linear_momentum_world.add(linear_impulse_world),
            self.angular_momentum_body.add(angular_impulse_body),
        )?;
        // Keep the complete represented endpoint difference. A large new
        // impulse can absorb old momentum even when the rounded delta equals
        // the command, just as a small impulse can be absorbed by old momentum.
        let delta_linear = momentum_difference(
            self.linear_momentum_world,
            state_after.linear_momentum_world,
        );
        let delta_angular = momentum_difference(
            self.angular_momentum_body,
            state_after.angular_momentum_body,
        );
        let velocity_before = self.center_of_mass_velocity_world(properties)?;
        let velocity_after = state_after.center_of_mass_velocity_world(properties)?;
        let omega_before = properties.angular_velocity_body_checked(self.angular_momentum_body)?;
        let omega_after =
            properties.angular_velocity_body_checked(state_after.angular_momentum_body)?;
        let mut change = MomentumWork::default();
        self.accumulate_kinetic_energy_change(properties, state_after, &mut change)?;
        let mut native_change = MomentumWork::default();
        native_change.add(velocity_before, velocity_after, delta_linear);
        native_change.add(omega_before, omega_after, delta_angular);
        let work = midpoint_impulse_pairing(velocity_before, velocity_after, linear_impulse_world)
            + midpoint_impulse_pairing(omega_before, omega_after, angular_impulse_body);
        let kinetic_energy_change_j =
            finite_derived(change.total().to_f64(), "momentum_impulse.kinetic_change")?;
        let impulse_work_j = finite_derived(work.to_f64(), "momentum_impulse.work")?;
        let applied_linear = [
            linear_impulse_world.x,
            linear_impulse_world.y,
            linear_impulse_world.z,
        ];
        let applied_angular = [
            angular_impulse_body.x,
            angular_impulse_body.y,
            angular_impulse_body.z,
        ];
        let linear_error =
            core::array::from_fn(|d| delta_linear[d] - Dd::from_f64(applied_linear[d]));
        let angular_error =
            core::array::from_fn(|d| delta_angular[d] - Dd::from_f64(applied_angular[d]));
        // Pair the independently recovered error itself with velocity. Taking
        // the difference of two large work totals can hide this physical loss.
        let work_error = midpoint_momentum_pairing(velocity_before, velocity_after, linear_error)
            + midpoint_momentum_pairing(omega_before, omega_after, angular_error)
            + change.difference(native_change);
        let linear_residual = rounded_vector(linear_error);
        let angular_residual = rounded_vector(angular_error);
        if !linear_residual.is_finite() || !angular_residual.is_finite() {
            return Err(DynamicsError::NonFinite("momentum_impulse.residual"));
        }
        Ok(MomentumImpulseReceipt {
            state_before: self,
            state_after,
            linear_impulse_world,
            angular_impulse_body,
            linear_increment_world: rounded_vector(delta_linear),
            angular_increment_body: rounded_vector(delta_angular),
            linear_residual_world: linear_residual,
            angular_residual_body: angular_residual,
            work: ImpulseWorkDiagnostics {
                kinetic_energy_before_j: self.kinetic_energy(properties)?,
                kinetic_energy_after_j: state_after.kinetic_energy(properties)?,
                kinetic_energy_change_j,
                impulse_work_j,
                work_energy_residual_j: finite_derived(
                    work_error.to_f64(),
                    "momentum_impulse.work_residual",
                )?,
            },
        })
    }

    /// Converts a finite force held over a declared duration into one atomic
    /// momentum impulse event at the current body point.
    ///
    /// Pose evolution during the duration is deliberately not approximated
    /// here; callers needing smooth evolution must use an integrator with a
    /// declared force model. This operation is useful for explicit event
    /// boundaries and checkpointable external-load updates.
    pub fn apply_force_at_body_point(
        self,
        properties: MassProperties,
        arm_body: Vec3,
        force_world: Vec3,
        duration_seconds: f64,
    ) -> Result<ForceImpulseReceipt, DynamicsError> {
        if !force_world.is_finite() {
            return Err(DynamicsError::NonFinite("force_world"));
        }
        if !duration_seconds.is_finite() || duration_seconds <= 0.0 {
            return Err(DynamicsError::InvalidStepDuration);
        }
        let impulse_world = force_world.scale(duration_seconds);
        if !impulse_world.is_finite() {
            return Err(DynamicsError::NonFinite("force_impulse_world"));
        }
        Ok(ForceImpulseReceipt {
            force_world,
            duration_seconds,
            impulse: self.apply_impulse_at_body_point(properties, arm_body, impulse_world)?,
        })
    }

    /// Computes total kinetic energy without gravity potential.
    pub fn kinetic_energy(self, properties: MassProperties) -> Result<f64, DynamicsError> {
        self.validate()?;
        properties.validate()?;
        let translational = finite_derived(
            self.linear_momentum_world.norm_squared() / (2.0 * properties.mass),
            "kinetic_energy.translational_j",
        )?;
        let angular_velocity_body =
            properties.angular_velocity_body_checked(self.angular_momentum_body)?;
        let rotational = finite_derived(
            0.5 * self.angular_momentum_body.dot(angular_velocity_body),
            "kinetic_energy.rotational_j",
        )?;
        finite_derived(translational + rotational, "kinetic_energy.total_j")
    }

    /// Actual kinetic-energy change to another state of the same rigid body [J].
    ///
    /// The mass and body-frame inertia must remain fixed. This evaluates
    /// `delta_p . mean_v + delta_L . mean_omega` using the represented endpoint
    /// momenta and compensated products, without subtracting absolute energies.
    /// Mean rates come from compensated mean momenta through the fixed mass and
    /// principal-inertia form, not separately rounded endpoint velocities.
    /// Unchanged common translation or spin therefore cannot erase a smaller
    /// physical change. This measures storage only; source work and losses must
    /// still be recovered independently from their original physical laws.
    pub fn kinetic_energy_change_to(
        self,
        properties: MassProperties,
        after: Self,
    ) -> Result<f64, DynamicsError> {
        let mut change = RigidKineticEnergyChange::new();
        change.add_body(properties, self, after)?;
        change.finish()
    }

    // Shared contact owners retain all bodies' compensated products before
    // rounding: large opposite transfers must cancel before their small loss.
    fn accumulate_kinetic_energy_change(
        self,
        properties: MassProperties,
        after: Self,
        change: &mut MomentumWork,
    ) -> Result<(), DynamicsError> {
        self.validate()?;
        after.validate()?;
        properties.validate()?;
        let components = |v: Vec3| [v.x, v.y, v.z];
        change.add_fixed_inertia(
            properties.mass,
            components(properties.principal_inertia_body),
            properties.principal_to_body.components(),
            [
                components(self.linear_momentum_world),
                components(self.angular_momentum_body),
            ],
            [
                components(after.linear_momentum_world),
                components(after.angular_momentum_body),
            ],
        );
        Ok(())
    }
}

/// Allocation-free reduction of fixed-inertia rigid-body kinetic increments.
///
/// Add each original body once, then finish after all interacting bodies have
/// contributed. The compensated product layers survive across bodies, so large
/// opposite transfers cancel before the final rounding to joules. Separately
/// rounded per-body increments cannot provide that guarantee.
///
/// Every body keeps its own mass and body-frame inertia over the interval.
/// This is a storage calculation, not a source-work or dissipation law. Callers
/// own body identity, iteration order and cancellation between additions.
#[derive(Default)]
pub struct RigidKineticEnergyChange {
    change: MomentumWork,
}

impl RigidKineticEnergyChange {
    /// Starts an empty reduction, whose kinetic increment is zero.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds one original body's actual represented endpoint change.
    pub fn add_body(
        &mut self,
        properties: MassProperties,
        before: RigidBodyState,
        after: RigidBodyState,
    ) -> Result<(), DynamicsError> {
        before.accumulate_kinetic_energy_change(properties, after, &mut self.change)
    }

    /// Retains the complete reduction for an enclosing material or heat balance.
    ///
    /// Original body contributions cancel before their product layers are
    /// combined. Coupled owners must still recover source work and physical
    /// losses independently; this value measures only actual kinetic storage.
    pub fn finish_retained(self) -> Result<Dd, DynamicsError> {
        let change = self.change.total();
        finite_derived(change.hi, "kinetic_energy.change_j")?;
        finite_derived(change.lo, "kinetic_energy.change_low_j")?;
        Ok(change)
    }

    /// Rounds the complete reduction once, refusing an unrepresentable result.
    pub fn finish(self) -> Result<f64, DynamicsError> {
        Ok(self.finish_retained()?.to_f64())
    }
}

/// Centre-of-mass-relative point kinematics in both declared frames.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointKinematics {
    /// Contact or load arm from the centre of mass, in the body frame.
    pub arm_body: Vec3,
    /// The same arm, in the world frame.
    pub arm_world: Vec3,
    /// Point position in the world frame.
    pub point_world: Vec3,
    /// Centre-of-mass velocity in the world frame.
    pub center_of_mass_velocity_world: Vec3,
    /// Angular velocity in the declared body frame.
    pub angular_velocity_body: Vec3,
    /// Angular velocity in the world frame.
    pub angular_velocity_world: Vec3,
    /// Point motion relative to its carrier, expressed in the world frame.
    ///
    /// This is `R * arm_dot_body`, where the derivative is taken in rotating
    /// body coordinates. It is zero for a body-fixed material point. Keeping
    /// this term separate preserves prescribed slip under a common translation
    /// without changing the carrier's centre-of-mass or angular velocity.
    pub relative_point_velocity_world: Vec3,
    /// Point velocity in the world frame, including relative coordinate motion.
    pub point_velocity_world: Vec3,
}

impl PointKinematics {
    /// Velocity of this point relative to another dynamic point [m/s].
    ///
    /// Common centre-of-mass motion cancels before adding either rotational
    /// contribution. Subtracting the rounded absolute point velocities can
    /// erase real slip or approach when both bodies translate rapidly.
    /// The original COM, angular velocity, arm and relative-coordinate velocity
    /// remain the input; no tolerance suppresses a small physical relative motion.
    pub fn relative_velocity_world(self, other: Self) -> Result<Vec3, DynamicsError> {
        self.relative_velocity_parts(
            other.center_of_mass_velocity_world,
            other.angular_velocity_world,
            other.arm_world,
            other.relative_point_velocity_world,
        )
    }

    /// Point velocity relative to an explicitly translating support.
    ///
    /// This retains the same rotational and relative-coordinate contributions as
    /// [`Self::relative_velocity_world`], even when adding it to the absolute
    /// COM velocity would round it away. It does not infer a support reaction.
    pub fn velocity_relative_to_world(self, velocity_world: Vec3) -> Result<Vec3, DynamicsError> {
        self.relative_velocity_parts(velocity_world, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO)
    }

    fn relative_velocity_parts(
        self,
        other_com: Vec3,
        other_omega: Vec3,
        other_arm: Vec3,
        other_relative: Vec3,
    ) -> Result<Vec3, DynamicsError> {
        if [
            self.center_of_mass_velocity_world,
            self.angular_velocity_world,
            self.arm_world,
            self.relative_point_velocity_world,
            other_com,
            other_omega,
            other_arm,
            other_relative,
        ]
        .iter()
        .any(|value| !value.is_finite())
        {
            return Err(DynamicsError::NonFinite("relative_point_velocity.inputs"));
        }
        let wide = |v: Vec3| [v.x, v.y, v.z].map(Dd::from_f64);
        let a = wide(self.center_of_mass_velocity_world);
        let b = wide(other_com);
        let omega_a = wide(self.angular_velocity_world);
        let omega_b = wide(other_omega);
        let arm_a = wide(self.arm_world);
        let arm_b = wide(other_arm);
        let relative_a = wide(self.relative_point_velocity_world);
        let relative_b = wide(other_relative);
        let has_relative_motion =
            self.relative_point_velocity_world != Vec3::ZERO || other_relative != Vec3::ZERO;
        let mut result = [0.0; 3];
        for i in 0..3 {
            let j = (i + 1) % 3;
            let k = (i + 2) % 3;
            let rotation_a = omega_a[j] * arm_a[k] - omega_a[k] * arm_a[j];
            let rotation_b = omega_b[j] * arm_b[k] - omega_b[k] * arm_b[j];
            let mut velocity = a[i] - b[i] + rotation_a - rotation_b;
            if has_relative_motion {
                velocity = velocity + (relative_a[i] - relative_b[i]);
            }
            result[i] = finite_derived(velocity.to_f64(), "relative_point_velocity_world")?;
        }
        Ok(Vec3::new(result[0], result[1], result[2]))
    }
}

/// Directional free-body effective mass at a body point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectionalEffectiveMass {
    /// Normalized query direction in the world frame.
    pub unit_direction_world: Vec3,
    /// The same normalized direction in the body frame.
    pub unit_direction_body: Vec3,
    /// Directional velocity response per impulse, in kg⁻¹.
    pub inverse_mass_kg_inverse: f64,
    /// Reciprocal directional mass, in kg.
    pub effective_mass_kg: f64,
}

/// Kinetic energy and midpoint-work accounting for one impulse event.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImpulseWorkDiagnostics {
    /// Kinetic energy before the impulse, in joules.
    pub kinetic_energy_before_j: f64,
    /// Kinetic energy after the impulse, in joules.
    pub kinetic_energy_after_j: f64,
    /// Kinetic-energy change, in joules.
    pub kinetic_energy_change_j: f64,
    /// Impulse dot midpoint material-point velocity, in joules.
    pub impulse_work_j: f64,
    /// Compensated kinetic change minus impulse work, in joules. This can be
    /// nonzero when the separately rounded energy and work totals coincide.
    pub work_energy_residual_j: f64,
}

// Retain the half-ULP midpoint and signed component products until the complete
// work has been accumulated. Rounding a mean velocity first can discard the
// quadratic impulse energy even when both endpoint momenta are representable.
fn midpoint_impulse_pairing(before: Vec3, after: Vec3, impulse: Vec3) -> Dd {
    midpoint_momentum_pairing(
        before,
        after,
        [impulse.x, impulse.y, impulse.z].map(Dd::from_f64),
    )
}

fn momentum_difference(before: Vec3, after: Vec3) -> [Dd; 3] {
    let old = [before.x, before.y, before.z];
    let new = [after.x, after.y, after.z];
    core::array::from_fn(|d| Dd::from_f64(new[d]) - Dd::from_f64(old[d]))
}

fn rounded_vector(values: [Dd; 3]) -> Vec3 {
    Vec3::new(values[0].to_f64(), values[1].to_f64(), values[2].to_f64())
}

impl MomentumWork {
    fn add(&mut self, before: Vec3, after: Vec3, momentum: [Dd; 3]) {
        let old = [before.x, before.y, before.z];
        let new = [after.x, after.y, after.z];
        let mean =
            core::array::from_fn(|i| Dd::from_f64(0.5 * old[i]) + Dd::from_f64(0.5 * new[i]));
        self.add_compensated(mean, momentum);
    }
}

fn midpoint_momentum_pairing(before: Vec3, after: Vec3, momentum: [Dd; 3]) -> Dd {
    let mut work = MomentumWork::default();
    work.add(before, after, momentum);
    work.total()
}

/// Complete atomic receipt for one momentum impulse at a body point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImpulseReceipt {
    /// State before the event.
    pub state_before: RigidBodyState,
    /// State after the event.
    pub state_after: RigidBodyState,
    /// Centre-of-mass-relative arm in the body frame.
    pub arm_body: Vec3,
    /// Applied impulse in the world frame, in N s.
    pub impulse_world: Vec3,
    /// Applied impulse in the body frame, in N s.
    pub impulse_body: Vec3,
    /// Angular-momentum increment `arm_body cross impulse_body`, in kg m²/s.
    pub angular_impulse_body: Vec3,
    /// Kinematics immediately before the event.
    pub point_kinematics_before: PointKinematics,
    /// Kinematics immediately after the event.
    pub point_kinematics_after: PointKinematics,
    /// Fallible kinetic/work accounting for this event.
    pub work: ImpulseWorkDiagnostics,
}

/// One fixed-pose resultant impulse and its actual representable native update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MomentumImpulseReceipt {
    pub state_before: RigidBodyState,
    pub state_after: RigidBodyState,
    /// Requested linear impulse [kg m/s], world coordinates.
    pub linear_impulse_world: Vec3,
    /// Requested COM angular impulse [kg m2/s], body coordinates.
    pub angular_impulse_body: Vec3,
    /// Rounded represented endpoint difference; the residual retains its tail.
    pub linear_increment_world: Vec3,
    /// Rounded represented endpoint difference; the residual retains its tail.
    pub angular_increment_body: Vec3,
    /// Compensated endpoint difference minus requested impulse in the same frame.
    pub linear_residual_world: Vec3,
    pub angular_residual_body: Vec3,
    pub work: ImpulseWorkDiagnostics,
}

/// Receipt for a finite force converted to an atomic momentum impulse.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForceImpulseReceipt {
    /// Constant world-frame force, in newtons.
    pub force_world: Vec3,
    /// Declared force holding duration, in seconds.
    pub duration_seconds: f64,
    /// The resulting event receipt.
    pub impulse: ImpulseReceipt,
}

/// Paired equal-and-opposite impulse receipts for two independent bodies.
///
/// The pair enforces only the algebraic action/reaction impulse. The caller is
/// responsible for proving that the two supplied arms describe a common world
/// point; no gap query, contact law, restitution, or friction cone is present.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActionReactionImpulseReceipt {
    /// Receipt for the first body, which receives the negative impulse.
    pub first: ImpulseReceipt,
    /// Receipt for the second body, which receives the declared impulse.
    pub second: ImpulseReceipt,
    /// Sum of the two applied impulses in the world frame.
    pub impulse_balance_world: Vec3,
    /// Change in total world linear momentum after floating-point arithmetic.
    pub linear_momentum_change_world: Vec3,
    /// Requested total angular impulse about the world origin. It vanishes
    /// for a common application point; separated noncentral forces form a couple.
    pub angular_impulse_world: Vec3,
    /// Actual spin plus orbital momentum increment about the world origin,
    /// evaluated from each body's stored momentum changes at its fixed pose.
    pub angular_momentum_change_world: Vec3,
    /// Actual angular increment minus the requested total angular impulse.
    pub angular_momentum_residual_world: Vec3,
    /// Sum of the two kinetic-energy changes, in joules.
    pub kinetic_energy_change_j: f64,
    /// Sum of the two midpoint impulse-work values, in joules.
    pub impulse_work_j: f64,
    /// Compensated kinetic change minus impulse work, in joules. This can be
    /// nonzero when the separately rounded energy and work totals coincide.
    pub work_energy_residual_j: f64,
}

/// Applies one equal-and-opposite pair of impulses at declared body points.
///
/// This free function is event-atomic: both states are input values, so a
/// refusal produces no partially updated externally owned state.
pub fn apply_equal_and_opposite_impulse_at_body_points(
    first_state: RigidBodyState,
    first_properties: MassProperties,
    first_arm_body: Vec3,
    second_state: RigidBodyState,
    second_properties: MassProperties,
    second_arm_body: Vec3,
    impulse_on_second_world: Vec3,
) -> Result<ActionReactionImpulseReceipt, DynamicsError> {
    if !impulse_on_second_world.is_finite() {
        return Err(DynamicsError::NonFinite("impulse_on_second_world"));
    }
    let first = first_state.apply_impulse_at_body_point(
        first_properties,
        first_arm_body,
        impulse_on_second_world.scale(-1.0),
    )?;
    let second = second_state.apply_impulse_at_body_point(
        second_properties,
        second_arm_body,
        impulse_on_second_world,
    )?;
    let impulse_balance_world = first.impulse_world.add(second.impulse_world);
    let mut linear_change = [Dd::ZERO; 3];
    let mut angular_change = [Dd::ZERO; 3];
    let mut angular_impulse = [Dd::ZERO; 3];
    let mut kinetic_change = MomentumWork::default();
    let mut supplied_work = MomentumWork::default();
    for (event, properties) in [(&first, first_properties), (&second, second_properties)] {
        let old = event.state_before;
        let new = event.state_after;
        let dp = momentum_difference(old.linear_momentum_world, new.linear_momentum_world);
        let dl_body = momentum_difference(old.angular_momentum_body, new.angular_momentum_body);
        for (sum, value) in linear_change.iter_mut().zip(dp) {
            *sum = *sum + value;
        }
        // Rotate both parts of the represented spin increment; a rounded
        // difference must not erase old spin swallowed by a larger impulse.
        for spin in [
            Vec3::new(dl_body[0].hi, dl_body[1].hi, dl_body[2].hi),
            Vec3::new(dl_body[0].lo, dl_body[1].lo, dl_body[2].lo),
        ] {
            let moment = old.pose.orientation.rotate_body_to_world(spin);
            for (sum, value) in angular_change
                .iter_mut()
                .zip([moment.x, moment.y, moment.z])
            {
                *sum = *sum + Dd::from_f64(value);
            }
        }
        let r = [
            old.pose.position_world.x,
            old.pose.position_world.y,
            old.pose.position_world.z,
        ]
        .map(Dd::from_f64);
        for d in 0..3 {
            let b = (d + 1) % 3;
            let c = (d + 2) % 3;
            angular_change[d] = angular_change[d] + r[b] * dp[c] - r[c] * dp[b];
        }
        // Retain the original local arm even when adding it to a distant
        // world origin would round the material-point coordinate away.
        for moment in [
            old.pose
                .orientation
                .rotate_body_to_world(event.angular_impulse_body),
            old.pose.position_world.cross(event.impulse_world),
        ] {
            for (sum, value) in angular_impulse
                .iter_mut()
                .zip([moment.x, moment.y, moment.z])
            {
                *sum = *sum + Dd::from_f64(value);
            }
        }
        let before = event.point_kinematics_before;
        let after = event.point_kinematics_after;
        old.accumulate_kinetic_energy_change(properties, new, &mut kinetic_change)?;
        supplied_work.add(
            before.point_velocity_world,
            after.point_velocity_world,
            [
                event.impulse_world.x,
                event.impulse_world.y,
                event.impulse_world.z,
            ]
            .map(Dd::from_f64),
        );
    }
    let as_vector =
        |values: [Dd; 3]| Vec3::new(values[0].to_f64(), values[1].to_f64(), values[2].to_f64());
    let linear_momentum_change_world = as_vector(linear_change);
    let angular_impulse_world = as_vector(angular_impulse);
    let angular_momentum_change_world = as_vector(angular_change);
    let angular_momentum_residual_world = as_vector(core::array::from_fn(|i| {
        angular_change[i] - angular_impulse[i]
    }));
    if !linear_momentum_change_world.is_finite() {
        return Err(DynamicsError::NonFinite(
            "action_reaction.linear_momentum_change_world",
        ));
    }
    if !angular_impulse_world.is_finite()
        || !angular_momentum_change_world.is_finite()
        || !angular_momentum_residual_world.is_finite()
    {
        return Err(DynamicsError::NonFinite("action_reaction.angular_momentum"));
    }
    let kinetic_energy_change_j = finite_derived(
        kinetic_change.total().to_f64(),
        "action_reaction.kinetic_energy_change_j",
    )?;
    let impulse_work_j = finite_derived(
        supplied_work.total().to_f64(),
        "action_reaction.impulse_work_j",
    )?;
    let work_energy_residual_j = finite_derived(
        kinetic_change.difference(supplied_work).to_f64(),
        "action_reaction.work_energy_residual_j",
    )?;
    Ok(ActionReactionImpulseReceipt {
        first,
        second,
        impulse_balance_world,
        linear_momentum_change_world,
        angular_impulse_world,
        angular_momentum_change_world,
        angular_momentum_residual_world,
        kinetic_energy_change_j,
        impulse_work_j,
        work_energy_residual_j,
    })
}

/// External wrench held over one rigid-body step, with mixed-frame storage.
///
/// `force_world` is expressed in world axes and `torque_body` is the moment
/// about the center of mass expressed in body axes. Both components of
/// [`fs_ga::Wrench`] share a frame, so convert them explicitly when creating
/// this type. The held body-frame torque co-rotates with the body.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Wrench {
    /// Applied force in newtons, expressed in the world frame.
    pub force_world: Vec3,
    /// Applied torque in newton metres, expressed in the declared body frame.
    pub torque_body: Vec3,
}

impl Wrench {
    /// The zero wrench.
    pub const ZERO: Self = Self::from_world_force_body_torque(Vec3::ZERO, Vec3::ZERO);

    /// Constructs a wrench already expressed in the stored world/body frames.
    #[must_use]
    pub const fn from_world_force_body_torque(force_world: Vec3, torque_body: Vec3) -> Self {
        Self {
            force_world,
            torque_body,
        }
    }

    /// Converts a force and COM torque expressed in world axes at `orientation`.
    ///
    /// The orientation maps body axes to world axes. The conversion rotates
    /// only the torque and preserves its reference point.
    #[must_use]
    pub fn from_world_wrench(
        force_world: Vec3,
        torque_world: Vec3,
        orientation: UnitQuaternion,
    ) -> Self {
        Self::from_world_force_body_torque(
            force_world,
            orientation.rotate_world_to_body(torque_world),
        )
    }

    /// Converts a force and COM torque expressed in body axes at `orientation`.
    ///
    /// The orientation maps body axes to world axes. The conversion rotates
    /// only the force and preserves the torque's reference point.
    #[must_use]
    pub fn from_body_wrench(
        force_body: Vec3,
        torque_body: Vec3,
        orientation: UnitQuaternion,
    ) -> Self {
        Self::from_world_force_body_torque(
            orientation.rotate_body_to_world(force_body),
            torque_body,
        )
    }

    fn validate(self) -> Result<(), DynamicsError> {
        if !self.force_world.is_finite() {
            return Err(DynamicsError::NonFinite("wrench.force_world"));
        }
        if !self.torque_body.is_finite() {
            return Err(DynamicsError::NonFinite("wrench.torque_body"));
        }
        Ok(())
    }
}

/// A uniform gravitational acceleration in the world frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gravity {
    /// Acceleration in m/s², expressed in the world frame.
    acceleration_world: Vec3,
}

impl Gravity {
    /// No gravitational acceleration.
    pub const ZERO: Self = Self {
        acceleration_world: Vec3::ZERO,
    };

    /// Validates a gravitational acceleration.
    pub fn new(acceleration_world: Vec3) -> Result<Self, DynamicsError> {
        if !acceleration_world.is_finite() {
            return Err(DynamicsError::NonFinite("gravity.acceleration_world"));
        }
        Ok(Self { acceleration_world })
    }

    /// Returns world-frame gravitational acceleration.
    #[must_use]
    pub const fn acceleration_world(self) -> Vec3 {
        self.acceleration_world
    }

    fn validate(self) -> Result<(), DynamicsError> {
        Self::new(self.acceleration_world).map(|_| ())
    }
}

/// Conservation and balance diagnostics evaluated at one state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicsDiagnostics {
    /// Translational kinetic energy in joules.
    pub translational_kinetic_energy: f64,
    /// Rotational kinetic energy in joules.
    pub rotational_kinetic_energy: f64,
    /// Potential energy of uniform gravity, using zero at the world origin.
    pub gravitational_potential_energy: f64,
    /// Total mechanical energy in joules.
    pub mechanical_energy: f64,
    /// Linear momentum in the world frame.
    pub linear_momentum_world: Vec3,
    /// Total angular momentum about the world origin, in the world frame.
    pub angular_momentum_world: Vec3,
}

/// A completed fixed step and its before/after diagnostics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepReceipt {
    /// Fixed duration in seconds.
    pub duration_seconds: f64,
    /// State before the step.
    pub state_before: RigidBodyState,
    /// State after the step.
    pub state_after: RigidBodyState,
    /// Diagnostics before the step.
    pub diagnostics_before: DynamicsDiagnostics,
    /// Diagnostics after the step.
    pub diagnostics_after: DynamicsDiagnostics,
    /// Signed applied work, conservative gravity transfer, actual storage
    /// changes and the remaining numerical energy defect for this step.
    pub work: StepWorkDiagnostics,
}

/// Result of advancing a sequence of complete fixed steps.
#[derive(Clone, Debug, PartialEq)]
pub enum AdvanceOutcome {
    /// Every requested step was completed.
    Completed {
        /// Number of completed steps.
        completed_steps: usize,
        /// Diagnostics after the final state.
        final_diagnostics: DynamicsDiagnostics,
    },
    /// Cancellation was observed before the next whole step began.
    Cancelled {
        /// Number of complete steps committed before cancellation.
        completed_steps: usize,
        /// Diagnostics of the last fully committed state.
        final_diagnostics: DynamicsDiagnostics,
    },
}

/// Deterministic fixed-step integrator for smooth, unconstrained rigid bodies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidBodyIntegrator {
    gravity: Gravity,
}

impl RigidBodyIntegrator {
    /// Creates an integrator with the specified uniform gravity.
    #[must_use]
    pub const fn new(gravity: Gravity) -> Self {
        Self { gravity }
    }

    /// Returns the configured gravity.
    #[must_use]
    pub const fn gravity(self) -> Gravity {
        self.gravity
    }

    /// Evaluates energy and world-frame momentum diagnostics.
    #[must_use]
    pub fn diagnostics(
        self,
        state: RigidBodyState,
        properties: MassProperties,
    ) -> Result<DynamicsDiagnostics, DynamicsError> {
        self.gravity.validate()?;
        state.validate()?;
        properties.validate()?;
        let translational_kinetic_energy = finite_derived(
            state.linear_momentum_world.norm_squared() / (2.0 * properties.mass),
            "diagnostics.translational_kinetic_energy",
        )?;
        let angular_velocity_body = properties.angular_velocity_body(state.angular_momentum_body);
        if !angular_velocity_body.is_finite() {
            return Err(DynamicsError::NonFinite(
                "diagnostics.angular_velocity_body",
            ));
        }
        let rotational_kinetic_energy = finite_derived(
            0.5 * state.angular_momentum_body.dot(angular_velocity_body),
            "diagnostics.rotational_kinetic_energy",
        )?;
        let gravitational_potential_energy = finite_derived(
            -properties.mass
                * self
                    .gravity
                    .acceleration_world
                    .dot(state.pose.position_world),
            "diagnostics.gravitational_potential_energy",
        )?;
        let linear_angular_momentum_world = state
            .pose
            .orientation
            .rotate_body_to_world(state.angular_momentum_body);
        let orbital_angular_momentum_world =
            state.pose.position_world.cross(state.linear_momentum_world);
        let angular_momentum_world =
            orbital_angular_momentum_world.add(linear_angular_momentum_world);
        if !angular_momentum_world.is_finite() {
            return Err(DynamicsError::NonFinite(
                "diagnostics.angular_momentum_world",
            ));
        }
        Ok(DynamicsDiagnostics {
            translational_kinetic_energy,
            rotational_kinetic_energy,
            gravitational_potential_energy,
            mechanical_energy: finite_derived(
                translational_kinetic_energy
                    + rotational_kinetic_energy
                    + gravitational_potential_energy,
                "diagnostics.mechanical_energy",
            )?,
            linear_momentum_world: state.linear_momentum_world,
            angular_momentum_world,
        })
    }

    /// Performs one deterministic, second-order energy/momentum midpoint step.
    ///
    /// Force and body-frame torque are constant over this step. The implicit
    /// Euler-top solve satisfies `delta K_rot = dt * tau.dot(omega_mid)`; its
    /// Cayley attitude update preserves world angular momentum when torque is
    /// zero, to nonlinear-solve tolerance and roundoff. Spherical bodies and
    /// single-principal-axis rotations retain the exact exponential update.
    /// No contact, constraint, or collision query is performed. A failed or
    /// unconverged candidate leaves no mutable state because this method returns
    /// a new state only in a successful receipt. Energy preservation does not
    /// remove the need for timestep refinement of phase and orientation.
    pub fn step(
        self,
        state: RigidBodyState,
        properties: MassProperties,
        wrench: Wrench,
        duration_seconds: f64,
    ) -> Result<StepReceipt, DynamicsError> {
        self.step_with_attitude(state, properties, wrench, duration_seconds, false)
    }

    /// Advance with the original implicit Euler-top solve and a Cayley attitude
    /// update in every case, including spherical and single-axis rotation.
    ///
    /// This explicitly selected chart makes `c_body = dt * omega_mid` the
    /// finite rotation increment conjugate to body torque work. For the
    /// arithmetic rotation average `Rbar = (R0 + R1)/2`, the actual spatial
    /// angular impulse is `dt * Rbar * torque_body`. A geometric work owner
    /// supplying a spatial moment must therefore pull it back with `Rbar^-1`,
    /// not with a normalized midpoint orientation. No energy or momentum is
    /// projected, and the original full inertia and refusal semantics remain.
    ///
    /// Callers must bound the Cayley increment and refine near a half-turn;
    /// this method does not claim exact constant-axis angular phase. The
    /// default [`Self::step`] retains its exact exponential special cases.
    pub fn step_cayley(
        self,
        state: RigidBodyState,
        properties: MassProperties,
        wrench: Wrench,
        duration_seconds: f64,
    ) -> Result<StepReceipt, DynamicsError> {
        self.step_with_attitude(state, properties, wrench, duration_seconds, true)
    }

    fn step_with_attitude(
        self,
        state: RigidBodyState,
        properties: MassProperties,
        wrench: Wrench,
        duration_seconds: f64,
        use_cayley_everywhere: bool,
    ) -> Result<StepReceipt, DynamicsError> {
        if !duration_seconds.is_finite() || duration_seconds <= 0.0 {
            return Err(DynamicsError::InvalidStepDuration);
        }
        self.gravity.validate()?;
        state.validate()?;
        properties.validate()?;
        wrench.validate()?;
        let diagnostics_before = self.diagnostics(state, properties)?;
        let total_force_world = verlet::resultant_force(
            wrench.force_world,
            verlet::weight(self.gravity.acceleration_world(), properties.mass),
        );
        let linear_momentum_mid = verlet::add_half_impulse(
            verlet::lifted(state.linear_momentum_world),
            total_force_world,
            duration_seconds,
        );
        let position_after = verlet::drift_position(
            state.pose.position_world,
            linear_momentum_mid,
            properties.mass,
            duration_seconds,
            "midpoint.drift_scale",
            "midpoint.position_after",
        )?;
        let linear_momentum_after = verlet::rounded(
            verlet::add_impulse(
                verlet::lifted(state.linear_momentum_world),
                total_force_world,
                duration_seconds,
            ),
            "midpoint.linear_momentum_after",
        )?;

        let (angular_momentum_after, orientation_after) = implicit_rotation_step(
            state.angular_momentum_body,
            state.pose.orientation,
            properties,
            wrench.torque_body,
            duration_seconds,
            use_cayley_everywhere,
        )?;

        let state_after = RigidBodyState::new(
            Pose::new(position_after, orientation_after)?,
            linear_momentum_after,
            angular_momentum_after,
        )?;
        let diagnostics_after = self.diagnostics(state_after, properties)?;
        let torque_work = work::angular_torque_work(
            properties,
            verlet::lifted(state.angular_momentum_body),
            verlet::lifted(angular_momentum_after),
            wrench.torque_body,
            duration_seconds,
            1.0,
        );
        let work = work::finish(
            state,
            state_after,
            properties,
            self.gravity,
            wrench.force_world,
            wrench.force_world,
            torque_work,
        )?;
        Ok(StepReceipt {
            duration_seconds,
            state_before: state,
            state_after,
            diagnostics_before,
            diagnostics_after,
            work,
        })
    }

    /// Performs one explicit second-order symplectic free-rotation step.
    ///
    /// This alternative to [`Self::step`] avoids its nonlinear solve, preserves
    /// angular momentum, and integrates symmetric tops exactly. Asymmetric-body
    /// energy has a bounded second-order defect instead of exact preservation.
    ///
    /// Force and torque are constant over this step. No contact, constraint, or
    /// collision query is performed. A failed validation leaves no mutable state
    /// because this method returns a new state in its receipt.
    ///
    /// Translation is exact for the declared constant world force. Two body
    /// torque half-kicks surround a symmetric, momentum-preserving free-rotation
    /// map. The free map is exact for spherical and axisymmetric inertia;
    /// asymmetric inertia uses a second-order Hamiltonian splitting with bounded
    /// energy error at adequately resolved fixed steps, rather than secular
    /// Runge--Kutta drift. No conservation claim is made for external torque.
    pub fn step_symplectic(
        self,
        state: RigidBodyState,
        properties: MassProperties,
        wrench: Wrench,
        duration_seconds: f64,
    ) -> Result<StepReceipt, DynamicsError> {
        self.begin_verlet(state, properties, wrench, duration_seconds)?
            .finish(wrench)
    }

    /// Advance pose-dependent loads with symmetric endpoint kicks and the
    /// original full-inertia free-rotation map.
    ///
    /// `wrench_before` must be evaluated at `state`. After its half-kick and a
    /// full translation/rotation drift, `endpoint_load` receives the candidate
    /// endpoint pose with the half-kicked momenta. Its wrench supplies the
    /// final half-kick. Both wrenches exclude the gravity owned by this
    /// integrator; torques use the body coordinates of their own endpoint.
    /// The callback's auxiliary value is returned only with a complete step,
    /// letting a geometry/material owner retain its original load receipt.
    ///
    /// For smooth configuration-dependent loads this is a second-order
    /// velocity-Verlet splitting. The native free map preserves momentum;
    /// energy is not exact and phase still requires timestep refinement.
    /// Velocity-dependent loads,
    /// discontinuous force switches and adaptive timesteps require their own
    /// order/stability analysis. The callback must not commit mutable external
    /// histories before the whole composing operation accepts its candidate.
    ///
    /// Free drift preserves spin plus orbital angular momentum. Applied world
    /// angular impulse is the sum of the two endpoint force moments and rotated
    /// body-torque half-impulses, not one old body torque held while the body
    /// turns. No momentum projection, new pose owner or allocation is used.
    pub fn step_verlet_with<T, E>(
        self,
        state: RigidBodyState,
        properties: MassProperties,
        wrench_before: Wrench,
        duration_seconds: f64,
        endpoint_load: impl FnOnce(RigidBodyState) -> Result<(Wrench, T), E>,
    ) -> Result<(StepReceipt, T), E>
    where
        E: From<DynamicsError>,
    {
        let stage = self.begin_verlet(state, properties, wrench_before, duration_seconds)?;
        let (wrench_after, endpoint) = endpoint_load(stage.drifted_state())?;
        Ok((stage.finish(wrench_after)?, endpoint))
    }

    /// Performs one deterministic kick-drift Lie-group step.
    ///
    /// The supplied wrench is evaluated before this method is called. Linear
    /// and body angular momenta receive the complete kick before position and
    /// attitude drift with the updated momenta. Consequently, when a caller
    /// re-evaluates a conservative position force after every accepted step,
    /// the translational map is the symplectic-Euler map rather than the
    /// secularly unstable explicit Taylor map. Rotation receives a body torque
    /// kick followed by the momentum-preserving free rotation of
    /// [`Self::step_symplectic`]. The forced composition is first order;
    /// torque-free rotation retains the symmetric second-order map.
    /// Contact active sets, force evaluation, convergence, and energy auditing
    /// remain responsibilities of the composing solver.
    pub fn step_kick_drift(
        self,
        state: RigidBodyState,
        properties: MassProperties,
        wrench: Wrench,
        duration_seconds: f64,
    ) -> Result<StepReceipt, DynamicsError> {
        if !duration_seconds.is_finite() || duration_seconds <= 0.0 {
            return Err(DynamicsError::InvalidStepDuration);
        }
        self.gravity.validate()?;
        state.validate()?;
        properties.validate()?;
        wrench.validate()?;
        let diagnostics_before = self.diagnostics(state, properties)?;
        let total_force_world = verlet::resultant_force(
            wrench.force_world,
            verlet::weight(self.gravity.acceleration_world(), properties.mass),
        );
        let linear_kicked = verlet::add_impulse(
            verlet::lifted(state.linear_momentum_world),
            total_force_world,
            duration_seconds,
        );
        let linear_momentum_after =
            verlet::rounded(linear_kicked, "kick_drift.linear_momentum_after")?;
        let position_after = verlet::drift_position(
            state.pose.position_world,
            linear_kicked,
            properties.mass,
            duration_seconds,
            "kick_drift.drift_scale",
            "kick_drift.position_after",
        )?;

        let angular_momentum_kicked = verlet::add_impulse(
            verlet::lifted(state.angular_momentum_body),
            verlet::lifted(wrench.torque_body),
            duration_seconds,
        );
        let (orientation_after, angular_drifted) = free_rotation_step_compensated(
            state.pose.orientation,
            angular_momentum_kicked,
            properties,
            duration_seconds,
        )?;
        let angular_momentum_after =
            verlet::rounded(angular_drifted, "kick_drift.angular_momentum_after")?;

        let state_after = RigidBodyState::new(
            Pose::new(position_after, orientation_after)?,
            linear_momentum_after,
            angular_momentum_after,
        )?;
        let diagnostics_after = self.diagnostics(state_after, properties)?;
        let torque_work = work::angular_torque_work(
            properties,
            verlet::lifted(state.angular_momentum_body),
            angular_momentum_kicked,
            wrench.torque_body,
            duration_seconds,
            1.0,
        );
        let work = work::finish(
            state,
            state_after,
            properties,
            self.gravity,
            wrench.force_world,
            wrench.force_world,
            torque_work,
        )?;
        Ok(StepReceipt {
            duration_seconds,
            state_before: state,
            state_after,
            diagnostics_before,
            diagnostics_after,
            work,
        })
    }

    /// Advances at most `step_count` fixed steps and observes cancellation only
    /// at whole-step boundaries. A cancellation result therefore never contains
    /// a partially applied force, torque, orientation, or diagnostics update.
    pub fn advance<F>(
        self,
        state: &mut RigidBodyState,
        properties: MassProperties,
        wrench: Wrench,
        duration_seconds: f64,
        step_count: usize,
        mut is_cancelled: F,
    ) -> Result<AdvanceOutcome, DynamicsError>
    where
        F: FnMut(usize) -> bool,
    {
        for completed_steps in 0..step_count {
            if is_cancelled(completed_steps) {
                return Ok(AdvanceOutcome::Cancelled {
                    completed_steps,
                    final_diagnostics: self.diagnostics(*state, properties)?,
                });
            }
            *state = self
                .step(*state, properties, wrench, duration_seconds)?
                .state_after;
        }
        Ok(AdvanceOutcome::Completed {
            completed_steps: step_count,
            final_diagnostics: self.diagnostics(*state, properties)?,
        })
    }
}

fn finite_derived(value: f64, field: &'static str) -> Result<f64, DynamicsError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(DynamicsError::NonFinite(field))
    }
}

fn unit_direction(direction_world: Vec3) -> Result<Vec3, DynamicsError> {
    if !direction_world.is_finite() {
        return Err(DynamicsError::NonFinite("direction_world"));
    }
    let scale = direction_world
        .x
        .abs()
        .max(direction_world.y.abs())
        .max(direction_world.z.abs());
    if scale == 0.0 {
        return Err(DynamicsError::InvalidDirection);
    }
    let scaled = Vec3::new(
        direction_world.x / scale,
        direction_world.y / scale,
        direction_world.z / scale,
    );
    let norm = scaled.dot(scaled).sqrt();
    if !norm.is_finite() || norm == 0.0 {
        return Err(DynamicsError::InvalidDirection);
    }
    Ok(scaled.scale(norm.recip()))
}

// Implicit midpoint preserves both quadratic Euler-top invariants. The SAME
// midpoint must update attitude with Cayley, not exp: writing W = dt/2 [omega]x,
// (I + W)L1 = (I - W)L0 for zero torque, so Cayley(dt omega) L1 = L0.
// For applied body torque, dotting the midpoint equation with omega gives
// K1 - K0 = dt tau.omega. No projection/rescaling injects or removes energy.
fn implicit_rotation_step(
    before: Vec3,
    orientation: UnitQuaternion,
    properties: MassProperties,
    torque: Vec3,
    h: f64,
    use_cayley_everywhere: bool,
) -> Result<(Vec3, UnitQuaternion), DynamicsError> {
    if properties.principal_to_body != UnitQuaternion::IDENTITY {
        let (principal_after, principal_increment) = implicit_rotation_step(
            properties.to_principal(before),
            UnitQuaternion::IDENTITY,
            properties.principal_properties(),
            properties.to_principal(torque),
            h,
            use_cayley_everywhere,
        )?;
        let increment = properties.increment_in_body(principal_increment)?;
        let q = orientation.multiply(increment);
        return Ok((
            properties.from_principal(principal_after),
            UnitQuaternion::new(q.w, q.x, q.y, q.z)?,
        ));
    }
    let impulse = torque.scale(h);
    if !impulse.is_finite() {
        return Err(DynamicsError::NonFinite("rotational.torque_impulse"));
    }
    let inertia = properties.principal_inertia_body;
    let spherical = inertia.x == inertia.y && inertia.y == inertia.z;
    let single_axis = [
        (before.x, torque.x),
        (before.y, torque.y),
        (before.z, torque.z),
    ]
    .into_iter()
    .filter(|&(l, t)| l != 0.0 || t != 0.0)
    .count()
        <= 1;
    if spherical || single_axis {
        // No gyroscopic term. The default retains exact constant-axis spin;
        // geometric work owners explicitly select the conjugate Cayley chart.
        if use_cayley_everywhere {
            let after = before.add(impulse);
            let mid = before.scale(0.5).add(after.scale(0.5));
            let rotation = properties.angular_velocity_body_checked(mid)?.scale(h);
            let half = rotation.scale(0.5);
            let increment = UnitQuaternion::new(1.0, half.x, half.y, half.z)?;
            let product = orientation.multiply(increment);
            return Ok((
                after,
                UnitQuaternion::new(product.w, product.x, product.y, product.z)?,
            ));
        }
        let before = verlet::lifted(before);
        let after = verlet::rounded(
            verlet::add_impulse(before, verlet::lifted(torque), h),
            "rotational.angular_momentum_after",
        )?;
        let mid = verlet::add_half_impulse(before, verlet::lifted(torque), h);
        // This admitted branch has zero gyroscopic transport. The common
        // free owner evaluates its same midpoint exponential while retaining
        // the impulse and inertia-quotient tails through the attitude phase.
        let (next, _) = free_rotation_step_compensated(orientation, mid, properties, h)?;
        return Ok((after, next));
    }

    let magnitude = |v: Vec3| v.x.abs().max(v.y.abs()).max(v.z.abs());
    let scale = magnitude(before).max(magnitude(impulse));
    let old = [before.x / scale, before.y / scale, before.z / scale];
    let rhs = [
        old[0] + 0.5 * (impulse.x / scale),
        old[1] + 0.5 * (impulse.y / scale),
        old[2] + 0.5 * (impulse.z / scale),
    ];
    let rates = [scale / inertia.x, scale / inertia.y, scale / inertia.z];
    let c = [
        0.5 * h * (rates[2] - rates[1]),
        0.5 * h * (rates[0] - rates[2]),
        0.5 * h * (rates[1] - rates[0]),
    ];
    if c.iter().any(|v| !v.is_finite()) {
        return Err(DynamicsError::NonFinite("rotational.midpoint_coefficients"));
    }
    let residual = |y: [f64; 3]| -> [f64; 3] {
        [
            (-c[0] * y[1]).mul_add(y[2], y[0] - rhs[0]),
            (-c[1] * y[2]).mul_add(y[0], y[1] - rhs[1]),
            (-c[2] * y[0]).mul_add(y[1], y[2] - rhs[2]),
        ]
    };
    let norm = |v: [f64; 3]| v[0].abs().max(v[1].abs()).max(v[2].abs());
    let mut mid = rhs;
    for _ in 0..16 {
        let r = residual(mid);
        let error = norm(r);
        if r.iter().any(|v| !v.is_finite()) {
            return Err(DynamicsError::RotationalSolveFailed);
        }
        if error <= 4.0 * f64::EPSILON * (norm(mid) + norm(rhs)) {
            let after = Vec3::new(
                (2.0 * mid[0] - old[0]) * scale,
                (2.0 * mid[1] - old[1]) * scale,
                (2.0 * mid[2] - old[2]) * scale,
            );
            // Use the actual returned endpoints for the conjugate midpoint.
            let actual_mid = before.scale(0.5).add(after.scale(0.5));
            let omega = properties.angular_velocity_body_checked(actual_mid)?;
            let half_rotation = omega.scale(0.5 * h);
            let increment =
                UnitQuaternion::new(1.0, half_rotation.x, half_rotation.y, half_rotation.z)?;
            let product = orientation.multiply(increment);
            let next = UnitQuaternion::new(product.w, product.x, product.y, product.z)?;
            return Ok((after, next));
        }
        let jacobian = [
            [1.0, -c[0] * mid[2], -c[0] * mid[1]],
            [-c[1] * mid[2], 1.0, -c[1] * mid[0]],
            [-c[2] * mid[1], -c[2] * mid[0], 1.0],
        ];
        let delta = solve_rotation_3(jacobian, r.map(|v| -v))?;
        let mut fraction: f64 = 1.0;
        let mut accepted = false;
        for _ in 0..8 {
            let trial = [
                fraction.mul_add(delta[0], mid[0]),
                fraction.mul_add(delta[1], mid[1]),
                fraction.mul_add(delta[2], mid[2]),
            ];
            let trial_residual = residual(trial);
            if trial_residual.iter().all(|v| v.is_finite()) && norm(trial_residual) < error {
                mid = trial;
                accepted = true;
                break;
            }
            fraction *= 0.5;
        }
        if !accepted {
            return Err(DynamicsError::RotationalSolveFailed);
        }
    }
    Err(DynamicsError::RotationalSolveFailed)
}

// Private fixed-size Newton solve, stack-only and deterministically pivoted.
fn solve_rotation_3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Result<[f64; 3], DynamicsError> {
    let scale = a.iter().flatten().fold(0.0_f64, |s, v| s.max(v.abs()));
    if !scale.is_finite() {
        return Err(DynamicsError::RotationalSolveFailed);
    }
    for k in 0..3 {
        let mut pivot = k;
        for i in k + 1..3 {
            if a[i][k].abs() > a[pivot][k].abs() {
                pivot = i;
            }
        }
        if !a[pivot][k].is_finite() || a[pivot][k].abs() <= 32.0 * f64::EPSILON * scale {
            return Err(DynamicsError::RotationalSolveFailed);
        }
        a.swap(k, pivot);
        b.swap(k, pivot);
        for i in k + 1..3 {
            let factor = a[i][k] / a[k][k];
            for j in k + 1..3 {
                a[i][j] = (-factor).mul_add(a[k][j], a[i][j]);
            }
            b[i] = (-factor).mul_add(b[k], b[i]);
        }
    }
    let mut x = [0.0; 3];
    for i in (0..3).rev() {
        let mut value = b[i];
        for j in i + 1..3 {
            value = (-a[i][j]).mul_add(x[j], value);
        }
        x[i] = value / a[i][i];
        if !x[i].is_finite() {
            return Err(DynamicsError::RotationalSolveFailed);
        }
    }
    Ok(x)
}

/// Exact principal-frame Jacobian `J_L` of the implicit midpoint rotational
/// momentum equation `L_mid - (h/2) (I^-1 L_mid x L_mid) = L_0 + (h/2) tau`,
/// so `d(omega_mid_principal) / d(tau_principal) = (h/2) I_p^-1 J_L^-1`.
pub(crate) fn midpoint_rotation_tangent(
    before: Vec3,
    orientation: UnitQuaternion,
    properties: MassProperties,
    torque: Vec3,
    h: f64,
    direction: Vec3,
    adjoint: bool,
) -> Result<Vec3, DynamicsError> {
    if !h.is_finite() || h <= 0.0 {
        return Err(DynamicsError::InvalidStepDuration);
    }
    properties.validate()?;
    if !before.is_finite() || !torque.is_finite() || !direction.is_finite() {
        return Err(DynamicsError::NonFinite("rotational.tangent_input"));
    }
    let (after_body, _) = implicit_rotation_step(before, orientation, properties, torque, h, false)?;
    let mid_p = properties.to_principal(before.scale(0.5).add(after_body.scale(0.5)));
    let inertia = properties.principal_inertia_body;
    let inv_i = [1.0 / inertia.x, 1.0 / inertia.y, 1.0 / inertia.z];
    let a = [
        0.5 * h * (inv_i[2] - inv_i[1]),
        0.5 * h * (inv_i[0] - inv_i[2]),
        0.5 * h * (inv_i[1] - inv_i[0]),
    ];
    let jac = [
        [1.0, -a[0] * mid_p.z, -a[0] * mid_p.y],
        [-a[1] * mid_p.z, 1.0, -a[1] * mid_p.x],
        [-a[2] * mid_p.y, -a[2] * mid_p.x, 1.0],
    ];
    let dir_p = properties.to_principal(direction);
    let out_p = if adjoint {
        let jac_t = [
            [jac[0][0], jac[1][0], jac[2][0]],
            [jac[0][1], jac[1][1], jac[2][1]],
            [jac[0][2], jac[1][2], jac[2][2]],
        ];
        let rhs = [dir_p.x * inv_i[0], dir_p.y * inv_i[1], dir_p.z * inv_i[2]];
        let z = solve_rotation_3(jac_t, rhs)?;
        Vec3::new(0.5 * h * z[0], 0.5 * h * z[1], 0.5 * h * z[2])
    } else {
        let rhs = [0.5 * h * dir_p.x, 0.5 * h * dir_p.y, 0.5 * h * dir_p.z];
        let dl = solve_rotation_3(jac, rhs)?;
        Vec3::new(dl[0] * inv_i[0], dl[1] * inv_i[1], dl[2] * inv_i[2])
    };
    let out_body = properties.from_principal(out_p);
    if !out_body.is_finite() {
        return Err(DynamicsError::NonFinite("rotational.tangent_output"));
    }
    Ok(out_body)
}

fn free_rotation_step_compensated(
    orientation: UnitQuaternion,
    momentum: [Dd; 3],
    properties: MassProperties,
    duration_seconds: f64,
) -> Result<(UnitQuaternion, [Dd; 3]), DynamicsError> {
    free_rotation_step_compensated_order(orientation, momentum, properties, duration_seconds, false)
}

fn free_rotation_step_compensated_order(
    orientation: UnitQuaternion,
    momentum: [Dd; 3],
    properties: MassProperties,
    duration_seconds: f64,
    fourth_order: bool,
) -> Result<(UnitQuaternion, [Dd; 3]), DynamicsError> {
    properties.angular_velocity_body_checked(verlet::rounded(
        momentum,
        "free_rotation.angular_momentum",
    )?)?;
    let rotation = |q: UnitQuaternion| {
        fs_ga::So3::try_from_quat(fs_ga::Quat {
            w: q.w,
            x: q.x,
            y: q.y,
            z: q.z,
        })
        .map_err(|_| DynamicsError::InvalidOrientation)
    };
    let moments = properties.principal_inertia_body;
    let free_step = if fourth_order {
        fs_time::lie::compensated::rigid_body_momentum_step_fourth_order_in_frame
    } else {
        fs_time::lie::compensated::rigid_body_momentum_step_in_frame
    };
    let (next, momentum) = free_step(
        rotation(orientation)?,
        momentum,
        fs_ga::Vec3::new(moments.x, moments.y, moments.z),
        rotation(properties.principal_to_body)?,
        duration_seconds,
    )
    .map_err(|_| DynamicsError::NonFinite("free_rotation"))?;
    let q = next.as_quat();
    // The cached principal frame and common time owner advance one paired
    // attitude/momentum map. Only the established MBD pose boundary rounds.
    Ok((UnitQuaternion::new(q.w, q.x, q.y, q.z)?, momentum))
}

fn free_rotation_step(
    orientation: UnitQuaternion,
    momentum: Vec3,
    properties: MassProperties,
    duration_seconds: f64,
) -> Result<(UnitQuaternion, Vec3), DynamicsError> {
    properties.angular_velocity_body_checked(momentum)?;
    let rotation = |q: UnitQuaternion| {
        fs_ga::So3::try_from_quat(fs_ga::Quat {
            w: q.w,
            x: q.x,
            y: q.y,
            z: q.z,
        })
        .map_err(|_| DynamicsError::InvalidOrientation)
    };
    let moments = properties.principal_inertia_body;
    // Reuse the already admitted principal frame: no eigensolve, velocity
    // round trip, or second rigid-top splitting belongs in the MBD adapter.
    // Zero internal momentum selects fs-time's rigid-body Hamiltonian drift.
    let inertia = fs_time::lie::gyrostat::InertiaTensor3::from_principal(
        fs_ga::Vec3::new(moments.x, moments.y, moments.z),
        rotation(properties.principal_to_body)?,
    )
    .map_err(|_| DynamicsError::InvalidInertiaTensor)?;
    let (next, momentum) = inertia
        .momentum_step(
            rotation(orientation)?,
            fs_ga::Vec3::new(momentum.x, momentum.y, momentum.z),
            fs_ga::Vec3::new(0.0, 0.0, 0.0),
            duration_seconds,
        )
        .map_err(|_| DynamicsError::NonFinite("free_rotation"))?;
    let q = next.as_quat();
    // Keep the original MBD normalized/canonical transport boundary. The
    // common time owner advances orientation and momentum as one paired map.
    Ok((
        UnitQuaternion::new(q.w, q.x, q.y, q.z)?,
        Vec3::new(momentum.x, momentum.y, momentum.z),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPSILON: f64 = 1e-10;

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected:.16e}, got {actual:.16e}, tolerance {tolerance:.16e}"
        );
    }

    fn disc_properties() -> MassProperties {
        // A generic axisymmetric disc in its center-of-mass principal frame.
        MassProperties::new(2.0, Vec3::ZERO, Vec3::new(0.25, 0.25, 0.5)).unwrap()
    }

    fn state() -> RigidBodyState {
        RigidBodyState::new(Pose::identity(), Vec3::ZERO, Vec3::ZERO).unwrap()
    }

    #[test]
    fn rejects_nonphysical_mass_and_inertia() {
        assert_eq!(
            MassProperties::new(0.0, Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0)),
            Err(DynamicsError::InvalidMass)
        );
        assert_eq!(
            MassProperties::new(1.0, Vec3::ZERO, Vec3::new(1.0, 1.0, -1.0)),
            Err(DynamicsError::InvalidPrincipalInertia)
        );
        assert_eq!(
            MassProperties::new(1.0, Vec3::ZERO, Vec3::new(3.0, 1.0, 1.0)),
            Err(DynamicsError::InconsistentPrincipalInertia)
        );
        assert_eq!(
            MassProperties::new(1.0, Vec3::new(0.1, 0.0, 0.0), Vec3::new(1.0, 1.0, 1.0)),
            Err(DynamicsError::UnsupportedReferenceOffset)
        );
    }

    #[test]
    fn quaternion_sign_is_canonical_and_rotation_is_correct() {
        let positive = UnitQuaternion::new(0.0, 0.0, 0.0, 1.0).unwrap();
        let negative = UnitQuaternion::new(0.0, 0.0, 0.0, -2.0).unwrap();
        assert_eq!(positive, negative);
        let rotated = positive.rotate_body_to_world(Vec3::new(1.0, 0.0, 0.0));
        assert_close(rotated.x, -1.0, EPSILON);
        assert_close(rotated.y, 0.0, EPSILON);
    }

    #[test]
    fn wrench_constructors_preserve_mixed_frames_and_round_trip() {
        let orientation =
            UnitQuaternion::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), core::f64::consts::FRAC_PI_2)
                .unwrap();
        // G0: use a known 90-degree rotation to check each conversion's
        // direction independently of the round trip.
        let force_body = Vec3::new(2.0, 3.0, 4.0);
        let force_world = Vec3::new(-3.0, 2.0, 4.0);
        let torque_body = Vec3::new(-5.0, 6.0, -7.0);
        let torque_world = Vec3::new(-6.0, -5.0, -7.0);
        let mixed = Wrench::from_world_force_body_torque(force_world, torque_body);
        assert_eq!(mixed.force_world, force_world);
        assert_eq!(mixed.torque_body, torque_body);

        let from_world = Wrench::from_world_wrench(force_world, torque_world, orientation);
        let from_body = Wrench::from_body_wrench(force_body, torque_body, orientation);
        assert_eq!(from_world.force_world, mixed.force_world);
        assert_eq!(from_body.torque_body, mixed.torque_body);
        assert!(from_world.torque_body.sub(mixed.torque_body).norm_squared() <= 1.0e-26);
        assert!(from_body.force_world.sub(mixed.force_world).norm_squared() <= 1.0e-26);

        let recovered_world = orientation.rotate_body_to_world(from_world.torque_body);
        let recovered_body = orientation.rotate_world_to_body(from_body.force_world);
        assert!(recovered_world.sub(torque_world).norm_squared() <= 1.0e-26);
        assert!(recovered_body.sub(force_body).norm_squared() <= 1.0e-26);
    }

    #[test]
    fn canonical_quaternion_replay_preserves_bits_without_renormalizing() {
        for angle in [0.0, 0.1, 0.7, 1.3, core::f64::consts::PI] {
            let original =
                UnitQuaternion::from_axis_angle(Vec3::new(1.0, -2.0, 3.0), angle).unwrap();
            let replayed =
                UnitQuaternion::from_canonical_components(original.components()).unwrap();
            assert_eq!(
                replayed.components().map(f64::to_bits),
                original.components().map(f64::to_bits)
            );
        }

        assert_eq!(
            UnitQuaternion::from_canonical_components([-1.0, 0.0, 0.0, 0.0]),
            Err(DynamicsError::InvalidOrientation)
        );
        assert_eq!(
            UnitQuaternion::from_canonical_components([1.0 + 1.0e-10, 0.0, 0.0, 0.0]),
            Err(DynamicsError::InvalidOrientation)
        );
    }

    #[test]
    fn right_handed_z_rotation_and_composition_match_known_oracles() {
        let quarter_turn =
            UnitQuaternion::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), core::f64::consts::FRAC_PI_2)
                .unwrap();
        let rotated = quarter_turn.rotate_body_to_world(Vec3::new(1.0, 0.0, 0.0));
        assert_close(rotated.x, 0.0, EPSILON);
        assert_close(rotated.y, 1.0, EPSILON);
        assert_close(rotated.z, 0.0, EPSILON);

        let half_turn = quarter_turn
            .right_exp(Vec3::new(0.0, 0.0, core::f64::consts::FRAC_PI_2))
            .unwrap();
        let composed = half_turn.rotate_body_to_world(Vec3::new(1.0, 0.0, 0.0));
        assert_close(composed.x, -1.0, EPSILON);
        assert_close(composed.y, 0.0, EPSILON);
        assert_close(composed.z, 0.0, EPSILON);
    }

    #[test]
    fn scaled_normalization_admits_extreme_finite_quaternion_axis_and_rotation_inputs() {
        let huge = UnitQuaternion::new(f64::MAX, f64::MAX, -f64::MAX, f64::MAX).unwrap();
        for component in huge.components() {
            assert!(component.is_finite());
        }
        let tiny = f64::from_bits(1);
        let tiny_quaternion = UnitQuaternion::new(tiny, -tiny, tiny, -tiny).unwrap();
        for component in tiny_quaternion.components() {
            assert!(component.is_finite());
        }
        let huge_axis = UnitQuaternion::from_axis_angle(
            Vec3::new(f64::MAX, 0.5 * f64::MAX, -0.25 * f64::MAX),
            core::f64::consts::FRAC_PI_2,
        )
        .unwrap();
        assert!(
            huge_axis
                .rotate_body_to_world(Vec3::new(1.0, 0.0, 0.0))
                .is_finite()
        );
        let huge_rotation = UnitQuaternion::IDENTITY
            .right_exp(Vec3::new(f64::MAX, f64::MAX, f64::MAX))
            .unwrap();
        for component in huge_rotation.components() {
            assert!(component.is_finite());
        }
    }

    #[test]
    fn gravity_matches_the_constant_acceleration_solution() {
        let gravity = Gravity::new(Vec3::new(0.0, 0.0, -9.81)).unwrap();
        let integrator = RigidBodyIntegrator::new(gravity);
        let receipt = integrator
            .step(state(), disc_properties(), Wrench::ZERO, 0.25)
            .unwrap();
        assert_close(
            receipt.state_after.linear_momentum_world().z,
            -4.905,
            EPSILON,
        );
        assert_close(
            receipt.state_after.pose().position_world().z,
            -0.3065625,
            EPSILON,
        );
        assert_close(
            receipt.diagnostics_before.mechanical_energy,
            receipt.diagnostics_after.mechanical_energy,
            EPSILON,
        );
    }

    #[test]
    fn constant_force_and_torque_update_the_declared_momentum_frames() {
        let integrator = RigidBodyIntegrator::new(Gravity::ZERO);
        let wrench = Wrench {
            force_world: Vec3::new(4.0, 0.0, 0.0),
            torque_body: Vec3::new(0.0, 0.0, 3.0),
        };
        let receipt = integrator
            .step(state(), disc_properties(), wrench, 0.5)
            .unwrap();
        assert_close(receipt.state_after.linear_momentum_world().x, 2.0, EPSILON);
        assert_close(receipt.state_after.pose().position_world().x, 0.25, EPSILON);
        assert_close(receipt.state_after.angular_momentum_body().z, 1.5, EPSILON);
    }

    #[test]
    fn kick_drift_has_bounded_energy_for_a_recomputed_harmonic_force() {
        let properties = MassProperties::new(1.0, Vec3::ZERO, Vec3::new(0.25, 0.25, 0.25)).unwrap();
        let integrator = RigidBodyIntegrator::new(Gravity::ZERO);
        let mut current = RigidBodyState::new(
            Pose::new(Vec3::new(1.0, 0.0, 0.0), UnitQuaternion::IDENTITY).unwrap(),
            Vec3::ZERO,
            Vec3::ZERO,
        )
        .unwrap();
        let initial_energy = 0.5;
        let mut maximum_energy_error = 0.0_f64;
        for _ in 0..100_000 {
            let spring_force_x = -current.pose().position_world().x;
            current = integrator
                .step_kick_drift(
                    current,
                    properties,
                    Wrench {
                        force_world: Vec3::new(spring_force_x, 0.0, 0.0),
                        torque_body: Vec3::ZERO,
                    },
                    0.05,
                )
                .unwrap()
                .state_after;
            let velocity_x = current.linear_momentum_world().x;
            let position_x = current.pose().position_world().x;
            let energy = 0.5 * velocity_x * velocity_x + 0.5 * position_x * position_x;
            maximum_energy_error = maximum_energy_error.max((energy - initial_energy).abs());
        }
        assert!(
            maximum_energy_error < 0.013,
            "symplectic-Euler energy envelope drifted by {maximum_energy_error:e}"
        );
    }

    #[test]
    fn torque_free_spherical_body_preserves_energy_and_angular_momentum() {
        let properties = MassProperties::new(3.0, Vec3::ZERO, Vec3::new(2.0, 2.0, 2.0)).unwrap();
        let initial = RigidBodyState::new(
            Pose::identity(),
            Vec3::new(1.0, -2.0, 3.0),
            Vec3::new(2.0, -3.0, 5.0),
        )
        .unwrap();
        let integrator = RigidBodyIntegrator::new(Gravity::ZERO);
        let initial_diagnostics = integrator.diagnostics(initial, properties).unwrap();
        let mut current = initial;
        for _ in 0..1_000 {
            current = integrator
                .step(current, properties, Wrench::ZERO, 0.01)
                .unwrap()
                .state_after;
        }
        let final_diagnostics = integrator.diagnostics(current, properties).unwrap();
        assert_close(
            final_diagnostics.mechanical_energy,
            initial_diagnostics.mechanical_energy,
            2e-12,
        );
        assert_close(
            final_diagnostics.angular_momentum_world.x,
            initial_diagnostics.angular_momentum_world.x,
            2e-12,
        );
        assert_close(
            final_diagnostics.angular_momentum_world.y,
            initial_diagnostics.angular_momentum_world.y,
            2e-12,
        );
        assert_close(
            final_diagnostics.angular_momentum_world.z,
            initial_diagnostics.angular_momentum_world.z,
            2e-12,
        );
    }

    #[test]
    fn axisymmetric_euler_top_phase_has_the_right_sign_and_refines() {
        let properties = MassProperties::new(1.0, Vec3::ZERO, Vec3::new(2.0, 2.0, 3.5)).unwrap();
        let initial_omega = Vec3::new(1.1, 0.0, 0.8);
        let initial = RigidBodyState::new(
            Pose::identity(),
            Vec3::ZERO,
            Vec3::new(
                2.0 * initial_omega.x,
                2.0 * initial_omega.y,
                3.5 * initial_omega.z,
            ),
        )
        .unwrap();
        let integrator = RigidBodyIntegrator::new(Gravity::ZERO);
        let phase_rate = (3.5 - 2.0) * initial_omega.z / 2.0;
        let duration = 1.0;
        let expected = Vec3::new(
            initial_omega.x * (phase_rate * duration).cos(),
            initial_omega.x * (phase_rate * duration).sin(),
            initial_omega.z,
        );

        let mut coarse = initial;
        for _ in 0..100 {
            coarse = integrator
                .step(coarse, properties, Wrench::ZERO, 0.01)
                .unwrap()
                .state_after;
        }
        let mut fine = initial;
        for _ in 0..200 {
            fine = integrator
                .step(fine, properties, Wrench::ZERO, 0.005)
                .unwrap()
                .state_after;
        }
        let coarse_error = properties
            .angular_velocity_body(coarse.angular_momentum_body())
            .sub(expected)
            .stable_norm("coarse_error")
            .unwrap();
        let fine_omega = properties.angular_velocity_body(fine.angular_momentum_body());
        let fine_error = fine_omega.sub(expected).stable_norm("fine_error").unwrap();
        assert!(
            fine_omega.y > 0.0,
            "positive axial spin must advance the phase toward +y"
        );
        assert!(
            fine_error < coarse_error,
            "fine {fine_error:e} must improve coarse {coarse_error:e}"
        );
    }

    #[test]
    fn torque_free_energy_defect_is_roundoff_limited_for_an_asymmetric_body() {
        let properties = MassProperties::new(1.0, Vec3::ZERO, Vec3::new(1.0, 1.5, 2.0)).unwrap();
        let initial =
            RigidBodyState::new(Pose::identity(), Vec3::ZERO, Vec3::new(0.4, 0.7, 1.1)).unwrap();
        let integrator = RigidBodyIntegrator::new(Gravity::ZERO);
        let initial_energy = integrator
            .diagnostics(initial, properties)
            .unwrap()
            .mechanical_energy;
        let mut coarse = initial;
        let mut fine = initial;
        for _ in 0..100 {
            coarse = integrator
                .step(coarse, properties, Wrench::ZERO, 0.01)
                .unwrap()
                .state_after;
        }
        for _ in 0..200 {
            fine = integrator
                .step(fine, properties, Wrench::ZERO, 0.005)
                .unwrap()
                .state_after;
        }
        let coarse_defect = (integrator
            .diagnostics(coarse, properties)
            .unwrap()
            .mechanical_energy
            - initial_energy)
            .abs();
        let fine_defect = (integrator
            .diagnostics(fine, properties)
            .unwrap()
            .mechanical_energy
            - initial_energy)
            .abs();
        assert!(
            fine_defect < 2e-13 && coarse_defect < 2e-13,
            "energy defects must remain at roundoff: coarse {coarse_defect:e}, fine {fine_defect:e}"
        );
    }

    #[test]
    fn cancellation_occurs_before_a_complete_step_and_keeps_prior_state() {
        let integrator = RigidBodyIntegrator::new(Gravity::ZERO);
        let mut current = state();
        let outcome = integrator
            .advance(
                &mut current,
                disc_properties(),
                Wrench {
                    force_world: Vec3::new(2.0, 0.0, 0.0),
                    torque_body: Vec3::ZERO,
                },
                0.5,
                5,
                |completed_steps| completed_steps == 2,
            )
            .unwrap();
        assert!(matches!(
            outcome,
            AdvanceOutcome::Cancelled {
                completed_steps: 2,
                ..
            }
        ));
        assert_close(current.linear_momentum_world().x, 2.0, EPSILON);
        assert_close(current.pose().position_world().x, 0.5, EPSILON);
    }

    #[test]
    fn overflowing_diagnostics_and_cancelled_advance_refuse_without_a_false_receipt() {
        let integrator = RigidBodyIntegrator::new(Gravity::ZERO);
        let state =
            RigidBodyState::new(Pose::identity(), Vec3::new(f64::MAX, 0.0, 0.0), Vec3::ZERO)
                .unwrap();
        assert_eq!(
            integrator.diagnostics(state, disc_properties()),
            Err(DynamicsError::NonFinite(
                "diagnostics.translational_kinetic_energy"
            ))
        );
        let mut cancelled_state = state;
        assert_eq!(
            integrator.advance(
                &mut cancelled_state,
                disc_properties(),
                Wrench::ZERO,
                0.1,
                1,
                |_| true,
            ),
            Err(DynamicsError::NonFinite(
                "diagnostics.translational_kinetic_energy"
            ))
        );
        assert_eq!(cancelled_state, state);
    }

    #[test]
    fn point_kinematics_obeys_body_world_frame_transforms() {
        let orientation =
            UnitQuaternion::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), core::f64::consts::FRAC_PI_2)
                .unwrap();
        let pose = Pose::new(Vec3::new(3.0, 4.0, 5.0), orientation).unwrap();
        let properties = MassProperties::new(2.0, Vec3::ZERO, Vec3::new(2.0, 2.0, 4.0)).unwrap();
        let body =
            RigidBodyState::new(pose, Vec3::new(2.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 4.0)).unwrap();
        let kinematics = body
            .point_kinematics(properties, Vec3::new(1.0, 0.0, 0.0))
            .unwrap();
        assert_close(kinematics.arm_world.x, 0.0, EPSILON);
        assert_close(kinematics.arm_world.y, 1.0, EPSILON);
        assert_close(kinematics.point_world.x, 3.0, EPSILON);
        assert_close(kinematics.point_world.y, 5.0, EPSILON);
        assert_close(kinematics.center_of_mass_velocity_world.x, 1.0, EPSILON);
        assert_close(kinematics.angular_velocity_world.z, 1.0, EPSILON);
        assert_close(kinematics.point_velocity_world.x, 0.0, EPSILON);
        assert_close(kinematics.point_velocity_world.y, 0.0, EPSILON);
        let recovered_arm = pose.point_body_from_world(kinematics.point_world).unwrap();
        assert_close(recovered_arm.x, 1.0, EPSILON);
        assert_close(recovered_arm.y, 0.0, EPSILON);
        assert_close(recovered_arm.z, 0.0, EPSILON);
    }

    #[test]
    fn relative_point_motion_retains_spin_beneath_common_translation() {
        let properties = MassProperties::new(1.0, Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0)).unwrap();
        for boost in [0.0, 2.0_f64.powi(54)] {
            let translation = Vec3::new(boost, 0.0, 0.0);
            let point = |spin| {
                RigidBodyState::new(
                    Pose::new(Vec3::ZERO, UnitQuaternion::IDENTITY).unwrap(),
                    translation,
                    Vec3::new(0.0, spin, 0.0),
                )
                .unwrap()
                .point_kinematics(properties, Vec3::new(0.0, 0.0, 1.0))
                .unwrap()
            };
            let a = point(1.0);
            let b = point(-1.0);
            assert_eq!(
                a.velocity_relative_to_world(translation).unwrap(),
                Vec3::new(1.0, 0.0, 0.0),
            );
            assert_eq!(
                a.relative_velocity_world(b).unwrap(),
                Vec3::new(2.0, 0.0, 0.0),
            );
            assert_eq!(
                b.relative_velocity_world(a).unwrap(),
                Vec3::new(-2.0, 0.0, 0.0),
            );
            assert_eq!(a.relative_velocity_world(a).unwrap(), Vec3::ZERO);
            if boost != 0.0 {
                assert_eq!(a.point_velocity_world, translation);
                assert_eq!(b.point_velocity_world, translation);
            }
            assert!(matches!(
                a.velocity_relative_to_world(Vec3::new(f64::NAN, 0.0, 0.0)),
                Err(DynamicsError::NonFinite(_)),
            ));
        }
    }

    #[test]
    fn point_impulse_updates_both_momenta_and_has_midpoint_work_balance() {
        let orientation =
            UnitQuaternion::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), core::f64::consts::FRAC_PI_2)
                .unwrap();
        let properties = MassProperties::new(2.0, Vec3::ZERO, Vec3::new(2.0, 2.0, 4.0)).unwrap();
        let body = RigidBodyState::new(
            Pose::new(Vec3::ZERO, orientation).unwrap(),
            Vec3::ZERO,
            Vec3::ZERO,
        )
        .unwrap();
        let receipt = body
            .apply_impulse_at_body_point(
                properties,
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(3.0, 0.0, 0.0),
            )
            .unwrap();
        assert_close(receipt.impulse_body.x, 0.0, EPSILON);
        assert_close(receipt.impulse_body.y, -3.0, EPSILON);
        assert_close(receipt.angular_impulse_body.z, -3.0, EPSILON);
        assert_close(receipt.state_after.linear_momentum_world().x, 3.0, EPSILON);
        assert_close(receipt.state_after.angular_momentum_body().z, -3.0, EPSILON);
        assert_close(receipt.work.kinetic_energy_change_j, 3.375, EPSILON);
        assert_close(receipt.work.impulse_work_j, 3.375, EPSILON);
        assert_close(receipt.work.work_energy_residual_j, 0.0, EPSILON);
    }

    #[test]
    fn finite_force_event_matches_its_declared_impulse() {
        let properties = disc_properties();
        let body = state();
        let force = Vec3::new(4.0, -2.0, 0.5);
        let force_receipt = body
            .apply_force_at_body_point(properties, Vec3::new(0.0, 1.0, 0.0), force, 0.25)
            .unwrap();
        let impulse_receipt = body
            .apply_impulse_at_body_point(properties, Vec3::new(0.0, 1.0, 0.0), force.scale(0.25))
            .unwrap();
        assert_eq!(
            force_receipt.impulse.state_after,
            impulse_receipt.state_after
        );
        assert_eq!(
            force_receipt.impulse.impulse_world,
            impulse_receipt.impulse_world
        );
    }

    #[test]
    fn directional_effective_mass_matches_closed_form_offset_response() {
        let properties = MassProperties::new(2.0, Vec3::ZERO, Vec3::new(2.0, 2.0, 4.0)).unwrap();
        let effective_mass = state()
            .directional_effective_mass(
                properties,
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(3.0, 0.0, 0.0),
            )
            .unwrap();
        assert_close(effective_mass.unit_direction_world.x, 1.0, EPSILON);
        assert_close(effective_mass.inverse_mass_kg_inverse, 0.75, EPSILON);
        assert_close(effective_mass.effective_mass_kg, 4.0 / 3.0, EPSILON);
        let tiny = f64::from_bits(1);
        let tiny_direction = state()
            .directional_effective_mass(properties, Vec3::ZERO, Vec3::new(tiny, tiny, 0.0))
            .unwrap();
        assert_close(
            tiny_direction.unit_direction_world.x,
            core::f64::consts::FRAC_1_SQRT_2,
            EPSILON,
        );
        let huge_direction = state()
            .directional_effective_mass(properties, Vec3::ZERO, Vec3::new(f64::MAX, f64::MAX, 0.0))
            .unwrap();
        assert_close(
            huge_direction.unit_direction_world.y,
            core::f64::consts::FRAC_1_SQRT_2,
            EPSILON,
        );
        assert_eq!(
            state().directional_effective_mass(properties, Vec3::ZERO, Vec3::ZERO),
            Err(DynamicsError::InvalidDirection)
        );
    }

    #[test]
    fn paired_impulse_has_equal_opposite_linear_action_and_work_ledger() {
        let properties = disc_properties();
        let receipt = apply_equal_and_opposite_impulse_at_body_points(
            state(),
            properties,
            Vec3::ZERO,
            state(),
            properties,
            Vec3::ZERO,
            Vec3::new(3.0, 0.0, 0.0),
        )
        .unwrap();
        assert_eq!(receipt.impulse_balance_world, Vec3::ZERO);
        assert_eq!(receipt.linear_momentum_change_world, Vec3::ZERO);
        assert_close(receipt.kinetic_energy_change_j, 4.5, EPSILON);
        assert_close(receipt.impulse_work_j, 4.5, EPSILON);
        assert_close(receipt.work_energy_residual_j, 0.0, EPSILON);
    }

    #[test]
    fn event_boundaries_refuse_nonfinite_or_overflowing_inputs_without_state() {
        let body = state();
        assert_eq!(
            body.apply_impulse_at_body_point(
                disc_properties(),
                Vec3::ZERO,
                Vec3::new(f64::NAN, 0.0, 0.0),
            ),
            Err(DynamicsError::NonFinite("impulse_world"))
        );
        assert_eq!(
            body.apply_force_at_body_point(
                disc_properties(),
                Vec3::ZERO,
                Vec3::new(f64::MAX, 0.0, 0.0),
                2.0,
            ),
            Err(DynamicsError::NonFinite("force_impulse_world"))
        );
    }
}
