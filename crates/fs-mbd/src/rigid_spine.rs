//! 6-DOF integrator core (bead wf-root-guzez.4.2.1, E3.2-i). The fixed
//! 120 Hz simulation spine: translation by velocity-Verlet with a force
//! callback, rotation by a Strang (kick–free–kick) split around
//! `fs_time::lie::rigid_body_step` — the torque-free Lie-group step
//! sandwiched between two half-tick body-moment kicks. Both halves are
//! second order; the composition is the DECLARED ORDER 2 of the spine,
//! measured (not asserted) by the battery's Richardson fixture.
//!
//! Determinism: pure f64 arithmetic + the det-routed Lie step; a per-tick
//! state digest (fs-blake3) seeds the E3.5 structured-checkpoint program.
//! The partitioned multi-rate integrator with time-scale certificates is
//! E3.2b and does NOT live here.

use fs_evidence::refusal::Refusal;
use fs_blake3::hash_domain;
use fs_ga::{Mat3, Quat, So3, Vec3};
use fs_time::lie::{LieStepError, gyrostat::InertiaTensor3, rigid_body_step};

#[path = "rigid_spine/rotors.rs"]
pub mod rotors;

/// The fixed simulation tick rate [Hz] (plan §4.1).
pub const TICK_HZ: f64 = 120.0;
/// Admitted timestep domain [s].
pub const MIN_DT_S: f64 = 1.0e-6;
/// Upper timestep bound [s].
pub const MAX_DT_S: f64 = 0.1;
/// Step-budget cap per advance call.
pub const MAX_STEPS: u32 = 1_000_000;
/// Identity domain for spine tick digests.
pub const TICK_DIGEST_DOMAIN: &str = "org.frankensim.fs-flyer.spine-tick.v1";

/// Full 6-DOF rigid state (frd-body-v1 / NED world, SI units).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SixDofState {
    /// World centre-of-mass position [m], NED.
    pub pos_m: [f64; 3],
    /// World centre-of-mass velocity [m/s], NED.
    pub vel_mps: [f64; 3],
    /// Unit quaternion (w, x, y, z), body→world.
    pub quat: [f64; 4],
    /// Body-frame angular velocity [rad/s].
    pub omega_body: [f64; 3],
}

/// External generalized loads at one instant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Loads {
    /// World-frame force [N].
    pub force_n: [f64; 3],
    /// Body-frame moment about the centre of mass [N·m].
    pub moment_nm: [f64; 3],
}

/// Rigid-body mass and full COM inertia in the fixed aircraft body axes.
///
/// The shared rotational owner prepares principal axes once at construction.
/// Geometry, loads and state retain their original body coordinates. The same
/// cached tensor serves ordinary flight, replay, rotor and added-mass consumers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidBody {
    /// Mass [kg].
    pub mass_kg: f64,
    inertia: InertiaTensor3,
}

impl RigidBody {
    /// Prepare a body whose declared coordinates are its principal axes.
    ///
    /// # Errors
    /// Refuses non-finite or non-positive mass and principal inertia.
    pub fn new(mass_kg: f64, principal_inertia_kgm2: [f64; 3]) -> Result<Self, Refusal> {
        admit_mass(mass_kg)?;
        if !principal_inertia_kgm2.iter().all(|value| value.is_finite()) {
            return Err(Refusal {
                code: "non-finite-input",
                message: "principal inertia must be finite".into(),
                ranked_repairs: vec!["check the mass build-up output".into()],
            });
        }
        let [x, y, z] = principal_inertia_kgm2;
        let inertia = InertiaTensor3::from_principal(Vec3::new(x, y, z), So3::identity())
            .map_err(inertia_refusal)?;
        Ok(Self { mass_kg, inertia })
    }

    /// Prepare a finite symmetric positive-definite COM inertia [kg·m²].
    ///
    /// The tensor may have products of inertia; it is never replaced by its
    /// diagonal. Reduced carrier inertias for separately owned rotor momentum
    /// are admitted as positive kinetic forms, without a solid-body triangle
    /// inequality on that reduced form.
    ///
    /// # Errors
    /// Refuses invalid mass, nonsymmetric/non-positive-definite inertia or a
    /// failed shared principal-frame reconstruction.
    pub fn from_inertia_tensor(mass_kg: f64, inertia_kgm2: Mat3) -> Result<Self, Refusal> {
        admit_mass(mass_kg)?;
        let inertia = InertiaTensor3::new(inertia_kgm2).map_err(inertia_refusal)?;
        Ok(Self { mass_kg, inertia })
    }

    /// Prepared full inertia, with its fixed principal frame and native maps.
    #[must_use]
    pub const fn inertia_tensor(&self) -> InertiaTensor3 {
        self.inertia
    }

    /// Validate mass properties.
    ///
    /// # Errors
    /// `non-finite-input`, `mass-outside-domain`. The private inertia was
    /// admitted at construction and cannot drift between steps.
    pub fn admit(&self) -> Result<(), Refusal> {
        admit_mass(self.mass_kg)
    }

    fn angular_acceleration(&self, moment: [f64; 3]) -> Result<[f64; 3], Refusal> {
        if self.inertia.principal_to_body() == So3::identity() {
            let diagonal = self.inertia.principal_moments();
            return Ok([
                moment[0] / diagonal.x,
                moment[1] / diagonal.y,
                moment[2] / diagonal.z,
            ]);
        }
        let angular = self
            .inertia
            .velocity(Vec3::new(moment[0], moment[1], moment[2]))
            .map_err(lie_refusal)?;
        Ok([angular.x, angular.y, angular.z])
    }

    fn free_rotation(&self, rotation: So3, omega: Vec3, dt_s: f64) -> Result<(So3, Vec3), Refusal> {
        if self.inertia.principal_to_body() == So3::identity() {
            return rigid_body_step(rotation, omega, self.inertia.principal_moments(), dt_s)
                .map_err(lie_refusal);
        }
        let momentum = self.inertia.momentum(omega).map_err(lie_refusal)?;
        let (rotation, momentum) = self
            .inertia
            .momentum_step(rotation, momentum, Vec3::default(), dt_s)
            .map_err(lie_refusal)?;
        Ok((
            rotation,
            self.inertia.velocity(momentum).map_err(lie_refusal)?,
        ))
    }
}

fn admit_mass(mass_kg: f64) -> Result<(), Refusal> {
    if !mass_kg.is_finite() {
        return Err(Refusal {
            code: "non-finite-input",
            message: "mass must be finite".into(),
            ranked_repairs: vec!["check the mass build-up output".into()],
        });
    }
    if mass_kg <= 0.0 {
        return Err(Refusal {
            code: "mass-outside-domain",
            message: format!("mass {mass_kg} kg must be positive"),
            ranked_repairs: vec!["use FlyerDesign::mass_build_up for the gross mass".into()],
        });
    }
    Ok(())
}

fn inertia_refusal(error: LieStepError) -> Refusal {
    Refusal {
        code: "inertia-outside-domain",
        message: format!("body inertia refused by fs-time: {error}"),
        ranked_repairs: vec!["use the complete symmetric mass build-up tensor".into()],
    }
}

fn lie_refusal(error: LieStepError) -> Refusal {
    Refusal {
        code: "lie-step-refused",
        message: format!("canonical fs-time rigid-body step refused: {error}"),
        ranked_repairs: vec!["reduce the step or inspect the upstream load model".into()],
    }
}

fn state_is_finite(state: &SixDofState) -> bool {
    state.pos_m.iter().all(|v| v.is_finite())
        && state.vel_mps.iter().all(|v| v.is_finite())
        && state.quat.iter().all(|v| v.is_finite())
        && state.omega_body.iter().all(|v| v.is_finite())
}

fn admit_step(state: &SixDofState, dt_s: f64) -> Result<(), Refusal> {
    if !state_is_finite(state) || !dt_s.is_finite() {
        return Err(Refusal {
            code: "non-finite-input",
            message: "state and dt must be finite".into(),
            ranked_repairs: vec!["a NaN state upstream means a load model diverged".into()],
        });
    }
    if !(MIN_DT_S..=MAX_DT_S).contains(&dt_s) {
        return Err(Refusal {
            code: "timestep-outside-domain",
            message: format!("dt {dt_s:e} outside admitted [{MIN_DT_S:e}, {MAX_DT_S:e}]"),
            ranked_repairs: vec![format!("the spine tick is 1/{TICK_HZ} s")],
        });
    }
    Ok(())
}

fn admit_time_interval(t_s: f64, dt_s: f64) -> Result<f64, Refusal> {
    let end_t_s = t_s + dt_s;
    if !t_s.is_finite() || !end_t_s.is_finite() {
        return Err(Refusal {
            code: "non-finite-input",
            message: "tick start and end times must be finite".into(),
            ranked_repairs: vec!["restart from a finite simulation clock".into()],
        });
    }
    Ok(end_t_s)
}

fn admit_loads(loads: Loads, stage: &str) -> Result<Loads, Refusal> {
    if loads.force_n.iter().all(|value| value.is_finite())
        && loads.moment_nm.iter().all(|value| value.is_finite())
    {
        return Ok(loads);
    }
    Err(Refusal {
        code: "non-finite-loads",
        message: format!("{stage} loads must be finite"),
        ranked_repairs: vec!["inspect the upstream force and moment model".into()],
    })
}

fn admit_derived_state(state: &SixDofState, stage: &str) -> Result<(), Refusal> {
    if state_is_finite(state) {
        return Ok(());
    }
    Err(Refusal {
        code: "non-finite-state",
        message: format!("{stage} left the finite state domain"),
        ranked_repairs: vec!["reduce the step or inspect the applied loads".into()],
    })
}

pub(crate) fn rotation_from_boundary(quaternion: [f64; 4]) -> Result<So3, Refusal> {
    So3::try_from_quat(Quat {
        w: quaternion[0],
        x: quaternion[1],
        y: quaternion[2],
        z: quaternion[3],
    })
    .map_err(|error| Refusal {
        code: "orientation-outside-group",
        message: format!("body-to-world orientation was refused by fs-ga: {error}"),
        ranked_repairs: vec![
            "supply a finite unit quaternion; fs-ga never silently normalizes state".into(),
        ],
    })
}

fn rotation_to_boundary(rotation: So3) -> [f64; 4] {
    let quaternion = rotation.as_quat();
    [quaternion.w, quaternion.x, quaternion.y, quaternion.z]
}

/// Admit a 6-DOF state and return its canonical rotation matrix.
pub fn admitted_state_and_rotation(
    body: &RigidBody,
    state: &SixDofState,
    dt_s: f64,
) -> Result<(SixDofState, So3), Refusal> {
    body.admit()?;
    admit_step(state, dt_s)?;
    let rotation = rotation_from_boundary(state.quat)?;
    let mut canonical_state = *state;
    canonical_state.quat = rotation_to_boundary(rotation);
    Ok((canonical_state, rotation))
}

/// Validate mass properties, state, timestep, and the `SO(3)` boundary, then
/// return the canonical quaternion representative of the admitted state.
///
/// This is the shared zero-horizon admission path for replay and batched
/// advance callers. It validates but never silently normalizes a non-unit
/// quaternion.
///
/// # Errors
/// Admission refusals from [`RigidBody::admit`], state/dt checks, or `fs-ga`
/// group admission.
pub fn admit_and_canonicalize_state(
    body: &RigidBody,
    state: &SixDofState,
    dt_s: f64,
) -> Result<SixDofState, Refusal> {
    admitted_state_and_rotation(body, state, dt_s).map(|(canonical, _)| canonical)
}

/// One spine tick: velocity-Verlet translation (loads sampled at t and
/// t+dt via the callback) + Strang kick–free–kick rotation. The endpoint
/// predictor includes the full initial force and moment impulse, so smooth
/// velocity-dependent loads retain second-order accuracy.
///
/// The callback receives (time_s, &state) and returns the loads; it is
/// called exactly twice per tick (begin, end-predictor) — deterministic
/// call order is part of the contract.
///
/// # Errors
/// Admission refusals ([`RigidBody::admit`], state/dt checks).
pub fn step<F>(
    body: &RigidBody,
    state: &SixDofState,
    t_s: f64,
    dt_s: f64,
    mut loads: F,
) -> Result<SixDofState, Refusal>
where
    F: FnMut(f64, &SixDofState) -> Loads,
{
    // Group admission is part of state admission: a refused orientation must
    // not invoke a potentially stateful load callback.
    let (canonical_state, rotation) = admitted_state_and_rotation(body, state, dt_s)?;
    let end_t_s = admit_time_interval(t_s, dt_s)?;
    let l0 = admit_loads(loads(t_s, &canonical_state), "start-of-tick")?;
    let inv_m = 1.0 / body.mass_kg;
    let a0 = [
        l0.force_n[0] * inv_m,
        l0.force_n[1] * inv_m,
        l0.force_n[2] * inv_m,
    ];
    if !a0.iter().all(|value| value.is_finite()) {
        return Err(Refusal {
            code: "non-finite-state",
            message: "start-of-tick acceleration left the finite domain".into(),
            ranked_repairs: vec!["inspect force magnitude relative to body mass".into()],
        });
    }
    // Drift: x+ = x + v·dt + a0·dt²/2.
    let mut pos = canonical_state;
    for ((x, v), a) in pos.pos_m.iter_mut().zip(&canonical_state.vel_mps).zip(&a0) {
        *x += v * dt_s + 0.5 * a * dt_s * dt_s;
    }
    // Rotation: half-kick, torque-free Lie step, half-kick.
    let half = 0.5 * dt_s;
    let angular_acceleration_start = body.angular_acceleration(l0.moment_nm)?;
    let mut w = canonical_state.omega_body;
    for (wi, acceleration) in w.iter_mut().zip(angular_acceleration_start) {
        *wi += acceleration * half;
    }
    if !pos.pos_m.iter().all(|value| value.is_finite()) || !w.iter().all(|value| value.is_finite())
    {
        return Err(Refusal {
            code: "non-finite-state",
            message: "drift or angular half-kick left the finite state domain".into(),
            ranked_repairs: vec!["reduce the step or inspect the applied loads".into()],
        });
    }
    let (rotation_new, angular_free) =
        body.free_rotation(rotation, Vec3::new(w[0], w[1], w[2]), dt_s)?;
    let w_free = [angular_free.x, angular_free.y, angular_free.z];
    pos.quat = rotation_to_boundary(rotation_new);
    // End-of-tick loads at the predicted state (positions + rotated frame).
    let mut predictor = pos;
    for i in 0..3 {
        predictor.vel_mps[i] = canonical_state.vel_mps[i] + a0[i] * dt_s;
        // The free drift contains only the first half-kick. Complete the
        // initial torque impulse for an O(dt²)-accurate endpoint predictor;
        // otherwise angular drag is sampled half a kick early and its
        // integrated momentum is only first-order accurate.
        predictor.omega_body[i] = w_free[i] + angular_acceleration_start[i] * half;
    }
    admit_derived_state(&predictor, "end-of-tick predictor")?;
    let l1 = admit_loads(loads(end_t_s, &predictor), "end-of-tick")?;
    let angular_acceleration_end = body.angular_acceleration(l1.moment_nm)?;
    let a1 = [
        l1.force_n[0] * inv_m,
        l1.force_n[1] * inv_m,
        l1.force_n[2] * inv_m,
    ];
    if !a1.iter().all(|value| value.is_finite()) {
        return Err(Refusal {
            code: "non-finite-state",
            message: "end-of-tick acceleration left the finite domain".into(),
            ranked_repairs: vec!["inspect force magnitude relative to body mass".into()],
        });
    }
    for i in 0..3 {
        pos.vel_mps[i] = canonical_state.vel_mps[i] + 0.5 * (a0[i] + a1[i]) * dt_s;
        pos.omega_body[i] = w_free[i] + angular_acceleration_end[i] * half;
    }
    admit_derived_state(&pos, "completed tick")?;
    Ok(pos)
}

/// Advance `steps` ticks from `state` at the fixed tick; returns the final
/// state and the per-tick digest trace (the E3.5 seed).
///
/// # Errors
/// `step-budget-exceeded` above [`MAX_STEPS`] (tested at cap AND cap+1);
/// per-tick refusals pass through.
pub fn advance<F>(
    body: &RigidBody,
    state: &SixDofState,
    t0_s: f64,
    dt_s: f64,
    steps: u32,
    mut loads: F,
) -> Result<(SixDofState, Vec<String>), Refusal>
where
    F: FnMut(f64, &SixDofState) -> Loads,
{
    if steps > MAX_STEPS {
        return Err(Refusal {
            code: "step-budget-exceeded",
            message: format!("steps {steps} exceeds cap {MAX_STEPS}"),
            ranked_repairs: vec!["advance long runs in bounded chunks".into()],
        });
    }
    let mut s = admit_and_canonicalize_state(body, state, dt_s)?;
    admit_time_interval(t0_s, dt_s)?;
    let mut digests = Vec::with_capacity(steps as usize);
    for k in 0..steps {
        let t = t0_s + f64::from(k) * dt_s;
        s = step(body, &s, t, dt_s, &mut loads)?;
        digests.push(tick_digest(k, &s));
    }
    Ok((s, digests))
}

/// Content digest of one tick's full state (exact bits, versioned domain).
#[must_use]
pub fn tick_digest(tick: u32, state: &SixDofState) -> String {
    let mut payload = Vec::with_capacity(8 * 13 + 4);
    payload.extend_from_slice(&tick.to_le_bytes());
    for v in state
        .pos_m
        .iter()
        .chain(state.vel_mps.iter())
        .chain(state.quat.iter())
        .chain(state.omega_body.iter())
    {
        payload.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    hash_domain(TICK_DIGEST_DOMAIN, &payload).to_hex()
}
