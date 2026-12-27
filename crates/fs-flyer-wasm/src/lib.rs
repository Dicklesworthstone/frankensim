//! fs-flyer-wasm — the browser (WASM) surface for the Wright Flyer
//! simulation. Layer: L6. Bead frankensim-wf-root-guzez.1.3 (E0.3).
//!
//! This crate is the ONLY boundary between the Wright Flyer presentation
//! plane (three.js) and the simulation plane (FrankenSim physics). It follows
//! the proven `fs-wasm` pattern: its own decoupled workspace, `cdylib` +
//! `rlib`, wasm-bindgen confined to wasm32, and the asupersync canonical
//! browser profile pinned so the fs-exec cone builds on wasm32.
//!
//! v0 scope (the E0.3 scaffold): the HELLO KERNEL — a deterministic free
//! rigid-body spin integrated by `fs_time::lie::rigid_body_step` — plus the
//! two contracts every later API entry inherits:
//!
//! - **Typed-refusal JS envelope.** Every fallible entry returns a JSON
//!   envelope `{"ok": ...}` or `{"refusal": {"code", "message",
//!   "ranked_repairs"}}`. Nothing is silently clamped and nothing traps.
//! - **Determinism digest.** The state trajectory is content-hashed with
//!   `fs-blake3` under a versioned domain, so bit-identical replays are a
//!   checkable claim from the very first kernel, native AND wasm.
//!
//! No-claims: the hello kernel is a torque-free rigid body — it makes no
//! aerodynamic, historical, or Flyer-specific claim. It exists to prove the
//! toolchain, the envelope, and the determinism discipline end to end.

use fs_blake3::hash_domain;
use fs_ga::{Quat, So3, Vec3};
use fs_math::dd::Dd;
use fs_time::lie::{compensated::rigid_body_momentum_step, rigid_body_torque_step};

pub mod air;
pub mod archive;
pub mod comparison;
pub mod engine;
pub mod fieldlease;
pub mod flight_effects;
pub mod flight_physics_2980;
pub mod legacy;
pub mod ring;
pub mod system;
pub mod tunnel;

/// Compile-time cryptographic build attestation for browser/Node schema and
/// freshness verification (`frankensim.wasm-build-attestation.v1`, Artifact M6).
#[must_use]
pub fn build_attestation() -> String {
    format!(
        "{{\"schema\":\"frankensim.wasm-build-attestation.v1\",\"crate_name\":\"{}\",\"feature_set\":\"{}\",\"git_head\":\"{}\",\"cargo_lock_blake3\":\"{}\",\"matdb_pack_schema_version\":1,\"built_at_utc\":\"{}\"}}",
        env!("CARGO_PKG_NAME"),
        env!("FRANKENSIM_BUILD_FEATURE_SET"),
        env!("FRANKENSIM_BUILD_GIT_HEAD"),
        env!("FRANKENSIM_BUILD_LOCK_BLAKE3"),
        env!("FRANKENSIM_BUILD_AT_UTC"),
    )
}

/// A SPREAD of pinned build-ups, bit-dumped (E6.2 lane bisection —
/// the Newton walks these input classes).
#[must_use]
pub fn buildup_spread_json() -> String {
    use fs_flyer::aircraft::wright_openloop_v1;
    let design = wright_openloop_v1();
    let probes = [
        [13.05, 0.06, 0.1, 45.0],
        [13.0, 0.062, 0.1, 45.0],
        [13.0, 0.06, 0.102, 45.0],
        [13.0, 0.06, 0.1, 45.25],
        [14.3, 0.041, 0.137, 50.4],
        [11.2, 0.18, 0.05, 60.0],
    ];
    let mut out = String::from("{");
    for (i, p) in probes.iter().enumerate() {
        match design.force_buildup(p[0], p[1], p[2], p[3], 0.0, 1.294) {
            Ok(b) => {
                out.push_str(&format!(
                    "\"p{i}\":[\"{}\",\"{}\",\"{}\",\"{}\",{}],",
                    b.force_n[0].to_bits(),
                    b.force_n[2].to_bits(),
                    b.moment_y_nm.to_bits(),
                    b.torque_imbalance_nm.to_bits(),
                    b.coupled.corrections
                ));
            }
            Err(e) => out.push_str(&format!("\"p{i}\":\"{}\",", e.code)),
        }
    }
    out.pop();
    out.push('}');
    out
}

/// Pinned-input BEMT bit probe (guzez.7.2.1 lane bisection, level 3):
/// `bemt_solve` at the canonical rotor/rho/omega across a v_disk sweep
/// bracketing the diverging p0 spread state. If thrust bits differ at
/// PINNED inputs the divergence lives inside fs-airscrew; if not, it
/// lives upstream in the disk-inflow projection.
#[must_use]
pub fn bemt_probe_json() -> String {
    use fs_airscrew::bemt_solve;
    use fs_flyer::aircraft::wright_rotor_v1;
    let rotor = wright_rotor_v1();
    let sweep = [12.9, 13.0, 13.05, 13.1, 13.2, 14.05];
    let mut out = String::from("{");
    for (i, v) in sweep.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        match bemt_solve(&rotor, 1.294, *v, 45.0) {
            Ok(s) => out.push_str(&format!(
                "\"v{i}\":[\"{}\",\"{}\"]",
                s.thrust_n.to_bits(),
                s.torque_nm.to_bits()
            )),
            Err(e) => out.push_str(&format!("\"v{i}\":\"{}\"", e.code)),
        }
    }
    out.push('}');
    out
}

/// Bit-exact trim iterate trace at the canonical start (guzez.7.2.1
/// lane bisection): the first differing iterate across lanes localizes
/// where cross-lane divergence enters the trim search.
#[must_use]
pub fn trim_trace_json() -> String {
    use fs_flyer::aircraft::wright_openloop_v1;
    let design = wright_openloop_v1();
    let mut trace = Vec::new();
    let outcome = design.trim_traced(1.294, [13.0, 0.06, 0.1, 45.0], &mut trace);
    let mut out = String::from("{\"iters\":[");
    for (i, x) in trace.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "[\"{}\",\"{}\",\"{}\",\"{}\"]",
            x[0], x[1], x[2], x[3]
        ));
    }
    match outcome {
        Ok(t) => out.push_str(&format!(
            "],\"alpha\":\"{}\",\"v\":\"{}\",\"dc\":\"{}\",\"omega\":\"{}\"}}",
            t.alpha_rad.to_bits(),
            t.v_mps.to_bits(),
            t.delta_canard_rad.to_bits(),
            t.omega_prop_rad_s.to_bits(),
        )),
        Err(e) => out.push_str(&format!("],\"refusal\":\"{}\"}}", e.code)),
    }
    out
}

/// One pinned force build-up, bit-dumped (E6.2 lane bisection).
#[must_use]
pub fn buildup_probe_json() -> String {
    use fs_flyer::aircraft::wright_openloop_v1;
    let design = wright_openloop_v1();
    match design.force_buildup(13.0, 0.06, 0.1, 45.0, 0.0, 1.294) {
        Ok(b) => format!(
            "{{\"fx\":\"{}\",\"fz\":\"{}\",\"my\":\"{}\",\"lift\":\"{}\",\"thrust\":\"{}\",\"wslip\":\"{}\",\"corr\":{},\"res\":\"{}\"}}",
            b.force_n[0].to_bits(),
            b.force_n[2].to_bits(),
            b.moment_y_nm.to_bits(),
            b.lift_n.to_bits(),
            b.thrust_n[0].to_bits(),
            b.coupled.w_slip[0].to_bits(),
            b.coupled.corrections,
            b.coupled.residual.to_bits(),
        ),
        Err(e) => format!("{{\"refusal\":\"{}\"}}", e.code),
    }
}

/// Determinism probe payload (shared by native tests and the wasm
/// export): bit patterns of the det kernel + fma on this platform.
#[must_use]
pub fn det_probe_json() -> String {
    use fs_math::det;
    let fma = 0.1f64.mul_add(0.2, 0.3);
    format!(
        "{{\"exp\":\"{}\",\"sin\":\"{}\",\"ln\":\"{}\",\"atan2\":\"{}\",\"cos\":\"{}\",\"fma\":\"{}\"}}",
        det::exp(0.1).to_bits(),
        det::sin(0.3).to_bits(),
        det::ln(2.5).to_bits(),
        det::atan2(1.0, 2.0).to_bits(),
        det::cos(0.7).to_bits(),
        fma.to_bits(),
    )
}

/// Sea-level density [kg/m³] of the canonical trim in [`modes_json`]
/// (the E8.2-i battery's density).
pub const MODES_RHO_KG_M3: f64 = 1.294;

/// The augmented engine's labeled poles at the canonical trim (bead
/// frankensim-byipt): `wright_openloop_v1` trimmed at
/// [`MODES_RHO_KG_M3`] from the trim battery's start, then the 7-state
/// linearization without a pilot (rigid u, w, q, θ; canard angle and
/// rate; common prop speed) through `fs_flyer::augmented`. `family` is
/// the engine's structural attribution and `shift` its strength. A
/// refusal anywhere in the chain (a trim refusal wrapped to name its
/// subsystem) returns the refusal envelope, as does a non-finite pole.
#[must_use]
pub fn modes_json() -> String {
    use fs_flyer::aircraft::wright_openloop_v1;
    use fs_flyer::augmented::{
        ModeFamily, attribute_modes, build_engine, canard_control_column, wrap_trim_refusal,
    };
    use fs_flyer::canardmech::CANARD_MECH_V1;
    use fs_flyer::longitudinal::linearize;
    let design = wright_openloop_v1();
    let chain = design
        .trim(MODES_RHO_KG_M3, [13.0, 0.06, 0.1, 45.0])
        .map_err(wrap_trim_refusal)
        .and_then(|trim| {
            let rigid = linearize(&design, &trim, MODES_RHO_KG_M3)?;
            let column = canard_control_column(&design, &trim, MODES_RHO_KG_M3)?;
            let engine = build_engine(
                &design,
                &CANARD_MECH_V1,
                None,
                &rigid,
                &column,
                MODES_RHO_KG_M3,
            )?;
            let poles = attribute_modes(&engine)?;
            Ok((trim, engine, poles))
        });
    let (trim, engine, poles) = match chain {
        Ok(parts) => parts,
        Err(e) => return refusal_envelope(&Refusal::from(e)),
    };
    if poles.iter().any(|p| {
        !(p.pole.re.is_finite() && p.pole.im.is_finite() && p.attribution_shift.is_finite())
    }) {
        return refusal_envelope(&Refusal {
            code: "modes-nonfinite",
            message: "the augmented engine returned a non-finite pole or shift".into(),
            ranked_repairs: vec!["report the trim and engine build that produced it".into()],
        });
    }
    let family = |f: ModeFamily| match f {
        ModeFamily::Rigid => "rigid",
        ModeFamily::Actuator => "actuator",
        ModeFamily::Rotor => "rotor",
        ModeFamily::Pilot => "pilot",
    };
    let quoted = |items: &[&'static str]| {
        items
            .iter()
            .map(|s| format!("\"{}\"", json_escape(s)))
            .collect::<Vec<_>>()
            .join(",")
    };
    let poles = poles
        .iter()
        .map(|p| {
            format!(
                "{{\"re\":{},\"im\":{},\"family\":\"{}\",\"shift\":{}}}",
                p.pole.re,
                p.pole.im,
                family(p.family),
                p.attribution_shift
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "{{\"trim\":{{\"v_mps\":{},\"alpha_rad\":{},\"delta_canard_rad\":{},\"omega_prop_rad_s\":{},\"rho_kg_m3\":{}}},\"states\":[{}],\"declared\":[{}],\"poles\":[{}]}}",
        trim.v_mps,
        trim.alpha_rad,
        trim.delta_canard_rad,
        trim.omega_prop_rad_s,
        MODES_RHO_KG_M3,
        quoted(&engine.labels),
        quoted(&engine.declared_approximations),
        poles
    )
}

/// Versioned identity domain for hello-kernel trajectory digests.
pub const HELLO_DIGEST_DOMAIN: &str = "org.frankensim.fs-flyer-wasm.hello-trajectory.v1";

/// Hard cap on requested integration steps (typed refusal above; the cap is
/// asserted at cap AND cap+1 by the battery per workspace law).
pub const MAX_HELLO_STEPS: u32 = 1_000_000;

/// Admitted timestep domain [s] (open interval refusals outside).
pub const MIN_DT_S: f64 = 1.0e-9;
pub const MAX_DT_S: f64 = 1.0;

/// A typed refusal crossing the JS boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    /// Stable machine-readable code.
    pub code: &'static str,
    /// Human-readable diagnosis.
    pub message: String,
    /// Ranked repairs, most likely fix first.
    pub ranked_repairs: Vec<String>,
}

/// Final state of a hello-kernel run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HelloState {
    /// Unit quaternion (w, x, y, z), body→world.
    pub quaternion: [f64; 4],
    /// Body-frame angular velocity [rad/s].
    pub omega_body: [f64; 3],
    /// Steps actually integrated.
    pub steps: u32,
}

fn rotation_from_boundary(quaternion: [f64; 4]) -> Result<So3, Refusal> {
    So3::try_from_quat(Quat {
        w: quaternion[0],
        x: quaternion[1],
        y: quaternion[2],
        z: quaternion[3],
    })
    .map_err(|error| Refusal {
        code: "non-unit-quaternion",
        message: format!("q0 was refused by the canonical fs-ga SO(3) boundary: {error}"),
        ranked_repairs: vec![
            "supply a finite unit quaternion; the simulation never silently normalizes state"
                .into(),
            "pass identity [1,0,0,0] if no initial attitude is intended".into(),
        ],
    })
}

fn rotation_to_boundary(rotation: So3) -> [f64; 4] {
    let quaternion = rotation.as_quat();
    [quaternion.w, quaternion.x, quaternion.y, quaternion.z]
}

fn canonical_rigid_body_step(
    rotation: So3,
    momentum: [Dd; 3],
    inertia: Vec3,
    dt_s: f64,
) -> Result<(So3, [Dd; 3]), Refusal> {
    rigid_body_momentum_step(rotation, momentum, inertia, dt_s).map_err(|error| Refusal {
        code: "lie-step-refused",
        message: format!("canonical fs-time rigid-body step refused: {error}"),
        ranked_repairs: vec!["reduce the timestep or inspect the upstream state".into()],
    })
}

fn initial_body_momentum(inertia: Vec3, omega_body: Vec3) -> Result<[Dd; 3], Refusal> {
    let momentum = [
        Dd::from_f64(inertia.x) * Dd::from_f64(omega_body.x),
        Dd::from_f64(inertia.y) * Dd::from_f64(omega_body.y),
        Dd::from_f64(inertia.z) * Dd::from_f64(omega_body.z),
    ];
    if !momentum
        .iter()
        .all(|component| component.hi.is_finite() && component.lo.is_finite())
    {
        return Err(Refusal {
            code: "lie-step-refused",
            message: "canonical fs-time rigid-body angular momentum is not finite".into(),
            ranked_repairs: vec!["reduce angular velocity or principal inertia".into()],
        });
    }
    Ok(momentum)
}

fn body_velocity_from_momentum(momentum: [Dd; 3], inertia: Vec3) -> Result<[f64; 3], Refusal> {
    let omega = [
        momentum[0].hi / inertia.x,
        momentum[1].hi / inertia.y,
        momentum[2].hi / inertia.z,
    ];
    if !omega.iter().all(|value| value.is_finite()) {
        return Err(Refusal {
            code: "lie-step-refused",
            message: "canonical fs-time rigid-body angular velocity is not finite".into(),
            ranked_repairs: vec!["reduce the timestep or inspect the upstream state".into()],
        });
    }
    Ok(omega)
}

fn admit_hello(
    inertia_kg_m2: [f64; 3],
    q0: [f64; 4],
    omega0: [f64; 3],
    dt_s: f64,
    steps: u32,
) -> Result<(So3, Vec3, Vec3), Refusal> {
    let finite = inertia_kg_m2.iter().all(|v| v.is_finite())
        && q0.iter().all(|v| v.is_finite())
        && omega0.iter().all(|v| v.is_finite())
        && dt_s.is_finite();
    if !finite {
        return Err(Refusal {
            code: "non-finite-input",
            message: "every hello-kernel input must be finite".into(),
            ranked_repairs: vec![
                "replace NaN/inf fields with finite values".into(),
                "check JS-side unit conversions for overflow".into(),
            ],
        });
    }
    if inertia_kg_m2.iter().any(|&i| i <= 0.0) {
        return Err(Refusal {
            code: "non-positive-inertia",
            message: format!("principal inertia must be positive, got {inertia_kg_m2:?}"),
            ranked_repairs: vec!["supply a physically valid principal inertia triple".into()],
        });
    }
    let rotation = rotation_from_boundary(q0)?;
    if !(MIN_DT_S..=MAX_DT_S).contains(&dt_s) {
        return Err(Refusal {
            code: "timestep-outside-domain",
            message: format!("dt_s = {dt_s:e} outside admitted [{MIN_DT_S:e}, {MAX_DT_S:e}]"),
            ranked_repairs: vec!["use a fixed timestep inside the admitted domain".into()],
        });
    }
    if steps > MAX_HELLO_STEPS {
        return Err(Refusal {
            code: "step-budget-exceeded",
            message: format!("steps = {steps} exceeds the admitted cap {MAX_HELLO_STEPS}"),
            ranked_repairs: vec![
                format!("request at most {MAX_HELLO_STEPS} steps per call"),
                "advance long runs in bounded chunks from JS".into(),
            ],
        });
    }
    Ok((
        rotation,
        Vec3::new(omega0[0], omega0[1], omega0[2]),
        Vec3::new(inertia_kg_m2[0], inertia_kg_m2[1], inertia_kg_m2[2]),
    ))
}

/// Deterministic free rigid-body spin: principal inertia `inertia_kg_m2`,
/// initial unit quaternion `q0`, body angular velocity `omega0`, fixed
/// timestep `dt_s`, `steps` steps of the CG2 Lie-group integrator.
///
/// # Errors
/// Typed refusals for non-finite inputs, non-positive inertia, a non-unit
/// quaternion, an out-of-domain timestep, or a step count above
/// [`MAX_HELLO_STEPS`].
pub fn hello_spin(
    inertia_kg_m2: [f64; 3],
    q0: [f64; 4],
    omega0: [f64; 3],
    dt_s: f64,
    steps: u32,
) -> Result<HelloState, Refusal> {
    let (mut rotation, angular, inertia) = admit_hello(inertia_kg_m2, q0, omega0, dt_s, steps)?;
    if steps == 0 {
        return Ok(HelloState {
            quaternion: rotation_to_boundary(rotation),
            omega_body: [angular.x, angular.y, angular.z],
            steps: 0,
        });
    }
    let mut momentum = initial_body_momentum(inertia, angular)?;
    for _ in 0..steps {
        (rotation, momentum) = canonical_rigid_body_step(rotation, momentum, inertia, dt_s)?;
    }
    Ok(HelloState {
        quaternion: rotation_to_boundary(rotation),
        omega_body: body_velocity_from_momentum(momentum, inertia)?,
        steps,
    })
}

/// Content digest of a hello-kernel trajectory: every intermediate state's
/// exact bits, hashed under [`HELLO_DIGEST_DOMAIN`]. Bit-identical runs —
/// including native-vs-wasm under the det:: doctrine — produce identical
/// hex digests; this is the seed of the six-lane golden program (E6.2).
///
/// # Errors
/// The same typed refusals as [`hello_spin`].
pub fn hello_digest(
    inertia_kg_m2: [f64; 3],
    q0: [f64; 4],
    omega0: [f64; 3],
    dt_s: f64,
    steps: u32,
) -> Result<String, Refusal> {
    let (mut rotation, angular, inertia) = admit_hello(inertia_kg_m2, q0, omega0, dt_s, steps)?;
    let mut momentum = initial_body_momentum(inertia, angular)?;
    let canonical_q0 = rotation_to_boundary(rotation);
    let mut payload = Vec::with_capacity(8 * (7 * steps as usize + 11));
    for value in inertia_kg_m2
        .iter()
        .chain(canonical_q0.iter())
        .chain(omega0.iter())
        .chain([dt_s].iter())
    {
        payload.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    payload.extend_from_slice(&steps.to_le_bytes());
    for _ in 0..steps {
        (rotation, momentum) = canonical_rigid_body_step(rotation, momentum, inertia, dt_s)?;
        let quaternion = rotation_to_boundary(rotation);
        let omega = body_velocity_from_momentum(momentum, inertia)?;
        for value in quaternion.iter().chain(omega.iter()) {
            payload.extend_from_slice(&value.to_bits().to_le_bytes());
        }
    }
    Ok(hash_domain(HELLO_DIGEST_DOMAIN, &payload).to_hex())
}

// ---------------------------------------------------------------------------
// JSON envelope (manual, dependency-free: the boundary speaks documented SI
// doubles; floats are serialized exactly via shortest-roundtrip formatting).
// ---------------------------------------------------------------------------

pub(crate) fn json_escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                use core::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// Render a refusal as the JS envelope.
#[must_use]
pub fn refusal_envelope(refusal: &Refusal) -> String {
    let repairs = refusal
        .ranked_repairs
        .iter()
        .map(|r| format!("\"{}\"", json_escape(r)))
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "{{\"refusal\":{{\"code\":\"{}\",\"message\":\"{}\",\"ranked_repairs\":[{}]}}}}",
        json_escape(refusal.code),
        json_escape(&refusal.message),
        repairs
    )
}

/// Render a hello-kernel success as the JS envelope.
#[must_use]
pub fn hello_envelope(state: &HelloState) -> String {
    format!(
        "{{\"ok\":{{\"quaternion\":[{},{},{},{}],\"omega_body\":[{},{},{}],\"steps\":{}}}}}",
        state.quaternion[0],
        state.quaternion[1],
        state.quaternion[2],
        state.quaternion[3],
        state.omega_body[0],
        state.omega_body[1],
        state.omega_body[2],
        state.steps
    )
}

/// Second-order rotation with an external torque held in the body frame [N·m].
/// Symmetric momentum half-kicks enclose the torque-free Lie-group drift.
/// This is the aero kernel; `hello_spin` remains torque-free.
///
/// # Errors
/// Same admissions as [`hello_spin`], plus non-finite torque.
pub fn aero_step(
    inertia_kg_m2: [f64; 3],
    q0: [f64; 4],
    omega0: [f64; 3],
    torque_n_m: [f64; 3],
    dt_s: f64,
    steps: u32,
) -> Result<HelloState, Refusal> {
    let (mut rotation, mut angular, inertia) = admit_hello(inertia_kg_m2, q0, omega0, dt_s, steps)?;
    if !torque_n_m.iter().all(|v| v.is_finite()) {
        return Err(Refusal {
            code: "non-finite-torque",
            message: "aero torque must be finite".into(),
            ranked_repairs: vec!["replace NaN/inf torque with a finite body wrench".into()],
        });
    }
    let torque = Vec3::new(torque_n_m[0], torque_n_m[1], torque_n_m[2]);
    for _ in 0..steps {
        (rotation, angular) = rigid_body_torque_step(rotation, angular, inertia, torque, dt_s)
            .map_err(|error| Refusal {
                code: "lie-step-refused",
                message: format!("canonical fs-time driven rigid-body step refused: {error}"),
                ranked_repairs: vec![
                    "reduce the step or inspect torque relative to inertia".into(),
                ],
            })?;
    }
    Ok(HelloState {
        quaternion: rotation_to_boundary(rotation),
        omega_body: [angular.x, angular.y, angular.z],
        steps,
    })
}

#[must_use]
pub fn aero_step_json(
    inertia_kg_m2: [f64; 3],
    q0: [f64; 4],
    omega0: [f64; 3],
    torque_n_m: [f64; 3],
    dt_s: f64,
    steps: u32,
) -> String {
    match aero_step(inertia_kg_m2, q0, omega0, torque_n_m, dt_s, steps) {
        Ok(state) => hello_envelope(&state),
        Err(refusal) => refusal_envelope(&refusal),
    }
}

/// Envelope-producing entry shared by native tests and the wasm boundary.
#[must_use]
pub fn hello_spin_json(
    inertia_kg_m2: [f64; 3],
    q0: [f64; 4],
    omega0: [f64; 3],
    dt_s: f64,
    steps: u32,
) -> String {
    match hello_spin(inertia_kg_m2, q0, omega0, dt_s, steps) {
        Ok(state) => hello_envelope(&state),
        Err(refusal) => refusal_envelope(&refusal),
    }
}

// ---------------------------------------------------------------------------
// wasm32-only JS boundary.
// ---------------------------------------------------------------------------
#[cfg(target_arch = "wasm32")]
mod js {
    use core::cell::RefCell;
    use wasm_bindgen::JsValue;
    use wasm_bindgen::prelude::wasm_bindgen;

    thread_local! {
        static ENGINE: RefCell<super::engine::EngineSlot> =
            RefCell::new(super::engine::EngineSlot::default());
    }

    /// Compile-time cryptographic build attestation JSON for freshness verification.
    #[wasm_bindgen]
    #[must_use]
    pub fn build_attestation() -> String {
        super::build_attestation()
    }

    /// Initialize the Wright Flyer lifecycle engine (E5.1). Replaces
    /// any prior run in this worker. mode: 0=fixed, 1=historical
    /// (member selects the registered pilot), 2=human. Returns the
    /// init envelope (run_intent_id, tick0_digest, trim) or a typed
    /// refusal envelope.
    #[wasm_bindgen]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn flyer_engine_init(
        seed: u64,
        rho_kg_m3: f64,
        headwind_mps: f64,
        mode: u32,
        member: u32,
        rail_length_m: f64,
        max_ticks: u64,
        assist: bool,
        catapult: bool,
    ) -> String {
        ENGINE.with(|e| {
            e.borrow_mut().init(
                seed,
                rho_kg_m3,
                headwind_mps,
                mode,
                member,
                rail_length_m,
                max_ticks,
                assist,
                catapult,
            )
        })
    }

    /// Initialize explicit evolving wind: false selects CG sampling, true
    /// selects wing/canard strips and separate propeller disk centers.
    /// All mean/spectral/time parameters are required. Correlation times
    /// arrive as a JS Float64Array, one positive time in seconds per mode.
    /// The existing headwind is the mean speed at `reference_height_m`.
    /// Refusals invalidate the prior run; no legacy fallback is attempted.
    #[wasm_bindgen]
    #[must_use]
    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    pub fn flyer_engine_init_spatial_wind(
        seed: u64,
        rho_kg_m3: f64,
        headwind_mps: f64,
        mode: u32,
        member: u32,
        rail_length_m: f64,
        max_ticks: u64,
        assist: bool,
        catapult: bool,
        distributed: bool,
        z0_m: f64,
        displacement_m: f64,
        reference_height_m: f64,
        sigma_mps: f64,
        length_m: f64,
        advection_mps: f64,
        correlation_times_s: &[f64],
    ) -> String {
        ENGINE.with(|e| {
            e.borrow_mut().init_with_spatial_wind(
                seed,
                rho_kg_m3,
                headwind_mps,
                mode,
                member,
                rail_length_m,
                max_ticks,
                assist,
                catapult,
                distributed,
                z0_m,
                displacement_m,
                reference_height_m,
                sigma_mps,
                length_m,
                advection_mps,
                correlation_times_s,
            )
        })
    }

    /// Initialize the shared material atmosphere before flight trim. Humidity
    /// is a fraction relative to liquid water; density comes from that model.
    /// The wind parameters and CG/distributed semantics match the spatial API.
    #[wasm_bindgen]
    #[must_use]
    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    pub fn flyer_engine_init_material_air(
        seed: u64,
        temperature_k: f64,
        pressure_pa: f64,
        relative_humidity: f64,
        headwind_mps: f64,
        mode: u32,
        member: u32,
        rail_length_m: f64,
        max_ticks: u64,
        assist: bool,
        catapult: bool,
        distributed: bool,
        z0_m: f64,
        displacement_m: f64,
        reference_height_m: f64,
        sigma_mps: f64,
        length_m: f64,
        advection_mps: f64,
        correlation_times_s: &[f64],
    ) -> String {
        ENGINE.with(|e| {
            e.borrow_mut().init_with_material_air(
                seed,
                temperature_k,
                pressure_pa,
                relative_humidity,
                headwind_mps,
                mode,
                member,
                rail_length_m,
                max_ticks,
                assist,
                catapult,
                distributed,
                z0_m,
                displacement_m,
                reference_height_m,
                sigma_mps,
                length_m,
                advection_mps,
                correlation_times_s,
            )
        })
    }

    /// One 120 Hz engine step. `has_input` gates whether (lever, warp)
    /// is a ControlInput (Human mode requires it every tick).
    #[wasm_bindgen]
    #[must_use]
    pub fn flyer_engine_step(has_input: bool, lever_force_n: f64, warp_cmd_rad: f64) -> String {
        ENGINE.with(|e| e.borrow_mut().step(has_input, lever_force_n, warp_cmd_rad))
    }

    /// The chained lifecycle digest envelope.
    #[wasm_bindgen]
    #[must_use]
    pub fn flyer_engine_digest() -> String {
        ENGINE.with(|e| e.borrow().digest())
    }

    /// Capture the complete live SimLoop checkpoint as a typed envelope.
    /// The browser worker decodes and transfers the exact bytes through the
    /// existing typed-envelope boundary.
    #[wasm_bindgen]
    #[must_use]
    pub fn flyer_engine_checkpoint() -> String {
        ENGINE.with(|e| e.borrow().checkpoint())
    }

    /// Determinism probe (E6.2 six-lane diagnostics; doc-hidden class):
    /// bit patterns of the det:: kernel + fma on this platform.
    #[wasm_bindgen]
    #[must_use]
    pub fn flyer_det_probe() -> String {
        super::det_probe_json()
    }

    /// Pinned force-buildup bit probe (E6.2 lane bisection).
    #[wasm_bindgen]
    #[must_use]
    pub fn flyer_buildup_probe() -> String {
        super::buildup_probe_json()
    }

    /// The startup determinism self-test (per-lane golden; the app
    /// shows the failure badge on a refusal envelope).
    #[wasm_bindgen]
    #[must_use]
    pub fn flyer_selftest() -> String {
        super::engine::selftest()
    }

    /// Trim iterate bit-trace (guzez.7.2.1 lane bisection).
    #[wasm_bindgen]
    #[must_use]
    pub fn flyer_trim_trace() -> String {
        crate::trim_trace_json()
    }

    /// The augmented engine's labeled poles at the canonical trim
    /// (bead frankensim-byipt; see `modes_json`).
    #[wasm_bindgen]
    #[must_use]
    pub fn flyer_modes_json() -> String {
        crate::modes_json()
    }

    /// Pinned-input BEMT bit probe (guzez.7.2.1 lane bisection).
    #[wasm_bindgen]
    #[must_use]
    pub fn flyer_bemt_probe() -> String {
        crate::bemt_probe_json()
    }

    /// Spread probe (E6.2 lane bisection).
    #[wasm_bindgen]
    #[must_use]
    pub fn flyer_buildup_spread() -> String {
        super::buildup_spread_json()
    }

    /// E7.1-ii field-lease self-test: ring -> lease -> §5.5 sample ->
    /// bounded JSON (or a typed refusal envelope).
    #[wasm_bindgen]
    #[must_use]
    pub fn flyer_field_selftest() -> String {
        super::fieldlease::field_selftest_json()
    }

    /// The flying engine beside published measurements ([`super::comparison`]): a JSON array of rows, or a refusal
    /// as text. Takes some seconds.
    #[wasm_bindgen]
    pub fn flyer_comparisons() -> Result<String, JsValue> {
        super::comparison::comparisons()
            .map(|rows| super::comparison::to_json(&rows))
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Deterministic free rigid-body spin; returns the typed JSON envelope.
    #[wasm_bindgen]
    #[must_use]
    pub fn flyer_hello_spin(
        ixx: f64,
        iyy: f64,
        izz: f64,
        qw: f64,
        qx: f64,
        qy: f64,
        qz: f64,
        wx: f64,
        wy: f64,
        wz: f64,
        dt_s: f64,
        steps: u32,
    ) -> String {
        super::hello_spin_json([ixx, iyy, izz], [qw, qx, qy, qz], [wx, wy, wz], dt_s, steps)
    }

    /// CG2 attitude step with a body-frame torque [N·m].
    #[wasm_bindgen]
    #[must_use]
    pub fn flyer_aero_step(
        ixx: f64,
        iyy: f64,
        izz: f64,
        qw: f64,
        qx: f64,
        qy: f64,
        qz: f64,
        wx: f64,
        wy: f64,
        wz: f64,
        tx: f64,
        ty: f64,
        tz: f64,
        dt_s: f64,
        steps: u32,
    ) -> String {
        super::aero_step_json(
            [ixx, iyy, izz],
            [qw, qx, qy, qz],
            [wx, wy, wz],
            [tx, ty, tz],
            dt_s,
            steps,
        )
    }

    /// Trajectory content digest (hex) or the refusal envelope.
    #[wasm_bindgen]
    #[must_use]
    pub fn flyer_hello_digest(
        ixx: f64,
        iyy: f64,
        izz: f64,
        qw: f64,
        qx: f64,
        qy: f64,
        qz: f64,
        wx: f64,
        wy: f64,
        wz: f64,
        dt_s: f64,
        steps: u32,
    ) -> String {
        match super::hello_digest([ixx, iyy, izz], [qw, qx, qy, qz], [wx, wy, wz], dt_s, steps) {
            Ok(hex) => format!("{{\"ok\":\"{hex}\"}}"),
            Err(refusal) => super::refusal_envelope(&refusal),
        }
    }

    /// Launch scenarios the page starts from (`super::system::FlyerDynamicCard`).
    #[wasm_bindgen]
    pub enum FlyerScenario {
        /// Sourced 1903-12-17 Kitty Hawk: the 60 ft rail, cold sea-level air, full throttle.
        KittyHawkDec17 = 0,
        /// 1904 Huffman Prairie: the derrick catapult, a 30 m rail and a near-calm wind, in the registered scenario's air.
        Huffman1904Catapult = 1,
        /// Level flight at the design's trim point, 15 m up, at the trim airspeed in whatever wind is given.
        AirborneTrim = 2,
    }

    /// Propeller-wash to wing coupling mode exported to the browser page.
    #[wasm_bindgen]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum FlyerSlipstreamCoupling {
        /// No propeller wash enters the lifting surfaces.
        Disabled = 0,
        /// One-way prescribed wash from rotor endpoint induction onto the wings.
        Prescribed = 1,
        /// Two-way reciprocal lossless power map between rotor wakes and lifting surfaces.
        Reciprocal = 2,
    }

    impl FlyerSlipstreamCoupling {
        fn into_system(self) -> super::system::SlipstreamCoupling {
            match self {
                Self::Disabled => super::system::SlipstreamCoupling::Disabled,
                Self::Prescribed => super::system::SlipstreamCoupling::Prescribed,
                Self::Reciprocal => super::system::SlipstreamCoupling::Reciprocal,
            }
        }

        fn from_system(c: super::system::SlipstreamCoupling) -> Self {
            match c {
                super::system::SlipstreamCoupling::Disabled => Self::Disabled,
                super::system::SlipstreamCoupling::Prescribed => Self::Prescribed,
                super::system::SlipstreamCoupling::Reciprocal => Self::Reciprocal,
            }
        }
    }

    /// Stateful browser handle for the 6-DOF convergence-architecture Wright Flyer
    /// (`fs_mbd::component::RigidBody` + real Weissinger VLM/BEMT + 6-DOF rail/skid contact
    /// on `fs_system::System`, Bead `frankensim-rc-1109-root-3gc12.13.3`).
    ///
    /// The page sets inputs, steps the sealed system and reads probes. Every number it
    /// shows comes from `snapshot_into` or `snapshot_json`; none is worked out on the page.
    #[wasm_bindgen]
    pub struct FlyerDynamicAircraft {
        inner: super::system::FlyerFlightSystem,
    }

    #[wasm_bindgen]
    impl FlyerDynamicAircraft {
        /// Build the aircraft for `scenario` in a steady headwind of `headwind_mps`
        /// along the flight line (negative for a tailwind). The first build solves the
        /// design's trim once per page load. The wind is the aircraft's own before its
        /// first step, so its first snapshot already carries it.
        #[wasm_bindgen(constructor)]
        pub fn new(scenario: FlyerScenario, headwind_mps: f64) -> Result<Self, JsValue> {
            let [cg, elevator, droop, power, warp] = super::system::FlyerDesign::of_1903().values();
            Self::with_design(
                scenario,
                headwind_mps,
                &[1903.0, cg, elevator, droop, power, warp],
            )
        }

        /// [`Self::new`] with the aircraft changed to `design`: the year of one of the Wrights' aircraft, 1903 or 1905,
        /// and the values of [`flyer_design_ranges`] in its order. It is trimmed for them. Its mass and inertia stay
        /// those of that year.
        pub fn with_design(
            scenario: FlyerScenario,
            headwind_mps: f64,
            design: &[f64],
        ) -> Result<Self, JsValue> {
            Self::with_options(
                scenario,
                headwind_mps,
                design,
                FlyerSlipstreamCoupling::Reciprocal,
            )
        }

        /// [`Self::with_design`] with an explicit propeller-wash coupling mode
        /// (`Disabled`, `Prescribed` one-way, or `Reciprocal` two-way).
        pub fn with_options(
            scenario: FlyerScenario,
            headwind_mps: f64,
            design: &[f64],
            coupling: FlyerSlipstreamCoupling,
        ) -> Result<Self, JsValue> {
            let starts_in_air = matches!(scenario, FlyerScenario::AirborneTrim);
            let card = card_of(scenario, design)?;
            let inner = super::system::FlyerFlightSystem::launched(
                card,
                headwind_mps,
                starts_in_air,
                coupling.into_system(),
            )
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
            Ok(Self { inner })
        }

        /// [`Self::with_options`] plus opt-in Bead `.29.80` flight physics extensions:
        /// physical wingtip/canard/propeller sand strikes, realistic engine torque curve,
        /// prelaunch rail settling, joint added mass, and unsteady wake memory.
        #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
        pub fn with_physics_options(
            scenario: FlyerScenario,
            headwind_mps: f64,
            design: &[f64],
            coupling: FlyerSlipstreamCoupling,
            airframe_strikes: bool,
            realistic_engine: bool,
            prelaunch_settle: bool,
            added_mass: bool,
            unsteady_wake: bool,
        ) -> Result<Self, JsValue> {
            let starts_in_air = matches!(scenario, FlyerScenario::AirborneTrim);
            let card = card_of(scenario, design)?;
            let options = super::flight_physics_2980::FlyerPhysicsOptions {
                airframe_strikes,
                engine_curve: realistic_engine.then(
                    super::flight_physics_2980::EngineCurveSpec::wright_1903_realistic,
                ),
                prelaunch_settle,
                added_mass,
                unsteady_wake,
            };
            let inner = super::system::FlyerFlightSystem::launched_with_options(
                card,
                headwind_mps,
                starts_in_air,
                coupling.into_system(),
                options,
            )
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
            Ok(Self { inner })
        }

        /// Active propeller-wash coupling mode.
        #[wasm_bindgen(getter)]
        pub fn slipstream_coupling(&self) -> FlyerSlipstreamCoupling {
            FlyerSlipstreamCoupling::from_system(self.inner.slipstream_coupling())
        }

        /// The canard deflection the aircraft trims at [rad]; player input is relative to it.
        #[wasm_bindgen(getter)]
        pub fn trim_canard_rad(&self) -> f64 {
            self.inner.card().initial_canard_rad
        }

        /// The declared card as JSON (`rail_length_m`, `mass_kg`, `canard_stop_rad`, ...).
        #[must_use]
        pub fn card_json(&self) -> String {
            let c = self.inner.card();
            let assist = super::system::PitchDamper::emergence_test(c);
            format!(
                "{{\"mass_kg\":{:.3},\"ixx_kg_m2\":{:.3},\"iyy_kg_m2\":{:.3},\"izz_kg_m2\":{:.3},\
                 \"rho_kg_m3\":{:.4},\"rail_length_m\":{:.4},\"rail_cg_height_m\":{:.3},\
                 \"canard_stop_rad\":{:.6},\"catapult\":{},\"ground_effect\":{},\"stall_start_rad\":{:.6},\
                 \"cg_forward_m\":{:.6},\"elevator_area_m2\":{:.6},\"wing_droop_m\":{:.6},\"engine_power_w\":{:.3},\
                 \"warp_stop_rad\":{:.6},\"assist\":{{\"per_rad\":{:.3},\"per_rad_s\":{:.3},\"most_rad\":{:.6}}}}}",
                c.mass_kg,
                c.ixx_kg_m2,
                c.iyy_kg_m2,
                c.izz_kg_m2,
                c.rho_kg_m3,
                c.rail_length_m,
                c.rail_cg_height_m,
                c.canard_stop_rad,
                c.catapult.is_some(),
                c.ground_effect,
                super::system::FLYER_SECTION.stall_turn_rad,
                c.cg_forward_m,
                c.elevator_area_m2,
                c.wing_droop_m,
                c.engine_power_w,
                c.warp_stop_rad,
                assist.k_theta,
                assist.k_q,
                assist.authority_rad,
            )
        }

        /// Set the player's input for the following steps: the canard lever as an
        /// offset from the trim deflection [rad] (+nose-up), the wing-warp command
        /// [rad] (+right wing down), the throttle in `[0, 1]`, and the world NED wind
        /// [m/s]. Both surface commands are held at their travel stops.
        pub fn set_controls(
            &mut self,
            canard_offset_rad: f64,
            warp_cmd_rad: f64,
            throttle: f64,
            wind_x_mps: f64,
            wind_y_mps: f64,
            wind_z_mps: f64,
        ) -> Result<(), JsValue> {
            let vals = [canard_offset_rad, warp_cmd_rad, throttle, wind_x_mps, wind_y_mps, wind_z_mps];
            if !vals.iter().all(|v| v.is_finite()) {
                return Err(JsValue::from_str("all control and wind inputs must be finite"));
            }
            Self::check_wind(wind_x_mps, wind_y_mps, wind_z_mps)?;
            let stop = self.inner.card().canard_stop_rad;
            let trim = self.inner.card().initial_canard_rad;
            let warp_stop_rad = self.inner.card().warp_stop_rad;
            self.inner.set_controls(super::system::FlyerControls {
                delta_canard_rad: (trim + canard_offset_rad).clamp(-stop, stop),
                warp_cmd_rad: warp_cmd_rad.clamp(-warp_stop_rad, warp_stop_rad),
                throttle: throttle.clamp(0.0, 1.0),
                wind_world_mps: [wind_x_mps, wind_y_mps, wind_z_mps],
                assist: self.inner.controls().assist,
            });
            Ok(())
        }

        /// Replace the mean wind, keeping the other inputs.
        pub fn set_wind(&mut self, wind_x_mps: f64, wind_y_mps: f64, wind_z_mps: f64) -> Result<(), JsValue> {
            Self::check_wind(wind_x_mps, wind_y_mps, wind_z_mps)?;
            let mut ctrl = self.inner.controls();
            ctrl.wind_world_mps = [wind_x_mps, wind_y_mps, wind_z_mps];
            self.inner.set_controls(ctrl);
            Ok(())
        }

        /// Enable a seeded `fs-atmo` Ornstein-Uhlenbeck wind-gust sequence added on
        /// top of the mean wind. Replays bit-for-bit for a given seed and parameters.
        #[allow(clippy::too_many_arguments)]
        pub fn set_gusts(
            &mut self,
            seed: u64,
            sigma_x_mps: f64,
            sigma_y_mps: f64,
            sigma_z_mps: f64,
            tau_x_s: f64,
            tau_y_s: f64,
            tau_z_s: f64,
        ) -> Result<(), JsValue> {
            let spec = super::system::FlyerGustSpec {
                seed,
                sigma_mps: [sigma_x_mps, sigma_y_mps, sigma_z_mps],
                tau_s: [tau_x_s, tau_y_s, tau_z_s],
            };
            self.inner
                .set_gusts(Some(spec))
                .map_err(|e| JsValue::from_str(&e.to_string()))
        }

        /// Disable gusts and return to steady mean wind.
        pub fn clear_gusts(&mut self) {
            let _ = self.inner.set_gusts(None);
        }

        /// Enable or disable the 1-DOF overbalanced mechanical canard linkage
        /// (`fs-wing` hinge load + `CanardMechanism` cable stretch, friction, and stops).
        pub fn set_canard_linkage(
            &mut self,
            enabled: bool,
            hinge_axis_pct_chord: f64,
            cable_stiffness_nm_per_rad: f64,
            coulomb_nm: f64,
            lever_released: bool,
        ) -> Result<(), JsValue> {
            if !enabled {
                self.inner
                    .set_canard_linkage(None)
                    .map_err(refuse)?;
                return Ok(());
            }
            let mut spec = super::flight_effects::CanardLinkageSpec::wright_1903_default();
            spec.mechanism.hinge_axis_pct_chord = hinge_axis_pct_chord;
            spec.mechanism.coulomb_nm = coulomb_nm;
            spec.cable_stiffness_nm_per_rad = cable_stiffness_nm_per_rad;
            spec.lever_released = lever_released;
            self.inner.set_canard_linkage(Some(spec)).map_err(refuse)
        }

        /// Release (`true`) or hold (`false`) the mechanical canard lever mid-flight.
        pub fn set_lever_released(&mut self, released: bool) {
            self.inner.set_lever_released(released);
        }

        /// Whether the mechanical canard linkage is enabled.
        #[wasm_bindgen(getter)]
        pub fn canard_linkage_enabled(&self) -> bool {
            self.inner.canard_linkage().is_some()
        }

        /// Whether the mechanical canard lever is currently released (stick-free).
        #[wasm_bindgen(getter)]
        pub fn lever_released(&self) -> bool {
            self.inner
                .canard_linkage()
                .is_some_and(|s| s.lever_released)
        }

        /// Last coupled aerodynamic canard hinge moment [N*m] (+ = nose-up).
        #[wasm_bindgen(getter)]
        pub fn canard_hinge_moment_nm(&self) -> f64 {
            self.inner.canard_hinge_moment_nm()
        }

        /// Last pilot lever force on the mechanical canard linkage [N].
        #[wasm_bindgen(getter)]
        pub fn canard_pilot_force_n(&self) -> f64 {
            self.inner.canard_pilot_force_n()
        }

        /// Cumulative discrete energy balance residual of the 1-DOF canard linkage [J].
        #[wasm_bindgen(getter)]
        pub fn canard_energy_residual_j(&self) -> f64 {
            self.inner.canard_energy_residual_j()
        }

        /// Enable height-dependent log-law wind shear (`fs-atmo::FlatSiteLogLaw`) with
        /// optional wall-blocked Mann turbulence (`fs-atmo::mann_field`).
        pub fn set_boundary_layer_wind(
            &mut self,
            headwind_mps: f64,
            z0_m: f64,
            ref_height_m: f64,
            has_mann_seed: bool,
            mann_seed: u64,
            mann_length_m: f64,
        ) -> Result<(), JsValue> {
            let mut spec = super::flight_effects::BoundaryLayerWindSpec::kitty_hawk_dec17(
                headwind_mps,
                has_mann_seed.then_some(mann_seed),
                mann_length_m,
            )
            .map_err(refuse)?;
            spec.profile.scenario_effective_z0_m = z0_m;
            spec.profile.reference_height_m = ref_height_m;
            spec.admit().map_err(refuse)?;
            self.inner
                .set_boundary_layer_wind(Some(spec))
                .map_err(refuse)
        }

        /// Disable boundary-layer wind shear and return to uniform wind (+ optional OU gusts).
        pub fn clear_boundary_layer_wind(&mut self) {
            let _ = self.inner.set_boundary_layer_wind(None);
        }

        /// Configure an in-flight engine failure / power-loss event:
        /// `mode`: `0` = nominal, `1` = partial power (`power_fraction` at `at_time_s`),
        /// `2` = complete cutout at `at_time_s` (bearing drag remains).
        pub fn set_engine_failure(
            &mut self,
            mode: u8,
            power_fraction: f64,
            at_time_s: f64,
        ) -> Result<(), JsValue> {
            let failure = match mode {
                0 => super::flight_physics_2980::EngineFailureMode::Nominal,
                1 => super::flight_physics_2980::EngineFailureMode::PartialPower {
                    power_fraction,
                    at_time_s,
                },
                2 => super::flight_physics_2980::EngineFailureMode::Cutout { at_time_s },
                _ => return Err(JsValue::from_str("engine failure mode must be 0, 1, or 2")),
            };
            self.inner.set_engine_failure(failure).map_err(refuse)
        }

        /// Whether any wingtip, canard, or propeller struck Kitty Hawk sand.
        #[wasm_bindgen(getter)]
        pub fn impact_any_strike(&self) -> bool {
            self.inner
                .impact_report()
                .is_some_and(|r| r.any_strike)
        }

        /// First non-skid part that struck the sand (`StrikePart` discriminant `0..=8`).
        #[wasm_bindgen(getter)]
        pub fn impact_first_part(&self) -> u8 {
            self.inner
                .impact_report()
                .map_or(0, |r| r.first_part as u8)
        }

        /// Localized time of the first non-skid strike [s] (`NaN` when clear).
        #[wasm_bindgen(getter)]
        pub fn impact_first_time_s(&self) -> f64 {
            self.inner
                .impact_report()
                .and_then(|r| r.first_strike_time_s)
                .unwrap_or(f64::NAN)
        }

        /// Peak wingtip sand normal force [N].
        #[wasm_bindgen(getter)]
        pub fn impact_wingtip_normal_n(&self) -> f64 {
            self.inner
                .impact_report()
                .map_or(0.0, |r| r.peak_wingtip_normal_n)
        }

        /// Peak wingtip sand friction drag [N].
        #[wasm_bindgen(getter)]
        pub fn impact_wingtip_friction_n(&self) -> f64 {
            self.inner
                .impact_report()
                .map_or(0.0, |r| r.peak_wingtip_friction_n)
        }

        /// Peak yawing moment from asymmetric wingtip/canard sand contact [N*m].
        #[wasm_bindgen(getter)]
        pub fn impact_strike_yaw_moment_nm(&self) -> f64 {
            self.inner
                .impact_report()
                .map_or(0.0, |r| r.peak_strike_yaw_moment_nm)
        }

        /// True if a phase-resolved propeller blade or hub struck the sand.
        #[wasm_bindgen(getter)]
        pub fn impact_blade_struck(&self) -> bool {
            self.inner
                .impact_report()
                .is_some_and(|r| r.propeller_blade_struck || r.propeller_hub_struck)
        }

        /// Minimum propeller disk-envelope clearance observed over the flight [m].
        #[wasm_bindgen(getter)]
        pub fn impact_min_prop_clearance_m(&self) -> f64 {
            self.inner
                .impact_report()
                .map_or(f64::INFINITY, |r| r.min_prop_disk_clearance_m)
        }

        /// Plain-English summary of the physical airframe/propeller impact report.
        #[must_use]
        pub fn impact_summary(&self) -> String {
            self.inner
                .impact_report()
                .map_or_else(String::new, |r| r.summary_sentence())
        }

        /// The wind an entry point takes: finite, and no faster than [`super::system::MAX_WIND_MPS`]. A NaN in
        /// one component makes the speed NaN, which fails the same test.
        fn check_wind(x: f64, y: f64, z: f64) -> Result<(), JsValue> {
            let speed = (x * x + y * y + z * z).sqrt();
            if !speed.is_finite() || speed > super::system::MAX_WIND_MPS {
                return Err(JsValue::from_str(&format!(
                    "the wind must be finite and no faster than {} m/s",
                    super::system::MAX_WIND_MPS
                )));
            }
            Ok(())
        }

        /// Turn the pitch damper on or off. Its gains are the kernel emergence tests'
        /// (`super::system::PitchDamper::emergence_test`): hand-tuned for this model,
        /// not a historical pilot.
        pub fn set_assist(&mut self, on: bool) {
            self.inner
                .set_assist(on.then(|| super::system::PitchDamper::emergence_test(self.inner.card())));
        }

        /// Hold the wings level as well ([`super::system::WingLeveler::TUNED`]), or leave them to the cradle. With
        /// the pitch damper this makes a modern stabilizer, which the brothers did not have.
        pub fn set_wing_leveler(&mut self, on: bool) {
            self.inner
                .set_wing_leveler(on.then_some(super::system::WingLeveler::TUNED));
        }

        /// Whether the pitch damper is on.
        #[wasm_bindgen(getter)]
        pub fn assist_on(&self) -> bool {
            self.inner.controls().assist.is_some()
        }

        /// Advance `steps` coupled `fs_system::System` ticks of duration `dt_s`. A tick the
        /// kernel cuts at an event (a first touch, the rail's end) is shorter, so the call
        /// advances no more than `steps * dt_s`. Returns the number of steps the system
        /// accepted. A step the kernel refuses ends the call with its typed message, and the
        /// state stays at the last accepted step.
        pub fn advance(&mut self, dt_s: f64, steps: u32) -> Result<u32, JsValue> {
            if !dt_s.is_finite() || dt_s <= 0.0 || dt_s > 0.05 {
                return Err(JsValue::from_str("dt_s must lie in (0, 0.05]"));
            }
            // A negative count from the page reaches here wrapped to a huge positive one.
            if steps > 10_000 {
                return Err(JsValue::from_str("steps must be between 0 and 10000"));
            }
            let mut done = 0_u32;
            for _ in 0..steps {
                self.inner
                    .step(dt_s)
                    .map_err(|e| JsValue::from_str(&format!("after {done} steps: {e}")))?;
                done += 1;
            }
            Ok(done)
        }

        /// Read the live 6-DOF state & `fs_system::Ledger` JSON snapshot.
        #[must_use]
        pub fn snapshot_json(&self) -> String {
            self.inner.snapshot_json()
        }

        /// Write the live snapshot into `out` (`SNAPSHOT_F64S` words; the layout is
        /// documented on `FlyerFlightSystem::snapshot_into`). The page transfers the
        /// same array back for the next frame, so no snapshot allocates.
        pub fn snapshot_into(&mut self, out: &mut [f64]) -> Result<(), JsValue> {
            self.inner.snapshot_into(out).map_err(|e| JsValue::from_str(&e.to_string()))
        }

        /// Words of the record [`Self::air_into`] writes.
        #[wasm_bindgen(getter)]
        pub fn air_len(&self) -> usize {
            self.inner.air_len()
        }

        /// Write what the last step says about the air into `out`, a record for [`FlyerAirView::show`] (the
        /// layout is documented on `air::AIR_HEAD`).
        pub fn air_into(&self, out: &mut [f64]) -> Result<(), JsValue> {
            self.inner.air_into(out).map_err(refuse)
        }
    }

    fn refuse(e: super::system::FlyerSystemError) -> JsValue {
        JsValue::from_str(&e.to_string())
    }

    /// What a visitor may change about the aircraft of `year`, as a JSON list: each value's `name`, `unit`,
    /// `registered` value, `low` and `high` limits, and the `source` of the registered value.
    #[wasm_bindgen]
    pub fn flyer_design_ranges(year: f64) -> Result<String, JsValue> {
        let rows: Vec<String> = super::system::FlyerDesign::ranges(flyer_of(year)?)
            .iter()
            .map(|r| {
                format!(
                    "{{\"name\":\"{}\",\"unit\":\"{}\",\"registered\":{},\"low\":{},\"high\":{},\"source\":\"{}\"}}",
                    r.name,
                    r.unit,
                    r.registered,
                    r.limits[0],
                    r.limits[1],
                    super::json_escape(r.source)
                )
            })
            .collect();
        Ok(format!("[{}]", rows.join(",")))
    }

    fn flyer_of(year: f64) -> Result<super::system::Flyer, JsValue> {
        super::system::Flyer::of_year(year)
            .ok_or_else(|| JsValue::from_str("the engine flies the aircraft of 1903 and of 1905"))
    }

    /// How an aircraft of `design` moves in pitch from its level flight with nobody at the controls, as JSON: the
    /// airspeed of that flight, the static margin over the wing chord, and how fast the fastest motion grows and
    /// swings. Nothing is flown.
    #[wasm_bindgen]
    pub fn flyer_pitch_stability(design: &[f64]) -> Result<String, JsValue> {
        let card = card_of(FlyerScenario::KittyHawkDec17, design)?;
        let s = card.pitch_stability().map_err(refuse)?;
        Ok(format!(
            "{{\"level_speed_mps\":{},\"static_margin\":{},\"growth_per_s\":{},\"swing_rad_s\":{}}}",
            card.level_speed_mps, s.static_margin, s.growth_per_s, s.swing_rad_s
        ))
    }

    /// The aircraft a scenario flies, changed to `design`: its year and its five values.
    fn card_of(
        scenario: FlyerScenario,
        design: &[f64],
    ) -> Result<super::system::FlyerDynamicCard, JsValue> {
        let &[year, cg, elevator, droop, power, warp] = design else {
            return Err(JsValue::from_str("a design is a year and five numbers"));
        };
        let flyer = flyer_of(year)?;
        match scenario {
            FlyerScenario::KittyHawkDec17 => {
                super::system::FlyerDynamicCard::kitty_hawk_dec17(flyer)
            }
            FlyerScenario::Huffman1904Catapult => {
                super::system::FlyerDynamicCard::huffman_catapult(flyer)
            }
            FlyerScenario::AirborneTrim => super::system::FlyerDynamicCard::airborne_level(flyer),
        }
        .with_design(super::system::FlyerDesign::from_values([
            cg, elevator, droop, power, warp,
        ]))
        .map_err(|e| match e {
            // The page shows this sentence to whoever moved the sliders.
            super::system::FlyerSystemError::InvalidCard(why) => JsValue::from_str(&why),
            other => refuse(other),
        })
    }

    /// Triples of numbers as points.
    fn points(flat: &[f64]) -> Result<Vec<[f64; 3]>, JsValue> {
        if flat.len() % 3 != 0 {
            return Err(JsValue::from_str("points come as three numbers each"));
        }
        Ok(flat.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect())
    }

    /// The air around a flying or a recorded aircraft ([`super::air::FlyerAir`]). It flies nothing: it is shown
    /// the records [`FlyerDynamicAircraft::air_into`] writes, and may live in another worker. Points are in
    /// world axes, north-east-down [m].
    #[wasm_bindgen]
    pub struct FlyerAirView {
        inner: super::air::FlyerAir,
    }

    #[wasm_bindgen]
    impl FlyerAirView {
        /// The air around the aircraft [`FlyerDynamicAircraft::with_design`] builds for the same scenario and
        /// design.
        #[wasm_bindgen(constructor)]
        pub fn new(scenario: FlyerScenario, design: &[f64]) -> Result<Self, JsValue> {
            let inner = super::air::FlyerAir::new(&card_of(scenario, design)?).map_err(refuse)?;
            Ok(Self { inner })
        }

        /// Words of one record.
        #[wasm_bindgen(getter)]
        pub fn record_len(&self) -> usize {
            self.inner.record_len()
        }

        /// Show the next record.
        pub fn show(&mut self, record: &[f64]) -> Result<(), JsValue> {
            self.inner.show(record).map_err(refuse)
        }

        /// Places given from the centre of gravity in body axes (forward, right, down), in the world.
        pub fn to_world(&self, arms: &[f64]) -> Result<Vec<f64>, JsValue> {
            let mut out = Vec::with_capacity(arms.len());
            for arm in points(arms)? {
                out.extend(self.inner.to_world(arm).map_err(refuse)?);
            }
            Ok(out)
        }

        /// At one point: what the wind, the wings and the propellers each give the air (three numbers each)
        /// [m/s], then how fast the wings' flow spreads apart there [1/s], which is zero but for round-off.
        pub fn probe(&self, x: f64, y: f64, z: f64) -> Result<Vec<f64>, JsValue> {
            let v = self.inner.velocity([x, y, z]).map_err(refuse)?;
            let mut out = Vec::with_capacity(10);
            for part in [v.wind, v.wings, v.propellers] {
                out.extend(part);
            }
            out.push(self.inner.spreading([x, y, z]).map_err(refuse)?);
            Ok(out)
        }

        /// The velocity of the air at each point [m/s], as `seen`: 0 from the ground, 1 from aboard, 2 only what
        /// the aircraft adds to the wind.
        pub fn velocities(&self, at: &[f64], seen: u32) -> Result<Vec<f64>, JsValue> {
            let seen = match seen {
                0 => super::air::Seen::FromTheGround,
                1 => super::air::Seen::FromAboard,
                2 => super::air::Seen::Added,
                _ => {
                    return Err(JsValue::from_str(
                        "the air is seen from the ground (0), from aboard (1) or as added (2)",
                    ));
                }
            };
            let mut out = Vec::with_capacity(at.len());
            for p in points(at)? {
                out.extend(self.inner.seen(p, seen).map_err(refuse)?);
            }
            Ok(out)
        }

        /// What the drawn vortices of the two wings carry in the drawn air, and what the solver put on the wings
        /// along the same directions [N].
        pub fn wing_check(&self) -> Result<Vec<f64>, JsValue> {
            Ok(self.inner.wing_check().map_err(refuse)?.to_vec())
        }

        /// The path past the aircraft from each seed, `count` steps of `step_m` metres: `count + 1` points a seed.
        pub fn streamlines(
            &self,
            seeds: &[f64],
            step_m: f64,
            count: usize,
        ) -> Result<Vec<f64>, JsValue> {
            if !(step_m > 0.0 && step_m <= 1.0) || count > 2_000 {
                return Err(JsValue::from_str(
                    "a streamline takes up to 2000 steps of up to 1 m",
                ));
            }
            let mut out = Vec::new();
            for seed in points(seeds)? {
                self.inner
                    .streamline(seed, step_m, count, &mut out)
                    .map_err(refuse)?;
            }
            Ok(out.into_iter().flatten().collect())
        }

        /// Carry smoke with the air from the record before to this one, in place. False, and nothing moved,
        /// when the two records do not follow each other.
        pub fn carry(&self, smoke: &mut [f64]) -> Result<bool, JsValue> {
            let mut puffs = points(smoke)?;
            let moved = self.inner.carry(&mut puffs).map_err(refuse)?;
            for (word, x) in smoke.iter_mut().zip(puffs.into_iter().flatten()) {
                *word = x;
            }
            Ok(moved)
        }

        /// The solver's vortex lines, eight numbers each: 1 for a leg of the wake or 0 for a bound segment, its
        /// two ends, and its circulation, right-handed from the first end to the second [m^2/s].
        pub fn vortex_lines(&self, leg_m: f64) -> Result<Vec<f64>, JsValue> {
            let mut out = Vec::new();
            for (leg, from, to, circulation) in self.inner.vortex_lines(leg_m).map_err(refuse)? {
                out.push(f64::from(u8::from(leg)));
                out.extend(from);
                out.extend(to);
                out.push(circulation);
            }
            Ok(out)
        }

        /// The forces of the step, seven numbers each: what it is (`air::Arrow`), where it acts, and the vector
        /// [N; N m for the moment].
        pub fn forces(&self) -> Result<Vec<f64>, JsValue> {
            let mut out = Vec::new();
            for (what, at, force) in self.inner.forces().map_err(refuse)? {
                out.push(f64::from(what as u32));
                out.extend(at);
                out.extend(force);
            }
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const INERTIA: [f64; 3] = [0.9, 1.1, 1.7];
    const IDENTITY_Q: [f64; 4] = [1.0, 0.0, 0.0, 0.0];
    const OMEGA: [f64; 3] = [0.3, -1.2, 2.1];
    const DT: f64 = 1.0 / 120.0;

    #[test]
    fn aero_step_yaws_when_torque_is_applied() {
        let free = hello_spin(INERTIA, IDENTITY_Q, [0.0, 0.0, 0.0], DT, 120).unwrap();
        let yawed = aero_step(
            INERTIA,
            IDENTITY_Q,
            [0.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],
            DT,
            120,
        )
        .unwrap();
        assert!(
            (yawed.omega_body[1] - free.omega_body[1]).abs() > 1.0e-6,
            "yaw torque must change ω_y"
        );
        let n2: f64 = yawed.quaternion.iter().map(|v| v * v).sum();
        assert!((n2 - 1.0).abs() < 1.0e-12);
    }

    #[test]
    fn g1_aero_step_matches_uniform_angular_acceleration_in_angle_and_momentum() {
        // I_y = 2 and tau_y = 4 imply alpha_y = 2. A full torque kick
        // before the drift gets the final momentum right but over-rotates.
        // Check the independent analytic attitude as well, even for one tick.
        for steps in [1, 10, 120] {
            let end = aero_step(
                [1.5, 2.0, 2.5],
                IDENTITY_Q,
                [0.0, 0.3, 0.0],
                [0.0, 4.0, 0.0],
                DT,
                steps,
            )
            .unwrap();
            let t = f64::from(steps) * DT;
            let exact_angle = 0.3 * t + t * t;
            let exact = So3::exp(fs_ga::So3Tangent::new(Vec3::new(0.0, exact_angle, 0.0))).unwrap();
            let actual = rotation_from_boundary(end.quaternion).unwrap();
            let probe = Vec3::new(1.0, 0.0, 0.0);
            let error = (actual.rotate(probe).unwrap() - exact.rotate(probe).unwrap()).norm();
            assert!(error < 2e-12, "steps {steps}: attitude error {error}");
            assert!((2.0 * (end.omega_body[1] - 0.3) - 4.0 * t).abs() < 2e-12);
        }
    }

    #[test]
    fn hello_spin_is_deterministic_and_norm_preserving() {
        let a = hello_spin(INERTIA, IDENTITY_Q, OMEGA, DT, 4_800).unwrap();
        let b = hello_spin(INERTIA, IDENTITY_Q, OMEGA, DT, 4_800).unwrap();
        // Bit identity across two runs in one process.
        for i in 0..4 {
            assert_eq!(a.quaternion[i].to_bits(), b.quaternion[i].to_bits());
        }
        for i in 0..3 {
            assert_eq!(a.omega_body[i].to_bits(), b.omega_body[i].to_bits());
        }
        // Zero-step identity preserves exact omega bits even for non-exact I * omega / I pairs.
        let exact_zero = hello_spin([49.0, 1.3, 1.7], IDENTITY_Q, [1.0 / 49.0, 0.7, -0.3], DT, 0)
            .expect("zero-step spin succeeds");
        assert_eq!(exact_zero.omega_body[0].to_bits(), (1.0_f64 / 49.0).to_bits());
        assert_eq!(exact_zero.omega_body[1].to_bits(), 0.7_f64.to_bits());
        assert_eq!(exact_zero.omega_body[2].to_bits(), (-0.3_f64).to_bits());
        // Lie-group update preserves the unit norm by construction.
        let norm2: f64 = a.quaternion.iter().map(|v| v * v).sum();
        assert!((norm2 - 1.0).abs() < 1.0e-12, "norm² drift {norm2:e}");
    }

    #[test]
    fn hello_digest_is_stable_and_input_sensitive() {
        let base = hello_digest(INERTIA, IDENTITY_Q, OMEGA, DT, 480).unwrap();
        let again = hello_digest(INERTIA, IDENTITY_Q, OMEGA, DT, 480).unwrap();
        assert_eq!(base, again, "identical runs must digest identically");
        // GOLDEN: pinned trajectory digest for the canonical hello scenario.
        // Native aarch64/x86 and wasm-in-node must all reproduce this exact
        // value (the E6.2 six-lane program consumes it). Golden-bump protocol
        // applies to any change.
        // Golden bump 2026-11-29 (frankensim-zjdcm): hello_spin/hello_digest
        // upgraded from the old RK2 step (replaced by 5b0c66da59) to
        // fs_time::lie::compensated::rigid_body_momentum_step (9c36e0919d),
        // eliminating scalar det::cos/sin norm drift so MAX_HELLO_STEPS
        // (1,000,000 steps) completes without renormalization.
        assert_eq!(
            base, "6869d7493dce7ba3da50a8495187c1d09a6bf0abfe341c7f3bde669d983277b7",
            "canonical hello digest moved — determinism regression or an \
             intentional kernel change requiring the golden-bump protocol"
        );
        let mut omega = OMEGA;
        omega[2] += 1.0e-12;
        let perturbed = hello_digest(INERTIA, IDENTITY_Q, omega, DT, 480).unwrap();
        assert_ne!(base, perturbed, "a 1e-12 input change must move the digest");

        let half = core::f64::consts::FRAC_1_SQRT_2;
        let positive = [half, 0.0, 0.0, half];
        let negative = positive.map(|coordinate| -coordinate);
        assert_eq!(
            hello_spin(INERTIA, positive, OMEGA, DT, 32).unwrap(),
            hello_spin(INERTIA, negative, OMEGA, DT, 32).unwrap(),
        );
        assert_eq!(
            hello_digest(INERTIA, positive, OMEGA, DT, 32).unwrap(),
            hello_digest(INERTIA, negative, OMEGA, DT, 32).unwrap(),
            "a trajectory digest must identify the canonical rotation, not its raw quaternion representative",
        );
    }

    #[test]
    fn refusals_are_typed_ranked_and_cap_exact() {
        // Cap AND cap+1 (workspace law).
        hello_spin(INERTIA, IDENTITY_Q, OMEGA, DT, MAX_HELLO_STEPS - 1)
            .expect("cap - 1 is admitted");
        let at_cap = hello_spin(INERTIA, IDENTITY_Q, OMEGA, DT, MAX_HELLO_STEPS);
        assert!(at_cap.is_ok(), "the cap itself is admitted: {at_cap:?}");
        let over = hello_spin(INERTIA, IDENTITY_Q, OMEGA, DT, MAX_HELLO_STEPS + 1).unwrap_err();
        assert_eq!(over.code, "step-budget-exceeded");
        assert!(!over.ranked_repairs.is_empty());

        let digest_over =
            hello_digest(INERTIA, IDENTITY_Q, OMEGA, DT, MAX_HELLO_STEPS + 1).unwrap_err();
        assert_eq!(digest_over.code, "step-budget-exceeded");
        let aero_over = aero_step(
            INERTIA,
            IDENTITY_Q,
            OMEGA,
            [0.0; 3],
            DT,
            MAX_HELLO_STEPS + 1,
        )
        .unwrap_err();
        assert_eq!(aero_over.code, "step-budget-exceeded");

        let nan = hello_spin([f64::NAN, 1.0, 1.0], IDENTITY_Q, OMEGA, DT, 1).unwrap_err();
        assert_eq!(nan.code, "non-finite-input");
        let neg = hello_spin([-1.0, 1.0, 1.0], IDENTITY_Q, OMEGA, DT, 1).unwrap_err();
        assert_eq!(neg.code, "non-positive-inertia");
        let skew = hello_spin(INERTIA, [1.0, 0.5, 0.0, 0.0], OMEGA, DT, 1).unwrap_err();
        assert_eq!(skew.code, "non-unit-quaternion");
        let dt = hello_spin(INERTIA, IDENTITY_Q, OMEGA, 2.0, 1).unwrap_err();
        assert_eq!(dt.code, "timestep-outside-domain");
    }

    #[test]
    fn json_envelope_is_wellformed_for_ok_and_refusal() {
        let ok = hello_spin_json(INERTIA, IDENTITY_Q, OMEGA, DT, 10);
        assert!(ok.starts_with("{\"ok\":{"), "{ok}");
        assert!(ok.contains("\"steps\":10"));
        let bad = hello_spin_json(INERTIA, IDENTITY_Q, OMEGA, -1.0, 10);
        assert!(bad.starts_with("{\"refusal\":{"), "{bad}");
        assert!(bad.contains("\"code\":\"timestep-outside-domain\""));
        assert!(bad.contains("ranked_repairs"));
        // Hostile message content must escape cleanly.
        let hostile = refusal_envelope(&Refusal {
            code: "x",
            message: "quote\" backslash\\ newline\n".into(),
            ranked_repairs: vec!["tab\there".into()],
        });
        assert!(hostile.contains("quote\\\" backslash\\\\ newline\\n"));
        assert!(hostile.contains("tab\\there"));
    }
}
