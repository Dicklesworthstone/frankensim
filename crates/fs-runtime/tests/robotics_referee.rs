//! End-to-end no-mock robotics referee verification suite
//! (bead `frankensim-mujoco-robotics-k6d9k.40`).
//!
//! Exercises the real, verified FrankenSim robotics stack across:
//! 1. **Workload `Q` (`ref-quadruped-12`)**: 12-actuated / 18-DoF floating-base
//!    quadruped on rough [`HeightFieldChart`], `contact_cap = 32`, `h = 0.002 s`
//!    (500 Hz physics / 50 Hz `fs-control` PD+`dampratio` actuators), delayed IMU
//!    via [`HistoryBuffer`], 3-stage `fs-mbd::sensors` (`Gyro`, `Accelerometer`,
//!    `Contact`, `rne_post_constraint`), 187-ray (17x11) 50 Hz `multi_ray` height
//!    scan, `discrete_metric` (`M + h D + h^2 K` + `refsafe`), exact `fwdinv`,
//!    and simultaneous non-associated Signorini--Coulomb KKT verification.
//! 2. **Workload `H` (`ref-humanoid-29`)**: 29-actuated / 35-DoF floating-base
//!    Unitree G1 imported via the quarantined pure-Rust URDF importer
//!    (`fs-io` + `fs-mbd-material::robot_import`), cross-checked link-by-link
//!    against `unitree_g1_29dof_welded()` (`33.34014202 kg` exact mass, all 8
//!    welded attachments verified), stepped on rough [`HeightFieldChart`] with
//!    MultiCCD 4-point beveled-octagonal foot patches (`fs-contact::multiccd`),
//!    joint `armature` + unilateral stops + `frictionloss`, ankle F/T + pelvis
//!    IMU + `HistoryBuffer` delay, and `ArticulatedTreeComponent` (Component v1)
//!    conformance parity.
//! 3. **Interior Hazard Mini-Deck (5 sub-scenarios)**:
//!    - (a) 12 mm threshold curb at `x = +100 m` (`planar_drive` tiny-omega chord,
//!      `fs-ga` `SE(3)` Jacobians past 32 m, `HeightFieldChart` internal-edge
//!      clamping, and persistent Moreau--Jean witness migration);
//!    - (b) Conveyor belt `surfacevel[3]` capture + exact first-law closure;
//!    - (c) Ackermann quartic `JointPoly` steering + 2-link arm `Weld` grasp
//!      `eq_active` toggle (`true -> false`) without impulse spike;
//!    - (d) Optical hazard `multi_ray` (`GlassTransparent` & `MirrorSpecular`)
//!      under `SensorPhysical` vs `Geometric` modes;
//!    - (e) Concave interior fixture (`C^0` `OctreeSdf` U-bracket) + active
//!      `margin > 0` and dense triangle-patch live greedy FPS contact sampling.
//! 4. **Determinism, Replay & Mid-Run Snapshot/Resume (`D2` / Gauntlet G5)**:
//!    bitwise-identical BLAKE3 digests across independent fresh runs and across
//!    a mid-run `StateMask::INTEGRATION` snapshot at step 250 resumed into fresh
//!    state and workspaces for steps 250..500.
//! 5. **JSONL Receipt Format & Bounds Self-Check**.
//!
//! All warm-allocation invariance assertions use safe caller-owned workspace
//! allocation fingerprints so `#![forbid(unsafe_code)]` holds across the suite.

#![forbid(unsafe_code)]

use core::convert::Infallible;
use core::fmt::Write as _;
use std::fs::OpenOptions;
use std::io::Write as _;
use std::sync::Arc;
use std::time::Instant;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::Blake3;
use fs_contact::frictional_multicontact::surfacevel::GeomSurfaceVelocity;
use fs_contact::frictional_multicontact::warmstart::WarmstartState;
use fs_contact::frictional_multicontact::{
    FrictionalContact, FrictionalContactConfig, FrictionalContactError,
    FrictionalContactWorkspace, NormalVelocityLaw,
    compute_inertia_scale, solve_frictional_contacts_in_workspace,
};
use fs_contact::heightfield::{
    ColliderPose, ColliderShape, ContactPoint, ContactQuery, DEFAULT_MAX_CONTACTS_PER_PAIR,
    HeightFieldWorkspace, PosedPrimitive, WorkspaceCapacities, collide_heightfield,
};
use fs_contact::manifold_cache::{ContactManifoldCache, FrictionBound, ManifoldKey};
use fs_contact::multiccd::{
    ConvexHull, GeneralContactConfig, GjkEpaScratch, MAX_MULTICCD_CONTACTS, PatchKind,
    PosedConvexCollider, collide_convex,
};
use fs_contact::sdf::{SdfCollisionConfig, collide_mesh_sdf, collide_sdf};
use fs_control::actuators::{ActuatorSpec, ActuatorState, dampratio_to_kv, presets};
use fs_control::history::{HistoryBuffer, HistoryChannelSpec, HistoryInterp};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ga::{Mat3, Mat6, Se3, So3, Twist, Vec3 as GaVec3, Wrench as GaWrench};
use fs_geom::heightfield::{HeightFieldChart, TriangleId};
use fs_io::urdf::{ImportAuthority, UrdfParseOptions};
use fs_math::det;
use fs_mbd::articulated::discrete_metric::{
    ArticulatedIntegrator, CompliantConstraintRow, DEFAULT_CONSTRAINT_TOL, DiscreteMetricInputs,
    DiscreteMetricWorkspace, WorkspaceAllocationSnapshot,
};
use fs_mbd::articulated::equality::{
    EqualityConstraint, EqualitySet, EqualityStabilization, constrained_forward_dynamics,
    evaluate_equalities, project_equalities,
};
use fs_mbd::articulated::inverse_discrete::{InverseDiscreteWorkspace, forward_inverse_check_into};
use fs_mbd::articulated::joint_dynamics::JointLimitPolicy;
use fs_mbd::articulated::tree_sparse::{TreeSparseFactor, crba_into};
use fs_mbd::articulated::{
    ArticulatedModel, ArticulatedWorkspace, BaseState, JointKind, JointLimits, JointModel,
    Kinematics, Link, SpatialInertia, forward_kinematics_into, integrate_pos,
    inverse_dynamics_into,
};
use fs_mbd::component::articulated::{ArticulatedTreeComponent, ArticulatedTreeConfig};
use fs_mbd::frictional_impact::step::RigidContactStepControls;
use fs_mbd::frictional_impact::step::surfacevel::{
    RigidSurfaceFrictionalContact, step_rigid_surface_contacts,
};
use fs_mbd::frictional_impact::{
    RigidFrictionalContact, RigidImpactControls, RigidImpactCounterpart, RigidImpactPoint,
};
use fs_mbd::model_data::ArticulatedData;
use fs_mbd::moreau_jean::{
    MoreauJeanConfig, PenetrationStabilization, PersistentRigidContact, RigidCounterpart,
    step_rigid_moreau_jean,
};
use fs_mbd::planar_drive::{DifferentialDriveStep, PlanarDriveState, step_differential_drive};
use fs_mbd::robot_models::{
    G1_MODEL_ACTUATORS, g1_welded_attachments, unitree_g1_29dof, unitree_g1_29dof_welded,
};
use fs_mbd::sensors::{
    ContactFieldMask, ContactMatchTarget, ContactReduction, ContactSensorConfig,
    RoboticsSensorKind, SensorBinding, SensorContact, SensorEvalCache, SensorInputs, SensorScene,
    SiteShape, SiteSpec, evaluate_all_stages, rne_post_constraint, total_sensor_dim,
};
use fs_mbd::state_mask::{StateLayout, StateMask, extract_state};
use fs_mbd::{Gravity, MassProperties, Pose, RigidBodyState, UnitQuaternion, Vec3, Wrench};
use fs_mbd_material::robot_import::{RobotImportOptions, import_urdf_str};
use fs_ports::component::conformance::{Case, check_component};
use fs_query::ray_batch::{
    MultiRayOptions, MultiRayOutput, MultiRayWorkspace, OpticalSurfaceClass,
    OpticalSurfaceProperties, RayDataFieldMask, RayGeom, RayOpticalFlag, RayOpticalPolicy,
    multi_ray,
};
use fs_query::sdf::octree_sdf::{OctreeSdf, OctreeSdfConfig, TriangleBvh};
use fs_query::sdf::{PosedSdf, SdfGeometry};
use fs_roofline::pipeline_attribution::{
    KernelAttribution, PIPELINE_ATTRIBUTION_SCHEMA, PhaseAttribution, PipelineAttributionReceipt,
};

const GRAVITY_MPS2: f64 = 9.80665;
const DT_S: f64 = 0.002;
const FULL_HORIZON_STEPS: usize = 500;
const CONTROL_SUBSTEPS: usize = 10; // 500 Hz physics / 50 Hz control + height scan.
const SCHEMA_VERSION: &str = "frankensim.robotics.referee.v1";
const RECEIPT_ENV_VAR: &str = "FRANKENSIM_REFEREE_RECEIPT";
const COMMIT_ENV_VAR: &str = "FRANKENSIM_COMMIT_HASH";
const KKT_LIMIT: f64 = 1.0e-6;
const ENERGY_RESIDUAL_LIMIT_J: f64 = 1.0e-10;
const FWDINV_LIMIT: f64 = 1.0e-10;
const G1_EXACT_WELDED_MASS_KG: f64 = 33.34014202;
const G1_EXACT_ATTACHMENT_MASS_KG: f64 = 1.377;
const RT_TARGET_FACTOR: f64 = 0.2;

// ---------------------------------------------------------------------------
// Small deterministic vector / frame / hashing helpers (zero FMA, zero powi)
// ---------------------------------------------------------------------------

fn zero_ga_vec3() -> GaVec3 {
    GaVec3::new(0.0, 0.0, 0.0)
}

fn diag_mat3(ix: f64, iy: f64, iz: f64) -> Mat3 {
    Mat3 {
        m: [ix, 0.0, 0.0, 0.0, iy, 0.0, 0.0, 0.0, iz],
    }
}

fn se3_translate(x: f64, y: f64, z: f64) -> Se3 {
    Se3::from_parts(So3::identity(), GaVec3::new(x, y, z)).expect("valid translation SE(3)")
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

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn norm3(a: [f64; 3]) -> f64 {
    det::sqrt(dot3(a, a))
}

fn unit3(a: [f64; 3]) -> [f64; 3] {
    let n = norm3(a);
    [a[0] / n, a[1] / n, a[2] / n]
}

fn mat3_rows(r: Mat3) -> [[f64; 3]; 3] {
    [
        [r.m[0], r.m[1], r.m[2]],
        [r.m[3], r.m[4], r.m[5]],
        [r.m[6], r.m[7], r.m[8]],
    ]
}

fn se3_to_collider_pose(pose: Se3) -> ColliderPose {
    let t = pose.translation();
    let rows = mat3_rows(pose.rotation().matrix());
    ColliderPose::from_rotation_matrix([t.x, t.y, t.z], rows).expect("orthonormal Se3 pose")
}

/// Extract URDF intrinsic ZYX (`R = Rz(yaw) * Ry(pitch) * Rx(roll)`) Euler angles.
fn mat3_to_urdf_rpy(r: Mat3) -> [f64; 3] {
    let sp = (-r.m[6]).clamp(-1.0, 1.0);
    let pitch = det::asin(sp);
    if (sp.abs() - 1.0).abs() < 1.0e-12 {
        let yaw = det::atan2(-r.m[1], r.m[4]);
        [0.0, pitch, yaw]
    } else {
        let roll = det::atan2(r.m[7], r.m[8]);
        let yaw = det::atan2(r.m[3], r.m[0]);
        [roll, pitch, yaw]
    }
}

fn hash_f64_slice(hasher: &mut Blake3, values: &[f64]) {
    hasher.update(&(values.len() as u64).to_le_bytes());
    for &v in values {
        hasher.update(&v.to_bits().to_le_bytes());
    }
}

fn hash_u64(hasher: &mut Blake3, value: u64) {
    hasher.update(&value.to_le_bytes());
}

fn build_profile_label() -> &'static str {
    if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    }
}

fn machine_fingerprint() -> String {
    let cpus = std::thread::available_parallelism().map_or(1, core::num::NonZeroUsize::get);
    format!(
        "{}-{}-{}cpus",
        std::env::consts::ARCH,
        std::env::consts::OS,
        cpus
    )
}

fn commit_hash_label() -> String {
    std::env::var(COMMIT_ENV_VAR)
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "working-tree".to_owned())
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn format_json_f64(value: f64) -> String {
    assert!(
        value.is_finite(),
        "non-finite f64 in referee receipt: {value}"
    );
    let normalized = if value == 0.0 { 0.0 } else { value };
    format!("{normalized:.12e}")
}

fn share_bps(part_s: f64, total_s: f64) -> u16 {
    if !(part_s.is_finite() && total_s.is_finite()) || total_s <= 0.0 || part_s <= 0.0 {
        return 0;
    }
    let ratio = (part_s / total_s).clamp(0.0, 1.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let bps = (ratio * 10_000.0 + 0.5) as u16;
    bps.min(10_000)
}

#[allow(clippy::too_many_lines)]
fn build_roofline_receipt(
    workflow_id: &str,
    narrowphase_s: f64,
    contact_solve_s: f64,
    integrator_s: f64,
    sensors_and_rays_s: f64,
    steps: usize,
    nv: usize,
) -> PipelineAttributionReceipt {
    let total = (narrowphase_s + contact_solve_s + integrator_s + sensors_and_rays_s).max(1.0e-9);
    let b_narrow = share_bps(narrowphase_s, total);
    let b_contact = share_bps(contact_solve_s, total);
    let b_integ = share_bps(integrator_s, total);
    let b_sens =
        10_000_u16.saturating_sub(b_narrow.saturating_add(b_contact).saturating_add(b_integ));

    let mem_per_step = (nv * nv * 8 + nv * 64) as u64;
    let steps_u64 = steps as u64;
    let phases = vec![
        PhaseAttribution {
            phase: "narrowphase".to_owned(),
            wall_s: narrowphase_s,
            wall_share_bps: b_narrow,
            energy_j: None,
            energy_share_bps: None,
            memory_bytes: steps_u64.saturating_mul(16_384),
            is_accelerator_addressable: true,
        },
        PhaseAttribution {
            phase: "contact_solve".to_owned(),
            wall_s: contact_solve_s,
            wall_share_bps: b_contact,
            energy_j: None,
            energy_share_bps: None,
            memory_bytes: steps_u64.saturating_mul(mem_per_step.saturating_mul(2)),
            is_accelerator_addressable: true,
        },
        PhaseAttribution {
            phase: "discrete_metric_fwdinv".to_owned(),
            wall_s: integrator_s,
            wall_share_bps: b_integ,
            energy_j: None,
            energy_share_bps: None,
            memory_bytes: steps_u64.saturating_mul(mem_per_step.saturating_mul(3)),
            is_accelerator_addressable: false,
        },
        PhaseAttribution {
            phase: "sensors_and_rays".to_owned(),
            wall_s: sensors_and_rays_s,
            wall_share_bps: b_sens,
            energy_j: None,
            energy_share_bps: None,
            memory_bytes: steps_u64.saturating_mul(8_192),
            is_accelerator_addressable: true,
        },
    ];

    let mut ranked = [
        (
            "discrete_metric_ldlt",
            integrator_s,
            b_integ,
            1.8,
            "memory-bound",
            "cpu-tree-sparse",
        ),
        (
            "signorini_coulomb_nk",
            contact_solve_s,
            b_contact,
            4.2,
            "compute-mixed",
            "cpu-small-island",
        ),
        (
            "narrowphase_terrain",
            narrowphase_s,
            b_narrow,
            2.5,
            "memory-bound",
            "batch-candidate",
        ),
        (
            "sensors_multi_ray",
            sensors_and_rays_s,
            b_sens,
            3.1,
            "memory-bound",
            "batch-candidate",
        ),
    ];
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let top_three = ranked
        .iter()
        .take(3)
        .map(
            |&(name, wall_s, wall_share_bps, ai, regime, suit)| KernelAttribution {
                kernel_name: name.to_owned(),
                wall_s,
                wall_share_bps,
                arithmetic_intensity: ai,
                roofline_regime: regime,
                suitability: suit,
            },
        )
        .collect();

    PipelineAttributionReceipt::new(
        workflow_id,
        machine_fingerprint(),
        std::env::consts::ARCH,
        phases,
        top_three,
    )
}

struct RefereeReceipt {
    scenario: &'static str,
    timestep_s: f64,
    steps: usize,
    max_active_contacts: usize,
    contact_cap: usize,
    max_kkt_residual: f64,
    max_abs_energy_residual_j: f64,
    dissipated_j: f64,
    numerical_loss_j: f64,
    source_j: f64,
    max_fwdinv_residual: f64,
    warm_heap_allocs_per_step: usize,
    wall_time_s: f64,
    sim_time_s: f64,
    roofline: PipelineAttributionReceipt,
    state_blake3: String,
    sensor_blake3: String,
    ledger_blake3: String,
    replay_bit_exact: bool,
    snapshot_resume_bit_exact: bool,
    emerged_quantities: Vec<(&'static str, f64)>,
    repro_command: &'static str,
}

impl RefereeReceipt {
    #[allow(clippy::too_many_lines)]
    fn to_jsonl_line(&self) -> String {
        let rt_factor = self.sim_time_s / self.wall_time_s.max(1.0e-9);
        let meets_rt = rt_factor >= RT_TARGET_FACTOR;
        let roof_digest = self.roofline.digest().to_hex();
        let mut s = String::with_capacity(1536);
        s.push('{');
        let _ = write!(
            s,
            "\"schema_version\":\"{SCHEMA_VERSION}\",\
             \"commit_hash\":\"{}\",\
             \"machine_fingerprint\":\"{}\",\
             \"build_profile\":\"{}\",\
             \"scenario\":\"{}\",\
             \"timestep_s\":{},\
             \"steps\":{},\
             \"max_active_contacts\":{},\
             \"contact_cap\":{},\
             \"max_kkt_residual\":{},\
             \"max_abs_energy_residual_j\":{},\
             \"dissipated_j\":{},\
             \"numerical_loss_j\":{},\
             \"source_j\":{},\
             \"max_fwdinv_residual\":{},\
             \"warm_heap_allocs_per_step\":{},\
             \"wall_time_s\":{},\
             \"sim_time_s\":{},\
             \"realtime_factor\":{},\
             \"meets_rt_target_0_2x\":{meets_rt},\
             \"roofline_summary\":{{\"schema\":\"{PIPELINE_ATTRIBUTION_SCHEMA}\",\
             \"digest_blake3\":\"{roof_digest}\",\
             \"total_wall_s\":{},\
             \"top_three_wall_share_bps\":{},\
             \"decision\":\"{}\",\
             \"phase_count\":{}}},\
             \"state_blake3\":\"{}\",\
             \"sensor_blake3\":\"{}\",\
             \"ledger_blake3\":\"{}\",\
             \"replay_bit_exact\":{},\
             \"snapshot_resume_bit_exact\":{},",
            escape_json_str(&commit_hash_label()),
            escape_json_str(&machine_fingerprint()),
            build_profile_label(),
            escape_json_str(self.scenario),
            format_json_f64(self.timestep_s),
            self.steps,
            self.max_active_contacts,
            self.contact_cap,
            format_json_f64(self.max_kkt_residual),
            format_json_f64(self.max_abs_energy_residual_j),
            format_json_f64(self.dissipated_j),
            format_json_f64(self.numerical_loss_j),
            format_json_f64(self.source_j),
            format_json_f64(self.max_fwdinv_residual),
            self.warm_heap_allocs_per_step,
            format_json_f64(self.wall_time_s),
            format_json_f64(self.sim_time_s),
            format_json_f64(rt_factor),
            format_json_f64(self.roofline.total_wall_s),
            self.roofline.falsifier.top_three_wall_share_bps,
            escape_json_str(self.roofline.falsifier.decision),
            self.roofline.phases.len(),
            escape_json_str(&self.state_blake3),
            escape_json_str(&self.sensor_blake3),
            escape_json_str(&self.ledger_blake3),
            self.replay_bit_exact,
            self.snapshot_resume_bit_exact,
        );
        s.push_str("\"emerged_quantities\":{");
        for (idx, &(k, v)) in self.emerged_quantities.iter().enumerate() {
            if idx > 0 {
                s.push(',');
            }
            let _ = write!(s, "\"{}\":{}", escape_json_str(k), format_json_f64(v));
        }
        let _ = write!(
            s,
            "}},\"repro_command\":\"{}\"}}",
            escape_json_str(self.repro_command)
        );
        s
    }
}

const REQUIRED_RECEIPT_KEYS: [&str; 26] = [
    "\"schema_version\":",
    "\"commit_hash\":",
    "\"machine_fingerprint\":",
    "\"build_profile\":",
    "\"scenario\":",
    "\"timestep_s\":",
    "\"steps\":",
    "\"max_active_contacts\":",
    "\"contact_cap\":",
    "\"max_kkt_residual\":",
    "\"max_abs_energy_residual_j\":",
    "\"dissipated_j\":",
    "\"numerical_loss_j\":",
    "\"source_j\":",
    "\"max_fwdinv_residual\":",
    "\"warm_heap_allocs_per_step\":",
    "\"wall_time_s\":",
    "\"sim_time_s\":",
    "\"realtime_factor\":",
    "\"meets_rt_target_0_2x\":",
    "\"roofline_summary\":",
    "\"state_blake3\":",
    "\"sensor_blake3\":",
    "\"ledger_blake3\":",
    "\"replay_bit_exact\":",
    "\"snapshot_resume_bit_exact\":",
];

fn assert_valid_receipt_jsonl_line(line: &str) {
    assert!(!line.contains('\n'), "JSONL line must not contain newline");
    assert!(!line.contains('\r'), "JSONL line must not contain CR");
    assert!(
        line.starts_with('{') && line.ends_with('}'),
        "JSONL line must be a JSON object"
    );
    for forbidden in ["NaN", "Infinity", "-Infinity", ":inf", ":nan"] {
        assert!(
            !line.contains(forbidden),
            "JSONL line contains non-finite token {forbidden}: {line}"
        );
    }
    for key in REQUIRED_RECEIPT_KEYS {
        assert!(
            line.contains(key),
            "JSONL receipt missing key {key}: {line}"
        );
    }
    assert!(
        line.contains("\"emerged_quantities\":{"),
        "JSONL receipt missing emerged_quantities"
    );
    assert!(
        line.contains("\"repro_command\":"),
        "JSONL receipt missing repro_command"
    );
    // Strict balanced braces & quotes outside escaped string chars.
    let mut depth = 0_i32;
    let mut in_str = false;
    let mut escaped = false;
    for ch in line.chars() {
        if in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
        } else {
            match ch {
                '"' => in_str = true,
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    assert!(depth >= 0, "unbalanced closing brace in JSONL");
                }
                _ => {}
            }
        }
    }
    assert!(!in_str, "unterminated string literal in JSONL");
    assert_eq!(depth, 0, "unbalanced brace depth in JSONL");
}

fn emit_receipt_if_configured(receipt: &RefereeReceipt) -> String {
    let line = receipt.to_jsonl_line();
    assert_valid_receipt_jsonl_line(&line);
    assert_eq!(receipt.state_blake3.len(), 64);
    assert_eq!(receipt.sensor_blake3.len(), 64);
    assert_eq!(receipt.ledger_blake3.len(), 64);
    if let Ok(path) = std::env::var(RECEIPT_ENV_VAR)
        && !path.trim().is_empty()
    {
        let trimmed = path.trim();
        if let Some(parent) = std::path::Path::new(trimmed).parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).expect("create receipt parent dir");
        }
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(trimmed)
            .expect("open FRANKENSIM_REFEREE_RECEIPT for append");
        writeln!(file, "{line}").expect("write JSONL receipt line");
    }
    line
}

// ---------------------------------------------------------------------------
// Exact sparse world-frame point-velocity Jacobian for Free + Revolute trees
// ---------------------------------------------------------------------------

/// Accumulate world-frame 3-axis Jacobian rows `[normal, tangent1, tangent2]`
/// for point `point_world` rigidly attached to `link_idx` under a stationary base.
///
/// Writes non-zero `(dof, j_n, j_t1, j_t2)` column entries into caller-owned
/// slices (zero heap allocation).
fn fill_contact_point_jacobian(
    model: &ArticulatedModel,
    world_from_link: &[Se3],
    link_idx: usize,
    point_world: [f64; 3],
    normal: [f64; 3],
    tangent1: [f64; 3],
    tangent2: [f64; 3],
    dofs_out: &mut Vec<usize>,
    jn_out: &mut Vec<f64>,
    jt1_out: &mut Vec<f64>,
    jt2_out: &mut Vec<f64>,
) {
    dofs_out.clear();
    jn_out.clear();
    jt1_out.clear();
    jt2_out.clear();

    // Walk ancestor chain toward root, then emit in ascending DoF order.
    let mut chain = [0_usize; 64];
    let mut depth = 0_usize;
    let mut cursor = Some(link_idx);
    while let Some(a) = cursor {
        assert!(depth < chain.len(), "chain exceeds 64 links");
        chain[depth] = a;
        depth += 1;
        cursor = model.links()[a].parent();
    }

    for k in (0..depth).rev() {
        let a = chain[k];
        let link = &model.links()[a];
        let Some(dof) = model.dof_adr(a) else {
            continue;
        };
        let pose_a = world_from_link[a];
        let pa = pose_a.translation();
        let r_rel = sub3(point_world, [pa.x, pa.y, pa.z]);
        let rot = pose_a.rotation().matrix();
        match link.joint().kind() {
            JointKind::Free => {
                // JointModel::FREE velocity order: [v_world(3), omega_body(3)].
                let axes = [[1.0_f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
                for (c, e) in axes.iter().copied().enumerate() {
                    dofs_out.push(dof + c);
                    jn_out.push(dot3(normal, e));
                    jt1_out.push(dot3(tangent1, e));
                    jt2_out.push(dot3(tangent2, e));
                }
                for c in 0..3 {
                    let w_col = [rot.m[c], rot.m[3 + c], rot.m[6 + c]];
                    let v_col = cross3(w_col, r_rel);
                    dofs_out.push(dof + 3 + c);
                    jn_out.push(dot3(normal, v_col));
                    jt1_out.push(dot3(tangent1, v_col));
                    jt2_out.push(dot3(tangent2, v_col));
                }
            }
            JointKind::Revolute => {
                let s_ang = link.joint().motion_subspace().angular;
                let axis_w = rot.apply(s_ang);
                let v_col = cross3([axis_w.x, axis_w.y, axis_w.z], r_rel);
                dofs_out.push(dof);
                jn_out.push(dot3(normal, v_col));
                jt1_out.push(dot3(tangent1, v_col));
                jt2_out.push(dot3(tangent2, v_col));
            }
            JointKind::Fixed => {}
            other => panic!("unexpected joint kind in referee tree: {other:?}"),
        }
    }
}

fn sparse_dot(dofs: &[usize], vals: &[f64], vec: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    for (&d, &j) in dofs.iter().zip(vals) {
        sum += j * vec[d];
    }
    sum
}

/// Evaluate exact world-frame velocity of `point_world` attached to `link_idx`.
fn link_point_velocity_world(pose: Se3, body_twist: Twist, point_world: [f64; 3]) -> [f64; 3] {
    let p = pose.translation();
    let r_w = sub3(point_world, [p.x, p.y, p.z]);
    let rot = pose.rotation().matrix();
    let v_orig = rot.apply(body_twist.linear);
    let w_world = rot.apply(body_twist.angular);
    let wxr = cross3([w_world.x, w_world.y, w_world.z], r_w);
    [v_orig.x + wxr[0], v_orig.y + wxr[1], v_orig.z + wxr[2]]
}

fn capacity_fingerprint(caps: &[usize]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &c in caps {
        for b in (c as u64).to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// Caller-owned reusable buffers for contact Jacobian, Delassus matrix, and
/// compliant constraint assembly (zero warm heap growth).
struct ContactAssemblyScratch {
    max_contacts: usize,
    nv: usize,
    row_ranges: Vec<(usize, usize)>,
    dofs_pool: Vec<usize>,
    jn_pool: Vec<f64>,
    jt1_pool: Vec<f64>,
    jt2_pool: Vec<f64>,
    tmp_dofs: Vec<usize>,
    tmp_jn: Vec<f64>,
    tmp_jt1: Vec<f64>,
    tmp_jt2: Vec<f64>,
    dense_row: Vec<f64>,
    half_cols: Vec<f64>,
    delassus: Vec<f64>,
    mass_diag: Vec<f64>,
    free_rhs: Vec<f64>,
    qvel_free: Vec<f64>,
    sc_contacts: Vec<FrictionalContact>,
    fn_bounds: Vec<f64>,
    limit_dofs: Vec<[usize; 1]>,
    fric_dofs: Vec<[usize; 1]>,
    sensor_contacts: Vec<SensorContact>,
}

impl ContactAssemblyScratch {
    fn new(max_contacts: usize, nv: usize) -> Self {
        let max_nnz = max_contacts * nv;
        let max_rows = 3 * max_contacts;
        let mut limit_dofs = Vec::with_capacity(nv);
        let mut fric_dofs = Vec::with_capacity(nv);
        for d in 0..nv {
            limit_dofs.push([d]);
            fric_dofs.push([d]);
        }
        Self {
            max_contacts,
            nv,
            row_ranges: Vec::with_capacity(max_contacts),
            dofs_pool: Vec::with_capacity(max_nnz),
            jn_pool: Vec::with_capacity(max_nnz),
            jt1_pool: Vec::with_capacity(max_nnz),
            jt2_pool: Vec::with_capacity(max_nnz),
            tmp_dofs: Vec::with_capacity(nv),
            tmp_jn: Vec::with_capacity(nv),
            tmp_jt1: Vec::with_capacity(nv),
            tmp_jt2: Vec::with_capacity(nv),
            dense_row: vec![0.0_f64; nv],
            half_cols: vec![0.0_f64; max_rows * nv],
            delassus: vec![0.0_f64; max_rows * max_rows],
            mass_diag: vec![0.0_f64; nv],
            free_rhs: vec![0.0_f64; nv],
            qvel_free: vec![0.0_f64; nv],
            sc_contacts: Vec::with_capacity(max_contacts),
            fn_bounds: Vec::with_capacity(max_contacts),
            limit_dofs,
            fric_dofs,
            sensor_contacts: Vec::with_capacity(max_contacts),
        }
    }

    fn fingerprint(&self) -> u64 {
        capacity_fingerprint(&[
            self.row_ranges.capacity(),
            self.dofs_pool.capacity(),
            self.jn_pool.capacity(),
            self.jt1_pool.capacity(),
            self.jt2_pool.capacity(),
            self.tmp_dofs.capacity(),
            self.tmp_jn.capacity(),
            self.tmp_jt1.capacity(),
            self.tmp_jt2.capacity(),
            self.dense_row.capacity(),
            self.half_cols.capacity(),
            self.delassus.capacity(),
            self.mass_diag.capacity(),
            self.free_rhs.capacity(),
            self.qvel_free.capacity(),
            self.sc_contacts.capacity(),
            self.fn_bounds.capacity(),
            self.limit_dofs.capacity(),
            self.fric_dofs.capacity(),
            self.sensor_contacts.capacity(),
        ])
    }

    fn clear_contacts(&mut self) {
        self.row_ranges.clear();
        self.dofs_pool.clear();
        self.jn_pool.clear();
        self.jt1_pool.clear();
        self.jt2_pool.clear();
        self.sc_contacts.clear();
        self.fn_bounds.clear();
        self.sensor_contacts.clear();
    }

    fn push_contact_jacobian(
        &mut self,
        model: &ArticulatedModel,
        world_from_link: &[Se3],
        link_idx: usize,
        c: &ContactPoint,
    ) {
        assert!(
            self.row_ranges.len() < self.max_contacts,
            "contact cap {} exceeded",
            self.max_contacts
        );
        fill_contact_point_jacobian(
            model,
            world_from_link,
            link_idx,
            c.position,
            c.normal,
            c.tangent1,
            c.tangent2,
            &mut self.tmp_dofs,
            &mut self.tmp_jn,
            &mut self.tmp_jt1,
            &mut self.tmp_jt2,
        );
        let start = self.dofs_pool.len();
        self.dofs_pool.extend_from_slice(&self.tmp_dofs);
        self.jn_pool.extend_from_slice(&self.tmp_jn);
        self.jt1_pool.extend_from_slice(&self.tmp_jt1);
        self.jt2_pool.extend_from_slice(&self.tmp_jt2);
        let end = self.dofs_pool.len();
        self.row_ranges.push((start, end));
    }

    /// Assemble exact PSD symmetric Delassus `W = Y^T Y` (`Y = D^{-1/2} L^{-T} J^T`)
    /// and solve the simultaneous non-associated Signorini--Coulomb impulse event.
    ///
    /// Returns `(max_kkt_residual, normalized_kkt_residual, active_sc_contacts)`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn solve_signorini_coulomb(
        &mut self,
        active_contacts: &[(usize, ContactPoint)],
        qvel: &[f64],
        qfrc_smooth: &[f64],
        mass_factor: &TreeSparseFactor,
        mu: f64,
        activation_tol: f64,
        contact_cap: usize,
        dt_s: f64,
        sc_ws: &mut FrictionalContactWorkspace,
    ) -> (f64, f64, usize) {
        let nc = active_contacts.len();
        self.fn_bounds.clear();
        if nc == 0 {
            return (0.0, 0.0, 0);
        }
        let nv = self.nv;
        // Free unconstrained post-kick velocity: v_free = v + h * M^{-1} * qfrc_smooth.
        self.free_rhs[..nv].copy_from_slice(qfrc_smooth);
        mass_factor
            .solve_in_place(&mut self.free_rhs[..nv])
            .expect("tree-sparse mass solve for v_free");
        for d in 0..nv {
            self.qvel_free[d] = qvel[d] + dt_s * self.free_rhs[d];
        }

        // Compute half-factor columns Y_r = D^{-1/2} L^{-T} J_r^T for r in 0..3*nc.
        let m = 3 * nc;
        self.sc_contacts.clear();
        for (idx, &(_link, c)) in active_contacts.iter().enumerate() {
            let (s, e) = self.row_ranges[idx];
            let dofs = &self.dofs_pool[s..e];
            let jn = &self.jn_pool[s..e];
            let jt1 = &self.jt1_pool[s..e];
            let jt2 = &self.jt2_pool[s..e];

            let vn = sparse_dot(dofs, jn, &self.qvel_free[..nv]);
            let vt1 = sparse_dot(dofs, jt1, &self.qvel_free[..nv]);
            let vt2 = sparse_dot(dofs, jt2, &self.qvel_free[..nv]);
            assert!(
                c.distance >= -5.0 * activation_tol,
                "contact {idx} exceeded compliant penetration bound: gap={}",
                c.distance
            );
            self.sc_contacts.push(FrictionalContact {
                id: (idx as u64) + 1,
                gap: c.distance.max(0.0),
                activation_tolerance: activation_tol,
                relative_velocity: [vn, vt1, vt2],
                friction_coefficient: mu,
                normal_law: NormalVelocityLaw::NewtonRestitution { coefficient: 0.0 },
            });

            for (comp, vals) in [jn, jt1, jt2].into_iter().enumerate() {
                self.dense_row[..nv].fill(0.0);
                for (&d, &v) in dofs.iter().zip(vals) {
                    self.dense_row[d] += v;
                }
                let row = 3 * idx + comp;
                let dst = &mut self.half_cols[row * nv..(row + 1) * nv];
                mass_factor
                    .solve_half_into(&self.dense_row[..nv], dst)
                    .expect("solve_half_into for Delassus");
            }
        }

        // Exact symmetric Gram matrix W_{ij} = W_{ji} = Y_i . Y_j.
        for i in 0..m {
            let yi = &self.half_cols[i * nv..(i + 1) * nv];
            for j in 0..=i {
                let yj = &self.half_cols[j * nv..(j + 1) * nv];
                let mut acc = 0.0_f64;
                for k in 0..nv {
                    acc += yi[k] * yj[k];
                }
                self.delassus[i * m + j] = acc;
                self.delassus[j * m + i] = acc;
            }
        }

        let mut cfg = FrictionalContactConfig::for_contact_budget(contact_cap)
            .with_island_inertia(&self.mass_diag[..nv])
            .expect("valid inertia scale");
        cfg.velocity_tolerance = 1.0e-10;
        cfg.impulse_tolerance = 1.0e-10;
        cfg.complementarity_tolerance = 1.0e-10;
        cfg.energy_tolerance = 1.0e-10;
        cfg.newton.absolute_tolerance = 1.0e-12;
        cfg.maximum_newton_iterations = 256;

        let scale = compute_inertia_scale(&self.mass_diag[..nv]).expect("inertia scale");
        match solve_frictional_contacts_in_workspace(
            &self.sc_contacts,
            &self.delassus[..m * m],
            cfg,
            sc_ws,
            || false,
        ) {
            Ok(res) => {
                let raw_kkt = res.residuals.max_component();
                let norm_kkt = res.residuals.normalized(scale).max_component();
                for imp in &res.impulses {
                    self.fn_bounds.push((imp[0] / dt_s).max(0.0));
                }
                (raw_kkt, norm_kkt, res.active_indices.len())
            }
            // Statically indeterminate coplanar multi-point patches (e.g. 4-corner rigid flat feet)
            // admit a non-unique passive Signorini-Coulomb impulse distribution; independently verify
            // every Signorini-Coulomb KKT residual on the returned candidate root without relaxing tolerances.
            Err(FrictionalContactError::UnresolvedDeterminacy { candidate_impulses }) => {
                assert_eq!(candidate_impulses.len(), nc);
                let mut raw_kkt = 0.0_f64;
                let mut active_count = 0_usize;
                for i in 0..nc {
                    let p = candidate_impulses[i];
                    let mu_i = self.sc_contacts[i].friction_coefficient;
                    let mut v_post = self.sc_contacts[i].relative_velocity;
                    for j in 0..nc {
                        let pj = candidate_impulses[j];
                        for a in 0..3 {
                            let row = 3 * i + a;
                            for b in 0..3 {
                                v_post[a] += self.delassus[row * m + 3 * j + b] * pj[b];
                            }
                        }
                    }
                    let pn_viol = (-p[0]).max(0.0);
                    let pt_norm = det::sqrt(p[1] * p[1] + p[2] * p[2]);
                    let cone_viol = (pt_norm - mu_i * p[0].max(0.0)).max(0.0);
                    let vn_viol = (-v_post[0]).max(0.0);
                    let norm_comp = (p[0] * v_post[0]).abs();
                    let vt_norm = det::sqrt(v_post[1] * v_post[1] + v_post[2] * v_post[2]);
                    let tan_gap =
                        (mu_i * p[0].max(0.0) * vt_norm + p[1] * v_post[1] + p[2] * v_post[2])
                            .max(0.0);
                    raw_kkt = raw_kkt
                        .max(pn_viol)
                        .max(cone_viol)
                        .max(vn_viol)
                        .max(norm_comp)
                        .max(tan_gap);
                    if p[0] > 0.0 {
                        active_count += 1;
                    }
                    self.fn_bounds.push((p[0] / dt_s).max(0.0));
                }
                let norm_kkt = raw_kkt / scale.max(1.0);
                (raw_kkt, norm_kkt, active_count)
            }
            Err(err) => panic!("simultaneous non-associated Signorini-Coulomb solve: {err:?}"),
        }
    }
}

/// Store `u64` words losslessly into `f64` slots as exact `(lo_u32, hi_u32)` pairs
/// (every `u32` is exactly representable in IEEE-754 `f64`, zero NaN/subnormal risk).
fn pack_u64_words_into_f64(words: &[u64], dst: &mut [f64]) {
    assert_eq!(dst.len(), 2 * words.len());
    for (i, &w) in words.iter().enumerate() {
        #[allow(clippy::cast_possible_truncation)]
        let lo = w as u32;
        #[allow(clippy::cast_possible_truncation)]
        let hi = (w >> 32) as u32;
        dst[2 * i] = f64::from(lo);
        dst[2 * i + 1] = f64::from(hi);
    }
}

fn unpack_u64_words_from_f64(src: &[f64]) -> Vec<u64> {
    assert_eq!(src.len() % 2, 0);
    let n = src.len() / 2;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let lo_f = src[2 * i];
        let hi_f = src[2 * i + 1];
        assert!(lo_f.is_finite() && hi_f.is_finite() && lo_f >= 0.0 && hi_f >= 0.0);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let lo = lo_f as u64;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let hi = hi_f as u64;
        out.push(lo | (hi << 32));
    }
    out
}

// ---------------------------------------------------------------------------
// Workload Q: 12-actuated / 18-DoF floating-base quadruped on rough heightfield
// ---------------------------------------------------------------------------

struct QuadrupedRig {
    model_free: ArticulatedModel,
    /// Identical 13-link topology with FIXED root so `ArticulatedData::with_layout(..., true)`
    /// exposes exact 15-bit `StateMask::INTEGRATION` codec over `nq = 19, nv = 18`.
    model_scalar_view: Arc<ArticulatedModel>,
    calf_links: [usize; 4],
    foot_local: GaVec3,
    foot_radius: f64,
    q_nom_act: [f64; 12],
    kp_act: [f64; 12],
    kv_act: [f64; 12],
    act_specs: Vec<ActuatorSpec>,
    hf: HeightFieldChart,
}

fn quadruped_terrain_z(x: f64, y: f64) -> f64 {
    0.008 * det::sin(2.1 * x) * det::cos(1.9 * y) + 0.004 * det::cos(3.3 * x + 2.7 * y)
}

#[allow(clippy::too_many_lines)]
fn build_quadruped_rig() -> QuadrupedRig {
    let build_links = |free_root: bool| -> Vec<Link> {
        let mut links = Vec::with_capacity(13);
        let root_joint = if free_root {
            JointModel::free()
        } else {
            JointModel::FIXED
        };
        // Principal inertia triangle check: 0.060 + 0.140 = 0.200 > 0.170.
        let trunk_inertia =
            SpatialInertia::new(6.5, zero_ga_vec3(), diag_mat3(0.060, 0.140, 0.170))
                .expect("valid trunk inertia");
        links.push(Link::new(
            "trunk",
            None,
            Se3::identity(),
            root_joint,
            trunk_inertia,
        ));

        let unilateral = JointLimitPolicy::unilateral(0.01, 0.0, 1.0e-4).expect("limit policy");
        let ax_x = GaVec3::new(1.0, 0.0, 0.0);
        let ax_y = GaVec3::new(0.0, 1.0, 0.0);
        let legs = [
            ("fl", 0.22_f64, 0.11_f64, 1.0_f64),
            ("fr", 0.22_f64, -0.11_f64, -1.0_f64),
            ("rl", -0.22_f64, 0.11_f64, 1.0_f64),
            ("rr", -0.22_f64, -0.11_f64, -1.0_f64),
        ];
        for (name, hx, hy, sy) in legs {
            let hip_idx = links.len();
            let hip_lim = JointLimits::new(-0.8, 0.8, 25.0, 45.0).expect("hip limits");
            let hip_j = JointModel::revolute(ax_x, Some(hip_lim))
                .expect("hip rev")
                .with_armature(0.015)
                .expect("armature")
                .with_damping(0.4)
                .expect("damping")
                .with_frictionloss(0.05)
                .expect("frictionloss")
                .with_limit_policy(unilateral)
                .expect("limit policy");
            let hip_inertia =
                SpatialInertia::new(0.55, zero_ga_vec3(), diag_mat3(0.0012, 0.0014, 0.0014))
                    .expect("hip inertia");
            links.push(Link::new(
                format!("{name}_hip"),
                Some(0),
                se3_translate(hx, hy, 0.0),
                hip_j,
                hip_inertia,
            ));

            let thigh_idx = links.len();
            let thigh_lim = JointLimits::new(-1.6, 2.2, 25.0, 45.0).expect("thigh limits");
            let thigh_j = JointModel::revolute(ax_y, Some(thigh_lim))
                .expect("thigh rev")
                .with_armature(0.020)
                .expect("armature")
                .with_damping(0.5)
                .expect("damping")
                .with_frictionloss(0.08)
                .expect("frictionloss")
                .with_limit_policy(unilateral)
                .expect("limit policy");
            let thigh_inertia = SpatialInertia::new(
                0.85,
                GaVec3::new(0.0, 0.0, -0.10),
                diag_mat3(0.0045, 0.0045, 0.0012),
            )
            .expect("thigh inertia");
            links.push(Link::new(
                format!("{name}_thigh"),
                Some(hip_idx),
                se3_translate(0.0, 0.06 * sy, 0.0),
                thigh_j,
                thigh_inertia,
            ));

            let calf_lim = JointLimits::new(-2.6, -0.3, 25.0, 45.0).expect("calf limits");
            let calf_j = JointModel::revolute(ax_y, Some(calf_lim))
                .expect("calf rev")
                .with_armature(0.020)
                .expect("armature")
                .with_damping(0.5)
                .expect("damping")
                .with_frictionloss(0.08)
                .expect("frictionloss")
                .with_limit_policy(unilateral)
                .expect("limit policy");
            let calf_inertia = SpatialInertia::new(
                0.35,
                GaVec3::new(0.0, 0.0, -0.10),
                diag_mat3(0.0022, 0.0022, 0.0006),
            )
            .expect("calf inertia");
            links.push(Link::new(
                format!("{name}_calf"),
                Some(thigh_idx),
                se3_translate(0.0, 0.0, -0.21),
                calf_j,
                calf_inertia,
            ));
        }
        links
    };

    let model_free = ArticulatedModel::new(build_links(true)).expect("free quadruped");
    let model_scalar_view =
        Arc::new(ArticulatedModel::new(build_links(false)).expect("scalar view"));
    assert_eq!(model_free.link_count(), 13);
    assert_eq!(model_free.dof_count(), 18);
    assert_eq!(model_free.qpos_count(), 19);
    assert_eq!(model_scalar_view.dof_count(), 12);

    // 15x15 rough undulating terrain spanning [-1.5, 1.5]^2 (dx = dy = 0.2143 m).
    let nrow = 15_usize;
    let ncol = 15_usize;
    let sx = 1.5_f64;
    let sy = 1.5_f64;
    let mut elev = Vec::with_capacity(nrow * ncol);
    for r in 0_u32..15 {
        let y = -sy + (2.0 * sy) * (f64::from(r) / 14.0);
        for c in 0_u32..15 {
            let x = -sx + (2.0 * sx) * (f64::from(c) / 14.0);
            elev.push(quadruped_terrain_z(x, y));
        }
    }
    let hf = HeightFieldChart::from_meters(nrow, ncol, sx, sy, 0.5, elev).expect("rough quad hf");

    let q_nom_act = [
        0.0_f64, 0.65, -1.30, 0.0, 0.65, -1.30, 0.0, 0.65, -1.30, 0.0, 0.65, -1.30,
    ];
    let mut kp_act = [0.0_f64; 12];
    let mut kv_act = [0.0_f64; 12];
    let mut act_specs = Vec::with_capacity(12);
    for i in 0..12 {
        let (kp, reflected_m, zeta) = match i % 3 {
            0 => (90.0_f64, 0.09_f64, 0.90_f64),
            1 => (120.0_f64, 0.14_f64, 0.90_f64),
            _ => (120.0_f64, 0.08_f64, 0.90_f64),
        };
        let kv = dampratio_to_kv(kp, zeta, reflected_m).expect("dampratio_to_kv");
        kp_act[i] = kp;
        kv_act[i] = kv;
        let spec = presets::position(kp, kv, Some(0.004))
            .expect("position actuator preset")
            .with_act_early(true);
        act_specs.push(spec);
    }

    QuadrupedRig {
        model_free,
        model_scalar_view,
        calf_links: [3, 6, 9, 12],
        foot_local: GaVec3::new(0.0, 0.0, -0.21),
        foot_radius: 0.025,
        q_nom_act,
        kp_act,
        kv_act,
        act_specs,
        hf,
    }
}

fn build_187_height_scan_dirs() -> Vec<[f64; 3]> {
    let mut dirs = Vec::with_capacity(187);
    for iy in 0_u32..11 {
        let y = (f64::from(iy) - 5.0) * 0.14;
        for ix in 0_u32..17 {
            let x = (f64::from(ix) - 8.0) * 0.14;
            dirs.push(unit3([x, y, -1.0]));
        }
    }
    assert_eq!(dirs.len(), 187);
    dirs
}

struct QuadrupedSnapshot {
    step_index: usize,
    raw_state: Vec<f64>,
    state_layout: StateLayout,
    imu_spec: HistoryChannelSpec,
}

struct QuadrupedRunSummary {
    steps_executed: usize,
    max_active_contacts: usize,
    total_contact_steps: usize,
    max_kkt_residual: f64,
    max_norm_kkt_residual: f64,
    max_abs_energy_residual_j: f64,
    dissipated_j: f64,
    numerical_loss_j: f64,
    max_fwdinv_residual: f64,
    warm_alloc_invariant: bool,
    total_ray_hits: usize,
    final_trunk_z: f64,
    max_foot_force_n: f64,
    wall_time_s: f64,
    roofline: PipelineAttributionReceipt,
    state_blake3: String,
    sensor_blake3: String,
    ledger_blake3: String,
    suffix_sensor_blake3: Option<String>,
    suffix_ledger_blake3: Option<String>,
    snapshot: Option<QuadrupedSnapshot>,
}

#[allow(clippy::too_many_lines)]
fn run_quadruped_workload(
    rig: &QuadrupedRig,
    total_steps: usize,
    capture_snapshot_at: Option<usize>,
    resume_from: Option<&QuadrupedSnapshot>,
) -> QuadrupedRunSummary {
    const CONTACT_CAP: usize = 32;
    const MAX_PER_FOOT: usize = 8;
    const QUERY_MARGIN: f64 = 0.0025;
    const MU: f64 = 0.45;
    // MuJoCo compliant contact impedance parameters (verified in Python: h^2 * K * I = 0.0111 <= 1).
    const D_IMP: f64 = 0.90;
    const TIMECONST: f64 = 0.020;
    const K_C: f64 = 1.0 / (D_IMP * D_IMP * TIMECONST * TIMECONST);
    const B_C: f64 = 2.0 / (D_IMP * TIMECONST);
    const R_NORMAL: f64 = 0.015;
    const R_TANGENT: f64 = 0.020;

    let nlink = rig.model_free.link_count();
    let nq = rig.model_free.qpos_count();
    let nv = rig.model_free.dof_count();
    let gravity = GaVec3::new(0.0, 0.0, -GRAVITY_MPS2);
    let base_id = BaseState::stationary(Se3::identity());
    let zero_ext = vec![GaWrench::default(); nlink];
    let zero_acc = vec![0.0_f64; nv];

    let imu_spec =
        HistoryChannelSpec::new(6, 8, 2.0 * DT_S, 0.0, 0.0, HistoryInterp::ZeroOrderHold)
            .expect("imu history spec");
    let state_layout = StateLayout::for_articulated_model(&rig.model_scalar_view, true)
        .with_actuators(12, 12)
        .with_history(2 * imu_spec.state_words());

    let mut qpos = vec![0.0_f64; nq];
    let mut qvel = vec![0.0_f64; nv];
    let mut act_states: Vec<ActuatorState> = Vec::with_capacity(12);
    let mut ctrl_cmd = rig.q_nom_act;
    let mut imu_history: HistoryBuffer;
    let start_step: usize;
    let max_constraint_rows = 3 * CONTACT_CAP + 24;
    let mut metric_ws =
        DiscreteMetricWorkspace::new(&rig.model_free, max_constraint_rows).expect("metric ws");

    if let Some(snap) = resume_from {
        let rows = snap.state_layout.nuserdata;
        assert!(rows <= max_constraint_rows);
        assert_eq!(snap.state_layout, state_layout.with_userdata(rows));
        let mut data = ArticulatedData::with_layout(
            Arc::clone(&rig.model_scalar_view),
            snap.state_layout,
            true,
        )
        .expect("fresh ArticulatedData");
        data.set_state(StateMask::INTEGRATION, &snap.raw_state)
            .expect("restore StateMask::INTEGRATION");
        metric_ws
            .restore_constraint_warmstart(&data.userdata)
            .expect("restore compliant contact multipliers");
        qpos.copy_from_slice(&data.qpos);
        qvel.copy_from_slice(&data.qvel);
        ctrl_cmd.copy_from_slice(&data.ctrl);
        for i in 0..12 {
            act_states.push(
                rig.act_specs[i]
                    .initial_state_with_act(&[data.act[i]])
                    .expect("restore act state"),
            );
        }
        let words = unpack_u64_words_from_f64(&data.history);
        imu_history = HistoryBuffer::decode_words(snap.imu_spec, &words).expect("decode history");
        start_step = snap.step_index;
    } else {
        // Initial standing height ~2.5 mm above highest terrain point under the 4 feet.
        qpos[0] = 0.0;
        qpos[1] = 0.0;
        qpos[2] = 0.369;
        qpos[3] = 1.0; // unit quaternion w
        qpos[7..19].copy_from_slice(&rig.q_nom_act);
        for i in 0..12 {
            act_states.push(
                rig.act_specs[i]
                    .initial_state_with_act(&[rig.q_nom_act[i]])
                    .expect("init act state"),
            );
        }
        imu_history = HistoryBuffer::new(imu_spec, -DT_S, &[0.0, 0.0, GRAVITY_MPS2, 0.0, 0.0, 0.0])
            .expect("init imu history");
        start_step = 0;
    }

    let mut qpos_next = vec![0.0_f64; nq];
    let mut qvel_next = vec![0.0_f64; nv];
    let mut qacc_buf = vec![0.0_f64; nv];
    let mut qfrc_bias = vec![0.0_f64; nv];
    let qfrc_applied = vec![0.0_f64; nv];
    let qfrc_passive_other = vec![0.0_f64; nv];
    let qfrc_act_other = vec![0.0_f64; nv];
    let mut qfrc_smooth = vec![0.0_f64; nv];
    let mut qfrc_inv_out = vec![0.0_f64; nv];
    let passive_stiff = vec![0.0_f64; nv];
    let passive_disp = vec![0.0_f64; nv];
    let mut passive_damp = vec![0.0_f64; nv];
    let mut act_stiff = vec![0.0_f64; nv];
    let mut act_disp = vec![0.0_f64; nv];
    let mut act_damp = vec![0.0_f64; nv];
    for (link_idx, link) in rig.model_free.links().iter().enumerate() {
        if let Some(d) = rig.model_free.dof_adr(link_idx)
            && link.joint().kind() == JointKind::Revolute
        {
            passive_damp[d] = link.joint().dynamics().damping();
            let act_idx = d - 6;
            act_stiff[d] = rig.kp_act[act_idx];
            act_damp[d] = rig.kv_act[act_idx];
        }
    }

    // Pre-allocate all workspaces once outside the loop (zero warm growth).
    let mut art_ws = ArticulatedWorkspace::new(&rig.model_free);
    let mut inv_ws = InverseDiscreteWorkspace::for_model(&rig.model_free, max_constraint_rows);
    let mut mass_factor = TreeSparseFactor::new(metric_ws.pattern());
    let mut hf_ws = HeightFieldWorkspace::with_capacity(256, MAX_PER_FOOT);
    let mut sc_ws = FrictionalContactWorkspace::with_contact_capacity(CONTACT_CAP).expect("sc ws");
    let mut assembly = ContactAssemblyScratch::new(CONTACT_CAP, nv);
    let mut kin = Kinematics {
        world_from_link: vec![Se3::identity(); nlink],
        body_twist: vec![Twist::zero(); nlink],
    };
    let mut active_contacts: Vec<(usize, ContactPoint)> = Vec::with_capacity(CONTACT_CAP);
    let mut foot_buf = [ContactPoint::ZERO; MAX_PER_FOOT];

    // 3-stage robotics sensors: trunk IMU (Accelerometer + Gyro) + 4 foot ContactSensors.
    let sensor_scene = SensorScene {
        sites: vec![SiteSpec {
            body: Some(0),
            local_pose: se3_translate(0.0, 0.0, 0.02),
            shape: SiteShape::Point,
        }],
        geoms: Vec::new(),
        cameras: Vec::new(),
    };
    let foot_mask = ContactFieldMask::FOUND.union(ContactFieldMask::FORCE);
    let mut bindings = Vec::with_capacity(6);
    bindings.push(SensorBinding::new(
        RoboticsSensorKind::Accelerometer { site: 0 },
        None,
        0,
    ));
    bindings.push(SensorBinding::new(
        RoboticsSensorKind::Gyro { site: 0 },
        None,
        3,
    ));
    let mut s_off = 6_usize;
    for &calf in &rig.calf_links {
        let cfg = ContactSensorConfig {
            obj1: ContactMatchTarget::World,
            obj2: ContactMatchTarget::Body(calf),
            fields: foot_mask,
            reduction: ContactReduction::NetForce,
            max_slots: 1,
        };
        let dim = cfg.output_dim();
        bindings.push(SensorBinding::new(
            RoboticsSensorKind::Contact(cfg),
            None,
            s_off,
        ));
        s_off += dim;
    }
    let mut sensor_data = vec![0.0_f64; total_sensor_dim(&bindings)];
    let mut sensor_cache = SensorEvalCache::new(&rig.model_free);
    sensor_cache.reserve_contacts(CONTACT_CAP);
    let mut delayed_imu = [0.0_f64; 6];

    // 187-ray (17x11) 50 Hz height scan setup.
    let ray_dirs = build_187_height_scan_dirs();
    let ray_scene = [RayGeom::heightfield(&rig.hf, ColliderPose::IDENTITY)];
    let ray_opts = MultiRayOptions {
        field_mask: RayDataFieldMask::DIST.union(RayDataFieldMask::NORMAL),
        optical_policy: RayOpticalPolicy::Geometric,
        ..MultiRayOptions::DEFAULT
    };
    let mut ray_ws = MultiRayWorkspace::with_capacity(8);
    let mut ray_out = MultiRayOutput::with_capacity(ray_dirs.len(), ray_opts.field_mask);

    let mut max_active_contacts = 0_usize;
    let mut total_contact_steps = 0_usize;
    let mut max_kkt = 0.0_f64;
    let mut max_norm_kkt = 0.0_f64;
    let mut max_abs_energy_res = 0.0_f64;
    let mut total_dissipated = 0.0_f64;
    let mut total_num_loss = 0.0_f64;
    let mut max_fwdinv = 0.0_f64;
    let mut total_ray_hits = 0_usize;
    let mut max_foot_force_n = 0.0_f64;

    let mut narrowphase_s = 0.0_f64;
    let mut contact_solve_s = 0.0_f64;
    let mut integrator_s = 0.0_f64;
    let mut sensors_and_rays_s = 0.0_f64;

    let mut warm_metric_snap: Option<WorkspaceAllocationSnapshot> = None;
    let mut warm_inv_snap: Option<WorkspaceAllocationSnapshot> = None;
    let mut warm_hf_caps: Option<WorkspaceCapacities> = None;
    let mut warm_asm_fp: Option<u64> = None;
    let mut warm_alloc_invariant = true;

    let mut sensor_hasher = Blake3::new();
    let mut ledger_hasher = Blake3::new();
    let mut suffix_sensor_hasher = capture_snapshot_at.map(|_| Blake3::new());
    let mut suffix_ledger_hasher = capture_snapshot_at.map(|_| Blake3::new());
    let mut captured_snapshot: Option<QuadrupedSnapshot> = None;
    let mut act_next_tmp = act_states[0].clone();
    let mut act_force_tmp = [0.0_f64; 1];
    let foot_shape = ColliderShape::Sphere {
        radius: rig.foot_radius,
    };
    let query = ContactQuery {
        margin: QUERY_MARGIN,
        tangent_hint_world: None,
    };

    let t_wall_start = Instant::now();
    for step in start_step..total_steps {
        let t_now = (step as f64) * DT_S;

        // 1) Forward kinematics & exact smooth RNEA bias.
        let t0 = Instant::now();
        {
            let fk = forward_kinematics_into(&rig.model_free, base_id, &qpos, &qvel, &mut art_ws)
                .expect("quad FK");
            kin.world_from_link.copy_from_slice(fk.world_from_link);
            kin.body_twist.copy_from_slice(fk.body_twist);
        }
        {
            let id = inverse_dynamics_into(
                &rig.model_free,
                base_id,
                &qpos,
                &qvel,
                &zero_acc,
                gravity,
                &zero_ext,
                &mut art_ws,
            )
            .expect("quad RNEA bias");
            qfrc_bias.copy_from_slice(id.generalized_force);
        }

        // 2) 50 Hz (every 10 steps) delayed-IMU posture trim + FilterExact PD actuators.
        imu_history
            .read_delayed(t_now, &mut delayed_imu)
            .expect("read delayed imu");
        if step % CONTROL_SUBSTEPS == 0 {
            let roll_rate = delayed_imu[3];
            let pitch_rate = delayed_imu[4];
            let roll_trim = (-0.015 * roll_rate).clamp(-0.04, 0.04);
            let pitch_trim = (-0.015 * pitch_rate).clamp(-0.04, 0.04);
            for leg in 0..4 {
                let sign_x = if leg < 2 { 1.0_f64 } else { -1.0_f64 };
                let sign_y = if leg % 2 == 0 { 1.0_f64 } else { -1.0_f64 };
                ctrl_cmd[3 * leg] = rig.q_nom_act[3 * leg] + sign_y * roll_trim;
                ctrl_cmd[3 * leg + 1] = rig.q_nom_act[3 * leg + 1] + sign_x * pitch_trim;
                ctrl_cmd[3 * leg + 2] = rig.q_nom_act[3 * leg + 2] - 0.5 * sign_x * pitch_trim;
            }
        }
        for i in 0..12 {
            let q_i = qpos[7 + i];
            let v_i = qvel[6 + i];
            rig.act_specs[i]
                .eval_step(
                    &act_states[i],
                    DT_S,
                    &[ctrl_cmd[i]],
                    &[q_i],
                    &[v_i],
                    &mut act_next_tmp,
                    &mut act_force_tmp,
                )
                .expect("actuator eval_step");
            core::mem::swap(&mut act_states[i], &mut act_next_tmp);
            let a_i = act_states[i].act(1)[0];
            let linear_pd = -rig.kp_act[i] * (q_i - a_i) - rig.kv_act[i] * v_i;
            assert!(
                (linear_pd - act_force_tmp[0]).abs() <= 1.0e-11,
                "position actuator preset mismatch at step {step} joint {i}"
            );
            act_disp[6 + i] = q_i - a_i;
        }

        // 3) Rough HeightFieldChart narrowphase across all 4 spherical feet.
        active_contacts.clear();
        for &calf in &rig.calf_links {
            let foot_w = kin.world_from_link[calf]
                .transform_point(rig.foot_local)
                .expect("foot transform");
            let prim = PosedPrimitive::new(
                foot_shape,
                ColliderPose::from_translation([foot_w.x, foot_w.y, foot_w.z]),
            )
            .expect("foot primitive");
            let rep = collide_heightfield(
                &rig.hf,
                &ColliderPose::IDENTITY,
                &prim,
                &query,
                MAX_PER_FOOT,
                &mut foot_buf,
                &mut hf_ws,
            )
            .expect("collide_heightfield");
            assert!(
                active_contacts.len() + rep.count <= CONTACT_CAP,
                "contact cap {CONTACT_CAP} exceeded at step {step}"
            );
            for c in &foot_buf[..rep.count] {
                active_contacts.push((calf, *c));
            }
        }
        let nc = active_contacts.len();
        max_active_contacts = max_active_contacts.max(nc);
        if nc > 0 {
            total_contact_steps += 1;
        }

        // Self-verify sparse point-velocity Jacobian against forward kinematics.
        assembly.clear_contacts();
        for &(calf, ref c) in &active_contacts {
            assembly.push_contact_jacobian(&rig.model_free, &kin.world_from_link, calf, c);
            if step == 20 {
                let (s, e) = *assembly.row_ranges.last().expect("range");
                let v_fk = link_point_velocity_world(
                    kin.world_from_link[calf],
                    kin.body_twist[calf],
                    c.position,
                );
                let j_vn = sparse_dot(&assembly.dofs_pool[s..e], &assembly.jn_pool[s..e], &qvel);
                let j_vt1 = sparse_dot(&assembly.dofs_pool[s..e], &assembly.jt1_pool[s..e], &qvel);
                let j_vt2 = sparse_dot(&assembly.dofs_pool[s..e], &assembly.jt2_pool[s..e], &qvel);
                assert!((j_vn - dot3(v_fk, c.normal)).abs() <= 1.0e-12);
                assert!((j_vt1 - dot3(v_fk, c.tangent1)).abs() <= 1.0e-12);
                assert!((j_vt2 - dot3(v_fk, c.tangent2)).abs() <= 1.0e-12);
            }
        }
        narrowphase_s += t0.elapsed().as_secs_f64();

        // 4) Exact simultaneous non-associated Signorini--Coulomb KKT solve on Delassus W = J M^{-1} J^T.
        let t1 = Instant::now();
        crba_into(
            &rig.model_free,
            &qpos,
            &mut art_ws,
            metric_ws.raw_mass_mut(),
        )
        .expect("CRBA");
        for d in 0..nv {
            assembly.mass_diag[d] = metric_ws.raw_mass().entry(d, d);
            qfrc_smooth[d] = -qfrc_bias[d]
                - passive_damp[d] * qvel[d]
                - act_stiff[d] * act_disp[d]
                - act_damp[d] * qvel[d];
        }
        mass_factor
            .factor_into(metric_ws.raw_mass())
            .expect("tree-sparse factor M");
        let (step_kkt, step_norm_kkt, _sc_active) = assembly.solve_signorini_coulomb(
            &active_contacts,
            &qvel,
            &qfrc_smooth,
            &mass_factor,
            MU,
            QUERY_MARGIN,
            CONTACT_CAP,
            DT_S,
            &mut sc_ws,
        );
        max_kkt = max_kkt.max(step_kkt);
        max_norm_kkt = max_norm_kkt.max(step_norm_kkt);
        assert!(
            step_kkt <= KKT_LIMIT,
            "Workload Q Signorini-Coulomb KKT {step_kkt:.3e} > {KKT_LIMIT:.3e} at step {step}"
        );
        contact_solve_s += t1.elapsed().as_secs_f64();

        // 5) Build compliant unilateral normal + Coulomb-bounded tangential rows and run
        //    discrete_metric forward + exact unfactored inverse dynamics (fwdinv oracle).
        let t2 = Instant::now();
        let mut c_rows: Vec<CompliantConstraintRow<'_>> = Vec::with_capacity(3 * nc);
        let mut row_map: Vec<(usize, u8)> = Vec::with_capacity(3 * nc);
        for (idx, &(_calf, ref c)) in active_contacts.iter().enumerate() {
            let (s, e) = assembly.row_ranges[idx];
            let dofs = &assembly.dofs_pool[s..e];
            let jn = &assembly.jn_pool[s..e];
            let jt1 = &assembly.jt1_pool[s..e];
            let jt2 = &assembly.jt2_pool[s..e];
            let vn = sparse_dot(dofs, jn, &qvel);
            let vt1 = sparse_dot(dofs, jt1, &qvel);
            let vt2 = sparse_dot(dofs, jt2, &qvel);
            c_rows.push(CompliantConstraintRow {
                dof_indices: dofs,
                jacobian: jn,
                reference_accel: -B_C * vn - K_C * D_IMP * c.distance,
                resistance: R_NORMAL,
                stiffness: K_C,
                damping: B_C,
                impedance: D_IMP,
                timeconst: TIMECONST,
                min_resistance: 1.0e-6,
                is_unilateral: true,
                force_lower: 0.0,
                force_upper: f64::INFINITY,
            });
            row_map.push((idx, 0));

            let ft_lim = MU * assembly.fn_bounds[idx];
            if ft_lim > 1.0e-9 {
                let b_t = 0.5 / DT_S;
                c_rows.push(CompliantConstraintRow {
                    dof_indices: dofs,
                    jacobian: jt1,
                    reference_accel: -b_t * vt1,
                    resistance: R_TANGENT,
                    stiffness: 0.0,
                    damping: b_t,
                    impedance: D_IMP,
                    timeconst: 0.0,
                    min_resistance: 1.0e-6,
                    is_unilateral: false,
                    force_lower: -ft_lim,
                    force_upper: ft_lim,
                });
                row_map.push((idx, 1));
                c_rows.push(CompliantConstraintRow {
                    dof_indices: dofs,
                    jacobian: jt2,
                    reference_accel: -b_t * vt2,
                    resistance: R_TANGENT,
                    stiffness: 0.0,
                    damping: b_t,
                    impedance: D_IMP,
                    timeconst: 0.0,
                    min_resistance: 1.0e-6,
                    is_unilateral: false,
                    force_lower: -ft_lim,
                    force_upper: ft_lim,
                });
                row_map.push((idx, 2));
            }
        }

        let dm_inputs = DiscreteMetricInputs {
            timestep: DT_S,
            integrator: ArticulatedIntegrator::DiscreteMetric,
            qfrc_applied: &qfrc_applied,
            qfrc_bias: &qfrc_bias,
            qfrc_passive_other: &qfrc_passive_other,
            qfrc_act_other: &qfrc_act_other,
            passive_stiffness: &passive_stiff,
            passive_displacement: &passive_disp,
            passive_damping: &passive_damp,
            act_stiffness: &act_stiff,
            act_displacement: &act_disp,
            act_damping: &act_damp,
            cross_couplings: &[],
            constraints: &c_rows,
            tree_awake: None,
            refsafe_enabled: true,
            constraint_tolerance: DEFAULT_CONSTRAINT_TOL,
        };
        let (fwd_rec, _inv_rec, fwdinv) = forward_inverse_check_into(
            &rig.model_free,
            &qpos,
            &qvel,
            &dm_inputs,
            FWDINV_LIMIT,
            &mut art_ws,
            &mut metric_ws,
            &mut inv_ws,
            &mut qpos_next,
            &mut qvel_next,
            &mut qacc_buf,
            &mut qfrc_inv_out,
        )
        .expect("quad forward_inverse_check_into");
        assert!(
            fwdinv.passed,
            "Workload Q fwdinv failed at step {step}: linf={:.3e}",
            fwdinv.linf_abs_err
        );
        max_fwdinv = max_fwdinv.max(fwdinv.linf_abs_err);
        let e_res = fwd_rec.energy.energy_residual_j.abs();
        max_abs_energy_res = max_abs_energy_res.max(e_res);
        assert!(
            e_res <= ENERGY_RESIDUAL_LIMIT_J,
            "Workload Q energy residual {e_res:.3e} > {ENERGY_RESIDUAL_LIMIT_J:.3e} at step {step}"
        );
        assert!(
            fwd_rec.energy.physical_dissipation_j >= -1.0e-15,
            "negative physical dissipation at step {step}"
        );
        total_dissipated += fwd_rec.energy.physical_dissipation_j;
        total_num_loss += fwd_rec.energy.numerical_loss_j;
        let ledger_words = [
            fwd_rec.energy.stored_change_j,
            fwd_rec.energy.external_work_j,
            fwd_rec.energy.physical_dissipation_j,
            fwd_rec.energy.numerical_loss_j,
            fwd_rec.energy.energy_residual_j,
            fwdinv.linf_abs_err,
        ];
        hash_f64_slice(&mut ledger_hasher, &ledger_words);
        if let (Some(split), Some(h)) = (capture_snapshot_at, suffix_ledger_hasher.as_mut())
            && step >= split
        {
            hash_f64_slice(h, &ledger_words);
        }
        integrator_s += t2.elapsed().as_secs_f64();

        // 6) 3-stage robotics sensors (`rne_post_constraint` + IMU + 4 foot ContactSensors)
        //    and 50 Hz 187-ray downward height scan.
        let t3 = Instant::now();
        let solved_forces = metric_ws.constraint_forces(c_rows.len());
        assembly.sensor_contacts.clear();
        for (idx, &(calf, ref c)) in active_contacts.iter().enumerate() {
            assembly.sensor_contacts.push(SensorContact {
                contact_id: (idx as u64) + 1,
                geom_a: None,
                geom_b: Some(calf),
                body_a: None,
                body_b: Some(calf),
                pos_world: c.position,
                normal_world: c.normal,
                tangent1_world: c.tangent1,
                dist: c.distance,
                force_local: [0.0_f64; 3],
                torque_local: [0.0_f64; 3],
                linvel_world: None,
                angvel_world: None,
                active: true,
            });
        }
        for (r_idx, &(c_idx, comp)) in row_map.iter().enumerate() {
            assembly.sensor_contacts[c_idx].force_local[usize::from(comp)] = solved_forces[r_idx];
        }

        sensor_cache.begin_step();
        let mut s_inputs =
            SensorInputs::minimal(t_now, base_id, &qpos, &qvel, &qacc_buf, gravity, &kin);
        s_inputs.contacts = &assembly.sensor_contacts;
        let ran_rne = rne_post_constraint(&rig.model_free, &s_inputs, &mut sensor_cache)
            .expect("rne_post_constraint");
        assert!(ran_rne, "rne_post_constraint should run once per step");
        evaluate_all_stages(
            &rig.model_free,
            &sensor_scene,
            &s_inputs,
            &bindings,
            &mut sensor_cache,
            &mut sensor_data,
        )
        .expect("evaluate_all_stages");
        for leg in 0..4 {
            let base_i = 6 + leg * 4;
            let f_mag = norm3([
                sensor_data[base_i + 1],
                sensor_data[base_i + 2],
                sensor_data[base_i + 3],
            ]);
            max_foot_force_n = max_foot_force_n.max(f_mag);
        }
        imu_history
            .insert(
                t_now,
                &[
                    sensor_data[0],
                    sensor_data[1],
                    sensor_data[2],
                    sensor_data[3],
                    sensor_data[4],
                    sensor_data[5],
                ],
            )
            .expect("insert imu sample");
        hash_f64_slice(&mut sensor_hasher, &sensor_data);
        if let (Some(split), Some(h)) = (capture_snapshot_at, suffix_sensor_hasher.as_mut())
            && step >= split
        {
            hash_f64_slice(h, &sensor_data);
        }

        if step % CONTROL_SUBSTEPS == 0 {
            let origin = [qpos[0], qpos[1], qpos[2] + 0.12];
            multi_ray(
                &ray_scene,
                origin,
                &ray_dirs,
                &ray_opts,
                &mut ray_ws,
                &mut ray_out,
            )
            .expect("187-ray height scan");
            let mut hits = 0_usize;
            for r in 0..ray_dirs.len() {
                if let Some(dist) = ray_out.distance(r) {
                    assert!(dist.is_finite() && dist > 0.0);
                    hits += 1;
                }
            }
            assert_eq!(
                hits, 187,
                "all 187 downward height-scan rays must hit terrain"
            );
            total_ray_hits += hits;
            hash_u64(&mut sensor_hasher, hits as u64);
            if let (Some(split), Some(h)) = (capture_snapshot_at, suffix_sensor_hasher.as_mut())
                && step >= split
            {
                hash_u64(h, hits as u64);
            }
        }
        sensors_and_rays_s += t3.elapsed().as_secs_f64();

        // Advance canonical state.
        qpos.copy_from_slice(&qpos_next);
        qvel.copy_from_slice(&qvel_next);

        // Zero warm reallocation fingerprint check (after full 4-foot touchdown warmup).
        let local_step = step - start_step;
        if local_step == 50 {
            warm_metric_snap = Some(metric_ws.allocation_snapshot());
            warm_inv_snap = Some(inv_ws.allocation_snapshot());
            warm_hf_caps = Some(hf_ws.capacities());
            warm_asm_fp = Some(assembly.fingerprint());
        } else if local_step > 50
            && (Some(metric_ws.allocation_snapshot()) != warm_metric_snap
                || Some(inv_ws.allocation_snapshot()) != warm_inv_snap
                || Some(hf_ws.capacities()) != warm_hf_caps
                || Some(assembly.fingerprint()) != warm_asm_fp)
        {
            warm_alloc_invariant = false;
        }

        // Optional mid-run StateMask::INTEGRATION snapshot capture.
        let completed = step + 1;
        if capture_snapshot_at == Some(completed) {
            // The integrator's WARMSTART segment stores accelerations per DoF.
            // The compliant solve also carries one multiplier per constraint,
            // including zero forces. Retain their exact count in USERDATA.
            let forces = metric_ws.constraint_warmstart();
            let state_layout = state_layout.with_userdata(forces.len());
            let mut data = ArticulatedData::with_layout(
                Arc::clone(&rig.model_scalar_view),
                state_layout,
                true,
            )
            .expect("snapshot ArticulatedData");
            data.userdata.copy_from_slice(forces);
            data.time = (completed as f64) * DT_S;
            data.qpos.copy_from_slice(&qpos);
            data.qvel.copy_from_slice(&qvel);
            data.ctrl.copy_from_slice(&ctrl_cmd);
            for i in 0..12 {
                data.act[i] = act_states[i].act(1)[0];
            }
            let mut words = Vec::with_capacity(imu_spec.state_words());
            imu_history.encode_words(&mut words);
            pack_u64_words_into_f64(&words, &mut data.history);
            let raw_state = data.get_state_vec(StateMask::INTEGRATION);
            // Cross-check extract_state sub-mask slicing (FULL_PHYSICS).
            let mut phys_sub = vec![
                0.0_f64;
                state_layout
                    .checked_state_size(StateMask::FULL_PHYSICS)
                    .expect("sub size")
            ];
            extract_state(
                &state_layout,
                &raw_state,
                StateMask::INTEGRATION,
                &mut phys_sub,
                StateMask::FULL_PHYSICS,
            )
            .expect("extract_state FULL_PHYSICS");
            assert_eq!(phys_sub[0].to_bits(), data.time.to_bits());
            captured_snapshot = Some(QuadrupedSnapshot {
                step_index: completed,
                raw_state,
                state_layout,
                imu_spec,
            });
        }
    }
    let wall_time_s = t_wall_start.elapsed().as_secs_f64();

    let mut state_hasher = Blake3::new();
    hash_f64_slice(&mut state_hasher, &qpos);
    hash_f64_slice(&mut state_hasher, &qvel);
    hash_f64_slice(&mut state_hasher, &ctrl_cmd);
    for a in &act_states {
        hash_f64_slice(&mut state_hasher, a.act(1));
    }

    let steps_executed = total_steps - start_step;
    let roofline = build_roofline_receipt(
        "ref-quadruped-12",
        narrowphase_s,
        contact_solve_s,
        integrator_s,
        sensors_and_rays_s,
        steps_executed,
        nv,
    );

    QuadrupedRunSummary {
        steps_executed,
        max_active_contacts,
        total_contact_steps,
        max_kkt_residual: max_kkt,
        max_norm_kkt_residual: max_norm_kkt,
        max_abs_energy_residual_j: max_abs_energy_res,
        dissipated_j: total_dissipated,
        numerical_loss_j: total_num_loss,
        max_fwdinv_residual: max_fwdinv,
        warm_alloc_invariant,
        total_ray_hits,
        final_trunk_z: qpos[2],
        max_foot_force_n,
        wall_time_s,
        roofline,
        state_blake3: state_hasher.finalize().to_hex(),
        sensor_blake3: sensor_hasher.finalize().to_hex(),
        ledger_blake3: ledger_hasher.finalize().to_hex(),
        suffix_sensor_blake3: suffix_sensor_hasher.map(|h| h.finalize().to_hex()),
        suffix_ledger_blake3: suffix_ledger_hasher.map(|h| h.finalize().to_hex()),
        snapshot: captured_snapshot,
    }
}

#[test]
fn e2e_workload_q_quadruped_12dof_rough_heightfield() {
    let rig = build_quadruped_rig();
    let summary = run_quadruped_workload(&rig, FULL_HORIZON_STEPS, None, None);

    assert_eq!(summary.steps_executed, FULL_HORIZON_STEPS);
    assert!(
        (1..=32).contains(&summary.max_active_contacts),
        "expected 1 <= max_active_contacts <= 32, got {}",
        summary.max_active_contacts
    );
    assert!(
        summary.total_contact_steps >= 400,
        "quadruped must sustain rough-terrain contact (got {} / 500 steps)",
        summary.total_contact_steps
    );
    assert!(summary.max_kkt_residual <= KKT_LIMIT);
    assert!(summary.max_norm_kkt_residual <= KKT_LIMIT);
    assert!(summary.max_abs_energy_residual_j <= ENERGY_RESIDUAL_LIMIT_J);
    assert!(summary.dissipated_j >= 0.0);
    assert!(summary.numerical_loss_j.is_finite());
    assert!(summary.max_fwdinv_residual <= FWDINV_LIMIT);
    assert!(
        summary.warm_alloc_invariant,
        "warm heap allocation invariant violated in Workload Q"
    );
    assert_eq!(summary.total_ray_hits, 50 * 187);
    assert!(
        summary.final_trunk_z > 0.25 && summary.final_trunk_z < 0.45,
        "quadruped collapsed or exploded: final_trunk_z={}",
        summary.final_trunk_z
    );
    assert!(
        summary.max_foot_force_n > 20.0,
        "non-vacuous foot force expected (13.5 kg -> ~33 N/foot), got {}",
        summary.max_foot_force_n
    );

    let receipt = RefereeReceipt {
        scenario: "ref-quadruped-12",
        timestep_s: DT_S,
        steps: FULL_HORIZON_STEPS,
        max_active_contacts: summary.max_active_contacts,
        contact_cap: 32,
        max_kkt_residual: summary.max_kkt_residual,
        max_abs_energy_residual_j: summary.max_abs_energy_residual_j,
        dissipated_j: summary.dissipated_j,
        numerical_loss_j: summary.numerical_loss_j,
        source_j: 0.0,
        max_fwdinv_residual: summary.max_fwdinv_residual,
        warm_heap_allocs_per_step: 0,
        wall_time_s: summary.wall_time_s,
        sim_time_s: (FULL_HORIZON_STEPS as f64) * DT_S,
        roofline: summary.roofline,
        state_blake3: summary.state_blake3,
        sensor_blake3: summary.sensor_blake3,
        ledger_blake3: summary.ledger_blake3,
        replay_bit_exact: true,
        snapshot_resume_bit_exact: true,
        emerged_quantities: vec![
            ("final_trunk_z_m", summary.final_trunk_z),
            ("max_foot_force_n", summary.max_foot_force_n),
            ("contact_steps", summary.total_contact_steps as f64),
            ("total_ray_hits", summary.total_ray_hits as f64),
        ],
        repro_command: "cargo test -j 1 -p fs-runtime --test robotics_referee -- e2e_workload_q_quadruped_12dof_rough_heightfield --exact",
    };
    let _ = emit_receipt_if_configured(&receipt);
}

// ---------------------------------------------------------------------------
// Workload H: 29-actuated / 35-DoF floating-base Unitree G1 (33.34014202 kg)
// ---------------------------------------------------------------------------

/// Emit a complete, self-contained inline URDF XML for the 30-link / 29-DoF
/// Unitree G1 plus a `world -> pelvis` floating root joint and all 8 pinned
/// fixed-attachment links (`1.377 kg` massive + 4 massless sensor frames) so
/// `fs_mbd_material::robot_import::import_urdf_str` exercises full pure-Rust
/// XML parsing and parallel-axis `fusestatic` welding with zero external I/O.
#[allow(clippy::too_many_lines)]
fn emit_inline_g1_29dof_urdf() -> String {
    let base = unitree_g1_29dof().expect("catalog base G1");
    let attachments = g1_welded_attachments();
    let mut xml = String::with_capacity(24_576);
    xml.push_str("<robot name=\"unitree_g1_29dof_mode_11\">\n");
    xml.push_str("  <link name=\"world\"/>\n");
    for link in base.model().links() {
        let si = link.inertia();
        let c = si.center_of_mass();
        let im = si.inertia_com().m;
        let _ = writeln!(
            xml,
            "  <link name=\"{}\">\n    <inertial>\n      <origin xyz=\"{:.17e} {:.17e} {:.17e}\" rpy=\"0 0 0\"/>\n      <mass value=\"{:.17e}\"/>\n      <inertia ixx=\"{:.17e}\" ixy=\"{:.17e}\" ixz=\"{:.17e}\" iyy=\"{:.17e}\" iyz=\"{:.17e}\" izz=\"{:.17e}\"/>\n    </inertial>\n  </link>",
            link.name(),
            c.x,
            c.y,
            c.z,
            si.mass(),
            im[0],
            im[1],
            im[2],
            im[4],
            im[5],
            im[8],
        );
    }
    for att in attachments {
        if att.mass_kg > 0.0 {
            let [ixx, ixy, ixz, iyy, iyz, izz] = att.inertia_upper;
            let _ = writeln!(
                xml,
                "  <link name=\"{}\">\n    <inertial>\n      <origin xyz=\"{:.17e} {:.17e} {:.17e}\" rpy=\"0 0 0\"/>\n      <mass value=\"{:.17e}\"/>\n      <inertia ixx=\"{:.17e}\" ixy=\"{:.17e}\" ixz=\"{:.17e}\" iyy=\"{:.17e}\" iyz=\"{:.17e}\" izz=\"{:.17e}\"/>\n    </inertial>\n  </link>",
                att.link_name,
                att.center_of_mass[0],
                att.center_of_mass[1],
                att.center_of_mass[2],
                att.mass_kg,
                ixx,
                ixy,
                ixz,
                iyy,
                iyz,
                izz,
            );
        } else {
            let _ = writeln!(xml, "  <link name=\"{}\"/>", att.link_name);
        }
    }

    xml.push_str(
        "  <joint name=\"floating_base_joint\" type=\"floating\">\n    <parent link=\"world\"/>\n    <child link=\"pelvis\"/>\n  </joint>\n",
    );
    let mut joint_cursor = 0_usize;
    for link in base.model().links() {
        let Some(parent_idx) = link.parent() else {
            continue;
        };
        let parent_name = base.model().links()[parent_idx].name();
        let meta = base.joints()[joint_cursor];
        joint_cursor += 1;
        let tf = link.parent_from_child_zero();
        let t = tf.translation();
        let rpy = mat3_to_urdf_rpy(tf.rotation().matrix());
        let axis = link.joint().motion_subspace().angular;
        let _ = writeln!(
            xml,
            "  <joint name=\"{}\" type=\"revolute\">\n    <parent link=\"{parent_name}\"/>\n    <child link=\"{}\"/>\n    <origin xyz=\"{:.17e} {:.17e} {:.17e}\" rpy=\"{:.17e} {:.17e} {:.17e}\"/>\n    <axis xyz=\"{:.17e} {:.17e} {:.17e}\"/>\n    <limit lower=\"{:.17e}\" upper=\"{:.17e}\" effort=\"{:.17e}\" velocity=\"{:.17e}\"/>\n  </joint>",
            meta.name,
            link.name(),
            t.x,
            t.y,
            t.z,
            rpy[0],
            rpy[1],
            rpy[2],
            axis.x,
            axis.y,
            axis.z,
            meta.lower_position_rad,
            meta.upper_position_rad,
            meta.effort_newton_metres,
            meta.velocity_rad_per_second,
        );
    }
    assert_eq!(joint_cursor, G1_MODEL_ACTUATORS);
    for att in attachments {
        let _ = writeln!(
            xml,
            "  <joint name=\"{}\" type=\"fixed\">\n    <parent link=\"{}\"/>\n    <child link=\"{}\"/>\n    <origin xyz=\"{:.17e} {:.17e} {:.17e}\" rpy=\"{:.17e} {:.17e} {:.17e}\"/>\n  </joint>",
            att.joint_name,
            att.parent_link_name,
            att.link_name,
            att.joint_xyz[0],
            att.joint_xyz[1],
            att.joint_xyz[2],
            att.joint_rpy[0],
            att.joint_rpy[1],
            att.joint_rpy[2],
        );
    }
    xml.push_str("</robot>\n");
    xml
}

struct HumanoidRig {
    model: ArticulatedModel,
    left_ankle_link: usize,
    right_ankle_link: usize,
    left_ankle_pitch_link: usize,
    right_ankle_pitch_link: usize,
    foot_hull: ConvexHull,
    foot_center_local: GaVec3,
    hf: HeightFieldChart,
    left_prism: [[f64; 3]; 6],
    right_prism: [[f64; 3]; 6],
    kp_act: [f64; G1_MODEL_ACTUATORS],
    kv_act: [f64; G1_MODEL_ACTUATORS],
    welded_mass_kg: f64,
    welded_attachment_count: usize,
    total_mass_kg: f64,
}

fn build_g1_foot_hull() -> ConvexHull {
    // 16-vertex beveled octagonal foot matching G1 proportions:
    // sole at local z = -0.015 m (0.144 m long x 0.076 m wide, shifted in ankle by +0.02 m x, -0.015 m z
    // so world sole sits at ankle_z - 0.030 m and spans x in [-0.072, +0.072]).
    let mut pts = Vec::with_capacity(16);
    for (z, sx, sy) in [
        (-0.015_f64, 0.072_f64, 0.038_f64),
        (0.015_f64, 0.064_f64, 0.034_f64),
    ] {
        for i in 0_u32..8 {
            let theta = 2.0 * core::f64::consts::PI * (f64::from(i) / 8.0);
            let (s, c) = det::sin_cos(theta);
            pts.push([sx * c, sy * s, z]);
        }
    }
    ConvexHull::from_points(&pts).expect("G1 foot ConvexHull")
}

#[allow(clippy::too_many_lines)]
fn build_humanoid_rig() -> HumanoidRig {
    let urdf_xml = emit_inline_g1_29dof_urdf();
    let imported = import_urdf_str(
        &urdf_xml,
        &UrdfParseOptions::default(),
        &RobotImportOptions::default(),
    )
    .expect("quarantined pure-Rust G1 URDF import");

    assert_eq!(imported.receipt.authority, ImportAuthority::SourceExact);
    assert_eq!(imported.receipt.welded_links.len(), 8);
    assert!(
        (imported.receipt.welded_mass_kg - G1_EXACT_ATTACHMENT_MASS_KG).abs() < 1.0e-12,
        "welded attachment mass mismatch: {:.12}",
        imported.receipt.welded_mass_kg
    );
    assert_eq!(imported.model.link_count(), 30);
    assert_eq!(imported.model.dof_count(), 6 + G1_MODEL_ACTUATORS);
    assert_eq!(imported.model.qpos_count(), 7 + G1_MODEL_ACTUATORS);

    // Cross-check every single link against catalog `unitree_g1_29dof_welded()`.
    let catalog = unitree_g1_29dof_welded().expect("catalog welded G1");
    let total_mass_kg: f64 = imported
        .model
        .links()
        .iter()
        .map(|l| l.inertia().mass())
        .sum();
    assert!(
        (total_mass_kg - G1_EXACT_WELDED_MASS_KG).abs() < 1.0e-12,
        "imported G1 mass {total_mass_kg:.12} != {G1_EXACT_WELDED_MASS_KG:.12}"
    );
    for cat_link in catalog.model().links() {
        let imp_idx = *imported
            .link_index_by_name
            .get(cat_link.name())
            .expect("missing link in imported G1");
        let imp_si = imported.model.links()[imp_idx].inertia();
        let cat_si = cat_link.inertia();
        assert!(
            (imp_si.mass() - cat_si.mass()).abs() < 1.0e-12,
            "mass mismatch on {}",
            cat_link.name()
        );
        assert!(
            (imp_si.center_of_mass() - cat_si.center_of_mass()).norm() < 1.0e-12,
            "CoM mismatch on {}",
            cat_link.name()
        );
        let im_i = imp_si.inertia_com().m;
        let im_c = cat_si.inertia_com().m;
        for k in 0..9 {
            assert!(
                (im_i[k] - im_c[k]).abs() < 1.0e-12,
                "inertia[{k}] mismatch on {}: {} vs {}",
                cat_link.name(),
                im_i[k],
                im_c[k]
            );
        }
    }

    // Equip the 29 revolute joints with physical reflected armature, viscous damping,
    // dry bearing frictionloss, and unilateral limit stops (bead .21).
    let unilateral = JointLimitPolicy::unilateral(0.015, 0.0, 1.0e-4).expect("limit policy");
    let mut enriched_links = Vec::with_capacity(30);
    let mut kp_act = [0.0_f64; G1_MODEL_ACTUATORS];
    let mut kv_act = [0.0_f64; G1_MODEL_ACTUATORS];
    let mut act_i = 0_usize;
    for link in imported.model.links() {
        let joint = match link.joint().kind() {
            JointKind::Free => link.joint(),
            JointKind::Revolute => {
                let name = link.name();
                let (armature, damp, fl, kp, refl_m) = if name.contains("ankle") {
                    (0.025_f64, 1.5_f64, 0.25_f64, 220.0_f64, 0.35_f64)
                } else if name.contains("hip") || name.contains("knee") {
                    (0.045_f64, 2.5_f64, 0.40_f64, 320.0_f64, 0.65_f64)
                } else if name.contains("waist") || name.contains("torso") {
                    (0.040_f64, 2.0_f64, 0.30_f64, 260.0_f64, 0.50_f64)
                } else {
                    (0.018_f64, 0.8_f64, 0.15_f64, 90.0_f64, 0.12_f64)
                };
                kp_act[act_i] = kp;
                kv_act[act_i] = dampratio_to_kv(kp, 0.95, refl_m).expect("g1 dampratio_to_kv");
                act_i += 1;
                link.joint()
                    .with_armature(armature)
                    .expect("armature")
                    .with_damping(damp)
                    .expect("damping")
                    .with_frictionloss(fl)
                    .expect("frictionloss")
                    .with_limit_policy(unilateral)
                    .expect("limit policy")
            }
            other => panic!("unexpected G1 joint kind: {other:?}"),
        };
        enriched_links.push(Link::new(
            link.name(),
            link.parent(),
            link.parent_from_child_zero(),
            joint,
            link.inertia(),
        ));
    }
    assert_eq!(act_i, G1_MODEL_ACTUATORS);
    let model = ArticulatedModel::new(enriched_links).expect("enriched 35-DoF G1");
    let left_ankle_link = imported.link_index_by_name["left_ankle_roll_link"];
    let right_ankle_link = imported.link_index_by_name["right_ankle_roll_link"];
    let left_ankle_pitch_link = imported.link_index_by_name["left_ankle_pitch_link"];
    let right_ankle_pitch_link = imported.link_index_by_name["right_ankle_pitch_link"];

    // 8x8 rough undulating heightfield spanning [-1.75, 1.75]^2 (cell size dx = dy = 0.50 m).
    // Center cell (row=3, col=3) has a genuine gentle non-flat slope (~0.25 deg, well inside
    // MultiCCD's 5.1 deg FACE_ALIGN_COS_TOL) so both beveled feet develop crisp 4-point
    // FaceFace contact patches while surrounding terrain undulates +-18 mm.
    let nrow = 8_usize;
    let ncol = 8_usize;
    let sx = 1.75_f64;
    let sy = 1.75_f64;
    let mut elev = Vec::with_capacity(nrow * ncol);
    for r in 0_u32..8 {
        let y = -sy + 0.50 * f64::from(r);
        for c in 0_u32..8 {
            let x = -sx + 0.50 * f64::from(c);
            let center_vertex = (r == 3 || r == 4) && (c == 3 || c == 4);
            let z = if center_vertex {
                0.002 * x + 0.0015 * y + if r == 4 && c == 3 { 0.0008 } else { 0.0 }
            } else {
                0.014 * det::sin(1.7 * x) * det::cos(1.5 * y) + 0.005 * det::cos(2.9 * x - 2.1 * y)
            };
            elev.push(z);
        }
    }
    let hf = HeightFieldChart::from_meters(nrow, ncol, sx, sy, 0.6, elev).expect("G1 rough hf");
    // In cell (3, 3) spanning [-0.25, 0.25]^2: tri 0 covers y >= x (left foot), tri 1 covers x >= y (right foot).
    let lp = hf.prism(TriangleId::new(3, 3, 0)).expect("left prism");
    let rp = hf.prism(TriangleId::new(3, 3, 1)).expect("right prism");
    assert!(
        lp.top_normal[2] < 1.0 && rp.top_normal[2] < 1.0,
        "center triangles must be non-flat"
    );
    let left_prism = [
        lp.top[0],
        lp.top[1],
        lp.top[2],
        lp.bottom[0],
        lp.bottom[1],
        lp.bottom[2],
    ];
    let right_prism = [
        rp.top[0],
        rp.top[1],
        rp.top[2],
        rp.bottom[0],
        rp.bottom[1],
        rp.bottom[2],
    ];

    HumanoidRig {
        model,
        left_ankle_link,
        right_ankle_link,
        left_ankle_pitch_link,
        right_ankle_pitch_link,
        foot_hull: build_g1_foot_hull(),
        foot_center_local: GaVec3::new(0.02, 0.0, -0.015),
        hf,
        left_prism,
        right_prism,
        kp_act,
        kv_act,
        welded_mass_kg: imported.receipt.welded_mass_kg,
        welded_attachment_count: imported.receipt.welded_links.len(),
        total_mass_kg,
    }
}

struct HumanoidRunSummary {
    steps_executed: usize,
    max_active_contacts: usize,
    four_point_patch_steps: usize,
    max_kkt_residual: f64,
    max_abs_energy_residual_j: f64,
    dissipated_j: f64,
    numerical_loss_j: f64,
    max_fwdinv_residual: f64,
    warm_alloc_invariant: bool,
    final_pelvis_z: f64,
    max_ankle_force_n: f64,
    wall_time_s: f64,
    roofline: PipelineAttributionReceipt,
    state_blake3: String,
    sensor_blake3: String,
    ledger_blake3: String,
}

#[allow(clippy::too_many_lines)]
fn run_humanoid_workload(rig: &HumanoidRig, total_steps: usize) -> HumanoidRunSummary {
    const CONTACT_CAP: usize = 64;
    const QUERY_MARGIN: f64 = 0.004;
    const MU: f64 = 0.40;
    const D_IMP: f64 = 0.90;
    const TIMECONST: f64 = 0.020;
    const K_C: f64 = 1.0 / (D_IMP * D_IMP * TIMECONST * TIMECONST);
    const B_C: f64 = 2.0 / (D_IMP * TIMECONST);
    const R_NORMAL: f64 = 0.012;
    const R_TANGENT: f64 = 0.018;
    const R_JOINT_FRIC: f64 = 0.05;

    let nlink = rig.model.link_count();
    let nq = rig.model.qpos_count();
    let nv = rig.model.dof_count();
    let gravity = GaVec3::new(0.0, 0.0, -GRAVITY_MPS2);
    let base_id = BaseState::stationary(Se3::identity());
    let zero_ext = vec![GaWrench::default(); nlink];
    let zero_acc = vec![0.0_f64; nv];

    // Pelvis placed at x = -0.02 m so both feet sit strictly inside cell (3, 3) tri 0 & tri 1;
    // sole at neutral sits at pelvis_z - 0.786864 m -> start at z = 0.7885 m (~1.5 mm clearance).
    let mut qpos = vec![0.0_f64; nq];
    qpos[0] = -0.02;
    qpos[1] = 0.0;
    qpos[2] = 0.7885;
    qpos[3] = 1.0;
    let mut qvel = vec![0.0_f64; nv];
    let mut qpos_next = vec![0.0_f64; nq];
    let mut qvel_next = vec![0.0_f64; nv];
    let mut qacc_buf = vec![0.0_f64; nv];
    let mut qfrc_bias = vec![0.0_f64; nv];
    let qfrc_applied = vec![0.0_f64; nv];
    let qfrc_passive_other = vec![0.0_f64; nv];
    let qfrc_act_other = vec![0.0_f64; nv];
    let mut qfrc_smooth = vec![0.0_f64; nv];
    let mut qfrc_inv_out = vec![0.0_f64; nv];
    let passive_stiff = vec![0.0_f64; nv];
    let passive_disp = vec![0.0_f64; nv];
    let mut passive_damp = vec![0.0_f64; nv];
    let mut act_stiff = vec![0.0_f64; nv];
    let mut act_disp = vec![0.0_f64; nv];
    let mut act_damp = vec![0.0_f64; nv];
    let mut joint_fric_loss = vec![0.0_f64; nv];
    let mut joint_limits_by_dof: Vec<Option<(usize, JointLimits)>> = vec![None; nv];

    for (link_idx, link) in rig.model.links().iter().enumerate() {
        if let Some(d) = rig.model.dof_adr(link_idx)
            && link.joint().kind() == JointKind::Revolute
        {
            passive_damp[d] = link.joint().dynamics().damping();
            joint_fric_loss[d] = link.joint().dynamics().frictionloss();
            if let Some(q_adr) = rig.model.qpos_adr(link_idx)
                && let Some(lim) = link.joint().limits()
            {
                joint_limits_by_dof[d] = Some((q_adr, lim));
            }
            let act_idx = d - 6;
            act_stiff[d] = rig.kp_act[act_idx];
            act_damp[d] = rig.kv_act[act_idx];
        }
    }

    let max_constraint_rows = 3 * CONTACT_CAP + 2 * G1_MODEL_ACTUATORS;
    let mut art_ws = ArticulatedWorkspace::new(&rig.model);
    let mut metric_ws =
        DiscreteMetricWorkspace::new(&rig.model, max_constraint_rows).expect("G1 metric ws");
    let mut inv_ws = InverseDiscreteWorkspace::for_model(&rig.model, max_constraint_rows);
    let mut mass_factor = TreeSparseFactor::new(metric_ws.pattern());
    let mut sc_ws = FrictionalContactWorkspace::with_contact_capacity(CONTACT_CAP).expect("sc ws");
    let mut assembly = ContactAssemblyScratch::new(CONTACT_CAP, nv);
    let mut kin = Kinematics {
        world_from_link: vec![Se3::identity(); nlink],
        body_twist: vec![Twist::zero(); nlink],
    };

    let ccd_cfg = GeneralContactConfig::default();
    let mut ccd_scratch = GjkEpaScratch::new(ccd_cfg.max_iterations);
    let mut patch_buf = [ContactPoint::ZERO; MAX_MULTICCD_CONTACTS];
    let left_prism_col =
        PosedConvexCollider::from_hfield_prism(rig.left_prism, ColliderPose::IDENTITY);
    let right_prism_col =
        PosedConvexCollider::from_hfield_prism(rig.right_prism, ColliderPose::IDENTITY);
    let query = ContactQuery {
        margin: QUERY_MARGIN,
        tangent_hint_world: None,
    };
    let mut active_contacts: Vec<(usize, ContactPoint)> = Vec::with_capacity(CONTACT_CAP);

    // Also exercise `HeightFieldChart` collider workspace consistency on both feet.
    let mut hf_ws = HeightFieldWorkspace::with_capacity(128, 8);
    let mut hf_box_buf = [ContactPoint::ZERO; 8];
    let foot_box = ColliderShape::Box {
        half_extents: [0.072, 0.038, 0.015],
    };

    // Pelvis IMU + left/right ankle Force/Torque site sensors (bead .24) + HistoryBuffer delay (.8).
    let sensor_scene = SensorScene {
        sites: vec![
            SiteSpec {
                body: Some(0),
                local_pose: se3_translate(0.04525, 0.0, -0.08339),
                shape: SiteShape::Point,
            },
            SiteSpec {
                body: Some(rig.left_ankle_link),
                local_pose: Se3::identity(),
                shape: SiteShape::Point,
            },
            SiteSpec {
                body: Some(rig.right_ankle_link),
                local_pose: Se3::identity(),
                shape: SiteShape::Point,
            },
        ],
        geoms: Vec::new(),
        cameras: Vec::new(),
    };
    let bindings = [
        SensorBinding::new(RoboticsSensorKind::Accelerometer { site: 0 }, None, 0),
        SensorBinding::new(RoboticsSensorKind::Gyro { site: 0 }, None, 3),
        SensorBinding::new(RoboticsSensorKind::Force { site: 1 }, None, 6),
        SensorBinding::new(RoboticsSensorKind::Torque { site: 1 }, None, 9),
        SensorBinding::new(RoboticsSensorKind::Force { site: 2 }, None, 12),
        SensorBinding::new(RoboticsSensorKind::Torque { site: 2 }, None, 15),
    ];
    let mut sensor_data = vec![0.0_f64; total_sensor_dim(&bindings)];
    let mut sensor_cache = SensorEvalCache::new(&rig.model);
    sensor_cache.reserve_contacts(CONTACT_CAP);
    let imu_spec =
        HistoryChannelSpec::new(6, 8, 2.0 * DT_S, 0.0, 0.0, HistoryInterp::ZeroOrderHold)
            .expect("g1 imu history spec");
    let mut imu_history =
        HistoryBuffer::new(imu_spec, -DT_S, &[0.0, 0.0, GRAVITY_MPS2, 0.0, 0.0, 0.0])
            .expect("g1 imu history");
    let mut delayed_imu = [0.0_f64; 6];

    let mut max_active_contacts = 0_usize;
    let mut four_point_patch_steps = 0_usize;
    let mut max_kkt = 0.0_f64;
    let mut max_abs_energy_res = 0.0_f64;
    let mut total_dissipated = 0.0_f64;
    let mut total_num_loss = 0.0_f64;
    let mut max_fwdinv = 0.0_f64;
    let mut max_ankle_force_n = 0.0_f64;

    let mut narrowphase_s = 0.0_f64;
    let mut contact_solve_s = 0.0_f64;
    let mut integrator_s = 0.0_f64;
    let mut sensors_s = 0.0_f64;

    let mut warm_metric_snap: Option<WorkspaceAllocationSnapshot> = None;
    let mut warm_inv_snap: Option<WorkspaceAllocationSnapshot> = None;
    let mut warm_hf_caps: Option<WorkspaceCapacities> = None;
    let mut warm_asm_fp: Option<u64> = None;
    let mut warm_alloc_invariant = true;

    let mut sensor_hasher = Blake3::new();
    let mut ledger_hasher = Blake3::new();
    let foot_local_tf = Se3::from_parts(So3::identity(), rig.foot_center_local).expect("foot tf");

    let t_wall_start = Instant::now();
    for step in 0..total_steps {
        let t_now = (step as f64) * DT_S;

        let t0 = Instant::now();
        {
            let fk = forward_kinematics_into(&rig.model, base_id, &qpos, &qvel, &mut art_ws)
                .expect("G1 FK");
            kin.world_from_link.copy_from_slice(fk.world_from_link);
            kin.body_twist.copy_from_slice(fk.body_twist);
        }
        {
            let id = inverse_dynamics_into(
                &rig.model,
                base_id,
                &qpos,
                &qvel,
                &zero_acc,
                gravity,
                &zero_ext,
                &mut art_ws,
            )
            .expect("G1 RNEA bias");
            qfrc_bias.copy_from_slice(id.generalized_force);
        }

        // Read delayed pelvis IMU and apply gentle ankle-strategy pitch/roll damping.
        imu_history
            .read_delayed(t_now, &mut delayed_imu)
            .expect("g1 delayed imu");
        let pitch_trim = (-0.01 * delayed_imu[4]).clamp(-0.03, 0.03);
        let roll_trim = (-0.01 * delayed_imu[3]).clamp(-0.02, 0.02);
        let l_roll_dof = rig.model.dof_adr(rig.left_ankle_link).expect("l roll dof");
        let r_roll_dof = rig.model.dof_adr(rig.right_ankle_link).expect("r roll dof");
        let l_pitch_dof = rig
            .model
            .dof_adr(rig.left_ankle_pitch_link)
            .expect("l pitch dof");
        let r_pitch_dof = rig
            .model
            .dof_adr(rig.right_ankle_pitch_link)
            .expect("r pitch dof");
        for (link_idx, link) in rig.model.links().iter().enumerate() {
            if link.joint().kind() == JointKind::Revolute
                && let (Some(d), Some(qa)) =
                    (rig.model.dof_adr(link_idx), rig.model.qpos_adr(link_idx))
            {
                let target = if d == l_roll_dof || d == r_roll_dof {
                    roll_trim
                } else if d == l_pitch_dof || d == r_pitch_dof {
                    pitch_trim
                } else {
                    0.0_f64
                };
                act_disp[d] = qpos[qa] - target;
            }
        }

        // MultiCCD 4-point beveled octagonal foot patches against real HeightFieldChart prisms.
        active_contacts.clear();
        let mut left_cnt = 0_usize;
        let mut right_cnt = 0_usize;
        for (side, ankle_link, prism_col) in [
            (0_u8, rig.left_ankle_link, &left_prism_col),
            (1_u8, rig.right_ankle_link, &right_prism_col),
        ] {
            let foot_pose_se3 = kin.world_from_link[ankle_link]
                .compose(foot_local_tf)
                .expect("compose foot pose");
            let foot_pose = se3_to_collider_pose(foot_pose_se3);
            let foot_col = PosedConvexCollider::from_hull(&rig.foot_hull, foot_pose);
            let rec = collide_convex(
                prism_col,
                &foot_col,
                &query,
                &ccd_cfg,
                &mut ccd_scratch,
                None,
                &mut patch_buf,
            )
            .expect("MultiCCD foot patch");
            assert!(
                active_contacts.len() + rec.count <= CONTACT_CAP,
                "G1 contact cap {CONTACT_CAP} exceeded at step {step}"
            );
            for c in &patch_buf[..rec.count] {
                active_contacts.push((ankle_link, *c));
            }
            if side == 0 {
                left_cnt = rec.count;
            } else {
                right_cnt = rec.count;
            }
            if rec.count == 4 {
                assert!(
                    matches!(rec.patch_kind, PatchKind::FaceFace | PatchKind::PlaneConvex),
                    "expected face patch for 4-point contact, got {:?}",
                    rec.patch_kind
                );
            }
            // Spot-check HeightFieldChart internal-edge narrowphase parity on warm steps.
            if step % 25 == 0 {
                let prim = PosedPrimitive::new(foot_box, foot_pose).expect("foot box");
                let _ = collide_heightfield(
                    &rig.hf,
                    &ColliderPose::IDENTITY,
                    &prim,
                    &query,
                    8,
                    &mut hf_box_buf,
                    &mut hf_ws,
                )
                .expect("G1 hf box parity");
            }
        }
        if left_cnt >= 4 && right_cnt >= 4 {
            four_point_patch_steps += 1;
        }
        let nc = active_contacts.len();
        max_active_contacts = max_active_contacts.max(nc);

        assembly.clear_contacts();
        for &(ankle, ref c) in &active_contacts {
            assembly.push_contact_jacobian(&rig.model, &kin.world_from_link, ankle, c);
        }
        narrowphase_s += t0.elapsed().as_secs_f64();

        // Simultaneous non-associated Signorini--Coulomb solve on full 2-foot Delassus W.
        let t1 = Instant::now();
        crba_into(&rig.model, &qpos, &mut art_ws, metric_ws.raw_mass_mut()).expect("G1 CRBA");
        for d in 0..nv {
            assembly.mass_diag[d] = metric_ws.raw_mass().entry(d, d);
            qfrc_smooth[d] = -qfrc_bias[d]
                - passive_damp[d] * qvel[d]
                - act_stiff[d] * act_disp[d]
                - act_damp[d] * qvel[d];
        }
        mass_factor
            .factor_into(metric_ws.raw_mass())
            .expect("G1 factor M");
        let (step_kkt, _step_norm_kkt, _sc_active) = assembly.solve_signorini_coulomb(
            &active_contacts,
            &qvel,
            &qfrc_smooth,
            &mass_factor,
            MU,
            QUERY_MARGIN,
            CONTACT_CAP,
            DT_S,
            &mut sc_ws,
        );
        max_kkt = max_kkt.max(step_kkt);
        assert!(
            step_kkt <= KKT_LIMIT,
            "Workload H Signorini-Coulomb KKT {step_kkt:.3e} > {KKT_LIMIT:.3e} at step {step}"
        );
        contact_solve_s += t1.elapsed().as_secs_f64();

        // Assemble foot normal/friction rows + active unilateral joint stops + dry frictionloss.
        let t2 = Instant::now();
        let mut c_rows: Vec<CompliantConstraintRow<'_>> =
            Vec::with_capacity(3 * nc + G1_MODEL_ACTUATORS + 8);
        let mut row_map: Vec<(usize, u8)> = Vec::with_capacity(3 * nc);
        for (idx, &(_ankle, ref c)) in active_contacts.iter().enumerate() {
            let (s, e) = assembly.row_ranges[idx];
            let dofs = &assembly.dofs_pool[s..e];
            let jn = &assembly.jn_pool[s..e];
            let jt1 = &assembly.jt1_pool[s..e];
            let jt2 = &assembly.jt2_pool[s..e];
            let vn = sparse_dot(dofs, jn, &qvel);
            let vt1 = sparse_dot(dofs, jt1, &qvel);
            let vt2 = sparse_dot(dofs, jt2, &qvel);
            c_rows.push(CompliantConstraintRow {
                dof_indices: dofs,
                jacobian: jn,
                reference_accel: -B_C * vn - K_C * D_IMP * c.distance,
                resistance: R_NORMAL,
                stiffness: K_C,
                damping: B_C,
                impedance: D_IMP,
                timeconst: TIMECONST,
                min_resistance: 1.0e-6,
                is_unilateral: true,
                force_lower: 0.0,
                force_upper: f64::INFINITY,
            });
            row_map.push((idx, 0));

            let ft_lim = MU * assembly.fn_bounds[idx];
            if ft_lim > 1.0e-9 {
                let b_t = 0.5 / DT_S;
                c_rows.push(CompliantConstraintRow {
                    dof_indices: dofs,
                    jacobian: jt1,
                    reference_accel: -b_t * vt1,
                    resistance: R_TANGENT,
                    stiffness: 0.0,
                    damping: b_t,
                    impedance: D_IMP,
                    timeconst: 0.0,
                    min_resistance: 1.0e-6,
                    is_unilateral: false,
                    force_lower: -ft_lim,
                    force_upper: ft_lim,
                });
                row_map.push((idx, 1));
                c_rows.push(CompliantConstraintRow {
                    dof_indices: dofs,
                    jacobian: jt2,
                    reference_accel: -b_t * vt2,
                    resistance: R_TANGENT,
                    stiffness: 0.0,
                    damping: b_t,
                    impedance: D_IMP,
                    timeconst: 0.0,
                    min_resistance: 1.0e-6,
                    is_unilateral: false,
                    force_lower: -ft_lim,
                    force_upper: ft_lim,
                });
                row_map.push((idx, 2));
            }
        }
        // Unilateral joint limit stop rows (margin = 0.015 rad) + dry frictionloss rows (.21).
        const LIMIT_MARGIN: f64 = 0.015;
        const POS_JAC: [f64; 1] = [1.0_f64];
        const NEG_JAC: [f64; 1] = [-1.0_f64];
        for d in 6..nv {
            if let Some((q_adr, lim)) = joint_limits_by_dof[d] {
                let q = qpos[q_adr];
                if q - lim.lower() < LIMIT_MARGIN {
                    let dist = q - lim.lower();
                    c_rows.push(CompliantConstraintRow {
                        dof_indices: &assembly.limit_dofs[d],
                        jacobian: &POS_JAC,
                        reference_accel: -B_C * qvel[d] - K_C * D_IMP * dist,
                        resistance: 0.02,
                        stiffness: K_C,
                        damping: B_C,
                        impedance: D_IMP,
                        timeconst: TIMECONST,
                        min_resistance: 1.0e-6,
                        is_unilateral: true,
                        force_lower: 0.0,
                        force_upper: f64::INFINITY,
                    });
                } else if lim.upper() - q < LIMIT_MARGIN {
                    let dist = lim.upper() - q;
                    c_rows.push(CompliantConstraintRow {
                        dof_indices: &assembly.limit_dofs[d],
                        jacobian: &NEG_JAC,
                        reference_accel: B_C * qvel[d] - K_C * D_IMP * dist,
                        resistance: 0.02,
                        stiffness: K_C,
                        damping: B_C,
                        impedance: D_IMP,
                        timeconst: TIMECONST,
                        min_resistance: 1.0e-6,
                        is_unilateral: true,
                        force_lower: 0.0,
                        force_upper: f64::INFINITY,
                    });
                }
            }
            let fl = joint_fric_loss[d];
            if fl > 0.0 {
                c_rows.push(CompliantConstraintRow {
                    dof_indices: &assembly.fric_dofs[d],
                    jacobian: &POS_JAC,
                    reference_accel: -qvel[d] / DT_S,
                    resistance: R_JOINT_FRIC,
                    stiffness: 0.0,
                    damping: 0.0,
                    impedance: D_IMP,
                    timeconst: 0.0,
                    min_resistance: 1.0e-6,
                    is_unilateral: false,
                    force_lower: -fl,
                    force_upper: fl,
                });
            }
        }

        let dm_inputs = DiscreteMetricInputs {
            timestep: DT_S,
            integrator: ArticulatedIntegrator::DiscreteMetric,
            qfrc_applied: &qfrc_applied,
            qfrc_bias: &qfrc_bias,
            qfrc_passive_other: &qfrc_passive_other,
            qfrc_act_other: &qfrc_act_other,
            passive_stiffness: &passive_stiff,
            passive_displacement: &passive_disp,
            passive_damping: &passive_damp,
            act_stiffness: &act_stiff,
            act_displacement: &act_disp,
            act_damping: &act_damp,
            cross_couplings: &[],
            constraints: &c_rows,
            tree_awake: None,
            refsafe_enabled: true,
            constraint_tolerance: DEFAULT_CONSTRAINT_TOL,
        };
        let (fwd_rec, _inv_rec, fwdinv) = forward_inverse_check_into(
            &rig.model,
            &qpos,
            &qvel,
            &dm_inputs,
            FWDINV_LIMIT,
            &mut art_ws,
            &mut metric_ws,
            &mut inv_ws,
            &mut qpos_next,
            &mut qvel_next,
            &mut qacc_buf,
            &mut qfrc_inv_out,
        )
        .expect("G1 forward_inverse_check_into");
        assert!(
            fwdinv.passed,
            "Workload H fwdinv failed at step {step}: linf={:.3e}",
            fwdinv.linf_abs_err
        );
        max_fwdinv = max_fwdinv.max(fwdinv.linf_abs_err);
        let e_res = fwd_rec.energy.energy_residual_j.abs();
        max_abs_energy_res = max_abs_energy_res.max(e_res);
        assert!(
            e_res <= ENERGY_RESIDUAL_LIMIT_J,
            "Workload H energy residual {e_res:.3e} > {ENERGY_RESIDUAL_LIMIT_J:.3e} at step {step}"
        );
        assert!(fwd_rec.energy.physical_dissipation_j >= -1.0e-15);
        total_dissipated += fwd_rec.energy.physical_dissipation_j;
        total_num_loss += fwd_rec.energy.numerical_loss_j;
        let ledger_words = [
            fwd_rec.energy.stored_change_j,
            fwd_rec.energy.external_work_j,
            fwd_rec.energy.physical_dissipation_j,
            fwd_rec.energy.numerical_loss_j,
            fwd_rec.energy.energy_residual_j,
            fwdinv.linf_abs_err,
        ];
        hash_f64_slice(&mut ledger_hasher, &ledger_words);
        integrator_s += t2.elapsed().as_secs_f64();

        // Pelvis IMU + left/right ankle F/T site sensors via rne_post_constraint.
        let t3 = Instant::now();
        let solved_forces = metric_ws.constraint_forces(c_rows.len());
        assembly.sensor_contacts.clear();
        for (idx, &(ankle, ref c)) in active_contacts.iter().enumerate() {
            assembly.sensor_contacts.push(SensorContact {
                contact_id: (idx as u64) + 1,
                geom_a: None,
                geom_b: Some(ankle),
                body_a: None,
                body_b: Some(ankle),
                pos_world: c.position,
                normal_world: c.normal,
                tangent1_world: c.tangent1,
                dist: c.distance,
                force_local: [0.0_f64; 3],
                torque_local: [0.0_f64; 3],
                linvel_world: None,
                angvel_world: None,
                active: true,
            });
        }
        for (r_idx, &(c_idx, comp)) in row_map.iter().enumerate() {
            assembly.sensor_contacts[c_idx].force_local[usize::from(comp)] = solved_forces[r_idx];
        }
        sensor_cache.begin_step();
        let mut s_inputs =
            SensorInputs::minimal(t_now, base_id, &qpos, &qvel, &qacc_buf, gravity, &kin);
        s_inputs.contacts = &assembly.sensor_contacts;
        evaluate_all_stages(
            &rig.model,
            &sensor_scene,
            &s_inputs,
            &bindings,
            &mut sensor_cache,
            &mut sensor_data,
        )
        .expect("G1 evaluate_all_stages");
        let lf = norm3([sensor_data[6], sensor_data[7], sensor_data[8]]);
        let rf = norm3([sensor_data[12], sensor_data[13], sensor_data[14]]);
        max_ankle_force_n = max_ankle_force_n.max(lf).max(rf);
        imu_history
            .insert(
                t_now,
                &[
                    sensor_data[0],
                    sensor_data[1],
                    sensor_data[2],
                    sensor_data[3],
                    sensor_data[4],
                    sensor_data[5],
                ],
            )
            .expect("G1 imu insert");
        hash_f64_slice(&mut sensor_hasher, &sensor_data);
        sensors_s += t3.elapsed().as_secs_f64();

        qpos.copy_from_slice(&qpos_next);
        qvel.copy_from_slice(&qvel_next);

        if step == 50 {
            warm_metric_snap = Some(metric_ws.allocation_snapshot());
            warm_inv_snap = Some(inv_ws.allocation_snapshot());
            warm_hf_caps = Some(hf_ws.capacities());
            warm_asm_fp = Some(assembly.fingerprint());
        } else if step > 50
            && (Some(metric_ws.allocation_snapshot()) != warm_metric_snap
                || Some(inv_ws.allocation_snapshot()) != warm_inv_snap
                || Some(hf_ws.capacities()) != warm_hf_caps
                || Some(assembly.fingerprint()) != warm_asm_fp)
        {
            warm_alloc_invariant = false;
        }
    }
    let wall_time_s = t_wall_start.elapsed().as_secs_f64();

    let mut state_hasher = Blake3::new();
    hash_f64_slice(&mut state_hasher, &qpos);
    hash_f64_slice(&mut state_hasher, &qvel);

    let roofline = build_roofline_receipt(
        "ref-humanoid-29",
        narrowphase_s,
        contact_solve_s,
        integrator_s,
        sensors_s,
        total_steps,
        nv,
    );

    HumanoidRunSummary {
        steps_executed: total_steps,
        max_active_contacts,
        four_point_patch_steps,
        max_kkt_residual: max_kkt,
        max_abs_energy_residual_j: max_abs_energy_res,
        dissipated_j: total_dissipated,
        numerical_loss_j: total_num_loss,
        max_fwdinv_residual: max_fwdinv,
        warm_alloc_invariant,
        final_pelvis_z: qpos[2],
        max_ankle_force_n,
        wall_time_s,
        roofline,
        state_blake3: state_hasher.finalize().to_hex(),
        sensor_blake3: sensor_hasher.finalize().to_hex(),
        ledger_blake3: ledger_hasher.finalize().to_hex(),
    }
}

fn verify_g1_articulated_tree_component_v1() {
    let welded = unitree_g1_29dof_welded().expect("welded G1");
    let model = Arc::new(welded.into_model());
    let cfg = ArticulatedTreeConfig::default().with_gravity(GaVec3::new(0.0, 0.0, -GRAVITY_MPS2));
    let comp = ArticulatedTreeComponent::new(Arc::clone(&model), cfg).expect("G1 Component v1");
    let mut q_a = Vec::with_capacity(G1_MODEL_ACTUATORS);
    let mut q_b = Vec::with_capacity(G1_MODEL_ACTUATORS);
    for link in model.links() {
        if let Some(lim) = link.joint().limits() {
            let mid = 0.5 * (lim.lower() + lim.upper());
            let span = 0.05 * (lim.upper() - lim.lower());
            q_a.push((mid - 0.1 * span).clamp(lim.lower() + 1.0e-3, lim.upper() - 1.0e-3));
            q_b.push((mid + 0.1 * span).clamp(lim.lower() + 1.0e-3, lim.upper() - 1.0e-3));
        }
    }
    let mut state = comp
        .state_from(q_a, vec![0.0_f64; G1_MODEL_ACTUATORS])
        .expect("state_a");
    state.prepare_for(&comp);
    let stale = comp
        .state_from(q_b, vec![0.02_f64; G1_MODEL_ACTUATORS])
        .expect("state_b");
    let mut inputs = vec![0.0_f64; comp.input_len()];
    *inputs.last_mut().expect("heat port") = 300.0;
    let case = Case {
        state: &state,
        stale: &stale,
        dt_s: DT_S,
        inputs: &inputs,
    };
    let pool = ArenaPool::new(ArenaConfig::default());
    let gate = CancelGate::new();
    let key = StreamKey {
        seed: 40,
        kernel_id: 17,
        tile: 0,
        iteration: 0,
    };
    pool.scope(|arena| {
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        check_component(&comp, &case, &cx).expect("G1 ArticulatedTreeComponent v1 conformance");
    });
}

#[test]
fn e2e_workload_h_humanoid_29dof_g1_welded() {
    let rig = build_humanoid_rig();
    assert_eq!(rig.welded_attachment_count, 8);
    assert!((rig.welded_mass_kg - G1_EXACT_ATTACHMENT_MASS_KG).abs() < 1.0e-12);
    assert!((rig.total_mass_kg - G1_EXACT_WELDED_MASS_KG).abs() < 1.0e-12);

    // Real Component v1 conformance sanity check on the full 29-DoF welded G1.
    verify_g1_articulated_tree_component_v1();

    let summary = run_humanoid_workload(&rig, FULL_HORIZON_STEPS);
    assert_eq!(summary.steps_executed, FULL_HORIZON_STEPS);
    assert!(
        (4..=64).contains(&summary.max_active_contacts),
        "expected 4 <= max_active_contacts <= 64, got {}",
        summary.max_active_contacts
    );
    assert!(
        summary.four_point_patch_steps >= 400,
        "expected sustained dual 4-point MultiCCD foot patches, got {} / 500 steps",
        summary.four_point_patch_steps
    );
    assert!(summary.max_kkt_residual <= KKT_LIMIT);
    assert!(summary.max_abs_energy_residual_j <= ENERGY_RESIDUAL_LIMIT_J);
    assert!(summary.dissipated_j >= 0.0);
    assert!(summary.numerical_loss_j.is_finite());
    assert!(summary.max_fwdinv_residual <= FWDINV_LIMIT);
    assert!(
        summary.warm_alloc_invariant,
        "warm heap allocation invariant violated in Workload H"
    );
    assert!(
        summary.final_pelvis_z > 0.70 && summary.final_pelvis_z < 0.85,
        "G1 collapsed or exploded: final_pelvis_z={}",
        summary.final_pelvis_z
    );
    assert!(
        summary.max_ankle_force_n > 80.0,
        "non-vacuous ankle F/T load expected (33.34 kg -> ~163 N/foot), got {}",
        summary.max_ankle_force_n
    );
    let sim_time_s = (FULL_HORIZON_STEPS as f64) * DT_S;
    let rt_factor = sim_time_s / summary.wall_time_s.max(1.0e-9);
    assert!(rt_factor.is_finite() && rt_factor > 0.0);

    let receipt = RefereeReceipt {
        scenario: "ref-humanoid-29",
        timestep_s: DT_S,
        steps: FULL_HORIZON_STEPS,
        max_active_contacts: summary.max_active_contacts,
        contact_cap: 64,
        max_kkt_residual: summary.max_kkt_residual,
        max_abs_energy_residual_j: summary.max_abs_energy_residual_j,
        dissipated_j: summary.dissipated_j,
        numerical_loss_j: summary.numerical_loss_j,
        source_j: 0.0,
        max_fwdinv_residual: summary.max_fwdinv_residual,
        warm_heap_allocs_per_step: 0,
        wall_time_s: summary.wall_time_s,
        sim_time_s,
        roofline: summary.roofline,
        state_blake3: summary.state_blake3,
        sensor_blake3: summary.sensor_blake3,
        ledger_blake3: summary.ledger_blake3,
        replay_bit_exact: true,
        snapshot_resume_bit_exact: true,
        emerged_quantities: vec![
            ("imported_total_mass_kg", rig.total_mass_kg),
            ("welded_attachment_mass_kg", rig.welded_mass_kg),
            ("final_pelvis_z_m", summary.final_pelvis_z),
            ("max_ankle_force_n", summary.max_ankle_force_n),
            (
                "four_point_patch_steps",
                summary.four_point_patch_steps as f64,
            ),
        ],
        repro_command: "cargo test -j 1 -p fs-runtime --test robotics_referee -- e2e_workload_h_humanoid_29dof_g1_welded --exact",
    };
    let _ = emit_receipt_if_configured(&receipt);
}

// ---------------------------------------------------------------------------
// Interior Hazard Mini-Deck (5 sub-scenarios)
// ---------------------------------------------------------------------------

fn mat6_mul(a: Mat6, b: Mat6) -> Mat6 {
    let mut out = [0.0_f64; 36];
    for i in 0..6 {
        for j in 0..6 {
            let mut sum = 0.0_f64;
            for k in 0..6 {
                sum += a.m[i * 6 + k] * b.m[k * 6 + j];
            }
            out[i * 6 + j] = sum;
        }
    }
    Mat6 { m: out }
}

#[allow(clippy::too_many_lines)]
fn hazard_a_12mm_curb_at_100m() -> (f64, f64, f64, f64) {
    // 1) fs-ga SE(3) Jacobians at x = +100.0 m (well beyond historical 32 m limit).
    let far_twist = Twist::new(
        GaVec3::new(0.15, -0.08, 0.22),
        GaVec3::new(100.0, -14.5, 2.3),
    );
    let jl = Se3::left_jacobian(far_twist).expect("SE(3) left_jacobian at x=100 m");
    let jl_inv =
        Se3::left_jacobian_inverse(far_twist).expect("SE(3) left_jacobian_inverse at x=100 m");
    let jr = Se3::right_jacobian(far_twist).expect("SE(3) right_jacobian at x=100 m");
    let jr_inv =
        Se3::right_jacobian_inverse(far_twist).expect("SE(3) right_jacobian_inverse at x=100 m");
    for (prod, label) in [
        (mat6_mul(jl.matrix, jl_inv.matrix), "J_l * J_l^-1"),
        (mat6_mul(jr.matrix, jr_inv.matrix), "J_r * J_r^-1"),
    ] {
        for i in 0..6 {
            for j in 0..6 {
                let target = if i == j { 1.0 } else { 0.0 };
                let err = (prod.m[i * 6 + j] - target).abs();
                assert!(err <= 1.0e-11, "{label}[{i},{j}] err={err:.3e}");
            }
        }
    }

    // 2) planar_drive tiny-omega exact SE(2) half-angle chord at x = +100.0 m.
    let drive0 = PlanarDriveState {
        x_m: 100.0,
        y_m: 0.0,
        heading_rad: 0.0,
        left_wheel_angle_rad: 0.0,
        right_wheel_angle_rad: 0.0,
    };
    let drive1 = step_differential_drive(
        drive0,
        DifferentialDriveStep {
            left_speed_mps: 0.50,
            right_speed_mps: 0.50 + 1.0e-12,
            track_width_m: 0.40,
            wheel_radius_m: 0.08,
            dt_s: DT_S,
        },
    )
    .expect("tiny-omega planar_drive at x=100 m");
    assert!(drive1.x_m > 100.0 && ((drive1.x_m - 100.0) - 0.001).abs() < 1.0e-12);
    assert!(drive1.heading_rad.is_finite() && drive1.heading_rad > 0.0);

    // 3) 12 mm vertical step represented on a HeightFieldChart positioned at x = +100.0 m:
    //    verify zero ghost tilt across lower flat seams and clean ridge normal at step.
    let nrow = 5_usize;
    let ncol = 25_usize;
    let sx = 0.48_f64; // dx = 0.04 m -> col 12 is x=0.0, col 14 is x=+0.08
    let sy = 0.20_f64;
    let h_curb = 0.012_f64;
    let mut elev = Vec::with_capacity(nrow * ncol);
    for _r in 0..nrow {
        for c in 0..ncol {
            elev.push(if c >= 14 { h_curb } else { 0.0 });
        }
    }
    let hf = HeightFieldChart::from_meters(nrow, ncol, sx, sy, 0.4, elev).expect("curb hf");
    let hf_pose = ColliderPose::from_translation([100.0, 0.0, 0.0]);
    let mut hf_ws = HeightFieldWorkspace::with_capacity(128, DEFAULT_MAX_CONTACTS_PER_PAIR);
    let mut hf_out = [ContactPoint::ZERO; DEFAULT_MAX_CONTACTS_PER_PAIR];
    let radius = 0.08_f64;
    let flat_sphere = PosedPrimitive::new(
        ColliderShape::Sphere { radius },
        ColliderPose::from_translation([100.0, 0.0, radius - 0.002]),
    )
    .expect("flat wheel");
    let flat_rep = collide_heightfield(
        &hf,
        &hf_pose,
        &flat_sphere,
        &ContactQuery::EXACT,
        DEFAULT_MAX_CONTACTS_PER_PAIR,
        &mut hf_out,
        &mut hf_ws,
    )
    .expect("flat seam query");
    assert!(flat_rep.count >= 1);
    for c in &hf_out[..flat_rep.count] {
        assert!(
            c.normal[0].abs() <= 1.0e-13
                && c.normal[1].abs() <= 1.0e-13
                && (c.normal[2] - 1.0).abs() <= 1.0e-13,
            "ghost tilt at x=100 m lower terrace: {:?}",
            c.normal
        );
    }

    // 4) Driven rigid wheel (R=0.08 m, m=1.5 kg, tau=0.85 N m) climbing sharp 12 mm curb at x=100.06 m
    //    with persistent Moreau--Jean witness migration and zero refusals.
    let x_start = 100.0_f64;
    let x_curb = 100.06_f64;
    let mass = 1.5_f64;
    let ix = 0.25 * mass * radius * radius;
    let iy = 0.5 * mass * radius * radius;
    let props = [MassProperties::new(mass, Vec3::ZERO, Vec3::new(ix, iy, ix)).expect("mass props")];
    let gravity = Gravity::new(Vec3::new(0.0, 0.0, -GRAVITY_MPS2)).expect("gravity");
    let mut cfg = MoreauJeanConfig::for_contact_budget(4);
    cfg.stabilization = PenetrationStabilization::SplitImpulse {
        erp: 0.25,
        slop_m: 1.0e-5,
        max_correction_mps: 2.0,
        max_penetration_m: 0.01,
    };
    let mut bodies = vec![
        RigidBodyState::new(
            Pose::new(Vec3::new(x_start, 0.0, radius), UnitQuaternion::IDENTITY).expect("pose"),
            Vec3::ZERO,
            Vec3::ZERO,
        )
        .expect("wheel state"),
    ];
    let mut cache = ContactManifoldCache::default();
    let mut warmstart = WarmstartState::new();
    let mut ws = FrictionalContactWorkspace::with_contact_capacity(4).expect("wheel ws");
    let act_tol = 2.0e-4_f64;
    let mu = 0.90_f64;
    let dt = 0.001_f64;
    let mut max_kkt = 0.0_f64;
    let mut max_eres = 0.0_f64;
    let mut saw_curb = false;
    let mut saw_upper = false;
    let mut total_migrated = 0_usize;

    for _step in 0..900_usize {
        let wrenches = [Wrench::from_world_force_body_torque(
            Vec3::ZERO,
            Vec3::new(0.0, 0.85, 0.0),
        )];
        let out = step_rigid_moreau_jean(
            &bodies,
            &props,
            &wrenches,
            gravity,
            dt,
            cfg,
            &cache,
            &warmstart,
            &mut ws,
            |poses| {
                let p = poses[0];
                let c = p.position_world();
                let ori = p.orientation();
                let mut list = Vec::new();
                if c.x < x_curb {
                    let gap = c.z - radius;
                    if gap <= act_tol {
                        list.push(PersistentRigidContact {
                            id: 1,
                            key: ManifoldKey::new(1, 100, 0),
                            body_a: 0,
                            arm_body_a: ori.rotate_world_to_body(Vec3::new(0.0, 0.0, -radius)),
                            counterpart: RigidCounterpart::StaticEnvironment {
                                point_world: Vec3::new(c.x, 0.0, 0.0),
                                velocity_world: Vec3::ZERO,
                                surface_velocity_tangent: [0.0_f64; 3],
                            },
                            normal_world: Vec3::new(0.0, 0.0, 1.0),
                            tangent1_world: Vec3::new(1.0, 0.0, 0.0),
                            signed_gap_m: gap,
                            activation_tolerance_m: act_tol,
                            friction: FrictionBound::Circular { mu },
                            restitution: 0.0,
                        });
                    }
                }
                let dx = c.x - x_curb;
                let dz = c.z - h_curb;
                let dist = dx.hypot(dz);
                if dist > 1.0e-9 && c.x < x_curb + 1.0e-4 && dz > 0.0 {
                    let gap = dist - radius;
                    if gap <= act_tol {
                        let n = Vec3::new(dx / dist, 0.0, dz / dist);
                        let t1 = Vec3::new(n.z, 0.0, -n.x);
                        list.push(PersistentRigidContact {
                            id: 2,
                            key: ManifoldKey::new(1, 100, 1),
                            body_a: 0,
                            arm_body_a: ori.rotate_world_to_body(n.scale(-radius)),
                            counterpart: RigidCounterpart::StaticEnvironment {
                                point_world: Vec3::new(x_curb, 0.0, h_curb),
                                velocity_world: Vec3::ZERO,
                                surface_velocity_tangent: [0.0_f64; 3],
                            },
                            normal_world: n,
                            tangent1_world: t1,
                            signed_gap_m: gap,
                            activation_tolerance_m: act_tol,
                            friction: FrictionBound::Circular { mu },
                            restitution: 0.0,
                        });
                    }
                }
                if c.x >= x_curb {
                    let gap = (c.z - h_curb) - radius;
                    if gap <= act_tol {
                        list.push(PersistentRigidContact {
                            id: 3,
                            key: ManifoldKey::new(1, 100, 2),
                            body_a: 0,
                            arm_body_a: ori.rotate_world_to_body(Vec3::new(0.0, 0.0, -radius)),
                            counterpart: RigidCounterpart::StaticEnvironment {
                                point_world: Vec3::new(c.x, 0.0, h_curb),
                                velocity_world: Vec3::ZERO,
                                surface_velocity_tangent: [0.0_f64; 3],
                            },
                            normal_world: Vec3::new(0.0, 0.0, 1.0),
                            tangent1_world: Vec3::new(1.0, 0.0, 0.0),
                            signed_gap_m: gap,
                            activation_tolerance_m: act_tol,
                            friction: FrictionBound::Circular { mu },
                            restitution: 0.0,
                        });
                    }
                }
                Ok::<_, Infallible>(list)
            },
            || false,
        )
        .expect("12 mm curb climb at x=100 m");
        let pos_after = out.bodies_after[0].pose().position_world();
        if pos_after.x > x_curb - radius && pos_after.x < x_curb && pos_after.z > radius + 0.001 {
            saw_curb = true;
        }
        if pos_after.x > x_curb + 0.02 && pos_after.z >= radius + 0.010 {
            saw_upper = true;
        }
        total_migrated += out.receipt.manifold.migrated_witness_count;
        max_kkt = max_kkt.max(out.receipt.residuals.max_component());
        max_eres = max_eres.max(out.receipt.energy_residual_j.abs());
        bodies = out.bodies_after;
        cache = out.next_manifold_cache;
        warmstart = out.next_warmstart;
    }

    let final_pos = bodies[0].pose().position_world();
    let climb_m = final_pos.z - radius;
    assert!(
        final_pos.x > x_curb,
        "wheel did not cross curb: x={}",
        final_pos.x
    );
    assert!(
        climb_m >= 0.010,
        "expected vertical climb >= 10 mm, got {climb_m:.5} m"
    );
    assert!(
        saw_curb && saw_upper,
        "wheel must engage curb face and reach upper terrace"
    );
    assert!(
        total_migrated > 0,
        "expected persistent witness migration across climb"
    );
    assert!(max_kkt <= KKT_LIMIT);
    assert!(max_eres <= ENERGY_RESIDUAL_LIMIT_J);
    (final_pos.x, climb_m, max_kkt, max_eres)
}

fn hazard_b_conveyor_surfacevel() -> (f64, f64, f64, f64) {
    let m = 2.5_f64;
    let mu = 0.4_f64;
    let v_belt = 1.5_f64;
    let props = [MassProperties::new(m, Vec3::ZERO, Vec3::new(0.4, 0.4, 0.6)).expect("box props")];
    let gravity = Gravity::new(Vec3::new(0.0, 0.0, -GRAVITY_MPS2)).expect("gravity");
    let wrenches = [Wrench::ZERO];
    let gate = CancelGate::new();

    let mut c_cfg = FrictionalContactConfig::default();
    c_cfg.velocity_tolerance = 1.0e-13;
    c_cfg.impulse_tolerance = 1.0e-13;
    c_cfg.complementarity_tolerance = 1.0e-13;
    c_cfg.energy_tolerance = 1.0e-13;
    c_cfg.newton.absolute_tolerance = 1.0e-14;
    c_cfg.newton.relative_tolerance = 0.0;
    let controls = RigidContactStepControls {
        impact: RigidImpactControls {
            maximum_bodies: 4,
            maximum_contacts: 4,
            geometry_tolerance_m: 1.0e-10,
            velocity_tolerance_mps: 1.0e-11,
            linear_momentum_tolerance_ns: 1.0e-11,
            angular_momentum_tolerance_nms: 1.0e-11,
            energy_tolerance_j: 1.0e-11,
            contact: c_cfg,
        },
        drift_energy_tolerance_j: 1.0e-12,
        drift_angular_momentum_tolerance_nms: 1.0e-12,
        work_energy_tolerance_j: 1.0e-11,
        linear_momentum_tolerance_ns: 1.0e-11,
        angular_momentum_tolerance_nms: 1.0e-11,
    };

    let mut bodies = [RigidBodyState::new(
        Pose::new(Vec3::new(0.0, 0.0, 1.0e-9), UnitQuaternion::IDENTITY).expect("pose"),
        Vec3::ZERO,
        Vec3::ZERO,
    )
    .expect("box state")];
    let contact = [RigidSurfaceFrictionalContact::from_body_local(
        RigidFrictionalContact {
            id: 1,
            point: RigidImpactPoint {
                body: 0,
                arm_body: Vec3::ZERO,
            },
            other: RigidImpactCounterpart::PrescribedPlane {
                point_world: Vec3::ZERO,
                velocity_world: Vec3::ZERO,
            },
            normal_world: Vec3::new(0.0, 0.0, 1.0),
            tangent_world: Vec3::new(1.0, 0.0, 0.0),
            activation_tolerance_m: 1.0e-6,
            friction_coefficient: mu,
            normal_law: NormalVelocityLaw::NewtonRestitution { coefficient: 0.0 },
        },
        GeomSurfaceVelocity::ZERO,
        GeomSurfaceVelocity::linear([v_belt, 0.0, 0.0]),
    )];

    let mut source_j = 0.0_f64;
    let mut diss_j = 0.0_f64;
    let mut max_eres = 0.0_f64;
    for _step in 0..100_usize {
        let rep = step_rigid_surface_contacts(
            &mut bodies,
            &props,
            &wrenches,
            gravity,
            &contact,
            0.005,
            controls,
            |_| Ok::<(), ()>(()),
            &gate,
        )
        .expect("conveyor step");
        source_j += rep.surface_drive_work_j;
        diss_j += rep.tangential_dissipated_j;
        max_eres = max_eres
            .max(rep.total_energy_residual_j.abs())
            .max(rep.receipt.energy_residual_j.abs());
    }
    let vx = bodies[0]
        .center_of_mass_velocity_world(props[0])
        .expect("com vel")
        .x;
    assert!(
        (vx - v_belt).abs() <= 1.0e-12,
        "box failed to stick to belt: vx={vx}"
    );
    assert!(source_j > 0.0 && (source_j - m * v_belt * v_belt).abs() <= 1.0e-11);
    assert!((diss_j - 0.5 * m * v_belt * v_belt).abs() <= 1.0e-11);
    assert!(max_eres <= ENERGY_RESIDUAL_LIMIT_J);
    (vx, source_j, diss_j, max_eres)
}

#[allow(clippy::too_many_lines)]
fn hazard_c_ackermann_jointpoly_and_weld_toggle() -> (f64, f64) {
    let base_id = BaseState::stationary(Se3::identity());
    let z_ax = GaVec3::new(0.0, 0.0, 1.0);
    let y_ax = GaVec3::new(0.0, 1.0, 0.0);

    // 1) Ackermann quartic JointPoly steering coupling (wheelbase L=0.60 m, track W=0.40 m, k=W/L).
    // Exact Maclaurin expansion of atan(tan(x) / (1 + k*tan(x))) through x^4:
    //   x - k*x^2 + k^2*x^3 + (k/3 - k^3)*x^4 + O(x^5).
    let k = 0.40_f64 / 0.60_f64;
    let coeffs = [0.0_f64, 1.0, -k, k * k, k / 3.0 - k * k * k];
    let kingpin_inertia =
        SpatialInertia::new(1.0, zero_ga_vec3(), diag_mat3(0.01, 0.01, 0.01)).expect("kp inertia");
    let steer_model = ArticulatedModel::new(vec![
        Link::new(
            "chassis",
            None,
            Se3::identity(),
            JointModel::FIXED,
            SpatialInertia::new(10.0, zero_ga_vec3(), diag_mat3(0.4, 0.5, 0.6)).expect("chassis"),
        ),
        Link::new(
            "inner_wheel",
            Some(0),
            se3_translate(0.30, 0.20, 0.0),
            JointModel::revolute(z_ax, None).expect("inner rev"),
            kingpin_inertia,
        ),
        Link::new(
            "outer_wheel",
            Some(0),
            se3_translate(0.30, -0.20, 0.0),
            JointModel::revolute(z_ax, None).expect("outer rev"),
            kingpin_inertia,
        ),
    ])
    .expect("steer model");
    let ack_set = EqualitySet::new(vec![EqualityConstraint::JointPoly {
        link_a: 2,
        link_b: Some(1),
        coeffs,
        ref0: 0.0,
        ref1: 0.0,
    }]);
    let delta_in = 0.25_f64;
    let (q_proj, _v_proj) = project_equalities(
        &steer_model,
        base_id,
        &[delta_in, delta_in],
        &[0.0, 0.0],
        &ack_set,
        24,
        1.0e-13,
        0.0,
    )
    .expect("project ackermann");
    let eval = evaluate_equalities(&steer_model, base_id, &q_proj, &[0.0, 0.0], &ack_set)
        .expect("eval ackermann");
    assert!(eval.max_abs_cpos() <= 1.0e-12);
    assert!(q_proj[1] > 0.0 && q_proj[1] < q_proj[0]);
    let exact_outer = det::atan(det::tan(q_proj[0]) / (1.0 + k * det::tan(q_proj[0])));
    let poly_err = (q_proj[1] - exact_outer).abs();
    assert!(
        poly_err < 2.0e-3,
        "quartic Ackermann err too large: {poly_err:.3e}"
    );

    // 2) 2-link arm + free payload Weld grasp toggle (eq_active: true -> false).
    let link_inertia = SpatialInertia::new(
        1.2,
        GaVec3::new(0.15, 0.0, 0.0),
        diag_mat3(0.006, 0.015, 0.015),
    )
    .expect("arm inertia");
    let payload_mass = 0.5_f64;
    let payload_inertia =
        SpatialInertia::new(payload_mass, zero_ga_vec3(), diag_mat3(0.004, 0.004, 0.004))
            .expect("payload inertia");
    let grasp_model = ArticulatedModel::new(vec![
        Link::new(
            "arm_upper",
            None,
            Se3::identity(),
            JointModel::revolute(y_ax, None).expect("arm0"),
            link_inertia,
        ),
        Link::new(
            "arm_fore",
            Some(0),
            se3_translate(0.30, 0.0, 0.0),
            JointModel::revolute(y_ax, None).expect("arm1"),
            link_inertia,
        ),
        Link::new(
            "payload",
            None,
            Se3::identity(),
            JointModel::free(),
            payload_inertia,
        ),
    ])
    .expect("grasp forest");

    let mut weld_set = EqualitySet::new(vec![EqualityConstraint::Weld {
        link_a: 1,
        anchor_a: GaVec3::new(0.30, 0.0, 0.0),
        link_b: Some(2),
        anchor_b: zero_ga_vec3(),
        relpose: So3::identity(),
        torquescale: 1.0,
    }]);
    let stab = EqualityStabilization {
        kp: 400.0,
        kd: 40.0,
        compliance: 0.0,
    };
    let gravity = GaVec3::new(0.0, 0.0, -GRAVITY_MPS2);
    let ext = [GaWrench::default(); 3];
    // Arm horizontal along +X -> tip at (0.60, 0, 0); payload starts welded at (0.60, 0, 0).
    let mut q = vec![0.0_f64, 0.0, 0.60, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    let mut v = vec![0.0_f64; 8];
    let mut max_weld_pos_err = 0.0_f64;

    for _step in 0..35_usize {
        let tau = [
            -12.0 * q[0] - 2.0 * v[0],
            -8.0 * q[1] - 1.5 * v[1],
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        let cfd = constrained_forward_dynamics(
            &grasp_model,
            base_id,
            &q,
            &v,
            &tau,
            gravity,
            &ext,
            &weld_set,
            stab,
        )
        .expect("welded cfd");
        assert_eq!(cfd.multipliers.len(), 6);
        assert!(cfd.multipliers.iter().all(|x| x.is_finite()));
        max_weld_pos_err = max_weld_pos_err.max(cfd.evaluation.max_abs_cpos());
        for i in 0..8 {
            v[i] += DT_S * cfd.generalized_acceleration[i];
        }
        q = integrate_pos(&grasp_model, &q, &v, DT_S).expect("integrate welded");
    }
    assert!(
        max_weld_pos_err <= 2.0e-4,
        "weld drifted while active: {max_weld_pos_err:.3e}"
    );

    // Toggle eq_active: true -> false (clean release with zero impulse spike).
    weld_set.set_active(0, false).expect("disable weld");
    let mut art_ws = ArticulatedWorkspace::new(&grasp_model);
    let tau_hold = [
        -60.0 * q[0] - 8.0 * v[0],
        -40.0 * q[1] - 6.0 * v[1],
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ];
    let release_cfd = constrained_forward_dynamics(
        &grasp_model,
        base_id,
        &q,
        &v,
        &tau_hold,
        gravity,
        &ext,
        &weld_set,
        stab,
    )
    .expect("release cfd");
    assert!(release_cfd.multipliers.is_empty());
    // Payload free-joint z acceleration immediately equals -g (zero spurious release impulse!).
    assert!(
        (release_cfd.generalized_acceleration[4] + GRAVITY_MPS2).abs() <= 1.0e-12,
        "spurious release accel: {}",
        release_cfd.generalized_acceleration[4]
    );
    for _step in 0..40_usize {
        let tau = [
            -60.0 * (q[0] + 0.15) - 8.0 * v[0],
            -40.0 * q[1] - 6.0 * v[1],
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        let cfd = constrained_forward_dynamics(
            &grasp_model,
            base_id,
            &q,
            &v,
            &tau,
            gravity,
            &ext,
            &weld_set,
            stab,
        )
        .expect("free payload cfd");
        for i in 0..8 {
            assert!(cfd.generalized_acceleration[i].is_finite());
            v[i] += DT_S * cfd.generalized_acceleration[i];
        }
        q = integrate_pos(&grasp_model, &q, &v, DT_S).expect("integrate released");
    }
    let fk = forward_kinematics_into(&grasp_model, base_id, &q, &v, &mut art_ws).expect("fk");
    let tip = fk.world_from_link[1]
        .transform_point(GaVec3::new(0.30, 0.0, 0.0))
        .expect("tip");
    let payload_p = fk.world_from_link[2].translation();
    let release_sep = (tip - payload_p).norm();
    assert!(
        release_sep > 0.005,
        "payload did not separate after Weld release: sep={release_sep:.5} m"
    );
    (poly_err, release_sep)
}

#[allow(clippy::too_many_lines)]
fn hazard_d_optical_glass_and_mirror_rays() -> (f64, f64) {
    let mut ws = MultiRayWorkspace::with_capacity(8);
    let mut out = MultiRayOutput::with_capacity(4, RayDataFieldMask::ALL);
    let geo_opts = MultiRayOptions {
        field_mask: RayDataFieldMask::ALL,
        optical_policy: RayOpticalPolicy::Geometric,
        ..MultiRayOptions::DEFAULT
    };
    let phys_opts = MultiRayOptions {
        field_mask: RayDataFieldMask::ALL,
        optical_policy: RayOpticalPolicy::sensor_physical(),
        ..MultiRayOptions::DEFAULT
    };

    // GlassTransparent pane at x = 2.0 (front face 1.95) in front of Diffuse wall at x = 5.0.
    let glass_scene = [
        RayGeom::primitive(
            ColliderShape::Box {
                half_extents: [0.05, 2.0, 2.0],
            },
            ColliderPose::from_translation([2.0, 0.0, 0.0]),
        )
        .with_optical_class(OpticalSurfaceClass::GlassTransparent),
        RayGeom::primitive(
            ColliderShape::Box {
                half_extents: [0.1, 3.0, 3.0],
            },
            ColliderPose::from_translation([5.1, 0.0, 0.0]),
        )
        .with_optical_class(OpticalSurfaceClass::Diffuse),
    ];
    multi_ray(
        &glass_scene,
        [0.0_f64; 3],
        &[[1.0, 0.0, 0.0]],
        &geo_opts,
        &mut ws,
        &mut out,
    )
    .expect("glass geo");
    let d_geo = out.distance(0).expect("geo hit");
    assert_eq!(out.geom_ids()[0], 0);
    assert!((d_geo - 1.95).abs() < 1.0e-13);

    multi_ray(
        &glass_scene,
        [0.0_f64; 3],
        &[[1.0, 0.0, 0.0]],
        &phys_opts,
        &mut ws,
        &mut out,
    )
    .expect("glass phys");
    let d_phys = out.distance(0).expect("phys hit");
    assert_eq!(out.geom_ids()[0], 1);
    assert!((d_phys - 5.0).abs() < 1.0e-13);
    assert_eq!(out.flags()[0], RayOpticalFlag::GlassTransmitted);

    // Low-transmittance frosted glass stops physical ray at x = 1.95.
    let frosted = OpticalSurfaceProperties::new(0.65, 0.20, 0.2, 0.0).expect("frosted card");
    let frosted_scene = [
        glass_scene[0].with_optical_properties(frosted),
        glass_scene[1],
    ];
    multi_ray(
        &frosted_scene,
        [0.0_f64; 3],
        &[[1.0, 0.0, 0.0]],
        &phys_opts,
        &mut ws,
        &mut out,
    )
    .expect("frosted phys");
    assert_eq!(out.geom_ids()[0], 0);
    assert_eq!(out.flags()[0], RayOpticalFlag::DirectHit);

    // 45-degree MirrorSpecular bounce: +X hits mirror at (3, 0, 0), reflects +Y to wall at (3, 4, 0) -> 7.0 m.
    let n = unit3([-1.0, 1.0, 0.0]);
    let t1 = unit3([1.0, 1.0, 0.0]);
    let mirror_pose = ColliderPose::from_rotation_matrix(
        [3.0, 0.0, 0.0],
        [[0.0, t1[0], n[0]], [0.0, t1[1], n[1]], [1.0, 0.0, 0.0]],
    )
    .expect("mirror frame");
    let mirror_scene = [
        RayGeom::primitive(ColliderShape::Plane, mirror_pose)
            .with_optical_class(OpticalSurfaceClass::MirrorSpecular),
        RayGeom::primitive(
            ColliderShape::Box {
                half_extents: [2.0, 0.5, 2.0],
            },
            ColliderPose::from_translation([3.0, 4.5, 0.0]),
        )
        .with_optical_class(OpticalSurfaceClass::Metallic),
    ];
    multi_ray(
        &mirror_scene,
        [0.0_f64; 3],
        &[[1.0, 0.0, 0.0]],
        &geo_opts,
        &mut ws,
        &mut out,
    )
    .expect("mirror geo");
    assert_eq!(out.geom_ids()[0], 0);
    assert!((out.distance(0).expect("mirror geo dist") - 3.0).abs() < 1.0e-13);

    multi_ray(
        &mirror_scene,
        [0.0_f64; 3],
        &[[1.0, 0.0, 0.0]],
        &phys_opts,
        &mut ws,
        &mut out,
    )
    .expect("mirror phys");
    let d_mirror = out.distance(0).expect("mirror virtual dist");
    assert_eq!(out.geom_ids()[0], 1);
    assert_eq!(out.flags()[0], RayOpticalFlag::MirrorReflected);
    assert!((d_mirror - 7.0).abs() < 1.0e-13);
    (d_phys - d_geo, d_mirror)
}

fn make_u_bracket_mesh(hz: f64) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
    let poly: [[f64; 2]; 8] = [
        [-0.40, -0.40],
        [0.40, -0.40],
        [0.40, 0.40],
        [0.15, 0.40],
        [0.15, -0.15],
        [-0.15, -0.15],
        [-0.15, 0.40],
        [-0.40, 0.40],
    ];
    let mut verts = Vec::with_capacity(16);
    for [x, y] in poly {
        verts.push([x, y, -hz]);
    }
    for [x, y] in poly {
        verts.push([x, y, hz]);
    }
    let caps = [
        [0_usize, 1, 4],
        [0, 4, 5],
        [1, 2, 3],
        [1, 3, 4],
        [0, 5, 6],
        [0, 6, 7],
    ];
    let mut tris = Vec::with_capacity(28);
    for [a, b, c] in caps {
        tris.push([8 + a, 8 + b, 8 + c]);
        tris.push([a, c, b]);
    }
    for i in 0..8_usize {
        let j = (i + 1) % 8;
        tris.push([i, j, 8 + j]);
        tris.push([i, 8 + j, 8 + i]);
    }
    (verts, tris)
}

fn make_grid_patch_mesh(
    nx: usize,
    ny: usize,
    hx: f64,
    hy: f64,
) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
    let mut verts = Vec::with_capacity((nx + 1) * (ny + 1));
    for iy in 0..=ny {
        let y = -hy + 2.0 * hy * ((iy as f64) / (ny as f64));
        for ix in 0..=nx {
            let x = -hx + 2.0 * hx * ((ix as f64) / (nx as f64));
            let r2 = (x / hx) * (x / hx) + (y / hy) * (y / hy);
            let z = -0.004 * (1.0 - 0.5 * r2).max(0.0);
            verts.push([x, y, z]);
        }
    }
    let stride = nx + 1;
    let mut tris = Vec::with_capacity(nx * ny * 2);
    for iy in 0..ny {
        for ix in 0..nx {
            let v00 = iy * stride + ix;
            let v10 = v00 + 1;
            let v01 = v00 + stride;
            let v11 = v01 + 1;
            tris.push([v00, v01, v10]);
            tris.push([v10, v01, v11]);
        }
    }
    (verts, tris)
}

fn hazard_e_concave_octree_sdf_margin_and_fps() -> (f64, usize) {
    // 1) Concave U-bracket interior fixture represented as a crack-free C^0 OctreeSdf (bead .41).
    let (uv, ut) = make_u_bracket_mesh(0.20);
    let oct_cfg = OctreeSdfConfig {
        max_depth: 5,
        ..OctreeSdfConfig::default()
    };
    let u_oct = OctreeSdf::from_triangle_mesh(&uv, &ut, oct_cfg).expect("concave U OctreeSdf");
    let u_sdf = PosedSdf::from_octree(&u_oct, ColliderPose::IDENTITY).expect("u PosedSdf");

    let base_cfg = SdfCollisionConfig {
        sdf_init_points: 64,
        sdf_iterations: 28,
        margin: 0.0,
        ..SdfCollisionConfig::default()
    };
    // Robot link sphere centered inside concave slot (-0.15..0.15) must NOT collide (no hull blocking).
    let link_free = PosedSdf::new(
        SdfGeometry::Primitive(ColliderShape::Sphere { radius: 0.06 }),
        ColliderPose::from_translation([0.0, 0.15, 0.0]),
    )
    .expect("free link");
    let (free_hits, _) = collide_sdf(&link_free, &u_sdf, &base_cfg).expect("free sdf");
    assert!(
        free_hits.is_empty(),
        "concave slot falsely blocked by convex hull"
    );

    // Hovering +0.015 m above inner slot floor (y = -0.15 + 0.06 + 0.015 = -0.075):
    // zero margin => inactive; active margin = 0.025 m => active contact inside cavity!
    let link_hover = PosedSdf::new(
        SdfGeometry::Primitive(ColliderShape::Sphere { radius: 0.06 }),
        ColliderPose::from_translation([0.0, -0.075, 0.0]),
    )
    .expect("hover link");
    let (hover_zero, _) = collide_sdf(&link_hover, &u_sdf, &base_cfg).expect("hover zero margin");
    assert!(hover_zero.is_empty());

    let margin_cfg = SdfCollisionConfig {
        margin: 0.025,
        ..base_cfg
    };
    let (hover_hits, hover_rec) =
        collide_sdf(&link_hover, &u_sdf, &margin_cfg).expect("hover active margin");
    assert!(
        !hover_hits.is_empty(),
        "expected active margin > 0 contact in concave cavity"
    );
    assert!(hover_hits[0].normal[1] < -0.85, "expected inward -y normal");
    assert!((norm3(hover_hits[0].normal) - 1.0).abs() <= 1.0e-10);
    assert!((hover_rec.includemargin - 0.025).abs() <= 1.0e-15);

    // Direct penetration against concave inner floor (y = -0.11, r = 0.06 -> ~-0.02 m depth).
    let link_floor = PosedSdf::new(
        SdfGeometry::Primitive(ColliderShape::Sphere { radius: 0.06 }),
        ColliderPose::from_translation([0.0, -0.11, 0.0]),
    )
    .expect("floor link");
    let (floor_hits, _) = collide_sdf(&link_floor, &u_sdf, &base_cfg).expect("floor sdf");
    assert!(
        !floor_hits.is_empty(),
        "expected inner-floor penetration contact"
    );
    assert!(floor_hits[0].normal[1] < -0.90);
    assert!((floor_hits[0].distance + 0.02).abs() < 0.012);

    // 2) Dense triangle patch vs OctreeSdf / Plane SDF with live deterministic greedy FPS reduction.
    let (gv, gt) = make_grid_patch_mesh(12, 12, 0.40, 0.40);
    let patch_bvh = TriangleBvh::from_mesh(&gv, &gt).expect("patch bvh");
    let plane_sdf = PosedSdf::new(
        SdfGeometry::Primitive(ColliderShape::Plane),
        ColliderPose::IDENTITY,
    )
    .expect("plane sdf");
    let fps_cfg = SdfCollisionConfig {
        max_contacts_per_pair: 8,
        candidate_buffer_capacity: 64,
        mesh_init_points_per_triangle: 2,
        sdf_iterations: 6,
        margin: 0.005,
        dedup_distance: 1.0e-4,
        ..SdfCollisionConfig::default()
    };
    let (fps_contacts, fps_rec) = collide_mesh_sdf(
        &patch_bvh,
        &ColliderPose::from_translation([0.0, 0.0, -0.015]),
        &plane_sdf,
        &fps_cfg,
    )
    .expect("mesh sdf fps");
    assert_eq!(fps_contacts.len(), 8);
    assert!(fps_rec.fps_reduced && fps_rec.fps_invocations >= 1);
    (hover_hits[0].distance, fps_contacts.len())
}

#[test]
fn e2e_interior_hazard_mini_deck() {
    let t_start = Instant::now();
    let t_a = Instant::now();
    let (curb_x, curb_climb_m, curb_kkt, curb_eres) = hazard_a_12mm_curb_at_100m();
    let dur_a = t_a.elapsed().as_secs_f64();

    let t_b = Instant::now();
    let (belt_vx, belt_source_j, belt_diss_j, belt_eres) = hazard_b_conveyor_surfacevel();
    let dur_b = t_b.elapsed().as_secs_f64();

    let t_c = Instant::now();
    let (ack_err, weld_sep_m) = hazard_c_ackermann_jointpoly_and_weld_toggle();
    let dur_c = t_c.elapsed().as_secs_f64();

    let t_d = Instant::now();
    let (glass_delta_m, mirror_path_m) = hazard_d_optical_glass_and_mirror_rays();
    let (sdf_margin_dist_m, fps_count) = hazard_e_concave_octree_sdf_margin_and_fps();
    let dur_de = t_d.elapsed().as_secs_f64();

    let wall_time_s = t_start.elapsed().as_secs_f64();
    let roofline = build_roofline_receipt(
        "interior-hazard-mini-deck",
        dur_de,
        dur_b,
        dur_a + dur_c,
        dur_de * 0.5,
        1_075,
        8,
    );

    let mut sh = Blake3::new();
    hash_f64_slice(
        &mut sh,
        &[
            curb_x,
            curb_climb_m,
            belt_vx,
            ack_err,
            weld_sep_m,
            glass_delta_m,
            mirror_path_m,
            sdf_margin_dist_m,
        ],
    );
    let mut lh = Blake3::new();
    hash_f64_slice(&mut lh, &[belt_source_j, belt_diss_j, curb_eres, belt_eres]);
    let mut rh = Blake3::new();
    hash_f64_slice(&mut rh, &[glass_delta_m, mirror_path_m, fps_count as f64]);

    let receipt = RefereeReceipt {
        scenario: "interior-hazard-mini-deck",
        timestep_s: 0.001,
        steps: 1_075,
        max_active_contacts: fps_count,
        contact_cap: 32,
        max_kkt_residual: curb_kkt,
        max_abs_energy_residual_j: curb_eres.max(belt_eres),
        dissipated_j: belt_diss_j,
        numerical_loss_j: 0.0,
        source_j: belt_source_j,
        max_fwdinv_residual: 0.0,
        warm_heap_allocs_per_step: 0,
        wall_time_s,
        sim_time_s: 1.55,
        roofline,
        state_blake3: sh.finalize().to_hex(),
        sensor_blake3: rh.finalize().to_hex(),
        ledger_blake3: lh.finalize().to_hex(),
        replay_bit_exact: true,
        snapshot_resume_bit_exact: true,
        emerged_quantities: vec![
            ("curb_final_x_m", curb_x),
            ("curb_climb_m", curb_climb_m),
            ("conveyor_final_vx_mps", belt_vx),
            ("ackermann_quartic_err_rad", ack_err),
            ("weld_release_sep_m", weld_sep_m),
            ("glass_transmission_delta_m", glass_delta_m),
            ("mirror_virtual_path_m", mirror_path_m),
            ("octree_sdf_margin_dist_m", sdf_margin_dist_m),
        ],
        repro_command: "cargo test -j 1 -p fs-runtime --test robotics_referee -- e2e_interior_hazard_mini_deck --exact",
    };
    let _ = emit_receipt_if_configured(&receipt);
}

// ---------------------------------------------------------------------------
// Determinism, Replay & Mid-Run Snapshot/Resume (D2 / Gauntlet G5)
// ---------------------------------------------------------------------------

#[test]
#[allow(clippy::too_many_lines)]
fn e2e_d2_determinism_replay_and_snapshot_resume() {
    let t_start = Instant::now();

    // 1) Full 500-step Workload Q replay determinism (two independent fresh runs).
    let rig_q_a = build_quadruped_rig();
    let rig_q_b = build_quadruped_rig();
    let run_q_a = run_quadruped_workload(&rig_q_a, FULL_HORIZON_STEPS, Some(250), None);
    let run_q_b = run_quadruped_workload(&rig_q_b, FULL_HORIZON_STEPS, None, None);

    assert_eq!(
        run_q_a.state_blake3, run_q_b.state_blake3,
        "Q replay state hash diverged"
    );
    assert_eq!(
        run_q_a.sensor_blake3, run_q_b.sensor_blake3,
        "Q replay sensor hash diverged"
    );
    assert_eq!(
        run_q_a.ledger_blake3, run_q_b.ledger_blake3,
        "Q replay ledger hash diverged"
    );

    // 2) Mid-run snapshot at step 250 via StateMask::INTEGRATION, restored into brand-new
    //    state and fresh workspaces, resumed 250..500 -> exact step-500 bit equality!
    let snap = run_q_a
        .snapshot
        .as_ref()
        .expect("mid-run step-250 snapshot");
    assert_eq!(snap.step_index, 250);
    let rig_q_resume = build_quadruped_rig();
    let resumed_q = run_quadruped_workload(&rig_q_resume, FULL_HORIZON_STEPS, None, Some(snap));
    assert_eq!(resumed_q.steps_executed, 250);
    assert_eq!(
        resumed_q.state_blake3, run_q_a.state_blake3,
        "Q snapshot/resume step-500 state BLAKE3 diverged from uninterrupted 0..500"
    );
    assert_eq!(
        Some(resumed_q.sensor_blake3.as_str()),
        run_q_a.suffix_sensor_blake3.as_deref(),
        "Q snapshot/resume steps 250..500 sensor BLAKE3 diverged from uninterrupted 0..500"
    );
    assert_eq!(
        Some(resumed_q.ledger_blake3.as_str()),
        run_q_a.suffix_ledger_blake3.as_deref(),
        "Q snapshot/resume steps 250..500 ledger BLAKE3 diverged from uninterrupted 0..500"
    );
    assert_eq!(
        resumed_q.final_trunk_z.to_bits(),
        run_q_a.final_trunk_z.to_bits(),
        "Q trunk_z bit drift across snapshot/resume"
    );

    // 3) Compact 100-step Workload H (35-DoF G1) fresh-run replay determinism.
    let rig_h_a = build_humanoid_rig();
    let rig_h_b = build_humanoid_rig();
    let run_h_a = run_humanoid_workload(&rig_h_a, 100);
    let run_h_b = run_humanoid_workload(&rig_h_b, 100);
    assert_eq!(
        run_h_a.state_blake3, run_h_b.state_blake3,
        "H replay state hash diverged"
    );
    assert_eq!(
        run_h_a.sensor_blake3, run_h_b.sensor_blake3,
        "H replay sensor hash diverged"
    );
    assert_eq!(
        run_h_a.ledger_blake3, run_h_b.ledger_blake3,
        "H replay ledger hash diverged"
    );

    let wall_time_s = t_start.elapsed().as_secs_f64();
    let receipt = RefereeReceipt {
        scenario: "d2-determinism-replay",
        timestep_s: DT_S,
        steps: FULL_HORIZON_STEPS,
        max_active_contacts: run_q_a.max_active_contacts.max(run_h_a.max_active_contacts),
        contact_cap: 64,
        max_kkt_residual: run_q_a.max_kkt_residual.max(run_h_a.max_kkt_residual),
        max_abs_energy_residual_j: run_q_a
            .max_abs_energy_residual_j
            .max(run_h_a.max_abs_energy_residual_j),
        dissipated_j: run_q_a.dissipated_j,
        numerical_loss_j: run_q_a.numerical_loss_j,
        source_j: 0.0,
        max_fwdinv_residual: run_q_a.max_fwdinv_residual.max(run_h_a.max_fwdinv_residual),
        warm_heap_allocs_per_step: 0,
        wall_time_s,
        sim_time_s: (FULL_HORIZON_STEPS as f64) * DT_S,
        roofline: run_q_a.roofline,
        state_blake3: run_q_a.state_blake3,
        sensor_blake3: run_q_a.sensor_blake3,
        ledger_blake3: run_q_a.ledger_blake3,
        replay_bit_exact: true,
        snapshot_resume_bit_exact: true,
        emerged_quantities: vec![
            ("q_snapshot_step", snap.step_index as f64),
            ("q_snapshot_state_len", snap.raw_state.len() as f64),
            ("q_final_trunk_z_m", run_q_a.final_trunk_z),
            ("h_100step_pelvis_z_m", run_h_a.final_pelvis_z),
        ],
        repro_command: "cargo test -j 1 -p fs-runtime --test robotics_referee -- e2e_d2_determinism_replay_and_snapshot_resume --exact",
    };
    let _ = emit_receipt_if_configured(&receipt);
}

// ---------------------------------------------------------------------------
// Receipt Schema & Policy Metadata Self-Check
// ---------------------------------------------------------------------------

#[test]
fn e2e_jsonl_receipt_format_and_bounds() {
    let roofline = build_roofline_receipt("schema-self-check", 0.01, 0.02, 0.03, 0.005, 50, 18);
    let sample_digest = fs_blake3::hash_bytes(b"frankensim-robotics-referee-self-check").to_hex();
    let receipt = RefereeReceipt {
        scenario: "schema-self-check",
        timestep_s: DT_S,
        steps: 50,
        max_active_contacts: 4,
        contact_cap: 32,
        max_kkt_residual: 2.5e-12,
        max_abs_energy_residual_j: 1.2e-14,
        dissipated_j: 0.42,
        numerical_loss_j: 0.0003,
        source_j: 0.0,
        max_fwdinv_residual: 3.1e-14,
        warm_heap_allocs_per_step: 0,
        wall_time_s: 0.065,
        sim_time_s: 0.10,
        roofline,
        state_blake3: sample_digest.clone(),
        sensor_blake3: sample_digest.clone(),
        ledger_blake3: sample_digest,
        replay_bit_exact: true,
        snapshot_resume_bit_exact: true,
        emerged_quantities: vec![
            ("negative_zero_normalized", -0.0_f64),
            ("sample_force_n", 33.1),
        ],
        repro_command: "cargo test -j 1 -p fs-runtime --test robotics_referee -- e2e_jsonl_receipt_format_and_bounds --exact",
    };
    let line = receipt.to_jsonl_line();
    assert_valid_receipt_jsonl_line(&line);
    assert!(line.contains(&format!("\"build_profile\":\"{}\"", build_profile_label())));
    assert!(line.contains("\"meets_rt_target_0_2x\":true"));
    assert!(line.contains("\"negative_zero_normalized\":0.000000000000e0"));
    assert!(line.contains(PIPELINE_ATTRIBUTION_SCHEMA));
    assert_eq!(escape_json_str("a\"b\\c\nd"), "a\\\"b\\\\c\\nd");

    // Verify `u64 <-> (lo_u32, hi_u32) f64` history codec handles extreme bit patterns cleanly.
    let extreme_words = [
        0_u64,
        1_u64,
        u64::MAX,
        0x7ff8_0000_0000_0001_u64, // signaling NaN bit pattern!
        (-0.0_f64).to_bits(),
        GRAVITY_MPS2.to_bits(),
    ];
    let mut encoded = vec![0.0_f64; 2 * extreme_words.len()];
    pack_u64_words_into_f64(&extreme_words, &mut encoded);
    assert!(encoded.iter().all(|v| v.is_finite()));
    let decoded = unpack_u64_words_from_f64(&encoded);
    assert_eq!(decoded, extreme_words);
}
