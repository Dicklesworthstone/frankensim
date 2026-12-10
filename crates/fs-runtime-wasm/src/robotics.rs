//! Browser / Node `wasm-bindgen` surface over [`fs_runtime::robotics_import::LoadedRoboticsScene`]
//! (opt-in feature `robotics`).
//!
//! Exposes MJCF/URDF/`.mjz` robot loading, actuator-controlled stepping,
//! real-time [`StepControl`] frame pacing, `O(1)` [`SimHistory`] timeline
//! scrubbing with branch-on-resume, full checkpoints, flat link pose & sensor
//! buffers, spherical-grid depth-camera rendering, signed geom/body distance
//! queries, and canonical JSON [`DebugScene`] overlays for Three.js / WebGL hosts.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use core::fmt::Write as _;

use fs_ga::Se3;
use fs_mbd::articulated::{BaseState, forward_kinematics};
use fs_mbd_material::RobotImportOptions;
use fs_runtime::RuntimeRefusal;
use fs_runtime::robotics_import::{
    LoadedRoboticsScene, RoboticsImportOptions, RoboticsSceneCheckpoint, ZipReadLimits,
};
use fs_runtime::robotics_world::{
    DebugCategory, DebugOverlayOptions, DebugPrimitive, DebugPrimitiveKind, DebugScene, SimHistory,
    StepControl,
};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

use crate::push_json_str;

/// Default byte budget for the built-in `O(1)` interactive [`SimHistory`] ring (`4 MiB`).
const DEFAULT_WASM_HISTORY_BYTES: usize = 4 * 1024 * 1024;
/// Default minimum ring capacity so small models still retain ample scrub history.
const MIN_WASM_HISTORY_FRAMES: usize = 64;

fn robotics_err(code: &'static str, stage: &'static str, detail: impl Into<String>) -> String {
    RuntimeRefusal::new(code, stage, detail).to_json()
}

/// Reusable in-memory save of one [`WasmRoboticsScene`], including world state
/// and stateful actuator activations.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub struct WasmRoboticsCheckpoint {
    inner: RoboticsSceneCheckpoint,
    steps: u64,
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl WasmRoboticsCheckpoint {
    /// Captured simulation clock `[s]`.
    #[must_use]
    pub fn time_s(&self) -> f64 {
        self.inner.time_s()
    }

    /// Captured accepted step count.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.steps
    }
}

/// Browser / Node wrapper around [`LoadedRoboticsScene`] with integrated
/// [`StepControl`] pacing, `O(1)` [`SimHistory`] scrubbing, and [`DebugScene`]
/// JSON overlay export.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub struct WasmRoboticsScene {
    scene: LoadedRoboticsScene,
    pacer: StepControl,
    history: SimHistory,
    debug_scene: DebugScene,
    snap_buf: Vec<f64>,
    sensor_buf: Vec<f64>,
    steps: u64,
}

impl WasmRoboticsScene {
    fn from_loaded(scene: LoadedRoboticsScene) -> Result<Self, String> {
        let pacer = StepControl::new(scene.default_dt_s)
            .map_err(|e| robotics_err("invalid-timestep", "load", e.to_string()))?;
        let slen = scene.scene_state_vector_len().max(1);
        let mut history = SimHistory::with_byte_budget(slen, DEFAULT_WASM_HISTORY_BYTES)
            .or_else(|_| SimHistory::with_capacity(slen, MIN_WASM_HISTORY_FRAMES))
            .map_err(|e| robotics_err("history-init-failed", "load", e.to_string()))?;
        let mut snap_buf = vec![0.0_f64; scene.scene_state_vector_len()];
        if !snap_buf.is_empty() {
            scene
                .pack_scene_state_vector_into(&mut snap_buf)
                .map_err(|e| robotics_err("history-pack-failed", "load", e.to_string()))?;
            history
                .push(scene.world.time_s(), &snap_buf)
                .map_err(|e| robotics_err("history-push-failed", "load", e.to_string()))?;
        }
        let sensor_dim = scene.sensor_bank.total_dim;
        Ok(Self {
            scene,
            pacer,
            history,
            debug_scene: DebugScene::default(),
            snap_buf,
            sensor_buf: vec![0.0_f64; sensor_dim],
            steps: 0,
        })
    }

    fn record_current_history_frame(&mut self) -> Result<(), String> {
        if self.snap_buf.is_empty() {
            return Ok(());
        }
        self.scene
            .pack_scene_state_vector_into(&mut self.snap_buf)
            .map_err(|e| robotics_err("history-pack-failed", "step", e.to_string()))?;
        self.history
            .push(self.scene.world.time_s(), &self.snap_buf)
            .map_err(|e| robotics_err("history-push-failed", "step", e.to_string()))
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl WasmRoboticsScene {
    /// Parse and materialize an MJCF XML string into a live robotics scene.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = fromMjcf))]
    pub fn from_mjcf(xml: &str) -> Result<Self, String> {
        let scene = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .map_err(|e| robotics_err("mjcf-load-failed", "load", e.to_string()))?;
        Self::from_loaded(scene)
    }

    /// Parse and materialize a URDF XML string into a live robotics scene.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = fromUrdf))]
    pub fn from_urdf(xml: &str) -> Result<Self, String> {
        let scene = LoadedRoboticsScene::from_urdf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .map_err(|e| robotics_err("urdf-load-failed", "load", e.to_string()))?;
        Self::from_loaded(scene)
    }

    /// Load a self-contained `.mjz` (STORED ZIP) robot archive into a live scene.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = fromMjz))]
    pub fn from_mjz(archive_bytes: &[u8], archive_stem: &str) -> Result<Self, String> {
        let stem = if archive_stem.is_empty() {
            None
        } else {
            Some(archive_stem)
        };
        let scene = LoadedRoboticsScene::from_mjz_bytes(
            archive_bytes,
            stem,
            ZipReadLimits::default(),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .map_err(|e| robotics_err("mjz-load-failed", "load", e.to_string()))?;
        Self::from_loaded(scene)
    }

    /// Generalized position dimension (`nq`).
    #[must_use]
    pub fn nq(&self) -> usize {
        self.scene.world.qpos().len()
    }

    /// Generalized velocity / DOF dimension (`nv`).
    #[must_use]
    pub fn nv(&self) -> usize {
        self.scene.world.qvel().len()
    }

    /// Actuator control vector dimension (`nu`).
    #[must_use]
    pub fn nu(&self) -> usize {
        self.scene.actuators.len()
    }

    /// Surviving articulated link count.
    #[must_use]
    pub fn nlinks(&self) -> usize {
        self.scene.world.model().link_count()
    }

    /// Total flattened scalar sensor output dimension.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = sensorDim))]
    #[must_use]
    pub fn sensor_dim(&self) -> usize {
        self.sensor_buf.len()
    }

    /// Default substep duration `[s]` from MJCF `<option timestep=.../>`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = defaultDtS))]
    #[must_use]
    pub fn default_dt_s(&self) -> f64 {
        self.scene.default_dt_s
    }

    /// Current simulation clock `[s]`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = timeS))]
    #[must_use]
    pub fn time_s(&self) -> f64 {
        self.scene.world.time_s()
    }

    /// Total accepted physics steps executed on this scene.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Canonical JSON descriptor of dimensions and named geoms, cameras, sites,
    /// links, joints, and keyframes.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = sceneSummaryJson))]
    #[must_use]
    pub fn scene_summary_json(&self) -> String {
        let mut out = String::with_capacity(512);
        let _ = write!(
            out,
            "{{\"nq\":{},\"nv\":{},\"nu\":{},\"nlinks\":{},\"sensor_dim\":{},\"default_dt_s\":",
            self.nq(),
            self.nv(),
            self.nu(),
            self.nlinks(),
            self.sensor_dim()
        );
        push_json_f64(&mut out, self.default_dt_s());
        out.push_str(",\"geoms\":");
        push_json_str_list(&mut out, self.scene.geom_id_by_name.keys().map(String::as_str));
        out.push_str(",\"cameras\":");
        push_json_str_list(
            &mut out,
            self.scene.camera_index_by_name.keys().map(String::as_str),
        );
        out.push_str(",\"sites\":");
        push_json_str_list(
            &mut out,
            self.scene.site_index_by_name.keys().map(String::as_str),
        );
        out.push_str(",\"links\":");
        push_json_str_list(
            &mut out,
            self.scene.link_index_by_name.keys().map(String::as_str),
        );
        out.push_str(",\"joints\":");
        push_json_str_list(
            &mut out,
            self.scene.joint_link_by_name.keys().map(String::as_str),
        );
        out.push_str(",\"keyframes\":");
        push_json_str_list(
            &mut out,
            self.scene.keyframes.iter().filter_map(|k| k.name.as_deref()),
        );
        out.push('}');
        out
    }

    /// Advance the scene by explicit `dt_s` under actuator control vector `ctrl`,
    /// recording the resulting state into the built-in scrub history ring.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = stepCtrl))]
    pub fn step_ctrl(&mut self, dt_s: f64, ctrl: &[f64]) -> Result<u64, String> {
        self.scene
            .step_ctrl(dt_s, ctrl)
            .map_err(|e| robotics_err("step-failed", "step", e.to_string()))?;
        self.steps = self.steps.saturating_add(1);
        self.record_current_history_frame()?;
        Ok(self.steps)
    }

    /// Advance the scene by its MJCF `<option timestep=.../>` under `ctrl`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = stepCtrlDefault))]
    pub fn step_ctrl_default(&mut self, ctrl: &[f64]) -> Result<u64, String> {
        let dt = self.scene.default_dt_s;
        self.step_ctrl(dt, ctrl)
    }

    /// Execute one wall-clock-paced interactive render frame using [`StepControl`]
    /// and record every executed step into [`SimHistory`]. Returns the number of
    /// physics substeps executed during this frame.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = stepInteractiveFrame))]
    pub fn step_interactive_frame(&mut self, wall_dt_s: f64, ctrl: &[f64]) -> Result<usize, String> {
        let has_hist = !self.snap_buf.is_empty();
        let report = self
            .scene
            .step_interactive_frame_ctrl(
                wall_dt_s,
                &mut self.pacer,
                ctrl,
                None,
                if has_hist {
                    Some(&mut self.history)
                } else {
                    None
                },
            )
            .map_err(|e| robotics_err("interactive-step-failed", "step", e.to_string()))?;
        self.steps = self.steps.saturating_add(report.steps_executed as u64);
        Ok(report.steps_executed)
    }

    /// Pause or resume continuous interactive pacing.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setPaused))]
    pub fn set_paused(&mut self, paused: bool) {
        if paused {
            self.pacer.pause();
        } else {
            self.pacer.resume();
        }
    }

    /// Whether continuous interactive pacing is paused.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = isPaused))]
    #[must_use]
    pub fn is_paused(&self) -> bool {
        self.pacer.is_paused()
    }

    /// Queue `count` explicit single steps while paused.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = requestSingleStep))]
    pub fn request_single_step(&mut self, count: usize) {
        self.pacer.request_single_steps(count);
    }

    /// Update the real-time playback speed scale (`> 0`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setSpeedScale))]
    pub fn set_speed_scale(&mut self, speed_scale: f64) -> Result<(), String> {
        let paused = self.pacer.is_paused();
        let mut next = StepControl::new(self.pacer.sim_dt_s())
            .and_then(|p| p.with_max_wall_dt(self.pacer.max_wall_dt_s()))
            .and_then(|p| p.with_speed_scale(speed_scale))
            .map_err(|e| robotics_err("invalid-speed-scale", "control", e.to_string()))?
            .with_max_steps_per_frame(self.pacer.max_steps_per_frame());
        if paused {
            next.pause();
        }
        self.pacer = next;
        Ok(())
    }

    /// Number of valid timeline snapshots currently stored in history.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = historyLen))]
    #[must_use]
    pub fn history_len(&self) -> usize {
        self.history.len()
    }

    /// Current logical timeline cursor (`0` = oldest, `historyLen() - 1` = tip).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = historyCursor))]
    #[must_use]
    pub fn history_cursor(&self) -> usize {
        self.history.cursor()
    }

    /// Scrub the live scene to logical history index `logical_idx` and pause pacing.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = scrubHistoryTo))]
    pub fn scrub_history_to(&mut self, logical_idx: usize) -> Result<bool, String> {
        if self.snap_buf.is_empty() {
            return Ok(false);
        }
        self.scene
            .scrub_history_to(&mut self.history, logical_idx, Some(&mut self.pacer))
            .map_err(|e| robotics_err("history-scrub-failed", "history", e.to_string()))
    }

    /// Scrub the live scene by signed offset `delta` frames and pause pacing.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = scrubHistoryBy))]
    pub fn scrub_history_by(&mut self, delta: isize) -> Result<bool, String> {
        if self.snap_buf.is_empty() {
            return Ok(false);
        }
        self.scene
            .scrub_history_by(&mut self.history, delta, Some(&mut self.pacer))
            .map_err(|e| robotics_err("history-scrub-failed", "history", e.to_string()))
    }

    /// Copy current generalized positions `qpos` into a flat `Vec<f64>` (`Float64Array`).
    #[must_use]
    pub fn qpos(&self) -> Vec<f64> {
        self.scene.world.qpos().to_vec()
    }

    /// Copy current generalized velocities `qvel` into a flat `Vec<f64>` (`Float64Array`).
    #[must_use]
    pub fn qvel(&self) -> Vec<f64> {
        self.scene.world.qvel().to_vec()
    }

    /// Copy packed stateful actuator activations into a flat `Vec<f64>`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = actuatorActivations))]
    #[must_use]
    pub fn actuator_activations(&self) -> Vec<f64> {
        self.scene.actuator_activations()
    }

    /// Compute current world-frame poses for every articulated link as a flat
    /// `7 * nlinks()` vector `[px, py, pz, qw, qx, qy, qz, ...]`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = linkPosesFlat))]
    pub fn link_poses_flat(&self) -> Result<Vec<f64>, String> {
        let fk = forward_kinematics(
            self.scene.world.model(),
            BaseState::stationary(Se3::identity()),
            self.scene.world.qpos(),
            self.scene.world.qvel(),
        )
        .map_err(|e| robotics_err("fk-failed", "kinematics", e.to_string()))?;
        let mut out = Vec::with_capacity(fk.world_from_link.len() * 7);
        for pose in &fk.world_from_link {
            let t = pose.translation();
            let q = *pose.rotation().as_quat();
            out.extend_from_slice(&[t.x, t.y, t.z, q.w, q.x, q.y, q.z]);
        }
        Ok(out)
    }

    /// Evaluate all declared MJCF sensors into a flat `Vec<f64>` (`Float64Array`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = evaluateSensors))]
    pub fn evaluate_sensors(&mut self) -> Result<Vec<f64>, String> {
        self.scene
            .evaluate_sensors(&mut self.sensor_buf)
            .map_err(|e| robotics_err("sensor-eval-failed", "sensors", e.to_string()))?;
        Ok(self.sensor_buf.clone())
    }

    /// Reset world state and actuator activations to admissible neutral `(t = 0, qpos0, qvel = 0)`
    /// and reset scrub history to the neutral initial frame.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = resetToNeutral))]
    pub fn reset_to_neutral(&mut self) -> Result<(), String> {
        self.scene
            .reset_to_neutral()
            .map_err(|e| robotics_err("reset-failed", "reset", e.to_string()))?;
        self.steps = 0;
        self.history.clear();
        self.record_current_history_frame()
    }

    /// Reset world state and actuator activations to named MJCF `<keyframe>`
    /// and reset scrub history to that keyframe.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = resetToKeyframe))]
    pub fn reset_to_keyframe(&mut self, name: &str) -> Result<(), String> {
        self.scene
            .reset_to_keyframe(name)
            .map_err(|e| robotics_err("keyframe-reset-failed", "reset", e.to_string()))?;
        self.history.clear();
        self.record_current_history_frame()
    }

    /// Capture a full rollback checkpoint (world state + actuator activations).
    #[must_use]
    pub fn checkpoint(&self) -> WasmRoboticsCheckpoint {
        WasmRoboticsCheckpoint {
            inner: self.scene.checkpoint_full(),
            steps: self.steps,
        }
    }

    /// Restore a previously captured [`WasmRoboticsCheckpoint`].
    pub fn restore(&mut self, checkpoint: &WasmRoboticsCheckpoint) -> Result<(), String> {
        self.scene
            .restore_full(&checkpoint.inner)
            .map_err(|e| robotics_err("checkpoint-restore-failed", "restore", e.to_string()))?;
        self.steps = checkpoint.steps;
        Ok(())
    }

    /// Render a row-major `width × height` optical-axis depth image `[m]` (`-1.0` on miss)
    /// from named MJCF `<camera>` using spherical-grid multi-ray casting.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = renderDepthCamera))]
    pub fn render_depth_camera(
        &mut self,
        camera_name: &str,
        width: u32,
        height: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
    ) -> Result<Vec<f64>, String> {
        self.scene
            .render_depth_camera(camera_name, width, height, cutoff_m, exclude_camera_body)
            .map_err(|e| robotics_err("depth-camera-failed", "perception", e.to_string()))
    }

    /// Signed geometric surface distance `[m]` between two named geoms (`distmax` cutoff).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = geomDistance))]
    pub fn geom_distance(
        &mut self,
        geom_a: &str,
        geom_b: &str,
        distmax: f64,
    ) -> Result<f64, String> {
        let out = self
            .scene
            .geom_distance_by_name(geom_a, geom_b, distmax)
            .map_err(|e| robotics_err("geom-distance-failed", "query", e.to_string()))?;
        Ok(out.distance_m)
    }

    /// Minimum signed geometric surface distance `[m]` between two named bodies (`"world"` or link name).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = bodyDistance))]
    pub fn body_distance(
        &mut self,
        body_a: &str,
        body_b: &str,
        distmax: f64,
    ) -> Result<f64, String> {
        let out = self
            .scene
            .body_distance(body_a, body_b, distmax)
            .map_err(|e| robotics_err("body-distance-failed", "query", e.to_string()))?;
        Ok(out.distance_m)
    }

    /// Populate and export a canonical JSON array of [`DebugPrimitive`] overlays
    /// (contact discs/arrows/friction cones, inertia boxes, tendons, camera frustums)
    /// ready for WebGL / Three.js / Canvas rendering.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = debugSceneJson))]
    pub fn debug_scene_json(
        &mut self,
        show_contacts: bool,
        show_inertia_boxes: bool,
        show_tendons: bool,
        show_cameras: bool,
    ) -> Result<String, String> {
        let opts = DebugOverlayOptions {
            show_contacts,
            show_inertia_boxes,
            show_tendons,
            show_cameras,
            ..DebugOverlayOptions::default()
        };
        self.scene
            .populate_debug_scene(&mut self.debug_scene, &opts)
            .map_err(|e| robotics_err("debug-scene-failed", "viz", e.to_string()))?;
        Ok(serialize_debug_scene_json(&self.debug_scene))
    }
}

fn push_json_f64(out: &mut String, v: f64) {
    if v.is_finite() {
        let clean = if v == 0.0 { 0.0 } else { v };
        let _ = write!(out, "{clean}");
    } else {
        out.push_str("null");
    }
}

fn push_json_vec3(out: &mut String, v: [f64; 3]) {
    out.push('[');
    push_json_f64(out, v[0]);
    out.push(',');
    push_json_f64(out, v[1]);
    out.push(',');
    push_json_f64(out, v[2]);
    out.push(']');
}

fn push_json_str_list<'a>(out: &mut String, iter: impl Iterator<Item = &'a str>) {
    out.push('[');
    for (i, item) in iter.enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_str(out, item);
    }
    out.push(']');
}

fn debug_category_str(cat: DebugCategory) -> &'static str {
    match cat {
        DebugCategory::Contact => "contact",
        DebugCategory::Inertia => "inertia",
        DebugCategory::Island => "island",
        DebugCategory::JointLimit => "joint_limit",
        DebugCategory::Tendon => "tendon",
        DebugCategory::Tactile => "tactile",
        DebugCategory::CameraFrustum => "camera_frustum",
        DebugCategory::SolidStress => "solid_stress",
    }
}

fn serialize_debug_primitive(out: &mut String, p: &DebugPrimitive) {
    out.push_str("{\"category\":");
    push_json_str(out, debug_category_str(p.category));
    if let Some(id) = p.object_id {
        let _ = write!(out, ",\"object_id\":{id}");
    }
    out.push_str(",\"rgba\":[");
    push_json_f64(out, f64::from(p.color[0]));
    out.push(',');
    push_json_f64(out, f64::from(p.color[1]));
    out.push(',');
    push_json_f64(out, f64::from(p.color[2]));
    out.push(',');
    push_json_f64(out, f64::from(p.color[3]));
    out.push_str("],\"kind\":");
    match p.kind {
        DebugPrimitiveKind::Sphere { center, radius } => {
            out.push_str("\"sphere\",\"center\":");
            push_json_vec3(out, center);
            out.push_str(",\"radius\":");
            push_json_f64(out, radius);
        }
        DebugPrimitiveKind::Box {
            center,
            axes,
            half_extents,
        } => {
            out.push_str("\"box\",\"center\":");
            push_json_vec3(out, center);
            out.push_str(",\"axes\":[");
            push_json_vec3(out, axes[0]);
            out.push(',');
            push_json_vec3(out, axes[1]);
            out.push(',');
            push_json_vec3(out, axes[2]);
            out.push_str("],\"half_extents\":");
            push_json_vec3(out, half_extents);
        }
        DebugPrimitiveKind::Capsule { start, end, radius } => {
            out.push_str("\"capsule\",\"start\":");
            push_json_vec3(out, start);
            out.push_str(",\"end\":");
            push_json_vec3(out, end);
            out.push_str(",\"radius\":");
            push_json_f64(out, radius);
        }
        DebugPrimitiveKind::Arrow {
            origin,
            tip,
            radius,
        } => {
            out.push_str("\"arrow\",\"origin\":");
            push_json_vec3(out, origin);
            out.push_str(",\"tip\":");
            push_json_vec3(out, tip);
            out.push_str(",\"radius\":");
            push_json_f64(out, radius);
        }
        DebugPrimitiveKind::Disc {
            center,
            normal,
            radius,
        } => {
            out.push_str("\"disc\",\"center\":");
            push_json_vec3(out, center);
            out.push_str(",\"normal\":");
            push_json_vec3(out, normal);
            out.push_str(",\"radius\":");
            push_json_f64(out, radius);
        }
        DebugPrimitiveKind::Line { start, end } => {
            out.push_str("\"line\",\"start\":");
            push_json_vec3(out, start);
            out.push_str(",\"end\":");
            push_json_vec3(out, end);
        }
        DebugPrimitiveKind::FrictionCone3d {
            apex,
            normal,
            height,
            base_radius,
        } => {
            out.push_str("\"friction_cone\",\"apex\":");
            push_json_vec3(out, apex);
            out.push_str(",\"normal\":");
            push_json_vec3(out, normal);
            out.push_str(",\"height\":");
            push_json_f64(out, height);
            out.push_str(",\"base_radius\":");
            push_json_f64(out, base_radius);
        }
        DebugPrimitiveKind::StressTriangle {
            vertices,
            normalized_stress,
        } => {
            out.push_str("\"stress_triangle\",\"vertices\":[");
            push_json_vec3(out, vertices[0]);
            out.push(',');
            push_json_vec3(out, vertices[1]);
            out.push(',');
            push_json_vec3(out, vertices[2]);
            out.push_str("],\"normalized_stress\":");
            push_json_f64(out, normalized_stress);
        }
    }
    out.push('}');
}

fn serialize_debug_scene_json(scene: &DebugScene) -> String {
    let mut out = String::with_capacity(scene.primitives().len() * 128 + 32);
    out.push('[');
    for (i, prim) in scene.primitives().iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        serialize_debug_primitive(&mut out, prim);
    }
    out.push(']');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const PENDULUM_MJCF: &str = r#"
<mujoco model="wasm_pendulum">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" pos="0 0 0"/>
    <camera name="front_cam" pos="0 -1.5 0.6" quat="0.70710678 0.70710678 0 0" fovy="0.8"/>
    <body name="arm" pos="0 0 1.0">
      <joint name="hinge" type="hinge" axis="0 1 0" damping="0.1"/>
      <inertial pos="0 0 -0.25" mass="1.0" diaginertia="0.02 0.02 0.01"/>
      <geom name="bob" type="sphere" pos="0 0 -0.5" size="0.08"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="drive" joint="hinge" gear="1.0"/>
  </actuator>
  <sensor>
    <jointpos name="q_sense" joint="hinge"/>
    <jointvel name="v_sense" joint="hinge"/>
  </sensor>
  <keyframe>
    <key name="tilted" time="0.0" qpos="0.5" qvel="0.0"/>
  </keyframe>
</mujoco>
"#;

    #[test]
    fn wasm_robotics_scene_mjcf_interactive_scrub_checkpoint_perception_and_debug_json() {
        let mut rt = WasmRoboticsScene::from_mjcf(PENDULUM_MJCF).expect("load MJCF");
        assert_eq!(rt.nq(), 1);
        assert_eq!(rt.nv(), 1);
        assert_eq!(rt.nu(), 1);
        assert_eq!(rt.nlinks(), 1);
        assert_eq!(rt.sensor_dim(), 2);
        assert_eq!(rt.history_len(), 1);

        let summary = rt.scene_summary_json();
        assert!(summary.contains("\"floor\""));
        assert!(summary.contains("\"front_cam\""));
        assert!(summary.contains("\"tilted\""));

        // Keyframe reset + checkpoint + bit-exact replay verification.
        rt.reset_to_keyframe("tilted").expect("reset to tilted");
        assert!((rt.qpos()[0] - 0.5).abs() < 1.0e-12);
        let cp = rt.checkpoint();
        assert_eq!(cp.time_s(), 0.0);

        for _ in 0..10 {
            rt.step_ctrl_default(&[0.25]).expect("step default");
        }
        assert_eq!(rt.steps(), 10);
        let q_after_10 = rt.qpos();
        let sens_after_10 = rt.evaluate_sensors().expect("sensors");
        assert!((sens_after_10[0] - q_after_10[0]).abs() < 1.0e-12);

        rt.restore(&cp).expect("restore checkpoint");
        for _ in 0..10 {
            rt.step_ctrl_default(&[0.25]).expect("replay default");
        }
        assert_eq!(
            rt.qpos()[0].to_bits(),
            q_after_10[0].to_bits(),
            "checkpoint restore + replay must be bit-identical"
        );

        // Interactive pacing + scrub-back + branch-on-resume.
        let executed = rt
            .step_interactive_frame(0.012, &[0.0])
            .expect("interactive frame");
        assert!(executed >= 2, "12ms wall frame at 5ms dt should execute >=2 steps");
        let hlen_before = rt.history_len();
        assert!(rt.scrub_history_to(2).expect("scrub to frame 2"));
        assert!(rt.is_paused(), "scrubbing must pause interactive pacer");
        assert_eq!(rt.history_cursor(), 2);
        rt.request_single_step(1);
        assert_eq!(
            rt.step_interactive_frame(0.010, &[0.0]).expect("single step"),
            1
        );
        assert!(
            rt.history_len() < hlen_before,
            "resuming from scrubbed past must branch history in O(1)"
        );

        // Link poses flat buffer (7 scalars per link).
        let poses = rt.link_poses_flat().expect("link poses");
        assert_eq!(poses.len(), 7);
        assert!((poses[2] - 1.0).abs() < 1.0e-12);

        // Proximity query: bob (radius 0.08 at z ~= 0.5) above floor z = 0 -> positive distance.
        let d_geom = rt
            .geom_distance("floor", "bob", 5.0)
            .expect("geom distance");
        let d_body = rt
            .body_distance("world", "arm", 5.0)
            .expect("body distance");
        assert!(d_geom > 0.3 && d_geom < 0.7, "expected ~0.42m clearance, got {d_geom}");
        assert!((d_geom - d_body).abs() < 1.0e-12);

        // Depth camera render hits the pendulum bob and/or floor.
        let depth = rt
            .render_depth_camera("front_cam", 8, 8, 5.0, false)
            .expect("depth render");
        assert_eq!(depth.len(), 64);
        assert!(
            depth.iter().any(|&d| d > 0.0 && d < 5.0),
            "depth camera must register valid scene hits"
        );

        // DebugScene JSON export with inertia boxes + camera frustum.
        let dbg_json = rt
            .debug_scene_json(true, true, true, true)
            .expect("debug scene json");
        assert!(dbg_json.contains("\"inertia\""));
        assert!(dbg_json.contains("\"camera_frustum\""));
    }

    #[test]
    fn wasm_robotics_scene_loads_urdf_cleanly() {
        let urdf = r#"
<robot name="wasm_urdf">
  <link name="base_link">
    <inertial>
      <origin xyz="0 0 0"/>
      <mass value="2.0"/>
      <inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.02"/>
    </inertial>
  </link>
  <link name="pendulum">
    <inertial>
      <origin xyz="0 0 -0.2"/>
      <mass value="1.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.005"/>
    </inertial>
    <collision>
      <origin xyz="0 0 -0.2"/>
      <geometry><sphere radius="0.05"/></geometry>
    </collision>
  </link>
  <joint name="j1" type="revolute">
    <parent link="base_link"/>
    <child link="pendulum"/>
    <origin xyz="0 0 0.5"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3.14" upper="3.14" effort="10" velocity="10"/>
  </joint>
</robot>
"#;
        let mut rt = WasmRoboticsScene::from_urdf(urdf).expect("load URDF");
        assert_eq!(rt.nq(), 1);
        assert_eq!(rt.nv(), 1);
        assert_eq!(rt.nu(), 0);
        rt.step_ctrl(0.002, &[]).expect("step URDF");
        assert_eq!(rt.steps(), 1);
        assert!(rt.time_s() > 0.0);
    }
}
