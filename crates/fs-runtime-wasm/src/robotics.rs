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
use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::BTreeMap;

static NEXT_ROBOTICS_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

use fs_runtime::RuntimeRefusal;
use fs_runtime::robotics_import::{
    CameraOutputMask, CameraTrackingMode, LoadedRoboticsScene, RoboticsSceneCheckpoint,
    SensorHistoryInterp, SensorSamplingSpec, ZipReadLimits,
};
use fs_runtime::robotics_sensors::{RoboticsSensorBank, RoboticsSensorBankCheckpoint};
use fs_runtime::robotics_world::{
    DebugCategory, DebugOverlayOptions, DebugPrimitive, DebugPrimitiveKind, DebugScene,
    DifferentialDrivetrainCommand, DifferentialDrivetrainReceipt, DifferentialDrivetrainState,
    DrivetrainCommand, DrivetrainState, DrivetrainStepReceipt, GeomSurfaceVelocity,
    InverseFdConfig, PerturbConfig, PerturbMode, PerturbState, RoboticsWorld, SharedDcBusReceipt,
    SharedDcBusState, SimHistory, SmoothVelJacobianConfig, SpatialJacobian, StepControl,
    TransitionFdConfig,
};
use fs_runtime::tactile::{
    TouchGridDeposition, TouchGridDescriptor, TouchGridSensor, TouchGridTarget,
    TouchGridWrenchFrame,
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

pub(crate) fn parse_sensor_sampling_spec(
    capacity: usize,
    delay_s: f64,
    interval_s: f64,
    phase_s: f64,
    interp: &str,
) -> Result<SensorSamplingSpec, String> {
    if capacity == 0 {
        return Err(robotics_err(
            "invalid-sensor-sampling",
            "sensors",
            "capacity must be >= 1",
        ));
    }
    if !(delay_s.is_finite() && delay_s >= 0.0) {
        return Err(robotics_err(
            "invalid-sensor-sampling",
            "sensors",
            format!("delay_s must be finite and >= 0, got {delay_s}"),
        ));
    }
    if !(interval_s.is_finite() && interval_s >= 0.0) {
        return Err(robotics_err(
            "invalid-sensor-sampling",
            "sensors",
            format!("interval_s must be finite and >= 0, got {interval_s}"),
        ));
    }
    if !phase_s.is_finite() {
        return Err(robotics_err(
            "invalid-sensor-sampling",
            "sensors",
            format!("phase_s must be finite, got {phase_s}"),
        ));
    }
    let interp_enum = match interp.trim().to_ascii_lowercase().as_str() {
        "zoh" => SensorHistoryInterp::ZeroOrderHold,
        "linear" => SensorHistoryInterp::Linear,
        "cubic" => SensorHistoryInterp::CubicHermite,
        other => {
            return Err(robotics_err(
                "invalid-sensor-sampling",
                "sensors",
                format!("unsupported interp {other:?}; expected \"zoh\", \"linear\", or \"cubic\""),
            ));
        }
    };
    Ok(SensorSamplingSpec {
        capacity,
        delay_s,
        interval_s,
        phase_s,
        interp: interp_enum,
    })
}

/// Reusable in-memory save of one [`WasmRoboticsScene`], including world state,
/// stateful actuator activations, and any active delayed sensor bank history.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub struct WasmRoboticsCheckpoint {
    instance_id: u64,
    inner: RoboticsSceneCheckpoint,
    steps: u64,
    delayed_bank: Option<(Option<SensorSamplingSpec>, RoboticsSensorBankCheckpoint)>,
}

/// Reusable linear-memory `f64` staging buffer for zero-copy JS ↔ WASM transfers (`R4`).
///
/// JavaScript hosts construct `new Float64Array(wasm.memory.buffer, buf.ptr(), buf.len())`
/// to write controls or read packed outputs without per-step heap copies.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub struct WasmF64Buffer {
    data: Vec<f64>,
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl WasmF64Buffer {
    /// Allocate a zero-initialized `f64` staging buffer of `len` elements.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(constructor))]
    #[must_use]
    pub fn new(len: usize) -> Self {
        Self {
            data: vec![0.0_f64; len],
        }
    }

    /// Number of `f64` elements in this staging buffer.
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether the buffer has zero length.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = isEmpty))]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Byte offset pointer into WASM linear memory for zero-copy `Float64Array` views.
    #[must_use]
    pub fn ptr(&self) -> usize {
        self.data.as_ptr() as usize
    }

    /// Resize the buffer in place, zero-filling any newly added slots.
    pub fn resize(&mut self, new_len: usize) {
        self.data.resize(new_len, 0.0);
    }

    /// Set element `idx` to `value` (returns `false` if out of bounds).
    pub fn set(&mut self, idx: usize, value: f64) -> bool {
        if let Some(slot) = self.data.get_mut(idx) {
            *slot = value;
            true
        } else {
            false
        }
    }

    /// Read element `idx` (returns `NaN` if out of bounds).
    #[must_use]
    pub fn get(&self, idx: usize) -> f64 {
        self.data.get(idx).copied().unwrap_or(f64::NAN)
    }
}

impl WasmF64Buffer {
    /// Borrow the underlying slice from Rust hosts and tests.
    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Mutably borrow the underlying slice from Rust hosts and tests.
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }
}

/// Reusable linear-memory `f32` staging buffer for zero-copy WebGL vertex/instance uploads (`R4`).
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub struct WasmF32Buffer {
    data: Vec<f32>,
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl WasmF32Buffer {
    /// Allocate a zero-initialized `f32` staging buffer of `len` elements.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(constructor))]
    #[must_use]
    pub fn new(len: usize) -> Self {
        Self {
            data: vec![0.0_f32; len],
        }
    }

    /// Number of `f32` elements in this staging buffer.
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether the buffer has zero length.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = isEmpty))]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Byte offset pointer into WASM linear memory for zero-copy `Float32Array` views.
    #[must_use]
    pub fn ptr(&self) -> usize {
        self.data.as_ptr() as usize
    }

    /// Resize the buffer in place, zero-filling any newly added slots.
    pub fn resize(&mut self, new_len: usize) {
        self.data.resize(new_len, 0.0);
    }

    /// Set element `idx` to `value` (returns `false` if out of bounds).
    pub fn set(&mut self, idx: usize, value: f32) -> bool {
        if let Some(slot) = self.data.get_mut(idx) {
            *slot = value;
            true
        } else {
            false
        }
    }
}

/// Deterministic in-memory virtual filesystem for multi-asset MJCF scenes (`<include>`,
/// `.stl`/`.obj`/`.ply` meshes, binary heightfields) in browser/Node WASM (`R4`).
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[derive(Default, Clone, Debug)]
pub struct WasmAssetStore {
    xml_files: BTreeMap<String, String>,
    binary_files: BTreeMap<String, Vec<u8>>,
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl WasmAssetStore {
    /// Construct an empty virtual asset store.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(constructor))]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert or replace an in-memory UTF-8 XML file (e.g. for MJCF `<include file="..."/>`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = addXml))]
    pub fn add_xml(&mut self, path: &str, content: &str) {
        self.xml_files.insert(path.to_owned(), content.to_owned());
    }

    /// Insert or replace an in-memory binary asset (`.stl`, `.obj`, `.ply`, heightfield, etc.).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = addBinary))]
    pub fn add_binary(&mut self, path: &str, bytes: &[u8]) {
        self.binary_files.insert(path.to_owned(), bytes.to_vec());
    }

    /// Number of stored virtual XML files.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = xmlCount))]
    #[must_use]
    pub fn xml_count(&self) -> usize {
        self.xml_files.len()
    }

    /// Number of stored virtual binary assets.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = binaryCount))]
    #[must_use]
    pub fn binary_count(&self) -> usize {
        self.binary_files.len()
    }

    /// Remove all stored XML and binary assets.
    pub fn clear(&mut self) {
        self.xml_files.clear();
        self.binary_files.clear();
    }
}

impl WasmAssetStore {
    pub(crate) fn xml_files(&self) -> &BTreeMap<String, String> {
        &self.xml_files
    }

    pub(crate) fn binary_files(&self) -> &BTreeMap<String, Vec<u8>> {
        &self.binary_files
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl WasmRoboticsCheckpoint {
    /// Captured simulation clock `[s]`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = timeS))]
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
    instance_id: u64,
    scene: LoadedRoboticsScene,
    pacer: StepControl,
    history: SimHistory,
    history_enabled: bool,
    history_stride: u32,
    history_step_counter: u64,
    debug_scene: DebugScene,
    snap_buf: Vec<f64>,
    sensor_buf: Vec<f64>,
    link_poses_buf: Vec<f64>,
    camera_rgb_buf: Vec<u8>,
    debug_packed_buf: Vec<f64>,
    delayed_sensors: Option<RoboticsSensorBank>,
    delayed_default_sampling: Option<SensorSamplingSpec>,
    steps: u64,
    active_drag: Option<(usize, PerturbState, PerturbConfig)>,
}

impl WasmRoboticsScene {
    fn from_loaded(mut scene: LoadedRoboticsScene) -> Result<Self, String> {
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
        let delayed_sensors = if scene.has_mjcf_sensor_history_or_noise() {
            Some(
                scene
                    .build_delayed_sensor_bank(None, "wasm-robotics-mjcf")
                    .map_err(|e| robotics_err("sensor-bank-init-failed", "load", e.to_string()))?,
            )
        } else {
            None
        };
        let sensor_dim = scene.sensor_bank.total_dim;
        let mut link_poses_buf = vec![0.0_f64; scene.link_count() * 7];
        scene
            .write_link_poses_flat_into(&mut link_poses_buf)
            .map_err(|e| robotics_err("fk-failed", "load", e.to_string()))?;
        let instance_id = NEXT_ROBOTICS_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            instance_id,
            scene,
            pacer,
            history,
            history_enabled: true,
            history_stride: 1,
            history_step_counter: 0,
            debug_scene: DebugScene::default(),
            snap_buf,
            sensor_buf: vec![0.0_f64; sensor_dim],
            link_poses_buf,
            camera_rgb_buf: Vec::new(),
            debug_packed_buf: Vec::new(),
            delayed_sensors,
            delayed_default_sampling: None,
            steps: 0,
            active_drag: None,
        })
    }

    fn refresh_link_poses_cache(&mut self) -> Result<(), String> {
        let needed = self.scene.link_count() * 7;
        if self.link_poses_buf.len() != needed {
            self.link_poses_buf.resize(needed, 0.0);
        }
        self.scene
            .write_link_poses_flat_into(&mut self.link_poses_buf)
            .map_err(|e| robotics_err("fk-failed", "kinematics", e.to_string()))
    }

    fn record_delayed_sensors_if_active(&mut self) -> Result<(), String> {
        if let Some(ref mut bank) = self.delayed_sensors {
            self.scene
                .record_sensor_bank(bank)
                .map_err(|e| robotics_err("sensor-bank-record-failed", "sensors", e.to_string()))?;
        }
        Ok(())
    }

    fn reseed_delayed_sensors_if_active(&mut self) -> Result<(), String> {
        if self.delayed_sensors.is_some() {
            let bank = self
                .scene
                .build_delayed_sensor_bank(self.delayed_default_sampling, "wasm-robotics-mjcf")
                .map_err(|e| robotics_err("sensor-bank-reset-failed", "reset", e.to_string()))?;
            self.delayed_sensors = Some(bank);
        }
        Ok(())
    }

    fn record_current_history_frame(&mut self) -> Result<(), String> {
        if !self.history_enabled || self.snap_buf.is_empty() {
            return Ok(());
        }
        let stride = u64::from(self.history_stride.max(1));
        self.history_step_counter = self.history_step_counter.saturating_add(1);
        if stride > 1 && self.history_step_counter % stride != 0 {
            return Ok(());
        }
        self.scene
            .pack_scene_state_vector_into(&mut self.snap_buf)
            .map_err(|e| robotics_err("history-pack-failed", "step", e.to_string()))?;
        self.history
            .push(self.scene.world.time_s(), &self.snap_buf)
            .map_err(|e| robotics_err("history-push-failed", "step", e.to_string()))
    }

    fn rebuild_history_for_current_state(&mut self) -> Result<(), String> {
        let slen = self.scene.scene_state_vector_len().max(1);
        let mut history = SimHistory::with_byte_budget(slen, DEFAULT_WASM_HISTORY_BYTES)
            .or_else(|_| SimHistory::with_capacity(slen, MIN_WASM_HISTORY_FRAMES))
            .map_err(|e| robotics_err("history-init-failed", "drivetrain", e.to_string()))?;
        let mut snap_buf = vec![0.0_f64; self.scene.scene_state_vector_len()];
        if !snap_buf.is_empty() {
            self.scene
                .pack_scene_state_vector_into(&mut snap_buf)
                .map_err(|e| robotics_err("history-pack-failed", "drivetrain", e.to_string()))?;
            history
                .push(self.scene.world.time_s(), &snap_buf)
                .map_err(|e| robotics_err("history-push-failed", "drivetrain", e.to_string()))?;
        }
        self.history = history;
        self.snap_buf = snap_buf;
        Ok(())
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl WasmRoboticsScene {
    /// Parse and materialize an MJCF XML string together with virtual `<include>` XMLs
    /// and binary mesh/heightfield assets from a [`WasmAssetStore`] (`R4`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = fromMjcfWithAssets))]
    pub fn from_mjcf_with_assets(
        xml: &str,
        entry_dir: &str,
        assets: &WasmAssetStore,
    ) -> Result<Self, String> {
        let scene = LoadedRoboticsScene::from_mjcf_with_virtual_assets(
            xml,
            entry_dir,
            assets.xml_files(),
            assets.binary_files(),
        )
        .map_err(|e| robotics_err("mjcf-load-failed", "load", e.to_string()))?;
        Self::from_loaded(scene)
    }

    /// Parse and materialize an MJCF XML string into a live robotics scene.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = fromMjcf))]
    pub fn from_mjcf(xml: &str) -> Result<Self, String> {
        let scene = LoadedRoboticsScene::from_mjcf_default(xml)
            .map_err(|e| robotics_err("mjcf-load-failed", "load", e.to_string()))?;
        Self::from_loaded(scene)
    }

    /// Parse and materialize a URDF XML string into a live robotics scene.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = fromUrdf))]
    pub fn from_urdf(xml: &str) -> Result<Self, String> {
        let scene = LoadedRoboticsScene::from_urdf_default(xml)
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
        let scene = LoadedRoboticsScene::from_mjz_bytes_default(archive_bytes, stem)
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
        self.scene.link_count()
    }

    /// Kinematic `<body mocap="true">` count.
    #[must_use]
    pub fn nmocap(&self) -> usize {
        self.scene.mocap_count()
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
            "{{\"nq\":{},\"nv\":{},\"nu\":{},\"nlinks\":{},\"nmocap\":{},\"sensor_dim\":{},\"default_dt_s\":",
            self.nq(),
            self.nv(),
            self.nu(),
            self.nlinks(),
            self.nmocap(),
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
        out.push_str(",\"mocaps\":");
        push_json_str_list(
            &mut out,
            self.scene.mocap_index_by_name.keys().map(String::as_str),
        );
        out.push('}');
        out
    }

    /// Advance the scene by explicit `dt_s` under actuator control vector `ctrl`
    /// (folding any active live 3D drag spring-damper perturbation), recording the
    /// resulting state into the built-in scrub history ring.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = stepCtrl))]
    pub fn step_ctrl(&mut self, dt_s: f64, ctrl: &[f64]) -> Result<u64, String> {
        let perturb = self
            .active_drag
            .as_ref()
            .map(|(link, state, cfg)| (*link, state, cfg));
        self.scene
            .step_ctrl_with_perturb(dt_s, ctrl, perturb)
            .map_err(|e| robotics_err("step-failed", "step", e.to_string()))?;
        self.steps = self.steps.saturating_add(1);
        self.refresh_link_poses_cache()?;
        self.record_delayed_sensors_if_active()?;
        self.record_current_history_frame()?;
        Ok(self.steps)
    }

    /// Zero-copy control step reading actuator controls directly from a reusable
    /// [`WasmF64Buffer`] staging buffer (`R4`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = stepCtrlBuffer))]
    pub fn step_ctrl_buffer(&mut self, dt_s: f64, ctrl_buf: &WasmF64Buffer) -> Result<u64, String> {
        self.step_ctrl(dt_s, ctrl_buf.as_slice())
    }

    /// Configure scrub history recording (`enabled`, `stride >= 1`) so headless RL or
    /// high-rate WASM loops can eliminate per-step snapshot packing (`R4`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = configureHistory))]
    pub fn configure_history(&mut self, enabled: bool, stride: u32) {
        self.history_enabled = enabled;
        self.history_stride = stride.max(1);
    }

    /// Advance the scene by its MJCF `<option timestep=.../>` under `ctrl`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = stepCtrlDefault))]
    pub fn step_ctrl_default(&mut self, ctrl: &[f64]) -> Result<u64, String> {
        let dt = self.scene.default_dt_s;
        self.step_ctrl(dt, ctrl)
    }

    /// Execute one wall-clock-paced interactive render frame using [`StepControl`]
    /// (folding any active live 3D drag spring-damper perturbation on every substep)
    /// and record every executed step into [`SimHistory`]. Returns the number of
    /// physics substeps executed during this frame.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = stepInteractiveFrame))]
    pub fn step_interactive_frame(&mut self, wall_dt_s: f64, ctrl: &[f64]) -> Result<usize, String> {
        let has_hist = self.history_enabled && !self.snap_buf.is_empty();
        let perturb = self
            .active_drag
            .as_ref()
            .map(|(link, state, cfg)| (*link, state, cfg));
        let report = self
            .scene
            .step_interactive_frame_ctrl_full(
                wall_dt_s,
                &mut self.pacer,
                ctrl,
                None,
                if has_hist {
                    Some(&mut self.history)
                } else {
                    None
                },
                perturb,
                self.delayed_sensors.as_mut(),
            )
            .map_err(|e| robotics_err("interactive-step-failed", "step", e.to_string()))?;
        self.steps = self.steps.saturating_add(report.steps_executed as u64);
        if report.steps_executed > 0 {
            self.refresh_link_poses_cache()?;
        }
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

    /// Update the real-time playback speed scale (`> 0`) in place without dropping
    /// pending single-step requests or accumulated wall time.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setSpeedScale))]
    pub fn set_speed_scale(&mut self, speed_scale: f64) -> Result<(), String> {
        self.pacer
            .set_speed_scale(speed_scale)
            .map_err(|e| robotics_err("invalid-speed-scale", "control", e.to_string()))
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
        let ok = self
            .scene
            .scrub_history_to(&mut self.history, logical_idx, Some(&mut self.pacer))
            .map_err(|e| robotics_err("history-scrub-failed", "history", e.to_string()))?;
        if ok {
            self.active_drag = None;
            self.refresh_link_poses_cache()?;
            self.reseed_delayed_sensors_if_active()?;
        }
        Ok(ok)
    }

    /// Scrub the live scene by signed offset `delta` frames and pause pacing.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = scrubHistoryBy))]
    pub fn scrub_history_by(&mut self, delta: isize) -> Result<bool, String> {
        if self.snap_buf.is_empty() {
            return Ok(false);
        }
        let ok = self
            .scene
            .scrub_history_by(&mut self.history, delta, Some(&mut self.pacer))
            .map_err(|e| robotics_err("history-scrub-failed", "history", e.to_string()))?;
        if ok {
            self.active_drag = None;
            self.refresh_link_poses_cache()?;
            self.reseed_delayed_sensors_if_active()?;
        }
        Ok(ok)
    }

    /// Zero-copy linear-memory pointer to `qpos` (`Float64Array` view, `R4`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = qposPtr))]
    #[must_use]
    pub fn qpos_ptr(&self) -> usize {
        self.scene.world.qpos().as_ptr() as usize
    }

    /// Element count of the zero-copy `qpos` view (`R4`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = qposLen))]
    #[must_use]
    pub fn qpos_len(&self) -> usize {
        self.scene.world.qpos().len()
    }

    /// Zero-copy linear-memory pointer to `qvel` (`Float64Array` view, `R4`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = qvelPtr))]
    #[must_use]
    pub fn qvel_ptr(&self) -> usize {
        self.scene.world.qvel().as_ptr() as usize
    }

    /// Element count of the zero-copy `qvel` view (`R4`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = qvelLen))]
    #[must_use]
    pub fn qvel_len(&self) -> usize {
        self.scene.world.qvel().len()
    }

    /// Zero-copy linear-memory pointer to cached flat link poses `[px, py, pz, qw, qx, qy, qz, ...]` (`R4`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = linkPosesPtr))]
    #[must_use]
    pub fn link_poses_ptr(&self) -> usize {
        self.link_poses_buf.as_ptr() as usize
    }

    /// Element count (`7 * nlinks()`) of the cached flat link poses view (`R4`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = linkPosesLen))]
    #[must_use]
    pub fn link_poses_len(&self) -> usize {
        self.link_poses_buf.len()
    }

    /// Evaluate all sensors in place into the internal linear-memory buffer without copying (`R4`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = refreshSensors))]
    pub fn refresh_sensors(&mut self) -> Result<usize, String> {
        self.scene
            .evaluate_sensors(&mut self.sensor_buf)
            .map_err(|e| robotics_err("sensor-eval-failed", "sensors", e.to_string()))?;
        Ok(self.sensor_buf.len())
    }

    /// Zero-copy linear-memory pointer to the most recently evaluated sensor vector (`R4`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = sensorsPtr))]
    #[must_use]
    pub fn sensors_ptr(&self) -> usize {
        self.sensor_buf.as_ptr() as usize
    }

    /// Element count of the zero-copy sensor view (`R4`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = sensorsLen))]
    #[must_use]
    pub fn sensors_len(&self) -> usize {
        self.sensor_buf.len()
    }

    /// Zero-copy linear-memory pointer to the most recently rendered camera RGB byte buffer (`R4`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = cameraRgbPtr))]
    #[must_use]
    pub fn camera_rgb_ptr(&self) -> usize {
        self.camera_rgb_buf.as_ptr() as usize
    }

    /// Byte count of the most recently rendered camera RGB view (`R4`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = cameraRgbLen))]
    #[must_use]
    pub fn camera_rgb_len(&self) -> usize {
        self.camera_rgb_buf.len()
    }

    /// Zero-copy linear-memory pointer to the packed binary debug-scene `f64` stream (`R4`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = debugScenePackedF64Ptr))]
    #[must_use]
    pub fn debug_scene_packed_f64_ptr(&self) -> usize {
        self.debug_packed_buf.as_ptr() as usize
    }

    /// Element count of the packed binary debug-scene `f64` stream (`R4`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = debugScenePackedF64Len))]
    #[must_use]
    pub fn debug_scene_packed_f64_len(&self) -> usize {
        self.debug_packed_buf.len()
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

    /// Return cached world-frame poses for every articulated link as a flat
    /// `7 * nlinks()` vector `[px, py, pz, qw, qx, qy, qz, ...]` (refreshed on step/reset/scrub).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = linkPosesFlat))]
    pub fn link_poses_flat(&self) -> Result<Vec<f64>, String> {
        Ok(self.link_poses_buf.clone())
    }

    /// Evaluate all declared MJCF sensors into a flat `Vec<f64>` (`Float64Array`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = evaluateSensors))]
    pub fn evaluate_sensors(&mut self) -> Result<Vec<f64>, String> {
        self.scene
            .evaluate_sensors(&mut self.sensor_buf)
            .map_err(|e| robotics_err("sensor-eval-failed", "sensors", e.to_string()))?;
        Ok(self.sensor_buf.clone())
    }

    /// Returns `true` when this scene has an active delayed/multi-rate/noisy
    /// [`RoboticsSensorBank`] (auto-initialized from MJCF `<sensor nsample/delay/interval/interp/noise>`
    /// or enabled via [`Self::configure_delayed_sensors`]).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = hasDelayedSensors))]
    #[must_use]
    pub fn has_delayed_sensors(&self) -> bool {
        self.delayed_sensors.is_some()
    }

    /// Enable or reconfigure the live delayed/multi-rate [`RoboticsSensorBank`] with
    /// default sampling parameters `(capacity, delay_s, interval_s, phase_s, interp)`
    /// (`interp` in `"zoh" | "linear" | "cubic"`). Per-sensor MJCF `nsample`/`delay`/
    /// `interval`/`interp` attributes still take precedence (with `nsample="0"` opting out).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = configureDelayedSensors))]
    pub fn configure_delayed_sensors(
        &mut self,
        capacity: usize,
        delay_s: f64,
        interval_s: f64,
        phase_s: f64,
        interp: &str,
    ) -> Result<(), String> {
        let sampling = parse_sensor_sampling_spec(capacity, delay_s, interval_s, phase_s, interp)?;
        let bank = self
            .scene
            .build_delayed_sensor_bank(Some(sampling), "wasm-robotics-mjcf")
            .map_err(|e| robotics_err("sensor-bank-config-failed", "sensors", e.to_string()))?;
        self.delayed_default_sampling = Some(sampling);
        self.delayed_sensors = Some(bank);
        Ok(())
    }

    /// Read the noiseless delayed/multi-rate sensor vector at the current simulation time
    /// from the live [`RoboticsSensorBank`].
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = delayedSensors))]
    pub fn delayed_sensors(&self) -> Result<Vec<f64>, String> {
        let Some(ref bank) = self.delayed_sensors else {
            return Err(robotics_err(
                "delayed-sensors-disabled",
                "sensors",
                "no delayed sensor bank is active; declare MJCF delay/interval/noise or call configureDelayedSensors",
            ));
        };
        let mut out = vec![0.0_f64; bank.total_dim()];
        bank.read_delayed(self.scene.world.time_s(), &mut out)
            .map_err(|e| robotics_err("sensor-bank-read-failed", "sensors", e.to_string()))?;
        Ok(out)
    }

    /// Read the delayed/multi-rate sensor vector with deterministic Philox Gaussian
    /// observation noise (honoring MJCF `<sensor noise="..."/>`) keyed by `(run_id, step)`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = delayedSensorsNoisy))]
    pub fn delayed_sensors_noisy(&self, run_id: u64, step: u64) -> Result<Vec<f64>, String> {
        let Some(ref bank) = self.delayed_sensors else {
            return Err(robotics_err(
                "delayed-sensors-disabled",
                "sensors",
                "no delayed sensor bank is active; declare MJCF delay/interval/noise or call configureDelayedSensors",
            ));
        };
        let mut out = vec![0.0_f64; bank.total_dim()];
        bank.read_delayed_noisy(self.scene.world.time_s(), run_id, step, &mut out)
            .map_err(|e| robotics_err("sensor-bank-read-failed", "sensors", e.to_string()))?;
        Ok(out)
    }

    /// Reset world state and actuator activations to admissible neutral `(t = 0, qpos0, qvel = 0)`
    /// and reset scrub history to the neutral initial frame.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = resetToNeutral))]
    pub fn reset_to_neutral(&mut self) -> Result<(), String> {
        self.scene
            .reset_to_neutral()
            .map_err(|e| robotics_err("reset-failed", "reset", e.to_string()))?;
        self.active_drag = None;
        self.steps = 0;
        self.pacer.clear_divergence();
        self.history.clear();
        self.refresh_link_poses_cache()?;
        self.reseed_delayed_sensors_if_active()?;
        self.record_current_history_frame()
    }

    /// Reset world state and actuator activations to named MJCF `<keyframe>`
    /// and reset scrub history to that keyframe.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = resetToKeyframe))]
    pub fn reset_to_keyframe(&mut self, name: &str) -> Result<(), String> {
        self.scene
            .reset_to_keyframe(name)
            .map_err(|e| robotics_err("keyframe-reset-failed", "reset", e.to_string()))?;
        self.active_drag = None;
        self.pacer.clear_divergence();
        self.history.clear();
        self.refresh_link_poses_cache()?;
        self.reseed_delayed_sensors_if_active()?;
        self.record_current_history_frame()
    }

    /// Capture a full rollback checkpoint (world state + actuator activations + delayed sensor bank).
    #[must_use]
    pub fn checkpoint(&self) -> WasmRoboticsCheckpoint {
        WasmRoboticsCheckpoint {
            instance_id: self.instance_id,
            inner: self.scene.checkpoint_full(),
            steps: self.steps,
            delayed_bank: self
                .delayed_sensors
                .as_ref()
                .map(|b| (self.delayed_default_sampling, b.checkpoint())),
        }
    }

    /// Restore a previously captured [`WasmRoboticsCheckpoint`] atomically (zero partial
    /// state leaks if a foreign checkpoint fails identity or sensor-bank validation).
    pub fn restore(&mut self, checkpoint: &WasmRoboticsCheckpoint) -> Result<(), String> {
        if checkpoint.instance_id != self.instance_id {
            return Err(robotics_err(
                "checkpoint-restore-refused",
                "restore",
                format!(
                    "checkpoint belongs to scene instance {} rather than {}",
                    checkpoint.instance_id, self.instance_id
                ),
            ));
        }
        let prev_scene_cp = self.scene.checkpoint_full();
        self.scene
            .restore_full(&checkpoint.inner)
            .map_err(|e| robotics_err("checkpoint-restore-failed", "restore", e.to_string()))?;
        let bank_res: Result<(), String> = match &checkpoint.delayed_bank {
            None => {
                self.delayed_sensors = None;
                self.delayed_default_sampling = None;
                Ok(())
            }
            Some((sampling, bank_cp)) => {
                if self.delayed_default_sampling == *sampling
                    && let Some(ref mut bank) = self.delayed_sensors
                {
                    bank.restore(bank_cp).map_err(|e| {
                        robotics_err("sensor-bank-restore-failed", "restore", e.to_string())
                    })
                } else {
                    let mut bank = self
                        .scene
                        .build_delayed_sensor_bank(*sampling, "wasm-robotics-mjcf")
                        .map_err(|e| {
                            robotics_err("sensor-bank-restore-failed", "restore", e.to_string())
                        })?;
                    bank.restore(bank_cp).map_err(|e| {
                        robotics_err("sensor-bank-restore-failed", "restore", e.to_string())
                    })?;
                    self.delayed_sensors = Some(bank);
                    self.delayed_default_sampling = *sampling;
                    Ok(())
                }
            }
        };
        if let Err(err) = bank_res {
            let _ = self.scene.restore_full(&prev_scene_cp);
            return Err(err);
        }
        self.active_drag = None;
        self.pacer.clear_divergence();
        self.steps = checkpoint.steps;
        self.refresh_link_poses_cache()?;
        self.rebuild_history_for_current_state()?;
        Ok(())
    }

    /// Render a row-major `width × height` optical-axis depth image `[m]` (`-1.0` on miss)
    /// from named MJCF `<camera>` (supporting tracking modes, pinhole, and orthographic cameras).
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

    /// Render a deterministic Lambertian-shaded row-major RGB image (`3 * width * height` `u8`
    /// bytes `[r, g, b, ...]`) from named MJCF `<camera>`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = renderCameraRgb))]
    pub fn render_camera_rgb(
        &mut self,
        camera_name: &str,
        width: u32,
        height: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
    ) -> Result<Vec<u8>, String> {
        let frame = self
            .scene
            .render_camera_channels(
                camera_name,
                width,
                height,
                cutoff_m,
                exclude_camera_body,
                CameraOutputMask::RGB,
            )
            .map_err(|e| robotics_err("rgb-camera-failed", "perception", e.to_string()))?;
        self.camera_rgb_buf = frame.rgb_u8;
        Ok(self.camera_rgb_buf.clone())
    }

    /// Render world outward unit surface normals (`3 * width * height` `f64` values
    /// `[nx, ny, nz, ...]`, `[0, 0, 0]` on miss) from named MJCF `<camera>`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = renderCameraNormals))]
    pub fn render_camera_normals(
        &mut self,
        camera_name: &str,
        width: u32,
        height: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
    ) -> Result<Vec<f64>, String> {
        let frame = self
            .scene
            .render_camera_channels(
                camera_name,
                width,
                height,
                cutoff_m,
                exclude_camera_body,
                CameraOutputMask::NORMAL,
            )
            .map_err(|e| robotics_err("normal-camera-failed", "perception", e.to_string()))?;
        Ok(frame.normals_flat)
    }

    /// Render per-pixel segmentation IDs interleaved as `[geom_id_0, body_id_0, ...]`
    /// (`2 * width * height` `i32` values; `-1` on miss, `body_id == 0` for world).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = renderCameraSegmentation))]
    pub fn render_camera_segmentation(
        &mut self,
        camera_name: &str,
        width: u32,
        height: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
    ) -> Result<Vec<i32>, String> {
        let frame = self
            .scene
            .render_camera_channels(
                camera_name,
                width,
                height,
                cutoff_m,
                exclude_camera_body,
                CameraOutputMask::SEGMENTATION,
            )
            .map_err(|e| robotics_err("seg-camera-failed", "perception", e.to_string()))?;
        let mut interleaved = Vec::with_capacity(frame.geom_ids.len() * 2);
        for (&gid, &bid) in frame.geom_ids.iter().zip(frame.body_ids.iter()) {
            interleaved.push(gid);
            interleaved.push(bid);
        }
        Ok(interleaved)
    }

    /// Render a rectified stereo depth pair (`±0.5 * ipd_m` along camera `+X`) packed as
    /// `[left_depth..., right_depth...]` (`2 * width * height` `f64` values `[m]`, `-1.0` on miss).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = renderStereoDepth))]
    pub fn render_stereo_depth(
        &mut self,
        camera_name: &str,
        width: u32,
        height: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
    ) -> Result<Vec<f64>, String> {
        let pair = self
            .scene
            .render_stereo_camera(
                camera_name,
                width,
                height,
                cutoff_m,
                exclude_camera_body,
                CameraOutputMask::DEPTH,
            )
            .map_err(|e| robotics_err("stereo-camera-failed", "perception", e.to_string()))?;
        let mut out = Vec::with_capacity(pair.left.depth_m.len() + pair.right.depth_m.len());
        out.extend_from_slice(&pair.left.depth_m);
        out.extend_from_slice(&pair.right.depth_m);
        Ok(out)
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

    /// Return current world-frame poses for every kinematic mocap body as a flat
    /// `7 * nmocap()` vector `[px, py, pz, qw, qx, qy, qz, ...]`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = mocapPosesFlat))]
    pub fn mocap_poses_flat(&self) -> Result<Vec<f64>, String> {
        self.scene
            .mocap_poses_flat()
            .map_err(|e| robotics_err("mocap-read-failed", "mocap", e.to_string()))
    }

    /// Return the current world pose `[px, py, pz, qw, qx, qy, qz]` of named `<body mocap="true">`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = mocapPose))]
    pub fn mocap_pose(&self, name: &str) -> Result<Vec<f64>, String> {
        let p = self
            .scene
            .mocap_pose_flat_by_name(name)
            .map_err(|e| robotics_err("mocap-read-failed", "mocap", e.to_string()))?;
        Ok(p.to_vec())
    }

    /// Update the live world pose of named `<body mocap="true">` (`d->mocap_pos` /
    /// `d->mocap_quat`), normalizing finite nonzero quaternions to unit length.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setMocapPose))]
    pub fn set_mocap_pose(
        &mut self,
        name: &str,
        px: f64,
        py: f64,
        pz: f64,
        qw: f64,
        qx: f64,
        qy: f64,
        qz: f64,
    ) -> Result<(), String> {
        let pose = validate_flat7_pose(px, py, pz, qw, qx, qy, qz)?;
        self.scene
            .set_mocap_pose_flat_by_name(name, pose)
            .map_err(|e| robotics_err("mocap-set-failed", "mocap", e.to_string()))
    }

    /// Teleport named `<body mocap="true">` and snap its previous pose for episode resets.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = resetMocapPose))]
    pub fn reset_mocap_pose(
        &mut self,
        name: &str,
        px: f64,
        py: f64,
        pz: f64,
        qw: f64,
        qx: f64,
        qy: f64,
        qz: f64,
    ) -> Result<(), String> {
        let pose = validate_flat7_pose(px, py, pz, qw, qx, qy, qz)?;
        self.scene
            .reset_mocap_pose_flat_by_name(name, pose)
            .map_err(|e| robotics_err("mocap-reset-failed", "mocap", e.to_string()))
    }

    /// Cast a single rangefinder ray from named `<site>` along its local `+Z` axis.
    ///
    /// Returns an empty `Vec` on miss, or an 8-element vector
    /// `[geom_id, distance_m, hit_x, hit_y, hit_z, normal_x, normal_y, normal_z]` on hit.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = raycastFromSite))]
    pub fn raycast_from_site(
        &mut self,
        site_name: &str,
        cutoff_m: f64,
        exclude_site_body: bool,
    ) -> Result<Vec<f64>, String> {
        let hit = self
            .scene
            .raycast_from_site(site_name, cutoff_m, exclude_site_body)
            .map_err(|e| robotics_err("raycast-failed", "perception", e.to_string()))?;
        Ok(match hit {
            None => Vec::new(),
            Some(h) => vec![
                h.geom_id as f64,
                h.distance_m,
                h.point_world[0],
                h.point_world[1],
                h.point_world[2],
                h.normal_world[0],
                h.normal_world[1],
                h.normal_world[2],
            ],
        })
    }

    /// Update the live translated-cone normal adhesion pull `[N]` on named colliding geom.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setGeomAdhesion))]
    pub fn set_geom_adhesion(&mut self, geom_name: &str, adhesion_n: f64) -> Result<(), String> {
        let &gid = self.scene.geom_id_by_name.get(geom_name).ok_or_else(|| {
            robotics_err(
                "unknown-geom",
                "control",
                format!("unknown colliding geom {geom_name:?}"),
            )
        })?;
        self.scene
            .world
            .set_geom_adhesion(gid, adhesion_n)
            .map_err(|e| robotics_err("adhesion-failed", "control", e.to_string()))
    }

    /// Update the live 6D local surface velocity (`[vx, vy, vz, wx, wy, wz]`) on named
    /// conveyor/turntable colliding geom.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setGeomSurfaceVelocity))]
    pub fn set_geom_surface_velocity(
        &mut self,
        geom_name: &str,
        vx: f64,
        vy: f64,
        vz: f64,
        wx: f64,
        wy: f64,
        wz: f64,
    ) -> Result<(), String> {
        let &gid = self.scene.geom_id_by_name.get(geom_name).ok_or_else(|| {
            robotics_err(
                "unknown-geom",
                "control",
                format!("unknown colliding geom {geom_name:?}"),
            )
        })?;
        let svel = GeomSurfaceVelocity {
            linear_local: [vx, vy, vz],
            angular_local: [wx, wy, wz],
        };
        self.scene
            .world
            .set_geom_surface_velocity(gid, svel)
            .map_err(|e| robotics_err("surfacevel-failed", "control", e.to_string()))
    }

    /// Toggle a bilateral equality constraint active or inactive at runtime.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setEqualityActive))]
    pub fn set_equality_active(&mut self, eq_index: usize, active: bool) -> Result<(), String> {
        self.scene
            .world
            .set_equality_active(eq_index, active)
            .map_err(|e| robotics_err("equality-toggle-failed", "control", e.to_string()))
    }

    /// Translate the ancestor free-root body of named `link_name` by world delta
    /// `[dx, dy, dz]` `[m]` while paused (MuJoCo paused interactive 3D drag), returning
    /// the updated free-root link index.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = applyPausedDragDelta))]
    pub fn apply_paused_drag_delta(
        &mut self,
        link_name: &str,
        dx: f64,
        dy: f64,
        dz: f64,
    ) -> Result<usize, String> {
        if !(dx.is_finite() && dy.is_finite() && dz.is_finite()) {
            return Err(robotics_err(
                "invalid-drag-delta",
                "control",
                "drag delta components must be finite",
            ));
        }
        let link_idx = self
            .scene
            .link_index_by_name
            .get(link_name)
            .or_else(|| self.scene.welded_link_by_name.get(link_name))
            .copied()
            .ok_or_else(|| {
                robotics_err(
                    "unknown-link",
                    "control",
                    format!("unknown articulated link {link_name:?}"),
                )
            })?;
        let mut perturb = self
            .scene
            .world
            .init_perturb(link_idx, [0.0, 0.0, 0.0], PerturbMode::TRANSLATE)
            .map_err(|e| robotics_err("drag-init-failed", "control", e.to_string()))?;
        perturb.move_translation([dx, dy, dz]);
        let root_idx = self
            .scene
            .world
            .apply_paused_perturb_pose(link_idx, &perturb)
            .map_err(|e| robotics_err("drag-apply-failed", "control", e.to_string()))?;
        self.refresh_link_poses_cache()?;
        self.record_current_history_frame()?;
        Ok(root_idx)
    }

    /// Cast a single 3D viewport selection ray through pixel `(col, row)` of named
    /// MJCF `<camera>` at resolution `(width, height)` (MuJoCo `mjv_select` bridge).
    ///
    /// Returns an empty string `""` on miss, or a canonical JSON object containing
    /// `geom_id`, `geom_name`, `body_id`, `link_index`, `link_name`, `mocap_body`,
    /// `mocap_name`, `distance_m`, `point_world`, `normal_world`, and
    /// `local_grab_point` (ready to pass directly into [`Self::begin_live_drag`]).
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = pickCameraPixel))]
    pub fn pick_camera_pixel(
        &mut self,
        camera_name: &str,
        width: u32,
        height: u32,
        col: u32,
        row: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
    ) -> Result<String, String> {
        let hit = self
            .scene
            .pick_camera_pixel(
                camera_name,
                width,
                height,
                col,
                row,
                cutoff_m,
                exclude_camera_body,
            )
            .map_err(|e| robotics_err("pick-camera-failed", "perception", e.to_string()))?;
        let Some(h) = hit else {
            return Ok(String::new());
        };
        let mut out = String::with_capacity(256);
        let _ = write!(out, "{{\"geom_id\":{},\"geom_name\":", h.geom_id);
        match h.geom_name.as_deref() {
            Some(s) => push_json_str(&mut out, s),
            None => out.push_str("null"),
        }
        let _ = write!(out, ",\"body_id\":{},\"link_index\":", h.body_id);
        match h.link_index {
            Some(i) => {
                let _ = write!(out, "{i}");
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"link_name\":");
        match h.link_name.as_deref() {
            Some(s) => push_json_str(&mut out, s),
            None => out.push_str("null"),
        }
        out.push_str(",\"mocap_body\":");
        match h.mocap_body {
            Some(i) => {
                let _ = write!(out, "{i}");
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"mocap_name\":");
        match h.mocap_name.as_deref() {
            Some(s) => push_json_str(&mut out, s),
            None => out.push_str("null"),
        }
        out.push_str(",\"distance_m\":");
        push_json_f64(&mut out, h.distance_m);
        out.push_str(",\"point_world\":");
        push_json_vec3(&mut out, h.point_world);
        out.push_str(",\"normal_world\":");
        push_json_vec3(&mut out, h.normal_world);
        out.push_str(",\"local_grab_point\":");
        push_json_vec3(&mut out, h.local_grab_point);
        out.push('}');
        Ok(out)
    }

    /// Begin a live inertia-normalized 3D spring-damper drag on named articulated
    /// `link_name` grabbing body-local point `[gx, gy, gz]` `[m]` (MuJoCo
    /// `mjv_applyPerturbForce`). Subsequent calls to [`Self::step_ctrl`],
    /// [`Self::step_ctrl_default`], and [`Self::step_interactive_frame`] fold this
    /// live spring-damper wrench into physics automatically until [`Self::end_live_drag`].
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = beginLiveDrag))]
    pub fn begin_live_drag(
        &mut self,
        link_name: &str,
        gx: f64,
        gy: f64,
        gz: f64,
        translate: bool,
        rotate: bool,
    ) -> Result<(), String> {
        if !(gx.is_finite() && gy.is_finite() && gz.is_finite()) {
            return Err(robotics_err(
                "invalid-grab-point",
                "control",
                "local grab point coordinates must be finite",
            ));
        }
        let mode = match (translate, rotate) {
            (true, true) => PerturbMode::BOTH,
            (true, false) => PerturbMode::TRANSLATE,
            (false, true) => PerturbMode::ROTATE,
            (false, false) => {
                return Err(robotics_err(
                    "invalid-drag-mode",
                    "control",
                    "beginLiveDrag requires translate and/or rotate enabled",
                ));
            }
        };
        let link_idx = self
            .scene
            .link_index_by_name
            .get(link_name)
            .or_else(|| self.scene.welded_link_by_name.get(link_name))
            .copied()
            .ok_or_else(|| {
                robotics_err(
                    "unknown-link",
                    "control",
                    format!("unknown articulated link {link_name:?}"),
                )
            })?;
        let state = self
            .scene
            .world
            .init_perturb(link_idx, [gx, gy, gz], mode)
            .map_err(|e| robotics_err("drag-init-failed", "control", e.to_string()))?;
        self.active_drag = Some((link_idx, state, PerturbConfig::default()));
        Ok(())
    }

    /// Translate the active live 3D drag target by world delta `[dx, dy, dz]` `[m]`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = moveLiveDrag))]
    pub fn move_live_drag(&mut self, dx: f64, dy: f64, dz: f64) -> Result<(), String> {
        if !(dx.is_finite() && dy.is_finite() && dz.is_finite()) {
            return Err(robotics_err(
                "invalid-drag-delta",
                "control",
                "drag translation delta must be finite",
            ));
        }
        let Some((_, ref mut state, _)) = self.active_drag else {
            return Err(robotics_err(
                "no-active-drag",
                "control",
                "cannot moveLiveDrag before beginLiveDrag",
            ));
        };
        state.move_translation([dx, dy, dz]);
        Ok(())
    }

    /// Rotate the active live 3D drag target about world axis `[ax, ay, az]` by
    /// `angle_rad`, clamped smoothly within `±90°` of the grabbed body's live
    /// orientation along the shortest `SO(3)` geodesic.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = rotateLiveDrag))]
    pub fn rotate_live_drag(
        &mut self,
        ax: f64,
        ay: f64,
        az: f64,
        angle_rad: f64,
    ) -> Result<(), String> {
        if !(ax.is_finite() && ay.is_finite() && az.is_finite() && angle_rad.is_finite()) {
            return Err(robotics_err(
                "invalid-drag-rotation",
                "control",
                "drag rotation axis and angle must be finite",
            ));
        }
        let norm = (ax * ax + ay * ay + az * az).sqrt();
        if norm <= 1.0e-12 {
            return Err(robotics_err(
                "invalid-drag-rotation",
                "control",
                "drag rotation axis must be non-zero",
            ));
        }
        let Some((link_idx, ref mut state, cfg)) = self.active_drag else {
            return Err(robotics_err(
                "no-active-drag",
                "control",
                "cannot rotateLiveDrag before beginLiveDrag",
            ));
        };
        let q = self
            .scene
            .link_quat_wxyz(link_idx)
            .map_err(|e| robotics_err("fk-failed", "control", e.to_string()))?;
        state.move_rotation_clamped(
            [ax / norm, ay / norm, az / norm],
            angle_rad,
            q,
            cfg.max_rotation_rad,
        );
        Ok(())
    }

    /// Release any active live 3D drag perturbation.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = endLiveDrag))]
    pub fn end_live_drag(&mut self) {
        self.active_drag = None;
    }

    /// Whether a live 3D spring-damper drag perturbation is currently active.
    #[must_use]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = isLiveDragActive))]
    pub fn is_live_drag_active(&self) -> bool {
        self.active_drag.is_some()
    }

    /// Number of active contacts from the most recently committed physics substep.
    #[must_use]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = lastContactCount))]
    pub fn last_contact_count(&self) -> usize {
        self.scene.world.last_contacts().len()
    }

    /// Flat contact telemetry buffer from the most recently committed physics substep:
    /// `13 * ncon` `f64`s packed as
    /// `[geom_a, geom_b, px, py, pz, nx, ny, nz, normal_force_n, ft1_n, ft2_n, slip_speed_m_s, distance_m, ...]`
    /// (using `-1.0` when `geom_a`/`geom_b` is `None`).
    #[must_use]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = lastContactsFlat))]
    pub fn last_contacts_flat(&self) -> Vec<f64> {
        let contacts = self.scene.world.last_contacts();
        let mut out = Vec::with_capacity(contacts.len() * 13);
        for c in contacts {
            out.push(c.geom_a.map_or(-1.0, |g| g as f64));
            out.push(c.geom_b.map_or(-1.0, |g| g as f64));
            out.push(c.position[0]);
            out.push(c.position[1]);
            out.push(c.position[2]);
            out.push(c.normal[0]);
            out.push(c.normal[1]);
            out.push(c.normal[2]);
            out.push(c.normal_force_n);
            out.push(c.friction_force[0]);
            out.push(c.friction_force[1]);
            out.push(c.slip_speed_m_s);
            out.push(c.distance_m);
        }
        out
    }

    /// Return `[px, py, pz, qw, qx, qy, qz]` world pose of a named body (`"world"`,
    /// articulated link, `fusestatic`-welded child, or kinematic mocap body).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = bodyPose))]
    pub fn body_pose(&mut self, name: &str) -> Result<Vec<f64>, String> {
        let p = self
            .scene
            .body_pose_flat_by_name(name)
            .map_err(|e| robotics_err("body-pose-failed", "query", e.to_string()))?;
        Ok(p.to_vec())
    }

    /// Return `[px, py, pz, qw, qx, qy, qz]` world pose of a named colliding geom.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = geomPose))]
    pub fn geom_pose(&mut self, name: &str) -> Result<Vec<f64>, String> {
        let p = self
            .scene
            .geom_pose_flat_by_name(name)
            .map_err(|e| robotics_err("geom-pose-failed", "query", e.to_string()))?;
        Ok(p.to_vec())
    }

    /// Return `[px, py, pz, qw, qx, qy, qz]` world pose of a named `<site>`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = sitePose))]
    pub fn site_pose(&mut self, name: &str) -> Result<Vec<f64>, String> {
        let p = self
            .scene
            .site_pose_flat_by_name(name)
            .map_err(|e| robotics_err("site-pose-failed", "query", e.to_string()))?;
        Ok(p.to_vec())
    }

    /// Return `[px, py, pz, qw, qx, qy, qz]` live world pose of a named MJCF `<camera>`,
    /// honoring all five MuJoCo tracking modes (`Fixed`, `Track`, `TrackCom`, `TargetBody`,
    /// `TargetBodyCom`) and live mocap mounts for Three.js / WebGL viewport sync.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = cameraPose))]
    pub fn camera_pose(&mut self, camera_name: &str) -> Result<Vec<f64>, String> {
        let p = self
            .scene
            .camera_pose_flat_by_name(camera_name)
            .map_err(|e| robotics_err("camera-pose-failed", "query", e.to_string()))?;
        Ok(p.to_vec())
    }

    /// Return canonical JSON metadata for a named MJCF `<camera>`:
    /// `{"name":...,"mode":...,"target_body":...,"fovy_rad":...,"ipd_m":...,"orthographic":...,"resolution":...}`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = cameraInfoJson))]
    pub fn camera_info_json(&self, camera_name: &str) -> Result<String, String> {
        let info = self
            .scene
            .camera_info_by_name(camera_name)
            .map_err(|e| robotics_err("camera-info-failed", "query", e.to_string()))?;
        let mode_str = match info.mode {
            CameraTrackingMode::Fixed => "fixed",
            CameraTrackingMode::Track => "track",
            CameraTrackingMode::TrackCom => "trackcom",
            CameraTrackingMode::TargetBody => "targetbody",
            CameraTrackingMode::TargetBodyCom => "targetbodycom",
        };
        let mut out = String::with_capacity(192);
        out.push_str("{\"name\":");
        if let Some(ref name) = info.name {
            push_json_str(&mut out, name);
        } else {
            out.push_str("null");
        }
        out.push_str(",\"mode\":");
        push_json_str(&mut out, mode_str);
        out.push_str(",\"target_body\":");
        if let Some(ref tb) = info.target_body {
            push_json_str(&mut out, tb);
        } else {
            out.push_str("null");
        }
        let _ = write!(
            out,
            ",\"fovy_rad\":{},\"ipd_m\":{},\"orthographic\":{},\"resolution\":",
            info.fovy_rad, info.ipd_m, info.orthographic
        );
        if let Some([w, h]) = info.resolution {
            let _ = write!(out, "[{w},{h}]");
        } else {
            out.push_str("null");
        }
        out.push('}');
        Ok(out)
    }

    /// Run a non-mutating forward-vs-inverse algebraic consistency self-check
    /// (MuJoCo `mj_fwdinv`) under `ctrl` at step `dt_s`, returning
    /// `[linf_abs_err, l2_abs_err, rel_err]`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = checkFwdinv))]
    pub fn check_fwdinv(&mut self, dt_s: f64, ctrl: &[f64]) -> Result<Vec<f64>, String> {
        let audit = self
            .scene
            .check_fwdinv(dt_s, ctrl, 1.0e-6)
            .map_err(|e| robotics_err("fwdinv-failed", "audit", e.to_string()))?;
        Ok(vec![
            audit.receipt.linf_abs_err,
            audit.receipt.l2_abs_err,
            audit.receipt.rel_err,
        ])
    }

    /// Evaluate a spherical foveal tactile `TouchGridSensor` anchored at named
    /// `<site name="site_name"/>` over the most recently committed substep's contacts,
    /// returning a flat `channels * n_el * n_az` `f64` buffer.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = evaluateTouchGridAtSite))]
    pub fn evaluate_touch_grid_at_site(
        &mut self,
        site_name: &str,
        n_az: usize,
        n_el: usize,
        fov_az_rad: f64,
        fov_el_rad: f64,
        gamma: f64,
        channels: usize,
        bilinear: bool,
        contact_frame: bool,
    ) -> Result<Vec<f64>, String> {
        let &site_idx = self.scene.site_index_by_name.get(site_name).ok_or_else(|| {
            robotics_err(
                "unknown-site",
                "tactile",
                format!("unknown site {site_name:?}"),
            )
        })?;
        let owner_body = self.scene.sensor_bank.scene.sites[site_idx].body;
        let desc = TouchGridDescriptor {
            name: site_name.to_owned(),
            target: TouchGridTarget::Body(RoboticsWorld::tactile_body_id(owner_body)),
            n_az,
            n_el,
            fov_az_rad,
            fov_el_rad,
            gamma,
            channels,
            deposition: if bilinear {
                TouchGridDeposition::Bilinear
            } else {
                TouchGridDeposition::NearestBin
            },
            wrench_frame: if contact_frame {
                TouchGridWrenchFrame::ContactFrame
            } else {
                TouchGridWrenchFrame::SiteFrame
            },
        };
        let sensor = TouchGridSensor::new(desc)
            .map_err(|e| robotics_err("touch-grid-invalid", "tactile", e.to_string()))?;
        let mut out = vec![0.0_f64; sensor.output_len()];
        let _receipt = self
            .scene
            .evaluate_touch_grid_at_site(site_name, &sensor, &mut out)
            .map_err(|e| robotics_err("touch-grid-failed", "tactile", e.to_string()))?;
        Ok(out)
    }

    /// Evaluate a flat rectangular vertex-based tactile taxel grid (`nx × ny` taxels on
    /// local `z = plane_z` over `[-half_x, +half_x] × [-half_y, +half_y]`) anchored at
    /// named MJCF/URDF `<site name="site_name"/>` against colliding primitives,
    /// `ParametricSdf`, and `OctreeSdf` geoms.
    ///
    /// Returns planar `[depth[0..n]]` (`with_slip == false`) or
    /// `[depth[0..n], slip_t1[0..n], slip_t2[0..n]]` (`with_slip == true`).
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = evaluateTactileTaxelsAtSite))]
    pub fn evaluate_tactile_taxels_at_site(
        &mut self,
        site_name: &str,
        nx: usize,
        ny: usize,
        half_x: f64,
        half_y: f64,
        plane_z: f64,
        with_slip: bool,
    ) -> Result<Vec<f64>, String> {
        self.scene
            .evaluate_flat_tactile_patch_at_site(
                site_name, nx, ny, half_x, half_y, plane_z, with_slip,
            )
            .map_err(|e| robotics_err("tactile-taxels-failed", "tactile", e.to_string()))
    }

    /// Update live world-frame gravity acceleration `[gx, gy, gz]` `[m/s²]`
    /// without rebuilding the scene (waking any sleeping trees when changed).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setGravity))]
    pub fn set_gravity(&mut self, gx: f64, gy: f64, gz: f64) -> Result<(), String> {
        self.scene
            .world
            .set_gravity([gx, gy, gz])
            .map_err(|e| robotics_err("set-gravity-failed", "config", e.to_string()))
    }

    /// Read effective 5-tuple friction `[slide1, slide2, spin, roll1, roll2]` of named colliding geom.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = geomFriction))]
    pub fn geom_friction(&self, geom_name: &str) -> Result<Vec<f64>, String> {
        let &gid = self
            .scene
            .geom_id_by_name
            .get(geom_name)
            .ok_or_else(|| {
                robotics_err(
                    "unknown-geom",
                    "query",
                    format!("unknown colliding geom {geom_name:?}"),
                )
            })?;
        let fric = self
            .scene
            .world
            .geom_friction(gid)
            .ok_or_else(|| robotics_err("unknown-geom", "query", "geom_id out of range"))?;
        Ok(fric.to_vec())
    }

    /// Update isotropic Coulomb sliding friction `mu >= 0` on named colliding geom at runtime.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setGeomSlidingFriction))]
    pub fn set_geom_sliding_friction(&mut self, geom_name: &str, mu: f64) -> Result<(), String> {
        let &gid = self
            .scene
            .geom_id_by_name
            .get(geom_name)
            .ok_or_else(|| {
                robotics_err(
                    "unknown-geom",
                    "config",
                    format!("unknown colliding geom {geom_name:?}"),
                )
            })?;
        self.scene
            .world
            .set_geom_sliding_friction(gid, mu)
            .map_err(|e| robotics_err("set-friction-failed", "config", e.to_string()))
    }

    /// Read effective primary scalar gain (`kp` / motor gain / `kv`) of named MJCF actuator.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = actuatorGain))]
    pub fn actuator_gain(&self, actuator_name: &str) -> Result<f64, String> {
        let idx = self
            .scene
            .actuator_index_by_name(actuator_name)
            .ok_or_else(|| {
                robotics_err(
                    "unknown-actuator",
                    "query",
                    format!("unknown actuator {actuator_name:?}"),
                )
            })?;
        self.scene.actuator_gain(idx).ok_or_else(|| {
            robotics_err(
                "unsupported-actuator",
                "query",
                format!("actuator {actuator_name:?} does not expose a scalar gain"),
            )
        })
    }

    /// Read effective velocity damping gain `kv >= 0` of named MJCF actuator.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = actuatorKv))]
    pub fn actuator_kv(&self, actuator_name: &str) -> Result<f64, String> {
        let idx = self
            .scene
            .actuator_index_by_name(actuator_name)
            .ok_or_else(|| {
                robotics_err(
                    "unknown-actuator",
                    "query",
                    format!("unknown actuator {actuator_name:?}"),
                )
            })?;
        self.scene.actuator_kv(idx).ok_or_else(|| {
            robotics_err(
                "unsupported-actuator",
                "query",
                format!("actuator {actuator_name:?} does not expose a kv gain"),
            )
        })
    }

    /// Update primary scalar gain (`kp` / motor gain / `kv`) of named MJCF actuator at runtime.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setActuatorGain))]
    pub fn set_actuator_gain(&mut self, actuator_name: &str, gain: f64) -> Result<(), String> {
        let idx = self
            .scene
            .actuator_index_by_name(actuator_name)
            .ok_or_else(|| {
                robotics_err(
                    "unknown-actuator",
                    "config",
                    format!("unknown actuator {actuator_name:?}"),
                )
            })?;
        self.scene
            .set_actuator_gain(idx, gain)
            .map_err(|e| robotics_err("set-actuator-gain-failed", "config", e.to_string()))
    }

    /// Update velocity damping gain `kv >= 0` of named MJCF actuator at runtime.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setActuatorKv))]
    pub fn set_actuator_kv(&mut self, actuator_name: &str, kv: f64) -> Result<(), String> {
        let idx = self
            .scene
            .actuator_index_by_name(actuator_name)
            .ok_or_else(|| {
                robotics_err(
                    "unknown-actuator",
                    "config",
                    format!("unknown actuator {actuator_name:?}"),
                )
            })?;
        self.scene
            .set_actuator_kv(idx, kv)
            .map_err(|e| robotics_err("set-actuator-kv-failed", "config", e.to_string()))
    }

    /// Update the ambient uniform aerodynamic/hydrodynamic fluid medium
    /// (`density_kg_m3`, `viscosity_pa_s`, `wind_world_m_s = [wx, wy, wz]`) at
    /// runtime (waking sleeping trees when wind or medium activity changes).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setFluidMedium))]
    pub fn set_fluid_medium(
        &mut self,
        density_kg_m3: f64,
        viscosity_pa_s: f64,
        wx: f64,
        wy: f64,
        wz: f64,
    ) -> Result<(), String> {
        self.scene
            .set_fluid_medium_params(density_kg_m3, viscosity_pa_s, [wx, wy, wz])
            .map_err(|e| robotics_err("set-fluid-medium-failed", "config", e.to_string()))
    }

    /// Return the active ambient fluid medium as canonical JSON:
    /// `{"density_kg_m3":..,"viscosity_pa_s":..,"wind_m_s":[wx,wy,wz]}`.
    #[must_use]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = fluidMediumJson))]
    pub fn fluid_medium_json(&self) -> String {
        let (density, viscosity, wind) = self.scene.fluid_medium_params();
        let mut out = String::with_capacity(96);
        let _ = write!(
            out,
            "{{\"density_kg_m3\":{},\"viscosity_pa_s\":{},\"wind_m_s\":[{},{},{}]}}",
            density, viscosity, wind[0], wind[1], wind[2],
        );
        out
    }

    /// Return canonical JSON encoding all parsed MJCF `<custom>` metadata:
    /// `{"numeric":{...},"text":{...},"tuple":{...}}`.
    #[must_use]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = customDataJson))]
    pub fn custom_data_json(&self) -> String {
        serialize_custom_data_json(&self.scene)
    }

    /// Phase 1 of a MuJoCo-style split step (`mj_step1`): prepare kinematics,
    /// broadphase, and contacts at step duration `dt_s` without advancing committed
    /// state, returning the detected contact count so JS/TS controllers can inspect
    /// poses/sensors before calling [`Self::step2_ctrl`].
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = step1))]
    pub fn step1(&mut self, dt_s: f64) -> Result<usize, String> {
        let prep = self
            .scene
            .step1(dt_s)
            .map_err(|e| robotics_err("step1-failed", "step", e.to_string()))?;
        Ok(prep.detected_contacts.len())
    }

    /// Phase 2 of a MuJoCo-style split step (`mj_step2`): evaluate compiled actuators
    /// under `ctrl`, finish the prepared substep from [`Self::step1`], advance the
    /// scrub history ring, and return the updated total step count.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = step2Ctrl))]
    pub fn step2_ctrl(&mut self, ctrl: &[f64]) -> Result<u64, String> {
        let _rep = self
            .scene
            .step2_ctrl(ctrl, &[])
            .map_err(|e| robotics_err("step2-failed", "step", e.to_string()))?;
        self.steps = self.steps.saturating_add(1);
        self.refresh_link_poses_cache()?;
        self.record_delayed_sensors_if_active()?;
        self.record_current_history_frame()?;
        Ok(self.steps)
    }

    /// Compute the exact analytical smooth velocity Jacobian `qDeriv` (`nv × nv`,
    /// row-major, MuJoCo `mjd_smooth_vel`) at the current state and control `ctrl`
    /// without mutating committed state.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = smoothVelJacobianFlat))]
    pub fn smooth_vel_jacobian_flat(&mut self, dt_s: f64, ctrl: &[f64]) -> Result<Vec<f64>, String> {
        let jac = self
            .scene
            .smooth_vel_jacobian(dt_s, ctrl, SmoothVelJacobianConfig::default())
            .map_err(|e| robotics_err("smooth-vel-jac-failed", "derivatives", e.to_string()))?;
        Ok(jac.dense)
    }

    /// Compute non-mutating discrete-time finite-difference state-transition Jacobians
    /// `(A, B [, C, D])` (MuJoCo `mjd_transitionFD`) serialized as canonical JSON:
    /// `{"nx":..,"nv":..,"na":..,"nu":..,"ns":..,"a":[..],"b":[..],"c":[..]|null,"d":[..]|null}`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = transitionFdJson))]
    pub fn transition_fd_json(
        &mut self,
        dt_s: f64,
        ctrl: &[f64],
        eps: f64,
        centered: bool,
        include_sensors: bool,
    ) -> Result<String, String> {
        let cfg = TransitionFdConfig {
            eps,
            centered,
            include_sensors,
        };
        let lin = self
            .scene
            .transition_fd(dt_s, ctrl, cfg)
            .map_err(|e| robotics_err("transition-fd-failed", "derivatives", e.to_string()))?;
        let mut out = String::with_capacity((lin.a.len() + lin.b.len()) * 16 + 128);
        let _ = write!(
            out,
            "{{\"nx\":{},\"nv\":{},\"na\":{},\"nu\":{},\"ns\":{},\"a\":",
            lin.nx, lin.nv, lin.na, lin.nu, lin.ns
        );
        push_json_f64_array(&mut out, &lin.a);
        out.push_str(",\"b\":");
        push_json_f64_array(&mut out, &lin.b);
        out.push_str(",\"c\":");
        match lin.c.as_deref() {
            Some(c) => push_json_f64_array(&mut out, c),
            None => out.push_str("null"),
        }
        out.push_str(",\"d\":");
        match lin.d.as_deref() {
            Some(d) => push_json_f64_array(&mut out, d),
            None => out.push_str("null"),
        }
        out.push('}');
        Ok(out)
    }

    /// Compute non-mutating contact-consistent discrete inverse-dynamics Jacobians
    /// `(DfDq, DfDv, DfDa [, DsDq, DsDv, DsDa])` (MuJoCo `mjd_inverseFD`) serialized
    /// as canonical JSON.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = inverseFdJson))]
    pub fn inverse_fd_json(
        &mut self,
        dt_s: f64,
        ctrl: &[f64],
        qacc: &[f64],
        eps: f64,
        centered: bool,
        include_sensors: bool,
    ) -> Result<String, String> {
        let cfg = InverseFdConfig {
            eps,
            centered,
            include_sensors,
        };
        let jac = self
            .scene
            .inverse_fd(dt_s, ctrl, qacc, cfg)
            .map_err(|e| robotics_err("inverse-fd-failed", "derivatives", e.to_string()))?;
        let mut out = String::with_capacity(jac.df_da.len() * 48 + 128);
        let _ = write!(out, "{{\"nv\":{},\"ns\":{},\"df_dq\":", jac.nv, jac.ns);
        push_json_f64_array(&mut out, &jac.df_dq);
        out.push_str(",\"df_dv\":");
        push_json_f64_array(&mut out, &jac.df_dv);
        out.push_str(",\"df_da\":");
        push_json_f64_array(&mut out, &jac.df_da);
        out.push_str(",\"ds_dq\":");
        match jac.ds_dq.as_deref() {
            Some(m) => push_json_f64_array(&mut out, m),
            None => out.push_str("null"),
        }
        out.push_str(",\"ds_dv\":");
        match jac.ds_dv.as_deref() {
            Some(m) => push_json_f64_array(&mut out, m),
            None => out.push_str("null"),
        }
        out.push_str(",\"ds_da\":");
        match jac.ds_da.as_deref() {
            Some(m) => push_json_f64_array(&mut out, m),
            None => out.push_str("null"),
        }
        out.push('}');
        Ok(out)
    }

    /// Return the row-major `6 × nv` world-frame spatial Jacobian `[J_lin (3×nv); J_ang (3×nv)]`
    /// at named body `name` (MuJoCo `mj_jacBody`, exact for welded children).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = bodyJacobianFlat))]
    pub fn body_jacobian_flat(&mut self, name: &str) -> Result<Vec<f64>, String> {
        let jac = self
            .scene
            .body_jacobian_by_name(name)
            .map_err(|e| robotics_err("body-jacobian-failed", "query", e.to_string()))?;
        Ok(spatial_jacobian_to_row_major(&jac))
    }

    /// Return the row-major `6 × nv` world-frame spatial Jacobian `[J_lin (3×nv); J_ang (3×nv)]`
    /// at named `<site>` (MuJoCo `mj_jacSite`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = siteJacobianFlat))]
    pub fn site_jacobian_flat(&mut self, name: &str) -> Result<Vec<f64>, String> {
        let jac = self
            .scene
            .site_jacobian_by_name(name)
            .map_err(|e| robotics_err("site-jacobian-failed", "query", e.to_string()))?;
        Ok(spatial_jacobian_to_row_major(&jac))
    }

    /// Return the row-major `6 × nv` Jacobian time derivative `dJ/dt` at named `<site>`
    /// (MuJoCo `mj_jacDot`, for OSC/WBC `x_ddot = J * qacc + J_dot * qvel`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = siteJacobianDotFlat))]
    pub fn site_jacobian_dot_flat(&mut self, name: &str) -> Result<Vec<f64>, String> {
        let jdot = self
            .scene
            .site_jacobian_dot_by_name(name)
            .map_err(|e| robotics_err("site-jacobian-dot-failed", "query", e.to_string()))?;
        Ok(spatial_jacobian_to_row_major(&jdot))
    }

    /// Return the row-major `6 × nv` world-frame spatial Jacobian at named colliding `<geom>`
    /// (MuJoCo `mj_jacGeom`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = geomJacobianFlat))]
    pub fn geom_jacobian_flat(&mut self, name: &str) -> Result<Vec<f64>, String> {
        let jac = self
            .scene
            .geom_jacobian_by_name(name)
            .map_err(|e| robotics_err("geom-jacobian-failed", "query", e.to_string()))?;
        Ok(spatial_jacobian_to_row_major(&jac))
    }

    /// Return the row-major `3 × nv` world-frame subtree center-of-mass Jacobian `J_com`
    /// for named articulated body (MuJoCo `mj_jacSubtreeCom`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = subtreeComJacobianFlat))]
    pub fn subtree_com_jacobian_flat(&mut self, body_name: &str) -> Result<Vec<f64>, String> {
        let cols = self
            .scene
            .subtree_com_jacobian_by_name(body_name)
            .map_err(|e| robotics_err("subtree-com-jac-failed", "query", e.to_string()))?;
        Ok(cols_3xnv_to_row_major(&cols))
    }

    /// Return the row-major `3 × nv` centroidal angular momentum matrix `H_G` about
    /// `subtree_com[body_name]` (MuJoCo `mj_angmomMat`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = subtreeAngmomMatrixFlat))]
    pub fn subtree_angmom_matrix_flat(&mut self, body_name: &str) -> Result<Vec<f64>, String> {
        let cols = self
            .scene
            .subtree_angmom_matrix_by_name(body_name)
            .map_err(|e| robotics_err("subtree-angmom-failed", "query", e.to_string()))?;
        Ok(cols_3xnv_to_row_major(&cols))
    }

    /// Return the row-major `nv × nv` symmetric positive-definite mass matrix `M(q)`
    /// including link inertias, joint armature, and reflected tendon armature (MuJoCo `mj_fullM`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = fullMassMatrix))]
    pub fn full_mass_matrix(&mut self) -> Result<Vec<f64>, String> {
        self.scene
            .full_mass_matrix()
            .map_err(|e| robotics_err("full-mass-failed", "query", e.to_string()))
    }

    /// Solve `M(q) x = rhs` for `x = M(q)⁻¹ rhs` (MuJoCo `mj_solveM`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = solveMassMatrix))]
    pub fn solve_mass_matrix(&mut self, rhs: &[f64]) -> Result<Vec<f64>, String> {
        self.scene
            .solve_mass_matrix(rhs)
            .map_err(|e| robotics_err("solve-mass-failed", "query", e.to_string()))
    }

    /// Return generalized bias forces `qfrc_bias = C(q, v) v + g(q)` (MuJoCo `qfrc_bias`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = biasForces))]
    pub fn bias_forces(&mut self) -> Result<Vec<f64>, String> {
        self.scene
            .bias_forces()
            .map_err(|e| robotics_err("bias-forces-failed", "query", e.to_string()))
    }

    /// Evaluate smooth inverse dynamics `τ = M(q) qacc + C(q, v) v + g(q)` (MuJoCo `mj_rne`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = inverseDynamicsRne))]
    pub fn inverse_dynamics_rne(&mut self, qacc: &[f64]) -> Result<Vec<f64>, String> {
        self.scene
            .inverse_dynamics_rne(qacc)
            .map_err(|e| robotics_err("rne-failed", "query", e.to_string()))
    }

    /// Export the live scene (synchronized via `mj_copyBack`, optionally including
    /// a `"live_state"` `<keyframe>` with current `(time, qpos, qvel, act, mpos, mquat)`)
    /// to canonical radian MJCF XML.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = exportMjcf))]
    pub fn export_mjcf(&self, include_live_keyframe: bool) -> Result<String, String> {
        self.scene
            .export_mjcf_str(include_live_keyframe)
            .map_err(|e| robotics_err("mjcf-export-failed", "export", e.to_string()))
    }

    /// Export the live scene and any retained binary assets to a self-contained,
    /// deterministic `STORED` `.mjz` archive (`model.xml` + `assets/*`) suitable for
    /// lossless re-import via [`Self::from_mjz`].
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = exportMjz))]
    pub fn export_mjz(&self, include_live_keyframe: bool) -> Result<Vec<u8>, String> {
        let (bytes, _receipt) = self
            .scene
            .export_mjz_bytes("model.xml", include_live_keyframe, ZipReadLimits::default())
            .map_err(|e| robotics_err("mjz-export-failed", "export", e.to_string()))?;
        Ok(bytes)
    }

    /// Attach a canonical real-world robotics actuator preset (a name in
    /// `DrivetrainSpec::PRESET_NAMES`, such as `"unitree_g1_7520_22"` for the G1's knee) to a
    /// named joint or body, resizing the built-in `SimHistory` ring to preserve 0-ULP timeline
    /// scrubbing across drivetrain states.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = attachDrivetrainPreset))]
    pub fn attach_drivetrain_preset(
        &mut self,
        joint_or_body_name: &str,
        preset_name: &str,
    ) -> Result<usize, String> {
        let id = self
            .scene
            .add_joint_drivetrain_preset_by_name(joint_or_body_name, preset_name)
            .map_err(|e| robotics_err("drivetrain-attach-failed", "drivetrain", e.to_string()))?;
        self.rebuild_history_for_current_state()?;
        Ok(id)
    }

    /// Number of electromechanical joint drivetrains attached to this scene.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = drivetrainCount))]
    #[must_use]
    pub fn drivetrain_count(&self) -> usize {
        self.scene.drivetrain_count()
    }

    /// Command desired output joint torque/force `[N·m]` (or `[N]`) for drivetrain `idx`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setDrivetrainTorqueCommand))]
    pub fn set_drivetrain_torque_command(
        &mut self,
        idx: usize,
        joint_torque_nm: f64,
    ) -> Result<(), String> {
        if !joint_torque_nm.is_finite() {
            return Err(robotics_err(
                "invalid-drivetrain-command",
                "drivetrain",
                "joint_torque_nm must be finite",
            ));
        }
        self.scene
            .set_drivetrain_command(idx, DrivetrainCommand::JointTorque(joint_torque_nm))
            .map_err(|e| robotics_err("drivetrain-command-failed", "drivetrain", e.to_string()))
    }

    /// Command direct motor q-axis current `[A]` for drivetrain `idx`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setDrivetrainCurrentCommand))]
    pub fn set_drivetrain_current_command(
        &mut self,
        idx: usize,
        motor_current_a: f64,
    ) -> Result<(), String> {
        if !motor_current_a.is_finite() {
            return Err(robotics_err(
                "invalid-drivetrain-command",
                "drivetrain",
                "motor_current_a must be finite",
            ));
        }
        self.scene
            .set_drivetrain_command(idx, DrivetrainCommand::MotorCurrentA(motor_current_a))
            .map_err(|e| robotics_err("drivetrain-command-failed", "drivetrain", e.to_string()))
    }

    /// Command a joint-side or motor-encoder-side PD + feedforward servo on drivetrain `idx`.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setDrivetrainPdCommand))]
    pub fn set_drivetrain_pd_command(
        &mut self,
        idx: usize,
        target_q: f64,
        target_qd: f64,
        kp: f64,
        kd: f64,
        ff_torque: f64,
        motor_encoder_side: bool,
    ) -> Result<(), String> {
        if !(target_q.is_finite()
            && target_qd.is_finite()
            && kp.is_finite()
            && kp >= 0.0
            && kd.is_finite()
            && kd >= 0.0
            && ff_torque.is_finite())
        {
            return Err(robotics_err(
                "invalid-drivetrain-command",
                "drivetrain",
                "PD command requires finite targets/ff and nonnegative kp, kd",
            ));
        }
        let cmd = if motor_encoder_side {
            DrivetrainCommand::MotorEncoderPd {
                target_q,
                target_qd,
                kp_joint: kp,
                kd_joint: kd,
                ff_torque,
            }
        } else {
            DrivetrainCommand::JointPd {
                target_q,
                target_qd,
                kp,
                kd,
                ff_torque,
            }
        };
        self.scene
            .set_drivetrain_command(idx, cmd)
            .map_err(|e| robotics_err("drivetrain-command-failed", "drivetrain", e.to_string()))
    }

    /// Command closed-loop dual-encoder / strain-gauge joint torque-feedback impedance servo
    /// (Albu-Schäffer / KUKA LBR iiwa / Tesla Optimus active backdrivability, friction/KTE
    /// rejection, and flexspline resonance damping) on drivetrain `idx`.
    #[cfg_attr(
        target_arch = "wasm32",
        wasm_bindgen(js_name = setDrivetrainTorqueFeedbackPdCommand)
    )]
    #[allow(clippy::too_many_arguments)]
    pub fn set_drivetrain_torque_feedback_pd_command(
        &mut self,
        idx: usize,
        target_q: f64,
        target_qd: f64,
        kp: f64,
        kd: f64,
        ff_torque: f64,
        torque_fb_gain: f64,
        torque_damp_s: f64,
    ) -> Result<(), String> {
        let cmd = DrivetrainCommand::TorqueFeedbackPd {
            target_q,
            target_qd,
            kp,
            kd,
            ff_torque,
            torque_fb_gain,
            torque_damp_s,
        };
        cmd.validate()
            .map_err(|e| robotics_err("invalid-drivetrain-command", "drivetrain", e.to_string()))?;
        self.scene
            .set_drivetrain_command(idx, cmd)
            .map_err(|e| robotics_err("drivetrain-command-failed", "drivetrain", e.to_string()))
    }

    /// Engage the actuator's power-off spring-applied electromagnetic mechanical holding
    /// brake on drivetrain `idx` (`0 W` electrical draw; slips deterministically under
    /// exact Moreau stick-slip if external load exceeds `holding_brake_torque_nm`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setDrivetrainBrakeHold))]
    pub fn set_drivetrain_brake_hold(&mut self, idx: usize) -> Result<(), String> {
        self.scene
            .set_drivetrain_command(idx, DrivetrainCommand::BrakeHold)
            .map_err(|e| robotics_err("drivetrain-command-failed", "drivetrain", e.to_string()))
    }

    /// Export live electromechanical state & last-step telemetry for drivetrain `idx` as canonical JSON.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = drivetrainTelemetryJson))]
    pub fn drivetrain_telemetry_json(&self, idx: usize) -> Result<String, String> {
        let st = self.scene.drivetrain_state(idx).ok_or_else(|| {
            robotics_err(
                "drivetrain-index-out-of-range",
                "drivetrain",
                format!("drivetrain index {idx} out of range"),
            )
        })?;
        Ok(serialize_drivetrain_telemetry_json(
            idx,
            st,
            self.scene.last_drivetrain_receipt(idx),
        ))
    }

    /// Attach a canonical humanoid battery pack / regenerative DC bus preset
    /// (`"optimus_52v_pack"`, `"unitree_g1_48v_pack"`) at `initial_soc_fraction` in `[0, 1]`,
    /// automatically resizing the internal `SimHistory` ring for 0-ULP timeline scrubbing.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = attachSharedDcBusPreset))]
    pub fn attach_shared_dc_bus_preset(
        &mut self,
        preset_name: &str,
        initial_soc_fraction: f64,
    ) -> Result<(), String> {
        if !(initial_soc_fraction.is_finite() && (0.0..=1.0).contains(&initial_soc_fraction)) {
            return Err(robotics_err(
                "invalid-shared-dc-bus-soc",
                "drivetrain",
                "initial_soc_fraction must be finite and lie in [0, 1]",
            ));
        }
        self.scene
            .set_shared_dc_bus_preset(preset_name, initial_soc_fraction)
            .map_err(|e| robotics_err("shared-dc-bus-attach-failed", "drivetrain", e.to_string()))?;
        self.rebuild_history_for_current_state()
    }

    /// Export live shared DC battery bus state & last-step energy telemetry as canonical JSON.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = sharedDcBusTelemetryJson))]
    pub fn shared_dc_bus_telemetry_json(&self) -> Result<String, String> {
        Ok(serialize_shared_dc_bus_telemetry_json(
            self.scene.shared_dc_bus_state(),
            self.scene.last_shared_dc_bus_receipt(),
        ))
    }

    /// Attach a canonical coupled 2-DoF parallel/differential actuator preset
    /// (`"optimus_linear_ankle_pair"`, `"optimus_linear_wrist_pair"`,
    /// `"unitree_g1_parallel_ankle"`, `"unitree_g1_parallel_waist"`) onto two named revolute
    /// joints, resizing the built-in `SimHistory` ring for 0-ULP timeline scrubbing.
    #[cfg_attr(
        target_arch = "wasm32",
        wasm_bindgen(js_name = attachDifferentialDrivetrainPreset)
    )]
    pub fn attach_differential_drivetrain_preset(
        &mut self,
        joint_or_body_a: &str,
        joint_or_body_b: &str,
        preset_name: &str,
    ) -> Result<usize, String> {
        let id = self
            .scene
            .add_differential_drivetrain_preset_by_names(
                joint_or_body_a,
                joint_or_body_b,
                preset_name,
            )
            .map_err(|e| robotics_err("differential-drivetrain-attach-failed", "drivetrain", e.to_string()))?;
        self.rebuild_history_for_current_state()?;
        Ok(id)
    }

    /// Number of coupled 2-DoF differential drivetrain pairs attached to this scene.
    #[cfg_attr(
        target_arch = "wasm32",
        wasm_bindgen(js_name = differentialDrivetrainCount)
    )]
    #[must_use]
    pub fn differential_drivetrain_count(&self) -> usize {
        self.scene.differential_drivetrain_count()
    }

    /// Command desired 2-DoF generalized joint torques `[tau_a, tau_b]` `[N·m]` on differential
    /// pair `idx` (allocated onto the two physical actuators via `(J(q)^T)^{-1}`).
    #[cfg_attr(
        target_arch = "wasm32",
        wasm_bindgen(js_name = setDifferentialDrivetrainTorqueCommand)
    )]
    pub fn set_differential_drivetrain_torque_command(
        &mut self,
        idx: usize,
        tau_a_nm: f64,
        tau_b_nm: f64,
    ) -> Result<(), String> {
        let cmd = DifferentialDrivetrainCommand::JointTorques([tau_a_nm, tau_b_nm]);
        cmd.validate()
            .map_err(|e| robotics_err("invalid-drivetrain-command", "drivetrain", e.to_string()))?;
        self.scene
            .set_differential_drivetrain_command(idx, cmd)
            .map_err(|e| robotics_err("drivetrain-command-failed", "drivetrain", e.to_string()))
    }

    /// Command 2-DoF joint-space PD + feedforward impedance control on differential pair `idx`.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(
        target_arch = "wasm32",
        wasm_bindgen(js_name = setDifferentialDrivetrainPdCommand)
    )]
    pub fn set_differential_drivetrain_pd_command(
        &mut self,
        idx: usize,
        target_q_a: f64,
        target_q_b: f64,
        target_qd_a: f64,
        target_qd_b: f64,
        kp_a: f64,
        kp_b: f64,
        kd_a: f64,
        kd_b: f64,
        ff_a: f64,
        ff_b: f64,
    ) -> Result<(), String> {
        let cmd = DifferentialDrivetrainCommand::JointPd {
            target_q: [target_q_a, target_q_b],
            target_qd: [target_qd_a, target_qd_b],
            kp: [kp_a, kp_b],
            kd: [kd_a, kd_b],
            ff_torque: [ff_a, ff_b],
        };
        cmd.validate()
            .map_err(|e| robotics_err("invalid-drivetrain-command", "drivetrain", e.to_string()))?;
        self.scene
            .set_differential_drivetrain_command(idx, cmd)
            .map_err(|e| robotics_err("drivetrain-command-failed", "drivetrain", e.to_string()))
    }

    /// Export live 2-DoF coupled differential drivetrain state & last-step telemetry (coupled
    /// joint torques, `2×2` Jacobian, aggregate energy ledger, and both constituent actuators)
    /// as canonical JSON.
    #[cfg_attr(
        target_arch = "wasm32",
        wasm_bindgen(js_name = differentialDrivetrainTelemetryJson)
    )]
    pub fn differential_drivetrain_telemetry_json(&self, idx: usize) -> Result<String, String> {
        let st = self.scene.differential_drivetrain_state(idx).ok_or_else(|| {
            robotics_err(
                "differential-drivetrain-index-out-of-range",
                "drivetrain",
                format!("differential drivetrain index {idx} out of range"),
            )
        })?;
        Ok(serialize_differential_drivetrain_telemetry_json(
            idx,
            st,
            self.scene.last_differential_drivetrain_receipt(idx),
        ))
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

    /// Populate and export a canonical JSON array of [`DebugPrimitive`] overlays using a
    /// 14-bit overlay flag bitmask (`R5`: bit 0=contacts, 1=inertia, 2=joint_limits, 3=tendons,
    /// 4=cameras, 5=joint_axes, 6=com_plumb, 7=actuator_gauges, 8=perturb_spring,
    /// 9=equality_anchors, 10=rangefinder_rays, 11=bvh_bounds, 12=frame_axes, 13=labels_3d).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = debugSceneJsonFlags))]
    pub fn debug_scene_json_flags(&mut self, flags_mask: u32) -> Result<String, String> {
        self.populate_debug_scene_from_mask(flags_mask)?;
        Ok(serialize_debug_scene_json(&self.debug_scene))
    }

    /// Populate and pack [`DebugPrimitive`] overlays into the zero-copy linear-memory
    /// `f64` buffer (`debugScenePackedF64Ptr`/`Len`, 18 `f64`s per primitive:
    /// `[kind_tag, category_tag, object_id, r, g, b, a, p0..p10]`), returning primitive count (`R4`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = packDebugSceneF64))]
    pub fn pack_debug_scene_f64(&mut self, flags_mask: u32) -> Result<usize, String> {
        self.populate_debug_scene_from_mask(flags_mask)?;
        pack_debug_scene_into_f64(&self.debug_scene, &mut self.debug_packed_buf);
        Ok(self.debug_scene.primitives().len())
    }

    /// Live transactional hot-reload from an edited MJCF XML string (`R1`), migrating
    /// surviving named joints, actuators, mocap bodies, equalities, and tendons while rolling
    /// back atomically on any compile error. Returns JSON receipt summary.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = recompileFromMjcf))]
    pub fn recompile_from_mjcf(&mut self, xml: &str) -> Result<String, String> {
        let rec = self
            .scene
            .recompile_from_mjcf_str_default(xml)
            .map_err(|e| robotics_err("recompile-failed", "recompile", e.to_string()))?;
        self.active_drag = None;
        self.sensor_buf.resize(self.scene.sensor_bank.total_dim, 0.0);
        self.refresh_link_poses_cache()?;
        self.reseed_delayed_sensors_if_active()?;
        self.rebuild_history_for_current_state()?;
        Ok(format!(
            "{{\"untouchedT0Adopted\":{},\"jointsMigrated\":{},\"jointsReset\":{},\"actuatorsMigrated\":{},\"mocapsMigrated\":{},\"equalitiesMigrated\":{},\"tendonsMigrated\":{}}}",
            rec.untouched_t0_adopted,
            rec.joints_migrated,
            rec.joints_reset,
            rec.actuators_migrated,
            rec.mocaps_migrated,
            rec.equalities_migrated,
            rec.tendons_migrated,
        ))
    }

    /// Snapshot live state into named keyframe `name` (`R5`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = saveLiveKeyframe))]
    pub fn save_live_keyframe(&mut self, name: &str) -> Result<(), String> {
        self.scene
            .save_live_keyframe(name)
            .map_err(|e| robotics_err("save-keyframe-failed", "keyframe", e.to_string()))
    }

    /// Format named keyframe `name` as copyable MJCF `<key .../>` XML (`R5` `CopyKey`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = formatKeyframeXml))]
    pub fn format_keyframe_xml(&self, name: &str, full_precision: bool) -> Result<String, String> {
        self.scene
            .format_keyframe_xml(name, full_precision)
            .map_err(|e| robotics_err("format-keyframe-failed", "keyframe", e.to_string()))
    }

    /// Enable the opt-in rolling-frame [`SimProfiler`] with ring capacity `capacity` (`R5`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = enableProfiler))]
    pub fn enable_profiler(&mut self, capacity: usize) {
        self.scene.enable_profiler(capacity);
    }

    /// Disable the opt-in [`SimProfiler`] (`R5`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = disableProfiler))]
    pub fn disable_profiler(&mut self) {
        self.scene.disable_profiler();
    }

    /// Export live profiler telemetry as JSON (`R5`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = profilerJson))]
    #[must_use]
    pub fn profiler_json(&self) -> String {
        self.scene.profiler_json()
    }

    /// Export live joint inspector telemetry as JSON (`R5`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = inspectJointsJson))]
    #[must_use]
    pub fn inspect_joints_json(&self) -> String {
        self.scene.inspect_joints_json()
    }

    /// Export live actuator inspector telemetry as JSON (`R5`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = inspectActuatorsJson))]
    #[must_use]
    pub fn inspect_actuators_json(&self) -> String {
        self.scene.inspect_actuators_json()
    }

    /// Export live equality inspector telemetry as JSON (`R5`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = inspectEqualitiesJson))]
    #[must_use]
    pub fn inspect_equalities_json(&self) -> String {
        self.scene.inspect_equalities_json()
    }

    /// Export live tendon inspector telemetry as JSON (`R5`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = inspectTendonsJson))]
    #[must_use]
    pub fn inspect_tendons_json(&self) -> String {
        self.scene.inspect_tendons_json()
    }
}

impl WasmRoboticsScene {
    fn populate_debug_scene_from_mask(&mut self, flags_mask: u32) -> Result<(), String> {
        let opts = DebugOverlayOptions {
            show_contacts: (flags_mask & (1 << 0)) != 0,
            show_inertia_boxes: (flags_mask & (1 << 1)) != 0,
            show_joint_limits: (flags_mask & (1 << 2)) != 0,
            show_tendons: (flags_mask & (1 << 3)) != 0,
            show_cameras: (flags_mask & (1 << 4)) != 0,
            show_joint_axes: (flags_mask & (1 << 5)) != 0,
            show_com_plumb: (flags_mask & (1 << 6)) != 0,
            show_actuator_gauges: (flags_mask & (1 << 7)) != 0,
            show_perturb_spring: (flags_mask & (1 << 8)) != 0,
            show_equality_anchors: (flags_mask & (1 << 9)) != 0,
            show_rangefinder_rays: (flags_mask & (1 << 10)) != 0,
            show_bvh_bounds: (flags_mask & (1 << 11)) != 0,
            show_frame_axes: (flags_mask & (1 << 12)) != 0,
            show_labels_3d: (flags_mask & (1 << 13)) != 0,
            ..DebugOverlayOptions::default()
        };
        self.debug_scene.clear();
        let perturb = self.active_drag.as_ref().map(|(li, st, _)| (*li, st));
        let mut link_names = vec![String::new(); self.scene.link_count()];
        for (name, &li) in &self.scene.link_index_by_name {
            if li < link_names.len() {
                link_names[li] = name.clone();
            }
        }
        self.scene
            .world
            .populate_debug_scene_full(
                &mut self.debug_scene,
                &opts,
                &self.scene.sensor_bank.scene.cameras,
                perturb,
                Some(&self.scene.sensor_bank.scene),
                Some(&self.scene.sensor_bank.bindings),
                Some(&link_names),
            )
            .map_err(|e| robotics_err("debug-scene-failed", "viz", e.to_string()))
    }
}

/// Thin WASM-native vectorized batch of homogeneous [`LoadedRoboticsScene`] instances
/// for single-call flat rollouts and zero-copy observation/pose views (`R4`).
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub struct WasmRoboticsSceneBatch {
    scenes: Vec<LoadedRoboticsScene>,
    nu: usize,
    obs_dim: usize,
    nlinks: usize,
    obs_buf: Vec<f64>,
    poses_buf: Vec<f64>,
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl WasmRoboticsSceneBatch {
    /// Construct a batch of `count` identical scenes parsed from MJCF `xml`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = fromMjcf))]
    pub fn from_mjcf(xml: &str, count: usize) -> Result<Self, String> {
        if count == 0 {
            return Err(robotics_err(
                "invalid-batch-size",
                "batch",
                "batch count must be >= 1",
            ));
        }
        let mut scenes = Vec::with_capacity(count);
        for _ in 0..count {
            let s = LoadedRoboticsScene::from_mjcf_default(xml)
                .map_err(|e| robotics_err("mjcf-load-failed", "batch", e.to_string()))?;
            scenes.push(s);
        }
        let nu = scenes[0].actuators.len();
        let obs_dim = scenes[0].sensor_bank.total_dim;
        let nlinks = scenes[0].link_count();
        let mut batch = Self {
            scenes,
            nu,
            obs_dim,
            nlinks,
            obs_buf: vec![0.0_f64; count * obs_dim],
            poses_buf: vec![0.0_f64; count * nlinks * 7],
        };
        batch.refresh_outputs()?;
        Ok(batch)
    }

    /// Number of parallel environments in the batch.
    #[must_use]
    pub fn count(&self) -> usize {
        self.scenes.len()
    }

    /// Per-environment actuator control dimension `nu`.
    #[must_use]
    pub fn nu(&self) -> usize {
        self.nu
    }

    /// Per-environment flattened sensor observation dimension.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = obsDim))]
    #[must_use]
    pub fn obs_dim(&self) -> usize {
        self.obs_dim
    }

    /// Advance all environments by `dt_s` under flattened controls `ctrl_flat`
    /// (`len == count * nu`), refreshing cached observation and link-pose linear-memory views.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = stepAllFlat))]
    pub fn step_all_flat(&mut self, dt_s: f64, ctrl_flat: &[f64]) -> Result<(), String> {
        let expected = self.scenes.len() * self.nu;
        if ctrl_flat.len() != expected {
            return Err(robotics_err(
                "invalid-ctrl-length",
                "batch",
                format!("expected ctrl_flat length {expected}, got {}", ctrl_flat.len()),
            ));
        }
        for (i, scene) in self.scenes.iter_mut().enumerate() {
            let u = &ctrl_flat[i * self.nu..(i + 1) * self.nu];
            scene
                .step_ctrl(dt_s, u)
                .map_err(|e| robotics_err("batch-step-failed", "batch", e.to_string()))?;
        }
        self.refresh_outputs()
    }

    /// Reset the specified 0-based environment `indices` back to neutral state.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = resetIndices))]
    pub fn reset_indices(&mut self, indices: &[u32]) -> Result<(), String> {
        let count = self.scenes.len();
        for &raw_idx in indices {
            let idx = raw_idx as usize;
            let scene = self.scenes.get_mut(idx).ok_or_else(|| {
                robotics_err(
                    "batch-index-out-of-range",
                    "batch",
                    format!("env index {idx} out of range (count={count})"),
                )
            })?;
            scene
                .reset_to_neutral()
                .map_err(|e| robotics_err("batch-reset-failed", "batch", e.to_string()))?;
        }
        self.refresh_outputs()
    }

    /// Zero-copy pointer to concatenated observations (`count * obs_dim` `f64`s).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = obsPtr))]
    #[must_use]
    pub fn obs_ptr(&self) -> usize {
        self.obs_buf.as_ptr() as usize
    }

    /// Element count of the concatenated observation view.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = obsLen))]
    #[must_use]
    pub fn obs_len(&self) -> usize {
        self.obs_buf.len()
    }

    /// Zero-copy pointer to concatenated link poses (`count * nlinks * 7` `f64`s).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = linkPosesPtr))]
    #[must_use]
    pub fn link_poses_ptr(&self) -> usize {
        self.poses_buf.as_ptr() as usize
    }

    /// Element count of the concatenated link poses view.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = linkPosesLen))]
    #[must_use]
    pub fn link_poses_len(&self) -> usize {
        self.poses_buf.len()
    }

    /// Copy concatenated observations into a `Vec<f64>`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = obsFlat))]
    #[must_use]
    pub fn obs_flat(&self) -> Vec<f64> {
        self.obs_buf.clone()
    }
}

impl WasmRoboticsSceneBatch {
    fn refresh_outputs(&mut self) -> Result<(), String> {
        for (i, scene) in self.scenes.iter_mut().enumerate() {
            if self.obs_dim > 0 {
                let dst = &mut self.obs_buf[i * self.obs_dim..(i + 1) * self.obs_dim];
                scene
                    .evaluate_sensors(dst)
                    .map_err(|e| robotics_err("batch-sensor-failed", "batch", e.to_string()))?;
            }
            let p_stride = self.nlinks * 7;
            if p_stride > 0 {
                let dst = &mut self.poses_buf[i * p_stride..(i + 1) * p_stride];
                scene
                    .write_link_poses_flat_into(dst)
                    .map_err(|e| robotics_err("batch-fk-failed", "batch", e.to_string()))?;
            }
        }
        Ok(())
    }
}

pub(crate) fn spatial_jacobian_to_row_major(jac: &SpatialJacobian) -> Vec<f64> {
    let nv = jac.dof_count();
    let mut out = vec![0.0_f64; 6 * nv];
    for d in 0..nv {
        let jl = jac.jac_lin[d];
        let ja = jac.jac_ang[d];
        out[d] = jl[0];
        out[nv + d] = jl[1];
        out[2 * nv + d] = jl[2];
        out[3 * nv + d] = ja[0];
        out[4 * nv + d] = ja[1];
        out[5 * nv + d] = ja[2];
    }
    out
}

pub(crate) fn cols_3xnv_to_row_major(cols: &[[f64; 3]]) -> Vec<f64> {
    let nv = cols.len();
    let mut out = vec![0.0_f64; 3 * nv];
    for (d, c) in cols.iter().enumerate() {
        out[d] = c[0];
        out[nv + d] = c[1];
        out[2 * nv + d] = c[2];
    }
    out
}

pub(crate) fn validate_flat7_pose(
    px: f64,
    py: f64,
    pz: f64,
    qw: f64,
    qx: f64,
    qy: f64,
    qz: f64,
) -> Result<[f64; 7], String> {
    let pose = [px, py, pz, qw, qx, qy, qz];
    if !pose.iter().all(|v| v.is_finite()) {
        return Err(robotics_err(
            "invalid-pose",
            "mocap",
            "pose position and quaternion entries must be finite",
        ));
    }
    let peak = qw.abs().max(qx.abs()).max(qy.abs()).max(qz.abs());
    if peak <= 1.0e-15 {
        return Err(robotics_err(
            "invalid-pose",
            "mocap",
            "quaternion norm must be positive",
        ));
    }
    Ok(pose)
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

fn push_json_f64_array(out: &mut String, vals: &[f64]) {
    out.push('[');
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        if v.is_finite() {
            let _ = write!(out, "{v}");
        } else {
            out.push_str("null");
        }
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
        DebugCategory::JointAxis => "joint_axis",
        DebugCategory::ComPlumb => "com_plumb",
        DebugCategory::ActuatorGauge => "actuator_gauge",
        DebugCategory::PerturbSpring => "perturb_spring",
        DebugCategory::EqualityAnchor => "equality_anchor",
        DebugCategory::RangefinderRay => "rangefinder_ray",
        DebugCategory::BvhBounds => "bvh_bounds",
        DebugCategory::PlasticYield => "plastic_yield",
        DebugCategory::FrameAxes => "frame_axes",
        DebugCategory::Label3d => "label_3d",
    }
}

fn debug_category_id(cat: DebugCategory) -> f64 {
    match cat {
        DebugCategory::Contact => 0.0,
        DebugCategory::Inertia => 1.0,
        DebugCategory::Island => 2.0,
        DebugCategory::JointLimit => 3.0,
        DebugCategory::Tendon => 4.0,
        DebugCategory::Tactile => 5.0,
        DebugCategory::CameraFrustum => 6.0,
        DebugCategory::SolidStress => 7.0,
        DebugCategory::JointAxis => 8.0,
        DebugCategory::ComPlumb => 9.0,
        DebugCategory::ActuatorGauge => 10.0,
        DebugCategory::PerturbSpring => 11.0,
        DebugCategory::EqualityAnchor => 12.0,
        DebugCategory::RangefinderRay => 13.0,
        DebugCategory::BvhBounds => 14.0,
        DebugCategory::PlasticYield => 15.0,
        DebugCategory::FrameAxes => 16.0,
        DebugCategory::Label3d => 17.0,
    }
}

pub(crate) fn pack_debug_scene_into_f64(scene: &DebugScene, out: &mut Vec<f64>) {
    const STRIDE: usize = 18;
    out.clear();
    out.reserve(scene.primitives().len() * STRIDE);
    for p in scene.primitives() {
        let mut rec = [0.0_f64; STRIDE];
        rec[1] = debug_category_id(p.category);
        rec[2] = p.object_id.map_or(-1.0, f64::from);
        rec[3] = f64::from(p.color[0]);
        rec[4] = f64::from(p.color[1]);
        rec[5] = f64::from(p.color[2]);
        rec[6] = f64::from(p.color[3]);
        match &p.kind {
            DebugPrimitiveKind::Sphere { center, radius } => {
                rec[0] = 0.0;
                rec[7..10].copy_from_slice(center);
                rec[10] = *radius;
            }
            DebugPrimitiveKind::Box {
                center,
                half_extents,
                ..
            } => {
                rec[0] = 1.0;
                rec[7..10].copy_from_slice(center);
                rec[10..13].copy_from_slice(half_extents);
            }
            DebugPrimitiveKind::Capsule { start, end, radius } => {
                rec[0] = 2.0;
                rec[7..10].copy_from_slice(start);
                rec[10..13].copy_from_slice(end);
                rec[13] = *radius;
            }
            DebugPrimitiveKind::Arrow {
                origin,
                tip,
                radius,
            } => {
                rec[0] = 3.0;
                rec[7..10].copy_from_slice(origin);
                rec[10..13].copy_from_slice(tip);
                rec[13] = *radius;
            }
            DebugPrimitiveKind::Disc {
                center,
                normal,
                radius,
            } => {
                rec[0] = 4.0;
                rec[7..10].copy_from_slice(center);
                rec[10..13].copy_from_slice(normal);
                rec[13] = *radius;
            }
            DebugPrimitiveKind::Line { start, end } => {
                rec[0] = 5.0;
                rec[7..10].copy_from_slice(start);
                rec[10..13].copy_from_slice(end);
            }
            DebugPrimitiveKind::FrictionCone3d {
                apex,
                normal,
                height,
                base_radius,
            } => {
                rec[0] = 6.0;
                rec[7..10].copy_from_slice(apex);
                rec[10..13].copy_from_slice(normal);
                rec[13] = *height;
                rec[14] = *base_radius;
            }
            DebugPrimitiveKind::StressTriangle {
                vertices,
                normalized_stress,
            } => {
                rec[0] = 7.0;
                rec[7..10].copy_from_slice(&vertices[0]);
                rec[10..13].copy_from_slice(&vertices[1]);
                rec[13..16].copy_from_slice(&vertices[2]);
                rec[16] = *normalized_stress;
            }
            DebugPrimitiveKind::Cylinder {
                center,
                axis,
                radius,
                half_length,
            } => {
                rec[0] = 8.0;
                rec[7..10].copy_from_slice(center);
                rec[10..13].copy_from_slice(axis);
                rec[13] = *radius;
                rec[14] = *half_length;
            }
            DebugPrimitiveKind::Label3d { position, code } => {
                rec[0] = 9.0;
                rec[7..10].copy_from_slice(position);
                rec[10] = f64::from(*code);
            }
        }
        out.extend_from_slice(&rec);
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
    match &p.kind {
        DebugPrimitiveKind::Sphere { center, radius } => {
            out.push_str("\"sphere\",\"center\":");
            push_json_vec3(out, *center);
            out.push_str(",\"radius\":");
            push_json_f64(out, *radius);
        }
        DebugPrimitiveKind::Box {
            center,
            axes,
            half_extents,
        } => {
            out.push_str("\"box\",\"center\":");
            push_json_vec3(out, *center);
            out.push_str(",\"axes\":[");
            push_json_vec3(out, axes[0]);
            out.push(',');
            push_json_vec3(out, axes[1]);
            out.push(',');
            push_json_vec3(out, axes[2]);
            out.push_str("],\"half_extents\":");
            push_json_vec3(out, *half_extents);
        }
        DebugPrimitiveKind::Capsule { start, end, radius } => {
            out.push_str("\"capsule\",\"start\":");
            push_json_vec3(out, *start);
            out.push_str(",\"end\":");
            push_json_vec3(out, *end);
            out.push_str(",\"radius\":");
            push_json_f64(out, *radius);
        }
        DebugPrimitiveKind::Cylinder {
            center,
            axis,
            radius,
            half_length,
        } => {
            out.push_str("\"cylinder\",\"center\":");
            push_json_vec3(out, *center);
            out.push_str(",\"axis\":");
            push_json_vec3(out, *axis);
            out.push_str(",\"radius\":");
            push_json_f64(out, *radius);
            out.push_str(",\"half_length\":");
            push_json_f64(out, *half_length);
        }
        DebugPrimitiveKind::Arrow {
            origin,
            tip,
            radius,
        } => {
            out.push_str("\"arrow\",\"origin\":");
            push_json_vec3(out, *origin);
            out.push_str(",\"tip\":");
            push_json_vec3(out, *tip);
            out.push_str(",\"radius\":");
            push_json_f64(out, *radius);
        }
        DebugPrimitiveKind::Disc {
            center,
            normal,
            radius,
        } => {
            out.push_str("\"disc\",\"center\":");
            push_json_vec3(out, *center);
            out.push_str(",\"normal\":");
            push_json_vec3(out, *normal);
            out.push_str(",\"radius\":");
            push_json_f64(out, *radius);
        }
        DebugPrimitiveKind::Line { start, end } => {
            out.push_str("\"line\",\"start\":");
            push_json_vec3(out, *start);
            out.push_str(",\"end\":");
            push_json_vec3(out, *end);
        }
        DebugPrimitiveKind::FrictionCone3d {
            apex,
            normal,
            height,
            base_radius,
        } => {
            out.push_str("\"friction_cone\",\"apex\":");
            push_json_vec3(out, *apex);
            out.push_str(",\"normal\":");
            push_json_vec3(out, *normal);
            out.push_str(",\"height\":");
            push_json_f64(out, *height);
            out.push_str(",\"base_radius\":");
            push_json_f64(out, *base_radius);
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
            push_json_f64(out, *normalized_stress);
        }
        DebugPrimitiveKind::Label3d { position, code } => {
            out.push_str("\"label_3d\",\"position\":");
            push_json_vec3(out, *position);
            let _ = write!(out, ",\"code\":{code}");
        }
    }
    out.push('}');
}

pub(crate) fn serialize_drivetrain_telemetry_json(
    idx: usize,
    st: DrivetrainState,
    receipt: Option<DrivetrainStepReceipt>,
) -> String {
    let mut out = String::with_capacity(512);
    let _ = write!(out, "{{\"index\":{idx},\"motorPosRad\":");
    push_json_f64(&mut out, st.motor_pos_rad);
    out.push_str(",\"motorVelRadS\":");
    push_json_f64(&mut out, st.motor_vel_rad_s);
    out.push_str(",\"motorCurrentA\":");
    push_json_f64(&mut out, st.motor_current_a);
    out.push_str(",\"hysteresisZ\":");
    push_json_f64(&mut out, st.hysteresis_z);
    out.push_str(",\"windingTempK\":");
    push_json_f64(&mut out, st.winding_temp_k);
    if let Some(rec) = receipt {
        out.push_str(",\"hasReceipt\":true,\"outputTorqueNm\":");
        push_json_f64(&mut out, rec.output_torque_nm);
        out.push_str(",\"dualEncoderTorqueNm\":");
        push_json_f64(&mut out, rec.dual_encoder_estimated_torque_nm);
        out.push_str(",\"fieldWeakeningCurrentA\":");
        push_json_f64(&mut out, rec.field_weakening_current_a);
        out.push_str(",\"transmissionDeflection\":");
        push_json_f64(&mut out, rec.transmission_deflection);
        out.push_str(",\"kteError\":");
        push_json_f64(&mut out, rec.kte_error);
        out.push_str(",\"momentArm\":");
        push_json_f64(&mut out, rec.moment_arm);
        out.push_str(",\"thermalDeratingFactor\":");
        push_json_f64(&mut out, rec.thermal_derating_factor);
        out.push_str(",\"totalDissipatedJ\":");
        push_json_f64(&mut out, rec.total_dissipated_j());
        out.push_str(",\"electricalInputJ\":");
        push_json_f64(&mut out, rec.electrical_input_j);
        let _ = write!(
            out,
            ",\"isSticking\":{},\"isBackdriving\":{},\"voltageLimited\":{},\"inBacklashOrSlack\":{},\"ratchetingOrOverloadClipped\":{}",
            rec.is_sticking,
            rec.is_backdriving,
            rec.voltage_limited,
            rec.in_backlash_or_slack,
            rec.ratcheting_or_overload_clipped
        );
    } else {
        out.push_str(",\"hasReceipt\":false");
    }
    out.push('}');
    out
}

pub(crate) fn serialize_differential_drivetrain_telemetry_json(
    idx: usize,
    st: DifferentialDrivetrainState,
    receipt: Option<DifferentialDrivetrainReceipt>,
) -> String {
    let mut out = String::with_capacity(1024);
    let _ = write!(out, "{{\"index\":{idx},\"actuatorA\":");
    out.push_str(&serialize_drivetrain_telemetry_json(
        0,
        st.actuator_a,
        receipt.map(|r| r.actuator_a),
    ));
    out.push_str(",\"actuatorB\":");
    out.push_str(&serialize_drivetrain_telemetry_json(
        1,
        st.actuator_b,
        receipt.map(|r| r.actuator_b),
    ));
    if let Some(rec) = receipt {
        out.push_str(",\"hasReceipt\":true,\"outputTorquesNm\":[");
        push_json_f64(&mut out, rec.output_torques_nm[0]);
        out.push(',');
        push_json_f64(&mut out, rec.output_torques_nm[1]);
        out.push_str("],\"jacobian\":[[");
        push_json_f64(&mut out, rec.jacobian[0][0]);
        out.push(',');
        push_json_f64(&mut out, rec.jacobian[0][1]);
        out.push_str("],[");
        push_json_f64(&mut out, rec.jacobian[1][0]);
        out.push(',');
        push_json_f64(&mut out, rec.jacobian[1][1]);
        out.push_str("]],\"totalElectricalInputJ\":");
        push_json_f64(&mut out, rec.total_electrical_input_j());
        out.push_str(",\"totalDissipatedJ\":");
        push_json_f64(&mut out, rec.total_dissipated_j());
        out.push_str(",\"outputMechanicalWorkJ\":");
        push_json_f64(&mut out, rec.output_mechanical_work_j);
    } else {
        out.push_str(",\"hasReceipt\":false");
    }
    out.push('}');
    out
}

pub(crate) fn serialize_shared_dc_bus_telemetry_json(
    state: Option<SharedDcBusState>,
    receipt: Option<SharedDcBusReceipt>,
) -> String {
    let Some(st) = state else {
        return "{\"attached\":false}".to_owned();
    };
    let mut out = String::with_capacity(384);
    out.push_str("{\"attached\":true,\"socFraction\":");
    push_json_f64(&mut out, st.soc_fraction);
    out.push_str(",\"busVoltageV\":");
    push_json_f64(&mut out, st.bus_voltage_v);
    if let Some(rec) = receipt {
        out.push_str(",\"hasReceipt\":true,\"openCircuitVoltageV\":");
        push_json_f64(&mut out, rec.open_circuit_voltage_v);
        out.push_str(",\"packCurrentA\":");
        push_json_f64(&mut out, rec.pack_current_a);
        out.push_str(",\"loadEnergyJ\":");
        push_json_f64(&mut out, rec.load_energy_j);
        out.push_str(",\"packJouleLossJ\":");
        push_json_f64(&mut out, rec.pack_joule_loss_j);
        out.push_str(",\"brakeChopperDissipatedJ\":");
        push_json_f64(&mut out, rec.brake_chopper_dissipated_j);
        out.push_str(",\"packChemicalDeltaJ\":");
        push_json_f64(&mut out, rec.pack_chemical_delta_j);
        let _ = write!(
            out,
            ",\"brownoutLimited\":{},\"regenClamped\":{}",
            rec.brownout_limited, rec.regen_clamped
        );
    } else {
        out.push_str(",\"hasReceipt\":false");
    }
    out.push('}');
    out
}

pub(crate) fn serialize_custom_data_json(scene: &LoadedRoboticsScene) -> String {
    let mut out = String::with_capacity(256);
    out.push_str("{\"numeric\":{");
    for (i, num) in scene.custom.numeric.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_str(&mut out, &num.name);
        out.push_str(":[");
        for (j, &v) in num.data.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            if v.is_finite() {
                let _ = write!(out, "{v}");
            } else {
                out.push_str("null");
            }
        }
        out.push(']');
    }
    out.push_str("},\"text\":{");
    for (i, txt) in scene.custom.text.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_str(&mut out, &txt.name);
        out.push(':');
        push_json_str(&mut out, &txt.data);
    }
    out.push_str("},\"tuple\":{");
    for (i, tup) in scene.custom.tuple.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_str(&mut out, &tup.name);
        out.push_str(":[");
        for (j, el) in tup.elements.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            out.push_str("{\"objtype\":");
            push_json_str(&mut out, &el.objtype);
            out.push_str(",\"objname\":");
            push_json_str(&mut out, &el.objname);
            out.push_str(",\"prm\":");
            if el.prm.is_finite() {
                let _ = write!(out, "{}}}", el.prm);
            } else {
                out.push_str("null}");
            }
        }
        out.push(']');
    }
    out.push_str("}}");
    out
}

pub(crate) fn serialize_debug_scene_json(scene: &DebugScene) -> String {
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
    <camera name="front_cam" pos="0 -1.5 0.6" quat="0.70710678 0.70710678 0 0" fovy="45"/>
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

    #[test]
    fn wasm_robotics_scene_mocap_raycast_live_controls_and_paused_drag() {
        let mjcf = r#"
<mujoco model="wasm_mocap_controls">
  <compiler angle="radian"/>
  <option timestep="0.004" gravity="0 0 0"/>
  <worldbody>
    <body name="ee_target" mocap="true" pos="0 0 0.5">
      <geom name="target_box" type="box" size="0.04 0.04 0.04"/>
      <site name="target_lidar" pos="0 0 -0.05" zaxis="0 0 -1" size="0.005"/>
    </body>
    <body name="crate" pos="0 0 0.1">
      <joint name="j_free" type="free" damping="2.0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="crate_box" type="box" size="0.05 0.05 0.05"/>
    </body>
  </worldbody>
  <equality>
    <weld name="w_track" body1="ee_target" body2="crate" solref="0.02 1.0"/>
  </equality>
</mujoco>"#;

        let mut rt = WasmRoboticsScene::from_mjcf(mjcf).expect("load mocap mjcf");
        assert_eq!(rt.nmocap(), 1);
        let summary = rt.scene_summary_json();
        assert!(summary.contains("\"nmocap\":1"));
        assert!(summary.contains("\"ee_target\""));

        // Raycast from mocap-mounted lidar downward (-Z) hits crate_box at 0.30 m
        // (site at z=0.45, crate top at z=0.15 => dist = 0.30 m).
        let hit0 = rt
            .raycast_from_site("target_lidar", 5.0, true)
            .expect("raycast0");
        assert_eq!(hit0.len(), 8);
        assert!((hit0[1] - 0.30).abs() < 1.0e-6, "hit0 dist={}", hit0[1]);

        // Live mocap pose update moves ee_target and pulls welded crate upward!
        rt.set_mocap_pose("ee_target", 0.25, -0.15, 0.70, 1.0, 0.0, 0.0, 0.0)
            .expect("set mocap");
        let mp = rt.mocap_pose("ee_target").expect("mocap_pose");
        assert_eq!(mp.len(), 7);
        assert!((mp[0] - 0.25).abs() < 1.0e-12 && (mp[2] - 0.70).abs() < 1.0e-12);
        assert_eq!(rt.mocap_poses_flat().expect("flat").len(), 7);
        for _ in 0..40 {
            rt.step_ctrl_default(&[]).expect("step track");
        }
        let poses_after = rt.link_poses_flat().expect("link poses");
        assert!(
            poses_after[0] > 0.15 && poses_after[2] > 0.20,
            "crate must track moved mocap target: {:?}",
            &poses_after[..3]
        );

        // Toggle equality off, set adhesion/surface velocity, and apply paused 3D drag!
        rt.set_equality_active(0, false).expect("disable eq");
        rt.set_geom_adhesion("crate_box", 12.0).expect("set adhesion");
        rt.set_geom_surface_velocity("crate_box", 0.5, 0.0, 0.0, 0.0, 0.0, 0.0)
            .expect("set surface vel");
        let before_drag = rt.link_poses_flat().expect("before drag");
        let root_idx = rt
            .apply_paused_drag_delta("crate", 0.10, 0.20, -0.05)
            .expect("paused drag");
        assert_eq!(root_idx, 0);
        let after_drag = rt.link_poses_flat().expect("after drag");
        assert!((after_drag[0] - (before_drag[0] + 0.10)).abs() < 1.0e-12);
        assert!((after_drag[1] - (before_drag[1] + 0.20)).abs() < 1.0e-12);
        assert!((after_drag[2] - (before_drag[2] - 0.05)).abs() < 1.0e-12);

        // Fail-closed invalid quaternion (zero norm) and unknown mocap name.
        assert!(
            rt.set_mocap_pose("ee_target", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                .is_err()
        );
        assert!(
            rt.reset_mocap_pose("missing", 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
                .is_err()
        );

        // Export live scene (with live_state keyframe, adhesion, surfacevel, disabled equality,
        // and updated mocap pose) as canonical MJCF and self-contained `.mjz`, then reload via
        // `from_mjz` + `reset_to_keyframe("live_state")` and verify bit-tight rollout parity!
        let xml_out = rt.export_mjcf(true).expect("export mjcf");
        assert!(xml_out.contains("name=\"live_state\""));
        assert!(xml_out.contains("adhesion=\"12\""));
        let mjz_bytes = rt.export_mjz(true).expect("export mjz");
        let mut rt2 = WasmRoboticsScene::from_mjz(&mjz_bytes, "wasm_mocap_controls")
            .expect("reload exported mjz");
        rt2.reset_to_keyframe("live_state")
            .expect("restore live_state keyframe");
        assert_eq!(rt2.nmocap(), 1);
        let mp2 = rt2.mocap_pose("ee_target").expect("reloaded mocap_pose");
        for k in 0..7 {
            assert!((mp2[k] - mp[k]).abs() < 1.0e-12, "mocap[{k}] mismatch");
        }
        for _ in 0..10 {
            rt.step_ctrl_default(&[]).expect("orig step");
            rt2.step_ctrl_default(&[]).expect("reload step");
        }
        let q1 = rt.qpos();
        let q2 = rt2.qpos();
        assert_eq!(q1.len(), q2.len());
        for i in 0..q1.len() {
            assert!((q1[i] - q2[i]).abs() < 1.0e-12, "qpos[{i}] drift");
        }
    }

    #[test]
    fn wasm_robotics_scene_osc_wbc_poses_jacobians_mass_solve_and_rne() {
        let mjcf = r#"
<mujoco model="wasm_osc_wbc">
  <compiler angle="radian"/>
  <option timestep="0.004" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="link1" pos="0 0 0.5">
      <joint name="j1" type="hinge" axis="0 1 0" armature="0.04"/>
      <inertial pos="0.2 0 0" mass="1.5" diaginertia="0.02 0.03 0.03"/>
      <geom name="g1" type="capsule" fromto="0 0 0 0.4 0 0" size="0.03"/>
      <body name="link2" pos="0.4 0 0">
        <joint name="j2" type="hinge" axis="0 0 1" armature="0.02"/>
        <inertial pos="0.15 0 0" mass="1.0" diaginertia="0.01 0.02 0.02"/>
        <geom name="g2" type="capsule" fromto="0 0 0 0.3 0 0" size="0.025"/>
        <site name="ee" pos="0.3 0 0" size="0.01"/>
      </body>
    </body>
  </worldbody>
  <keyframe>
    <key name="pose0" qpos="0.35 -0.5" qvel="0.6 -0.8"/>
  </keyframe>
</mujoco>"#;

        let mut rt = WasmRoboticsScene::from_mjcf(mjcf).expect("load osc mjcf");
        rt.reset_to_keyframe("pose0").expect("reset pose0");
        assert_eq!(rt.nv(), 2);

        let p_body = rt.body_pose("link2").expect("body_pose");
        let p_geom = rt.geom_pose("g2").expect("geom_pose");
        let p_site = rt.site_pose("ee").expect("site_pose");
        assert_eq!(p_body.len(), 7);
        assert_eq!(p_geom.len(), 7);
        assert_eq!(p_site.len(), 7);

        let j_site = rt.site_jacobian_flat("ee").expect("site_jac");
        let jdot_site = rt.site_jacobian_dot_flat("ee").expect("site_jdot");
        let j_body = rt.body_jacobian_flat("link2").expect("body_jac");
        let j_geom = rt.geom_jacobian_flat("g2").expect("geom_jac");
        let j_com = rt.subtree_com_jacobian_flat("link1").expect("j_com");
        let h_g = rt.subtree_angmom_matrix_flat("link1").expect("h_g");
        assert_eq!(j_site.len(), 12);
        assert_eq!(jdot_site.len(), 12);
        assert_eq!(j_body.len(), 12);
        assert_eq!(j_geom.len(), 12);
        assert_eq!(j_com.len(), 6);
        assert_eq!(h_g.len(), 6);
        // All entries finite and site linear Jacobian non-trivial.
        assert!(j_site.iter().all(|v| v.is_finite()));
        assert!(jdot_site.iter().all(|v| v.is_finite()));
        assert!(j_site[..6].iter().any(|v| v.abs() > 0.1));

        // Verify M*qacc + bias == RNE(qacc) and M^{-1}(M*qacc) == qacc!
        let m = rt.full_mass_matrix().expect("mass");
        assert_eq!(m.len(), 4);
        assert!((m[1] - m[2]).abs() < 1.0e-13);
        let bias = rt.bias_forces().expect("bias");
        let qacc = [1.2, -0.7];
        let rne = rt.inverse_dynamics_rne(&qacc).expect("rne");
        let mq = [
            m[0] * qacc[0] + m[1] * qacc[1],
            m[2] * qacc[0] + m[3] * qacc[1],
        ];
        for r in 0..2 {
            assert!((rne[r] - (mq[r] + bias[r])).abs() < 1.0e-11);
        }
        let solved = rt.solve_mass_matrix(&mq).expect("solve_M");
        for r in 0..2 {
            assert!((solved[r] - qacc[r]).abs() < 1.0e-11);
        }

        // Unknown body/site fails closed with JSON refusal.
        assert!(rt.site_pose("nonexistent").is_err());
        assert!(rt.solve_mass_matrix(&[1.0]).is_err());
    }

    #[test]
    fn wasm_robotics_scene_multichannel_and_stereo_cameras() {
        let mjcf = r#"
<mujoco model="wasm_vla_cam">
  <compiler angle="degree"/>
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <geom name="floor" type="plane" size="4 4 0.1" pos="0 0 0" rgba="0.15 0.2 0.85 1"/>
    <camera name="top" pos="0 0 2.0" fovy="60" ipd="0.16"/>
    <body name="cube" pos="0 0 0.4">
      <freejoint/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="red_cube" type="box" size="0.15 0.15 0.15" rgba="0.9 0.1 0.1 1"/>
    </body>
  </worldbody>
</mujoco>"#;
        let mut rt = WasmRoboticsScene::from_mjcf(mjcf).expect("load wasm cam");
        let w = 24u32;
        let h = 16u32;
        let npix = (w * h) as usize;
        let rgb = rt.render_camera_rgb("top", w, h, 10.0, false).expect("rgb");
        let normals = rt
            .render_camera_normals("top", w, h, 10.0, false)
            .expect("normals");
        let seg = rt
            .render_camera_segmentation("top", w, h, 10.0, false)
            .expect("seg");
        let stereo = rt
            .render_stereo_depth("top", w, h, 10.0, false)
            .expect("stereo");
        assert_eq!(rgb.len(), npix * 3);
        assert_eq!(normals.len(), npix * 3);
        assert_eq!(seg.len(), npix * 2);
        assert_eq!(stereo.len(), npix * 2);

        let mid = ((h / 2) * w + (w / 2)) as usize;
        // Center pixel hits red_cube top (z = 0.55 => depth = 1.45 m), normal +Z, red channel dominates.
        assert!(rgb[mid * 3] > 170 && rgb[mid * 3 + 2] < 40);
        assert!((normals[mid * 3 + 2] - 1.0).abs() < 1e-6);
        assert_eq!(seg[mid * 2 + 1], 1); // body_id = 1 (cube)
        assert_eq!(seg[1], 0); // corner hits floor (body_id = 0)
        // Both stereo eyes see floor at depth 2.0 m at top-left corner and cube closer than 2.0 m.
        assert!((stereo[0] - 2.0).abs() < 1e-5);
        assert!((stereo[npix] - 2.0).abs() < 1e-5);
        assert!(stereo[..npix].iter().any(|&d| (d - 1.45).abs() < 1e-3));
        assert!(stereo[npix..].iter().any(|&d| (d - 1.45).abs() < 1e-3));
    }

    #[test]
    fn wasm_robotics_scene_live_picking_running_drag_and_contacts() {
        let mjcf = r#"
<mujoco model="wasm_pick_drag_contacts">
  <compiler angle="degree"/>
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" pos="0 0 0" friction="0.7 0.005 0.0001"/>
    <camera name="top_cam" pos="0 0 2.0" fovy="60"/>
    <body name="box_body" pos="0 0 0.16">
      <freejoint/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="target_box" type="box" size="0.15 0.15 0.15"/>
    </body>
  </worldbody>
</mujoco>"#;
        let mut rt = WasmRoboticsScene::from_mjcf(mjcf).expect("load wasm pick+drag");

        // 1. Settle box on floor and verify live contact force telemetry (`last_contacts_flat`).
        for _ in 0..80 {
            rt.step_ctrl_default(&[]).expect("settle step");
        }
        let ncon = rt.last_contact_count();
        let contacts = rt.last_contacts_flat();
        assert!(ncon >= 1, "settled box must report floor contacts");
        assert_eq!(contacts.len(), ncon * 13);
        let total_fn: f64 = (0..ncon).map(|i| contacts[i * 13 + 8]).sum();
        let weight = 9.81;
        assert!(
            (total_fn - weight).abs() / weight < 0.08,
            "total normal contact force {total_fn} N must support box weight {weight} N"
        );
        // Floor normal points +Z.
        assert!(contacts[7] > 0.99);

        // 2. Click-pick center pixel through `top_cam` (`pick_camera_pixel`).
        let pick_json = rt
            .pick_camera_pixel("top_cam", 32, 24, 16, 12, 10.0, false)
            .expect("pick center");
        assert!(
            pick_json.contains("\"geom_name\":\"target_box\"")
                && pick_json.contains("\"link_name\":\"box_body\"")
                && pick_json.contains("\"link_index\":0"),
            "pick JSON missing target metadata: {pick_json}"
        );
        // Miss far away beyond short cutoff returns empty string "".
        let miss = rt
            .pick_camera_pixel("top_cam", 32, 24, 16, 12, 0.2, false)
            .expect("pick miss");
        assert!(miss.is_empty());

        // 3. Begin live running spring-damper 3D drag, lift & pull box in +X/+Z, verify motion & release!
        assert!(!rt.is_live_drag_active());
        rt.begin_live_drag("box_body", 0.0, 0.0, 0.15, true, true)
            .expect("begin live drag");
        assert!(rt.is_live_drag_active());
        rt.move_live_drag(0.45, 0.0, 0.40).expect("move live drag");
        rt.rotate_live_drag(0.0, 0.0, 1.0, 0.4)
            .expect("rotate live drag");
        let q_before = rt.qpos();
        for _ in 0..50 {
            rt.step_interactive_frame(0.01, &[])
                .expect("step interactive with drag");
        }
        let q_after = rt.qpos();
        assert!(
            q_after[0] > q_before[0] + 0.10 && q_after[2] > q_before[2] + 0.10,
            "live 3D drag must lift and pull box toward target: before={q_before:?} after={q_after:?}"
        );
        rt.end_live_drag();
        assert!(!rt.is_live_drag_active());
        assert!(rt.move_live_drag(0.1, 0.0, 0.0).is_err());
    }

    #[test]
    fn wasm_camera_info_pose_fwdinv_touch_grid_gravity_and_sdf_bowl() {
        let mjcf = r#"
<mujoco model="wasm_full_perception">
  <compiler angle="degree"/>
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast"/>
  <extension>
    <plugin plugin="mujoco.sdf.bowl">
      <instance name="bowl_inst">
        <config key="radius" value="0.40"/>
        <config key="height" value="0.0"/>
        <config key="thickness" value="0.02"/>
      </instance>
    </plugin>
  </extension>
  <worldbody>
    <camera name="tracker" pos="0 -1.5 0.8" mode="targetbody" target="ball" fovy="50" ipd="0.065" resolution="64 48"/>
    <geom name="bowl_geom" type="sdf" pos="0 0 0.50" rgba="0.2 0.7 0.9 1">
      <plugin instance="bowl_inst"/>
    </geom>
    <body name="ball" pos="0 0 0.25">
      <freejoint align="true"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.002 0.002 0.002"/>
      <geom name="ball_geom" type="sphere" size="0.06"/>
      <site name="palm_tactile" pos="0 0 0"/>
    </body>
  </worldbody>
  <custom>
    <numeric name="fog.density" data="0.15"/>
    <text name="env.tag" data="bowl_demo"/>
  </custom>
</mujoco>"#;

        let mut rt = WasmRoboticsScene::from_mjcf(mjcf).expect("load WASM SDF bowl scene");
        let cjson = rt.custom_data_json();
        assert!(
            cjson.contains("\"fog.density\":[0.15]") && cjson.contains("\"env.tag\":\"bowl_demo\""),
            "unexpected custom_data_json: {cjson}"
        );

        // 1. Live camera metadata & pose (`camera_info_json`, `camera_pose`).
        let info = rt.camera_info_json("tracker").expect("camera info json");
        assert!(
            info.contains("\"name\":\"tracker\"")
                && info.contains("\"mode\":\"targetbody\"")
                && info.contains("\"target_body\":\"ball\"")
                && info.contains("\"resolution\":[64,48]"),
            "unexpected camera_info_json: {info}"
        );
        let cam_pose = rt.camera_pose("tracker").expect("camera pose");
        assert_eq!(cam_pose.len(), 7);
        assert!((cam_pose[1] - (-1.5)).abs() < 1e-12 && (cam_pose[2] - 0.8).abs() < 1e-12);

        // 2. Settle sphere inside hollow SDF bowl and audit `check_fwdinv` (< 1e-10, non-mutating).
        for _ in 0..100 {
            rt.step_ctrl_default(&[]).expect("step bowl");
        }
        let ball_pose = rt.body_pose("ball").expect("ball pose");
        assert!(
            ball_pose[2] > 0.14 && ball_pose[2] < 0.23,
            "ball must settle inside SDF bowl bottom (~0.18 m), got z={}",
            ball_pose[2]
        );
        let q_before = rt.qpos();
        let fwdinv = rt.check_fwdinv(0.005, &[]).expect("check_fwdinv");
        assert_eq!(fwdinv.len(), 3);
        assert!(
            fwdinv[0] < 1.0e-10,
            "check_fwdinv linf_abs_err must vanish: {fwdinv:?}"
        );
        assert_eq!(rt.qpos(), q_before, "check_fwdinv must be non-mutating");

        // 3. Foveal spherical tactile grid (`evaluate_touch_grid_at_site`) captures the bowl support force!
        let grid = rt
            .evaluate_touch_grid_at_site(
                "palm_tactile",
                4,
                4,
                core::f64::consts::TAU,
                core::f64::consts::PI,
                1.0,
                3,
                true,
                true,
            )
            .expect("evaluate_touch_grid_at_site");
        assert_eq!(grid.len(), 3 * 4 * 4);
        let sum_normal_n: f64 = grid[..16].iter().sum();
        assert!(
            sum_normal_n > 5.0,
            "tactile normal force integral {sum_normal_n} N must reflect bowl support of 1 kg sphere"
        );

        // 4. Live zero-rebuild `set_gravity` flips gravity upward and lifts the sphere!
        assert!(rt.set_gravity(f64::NAN, 0.0, 0.0).is_err());
        rt.set_gravity(0.0, 0.0, 9.81).expect("invert gravity");
        let z_before = rt.body_pose("ball").unwrap()[2];
        for _ in 0..30 {
            rt.step_ctrl_default(&[]).expect("step inverted gravity");
        }
        let z_after = rt.body_pose("ball").unwrap()[2];
        assert!(
            z_after > z_before + 0.05,
            "inverted gravity must lift sphere upward: before={z_before}, after={z_after}"
        );
    }

    #[test]
    fn wasm_export_mjcf_mjz_split_step_and_fd_derivatives() {
        let mjcf = r#"
<mujoco model="wasm_fd_export">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <body name="pend" pos="0 0 1.0">
      <joint name="hinge" type="hinge" axis="0 1 0" damping="0.2"/>
      <inertial pos="0 0 -0.25" mass="1.0" diaginertia="0.02 0.02 0.01"/>
      <geom name="rod" type="capsule" fromto="0 0 0 0 0 -0.5" size="0.02"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="act" joint="hinge" gear="1.0"/>
  </actuator>
  <sensor>
    <jointpos name="s_pos" joint="hinge"/>
  </sensor>
</mujoco>"#;

        let mut rt = WasmRoboticsScene::from_mjcf(mjcf).expect("load pendulum");
        let mut rt_split = WasmRoboticsScene::from_mjcf(mjcf).expect("load split pendulum");

        // 1. Split step1/step2Ctrl matches stepCtrl bit-for-bit!
        for _ in 0..5 {
            let s_direct = rt.step_ctrl(0.005, &[0.6]).expect("step_ctrl");
            let _ncon = rt_split.step1(0.005).expect("step1");
            let s_split = rt_split.step2_ctrl(&[0.6]).expect("step2_ctrl");
            assert_eq!(s_direct, s_split);
            assert_eq!(rt.qpos(), rt_split.qpos());
            assert_eq!(rt.qvel(), rt_split.qvel());
        }

        // 2. Non-mutating analytical qDeriv, transitionFdJson, and inverseFdJson!
        let q_before = rt.qpos();
        let v_before = rt.qvel();
        let qderiv = rt
            .smooth_vel_jacobian_flat(0.005, &[0.6])
            .expect("smoothVelJacobianFlat");
        assert_eq!(qderiv.len(), 1);
        assert!(
            (qderiv[0] + 0.2).abs() < 1.0e-12,
            "expected qDeriv == -damping (-0.2), got {}",
            qderiv[0]
        );
        let tfd = rt
            .transition_fd_json(0.005, &[0.6], 1.0e-6, true, true)
            .expect("transitionFdJson");
        assert!(tfd.starts_with("{\"nx\":2,\"nv\":1,\"na\":0,\"nu\":1,\"ns\":1,\"a\":["));
        let c_start = tfd.find("\"c\":[").expect("c array") + 5;
        let c_end = c_start + tfd[c_start..].find(']').expect("c end");
        let c_vals: Vec<f64> = tfd[c_start..c_end]
            .split(',')
            .map(|s| s.parse::<f64>().expect("finite f64 in c"))
            .collect();
        assert_eq!(c_vals.len(), 2);
        assert!(
            (c_vals[0] - 1.0).abs() < 1.0e-2,
            "unexpected ds_pos/dq: {:?}",
            c_vals
        );
        let ifd = rt
            .inverse_fd_json(0.005, &[0.6], &[1.0], 1.0e-6, true, false)
            .expect("inverseFdJson");
        assert!(ifd.starts_with("{\"nv\":1,\"ns\":0,\"df_dq\":["));
        assert!(ifd.contains("\"ds_da\":null"));
        let da_start = ifd.find("\"df_da\":[").expect("df_da") + 9;
        let da_end = da_start + ifd[da_start..].find(']').expect("df_da end");
        let df_da: f64 = ifd[da_start..da_end].parse().expect("finite df_da");
        let m00 = rt.full_mass_matrix().expect("mass")[0];
        assert!(
            (df_da - (m00 + 0.005 * 0.2)).abs() < 1.0e-6,
            "DfDa={df_da} must match M + dt*damping = {}",
            m00 + 0.005 * 0.2
        );
        assert_eq!(rt.qpos(), q_before);
        assert_eq!(rt.qvel(), v_before);

        // 3. Canonical MJCF & .mjz round-trip reload!
        let xml_out = rt.export_mjcf(true).expect("exportMjcf");
        assert!(xml_out.contains("live_state"));
        let mjz_out = rt.export_mjz(true).expect("exportMjz");
        let reloaded = WasmRoboticsScene::from_mjz(&mjz_out, "model").expect("reload mjz");
        assert_eq!(reloaded.nq(), 1);
        assert_eq!(reloaded.nu(), 1);

        // 4. Live fluid medium control + checkpoint/restore restores BOTH gravity and fluid medium!
        let cp = rt.checkpoint();
        rt.set_gravity(0.0, 0.0, 9.81).expect("invert gravity");
        rt.set_fluid_medium(1.225, 1.81e-5, 8.0, 0.0, 0.0)
            .expect("set crosswind fluid");
        let fm = rt.fluid_medium_json();
        assert!(fm.contains("\"density_kg_m3\":1.225"));
        assert!(fm.contains("\"wind_m_s\":[8,0,0]"));
        rt.restore(&cp).expect("restore checkpoint");
        let fm_restored = rt.fluid_medium_json();
        assert!(fm_restored.contains("\"density_kg_m3\":0"));
        assert!(
            (rt.scene.world.config().gravity_world[2] + 9.81).abs() < 1.0e-12,
            "restore must revert gravity_world back to checkpoint value"
        );

        // 5. Live geom sliding friction & actuator gain mutators + MJCF copyback export
        //    + checkpoint/restore rollback parity!
        let cp_before_tune = rt.checkpoint();
        let orig_mu = rt.geom_friction("rod").unwrap()[0];
        let orig_gain = rt.actuator_gain("act").unwrap();
        rt.set_geom_sliding_friction("rod", 0.33)
            .expect("set rod friction");
        assert!((rt.geom_friction("rod").unwrap()[0] - 0.33).abs() < 1.0e-12);
        rt.set_actuator_gain("act", 2.5).expect("set motor gain");
        assert!((rt.actuator_gain("act").unwrap() - 2.5).abs() < 1.0e-12);
        let xml_tuned = rt.export_mjcf(false).expect("export tuned mjcf");
        let rt_reloaded = WasmRoboticsScene::from_mjcf(&xml_tuned).expect("reload tuned mjcf");
        assert!((rt_reloaded.geom_friction("rod").unwrap()[0] - 0.33).abs() < 1.0e-9);
        assert!((rt_reloaded.actuator_gain("act").unwrap() - 2.5).abs() < 1.0e-9);
        rt.restore(&cp_before_tune).expect("restore pre-tune checkpoint");
        assert!((rt.geom_friction("rod").unwrap()[0] - orig_mu).abs() < 1.0e-12);
        assert!((rt.actuator_gain("act").unwrap() - orig_gain).abs() < 1.0e-12);
    }

    #[test]
    fn wasm_robotics_delayed_noisy_sensors_and_checkpoint_replay() {
        let xml = r#"
<mujoco model="wasm_delayed_sensors">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="arm" pos="0 0 1">
      <joint name="j" type="hinge" axis="0 1 0"/>
      <inertial pos="0 0 0" mass="1" diaginertia="0.05 0.05 0.05"/>
      <geom name="ball" type="sphere" size="0.04"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="m" joint="j" gear="2.0" nsample="12" delay="0.015" interp="zoh"/>
  </actuator>
  <sensor>
    <jointpos name="s_del" joint="j" nsample="16" delay="0.015" interval="0.005" interp="linear" noise="0.01"/>
    <jointpos name="s_live" joint="j" nsample="0" delay="0"/>
  </sensor>
</mujoco>"#;

        let mut rt = WasmRoboticsScene::from_mjcf(xml).expect("load delayed wasm scene");
        assert!(rt.has_delayed_sensors());

        for _ in 0..8 {
            rt.step_ctrl_default(&[2.0]).expect("step delayed");
        }
        let cp_mid = rt.checkpoint();
        for _ in 0..8 {
            rt.step_ctrl_default(&[2.0]).expect("step post-cp");
        }
        let del_final = rt.delayed_sensors().expect("delayedSensors");
        assert!(
            (del_final[0] - del_final[1]).abs() > 1.0e-3,
            "15ms delayed sensor ({}) must lag live sensor ({})",
            del_final[0],
            del_final[1]
        );
        let noisy1 = rt.delayed_sensors_noisy(42, 7).expect("noisy1");
        let noisy2 = rt.delayed_sensors_noisy(42, 7).expect("noisy2");
        let noisy3 = rt.delayed_sensors_noisy(43, 7).expect("noisy3");
        assert_eq!(noisy1, noisy2);
        assert_ne!(noisy1[0], del_final[0]);
        assert_ne!(noisy1[0], noisy3[0]);

        // 0-ULP checkpoint/restore replay across BOTH delayed actuator & delayed sensor bank!
        rt.restore(&cp_mid).expect("restore cp_mid");
        for _ in 0..8 {
            rt.step_ctrl_default(&[2.0]).expect("replay post-cp");
        }
        assert_eq!(rt.delayed_sensors().expect("replay delayed"), del_final);

        // Reset cleanly reseeds delayed sensor bank at t = 0.
        rt.reset_to_neutral().expect("reset neutral");
        assert_eq!(rt.delayed_sensors().expect("post-reset delayed"), vec![0.0, 0.0]);

        // Multi-substep stepInteractiveFrame must record EVERY substep into delayed_sensors,
        // matching manual stepCtrlDefault substeps to 0 ULPs!
        let mut rt_frame = WasmRoboticsScene::from_mjcf(xml).expect("load frame copy");
        let mut rt_step = WasmRoboticsScene::from_mjcf(xml).expect("load step copy");
        let mut total_exec = 0usize;
        for _ in 0..3 {
            let n_exec = rt_frame
                .step_interactive_frame(0.010, &[2.0])
                .expect("interactive 2-substep frame");
            assert_eq!(n_exec, 2);
            total_exec += n_exec;
        }
        assert_eq!(total_exec, 6);
        for _ in 0..total_exec {
            rt_step.step_ctrl_default(&[2.0]).expect("manual step");
        }
        assert_eq!(
            rt_frame.delayed_sensors().expect("frame delayed"),
            rt_step.delayed_sensors().expect("step delayed"),
            "stepInteractiveFrame must match stepCtrlDefault on delayedSensors to 0 ULPs"
        );

        // Atomic restore check: restoring a foreign checkpoint from a same-nq scene with a
        // DIFFERENT sensor bank must fail closed and leave live qpos & steps untouched!
        let foreign_xml = xml.replace(
            "<jointpos name=\"s_live\" joint=\"j\" nsample=\"0\" delay=\"0\"/>",
            "",
        );
        let mut foreign = WasmRoboticsScene::from_mjcf(&foreign_xml).expect("load foreign");
        foreign.step_ctrl_default(&[-3.0]).expect("step foreign");
        let foreign_cp = foreign.checkpoint();
        let q_before_bad = rt_step.qpos();
        let steps_before_bad = rt_step.steps();
        assert!(rt_step.restore(&foreign_cp).is_err());
        assert_eq!(rt_step.qpos(), q_before_bad);
        assert_eq!(rt_step.steps(), steps_before_bad);
    }

    #[test]
    fn wasm_robotics_tactile_taxels_at_site_and_native_mjcf_tactile_sensor() {
        let xml = r#"
<mujoco model="wasm_tactile_skin">
  <compiler angle="radian" discardvisual="true"/>
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <extension>
    <plugin plugin="mujoco.sdf.bowl">
      <instance name="bowl_sdf">
        <config key="radius" value="0.10"/>
        <config key="height" value="0.0"/>
        <config key="thickness" value="0.01"/>
      </instance>
    </plugin>
  </extension>
  <asset>
    <mesh name="finger_mesh"
          vertex="0 0 -0.02  0 0 0.03  0.01 0 -0.02"
          face="0 1 2"/>
  </asset>
  <worldbody>
    <geom name="bowl" type="sdf" pos="0 0 0.10" friction="0.6 0.005 0.0001">
      <plugin instance="bowl_sdf"/>
    </geom>
    <body name="probe" pos="0 0 0.02">
      <joint name="j_x" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/>
      <geom name="pad_skin" type="sphere" size="0.01" contype="0" conaffinity="0"/>
      <site name="pad_site" pos="0 0 -0.02"/>
    </body>
  </worldbody>
  <sensor>
    <tactile name="finger_tactile" geom="pad_skin" mesh="finger_mesh"
             nsample="6" delay="0.005" interp="zoh"/>
  </sensor>
</mujoco>"#;

        let mut rt = WasmRoboticsScene::from_mjcf(xml).expect("load wasm tactile scene");
        assert_eq!(rt.sensor_dim(), 9);
        assert!(rt.has_delayed_sensors());

        // Native MJCF <sensor><tactile> reads exact 0.01 m depth at vertex 0 (z = 0.00)
        // and 0.0 m at vertex 1 (z = 0.05 in open bowl cavity).
        let sens = rt.evaluate_sensors().expect("evaluate native tactile");
        assert!((sens[0] - 0.01).abs() < 1.0e-12);
        assert_eq!(sens[1], 0.0);
        let delayed = rt.delayed_sensors().expect("delayed native tactile");
        assert!((delayed[0] - 0.01).abs() < 1.0e-12);

        // Flat tactile patch query anchored at pad_site (3x3 = 9 taxels, 3 channels = 27 scalars).
        let patch_depth_only = rt
            .evaluate_tactile_taxels_at_site("pad_site", 3, 3, 0.005, 0.005, 0.0, false)
            .expect("flat tactile patch depth-only");
        assert_eq!(patch_depth_only.len(), 9);
        assert!((patch_depth_only[4] - 0.01).abs() < 1.0e-12);

        let patch_3ch = rt
            .evaluate_tactile_taxels_at_site("pad_site", 3, 3, 0.005, 0.005, 0.0, true)
            .expect("flat tactile patch 3ch");
        assert_eq!(patch_3ch.len(), 27);
        assert!((patch_3ch[4] - 0.01).abs() < 1.0e-12);

        // Unknown site or zero grid resolution fails closed.
        assert!(
            rt.evaluate_tactile_taxels_at_site("missing_site", 2, 2, 0.01, 0.01, 0.0, false)
                .is_err()
        );
        assert!(
            rt.evaluate_tactile_taxels_at_site("pad_site", 0, 2, 0.01, 0.01, 0.0, false)
                .is_err()
        );
    }

    #[test]
    fn wasm_robotics_drivetrain_presets_step_telemetry_and_history_scrub_0_ulp() {
        let xml = r#"<mujoco model="wasm_optimus_drivetrain">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="arm" pos="0 0 1.0">
      <joint name="shoulder_pitch" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.35 0 0" size="0.035" mass="2.0"/>
    </body>
  </worldbody>
</mujoco>"#;
        let mut rt = WasmRoboticsScene::from_mjcf(xml).expect("load wasm arm");
        let id = rt
            .attach_drivetrain_preset("shoulder_pitch", "optimus_rotary_shoulder")
            .expect("attach harmonic preset");
        assert_eq!(id, 0);
        assert_eq!(rt.drivetrain_count(), 1);
        assert!(rt.attach_drivetrain_preset("shoulder_pitch", "nonexistent").is_err());
        assert_eq!(
            rt.shared_dc_bus_telemetry_json().expect("unattached bus"),
            "{\"attached\":false}"
        );
        assert!(rt.attach_shared_dc_bus_preset("unknown_pack", 0.8).is_err());
        rt.attach_shared_dc_bus_preset("optimus_52v_pack", 0.85)
            .expect("attach Optimus 52V shared pack");

        rt.set_drivetrain_pd_command(id, -0.35, 0.0, 220.0, 22.0, 0.0, true)
            .expect("set motor-encoder PD");
        for _ in 0..40 {
            rt.step_ctrl_default(&[]).expect("step 1");
        }
        let cursor_mid = rt.history_cursor();
        for _ in 0..40 {
            rt.step_ctrl_default(&[]).expect("step 2");
        }
        let q_end = rt.qpos()[0];
        let tel_end = rt.drivetrain_telemetry_json(id).expect("telemetry json");
        let bus_end = rt.shared_dc_bus_telemetry_json().expect("bus telemetry json");
        assert!(q_end < -0.15, "harmonic shoulder must lift arm in WASM scene: q={q_end}");
        assert!(
            tel_end.contains("\"hasReceipt\":true")
                && tel_end.contains("\"dualEncoderTorqueNm\":")
                && tel_end.contains("\"windingTempK\":")
        );
        assert!(bus_end.contains("\"attached\":true") && bus_end.contains("\"hasReceipt\":true"));

        // Scrub back to mid-frame and replay 40 steps -> 0-ULP bit-identical!
        assert!(rt.scrub_history_to(cursor_mid).expect("scrub back"));
        for _ in 0..40 {
            rt.step_ctrl_default(&[]).expect("replay");
        }
        assert_eq!(rt.qpos()[0].to_bits(), q_end.to_bits());
        assert_eq!(rt.drivetrain_telemetry_json(id).expect("tel replay"), tel_end);
        assert_eq!(
            rt.shared_dc_bus_telemetry_json().expect("bus replay"),
            bus_end
        );

        // Engage power-off mechanical holding brake (`setDrivetrainBrakeHold`) -> 0 W draw & sticks!
        rt.set_drivetrain_brake_hold(id).expect("engage brake hold");
        for _ in 0..20 {
            rt.step_ctrl_default(&[]).expect("step brake hold");
        }
        let tel_brake = rt.drivetrain_telemetry_json(id).expect("brake telemetry");
        assert!(
            tel_brake.contains("\"isSticking\":true"),
            "BrakeHold must stick shoulder statically in WASM: {tel_brake}"
        );

        // Switch to Albu-Schäffer dual-encoder torque-feedback impedance servo & reject bad gains:
        assert!(
            rt.set_drivetrain_torque_feedback_pd_command(id, 0.0, 0.0, 100.0, 10.0, 0.0, -1.0, 0.0)
                .is_err()
        );
        rt.set_drivetrain_torque_feedback_pd_command(id, -0.40, 0.0, 220.0, 20.0, 0.0, 1.5, 0.005)
            .expect("set torque-feedback PD");
        for _ in 0..20 {
            rt.step_ctrl_default(&[]).expect("step torque-feedback PD");
        }
        let tel_tf = rt.drivetrain_telemetry_json(id).expect("tf telemetry");
        assert!(
            tel_tf.contains("\"hasReceipt\":true") && tel_tf.contains("\"dualEncoderTorqueNm\":"),
            "TorqueFeedbackPd must emit full telemetry in WASM: {tel_tf}"
        );
    }

    #[test]
    fn native_rigid_optimus_arm_trajectory_matches_wasm_parity_reference_0_ulp() {
        const MODEL_XML: &str = include_str!("../tests/fixtures/rigid_optimus_arm.xml");
        const REF_JSON: &str = include_str!("../tests/fixtures/rigid_optimus_arm_native_ref.json");
        const DT_S: f64 = 0.002;
        const TOTAL_STEPS: usize = 40;
        const CHECKPOINT_STEP: usize = 20;

        let mut scene = LoadedRoboticsScene::from_mjcf_default(MODEL_XML).expect("load rigid arm");
        assert_eq!(scene.world.qpos().len(), 2);
        assert_eq!(scene.world.qvel().len(), 2);
        assert_eq!(scene.actuators.len(), 1);
        assert_eq!(scene.link_count(), 2);
        assert_eq!(scene.mocap_count(), 1);
        assert_eq!(scene.sensor_bank.total_dim, 16);
        assert_eq!(scene.drivetrain_count(), 2);

        scene
            .set_drivetrain_command(
                0,
                DrivetrainCommand::MotorEncoderPd {
                    target_q: -0.35,
                    target_qd: 0.0,
                    kp_joint: 220.0,
                    kd_joint: 22.0,
                    ff_torque: 0.0,
                },
            )
            .expect("phase 1 shoulder PD");
        scene
            .set_drivetrain_command(
                1,
                DrivetrainCommand::JointPd {
                    target_q: 0.25,
                    target_qd: 0.0,
                    kp: 120.0,
                    kd: 10.0,
                    ff_torque: 0.0,
                },
            )
            .expect("phase 1 elbow PD");

        let mut sbuf = vec![0.0_f64; scene.sensor_bank.total_dim];
        let mut steps_json = String::with_capacity(16_384);
        let mut cp20 = None;

        for step in 1..=TOTAL_STEPS {
            let ctrl = if step <= CHECKPOINT_STEP {
                [1.5_f64]
            } else {
                [-1.25_f64]
            };
            scene
                .step_ctrl_with_perturb(DT_S, &ctrl, None)
                .expect("step rigid native");
            let poses = scene.link_poses_flat().expect("link poses");
            assert_eq!(poses.len(), 14);
            scene.evaluate_sensors(&mut sbuf).expect("eval sensors");

            if step > 1 {
                steps_json.push_str(",\n");
            }
            let _ = write!(
                steps_json,
                "    {{\"step\":{step},\"time_s\":{},\"link_poses\":",
                scene.world.time_s()
            );
            push_json_f64_array(&mut steps_json, &poses);
            steps_json.push_str(",\"sensors\":");
            push_json_f64_array(&mut steps_json, &sbuf);
            steps_json.push('}');

            if step == CHECKPOINT_STEP {
                cp20 = Some(scene.checkpoint_full());
                scene
                    .set_drivetrain_command(
                        0,
                        DrivetrainCommand::TorqueFeedbackPd {
                            target_q: -0.45,
                            target_qd: 0.0,
                            kp: 240.0,
                            kd: 20.0,
                            ff_torque: 0.0,
                            torque_fb_gain: 1.5,
                            torque_damp_s: 0.005,
                        },
                    )
                    .expect("phase 2 shoulder TorqueFeedbackPd");
                scene
                    .set_drivetrain_command(1, DrivetrainCommand::JointTorque(-2.5))
                    .expect("phase 2 elbow torque");
            }
        }

        let dt0 = scene
            .last_drivetrain_receipt(0)
            .expect("drivetrain 0 receipt");
        let dt0_st = scene.drivetrain_state(0).expect("drivetrain 0 state");
        let dt1 = scene
            .last_drivetrain_receipt(1)
            .expect("drivetrain 1 receipt");
        let dt1_st = scene.drivetrain_state(1).expect("drivetrain 1 state");
        let bus_st = scene.shared_dc_bus_state().expect("shared bus state");
        let primary_end_poses = scene.link_poses_flat().expect("primary end poses");
        let primary_end_sensors = sbuf.clone();

        // Native restore + replay 0-ULP proof.
        let cp20 = cp20.expect("checkpoint at step 20");
        scene.restore_full(&cp20).expect("restore cp20");
        scene
            .set_drivetrain_command(
                0,
                DrivetrainCommand::TorqueFeedbackPd {
                    target_q: -0.45,
                    target_qd: 0.0,
                    kp: 240.0,
                    kd: 20.0,
                    ff_torque: 0.0,
                    torque_fb_gain: 1.5,
                    torque_damp_s: 0.005,
                },
            )
            .expect("replay shoulder cmd");
        scene
            .set_drivetrain_command(1, DrivetrainCommand::JointTorque(-2.5))
            .expect("replay elbow cmd");
        for _ in (CHECKPOINT_STEP + 1)..=TOTAL_STEPS {
            scene
                .step_ctrl_with_perturb(DT_S, &[-1.25], None)
                .expect("replay step");
        }
        assert_eq!(
            scene.link_poses_flat().expect("replay poses"),
            primary_end_poses
        );
        scene.evaluate_sensors(&mut sbuf).expect("replay sensors");
        assert_eq!(sbuf, primary_end_sensors);

        // Native restore + branch-on-resume reference (BrakeHold on shoulder, +4 Nm elbow, ctrl=+3).
        scene.restore_full(&cp20).expect("restore cp20 for branch");
        scene
            .set_drivetrain_command(0, DrivetrainCommand::BrakeHold)
            .expect("branch brake hold");
        scene
            .set_drivetrain_command(1, DrivetrainCommand::JointTorque(4.0))
            .expect("branch elbow torque");
        for _ in (CHECKPOINT_STEP + 1)..=TOTAL_STEPS {
            scene
                .step_ctrl_with_perturb(DT_S, &[3.0], None)
                .expect("branch step");
        }
        let branch_poses = scene.link_poses_flat().expect("branch poses");
        let mut branch_sensors = vec![0.0_f64; scene.sensor_bank.total_dim];
        scene
            .evaluate_sensors(&mut branch_sensors)
            .expect("branch sensors");
        assert!(
            (branch_sensors[0] - primary_end_sensors[0]).abs() > 1.0e-3
                || (branch_sensors[1] - primary_end_sensors[1]).abs() > 1.0e-2,
            "branch schedule must diverge cleanly from primary trajectory"
        );

        let mut json = String::with_capacity(24_576);
        json.push_str("{\n");
        json.push_str("  \"schema\": \"frankensim.robotics.wasm_parity_ref.v1\",\n");
        json.push_str("  \"case\": \"rigid_optimus_arm\",\n");
        json.push_str("  \"model_file\": \"tests/fixtures/rigid_optimus_arm.xml\",\n");
        let _ = writeln!(json, "  \"dt_s\": {DT_S},");
        let _ = writeln!(json, "  \"total_steps\": {TOTAL_STEPS},");
        let _ = writeln!(json, "  \"checkpoint_step\": {CHECKPOINT_STEP},");
        json.push_str(
            "  \"pose_channels\": [\n\
             \x20   {\"name\": \"upper_arm.px\", \"unit\": \"m\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"upper_arm.py\", \"unit\": \"m\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"upper_arm.pz\", \"unit\": \"m\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"upper_arm.qw\", \"unit\": \"1\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"upper_arm.qx\", \"unit\": \"1\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"upper_arm.qy\", \"unit\": \"1\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"upper_arm.qz\", \"unit\": \"1\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"forearm.px\", \"unit\": \"m\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"forearm.py\", \"unit\": \"m\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"forearm.pz\", \"unit\": \"m\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"forearm.qw\", \"unit\": \"1\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"forearm.qx\", \"unit\": \"1\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"forearm.qy\", \"unit\": \"1\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"forearm.qz\", \"unit\": \"1\", \"tol\": 1e-10}\n\
             \x20 ],\n",
        );
        json.push_str(
            "  \"sensor_channels\": [\n\
             \x20   {\"name\": \"s_q_shoulder\", \"unit\": \"rad\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"s_q_elbow\", \"unit\": \"rad\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"s_v_shoulder\", \"unit\": \"rad/s\", \"tol\": 1e-9},\n\
             \x20   {\"name\": \"s_v_elbow\", \"unit\": \"rad/s\", \"tol\": 1e-9},\n\
             \x20   {\"name\": \"s_tip_pos.x\", \"unit\": \"m\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"s_tip_pos.y\", \"unit\": \"m\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"s_tip_pos.z\", \"unit\": \"m\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"s_tip_quat.w\", \"unit\": \"1\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"s_tip_quat.x\", \"unit\": \"1\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"s_tip_quat.y\", \"unit\": \"1\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"s_tip_quat.z\", \"unit\": \"1\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"s_tip_gyro.x\", \"unit\": \"rad/s\", \"tol\": 1e-9},\n\
             \x20   {\"name\": \"s_tip_gyro.y\", \"unit\": \"rad/s\", \"tol\": 1e-9},\n\
             \x20   {\"name\": \"s_tip_gyro.z\", \"unit\": \"rad/s\", \"tol\": 1e-9},\n\
             \x20   {\"name\": \"s_pe\", \"unit\": \"J\", \"tol\": 1e-9},\n\
             \x20   {\"name\": \"s_ke\", \"unit\": \"J\", \"tol\": 1e-9}\n\
             \x20 ],\n",
        );
        json.push_str("  \"steps\": [\n");
        json.push_str(&steps_json);
        json.push_str("\n  ],\n");
        let _ = writeln!(
            json,
            "  \"final_drivetrains\": [\n\
             \x20   {{\"index\":0,\"outputTorqueNm\":{},\"dualEncoderTorqueNm\":{},\"windingTempK\":{}}},\n\
             \x20   {{\"index\":1,\"outputTorqueNm\":{},\"dualEncoderTorqueNm\":{},\"windingTempK\":{}}}\n\
             \x20 ],",
            dt0.output_torque_nm,
            dt0.dual_encoder_estimated_torque_nm,
            dt0_st.winding_temp_k,
            dt1.output_torque_nm,
            dt1.dual_encoder_estimated_torque_nm,
            dt1_st.winding_temp_k,
        );
        let _ = writeln!(
            json,
            "  \"final_dc_bus\": {{\"busVoltageV\":{},\"socFraction\":{}}},",
            bus_st.bus_voltage_v, bus_st.soc_fraction
        );
        let _ = write!(
            json,
            "  \"branch_final\": {{\"step\":{TOTAL_STEPS},\"time_s\":{},\"link_poses\":",
            scene.world.time_s()
        );
        push_json_f64_array(&mut json, &branch_poses);
        json.push_str(",\"sensors\":");
        push_json_f64_array(&mut json, &branch_sensors);
        json.push_str("}\n}\n");

        if std::env::var_os("FS_WRITE_ROBOTICS_PARITY_REF").is_some() {
            let out_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/rigid_optimus_arm_native_ref.json");
            std::fs::write(&out_path, &json).expect("write rigid parity reference json");
        } else {
            assert_eq!(
                json, REF_JSON,
                "native rigid_optimus_arm trajectory drifted from checked-in WASM parity reference"
            );
        }

        // Verify WasmRoboticsScene refuses foreign checkpoints from an identically-shaped scene
        // without mutating target state.
        let mut s1 = WasmRoboticsScene::from_mjcf(MODEL_XML).expect("load s1");
        let mut s2 = WasmRoboticsScene::from_mjcf(MODEL_XML).expect("load s2");
        s1.step_ctrl(DT_S, &[1.5]).expect("step s1");
        let cp1 = s1.checkpoint();
        let err = s2.restore(&cp1).expect_err("foreign checkpoint must refuse");
        assert!(
            err.contains("\"code\":\"checkpoint-restore-refused\""),
            "unexpected refusal json: {err}"
        );
        assert_eq!(s2.steps(), 0);
        assert_eq!(s2.time_s(), 0.0);
    }

    #[test]
    fn wave_r3_3_zero_copy_views_hot_reload_asset_store_batch_and_ux_inspectors() {
        let included_body = r#"
<mujocoinclude>
  <body name="pend" pos="0 0 1">
    <joint name="hinge" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
    <geom name="rod" type="capsule" fromto="0 0 0 0 0 -0.5" size="0.04" mass="1.0"/>
    <site name="tip" pos="0 0 -0.5" size="0.02"/>
  </body>
</mujocoinclude>
"#;
        let root_xml = r#"
<mujoco model="r3_3_wasm">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1"/>
    <camera name="eye" pos="0 -1.5 1.0" xyaxes="1 0 0 0 0 1"/>
    <include file="parts/pend.xml"/>
  </worldbody>
  <actuator>
    <motor name="drv" joint="hinge" gear="1" ctrlrange="-5 5"/>
  </actuator>
  <sensor>
    <jointpos name="s_q" joint="hinge"/>
    <rangefinder name="s_rf" site="tip"/>
  </sensor>
</mujoco>
"#;
        let mut store = WasmAssetStore::new();
        store.add_xml("parts/pend.xml", included_body);
        assert_eq!(store.xml_count(), 1);
        assert_eq!(store.binary_count(), 0);

        let mut scene =
            WasmRoboticsScene::from_mjcf_with_assets(root_xml, "", &store).expect("load with vfs");
        assert!(scene.qpos_ptr() != 0 && scene.qpos_len() == 1);
        assert!(scene.qvel_ptr() != 0 && scene.qvel_len() == 1);
        assert!(scene.link_poses_ptr() != 0 && scene.link_poses_len() == 7);

        let mut u_buf = WasmF64Buffer::new(1);
        assert!(u_buf.ptr() != 0 && u_buf.len() == 1);
        assert!(u_buf.set(0, 2.0));
        let mut f32_buf = WasmF32Buffer::new(4);
        assert!(f32_buf.ptr() != 0 && f32_buf.len() == 4 && f32_buf.set(0, 1.5));

        scene.configure_history(true, 2);
        let hist0 = scene.history_len();
        for _ in 0..4 {
            scene.step_ctrl_buffer(0.002, &u_buf).expect("step");
        }
        assert_eq!(scene.history_len(), hist0 + 2, "stride=2 must record 2 of 4 steps");

        let n_sens = scene.refresh_sensors().expect("refresh sensors");
        assert_eq!(n_sens, 2);
        assert!(scene.sensors_ptr() != 0 && scene.sensors_len() == 2);

        let rgb = scene
            .render_camera_rgb("eye", 4, 4, 10.0, true)
            .expect("rgb");
        assert_eq!(rgb.len(), 4 * 4 * 3);
        assert!(scene.camera_rgb_ptr() != 0 && scene.camera_rgb_len() == rgb.len());

        // All 14 overlay flags + packed binary debug stream.
        let dbg_json = scene.debug_scene_json_flags(0x3FFF).expect("debug json");
        assert!(dbg_json.contains("joint_axis"));
        assert!(dbg_json.contains("com_plumb"));
        assert!(dbg_json.contains("frame_axes"));
        assert!(dbg_json.contains("label_3d"));
        let n_prim = scene.pack_debug_scene_f64(0x3FFF).expect("pack debug f64");
        assert!(n_prim > 0);
        assert_eq!(scene.debug_scene_packed_f64_len(), n_prim * 18);
        assert!(scene.debug_scene_packed_f64_ptr() != 0);

        // Save keyframe + lossless CopyKey XML + inspectors + profiler.
        scene.save_live_keyframe("snap1").expect("save keyframe");
        let kf_xml = scene.format_keyframe_xml("snap1", true).expect("format keyframe");
        assert!(kf_xml.contains("<key name=\"snap1\""));
        assert!(kf_xml.contains("qpos="));
        assert!(kf_xml.contains("ctrl="));
        assert!(scene.inspect_joints_json().contains("\"name\":\"hinge\""));
        assert!(scene.inspect_actuators_json().contains("\"name\":\"drv\""));
        assert_eq!(scene.inspect_equalities_json(), "[]");
        assert_eq!(scene.inspect_tendons_json(), "[]");
        scene.enable_profiler(32);
        assert!(scene.profiler_json().contains("\"capacity\":32"));
        scene.disable_profiler();
        assert_eq!(scene.profiler_json(), "{\"enabled\":false}");

        // Live transactional hot-reload: migrate surviving hinge state + atomic rollback on error.
        let q_before = scene.qpos();
        let t_before = scene.time_s();
        assert!(q_before[0].abs() > 1e-6);
        let edited_xml = r#"
<mujoco model="r3_3_wasm_v2">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1"/>
    <body name="pend" pos="0 0 1">
      <joint name="hinge" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
      <geom name="rod" type="capsule" fromto="0 0 0 0 0 -0.6" size="0.04" mass="1.2"/>
    </body>
    <body name="extra" pos="1 0 1">
      <joint name="extra_j" type="hinge" axis="0 1 0"/>
      <geom name="eb" type="sphere" size="0.1" mass="0.5"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="drv" joint="hinge" gear="1" ctrlrange="-5 5"/>
  </actuator>
</mujoco>
"#;
        let rec_json = scene.recompile_from_mjcf(edited_xml).expect("hot reload");
        assert!(rec_json.contains("\"jointsMigrated\":1"));
        assert!(rec_json.contains("\"jointsReset\":1"));
        assert_eq!(scene.qpos()[0].to_bits(), q_before[0].to_bits());
        assert_eq!(scene.qpos()[1], 0.0);
        assert_eq!(scene.time_s().to_bits(), t_before.to_bits());

        let q_snap = scene.qpos();
        assert!(scene.recompile_from_mjcf("<mujoco><broken").is_err());
        assert_eq!(scene.qpos(), q_snap, "broken XML must roll back atomically");

        // Thin WASM vectorized batch runner.
        let batch_xml = r#"
<mujoco model="batch_pend">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="b" pos="0 0 1">
      <joint name="j" type="hinge" axis="0 1 0"/>
      <geom name="g" type="sphere" size="0.1" mass="1.0"/>
    </body>
  </worldbody>
  <actuator><motor name="m" joint="j" gear="1"/></actuator>
  <sensor><jointpos name="sq" joint="j"/></sensor>
</mujoco>
"#;
        let mut batch = WasmRoboticsSceneBatch::from_mjcf(batch_xml, 3).expect("batch");
        assert_eq!(batch.count(), 3);
        assert_eq!(batch.nu(), 1);
        assert_eq!(batch.obs_dim(), 1);
        assert!(batch.obs_ptr() != 0 && batch.obs_len() == 3);
        assert!(batch.link_poses_ptr() != 0 && batch.link_poses_len() == 21);
        batch.step_all_flat(0.002, &[-2.0, 0.0, 2.0]).expect("step batch");
        let obs1 = batch.obs_flat();
        assert!(obs1[0] < 0.0 && obs1[2] > 0.0);
        batch.reset_indices(&[0]).expect("reset env 0");
        let obs2 = batch.obs_flat();
        assert_eq!(obs2[0], 0.0);
        assert_eq!(obs2[2].to_bits(), obs1[2].to_bits());
    }

    #[test]
    fn wasm_differential_drivetrain_mjcf_and_preset_bindings_drive_coupled_ankle() {
        let ankle_xml = r#"
<mujoco model="optimus_ankle">
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <body name="ankle_pitch_body" pos="0 0 0.5">
      <joint name="ankle_pitch" type="hinge" axis="0 1 0"/>
      <geom name="g_p" type="sphere" size="0.04" mass="0.25"/>
      <body name="foot_body" pos="0 0 0">
        <joint name="ankle_roll" type="hinge" axis="1 0 0"/>
        <geom name="g_r" type="box" size="0.10 0.05 0.02" mass="0.85"/>
      </body>
    </body>
  </worldbody>
  <custom>
    <text name="fs_differential_drivetrain:ankle_pitch,ankle_roll" data="optimus_linear_ankle_pair"/>
    <text name="fs_shared_dc_bus" data="optimus_52v_pack 0.9"/>
  </custom>
</mujoco>
"#;
        let mut rt = WasmRoboticsScene::from_mjcf(ankle_xml).expect("load differential ankle");
        assert_eq!(rt.differential_drivetrain_count(), 1);
        rt.set_differential_drivetrain_torque_command(0, 40.0, -20.0)
            .expect("set coupled torque");
        for _ in 0..20 {
            rt.step_ctrl(0.002, &[]).expect("step 1");
        }
        let cursor_mid = rt.history_cursor();
        for _ in 0..20 {
            rt.step_ctrl(0.002, &[]).expect("step 2");
        }
        let q = rt.qpos();
        assert!(
            q[0] > 0.03 && q[1] < -0.03,
            "Optimus 3D pushrod ankle in WASM runtime must accelerate pitch (+) and roll (-): {q:?}"
        );
        let diff_json = rt
            .differential_drivetrain_telemetry_json(0)
            .expect("diff telemetry json");
        assert!(
            diff_json.contains("\"hasReceipt\":true")
                && diff_json.contains("\"outputTorquesNm\":[")
                && diff_json.contains("\"jacobian\":[[")
        );
        let bus_json = rt.shared_dc_bus_telemetry_json().expect("bus json");
        assert!(bus_json.contains("\"attached\":true") && bus_json.contains("\"hasReceipt\":true"));

        // 0-ULP history scrub & replay parity across 2-DoF differential pair + shared DC bus:
        assert!(rt.scrub_history_to(cursor_mid).expect("scrub back"));
        for _ in 0..20 {
            rt.step_ctrl(0.002, &[]).expect("replay");
        }
        assert_eq!(rt.qpos(), q);
        assert_eq!(
            rt.differential_drivetrain_telemetry_json(0).expect("replay diff"),
            diff_json
        );
        assert_eq!(
            rt.shared_dc_bus_telemetry_json().expect("replay bus"),
            bus_json
        );

        // Direct runtime API attach on a clean 2-DoF G1 ankle MJCF:
        let g1_xml = r#"
<mujoco model="g1_ankle">
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <body name="p" pos="0 0 0.5">
      <joint name="left_ankle_pitch_joint" type="hinge" axis="0 1 0"/>
      <geom name="gp" type="sphere" size="0.03" mass="0.15"/>
      <body name="r" pos="0 0 0">
        <joint name="left_ankle_roll_joint" type="hinge" axis="1 0 0"/>
        <geom name="gr" type="box" size="0.09 0.04 0.02" mass="0.6"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"#;
        let mut g1 = WasmRoboticsScene::from_mjcf(g1_xml).expect("load g1 ankle");
        let idx = g1
            .attach_differential_drivetrain_preset(
                "left_ankle_pitch_joint",
                "left_ankle_roll_joint",
                "unitree_g1_parallel_ankle",
            )
            .expect("attach g1 parallel ankle");
        assert_eq!(idx, 0);
        assert_eq!(g1.differential_drivetrain_count(), 1);
        g1.set_differential_drivetrain_pd_command(0, 0.25, -0.15, 0.0, 0.0, 80.0, 60.0, 2.0, 2.0, 0.0, 0.0)
            .expect("set pd");
        for _ in 0..15 {
            g1.step_ctrl(0.002, &[]).expect("step g1");
        }
        let qg = g1.qpos();
        assert!(
            qg[0] > 0.02 && qg[1] < -0.02,
            "G1 parallel ankle in WASM runtime must track pitch (+) and roll (-): {qg:?}"
        );
    }
}
