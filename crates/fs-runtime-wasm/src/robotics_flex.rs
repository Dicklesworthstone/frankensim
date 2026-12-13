//! Browser / Node `wasm-bindgen` surface over
//! [`fs_runtime::robotics_flex::LoadedFlexRoboticsScene`] (opt-in feature
//! `robotics-flex`).
//!
//! Exposes coupled articulated rigid-body + mixed 2D curved-rest $CR_1$ shell +
//! 3D hyperelastic tetrahedral `<flexcomp>` simulation with two-way rigid
//! reaction wrenches, L8 dynamic-BVH 2D cloth self-collision, watertight
//! multi-flex deformable-to-deformable contact, kinematic mocap driving,
//! Three.js-ready flat vertex/index buffers, and 0-ULP checkpoints.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use core::fmt::Write as _;
use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::VecDeque;

static NEXT_FLEX_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

use fs_runtime::RuntimeRefusal;
use fs_runtime::robotics_flex::{
    CavityGasState, FLEX_SEGMENTATION_ID_OFFSET, FlexDebugOverlayOptions, FlexRayHit,
    FlexSpringDrag, LoadedFlexRoboticsCheckpoint, LoadedFlexRoboticsScene, PolytropicGasCard,
};
use fs_runtime::robotics_import::{
    CameraOutputMask, CameraTrackingMode, SensorSamplingSpec, ZipReadLimits,
};
use fs_runtime::robotics_sensors::{RoboticsSensorBank, RoboticsSensorBankCheckpoint};
use fs_runtime::robotics_world::{
    DebugOverlayOptions, DebugScene, DrivetrainCommand, GeomSurfaceVelocity, RoboticsWorld,
    StepControl, TouchGridDeposition, TouchGridDescriptor, TouchGridSensor, TouchGridTarget,
    TouchGridWrenchFrame,
};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

use crate::push_json_str;
use crate::robotics::{
    WasmAssetStore, cols_3xnv_to_row_major, parse_sensor_sampling_spec, serialize_custom_data_json,
    serialize_debug_scene_json, serialize_drivetrain_telemetry_json,
    serialize_shared_dc_bus_telemetry_json, spatial_jacobian_to_row_major, validate_flat7_pose,
};

/// Default bounded timeline scrub history ring length for [`WasmFlexRoboticsScene`]
/// (`64` full rigid + deformable 0-ULP checkpoints with branch-on-resume).
const DEFAULT_WASM_FLEX_HISTORY_FRAMES: usize = 64;

fn flex_err(code: &'static str, stage: &'static str, detail: impl Into<String>) -> String {
    RuntimeRefusal::new(code, stage, detail).to_json()
}

fn push_json_f64(out: &mut String, v: f64) {
    if v.is_finite() {
        let _ = write!(out, "{v}");
    } else {
        out.push_str("null");
    }
}

fn cavity_gas_state_to_json(state: CavityGasState) -> String {
    let mut out = String::with_capacity(192);
    out.push_str("{\"volume_m3\":");
    push_json_f64(&mut out, state.volume_m3);
    out.push_str(",\"absolute_pressure_pa\":");
    push_json_f64(&mut out, state.absolute_pressure_pa);
    out.push_str(",\"gauge_pressure_pa\":");
    push_json_f64(&mut out, state.gauge_pressure_pa);
    out.push_str(",\"potential_energy_j\":");
    push_json_f64(&mut out, state.potential_energy_j);
    out.push_str(",\"bulk_modulus_pa\":");
    push_json_f64(&mut out, state.bulk_modulus_pa);
    out.push('}');
    out
}

fn flex_ray_hit_to_json(hit: &FlexRayHit) -> String {
    let mut out = String::with_capacity(256);
    let _ = write!(
        out,
        "{{\"flex_idx\":{},\"flex_name\":",
        hit.flex_idx
    );
    push_json_str(&mut out, &hit.flex_name);
    let _ = write!(
        out,
        ",\"triangle_idx\":{},\"nearest_node_idx\":{},\"distance_m\":",
        hit.triangle_idx, hit.nearest_node_idx
    );
    push_json_f64(&mut out, hit.distance_m);
    out.push_str(",\"barycentric\":[");
    push_json_f64(&mut out, hit.barycentric[0]);
    out.push(',');
    push_json_f64(&mut out, hit.barycentric[1]);
    out.push(',');
    push_json_f64(&mut out, hit.barycentric[2]);
    out.push_str("],\"point_world\":[");
    push_json_f64(&mut out, hit.point_world[0]);
    out.push(',');
    push_json_f64(&mut out, hit.point_world[1]);
    out.push(',');
    push_json_f64(&mut out, hit.point_world[2]);
    out.push_str("],\"normal_world\":[");
    push_json_f64(&mut out, hit.normal_world[0]);
    out.push(',');
    push_json_f64(&mut out, hit.normal_world[1]);
    out.push(',');
    push_json_f64(&mut out, hit.normal_world[2]);
    out.push_str("]}");
    out
}

/// Reusable in-memory save of one [`WasmFlexRoboticsScene`], including rigid
/// world state, actuators, all deformable solids/shells, and persistent AL
/// contact multipliers.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub struct WasmFlexRoboticsCheckpoint {
    instance_id: u64,
    inner: LoadedFlexRoboticsCheckpoint,
    steps: u64,
    delayed_bank: Option<(Option<SensorSamplingSpec>, RoboticsSensorBankCheckpoint)>,
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl WasmFlexRoboticsCheckpoint {
    /// Captured simulation clock `[s]`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = timeS))]
    #[must_use]
    pub fn time_s(&self) -> f64 {
        self.inner.time_s()
    }

    /// Captured accepted coupled step count.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.steps
    }
}

/// Browser / Node wrapper around [`LoadedFlexRoboticsScene`] exposing coupled
/// rigid + deformable `<flexcomp>` stepping, flat vertex/triangle buffers for
/// Three.js / WebGL rendering, kinematic mocap driving, and 0-ULP checkpoints.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub struct WasmFlexRoboticsScene {
    instance_id: u64,
    inner: LoadedFlexRoboticsScene,
    pacer: StepControl,
    history: VecDeque<(LoadedFlexRoboticsCheckpoint, u64)>,
    history_cursor: usize,
    history_enabled: bool,
    history_stride: u32,
    history_max_frames: usize,
    history_step_counter: u64,
    sensor_buf: Vec<f64>,
    link_poses_buf: Vec<f64>,
    flex_positions_buf: Vec<f64>,
    delayed_sensors: Option<RoboticsSensorBank>,
    delayed_default_sampling: Option<SensorSamplingSpec>,
    debug_scene: DebugScene,
    steps: u64,
    last_active_flex_contacts: usize,
    last_active_self_contacts: usize,
    last_active_flex_flex_contacts: usize,
    last_total_reaction_norm_n: f64,
    last_total_plastic_dissipated_j: f64,
    last_total_yielded_elements: usize,
}

impl WasmFlexRoboticsScene {
    fn from_loaded(mut inner: LoadedFlexRoboticsScene) -> Result<Self, String> {
        let pacer = StepControl::new(inner.scene.default_dt_s)
            .map_err(|e| flex_err("invalid-timestep", "load", e.to_string()))?;
        let sensor_dim = inner.scene.sensor_bank.total_dim;
        let delayed_sensors = if inner.scene.has_mjcf_sensor_history_or_noise() {
            Some(
                inner
                    .build_delayed_sensor_bank(None, "wasm-flex-robotics-mjcf")
                    .map_err(|e| flex_err("sensor-bank-init-failed", "load", e.to_string()))?,
            )
        } else {
            None
        };
        let mut link_poses_buf = vec![0.0_f64; inner.scene.link_count() * 7];
        inner
            .scene
            .write_link_poses_flat_into(&mut link_poses_buf)
            .map_err(|e| flex_err("fk-failed", "load", e.to_string()))?;
        let mut history = VecDeque::with_capacity(DEFAULT_WASM_FLEX_HISTORY_FRAMES);
        history.push_back((inner.checkpoint_full(), 0));
        let instance_id = NEXT_FLEX_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            instance_id,
            inner,
            pacer,
            history,
            history_cursor: 0,
            history_enabled: true,
            history_stride: 1,
            history_max_frames: DEFAULT_WASM_FLEX_HISTORY_FRAMES,
            history_step_counter: 0,
            sensor_buf: vec![0.0_f64; sensor_dim],
            link_poses_buf,
            flex_positions_buf: Vec::new(),
            delayed_sensors,
            delayed_default_sampling: None,
            debug_scene: DebugScene::default(),
            steps: 0,
            last_active_flex_contacts: 0,
            last_active_self_contacts: 0,
            last_active_flex_flex_contacts: 0,
            last_total_reaction_norm_n: 0.0,
            last_total_plastic_dissipated_j: 0.0,
            last_total_yielded_elements: 0,
        })
    }

    fn refresh_link_poses_cache(&mut self) -> Result<(), String> {
        let needed = self.inner.scene.link_count() * 7;
        if self.link_poses_buf.len() != needed {
            self.link_poses_buf.resize(needed, 0.0);
        }
        self.inner
            .scene
            .write_link_poses_flat_into(&mut self.link_poses_buf)
            .map_err(|e| flex_err("fk-failed", "kinematics", e.to_string()))
    }

    fn record_delayed_sensors_if_active(&mut self) -> Result<(), String> {
        if let Some(ref mut bank) = self.delayed_sensors {
            self.inner
                .record_sensor_bank(bank)
                .map_err(|e| flex_err("sensor-bank-record-failed", "sensors", e.to_string()))?;
        }
        Ok(())
    }

    fn reseed_delayed_sensors_if_active(&mut self) -> Result<(), String> {
        if self.delayed_sensors.is_some() {
            let bank = self
                .inner
                .build_delayed_sensor_bank(self.delayed_default_sampling, "wasm-flex-robotics-mjcf")
                .map_err(|e| flex_err("sensor-bank-reset-failed", "reset", e.to_string()))?;
            self.delayed_sensors = Some(bank);
        }
        Ok(())
    }

    fn clear_step_stats(&mut self) {
        self.last_active_flex_contacts = 0;
        self.last_active_self_contacts = 0;
        self.last_active_flex_flex_contacts = 0;
        self.last_total_reaction_norm_n = 0.0;
        self.last_total_plastic_dissipated_j = 0.0;
        self.last_total_yielded_elements = 0;
    }

    fn record_current_history_frame(&mut self) {
        if !self.history_enabled || self.history_max_frames == 0 {
            return;
        }
        let stride = u64::from(self.history_stride.max(1));
        self.history_step_counter = self.history_step_counter.saturating_add(1);
        if stride > 1 && self.history_step_counter % stride != 0 {
            return;
        }
        if self.history_cursor + 1 < self.history.len() {
            self.history.truncate(self.history_cursor + 1);
        }
        while self.history.len() >= self.history_max_frames {
            let _ = self.history.pop_front();
        }
        self.history
            .push_back((self.inner.checkpoint_full(), self.steps));
        self.history_cursor = self.history.len() - 1;
    }

    fn reset_history_to_current(&mut self) {
        self.history.clear();
        self.history_step_counter = 0;
        if self.history_enabled && self.history_max_frames > 0 {
            self.history
                .push_back((self.inner.checkpoint_full(), self.steps));
        }
        self.history_cursor = 0;
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl WasmFlexRoboticsScene {
    /// Parse and compile an MJCF XML string with virtual `<include>` XMLs and binary
    /// mesh/heightfield assets from a [`WasmAssetStore`] (`R4`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = fromMjcfWithAssets))]
    pub fn from_mjcf_with_assets(
        xml: &str,
        entry_dir: &str,
        assets: &WasmAssetStore,
    ) -> Result<Self, String> {
        let inner = LoadedFlexRoboticsScene::from_mjcf_with_virtual_assets(
            xml,
            entry_dir,
            assets.xml_files(),
            assets.binary_files(),
        )
        .map_err(|e| flex_err("mjcf-flex-load-failed", "load", e.to_string()))?;
        Self::from_loaded(inner)
    }

    /// Parse and compile an MJCF XML string containing articulated bodies and
    /// 2D shell / 3D solid `<flexcomp>` deformables.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = fromMjcf))]
    pub fn from_mjcf(xml: &str) -> Result<Self, String> {
        let inner = LoadedFlexRoboticsScene::from_mjcf_default(xml)
            .map_err(|e| flex_err("mjcf-flex-load-failed", "load", e.to_string()))?;
        Self::from_loaded(inner)
    }

    /// Unpack and compile a self-contained `.mjz` archive containing articulated
    /// bodies and `<flexcomp>` deformables.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = fromMjz))]
    pub fn from_mjz(archive_bytes: &[u8], archive_stem: &str) -> Result<Self, String> {
        let stem = if archive_stem.is_empty() {
            None
        } else {
            Some(archive_stem)
        };
        let inner = LoadedFlexRoboticsScene::from_mjz_bytes_default(archive_bytes, stem)
            .map_err(|e| flex_err("mjz-flex-load-failed", "load", e.to_string()))?;
        Self::from_loaded(inner)
    }

    /// Generalized position dimension (`nq`).
    #[must_use]
    pub fn nq(&self) -> usize {
        self.inner.scene.world.qpos().len()
    }

    /// Generalized velocity / DOF dimension (`nv`).
    #[must_use]
    pub fn nv(&self) -> usize {
        self.inner.scene.world.qvel().len()
    }

    /// Actuator control vector dimension (`nu`).
    #[must_use]
    pub fn nu(&self) -> usize {
        self.inner.scene.actuators.len()
    }

    /// Surviving articulated link count.
    #[must_use]
    pub fn nlinks(&self) -> usize {
        self.inner.scene.link_count()
    }

    /// Kinematic `<body mocap="true">` count.
    #[must_use]
    pub fn nmocap(&self) -> usize {
        self.inner.scene.mocap_count()
    }

    /// Compiled `<flexcomp>` deformable body count.
    #[must_use]
    pub fn nflex(&self) -> usize {
        self.inner.flex_count()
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
        self.inner.scene.default_dt_s
    }

    /// Current simulation clock `[s]`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = timeS))]
    #[must_use]
    pub fn time_s(&self) -> f64 {
        self.inner.scene.world.time_s()
    }

    /// Total accepted coupled steps executed on this scene.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Whether two-way rigid reaction wrenches from flex contacts are enabled.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = twoWayRigidCoupling))]
    #[must_use]
    pub fn two_way_rigid_coupling(&self) -> bool {
        self.inner.two_way_rigid_coupling
    }

    /// Toggle two-way rigid reaction wrenches from deformable contacts.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setTwoWayRigidCoupling))]
    pub fn set_two_way_rigid_coupling(&mut self, enabled: bool) {
        self.inner.two_way_rigid_coupling = enabled;
    }

    /// Whether L8 dynamic-BVH 2D shell self-collision resolution is enabled.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = enableSelfCollision))]
    #[must_use]
    pub fn enable_self_collision(&self) -> bool {
        self.inner.enable_self_collision
    }

    /// Toggle L8 dynamic-BVH 2D shell self-collision resolution.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setEnableSelfCollision))]
    pub fn set_enable_self_collision(&mut self, enabled: bool) {
        self.inner.enable_self_collision = enabled;
    }

    /// Whether multi-flex deformable-to-deformable surface contact is enabled.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = enableFlexToFlexContact))]
    #[must_use]
    pub fn enable_flex_to_flex_contact(&self) -> bool {
        self.inner.enable_flex_to_flex_contact
    }

    /// Toggle multi-flex deformable-to-deformable surface contact.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setEnableFlexToFlexContact))]
    pub fn set_enable_flex_to_flex_contact(&mut self, enabled: bool) {
        self.inner.enable_flex_to_flex_contact = enabled;
    }

    /// Canonical JSON array describing every compiled `<flexcomp>` body
    /// (`name`, `is_shell`, `node_count`, `triangle_count`, `mass_kg`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = flexSummaryJson))]
    #[must_use]
    pub fn flex_summary_json(&self) -> String {
        let mut out = String::with_capacity(128 * self.nflex().max(1));
        out.push('[');
        for (i, name) in self.inner.flex_names().iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let dim = self.inner.flex_dim(i).unwrap_or(0);
            let is_shell = self.inner.flex_is_shell(i).unwrap_or(false);
            let is_rod = self.inner.flex_is_rod(i).unwrap_or(false);
            let node_count = self.inner.flex_positions(i).map_or(0, <[[f64; 3]]>::len);
            let tri_count = self.inner.flex_surface_triangles(i).map_or(0, |t| t.len());
            let emb_vert_count = self
                .inner
                .flex_embedded_vertices(i)
                .map_or(0, <[[f64; 3]]>::len);
            let emb_tri_count = self
                .inner
                .flex_embedded_triangles(i)
                .map_or(0, |t| t.len());
            let mass_kg = self.inner.flex_total_mass_kg(i).unwrap_or(0.0);
            out.push_str("{\"name\":");
            push_json_str(&mut out, name);
            let _ = write!(
                out,
                ",\"dim\":{dim},\"is_rod\":{is_rod},\"is_shell\":{is_shell},\"node_count\":{node_count},\"triangle_count\":{tri_count},\"embedded_vertex_count\":{emb_vert_count},\"embedded_triangle_count\":{emb_tri_count},\"mass_kg\":"
            );
            push_json_f64(&mut out, mass_kg);
            out.push('}');
        }
        out.push(']');
        out
    }

    /// Look up the declaration index of a compiled `<flexcomp>` by name.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = flexIndex))]
    #[must_use]
    pub fn flex_index(&self, name: &str) -> Option<usize> {
        self.inner.flex_index_by_name(name)
    }

    /// Topological dimensionality of `flex_idx` (`1` = 1D DER rod, `2` = 2D shell, `3` = 3D solid).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = flexDim))]
    pub fn flex_dim(&self, flex_idx: usize) -> Result<u8, String> {
        self.inner.flex_dim(flex_idx).ok_or_else(|| {
            flex_err(
                "flex-out-of-range",
                "query",
                format!("flex index {flex_idx} out of range (nflex={})", self.nflex()),
            )
        })
    }

    /// Whether `flex_idx` is a 1D Discrete Elastic Rod/cable (`true`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = flexIsRod))]
    pub fn flex_is_rod(&self, flex_idx: usize) -> Result<bool, String> {
        self.inner.flex_is_rod(flex_idx).ok_or_else(|| {
            flex_err(
                "flex-out-of-range",
                "query",
                format!("flex index {flex_idx} out of range (nflex={})", self.nflex()),
            )
        })
    }

    /// Whether `flex_idx` is a 2D shell (`true`) or 1D/3D deformable (`false`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = flexIsShell))]
    pub fn flex_is_shell(&self, flex_idx: usize) -> Result<bool, String> {
        self.inner.flex_is_shell(flex_idx).ok_or_else(|| {
            flex_err(
                "flex-out-of-range",
                "query",
                format!("flex index {flex_idx} out of range (nflex={})", self.nflex()),
            )
        })
    }

    /// Number of deformable nodes in `flex_idx`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = flexNodeCount))]
    pub fn flex_node_count(&self, flex_idx: usize) -> Result<usize, String> {
        self.inner
            .flex_positions(flex_idx)
            .map(<[[f64; 3]]>::len)
            .ok_or_else(|| {
                flex_err(
                    "flex-out-of-range",
                    "query",
                    format!("flex index {flex_idx} out of range (nflex={})", self.nflex()),
                )
            })
    }

    /// Live world-frame node positions of `flex_idx` packed as a flat
    /// `[x0, y0, z0, x1, y1, z1, ...]` (`3 * n_nodes`) buffer for WebGL / Three.js.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = flexPositionsFlat))]
    pub fn flex_positions_flat(&self, flex_idx: usize) -> Result<Vec<f64>, String> {
        let pts = self.inner.flex_positions(flex_idx).ok_or_else(|| {
            flex_err(
                "flex-out-of-range",
                "query",
                format!("flex index {flex_idx} out of range (nflex={})", self.nflex()),
            )
        })?;
        let mut out = Vec::with_capacity(pts.len() * 3);
        for p in pts {
            out.extend_from_slice(p);
        }
        Ok(out)
    }

    /// Live world-frame node velocities of `flex_idx` packed as a flat
    /// `[vx0, vy0, vz0, ...]` (`3 * n_nodes`) buffer.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = flexVelocitiesFlat))]
    pub fn flex_velocities_flat(&self, flex_idx: usize) -> Result<Vec<f64>, String> {
        let vels = self.inner.flex_velocities(flex_idx).ok_or_else(|| {
            flex_err(
                "flex-out-of-range",
                "query",
                format!("flex index {flex_idx} out of range (nflex={})", self.nflex()),
            )
        })?;
        let mut out = Vec::with_capacity(vels.len() * 3);
        for v in vels {
            out.extend_from_slice(v);
        }
        Ok(out)
    }

    /// Outward-oriented exterior surface triangle indices of `flex_idx` packed as
    /// a flat `[i0, i1, i2, ...]` (`3 * n_tris`) `Uint32Array` for WebGL / Three.js
    /// indexed meshes (boundary faces for 3D solids; mesh triangles for 2D shells).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = flexSurfaceTrianglesFlat))]
    pub fn flex_surface_triangles_flat(&self, flex_idx: usize) -> Result<Vec<u32>, String> {
        let tris = self.inner.flex_surface_triangles(flex_idx).ok_or_else(|| {
            flex_err(
                "flex-out-of-range",
                "query",
                format!("flex index {flex_idx} out of range (nflex={})", self.nflex()),
            )
        })?;
        let mut out = Vec::with_capacity(tris.len() * 3);
        for &[a, b, c] in tris {
            let a_u32 = u32::try_from(a).map_err(|_| {
                flex_err("index-overflow", "query", "triangle vertex index exceeds u32::MAX")
            })?;
            let b_u32 = u32::try_from(b).map_err(|_| {
                flex_err("index-overflow", "query", "triangle vertex index exceeds u32::MAX")
            })?;
            let c_u32 = u32::try_from(c).map_err(|_| {
                flex_err("index-overflow", "query", "triangle vertex index exceeds u32::MAX")
            })?;
            out.push(a_u32);
            out.push(b_u32);
            out.push(c_u32);
        }
        Ok(out)
    }

    /// Live prolonged fine-surface world-frame vertex positions `[x0, y0, z0, ...]` (`3 * n_fine`)
    /// for an embedded-cage 3D solid (`dof="trilinear|quadratic|radial"`, `Q2`), or an empty `Vec`
    /// when `flex_idx` has no embedded fine surface. Paired 1:1 with [`Self::flex_embedded_triangles_flat`].
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = flexEmbeddedPositionsFlat))]
    pub fn flex_embedded_positions_flat(&self, flex_idx: usize) -> Result<Vec<f64>, String> {
        if flex_idx >= self.nflex() {
            return Err(flex_err(
                "flex-out-of-range",
                "query",
                format!("flex index {flex_idx} out of range (nflex={})", self.nflex()),
            ));
        }
        let Some(verts) = self.inner.flex_embedded_vertices(flex_idx) else {
            return Ok(Vec::new());
        };
        let mut out = Vec::with_capacity(verts.len() * 3);
        for v in verts {
            out.extend_from_slice(v);
        }
        Ok(out)
    }

    /// Fine-surface triangle indices `[i0, i1, i2, ...]` (`3 * n_fine_tris`) indexed strictly into
    /// [`Self::flex_embedded_positions_flat`] (`Q2`), or an empty `Vec` when `flex_idx` has no
    /// embedded fine surface.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = flexEmbeddedTrianglesFlat))]
    pub fn flex_embedded_triangles_flat(&self, flex_idx: usize) -> Result<Vec<u32>, String> {
        if flex_idx >= self.nflex() {
            return Err(flex_err(
                "flex-out-of-range",
                "query",
                format!("flex index {flex_idx} out of range (nflex={})", self.nflex()),
            ));
        }
        let Some(tris) = self.inner.flex_embedded_triangles(flex_idx) else {
            return Ok(Vec::new());
        };
        let mut out = Vec::with_capacity(tris.len() * 3);
        for &[a, b, c] in tris {
            let a_u32 = u32::try_from(a).map_err(|_| {
                flex_err(
                    "index-overflow",
                    "query",
                    "embedded triangle vertex index exceeds u32::MAX",
                )
            })?;
            let b_u32 = u32::try_from(b).map_err(|_| {
                flex_err(
                    "index-overflow",
                    "query",
                    "embedded triangle vertex index exceeds u32::MAX",
                )
            })?;
            let c_u32 = u32::try_from(c).map_err(|_| {
                flex_err(
                    "index-overflow",
                    "query",
                    "embedded triangle vertex index exceeds u32::MAX",
                )
            })?;
            out.push(a_u32);
            out.push(b_u32);
            out.push(c_u32);
        }
        Ok(out)
    }

    /// Mass-weighted world-frame center of mass `[x, y, z]` `[m]` of `flex_idx`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = flexCenterOfMass))]
    pub fn flex_center_of_mass(&self, flex_idx: usize) -> Result<Vec<f64>, String> {
        let com = self.inner.flex_center_of_mass(flex_idx).ok_or_else(|| {
            flex_err(
                "flex-out-of-range",
                "query",
                format!("flex index {flex_idx} out of range (nflex={})", self.nflex()),
            )
        })?;
        Ok(com.to_vec())
    }

    /// Generalized two-way deformable reaction torque/force vector `qfrc` (`len == nv`)
    /// applied onto the rigid articulated links during the most recent step.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = lastFlexReactionQfrc))]
    #[must_use]
    pub fn last_flex_reaction_qfrc(&self) -> Vec<f64> {
        self.inner.last_flex_reaction_qfrc().to_vec()
    }

    /// Attach a K7 closed-cavity polytropic gas law (`p * V^gamma = const`) to closed
    /// 2D shell `flex_idx`, returning the initial thermodynamic gas state as canonical JSON.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = attachFlexCavityGas))]
    pub fn attach_flex_cavity_gas(
        &mut self,
        flex_idx: usize,
        reference_pressure_pa: f64,
        ambient_pressure_pa: f64,
        polytropic_index: f64,
        reference_volume_m3: f64,
    ) -> Result<String, String> {
        let card = PolytropicGasCard {
            reference_pressure_pa,
            ambient_pressure_pa,
            polytropic_index,
            reference_volume_m3,
        };
        let state = self
            .inner
            .attach_flex_cavity_gas(flex_idx, card)
            .map_err(|e| flex_err("cavity-gas-attach-failed", "pneumatics", e.to_string()))?;
        Ok(cavity_gas_state_to_json(state))
    }

    /// Measure the exact current enclosed volume `V_0` of closed 2D shell `flex_idx` and
    /// attach a K7 polytropic gas cavity referenced to `V_0`, returning canonical JSON state.
    #[cfg_attr(
        target_arch = "wasm32",
        wasm_bindgen(js_name = attachFlexCavityGasAtCurrentVolume)
    )]
    pub fn attach_flex_cavity_gas_at_current_volume(
        &mut self,
        flex_idx: usize,
        reference_pressure_pa: f64,
        ambient_pressure_pa: f64,
        polytropic_index: f64,
    ) -> Result<String, String> {
        let state = self
            .inner
            .attach_flex_cavity_gas_at_current_volume(
                flex_idx,
                reference_pressure_pa,
                ambient_pressure_pa,
                polytropic_index,
            )
            .map_err(|e| flex_err("cavity-gas-attach-failed", "pneumatics", e.to_string()))?;
        Ok(cavity_gas_state_to_json(state))
    }

    /// Update the active K7 polytropic gas card on closed 2D shell `flex_idx` at runtime
    /// (pneumatic inflation/deflation actuation), returning updated JSON state.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setFlexCavityGasCard))]
    pub fn set_flex_cavity_gas_card(
        &mut self,
        flex_idx: usize,
        reference_pressure_pa: f64,
        ambient_pressure_pa: f64,
        polytropic_index: f64,
        reference_volume_m3: f64,
    ) -> Result<String, String> {
        let card = PolytropicGasCard {
            reference_pressure_pa,
            ambient_pressure_pa,
            polytropic_index,
            reference_volume_m3,
        };
        let state = self
            .inner
            .set_flex_cavity_gas_card(flex_idx, card)
            .map_err(|e| flex_err("cavity-gas-update-failed", "pneumatics", e.to_string()))?;
        Ok(cavity_gas_state_to_json(state))
    }

    /// Detach any active K7 polytropic cavity gas law from 2D shell `flex_idx`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = detachFlexCavityGas))]
    pub fn detach_flex_cavity_gas(&mut self, flex_idx: usize) -> Result<(), String> {
        self.inner
            .detach_flex_cavity_gas(flex_idx)
            .map_err(|e| flex_err("cavity-gas-detach-failed", "pneumatics", e.to_string()))
    }

    /// Live K7 cavity gas thermodynamic state for `flex_idx` as canonical JSON (`"null"`
    /// when detached or when `flex_idx` is a 3D solid).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = flexCavityGasStateJson))]
    pub fn flex_cavity_gas_state_json(&mut self, flex_idx: usize) -> Result<String, String> {
        let state_opt = self
            .inner
            .flex_cavity_gas_state(flex_idx)
            .map_err(|e| flex_err("cavity-gas-query-failed", "pneumatics", e.to_string()))?;
        Ok(state_opt.map_or_else(|| "null".to_owned(), cavity_gas_state_to_json))
    }

    /// Cast a world ray `(ox, oy, oz) + t * (dx, dy, dz)` up to `cutoff_m` against all live
    /// deformable surface triangles, returning `"null"` or canonical JSON [`FlexRayHit`].
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = raycastFlexJson))]
    pub fn raycast_flex_json(
        &self,
        ox: f64,
        oy: f64,
        oz: f64,
        dx: f64,
        dy: f64,
        dz: f64,
        cutoff_m: f64,
    ) -> Result<String, String> {
        let hit = self
            .inner
            .raycast_flex([ox, oy, oz], [dx, dy, dz], cutoff_m)
            .map_err(|e| flex_err("flex-raycast-failed", "picking", e.to_string()))?;
        Ok(hit.as_ref().map_or_else(|| "null".to_owned(), flex_ray_hit_to_json))
    }

    /// Pick a live deformable surface triangle and nearest node through pixel `(col, row)`
    /// of named MJCF `<camera>` at resolution `width × height`, returning `"null"` or JSON.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = pickFlexCameraPixelJson))]
    pub fn pick_flex_camera_pixel_json(
        &mut self,
        camera_name: &str,
        width: u32,
        height: u32,
        col: u32,
        row: u32,
        cutoff_m: f64,
    ) -> Result<String, String> {
        let hit = self
            .inner
            .pick_flex_camera_pixel(camera_name, width, height, col, row, cutoff_m)
            .map_err(|e| flex_err("flex-pick-failed", "picking", e.to_string()))?;
        Ok(hit.as_ref().map_or_else(|| "null".to_owned(), flex_ray_hit_to_json))
    }

    /// Activate or update an interactive 3D spring-damper pull handle on `(flex_idx, node_idx)`.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setFlexSpringDrag))]
    pub fn set_flex_spring_drag(
        &mut self,
        flex_idx: usize,
        node_idx: usize,
        tx: f64,
        ty: f64,
        tz: f64,
        stiffness_n_m: f64,
        damping_n_s_m: f64,
        max_force_n: f64,
    ) -> Result<(), String> {
        self.inner
            .set_flex_spring_drag(FlexSpringDrag {
                flex_idx,
                node_idx,
                target_world: [tx, ty, tz],
                stiffness_n_m,
                damping_n_s_m,
                max_force_n,
            })
            .map_err(|e| flex_err("flex-drag-failed", "picking", e.to_string()))
    }

    /// Release any active interactive deformable spring-damper pull handle.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = clearFlexSpringDrag))]
    pub fn clear_flex_spring_drag(&mut self) {
        self.inner.clear_flex_spring_drag();
    }

    /// Whether an interactive deformable spring-damper pull handle is currently active.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = isFlexSpringDragActive))]
    #[must_use]
    pub fn is_flex_spring_drag_active(&self) -> bool {
        self.inner.active_flex_spring_drag().is_some()
    }

    /// Set a persistent world-frame external force `[fx, fy, fz]` `[N]` on `(flex_idx, node_idx)`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setFlexNodeExternalForce))]
    pub fn set_flex_node_external_force(
        &mut self,
        flex_idx: usize,
        node_idx: usize,
        fx: f64,
        fy: f64,
        fz: f64,
    ) -> Result<(), String> {
        self.inner
            .set_flex_node_external_force(flex_idx, node_idx, [fx, fy, fz])
            .map_err(|e| flex_err("flex-force-failed", "forces", e.to_string()))
    }

    /// Clear all persistent external nodal forces across all deformable bodies.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = clearFlexExternalForces))]
    pub fn clear_flex_external_forces(&mut self) {
        self.inner.clear_flex_external_forces();
    }

    /// Canonical JSON summary of contact counts and reaction norm from the most recent step.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = lastStepSummaryJson))]
    #[must_use]
    pub fn last_step_summary_json(&self) -> String {
        let mut out = String::with_capacity(192);
        let _ = write!(
            out,
            "{{\"steps\":{},\"active_flex_contacts\":{},\"active_self_contacts\":{},\"active_flex_flex_contacts\":{},\"total_yielded_elements\":{},\"time_s\":",
            self.steps,
            self.last_active_flex_contacts,
            self.last_active_self_contacts,
            self.last_active_flex_flex_contacts,
            self.last_total_yielded_elements
        );
        push_json_f64(&mut out, self.time_s());
        out.push_str(",\"total_reaction_norm_n\":");
        push_json_f64(&mut out, self.last_total_reaction_norm_n);
        out.push_str(",\"total_plastic_dissipated_j\":");
        push_json_f64(&mut out, self.last_total_plastic_dissipated_j);
        out.push('}');
        out
    }

    /// Advance all `<flexcomp>` deformables, actuators, and rigid bodies by `dt_s` under `ctrl`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = stepCtrl))]
    pub fn step_ctrl(&mut self, dt_s: f64, ctrl: &[f64]) -> Result<u64, String> {
        let rep = self
            .inner
            .step_ctrl(dt_s, ctrl)
            .map_err(|e| flex_err("flex-step-failed", "step", e.to_string()))?;
        self.steps = self.steps.saturating_add(1);
        self.last_active_flex_contacts = rep.active_flex_contacts;
        self.last_active_self_contacts = rep.active_self_contacts;
        self.last_active_flex_flex_contacts = rep.active_flex_flex_contacts;
        self.last_total_reaction_norm_n = rep.total_reaction_norm_n;
        self.last_total_plastic_dissipated_j = rep.total_plastic_dissipated_j;
        self.last_total_yielded_elements = rep.total_yielded_elements;
        self.refresh_link_poses_cache()?;
        self.record_delayed_sensors_if_active()?;
        self.record_current_history_frame();
        Ok(self.steps)
    }

    /// Configure deformable scrub-history recording (`enabled`, `stride >= 1`, `max_frames`)
    /// so browser RL/real-time loops avoid cloning full deformable checkpoints every step (`R4`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = configureHistory))]
    pub fn configure_history(&mut self, enabled: bool, stride: u32, max_frames: usize) {
        self.history_enabled = enabled;
        self.history_stride = stride.max(1);
        self.history_max_frames = max_frames;
        if !enabled || max_frames == 0 {
            self.history.clear();
            self.history_cursor = 0;
        } else {
            while self.history.len() > max_frames {
                let _ = self.history.pop_front();
                self.history_cursor = self.history_cursor.saturating_sub(1);
            }
        }
    }

    /// Live transactional hot-reload from an edited MJCF XML string (`R1`), migrating both
    /// rigid state and surviving named `<flexcomp>` positions/velocities/plasticity.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = recompileFromMjcf))]
    pub fn recompile_from_mjcf(&mut self, xml: &str) -> Result<String, String> {
        let rec = self
            .inner
            .recompile_from_mjcf_str_default(xml)
            .map_err(|e| flex_err("flex-recompile-failed", "recompile", e.to_string()))?;
        self.sensor_buf
            .resize(self.inner.scene.sensor_bank.total_dim, 0.0);
        self.refresh_link_poses_cache()?;
        self.reseed_delayed_sensors_if_active()?;
        self.reset_history_to_current();
        Ok(format!(
            "{{\"untouchedT0Adopted\":{},\"jointsMigrated\":{},\"flexcompsMigrated\":{},\"flexcompsReset\":{}}}",
            rec.rigid.untouched_t0_adopted,
            rec.rigid.joints_migrated,
            rec.flexcomps_migrated,
            rec.flexcomps_reset,
        ))
    }

    /// Advance all `<flexcomp>` deformables, actuators, and rigid bodies by one
    /// MJCF `<option timestep=.../>` substep under `ctrl`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = stepCtrlDefault))]
    pub fn step_ctrl_default(&mut self, ctrl: &[f64]) -> Result<u64, String> {
        let dt_s = self.default_dt_s();
        self.step_ctrl(dt_s, ctrl)
    }

    /// Execute one wall-clock-paced interactive render frame using [`StepControl`],
    /// advancing coupled rigid + `<flexcomp>` physics in fixed `default_dt_s` substeps,
    /// recording every substep into any active delayed sensor bank, and auto-pausing
    /// on rigid or deformable divergence. Returns the number of executed substeps.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = stepInteractiveFrame))]
    pub fn step_interactive_frame(&mut self, wall_dt_s: f64, ctrl: &[f64]) -> Result<usize, String> {
        let nu = self.nu();
        if ctrl.len() != nu {
            return Err(flex_err(
                "invalid-ctrl-length",
                "step",
                format!("expected ctrl length {nu}, got {}", ctrl.len()),
            ));
        }
        if ctrl.iter().any(|v| !v.is_finite()) {
            return Err(flex_err(
                "invalid-ctrl",
                "step",
                "actuator control values must be finite",
            ));
        }
        let steps_requested = self.pacer.steps_for_frame(wall_dt_s);
        let dt_s = self.pacer.sim_dt_s();
        let mut steps_executed = 0usize;
        for _ in 0..steps_requested {
            self.step_ctrl(dt_s, ctrl)?;
            steps_executed += 1;
            let mut diverged = self
                .pacer
                .check_state(self.inner.scene.world.qpos())
                .or_else(|| self.pacer.check_state(self.inner.scene.world.qvel()))
                .is_some();
            if !diverged {
                for fi in 0..self.inner.flex_count() {
                    if let Some(positions) = self.inner.flex_positions(fi)
                        && positions
                            .iter()
                            .any(|p| self.pacer.check_state(p).is_some())
                    {
                        diverged = true;
                        break;
                    }
                }
            }
            if diverged {
                break;
            }
        }
        Ok(steps_executed)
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
            .map_err(|e| flex_err("invalid-speed-scale", "control", e.to_string()))
    }

    /// Number of valid 0-ULP timeline snapshots currently stored in scrub history.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = historyLen))]
    #[must_use]
    pub fn history_len(&self) -> usize {
        self.history.len()
    }

    /// Current logical timeline cursor (`0` = oldest, `historyLen() - 1` = tip).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = historyCursor))]
    #[must_use]
    pub fn history_cursor(&self) -> usize {
        self.history_cursor
    }

    /// Scrub the live rigid + deformable scene to logical history index `logical_idx`
    /// (clamped to `[0, historyLen() - 1]`) with 0-ULP replay fidelity and pause pacing.
    /// Stepping forward from an earlier cursor truncates the old future branch cleanly.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = scrubHistoryTo))]
    pub fn scrub_history_to(&mut self, logical_idx: usize) -> Result<bool, String> {
        if self.history.is_empty() {
            return Ok(false);
        }
        let target = logical_idx.min(self.history.len() - 1);
        let (cp, steps) = &self.history[target];
        self.inner
            .restore_full(cp)
            .map_err(|e| flex_err("history-scrub-failed", "history", e.to_string()))?;
        self.steps = *steps;
        self.history_cursor = target;
        self.pacer.clear_divergence();
        self.pacer.pause();
        self.clear_step_stats();
        self.refresh_link_poses_cache()?;
        self.reseed_delayed_sensors_if_active()?;
        Ok(true)
    }

    /// Scrub the live rigid + deformable scene by signed offset `delta` frames
    /// (clamped to `[0, historyLen() - 1]`) and pause pacing.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = scrubHistoryBy))]
    pub fn scrub_history_by(&mut self, delta: isize) -> Result<bool, String> {
        if self.history.is_empty() {
            return Ok(false);
        }
        let max_idx = (self.history.len() - 1) as isize;
        let next = (self.history_cursor as isize)
            .saturating_add(delta)
            .clamp(0, max_idx) as usize;
        self.scrub_history_to(next)
    }

    /// Copy of the live articulated generalized position vector `qpos`.
    #[must_use]
    pub fn qpos(&self) -> Vec<f64> {
        self.inner.scene.world.qpos().to_vec()
    }

    /// Copy of the live articulated generalized velocity vector `qvel`.
    #[must_use]
    pub fn qvel(&self) -> Vec<f64> {
        self.inner.scene.world.qvel().to_vec()
    }

    /// Zero-copy linear-memory pointer to `qpos` (`Float64Array` view, `R4`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = qposPtr))]
    #[must_use]
    pub fn qpos_ptr(&self) -> usize {
        self.inner.scene.world.qpos().as_ptr() as usize
    }

    /// Element count of the zero-copy `qpos` view (`R4`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = qposLen))]
    #[must_use]
    pub fn qpos_len(&self) -> usize {
        self.inner.scene.world.qpos().len()
    }

    /// Zero-copy linear-memory pointer to `qvel` (`Float64Array` view, `R4`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = qvelPtr))]
    #[must_use]
    pub fn qvel_ptr(&self) -> usize {
        self.inner.scene.world.qvel().as_ptr() as usize
    }

    /// Element count of the zero-copy `qvel` view (`R4`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = qvelLen))]
    #[must_use]
    pub fn qvel_len(&self) -> usize {
        self.inner.scene.world.qvel().len()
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

    /// Evaluate all rigid + deformable sensors in place into the linear-memory sensor buffer (`R4`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = refreshSensors))]
    pub fn refresh_sensors(&mut self) -> Result<usize, String> {
        self.inner
            .evaluate_sensors(&mut self.sensor_buf)
            .map_err(|e| flex_err("sensor-eval-failed", "sensors", e.to_string()))?;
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

    /// Populate the internal flat `3 * n_nodes` vertex buffer for `flex_idx` so JS can
    /// read it zero-copy via `flexPositionsPtr`/`flexPositionsLen` (`R4`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = refreshFlexPositionsFlat))]
    pub fn refresh_flex_positions_flat(&mut self, flex_idx: usize) -> Result<usize, String> {
        let pts = self.inner.flex_positions(flex_idx).ok_or_else(|| {
            flex_err(
                "invalid-flex-index",
                "query",
                format!("flex index {flex_idx} out of range"),
            )
        })?;
        self.flex_positions_buf.clear();
        self.flex_positions_buf.reserve(pts.len() * 3);
        for p in pts {
            self.flex_positions_buf.extend_from_slice(p);
        }
        Ok(self.flex_positions_buf.len())
    }

    /// Zero-copy linear-memory pointer to the most recently refreshed flat flex vertex buffer (`R4`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = flexPositionsPtr))]
    #[must_use]
    pub fn flex_positions_ptr(&self) -> usize {
        self.flex_positions_buf.as_ptr() as usize
    }

    /// Element count (`3 * n_nodes`) of the zero-copy flat flex vertex buffer (`R4`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = flexPositionsLen))]
    #[must_use]
    pub fn flex_positions_len(&self) -> usize {
        self.flex_positions_buf.len()
    }

    /// Cached world-frame poses of every articulated link packed as
    /// `[px, py, pz, qw, qx, qy, qz, ...]` (`7 * nlinks()`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = linkPosesFlat))]
    pub fn link_poses_flat(&self) -> Result<Vec<f64>, String> {
        Ok(self.link_poses_buf.clone())
    }

    /// Base segmentation `geom_id` offset assigned to `<flexcomp>` deformables in
    /// [`Self::render_camera_segmentation`] (`geom_id = offset + flex_idx`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = flexSegmentationIdOffset))]
    #[must_use]
    pub fn flex_segmentation_id_offset(&self) -> i32 {
        FLEX_SEGMENTATION_ID_OFFSET
    }

    /// Update the display RGBA color `[r, g, b, a]` of `flex_idx` for RGB camera rendering.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setFlexRgba))]
    pub fn set_flex_rgba(
        &mut self,
        flex_idx: usize,
        r: f64,
        g: f64,
        b: f64,
        a: f64,
    ) -> Result<(), String> {
        self.inner
            .set_flex_rgba(flex_idx, [r, g, b, a])
            .map_err(|e| flex_err("flex-rgba-failed", "appearance", e.to_string()))
    }

    /// Update the collision `(contype, conaffinity)` bitmasks of `flex_idx` at runtime.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setFlexContactMask))]
    pub fn set_flex_contact_mask(
        &mut self,
        flex_idx: usize,
        contype: u32,
        conaffinity: u32,
    ) -> Result<(), String> {
        self.inner
            .set_flex_contact_mask(flex_idx, contype, conaffinity)
            .map_err(|e| flex_err("flex-mask-failed", "contact", e.to_string()))
    }

    /// Render a deterministic row-major `width × height` optical-axis depth image `[m]`
    /// (`-1.0` on miss) compositing both rigid geoms and live `<flexcomp>` deformables.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = renderDepthCamera))]
    pub fn render_depth_camera(
        &mut self,
        camera_name: &str,
        width: u32,
        height: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
    ) -> Result<Vec<f64>, String> {
        self.inner
            .render_depth_camera(camera_name, width, height, cutoff_m, exclude_camera_body)
            .map_err(|e| flex_err("depth-camera-failed", "perception", e.to_string()))
    }

    /// Render a deterministic Lambertian-shaded row-major RGB image (`3 * width * height`
    /// `u8` bytes `[r, g, b, ...]`) compositing both rigid geoms and live `<flexcomp>` deformables.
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
            .inner
            .render_camera_channels(
                camera_name,
                width,
                height,
                cutoff_m,
                exclude_camera_body,
                CameraOutputMask::RGB,
            )
            .map_err(|e| flex_err("rgb-camera-failed", "perception", e.to_string()))?;
        Ok(frame.rgb_u8)
    }

    /// Render world outward unit surface normals (`3 * width * height` `f64` values
    /// `[nx, ny, nz, ...]`, `[0, 0, 0]` on miss) compositing both rigid geoms and deformables.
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
            .inner
            .render_camera_channels(
                camera_name,
                width,
                height,
                cutoff_m,
                exclude_camera_body,
                CameraOutputMask::NORMAL,
            )
            .map_err(|e| flex_err("normal-camera-failed", "perception", e.to_string()))?;
        Ok(frame.normals_flat)
    }

    /// Render per-pixel segmentation IDs interleaved as `[geom_id_0, body_id_0, ...]`
    /// (`2 * width * height` `i32` values; `-1` on miss, `geom_id >= flexSegmentationIdOffset()`
    /// identifies deformable `flex_idx = geom_id - flexSegmentationIdOffset()`).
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
            .inner
            .render_camera_channels(
                camera_name,
                width,
                height,
                cutoff_m,
                exclude_camera_body,
                CameraOutputMask::SEGMENTATION,
            )
            .map_err(|e| flex_err("seg-camera-failed", "perception", e.to_string()))?;
        let mut interleaved = Vec::with_capacity(frame.geom_ids.len() * 2);
        for (&gid, &bid) in frame.geom_ids.iter().zip(frame.body_ids.iter()) {
            interleaved.push(gid);
            interleaved.push(bid);
        }
        Ok(interleaved)
    }

    /// Render a rectified stereo depth pair (`±0.5 * ipd_m` along camera `+X`) packed as
    /// `[left_depth..., right_depth...]` (`2 * width * height` `f64` values `[m]`, `-1.0` on miss),
    /// compositing both rigid geoms and live `<flexcomp>` deformables.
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
            .inner
            .render_stereo_camera(
                camera_name,
                width,
                height,
                cutoff_m,
                exclude_camera_body,
                CameraOutputMask::DEPTH,
            )
            .map_err(|e| flex_err("stereo-camera-failed", "perception", e.to_string()))?;
        let mut out = Vec::with_capacity(pair.left.depth_m.len() + pair.right.depth_m.len());
        out.extend_from_slice(&pair.left.depth_m);
        out.extend_from_slice(&pair.right.depth_m);
        Ok(out)
    }

    /// Evaluate all declared MJCF sensors and return their packed scalar vector.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = evaluateSensors))]
    pub fn evaluate_sensors(&mut self) -> Result<Vec<f64>, String> {
        if self.sensor_buf.is_empty() {
            return Ok(Vec::new());
        }
        self.inner
            .evaluate_sensors(&mut self.sensor_buf)
            .map_err(|e| flex_err("sensor-eval-failed", "sensors", e.to_string()))?;
        Ok(self.sensor_buf.clone())
    }

    /// Update the live world pose of named `<body mocap="true">`.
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
        self.inner
            .scene
            .set_mocap_pose_flat_by_name(name, pose)
            .map_err(|e| flex_err("mocap-set-failed", "mocap", e.to_string()))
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
        self.inner
            .scene
            .reset_mocap_pose_flat_by_name(name, pose)
            .map_err(|e| flex_err("mocap-reset-failed", "mocap", e.to_string()))
    }

    /// Reset rigid bodies, actuators, mocap bodies, and all deformables to neutral rest state.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = resetToNeutral))]
    pub fn reset_to_neutral(&mut self) -> Result<(), String> {
        self.inner
            .reset_to_neutral()
            .map_err(|e| flex_err("reset-failed", "reset", e.to_string()))?;
        self.steps = 0;
        self.pacer.clear_divergence();
        self.clear_step_stats();
        self.refresh_link_poses_cache()?;
        self.reseed_delayed_sensors_if_active()?;
        self.reset_history_to_current();
        Ok(())
    }

    /// Reset rigid bodies, actuators, mocap bodies, and deformables to named `<keyframe>`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = resetToKeyframe))]
    pub fn reset_to_keyframe(&mut self, name: &str) -> Result<(), String> {
        self.inner
            .reset_to_keyframe(name)
            .map_err(|e| flex_err("keyframe-reset-failed", "reset", e.to_string()))?;
        self.steps = 0;
        self.pacer.clear_divergence();
        self.clear_step_stats();
        self.refresh_link_poses_cache()?;
        self.reseed_delayed_sensors_if_active()?;
        self.reset_history_to_current();
        Ok(())
    }

    /// Returns `true` when this deformable scene has an active delayed/multi-rate/noisy
    /// [`RoboticsSensorBank`] (auto-initialized from MJCF `<sensor>` attributes or via
    /// [`Self::configure_delayed_sensors`]).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = hasDelayedSensors))]
    #[must_use]
    pub fn has_delayed_sensors(&self) -> bool {
        self.delayed_sensors.is_some()
    }

    /// Enable or reconfigure the live deformable-aware delayed/multi-rate
    /// [`RoboticsSensorBank`] with default sampling `(capacity, delay_s, interval_s,
    /// phase_s, interp)` (`interp` in `"zoh" | "linear" | "cubic"`).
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
            .inner
            .build_delayed_sensor_bank(Some(sampling), "wasm-flex-robotics-mjcf")
            .map_err(|e| flex_err("sensor-bank-config-failed", "sensors", e.to_string()))?;
        self.delayed_default_sampling = Some(sampling);
        self.delayed_sensors = Some(bank);
        Ok(())
    }

    /// Read the noiseless delayed/multi-rate deformable+rigid sensor vector at the current
    /// simulation time from the live [`RoboticsSensorBank`].
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = delayedSensors))]
    pub fn delayed_sensors(&self) -> Result<Vec<f64>, String> {
        let Some(ref bank) = self.delayed_sensors else {
            return Err(flex_err(
                "delayed-sensors-disabled",
                "sensors",
                "no delayed sensor bank is active; declare MJCF delay/interval/noise or call configureDelayedSensors",
            ));
        };
        let mut out = vec![0.0_f64; bank.total_dim()];
        bank.read_delayed(self.inner.scene.world.time_s(), &mut out)
            .map_err(|e| flex_err("sensor-bank-read-failed", "sensors", e.to_string()))?;
        Ok(out)
    }

    /// Read the delayed/multi-rate deformable+rigid sensor vector with deterministic Philox
    /// Gaussian observation noise (honoring MJCF `<sensor noise="..."/>`) keyed by `(run_id, step)`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = delayedSensorsNoisy))]
    pub fn delayed_sensors_noisy(&self, run_id: u64, step: u64) -> Result<Vec<f64>, String> {
        let Some(ref bank) = self.delayed_sensors else {
            return Err(flex_err(
                "delayed-sensors-disabled",
                "sensors",
                "no delayed sensor bank is active; declare MJCF delay/interval/noise or call configureDelayedSensors",
            ));
        };
        let mut out = vec![0.0_f64; bank.total_dim()];
        bank.read_delayed_noisy(self.inner.scene.world.time_s(), run_id, step, &mut out)
            .map_err(|e| flex_err("sensor-bank-read-failed", "sensors", e.to_string()))?;
        Ok(out)
    }

    /// Return the live Coulomb contact friction coefficient `mu >= 0` of `<flexcomp>` `flex_idx`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = flexFriction))]
    pub fn flex_friction(&self, flex_idx: usize) -> Result<f64, String> {
        self.inner.flex_friction(flex_idx).ok_or_else(|| {
            flex_err(
                "invalid-flex-index",
                "query",
                format!("flex_idx {flex_idx} out of range (nflex={})", self.inner.flex_count()),
            )
        })
    }

    /// Update the live Coulomb contact friction coefficient `mu >= 0` of `<flexcomp>` `flex_idx`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setFlexFriction))]
    pub fn set_flex_friction(&mut self, flex_idx: usize, mu: f64) -> Result<(), String> {
        self.inner
            .set_flex_friction(flex_idx, mu)
            .map_err(|e| flex_err("set-flex-friction-failed", "control", e.to_string()))
    }

    /// Capture a complete deterministic checkpoint covering rigid + deformable + delayed sensor bank state.
    #[must_use]
    pub fn checkpoint(&self) -> WasmFlexRoboticsCheckpoint {
        WasmFlexRoboticsCheckpoint {
            instance_id: self.instance_id,
            inner: self.inner.checkpoint_full(),
            steps: self.steps,
            delayed_bank: self
                .delayed_sensors
                .as_ref()
                .map(|b| (self.delayed_default_sampling, b.checkpoint())),
        }
    }

    /// Update the live world gravity vector `[gx, gy, gz]` `[m/s^2]` across both rigid
    /// bodies and all compiled 2D/3D `<flexcomp>` deformables.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setGravity))]
    pub fn set_gravity(&mut self, gx: f64, gy: f64, gz: f64) -> Result<(), String> {
        self.inner
            .set_gravity([gx, gy, gz])
            .map_err(|e| flex_err("set-gravity-failed", "control", e.to_string()))
    }

    /// Return `[px, py, pz, qw, qx, qy, qz]` live world pose of named MJCF `<camera>`,
    /// honoring all 5 tracking modes and live mocap mounts for Three.js viewport sync.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = cameraPose))]
    pub fn camera_pose(&mut self, camera_name: &str) -> Result<Vec<f64>, String> {
        let p = self
            .inner
            .scene
            .camera_pose_flat_by_name(camera_name)
            .map_err(|e| flex_err("camera-pose-failed", "query", e.to_string()))?;
        Ok(p.to_vec())
    }

    /// Return canonical JSON metadata for named MJCF `<camera>`:
    /// `{"name":...,"mode":...,"target_body":...,"fovy_rad":...,"ipd_m":...,"orthographic":...,"resolution":...}`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = cameraInfoJson))]
    pub fn camera_info_json(&self, camera_name: &str) -> Result<String, String> {
        let info = self
            .inner
            .scene
            .camera_info_by_name(camera_name)
            .map_err(|e| flex_err("camera-info-failed", "query", e.to_string()))?;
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
        out.push_str(",\"fovy_rad\":");
        push_json_f64(&mut out, info.fovy_rad);
        out.push_str(",\"ipd_m\":");
        push_json_f64(&mut out, info.ipd_m);
        let _ = write!(out, ",\"orthographic\":{},\"resolution\":", info.orthographic);
        if let Some([w, h]) = info.resolution {
            let _ = write!(out, "[{w},{h}]");
        } else {
            out.push_str("null");
        }
        out.push('}');
        Ok(out)
    }

    /// Export the live coupled rigid + deformable scene (including live flex friction,
    /// RGBA, contact masks, gravity, geom friction, and actuator edits) to canonical MJCF XML.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = exportMjcf))]
    pub fn export_mjcf(&self, include_live_keyframe: bool) -> Result<String, String> {
        self.inner
            .export_mjcf_str(include_live_keyframe)
            .map_err(|e| flex_err("mjcf-export-failed", "export", e.to_string()))
    }

    /// Export the live coupled rigid + deformable scene and any retained binary mesh assets
    /// to a deterministic `STORED` `.mjz` archive (`model.xml` + `assets/*`) reloadable via
    /// [`Self::from_mjz`].
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = exportMjz))]
    pub fn export_mjz(&self, include_live_keyframe: bool) -> Result<Vec<u8>, String> {
        let (bytes, _receipt) = self
            .inner
            .export_mjz_bytes("model.xml", include_live_keyframe, ZipReadLimits::default())
            .map_err(|e| flex_err("mjz-export-failed", "export", e.to_string()))?;
        Ok(bytes)
    }

    /// Populate and export a canonical JSON array of [`DebugPrimitive`] overlays including
    /// rigid contacts/inertia/tendons/cameras PLUS live deformable viridis `StressTriangle`
    /// strain heatmaps, flex contact discs/friction cones, pin markers, and spring-drag arrows.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = debugSceneJson))]
    pub fn debug_scene_json(
        &mut self,
        show_contacts: bool,
        show_inertia_boxes: bool,
        show_tendons: bool,
        show_cameras: bool,
        show_flex_stress: bool,
        flex_strain_scale: f64,
        show_flex_contacts: bool,
        show_flex_pins: bool,
        show_flex_drag: bool,
    ) -> Result<String, String> {
        let opts = FlexDebugOverlayOptions {
            rigid: DebugOverlayOptions {
                show_contacts,
                show_inertia_boxes,
                show_tendons,
                show_cameras,
                ..DebugOverlayOptions::default()
            },
            show_flex_stress,
            flex_strain_scale,
            flex_stress_alpha: 0.90,
            show_flex_contacts,
            show_flex_pins,
            show_flex_drag,
            show_plastic_yield: false,
        };
        self.inner
            .populate_debug_scene(&mut self.debug_scene, &opts)
            .map_err(|e| flex_err("debug-scene-failed", "viz", e.to_string()))?;
        Ok(serialize_debug_scene_json(&self.debug_scene))
    }

    /// Variant of [`Self::debug_scene_json`] also enabling the K2/K4 `DebugCategory::PlasticYield`
    /// permanent-yield triangle heatmap (`R5`).
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = debugSceneJsonWithPlastic))]
    pub fn debug_scene_json_with_plastic(
        &mut self,
        show_contacts: bool,
        show_inertia_boxes: bool,
        show_tendons: bool,
        show_cameras: bool,
        show_flex_stress: bool,
        flex_strain_scale: f64,
        show_flex_contacts: bool,
        show_flex_pins: bool,
        show_flex_drag: bool,
        show_plastic_yield: bool,
    ) -> Result<String, String> {
        let opts = FlexDebugOverlayOptions {
            rigid: DebugOverlayOptions {
                show_contacts,
                show_inertia_boxes,
                show_tendons,
                show_cameras,
                ..DebugOverlayOptions::default()
            },
            show_flex_stress,
            flex_strain_scale,
            flex_stress_alpha: 0.90,
            show_flex_contacts,
            show_flex_pins,
            show_flex_drag,
            show_plastic_yield,
        };
        self.inner
            .populate_debug_scene(&mut self.debug_scene, &opts)
            .map_err(|e| flex_err("debug-scene-failed", "viz", e.to_string()))?;
        Ok(serialize_debug_scene_json(&self.debug_scene))
    }

    /// Number of active rigid-body contacts resolved during the most recent step.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = lastContactCount))]
    #[must_use]
    pub fn last_contact_count(&self) -> usize {
        self.inner.scene.world.last_contacts().len()
    }

    /// Flat rigid-body contact telemetry from the most recent step:
    /// 13 `f64`s per contact `[geom_a, geom_b, px, py, pz, nx, ny, nz, normal_force_n,
    /// f_t1, f_t2, slip_speed_m_s, distance_m]` (`-1.0` marks an unindexed geom).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = lastContactsFlat))]
    #[must_use]
    pub fn last_contacts_flat(&self) -> Vec<f64> {
        let contacts = self.inner.scene.world.last_contacts();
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

    /// Number of realized deformable-node vs rigid-geom contacts from the most recent step.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = lastFlexContactCount))]
    #[must_use]
    pub fn last_flex_contact_count(&self) -> usize {
        self.inner.last_flex_contacts().len()
    }

    /// Flat deformable-vs-rigid contact telemetry from the most recent step:
    /// 14 `f64`s per contact `[flex_idx, node_idx, geom_id, px, py, pz, nx, ny, nz,
    /// normal_force_n, tx, ty, tz, friction_mu]`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = lastFlexContactsFlat))]
    #[must_use]
    pub fn last_flex_contacts_flat(&self) -> Vec<f64> {
        let contacts = self.inner.last_flex_contacts();
        let mut out = Vec::with_capacity(contacts.len() * 14);
        for c in contacts {
            out.push(c.flex_idx as f64);
            out.push(c.node_idx as f64);
            out.push(c.geom_id as f64);
            out.push(c.position[0]);
            out.push(c.position[1]);
            out.push(c.position[2]);
            out.push(c.normal[0]);
            out.push(c.normal[1]);
            out.push(c.normal[2]);
            out.push(c.normal_force_n);
            out.push(c.tangent_force_world[0]);
            out.push(c.tangent_force_world[1]);
            out.push(c.tangent_force_world[2]);
            out.push(c.friction_mu);
        }
        out
    }

    /// Evaluate a spherical foveal tactile `TouchGridSensor` anchored at named
    /// MJCF/URDF `site_name`, combining BOTH rigid-body contacts and realized
    /// deformable-vs-rigid contacts on the site's owning body (returns flat
    /// `[channels * n_el * n_az]` array).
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
        let &site_idx = self
            .inner
            .scene
            .site_index_by_name
            .get(site_name)
            .ok_or_else(|| {
                flex_err("unknown-site", "tactile", format!("unknown site {site_name:?}"))
            })?;
        let owner_body = self.inner.scene.sensor_bank.scene.sites[site_idx].body;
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
            .map_err(|e| flex_err("touch-grid-invalid", "tactile", e.to_string()))?;
        let mut out = vec![0.0_f64; sensor.output_len()];
        let _receipt = self
            .inner
            .evaluate_touch_grid_at_site(site_name, &sensor, &mut out)
            .map_err(|e| flex_err("touch-grid-failed", "tactile", e.to_string()))?;
        Ok(out)
    }

    /// Evaluate a flat rectangular vertex-based tactile taxel grid (`nx × ny` taxels on
    /// local `z = plane_z` over `[-half_x, +half_x] × [-half_y, +half_y]`) anchored at
    /// named MJCF/URDF `<site name="site_name"/>` against BOTH colliding rigid geoms
    /// (primitives, `ConvexHull`, `HeightField`, `ParametricSdf`, `OctreeSdf`) AND all
    /// live 1D/2D/3D `<flexcomp>` deformables.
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
        self.inner
            .evaluate_flat_tactile_patch_at_site(
                site_name, nx, ny, half_x, half_y, plane_z, with_slip,
            )
            .map_err(|e| flex_err("tactile-taxels-failed", "tactile", e.to_string()))
    }

    /// Read effective 5-tuple friction `[slide1, slide2, spin, roll1, roll2]` of named colliding geom.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = geomFriction))]
    pub fn geom_friction(&self, geom_name: &str) -> Result<Vec<f64>, String> {
        let &gid = self
            .inner
            .scene
            .geom_id_by_name
            .get(geom_name)
            .ok_or_else(|| {
                flex_err(
                    "unknown-geom",
                    "query",
                    format!("unknown colliding geom {geom_name:?}"),
                )
            })?;
        let fric = self
            .inner
            .scene
            .world
            .geom_friction(gid)
            .ok_or_else(|| flex_err("unknown-geom", "query", "geom_id out of range"))?;
        Ok(fric.to_vec())
    }

    /// Update isotropic Coulomb sliding friction `mu >= 0` on named colliding geom at runtime.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setGeomSlidingFriction))]
    pub fn set_geom_sliding_friction(&mut self, geom_name: &str, mu: f64) -> Result<(), String> {
        let &gid = self
            .inner
            .scene
            .geom_id_by_name
            .get(geom_name)
            .ok_or_else(|| {
                flex_err(
                    "unknown-geom",
                    "config",
                    format!("unknown colliding geom {geom_name:?}"),
                )
            })?;
        self.inner
            .scene
            .world
            .set_geom_sliding_friction(gid, mu)
            .map_err(|e| flex_err("set-friction-failed", "config", e.to_string()))
    }

    /// Read effective primary scalar gain (`kp` / motor gain / `kv`) of named MJCF actuator.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = actuatorGain))]
    pub fn actuator_gain(&self, actuator_name: &str) -> Result<f64, String> {
        let idx = self
            .inner
            .scene
            .actuator_index_by_name(actuator_name)
            .ok_or_else(|| {
                flex_err(
                    "unknown-actuator",
                    "query",
                    format!("unknown actuator {actuator_name:?}"),
                )
            })?;
        self.inner.scene.actuator_gain(idx).ok_or_else(|| {
            flex_err(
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
            .inner
            .scene
            .actuator_index_by_name(actuator_name)
            .ok_or_else(|| {
                flex_err(
                    "unknown-actuator",
                    "query",
                    format!("unknown actuator {actuator_name:?}"),
                )
            })?;
        self.inner.scene.actuator_kv(idx).ok_or_else(|| {
            flex_err(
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
            .inner
            .scene
            .actuator_index_by_name(actuator_name)
            .ok_or_else(|| {
                flex_err(
                    "unknown-actuator",
                    "config",
                    format!("unknown actuator {actuator_name:?}"),
                )
            })?;
        self.inner
            .scene
            .set_actuator_gain(idx, gain)
            .map_err(|e| flex_err("set-actuator-gain-failed", "config", e.to_string()))
    }

    /// Update velocity damping gain `kv >= 0` of named MJCF actuator at runtime.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setActuatorKv))]
    pub fn set_actuator_kv(&mut self, actuator_name: &str, kv: f64) -> Result<(), String> {
        let idx = self
            .inner
            .scene
            .actuator_index_by_name(actuator_name)
            .ok_or_else(|| {
                flex_err(
                    "unknown-actuator",
                    "config",
                    format!("unknown actuator {actuator_name:?}"),
                )
            })?;
        self.inner
            .scene
            .set_actuator_kv(idx, kv)
            .map_err(|e| flex_err("set-actuator-kv-failed", "config", e.to_string()))
    }

    /// Update the live translated-cone normal adhesion pull `[N]` on named colliding geom.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setGeomAdhesion))]
    pub fn set_geom_adhesion(&mut self, geom_name: &str, adhesion_n: f64) -> Result<(), String> {
        let &gid = self
            .inner
            .scene
            .geom_id_by_name
            .get(geom_name)
            .ok_or_else(|| {
                flex_err(
                    "unknown-geom",
                    "control",
                    format!("unknown colliding geom {geom_name:?}"),
                )
            })?;
        self.inner
            .scene
            .world
            .set_geom_adhesion(gid, adhesion_n)
            .map_err(|e| flex_err("adhesion-failed", "control", e.to_string()))
    }

    /// Update the live 6D local surface velocity (`[vx, vy, vz, wx, wy, wz]`) on named
    /// conveyor/turntable colliding geom (couples directly into both rigid and deformable
    /// K6 contact friction!).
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
        let &gid = self
            .inner
            .scene
            .geom_id_by_name
            .get(geom_name)
            .ok_or_else(|| {
                flex_err(
                    "unknown-geom",
                    "control",
                    format!("unknown colliding geom {geom_name:?}"),
                )
            })?;
        let svel = GeomSurfaceVelocity {
            linear_local: [vx, vy, vz],
            angular_local: [wx, wy, wz],
        };
        self.inner
            .scene
            .world
            .set_geom_surface_velocity(gid, svel)
            .map_err(|e| flex_err("surfacevel-failed", "control", e.to_string()))
    }

    /// Toggle a bilateral equality constraint active or inactive at runtime.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setEqualityActive))]
    pub fn set_equality_active(&mut self, eq_index: usize, active: bool) -> Result<(), String> {
        self.inner
            .scene
            .world
            .set_equality_active(eq_index, active)
            .map_err(|e| flex_err("equality-toggle-failed", "control", e.to_string()))
    }

    /// Update the ambient uniform aerodynamic/hydrodynamic fluid medium
    /// (`density_kg_m3`, `viscosity_pa_s`, `wind_world_m_s = [wx, wy, wz]`) at runtime.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setFluidMedium))]
    pub fn set_fluid_medium(
        &mut self,
        density_kg_m3: f64,
        viscosity_pa_s: f64,
        wx: f64,
        wy: f64,
        wz: f64,
    ) -> Result<(), String> {
        self.inner
            .scene
            .set_fluid_medium_params(density_kg_m3, viscosity_pa_s, [wx, wy, wz])
            .map_err(|e| flex_err("set-fluid-medium-failed", "config", e.to_string()))
    }

    /// Return the active ambient fluid medium as canonical JSON:
    /// `{"density_kg_m3":..,"viscosity_pa_s":..,"wind_m_s":[wx,wy,wz]}`.
    #[must_use]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = fluidMediumJson))]
    pub fn fluid_medium_json(&self) -> String {
        let (density, viscosity, wind) = self.inner.scene.fluid_medium_params();
        let mut out = String::with_capacity(96);
        let _ = write!(
            out,
            "{{\"density_kg_m3\":{},\"viscosity_pa_s\":{},\"wind_m_s\":[{},{},{}]}}",
            density, viscosity, wind[0], wind[1], wind[2],
        );
        out
    }

    /// Return `[px, py, pz, qw, qx, qy, qz]` world pose of a named body (`"world"`,
    /// articulated link, `fusestatic`-welded child, or kinematic mocap body).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = bodyPose))]
    pub fn body_pose(&mut self, name: &str) -> Result<Vec<f64>, String> {
        let p = self
            .inner
            .scene
            .body_pose_flat_by_name(name)
            .map_err(|e| flex_err("body-pose-failed", "query", e.to_string()))?;
        Ok(p.to_vec())
    }

    /// Return `[px, py, pz, qw, qx, qy, qz]` world pose of a named colliding geom.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = geomPose))]
    pub fn geom_pose(&mut self, name: &str) -> Result<Vec<f64>, String> {
        let p = self
            .inner
            .scene
            .geom_pose_flat_by_name(name)
            .map_err(|e| flex_err("geom-pose-failed", "query", e.to_string()))?;
        Ok(p.to_vec())
    }

    /// Return `[px, py, pz, qw, qx, qy, qz]` world pose of a named `<site>`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = sitePose))]
    pub fn site_pose(&mut self, name: &str) -> Result<Vec<f64>, String> {
        let p = self
            .inner
            .scene
            .site_pose_flat_by_name(name)
            .map_err(|e| flex_err("site-pose-failed", "query", e.to_string()))?;
        Ok(p.to_vec())
    }

    /// Return canonical JSON encoding all parsed MJCF `<custom>` metadata:
    /// `{"numeric":{...},"text":{...},"tuple":{...}}`.
    #[must_use]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = customDataJson))]
    pub fn custom_data_json(&self) -> String {
        serialize_custom_data_json(&self.inner.scene)
    }

    /// Return the row-major `6 × nv` world-frame spatial Jacobian `[J_lin (3×nv); J_ang (3×nv)]`
    /// at named articulated body `name` (MuJoCo `mj_jacBody`, exact for welded children).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = bodyJacobianFlat))]
    pub fn body_jacobian_flat(&mut self, name: &str) -> Result<Vec<f64>, String> {
        let jac = self
            .inner
            .scene
            .body_jacobian_by_name(name)
            .map_err(|e| flex_err("body-jacobian-failed", "query", e.to_string()))?;
        Ok(spatial_jacobian_to_row_major(&jac))
    }

    /// Return the row-major `6 × nv` world-frame spatial Jacobian `[J_lin (3×nv); J_ang (3×nv)]`
    /// at named `<site>` (MuJoCo `mj_jacSite`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = siteJacobianFlat))]
    pub fn site_jacobian_flat(&mut self, name: &str) -> Result<Vec<f64>, String> {
        let jac = self
            .inner
            .scene
            .site_jacobian_by_name(name)
            .map_err(|e| flex_err("site-jacobian-failed", "query", e.to_string()))?;
        Ok(spatial_jacobian_to_row_major(&jac))
    }

    /// Return the row-major `6 × nv` Jacobian time derivative `dJ/dt` at named `<site>`
    /// (MuJoCo `mj_jacDot`, for OSC/WBC `x_ddot = J * qacc + J_dot * qvel`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = siteJacobianDotFlat))]
    pub fn site_jacobian_dot_flat(&mut self, name: &str) -> Result<Vec<f64>, String> {
        let jdot = self
            .inner
            .scene
            .site_jacobian_dot_by_name(name)
            .map_err(|e| flex_err("site-jacobian-dot-failed", "query", e.to_string()))?;
        Ok(spatial_jacobian_to_row_major(&jdot))
    }

    /// Return the row-major `6 × nv` world-frame spatial Jacobian at named colliding `<geom>`
    /// (MuJoCo `mj_jacGeom`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = geomJacobianFlat))]
    pub fn geom_jacobian_flat(&mut self, name: &str) -> Result<Vec<f64>, String> {
        let jac = self
            .inner
            .scene
            .geom_jacobian_by_name(name)
            .map_err(|e| flex_err("geom-jacobian-failed", "query", e.to_string()))?;
        Ok(spatial_jacobian_to_row_major(&jac))
    }

    /// Return the row-major `3 × nv` world-frame subtree center-of-mass Jacobian `J_com`
    /// for named articulated body (MuJoCo `mj_jacSubtreeCom`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = subtreeComJacobianFlat))]
    pub fn subtree_com_jacobian_flat(&mut self, body_name: &str) -> Result<Vec<f64>, String> {
        let cols = self
            .inner
            .scene
            .subtree_com_jacobian_by_name(body_name)
            .map_err(|e| flex_err("subtree-com-jac-failed", "query", e.to_string()))?;
        Ok(cols_3xnv_to_row_major(&cols))
    }

    /// Return the row-major `3 × nv` centroidal angular momentum matrix `H_G` about
    /// `subtree_com[body_name]` (MuJoCo `mj_angmomMat`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = subtreeAngmomMatrixFlat))]
    pub fn subtree_angmom_matrix_flat(&mut self, body_name: &str) -> Result<Vec<f64>, String> {
        let cols = self
            .inner
            .scene
            .subtree_angmom_matrix_by_name(body_name)
            .map_err(|e| flex_err("subtree-angmom-failed", "query", e.to_string()))?;
        Ok(cols_3xnv_to_row_major(&cols))
    }

    /// Return the row-major `nv × nv` symmetric positive-definite mass matrix `M(q)`
    /// including link inertias, joint armature, and reflected tendon armature (MuJoCo `mj_fullM`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = fullMassMatrix))]
    pub fn full_mass_matrix(&mut self) -> Result<Vec<f64>, String> {
        self.inner
            .scene
            .full_mass_matrix()
            .map_err(|e| flex_err("full-mass-failed", "query", e.to_string()))
    }

    /// Solve `M(q) x = rhs` for `x = M(q)⁻¹ rhs` (MuJoCo `mj_solveM`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = solveMassMatrix))]
    pub fn solve_mass_matrix(&mut self, rhs: &[f64]) -> Result<Vec<f64>, String> {
        self.inner
            .scene
            .solve_mass_matrix(rhs)
            .map_err(|e| flex_err("solve-mass-failed", "query", e.to_string()))
    }

    /// Return generalized bias forces `qfrc_bias = C(q, v) v + g(q)` (MuJoCo `qfrc_bias`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = biasForces))]
    pub fn bias_forces(&mut self) -> Result<Vec<f64>, String> {
        self.inner
            .scene
            .bias_forces()
            .map_err(|e| flex_err("bias-forces-failed", "query", e.to_string()))
    }

    /// Evaluate smooth inverse dynamics `τ = M(q) qacc + C(q, v) v + g(q)` (MuJoCo `mj_rne`).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = inverseDynamicsRne))]
    pub fn inverse_dynamics_rne(&mut self, qacc: &[f64]) -> Result<Vec<f64>, String> {
        self.inner
            .scene
            .inverse_dynamics_rne(qacc)
            .map_err(|e| flex_err("rne-failed", "query", e.to_string()))
    }

    /// Attach a canonical electromechanical actuator preset (`DrivetrainSpec::from_preset_name`)
    /// onto a named joint or surviving link body and reset the bounded timeline history ring
    /// so subsequent 0-ULP timeline scrubs include the new drivetrain state.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = attachDrivetrainPreset))]
    pub fn attach_drivetrain_preset(
        &mut self,
        joint_or_body_name: &str,
        preset_name: &str,
    ) -> Result<usize, String> {
        let id = self
            .inner
            .add_joint_drivetrain_preset_by_name(joint_or_body_name, preset_name)
            .map_err(|e| flex_err("drivetrain-attach-failed", "drivetrain", e.to_string()))?;
        self.reset_history_to_current();
        Ok(id)
    }

    /// Number of electromechanical joint drivetrains attached to this deformable scene.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = drivetrainCount))]
    #[must_use]
    pub fn drivetrain_count(&self) -> usize {
        self.inner.drivetrain_count()
    }

    /// Command desired output joint torque/force `[N·m]` (or `[N]`) for drivetrain `idx`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setDrivetrainTorqueCommand))]
    pub fn set_drivetrain_torque_command(
        &mut self,
        idx: usize,
        joint_torque_nm: f64,
    ) -> Result<(), String> {
        if !joint_torque_nm.is_finite() {
            return Err(flex_err(
                "invalid-drivetrain-command",
                "drivetrain",
                "joint_torque_nm must be finite",
            ));
        }
        self.inner
            .set_drivetrain_command(idx, DrivetrainCommand::JointTorque(joint_torque_nm))
            .map_err(|e| flex_err("drivetrain-command-failed", "drivetrain", e.to_string()))
    }

    /// Command direct motor q-axis current `[A]` for drivetrain `idx`.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setDrivetrainCurrentCommand))]
    pub fn set_drivetrain_current_command(
        &mut self,
        idx: usize,
        motor_current_a: f64,
    ) -> Result<(), String> {
        if !motor_current_a.is_finite() {
            return Err(flex_err(
                "invalid-drivetrain-command",
                "drivetrain",
                "motor_current_a must be finite",
            ));
        }
        self.inner
            .set_drivetrain_command(idx, DrivetrainCommand::MotorCurrentA(motor_current_a))
            .map_err(|e| flex_err("drivetrain-command-failed", "drivetrain", e.to_string()))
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
        use_motor_encoder: bool,
    ) -> Result<(), String> {
        if !(target_q.is_finite()
            && target_qd.is_finite()
            && kp.is_finite()
            && kp >= 0.0
            && kd.is_finite()
            && kd >= 0.0
            && ff_torque.is_finite())
        {
            return Err(flex_err(
                "invalid-drivetrain-command",
                "drivetrain",
                "PD command requires finite values and nonnegative kp/kd",
            ));
        }
        let cmd = if use_motor_encoder {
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
        self.inner
            .set_drivetrain_command(idx, cmd)
            .map_err(|e| flex_err("drivetrain-command-failed", "drivetrain", e.to_string()))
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
            .map_err(|e| flex_err("invalid-drivetrain-command", "drivetrain", e.to_string()))?;
        self.inner
            .set_drivetrain_command(idx, cmd)
            .map_err(|e| flex_err("drivetrain-command-failed", "drivetrain", e.to_string()))
    }

    /// Engage the actuator's power-off spring-applied electromagnetic mechanical holding
    /// brake on drivetrain `idx` (`0 W` electrical draw).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = setDrivetrainBrakeHold))]
    pub fn set_drivetrain_brake_hold(&mut self, idx: usize) -> Result<(), String> {
        self.inner
            .set_drivetrain_command(idx, DrivetrainCommand::BrakeHold)
            .map_err(|e| flex_err("drivetrain-command-failed", "drivetrain", e.to_string()))
    }

    /// Export live electromechanical state & last-step telemetry for drivetrain `idx` as canonical JSON.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = drivetrainTelemetryJson))]
    pub fn drivetrain_telemetry_json(&self, idx: usize) -> Result<String, String> {
        let st = self.inner.drivetrain_state(idx).ok_or_else(|| {
            flex_err(
                "drivetrain-index-out-of-range",
                "drivetrain",
                format!("drivetrain index {idx} out of range"),
            )
        })?;
        Ok(serialize_drivetrain_telemetry_json(
            idx,
            st,
            self.inner.last_drivetrain_receipt(idx),
        ))
    }

    /// Attach a canonical humanoid battery pack / regenerative DC bus preset
    /// (`"optimus_52v_pack"`, `"unitree_g1_48v_pack"`) at `initial_soc_fraction` in `[0, 1]`
    /// and reset the timeline history ring for 0-ULP scrubbing.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = attachSharedDcBusPreset))]
    pub fn attach_shared_dc_bus_preset(
        &mut self,
        preset_name: &str,
        initial_soc_fraction: f64,
    ) -> Result<(), String> {
        if !(initial_soc_fraction.is_finite() && (0.0..=1.0).contains(&initial_soc_fraction)) {
            return Err(flex_err(
                "invalid-shared-dc-bus-soc",
                "drivetrain",
                "initial_soc_fraction must be finite and lie in [0, 1]",
            ));
        }
        self.inner
            .set_shared_dc_bus_preset(preset_name, initial_soc_fraction)
            .map_err(|e| flex_err("shared-dc-bus-attach-failed", "drivetrain", e.to_string()))?;
        self.reset_history_to_current();
        Ok(())
    }

    /// Export live shared DC battery bus state & last-step energy telemetry as canonical JSON.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = sharedDcBusTelemetryJson))]
    pub fn shared_dc_bus_telemetry_json(&self) -> Result<String, String> {
        Ok(serialize_shared_dc_bus_telemetry_json(
            self.inner.shared_dc_bus_state(),
            self.inner.last_shared_dc_bus_receipt(),
        ))
    }

    /// Restore a checkpoint captured by [`Self::checkpoint`] atomically with 0-ULP replay parity.
    pub fn restore(&mut self, cp: &WasmFlexRoboticsCheckpoint) -> Result<(), String> {
        if cp.instance_id != self.instance_id {
            return Err(flex_err(
                "checkpoint-restore-refused",
                "restore",
                format!(
                    "checkpoint belongs to flex scene instance {} rather than {}",
                    cp.instance_id, self.instance_id
                ),
            ));
        }
        let prev_inner_cp = self.inner.checkpoint_full();
        self.inner
            .restore_full(&cp.inner)
            .map_err(|e| flex_err("restore-failed", "restore", e.to_string()))?;
        let bank_res: Result<(), String> = match &cp.delayed_bank {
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
                        flex_err("sensor-bank-restore-failed", "restore", e.to_string())
                    })
                } else {
                    let mut bank = self
                        .inner
                        .build_delayed_sensor_bank(*sampling, "wasm-flex-robotics-mjcf")
                        .map_err(|e| {
                            flex_err("sensor-bank-restore-failed", "restore", e.to_string())
                        })?;
                    bank.restore(bank_cp).map_err(|e| {
                        flex_err("sensor-bank-restore-failed", "restore", e.to_string())
                    })?;
                    self.delayed_sensors = Some(bank);
                    self.delayed_default_sampling = *sampling;
                    Ok(())
                }
            }
        };
        if let Err(err) = bank_res {
            let _ = self.inner.restore_full(&prev_inner_cp);
            return Err(err);
        }
        self.steps = cp.steps;
        self.pacer.clear_divergence();
        self.clear_step_stats();
        self.refresh_link_poses_cache()?;
        self.reset_history_to_current();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_flex_scene_two_way_sponge_cloth_buffers_and_checkpoint_parity() {
        let xml = r#"
<mujoco model="wasm_flex_demo">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" friction="0.8 0.005 0.0001"/>
    <body name="scale_tray" pos="0 0 0.18" gravcomp="1.0">
      <joint name="j_scale" type="slide" axis="0 0 1" stiffness="400.0" damping="50.0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="tray_box" type="box" size="0.25 0.25 0.02" friction="0.9 0.005 0.0001"/>
    </body>
    <body name="bar" mocap="true" pos="0 1.0 0.50">
      <flexcomp name="curtain" type="grid" dim="2" count="3 3 1"
                spacing="0.06 0.06 0.01" pos="0 0 -0.06" euler="0 90 0"
                mass="0.3" radius="0.003" dof="full">
        <elasticity young="50000" poisson="0.25" damping="0.03" elastic2d="both" thickness="0.004"/>
        <contact friction="0.5" passive="true" selfcollide="auto"/>
        <pin id="0 1 2"/>
      </flexcomp>
    </body>
    <flexcomp name="sponge" type="grid" dim="3" count="3 3 3" cellcount="1 1 1"
              spacing="0.05 0.05 0.05" pos="0 0 0.260" mass="1.6" radius="0.004"
              dof="trilinear">
      <elasticity young="250000" poisson="0.30" damping="0.04"/>
      <contact friction="0.8" passive="true"/>
    </flexcomp>
  </worldbody>
</mujoco>"#;

        let mut scene = WasmFlexRoboticsScene::from_mjcf(xml).expect("load wasm flex scene");
        assert_eq!(scene.nflex(), 2);
        assert_eq!(scene.nq(), 1);
        assert_eq!(scene.nv(), 1);
        assert_eq!(scene.nu(), 0);
        assert_eq!(scene.nmocap(), 1);
        assert!(scene.two_way_rigid_coupling());
        assert!(scene.enable_self_collision());
        assert!(scene.enable_flex_to_flex_contact());

        let sponge_idx = scene.flex_index("sponge").expect("sponge index");
        let curtain_idx = scene.flex_index("curtain").expect("curtain index");
        assert!(!scene.flex_is_shell(sponge_idx).unwrap());
        assert!(scene.flex_is_shell(curtain_idx).unwrap());

        let summary = scene.flex_summary_json();
        assert!(summary.contains("\"name\":\"sponge\""));
        assert!(summary.contains("\"name\":\"curtain\""));

        // Flat WebGL vertex & index buffers have exact expected sizes!
        let n_sponge = scene.flex_node_count(sponge_idx).unwrap();
        assert_eq!(scene.flex_positions_flat(sponge_idx).unwrap().len(), 3 * n_sponge);
        assert_eq!(scene.flex_velocities_flat(sponge_idx).unwrap().len(), 3 * n_sponge);
        // 2x2x2 cube tet mesh has 12 exterior boundary triangles -> 36 u32 indices.
        assert_eq!(scene.flex_surface_triangles_flat(sponge_idx).unwrap().len(), 36);
        // Embedded fine surface over the trilinear 3x3x3 sponge cage has paired fine buffers (27 verts -> 81 f64s, 48 tris -> 144 u32s).
        let emb_verts = scene.flex_embedded_positions_flat(sponge_idx).unwrap();
        let emb_tris = scene.flex_embedded_triangles_flat(sponge_idx).unwrap();
        assert_eq!(emb_verts.len(), 81);
        assert_eq!(emb_tris.len(), 144);
        assert!(emb_tris.iter().all(|&i| (i as usize) < emb_verts.len() / 3));
        assert!(scene.flex_embedded_positions_flat(curtain_idx).unwrap().is_empty());
        assert!(scene.flex_embedded_triangles_flat(curtain_idx).unwrap().is_empty());
        assert_eq!(scene.flex_surface_triangles_flat(curtain_idx).unwrap().len(), 24);
        assert_eq!(scene.link_poses_flat().unwrap().len(), 7 * scene.nlinks());

        // Out-of-range and invalid pose refusals return JSON RuntimeRefusal strings without mutation.
        assert!(scene.flex_positions_flat(99).unwrap_err().contains("flex-out-of-range"));
        assert!(
            scene
                .set_mocap_pose("bar", f64::NAN, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
                .unwrap_err()
                .contains("invalid-pose")
        );

        let mut cp_mid = None;
        for step_i in 1..=160 {
            if step_i == 80 {
                cp_mid = Some(scene.checkpoint());
            }
            let t = (step_i as f64) * scene.default_dt_s();
            scene
                .set_mocap_pose("bar", 0.3 * t, 1.0, 0.50, 1.0, 0.0, 0.0, 0.0)
                .expect("move mocap bar");
            scene.step_ctrl_default(&[]).expect("step wasm flex");
        }
        assert_eq!(scene.steps(), 160);
        assert!(scene.last_step_summary_json().contains("\"steps\":160"));
        // Dynamic scale_tray deflected downward under sponge weight!
        assert!(scene.qpos()[0] < -0.015, "expected tray deflection, got {}", scene.qpos()[0]);
        assert!(scene.last_flex_reaction_qfrc().len() == 1);
        // Sponge stays on top of tray (no pass-through).
        assert!(scene.flex_center_of_mass(sponge_idx).unwrap()[2] > 0.20);
        // Curtain carried forward by mocap bar.
        assert!(scene.flex_center_of_mass(curtain_idx).unwrap()[0] > 0.02);

        // 0-ULP checkpoint/restore replay parity!
        let cp = cp_mid.unwrap();
        assert_eq!(cp.steps(), 79);
        let q_final = scene.qpos();
        let sponge_final = scene.flex_positions_flat(sponge_idx).unwrap();
        let curtain_final = scene.flex_positions_flat(curtain_idx).unwrap();

        scene.restore(&cp).expect("restore checkpoint");
        assert_eq!(scene.steps(), 79);
        for step_i in 80..=160 {
            let t = (step_i as f64) * scene.default_dt_s();
            scene
                .set_mocap_pose("bar", 0.3 * t, 1.0, 0.50, 1.0, 0.0, 0.0, 0.0)
                .expect("replay move mocap bar");
            scene.step_ctrl_default(&[]).expect("replay step");
        }
        assert_eq!(
            scene.qpos().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            q_final.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            scene
                .flex_positions_flat(sponge_idx)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            sponge_final.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            scene
                .flex_positions_flat(curtain_idx)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            curtain_final.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // Clean neutral reset!
        scene.reset_to_neutral().expect("reset neutral");
        assert_eq!(scene.steps(), 0);
        assert_eq!(scene.qpos()[0].to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn wasm_flex_scene_pneumatic_cavity_gas_inflates_and_lifts_platform() {
        let xml = r#"
<mujoco model="wasm_pneumatic_lifter">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" friction="0.8 0.005 0.0001"/>
    <body name="lift_plate" pos="0 0 0.099">
      <joint name="j_lift" type="slide" axis="0 0 1" stiffness="25.0" damping="18.0"/>
      <inertial pos="0 0 0" mass="0.4" diaginertia="0.01 0.01 0.01"/>
      <geom name="plate_box" type="box" size="0.14 0.14 0.015" friction="0.8 0.005 0.0001"/>
    </body>
    <flexcomp name="bladder" type="direct" dim="2" pos="0 0 0" mass="0.25" radius="0.004" dof="full"
              point="-0.08 -0.08 0.00  0.08 -0.08 0.00  0.08 0.08 0.00 -0.08 0.08 0.00
                     -0.08 -0.08 0.08  0.08 -0.08 0.08  0.08 0.08 0.08 -0.08 0.08 0.08"
              element="0 3 2  0 2 1
                       4 5 6  4 6 7
                       0 1 5  0 5 4
                       2 3 7  2 7 6
                       1 2 6  1 6 5
                       3 0 4  3 4 7">
      <elasticity young="120000" poisson="0.30" damping="0.04" elastic2d="both" thickness="0.004"/>
      <contact friction="0.7" passive="true"/>
      <pin id="0 1 2 3"/>
    </flexcomp>
  </worldbody>
</mujoco>"#;

        let mut scene = WasmFlexRoboticsScene::from_mjcf(xml).expect("load wasm pneumatic scene");
        assert_eq!(scene.flex_cavity_gas_state_json(0).unwrap(), "null");
        let init_json = scene
            .attach_flex_cavity_gas_at_current_volume(0, 101_325.0, 101_325.0, 1.4)
            .expect("attach gas cavity");
        assert!(init_json.contains("\"volume_m3\":0.002048"));

        for _ in 0..80 {
            scene.step_ctrl_default(&[]).expect("settle");
        }
        let z_loaded = scene.qpos()[0];
        let v0 = 0.16 * 0.16 * 0.08;
        let infl_json = scene
            .set_flex_cavity_gas_card(0, 121_325.0, 101_325.0, 1.4, v0)
            .expect("inflate");
        assert!(infl_json.contains("\"gauge_pressure_pa\":"));
        for _ in 0..120 {
            scene.step_ctrl_default(&[]).expect("step inflated");
        }
        assert!(
            scene.qpos()[0] > z_loaded + 0.002,
            "inflated bladder must lift rigid plate: {} vs {}",
            scene.qpos()[0],
            z_loaded
        );
        scene.detach_flex_cavity_gas(0).expect("detach");
        assert_eq!(scene.flex_cavity_gas_state_json(0).unwrap(), "null");
    }

    #[test]
    fn wasm_flex_scene_camera_pick_and_spring_drag_lifts_cloth() {
        let xml = r#"
<mujoco model="wasm_flex_pick">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1"/>
    <camera name="top_cam" pos="0 0 1.2" quat="1 0 0 0" fovy="45"/>
    <body name="ref_post" pos="-2 0 0.5">
      <joint name="j_ref" type="hinge" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="ref_box" type="box" size="0.04 0.04 0.04"/>
    </body>
    <flexcomp name="cloth" type="grid" dim="2" count="3 3 1"
              spacing="0.08 0.08 0.01" pos="0 0 0.10" mass="0.3" radius="0.004" dof="full">
      <elasticity young="60000" poisson="0.25" damping="0.04" elastic2d="both" thickness="0.004"/>
      <contact friction="0.6" passive="true"/>
      <pin id="0 2"/>
    </flexcomp>
  </worldbody>
</mujoco>"#;

        let mut scene = WasmFlexRoboticsScene::from_mjcf(xml).expect("load");
        let hit_json = scene
            .pick_flex_camera_pixel_json("top_cam", 64, 64, 32, 32, 5.0)
            .expect("pick");
        assert!(hit_json.contains("\"flex_name\":\"cloth\""));
        assert!(!scene.is_flex_spring_drag_active());

        // Drag center node 4 upward toward z = 0.30 m!
        scene
            .set_flex_spring_drag(0, 4, 0.0, 0.0, 0.30, 120.0, 6.0, 30.0)
            .expect("start drag");
        assert!(scene.is_flex_spring_drag_active());
        for _ in 0..80 {
            scene.step_ctrl_default(&[]).expect("step drag");
        }
        let pos = scene.flex_positions_flat(0).unwrap();
        assert!(pos[4 * 3 + 2] > 0.18, "center node must lift, got z={}", pos[4 * 3 + 2]);
        scene.clear_flex_spring_drag();
        assert!(!scene.is_flex_spring_drag_active());
    }

    #[test]
    fn wasm_flex_scene_renders_deformables_across_rgb_depth_normals_seg_and_stereo() {
        let xml = r#"
<mujoco model="wasm_flex_vla_camera">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" rgba="0.3 0.3 0.3 1"/>
    <camera name="vla_cam" pos="0 0 0.90" quat="1 0 0 0" fovy="45" ipd="0.06"/>
    <body name="ref_body" pos="-2 0 0.2">
      <joint name="j_ref" type="hinge" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="ref_box" type="box" size="0.03 0.03 0.03"/>
    </body>
    <flexcomp name="red_sheet" type="grid" dim="2" count="3 3 1"
              spacing="0.08 0.08 0.01" pos="0 0 0.20" mass="0.25" radius="0.004"
              dof="full" rgba="0.95 0.10 0.10 1.0">
      <elasticity young="60000" poisson="0.25" damping="0.04" elastic2d="both" thickness="0.004"/>
      <contact friction="0.6" passive="true"/>
      <pin id="0 2"/>
    </flexcomp>
  </worldbody>
</mujoco>"#;

        let mut scene = WasmFlexRoboticsScene::from_mjcf(xml).expect("load wasm flex camera");
        let w = 32_u32;
        let h = 24_u32;
        let npix = (w * h) as usize;
        let depth = scene.render_depth_camera("vla_cam", w, h, 5.0, false).unwrap();
        let rgb = scene.render_camera_rgb("vla_cam", w, h, 5.0, false).unwrap();
        let normals = scene.render_camera_normals("vla_cam", w, h, 5.0, false).unwrap();
        let seg = scene.render_camera_segmentation("vla_cam", w, h, 5.0, false).unwrap();
        let stereo = scene.render_stereo_depth("vla_cam", w, h, 5.0, false).unwrap();
        assert_eq!(depth.len(), npix);
        assert_eq!(rgb.len(), 3 * npix);
        assert_eq!(normals.len(), 3 * npix);
        assert_eq!(seg.len(), 2 * npix);
        assert_eq!(stereo.len(), 2 * npix);

        let flex_seg = scene.flex_segmentation_id_offset();
        let center = (h as usize / 2) * (w as usize) + (w as usize / 2);
        assert_eq!(seg[2 * center], flex_seg);
        assert_eq!(seg[2 * center + 1], 0);
        // Sheet is at z=0.20 below camera at z=0.90 -> depth ~ 0.70 m (floor is 0.90 m).
        assert!((depth[center] - 0.70).abs() < 0.03, "got depth={}", depth[center]);
        assert!(normals[3 * center + 2] > 0.95);
        assert!(rgb[3 * center] > rgb[3 * center + 2] + 60);

        // Runtime color update immediately reflects in RGB output (flip red -> green).
        scene.set_flex_rgba(0, 0.08, 0.92, 0.12, 1.0).unwrap();
        let rgb2 = scene.render_camera_rgb("vla_cam", w, h, 5.0, false).unwrap();
        assert!(rgb2[3 * center + 1] > rgb2[3 * center] + 60);
    }

    #[test]
    fn wasm_flex_scene_debug_stress_heatmap_gravity_camera_info_and_mjz_roundtrip() {
        let xml = r#"
<mujoco model="wasm_flex_studio">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1"/>
    <camera name="studio_cam" pos="0.5 0 0.6" quat="1 0 0 0" fovy="50" ipd="0.065"/>
    <body name="box_b" pos="0.2 0 0.12">
      <joint name="j_z" type="slide" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="box_g" type="box" size="0.04 0.04 0.04"/>
    </body>
    <flexcomp name="balloon" type="ellipsoid" dim="2" count="3 3 3" spacing="0.05 0.05 0.05"
              pos="-0.15 0 0.12" mass="0.20" radius="0.004" dof="full">
      <elasticity young="80000" poisson="0.30" damping="0.04" elastic2d="both" thickness="0.003"/>
      <contact friction="0.7" passive="true"/>
    </flexcomp>
  </worldbody>
</mujoco>"#;

        let mut scene = WasmFlexRoboticsScene::from_mjcf(xml).expect("load studio scene");
        let cam_pose = scene.camera_pose("studio_cam").expect("camera pose");
        assert_eq!(cam_pose.len(), 7);
        assert!((cam_pose[0] - 0.5).abs() < 1e-12);
        let cam_info = scene.camera_info_json("studio_cam").expect("camera info");
        assert!(cam_info.contains("\"name\":\"studio_cam\""));
        assert!(cam_info.contains("\"ipd_m\":0.065"));

        scene
            .attach_flex_cavity_gas_at_current_volume(0, 120_000.0, 101_325.0, 1.4)
            .expect("inflate procedural ellipsoid balloon");
        for _ in 0..40 {
            scene.step_ctrl_default(&[]).expect("step");
        }
        let dbg_json = scene
            .debug_scene_json(true, true, true, true, true, 0.15, true, true, true)
            .expect("debug scene json");
        assert!(dbg_json.contains("\"category\":\"solid_stress\""));
        assert!(dbg_json.contains("\"kind\":\"stress_triangle\""));
        assert!(dbg_json.contains("\"category\":\"camera_frustum\""));

        // Live gravity inversion moves both rigid box and deformable balloon upward!
        // (After 40 steps falling at -9.81 m/s^2, v_z ~= -0.78 m/s so reversing momentum
        // and climbing > +0.01 m above z_b0 takes ~0.18 s = 90 steps.)
        let z_b0 = scene.flex_center_of_mass(0).unwrap()[2];
        scene.set_gravity(0.0, 0.0, 9.81).expect("invert gravity");
        for _ in 0..100 {
            scene.step_ctrl_default(&[]).expect("step inverted");
        }
        assert!(scene.flex_center_of_mass(0).unwrap()[2] > z_b0 + 0.01);

        // Canonical MJCF & .mjz round-trip reload preserves both rigid bodies and <flexcomp>!
        let mjcf_out = scene.export_mjcf(true).expect("export mjcf");
        assert!(mjcf_out.contains("balloon"));
        let mjz_bytes = scene.export_mjz(true).expect("export mjz");
        let reloaded = WasmFlexRoboticsScene::from_mjz(&mjz_bytes, "model").expect("reload mjz");
        assert_eq!(reloaded.nflex(), 1);
        assert_eq!(reloaded.nq(), 1);
    }

    #[test]
    fn wasm_flex_contacts_touch_grid_and_live_friction_actuator_controls() {
        let xml = r#"
<mujoco model="wasm_flex_tactile_controls">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" friction="0.7 0.005 0.0001"/>
    <site name="floor_eye" pos="0 0 -0.15" quat="0 1 0 0"/>
    <body name="arm" pos="-1.5 0 0.5">
      <joint name="j_arm" type="hinge" axis="0 1 0"/>
      <inertial pos="0 0 -0.1" mass="0.5" diaginertia="0.01 0.01 0.01"/>
      <geom name="arm_box" type="box" size="0.03 0.03 0.03" friction="0.6 0.005 0.0001"/>
    </body>
    <flexcomp name="mat" type="grid" dim="2" count="3 3 1" spacing="0.04 0.04 0.01"
              pos="0 0 0.012" mass="1.0" radius="0.004" dof="full">
      <elasticity young="100000" poisson="0.25" damping="0.05" elastic2d="both" thickness="0.004"/>
      <contact friction="0.7" passive="true"/>
    </flexcomp>
  </worldbody>
  <actuator>
    <position name="arm_servo" joint="j_arm" kp="20.0" kv="1.5"/>
  </actuator>
</mujoco>"#;

        let mut scene = WasmFlexRoboticsScene::from_mjcf(xml).expect("load flex tactile scene");
        for _ in 0..120 {
            scene.step_ctrl_default(&[0.0]).expect("settle cloth");
        }
        let n_flex_con = scene.last_flex_contact_count();
        assert!(n_flex_con >= 9, "expected 9 settled cloth floor contacts, got {n_flex_con}");
        let flat = scene.last_flex_contacts_flat();
        assert_eq!(flat.len(), n_flex_con * 14);
        let sum_fn: f64 = (0..n_flex_con).map(|i| flat[i * 14 + 9]).sum();
        assert!(
            (sum_fn - 9.81).abs() < 0.25,
            "flex contact normal force sum {sum_fn} N must balance 1.0 kg cloth weight (9.81 N)"
        );

        // Spherical foveal tactile grid captures the deformable cloth weight!
        let grid = scene
            .evaluate_touch_grid_at_site(
                "floor_eye",
                4,
                4,
                core::f64::consts::FRAC_PI_2,
                core::f64::consts::FRAC_PI_2,
                1.0,
                3,
                true,
                true,
            )
            .expect("evaluate flex touch grid");
        assert_eq!(grid.len(), 3 * 16);
        let grid_fn: f64 = grid[..16].iter().sum();
        assert!(
            (grid_fn - 9.81).abs() < 0.25,
            "tactile grid normal integral {grid_fn} N must capture cloth weight"
        );

        // Live geom friction & actuator PD gain mutators + checkpoint/restore + split-brain gravity guard!
        let cp_settled = scene.checkpoint();
        assert!((scene.geom_friction("arm_box").unwrap()[0] - 0.6).abs() < 1e-12);
        scene.set_geom_sliding_friction("arm_box", 0.25).expect("set friction");
        assert!((scene.geom_friction("arm_box").unwrap()[0] - 0.25).abs() < 1e-12);
        assert!(scene.set_geom_sliding_friction("arm_box", -0.1).is_err());

        assert!((scene.actuator_gain("arm_servo").unwrap() - 20.0).abs() < 1e-12);
        assert!((scene.actuator_kv("arm_servo").unwrap() - 1.5).abs() < 1e-12);
        scene.set_actuator_gain("arm_servo", 45.0).expect("set kp");
        scene.set_actuator_kv("arm_servo", 3.2).expect("set kv");
        assert!((scene.actuator_gain("arm_servo").unwrap() - 45.0).abs() < 1e-12);
        assert!((scene.actuator_kv("arm_servo").unwrap() - 3.2).abs() < 1e-12);

        // Invert gravity & lift cloth off floor, then restore checkpoint -> contacts, touch grid,
        // friction, actuator gains, and gravity must all roll back atomically!
        scene.set_gravity(0.0, 0.0, 9.81).expect("invert gravity");
        for _ in 0..40 {
            scene.step_ctrl_default(&[0.0]).expect("lift cloth");
        }
        assert_eq!(scene.last_flex_contact_count(), 0);
        scene.restore(&cp_settled).expect("restore settled checkpoint");
        assert_eq!(scene.last_flex_contact_count(), n_flex_con);
        assert!((scene.geom_friction("arm_box").unwrap()[0] - 0.6).abs() < 1e-12);
        assert!((scene.actuator_gain("arm_servo").unwrap() - 20.0).abs() < 1e-12);
        assert!((scene.actuator_kv("arm_servo").unwrap() - 1.5).abs() < 1e-12);
        let grid_restored = scene
            .evaluate_touch_grid_at_site(
                "floor_eye",
                4,
                4,
                core::f64::consts::FRAC_PI_2,
                core::f64::consts::FRAC_PI_2,
                1.0,
                3,
                true,
                true,
            )
            .expect("evaluate flex touch grid immediately after restore");
        let grid_restored_fn: f64 = grid_restored[..16].iter().sum();
        assert!((grid_restored_fn - grid_fn).abs() < 1e-12);

        // After restore_full (back to -9.81) -> reset_to_neutral, gravity must stay synced at -9.81
        // (never split-brain +9.81 from initial_flexcomps!).
        scene.reset_to_neutral().expect("reset neutral after restore");
        let z0 = scene.flex_center_of_mass(0).unwrap()[2];
        for _ in 0..10 {
            scene.step_ctrl_default(&[0.0]).expect("step after neutral reset");
        }
        assert!(
            scene.flex_center_of_mass(0).unwrap()[2] < z0,
            "cloth must fall under restored -9.81 gravity after reset_to_neutral"
        );
    }

    #[test]
    fn wasm_flex_studio_parity_conveyor_fluid_adhesion_poses_and_custom_data() {
        let xml = r#"
<mujoco model="wasm_flex_conveyor_studio">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <custom>
    <numeric name="belt_speed" data="1.5"/>
    <text name="task" data="cloth_conveyor"/>
  </custom>
  <worldbody>
    <geom name="belt" type="plane" pos="0 0 0" size="5 5 0.1" friction="0.9 0.005 0.0001"/>
    <site name="inspect_site" pos="0.2 0.1 0.3"/>
    <body name="guide" pos="0.5 0 0.2">
      <joint name="j_guide" type="slide" axis="0 0 1" damping="2.0"/>
      <inertial pos="0 0 0" mass="0.4" diaginertia="0.01 0.01 0.01"/>
      <geom name="guide_box" type="box" size="0.04 0.04 0.04" friction="0.7 0.005 0.0001"/>
    </body>
    <flexcomp name="napkin" type="grid" dim="2" count="3 3 1"
              spacing="0.05 0.05 0.01" pos="0 0 0.012" mass="0.2" radius="0.004" dof="full">
      <elasticity young="60000" poisson="0.30" damping="0.04" elastic2d="both" thickness="0.004"/>
      <contact friction="0.9" passive="true"/>
    </flexcomp>
  </worldbody>
</mujoco>"#;

        let mut scene = WasmFlexRoboticsScene::from_mjcf(xml).expect("load flex studio scene");

        // Pose queries & <custom> JSON parity with WasmRoboticsScene.
        let bp = scene.body_pose("guide").expect("body pose");
        assert!((bp[0] - 0.5).abs() < 1e-12 && (bp[2] - 0.2).abs() < 1e-12);
        let gp = scene.geom_pose("guide_box").expect("geom pose");
        assert!((gp[0] - 0.5).abs() < 1e-12);
        let sp = scene.site_pose("inspect_site").expect("site pose");
        assert!((sp[0] - 0.2).abs() < 1e-12 && (sp[2] - 0.3).abs() < 1e-12);
        let custom = scene.custom_data_json();
        assert!(custom.contains("\"belt_speed\":[1.5]"));
        assert!(custom.contains("\"task\":\"cloth_conveyor\""));

        // Fluid medium + adhesion + checkpoint rollback parity.
        let cp0 = scene.checkpoint();
        scene
            .set_fluid_medium(1.225, 1.8e-5, 3.0, -1.0, 0.0)
            .expect("set fluid medium");
        let fjson = scene.fluid_medium_json();
        assert!(fjson.contains("\"density_kg_m3\":1.225"));
        assert!(fjson.contains("\"wind_m_s\":[3,-1,0]"));
        assert!(scene.set_fluid_medium(-1.0, 0.0, 0.0, 0.0, 0.0).is_err());

        scene.set_geom_adhesion("guide_box", 12.0).expect("set adhesion");
        assert!(scene.set_geom_adhesion("missing", 1.0).is_err());

        // Turn on conveyor belt surface velocity -> settled 2D cloth sheet translates along +X!
        let x0 = scene.flex_center_of_mass(0).unwrap()[0];
        scene
            .set_geom_surface_velocity("belt", 1.5, 0.0, 0.0, 0.0, 0.0, 0.0)
            .expect("set conveyor surfacevel");
        for _ in 0..80 {
            scene.step_ctrl_default(&[]).expect("step conveyor cloth");
        }
        let x1 = scene.flex_center_of_mass(0).unwrap()[0];
        assert!(
            x1 - x0 > 0.04,
            "conveyor surfacevel must transport 2D cloth along +X: x0={x0:.4}, x1={x1:.4}"
        );

        // Restoring checkpoint rolls back fluid medium & conveyor surface velocity cleanly.
        scene.restore(&cp0).expect("restore cp0");
        assert!(scene.fluid_medium_json().contains("\"density_kg_m3\":0"));
        assert!(scene.set_equality_active(0, false).is_err());

        // Live flex friction mutator + MJCF copyback export + checkpoint rollback parity.
        let cp_f = scene.checkpoint();
        assert!((scene.flex_friction(0).unwrap() - 0.9).abs() < 1e-12);
        scene.set_flex_friction(0, 0.15).expect("set flex friction");
        assert!((scene.flex_friction(0).unwrap() - 0.15).abs() < 1e-12);
        assert!(scene.set_flex_friction(0, -0.5).is_err());
        let exported_flex = scene.export_mjcf(false).expect("export flex mjcf");
        let reloaded_flex =
            WasmFlexRoboticsScene::from_mjcf(&exported_flex).expect("reload flex mjcf");
        assert!((reloaded_flex.flex_friction(0).unwrap() - 0.15).abs() < 1e-9);
        scene.restore(&cp_f).expect("restore flex friction cp");
        assert!((scene.flex_friction(0).unwrap() - 0.9).abs() < 1e-12);
    }

    #[test]
    fn wasm_flex_delayed_noisy_deformable_sensors_and_checkpoint_replay() {
        let xml = r#"
<mujoco model="wasm_flex_delayed_sensors">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" friction="0.6 0.005 0.0001"/>
    <site name="rf_top" pos="0 0 0.45" quat="0 1 0 0" size="0.01"/>
    <body name="post" pos="1 0 0.5">
      <joint name="j_post" type="hinge" axis="0 1 0"/>
      <inertial pos="0 0 0" mass="1" diaginertia="0.05 0.05 0.05"/>
      <geom name="post_ball" type="sphere" size="0.03"/>
    </body>
    <flexcomp name="cube" type="grid" dim="3" count="2 2 2"
              spacing="0.05 0.05 0.05" pos="0 0 0.18" mass="0.3"
              radius="0.005" dof="full">
      <elasticity young="4.0e4" poisson="0.3" damping="0.02"/>
      <contact friction="0.7"/>
    </flexcomp>
  </worldbody>
  <sensor>
    <rangefinder name="rf_del" site="rf_top" nsample="12" delay="0.015" interval="0.005" interp="linear" noise="0.002"/>
  </sensor>
</mujoco>"#;

        let mut scene = WasmFlexRoboticsScene::from_mjcf(xml).expect("load flex delayed scene");
        assert!(scene.has_delayed_sensors());

        for _ in 0..8 {
            scene.step_ctrl_default(&[]).expect("step flex falling");
        }
        let cp_mid = scene.checkpoint();
        for _ in 0..8 {
            scene.step_ctrl_default(&[]).expect("step flex falling post-cp");
        }
        let live = scene.evaluate_sensors().expect("live flex sensors");
        let delayed = scene.delayed_sensors().expect("delayed flex sensors");
        assert!(
            live[0] > 0.0 && delayed[0] > 0.0 && (live[0] - delayed[0]).abs() > 1.0e-3,
            "delayed deformable rangefinder ({}) must lag live ({})",
            delayed[0],
            live[0]
        );
        let n1 = scene.delayed_sensors_noisy(99, 3).expect("noisy1");
        let n2 = scene.delayed_sensors_noisy(99, 3).expect("noisy2");
        let n3 = scene.delayed_sensors_noisy(100, 3).expect("noisy3");
        assert_eq!(n1, n2);
        assert_ne!(n1[0], delayed[0]);
        assert_ne!(n1[0], n3[0]);

        // 0-ULP checkpoint/restore replay across deformable physics + delayed sensor bank!
        scene.restore(&cp_mid).expect("restore cp_mid");
        for _ in 0..8 {
            scene.step_ctrl_default(&[]).expect("replay flex falling");
        }
        assert_eq!(scene.delayed_sensors().expect("replay delayed"), delayed);
    }

    #[test]
    fn wasm_flex_step_control_pacing_and_tactile_taxels() {
        let xml = r#"
<mujoco model="wasm_flex_pacer_tactile">
  <compiler angle="radian" discardvisual="true"/>
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <asset>
    <mesh name="pad_mesh" vertex="0 0 -0.01  0 0 0.05  0.01 0 -0.01" face="0 1 2"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" friction="0.6 0.005 0.0001"/>
    <body name="probe" pos="0.5 0 0.002">
      <joint name="j_probe" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/>
      <geom name="pad_skin" type="sphere" size="0.01" contype="0" conaffinity="0"/>
      <site name="pad_site" pos="0 0 -0.01"/>
    </body>
    <flexcomp name="cube" type="grid" dim="3" count="2 2 2"
              spacing="0.05 0.05 0.05" pos="0 0 0.18" mass="0.3"
              radius="0.005" dof="full">
      <elasticity young="4.0e4" poisson="0.3" damping="0.02"/>
      <contact friction="0.7"/>
    </flexcomp>
  </worldbody>
  <actuator>
    <motor name="m_probe" joint="j_probe" gear="1.0"/>
  </actuator>
  <sensor>
    <tactile name="s_pad" geom="pad_skin" mesh="pad_mesh"/>
  </sensor>
</mujoco>"#;

        let mut scene = WasmFlexRoboticsScene::from_mjcf(xml).expect("load flex pacer scene");
        assert!(!scene.is_paused());

        // Native MJCF <tactile> on flex scene evaluates exact depth into floor plane (z = -0.008 => 0.008 m).
        let sens = scene.evaluate_sensors().expect("evaluate flex tactile sensor");
        assert_eq!(sens.len(), 9);
        assert!((sens[0] - 0.008).abs() < 1.0e-12);
        assert_eq!(sens[1], 0.0);

        // Flat tactile patch query anchored at pad_site (2x2 depth-only).
        let patch = scene
            .evaluate_tactile_taxels_at_site("pad_site", 2, 2, 0.005, 0.005, 0.0, false)
            .expect("flex tactile patch");
        assert_eq!(patch.len(), 4);
        assert!(patch.iter().all(|&d| (d - 0.008).abs() < 1.0e-12));

        // Interactive StepControl pacing: 0.010 s wall_dt at 0.005 s sim_dt -> 2 substeps.
        assert_eq!(scene.step_interactive_frame(0.010, &[0.0]).expect("2 steps"), 2);
        assert_eq!(scene.steps(), 2);

        // Pause -> 0 steps; request_single_step(1) -> invalid ctrl must NOT consume the token!
        scene.set_paused(true);
        assert!(scene.is_paused());
        assert_eq!(scene.step_interactive_frame(0.020, &[0.0]).expect("paused"), 0);
        scene.request_single_step(1);
        assert!(scene.step_interactive_frame(0.020, &[]).is_err());
        assert!(scene.step_interactive_frame(0.020, &[f64::NAN]).is_err());
        assert_eq!(scene.step_interactive_frame(0.020, &[0.0]).expect("single step"), 1);
        assert_eq!(scene.steps(), 3);
        assert_eq!(scene.step_interactive_frame(0.020, &[0.0]).expect("token drained"), 0);

        // Speed scale 2.0x while paused preserves paused state AND pending single-step tokens!
        scene.request_single_step(1);
        scene.set_speed_scale(2.0).expect("set speed scale 2x");
        assert!(scene.is_paused());
        assert!(scene.set_speed_scale(0.0).is_err());
        assert_eq!(
            scene.step_interactive_frame(0.010, &[0.0]).expect("preserved single step"),
            1
        );
        assert_eq!(scene.steps(), 4);
        scene.set_paused(false);
        assert_eq!(scene.step_interactive_frame(0.010, &[0.0]).expect("4 steps @ 2x"), 4);
        assert_eq!(scene.steps(), 8);

        // WBC/OSC kinematics & dynamics queries on articulated robot inside deformable scene!
        let js = scene.site_jacobian_flat("pad_site").expect("site jacobian");
        assert_eq!(js.len(), 6);
        assert!((js[0] - 1.0).abs() < 1.0e-12);
        let jdot = scene.site_jacobian_dot_flat("pad_site").expect("site jdot");
        assert_eq!(jdot.len(), 6);
        let jb = scene.body_jacobian_flat("probe").expect("body jacobian");
        assert_eq!(jb.len(), 6);
        let jcom = scene.subtree_com_jacobian_flat("probe").expect("subtree com jac");
        assert_eq!(jcom.len(), 3);
        let hg = scene.subtree_angmom_matrix_flat("probe").expect("subtree angmom");
        assert_eq!(hg.len(), 3);
        let m = scene.full_mass_matrix().expect("full M");
        assert_eq!(m.len(), 1);
        assert!((m[0] - 0.5).abs() < 1.0e-12);
        let minv_f = scene.solve_mass_matrix(&[2.5]).expect("solve M");
        assert!((minv_f[0] - 5.0).abs() < 1.0e-12);
        let bias = scene.bias_forces().expect("bias forces");
        assert!(bias[0].abs() < 1.0e-12);
        let tau = scene.inverse_dynamics_rne(&[4.0]).expect("rne");
        assert!((tau[0] - 2.0).abs() < 1.0e-12);

        // Deformable-aware evaluateTactileTaxelsAtSite feels the 3D soft solid cube directly!
        let soft_xml = xml.replace("pos=\"0.5 0 0.002\"", "pos=\"0 0 0.19\"");
        let mut soft_scene =
            WasmFlexRoboticsScene::from_mjcf(&soft_xml).expect("load soft tactile scene");
        // pad_site is at (0, 0, 0.18) = exact center of 0.05 m cube (half=0.025) + radius 0.005 => 0.030 m!
        let soft_patch = soft_scene
            .evaluate_tactile_taxels_at_site("pad_site", 1, 1, 0.0, 0.0, 0.0, false)
            .expect("soft solid tactile patch");
        assert_eq!(soft_patch.len(), 1);
        assert!(
            (soft_patch[0] - 0.030).abs() < 1.0e-9,
            "3D soft solid tactile depth expected 0.030 m, got {}",
            soft_patch[0]
        );

        // 0-ULP branch-on-resume timeline scrubbing across rigid + deformable state!
        assert_eq!(scene.history_len(), 9);
        assert_eq!(scene.history_cursor(), 8);
        let flex_pos_at_step_3_ref = {
            let mut probe_ref = WasmFlexRoboticsScene::from_mjcf(xml).expect("ref scene");
            for _ in 0..3 {
                probe_ref.step_ctrl_default(&[0.0]).expect("ref step");
            }
            probe_ref.flex_positions_flat(0).expect("ref flex pos")
        };
        assert!(scene.scrub_history_by(-5).expect("scrub back 5 to step 3"));
        assert_eq!(scene.history_cursor(), 3);
        assert_eq!(scene.steps(), 3);
        assert!(scene.is_paused(), "scrub must pause continuous pacing");
        assert_eq!(
            scene.flex_positions_flat(0).expect("scrubbed flex pos"),
            flex_pos_at_step_3_ref,
            "scrubbing deformable timeline must reproduce 0-ULP exact node positions"
        );
        // Stepping forward with a different actuator torque forks a new branch & drops old future!
        scene.step_ctrl_default(&[3.0]).expect("branch step");
        assert_eq!(scene.history_len(), 5);
        assert_eq!(scene.history_cursor(), 4);
        assert_eq!(scene.steps(), 4);
        // Reset cleanly collapses history back to frame 0.
        scene.reset_to_neutral().expect("reset neutral");
        assert_eq!(scene.history_len(), 1);
        assert_eq!(scene.history_cursor(), 0);
        assert_eq!(scene.steps(), 0);
    }

    #[test]
    fn wasm_flex_drivetrain_shared_bus_soft_manipulation_and_0_ulp_scrub() {
        let xml = r#"<mujoco model="wasm_optimus_soft_squeeze">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <custom>
    <text name="fs_drivetrain:arm_pitch" data="optimus_rotary_shoulder"/>
    <text name="fs_shared_dc_bus" data="optimus_52v_pack 0.85"/>
  </custom>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1"/>
    <flexcomp name="sponge" type="box" count="2 2 2" spacing="0.06 0.06 0.06"
              pos="0.24 0 0.055" mass="0.8" radius="0.005">
      <elasticity young="1.5e4" poisson="0.30" damping="0.02"/>
      <contact condim="3" friction="0.6 0.005 0.0001"/>
    </flexcomp>
    <body name="arm" pos="0 0 0.105">
      <joint name="arm_pitch" type="hinge" axis="0 1 0"/>
      <geom name="paddle" type="box" pos="0.24 0 0" size="0.06 0.06 0.015" mass="1.2"/>
    </body>
  </worldbody>
</mujoco>"#;
        let mut rt = WasmFlexRoboticsScene::from_mjcf(xml).expect("load wasm flex drivetrain");
        assert_eq!(rt.drivetrain_count(), 1);
        rt.set_drivetrain_pd_command(0, 0.30, 0.0, 240.0, 20.0, 0.0, true)
            .expect("set pd");
        for _ in 0..15 {
            rt.step_ctrl_default(&[]).expect("step 1");
        }
        let cursor_mid = rt.history_cursor();
        for _ in 0..15 {
            rt.step_ctrl_default(&[]).expect("step 2");
        }
        let dt_end = rt.drivetrain_telemetry_json(0).expect("dt json");
        let bus_end = rt.shared_dc_bus_telemetry_json().expect("bus json");
        let flex_end = rt.flex_positions_flat(0).expect("flex end");
        assert!(dt_end.contains("\"hasReceipt\":true") && dt_end.contains("\"fieldWeakeningCurrentA\":"));
        assert!(bus_end.contains("\"attached\":true") && bus_end.contains("\"hasReceipt\":true"));

        assert!(rt.scrub_history_to(cursor_mid).expect("scrub back"));
        for _ in 0..15 {
            rt.step_ctrl_default(&[]).expect("replay");
        }
        assert_eq!(rt.flex_positions_flat(0).expect("flex replay"), flex_end);
        assert_eq!(rt.drivetrain_telemetry_json(0).expect("dt replay"), dt_end);
        assert_eq!(rt.shared_dc_bus_telemetry_json().expect("bus replay"), bus_end);
    }

    #[test]
    fn native_flex_optimus_sponge_trajectory_matches_wasm_parity_reference_0_ulp() {
        const MODEL_XML: &str = include_str!("../tests/fixtures/flex_optimus_sponge.xml");
        const REF_JSON: &str =
            include_str!("../tests/fixtures/flex_optimus_sponge_native_ref.json");
        const DT_S: f64 = 0.002;
        const TOTAL_STEPS: usize = 30;
        const CHECKPOINT_STEP: usize = 15;

        let push_arr = |out: &mut String, vals: &[f64]| {
            out.push('[');
            for (i, &v) in vals.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                push_json_f64(out, v);
            }
            out.push(']');
        };

        let mut flex =
            LoadedFlexRoboticsScene::from_mjcf_default(MODEL_XML).expect("load flex sponge");
        assert_eq!(flex.scene.world.qpos().len(), 1);
        assert_eq!(flex.scene.actuators.len(), 1);
        assert_eq!(flex.scene.link_count(), 1);
        assert_eq!(flex.flex_count(), 1);
        assert_eq!(flex.scene.sensor_bank.total_dim, 6);
        assert_eq!(flex.drivetrain_count(), 1);

        flex.set_drivetrain_command(
            0,
            DrivetrainCommand::MotorEncoderPd {
                target_q: 0.28,
                target_qd: 0.0,
                kp_joint: 240.0,
                kd_joint: 20.0,
                ff_torque: 0.0,
            },
        )
        .expect("phase 1 arm PD");

        let mut sbuf = vec![0.0_f64; flex.scene.sensor_bank.total_dim];
        let mut steps_json = String::with_capacity(24_576);
        let mut cp15 = None;

        for step in 1..=TOTAL_STEPS {
            let ctrl = if step <= CHECKPOINT_STEP {
                [0.5_f64]
            } else {
                [-0.4_f64]
            };
            flex.step_ctrl(DT_S, &ctrl).expect("step flex native");
            let poses = flex.scene.link_poses_flat().expect("link poses");
            assert_eq!(poses.len(), 7);
            flex.evaluate_sensors(&mut sbuf).expect("eval sensors");
            let com = flex.flex_center_of_mass(0).expect("sponge com");
            let pts = flex.flex_positions(0).expect("sponge positions");
            let mut flat_pts = Vec::with_capacity(pts.len() * 3);
            for p in pts {
                flat_pts.extend_from_slice(p);
            }
            assert_eq!(flat_pts.len(), 24);

            if step > 1 {
                steps_json.push_str(",\n");
            }
            let _ = write!(
                steps_json,
                "    {{\"step\":{step},\"time_s\":{},\"link_poses\":",
                flex.scene.world.time_s()
            );
            push_arr(&mut steps_json, &poses);
            steps_json.push_str(",\"sensors\":");
            push_arr(&mut steps_json, &sbuf);
            steps_json.push_str(",\"flex_com\":");
            push_arr(&mut steps_json, &com);
            steps_json.push_str(",\"flex_positions\":");
            push_arr(&mut steps_json, &flat_pts);
            steps_json.push('}');

            if step == CHECKPOINT_STEP {
                cp15 = Some(flex.checkpoint_full());
                flex.set_drivetrain_command(
                    0,
                    DrivetrainCommand::TorqueFeedbackPd {
                        target_q: 0.34,
                        target_qd: 0.0,
                        kp: 260.0,
                        kd: 22.0,
                        ff_torque: 0.0,
                        torque_fb_gain: 1.2,
                        torque_damp_s: 0.005,
                    },
                )
                .expect("phase 2 arm TorqueFeedbackPd");
            }
        }

        let dt0 = flex
            .last_drivetrain_receipt(0)
            .expect("flex drivetrain 0 receipt");
        let dt0_st = flex.drivetrain_state(0).expect("flex drivetrain 0 state");
        let bus_st = flex.shared_dc_bus_state().expect("flex shared bus state");
        let primary_end_poses = flex.scene.link_poses_flat().expect("primary end poses");
        let primary_end_sensors = sbuf.clone();
        let primary_end_pts = flex.flex_positions(0).expect("primary end pts").to_vec();

        // Native restore + replay 0-ULP proof.
        let cp15 = cp15.expect("checkpoint at step 15");
        flex.restore_full(&cp15).expect("restore cp15");
        flex.set_drivetrain_command(
            0,
            DrivetrainCommand::TorqueFeedbackPd {
                target_q: 0.34,
                target_qd: 0.0,
                kp: 260.0,
                kd: 22.0,
                ff_torque: 0.0,
                torque_fb_gain: 1.2,
                torque_damp_s: 0.005,
            },
        )
        .expect("replay arm cmd");
        for _ in (CHECKPOINT_STEP + 1)..=TOTAL_STEPS {
            flex.step_ctrl(DT_S, &[-0.4]).expect("replay flex step");
        }
        assert_eq!(
            flex.scene.link_poses_flat().expect("replay poses"),
            primary_end_poses
        );
        assert_eq!(
            flex.flex_positions(0).expect("replay flex pts"),
            primary_end_pts.as_slice()
        );
        flex.evaluate_sensors(&mut sbuf).expect("replay sensors");
        assert_eq!(sbuf, primary_end_sensors);

        // Native restore + branch-on-resume reference (retract arm upward away from sponge).
        flex.restore_full(&cp15).expect("restore cp15 for branch");
        flex.set_drivetrain_command(
            0,
            DrivetrainCommand::MotorEncoderPd {
                target_q: -0.25,
                target_qd: 0.0,
                kp_joint: 200.0,
                kd_joint: 18.0,
                ff_torque: 0.0,
            },
        )
        .expect("branch arm PD");
        for _ in (CHECKPOINT_STEP + 1)..=TOTAL_STEPS {
            flex.step_ctrl(DT_S, &[-2.0]).expect("branch flex step");
        }
        let branch_poses = flex.scene.link_poses_flat().expect("branch poses");
        let mut branch_sensors = vec![0.0_f64; flex.scene.sensor_bank.total_dim];
        flex.evaluate_sensors(&mut branch_sensors)
            .expect("branch sensors");
        let branch_com = flex.flex_center_of_mass(0).expect("branch com");
        let branch_pts = flex.flex_positions(0).expect("branch pts");
        let mut branch_flat_pts = Vec::with_capacity(branch_pts.len() * 3);
        for p in branch_pts {
            branch_flat_pts.extend_from_slice(p);
        }
        assert!(
            (branch_sensors[0] - primary_end_sensors[0]).abs() > 5.0e-3,
            "flex branch schedule must diverge cleanly from primary arm trajectory"
        );

        let mut json = String::with_capacity(32_768);
        json.push_str("{\n");
        json.push_str("  \"schema\": \"frankensim.robotics.wasm_parity_ref.v1\",\n");
        json.push_str("  \"case\": \"flex_optimus_sponge\",\n");
        json.push_str("  \"model_file\": \"tests/fixtures/flex_optimus_sponge.xml\",\n");
        let _ = writeln!(json, "  \"dt_s\": {DT_S},");
        let _ = writeln!(json, "  \"total_steps\": {TOTAL_STEPS},");
        let _ = writeln!(json, "  \"checkpoint_step\": {CHECKPOINT_STEP},");
        json.push_str(
            "  \"pose_channels\": [\n\
             \x20   {\"name\": \"arm.px\", \"unit\": \"m\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"arm.py\", \"unit\": \"m\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"arm.pz\", \"unit\": \"m\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"arm.qw\", \"unit\": \"1\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"arm.qx\", \"unit\": \"1\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"arm.qy\", \"unit\": \"1\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"arm.qz\", \"unit\": \"1\", \"tol\": 1e-10}\n\
             \x20 ],\n",
        );
        json.push_str(
            "  \"sensor_channels\": [\n\
             \x20   {\"name\": \"s_arm_q\", \"unit\": \"rad\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"s_arm_qd\", \"unit\": \"rad/s\", \"tol\": 1e-9},\n\
             \x20   {\"name\": \"s_paddle_pos.x\", \"unit\": \"m\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"s_paddle_pos.y\", \"unit\": \"m\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"s_paddle_pos.z\", \"unit\": \"m\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"s_rf\", \"unit\": \"m\", \"tol\": 1e-10}\n\
             \x20 ],\n",
        );
        json.push_str(
            "  \"flex_com_channels\": [\n\
             \x20   {\"name\": \"sponge.com.x\", \"unit\": \"m\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"sponge.com.y\", \"unit\": \"m\", \"tol\": 1e-10},\n\
             \x20   {\"name\": \"sponge.com.z\", \"unit\": \"m\", \"tol\": 1e-10}\n\
             \x20 ],\n",
        );
        json.push_str("  \"flex_position_unit\": \"m\",\n");
        json.push_str("  \"flex_position_tol\": 1e-10,\n");
        json.push_str("  \"steps\": [\n");
        json.push_str(&steps_json);
        json.push_str("\n  ],\n");
        let _ = writeln!(
            json,
            "  \"final_drivetrains\": [\n\
             \x20   {{\"index\":0,\"outputTorqueNm\":{},\"dualEncoderTorqueNm\":{},\"windingTempK\":{}}}\n\
             \x20 ],",
            dt0.output_torque_nm, dt0.dual_encoder_estimated_torque_nm, dt0_st.winding_temp_k,
        );
        let _ = writeln!(
            json,
            "  \"final_dc_bus\": {{\"busVoltageV\":{},\"socFraction\":{}}},",
            bus_st.bus_voltage_v, bus_st.soc_fraction
        );
        let _ = write!(
            json,
            "  \"branch_final\": {{\"step\":{TOTAL_STEPS},\"time_s\":{},\"link_poses\":",
            flex.scene.world.time_s()
        );
        push_arr(&mut json, &branch_poses);
        json.push_str(",\"sensors\":");
        push_arr(&mut json, &branch_sensors);
        json.push_str(",\"flex_com\":");
        push_arr(&mut json, &branch_com);
        json.push_str(",\"flex_positions\":");
        push_arr(&mut json, &branch_flat_pts);
        json.push_str("}\n}\n");

        if std::env::var_os("FS_WRITE_ROBOTICS_PARITY_REF").is_some() {
            let out_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/flex_optimus_sponge_native_ref.json");
            std::fs::write(&out_path, &json).expect("write flex parity reference json");
        } else {
            assert_eq!(
                json, REF_JSON,
                "native flex_optimus_sponge trajectory drifted from checked-in WASM parity reference"
            );
        }

        // Verify WasmFlexRoboticsScene refuses foreign checkpoints from an identically-shaped
        // scene without mutating target state.
        let mut s1 = WasmFlexRoboticsScene::from_mjcf(MODEL_XML).expect("load s1");
        let mut s2 = WasmFlexRoboticsScene::from_mjcf(MODEL_XML).expect("load s2");
        s1.step_ctrl(DT_S, &[0.5]).expect("step s1");
        let cp1 = s1.checkpoint();
        let err = s2
            .restore(&cp1)
            .expect_err("foreign flex checkpoint must refuse");
        assert!(
            err.contains("\"code\":\"checkpoint-restore-refused\""),
            "unexpected refusal json: {err}"
        );
        assert_eq!(s2.steps(), 0);
        assert_eq!(s2.time_s(), 0.0);
    }

    #[test]
    fn wave_r3_3_flex_zero_copy_strided_history_hot_reload_and_plastic_overlay() {
        let xml = r#"
<mujoco model="wasm_flex_r3_3">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1"/>
    <body name="press" pos="0 0 0.5">
      <joint name="pz" type="slide" axis="0 0 1"/>
      <geom name="pgeom" type="box" size="0.1 0.1 0.05" mass="1.0"/>
    </body>
    <flexcomp name="clay" type="grid" count="2 2 2" spacing="0.1 0.1 0.1"
              pos="0 0 0.15" dim="3" mass="0.5" radius="0.01">
      <elasticity young="5000" poisson="0.3" damping="0.05" yield="0.02"/>
    </flexcomp>
  </worldbody>
</mujoco>
"#;
        let mut scene = WasmFlexRoboticsScene::from_mjcf(xml).expect("load flex scene");
        assert!(scene.qpos_ptr() != 0 && scene.qpos_len() == 1);
        assert!(scene.link_poses_ptr() != 0 && scene.link_poses_len() == 7);

        scene.configure_history(true, 2, 4);
        assert_eq!(scene.history_len(), 1);
        for _ in 0..4 {
            scene.step_ctrl_default(&[]).expect("step");
        }
        assert_eq!(scene.history_len(), 3, "initial + 2 strided frames");

        let n_coords = scene
            .refresh_flex_positions_flat(0)
            .expect("refresh flex positions");
        assert_eq!(n_coords, 8 * 3);
        assert!(scene.flex_positions_ptr() != 0 && scene.flex_positions_len() == n_coords);

        let before_pts = scene.flex_positions_flat(0).expect("flex pts");
        let rec_json = scene.recompile_from_mjcf(xml).expect("hot reload flex");
        assert!(rec_json.contains("\"flexcompsMigrated\":1"));
        let after_pts = scene.flex_positions_flat(0).expect("flex pts after");
        assert_eq!(before_pts, after_pts);

        assert!(scene.recompile_from_mjcf("<mujoco><bad").is_err());
        assert_eq!(
            scene.flex_positions_flat(0).expect("atomic rollback"),
            after_pts
        );

        let dbg = scene
            .debug_scene_json_with_plastic(true, false, false, false, true, 0.15, true, false, false, true)
            .expect("debug with plastic");
        assert!(dbg.starts_with('['));
    }
}
