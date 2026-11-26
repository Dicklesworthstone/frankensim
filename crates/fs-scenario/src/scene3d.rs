//! Canonical 3D commercial kitchen scene, socket, articulation, and collision
//! manifest (`fs.kitchen.scene3d.v1`, KM10.1).
//!
//! Zero external serialization dependencies (`serde`-free), `#![forbid(unsafe_code)]`,
//! deterministic `fs_math::det` geometry arithmetic, Law V-L16 zero-OEM-brand
//! sanitization, and 1-to-1 parity verification against KM6.3 [`KitchenAssembly`]
//! and the cited SI equipment dimension tables in `assets/kitchens/specs/`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::{BTreeMap, BTreeSet};

use fs_blake3::{ContentHash, hash_domain};
use fs_math::det;

use crate::kitchen::{
    DiagnosticSeverity, JsonValue, KitchenAssembly, KitchenCompileDiagnostic, KitchenIrError,
    assert_json_value_oem_clean, find_oem_brand_leak, is_valid_blake3_hex,
    is_valid_generic_archetype_id, parse_canonical_json, write_canonical_json,
};

/// Frozen wire schema identifier for commercial kitchen 3D scene manifests.
pub const SCENE3D_SCHEMA_ID: &str = "fs.kitchen.scene3d.v1";

/// Frozen schema version for `fs.kitchen.scene3d.v1`.
pub const SCENE3D_SCHEMA_VERSION: u32 = 1;

/// Domain-separated BLAKE3 content-hash tag for canonical `scene3d.v1` JSON bytes.
pub const SCENE3D_HASH_DOMAIN: &str = "org.frankensim.fs-scenario.kitchen-scene3d.v1";

/// Source coordinate frame contract identifier (Blender right-handed Z-up meters).
pub const SOURCE_FRAME_BLENDER_Z_UP: &str = "blender_z_up_meters_rh";

/// Export coordinate frame contract identifier (glTF 2.0 right-handed Y-up meters).
pub const EXPORT_FRAME_GLTF_Y_UP: &str = "gltf2_y_up_meters_rh";

/// Maximum permitted dimensional mismatch between 3D manifest extents,
/// `equipment_dimensions.tsv`, and KM6.3 `KitchenAssembly` footprints (`2 mm`).
pub const DIMENSION_TOLERANCE_M: f64 = 0.002;

/// Contact slack for flush side-by-side appliance placement (`0.1 mm`).
///
/// Adjacent fixtures touching at `0.0 mm` gap are permitted; interpenetration
/// deeper than `OVERLAP_EPSILON_M` is refused fail-closed.
pub const OVERLAP_EPSILON_M: f64 = 1.0e-4;

/// Default maximum triangle count for a full 60 fps browser WebGL kitchen scene.
pub const DEFAULT_MAX_SCENE_TRIANGLES: u32 = 150_000;

/// Exact right-handed 4x4 row-major transform from Blender Z-up (`+X` right,
/// `+Y` back, `+Z` up) to glTF 2.0 Y-up (`+X` right, `+Y` up, `+Z` forward/south):
/// `(x, y, z)_blender -> (x, z, -y)_gltf`.
pub const BLENDER_TO_GLTF_MATRIX_ROW_MAJOR: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// Exact inverse 4x4 row-major transform from glTF 2.0 Y-up back to Blender Z-up:
/// `(x, y, z)_gltf -> (x, -z, y)_blender`.
pub const GLTF_TO_BLENDER_MATRIX_ROW_MAJOR: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

const MATRIX_EPSILON: f64 = 1.0e-9;
const UNIT_VECTOR_EPSILON: f64 = 1.0e-3;
const TWO_PI: f64 = 2.0 * std::f64::consts::PI;

// ===========================================================================
// Cited SI Specification Table Types (assets/kitchens/specs/*.tsv)
// ===========================================================================

/// Parsed row from `assets/kitchens/specs/equipment_dimensions.tsv`.
#[derive(Debug, Clone, PartialEq)]
pub struct EquipmentDimensionSpec {
    /// Generic vendor-agnostic archetype identifier (`^(NSF|ARCH)-[A-Z0-9-]+$`).
    pub archetype_id: String,
    /// Equipment category (e.g. `hot_cooking`, `cold_storage`, `prep`).
    pub category: String,
    /// Human-readable generic description (Law V-L16 clean).
    pub display_name: String,
    /// Exterior width along local `+X` [m].
    pub width_m: f64,
    /// Exterior depth along local `+Y` [m].
    pub depth_m: f64,
    /// Exterior overall height along local `+Z` [m].
    pub height_m: f64,
    /// Primary work/cook surface elevation above finished floor [m].
    pub work_surface_m: f64,
    /// Door hinge lateral offset [m] (`0.0` if doorless).
    pub door_hinge_offset_m: f64,
    /// Maximum door swing angle [deg] (`0.0` if doorless).
    pub door_swing_deg: f64,
    /// Raw JSON object describing burner/platen/cavity/basin coordinates [m].
    pub active_zone_local_json: String,
    /// Semicolon-delimited utility connection descriptor.
    pub utility_ports: String,
    /// Maximum per-asset mesh triangle budget.
    pub triangle_budget: u32,
    /// Cited standards basis (NSF/ANSI, ASTM F26, UL, DIN, EN, FDA).
    pub source_citation: String,
}

/// Parsed row from `assets/kitchens/specs/archetypes.tsv`.
#[derive(Debug, Clone, PartialEq)]
pub struct KitchenArchetypeSpec {
    /// Canonical kitchen exemplar identifier (`ARCH-KITCHEN-*`).
    pub archetype_id: String,
    /// Generic exemplar name.
    pub display_name: String,
    /// Interior room width [m].
    pub width_m: f64,
    /// Interior room depth [m].
    pub depth_m: f64,
    /// Finished ceiling height [m].
    pub ceiling_height_m: f64,
    /// Interior floor area [m^2].
    pub floor_area_m2: f64,
    /// Minimum floor-to-hood lower lip clearance [m].
    pub hood_bottom_clearance_m: f64,
    /// Minimum clear working aisle width [m].
    pub min_aisle_clear_m: f64,
    /// Primary egress / circulation corridor clear width [m].
    pub primary_corridor_m: f64,
    /// Door leaf width [m].
    pub door_leaf_width_m: f64,
    /// Door swing clearance radius/width [m].
    pub door_swing_clearance_m: f64,
    /// Maximum scene-wide WebGL triangle budget.
    pub max_scene_triangles: u32,
    /// Cited standards basis.
    pub source_citation: String,
}

/// Parsed row from `assets/kitchens/specs/anthropometrics.tsv`.
#[derive(Debug, Clone, PartialEq)]
pub struct AnthropometricCohortSpec {
    /// Percentile cohort key (`P05_FEMALE`, `P50_ADULT`, `P95_MALE`).
    pub percentile_id: String,
    /// Descriptive cohort label.
    pub cohort_label: String,
    /// Standing stature [m].
    pub standing_height_m: f64,
    /// Standing eye elevation [m].
    pub eye_height_m: f64,
    /// Standing shoulder (acromion) height [m].
    pub shoulder_height_m: f64,
    /// Standing elbow height [m].
    pub elbow_height_m: f64,
    /// Standing knuckle height [m].
    pub knuckle_height_m: f64,
    /// Standing hip height [m].
    pub hip_height_m: f64,
    /// Standing knee height [m].
    pub knee_height_m: f64,
    /// Standing ankle height [m].
    pub ankle_height_m: f64,
    /// Bideltoid shoulder breadth [m].
    pub shoulder_breadth_m: f64,
    /// Chest depth [m].
    pub chest_depth_m: f64,
    /// Upper-arm link length [m].
    pub upper_arm_m: f64,
    /// Forearm link length [m].
    pub forearm_m: f64,
    /// Hand length [m].
    pub hand_length_m: f64,
    /// Horizontal functional forward reach [m].
    pub forward_reach_m: f64,
    /// Vertical overhead grip reach [m].
    pub overhead_reach_m: f64,
    /// Non-slip commercial shoe length [m].
    pub shoe_length_m: f64,
    /// Non-slip commercial shoe width [m].
    pub shoe_width_m: f64,
    /// Non-slip commercial shoe sole thickness [m].
    pub shoe_sole_m: f64,
    /// Collision torso capsule radius [m].
    pub torso_capsule_radius_m: f64,
    /// Joint ROM limits JSON map (`deg`).
    pub joint_rom_deg_json: String,
    /// Cited anthropometric standards basis.
    pub source_citation: String,
}

// ===========================================================================
// `fs.kitchen.scene3d.v1` Core Data Model
// ===========================================================================

/// Explicit coordinate convention contract pairing Blender Z-up authoring space
/// with glTF 2.0 Y-up export space and exact 4x4 forward/inverse matrices.
#[derive(Debug, Clone, PartialEq)]
pub struct CoordinateContract {
    /// Authoring frame identifier (`"blender_z_up_meters_rh"`).
    pub source_frame: String,
    /// Export frame identifier (`"gltf2_y_up_meters_rh"`).
    pub export_frame: String,
    /// Row-major 4x4 transform mapping Blender Z-up points to glTF 2.0 Y-up.
    pub blender_to_gltf_matrix: [[f64; 4]; 4],
    /// Row-major 4x4 inverse transform mapping glTF 2.0 Y-up back to Blender Z-up.
    pub gltf_to_blender_matrix: [[f64; 4]; 4],
}

impl CoordinateContract {
    /// Canonical Blender Z-up <-> glTF 2.0 Y-up right-handed meter contract.
    #[must_use]
    pub fn canonical() -> Self {
        Self {
            source_frame: SOURCE_FRAME_BLENDER_Z_UP.to_string(),
            export_frame: EXPORT_FRAME_GLTF_Y_UP.to_string(),
            blender_to_gltf_matrix: BLENDER_TO_GLTF_MATRIX_ROW_MAJOR,
            gltf_to_blender_matrix: GLTF_TO_BLENDER_MATRIX_ROW_MAJOR,
        }
    }

    /// Transform a 3D point from Blender Z-up meters into glTF 2.0 Y-up meters.
    #[must_use]
    pub fn blender_to_gltf_point(&self, p: [f64; 3]) -> [f64; 3] {
        mul_mat4_point(&self.blender_to_gltf_matrix, p)
    }

    /// Transform a 3D point from glTF 2.0 Y-up meters back into Blender Z-up meters.
    #[must_use]
    pub fn gltf_to_blender_point(&self, p: [f64; 3]) -> [f64; 3] {
        mul_mat4_point(&self.gltf_to_blender_matrix, p)
    }
}

/// Interior kitchen room shell dimensions in Blender Z-up meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoomShell3d {
    /// Interior width along `+X` [m].
    pub width_m: f64,
    /// Interior depth along `+Y` [m].
    pub depth_m: f64,
    /// Finished ceiling height along `+Z` [m].
    pub ceiling_height_m: f64,
}

/// World-space placement pose of a fixture's front-left-bottom local origin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose3d {
    /// World X coordinate [m].
    pub x_m: f64,
    /// World Y coordinate [m].
    pub y_m: f64,
    /// World Z coordinate above finished floor [m].
    pub z_m: f64,
    /// Yaw rotation around world `+Z` [rad] (counter-clockwise from `+X`).
    pub yaw_rad: f64,
}

impl Pose3d {
    /// Transform a local fixture coordinate `(lx, ly, lz)` into world Z-up meters.
    #[must_use]
    pub fn local_to_world(&self, local: [f64; 3]) -> [f64; 3] {
        let (s, c) = det::sin_cos(self.yaw_rad);
        [
            self.x_m + c * local[0] - s * local[1],
            self.y_m + s * local[0] + c * local[1],
            self.z_m + local[2],
        ]
    }
}

/// Axis-aligned 3D bounding box in world Z-up meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb3d {
    /// Minimum corner `[x_min, y_min, z_min]` [m].
    pub min_m: [f64; 3],
    /// Maximum corner `[x_max, y_max, z_max]` [m].
    pub max_m: [f64; 3],
}

impl Aabb3d {
    /// Compute `[dx, dy, dz]` box extents [m].
    #[must_use]
    pub fn extents_m(&self) -> [f64; 3] {
        [
            self.max_m[0] - self.min_m[0],
            self.max_m[1] - self.min_m[1],
            self.max_m[2] - self.min_m[2],
        ]
    }

    /// True when all coordinates are finite and `min_m[k] <= max_m[k]` on every axis.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.min_m.iter().all(|v| v.is_finite())
            && self.max_m.iter().all(|v| v.is_finite())
            && self.min_m[0] <= self.max_m[0]
            && self.min_m[1] <= self.max_m[1]
            && self.min_m[2] <= self.max_m[2]
    }

    /// Compute the exact world AABB enclosing a local `[0, w] x [0, d] x [0, h]`
    /// box placed at `pose`.
    #[must_use]
    pub fn from_pose_and_extents(pose: Pose3d, local_extents_m: [f64; 3]) -> Self {
        let corners = obb_base_corners_2d(pose, local_extents_m[0], local_extents_m[1]);
        let mut min_x = corners[0][0];
        let mut max_x = corners[0][0];
        let mut min_y = corners[0][1];
        let mut max_y = corners[0][1];
        for c in corners.iter().skip(1) {
            if c[0] < min_x {
                min_x = c[0];
            }
            if c[0] > max_x {
                max_x = c[0];
            }
            if c[1] < min_y {
                min_y = c[1];
            }
            if c[1] > max_y {
                max_y = c[1];
            }
        }
        Self {
            min_m: [min_x, min_y, pose.z_m],
            max_m: [max_x, max_y, pose.z_m + local_extents_m[2]],
        }
    }
}

/// Classification of a dynamic swept collision envelope for movable equipment parts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SweptVolumeKind {
    /// Hinged oven, refrigerator, walk-in, or cabinet door swing arc.
    DoorSwing,
    /// Sliding undercounter drawer or filter-pan travel envelope.
    DrawerSlide,
    /// Vertical fryer basket immersion/lift travel envelope.
    BasketLift,
    /// Reciprocating slicer carriage sweep envelope.
    SlicerCarriage,
    /// Dishmachine hood vertical lift envelope.
    HoodLift,
}

impl SweptVolumeKind {
    /// Canonical wire string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DoorSwing => "door_swing",
            Self::DrawerSlide => "drawer_slide",
            Self::BasketLift => "basket_lift",
            Self::SlicerCarriage => "slicer_carriage",
            Self::HoodLift => "hood_lift",
        }
    }

    /// Parse canonical wire string representation.
    fn parse(s: &str, path: &str) -> Result<Self, KitchenIrError> {
        match s {
            "door_swing" => Ok(Self::DoorSwing),
            "drawer_slide" => Ok(Self::DrawerSlide),
            "basket_lift" => Ok(Self::BasketLift),
            "slicer_carriage" => Ok(Self::SlicerCarriage),
            "hood_lift" => Ok(Self::HoodLift),
            _ => Err(KitchenIrError::SchemaField {
                path: path.to_string(),
                detail: format!("unknown swept volume kind {s:?}"),
            }),
        }
    }
}

/// Dynamic swept clearance envelope in world coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct SweptVolume3d {
    /// Unique volume identifier within the fixture.
    pub volume_id: String,
    /// Kinematic sweep class.
    pub kind: SweptVolumeKind,
    /// World-space bounding envelope of the sweep [m].
    pub aabb_world_m: Aabb3d,
    /// Minimum unobstructed approach clearance required [m].
    pub clearance_required_m: f64,
}

/// Local hinge or slide rotation axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JointAxis {
    /// Local `+X` axis (e.g. drop-down range oven door, tilt skillet).
    X,
    /// Local `+Y` axis.
    Y,
    /// Local `+Z` axis (e.g. side-hinged combi/reach-in/walk-in door).
    Z,
}

impl JointAxis {
    /// Canonical wire string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::X => "x",
            Self::Y => "y",
            Self::Z => "z",
        }
    }

    fn parse(s: &str, path: &str) -> Result<Self, KitchenIrError> {
        match s {
            "x" => Ok(Self::X),
            "y" => Ok(Self::Y),
            "z" => Ok(Self::Z),
            _ => Err(KitchenIrError::SchemaField {
                path: path.to_string(),
                detail: format!("unknown joint axis {s:?} (expected 'x', 'y', or 'z')"),
            }),
        }
    }
}

/// Named articulation joint on an equipment glTF sub-node bound to a physics signal.
#[derive(Debug, Clone, PartialEq)]
pub struct ArticulationJoint3d {
    /// Unique joint identifier within the fixture.
    pub joint_id: String,
    /// Target glTF child node name animated by this joint.
    pub node_name: String,
    /// Local rotation axis (`x`, `y`, or `z`).
    pub hinge_axis: JointAxis,
    /// Local pivot coordinate `[x, y, z]` [m] relative to fixture origin.
    pub pivot_local_m: [f64; 3],
    /// Minimum joint angle [rad].
    pub angle_min_rad: f64,
    /// Maximum joint angle [rad] (strictly greater than `angle_min_rad`).
    pub angle_max_rad: f64,
    /// Bound simulation signal channel (e.g. `combi-1.door_open_fraction` or `StratifiedOpening.u`).
    pub bound_signal: String,
}

/// Semantic category for a chef/cookware interaction socket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SocketKind {
    /// Left-hand ergonomic grasp target (handles, toggles, knobs).
    LeftHandGrasp,
    /// Right-hand ergonomic grasp target.
    RightHandGrasp,
    /// Floor-level operator stance anchor for collision-free locomotion.
    StanceAnchor,
    /// Cookware vessel seating datum (burner grate, griddle platen, prep surface).
    PanSeat,
    /// Multi-pan speed-rack or roll-in trolley docking datum.
    RackDock,
    /// Liquid/sauce pour target datum (vat, kettle, pan interior).
    PourTarget,
}

impl SocketKind {
    /// Canonical wire string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LeftHandGrasp => "left_hand_grasp",
            Self::RightHandGrasp => "right_hand_grasp",
            Self::StanceAnchor => "stance_anchor",
            Self::PanSeat => "pan_seat",
            Self::RackDock => "rack_dock",
            Self::PourTarget => "pour_target",
        }
    }

    fn parse(s: &str, path: &str) -> Result<Self, KitchenIrError> {
        match s {
            "left_hand_grasp" => Ok(Self::LeftHandGrasp),
            "right_hand_grasp" => Ok(Self::RightHandGrasp),
            "stance_anchor" => Ok(Self::StanceAnchor),
            "pan_seat" => Ok(Self::PanSeat),
            "rack_dock" => Ok(Self::RackDock),
            "pour_target" => Ok(Self::PourTarget),
            _ => Err(KitchenIrError::SchemaField {
                path: path.to_string(),
                detail: format!("unknown interaction socket kind {s:?}"),
            }),
        }
    }
}

/// Named interaction socket attached to a fixture in local Z-up meters.
#[derive(Debug, Clone, PartialEq)]
pub struct InteractionSocket3d {
    /// Unique socket identifier within the fixture.
    pub socket_id: String,
    /// Interaction role.
    pub kind: SocketKind,
    /// Local position `[x, y, z]` [m] relative to fixture origin.
    pub local_pos_m: [f64; 3],
    /// Unit forward direction vector in local fixture coordinates.
    pub forward_dir: [f64; 3],
}

/// Named thermal or optical PBR shader slot bound to a simulation channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThermalMaterialSlot3d {
    /// Unique slot identifier (e.g. `burner_ring_0`, `platen_surface`, `oil_surface`).
    pub slot_id: String,
    /// Material name inside the glTF `.glb` asset.
    pub material_name: String,
    /// Bound thermal/optical simulation channel (e.g. `griddle-1.platen_temp_k`).
    pub bound_channel: String,
}

/// Per-fixture 3D asset binding, collision envelope, joints, sockets, and thermal slots.
#[derive(Debug, Clone, PartialEq)]
pub struct FixtureScene3d {
    /// Unique fixture identifier matching KM6.3 `KitchenAssembly::fixtures[*].fixture_id` 1-to-1.
    pub fixture_id: String,
    /// Generic vendor-agnostic archetype ID (`^(NSF|ARCH)-[A-Z0-9-]+$`).
    pub archetype_id: String,
    /// Root node name inside the exported `.glb` binary.
    pub gltf_node: String,
    /// World placement pose in Blender Z-up meters.
    pub pose: Pose3d,
    /// Fixture local exterior dimensions `[width_m, depth_m, height_m]`.
    pub local_extents_m: [f64; 3],
    /// Static world-space AABB `[min_m, max_m]` in Blender Z-up meters.
    pub world_aabb_m: Aabb3d,
    /// Dynamic swept clearance volumes (doors, drawers, fry baskets, hood lifts).
    pub swept_volumes: Vec<SweptVolume3d>,
    /// Named movable articulation joints bound to physics signals.
    pub joints: Vec<ArticulationJoint3d>,
    /// Named interaction sockets for chefs and cookware.
    pub sockets: Vec<InteractionSocket3d>,
    /// Named thermal/optical shader slots bound to simulation channels.
    pub thermal_slots: Vec<ThermalMaterialSlot3d>,
    /// Exact exported mesh triangle count for this fixture.
    pub triangle_count: u32,
}

/// Top-level `fs.kitchen.scene3d.v1` manifest pairing a `.glb` scene with
/// exact SI bounds, collision envelopes, joints, sockets, and provenance digests.
#[derive(Debug, Clone, PartialEq)]
pub struct Scene3dManifest {
    /// Frozen schema ID (`"fs.kitchen.scene3d.v1"`).
    pub schema_id: String,
    /// Frozen schema version (`1`).
    pub schema_version: u32,
    /// Unique vendor-agnostic scene identifier.
    pub scene_id: String,
    /// Kitchen archetype ID (`ARCH-KITCHEN-*` or `NSF-*`).
    pub archetype_id: String,
    /// Relative path or filename of the paired glTF 2.0 `.glb` binary.
    pub glb_path: String,
    /// Canonical 64-character lowercase hex BLAKE3 digest of the `.glb` bytes.
    pub glb_blake3_hex: String,
    /// Optional 64-character lowercase hex SHA-256 provenance digest of the `.glb` bytes.
    pub glb_sha256_hex: Option<String>,
    /// Total exported triangle count across the full scene.
    pub triangle_count: u32,
    /// Enforced maximum WebGL triangle budget (`<= 150_000` default).
    pub max_triangle_budget: u32,
    /// Coordinate frame & inverse transform contract (Blender Z-up <-> glTF Y-up).
    pub coordinate_contract: CoordinateContract,
    /// Interior kitchen room shell dimensions [m].
    pub room_shell: RoomShell3d,
    /// Ordered per-fixture 3D bindings.
    pub fixtures: Vec<FixtureScene3d>,
}

// ===========================================================================
// Canonical JSON Serialization, Parsing, and Content Hash
// ===========================================================================

impl Scene3dManifest {
    /// Parse a `Scene3dManifest` from bounded RFC 8259 canonical JSON with
    /// strict duplicate-key, depth, finiteness, and Law V-L16 OEM brand refusal.
    pub fn from_canonical_json(input: &str) -> Result<Self, KitchenIrError> {
        let value = parse_canonical_json(input)?;
        assert_json_value_oem_clean(&value)?;
        decode_manifest(&value)
    }

    /// Convert this manifest into a deterministic sorted-key [`JsonValue`] DOM.
    pub fn to_json_value(&self) -> Result<JsonValue, KitchenIrError> {
        let val = encode_manifest(self)?;
        assert_json_value_oem_clean(&val)?;
        Ok(val)
    }

    /// Serialize to compact, deterministic sorted-key RFC 8259 canonical JSON.
    pub fn to_canonical_json(&self) -> Result<String, KitchenIrError> {
        let val = self.to_json_value()?;
        write_canonical_json(&val)
    }

    /// Compute the domain-separated BLAKE3 content hash over canonical JSON bytes.
    pub fn content_hash(&self) -> Result<ContentHash, KitchenIrError> {
        let canonical = self.to_canonical_json()?;
        Ok(hash_domain(SCENE3D_HASH_DOMAIN, canonical.as_bytes()))
    }

    /// Validate full geometric, kinematic, Law V-L16, dimensional-table, and
    /// KM6.3 [`KitchenAssembly`] 1-to-1 parity invariants.
    ///
    /// Returns `Ok(())` when zero `DiagnosticSeverity::Error` violations occur,
    /// or `Err(diagnostics)` containing every detected defect.
    pub fn validate(
        &self,
        dim_table: Option<&BTreeMap<String, EquipmentDimensionSpec>>,
        assembly: Option<&KitchenAssembly>,
    ) -> Result<(), Vec<KitchenCompileDiagnostic>> {
        let mut diags = Vec::new();
        self.validate_header_and_contract(&mut diags);
        self.validate_room_shell(&mut diags);
        self.validate_fixtures(dim_table, &mut diags);
        if let Some(asm) = assembly {
            self.validate_against_assembly(asm, &mut diags);
        }
        if diags
            .iter()
            .any(|d| d.severity == DiagnosticSeverity::Error)
        {
            Err(diags)
        } else {
            Ok(())
        }
    }

    fn validate_header_and_contract(&self, diags: &mut Vec<KitchenCompileDiagnostic>) {
        if self.schema_id != SCENE3D_SCHEMA_ID {
            diags.push(KitchenCompileDiagnostic::error(
                "UNSUPPORTED_SCENE3D_SCHEMA_ID",
                "$.schema_id",
                format!(
                    "schema_id {:?} does not match expected {SCENE3D_SCHEMA_ID:?}",
                    self.schema_id
                ),
                vec![format!("set schema_id to {SCENE3D_SCHEMA_ID:?}")],
            ));
        }
        if self.schema_version != SCENE3D_SCHEMA_VERSION {
            diags.push(KitchenCompileDiagnostic::error(
                "UNSUPPORTED_SCENE3D_SCHEMA_VERSION",
                "$.schema_version",
                format!(
                    "schema_version {} does not match expected {SCENE3D_SCHEMA_VERSION}",
                    self.schema_version
                ),
                vec![format!("set schema_version to {SCENE3D_SCHEMA_VERSION}")],
            ));
        }
        if self.scene_id.trim().is_empty() {
            diags.push(KitchenCompileDiagnostic::error(
                "EMPTY_SCENE_ID",
                "$.scene_id",
                "scene_id must be a non-empty identifier".to_string(),
                vec!["assign a stable vendor-agnostic scene_id".to_string()],
            ));
        }
        if !is_valid_generic_archetype_id(&self.archetype_id) {
            diags.push(KitchenCompileDiagnostic::error(
                "INVALID_ARCHETYPE_ID",
                "$.archetype_id",
                format!(
                    "archetype_id {:?} must match ^(NSF|ARCH)-[A-Z0-9-]+$",
                    self.archetype_id
                ),
                vec!["use an archetype from assets/kitchens/specs/archetypes.tsv".to_string()],
            ));
        }
        if let Some(tok) = find_oem_brand_leak(&self.scene_id)
            .or_else(|| find_oem_brand_leak(&self.archetype_id))
            .or_else(|| find_oem_brand_leak(&self.glb_path))
        {
            diags.push(KitchenCompileDiagnostic::error(
                "OEM_BRAND_LEAK",
                "$",
                format!("Law V-L16 forbids OEM brand token {tok:?} in scene3d header"),
                vec!["replace brand names with generic NSF-/ARCH- identifiers".to_string()],
            ));
        }
        if self.glb_path.trim().is_empty() || !self.glb_path.ends_with(".glb") {
            diags.push(KitchenCompileDiagnostic::error(
                "INVALID_GLB_PATH",
                "$.glb_path",
                format!("glb_path {:?} must be a non-empty .glb path", self.glb_path),
                vec!["point glb_path to the exported binary glTF 2.0 (.glb) file".to_string()],
            ));
        }
        if !is_valid_blake3_hex(&self.glb_blake3_hex) {
            diags.push(KitchenCompileDiagnostic::error(
                "INVALID_GLB_BLAKE3",
                "$.glb_blake3_hex",
                "glb_blake3_hex must be a 64-character lowercase hexadecimal BLAKE3 digest"
                    .to_string(),
                vec!["compute BLAKE3 over exact exported .glb bytes".to_string()],
            ));
        }
        if let Some(sha) = &self.glb_sha256_hex
            && !is_valid_blake3_hex(sha)
        {
            diags.push(KitchenCompileDiagnostic::error(
                "INVALID_GLB_SHA256",
                "$.glb_sha256_hex",
                "glb_sha256_hex must be a 64-character lowercase hexadecimal SHA-256 digest"
                    .to_string(),
                vec!["compute SHA-256 over exact exported .glb bytes".to_string()],
            ));
        }
        if self.max_triangle_budget == 0 || self.max_triangle_budget > DEFAULT_MAX_SCENE_TRIANGLES {
            diags.push(KitchenCompileDiagnostic::error(
                "INVALID_TRIANGLE_BUDGET",
                "$.max_triangle_budget",
                format!(
                    "max_triangle_budget {} must be in 1..={DEFAULT_MAX_SCENE_TRIANGLES}",
                    self.max_triangle_budget
                ),
                vec![format!(
                    "cap max_triangle_budget at <= {DEFAULT_MAX_SCENE_TRIANGLES} for 60 fps WebGL"
                )],
            ));
        }
        if self.triangle_count > self.max_triangle_budget {
            diags.push(KitchenCompileDiagnostic::error(
                "SCENE_TRIANGLE_BUDGET_EXCEEDED",
                "$.triangle_count",
                format!(
                    "scene triangle_count {} exceeds max_triangle_budget {}",
                    self.triangle_count, self.max_triangle_budget
                ),
                vec!["reduce bevel segments or decimate non-hero sub-meshes".to_string()],
            ));
        }
        validate_coordinate_contract(&self.coordinate_contract, diags);
    }

    fn validate_room_shell(&self, diags: &mut Vec<KitchenCompileDiagnostic>) {
        let r = self.room_shell;
        if !r.width_m.is_finite()
            || r.width_m <= 0.0
            || !r.depth_m.is_finite()
            || r.depth_m <= 0.0
            || !r.ceiling_height_m.is_finite()
            || r.ceiling_height_m <= 0.0
        {
            diags.push(KitchenCompileDiagnostic::error(
                "INVALID_ROOM_SHELL",
                "$.room_shell",
                "room_shell width_m, depth_m, and ceiling_height_m must be finite and positive"
                    .to_string(),
                vec!["supply positive metric SI room dimensions in meters".to_string()],
            ));
        }
    }

    fn validate_fixtures(
        &self,
        dim_table: Option<&BTreeMap<String, EquipmentDimensionSpec>>,
        diags: &mut Vec<KitchenCompileDiagnostic>,
    ) {
        let mut seen_ids = BTreeSet::new();
        let mut seen_nodes = BTreeSet::new();
        let mut fixture_tri_sum: u64 = 0;

        for (i, fx) in self.fixtures.iter().enumerate() {
            let p = format!("$.fixtures[{i}]");
            fixture_tri_sum = fixture_tri_sum.saturating_add(u64::from(fx.triangle_count));

            if fx.fixture_id.trim().is_empty() {
                diags.push(KitchenCompileDiagnostic::error(
                    "EMPTY_FIXTURE_ID",
                    format!("{p}.fixture_id"),
                    "fixture_id must be non-empty".to_string(),
                    vec!["assign the exact KM6.3 KitchenAssembly fixture_id".to_string()],
                ));
            } else if !seen_ids.insert(fx.fixture_id.as_str()) {
                diags.push(KitchenCompileDiagnostic::error(
                    "DUPLICATE_FIXTURE_ID",
                    format!("{p}.fixture_id"),
                    format!("duplicate fixture_id {:?}", fx.fixture_id),
                    vec!["ensure every fixture_id in $.fixtures is unique".to_string()],
                ));
            }

            if fx.gltf_node.trim().is_empty() {
                diags.push(KitchenCompileDiagnostic::error(
                    "EMPTY_GLTF_NODE",
                    format!("{p}.gltf_node"),
                    format!("fixture {} has an empty gltf_node name", fx.fixture_id),
                    vec!["bind gltf_node to the exported glTF root node name".to_string()],
                ));
            } else if !seen_nodes.insert(fx.gltf_node.as_str()) {
                diags.push(KitchenCompileDiagnostic::error(
                    "DUPLICATE_GLTF_NODE",
                    format!("{p}.gltf_node"),
                    format!("duplicate gltf_node {:?}", fx.gltf_node),
                    vec!["assign a unique glTF node name per fixture".to_string()],
                ));
            }

            if !is_valid_generic_archetype_id(&fx.archetype_id) {
                diags.push(KitchenCompileDiagnostic::error(
                    "INVALID_ARCHETYPE_ID",
                    format!("{p}.archetype_id"),
                    format!(
                        "fixture {} archetype_id {:?} must match ^(NSF|ARCH)-[A-Z0-9-]+$",
                        fx.fixture_id, fx.archetype_id
                    ),
                    vec![
                        "use a generic archetype from assets/kitchens/specs/equipment_dimensions.tsv"
                            .to_string(),
                    ],
                ));
            }

            if let Some(tok) = find_oem_brand_leak(&fx.fixture_id)
                .or_else(|| find_oem_brand_leak(&fx.archetype_id))
                .or_else(|| find_oem_brand_leak(&fx.gltf_node))
            {
                diags.push(KitchenCompileDiagnostic::error(
                    "OEM_BRAND_LEAK",
                    &p,
                    format!("Law V-L16 forbids OEM brand token {tok:?} in fixture binding"),
                    vec!["remove brand token and use generic NSF-/ARCH- naming".to_string()],
                ));
            }

            validate_fixture_geometry(fx, self.room_shell, &p, diags);
            validate_fixture_kinematics_and_slots(fx, self.room_shell, &p, diags);

            if let Some(table) = dim_table {
                validate_fixture_against_dim_table(fx, table, &p, diags);
            }
        }

        if fixture_tri_sum > u64::from(self.triangle_count) {
            diags.push(KitchenCompileDiagnostic::error(
                "TRIANGLE_COUNT_UNDERREPORTED",
                "$.triangle_count",
                format!(
                    "scene triangle_count ({}) is smaller than sum of fixture triangle_counts ({fixture_tri_sum})",
                    self.triangle_count
                ),
                vec![
                    "set $.triangle_count to the exact total exported scene triangles".to_string(),
                ],
            ));
        }

        // Pairwise zero static fixture-vs-fixture OBB/AABB overlap check.
        for i in 0..self.fixtures.len() {
            for j in (i + 1)..self.fixtures.len() {
                let a = &self.fixtures[i];
                let b = &self.fixtures[j];
                if fixtures_statically_overlap(a, b, OVERLAP_EPSILON_M) {
                    diags.push(KitchenCompileDiagnostic::error(
                        "STATIC_FIXTURE_OVERLAP",
                        format!("$.fixtures[{i}]"),
                        format!(
                            "static collision overlap detected between fixture {:?} and fixture {:?}",
                            a.fixture_id, b.fixture_id
                        ),
                        vec![
                            "adjust fixture pose coordinates so static envelopes have >= 0 mm gap"
                                .to_string(),
                        ],
                    ));
                }
            }
        }

        // Dynamic swept volume clearance check against every OTHER fixture's static OBB.
        for (i, fx) in self.fixtures.iter().enumerate() {
            for (sv_idx, sv) in fx.swept_volumes.iter().enumerate() {
                for other in self.fixtures.iter() {
                    if other.fixture_id == fx.fixture_id {
                        continue;
                    }
                    if aabb_overlaps_fixture_obb(&sv.aabb_world_m, other, OVERLAP_EPSILON_M) {
                        diags.push(KitchenCompileDiagnostic::error(
                            "SWEPT_VOLUME_OBSTRUCTED",
                            format!("$.fixtures[{i}].swept_volumes[{sv_idx}]"),
                            format!(
                                "swept volume {:?} on fixture {:?} intersects static fixture {:?}",
                                sv.volume_id, fx.fixture_id, other.fixture_id
                            ),
                            vec![
                                "increase aisle or adjacent clearance so door/drawer/basket sweep is unobstructed"
                                    .to_string(),
                            ],
                        ));
                    }
                }
            }
        }
    }

    fn validate_against_assembly(
        &self,
        assembly: &KitchenAssembly,
        diags: &mut Vec<KitchenCompileDiagnostic>,
    ) {
        let asm_w_m = assembly.shell.width_mm / 1000.0;
        let asm_d_m = assembly.shell.depth_mm / 1000.0;
        let asm_h_m = assembly.shell.ceiling_height_mm / 1000.0;
        if (self.room_shell.width_m - asm_w_m).abs() > DIMENSION_TOLERANCE_M
            || (self.room_shell.depth_m - asm_d_m).abs() > DIMENSION_TOLERANCE_M
            || (self.room_shell.ceiling_height_m - asm_h_m).abs() > DIMENSION_TOLERANCE_M
        {
            diags.push(KitchenCompileDiagnostic::error(
                "ROOM_SHELL_PARITY_MISMATCH",
                "$.room_shell",
                format!(
                    "scene3d room_shell ({:.4}x{:.4}x{:.4} m) drifts > {DIMENSION_TOLERANCE_M} m \
                     from KitchenAssembly shell ({asm_w_m:.4}x{asm_d_m:.4}x{asm_h_m:.4} m)",
                    self.room_shell.width_m,
                    self.room_shell.depth_m,
                    self.room_shell.ceiling_height_m
                ),
                vec![
                    "regenerate room shell geometry from KitchenAssembly.shell dimensions"
                        .to_string(),
                ],
            ));
        }

        let scene_map: BTreeMap<&str, &FixtureScene3d> = self
            .fixtures
            .iter()
            .map(|f| (f.fixture_id.as_str(), f))
            .collect();
        let asm_map: BTreeMap<&str, _> = assembly
            .fixtures
            .iter()
            .map(|f| (f.fixture_id.as_str(), f))
            .collect();

        for (id, asm_fx) in &asm_map {
            let Some(sc_fx) = scene_map.get(id) else {
                diags.push(KitchenCompileDiagnostic::error(
                    "MISSING_ASSEMBLY_FIXTURE",
                    "$.fixtures",
                    format!(
                        "KitchenAssembly fixture {id:?} ({}) is missing from scene3d manifest",
                        asm_fx.archetype_id
                    ),
                    vec![format!(
                        "add fixture binding for {id:?} matching KitchenAssembly 1-to-1"
                    )],
                ));
                continue;
            };
            if sc_fx.archetype_id != asm_fx.archetype_id {
                diags.push(KitchenCompileDiagnostic::error(
                    "FIXTURE_ARCHETYPE_MISMATCH",
                    format!("$.fixtures[{id}]"),
                    format!(
                        "fixture {id:?} scene3d archetype {:?} disagrees with KitchenAssembly {:?}",
                        sc_fx.archetype_id, asm_fx.archetype_id
                    ),
                    vec![
                        "synchronize archetype_id between KitchenAssembly and scene3d".to_string(),
                    ],
                ));
            }
            let expected_dims = [
                asm_fx.width_mm / 1000.0,
                asm_fx.depth_mm / 1000.0,
                asm_fx.height_mm / 1000.0,
            ];
            let max_dim_err = max_abs_diff3(sc_fx.local_extents_m, expected_dims);
            if max_dim_err > DIMENSION_TOLERANCE_M {
                diags.push(KitchenCompileDiagnostic::error(
                    "ASSEMBLY_DIMENSION_MISMATCH",
                    format!("$.fixtures[{id}].local_extents_m"),
                    format!(
                        "fixture {id:?} local_extents_m {:?} drifts {:.4} m (> {DIMENSION_TOLERANCE_M} m) \
                         from KitchenAssembly {:?}",
                        sc_fx.local_extents_m, max_dim_err, expected_dims
                    ),
                    vec![
                        "rebuild 3D fixture extents from the shared SI dimension spec".to_string(),
                    ],
                ));
            }
            let pos_err_x = (sc_fx.pose.x_m - asm_fx.x_mm / 1000.0).abs();
            let pos_err_y = (sc_fx.pose.y_m - asm_fx.y_mm / 1000.0).abs();
            if pos_err_x > DIMENSION_TOLERANCE_M || pos_err_y > DIMENSION_TOLERANCE_M {
                diags.push(KitchenCompileDiagnostic::error(
                    "ASSEMBLY_POSE_MISMATCH",
                    format!("$.fixtures[{id}].pose"),
                    format!(
                        "fixture {id:?} pose ({:.4}, {:.4}) m disagrees by ({pos_err_x:.4}, {pos_err_y:.4}) m \
                         with KitchenAssembly ({:.4}, {:.4}) m",
                        sc_fx.pose.x_m,
                        sc_fx.pose.y_m,
                        asm_fx.x_mm / 1000.0,
                        asm_fx.y_mm / 1000.0
                    ),
                    vec!["align scene3d pose with KitchenAssembly (x_mm, y_mm)".to_string()],
                ));
            }
        }

        for id in scene_map.keys() {
            if !asm_map.contains_key(id) {
                diags.push(KitchenCompileDiagnostic::error(
                    "UNEXPECTED_SCENE_FIXTURE",
                    "$.fixtures",
                    format!(
                        "scene3d fixture {id:?} does not exist in paired KitchenAssembly (breaks 1-to-1 parity)"
                    ),
                    vec![format!(
                        "declare {id:?} in KitchenAssembly.fixtures or remove orphan 3D binding"
                    )],
                ));
            }
        }
    }
}

// ===========================================================================
// Validation Helpers & Exact 2D SAT OBB Geometry
// ===========================================================================

fn validate_coordinate_contract(
    contract: &CoordinateContract,
    diags: &mut Vec<KitchenCompileDiagnostic>,
) {
    if contract.source_frame != SOURCE_FRAME_BLENDER_Z_UP {
        diags.push(KitchenCompileDiagnostic::error(
            "INVALID_SOURCE_FRAME",
            "$.coordinate_contract.source_frame",
            format!(
                "source_frame {:?} must be {SOURCE_FRAME_BLENDER_Z_UP:?}",
                contract.source_frame
            ),
            vec![format!("set source_frame to {SOURCE_FRAME_BLENDER_Z_UP:?}")],
        ));
    }
    if contract.export_frame != EXPORT_FRAME_GLTF_Y_UP {
        diags.push(KitchenCompileDiagnostic::error(
            "INVALID_EXPORT_FRAME",
            "$.coordinate_contract.export_frame",
            format!(
                "export_frame {:?} must be {EXPORT_FRAME_GLTF_Y_UP:?}",
                contract.export_frame
            ),
            vec![format!("set export_frame to {EXPORT_FRAME_GLTF_Y_UP:?}")],
        ));
    }
    if !mat4_approx_eq(
        &contract.blender_to_gltf_matrix,
        &BLENDER_TO_GLTF_MATRIX_ROW_MAJOR,
        MATRIX_EPSILON,
    ) {
        diags.push(KitchenCompileDiagnostic::error(
            "INVALID_FORWARD_TRANSFORM",
            "$.coordinate_contract.blender_to_gltf_matrix",
            "blender_to_gltf_matrix does not match exact right-handed Z-up -> Y-up basis rotation"
                .to_string(),
            vec!["use [[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1]]".to_string()],
        ));
    }
    let prod = mul_mat4(
        &contract.blender_to_gltf_matrix,
        &contract.gltf_to_blender_matrix,
    );
    let identity = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    if !mat4_approx_eq(&prod, &identity, MATRIX_EPSILON)
        || !mat4_approx_eq(
            &contract.gltf_to_blender_matrix,
            &GLTF_TO_BLENDER_MATRIX_ROW_MAJOR,
            MATRIX_EPSILON,
        )
    {
        diags.push(KitchenCompileDiagnostic::error(
            "INVALID_INVERSE_TRANSFORM",
            "$.coordinate_contract.gltf_to_blender_matrix",
            "gltf_to_blender_matrix is not the exact inverse of blender_to_gltf_matrix".to_string(),
            vec!["use [[1,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1]]".to_string()],
        ));
    }
}

fn validate_fixture_geometry(
    fx: &FixtureScene3d,
    room: RoomShell3d,
    p: &str,
    diags: &mut Vec<KitchenCompileDiagnostic>,
) {
    if !fx.pose.x_m.is_finite()
        || !fx.pose.y_m.is_finite()
        || !fx.pose.z_m.is_finite()
        || !fx.pose.yaw_rad.is_finite()
    {
        diags.push(KitchenCompileDiagnostic::error(
            "NON_FINITE_POSE",
            format!("{p}.pose"),
            format!("fixture {} pose contains non-finite values", fx.fixture_id),
            vec!["provide finite SI pose coordinates in meters and radians".to_string()],
        ));
        return;
    }
    if fx
        .local_extents_m
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.0)
    {
        diags.push(KitchenCompileDiagnostic::error(
            "INVALID_LOCAL_EXTENTS",
            format!("{p}.local_extents_m"),
            format!(
                "fixture {} local_extents_m must all be positive finite meters",
                fx.fixture_id
            ),
            vec!["supply positive [width_m, depth_m, height_m]".to_string()],
        ));
        return;
    }
    if !fx.world_aabb_m.is_valid() {
        diags.push(KitchenCompileDiagnostic::error(
            "INVALID_WORLD_AABB",
            format!("{p}.world_aabb_m"),
            format!(
                "fixture {} world_aabb_m has min_m > max_m or non-finite bounds",
                fx.fixture_id
            ),
            vec!["ensure min_m[k] <= max_m[k] for all axes".to_string()],
        ));
        return;
    }

    let expected_aabb = Aabb3d::from_pose_and_extents(fx.pose, fx.local_extents_m);
    let min_err = max_abs_diff3(fx.world_aabb_m.min_m, expected_aabb.min_m);
    let max_err = max_abs_diff3(fx.world_aabb_m.max_m, expected_aabb.max_m);
    if min_err > DIMENSION_TOLERANCE_M || max_err > DIMENSION_TOLERANCE_M {
        diags.push(KitchenCompileDiagnostic::error(
            "WORLD_AABB_POSE_DRIFT",
            format!("{p}.world_aabb_m"),
            format!(
                "fixture {} world_aabb_m drifts ({min_err:.4}, {max_err:.4}) m (> {DIMENSION_TOLERANCE_M} m) \
                 from rotated pose + local_extents_m",
                fx.fixture_id
            ),
            vec!["compute world_aabb_m directly from rotated fixture corners".to_string()],
        ));
    }

    let eps = OVERLAP_EPSILON_M;
    if fx.world_aabb_m.min_m[0] < -eps
        || fx.world_aabb_m.min_m[1] < -eps
        || fx.world_aabb_m.min_m[2] < -eps
        || fx.world_aabb_m.max_m[0] > room.width_m + eps
        || fx.world_aabb_m.max_m[1] > room.depth_m + eps
        || fx.world_aabb_m.max_m[2] > room.ceiling_height_m + eps
    {
        diags.push(KitchenCompileDiagnostic::error(
            "FIXTURE_OUTSIDE_ROOM",
            format!("{p}.world_aabb_m"),
            format!(
                "fixture {} world_aabb_m ({:?}..{:?}) breaches room_shell [0..{:.3}, 0..{:.3}, 0..{:.3}]",
                fx.fixture_id,
                fx.world_aabb_m.min_m,
                fx.world_aabb_m.max_m,
                room.width_m,
                room.depth_m,
                room.ceiling_height_m
            ),
            vec!["move fixture inside room shell interior wall bounds".to_string()],
        ));
    }
}

fn validate_fixture_kinematics_and_slots(
    fx: &FixtureScene3d,
    room: RoomShell3d,
    p: &str,
    diags: &mut Vec<KitchenCompileDiagnostic>,
) {
    let eps = OVERLAP_EPSILON_M;
    let mut seen_volumes = BTreeSet::new();
    for (idx, sv) in fx.swept_volumes.iter().enumerate() {
        let sp = format!("{p}.swept_volumes[{idx}]");
        if sv.volume_id.trim().is_empty() || !seen_volumes.insert(sv.volume_id.as_str()) {
            diags.push(KitchenCompileDiagnostic::error(
                "INVALID_SWEPT_VOLUME_ID",
                format!("{sp}.volume_id"),
                format!(
                    "empty or duplicate swept volume id {:?} on {}",
                    sv.volume_id, fx.fixture_id
                ),
                vec!["assign unique non-empty volume_id per fixture".to_string()],
            ));
        }
        if !sv.aabb_world_m.is_valid()
            || !sv.clearance_required_m.is_finite()
            || sv.clearance_required_m < 0.0
        {
            diags.push(KitchenCompileDiagnostic::error(
                "INVALID_SWEPT_VOLUME_BOUNDS",
                &sp,
                format!(
                    "swept volume {:?} on {} has invalid AABB or negative clearance",
                    sv.volume_id, fx.fixture_id
                ),
                vec!["supply valid world_aabb_m and clearance_required_m >= 0".to_string()],
            ));
        } else if sv.aabb_world_m.min_m[0] < -eps
            || sv.aabb_world_m.min_m[1] < -eps
            || sv.aabb_world_m.min_m[2] < -eps
            || sv.aabb_world_m.max_m[0] > room.width_m + eps
            || sv.aabb_world_m.max_m[1] > room.depth_m + eps
            || sv.aabb_world_m.max_m[2] > room.ceiling_height_m + eps
        {
            diags.push(KitchenCompileDiagnostic::error(
                "SWEPT_VOLUME_OUTSIDE_ROOM",
                format!("{sp}.aabb_world_m"),
                format!(
                    "swept volume {:?} on {} clips outside room_shell walls",
                    sv.volume_id, fx.fixture_id
                ),
                vec!["reposition fixture to allow unobstructed door/drawer swing".to_string()],
            ));
        }
    }

    let mut seen_joints = BTreeSet::new();
    for (idx, j) in fx.joints.iter().enumerate() {
        let jp = format!("{p}.joints[{idx}]");
        if j.joint_id.trim().is_empty() || !seen_joints.insert(j.joint_id.as_str()) {
            diags.push(KitchenCompileDiagnostic::error(
                "INVALID_JOINT_ID",
                format!("{jp}.joint_id"),
                format!(
                    "empty or duplicate joint_id {:?} on {}",
                    j.joint_id, fx.fixture_id
                ),
                vec!["assign unique non-empty joint_id per fixture".to_string()],
            ));
        }
        if j.node_name.trim().is_empty() || j.bound_signal.trim().is_empty() {
            diags.push(KitchenCompileDiagnostic::error(
                "UNBOUND_JOINT",
                &jp,
                format!(
                    "joint {:?} on {} must specify non-empty node_name and bound_signal",
                    j.joint_id, fx.fixture_id
                ),
                vec!["bind joint to its glTF sub-node and physics signal channel".to_string()],
            ));
        }
        if !j.pivot_local_m.iter().all(|v| v.is_finite())
            || !j.angle_min_rad.is_finite()
            || !j.angle_max_rad.is_finite()
            || j.angle_min_rad >= j.angle_max_rad
            || j.angle_min_rad < -TWO_PI - 1.0e-6
            || j.angle_max_rad > TWO_PI + 1.0e-6
        {
            diags.push(KitchenCompileDiagnostic::error(
                "INVALID_JOINT_RANGE",
                &jp,
                format!(
                    "joint {:?} on {} has invalid angle range [{}, {}] rad (require min < max within [-2*pi, 2*pi])",
                    j.joint_id, fx.fixture_id, j.angle_min_rad, j.angle_max_rad
                ),
                vec!["set angle_min_rad < angle_max_rad within [-2*pi, 2*pi]".to_string()],
            ));
        }
        if let Some(tok) = find_oem_brand_leak(&j.joint_id)
            .or_else(|| find_oem_brand_leak(&j.node_name))
            .or_else(|| find_oem_brand_leak(&j.bound_signal))
        {
            diags.push(KitchenCompileDiagnostic::error(
                "OEM_BRAND_LEAK",
                &jp,
                format!("Law V-L16 forbids OEM brand token {tok:?} in joint declaration"),
                vec!["remove brand token from joint metadata".to_string()],
            ));
        }
    }

    let mut seen_sockets = BTreeSet::new();
    for (idx, s) in fx.sockets.iter().enumerate() {
        let sp = format!("{p}.sockets[{idx}]");
        if s.socket_id.trim().is_empty() || !seen_sockets.insert(s.socket_id.as_str()) {
            diags.push(KitchenCompileDiagnostic::error(
                "INVALID_SOCKET_ID",
                format!("{sp}.socket_id"),
                format!(
                    "empty or duplicate socket_id {:?} on {}",
                    s.socket_id, fx.fixture_id
                ),
                vec!["assign unique non-empty socket_id per fixture".to_string()],
            ));
        }
        let norm_sq = s.forward_dir[0] * s.forward_dir[0]
            + s.forward_dir[1] * s.forward_dir[1]
            + s.forward_dir[2] * s.forward_dir[2];
        let norm = det::sqrt(norm_sq);
        if !s.local_pos_m.iter().all(|v| v.is_finite())
            || !s.forward_dir.iter().all(|v| v.is_finite())
            || (norm - 1.0).abs() > UNIT_VECTOR_EPSILON
        {
            diags.push(KitchenCompileDiagnostic::error(
                "INVALID_SOCKET_VECTOR",
                &sp,
                format!(
                    "socket {:?} on {} must have finite local_pos_m and unit-length forward_dir (got |v|={norm:.4})",
                    s.socket_id, fx.fixture_id
                ),
                vec!["normalize forward_dir to unit length (e.g. [0, 1, 0])".to_string()],
            ));
        }
        if let Some(tok) = find_oem_brand_leak(&s.socket_id) {
            diags.push(KitchenCompileDiagnostic::error(
                "OEM_BRAND_LEAK",
                &sp,
                format!("Law V-L16 forbids OEM brand token {tok:?} in socket_id"),
                vec!["use generic semantic socket identifier".to_string()],
            ));
        }
    }

    let mut seen_slots = BTreeSet::new();
    for (idx, t) in fx.thermal_slots.iter().enumerate() {
        let tp = format!("{p}.thermal_slots[{idx}]");
        if t.slot_id.trim().is_empty() || !seen_slots.insert(t.slot_id.as_str()) {
            diags.push(KitchenCompileDiagnostic::error(
                "INVALID_THERMAL_SLOT_ID",
                format!("{tp}.slot_id"),
                format!(
                    "empty or duplicate thermal slot_id {:?} on {}",
                    t.slot_id, fx.fixture_id
                ),
                vec!["assign unique non-empty slot_id per fixture".to_string()],
            ));
        }
        if t.material_name.trim().is_empty() || t.bound_channel.trim().is_empty() {
            diags.push(KitchenCompileDiagnostic::error(
                "UNBOUND_THERMAL_SLOT",
                &tp,
                format!(
                    "thermal slot {:?} on {} must bind non-empty material_name and bound_channel",
                    t.slot_id, fx.fixture_id
                ),
                vec![
                    "map slot to its glTF material name and thermal simulation channel".to_string(),
                ],
            ));
        }
        if let Some(tok) = find_oem_brand_leak(&t.slot_id)
            .or_else(|| find_oem_brand_leak(&t.material_name))
            .or_else(|| find_oem_brand_leak(&t.bound_channel))
        {
            diags.push(KitchenCompileDiagnostic::error(
                "OEM_BRAND_LEAK",
                &tp,
                format!("Law V-L16 forbids OEM brand token {tok:?} in thermal slot"),
                vec!["remove brand token from thermal slot metadata".to_string()],
            ));
        }
    }
}

fn validate_fixture_against_dim_table(
    fx: &FixtureScene3d,
    table: &BTreeMap<String, EquipmentDimensionSpec>,
    p: &str,
    diags: &mut Vec<KitchenCompileDiagnostic>,
) {
    let Some(spec) = table.get(&fx.archetype_id) else {
        diags.push(KitchenCompileDiagnostic::error(
            "UNKNOWN_EQUIPMENT_ARCHETYPE",
            format!("{p}.archetype_id"),
            format!(
                "fixture {} archetype {:?} is not present in equipment_dimensions.tsv",
                fx.fixture_id, fx.archetype_id
            ),
            vec!["add cited SI row to assets/kitchens/specs/equipment_dimensions.tsv".to_string()],
        ));
        return;
    };
    let expected = [spec.width_m, spec.depth_m, spec.height_m];
    let drift = max_abs_diff3(fx.local_extents_m, expected);
    if drift > DIMENSION_TOLERANCE_M {
        diags.push(KitchenCompileDiagnostic::error(
            "DIMENSION_DRIFT_EXCEEDED",
            format!("{p}.local_extents_m"),
            format!(
                "fixture {} ({}) extents {:?} drift {:.4} m (> {DIMENSION_TOLERANCE_M} m) from equipment_dimensions.tsv {:?}",
                fx.fixture_id, fx.archetype_id, fx.local_extents_m, drift, expected
            ),
            vec!["regenerate 3D mesh from equipment_dimensions.tsv SI dimensions".to_string()],
        ));
    }
    if fx.triangle_count > spec.triangle_budget {
        diags.push(KitchenCompileDiagnostic::error(
            "FIXTURE_TRIANGLE_BUDGET_EXCEEDED",
            format!("{p}.triangle_count"),
            format!(
                "fixture {} ({}) triangle_count {} exceeds spec budget {}",
                fx.fixture_id, fx.archetype_id, fx.triangle_count, spec.triangle_budget
            ),
            vec![format!(
                "simplify fixture mesh to <= {} triangles",
                spec.triangle_budget
            )],
        ));
    }
    if spec.door_swing_deg > 0.0 && fx.swept_volumes.is_empty() {
        diags.push(KitchenCompileDiagnostic::error(
            "MISSING_DOOR_SWEEP_VOLUME",
            format!("{p}.swept_volumes"),
            format!(
                "fixture {} ({}) has door_swing_deg = {:.1} in equipment_dimensions.tsv \
                 but declares zero swept_volumes",
                fx.fixture_id, fx.archetype_id, spec.door_swing_deg
            ),
            vec!["declare door_swing swept_volume covering the full hinged swing arc".to_string()],
        ));
    }
}

fn obb_base_corners_2d(pose: Pose3d, width_m: f64, depth_m: f64) -> [[f64; 2]; 4] {
    let (s, c) = det::sin_cos(pose.yaw_rad);
    let ux = c * width_m;
    let uy = s * width_m;
    let vx = -s * depth_m;
    let vy = c * depth_m;
    [
        [pose.x_m, pose.y_m],
        [pose.x_m + ux, pose.y_m + uy],
        [pose.x_m + ux + vx, pose.y_m + uy + vy],
        [pose.x_m + vx, pose.y_m + vy],
    ]
}

fn obb_axes_2d(yaw_rad: f64) -> [[f64; 2]; 2] {
    let (s, c) = det::sin_cos(yaw_rad);
    [[c, s], [-s, c]]
}

fn project_poly_2d(poly: &[[f64; 2]; 4], axis: [f64; 2]) -> (f64, f64) {
    let mut min_p = poly[0][0] * axis[0] + poly[0][1] * axis[1];
    let mut max_p = min_p;
    for pt in poly.iter().skip(1) {
        let p = pt[0] * axis[0] + pt[1] * axis[1];
        if p < min_p {
            min_p = p;
        }
        if p > max_p {
            max_p = p;
        }
    }
    (min_p, max_p)
}

fn sat_2d_overlaps(
    poly_a: &[[f64; 2]; 4],
    axes_a: &[[f64; 2]; 2],
    poly_b: &[[f64; 2]; 4],
    axes_b: &[[f64; 2]; 2],
    eps: f64,
) -> bool {
    for axis in axes_a.iter().chain(axes_b.iter()) {
        let (a_min, a_max) = project_poly_2d(poly_a, *axis);
        let (b_min, b_max) = project_poly_2d(poly_b, *axis);
        if a_max <= b_min + eps || b_max <= a_min + eps {
            return false;
        }
    }
    true
}

fn fixtures_statically_overlap(a: &FixtureScene3d, b: &FixtureScene3d, eps: f64) -> bool {
    let z_a_min = a.pose.z_m;
    let z_a_max = a.pose.z_m + a.local_extents_m[2];
    let z_b_min = b.pose.z_m;
    let z_b_max = b.pose.z_m + b.local_extents_m[2];
    if z_a_max <= z_b_min + eps || z_b_max <= z_a_min + eps {
        return false;
    }
    let poly_a = obb_base_corners_2d(a.pose, a.local_extents_m[0], a.local_extents_m[1]);
    let poly_b = obb_base_corners_2d(b.pose, b.local_extents_m[0], b.local_extents_m[1]);
    let axes_a = obb_axes_2d(a.pose.yaw_rad);
    let axes_b = obb_axes_2d(b.pose.yaw_rad);
    sat_2d_overlaps(&poly_a, &axes_a, &poly_b, &axes_b, eps)
}

fn aabb_overlaps_fixture_obb(aabb: &Aabb3d, fx: &FixtureScene3d, eps: f64) -> bool {
    let z_fx_min = fx.pose.z_m;
    let z_fx_max = fx.pose.z_m + fx.local_extents_m[2];
    if aabb.max_m[2] <= z_fx_min + eps || z_fx_max <= aabb.min_m[2] + eps {
        return false;
    }
    let poly_a = [
        [aabb.min_m[0], aabb.min_m[1]],
        [aabb.max_m[0], aabb.min_m[1]],
        [aabb.max_m[0], aabb.max_m[1]],
        [aabb.min_m[0], aabb.max_m[1]],
    ];
    let axes_a = [[1.0, 0.0], [0.0, 1.0]];
    let poly_b = obb_base_corners_2d(fx.pose, fx.local_extents_m[0], fx.local_extents_m[1]);
    let axes_b = obb_axes_2d(fx.pose.yaw_rad);
    sat_2d_overlaps(&poly_a, &axes_a, &poly_b, &axes_b, eps)
}

fn max_abs_diff3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d0 = (a[0] - b[0]).abs();
    let d1 = (a[1] - b[1]).abs();
    let d2 = (a[2] - b[2]).abs();
    d0.max(d1).max(d2)
}

fn mul_mat4(a: &[[f64; 4]; 4], b: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut out = [[0.0_f64; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            out[r][c] =
                a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c] + a[r][3] * b[3][c];
        }
    }
    out
}

fn mul_mat4_point(m: &[[f64; 4]; 4], p: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    ]
}

fn mat4_approx_eq(a: &[[f64; 4]; 4], b: &[[f64; 4]; 4], eps: f64) -> bool {
    for r in 0..4 {
        for c in 0..4 {
            if !a[r][c].is_finite() || !b[r][c].is_finite() || (a[r][c] - b[r][c]).abs() > eps {
                return false;
            }
        }
    }
    true
}

// ===========================================================================
// Cited SI TSV Parsers (Zero External Deps, Law V-L16 Enforced)
// ===========================================================================

/// Parse `assets/kitchens/specs/equipment_dimensions.tsv` into a deterministic
/// `archetype_id -> EquipmentDimensionSpec` map with Law V-L16 and SI checks.
pub fn parse_equipment_dimensions_tsv(
    tsv: &str,
) -> Result<BTreeMap<String, EquipmentDimensionSpec>, KitchenIrError> {
    let mut lines = tsv.lines().filter(|l| !l.trim().is_empty());
    let Some(header) = lines.next() else {
        return Err(KitchenIrError::SchemaField {
            path: "equipment_dimensions.tsv".to_string(),
            detail: "missing TSV header row".to_string(),
        });
    };
    let expected_cols = [
        "archetype_id",
        "category",
        "display_name",
        "width_m",
        "depth_m",
        "height_m",
        "work_surface_m",
        "door_hinge_offset_m",
        "door_swing_deg",
        "active_zone_local_m",
        "utility_ports",
        "triangle_budget",
        "source_citation",
    ];
    let got_cols: Vec<&str> = header.split('\t').collect();
    if got_cols != expected_cols {
        return Err(KitchenIrError::SchemaField {
            path: "equipment_dimensions.tsv[0]".to_string(),
            detail: format!("unexpected header columns: {got_cols:?}"),
        });
    }

    let mut out = BTreeMap::new();
    for (row_idx, line) in lines.enumerate() {
        let row_num = row_idx + 2;
        if let Some(tok) = find_oem_brand_leak(line) {
            return Err(KitchenIrError::OemBrandLeak { token: tok });
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() != expected_cols.len() {
            return Err(KitchenIrError::SchemaField {
                path: format!("equipment_dimensions.tsv:{row_num}"),
                detail: format!(
                    "expected {} columns, found {}",
                    expected_cols.len(),
                    cols.len()
                ),
            });
        }
        let archetype_id = cols[0].to_string();
        if !is_valid_generic_archetype_id(&archetype_id) {
            return Err(KitchenIrError::SchemaField {
                path: format!("equipment_dimensions.tsv:{row_num}.archetype_id"),
                detail: format!("invalid archetype_id {archetype_id:?}"),
            });
        }
        let width_m = parse_tsv_pos_f64(cols[3], row_num, "width_m")?;
        let depth_m = parse_tsv_pos_f64(cols[4], row_num, "depth_m")?;
        let height_m = parse_tsv_pos_f64(cols[5], row_num, "height_m")?;
        let work_surface_m = parse_tsv_nonneg_f64(cols[6], row_num, "work_surface_m")?;
        let door_hinge_offset_m = parse_tsv_nonneg_f64(cols[7], row_num, "door_hinge_offset_m")?;
        let door_swing_deg = parse_tsv_nonneg_f64(cols[8], row_num, "door_swing_deg")?;
        if door_swing_deg > 360.0 {
            return Err(KitchenIrError::SchemaField {
                path: format!("equipment_dimensions.tsv:{row_num}.door_swing_deg"),
                detail: format!("door_swing_deg {door_swing_deg} exceeds 360 deg"),
            });
        }
        // Validate embedded active_zone_local_m JSON payload.
        let active_zone_val = parse_canonical_json(cols[9])?;
        assert_json_value_oem_clean(&active_zone_val)?;

        let triangle_budget: u32 = cols[11].parse().map_err(|_| KitchenIrError::SchemaField {
            path: format!("equipment_dimensions.tsv:{row_num}.triangle_budget"),
            detail: format!("invalid u32 triangle_budget {:?}", cols[11]),
        })?;
        if triangle_budget == 0 {
            return Err(KitchenIrError::SchemaField {
                path: format!("equipment_dimensions.tsv:{row_num}.triangle_budget"),
                detail: "triangle_budget must be > 0".to_string(),
            });
        }
        if cols[12].trim().is_empty() {
            return Err(KitchenIrError::SchemaField {
                path: format!("equipment_dimensions.tsv:{row_num}.source_citation"),
                detail: "source_citation must be non-empty".to_string(),
            });
        }

        let spec = EquipmentDimensionSpec {
            archetype_id: archetype_id.clone(),
            category: cols[1].to_string(),
            display_name: cols[2].to_string(),
            width_m,
            depth_m,
            height_m,
            work_surface_m,
            door_hinge_offset_m,
            door_swing_deg,
            active_zone_local_json: cols[9].to_string(),
            utility_ports: cols[10].to_string(),
            triangle_budget,
            source_citation: cols[12].to_string(),
        };
        if out.insert(archetype_id.clone(), spec).is_some() {
            return Err(KitchenIrError::SchemaField {
                path: format!("equipment_dimensions.tsv:{row_num}.archetype_id"),
                detail: format!("duplicate archetype_id {archetype_id:?}"),
            });
        }
    }
    Ok(out)
}

/// Parse `assets/kitchens/specs/archetypes.tsv` into a deterministic map of the
/// 5 canonical commercial kitchen exemplars.
pub fn parse_archetypes_tsv(
    tsv: &str,
) -> Result<BTreeMap<String, KitchenArchetypeSpec>, KitchenIrError> {
    let mut lines = tsv.lines().filter(|l| !l.trim().is_empty());
    let Some(header) = lines.next() else {
        return Err(KitchenIrError::SchemaField {
            path: "archetypes.tsv".to_string(),
            detail: "missing TSV header row".to_string(),
        });
    };
    let expected_len = 22usize;
    let got_cols: Vec<&str> = header.split('\t').collect();
    if got_cols.len() != expected_len || got_cols[0] != "archetype_id" {
        return Err(KitchenIrError::SchemaField {
            path: "archetypes.tsv[0]".to_string(),
            detail: format!("unexpected header columns (len={})", got_cols.len()),
        });
    }

    let mut out = BTreeMap::new();
    for (row_idx, line) in lines.enumerate() {
        let row_num = row_idx + 2;
        if let Some(tok) = find_oem_brand_leak(line) {
            return Err(KitchenIrError::OemBrandLeak { token: tok });
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() != expected_len {
            return Err(KitchenIrError::SchemaField {
                path: format!("archetypes.tsv:{row_num}"),
                detail: format!("expected {expected_len} columns, found {}", cols.len()),
            });
        }
        let archetype_id = cols[0].to_string();
        if !is_valid_generic_archetype_id(&archetype_id) {
            return Err(KitchenIrError::SchemaField {
                path: format!("archetypes.tsv:{row_num}.archetype_id"),
                detail: format!("invalid archetype_id {archetype_id:?}"),
            });
        }
        let zones_val = parse_canonical_json(cols[19])?;
        assert_json_value_oem_clean(&zones_val)?;
        let max_scene_triangles: u32 =
            cols[20].parse().map_err(|_| KitchenIrError::SchemaField {
                path: format!("archetypes.tsv:{row_num}.max_scene_triangles"),
                detail: format!("invalid u32 {:?}", cols[20]),
            })?;
        if max_scene_triangles == 0 || max_scene_triangles > DEFAULT_MAX_SCENE_TRIANGLES {
            return Err(KitchenIrError::SchemaField {
                path: format!("archetypes.tsv:{row_num}.max_scene_triangles"),
                detail: format!(
                    "max_scene_triangles {max_scene_triangles} exceeds {DEFAULT_MAX_SCENE_TRIANGLES}"
                ),
            });
        }
        let spec = KitchenArchetypeSpec {
            archetype_id: archetype_id.clone(),
            display_name: cols[1].to_string(),
            width_m: parse_tsv_pos_f64(cols[2], row_num, "width_m")?,
            depth_m: parse_tsv_pos_f64(cols[3], row_num, "depth_m")?,
            ceiling_height_m: parse_tsv_pos_f64(cols[4], row_num, "ceiling_height_m")?,
            floor_area_m2: parse_tsv_pos_f64(cols[5], row_num, "floor_area_m2")?,
            hood_bottom_clearance_m: parse_tsv_pos_f64(
                cols[6],
                row_num,
                "hood_bottom_clearance_m",
            )?,
            min_aisle_clear_m: parse_tsv_pos_f64(cols[7], row_num, "min_aisle_clear_m")?,
            primary_corridor_m: parse_tsv_pos_f64(cols[8], row_num, "primary_corridor_m")?,
            door_leaf_width_m: parse_tsv_pos_f64(cols[9], row_num, "door_leaf_width_m")?,
            door_swing_clearance_m: parse_tsv_pos_f64(cols[10], row_num, "door_swing_clearance_m")?,
            max_scene_triangles,
            source_citation: cols[21].to_string(),
        };
        if out.insert(archetype_id.clone(), spec).is_some() {
            return Err(KitchenIrError::SchemaField {
                path: format!("archetypes.tsv:{row_num}.archetype_id"),
                detail: format!("duplicate archetype_id {archetype_id:?}"),
            });
        }
    }
    Ok(out)
}

/// Parse `assets/kitchens/specs/anthropometrics.tsv` into a deterministic map of
/// adult chef anthropometric cohorts (`P05_FEMALE`, `P50_ADULT`, `P95_MALE`).
pub fn parse_anthropometrics_tsv(
    tsv: &str,
) -> Result<BTreeMap<String, AnthropometricCohortSpec>, KitchenIrError> {
    let mut lines = tsv.lines().filter(|l| !l.trim().is_empty());
    let Some(header) = lines.next() else {
        return Err(KitchenIrError::SchemaField {
            path: "anthropometrics.tsv".to_string(),
            detail: "missing TSV header row".to_string(),
        });
    };
    let expected_len = 23usize;
    let got_cols: Vec<&str> = header.split('\t').collect();
    if got_cols.len() != expected_len || got_cols[0] != "percentile_id" {
        return Err(KitchenIrError::SchemaField {
            path: "anthropometrics.tsv[0]".to_string(),
            detail: format!("unexpected header columns (len={})", got_cols.len()),
        });
    }

    let mut out = BTreeMap::new();
    for (row_idx, line) in lines.enumerate() {
        let row_num = row_idx + 2;
        if let Some(tok) = find_oem_brand_leak(line) {
            return Err(KitchenIrError::OemBrandLeak { token: tok });
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() != expected_len {
            return Err(KitchenIrError::SchemaField {
                path: format!("anthropometrics.tsv:{row_num}"),
                detail: format!("expected {expected_len} columns, found {}", cols.len()),
            });
        }
        let rom_val = parse_canonical_json(cols[21])?;
        assert_json_value_oem_clean(&rom_val)?;
        let percentile_id = cols[0].to_string();
        let spec = AnthropometricCohortSpec {
            percentile_id: percentile_id.clone(),
            cohort_label: cols[1].to_string(),
            standing_height_m: parse_tsv_pos_f64(cols[2], row_num, "standing_height_m")?,
            eye_height_m: parse_tsv_pos_f64(cols[3], row_num, "eye_height_m")?,
            shoulder_height_m: parse_tsv_pos_f64(cols[4], row_num, "shoulder_height_m")?,
            elbow_height_m: parse_tsv_pos_f64(cols[5], row_num, "elbow_height_m")?,
            knuckle_height_m: parse_tsv_pos_f64(cols[6], row_num, "knuckle_height_m")?,
            hip_height_m: parse_tsv_pos_f64(cols[7], row_num, "hip_height_m")?,
            knee_height_m: parse_tsv_pos_f64(cols[8], row_num, "knee_height_m")?,
            ankle_height_m: parse_tsv_pos_f64(cols[9], row_num, "ankle_height_m")?,
            shoulder_breadth_m: parse_tsv_pos_f64(cols[10], row_num, "shoulder_breadth_m")?,
            chest_depth_m: parse_tsv_pos_f64(cols[11], row_num, "chest_depth_m")?,
            upper_arm_m: parse_tsv_pos_f64(cols[12], row_num, "upper_arm_m")?,
            forearm_m: parse_tsv_pos_f64(cols[13], row_num, "forearm_m")?,
            hand_length_m: parse_tsv_pos_f64(cols[14], row_num, "hand_length_m")?,
            forward_reach_m: parse_tsv_pos_f64(cols[15], row_num, "forward_reach_m")?,
            overhead_reach_m: parse_tsv_pos_f64(cols[16], row_num, "overhead_reach_m")?,
            shoe_length_m: parse_tsv_pos_f64(cols[17], row_num, "shoe_length_m")?,
            shoe_width_m: parse_tsv_pos_f64(cols[18], row_num, "shoe_width_m")?,
            shoe_sole_m: parse_tsv_pos_f64(cols[19], row_num, "shoe_sole_m")?,
            torso_capsule_radius_m: parse_tsv_pos_f64(cols[20], row_num, "torso_capsule_radius_m")?,
            joint_rom_deg_json: cols[21].to_string(),
            source_citation: cols[22].to_string(),
        };
        if out.insert(percentile_id.clone(), spec).is_some() {
            return Err(KitchenIrError::SchemaField {
                path: format!("anthropometrics.tsv:{row_num}.percentile_id"),
                detail: format!("duplicate percentile_id {percentile_id:?}"),
            });
        }
    }
    Ok(out)
}

fn parse_tsv_pos_f64(raw: &str, row: usize, field: &str) -> Result<f64, KitchenIrError> {
    let v = raw
        .parse::<f64>()
        .map_err(|_| KitchenIrError::SchemaField {
            path: format!("row:{row}.{field}"),
            detail: format!("invalid f64 {raw:?}"),
        })?;
    if !v.is_finite() || v <= 0.0 {
        return Err(KitchenIrError::SchemaField {
            path: format!("row:{row}.{field}"),
            detail: format!("expected positive finite number, got {v}"),
        });
    }
    Ok(v)
}

fn parse_tsv_nonneg_f64(raw: &str, row: usize, field: &str) -> Result<f64, KitchenIrError> {
    let v = raw
        .parse::<f64>()
        .map_err(|_| KitchenIrError::SchemaField {
            path: format!("row:{row}.{field}"),
            detail: format!("invalid f64 {raw:?}"),
        })?;
    if !v.is_finite() || v < 0.0 {
        return Err(KitchenIrError::SchemaField {
            path: format!("row:{row}.{field}"),
            detail: format!("expected non-negative finite number, got {v}"),
        });
    }
    Ok(v)
}

// ===========================================================================
// Zero-`serde` JSON Encode / Decode Helpers
// ===========================================================================

fn canonical_num(v: f64, path: &str) -> Result<JsonValue, KitchenIrError> {
    if !v.is_finite() {
        return Err(KitchenIrError::NonFiniteNumber {
            path: path.to_string(),
        });
    }
    Ok(JsonValue::Number(if v.to_bits() == (-0.0_f64).to_bits() {
        0.0
    } else {
        v
    }))
}

fn encode_vec3(v: [f64; 3], path: &str) -> Result<JsonValue, KitchenIrError> {
    Ok(JsonValue::Array(vec![
        canonical_num(v[0], &format!("{path}[0]"))?,
        canonical_num(v[1], &format!("{path}[1]"))?,
        canonical_num(v[2], &format!("{path}[2]"))?,
    ]))
}

fn encode_mat4(m: &[[f64; 4]; 4], path: &str) -> Result<JsonValue, KitchenIrError> {
    let mut rows = Vec::with_capacity(4);
    for (r, row) in m.iter().enumerate() {
        let mut cols = Vec::with_capacity(4);
        for (c, &val) in row.iter().enumerate() {
            cols.push(canonical_num(val, &format!("{path}[{r}][{c}]"))?);
        }
        rows.push(JsonValue::Array(cols));
    }
    Ok(JsonValue::Array(rows))
}

fn encode_aabb(aabb: Aabb3d, path: &str) -> Result<JsonValue, KitchenIrError> {
    let mut m = BTreeMap::new();
    m.insert(
        "min_m".to_string(),
        encode_vec3(aabb.min_m, &format!("{path}.min_m"))?,
    );
    m.insert(
        "max_m".to_string(),
        encode_vec3(aabb.max_m, &format!("{path}.max_m"))?,
    );
    Ok(JsonValue::Object(m))
}

fn encode_manifest(manifest: &Scene3dManifest) -> Result<JsonValue, KitchenIrError> {
    let mut root = BTreeMap::new();
    root.insert(
        "schema_id".to_string(),
        JsonValue::String(manifest.schema_id.clone()),
    );
    root.insert(
        "schema_version".to_string(),
        JsonValue::Number(f64::from(manifest.schema_version)),
    );
    root.insert(
        "scene_id".to_string(),
        JsonValue::String(manifest.scene_id.clone()),
    );
    root.insert(
        "archetype_id".to_string(),
        JsonValue::String(manifest.archetype_id.clone()),
    );
    root.insert(
        "glb_path".to_string(),
        JsonValue::String(manifest.glb_path.clone()),
    );
    root.insert(
        "glb_blake3_hex".to_string(),
        JsonValue::String(manifest.glb_blake3_hex.clone()),
    );
    if let Some(sha) = &manifest.glb_sha256_hex {
        root.insert("glb_sha256_hex".to_string(), JsonValue::String(sha.clone()));
    }
    root.insert(
        "triangle_count".to_string(),
        JsonValue::Number(f64::from(manifest.triangle_count)),
    );
    root.insert(
        "max_triangle_budget".to_string(),
        JsonValue::Number(f64::from(manifest.max_triangle_budget)),
    );

    let mut cc = BTreeMap::new();
    cc.insert(
        "source_frame".to_string(),
        JsonValue::String(manifest.coordinate_contract.source_frame.clone()),
    );
    cc.insert(
        "export_frame".to_string(),
        JsonValue::String(manifest.coordinate_contract.export_frame.clone()),
    );
    cc.insert(
        "blender_to_gltf_matrix".to_string(),
        encode_mat4(
            &manifest.coordinate_contract.blender_to_gltf_matrix,
            "$.coordinate_contract.blender_to_gltf_matrix",
        )?,
    );
    cc.insert(
        "gltf_to_blender_matrix".to_string(),
        encode_mat4(
            &manifest.coordinate_contract.gltf_to_blender_matrix,
            "$.coordinate_contract.gltf_to_blender_matrix",
        )?,
    );
    root.insert("coordinate_contract".to_string(), JsonValue::Object(cc));

    let mut rs = BTreeMap::new();
    rs.insert(
        "width_m".to_string(),
        canonical_num(manifest.room_shell.width_m, "$.room_shell.width_m")?,
    );
    rs.insert(
        "depth_m".to_string(),
        canonical_num(manifest.room_shell.depth_m, "$.room_shell.depth_m")?,
    );
    rs.insert(
        "ceiling_height_m".to_string(),
        canonical_num(
            manifest.room_shell.ceiling_height_m,
            "$.room_shell.ceiling_height_m",
        )?,
    );
    root.insert("room_shell".to_string(), JsonValue::Object(rs));

    let mut fixtures_arr = Vec::with_capacity(manifest.fixtures.len());
    for (i, fx) in manifest.fixtures.iter().enumerate() {
        let p = format!("$.fixtures[{i}]");
        let mut fm = BTreeMap::new();
        fm.insert(
            "fixture_id".to_string(),
            JsonValue::String(fx.fixture_id.clone()),
        );
        fm.insert(
            "archetype_id".to_string(),
            JsonValue::String(fx.archetype_id.clone()),
        );
        fm.insert(
            "gltf_node".to_string(),
            JsonValue::String(fx.gltf_node.clone()),
        );

        let mut pose_m = BTreeMap::new();
        pose_m.insert(
            "x_m".to_string(),
            canonical_num(fx.pose.x_m, &format!("{p}.pose.x_m"))?,
        );
        pose_m.insert(
            "y_m".to_string(),
            canonical_num(fx.pose.y_m, &format!("{p}.pose.y_m"))?,
        );
        pose_m.insert(
            "z_m".to_string(),
            canonical_num(fx.pose.z_m, &format!("{p}.pose.z_m"))?,
        );
        pose_m.insert(
            "yaw_rad".to_string(),
            canonical_num(fx.pose.yaw_rad, &format!("{p}.pose.yaw_rad"))?,
        );
        fm.insert("pose".to_string(), JsonValue::Object(pose_m));

        fm.insert(
            "local_extents_m".to_string(),
            encode_vec3(fx.local_extents_m, &format!("{p}.local_extents_m"))?,
        );
        fm.insert(
            "world_aabb_m".to_string(),
            encode_aabb(fx.world_aabb_m, &format!("{p}.world_aabb_m"))?,
        );

        let mut svs = Vec::with_capacity(fx.swept_volumes.len());
        for (si, sv) in fx.swept_volumes.iter().enumerate() {
            let sp = format!("{p}.swept_volumes[{si}]");
            let mut sm = BTreeMap::new();
            sm.insert(
                "volume_id".to_string(),
                JsonValue::String(sv.volume_id.clone()),
            );
            sm.insert(
                "kind".to_string(),
                JsonValue::String(sv.kind.as_str().to_string()),
            );
            sm.insert(
                "aabb_world_m".to_string(),
                encode_aabb(sv.aabb_world_m, &format!("{sp}.aabb_world_m"))?,
            );
            sm.insert(
                "clearance_required_m".to_string(),
                canonical_num(
                    sv.clearance_required_m,
                    &format!("{sp}.clearance_required_m"),
                )?,
            );
            svs.push(JsonValue::Object(sm));
        }
        fm.insert("swept_volumes".to_string(), JsonValue::Array(svs));

        let mut joints = Vec::with_capacity(fx.joints.len());
        for (ji, j) in fx.joints.iter().enumerate() {
            let jp = format!("{p}.joints[{ji}]");
            let mut jm = BTreeMap::new();
            jm.insert(
                "joint_id".to_string(),
                JsonValue::String(j.joint_id.clone()),
            );
            jm.insert(
                "node_name".to_string(),
                JsonValue::String(j.node_name.clone()),
            );
            jm.insert(
                "hinge_axis".to_string(),
                JsonValue::String(j.hinge_axis.as_str().to_string()),
            );
            jm.insert(
                "pivot_local_m".to_string(),
                encode_vec3(j.pivot_local_m, &format!("{jp}.pivot_local_m"))?,
            );
            jm.insert(
                "angle_min_rad".to_string(),
                canonical_num(j.angle_min_rad, &format!("{jp}.angle_min_rad"))?,
            );
            jm.insert(
                "angle_max_rad".to_string(),
                canonical_num(j.angle_max_rad, &format!("{jp}.angle_max_rad"))?,
            );
            jm.insert(
                "bound_signal".to_string(),
                JsonValue::String(j.bound_signal.clone()),
            );
            joints.push(JsonValue::Object(jm));
        }
        fm.insert("joints".to_string(), JsonValue::Array(joints));

        let mut sockets = Vec::with_capacity(fx.sockets.len());
        for (ki, s) in fx.sockets.iter().enumerate() {
            let kp = format!("{p}.sockets[{ki}]");
            let mut km = BTreeMap::new();
            km.insert(
                "socket_id".to_string(),
                JsonValue::String(s.socket_id.clone()),
            );
            km.insert(
                "kind".to_string(),
                JsonValue::String(s.kind.as_str().to_string()),
            );
            km.insert(
                "local_pos_m".to_string(),
                encode_vec3(s.local_pos_m, &format!("{kp}.local_pos_m"))?,
            );
            km.insert(
                "forward_dir".to_string(),
                encode_vec3(s.forward_dir, &format!("{kp}.forward_dir"))?,
            );
            sockets.push(JsonValue::Object(km));
        }
        fm.insert("sockets".to_string(), JsonValue::Array(sockets));

        let mut slots = Vec::with_capacity(fx.thermal_slots.len());
        for t in &fx.thermal_slots {
            let mut tm = BTreeMap::new();
            tm.insert("slot_id".to_string(), JsonValue::String(t.slot_id.clone()));
            tm.insert(
                "material_name".to_string(),
                JsonValue::String(t.material_name.clone()),
            );
            tm.insert(
                "bound_channel".to_string(),
                JsonValue::String(t.bound_channel.clone()),
            );
            slots.push(JsonValue::Object(tm));
        }
        fm.insert("thermal_slots".to_string(), JsonValue::Array(slots));
        fm.insert(
            "triangle_count".to_string(),
            JsonValue::Number(f64::from(fx.triangle_count)),
        );
        fixtures_arr.push(JsonValue::Object(fm));
    }
    root.insert("fixtures".to_string(), JsonValue::Array(fixtures_arr));
    Ok(JsonValue::Object(root))
}

fn as_object<'a>(
    val: &'a JsonValue,
    path: &str,
) -> Result<&'a BTreeMap<String, JsonValue>, KitchenIrError> {
    match val {
        JsonValue::Object(m) => Ok(m),
        _ => Err(KitchenIrError::SchemaField {
            path: path.to_string(),
            detail: "expected JSON object".to_string(),
        }),
    }
}

fn req_field<'a>(
    obj: &'a BTreeMap<String, JsonValue>,
    key: &str,
    path: &str,
) -> Result<&'a JsonValue, KitchenIrError> {
    obj.get(key).ok_or_else(|| KitchenIrError::SchemaField {
        path: format!("{path}.{key}"),
        detail: format!("missing required field {key:?}"),
    })
}

fn req_str(
    obj: &BTreeMap<String, JsonValue>,
    key: &str,
    path: &str,
) -> Result<String, KitchenIrError> {
    match req_field(obj, key, path)? {
        JsonValue::String(s) => Ok(s.clone()),
        _ => Err(KitchenIrError::SchemaField {
            path: format!("{path}.{key}"),
            detail: "expected JSON string".to_string(),
        }),
    }
}

fn opt_str(
    obj: &BTreeMap<String, JsonValue>,
    key: &str,
    path: &str,
) -> Result<Option<String>, KitchenIrError> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::String(s)) => Ok(Some(s.clone())),
        _ => Err(KitchenIrError::SchemaField {
            path: format!("{path}.{key}"),
            detail: "expected JSON string or null".to_string(),
        }),
    }
}

fn req_f64(
    obj: &BTreeMap<String, JsonValue>,
    key: &str,
    path: &str,
) -> Result<f64, KitchenIrError> {
    match req_field(obj, key, path)? {
        JsonValue::Number(v) if v.is_finite() => Ok(*v),
        JsonValue::Number(_) => Err(KitchenIrError::NonFiniteNumber {
            path: format!("{path}.{key}"),
        }),
        _ => Err(KitchenIrError::SchemaField {
            path: format!("{path}.{key}"),
            detail: "expected JSON number".to_string(),
        }),
    }
}

fn req_u32(
    obj: &BTreeMap<String, JsonValue>,
    key: &str,
    path: &str,
) -> Result<u32, KitchenIrError> {
    let v = req_f64(obj, key, path)?;
    if v < 0.0 || v > f64::from(u32::MAX) || f64::from(v as u32) != v {
        return Err(KitchenIrError::SchemaField {
            path: format!("{path}.{key}"),
            detail: format!("expected non-negative u32 integer, got {v}"),
        });
    }
    Ok(v as u32)
}

fn req_array<'a>(
    obj: &'a BTreeMap<String, JsonValue>,
    key: &str,
    path: &str,
) -> Result<&'a [JsonValue], KitchenIrError> {
    match req_field(obj, key, path)? {
        JsonValue::Array(items) => Ok(items.as_slice()),
        _ => Err(KitchenIrError::SchemaField {
            path: format!("{path}.{key}"),
            detail: "expected JSON array".to_string(),
        }),
    }
}

fn decode_vec3(val: &JsonValue, path: &str) -> Result<[f64; 3], KitchenIrError> {
    let JsonValue::Array(items) = val else {
        return Err(KitchenIrError::SchemaField {
            path: path.to_string(),
            detail: "expected 3-element JSON array".to_string(),
        });
    };
    if items.len() != 3 {
        return Err(KitchenIrError::SchemaField {
            path: path.to_string(),
            detail: format!("expected 3 elements, got {}", items.len()),
        });
    }
    let mut out = [0.0_f64; 3];
    for (i, item) in items.iter().enumerate() {
        match item {
            JsonValue::Number(v) if v.is_finite() => out[i] = *v,
            JsonValue::Number(_) => {
                return Err(KitchenIrError::NonFiniteNumber {
                    path: format!("{path}[{i}]"),
                });
            }
            _ => {
                return Err(KitchenIrError::SchemaField {
                    path: format!("{path}[{i}]"),
                    detail: "expected finite JSON number".to_string(),
                });
            }
        }
    }
    Ok(out)
}

fn decode_mat4(val: &JsonValue, path: &str) -> Result<[[f64; 4]; 4], KitchenIrError> {
    let JsonValue::Array(rows) = val else {
        return Err(KitchenIrError::SchemaField {
            path: path.to_string(),
            detail: "expected 4x4 JSON matrix".to_string(),
        });
    };
    if rows.len() != 4 {
        return Err(KitchenIrError::SchemaField {
            path: path.to_string(),
            detail: format!("expected 4 matrix rows, got {}", rows.len()),
        });
    }
    let mut out = [[0.0_f64; 4]; 4];
    for (r, row) in rows.iter().enumerate() {
        let JsonValue::Array(cols) = row else {
            return Err(KitchenIrError::SchemaField {
                path: format!("{path}[{r}]"),
                detail: "expected 4-element matrix row".to_string(),
            });
        };
        if cols.len() != 4 {
            return Err(KitchenIrError::SchemaField {
                path: format!("{path}[{r}]"),
                detail: format!("expected 4 columns, got {}", cols.len()),
            });
        }
        for (c, cell) in cols.iter().enumerate() {
            match cell {
                JsonValue::Number(v) if v.is_finite() => out[r][c] = *v,
                JsonValue::Number(_) => {
                    return Err(KitchenIrError::NonFiniteNumber {
                        path: format!("{path}[{r}][{c}]"),
                    });
                }
                _ => {
                    return Err(KitchenIrError::SchemaField {
                        path: format!("{path}[{r}][{c}]"),
                        detail: "expected finite JSON number".to_string(),
                    });
                }
            }
        }
    }
    Ok(out)
}

fn decode_aabb(val: &JsonValue, path: &str) -> Result<Aabb3d, KitchenIrError> {
    let obj = as_object(val, path)?;
    Ok(Aabb3d {
        min_m: decode_vec3(req_field(obj, "min_m", path)?, &format!("{path}.min_m"))?,
        max_m: decode_vec3(req_field(obj, "max_m", path)?, &format!("{path}.max_m"))?,
    })
}

fn decode_manifest(val: &JsonValue) -> Result<Scene3dManifest, KitchenIrError> {
    let root = as_object(val, "$")?;
    let schema_id = req_str(root, "schema_id", "$")?;
    let schema_version = req_u32(root, "schema_version", "$")?;
    if schema_version != SCENE3D_SCHEMA_VERSION {
        return Err(KitchenIrError::UnsupportedSchemaVersion {
            found: schema_version,
            expected: SCENE3D_SCHEMA_VERSION,
        });
    }

    let cc_obj = as_object(
        req_field(root, "coordinate_contract", "$")?,
        "$.coordinate_contract",
    )?;
    let coordinate_contract = CoordinateContract {
        source_frame: req_str(cc_obj, "source_frame", "$.coordinate_contract")?,
        export_frame: req_str(cc_obj, "export_frame", "$.coordinate_contract")?,
        blender_to_gltf_matrix: decode_mat4(
            req_field(cc_obj, "blender_to_gltf_matrix", "$.coordinate_contract")?,
            "$.coordinate_contract.blender_to_gltf_matrix",
        )?,
        gltf_to_blender_matrix: decode_mat4(
            req_field(cc_obj, "gltf_to_blender_matrix", "$.coordinate_contract")?,
            "$.coordinate_contract.gltf_to_blender_matrix",
        )?,
    };

    let rs_obj = as_object(req_field(root, "room_shell", "$")?, "$.room_shell")?;
    let room_shell = RoomShell3d {
        width_m: req_f64(rs_obj, "width_m", "$.room_shell")?,
        depth_m: req_f64(rs_obj, "depth_m", "$.room_shell")?,
        ceiling_height_m: req_f64(rs_obj, "ceiling_height_m", "$.room_shell")?,
    };

    let raw_fixtures = req_array(root, "fixtures", "$")?;
    let mut fixtures = Vec::with_capacity(raw_fixtures.len());
    for (i, item) in raw_fixtures.iter().enumerate() {
        let p = format!("$.fixtures[{i}]");
        let obj = as_object(item, &p)?;
        let pose_obj = as_object(req_field(obj, "pose", &p)?, &format!("{p}.pose"))?;
        let pose = Pose3d {
            x_m: req_f64(pose_obj, "x_m", &format!("{p}.pose"))?,
            y_m: req_f64(pose_obj, "y_m", &format!("{p}.pose"))?,
            z_m: req_f64(pose_obj, "z_m", &format!("{p}.pose"))?,
            yaw_rad: req_f64(pose_obj, "yaw_rad", &format!("{p}.pose"))?,
        };

        let mut swept_volumes = Vec::new();
        for (si, sv_val) in req_array(obj, "swept_volumes", &p)?.iter().enumerate() {
            let sp = format!("{p}.swept_volumes[{si}]");
            let sm = as_object(sv_val, &sp)?;
            let kind_s = req_str(sm, "kind", &sp)?;
            swept_volumes.push(SweptVolume3d {
                volume_id: req_str(sm, "volume_id", &sp)?,
                kind: SweptVolumeKind::parse(&kind_s, &format!("{sp}.kind"))?,
                aabb_world_m: decode_aabb(
                    req_field(sm, "aabb_world_m", &sp)?,
                    &format!("{sp}.aabb_world_m"),
                )?,
                clearance_required_m: req_f64(sm, "clearance_required_m", &sp)?,
            });
        }

        let mut joints = Vec::new();
        for (ji, j_val) in req_array(obj, "joints", &p)?.iter().enumerate() {
            let jp = format!("{p}.joints[{ji}]");
            let jm = as_object(j_val, &jp)?;
            let axis_s = req_str(jm, "hinge_axis", &jp)?;
            joints.push(ArticulationJoint3d {
                joint_id: req_str(jm, "joint_id", &jp)?,
                node_name: req_str(jm, "node_name", &jp)?,
                hinge_axis: JointAxis::parse(&axis_s, &format!("{jp}.hinge_axis"))?,
                pivot_local_m: decode_vec3(
                    req_field(jm, "pivot_local_m", &jp)?,
                    &format!("{jp}.pivot_local_m"),
                )?,
                angle_min_rad: req_f64(jm, "angle_min_rad", &jp)?,
                angle_max_rad: req_f64(jm, "angle_max_rad", &jp)?,
                bound_signal: req_str(jm, "bound_signal", &jp)?,
            });
        }

        let mut sockets = Vec::new();
        for (ki, s_val) in req_array(obj, "sockets", &p)?.iter().enumerate() {
            let kp = format!("{p}.sockets[{ki}]");
            let km = as_object(s_val, &kp)?;
            let kind_s = req_str(km, "kind", &kp)?;
            sockets.push(InteractionSocket3d {
                socket_id: req_str(km, "socket_id", &kp)?,
                kind: SocketKind::parse(&kind_s, &format!("{kp}.kind"))?,
                local_pos_m: decode_vec3(
                    req_field(km, "local_pos_m", &kp)?,
                    &format!("{kp}.local_pos_m"),
                )?,
                forward_dir: decode_vec3(
                    req_field(km, "forward_dir", &kp)?,
                    &format!("{kp}.forward_dir"),
                )?,
            });
        }

        let mut thermal_slots = Vec::new();
        for (ti, t_val) in req_array(obj, "thermal_slots", &p)?.iter().enumerate() {
            let tp = format!("{p}.thermal_slots[{ti}]");
            let tm = as_object(t_val, &tp)?;
            thermal_slots.push(ThermalMaterialSlot3d {
                slot_id: req_str(tm, "slot_id", &tp)?,
                material_name: req_str(tm, "material_name", &tp)?,
                bound_channel: req_str(tm, "bound_channel", &tp)?,
            });
        }

        fixtures.push(FixtureScene3d {
            fixture_id: req_str(obj, "fixture_id", &p)?,
            archetype_id: req_str(obj, "archetype_id", &p)?,
            gltf_node: req_str(obj, "gltf_node", &p)?,
            pose,
            local_extents_m: decode_vec3(
                req_field(obj, "local_extents_m", &p)?,
                &format!("{p}.local_extents_m"),
            )?,
            world_aabb_m: decode_aabb(
                req_field(obj, "world_aabb_m", &p)?,
                &format!("{p}.world_aabb_m"),
            )?,
            swept_volumes,
            joints,
            sockets,
            thermal_slots,
            triangle_count: req_u32(obj, "triangle_count", &p)?,
        });
    }

    Ok(Scene3dManifest {
        schema_id,
        schema_version,
        scene_id: req_str(root, "scene_id", "$")?,
        archetype_id: req_str(root, "archetype_id", "$")?,
        glb_path: req_str(root, "glb_path", "$")?,
        glb_blake3_hex: req_str(root, "glb_blake3_hex", "$")?,
        glb_sha256_hex: opt_str(root, "glb_sha256_hex", "$")?,
        triangle_count: req_u32(root, "triangle_count", "$")?,
        max_triangle_budget: req_u32(root, "max_triangle_budget", "$")?,
        coordinate_contract,
        room_shell,
        fixtures,
    })
}
