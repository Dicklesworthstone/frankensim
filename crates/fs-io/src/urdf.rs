#![forbid(unsafe_code)]
//! Quarantined pure-Rust URDF importer emitting neutral pure-data AST structs
//! ([`UrdfDocument`]) and an auditable [`RobotImportReceipt`].
//!
//! Layer: L2 (`MORPH`). Contains zero `L3` dependencies; lowering into
//! `fs-mbd::ArticulatedModel` lives in `fs-mbd-material::robot_import`.
//!
//! Conventions follow the ROS URDF specification and MuJoCo `xml_urdf.cc`:
//! - Angles are always in radians (even if `<mujoco><compiler/>` is present).
//! - `<origin rpy="r p y"/>` uses extrinsic `XYZ` Euler angles (`R = Rz(y) Ry(p) Rx(r)`).
//! - Box `size`, cylinder `(radius, length)`, and capsule `(radius, length)` are
//!   full extents in URDF and are recorded alongside their exact half-sizes.
//! - Visual geoms receive `contype = 0`, `conaffinity = 0`, `density = 0.0`
//!   (and may be omitted with `discard_visual = true`).
//! - Collision geoms receive `contype = 1`, `conaffinity = 1`.
//! - Meshes are deduplicated on canonical `(resolved_uri, scale_bits)`.
//! - Default-on `fuse_static = true` is carried into the AST for lowering.
//! - Strict parsing refuses unknown elements/attributes with `(line, col)`;
//!   opt-in [`ParseMode::LenientPreview`] records every [`UnsupportedElement`]
//!   inside [`RobotImportReceipt`] instead of silently dropping it.

use crate::VERSION;
use crate::asset_cache::{
    AssetPathError, resolve_asset_uri, strip_asset_path_validated, validate_asset_subdir,
};
use crate::xml::{XmlElement, XmlError, XmlLimits, XmlSpan, parse_xml_bytes_with_limits};
use core::fmt;
use fs_blake3::{ContentHash, hash_bytes};
use fs_evidence::ColorRank;
use fs_math::det;
use fs_qty::Dims;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

// ---------------------------------------------------------------------------
// Shared robot-import receipt & quarantine policy types (URDF & MJCF)
// ---------------------------------------------------------------------------

/// Source description format recorded in [`RobotImportReceipt`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImportFormat {
    /// Unified Robot Description Format (`.urdf`).
    Urdf,
    /// MuJoCo XML Model format (`.xml` / `.mjcf`).
    Mjcf,
}

impl ImportFormat {
    /// Stable lowercase identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Urdf => "urdf",
            Self::Mjcf => "mjcf",
        }
    }
}

/// Handling policy for unrecognized XML tags or attributes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ParseMode {
    /// Refuse any unrecognized tag or attribute with exact `(line, col)`.
    #[default]
    Strict,
    /// Admit unrecognized tags/attributes as explicit [`UnsupportedElement`]
    /// receipt records and mark the receipt authority [`ImportAuthority::PreviewLenient`].
    /// Nothing is ever silently dropped.
    LenientPreview,
}

/// Policy controlling geometric inertia inference (`<compiler inertiafromgeom="..."/>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InertiaFromGeom {
    /// Infer inertia from collision geoms only when `<inertial>` is missing or all-zero.
    #[default]
    Auto,
    /// Always infer inertia from collision geoms, ignoring `<inertial>`.
    True,
    /// Never infer inertia; refuse any non-welded body lacking a valid `<inertial>`.
    False,
}

/// Epistemic authority carried by a [`RobotImportReceipt`].
///
/// Downgrades are monotone: once an import enters [`Self::Estimated`] (for
/// instance after opt-in `BalanceToMean` inertia repair), it cannot be promoted
/// back to [`Self::SourceExact`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImportAuthority {
    /// Strictly parsed from source XML with no lossy fallback or inertia repair.
    SourceExact,
    /// Parsed in opt-in lenient preview mode with recorded unsupported entries.
    PreviewLenient,
    /// Downgraded to `Estimated` (e.g. opt-in `BalanceToMean` inertia repair).
    Estimated {
        /// Ordered, deduplicated human-auditable reasons for the downgrade.
        reasons: Vec<String>,
    },
}

impl ImportAuthority {
    /// Whether this authority has been downgraded to `Estimated`.
    #[must_use]
    pub const fn is_estimated(&self) -> bool {
        matches!(self, Self::Estimated { .. })
    }

    /// Map onto FrankenSim's three-color epistemic rank.
    ///
    /// External imports never mint `Verified` authority on their own.
    #[must_use]
    pub const fn color_rank(&self) -> ColorRank {
        match self {
            Self::SourceExact => ColorRank::Validated,
            Self::PreviewLenient | Self::Estimated { .. } => ColorRank::Estimated,
        }
    }

    /// Monotonically downgrade authority to [`Self::Estimated`] with an explicit reason.
    pub fn downgrade_to_estimated(&mut self, reason: impl Into<String>) {
        let msg = reason.into();
        match self {
            Self::Estimated { reasons } => {
                if !reasons.iter().any(|r| r == &msg) {
                    reasons.push(msg);
                }
            }
            Self::SourceExact => {
                *self = Self::Estimated { reasons: vec![msg] };
            }
            Self::PreviewLenient => {
                *self = Self::Estimated {
                    reasons: vec![
                        "lenient preview parse contains unsupported XML items".to_string(),
                        msg,
                    ],
                };
            }
        }
    }
}

/// One unrecognized tag or attribute recorded under [`ParseMode::LenientPreview`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnsupportedElement {
    /// Enclosing or offending XML tag name.
    pub element: String,
    /// Offending attribute name, or `None` when the tag itself is unsupported.
    pub attribute: Option<String>,
    /// 1-based source line.
    pub line: usize,
    /// 1-based source column.
    pub col: usize,
    /// Concise explanation.
    pub reason: String,
}

/// One asset reference validated at the quarantine boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedAssetRecord {
    /// Original URI or path attribute string.
    pub raw_uri: String,
    /// Normalized forward-slash relative path inside its root.
    pub normalized_relative: String,
    /// ROS package name when resolved from `package://`.
    pub package: Option<String>,
    /// Resolved output path.
    pub resolved_path: PathBuf,
    /// `true` only when `allow_unresolved_packages` accepted a missing package key.
    pub unresolved_package: bool,
}

/// Audit record for one fixed-joint child link folded into its parent via `fusestatic`.
#[derive(Debug, Clone, PartialEq)]
pub struct WeldedLinkRecord {
    /// Name of the eliminated fixed child link.
    pub link_name: String,
    /// Name of the surviving parent link into which its inertia was folded.
    pub parent_name: String,
    /// Name of the fixed joint connecting `link_name` to `parent_name`.
    pub joint_name: String,
    /// Exact mass contribution folded into `parent_name` `[kg]`.
    pub mass_kg: f64,
    /// Child center of mass expressed in `parent_name`'s frame `[m]`.
    pub com_in_parent_m: [f64; 3],
    /// Child centroidal inertia rotated into `parent_name`'s frame `[ixx, ixy, ixz, iyy, iyz, izz]` `[kg·m²]`.
    pub inertia_com_in_parent: [f64; 6],
}

/// Audit record for a body whose inertia was inferred from collision geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct InferredInertiaRecord {
    /// Link name receiving inferred inertia.
    pub link_name: String,
    /// Number of geoms combined.
    pub geom_count: usize,
    /// Inferred total mass `[kg]`.
    pub mass_kg: f64,
    /// Inferred center of mass in link frame `[m]`.
    pub com_m: [f64; 3],
}

/// Audit record for a body whose invalid inertia was repaired under explicit opt-in policy.
#[derive(Debug, Clone, PartialEq)]
pub struct RepairedInertiaRecord {
    /// Link name whose principal inertias were repaired.
    pub link_name: String,
    /// Original sorted principal moments `[I0, I1, I2]` `[kg·m²]`.
    pub original_principal: [f64; 3],
    /// Repaired sorted principal moments `[I0, I1, I2]` `[kg·m²]`.
    pub repaired_principal: [f64; 3],
    /// Machine-stable repair policy identifier (`"BalanceToMean"`).
    pub policy: &'static str,
}

/// Explicit SI dimensional binding for a parsed attribute (`fs-qty`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttributeDimensionRecord {
    /// XML element tag (e.g., `"joint"`, `"geom"`, `"actuator"`).
    pub element: String,
    /// XML attribute name (e.g., `"stiffness"`, `"solref"`).
    pub attribute: String,
    /// Contextual qualifier (e.g., joint name or `"rotational"` / `"translational"`).
    pub context: String,
    /// Per-component SI base dimension vectors `[m, kg, s, K, A, mol]`.
    pub dims: Vec<Dims>,
    /// Canonical SI unit strings matching `dims`.
    pub unit_strings: Vec<String>,
}

/// Complete provenance and quarantine receipt emitted by URDF/MJCF parsing and lowering.
#[derive(Debug, Clone, PartialEq)]
pub struct RobotImportReceipt {
    /// Declared input format (`Urdf` or `Mjcf`).
    pub format: ImportFormat,
    /// BLAKE3 32-byte digest of the exact raw input XML bytes.
    pub source_hash: ContentHash,
    /// Raw input length in bytes.
    pub source_bytes: usize,
    /// Model / robot name attribute.
    pub model_name: String,
    /// `fs-io` parser version stamp.
    pub parser_version: &'static str,
    /// Strict vs lenient preview parsing mode.
    pub parse_mode: ParseMode,
    /// Monotone epistemic authority (downgrades to `Estimated` on inertia repair).
    pub authority: ImportAuthority,
    /// Number of links/bodies parsed before welding.
    pub link_count: usize,
    /// Number of joints parsed before welding.
    pub joint_count: usize,
    /// Number of retained geoms (after optional `discard_visual`).
    pub geom_count: usize,
    /// Number of unique deduplicated mesh assets.
    pub mesh_asset_count: usize,
    /// Number of mesh geom references that reused an existing deduplicated mesh asset.
    pub deduplicated_mesh_refs: usize,
    /// Number of visual geoms discarded when `discard_visual = true`.
    pub discarded_visual_geoms: usize,
    /// Every asset path validated at the quarantine boundary.
    pub resolved_assets: Vec<ResolvedAssetRecord>,
    /// Every fixed-joint link welded by `fusestatic` (populated during lowering).
    pub welded_links: Vec<WeldedLinkRecord>,
    /// Every link whose inertia was inferred via `inertiafromgeom` (populated during lowering).
    pub inferred_inertias: Vec<InferredInertiaRecord>,
    /// Every link whose inertia was repaired under explicit opt-in policy.
    pub repaired_inertias: Vec<RepairedInertiaRecord>,
    /// Unrecognized tags/attributes recorded under [`ParseMode::LenientPreview`].
    pub unsupported_elements: Vec<UnsupportedElement>,
    /// Total lowered model mass `[kg]` (populated during lowering).
    pub total_mass_kg: Option<f64>,
    /// Sum of welded fixed-link masses folded into parent links `[kg]`.
    pub welded_mass_kg: f64,
    /// Explicit `fs-qty` SI dimension bindings for parsed numeric attributes.
    pub fs_qty_dimensions: Vec<AttributeDimensionRecord>,
}

impl RobotImportReceipt {
    /// Create a fresh receipt anchored to raw source bytes.
    #[must_use]
    pub fn new(
        format: ImportFormat,
        raw_bytes: &[u8],
        model_name: String,
        parse_mode: ParseMode,
    ) -> Self {
        Self {
            format,
            source_hash: hash_bytes(raw_bytes),
            source_bytes: raw_bytes.len(),
            model_name,
            parser_version: VERSION,
            parse_mode,
            authority: ImportAuthority::SourceExact,
            link_count: 0,
            joint_count: 0,
            geom_count: 0,
            mesh_asset_count: 0,
            deduplicated_mesh_refs: 0,
            discarded_visual_geoms: 0,
            resolved_assets: Vec::new(),
            welded_links: Vec::new(),
            inferred_inertias: Vec::new(),
            repaired_inertias: Vec::new(),
            unsupported_elements: Vec::new(),
            total_mass_kg: None,
            welded_mass_kg: 0.0,
            fs_qty_dimensions: Vec::new(),
        }
    }

    /// Record an unsupported tag/attribute (automatically downgrades `SourceExact` to `PreviewLenient`).
    pub fn record_unsupported(
        &mut self,
        element: impl Into<String>,
        attribute: Option<String>,
        span: XmlSpan,
        reason: impl Into<String>,
    ) {
        self.unsupported_elements.push(UnsupportedElement {
            element: element.into(),
            attribute,
            line: span.line,
            col: span.col,
            reason: reason.into(),
        });
        if self.authority == ImportAuthority::SourceExact {
            self.authority = ImportAuthority::PreviewLenient;
        }
    }
}

// ---------------------------------------------------------------------------
// URDF options & errors
// ---------------------------------------------------------------------------

/// Quarantine and parsing configuration for URDF files.
#[derive(Debug, Clone, PartialEq)]
pub struct UrdfParseOptions {
    /// Hardened XML parser resource limits.
    pub xml_limits: XmlLimits,
    /// Strict (default) vs lenient preview handling of unknown tags/attributes.
    pub parse_mode: ParseMode,
    /// Omit `<visual>` geoms from parsed links (overridden if `<mujoco><compiler discardvisual/>` is set).
    pub discard_visual: bool,
    /// Strip directory prefixes from mesh filenames after traversal validation.
    pub strip_path: bool,
    /// Default `fusestatic` hint stored on the document (default `true`).
    pub fuse_static: bool,
    /// Optional default mesh subdirectory (overridden by `<mujoco><compiler meshdir/>`).
    pub mesh_dir: Option<String>,
    /// Optional base directory prepended to relative asset paths.
    pub base_dir: Option<PathBuf>,
    /// Caller-supplied ROS `package://<pkg>/...` root mapping (no implicit env scan).
    pub package_roots: BTreeMap<String, PathBuf>,
    /// If `true`, record unresolved `package://` URIs without failing (traversal is STILL refused!).
    pub allow_unresolved_packages: bool,
}

impl Default for UrdfParseOptions {
    fn default() -> Self {
        Self {
            xml_limits: XmlLimits::default(),
            parse_mode: ParseMode::Strict,
            discard_visual: false,
            strip_path: false,
            fuse_static: true,
            mesh_dir: None,
            base_dir: None,
            package_roots: BTreeMap::new(),
            allow_unresolved_packages: false,
        }
    }
}

/// Structured refusal from quarantined URDF parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UrdfError {
    /// Underlying XML parsing or XXE/limit refusal.
    Xml(XmlError),
    /// Root tag was not `<robot>`.
    InvalidRoot {
        /// Found root tag name.
        found: String,
        /// Source span.
        at: XmlSpan,
    },
    /// Required attribute missing.
    MissingAttribute {
        /// Element tag.
        element: String,
        /// Missing attribute name.
        attribute: &'static str,
        /// Source span.
        at: XmlSpan,
    },
    /// Required child element missing.
    MissingElement {
        /// Parent element tag.
        parent: String,
        /// Missing child tag name.
        child: &'static str,
        /// Source span.
        at: XmlSpan,
    },
    /// Unrecognized element under [`ParseMode::Strict`].
    UnknownElement {
        /// Parent tag.
        parent: String,
        /// Offending child tag.
        element: String,
        /// Source span.
        at: XmlSpan,
    },
    /// Unrecognized attribute under [`ParseMode::Strict`].
    UnknownAttribute {
        /// Element tag.
        element: String,
        /// Offending attribute name.
        attribute: String,
        /// Source span.
        at: XmlSpan,
    },
    /// Invalid scalar, vector, enum, or physical domain value.
    InvalidValue {
        /// Element tag.
        element: String,
        /// Attribute name.
        attribute: String,
        /// Diagnosis.
        detail: String,
        /// Source span.
        at: XmlSpan,
    },
    /// Duplicate link, joint, or material identifier.
    DuplicateName {
        /// Entity category (`"link"` or `"joint"`).
        kind: &'static str,
        /// Repeated name.
        name: String,
        /// Source span.
        at: XmlSpan,
    },
    /// Kinematic tree topology error (missing link, multi-parent, self-loop, cycle).
    Topology {
        /// Human-readable description.
        detail: String,
        /// Source span.
        at: XmlSpan,
    },
    /// Asset path or `package://` URI failed quarantine checks.
    AssetPath {
        /// Element tag.
        element: String,
        /// Source span.
        at: XmlSpan,
        /// Path error cause.
        source: AssetPathError,
    },
}

impl From<XmlError> for UrdfError {
    fn from(err: XmlError) -> Self {
        Self::Xml(err)
    }
}

impl fmt::Display for UrdfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Xml(e) => write!(f, "URDF XML error: {e}"),
            Self::InvalidRoot { found, at } => {
                write!(f, "URDF root must be <robot>, found <{found}> at {at}")
            }
            Self::MissingAttribute {
                element,
                attribute,
                at,
            } => write!(
                f,
                "URDF <{element}> missing required attribute {attribute:?} at {at}"
            ),
            Self::MissingElement { parent, child, at } => {
                write!(f, "URDF <{parent}> missing required child <{child}> at {at}")
            }
            Self::UnknownElement {
                parent,
                element,
                at,
            } => write!(
                f,
                "URDF unknown element <{element}> inside <{parent}> at {at}"
            ),
            Self::UnknownAttribute {
                element,
                attribute,
                at,
            } => write!(
                f,
                "URDF unknown attribute {attribute:?} on <{element}> at {at}"
            ),
            Self::InvalidValue {
                element,
                attribute,
                detail,
                at,
            } => write!(
                f,
                "URDF invalid {attribute:?} on <{element}> at {at}: {detail}"
            ),
            Self::DuplicateName { kind, name, at } => {
                write!(f, "URDF duplicate {kind} name {name:?} at {at}")
            }
            Self::Topology { detail, at } => {
                write!(f, "URDF topology error at {at}: {detail}")
            }
            Self::AssetPath {
                element,
                at,
                source,
            } => write!(f, "URDF unsafe asset path on <{element}> at {at}: {source}"),
        }
    }
}

impl std::error::Error for UrdfError {}

// ---------------------------------------------------------------------------
// URDF neutral pure-data AST
// ---------------------------------------------------------------------------

/// URDF rigid origin (`xyz` in metres, `rpy` extrinsic `XYZ` Euler in radians).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UrdfOrigin {
    /// Translation `[x, y, z]` `[m]`.
    pub xyz: [f64; 3],
    /// Extrinsic `XYZ` roll-pitch-yaw angles `[roll, pitch, yaw]` `[rad]`.
    pub rpy: [f64; 3],
}

impl Default for UrdfOrigin {
    fn default() -> Self {
        Self {
            xyz: [0.0, 0.0, 0.0],
            rpy: [0.0, 0.0, 0.0],
        }
    }
}

impl UrdfOrigin {
    /// Row-major 3×3 rotation matrix `Rz(yaw) * Ry(pitch) * Rx(roll)`.
    #[must_use]
    pub fn rotation_matrix(self) -> [f64; 9] {
        rpy_to_matrix_extrinsic_xyz(self.rpy)
    }

    /// Canonical unit quaternion `[w, x, y, z]` (`w >= 0`) for extrinsic `XYZ` `rpy`.
    #[must_use]
    pub fn quaternion_wxyz(self) -> [f64; 4] {
        rpy_to_quat_extrinsic_xyz(self.rpy)
    }
}

/// Convert extrinsic `XYZ` Euler angles `[roll, pitch, yaw]` (radians) into a
/// deterministic row-major 3×3 rotation matrix `R = Rz(yaw) * Ry(pitch) * Rx(roll)`.
#[must_use]
pub fn rpy_to_matrix_extrinsic_xyz(rpy: [f64; 3]) -> [f64; 9] {
    let (sr, cr) = (det::sin(rpy[0]), det::cos(rpy[0]));
    let (sp, cp) = (det::sin(rpy[1]), det::cos(rpy[1]));
    let (sy, cy) = (det::sin(rpy[2]), det::cos(rpy[2]));
    [
        cy * cp,
        cy * sp * sr - sy * cr,
        cy * sp * cr + sy * sr,
        sy * cp,
        sy * sp * sr + cy * cr,
        sy * sp * cr - cy * sr,
        -sp,
        cp * sr,
        cp * cr,
    ]
}

/// Convert extrinsic `XYZ` Euler angles `[roll, pitch, yaw]` (radians) into a
/// canonical unit quaternion `[w, x, y, z]` with `w >= 0`.
#[must_use]
pub fn rpy_to_quat_extrinsic_xyz(rpy: [f64; 3]) -> [f64; 4] {
    let (sr, cr) = (det::sin(0.5 * rpy[0]), det::cos(0.5 * rpy[0]));
    let (sp, cp) = (det::sin(0.5 * rpy[1]), det::cos(0.5 * rpy[1]));
    let (sy, cy) = (det::sin(0.5 * rpy[2]), det::cos(0.5 * rpy[2]));
    canonical_quat_wxyz([
        cy * cp * cr + sy * sp * sr,
        cy * cp * sr - sy * sp * cr,
        cy * sp * cr + sy * cp * sr,
        sy * cp * cr - cy * sp * sr,
    ])
}

pub(crate) fn canonical_quat_wxyz(raw: [f64; 4]) -> [f64; 4] {
    let norm_sq = raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2] + raw[3] * raw[3];
    let inv = if norm_sq > 0.0 && norm_sq.is_finite() {
        1.0 / det::sqrt(norm_sq)
    } else {
        return [1.0, 0.0, 0.0, 0.0];
    };
    let mut q = [raw[0] * inv, raw[1] * inv, raw[2] * inv, raw[3] * inv];
    let mut flip = false;
    for c in q {
        if c > 0.0 {
            break;
        }
        if c < 0.0 {
            flip = true;
            break;
        }
    }
    for c in &mut q {
        if flip {
            *c = -*c;
        }
        if *c == 0.0 {
            *c = 0.0;
        }
    }
    q
}

/// Embedded `<mujoco><compiler .../></mujoco>` directives parsed from a URDF.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct UrdfCompiler {
    /// Explicit `fusestatic` override.
    pub fuse_static: Option<bool>,
    /// Explicit `balanceinertia` hint (NOTE: lowering STILL refuses bad inertia unless caller opts in!).
    pub balance_inertia: Option<bool>,
    /// Explicit `discardvisual` override.
    pub discard_visual: Option<bool>,
    /// Validated `meshdir` relative subdirectory.
    pub mesh_dir: Option<String>,
    /// Validated `texturedir` relative subdirectory.
    pub texture_dir: Option<String>,
    /// Validated `assetdir` fallback relative subdirectory.
    pub asset_dir: Option<String>,
    /// Explicit `strippath` override.
    pub strip_path: Option<bool>,
    /// Explicit `autolimits` override.
    pub auto_limits: Option<bool>,
    /// Explicit `inertiafromgeom` override.
    pub inertia_from_geom: Option<InertiaFromGeom>,
    /// Optional `boundmass` lower floor hint `[kg]`.
    pub bound_mass: Option<f64>,
    /// Optional `boundinertia` lower floor hint `[kg·m²]`.
    pub bound_inertia: Option<f64>,
    /// Optional `eulerseq` string (URDF origins always remain extrinsic `XYZ`).
    pub euler_seq: Option<String>,
    /// Optional `exactmeshinertia` toggle.
    pub exact_mesh_inertia: Option<bool>,
}

/// Optional named `<material>` entry.
#[derive(Debug, Clone, PartialEq)]
pub struct UrdfMaterial {
    /// Material name.
    pub name: String,
    /// Optional RGBA color `[r, g, b, a]`.
    pub rgba: Option<[f64; 4]>,
    /// Optional validated texture path.
    pub texture_path: Option<PathBuf>,
}

/// Deduplicated mesh asset entry keyed by canonical `(uri, scale_bits)`.
#[derive(Debug, Clone, PartialEq)]
pub struct UrdfMeshAsset {
    /// Zero-based stable asset index.
    pub id: usize,
    /// Deterministic unique asset name derived from file stem.
    pub name: String,
    /// Raw `filename` attribute text from URDF.
    pub raw_filename: String,
    /// Normalized canonical relative path (or `package://pkg/rel`).
    pub canonical_key: String,
    /// Resolved path inside caller-supplied root.
    pub resolved_path: PathBuf,
    /// Mesh scaling `[sx, sy, sz]` (nonzero finite; negative product triggers winding flip).
    pub scale: [f64; 3],
}

/// Role of a URDF link geometry element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UrdfGeomRole {
    /// `<visual>` (`contype = 0, conaffinity = 0, density = 0.0`).
    Visual,
    /// `<collision>` (`contype = 1, conaffinity = 1`).
    Collision,
}

/// Parsed URDF geometric shape carrying both URDF full extents and MuJoCo-style half-sizes.
#[derive(Debug, Clone, PartialEq)]
pub enum UrdfGeometry {
    /// Axis-aligned box (`size="x y z"` in URDF = full side lengths `[m]`).
    Box {
        /// Full side lengths `[x, y, z]` `[m]`.
        full_size_m: [f64; 3],
        /// Half extents `[x/2, y/2, z/2]` `[m]`.
        half_size_m: [f64; 3],
    },
    /// Right circular cylinder along local `z`.
    Cylinder {
        /// Radius `[m]`.
        radius_m: f64,
        /// Full length `[m]`.
        length_m: f64,
        /// Half length `length / 2` `[m]`.
        half_length_m: f64,
    },
    /// Capsule (cylinder + hemispherical end-caps) along local `z`.
    Capsule {
        /// Radius `[m]`.
        radius_m: f64,
        /// Full cylindrical length `[m]`.
        length_m: f64,
        /// Half cylindrical length `length / 2` `[m]`.
        half_length_m: f64,
    },
    /// Sphere.
    Sphere {
        /// Radius `[m]`.
        radius_m: f64,
    },
    /// Reference into [`UrdfDocument::meshes`].
    Mesh {
        /// Index into `UrdfDocument::meshes`.
        mesh_id: usize,
        /// Raw `filename` attribute.
        raw_filename: String,
        /// Validated resolved path.
        resolved_path: PathBuf,
        /// Nonzero scale `[sx, sy, sz]`.
        scale: [f64; 3],
    },
}

/// One `<visual>` or `<collision>` element on a [`UrdfLink`].
#[derive(Debug, Clone, PartialEq)]
pub struct UrdfGeom {
    /// Optional geom name.
    pub name: Option<String>,
    /// Visual vs collision role.
    pub role: UrdfGeomRole,
    /// Pose relative to the owning link frame.
    pub origin: UrdfOrigin,
    /// Shape primitive or deduplicated mesh reference.
    pub geometry: UrdfGeometry,
    /// Optional material reference name.
    pub material_name: Option<String>,
    /// Resolved RGBA color if specified or inherited from material table / prior visual.
    pub rgba: Option<[f64; 4]>,
    /// Collision bitmask (`0` for visual, `1` for collision).
    pub contype: u32,
    /// Collision affinity bitmask (`0` for visual, `1` for collision).
    pub conaffinity: u32,
    /// Explicit density override (`Some(0.0)` for visual, `None` for collision).
    pub density_kg_m3: Option<f64>,
}

/// Parsed `<inertial>` block on a [`UrdfLink`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UrdfInertial {
    /// Pose of the inertial frame relative to the link origin.
    pub origin: UrdfOrigin,
    /// Mass `[kg]` (`>= 0.0`, finite).
    pub mass_kg: f64,
    /// Upper triangle `[ixx, ixy, ixz, iyy, iyz, izz]` in the inertial frame `[kg·m²]`.
    pub inertia_upper: [f64; 6],
    /// `true` when all six inertia entries are identically `0.0` (undefined in URDF).
    pub is_all_zero_inertia: bool,
}

/// One parsed `<link>`.
#[derive(Debug, Clone, PartialEq)]
pub struct UrdfLink {
    /// Unique link name.
    pub name: String,
    /// Optional explicit inertial specification.
    pub inertial: Option<UrdfInertial>,
    /// Retained visual geoms (empty when `discard_visual = true`).
    pub visuals: Vec<UrdfGeom>,
    /// Collision geoms.
    pub collisions: Vec<UrdfGeom>,
}

/// All seven supported URDF joint categories (matching MuJoCo `xml_urdf.cc`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UrdfJointType {
    /// Zero-DoF rigid attachment (`0 qpos, 0 qvel`).
    Fixed,
    /// Bounded 1-DoF hinge joint (`rad`).
    Revolute,
    /// Unbounded 1-DoF hinge joint (`rad`).
    Continuous,
    /// 1-DoF translational slide joint (`m`).
    Prismatic,
    /// 6-DoF floating joint (`Free`).
    Floating,
    /// 3-DoF spherical joint (`Ball`, Bullet/MuJoCo extension).
    Spherical,
    /// 3-DoF planar joint (`Prismatic(X) + Prismatic(Y) + Revolute(Z)`).
    Planar,
}

/// Parsed `<limit>` block on a URDF joint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UrdfJointLimit {
    /// Optional lower position limit (`[rad]` or `[m]`).
    pub lower: Option<f64>,
    /// Optional upper position limit (`[rad]` or `[m]`).
    pub upper: Option<f64>,
    /// Optional maximum effort (`[N·m]` or `[N]`).
    pub effort: Option<f64>,
    /// Optional maximum speed (`[rad/s]` or `[m/s]`).
    pub velocity: Option<f64>,
}

/// Parsed `<dynamics>` block on a URDF joint.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct UrdfJointDynamics {
    /// Viscous damping coefficient (`>= 0`).
    pub damping: f64,
    /// Dry static/Coulomb friction loss (`>= 0`).
    pub friction: f64,
}

/// Parsed `<mimic>` coupling: `q_follower = offset + multiplier * q_driver`.
#[derive(Debug, Clone, PartialEq)]
pub struct UrdfMimic {
    /// Independent (driver) joint name.
    pub joint: String,
    /// Linear slope coefficient `c1` (default `1.0`).
    pub multiplier: f64,
    /// Constant offset `c0` (default `0.0`).
    pub offset: f64,
}

/// Optional `<safety_controller>` metadata preserved verbatim.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct UrdfSafetyController {
    /// Soft lower limit.
    pub soft_lower_limit: Option<f64>,
    /// Soft upper limit.
    pub soft_upper_limit: Option<f64>,
    /// Position gain.
    pub k_position: Option<f64>,
    /// Velocity gain.
    pub k_velocity: Option<f64>,
}

/// Optional `<calibration>` metadata preserved verbatim.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct UrdfCalibration {
    /// Rising edge reference position.
    pub rising: Option<f64>,
    /// Falling edge reference position.
    pub falling: Option<f64>,
}

/// One parsed `<joint>`.
#[derive(Debug, Clone, PartialEq)]
pub struct UrdfJoint {
    /// Unique joint name.
    pub name: String,
    /// Joint category.
    pub joint_type: UrdfJointType,
    /// Parent link name.
    pub parent: String,
    /// Child link name.
    pub child: String,
    /// Parent-from-child zero-configuration pose.
    pub origin: UrdfOrigin,
    /// Joint axis expressed in child frame (URDF default `[1, 0, 0]`).
    pub axis: [f64; 3],
    /// Optional `<limit>` element.
    pub limit: Option<UrdfJointLimit>,
    /// Joint `<dynamics>` parameters.
    pub dynamics: UrdfJointDynamics,
    /// Optional `<mimic>` element (lowers to `JointPoly` equality).
    pub mimic: Option<UrdfMimic>,
    /// Optional `<safety_controller>`.
    pub safety_controller: Option<UrdfSafetyController>,
    /// Optional `<calibration>`.
    pub calibration: Option<UrdfCalibration>,
}

/// Neutral pure-data URDF AST emitted by `fs-io` with its provenance receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct UrdfDocument {
    /// Robot name from `<robot name="...">`.
    pub name: String,
    /// Effective `fusestatic` flag (default `true`).
    pub fuse_static: bool,
    /// Effective `discardvisual` flag.
    pub discard_visual: bool,
    /// Effective `inertiafromgeom` policy (default `Auto`).
    pub inertia_from_geom: InertiaFromGeom,
    /// Embedded `<mujoco><compiler/>` block if present.
    pub compiler: UrdfCompiler,
    /// Optional `<mujoco><option/>` raw attributes preserved deterministically.
    pub mujoco_option_attrs: BTreeMap<String, String>,
    /// Named material table (`name -> UrdfMaterial`).
    pub materials: BTreeMap<String, UrdfMaterial>,
    /// Deduplicated mesh assets referenced by `UrdfGeometry::Mesh::mesh_id`.
    pub meshes: Vec<UrdfMeshAsset>,
    /// Links in source order.
    pub links: Vec<UrdfLink>,
    /// Joints in source order.
    pub joints: Vec<UrdfJoint>,
    /// Root link names (links with no parent joint) in source order.
    pub root_links: Vec<String>,
    /// Validated root-first topological link order.
    pub topological_order: Vec<String>,
    /// Quarantine and provenance receipt.
    pub receipt: RobotImportReceipt,
}

/// Parse a URDF XML string using [`UrdfParseOptions::default`].
pub fn parse_urdf_str(xml: &str) -> Result<UrdfDocument, UrdfError> {
    parse_urdf_bytes(xml.as_bytes(), &UrdfParseOptions::default())
}

/// Parse a URDF XML string with explicit [`UrdfParseOptions`].
pub fn parse_urdf_str_with_options(
    xml: &str,
    options: &UrdfParseOptions,
) -> Result<UrdfDocument, UrdfError> {
    parse_urdf_bytes(xml.as_bytes(), options)
}

/// Parse raw URDF XML bytes under quarantine with explicit [`UrdfParseOptions`].
#[allow(clippy::too_many_lines)]
pub fn parse_urdf_bytes(
    bytes: &[u8],
    options: &UrdfParseOptions,
) -> Result<UrdfDocument, UrdfError> {
    let xml_doc = parse_xml_bytes_with_limits(bytes, options.xml_limits)?;
    let root = &xml_doc.root;
    if root.name != "robot" {
        return Err(UrdfError::InvalidRoot {
            found: root.name.clone(),
            at: root.span,
        });
    }
    let robot_name = require_attr(root, "name")?.to_string();
    let mut receipt = RobotImportReceipt::new(
        ImportFormat::Urdf,
        bytes,
        robot_name.clone(),
        options.parse_mode,
    );

    check_allowed_attrs(
        root,
        &["name", "version", "xmlns:xacro"],
        options.parse_mode,
        &mut receipt,
    )?;

    // Pass 1: parse optional <mujoco> block first so compiler directives apply to meshes & visuals.
    let mut compiler = UrdfCompiler::default();
    let mut mujoco_option_attrs = BTreeMap::new();
    for child in &root.children {
        if child.name == "mujoco" {
            check_allowed_attrs(child, &[], options.parse_mode, &mut receipt)?;
            for sub in &child.children {
                match sub.name.as_str() {
                    "compiler" => {
                        parse_urdf_compiler(sub, &mut compiler, options.parse_mode, &mut receipt)?;
                    }
                    "option" => {
                        for attr in &sub.attributes {
                            mujoco_option_attrs.insert(attr.name.clone(), attr.value.clone());
                        }
                    }
                    "size" => {
                        check_allowed_attrs(
                            sub,
                            &[
                                "memory",
                                "njmax",
                                "nconmax",
                                "nstack",
                                "nuserdata",
                                "nkey",
                                "nuser_body",
                                "nuser_jnt",
                                "nuser_geom",
                                "nuser_site",
                                "nuser_cam",
                                "nuser_tendon",
                                "nuser_actuator",
                                "nuser_sensor",
                            ],
                            options.parse_mode,
                            &mut receipt,
                        )?;
                    }
                    _ => handle_unknown_element(
                        "mujoco",
                        sub,
                        options.parse_mode,
                        &mut receipt,
                        "unsupported child inside URDF <mujoco>",
                    )?,
                }
            }
        }
    }

    let effective_discard_visual = compiler.discard_visual.unwrap_or(options.discard_visual);
    let effective_strip_path = compiler.strip_path.unwrap_or(options.strip_path);
    let effective_fuse_static = compiler.fuse_static.unwrap_or(options.fuse_static);
    let effective_inertia_from_geom = compiler.inertia_from_geom.unwrap_or_default();
    let effective_mesh_dir = compiler
        .mesh_dir
        .clone()
        .or_else(|| compiler.asset_dir.clone())
        .or_else(|| options.mesh_dir.clone());
    let effective_tex_dir = compiler
        .texture_dir
        .clone()
        .or_else(|| compiler.asset_dir.clone());

    if let Some(ref md) = effective_mesh_dir {
        let _ = validate_asset_subdir(md).map_err(|source| UrdfError::AssetPath {
            element: "compiler".to_string(),
            at: root.span,
            source,
        })?;
    }

    // Pass 2: collect top-level <material> declarations.
    let mut materials: BTreeMap<String, UrdfMaterial> = BTreeMap::new();
    for child in &root.children {
        if child.name == "material" {
            let mat = parse_material(
                child,
                options,
                effective_tex_dir.as_deref(),
                effective_strip_path,
                &mut receipt,
            )?;
            materials.entry(mat.name.clone()).or_insert(mat);
        }
    }

    // Also harvest inline named <material><color .../></material> inside links (matching xml_urdf.cc).
    for child in &root.children {
        if child.name == "link" {
            for sub in &child.children {
                if sub.name == "visual"
                    && let Some(mat_el) = sub.first_child("material")
                    && let Some(mname) = mat_el.attr("name")
                    && !materials.contains_key(mname)
                    && mat_el.first_child("color").is_some()
                {
                    let mat = parse_material(
                        mat_el,
                        options,
                        effective_tex_dir.as_deref(),
                        effective_strip_path,
                        &mut receipt,
                    )?;
                    materials.insert(mat.name.clone(), mat);
                }
            }
        }
    }

    // Pass 3: parse <link> and <joint> elements and reject unknown root children.
    let mut links: Vec<UrdfLink> = Vec::new();
    let mut link_names: BTreeSet<String> = BTreeSet::new();
    let mut joints: Vec<UrdfJoint> = Vec::new();
    let mut joint_names: BTreeSet<String> = BTreeSet::new();
    let mut meshes: Vec<UrdfMeshAsset> = Vec::new();
    let mut mesh_dedup: BTreeMap<(String, [u64; 3]), usize> = BTreeMap::new();
    let mut mesh_name_set: BTreeSet<String> = BTreeSet::new();

    for child in &root.children {
        match child.name.as_str() {
            "mujoco" | "material" => {}
            "link" => {
                let link = parse_link(
                    child,
                    options,
                    effective_discard_visual,
                    effective_strip_path,
                    effective_mesh_dir.as_deref(),
                    effective_tex_dir.as_deref(),
                    &materials,
                    &mut meshes,
                    &mut mesh_dedup,
                    &mut mesh_name_set,
                    &mut receipt,
                )?;
                if !link_names.insert(link.name.clone()) {
                    return Err(UrdfError::DuplicateName {
                        kind: "link",
                        name: link.name,
                        at: child.span,
                    });
                }
                links.push(link);
            }
            "joint" => {
                let joint = parse_joint(child, options.parse_mode, &mut receipt)?;
                if !joint_names.insert(joint.name.clone()) {
                    return Err(UrdfError::DuplicateName {
                        kind: "joint",
                        name: joint.name,
                        at: child.span,
                    });
                }
                joints.push(joint);
            }
            _ => handle_unknown_element(
                "robot",
                child,
                options.parse_mode,
                &mut receipt,
                "unsupported top-level URDF element",
            )?,
        }
    }

    if links.is_empty() {
        return Err(UrdfError::Topology {
            detail: "URDF robot contains zero <link> elements".to_string(),
            at: root.span,
        });
    }

    // Validate tree topology: parent/child existence, single parent, no self-loop, no cycles.
    let mut parent_of: BTreeMap<String, String> = BTreeMap::new();
    let mut children_of: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for joint in &joints {
        if !link_names.contains(&joint.parent) {
            return Err(UrdfError::Topology {
                detail: format!(
                    "joint {:?} references unknown parent link {:?}",
                    joint.name, joint.parent
                ),
                at: root.span,
            });
        }
        if !link_names.contains(&joint.child) {
            return Err(UrdfError::Topology {
                detail: format!(
                    "joint {:?} references unknown child link {:?}",
                    joint.name, joint.child
                ),
                at: root.span,
            });
        }
        if joint.parent == joint.child {
            return Err(UrdfError::Topology {
                detail: format!(
                    "joint {:?} attaches link {:?} to itself",
                    joint.name, joint.parent
                ),
                at: root.span,
            });
        }
        if let Some(prev) = parent_of.insert(joint.child.clone(), joint.parent.clone()) {
            return Err(UrdfError::Topology {
                detail: format!(
                    "link {:?} has multiple parents ({:?} and {:?})",
                    joint.child, prev, joint.parent
                ),
                at: root.span,
            });
        }
        children_of
            .entry(joint.parent.clone())
            .or_default()
            .push(joint.child.clone());
    }

    // Validate <mimic> driver references.
    for joint in &joints {
        if let Some(ref mimic) = joint.mimic {
            if mimic.joint == joint.name {
                return Err(UrdfError::Topology {
                    detail: format!("joint {:?} cannot mimic itself", joint.name),
                    at: root.span,
                });
            }
            if !joint_names.contains(&mimic.joint) {
                return Err(UrdfError::Topology {
                    detail: format!(
                        "joint {:?} mimics unknown joint {:?}",
                        joint.name, mimic.joint
                    ),
                    at: root.span,
                });
            }
        }
    }

    let root_links: Vec<String> = links
        .iter()
        .filter(|l| !parent_of.contains_key(&l.name))
        .map(|l| l.name.clone())
        .collect();

    // Deterministic DFS topological order preserving source declaration order.
    let mut topological_order = Vec::with_capacity(links.len());
    let mut stack: Vec<String> = root_links.iter().rev().cloned().collect();
    while let Some(name) = stack.pop() {
        topological_order.push(name.clone());
        if let Some(kids) = children_of.get(&name) {
            for kid in kids.iter().rev() {
                stack.push(kid.clone());
            }
        }
    }
    if topological_order.len() != links.len() {
        return Err(UrdfError::Topology {
            detail: "URDF kinematic graph contains a cycle".to_string(),
            at: root.span,
        });
    }

    receipt.link_count = links.len();
    receipt.joint_count = joints.len();
    receipt.geom_count = links
        .iter()
        .map(|l| l.visuals.len() + l.collisions.len())
        .sum();
    receipt.mesh_asset_count = meshes.len();

    Ok(UrdfDocument {
        name: robot_name,
        fuse_static: effective_fuse_static,
        discard_visual: effective_discard_visual,
        inertia_from_geom: effective_inertia_from_geom,
        compiler,
        mujoco_option_attrs,
        materials,
        meshes,
        links,
        joints,
        root_links,
        topological_order,
        receipt,
    })
}

fn parse_urdf_compiler(
    el: &XmlElement,
    compiler: &mut UrdfCompiler,
    mode: ParseMode,
    receipt: &mut RobotImportReceipt,
) -> Result<(), UrdfError> {
    const ALLOWED: &[&str] = &[
        "fusestatic",
        "balanceinertia",
        "discardvisual",
        "meshdir",
        "texturedir",
        "assetdir",
        "strippath",
        "autolimits",
        "inertiafromgeom",
        "boundmass",
        "boundinertia",
        "angle",
        "eulerseq",
        "exactmeshinertia",
        "usethread",
        "settotalmass",
        "inertiagrouprange",
        "convexhull",
        "coordinate",
    ];
    check_allowed_attrs(el, ALLOWED, mode, receipt)?;
    if let Some(v) = el.attr("fusestatic") {
        compiler.fuse_static = Some(parse_bool_attr(el, "fusestatic", v)?);
    }
    if let Some(v) = el.attr("balanceinertia") {
        compiler.balance_inertia = Some(parse_bool_attr(el, "balanceinertia", v)?);
    }
    if let Some(v) = el.attr("discardvisual") {
        compiler.discard_visual = Some(parse_bool_attr(el, "discardvisual", v)?);
    }
    if let Some(v) = el.attr("strippath") {
        compiler.strip_path = Some(parse_bool_attr(el, "strippath", v)?);
    }
    if let Some(v) = el.attr("autolimits") {
        compiler.auto_limits = Some(parse_bool_attr(el, "autolimits", v)?);
    }
    if let Some(v) = el.attr("exactmeshinertia") {
        compiler.exact_mesh_inertia = Some(parse_bool_attr(el, "exactmeshinertia", v)?);
    }
    if let Some(v) = el.attr("meshdir") {
        compiler.mesh_dir = validate_asset_subdir(v).map_err(|source| UrdfError::AssetPath {
            element: "compiler".to_string(),
            at: el.attr_span("meshdir").unwrap_or(el.span),
            source,
        })?;
    }
    if let Some(v) = el.attr("texturedir") {
        compiler.texture_dir =
            validate_asset_subdir(v).map_err(|source| UrdfError::AssetPath {
                element: "compiler".to_string(),
                at: el.attr_span("texturedir").unwrap_or(el.span),
                source,
            })?;
    }
    if let Some(v) = el.attr("assetdir") {
        compiler.asset_dir = validate_asset_subdir(v).map_err(|source| UrdfError::AssetPath {
            element: "compiler".to_string(),
            at: el.attr_span("assetdir").unwrap_or(el.span),
            source,
        })?;
    }
    if let Some(v) = el.attr("inertiafromgeom") {
        compiler.inertia_from_geom = Some(match v.trim() {
            "auto" => InertiaFromGeom::Auto,
            "true" => InertiaFromGeom::True,
            "false" => InertiaFromGeom::False,
            other => {
                return Err(UrdfError::InvalidValue {
                    element: "compiler".to_string(),
                    attribute: "inertiafromgeom".to_string(),
                    detail: format!("expected auto|true|false, got {other:?}"),
                    at: el.attr_span("inertiafromgeom").unwrap_or(el.span),
                });
            }
        });
    }
    if let Some(v) = el.attr("boundmass") {
        let bm = parse_f64_scalar(el, "boundmass", v)?;
        if bm < 0.0 {
            return Err(UrdfError::InvalidValue {
                element: "compiler".to_string(),
                attribute: "boundmass".to_string(),
                detail: "boundmass must be >= 0".to_string(),
                at: el.attr_span("boundmass").unwrap_or(el.span),
            });
        }
        compiler.bound_mass = Some(bm);
    }
    if let Some(v) = el.attr("boundinertia") {
        let bi = parse_f64_scalar(el, "boundinertia", v)?;
        if bi < 0.0 {
            return Err(UrdfError::InvalidValue {
                element: "compiler".to_string(),
                attribute: "boundinertia".to_string(),
                detail: "boundinertia must be >= 0".to_string(),
                at: el.attr_span("boundinertia").unwrap_or(el.span),
            });
        }
        compiler.bound_inertia = Some(bi);
    }
    if let Some(v) = el.attr("angle")
        && v.trim() != "radian"
    {
        return Err(UrdfError::InvalidValue {
            element: "compiler".to_string(),
            attribute: "angle".to_string(),
            detail: format!("URDF requires radian angles (got {v:?})"),
            at: el.attr_span("angle").unwrap_or(el.span),
        });
    }
    if let Some(v) = el.attr("eulerseq") {
        compiler.euler_seq = Some(v.trim().to_string());
    }
    Ok(())
}

fn parse_material(
    el: &XmlElement,
    options: &UrdfParseOptions,
    tex_dir: Option<&str>,
    strip_path: bool,
    receipt: &mut RobotImportReceipt,
) -> Result<UrdfMaterial, UrdfError> {
    check_allowed_attrs(el, &["name"], options.parse_mode, receipt)?;
    let name = require_attr(el, "name")?.to_string();
    let mut rgba = None;
    let mut texture_path = None;
    for child in &el.children {
        match child.name.as_str() {
            "color" => {
                check_allowed_attrs(child, &["rgba"], options.parse_mode, receipt)?;
                let raw = require_attr(child, "rgba")?;
                rgba = Some(parse_f64_exact::<4>(child, "rgba", raw)?);
            }
            "texture" => {
                check_allowed_attrs(child, &["filename"], options.parse_mode, receipt)?;
                let raw = require_attr(child, "filename")?;
                let effective = if strip_path {
                    strip_asset_path_validated(raw).map_err(|source| UrdfError::AssetPath {
                        element: "texture".to_string(),
                        at: child.attr_span("filename").unwrap_or(child.span),
                        source,
                    })?
                } else {
                    raw.to_string()
                };
                let resolved = resolve_asset_uri(
                    &effective,
                    options.base_dir.as_deref(),
                    tex_dir,
                    &options.package_roots,
                    options.allow_unresolved_packages,
                )
                .map_err(|source| UrdfError::AssetPath {
                    element: "texture".to_string(),
                    at: child.attr_span("filename").unwrap_or(child.span),
                    source,
                })?;
                receipt.resolved_assets.push(ResolvedAssetRecord {
                    raw_uri: raw.to_string(),
                    normalized_relative: resolved.normalized_relative,
                    package: resolved.package,
                    resolved_path: resolved.resolved.clone(),
                    unresolved_package: resolved.unresolved_package,
                });
                texture_path = Some(resolved.resolved);
            }
            _ => handle_unknown_element(
                "material",
                child,
                options.parse_mode,
                receipt,
                "unsupported child inside URDF <material>",
            )?,
        }
    }
    Ok(UrdfMaterial {
        name,
        rgba,
        texture_path,
    })
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn parse_link(
    el: &XmlElement,
    options: &UrdfParseOptions,
    discard_visual: bool,
    strip_path: bool,
    mesh_dir: Option<&str>,
    tex_dir: Option<&str>,
    materials: &BTreeMap<String, UrdfMaterial>,
    meshes: &mut Vec<UrdfMeshAsset>,
    mesh_dedup: &mut BTreeMap<(String, [u64; 3]), usize>,
    mesh_name_set: &mut BTreeSet<String>,
    receipt: &mut RobotImportReceipt,
) -> Result<UrdfLink, UrdfError> {
    check_allowed_attrs(el, &["name"], options.parse_mode, receipt)?;
    let name = require_attr(el, "name")?.to_string();
    if name.trim().is_empty() {
        return Err(UrdfError::InvalidValue {
            element: "link".to_string(),
            attribute: "name".to_string(),
            detail: "link name must not be empty".to_string(),
            at: el.span,
        });
    }
    let mut inertial = None;
    let mut visuals = Vec::new();
    let mut collisions = Vec::new();
    let mut last_rgba: Option<[f64; 4]> = None;

    for child in &el.children {
        match child.name.as_str() {
            "inertial" => {
                if inertial.is_some() {
                    return Err(UrdfError::InvalidValue {
                        element: "link".to_string(),
                        attribute: "inertial".to_string(),
                        detail: format!("link {name:?} declares multiple <inertial> elements"),
                        at: child.span,
                    });
                }
                inertial = Some(parse_inertial(child, options.parse_mode, receipt)?);
            }
            "visual" => {
                // Still validate visual syntax and asset path safety even when discarding!
                let geom = parse_geom(
                    child,
                    UrdfGeomRole::Visual,
                    options,
                    strip_path,
                    mesh_dir,
                    tex_dir,
                    materials,
                    last_rgba,
                    if discard_visual {
                        None
                    } else {
                        Some(&mut *meshes)
                    },
                    mesh_dedup,
                    mesh_name_set,
                    receipt,
                )?;
                if geom.rgba.is_some() {
                    last_rgba = geom.rgba;
                }
                if discard_visual {
                    receipt.discarded_visual_geoms += 1;
                } else {
                    visuals.push(geom);
                }
            }
            "collision" => {
                let geom = parse_geom(
                    child,
                    UrdfGeomRole::Collision,
                    options,
                    strip_path,
                    mesh_dir,
                    tex_dir,
                    materials,
                    last_rgba,
                    Some(&mut *meshes),
                    mesh_dedup,
                    mesh_name_set,
                    receipt,
                )?;
                collisions.push(geom);
            }
            _ => handle_unknown_element(
                "link",
                child,
                options.parse_mode,
                receipt,
                "unsupported child inside URDF <link>",
            )?,
        }
    }

    Ok(UrdfLink {
        name,
        inertial,
        visuals,
        collisions,
    })
}

fn parse_origin(
    el: &XmlElement,
    mode: ParseMode,
    receipt: &mut RobotImportReceipt,
) -> Result<UrdfOrigin, UrdfError> {
    check_allowed_attrs(el, &["xyz", "rpy"], mode, receipt)?;
    if let Some(sub) = el.children.first() {
        handle_unknown_element(
            "origin",
            sub,
            mode,
            receipt,
            "<origin> does not allow child elements",
        )?;
    }
    let xyz = match el.attr("xyz") {
        Some(raw) => parse_f64_exact::<3>(el, "xyz", raw)?,
        None => [0.0, 0.0, 0.0],
    };
    let rpy = match el.attr("rpy") {
        Some(raw) => parse_f64_exact::<3>(el, "rpy", raw)?,
        None => [0.0, 0.0, 0.0],
    };
    Ok(UrdfOrigin { xyz, rpy })
}

fn parse_inertial(
    el: &XmlElement,
    mode: ParseMode,
    receipt: &mut RobotImportReceipt,
) -> Result<UrdfInertial, UrdfError> {
    check_allowed_attrs(el, &[], mode, receipt)?;
    let mut origin = UrdfOrigin::default();
    let mut mass_kg: Option<f64> = None;
    let mut inertia_upper: Option<[f64; 6]> = None;

    for child in &el.children {
        match child.name.as_str() {
            "origin" => origin = parse_origin(child, mode, receipt)?,
            "mass" => {
                check_allowed_attrs(child, &["value"], mode, receipt)?;
                let raw = require_attr(child, "value")?;
                let m = parse_f64_scalar(child, "value", raw)?;
                if m < 0.0 {
                    return Err(UrdfError::InvalidValue {
                        element: "mass".to_string(),
                        attribute: "value".to_string(),
                        detail: format!("mass must be non-negative, got {m}"),
                        at: child.attr_span("value").unwrap_or(child.span),
                    });
                }
                mass_kg = Some(m);
            }
            "inertia" => {
                check_allowed_attrs(
                    child,
                    &["ixx", "ixy", "ixz", "iyy", "iyz", "izz"],
                    mode,
                    receipt,
                )?;
                let ixx = parse_f64_scalar(child, "ixx", require_attr(child, "ixx")?)?;
                let ixy = parse_f64_scalar(child, "ixy", require_attr(child, "ixy")?)?;
                let ixz = parse_f64_scalar(child, "ixz", require_attr(child, "ixz")?)?;
                let iyy = parse_f64_scalar(child, "iyy", require_attr(child, "iyy")?)?;
                let iyz = parse_f64_scalar(child, "iyz", require_attr(child, "iyz")?)?;
                let izz = parse_f64_scalar(child, "izz", require_attr(child, "izz")?)?;
                inertia_upper = Some([ixx, ixy, ixz, iyy, iyz, izz]);
            }
            _ => handle_unknown_element(
                "inertial",
                child,
                mode,
                receipt,
                "unsupported child inside URDF <inertial>",
            )?,
        }
    }

    let mass_kg = mass_kg.ok_or(UrdfError::MissingElement {
        parent: "inertial".to_string(),
        child: "mass",
        at: el.span,
    })?;
    let inertia_upper = inertia_upper.ok_or(UrdfError::MissingElement {
        parent: "inertial".to_string(),
        child: "inertia",
        at: el.span,
    })?;
    let is_all_zero_inertia = inertia_upper.iter().all(|&v| v == 0.0);

    Ok(UrdfInertial {
        origin,
        mass_kg,
        inertia_upper,
        is_all_zero_inertia,
    })
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn parse_geom(
    el: &XmlElement,
    role: UrdfGeomRole,
    options: &UrdfParseOptions,
    strip_path: bool,
    mesh_dir: Option<&str>,
    tex_dir: Option<&str>,
    materials: &BTreeMap<String, UrdfMaterial>,
    inherited_rgba: Option<[f64; 4]>,
    mut meshes_out: Option<&mut Vec<UrdfMeshAsset>>,
    mesh_dedup: &mut BTreeMap<(String, [u64; 3]), usize>,
    mesh_name_set: &mut BTreeSet<String>,
    receipt: &mut RobotImportReceipt,
) -> Result<UrdfGeom, UrdfError> {
    check_allowed_attrs(el, &["name"], options.parse_mode, receipt)?;
    let name = el.attr("name").map(str::to_string);
    let mut origin = UrdfOrigin::default();
    let mut geometry: Option<UrdfGeometry> = None;
    let mut material_name: Option<String> = None;
    let mut rgba = inherited_rgba;

    for child in &el.children {
        match child.name.as_str() {
            "origin" => origin = parse_origin(child, options.parse_mode, receipt)?,
            "material" if role == UrdfGeomRole::Visual => {
                check_allowed_attrs(child, &["name"], options.parse_mode, receipt)?;
                if let Some(mname) = child.attr("name") {
                    material_name = Some(mname.to_string());
                    if let Some(mat) = materials.get(mname)
                        && mat.rgba.is_some()
                    {
                        rgba = mat.rgba;
                    }
                }
                if child.first_child("color").is_some() || child.first_child("texture").is_some() {
                    let inline_name = child.attr("name").unwrap_or("__inline");
                    let mut inline_color = None;
                    for sub in &child.children {
                        match sub.name.as_str() {
                            "color" => {
                                check_allowed_attrs(sub, &["rgba"], options.parse_mode, receipt)?;
                                let raw = require_attr(sub, "rgba")?;
                                inline_color = Some(parse_f64_exact::<4>(sub, "rgba", raw)?);
                            }
                            "texture" => {
                                check_allowed_attrs(
                                    sub,
                                    &["filename"],
                                    options.parse_mode,
                                    receipt,
                                )?;
                                let raw = require_attr(sub, "filename")?;
                                let eff = if strip_path {
                                    strip_asset_path_validated(raw).map_err(|source| {
                                        UrdfError::AssetPath {
                                            element: "texture".to_string(),
                                            at: sub.attr_span("filename").unwrap_or(sub.span),
                                            source,
                                        }
                                    })?
                                } else {
                                    raw.to_string()
                                };
                                let resolved = resolve_asset_uri(
                                    &eff,
                                    options.base_dir.as_deref(),
                                    tex_dir,
                                    &options.package_roots,
                                    options.allow_unresolved_packages,
                                )
                                .map_err(|source| UrdfError::AssetPath {
                                    element: "texture".to_string(),
                                    at: sub.attr_span("filename").unwrap_or(sub.span),
                                    source,
                                })?;
                                receipt.resolved_assets.push(ResolvedAssetRecord {
                                    raw_uri: raw.to_string(),
                                    normalized_relative: resolved.normalized_relative,
                                    package: resolved.package,
                                    resolved_path: resolved.resolved,
                                    unresolved_package: resolved.unresolved_package,
                                });
                            }
                            _ => handle_unknown_element(
                                "material",
                                sub,
                                options.parse_mode,
                                receipt,
                                "unsupported child inside inline <material>",
                            )?,
                        }
                    }
                    if inline_color.is_some() {
                        rgba = inline_color;
                    }
                    if material_name.is_none() {
                        material_name = Some(inline_name.to_string());
                    }
                }
            }
            "geometry" => {
                check_allowed_attrs(child, &[], options.parse_mode, receipt)?;
                let mut found_shape = None;
                for shape in &child.children {
                    let parsed = match shape.name.as_str() {
                        "box" => {
                            check_allowed_attrs(shape, &["size"], options.parse_mode, receipt)?;
                            let full =
                                parse_f64_exact::<3>(shape, "size", require_attr(shape, "size")?)?;
                            if !full.iter().all(|&s| s > 0.0) {
                                return Err(UrdfError::InvalidValue {
                                    element: "box".to_string(),
                                    attribute: "size".to_string(),
                                    detail: "box extents must be strictly positive".to_string(),
                                    at: shape.span,
                                });
                            }
                            UrdfGeometry::Box {
                                full_size_m: full,
                                half_size_m: [0.5 * full[0], 0.5 * full[1], 0.5 * full[2]],
                            }
                        }
                        "cylinder" => {
                            check_allowed_attrs(
                                shape,
                                &["radius", "length"],
                                options.parse_mode,
                                receipt,
                            )?;
                            let radius = parse_positive_f64(
                                shape,
                                "radius",
                                require_attr(shape, "radius")?,
                            )?;
                            let length = parse_positive_f64(
                                shape,
                                "length",
                                require_attr(shape, "length")?,
                            )?;
                            UrdfGeometry::Cylinder {
                                radius_m: radius,
                                length_m: length,
                                half_length_m: 0.5 * length,
                            }
                        }
                        "capsule" => {
                            check_allowed_attrs(
                                shape,
                                &["radius", "length"],
                                options.parse_mode,
                                receipt,
                            )?;
                            let radius = parse_positive_f64(
                                shape,
                                "radius",
                                require_attr(shape, "radius")?,
                            )?;
                            let length = parse_positive_f64(
                                shape,
                                "length",
                                require_attr(shape, "length")?,
                            )?;
                            UrdfGeometry::Capsule {
                                radius_m: radius,
                                length_m: length,
                                half_length_m: 0.5 * length,
                            }
                        }
                        "sphere" => {
                            check_allowed_attrs(shape, &["radius"], options.parse_mode, receipt)?;
                            let radius = parse_positive_f64(
                                shape,
                                "radius",
                                require_attr(shape, "radius")?,
                            )?;
                            UrdfGeometry::Sphere { radius_m: radius }
                        }
                        "mesh" => {
                            check_allowed_attrs(
                                shape,
                                &["filename", "scale"],
                                options.parse_mode,
                                receipt,
                            )?;
                            let raw_filename = require_attr(shape, "filename")?;
                            let scale = match shape.attr("scale") {
                                Some(s) => parse_f64_exact::<3>(shape, "scale", s)?,
                                None => [1.0, 1.0, 1.0],
                            };
                            if scale.iter().any(|&v| v == 0.0) {
                                return Err(UrdfError::InvalidValue {
                                    element: "mesh".to_string(),
                                    attribute: "scale".to_string(),
                                    detail: "mesh scale components must be nonzero".to_string(),
                                    at: shape.attr_span("scale").unwrap_or(shape.span),
                                });
                            }
                            let eff = if strip_path {
                                strip_asset_path_validated(raw_filename).map_err(|source| {
                                    UrdfError::AssetPath {
                                        element: "mesh".to_string(),
                                        at: shape.attr_span("filename").unwrap_or(shape.span),
                                        source,
                                    }
                                })?
                            } else {
                                raw_filename.to_string()
                            };
                            let resolved = resolve_asset_uri(
                                &eff,
                                options.base_dir.as_deref(),
                                mesh_dir,
                                &options.package_roots,
                                options.allow_unresolved_packages,
                            )
                            .map_err(|source| UrdfError::AssetPath {
                                element: "mesh".to_string(),
                                at: shape.attr_span("filename").unwrap_or(shape.span),
                                source,
                            })?;
                            let canonical_key = match &resolved.package {
                                Some(pkg) => format!("package://{pkg}/{}", resolved.normalized_relative),
                                None => resolved.normalized_relative.clone(),
                            };
                            let scale_bits = [
                                normalize_zero_bits(scale[0]),
                                normalize_zero_bits(scale[1]),
                                normalize_zero_bits(scale[2]),
                            ];
                            let mesh_id = if let Some(ref mut mesh_vec) = meshes_out {
                                receipt.resolved_assets.push(ResolvedAssetRecord {
                                    raw_uri: raw_filename.to_string(),
                                    normalized_relative: resolved.normalized_relative.clone(),
                                    package: resolved.package.clone(),
                                    resolved_path: resolved.resolved.clone(),
                                    unresolved_package: resolved.unresolved_package,
                                });
                                let dedup_key = (canonical_key.clone(), scale_bits);
                                if let Some(&existing_id) = mesh_dedup.get(&dedup_key) {
                                    receipt.deduplicated_mesh_refs += 1;
                                    existing_id
                                } else {
                                    let id = mesh_vec.len();
                                    let stem = file_stem_from_rel(&resolved.normalized_relative);
                                    let unique_name = alloc_unique_name(&stem, mesh_name_set);
                                    mesh_vec.push(UrdfMeshAsset {
                                        id,
                                        name: unique_name,
                                        raw_filename: raw_filename.to_string(),
                                        canonical_key,
                                        resolved_path: resolved.resolved.clone(),
                                        scale,
                                    });
                                    mesh_dedup.insert(dedup_key, id);
                                    id
                                }
                            } else {
                                usize::MAX
                            };
                            UrdfGeometry::Mesh {
                                mesh_id,
                                raw_filename: raw_filename.to_string(),
                                resolved_path: resolved.resolved,
                                scale,
                            }
                        }
                        _ => {
                            handle_unknown_element(
                                "geometry",
                                shape,
                                options.parse_mode,
                                receipt,
                                "unsupported shape inside URDF <geometry>",
                            )?;
                            continue;
                        }
                    };
                    if found_shape.is_some() {
                        return Err(UrdfError::InvalidValue {
                            element: "geometry".to_string(),
                            attribute: shape.name.clone(),
                            detail: "<geometry> must contain exactly one shape".to_string(),
                            at: shape.span,
                        });
                    }
                    found_shape = Some(parsed);
                }
                geometry = found_shape;
            }
            _ => handle_unknown_element(
                &el.name,
                child,
                options.parse_mode,
                receipt,
                "unsupported child inside URDF geom element",
            )?,
        }
    }

    let geometry = geometry.ok_or(UrdfError::MissingElement {
        parent: el.name.clone(),
        child: "geometry",
        at: el.span,
    })?;
    let (contype, conaffinity, density_kg_m3) = match role {
        UrdfGeomRole::Visual => (0, 0, Some(0.0)),
        UrdfGeomRole::Collision => (1, 1, None),
    };
    Ok(UrdfGeom {
        name,
        role,
        origin,
        geometry,
        material_name,
        rgba,
        contype,
        conaffinity,
        density_kg_m3,
    })
}

#[allow(clippy::too_many_lines)]
fn parse_joint(
    el: &XmlElement,
    mode: ParseMode,
    receipt: &mut RobotImportReceipt,
) -> Result<UrdfJoint, UrdfError> {
    check_allowed_attrs(el, &["name", "type"], mode, receipt)?;
    let name = require_attr(el, "name")?.to_string();
    if name.trim().is_empty() {
        return Err(UrdfError::InvalidValue {
            element: "joint".to_string(),
            attribute: "name".to_string(),
            detail: "joint name must not be empty".to_string(),
            at: el.span,
        });
    }
    let raw_type = require_attr(el, "type")?;
    let joint_type = match raw_type.trim() {
        "fixed" => UrdfJointType::Fixed,
        "revolute" => UrdfJointType::Revolute,
        "continuous" => UrdfJointType::Continuous,
        "prismatic" => UrdfJointType::Prismatic,
        "floating" => UrdfJointType::Floating,
        "spherical" => UrdfJointType::Spherical,
        "planar" => UrdfJointType::Planar,
        other => {
            return Err(UrdfError::InvalidValue {
                element: "joint".to_string(),
                attribute: "type".to_string(),
                detail: format!(
                    "expected fixed|revolute|continuous|prismatic|floating|spherical|planar, got {other:?}"
                ),
                at: el.attr_span("type").unwrap_or(el.span),
            });
        }
    };

    let mut parent: Option<String> = None;
    let mut child: Option<String> = None;
    let mut origin = UrdfOrigin::default();
    let mut axis = [1.0, 0.0, 0.0];
    let mut limit: Option<UrdfJointLimit> = None;
    let mut dynamics = UrdfJointDynamics::default();
    let mut mimic: Option<UrdfMimic> = None;
    let mut safety_controller: Option<UrdfSafetyController> = None;
    let mut calibration: Option<UrdfCalibration> = None;

    for sub in &el.children {
        match sub.name.as_str() {
            "origin" => origin = parse_origin(sub, mode, receipt)?,
            "parent" => {
                check_allowed_attrs(sub, &["link"], mode, receipt)?;
                parent = Some(require_attr(sub, "link")?.to_string());
            }
            "child" => {
                check_allowed_attrs(sub, &["link"], mode, receipt)?;
                child = Some(require_attr(sub, "link")?.to_string());
            }
            "axis" => {
                check_allowed_attrs(sub, &["xyz"], mode, receipt)?;
                axis = parse_f64_exact::<3>(sub, "xyz", require_attr(sub, "xyz")?)?;
                let norm_sq = axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2];
                if !norm_sq.is_finite() || norm_sq <= 0.0 {
                    return Err(UrdfError::InvalidValue {
                        element: "axis".to_string(),
                        attribute: "xyz".to_string(),
                        detail: "joint axis must be nonzero".to_string(),
                        at: sub.attr_span("xyz").unwrap_or(sub.span),
                    });
                }
            }
            "limit" => {
                check_allowed_attrs(
                    sub,
                    &["lower", "upper", "effort", "velocity"],
                    mode,
                    receipt,
                )?;
                let lower = match sub.attr("lower") {
                    Some(v) => Some(parse_f64_scalar(sub, "lower", v)?),
                    None => None,
                };
                let upper = match sub.attr("upper") {
                    Some(v) => Some(parse_f64_scalar(sub, "upper", v)?),
                    None => None,
                };
                if let (Some(lo), Some(hi)) = (lower, upper)
                    && lo > hi
                {
                    return Err(UrdfError::InvalidValue {
                        element: "limit".to_string(),
                        attribute: "lower/upper".to_string(),
                        detail: format!("lower ({lo}) exceeds upper ({hi})"),
                        at: sub.span,
                    });
                }
                let effort = match sub.attr("effort") {
                    Some(v) => {
                        let e = parse_f64_scalar(sub, "effort", v)?;
                        if e < 0.0 {
                            return Err(UrdfError::InvalidValue {
                                element: "limit".to_string(),
                                attribute: "effort".to_string(),
                                detail: "effort limit must be non-negative".to_string(),
                                at: sub.attr_span("effort").unwrap_or(sub.span),
                            });
                        }
                        Some(e)
                    }
                    None => None,
                };
                let velocity = match sub.attr("velocity") {
                    Some(v) => {
                        let vel = parse_f64_scalar(sub, "velocity", v)?;
                        if vel < 0.0 {
                            return Err(UrdfError::InvalidValue {
                                element: "limit".to_string(),
                                attribute: "velocity".to_string(),
                                detail: "velocity limit must be non-negative".to_string(),
                                at: sub.attr_span("velocity").unwrap_or(sub.span),
                            });
                        }
                        Some(vel)
                    }
                    None => None,
                };
                limit = Some(UrdfJointLimit {
                    lower,
                    upper,
                    effort,
                    velocity,
                });
            }
            "dynamics" => {
                check_allowed_attrs(sub, &["damping", "friction"], mode, receipt)?;
                if let Some(v) = sub.attr("damping") {
                    let d = parse_f64_scalar(sub, "damping", v)?;
                    if d < 0.0 {
                        return Err(UrdfError::InvalidValue {
                            element: "dynamics".to_string(),
                            attribute: "damping".to_string(),
                            detail: "damping must be >= 0".to_string(),
                            at: sub.attr_span("damping").unwrap_or(sub.span),
                        });
                    }
                    dynamics.damping = d;
                }
                if let Some(v) = sub.attr("friction") {
                    let fr = parse_f64_scalar(sub, "friction", v)?;
                    if fr < 0.0 {
                        return Err(UrdfError::InvalidValue {
                            element: "dynamics".to_string(),
                            attribute: "friction".to_string(),
                            detail: "friction must be >= 0".to_string(),
                            at: sub.attr_span("friction").unwrap_or(sub.span),
                        });
                    }
                    dynamics.friction = fr;
                }
            }
            "mimic" => {
                check_allowed_attrs(sub, &["joint", "multiplier", "offset"], mode, receipt)?;
                let target = require_attr(sub, "joint")?.to_string();
                let multiplier = match sub.attr("multiplier") {
                    Some(v) => parse_f64_scalar(sub, "multiplier", v)?,
                    None => 1.0,
                };
                let offset = match sub.attr("offset") {
                    Some(v) => parse_f64_scalar(sub, "offset", v)?,
                    None => 0.0,
                };
                mimic = Some(UrdfMimic {
                    joint: target,
                    multiplier,
                    offset,
                });
            }
            "safety_controller" => {
                check_allowed_attrs(
                    sub,
                    &[
                        "soft_lower_limit",
                        "soft_upper_limit",
                        "k_position",
                        "k_velocity",
                    ],
                    mode,
                    receipt,
                )?;
                safety_controller = Some(UrdfSafetyController {
                    soft_lower_limit: sub
                        .attr("soft_lower_limit")
                        .map(|v| parse_f64_scalar(sub, "soft_lower_limit", v))
                        .transpose()?,
                    soft_upper_limit: sub
                        .attr("soft_upper_limit")
                        .map(|v| parse_f64_scalar(sub, "soft_upper_limit", v))
                        .transpose()?,
                    k_position: sub
                        .attr("k_position")
                        .map(|v| parse_f64_scalar(sub, "k_position", v))
                        .transpose()?,
                    k_velocity: sub
                        .attr("k_velocity")
                        .map(|v| parse_f64_scalar(sub, "k_velocity", v))
                        .transpose()?,
                });
            }
            "calibration" => {
                check_allowed_attrs(sub, &["rising", "falling"], mode, receipt)?;
                calibration = Some(UrdfCalibration {
                    rising: sub
                        .attr("rising")
                        .map(|v| parse_f64_scalar(sub, "rising", v))
                        .transpose()?,
                    falling: sub
                        .attr("falling")
                        .map(|v| parse_f64_scalar(sub, "falling", v))
                        .transpose()?,
                });
            }
            _ => handle_unknown_element(
                "joint",
                sub,
                mode,
                receipt,
                "unsupported child inside URDF <joint>",
            )?,
        }
    }

    let parent = parent.ok_or(UrdfError::MissingElement {
        parent: "joint".to_string(),
        child: "parent",
        at: el.span,
    })?;
    let child = child.ok_or(UrdfError::MissingElement {
        parent: "joint".to_string(),
        child: "child",
        at: el.span,
    })?;

    Ok(UrdfJoint {
        name,
        joint_type,
        parent,
        child,
        origin,
        axis,
        limit,
        dynamics,
        mimic,
        safety_controller,
        calibration,
    })
}

fn require_attr<'a>(el: &'a XmlElement, attr: &'static str) -> Result<&'a str, UrdfError> {
    el.attr(attr).ok_or_else(|| UrdfError::MissingAttribute {
        element: el.name.clone(),
        attribute: attr,
        at: el.span,
    })
}

fn check_allowed_attrs(
    el: &XmlElement,
    allowed: &[&str],
    mode: ParseMode,
    receipt: &mut RobotImportReceipt,
) -> Result<(), UrdfError> {
    for attr in &el.attributes {
        if !allowed.contains(&attr.name.as_str()) {
            match mode {
                ParseMode::Strict => {
                    return Err(UrdfError::UnknownAttribute {
                        element: el.name.clone(),
                        attribute: attr.name.clone(),
                        at: attr.span,
                    });
                }
                ParseMode::LenientPreview => {
                    receipt.record_unsupported(
                        el.name.clone(),
                        Some(attr.name.clone()),
                        attr.span,
                        "unrecognized URDF attribute",
                    );
                }
            }
        }
    }
    Ok(())
}

fn handle_unknown_element(
    parent: &str,
    el: &XmlElement,
    mode: ParseMode,
    receipt: &mut RobotImportReceipt,
    reason: &str,
) -> Result<(), UrdfError> {
    match mode {
        ParseMode::Strict => Err(UrdfError::UnknownElement {
            parent: parent.to_string(),
            element: el.name.clone(),
            at: el.span,
        }),
        ParseMode::LenientPreview => {
            receipt.record_unsupported(el.name.clone(), None, el.span, reason);
            Ok(())
        }
    }
}

fn parse_bool_attr(el: &XmlElement, attr: &str, raw: &str) -> Result<bool, UrdfError> {
    match raw.trim() {
        "true" | "1" => Ok(true),
        "false" | "0" => Ok(false),
        other => Err(UrdfError::InvalidValue {
            element: el.name.clone(),
            attribute: attr.to_string(),
            detail: format!("expected true|false, got {other:?}"),
            at: el.attr_span(attr).unwrap_or(el.span),
        }),
    }
}

fn parse_f64_scalar(el: &XmlElement, attr: &str, raw: &str) -> Result<f64, UrdfError> {
    let trimmed = raw.trim();
    let v = trimmed.parse::<f64>().map_err(|_| UrdfError::InvalidValue {
        element: el.name.clone(),
        attribute: attr.to_string(),
        detail: format!("expected finite float, got {raw:?}"),
        at: el.attr_span(attr).unwrap_or(el.span),
    })?;
    if !v.is_finite() {
        return Err(UrdfError::InvalidValue {
            element: el.name.clone(),
            attribute: attr.to_string(),
            detail: format!("non-finite float {raw:?} refused"),
            at: el.attr_span(attr).unwrap_or(el.span),
        });
    }
    Ok(v)
}

fn parse_positive_f64(el: &XmlElement, attr: &str, raw: &str) -> Result<f64, UrdfError> {
    let v = parse_f64_scalar(el, attr, raw)?;
    if v <= 0.0 {
        return Err(UrdfError::InvalidValue {
            element: el.name.clone(),
            attribute: attr.to_string(),
            detail: format!("expected strictly positive value, got {v}"),
            at: el.attr_span(attr).unwrap_or(el.span),
        });
    }
    Ok(v)
}

fn parse_f64_exact<const N: usize>(
    el: &XmlElement,
    attr: &str,
    raw: &str,
) -> Result<[f64; N], UrdfError> {
    let mut vals = [0.0_f64; N];
    let mut count = 0usize;
    for tok in raw.split_whitespace() {
        if count >= N {
            return Err(UrdfError::InvalidValue {
                element: el.name.clone(),
                attribute: attr.to_string(),
                detail: format!("expected exactly {N} floats, got more in {raw:?}"),
                at: el.attr_span(attr).unwrap_or(el.span),
            });
        }
        vals[count] = parse_f64_scalar(el, attr, tok)?;
        count += 1;
    }
    if count != N {
        return Err(UrdfError::InvalidValue {
            element: el.name.clone(),
            attribute: attr.to_string(),
            detail: format!("expected exactly {N} floats, got {count} in {raw:?}"),
            at: el.attr_span(attr).unwrap_or(el.span),
        });
    }
    Ok(vals)
}

fn normalize_zero_bits(v: f64) -> u64 {
    if v == 0.0 { 0.0_f64.to_bits() } else { v.to_bits() }
}

fn file_stem_from_rel(rel: &str) -> String {
    let base = rel.rsplit('/').next().unwrap_or(rel);
    match base.rfind('.') {
        Some(idx) if idx > 0 => base[..idx].to_string(),
        _ => base.to_string(),
    }
}

fn alloc_unique_name(stem: &str, used: &mut BTreeSet<String>) -> String {
    let base = if stem.is_empty() { "mesh" } else { stem };
    if used.insert(base.to_string()) {
        return base.to_string();
    }
    let mut suffix = 1usize;
    loop {
        let candidate = format!("{base}_{suffix}");
        if used.insert(candidate.clone()) {
            return candidate;
        }
        suffix += 1;
    }
}
