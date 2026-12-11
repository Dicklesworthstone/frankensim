//! Pure compile-time `.fsim` authoring sugar desugaring (bead
//! `frankensim-mujoco-robotics-k6d9k.26`, inspired by MuJoCo 4.1.1 `mjSpec`).
//!
//! Expands composable authoring forms into strictly canonical, v2-compatible
//! `.fsim` S-expressions accepted verbatim by [`crate::admit_assembly_source`]:
//! 1. `(default "<class>" [:parent "<p>"] ...)` cascading property inheritance
//!    tree rooted at `"main"` (both flat `:parent` and nested syntax) plus
//!    `:childclass` propagation down subtrees.
//! 2. `(frame "<name>" [:pos ...] [:quat ... | :euler ...] [:childclass ...]
//!    [:scale s | (sx sy sz)] [:scaling similar|geometry] [:mass-scale m] ...)`
//!    compile-time meta-elements compiled away before runtime, distinguishing
//!    geometric similarity (`similar`: mass `~ L^3`, inertia `~ L^5`, optional
//!    `:mass-scale` override) from pure shape scaling (`geometry`: mass `1x`,
//!    inertia `~ L^2`).
//! 3. `(attach "<sub-assembly>" :at "<body|frame|site>"|root [:prefix "<p>"]
//!    [:suffix "<s>"] [:conflict error|warn|merge] ...)` reading exclusively
//!    from a caller-supplied [`SubAssemblyRegistry`] (`BTreeMap`, zero hidden
//!    filesystem I/O, `wasm32`-clean), automatically namespacing entities and
//!    internal references, and failing closed with full cycle paths on
//!    recursive self-attachment (`A -> B -> A`).
//! 4. `(replicate :count N [:offset (dx dy dz)] [:euler (rx ry rz)] [:sep "_"] ...)`
//!    implemented **directly on top of `attach`** (zero duplicated namespacing
//!    or `SE(3)` transform logic).
//! 5. `(keyframe "<name>" [:time <t>] [:qpos (...)] [:qvel (...)] [:ctrl (...)]
//!    [:act (...)] [:mpos (...)] [:mquat (...)])` named reset states with atomic
//!    [`reset_to_keyframe`] validation.
//! 6. `mocap` kinematic target bodies (`:mocap true`) with world-anchored
//!    validation and [`MocapTargetState`] wake-flag semantics.
//!
//! Strictly additive (`xtask check-schemas` unchanged), `#![forbid(unsafe_code)]`,
//! zero `HashMap`/`HashSet`/`RefCell`, and zero `.mul_add`/FMA.

#![forbid(unsafe_code)]

use core::f64::consts::PI;
use core::fmt;
use std::collections::{BTreeMap, BTreeSet};

use fs_blake3::{ContentHash, hash_bytes, hash_domain};
use fs_qty::Dims;

use crate::ast::{Node, NodeKind};
use crate::codec::{AdmittedAssembly, CodecRefusal, LiteralAdmissionPolicy, PackCatalog};
use crate::resolver::{AttachOptionSet, OptionField, ResolveError, resolve_attach_options};
use crate::{IrError, json, sexpr};

/// Canonical root class name of every `(default ...)` inheritance tree.
pub const ROOT_DEFAULT_CLASS: &str = "main";

/// Maximum nested `(attach ...)` / `(replicate ...)` expansion depth.
pub const MAX_ATTACH_DEPTH: usize = 64;

/// Maximum instance count permitted in a single `(replicate :count N ...)` form.
pub const MAX_REPLICATE_COUNT: usize = 10_000;

/// Domain-separation tag for authoring plan digests.
const PLAN_DIGEST_DOMAIN: &str = "frankensim.fsim.authoring.plan.v1";

/// SI length dimension `[m]`.
const LENGTH: Dims = Dims([1, 0, 0, 0, 0, 0]);
/// SI mass dimension `[kg]`.
const MASS: Dims = Dims([0, 1, 0, 0, 0, 0]);
/// SI time dimension `[s]`.
const TIME: Dims = Dims([0, 0, 1, 0, 0, 0]);
/// SI moment of inertia dimension `[kg*m^2]`.
const INERTIA: Dims = Dims([2, 1, 0, 0, 0, 0]);
/// SI linear velocity dimension `[m/s]`.
const VELOCITY: Dims = Dims([1, 0, -1, 0, 0, 0]);
/// SI angular velocity dimension `[rad/s]`.
const ANG_VELOCITY: Dims = Dims([0, 0, -1, 0, 0, 0]);

/// Unit quaternion validation tolerance matching `fs-scenario::DraftAssembly`.
const QUAT_NORM_SQ_TOL: f64 = 1.0e-12;

/// Assembly-level header clauses stripped when a full `(assembly ...)` document
/// is mounted as a sub-assembly via `(attach ...)`.
const ASSEMBLY_HEADER_CLAUSES: &[&str] = &[
    "version",
    "units",
    "seed",
    "versions",
    "budget",
    "capability",
    "reference-state",
    "environment",
    "time-plan",
    "precision",
    "harmonic",
    "modal",
    "envelope",
];

/// Valid element heads eligible for `(default ...)` class property blocks.
const DEFAULTABLE_KINDS: &[&str] = &[
    "part",
    "joint",
    "interface",
    "source",
    "controller",
    "probe",
    "requirement",
    "gear-mesh",
    "site",
    "actuator",
    "sensor",
    "contact",
    "observer",
    "equality",
];

/// Structured refusal from authoring expansion, keyframe reset, or admission.
#[derive(Debug, Clone, PartialEq)]
pub enum AuthoringError {
    /// Underlying S-expression or JSON syntax / atom validation failure.
    Parse(IrError),
    /// Downstream `.fsim` Five-Explicits or card-pack admission refusal.
    Codec(CodecRefusal),
    /// Malformed authoring clause or unexpected keyword / argument shape.
    InvalidForm {
        /// Human-readable form location / context.
        scope: String,
        /// Specific defect.
        detail: String,
        /// Actionable repair hint.
        hint: String,
    },
    /// Referenced `:class`, `:childclass`, or `:parent` default class does not exist.
    UnknownDefaultClass {
        /// Unresolved class name.
        class: String,
        /// Where the reference appeared.
        scope: String,
    },
    /// Non-root default class was declared more than once in the same scope.
    DuplicateDefaultClass {
        /// Repeated class name.
        class: String,
    },
    /// Cycle detected in `(default ... :parent ...)` hierarchy.
    DefaultCycle {
        /// Ordered class names forming the cycle (first equals last).
        cycle: Vec<String>,
    },
    /// Referenced sub-assembly key was missing from the caller's [`SubAssemblyRegistry`].
    UnknownSubAssembly {
        /// Sub-assembly key.
        name: String,
        /// Enclosing attachment scope.
        scope: String,
    },
    /// Recursive self-attachment cycle detected (`A -> B -> A`).
    AttachCycle {
        /// Ordered sub-assembly names forming the cycle (first equals last).
        cycle: Vec<String>,
    },
    /// Attachment nesting exceeded [`MAX_ATTACH_DEPTH`].
    AttachDepthExceeded {
        /// Observed nesting depth.
        depth: usize,
        /// Configured cap.
        max_depth: usize,
    },
    /// `:at "<target>"` did not resolve to `root` or any declared part, frame, or site.
    UnknownAttachmentTarget {
        /// Unresolved target identifier.
        target: String,
        /// Enclosing attachment scope.
        scope: String,
    },
    /// Duplicate entity name encountered under `:conflict error`.
    NameConflict {
        /// Entity clause kind (`"part"`, `"joint"`, ...).
        kind: String,
        /// Colliding qualified name.
        name: String,
        /// Scope where the duplicate occurred.
        scope: String,
    },
    /// Invalid `:scale`, `:scaling`, or `:mass-scale` specification.
    InvalidScale {
        /// Enclosing scope.
        scope: String,
        /// Reason the scale was refused.
        detail: String,
    },
    /// Invalid `(keyframe ...)` declaration or incompatible reset target layout.
    InvalidKeyframe {
        /// Keyframe name.
        name: String,
        /// Reason for refusal.
        detail: String,
    },
    /// Invalid `:mocap` kinematic body declaration or pose update.
    InvalidMocap {
        /// Mocap part name.
        body: String,
        /// Reason for refusal.
        detail: String,
    },
    /// Invalid `:pos`, `:quat`, or `:euler` transform value.
    InvalidTransform {
        /// Enclosing scope.
        scope: String,
        /// Reason for refusal.
        detail: String,
    },
    /// Semantic `(option ...)` conflict discovered during transactional `(attach ...)` / `(replicate ...)` resolution.
    OptionConflict {
        /// Enclosing attachment or assembly scope.
        scope: String,
        /// Detailed per-field conflict report from [`crate::resolver::resolve_attach_options`].
        error: ResolveError,
    },
}

impl fmt::Display for AuthoringError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(e) => write!(f, "authoring parse error: {e}"),
            Self::Codec(e) => write!(f, "assembly admission error [{}]: {}", e.code, e.what),
            Self::InvalidForm {
                scope,
                detail,
                hint,
            } => write!(f, "{scope}: {detail}; fix: {hint}"),
            Self::UnknownDefaultClass { class, scope } => {
                write!(f, "{scope}: unknown default class `{class}`")
            }
            Self::DuplicateDefaultClass { class } => {
                write!(f, "duplicate default class `{class}`")
            }
            Self::DefaultCycle { cycle } => {
                write!(f, "default inheritance cycle: {}", cycle.join(" -> "))
            }
            Self::UnknownSubAssembly { name, scope } => {
                write!(f, "{scope}: sub-assembly `{name}` not found in registry")
            }
            Self::AttachCycle { cycle } => {
                write!(f, "recursive attach cycle detected: {}", cycle.join(" -> "))
            }
            Self::AttachDepthExceeded { depth, max_depth } => {
                write!(f, "attach depth {depth} exceeds maximum {max_depth}")
            }
            Self::UnknownAttachmentTarget { target, scope } => {
                write!(f, "{scope}: unknown attachment target `{target}`")
            }
            Self::NameConflict { kind, name, scope } => {
                write!(
                    f,
                    "{scope}: duplicate {kind} name `{name}` (:conflict error)"
                )
            }
            Self::InvalidScale { scope, detail } => {
                write!(f, "{scope}: invalid scale: {detail}")
            }
            Self::InvalidKeyframe { name, detail } => {
                write!(f, "keyframe `{name}` invalid: {detail}")
            }
            Self::InvalidMocap { body, detail } => {
                write!(f, "mocap body `{body}` invalid: {detail}")
            }
            Self::InvalidTransform { scope, detail } => {
                write!(f, "{scope}: invalid transform: {detail}")
            }
            Self::OptionConflict { scope, error } => {
                write!(f, "{scope}: {error}")
            }
        }
    }
}

impl std::error::Error for AuthoringError {}

impl From<IrError> for AuthoringError {
    fn from(value: IrError) -> Self {
        Self::Parse(value)
    }
}

impl From<CodecRefusal> for AuthoringError {
    fn from(value: CodecRefusal) -> Self {
        Self::Codec(value)
    }
}

/// Non-fatal diagnostics recorded during authoring expansion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthoringWarning {
    /// Duplicate entity name skipped (first declaration retained) under `:conflict warn`.
    DuplicateNameKept {
        /// Entity clause kind.
        kind: String,
        /// Duplicate qualified name.
        name: String,
        /// Scope where duplicate occurred.
        scope: String,
    },
    /// Duplicate entity keyword overrides merged into first declaration under `:conflict merge`.
    DuplicateNameMerged {
        /// Entity clause kind.
        kind: String,
        /// Merged qualified name.
        name: String,
        /// Scope where merge occurred.
        scope: String,
    },
    /// Non-fatal `(option ...)` conflict or adoption resolved during attachment.
    OptionResolved {
        /// Resolved option field.
        field: OptionField,
        /// Diagnostic description from [`crate::resolver::resolve_attach_options`].
        message: String,
        /// Scope where option resolution occurred.
        scope: String,
    },
}

/// Collision handling policy for `(attach ... :conflict <policy>)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConflictPolicy {
    /// Fail closed on any duplicate `(kind, name)` declaration (default).
    #[default]
    Error,
    /// Emit [`AuthoringWarning::DuplicateNameKept`] and retain the existing declaration.
    Warn,
    /// Merge/override keyword properties onto the existing declaration and emit
    /// [`AuthoringWarning::DuplicateNameMerged`].
    Merge,
}

impl ConflictPolicy {
    fn parse(sym: &str, scope: &str) -> Result<Self, AuthoringError> {
        match sym {
            "error" => Ok(Self::Error),
            "warn" => Ok(Self::Warn),
            "merge" => Ok(Self::Merge),
            other => Err(invalid_form(
                scope,
                format!("unknown :conflict policy `{other}`"),
                "use error, warn, or merge",
            )),
        }
    }
}

/// How `(frame ... :scaling <mode>)` maps geometric scaling onto mass and inertia.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FrameScalingMode {
    /// Geometric similarity: length scales by `s`, mass scales by `sx * sy * sz`
    /// (`s^3` when uniform, unless overridden by `:mass-scale`), and principal
    /// inertia scales by `mass_scale * s^2` (`s^5` when uniform).
    #[default]
    Similar,
    /// Shape-only scaling: length scales by `s`, mass stays `1x` (unless
    /// overridden by `:mass-scale`), and principal inertia scales by `mass_scale * s^2`
    /// (`s^2` when uniform).
    Geometry,
}

impl FrameScalingMode {
    fn parse(sym: &str, scope: &str) -> Result<Self, AuthoringError> {
        match sym {
            "similar" => Ok(Self::Similar),
            "geometry" => Ok(Self::Geometry),
            other => Err(invalid_form(
                scope,
                format!("unknown :scaling mode `{other}`"),
                "use similar or geometry",
            )),
        }
    }
}

/// Rigid `SE(3)` pose `(pos_m, quat)` where `quat = [w, x, y, z]` is unit Hamilton.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Se3Transform {
    /// Translation `[x, y, z]` [m].
    pub pos_m: [f64; 3],
    /// Unit Hamilton quaternion `[w, x, y, z]`.
    pub quat: [f64; 4],
}

impl Default for Se3Transform {
    fn default() -> Self {
        Self::identity()
    }
}

impl Se3Transform {
    /// Identity rigid transform (`pos = [0, 0, 0]`, `quat = [1, 0, 0, 0]`).
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            pos_m: [0.0_f64; 3],
            quat: [1.0_f64, 0.0_f64, 0.0_f64, 0.0_f64],
        }
    }

    /// Construct from translation and raw quaternion (normalized after validating nonzero finiteness).
    pub fn from_pos_quat(
        pos_m: [f64; 3],
        quat: [f64; 4],
        scope: &str,
    ) -> Result<Self, AuthoringError> {
        if !pos_m.iter().all(|c| c.is_finite()) {
            return Err(AuthoringError::InvalidTransform {
                scope: scope.to_owned(),
                detail: "position contains non-finite value".to_owned(),
            });
        }
        let q = normalize_quat(quat, scope)?;
        Ok(Self {
            pos_m: canon_vec3(pos_m),
            quat: canon_quat(q),
        })
    }

    /// Construct from translation and intrinsic XYZ Euler angles `[rx, ry, rz]` [rad].
    pub fn from_pos_euler_xyz(
        pos_m: [f64; 3],
        euler_rad: [f64; 3],
        scope: &str,
    ) -> Result<Self, AuthoringError> {
        if !pos_m.iter().all(|c| c.is_finite()) {
            return Err(AuthoringError::InvalidTransform {
                scope: scope.to_owned(),
                detail: "position contains non-finite value".to_owned(),
            });
        }
        if !euler_rad.iter().all(|c| c.is_finite()) {
            return Err(AuthoringError::InvalidTransform {
                scope: scope.to_owned(),
                detail: "euler angles contain non-finite value".to_owned(),
            });
        }
        let q = euler_xyz_to_quat(euler_rad);
        Ok(Self {
            pos_m: canon_vec3(pos_m),
            quat: canon_quat(q),
        })
    }

    /// True iff translation is exact zero and orientation is exact identity `[1, 0, 0, 0]`.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.is_zero_translation() && self.is_identity_rotation()
    }

    /// True iff `pos_m` is bitwise zero (`[0.0, 0.0, 0.0]`).
    #[must_use]
    pub fn is_zero_translation(&self) -> bool {
        self.pos_m
            .iter()
            .all(|&c| canon_f64(c).to_bits() == 0.0_f64.to_bits())
    }

    /// True iff `quat` is exact identity `[1.0, 0.0, 0.0, 0.0]`.
    #[must_use]
    pub fn is_identity_rotation(&self) -> bool {
        canon_f64(self.quat[0]).to_bits() == 1.0_f64.to_bits()
            && canon_f64(self.quat[1]).to_bits() == 0.0_f64.to_bits()
            && canon_f64(self.quat[2]).to_bits() == 0.0_f64.to_bits()
            && canon_f64(self.quat[3]).to_bits() == 0.0_f64.to_bits()
    }

    /// Rotate a 3D vector by `self.quat` (no translation, no FMA).
    #[must_use]
    pub fn rotate_vec(&self, v: [f64; 3]) -> [f64; 3] {
        if self.is_identity_rotation() {
            return canon_vec3(v);
        }
        let [w, x, y, z] = self.quat;
        let [vx, vy, vz] = v;
        let tx = 2.0_f64 * (y * vz - z * vy);
        let ty = 2.0_f64 * (z * vx - x * vz);
        let tz = 2.0_f64 * (x * vy - y * vx);
        canon_vec3([
            vx + w * tx + (y * tz - z * ty),
            vy + w * ty + (z * tx - x * tz),
            vz + w * tz + (x * ty - y * tx),
        ])
    }

    /// Transform a local 3D point into the parent frame (`pos + R(quat) * p`).
    #[must_use]
    pub fn transform_point(&self, p: [f64; 3]) -> [f64; 3] {
        let rp = self.rotate_vec(p);
        canon_vec3([
            self.pos_m[0] + rp[0],
            self.pos_m[1] + rp[1],
            self.pos_m[2] + rp[2],
        ])
    }

    /// Compose `self * child` (unscaled).
    #[must_use]
    pub fn compose(&self, child: &Self) -> Self {
        self.compose_scaled([1.0_f64; 3], child)
    }

    /// Compose `self` (carrying axis scaling `parent_scale`) with `child`.
    #[must_use]
    pub fn compose_scaled(&self, parent_scale: [f64; 3], child: &Self) -> Self {
        let scaled_pos = [
            parent_scale[0] * child.pos_m[0],
            parent_scale[1] * child.pos_m[1],
            parent_scale[2] * child.pos_m[2],
        ];
        let pos_m = self.transform_point(scaled_pos);
        let quat = if self.is_identity_rotation() {
            canon_quat(child.quat)
        } else if child.is_identity_rotation() {
            canon_quat(self.quat)
        } else {
            let raw = quat_mul(self.quat, child.quat);
            let n = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2] + raw[3] * raw[3]).sqrt();
            canon_quat([raw[0] / n, raw[1] / n, raw[2] / n, raw[3] / n])
        };
        Self { pos_m, quat }
    }

    /// Bitwise equality check across all 7 coordinates (`-0.0` normalized to `+0.0`).
    #[must_use]
    pub fn bit_eq(&self, other: &Self) -> bool {
        vec3_bit_eq(self.pos_m, other.pos_m) && quat_bit_eq(self.quat, other.quat)
    }
}

/// Accumulated compile-time frame scaling applied to an entity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EffectiveScale {
    /// Per-axis positive length scale `[sx, sy, sz]`.
    pub length_scale: [f64; 3],
    /// Scaling mode of the innermost scaling frame (`Similar` when composed across identity).
    pub mode: FrameScalingMode,
    /// Net multiplicative mass factor (`sx * sy * sz` for `Similar`, `1.0` for `Geometry`,
    /// or explicit `:mass-scale` product across nested frames).
    pub mass_scale: f64,
    /// Explicit `:mass-scale` override on the frame, if supplied.
    pub explicit_mass_scale: Option<f64>,
}

impl Default for EffectiveScale {
    fn default() -> Self {
        Self::identity()
    }
}

impl EffectiveScale {
    /// Unit (unscaled) transform (`length = [1, 1, 1]`, `mass = 1`).
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            length_scale: [1.0_f64; 3],
            mode: FrameScalingMode::Similar,
            mass_scale: 1.0_f64,
            explicit_mass_scale: None,
        }
    }

    /// Construct a validated scaling factor for a single frame.
    pub fn new(
        length_scale: [f64; 3],
        mode: FrameScalingMode,
        explicit_mass_scale: Option<f64>,
        scope: &str,
    ) -> Result<Self, AuthoringError> {
        for &s in &length_scale {
            if !(s.is_finite() && s > 0.0_f64) {
                return Err(AuthoringError::InvalidScale {
                    scope: scope.to_owned(),
                    detail: format!("length scale factors must be finite and > 0, got {s}"),
                });
            }
        }
        let mass_scale = if let Some(ms) = explicit_mass_scale {
            if !(ms.is_finite() && ms > 0.0_f64) {
                return Err(AuthoringError::InvalidScale {
                    scope: scope.to_owned(),
                    detail: format!(":mass-scale must be finite and > 0, got {ms}"),
                });
            }
            ms
        } else {
            match mode {
                FrameScalingMode::Similar => length_scale[0] * length_scale[1] * length_scale[2],
                FrameScalingMode::Geometry => 1.0_f64,
            }
        };
        if !mass_scale.is_finite() {
            return Err(AuthoringError::InvalidScale {
                scope: scope.to_owned(),
                detail: "derived mass scale overflowed f64".to_owned(),
            });
        }
        Ok(Self {
            length_scale: canon_vec3(length_scale),
            mode,
            mass_scale: canon_f64(mass_scale),
            explicit_mass_scale: explicit_mass_scale.map(canon_f64),
        })
    }

    /// True iff all three length scales equal `1.0` and `mass_scale == 1.0`.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.is_unit_length() && canon_f64(self.mass_scale).to_bits() == 1.0_f64.to_bits()
    }

    /// True iff `length_scale` is exact `[1.0, 1.0, 1.0]`.
    #[must_use]
    pub fn is_unit_length(&self) -> bool {
        self.length_scale
            .iter()
            .all(|&c| canon_f64(c).to_bits() == 1.0_f64.to_bits())
    }

    /// Returns `Some(s)` iff `sx == sy == sz` (within `1e-15 * max`).
    #[must_use]
    pub fn uniform_length(&self) -> Option<f64> {
        let [sx, sy, sz] = self.length_scale;
        let tol = 1.0e-15_f64 * sx.max(sy).max(sz);
        if (sx - sy).abs() <= tol && (sy - sz).abs() <= tol {
            Some(sx)
        } else {
            None
        }
    }

    /// Compose an outer frame's scaling with an inner child frame's scaling.
    pub fn compose(&self, child: &Self, scope: &str) -> Result<Self, AuthoringError> {
        let ls = [
            self.length_scale[0] * child.length_scale[0],
            self.length_scale[1] * child.length_scale[1],
            self.length_scale[2] * child.length_scale[2],
        ];
        let ms = self.mass_scale * child.mass_scale;
        if !(ls.iter().all(|c| c.is_finite() && *c > 0.0_f64) && ms.is_finite() && ms > 0.0_f64) {
            return Err(AuthoringError::InvalidScale {
                scope: scope.to_owned(),
                detail: "composed frame scale underflowed or overflowed".to_owned(),
            });
        }
        let explicit_mass_scale = match (self.explicit_mass_scale, child.explicit_mass_scale) {
            (None, None) => None,
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (Some(a), Some(b)) => Some(a * b),
        };
        let mode = if child.is_identity() {
            self.mode
        } else {
            child.mode
        };
        Ok(Self {
            length_scale: canon_vec3(ls),
            mode,
            mass_scale: canon_f64(ms),
            explicit_mass_scale: explicit_mass_scale.map(canon_f64),
        })
    }

    /// Scale a scalar mass `[kg]` by `self.mass_scale`.
    #[must_use]
    pub fn scale_mass(&self, mass_kg: f64) -> f64 {
        canon_f64(mass_kg * self.mass_scale)
    }

    /// Uniform inertia multiplier `mass_scale * s^2` when scaling is uniform
    /// (`s^5` under `Similar`, `s^2` under `Geometry`).
    #[must_use]
    pub fn uniform_inertia_scale(&self) -> Option<f64> {
        self.uniform_length()
            .map(|s| canon_f64(self.mass_scale * s * s))
    }

    /// Scale principal diagonal inertia `[Ixx, Iyy, Izz]` [kg*m^2].
    ///
    /// For uniform `s`, multiplies directly by `mass_scale * s^2` (`s^5` for
    /// `Similar`, `s^2` for `Geometry`). For anisotropic `[sx, sy, sz]`, converts
    /// to exact Cartesian second moments `S_k = 0.5 * (I_i + I_j - I_k)` and
    /// scales `S_k' = mass_scale * s_k^2 * S_k`.
    pub fn scale_diag_inertia(
        &self,
        inertia: [f64; 3],
        scope: &str,
    ) -> Result<[f64; 3], AuthoringError> {
        if !inertia.iter().all(|&c| c.is_finite() && c > 0.0_f64) {
            return Err(AuthoringError::InvalidScale {
                scope: scope.to_owned(),
                detail: "principal inertia entries must be finite and > 0".to_owned(),
            });
        }
        let [ix, iy, iz] = inertia;
        if let Some(s) = self.uniform_length() {
            let f = self.mass_scale * s * s;
            return Ok(canon_vec3([ix * f, iy * f, iz * f]));
        }
        let [sx, sy, sz] = self.length_scale;
        let max_i = ix.max(iy).max(iz);
        let tol = 1.0e-12_f64 * max_i;
        let mx = 0.5_f64 * (iy + iz - ix);
        let my = 0.5_f64 * (ix + iz - iy);
        let mz = 0.5_f64 * (ix + iy - iz);
        if mx < -tol || my < -tol || mz < -tol {
            return Err(AuthoringError::InvalidScale {
                scope: scope.to_owned(),
                detail: "inertia violates triangle inequality under anisotropic frame scaling"
                    .to_owned(),
            });
        }
        let mx_p = self.mass_scale * sx * sx * mx.max(0.0_f64);
        let my_p = self.mass_scale * sy * sy * my.max(0.0_f64);
        let mz_p = self.mass_scale * sz * sz * mz.max(0.0_f64);
        Ok(canon_vec3([my_p + mz_p, mx_p + mz_p, mx_p + my_p]))
    }

    /// True iff length scales and mass scale agree within `tol`.
    #[must_use]
    pub fn approx_eq(&self, other: &Self, tol: f64) -> bool {
        (self.length_scale[0] - other.length_scale[0]).abs() <= tol
            && (self.length_scale[1] - other.length_scale[1]).abs() <= tol
            && (self.length_scale[2] - other.length_scale[2]).abs() <= tol
            && (self.mass_scale - other.mass_scale).abs() <= tol
    }

    /// Bitwise equality check.
    #[must_use]
    pub fn bit_eq(&self, other: &Self) -> bool {
        vec3_bit_eq(self.length_scale, other.length_scale)
            && self.mode == other.mode
            && canon_f64(self.mass_scale).to_bits() == canon_f64(other.mass_scale).to_bits()
            && self.explicit_mass_scale.map(|x| canon_f64(x).to_bits())
                == other.explicit_mass_scale.map(|x| canon_f64(x).to_bits())
    }
}

/// Primitive solid geometry captured in SI meters for analytical mass/inertia derivation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PrimitiveDimensions {
    /// Box `(lx, ly, lz)` [m].
    Box {
        /// X side length [m].
        lx: f64,
        /// Y side length [m].
        ly: f64,
        /// Z side length [m].
        lz: f64,
    },
    /// Right circular cylinder `(radius, height)` [m] aligned with local Z.
    Cylinder {
        /// Outer radius [m].
        radius: f64,
        /// Height along Z [m].
        height: f64,
    },
    /// Solid sphere `(radius)` [m].
    Sphere {
        /// Outer radius [m].
        radius: f64,
    },
    /// Hollow circular tube `(inner_radius, outer_radius, length)` [m] aligned with local Z.
    Tube {
        /// Inner radius [m].
        inner_radius: f64,
        /// Outer radius [m].
        outer_radius: f64,
        /// Axial length along Z [m].
        length: f64,
    },
}

impl PrimitiveDimensions {
    /// Compute analytical unscaled `(mass_kg, [Ixx, Iyy, Izz])` for uniform `density_kg_m3`.
    #[must_use]
    pub fn mass_and_diag_inertia(self, density_kg_m3: f64) -> (f64, [f64; 3]) {
        match self {
            Self::Box { lx, ly, lz } => {
                let m = density_kg_m3 * lx * ly * lz;
                let ix = m * (ly * ly + lz * lz) / 12.0_f64;
                let iy = m * (lx * lx + lz * lz) / 12.0_f64;
                let iz = m * (lx * lx + ly * ly) / 12.0_f64;
                (canon_f64(m), canon_vec3([ix, iy, iz]))
            }
            Self::Cylinder {
                radius: r,
                height: h,
            } => {
                let r2 = r * r;
                let m = density_kg_m3 * PI * r2 * h;
                let it = m * (3.0_f64 * r2 + h * h) / 12.0_f64;
                let iz = 0.5_f64 * m * r2;
                (canon_f64(m), canon_vec3([it, it, iz]))
            }
            Self::Sphere { radius: r } => {
                let r2 = r * r;
                let m = density_kg_m3 * (4.0_f64 / 3.0_f64) * PI * r2 * r;
                let i = 0.4_f64 * m * r2;
                (canon_f64(m), canon_vec3([i, i, i]))
            }
            Self::Tube {
                inner_radius: ri,
                outer_radius: ro,
                length: l,
            } => {
                let r2_diff = ro * ro - ri * ri;
                let r2_sum = ro * ro + ri * ri;
                let m = density_kg_m3 * PI * r2_diff * l;
                let it = m * (3.0_f64 * r2_sum + l * l) / 12.0_f64;
                let iz = 0.5_f64 * m * r2_sum;
                (canon_f64(m), canon_vec3([it, it, iz]))
            }
        }
    }

    /// Compute scaled `(mass_kg, [Ixx, Iyy, Izz])` honoring [`FrameScalingMode`]
    /// (`Similar` scales mass `~ L^3` & inertia `~ L^5`; `Geometry` keeps mass
    /// fixed `1x` & scales inertia `~ L^2`).
    pub fn scaled_mass_and_inertia(
        self,
        density_kg_m3: f64,
        scale: &EffectiveScale,
        scope: &str,
    ) -> Result<(f64, [f64; 3]), AuthoringError> {
        let (m0, i0) = self.mass_and_diag_inertia(density_kg_m3);
        let m_scaled = scale.scale_mass(m0);
        let i_scaled = scale.scale_diag_inertia(i0, scope)?;
        Ok((m_scaled, i_scaled))
    }
}

/// Quarantined in-memory sub-assembly registry (zero hidden filesystem I/O, `wasm32`-clean).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SubAssemblyRegistry {
    entries: BTreeMap<String, String>,
}

impl SubAssemblyRegistry {
    /// Create an empty sub-assembly registry.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    /// Register a named `.fsim` (S-expression or JSON) sub-assembly source string.
    pub fn insert(&mut self, name: impl Into<String>, source: impl Into<String>) -> Option<String> {
        self.entries.insert(name.into(), source.into())
    }

    /// Build a registry directly from an existing sorted `BTreeMap`.
    #[must_use]
    pub const fn from_map(entries: BTreeMap<String, String>) -> Self {
        Self { entries }
    }

    /// Look up a registered sub-assembly source by name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&str> {
        self.entries.get(name).map(String::as_str)
    }

    /// Number of registered sub-assemblies.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True iff no sub-assemblies are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Compiled metadata recorded for every `(frame ...)` meta-element.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameDescriptor {
    /// Qualified frame name.
    pub name: String,
    /// Enclosing body part name if anchored under a part (`None` for world root).
    pub parent_body: Option<String>,
    /// Accumulated world `SE(3)` pose.
    pub world_pose: Se3Transform,
    /// Accumulated compile-time frame scale.
    pub effective_scale: EffectiveScale,
    /// Active `:childclass` inherited inside this frame.
    pub childclass: String,
}

/// Compiled metadata recorded for every `(site ...)` attachment / sensor site.
#[derive(Debug, Clone, PartialEq)]
pub struct SiteDescriptor {
    /// Qualified site name.
    pub name: String,
    /// Parent body part name (`None` for world root).
    pub parent_body: Option<String>,
    /// Accumulated world `SE(3)` pose.
    pub world_pose: Se3Transform,
    /// Accumulated compile-time frame scale.
    pub effective_scale: EffectiveScale,
    /// Resolved default class applied to this site.
    pub class: String,
}

/// Extracted scaling, pose, and mass/inertia metadata for each emitted `(part ...)`.
#[derive(Debug, Clone, PartialEq)]
pub struct PartAuthoringRecord {
    /// Qualified part name.
    pub name: String,
    /// Resolved default class name.
    pub class: String,
    /// Accumulated world `SE(3)` pose.
    pub world_pose: Se3Transform,
    /// Effective compile-time frame scaling applied to this part.
    pub effective_scale: EffectiveScale,
    /// Unscaled primitive dimensions, when declared with a primitive `(geometry ...)`.
    pub base_geometry: Option<PrimitiveDimensions>,
    /// Scaled primitive dimensions after applying `effective_scale`.
    pub scaled_geometry: Option<PrimitiveDimensions>,
    /// Optional explicit unscaled `:mass` [kg] before frame scaling.
    pub base_mass_kg: Option<f64>,
    /// Explicit `:mass` after applying `effective_scale.mass_scale` [kg].
    pub scaled_mass_kg: Option<f64>,
    /// Optional explicit unscaled `:inertia` `[Ixx, Iyy, Izz]` [kg*m^2].
    pub base_inertia_kg_m2: Option<[f64; 3]>,
    /// Explicit `:inertia` after applying `effective_scale` [kg*m^2].
    pub scaled_inertia_kg_m2: Option<[f64; 3]>,
    /// `true` iff declared with `:mocap true`.
    pub is_mocap: bool,
}

/// Extracted metadata for each emitted `(joint ...)`.
#[derive(Debug, Clone, PartialEq)]
pub struct JointAuthoringRecord {
    /// Qualified joint name.
    pub name: String,
    /// Resolved default class name.
    pub class: String,
    /// Joint kind symbol (`"fixed"`, `"revolute"`, `"prismatic"`, `"helical"`, `"ball"`, `"free"`).
    pub kind_symbol: String,
    /// Parent part name (`"root"` for ground).
    pub parent: String,
    /// Child part name.
    pub child: String,
    /// Optional scalar rest coordinate `qpos0` [rad or m].
    pub rest_value: Option<f64>,
    /// Effective compile-time scale active at this joint's declaration site.
    pub effective_scale: EffectiveScale,
}

/// Optional width hints extracted from actuator / controller / source / probe clauses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ChannelWidthHint {
    /// Optional control vector width (`:ctrl-width`).
    pub ctrl_width: Option<usize>,
    /// Optional internal activation state width (`:act-width`).
    pub act_width: Option<usize>,
    /// Optional delay / history sample buffer length (`:history-width`).
    pub history_width: Option<usize>,
}

/// Validated named `(keyframe "<name>" ...)` reset snapshot.
#[derive(Debug, Clone, PartialEq)]
pub struct Keyframe {
    /// Unique keyframe name.
    pub name: String,
    /// Simulation time [s] (defaults to `0.0`).
    pub time_s: f64,
    /// Optional generalized position vector `qpos`.
    pub qpos: Option<Vec<f64>>,
    /// Optional generalized velocity vector `qvel`.
    pub qvel: Option<Vec<f64>>,
    /// Optional actuator control vector `ctrl`.
    pub ctrl: Option<Vec<f64>>,
    /// Optional actuator internal activation vector `act`.
    pub act: Option<Vec<f64>>,
    /// Optional mocap target positions `[x0, y0, z0, ...]` [m].
    pub mpos: Option<Vec<[f64; 3]>>,
    /// Optional unit mocap target quaternions `[w0, x0, y0, z0, ...]`.
    pub mquat: Option<Vec<[f64; 4]>>,
}

impl Keyframe {
    /// Bitwise equality check across all numeric entries.
    #[must_use]
    pub fn bit_eq(&self, other: &Self) -> bool {
        self.name == other.name
            && canon_f64(self.time_s).to_bits() == canon_f64(other.time_s).to_bits()
            && opt_slice_bit_eq(self.qpos.as_deref(), other.qpos.as_deref())
            && opt_slice_bit_eq(self.qvel.as_deref(), other.qvel.as_deref())
            && opt_slice_bit_eq(self.ctrl.as_deref(), other.ctrl.as_deref())
            && opt_slice_bit_eq(self.act.as_deref(), other.act.as_deref())
            && opt_vec3_bit_eq(self.mpos.as_deref(), other.mpos.as_deref())
            && opt_quat_bit_eq(self.mquat.as_deref(), other.mquat.as_deref())
    }
}

/// Dimension contract validated by [`reset_to_keyframe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KeyframeLayout {
    /// Expected `qpos` length (`nq`).
    pub nq: usize,
    /// Expected `qvel` length (`nv`).
    pub nv: usize,
    /// Expected `ctrl` length (`nu`).
    pub nu: usize,
    /// Expected `act` length (`na`).
    pub na: usize,
    /// Expected mocap body count (`nmocap`).
    pub nmocap: usize,
}

/// Flat simulation state vector reset atomically by [`reset_to_keyframe`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FlatResetState {
    /// Simulation clock [s].
    pub time_s: f64,
    /// Generalized positions (`len == nq`).
    pub qpos: Vec<f64>,
    /// Generalized velocities (`len == nv`).
    pub qvel: Vec<f64>,
    /// Control inputs (`len == nu`).
    pub ctrl: Vec<f64>,
    /// Actuator activations (`len == na`).
    pub act: Vec<f64>,
    /// Mocap target positions (`len == nmocap`).
    pub mpos: Vec<[f64; 3]>,
    /// Mocap target unit quaternions (`len == nmocap`).
    pub mquat: Vec<[f64; 4]>,
}

/// Atomically validate and apply `keyframe` onto `target` against `layout`.
///
/// Any omitted field in `keyframe` leaves the corresponding `target` vector reset
/// to zeros (or identity `[1, 0, 0, 0]` for `mquat`, and `qpos0` for `qpos` when
/// provided). On **any** length mismatch or non-finite / non-unit value, returns
/// `Err(AuthoringError::InvalidKeyframe)` and leaves `target` completely untouched.
#[allow(clippy::too_many_lines)]
pub fn reset_to_keyframe(
    keyframe: &Keyframe,
    layout: KeyframeLayout,
    qpos0: Option<&[f64]>,
    target: &mut FlatResetState,
) -> Result<(), AuthoringError> {
    if !keyframe.time_s.is_finite() {
        return Err(AuthoringError::InvalidKeyframe {
            name: keyframe.name.clone(),
            detail: "time_s is not finite".to_owned(),
        });
    }
    if let Some(q0) = qpos0
        && (q0.len() != layout.nq || !q0.iter().all(|v| v.is_finite()))
    {
        return Err(AuthoringError::InvalidKeyframe {
            name: keyframe.name.clone(),
            detail: format!("qpos0 must be finite with length {}", layout.nq),
        });
    }
    let check_vec =
        |field: &str, opt: Option<&[f64]>, expected: usize| -> Result<(), AuthoringError> {
            if let Some(v) = opt {
                if v.len() != expected {
                    return Err(AuthoringError::InvalidKeyframe {
                        name: keyframe.name.clone(),
                        detail: format!(
                            ":{field} length {} disagrees with expected {expected}",
                            v.len()
                        ),
                    });
                }
                if !v.iter().all(|x| x.is_finite()) {
                    return Err(AuthoringError::InvalidKeyframe {
                        name: keyframe.name.clone(),
                        detail: format!(":{field} contains non-finite value"),
                    });
                }
            }
            Ok(())
        };
    check_vec("qpos", keyframe.qpos.as_deref(), layout.nq)?;
    check_vec("qvel", keyframe.qvel.as_deref(), layout.nv)?;
    check_vec("ctrl", keyframe.ctrl.as_deref(), layout.nu)?;
    check_vec("act", keyframe.act.as_deref(), layout.na)?;

    if let Some(mp) = keyframe.mpos.as_deref()
        && (mp.len() != layout.nmocap || !mp.iter().all(|p| p.iter().all(|c| c.is_finite())))
    {
        return Err(AuthoringError::InvalidKeyframe {
            name: keyframe.name.clone(),
            detail: format!(":mpos must have {} finite 3-vectors", layout.nmocap),
        });
    }
    if let Some(mq) = keyframe.mquat.as_deref() {
        if mq.len() != layout.nmocap {
            return Err(AuthoringError::InvalidKeyframe {
                name: keyframe.name.clone(),
                detail: format!(
                    ":mquat length {} disagrees with expected {}",
                    mq.len(),
                    layout.nmocap
                ),
            });
        }
        for &q in mq {
            let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
            if !q.iter().all(|c| c.is_finite()) || (n2 - 1.0_f64).abs() > QUAT_NORM_SQ_TOL {
                return Err(AuthoringError::InvalidKeyframe {
                    name: keyframe.name.clone(),
                    detail: ":mquat entry is not a finite unit quaternion".to_owned(),
                });
            }
        }
    }

    // Build complete replacement before mutating `target`.
    let qpos = match (&keyframe.qpos, qpos0) {
        (Some(v), _) => v.iter().map(|&x| canon_f64(x)).collect(),
        (None, Some(q0)) => q0.iter().map(|&x| canon_f64(x)).collect(),
        (None, None) => vec![0.0_f64; layout.nq],
    };
    let qvel = keyframe.qvel.as_ref().map_or_else(
        || vec![0.0_f64; layout.nv],
        |v| v.iter().map(|&x| canon_f64(x)).collect(),
    );
    let ctrl = keyframe.ctrl.as_ref().map_or_else(
        || vec![0.0_f64; layout.nu],
        |v| v.iter().map(|&x| canon_f64(x)).collect(),
    );
    let act = keyframe.act.as_ref().map_or_else(
        || vec![0.0_f64; layout.na],
        |v| v.iter().map(|&x| canon_f64(x)).collect(),
    );
    let mpos = keyframe.mpos.as_ref().map_or_else(
        || vec![[0.0_f64; 3]; layout.nmocap],
        |v| v.iter().map(|&p| canon_vec3(p)).collect(),
    );
    let mquat = keyframe.mquat.as_ref().map_or_else(
        || vec![[1.0_f64, 0.0_f64, 0.0_f64, 0.0_f64]; layout.nmocap],
        |v| v.iter().map(|&q| canon_quat(q)).collect(),
    );

    *target = FlatResetState {
        time_s: canon_f64(keyframe.time_s),
        qpos,
        qvel,
        ctrl,
        act,
        mpos,
        mquat,
    };
    Ok(())
}

/// Validated descriptor for a world-anchored `:mocap true` kinematic target body.
#[derive(Debug, Clone, PartialEq)]
pub struct MocapBodyDescriptor {
    /// Qualified part name.
    pub name: String,
    /// Initial world-frame pose.
    pub initial_pose: Se3Transform,
    /// Whether pose updates wake contacting sleeping islands (`true` by default).
    pub wakes_sleeping: bool,
    /// Effective compile-time frame scaling active at this body.
    pub effective_scale: EffectiveScale,
}

impl MocapBodyDescriptor {
    /// Initialize runtime [`MocapTargetState`] at `initial_pose` with `dirty_wake = false`.
    #[must_use]
    pub fn initial_state(&self) -> MocapTargetState {
        MocapTargetState {
            pose: self.initial_pose,
            wakes_sleeping: self.wakes_sleeping,
            dirty_wake: false,
        }
    }

    /// Bitwise equality check.
    #[must_use]
    pub fn bit_eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.initial_pose.bit_eq(&other.initial_pose)
            && self.wakes_sleeping == other.wakes_sleeping
            && self.effective_scale.bit_eq(&other.effective_scale)
    }
}

/// Live runtime state of one `:mocap true` kinematic target body.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MocapTargetState {
    /// Current target world-frame pose.
    pub pose: Se3Transform,
    /// Whether modifying the pose raises `dirty_wake` for sleeping islands.
    pub wakes_sleeping: bool,
    /// Set to `true` whenever [`Self::set_pose`] changes the pose bitwise.
    pub dirty_wake: bool,
}

impl MocapTargetState {
    /// Update target pose; validates finiteness and normalizes non-zero quaternion.
    /// Returns `Ok(true)` iff the pose changed bitwise (raising `dirty_wake` when
    /// `self.wakes_sleeping` is enabled). Atomic: unchanged on `Err`.
    pub fn set_pose(
        &mut self,
        body_name: &str,
        pos_m: [f64; 3],
        quat: [f64; 4],
    ) -> Result<bool, AuthoringError> {
        let next = Se3Transform::from_pos_quat(pos_m, quat, body_name).map_err(|e| {
            AuthoringError::InvalidMocap {
                body: body_name.to_owned(),
                detail: e.to_string(),
            }
        })?;
        let changed = !self.pose.bit_eq(&next);
        self.pose = next;
        if changed && self.wakes_sleeping {
            self.dirty_wake = true;
        }
        Ok(changed)
    }

    /// Clear `dirty_wake` after the contact / island sleep solver consumes it.
    pub fn clear_wake(&mut self) {
        self.dirty_wake = false;
    }

    /// Bitwise equality check.
    #[must_use]
    pub fn bit_eq(&self, other: &Self) -> bool {
        self.pose.bit_eq(&other.pose)
            && self.wakes_sleeping == other.wakes_sleeping
            && self.dirty_wake == other.dirty_wake
    }
}

/// Complete result of compiling authoring sugar into canonical `.fsim`.
#[derive(Debug, Clone)]
pub struct ExpandedAssembly {
    /// Top-level assembly name.
    pub name: String,
    /// Expanded canonical `(assembly ...)` AST (all authoring meta-elements compiled away).
    pub canonical_ast: Node,
    /// Canonical printed S-expression (`sexpr::print_checked(&canonical_ast)`).
    pub canonical_source: String,
    /// BLAKE3 digest of `canonical_source.as_bytes()`.
    pub canonical_hash: ContentHash,
    /// Extracted part metadata keyed by qualified part name.
    pub parts: BTreeMap<String, PartAuthoringRecord>,
    /// Declaration order of emitted parts.
    pub part_order: Vec<String>,
    /// Extracted joint metadata keyed by qualified joint name.
    pub joints: BTreeMap<String, JointAuthoringRecord>,
    /// Declaration order of emitted joints.
    pub joint_order: Vec<String>,
    /// Compiled-away frame descriptors keyed by qualified frame name.
    pub frames: BTreeMap<String, FrameDescriptor>,
    /// Compiled-away site descriptors keyed by qualified site name.
    pub sites: BTreeMap<String, SiteDescriptor>,
    /// Extracted named reset keyframes.
    pub keyframes: BTreeMap<String, Keyframe>,
    /// Extracted world-anchored `:mocap true` kinematic target bodies.
    pub mocap_bodies: BTreeMap<String, MocapBodyDescriptor>,
    /// Optional actuator / controller / source / probe width hints keyed by `(kind, name)`.
    pub channel_widths: BTreeMap<(String, String), ChannelWidthHint>,
    /// Default equality / interface active flags keyed by qualified name.
    pub equality_defaults: BTreeMap<String, bool>,
    /// Transactionally resolved `(option ...)` settings across the root assembly
    /// and all attached / replicated sub-assemblies (L4).
    pub options: AttachOptionSet,
    /// Non-fatal conflict warnings emitted under `:conflict warn|merge`.
    pub warnings: Vec<AuthoringWarning>,
}

/// Combined output of authoring expansion + full `fs-fsim` Five-Explicits admission.
pub struct AdmittedExpandedAssembly {
    /// Compiled authoring result & metadata.
    pub expanded: ExpandedAssembly,
    /// Admitted `.fsim` assembly (`DraftAssembly` + `CardStore` + `source_hash`).
    pub admitted: AdmittedAssembly,
    /// Domain-separated BLAKE3 plan digest combining canonical source & admitted draft hashes.
    pub plan_digest: ContentHash,
}

/// Compute domain-separated BLAKE3 plan digest from canonical source & optional draft hash.
#[must_use]
pub fn compute_plan_digest(
    canonical_hash: ContentHash,
    draft_hash: Option<ContentHash>,
) -> ContentHash {
    let mut payload = Vec::with_capacity(65);
    payload.extend_from_slice(&canonical_hash.0);
    match draft_hash {
        Some(dh) => {
            payload.push(1_u8);
            payload.extend_from_slice(&dh.0);
        }
        None => payload.push(0_u8),
    }
    hash_domain(PLAN_DIGEST_DOMAIN, &payload)
}

/// Return `true` when a parsed `.fsim` `(assembly ...)` AST contains any
/// compile-time authoring sugar clause (`default`, `frame`, `attach`,
/// `replicate`, `site`, `keyframe`) or authoring keyword (`:class`,
/// `:childclass`, `:mocap`).
///
/// Canonical v2 `.fsim` documents return `false`, allowing
/// [`crate::admit_assembly_source`] to bypass expansion with zero overhead and
/// byte-identical `source_hash`.
#[must_use]
pub fn ast_has_authoring_sugar(ast: &Node) -> bool {
    let NodeKind::List(root_items) = &ast.kind else {
        return false;
    };
    if root_items.len() < 3 {
        return false;
    }
    if !matches!(&root_items[0].kind, NodeKind::Symbol(s) if s == "assembly") {
        return false;
    }
    root_items[2..].iter().any(clause_has_authoring_sugar)
}

fn clause_has_authoring_sugar(node: &Node) -> bool {
    let NodeKind::List(items) = &node.kind else {
        return false;
    };
    if let Some(NodeKind::Symbol(head)) = items.first().map(|n| &n.kind) {
        if matches!(
            head.as_str(),
            "default" | "frame" | "attach" | "replicate" | "site" | "keyframe" | "option"
        ) {
            return true;
        }
        let check_scale = matches!(head.as_str(), "part" | "joint");
        if items[1..].iter().any(|n| {
            matches!(
                &n.kind,
                NodeKind::Keyword(k)
                    if matches!(k.as_str(), "class" | "childclass" | "mocap")
                        || (check_scale && matches!(k.as_str(), "scale" | "scaling" | "mass-scale"))
            )
        }) {
            return true;
        }
    }
    items.iter().any(clause_has_authoring_sugar)
}

/// Parse and expand authoring constructs (`default`, `frame`, `attach`, `replicate`,
/// `keyframe`, `site`, `:mocap`) in a `.fsim` (S-expression or JSON) source document.
///
/// Strictly pure and quarantined: sub-assemblies are loaded exclusively from `registry`.
pub fn expand_assembly_source(
    source: &str,
    registry: &SubAssemblyRegistry,
) -> Result<ExpandedAssembly, AuthoringError> {
    let ast = parse_source(source)?;
    let root_items = expect_nonempty_list(&ast, "assembly")?;
    let head = expect_symbol(&root_items[0], "assembly")?;
    if head != "assembly" || root_items.len() < 2 {
        return Err(invalid_form(
            "assembly",
            "top-level form must be (assembly \"name\" ...)",
            "wrap clauses in (assembly \"name\" ...)",
        ));
    }
    let name = expect_str(&root_items[1], "assembly.name")?.to_owned();

    // Collect top-level (default ...) inheritance tree and (option ...) settings first
    // (order-independent across siblings, so (attach ...) always resolves against the
    // root assembly's full option set).
    let mut defaults = DefaultTree::new();
    let mut root_options = AttachOptionSet::default();
    let mut body_clauses = Vec::new();
    for clause in &root_items[2..] {
        let items = expect_nonempty_list(clause, "assembly clause")?;
        let clause_head = expect_symbol(&items[0], "assembly clause")?;
        if clause_head == "default" {
            defaults.ingest_default_form(items, None)?;
        } else if clause_head == "option" {
            let parsed = parse_option_clause(items, "assembly option")?;
            resolve_attach_options(ConflictPolicy::Error, &mut root_options, &parsed).map_err(
                |error| AuthoringError::OptionConflict {
                    scope: "assembly option".to_owned(),
                    error,
                },
            )?;
            adopt_unauthored_root_options(&mut root_options, &parsed);
        } else {
            body_clauses.push(clause.clone());
        }
    }
    defaults.validate_tree()?;

    let mut ctx = ExpansionState::new(registry);
    ctx.options = root_options;
    ctx.attach_stack.push(name.clone());

    let root_scope = ScopeFrame {
        prefix: String::new(),
        suffix: String::new(),
        parent_body: None,
        world_pose: Se3Transform::identity(),
        scale: EffectiveScale::identity(),
        childclass: ROOT_DEFAULT_CLASS.to_owned(),
        conflict: ConflictPolicy::Error,
        is_attached: false,
    };

    ctx.expand_clauses(&body_clauses, &defaults, &root_scope)?;
    ctx.validate_mocap_constraints()?;

    let mut canonical_items = Vec::with_capacity(2 + ctx.emitted.len());
    canonical_items.push(Node::synthetic(NodeKind::Symbol("assembly".to_owned())));
    canonical_items.push(Node::synthetic(NodeKind::Str(name.clone())));
    canonical_items.extend(ctx.emitted);

    let canonical_ast = Node::synthetic(NodeKind::List(canonical_items));
    let canonical_source = sexpr::print_checked(&canonical_ast)?;
    let canonical_hash = hash_bytes(canonical_source.as_bytes());

    Ok(ExpandedAssembly {
        name,
        canonical_ast,
        canonical_source,
        canonical_hash,
        parts: ctx.parts,
        part_order: ctx.part_order,
        joints: ctx.joints,
        joint_order: ctx.joint_order,
        frames: ctx.frames,
        sites: ctx.sites,
        keyframes: ctx.keyframes,
        mocap_bodies: ctx.mocap_bodies,
        channel_widths: ctx.channel_widths,
        equality_defaults: ctx.equality_defaults,
        options: ctx.options,
        warnings: ctx.warnings,
    })
}

/// Expand authoring sugar and admit the resulting canonical `.fsim` document via
/// [`crate::admit_assembly_source`] (`LiteralAdmissionPolicy::Warn`).
pub fn expand_and_admit_assembly(
    source: &str,
    registry: &SubAssemblyRegistry,
    packs: &PackCatalog,
) -> Result<AdmittedExpandedAssembly, AuthoringError> {
    expand_and_admit_assembly_with_policy(source, registry, packs, LiteralAdmissionPolicy::Warn)
}

/// Expand authoring sugar and admit with an explicit [`LiteralAdmissionPolicy`].
pub fn expand_and_admit_assembly_with_policy(
    source: &str,
    registry: &SubAssemblyRegistry,
    packs: &PackCatalog,
    literal_policy: LiteralAdmissionPolicy,
) -> Result<AdmittedExpandedAssembly, AuthoringError> {
    let expanded = expand_assembly_source(source, registry)?;
    let mut admitted = crate::codec::admit_canonical_ast(
        &expanded.canonical_ast,
        packs,
        literal_policy,
    )?;
    admitted.resolved_options = expanded.options.clone();
    let plan_digest =
        compute_plan_digest(admitted.source_hash, Some(admitted.draft.content_hash()));
    Ok(AdmittedExpandedAssembly {
        expanded,
        admitted,
        plan_digest,
    })
}

// ---------------------------------------------------------------------------
// Cascading (default ...) inheritance tree
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
struct DefaultClassNode {
    parent: Option<String>,
    /// element_kind -> (keyword -> AST value node)
    props: BTreeMap<String, BTreeMap<String, Node>>,
}

#[derive(Debug, Clone)]
struct DefaultTree {
    classes: BTreeMap<String, DefaultClassNode>,
}

impl DefaultTree {
    fn new() -> Self {
        let mut classes = BTreeMap::new();
        classes.insert(ROOT_DEFAULT_CLASS.to_owned(), DefaultClassNode::default());
        Self { classes }
    }

    fn contains(&self, class: &str) -> bool {
        self.classes.contains_key(class)
    }

    #[allow(clippy::too_many_lines)]
    fn ingest_default_form(
        &mut self,
        items: &[Node],
        enclosing_parent: Option<&str>,
    ) -> Result<(), AuthoringError> {
        let scope = "default";
        let name_node = items.get(1).ok_or_else(|| {
            invalid_form(
                scope,
                "(default ...) requires a class name string",
                "write (default \"main\" ...) or (default \"arm\" :parent \"main\" ...)",
            )
        })?;
        let class_name = expect_str(name_node, "default.class")?.to_owned();
        if class_name.trim().is_empty() {
            return Err(invalid_form(
                scope,
                "default class name must be non-empty",
                "supply a non-empty class name",
            ));
        }

        let mut idx = 2_usize;
        let mut explicit_parent: Option<String> = None;
        while idx < items.len() {
            if let NodeKind::Keyword(k) = &items[idx].kind {
                if k == "parent" {
                    let val = items.get(idx + 1).ok_or_else(|| {
                        invalid_form(
                            &format!("default `{class_name}`"),
                            ":parent missing class name",
                            "provide a string after :parent",
                        )
                    })?;
                    explicit_parent = Some(expect_str(val, "default.:parent")?.to_owned());
                    idx += 2;
                } else {
                    return Err(invalid_form(
                        &format!("default `{class_name}`"),
                        format!("unknown keyword `:{k}` on default"),
                        "only :parent is accepted directly on (default ...)",
                    ));
                }
            } else {
                break;
            }
        }

        if class_name == ROOT_DEFAULT_CLASS
            && (explicit_parent.is_some() || enclosing_parent.is_some())
        {
            return Err(invalid_form(
                "default `main`",
                "root default class `main` cannot specify a parent",
                "remove :parent or move `main` to top level",
            ));
        }
        let parent = if class_name == ROOT_DEFAULT_CLASS {
            None
        } else {
            Some(
                explicit_parent
                    .or_else(|| enclosing_parent.map(str::to_owned))
                    .unwrap_or_else(|| ROOT_DEFAULT_CLASS.to_owned()),
            )
        };

        if class_name != ROOT_DEFAULT_CLASS && self.classes.contains_key(&class_name) {
            return Err(AuthoringError::DuplicateDefaultClass { class: class_name });
        }

        let mut local_props: BTreeMap<String, BTreeMap<String, Node>> = BTreeMap::new();
        let mut nested_defaults: Vec<Vec<Node>> = Vec::new();
        for sub in &items[idx..] {
            let sub_items = expect_nonempty_list(sub, &format!("default `{class_name}` entry"))?;
            let sub_head = expect_symbol(&sub_items[0], &format!("default `{class_name}` entry"))?;
            if sub_head == "default" {
                nested_defaults.push(sub_items.to_vec());
                continue;
            }
            if !DEFAULTABLE_KINDS.contains(&sub_head) {
                return Err(invalid_form(
                    &format!("default `{class_name}`"),
                    format!("unsupported default block `({sub_head} ...)`"),
                    "use part, joint, interface, source, controller, probe, site, actuator, sensor, contact, or observer",
                ));
            }
            let pairs = parse_kv_pairs(
                &sub_items[1..],
                &format!("default `{class_name}` ({sub_head})"),
            )?;
            let entry = local_props.entry(sub_head.to_owned()).or_default();
            for (k, v) in pairs {
                entry.insert(k, v);
            }
        }

        if class_name == ROOT_DEFAULT_CLASS {
            let root_entry = self.classes.entry(class_name.clone()).or_default();
            for (kind, kv) in local_props {
                let target = root_entry.props.entry(kind).or_default();
                for (k, v) in kv {
                    target.insert(k, v);
                }
            }
        } else {
            self.classes.insert(
                class_name.clone(),
                DefaultClassNode {
                    parent,
                    props: local_props,
                },
            );
        }

        for nested in nested_defaults {
            self.ingest_default_form(&nested, Some(&class_name))?;
        }
        Ok(())
    }

    fn validate_tree(&self) -> Result<(), AuthoringError> {
        for (name, node) in &self.classes {
            if let Some(p) = &node.parent
                && !self.classes.contains_key(p)
            {
                return Err(AuthoringError::UnknownDefaultClass {
                    class: p.clone(),
                    scope: format!("default `{name}` :parent"),
                });
            }
        }
        // Check cycles using deterministic order.
        for start in self.classes.keys() {
            let mut chain = vec![start.clone()];
            let mut cur = start.as_str();
            while let Some(p) = self.classes[cur].parent.as_deref() {
                if let Some(pos) = chain.iter().position(|c| c == p) {
                    let mut cycle = chain[pos..].to_vec();
                    cycle.push(p.to_owned());
                    return Err(AuthoringError::DefaultCycle { cycle });
                }
                chain.push(p.to_owned());
                cur = p;
            }
        }
        Ok(())
    }

    /// Resolve merged `(keyword -> Node)` defaults for `(class, kind)` along `main -> ... -> class`.
    fn resolve(
        &self,
        class: &str,
        kind: &str,
        scope: &str,
    ) -> Result<BTreeMap<String, Node>, AuthoringError> {
        if !self.classes.contains_key(class) {
            return Err(AuthoringError::UnknownDefaultClass {
                class: class.to_owned(),
                scope: scope.to_owned(),
            });
        }
        let mut chain = Vec::new();
        let mut cur = Some(class);
        while let Some(c) = cur {
            chain.push(c);
            cur = self.classes[c].parent.as_deref();
        }
        chain.reverse(); // root -> ... -> leaf class

        let mut merged: BTreeMap<String, Node> = BTreeMap::new();
        for c in chain {
            if let Some(kv) = self.classes[c].props.get(kind) {
                if kind == "part" {
                    let has = |key: &str| kv.iter().any(|(k, _)| k == key);
                    if has("materials") {
                        merged.remove("material");
                        merged.remove("query-temp");
                        merged.remove("query-at");
                    }
                    if has("material") {
                        merged.remove("materials");
                    }
                    if has("query-at") {
                        merged.remove("query-temp");
                    }
                    if has("query-temp") {
                        merged.remove("query-at");
                    }
                }
                for (k, v) in kv {
                    if k == "initial"
                        && let Some(prev) = merged.get(k)
                    {
                        merged.insert(k.clone(), deep_merge_kv_list(prev, v, scope)?);
                        continue;
                    }
                    merged.insert(k.clone(), v.clone());
                }
            }
        }
        Ok(merged)
    }
}

/// Deep-merge two `(:k v ...)` keyword-list nodes (`overlay` overrides `base`).
fn deep_merge_kv_list(base: &Node, overlay: &Node, scope: &str) -> Result<Node, AuthoringError> {
    let base_items = expect_nonempty_list(base, scope)?;
    let over_items = expect_nonempty_list(overlay, scope)?;
    let base_pairs = parse_kv_pairs(base_items, scope)?;
    let over_pairs = parse_kv_pairs(over_items, scope)?;
    let mut out_pairs = over_pairs;
    for (bk, bv) in base_pairs {
        if !out_pairs.iter().any(|(ok, _)| ok == &bk) {
            out_pairs.push((bk, bv));
        }
    }
    let mut flat = Vec::with_capacity(out_pairs.len() * 2);
    for (k, v) in out_pairs {
        flat.push(Node::synthetic(NodeKind::Keyword(k)));
        flat.push(v);
    }
    Ok(Node::synthetic(NodeKind::List(flat)))
}

// ---------------------------------------------------------------------------
// Scoped expansion state
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ScopeFrame {
    prefix: String,
    suffix: String,
    parent_body: Option<String>,
    world_pose: Se3Transform,
    scale: EffectiveScale,
    childclass: String,
    conflict: ConflictPolicy,
    is_attached: bool,
}

impl ScopeFrame {
    fn qualify(&self, raw: &str) -> String {
        if self.prefix.is_empty() && self.suffix.is_empty() {
            raw.to_owned()
        } else {
            format!("{}{raw}{}", self.prefix, self.suffix)
        }
    }
}

#[derive(Clone)]
struct ExpansionState<'a> {
    registry: &'a SubAssemblyRegistry,
    attach_stack: Vec<String>,
    emitted: Vec<Node>,
    emitted_index: BTreeMap<(String, String), usize>,
    parts: BTreeMap<String, PartAuthoringRecord>,
    part_order: Vec<String>,
    joints: BTreeMap<String, JointAuthoringRecord>,
    joint_order: Vec<String>,
    frames: BTreeMap<String, FrameDescriptor>,
    sites: BTreeMap<String, SiteDescriptor>,
    keyframes: BTreeMap<String, Keyframe>,
    mocap_bodies: BTreeMap<String, MocapBodyDescriptor>,
    channel_widths: BTreeMap<(String, String), ChannelWidthHint>,
    equality_defaults: BTreeMap<String, bool>,
    options: AttachOptionSet,
    warnings: Vec<AuthoringWarning>,
}

impl<'a> ExpansionState<'a> {
    fn new(registry: &'a SubAssemblyRegistry) -> Self {
        Self {
            registry,
            attach_stack: Vec::new(),
            emitted: Vec::new(),
            emitted_index: BTreeMap::new(),
            parts: BTreeMap::new(),
            part_order: Vec::new(),
            joints: BTreeMap::new(),
            joint_order: Vec::new(),
            frames: BTreeMap::new(),
            sites: BTreeMap::new(),
            keyframes: BTreeMap::new(),
            mocap_bodies: BTreeMap::new(),
            channel_widths: BTreeMap::new(),
            equality_defaults: BTreeMap::new(),
            options: AttachOptionSet::default(),
            warnings: Vec::new(),
        }
    }

    fn expand_clauses(
        &mut self,
        clauses: &[Node],
        defaults: &DefaultTree,
        scope: &ScopeFrame,
    ) -> Result<(), AuthoringError> {
        for clause in clauses {
            let items = expect_nonempty_list(clause, "clause")?;
            let head = expect_symbol(&items[0], "clause")?;
            if scope.is_attached && ASSEMBLY_HEADER_CLAUSES.contains(&head) {
                continue;
            }
            match head {
                "default" => {
                    // Late inline default ignored at root (already ingested); disallowed mid-frame.
                    return Err(invalid_form(
                        "default",
                        "(default ...) must appear directly under (assembly ...) or (sub-assembly ...)",
                        "move the (default ...) declaration to the top level of its document",
                    ));
                }
                "option" => {
                    return Err(invalid_form(
                        "option",
                        "(option ...) must appear directly under (assembly ...) or (sub-assembly ...)",
                        "move the (option ...) declaration to the top level of its document",
                    ));
                }
                "frame" => self.expand_frame(items, defaults, scope)?,
                "attach" => self.expand_attach(items, defaults, scope)?,
                "replicate" => self.expand_replicate(items, defaults, scope)?,
                "site" => self.expand_site(items, defaults, scope)?,
                "keyframe" => self.expand_keyframe(items, scope)?,
                "part" => self.expand_part(items, defaults, scope)?,
                "joint" => self.expand_joint(items, defaults, scope)?,
                "interface" | "source" | "controller" | "probe" | "requirement" | "gear-mesh"
                | "actuator" | "sensor" | "contact" | "observer" | "equality" => {
                    self.expand_generic_entity(head, items, defaults, scope)?;
                }
                _ => {
                    // Pass through assembly header clauses (`version`, `units`, `seed`, ...).
                    self.emitted.push(clause.clone());
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn expand_frame(
        &mut self,
        items: &[Node],
        defaults: &DefaultTree,
        parent_scope: &ScopeFrame,
    ) -> Result<(), AuthoringError> {
        let mut idx = 1_usize;
        let raw_name = if let Some(NodeKind::Str(s)) = items.get(1).map(|n| &n.kind) {
            idx = 2;
            Some(s.clone())
        } else {
            None
        };
        let label = raw_name.as_deref().map_or_else(
            || "frame <anonymous>".to_owned(),
            |n| format!("frame `{n}`"),
        );

        let (kv, children) = split_kv_and_children(&items[idx..], &label)?;
        check_allowed_keys(
            &kv,
            &[
                "pos",
                "quat",
                "euler",
                "childclass",
                "scale",
                "scaling",
                "mass-scale",
                "parent",
            ],
            &label,
        )?;

        let local_pose = parse_optional_se3(&kv, &label)?;
        let local_scale = parse_optional_scale(&kv, &label)?;
        let childclass = if let Some(cc) = kv_get(&kv, "childclass") {
            let name = expect_str(cc, &format!("{label} :childclass"))?.to_owned();
            if !defaults.contains(&name) {
                return Err(AuthoringError::UnknownDefaultClass {
                    class: name,
                    scope: label,
                });
            }
            name
        } else {
            parent_scope.childclass.clone()
        };

        let (base_pose, base_scale, parent_body) = if let Some(p_node) = kv_get(&kv, "parent") {
            self.resolve_anchor_node(p_node, parent_scope, &label)?
        } else {
            (
                parent_scope.world_pose,
                parent_scope.scale,
                parent_scope.parent_body.clone(),
            )
        };

        let world_pose = base_pose.compose_scaled(base_scale.length_scale, &local_pose);
        let effective_scale = base_scale.compose(&local_scale, &label)?;

        if let Some(rn) = raw_name {
            let qname = parent_scope.qualify(&rn);
            if self.frames.contains_key(&qname) {
                match parent_scope.conflict {
                    ConflictPolicy::Error => {
                        return Err(AuthoringError::NameConflict {
                            kind: "frame".to_owned(),
                            name: qname,
                            scope: label,
                        });
                    }
                    ConflictPolicy::Warn => {
                        self.warnings.push(AuthoringWarning::DuplicateNameKept {
                            kind: "frame".to_owned(),
                            name: qname.clone(),
                            scope: label,
                        });
                    }
                    ConflictPolicy::Merge => {
                        self.warnings.push(AuthoringWarning::DuplicateNameMerged {
                            kind: "frame".to_owned(),
                            name: qname.clone(),
                            scope: label,
                        });
                        self.frames.insert(
                            qname.clone(),
                            FrameDescriptor {
                                name: qname,
                                parent_body: parent_body.clone(),
                                world_pose,
                                effective_scale,
                                childclass: childclass.clone(),
                            },
                        );
                    }
                }
            } else {
                self.frames.insert(
                    qname.clone(),
                    FrameDescriptor {
                        name: qname,
                        parent_body: parent_body.clone(),
                        world_pose,
                        effective_scale,
                        childclass: childclass.clone(),
                    },
                );
            }
        }

        let child_scope = ScopeFrame {
            prefix: parent_scope.prefix.clone(),
            suffix: parent_scope.suffix.clone(),
            parent_body,
            world_pose,
            scale: effective_scale,
            childclass,
            conflict: parent_scope.conflict,
            is_attached: parent_scope.is_attached,
        };
        self.expand_clauses(children, defaults, &child_scope)
    }

    fn expand_site(
        &mut self,
        items: &[Node],
        defaults: &DefaultTree,
        scope: &ScopeFrame,
    ) -> Result<(), AuthoringError> {
        let raw_name = expect_str(
            items.get(1).ok_or_else(|| {
                invalid_form("site", "site missing name", "write (site \"name\" ...)")
            })?,
            "site.name",
        )?;
        let qname = scope.qualify(raw_name);
        let label = format!("site `{qname}`");
        let explicit = parse_kv_pairs(&items[2..], &label)?;
        let (class_name, merged) =
            merge_with_default(&explicit, defaults, &scope.childclass, "site", &label)?;
        check_allowed_keys(
            &merged,
            &["class", "parent", "pos", "quat", "euler"],
            &label,
        )?;
        let local_pose = parse_optional_se3(&merged, &label)?;
        let (base_pose, base_scale, parent_body) = if let Some(p_node) = kv_get(&merged, "parent") {
            self.resolve_anchor_node(p_node, scope, &label)?
        } else {
            (scope.world_pose, scope.scale, scope.parent_body.clone())
        };
        let world_pose = base_pose.compose_scaled(base_scale.length_scale, &local_pose);
        let desc = SiteDescriptor {
            name: qname.clone(),
            parent_body,
            world_pose,
            effective_scale: base_scale,
            class: class_name,
        };
        if self.sites.contains_key(&qname) {
            match scope.conflict {
                ConflictPolicy::Error => {
                    return Err(AuthoringError::NameConflict {
                        kind: "site".to_owned(),
                        name: qname,
                        scope: label,
                    });
                }
                ConflictPolicy::Warn => {
                    self.warnings.push(AuthoringWarning::DuplicateNameKept {
                        kind: "site".to_owned(),
                        name: qname,
                        scope: label,
                    });
                }
                ConflictPolicy::Merge => {
                    self.warnings.push(AuthoringWarning::DuplicateNameMerged {
                        kind: "site".to_owned(),
                        name: qname.clone(),
                        scope: label,
                    });
                    self.sites.insert(qname, desc);
                }
            }
        } else {
            self.sites.insert(qname, desc);
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn expand_attach(
        &mut self,
        items: &[Node],
        defaults: &DefaultTree,
        scope: &ScopeFrame,
    ) -> Result<(), AuthoringError> {
        let sub_name = expect_str(
            items.get(1).ok_or_else(|| {
                invalid_form(
                    "attach",
                    "attach missing sub-assembly name",
                    "write (attach \"sub\" :at root :prefix \"p_\")",
                )
            })?,
            "attach.sub-assembly",
        )?
        .to_owned();
        let label = format!("attach `{sub_name}`");
        let kv = parse_kv_pairs(&items[2..], &label)?;
        check_allowed_keys(
            &kv,
            &[
                "at",
                "prefix",
                "suffix",
                "pos",
                "quat",
                "euler",
                "scale",
                "scaling",
                "mass-scale",
                "childclass",
                "conflict",
            ],
            &label,
        )?;

        let (anchor_pose, anchor_scale, anchor_body) = if let Some(at_node) = kv_get(&kv, "at") {
            self.resolve_anchor_node(at_node, scope, &label)?
        } else {
            (scope.world_pose, scope.scale, scope.parent_body.clone())
        };
        let add_prefix = kv_get(&kv, "prefix")
            .map(|n| expect_str(n, &format!("{label} :prefix")))
            .transpose()?
            .unwrap_or("");
        let add_suffix = kv_get(&kv, "suffix")
            .map(|n| expect_str(n, &format!("{label} :suffix")))
            .transpose()?
            .unwrap_or("");
        let local_pose = parse_optional_se3(&kv, &label)?;
        let local_scale = parse_optional_scale(&kv, &label)?;
        let conflict = kv_get(&kv, "conflict")
            .map(|n| {
                ConflictPolicy::parse(expect_symbol(n, &format!("{label} :conflict"))?, &label)
            })
            .transpose()?
            .unwrap_or(scope.conflict);
        let childclass = kv_get(&kv, "childclass")
            .map(|n| expect_str(n, &format!("{label} :childclass")).map(str::to_owned))
            .transpose()?;

        // Cycle check BEFORE parsing or recursing.
        if let Some(pos) = self.attach_stack.iter().position(|n| n == &sub_name) {
            let mut cycle = self.attach_stack[pos..].to_vec();
            cycle.push(sub_name);
            return Err(AuthoringError::AttachCycle { cycle });
        }
        if self.attach_stack.len() >= MAX_ATTACH_DEPTH {
            return Err(AuthoringError::AttachDepthExceeded {
                depth: self.attach_stack.len() + 1,
                max_depth: MAX_ATTACH_DEPTH,
            });
        }

        let sub_src =
            self.registry
                .get(&sub_name)
                .ok_or_else(|| AuthoringError::UnknownSubAssembly {
                    name: sub_name.clone(),
                    scope: label.clone(),
                })?;
        let sub_ast = parse_source(sub_src)?;
        let sub_clauses = extract_subassembly_clauses(&sub_ast, &label)?;

        self.attach_stack.push(sub_name);
        let res = self.attach_clauses(
            sub_clauses,
            defaults,
            scope,
            AttachParams {
                anchor_pose,
                anchor_scale,
                anchor_body,
                local_pose,
                local_scale,
                add_prefix,
                add_suffix,
                childclass_override: childclass.as_deref(),
                conflict,
                label: &label,
            },
        );
        self.attach_stack.pop();
        res
    }

    /// Expand `(replicate ...)` **directly on top of [`Self::attach_clauses`]**
    /// (zero duplicated namespacing, conflict, or `SE(3)` transform logic).
    #[allow(clippy::too_many_lines)]
    fn expand_replicate(
        &mut self,
        items: &[Node],
        defaults: &DefaultTree,
        scope: &ScopeFrame,
    ) -> Result<(), AuthoringError> {
        let mut idx = 1_usize;
        let named_sub = if let Some(NodeKind::Str(s)) = items.get(1).map(|n| &n.kind) {
            idx = 2;
            Some(s.clone())
        } else {
            None
        };
        let label = named_sub
            .as_deref()
            .map_or_else(|| "replicate".to_owned(), |n| format!("replicate `{n}`"));

        let (kv, inline_children) = split_kv_and_children(&items[idx..], &label)?;
        check_allowed_keys(
            &kv,
            &[
                "count",
                "offset",
                "euler",
                "sep",
                "prefix",
                "at",
                "childclass",
                "conflict",
                "scale",
                "scaling",
                "mass-scale",
            ],
            &label,
        )?;

        let count_node = kv_get(&kv, "count").ok_or_else(|| {
            invalid_form(
                &label,
                "replicate missing required :count",
                "add :count <non-negative integer>",
            )
        })?;
        let count = match count_node.kind {
            NodeKind::Int(n) if n >= 0 => {
                let u = n as usize;
                if u > MAX_REPLICATE_COUNT {
                    return Err(invalid_form(
                        &label,
                        format!(":count {u} exceeds cap {MAX_REPLICATE_COUNT}"),
                        "use a smaller repetition count",
                    ));
                }
                u
            }
            _ => {
                return Err(invalid_form(
                    &label,
                    ":count must be a non-negative integer",
                    "supply an integer like :count 10",
                ));
            }
        };

        let offset = kv_get(&kv, "offset")
            .map(|n| parse_length_vec3(n, &format!("{label} :offset")))
            .transpose()?
            .unwrap_or([0.0_f64; 3]);
        let euler = kv_get(&kv, "euler")
            .map(|n| parse_angle_vec3(n, &format!("{label} :euler")))
            .transpose()?
            .unwrap_or([0.0_f64; 3]);
        let sep = kv_get(&kv, "sep")
            .map(|n| expect_str(n, &format!("{label} :sep")))
            .transpose()?
            .unwrap_or("_");
        let add_prefix = kv_get(&kv, "prefix")
            .map(|n| expect_str(n, &format!("{label} :prefix")))
            .transpose()?
            .unwrap_or("");
        let (anchor_pose, anchor_scale, anchor_body) = if let Some(at_node) = kv_get(&kv, "at") {
            self.resolve_anchor_node(at_node, scope, &label)?
        } else {
            (scope.world_pose, scope.scale, scope.parent_body.clone())
        };
        let local_scale = parse_optional_scale(&kv, &label)?;
        let conflict = kv_get(&kv, "conflict")
            .map(|n| {
                ConflictPolicy::parse(expect_symbol(n, &format!("{label} :conflict"))?, &label)
            })
            .transpose()?
            .unwrap_or(scope.conflict);
        let childclass = kv_get(&kv, "childclass")
            .map(|n| expect_str(n, &format!("{label} :childclass")).map(str::to_owned))
            .transpose()?;

        if named_sub.is_some() && !inline_children.is_empty() {
            return Err(invalid_form(
                &label,
                "cannot combine a named sub-assembly with inline child forms",
                "either pass a sub-assembly name or inline child clauses, not both",
            ));
        }

        // Resolve source clauses (either from registry via cycle guard, or inline children).
        let owned_ast: Option<Node> = if let Some(ref sub_name) = named_sub {
            if let Some(pos) = self.attach_stack.iter().position(|n| n == sub_name) {
                let mut cycle = self.attach_stack[pos..].to_vec();
                cycle.push(sub_name.clone());
                return Err(AuthoringError::AttachCycle { cycle });
            }
            let src =
                self.registry
                    .get(sub_name)
                    .ok_or_else(|| AuthoringError::UnknownSubAssembly {
                        name: sub_name.clone(),
                        scope: label.clone(),
                    })?;
            Some(parse_source(src)?)
        } else {
            None
        };
        let template_clauses: &[Node] = match owned_ast.as_ref() {
            Some(ast) => extract_subassembly_clauses(ast, &label)?,
            None => inline_children,
        };

        if count == 0 {
            return Ok(());
        }
        if self.attach_stack.len() >= MAX_ATTACH_DEPTH {
            return Err(AuthoringError::AttachDepthExceeded {
                depth: self.attach_stack.len() + 1,
                max_depth: MAX_ATTACH_DEPTH,
            });
        }

        let width = decimal_digits(count - 1);
        let pure_translation = euler
            .iter()
            .all(|&a| canon_f64(a).to_bits() == 0.0_f64.to_bits());
        let step_rot = euler_xyz_to_quat(euler);
        let mut accum_pose = Se3Transform::identity();

        if let Some(ref sub_name) = named_sub {
            self.attach_stack.push(sub_name.clone());
        }

        let result = (|| -> Result<(), AuthoringError> {
            for i in 0..count {
                let step_pose = if pure_translation {
                    let k = i as f64;
                    Se3Transform {
                        pos_m: canon_vec3([k * offset[0], k * offset[1], k * offset[2]]),
                        quat: [1.0_f64, 0.0_f64, 0.0_f64, 0.0_f64],
                    }
                } else {
                    accum_pose
                };
                let suffix = format!("{sep}{i:0width$}");
                self.attach_clauses(
                    template_clauses,
                    defaults,
                    scope,
                    AttachParams {
                        anchor_pose,
                        anchor_scale,
                        anchor_body: anchor_body.clone(),
                        local_pose: step_pose,
                        local_scale,
                        add_prefix,
                        add_suffix: &suffix,
                        childclass_override: childclass.as_deref(),
                        conflict,
                        label: &label,
                    },
                )?;
                if !pure_translation {
                    // Exact MuJoCo mjuu_frameaccum: pos += R(quat) * offset; quat = quat * step_rot.
                    let step_delta = Se3Transform {
                        pos_m: offset,
                        quat: step_rot,
                    };
                    accum_pose = accum_pose.compose(&step_delta);
                }
            }
            Ok(())
        })();

        if named_sub.is_some() {
            self.attach_stack.pop();
        }
        result
    }

    /// Shared transactional attachment engine used by BOTH `(attach ...)` and `(replicate ...)`.
    ///
    /// Stages all option merges and entity expansions into a candidate copy and commits
    /// atomically only on `Ok(())`, guaranteeing zero partial mutation on any error (L4).
    fn attach_clauses(
        &mut self,
        clauses: &[Node],
        parent_defaults: &DefaultTree,
        outer_scope: &ScopeFrame,
        params: AttachParams<'_>,
    ) -> Result<(), AuthoringError> {
        // Scope local (default ...) and (option ...) declarations to this attachment instance.
        let mut local_defaults = parent_defaults.clone();
        let mut child_options = AttachOptionSet::default();
        let mut body_clauses = Vec::new();
        for clause in clauses {
            let items = expect_nonempty_list(clause, params.label)?;
            let head = expect_symbol(&items[0], params.label)?;
            if head == "default" {
                local_defaults.ingest_default_form(items, None)?;
            } else if head == "option" {
                let parsed = parse_option_clause(items, params.label)?;
                resolve_attach_options(ConflictPolicy::Error, &mut child_options, &parsed)
                    .map_err(|error| AuthoringError::OptionConflict {
                        scope: params.label.to_owned(),
                        error,
                    })?;
                adopt_unauthored_root_options(&mut child_options, &parsed);
            } else if !ASSEMBLY_HEADER_CLAUSES.contains(&head) {
                body_clauses.push(clause.clone());
            }
        }
        local_defaults.validate_tree()?;

        let childclass = if let Some(cc) = params.childclass_override {
            if !local_defaults.contains(cc) {
                return Err(AuthoringError::UnknownDefaultClass {
                    class: cc.to_owned(),
                    scope: params.label.to_owned(),
                });
            }
            cc.to_owned()
        } else {
            outer_scope.childclass.clone()
        };

        let world_pose = params
            .anchor_pose
            .compose_scaled(params.anchor_scale.length_scale, &params.local_pose);
        let scale = params
            .anchor_scale
            .compose(&params.local_scale, params.label)?;

        let inner_scope = ScopeFrame {
            prefix: format!("{}{}", outer_scope.prefix, params.add_prefix),
            suffix: format!("{}{}", params.add_suffix, outer_scope.suffix),
            parent_body: params.anchor_body,
            world_pose,
            scale,
            childclass,
            conflict: params.conflict,
            is_attached: true,
        };

        // Transactional staging: resolve semantic options and expand clauses in a cloned
        // state, committing to `self` only after every check succeeds.
        let mut staged = self.clone();
        if child_options.authored_mask() != 0 {
            let report = resolve_attach_options(params.conflict, &mut staged.options, &child_options)
                .map_err(|error| AuthoringError::OptionConflict {
                    scope: params.label.to_owned(),
                    error,
                })?;
            for w in report.warnings {
                staged.warnings.push(AuthoringWarning::OptionResolved {
                    field: w.field,
                    message: w.message,
                    scope: params.label.to_owned(),
                });
            }
        }
        staged.expand_clauses(&body_clauses, &local_defaults, &inner_scope)?;
        *self = staged;
        Ok(())
    }

    fn resolve_anchor_node(
        &self,
        node: &Node,
        scope: &ScopeFrame,
        label: &str,
    ) -> Result<(Se3Transform, EffectiveScale, Option<String>), AuthoringError> {
        match &node.kind {
            NodeKind::Symbol(s) if s == "root" => {
                Ok((scope.world_pose, scope.scale, scope.parent_body.clone()))
            }
            NodeKind::Str(raw) => {
                // Prefer locally qualified name inside an attached sub-assembly, then exact global name.
                let qualified = scope.qualify(raw);
                for candidate in [qualified.as_str(), raw.as_str()] {
                    if let Some(fr) = self.frames.get(candidate) {
                        return Ok((fr.world_pose, fr.effective_scale, fr.parent_body.clone()));
                    }
                    if let Some(st) = self.sites.get(candidate) {
                        return Ok((st.world_pose, st.effective_scale, st.parent_body.clone()));
                    }
                    if let Some(pt) = self.parts.get(candidate) {
                        return Ok((pt.world_pose, pt.effective_scale, Some(pt.name.clone())));
                    }
                }
                Err(AuthoringError::UnknownAttachmentTarget {
                    target: raw.clone(),
                    scope: label.to_owned(),
                })
            }
            _ => Err(invalid_form(
                label,
                ":at / :parent must be symbol `root` or a string name",
                "use :at root or :at \"<part|frame|site>\"",
            )),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn expand_part(
        &mut self,
        items: &[Node],
        defaults: &DefaultTree,
        scope: &ScopeFrame,
    ) -> Result<(), AuthoringError> {
        let raw_name = expect_str(
            items.get(1).ok_or_else(|| {
                invalid_form("part", "part missing name", "write (part \"name\" ...)")
            })?,
            "part.name",
        )?;
        let qname = scope.qualify(raw_name);
        let label = format!("part `{qname}`");
        let explicit = parse_kv_pairs(&items[2..], &label)?;
        let (class_name, merged) =
            merge_with_default(&explicit, defaults, &scope.childclass, "part", &label)?;

        let local_scale = parse_optional_scale(&merged, &label)?;
        let effective_scale = scope.scale.compose(&local_scale, &label)?;

        let is_mocap = match kv_get(&merged, "mocap") {
            None => false,
            Some(n) => parse_bool_symbol(n, &format!("{label} :mocap"))?,
        };
        let base_mass_kg = kv_get(&merged, "mass")
            .map(|n| parse_positive_mass(n, &format!("{label} :mass")))
            .transpose()?;
        let base_inertia_kg_m2 = kv_get(&merged, "inertia")
            .map(|n| parse_inertia_vec3(n, &format!("{label} :inertia")))
            .transpose()?;
        let scaled_mass_kg = base_mass_kg.map(|m| effective_scale.scale_mass(m));
        let scaled_inertia_kg_m2 = base_inertia_kg_m2
            .map(|i| effective_scale.scale_diag_inertia(i, &label))
            .transpose()?;

        let mut base_geometry = None;
        let mut scaled_geometry = None;
        let mut out_pairs: Vec<(String, Node)> = Vec::with_capacity(merged.len());
        let mut world_pose = scope.world_pose;
        let mut saw_initial = false;

        for (k, v) in merged {
            match k.as_str() {
                // Strip authoring-only keywords so canonical output passes strict codec.rs admission.
                "class" | "childclass" | "mocap" | "mass" | "inertia" | "scale" | "scaling"
                | "mass-scale" | "parent" => {}
                "geometry" => {
                    let (new_geom, bg, sg) = scale_geometry_node(&v, &effective_scale, &label)?;
                    base_geometry = bg;
                    scaled_geometry = sg;
                    out_pairs.push((k, new_geom));
                }
                "initial" => {
                    saw_initial = true;
                    let (new_init, wp) =
                        transform_initial_node(&v, &scope.world_pose, &effective_scale, &label)?;
                    world_pose = wp;
                    out_pairs.push((k, new_init));
                }
                _ => out_pairs.push((k, v)),
            }
        }

        // When a part omits :initial inside a translated/rotated frame or replicate,
        // synthesize a complete canonical :initial block with exact accumulated SE(3) pose.
        if !saw_initial && !scope.world_pose.is_identity() {
            out_pairs.push(("initial".to_owned(), build_initial_node(&world_pose)?));
        }

        let emitted_node = build_named_clause("part", &qname, &out_pairs);
        let outcome =
            self.emit_named_clause("part", &qname, emitted_node, &out_pairs, scope, &label)?;
        if matches!(outcome, EmitOutcome::Inserted | EmitOutcome::Merged) {
            if matches!(outcome, EmitOutcome::Inserted) {
                self.part_order.push(qname.clone());
            }
            let record = PartAuthoringRecord {
                name: qname.clone(),
                class: class_name,
                world_pose,
                effective_scale,
                base_geometry,
                scaled_geometry,
                base_mass_kg,
                scaled_mass_kg,
                base_inertia_kg_m2,
                scaled_inertia_kg_m2,
                is_mocap,
            };
            self.parts.insert(qname.clone(), record);
            if is_mocap {
                self.mocap_bodies.insert(
                    qname.clone(),
                    MocapBodyDescriptor {
                        name: qname,
                        initial_pose: world_pose,
                        wakes_sleeping: true,
                        effective_scale,
                    },
                );
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn expand_joint(
        &mut self,
        items: &[Node],
        defaults: &DefaultTree,
        scope: &ScopeFrame,
    ) -> Result<(), AuthoringError> {
        let raw_name = expect_str(
            items.get(1).ok_or_else(|| {
                invalid_form("joint", "joint missing name", "write (joint \"name\" ...)")
            })?,
            "joint.name",
        )?;
        let qname = scope.qualify(raw_name);
        let label = format!("joint `{qname}`");
        let explicit = parse_kv_pairs(&items[2..], &label)?;
        let (class_name, merged) =
            merge_with_default(&explicit, defaults, &scope.childclass, "joint", &label)?;

        let kind_symbol = kv_get(&merged, "kind")
            .and_then(|n| match &n.kind {
                NodeKind::Symbol(s) => Some(s.clone()),
                _ => None,
            })
            .unwrap_or_else(|| "revolute".to_owned());
        let mut parent_name = "root".to_owned();
        let mut child_name = String::new();
        let mut rest_value = None;
        let mut out_pairs = Vec::with_capacity(merged.len());

        for (k, v) in merged {
            match k.as_str() {
                "class" => {}
                "parent" => match &v.kind {
                    NodeKind::Symbol(s) if s == "root" => {
                        if let Some(ref anchor) = scope.parent_body {
                            parent_name.clone_from(anchor);
                            out_pairs.push((k, Node::synthetic(NodeKind::Str(anchor.clone()))));
                        } else {
                            parent_name = "root".to_owned();
                            out_pairs.push((k, v));
                        }
                    }
                    NodeKind::Str(s) => {
                        let qp = scope.qualify(s);
                        parent_name.clone_from(&qp);
                        out_pairs.push((k, Node::synthetic(NodeKind::Str(qp))));
                    }
                    _ => out_pairs.push((k, v)),
                },
                "child" | "spring" => {
                    let s = expect_str(&v, &format!("{label} :{k}"))?;
                    let qs = scope.qualify(s);
                    if k == "child" {
                        child_name.clone_from(&qs);
                    }
                    out_pairs.push((k, Node::synthetic(NodeKind::Str(qs))));
                }
                "axis" => {
                    if scope.world_pose.is_identity_rotation() {
                        out_pairs.push((k, v));
                    } else {
                        let ax = parse_f64_vec3(&v, &format!("{label} :axis"))?;
                        let rot_ax = scope.world_pose.rotate_vec(ax);
                        out_pairs.push((k, build_f64_vec3_node(rot_ax)));
                    }
                }
                "limits" => {
                    if kind_symbol == "prismatic" && !scope.scale.is_unit_length() {
                        let s = scope.scale.uniform_length().ok_or_else(|| {
                            AuthoringError::InvalidScale {
                                scope: label.clone(),
                                detail: "prismatic joint :limits requires uniform frame scale"
                                    .to_owned(),
                            }
                        })?;
                        out_pairs.push((k, scale_length_pair(&v, s, &label)?));
                    } else {
                        out_pairs.push((k, v));
                    }
                }
                "rest" => {
                    let scaled_node = if kind_symbol == "prismatic" && !scope.scale.is_unit_length()
                    {
                        if let NodeKind::Qty { value, dims, .. } = v.kind {
                            if dims == LENGTH {
                                let s = scope.scale.uniform_length().ok_or_else(|| {
                                    AuthoringError::InvalidScale {
                                        scope: label.clone(),
                                        detail: "prismatic joint :rest requires uniform scale"
                                            .to_owned(),
                                    }
                                })?;
                                rest_value = Some(canon_f64(value * s));
                                Node::quantity(canon_f64(value * s), dims)?
                            } else {
                                rest_value = Some(canon_f64(value));
                                v
                            }
                        } else {
                            v
                        }
                    } else {
                        rest_value = match v.kind {
                            NodeKind::Qty { value, .. } | NodeKind::Float(value) => {
                                Some(canon_f64(value))
                            }
                            NodeKind::Int(iv) => Some(canon_f64(iv as f64)),
                            _ => None,
                        };
                        v
                    };
                    out_pairs.push((k, scaled_node));
                }
                _ => out_pairs.push((k, v)),
            }
        }

        let emitted_node = build_named_clause("joint", &qname, &out_pairs);
        let outcome =
            self.emit_named_clause("joint", &qname, emitted_node, &out_pairs, scope, &label)?;
        if matches!(outcome, EmitOutcome::Inserted | EmitOutcome::Merged) {
            if matches!(outcome, EmitOutcome::Inserted) {
                self.joint_order.push(qname.clone());
            }
            self.joints.insert(
                qname.clone(),
                JointAuthoringRecord {
                    name: qname,
                    class: class_name,
                    kind_symbol,
                    parent: parent_name,
                    child: child_name,
                    rest_value,
                    effective_scale: scope.scale,
                },
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn expand_generic_entity(
        &mut self,
        head: &str,
        items: &[Node],
        defaults: &DefaultTree,
        scope: &ScopeFrame,
    ) -> Result<(), AuthoringError> {
        let raw_name = expect_str(
            items.get(1).ok_or_else(|| {
                invalid_form(head, format!("{head} missing name"), "supply a string name")
            })?,
            &format!("{head}.name"),
        )?;
        let qname = scope.qualify(raw_name);
        let label = format!("{head} `{qname}`");
        let explicit = parse_kv_pairs(&items[2..], &label)?;
        let (_, merged) = merge_with_default(&explicit, defaults, &scope.childclass, head, &label)?;

        let mut widths = ChannelWidthHint::default();
        let mut eq_active: Option<bool> = None;
        let mut out_pairs = Vec::with_capacity(merged.len());

        for (k, v) in merged {
            match (head, k.as_str()) {
                (_, "class") => {}
                ("controller" | "source" | "actuator", "ctrl-width") => {
                    widths.ctrl_width =
                        Some(parse_nonneg_usize(&v, &format!("{label} :ctrl-width"))?);
                }
                ("controller" | "source" | "actuator", "act-width") => {
                    widths.act_width =
                        Some(parse_nonneg_usize(&v, &format!("{label} :act-width"))?);
                }
                ("controller" | "source" | "actuator" | "probe" | "sensor", "history-width") => {
                    widths.history_width =
                        Some(parse_nonneg_usize(&v, &format!("{label} :history-width"))?);
                }
                ("interface" | "equality", "active") => {
                    eq_active = Some(parse_bool_symbol(&v, &format!("{label} :active"))?);
                }
                // Automatic reference namespacing across every entity kind.
                ("interface", "a" | "b" | "third-body")
                | ("source", "part" | "interface")
                | ("probe", "target")
                | ("requirement", "probe")
                | ("gear-mesh", "driver" | "driven")
                | (
                    "actuator" | "sensor" | "contact" | "observer" | "equality",
                    "target" | "joint" | "site" | "part" | "body" | "a" | "b" | "geom1" | "geom2",
                ) => {
                    if let NodeKind::Str(ref s) = v.kind {
                        out_pairs.push((k, Node::synthetic(NodeKind::Str(scope.qualify(s)))));
                    } else {
                        out_pairs.push((k, v));
                    }
                }
                ("controller", "sensor" | "actuator") => {
                    if let NodeKind::List(ref pair) = v.kind
                        && pair.len() == 2
                        && let NodeKind::Str(ref part_s) = pair[0].kind
                    {
                        let rewritten = Node::synthetic(NodeKind::List(vec![
                            Node::synthetic(NodeKind::Str(scope.qualify(part_s))),
                            pair[1].clone(),
                        ]));
                        out_pairs.push((k, rewritten));
                    } else {
                        out_pairs.push((k, v));
                    }
                }
                ("probe", "position")
                    if !scope.world_pose.is_identity() || !scope.scale.is_unit_length() =>
                {
                    let p_loc = parse_length_vec3(&v, &format!("{label} :position"))?;
                    let p_scl = [
                        scope.scale.length_scale[0] * p_loc[0],
                        scope.scale.length_scale[1] * p_loc[1],
                        scope.scale.length_scale[2] * p_loc[2],
                    ];
                    let p_w = scope.world_pose.transform_point(p_scl);
                    out_pairs.push((k, build_length_vec3_node(p_w)?));
                }
                ("probe", "direction") if !scope.world_pose.is_identity_rotation() => {
                    let d_loc = parse_f64_vec3(&v, &format!("{label} :direction"))?;
                    out_pairs.push((k, build_f64_vec3_node(scope.world_pose.rotate_vec(d_loc))));
                }
                _ => out_pairs.push((k, v)),
            }
        }

        let emitted_node = build_named_clause(head, &qname, &out_pairs);
        let outcome =
            self.emit_named_clause(head, &qname, emitted_node, &out_pairs, scope, &label)?;
        if matches!(outcome, EmitOutcome::Inserted | EmitOutcome::Merged) {
            if widths.ctrl_width.is_some()
                || widths.act_width.is_some()
                || widths.history_width.is_some()
            {
                self.channel_widths
                    .insert((head.to_owned(), qname.clone()), widths);
            }
            if matches!(head, "interface" | "gear-mesh" | "equality") {
                self.equality_defaults
                    .insert(qname, eq_active.unwrap_or(true));
            }
        }
        Ok(())
    }

    fn expand_keyframe(
        &mut self,
        items: &[Node],
        scope: &ScopeFrame,
    ) -> Result<(), AuthoringError> {
        let raw_name = expect_str(
            items.get(1).ok_or_else(|| {
                invalid_form(
                    "keyframe",
                    "keyframe missing name",
                    "write (keyframe \"home\" :qpos (...))",
                )
            })?,
            "keyframe.name",
        )?;
        let qname = scope.qualify(raw_name);
        let label = format!("keyframe `{qname}`");
        let kv = parse_kv_pairs(&items[2..], &label)?;
        check_allowed_keys(
            &kv,
            &["time", "qpos", "qvel", "ctrl", "act", "mpos", "mquat"],
            &label,
        )?;
        let time_s = if let Some(tn) = kv_get(&kv, "time") {
            let t = parse_time_s(tn, &qname)?;
            canon_f64(t)
        } else {
            0.0_f64
        };
        let qpos = kv_get(&kv, "qpos")
            .map(|n| parse_f64_list(n, &qname, "qpos"))
            .transpose()?;
        let qvel = kv_get(&kv, "qvel")
            .map(|n| parse_f64_list(n, &qname, "qvel"))
            .transpose()?;
        let ctrl = kv_get(&kv, "ctrl")
            .map(|n| parse_f64_list(n, &qname, "ctrl"))
            .transpose()?;
        let act = kv_get(&kv, "act")
            .map(|n| parse_f64_list(n, &qname, "act"))
            .transpose()?;
        let mpos = kv_get(&kv, "mpos")
            .map(|n| parse_vec3_list(n, &qname, "mpos"))
            .transpose()?;
        let mquat = kv_get(&kv, "mquat")
            .map(|n| parse_quat_list(n, &qname, "mquat"))
            .transpose()?;

        if self.keyframes.contains_key(&qname) {
            match scope.conflict {
                ConflictPolicy::Error => {
                    return Err(AuthoringError::NameConflict {
                        kind: "keyframe".to_owned(),
                        name: qname,
                        scope: label,
                    });
                }
                ConflictPolicy::Warn => {
                    self.warnings.push(AuthoringWarning::DuplicateNameKept {
                        kind: "keyframe".to_owned(),
                        name: qname,
                        scope: label,
                    });
                    return Ok(());
                }
                ConflictPolicy::Merge => {
                    self.warnings.push(AuthoringWarning::DuplicateNameMerged {
                        kind: "keyframe".to_owned(),
                        name: qname.clone(),
                        scope: label,
                    });
                }
            }
        }
        self.keyframes.insert(
            qname.clone(),
            Keyframe {
                name: qname,
                time_s,
                qpos,
                qvel,
                ctrl,
                act,
                mpos,
                mquat,
            },
        );
        Ok(())
    }

    fn emit_named_clause(
        &mut self,
        kind: &str,
        qname: &str,
        node: Node,
        incoming_pairs: &[(String, Node)],
        scope: &ScopeFrame,
        label: &str,
    ) -> Result<EmitOutcome, AuthoringError> {
        let key = (kind.to_owned(), qname.to_owned());
        if let Some(&existing_idx) = self.emitted_index.get(&key) {
            match scope.conflict {
                ConflictPolicy::Error => Err(AuthoringError::NameConflict {
                    kind: kind.to_owned(),
                    name: qname.to_owned(),
                    scope: label.to_owned(),
                }),
                ConflictPolicy::Warn => {
                    self.warnings.push(AuthoringWarning::DuplicateNameKept {
                        kind: kind.to_owned(),
                        name: qname.to_owned(),
                        scope: label.to_owned(),
                    });
                    Ok(EmitOutcome::Skipped)
                }
                ConflictPolicy::Merge => {
                    let prev_items = expect_nonempty_list(&self.emitted[existing_idx], label)?;
                    let mut merged_pairs = parse_kv_pairs(&prev_items[2..], label)?;
                    for (ik, iv) in incoming_pairs {
                        if let Some(slot) = merged_pairs.iter_mut().find(|(ek, _)| ek == ik) {
                            slot.1 = iv.clone();
                        } else {
                            merged_pairs.push((ik.clone(), iv.clone()));
                        }
                    }
                    self.emitted[existing_idx] = build_named_clause(kind, qname, &merged_pairs);
                    self.warnings.push(AuthoringWarning::DuplicateNameMerged {
                        kind: kind.to_owned(),
                        name: qname.to_owned(),
                        scope: label.to_owned(),
                    });
                    Ok(EmitOutcome::Merged)
                }
            }
        } else {
            let idx = self.emitted.len();
            self.emitted.push(node);
            self.emitted_index.insert(key, idx);
            Ok(EmitOutcome::Inserted)
        }
    }

    fn validate_mocap_constraints(&self) -> Result<(), AuthoringError> {
        for j in self.joints.values() {
            if self.mocap_bodies.contains_key(&j.child)
                && (j.kind_symbol != "fixed" || j.parent != "root")
            {
                return Err(AuthoringError::InvalidMocap {
                    body: j.child.clone(),
                    detail: format!(
                        "mocap body must be world-anchored without dynamic joints (found {} joint `{}` from `{}`)",
                        j.kind_symbol, j.name, j.parent
                    ),
                });
            }
        }
        Ok(())
    }
}

struct AttachParams<'a> {
    anchor_pose: Se3Transform,
    anchor_scale: EffectiveScale,
    anchor_body: Option<String>,
    local_pose: Se3Transform,
    local_scale: EffectiveScale,
    add_prefix: &'a str,
    add_suffix: &'a str,
    childclass_override: Option<&'a str>,
    conflict: ConflictPolicy,
    label: &'a str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EmitOutcome {
    Inserted,
    Skipped,
    Merged,
}

// ---------------------------------------------------------------------------
// Geometry & initial-state scaling / SE(3) transforms
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
fn scale_geometry_node(
    geom: &Node,
    scale: &EffectiveScale,
    scope: &str,
) -> Result<
    (
        Node,
        Option<PrimitiveDimensions>,
        Option<PrimitiveDimensions>,
    ),
    AuthoringError,
> {
    let items = expect_nonempty_list(geom, &format!("{scope} :geometry"))?;
    let shape = expect_symbol(&items[0], &format!("{scope} :geometry"))?;
    let [sx, sy, sz] = scale.length_scale;

    let check_radial_iso = |shape_name: &str| -> Result<f64, AuthoringError> {
        let tol = 1.0e-15_f64 * sx.max(sy);
        if (sx - sy).abs() > tol {
            return Err(AuthoringError::InvalidScale {
                scope: scope.to_owned(),
                detail: format!(
                    "{shape_name} requires isotropic radial scale (sx == sy), got [{sx}, {sy}, {sz}]"
                ),
            });
        }
        Ok(sx)
    };

    match (shape, items.len()) {
        ("box", 4) => {
            let lx = parse_length_qty(&items[1], &format!("{scope} box.lx"))?;
            let ly = parse_length_qty(&items[2], &format!("{scope} box.ly"))?;
            let lz = parse_length_qty(&items[3], &format!("{scope} box.lz"))?;
            let base = PrimitiveDimensions::Box { lx, ly, lz };
            let scaled = PrimitiveDimensions::Box {
                lx: canon_f64(lx * sx),
                ly: canon_f64(ly * sy),
                lz: canon_f64(lz * sz),
            };
            let out = if scale.is_unit_length() {
                geom.clone()
            } else {
                Node::synthetic(NodeKind::List(vec![
                    Node::synthetic(NodeKind::Symbol("box".to_owned())),
                    Node::quantity(canon_f64(lx * sx), LENGTH)?,
                    Node::quantity(canon_f64(ly * sy), LENGTH)?,
                    Node::quantity(canon_f64(lz * sz), LENGTH)?,
                ]))
            };
            Ok((out, Some(base), Some(scaled)))
        }
        ("cylinder", 3) => {
            let r = parse_length_qty(&items[1], &format!("{scope} cylinder.r"))?;
            let h = parse_length_qty(&items[2], &format!("{scope} cylinder.h"))?;
            let sr = check_radial_iso("cylinder")?;
            let base = PrimitiveDimensions::Cylinder {
                radius: r,
                height: h,
            };
            let scaled = PrimitiveDimensions::Cylinder {
                radius: canon_f64(r * sr),
                height: canon_f64(h * sz),
            };
            let out = if scale.is_unit_length() {
                geom.clone()
            } else {
                Node::synthetic(NodeKind::List(vec![
                    Node::synthetic(NodeKind::Symbol("cylinder".to_owned())),
                    Node::quantity(canon_f64(r * sr), LENGTH)?,
                    Node::quantity(canon_f64(h * sz), LENGTH)?,
                ]))
            };
            Ok((out, Some(base), Some(scaled)))
        }
        ("sphere", 2) => {
            let r = parse_length_qty(&items[1], &format!("{scope} sphere.r"))?;
            let s = scale
                .uniform_length()
                .ok_or_else(|| AuthoringError::InvalidScale {
                    scope: scope.to_owned(),
                    detail: format!("sphere requires uniform scale, got [{sx}, {sy}, {sz}]"),
                })?;
            let base = PrimitiveDimensions::Sphere { radius: r };
            let scaled = PrimitiveDimensions::Sphere {
                radius: canon_f64(r * s),
            };
            let out = if scale.is_unit_length() {
                geom.clone()
            } else {
                Node::synthetic(NodeKind::List(vec![
                    Node::synthetic(NodeKind::Symbol("sphere".to_owned())),
                    Node::quantity(canon_f64(r * s), LENGTH)?,
                ]))
            };
            Ok((out, Some(base), Some(scaled)))
        }
        ("tube", 4) => {
            let ri = parse_length_qty(&items[1], &format!("{scope} tube.ri"))?;
            let ro = parse_length_qty(&items[2], &format!("{scope} tube.ro"))?;
            let l = parse_length_qty(&items[3], &format!("{scope} tube.l"))?;
            let sr = check_radial_iso("tube")?;
            let base = PrimitiveDimensions::Tube {
                inner_radius: ri,
                outer_radius: ro,
                length: l,
            };
            let scaled = PrimitiveDimensions::Tube {
                inner_radius: canon_f64(ri * sr),
                outer_radius: canon_f64(ro * sr),
                length: canon_f64(l * sz),
            };
            let out = if scale.is_unit_length() {
                geom.clone()
            } else {
                Node::synthetic(NodeKind::List(vec![
                    Node::synthetic(NodeKind::Symbol("tube".to_owned())),
                    Node::quantity(canon_f64(ri * sr), LENGTH)?,
                    Node::quantity(canon_f64(ro * sr), LENGTH)?,
                    Node::quantity(canon_f64(l * sz), LENGTH)?,
                ]))
            };
            Ok((out, Some(base), Some(scaled)))
        }
        _ => {
            if !scale.is_unit_length() {
                return Err(AuthoringError::InvalidScale {
                    scope: scope.to_owned(),
                    detail: format!(
                        "frame scaling is not supported on generator geometry `{shape}`"
                    ),
                });
            }
            Ok((geom.clone(), None, None))
        }
    }
}

fn transform_initial_node(
    init: &Node,
    frame_pose: &Se3Transform,
    scale: &EffectiveScale,
    scope: &str,
) -> Result<(Node, Se3Transform), AuthoringError> {
    let init_scope = format!("{scope} :initial");
    let items = expect_nonempty_list(init, &init_scope)?;
    let pairs = parse_kv_pairs(items, &init_scope)?;

    let local_pos = kv_get(&pairs, "position")
        .map(|n| parse_length_vec3(n, &format!("{init_scope} :position")))
        .transpose()?
        .unwrap_or([0.0_f64; 3]);
    let local_quat = kv_get(&pairs, "orientation")
        .map(|n| parse_quat4(n, &format!("{init_scope} :orientation")))
        .transpose()?
        .unwrap_or([1.0_f64, 0.0_f64, 0.0_f64, 0.0_f64]);
    let local_se3 = Se3Transform {
        pos_m: local_pos,
        quat: local_quat,
    };
    let world_pose = frame_pose.compose_scaled(scale.length_scale, &local_se3);

    // Exact preservation of original atoms when enclosing transform & scale are identity.
    if frame_pose.is_identity() && scale.is_unit_length() {
        return Ok((init.clone(), world_pose));
    }

    let mut flat = Vec::with_capacity(pairs.len() * 2);
    for (k, v) in pairs {
        flat.push(Node::synthetic(NodeKind::Keyword(k.clone())));
        match k.as_str() {
            "position" => flat.push(build_length_vec3_node(world_pose.pos_m)?),
            "orientation" => {
                if frame_pose.is_identity_rotation() {
                    flat.push(v);
                } else {
                    flat.push(build_quat4_node(world_pose.quat));
                }
            }
            "linear-velocity" if !frame_pose.is_identity_rotation() => {
                let lv = parse_qty_vec3(&v, VELOCITY, &format!("{init_scope} :linear-velocity"))?;
                let rlv = frame_pose.rotate_vec(lv);
                flat.push(build_qty_vec3_node(rlv, VELOCITY)?);
            }
            "angular-velocity" if !frame_pose.is_identity_rotation() => {
                let av =
                    parse_qty_vec3(&v, ANG_VELOCITY, &format!("{init_scope} :angular-velocity"))?;
                let rav = frame_pose.rotate_vec(av);
                flat.push(build_qty_vec3_node(rav, ANG_VELOCITY)?);
            }
            _ => flat.push(v),
        }
    }
    Ok((Node::synthetic(NodeKind::List(flat)), world_pose))
}

fn build_initial_node(pose: &Se3Transform) -> Result<Node, AuthoringError> {
    let mut flat = Vec::with_capacity(8);
    flat.push(Node::synthetic(NodeKind::Keyword("position".to_owned())));
    flat.push(build_length_vec3_node(pose.pos_m)?);
    flat.push(Node::synthetic(NodeKind::Keyword("orientation".to_owned())));
    flat.push(build_quat4_node(pose.quat));
    flat.push(Node::synthetic(NodeKind::Keyword(
        "linear-velocity".to_owned(),
    )));
    flat.push(build_qty_vec3_node([0.0_f64; 3], VELOCITY)?);
    flat.push(Node::synthetic(NodeKind::Keyword(
        "angular-velocity".to_owned(),
    )));
    flat.push(build_qty_vec3_node([0.0_f64; 3], ANG_VELOCITY)?);
    Ok(Node::synthetic(NodeKind::List(flat)))
}

// ---------------------------------------------------------------------------
// Parsing, validation, quaternion & canonicalization helpers (no FMA)
// ---------------------------------------------------------------------------

fn parse_source(source: &str) -> Result<Node, AuthoringError> {
    let node = if source.trim_start().starts_with(['{', '[']) {
        json::parse(source)?
    } else {
        sexpr::parse(source)?
    };
    Ok(node)
}

fn extract_subassembly_clauses<'a>(
    ast: &'a Node,
    scope: &str,
) -> Result<&'a [Node], AuthoringError> {
    let items = expect_nonempty_list(ast, scope)?;
    let head = expect_symbol(&items[0], scope)?;
    match head {
        "assembly" | "sub-assembly" | "fragment" => {
            if items.len() < 2 {
                return Err(invalid_form(
                    scope,
                    format!("({head} ...) must carry a name string"),
                    "write (sub-assembly \"name\" ...)",
                ));
            }
            let _ = expect_str(&items[1], &format!("{scope}.name"))?;
            Ok(&items[2..])
        }
        other => Err(invalid_form(
            scope,
            format!(
                "sub-assembly root must be `assembly`, `sub-assembly`, or `fragment`, got `{other}`"
            ),
            "wrap sub-assembly clauses in (sub-assembly \"name\" ...)",
        )),
    }
}

fn merge_with_default(
    explicit: &[(String, Node)],
    defaults: &DefaultTree,
    inherited_childclass: &str,
    kind: &str,
    scope: &str,
) -> Result<(String, Vec<(String, Node)>), AuthoringError> {
    let class_name = if let Some(cn) = kv_get(explicit, "class") {
        expect_str(cn, &format!("{scope} :class"))?.to_owned()
    } else {
        inherited_childclass.to_owned()
    };
    let resolved = defaults.resolve(&class_name, kind, scope)?;
    if resolved.is_empty() {
        return Ok((class_name, explicit.to_vec()));
    }
    let mut out = Vec::with_capacity(explicit.len() + resolved.len());
    for (ek, ev) in explicit {
        if ek == "initial"
            && let Some(def_init) = resolved.get("initial")
        {
            out.push((ek.clone(), deep_merge_kv_list(def_init, ev, scope)?));
            continue;
        }
        out.push((ek.clone(), ev.clone()));
    }
    for (dk, dv) in resolved {
        let suppressed_by_part_override = kind == "part"
            && ((explicit.iter().any(|(ek, _)| ek == "materials")
                && matches!(dk.as_str(), "material" | "query-temp" | "query-at"))
                || (explicit.iter().any(|(ek, _)| ek == "material") && dk == "materials")
                || (explicit.iter().any(|(ek, _)| ek == "query-at") && dk == "query-temp")
                || (explicit.iter().any(|(ek, _)| ek == "query-temp") && dk == "query-at"));
        if !suppressed_by_part_override && !explicit.iter().any(|(ek, _)| ek == &dk) {
            out.push((dk, dv));
        }
    }
    Ok((class_name, out))
}

fn build_named_clause(head: &str, name: &str, pairs: &[(String, Node)]) -> Node {
    let mut items = Vec::with_capacity(2 + pairs.len() * 2);
    items.push(Node::synthetic(NodeKind::Symbol(head.to_owned())));
    items.push(Node::synthetic(NodeKind::Str(name.to_owned())));
    for (k, v) in pairs {
        items.push(Node::synthetic(NodeKind::Keyword(k.clone())));
        items.push(v.clone());
    }
    Node::synthetic(NodeKind::List(items))
}

fn split_kv_and_children<'a>(
    nodes: &'a [Node],
    scope: &str,
) -> Result<(Vec<(String, Node)>, &'a [Node]), AuthoringError> {
    let mut kv = Vec::new();
    let mut seen = BTreeSet::new();
    let mut i = 0_usize;
    while i < nodes.len() {
        if let NodeKind::Keyword(k) = &nodes[i].kind {
            let val = nodes.get(i + 1).ok_or_else(|| {
                invalid_form(
                    scope,
                    format!("unpaired keyword `:{k}`"),
                    "provide a value after every :keyword",
                )
            })?;
            if !seen.insert(k.clone()) {
                return Err(invalid_form(
                    scope,
                    format!("duplicate keyword `:{k}`"),
                    "specify each keyword at most once",
                ));
            }
            kv.push((k.clone(), val.clone()));
            i += 2;
        } else {
            break;
        }
    }
    Ok((kv, &nodes[i..]))
}

fn parse_kv_pairs(nodes: &[Node], scope: &str) -> Result<Vec<(String, Node)>, AuthoringError> {
    let (kv, rest) = split_kv_and_children(nodes, scope)?;
    if !rest.is_empty() {
        return Err(invalid_form(
            scope,
            "expected :keyword value pairs",
            "remove unexpected positional arguments or prepend a :keyword",
        ));
    }
    Ok(kv)
}

fn kv_get<'a>(pairs: &'a [(String, Node)], key: &str) -> Option<&'a Node> {
    pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn check_allowed_keys(
    pairs: &[(String, Node)],
    allowed: &[&str],
    scope: &str,
) -> Result<(), AuthoringError> {
    for (k, _) in pairs {
        if !allowed.contains(&k.as_str()) {
            return Err(invalid_form(
                scope,
                format!("unknown keyword `:{k}`"),
                format!("allowed keywords: {}", allowed.join(", ")),
            ));
        }
    }
    Ok(())
}

fn parse_optional_se3(
    pairs: &[(String, Node)],
    scope: &str,
) -> Result<Se3Transform, AuthoringError> {
    let pos_m = kv_get(pairs, "pos")
        .map(|n| parse_length_vec3(n, &format!("{scope} :pos")))
        .transpose()?
        .unwrap_or([0.0_f64; 3]);
    match (kv_get(pairs, "quat"), kv_get(pairs, "euler")) {
        (Some(_), Some(_)) => Err(AuthoringError::InvalidTransform {
            scope: scope.to_owned(),
            detail: "cannot specify both :quat and :euler".to_owned(),
        }),
        (Some(qn), None) => {
            let q = parse_quat4(qn, &format!("{scope} :quat"))?;
            Se3Transform::from_pos_quat(pos_m, q, scope)
        }
        (None, Some(en)) => {
            let e = parse_angle_vec3(en, &format!("{scope} :euler"))?;
            Se3Transform::from_pos_euler_xyz(pos_m, e, scope)
        }
        (None, None) => Ok(Se3Transform {
            pos_m: canon_vec3(pos_m),
            quat: [1.0_f64, 0.0_f64, 0.0_f64, 0.0_f64],
        }),
    }
}

fn parse_optional_scale(
    pairs: &[(String, Node)],
    scope: &str,
) -> Result<EffectiveScale, AuthoringError> {
    let length_scale = match kv_get(pairs, "scale") {
        None => [1.0_f64; 3],
        Some(n) => match &n.kind {
            NodeKind::Float(v) => [*v, *v, *v],
            NodeKind::Int(i) => {
                let v = *i as f64;
                [v, v, v]
            }
            NodeKind::Qty { value, dims, .. } if dims.is_none() => [*value, *value, *value],
            NodeKind::List(items) if items.len() == 1 => {
                let v = parse_dimensionless_f64(&items[0], &format!("{scope} :scale"))?;
                [v, v, v]
            }
            NodeKind::List(items) if items.len() == 3 => [
                parse_dimensionless_f64(&items[0], &format!("{scope} :scale[0]"))?,
                parse_dimensionless_f64(&items[1], &format!("{scope} :scale[1]"))?,
                parse_dimensionless_f64(&items[2], &format!("{scope} :scale[2]"))?,
            ],
            _ => {
                return Err(AuthoringError::InvalidScale {
                    scope: scope.to_owned(),
                    detail: ":scale must be a dimensionless positive scalar or 3-element list (sx sy sz)"
                        .to_owned(),
                });
            }
        },
    };
    let mode = kv_get(pairs, "scaling")
        .map(|n| FrameScalingMode::parse(expect_symbol(n, &format!("{scope} :scaling"))?, scope))
        .transpose()?
        .unwrap_or(FrameScalingMode::Similar);
    let explicit_mass_scale = kv_get(pairs, "mass-scale")
        .map(|n| parse_dimensionless_f64(n, &format!("{scope} :mass-scale")))
        .transpose()?;
    EffectiveScale::new(length_scale, mode, explicit_mass_scale, scope)
}

fn parse_dimensionless_f64(node: &Node, scope: &str) -> Result<f64, AuthoringError> {
    let v = match node.kind {
        NodeKind::Float(x) => x,
        NodeKind::Int(i) => i as f64,
        NodeKind::Qty { value, dims, .. } if dims.is_none() => value,
        _ => {
            return Err(AuthoringError::InvalidScale {
                scope: scope.to_owned(),
                detail: "expected dimensionless finite number".to_owned(),
            });
        }
    };
    if !v.is_finite() {
        return Err(AuthoringError::InvalidScale {
            scope: scope.to_owned(),
            detail: "non-finite numeric value".to_owned(),
        });
    }
    Ok(v)
}

fn parse_length_qty(node: &Node, scope: &str) -> Result<f64, AuthoringError> {
    match node.kind {
        NodeKind::Qty { value, dims, .. } if dims == LENGTH && value.is_finite() => Ok(value),
        _ => Err(invalid_form(
            scope,
            "expected finite length quantity [m]",
            "use a length literal such as 0.25m",
        )),
    }
}

fn parse_length_scalar(node: &Node, scope: &str) -> Result<f64, AuthoringError> {
    let v = match node.kind {
        NodeKind::Qty { value, dims, .. } if dims == LENGTH => value,
        NodeKind::Float(x) => x,
        NodeKind::Int(i) => i as f64,
        _ => {
            return Err(AuthoringError::InvalidTransform {
                scope: scope.to_owned(),
                detail: "expected length quantity [m] or bare meter number".to_owned(),
            });
        }
    };
    if !v.is_finite() {
        return Err(AuthoringError::InvalidTransform {
            scope: scope.to_owned(),
            detail: "non-finite length coordinate".to_owned(),
        });
    }
    Ok(canon_f64(v))
}

fn parse_length_vec3(node: &Node, scope: &str) -> Result<[f64; 3], AuthoringError> {
    let items = expect_nonempty_list(node, scope)?;
    if items.len() != 3 {
        return Err(AuthoringError::InvalidTransform {
            scope: scope.to_owned(),
            detail: format!("expected 3 length values, got {}", items.len()),
        });
    }
    Ok([
        parse_length_scalar(&items[0], scope)?,
        parse_length_scalar(&items[1], scope)?,
        parse_length_scalar(&items[2], scope)?,
    ])
}

fn parse_angle_vec3(node: &Node, scope: &str) -> Result<[f64; 3], AuthoringError> {
    let items = expect_nonempty_list(node, scope)?;
    if items.len() != 3 {
        return Err(AuthoringError::InvalidTransform {
            scope: scope.to_owned(),
            detail: format!("expected 3 angle values, got {}", items.len()),
        });
    }
    let mut out = [0.0_f64; 3];
    for (dst, src) in out.iter_mut().zip(items) {
        let v = match src.kind {
            NodeKind::Qty { value, dims, .. } if dims.is_none() => value,
            NodeKind::Float(x) => x,
            NodeKind::Int(i) => i as f64,
            _ => {
                return Err(AuthoringError::InvalidTransform {
                    scope: scope.to_owned(),
                    detail: "euler angle must be dimensionless (rad/deg) or bare number".to_owned(),
                });
            }
        };
        if !v.is_finite() {
            return Err(AuthoringError::InvalidTransform {
                scope: scope.to_owned(),
                detail: "non-finite euler angle".to_owned(),
            });
        }
        *dst = canon_f64(v);
    }
    Ok(out)
}

fn parse_qty_vec3(node: &Node, dims: Dims, scope: &str) -> Result<[f64; 3], AuthoringError> {
    let items = expect_nonempty_list(node, scope)?;
    if items.len() != 3 {
        return Err(AuthoringError::InvalidTransform {
            scope: scope.to_owned(),
            detail: format!("expected 3 quantities, got {}", items.len()),
        });
    }
    let mut out = [0.0_f64; 3];
    for (dst, src) in out.iter_mut().zip(items) {
        match src.kind {
            NodeKind::Qty {
                value,
                dims: actual,
                ..
            } if actual == dims && value.is_finite() => *dst = canon_f64(value),
            _ => {
                return Err(AuthoringError::InvalidTransform {
                    scope: scope.to_owned(),
                    detail: "quantity has wrong SI dimensions or is non-finite".to_owned(),
                });
            }
        }
    }
    Ok(out)
}

fn parse_f64_vec3(node: &Node, scope: &str) -> Result<[f64; 3], AuthoringError> {
    let items = expect_nonempty_list(node, scope)?;
    if items.len() != 3 {
        return Err(AuthoringError::InvalidTransform {
            scope: scope.to_owned(),
            detail: format!("expected 3-vector, got length {}", items.len()),
        });
    }
    Ok([
        expect_finite_f64(&items[0], scope)?,
        expect_finite_f64(&items[1], scope)?,
        expect_finite_f64(&items[2], scope)?,
    ])
}

fn parse_quat4(node: &Node, scope: &str) -> Result<[f64; 4], AuthoringError> {
    let items = expect_nonempty_list(node, scope)?;
    if items.len() != 4 {
        return Err(AuthoringError::InvalidTransform {
            scope: scope.to_owned(),
            detail: format!(
                "quaternion must have 4 components [w x y z], got {}",
                items.len()
            ),
        });
    }
    let raw = [
        expect_finite_f64(&items[0], scope)?,
        expect_finite_f64(&items[1], scope)?,
        expect_finite_f64(&items[2], scope)?,
        expect_finite_f64(&items[3], scope)?,
    ];
    normalize_quat(raw, scope)
}

fn parse_positive_mass(node: &Node, scope: &str) -> Result<f64, AuthoringError> {
    let v = match node.kind {
        NodeKind::Qty { value, dims, .. } if dims == MASS => value,
        NodeKind::Float(x) => x,
        NodeKind::Int(i) => i as f64,
        _ => {
            return Err(AuthoringError::InvalidScale {
                scope: scope.to_owned(),
                detail: ":mass must be a mass quantity [kg] or positive number".to_owned(),
            });
        }
    };
    if !(v.is_finite() && v > 0.0_f64) {
        return Err(AuthoringError::InvalidScale {
            scope: scope.to_owned(),
            detail: format!(":mass must be finite and > 0, got {v}"),
        });
    }
    Ok(canon_f64(v))
}

fn parse_inertia_vec3(node: &Node, scope: &str) -> Result<[f64; 3], AuthoringError> {
    let items = expect_nonempty_list(node, scope)?;
    if items.len() != 3 {
        return Err(AuthoringError::InvalidScale {
            scope: scope.to_owned(),
            detail: format!(
                ":inertia must be a 3-vector [Ixx Iyy Izz], got {}",
                items.len()
            ),
        });
    }
    let mut out = [0.0_f64; 3];
    for (dst, src) in out.iter_mut().zip(items) {
        let v = match src.kind {
            NodeKind::Qty { value, dims, .. } if dims == INERTIA => value,
            NodeKind::Float(x) => x,
            NodeKind::Int(i) => i as f64,
            _ => {
                return Err(AuthoringError::InvalidScale {
                    scope: scope.to_owned(),
                    detail: ":inertia entry must be [kg*m^2] quantity or positive number"
                        .to_owned(),
                });
            }
        };
        if !(v.is_finite() && v > 0.0_f64) {
            return Err(AuthoringError::InvalidScale {
                scope: scope.to_owned(),
                detail: format!(":inertia entry must be finite and > 0, got {v}"),
            });
        }
        *dst = canon_f64(v);
    }
    Ok(out)
}

fn parse_time_s(node: &Node, kf_name: &str) -> Result<f64, AuthoringError> {
    let v = match node.kind {
        NodeKind::Qty { value, dims, .. } if dims == TIME => value,
        NodeKind::Float(x) => x,
        NodeKind::Int(i) => i as f64,
        _ => {
            return Err(AuthoringError::InvalidKeyframe {
                name: kf_name.to_owned(),
                detail: ":time must be a time quantity [s] or finite number".to_owned(),
            });
        }
    };
    if !v.is_finite() {
        return Err(AuthoringError::InvalidKeyframe {
            name: kf_name.to_owned(),
            detail: ":time must be finite".to_owned(),
        });
    }
    Ok(v)
}

fn parse_f64_list(node: &Node, kf_name: &str, field: &str) -> Result<Vec<f64>, AuthoringError> {
    let NodeKind::List(items) = &node.kind else {
        return Err(AuthoringError::InvalidKeyframe {
            name: kf_name.to_owned(),
            detail: format!(":{field} must be a list of finite numbers"),
        });
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let v = match item.kind {
            NodeKind::Float(x) | NodeKind::Qty { value: x, .. } => x,
            NodeKind::Int(i) => i as f64,
            _ => {
                return Err(AuthoringError::InvalidKeyframe {
                    name: kf_name.to_owned(),
                    detail: format!(":{field} contains non-numeric entry"),
                });
            }
        };
        if !v.is_finite() {
            return Err(AuthoringError::InvalidKeyframe {
                name: kf_name.to_owned(),
                detail: format!(":{field} contains non-finite value"),
            });
        }
        out.push(canon_f64(v));
    }
    Ok(out)
}

fn parse_vec3_list(
    node: &Node,
    kf_name: &str,
    field: &str,
) -> Result<Vec<[f64; 3]>, AuthoringError> {
    let flat = parse_f64_list(node, kf_name, field)?;
    if !flat.len().is_multiple_of(3) {
        return Err(AuthoringError::InvalidKeyframe {
            name: kf_name.to_owned(),
            detail: format!(":{field} length {} is not a multiple of 3", flat.len()),
        });
    }
    Ok(flat
        .chunks_exact(3)
        .map(|c| canon_vec3([c[0], c[1], c[2]]))
        .collect())
}

fn parse_quat_list(
    node: &Node,
    kf_name: &str,
    field: &str,
) -> Result<Vec<[f64; 4]>, AuthoringError> {
    let flat = parse_f64_list(node, kf_name, field)?;
    if !flat.len().is_multiple_of(4) {
        return Err(AuthoringError::InvalidKeyframe {
            name: kf_name.to_owned(),
            detail: format!(":{field} length {} is not a multiple of 4", flat.len()),
        });
    }
    let mut out = Vec::with_capacity(flat.len() / 4);
    for c in flat.chunks_exact(4) {
        let q = normalize_quat([c[0], c[1], c[2], c[3]], kf_name).map_err(|_| {
            AuthoringError::InvalidKeyframe {
                name: kf_name.to_owned(),
                detail: format!(":{field} contains zero or non-finite quaternion"),
            }
        })?;
        out.push(canon_quat(q));
    }
    Ok(out)
}

fn scale_length_pair(node: &Node, s: f64, scope: &str) -> Result<Node, AuthoringError> {
    let pair = expect_nonempty_list(node, &format!("{scope} :limits"))?;
    if pair.len() != 2 {
        return Err(invalid_form(
            scope,
            ":limits must contain 2 elements (lower upper)",
            "supply (lower upper)",
        ));
    }
    let mut out = Vec::with_capacity(2);
    for item in pair {
        if let NodeKind::Qty { value, dims, .. } = item.kind
            && dims == LENGTH
        {
            out.push(Node::quantity(canon_f64(value * s), LENGTH)?);
        } else {
            out.push(item.clone());
        }
    }
    Ok(Node::synthetic(NodeKind::List(out)))
}

fn build_length_vec3_node(v: [f64; 3]) -> Result<Node, AuthoringError> {
    build_qty_vec3_node(v, LENGTH)
}

fn build_qty_vec3_node(v: [f64; 3], dims: Dims) -> Result<Node, AuthoringError> {
    Ok(Node::synthetic(NodeKind::List(vec![
        Node::quantity(canon_f64(v[0]), dims)?,
        Node::quantity(canon_f64(v[1]), dims)?,
        Node::quantity(canon_f64(v[2]), dims)?,
    ])))
}

fn build_f64_vec3_node(v: [f64; 3]) -> Node {
    Node::synthetic(NodeKind::List(vec![
        Node::synthetic(NodeKind::Float(canon_f64(v[0]))),
        Node::synthetic(NodeKind::Float(canon_f64(v[1]))),
        Node::synthetic(NodeKind::Float(canon_f64(v[2]))),
    ]))
}

fn build_quat4_node(q: [f64; 4]) -> Node {
    Node::synthetic(NodeKind::List(vec![
        Node::synthetic(NodeKind::Float(canon_f64(q[0]))),
        Node::synthetic(NodeKind::Float(canon_f64(q[1]))),
        Node::synthetic(NodeKind::Float(canon_f64(q[2]))),
        Node::synthetic(NodeKind::Float(canon_f64(q[3]))),
    ]))
}

fn parse_bool_symbol(node: &Node, scope: &str) -> Result<bool, AuthoringError> {
    match &node.kind {
        NodeKind::Symbol(s) if s == "true" => Ok(true),
        NodeKind::Symbol(s) if s == "false" => Ok(false),
        _ => Err(invalid_form(
            scope,
            "expected boolean symbol `true` or `false`",
            "write true or false",
        )),
    }
}

fn parse_nonneg_usize(node: &Node, scope: &str) -> Result<usize, AuthoringError> {
    match node.kind {
        NodeKind::Int(i) if i >= 0 => Ok(i as usize),
        _ => Err(invalid_form(
            scope,
            "expected non-negative integer",
            "supply an integer >= 0",
        )),
    }
}

fn parse_option_f64(
    node: &Node,
    expected_dims: Option<Dims>,
    positive_only: bool,
    scope: &str,
) -> Result<f64, AuthoringError> {
    let val = match node.kind {
        NodeKind::Float(x) => x,
        NodeKind::Int(i) => i as f64,
        NodeKind::Qty { value, dims, .. } => {
            if let Some(req) = expected_dims
                && dims != req
                && dims != Dims::NONE
            {
                return Err(invalid_form(
                    scope,
                    format!("incompatible SI dimensions on option value"),
                    "supply a compatible unit or dimensionless scalar",
                ));
            }
            value
        }
        _ => {
            return Err(invalid_form(
                scope,
                "expected numeric scalar for option",
                "supply a finite number",
            ));
        }
    };
    if !val.is_finite() || (positive_only && val <= 0.0) || (!positive_only && val < 0.0) {
        return Err(invalid_form(
            scope,
            format!("invalid numeric option value {val}"),
            if positive_only {
                "supply a finite value > 0"
            } else {
                "supply a finite value >= 0"
            },
        ));
    }
    Ok(canon_f64(val))
}

fn parse_option_u32(node: &Node, scope: &str) -> Result<u32, AuthoringError> {
    match node.kind {
        NodeKind::Int(i) if i >= 0 && u32::try_from(i).is_ok() => Ok(i as u32),
        _ => Err(invalid_form(
            scope,
            "expected non-negative 32-bit integer for option",
            "supply an integer in 0..=u32::MAX",
        )),
    }
}

fn parse_option_u64(node: &Node, scope: &str) -> Result<u64, AuthoringError> {
    match node.kind {
        NodeKind::Int(i) if i >= 0 => Ok(i as u64),
        _ => Err(invalid_form(
            scope,
            "expected non-negative 64-bit integer bitmask for option",
            "supply a non-negative integer flag mask",
        )),
    }
}

fn parse_option_str(node: &Node, scope: &str) -> Result<String, AuthoringError> {
    match &node.kind {
        NodeKind::Str(s) | NodeKind::Symbol(s) if !s.is_empty() => Ok(s.clone()),
        _ => Err(invalid_form(
            scope,
            "expected non-empty string or symbol for option",
            "supply a string such as \"implicitfast\"",
        )),
    }
}

fn parse_option_vec3(node: &Node, scope: &str) -> Result<[f64; 3], AuthoringError> {
    let items = expect_nonempty_list(node, scope)?;
    if items.len() != 3 {
        return Err(invalid_form(
            scope,
            format!("expected 3-element vector, got {} elements", items.len()),
            "supply (gx gy gz)",
        ));
    }
    let mut out = [0.0_f64; 3];
    for (idx, item) in items.iter().enumerate() {
        let v = match item.kind {
            NodeKind::Float(x) | NodeKind::Qty { value: x, .. } => x,
            NodeKind::Int(i) => i as f64,
            _ => {
                return Err(invalid_form(
                    scope,
                    "option vector contains non-numeric entry",
                    "supply finite numbers (gx gy gz)",
                ));
            }
        };
        if !v.is_finite() {
            return Err(invalid_form(
                scope,
                "option vector contains non-finite value",
                "supply finite numbers (gx gy gz)",
            ));
        }
        out[idx] = canon_f64(v);
    }
    Ok(out)
}

/// Parse an `(option :key val ...)` clause into an authored-tracked [`AttachOptionSet`].
fn parse_option_clause(items: &[Node], scope: &str) -> Result<AttachOptionSet, AuthoringError> {
    let kv = parse_kv_pairs(&items[1..], scope)?;
    check_allowed_keys(
        &kv,
        &[
            "timestep",
            "tolerance",
            "ls-tolerance",
            "noslip-tolerance",
            "ccd-tolerance",
            "iterations",
            "ls-iterations",
            "noslip-iterations",
            "ccd-iterations",
            "gravity",
            "integrator",
            "cone",
            "impratio",
            "enable-flags",
            "disable-flags",
        ],
        scope,
    )?;
    let mut opts = AttachOptionSet::default();
    for (k, v) in &kv {
        let fscope = format!("{scope} :{k}");
        match k.as_str() {
            "timestep" => {
                opts = opts.with_timestep(parse_option_f64(v, Some(TIME), true, &fscope)?);
            }
            "tolerance" => {
                opts = opts.with_tolerance(parse_option_f64(v, None, false, &fscope)?);
            }
            "ls-tolerance" => {
                opts = opts.with_ls_tolerance(parse_option_f64(v, None, false, &fscope)?);
            }
            "noslip-tolerance" => {
                opts = opts.with_noslip_tolerance(parse_option_f64(v, None, false, &fscope)?);
            }
            "ccd-tolerance" => {
                opts = opts.with_ccd_tolerance(parse_option_f64(v, None, false, &fscope)?);
            }
            "iterations" => {
                opts = opts.with_iterations(parse_option_u32(v, &fscope)?);
            }
            "ls-iterations" => {
                opts = opts.with_ls_iterations(parse_option_u32(v, &fscope)?);
            }
            "noslip-iterations" => {
                opts = opts.with_noslip_iterations(parse_option_u32(v, &fscope)?);
            }
            "ccd-iterations" => {
                opts = opts.with_ccd_iterations(parse_option_u32(v, &fscope)?);
            }
            "gravity" => {
                opts = opts.with_gravity(parse_option_vec3(v, &fscope)?);
            }
            "integrator" => {
                opts = opts.with_integrator(parse_option_str(v, &fscope)?);
            }
            "cone" => {
                opts = opts.with_cone(parse_option_str(v, &fscope)?);
            }
            "impratio" => {
                opts = opts.with_impratio(parse_option_f64(v, None, true, &fscope)?);
            }
            "enable-flags" => {
                opts = opts.with_enable_flags(parse_option_u64(v, &fscope)?);
            }
            "disable-flags" => {
                opts = opts.with_disable_flags(parse_option_u64(v, &fscope)?);
            }
            _ => unreachable!("checked by check_allowed_keys"),
        }
    }
    Ok(opts)
}

/// Adopt fields authored in `incoming` into `dst` where `dst` had not yet authored them
/// (used for combining multiple non-overlapping top-level `(option ...)` clauses within
/// the same document before attaching sub-assemblies).
fn adopt_unauthored_root_options(dst: &mut AttachOptionSet, incoming: &AttachOptionSet) {
    let take = |field: OptionField, dst_ref: &AttachOptionSet| {
        incoming.is_authored(field) && !dst_ref.is_authored(field)
    };
    if take(OptionField::Timestep, dst) {
        dst.timestep = incoming.timestep;
        dst.mark_authored(OptionField::Timestep);
    }
    if take(OptionField::Tolerance, dst) {
        dst.tolerance = incoming.tolerance;
        dst.mark_authored(OptionField::Tolerance);
    }
    if take(OptionField::LsTolerance, dst) {
        dst.ls_tolerance = incoming.ls_tolerance;
        dst.mark_authored(OptionField::LsTolerance);
    }
    if take(OptionField::NoslipTolerance, dst) {
        dst.noslip_tolerance = incoming.noslip_tolerance;
        dst.mark_authored(OptionField::NoslipTolerance);
    }
    if take(OptionField::CcdTolerance, dst) {
        dst.ccd_tolerance = incoming.ccd_tolerance;
        dst.mark_authored(OptionField::CcdTolerance);
    }
    if take(OptionField::Iterations, dst) {
        dst.iterations = incoming.iterations;
        dst.mark_authored(OptionField::Iterations);
    }
    if take(OptionField::LsIterations, dst) {
        dst.ls_iterations = incoming.ls_iterations;
        dst.mark_authored(OptionField::LsIterations);
    }
    if take(OptionField::NoslipIterations, dst) {
        dst.noslip_iterations = incoming.noslip_iterations;
        dst.mark_authored(OptionField::NoslipIterations);
    }
    if take(OptionField::CcdIterations, dst) {
        dst.ccd_iterations = incoming.ccd_iterations;
        dst.mark_authored(OptionField::CcdIterations);
    }
    if take(OptionField::Gravity, dst) {
        dst.gravity = incoming.gravity;
        dst.mark_authored(OptionField::Gravity);
    }
    if take(OptionField::Integrator, dst) {
        dst.integrator.clone_from(&incoming.integrator);
        dst.mark_authored(OptionField::Integrator);
    }
    if take(OptionField::Cone, dst) {
        dst.cone.clone_from(&incoming.cone);
        dst.mark_authored(OptionField::Cone);
    }
    if take(OptionField::Impratio, dst) {
        dst.impratio = incoming.impratio;
        dst.mark_authored(OptionField::Impratio);
    }
    if take(OptionField::EnableFlags, dst) {
        dst.enable_flags = incoming.enable_flags;
        dst.mark_authored(OptionField::EnableFlags);
    }
    if take(OptionField::DisableFlags, dst) {
        dst.disable_flags = incoming.disable_flags;
        dst.mark_authored(OptionField::DisableFlags);
    }
}

fn expect_nonempty_list<'a>(node: &'a Node, scope: &str) -> Result<&'a [Node], AuthoringError> {
    match &node.kind {
        NodeKind::List(v) if !v.is_empty() => Ok(v),
        _ => Err(invalid_form(
            scope,
            "expected non-empty list",
            "supply a parenthesized form (...)",
        )),
    }
}

fn expect_symbol<'a>(node: &'a Node, scope: &str) -> Result<&'a str, AuthoringError> {
    match &node.kind {
        NodeKind::Symbol(s) => Ok(s.as_str()),
        _ => Err(invalid_form(
            scope,
            "expected symbol",
            "supply a bare identifier",
        )),
    }
}

fn expect_str<'a>(node: &'a Node, scope: &str) -> Result<&'a str, AuthoringError> {
    match &node.kind {
        NodeKind::Str(s) => Ok(s.as_str()),
        _ => Err(invalid_form(
            scope,
            "expected string literal",
            "wrap the name in double quotes",
        )),
    }
}

fn expect_finite_f64(node: &Node, scope: &str) -> Result<f64, AuthoringError> {
    let v = match node.kind {
        NodeKind::Float(x) => x,
        NodeKind::Int(i) => i as f64,
        _ => {
            return Err(AuthoringError::InvalidTransform {
                scope: scope.to_owned(),
                detail: "expected finite numeric scalar".to_owned(),
            });
        }
    };
    if !v.is_finite() {
        return Err(AuthoringError::InvalidTransform {
            scope: scope.to_owned(),
            detail: "non-finite numeric scalar".to_owned(),
        });
    }
    Ok(canon_f64(v))
}

fn normalize_quat(q: [f64; 4], scope: &str) -> Result<[f64; 4], AuthoringError> {
    if !q.iter().all(|c| c.is_finite()) {
        return Err(AuthoringError::InvalidTransform {
            scope: scope.to_owned(),
            detail: "quaternion contains non-finite component".to_owned(),
        });
    }
    let norm_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !(norm_sq.is_finite() && norm_sq > 1.0e-24_f64) {
        return Err(AuthoringError::InvalidTransform {
            scope: scope.to_owned(),
            detail: "quaternion has zero norm".to_owned(),
        });
    }
    let norm = norm_sq.sqrt();
    Ok(canon_quat([
        q[0] / norm,
        q[1] / norm,
        q[2] / norm,
        q[3] / norm,
    ]))
}

#[inline]
fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    let [aw, ax, ay, az] = a;
    let [bw, bx, by, bz] = b;
    [
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ]
}

/// Convert intrinsic XYZ Euler angles `[rx, ry, rz]` [rad] to unit quaternion `[w, x, y, z]`.
#[must_use]
pub fn euler_xyz_to_quat(euler_rad: [f64; 3]) -> [f64; 4] {
    let (sx, cx) = (0.5_f64 * euler_rad[0]).sin_cos();
    let (sy, cy) = (0.5_f64 * euler_rad[1]).sin_cos();
    let (sz, cz) = (0.5_f64 * euler_rad[2]).sin_cos();
    let qx = [cx, sx, 0.0_f64, 0.0_f64];
    let qy = [cy, 0.0_f64, sy, 0.0_f64];
    let qz = [cz, 0.0_f64, 0.0_f64, sz];
    let raw = quat_mul(quat_mul(qx, qy), qz);
    let n = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2] + raw[3] * raw[3]).sqrt();
    canon_quat([raw[0] / n, raw[1] / n, raw[2] / n, raw[3] / n])
}

const fn decimal_digits(mut n: usize) -> usize {
    let mut d = 1_usize;
    while n >= 10 {
        n /= 10;
        d += 1;
    }
    d
}

fn invalid_form(scope: &str, detail: impl Into<String>, hint: impl Into<String>) -> AuthoringError {
    AuthoringError::InvalidForm {
        scope: scope.to_owned(),
        detail: detail.into(),
        hint: hint.into(),
    }
}

#[inline]
#[allow(clippy::float_cmp)]
pub(crate) fn canon_f64(x: f64) -> f64 {
    if x == 0.0_f64 { 0.0_f64 } else { x }
}

#[inline]
pub(crate) fn canon_vec3(v: [f64; 3]) -> [f64; 3] {
    [canon_f64(v[0]), canon_f64(v[1]), canon_f64(v[2])]
}

#[inline]
pub(crate) fn canon_quat(q: [f64; 4]) -> [f64; 4] {
    [
        canon_f64(q[0]),
        canon_f64(q[1]),
        canon_f64(q[2]),
        canon_f64(q[3]),
    ]
}

#[inline]
pub(crate) fn vec3_bit_eq(a: [f64; 3], b: [f64; 3]) -> bool {
    canon_f64(a[0]).to_bits() == canon_f64(b[0]).to_bits()
        && canon_f64(a[1]).to_bits() == canon_f64(b[1]).to_bits()
        && canon_f64(a[2]).to_bits() == canon_f64(b[2]).to_bits()
}

#[inline]
pub(crate) fn quat_bit_eq(a: [f64; 4], b: [f64; 4]) -> bool {
    canon_f64(a[0]).to_bits() == canon_f64(b[0]).to_bits()
        && canon_f64(a[1]).to_bits() == canon_f64(b[1]).to_bits()
        && canon_f64(a[2]).to_bits() == canon_f64(b[2]).to_bits()
        && canon_f64(a[3]).to_bits() == canon_f64(b[3]).to_bits()
}

pub(crate) fn slice_bit_eq(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| canon_f64(*x).to_bits() == canon_f64(*y).to_bits())
}

fn opt_slice_bit_eq(a: Option<&[f64]>, b: Option<&[f64]>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => slice_bit_eq(x, y),
        _ => false,
    }
}

fn opt_vec3_bit_eq(a: Option<&[[f64; 3]]>, b: Option<&[[f64; 3]]>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| vec3_bit_eq(*p, *q))
        }
        _ => false,
    }
}

fn opt_quat_bit_eq(a: Option<&[[f64; 4]]>, b: Option<&[[f64; 4]]>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| quat_bit_eq(*p, *q))
        }
        _ => false,
    }
}
