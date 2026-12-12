//! Transactional, AST-object-keyed `.fsim` `recompile` (bead
//! `frankensim-mujoco-robotics-k6d9k.26`).
//!
//! Improves on MuJoCo's destructive `mj_recompile` in two core ways:
//! 1. **Stable qualified-name keying (never array index):** saved runtime state
//!    (`qpos`, `qvel`, `act`, `ctrl`, `mocap`, `eq_active`, `history`,
//!    `warmstart`) is indexed in deterministic `BTreeMap<String, ...>` maps, so
//!    adding, removing, or reordering parts/joints mid-rollout preserves exact
//!    bit-identical (`to_bits()`) state on every surviving compatible element,
//!    initializes newly added elements to `qpos0` / default values, and cleanly
//!    resets joints whose kind or width changed.
//! 2. **Strict transactional rollback:** candidate `(new_model, new_state)` are
//!    compiled, optionally Five-Explicits admitted via `PackCatalog`, validated,
//!    and migrated to completion **before** committing. On **any** `Err` (syntax,
//!    unit, unknown default class, attach cycle, conflict, or admission failure),
//!    the live `(model, state)` remain **100% bit-unchanged**.
//!
//! When a surviving part or joint's compile-time `:scale` or `:mass-scale`
//! changed between compiles, emits [`RecompileWarning::ScaleChanged`] because
//! saved coordinates are deliberately NOT auto-rescaled.
//!
//! `#![forbid(unsafe_code)]`, `wasm32`-clean, zero `HashMap`/`HashSet`/`RefCell`,
//! and zero `.mul_add`/FMA.

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::BTreeMap;

use fs_blake3::{ContentHash, hash_domain};
use fs_scenario::assembly::draft::JointKind;

use crate::ast::NodeKind;
use crate::authoring::{
    AdmittedExpandedAssembly, AuthoringError, AuthoringWarning, EffectiveScale, ExpandedAssembly,
    Keyframe, KeyframeLayout, MocapBodyDescriptor, MocapTargetState, Se3Transform,
    SubAssemblyRegistry, canon_f64, compute_plan_digest, expand_and_admit_assembly_with_policy,
    expand_assembly_source, slice_bit_eq,
};
use crate::codec::{CodecRefusal, LiteralAdmissionPolicy, PackCatalog};

/// Domain-separation tag for [`KeyedRuntimeState::digest`].
const STATE_DIGEST_DOMAIN: &str = "frankensim.fsim.keyed_runtime_state.v1";

/// Tolerance used when detecting whether `:scale` / `:mass-scale` changed between compiles.
const SCALE_CHANGE_TOL: f64 = 1.0e-12;

/// Kinematic joint kind tracked across recompiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompiledJointKind {
    /// Zero relative degrees of freedom (`nq = 0, nv = 0`).
    Fixed,
    /// Single rotational DOF (`nq = 1, nv = 1`).
    Revolute,
    /// Single translational DOF (`nq = 1, nv = 1`).
    Prismatic,
    /// Coupled rotation and axial translation (`nq = 1, nv = 1`).
    Helical,
    /// Spherical unit-quaternion joint (`nq = 4, nv = 3`).
    Ball,
    /// Unconstrained floating 6-DOF joint (`nq = 7, nv = 6`).
    Free,
}

impl CompiledJointKind {
    /// Generalized position and velocity widths `(nq, nv)`.
    #[must_use]
    pub const fn widths(self) -> (usize, usize) {
        match self {
            Self::Fixed => (0, 0),
            Self::Revolute | Self::Prismatic | Self::Helical => (1, 1),
            Self::Ball => (4, 3),
            Self::Free => (7, 6),
        }
    }

    /// Map from canonical `fs_scenario::assembly::draft::JointKind`.
    #[must_use]
    pub const fn from_draft_kind(kind: JointKind) -> Self {
        match kind {
            JointKind::Fixed => Self::Fixed,
            JointKind::Revolute => Self::Revolute,
            JointKind::Prismatic => Self::Prismatic,
            JointKind::Helical => Self::Helical,
            JointKind::Free => Self::Free,
            JointKind::Ball => Self::Ball,
        }
    }

    /// Parse from a `.fsim` `:kind` symbol.
    pub fn parse_symbol(sym: &str, joint_name: &str) -> Result<Self, RecompileError> {
        match sym {
            "fixed" => Ok(Self::Fixed),
            "revolute" => Ok(Self::Revolute),
            "prismatic" => Ok(Self::Prismatic),
            "helical" => Ok(Self::Helical),
            "ball" => Ok(Self::Ball),
            "free" => Ok(Self::Free),
            other => Err(RecompileError::Authoring(AuthoringError::InvalidForm {
                scope: format!("joint `{joint_name}`"),
                detail: format!("unsupported joint kind `{other}`"),
                hint: "use fixed, revolute, prismatic, helical, ball, or free".to_owned(),
            })),
        }
    }
}

/// Per-part metadata captured inside a [`CompiledModelSnapshot`].
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledPartEntry {
    /// Qualified part name.
    pub name: String,
    /// Effective compile-time frame scaling.
    pub effective_scale: EffectiveScale,
    /// Initial world-frame pose.
    pub initial_pose: Se3Transform,
    /// `true` iff declared with `:mocap true`.
    pub is_mocap: bool,
}

impl CompiledPartEntry {
    /// Bitwise equality check.
    #[must_use]
    pub fn bit_eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.effective_scale.bit_eq(&other.effective_scale)
            && self.initial_pose.bit_eq(&other.initial_pose)
            && self.is_mocap == other.is_mocap
    }
}

/// Per-joint metadata captured inside a [`CompiledModelSnapshot`].
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledJointEntry {
    /// Qualified joint name (stable recompile key).
    pub name: String,
    /// Joint kinematic type.
    pub kind: CompiledJointKind,
    /// Position coordinate count.
    pub nq: usize,
    /// Velocity coordinate count.
    pub nv: usize,
    /// Default reference coordinates `qpos0` (`len == nq`).
    pub qpos0: Vec<f64>,
    /// Parent part name (`"root"` for ground).
    pub parent: String,
    /// Child part name.
    pub child: String,
    /// Effective compile-time scale active at declaration site.
    pub effective_scale: EffectiveScale,
}

impl CompiledJointEntry {
    /// Bitwise equality check.
    #[must_use]
    pub fn bit_eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.kind == other.kind
            && self.nq == other.nq
            && self.nv == other.nv
            && slice_bit_eq(&self.qpos0, &other.qpos0)
            && self.parent == other.parent
            && self.child == other.child
            && self.effective_scale.bit_eq(&other.effective_scale)
    }
}

/// Per-actuator / controller / source channel metadata captured for recompile.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledActuatorEntry {
    /// Qualified element name.
    pub name: String,
    /// Clause head (`"controller"`, `"source"`, or `"actuator"`).
    pub source_kind: String,
    /// Control vector width (`ctrl`).
    pub ctrl_width: usize,
    /// Internal activation state width (`act`).
    pub act_width: usize,
    /// Optional fixed history/delay buffer width (`None` preserves any live length).
    pub history_width: Option<usize>,
    /// Default control vector (`len == ctrl_width`).
    pub ctrl0: Vec<f64>,
    /// Default activation vector (`len == act_width`).
    pub act0: Vec<f64>,
}

impl CompiledActuatorEntry {
    /// Bitwise equality check.
    #[must_use]
    pub fn bit_eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.source_kind == other.source_kind
            && self.ctrl_width == other.ctrl_width
            && self.act_width == other.act_width
            && self.history_width == other.history_width
            && slice_bit_eq(&self.ctrl0, &other.ctrl0)
            && slice_bit_eq(&self.act0, &other.act0)
    }
}

/// Immutable compiled model descriptor keyed by stable qualified element names.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledModelSnapshot {
    /// Assembly name.
    pub assembly_name: String,
    /// Canonical expanded `.fsim` S-expression text.
    pub canonical_source: String,
    /// BLAKE3 digest of `canonical_source`.
    pub canonical_hash: ContentHash,
    /// BLAKE3 digest of admitted `DraftAssembly` when admitted against a `PackCatalog`.
    pub draft_hash: Option<ContentHash>,
    /// Domain-separated BLAKE3 plan digest.
    pub plan_digest: ContentHash,
    /// Parts keyed by qualified name.
    pub parts: BTreeMap<String, CompiledPartEntry>,
    /// Declaration order of parts.
    pub part_order: Vec<String>,
    /// Joints keyed by qualified name.
    pub joints: BTreeMap<String, CompiledJointEntry>,
    /// Declaration order of joints.
    pub joint_order: Vec<String>,
    /// Actuators / controllers / sources keyed by qualified name.
    pub actuators: BTreeMap<String, CompiledActuatorEntry>,
    /// Declaration order of actuators / controllers / sources.
    pub actuator_order: Vec<String>,
    /// Interfaces / gear meshes / equalities mapped to default `eq_active`.
    pub equalities: BTreeMap<String, bool>,
    /// History-bearing elements (actuators, controllers, sources, probes, sensors)
    /// mapped to optional fixed buffer width (`None` preserves dynamic live history).
    pub history_channels: BTreeMap<String, Option<usize>>,
    /// Extracted named reset keyframes.
    pub keyframes: BTreeMap<String, Keyframe>,
    /// Extracted world-anchored `:mocap true` kinematic target bodies.
    pub mocap_bodies: BTreeMap<String, MocapBodyDescriptor>,
    /// Declaration order of mocap bodies (matches sorted/part order).
    pub mocap_order: Vec<String>,
    /// Non-fatal authoring conflict warnings from the compile that produced this snapshot.
    pub authoring_warnings: Vec<AuthoringWarning>,
    /// Transactionally resolved L4 `(option ...)` settings for this compiled snapshot.
    pub options: crate::resolver::AttachOptionSet,
}

impl CompiledModelSnapshot {
    /// Build a snapshot from an [`ExpandedAssembly`] without card-pack admission.
    pub fn from_expanded(expanded: &ExpandedAssembly) -> Result<Self, RecompileError> {
        Self::build(expanded, None)
    }

    /// Build a snapshot from a fully admitted [`AdmittedExpandedAssembly`].
    pub fn from_admitted(admitted: &AdmittedExpandedAssembly) -> Result<Self, RecompileError> {
        Self::build(
            &admitted.expanded,
            Some(admitted.admitted.draft.content_hash()),
        )
    }

    /// Compile `.fsim` source text (with optional `PackCatalog` admission) into a snapshot.
    pub fn compile_source(
        source: &str,
        registry: &SubAssemblyRegistry,
        packs: Option<&PackCatalog>,
    ) -> Result<Self, RecompileError> {
        match packs {
            Some(p) => {
                let adm = expand_and_admit_assembly_with_policy(
                    source,
                    registry,
                    p,
                    LiteralAdmissionPolicy::Warn,
                )?;
                Self::from_admitted(&adm)
            }
            None => {
                let exp = expand_assembly_source(source, registry)?;
                Self::from_expanded(&exp)
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn build(
        expanded: &ExpandedAssembly,
        draft_hash: Option<ContentHash>,
    ) -> Result<Self, RecompileError> {
        let mut parts = BTreeMap::new();
        let mut mocap_order = Vec::new();
        for name in &expanded.part_order {
            if let Some(rec) = expanded.parts.get(name) {
                parts.insert(
                    name.clone(),
                    CompiledPartEntry {
                        name: name.clone(),
                        effective_scale: rec.effective_scale,
                        initial_pose: rec.world_pose,
                        is_mocap: rec.is_mocap,
                    },
                );
                if rec.is_mocap {
                    mocap_order.push(name.clone());
                }
            }
        }

        let mut joints = BTreeMap::new();
        for name in &expanded.joint_order {
            if let Some(rec) = expanded.joints.get(name) {
                let kind = CompiledJointKind::parse_symbol(&rec.kind_symbol, name)?;
                let (nq, nv) = kind.widths();
                let qpos0 = match kind {
                    CompiledJointKind::Fixed => Vec::new(),
                    CompiledJointKind::Revolute
                    | CompiledJointKind::Prismatic
                    | CompiledJointKind::Helical => {
                        vec![canon_f64(rec.rest_value.unwrap_or(0.0_f64))]
                    }
                    CompiledJointKind::Ball => vec![1.0_f64, 0.0_f64, 0.0_f64, 0.0_f64],
                    CompiledJointKind::Free => {
                        let pose = expanded
                            .parts
                            .get(&rec.child)
                            .map_or_else(Se3Transform::identity, |p| p.world_pose);
                        vec![
                            canon_f64(pose.pos_m[0]),
                            canon_f64(pose.pos_m[1]),
                            canon_f64(pose.pos_m[2]),
                            canon_f64(pose.quat[0]),
                            canon_f64(pose.quat[1]),
                            canon_f64(pose.quat[2]),
                            canon_f64(pose.quat[3]),
                        ]
                    }
                };
                joints.insert(
                    name.clone(),
                    CompiledJointEntry {
                        name: name.clone(),
                        kind,
                        nq,
                        nv,
                        qpos0,
                        parent: rec.parent.clone(),
                        child: rec.child.clone(),
                        effective_scale: rec.effective_scale,
                    },
                );
            }
        }

        let mut actuators = BTreeMap::new();
        let mut actuator_order = Vec::new();
        let mut equalities = expanded.equality_defaults.clone();
        let mut history_channels: BTreeMap<String, Option<usize>> = BTreeMap::new();

        if let NodeKind::List(root_items) = &expanded.canonical_ast.kind {
            for clause in root_items.iter().skip(2) {
                let NodeKind::List(items) = &clause.kind else {
                    continue;
                };
                if items.len() < 2 {
                    continue;
                }
                let (NodeKind::Symbol(head), NodeKind::Str(ename)) =
                    (&items[0].kind, &items[1].kind)
                else {
                    continue;
                };
                let hint = expanded
                    .channel_widths
                    .get(&(head.clone(), ename.clone()))
                    .copied()
                    .unwrap_or_default();
                match head.as_str() {
                    "controller" | "source" | "actuator" => {
                        let ctrl_width = hint.ctrl_width.unwrap_or(1);
                        let act_width = hint.act_width.unwrap_or(0);
                        let entry = CompiledActuatorEntry {
                            name: ename.clone(),
                            source_kind: head.clone(),
                            ctrl_width,
                            act_width,
                            history_width: hint.history_width,
                            ctrl0: vec![0.0_f64; ctrl_width],
                            act0: vec![0.0_f64; act_width],
                        };
                        if !actuators.contains_key(ename) {
                            actuator_order.push(ename.clone());
                        }
                        actuators.insert(ename.clone(), entry);
                        history_channels.insert(ename.clone(), hint.history_width);
                    }
                    "probe" | "sensor" => {
                        history_channels.insert(ename.clone(), hint.history_width);
                    }
                    "interface" | "gear-mesh" | "equality" => {
                        equalities.entry(ename.clone()).or_insert(true);
                    }
                    _ => {}
                }
            }
        }

        let plan_digest = compute_plan_digest(expanded.canonical_hash, draft_hash);
        Ok(Self {
            assembly_name: expanded.name.clone(),
            canonical_source: expanded.canonical_source.clone(),
            canonical_hash: expanded.canonical_hash,
            draft_hash,
            plan_digest,
            parts,
            part_order: expanded.part_order.clone(),
            joints,
            joint_order: expanded.joint_order.clone(),
            actuators,
            actuator_order,
            equalities,
            history_channels,
            keyframes: expanded.keyframes.clone(),
            mocap_bodies: expanded.mocap_bodies.clone(),
            mocap_order,
            authoring_warnings: expanded.warnings.clone(),
            options: expanded.options.clone(),
        })
    }

    /// Flat dimension summary matching [`crate::authoring::reset_to_keyframe`].
    #[must_use]
    pub fn keyframe_layout(&self) -> KeyframeLayout {
        let mut nq = 0_usize;
        let mut nv = 0_usize;
        for name in &self.joint_order {
            if let Some(j) = self.joints.get(name) {
                nq += j.nq;
                nv += j.nv;
            }
        }
        let mut nu = 0_usize;
        let mut na = 0_usize;
        for name in &self.actuator_order {
            if let Some(a) = self.actuators.get(name) {
                nu += a.ctrl_width;
                na += a.act_width;
            }
        }
        KeyframeLayout {
            nq,
            nv,
            nu,
            na,
            nmocap: self.mocap_order.len(),
        }
    }

    /// Construct a fresh default [`KeyedRuntimeState`] initialized to `qpos0` and zeros.
    #[must_use]
    pub fn default_state(&self) -> KeyedRuntimeState {
        let mut qpos = BTreeMap::new();
        let mut qvel = BTreeMap::new();
        let mut warmstart = BTreeMap::new();
        for (name, j) in &self.joints {
            qpos.insert(name.clone(), j.qpos0.clone());
            qvel.insert(name.clone(), vec![0.0_f64; j.nv]);
            warmstart.insert(name.clone(), vec![0.0_f64; j.nv]);
        }
        let mut ctrl = BTreeMap::new();
        let mut act = BTreeMap::new();
        for (name, a) in &self.actuators {
            ctrl.insert(name.clone(), a.ctrl0.clone());
            act.insert(name.clone(), a.act0.clone());
        }
        let mut mocap = BTreeMap::new();
        for (name, m) in &self.mocap_bodies {
            mocap.insert(name.clone(), m.initial_state());
        }
        let mut history = BTreeMap::new();
        for (name, opt_w) in &self.history_channels {
            history.insert(name.clone(), vec![0.0_f64; opt_w.unwrap_or(0)]);
        }
        KeyedRuntimeState {
            time_s: 0.0_f64,
            qpos,
            qvel,
            warmstart,
            act,
            ctrl,
            mocap,
            eq_active: self.equalities.clone(),
            history,
            qfrc_applied: BTreeMap::new(),
            xfrc_applied: BTreeMap::new(),
            jnt_plastic: BTreeMap::new(),
            tendon_plastic: BTreeMap::new(),
            flex_plastic: BTreeMap::new(),
            flex_nodes: BTreeMap::new(),
        }
    }

    /// Bitwise equality across every descriptor, hash, scale, and keyframe.
    #[must_use]
    pub fn bit_eq(&self, other: &Self) -> bool {
        self.assembly_name == other.assembly_name
            && self.canonical_source == other.canonical_source
            && self.canonical_hash == other.canonical_hash
            && self.draft_hash == other.draft_hash
            && self.plan_digest == other.plan_digest
            && self.part_order == other.part_order
            && self.joint_order == other.joint_order
            && self.actuator_order == other.actuator_order
            && self.mocap_order == other.mocap_order
            && self.equalities == other.equalities
            && self.history_channels == other.history_channels
            && self.authoring_warnings == other.authoring_warnings
            && self.options.bit_eq(&other.options)
            && map_bit_eq(&self.parts, &other.parts, CompiledPartEntry::bit_eq)
            && map_bit_eq(&self.joints, &other.joints, CompiledJointEntry::bit_eq)
            && map_bit_eq(
                &self.actuators,
                &other.actuators,
                CompiledActuatorEntry::bit_eq,
            )
            && map_bit_eq(&self.keyframes, &other.keyframes, Keyframe::bit_eq)
            && map_bit_eq(
                &self.mocap_bodies,
                &other.mocap_bodies,
                MocapBodyDescriptor::bit_eq,
            )
    }
}

/// Runtime simulation state keyed exclusively by **stable qualified element name**
/// (never array index), matching the complete MuJoCo `mjRecompileState` surface.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct KeyedRuntimeState {
    /// Simulation time [s].
    pub time_s: f64,
    /// Per-joint generalized position coordinates (`nq`).
    pub qpos: BTreeMap<String, Vec<f64>>,
    /// Per-joint generalized velocity coordinates (`nv`).
    pub qvel: BTreeMap<String, Vec<f64>>,
    /// Per-joint solver acceleration warmstart (`qacc_warmstart`, `nv`).
    pub warmstart: BTreeMap<String, Vec<f64>>,
    /// Per-actuator internal activation states (`na`).
    pub act: BTreeMap<String, Vec<f64>>,
    /// Per-actuator control inputs (`nu`).
    pub ctrl: BTreeMap<String, Vec<f64>>,
    /// Per-mocap-body kinematic target pose and wake flag.
    pub mocap: BTreeMap<String, MocapTargetState>,
    /// Per-equality / interface / gear-mesh active flags.
    pub eq_active: BTreeMap<String, bool>,
    /// Per-channel delay / history sample buffers (actuators, controllers, sources, probes, sensors).
    pub history: BTreeMap<String, Vec<f64>>,
    /// Per-joint applied external generalized forces (`nv`).
    pub qfrc_applied: BTreeMap<String, Vec<f64>>,
    /// Per-body applied external 6D wrenches `[fx, fy, fz, tx, ty, tz]`.
    pub xfrc_applied: BTreeMap<String, [f64; 6]>,
    /// Per-joint permanent plastic yield offsets (`K1`).
    pub jnt_plastic: BTreeMap<String, f64>,
    /// Per-tendon permanent plastic yield offsets (`K1`).
    pub tendon_plastic: BTreeMap<String, f64>,
    /// Per-flexcomp permanent plastic strain/crease state (`K2`/`K4`).
    pub flex_plastic: BTreeMap<String, Vec<f64>>,
    /// Per-flexcomp packed deformable nodal state `[pos | vel]`.
    pub flex_nodes: BTreeMap<String, Vec<f64>>,
}

/// Studio hot-reload status classification (MuJoCo `d713558` `ReloadStatusEvent`, `R1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReloadStatus {
    /// Hot-reload succeeded and migrated live state cleanly.
    Ok,
    /// Candidate failed to parse, validate, or admit; live state was rolled back atomically.
    Failed(String),
    /// Model layout or incompatible structural change requires a fresh simulation reset.
    RestartRequired(String),
}

impl KeyedRuntimeState {
    /// Verify every floating-point entry in `self` is finite.
    pub fn validate_finite(&self) -> Result<(), RecompileError> {
        if !self.time_s.is_finite() {
            return Err(RecompileError::InvalidLiveState {
                detail: "time_s is non-finite".to_owned(),
            });
        }
        for (map_name, map) in [
            ("qpos", &self.qpos),
            ("qvel", &self.qvel),
            ("warmstart", &self.warmstart),
            ("act", &self.act),
            ("ctrl", &self.ctrl),
            ("history", &self.history),
            ("qfrc_applied", &self.qfrc_applied),
            ("flex_plastic", &self.flex_plastic),
            ("flex_nodes", &self.flex_nodes),
        ] {
            for (k, vec) in map {
                if !vec.iter().all(|x| x.is_finite()) {
                    return Err(RecompileError::InvalidLiveState {
                        detail: format!("{map_name}[`{k}`] contains non-finite value"),
                    });
                }
            }
        }
        for (k, w) in &self.xfrc_applied {
            if !w.iter().all(|x| x.is_finite()) {
                return Err(RecompileError::InvalidLiveState {
                    detail: format!("xfrc_applied[`{k}`] contains non-finite value"),
                });
            }
        }
        for (map_name, map) in [
            ("jnt_plastic", &self.jnt_plastic),
            ("tendon_plastic", &self.tendon_plastic),
        ] {
            for (k, &v) in map {
                if !v.is_finite() {
                    return Err(RecompileError::InvalidLiveState {
                        detail: format!("{map_name}[`{k}`] contains non-finite value"),
                    });
                }
            }
        }
        for (k, m) in &self.mocap {
            if !(m.pose.pos_m.iter().all(|x| x.is_finite())
                && m.pose.quat.iter().all(|x| x.is_finite()))
            {
                return Err(RecompileError::InvalidLiveState {
                    detail: format!("mocap[`{k}`] contains non-finite pose"),
                });
            }
        }
        Ok(())
    }

    /// True iff all maps have identical keys and bitwise-equal IEEE-754 float values (`to_bits()`).
    #[must_use]
    pub fn bit_eq(&self, other: &Self) -> bool {
        canon_f64(self.time_s).to_bits() == canon_f64(other.time_s).to_bits()
            && self.eq_active == other.eq_active
            && map_vec_bit_eq(&self.qpos, &other.qpos)
            && map_vec_bit_eq(&self.qvel, &other.qvel)
            && map_vec_bit_eq(&self.warmstart, &other.warmstart)
            && map_vec_bit_eq(&self.act, &other.act)
            && map_vec_bit_eq(&self.ctrl, &other.ctrl)
            && map_vec_bit_eq(&self.history, &other.history)
            && map_vec_bit_eq(&self.qfrc_applied, &other.qfrc_applied)
            && map_vec_bit_eq(&self.flex_plastic, &other.flex_plastic)
            && map_vec_bit_eq(&self.flex_nodes, &other.flex_nodes)
            && map_bit_eq(&self.xfrc_applied, &other.xfrc_applied, |a, b| slice_bit_eq(a, b))
            && map_bit_eq(&self.jnt_plastic, &other.jnt_plastic, |a, b| {
                canon_f64(*a).to_bits() == canon_f64(*b).to_bits()
            })
            && map_bit_eq(&self.tendon_plastic, &other.tendon_plastic, |a, b| {
                canon_f64(*a).to_bits() == canon_f64(*b).to_bits()
            })
            && map_bit_eq(&self.mocap, &other.mocap, MocapTargetState::bit_eq)
    }

    /// Deterministic domain-separated BLAKE3 digest over all keys and `to_bits()` payloads.
    #[must_use]
    pub fn digest(&self) -> ContentHash {
        let mut buf = Vec::new();
        buf.extend_from_slice(&canon_f64(self.time_s).to_bits().to_le_bytes());
        hash_vec_map(b"qpos", &self.qpos, &mut buf);
        hash_vec_map(b"qvel", &self.qvel, &mut buf);
        hash_vec_map(b"warm", &self.warmstart, &mut buf);
        hash_vec_map(b"act_", &self.act, &mut buf);
        hash_vec_map(b"ctrl", &self.ctrl, &mut buf);
        hash_vec_map(b"hist", &self.history, &mut buf);
        hash_vec_map(b"qfrc", &self.qfrc_applied, &mut buf);
        hash_vec_map(b"fpla", &self.flex_plastic, &mut buf);
        hash_vec_map(b"fnod", &self.flex_nodes, &mut buf);
        buf.extend_from_slice(b"xfrc");
        buf.extend_from_slice(&(self.xfrc_applied.len() as u64).to_le_bytes());
        for (k, w) in &self.xfrc_applied {
            push_str(k, &mut buf);
            for &c in w {
                buf.extend_from_slice(&canon_f64(c).to_bits().to_le_bytes());
            }
        }
        for (tag, map) in [(b"jpla", &self.jnt_plastic), (b"tpla", &self.tendon_plastic)] {
            buf.extend_from_slice(tag);
            buf.extend_from_slice(&(map.len() as u64).to_le_bytes());
            for (k, &v) in map {
                push_str(k, &mut buf);
                buf.extend_from_slice(&canon_f64(v).to_bits().to_le_bytes());
            }
        }
        buf.extend_from_slice(b"mcap");
        buf.extend_from_slice(&(self.mocap.len() as u64).to_le_bytes());
        for (k, m) in &self.mocap {
            push_str(k, &mut buf);
            for c in m.pose.pos_m {
                buf.extend_from_slice(&canon_f64(c).to_bits().to_le_bytes());
            }
            for c in m.pose.quat {
                buf.extend_from_slice(&canon_f64(c).to_bits().to_le_bytes());
            }
            buf.push(u8::from(m.wakes_sleeping));
            buf.push(u8::from(m.dirty_wake));
        }
        buf.extend_from_slice(b"eqac");
        buf.extend_from_slice(&(self.eq_active.len() as u64).to_le_bytes());
        for (k, &v) in &self.eq_active {
            push_str(k, &mut buf);
            buf.push(u8::from(v));
        }
        hash_domain(STATE_DIGEST_DOMAIN, &buf)
    }

    /// Atomically apply a named [`Keyframe`] from `model` to `self`, distributing
    /// flat vectors in declaration order (`joint_order`, `actuator_order`, `mocap_order`).
    ///
    /// On any unknown name, length mismatch, or non-finite / non-unit entry, `self`
    /// is left completely untouched.
    #[allow(clippy::too_many_lines)]
    pub fn reset_to_keyframe(
        &mut self,
        model: &CompiledModelSnapshot,
        keyframe_name: &str,
    ) -> Result<(), AuthoringError> {
        let kf =
            model
                .keyframes
                .get(keyframe_name)
                .ok_or_else(|| AuthoringError::InvalidKeyframe {
                    name: keyframe_name.to_owned(),
                    detail: "keyframe not declared in assembly".to_owned(),
                })?;
        let layout = model.keyframe_layout();
        let mut flat_qpos0 = Vec::with_capacity(layout.nq);
        for jname in &model.joint_order {
            if let Some(j) = model.joints.get(jname) {
                flat_qpos0.extend_from_slice(&j.qpos0);
            }
        }
        let mut flat = crate::authoring::FlatResetState::default();
        crate::authoring::reset_to_keyframe(kf, layout, Some(&flat_qpos0), &mut flat)?;

        let mut next = model.default_state();
        next.time_s = flat.time_s;
        let mut q_off = 0_usize;
        let mut v_off = 0_usize;
        for jname in &model.joint_order {
            if let Some(j) = model.joints.get(jname) {
                next.qpos
                    .insert(jname.clone(), flat.qpos[q_off..q_off + j.nq].to_vec());
                next.qvel
                    .insert(jname.clone(), flat.qvel[v_off..v_off + j.nv].to_vec());
                q_off += j.nq;
                v_off += j.nv;
            }
        }
        let mut u_off = 0_usize;
        let mut a_off = 0_usize;
        for aname in &model.actuator_order {
            if let Some(a) = model.actuators.get(aname) {
                next.ctrl.insert(
                    aname.clone(),
                    flat.ctrl[u_off..u_off + a.ctrl_width].to_vec(),
                );
                next.act
                    .insert(aname.clone(), flat.act[a_off..a_off + a.act_width].to_vec());
                u_off += a.ctrl_width;
                a_off += a.act_width;
            }
        }
        for (idx, mname) in model.mocap_order.iter().enumerate() {
            if let Some(desc) = model.mocap_bodies.get(mname) {
                let mut ms = desc.initial_state();
                if kf.mpos.is_some() {
                    ms.pose.pos_m = flat.mpos[idx];
                }
                if kf.mquat.is_some() {
                    ms.pose.quat = flat.mquat[idx];
                }
                next.mocap.insert(mname.clone(), ms);
            }
        }
        *self = next;
        Ok(())
    }
}

/// Record of a surviving joint reset because its kinematic kind or width changed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JointKindChange {
    /// Qualified joint name.
    pub name: String,
    /// Previous joint kind.
    pub old_kind: CompiledJointKind,
    /// New joint kind.
    pub new_kind: CompiledJointKind,
    /// Previous `nq`.
    pub old_nq: usize,
    /// New `nq`.
    pub new_nq: usize,
    /// Previous `nv`.
    pub old_nv: usize,
    /// New `nv`.
    pub new_nv: usize,
}

/// Non-fatal warnings returned inside [`RecompileReceipt`].
#[derive(Debug, Clone, PartialEq)]
pub enum RecompileWarning {
    /// A surviving element's `:scale` or `:mass-scale` changed between compiles;
    /// saved runtime coordinates are preserved verbatim (NOT auto-rescaled).
    ScaleChanged {
        /// Qualified element name.
        element: String,
        /// `"part"` or `"joint"`.
        element_kind: &'static str,
        /// Previous per-axis length scale `[sx, sy, sz]`.
        old_scale: [f64; 3],
        /// New per-axis length scale `[sx, sy, sz]`.
        new_scale: [f64; 3],
        /// Previous net mass multiplier.
        old_mass_scale: f64,
        /// New net mass multiplier.
        new_mass_scale: f64,
    },
    /// Authoring warning forwarded from expansion (`:conflict warn|merge`).
    Authoring(AuthoringWarning),
}

/// Structured audit receipt emitted by a successful transactional `recompile`.
#[derive(Debug, Clone, PartialEq)]
pub struct RecompileReceipt {
    /// Plan digest of the live model before committing.
    pub old_plan_digest: ContentHash,
    /// Plan digest of the newly committed model.
    pub new_plan_digest: ContentHash,
    /// Surviving compatible joints whose `qpos`/`qvel`/`warmstart` were preserved bit-identically.
    pub preserved_joints: Vec<String>,
    /// Newly added joints initialized to `qpos0` / zero velocity.
    pub added_joints: Vec<String>,
    /// Removed joints whose saved state was dropped.
    pub removed_joints: Vec<String>,
    /// Surviving joints reset to `qpos0` because kind or coordinate width changed.
    pub reset_kind_changed_joints: Vec<JointKindChange>,
    /// Surviving compatible actuators/controllers whose `ctrl`/`act` were preserved bit-identically.
    pub preserved_actuators: Vec<String>,
    /// Newly added actuators/controllers initialized to defaults.
    pub added_actuators: Vec<String>,
    /// Removed actuators/controllers.
    pub removed_actuators: Vec<String>,
    /// Surviving actuators reset because `ctrl_width` or `act_width` changed.
    pub reset_width_changed_actuators: Vec<String>,
    /// Surviving mocap bodies whose poses and wake flags were preserved bit-identically.
    pub preserved_mocap: Vec<String>,
    /// Newly added mocap bodies initialized from declaration pose.
    pub added_mocap: Vec<String>,
    /// Removed mocap bodies.
    pub removed_mocap: Vec<String>,
    /// Surviving equalities/interfaces whose `eq_active` flag was preserved.
    pub preserved_eq: Vec<String>,
    /// Newly added equalities/interfaces.
    pub added_eq: Vec<String>,
    /// Removed equalities/interfaces.
    pub removed_eq: Vec<String>,
    /// Surviving history buffers preserved bit-identically.
    pub preserved_history: Vec<String>,
    /// Newly added history buffers initialized to zero.
    pub added_history: Vec<String>,
    /// Removed history buffers.
    pub removed_history: Vec<String>,
    /// Surviving history channels reset because declared fixed `:history-width` changed.
    pub reset_width_changed_history: Vec<String>,
    /// Explicit warnings (including [`RecompileWarning::ScaleChanged`]).
    pub warnings: Vec<RecompileWarning>,
}

impl RecompileReceipt {
    /// True iff any [`RecompileWarning::ScaleChanged`] warning was emitted.
    #[must_use]
    pub fn has_scale_change_warning(&self) -> bool {
        self.warnings
            .iter()
            .any(|w| matches!(w, RecompileWarning::ScaleChanged { .. }))
    }
}

/// Refusal error from transactional `recompile` (live model & state remain bit-unchanged).
#[derive(Debug, Clone, PartialEq)]
pub enum RecompileError {
    /// Authoring expansion failure (syntax, unit, unknown class, cycle, conflict, etc.).
    Authoring(AuthoringError),
    /// Downstream `.fsim` admission refusal.
    Codec(CodecRefusal),
    /// Pre-existing live state carried non-finite values before migration.
    InvalidLiveState {
        /// Diagnostic message identifying the offending key.
        detail: String,
    },
}

impl fmt::Display for RecompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Authoring(e) => write!(f, "recompile aborted (live state preserved): {e}"),
            Self::Codec(e) => {
                write!(
                    f,
                    "recompile admission aborted [{}] (live state preserved): {}",
                    e.code, e.what
                )
            }
            Self::InvalidLiveState { detail } => {
                write!(
                    f,
                    "recompile aborted due to invalid live state (live state preserved): {detail}"
                )
            }
        }
    }
}

impl std::error::Error for RecompileError {}

impl From<AuthoringError> for RecompileError {
    fn from(value: AuthoringError) -> Self {
        Self::Authoring(value)
    }
}

impl From<CodecRefusal> for RecompileError {
    fn from(value: CodecRefusal) -> Self {
        Self::Codec(value)
    }
}

/// Pure functional state migration from `(old_model, old_state)` onto `new_model`.
///
/// Matches elements strictly by stable qualified name (order-independent).
#[allow(clippy::too_many_lines)]
pub fn recompile_snapshot(
    old_model: &CompiledModelSnapshot,
    old_state: &KeyedRuntimeState,
    new_model: &CompiledModelSnapshot,
) -> Result<(KeyedRuntimeState, RecompileReceipt), RecompileError> {
    old_state.validate_finite()?;

    let mut warnings: Vec<RecompileWarning> = new_model
        .authoring_warnings
        .iter()
        .cloned()
        .map(RecompileWarning::Authoring)
        .collect();

    // Detect :scale / :mass-scale changes on surviving parts.
    for (pname, new_p) in &new_model.parts {
        if let Some(old_p) = old_model.parts.get(pname)
            && !old_p
                .effective_scale
                .approx_eq(&new_p.effective_scale, SCALE_CHANGE_TOL)
        {
            warnings.push(RecompileWarning::ScaleChanged {
                element: pname.clone(),
                element_kind: "part",
                old_scale: old_p.effective_scale.length_scale,
                new_scale: new_p.effective_scale.length_scale,
                old_mass_scale: old_p.effective_scale.mass_scale,
                new_mass_scale: new_p.effective_scale.mass_scale,
            });
        }
    }

    // Migrate joints by stable qualified name.
    let mut qpos = BTreeMap::new();
    let mut qvel = BTreeMap::new();
    let mut warmstart = BTreeMap::new();
    let mut preserved_joints = Vec::new();
    let mut added_joints = Vec::new();
    let mut removed_joints = Vec::new();
    let mut reset_kind_changed_joints = Vec::new();

    for (jname, new_j) in &new_model.joints {
        if let Some(old_j) = old_model.joints.get(jname) {
            if !old_j
                .effective_scale
                .approx_eq(&new_j.effective_scale, SCALE_CHANGE_TOL)
            {
                warnings.push(RecompileWarning::ScaleChanged {
                    element: jname.clone(),
                    element_kind: "joint",
                    old_scale: old_j.effective_scale.length_scale,
                    new_scale: new_j.effective_scale.length_scale,
                    old_mass_scale: old_j.effective_scale.mass_scale,
                    new_mass_scale: new_j.effective_scale.mass_scale,
                });
            }
            if old_j.kind == new_j.kind && old_j.nq == new_j.nq && old_j.nv == new_j.nv {
                let qp = old_state
                    .qpos
                    .get(jname)
                    .filter(|v| v.len() == new_j.nq)
                    .cloned()
                    .unwrap_or_else(|| new_j.qpos0.clone());
                let qv = old_state
                    .qvel
                    .get(jname)
                    .filter(|v| v.len() == new_j.nv)
                    .cloned()
                    .unwrap_or_else(|| vec![0.0_f64; new_j.nv]);
                let ws = old_state
                    .warmstart
                    .get(jname)
                    .filter(|v| v.len() == new_j.nv)
                    .cloned()
                    .unwrap_or_else(|| vec![0.0_f64; new_j.nv]);
                qpos.insert(jname.clone(), qp);
                qvel.insert(jname.clone(), qv);
                warmstart.insert(jname.clone(), ws);
                preserved_joints.push(jname.clone());
            } else {
                qpos.insert(jname.clone(), new_j.qpos0.clone());
                qvel.insert(jname.clone(), vec![0.0_f64; new_j.nv]);
                warmstart.insert(jname.clone(), vec![0.0_f64; new_j.nv]);
                reset_kind_changed_joints.push(JointKindChange {
                    name: jname.clone(),
                    old_kind: old_j.kind,
                    new_kind: new_j.kind,
                    old_nq: old_j.nq,
                    new_nq: new_j.nq,
                    old_nv: old_j.nv,
                    new_nv: new_j.nv,
                });
            }
        } else {
            qpos.insert(jname.clone(), new_j.qpos0.clone());
            qvel.insert(jname.clone(), vec![0.0_f64; new_j.nv]);
            warmstart.insert(jname.clone(), vec![0.0_f64; new_j.nv]);
            added_joints.push(jname.clone());
        }
    }
    for jname in old_model.joints.keys() {
        if !new_model.joints.contains_key(jname) {
            removed_joints.push(jname.clone());
        }
    }

    // Migrate actuators / controllers / sources (`ctrl` and `act`).
    let mut ctrl = BTreeMap::new();
    let mut act = BTreeMap::new();
    let mut preserved_actuators = Vec::new();
    let mut added_actuators = Vec::new();
    let mut removed_actuators = Vec::new();
    let mut reset_width_changed_actuators = Vec::new();

    for (aname, new_a) in &new_model.actuators {
        if let Some(old_a) = old_model.actuators.get(aname) {
            if old_a.ctrl_width == new_a.ctrl_width && old_a.act_width == new_a.act_width {
                let c = old_state
                    .ctrl
                    .get(aname)
                    .filter(|v| v.len() == new_a.ctrl_width)
                    .cloned()
                    .unwrap_or_else(|| new_a.ctrl0.clone());
                let a = old_state
                    .act
                    .get(aname)
                    .filter(|v| v.len() == new_a.act_width)
                    .cloned()
                    .unwrap_or_else(|| new_a.act0.clone());
                ctrl.insert(aname.clone(), c);
                act.insert(aname.clone(), a);
                preserved_actuators.push(aname.clone());
            } else {
                ctrl.insert(aname.clone(), new_a.ctrl0.clone());
                act.insert(aname.clone(), new_a.act0.clone());
                reset_width_changed_actuators.push(aname.clone());
            }
        } else {
            ctrl.insert(aname.clone(), new_a.ctrl0.clone());
            act.insert(aname.clone(), new_a.act0.clone());
            added_actuators.push(aname.clone());
        }
    }
    for aname in old_model.actuators.keys() {
        if !new_model.actuators.contains_key(aname) {
            removed_actuators.push(aname.clone());
        }
    }

    // Migrate mocap kinematic targets by qualified body name.
    let mut mocap = BTreeMap::new();
    let mut preserved_mocap = Vec::new();
    let mut added_mocap = Vec::new();
    let mut removed_mocap = Vec::new();

    for (mname, new_m) in &new_model.mocap_bodies {
        if let Some(&saved) = old_state.mocap.get(mname)
            && old_model.mocap_bodies.contains_key(mname)
        {
            mocap.insert(mname.clone(), saved);
            preserved_mocap.push(mname.clone());
        } else {
            mocap.insert(mname.clone(), new_m.initial_state());
            added_mocap.push(mname.clone());
        }
    }
    for mname in old_model.mocap_bodies.keys() {
        if !new_model.mocap_bodies.contains_key(mname) {
            removed_mocap.push(mname.clone());
        }
    }

    // Migrate equality / interface / gear-mesh active flags.
    let mut eq_active = BTreeMap::new();
    let mut preserved_eq = Vec::new();
    let mut added_eq = Vec::new();
    let mut removed_eq = Vec::new();

    for (ename, &default_on) in &new_model.equalities {
        if let Some(&saved) = old_state.eq_active.get(ename)
            && old_model.equalities.contains_key(ename)
        {
            eq_active.insert(ename.clone(), saved);
            preserved_eq.push(ename.clone());
        } else {
            eq_active.insert(ename.clone(), default_on);
            added_eq.push(ename.clone());
        }
    }
    for ename in old_model.equalities.keys() {
        if !new_model.equalities.contains_key(ename) {
            removed_eq.push(ename.clone());
        }
    }

    // Migrate actuator / controller / source / probe / sensor delay history buffers.
    let mut history = BTreeMap::new();
    let mut preserved_history = Vec::new();
    let mut added_history = Vec::new();
    let mut removed_history = Vec::new();
    let mut reset_width_changed_history = Vec::new();

    for (hname, &opt_w) in &new_model.history_channels {
        if old_model.history_channels.contains_key(hname) {
            match (opt_w, old_state.history.get(hname)) {
                (Some(expected_w), Some(saved)) if saved.len() == expected_w => {
                    history.insert(hname.clone(), saved.clone());
                    preserved_history.push(hname.clone());
                }
                (Some(expected_w), _) => {
                    history.insert(hname.clone(), vec![0.0_f64; expected_w]);
                    reset_width_changed_history.push(hname.clone());
                }
                (None, Some(saved)) => {
                    history.insert(hname.clone(), saved.clone());
                    preserved_history.push(hname.clone());
                }
                (None, None) => {
                    history.insert(hname.clone(), Vec::new());
                    preserved_history.push(hname.clone());
                }
            }
        } else {
            history.insert(hname.clone(), vec![0.0_f64; opt_w.unwrap_or(0)]);
            added_history.push(hname.clone());
        }
    }
    for hname in old_model.history_channels.keys() {
        if !new_model.history_channels.contains_key(hname) {
            removed_history.push(hname.clone());
        }
    }

    // Migrate per-joint applied forces & plastic offsets on surviving compatible joints,
    // per-body external wrenches on surviving parts, and tendon/flex keyed states.
    let mut qfrc_applied = BTreeMap::new();
    let mut jnt_plastic = BTreeMap::new();
    for jname in &preserved_joints {
        if let Some(new_j) = new_model.joints.get(jname) {
            if let Some(v) = old_state.qfrc_applied.get(jname)
                && v.len() == new_j.nv
            {
                qfrc_applied.insert(jname.clone(), v.clone());
            }
            if let Some(&p) = old_state.jnt_plastic.get(jname) {
                jnt_plastic.insert(jname.clone(), p);
            }
        }
    }
    let mut xfrc_applied = BTreeMap::new();
    for pname in new_model.parts.keys() {
        if old_model.parts.contains_key(pname)
            && let Some(&w) = old_state.xfrc_applied.get(pname)
        {
            xfrc_applied.insert(pname.clone(), w);
        }
    }
    let tendon_plastic = old_state.tendon_plastic.clone();
    let flex_plastic = old_state.flex_plastic.clone();
    let flex_nodes = old_state.flex_nodes.clone();

    let next_state = KeyedRuntimeState {
        time_s: old_state.time_s,
        qpos,
        qvel,
        warmstart,
        act,
        ctrl,
        mocap,
        eq_active,
        history,
        qfrc_applied,
        xfrc_applied,
        jnt_plastic,
        tendon_plastic,
        flex_plastic,
        flex_nodes,
    };
    let receipt = RecompileReceipt {
        old_plan_digest: old_model.plan_digest,
        new_plan_digest: new_model.plan_digest,
        preserved_joints,
        added_joints,
        removed_joints,
        reset_kind_changed_joints,
        preserved_actuators,
        added_actuators,
        removed_actuators,
        reset_width_changed_actuators,
        preserved_mocap,
        added_mocap,
        removed_mocap,
        preserved_eq,
        added_eq,
        removed_eq,
        preserved_history,
        added_history,
        removed_history,
        reset_width_changed_history,
        warnings,
    };
    Ok((next_state, receipt))
}

/// Transactionally recompile `new_source` and migrate `live_state` by stable element ID.
///
/// Builds the complete candidate `(new_model, new_state)` BEFORE committing. On **any**
/// error (parse, unit/dimension, unknown default class, attach cycle, name conflict,
/// invalid live state, or Five-Explicits admission error when `packs` is `Some`),
/// returns `Err` and leaves `live_model` and `live_state` **100% bit-unchanged**.
pub fn recompile_source(
    live_model: &mut CompiledModelSnapshot,
    live_state: &mut KeyedRuntimeState,
    new_source: &str,
    registry: &SubAssemblyRegistry,
    packs: Option<&PackCatalog>,
) -> Result<RecompileReceipt, RecompileError> {
    let candidate_model = CompiledModelSnapshot::compile_source(new_source, registry, packs)?;
    let (candidate_state, receipt) = recompile_snapshot(live_model, live_state, &candidate_model)?;
    // Non-failing commit point.
    *live_model = candidate_model;
    *live_state = candidate_state;
    Ok(receipt)
}

/// Transactional recompile requiring full Five-Explicits & card-pack admission under
/// an explicit [`LiteralAdmissionPolicy`].
pub fn recompile_source_with_policy(
    live_model: &mut CompiledModelSnapshot,
    live_state: &mut KeyedRuntimeState,
    new_source: &str,
    registry: &SubAssemblyRegistry,
    packs: &PackCatalog,
    literal_policy: LiteralAdmissionPolicy,
) -> Result<RecompileReceipt, RecompileError> {
    let admitted =
        expand_and_admit_assembly_with_policy(new_source, registry, packs, literal_policy)?;
    let candidate_model = CompiledModelSnapshot::from_admitted(&admitted)?;
    let (candidate_state, receipt) = recompile_snapshot(live_model, live_state, &candidate_model)?;
    // Non-failing commit point.
    *live_model = candidate_model;
    *live_state = candidate_state;
    Ok(receipt)
}

// ---------------------------------------------------------------------------
// Internal bitwise comparison & deterministic digest helpers
// ---------------------------------------------------------------------------

fn map_bit_eq<V>(
    a: &BTreeMap<String, V>,
    b: &BTreeMap<String, V>,
    eq: impl Fn(&V, &V) -> bool,
) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|((ka, va), (kb, vb))| ka == kb && eq(va, vb))
}

fn map_vec_bit_eq(a: &BTreeMap<String, Vec<f64>>, b: &BTreeMap<String, Vec<f64>>) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|((ka, va), (kb, vb))| ka == kb && slice_bit_eq(va, vb))
}

fn push_str(s: &str, out: &mut Vec<u8>) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn hash_vec_map(tag: &[u8; 4], map: &BTreeMap<String, Vec<f64>>, out: &mut Vec<u8>) {
    out.extend_from_slice(tag);
    out.extend_from_slice(&(map.len() as u64).to_le_bytes());
    for (k, vec) in map {
        push_str(k, out);
        out.extend_from_slice(&(vec.len() as u64).to_le_bytes());
        for &v in vec {
            out.extend_from_slice(&canon_f64(v).to_bits().to_le_bytes());
        }
    }
}
