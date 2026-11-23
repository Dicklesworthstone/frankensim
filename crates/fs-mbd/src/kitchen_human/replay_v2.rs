//! Deterministic byte-free `fldt.catering.sim_replay.v2` canonical zero-`serde` JSON
//! codec, pure-Rust BLAKE3 content hashing, and smallest-three `i16` quaternion
//! quantization (`KM10.6`).
//!
//! Preserves 100% backward compatibility with `KM6.4`'s `fldt.catering.sim_replay.v1`
//! top-level fields while adding:
//! - 29-bone quantized fixed-point `i16` smallest-three skeletal quaternions
//!   (roundtrip geodesic accuracy `< 0.0005 rad`),
//! - Root `(x_mm, y_mm, z_mm, yaw_mrad)` and foot-lock / CoM / gaze audit metrics,
//! - Dynamic equipment articulation signals (`door_u`, `basket_z`, `stir_rpm`,
//!   `pour_u`, `slice_xi`),
//! - Held-object parent-socket transitions,
//! - Per-run collision-clearance & ergonomics (`Color::Estimated`) audit stats,
//! - Trailing pure-Rust BLAKE3 digest matching `crates/fs-blake3` bit-for-bit,
//! - Strict Law V-L16 OEM denylist, zero-PII, and zero-video-bytes enforcement.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use fs_math::det;

use crate::Vec3;
use crate::kitchen_flow::replay::{
    ReplayActorSample, ReplayDoorSample, ReplayJsonValue, ReplayRackSample,
    ReplayThermalZoneSample, SIM_REPLAY_SCHEMA_ID, assert_replay_json_clean,
    find_pii_or_video_bytes_leak, parse_canonical_json, sha256_hex, write_canonical_json,
};
use crate::kitchen_human::{ERGONOMIC_EVIDENCE_COLOR, ERGONOMIC_NO_CLAIM, KitchenHumanError};

/// Frozen canonical v2 skeletal replay wire schema identifier.
pub const SIM_REPLAY_V2_SCHEMA_ID: &str = "fldt.catering.sim_replay.v2";

/// Frozen canonical v2 skeletal replay schema version.
pub const SIM_REPLAY_V2_SCHEMA_VERSION: u32 = 2;

/// Number of articulated skeleton bones matching `staff_rig_manifest.json`.
pub const SKELETON_BONE_COUNT: usize = 29;

/// Canonical 29 bone names in exact index order (matches `tools/blender_kitchen/assets/staff_rig.py`).
pub const CANONICAL_BONE_NAMES: [&str; SKELETON_BONE_COUNT] = [
    "root",
    "pelvis",
    "spine_01",
    "spine_02",
    "spine_03",
    "neck",
    "head",
    "gaze_target",
    "carry_chest",
    "clavicle_L",
    "clavicle_R",
    "upper_arm_L",
    "upper_arm_R",
    "forearm_L",
    "forearm_R",
    "hand_L",
    "hand_R",
    "grip_L",
    "grip_R",
    "claw_grip_L",
    "pinch_grip_R",
    "thigh_L",
    "thigh_R",
    "shin_L",
    "shin_R",
    "foot_L",
    "foot_R",
    "toe_L",
    "toe_R",
];

// ===========================================================================
// Pure Safe-Rust BLAKE3 (Bit-Identical to `crates/fs-blake3/src/lib.rs`)
// ===========================================================================

const BLAKE3_IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];

const BLAKE3_MSG_PERM: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
const BLAKE3_BLOCK_LEN: usize = 64;
const BLAKE3_CHUNK_LEN: usize = 1024;
const BLAKE3_CHUNK_START: u32 = 1 << 0;
const BLAKE3_CHUNK_END: u32 = 1 << 1;
const BLAKE3_PARENT: u32 = 1 << 2;
const BLAKE3_ROOT: u32 = 1 << 3;

#[inline]
fn b3_g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(mx);
    state[d] = (state[d] ^ state[a]).rotate_right(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(12);
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(my);
    state[d] = (state[d] ^ state[a]).rotate_right(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(7);
}

fn b3_round(state: &mut [u32; 16], m: &[u32; 16]) {
    b3_g(state, 0, 4, 8, 12, m[0], m[1]);
    b3_g(state, 1, 5, 9, 13, m[2], m[3]);
    b3_g(state, 2, 6, 10, 14, m[4], m[5]);
    b3_g(state, 3, 7, 11, 15, m[6], m[7]);
    b3_g(state, 0, 5, 10, 15, m[8], m[9]);
    b3_g(state, 1, 6, 11, 12, m[10], m[11]);
    b3_g(state, 2, 7, 8, 13, m[12], m[13]);
    b3_g(state, 3, 4, 9, 14, m[14], m[15]);
}

fn b3_permute(m: &mut [u32; 16]) {
    let mut out = [0u32; 16];
    for (dst, &src) in out.iter_mut().zip(BLAKE3_MSG_PERM.iter()) {
        *dst = m[src];
    }
    *m = out;
}

fn b3_compress(
    cv: &[u32; 8],
    block_words: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 16] {
    let mut state = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        BLAKE3_IV[0],
        BLAKE3_IV[1],
        BLAKE3_IV[2],
        BLAKE3_IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];
    let mut m = *block_words;
    b3_round(&mut state, &m);
    b3_permute(&mut m);
    b3_round(&mut state, &m);
    b3_permute(&mut m);
    b3_round(&mut state, &m);
    b3_permute(&mut m);
    b3_round(&mut state, &m);
    b3_permute(&mut m);
    b3_round(&mut state, &m);
    b3_permute(&mut m);
    b3_round(&mut state, &m);
    b3_permute(&mut m);
    b3_round(&mut state, &m);
    for i in 0..8 {
        state[i] ^= state[i + 8];
        state[i + 8] ^= cv[i];
    }
    state
}

fn b3_words_from_block(block: &[u8; BLAKE3_BLOCK_LEN]) -> [u32; 16] {
    let mut words = [0u32; 16];
    for (i, w) in words.iter_mut().enumerate() {
        let base = i * 4;
        *w = u32::from_le_bytes([
            block[base],
            block[base + 1],
            block[base + 2],
            block[base + 3],
        ]);
    }
    words
}

fn b3_first8(words: [u32; 16]) -> [u32; 8] {
    let mut cv = [0u32; 8];
    cv.copy_from_slice(&words[..8]);
    cv
}

struct B3Output {
    input_cv: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
}

impl B3Output {
    fn chaining_value(&self) -> [u32; 8] {
        b3_first8(b3_compress(
            &self.input_cv,
            &self.block_words,
            self.counter,
            self.block_len,
            self.flags,
        ))
    }

    fn root_hash(&self) -> [u8; 32] {
        let words = b3_compress(
            &self.input_cv,
            &self.block_words,
            0,
            self.block_len,
            self.flags | BLAKE3_ROOT,
        );
        let mut out = [0u8; 32];
        for i in 0..8 {
            out[i * 4..(i + 1) * 4].copy_from_slice(&words[i].to_le_bytes());
        }
        out
    }
}

fn b3_parent_output(left_cv: [u32; 8], right_cv: [u32; 8]) -> B3Output {
    let mut block_words = [0u32; 16];
    block_words[..8].copy_from_slice(&left_cv);
    block_words[8..].copy_from_slice(&right_cv);
    B3Output {
        input_cv: BLAKE3_IV,
        block_words,
        counter: 0,
        block_len: BLAKE3_BLOCK_LEN as u32,
        flags: BLAKE3_PARENT,
    }
}

struct B3ChunkState {
    cv: [u32; 8],
    chunk_counter: u64,
    block: [u8; BLAKE3_BLOCK_LEN],
    block_len: u8,
    blocks_compressed: u8,
}

impl B3ChunkState {
    fn new(chunk_counter: u64) -> Self {
        Self {
            cv: BLAKE3_IV,
            chunk_counter,
            block: [0u8; BLAKE3_BLOCK_LEN],
            block_len: 0,
            blocks_compressed: 0,
        }
    }

    fn len(&self) -> usize {
        BLAKE3_BLOCK_LEN * usize::from(self.blocks_compressed) + usize::from(self.block_len)
    }

    fn start_flag(&self) -> u32 {
        if self.blocks_compressed == 0 {
            BLAKE3_CHUNK_START
        } else {
            0
        }
    }

    fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if usize::from(self.block_len) == BLAKE3_BLOCK_LEN {
                let words = b3_words_from_block(&self.block);
                self.cv = b3_first8(b3_compress(
                    &self.cv,
                    &words,
                    self.chunk_counter,
                    BLAKE3_BLOCK_LEN as u32,
                    self.start_flag(),
                ));
                self.blocks_compressed += 1;
                self.block = [0u8; BLAKE3_BLOCK_LEN];
                self.block_len = 0;
            }
            let want = BLAKE3_BLOCK_LEN - usize::from(self.block_len);
            let take = want.min(input.len());
            let dst_start = usize::from(self.block_len);
            self.block[dst_start..dst_start + take].copy_from_slice(&input[..take]);
            self.block_len += take as u8;
            input = &input[take..];
        }
    }

    fn output(&self) -> B3Output {
        B3Output {
            input_cv: self.cv,
            block_words: b3_words_from_block(&self.block),
            counter: self.chunk_counter,
            block_len: u32::from(self.block_len),
            flags: self.start_flag() | BLAKE3_CHUNK_END,
        }
    }
}

/// Compute a 32-byte BLAKE3 content digest in pure safe Rust (bit-identical to `fs-blake3`).
#[must_use]
pub fn blake3_bytes(mut input: &[u8]) -> [u8; 32] {
    let mut chunk_state = B3ChunkState::new(0);
    let mut cv_stack: [[u32; 8]; 54] = [[0u32; 8]; 54];
    let mut cv_stack_len: usize = 0;

    while !input.is_empty() {
        if chunk_state.len() == BLAKE3_CHUNK_LEN {
            let chunk_cv = chunk_state.output().chaining_value();
            let mut total_chunks = chunk_state.chunk_counter + 1;
            let mut new_cv = chunk_cv;
            while (total_chunks & 1) == 0 {
                cv_stack_len -= 1;
                new_cv = b3_parent_output(cv_stack[cv_stack_len], new_cv).chaining_value();
                total_chunks >>= 1;
            }
            cv_stack[cv_stack_len] = new_cv;
            cv_stack_len += 1;
            chunk_state = B3ChunkState::new(chunk_state.chunk_counter + 1);
        }
        let want = BLAKE3_CHUNK_LEN - chunk_state.len();
        let take = want.min(input.len());
        chunk_state.update(&input[..take]);
        input = &input[take..];
    }

    let mut output = chunk_state.output();
    let mut remaining = cv_stack_len;
    while remaining > 0 {
        remaining -= 1;
        output = b3_parent_output(cv_stack[remaining], output.chaining_value());
    }
    output.root_hash()
}

/// Lowercase 64-character hexadecimal BLAKE3 digest of arbitrary bytes.
#[must_use]
pub fn blake3_hex(data: &[u8]) -> String {
    let digest = blake3_bytes(data);
    let mut s = String::with_capacity(64);
    for byte in digest {
        let _ = write!(s, "{byte:02x}");
    }
    s
}

// ===========================================================================
// Deterministic Unit Quaternion & Quantized Smallest-Three `i16` Codec
// ===========================================================================

/// Unit quaternion `(w, x, y, z)` using strictly [`fs_math::det`] elementary math.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quat {
    /// Scalar part `w`.
    pub w: f64,
    /// Vector `x` part.
    pub x: f64,
    /// Vector `y` part.
    pub y: f64,
    /// Vector `z` part.
    pub z: f64,
}

impl Quat {
    /// Identity rotation `(1, 0, 0, 0)`.
    pub const IDENTITY: Self = Self {
        w: 1.0,
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    /// Construct a quaternion from raw components.
    #[must_use]
    pub const fn new(w: f64, x: f64, y: f64, z: f64) -> Self {
        Self { w, x, y, z }
    }

    /// Return normalized unit quaternion (falls back to identity if degenerate).
    #[must_use]
    pub fn normalized(self) -> Self {
        let n2 = self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z;
        let n = det::sqrt(n2);
        if n > 1.0e-12 && n.is_finite() {
            let inv = 1.0 / n;
            Self {
                w: self.w * inv,
                x: self.x * inv,
                y: self.y * inv,
                z: self.z * inv,
            }
        } else {
            Self::IDENTITY
        }
    }

    /// Canonicalize sign so the first non-negligible component is non-negative (`w >= 0` when `|w| > 0`).
    #[must_use]
    pub fn canonical(self) -> Self {
        let q = self.normalized();
        if q.w < 0.0 {
            Self::new(-q.w, -q.x, -q.y, -q.z)
        } else {
            q
        }
    }

    /// Rotation about a unit (or non-zero) axis by `angle_rad`.
    #[must_use]
    pub fn from_axis_angle(axis: Vec3, angle_rad: f64) -> Self {
        let norm = det::sqrt(axis.x * axis.x + axis.y * axis.y + axis.z * axis.z);
        if norm <= 1.0e-12 || !angle_rad.is_finite() {
            return Self::IDENTITY;
        }
        let (s, c) = det::sin_cos(0.5 * angle_rad);
        let inv = s / norm;
        Self::new(c, axis.x * inv, axis.y * inv, axis.z * inv).normalized()
    }

    /// Intrinsic XYZ Euler composition `R_z(rz) * R_y(ry) * R_x(rx)`.
    #[must_use]
    pub fn from_euler_xyz(rx: f64, ry: f64, rz: f64) -> Self {
        let qx = Self::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), rx);
        let qy = Self::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), ry);
        let qz = Self::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), rz);
        qz.mul(qy).mul(qx).normalized()
    }

    /// Hamilton product `self * other`.
    #[must_use]
    pub fn mul(self, other: Self) -> Self {
        Self {
            w: self.w * other.w - self.x * other.x - self.y * other.y - self.z * other.z,
            x: self.w * other.x + self.x * other.w + self.y * other.z - self.z * other.y,
            y: self.w * other.y - self.x * other.z + self.y * other.w + self.z * other.x,
            z: self.w * other.z + self.x * other.y - self.y * other.x + self.z * other.w,
        }
    }

    /// Conjugate (inverse for a unit quaternion).
    #[must_use]
    pub const fn conjugate(self) -> Self {
        Self {
            w: self.w,
            x: -self.x,
            y: -self.y,
            z: -self.z,
        }
    }

    /// Rotate a 3D vector by this unit quaternion.
    #[must_use]
    pub fn rotate_vec3(self, v: Vec3) -> Vec3 {
        let qv = Vec3::new(self.x, self.y, self.z);
        let t = qv.cross(v);
        let t2 = Vec3::new(2.0 * t.x, 2.0 * t.y, 2.0 * t.z);
        let qxt = qv.cross(t2);
        Vec3::new(
            v.x + self.w * t2.x + qxt.x,
            v.y + self.w * t2.y + qxt.y,
            v.z + self.w * t2.z + qxt.z,
        )
    }

    /// Geodesic angular distance [rad] in `[0, pi]` accounting for `q == -q`.
    #[must_use]
    pub fn geodesic_angle_rad(self, other: Self) -> f64 {
        let a = self.normalized();
        let b = other.normalized();
        let dot = (a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z)
            .abs()
            .min(1.0);
        2.0 * det::acos(dot)
    }

    /// Shortest-path spherical linear interpolation `t in [0, 1]`.
    #[must_use]
    pub fn slerp(self, other: Self, t: f64) -> Self {
        let a = self.normalized();
        let mut b = other.normalized();
        let mut dot = a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z;
        if dot < 0.0 {
            b = Self::new(-b.w, -b.x, -b.y, -b.z);
            dot = -dot;
        }
        let u = t.clamp(0.0, 1.0);
        if dot > 0.999_5 {
            return Self::new(
                a.w + u * (b.w - a.w),
                a.x + u * (b.x - a.x),
                a.y + u * (b.y - a.y),
                a.z + u * (b.z - a.z),
            )
            .normalized();
        }
        let theta = det::acos(dot.min(1.0));
        let sin_theta = det::sin(theta);
        if sin_theta.abs() <= 1.0e-12 {
            return a;
        }
        let w0 = det::sin((1.0 - u) * theta) / sin_theta;
        let w1 = det::sin(u * theta) / sin_theta;
        Self::new(
            w0 * a.w + w1 * b.w,
            w0 * a.x + w1 * b.x,
            w0 * a.y + w1 * b.y,
            w0 * a.z + w1 * b.z,
        )
        .normalized()
    }
}

/// Quantized fixed-point `i16` smallest-three quaternion representation.
///
/// The omitted component index `largest_index in 0..=3` corresponds to `(w, x, y, z)`
/// with canonical non-negative sign; the remaining three components lie in
/// `[-1/sqrt(2), +1/sqrt(2)]` and are quantized to `i16` with scale `32767 * sqrt(2)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmallestThreeQuatI16 {
    /// Index of the omitted largest-magnitude component (`0=w, 1=x, 2=y, 3=z`).
    pub largest_index: u8,
    /// Quantized values of the remaining three components in ascending component order.
    pub components: [i16; 3],
}

impl SmallestThreeQuatI16 {
    const SCALE: f64 = 32_767.0 * core::f64::consts::SQRT_2;

    /// Encode a unit quaternion into quantized smallest-three `i16` form.
    #[must_use]
    pub fn encode(q: Quat) -> Self {
        let u = q.normalized();
        let arr = [u.w, u.x, u.y, u.z];
        let mut best_idx = 0usize;
        let mut best_abs = arr[0].abs();
        for (idx, &val) in arr.iter().enumerate().skip(1) {
            if val.abs() > best_abs {
                best_abs = val.abs();
                best_idx = idx;
            }
        }
        let sign = if arr[best_idx] < 0.0 { -1.0 } else { 1.0 };
        let mut comps = [0i16; 3];
        let mut out_i = 0usize;
        for (idx, &val) in arr.iter().enumerate() {
            if idx == best_idx {
                continue;
            }
            let scaled = (val * sign * Self::SCALE)
                .round()
                .clamp(f64::from(i16::MIN + 1), f64::from(i16::MAX));
            comps[out_i] = scaled as i16;
            out_i += 1;
        }
        Self {
            largest_index: best_idx as u8,
            components: comps,
        }
    }

    /// Decode quantized smallest-three `i16` representation back into a unit [`Quat`].
    #[must_use]
    pub fn decode(self) -> Quat {
        let inv = 1.0 / Self::SCALE;
        let c0 = f64::from(self.components[0]) * inv;
        let c1 = f64::from(self.components[1]) * inv;
        let c2 = f64::from(self.components[2]) * inv;
        let rem_sq = (1.0 - (c0 * c0 + c1 * c1 + c2 * c2)).max(0.0);
        let largest = det::sqrt(rem_sq);
        let mut arr = [0.0_f64; 4];
        let li = usize::from(self.largest_index.min(3));
        let vals = [c0, c1, c2];
        let mut vi = 0usize;
        for (idx, slot) in arr.iter_mut().enumerate() {
            if idx == li {
                *slot = largest;
            } else {
                *slot = vals[vi];
                vi += 1;
            }
        }
        Quat::new(arr[0], arr[1], arr[2], arr[3]).normalized()
    }
}

// ===========================================================================
// `fldt.catering.sim_replay.v2` Wire Structures (Backward-Compatible with v1)
// ===========================================================================

/// Per-frame articulated staff skeletal pose in `fldt.catering.sim_replay.v2`.
#[derive(Clone, Debug, PartialEq)]
pub struct ReplayStaffPoseV2 {
    /// Generic non-PII actor identifier (e.g. `"chef_saute_1"`).
    pub actor_id: String,
    /// Anthropometric preset key (`"p05"`, `"p50"`, or `"p95"`).
    pub percentile: String,
    /// Root X position [mm].
    pub root_x_mm: i32,
    /// Root Y position [mm].
    pub root_y_mm: i32,
    /// Root Z floor elevation [mm] (expected `0`).
    pub root_z_mm: i32,
    /// Root heading yaw [mrad].
    pub root_yaw_mrad: i32,
    /// Quantized smallest-three local quaternions for all 29 canonical bones.
    pub bone_quats_s3: [SmallestThreeQuatI16; SKELETON_BONE_COUNT],
    /// Active culinary action primitive label.
    pub active_action: String,
    /// World gaze target `(x_mm, y_mm, z_mm)`.
    pub gaze_target_mm: [i32; 3],
    /// True if projected whole-body CoM lies strictly inside bipedal support polygon.
    pub com_inside_support_polygon: bool,
    /// Left stance/swing foot elevation [mm].
    pub left_foot_z_mm: i32,
    /// Right stance/swing foot elevation [mm].
    pub right_foot_z_mm: i32,
    /// Measured stance-foot horizontal skate on this step [mm].
    pub stance_foot_skate_mm: f64,
    /// Active held-object socket (`"none"`, `"grip_R"`, `"dual_grip"`, `"pinch_claw"`, `"rack_uprights"`).
    pub held_object_socket: String,
    /// Estimated lumbar (`L5/S1`) flexion/carry torque proxy [N·m] (`Color::Estimated`).
    pub lumbar_torque_nm_est: f64,
    /// Estimated shoulder torque proxy [N·m] (`Color::Estimated`).
    pub shoulder_torque_nm_est: f64,
}

/// Per-frame dynamic equipment articulation state driven 1-to-1 by staff actions.
#[derive(Clone, Debug, PartialEq)]
pub struct ReplayEquipmentArticulationV2 {
    /// Equipment or fixture identifier.
    pub fixture_id: String,
    /// Physics coupling channel (`"door_u"`, `"stir_rpm"`, `"pour_u"`, `"basket_z"`, `"slice_xi"`).
    pub signal_kind: String,
    /// Realized scalar physical value (`u in [0,1]`, `rpm`, `z_m`, or `xi`).
    pub value: f64,
}

/// Recorded held-object parent-socket attachment or hand-off transition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplaySocketTransitionV2 {
    /// Simulation timestamp [ms].
    pub t_ms: u64,
    /// Actor identifier.
    pub actor_id: String,
    /// Vessel, utensil, or speed-rack identifier.
    pub object_id: String,
    /// Previous socket (`"world"` or bone socket name).
    pub from_socket: String,
    /// New socket (`"world"` or bone socket name).
    pub to_socket: String,
}

/// Run-level collision, kinematic, safety, and ergonomics audit summary in v2 replay.
#[derive(Clone, Debug, PartialEq)]
pub struct ReplayCollisionAuditV2 {
    /// Worst observed 3D penetration across all frames and substeps [mm] (must be `< 1.0`).
    pub max_penetration_mm: f64,
    /// Minimum observed obstacle clearance across all frames [mm].
    pub min_clearance_mm: f64,
    /// Minimum forearm clearance to active deep-fryer oil vats & open flames [mm] (`>= 120.0`).
    pub min_fryer_forearm_clearance_mm: f64,
    /// Minimum `claw_grip_L` offset behind knife blade plane [mm] (`>= 25.0`).
    pub min_blade_claw_clearance_mm: f64,
    /// Count of joint ROM violations across all frames (must be `0`).
    pub rom_violation_count: u64,
    /// Worst observed stance foot-skate [mm] (must be `< 5.0`).
    pub max_foot_skate_mm: f64,
    /// Worst observed stance foot floor elevation error [mm] (must be `<= 1.0`).
    pub max_stance_foot_z_err_mm: f64,
    /// Maximum finite joint angular velocity observed [rad/s].
    pub max_joint_omega_rad_s: f64,
    /// Fraction of frames where every cook's projected CoM stayed inside bipedal support (`1.0`).
    pub com_balance_fraction: f64,
    /// Explicit evidence tag for ergonomic torque fields (`"Color::Estimated"`).
    pub ergonomic_evidence_color: String,
    /// Explicit non-waivable ergonomic no-claim boundary.
    pub ergonomic_no_claim: String,
}

/// One time-sampled frame of `fldt.catering.sim_replay.v2` (superset of v1 frame).
#[derive(Clone, Debug, PartialEq)]
pub struct ReplayFrameV2 {
    /// Simulation timestamp [ms].
    pub t_ms: u64,
    /// Backward-compatible v1 actor 2D samples.
    pub actors: Vec<ReplayActorSample>,
    /// Backward-compatible v1 door samples.
    pub doors: Vec<ReplayDoorSample>,
    /// Backward-compatible v1 speed-rack samples.
    pub racks: Vec<ReplayRackSample>,
    /// Backward-compatible v1 thermal-zone samples.
    pub thermal_zones: Vec<ReplayThermalZoneSample>,
    /// Articulated 29-bone skeletal poses for every cook.
    pub staff_poses: Vec<ReplayStaffPoseV2>,
    /// Active equipment articulation signals on this frame.
    pub equipment_articulations: Vec<ReplayEquipmentArticulationV2>,
}

/// Complete byte-free `fldt.catering.sim_replay.v2` payload.
#[derive(Clone, Debug, PartialEq)]
pub struct SimReplayPayloadV2 {
    /// Frozen schema ID (`"fldt.catering.sim_replay.v2"`).
    pub schema_id: String,
    /// Schema version (`2`).
    pub schema_version: u32,
    /// Backward-compatible v1 schema marker (`"fldt.catering.sim_replay.v1"`).
    pub compat_v1_schema_id: String,
    /// Generic kitchen archetype ID (`^(NSF|ARCH)-[A-Z0-9-]+$`).
    pub archetype_id: String,
    /// Fixed simulation tick duration [ms].
    pub sim_dt_ms: u64,
    /// Room width [m].
    pub room_width_m: f64,
    /// Room depth [m].
    pub room_depth_m: f64,
    /// Canonical 29 bone names in index order.
    pub bone_names: Vec<String>,
    /// Time-ordered replay frames.
    pub frames: Vec<ReplayFrameV2>,
    /// Held-object socket transitions across the run.
    pub socket_transitions: Vec<ReplaySocketTransitionV2>,
    /// Run-level zero-collision, ROM, foot-skate & ergonomic audit summary.
    pub collision_audit: ReplayCollisionAuditV2,
}

/// Encoded canonical JSON artifact for `fldt.catering.sim_replay.v2` with content digests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedReplayArtifactV2 {
    /// Canonical sorted-key compact RFC 8259 JSON string (including trailing BLAKE3 digest).
    pub canonical_json: String,
    /// Pure-Rust FIPS 180-4 SHA-256 hex digest of `canonical_json` (`r2_replay_sha256`).
    pub r2_replay_sha256: String,
    /// Pure-Rust BLAKE3 hex digest of the canonical payload body (embedded in wire JSON).
    pub replay_blake3_hex: String,
    /// Pure-Rust BLAKE3 hex digest of the complete sealed `canonical_json` envelope.
    pub sealed_blake3_hex: String,
    /// Byte length of `canonical_json`.
    pub payload_bytes: usize,
}

fn round_fixed_4(x: f64) -> f64 {
    (x * 10_000.0).round() / 10_000.0
}

fn actor_v1_to_json(a: &ReplayActorSample) -> ReplayJsonValue {
    let mut m = BTreeMap::new();
    m.insert(
        "active_task_id".to_string(),
        ReplayJsonValue::String(a.active_task_id.clone()),
    );
    m.insert(
        "actor_id".to_string(),
        ReplayJsonValue::String(a.actor_id.clone()),
    );
    m.insert(
        "carrying_kg_x10".to_string(),
        ReplayJsonValue::Int(a.carrying_kg_x10),
    );
    m.insert(
        "lumbar_torque_nm_x10".to_string(),
        ReplayJsonValue::Int(a.lumbar_torque_nm_x10),
    );
    m.insert(
        "theta_mrad".to_string(),
        ReplayJsonValue::Int(i64::from(a.theta_mrad)),
    );
    m.insert("x_mm".to_string(), ReplayJsonValue::Int(i64::from(a.x_mm)));
    m.insert("y_mm".to_string(), ReplayJsonValue::Int(i64::from(a.y_mm)));
    m.insert("yielding".to_string(), ReplayJsonValue::Bool(a.yielding));
    ReplayJsonValue::Object(m)
}

fn door_v1_to_json(d: &ReplayDoorSample) -> ReplayJsonValue {
    let mut m = BTreeMap::new();
    m.insert(
        "angle_mrad".to_string(),
        ReplayJsonValue::Int(i64::from(d.angle_mrad)),
    );
    m.insert(
        "door_id".to_string(),
        ReplayJsonValue::String(d.door_id.clone()),
    );
    m.insert(
        "infiltration_w".to_string(),
        ReplayJsonValue::Int(d.infiltration_w),
    );
    m.insert("kind".to_string(), ReplayJsonValue::String(d.kind.clone()));
    m.insert(
        "u_milli".to_string(),
        ReplayJsonValue::Int(i64::from(d.u_milli)),
    );
    ReplayJsonValue::Object(m)
}

fn rack_v1_to_json(r: &ReplayRackSample) -> ReplayJsonValue {
    let mut m = BTreeMap::new();
    m.insert(
        "pan_count".to_string(),
        ReplayJsonValue::Int(i64::from(r.pan_count)),
    );
    m.insert(
        "rack_id".to_string(),
        ReplayJsonValue::String(r.rack_id.clone()),
    );
    m.insert(
        "theta_mrad".to_string(),
        ReplayJsonValue::Int(i64::from(r.theta_mrad)),
    );
    m.insert("x_mm".to_string(), ReplayJsonValue::Int(i64::from(r.x_mm)));
    m.insert("y_mm".to_string(), ReplayJsonValue::Int(i64::from(r.y_mm)));
    ReplayJsonValue::Object(m)
}

fn thermal_v1_to_json(z: &ReplayThermalZoneSample) -> ReplayJsonValue {
    let mut m = BTreeMap::new();
    m.insert("band".to_string(), ReplayJsonValue::String(z.band.clone()));
    m.insert(
        "temp_deci_c".to_string(),
        ReplayJsonValue::Int(i64::from(z.temp_deci_c)),
    );
    m.insert(
        "zone_id".to_string(),
        ReplayJsonValue::String(z.zone_id.clone()),
    );
    ReplayJsonValue::Object(m)
}

fn staff_pose_to_json(p: &ReplayStaffPoseV2) -> ReplayJsonValue {
    let mut m = BTreeMap::new();
    m.insert(
        "active_action".to_string(),
        ReplayJsonValue::String(p.active_action.clone()),
    );
    m.insert(
        "actor_id".to_string(),
        ReplayJsonValue::String(p.actor_id.clone()),
    );
    let quats = p
        .bone_quats_s3
        .iter()
        .map(|q| {
            ReplayJsonValue::Array(vec![
                ReplayJsonValue::Int(i64::from(q.largest_index)),
                ReplayJsonValue::Int(i64::from(q.components[0])),
                ReplayJsonValue::Int(i64::from(q.components[1])),
                ReplayJsonValue::Int(i64::from(q.components[2])),
            ])
        })
        .collect();
    m.insert("bone_quats_s3".to_string(), ReplayJsonValue::Array(quats));
    m.insert(
        "com_inside_support_polygon".to_string(),
        ReplayJsonValue::Bool(p.com_inside_support_polygon),
    );
    m.insert(
        "ergonomic_color".to_string(),
        ReplayJsonValue::String(ERGONOMIC_EVIDENCE_COLOR.to_string()),
    );
    m.insert(
        "gaze_target_mm".to_string(),
        ReplayJsonValue::Array(vec![
            ReplayJsonValue::Int(i64::from(p.gaze_target_mm[0])),
            ReplayJsonValue::Int(i64::from(p.gaze_target_mm[1])),
            ReplayJsonValue::Int(i64::from(p.gaze_target_mm[2])),
        ]),
    );
    m.insert(
        "held_object_socket".to_string(),
        ReplayJsonValue::String(p.held_object_socket.clone()),
    );
    m.insert(
        "left_foot_z_mm".to_string(),
        ReplayJsonValue::Int(i64::from(p.left_foot_z_mm)),
    );
    m.insert(
        "lumbar_torque_nm_est".to_string(),
        ReplayJsonValue::Float(round_fixed_4(p.lumbar_torque_nm_est)),
    );
    m.insert(
        "percentile".to_string(),
        ReplayJsonValue::String(p.percentile.clone()),
    );
    m.insert(
        "right_foot_z_mm".to_string(),
        ReplayJsonValue::Int(i64::from(p.right_foot_z_mm)),
    );
    m.insert(
        "root_x_mm".to_string(),
        ReplayJsonValue::Int(i64::from(p.root_x_mm)),
    );
    m.insert(
        "root_y_mm".to_string(),
        ReplayJsonValue::Int(i64::from(p.root_y_mm)),
    );
    m.insert(
        "root_yaw_mrad".to_string(),
        ReplayJsonValue::Int(i64::from(p.root_yaw_mrad)),
    );
    m.insert(
        "root_z_mm".to_string(),
        ReplayJsonValue::Int(i64::from(p.root_z_mm)),
    );
    m.insert(
        "shoulder_torque_nm_est".to_string(),
        ReplayJsonValue::Float(round_fixed_4(p.shoulder_torque_nm_est)),
    );
    m.insert(
        "stance_foot_skate_mm".to_string(),
        ReplayJsonValue::Float(round_fixed_4(p.stance_foot_skate_mm)),
    );
    ReplayJsonValue::Object(m)
}

fn articulation_to_json(a: &ReplayEquipmentArticulationV2) -> ReplayJsonValue {
    let mut m = BTreeMap::new();
    m.insert(
        "fixture_id".to_string(),
        ReplayJsonValue::String(a.fixture_id.clone()),
    );
    m.insert(
        "signal_kind".to_string(),
        ReplayJsonValue::String(a.signal_kind.clone()),
    );
    m.insert(
        "value".to_string(),
        ReplayJsonValue::Float(round_fixed_4(a.value)),
    );
    ReplayJsonValue::Object(m)
}

fn socket_transition_to_json(t: &ReplaySocketTransitionV2) -> ReplayJsonValue {
    let mut m = BTreeMap::new();
    m.insert(
        "actor_id".to_string(),
        ReplayJsonValue::String(t.actor_id.clone()),
    );
    m.insert(
        "from_socket".to_string(),
        ReplayJsonValue::String(t.from_socket.clone()),
    );
    m.insert(
        "object_id".to_string(),
        ReplayJsonValue::String(t.object_id.clone()),
    );
    m.insert("t_ms".to_string(), ReplayJsonValue::Int(t.t_ms as i64));
    m.insert(
        "to_socket".to_string(),
        ReplayJsonValue::String(t.to_socket.clone()),
    );
    ReplayJsonValue::Object(m)
}

fn payload_body_map(payload: &SimReplayPayloadV2) -> BTreeMap<String, ReplayJsonValue> {
    let mut audit_map = BTreeMap::new();
    audit_map.insert(
        "com_balance_fraction".to_string(),
        ReplayJsonValue::Float(round_fixed_4(payload.collision_audit.com_balance_fraction)),
    );
    audit_map.insert(
        "ergonomic_evidence_color".to_string(),
        ReplayJsonValue::String(payload.collision_audit.ergonomic_evidence_color.clone()),
    );
    audit_map.insert(
        "ergonomic_no_claim".to_string(),
        ReplayJsonValue::String(payload.collision_audit.ergonomic_no_claim.clone()),
    );
    audit_map.insert(
        "max_foot_skate_mm".to_string(),
        ReplayJsonValue::Float(round_fixed_4(payload.collision_audit.max_foot_skate_mm)),
    );
    audit_map.insert(
        "max_joint_omega_rad_s".to_string(),
        ReplayJsonValue::Float(round_fixed_4(payload.collision_audit.max_joint_omega_rad_s)),
    );
    audit_map.insert(
        "max_penetration_mm".to_string(),
        ReplayJsonValue::Float(round_fixed_4(payload.collision_audit.max_penetration_mm)),
    );
    audit_map.insert(
        "max_stance_foot_z_err_mm".to_string(),
        ReplayJsonValue::Float(round_fixed_4(
            payload.collision_audit.max_stance_foot_z_err_mm,
        )),
    );
    audit_map.insert(
        "min_blade_claw_clearance_mm".to_string(),
        ReplayJsonValue::Float(round_fixed_4(
            payload.collision_audit.min_blade_claw_clearance_mm,
        )),
    );
    audit_map.insert(
        "min_clearance_mm".to_string(),
        ReplayJsonValue::Float(round_fixed_4(payload.collision_audit.min_clearance_mm)),
    );
    audit_map.insert(
        "min_fryer_forearm_clearance_mm".to_string(),
        ReplayJsonValue::Float(round_fixed_4(
            payload.collision_audit.min_fryer_forearm_clearance_mm,
        )),
    );
    audit_map.insert(
        "rom_violation_count".to_string(),
        ReplayJsonValue::Int(payload.collision_audit.rom_violation_count as i64),
    );

    let frames = payload
        .frames
        .iter()
        .map(|f| {
            let mut fm = BTreeMap::new();
            fm.insert(
                "actors".to_string(),
                ReplayJsonValue::Array(f.actors.iter().map(actor_v1_to_json).collect()),
            );
            fm.insert(
                "doors".to_string(),
                ReplayJsonValue::Array(f.doors.iter().map(door_v1_to_json).collect()),
            );
            fm.insert(
                "equipment_articulations".to_string(),
                ReplayJsonValue::Array(
                    f.equipment_articulations
                        .iter()
                        .map(articulation_to_json)
                        .collect(),
                ),
            );
            fm.insert(
                "racks".to_string(),
                ReplayJsonValue::Array(f.racks.iter().map(rack_v1_to_json).collect()),
            );
            fm.insert(
                "staff_poses".to_string(),
                ReplayJsonValue::Array(f.staff_poses.iter().map(staff_pose_to_json).collect()),
            );
            fm.insert("t_ms".to_string(), ReplayJsonValue::Int(f.t_ms as i64));
            fm.insert(
                "thermal_zones".to_string(),
                ReplayJsonValue::Array(f.thermal_zones.iter().map(thermal_v1_to_json).collect()),
            );
            ReplayJsonValue::Object(fm)
        })
        .collect();

    let mut root = BTreeMap::new();
    root.insert(
        "archetype_id".to_string(),
        ReplayJsonValue::String(payload.archetype_id.clone()),
    );
    root.insert(
        "bone_names".to_string(),
        ReplayJsonValue::Array(
            payload
                .bone_names
                .iter()
                .map(|b| ReplayJsonValue::String(b.clone()))
                .collect(),
        ),
    );
    root.insert(
        "collision_audit".to_string(),
        ReplayJsonValue::Object(audit_map),
    );
    root.insert(
        "compat_v1_schema_id".to_string(),
        ReplayJsonValue::String(payload.compat_v1_schema_id.clone()),
    );
    root.insert("frames".to_string(), ReplayJsonValue::Array(frames));
    root.insert(
        "max_penetration_mm".to_string(),
        ReplayJsonValue::Float(round_fixed_4(payload.collision_audit.max_penetration_mm)),
    );
    root.insert(
        "room_depth_m".to_string(),
        ReplayJsonValue::Float(round_fixed_4(payload.room_depth_m)),
    );
    root.insert(
        "room_width_m".to_string(),
        ReplayJsonValue::Float(round_fixed_4(payload.room_width_m)),
    );
    root.insert(
        "schema_id".to_string(),
        ReplayJsonValue::String(payload.schema_id.clone()),
    );
    root.insert(
        "schema_version".to_string(),
        ReplayJsonValue::Int(i64::from(payload.schema_version)),
    );
    root.insert(
        "sim_dt_ms".to_string(),
        ReplayJsonValue::Int(payload.sim_dt_ms as i64),
    );
    root.insert(
        "socket_transitions".to_string(),
        ReplayJsonValue::Array(
            payload
                .socket_transitions
                .iter()
                .map(socket_transition_to_json)
                .collect(),
        ),
    );
    root
}

/// Encode a [`SimReplayPayloadV2`] to canonical sorted-key RFC 8259 JSON with trailing BLAKE3 digest.
///
/// Enforces Law V-L16 OEM brand denylist, zero-PII, and zero-video-bytes before emission.
pub fn encode_replay_v2(
    payload: &SimReplayPayloadV2,
) -> Result<EncodedReplayArtifactV2, KitchenHumanError> {
    if payload.schema_id != SIM_REPLAY_V2_SCHEMA_ID {
        return Err(KitchenHumanError::InvalidSpec {
            field: "schema_id",
            detail: format!(
                "expected {SIM_REPLAY_V2_SCHEMA_ID:?}, got {:?}",
                payload.schema_id
            ),
        });
    }
    if payload.bone_names.len() != SKELETON_BONE_COUNT {
        return Err(KitchenHumanError::InvalidSpec {
            field: "bone_names",
            detail: format!(
                "expected {SKELETON_BONE_COUNT} canonical bones, got {}",
                payload.bone_names.len()
            ),
        });
    }

    let mut root_map = payload_body_map(payload);
    let body_value = ReplayJsonValue::Object(root_map.clone());
    assert_replay_json_clean(&body_value).map_err(KitchenHumanError::from_flow)?;
    let body_json = write_canonical_json(&body_value).map_err(KitchenHumanError::from_flow)?;
    let body_blake3 = blake3_hex(body_json.as_bytes());

    // Seal with trailing digest key (`z_replay_blake3_hex` sorts last in canonical BTreeMap order!).
    root_map.insert(
        "z_replay_blake3_hex".to_string(),
        ReplayJsonValue::String(body_blake3.clone()),
    );
    let sealed_value = ReplayJsonValue::Object(root_map);
    assert_replay_json_clean(&sealed_value).map_err(KitchenHumanError::from_flow)?;
    let canonical_json =
        write_canonical_json(&sealed_value).map_err(KitchenHumanError::from_flow)?;

    if let Some(tok) = find_pii_or_video_bytes_leak(&canonical_json) {
        return Err(KitchenHumanError::PrivacyOrVideoBytesForbidden {
            field: "replay_v2_json",
            token: tok,
        });
    }

    let r2_replay_sha256 = sha256_hex(canonical_json.as_bytes());
    let sealed_blake3_hex = blake3_hex(canonical_json.as_bytes());
    let payload_bytes = canonical_json.len();

    Ok(EncodedReplayArtifactV2 {
        canonical_json,
        r2_replay_sha256,
        replay_blake3_hex: body_blake3,
        sealed_blake3_hex,
        payload_bytes,
    })
}

fn get_obj<'a>(
    v: &'a ReplayJsonValue,
    ctx: &str,
) -> Result<&'a BTreeMap<String, ReplayJsonValue>, KitchenHumanError> {
    match v {
        ReplayJsonValue::Object(m) => Ok(m),
        _ => Err(KitchenHumanError::ReplayCodec {
            detail: format!("{ctx}: expected JSON object"),
        }),
    }
}

fn get_str<'a>(
    m: &'a BTreeMap<String, ReplayJsonValue>,
    key: &str,
) -> Result<&'a str, KitchenHumanError> {
    match m.get(key) {
        Some(ReplayJsonValue::String(s)) => Ok(s.as_str()),
        _ => Err(KitchenHumanError::ReplayCodec {
            detail: format!("missing or non-string field {key:?}"),
        }),
    }
}

fn get_f64(m: &BTreeMap<String, ReplayJsonValue>, key: &str) -> Result<f64, KitchenHumanError> {
    match m.get(key) {
        Some(ReplayJsonValue::Float(x)) if x.is_finite() => Ok(*x),
        Some(ReplayJsonValue::Int(i)) => Ok(*i as f64),
        _ => Err(KitchenHumanError::ReplayCodec {
            detail: format!("missing or non-numeric field {key:?}"),
        }),
    }
}

fn get_i64(m: &BTreeMap<String, ReplayJsonValue>, key: &str) -> Result<i64, KitchenHumanError> {
    match m.get(key) {
        Some(ReplayJsonValue::Int(i)) => Ok(*i),
        _ => Err(KitchenHumanError::ReplayCodec {
            detail: format!("missing or non-integer field {key:?}"),
        }),
    }
}

fn get_bool(m: &BTreeMap<String, ReplayJsonValue>, key: &str) -> Result<bool, KitchenHumanError> {
    match m.get(key) {
        Some(ReplayJsonValue::Bool(b)) => Ok(*b),
        _ => Err(KitchenHumanError::ReplayCodec {
            detail: format!("missing or non-boolean field {key:?}"),
        }),
    }
}

fn get_arr<'a>(
    m: &'a BTreeMap<String, ReplayJsonValue>,
    key: &str,
) -> Result<&'a [ReplayJsonValue], KitchenHumanError> {
    match m.get(key) {
        Some(ReplayJsonValue::Array(a)) => Ok(a.as_slice()),
        _ => Err(KitchenHumanError::ReplayCodec {
            detail: format!("missing or non-array field {key:?}"),
        }),
    }
}

/// Decode and cryptographically verify a `fldt.catering.sim_replay.v2` canonical JSON payload.
///
/// Recomputes the trailing BLAKE3 digest over the unsigned body and refuses tampered
/// payloads, Law V-L16 OEM brand leaks, or PII/video-byte leaks.
pub fn decode_replay_v2(input: &str) -> Result<SimReplayPayloadV2, KitchenHumanError> {
    let parsed = parse_canonical_json(input).map_err(KitchenHumanError::from_flow)?;
    assert_replay_json_clean(&parsed).map_err(KitchenHumanError::from_flow)?;
    let root = get_obj(&parsed, "root")?;

    let schema_id = get_str(root, "schema_id")?.to_string();
    if schema_id != SIM_REPLAY_V2_SCHEMA_ID {
        return Err(KitchenHumanError::ReplayCodec {
            detail: format!("unexpected schema_id {schema_id:?}"),
        });
    }
    let schema_version = u32::try_from(get_i64(root, "schema_version")?).map_err(|_| {
        KitchenHumanError::ReplayCodec {
            detail: "negative schema_version".to_string(),
        }
    })?;
    let compat_v1_schema_id = get_str(root, "compat_v1_schema_id")?.to_string();
    if compat_v1_schema_id != SIM_REPLAY_SCHEMA_ID {
        return Err(KitchenHumanError::ReplayCodec {
            detail: format!("unexpected compat_v1_schema_id {compat_v1_schema_id:?}"),
        });
    }

    // Verify trailing BLAKE3 digest integrity!
    let expected_b3 = get_str(root, "z_replay_blake3_hex")?;
    let mut unsigned_map = root.clone();
    unsigned_map.remove("z_replay_blake3_hex");
    let unsigned_json = write_canonical_json(&ReplayJsonValue::Object(unsigned_map))
        .map_err(KitchenHumanError::from_flow)?;
    let actual_b3 = blake3_hex(unsigned_json.as_bytes());
    if actual_b3 != expected_b3 {
        return Err(KitchenHumanError::ReplayCodec {
            detail: format!(
                "trailing BLAKE3 digest mismatch: expected {expected_b3}, computed {actual_b3}"
            ),
        });
    }

    let archetype_id = get_str(root, "archetype_id")?.to_string();
    let sim_dt_ms =
        u64::try_from(get_i64(root, "sim_dt_ms")?).map_err(|_| KitchenHumanError::ReplayCodec {
            detail: "negative sim_dt_ms".to_string(),
        })?;
    let room_width_m = get_f64(root, "room_width_m")?;
    let room_depth_m = get_f64(root, "room_depth_m")?;

    let bone_names_arr = get_arr(root, "bone_names")?;
    let mut bone_names = Vec::with_capacity(bone_names_arr.len());
    for bn in bone_names_arr {
        match bn {
            ReplayJsonValue::String(s) => bone_names.push(s.clone()),
            _ => {
                return Err(KitchenHumanError::ReplayCodec {
                    detail: "non-string bone name".to_string(),
                });
            }
        }
    }
    if bone_names.len() != SKELETON_BONE_COUNT {
        return Err(KitchenHumanError::ReplayCodec {
            detail: format!(
                "expected {SKELETON_BONE_COUNT} bones, got {}",
                bone_names.len()
            ),
        });
    }

    let audit_obj = get_obj(
        root.get("collision_audit")
            .ok_or_else(|| KitchenHumanError::ReplayCodec {
                detail: "missing collision_audit".to_string(),
            })?,
        "collision_audit",
    )?;
    let collision_audit = ReplayCollisionAuditV2 {
        max_penetration_mm: get_f64(audit_obj, "max_penetration_mm")?,
        min_clearance_mm: get_f64(audit_obj, "min_clearance_mm")?,
        min_fryer_forearm_clearance_mm: get_f64(audit_obj, "min_fryer_forearm_clearance_mm")?,
        min_blade_claw_clearance_mm: get_f64(audit_obj, "min_blade_claw_clearance_mm")?,
        rom_violation_count: u64::try_from(get_i64(audit_obj, "rom_violation_count")?).map_err(
            |_| KitchenHumanError::ReplayCodec {
                detail: "negative rom_violation_count".to_string(),
            },
        )?,
        max_foot_skate_mm: get_f64(audit_obj, "max_foot_skate_mm")?,
        max_stance_foot_z_err_mm: get_f64(audit_obj, "max_stance_foot_z_err_mm")?,
        max_joint_omega_rad_s: get_f64(audit_obj, "max_joint_omega_rad_s")?,
        com_balance_fraction: get_f64(audit_obj, "com_balance_fraction")?,
        ergonomic_evidence_color: get_str(audit_obj, "ergonomic_evidence_color")?.to_string(),
        ergonomic_no_claim: get_str(audit_obj, "ergonomic_no_claim")?.to_string(),
    };
    if collision_audit.ergonomic_evidence_color != ERGONOMIC_EVIDENCE_COLOR
        || collision_audit.ergonomic_no_claim != ERGONOMIC_NO_CLAIM
    {
        return Err(KitchenHumanError::ReplayCodec {
            detail:
                "ergonomic evidence tag must remain Color::Estimated with non-waivable no-claim"
                    .to_string(),
        });
    }

    let mut socket_transitions = Vec::new();
    for st_val in get_arr(root, "socket_transitions")? {
        let st = get_obj(st_val, "socket_transition")?;
        socket_transitions.push(ReplaySocketTransitionV2 {
            t_ms: u64::try_from(get_i64(st, "t_ms")?).map_err(|_| {
                KitchenHumanError::ReplayCodec {
                    detail: "negative socket transition t_ms".to_string(),
                }
            })?,
            actor_id: get_str(st, "actor_id")?.to_string(),
            object_id: get_str(st, "object_id")?.to_string(),
            from_socket: get_str(st, "from_socket")?.to_string(),
            to_socket: get_str(st, "to_socket")?.to_string(),
        });
    }

    let mut frames = Vec::new();
    for fr_val in get_arr(root, "frames")? {
        let fm = get_obj(fr_val, "frame")?;
        let t_ms =
            u64::try_from(get_i64(fm, "t_ms")?).map_err(|_| KitchenHumanError::ReplayCodec {
                detail: "negative frame t_ms".to_string(),
            })?;

        let mut actors = Vec::new();
        for av in get_arr(fm, "actors")? {
            let am = get_obj(av, "actor")?;
            let x_mm = i32::try_from(get_i64(am, "x_mm")?).map_err(|_| {
                KitchenHumanError::ReplayCodec {
                    detail: "actor x_mm out of i32 range".to_string(),
                }
            })?;
            let y_mm = i32::try_from(get_i64(am, "y_mm")?).map_err(|_| {
                KitchenHumanError::ReplayCodec {
                    detail: "actor y_mm out of i32 range".to_string(),
                }
            })?;
            let theta_mrad = i32::try_from(get_i64(am, "theta_mrad")?).map_err(|_| {
                KitchenHumanError::ReplayCodec {
                    detail: "actor theta_mrad out of i32 range".to_string(),
                }
            })?;
            actors.push(ReplayActorSample {
                actor_id: get_str(am, "actor_id")?.to_string(),
                x_mm,
                y_mm,
                theta_mrad,
                active_task_id: get_str(am, "active_task_id")?.to_string(),
                carrying_kg_x10: get_i64(am, "carrying_kg_x10")?,
                lumbar_torque_nm_x10: get_i64(am, "lumbar_torque_nm_x10")?,
                yielding: get_bool(am, "yielding")?,
            });
        }

        let mut doors = Vec::new();
        for dv in get_arr(fm, "doors")? {
            let dm = get_obj(dv, "door")?;
            let u_milli = u16::try_from(get_i64(dm, "u_milli")?).map_err(|_| {
                KitchenHumanError::ReplayCodec {
                    detail: "door u_milli out of u16 range".to_string(),
                }
            })?;
            let angle_mrad = i32::try_from(get_i64(dm, "angle_mrad")?).map_err(|_| {
                KitchenHumanError::ReplayCodec {
                    detail: "door angle_mrad out of i32 range".to_string(),
                }
            })?;
            doors.push(ReplayDoorSample {
                door_id: get_str(dm, "door_id")?.to_string(),
                kind: get_str(dm, "kind")?.to_string(),
                u_milli,
                angle_mrad,
                infiltration_w: get_i64(dm, "infiltration_w")?,
            });
        }

        let mut racks = Vec::new();
        for rv in get_arr(fm, "racks")? {
            let rm = get_obj(rv, "rack")?;
            let x_mm = i32::try_from(get_i64(rm, "x_mm")?).map_err(|_| {
                KitchenHumanError::ReplayCodec {
                    detail: "rack x_mm out of i32 range".to_string(),
                }
            })?;
            let y_mm = i32::try_from(get_i64(rm, "y_mm")?).map_err(|_| {
                KitchenHumanError::ReplayCodec {
                    detail: "rack y_mm out of i32 range".to_string(),
                }
            })?;
            let theta_mrad = i32::try_from(get_i64(rm, "theta_mrad")?).map_err(|_| {
                KitchenHumanError::ReplayCodec {
                    detail: "rack theta_mrad out of i32 range".to_string(),
                }
            })?;
            let pan_count = u16::try_from(get_i64(rm, "pan_count")?).map_err(|_| {
                KitchenHumanError::ReplayCodec {
                    detail: "rack pan_count out of u16 range".to_string(),
                }
            })?;
            racks.push(ReplayRackSample {
                rack_id: get_str(rm, "rack_id")?.to_string(),
                x_mm,
                y_mm,
                theta_mrad,
                pan_count,
            });
        }

        let mut thermal_zones = Vec::new();
        for zv in get_arr(fm, "thermal_zones")? {
            let zm = get_obj(zv, "thermal_zone")?;
            let temp_deci_c = i32::try_from(get_i64(zm, "temp_deci_c")?).map_err(|_| {
                KitchenHumanError::ReplayCodec {
                    detail: "thermal_zone temp_deci_c out of i32 range".to_string(),
                }
            })?;
            thermal_zones.push(ReplayThermalZoneSample {
                zone_id: get_str(zm, "zone_id")?.to_string(),
                temp_deci_c,
                band: get_str(zm, "band")?.to_string(),
            });
        }

        let mut staff_poses = Vec::new();
        for spv in get_arr(fm, "staff_poses")? {
            let sp = get_obj(spv, "staff_pose")?;
            let q_arr = get_arr(sp, "bone_quats_s3")?;
            if q_arr.len() != SKELETON_BONE_COUNT {
                return Err(KitchenHumanError::ReplayCodec {
                    detail: format!("expected {SKELETON_BONE_COUNT} bone quats"),
                });
            }
            let mut bone_quats_s3 = [SmallestThreeQuatI16 {
                largest_index: 0,
                components: [0, 0, 0],
            }; SKELETON_BONE_COUNT];
            for (idx, qv) in q_arr.iter().enumerate() {
                let ReplayJsonValue::Array(items) = qv else {
                    return Err(KitchenHumanError::ReplayCodec {
                        detail: "bone_quats_s3 element must be 4-int array".to_string(),
                    });
                };
                if items.len() != 4 {
                    return Err(KitchenHumanError::ReplayCodec {
                        detail: "bone_quats_s3 element length != 4".to_string(),
                    });
                }
                let mut ints = [0i64; 4];
                for (k, item) in items.iter().enumerate() {
                    let ReplayJsonValue::Int(v) = item else {
                        return Err(KitchenHumanError::ReplayCodec {
                            detail: "bone_quats_s3 element must be integer".to_string(),
                        });
                    };
                    ints[k] = *v;
                }
                let li = u8::try_from(ints[0])
                    .ok()
                    .filter(|&v| v <= 3)
                    .ok_or_else(|| KitchenHumanError::ReplayCodec {
                        detail: format!("invalid smallest-three index {}", ints[0]),
                    })?;
                let c0 = i16::try_from(ints[1]).map_err(|_| KitchenHumanError::ReplayCodec {
                    detail: "smallest-three component overflow".to_string(),
                })?;
                let c1 = i16::try_from(ints[2]).map_err(|_| KitchenHumanError::ReplayCodec {
                    detail: "smallest-three component overflow".to_string(),
                })?;
                let c2 = i16::try_from(ints[3]).map_err(|_| KitchenHumanError::ReplayCodec {
                    detail: "smallest-three component overflow".to_string(),
                })?;
                bone_quats_s3[idx] = SmallestThreeQuatI16 {
                    largest_index: li,
                    components: [c0, c1, c2],
                };
            }

            let gaze_arr = get_arr(sp, "gaze_target_mm")?;
            if gaze_arr.len() != 3 {
                return Err(KitchenHumanError::ReplayCodec {
                    detail: "gaze_target_mm must have 3 elements".to_string(),
                });
            }
            let mut gaze_target_mm = [0i32; 3];
            for (k, g) in gaze_arr.iter().enumerate() {
                let ReplayJsonValue::Int(v) = g else {
                    return Err(KitchenHumanError::ReplayCodec {
                        detail: "gaze_target_mm element must be integer".to_string(),
                    });
                };
                gaze_target_mm[k] =
                    i32::try_from(*v).map_err(|_| KitchenHumanError::ReplayCodec {
                        detail: "gaze_target_mm overflow".to_string(),
                    })?;
            }

            staff_poses.push(ReplayStaffPoseV2 {
                actor_id: get_str(sp, "actor_id")?.to_string(),
                percentile: get_str(sp, "percentile")?.to_string(),
                root_x_mm: get_i64(sp, "root_x_mm")? as i32,
                root_y_mm: get_i64(sp, "root_y_mm")? as i32,
                root_z_mm: get_i64(sp, "root_z_mm")? as i32,
                root_yaw_mrad: get_i64(sp, "root_yaw_mrad")? as i32,
                bone_quats_s3,
                active_action: get_str(sp, "active_action")?.to_string(),
                gaze_target_mm,
                com_inside_support_polygon: get_bool(sp, "com_inside_support_polygon")?,
                left_foot_z_mm: get_i64(sp, "left_foot_z_mm")? as i32,
                right_foot_z_mm: get_i64(sp, "right_foot_z_mm")? as i32,
                stance_foot_skate_mm: get_f64(sp, "stance_foot_skate_mm")?,
                held_object_socket: get_str(sp, "held_object_socket")?.to_string(),
                lumbar_torque_nm_est: get_f64(sp, "lumbar_torque_nm_est")?,
                shoulder_torque_nm_est: get_f64(sp, "shoulder_torque_nm_est")?,
            });
        }

        let mut equipment_articulations = Vec::new();
        for ev in get_arr(fm, "equipment_articulations")? {
            let em = get_obj(ev, "equipment_articulation")?;
            equipment_articulations.push(ReplayEquipmentArticulationV2 {
                fixture_id: get_str(em, "fixture_id")?.to_string(),
                signal_kind: get_str(em, "signal_kind")?.to_string(),
                value: get_f64(em, "value")?,
            });
        }

        frames.push(ReplayFrameV2 {
            t_ms,
            actors,
            doors,
            racks,
            thermal_zones,
            staff_poses,
            equipment_articulations,
        });
    }

    Ok(SimReplayPayloadV2 {
        schema_id,
        schema_version,
        compat_v1_schema_id,
        archetype_id,
        sim_dt_ms,
        room_width_m,
        room_depth_m,
        bone_names,
        frames,
        socket_transitions,
        collision_audit,
    })
}
