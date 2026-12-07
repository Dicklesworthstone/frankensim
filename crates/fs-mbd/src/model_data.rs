//! Immutable shared `Arc<ArticulatedModel>` paired with per-world mutable
//! [`ArticulatedData`] and zero-allocation [`StateMask`] pack/unpack/copy APIs.
//!
//! Enables sharing one compiled `Send + Sync` [`ArticulatedModel`] across `N`
//! concurrent simulation threads or batched rollouts (`BatchRunner`, parallel
//! CMA-ES / UQ, FD perturbations) while keeping every mutable state array,
//! contact/constraint scratch buffer, and [`ArticulatedWorkspace`] strictly
//! per-world.

use crate::articulated::workspace::{
    ArticulatedWorkspace, ForwardDynamicsRef, FreeFloatingForwardDynamicsRef, InverseDynamicsRef,
    KinematicsRef, forward_dynamics_into, forward_kinematics_into,
    free_floating_forward_dynamics_into, inverse_dynamics_into,
};
use crate::articulated::{ArticulatedError, ArticulatedModel, BaseState, FreeFloatingBaseState};
use crate::state_mask::{StateLayout, StateMask, StateMaskError};
use fs_ga::{Quat, Se3, So3, Twist, Vec3, Wrench};
use std::sync::Arc;

/// Per-world mutable simulation state and reusable transient scratch paired
/// with a shared immutable `Arc<ArticulatedModel>`.
///
/// Both [`ArticulatedModel`] and [`ArticulatedData`] are `Send + Sync`.
/// Transient scratch (`workspace`, `contact_buffer`, `constraint_buffer`, and
/// `external_wrenches_scratch`) is excluded from [`StateMask`] serialization
/// and from [`Self::state_bits_eq`].
pub struct ArticulatedData {
    model: Arc<ArticulatedModel>,
    layout: StateLayout,
    free_floating: bool,

    // Canonical 15-bit StateMask arrays (ascending bit order 0..15).
    /// Bit 0 (`TIME`): simulation clock, in s.
    pub time: f64,
    /// Bit 1 (`QPOS`): generalized positions (`layout.nq`).
    /// For free-floating trees: `[tx, ty, tz, qw, qx, qy, qz, joint_q...]`.
    pub qpos: Vec<f64>,
    /// Bit 2 (`QVEL`): generalized velocities (`layout.nv`).
    /// For free-floating trees: body twist `[wx, wy, wz, vx, vy, vz, joint_qd...]`.
    pub qvel: Vec<f64>,
    /// Bit 3 (`ACT`): actuator activations (`layout.na`).
    pub act: Vec<f64>,
    /// Bit 4 (`HISTORY`): delayed control/sensor history scalars (`layout.nhistory`).
    pub history: Vec<f64>,
    /// Bit 5 (`WARMSTART`): solver acceleration/impulse warmstart (`layout.nv`).
    pub qacc_warmstart: Vec<f64>,
    /// Bit 6 (`CTRL`): actuator controls (`layout.nu`).
    pub ctrl: Vec<f64>,
    /// Bit 7 (`QFRC_APPLIED`): applied generalized forces (`layout.nv`).
    pub qfrc_applied: Vec<f64>,
    /// Bit 8 (`XFRC_APPLIED`): applied per-link Cartesian wrenches (`6 * layout.nbody`,
    /// ordered `[tx, ty, tz, fx, fy, fz]` matching `fs_ga::Wrench`).
    pub xfrc_applied: Vec<f64>,
    /// Bit 9 (`EQ_ACTIVE`): equality constraint enable flags (`layout.neq`).
    pub eq_active: Vec<bool>,
    /// Bit 10 (`MOCAP_POS`): mocap body world positions (`3 * layout.nmocap`).
    pub mocap_pos: Vec<f64>,
    /// Bit 11 (`MOCAP_QUAT`): mocap body unit quaternions (`4 * layout.nmocap`, `[w, x, y, z]`).
    pub mocap_quat: Vec<f64>,
    /// Bit 12 (`USERDATA`): caller-defined auxiliary state (`layout.nuserdata`).
    pub userdata: Vec<f64>,
    /// Bit 13 (`PLASTIC`): internal plastic / hysteretic state (`layout.nplastic`).
    pub plastic: Vec<f64>,
    /// Bit 14 (`SLEEP`): per-tree / per-island sleep state & wake timer words (`layout.nsleep`).
    pub sleep: Vec<f64>,

    // Per-world transient scratch (never serialized into StateMask buffers).
    workspace: ArticulatedWorkspace,
    /// Reusable per-world contact buffer (impulses / depths / frames).
    pub contact_buffer: Vec<f64>,
    /// Reusable per-world constraint buffer (Jacobians / residuals / multipliers).
    pub constraint_buffer: Vec<f64>,
    external_wrenches_scratch: Vec<Wrench>,
    joint_effort_scratch: Vec<f64>,
}

impl ArticulatedData {
    /// Allocate a prescribed-base per-world [`ArticulatedData`] for `model`.
    #[must_use]
    pub fn new(model: Arc<ArticulatedModel>) -> Self {
        let layout = StateLayout::for_articulated_model(&model, false);
        Self::allocate(model, layout, false)
    }

    /// Allocate a free-floating per-world [`ArticulatedData`] for `model`
    /// (`nq = 7 + dof_count`, `nv = 6 + dof_count`, identity base quaternion).
    #[must_use]
    pub fn free_floating(model: Arc<ArticulatedModel>) -> Self {
        let layout = StateLayout::for_articulated_model(&model, true);
        Self::allocate(model, layout, true)
    }

    /// Allocate a per-world [`ArticulatedData`] with an explicit [`StateLayout`]
    /// (e.g. non-zero `na`, `nhistory`, `neq`, `nmocap`, `nuserdata`, `nplastic`, `nsleep`).
    ///
    /// # Errors
    /// Returns [`StateMaskError::LayoutMismatch`] if `layout.nq`, `layout.nv`,
    /// or `layout.nbody` do not match `model` and `free_floating`, or
    /// [`StateMaskError::SizeOverflow`] if total state size overflows `usize`.
    pub fn with_layout(
        model: Arc<ArticulatedModel>,
        layout: StateLayout,
        free_floating: bool,
    ) -> Result<Self, StateMaskError> {
        let dofs = model.dof_count();
        let expected_nq = if free_floating {
            dofs.checked_add(7).ok_or(StateMaskError::SizeOverflow)?
        } else {
            dofs
        };
        let expected_nv = if free_floating {
            dofs.checked_add(6).ok_or(StateMaskError::SizeOverflow)?
        } else {
            dofs
        };
        if layout.nq != expected_nq
            || layout.nv != expected_nv
            || layout.nbody != model.link_count()
        {
            return Err(StateMaskError::LayoutMismatch);
        }
        let _ = layout.checked_state_size(StateMask::INTEGRATION)?;
        Ok(Self::allocate(model, layout, free_floating))
    }

    fn allocate(model: Arc<ArticulatedModel>, layout: StateLayout, free_floating: bool) -> Self {
        let workspace = ArticulatedWorkspace::new(&model);
        let dofs = model.dof_count();
        let mut qpos = vec![0.0; layout.nq];
        if free_floating && qpos.len() >= 7 {
            qpos[3] = 1.0; // identity quaternion w = 1
        }
        let mut mocap_quat = vec![0.0; 4 * layout.nmocap];
        for slot in mocap_quat.chunks_exact_mut(4) {
            slot[0] = 1.0; // identity quaternion w = 1
        }
        Self {
            model,
            layout,
            free_floating,
            time: 0.0,
            qpos,
            qvel: vec![0.0; layout.nv],
            act: vec![0.0; layout.na],
            history: vec![0.0; layout.nhistory],
            qacc_warmstart: vec![0.0; layout.nv],
            ctrl: vec![0.0; layout.nu],
            qfrc_applied: vec![0.0; layout.nv],
            xfrc_applied: vec![0.0; 6 * layout.nbody],
            eq_active: vec![false; layout.neq],
            mocap_pos: vec![0.0; 3 * layout.nmocap],
            mocap_quat,
            userdata: vec![0.0; layout.nuserdata],
            plastic: vec![0.0; layout.nplastic],
            sleep: vec![0.0; layout.nsleep],
            workspace,
            contact_buffer: Vec::new(),
            constraint_buffer: Vec::new(),
            external_wrenches_scratch: vec![Wrench::default(); layout.nbody],
            joint_effort_scratch: vec![0.0; dofs],
        }
    }

    /// Borrow the shared immutable compiled [`ArticulatedModel`].
    #[must_use]
    pub fn model(&self) -> &Arc<ArticulatedModel> {
        &self.model
    }

    /// Canonical [`StateLayout`] describing segment lengths of this world.
    #[must_use]
    pub const fn layout(&self) -> &StateLayout {
        &self.layout
    }

    /// Returns `true` when `qpos`/`qvel` start with a 7/6-scalar free-floating base.
    #[must_use]
    pub const fn is_free_floating(&self) -> bool {
        self.free_floating
    }

    /// Borrow the per-world zero-alloc [`ArticulatedWorkspace`].
    #[must_use]
    pub fn workspace(&self) -> &ArticulatedWorkspace {
        &self.workspace
    }

    /// Mutably borrow the per-world zero-alloc [`ArticulatedWorkspace`].
    pub fn workspace_mut(&mut self) -> &mut ArticulatedWorkspace {
        &mut self.workspace
    }

    /// Joint position slice (omitting the 7-scalar free base when free-floating).
    #[must_use]
    pub fn joint_positions(&self) -> &[f64] {
        if self.free_floating {
            &self.qpos[7..]
        } else {
            &self.qpos
        }
    }

    /// Mutable joint position slice.
    pub fn joint_positions_mut(&mut self) -> &mut [f64] {
        if self.free_floating {
            &mut self.qpos[7..]
        } else {
            &mut self.qpos
        }
    }

    /// Joint velocity slice (omitting the 6-scalar free base twist when free-floating).
    #[must_use]
    pub fn joint_velocities(&self) -> &[f64] {
        if self.free_floating {
            &self.qvel[6..]
        } else {
            &self.qvel
        }
    }

    /// Mutable joint velocity slice.
    pub fn joint_velocities_mut(&mut self) -> &mut [f64] {
        if self.free_floating {
            &mut self.qvel[6..]
        } else {
            &mut self.qvel
        }
    }

    /// Read the free-floating base pose and body twist from `qpos[0..7]` and
    /// `qvel[0..6]`. Returns `Ok(None)` for a prescribed-base world.
    pub fn free_base_state(&self) -> Result<Option<FreeFloatingBaseState>, StateMaskError> {
        if !self.free_floating {
            return Ok(None);
        }
        let pos = Vec3::new(self.qpos[0], self.qpos[1], self.qpos[2]);
        let rot = So3::try_from_quat(Quat {
            w: self.qpos[3],
            x: self.qpos[4],
            y: self.qpos[5],
            z: self.qpos[6],
        })
        .map_err(|_| StateMaskError::InvalidFreeBasePose)?;
        let pose = Se3::from_parts(rot, pos).map_err(|_| StateMaskError::InvalidFreeBasePose)?;
        let twist = Twist::new(
            Vec3::new(self.qvel[0], self.qvel[1], self.qvel[2]),
            Vec3::new(self.qvel[3], self.qvel[4], self.qvel[5]),
        );
        Ok(Some(FreeFloatingBaseState::new(pose, twist)))
    }

    /// Write a free-floating base pose and body twist into `qpos[0..7]` and `qvel[0..6]`.
    pub fn set_free_base_state(
        &mut self,
        base: FreeFloatingBaseState,
    ) -> Result<(), StateMaskError> {
        if !self.free_floating {
            return Err(StateMaskError::LayoutMismatch);
        }
        let t = base.world_from_base.translation();
        let q = base.world_from_base.rotation();
        let q = q.as_quat();
        self.qpos[0] = t.x;
        self.qpos[1] = t.y;
        self.qpos[2] = t.z;
        self.qpos[3] = q.w;
        self.qpos[4] = q.x;
        self.qpos[5] = q.y;
        self.qpos[6] = q.z;
        self.qvel[0] = base.twist_body.angular.x;
        self.qvel[1] = base.twist_body.angular.y;
        self.qvel[2] = base.twist_body.angular.z;
        self.qvel[3] = base.twist_body.linear.x;
        self.qvel[4] = base.twist_body.linear.y;
        self.qvel[5] = base.twist_body.linear.z;
        Ok(())
    }

    /// Reset all 15 canonical state arrays to default values (restoring identity
    /// quaternions for free-floating base and mocap bodies) while retaining all
    /// `Vec` capacities.
    pub fn reset(&mut self) {
        self.time = 0.0;
        self.qpos.fill(0.0);
        if self.free_floating && self.qpos.len() >= 7 {
            self.qpos[3] = 1.0;
        }
        self.qvel.fill(0.0);
        self.act.fill(0.0);
        self.history.fill(0.0);
        self.qacc_warmstart.fill(0.0);
        self.ctrl.fill(0.0);
        self.qfrc_applied.fill(0.0);
        self.xfrc_applied.fill(0.0);
        self.eq_active.fill(false);
        self.mocap_pos.fill(0.0);
        self.mocap_quat.fill(0.0);
        for slot in self.mocap_quat.chunks_exact_mut(4) {
            slot[0] = 1.0;
        }
        self.userdata.fill(0.0);
        self.plastic.fill(0.0);
        self.sleep.fill(0.0);
        self.contact_buffer.clear();
        self.constraint_buffer.clear();
    }

    /// Total number of `f64` words required to pack `mask`.
    #[must_use]
    pub const fn state_size(&self, mask: StateMask) -> usize {
        self.layout.state_size(mask)
    }

    /// Pack the canonical state segments selected by `mask` into `out` in
    /// ascending bit order (`0..15`), without heap allocation.
    ///
    /// Returns the number of `f64` words written.
    pub fn get_state(&self, mask: StateMask, out: &mut [f64]) -> Result<usize, StateMaskError> {
        let expected = self.layout.checked_state_size(mask)?;
        if out.len() != expected {
            return Err(StateMaskError::BufferLength {
                expected,
                actual: out.len(),
            });
        }
        let mut off = 0usize;
        for bit in mask.iter_single_bits() {
            match bit {
                StateMask::TIME => {
                    out[off] = self.time;
                    off += 1;
                }
                StateMask::QPOS => {
                    let n = self.qpos.len();
                    out[off..off + n].copy_from_slice(&self.qpos);
                    off += n;
                }
                StateMask::QVEL => {
                    let n = self.qvel.len();
                    out[off..off + n].copy_from_slice(&self.qvel);
                    off += n;
                }
                StateMask::ACT => {
                    let n = self.act.len();
                    out[off..off + n].copy_from_slice(&self.act);
                    off += n;
                }
                StateMask::HISTORY => {
                    let n = self.history.len();
                    out[off..off + n].copy_from_slice(&self.history);
                    off += n;
                }
                StateMask::WARMSTART => {
                    let n = self.qacc_warmstart.len();
                    out[off..off + n].copy_from_slice(&self.qacc_warmstart);
                    off += n;
                }
                StateMask::CTRL => {
                    let n = self.ctrl.len();
                    out[off..off + n].copy_from_slice(&self.ctrl);
                    off += n;
                }
                StateMask::QFRC_APPLIED => {
                    let n = self.qfrc_applied.len();
                    out[off..off + n].copy_from_slice(&self.qfrc_applied);
                    off += n;
                }
                StateMask::XFRC_APPLIED => {
                    let n = self.xfrc_applied.len();
                    out[off..off + n].copy_from_slice(&self.xfrc_applied);
                    off += n;
                }
                StateMask::EQ_ACTIVE => {
                    for &active in &self.eq_active {
                        out[off] = if active { 1.0 } else { 0.0 };
                        off += 1;
                    }
                }
                StateMask::MOCAP_POS => {
                    let n = self.mocap_pos.len();
                    out[off..off + n].copy_from_slice(&self.mocap_pos);
                    off += n;
                }
                StateMask::MOCAP_QUAT => {
                    let n = self.mocap_quat.len();
                    out[off..off + n].copy_from_slice(&self.mocap_quat);
                    off += n;
                }
                StateMask::USERDATA => {
                    let n = self.userdata.len();
                    out[off..off + n].copy_from_slice(&self.userdata);
                    off += n;
                }
                StateMask::PLASTIC => {
                    let n = self.plastic.len();
                    out[off..off + n].copy_from_slice(&self.plastic);
                    off += n;
                }
                StateMask::SLEEP => {
                    let n = self.sleep.len();
                    out[off..off + n].copy_from_slice(&self.sleep);
                    off += n;
                }
                _ => return Err(StateMaskError::InvalidMask { bits: bit.bits() }),
            }
        }
        debug_assert_eq!(off, expected);
        Ok(off)
    }

    /// Convenience allocating variant of [`Self::get_state`].
    #[must_use]
    pub fn get_state_vec(&self, mask: StateMask) -> Vec<f64> {
        let mut out = vec![0.0; self.state_size(mask)];
        let _ = self.get_state(mask, &mut out);
        out
    }

    /// Unpack the canonical state segments selected by `mask` from `src` in
    /// ascending bit order (`0..15`). Atomic on `BufferLength` / `NonFiniteFlag`:
    /// refuses without mutating `self`.
    pub fn set_state(&mut self, mask: StateMask, src: &[f64]) -> Result<(), StateMaskError> {
        let expected = self.layout.checked_state_size(mask)?;
        if src.len() != expected {
            return Err(StateMaskError::BufferLength {
                expected,
                actual: src.len(),
            });
        }
        // Pre-validate EQ_ACTIVE words so refusal never partially mutates self.
        if mask.contains(StateMask::EQ_ACTIVE) {
            let mut scan = 0usize;
            for bit in mask.iter_single_bits() {
                let len = self
                    .layout
                    .elem_size(bit)
                    .ok_or(StateMaskError::SizeOverflow)?;
                if bit == StateMask::EQ_ACTIVE {
                    for (idx, &word) in src[scan..scan + len].iter().enumerate() {
                        if word.is_nan() {
                            return Err(StateMaskError::NonFiniteFlag { index: idx });
                        }
                    }
                    break;
                }
                scan += len;
            }
        }
        let mut off = 0usize;
        for bit in mask.iter_single_bits() {
            match bit {
                StateMask::TIME => {
                    self.time = src[off];
                    off += 1;
                }
                StateMask::QPOS => {
                    let n = self.qpos.len();
                    self.qpos.copy_from_slice(&src[off..off + n]);
                    off += n;
                }
                StateMask::QVEL => {
                    let n = self.qvel.len();
                    self.qvel.copy_from_slice(&src[off..off + n]);
                    off += n;
                }
                StateMask::ACT => {
                    let n = self.act.len();
                    self.act.copy_from_slice(&src[off..off + n]);
                    off += n;
                }
                StateMask::HISTORY => {
                    let n = self.history.len();
                    self.history.copy_from_slice(&src[off..off + n]);
                    off += n;
                }
                StateMask::WARMSTART => {
                    let n = self.qacc_warmstart.len();
                    self.qacc_warmstart.copy_from_slice(&src[off..off + n]);
                    off += n;
                }
                StateMask::CTRL => {
                    let n = self.ctrl.len();
                    self.ctrl.copy_from_slice(&src[off..off + n]);
                    off += n;
                }
                StateMask::QFRC_APPLIED => {
                    let n = self.qfrc_applied.len();
                    self.qfrc_applied.copy_from_slice(&src[off..off + n]);
                    off += n;
                }
                StateMask::XFRC_APPLIED => {
                    let n = self.xfrc_applied.len();
                    self.xfrc_applied.copy_from_slice(&src[off..off + n]);
                    off += n;
                }
                StateMask::EQ_ACTIVE => {
                    for dst_flag in &mut self.eq_active {
                        *dst_flag = src[off] != 0.0;
                        off += 1;
                    }
                }
                StateMask::MOCAP_POS => {
                    let n = self.mocap_pos.len();
                    self.mocap_pos.copy_from_slice(&src[off..off + n]);
                    off += n;
                }
                StateMask::MOCAP_QUAT => {
                    let n = self.mocap_quat.len();
                    self.mocap_quat.copy_from_slice(&src[off..off + n]);
                    off += n;
                }
                StateMask::USERDATA => {
                    let n = self.userdata.len();
                    self.userdata.copy_from_slice(&src[off..off + n]);
                    off += n;
                }
                StateMask::PLASTIC => {
                    let n = self.plastic.len();
                    self.plastic.copy_from_slice(&src[off..off + n]);
                    off += n;
                }
                StateMask::SLEEP => {
                    let n = self.sleep.len();
                    self.sleep.copy_from_slice(&src[off..off + n]);
                    off += n;
                }
                _ => return Err(StateMaskError::InvalidMask { bits: bit.bits() }),
            }
        }
        debug_assert_eq!(off, expected);
        Ok(())
    }

    /// Copy only the segments selected by `mask` directly from `src` to `dst`
    /// without intermediate allocation. Requires identical [`StateLayout`] and
    /// base mode (`free_floating`).
    pub fn copy_state(mask: StateMask, src: &Self, dst: &mut Self) -> Result<(), StateMaskError> {
        if src.layout != dst.layout || src.free_floating != dst.free_floating {
            return Err(StateMaskError::LayoutMismatch);
        }
        for bit in mask.iter_single_bits() {
            match bit {
                StateMask::TIME => dst.time = src.time,
                StateMask::QPOS => dst.qpos.copy_from_slice(&src.qpos),
                StateMask::QVEL => dst.qvel.copy_from_slice(&src.qvel),
                StateMask::ACT => dst.act.copy_from_slice(&src.act),
                StateMask::HISTORY => dst.history.copy_from_slice(&src.history),
                StateMask::WARMSTART => dst.qacc_warmstart.copy_from_slice(&src.qacc_warmstart),
                StateMask::CTRL => dst.ctrl.copy_from_slice(&src.ctrl),
                StateMask::QFRC_APPLIED => dst.qfrc_applied.copy_from_slice(&src.qfrc_applied),
                StateMask::XFRC_APPLIED => dst.xfrc_applied.copy_from_slice(&src.xfrc_applied),
                StateMask::EQ_ACTIVE => dst.eq_active.copy_from_slice(&src.eq_active),
                StateMask::MOCAP_POS => dst.mocap_pos.copy_from_slice(&src.mocap_pos),
                StateMask::MOCAP_QUAT => dst.mocap_quat.copy_from_slice(&src.mocap_quat),
                StateMask::USERDATA => dst.userdata.copy_from_slice(&src.userdata),
                StateMask::PLASTIC => dst.plastic.copy_from_slice(&src.plastic),
                StateMask::SLEEP => dst.sleep.copy_from_slice(&src.sleep),
                _ => return Err(StateMaskError::InvalidMask { bits: bit.bits() }),
            }
        }
        Ok(())
    }

    /// Slice `dst_mask` out of a packed buffer `src` (encoded under `src_mask`)
    /// using this world's [`StateLayout`].
    pub fn extract_state(
        &self,
        src: &[f64],
        src_mask: StateMask,
        dst: &mut [f64],
        dst_mask: StateMask,
    ) -> Result<usize, StateMaskError> {
        self.layout.extract_state(src, src_mask, dst, dst_mask)
    }

    /// Bit-exact (`f64::to_bits`) comparison of every state segment selected by
    /// `mask`, ignoring transient scratch buffers (`workspace`, `contact_buffer`,
    /// `constraint_buffer`).
    #[must_use]
    pub fn state_bits_eq(&self, other: &Self, mask: StateMask) -> bool {
        if self.layout != other.layout || self.free_floating != other.free_floating {
            return false;
        }
        let slice_eq = |a: &[f64], b: &[f64]| {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
        };
        for bit in mask.iter_single_bits() {
            let eq = match bit {
                StateMask::TIME => self.time.to_bits() == other.time.to_bits(),
                StateMask::QPOS => slice_eq(&self.qpos, &other.qpos),
                StateMask::QVEL => slice_eq(&self.qvel, &other.qvel),
                StateMask::ACT => slice_eq(&self.act, &other.act),
                StateMask::HISTORY => slice_eq(&self.history, &other.history),
                StateMask::WARMSTART => slice_eq(&self.qacc_warmstart, &other.qacc_warmstart),
                StateMask::CTRL => slice_eq(&self.ctrl, &other.ctrl),
                StateMask::QFRC_APPLIED => slice_eq(&self.qfrc_applied, &other.qfrc_applied),
                StateMask::XFRC_APPLIED => slice_eq(&self.xfrc_applied, &other.xfrc_applied),
                StateMask::EQ_ACTIVE => self.eq_active == other.eq_active,
                StateMask::MOCAP_POS => slice_eq(&self.mocap_pos, &other.mocap_pos),
                StateMask::MOCAP_QUAT => slice_eq(&self.mocap_quat, &other.mocap_quat),
                StateMask::USERDATA => slice_eq(&self.userdata, &other.userdata),
                StateMask::PLASTIC => slice_eq(&self.plastic, &other.plastic),
                StateMask::SLEEP => slice_eq(&self.sleep, &other.sleep),
                _ => false,
            };
            if !eq {
                return false;
            }
        }
        true
    }

    fn populate_external_wrenches(&mut self) {
        for (dst, raw) in self
            .external_wrenches_scratch
            .iter_mut()
            .zip(self.xfrc_applied.chunks_exact(6))
        {
            *dst = Wrench::new(
                Vec3::new(raw[0], raw[1], raw[2]),
                Vec3::new(raw[3], raw[4], raw[5]),
            );
        }
    }

    fn populate_joint_efforts(&mut self) {
        let qfrc_joint = if self.free_floating {
            &self.qfrc_applied[6..]
        } else {
            &self.qfrc_applied
        };
        for (i, dst) in self.joint_effort_scratch.iter_mut().enumerate() {
            let c = self.ctrl.get(i).copied().unwrap_or(0.0);
            *dst = c + qfrc_joint[i];
        }
    }

    /// Evaluate forward kinematics into the per-world [`ArticulatedWorkspace`]
    /// with zero heap allocation.
    pub fn forward_kinematics(
        &mut self,
        base: BaseState,
    ) -> Result<KinematicsRef<'_>, ArticulatedError> {
        let q = if self.free_floating {
            &self.qpos[7..]
        } else {
            &self.qpos
        };
        let qd = if self.free_floating {
            &self.qvel[6..]
        } else {
            &self.qvel
        };
        forward_kinematics_into(&self.model, base, q, qd, &mut self.workspace)
    }

    /// Evaluate prescribed-base inverse dynamics (RNEA) into the per-world
    /// [`ArticulatedWorkspace`] with zero heap allocation.
    pub fn inverse_dynamics(
        &mut self,
        base: BaseState,
        joint_acceleration: &[f64],
        gravity_world: Vec3,
    ) -> Result<InverseDynamicsRef<'_>, ArticulatedError> {
        self.populate_external_wrenches();
        let q = if self.free_floating {
            &self.qpos[7..]
        } else {
            &self.qpos
        };
        let qd = if self.free_floating {
            &self.qvel[6..]
        } else {
            &self.qvel
        };
        inverse_dynamics_into(
            &self.model,
            base,
            q,
            qd,
            joint_acceleration,
            gravity_world,
            &self.external_wrenches_scratch,
            &mut self.workspace,
        )
    }

    /// Evaluate prescribed-base forward dynamics (ABA) into the per-world
    /// [`ArticulatedWorkspace`] with zero heap allocation, combining `ctrl`
    /// (first `min(nu, dof_count)` entries) + `qfrc_applied` and `xfrc_applied`.
    pub fn forward_dynamics(
        &mut self,
        base: BaseState,
        gravity_world: Vec3,
    ) -> Result<ForwardDynamicsRef<'_>, ArticulatedError> {
        self.populate_external_wrenches();
        self.populate_joint_efforts();
        let q = if self.free_floating {
            &self.qpos[7..]
        } else {
            &self.qpos
        };
        let qd = if self.free_floating {
            &self.qvel[6..]
        } else {
            &self.qvel
        };
        forward_dynamics_into(
            &self.model,
            base,
            q,
            qd,
            &self.joint_effort_scratch,
            gravity_world,
            &self.external_wrenches_scratch,
            &mut self.workspace,
        )
    }

    /// Evaluate free-floating forward dynamics (ABA) into the per-world
    /// [`ArticulatedWorkspace`] with zero heap allocation.
    pub fn free_floating_forward_dynamics(
        &mut self,
        base: FreeFloatingBaseState,
        gravity_world: Vec3,
    ) -> Result<FreeFloatingForwardDynamicsRef<'_>, ArticulatedError> {
        self.populate_external_wrenches();
        self.populate_joint_efforts();
        let q = if self.free_floating {
            &self.qpos[7..]
        } else {
            &self.qpos
        };
        let qd = if self.free_floating {
            &self.qvel[6..]
        } else {
            &self.qvel
        };
        free_floating_forward_dynamics_into(
            &self.model,
            base,
            q,
            qd,
            &self.joint_effort_scratch,
            gravity_world,
            &self.external_wrenches_scratch,
            &mut self.workspace,
        )
    }

    /// Advance a prescribed-base articulated world one deterministic
    /// semi-implicit Euler step using ABA (`forward_dynamics_into`), storing
    /// the resulting acceleration in `qacc_warmstart` and advancing `time`.
    /// Performs zero heap allocations.
    ///
    /// When `sleep` is non-empty and `sleep[0] < 0.0` (asleep sentinel), skips
    /// dynamic integration while still advancing `time` so sleeping state
    /// directly governs continuation.
    pub fn step_prescribed_euler(
        &mut self,
        base: BaseState,
        gravity_world: Vec3,
        dt_s: f64,
    ) -> Result<(), ArticulatedError> {
        if !dt_s.is_finite() {
            return Err(ArticulatedError::NonFinite {
                field: "dt_s",
                index: 0,
            });
        }
        if self.free_floating {
            return Err(ArticulatedError::LengthMismatch {
                field: "qpos",
                expected: self.model.dof_count(),
                got: self.layout.nq,
            });
        }
        if self.sleep.first().is_some_and(|&s| s < 0.0) {
            self.time += dt_s;
            return Ok(());
        }
        self.populate_external_wrenches();
        self.populate_joint_efforts();
        let fd = forward_dynamics_into(
            &self.model,
            base,
            &self.qpos,
            &self.qvel,
            &self.joint_effort_scratch,
            gravity_world,
            &self.external_wrenches_scratch,
            &mut self.workspace,
        )?;
        self.qacc_warmstart
            .copy_from_slice(fd.generalized_acceleration);
        for i in 0..self.qvel.len() {
            self.qvel[i] += dt_s * self.qacc_warmstart[i];
            self.qpos[i] += dt_s * self.qvel[i];
        }
        self.time += dt_s;
        Ok(())
    }
}

impl Clone for ArticulatedData {
    fn clone(&self) -> Self {
        let model = Arc::clone(&self.model);
        let workspace = ArticulatedWorkspace::new(&model);
        Self {
            model,
            layout: self.layout,
            free_floating: self.free_floating,
            time: self.time,
            qpos: self.qpos.clone(),
            qvel: self.qvel.clone(),
            act: self.act.clone(),
            history: self.history.clone(),
            qacc_warmstart: self.qacc_warmstart.clone(),
            ctrl: self.ctrl.clone(),
            qfrc_applied: self.qfrc_applied.clone(),
            xfrc_applied: self.xfrc_applied.clone(),
            eq_active: self.eq_active.clone(),
            mocap_pos: self.mocap_pos.clone(),
            mocap_quat: self.mocap_quat.clone(),
            userdata: self.userdata.clone(),
            plastic: self.plastic.clone(),
            sleep: self.sleep.clone(),
            workspace,
            contact_buffer: Vec::new(),
            constraint_buffer: Vec::new(),
            external_wrenches_scratch: vec![Wrench::default(); self.layout.nbody],
            joint_effort_scratch: vec![0.0; self.joint_effort_scratch.len()],
        }
    }
}

impl core::fmt::Debug for ArticulatedData {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ArticulatedData")
            .field("layout", &self.layout)
            .field("free_floating", &self.free_floating)
            .field("time", &self.time)
            .field("qpos", &self.qpos)
            .field("qvel", &self.qvel)
            .field("act", &self.act)
            .field("history", &self.history)
            .field("qacc_warmstart", &self.qacc_warmstart)
            .field("ctrl", &self.ctrl)
            .field("qfrc_applied", &self.qfrc_applied)
            .field("xfrc_applied", &self.xfrc_applied)
            .field("eq_active", &self.eq_active)
            .field("mocap_pos", &self.mocap_pos)
            .field("mocap_quat", &self.mocap_quat)
            .field("userdata", &self.userdata)
            .field("plastic", &self.plastic)
            .field("sleep", &self.sleep)
            .finish_non_exhaustive()
    }
}

/// Compare two [`ArticulatedData`] worlds for semantic physics-state equality
/// across [`StateMask::INTEGRATION`] (`f64::to_bits`), ignoring transient
/// scratch buffers (`workspace`, `contact_buffer`, `constraint_buffer`).
impl PartialEq for ArticulatedData {
    fn eq(&self, other: &Self) -> bool {
        self.state_bits_eq(other, StateMask::INTEGRATION)
    }
}
