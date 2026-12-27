//! Zero-FMA 3D spatial articulated dynamics, CRBA mass matrix + `L D L^T`
//! solver, RNE bias forces with gravity compensation, compliant ground /
//! heightfield contact detection, circular-linked-list sleeping islands, and
//! declarative `set_const` group evaluation (`Fixed`, `Kin0`, `Inert0`, `Spring`).

use super::model::{
    BatchJointKind, BatchStage, BatchStateMask, BatchWorldModel, SetConstGroup, SetConstGroupMask,
    WorldFailure,
};

/// Minimum strictly positive diagonal pivot accepted during `L D L^T` factorization.
const MIN_SPD_PIVOT: f64 = 1.0e-18;
/// Minimum valid quaternion or axis norm.
const MIN_UNIT_NORM: f64 = 1.0e-12;
/// Tangential velocity regularization for smooth dissipative Coulomb contact friction, in m/s.
const CONTACT_FRICTION_VREG: f64 = 1.0e-3;
/// Velocity regularization for dry joint bearing `frictionloss`.
const JOINT_FRICTION_VREG: f64 = 1.0e-3;
/// Minimum reflected inverse mass accepted when converting `dampratio` to `kv`.
const MIN_REFLECTED_INV_MASS: f64 = 1.0e-15;

/// Single active ground/heightfield contact point.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ContactPoint {
    /// Colliding geom index.
    pub geom: usize,
    /// Owning body index.
    pub body: usize,
    /// World-frame contact point, in m.
    pub pos: [f64; 3],
    /// Upward unit ground normal.
    pub normal: [f64; 3],
    /// Positive penetration depth, in m.
    pub depth: f64,
    /// Effective Coulomb friction coefficient `mu`.
    pub friction: f64,
    /// Compliant normal contact stiffness, in N/m.
    pub stiffness: f64,
    /// Compliant normal contact damping, in N*s/m.
    pub damping: f64,
}

/// Dimension upper bounds used to pre-allocate reusable non-persistent worker
/// scratch `BatchWorldData` across heterogeneous (`Mixed-3`) batches with zero
/// hot-loop heap reallocations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MaxBatchDims {
    /// Max `nq`.
    pub nq: usize,
    /// Max `nv`.
    pub nv: usize,
    /// Max `na`.
    pub na: usize,
    /// Max `nhistory`.
    pub nhistory: usize,
    /// Max `nu`.
    pub nu: usize,
    /// Max `nbody`.
    pub nbody: usize,
    /// Max `neq`.
    pub neq: usize,
    /// Max `nmocap`.
    pub nmocap: usize,
    /// Max `nuserdata`.
    pub nuserdata: usize,
    /// Max `nplastic`.
    pub nplastic: usize,
    /// Max `ntree` (`nsleep`).
    pub ntree: usize,
    /// Max `ngeom`.
    pub ngeom: usize,
}

impl MaxBatchDims {
    /// Component-wise maximum incorporating `model`.
    #[must_use]
    pub fn include(self, model: &BatchWorldModel) -> Self {
        Self {
            nq: self.nq.max(model.nq),
            nv: self.nv.max(model.nv),
            na: self.na.max(model.layout.na),
            nhistory: self.nhistory.max(model.layout.nhistory),
            nu: self.nu.max(model.nu),
            nbody: self.nbody.max(model.nbody),
            neq: self.neq.max(model.layout.neq),
            nmocap: self.nmocap.max(model.layout.nmocap),
            nuserdata: self.nuserdata.max(model.layout.nuserdata),
            nplastic: self.nplastic.max(model.layout.nplastic),
            ntree: self.ntree.max(model.ntree),
            ngeom: self.ngeom.max(model.ngeom),
        }
    }
}

/// Per-world (persistent mode) or per-worker (non-persistent / `set_const` scratch)
/// mutable simulation state and transient solver buffers.
#[derive(Debug, Clone)]
pub struct BatchWorldData {
    // --- Canonical 15-bit StateMask arrays ---
    /// Simulation clock, in s.
    pub time: f64,
    /// Generalized positions (`nq`).
    pub qpos: Vec<f64>,
    /// Generalized velocities (`nv`).
    pub qvel: Vec<f64>,
    /// Actuator activations (`na`).
    pub act: Vec<f64>,
    /// Delayed history words (`nhistory`).
    pub history: Vec<f64>,
    /// Solver acceleration warmstart (`nv`).
    pub qacc_warmstart: Vec<f64>,
    /// Actuator control inputs (`nu`).
    pub ctrl: Vec<f64>,
    /// Applied generalized forces (`nv`).
    pub qfrc_applied: Vec<f64>,
    /// Applied per-body Cartesian wrenches (`6 * nbody`, `[tx, ty, tz, fx, fy, fz]`).
    pub xfrc_applied: Vec<f64>,
    /// Equality constraint enable flags (`neq`, `1.0` / `0.0`).
    pub eq_active: Vec<f64>,
    /// Mocap body positions (`3 * nmocap`).
    pub mocap_pos: Vec<f64>,
    /// Mocap body quaternions (`4 * nmocap`, `[w, x, y, z]`).
    pub mocap_quat: Vec<f64>,
    /// User auxiliary state (`nuserdata`).
    pub userdata: Vec<f64>,
    /// Plastic/hysteretic state (`nplastic`).
    pub plastic: Vec<f64>,
    /// Per-tree circular-list sleeping countdown/link words (`ntree`, exact `i32` as `f64`).
    pub sleep: Vec<f64>,

    // --- Cached forward kinematics & inertia (`Position` stage) ---
    /// World body origin (`nbody`).
    pub xpos: Vec<[f64; 3]>,
    /// World body orientation quaternion `[w, x, y, z]` (`nbody`).
    pub xquat: Vec<[f64; 4]>,
    /// World body rotation matrix (`nbody`).
    pub xmat: Vec<[[f64; 3]; 3]>,
    /// World body center of mass (`nbody`).
    pub xipos: Vec<[f64; 3]>,
    /// Per-tree world-origin reference shift to avoid large-coordinate cancellation (`ntree`).
    pub tree_ref: Vec<[f64; 3]>,
    /// Per-tree awake flag (`ntree`).
    pub tree_awake: Vec<bool>,
    /// Per-tree decoded sleep word (`ntree`).
    pub tree_asleep: Vec<i32>,
    /// Spatial motion subspace columns about `tree_ref` (`nv`).
    pub cdof: Vec<[f64; 6]>,
    /// World-aligned 10-float body spatial inertia about `tree_ref` (`nbody`).
    pub cinert: Vec<[f64; 10]>,
    /// Composite rigid-body 10-float inertia (`nbody`).
    pub crb: Vec<[f64; 10]>,
    /// Flat row-major symmetric mass matrix `M(q)` (`nv * nv`).
    pub mass_matrix: Vec<f64>,
    /// Unit lower-triangular factor `L` of implicit metric `M_imp` (`nv * nv`).
    pub implicit_l: Vec<f64>,
    /// Strictly positive diagonal factor `D` of `M_imp` (`nv`).
    pub implicit_d: Vec<f64>,
    /// Active detected contacts for this world.
    pub contacts: Vec<ContactPoint>,
    /// Number of contacts applied on the last velocity stage.
    pub ncon: usize,
    /// Gravitational + passive spring potential energy, in J.
    pub energy_pos: f64,

    // --- Cached velocity & force stage (`Velocity` stage) ---
    /// Body spatial velocity about `tree_ref` (`nbody`).
    pub cvel: Vec<[f64; 6]>,
    /// Body zero-qacc spatial bias acceleration about `tree_ref` (`nbody`).
    pub cacc_bias: Vec<[f64; 6]>,
    /// Scratch spatial wrench accumulator (`nbody`).
    pub cfrc_scratch: Vec<[f64; 6]>,
    /// RNE bias forces (Coriolis + centrifugal + gravity with `gravcomp`) (`nv`).
    pub qfrc_bias: Vec<f64>,
    /// Passive joint spring + damping + dry frictionloss forces (`nv`).
    pub qfrc_passive: Vec<f64>,
    /// Contact forces projected via `J_c^T f_c` (`nv`).
    pub qfrc_contact: Vec<f64>,
    /// Kinetic energy `0.5 * qvel^T M(q) qvel`, in J.
    pub energy_vel: f64,

    // --- Cached acceleration stage (`Acceleration` stage) ---
    /// Actuator generalized forces (`nv`).
    pub qfrc_actuator: Vec<f64>,
    /// Applied Cartesian wrenches projected via `J_b^T xfrc` (`nv`).
    pub qfrc_xfrc: Vec<f64>,
    /// Net right-hand-side generalized forces (`nv`).
    pub qfrc_net: Vec<f64>,
    /// Solved generalized accelerations (`nv`).
    pub qacc: Vec<f64>,

    // --- Transient solve / `set_const` scratch ---
    solve_y: Vec<f64>,
    solve_rhs: Vec<f64>,
    solve_col: Vec<f64>,
    tmp_inv_m: Vec<f64>,
    tmp_com: Vec<[f64; 3]>,
    tmp_jnt_origin: Vec<[f64; 3]>,
    tmp_state_buf: Vec<f64>,

    // --- Instrumentation counters ---
    /// Completed `Position` stage evaluations.
    pub pos_evals: u64,
    /// Completed `Velocity` stage evaluations.
    pub vel_evals: u64,
    /// Completed `step1` (`Position + Velocity`) evaluations.
    pub pos_vel_evals: u64,
    /// Completed `Acceleration` stage evaluations.
    pub acc_evals: u64,
    /// Count of substeps that used `step2` continuation (skipped `Position + Velocity`).
    pub step2_continuations: u64,
    /// Count of tree-steps skipped because the tree was asleep.
    pub sleep_skipped_trees: u64,
    /// Total integrated substeps completed.
    pub steps_completed: u64,
    /// Highest stage computed for the current state.
    pub computed_stage: BatchStage,
}

impl BatchWorldData {
    /// Allocate and reset a [`BatchWorldData`] sized exactly for `model`.
    #[must_use]
    pub fn new(model: &BatchWorldModel) -> Self {
        let dims = MaxBatchDims::default().include(model);
        let mut data = Self::with_max_capacity(dims);
        data.reset_default(model);
        data
    }

    /// Pre-allocate vector capacities for `dims` so switching between heterogeneous
    /// models on a worker thread requires zero heap reallocations.
    #[must_use]
    pub fn with_max_capacity(dims: MaxBatchDims) -> Self {
        let nv2 = dims.nv.saturating_mul(dims.nv);
        let max_state = 1
            + dims.nq
            + dims.nv
            + dims.na
            + dims.nhistory
            + dims.nv
            + dims.nu
            + dims.nv
            + 6 * dims.nbody
            + dims.neq
            + 3 * dims.nmocap
            + 4 * dims.nmocap
            + dims.nuserdata
            + dims.nplastic
            + dims.ntree;
        Self {
            time: 0.0,
            qpos: Vec::with_capacity(dims.nq),
            qvel: Vec::with_capacity(dims.nv),
            act: Vec::with_capacity(dims.na),
            history: Vec::with_capacity(dims.nhistory),
            qacc_warmstart: Vec::with_capacity(dims.nv),
            ctrl: Vec::with_capacity(dims.nu),
            qfrc_applied: Vec::with_capacity(dims.nv),
            xfrc_applied: Vec::with_capacity(6 * dims.nbody),
            eq_active: Vec::with_capacity(dims.neq),
            mocap_pos: Vec::with_capacity(3 * dims.nmocap),
            mocap_quat: Vec::with_capacity(4 * dims.nmocap),
            userdata: Vec::with_capacity(dims.nuserdata),
            plastic: Vec::with_capacity(dims.nplastic),
            sleep: Vec::with_capacity(dims.ntree),
            xpos: Vec::with_capacity(dims.nbody),
            xquat: Vec::with_capacity(dims.nbody),
            xmat: Vec::with_capacity(dims.nbody),
            xipos: Vec::with_capacity(dims.nbody),
            tree_ref: Vec::with_capacity(dims.ntree),
            tree_awake: Vec::with_capacity(dims.ntree),
            tree_asleep: Vec::with_capacity(dims.ntree),
            cdof: Vec::with_capacity(dims.nv),
            cinert: Vec::with_capacity(dims.nbody),
            crb: Vec::with_capacity(dims.nbody),
            mass_matrix: Vec::with_capacity(nv2),
            implicit_l: Vec::with_capacity(nv2),
            implicit_d: Vec::with_capacity(dims.nv),
            contacts: Vec::with_capacity(dims.ngeom),
            ncon: 0,
            energy_pos: 0.0,
            cvel: Vec::with_capacity(dims.nbody),
            cacc_bias: Vec::with_capacity(dims.nbody),
            cfrc_scratch: Vec::with_capacity(dims.nbody),
            qfrc_bias: Vec::with_capacity(dims.nv),
            qfrc_passive: Vec::with_capacity(dims.nv),
            qfrc_contact: Vec::with_capacity(dims.nv),
            energy_vel: 0.0,
            qfrc_actuator: Vec::with_capacity(dims.nv),
            qfrc_xfrc: Vec::with_capacity(dims.nv),
            qfrc_net: Vec::with_capacity(dims.nv),
            qacc: Vec::with_capacity(dims.nv),
            solve_y: Vec::with_capacity(dims.nv),
            solve_rhs: Vec::with_capacity(dims.nv),
            solve_col: Vec::with_capacity(dims.nv),
            tmp_inv_m: Vec::with_capacity(nv2),
            tmp_com: Vec::with_capacity(dims.nbody),
            tmp_jnt_origin: Vec::with_capacity(dims.nv),
            tmp_state_buf: Vec::with_capacity(max_state),
            pos_evals: 0,
            vel_evals: 0,
            pos_vel_evals: 0,
            acc_evals: 0,
            step2_continuations: 0,
            sleep_skipped_trees: 0,
            steps_completed: 0,
            computed_stage: BatchStage::None,
        }
    }

    /// Approximate heap bytes reserved by this [`BatchWorldData`].
    #[must_use]
    pub fn allocated_bytes_estimate(&self) -> usize {
        let f64_elems = self.qpos.capacity()
            + self.qvel.capacity()
            + self.act.capacity()
            + self.history.capacity()
            + self.qacc_warmstart.capacity()
            + self.ctrl.capacity()
            + self.qfrc_applied.capacity()
            + self.xfrc_applied.capacity()
            + self.eq_active.capacity()
            + self.mocap_pos.capacity()
            + self.mocap_quat.capacity()
            + self.userdata.capacity()
            + self.plastic.capacity()
            + self.sleep.capacity()
            + self.mass_matrix.capacity()
            + self.implicit_l.capacity()
            + self.implicit_d.capacity()
            + self.qfrc_bias.capacity()
            + self.qfrc_passive.capacity()
            + self.qfrc_contact.capacity()
            + self.qfrc_actuator.capacity()
            + self.qfrc_xfrc.capacity()
            + self.qfrc_net.capacity()
            + self.qacc.capacity()
            + self.solve_y.capacity()
            + self.solve_rhs.capacity()
            + self.solve_col.capacity()
            + self.tmp_inv_m.capacity()
            + self.tmp_state_buf.capacity();
        f64_elems * core::mem::size_of::<f64>()
            + (self.xpos.capacity()
                + self.xipos.capacity()
                + self.tree_ref.capacity()
                + self.tmp_com.capacity()
                + self.tmp_jnt_origin.capacity())
                * core::mem::size_of::<[f64; 3]>()
            + self.xquat.capacity() * core::mem::size_of::<[f64; 4]>()
            + self.xmat.capacity() * core::mem::size_of::<[[f64; 3]; 3]>()
            + (self.cdof.capacity()
                + self.cvel.capacity()
                + self.cacc_bias.capacity()
                + self.cfrc_scratch.capacity())
                * core::mem::size_of::<[f64; 6]>()
            + (self.cinert.capacity() + self.crb.capacity()) * core::mem::size_of::<[f64; 10]>()
            + self.contacts.capacity() * core::mem::size_of::<ContactPoint>()
            + self.tree_awake.capacity() * core::mem::size_of::<bool>()
            + self.tree_asleep.capacity() * core::mem::size_of::<i32>()
    }

    /// Resize and zero all transient scratch arrays to match `model` without
    /// touching instrumentation counters.
    pub fn scrub_transient(&mut self, model: &BatchWorldModel) {
        let nb = model.nbody;
        let nv = model.nv;
        let nt = model.ntree;
        let nv2 = nv * nv;

        resize_fill(&mut self.xpos, nb, [0.0; 3]);
        resize_fill(&mut self.xquat, nb, [1.0, 0.0, 0.0, 0.0]);
        resize_fill(
            &mut self.xmat,
            nb,
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        );
        resize_fill(&mut self.xipos, nb, [0.0; 3]);
        resize_fill(&mut self.tree_ref, nt, [0.0; 3]);
        resize_fill(&mut self.tree_awake, nt, true);
        let init_wake = -(1 + model.sleep.min_awake_steps as i32);
        resize_fill(&mut self.tree_asleep, nt, init_wake);
        resize_fill(&mut self.cdof, nv, [0.0; 6]);
        resize_fill(&mut self.cinert, nb, [0.0; 10]);
        resize_fill(&mut self.crb, nb, [0.0; 10]);
        resize_fill(&mut self.mass_matrix, nv2, 0.0);
        resize_fill(&mut self.implicit_l, nv2, 0.0);
        resize_fill(&mut self.implicit_d, nv, 0.0);
        self.contacts.clear();
        self.ncon = 0;
        self.energy_pos = 0.0;

        resize_fill(&mut self.cvel, nb, [0.0; 6]);
        resize_fill(&mut self.cacc_bias, nb, [0.0; 6]);
        resize_fill(&mut self.cfrc_scratch, nb, [0.0; 6]);
        resize_fill(&mut self.qfrc_bias, nv, 0.0);
        resize_fill(&mut self.qfrc_passive, nv, 0.0);
        resize_fill(&mut self.qfrc_contact, nv, 0.0);
        self.energy_vel = 0.0;

        resize_fill(&mut self.qfrc_actuator, nv, 0.0);
        resize_fill(&mut self.qfrc_xfrc, nv, 0.0);
        resize_fill(&mut self.qfrc_net, nv, 0.0);
        resize_fill(&mut self.qacc, nv, 0.0);

        resize_fill(&mut self.solve_y, nv, 0.0);
        resize_fill(&mut self.solve_rhs, nv, 0.0);
        resize_fill(&mut self.solve_col, nv, 0.0);
        resize_fill(&mut self.tmp_inv_m, nv2, 0.0);
        resize_fill(&mut self.tmp_com, nb, [0.0; 3]);
        resize_fill(&mut self.tmp_jnt_origin, nv, [0.0; 3]);
        self.computed_stage = BatchStage::None;
    }

    /// Completely reset and scrub all state and transient buffers to `model`'s
    /// default `qpos0` configuration (preserving zero residual from any prior world
    /// or failed step).
    pub fn reset_default(&mut self, model: &BatchWorldModel) {
        let lay = model.layout;
        self.time = 0.0;
        self.qpos.clear();
        self.qpos.extend_from_slice(&model.qpos0);
        resize_fill(&mut self.qvel, lay.nv, 0.0);
        resize_fill(&mut self.act, lay.na, 0.0);
        resize_fill(&mut self.history, lay.nhistory, 0.0);
        resize_fill(&mut self.qacc_warmstart, lay.nv, 0.0);
        resize_fill(&mut self.ctrl, lay.nu, 0.0);
        resize_fill(&mut self.qfrc_applied, lay.nv, 0.0);
        resize_fill(&mut self.xfrc_applied, 6 * lay.nbody, 0.0);
        resize_fill(&mut self.eq_active, lay.neq, 0.0);
        resize_fill(&mut self.mocap_pos, 3 * lay.nmocap, 0.0);
        resize_fill(&mut self.mocap_quat, 4 * lay.nmocap, 0.0);
        for chunk in self.mocap_quat.chunks_exact_mut(4) {
            chunk[0] = 1.0;
        }
        resize_fill(&mut self.userdata, lay.nuserdata, 0.0);
        resize_fill(&mut self.plastic, lay.nplastic, 0.0);
        let init_wake = f64::from(-(1 + model.sleep.min_awake_steps as i32));
        resize_fill(&mut self.sleep, lay.nsleep, init_wake);
        self.scrub_transient(model);
    }

    /// Reset to keyframe `key_idx` on `model`.
    pub fn reset_keyframe(&mut self, model: &BatchWorldModel, key_idx: usize) {
        self.reset_default(model);
        let kf = &model.keyframes[key_idx];
        self.time = kf.time;
        self.qpos.copy_from_slice(&kf.qpos);
        self.qvel.copy_from_slice(&kf.qvel);
        if !kf.act.is_empty() {
            self.act.copy_from_slice(&kf.act);
        }
        if !kf.ctrl.is_empty() {
            self.ctrl.copy_from_slice(&kf.ctrl);
        }
    }

    /// Pack canonical `mask` segments in ascending bit order into `dst`.
    pub fn pack_state(&self, mask: BatchStateMask, dst: &mut [f64]) {
        let mut off = 0usize;
        if mask.contains(BatchStateMask::TIME) {
            dst[off] = self.time;
            off += 1;
        }
        copy_seg(mask, BatchStateMask::QPOS, &self.qpos, dst, &mut off);
        copy_seg(mask, BatchStateMask::QVEL, &self.qvel, dst, &mut off);
        copy_seg(mask, BatchStateMask::ACT, &self.act, dst, &mut off);
        copy_seg(mask, BatchStateMask::HISTORY, &self.history, dst, &mut off);
        copy_seg(
            mask,
            BatchStateMask::WARMSTART,
            &self.qacc_warmstart,
            dst,
            &mut off,
        );
        copy_seg(mask, BatchStateMask::CTRL, &self.ctrl, dst, &mut off);
        copy_seg(
            mask,
            BatchStateMask::QFRC_APPLIED,
            &self.qfrc_applied,
            dst,
            &mut off,
        );
        copy_seg(
            mask,
            BatchStateMask::XFRC_APPLIED,
            &self.xfrc_applied,
            dst,
            &mut off,
        );
        copy_seg(
            mask,
            BatchStateMask::EQ_ACTIVE,
            &self.eq_active,
            dst,
            &mut off,
        );
        copy_seg(
            mask,
            BatchStateMask::MOCAP_POS,
            &self.mocap_pos,
            dst,
            &mut off,
        );
        copy_seg(
            mask,
            BatchStateMask::MOCAP_QUAT,
            &self.mocap_quat,
            dst,
            &mut off,
        );
        copy_seg(
            mask,
            BatchStateMask::USERDATA,
            &self.userdata,
            dst,
            &mut off,
        );
        copy_seg(mask, BatchStateMask::PLASTIC, &self.plastic, dst, &mut off);
        copy_seg(mask, BatchStateMask::SLEEP, &self.sleep, dst, &mut off);
    }

    /// Unpack canonical `mask` segments in ascending bit order from `src`.
    /// Resizes segments to match `model.layout` if needed (zero-alloc within capacity).
    #[allow(clippy::too_many_lines)]
    pub fn unpack_state(&mut self, model: &BatchWorldModel, mask: BatchStateMask, src: &[f64]) {
        let lay = model.layout;
        let mut off = 0usize;
        if mask.contains(BatchStateMask::TIME) {
            self.time = src[off];
            off += 1;
        }
        read_seg(
            mask,
            BatchStateMask::QPOS,
            lay.nq,
            &mut self.qpos,
            src,
            &mut off,
        );
        read_seg(
            mask,
            BatchStateMask::QVEL,
            lay.nv,
            &mut self.qvel,
            src,
            &mut off,
        );
        read_seg(
            mask,
            BatchStateMask::ACT,
            lay.na,
            &mut self.act,
            src,
            &mut off,
        );
        read_seg(
            mask,
            BatchStateMask::HISTORY,
            lay.nhistory,
            &mut self.history,
            src,
            &mut off,
        );
        read_seg(
            mask,
            BatchStateMask::WARMSTART,
            lay.nv,
            &mut self.qacc_warmstart,
            src,
            &mut off,
        );
        read_seg(
            mask,
            BatchStateMask::CTRL,
            lay.nu,
            &mut self.ctrl,
            src,
            &mut off,
        );
        read_seg(
            mask,
            BatchStateMask::QFRC_APPLIED,
            lay.nv,
            &mut self.qfrc_applied,
            src,
            &mut off,
        );
        read_seg(
            mask,
            BatchStateMask::XFRC_APPLIED,
            6 * lay.nbody,
            &mut self.xfrc_applied,
            src,
            &mut off,
        );
        read_seg(
            mask,
            BatchStateMask::EQ_ACTIVE,
            lay.neq,
            &mut self.eq_active,
            src,
            &mut off,
        );
        read_seg(
            mask,
            BatchStateMask::MOCAP_POS,
            3 * lay.nmocap,
            &mut self.mocap_pos,
            src,
            &mut off,
        );
        read_seg(
            mask,
            BatchStateMask::MOCAP_QUAT,
            4 * lay.nmocap,
            &mut self.mocap_quat,
            src,
            &mut off,
        );
        read_seg(
            mask,
            BatchStateMask::USERDATA,
            lay.nuserdata,
            &mut self.userdata,
            src,
            &mut off,
        );
        read_seg(
            mask,
            BatchStateMask::PLASTIC,
            lay.nplastic,
            &mut self.plastic,
            src,
            &mut off,
        );
        read_seg(
            mask,
            BatchStateMask::SLEEP,
            lay.nsleep,
            &mut self.sleep,
            src,
            &mut off,
        );
    }

    /// Check whether this persistent `BatchWorldData` holds valid `Position + Velocity`
    /// stages matching `incoming_row` everywhere outside `step2`-only inputs
    /// (`CTRL | QFRC_APPLIED | XFRC_APPLIED`, or awake-only `CTRL` when any tree is asleep).
    pub fn can_continue_step2(&mut self, model: &BatchWorldModel, incoming_row: &[f64]) -> bool {
        if self.computed_stage < BatchStage::Velocity {
            return false;
        }
        let nstate = model.layout.integration_size();
        if incoming_row.len() != nstate {
            return false;
        }
        // Pack current loaded state into reusable buffer with zero allocation.
        let mut buf = core::mem::take(&mut self.tmp_state_buf);
        buf.resize(nstate, 0.0);
        self.pack_state(BatchStateMask::INTEGRATION, &mut buf);

        let (input_start, input_end) = model.layout.step2_input_bounds();
        let any_asleep = model.sleep.enabled && self.tree_awake.iter().any(|&a| !a);

        let prefix_ok = buf[..input_start]
            .iter()
            .zip(&incoming_row[..input_start])
            .all(|(a, b)| a.to_bits() == b.to_bits());
        let suffix_ok = buf[input_end..]
            .iter()
            .zip(&incoming_row[input_end..])
            .all(|(a, b)| a.to_bits() == b.to_bits());

        let inputs_ok = if any_asleep {
            // When any tree sleeps, applied wrenches wake trees in `Position` stage,
            // and `ctrl` changes on actuators targeting sleeping trees also require
            // re-running wake logic in `step1`.
            let ctrl_end = input_start + model.nu;
            let wrenches_same = buf[ctrl_end..input_end]
                .iter()
                .zip(&incoming_row[ctrl_end..input_end])
                .all(|(a, b)| a.to_bits() == b.to_bits());
            let asleep_ctrl_same = (0..model.nu).all(|a| {
                let tid = model.dof_tree[model.act_dof[a]];
                if self.tree_awake[tid] {
                    true
                } else {
                    buf[input_start + a].to_bits() == incoming_row[input_start + a].to_bits()
                }
            });
            wrenches_same && asleep_ctrl_same
        } else {
            true
        };

        self.tmp_state_buf = buf;
        prefix_ok && suffix_ok && inputs_ok
    }

    /// Number of currently awake kinematic trees.
    #[must_use]
    pub fn awake_tree_count(&self) -> usize {
        self.tree_awake.iter().filter(|&&a| a).count()
    }
}

#[inline]
fn resize_fill<T: Copy>(vec: &mut Vec<T>, len: usize, val: T) {
    vec.clear();
    vec.resize(len, val);
}

#[inline]
fn copy_seg(
    mask: BatchStateMask,
    bit: BatchStateMask,
    src: &[f64],
    dst: &mut [f64],
    off: &mut usize,
) {
    if mask.contains(bit) {
        let len = src.len();
        dst[*off..*off + len].copy_from_slice(src);
        *off += len;
    }
}

#[inline]
fn read_seg(
    mask: BatchStateMask,
    bit: BatchStateMask,
    len: usize,
    dst: &mut Vec<f64>,
    src: &[f64],
    off: &mut usize,
) {
    if mask.contains(bit) {
        dst.clear();
        dst.extend_from_slice(&src[*off..*off + len]);
        *off += len;
    }
}

// --- Zero-FMA 3D vector, quaternion, and spatial algebra helpers ---

#[inline]
fn vadd(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn vsub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn vscale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn vdot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn vcross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn vnorm(a: [f64; 3]) -> f64 {
    vdot(a, a).sqrt()
}

#[inline]
fn qnorm_checked(q: [f64; 4]) -> Option<[f64; 4]> {
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !n2.is_finite() {
        return None;
    }
    let n = n2.sqrt();
    if n <= MIN_UNIT_NORM {
        return None;
    }
    let inv = 1.0 / n;
    Some([q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv])
}

#[inline]
fn qmul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

#[inline]
fn q_axis_angle(axis: [f64; 3], angle: f64) -> [f64; 4] {
    let half = 0.5 * angle;
    let s = half.sin();
    let c = half.cos();
    [c, axis[0] * s, axis[1] * s, axis[2] * s]
}

#[inline]
fn q_to_mat3(q: [f64; 4]) -> [[f64; 3]; 3] {
    let [w, x, y, z] = q;
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;
    [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ]
}

#[inline]
fn m3_vec(r: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
        r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
        r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
    ]
}

#[inline]
fn m3_diag_m3t_sym(r: [[f64; 3]; 3], d: [f64; 3]) -> [f64; 6] {
    let entry = |row: usize, col: usize| -> f64 {
        r[row][0] * d[0] * r[col][0] + r[row][1] * d[1] * r[col][1] + r[row][2] * d[2] * r[col][2]
    };
    [
        entry(0, 0),
        entry(1, 1),
        entry(2, 2),
        entry(0, 1),
        entry(0, 2),
        entry(1, 2),
    ]
}

/// Construct a 10-float world-aligned spatial inertia `[m, hx, hy, hz, jxx, jyy, jzz, jxy, jxz, jyz]`
/// expressed about the tree reference point (`c_rel = xipos - tree_ref`).
#[inline]
fn make_cinert(m: f64, c_rel: [f64; 3], r: [[f64; 3]; 3], i_diag: [f64; 3]) -> [f64; 10] {
    let ic = m3_diag_m3t_sym(r, i_diag);
    let [cx, cy, cz] = c_rel;
    let r2 = cx * cx + cy * cy + cz * cz;
    [
        m,
        m * cx,
        m * cy,
        m * cz,
        ic[0] + m * (r2 - cx * cx),
        ic[1] + m * (r2 - cy * cy),
        ic[2] + m * (r2 - cz * cz),
        ic[3] - m * cx * cy,
        ic[4] - m * cx * cz,
        ic[5] - m * cy * cz,
    ]
}

#[inline]
fn cinert_add(a: [f64; 10], b: [f64; 10]) -> [f64; 10] {
    let out: [f64; 10] = core::array::from_fn(|k| a[k] + b[k]);
    out
}

#[inline]
fn cinert_mul(iner: [f64; 10], v: [f64; 6]) -> [f64; 6] {
    let [m, hx, hy, hz, jxx, jyy, jzz, jxy, jxz, jyz] = iner;
    let [wx, wy, wz, vx, vy, vz] = v;
    let h = [hx, hy, hz];
    let w = [wx, wy, wz];
    let vl = [vx, vy, vz];
    let jw0 = jxx * wx + jxy * wy + jxz * wz;
    let jw1 = jxy * wx + jyy * wy + jyz * wz;
    let jw2 = jxz * wx + jyz * wy + jzz * wz;
    let hxv = vcross(h, vl);
    let wxh = vcross(w, h);
    [
        jw0 + hxv[0],
        jw1 + hxv[1],
        jw2 + hxv[2],
        m * vx + wxh[0],
        m * vy + wxh[1],
        m * vz + wxh[2],
    ]
}

#[inline]
fn cross_motion(a: [f64; 6], b: [f64; 6]) -> [f64; 6] {
    let wa = [a[0], a[1], a[2]];
    let va = [a[3], a[4], a[5]];
    let wb = [b[0], b[1], b[2]];
    let vb = [b[3], b[4], b[5]];
    let ang = vcross(wa, wb);
    let lin = vadd(vcross(wa, vb), vcross(va, wb));
    [ang[0], ang[1], ang[2], lin[0], lin[1], lin[2]]
}

#[inline]
fn cross_force(v: [f64; 6], f: [f64; 6]) -> [f64; 6] {
    let w = [v[0], v[1], v[2]];
    let vl = [v[3], v[4], v[5]];
    let tau = [f[0], f[1], f[2]];
    let fl = [f[3], f[4], f[5]];
    let ang = vadd(vcross(w, tau), vcross(vl, fl));
    let lin = vcross(w, fl);
    [ang[0], ang[1], ang[2], lin[0], lin[1], lin[2]]
}

#[inline]
fn sdot(a: [f64; 6], b: [f64; 6]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4] + a[5] * b[5]
}

#[inline]
fn sadd(a: [f64; 6], b: [f64; 6]) -> [f64; 6] {
    [
        a[0] + b[0],
        a[1] + b[1],
        a[2] + b[2],
        a[3] + b[3],
        a[4] + b[4],
        a[5] + b[5],
    ]
}

#[inline]
fn ssub(a: [f64; 6], b: [f64; 6]) -> [f64; 6] {
    [
        a[0] - b[0],
        a[1] - b[1],
        a[2] - b[2],
        a[3] - b[3],
        a[4] - b[4],
        a[5] - b[5],
    ]
}

#[inline]
fn sscale(a: [f64; 6], s: f64) -> [f64; 6] {
    [a[0] * s, a[1] * s, a[2] * s, a[3] * s, a[4] * s, a[5] * s]
}

#[inline]
fn vec3_at(slice: &[f64], idx: usize) -> [f64; 3] {
    let o = 3 * idx;
    [slice[o], slice[o + 1], slice[o + 2]]
}

#[inline]
fn quat_at(slice: &[f64], idx: usize) -> [f64; 4] {
    let o = 4 * idx;
    [slice[o], slice[o + 1], slice[o + 2], slice[o + 3]]
}

/// Exact dense symmetric `L D L^T` factorization (`mat` row-major `n x n`).
fn ldlt_factor_into(
    world_id: usize,
    mat: &[f64],
    l_out: &mut [f64],
    d_out: &mut [f64],
    n: usize,
) -> Result<(), WorldFailure> {
    l_out.fill(0.0);
    for i in 0..n {
        l_out[i * n + i] = 1.0;
        for j in 0..i {
            let mut sum = mat[i * n + j];
            for k in 0..j {
                sum -= l_out[i * n + k] * d_out[k] * l_out[j * n + k];
            }
            l_out[i * n + j] = sum / d_out[j];
        }
        let mut diag = mat[i * n + i];
        for k in 0..i {
            let lik = l_out[i * n + k];
            diag -= lik * lik * d_out[k];
        }
        if !diag.is_finite() || diag <= MIN_SPD_PIVOT {
            return Err(WorldFailure::NonSpdMassMatrix {
                world: world_id,
                dof: i,
                pivot: diag,
            });
        }
        d_out[i] = diag;
    }
    Ok(())
}

/// Solve `(L D L^T) x = rhs` in place using pre-allocated `y_buf`.
fn ldlt_solve_into(
    l_mat: &[f64],
    d_vec: &[f64],
    rhs: &[f64],
    y_buf: &mut [f64],
    x_out: &mut [f64],
    n: usize,
) {
    for i in 0..n {
        let mut sum = rhs[i];
        for k in 0..i {
            sum -= l_mat[i * n + k] * y_buf[k];
        }
        y_buf[i] = sum;
    }
    for i in (0..n).rev() {
        let mut sum = y_buf[i] / d_vec[i];
        for k in (i + 1)..n {
            sum -= l_mat[k * n + i] * x_out[k];
        }
        x_out[i] = sum;
    }
}

// --- Circular-linked-list sleeping state decoding & validation ---

fn decode_and_validate_sleep(
    world_id: usize,
    model: &BatchWorldModel,
    data: &mut BatchWorldData,
) -> Result<(), WorldFailure> {
    let nt = model.ntree;
    data.tree_asleep.resize(nt, -1);
    data.tree_awake.resize(nt, true);
    if !model.sleep.enabled {
        let init_wake = -(1 + model.sleep.min_awake_steps as i32);
        data.tree_asleep.fill(init_wake);
        data.tree_awake.fill(true);
        return Ok(());
    }
    for t in 0..nt {
        let raw = data.sleep[t];
        if !raw.is_finite() || raw.fract() != 0.0 || raw < f64::from(i32::MIN + 1) {
            return Err(WorldFailure::CorruptedSleepState {
                world: world_id,
                tree: t,
                raw_word: raw,
            });
        }
        let val = raw as i32;
        if val >= nt as i32 {
            return Err(WorldFailure::CorruptedSleepState {
                world: world_id,
                tree: t,
                raw_word: raw,
            });
        }
        data.tree_asleep[t] = val;
        data.tree_awake[t] = val < 0;
    }
    // Validate circular singly-linked cycles for all sleeping trees (reject lassos / awake pointers).
    for start in 0..nt {
        if data.tree_asleep[start] < 0 {
            continue;
        }
        let mut cur = start;
        let mut returned = false;
        for _ in 0..nt {
            let nxt = data.tree_asleep[cur];
            if nxt < 0 || (nxt as usize) >= nt {
                return Err(WorldFailure::CorruptedSleepState {
                    world: world_id,
                    tree: cur,
                    raw_word: data.sleep[cur],
                });
            }
            cur = nxt as usize;
            if cur == start {
                returned = true;
                break;
            }
        }
        if !returned {
            return Err(WorldFailure::CorruptedSleepState {
                world: world_id,
                tree: start,
                raw_word: data.sleep[start],
            });
        }
    }
    Ok(())
}

fn wake_cycle(tree_asleep: &mut [i32], tree_awake: &mut [bool], start: usize, wake_val: i32) {
    if tree_asleep[start] < 0 {
        tree_asleep[start] = wake_val;
        tree_awake[start] = true;
        return;
    }
    let nt = tree_asleep.len();
    let mut cur = start;
    for _ in 0..nt {
        let nxt = tree_asleep[cur];
        tree_asleep[cur] = wake_val;
        tree_awake[cur] = true;
        if nxt < 0 || (nxt as usize) == start {
            break;
        }
        cur = nxt as usize;
    }
}

fn apply_wake_checks(model: &BatchWorldModel, data: &mut BatchWorldData) {
    if !model.sleep.enabled {
        return;
    }
    let wake_val = -(1 + model.sleep.min_awake_steps as i32);
    // Policy refusal wakes sleeping trees.
    for t in 0..model.ntree {
        if !data.tree_awake[t] && !model.tree_sleep_policy[t].permits_sleep() {
            wake_cycle(&mut data.tree_asleep, &mut data.tree_awake, t, wake_val);
        }
    }
    // Nonzero qvel or qfrc_applied wakes owning tree's sleeping cycle.
    for i in 0..model.nv {
        let t = model.dof_tree[i];
        if !data.tree_awake[t] && (data.qvel[i] != 0.0 || data.qfrc_applied[i] != 0.0) {
            wake_cycle(&mut data.tree_asleep, &mut data.tree_awake, t, wake_val);
        }
    }
    // Nonzero xfrc_applied wakes owning tree's sleeping cycle.
    for b in 0..model.nbody {
        let t = model.body_tree[b];
        if !data.tree_awake[t] {
            let base = 6 * b;
            let has_ext = (0..6).any(|k| data.xfrc_applied[base + k] != 0.0);
            if has_ext {
                wake_cycle(&mut data.tree_asleep, &mut data.tree_awake, t, wake_val);
            }
        }
    }
    // Nonzero actuator command force wakes owning tree's sleeping cycle.
    let f_tol = model.sleep.actuator_wake_tolerance;
    for a in 0..model.nu {
        let dof = model.act_dof[a];
        let t = model.dof_tree[dof];
        if data.tree_awake[t] {
            continue;
        }
        let u_raw = data.ctrl[a];
        if !u_raw.is_finite() {
            wake_cycle(&mut data.tree_asleep, &mut data.tree_awake, t, wake_val);
            continue;
        }
        let u = clamp_range(u_raw, model.act_ctrl_range[a]);
        let gear = model.act_gear[a];
        let kp = model.act_kp[a];
        let f_cmd = if kp > 0.0 {
            let q_dof = scalar_joint_qpos(model, &data.qpos, dof);
            kp * (u - gear * q_dof)
        } else {
            u
        };
        let f_clamped = clamp_range(f_cmd, model.act_force_range[a]);
        if (gear * f_clamped).abs() > f_tol {
            wake_cycle(&mut data.tree_asleep, &mut data.tree_awake, t, wake_val);
        }
    }
    for t in 0..model.ntree {
        data.sleep[t] = f64::from(data.tree_asleep[t]);
    }
}

#[inline]
fn clamp_range(val: f64, range: [f64; 2]) -> f64 {
    let mut out = val;
    if out < range[0] {
        out = range[0];
    }
    if out > range[1] {
        out = range[1];
    }
    out
}

#[inline]
fn scalar_joint_qpos(model: &BatchWorldModel, qpos: &[f64], dof: usize) -> f64 {
    let j = model.dof_jnt[dof];
    match model.jnt_kind[j] {
        BatchJointKind::Hinge | BatchJointKind::Slide => qpos[model.jnt_qadr[j]],
        BatchJointKind::Free => 0.0,
    }
}

/// Explicit motor or position-PD effort, including both clamps and transmission.
pub(super) fn actuator_effort(model: &BatchWorldModel, data: &BatchWorldData, a: usize) -> f64 {
    let u = clamp_range(data.ctrl[a], model.act_ctrl_range[a]);
    let gear = model.act_gear[a];
    let kp = model.act_kp[a];
    let f_raw = if kp > 0.0 {
        let dof = model.act_dof[a];
        let q_dof = scalar_joint_qpos(model, &data.qpos, dof);
        kp * (u - gear * q_dof) - model.dampratio_kv[a] * (gear * data.qvel[dof])
    } else {
        u
    };
    gear * clamp_range(f_raw, model.act_force_range[a])
}

#[inline]
pub(super) fn reflected_armature(model: &BatchWorldModel, dof: usize) -> f64 {
    let mut arm = model.dof_armature[dof];
    for a in 0..model.nu {
        if model.act_dof[a] == dof {
            let g = model.act_gear[a];
            arm += g * g * model.act_armature[a];
        }
    }
    arm
}

/// Forward position kinematics + `cdof` + `cinert` + `crb` + `mass_matrix`
/// evaluated at `qpos` into `data`.
#[allow(clippy::too_many_lines)]
fn eval_kinematics_and_crba(
    world_id: usize,
    model: &BatchWorldModel,
    qpos: &[f64],
    data: &mut BatchWorldData,
    record_jnt_origin: bool,
) -> Result<(), WorldFailure> {
    let nb = model.nbody;
    let nv = model.nv;
    let nt = model.ntree;
    data.xpos.resize(nb, [0.0; 3]);
    data.xquat.resize(nb, [1.0, 0.0, 0.0, 0.0]);
    data.xmat
        .resize(nb, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    data.xipos.resize(nb, [0.0; 3]);
    data.tree_ref.resize(nt, [0.0; 3]);
    data.cdof.resize(nv, [0.0; 6]);
    if record_jnt_origin {
        data.tmp_jnt_origin.resize(nv, [0.0; 3]);
    }

    for b in 0..nb {
        let tid = model.body_tree[b];
        let bpos = vec3_at(&model.body_pos, b);
        let bquat = qnorm_checked(quat_at(&model.body_quat, b)).ok_or(
            WorldFailure::InvalidModelParameter {
                world: world_id,
                field: "body_quat",
                index: b,
                value: 0.0,
            },
        )?;
        let (mut p_cur, mut q_cur) = if let Some(p) = model.body_parent[b] {
            let pq = qmul(data.xquat[p], bquat);
            let qn = qnorm_checked(pq).ok_or(WorldFailure::DegenerateQuaternion {
                world: world_id,
                joint: model.body_jnt_adr[b],
            })?;
            (vadd(data.xpos[p], m3_vec(data.xmat[p], bpos)), qn)
        } else {
            (bpos, bquat)
        };

        let is_root = model.body_parent[b].is_none();
        if is_root {
            data.tree_ref[tid] = p_cur;
        }

        let j_start = model.body_jnt_adr[b];
        let j_end = j_start + model.body_jnt_num[b];
        for j in j_start..j_end {
            let qa = model.jnt_qadr[j];
            let da = model.jnt_dadr[j];
            match model.jnt_kind[j] {
                BatchJointKind::Free => {
                    p_cur = [qpos[qa], qpos[qa + 1], qpos[qa + 2]];
                    q_cur = qnorm_checked([qpos[qa + 3], qpos[qa + 4], qpos[qa + 5], qpos[qa + 6]])
                        .ok_or(WorldFailure::DegenerateQuaternion {
                            world: world_id,
                            joint: j,
                        })?;
                    data.tree_ref[tid] = p_cur;
                    data.cdof[da] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
                    data.cdof[da + 1] = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
                    data.cdof[da + 2] = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
                    data.cdof[da + 3] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
                    data.cdof[da + 4] = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
                    data.cdof[da + 5] = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
                    if record_jnt_origin {
                        for k in 0..6 {
                            data.tmp_jnt_origin[da + k] = p_cur;
                        }
                    }
                }
                BatchJointKind::Hinge => {
                    let raw_axis = vec3_at(&model.jnt_axis, j);
                    let an = vnorm(raw_axis);
                    if !an.is_finite() || an <= MIN_UNIT_NORM {
                        return Err(WorldFailure::InvalidModelParameter {
                            world: world_id,
                            field: "jnt_axis",
                            index: j,
                            value: an,
                        });
                    }
                    let axis_l = vscale(raw_axis, 1.0 / an);
                    let r_cur = q_to_mat3(q_cur);
                    let axis_w = m3_vec(r_cur, axis_l);
                    let rel = vsub(p_cur, data.tree_ref[tid]);
                    let lin = vcross(rel, axis_w);
                    data.cdof[da] = [axis_w[0], axis_w[1], axis_w[2], lin[0], lin[1], lin[2]];
                    if record_jnt_origin {
                        data.tmp_jnt_origin[da] = p_cur;
                    }
                    let dq = q_axis_angle(axis_l, qpos[qa]);
                    q_cur = qnorm_checked(qmul(q_cur, dq)).ok_or(
                        WorldFailure::DegenerateQuaternion {
                            world: world_id,
                            joint: j,
                        },
                    )?;
                }
                BatchJointKind::Slide => {
                    let raw_axis = vec3_at(&model.jnt_axis, j);
                    let an = vnorm(raw_axis);
                    if !an.is_finite() || an <= MIN_UNIT_NORM {
                        return Err(WorldFailure::InvalidModelParameter {
                            world: world_id,
                            field: "jnt_axis",
                            index: j,
                            value: an,
                        });
                    }
                    let axis_l = vscale(raw_axis, 1.0 / an);
                    let r_cur = q_to_mat3(q_cur);
                    let axis_w = m3_vec(r_cur, axis_l);
                    data.cdof[da] = [0.0, 0.0, 0.0, axis_w[0], axis_w[1], axis_w[2]];
                    if record_jnt_origin {
                        data.tmp_jnt_origin[da] = p_cur;
                    }
                    p_cur = vadd(p_cur, vscale(axis_w, qpos[qa]));
                }
            }
        }

        let r_b = q_to_mat3(q_cur);
        data.xpos[b] = p_cur;
        data.xquat[b] = q_cur;
        data.xmat[b] = r_b;
        data.xipos[b] = vadd(p_cur, m3_vec(r_b, vec3_at(&model.body_ipos, b)));
    }

    // Spatial body inertias `cinert` and composite rigid-body backward pass `crb`.
    data.cinert.resize(nb, [0.0; 10]);
    data.crb.resize(nb, [0.0; 10]);
    for b in 0..nb {
        let tid = model.body_tree[b];
        let c_rel = vsub(data.xipos[b], data.tree_ref[tid]);
        let ci = make_cinert(
            model.body_mass[b],
            c_rel,
            data.xmat[b],
            vec3_at(&model.body_inertia, b),
        );
        data.cinert[b] = ci;
        data.crb[b] = ci;
    }
    for b in (0..nb).rev() {
        if let Some(p) = model.body_parent[b] {
            data.crb[p] = cinert_add(data.crb[p], data.crb[b]);
        }
    }

    // CRBA mass matrix `M(q)` (exact symmetric dense `nv x nv`).
    let nv2 = nv * nv;
    data.mass_matrix.clear();
    data.mass_matrix.resize(nv2, 0.0);
    for i in 0..nv {
        let bi = model.dof_body[i];
        let buf = cinert_mul(data.crb[bi], data.cdof[i]);
        data.mass_matrix[i * nv + i] = reflected_armature(model, i) + sdot(data.cdof[i], buf);
        let mut cur = model.dof_parent[i];
        while let Some(j) = cur {
            let val = sdot(data.cdof[j], buf);
            data.mass_matrix[i * nv + j] = val;
            data.mass_matrix[j * nv + i] = val;
            cur = model.dof_parent[j];
        }
    }
    Ok(())
}

/// Evaluate the selected `set_const` groups (`Fixed`, `Kin0`, `Inert0`, `Spring`)
/// on `model` using `scratch` (mirroring MuJoCo `mj_setConstGroups`).
pub fn compute_set_const_groups(
    model: &mut BatchWorldModel,
    scratch: &mut BatchWorldData,
    groups: SetConstGroupMask,
) -> Result<(), WorldFailure> {
    compute_set_const_groups_for_world(0, model, scratch, groups)
}

/// Same as [`compute_set_const_groups`], tagging any failure with `world_id`.
#[allow(clippy::too_many_lines)]
pub fn compute_set_const_groups_for_world(
    world_id: usize,
    model: &mut BatchWorldModel,
    scratch: &mut BatchWorldData,
    groups: SetConstGroupMask,
) -> Result<(), WorldFailure> {
    if groups.is_empty() {
        return Ok(());
    }
    scratch.scrub_transient(model);
    let nb = model.nbody;
    let nv = model.nv;
    let nu = model.nu;

    // --- Group 0: FIXED (configuration-independent) ---
    if groups.contains(SetConstGroup::Fixed) {
        for (b, &m) in model.body_mass.iter().enumerate() {
            if !m.is_finite() || m <= 0.0 {
                return Err(WorldFailure::InvalidModelParameter {
                    world: world_id,
                    field: "body_mass",
                    index: b,
                    value: m,
                });
            }
        }
        for (idx, &v) in model.body_ipos.iter().enumerate() {
            if !v.is_finite() {
                return Err(WorldFailure::InvalidModelParameter {
                    world: world_id,
                    field: "body_ipos",
                    index: idx,
                    value: v,
                });
            }
        }
        for (idx, &v) in model.body_gravcomp.iter().enumerate() {
            if !v.is_finite() {
                return Err(WorldFailure::InvalidModelParameter {
                    world: world_id,
                    field: "body_gravcomp",
                    index: idx,
                    value: v,
                });
            }
        }
        for (idx, &v) in model.geom_pos.iter().enumerate() {
            if !v.is_finite() {
                return Err(WorldFailure::InvalidModelParameter {
                    world: world_id,
                    field: "geom_pos",
                    index: idx,
                    value: v,
                });
            }
        }
        for (g, &r) in model.geom_radius.iter().enumerate() {
            if !r.is_finite() || r < 0.0 {
                return Err(WorldFailure::InvalidModelParameter {
                    world: world_id,
                    field: "geom_radius",
                    index: g,
                    value: r,
                });
            }
        }

        model.subtree_mass.copy_from_slice(&model.body_mass);
        for b in (0..nb).rev() {
            if let Some(p) = model.body_parent[b] {
                model.subtree_mass[p] += model.subtree_mass[b];
            }
        }
        let mut ngravcomp = 0usize;
        let mut total_mass = 0.0;
        for b in 0..nb {
            if model.body_gravcomp[b] > 0.0 {
                ngravcomp += 1;
            }
            if model.body_parent[b].is_none() {
                total_mass += model.subtree_mass[b];
            }
            let ipos = vec3_at(&model.body_ipos, b);
            let mut max_r = 0.0_f64;
            for &g in &model.body_geom_list[b] {
                let d = vnorm(vsub(vec3_at(&model.geom_pos, g), ipos)) + model.geom_radius[g];
                if d > max_r {
                    max_r = d;
                }
            }
            model.body_bound_radius[b] = max_r;
        }
        model.scalars.ngravcomp = ngravcomp;
        model.scalars.total_mass = total_mass;
    }

    // --- Groups 1 & 2: KIN0 and INERT0 (evaluated at qpos0) ---
    let need_kin0 = groups.contains(SetConstGroup::Kin0);
    let need_inert0 = groups.contains(SetConstGroup::Inert0);
    if need_kin0 || need_inert0 {
        for (idx, &v) in model.body_pos.iter().enumerate() {
            if !v.is_finite() {
                return Err(WorldFailure::InvalidModelParameter {
                    world: world_id,
                    field: "body_pos",
                    index: idx,
                    value: v,
                });
            }
        }
        for (idx, &v) in model.qpos0.iter().enumerate() {
            if !v.is_finite() {
                return Err(WorldFailure::InvalidModelParameter {
                    world: world_id,
                    field: "qpos0",
                    index: idx,
                    value: v,
                });
            }
        }
        if need_inert0 {
            for (idx, &v) in model.body_inertia.iter().enumerate() {
                if !v.is_finite() || v <= 0.0 {
                    return Err(WorldFailure::InvalidModelParameter {
                        world: world_id,
                        field: "body_inertia",
                        index: idx,
                        value: v,
                    });
                }
            }
            for (idx, &v) in model.dof_armature.iter().enumerate() {
                if !v.is_finite() || v < 0.0 {
                    return Err(WorldFailure::InvalidModelParameter {
                        world: world_id,
                        field: "dof_armature",
                        index: idx,
                        value: v,
                    });
                }
            }
            for (idx, &v) in model.act_gear.iter().enumerate() {
                if !v.is_finite() || v == 0.0 {
                    return Err(WorldFailure::InvalidModelParameter {
                        world: world_id,
                        field: "act_gear",
                        index: idx,
                        value: v,
                    });
                }
            }
            for (idx, &v) in model.act_armature.iter().enumerate() {
                if !v.is_finite() || v < 0.0 {
                    return Err(WorldFailure::InvalidModelParameter {
                        world: world_id,
                        field: "act_armature",
                        index: idx,
                        value: v,
                    });
                }
            }
        }

        let q0_ptr: Vec<f64> = model.qpos0.clone();
        eval_kinematics_and_crba(world_id, model, &q0_ptr, scratch, need_kin0)?;

        if need_kin0 {
            for b in 0..nb {
                let p = scratch.xpos[b];
                let q = scratch.xquat[b];
                model.body_xpos0[3 * b] = p[0];
                model.body_xpos0[3 * b + 1] = p[1];
                model.body_xpos0[3 * b + 2] = p[2];
                model.body_xquat0[4 * b] = q[0];
                model.body_xquat0[4 * b + 1] = q[1];
                model.body_xquat0[4 * b + 2] = q[2];
                model.body_xquat0[4 * b + 3] = q[3];
                scratch.tmp_com[b] = vscale(scratch.xipos[b], model.body_mass[b]);
            }
            for b in (0..nb).rev() {
                if let Some(p) = model.body_parent[b] {
                    scratch.tmp_com[p] = vadd(scratch.tmp_com[p], scratch.tmp_com[b]);
                }
            }
            for b in 0..nb {
                let sm = model.subtree_mass[b];
                if !sm.is_finite() || sm <= 0.0 {
                    return Err(WorldFailure::InvalidModelParameter {
                        world: world_id,
                        field: "subtree_mass",
                        index: b,
                        value: sm,
                    });
                }
                let inv_sm = 1.0 / sm;
                let com = vscale(scratch.tmp_com[b], inv_sm);
                model.subtree_com0[3 * b] = com[0];
                model.subtree_com0[3 * b + 1] = com[1];
                model.subtree_com0[3 * b + 2] = com[2];
            }
            // Characteristic length per DOF for dimensionally consistent sleep weighting.
            for i in 0..nv {
                let j = model.dof_jnt[i];
                let is_linear = matches!(model.jnt_kind[j], BatchJointKind::Slide)
                    || (model.jnt_kind[j] == BatchJointKind::Free && model.dof_local_idx[i] >= 3);
                if is_linear {
                    model.dof_length[i] = 1.0;
                } else {
                    let root_b = model.dof_body[i];
                    let origin = scratch.tmp_jnt_origin[i];
                    let mut max_arm = 0.0_f64;
                    for b in root_b..nb {
                        if body_is_in_subtree(&model.body_parent, b, root_b) {
                            let d =
                                vnorm(vsub(scratch.xipos[b], origin)) + model.body_bound_radius[b];
                            if d > max_arm {
                                max_arm = d;
                            }
                        }
                    }
                    model.dof_length[i] = max_arm.max(1.0e-3);
                }
            }
        }

        if need_inert0 {
            for i in 0..nv {
                model.dof_m0[i] = scratch.mass_matrix[i * nv + i];
            }
            if nv > 0 {
                ldlt_factor_into(
                    world_id,
                    &scratch.mass_matrix,
                    &mut scratch.implicit_l,
                    &mut scratch.implicit_d,
                    nv,
                )?;
                scratch.tmp_inv_m.clear();
                scratch.tmp_inv_m.resize(nv * nv, 0.0);
                for col in 0..nv {
                    scratch.solve_rhs.fill(0.0);
                    scratch.solve_rhs[col] = 1.0;
                    ldlt_solve_into(
                        &scratch.implicit_l,
                        &scratch.implicit_d,
                        &scratch.solve_rhs,
                        &mut scratch.solve_y,
                        &mut scratch.solve_col,
                        nv,
                    );
                    model.dof_invweight0[col] = scratch.solve_col[col];
                    for row in 0..nv {
                        scratch.tmp_inv_m[row * nv + col] = scratch.solve_col[row];
                    }
                }
            }
            // Body inverse weights `[mean_trans_diag, mean_rot_diag]` from `J_b M0^-1 J_b^T`.
            for b in 0..nb {
                let tid = model.body_tree[b];
                let r_rel = vsub(scratch.xipos[b], scratch.tree_ref[tid]);
                let mut tr_trans = 0.0;
                let mut tr_rot = 0.0;
                // Compute J_b^T * e_axis for 3 linear and 3 angular world axes using solve.
                for axis in 0..3 {
                    let mut e = [0.0; 3];
                    e[axis] = 1.0;
                    let wrench_lin = {
                        let tau = vcross(r_rel, e);
                        [tau[0], tau[1], tau[2], e[0], e[1], e[2]]
                    };
                    let wrench_rot = [e[0], e[1], e[2], 0.0, 0.0, 0.0];
                    // Project only onto ancestor DOFs of body b.
                    scratch.solve_rhs.fill(0.0);
                    for i in 0..nv {
                        if body_is_in_subtree(&model.body_parent, b, model.dof_body[i]) {
                            scratch.solve_rhs[i] = sdot(scratch.cdof[i], wrench_lin);
                        }
                    }
                    let mut w_l = 0.0;
                    for i in 0..nv {
                        let ri = scratch.solve_rhs[i];
                        if ri != 0.0 {
                            let mut dot = 0.0;
                            for j in 0..nv {
                                dot += scratch.tmp_inv_m[i * nv + j] * scratch.solve_rhs[j];
                            }
                            w_l += ri * dot;
                        }
                    }
                    tr_trans += w_l;

                    scratch.solve_rhs.fill(0.0);
                    for i in 0..nv {
                        if body_is_in_subtree(&model.body_parent, b, model.dof_body[i]) {
                            scratch.solve_rhs[i] = sdot(scratch.cdof[i], wrench_rot);
                        }
                    }
                    let mut w_r = 0.0;
                    for i in 0..nv {
                        let ri = scratch.solve_rhs[i];
                        if ri != 0.0 {
                            let mut dot = 0.0;
                            for j in 0..nv {
                                dot += scratch.tmp_inv_m[i * nv + j] * scratch.solve_rhs[j];
                            }
                            w_r += ri * dot;
                        }
                    }
                    tr_rot += w_r;
                }
                model.body_invweight0[2 * b] = tr_trans / 3.0;
                model.body_invweight0[2 * b + 1] = tr_rot / 3.0;
            }
        }
    }

    // --- Group 3: SPRING (damping-ratio `kv` and implicit effective metric factor `dof_efm0`) ---
    if groups.contains(SetConstGroup::Spring) {
        let h = model.dt();
        if !h.is_finite() || h <= 0.0 {
            return Err(WorldFailure::InvalidModelParameter {
                world: world_id,
                field: "timestep",
                index: 0,
                value: h,
            });
        }
        for (idx, &v) in model.qpos_spring.iter().enumerate() {
            if !v.is_finite() {
                return Err(WorldFailure::InvalidModelParameter {
                    world: world_id,
                    field: "qpos_spring",
                    index: idx,
                    value: v,
                });
            }
        }
        for (idx, &v) in model.dof_damping.iter().enumerate() {
            if !v.is_finite() || v < 0.0 {
                return Err(WorldFailure::InvalidModelParameter {
                    world: world_id,
                    field: "dof_damping",
                    index: idx,
                    value: v,
                });
            }
        }
        for (idx, &v) in model.dof_stiffness.iter().enumerate() {
            if !v.is_finite() || v < 0.0 {
                return Err(WorldFailure::InvalidModelParameter {
                    world: world_id,
                    field: "dof_stiffness",
                    index: idx,
                    value: v,
                });
            }
        }
        for a in 0..nu {
            let gear = model.act_gear[a];
            let kp = model.act_kp[a];
            let zeta = model.act_dampratio[a];
            if !gear.is_finite() || gear == 0.0 {
                return Err(WorldFailure::InvalidModelParameter {
                    world: world_id,
                    field: "act_gear",
                    index: a,
                    value: gear,
                });
            }
            if !kp.is_finite() || kp < 0.0 {
                return Err(WorldFailure::InvalidModelParameter {
                    world: world_id,
                    field: "act_kp",
                    index: a,
                    value: kp,
                });
            }
            if !zeta.is_finite() || zeta < 0.0 {
                return Err(WorldFailure::InvalidModelParameter {
                    world: world_id,
                    field: "act_dampratio",
                    index: a,
                    value: zeta,
                });
            }
            if zeta > 0.0 && kp > 0.0 {
                let dof = model.act_dof[a];
                // Reflected inertia matching MuJoCo `setDampRatio`:
                // `w = J * M0^-1 * J^T = gear^2 * dof_invweight0[dof]`, `mass = 1 / w`.
                let w = gear * gear * model.dof_invweight0[dof];
                let reflected_mass = if w > MIN_REFLECTED_INV_MASS {
                    1.0 / w
                } else {
                    0.0
                };
                model.dampratio_kv[a] = zeta * 2.0 * (kp * reflected_mass).sqrt();
            } else {
                model.dampratio_kv[a] = 0.0;
            }
        }

        let h2 = h * h;
        for i in 0..nv {
            let mut d_eff = model.dof_damping[i];
            let mut k_eff = model.dof_stiffness[i];
            for a in 0..nu {
                if model.act_dof[a] == i && model.act_kp[a] > 0.0 {
                    let g2 = model.act_gear[a] * model.act_gear[a];
                    d_eff += g2 * model.dampratio_kv[a];
                    k_eff += g2 * model.act_kp[a];
                }
            }
            model.dof_efm0[i] = model.dof_m0[i] + h * d_eff + h2 * k_eff;
        }
    }

    Ok(())
}

#[inline]
fn body_is_in_subtree(parents: &[Option<usize>], body: usize, ancestor: usize) -> bool {
    let mut cur = Some(body);
    while let Some(b) = cur {
        if b == ancestor {
            return true;
        }
        if b < ancestor {
            return false;
        }
        cur = parents[b];
    }
    false
}

// --- Stage validation & forward simulation (`step1` / `step2`) ---

pub(super) fn check_state_finite(
    world_id: usize,
    data: &BatchWorldData,
) -> Result<(), WorldFailure> {
    if !data.time.is_finite() {
        return Err(WorldFailure::NonFiniteState {
            world: world_id,
            component: "time",
            index: 0,
        });
    }
    for (i, &v) in data.qpos.iter().enumerate() {
        if !v.is_finite() {
            return Err(WorldFailure::NonFiniteState {
                world: world_id,
                component: "qpos",
                index: i,
            });
        }
    }
    for (i, &v) in data.qvel.iter().enumerate() {
        if !v.is_finite() {
            return Err(WorldFailure::NonFiniteState {
                world: world_id,
                component: "qvel",
                index: i,
            });
        }
    }
    for (i, &v) in data.act.iter().enumerate() {
        if !v.is_finite() {
            return Err(WorldFailure::NonFiniteState {
                world: world_id,
                component: "act",
                index: i,
            });
        }
    }
    Ok(())
}

pub(super) fn check_controls_finite(
    world_id: usize,
    data: &BatchWorldData,
) -> Result<(), WorldFailure> {
    for (i, &v) in data.ctrl.iter().enumerate() {
        if !v.is_finite() {
            return Err(WorldFailure::NonFiniteControl {
                world: world_id,
                component: "ctrl",
                index: i,
            });
        }
    }
    for (i, &v) in data.qfrc_applied.iter().enumerate() {
        if !v.is_finite() {
            return Err(WorldFailure::NonFiniteControl {
                world: world_id,
                component: "qfrc_applied",
                index: i,
            });
        }
    }
    for (i, &v) in data.xfrc_applied.iter().enumerate() {
        if !v.is_finite() {
            return Err(WorldFailure::NonFiniteControl {
                world: world_id,
                component: "xfrc_applied",
                index: i,
            });
        }
    }
    Ok(())
}

/// Evaluate `Position` stage: validate state, decode/wake sleeping trees, compute
/// forward kinematics, CRBA mass matrix, implicit metric `L D L^T` factor, ground
/// / heightfield contacts (enforcing `per_world_cap`), and potential energy.
#[allow(clippy::too_many_lines)]
pub fn fwd_position(
    world_id: usize,
    model: &BatchWorldModel,
    data: &mut BatchWorldData,
    per_world_cap_override: Option<usize>,
) -> Result<(), WorldFailure> {
    let h_check = model.dt();
    if !h_check.is_finite() || h_check <= 0.0 {
        return Err(WorldFailure::InvalidModelParameter {
            world: world_id,
            field: "timestep",
            index: 0,
            value: h_check,
        });
    }
    check_state_finite(world_id, data)?;
    decode_and_validate_sleep(world_id, model, data)?;
    apply_wake_checks(model, data);

    // Clone qpos? Avoid allocation by copying into `tmp_state_buf` temporarily?
    // Even cleaner: borrow split inside a local copy using `mem::take`.
    let qpos_owned = core::mem::take(&mut data.qpos);
    let fk_res = eval_kinematics_and_crba(world_id, model, &qpos_owned, data, false);
    data.qpos = qpos_owned;
    fk_res?;

    // Factor implicit metric `M_imp = M + h * diag(d_eff) + h^2 * diag(k_eff)`
    // (depends strictly on `qpos` and `model`, never on `ctrl` / applied wrenches).
    let nv = model.nv;
    let h = model.dt();
    let h2 = h * h;
    if nv > 0 {
        data.tmp_inv_m.clear();
        data.tmp_inv_m.extend_from_slice(&data.mass_matrix);
        for i in 0..nv {
            let mut d_eff = model.dof_damping[i];
            let mut k_eff = model.dof_stiffness[i];
            for a in 0..model.nu {
                if model.act_dof[a] == i && model.act_kp[a] > 0.0 {
                    let g2 = model.act_gear[a] * model.act_gear[a];
                    d_eff += g2 * model.dampratio_kv[a];
                    k_eff += g2 * model.act_kp[a];
                }
            }
            data.tmp_inv_m[i * nv + i] += h * d_eff + h2 * k_eff;
        }
        data.implicit_l.resize(nv * nv, 0.0);
        data.implicit_d.resize(nv, 0.0);
        ldlt_factor_into(
            world_id,
            &data.tmp_inv_m,
            &mut data.implicit_l,
            &mut data.implicit_d,
            nv,
        )?;
    }

    // Ground / heightfield contact detection for awake trees.
    let eff_cap = match (model.contact_cap, per_world_cap_override) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    data.contacts.clear();
    let mut detected = 0usize;
    for g in 0..model.ngeom {
        let b = model.geom_body[g];
        let tid = model.body_tree[b];
        if !data.tree_awake[tid] {
            continue;
        }
        let gp = vadd(
            data.xpos[b],
            m3_vec(data.xmat[b], vec3_at(&model.geom_pos, g)),
        );
        let radius = model.geom_radius[g];
        let (gz, normal) = model.ground_sample(gp[0], gp[1]);
        let cp = vsub(gp, vscale(normal, radius));
        let depth = (gz - cp[2]) * normal[2];
        if depth > 0.0 {
            detected += 1;
            if let Some(cap) = eff_cap {
                if detected > cap {
                    data.contacts.clear();
                    data.ncon = 0;
                    return Err(WorldFailure::ContactBudgetExceeded {
                        world: world_id,
                        needed: detected,
                        capacity: cap,
                        global_pool: false,
                    });
                }
            }
            data.contacts.push(ContactPoint {
                geom: g,
                body: b,
                pos: cp,
                normal,
                depth,
                friction: model.geom_friction[g],
                stiffness: model.geom_stiffness[g],
                damping: model.geom_damping[g],
            });
        }
    }
    data.ncon = data.contacts.len();

    let e_pos = potential_energy(model, data);
    if !e_pos.is_finite() {
        return Err(WorldFailure::Diverged {
            world: world_id,
            quantity: "energy",
            value: e_pos,
            limit: model.divergence.max_abs_energy,
        });
    }
    data.energy_pos = e_pos;
    data.pos_evals += 1;
    data.computed_stage = BatchStage::Position;
    Ok(())
}

/// Gravity (respecting `gravcomp`) and passive joint springs at the current CoMs.
pub(super) fn potential_energy(model: &BatchWorldModel, data: &BatchWorldData) -> f64 {
    let grav = model.gravity;
    let mut e_pos = 0.0;
    for b in 0..model.nbody {
        let g_scale = 1.0 - model.body_gravcomp[b];
        e_pos -= model.body_mass[b] * g_scale * vdot(grav, data.xipos[b]);
    }
    for i in 0..model.nv {
        let k = model.dof_stiffness[i];
        if k > 0.0 {
            let dq = scalar_joint_qpos(model, &data.qpos, i) - model.dof_spring_ref[i];
            e_pos += 0.5 * k * dq * dq;
        }
    }
    e_pos
}

/// Evaluate `Velocity` stage using an explicit committed contact slice (either
/// `data.contacts` or a disjoint slice inside [`super::GlobalContactPool`]).
#[allow(clippy::too_many_lines)]
pub fn fwd_velocity_with_contacts(
    world_id: usize,
    model: &BatchWorldModel,
    data: &mut BatchWorldData,
    contacts: &[ContactPoint],
) -> Result<(), WorldFailure> {
    let nb = model.nbody;
    let nv = model.nv;
    data.cvel.resize(nb, [0.0; 6]);
    data.cacc_bias.resize(nb, [0.0; 6]);
    data.cfrc_scratch.resize(nb, [0.0; 6]);
    data.qfrc_bias.resize(nv, 0.0);
    data.qfrc_passive.resize(nv, 0.0);
    data.qfrc_contact.resize(nv, 0.0);

    // Forward spatial velocity and zero-qacc bias acceleration pass.
    for b in 0..nb {
        let tid = model.body_tree[b];
        if !data.tree_awake[tid] {
            data.cvel[b] = [0.0; 6];
            data.cacc_bias[b] = [0.0; 6];
            continue;
        }
        let (mut v_cur, mut a_cur) = if let Some(p) = model.body_parent[b] {
            (data.cvel[p], data.cacc_bias[p])
        } else {
            ([0.0; 6], [0.0; 6])
        };
        let j_start = model.body_jnt_adr[b];
        let j_end = j_start + model.body_jnt_num[b];
        for j in j_start..j_end {
            let da = model.jnt_dadr[j];
            match model.jnt_kind[j] {
                BatchJointKind::Free => {
                    let w = [data.qvel[da], data.qvel[da + 1], data.qvel[da + 2]];
                    let vp = [data.qvel[da + 3], data.qvel[da + 4], data.qvel[da + 5]];
                    v_cur = [w[0], w[1], w[2], vp[0], vp[1], vp[2]];
                    // Exact spatial reference-point acceleration bias: `a_O = a_p + v_p x w`.
                    let vpxw = vcross(vp, w);
                    a_cur = [0.0, 0.0, 0.0, vpxw[0], vpxw[1], vpxw[2]];
                }
                BatchJointKind::Hinge | BatchJointKind::Slide => {
                    let sv = sscale(data.cdof[da], data.qvel[da]);
                    a_cur = sadd(a_cur, cross_motion(v_cur, sv));
                    v_cur = sadd(v_cur, sv);
                }
            }
        }
        data.cvel[b] = v_cur;
        data.cacc_bias[b] = a_cur;
    }

    // RNE backward pass for `qfrc_bias` (Coriolis + centrifugal + gravity with `gravcomp`).
    let grav = model.gravity;
    for b in 0..nb {
        let tid = model.body_tree[b];
        if !data.tree_awake[tid] {
            data.cfrc_scratch[b] = [0.0; 6];
            continue;
        }
        let iv = cinert_mul(data.cinert[b], data.cvel[b]);
        let ia = cinert_mul(data.cinert[b], data.cacc_bias[b]);
        let f_iner = sadd(ia, cross_force(data.cvel[b], iv));
        let g_scale = 1.0 - model.body_gravcomp[b];
        let fg = vscale(grav, g_scale * model.body_mass[b]);
        let r_rel = vsub(data.xipos[b], data.tree_ref[tid]);
        let tau_g = vcross(r_rel, fg);
        let f_grav = [tau_g[0], tau_g[1], tau_g[2], fg[0], fg[1], fg[2]];
        data.cfrc_scratch[b] = ssub(f_iner, f_grav);
    }
    for b in (0..nb).rev() {
        if let Some(p) = model.body_parent[b] {
            data.cfrc_scratch[p] = sadd(data.cfrc_scratch[p], data.cfrc_scratch[b]);
        }
    }
    for i in 0..nv {
        let tid = model.dof_tree[i];
        data.qfrc_bias[i] = if data.tree_awake[tid] {
            sdot(data.cdof[i], data.cfrc_scratch[model.dof_body[i]])
        } else {
            0.0
        };
    }

    // Passive joint springs, viscous damping, and regularized dry bearing frictionloss.
    for i in 0..nv {
        let tid = model.dof_tree[i];
        if !data.tree_awake[tid] {
            data.qfrc_passive[i] = 0.0;
            continue;
        }
        let v = data.qvel[i];
        let mut f_p = -model.dof_damping[i] * v;
        let k = model.dof_stiffness[i];
        if k > 0.0 {
            let dq = scalar_joint_qpos(model, &data.qpos, i) - model.dof_spring_ref[i];
            f_p -= k * dq;
        }
        let fl = model.dof_frictionloss[i];
        if fl > 0.0 && v != 0.0 {
            f_p -= fl * (v / (v.abs() + JOINT_FRICTION_VREG));
        }
        data.qfrc_passive[i] = f_p;
    }

    // Compliant Kelvin-Voigt normal + smooth dissipative Coulomb tangential contact forces.
    data.cfrc_scratch.fill([0.0; 6]);
    data.ncon = contacts.len();
    for c in contacts {
        if !c.friction.is_finite() || c.friction < 0.0 {
            return Err(WorldFailure::InvalidModelParameter {
                world: world_id,
                field: "geom_friction",
                index: c.geom,
                value: c.friction,
            });
        }
        if !c.stiffness.is_finite() || c.stiffness < 0.0 {
            return Err(WorldFailure::InvalidModelParameter {
                world: world_id,
                field: "geom_stiffness",
                index: c.geom,
                value: c.stiffness,
            });
        }
        if !c.damping.is_finite() || c.damping < 0.0 {
            return Err(WorldFailure::InvalidModelParameter {
                world: world_id,
                field: "geom_damping",
                index: c.geom,
                value: c.damping,
            });
        }
        let b = c.body;
        let tid = model.body_tree[b];
        if !data.tree_awake[tid] {
            continue;
        }
        let r_rel = vsub(c.pos, data.tree_ref[tid]);
        let w = [data.cvel[b][0], data.cvel[b][1], data.cvel[b][2]];
        let vo = [data.cvel[b][3], data.cvel[b][4], data.cvel[b][5]];
        let v_cp = vadd(vo, vcross(w, r_rel));
        let v_n = vdot(v_cp, c.normal);
        let fn_raw = c.stiffness * c.depth - c.damping * v_n;
        let fn_mag = if fn_raw > 0.0 { fn_raw } else { 0.0 };
        if fn_mag == 0.0 {
            continue;
        }
        let mut f_c = vscale(c.normal, fn_mag);
        if c.friction > 0.0 {
            let v_t = vsub(v_cp, vscale(c.normal, v_n));
            let speed_t = vnorm(v_t);
            if speed_t > 0.0 {
                let scale_t = (c.friction * fn_mag) / (speed_t + CONTACT_FRICTION_VREG);
                f_c = vsub(f_c, vscale(v_t, scale_t));
            }
        }
        let tau_c = vcross(r_rel, f_c);
        data.cfrc_scratch[b] = sadd(
            data.cfrc_scratch[b],
            [tau_c[0], tau_c[1], tau_c[2], f_c[0], f_c[1], f_c[2]],
        );
    }
    for b in (0..nb).rev() {
        if let Some(p) = model.body_parent[b] {
            data.cfrc_scratch[p] = sadd(data.cfrc_scratch[p], data.cfrc_scratch[b]);
        }
    }
    for i in 0..nv {
        let tid = model.dof_tree[i];
        data.qfrc_contact[i] = if data.tree_awake[tid] {
            sdot(data.cdof[i], data.cfrc_scratch[model.dof_body[i]])
        } else {
            0.0
        };
    }

    // Kinetic energy `0.5 * qvel^T * M(q) * qvel` (sleeping trees have zero velocity).
    let mut e_vel = 0.0;
    for i in 0..nv {
        let vi = if data.tree_awake[model.dof_tree[i]] {
            data.qvel[i]
        } else {
            0.0
        };
        if vi == 0.0 {
            continue;
        }
        let mut row_dot = 0.0;
        for j in 0..nv {
            let vj = if data.tree_awake[model.dof_tree[j]] {
                data.qvel[j]
            } else {
                0.0
            };
            row_dot += data.mass_matrix[i * nv + j] * vj;
        }
        e_vel += vi * row_dot;
    }
    e_vel *= 0.5;
    let total_e_mag = data.energy_pos.abs() + e_vel.abs();
    if !e_vel.is_finite() || total_e_mag > model.divergence.max_abs_energy {
        return Err(WorldFailure::Diverged {
            world: world_id,
            quantity: "energy",
            value: total_e_mag,
            limit: model.divergence.max_abs_energy,
        });
    }
    data.energy_vel = e_vel;
    data.vel_evals += 1;
    data.pos_vel_evals += 1;
    data.computed_stage = BatchStage::Velocity;
    Ok(())
}

/// Evaluate `Velocity` stage using `data.contacts` directly (no allocation).
pub fn fwd_velocity(
    world_id: usize,
    model: &BatchWorldModel,
    data: &mut BatchWorldData,
) -> Result<(), WorldFailure> {
    let owned = core::mem::take(&mut data.contacts);
    let res = fwd_velocity_with_contacts(world_id, model, data, &owned);
    data.contacts = owned;
    res
}

/// Evaluate `Acceleration` stage: validate controls/wrenches, compute actuator
/// and `xfrc_applied` generalized forces, and solve `M_imp * qacc = qfrc_net`.
#[allow(clippy::too_many_lines)]
pub fn fwd_acceleration(
    world_id: usize,
    model: &BatchWorldModel,
    data: &mut BatchWorldData,
) -> Result<(), WorldFailure> {
    check_controls_finite(world_id, data)?;
    let nb = model.nbody;
    let nv = model.nv;
    data.qfrc_actuator.clear();
    data.qfrc_actuator.resize(nv, 0.0);
    data.qfrc_xfrc.clear();
    data.qfrc_xfrc.resize(nv, 0.0);
    data.qfrc_net.clear();
    data.qfrc_net.resize(nv, 0.0);
    data.qacc.clear();
    data.qacc.resize(nv, 0.0);

    // Actuator forces (torque/force motor or position-PD with `dampratio_kv`).
    for a in 0..model.nu {
        let dof = model.act_dof[a];
        if !data.tree_awake[model.dof_tree[dof]] {
            continue;
        }
        data.qfrc_actuator[dof] += actuator_effort(model, data, a);
    }

    // World-frame external body wrenches applied at CoM `xipos[b]`, projected via `J_b^T`.
    data.cfrc_scratch.fill([0.0; 6]);
    for b in 0..nb {
        let tid = model.body_tree[b];
        if !data.tree_awake[tid] {
            continue;
        }
        let base = 6 * b;
        let tau = [
            data.xfrc_applied[base],
            data.xfrc_applied[base + 1],
            data.xfrc_applied[base + 2],
        ];
        let frc = [
            data.xfrc_applied[base + 3],
            data.xfrc_applied[base + 4],
            data.xfrc_applied[base + 5],
        ];
        if tau[0] == 0.0
            && tau[1] == 0.0
            && tau[2] == 0.0
            && frc[0] == 0.0
            && frc[1] == 0.0
            && frc[2] == 0.0
        {
            continue;
        }
        let r_rel = vsub(data.xipos[b], data.tree_ref[tid]);
        let tau_o = vadd(tau, vcross(r_rel, frc));
        data.cfrc_scratch[b] = [tau_o[0], tau_o[1], tau_o[2], frc[0], frc[1], frc[2]];
    }
    for b in (0..nb).rev() {
        if let Some(p) = model.body_parent[b] {
            data.cfrc_scratch[p] = sadd(data.cfrc_scratch[p], data.cfrc_scratch[b]);
        }
    }
    for i in 0..nv {
        let tid = model.dof_tree[i];
        if !data.tree_awake[tid] {
            continue;
        }
        data.qfrc_xfrc[i] = sdot(data.cdof[i], data.cfrc_scratch[model.dof_body[i]]);
        data.qfrc_net[i] = data.qfrc_actuator[i]
            + data.qfrc_passive[i]
            + data.qfrc_contact[i]
            + data.qfrc_applied[i]
            + data.qfrc_xfrc[i]
            - data.qfrc_bias[i];
    }

    if nv > 0 {
        data.solve_y.resize(nv, 0.0);
        ldlt_solve_into(
            &data.implicit_l,
            &data.implicit_d,
            &data.qfrc_net,
            &mut data.solve_y,
            &mut data.qacc,
            nv,
        );
    }

    let max_acc = model.divergence.max_abs_qacc;
    for i in 0..nv {
        if !data.tree_awake[model.dof_tree[i]] {
            data.qacc[i] = 0.0;
        }
        let a = data.qacc[i];
        if !a.is_finite() || a.abs() > max_acc {
            return Err(WorldFailure::Diverged {
                world: world_id,
                quantity: "qacc",
                value: a,
                limit: max_acc,
            });
        }
    }
    data.qacc_warmstart.copy_from_slice(&data.qacc);
    data.acc_evals += 1;
    data.computed_stage = BatchStage::Acceleration;
    Ok(())
}

/// Semi-implicit Euler integration and sleeping-tree countdown transition (`step2` tail).
#[allow(clippy::too_many_lines)]
pub fn integrate_step(
    world_id: usize,
    model: &BatchWorldModel,
    data: &mut BatchWorldData,
) -> Result<(), WorldFailure> {
    let h = model.dt();
    let max_v = model.divergence.max_abs_qvel;
    let max_q = model.divergence.max_abs_qpos;

    for t in 0..model.ntree {
        if !data.tree_awake[t] {
            data.sleep_skipped_trees += 1;
        }
    }

    for i in 0..model.nv {
        if !data.tree_awake[model.dof_tree[i]] {
            data.qvel[i] = 0.0;
            continue;
        }
        let vn = data.qvel[i] + h * data.qacc[i];
        if !vn.is_finite() || vn.abs() > max_v {
            return Err(WorldFailure::Diverged {
                world: world_id,
                quantity: "qvel",
                value: vn,
                limit: max_v,
            });
        }
        data.qvel[i] = vn;
    }

    for j in 0..model.njnt {
        let b = model.jnt_body[j];
        if !data.tree_awake[model.body_tree[b]] {
            continue;
        }
        let qa = model.jnt_qadr[j];
        let da = model.jnt_dadr[j];
        match model.jnt_kind[j] {
            BatchJointKind::Hinge | BatchJointKind::Slide => {
                let qn = data.qpos[qa] + h * data.qvel[da];
                if !qn.is_finite() || qn.abs() > max_q {
                    return Err(WorldFailure::Diverged {
                        world: world_id,
                        quantity: "qpos",
                        value: qn,
                        limit: max_q,
                    });
                }
                data.qpos[qa] = qn;
            }
            BatchJointKind::Free => {
                for k in 0..3 {
                    let pn = data.qpos[qa + k] + h * data.qvel[da + 3 + k];
                    if !pn.is_finite() || pn.abs() > max_q {
                        return Err(WorldFailure::Diverged {
                            world: world_id,
                            quantity: "qpos",
                            value: pn,
                            limit: max_q,
                        });
                    }
                    data.qpos[qa + k] = pn;
                }
                let w = [data.qvel[da], data.qvel[da + 1], data.qvel[da + 2]];
                let wn = vnorm(w);
                let q_old = [
                    data.qpos[qa + 3],
                    data.qpos[qa + 4],
                    data.qpos[qa + 5],
                    data.qpos[qa + 6],
                ];
                let q_new = if wn > 1.0e-15 {
                    let dq = q_axis_angle(vscale(w, 1.0 / wn), h * wn);
                    qnorm_checked(qmul(dq, q_old)).ok_or(WorldFailure::DegenerateQuaternion {
                        world: world_id,
                        joint: j,
                    })?
                } else {
                    qnorm_checked(q_old).ok_or(WorldFailure::DegenerateQuaternion {
                        world: world_id,
                        joint: j,
                    })?
                };
                data.qpos[qa + 3] = q_new[0];
                data.qpos[qa + 4] = q_new[1];
                data.qpos[qa + 5] = q_new[2];
                data.qpos[qa + 6] = q_new[3];
            }
        }
    }

    let next_time = data.time + h;
    if !next_time.is_finite() {
        return Err(WorldFailure::NonFiniteState {
            world: world_id,
            component: "time",
            index: 0,
        });
    }
    data.time = next_time;

    // Update circular-list sleeping state hysteresis and pack into `data.sleep`.
    if model.sleep.enabled {
        let v_tol = model.sleep.velocity_tolerance;
        let a_tol = model.sleep.accel_tolerance;
        let wake_reset = -(1 + model.sleep.min_awake_steps as i32);
        for t in 0..model.ntree {
            if !data.tree_awake[t] {
                continue;
            }
            if !model.tree_sleep_policy[t].permits_sleep() {
                data.tree_asleep[t] = wake_reset;
                continue;
            }
            let mut has_dof = false;
            let mut max_speed = 0.0_f64;
            let mut max_accel = 0.0_f64;
            for i in 0..model.nv {
                if model.dof_tree[i] == t {
                    has_dof = true;
                    let len = model.dof_length[i];
                    let sp = data.qvel[i].abs() * len;
                    let ac = data.qacc[i].abs() * len;
                    if sp > max_speed {
                        max_speed = sp;
                    }
                    if ac > max_accel {
                        max_accel = ac;
                    }
                }
            }
            if !has_dof {
                continue;
            }
            if max_speed <= v_tol && max_accel <= a_tol {
                let cur = data.tree_asleep[t];
                if cur < -1 {
                    data.tree_asleep[t] = cur + 1;
                } else {
                    // Enter sleeping single-tree circular cycle (`tree_asleep[t] = t`).
                    data.tree_asleep[t] = t as i32;
                    data.tree_awake[t] = false;
                    for i in 0..model.nv {
                        if model.dof_tree[i] == t {
                            data.qvel[i] = 0.0;
                            data.qacc[i] = 0.0;
                        }
                    }
                }
            } else {
                data.tree_asleep[t] = wake_reset;
            }
        }
        for t in 0..model.ntree {
            data.sleep[t] = f64::from(data.tree_asleep[t]);
        }
    }

    data.steps_completed += 1;
    data.computed_stage = BatchStage::None;
    Ok(())
}

/// Run forward stages up to `stage` (`None`, `Position`, `Velocity`, or `Acceleration`).
pub fn forward_to_stage(
    world_id: usize,
    model: &BatchWorldModel,
    data: &mut BatchWorldData,
    stage: BatchStage,
) -> Result<(), WorldFailure> {
    match stage {
        BatchStage::None => Ok(()),
        BatchStage::Position => fwd_position(world_id, model, data, None),
        BatchStage::Velocity => {
            fwd_position(world_id, model, data, None)?;
            fwd_velocity(world_id, model, data)
        }
        BatchStage::Acceleration => {
            fwd_position(world_id, model, data, None)?;
            fwd_velocity(world_id, model, data)?;
            fwd_acceleration(world_id, model, data)
        }
    }
}

/// Complete `step2` (`Acceleration` + semi-implicit Euler `integrate`) assuming
/// `Position` and `Velocity` are already cached inside `data`.
pub fn step2(
    world_id: usize,
    model: &BatchWorldModel,
    data: &mut BatchWorldData,
) -> Result<(), WorldFailure> {
    fwd_acceleration(world_id, model, data)?;
    integrate_step(world_id, model, data)
}

/// Full single substep (`Position` -> `Velocity` -> `Acceleration` -> `integrate`).
pub fn full_step(
    world_id: usize,
    model: &BatchWorldModel,
    data: &mut BatchWorldData,
) -> Result<(), WorldFailure> {
    fwd_position(world_id, model, data, None)?;
    fwd_velocity(world_id, model, data)?;
    step2(world_id, model, data)
}
