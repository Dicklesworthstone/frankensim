//! Safe (`#![forbid(unsafe_code)]`) persistent worker team for bit-exact
//! parallel `Euler1d` gas and wall-source steps.
//!
//! Workers spin briefly between adjacent sub-millisecond gas rounds so steady
//! stepping pays ~1 µs dispatch latency instead of ~250 µs thread-spawn cost,
//! then park on a `Condvar` when idle (0% CPU) using a SeqCst Dekker handshake
//! so no wakeups can be lost.
//!
//! Every block (`CELL_SOURCE_BLOCK_LEN` cells or faces) is claimed at most once
//! via `AtomicUsize::fetch_add` and writes only into its own uncontended
//! `Mutex<BlockScratch>`. Results and first-error reporting are assembled in
//! ascending block/index order, matching the serial path bit-for-bit across
//! `1..=8` workers.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};

use super::junction::StepSet;
use super::{
    Boundaries, Boundary, Conserved, Error, FaceFlux, FrozenGas, Mesh1d, Primitive,
    conserved_bits_eq, forward_entering,
};

/// Maximum worker threads admitted by `Euler1d::set_workers` (enforces the
/// repository 8-core bound).
pub const MAX_EULER_WORKERS: usize = 8;

/// Fixed cell/face block length used by the persistent worker team and
/// [`CellSourceBlock`] callbacks.
pub const CELL_SOURCE_BLOCK_LEN: usize = 16;

const SPIN_BEFORE_PARK: usize = 4_000;
const SHUTDOWN_EPOCH: u64 = u64::MAX;

/// Per-block cell source update executed in parallel by
/// [`super::Euler1d::apply_cell_sources_parallel`].
///
/// Implementations receive a contiguous cell slice `start..end` (`block_index =
/// start / CELL_SOURCE_BLOCK_LEN`), the accepted conservative and primitive
/// states for that range, and a mutable output slice of identical length to
/// write the updated conservative averages.
pub trait CellSourceBlock: Send + Sync {
    /// Update cells `start..end` (`states.len() == primitives.len() == out.len()`).
    fn update_block(
        &self,
        block_index: usize,
        start: usize,
        states: &[Conserved],
        primitives: &[Primitive],
        out: &mut [Conserved],
    ) -> Result<(), Error>;
}

enum RoundTask {
    Idle,
    Decode {
        use_cache: bool,
    },
    Faces {
        boundaries: Boundaries,
        endpoint_overrides: [Option<FaceFlux>; 2],
    },
    CandidateDecode {
        dt: f64,
    },
    CellSources {
        source: Arc<dyn CellSourceBlock>,
    },
}

struct RoundData {
    task: RoundTask,
    n_cells: usize,
    states: Vec<Conserved>,
    stage: Vec<Conserved>,
    primitive: Vec<Primitive>,
    primitive_for: Vec<Conserved>,
    slopes: Vec<[f64; 3]>,
    faces_in: Vec<FaceFlux>,
    step_after_in: Vec<FaceFlux>,
}

struct BlockScratch {
    primitives: Vec<Primitive>,
    candidates: Vec<Conserved>,
    faces: Vec<FaceFlux>,
    step_after: Vec<(usize, FaceFlux)>,
    fallbacks: usize,
    error: Option<Error>,
}

impl BlockScratch {
    fn new(cap: usize) -> Self {
        Self {
            primitives: Vec::with_capacity(cap),
            candidates: Vec::with_capacity(cap),
            faces: Vec::with_capacity(cap),
            step_after: Vec::new(),
            fallbacks: 0,
            error: None,
        }
    }
}

struct Shared {
    gas: FrozenGas,
    mesh: Mesh1d,
    steps: StepSet,
    round: RwLock<RoundData>,
    blocks: Vec<Mutex<BlockScratch>>,
    epoch: AtomicU64,
    next_block: AtomicUsize,
    total_blocks: AtomicUsize,
    done_bg: AtomicUsize,
    sleeping_bg: AtomicUsize,
    sleep_mu: Mutex<u64>,
    wake: Condvar,
}

pub(super) struct EulerTeam {
    workers: usize,
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
    epoch: u64,
}

impl EulerTeam {
    pub(super) fn new(
        workers: usize,
        gas: FrozenGas,
        mesh: Mesh1d,
        steps: StepSet,
    ) -> Result<Self, Error> {
        if !(2..=MAX_EULER_WORKERS).contains(&workers) {
            return Err(Error::Invalid("worker count must be in 1..=8"));
        }
        let n_cells = mesh.cell_count();
        let n_faces = n_cells + 1;
        let max_blocks = n_faces.div_ceil(CELL_SOURCE_BLOCK_LEN).max(1);
        let blocks = (0..max_blocks)
            .map(|_| Mutex::new(BlockScratch::new(CELL_SOURCE_BLOCK_LEN)))
            .collect();
        let round = RoundData {
            task: RoundTask::Idle,
            n_cells,
            states: vec![Conserved::default(); n_cells],
            stage: vec![Conserved::default(); n_cells],
            primitive: vec![Primitive::default(); n_cells],
            primitive_for: vec![Conserved::default(); n_cells],
            slopes: vec![[0.0; 3]; n_cells],
            faces_in: vec![FaceFlux::default(); n_faces],
            step_after_in: steps.after_slice().to_vec(),
        };
        let shared = Arc::new(Shared {
            gas,
            mesh,
            steps,
            round: RwLock::new(round),
            blocks,
            epoch: AtomicU64::new(0),
            next_block: AtomicUsize::new(0),
            total_blocks: AtomicUsize::new(0),
            done_bg: AtomicUsize::new(0),
            sleeping_bg: AtomicUsize::new(0),
            sleep_mu: Mutex::new(0),
            wake: Condvar::new(),
        });
        let bg = workers - 1;
        let mut handles = Vec::with_capacity(bg);
        for idx in 0..bg {
            let shared_clone = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("fs-gas-euler-{idx}"))
                .spawn(move || worker_main(&shared_clone))
                .map_err(|_| Error::Invalid("failed to spawn Euler1d worker thread"))?;
            handles.push(handle);
        }
        Ok(Self {
            workers,
            shared,
            handles,
            epoch: 0,
        })
    }

    pub(super) const fn workers(&self) -> usize {
        self.workers
    }

    fn dispatch(&mut self, total_blocks: usize) {
        let bg = self.workers - 1;
        self.shared.next_block.store(0, Ordering::Relaxed);
        self.shared
            .total_blocks
            .store(total_blocks, Ordering::Relaxed);
        self.shared.done_bg.store(0, Ordering::Relaxed);

        let next_epoch = self.epoch.wrapping_add(1);
        debug_assert_ne!(next_epoch, SHUTDOWN_EPOCH);
        self.epoch = next_epoch;

        // SeqCst Dekker pair with worker park path guarantees zero lost wakeups.
        self.shared.epoch.store(next_epoch, Ordering::SeqCst);
        if self.shared.sleeping_bg.load(Ordering::SeqCst) > 0 {
            let mut guard = self
                .shared
                .sleep_mu
                .lock()
                .expect("EulerTeam sleep mutex poisoned");
            *guard = next_epoch;
            self.shared.wake.notify_all();
        }

        // Coordinator participates in block execution.
        run_round(&self.shared);

        // Wait until all background workers have dropped their RwLockReadGuard
        // and marked completion.
        let mut spins = 0usize;
        while self.shared.done_bg.load(Ordering::Acquire) < bg {
            if spins < SPIN_BEFORE_PARK {
                core::hint::spin_loop();
                spins += 1;
            } else {
                thread::yield_now();
            }
        }
    }

    pub(super) fn decode_cells(
        &mut self,
        states: &[Conserved],
        primitive: &mut [Primitive],
        cached_for: Option<&[Conserved]>,
    ) -> Result<(), Error> {
        let n = states.len();
        let use_cache = cached_for.is_some();
        let n_blocks = n.div_ceil(CELL_SOURCE_BLOCK_LEN);
        {
            let mut r = self
                .shared
                .round
                .write()
                .expect("EulerTeam round lock poisoned");
            r.task = RoundTask::Decode { use_cache };
            r.states.copy_from_slice(states);
            r.primitive.copy_from_slice(primitive);
            if let Some(pf) = cached_for {
                r.primitive_for.copy_from_slice(pf);
            }
        }
        self.dispatch(n_blocks);

        for b in 0..n_blocks {
            let mut blk = self.shared.blocks[b]
                .lock()
                .expect("EulerTeam block lock poisoned");
            if let Some(err) = blk.error.take() {
                return Err(err);
            }
        }
        for b in 0..n_blocks {
            let start = b * CELL_SOURCE_BLOCK_LEN;
            let end = (start + CELL_SOURCE_BLOCK_LEN).min(n);
            let blk = self.shared.blocks[b]
                .lock()
                .expect("EulerTeam block lock poisoned");
            primitive[start..end].copy_from_slice(&blk.primitives[..end - start]);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn solve_faces(
        &mut self,
        states: &[Conserved],
        primitive: &[Primitive],
        slopes: &[[f64; 3]],
        boundaries: Boundaries,
        endpoint_overrides: [Option<FaceFlux>; 2],
        faces: &mut [FaceFlux],
        steps: &mut StepSet,
    ) -> Result<usize, Error> {
        let n_faces = faces.len();
        let n_blocks = n_faces.div_ceil(CELL_SOURCE_BLOCK_LEN);
        {
            let mut r = self
                .shared
                .round
                .write()
                .expect("EulerTeam round lock poisoned");
            r.task = RoundTask::Faces {
                boundaries,
                endpoint_overrides,
            };
            r.states.copy_from_slice(states);
            r.primitive.copy_from_slice(primitive);
            r.slopes.copy_from_slice(slopes);
        }
        self.dispatch(n_blocks);

        for b in 0..n_blocks {
            let mut blk = self.shared.blocks[b]
                .lock()
                .expect("EulerTeam block lock poisoned");
            if let Some(err) = blk.error.take() {
                return Err(err);
            }
        }
        let mut fallbacks = 0usize;
        for b in 0..n_blocks {
            let start = b * CELL_SOURCE_BLOCK_LEN;
            let end = (start + CELL_SOURCE_BLOCK_LEN).min(n_faces);
            let blk = self.shared.blocks[b]
                .lock()
                .expect("EulerTeam block lock poisoned");
            faces[start..end].copy_from_slice(&blk.faces[..end - start]);
            for &(k, after) in &blk.step_after {
                steps.set_after(k, after);
            }
            fallbacks += blk.fallbacks;
        }
        if boundaries == Boundaries::Periodic {
            faces[n_faces - 1] = faces[0];
        }
        Ok(fallbacks)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finalize_candidates(
        &mut self,
        states: &[Conserved],
        stage: &[Conserved],
        primitive: &[Primitive],
        faces: &[FaceFlux],
        steps: &StepSet,
        dt: f64,
        candidate: &mut [Conserved],
        candidate_primitive: &mut [Primitive],
        candidate_primitive_for: &mut [Conserved],
    ) -> Result<(), Error> {
        let n = states.len();
        let n_blocks = n.div_ceil(CELL_SOURCE_BLOCK_LEN);
        {
            let mut r = self
                .shared
                .round
                .write()
                .expect("EulerTeam round lock poisoned");
            r.task = RoundTask::CandidateDecode { dt };
            r.states.copy_from_slice(states);
            r.stage.copy_from_slice(stage);
            r.primitive.copy_from_slice(primitive);
            r.faces_in.copy_from_slice(faces);
            r.step_after_in.copy_from_slice(steps.after_slice());
        }
        self.dispatch(n_blocks);

        for b in 0..n_blocks {
            let mut blk = self.shared.blocks[b]
                .lock()
                .expect("EulerTeam block lock poisoned");
            if let Some(err) = blk.error.take() {
                return Err(err);
            }
        }
        for b in 0..n_blocks {
            let start = b * CELL_SOURCE_BLOCK_LEN;
            let end = (start + CELL_SOURCE_BLOCK_LEN).min(n);
            let len = end - start;
            let blk = self.shared.blocks[b]
                .lock()
                .expect("EulerTeam block lock poisoned");
            candidate[start..end].copy_from_slice(&blk.candidates[..len]);
            candidate_primitive[start..end].copy_from_slice(&blk.primitives[..len]);
            candidate_primitive_for[start..end].copy_from_slice(&blk.candidates[..len]);
        }
        Ok(())
    }

    pub(super) fn apply_cell_sources(
        &mut self,
        states: &[Conserved],
        primitive: &[Primitive],
        primitive_for: &[Conserved],
        source: Arc<dyn CellSourceBlock>,
        candidate: &mut [Conserved],
        candidate_primitive: &mut [Primitive],
        candidate_primitive_for: &mut [Conserved],
    ) -> Result<(), Error> {
        let n = states.len();
        let n_blocks = n.div_ceil(CELL_SOURCE_BLOCK_LEN);
        {
            let mut r = self
                .shared
                .round
                .write()
                .expect("EulerTeam round lock poisoned");
            r.task = RoundTask::CellSources { source };
            r.states.copy_from_slice(states);
            r.primitive.copy_from_slice(primitive);
            r.primitive_for.copy_from_slice(primitive_for);
        }
        self.dispatch(n_blocks);
        // Release the Arc<dyn CellSourceBlock> promptly after completion.
        {
            let mut r = self
                .shared
                .round
                .write()
                .expect("EulerTeam round lock poisoned");
            r.task = RoundTask::Idle;
        }

        for b in 0..n_blocks {
            let mut blk = self.shared.blocks[b]
                .lock()
                .expect("EulerTeam block lock poisoned");
            if let Some(err) = blk.error.take() {
                return Err(err);
            }
        }
        for b in 0..n_blocks {
            let start = b * CELL_SOURCE_BLOCK_LEN;
            let end = (start + CELL_SOURCE_BLOCK_LEN).min(n);
            let len = end - start;
            let blk = self.shared.blocks[b]
                .lock()
                .expect("EulerTeam block lock poisoned");
            candidate[start..end].copy_from_slice(&blk.candidates[..len]);
            candidate_primitive[start..end].copy_from_slice(&blk.primitives[..len]);
            candidate_primitive_for[start..end].copy_from_slice(&blk.candidates[..len]);
        }
        Ok(())
    }
}

impl Drop for EulerTeam {
    fn drop(&mut self) {
        self.shared.epoch.store(SHUTDOWN_EPOCH, Ordering::SeqCst);
        {
            let mut guard = self
                .shared
                .sleep_mu
                .lock()
                .expect("EulerTeam sleep mutex poisoned");
            *guard = SHUTDOWN_EPOCH;
            self.shared.wake.notify_all();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker_main(shared: &Shared) {
    let mut seen_epoch = 0u64;
    loop {
        let mut spins = 0usize;
        let next_epoch = loop {
            let cur = shared.epoch.load(Ordering::Acquire);
            if cur != seen_epoch {
                break cur;
            }
            if spins < SPIN_BEFORE_PARK {
                core::hint::spin_loop();
                spins += 1;
            } else {
                let mut guard = shared
                    .sleep_mu
                    .lock()
                    .expect("EulerTeam sleep mutex poisoned");
                shared.sleeping_bg.fetch_add(1, Ordering::SeqCst);
                let recheck = shared.epoch.load(Ordering::SeqCst);
                if recheck != seen_epoch {
                    shared.sleeping_bg.fetch_sub(1, Ordering::SeqCst);
                    break recheck;
                }
                while shared.epoch.load(Ordering::SeqCst) == seen_epoch {
                    guard = shared
                        .wake
                        .wait(guard)
                        .expect("EulerTeam condvar wait poisoned");
                }
                let awake_epoch = shared.epoch.load(Ordering::SeqCst);
                shared.sleeping_bg.fetch_sub(1, Ordering::SeqCst);
                break awake_epoch;
            }
        };
        if next_epoch == SHUTDOWN_EPOCH {
            return;
        }
        seen_epoch = next_epoch;
        run_round(shared);
        // Drop RwLockReadGuard inside `run_round` BEFORE signaling done_bg.
        shared.done_bg.fetch_add(1, Ordering::Release);
    }
}

fn run_round(shared: &Shared) {
    let r = shared.round.read().expect("EulerTeam round lock poisoned");
    let total = shared.total_blocks.load(Ordering::Relaxed);
    loop {
        let b = shared.next_block.fetch_add(1, Ordering::Relaxed);
        if b >= total {
            break;
        }
        let mut blk = shared.blocks[b]
            .lock()
            .expect("EulerTeam block lock poisoned");
        blk.error = None;
        match &r.task {
            RoundTask::Idle => {}
            RoundTask::Decode { use_cache } => {
                exec_decode_block(shared, &r, b, *use_cache, &mut blk);
            }
            RoundTask::Faces {
                boundaries,
                endpoint_overrides,
            } => {
                exec_faces_block(shared, &r, b, *boundaries, *endpoint_overrides, &mut blk);
            }
            RoundTask::CandidateDecode { dt } => {
                exec_candidate_block(shared, &r, b, *dt, &mut blk);
            }
            RoundTask::CellSources { source } => {
                exec_cell_sources_block(shared, &r, b, source.as_ref(), &mut blk);
            }
        }
    }
}

fn exec_decode_block(
    shared: &Shared,
    r: &RoundData,
    b: usize,
    use_cache: bool,
    blk: &mut BlockScratch,
) {
    let n = r.n_cells;
    let start = b * CELL_SOURCE_BLOCK_LEN;
    let end = (start + CELL_SOURCE_BLOCK_LEN).min(n);
    blk.primitives.clear();
    for i in start..end {
        let q = r.states[i];
        let p = if use_cache && conserved_bits_eq(r.primitive_for[i], q) {
            r.primitive[i]
        } else {
            match shared
                .gas
                .decode(q, Some(r.primitive[i].temperature), &mut || false)
            {
                Ok(p) => p,
                Err(err) => {
                    blk.error = Some(err);
                    return;
                }
            }
        };
        blk.primitives.push(p);
    }
}

fn exec_faces_block(
    shared: &Shared,
    r: &RoundData,
    b: usize,
    boundaries: Boundaries,
    endpoint_overrides: [Option<FaceFlux>; 2],
    blk: &mut BlockScratch,
) {
    let n = r.n_cells;
    let n_faces = n + 1;
    let start = b * CELL_SOURCE_BLOCK_LEN;
    let end = (start + CELL_SOURCE_BLOCK_LEN).min(n_faces);
    blk.faces.clear();
    blk.step_after.clear();
    blk.fallbacks = 0;

    let gas = &shared.gas;
    let mesh = &shared.mesh;
    let values = |p: Primitive| [p.density, p.velocity, p.pressure];
    let reconstruct = |i: usize, sign: f64| {
        if r.slopes[i] == [0.0; 3] {
            return Ok((r.states[i], r.primitive[i]));
        }
        let p = values(r.primitive[i]);
        gas.state_at(
            p[0] + sign * r.slopes[i][0],
            p[1] + sign * r.slopes[i][1],
            p[2] + sign * r.slopes[i][2],
        )
    };

    for face in start..end {
        if face == 0 || face == n {
            if let Some(flux) = endpoint_overrides[usize::from(face == n)] {
                blk.fallbacks += usize::from(flux.used_hll_fallback);
                blk.faces.push(flux);
                continue;
            }
            if let Boundaries::Ends { left, right } = boundaries {
                if let Boundary::PressureOutlet { pressure_pa } =
                    if face == 0 { left } else { right }
                {
                    let inner = match if face == 0 {
                        reconstruct(0, -0.5)
                    } else {
                        reconstruct(n - 1, 0.5)
                    } {
                        Ok(v) => v,
                        Err(err) => {
                            blk.error = Some(err);
                            return;
                        }
                    };
                    let (state, signal) = match gas.pressure_outlet_state(
                        inner.1,
                        if face == 0 { -1.0 } else { 1.0 },
                        pressure_pa,
                        &mut || false,
                    ) {
                        Ok(v) => v,
                        Err(err) => {
                            blk.error = Some(err);
                            return;
                        }
                    };
                    match gas.face_flux(state, signal) {
                        Ok(flux) => {
                            blk.faces.push(flux);
                            continue;
                        }
                        Err(err) => {
                            blk.error = Some(err);
                            return;
                        }
                    }
                }
                if let Boundary::Reservoir(reservoir) = if face == 0 { left } else { right } {
                    let inner = match if face == 0 {
                        reconstruct(0, -0.5)
                    } else {
                        reconstruct(n - 1, 0.5)
                    } {
                        Ok(v) => v,
                        Err(err) => {
                            blk.error = Some(err);
                            return;
                        }
                    };
                    let exterior = match gas.decode(reservoir, None, &mut || false) {
                        Ok(v) => v,
                        Err(err) => {
                            blk.error = Some(err);
                            return;
                        }
                    };
                    match gas.plenum_flux(
                        inner.0,
                        inner.1,
                        reservoir,
                        exterior,
                        if face == 0 { -1.0 } else { 1.0 },
                        &mut || false,
                    ) {
                        Ok(flux) => {
                            blk.faces.push(flux);
                            continue;
                        }
                        Err(err) => {
                            blk.error = Some(err);
                            return;
                        }
                    }
                }
                if let Boundary::CharacteristicOutlet {
                    pressure_pa,
                    velocity_m_per_s,
                } = if face == 0 { left } else { right }
                {
                    let inner = match if face == 0 {
                        reconstruct(0, -0.5)
                    } else {
                        reconstruct(n - 1, 0.5)
                    } {
                        Ok(v) => v,
                        Err(err) => {
                            blk.error = Some(err);
                            return;
                        }
                    };
                    let (state, signal) = match gas.characteristic_outlet_state(
                        inner.1,
                        if face == 0 { -1.0 } else { 1.0 },
                        pressure_pa,
                        velocity_m_per_s,
                        &mut || false,
                    ) {
                        Ok(v) => v,
                        Err(err) => {
                            blk.error = Some(err);
                            return;
                        }
                    };
                    match gas.face_flux(state, signal) {
                        Ok(flux) => {
                            blk.faces.push(flux);
                            continue;
                        }
                        Err(err) => {
                            blk.error = Some(err);
                            return;
                        }
                    }
                }
            }
        }
        if face == n && boundaries == Boundaries::Periodic {
            blk.faces.push(FaceFlux::default());
            continue;
        }
        let (left, right, wall) = if face == 0 || face == n {
            match boundaries {
                Boundaries::Periodic => {
                    let l = match reconstruct(n - 1, 0.5) {
                        Ok(v) => v,
                        Err(err) => {
                            blk.error = Some(err);
                            return;
                        }
                    };
                    let rt = match reconstruct(0, -0.5) {
                        Ok(v) => v,
                        Err(err) => {
                            blk.error = Some(err);
                            return;
                        }
                    };
                    (l, rt, false)
                }
                Boundaries::Ends { left, right } => {
                    let inner = match if face == 0 {
                        reconstruct(0, -0.5)
                    } else {
                        reconstruct(n - 1, 0.5)
                    } {
                        Ok(v) => v,
                        Err(err) => {
                            blk.error = Some(err);
                            return;
                        }
                    };
                    let boundary = if face == 0 { left } else { right };
                    let mut ghost = inner;
                    if boundary == Boundary::Reflecting {
                        ghost.0.momentum = -ghost.0.momentum;
                        ghost.1.velocity = -ghost.1.velocity;
                    }
                    if face == 0 {
                        (ghost, inner, boundary == Boundary::Reflecting)
                    } else {
                        (inner, ghost, boundary == Boundary::Reflecting)
                    }
                }
            }
        } else {
            let l = match reconstruct(face - 1, 0.5) {
                Ok(v) => v,
                Err(err) => {
                    blk.error = Some(err);
                    return;
                }
            };
            let rt = match reconstruct(face, -0.5) {
                Ok(v) => v,
                Err(err) => {
                    blk.error = Some(err);
                    return;
                }
            };
            (l, rt, false)
        };
        if !shared.steps.is_empty() {
            match shared.steps.solve_readonly(
                gas,
                face,
                left.1,
                right.1,
                mesh.face_areas()[face],
                &mut || false,
            ) {
                Ok(Some((k, before, after))) => {
                    blk.step_after.push((k, after));
                    blk.faces.push(before);
                    continue;
                }
                Ok(None) => {}
                Err(err) => {
                    blk.error = Some(err);
                    return;
                }
            }
        }
        let flux = if wall {
            let (inside, normal) = if face == 0 {
                (right, -1.0)
            } else {
                (left, 1.0)
            };
            gas.wall_flux(inside.0, inside.1, normal, &mut || false)
        } else {
            gas.interface(left.0, left.1, right.0, right.1, &mut || false)
        };
        match flux {
            Ok(f) => {
                blk.fallbacks += usize::from(f.used_hll_fallback);
                blk.faces.push(f);
            }
            Err(err) => {
                blk.error = Some(err);
                return;
            }
        }
    }
}

fn exec_candidate_block(
    shared: &Shared,
    r: &RoundData,
    b: usize,
    dt: f64,
    blk: &mut BlockScratch,
) {
    let n = r.n_cells;
    let start = b * CELL_SOURCE_BLOCK_LEN;
    let end = (start + CELL_SOURCE_BLOCK_LEN).min(n);
    blk.candidates.clear();
    blk.primitives.clear();
    for i in start..end {
        let q = r.stage[i];
        let entering = shared
            .steps
            .entering_with_after(i, &r.step_after_in);
        let second = forward_entering(
            q,
            i,
            dt,
            &shared.mesh,
            &r.primitive,
            &r.faces_in,
            None,
            entering,
        );
        if !shared.gas.admissible_state(second) {
            blk.error = Some(Error::Invalid("second RK stage outside source domain"));
            return;
        }
        let candidate = Conserved::from_array(core::array::from_fn(|k| {
            0.5 * r.states[i].array()[k] + 0.5 * second.array()[k]
        }));
        let p = match shared
            .gas
            .decode(candidate, Some(r.primitive[i].temperature), &mut || false)
        {
            Ok(p) => p,
            Err(err) => {
                blk.error = Some(err);
                return;
            }
        };
        blk.candidates.push(candidate);
        blk.primitives.push(p);
    }
}

fn exec_cell_sources_block(
    shared: &Shared,
    r: &RoundData,
    b: usize,
    source: &dyn CellSourceBlock,
    blk: &mut BlockScratch,
) {
    let n = r.n_cells;
    let start = b * CELL_SOURCE_BLOCK_LEN;
    let end = (start + CELL_SOURCE_BLOCK_LEN).min(n);
    let len = end - start;
    blk.primitives.clear();
    blk.candidates.resize(len, Conserved::default());

    // Resolve accepted primitives for this block (reusing exact bit-matched cache).
    let mut pre_prims = [Primitive::default(); CELL_SOURCE_BLOCK_LEN];
    for local in 0..len {
        let i = start + local;
        let q = r.states[i];
        let p = if conserved_bits_eq(r.primitive_for[i], q) {
            r.primitive[i]
        } else {
            match shared
                .gas
                .decode(q, Some(r.primitive[i].temperature), &mut || false)
            {
                Ok(p) => p,
                Err(err) => {
                    blk.error = Some(err);
                    return;
                }
            }
        };
        pre_prims[local] = p;
    }

    if let Err(err) = source.update_block(
        b,
        start,
        &r.states[start..end],
        &pre_prims[..len],
        &mut blk.candidates[..len],
    ) {
        blk.error = Some(err);
        return;
    }

    for local in 0..len {
        let next = blk.candidates[local];
        if !shared.gas.admissible_state(next) {
            blk.error = Some(Error::Invalid("cell source left the source domain"));
            return;
        }
        match shared
            .gas
            .decode(next, Some(pre_prims[local].temperature), &mut || false)
        {
            Ok(p) => blk.primitives.push(p),
            Err(err) => {
                blk.error = Some(err);
                return;
            }
        }
    }
}
