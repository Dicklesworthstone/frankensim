//! Parallel wave execution and fixed-shape account reduction over `fs-exec`.
//!
//! Blocks in the same topological wave have strictly disjoint components,
//! ports, input slices, output slices, and [`BlockWork`] workspaces, and no
//! block in a wave reads any output written by another block in the same wave.
//! When a wave contains at least two parallel-eligible blocks (components added
//! via `SystemBuilder::add_parallel*` running acyclic sweeps or tangent-equipped
//! `InterfaceNewton` loops) and an `fs-exec` [`KernelRunner`] with more than
//! one worker is active, those blocks execute concurrently as tiles and scatter
//! back in deterministic ascending block order.
//!
//! Per-component step audits run on the same [`KernelRunner`] and fold
//! [`AccountStepReduction`] through `fs_exec::reduce::pairwise_fold`, matching
//! the sequential fixed-shape tree fold bit-for-bit across worker counts
//! `w = 1, 2, 4, 8` in [`fs_exec::ExecMode::Deterministic`].

use core::any::Any;
use core::ops::ControlFlow;
use std::sync::Mutex;

use fs_exec::{Cancelled, Cx, KernelRunner, Reduce, RunError, TileKernel, TilePlan};
use fs_math::dd::Dd;
use fs_ports::component::{
    CarriedStepAudit, Carrier, Class, ContractViolation, EntropyStepAudit, MassStepAudit,
    PortLayout, Proposal, Receipt, audit_carried_step, audit_entropy_step, audit_mass_step,
    audit_step,
};

use super::{
    BlockWork, Phase, ROUNDING_UNITS, SolveConfig, System, SystemError, power_pairing_scale,
};
use crate::diagnostics::{BlockPrecision, BlockSolveMode, BlockStepDiagnostic};
use crate::erased::{SyncNode, SyncOwnerError};
use crate::wiring::{Block, Driver};

/// Structural wave summary emitted in [`super::ExecutionPlan::wave_plans`].
///
/// Every block in a wave shares zero ports and zero inter-block dependency
/// edges with any other block in the same wave. Blocks listed in
/// `parallel_blocks` additionally satisfy the thread-safe parallel dispatch
/// requirements (all components registered via `SystemBuilder::add_parallel*`
/// and running an acyclic sweep or a tangent-equipped `InterfaceNewton` loop).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WavePlan {
    /// Zero-based wave index in topological Tarjan order.
    pub index: usize,
    /// Block indices belonging to this wave, in deterministic ascending order.
    pub blocks: Vec<usize>,
    /// True when the wave contains more than one block with disjoint ports and
    /// zero inter-block dependencies.
    pub independent: bool,
    /// Subset of `blocks` eligible for concurrent dispatch on an `fs-exec` pool.
    pub parallel_blocks: Vec<usize>,
    /// True when at least two blocks in this wave can dispatch concurrently on
    /// an `fs-exec` worker pool (`parallel_blocks.len() > 1`).
    pub parallel_eligible: bool,
    /// Number of looped blocks in this wave.
    pub looped_count: usize,
    /// Number of acyclic blocks in this wave.
    pub acyclic_count: usize,
}

/// Fixed-shape double-double reduction of per-component accounts for one step.
///
/// Implements [`fs_exec::Reduce`] so parallel and sequential audit passes fold
/// per-component port energy, stored-energy change, dissipation, numerical
/// loss, entropy generation, and energy-balance defects up the exact same
/// `fs_exec::reduce::pairwise_fold` tree in ascending component order. Results
/// are therefore bitwise independent of worker count (`w = 1, 2, 4, 8`) in
/// [`fs_exec::ExecMode::Deterministic`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct AccountStepReduction {
    /// Number of components folded into this reduction.
    pub node_count: usize,
    /// Sum of net port energy entering components [J] in double-double precision.
    pub port_energy_in_j: Dd,
    /// Sum of component stored-energy changes [J] in double-double precision.
    pub stored_change_j: Dd,
    /// Sum of component dissipated energies [J] in double-double precision.
    pub dissipated_j: Dd,
    /// Sum of component numerical losses [J] in double-double precision.
    pub numerical_loss_j: Dd,
    /// Sum of component entropy generation [J/K] in double-double precision.
    pub entropy_generated_j_per_k: Dd,
    /// Sum of signed per-component energy balance defects [J] in double-double precision.
    pub balance_defect_j: Dd,
    /// Sum of absolute per-component energy balance defects [J] in double-double precision.
    pub absolute_defect_j: Dd,
}

impl AccountStepReduction {
    /// Build a leaf reduction for one component's audited step.
    #[must_use]
    pub const fn single_node(port_energy_in_j: f64, receipt: &Receipt, defect_j: f64) -> Self {
        Self {
            node_count: 1,
            port_energy_in_j: Dd::from_f64(port_energy_in_j),
            stored_change_j: Dd::from_f64(receipt.stored_change_j),
            dissipated_j: Dd::from_f64(receipt.dissipated_j),
            numerical_loss_j: Dd::from_f64(receipt.numerical_loss_j),
            entropy_generated_j_per_k: Dd::from_f64(receipt.entropy_generated_j_per_k),
            balance_defect_j: Dd::from_f64(defect_j),
            absolute_defect_j: Dd::from_f64(defect_j.abs()),
        }
    }

    /// Exact 64-bit word representation of all double-double fields and node
    /// count for bitwise determinism assertions and ledger sealing.
    #[must_use]
    pub fn to_words(&self) -> [u64; 15] {
        [
            self.node_count as u64,
            self.port_energy_in_j.hi.to_bits(),
            self.port_energy_in_j.lo.to_bits(),
            self.stored_change_j.hi.to_bits(),
            self.stored_change_j.lo.to_bits(),
            self.dissipated_j.hi.to_bits(),
            self.dissipated_j.lo.to_bits(),
            self.numerical_loss_j.hi.to_bits(),
            self.numerical_loss_j.lo.to_bits(),
            self.entropy_generated_j_per_k.hi.to_bits(),
            self.entropy_generated_j_per_k.lo.to_bits(),
            self.balance_defect_j.hi.to_bits(),
            self.balance_defect_j.lo.to_bits(),
            self.absolute_defect_j.hi.to_bits(),
            self.absolute_defect_j.lo.to_bits(),
        ]
    }

    /// Rounded `f64` sum of net port energy entering components [J].
    #[must_use]
    pub const fn port_energy_in_f64(&self) -> f64 {
        self.port_energy_in_j.to_f64()
    }

    /// Rounded `f64` sum of component stored-energy changes [J].
    #[must_use]
    pub const fn stored_change_f64(&self) -> f64 {
        self.stored_change_j.to_f64()
    }

    /// Rounded `f64` sum of component dissipated energies [J].
    #[must_use]
    pub const fn dissipated_f64(&self) -> f64 {
        self.dissipated_j.to_f64()
    }

    /// Rounded `f64` sum of signed component energy balance defects [J].
    #[must_use]
    pub const fn balance_defect_f64(&self) -> f64 {
        self.balance_defect_j.to_f64()
    }

    /// Rounded `f64` sum of absolute component energy balance defects [J].
    #[must_use]
    pub const fn absolute_defect_f64(&self) -> f64 {
        self.absolute_defect_j.to_f64()
    }
}

impl Reduce for AccountStepReduction {
    fn identity() -> Self {
        Self::default()
    }

    #[inline]
    fn merge(self, other: Self) -> Self {
        #[inline]
        fn add_dd(a: Dd, b: Dd) -> Dd {
            if b.hi == 0.0 && b.lo == 0.0 {
                a
            } else if a.hi == 0.0 && a.lo == 0.0 {
                b
            } else {
                a + b
            }
        }
        Self {
            node_count: self.node_count + other.node_count,
            port_energy_in_j: add_dd(self.port_energy_in_j, other.port_energy_in_j),
            stored_change_j: add_dd(self.stored_change_j, other.stored_change_j),
            dissipated_j: add_dd(self.dissipated_j, other.dissipated_j),
            numerical_loss_j: add_dd(self.numerical_loss_j, other.numerical_loss_j),
            entropy_generated_j_per_k: add_dd(
                self.entropy_generated_j_per_k,
                other.entropy_generated_j_per_k,
            ),
            balance_defect_j: add_dd(self.balance_defect_j, other.balance_defect_j),
            absolute_defect_j: add_dd(self.absolute_defect_j, other.absolute_defect_j),
        }
    }
}

/// Fold per-node account leaves using the exact zero-allocation fixed-shape
/// pairwise tree used by `fs_exec::reduce::pairwise_fold` (`split = 2^floor(log2(n-1))`).
#[inline]
pub(super) fn reduce_accounts_fixed_shape(items: &[AccountStepReduction]) -> AccountStepReduction {
    match items {
        [] => AccountStepReduction::identity(),
        [only] => *only,
        [a, b] => a.merge(*b),
        slice => {
            let n = slice.len();
            let p = usize::BITS - (n - 1).leading_zeros() - 1;
            let split = 1_usize << p;
            reduce_accounts_fixed_shape(&slice[..split])
                .merge(reduce_accounts_fixed_shape(&slice[split..]))
        }
    }
}

/// Build static topological waves from inter-block dependency edges.
///
/// Each wave lists block indices in ascending order; every block in wave `w`
/// depends only on blocks in waves `< w` and shares zero nodes or ports with
/// any other block in wave `w`.
pub(super) fn compute_waves(
    blocks: &[Block],
    drivers: &[Driver],
    input_owner: &[usize],
    output_start: &[usize],
    node_count: usize,
) -> Vec<Vec<usize>> {
    let block_count = blocks.len();
    if block_count == 0 {
        return Vec::new();
    }
    let mut block_of = vec![0_usize; node_count];
    for (b_idx, block) in blocks.iter().enumerate() {
        for &node in &block.nodes {
            block_of[node] = b_idx;
        }
    }
    let total_outputs = output_start.last().copied().unwrap_or(0);
    let mut output_owner = Vec::with_capacity(total_outputs);
    for node in 0..node_count {
        let len = output_start[node + 1] - output_start[node];
        output_owner.extend(core::iter::repeat_n(node, len));
    }
    let mut dependencies: Vec<Vec<usize>> = vec![Vec::new(); block_count];
    let mut sources = Vec::new();
    for (input_idx, driver) in drivers.iter().enumerate() {
        let dst_block = block_of[input_owner[input_idx]];
        sources.clear();
        driver.sources(&mut sources);
        for &src in &sources {
            let src_block = block_of[output_owner[src]];
            if src_block != dst_block {
                dependencies[dst_block].push(src_block);
            }
        }
    }
    for list in &mut dependencies {
        list.sort_unstable();
        list.dedup();
    }
    let mut block_wave = vec![0_usize; block_count];
    let mut max_wave = 0_usize;
    for b in 0..block_count {
        let w = dependencies[b]
            .iter()
            .map(|&dep| block_wave[dep] + 1)
            .max()
            .unwrap_or(0);
        block_wave[b] = w;
        max_wave = max_wave.max(w);
    }
    let mut waves = vec![Vec::new(); max_wave + 1];
    for (b, &w) in block_wave.iter().enumerate() {
        waves[w].push(b);
    }
    waves
}

enum SyncBlockError {
    Component {
        node: String,
        phase: Phase,
        error: SyncOwnerError,
    },
    Contract {
        node: String,
        violation: ContractViolation,
    },
    NotConverged {
        nodes: Vec<String>,
        iterations: u32,
        worst: String,
        residual: f64,
    },
    Singular {
        nodes: Vec<String>,
    },
    GuessRequired {
        port: String,
    },
}

impl SyncBlockError {
    fn into_system_error(self) -> SystemError {
        match self {
            Self::Component { node, phase, error } => SystemError::Component {
                node,
                phase,
                error: error.into(),
            },
            Self::Contract { node, violation } => SystemError::Contract { node, violation },
            Self::NotConverged {
                nodes,
                iterations,
                worst,
                residual,
            } => SystemError::NotConverged {
                nodes,
                iterations,
                worst,
                residual,
            },
            Self::Singular { nodes } => SystemError::Singular { nodes },
            Self::GuessRequired { port } => SystemError::GuessRequired { port },
        }
    }
}

enum BlockTileOutcome {
    Done {
        iterations: u32,
        evaluations: u64,
        work_units: u64,
        diag: BlockStepDiagnostic,
        local_inputs: Option<Vec<Vec<f64>>>,
        local_outputs: Vec<Vec<f64>>,
        receipts: Vec<Receipt>,
        allowances: Option<Vec<f64>>,
        elapsed_ns: u64,
    },
    Shorten {
        dt_s: f64,
        evaluations: u64,
        work_units: u64,
        elapsed_ns: u64,
    },
    Error {
        error: SyncBlockError,
        evaluations: u64,
        work_units: u64,
        diag: Option<BlockStepDiagnostic>,
        elapsed_ns: u64,
    },
}

struct BlockTileSlot {
    block: usize,
    is_looped: bool,
    candidates: Vec<Box<dyn Any + Send + Sync>>,
    work: Option<Box<BlockWork>>,
    outcome: Option<BlockTileOutcome>,
}

struct BlockTileReadCtx<'a> {
    nodes: Vec<&'a dyn SyncNode>,
    accepted: Vec<&'a (dyn Any + Send + Sync)>,
}

struct WaveBlockKernel<'a> {
    names: &'a [String],
    layouts: &'a [PortLayout],
    drivers: &'a [Driver],
    blocks: &'a [Block],
    boundary_values: &'a [Vec<f64>],
    input_start: &'a [usize],
    output_start: &'a [usize],
    input_owner: &'a [usize],
    input_group: &'a [usize],
    input_label: &'a [String],
    input_is_temperature: &'a [bool],
    input_is_energy_rate: &'a [bool],
    group_count: usize,
    accepted_inputs: &'a [f64],
    global_inputs: &'a [f64],
    global_outputs: &'a [f64],
    config: SolveConfig,
    block_precisions: &'a [BlockPrecision],
    dt_s: f64,
    block_timing_enabled: bool,
    tile_ctx: Vec<BlockTileReadCtx<'a>>,
    tile_slots: Vec<Mutex<BlockTileSlot>>,
}

impl<'a> WaveBlockKernel<'a> {
    fn names_of(&self, nodes: &[usize]) -> Vec<String> {
        nodes.iter().map(|&n| self.names[n].clone()).collect()
    }

    #[inline]
    fn quantize_block_input(&self, prec: BlockPrecision, index: usize, value: f64) -> f64 {
        if prec == BlockPrecision::F64 {
            return value;
        }
        let q = prec.quantize_wire(value);
        if self.input_is_temperature[index] && !(q > 0.0) {
            value
        } else {
            q
        }
    }

    fn shorter_check(&self, node: usize, shorter: f64) -> Result<f64, SyncBlockError> {
        if shorter > 0.0 && shorter < self.dt_s {
            Ok(shorter)
        } else {
            Err(SyncBlockError::Contract {
                node: self.names[node].clone(),
                violation: ContractViolation::Step { dt_s: shorter },
            })
        }
    }

    fn run_acyclic_tile(
        &self,
        slot: &mut BlockTileSlot,
        ctx: &BlockTileReadCtx<'a>,
        cx: &Cx<'_>,
    ) -> ControlFlow<Cancelled, BlockTileOutcome> {
        let block_idx = slot.block;
        let block = &self.blocks[block_idx];
        let start_time = self.block_timing_enabled.then(std::time::Instant::now);
        let mut local_outputs = Vec::with_capacity(block.nodes.len());
        let mut receipts = Vec::with_capacity(block.nodes.len());
        let mut evaluations = 0_u64;
        let mut work_units = 0_u64;

        for (pos, &node) in block.nodes.iter().enumerate() {
            if cx.checkpoint().is_err() {
                return ControlFlow::Break(Cancelled);
            }
            let in_range = self.input_start[node]..self.input_start[node + 1];
            let out_len = self.output_start[node + 1] - self.output_start[node];
            let mut out_buf = vec![0.0_f64; out_len];
            evaluations = evaluations.saturating_add(1);
            work_units = work_units.saturating_add(in_range.len().max(1) as u64);
            match ctx.nodes[pos].propose_sync(
                ctx.accepted[pos],
                self.dt_s,
                &self.global_inputs[in_range],
                slot.candidates[pos].as_mut(),
                &mut out_buf,
                cx,
            ) {
                Ok(Proposal::Step(receipt)) => {
                    local_outputs.push(out_buf);
                    receipts.push(receipt);
                }
                Ok(Proposal::Shorten { dt_s: shorter }) => {
                    let elapsed_ns = start_time.map_or(0, |s| {
                        u64::try_from(s.elapsed().as_nanos()).unwrap_or(u64::MAX)
                    });
                    return ControlFlow::Continue(match self.shorter_check(node, shorter) {
                        Ok(dt) => BlockTileOutcome::Shorten {
                            dt_s: dt,
                            evaluations,
                            work_units,
                            elapsed_ns,
                        },
                        Err(error) => BlockTileOutcome::Error {
                            error,
                            evaluations,
                            work_units,
                            diag: None,
                            elapsed_ns,
                        },
                    });
                }
                Err(error) => {
                    if cx.is_cancel_requested() {
                        return ControlFlow::Break(Cancelled);
                    }
                    let elapsed_ns = start_time.map_or(0, |s| {
                        u64::try_from(s.elapsed().as_nanos()).unwrap_or(u64::MAX)
                    });
                    return ControlFlow::Continue(BlockTileOutcome::Error {
                        error: SyncBlockError::Component {
                            node: self.names[node].clone(),
                            phase: Phase::Propose,
                            error,
                        },
                        evaluations,
                        work_units,
                        diag: None,
                        elapsed_ns,
                    });
                }
            }
        }

        let elapsed_ns = start_time.map_or(0, |s| {
            u64::try_from(s.elapsed().as_nanos()).unwrap_or(u64::MAX)
        });
        ControlFlow::Continue(BlockTileOutcome::Done {
            iterations: 0,
            evaluations,
            work_units,
            diag: BlockStepDiagnostic {
                block: block_idx,
                mode: BlockSolveMode::OrderedSweep,
                iterations: 0,
                evaluations,
                residual_l2: 0.0,
                residual_linf: 0.0,
            },
            local_inputs: None,
            local_outputs,
            receipts,
            allowances: None,
            elapsed_ns,
        })
    }

    #[allow(
        clippy::too_many_lines,
        clippy::neg_cmp_op_on_partial_ord,
        clippy::float_cmp
    )]
    fn run_looped_tile(
        &self,
        slot: &mut BlockTileSlot,
        ctx: &BlockTileReadCtx<'a>,
        cx: &Cx<'_>,
    ) -> ControlFlow<Cancelled, BlockTileOutcome> {
        let block_idx = slot.block;
        let block = &self.blocks[block_idx];
        let unknowns = &block.unknowns;
        let nodes = &block.nodes;
        let work = slot
            .work
            .as_mut()
            .expect("parallel looped block carries BlockWork");
        let start_time = self.block_timing_enabled.then(std::time::Instant::now);

        let mut local_inputs: Vec<Vec<f64>> = nodes
            .iter()
            .map(|&n| self.global_inputs[self.input_start[n]..self.input_start[n + 1]].to_vec())
            .collect();
        let mut local_outputs: Vec<Vec<f64>> = nodes
            .iter()
            .map(|&n| vec![0.0_f64; self.output_start[n + 1] - self.output_start[n]])
            .collect();
        let mut receipts: Vec<Receipt> = vec![Receipt::lossless(0.0, 0.0); nodes.len()];

        let unknown_loc: Vec<(usize, usize)> = unknowns
            .iter()
            .map(|&index| {
                let owner = self.input_owner[index];
                let pos = nodes
                    .binary_search(&owner)
                    .expect("unknown owner belongs to block");
                (pos, index - self.input_start[owner])
            })
            .collect();

        for (row, &index) in unknowns.iter().enumerate() {
            let start = self.accepted_inputs[index];
            if self.input_is_temperature[index] && !(start.is_finite() && start > 0.0) {
                let elapsed_ns = start_time.map_or(0, |s| {
                    u64::try_from(s.elapsed().as_nanos()).unwrap_or(u64::MAX)
                });
                return ControlFlow::Continue(BlockTileOutcome::Error {
                    error: SyncBlockError::GuessRequired {
                        port: self.input_label[index].clone(),
                    },
                    evaluations: 0,
                    work_units: 0,
                    diag: None,
                    elapsed_ns,
                });
            }
            let (pos, local) = unknown_loc[row];
            local_inputs[pos][local] = start;
        }

        work.group_scale.resize(self.group_count, 0.0);
        work.rounding.fill(0.0);
        work.allowance.fill(0.0);

        let can_backtrack = ctx.nodes.iter().any(|n| n.class() == Class::Smooth)
            && ctx
                .nodes
                .iter()
                .all(|n| matches!(n.class(), Class::ExactLinear | Class::Smooth));
        let can_picard_recover =
            !can_backtrack && ctx.nodes.iter().any(|n| n.class() == Class::NonSmooth);

        let BlockWork {
            residual,
            update_start,
            rounding,
            allowance,
            group_scale,
            gradient,
            condensed,
            col_active_readers,
            col_active_ranges,
            entry_static_linear,
            readers,
            slots,
            varying,
            varying_terms,
            affine,
            kept_dt_s,
            linear_core_cached,
            linear_slopes_len,
            dynamic_cols,
            dynamic_col_ranges,
            dynamic_entries,
            dynamic_slots,
            dynamic_slot_base,
            dynamic_scratch,
            kept_linear_dt_s,
            slopes,
            floor,
            carried,
            scale,
            kind_rounding,
            fp_current: search_scale,
            fp_image: search_floor,
            fp_next: correction,
            ..
        } = work.as_mut();
        let affine = *affine;
        let linear_core_cached = *linear_core_cached;

        let widest_in = local_inputs.iter().map(Vec::len).max().unwrap_or(0);
        let widest_out = local_outputs.iter().map(Vec::len).max().unwrap_or(0);
        let mut scratch_direction = vec![0.0_f64; widest_in];
        let mut scratch_outputs = vec![0.0_f64; widest_out];

        let mut evaluations = 0_u64;
        let mut work_units = 0_u64;
        let mut iterations = 0_u32;
        let mut kept_used = false;
        let mut assembled = false;
        let mut update_fraction = 0.0_f64;
        let mut preceding_merit = 0.0_f64;
        const MAX_WATCHDOG_STEPS: u8 = 2;
        let mut watchdog_steps = 0_u8;
        let mut watchdog_prev_merit = 0.0_f64;
        let mut first_refusal: Option<SyncBlockError> = None;

        let read_output_from = |local_outs: &[Vec<f64>], global_out: usize| -> f64 {
            let pos = nodes.partition_point(|&n| self.output_start[n] <= global_out);
            if pos > 0 {
                let n = nodes[pos - 1];
                let start = self.output_start[n];
                let end = self.output_start[n + 1];
                if global_out < end {
                    return local_outs[pos - 1][global_out - start];
                }
            }
            self.global_outputs[global_out]
        };

        let update_merit_local = |local_ins: &[Vec<f64>],
                                  local_outs: &[Vec<f64>],
                                  scale_s: &[f64],
                                  floor_s: &[f64]|
         -> f64 {
            let mut merit = 0.0_f64;
            for (row, &index) in unknowns.iter().enumerate() {
                let target = self.drivers[index]
                    .value_with(|g| read_output_from(local_outs, g), self.boundary_values);
                let (pos, local) = unknown_loc[row];
                let res = local_ins[pos][local] - target;
                if !res.is_finite() {
                    return f64::INFINITY;
                }
                if scale_s[row] > 0.0 {
                    let size = (res.abs() - floor_s[row]).max(0.0) / scale_s[row];
                    if !size.is_finite() {
                        return f64::INFINITY;
                    }
                    merit = merit.max(size);
                }
            }
            merit
        };

        let prec = self.block_precisions[block_idx];
        let eps = prec.epsilon();
        let rel_tol = self.config.relative_tolerance.max(ROUNDING_UNITS * eps);

        let carried_beyond_local = |local_ins: &[Vec<f64>],
                                    local_outs: &[Vec<f64>],
                                    residual_s: &[f64],
                                    slopes_s: &[(usize, usize, f64)],
                                    scale_s: &[f64],
                                    kind_rounding_s: &[f64],
                                    power_scale: f64,
                                    floor_s: &mut [f64],
                                    carried_s: &mut [f64]|
         -> Option<usize> {
            floor_s.fill(0.0);
            carried_s.fill(0.0);
            for &(row, column, through) in slopes_s {
                let (pos, local) = unknown_loc[column];
                floor_s[row] += (through * local_ins[pos][local]).abs();
            }
            for (row, &index) in unknowns.iter().enumerate() {
                let (pos, local) = unknown_loc[row];
                let own = local_ins[pos][local].abs().max(
                    self.drivers[index]
                        .magnitude_with(|g| read_output_from(local_outs, g), self.boundary_values),
                );
                floor_s[row] = self.config.absolute_tolerance
                    + ROUNDING_UNITS * eps * (floor_s[row] + own);
                if self.input_is_energy_rate[index] {
                    floor_s[row] += ROUNDING_UNITS * eps * power_scale;
                }
                floor_s[row] += kind_rounding_s[row];
            }
            for &(row, column, through) in slopes_s {
                let above = residual_s[column].abs() - floor_s[column];
                if above > 0.0 {
                    carried_s[row] += through.abs() * above;
                }
            }
            let mut moved = None;
            let mut furthest = 0.0_f64;
            for row in 0..unknowns.len() {
                let allowed = rel_tol * scale_s[row] + floor_s[row];
                let excess = carried_s[row] - allowed;
                if !(excess <= 0.0) && !(excess <= furthest) {
                    moved = Some(row);
                    furthest = excess;
                }
            }
            let moved = moved?;
            carried_s.fill(0.0);
            for &(row, column, through) in slopes_s {
                if row == moved {
                    carried_s[column] +=
                        through.abs() * (residual_s[column].abs() - floor_s[column]);
                }
            }
            let mut open = moved;
            let mut largest = 0.0_f64;
            for (column, &part) in carried_s.iter().enumerate() {
                if part > largest {
                    largest = part;
                    open = column;
                }
            }
            Some(open)
        };

        let elapsed = || {
            start_time.map_or(0, |s| {
                u64::try_from(s.elapsed().as_nanos()).unwrap_or(u64::MAX)
            })
        };

        let backtrack_local = |local_inputs: &mut [Vec<f64>],
                               update_start: &[f64],
                               correction: &[f64],
                               update_fraction: &mut f64,
                               iterations: &mut u32|
         -> bool {
            if *iterations >= self.config.max_iterations {
                return false;
            }
            *update_fraction *= 0.5;
            if update_start
                .iter()
                .zip(correction.iter())
                .all(|(&from, &step)| from + *update_fraction * step == from)
            {
                return false;
            }
            for ((&(pos, local), &from), &step) in unknown_loc
                .iter()
                .zip(update_start.iter())
                .zip(correction.iter())
            {
                local_inputs[pos][local] = from + *update_fraction * step;
            }
            *iterations += 1;
            true
        };

        loop {
            loop {
                if cx.checkpoint().is_err() {
                    return ControlFlow::Break(Cancelled);
                }
                let mut refused: Option<SyncBlockError> = None;
                for (pos, &node) in nodes.iter().enumerate() {
                    evaluations = evaluations.saturating_add(1);
                    work_units = work_units.saturating_add(local_inputs[pos].len().max(1) as u64);
                    match ctx.nodes[pos].propose_sync(
                        ctx.accepted[pos],
                        self.dt_s,
                        &local_inputs[pos],
                        slot.candidates[pos].as_mut(),
                        &mut local_outputs[pos],
                        cx,
                    ) {
                        Ok(Proposal::Step(receipt)) => {
                            receipts[pos] = receipt;
                        }
                        Ok(Proposal::Shorten { dt_s: shorter }) => {
                            return ControlFlow::Continue(
                                match self.shorter_check(node, shorter) {
                                    Ok(dt) => BlockTileOutcome::Shorten {
                                        dt_s: dt,
                                        evaluations,
                                        work_units,
                                        elapsed_ns: elapsed(),
                                    },
                                    Err(error) => BlockTileOutcome::Error {
                                        error,
                                        evaluations,
                                        work_units,
                                        diag: None,
                                        elapsed_ns: elapsed(),
                                    },
                                },
                            );
                        }
                        Err(error) => {
                            if cx.is_cancel_requested() {
                                return ControlFlow::Break(Cancelled);
                            }
                            refused = Some(SyncBlockError::Component {
                                node: self.names[node].clone(),
                                phase: Phase::Propose,
                                error,
                            });
                            break;
                        }
                    }
                }
                if let Some(error) = refused {
                    let is_propose = matches!(
                        error,
                        SyncBlockError::Component {
                            phase: Phase::Propose,
                            ..
                        }
                    );
                    if can_picard_recover
                        && update_fraction > 0.5
                        && is_propose
                        && iterations < self.config.max_iterations
                    {
                        first_refusal = Some(error);
                        for (row, &(pos, local)) in unknown_loc.iter().enumerate() {
                            local_inputs[pos][local] = update_start[row];
                        }
                        update_fraction = 0.5;
                        iterations += 1;
                        continue;
                    }
                    if !can_backtrack || update_fraction == 0.0 || !is_propose {
                        let out_err = if can_picard_recover && is_propose {
                            first_refusal.unwrap_or(error)
                        } else {
                            error
                        };
                        return ControlFlow::Continue(BlockTileOutcome::Error {
                            error: out_err,
                            evaluations,
                            work_units,
                            diag: None,
                            elapsed_ns: elapsed(),
                        });
                    }
                    let first = first_refusal.take().unwrap_or(error);
                    if watchdog_steps > 0 {
                        watchdog_steps = 0;
                        assembled = false;
                        rounding.fill(0.0);
                    }
                    if !backtrack_local(
                        &mut local_inputs,
                        update_start,
                        correction,
                        &mut update_fraction,
                        &mut iterations,
                    ) {
                        return ControlFlow::Continue(BlockTileOutcome::Error {
                            error: first,
                            evaluations,
                            work_units,
                            diag: None,
                            elapsed_ns: elapsed(),
                        });
                    }
                    first_refusal = Some(first);
                } else {
                    break;
                }
            }
            let trial_merit = if !can_backtrack || update_fraction == 0.0 {
                0.0
            } else {
                update_merit_local(&local_inputs, &local_outputs, search_scale, search_floor)
            };
            let decreases = !can_backtrack
                || update_fraction == 0.0
                || trial_merit <= (1.0 - 1.0e-4 * update_fraction) * preceding_merit;

            group_scale.fill(0.0);
            for (row, &index) in unknowns.iter().enumerate() {
                let driver = &self.drivers[index];
                let target = driver.value_with(
                    |g| read_output_from(&local_outputs, g),
                    self.boundary_values,
                );
                let (pos, local) = unknown_loc[row];
                let inp = local_inputs[pos][local];
                residual[row] = inp - target;
                if can_picard_recover {
                    update_start[row] = target;
                }
                let group = self.input_group[index];
                let own = inp.abs();
                let terms = driver.magnitude_with(
                    |g| read_output_from(&local_outputs, g),
                    self.boundary_values,
                );
                group_scale[group] = group_scale[group].max(own).max(terms);
                scale[row] = own.max(terms);
            }

            // Block power scale across this block's nodes.
            let mut power_scale = 0.0_f64;
            for (pos, &node) in nodes.iter().enumerate() {
                for (port, spec) in ctx.nodes[pos].ports().iter().enumerate() {
                    if !matches!(spec.carrier(), Carrier::Power(_)) {
                        continue;
                    }
                    let received = self.layouts[node].input_range(port);
                    let returned = self.layouts[node].output_range(port);
                    let power = power_pairing_scale(
                        spec,
                        &local_inputs[pos][received],
                        &local_outputs[pos][returned],
                    );
                    power_scale = power_scale.max(power);
                }
            }

            if assembled {
                floor.fill(0.0);
                for &(row, column, through) in slopes.iter() {
                    let (pos, local) = unknown_loc[column];
                    floor[row] += (through * local_inputs[pos][local]).abs();
                }
                for (r, &cur) in rounding.iter_mut().zip(floor.iter()) {
                    *r = r.max(cur);
                }
            }

            let mut worst = (0_usize, 0.0_f64);
            let mut converged = true;
            for (row, &index) in unknowns.iter().enumerate() {
                allowance[row] =
                    self.config.absolute_tolerance + ROUNDING_UNITS * eps * rounding[row];
                if self.input_is_energy_rate[index] {
                    allowance[row] += ROUNDING_UNITS * eps * power_scale;
                }
                if prec != BlockPrecision::F64 {
                    allowance[row] += ROUNDING_UNITS * eps * scale[row];
                }
                kind_rounding[row] = 0.0;
                let taken_at = allowance[row];
                scale[row] = group_scale[self.input_group[index]];
                let allowed = rel_tol * scale[row] + taken_at;
                let excess = residual[row].abs() - allowed;
                if !(excess <= 0.0) {
                    converged = false;
                    if !(excess <= worst.1) {
                        worst = (row, excess);
                    }
                }
            }

            let mut judged_below = false;
            if converged {
                if residual.iter().all(|value| *value == 0.0) {
                    // Exact fixed point needs no slopes.
                } else if assembled {
                    if let Some(open) = carried_beyond_local(
                        &local_inputs,
                        &local_outputs,
                        residual,
                        slopes,
                        scale,
                        kind_rounding,
                        power_scale,
                        floor,
                        carried,
                    ) {
                        converged = false;
                        worst.0 = open;
                    }
                } else {
                    converged = false;
                    judged_below = true;
                }
            }

            if converged {
                let l2 = residual.iter().map(|r| r * r).sum::<f64>().sqrt();
                let linf = residual.iter().fold(0.0_f64, |acc, &r| acc.max(r.abs()));
                return ControlFlow::Continue(BlockTileOutcome::Done {
                    iterations,
                    evaluations,
                    work_units,
                    diag: BlockStepDiagnostic {
                        block: block_idx,
                        mode: BlockSolveMode::InterfaceNewton,
                        iterations,
                        evaluations,
                        residual_l2: l2,
                        residual_linf: linf,
                    },
                    local_inputs: Some(local_inputs),
                    local_outputs,
                    receipts,
                    allowances: Some(allowance.clone()),
                    elapsed_ns: elapsed(),
                });
            }
            if decreases {
                watchdog_steps = 0;
            } else {
                const WATCHDOG_MERIT_CAP: f64 = 100.0;
                let explosive = trial_merit > WATCHDOG_MERIT_CAP * preceding_merit.max(1.0);
                let watchdog_progress =
                    watchdog_steps == 0 || trial_merit <= 0.5 * watchdog_prev_merit;
                let allow_watchdog = update_fraction == 1.0
                    && trial_merit.is_finite()
                    && !explosive
                    && watchdog_steps < MAX_WATCHDOG_STEPS
                    && watchdog_progress
                    && iterations + 1 < self.config.max_iterations;
                if allow_watchdog {
                    watchdog_steps += 1;
                    watchdog_prev_merit = trial_merit;
                } else {
                    if watchdog_steps > 0 {
                        watchdog_steps = 0;
                        assembled = false;
                        rounding.fill(0.0);
                    }
                    if backtrack_local(
                        &mut local_inputs,
                        update_start,
                        correction,
                        &mut update_fraction,
                        &mut iterations,
                    ) {
                        continue;
                    }
                    if let Some(error) = first_refusal {
                        return ControlFlow::Continue(BlockTileOutcome::Error {
                            error,
                            evaluations,
                            work_units,
                            diag: None,
                            elapsed_ns: elapsed(),
                        });
                    }
                    return ControlFlow::Continue(BlockTileOutcome::Error {
                        error: SyncBlockError::NotConverged {
                            nodes: self.names_of(nodes),
                            iterations,
                            worst: self.input_label[unknowns[worst.0]].clone(),
                            residual: residual[worst.0],
                        },
                        evaluations,
                        work_units,
                        diag: None,
                        elapsed_ns: elapsed(),
                    });
                }
            }

            if iterations >= self.config.max_iterations && !judged_below {
                let l2 = residual.iter().map(|r| r * r).sum::<f64>().sqrt();
                let linf = residual.iter().fold(0.0_f64, |acc, &r| acc.max(r.abs()));
                return ControlFlow::Continue(BlockTileOutcome::Error {
                    error: SyncBlockError::NotConverged {
                        nodes: self.names_of(nodes),
                        iterations,
                        worst: self.input_label[unknowns[worst.0]].clone(),
                        residual: residual[worst.0],
                    },
                    evaluations,
                    work_units,
                    diag: Some(BlockStepDiagnostic {
                        block: block_idx,
                        mode: BlockSolveMode::InterfaceNewton,
                        iterations,
                        evaluations,
                        residual_l2: l2,
                        residual_linf: linf,
                    }),
                    elapsed_ns: elapsed(),
                });
            }

            rounding.fill(0.0);
            if affine && !kept_used && kept_dt_s.to_bits() == self.dt_s.to_bits() {
                kept_used = true;
                for &(row, column, through) in slopes.iter() {
                    let (pos, local) = unknown_loc[column];
                    rounding[row] += (through * local_inputs[pos][local]).abs();
                }
            } else {
                *kept_dt_s = f64::NAN;
                for (row, terms) in varying.iter() {
                    self.drivers[unknowns[*row]]
                        .gradient_with(|g| read_output_from(&local_outputs, g), gradient);
                    for (&reader, &(_, slope)) in
                        varying_terms[terms.clone()].iter().zip(gradient.iter())
                    {
                        if reader != usize::MAX {
                            readers[reader].2 = slope;
                        }
                    }
                }
                if linear_core_cached && kept_linear_dt_s.to_bits() == self.dt_s.to_bits() {
                    slopes.truncate(*linear_slopes_len);
                    for (&slot, &base) in dynamic_slots.iter().zip(dynamic_slot_base.iter()) {
                        condensed.set_slot(slot, base);
                    }
                    for &(row, col, through) in slopes.iter() {
                        let (pos, local) = unknown_loc[col];
                        rounding[row] += (through * local_inputs[pos][local]).abs();
                    }
                    for (d_idx, &column) in dynamic_cols.iter().enumerate() {
                        let (pos, local) = unknown_loc[column];
                        let node = nodes[pos];
                        let in_len = local_inputs[pos].len();
                        let width = local_outputs[pos].len();
                        let dir = &mut scratch_direction[..in_len];
                        dir.fill(0.0);
                        dir[local] = 1.0;
                        if let Err(error) = ctx.nodes[pos].jvp_sync(
                            ctx.accepted[pos],
                            self.dt_s,
                            &local_inputs[pos],
                            dir,
                            &mut scratch_outputs[..width],
                            cx,
                        ) {
                            if cx.is_cancel_requested() {
                                return ControlFlow::Break(Cancelled);
                            }
                            return ControlFlow::Continue(BlockTileOutcome::Error {
                                error: SyncBlockError::Component {
                                    node: self.names[node].clone(),
                                    phase: Phase::Propose,
                                    error,
                                },
                                evaluations,
                                work_units,
                                diag: None,
                                elapsed_ns: elapsed(),
                            });
                        }
                        let inp_val = local_inputs[pos][local];
                        for &(r_idx, slot) in &dynamic_entries[dynamic_col_ranges[d_idx].clone()] {
                            let (row, offset, slope) = readers[r_idx];
                            let through = slope * scratch_outputs[offset];
                            condensed.subtract(slot, through);
                            rounding[row] += (through * inp_val).abs();
                            slopes.push((row, column, through));
                        }
                    }
                } else if linear_core_cached {
                    *kept_linear_dt_s = f64::NAN;
                    *linear_slopes_len = 0;
                    slopes.clear();
                    dynamic_scratch.clear();
                    condensed.clear();
                    for (column, &(pos, local)) in unknown_loc.iter().enumerate() {
                        let active_range = col_active_ranges[column].clone();
                        if active_range.is_empty() {
                            continue;
                        }
                        let node = nodes[pos];
                        let in_len = local_inputs[pos].len();
                        let width = local_outputs[pos].len();
                        let dir = &mut scratch_direction[..in_len];
                        dir.fill(0.0);
                        dir[local] = 1.0;
                        if let Err(error) = ctx.nodes[pos].jvp_sync(
                            ctx.accepted[pos],
                            self.dt_s,
                            &local_inputs[pos],
                            dir,
                            &mut scratch_outputs[..width],
                            cx,
                        ) {
                            if cx.is_cancel_requested() {
                                return ControlFlow::Break(Cancelled);
                            }
                            return ControlFlow::Continue(BlockTileOutcome::Error {
                                error: SyncBlockError::Component {
                                    node: self.names[node].clone(),
                                    phase: Phase::Propose,
                                    error,
                                },
                                evaluations,
                                work_units,
                                diag: None,
                                elapsed_ns: elapsed(),
                            });
                        }
                        for e in active_range {
                            let r_idx = col_active_readers[e];
                            let (row, offset, slope) = readers[r_idx];
                            let through = slope * scratch_outputs[offset];
                            let slot = slots[e];
                            if entry_static_linear[e] {
                                condensed.subtract(slot, through);
                                slopes.push((row, column, through));
                            } else {
                                dynamic_scratch.push((row, column, slot, through));
                            }
                        }
                    }
                    let n_lin = slopes.len();
                    for (&slot, base) in dynamic_slots.iter().zip(dynamic_slot_base.iter_mut()) {
                        *base = condensed.slot_value(slot);
                    }
                    for &(row, column, slot, through) in dynamic_scratch.iter() {
                        condensed.subtract(slot, through);
                        slopes.push((row, column, through));
                    }
                    for &(row, col, through) in slopes.iter() {
                        let (pos, local) = unknown_loc[col];
                        rounding[row] += (through * local_inputs[pos][local]).abs();
                    }
                    if !condensed.factor() {
                        return ControlFlow::Continue(BlockTileOutcome::Error {
                            error: SyncBlockError::Singular {
                                nodes: self.names_of(nodes),
                            },
                            evaluations,
                            work_units,
                            diag: None,
                            elapsed_ns: elapsed(),
                        });
                    }
                    *linear_slopes_len = n_lin;
                    *kept_linear_dt_s = self.dt_s;
                } else {
                    slopes.clear();
                    condensed.clear();
                    for (column, &(pos, local)) in unknown_loc.iter().enumerate() {
                        let active_range = col_active_ranges[column].clone();
                        if active_range.is_empty() {
                            continue;
                        }
                        let node = nodes[pos];
                        let in_len = local_inputs[pos].len();
                        let width = local_outputs[pos].len();
                        let dir = &mut scratch_direction[..in_len];
                        dir.fill(0.0);
                        dir[local] = 1.0;
                        if let Err(error) = ctx.nodes[pos].jvp_sync(
                            ctx.accepted[pos],
                            self.dt_s,
                            &local_inputs[pos],
                            dir,
                            &mut scratch_outputs[..width],
                            cx,
                        ) {
                            if cx.is_cancel_requested() {
                                return ControlFlow::Break(Cancelled);
                            }
                            return ControlFlow::Continue(BlockTileOutcome::Error {
                                error: SyncBlockError::Component {
                                    node: self.names[node].clone(),
                                    phase: Phase::Propose,
                                    error,
                                },
                                evaluations,
                                work_units,
                                diag: None,
                                elapsed_ns: elapsed(),
                            });
                        }
                        let inp_val = local_inputs[pos][local];
                        for e in active_range {
                            let (row, offset, slope) = readers[col_active_readers[e]];
                            let through = slope * scratch_outputs[offset];
                            condensed.subtract(slots[e], through);
                            rounding[row] += (through * inp_val).abs();
                            slopes.push((row, column, through));
                        }
                    }
                    if !condensed.factor() {
                        return ControlFlow::Continue(BlockTileOutcome::Error {
                            error: SyncBlockError::Singular {
                                nodes: self.names_of(nodes),
                            },
                            evaluations,
                            work_units,
                            diag: None,
                            elapsed_ns: elapsed(),
                        });
                    }
                }
                if affine {
                    *kept_dt_s = self.dt_s;
                }
            }

            assembled = true;
            if judged_below {
                let Some(open) = carried_beyond_local(
                    &local_inputs,
                    &local_outputs,
                    residual,
                    slopes,
                    scale,
                    kind_rounding,
                    power_scale,
                    floor,
                    carried,
                ) else {
                    // All nodes in parallel looped blocks declare PortTangent, so
                    // differencing never overwrote candidates.
                    let mut told_vec = Vec::with_capacity(unknowns.len());
                    for (row, &index) in unknowns.iter().enumerate() {
                        let mut told =
                            self.config.absolute_tolerance + ROUNDING_UNITS * eps * rounding[row];
                        if self.input_is_energy_rate[index] {
                            told += ROUNDING_UNITS * eps * power_scale;
                        }
                        if prec != BlockPrecision::F64 {
                            told += ROUNDING_UNITS * eps * scale[row];
                        }
                        told += kind_rounding[row];
                        told_vec.push(told);
                    }
                    let l2 = residual.iter().map(|r| r * r).sum::<f64>().sqrt();
                    let linf = residual.iter().fold(0.0_f64, |acc, &r| acc.max(r.abs()));
                    return ControlFlow::Continue(BlockTileOutcome::Done {
                        iterations,
                        evaluations,
                        work_units,
                        diag: BlockStepDiagnostic {
                            block: block_idx,
                            mode: BlockSolveMode::InterfaceNewton,
                            iterations,
                            evaluations,
                            residual_l2: l2,
                            residual_linf: linf,
                        },
                        local_inputs: Some(local_inputs),
                        local_outputs,
                        receipts,
                        allowances: Some(told_vec),
                        elapsed_ns: elapsed(),
                    });
                };
                if iterations >= self.config.max_iterations {
                    let l2 = residual.iter().map(|r| r * r).sum::<f64>().sqrt();
                    let linf = residual.iter().fold(0.0_f64, |acc, &r| acc.max(r.abs()));
                    return ControlFlow::Continue(BlockTileOutcome::Error {
                        error: SyncBlockError::NotConverged {
                            nodes: self.names_of(nodes),
                            iterations,
                            worst: self.input_label[unknowns[open]].clone(),
                            residual: residual[open],
                        },
                        evaluations,
                        work_units,
                        diag: Some(BlockStepDiagnostic {
                            block: block_idx,
                            mode: BlockSolveMode::InterfaceNewton,
                            iterations,
                            evaluations,
                            residual_l2: l2,
                            residual_linf: linf,
                        }),
                        elapsed_ns: elapsed(),
                    });
                }
            }

            iterations += 1;
            for value in residual.iter_mut() {
                *value = -*value;
            }
            if !condensed.solve(residual) {
                if watchdog_steps > 0 {
                    watchdog_steps = 0;
                    assembled = false;
                    rounding.fill(0.0);
                    if backtrack_local(
                        &mut local_inputs,
                        update_start,
                        correction,
                        &mut update_fraction,
                        &mut iterations,
                    ) {
                        continue;
                    }
                }
                return ControlFlow::Continue(BlockTileOutcome::Error {
                    error: SyncBlockError::Singular {
                        nodes: self.names_of(nodes),
                    },
                    evaluations,
                    work_units,
                    diag: None,
                    elapsed_ns: elapsed(),
                });
            }
            if can_backtrack && watchdog_steps == 0 {
                for (row, &index) in unknowns.iter().enumerate() {
                    let (pos, local) = unknown_loc[row];
                    let mut wire_scale = if scale[row] > 0.0 {
                        scale[row].max(residual[row].abs())
                    } else {
                        0.0
                    };
                    if self.input_is_energy_rate[index] {
                        wire_scale = wire_scale.max(power_scale);
                    }
                    search_scale[row] = wire_scale;
                    search_floor[row] = self.config.absolute_tolerance
                        + ROUNDING_UNITS * eps * search_scale[row]
                        + ROUNDING_UNITS * eps * rounding[row];
                    if self.input_is_energy_rate[index] {
                        search_floor[row] += ROUNDING_UNITS * eps * power_scale;
                    }
                    update_start[row] = local_inputs[pos][local];
                }
                preceding_merit =
                    update_merit_local(&local_inputs, &local_outputs, search_scale, search_floor);
                correction.copy_from_slice(residual);
            }
            for (row, &(pos, local)) in unknown_loc.iter().enumerate() {
                let index = unknowns[row];
                local_inputs[pos][local] = self.quantize_block_input(
                    prec,
                    index,
                    local_inputs[pos][local] + residual[row],
                );
            }
            update_fraction = 1.0;
            first_refusal = None;
        }
    }
}

impl TileKernel for WaveBlockKernel<'_> {
    type Out = ();

    fn tiles(&self) -> TilePlan {
        TilePlan::new("fs-system-wave-blocks", self.tile_slots.len() as u64)
    }

    fn run(&self, tile: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, ()> {
        if cx.checkpoint().is_err() {
            return ControlFlow::Break(Cancelled);
        }
        let idx = tile as usize;
        let mut slot = self.tile_slots[idx].lock().expect("wave tile slot");
        let outcome = if slot.is_looped {
            self.run_looped_tile(&mut slot, &self.tile_ctx[idx], cx)?
        } else {
            self.run_acyclic_tile(&mut slot, &self.tile_ctx[idx], cx)?
        };
        slot.outcome = Some(outcome);
        ControlFlow::Continue(())
    }
}

/// Per-node audit payload written by [`AuditWaveKernel`].
struct AuditTileSlot {
    defect_j: f64,
    port_energy: Vec<f64>,
    port_entropy: Vec<f64>,
    port_mass: Vec<f64>,
    port_carried: Vec<Vec<f64>>,
    mass_audit: Option<MassStepAudit>,
    entropy_audit: Option<EntropyStepAudit>,
    carried_audits: Vec<Option<CarriedStepAudit>>,
}

/// Fixed-shape reduction payload for [`AuditWaveKernel`]: folds
/// [`AccountStepReduction`] up `fs-exec`'s deterministic tree while keeping the
/// lowest-index audit error if any component failed.
struct AuditReduceOut {
    accounts: AccountStepReduction,
    first_error: Option<(usize, SyncBlockError)>,
}

impl Reduce for AuditReduceOut {
    fn identity() -> Self {
        Self {
            accounts: AccountStepReduction::identity(),
            first_error: None,
        }
    }

    fn merge(self, other: Self) -> Self {
        let first_error = match (self.first_error, other.first_error) {
            (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
            (a, b) => a.or(b),
        };
        Self {
            accounts: self.accounts.merge(other.accounts),
            first_error,
        }
    }
}

struct AuditWaveKernel<'a> {
    names: &'a [String],
    sync_nodes: Vec<&'a dyn SyncNode>,
    accepted: Vec<&'a (dyn Any + Send + Sync)>,
    candidate: Vec<&'a (dyn Any + Send + Sync)>,
    layouts: &'a [PortLayout],
    input_start: &'a [usize],
    output_start: &'a [usize],
    inputs: &'a [f64],
    outputs: &'a [f64],
    receipts: &'a [Receipt],
    has_streams: Vec<bool>,
    carried_counts: Vec<usize>,
    dt_s: f64,
    slots: Vec<Mutex<Option<AuditTileSlot>>>,
}

impl TileKernel for AuditWaveKernel<'_> {
    type Out = AuditReduceOut;

    fn tiles(&self) -> TilePlan {
        TilePlan::new("fs-system-audit-wave", self.sync_nodes.len() as u64)
    }

    #[allow(clippy::too_many_lines)]
    fn run(&self, tile: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, AuditReduceOut> {
        if cx.checkpoint().is_err() {
            return ControlFlow::Break(Cancelled);
        }
        let node = tile as usize;
        let sync_node = self.sync_nodes[node];
        let old = self.accepted[node];
        let new = self.candidate[node];
        let measure_err = |error: SyncOwnerError| {
            (
                node,
                SyncBlockError::Component {
                    node: self.names[node].clone(),
                    phase: Phase::Measure,
                    error,
                },
            )
        };
        let stored_old = match sync_node.stored_energy_j_sync(old) {
            Ok(v) => v,
            Err(e) => {
                return ControlFlow::Continue(AuditReduceOut {
                    accounts: AccountStepReduction::identity(),
                    first_error: Some(measure_err(e)),
                });
            }
        };
        let stored_new = match sync_node.stored_energy_j_sync(new) {
            Ok(v) => v,
            Err(e) => {
                return ControlFlow::Continue(AuditReduceOut {
                    accounts: AccountStepReduction::identity(),
                    first_error: Some(measure_err(e)),
                });
            }
        };
        let in_r = self.input_start[node]..self.input_start[node + 1];
        let out_r = self.output_start[node]..self.output_start[node + 1];
        let ports = sync_node.ports();
        let audit = match audit_step(
            ports,
            &self.layouts[node],
            self.dt_s,
            &self.inputs[in_r.clone()],
            &self.outputs[out_r.clone()],
            &self.receipts[node],
            stored_old,
            stored_new,
        ) {
            Ok(a) => a,
            Err(violation) => {
                return ControlFlow::Continue(AuditReduceOut {
                    accounts: AccountStepReduction::identity(),
                    first_error: Some((
                        node,
                        SyncBlockError::Contract {
                            node: self.names[node].clone(),
                            violation,
                        },
                    )),
                });
            }
        };
        let mut port_energy = Vec::with_capacity(ports.len());
        let mut port_entropy = Vec::with_capacity(ports.len());
        let mut port_mass = Vec::with_capacity(ports.len());
        let mut port_carried = Vec::with_capacity(ports.len());
        for (port, spec) in ports.iter().enumerate() {
            let input = &self.inputs[in_r.clone()][self.layouts[node].input_range(port)];
            let output = &self.outputs[out_r.clone()][self.layouts[node].output_range(port)];
            port_energy.push(spec.energy_in_j(self.dt_s, input, output));
            port_entropy.push(spec.entropy_in_j_per_k(self.dt_s, input, output));
            port_mass.push(spec.mass_in_kg(self.dt_s, input, output));
            let mut carried = Vec::with_capacity(spec.carried_quantities());
            for c in 0..spec.carried_quantities() {
                carried.push(spec.carried_quantity_in(self.dt_s, input, output, c));
            }
            port_carried.push(carried);
        }

        let mass_audit = if self.has_streams[node] {
            let old_mass = match sync_node.stored_mass_kg_sync(old) {
                Ok(v) => v,
                Err(e) => {
                    return ControlFlow::Continue(AuditReduceOut {
                        accounts: AccountStepReduction::identity(),
                        first_error: Some(measure_err(e)),
                    });
                }
            };
            let new_mass = match sync_node.stored_mass_kg_sync(new) {
                Ok(v) => v,
                Err(e) => {
                    return ControlFlow::Continue(AuditReduceOut {
                        accounts: AccountStepReduction::identity(),
                        first_error: Some(measure_err(e)),
                    });
                }
            };
            match audit_mass_step(
                ports,
                &self.layouts[node],
                self.dt_s,
                &self.inputs[in_r.clone()],
                &self.outputs[out_r.clone()],
                old_mass,
                new_mass,
            ) {
                Ok(m) => m,
                Err(violation) => {
                    return ControlFlow::Continue(AuditReduceOut {
                        accounts: AccountStepReduction::identity(),
                        first_error: Some((
                            node,
                            SyncBlockError::Contract {
                                node: self.names[node].clone(),
                                violation,
                            },
                        )),
                    });
                }
            }
        } else {
            None
        };

        let old_ent = match sync_node.stored_entropy_j_per_k_sync(old) {
            Ok(v) => v,
            Err(e) => {
                return ControlFlow::Continue(AuditReduceOut {
                    accounts: AccountStepReduction::identity(),
                    first_error: Some(measure_err(e)),
                });
            }
        };
        let new_ent = match sync_node.stored_entropy_j_per_k_sync(new) {
            Ok(v) => v,
            Err(e) => {
                return ControlFlow::Continue(AuditReduceOut {
                    accounts: AccountStepReduction::identity(),
                    first_error: Some(measure_err(e)),
                });
            }
        };
        let entropy_audit = match audit_entropy_step(
            ports,
            &self.layouts[node],
            self.dt_s,
            &self.inputs[in_r.clone()],
            &self.outputs[out_r.clone()],
            self.receipts[node].entropy_generated_j_per_k,
            old_ent,
            new_ent,
        ) {
            Ok(e) => e,
            Err(violation) => {
                return ControlFlow::Continue(AuditReduceOut {
                    accounts: AccountStepReduction::identity(),
                    first_error: Some((
                        node,
                        SyncBlockError::Contract {
                            node: self.names[node].clone(),
                            violation,
                        },
                    )),
                });
            }
        };

        let mut carried_audits = Vec::with_capacity(self.carried_counts[node]);
        for carried in 0..self.carried_counts[node] {
            let old_c = match sync_node.stored_carried_quantity_sync(old, carried) {
                Ok(v) => v,
                Err(e) => {
                    return ControlFlow::Continue(AuditReduceOut {
                        accounts: AccountStepReduction::identity(),
                        first_error: Some(measure_err(e)),
                    });
                }
            };
            let new_c = match sync_node.stored_carried_quantity_sync(new, carried) {
                Ok(v) => v,
                Err(e) => {
                    return ControlFlow::Continue(AuditReduceOut {
                        accounts: AccountStepReduction::identity(),
                        first_error: Some(measure_err(e)),
                    });
                }
            };
            match audit_carried_step(
                ports,
                &self.layouts[node],
                self.dt_s,
                &self.inputs[in_r.clone()],
                &self.outputs[out_r.clone()],
                carried,
                old_c,
                new_c,
            ) {
                Ok(a) => carried_audits.push(a),
                Err(violation) => {
                    return ControlFlow::Continue(AuditReduceOut {
                        accounts: AccountStepReduction::identity(),
                        first_error: Some((
                            node,
                            SyncBlockError::Contract {
                                node: self.names[node].clone(),
                                violation,
                            },
                        )),
                    });
                }
            }
        }

        let port_energy_sum: f64 = port_energy.iter().sum();
        let leaf = AccountStepReduction::single_node(
            port_energy_sum,
            &self.receipts[node],
            audit.balance_defect_j,
        );
        *self.slots[node].lock().expect("audit slot") = Some(AuditTileSlot {
            defect_j: audit.balance_defect_j,
            port_energy,
            port_entropy,
            port_mass,
            port_carried,
            mass_audit,
            entropy_audit,
            carried_audits,
        });
        ControlFlow::Continue(AuditReduceOut {
            accounts: leaf,
            first_error: None,
        })
    }
}

/// Deterministic outcome of executing a wave's parallel-eligible block subset.
pub(super) enum ParallelWaveResult {
    /// All parallel blocks in the wave completed cleanly.
    Done { iterations: u32 },
    /// Earliest parallel block in ascending order requested a shorter step.
    Shorten { block: usize, dt_s: f64 },
    /// Earliest parallel block in ascending order returned a refusal.
    Error { block: usize, error: SystemError },
}

impl System {
    pub(super) fn has_active_budgets(&self) -> bool {
        self.budgets.max_evaluations.is_some()
            || self.budgets.max_work_units.is_some()
            || self.budgets.max_wall_ns.is_some()
    }

    pub(super) fn block_is_parallel_acyclic(&self, block: usize) -> bool {
        !self.blocks[block].looped()
            && !self.blocks[block].nodes.is_empty()
            && self.blocks[block].nodes.iter().all(|&n| {
                self.nodes[n].is_shared()
                    && self.accepted[n].is_shared()
                    && self.candidate[n].is_shared()
            })
    }

    pub(super) fn block_is_parallel_looped(&self, block: usize) -> bool {
        self.blocks[block].looped()
            && self.select_block_mode(block) == BlockSolveMode::InterfaceNewton
            && self.lines[block].is_empty()
            && self.block_work[block]
                .as_deref()
                .is_some_and(|w| w.scalar.is_none())
            && !self.blocks[block].nodes.is_empty()
            && self.blocks[block].nodes.iter().all(|&n| {
                self.nodes[n].is_shared()
                    && self.nodes[n].has_tangent()
                    && self.accepted[n].is_shared()
                    && self.candidate[n].is_shared()
            })
    }

    pub(super) fn block_is_parallel_eligible(&self, block: usize) -> bool {
        self.block_is_parallel_acyclic(block) || self.block_is_parallel_looped(block)
    }

    pub(super) fn all_nodes_parallel_shared(&self) -> bool {
        self.nodes
            .iter()
            .zip(&self.accepted)
            .zip(&self.candidate)
            .all(|((n, a), c)| n.is_shared() && a.is_shared() && c.is_shared())
    }

    /// Execute `par_blocks` (all independent blocks within one wave) concurrently
    /// on `runner`, then scatter outputs, states, receipts, allowances, and
    /// diagnostics in deterministic ascending block order.
    #[allow(clippy::too_many_lines)]
    pub(super) fn run_parallel_wave_blocks<R: KernelRunner>(
        &mut self,
        par_blocks: &[usize],
        dt_s: f64,
        cx: &Cx<'_>,
        runner: &R,
    ) -> Result<ParallelWaveResult, SystemError> {
        cx.checkpoint().map_err(|_| SystemError::Cancelled)?;

        // Fill upstream/boundary known inputs for every block in this wave
        // before spawning parallel tiles so `self.inputs` and `self.outputs`
        // are strictly read-only during tile execution.
        for &b in par_blocks {
            let block_prec = self.block_precisions[b];
            for pos in 0..self.blocks[b].known.len() {
                let index = self.blocks[b].known[pos];
                let raw = self.drivers[index].value(&self.outputs, &self.boundary_values);
                self.inputs[index] = self.quantize_block_input(block_prec, index, raw);
            }
        }

        let mut tile_slots = Vec::with_capacity(par_blocks.len());
        for &b in par_blocks {
            let is_looped = self.blocks[b].looped();
            let mut candidates = Vec::with_capacity(self.blocks[b].nodes.len());
            for &node in &self.blocks[b].nodes {
                let state = self.candidate[node]
                    .take_shared()
                    .expect("parallel block candidate must be Shared");
                candidates.push(state);
            }
            let work = is_looped.then(|| {
                self.block_work[b]
                    .take()
                    .expect("block work present")
            });
            tile_slots.push(Mutex::new(BlockTileSlot {
                block: b,
                is_looped,
                candidates,
                work,
                outcome: None,
            }));
        }

        let (run_res, restored_slots) = {
            let mut tile_ctx = Vec::with_capacity(par_blocks.len());
            for &b in par_blocks {
                let mut nodes_ref = Vec::with_capacity(self.blocks[b].nodes.len());
                let mut accepted_ref = Vec::with_capacity(self.blocks[b].nodes.len());
                for &node in &self.blocks[b].nodes {
                    nodes_ref.push(
                        self.nodes[node]
                            .as_sync()
                            .expect("parallel block node must be Shared"),
                    );
                    accepted_ref.push(
                        self.accepted[node]
                            .as_sync()
                            .expect("parallel block accepted state must be Shared"),
                    );
                }
                tile_ctx.push(BlockTileReadCtx {
                    nodes: nodes_ref,
                    accepted: accepted_ref,
                });
            }

            let kernel = WaveBlockKernel {
                names: &self.names,
                layouts: &self.layouts,
                drivers: &self.drivers,
                blocks: &self.blocks,
                boundary_values: &self.boundary_values,
                input_start: &self.input_start,
                output_start: &self.output_start,
                input_owner: &self.input_owner,
                input_group: &self.input_group,
                input_label: &self.input_label,
                input_is_temperature: &self.input_is_temperature,
                input_is_energy_rate: &self.input_is_energy_rate,
                group_count: self.group_count,
                accepted_inputs: &self.accepted_inputs,
                global_inputs: &self.inputs,
                global_outputs: &self.outputs,
                config: self.config,
                block_precisions: &self.block_precisions,
                dt_s,
                block_timing_enabled: self.step_tracker.block_timing_enabled,
                tile_ctx,
                tile_slots,
            };
            let (res, _report) = runner.run_with_gate(&kernel, cx.cancel_gate());
            (res, kernel.tile_slots)
        };

        // ALWAYS restore every moved candidate state and BlockWork before
        // inspecting errors or cancellation so System invariants remain intact.
        let run_ok = run_res.is_ok();
        let mut outcomes: Vec<(usize, Option<BlockTileOutcome>)> =
            Vec::with_capacity(restored_slots.len());
        for slot_mutex in restored_slots {
            let slot = match slot_mutex.into_inner() {
                Ok(s) => s,
                Err(poisoned) => poisoned.into_inner(),
            };
            let b = slot.block;
            for (&node, cand) in self.blocks[b].nodes.iter().zip(slot.candidates) {
                self.candidate[node].restore_shared(cand);
            }
            if let Some(mut work) = slot.work {
                if !run_ok {
                    work.invalidate_caches();
                }
                self.block_work[b] = Some(work);
            }
            outcomes.push((b, slot.outcome));
        }

        if let Err(err) = run_res {
            return match err {
                RunError::Cancelled { .. } => Err(SystemError::Cancelled),
                other => Err(SystemError::Component {
                    node: format!("parallel-wave({par_blocks:?})"),
                    phase: Phase::Propose,
                    error: SyncOwnerError::new(RunFailureMsg(format!("{other:?}"))).into(),
                }),
            };
        }

        // Deterministic scatter and outcome resolution in ascending block order.
        let mut total_iterations = 0_u32;
        for (b, maybe_outcome) in outcomes {
            let outcome = maybe_outcome.ok_or(SystemError::Cancelled)?;
            match outcome {
                BlockTileOutcome::Done {
                    iterations,
                    evaluations,
                    work_units,
                    diag,
                    local_inputs,
                    local_outputs,
                    receipts,
                    allowances,
                    elapsed_ns,
                } => {
                    self.step_tracker.evaluations =
                        self.step_tracker.evaluations.saturating_add(evaluations);
                    self.step_tracker.work_units =
                        self.step_tracker.work_units.saturating_add(work_units);
                    if let Some(slot) = self.step_tracker.block_timings_ns.get_mut(b) {
                        *slot = slot.saturating_add(elapsed_ns);
                    }
                    if let Some(ins) = local_inputs {
                        for (&node, vec_in) in self.blocks[b].nodes.iter().zip(ins) {
                            let r = self.node_inputs(node);
                            self.inputs[r].copy_from_slice(&vec_in);
                        }
                    }
                    for ((&node, vec_out), receipt) in
                        self.blocks[b].nodes.iter().zip(local_outputs).zip(receipts)
                    {
                        let r = self.node_outputs(node);
                        self.outputs[r].copy_from_slice(&vec_out);
                        self.receipts[node] = receipt;
                    }
                    if let Some(allows) = allowances {
                        for (&idx, val) in self.blocks[b].unknowns.iter().zip(allows) {
                            self.input_allowance[idx] = val;
                        }
                    }
                    self.record_block_diag(diag);
                    total_iterations = total_iterations.saturating_add(iterations);
                }
                BlockTileOutcome::Shorten {
                    dt_s: shorter,
                    evaluations,
                    work_units,
                    elapsed_ns,
                } => {
                    self.step_tracker.evaluations =
                        self.step_tracker.evaluations.saturating_add(evaluations);
                    self.step_tracker.work_units =
                        self.step_tracker.work_units.saturating_add(work_units);
                    if let Some(slot) = self.step_tracker.block_timings_ns.get_mut(b) {
                        *slot = slot.saturating_add(elapsed_ns);
                    }
                    return Ok(ParallelWaveResult::Shorten {
                        block: b,
                        dt_s: shorter,
                    });
                }
                BlockTileOutcome::Error {
                    error,
                    evaluations,
                    work_units,
                    diag,
                    elapsed_ns,
                } => {
                    self.step_tracker.evaluations =
                        self.step_tracker.evaluations.saturating_add(evaluations);
                    self.step_tracker.work_units =
                        self.step_tracker.work_units.saturating_add(work_units);
                    if let Some(slot) = self.step_tracker.block_timings_ns.get_mut(b) {
                        *slot = slot.saturating_add(elapsed_ns);
                    }
                    if let Some(d) = diag {
                        self.record_block_diag(d);
                    }
                    return Ok(ParallelWaveResult::Error {
                        block: b,
                        error: error.into_system_error(),
                    });
                }
            }
        }
        Ok(ParallelWaveResult::Done {
            iterations: total_iterations,
        })
    }

    /// Audit every component candidate on `runner` and fold
    /// [`AccountStepReduction`] up `fs-exec`'s fixed-shape reduction tree.
    #[allow(clippy::too_many_lines)]
    pub(super) fn audit_parallel<R: KernelRunner>(
        &mut self,
        dt_s: f64,
        defects: &mut [f64],
        mass_audits: &mut [Option<MassStepAudit>],
        entropy_audits: &mut [Option<EntropyStepAudit>],
        cx: &Cx<'_>,
        runner: &R,
    ) -> Result<AccountStepReduction, SystemError> {
        let count = self.nodes.len();
        let mut sync_nodes = Vec::with_capacity(count);
        let mut accepted = Vec::with_capacity(count);
        let mut candidate = Vec::with_capacity(count);
        let mut has_streams = Vec::with_capacity(count);
        let mut carried_counts = Vec::with_capacity(count);
        let mut slots = Vec::with_capacity(count);
        for node in 0..count {
            sync_nodes.push(
                self.nodes[node]
                    .as_sync()
                    .expect("parallel audit requires Shared nodes"),
            );
            accepted.push(
                self.accepted[node]
                    .as_sync()
                    .expect("parallel audit requires Shared accepted states"),
            );
            candidate.push(
                self.candidate[node]
                    .as_sync()
                    .expect("parallel audit requires Shared candidate states"),
            );
            has_streams.push(self.ledger.nodes[node].has_streams);
            carried_counts.push(self.carried_audits[node].len());
            slots.push(Mutex::new(None));
        }

        let kernel = AuditWaveKernel {
            names: &self.names,
            sync_nodes,
            accepted,
            candidate,
            layouts: &self.layouts,
            input_start: &self.input_start,
            output_start: &self.output_start,
            inputs: &self.inputs,
            outputs: &self.outputs,
            receipts: &self.receipts,
            has_streams,
            carried_counts,
            dt_s,
            slots,
        };
        let (res, _report) = runner.run_with_gate(&kernel, cx.cancel_gate());
        let reduced = match res {
            Ok(out) => out,
            Err(RunError::Cancelled { .. }) => return Err(SystemError::Cancelled),
            Err(other) => {
                return Err(SystemError::Component {
                    node: "parallel-audit".to_owned(),
                    phase: Phase::Measure,
                    error: SyncOwnerError::new(RunFailureMsg(format!("{other:?}"))).into(),
                });
            }
        };
        if let Some((_node, err)) = reduced.first_error {
            return Err(err.into_system_error());
        }

        for (node, slot_mutex) in kernel.slots.into_iter().enumerate() {
            let tile = slot_mutex
                .into_inner()
                .expect("audit slot")
                .expect("completed audit tile");
            defects[node] = tile.defect_j;
            let port_base = self.port_start[node];
            for (p, ((pe, pent), pm)) in tile
                .port_energy
                .into_iter()
                .zip(tile.port_entropy)
                .zip(tile.port_mass)
                .enumerate()
            {
                let global = port_base + p;
                self.port_energy[global] = pe;
                self.port_entropy[global] = pent;
                self.port_mass[global] = pm;
            }
            for (p, carried_vals) in tile.port_carried.into_iter().enumerate() {
                let global = port_base + p;
                self.port_carried[global].copy_from_slice(&carried_vals);
            }
            mass_audits[node] = tile.mass_audit;
            entropy_audits[node] = tile.entropy_audit;
            for (c, audit_c) in tile.carried_audits.into_iter().enumerate() {
                self.carried_audits[node][c] = audit_c;
            }
        }
        Ok(reduced.accounts)
    }
}

#[derive(Debug)]
struct RunFailureMsg(#[allow(dead_code)] String);
