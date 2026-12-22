//! Descriptor Modified Nodal Analysis (MNA) with exact integer graph incidence,
//! structural DAE index & rank analysis, PO-12 topology-aware distributional
//! impulse projection with explicit energy-defect receipts, ideal switch/diode
//! complementarity & certified event commutation with Zeno/chatter detection,
//! regularized parasitic fallback, and Dirac port-Hamiltonian export
//! (`frankensim-ext-circuit-descriptor-mna-htfy`, `e4.descriptor_mna`).
//!
//! **Key physical & mathematical discipline (PO-12):**
//! 1. Exact integer incidence `A` (`(N - 1) x B`, entries in `{-1, 0, +1}`)
//!    turns algebraic annihilation `A i = 0` (KCL) and `v = A^T v_node` (KVL)
//!    into an exact physical power identity `v^T i = v_node^T (A i) == 0`
//!    (Tellegen's theorem) under an explicitly declared passive sign orientation.
//! 2. Individual capacitor voltages/charges and inductor currents/fluxes are
//!    NOT universally continuous across ideal-switch topology changes (PO-12).
//!    Inconsistent post-switch constraints (e.g. closing an ideal switch across
//!    unequally charged capacitors, or opening an ideal switch in an inductive
//!    cutset) trigger an exact weighted KKT distributional impulse solve
//!    conserving cutset charge / loop flux and emitting an explicit
//!    [`ImpulseTransitionReceipt`] with the exact non-positive energy defect
//!    `delta_E = -1/2 lambda^T S lambda <= 0` — or fail closed under
//!    [`ImpulsePolicy::RefuseImpulse`].
//! 3. Certified event-time bracketing explicitly declares
//!    `certifies_post_switch_well_posedness = false`: finding a switch zero
//!    crossing does NOT certify that the post-switch DAE is impulse-free or
//!    non-singular.

#![forbid(unsafe_code)]

use core::fmt;

use fs_math::det;

use crate::circuit::{Branch, CircuitDae, CircuitError, CircuitGraph, assemble_circuit};

/// Maximum number of circuit nodes (including ground node 0).
pub const MAX_MNA_NODES: usize = 256;

/// Maximum number of circuit branches.
pub const MAX_MNA_BRANCHES: usize = 512;

/// Maximum number of ideal switches/diodes per circuit.
pub const MAX_MNA_SWITCHES: usize = 64;

/// Maximum switch/diode commutations permitted within a single step before declaring Zeno/chatter.
pub const MAX_COMMUTATIONS_PER_STEP: usize = 32;

/// Typed element kind for a branch in [`MnaCircuitSpec`].
///
/// Passive sign convention is declared explicitly across every branch:
/// branch voltage is `v_b = v(pos_node) - v(neg_node)`, and positive branch
/// current `i_b` flows from `pos_node` through the element into `neg_node`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MnaBranchKind {
    /// Linear passive resistor `v_b = ohms * i_b` (`ohms > 0`) [Ohm].
    Resistor {
        /// Resistance [Ohm].
        ohms: f64,
    },
    /// Linear capacitor `i_b = farads * dv_b/dt` (`farads > 0`) [F].
    Capacitor {
        /// Capacitance [F].
        farads: f64,
    },
    /// Linear inductor `v_b = henries * di_b/dt` (`henries > 0`) [H].
    Inductor {
        /// Inductance [H].
        henries: f64,
    },
    /// Ideal independent voltage source forcing `v(pos_node) - v(neg_node) = voltage_v` [V].
    VoltageSource {
        /// Imposed terminal voltage `v_pos - v_neg` [V].
        voltage_v: f64,
    },
    /// Ideal independent current source forcing branch current `i_b = current_a` from
    /// `pos_node` to `neg_node` [A].
    CurrentSource {
        /// Imposed branch current `pos -> neg` [A].
        current_a: f64,
    },
    /// Gate-controlled ideal switch indexed by `switch_id` (`closed => v_b = 0`, `open => i_b = 0`).
    IdealSwitch {
        /// Switch state slot index in `0..switch_count`.
        switch_id: usize,
    },
    /// Ideal complementarity diode (`pos_node = anode`, `neg_node = cathode`):
    /// conducts (`closed`) with `v_b = 0, i_b >= 0`; blocks (`open`) with `i_b = 0, v_b <= 0`.
    IdealDiode {
        /// Switch state slot index in `0..switch_count`.
        switch_id: usize,
    },
}

/// One oriented branch of an [`MnaCircuitSpec`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MnaBranch {
    /// Stable branch index (`0..branches.len()`).
    pub id: usize,
    /// Positive terminal node index (`0` is ground).
    pub pos_node: usize,
    /// Negative terminal node index (`0` is ground).
    pub neg_node: usize,
    /// Constitutive element law.
    pub kind: MnaBranchKind,
}

/// Complete topological and constitutive circuit description for descriptor MNA.
#[derive(Debug, Clone, PartialEq)]
pub struct MnaCircuitSpec {
    /// Total node count including ground node `0` (`2..=MAX_MNA_NODES`).
    pub num_nodes: usize,
    /// Oriented branches (`1..=MAX_MNA_BRANCHES`).
    pub branches: Vec<MnaBranch>,
    /// Number of independent switch/diode slots (`0..=MAX_MNA_SWITCHES`).
    pub switch_count: usize,
}

/// Typed refusal surface for descriptor MNA admission, structural index checks,
/// impulse projection, and hybrid commutation.
#[derive(Debug, Clone, PartialEq)]
pub enum DescriptorMnaError {
    /// Invalid, empty, non-finite, out-of-range, or duplicate input.
    InvalidInput(&'static str),
    /// Topology is singular or algebraically inconsistent (e.g. shorted V-source loop,
    /// floating isolated subgraph, or open current-source cutset).
    SingularOrInconsistentTopology {
        /// Machine-readable reason code.
        reason: &'static str,
        /// Observed structural rank of the active constraint system.
        structural_rank: usize,
        /// Required full rank.
        required_rank: usize,
    },
    /// Supplied initial state violates algebraic KCL/KVL constraints at `dt = 0`.
    InconsistentInitialConditions {
        /// Maximum algebraic KCL/KVL constraint residual.
        residual: f64,
        /// Reason code.
        reason: &'static str,
    },
    /// Post-switch topology requires a distributional impulse, refused by [`ImpulsePolicy::RefuseImpulse`].
    ImpulseRefused {
        /// Exact non-positive energy defect [J] that an ideal impulse would dissipate.
        energy_defect_j: f64,
        /// Largest charge [C] or flux [Wb] impulse magnitude.
        max_impulse: f64,
        /// KVL/KCL violation under the naive state-continuity assumption.
        naive_residual: f64,
    },
    /// Commutation count within one step exceeded [`MAX_COMMUTATIONS_PER_STEP`] (chatter/Zeno).
    ZenoOrChatterDetected {
        /// Commutations executed before refusal.
        commutations: usize,
        /// Configured cap.
        limit: usize,
        /// Physical simulation time [s].
        time_s: f64,
    },
    /// Linear solve or numerical invariant failure.
    NumericalFailure(&'static str),
    /// Cooperative cancellation observed before completion.
    Cancelled,
}

impl fmt::Display for DescriptorMnaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "descriptor MNA error: {self:?}")
    }
}

impl std::error::Error for DescriptorMnaError {}

impl MnaCircuitSpec {
    /// Validate node counts, branch IDs, element parameters, and switch slot coverage.
    pub fn validate(&self) -> Result<(), DescriptorMnaError> {
        if self.num_nodes < 2 || self.num_nodes > MAX_MNA_NODES {
            return Err(DescriptorMnaError::InvalidInput(
                "num_nodes must lie in 2..=MAX_MNA_NODES",
            ));
        }
        if self.branches.is_empty() || self.branches.len() > MAX_MNA_BRANCHES {
            return Err(DescriptorMnaError::InvalidInput(
                "branches count must lie in 1..=MAX_MNA_BRANCHES",
            ));
        }
        if self.switch_count > MAX_MNA_SWITCHES {
            return Err(DescriptorMnaError::InvalidInput(
                "switch_count exceeds MAX_MNA_SWITCHES",
            ));
        }
        let mut switch_used = vec![false; self.switch_count];
        for (idx, br) in self.branches.iter().enumerate() {
            if br.id != idx {
                return Err(DescriptorMnaError::InvalidInput(
                    "branch IDs must be contiguous 0..branches.len()",
                ));
            }
            if br.pos_node >= self.num_nodes || br.neg_node >= self.num_nodes {
                return Err(DescriptorMnaError::InvalidInput(
                    "branch terminal node index out of range",
                ));
            }
            if br.pos_node == br.neg_node {
                return Err(DescriptorMnaError::InvalidInput(
                    "self-loop branch with pos_node == neg_node is invalid",
                ));
            }
            match br.kind {
                MnaBranchKind::Resistor { ohms } => {
                    if !ohms.is_finite() || ohms <= 0.0 {
                        return Err(DescriptorMnaError::InvalidInput(
                            "resistor ohms must be finite positive",
                        ));
                    }
                }
                MnaBranchKind::Capacitor { farads } => {
                    if !farads.is_finite() || farads <= 0.0 {
                        return Err(DescriptorMnaError::InvalidInput(
                            "capacitor farads must be finite positive",
                        ));
                    }
                }
                MnaBranchKind::Inductor { henries } => {
                    if !henries.is_finite() || henries <= 0.0 {
                        return Err(DescriptorMnaError::InvalidInput(
                            "inductor henries must be finite positive",
                        ));
                    }
                }
                MnaBranchKind::VoltageSource { voltage_v } => {
                    if !voltage_v.is_finite() {
                        return Err(DescriptorMnaError::InvalidInput(
                            "voltage source must be finite",
                        ));
                    }
                }
                MnaBranchKind::CurrentSource { current_a } => {
                    if !current_a.is_finite() {
                        return Err(DescriptorMnaError::InvalidInput(
                            "current source must be finite",
                        ));
                    }
                }
                MnaBranchKind::IdealSwitch { switch_id }
                | MnaBranchKind::IdealDiode { switch_id } => {
                    if switch_id >= self.switch_count {
                        return Err(DescriptorMnaError::InvalidInput(
                            "switch_id out of range",
                        ));
                    }
                    if switch_used[switch_id] {
                        return Err(DescriptorMnaError::InvalidInput(
                            "duplicate switch_id across branches",
                        ));
                    }
                    switch_used[switch_id] = true;
                }
            }
        }
        if switch_used.iter().any(|&u| !u) {
            return Err(DescriptorMnaError::InvalidInput(
                "every switch_id in 0..switch_count must be referenced by a branch",
            ));
        }
        Ok(())
    }

    /// Indices of all capacitor branches in canonical branch order.
    #[must_use]
    pub fn capacitor_branch_indices(&self) -> Vec<usize> {
        self.branches
            .iter()
            .filter_map(|b| matches!(b.kind, MnaBranchKind::Capacitor { .. }).then_some(b.id))
            .collect()
    }

    /// Indices of all inductor branches in canonical branch order.
    #[must_use]
    pub fn inductor_branch_indices(&self) -> Vec<usize> {
        self.branches
            .iter()
            .filter_map(|b| matches!(b.kind, MnaBranchKind::Inductor { .. }).then_some(b.id))
            .collect()
    }

    /// Build a copy of this circuit with updated voltage/current source values (keeping topology fixed).
    pub fn with_source_values(
        &self,
        voltage_overrides: &[(usize, f64)],
        current_overrides: &[(usize, f64)],
    ) -> Result<Self, DescriptorMnaError> {
        let mut next = self.clone();
        for &(branch_id, v) in voltage_overrides {
            if !v.is_finite() || branch_id >= next.branches.len() {
                return Err(DescriptorMnaError::InvalidInput(
                    "invalid voltage source override",
                ));
            }
            match &mut next.branches[branch_id].kind {
                MnaBranchKind::VoltageSource { voltage_v } => *voltage_v = v,
                _ => {
                    return Err(DescriptorMnaError::InvalidInput(
                        "voltage override target is not a VoltageSource branch",
                    ));
                }
            }
        }
        for &(branch_id, i) in current_overrides {
            if !i.is_finite() || branch_id >= next.branches.len() {
                return Err(DescriptorMnaError::InvalidInput(
                    "invalid current source override",
                ));
            }
            match &mut next.branches[branch_id].kind {
                MnaBranchKind::CurrentSource { current_a } => *current_a = i,
                _ => {
                    return Err(DescriptorMnaError::InvalidInput(
                        "current override target is not a CurrentSource branch",
                    ));
                }
            }
        }
        next.validate()?;
        Ok(next)
    }
}

// ---------------------------------------------------------------------------
// 1. Exact Integer Graph Incidence & Tellegen Power Pairing
// ---------------------------------------------------------------------------

/// Exact reduced integer incidence matrix `A` (`(N - 1) x B`, entries in `{-1, 0, +1}`).
///
/// Row `k` corresponds to non-ground node `k + 1`, column `b` to branch `b`:
/// `A[k, b] = +1` if `pos_node == k + 1`, `-1` if `neg_node == k + 1`, `0` otherwise.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IncidenceMatrix {
    non_ground_nodes: usize,
    branches: usize,
    entries: Vec<i8>,
}

/// Receipt proving exact algebraic KCL/KVL annihilation and Tellegen's power theorem
/// `v_branch^T i_branch = v_node^T (A i_branch) == 0` under declared passive orientation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KclKvlTellegenReceipt {
    /// Maximum nodal KCL residual `||A i||_inf` [A].
    pub kcl_linf_a: f64,
    /// Maximum branch KVL residual `||v_branch - A^T v_node||_inf` [V].
    pub kvl_linf_v: f64,
    /// Total algebraic branch power sum `sum_b v_b * i_b` [W] (identically 0 by Tellegen's theorem).
    pub tellegen_power_sum_w: f64,
    /// Explicit passive orientation pairing recorded (`v_b = v_pos - v_neg`, `i_b: pos -> neg`).
    pub passive_orientation_declared: bool,
}

impl IncidenceMatrix {
    /// Construct the exact integer incidence matrix for a validated [`MnaCircuitSpec`].
    pub fn from_spec(spec: &MnaCircuitSpec) -> Result<Self, DescriptorMnaError> {
        spec.validate()?;
        let n_ng = spec.num_nodes - 1;
        let nb = spec.branches.len();
        let mut entries = vec![0i8; n_ng * nb];
        for br in &spec.branches {
            if br.pos_node > 0 {
                entries[(br.pos_node - 1) * nb + br.id] = 1;
            }
            if br.neg_node > 0 {
                entries[(br.neg_node - 1) * nb + br.id] = -1;
            }
        }
        Ok(Self {
            non_ground_nodes: n_ng,
            branches: nb,
            entries,
        })
    }

    /// Number of non-ground node rows `N - 1`.
    #[must_use]
    pub const fn non_ground_nodes(&self) -> usize {
        self.non_ground_nodes
    }

    /// Number of branch columns `B`.
    #[must_use]
    pub const fn branches(&self) -> usize {
        self.branches
    }

    /// Exact integer entry `A[row, col]` in `{-1, 0, +1}`.
    #[must_use]
    pub fn get(&self, row: usize, col: usize) -> i8 {
        self.entries[row * self.branches + col]
    }

    /// Compute nodal KCL residual vector `r = A * i_branch` [A].
    pub fn kcl_residual(&self, branch_currents: &[f64]) -> Result<Vec<f64>, DescriptorMnaError> {
        if branch_currents.len() != self.branches {
            return Err(DescriptorMnaError::InvalidInput(
                "branch_currents length mismatch",
            ));
        }
        let mut r = vec![0.0_f64; self.non_ground_nodes];
        for row in 0..self.non_ground_nodes {
            let mut sum = 0.0_f64;
            for col in 0..self.branches {
                let a = self.get(row, col);
                if a != 0 {
                    sum += f64::from(a) * branch_currents[col];
                }
            }
            r[row] = sum;
        }
        Ok(r)
    }

    /// Compute exact branch voltages `v_branch = A^T * v_node` [V] from non-ground node potentials.
    pub fn kvl_branch_voltages(
        &self,
        non_ground_node_voltages: &[f64],
    ) -> Result<Vec<f64>, DescriptorMnaError> {
        if non_ground_node_voltages.len() != self.non_ground_nodes {
            return Err(DescriptorMnaError::InvalidInput(
                "non_ground_node_voltages length mismatch",
            ));
        }
        let mut v = vec![0.0_f64; self.branches];
        for col in 0..self.branches {
            let mut sum = 0.0_f64;
            for row in 0..self.non_ground_nodes {
                let a = self.get(row, col);
                if a != 0 {
                    sum += f64::from(a) * non_ground_node_voltages[row];
                }
            }
            v[col] = sum;
        }
        Ok(v)
    }

    /// Audit KCL, KVL, and Tellegen's exact orthogonality theorem `v_branch^T i_branch == 0`.
    pub fn audit_tellegen(
        &self,
        non_ground_node_voltages: &[f64],
        branch_voltages: &[f64],
        branch_currents: &[f64],
    ) -> Result<KclKvlTellegenReceipt, DescriptorMnaError> {
        if branch_voltages.len() != self.branches || branch_currents.len() != self.branches {
            return Err(DescriptorMnaError::InvalidInput(
                "branch voltage/current vector length mismatch",
            ));
        }
        if non_ground_node_voltages.iter().any(|v| !v.is_finite())
            || branch_voltages.iter().any(|v| !v.is_finite())
            || branch_currents.iter().any(|v| !v.is_finite())
        {
            return Err(DescriptorMnaError::InvalidInput(
                "non-finite entry in KCL/KVL/Tellegen audit",
            ));
        }
        let kcl = self.kcl_residual(branch_currents)?;
        let kcl_linf_a = kcl.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let kvl_expected = self.kvl_branch_voltages(non_ground_node_voltages)?;
        let kvl_linf_v = branch_voltages
            .iter()
            .zip(&kvl_expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let tellegen_power_sum_w: f64 = branch_voltages
            .iter()
            .zip(branch_currents)
            .map(|(v, i)| v * i)
            .sum();
        if !tellegen_power_sum_w.is_finite() {
            return Err(DescriptorMnaError::NumericalFailure(
                "Tellegen power sum overflowed finite range",
            ));
        }
        Ok(KclKvlTellegenReceipt {
            kcl_linf_a,
            kvl_linf_v,
            tellegen_power_sum_w,
            passive_orientation_declared: true,
        })
    }
}

// ---------------------------------------------------------------------------
// 2. Structural DAE Index & Exact Graph Cycle/Cutset Extraction
// ---------------------------------------------------------------------------

/// Structural differential-algebraic index classification for a circuit topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DaeStructuralIndex {
    /// Pure ODE with no algebraic constraints (index 0).
    Index0Ode,
    /// Regular index-1 DAE (no CV-loops, no LI-cutsets, no shorted V-loops or open I-cutsets).
    Index1RegularDae,
    /// Index-2 DAE containing algebraic capacitor/voltage-source loops and/or inductor/current-source cutsets.
    Index2Constrained {
        /// Number of independent capacitor + voltage-source/closed-switch loops.
        cap_v_loops: usize,
        /// Number of independent inductor + current-source cutsets.
        ind_i_cutsets: usize,
    },
    /// Structurally singular or inconsistent topology (shorted V/SW-loop, floating subgraph, or open I-cutset).
    SingularOrInconsistent,
}

/// Complete structural rank and DAE index audit receipt for a specific switch configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct StructuralIndexReceipt {
    /// Classified DAE index.
    pub index: DaeStructuralIndex,
    /// Number of non-ground nodes `N - 1`.
    pub non_ground_nodes: usize,
    /// Number of branches `B`.
    pub branches: usize,
    /// Number of shorted voltage-source / closed-switch loops (must be 0 for well-posed MNA).
    pub v_and_closed_sw_loops: usize,
    /// Number of open current-source cutsets (must be 0 for well-posed MNA).
    pub open_i_source_cutsets: usize,
    /// Number of floating non-ground connected components isolated from ground.
    pub floating_components: usize,
    /// Number of independent capacitor + voltage-source/closed-switch loops.
    pub capacitor_v_loops: usize,
    /// Number of independent inductor + current-source cutsets.
    pub inductor_i_cutsets: usize,
    /// Dimension of the active MNA matrix for this switch configuration.
    pub mna_matrix_dim: usize,
    /// Structural rank of the active MNA matrix (for finite `dt > 0`).
    pub mna_structural_rank: usize,
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            false
        } else {
            if ra < rb {
                self.parent[rb] = ra;
            } else {
                self.parent[ra] = rb;
            }
            true
        }
    }
}

fn branch_is_closed_switch_or_diode(kind: MnaBranchKind, switch_closed: &[bool]) -> bool {
    match kind {
        MnaBranchKind::IdealSwitch { switch_id } | MnaBranchKind::IdealDiode { switch_id } => {
            switch_closed[switch_id]
        }
        _ => false,
    }
}

fn branch_is_open_switch_or_diode(kind: MnaBranchKind, switch_closed: &[bool]) -> bool {
    match kind {
        MnaBranchKind::IdealSwitch { switch_id } | MnaBranchKind::IdealDiode { switch_id } => {
            !switch_closed[switch_id]
        }
        _ => false,
    }
}

/// Extracted linear constraint rows `B_cv * v_C = rhs_v` (capacitive loops) and
/// `Q_li * i_L = rhs_i` (inductive cutsets) for a specific active switch configuration.
#[derive(Debug, Clone)]
struct TopologicalConstraints {
    cap_indices: Vec<usize>,
    cap_farads: Vec<f64>,
    /// Row-major `(n_cv_loops x n_caps)` matrix `B_cv`.
    b_cv: Vec<f64>,
    /// Right-hand side `rhs_v` (voltage-source sum around each CV-loop) [V].
    rhs_v: Vec<f64>,
    ind_indices: Vec<usize>,
    ind_henries: Vec<f64>,
    /// Row-major `(n_li_cutsets x n_inds)` matrix `Q_li`.
    q_li: Vec<f64>,
    /// Right-hand side `rhs_i` (negative of current-source sum leaving each LI-cutset) [A].
    rhs_i: Vec<f64>,
    v_and_closed_sw_loops: usize,
    v_loop_inconsistent_volts: f64,
    open_i_source_cutsets: usize,
    i_cutset_inconsistent_amps: f64,
    floating_components: usize,
}

/// Find a simple path from `start` to `goal` inside a forest adjacency list, returning
/// oriented steps `(branch_id, dir)` where `dir = +1` if traversed `pos -> neg` (`v_pos - v_neg`),
/// `-1` if traversed `neg -> pos`.
fn tree_path_oriented(
    adj: &[Vec<(usize, usize, i8)>],
    start: usize,
    goal: usize,
) -> Option<Vec<(usize, i8)>> {
    let n = adj.len();
    let mut visited = vec![false; n];
    let mut parent: Vec<Option<(usize, usize, i8)>> = vec![None; n];
    let mut queue = std::collections::VecDeque::new();
    visited[start] = true;
    queue.push_back(start);
    while let Some(u) = queue.pop_front() {
        if u == goal {
            break;
        }
        for &(v, br_id, dir) in &adj[u] {
            if !visited[v] {
                visited[v] = true;
                parent[v] = Some((u, br_id, dir));
                queue.push_back(v);
            }
        }
    }
    if !visited[goal] {
        return None;
    }
    let mut path = Vec::new();
    let mut cur = goal;
    while cur != start {
        let (prev, br_id, dir) = parent[cur]?;
        path.push((br_id, dir));
        cur = prev;
    }
    path.reverse();
    Some(path)
}

fn extract_topological_constraints(
    spec: &MnaCircuitSpec,
    switch_closed: &[bool],
) -> Result<TopologicalConstraints, DescriptorMnaError> {
    spec.validate()?;
    if switch_closed.len() != spec.switch_count {
        return Err(DescriptorMnaError::InvalidInput(
            "switch_closed length must match spec.switch_count",
        ));
    }

    let n = spec.num_nodes;
    let cap_indices = spec.capacitor_branch_indices();
    let ind_indices = spec.inductor_branch_indices();
    let mut cap_slot_by_branch = vec![None; spec.branches.len()];
    let mut cap_farads = Vec::with_capacity(cap_indices.len());
    for (slot, &bid) in cap_indices.iter().enumerate() {
        cap_slot_by_branch[bid] = Some(slot);
        if let MnaBranchKind::Capacitor { farads } = spec.branches[bid].kind {
            cap_farads.push(farads);
        }
    }
    let mut ind_slot_by_branch = vec![None; spec.branches.len()];
    let mut ind_henries = Vec::with_capacity(ind_indices.len());
    for (slot, &bid) in ind_indices.iter().enumerate() {
        ind_slot_by_branch[bid] = Some(slot);
        if let MnaBranchKind::Inductor { henries } = spec.branches[bid].kind {
            ind_henries.push(henries);
        }
    }

    // 1. Connectivity to ground across ALL non-open branches:
    let mut uf_all = UnionFind::new(n);
    for br in &spec.branches {
        if !branch_is_open_switch_or_diode(br.kind, switch_closed) {
            uf_all.union(br.pos_node, br.neg_node);
        }
    }
    let gnd_root = uf_all.find(0);
    let mut distinct_floating = std::collections::BTreeSet::new();
    for node in 1..n {
        let r = uf_all.find(node);
        if r != gnd_root {
            distinct_floating.insert(r);
        }
    }
    let floating_components = distinct_floating.len();

    // 2. Spanning forest on {VoltageSource, closed IdealSwitch/IdealDiode} -> detect V/SW-loops!
    let mut uf_vs = UnionFind::new(n);
    let mut adj_vsc: Vec<Vec<(usize, usize, i8)>> = vec![Vec::new(); n];
    let mut v_and_closed_sw_loops = 0usize;
    let mut v_loop_inconsistent_volts = 0.0_f64;

    for br in &spec.branches {
        let is_vs = matches!(br.kind, MnaBranchKind::VoltageSource { .. })
            || branch_is_closed_switch_or_diode(br.kind, switch_closed);
        if !is_vs {
            continue;
        }
        if uf_vs.union(br.pos_node, br.neg_node) {
            adj_vsc[br.pos_node].push((br.neg_node, br.id, 1));
            adj_vsc[br.neg_node].push((br.pos_node, br.id, -1));
        } else {
            v_and_closed_sw_loops += 1;
            // Compute exact voltage drop along existing tree path from pos_node to neg_node:
            // path sums v_pos - v_neg along tree == v(br.pos_node) - v(br.neg_node).
            if let Some(path) = tree_path_oriented(&adj_vsc, br.pos_node, br.neg_node) {
                let mut tree_v = 0.0_f64;
                for (p_bid, dir) in path {
                    if let MnaBranchKind::VoltageSource { voltage_v } = spec.branches[p_bid].kind {
                        tree_v += f64::from(dir) * voltage_v;
                    }
                }
                let br_v = match br.kind {
                    MnaBranchKind::VoltageSource { voltage_v } => voltage_v,
                    _ => 0.0,
                };
                v_loop_inconsistent_volts = v_loop_inconsistent_volts.max((tree_v - br_v).abs());
            }
        }
    }

    // 3. Extend spanning forest with Capacitors -> every chord capacitor forms ONE fundamental CV-loop!
    let mut b_cv = Vec::new();
    let mut rhs_v = Vec::new();
    let n_caps = cap_indices.len();
    for &bid in &cap_indices {
        let br = spec.branches[bid];
        if uf_vs.union(br.pos_node, br.neg_node) {
            adj_vsc[br.pos_node].push((br.neg_node, br.id, 1));
            adj_vsc[br.neg_node].push((br.pos_node, br.id, -1));
        } else {
            // Exact fundamental cycle: chord br (pos -> neg) minus tree path (pos -> neg) == 0!
            // v(br) - sum_{p in path} dir_p * v(p) == 0
            // => sum_{caps} B_cv * v_C = sum_{V-sources} rhs_v.
            let mut row = vec![0.0_f64; n_caps];
            let chord_slot = cap_slot_by_branch[bid].ok_or(
                DescriptorMnaError::NumericalFailure("internal capacitor branch slot missing"),
            )?;
            row[chord_slot] = 1.0;
            let mut rhs = 0.0_f64;
            if let Some(path) = tree_path_oriented(&adj_vsc, br.pos_node, br.neg_node) {
                for (p_bid, dir) in path {
                    match spec.branches[p_bid].kind {
                        MnaBranchKind::Capacitor { .. } => {
                            let s = cap_slot_by_branch[p_bid].ok_or(
                                DescriptorMnaError::NumericalFailure("internal capacitor slot missing"),
                            )?;
                            row[s] -= f64::from(dir);
                        }
                        MnaBranchKind::VoltageSource { voltage_v } => {
                            rhs += f64::from(dir) * voltage_v;
                        }
                        MnaBranchKind::IdealSwitch { .. } | MnaBranchKind::IdealDiode { .. } => {}
                        _ => {}
                    }
                }
            }
            b_cv.extend_from_slice(&row);
            rhs_v.push(rhs);
        }
    }

    // 4. Open I-source cutsets: contract all {R, C, L, V, closed-SW} branches!
    // Any non-ground component whose boundary contains ONLY CurrentSources (and open switches)
    // enforces sum_{leaving} i_src = 0 (open I-source cutset!).
    let mut uf_non_i = UnionFind::new(n);
    for br in &spec.branches {
        if !matches!(br.kind, MnaBranchKind::CurrentSource { .. })
            && !branch_is_open_switch_or_diode(br.kind, switch_closed)
        {
            uf_non_i.union(br.pos_node, br.neg_node);
        }
    }
    let gnd_non_i = uf_non_i.find(0);
    let mut non_i_roots: Vec<usize> = (0..n)
        .map(|node| uf_non_i.find(node))
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .filter(|&r| r != gnd_non_i)
        .collect();
    non_i_roots.sort_unstable();
    let mut open_i_source_cutsets = 0usize;
    let mut i_cutset_inconsistent_amps = 0.0_f64;
    for &comp_root in &non_i_roots {
        let mut incident_i_src = false;
        let mut net_i_leaving = 0.0_f64;
        for br in &spec.branches {
            if let MnaBranchKind::CurrentSource { current_a } = br.kind {
                let rp = uf_non_i.find(br.pos_node);
                let rn = uf_non_i.find(br.neg_node);
                if rp == comp_root && rn != comp_root {
                    incident_i_src = true;
                    net_i_leaving += current_a;
                } else if rn == comp_root && rp != comp_root {
                    incident_i_src = true;
                    net_i_leaving -= current_a;
                }
            }
        }
        if incident_i_src {
            open_i_source_cutsets += 1;
            i_cutset_inconsistent_amps = i_cutset_inconsistent_amps.max(net_i_leaving.abs());
        }
    }

    // 5. Fundamental LI-cutsets: contract all {R, C, V, closed-SW} branches!
    // For each non-ground contracted super-node G_k, KCL across G_k involves ONLY
    // {Inductor, CurrentSource} edges crossing G_k: sum_{L crossing} s_e i_L = -sum_{I crossing} s_e I_src!
    let mut uf_rcvs = UnionFind::new(n);
    for br in &spec.branches {
        let is_rcvs = matches!(
            br.kind,
            MnaBranchKind::Resistor { .. }
                | MnaBranchKind::Capacitor { .. }
                | MnaBranchKind::VoltageSource { .. }
        ) || branch_is_closed_switch_or_diode(br.kind, switch_closed);
        if is_rcvs {
            uf_rcvs.union(br.pos_node, br.neg_node);
        }
    }
    let gnd_rcvs = uf_rcvs.find(0);
    let rcvs_roots: Vec<usize> = (0..n)
        .map(|node| uf_rcvs.find(node))
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .filter(|&r| r != gnd_rcvs)
        .collect();
    let n_inds = ind_indices.len();
    let mut q_li = Vec::new();
    let mut rhs_i = Vec::new();
    for &comp_root in &rcvs_roots {
        let mut row = vec![0.0_f64; n_inds];
        let mut has_ind = false;
        let mut rhs = 0.0_f64;
        for br in &spec.branches {
            let rp = uf_rcvs.find(br.pos_node);
            let rn = uf_rcvs.find(br.neg_node);
            if rp == rn {
                continue;
            }
            let dir = if rp == comp_root {
                1.0
            } else if rn == comp_root {
                -1.0
            } else {
                0.0
            };
            if dir == 0.0 {
                continue;
            }
            match br.kind {
                MnaBranchKind::Inductor { .. } => {
                    let s = ind_slot_by_branch[br.id].ok_or(
                        DescriptorMnaError::NumericalFailure("internal inductor slot missing"),
                    )?;
                    row[s] += dir;
                    has_ind = true;
                }
                MnaBranchKind::CurrentSource { current_a } => {
                    // sum_L dir * i_L + sum_I dir * I_src == 0 => sum_L dir * i_L = -sum_I dir * I_src
                    rhs -= dir * current_a;
                }
                _ => {}
            }
        }
        if has_ind {
            q_li.extend_from_slice(&row);
            rhs_i.push(rhs);
        }
    }

    Ok(TopologicalConstraints {
        cap_indices,
        cap_farads,
        b_cv,
        rhs_v,
        ind_indices,
        ind_henries,
        q_li,
        rhs_i,
        v_and_closed_sw_loops,
        v_loop_inconsistent_volts,
        open_i_source_cutsets,
        i_cutset_inconsistent_amps,
        floating_components,
    })
}

/// Analyze exact structural rank and DAE index of `spec` under active switch mask `switch_closed`.
pub fn analyze_structural_index(
    spec: &MnaCircuitSpec,
    switch_closed: &[bool],
) -> Result<StructuralIndexReceipt, DescriptorMnaError> {
    let tc = extract_topological_constraints(spec, switch_closed)?;
    let n_ng = spec.num_nodes - 1;
    let n_ind = tc.ind_indices.len();
    let n_vs = spec
        .branches
        .iter()
        .filter(|b| {
            matches!(b.kind, MnaBranchKind::VoltageSource { .. })
                || branch_is_closed_switch_or_diode(b.kind, switch_closed)
        })
        .count();
    let mna_dim = n_ng + n_ind + n_vs;

    let cv_loops = tc.rhs_v.len();
    let li_cutsets = tc.rhs_i.len();
    let singular = tc.v_and_closed_sw_loops > 0
        || tc.open_i_source_cutsets > 0
        || tc.floating_components > 0;
    let rank_defect = tc.v_and_closed_sw_loops + tc.open_i_source_cutsets + tc.floating_components;
    let mna_rank = mna_dim.saturating_sub(rank_defect);

    let index = if singular {
        DaeStructuralIndex::SingularOrInconsistent
    } else if cv_loops > 0 || li_cutsets > 0 {
        DaeStructuralIndex::Index2Constrained {
            cap_v_loops: cv_loops,
            ind_i_cutsets: li_cutsets,
        }
    } else if n_vs > 0 || n_ng > tc.cap_indices.len() {
        DaeStructuralIndex::Index1RegularDae
    } else {
        DaeStructuralIndex::Index0Ode
    };

    Ok(StructuralIndexReceipt {
        index,
        non_ground_nodes: n_ng,
        branches: spec.branches.len(),
        v_and_closed_sw_loops: tc.v_and_closed_sw_loops,
        open_i_source_cutsets: tc.open_i_source_cutsets,
        floating_components: tc.floating_components,
        capacitor_v_loops: cv_loops,
        inductor_i_cutsets: li_cutsets,
        mna_matrix_dim: mna_dim,
        mna_structural_rank: mna_rank,
    })
}

// ---------------------------------------------------------------------------
// 3. Dense Gaussian Elimination Helper (Partial Pivoting, Deterministic)
// ---------------------------------------------------------------------------

fn solve_dense_linear(
    n: usize,
    a_row_major: &[f64],
    rhs: &[f64],
) -> Result<Vec<f64>, DescriptorMnaError> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if a_row_major.len() != n * n || rhs.len() != n {
        return Err(DescriptorMnaError::InvalidInput(
            "linear system dimension mismatch",
        ));
    }
    let mut a = a_row_major.to_vec();
    let mut b = rhs.to_vec();
    // Row equilibration (scaled partial pivoting) prevents false singularity when
    // MNA matrices mix stiff conductance/impedance stamps (2C/dt, 2L/dt) with
    // dimensionless +/-1 voltage-source or closed-switch constraint rows.
    let mut row_scale = vec![0.0_f64; n];
    for r in 0..n {
        let mut rmax = 0.0_f64;
        for c in 0..n {
            let v = a[r * n + c];
            if !v.is_finite() {
                return Err(DescriptorMnaError::NumericalFailure(
                    "non-finite entry in MNA linear matrix",
                ));
            }
            rmax = rmax.max(v.abs());
        }
        if rmax == 0.0 {
            return Err(DescriptorMnaError::NumericalFailure(
                "zero row in MNA matrix is singular",
            ));
        }
        row_scale[r] = rmax;
    }
    if b.iter().any(|v| !v.is_finite()) {
        return Err(DescriptorMnaError::NumericalFailure(
            "non-finite entry in MNA right-hand side",
        ));
    }
    let piv_tol = 1.0e-13;

    for col in 0..n {
        let mut piv_row = col;
        let mut piv_scaled = a[col * n + col].abs() / row_scale[col];
        for r in (col + 1)..n {
            let v = a[r * n + col].abs() / row_scale[r];
            if v > piv_scaled {
                piv_scaled = v;
                piv_row = r;
            }
        }
        if !piv_scaled.is_finite() || piv_scaled <= piv_tol {
            return Err(DescriptorMnaError::NumericalFailure(
                "MNA matrix is singular or rank-deficient",
            ));
        }
        if piv_row != col {
            for c in col..n {
                a.swap(col * n + c, piv_row * n + c);
            }
            b.swap(col, piv_row);
            row_scale.swap(col, piv_row);
        }
        let diag = a[col * n + col];
        for r in (col + 1)..n {
            let factor = a[r * n + col] / diag;
            if !factor.is_finite() {
                return Err(DescriptorMnaError::NumericalFailure(
                    "non-finite elimination factor in MNA linear solve",
                ));
            }
            if factor != 0.0 {
                a[r * n + col] = 0.0;
                for c in (col + 1)..n {
                    a[r * n + c] -= factor * a[col * n + c];
                }
                b[r] -= factor * b[col];
            }
        }
    }

    let mut x = vec![0.0_f64; n];
    for r in (0..n).rev() {
        let mut sum = b[r];
        for c in (r + 1)..n {
            sum -= a[r * n + c] * x[c];
        }
        let val = sum / a[r * n + r];
        if !val.is_finite() {
            return Err(DescriptorMnaError::NumericalFailure(
                "non-finite MNA linear solution",
            ));
        }
        x[r] = val;
    }
    Ok(x)
}

// ---------------------------------------------------------------------------
// 4. PO-12 Topology-Aware State Mapping & Distributional Impulse Projection
// ---------------------------------------------------------------------------

/// Policy governing inconsistent post-switch constraints (PO-12).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImpulsePolicy {
    /// Admit ideal-switch distributional impulse projection and emit an explicit
    /// [`ImpulseTransitionReceipt`] containing the exact charge/flux impulses and energy defect.
    AdmitDistributionalWithReceipt,
    /// Strictly refuse any topology transition that requires a distributional impulse
    /// (caller must add declared regularizing parasitics or fix the switching sequence).
    RefuseImpulse,
}

/// Classification of a topology transition across an ideal switch event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransitionKind {
    /// Post-switch algebraic constraints are satisfied by `(v_C^-, i_L^-)`:
    /// exact individual capacitor-charge and inductor-flux continuity holds.
    ImpulseFreeContinuous,
    /// Post-switch algebraic constraints conflict with `(v_C^-, i_L^-)`:
    /// exact weighted KKT distributional impulse projection jumped individual
    /// `v_C`/`i_L` while conserving cutset charge & loop flux and dissipating `|energy_defect_j|`.
    DistributionalImpulse,
}

/// Complete PO-12 receipt emitted by [`project_switch_transition`].
#[derive(Debug, Clone, PartialEq)]
pub struct ImpulseTransitionReceipt {
    /// Whether the transition was impulse-free or required a distributional impulse.
    pub kind: TransitionKind,
    /// Structural DAE index of the post-switch topology.
    pub post_switch_index: StructuralIndexReceipt,
    /// Pre-switch capacitor voltages `v_C^-` [V].
    pub pre_v_c: Vec<f64>,
    /// Post-switch capacitor voltages `v_C^+` [V].
    pub post_v_c: Vec<f64>,
    /// Pre-switch inductor currents `i_L^-` [A].
    pub pre_i_l: Vec<f64>,
    /// Post-switch inductor currents `i_L^+` [A].
    pub post_i_l: Vec<f64>,
    /// Exact Dirac loop charge impulses `lambda_q` [C] (one per fundamental CV-loop).
    pub charge_impulses_c: Vec<f64>,
    /// Exact Dirac cutset flux impulses `lambda_phi` [Wb = V*s] (one per fundamental LI-cutset).
    pub flux_impulses_wb: Vec<f64>,
    /// KVL/KCL violation under the naive (wrong) state-continuity assumption `(v_C^-, i_L^-)`.
    pub naive_continuous_residual: f64,
    /// KVL/KCL residual of the projected post-switch state `(v_C^+, i_L^+)` (`< 1e-12`).
    pub post_switch_constraint_residual: f64,
    /// Total stored electromagnetic energy `1/2 sum C v^2 + 1/2 sum L i^2` before switch [J].
    pub energy_before_j: f64,
    /// Total stored electromagnetic energy after switch [J].
    pub energy_after_j: f64,
    /// Impulse work delivered BY independent voltage/current sources during the switch [J].
    pub source_impulse_work_j: f64,
    /// Exact distributional energy defect `(energy_after_j - energy_before_j) - source_impulse_work_j` [J]
    /// (`<= 0`, equal to `-1/2 lambda^T S lambda`, representing energy lost in the ideal switch impulse).
    pub energy_defect_j: f64,
}

/// Project pre-switch differential state `(pre_v_c, pre_i_l)` onto the post-switch consistent
/// constraint manifold under `switch_closed_after`, enforcing PO-12 distributional impulse honesty.
pub fn project_switch_transition(
    spec: &MnaCircuitSpec,
    switch_closed_after: &[bool],
    pre_v_c: &[f64],
    pre_i_l: &[f64],
    policy: ImpulsePolicy,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<ImpulseTransitionReceipt, DescriptorMnaError> {
    if cancelled() {
        return Err(DescriptorMnaError::Cancelled);
    }
    let tc = extract_topological_constraints(spec, switch_closed_after)?;
    let post_index = analyze_structural_index(spec, switch_closed_after)?;
    if post_index.index == DaeStructuralIndex::SingularOrInconsistent {
        let reason = if tc.v_and_closed_sw_loops > 0 {
            if tc.v_loop_inconsistent_volts > 1.0e-12 {
                "shorted_voltage_source_loop_inconsistent"
            } else {
                "redundant_voltage_source_or_closed_switch_loop"
            }
        } else if tc.open_i_source_cutsets > 0 {
            if tc.i_cutset_inconsistent_amps > 1.0e-12 {
                "open_current_source_cutset_inconsistent"
            } else {
                "open_current_source_cutset_singular"
            }
        } else {
            "floating_isolated_subgraph"
        };
        return Err(DescriptorMnaError::SingularOrInconsistentTopology {
            reason,
            structural_rank: post_index.mna_structural_rank,
            required_rank: post_index.mna_matrix_dim,
        });
    }

    let nc = tc.cap_indices.len();
    let nl = tc.ind_indices.len();
    if pre_v_c.len() != nc || pre_i_l.len() != nl {
        return Err(DescriptorMnaError::InvalidInput(
            "pre_v_c or pre_i_l length mismatch",
        ));
    }
    if pre_v_c.iter().any(|v| !v.is_finite()) || pre_i_l.iter().any(|v| !v.is_finite()) {
        return Err(DescriptorMnaError::InvalidInput(
            "pre-switch state entries must be finite",
        ));
    }

    let n_cv = tc.rhs_v.len();
    let n_li = tc.rhs_i.len();

    // 1. Evaluate naive-continuity residuals B_cv v_C^- - rhs_v and Q_li i_L^- - rhs_i:
    let mut r_cv = vec![0.0_f64; n_cv];
    for r in 0..n_cv {
        let mut s = 0.0_f64;
        for c in 0..nc {
            s += tc.b_cv[r * nc + c] * pre_v_c[c];
        }
        r_cv[r] = s - tc.rhs_v[r];
    }
    let mut r_li = vec![0.0_f64; n_li];
    for r in 0..n_li {
        let mut s = 0.0_f64;
        for c in 0..nl {
            s += tc.q_li[r * nl + c] * pre_i_l[c];
        }
        r_li[r] = s - tc.rhs_i[r];
    }
    let naive_res = r_cv
        .iter()
        .chain(&r_li)
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);

    let energy_before_j: f64 = tc
        .cap_farads
        .iter()
        .zip(pre_v_c)
        .map(|(&c, &v)| 0.5 * c * v * v)
        .sum::<f64>()
        + tc.ind_henries
            .iter()
            .zip(pre_i_l)
            .map(|(&l, &i)| 0.5 * l * i * i)
            .sum::<f64>();

    if naive_res <= 1.0e-12 {
        return Ok(ImpulseTransitionReceipt {
            kind: TransitionKind::ImpulseFreeContinuous,
            post_switch_index: post_index,
            pre_v_c: pre_v_c.to_vec(),
            post_v_c: pre_v_c.to_vec(),
            pre_i_l: pre_i_l.to_vec(),
            post_i_l: pre_i_l.to_vec(),
            charge_impulses_c: vec![0.0; n_cv],
            flux_impulses_wb: vec![0.0; n_li],
            naive_continuous_residual: naive_res,
            post_switch_constraint_residual: naive_res,
            energy_before_j,
            energy_after_j: energy_before_j,
            source_impulse_work_j: 0.0,
            energy_defect_j: 0.0,
        });
    }

    // 2. Exact weighted KKT distributional impulse solve:
    // Capacitive loops: (B_cv C^-1 B_cv^T) lambda_q = B_cv v_C^- - rhs_v
    let mut post_v_c = pre_v_c.to_vec();
    let charge_impulses_c = if n_cv > 0 {
        let mut s_cv = vec![0.0_f64; n_cv * n_cv];
        for r1 in 0..n_cv {
            for r2 in 0..n_cv {
                let mut sum = 0.0_f64;
                for c in 0..nc {
                    sum += tc.b_cv[r1 * nc + c] * tc.b_cv[r2 * nc + c] / tc.cap_farads[c];
                }
                s_cv[r1 * n_cv + r2] = sum;
            }
        }
        let lam_q = solve_dense_linear(n_cv, &s_cv, &r_cv)?;
        for c in 0..nc {
            let mut bt_lam = 0.0_f64;
            for r in 0..n_cv {
                bt_lam += tc.b_cv[r * nc + c] * lam_q[r];
            }
            post_v_c[c] -= bt_lam / tc.cap_farads[c];
        }
        lam_q
    } else {
        Vec::new()
    };

    // Inductive cutsets: (Q_li L^-1 Q_li^T) lambda_phi = Q_li i_L^- - rhs_i
    let mut post_i_l = pre_i_l.to_vec();
    let flux_impulses_wb = if n_li > 0 {
        let mut s_li = vec![0.0_f64; n_li * n_li];
        for r1 in 0..n_li {
            for r2 in 0..n_li {
                let mut sum = 0.0_f64;
                for c in 0..nl {
                    sum += tc.q_li[r1 * nl + c] * tc.q_li[r2 * nl + c] / tc.ind_henries[c];
                }
                s_li[r1 * n_li + r2] = sum;
            }
        }
        let lam_phi = solve_dense_linear(n_li, &s_li, &r_li)?;
        for c in 0..nl {
            let mut qt_lam = 0.0_f64;
            for r in 0..n_li {
                qt_lam += tc.q_li[r * nl + c] * lam_phi[r];
            }
            post_i_l[c] -= qt_lam / tc.ind_henries[c];
        }
        lam_phi
    } else {
        Vec::new()
    };

    // Verify post-switch algebraic constraints hold to machine precision:
    let mut post_res = 0.0_f64;
    for r in 0..n_cv {
        let mut s = 0.0_f64;
        for c in 0..nc {
            s += tc.b_cv[r * nc + c] * post_v_c[c];
        }
        post_res = post_res.max((s - tc.rhs_v[r]).abs());
    }
    for r in 0..n_li {
        let mut s = 0.0_f64;
        for c in 0..nl {
            s += tc.q_li[r * nl + c] * post_i_l[c];
        }
        post_res = post_res.max((s - tc.rhs_i[r]).abs());
    }

    let energy_after_j: f64 = tc
        .cap_farads
        .iter()
        .zip(&post_v_c)
        .map(|(&c, &v)| 0.5 * c * v * v)
        .sum::<f64>()
        + tc.ind_henries
            .iter()
            .zip(&post_i_l)
            .map(|(&l, &i)| 0.5 * l * i * i)
            .sum::<f64>();
    let source_impulse_work_j: f64 = tc
        .rhs_v
        .iter()
        .zip(&charge_impulses_c)
        .map(|(&rhs, &lq)| -rhs * lq)
        .sum::<f64>()
        + tc.rhs_i
            .iter()
            .zip(&flux_impulses_wb)
            .map(|(&rhs, &lp)| -rhs * lp)
            .sum::<f64>();
    let energy_defect_j = (energy_after_j - energy_before_j) - source_impulse_work_j;
    let max_impulse = charge_impulses_c
        .iter()
        .chain(&flux_impulses_wb)
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);

    if policy == ImpulsePolicy::RefuseImpulse {
        return Err(DescriptorMnaError::ImpulseRefused {
            energy_defect_j,
            max_impulse,
            naive_residual: naive_res,
        });
    }

    Ok(ImpulseTransitionReceipt {
        kind: TransitionKind::DistributionalImpulse,
        post_switch_index: post_index,
        pre_v_c: pre_v_c.to_vec(),
        post_v_c,
        pre_i_l: pre_i_l.to_vec(),
        post_i_l,
        charge_impulses_c,
        flux_impulses_wb,
        naive_continuous_residual: naive_res,
        post_switch_constraint_residual: post_res,
        energy_before_j,
        energy_after_j,
        source_impulse_work_j,
        energy_defect_j,
    })
}

// ---------------------------------------------------------------------------
// 5. Consistent Initialization, Implicit-Midpoint MNA Stepper & Energy Ledger
// ---------------------------------------------------------------------------

/// Differential state `(v_C, i_L)` plus active switch/diode mask of a descriptor MNA circuit.
#[derive(Debug, Clone, PartialEq)]
pub struct MnaState {
    /// Capacitor branch voltages [V] in canonical capacitor branch order.
    pub v_c: Vec<f64>,
    /// Inductor branch currents [A] in canonical inductor branch order.
    pub i_l: Vec<f64>,
    /// Active boolean switch/diode closure states (`true = closed/conducting`, `false = open/blocking`).
    pub switch_closed: Vec<bool>,
}

/// Complete step receipt from [`step_mna_implicit_midpoint`] with independent KCL/KVL/Tellegen
/// and First-Law energy balance accounting.
#[derive(Debug, Clone, PartialEq)]
pub struct MnaStepReceipt {
    /// Updated end-of-step differential state.
    pub next_state: MnaState,
    /// Midpoint non-ground node voltages [V].
    pub node_voltages_mid_v: Vec<f64>,
    /// Midpoint branch voltages `v_b = v_pos - v_neg` [V] for every branch.
    pub branch_voltages_mid_v: Vec<f64>,
    /// Midpoint branch currents `i_b` (`pos -> neg`) [A] for every branch.
    pub branch_currents_mid_a: Vec<f64>,
    /// Exact algebraic KCL/KVL/Tellegen receipt at the step midpoint.
    pub tellegen: KclKvlTellegenReceipt,
    /// Stored energy before step [J].
    pub energy_before_j: f64,
    /// Stored energy after step [J].
    pub energy_after_j: f64,
    /// Resistive dissipation `sum_R dt * v_R^2 / R` [J] (`>= 0`).
    pub dissipated_j: f64,
    /// Electrical work supplied BY independent voltage & current sources [J].
    pub supplied_j: f64,
    /// First-Law step balance defect `(energy_after - energy_before) + dissipated - supplied` [J].
    pub energy_balance_defect_j: f64,
}

/// Verify consistent initial conditions at `dt = 0` for `state` on `spec`: refuses any
/// singular topology or inconsistent capacitor-loop / inductor-cutset initial state.
pub fn verify_consistent_initial_state(
    spec: &MnaCircuitSpec,
    state: &MnaState,
    tol: f64,
) -> Result<StructuralIndexReceipt, DescriptorMnaError> {
    if !tol.is_finite() || tol < 0.0 {
        return Err(DescriptorMnaError::InvalidInput(
            "consistency tolerance must be finite non-negative",
        ));
    }
    let rcpt = project_switch_transition(
        spec,
        &state.switch_closed,
        &state.v_c,
        &state.i_l,
        ImpulsePolicy::AdmitDistributionalWithReceipt,
        &mut || false,
    )?;
    if rcpt.naive_continuous_residual > tol {
        return Err(DescriptorMnaError::InconsistentInitialConditions {
            residual: rcpt.naive_continuous_residual,
            reason: "initial_v_c_or_i_l_violates_algebraic_kvl_kcl_constraints",
        });
    }
    Ok(rcpt.post_switch_index)
}

/// Advance a fixed-mode MNA circuit over `dt_s > 0` using the exact energy-conserving
/// implicit-midpoint (trapezoidal) descriptor stamp.
pub fn step_mna_implicit_midpoint(
    spec: &MnaCircuitSpec,
    state: &MnaState,
    dt_s: f64,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<MnaStepReceipt, DescriptorMnaError> {
    if cancelled() {
        return Err(DescriptorMnaError::Cancelled);
    }
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(DescriptorMnaError::InvalidInput(
            "dt_s must be finite positive",
        ));
    }
    let idx = analyze_structural_index(spec, &state.switch_closed)?;
    if idx.index == DaeStructuralIndex::SingularOrInconsistent {
        return Err(DescriptorMnaError::SingularOrInconsistentTopology {
            reason: "singular_topology_cannot_step",
            structural_rank: idx.mna_structural_rank,
            required_rank: idx.mna_matrix_dim,
        });
    }
    let cap_indices = spec.capacitor_branch_indices();
    let ind_indices = spec.inductor_branch_indices();
    if state.v_c.len() != cap_indices.len() || state.i_l.len() != ind_indices.len() {
        return Err(DescriptorMnaError::InvalidInput(
            "MnaState capacitor/inductor length mismatch",
        ));
    }
    if state.v_c.iter().any(|v| !v.is_finite()) || state.i_l.iter().any(|v| !v.is_finite()) {
        return Err(DescriptorMnaError::InvalidInput(
            "MnaState entries must be finite",
        ));
    }

    let n_ng = spec.num_nodes - 1;
    let n_ind = ind_indices.len();
    let mut vs_branch_ids = Vec::new();
    for br in &spec.branches {
        if matches!(br.kind, MnaBranchKind::VoltageSource { .. })
            || branch_is_closed_switch_or_diode(br.kind, &state.switch_closed)
        {
            vs_branch_ids.push(br.id);
        }
    }
    let n_vs = vs_branch_ids.len();
    let dim = n_ng + n_ind + n_vs;

    let mut mat = vec![0.0_f64; dim * dim];
    let mut rhs = vec![0.0_f64; dim];

    let mut cap_slot = 0usize;
    let mut ind_slot = 0usize;
    let mut vs_slot = 0usize;

    fn stamp_g(mat: &mut [f64], dim: usize, p: usize, q: usize, g: f64) {
        if p > 0 {
            mat[(p - 1) * dim + (p - 1)] += g;
        }
        if q > 0 {
            mat[(q - 1) * dim + (q - 1)] += g;
        }
        if p > 0 && q > 0 {
            mat[(p - 1) * dim + (q - 1)] -= g;
            mat[(q - 1) * dim + (p - 1)] -= g;
        }
    }
    fn stamp_i_rhs(rhs: &mut [f64], p: usize, q: usize, i_p_to_q: f64) {
        // KCL: sum_{leaving node} i = 0 => moving a known branch current i (pos -> neg) to RHS gives -i at pos, +i at neg
        if p > 0 {
            rhs[p - 1] -= i_p_to_q;
        }
        if q > 0 {
            rhs[q - 1] += i_p_to_q;
        }
    }

    let mut cap_slots_by_branch = vec![None; spec.branches.len()];
    let mut ind_slots_by_branch = vec![None; spec.branches.len()];
    let mut vs_slots_by_branch = vec![None; spec.branches.len()];

    for br in &spec.branches {
        let p = br.pos_node;
        let q = br.neg_node;
        match br.kind {
            MnaBranchKind::Resistor { ohms } => {
                stamp_g(&mut mat, dim, p, q, 1.0 / ohms);
            }
            MnaBranchKind::Capacitor { farads } => {
                let g_eq = 2.0 * farads / dt_s;
                let vc0 = state.v_c[cap_slot];
                stamp_g(&mut mat, dim, p, q, g_eq);
                // i_C_mid = g_eq * v_C_mid - g_eq * vc0 => known part (-g_eq * vc0) moves to RHS as +g_eq * vc0 at pos, -g_eq * vc0 at neg!
                stamp_i_rhs(&mut rhs, p, q, -g_eq * vc0);
                cap_slots_by_branch[br.id] = Some(cap_slot);
                cap_slot += 1;
            }
            MnaBranchKind::Inductor { henries } => {
                let row = n_ng + ind_slot;
                let r_eq = 2.0 * henries / dt_s;
                let il0 = state.i_l[ind_slot];
                // KCL contribution of unknown i_L_mid:
                if p > 0 {
                    mat[(p - 1) * dim + row] += 1.0;
                    mat[row * dim + (p - 1)] += 1.0;
                }
                if q > 0 {
                    mat[(q - 1) * dim + row] -= 1.0;
                    mat[row * dim + (q - 1)] -= 1.0;
                }
                // Branch law: v_pos - v_neg - r_eq * i_L_mid = -r_eq * il0
                mat[row * dim + row] -= r_eq;
                rhs[row] = -r_eq * il0;
                ind_slots_by_branch[br.id] = Some(ind_slot);
                ind_slot += 1;
            }
            MnaBranchKind::VoltageSource { voltage_v } => {
                let row = n_ng + n_ind + vs_slot;
                if p > 0 {
                    mat[(p - 1) * dim + row] += 1.0;
                    mat[row * dim + (p - 1)] += 1.0;
                }
                if q > 0 {
                    mat[(q - 1) * dim + row] -= 1.0;
                    mat[row * dim + (q - 1)] -= 1.0;
                }
                rhs[row] = voltage_v;
                vs_slots_by_branch[br.id] = Some(vs_slot);
                vs_slot += 1;
            }
            MnaBranchKind::CurrentSource { current_a } => {
                stamp_i_rhs(&mut rhs, p, q, current_a);
            }
            MnaBranchKind::IdealSwitch { switch_id } | MnaBranchKind::IdealDiode { switch_id } => {
                if state.switch_closed[switch_id] {
                    let row = n_ng + n_ind + vs_slot;
                    if p > 0 {
                        mat[(p - 1) * dim + row] += 1.0;
                        mat[row * dim + (p - 1)] += 1.0;
                    }
                    if q > 0 {
                        mat[(q - 1) * dim + row] -= 1.0;
                        mat[row * dim + (q - 1)] -= 1.0;
                    }
                    rhs[row] = 0.0;
                    vs_slots_by_branch[br.id] = Some(vs_slot);
                    vs_slot += 1;
                }
            }
        }
    }

    let sol = solve_dense_linear(dim, &mat, &rhs)?;
    let v_node_mid = sol[..n_ng].to_vec();

    let node_v = |node: usize| -> f64 {
        if node == 0 {
            0.0
        } else {
            v_node_mid[node - 1]
        }
    };

    let mut branch_v_mid = Vec::with_capacity(spec.branches.len());
    let mut branch_i_mid = Vec::with_capacity(spec.branches.len());
    let mut next_v_c = state.v_c.clone();
    let mut next_i_l = state.i_l.clone();
    let mut energy_before_j = 0.0_f64;
    let mut energy_after_j = 0.0_f64;
    let mut dissipated_j = 0.0_f64;
    let mut supplied_j = 0.0_f64;

    for br in &spec.branches {
        let vb = node_v(br.pos_node) - node_v(br.neg_node);
        let ib = match br.kind {
            MnaBranchKind::Resistor { ohms } => {
                let i = vb / ohms;
                dissipated_j += dt_s * vb * i;
                i
            }
            MnaBranchKind::Capacitor { farads } => {
                let s = cap_slots_by_branch[br.id].ok_or(
                    DescriptorMnaError::NumericalFailure("internal capacitor slot missing"),
                )?;
                let v0 = state.v_c[s];
                let v1 = 2.0 * vb - v0;
                next_v_c[s] = v1;
                energy_before_j += 0.5 * farads * v0 * v0;
                energy_after_j += 0.5 * farads * v1 * v1;
                farads * (v1 - v0) / dt_s
            }
            MnaBranchKind::Inductor { henries } => {
                let s = ind_slots_by_branch[br.id].ok_or(
                    DescriptorMnaError::NumericalFailure("internal inductor slot missing"),
                )?;
                let i_mid = sol[n_ng + s];
                let i0 = state.i_l[s];
                let i1 = 2.0 * i_mid - i0;
                next_i_l[s] = i1;
                energy_before_j += 0.5 * henries * i0 * i0;
                energy_after_j += 0.5 * henries * i1 * i1;
                i_mid
            }
            MnaBranchKind::VoltageSource { .. } => {
                let s = vs_slots_by_branch[br.id].ok_or(
                    DescriptorMnaError::NumericalFailure("internal voltage source slot missing"),
                )?;
                let i_mid = sol[n_ng + n_ind + s];
                // Passive sign convention: v * i > 0 absorbs power, so source supplies -v * i!
                supplied_j -= dt_s * vb * i_mid;
                i_mid
            }
            MnaBranchKind::CurrentSource { current_a } => {
                supplied_j -= dt_s * vb * current_a;
                current_a
            }
            MnaBranchKind::IdealSwitch { switch_id } | MnaBranchKind::IdealDiode { switch_id } => {
                if state.switch_closed[switch_id] {
                    let s = vs_slots_by_branch[br.id].ok_or(
                        DescriptorMnaError::NumericalFailure("internal closed switch slot missing"),
                    )?;
                    sol[n_ng + n_ind + s]
                } else {
                    0.0
                }
            }
        };
        branch_v_mid.push(vb);
        branch_i_mid.push(ib);
    }

    let inc = IncidenceMatrix::from_spec(spec)?;
    let tellegen = inc.audit_tellegen(&v_node_mid, &branch_v_mid, &branch_i_mid)?;
    let energy_balance_defect_j = (energy_after_j - energy_before_j) + dissipated_j - supplied_j;
    if !energy_before_j.is_finite()
        || !energy_after_j.is_finite()
        || !dissipated_j.is_finite()
        || !supplied_j.is_finite()
        || !energy_balance_defect_j.is_finite()
    {
        return Err(DescriptorMnaError::NumericalFailure(
            "MNA step energy accounting overflowed finite range",
        ));
    }

    Ok(MnaStepReceipt {
        next_state: MnaState {
            v_c: next_v_c,
            i_l: next_i_l,
            switch_closed: state.switch_closed.clone(),
        },
        node_voltages_mid_v: v_node_mid,
        branch_voltages_mid_v: branch_v_mid,
        branch_currents_mid_a: branch_i_mid,
        tellegen,
        energy_before_j,
        energy_after_j,
        dissipated_j,
        supplied_j,
        energy_balance_defect_j,
    })
}

// ---------------------------------------------------------------------------
// 6. Hybrid Switch / Diode Complementarity, Certified Event Bracketing & ModeLedger
// ---------------------------------------------------------------------------

/// One certified commutation event recorded in [`ModeLedger`].
#[derive(Debug, Clone, PartialEq)]
pub struct CommutationEventReceipt {
    /// Step index in which commutation occurred.
    pub step_index: usize,
    /// Superdense micro-step ordering simultaneous or chained commutations.
    pub micro_step: u32,
    /// Certified physical event time `t_event` [s].
    pub event_time_s: f64,
    /// Bracket width of the certified zero-crossing event time [s].
    pub event_time_bracket_s: f64,
    /// True because `t_event` was certified by sign-change bracketing.
    pub event_time_certified: bool,
    /// Explicitly FALSE per PO-12: certifying an event time alone NEVER certifies
    /// that the post-switch DAE is impulse-free or well-posed (that requires
    /// [`Self::impulse_receipt`]).
    pub event_time_certifies_post_switch_well_posedness: bool,
    /// Switch/diode closure mask before commutation.
    pub mode_before: Vec<bool>,
    /// Switch/diode closure mask after commutation.
    pub mode_after: Vec<bool>,
    /// PO-12 post-switch impulse projection & structural index receipt.
    pub impulse_receipt: ImpulseTransitionReceipt,
}

/// Deterministic append-only ledger of all switch/diode commutations for bit-exact replay.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModeLedger {
    /// Ordered commutation events.
    pub events: Vec<CommutationEventReceipt>,
}

/// Advance a hybrid ideal-switch/diode MNA circuit over `[t_start_s, t_start_s + dt_s]`
/// using a time-varying source evaluator `source_eval(t_s) -> MnaCircuitSpec`,
/// detecting diode complementarity violations (`v_diode > tol` when open, `i_diode < -tol`
/// when closed), bracketing exact commutation times, projecting post-switch states via
/// PO-12 [`project_switch_transition`], enforcing [`MAX_COMMUTATIONS_PER_STEP`] Zeno/chatter
/// protection, and appending every event to `ledger`.
#[allow(clippy::too_many_arguments)]
pub fn advance_hybrid_diode_step<F>(
    mut spec_at_time: F,
    state: &MnaState,
    t_start_s: f64,
    dt_s: f64,
    step_index: usize,
    policy: ImpulsePolicy,
    ledger: &mut ModeLedger,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<MnaStepReceipt, DescriptorMnaError>
where
    F: FnMut(f64) -> Result<MnaCircuitSpec, DescriptorMnaError>,
{
    if cancelled() {
        return Err(DescriptorMnaError::Cancelled);
    }
    if !t_start_s.is_finite() || !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(DescriptorMnaError::InvalidInput(
            "advance_hybrid_diode_step requires finite t_start_s and dt_s > 0",
        ));
    }

    let mut cur_state = state.clone();
    let mut t_cur = t_start_s;
    let t_end = t_start_s + dt_s;
    let mut commutations = 0usize;
    let mut micro_step = 0u32;
    let mut total_dissipated = 0.0_f64;
    let mut total_supplied = 0.0_f64;
    let mut initial_energy_j: Option<f64> = None;
    let mut current_energy_j: Option<f64> = None;
    let mut last_accepted: Option<MnaStepReceipt> = None;
    let mut step_events: Vec<CommutationEventReceipt> = Vec::new();
    let h_probe = (1.0e-12 * dt_s).max(1.0e-15);
    let h_eps = (1.0e-13 * dt_s).max(4.0 * f64::EPSILON * t_end.abs().max(dt_s));
    let mut window_h = dt_s;

    loop {
        if cancelled() {
            return Err(DescriptorMnaError::Cancelled);
        }
        let h_rem = t_end - t_cur;
        if h_rem <= h_eps {
            if let Some(mut out) = last_accepted {
                let e0 = initial_energy_j.unwrap_or(out.energy_before_j);
                let e1 = current_energy_j.unwrap_or(out.energy_after_j);
                out.next_state = cur_state;
                out.energy_before_j = e0;
                out.energy_after_j = e1;
                out.dissipated_j = total_dissipated;
                out.supplied_j = total_supplied;
                out.energy_balance_defect_j = (e1 - e0) + total_dissipated - total_supplied;
                ledger.events.extend(step_events);
                return Ok(out);
            }
            let spec_end = spec_at_time(t_end)?;
            let mut out = step_mna_implicit_midpoint(
                &spec_end,
                &cur_state,
                h_eps,
                cancelled,
            )?;
            let e0 = initial_energy_j.unwrap_or(out.energy_before_j);
            out.energy_before_j = e0;
            out.dissipated_j = total_dissipated + out.dissipated_j;
            out.supplied_j = total_supplied + out.supplied_j;
            out.energy_balance_defect_j =
                (out.energy_after_j - e0) + out.dissipated_j - out.supplied_j;
            ledger.events.extend(step_events);
            return Ok(out);
        }

        let find_violated_diode = |spec_p: &MnaCircuitSpec, rec: &MnaStepReceipt, st_p: &MnaState| {
            spec_p.branches.iter().find_map(|br| {
                if let MnaBranchKind::IdealDiode { switch_id } = br.kind {
                    let closed = st_p.switch_closed[switch_id];
                    let v = rec.branch_voltages_mid_v[br.id];
                    let i = rec.branch_currents_mid_a[br.id];
                    if !closed && v > 1.0e-9 {
                        Some((br.id, switch_id, false, v))
                    } else if closed && i < -1.0e-9 {
                        Some((br.id, switch_id, true, i))
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
        };

        // 1. Check diode complementarity instantaneously at t_cur so an already-violated
        //    mode or zero-time chatter is caught immediately before advancing.
        let h_start = h_probe.min(0.25 * h_rem).max(1.0e-15);
        let spec_start = spec_at_time(t_cur)?;
        let start_probe = step_mna_implicit_midpoint(&spec_start, &cur_state, h_start, cancelled)?;
        if initial_energy_j.is_none() {
            initial_energy_j = Some(start_probe.energy_before_j);
        }

        let start_violation = find_violated_diode(&spec_start, &start_probe, &cur_state);
        let h_try = window_h.min(h_rem);
        let t_try_end = t_cur + h_try;
        let (diode_branch_id, diode_sw_id, was_closed, already_violated_at_start, lo_bound_h, hi_bound_h) =
            if let Some((bid, sw_id, closed, _)) = start_violation {
                (bid, sw_id, closed, true, 0.0_f64, 0.0_f64)
            } else {
                // 2. Trial implicit-midpoint step over [t_cur, t_try_end], checking BOTH midpoint
                //    and instantaneous end-of-window diode complementarity so zero crossings in
                //    (t_mid, t_try_end] are never missed and bisection always brackets the earliest root!
                let t_mid = t_cur + 0.5 * h_try;
                let spec_mid = spec_at_time(t_mid)?;
                let trial = step_mna_implicit_midpoint(&spec_mid, &cur_state, h_try, cancelled)?;
                let spec_try_end = spec_at_time(t_try_end)?;
                let end_probe =
                    step_mna_implicit_midpoint(&spec_try_end, &trial.next_state, h_start, cancelled)?;

                if let Some((bid, sw_id, closed, _)) =
                    find_violated_diode(&spec_mid, &trial, &cur_state)
                {
                    // Midpoint is already violated -> earliest crossing lies strictly in [0, 0.5 * h_try].
                    (bid, sw_id, closed, false, 0.0_f64, 0.5 * h_try)
                } else if let Some((bid, sw_id, closed, _)) =
                    find_violated_diode(&spec_try_end, &end_probe, &trial.next_state)
                {
                    // Midpoint clean, window end violated -> earliest crossing lies in [0.5 * h_try, h_try].
                    (bid, sw_id, closed, false, 0.5 * h_try, h_try)
                } else {
                    total_dissipated += trial.dissipated_j;
                    total_supplied += trial.supplied_j;
                    current_energy_j = Some(trial.energy_after_j);
                    if h_try >= h_rem - h_eps {
                        let e0 = initial_energy_j.unwrap_or(trial.energy_before_j);
                        let mut out = trial;
                        out.energy_before_j = e0;
                        out.dissipated_j = total_dissipated;
                        out.supplied_j = total_supplied;
                        out.energy_balance_defect_j =
                            (out.energy_after_j - e0) + total_dissipated - total_supplied;
                        ledger.events.extend(step_events);
                        return Ok(out);
                    }
                    cur_state = trial.next_state.clone();
                    last_accepted = Some(trial);
                    t_cur = t_try_end;
                    window_h = (2.0 * window_h).min(dt_s);
                    continue;
                }
            };

        commutations += 1;
        if commutations > MAX_COMMUTATIONS_PER_STEP {
            return Err(DescriptorMnaError::ZenoOrChatterDetected {
                commutations,
                limit: MAX_COMMUTATIONS_PER_STEP,
                time_s: t_cur,
            });
        }

        // Bracket the exact commutation time h_star in [0, upper_bound_h] where the
        // INSTANTANEOUS diode guard AT t_cur + h (NOT the midpoint t_cur + 0.5*h!) crosses 0.
        let (h_event, bracket_s, bracket_sign_change_verified) = if already_violated_at_start {
            // Violation was already present at the left endpoint t_cur; no interior
            // sign-change crossing was bracketed.
            (0.0, 0.0, true)
        } else {
            let mut guard_at_end =
                |h: f64, cancelled: &mut dyn FnMut() -> bool| -> Result<f64, DescriptorMnaError> {
                    let st_at_h = if h <= h_probe {
                        cur_state.clone()
                    } else {
                        let s_mid = spec_at_time(t_cur + 0.5 * h)?;
                        let step_h = step_mna_implicit_midpoint(
                            &s_mid,
                            &cur_state,
                            h,
                            &mut || cancelled(),
                        )?;
                        step_h.next_state
                    };
                    let s_end = spec_at_time(t_cur + h)?;
                    let hh = h_probe.min(0.25 * h_rem).max(1.0e-15);
                    let probe =
                        step_mna_implicit_midpoint(&s_end, &st_at_h, hh, &mut || cancelled())?;
                    Ok(if was_closed {
                        probe.branch_currents_mid_a[diode_branch_id] // positive -> negative
                    } else {
                        probe.branch_voltages_mid_v[diode_branch_id] // negative -> positive
                    })
                };

            let mut lo = lo_bound_h;
            let mut hi = hi_bound_h;
            // Verify instantaneous guard sign at the refined half-window endpoint so curvature
            // difference between step-average midpoint and instantaneous probe can never trap
            // bisection on a same-sign subinterval!
            if lo > 0.0 {
                let g_lo = guard_at_end(lo, cancelled)?;
                let lo_violated = if was_closed { g_lo < 0.0 } else { g_lo > 0.0 };
                if lo_violated {
                    hi = lo;
                    lo = 0.0;
                }
            } else if hi < h_try {
                let g_hi = guard_at_end(hi, cancelled)?;
                let hi_violated = if was_closed { g_hi < 0.0 } else { g_hi > 0.0 };
                if !hi_violated {
                    lo = hi;
                    hi = h_try;
                }
            }
            for _ in 0..42 {
                if cancelled() {
                    return Err(DescriptorMnaError::Cancelled);
                }
                let mid = 0.5 * (lo + hi);
                let gm = guard_at_end(mid, cancelled)?;
                let violated = if was_closed { gm < 0.0 } else { gm > 0.0 };
                if violated {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            let g_lo_end = guard_at_end(lo, cancelled)?;
            let g_hi_end = guard_at_end(hi, cancelled)?;
            let lo_clean = if was_closed { g_lo_end >= 0.0 } else { g_lo_end <= 0.0 };
            let hi_viol = if was_closed { g_hi_end < 0.0 } else { g_hi_end > 0.0 };
            let width = hi - lo;
            let sign_bracket_ok = lo_clean && hi_viol && width.is_finite() && width >= 0.0;
            (0.5 * (lo + hi), width, sign_bracket_ok)
        };

        if h_event > 1.0e-14 * dt_s {
            let s_pre = spec_at_time(t_cur + 0.5 * h_event)?;
            let pre_step = step_mna_implicit_midpoint(&s_pre, &cur_state, h_event, cancelled)?;
            total_dissipated += pre_step.dissipated_j;
            total_supplied += pre_step.supplied_j;
            cur_state = pre_step.next_state.clone();
            last_accepted = Some(pre_step);
            t_cur += h_event;
        }

        let mode_before = cur_state.switch_closed.clone();
        let mut mode_after = mode_before.clone();
        mode_after[diode_sw_id] = !was_closed;

        let spec_evt = spec_at_time(t_cur)?;
        let imp = project_switch_transition(
            &spec_evt,
            &mode_after,
            &cur_state.v_c,
            &cur_state.i_l,
            policy,
            cancelled,
        )?;
        // Energy lost in any distributional impulse is explicitly booked into dissipated_j,
        // and source impulse work into supplied_j, so First Law remains transparent!
        total_dissipated += -imp.energy_defect_j;
        total_supplied += imp.source_impulse_work_j;
        current_energy_j = Some(imp.energy_after_j);

        cur_state = MnaState {
            v_c: imp.post_v_c.clone(),
            i_l: imp.post_i_l.clone(),
            switch_closed: mode_after.clone(),
        };
        step_events.push(CommutationEventReceipt {
            step_index,
            micro_step,
            event_time_s: t_cur,
            event_time_bracket_s: bracket_s,
            event_time_certified: bracket_sign_change_verified,
            event_time_certifies_post_switch_well_posedness: false,
            mode_before,
            mode_after,
            impulse_receipt: imp,
        });
        micro_step = micro_step.saturating_add(1);
        // Adapt post-commutation horizon to the observed switching timescale so rapid
        // multi-crossing chatter cannot be skipped while single-event steps finish in 1 probe.
        window_h = if h_event > 1.0e-14 * dt_s {
            (1.5 * h_event).clamp(dt_s / 64.0, dt_s)
        } else {
            dt_s / 64.0
        };
    }
}

// ---------------------------------------------------------------------------
// 7. Regularized Parasitic Production Fallback & Dirac Port-Hamiltonian Export
// ---------------------------------------------------------------------------

/// Physically declared switch regularization parasitics (`R_on` closed, `R_off` open).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegularizedSwitchParams {
    /// Declared on-state resistance `R_on > 0` [Ohm].
    pub r_on_ohm: f64,
    /// Declared off-state leakage resistance `R_off > r_on_ohm` [Ohm].
    pub r_off_ohm: f64,
}

impl RegularizedSwitchParams {
    /// Validate physical regularization parameters.
    pub fn validate(&self) -> Result<(), DescriptorMnaError> {
        if !self.r_on_ohm.is_finite()
            || self.r_on_ohm <= 0.0
            || !self.r_off_ohm.is_finite()
            || self.r_off_ohm <= self.r_on_ohm
        {
            return Err(DescriptorMnaError::InvalidInput(
                "RegularizedSwitchParams requires 0 < r_on_ohm < r_off_ohm",
            ));
        }
        Ok(())
    }
}

/// Export an [`MnaCircuitSpec`] under `switch_closed` and declared [`RegularizedSwitchParams`]
/// directly into FrankenSim's canonical descriptor port-Hamiltonian [`CircuitDae`]
/// (`fs_phs::circuit::assemble_circuit`), returning `(CircuitDae, port_inputs_vector)`
/// ready for passive Dirac port interconnection and Gonzalez discrete-gradient stepping.
pub fn export_regularized_dirac_phs(
    spec: &MnaCircuitSpec,
    switch_closed: &[bool],
    reg: RegularizedSwitchParams,
) -> Result<(CircuitDae, Vec<f64>), DescriptorMnaError> {
    spec.validate()?;
    reg.validate()?;
    if switch_closed.len() != spec.switch_count {
        return Err(DescriptorMnaError::InvalidInput(
            "switch_closed length mismatch",
        ));
    }
    let mut phs_branches = Vec::with_capacity(spec.branches.len());
    let mut port_inputs = Vec::new();
    for br in &spec.branches {
        let elem = match br.kind {
            MnaBranchKind::Resistor { ohms } => Branch::Resistor { ohms },
            MnaBranchKind::Capacitor { farads } => Branch::Capacitor { farads },
            MnaBranchKind::Inductor { henries } => Branch::Inductor { henries },
            MnaBranchKind::VoltageSource { voltage_v } => {
                let port = port_inputs.len();
                port_inputs.push(voltage_v);
                Branch::VoltageSource { port }
            }
            MnaBranchKind::CurrentSource { current_a } => {
                let port = port_inputs.len();
                // fs_phs::circuit CurrentSource drives positive port current INTO a from b,
                // whereas MnaBranchKind::CurrentSource drives current_a from pos -> neg.
                port_inputs.push(-current_a);
                Branch::CurrentSource { port }
            }
            MnaBranchKind::IdealSwitch { switch_id } | MnaBranchKind::IdealDiode { switch_id } => {
                let ohms = if switch_closed[switch_id] {
                    reg.r_on_ohm
                } else {
                    reg.r_off_ohm
                };
                Branch::Resistor { ohms }
            }
        };
        phs_branches.push((br.pos_node, br.neg_node, elem));
    }
    let graph = CircuitGraph {
        node_count: spec.num_nodes,
        branches: phs_branches,
        transformers: Vec::new(),
    };
    let dae = assemble_circuit(&graph).map_err(|e| match e {
        CircuitError::ShortedSource { .. } | CircuitError::ParallelSources { .. } => {
            DescriptorMnaError::SingularOrInconsistentTopology {
                reason: "phs_export_shorted_or_parallel_sources",
                structural_rank: 0,
                required_rank: 1,
            }
        }
        CircuitError::FloatingNode { .. } => DescriptorMnaError::SingularOrInconsistentTopology {
            reason: "phs_export_floating_node",
            structural_rank: 0,
            required_rank: 1,
        },
        _ => DescriptorMnaError::InvalidInput("fs_phs circuit assembly refused graph"),
    })?;
    Ok((dae, port_inputs))
}

/// Exact analytical series-RLC underdamped step response `(v_C(t), i_L(t))` for G1 convergence oracles.
#[must_use]
pub fn analytic_series_rlc_step_response(
    v_step: f64,
    r_ohm: f64,
    l_h: f64,
    c_f: f64,
    t_s: f64,
) -> (f64, f64) {
    let alpha = r_ohm / (2.0 * l_h);
    let omega0_sq = 1.0 / (l_h * c_f);
    let disc = omega0_sq - alpha * alpha;
    if disc > 0.0 {
        let wd = det::sqrt(disc);
        let env = det::exp(-alpha * t_s);
        let s = det::sin(wd * t_s);
        let c = det::cos(wd * t_s);
        let v_c = v_step * (1.0 - env * (c + (alpha / wd) * s));
        let i_l = (v_step / (l_h * wd)) * env * s;
        (v_c, i_l)
    } else {
        let gamma = det::sqrt((-disc).max(0.0));
        if gamma < 1.0e-12 {
            let env = det::exp(-alpha * t_s);
            let v_c = v_step * (1.0 - env * (1.0 + alpha * t_s));
            let i_l = (v_step / l_h) * t_s * env;
            (v_c, i_l)
        } else {
            let s1 = -alpha + gamma;
            let s2 = -alpha - gamma;
            let e1 = det::exp(s1 * t_s);
            let e2 = det::exp(s2 * t_s);
            let v_c = v_step * (1.0 - (s2 * e1 - s1 * e2) / (s2 - s1));
            let i_l = (v_step / (l_h * (s1 - s2))) * (e1 - e2);
            (v_c, i_l)
        }
    }
}
