//! Winding topology and flux-linkage duality (`frankensim-ext-winding-circuit-duality-c8pn`,
//! `e4.winding_circuit`):
//!
//! 1. **Neutral [`WindingTerminal`] protocol** shared across filament, distributed stranded,
//!    and massive-conductor-cut winding realizations (`turns`, `orientation`, `resistance_model`,
//!    `leakage_model`, `realization`).
//! 2. **Certified [`PlanarFilamentLoop`] & [`SpatialFilamentLoop`] de Rham / Stokes pairings:**
//!    - 2-D: certifies a contiguous oriented spanning cut from `return_vertex` to `go_vertex`,
//!      evaluating both nodal `N * L_z * (A_z[go] - A_z[ret])` and independent discrete Stokes
//!      edge-flux integral `N * L_z * sum (B · n_right) ds`.
//!    - 3-D: certifies `d0^T c == 0` (closed 1-cycle) and `d1^T S == c` (oriented spanning
//!      2-chain) in exact integer arithmetic on `TetComplex`, evaluating both de Rham loop
//!      pairing `N <a, c>` and spanning-surface flux `N <d1 a, S>` across any 3-D gauge lane
//!      (`TreeCotree`, `CoulombSaddle`, `HxRegularized`).
//! 3. **Distributed stranded winding pairing ([`evaluate_planar_distributed_linkage`]) &
//!    cross-check ([`cross_check_filament_vs_distributed`])** verifying filament vs distributed
//!    agreement on the same slot winding within discretization/end-effect bounds.
//! 4. **Massive conductor cut / Ampere period constraint ([`verify_massive_conductor_ampere_period`]),**
//!    explicitly checking loop closure, orientation, and boundary-condition admissibility.
//! 5. **Circuit terminal law closure (`v = R i + d lambda / dt`, [`audit_winding_terminal_law`])**
//!    under passive sign convention.
//! 6. **Adjoint honesty ([`LinearPairingVjpReceipt`], [`AdjointScopeDeclaration`]):**
//!    exact discrete VJP `d(lambda)/dA` for a FIXED mesh and winding function, with explicit
//!    non-claim flags excluding geometry motion, nonlinear material sensitivity, circuit coupling,
//!    end effects, and time differentiation.

#![forbid(unsafe_code)]

use core::fmt;

use fs_rep_mesh::{TetComplex, TriComplex2};

use crate::planar::PlanarField;

/// Maximum number of edges/faces allowed in a single certified filament cycle or spanning surface.
pub const MAX_TOPOLOGY_CHAIN_LEN: usize = 65_536;

/// Explicit winding terminal polarity / orientation sign (stored, never inferred).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindingOrientation {
    /// Positive right-hand / +z reference polarity (`+1`).
    Positive,
    /// Reversed polarity (`-1`).
    Negative,
}

impl WindingOrientation {
    /// Signed unit multiplier (`+1.0` or `-1.0`).
    #[must_use]
    pub const fn sign(self) -> f64 {
        match self {
            Self::Positive => 1.0,
            Self::Negative => -1.0,
        }
    }

    /// Integer multiplier (`+1` or `-1`).
    #[must_use]
    pub const fn sign_i8(self) -> i8 {
        match self {
            Self::Positive => 1,
            Self::Negative => -1,
        }
    }
}

/// Winding electrical resistance model attached to a neutral [`WindingTerminal`].
#[derive(Debug, Clone, PartialEq)]
pub enum WindingResistanceModel {
    /// Ideal lossless winding (`R = 0`).
    ZeroIdeal,
    /// Lumped series resistance `R` [Ohm] (`>= 0`).
    LumpedOhm(f64),
    /// Material-derived spatial resistance [Ohm] carrying explicit source provenance.
    MaterialResolvedOhm {
        /// Series resistance [Ohm] (`>= 0`).
        resistance_ohm: f64,
        /// Source/material provenance tag.
        source_tag: String,
    },
}

impl WindingResistanceModel {
    /// Series resistance in Ohms (`>= 0`).
    #[must_use]
    pub const fn resistance_ohm(&self) -> f64 {
        match self {
            Self::ZeroIdeal => 0.0,
            Self::LumpedOhm(r) | Self::MaterialResolvedOhm { resistance_ohm: r, .. } => *r,
        }
    }
}

/// Winding end-turn / leakage inductance model attached to a neutral [`WindingTerminal`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WindingLeakageModel {
    /// End-winding leakage explicitly neglected (`L_end = 0`).
    NeglectedZero,
    /// Declared passive series end-winding leakage inductance `L_end` [H] (`>= 0`).
    EndInductanceH(f64),
}

impl WindingLeakageModel {
    /// End-winding leakage inductance in Henries (`>= 0`).
    #[must_use]
    pub const fn leakage_h(&self) -> f64 {
        match self {
            Self::NeglectedZero => 0.0,
            Self::EndInductanceH(l) => *l,
        }
    }
}

/// Physical discretization realization behind a neutral [`WindingTerminal`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindingRealization {
    /// Thin filament loop evaluated via certified de Rham / Stokes pairing `N <A, c>`.
    Filament,
    /// Stranded distributed winding evaluated via `int (A · J_unit) dV` + end leakage.
    DistributedStranded,
    /// Massive solid conductor coupled via certified cohomology cut / Ampere period constraint.
    MassiveConductorCut,
}

/// Neutral winding-terminal protocol shared by filament, distributed, and massive-conductor
/// field-circuit realizations.
#[derive(Debug, Clone, PartialEq)]
pub struct WindingTerminal {
    /// Stable winding / phase terminal identifier.
    pub terminal_id: String,
    /// Effective series turns `N` (`> 0`).
    pub turns: f64,
    /// Explicit declared polarity (`+1` or `-1`).
    pub orientation: WindingOrientation,
    /// Resistance model (`R` in `v = R i + d lambda/dt`).
    pub resistance_model: WindingResistanceModel,
    /// Declared end-turn / leakage treatment (`L_end`).
    pub leakage_model: WindingLeakageModel,
    /// Realization class (`Filament`, `DistributedStranded`, or `MassiveConductorCut`).
    pub realization: WindingRealization,
}

/// Typed refusal surface for winding topology, cohomology certification, cross-checks, and circuit laws.
#[derive(Debug, Clone, PartialEq)]
pub enum WindingDualityError {
    /// Invalid, empty, non-finite, or out-of-range input parameter.
    InvalidInput(&'static str),
    /// Filament 1-chain is NOT a closed cycle (`d0^T c != 0` or broken 2-D spanning path).
    UncertifiedCycle {
        /// Diagnostic detail.
        reason: &'static str,
        /// First violating vertex index.
        vertex: usize,
        /// Nonzero integer boundary imbalance at `vertex`.
        imbalance: i64,
    },
    /// Spanning 2-chain boundary does NOT match the oriented filament cycle (`d1^T S != c`).
    UncertifiedSpanningSurface {
        /// First violating edge index.
        edge: usize,
        /// Expected integer cycle multiplicity on `edge`.
        expected: i64,
        /// Actual `d1^T S` integer boundary multiplicity on `edge`.
        found: i64,
    },
    /// Distributed unit-current profile failed zero-net-current balance on a connected component.
    UnbalancedDistributedProfile {
        /// Connected component index.
        component: usize,
        /// Net imbalanced turn count.
        net_turns: f64,
    },
    /// Massive-conductor Ampere period constraint was inadmissible or violated.
    AmperePeriodRefused {
        /// Reason code.
        reason: &'static str,
        /// Observed circulation `oint H · dl` [A].
        observed_a: f64,
        /// Expected `sign * N * I` [A].
        expected_a: f64,
    },
    /// Circuit terminal balance `v = R i + d lambda / dt` failed beyond admitted tolerance.
    TerminalLawViolated {
        /// Signed voltage residual `v - (R i + d lambda / dt)` [V].
        voltage_residual_v: f64,
        /// Admitted voltage tolerance [V].
        tolerance_v: f64,
    },
    /// Cooperative cancellation observed before completion.
    Cancelled,
}

impl fmt::Display for WindingDualityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "winding duality error: {self:?}")
    }
}

impl std::error::Error for WindingDualityError {}

impl WindingTerminal {
    /// Validate terminal metadata, positive turns, and finite non-negative resistance/leakage.
    pub fn validate(&self) -> Result<(), WindingDualityError> {
        if self.terminal_id.trim().is_empty() {
            return Err(WindingDualityError::InvalidInput(
                "WindingTerminal requires non-empty terminal_id",
            ));
        }
        if !self.turns.is_finite() || self.turns <= 0.0 {
            return Err(WindingDualityError::InvalidInput(
                "WindingTerminal turns must be finite and strictly positive",
            ));
        }
        let r = self.resistance_model.resistance_ohm();
        if !r.is_finite() || r < 0.0 {
            return Err(WindingDualityError::InvalidInput(
                "WindingTerminal resistance must be finite and non-negative",
            ));
        }
        if let WindingResistanceModel::MaterialResolvedOhm { source_tag, .. } =
            &self.resistance_model
            && source_tag.trim().is_empty()
        {
            return Err(WindingDualityError::InvalidInput(
                "MaterialResolvedOhm requires non-empty source_tag",
            ));
        }
        let l = self.leakage_model.leakage_h();
        if !l.is_finite() || l < 0.0 {
            return Err(WindingDualityError::InvalidInput(
                "WindingTerminal leakage inductance must be finite and non-negative",
            ));
        }
        Ok(())
    }
}

/// Certified 2-D planar filament loop consisting of go/return vertices and an oriented
/// edge spanning cut from `return_vertex` to `go_vertex`.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanarFilamentLoop {
    /// Neutral terminal metadata (realization must be `Filament`).
    pub terminal: WindingTerminal,
    /// Outgoing (`+z`) filament mesh vertex index.
    pub go_vertex: usize,
    /// Return (`-z`) filament mesh vertex index.
    pub return_vertex: usize,
    /// Oriented mesh edge path `(edge_index, +1 or -1)` from `return_vertex` to `go_vertex`.
    /// `+1` traverses `edge[0] -> edge[1]`; `-1` traverses `edge[1] -> edge[0]`.
    pub spanning_cut_edges: Vec<(usize, i8)>,
}

/// Receipt from evaluating a certified 2-D or 3-D filament de Rham / Stokes pairing.
#[derive(Debug, Clone, PartialEq)]
pub struct FilamentPairingReceipt {
    /// Owning terminal identifier.
    pub terminal_id: String,
    /// Orientation sign applied (`+1.0` or `-1.0`).
    pub orientation_sign: f64,
    /// Turns `N`.
    pub turns: f64,
    /// Active flux linkage evaluated via potential / de Rham pairing `N <A, c>` [Wb].
    pub active_linkage_de_rham_wb: f64,
    /// Active flux linkage evaluated independently via spanning-surface Stokes flux `N int_S B · n` [Wb].
    pub active_linkage_stokes_wb: f64,
    /// Discrete Stokes verification defect `|de_rham - stokes|` [Wb].
    pub stokes_defect_wb: f64,
    /// Declared end-winding leakage flux `L_end * I` [Wb].
    pub end_leakage_wb: f64,
    /// Total terminal flux linkage `active_linkage_de_rham_wb + end_leakage_wb` [Wb].
    pub total_linkage_wb: f64,
    /// Number of edges in the certified loop/cut.
    pub cycle_edge_count: usize,
    /// Number of spanning faces/segments certified.
    pub spanning_entity_count: usize,
}

impl PlanarFilamentLoop {
    /// Certify that `spanning_cut_edges` forms a contiguous oriented edge path from
    /// `return_vertex` to `go_vertex` on `mesh`.
    pub fn certify_topology(&self, mesh: &TriComplex2) -> Result<(), WindingDualityError> {
        self.terminal.validate()?;
        if self.terminal.realization != WindingRealization::Filament {
            return Err(WindingDualityError::InvalidInput(
                "PlanarFilamentLoop requires WindingRealization::Filament",
            ));
        }
        let n_verts = mesh.vertices().len();
        let n_edges = mesh.edges().len();
        if self.go_vertex >= n_verts
            || self.return_vertex >= n_verts
            || self.go_vertex == self.return_vertex
        {
            return Err(WindingDualityError::InvalidInput(
                "PlanarFilamentLoop requires distinct valid go_vertex and return_vertex",
            ));
        }
        if self.spanning_cut_edges.is_empty()
            || self.spanning_cut_edges.len() > MAX_TOPOLOGY_CHAIN_LEN
        {
            return Err(WindingDualityError::InvalidInput(
                "spanning_cut_edges must have 1..=MAX_TOPOLOGY_CHAIN_LEN entries",
            ));
        }
        let mut cursor = self.return_vertex;
        for &(edge_idx, dir) in &self.spanning_cut_edges {
            if edge_idx >= n_edges || (dir != 1 && dir != -1) {
                return Err(WindingDualityError::InvalidInput(
                    "invalid edge index or orientation sign in spanning_cut_edges",
                ));
            }
            let [u, v] = mesh.edges()[edge_idx];
            let (start, end) = if dir == 1 {
                (u as usize, v as usize)
            } else {
                (v as usize, u as usize)
            };
            if start != cursor {
                return Err(WindingDualityError::UncertifiedCycle {
                    reason: "planar spanning cut is discontinuous",
                    vertex: cursor,
                    imbalance: 1,
                });
            }
            cursor = end;
        }
        if cursor != self.go_vertex {
            return Err(WindingDualityError::UncertifiedCycle {
                reason: "planar spanning cut does not terminate at go_vertex",
                vertex: cursor,
                imbalance: -1,
            });
        }
        Ok(())
    }

    /// Evaluate the certified 2-D filament flux linkage both from nodal `A_z` potential
    /// difference and independently from the spanning-cut Stokes flux integral `int (B · n) ds`.
    pub fn evaluate_planar_field(
        &self,
        field: &PlanarField<'_>,
        terminal_current_a: f64,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<FilamentPairingReceipt, WindingDualityError> {
        if cancelled() {
            return Err(WindingDualityError::Cancelled);
        }
        if !terminal_current_a.is_finite() {
            return Err(WindingDualityError::InvalidInput(
                "terminal_current_a must be finite",
            ));
        }
        let mesh = field.problem().mesh();
        self.certify_topology(mesh)?;
        let thickness = field.thickness_m();
        let sign = self.terminal.orientation.sign();
        let turns = self.terminal.turns;
        let a_z = field.potential_wb_m();
        let active_de_rham = sign * turns * thickness * (a_z[self.go_vertex] - a_z[self.return_vertex]);

        // Independent Stokes flux integral along spanning_cut_edges using face B vectors:
        // Build edge -> first incident triangle lookup once.
        let mut edge_cell = vec![usize::MAX; mesh.edges().len()];
        for (cell, face) in mesh.faces().iter().enumerate() {
            if cancelled() {
                return Err(WindingDualityError::Cancelled);
            }
            for (a, b) in [(face[0], face[1]), (face[1], face[2]), (face[2], face[0])] {
                if let Some(e) = mesh.edge_index(a, b)
                    && edge_cell[e] == usize::MAX
                {
                    edge_cell[e] = cell;
                }
            }
        }
        let mut stokes_sum = 0.0_f64;
        for &(edge_idx, dir) in &self.spanning_cut_edges {
            if cancelled() {
                return Err(WindingDualityError::Cancelled);
            }
            let cell = edge_cell[edge_idx];
            if cell == usize::MAX {
                return Err(WindingDualityError::InvalidInput(
                    "spanning cut edge has no incident triangle",
                ));
            }
            let [u, v] = mesh.edges()[edge_idx];
            let (p0, p1) = if dir == 1 {
                (mesh.vertices()[u as usize], mesh.vertices()[v as usize])
            } else {
                (mesh.vertices()[v as usize], mesh.vertices()[u as usize])
            };
            let dx = p1[0] - p0[0];
            let dy = p1[1] - p0[1];
            // Right normal * len = (dy, -dx). Since B = (dA/dy, -dA/dx), B · (dy, -dx) = dA = A(p1) - A(p0).
            let b = field.magnetic_flux_density_t()[cell];
            stokes_sum += b[0] * dy - b[1] * dx;
        }
        let active_stokes = sign * turns * thickness * stokes_sum;
        let end_leakage_wb = self.terminal.leakage_model.leakage_h() * terminal_current_a;
        let stokes_defect_wb = (active_de_rham - active_stokes).abs();
        let total_linkage_wb = active_de_rham + end_leakage_wb;
        if !active_de_rham.is_finite()
            || !active_stokes.is_finite()
            || !end_leakage_wb.is_finite()
            || !total_linkage_wb.is_finite()
        {
            return Err(WindingDualityError::InvalidInput(
                "planar filament linkage overflowed representable finite range",
            ));
        }

        Ok(FilamentPairingReceipt {
            terminal_id: self.terminal.terminal_id.clone(),
            orientation_sign: sign,
            turns,
            active_linkage_de_rham_wb: active_de_rham,
            active_linkage_stokes_wb: active_stokes,
            stokes_defect_wb,
            end_leakage_wb,
            total_linkage_wb,
            cycle_edge_count: self.spanning_cut_edges.len(),
            spanning_entity_count: self.spanning_cut_edges.len(),
        })
    }
}

/// Certified 3-D tetrahedral filament loop `c` (1-cycle) and oriented spanning surface `S` (2-chain)
/// obeying exact discrete topology `d0^T c == 0` and `d1^T S == c`.
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialFilamentLoop {
    /// Neutral terminal metadata (realization must be `Filament`).
    pub terminal: WindingTerminal,
    /// Oriented closed 1-cycle edges `(edge_index, +1 or -1)`.
    pub loop_edges: Vec<(usize, i8)>,
    /// Oriented spanning 2-chain faces `(face_index, +1 or -1)` whose boundary is `loop_edges`.
    pub spanning_faces: Vec<(usize, i8)>,
}

impl SpatialFilamentLoop {
    /// Certify exact discrete topology:
    /// 1. `d0^T c == 0` at every mesh vertex (no loose wire ends).
    /// 2. `d1^T S == c` on every mesh edge (exact Stokes spanning surface with matching orientation).
    pub fn certify_topology(&self, mesh: &TetComplex) -> Result<(), WindingDualityError> {
        self.terminal.validate()?;
        if self.terminal.realization != WindingRealization::Filament {
            return Err(WindingDualityError::InvalidInput(
                "SpatialFilamentLoop requires WindingRealization::Filament",
            ));
        }
        if self.loop_edges.is_empty()
            || self.loop_edges.len() > MAX_TOPOLOGY_CHAIN_LEN
            || self.spanning_faces.is_empty()
            || self.spanning_faces.len() > MAX_TOPOLOGY_CHAIN_LEN
        {
            return Err(WindingDualityError::InvalidInput(
                "loop_edges and spanning_faces must have 1..=MAX_TOPOLOGY_CHAIN_LEN entries",
            ));
        }
        let d0 = mesh.d0();
        let d1 = mesh.d1();
        let n_verts = d0.cols;
        let n_edges = d0.rows.len();
        let n_faces = d1.rows.len();

        let mut c_vec = vec![0i64; n_edges];
        for &(e, s) in &self.loop_edges {
            if e >= n_edges || (s != 1 && s != -1) {
                return Err(WindingDualityError::InvalidInput(
                    "invalid edge index or sign in SpatialFilamentLoop::loop_edges",
                ));
            }
            c_vec[e] += i64::from(s);
        }
        if c_vec.iter().all(|&v| v == 0) {
            return Err(WindingDualityError::InvalidInput(
                "SpatialFilamentLoop::loop_edges cancels to a trivial zero 1-cycle",
            ));
        }
        // Check d0^T c == 0:
        let mut vert_bal = vec![0i64; n_verts];
        for (e, &ce) in c_vec.iter().enumerate() {
            if ce == 0 {
                continue;
            }
            for &(v, ds) in &d0.rows[e] {
                vert_bal[v] += ce * i64::from(ds);
            }
        }
        for (v, &bal) in vert_bal.iter().enumerate() {
            if bal != 0 {
                return Err(WindingDualityError::UncertifiedCycle {
                    reason: "3-D filament 1-chain is not closed (d0^T c != 0)",
                    vertex: v,
                    imbalance: bal,
                });
            }
        }

        // Check d1^T S == c and nonzero net 2-chain:
        let mut s_vec = vec![0i64; n_faces];
        let mut boundary_s = vec![0i64; n_edges];
        for &(f, sf) in &self.spanning_faces {
            if f >= n_faces || (sf != 1 && sf != -1) {
                return Err(WindingDualityError::InvalidInput(
                    "invalid face index or sign in SpatialFilamentLoop::spanning_faces",
                ));
            }
            s_vec[f] += i64::from(sf);
            for &(e, de) in &d1.rows[f] {
                boundary_s[e] += i64::from(sf) * i64::from(de);
            }
        }
        if s_vec.iter().all(|&v| v == 0) {
            return Err(WindingDualityError::InvalidInput(
                "SpatialFilamentLoop::spanning_faces cancels to a trivial zero 2-chain",
            ));
        }
        for e in 0..n_edges {
            if boundary_s[e] != c_vec[e] {
                return Err(WindingDualityError::UncertifiedSpanningSurface {
                    edge: e,
                    expected: c_vec[e],
                    found: boundary_s[e],
                });
            }
        }
        Ok(())
    }

    /// Evaluate the certified 3-D de Rham pairing `lambda = sign * N * <a, c>` and independent
    /// spanning-surface Stokes flux `sign * N * <b, S>` on any Whitney edge/face cochain pair
    /// (works directly with both `SpatialVectorField` and `GaugedSpatialMagneticSolution`).
    pub fn evaluate_cochains(
        &self,
        mesh: &TetComplex,
        edge_potential_wb: &[f64],
        face_flux_wb: &[f64],
        terminal_current_a: f64,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<FilamentPairingReceipt, WindingDualityError> {
        if cancelled() {
            return Err(WindingDualityError::Cancelled);
        }
        if !terminal_current_a.is_finite() {
            return Err(WindingDualityError::InvalidInput(
                "terminal_current_a must be finite",
            ));
        }
        if edge_potential_wb.len() != mesh.edges.len()
            || face_flux_wb.len() != mesh.faces.len()
            || edge_potential_wb.iter().any(|v| !v.is_finite())
            || face_flux_wb.iter().any(|v| !v.is_finite())
        {
            return Err(WindingDualityError::InvalidInput(
                "edge_potential_wb and face_flux_wb must be complete finite mesh cochains",
            ));
        }
        self.certify_topology(mesh)?;
        let sign = self.terminal.orientation.sign();
        let turns = self.terminal.turns;

        let mut loop_sum = 0.0_f64;
        for &(e, s) in &self.loop_edges {
            if cancelled() {
                return Err(WindingDualityError::Cancelled);
            }
            loop_sum += f64::from(s) * edge_potential_wb[e];
        }
        let mut surf_sum = 0.0_f64;
        for &(f, sf) in &self.spanning_faces {
            if cancelled() {
                return Err(WindingDualityError::Cancelled);
            }
            surf_sum += f64::from(sf) * face_flux_wb[f];
        }

        let active_de_rham = sign * turns * loop_sum;
        let active_stokes = sign * turns * surf_sum;
        let end_leakage_wb = self.terminal.leakage_model.leakage_h() * terminal_current_a;
        let total_linkage_wb = active_de_rham + end_leakage_wb;
        if !active_de_rham.is_finite()
            || !active_stokes.is_finite()
            || !end_leakage_wb.is_finite()
            || !total_linkage_wb.is_finite()
        {
            return Err(WindingDualityError::InvalidInput(
                "spatial filament linkage overflowed representable finite range",
            ));
        }
        Ok(FilamentPairingReceipt {
            terminal_id: self.terminal.terminal_id.clone(),
            orientation_sign: sign,
            turns,
            active_linkage_de_rham_wb: active_de_rham,
            active_linkage_stokes_wb: active_stokes,
            stokes_defect_wb: (active_de_rham - active_stokes).abs(),
            end_leakage_wb,
            total_linkage_wb,
            cycle_edge_count: self.loop_edges.len(),
            spanning_entity_count: self.spanning_faces.len(),
        })
    }
}

/// Receipt from evaluating a distributed stranded winding `lambda = int(A · J_unit dV) + L_end * I`.
#[derive(Debug, Clone, PartialEq)]
pub struct DistributedPairingReceipt {
    /// Owning terminal identifier.
    pub terminal_id: String,
    /// Orientation sign applied (`+1.0` or `-1.0`).
    pub orientation_sign: f64,
    /// Positive outgoing turn integral `sum_{J>0} J_unit * area` [turns].
    pub positive_turns: f64,
    /// Magnitude of negative return turn integral `sum_{J<0} |J_unit| * area` [turns].
    pub negative_turns: f64,
    /// Maximum component net current balance defect [turns].
    pub max_component_turn_imbalance: f64,
    /// Active distributed linkage `sign * int (A_z * J_unit) dV` [Wb].
    pub active_linkage_wb: f64,
    /// Declared end-winding leakage flux `L_end * I` [Wb].
    pub end_leakage_wb: f64,
    /// Total terminal flux linkage `active_linkage_wb + end_leakage_wb` [Wb].
    pub total_linkage_wb: f64,
}

/// Evaluate a distributed stranded 2-D winding flux linkage `int (A_z * J_unit) dV + L_end * I`,
/// enforcing exact zero net turn balance on every connected mesh component (guaranteeing
/// gauge invariance under `A_z -> A_z + const`).
pub fn evaluate_planar_distributed_linkage(
    field: &PlanarField<'_>,
    terminal: &WindingTerminal,
    unit_current_profile_per_m2: &[f64],
    terminal_current_a: f64,
    turn_balance_tolerance: f64,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<DistributedPairingReceipt, WindingDualityError> {
    if cancelled() {
        return Err(WindingDualityError::Cancelled);
    }
    terminal.validate()?;
    if terminal.realization != WindingRealization::DistributedStranded {
        return Err(WindingDualityError::InvalidInput(
            "evaluate_planar_distributed_linkage requires WindingRealization::DistributedStranded",
        ));
    }
    if !terminal_current_a.is_finite()
        || !turn_balance_tolerance.is_finite()
        || turn_balance_tolerance < 0.0
    {
        return Err(WindingDualityError::InvalidInput(
            "terminal_current_a must be finite and turn_balance_tolerance must be non-negative",
        ));
    }
    let mesh = field.problem().mesh();
    let n_cells = mesh.faces().len();
    if unit_current_profile_per_m2.len() != n_cells
        || unit_current_profile_per_m2.iter().any(|v| !v.is_finite())
    {
        return Err(WindingDualityError::InvalidInput(
            "unit_current_profile_per_m2 must have one finite value per mesh triangle",
        ));
    }

    // Connected component labels on vertices for per-component zero-net-current certification.
    let n_verts = mesh.vertices().len();
    let mut adj = vec![Vec::new(); n_verts];
    for &[u, v] in mesh.edges() {
        adj[u as usize].push(v as usize);
        adj[v as usize].push(u as usize);
    }
    let mut comp = vec![usize::MAX; n_verts];
    let mut comp_count = 0usize;
    let mut stack = Vec::new();
    for start in 0..n_verts {
        if comp[start] != usize::MAX {
            continue;
        }
        comp[start] = comp_count;
        stack.push(start);
        while let Some(v) = stack.pop() {
            for &w in &adj[v] {
                if comp[w] == usize::MAX {
                    comp[w] = comp_count;
                    stack.push(w);
                }
            }
        }
        comp_count += 1;
    }

    let thickness = field.thickness_m();
    let a_z = field.potential_wb_m();
    let mut comp_net = vec![0.0_f64; comp_count];
    let mut pos_turns = 0.0_f64;
    let mut neg_turns = 0.0_f64;
    let mut active_int = 0.0_f64;
    for (cell, face) in mesh.faces().iter().enumerate() {
        if cancelled() {
            return Err(WindingDualityError::Cancelled);
        }
        let vol = mesh
            .face_measure(cell)
            .ok_or(WindingDualityError::InvalidInput("missing triangle measure"))?;
        let area = vol / thickness;
        let j = unit_current_profile_per_m2[cell];
        let t = j * area;
        comp_net[comp[face[0] as usize]] += t;
        if t > 0.0 {
            pos_turns += t;
        } else if t < 0.0 {
            neg_turns -= t;
        }
        let a_mean = (a_z[face[0] as usize] + a_z[face[1] as usize] + a_z[face[2] as usize]) / 3.0;
        active_int += j * vol * a_mean;
    }
    if pos_turns == 0.0 || neg_turns == 0.0 {
        return Err(WindingDualityError::InvalidInput(
            "distributed winding requires nonzero outgoing and return current support",
        ));
    }
    let mut max_imbalance = 0.0_f64;
    for (c_id, &net) in comp_net.iter().enumerate() {
        max_imbalance = max_imbalance.max(net.abs());
        if net.abs() > turn_balance_tolerance {
            return Err(WindingDualityError::UnbalancedDistributedProfile {
                component: c_id,
                net_turns: net,
            });
        }
    }

    if (pos_turns - terminal.turns).abs() > turn_balance_tolerance
        || (neg_turns - terminal.turns).abs() > turn_balance_tolerance
    {
        return Err(WindingDualityError::InvalidInput(
            "unit_current_profile_per_m2 positive/negative turn integral does not match terminal.turns",
        ));
    }

    let sign = terminal.orientation.sign();
    let active_linkage_wb = sign * active_int;
    let end_leakage_wb = terminal.leakage_model.leakage_h() * terminal_current_a;
    let total_linkage_wb = active_linkage_wb + end_leakage_wb;
    if !active_linkage_wb.is_finite()
        || !end_leakage_wb.is_finite()
        || !total_linkage_wb.is_finite()
    {
        return Err(WindingDualityError::InvalidInput(
            "distributed planar linkage overflowed representable finite range",
        ));
    }
    Ok(DistributedPairingReceipt {
        terminal_id: terminal.terminal_id.clone(),
        orientation_sign: sign,
        positive_turns: pos_turns,
        negative_turns: neg_turns,
        max_component_turn_imbalance: max_imbalance,
        active_linkage_wb,
        end_leakage_wb,
        total_linkage_wb,
    })
}

/// Receipt from cross-checking filament (`N <A, c>`) vs distributed (`int A · J_unit dV`)
/// flux-linkage realizations on the same winding terminal.
#[derive(Debug, Clone, PartialEq)]
pub struct WindingDualityCrossCheckReceipt {
    /// Owning terminal identifier.
    pub terminal_id: String,
    /// Filament total flux linkage [Wb].
    pub filament_linkage_wb: f64,
    /// Distributed total flux linkage [Wb].
    pub distributed_linkage_wb: f64,
    /// Absolute discrepancy `|filament - distributed|` [Wb].
    pub abs_discrepancy_wb: f64,
    /// Relative discrepancy against `max(|filament|, |distributed|)`.
    pub rel_discrepancy: f64,
    /// Declared admissible relative discretization/end-effect bound.
    pub admitted_rel_bound: f64,
    /// True iff discrepancy lies inside declared bounds.
    pub consistent: bool,
}

/// Cross-check a filament pairing receipt against a distributed winding receipt on the same slot/winding.
pub fn cross_check_filament_vs_distributed(
    filament: &FilamentPairingReceipt,
    distributed: &DistributedPairingReceipt,
    max_rel_discrepancy: f64,
    max_abs_discrepancy_wb: f64,
) -> Result<WindingDualityCrossCheckReceipt, WindingDualityError> {
    if filament.terminal_id != distributed.terminal_id {
        return Err(WindingDualityError::InvalidInput(
            "filament and distributed receipts must reference the same terminal_id",
        ));
    }
    if (filament.orientation_sign - distributed.orientation_sign).abs() > 1.0e-12 {
        return Err(WindingDualityError::InvalidInput(
            "filament and distributed receipts have mismatched winding orientation",
        ));
    }
    if !max_rel_discrepancy.is_finite()
        || max_rel_discrepancy < 0.0
        || !max_abs_discrepancy_wb.is_finite()
        || max_abs_discrepancy_wb < 0.0
        || !filament.total_linkage_wb.is_finite()
        || !distributed.total_linkage_wb.is_finite()
    {
        return Err(WindingDualityError::InvalidInput(
            "cross-check linkages and tolerances must be finite and non-negative",
        ));
    }
    let abs_disc = (filament.total_linkage_wb - distributed.total_linkage_wb).abs();
    let scale = filament
        .total_linkage_wb
        .abs()
        .max(distributed.total_linkage_wb.abs())
        .max(1.0e-30);
    let rel_disc = abs_disc / scale;
    let consistent = abs_disc <= max_abs_discrepancy_wb || rel_disc <= max_rel_discrepancy;
    Ok(WindingDualityCrossCheckReceipt {
        terminal_id: filament.terminal_id.clone(),
        filament_linkage_wb: filament.total_linkage_wb,
        distributed_linkage_wb: distributed.total_linkage_wb,
        abs_discrepancy_wb: abs_disc,
        rel_discrepancy: rel_disc,
        admitted_rel_bound: max_rel_discrepancy,
        consistent,
    })
}

/// Specification for verifying Ampere's period law `oint_gamma H · dl = sign * N * I`
/// around a massive conductor using a certified closed edge cycle `gamma`.
#[derive(Debug, Clone, PartialEq)]
pub struct MassiveConductorCutSpec {
    /// Owning massive-conductor terminal metadata (`MassiveConductorCut`).
    pub terminal: WindingTerminal,
    /// Certified closed edge loop `(edge_index, +1 or -1)` enclosing the conductor.
    pub ampere_loop_edges: Vec<(usize, i8)>,
    /// Whether the mesh boundary conditions admit a well-posed period constraint on this cut
    /// (false when an incompatible tangential-H / PEC BC pins the cycle directly).
    pub bc_admits_period_constraint: bool,
}

/// Receipt from auditing a massive-conductor Ampere period constraint.
#[derive(Debug, Clone, PartialEq)]
pub struct MassiveConductorPeriodReceipt {
    /// Owning terminal identifier.
    pub terminal_id: String,
    /// Discrete circulation `oint_gamma H · dl` [A].
    pub circulation_a: f64,
    /// Target `orientation_sign * turns * enclosed_current_a` [A].
    pub expected_ampere_turns_a: f64,
    /// Absolute Ampere-period defect `|circulation - expected|` [A].
    pub defect_a: f64,
}

/// Verify Ampere's period constraint `oint_gamma H · dl = sign * N * I` around a 2-D massive
/// conductor on `PlanarField`, refusing open cycles or inadmissible boundary conditions.
pub fn verify_massive_conductor_ampere_period(
    field: &PlanarField<'_>,
    spec: &MassiveConductorCutSpec,
    enclosed_current_a: f64,
    tolerance_a: f64,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<MassiveConductorPeriodReceipt, WindingDualityError> {
    if cancelled() {
        return Err(WindingDualityError::Cancelled);
    }
    spec.terminal.validate()?;
    if spec.terminal.realization != WindingRealization::MassiveConductorCut {
        return Err(WindingDualityError::InvalidInput(
            "MassiveConductorCutSpec requires WindingRealization::MassiveConductorCut",
        ));
    }
    if !enclosed_current_a.is_finite() || !tolerance_a.is_finite() || tolerance_a < 0.0 {
        return Err(WindingDualityError::InvalidInput(
            "enclosed_current_a must be finite and tolerance_a non-negative",
        ));
    }
    if !spec.bc_admits_period_constraint {
        return Err(WindingDualityError::AmperePeriodRefused {
            reason: "boundary_conditions_do_not_admit_massive_conductor_period_constraint",
            observed_a: 0.0,
            expected_a: spec.terminal.orientation.sign() * spec.terminal.turns * enclosed_current_a,
        });
    }
    let mesh = field.problem().mesh();
    let n_verts = mesh.vertices().len();
    let n_edges = mesh.edges().len();
    if spec.ampere_loop_edges.is_empty() || spec.ampere_loop_edges.len() > MAX_TOPOLOGY_CHAIN_LEN {
        return Err(WindingDualityError::InvalidInput(
            "ampere_loop_edges must be non-empty and within budget",
        ));
    }
    // Certify closed nonzero 1-cycle d0^T gamma == 0:
    let mut vert_bal = vec![0i64; n_verts];
    let mut edge_bal = vec![0i64; n_edges];
    for &(e, s) in &spec.ampere_loop_edges {
        if e >= n_edges || (s != 1 && s != -1) {
            return Err(WindingDualityError::InvalidInput(
                "invalid edge or sign in ampere_loop_edges",
            ));
        }
        edge_bal[e] += i64::from(s);
        let [u, v] = mesh.edges()[e];
        vert_bal[u as usize] -= i64::from(s);
        vert_bal[v as usize] += i64::from(s);
    }
    if edge_bal.iter().all(|&c| c == 0) {
        return Err(WindingDualityError::InvalidInput(
            "ampere_loop_edges cancels to a trivial zero 1-cycle",
        ));
    }
    for (v, &bal) in vert_bal.iter().enumerate() {
        if bal != 0 {
            return Err(WindingDualityError::UncertifiedCycle {
                reason: "massive conductor Ampere loop is not closed",
                vertex: v,
                imbalance: bal,
            });
        }
    }

    // Build edge -> incident triangles for tangential H average across shared edges.
    let mut edge_cells: Vec<Vec<usize>> = vec![Vec::new(); n_edges];
    for (cell, face) in mesh.faces().iter().enumerate() {
        for (a, b) in [(face[0], face[1]), (face[1], face[2]), (face[2], face[0])] {
            if let Some(e) = mesh.edge_index(a, b) {
                edge_cells[e].push(cell);
            }
        }
    }
    let mut circulation_a = 0.0_f64;
    for &(e, s) in &spec.ampere_loop_edges {
        if cancelled() {
            return Err(WindingDualityError::Cancelled);
        }
        let inc = &edge_cells[e];
        if inc.is_empty() {
            return Err(WindingDualityError::InvalidInput(
                "Ampere loop edge has no incident cell",
            ));
        }
        let [u, v] = mesh.edges()[e];
        let pu = mesh.vertices()[u as usize];
        let pv = mesh.vertices()[v as usize];
        let dl = [f64::from(s) * (pv[0] - pu[0]), f64::from(s) * (pv[1] - pu[1])];
        let mut h_avg = [0.0_f64; 2];
        for &c in inc {
            let hc = field.magnetic_field_a_m()[c];
            h_avg[0] += hc[0];
            h_avg[1] += hc[1];
        }
        let inv = 1.0 / (inc.len() as f64);
        circulation_a += (h_avg[0] * inv) * dl[0] + (h_avg[1] * inv) * dl[1];
    }
    let expected = spec.terminal.orientation.sign() * spec.terminal.turns * enclosed_current_a;
    let defect_a = (circulation_a - expected).abs();
    if !circulation_a.is_finite() || !expected.is_finite() || !defect_a.is_finite() {
        return Err(WindingDualityError::InvalidInput(
            "massive conductor Ampere circulation overflowed representable finite range",
        ));
    }
    if defect_a > tolerance_a {
        return Err(WindingDualityError::AmperePeriodRefused {
            reason: "ampere_circulation_mismatch",
            observed_a: circulation_a,
            expected_a: expected,
        });
    }
    Ok(MassiveConductorPeriodReceipt {
        terminal_id: spec.terminal.terminal_id.clone(),
        circulation_a,
        expected_ampere_turns_a: expected,
        defect_a,
    })
}

/// Receipt auditing the passive-sign winding circuit branch law `v = R * i + d(lambda)/dt`.
#[derive(Debug, Clone, PartialEq)]
pub struct WindingTerminalVoltageAudit {
    /// Owning terminal identifier.
    pub terminal_id: String,
    /// Measured/applied terminal voltage `v` [V].
    pub terminal_voltage_v: f64,
    /// Ohmic drop `R * i` [V].
    pub resistive_drop_v: f64,
    /// Induced EMF `d(lambda)/dt` [V].
    pub induced_emf_v: f64,
    /// Voltage residual `v - (R * i + d(lambda)/dt)` [V].
    pub voltage_residual_v: f64,
    /// Electrical terminal power `v * i` [W].
    pub terminal_power_w: f64,
    /// Ohmic dissipation `R * i^2` [W] (`>= 0`).
    pub ohmic_power_w: f64,
    /// Magnetic port power `i * d(lambda)/dt` [W].
    pub magnetic_port_power_w: f64,
}

/// Audit passive-sign terminal voltage & instantaneous power closure `v = R i + d lambda/dt`
/// across a discrete step `(lambda_before, lambda_after, dt)` at stage current `i_stage`.
pub fn audit_winding_terminal_law(
    terminal: &WindingTerminal,
    terminal_voltage_v: f64,
    stage_current_a: f64,
    lambda_before_wb: f64,
    lambda_after_wb: f64,
    dt_s: f64,
    voltage_tolerance_v: f64,
) -> Result<WindingTerminalVoltageAudit, WindingDualityError> {
    terminal.validate()?;
    if !terminal_voltage_v.is_finite()
        || !stage_current_a.is_finite()
        || !lambda_before_wb.is_finite()
        || !lambda_after_wb.is_finite()
        || !dt_s.is_finite()
        || dt_s <= 0.0
        || !voltage_tolerance_v.is_finite()
        || voltage_tolerance_v < 0.0
    {
        return Err(WindingDualityError::InvalidInput(
            "audit_winding_terminal_law requires finite voltages/currents/linkages and positive dt_s",
        ));
    }
    let r = terminal.resistance_model.resistance_ohm();
    let resistive_drop_v = r * stage_current_a;
    let induced_emf_v = (lambda_after_wb - lambda_before_wb) / dt_s;
    let voltage_residual_v = terminal_voltage_v - (resistive_drop_v + induced_emf_v);
    if !voltage_residual_v.is_finite() || voltage_residual_v.abs() > voltage_tolerance_v {
        return Err(WindingDualityError::TerminalLawViolated {
            voltage_residual_v,
            tolerance_v: voltage_tolerance_v,
        });
    }
    let terminal_power_w = terminal_voltage_v * stage_current_a;
    let ohmic_power_w = resistive_drop_v * stage_current_a;
    let magnetic_port_power_w = induced_emf_v * stage_current_a;
    if !terminal_power_w.is_finite()
        || !ohmic_power_w.is_finite()
        || !magnetic_port_power_w.is_finite()
    {
        return Err(WindingDualityError::InvalidInput(
            "winding terminal power overflowed representable finite range",
        ));
    }
    Ok(WindingTerminalVoltageAudit {
        terminal_id: terminal.terminal_id.clone(),
        terminal_voltage_v,
        resistive_drop_v,
        induced_emf_v,
        voltage_residual_v,
        terminal_power_w,
        ohmic_power_w,
        magnetic_port_power_w,
    })
}

/// Explicit adjoint-honesty scope declaration attached to every linear flux-linkage VJP.
/// The discrete pairing `lambda(A)` is linear ONLY for a fixed mesh and fixed winding function;
/// all other coupled sensitivities are explicitly recorded as EXCLUDED.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdjointScopeDeclaration {
    /// Mesh coordinates are held fixed.
    pub mesh_fixed: bool,
    /// Winding profile / loop chain is held fixed.
    pub winding_function_fixed: bool,
    /// Geometry/rotor motion derivatives are NOT included in this VJP.
    pub excludes_geometry_motion: bool,
    /// Nonlinear B(H) state-sensitivity adjoints are NOT included in this VJP.
    pub excludes_nonlinear_material_sensitivity: bool,
    /// Circuit-equation coupling derivatives are NOT included in this VJP.
    pub excludes_circuit_coupling: bool,
    /// External end-winding inductance sensitivities are NOT included in this VJP.
    pub excludes_end_effects: bool,
    /// Time-derivative `d/dt` chain-rule sensitivities are NOT included in this VJP.
    pub excludes_time_differentiation: bool,
}

impl AdjointScopeDeclaration {
    /// Exact fixed-mesh linear-pairing scope declaration (the only scope claimed by `*_vjp`).
    #[must_use]
    pub const fn fixed_mesh_linear_pairing() -> Self {
        Self {
            mesh_fixed: true,
            winding_function_fixed: true,
            excludes_geometry_motion: true,
            excludes_nonlinear_material_sensitivity: true,
            excludes_circuit_coupling: true,
            excludes_end_effects: true,
            excludes_time_differentiation: true,
        }
    }
}

/// Exact discrete VJP `d(lambda_active) / d(potential)` for a fixed mesh and winding realization.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearPairingVjpReceipt {
    /// Owning terminal identifier.
    pub terminal_id: String,
    /// Realization differentiated (`Filament` or `DistributedStranded`).
    pub realization: WindingRealization,
    /// Exact partial derivative `d(lambda_active)/d(A_k)` per vertex (2-D) or edge (3-D).
    pub d_lambda_d_potential: Vec<f64>,
    /// Explicit adjoint-honesty scope and exclusions.
    pub scope: AdjointScopeDeclaration,
}

/// Compute the exact discrete VJP `d(lambda_active) / d(A_z)` for a certified 2-D [`PlanarFilamentLoop`].
pub fn planar_filament_linkage_vjp(
    mesh: &TriComplex2,
    thickness_m: f64,
    filament: &PlanarFilamentLoop,
) -> Result<LinearPairingVjpReceipt, WindingDualityError> {
    if !thickness_m.is_finite() || thickness_m <= 0.0 {
        return Err(WindingDualityError::InvalidInput(
            "thickness_m must be finite positive",
        ));
    }
    match mesh.metric() {
        fs_rep_mesh::Metric2::Planar { thickness } => {
            if (thickness - thickness_m).abs() > 1.0e-12 * thickness_m.max(1.0) {
                return Err(WindingDualityError::InvalidInput(
                    "thickness_m does not match mesh Metric2::Planar thickness",
                ));
            }
        }
        _ => {
            return Err(WindingDualityError::InvalidInput(
                "planar_filament_linkage_vjp requires a Metric2::Planar mesh",
            ));
        }
    }
    filament.certify_topology(mesh)?;
    let mut grad = vec![0.0_f64; mesh.vertices().len()];
    let coeff = filament.terminal.orientation.sign() * filament.terminal.turns * thickness_m;
    grad[filament.go_vertex] += coeff;
    grad[filament.return_vertex] -= coeff;
    Ok(LinearPairingVjpReceipt {
        terminal_id: filament.terminal.terminal_id.clone(),
        realization: WindingRealization::Filament,
        d_lambda_d_potential: grad,
        scope: AdjointScopeDeclaration::fixed_mesh_linear_pairing(),
    })
}

/// Compute the exact discrete VJP `d(lambda_active) / d(A_z)` for a 2-D distributed winding.
pub fn planar_distributed_linkage_vjp(
    mesh: &TriComplex2,
    terminal: &WindingTerminal,
    unit_current_profile_per_m2: &[f64],
) -> Result<LinearPairingVjpReceipt, WindingDualityError> {
    terminal.validate()?;
    if !matches!(mesh.metric(), fs_rep_mesh::Metric2::Planar { .. }) {
        return Err(WindingDualityError::InvalidInput(
            "planar_distributed_linkage_vjp requires a Metric2::Planar mesh",
        ));
    }
    if terminal.realization != WindingRealization::DistributedStranded {
        return Err(WindingDualityError::InvalidInput(
            "planar_distributed_linkage_vjp requires WindingRealization::DistributedStranded",
        ));
    }
    if unit_current_profile_per_m2.len() != mesh.faces().len()
        || unit_current_profile_per_m2.iter().any(|v| !v.is_finite())
    {
        return Err(WindingDualityError::InvalidInput(
            "unit_current_profile_per_m2 must have one finite entry per triangle",
        ));
    }
    let sign = terminal.orientation.sign();
    let mut grad = vec![0.0_f64; mesh.vertices().len()];
    for (cell, face) in mesh.faces().iter().enumerate() {
        let vol = mesh
            .face_measure(cell)
            .ok_or(WindingDualityError::InvalidInput("missing triangle measure"))?;
        let w = sign * unit_current_profile_per_m2[cell] * (vol / 3.0);
        for &v in face {
            grad[v as usize] += w;
        }
    }
    Ok(LinearPairingVjpReceipt {
        terminal_id: terminal.terminal_id.clone(),
        realization: WindingRealization::DistributedStranded,
        d_lambda_d_potential: grad,
        scope: AdjointScopeDeclaration::fixed_mesh_linear_pairing(),
    })
}

/// Compute the exact discrete VJP `d(lambda_active) / d(a_edge)` for a certified 3-D [`SpatialFilamentLoop`].
pub fn spatial_filament_linkage_vjp(
    mesh: &TetComplex,
    filament: &SpatialFilamentLoop,
) -> Result<LinearPairingVjpReceipt, WindingDualityError> {
    filament.certify_topology(mesh)?;
    let coeff = filament.terminal.orientation.sign() * filament.terminal.turns;
    let mut grad = vec![0.0_f64; mesh.edges.len()];
    for &(e, s) in &filament.loop_edges {
        grad[e] += coeff * f64::from(s);
    }
    Ok(LinearPairingVjpReceipt {
        terminal_id: filament.terminal.terminal_id.clone(),
        realization: WindingRealization::Filament,
        d_lambda_d_potential: grad,
        scope: AdjointScopeDeclaration::fixed_mesh_linear_pairing(),
    })
}
