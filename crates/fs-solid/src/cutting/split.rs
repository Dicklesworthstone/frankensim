//! Feature-gated (`feature = "cutting-split"`) deterministic topological split
//! operator (`[F]`, KM5.1) for `1 -> 2 -> 4 -> 8` planar blade splits across
//! KM6.2 `EpochOrchestrator` boundaries.
//!
//! Conserves exact mass, moisture, elemental inventory, kinetic energy, and
//! enthalpy across daughter pieces while debiting `W_cut = G_c * Delta_A` and
//! emitting a `CuttingWorkTransferRecord` aligned 1-to-1 with KM6.2's
//! `fs_session::epoch::CuttingWorkRecord`.

#![deny(unsafe_code)]
#![warn(missing_docs)]

use std::collections::BTreeMap;

use fs_blake3::{ContentHash, DomainHasher};
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;

use super::blade::{BladeCuttingComponent, BladeCuttingState, CutStepInput};
use super::{
    CuttingError, canonical_f64_word, decode_finite_f64_word, require_nonneg, require_pos,
};

/// Domain separator for BLAKE3 digests of [`CuttingWorkTransferRecord`].
pub const CUTTING_SPLIT_RECEIPT_DOMAIN: &str = "org.frankensim.fs-solid.cutting-split.receipt.v1";

/// Maximum recursive bisection stages permitted per call (`2^12 = 4096` pieces, RULE 1.1 bound).
pub const MAX_RECURSIVE_SPLIT_STAGES: usize = 12;

/// Coordinate axis perpendicular to a planar blade split.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitAxis {
    /// Split perpendicular to X (dividing `dims_m[0]`, cut plane area `L_y * L_z`).
    X,
    /// Split perpendicular to Y (dividing `dims_m[1]`, cut plane area `L_x * L_z`).
    Y,
    /// Split perpendicular to Z (dividing `dims_m[2]`, cut plane area `L_x * L_y`).
    Z,
}

/// Specification of one planar bisection/portioning cut.
#[derive(Debug, Clone, PartialEq)]
pub struct SplitPlaneSpec {
    /// Axis along which the parent extent is divided.
    pub axis: SplitAxis,
    /// Mass/length fraction assigned to child 0 in `(0.0, 1.0)` (child 1 gets `1 - fraction`).
    pub fraction: f64,
    /// Push velocity normal to blade edge [m/s] (`> 0`).
    pub v_push_m_s: f64,
    /// Tangential slice velocity [m/s] (`>= 0`).
    pub v_slice_m_s: f64,
    /// Unique canonical node identifiers for the two daughter pieces.
    pub child_ids: [String; 2],
}

impl SplitPlaneSpec {
    /// Validate cut plane fraction, kinematics, and child identifiers.
    pub fn validate(&self) -> Result<(), CuttingError> {
        if !(self.fraction.is_finite() && self.fraction > 0.0 && self.fraction < 1.0) {
            return Err(CuttingError::InvalidInput {
                field: "split.fraction",
                detail: format!("fraction must lie in (0, 1), got {}", self.fraction),
            });
        }
        require_pos("split.v_push_m_s", self.v_push_m_s)?;
        require_nonneg("split.v_slice_m_s", self.v_slice_m_s)?;
        if self.child_ids[0].trim().is_empty()
            || self.child_ids[1].trim().is_empty()
            || self.child_ids[0] == self.child_ids[1]
        {
            return Err(CuttingError::InvalidInput {
                field: "split.child_ids",
                detail: "daughter node IDs must be non-empty and distinct".to_string(),
            });
        }
        Ok(())
    }
}

/// Conservative thermodynamic & geometric state of one discrete food piece across epochs.
#[derive(Debug, Clone, PartialEq)]
pub struct FoodPieceState {
    /// Canonical epoch member node identifier.
    pub piece_id: String,
    /// Axis-aligned prism extents `[L_x, L_y, L_z]` [m].
    pub dims_m: [f64; 3],
    /// Piece wet mass [kg] (`> 0`).
    pub mass_kg: f64,
    /// Piece moisture mass [kg] (`0 <= moisture_mass_kg <= mass_kg`).
    pub moisture_mass_kg: f64,
    /// Stored internal/thermal enthalpy [J].
    pub enthalpy_j: f64,
    /// Stored macroscopic kinetic energy [J] (`>= 0`).
    pub kinetic_energy_j: f64,
    /// Piece uniform temperature [K] (`> 0`).
    pub temperature_k: f64,
    /// Bulk specific heat capacity `c_p` [J/(kg K)] (`> 0`).
    pub specific_heat_j_kg_k: f64,
    /// Tracked elemental molar inventories (`C`, `H`, `O`, `N`, ... -> mol).
    pub elements_mol: BTreeMap<String, f64>,
}

impl FoodPieceState {
    /// Literal state identity charter registered against `xtask check-state-charters`.
    pub const STATE_CHARTER: StateIdentityCharterV2 = StateIdentityCharterV2 {
        owner: "fs-solid::cutting::split::EpochTopologicalSplit",
        state_family: "topological-split-food-piece-v1",
        schema_grammar: "dims_m:[f64;3], mass_kg:f64, moisture_mass_kg:f64, enthalpy_j:f64, kinetic_energy_j:f64, temperature_k:f64, specific_heat_j_kg_k:f64",
        codec_grammar: "nine little-endian u64 words (canonical IEEE-754 f64 bits)",
        codec_version: 1,
    };

    /// Validate finiteness and physical positivity of piece state.
    pub fn validate(&self) -> Result<(), CuttingError> {
        if self.piece_id.trim().is_empty() {
            return Err(CuttingError::InvalidInput {
                field: "piece_id",
                detail: "piece_id must be non-empty".to_string(),
            });
        }
        for &d in &self.dims_m {
            require_pos("dims_m", d)?;
        }
        require_pos("mass_kg", self.mass_kg)?;
        require_nonneg("moisture_mass_kg", self.moisture_mass_kg)?;
        if self.moisture_mass_kg > self.mass_kg * (1.0 + 1e-12) {
            return Err(CuttingError::InvalidInput {
                field: "moisture_mass_kg",
                detail: "moisture_mass_kg cannot exceed total mass_kg".to_string(),
            });
        }
        if !self.enthalpy_j.is_finite() {
            return Err(CuttingError::InvalidInput {
                field: "enthalpy_j",
                detail: "enthalpy_j must be finite".to_string(),
            });
        }
        require_nonneg("kinetic_energy_j", self.kinetic_energy_j)?;
        require_pos("temperature_k", self.temperature_k)?;
        require_pos("specific_heat_j_kg_k", self.specific_heat_j_kg_k)?;
        for &moles in self.elements_mol.values() {
            require_nonneg("elements_mol", moles)?;
        }
        Ok(())
    }

    /// Piece volume `L_x * L_y * L_z` [m^3].
    #[must_use]
    pub fn volume_m3(&self) -> f64 {
        self.dims_m[0] * self.dims_m[1] * self.dims_m[2]
    }

    /// Exterior surface area `2*(L_x L_y + L_y L_z + L_z L_x)` [m^2].
    #[must_use]
    pub fn surface_area_m2(&self) -> f64 {
        2.0 * (self.dims_m[0] * self.dims_m[1]
            + self.dims_m[1] * self.dims_m[2]
            + self.dims_m[2] * self.dims_m[0])
    }

    /// Volume-to-surface characteristic length `L_c = V / A` [m].
    #[must_use]
    pub fn characteristic_length_m(&self) -> f64 {
        self.volume_m3() / self.surface_area_m2()
    }

    /// Append canonical 9-word state payload into `words`.
    pub fn encode_state(&self, words: &mut Vec<u64>) {
        words.extend_from_slice(&[
            canonical_f64_word(self.dims_m[0]),
            canonical_f64_word(self.dims_m[1]),
            canonical_f64_word(self.dims_m[2]),
            canonical_f64_word(self.mass_kg),
            canonical_f64_word(self.moisture_mass_kg),
            canonical_f64_word(self.enthalpy_j),
            canonical_f64_word(self.kinetic_energy_j),
            canonical_f64_word(self.temperature_k),
            canonical_f64_word(self.specific_heat_j_kg_k),
        ]);
    }

    /// Decode canonical 9-word numeric payload into a [`FoodPieceState`].
    pub fn decode_state(
        piece_id: impl Into<String>,
        words: &[u64],
        elements_mol: BTreeMap<String, f64>,
    ) -> Result<Self, CuttingError> {
        let owner = Self::STATE_CHARTER.owner;
        if words.len() != 9 {
            return Err(CuttingError::StateDecode {
                owner,
                detail: format!("expected 9 state words, found {}", words.len()),
            });
        }
        let piece = Self {
            piece_id: piece_id.into(),
            dims_m: [
                decode_finite_f64_word(owner, "dims_m[0]", words[0])?,
                decode_finite_f64_word(owner, "dims_m[1]", words[1])?,
                decode_finite_f64_word(owner, "dims_m[2]", words[2])?,
            ],
            mass_kg: decode_finite_f64_word(owner, "mass_kg", words[3])?,
            moisture_mass_kg: decode_finite_f64_word(owner, "moisture_mass_kg", words[4])?,
            enthalpy_j: decode_finite_f64_word(owner, "enthalpy_j", words[5])?,
            kinetic_energy_j: decode_finite_f64_word(owner, "kinetic_energy_j", words[6])?,
            temperature_k: decode_finite_f64_word(owner, "temperature_k", words[7])?,
            specific_heat_j_kg_k: decode_finite_f64_word(owner, "specific_heat_j_kg_k", words[8])?,
            elements_mol,
        };
        piece.validate().map_err(|e| CuttingError::StateDecode {
            owner,
            detail: e.to_string(),
        })?;
        Ok(piece)
    }
}

/// Audited Atkins (2004) cutting-work transfer record matching KM6.2's
/// `fs_session::epoch::CuttingWorkRecord` 1-to-1 for zero-friction handoff.
#[derive(Debug, Clone, PartialEq)]
pub struct CuttingWorkTransferRecord {
    /// Parent node that was split.
    pub parent_node: String,
    /// Daughter node identifiers created by the split.
    pub child_nodes: Vec<String>,
    /// Total new cut-plane area `Delta_A` [m^2].
    pub total_new_surface_area_m2: f64,
    /// Pure fracture surface energy `G_c * Delta_A` [J].
    pub fracture_work_j: f64,
    /// Frictional heating `Q_fric(xi, mu)` [J].
    pub friction_heat_j: f64,
    /// Plastic deformation work `W_plast(rho)` [J].
    pub plastic_work_j: f64,
    /// Taylor-Quinney thermal conversion fraction `beta in [0, 1]`.
    pub plastic_thermal_fraction_beta: f64,
    /// Total external mechanical cutting work `W_mech = G_c * Delta_A + Q_fric + W_plast` [J].
    pub total_mechanical_work_j: f64,
    /// Thermal enthalpy deposited into daughters `Q_fric + beta * W_plast` [J].
    pub thermal_enthalpy_deposit_j: f64,
    /// Non-thermal surface/plastic energy debited `G_c * Delta_A + (1 - beta) * W_plast` [J].
    pub nonthermal_energy_debit_j: f64,
    /// Blade tip radius `rho` [m].
    pub tip_radius_m: f64,
    /// Critical bluntness radius `rho_crit = G_c / sigma_y` [m].
    pub critical_tip_radius_m: f64,
    /// True when `tip_radius_m > critical_tip_radius_m`.
    pub blunt_crushing_regime: bool,
    /// Domain-separated BLAKE3 digest of this transfer record.
    pub receipt_digest: ContentHash,
}

impl CuttingWorkTransferRecord {
    fn compute_digest(&self) -> ContentHash {
        let mut h = DomainHasher::new(CUTTING_SPLIT_RECEIPT_DOMAIN);
        h.update(&(self.parent_node.len() as u64).to_le_bytes());
        h.update(self.parent_node.as_bytes());
        h.update(&(self.child_nodes.len() as u64).to_le_bytes());
        for c in &self.child_nodes {
            h.update(&(c.len() as u64).to_le_bytes());
            h.update(c.as_bytes());
        }
        for v in [
            self.total_new_surface_area_m2,
            self.fracture_work_j,
            self.friction_heat_j,
            self.plastic_work_j,
            self.plastic_thermal_fraction_beta,
            self.total_mechanical_work_j,
            self.thermal_enthalpy_deposit_j,
            self.nonthermal_energy_debit_j,
            self.tip_radius_m,
            self.critical_tip_radius_m,
        ] {
            h.update(&canonical_f64_word(v).to_le_bytes());
        }
        h.update(&[u8::from(self.blunt_crushing_regime)]);
        h.finalize()
    }
}

/// Conservation residuals audited across a single or recursive topological split.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplitConservationAudit {
    /// Absolute mass residual `|sum(m_child) - m_parent|` [kg].
    pub mass_residual_kg: f64,
    /// Absolute moisture residual `|sum(mw_child) - mw_parent|` [kg].
    pub moisture_residual_kg: f64,
    /// Absolute kinetic-energy residual `|sum(KE_child) - KE_parent|` [J].
    pub kinetic_energy_residual_j: f64,
    /// Absolute Round-2 #8 energy balance residual
    /// `|(sum(H_child) - H_parent) - W_mech + E_nonthermal|` [J].
    pub energy_balance_residual_j: f64,
    /// Maximum absolute elemental molar residual across all tracked elements [mol].
    pub max_element_residual_mol: f64,
}

/// Output of one deterministic `1 -> 2` planar split.
#[derive(Debug, Clone, PartialEq)]
pub struct TopologicalSplitResult {
    /// Two daughter food pieces ready for epoch `k + 1`.
    pub daughters: [FoodPieceState; 2],
    /// Audited Atkins cutting-work record matching KM6.2 `CuttingWorkRecord`.
    pub work_record: CuttingWorkTransferRecord,
    /// Exact conservation audit over mass, moisture, elements, kinetic energy, and enthalpy.
    pub audit: SplitConservationAudit,
}

/// Output of recursive `1 -> 2 -> 4 -> 8` orthogonal splitting.
#[derive(Debug, Clone, PartialEq)]
pub struct RecursiveSplitOutcome {
    /// Final daughter pieces (`2^k` pieces for `k` orthogonal bisections).
    pub pieces: Vec<FoodPieceState>,
    /// Ordered cutting-work transfer records (one per planar cut).
    pub work_records: Vec<CuttingWorkTransferRecord>,
    /// Aggregate conservation audit comparing initial parent against all final pieces.
    pub aggregate_audit: SplitConservationAudit,
}

/// `[F]` Deterministic planar topological split engine for KM6.2 epoch transitions.
#[derive(Debug, Clone, Copy, Default)]
pub struct EpochTopologicalSplit;

impl EpochTopologicalSplit {
    /// Apply one planar cut splitting `parent` into two conservative daughter pieces.
    pub fn apply_planar_split(
        parent: &FoodPieceState,
        plane: &SplitPlaneSpec,
        blade: &BladeCuttingComponent,
        blade_state: &mut BladeCuttingState,
    ) -> Result<TopologicalSplitResult, CuttingError> {
        parent.validate()?;
        plane.validate()?;

        let (cut_width_m, cut_depth_m, dims0, dims1) =
            partition_axis_geometry(parent.dims_m, plane.axis, plane.fraction);
        let cut_input = CutStepInput {
            cut_width_m,
            cut_depth_m,
            v_push_m_s: plane.v_push_m_s,
            v_slice_m_s: plane.v_slice_m_s,
            food_temp_k: parent.temperature_k,
            piece_mass_kg: parent.mass_kg,
        };
        let mut working_blade = *blade_state;
        let outcome = blade.execute_cut(&mut working_blade, &cut_input)?;
        let e = outcome.energy;
        let daughters =
            build_split_daughters(parent, plane, [dims0, dims1], e.thermal_enthalpy_deposit_j);
        daughters[0].validate()?;
        daughters[1].validate()?;
        *blade_state = working_blade;

        let mut work_record = CuttingWorkTransferRecord {
            parent_node: parent.piece_id.clone(),
            child_nodes: vec![plane.child_ids[0].clone(), plane.child_ids[1].clone()],
            total_new_surface_area_m2: e.delta_area_m2,
            fracture_work_j: e.fracture_work_j,
            friction_heat_j: e.friction_heat_j,
            plastic_work_j: e.plastic_work_j,
            plastic_thermal_fraction_beta: e.plastic_thermal_fraction_beta,
            total_mechanical_work_j: e.total_mechanical_work_j,
            thermal_enthalpy_deposit_j: e.thermal_enthalpy_deposit_j,
            nonthermal_energy_debit_j: e.nonthermal_energy_debit_j,
            tip_radius_m: e.tip_radius_m,
            critical_tip_radius_m: e.critical_tip_radius_m,
            blunt_crushing_regime: e.blunt_crushing_regime,
            receipt_digest: ContentHash([0u8; 32]),
        };
        work_record.receipt_digest = work_record.compute_digest();

        let audit = audit_conservation(parent, &daughters, std::slice::from_ref(&work_record));
        Ok(TopologicalSplitResult {
            daughters,
            work_record,
            audit,
        })
    }

    /// Recursively bisect `parent` along each axis in `axes` (`1 -> 2 -> 4 -> 8` for
    /// `[X, Y, Z]`), returning all final daughter pieces, cutting-work transfer records,
    /// and aggregate conservation audit.
    pub fn apply_recursive_bisections(
        parent: &FoodPieceState,
        axes: &[SplitAxis],
        v_push_m_s: f64,
        v_slice_m_s: f64,
        blade: &BladeCuttingComponent,
        blade_state: &mut BladeCuttingState,
    ) -> Result<RecursiveSplitOutcome, CuttingError> {
        parent.validate()?;
        if axes.is_empty() {
            return Err(CuttingError::InvalidInput {
                field: "axes",
                detail: "at least one split axis is required".to_string(),
            });
        }
        if axes.len() > MAX_RECURSIVE_SPLIT_STAGES {
            return Err(CuttingError::InvalidInput {
                field: "axes",
                detail: format!(
                    "recursive split depth {} exceeds RULE 1.1 cap ({MAX_RECURSIVE_SPLIT_STAGES})",
                    axes.len()
                ),
            });
        }
        let mut working_blade = *blade_state;
        let mut current = vec![parent.clone()];
        let mut records = Vec::new();
        for (stage, &axis) in axes.iter().enumerate() {
            let mut next = Vec::with_capacity(current.len() * 2);
            for piece in &current {
                let plane = SplitPlaneSpec {
                    axis,
                    fraction: 0.5,
                    v_push_m_s,
                    v_slice_m_s,
                    child_ids: [
                        format!("{}_s{stage}a", piece.piece_id),
                        format!("{}_s{stage}b", piece.piece_id),
                    ],
                };
                let res = Self::apply_planar_split(piece, &plane, blade, &mut working_blade)?;
                records.push(res.work_record);
                let [c0, c1] = res.daughters;
                next.push(c0);
                next.push(c1);
            }
            current = next;
        }
        *blade_state = working_blade;
        let aggregate_audit = audit_conservation(parent, &current, &records);
        Ok(RecursiveSplitOutcome {
            pieces: current,
            work_records: records,
            aggregate_audit,
        })
    }
}

fn partition_axis_geometry(
    dims: [f64; 3],
    axis: SplitAxis,
    fraction: f64,
) -> (f64, f64, [f64; 3], [f64; 3]) {
    match axis {
        SplitAxis::X => {
            let lx0 = dims[0] * fraction;
            let lx1 = dims[0] - lx0;
            (
                dims[1],
                dims[2],
                [lx0, dims[1], dims[2]],
                [lx1, dims[1], dims[2]],
            )
        }
        SplitAxis::Y => {
            let ly0 = dims[1] * fraction;
            let ly1 = dims[1] - ly0;
            (
                dims[0],
                dims[2],
                [dims[0], ly0, dims[2]],
                [dims[0], ly1, dims[2]],
            )
        }
        SplitAxis::Z => {
            let lz0 = dims[2] * fraction;
            let lz1 = dims[2] - lz0;
            (
                dims[0],
                dims[1],
                [dims[0], dims[1], lz0],
                [dims[0], dims[1], lz1],
            )
        }
    }
}

fn build_split_daughters(
    parent: &FoodPieceState,
    plane: &SplitPlaneSpec,
    daughter_dims: [[f64; 3]; 2],
    thermal_deposit_j: f64,
) -> [FoodPieceState; 2] {
    let f = plane.fraction;
    let m0 = parent.mass_kg * f;
    let m1 = parent.mass_kg - m0;
    let mw0 = parent.moisture_mass_kg * f;
    let mw1 = parent.moisture_mass_kg - mw0;
    let ke0 = parent.kinetic_energy_j * f;
    let ke1 = parent.kinetic_energy_j - ke0;

    let total_post_enthalpy = parent.enthalpy_j + thermal_deposit_j;
    let h0 = total_post_enthalpy * f;
    let h1 = total_post_enthalpy - h0;
    let t_post =
        parent.temperature_k + thermal_deposit_j / (parent.mass_kg * parent.specific_heat_j_kg_k);

    let mut el0 = BTreeMap::new();
    let mut el1 = BTreeMap::new();
    for (sym, &moles) in &parent.elements_mol {
        let n0 = moles * f;
        el0.insert(sym.clone(), n0);
        el1.insert(sym.clone(), moles - n0);
    }

    [
        FoodPieceState {
            piece_id: plane.child_ids[0].clone(),
            dims_m: daughter_dims[0],
            mass_kg: m0,
            moisture_mass_kg: mw0,
            enthalpy_j: h0,
            kinetic_energy_j: ke0,
            temperature_k: t_post,
            specific_heat_j_kg_k: parent.specific_heat_j_kg_k,
            elements_mol: el0,
        },
        FoodPieceState {
            piece_id: plane.child_ids[1].clone(),
            dims_m: daughter_dims[1],
            mass_kg: m1,
            moisture_mass_kg: mw1,
            enthalpy_j: h1,
            kinetic_energy_j: ke1,
            temperature_k: t_post,
            specific_heat_j_kg_k: parent.specific_heat_j_kg_k,
            elements_mol: el1,
        },
    ]
}

fn audit_conservation(
    parent: &FoodPieceState,
    daughters: &[FoodPieceState],
    records: &[CuttingWorkTransferRecord],
) -> SplitConservationAudit {
    let sum_m: f64 = daughters.iter().map(|d| d.mass_kg).sum();
    let sum_mw: f64 = daughters.iter().map(|d| d.moisture_mass_kg).sum();
    let sum_ke: f64 = daughters.iter().map(|d| d.kinetic_energy_j).sum();
    let sum_h: f64 = daughters.iter().map(|d| d.enthalpy_j).sum();
    let sum_w_mech: f64 = records.iter().map(|r| r.total_mechanical_work_j).sum();
    let sum_e_nonth: f64 = records.iter().map(|r| r.nonthermal_energy_debit_j).sum();

    let mut max_el = 0.0_f64;
    for (sym, &parent_mol) in &parent.elements_mol {
        let child_mol: f64 = daughters
            .iter()
            .map(|d| d.elements_mol.get(sym).copied().unwrap_or(0.0))
            .sum();
        max_el = max_el.max((child_mol - parent_mol).abs());
    }
    SplitConservationAudit {
        mass_residual_kg: (sum_m - parent.mass_kg).abs(),
        moisture_residual_kg: (sum_mw - parent.moisture_mass_kg).abs(),
        kinetic_energy_residual_j: (sum_ke - parent.kinetic_energy_j).abs(),
        energy_balance_residual_j: ((sum_h - parent.enthalpy_j) - sum_w_mech + sum_e_nonth).abs(),
        max_element_residual_mol: max_el,
    }
}
