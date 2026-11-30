//! L6 `EpochOrchestrator`: Conservative open-boundary state-transfer operator
//! chaining immutable sealed physics epochs across discrete topological changes
//! (bead `frankensim-kdt-root-pgmp3.7.3`, KM6.2).
//!
//! # Single-Threaded Runner Isolation (Round-2 TRAP 2.2)
//!
//! `fs_system::System` is `!Send + !Sync` (it owns an `Rc<()>` identity token
//! and `Box<dyn Any>` state slots), and `fs_ledger::Ledger` is `!Send` (fsqlite
//! connection). By contrast, [`crate::Governor`] enforces `Send + Sync` on its
//! hot paths via an internal mutex.
//!
//! Therefore [`EpochOrchestrator`] is **explicitly `!Send + !Sync`** (carrying
//! `PhantomData<Rc<()>>`) and runs strictly **outside** `Governor`'s locked
//! state, mirroring the single-threaded `flush_scope_to_ledger` pattern. Never
//! embed an `EpochOrchestrator` inside a `Governor`-locked structure.
//!
//! # Zero-Overhead `fs-system` Bridge Pattern
//!
//! Because `fs-session` does not pull `fs-system` into its crate dependency
//! graph (preserving `--locked --offline` build stability), [`EpochOrchestrator`]
//! drives any sealed epoch engine through the object-safe [`EpochSystemBridge`]
//! trait whose ABI matches KM6.1a's `System::export_member_words(node)` and
//! `SystemBuilder::with_epoch_origin(time, steps)` 1-to-1:
//!
//! ```text
//! // In L6 caller (`fs-cli` / scenario runner):
//! // 1. export_active_members(): map `System::export_member_words(node)` -> `MemberStateSnapshot`
//! // 2. commit_next_epoch(): seed `SystemBuilder::new().with_epoch_origin(
//! //        Sum::from_parts(origin.time_s_hi, origin.time_s_lo), origin.steps)`
//! ```
//!
//! # Physics Conservation Contract (Round-2 Physics #8)
//!
//! Across every epoch boundary `t_k -> t_{k+1}`, the orchestrator enforces
//! open-boundary conservation to `128 * f64::EPSILON * scale` before committing
//! the next epoch:
//! - Mass: `Delta M_active - (M_admitted - M_retired) == 0`
//! - Energy (with Atkins 2004 cutting work split):
//!   `W_mech = G_c * Delta_A + Q_fric + W_plast`, where
//!   `Q_thermal = Q_fric + beta * W_plast` is deposited thermally into daughter
//!   enthalpy and `E_nonthermal = G_c * Delta_A + (1 - beta) * W_plast` is
//!   debited as non-thermal surface/plastic energy, so
//!   `Delta E_active - (E_admitted - E_retired) - W_mech + E_nonthermal == 0`
//!   (equivalently `Delta E_active - (E_admitted - E_retired) - Q_thermal == 0`),
//!   with bluntness crushing flag `tip_radius_m > critical_tip_radius_m`.
//! - Elements: `Delta n_e - (n_e_admitted - n_e_retired) == 0` for every
//!   tracked element symbol (`C`, `H`, `O`, `N`, `Na`, `Cl`, ...).
//! - Second Law: `Delta S_transfer = Delta S_active - (S_admitted - S_retired) >= 0`.

use core::fmt;
use core::marker::PhantomData;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use fs_blake3::{ContentHash, DomainHasher};

/// Domain separator for canonical per-member and per-epoch state digests.
pub const EPOCH_STATE_DIGEST_DOMAIN: &str = "frankensim.session.epoch.state.v1";

/// Domain separator for canonical [`EpochTransferReceipt`] BLAKE3 identities.
pub const EPOCH_RECEIPT_DOMAIN: &str = "frankensim.session.epoch.transfer_receipt.v1";

/// Domain separator for rolling Merkle chain roots in [`EpochLedger`].
pub const EPOCH_LEDGER_CHAIN_DOMAIN: &str = "frankensim.session.epoch.ledger_chain.v1";

/// Relative floating-point conservation tolerance multiplier
/// (`tolerance = 128 * f64::EPSILON * scale`).
pub const CONSERVATION_REL_EPS_FACTOR: f64 = 128.0;

/// Canonicalize IEEE-754 float bits so `-0.0` and `+0.0` hash identically.
fn canonical_f64_bits(value: f64) -> u64 {
    if value == 0.0 {
        0.0_f64.to_bits()
    } else {
        value.to_bits()
    }
}

/// Write a length-prefixed UTF-8 string into a BLAKE3 domain hasher.
fn hash_str(hasher: &mut DomainHasher, text: &str) {
    hasher.update(&(text.len() as u64).to_le_bytes());
    hasher.update(text.as_bytes());
}

/// Write a canonical `f64` into a BLAKE3 domain hasher.
fn hash_f64(hasher: &mut DomainHasher, value: f64) {
    hasher.update(&canonical_f64_bits(value).to_le_bytes());
}

/// Neumaier-compensated scalar accumulator for deterministic summation.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct CompensatedSum {
    sum: f64,
    compensation: f64,
}

impl CompensatedSum {
    fn add(&mut self, value: f64) {
        let t = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.compensation += (self.sum - t) + value;
        } else {
            self.compensation += (value - t) + self.sum;
        }
        self.sum = t;
    }

    fn value(self) -> f64 {
        self.sum + self.compensation
    }
}

/// Compensated wall-clock time and cumulative accepted step count bridging
/// static epochs, matching KM6.1a's `fs_system::Sum` + `steps: u64` ABI.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct EpochOrigin {
    /// Primary Neumaier wall-clock sum [s].
    pub time_s_hi: f64,
    /// Low-order Neumaier compensation term [s].
    pub time_s_lo: f64,
    /// Cumulative accepted steps prior to or at this boundary.
    pub steps: u64,
}

impl EpochOrigin {
    /// Zero genesis origin (`t = 0.0 s`, `steps = 0`).
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            time_s_hi: 0.0,
            time_s_lo: 0.0,
            steps: 0,
        }
    }

    /// Construct a validated [`EpochOrigin`] from compensated time parts and
    /// cumulative step count.
    pub fn new(time_s_hi: f64, time_s_lo: f64, steps: u64) -> Result<Self, EpochError> {
        if !time_s_hi.is_finite() || !time_s_lo.is_finite() {
            return Err(EpochError::InvalidInput {
                field: "epoch_origin.time_s",
                detail: "compensated time components must be finite".to_owned(),
            });
        }
        let total = time_s_hi + time_s_lo;
        if !(total.is_finite() && total >= 0.0) {
            return Err(EpochError::InvalidInput {
                field: "epoch_origin.time_s",
                detail: format!("wall-clock time must be finite and >= 0, got {total}"),
            });
        }
        Ok(Self {
            time_s_hi,
            time_s_lo,
            steps,
        })
    }

    /// Construct a validated [`EpochOrigin`] from a scalar wall-clock time [s].
    pub fn from_time_s(time_s: f64, steps: u64) -> Result<Self, EpochError> {
        Self::new(time_s, 0.0, steps)
    }

    /// Reconstructed compensated wall-clock time [s].
    #[must_use]
    pub fn time_s(&self) -> f64 {
        self.time_s_hi + self.time_s_lo
    }

    /// Advance this origin by `dt_s >= 0` using Neumaier compensated addition
    /// and checked step addition.
    pub fn advance(&self, dt_s: f64, delta_steps: u64) -> Result<Self, EpochError> {
        if !(dt_s.is_finite() && dt_s >= 0.0) {
            return Err(EpochError::InvalidInput {
                field: "epoch_origin.dt_s",
                detail: format!("time advance must be finite and >= 0, got {dt_s}"),
            });
        }
        let steps =
            self.steps
                .checked_add(delta_steps)
                .ok_or_else(|| EpochError::InvalidInput {
                    field: "epoch_origin.steps",
                    detail: "cumulative step count overflowed u64".to_owned(),
                })?;
        let t = self.time_s_hi + dt_s;
        let comp = if self.time_s_hi.abs() >= dt_s.abs() {
            self.time_s_lo + ((self.time_s_hi - t) + dt_s)
        } else {
            self.time_s_lo + ((dt_s - t) + self.time_s_hi)
        };
        Self::new(t, comp, steps)
    }

    /// Whether `self` is monotonically at or after `earlier` in both wall-clock
    /// time and cumulative accepted steps.
    #[must_use]
    pub fn is_monotonically_after_or_equal(&self, earlier: &Self) -> bool {
        let t_now = self.time_s();
        let t_prev = earlier.time_s();
        t_now.is_finite() && t_prev.is_finite() && t_now >= t_prev && self.steps >= earlier.steps
    }

    fn hash_into(&self, hasher: &mut DomainHasher) {
        hash_f64(hasher, self.time_s_hi);
        hash_f64(hasher, self.time_s_lo);
        hasher.update(&self.steps.to_le_bytes());
    }
}

/// Exported accepted state and conservative audit invariants for one active
/// member of a sealed epoch, matching KM6.1a's `MemberStateTransfer` ABI.
#[derive(Debug, Clone, PartialEq)]
pub struct MemberStateSnapshot {
    /// Unique canonical member identifier within its epoch.
    pub node_id: String,
    /// Codec schema version emitted by the component state charter.
    pub schema_version: u32,
    /// Canonical encoded state words (`Component::encode_state`).
    pub words: Vec<u64>,
    /// Independently measured stored mass [kg] (`>= 0.0`).
    pub mass_kg: f64,
    /// Independently measured stored internal/thermal energy [J].
    pub energy_j: f64,
    /// Independently measured thermodynamic entropy [J/K].
    pub entropy_j_k: f64,
    /// Independently measured elemental molar inventory (`symbol -> mol`, `>= 0.0`).
    pub elements_mol: BTreeMap<String, f64>,
}

impl MemberStateSnapshot {
    /// Validate finiteness, identifier cleanliness, and non-negative mass/elements.
    pub fn validate(&self, context: &'static str) -> Result<(), EpochError> {
        if self.node_id.is_empty() || self.node_id.trim() != self.node_id {
            return Err(EpochError::InvalidInput {
                field: context,
                detail: format!("invalid node_id `{}`", self.node_id),
            });
        }
        if !(self.mass_kg.is_finite() && self.mass_kg >= 0.0) {
            return Err(EpochError::InvalidInput {
                field: context,
                detail: format!(
                    "node `{}` has invalid mass_kg {}",
                    self.node_id, self.mass_kg
                ),
            });
        }
        if !self.energy_j.is_finite() {
            return Err(EpochError::InvalidInput {
                field: context,
                detail: format!(
                    "node `{}` has non-finite energy_j {}",
                    self.node_id, self.energy_j
                ),
            });
        }
        if !self.entropy_j_k.is_finite() {
            return Err(EpochError::InvalidInput {
                field: context,
                detail: format!(
                    "node `{}` has non-finite entropy_j_k {}",
                    self.node_id, self.entropy_j_k
                ),
            });
        }
        validate_element_map(&self.elements_mol, context, &self.node_id)?;
        Ok(())
    }

    /// Canonical domain-separated BLAKE3 digest of this member snapshot.
    #[must_use]
    pub fn state_digest(&self) -> ContentHash {
        let mut hasher = DomainHasher::new(EPOCH_STATE_DIGEST_DOMAIN);
        self.hash_into(&mut hasher);
        hasher.finalize()
    }

    fn hash_into(&self, hasher: &mut DomainHasher) {
        hash_str(hasher, &self.node_id);
        hasher.update(&self.schema_version.to_le_bytes());
        hasher.update(&(self.words.len() as u64).to_le_bytes());
        for &word in &self.words {
            hasher.update(&word.to_le_bytes());
        }
        hash_f64(hasher, self.mass_kg);
        hash_f64(hasher, self.energy_j);
        hash_f64(hasher, self.entropy_j_k);
        hasher.update(&(self.elements_mol.len() as u64).to_le_bytes());
        for (symbol, &moles) in &self.elements_mol {
            hash_str(hasher, symbol);
            hash_f64(hasher, moles);
        }
    }
}

/// Validate a map of element symbols to finite non-negative molar inventories.
fn validate_element_map(
    elements: &BTreeMap<String, f64>,
    field: &'static str,
    owner: &str,
) -> Result<(), EpochError> {
    for (symbol, &moles) in elements {
        if symbol.is_empty() || symbol.trim() != symbol {
            return Err(EpochError::InvalidInput {
                field,
                detail: format!("owner `{owner}` has invalid element symbol `{symbol}`"),
            });
        }
        if !(moles.is_finite() && moles >= 0.0) {
            return Err(EpochError::InvalidInput {
                field,
                detail: format!("owner `{owner}` element `{symbol}` has invalid moles {moles}"),
            });
        }
    }
    Ok(())
}

/// Compute canonical domain-separated BLAKE3 digest over a set of member
/// snapshots sorted by `node_id`.
#[must_use]
pub fn snapshots_digest(snapshots: &[MemberStateSnapshot]) -> ContentHash {
    let mut order: Vec<usize> = (0..snapshots.len()).collect();
    order.sort_by(|&a, &b| snapshots[a].node_id.cmp(&snapshots[b].node_id));
    let mut hasher = DomainHasher::new(EPOCH_STATE_DIGEST_DOMAIN);
    hasher.update(&(order.len() as u64).to_le_bytes());
    for idx in order {
        snapshots[idx].hash_into(&mut hasher);
    }
    hasher.finalize()
}

/// Discrete event or guard condition terminating one static sealed epoch.
#[derive(Debug, Clone, PartialEq)]
pub enum EpochBoundaryTrigger {
    /// Terminate at absolute wall-clock event time `target_time_s` [s].
    AtTime {
        /// Target wall-clock timestamp [s].
        target_time_s: f64,
    },
    /// Terminate after advancing by `duration_s` [s] from epoch start.
    AfterDuration {
        /// Relative epoch duration [s].
        duration_s: f64,
    },
    /// Terminate after advancing exactly `step_count` accepted steps.
    AfterSteps {
        /// Number of accepted steps (`>= 1`).
        step_count: u64,
    },
    /// Terminate when a named physical guard fires (for example core
    /// temperature reached or timer elapsed), bounded by `max_time_s`.
    GuardPredicate {
        /// Human-readable guard identifier for receipts and logs.
        label: String,
        /// Hard upper bound on wall-clock duration [s] before forced handoff.
        max_time_s: f64,
    },
}

impl EpochBoundaryTrigger {
    /// Validate trigger finiteness and domain bounds.
    pub fn validate(&self) -> Result<(), EpochError> {
        match self {
            Self::AtTime { target_time_s } => {
                if !(target_time_s.is_finite() && *target_time_s >= 0.0) {
                    return Err(EpochError::InvalidInput {
                        field: "trigger.target_time_s",
                        detail: format!("target_time_s must be finite >= 0, got {target_time_s}"),
                    });
                }
            }
            Self::AfterDuration { duration_s } => {
                if !(duration_s.is_finite() && *duration_s >= 0.0) {
                    return Err(EpochError::InvalidInput {
                        field: "trigger.duration_s",
                        detail: format!("duration_s must be finite >= 0, got {duration_s}"),
                    });
                }
            }
            Self::AfterSteps { step_count } => {
                if *step_count == 0 {
                    return Err(EpochError::InvalidInput {
                        field: "trigger.step_count",
                        detail: "step_count must be >= 1".to_owned(),
                    });
                }
            }
            Self::GuardPredicate { label, max_time_s } => {
                if label.is_empty() {
                    return Err(EpochError::InvalidInput {
                        field: "trigger.label",
                        detail: "guard predicate label must be non-empty".to_owned(),
                    });
                }
                if !(max_time_s.is_finite() && *max_time_s > 0.0) {
                    return Err(EpochError::InvalidInput {
                        field: "trigger.max_time_s",
                        detail: format!("max_time_s must be finite > 0, got {max_time_s}"),
                    });
                }
            }
        }
        Ok(())
    }
}

/// One daughter piece created by [`StateTransferOp::Split`].
#[derive(Debug, Clone, PartialEq)]
pub struct SplitPiece {
    /// Canonical node identifier of the daughter piece in epoch `k + 1`.
    pub child_node: String,
    /// Fraction of parent mass assigned to this piece in `(0.0, 1.0]`.
    pub mass_fraction: f64,
    /// Newly exposed cut surface area attributed to this piece [m^2] (`>= 0.0`).
    pub new_surface_area_m2: f64,
}

/// Conservative topological state-transfer operation at an epoch boundary.
#[derive(Debug, Clone, PartialEq)]
pub enum StateTransferOp {
    /// Equipment or food item remaining attached at the same station across
    /// the epoch boundary.
    CarryForward {
        /// Node identifier in epoch `k`.
        old_node: String,
        /// Node identifier in epoch `k + 1`.
        new_node: String,
    },
    /// Physical relocation of cookware or food between stations (for example
    /// range -> oven -> pass -> insulated hot-holding carrier).
    Relocate {
        /// Node identifier in epoch `k`.
        old_node: String,
        /// Node identifier in epoch `k + 1`.
        new_node: String,
        /// Source station label in epoch `k`.
        from_station: String,
        /// Destination station label in epoch `k + 1`.
        to_station: String,
    },
    /// Mechanical cutting, slicing, dicing, or portioning with explicit Atkins
    /// (2004) cutting-work partition (Round-2 Physics #8):
    /// `W_mech = G_c * Delta_A + Q_fric(xi, mu) + W_plast(rho)`.
    ///
    /// Thermal deposit `Q_fric + beta * W_plast` heats daughter food/blade
    /// enthalpy, while `G_c * Delta_A + (1 - beta) * W_plast` is debited as
    /// non-thermal surface/plastic energy.
    Split {
        /// Parent node identifier in epoch `k`.
        parent_node: String,
        /// Daughter pieces in epoch `k + 1` (`len >= 2`, mass fractions sum to `1.0`).
        children: Vec<SplitPiece>,
        /// Pure Mode-I/III fracture surface energy `G_c * Delta_A` [J] (`>= 0.0`).
        fracture_work_j: f64,
        /// Slice-push frictional heating `Q_fric(xi, mu)` [J] (`>= 0.0`).
        friction_heat_j: f64,
        /// Plastic deformation work `W_plast(rho)` [J] (`>= 0.0`).
        plastic_work_j: f64,
        /// Taylor-Quinney fraction `beta in [0.0, 1.0]` of `W_plast` converted to heat.
        plastic_thermal_fraction_beta: f64,
        /// Blade tip radius `rho` [m] (`>= 0.0`).
        tip_radius_m: f64,
        /// Critical bluntness radius `rho_crit ~ G_c / sigma_y` [m] (`> 0.0`).
        critical_tip_radius_m: f64,
    },
    /// Combining multiple active vessels, stocks, sauces, or fond + deglazing
    /// liquid into a single active target node.
    Merge {
        /// Source node identifiers in epoch `k` (`len >= 2`, unique).
        source_nodes: Vec<String>,
        /// Merged target node identifier in epoch `k + 1`.
        target_node: String,
    },
    /// Open-boundary admission of a fresh raw ingredient or cookware batch into
    /// the active shift from external storage.
    AdmitBatch {
        /// Newly admitted node identifier in epoch `k + 1`.
        new_node: String,
        /// Declared admitted mass [kg] (`>= 0.0`).
        initial_mass_kg: f64,
        /// Declared admitted internal/thermal energy [J].
        initial_energy_j: f64,
        /// Declared admitted thermodynamic entropy [J/K].
        initial_entropy_j_k: f64,
        /// Declared admitted elemental molar inventory (`symbol -> mol`).
        initial_elements: BTreeMap<String, f64>,
    },
    /// Open-boundary retirement of a finished dish or removed vessel exiting
    /// active simulation to service or dock-out.
    RetireServed {
        /// Exiting node identifier in epoch `k`.
        old_node: String,
        /// Declared retired mass [kg] (`>= 0.0`).
        retired_mass_kg: f64,
        /// Declared retired internal/thermal energy [J].
        retired_energy_j: f64,
        /// Declared retired thermodynamic entropy [J/K].
        retired_entropy_j_k: f64,
        /// Declared retired elemental molar inventory (`symbol -> mol`).
        retired_elements: BTreeMap<String, f64>,
    },
}

/// Audited Atkins (2004) cutting-work breakdown recorded inside
/// [`EpochTransferReceipt`] for every [`StateTransferOp::Split`].
#[derive(Debug, Clone, PartialEq)]
pub struct CuttingWorkRecord {
    /// Parent node that was split.
    pub parent_node: String,
    /// Daughter node identifiers created by the split.
    pub child_nodes: Vec<String>,
    /// Total new cut surface area across all daughters [m^2].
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
    /// Thermal enthalpy deposited into daughter food/blade `Q_fric + beta * W_plast` [J].
    pub thermal_enthalpy_deposit_j: f64,
    /// Non-thermal surface/plastic energy debited `G_c * Delta_A + (1 - beta) * W_plast` [J].
    pub nonthermal_energy_debit_j: f64,
    /// Blade tip radius `rho` [m].
    pub tip_radius_m: f64,
    /// Critical bluntness radius `rho_crit ~ G_c / sigma_y` [m].
    pub critical_tip_radius_m: f64,
    /// True when `tip_radius_m > critical_tip_radius_m` (blunt crushing regime).
    pub blunt_crushing_regime: bool,
}

impl CuttingWorkRecord {
    fn hash_into(&self, hasher: &mut DomainHasher) {
        hash_str(hasher, &self.parent_node);
        hasher.update(&(self.child_nodes.len() as u64).to_le_bytes());
        for child in &self.child_nodes {
            hash_str(hasher, child);
        }
        hash_f64(hasher, self.total_new_surface_area_m2);
        hash_f64(hasher, self.fracture_work_j);
        hash_f64(hasher, self.friction_heat_j);
        hash_f64(hasher, self.plastic_work_j);
        hash_f64(hasher, self.plastic_thermal_fraction_beta);
        hash_f64(hasher, self.total_mechanical_work_j);
        hash_f64(hasher, self.thermal_enthalpy_deposit_j);
        hash_f64(hasher, self.nonthermal_energy_debit_j);
        hash_f64(hasher, self.tip_radius_m);
        hash_f64(hasher, self.critical_tip_radius_m);
        hasher.update(&[u8::from(self.blunt_crushing_regime)]);
    }
}

/// Which physical conservation law failed at an epoch boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConservationQuantity {
    /// Active mass balance `Delta M_active - (M_admitted - M_retired)`.
    Mass,
    /// Active energy balance `Delta E_active - (E_admitted - E_retired) - W_mech + E_nonthermal`.
    Energy,
    /// Elemental molar balance for one named chemical element (`C`, `H`, `O`, ...).
    Element {
        /// Element symbol.
        symbol: String,
    },
    /// Second-law transfer entropy inequality `Delta S_transfer >= 0`.
    Entropy,
}

impl fmt::Display for ConservationQuantity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mass => write!(f, "mass [kg]"),
            Self::Energy => write!(f, "energy [J]"),
            Self::Element { symbol } => write!(f, "element `{symbol}` [mol]"),
            Self::Entropy => write!(f, "entropy [J/K]"),
        }
    }
}

/// Structured fail-closed errors from [`EpochOrchestrator`] and [`EpochLedger`].
#[derive(Debug, Clone, PartialEq)]
pub enum EpochError {
    /// Invalid or non-finite input parameter, schedule, or snapshot field.
    InvalidInput {
        /// Offending field or logical context.
        field: &'static str,
        /// Actionable explanation of what was refused.
        detail: String,
    },
    /// A node exported from epoch `k` was not consumed by any [`StateTransferOp`].
    DanglingOldNode {
        /// Unconsumed active node identifier.
        node_id: String,
    },
    /// A node from epoch `k` was consumed by more than one [`StateTransferOp`].
    DuplicateOldNode {
        /// Repeatedly referenced old node identifier.
        node_id: String,
    },
    /// A [`StateTransferOp`] referenced an old node absent from epoch `k`.
    UnknownOldNode {
        /// Unknown old node identifier.
        node_id: String,
    },
    /// Two [`StateTransferOp`]s attempted to produce the same node in epoch `k + 1`.
    DuplicateNewNode {
        /// Colliding new node identifier.
        node_id: String,
    },
    /// The bridge omitted a declared new-epoch member snapshot.
    MissingNewNode {
        /// Expected new node identifier.
        node_id: String,
    },
    /// The bridge returned a new-epoch member snapshot not declared by `ops`,
    /// or returned duplicate snapshots for the same node.
    UnexpectedNewNode {
        /// Unexpected or duplicated new node identifier.
        node_id: String,
    },
    /// Epoch wall-clock time or cumulative step count moved backwards.
    NonMonotonicOrigin {
        /// Previous boundary origin.
        previous: EpochOrigin,
        /// Rejected candidate origin.
        attempted: EpochOrigin,
    },
    /// Open-boundary mass, energy, elemental, or second-law conservation failed.
    ConservationViolation {
        /// Epoch transition index (`k -> k + 1`).
        epoch_index: u64,
        /// Operation scope or `"global"` when caught by the system-wide gate.
        scope: String,
        /// Conservation quantity that failed.
        quantity: ConservationQuantity,
        /// Signed conservation defect (or negative entropy generation).
        defect: f64,
        /// Strict allowable rounding tolerance `128 * f64::EPSILON * scale`.
        tolerance: f64,
    },
    /// Bridge adapter error while sealing, advancing, or exporting an epoch.
    Bridge {
        /// Phase where the bridge refused (`"seal_initial"`, `"advance"`, `"export"`, `"prepare"`, `"commit"`).
        phase: &'static str,
        /// Diagnostic message from the bridge owner.
        detail: String,
    },
    /// Offline verification of an [`EpochLedger`] detected digest or chain corruption.
    ChainIntegrity {
        /// Epoch or receipt index where integrity failed.
        index: u64,
        /// Specific integrity defect.
        detail: String,
    },
}

impl fmt::Display for EpochError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { field, detail } => {
                write!(f, "invalid epoch input `{field}`: {detail}")
            }
            Self::DanglingOldNode { node_id } => {
                write!(
                    f,
                    "active node `{node_id}` from previous epoch was not consumed by any transfer op"
                )
            }
            Self::DuplicateOldNode { node_id } => {
                write!(
                    f,
                    "active node `{node_id}` was consumed by multiple transfer ops"
                )
            }
            Self::UnknownOldNode { node_id } => {
                write!(
                    f,
                    "transfer op referenced unknown node `{node_id}` absent from previous epoch"
                )
            }
            Self::DuplicateNewNode { node_id } => {
                write!(
                    f,
                    "multiple transfer ops targeted the same new-epoch node `{node_id}`"
                )
            }
            Self::MissingNewNode { node_id } => {
                write!(
                    f,
                    "bridge omitted new-epoch snapshot for declared node `{node_id}`"
                )
            }
            Self::UnexpectedNewNode { node_id } => {
                write!(
                    f,
                    "bridge returned unexpected or duplicate new-epoch snapshot `{node_id}`"
                )
            }
            Self::NonMonotonicOrigin {
                previous,
                attempted,
            } => write!(
                f,
                "epoch origin moved backwards: previous (t={} s, steps={}) -> attempted (t={} s, steps={})",
                previous.time_s(),
                previous.steps,
                attempted.time_s(),
                attempted.steps
            ),
            Self::ConservationViolation {
                epoch_index,
                scope,
                quantity,
                defect,
                tolerance,
            } => write!(
                f,
                "epoch {epoch_index} conservation violation in {scope} for {quantity}: defect={defect:e}, tolerance={tolerance:e}"
            ),
            Self::Bridge { phase, detail } => {
                write!(f, "epoch bridge failed during `{phase}`: {detail}")
            }
            Self::ChainIntegrity { index, detail } => {
                write!(f, "epoch ledger chain integrity error at {index}: {detail}")
            }
        }
    }
}

impl std::error::Error for EpochError {}

/// Declarative metadata describing one static sealed epoch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpochSpec {
    /// Human-readable epoch name (for example `"range-sear"`, `"oven-finish"`).
    pub label: String,
    /// Optional active station bindings for audit clarity (`node_id -> station`).
    pub station_bindings: BTreeMap<String, String>,
}

impl EpochSpec {
    /// Construct a new [`EpochSpec`] with a label and empty station map.
    #[must_use]
    pub fn new(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            station_bindings: BTreeMap::new(),
        }
    }

    /// Attach a station binding (`node_id -> station`) for provenance.
    #[must_use]
    pub fn with_station(mut self, node_id: impl Into<String>, station: impl Into<String>) -> Self {
        self.station_bindings.insert(node_id.into(), station.into());
        self
    }
}

/// One scheduled epoch boundary transition inside an [`EpochPlan`].
#[derive(Debug, Clone, PartialEq)]
pub struct EpochTransition {
    /// Event or guard terminating the current epoch `k`.
    pub trigger: EpochBoundaryTrigger,
    /// Complete bijection of conservative transfer operations from epoch `k` to
    /// epoch `k + 1`.
    pub ops: Vec<StateTransferOp>,
    /// Specification of the successor epoch `k + 1`.
    pub next_epoch: EpochSpec,
}

/// Declarative multi-epoch shift schedule driven by [`EpochOrchestrator`].
#[derive(Debug, Clone, PartialEq)]
pub struct EpochPlan {
    /// Starting wall-clock origin for epoch 0.
    pub initial_origin: EpochOrigin,
    /// Specification of epoch 0.
    pub initial_epoch: EpochSpec,
    /// Ordered sequence of boundary transitions (`epoch k -> epoch k + 1`).
    pub transitions: Vec<EpochTransition>,
    /// Optional terminal trigger to advance the final epoch after the last
    /// transition (for example passive holding prior to shift end).
    pub final_trigger: Option<EpochBoundaryTrigger>,
}

/// Content-addressed conservation receipt emitted for every accepted epoch
/// boundary transition `k -> k + 1`.
#[derive(Debug, Clone, PartialEq)]
pub struct EpochTransferReceipt {
    /// Zero-based transition index (`k -> k + 1`).
    pub epoch_index: u64,
    /// Exact wall-clock origin at the boundary handoff.
    pub origin: EpochOrigin,
    /// BLAKE3 hash of the preceding receipt (`[0; 32]` for transition `0`).
    pub parent_receipt_hash: ContentHash,
    /// Canonical BLAKE3 digest of all active member states exported from epoch `k`.
    pub pre_state_digest: ContentHash,
    /// Canonical BLAKE3 digest of all active member states sealed into epoch `k + 1`.
    pub post_state_digest: ContentHash,
    /// Total mass admitted via [`StateTransferOp::AdmitBatch`] [kg].
    pub mass_admitted_kg: f64,
    /// Total mass retired via [`StateTransferOp::RetireServed`] [kg].
    pub mass_retired_kg: f64,
    /// Net change in active mass `M_after - M_before` [kg].
    pub delta_active_mass_kg: f64,
    /// Residual `Delta M_active - (M_admitted - M_retired)` [kg].
    pub mass_defect_kg: f64,
    /// Total energy admitted via [`StateTransferOp::AdmitBatch`] [J].
    pub energy_admitted_j: f64,
    /// Total energy retired via [`StateTransferOp::RetireServed`] [J].
    pub energy_retired_j: f64,
    /// Net change in active energy `E_after - E_before` [J].
    pub delta_active_energy_j: f64,
    /// Total external mechanical cutting work `sum(G_c * Delta_A + Q_fric + W_plast)` [J].
    pub cutting_mechanical_work_j: f64,
    /// Total thermal cutting deposit `sum(Q_fric + beta * W_plast)` [J].
    pub cutting_thermal_deposit_j: f64,
    /// Total non-thermal cutting debit `sum(G_c * Delta_A + (1 - beta) * W_plast)` [J].
    pub cutting_nonthermal_debit_j: f64,
    /// Signed energy balance defect `Delta E_active - (E_admitted - E_retired) - W_mech + E_nonthermal` [J].
    pub energy_defect_j: f64,
    /// Total entropy admitted via [`StateTransferOp::AdmitBatch`] [J/K].
    pub entropy_admitted_j_k: f64,
    /// Total entropy retired via [`StateTransferOp::RetireServed`] [J/K].
    pub entropy_retired_j_k: f64,
    /// Net change in active entropy `S_after - S_before` [J/K].
    pub delta_active_entropy_j_k: f64,
    /// Net entropy generated by the transfer `Delta S_active - (S_admitted - S_retired)` [J/K] (`>= 0`).
    pub transfer_entropy_generated_j_k: f64,
    /// Signed per-element molar defects `Delta n_e - (n_admitted - n_retired)` [mol].
    pub elemental_defects_mol: BTreeMap<String, f64>,
    /// Per-[`StateTransferOp::Split`] Atkins cutting-work audit records.
    pub cutting_splits: Vec<CuttingWorkRecord>,
    /// Number of transfer operations audited in this boundary.
    pub op_count: usize,
    /// Domain-separated BLAKE3 digest binding all fields above.
    pub receipt_hash: ContentHash,
}

impl EpochTransferReceipt {
    /// Recompute the domain-separated BLAKE3 digest over all receipt fields.
    #[must_use]
    pub fn compute_hash(&self) -> ContentHash {
        let mut hasher = DomainHasher::new(EPOCH_RECEIPT_DOMAIN);
        hasher.update(&self.epoch_index.to_le_bytes());
        self.origin.hash_into(&mut hasher);
        hasher.update(self.parent_receipt_hash.as_bytes());
        hasher.update(self.pre_state_digest.as_bytes());
        hasher.update(self.post_state_digest.as_bytes());
        hash_f64(&mut hasher, self.mass_admitted_kg);
        hash_f64(&mut hasher, self.mass_retired_kg);
        hash_f64(&mut hasher, self.delta_active_mass_kg);
        hash_f64(&mut hasher, self.mass_defect_kg);
        hash_f64(&mut hasher, self.energy_admitted_j);
        hash_f64(&mut hasher, self.energy_retired_j);
        hash_f64(&mut hasher, self.delta_active_energy_j);
        hash_f64(&mut hasher, self.cutting_mechanical_work_j);
        hash_f64(&mut hasher, self.cutting_thermal_deposit_j);
        hash_f64(&mut hasher, self.cutting_nonthermal_debit_j);
        hash_f64(&mut hasher, self.energy_defect_j);
        hash_f64(&mut hasher, self.entropy_admitted_j_k);
        hash_f64(&mut hasher, self.entropy_retired_j_k);
        hash_f64(&mut hasher, self.delta_active_entropy_j_k);
        hash_f64(&mut hasher, self.transfer_entropy_generated_j_k);
        hasher.update(&(self.elemental_defects_mol.len() as u64).to_le_bytes());
        for (symbol, &defect) in &self.elemental_defects_mol {
            hash_str(&mut hasher, symbol);
            hash_f64(&mut hasher, defect);
        }
        hasher.update(&(self.cutting_splits.len() as u64).to_le_bytes());
        for record in &self.cutting_splits {
            record.hash_into(&mut hasher);
        }
        hasher.update(&(self.op_count as u64).to_le_bytes());
        hasher.finalize()
    }

    /// True if any [`StateTransferOp::Split`] in this boundary operated in the
    /// blunt crushing regime (`tip_radius_m > critical_tip_radius_m`).
    #[must_use]
    pub fn any_blunt_crushing_regime(&self) -> bool {
        self.cutting_splits
            .iter()
            .any(|record| record.blunt_crushing_regime)
    }
}

/// Summary of one static sealed epoch executed during a shift.
#[derive(Debug, Clone, PartialEq)]
pub struct EpochRunSummary {
    /// Zero-based epoch index.
    pub epoch_index: u64,
    /// Epoch label from [`EpochSpec`].
    pub label: String,
    /// Wall-clock origin at epoch seal.
    pub start_origin: EpochOrigin,
    /// Wall-clock origin at epoch exit (equals `start_origin` if unadvanced).
    pub end_origin: EpochOrigin,
    /// Number of active members sealed into this epoch.
    pub active_node_count: usize,
    /// Canonical BLAKE3 digest of active member states at epoch entry.
    pub entry_state_digest: ContentHash,
    /// Canonical BLAKE3 digest of active member states at epoch exit.
    pub exit_state_digest: ContentHash,
}

impl EpochRunSummary {
    fn hash_into(&self, hasher: &mut DomainHasher) {
        hasher.update(&self.epoch_index.to_le_bytes());
        hash_str(hasher, &self.label);
        self.start_origin.hash_into(hasher);
        self.end_origin.hash_into(hasher);
        hasher.update(&(self.active_node_count as u64).to_le_bytes());
        hasher.update(self.entry_state_digest.as_bytes());
        hasher.update(self.exit_state_digest.as_bytes());
    }
}

/// Cumulative Merkle-chained audit ledger across an entire sequence of sealed
/// epochs and open-boundary state transfers.
#[derive(Debug, Clone, PartialEq)]
pub struct EpochLedger {
    /// Executed epoch summaries in chronological order.
    pub epochs: Vec<EpochRunSummary>,
    /// Verified open-boundary transfer receipts in chronological order.
    pub receipts: Vec<EpochTransferReceipt>,
    /// Rolling Merkle chain root committing every epoch summary and transfer receipt.
    pub chain_root: ContentHash,
    /// Current compensated wall-clock origin.
    pub current_origin: EpochOrigin,
    /// Cumulative mass admitted across all boundaries [kg].
    pub total_admitted_mass_kg: f64,
    /// Cumulative mass retired across all boundaries [kg].
    pub total_retired_mass_kg: f64,
    /// Cumulative energy admitted across all boundaries [J].
    pub total_admitted_energy_j: f64,
    /// Cumulative energy retired across all boundaries [J].
    pub total_retired_energy_j: f64,
    /// Cumulative mechanical cutting work across all splits [J].
    pub total_cutting_mechanical_work_j: f64,
    /// Cumulative thermal cutting heat deposited into daughters [J].
    pub total_cutting_thermal_deposit_j: f64,
    /// Cumulative non-thermal surface/plastic cutting debit [J].
    pub total_cutting_nonthermal_debit_j: f64,
    /// Cumulative transfer entropy generated across all boundaries [J/K].
    pub total_transfer_entropy_generated_j_k: f64,
    /// Maximum absolute mass defect observed at any boundary [kg].
    pub max_abs_mass_defect_kg: f64,
    /// Maximum absolute energy defect observed at any boundary [J].
    pub max_abs_energy_defect_j: f64,
    /// Maximum absolute elemental molar defect observed at any boundary [mol].
    pub max_abs_elemental_defect_mol: f64,
    // Internal Neumaier accumulators kept private so totals stay exact.
    admitted_mass_acc: CompensatedSum,
    retired_mass_acc: CompensatedSum,
    admitted_energy_acc: CompensatedSum,
    retired_energy_acc: CompensatedSum,
    cut_mech_acc: CompensatedSum,
    cut_therm_acc: CompensatedSum,
    cut_nontherm_acc: CompensatedSum,
    entropy_gen_acc: CompensatedSum,
}

impl EpochLedger {
    /// Create a fresh empty [`EpochLedger`] rooted at `initial_origin`.
    #[must_use]
    pub fn new(initial_origin: EpochOrigin) -> Self {
        let chain_root = Self::genesis_chain_root(initial_origin);
        Self {
            epochs: Vec::new(),
            receipts: Vec::new(),
            chain_root,
            current_origin: initial_origin,
            total_admitted_mass_kg: 0.0,
            total_retired_mass_kg: 0.0,
            total_admitted_energy_j: 0.0,
            total_retired_energy_j: 0.0,
            total_cutting_mechanical_work_j: 0.0,
            total_cutting_thermal_deposit_j: 0.0,
            total_cutting_nonthermal_debit_j: 0.0,
            total_transfer_entropy_generated_j_k: 0.0,
            max_abs_mass_defect_kg: 0.0,
            max_abs_energy_defect_j: 0.0,
            max_abs_elemental_defect_mol: 0.0,
            admitted_mass_acc: CompensatedSum::default(),
            retired_mass_acc: CompensatedSum::default(),
            admitted_energy_acc: CompensatedSum::default(),
            retired_energy_acc: CompensatedSum::default(),
            cut_mech_acc: CompensatedSum::default(),
            cut_therm_acc: CompensatedSum::default(),
            cut_nontherm_acc: CompensatedSum::default(),
            entropy_gen_acc: CompensatedSum::default(),
        }
    }

    fn genesis_chain_root(origin: EpochOrigin) -> ContentHash {
        let mut hasher = DomainHasher::new(EPOCH_LEDGER_CHAIN_DOMAIN);
        hasher.update(b"genesis");
        origin.hash_into(&mut hasher);
        hasher.finalize()
    }

    fn fold_epoch_root(prev_root: ContentHash, summary: &EpochRunSummary) -> ContentHash {
        let mut hasher = DomainHasher::new(EPOCH_LEDGER_CHAIN_DOMAIN);
        hasher.update(b"epoch");
        hasher.update(prev_root.as_bytes());
        summary.hash_into(&mut hasher);
        hasher.finalize()
    }

    fn fold_receipt_root(prev_root: ContentHash, receipt: &EpochTransferReceipt) -> ContentHash {
        let mut hasher = DomainHasher::new(EPOCH_LEDGER_CHAIN_DOMAIN);
        hasher.update(b"receipt");
        hasher.update(prev_root.as_bytes());
        hasher.update(receipt.receipt_hash.as_bytes());
        hasher.finalize()
    }

    /// Hash of the latest accepted transfer receipt, or `[0; 32]` if none yet.
    #[must_use]
    pub fn latest_receipt_hash(&self) -> ContentHash {
        self.receipts
            .last()
            .map_or(ContentHash([0_u8; 32]), |r| r.receipt_hash)
    }

    fn record_epoch(&mut self, summary: EpochRunSummary) {
        self.current_origin = summary.end_origin;
        self.chain_root = Self::fold_epoch_root(self.chain_root, &summary);
        self.epochs.push(summary);
    }

    fn record_receipt(&mut self, receipt: EpochTransferReceipt) {
        self.admitted_mass_acc.add(receipt.mass_admitted_kg);
        self.retired_mass_acc.add(receipt.mass_retired_kg);
        self.admitted_energy_acc.add(receipt.energy_admitted_j);
        self.retired_energy_acc.add(receipt.energy_retired_j);
        self.cut_mech_acc.add(receipt.cutting_mechanical_work_j);
        self.cut_therm_acc.add(receipt.cutting_thermal_deposit_j);
        self.cut_nontherm_acc
            .add(receipt.cutting_nonthermal_debit_j);
        self.entropy_gen_acc
            .add(receipt.transfer_entropy_generated_j_k);

        self.total_admitted_mass_kg = self.admitted_mass_acc.value();
        self.total_retired_mass_kg = self.retired_mass_acc.value();
        self.total_admitted_energy_j = self.admitted_energy_acc.value();
        self.total_retired_energy_j = self.retired_energy_acc.value();
        self.total_cutting_mechanical_work_j = self.cut_mech_acc.value();
        self.total_cutting_thermal_deposit_j = self.cut_therm_acc.value();
        self.total_cutting_nonthermal_debit_j = self.cut_nontherm_acc.value();
        self.total_transfer_entropy_generated_j_k = self.entropy_gen_acc.value();

        self.max_abs_mass_defect_kg = self
            .max_abs_mass_defect_kg
            .max(receipt.mass_defect_kg.abs());
        self.max_abs_energy_defect_j = self
            .max_abs_energy_defect_j
            .max(receipt.energy_defect_j.abs());
        for &defect in receipt.elemental_defects_mol.values() {
            self.max_abs_elemental_defect_mol = self.max_abs_elemental_defect_mol.max(defect.abs());
        }

        self.chain_root = Self::fold_receipt_root(self.chain_root, &receipt);
        self.receipts.push(receipt);
    }

    /// Independently verify the entire receipt hash chain, parent links,
    /// monotonic origins, and rolling Merkle `chain_root`.
    pub fn verify_chain(&self, initial_origin: EpochOrigin) -> Result<(), EpochError> {
        let mut expected_root = Self::genesis_chain_root(initial_origin);
        let mut expected_parent_receipt = ContentHash([0_u8; 32]);
        let mut prev_origin = initial_origin;

        for (idx, epoch) in self.epochs.iter().enumerate() {
            if epoch.epoch_index != idx as u64 {
                return Err(EpochError::ChainIntegrity {
                    index: idx as u64,
                    detail: format!("expected epoch_index {idx}, found {}", epoch.epoch_index),
                });
            }
            if idx > 0 {
                let Some(prev_receipt) = self.receipts.get(idx - 1) else {
                    return Err(EpochError::ChainIntegrity {
                        index: epoch.epoch_index,
                        detail: "missing preceding transfer receipt for successor epoch".to_owned(),
                    });
                };
                if epoch.start_origin != prev_receipt.origin {
                    return Err(EpochError::ChainIntegrity {
                        index: epoch.epoch_index,
                        detail: "epoch start_origin does not match preceding receipt origin"
                            .to_owned(),
                    });
                }
                if epoch.entry_state_digest != prev_receipt.post_state_digest {
                    return Err(EpochError::ChainIntegrity {
                        index: epoch.epoch_index,
                        detail:
                            "epoch entry_state_digest does not match preceding receipt post_state_digest"
                                .to_owned(),
                    });
                }
            }
            if !epoch
                .start_origin
                .is_monotonically_after_or_equal(&prev_origin)
                || !epoch
                    .end_origin
                    .is_monotonically_after_or_equal(&epoch.start_origin)
            {
                return Err(EpochError::ChainIntegrity {
                    index: epoch.epoch_index,
                    detail: "non-monotonic epoch start/end origins".to_owned(),
                });
            }
            expected_root = Self::fold_epoch_root(expected_root, epoch);
            prev_origin = epoch.end_origin;

            if let Some(receipt) = self.receipts.get(idx) {
                if receipt.epoch_index != idx as u64 {
                    return Err(EpochError::ChainIntegrity {
                        index: idx as u64,
                        detail: format!(
                            "expected receipt epoch_index {idx}, found {}",
                            receipt.epoch_index
                        ),
                    });
                }
                if receipt.parent_receipt_hash != expected_parent_receipt {
                    return Err(EpochError::ChainIntegrity {
                        index: receipt.epoch_index,
                        detail: "parent_receipt_hash mismatch".to_owned(),
                    });
                }
                if receipt.origin != epoch.end_origin {
                    return Err(EpochError::ChainIntegrity {
                        index: receipt.epoch_index,
                        detail: "receipt origin does not match epoch end_origin".to_owned(),
                    });
                }
                if receipt.pre_state_digest != epoch.exit_state_digest {
                    return Err(EpochError::ChainIntegrity {
                        index: receipt.epoch_index,
                        detail: "receipt pre_state_digest does not match epoch exit_state_digest"
                            .to_owned(),
                    });
                }
                let recomputed = receipt.compute_hash();
                if recomputed != receipt.receipt_hash {
                    return Err(EpochError::ChainIntegrity {
                        index: receipt.epoch_index,
                        detail: "receipt_hash does not match canonical field preimage".to_owned(),
                    });
                }
                expected_root = Self::fold_receipt_root(expected_root, receipt);
                expected_parent_receipt = receipt.receipt_hash;
            }
        }
        if self.receipts.len() > self.epochs.len() {
            return Err(EpochError::ChainIntegrity {
                index: self.epochs.len() as u64,
                detail: "more transfer receipts than recorded epochs".to_owned(),
            });
        }
        if expected_root != self.chain_root {
            return Err(EpochError::ChainIntegrity {
                index: self.epochs.len() as u64,
                detail: "rolling chain_root does not match recomputed Merkle fold".to_owned(),
            });
        }
        Ok(())
    }
}

/// Object-safe single-threaded bridge connecting [`EpochOrchestrator`] to any
/// static sealed physics system (for example `fs_system::System`).
///
/// Implementing this trait uses two-phase boundary transfer:
/// 1. `prepare_transfer` computes the candidate new-epoch member snapshots
///    without mutating or destroying the currently sealed epoch.
/// 2. [`EpochOrchestrator`] runs the fail-closed open-boundary conservation
///    gate (`verify_transfer`) and mints an [`EpochTransferReceipt`].
/// 3. Only if all conservation laws pass does the orchestrator invoke
///    `commit_next_epoch` to seal epoch `k + 1` at `origin`.
pub trait EpochSystemBridge {
    /// Seal epoch 0 at `origin` and return the initial exported snapshots of
    /// its active members.
    fn seal_initial_epoch(
        &mut self,
        spec: &EpochSpec,
        origin: EpochOrigin,
    ) -> Result<Vec<MemberStateSnapshot>, EpochError>;

    /// Advance the currently sealed epoch until `trigger` fires, returning the
    /// exact ending compensated wall-clock origin.
    fn advance_epoch(
        &mut self,
        epoch_index: u64,
        trigger: &EpochBoundaryTrigger,
    ) -> Result<EpochOrigin, EpochError>;

    /// Export all active members of the currently sealed epoch (matching
    /// KM6.1a's `System::export_member_words`).
    fn export_active_members(&self) -> Result<Vec<MemberStateSnapshot>, EpochError>;

    /// Compute candidate initial member snapshots for epoch `k + 1` by
    /// applying `ops` to `exported_old`, without committing the new epoch yet.
    fn prepare_transfer(
        &self,
        next_spec: &EpochSpec,
        origin: EpochOrigin,
        ops: &[StateTransferOp],
        exported_old: &[MemberStateSnapshot],
    ) -> Result<Vec<MemberStateSnapshot>, EpochError>;

    /// Commit and seal epoch `k + 1` at `origin` with the verified initial
    /// snapshots and audited [`EpochTransferReceipt`] (matching KM6.1a's
    /// `SystemBuilder::with_epoch_origin`).
    fn commit_next_epoch(
        &mut self,
        next_spec: &EpochSpec,
        origin: EpochOrigin,
        verified_new: &[MemberStateSnapshot],
        receipt: &EpochTransferReceipt,
    ) -> Result<(), EpochError>;
}

/// Check `|defect| <= 128 * f64::EPSILON * scale`, failing closed on NaN/Inf.
fn check_conservation_eq(
    epoch_index: u64,
    scope: &str,
    quantity: ConservationQuantity,
    defect: f64,
    scale: f64,
) -> Result<(), EpochError> {
    let tolerance = CONSERVATION_REL_EPS_FACTOR * f64::EPSILON * scale.max(1.0);
    if !(defect.is_finite() && tolerance.is_finite() && defect.abs() <= tolerance) {
        return Err(EpochError::ConservationViolation {
            epoch_index,
            scope: scope.to_owned(),
            quantity,
            defect,
            tolerance,
        });
    }
    Ok(())
}

/// Check `delta_s >= -128 * f64::EPSILON * scale`, failing closed on NaN/Inf.
fn check_second_law(
    epoch_index: u64,
    scope: &str,
    delta_s: f64,
    scale: f64,
) -> Result<(), EpochError> {
    let tolerance = CONSERVATION_REL_EPS_FACTOR * f64::EPSILON * scale.max(1.0);
    if !(delta_s.is_finite() && tolerance.is_finite() && delta_s >= -tolerance) {
        return Err(EpochError::ConservationViolation {
            epoch_index,
            scope: scope.to_owned(),
            quantity: ConservationQuantity::Entropy,
            defect: delta_s,
            tolerance,
        });
    }
    Ok(())
}

/// Check elemental equality between two maps across their union of symbols.
fn check_elemental_balance(
    epoch_index: u64,
    scope: &str,
    before: &BTreeMap<String, f64>,
    after: &BTreeMap<String, f64>,
) -> Result<(), EpochError> {
    let mut symbols = BTreeSet::new();
    for key in before.keys().chain(after.keys()) {
        symbols.insert(key.as_str());
    }
    for symbol in symbols {
        let old_mol = before.get(symbol).copied().unwrap_or(0.0);
        let new_mol = after.get(symbol).copied().unwrap_or(0.0);
        let defect = new_mol - old_mol;
        let scale = old_mol.abs().max(new_mol.abs());
        check_conservation_eq(
            epoch_index,
            scope,
            ConservationQuantity::Element {
                symbol: symbol.to_owned(),
            },
            defect,
            scale,
        )?;
    }
    Ok(())
}

/// Fail-closed open-boundary conservation verifier for one epoch boundary
/// transition `k -> k + 1`.
///
/// Validates:
/// 1. Every snapshot in `exported_old` and `candidate_new` is finite and valid;
/// 2. Complete bijection: every old node is consumed exactly once and every
///    new node is produced exactly once (no dangling, unknown, or duplicate nodes);
/// 3. Per-operation mass, energy (including Atkins 2004 cutting work partition),
///    elemental, and Second-Law checks;
/// 4. Global open-boundary system-wide mass, energy, per-element, and
///    Second-Law closure to `128 * f64::EPSILON * scale`;
/// 5. Returns a content-addressed [`EpochTransferReceipt`] linked to
///    `parent_receipt_hash`.
#[allow(clippy::too_many_lines)]
pub fn verify_transfer<'a>(
    epoch_index: u64,
    origin: EpochOrigin,
    parent_receipt_hash: ContentHash,
    ops: &'a [StateTransferOp],
    exported_old: &[MemberStateSnapshot],
    candidate_new: &[MemberStateSnapshot],
) -> Result<EpochTransferReceipt, EpochError> {
    let origin = EpochOrigin::new(origin.time_s_hi, origin.time_s_lo, origin.steps)?;

    // 1. Validate and index exported_old & candidate_new snapshots.
    let mut old_map: BTreeMap<&str, &MemberStateSnapshot> = BTreeMap::new();
    for snap in exported_old {
        snap.validate("exported_old")?;
        if old_map.insert(snap.node_id.as_str(), snap).is_some() {
            return Err(EpochError::DuplicateOldNode {
                node_id: snap.node_id.clone(),
            });
        }
    }
    let mut new_map: BTreeMap<&str, &MemberStateSnapshot> = BTreeMap::new();
    for snap in candidate_new {
        snap.validate("candidate_new")?;
        if new_map.insert(snap.node_id.as_str(), snap).is_some() {
            return Err(EpochError::UnexpectedNewNode {
                node_id: snap.node_id.clone(),
            });
        }
    }

    // 2. Enforce exact node consumption/production bijection and audit each op.
    let mut consumed_old: BTreeSet<&str> = BTreeSet::new();
    let mut declared_new_names: BTreeSet<&'a str> = BTreeSet::new();

    let mut mass_admitted = CompensatedSum::default();
    let mut mass_retired = CompensatedSum::default();
    let mut energy_admitted = CompensatedSum::default();
    let mut energy_retired = CompensatedSum::default();
    let mut entropy_admitted = CompensatedSum::default();
    let mut entropy_retired = CompensatedSum::default();
    let mut cut_mech_total = CompensatedSum::default();
    let mut cut_therm_total = CompensatedSum::default();
    let mut cut_nontherm_total = CompensatedSum::default();
    let mut elements_admitted: BTreeMap<String, CompensatedSum> = BTreeMap::new();
    let mut elements_retired: BTreeMap<String, CompensatedSum> = BTreeMap::new();
    let mut cutting_splits = Vec::new();

    let mut claim_old = |node_id: &str| -> Result<&MemberStateSnapshot, EpochError> {
        let Some(&snap) = old_map.get(node_id) else {
            return Err(EpochError::UnknownOldNode {
                node_id: node_id.to_owned(),
            });
        };
        if !consumed_old.insert(snap.node_id.as_str()) {
            return Err(EpochError::DuplicateOldNode {
                node_id: node_id.to_owned(),
            });
        }
        Ok(snap)
    };

    let mut claim_new = |node_id: &'a str| -> Result<&MemberStateSnapshot, EpochError> {
        if node_id.is_empty() || node_id.trim() != node_id {
            return Err(EpochError::InvalidInput {
                field: "transfer_op.new_node",
                detail: format!("invalid new node identifier `{node_id}`"),
            });
        }
        if !declared_new_names.insert(node_id) {
            return Err(EpochError::DuplicateNewNode {
                node_id: node_id.to_owned(),
            });
        }
        let Some(&snap) = new_map.get(node_id) else {
            return Err(EpochError::MissingNewNode {
                node_id: node_id.to_owned(),
            });
        };
        Ok(snap)
    };

    for (op_idx, op) in ops.iter().enumerate() {
        match op {
            StateTransferOp::CarryForward { old_node, new_node } => {
                let old_snap = claim_old(old_node)?;
                let new_snap = claim_new(new_node.as_str())?;
                let scope = format!("op[{op_idx}]:CarryForward({old_node}->{new_node})");
                check_conservation_eq(
                    epoch_index,
                    &scope,
                    ConservationQuantity::Mass,
                    new_snap.mass_kg - old_snap.mass_kg,
                    old_snap.mass_kg.abs().max(new_snap.mass_kg.abs()),
                )?;
                check_conservation_eq(
                    epoch_index,
                    &scope,
                    ConservationQuantity::Energy,
                    new_snap.energy_j - old_snap.energy_j,
                    old_snap.energy_j.abs().max(new_snap.energy_j.abs()),
                )?;
                check_elemental_balance(
                    epoch_index,
                    &scope,
                    &old_snap.elements_mol,
                    &new_snap.elements_mol,
                )?;
                check_second_law(
                    epoch_index,
                    &scope,
                    new_snap.entropy_j_k - old_snap.entropy_j_k,
                    old_snap.entropy_j_k.abs().max(new_snap.entropy_j_k.abs()),
                )?;
            }
            StateTransferOp::Relocate {
                old_node,
                new_node,
                from_station,
                to_station,
            } => {
                if from_station.is_empty() || to_station.is_empty() {
                    return Err(EpochError::InvalidInput {
                        field: "Relocate.station",
                        detail: "from_station and to_station must be non-empty".to_owned(),
                    });
                }
                let old_snap = claim_old(old_node)?;
                let new_snap = claim_new(new_node.as_str())?;
                let scope = format!(
                    "op[{op_idx}]:Relocate({old_node}@{from_station}->{new_node}@{to_station})"
                );
                check_conservation_eq(
                    epoch_index,
                    &scope,
                    ConservationQuantity::Mass,
                    new_snap.mass_kg - old_snap.mass_kg,
                    old_snap.mass_kg.abs().max(new_snap.mass_kg.abs()),
                )?;
                check_conservation_eq(
                    epoch_index,
                    &scope,
                    ConservationQuantity::Energy,
                    new_snap.energy_j - old_snap.energy_j,
                    old_snap.energy_j.abs().max(new_snap.energy_j.abs()),
                )?;
                check_elemental_balance(
                    epoch_index,
                    &scope,
                    &old_snap.elements_mol,
                    &new_snap.elements_mol,
                )?;
                check_second_law(
                    epoch_index,
                    &scope,
                    new_snap.entropy_j_k - old_snap.entropy_j_k,
                    old_snap.entropy_j_k.abs().max(new_snap.entropy_j_k.abs()),
                )?;
            }
            StateTransferOp::Split {
                parent_node,
                children,
                fracture_work_j,
                friction_heat_j,
                plastic_work_j,
                plastic_thermal_fraction_beta,
                tip_radius_m,
                critical_tip_radius_m,
            } => {
                if children.len() < 2 {
                    return Err(EpochError::InvalidInput {
                        field: "Split.children",
                        detail: format!(
                            "Split of `{parent_node}` requires at least 2 children, got {}",
                            children.len()
                        ),
                    });
                }
                if !(*fracture_work_j >= 0.0 && fracture_work_j.is_finite())
                    || !(*friction_heat_j >= 0.0 && friction_heat_j.is_finite())
                    || !(*plastic_work_j >= 0.0 && plastic_work_j.is_finite())
                {
                    return Err(EpochError::InvalidInput {
                        field: "Split.work",
                        detail: "fracture_work_j, friction_heat_j, and plastic_work_j must be finite >= 0".to_owned(),
                    });
                }
                if !(0.0..=1.0).contains(plastic_thermal_fraction_beta) {
                    return Err(EpochError::InvalidInput {
                        field: "Split.plastic_thermal_fraction_beta",
                        detail: format!(
                            "beta must be finite in [0, 1], got {plastic_thermal_fraction_beta}"
                        ),
                    });
                }
                if !(*tip_radius_m >= 0.0 && tip_radius_m.is_finite())
                    || !(*critical_tip_radius_m > 0.0 && critical_tip_radius_m.is_finite())
                {
                    return Err(EpochError::InvalidInput {
                        field: "Split.tip_radius",
                        detail:
                            "tip_radius_m must be finite >= 0 and critical_tip_radius_m finite > 0"
                                .to_owned(),
                    });
                }

                let parent = claim_old(parent_node)?;
                let mut frac_sum = CompensatedSum::default();
                let mut area_sum = CompensatedSum::default();
                let mut child_mass = CompensatedSum::default();
                let mut child_energy = CompensatedSum::default();
                let mut child_entropy = CompensatedSum::default();
                let mut child_elements: BTreeMap<String, CompensatedSum> = BTreeMap::new();
                let mut child_names = Vec::with_capacity(children.len());
                let mut energy_scale = parent.energy_j.abs();
                let mut entropy_scale = parent.entropy_j_k.abs();

                for piece in children {
                    if !(piece.mass_fraction.is_finite()
                        && piece.mass_fraction > 0.0
                        && piece.mass_fraction <= 1.0)
                    {
                        return Err(EpochError::InvalidInput {
                            field: "SplitPiece.mass_fraction",
                            detail: format!(
                                "child `{}` mass_fraction must be in (0, 1], got {}",
                                piece.child_node, piece.mass_fraction
                            ),
                        });
                    }
                    if !(piece.new_surface_area_m2.is_finite() && piece.new_surface_area_m2 >= 0.0)
                    {
                        return Err(EpochError::InvalidInput {
                            field: "SplitPiece.new_surface_area_m2",
                            detail: format!(
                                "child `{}` new_surface_area_m2 must be finite >= 0, got {}",
                                piece.child_node, piece.new_surface_area_m2
                            ),
                        });
                    }
                    let child = claim_new(piece.child_node.as_str())?;
                    frac_sum.add(piece.mass_fraction);
                    area_sum.add(piece.new_surface_area_m2);
                    child_mass.add(child.mass_kg);
                    child_energy.add(child.energy_j);
                    child_entropy.add(child.entropy_j_k);
                    energy_scale = energy_scale.max(child.energy_j.abs());
                    entropy_scale = entropy_scale.max(child.entropy_j_k.abs());
                    for (sym, &mol) in &child.elements_mol {
                        child_elements.entry(sym.clone()).or_default().add(mol);
                    }
                    child_names.push(piece.child_node.clone());
                }

                let frac_defect = frac_sum.value() - 1.0;
                if !(frac_defect.is_finite()
                    && frac_defect.abs() <= CONSERVATION_REL_EPS_FACTOR * f64::EPSILON)
                {
                    return Err(EpochError::InvalidInput {
                        field: "Split.children.mass_fraction",
                        detail: format!(
                            "mass fractions of `{parent_node}` sum to {}, expected 1.0",
                            frac_sum.value()
                        ),
                    });
                }

                // Atkins (2004) cutting work partition (Round-2 Physics #8).
                let total_mechanical_work_j = *fracture_work_j + *friction_heat_j + *plastic_work_j;
                let thermal_enthalpy_deposit_j =
                    *friction_heat_j + (*plastic_thermal_fraction_beta) * (*plastic_work_j);
                let nonthermal_energy_debit_j =
                    *fracture_work_j + (1.0 - *plastic_thermal_fraction_beta) * (*plastic_work_j);
                if !(total_mechanical_work_j.is_finite()
                    && thermal_enthalpy_deposit_j.is_finite()
                    && nonthermal_energy_debit_j.is_finite())
                {
                    return Err(EpochError::InvalidInput {
                        field: "Split.work",
                        detail: "Atkins cutting work partition overflowed f64".to_owned(),
                    });
                }

                let scope = format!("op[{op_idx}]:Split({parent_node})");
                check_conservation_eq(
                    epoch_index,
                    &scope,
                    ConservationQuantity::Mass,
                    child_mass.value() - parent.mass_kg,
                    parent.mass_kg.abs().max(child_mass.value().abs()),
                )?;

                // Energy balance:
                // Delta E_daughters - W_mech + E_nonthermal == 0
                // (equivalently sum(E_children) - E_parent - Q_thermal == 0).
                let e_defect = (child_energy.value() - parent.energy_j) - total_mechanical_work_j
                    + nonthermal_energy_debit_j;
                let e_scale = energy_scale
                    .max(total_mechanical_work_j.abs())
                    .max(nonthermal_energy_debit_j.abs())
                    .max(child_energy.value().abs());
                check_conservation_eq(
                    epoch_index,
                    &scope,
                    ConservationQuantity::Energy,
                    e_defect,
                    e_scale,
                )?;

                let child_elem_map: BTreeMap<String, f64> = child_elements
                    .into_iter()
                    .map(|(k, v)| (k, v.value()))
                    .collect();
                check_elemental_balance(
                    epoch_index,
                    &scope,
                    &parent.elements_mol,
                    &child_elem_map,
                )?;

                check_second_law(
                    epoch_index,
                    &scope,
                    child_entropy.value() - parent.entropy_j_k,
                    entropy_scale.max(child_entropy.value().abs()),
                )?;

                cut_mech_total.add(total_mechanical_work_j);
                cut_therm_total.add(thermal_enthalpy_deposit_j);
                cut_nontherm_total.add(nonthermal_energy_debit_j);
                cutting_splits.push(CuttingWorkRecord {
                    parent_node: parent_node.clone(),
                    child_nodes: child_names,
                    total_new_surface_area_m2: area_sum.value(),
                    fracture_work_j: *fracture_work_j,
                    friction_heat_j: *friction_heat_j,
                    plastic_work_j: *plastic_work_j,
                    plastic_thermal_fraction_beta: *plastic_thermal_fraction_beta,
                    total_mechanical_work_j,
                    thermal_enthalpy_deposit_j,
                    nonthermal_energy_debit_j,
                    tip_radius_m: *tip_radius_m,
                    critical_tip_radius_m: *critical_tip_radius_m,
                    blunt_crushing_regime: *tip_radius_m > *critical_tip_radius_m,
                });
            }
            StateTransferOp::Merge {
                source_nodes,
                target_node,
            } => {
                if source_nodes.len() < 2 {
                    return Err(EpochError::InvalidInput {
                        field: "Merge.source_nodes",
                        detail: format!(
                            "Merge into `{target_node}` requires at least 2 sources, got {}",
                            source_nodes.len()
                        ),
                    });
                }
                let mut src_mass = CompensatedSum::default();
                let mut src_energy = CompensatedSum::default();
                let mut src_entropy = CompensatedSum::default();
                let mut src_elements: BTreeMap<String, CompensatedSum> = BTreeMap::new();
                let mut e_scale = 0.0_f64;
                let mut s_scale = 0.0_f64;

                for src_id in source_nodes {
                    let src = claim_old(src_id)?;
                    src_mass.add(src.mass_kg);
                    src_energy.add(src.energy_j);
                    src_entropy.add(src.entropy_j_k);
                    e_scale = e_scale.max(src.energy_j.abs());
                    s_scale = s_scale.max(src.entropy_j_k.abs());
                    for (sym, &mol) in &src.elements_mol {
                        src_elements.entry(sym.clone()).or_default().add(mol);
                    }
                }
                let target = claim_new(target_node.as_str())?;
                let scope = format!("op[{op_idx}]:Merge(->{target_node})");
                check_conservation_eq(
                    epoch_index,
                    &scope,
                    ConservationQuantity::Mass,
                    target.mass_kg - src_mass.value(),
                    src_mass.value().abs().max(target.mass_kg.abs()),
                )?;
                check_conservation_eq(
                    epoch_index,
                    &scope,
                    ConservationQuantity::Energy,
                    target.energy_j - src_energy.value(),
                    e_scale
                        .max(src_energy.value().abs())
                        .max(target.energy_j.abs()),
                )?;
                let src_elem_map: BTreeMap<String, f64> = src_elements
                    .into_iter()
                    .map(|(k, v)| (k, v.value()))
                    .collect();
                check_elemental_balance(epoch_index, &scope, &src_elem_map, &target.elements_mol)?;
                check_second_law(
                    epoch_index,
                    &scope,
                    target.entropy_j_k - src_entropy.value(),
                    s_scale
                        .max(src_entropy.value().abs())
                        .max(target.entropy_j_k.abs()),
                )?;
            }
            StateTransferOp::AdmitBatch {
                new_node,
                initial_mass_kg,
                initial_energy_j,
                initial_entropy_j_k,
                initial_elements,
            } => {
                if !(*initial_mass_kg >= 0.0 && initial_mass_kg.is_finite())
                    || !initial_energy_j.is_finite()
                    || !initial_entropy_j_k.is_finite()
                {
                    return Err(EpochError::InvalidInput {
                        field: "AdmitBatch",
                        detail: format!("invalid admitted state metrics for `{new_node}`"),
                    });
                }
                validate_element_map(initial_elements, "AdmitBatch.initial_elements", new_node)?;
                let admitted = claim_new(new_node.as_str())?;
                let scope = format!("op[{op_idx}]:AdmitBatch({new_node})");
                check_conservation_eq(
                    epoch_index,
                    &scope,
                    ConservationQuantity::Mass,
                    admitted.mass_kg - *initial_mass_kg,
                    admitted.mass_kg.abs().max(initial_mass_kg.abs()),
                )?;
                check_conservation_eq(
                    epoch_index,
                    &scope,
                    ConservationQuantity::Energy,
                    admitted.energy_j - *initial_energy_j,
                    admitted.energy_j.abs().max(initial_energy_j.abs()),
                )?;
                check_elemental_balance(
                    epoch_index,
                    &scope,
                    initial_elements,
                    &admitted.elements_mol,
                )?;
                check_conservation_eq(
                    epoch_index,
                    &scope,
                    ConservationQuantity::Entropy,
                    admitted.entropy_j_k - *initial_entropy_j_k,
                    admitted.entropy_j_k.abs().max(initial_entropy_j_k.abs()),
                )?;

                mass_admitted.add(*initial_mass_kg);
                energy_admitted.add(*initial_energy_j);
                entropy_admitted.add(*initial_entropy_j_k);
                for (sym, &mol) in initial_elements {
                    elements_admitted.entry(sym.clone()).or_default().add(mol);
                }
            }
            StateTransferOp::RetireServed {
                old_node,
                retired_mass_kg,
                retired_energy_j,
                retired_entropy_j_k,
                retired_elements,
            } => {
                if !(*retired_mass_kg >= 0.0 && retired_mass_kg.is_finite())
                    || !retired_energy_j.is_finite()
                    || !retired_entropy_j_k.is_finite()
                {
                    return Err(EpochError::InvalidInput {
                        field: "RetireServed",
                        detail: format!("invalid retired state metrics for `{old_node}`"),
                    });
                }
                validate_element_map(retired_elements, "RetireServed.retired_elements", old_node)?;
                let exiting = claim_old(old_node)?;
                let scope = format!("op[{op_idx}]:RetireServed({old_node})");
                check_conservation_eq(
                    epoch_index,
                    &scope,
                    ConservationQuantity::Mass,
                    *retired_mass_kg - exiting.mass_kg,
                    exiting.mass_kg.abs().max(retired_mass_kg.abs()),
                )?;
                check_conservation_eq(
                    epoch_index,
                    &scope,
                    ConservationQuantity::Energy,
                    *retired_energy_j - exiting.energy_j,
                    exiting.energy_j.abs().max(retired_energy_j.abs()),
                )?;
                check_elemental_balance(
                    epoch_index,
                    &scope,
                    &exiting.elements_mol,
                    retired_elements,
                )?;
                check_conservation_eq(
                    epoch_index,
                    &scope,
                    ConservationQuantity::Entropy,
                    *retired_entropy_j_k - exiting.entropy_j_k,
                    exiting.entropy_j_k.abs().max(retired_entropy_j_k.abs()),
                )?;

                mass_retired.add(*retired_mass_kg);
                energy_retired.add(*retired_energy_j);
                entropy_retired.add(*retired_entropy_j_k);
                for (sym, &mol) in retired_elements {
                    elements_retired.entry(sym.clone()).or_default().add(mol);
                }
            }
        }
    }

    // 3. Verify no dangling old nodes or undeclared new nodes remain.
    for &node_id in old_map.keys() {
        if !consumed_old.contains(node_id) {
            return Err(EpochError::DanglingOldNode {
                node_id: node_id.to_owned(),
            });
        }
    }
    for &node_id in new_map.keys() {
        if !declared_new_names.contains(node_id) {
            return Err(EpochError::UnexpectedNewNode {
                node_id: node_id.to_owned(),
            });
        }
    }

    // 4. Global open-boundary conservation gate across the entire epoch boundary.
    let mut m_before = CompensatedSum::default();
    let mut e_before = CompensatedSum::default();
    let mut s_before = CompensatedSum::default();
    let mut elem_before: BTreeMap<String, CompensatedSum> = BTreeMap::new();
    let mut m_scale = 0.0_f64;
    let mut e_scale = 0.0_f64;
    let mut s_scale = 0.0_f64;

    for snap in old_map.values() {
        m_before.add(snap.mass_kg);
        e_before.add(snap.energy_j);
        s_before.add(snap.entropy_j_k);
        m_scale = m_scale.max(snap.mass_kg.abs());
        e_scale = e_scale.max(snap.energy_j.abs());
        s_scale = s_scale.max(snap.entropy_j_k.abs());
        for (sym, &mol) in &snap.elements_mol {
            elem_before.entry(sym.clone()).or_default().add(mol);
        }
    }

    let mut m_after = CompensatedSum::default();
    let mut e_after = CompensatedSum::default();
    let mut s_after = CompensatedSum::default();
    let mut elem_after: BTreeMap<String, CompensatedSum> = BTreeMap::new();

    for snap in new_map.values() {
        m_after.add(snap.mass_kg);
        e_after.add(snap.energy_j);
        s_after.add(snap.entropy_j_k);
        m_scale = m_scale.max(snap.mass_kg.abs());
        e_scale = e_scale.max(snap.energy_j.abs());
        s_scale = s_scale.max(snap.entropy_j_k.abs());
        for (sym, &mol) in &snap.elements_mol {
            elem_after.entry(sym.clone()).or_default().add(mol);
        }
    }

    let delta_active_mass_kg = m_after.value() - m_before.value();
    let mass_admitted_kg = mass_admitted.value();
    let mass_retired_kg = mass_retired.value();
    let mass_defect_kg = delta_active_mass_kg - (mass_admitted_kg - mass_retired_kg);
    m_scale = m_scale
        .max(m_before.value().abs())
        .max(m_after.value().abs())
        .max(mass_admitted_kg.abs())
        .max(mass_retired_kg.abs());
    check_conservation_eq(
        epoch_index,
        "global",
        ConservationQuantity::Mass,
        mass_defect_kg,
        m_scale,
    )?;

    let delta_active_energy_j = e_after.value() - e_before.value();
    let energy_admitted_j = energy_admitted.value();
    let energy_retired_j = energy_retired.value();
    let cutting_mechanical_work_j = cut_mech_total.value();
    let cutting_thermal_deposit_j = cut_therm_total.value();
    let cutting_nonthermal_debit_j = cut_nontherm_total.value();
    let energy_defect_j =
        delta_active_energy_j - (energy_admitted_j - energy_retired_j) - cutting_mechanical_work_j
            + cutting_nonthermal_debit_j;
    e_scale = e_scale
        .max(e_before.value().abs())
        .max(e_after.value().abs())
        .max(energy_admitted_j.abs())
        .max(energy_retired_j.abs())
        .max(cutting_mechanical_work_j.abs())
        .max(cutting_nonthermal_debit_j.abs());
    check_conservation_eq(
        epoch_index,
        "global",
        ConservationQuantity::Energy,
        energy_defect_j,
        e_scale,
    )?;

    let mut all_elements = BTreeSet::new();
    for key in elem_before
        .keys()
        .chain(elem_after.keys())
        .chain(elements_admitted.keys())
        .chain(elements_retired.keys())
    {
        all_elements.insert(key.clone());
    }
    let mut elemental_defects_mol = BTreeMap::new();
    for symbol in all_elements {
        let before_v = elem_before
            .get(&symbol)
            .copied()
            .unwrap_or_default()
            .value();
        let after_v = elem_after.get(&symbol).copied().unwrap_or_default().value();
        let adm_v = elements_admitted
            .get(&symbol)
            .copied()
            .unwrap_or_default()
            .value();
        let ret_v = elements_retired
            .get(&symbol)
            .copied()
            .unwrap_or_default()
            .value();
        let defect = (after_v - before_v) - (adm_v - ret_v);
        let scale = before_v
            .abs()
            .max(after_v.abs())
            .max(adm_v.abs())
            .max(ret_v.abs());
        check_conservation_eq(
            epoch_index,
            "global",
            ConservationQuantity::Element {
                symbol: symbol.clone(),
            },
            defect,
            scale,
        )?;
        elemental_defects_mol.insert(symbol, defect);
    }

    let delta_active_entropy_j_k = s_after.value() - s_before.value();
    let entropy_admitted_j_k = entropy_admitted.value();
    let entropy_retired_j_k = entropy_retired.value();
    let transfer_entropy_generated_j_k =
        delta_active_entropy_j_k - (entropy_admitted_j_k - entropy_retired_j_k);
    s_scale = s_scale
        .max(s_before.value().abs())
        .max(s_after.value().abs())
        .max(entropy_admitted_j_k.abs())
        .max(entropy_retired_j_k.abs());
    check_second_law(
        epoch_index,
        "global",
        transfer_entropy_generated_j_k,
        s_scale,
    )?;

    let pre_state_digest = snapshots_digest(exported_old);
    let post_state_digest = snapshots_digest(candidate_new);

    let mut receipt = EpochTransferReceipt {
        epoch_index,
        origin,
        parent_receipt_hash,
        pre_state_digest,
        post_state_digest,
        mass_admitted_kg,
        mass_retired_kg,
        delta_active_mass_kg,
        mass_defect_kg,
        energy_admitted_j,
        energy_retired_j,
        delta_active_energy_j,
        cutting_mechanical_work_j,
        cutting_thermal_deposit_j,
        cutting_nonthermal_debit_j,
        energy_defect_j,
        entropy_admitted_j_k,
        entropy_retired_j_k,
        delta_active_entropy_j_k,
        transfer_entropy_generated_j_k,
        elemental_defects_mol,
        cutting_splits,
        op_count: ops.len(),
        receipt_hash: ContentHash([0_u8; 32]),
    };
    receipt.receipt_hash = receipt.compute_hash();
    Ok(receipt)
}

/// Single-threaded L6 orchestrator chaining static sealed physics epochs
/// across conservative open-boundary state transfers.
///
/// Explicitly `!Send + !Sync` (Round-2 TRAP 2.2) so it always executes outside
/// [`crate::Governor`]'s `Send + Sync` mutex state.
pub struct EpochOrchestrator<B: EpochSystemBridge> {
    bridge: B,
    ledger: EpochLedger,
    active_epoch_index: u64,
    active_epoch_label: String,
    active_epoch_start: EpochOrigin,
    active_entry_digest: ContentHash,
    active_node_count: usize,
    initialized: bool,
    finished: bool,
    /// Enforces `!Send + !Sync` per Round-2 TRAP 2.2.
    _not_send_sync: PhantomData<Rc<()>>,
}

impl<B: EpochSystemBridge> EpochOrchestrator<B> {
    /// Create a new unstarted orchestrator around `bridge`, rooted at
    /// `initial_origin`.
    pub fn new(bridge: B, initial_origin: EpochOrigin) -> Result<Self, EpochError> {
        let _ = EpochOrigin::new(
            initial_origin.time_s_hi,
            initial_origin.time_s_lo,
            initial_origin.steps,
        )?;
        Ok(Self {
            bridge,
            ledger: EpochLedger::new(initial_origin),
            active_epoch_index: 0,
            active_epoch_label: String::new(),
            active_epoch_start: initial_origin,
            active_entry_digest: ContentHash([0_u8; 32]),
            active_node_count: 0,
            initialized: false,
            finished: false,
            _not_send_sync: PhantomData,
        })
    }

    /// Borrow the underlying single-threaded epoch bridge.
    #[must_use]
    pub fn bridge(&self) -> &B {
        &self.bridge
    }

    /// Borrow the accumulated Merkle-chained [`EpochLedger`].
    #[must_use]
    pub fn ledger(&self) -> &EpochLedger {
        &self.ledger
    }

    /// Current zero-based active epoch index.
    #[must_use]
    pub fn active_epoch_index(&self) -> u64 {
        self.active_epoch_index
    }

    /// Seal epoch 0 on the bridge and record its genesis entry digest.
    pub fn start_initial_epoch(
        &mut self,
        spec: &EpochSpec,
        origin: EpochOrigin,
    ) -> Result<ContentHash, EpochError> {
        if self.initialized {
            return Err(EpochError::InvalidInput {
                field: "orchestrator.initialized",
                detail: "initial epoch was already started".to_owned(),
            });
        }
        let validated_origin = EpochOrigin::new(origin.time_s_hi, origin.time_s_lo, origin.steps)?;
        if spec.label.is_empty() {
            return Err(EpochError::InvalidInput {
                field: "initial_epoch.label",
                detail: "epoch label must be non-empty".to_owned(),
            });
        }
        let initial_snapshots = self.bridge.seal_initial_epoch(spec, validated_origin)?;
        let mut seen = BTreeSet::new();
        for snap in &initial_snapshots {
            snap.validate("initial_epoch")?;
            if !seen.insert(snap.node_id.as_str()) {
                return Err(EpochError::UnexpectedNewNode {
                    node_id: snap.node_id.clone(),
                });
            }
        }
        let entry_digest = snapshots_digest(&initial_snapshots);
        self.ledger = EpochLedger::new(validated_origin);
        self.active_epoch_index = 0;
        self.active_epoch_label = spec.label.clone();
        self.active_epoch_start = validated_origin;
        self.active_entry_digest = entry_digest;
        self.active_node_count = initial_snapshots.len();
        self.initialized = true;
        Ok(entry_digest)
    }

    /// Advance the current epoch until `transition.trigger` fires, audit the
    /// open-boundary transfer `transition.ops`, commit epoch `k + 1` only if
    /// every conservation gate passes, and return the audited receipt.
    ///
    /// Fail-closed: if `verify_transfer` refuses, `commit_next_epoch` is NEVER
    /// called and `self.ledger` is unchanged.
    pub fn execute_transition(
        &mut self,
        transition: &EpochTransition,
    ) -> Result<EpochTransferReceipt, EpochError> {
        if !self.initialized || self.finished {
            return Err(EpochError::InvalidInput {
                field: "orchestrator.state",
                detail:
                    "orchestrator must be initialized and not finished before execute_transition"
                        .to_owned(),
            });
        }
        transition.trigger.validate()?;
        if transition.next_epoch.label.is_empty() {
            return Err(EpochError::InvalidInput {
                field: "transition.next_epoch.label",
                detail: "next epoch label must be non-empty".to_owned(),
            });
        }

        let end_origin = self
            .bridge
            .advance_epoch(self.active_epoch_index, &transition.trigger)?;
        let end_origin =
            EpochOrigin::new(end_origin.time_s_hi, end_origin.time_s_lo, end_origin.steps)?;
        if !end_origin.is_monotonically_after_or_equal(&self.active_epoch_start) {
            return Err(EpochError::NonMonotonicOrigin {
                previous: self.active_epoch_start,
                attempted: end_origin,
            });
        }

        let exported_old = self.bridge.export_active_members()?;
        let candidate_new = self.bridge.prepare_transfer(
            &transition.next_epoch,
            end_origin,
            &transition.ops,
            &exported_old,
        )?;

        let parent_hash = self.ledger.latest_receipt_hash();
        let receipt = verify_transfer(
            self.active_epoch_index,
            end_origin,
            parent_hash,
            &transition.ops,
            &exported_old,
            &candidate_new,
        )?;

        // Conservation passed: commit next sealed epoch before updating ledger.
        self.bridge.commit_next_epoch(
            &transition.next_epoch,
            end_origin,
            &candidate_new,
            &receipt,
        )?;

        let summary = EpochRunSummary {
            epoch_index: self.active_epoch_index,
            label: self.active_epoch_label.clone(),
            start_origin: self.active_epoch_start,
            end_origin,
            active_node_count: self.active_node_count,
            entry_state_digest: self.active_entry_digest,
            exit_state_digest: receipt.pre_state_digest,
        };
        self.ledger.record_epoch(summary);
        self.ledger.record_receipt(receipt.clone());

        self.active_epoch_index += 1;
        self.active_epoch_label = transition.next_epoch.label.clone();
        self.active_epoch_start = end_origin;
        self.active_entry_digest = receipt.post_state_digest;
        self.active_node_count = candidate_new.len();
        Ok(receipt)
    }

    /// Advance and record the terminal epoch without performing another
    /// topological transition.
    pub fn finish_final_epoch(
        &mut self,
        trigger: Option<&EpochBoundaryTrigger>,
    ) -> Result<EpochRunSummary, EpochError> {
        if !self.initialized || self.finished {
            return Err(EpochError::InvalidInput {
                field: "orchestrator.state",
                detail: "orchestrator must be initialized and not already finished".to_owned(),
            });
        }
        let end_origin = if let Some(trig) = trigger {
            trig.validate()?;
            let reached = self.bridge.advance_epoch(self.active_epoch_index, trig)?;
            let reached = EpochOrigin::new(reached.time_s_hi, reached.time_s_lo, reached.steps)?;
            if !reached.is_monotonically_after_or_equal(&self.active_epoch_start) {
                return Err(EpochError::NonMonotonicOrigin {
                    previous: self.active_epoch_start,
                    attempted: reached,
                });
            }
            reached
        } else {
            self.active_epoch_start
        };
        let exported = self.bridge.export_active_members()?;
        for snap in &exported {
            snap.validate("final_epoch_exit")?;
        }
        let exit_digest = snapshots_digest(&exported);
        let summary = EpochRunSummary {
            epoch_index: self.active_epoch_index,
            label: self.active_epoch_label.clone(),
            start_origin: self.active_epoch_start,
            end_origin,
            active_node_count: self.active_node_count,
            entry_state_digest: self.active_entry_digest,
            exit_state_digest: exit_digest,
        };
        self.ledger.record_epoch(summary.clone());
        self.finished = true;
        Ok(summary)
    }

    /// Execute a complete declarative [`EpochPlan`] end-to-end and return the
    /// verified [`EpochLedger`].
    pub fn run_plan(&mut self, plan: &EpochPlan) -> Result<&EpochLedger, EpochError> {
        self.start_initial_epoch(&plan.initial_epoch, plan.initial_origin)?;
        for transition in &plan.transitions {
            self.execute_transition(transition)?;
        }
        self.finish_final_epoch(plan.final_trigger.as_ref())?;
        self.ledger.verify_chain(plan.initial_origin)?;
        Ok(&self.ledger)
    }
}
