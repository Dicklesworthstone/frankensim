//! Energy-budgeted on-the-fly dynamic impact fracture with open concave
//! remainders, cut-surface-only Voronoi crater excavation, and exact
//! linear/angular-momentum-projected First-Law separation recoil.
//!
//! Layer: L3 (`fs-solid`, strictly decoupled from `fs-mbd` per Operating Rule 1).
//! Cross-owner composition with `fs-mbd::assembly::{RigidAssembly, ejection}`
//! lives in `fs-system::lowering::owners::impact_fracture`.
//!
//! # Physics & Evidence Boundary
//! - **Material parameters** come strictly from an explicit
//!   [`ImpactMaterialCard`] composing read-only
//!   [`fs_material::brittle::BrittleCrackBandParameters`] with cited `fs-matdb`
//!   density and explicit crush energy density `u_crush` — never inferred from
//!   material names or hardcoded `240 Hz` step durations.
//! - **Crater radius & brittle fragmentation** carry explicit
//!   [`Color::Estimated`] authority (dual-mechanism surface-toughness vs.
//!   hemispherical volumetric crush scaling).
//! - **Discrete conservation invariants** — volume conservation (`< 1e-5` rel),
//!   exact mass conservation, linear momentum (`< 1e-10` rel), angular momentum
//!   including full intrinsic + orbital inertia (`< 1e-10` rel), and First-Law
//!   energy closure `W_inelastic == G_c * A_new + W_crush + E_kin_sep + Q_thermal`
//!   (`< 1e-10` rel) — are verified fail-closed before publishing any split.

#![deny(unsafe_code)]
#![warn(missing_docs)]

use core::f64::consts::PI;
use core::fmt;
use core::ops::ControlFlow;
use std::collections::BTreeMap;

use fs_blake3::{ContentHash, DomainHasher};
use fs_evidence::{Color, NumericalKind};
use fs_exec::{Cancelled, Cx, PoolConfig, TileKernel, TilePlan, TilePool};
use fs_geom::{Point3, Vec3 as GeomVec3};
use fs_matdb::{MaterialCard, PropertyUsageReceipt, QueryPoint, SelectionPolicy};
use fs_material::brittle::BrittleCrackBandParameters;
use fs_math::det::{pow as det_pow, sqrt as det_sqrt};
use fs_query::convex_decomp::{
    DecompBudget, DecompConfig, DecompError, DecomposedSolid, OrientationPolicy,
    decompose_concave_indexed, shell_winding_det,
};
use fs_query::hull::{ConvexHull, HullError};
use fs_query::{MeshMoments, MeshMomentsError};
use fs_rand::StreamKey;
use fs_rep_mesh::voronoi_cut::{
    CutPlane, DisconnectedPiecePolicy, FracturePattern, TaggedMesh, VoronoiCutBudget,
    VoronoiCutConfig, VoronoiCutError, subtract_convex_polyhedron, voronoi_cut_tagged,
};

/// Domain-separated Philox kernel identifier for impact-crater seed sampling.
pub const IMPACT_SPLIT_KERNEL_ID: u32 = 0x494D_5043; // "IMPC"

/// Relative volume conservation tolerance enforced fail-closed on every split.
pub const IMPACT_VOLUME_REL_TOL: f64 = 1.0e-5;

/// Relative momentum and First-Law energy conservation tolerance enforced fail-closed.
pub const IMPACT_CONSERVATION_REL_TOL: f64 = 1.0e-10;

/// Maximum number of adaptive sliver-absorbing seed-prune iterations per core piece.
const MAX_SLIVER_MERGE_ITERS: usize = 256;

/// Card-backed brittle impact fracture material specification.
///
/// Composes read-only [`BrittleCrackBandParameters`] with an explicit cited
/// `fs-matdb` card identifier, bulk mass density, volumetric crushing energy
/// density, minimum resolved fragment length scale, and explicit recoil
/// efficiency. No values are ever inferred from material names or hardcoded
/// step frequencies.
#[derive(Clone, Debug, PartialEq)]
pub struct ImpactMaterialCard {
    /// Cited `fs-matdb` / laboratory record identifier (must be non-empty).
    pub card_id: String,
    /// Bulk mass density `rho` `[kg/m^3]`.
    pub density_kg_m3: f64,
    /// Native brittle crack-band parameters (`sigma_f`, `tau_f`, `G_Ic`, `G_IIc`, `eta_BK`).
    pub brittle: BrittleCrackBandParameters,
    /// Volumetric crushing strain-energy density `u_crush` `[J/m^3]`.
    pub crush_energy_density_j_m3: f64,
    /// Fraction in `[0, 1]` of excavated core volume undergoing volumetric crushing
    /// (`W_crush_raw = crush_volume_fraction * u_crush * V_core`).
    pub crush_volume_fraction: f64,
    /// Minimum resolved linear fragment size `L_min` `[m]` (`V_floor = L_min^3`).
    pub min_fragment_length_m: f64,
    /// Explicit card fraction `eta_recoil` in `[0, 1]` of residual inelastic work
    /// `(W_inelastic - W_surf - W_crush)` converted to separation recoil kinetic
    /// energy; the complement `(1 - eta_recoil)` is booked to `Q_thermal`.
    pub recoil_efficiency: f64,
    /// Optional `fs-matdb` usage receipt captured when density was queried directly
    /// from a [`MaterialCard`].
    pub density_receipt: Option<PropertyUsageReceipt>,
}

impl ImpactMaterialCard {
    /// Construct and validate an explicit card-backed brittle impact material.
    ///
    /// # Errors
    /// Returns [`ImpactSplitError::InvalidCard`] if any field is empty,
    /// non-finite, or outside its physical domain.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        card_id: impl Into<String>,
        density_kg_m3: f64,
        brittle: BrittleCrackBandParameters,
        crush_energy_density_j_m3: f64,
        crush_volume_fraction: f64,
        min_fragment_length_m: f64,
        recoil_efficiency: f64,
    ) -> Result<Self, ImpactSplitError> {
        let card = Self {
            card_id: card_id.into(),
            density_kg_m3,
            brittle,
            crush_energy_density_j_m3,
            crush_volume_fraction,
            min_fragment_length_m,
            recoil_efficiency,
            density_receipt: None,
        };
        card.validate()?;
        Ok(card)
    }

    /// Construct from explicit compressive strength `sigma_c` `[Pa]` and
    /// card-declared crushing strain `eps_c` (`u_crush = sigma_c * eps_c`).
    ///
    /// # Errors
    /// Returns [`ImpactSplitError::InvalidCard`] on invalid parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn from_compressive_crush(
        card_id: impl Into<String>,
        density_kg_m3: f64,
        brittle: BrittleCrackBandParameters,
        compressive_strength_pa: f64,
        crush_strain: f64,
        crush_volume_fraction: f64,
        min_fragment_length_m: f64,
        recoil_efficiency: f64,
    ) -> Result<Self, ImpactSplitError> {
        if !(compressive_strength_pa.is_finite()
            && compressive_strength_pa > 0.0
            && crush_strain.is_finite()
            && crush_strain > 0.0)
        {
            return Err(ImpactSplitError::InvalidCard(
                "compressive strength and crush strain must be finite and positive",
            ));
        }
        let u_crush = compressive_strength_pa * crush_strain;
        Self::new(
            card_id,
            density_kg_m3,
            brittle,
            u_crush,
            crush_volume_fraction,
            min_fragment_length_m,
            recoil_efficiency,
        )
    }

    /// Query bulk mass density directly from an `fs-matdb` [`MaterialCard`] and
    /// bind its [`PropertyUsageReceipt`] alongside explicit brittle fracture
    /// parameters.
    ///
    /// # Errors
    /// Returns [`ImpactSplitError::MatDb`] if the `density` query refuses, or
    /// [`ImpactSplitError::InvalidCard`] if any derived parameter is invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn from_matdb_card(
        card_id: impl Into<String>,
        matdb_card: &MaterialCard,
        query_point: &QueryPoint,
        policy: SelectionPolicy,
        brittle: BrittleCrackBandParameters,
        crush_energy_density_j_m3: f64,
        crush_volume_fraction: f64,
        min_fragment_length_m: f64,
        recoil_efficiency: f64,
    ) -> Result<Self, ImpactSplitError> {
        let answer = matdb_card
            .claims()
            .query("density", query_point, policy)
            .map_err(|e| ImpactSplitError::MatDb(e.to_string()))?;
        let density_kg_m3 = answer.evidence.value.value;
        let mut card = Self::new(
            card_id,
            density_kg_m3,
            brittle,
            crush_energy_density_j_m3,
            crush_volume_fraction,
            min_fragment_length_m,
            recoil_efficiency,
        )?;
        card.density_receipt = Some(answer.receipt);
        Ok(card)
    }

    /// Validate all physical positivity and range constraints.
    ///
    /// # Errors
    /// Returns [`ImpactSplitError::InvalidCard`] on any violation.
    pub fn validate(&self) -> Result<(), ImpactSplitError> {
        if self.card_id.trim().is_empty() {
            return Err(ImpactSplitError::InvalidCard(
                "card_id must be a non-empty cited material record identifier",
            ));
        }
        if !(self.density_kg_m3.is_finite() && self.density_kg_m3 > 0.0) {
            return Err(ImpactSplitError::InvalidCard(
                "density_kg_m3 must be finite and strictly positive",
            ));
        }
        if !(self.brittle.tensile_strength_pa.is_finite()
            && self.brittle.tensile_strength_pa > 0.0
            && self.brittle.shear_strength_pa.is_finite()
            && self.brittle.shear_strength_pa > 0.0
            && self.brittle.mode_i_fracture_energy_j_m2.is_finite()
            && self.brittle.mode_i_fracture_energy_j_m2 > 0.0
            && self.brittle.mode_ii_fracture_energy_j_m2.is_finite()
            && self.brittle.mode_ii_fracture_energy_j_m2 > 0.0
            && self.brittle.bk_exponent.is_finite()
            && self.brittle.bk_exponent >= 1.0)
        {
            return Err(ImpactSplitError::InvalidCard(
                "BrittleCrackBandParameters must be finite and positive (bk_exponent >= 1)",
            ));
        }
        if !(self.crush_energy_density_j_m3.is_finite() && self.crush_energy_density_j_m3 > 0.0) {
            return Err(ImpactSplitError::InvalidCard(
                "crush_energy_density_j_m3 must be finite and strictly positive",
            ));
        }
        if !(self.crush_volume_fraction.is_finite()
            && (0.0..=1.0).contains(&self.crush_volume_fraction))
        {
            return Err(ImpactSplitError::InvalidCard(
                "crush_volume_fraction must lie in [0, 1]",
            ));
        }
        if !(self.min_fragment_length_m.is_finite() && self.min_fragment_length_m > 0.0) {
            return Err(ImpactSplitError::InvalidCard(
                "min_fragment_length_m must be finite and strictly positive",
            ));
        }
        if !(self.recoil_efficiency.is_finite() && (0.0..=1.0).contains(&self.recoil_efficiency)) {
            return Err(ImpactSplitError::InvalidCard(
                "recoil_efficiency must lie in [0, 1]",
            ));
        }
        let v_floor = self.volume_floor_m3();
        if !(v_floor.is_finite() && v_floor > 0.0) {
            return Err(ImpactSplitError::InvalidCard(
                "volume floor L_min^3 underflowed or overflowed finite positive range",
            ));
        }
        Ok(())
    }

    /// Minimum resolved fragment volume `V_floor = L_min^3` `[m^3]`.
    #[must_use]
    pub fn volume_floor_m3(&self) -> f64 {
        let l = self.min_fragment_length_m;
        l * l * l
    }
}

/// One raw contact-impulse sample delivered to a target solid during a step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImpactContactSample {
    /// Canonical target solid identifier.
    pub target_body_id: u64,
    /// Canonical striker body identifier.
    pub striker_body_id: u64,
    /// Contact location in the target solid's mesh coordinate frame `[m]`.
    pub hit_point_local_m: [f64; 3],
    /// Unit (or nonzero) impact direction pointing into the target solid `[1]`.
    pub inward_normal_local: [f64; 3],
    /// Nonnegative normal contact impulse magnitude `J` `[N s]`.
    pub normal_impulse_ns: f64,
    /// Nonnegative pre-impact normal approach speed `v_approach` `[m/s]`.
    pub approach_speed_m_s: f64,
    /// Effective coefficient of restitution `e_eff` in `[0, 1]`.
    pub effective_restitution: f64,
    /// Striker characteristic contact width `w_striker` `[m]` (`> 0`).
    pub striker_width_m: f64,
    /// Explicit solver substep or Hertzian contact duration `dt_contact` `[s]` (`> 0`).
    pub contact_duration_s: f64,
    /// Optional exact pre-minus-post kinetic energy change of the colliding pair `[J]`.
    /// When `None`, inelastic work is computed as `0.5 * J * v_approach * (1 - e_eff)`.
    pub exact_inelastic_work_j: Option<f64>,
}

/// Canonical strongest-pair aggregated impact extracted from raw contact impulses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AggregatedImpact {
    /// Target body identifier.
    pub target_body_id: u64,
    /// Strongest striker body identifier.
    pub striker_body_id: u64,
    /// Impulse-weighted hit centroid in target coordinates `[m]`.
    pub hit_point_local_m: [f64; 3],
    /// Impulse-weighted unit inward impact direction `[1]`.
    pub cut_dir_local: [f64; 3],
    /// Total normal impulse magnitude `J` `[N s]`.
    pub total_normal_impulse_ns: f64,
    /// Effective striker characteristic width `w_striker` `[m]`.
    pub striker_width_m: f64,
    /// Explicit impact contact duration `dt_contact` `[s]`.
    pub contact_duration_s: f64,
    /// Strictly nonnegative inelastic impact work `W_inelastic` `[J]`.
    pub inelastic_work_j: f64,
    /// Number of contact samples merged into this pair.
    pub sample_count: usize,
}

impl AggregatedImpact {
    /// Aggregate contact impulses per `(target_body_id, striker_body_id)` in
    /// canonical sorted order and select the strongest impact pair for
    /// `target_body_id`.
    ///
    /// Returns `Ok(None)` when no samples match `target_body_id` or total
    /// impulse is zero.
    ///
    /// # Errors
    /// Returns [`ImpactSplitError::InvalidImpact`] if any matching sample has
    /// non-finite values, negative impulse/speed/work, restitution outside
    /// `[0, 1]`, or non-positive width/duration.
    pub fn strongest_for_target(
        target_body_id: u64,
        samples: &[ImpactContactSample],
    ) -> Result<Option<Self>, ImpactSplitError> {
        #[derive(Default)]
        struct PairAcc {
            j_sum: f64,
            hit_weighted: [f64; 3],
            dir_weighted: [f64; 3],
            width_weighted: f64,
            dt_weighted: f64,
            work_sum: f64,
            count: usize,
        }

        let mut pairs: BTreeMap<(u64, u64), PairAcc> = BTreeMap::new();
        for s in samples {
            if s.target_body_id != target_body_id {
                continue;
            }
            if !vec3_finite(s.hit_point_local_m) || !vec3_finite(s.inward_normal_local) {
                return Err(ImpactSplitError::InvalidImpact(
                    "hit_point_local_m and inward_normal_local must be finite",
                ));
            }
            if !(s.normal_impulse_ns.is_finite() && s.normal_impulse_ns >= 0.0) {
                return Err(ImpactSplitError::InvalidImpact(
                    "normal_impulse_ns must be finite and nonnegative",
                ));
            }
            if !(s.approach_speed_m_s.is_finite() && s.approach_speed_m_s >= 0.0) {
                return Err(ImpactSplitError::InvalidImpact(
                    "approach_speed_m_s must be finite and nonnegative",
                ));
            }
            if !(s.effective_restitution.is_finite()
                && (0.0..=1.0).contains(&s.effective_restitution))
            {
                return Err(ImpactSplitError::InvalidImpact(
                    "effective_restitution must lie in [0, 1]",
                ));
            }
            if !(s.striker_width_m.is_finite() && s.striker_width_m > 0.0) {
                return Err(ImpactSplitError::InvalidImpact(
                    "striker_width_m must be finite and strictly positive",
                ));
            }
            if !(s.contact_duration_s.is_finite() && s.contact_duration_s > 0.0) {
                return Err(ImpactSplitError::InvalidImpact(
                    "contact_duration_s must be finite and strictly positive",
                ));
            }
            let dir = normalize3(s.inward_normal_local).ok_or(ImpactSplitError::InvalidImpact(
                "inward_normal_local must have nonzero length",
            ))?;
            let sample_work = match s.exact_inelastic_work_j {
                Some(w) => {
                    if !(w.is_finite() && w >= 0.0) {
                        return Err(ImpactSplitError::InvalidImpact(
                            "exact_inelastic_work_j must be finite and nonnegative",
                        ));
                    }
                    w
                }
                None => {
                    let w = 0.5
                        * s.normal_impulse_ns
                        * s.approach_speed_m_s
                        * (1.0 - s.effective_restitution);
                    if !w.is_finite() {
                        return Err(ImpactSplitError::InvalidImpact(
                            "derived inelastic work overflowed finite range",
                        ));
                    }
                    w.max(0.0)
                }
            };
            if s.normal_impulse_ns == 0.0 {
                continue;
            }
            let acc = pairs
                .entry((s.target_body_id, s.striker_body_id))
                .or_default();
            acc.j_sum += s.normal_impulse_ns;
            for k in 0..3 {
                acc.hit_weighted[k] += s.normal_impulse_ns * s.hit_point_local_m[k];
                acc.dir_weighted[k] += s.normal_impulse_ns * dir[k];
            }
            acc.width_weighted += s.normal_impulse_ns * s.striker_width_m;
            acc.dt_weighted += s.normal_impulse_ns * s.contact_duration_s;
            acc.work_sum += sample_work;
            acc.count += 1;
        }

        let mut best: Option<((u64, u64), PairAcc)> = None;
        for (key, acc) in pairs {
            if acc.j_sum <= 0.0 {
                continue;
            }
            let replace = match &best {
                None => true,
                Some((best_key, best_acc)) => {
                    acc.j_sum > best_acc.j_sum
                        || (acc.j_sum == best_acc.j_sum && acc.work_sum > best_acc.work_sum)
                        || (acc.j_sum == best_acc.j_sum
                            && acc.work_sum == best_acc.work_sum
                            && key < *best_key)
                }
            };
            if replace {
                best = Some((key, acc));
            }
        }

        let Some(((t_id, s_id), acc)) = best else {
            return Ok(None);
        };
        let inv_j = 1.0 / acc.j_sum;
        let hit_point_local_m = [
            acc.hit_weighted[0] * inv_j,
            acc.hit_weighted[1] * inv_j,
            acc.hit_weighted[2] * inv_j,
        ];
        let cut_dir_local = normalize3(acc.dir_weighted).ok_or(ImpactSplitError::InvalidImpact(
            "aggregated contact normals canceled to zero vector",
        ))?;
        let striker_width_m = acc.width_weighted * inv_j;
        let contact_duration_s = acc.dt_weighted * inv_j;
        if !(vec3_finite(hit_point_local_m)
            && striker_width_m.is_finite()
            && striker_width_m > 0.0
            && contact_duration_s.is_finite()
            && contact_duration_s > 0.0
            && acc.work_sum.is_finite()
            && acc.work_sum >= 0.0)
        {
            return Err(ImpactSplitError::InvalidImpact(
                "aggregated impact quantities are not finite",
            ));
        }

        Ok(Some(Self {
            target_body_id: t_id,
            striker_body_id: s_id,
            hit_point_local_m,
            cut_dir_local,
            total_normal_impulse_ns: acc.j_sum,
            striker_width_m,
            contact_duration_s,
            inelastic_work_j: acc.work_sum,
            sample_count: acc.count,
        }))
    }
}

/// Reason an impact fracture check cleanly declined without mutating the parent solid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DeclineReason {
    /// No contact impulses targeted this solid.
    NoImpactSamples,
    /// Target volume `V` is below `2 * V_floor`.
    TargetTooSmall {
        /// Target volume `[m^3]`.
        target_volume_m3: f64,
        /// Minimum admissible volume `2 * V_floor` `[m^3]`.
        required_volume_m3: f64,
    },
    /// Peak nominal impact stress `J / (dt_contact * L_eff^2)` is below `sigma_f`.
    StressBelowStrength {
        /// Computed peak nominal stress `[Pa]`.
        peak_stress_pa: f64,
        /// Card tensile/fracture strength `sigma_f` `[Pa]`.
        tensile_strength_pa: f64,
    },
    /// Inelastic impact work `W_inelastic` does not exceed `G_c * L_min^2 + u_crush * V_floor`.
    EnergyBelowThreshold {
        /// Available inelastic impact work `[J]`.
        inelastic_work_j: f64,
        /// Minimum fracture + crush energy threshold `[J]`.
        threshold_energy_j: f64,
    },
    /// Excavated crater core volume fell below `V_floor`.
    CoreBelowVolumeFloor {
        /// Excavated core volume `[m^3]`.
        core_volume_m3: f64,
        /// Card minimum fragment volume `V_floor` `[m^3]`.
        volume_floor_m3: f64,
    },
    /// Crater cut produced a mix of viable shell remainders and undersized corner slivers
    /// even after bounded radius adjustment; declined rather than destroying viable mass.
    MixedRemainderSlivers,
    /// Under [`EnergyBudgetPolicy::StrictEnergy`], actual created fracture surface work
    /// `G_c * A_new` exceeded available `W_inelastic`.
    SurfaceWorkExceedsBudget {
        /// Actual fracture surface work `G_c * A_new` `[J]`.
        surface_work_j: f64,
        /// Available inelastic impact work `[J]`.
        inelastic_work_j: f64,
    },
}

/// Diagnostic evaluation of the card-backed impact admissibility gate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImpactAdmissibilityReport {
    /// Whether all three admissibility conditions passed.
    pub admitted: bool,
    /// Decline reason when `!admitted`.
    pub decline_reason: Option<DeclineReason>,
    /// Effective loaded edge `L_eff = min(w_striker, V^(1/3))` `[m]`.
    pub effective_loaded_edge_m: f64,
    /// Peak nominal impact stress `J / (dt_contact * L_eff^2)` `[Pa]`.
    pub peak_nominal_stress_pa: f64,
    /// Minimum admissible energy `G_c * L_min^2 + u_crush * V_floor` `[J]`.
    pub threshold_energy_j: f64,
    /// Available surface-creation area budget `A_budget = W_inelastic / G_c` `[m^2]`.
    pub area_budget_m2: f64,
    /// Surface-toughness crater radius `r_skin = sqrt(A_budget / (12*pi))` `[m]`.
    pub r_skin_m: f64,
    /// Hemispherical volumetric crush crater radius `r_bulk = (W / (2*pi/3 * u_crush))^(1/3)` `[m]`.
    pub r_bulk_m: f64,
}

/// Evaluate the card-backed impact admissibility gate and dual-mechanism crater
/// radii without performing geometry splitting.
///
/// # Errors
/// Returns [`ImpactSplitError`] if `target_volume_m3` is non-positive/non-finite
/// or `card` fails validation.
pub fn evaluate_impact_admissibility(
    target_volume_m3: f64,
    impact: &AggregatedImpact,
    card: &ImpactMaterialCard,
) -> Result<ImpactAdmissibilityReport, ImpactSplitError> {
    card.validate()?;
    if !(target_volume_m3.is_finite() && target_volume_m3 > 0.0) {
        return Err(ImpactSplitError::InvalidTarget(
            "target_volume_m3 must be finite and strictly positive",
        ));
    }
    let v_floor = card.volume_floor_m3();
    let l_min = card.min_fragment_length_m;
    let g_c = card.brittle.mode_i_fracture_energy_j_m2;
    let sigma_f = card.brittle.tensile_strength_pa;
    let u_crush = card.crush_energy_density_j_m3;

    let body_edge = det_pow(target_volume_m3, 1.0 / 3.0);
    let l_eff = impact.striker_width_m.min(body_edge);
    let peak_stress_pa = impact.total_normal_impulse_ns / (impact.contact_duration_s * l_eff * l_eff);
    let threshold_energy_j = g_c * (l_min * l_min) + u_crush * v_floor;
    let area_budget_m2 = impact.inelastic_work_j / g_c;
    let r_skin_m = det_sqrt((area_budget_m2 / (12.0 * PI)).max(0.0));
    let r_bulk_m = det_pow(
        (impact.inelastic_work_j / ((2.0 * PI / 3.0) * u_crush)).max(0.0),
        1.0 / 3.0,
    );

    let decline_reason = if target_volume_m3 < 2.0 * v_floor {
        Some(DeclineReason::TargetTooSmall {
            target_volume_m3,
            required_volume_m3: 2.0 * v_floor,
        })
    } else if peak_stress_pa < sigma_f {
        Some(DeclineReason::StressBelowStrength {
            peak_stress_pa,
            tensile_strength_pa: sigma_f,
        })
    } else if impact.inelastic_work_j <= threshold_energy_j {
        Some(DeclineReason::EnergyBelowThreshold {
            inelastic_work_j: impact.inelastic_work_j,
            threshold_energy_j,
        })
    } else {
        None
    };

    Ok(ImpactAdmissibilityReport {
        admitted: decline_reason.is_none(),
        decline_reason,
        effective_loaded_edge_m: l_eff,
        peak_nominal_stress_pa: peak_stress_pa,
        threshold_energy_j,
        area_budget_m2,
        r_skin_m,
        r_bulk_m,
    })
}

/// Handling policy when actual generated interior fracture work `G_c * A_new`
/// exceeds `W_inelastic` (which can occur on intricate concave boundaries).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EnergyBudgetPolicy {
    /// Decline the split cleanly (`DeclineReason::SurfaceWorkExceedsBudget`) so
    /// every published split strictly satisfies `G_c * A_new <= W_inelastic`.
    #[default]
    StrictEnergy,
    /// Detach fragments with zero separation recoil (`E_kin_sep = 0`, parent
    /// rigid velocity only) and book the explicit `energy_deficit_j` in
    /// [`ImpactSplitReceipt`].
    ClampRecoil,
}

/// Explicit resource ceilings for dynamic impact fracture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImpactSplitBudget {
    /// Maximum total children (excavated shards + concave shell remainders) allowed.
    pub max_shards: usize,
    /// Maximum estimated output bytes across emitted meshes and colliders.
    pub max_bytes: usize,
    /// Underlying Voronoi partitioning resource limits.
    pub voronoi: VoronoiCutBudget,
    /// Underlying concave-remainder convex decomposition limits.
    pub decomp: DecompBudget,
}

impl Default for ImpactSplitBudget {
    fn default() -> Self {
        Self {
            max_shards: 64,
            max_bytes: 64 * 1024 * 1024,
            voronoi: VoronoiCutBudget::default(),
            decomp: DecompBudget::default(),
        }
    }
}

/// Configuration for [`split_solid_on_impact`] and [`split_impacts_batch`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImpactSplitConfig {
    /// Deterministic Philox seed for cut-surface-only crater Voronoi seeding.
    pub seed: u64,
    /// Maximum excavated core Voronoi fragments (`>= 1`).
    pub max_core_fragments: usize,
    /// Policy when `G_c * A_new > W_inelastic`.
    pub energy_policy: EnergyBudgetPolicy,
    /// Explicit shard count, byte, Voronoi, and convex-decomposition caps.
    pub budget: ImpactSplitBudget,
}

impl Default for ImpactSplitConfig {
    fn default() -> Self {
        Self {
            seed: 0x51A7_0001,
            max_core_fragments: 24,
            energy_policy: EnergyBudgetPolicy::StrictEnergy,
            budget: ImpactSplitBudget::default(),
        }
    }
}

/// Rigid-body kinematic state of an intact parent solid in the mesh's coordinate frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParentKinematics {
    /// Linear velocity of the parent COM `[m/s]`.
    pub linear_velocity_m_s: [f64; 3],
    /// Angular velocity vector `[rad/s]`.
    pub angular_velocity_rad_s: [f64; 3],
}

impl Default for ParentKinematics {
    fn default() -> Self {
        Self {
            linear_velocity_m_s: [0.0; 3],
            angular_velocity_rad_s: [0.0; 3],
        }
    }
}

/// Input intact solid submitted to on-the-fly dynamic impact fracture.
#[derive(Clone, Debug, PartialEq)]
pub struct ImpactTargetSolid {
    /// Canonical body identifier.
    pub body_id: u64,
    /// Multi-generation lineage depth (`0` for original intact solid; `parent + 1` for shards).
    pub generation: u32,
    /// Closed outward-oriented manifold surface mesh retaining `source_face` provenance.
    pub mesh: TaggedMesh,
    /// Card-backed brittle material specification.
    pub material: ImpactMaterialCard,
    /// Pre-split rigid-body kinematics in the mesh coordinate frame.
    pub kinematics: ParentKinematics,
}

/// Scale-normalized convex hull collider for an excavated crater shard.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleNormalizedHull {
    /// Convex hull in normalized `[-0.5, 0.5]^3` local coordinates.
    pub hull: ConvexHull,
    /// World-space AABB midpoint `[m]`.
    pub mid: [f64; 3],
    /// Positive world-space extent `[m]` (`world = mid + size * local`).
    pub size: f64,
}

/// Whether a fractured child is an excavated crater shard or an open concave remainder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChildRole {
    /// Excavated Voronoi fragment from inside the impact crater (convex collider).
    ExcavatedShard,
    /// Surviving outer solid outside the crater (concave-preserving decomposed collider).
    ConcaveRemainder,
}

/// Collider geometry assigned to a fractured child solid.
#[derive(Clone, Debug, PartialEq)]
pub enum ChildCollider {
    /// Scale-normalized convex hull for excavated shards.
    Convex(ScaleNormalizedHull),
    /// Concavity-preserving convex decomposition for open crater remainders.
    Concave(DecomposedSolid),
}

/// One generated child solid (excavated shard or concave remainder) ready for
/// rigid-body spawning and multi-generation re-impact.
#[derive(Clone, Debug, PartialEq)]
pub struct ImpactChildSolid {
    /// Deterministic local child index (`0..children.len()`).
    pub child_index: usize,
    /// Lineage generation (`parent.generation + 1`).
    pub generation: u32,
    /// Originating parent body identifier.
    pub parent_body_id: u64,
    /// Role distinguishing excavated shards from open concave remainders.
    pub role: ChildRole,
    /// Watertight manifold surface mesh retaining original `source_face` provenance.
    pub mesh: TaggedMesh,
    /// Exact cancellation-free geometric moments (volume, area, COM, unit inertia).
    pub moments: MeshMoments,
    /// Conserved child mass `m_j = M_parent * (V_j / V_parent)` `[kg]`.
    pub mass_kg: f64,
    /// Full symmetric central inertia tensor about `moments.com` `[kg m^2]`.
    pub inertia_tensor_kg_m2: [[f64; 3]; 3],
    /// Final child COM linear velocity after momentum-projected separation `[m/s]`.
    pub linear_velocity_m_s: [f64; 3],
    /// Final child angular velocity after angular-momentum-projected recoil `[rad/s]`.
    pub angular_velocity_rad_s: [f64; 3],
    /// Projected separation linear velocity delta relative to inherited parent rigid field `[m/s]`.
    pub separation_dv_m_s: [f64; 3],
    /// Projected separation angular velocity delta relative to parent angular velocity `[rad/s]`.
    pub separation_domega_rad_s: [f64; 3],
    /// Role-appropriate collider (convex for excavated shards; concave decomposition for remainders).
    pub collider: ChildCollider,
}

/// Full evidence-bearing receipt for one admitted dynamic impact fracture event.
#[derive(Clone, Debug, PartialEq)]
pub struct ImpactSplitReceipt {
    /// Target parent body identifier.
    pub parent_body_id: u64,
    /// Strongest striker body identifier.
    pub striker_body_id: u64,
    /// Cited `fs-matdb` / laboratory card identifier.
    pub material_card_id: String,
    /// Parent generation before this split.
    pub parent_generation: u32,
    /// Explicit contact duration used by the admissibility gate `[s]`.
    pub contact_duration_s: f64,
    /// Effective loaded edge `L_eff` `[m]`.
    pub effective_loaded_edge_m: f64,
    /// Peak nominal impact stress `J / (dt_contact * L_eff^2)` `[Pa]`.
    pub peak_nominal_stress_pa: f64,
    /// Surface-toughness crater radius `r_skin` `[m]`.
    pub r_skin_m: f64,
    /// Volumetric crush crater radius `r_bulk` `[m]`.
    pub r_bulk_m: f64,
    /// Clamped crater radius actually applied `[m]`.
    pub applied_crater_radius_m: f64,
    /// Whether all undersized shell remainders were absorbed into a full-body shatter.
    pub absorbed_full_body: bool,
    /// Number of Voronoi seeds retained after adaptive sliver merging.
    pub retained_seed_count: usize,
    /// Number of seeds verified inside/on the core material (`== retained_seed_count`).
    pub seeds_on_material_count: usize,
    /// Number of sliver-absorbing neighbor merges performed.
    pub sliver_merges_performed: usize,
    /// Number of excavated crater shards emitted.
    pub excavated_shard_count: usize,
    /// Number of open concave shell remainders emitted.
    pub concave_remainder_count: usize,
    /// Parent solid volume `[m^3]`.
    pub parent_volume_m3: f64,
    /// Sum of child solid volumes `[m^3]`.
    pub total_child_volume_m3: f64,
    /// Relative volume conservation residual `|sum(V_j) - V_parent| / V_parent`.
    pub volume_rel_error: f64,
    /// Exact newly created single-sided interior fracture area `A_new` `[m^2]`.
    pub new_fracture_area_m2: f64,
    /// Input inelastic impact work `W_inelastic` `[J]`.
    pub inelastic_work_j: f64,
    /// Surface fracture work `W_surf = G_c * A_new` `[J]`.
    pub surface_fracture_work_j: f64,
    /// Volumetric crushing dissipation `W_crush` `[J]`.
    pub crush_dissipation_j: f64,
    /// Separation recoil kinetic energy `E_kin_sep = KE_after - KE_before` `[J]`.
    pub separation_kinetic_energy_j: f64,
    /// Thermal dissipation `Q_thermal` closing the First Law `[J]`.
    pub thermal_dissipation_j: f64,
    /// Honest surface-work deficit `max(0, W_surf - W_inelastic)` in [`EnergyBudgetPolicy::ClampRecoil`] mode `[J]`.
    pub energy_deficit_j: f64,
    /// Relative First-Law closure residual `|W_inelastic + deficit - (W_surf + W_crush + E_kin_sep + Q_thermal)| / max(1, W_inelastic)`.
    pub first_law_rel_error: f64,
    /// Relative linear momentum conservation residual `||P_after - P_before|| / max(1, ||P_before||, sum m_j |v_j|)`.
    pub linear_momentum_rel_error: f64,
    /// Relative angular momentum conservation residual about parent COM `||L_after - L_before|| / max(1, ||L_before||, sum |L_j|)`.
    pub angular_momentum_rel_error: f64,
    /// Minimum signed clearance distance from any excavated shard COM to any convex
    /// part of any concave remainder (`None` when there are no shell remainders) `[m]`.
    pub min_open_crater_clearance_m: Option<f64>,
    /// Epistemic authority for the crater-radius / brittle fragmentation model (`Color::Estimated`).
    pub fragmentation_authority: Color,
    /// Epistemic authority for discrete volume/momentum/energy conservation audits.
    pub conservation_authority: NumericalKind,
    /// Deterministic BLAKE3 digest committing to geometry counts, volumes, kinematics, and energy ledger.
    pub receipt_digest: ContentHash,
}

/// Complete admitted dynamic impact split result.
#[derive(Clone, Debug, PartialEq)]
pub struct ImpactSplitResult {
    /// Emitted child solids in canonical order (excavated shards first, then concave remainders).
    pub children: Vec<ImpactChildSolid>,
    /// Retained Voronoi seed positions in target coordinates `[m]` (100% on/inside core material).
    pub retained_seeds_m: Vec<[f64; 3]>,
    /// Evidence-bearing conservation and thermodynamic receipt.
    pub receipt: ImpactSplitReceipt,
}

/// Outcome of attempting dynamic impact fracture on one solid.
#[derive(Clone, Debug, PartialEq)]
pub enum ImpactSplitOutcome {
    /// Impact did not meet admissibility or clean-split criteria; parent remains intact.
    NoSplit {
        /// Typed decline reason.
        reason: DeclineReason,
        /// Admissibility metrics when evaluated.
        admissibility: Option<ImpactAdmissibilityReport>,
    },
    /// Impact fractured the parent solid into conserved, momentum-projected children.
    Split(Box<ImpactSplitResult>),
}

/// Structured fail-closed error for dynamic impact fracture.
#[derive(Clone, Debug, PartialEq)]
pub enum ImpactSplitError {
    /// Material card failed validation.
    InvalidCard(&'static str),
    /// `fs-matdb` card lookup refused.
    MatDb(String),
    /// Contact impact sample or aggregation failed validation.
    InvalidImpact(&'static str),
    /// Target mesh or kinematics failed validation.
    InvalidTarget(&'static str),
    /// Configuration failed validation.
    InvalidConfig(&'static str),
    /// Explicit shard or byte budget exceeded before spawning children.
    BudgetExceeded {
        /// Resource cap that was exceeded.
        resource: &'static str,
        /// Requested quantity.
        requested: usize,
        /// Configured ceiling.
        limit: usize,
    },
    /// Underlying Voronoi partitioning or convex-polyhedron subtraction refused.
    Voronoi(VoronoiCutError),
    /// Underlying concave remainder convex decomposition refused.
    Decomp(DecompError),
    /// Scale-normalized convex hull construction failed on an excavated shard.
    Hull(HullError),
    /// Geometric moments evaluation failed.
    Moments(MeshMomentsError),
    /// Discrete volume conservation gate violated.
    VolumeConservationExceeded {
        /// Relative error observed.
        rel_error: f64,
        /// Declared maximum allowed relative error.
        tolerance: f64,
    },
    /// Linear momentum, angular momentum, or First-Law conservation gate violated.
    ConservationFailed {
        /// Invariant name.
        invariant: &'static str,
        /// Observed relative residual.
        rel_error: f64,
        /// Declared maximum allowed relative error.
        tolerance: f64,
    },
    /// Cooperative [`Cx`] cancellation triggered; parent solid left untouched.
    Cancelled,
}

impl fmt::Display for ImpactSplitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCard(msg) => write!(f, "invalid impact material card: {msg}"),
            Self::MatDb(msg) => write!(f, "fs-matdb density query refused: {msg}"),
            Self::InvalidImpact(msg) => write!(f, "invalid impact contact data: {msg}"),
            Self::InvalidTarget(msg) => write!(f, "invalid impact target solid: {msg}"),
            Self::InvalidConfig(msg) => write!(f, "invalid impact split config: {msg}"),
            Self::BudgetExceeded {
                resource,
                requested,
                limit,
            } => write!(
                f,
                "impact split budget exceeded for {resource}: requested {requested} > limit {limit}"
            ),
            Self::Voronoi(e) => write!(f, "voronoi crater partition error: {e}"),
            Self::Decomp(e) => write!(f, "concave remainder decomposition error: {e}"),
            Self::Hull(e) => write!(f, "excavated shard hull error: {e}"),
            Self::Moments(e) => write!(f, "geometric moments error: {e}"),
            Self::VolumeConservationExceeded {
                rel_error,
                tolerance,
            } => write!(
                f,
                "volume conservation failed: rel_error={rel_error:.3e} > tol={tolerance:.3e}"
            ),
            Self::ConservationFailed {
                invariant,
                rel_error,
                tolerance,
            } => write!(
                f,
                "{invariant} conservation failed: rel_error={rel_error:.3e} > tol={tolerance:.3e}"
            ),
            Self::Cancelled => f.write_str("impact fracture cancelled via Cx"),
        }
    }
}

impl std::error::Error for ImpactSplitError {}

impl From<VoronoiCutError> for ImpactSplitError {
    fn from(err: VoronoiCutError) -> Self {
        match err {
            VoronoiCutError::Cancelled => Self::Cancelled,
            other => Self::Voronoi(other),
        }
    }
}

impl From<DecompError> for ImpactSplitError {
    fn from(err: DecompError) -> Self {
        match err {
            DecompError::Cancelled => Self::Cancelled,
            other => Self::Decomp(other),
        }
    }
}

impl From<HullError> for ImpactSplitError {
    fn from(err: HullError) -> Self {
        Self::Hull(err)
    }
}

impl From<MeshMomentsError> for ImpactSplitError {
    fn from(err: MeshMomentsError) -> Self {
        Self::Moments(err)
    }
}

/// Evaluate and execute energy-budgeted on-the-fly dynamic impact fracture on a
/// single intact solid.
///
/// # Errors
/// Returns [`ImpactSplitError`] on invalid inputs, budget exhaustion, geometry
/// failure, conservation failure, or [`Cx`] cancellation. On error or
/// [`ImpactSplitOutcome::NoSplit`], the caller's parent solid remains untouched.
#[allow(clippy::too_many_lines)]
pub fn split_solid_on_impact(
    target: &ImpactTargetSolid,
    contacts: &[ImpactContactSample],
    config: &ImpactSplitConfig,
    cx: &Cx<'_>,
) -> Result<ImpactSplitOutcome, ImpactSplitError> {
    check_cx(cx)?;
    target.material.validate()?;
    validate_config(config)?;
    validate_parent_kinematics(target.kinematics)?;

    let Some(impact) = AggregatedImpact::strongest_for_target(target.body_id, contacts)? else {
        return Ok(ImpactSplitOutcome::NoSplit {
            reason: DeclineReason::NoImpactSamples,
            admissibility: None,
        });
    };

    let parent_pts = tagged_positions(&target.mesh);
    if parent_pts.len() < 4 || target.mesh.triangles.is_empty() {
        return Err(ImpactSplitError::InvalidTarget(
            "target mesh must contain at least 4 vertices and 1 triangle",
        ));
    }
    let parent_moments = MeshMoments::from_indexed(&parent_pts, &target.mesh.triangles)?;
    let parent_volume = parent_moments.volume;
    let parent_area = parent_moments.surface_area;
    let parent_mass = target.material.density_kg_m3 * parent_volume;
    if !(parent_mass.is_finite() && parent_mass > 0.0) {
        return Err(ImpactSplitError::InvalidTarget(
            "parent mass is not finite and positive",
        ));
    }

    let adm = evaluate_impact_admissibility(parent_volume, &impact, &target.material)?;
    if !adm.admitted {
        return Ok(ImpactSplitOutcome::NoSplit {
            reason: adm
                .decline_reason
                .unwrap_or(DeclineReason::EnergyBelowThreshold {
                    inelastic_work_j: impact.inelastic_work_j,
                    threshold_energy_j: adm.threshold_energy_j,
                }),
            admissibility: Some(adm),
        });
    }

    // Compute SO(3)-invariant target bounding diameter about its center of mass.
    let diag = invariant_diameter(&parent_pts, parent_moments.com);
    let r_min = 1.4 * target.material.min_fragment_length_m;
    let r_max =
        (2.0 * diag + norm3(sub3(impact.hit_point_local_m, parent_moments.com))).max(r_min);
    let base_r = adm.r_skin_m.min(adm.r_bulk_m).clamp(r_min, r_max);

    // Build an SO(3)-equivariant orthonormal frame from `(cut_dir, target_mesh)`
    // so rotating target + striker by any R in SO(3) rotates the crater polyhedron
    // identically and produces invariant fragment counts, volumes, and rotated velocities.
    let frame = build_equivariant_impact_frame(
        impact.cut_dir_local,
        impact.hit_point_local_m,
        &parent_pts,
        diag,
    );

    let v_floor = target.material.volume_floor_m3();

    // Sequential half-space peeling with bounded radius adjustment if mixed
    // viable + sliver remainders occur.
    let radius_candidates = [
        base_r,
        (base_r * 1.15).clamp(r_min, r_max),
        (base_r * 0.85).clamp(r_min, r_max),
    ];

    let mut chosen_cut: Option<(f64, TaggedMesh, Vec<TaggedMesh>, bool)> = None;
    let mut last_decline = DeclineReason::MixedRemainderSlivers;

    for (attempt_idx, &r_try) in radius_candidates.iter().enumerate() {
        check_cx(cx)?;
        if attempt_idx > 0 && (r_try - base_r).abs() <= 1.0e-15 * base_r.max(1.0) {
            continue;
        }
        let planes = icosahedron_outward_planes(impact.hit_point_local_m, r_try, frame)?;
        let (core_opt, shell_remainders) =
            subtract_convex_polyhedron(&target.mesh, &planes, cx)?;

        let Some(core_mesh) = core_opt else {
            last_decline = DeclineReason::CoreBelowVolumeFloor {
                core_volume_m3: 0.0,
                volume_floor_m3: v_floor,
            };
            continue;
        };
        let core_vol = core_mesh.signed_volume();
        if core_vol < v_floor {
            last_decline = DeclineReason::CoreBelowVolumeFloor {
                core_volume_m3: core_vol.max(0.0),
                volume_floor_m3: v_floor,
            };
            continue;
        }

        // Classify disconnected shell remainders against `v_floor`.
        let mut viable_remainders = Vec::new();
        let mut sliver_count = 0usize;
        for rem in shell_remainders {
            let v = rem.signed_volume();
            if v >= v_floor {
                viable_remainders.push(rem);
            } else {
                sliver_count += 1;
            }
        }

        if viable_remainders.is_empty() {
            // All shell remainders are empty or undersized slivers: absorb into
            // full-body core so a strong impact never leaves a breakable solid intact.
            chosen_cut = Some((r_try, target.mesh.clone(), Vec::new(), true));
            break;
        } else if sliver_count == 0 {
            // Clean crater excavation with strictly viable open concave remainders!
            chosen_cut = Some((r_try, core_mesh, viable_remainders, false));
            break;
        } else {
            // Mixed viable remainder + undersized corner sliver: retry bounded radius
            // adjustment or decline cleanly without destroying viable mass.
            last_decline = DeclineReason::MixedRemainderSlivers;
        }
    }

    let Some((applied_r, core_mesh, shell_remainders, absorbed_full_body)) = chosen_cut else {
        return Ok(ImpactSplitOutcome::NoSplit {
            reason: last_decline,
            admissibility: Some(adm),
        });
    };

    // Check if the crater peel itself preserved total volume (e.g., an unpierced
    // internal cavity shell in a thick hollow body would drop negative volume if
    // the crater did not breach the inner bore; fail cleanly rather than corrupting mass).
    let peel_total_vol = core_mesh.signed_volume()
        + shell_remainders
            .iter()
            .map(TaggedMesh::signed_volume)
            .sum::<f64>();
    if (peel_total_vol - parent_volume).abs() > IMPACT_VOLUME_REL_TOL * parent_volume {
        return Err(ImpactSplitError::VolumeConservationExceeded {
            rel_error: (peel_total_vol - parent_volume).abs() / parent_volume,
            tolerance: IMPACT_VOLUME_REL_TOL,
        });
    }

    // Partition `core_mesh` using cut-surface-only Philox seeds strictly inside/on
    // the core material + adaptive sliver-absorbing neighbor merge.
    let core_vol = core_mesh.signed_volume();
    let max_by_vol = ((core_vol / v_floor).floor() as usize).max(1);
    let budget_core_cap = config
        .budget
        .max_shards
        .saturating_sub(shell_remainders.len());
    if budget_core_cap == 0 {
        return Err(ImpactSplitError::BudgetExceeded {
            resource: "max_shards",
            requested: shell_remainders.len() + 1,
            limit: config.budget.max_shards,
        });
    }

    let raw_target_seeds =
        2usize + (det_sqrt(adm.area_budget_m2) / (2.0 * det_pow(core_vol, 1.0 / 3.0))).floor() as usize;
    let desired_seeds = raw_target_seeds
        .min(config.max_core_fragments)
        .min(max_by_vol)
        .max(1);

    if desired_seeds + shell_remainders.len() > config.budget.max_shards {
        return Err(ImpactSplitError::BudgetExceeded {
            resource: "max_shards",
            requested: desired_seeds + shell_remainders.len(),
            limit: config.budget.max_shards,
        });
    }

    let (excavated_meshes, retained_seeds, seeds_on_material, sliver_merges) =
        partition_core_with_sliver_merge(
            &core_mesh,
            impact.hit_point_local_m,
            frame,
            desired_seeds,
            v_floor,
            config,
            target.body_id,
            cx,
        )?;

    // Canonicalize remainder order in the SO(3)-equivariant impact frame.
    let mut shell_remainders = shell_remainders;
    if shell_remainders.len() > 1 {
        let hit = impact.hit_point_local_m;
        shell_remainders.sort_by(|a, b| {
            let (va, ca) = a.volume_and_centroid();
            let (vb, cb) = b.volume_and_centroid();
            let fa = frame_coords([ca.x, ca.y, ca.z], hit, frame);
            let fb = frame_coords([cb.x, cb.y, cb.z], hit, frame);
            vb.total_cmp(&va)
                .then_with(|| fa[2].total_cmp(&fb[2]))
                .then_with(|| fa[0].total_cmp(&fb[0]))
                .then_with(|| fa[1].total_cmp(&fb[1]))
        });
    }

    let total_children = excavated_meshes.len() + shell_remainders.len();
    if total_children < 2 {
        return Ok(ImpactSplitOutcome::NoSplit {
            reason: DeclineReason::TargetTooSmall {
                target_volume_m3: parent_volume,
                required_volume_m3: 2.0 * v_floor,
            },
            admissibility: Some(adm),
        });
    }
    if total_children > config.budget.max_shards {
        return Err(ImpactSplitError::BudgetExceeded {
            resource: "max_shards",
            requested: total_children,
            limit: config.budget.max_shards,
        });
    }

    // Pre-check estimated byte footprint before building colliders.
    let est_mesh_bytes: usize = excavated_meshes
        .iter()
        .chain(shell_remainders.iter())
        .map(estimate_tagged_mesh_bytes)
        .sum();
    if est_mesh_bytes > config.budget.max_bytes {
        return Err(ImpactSplitError::BudgetExceeded {
            resource: "max_bytes",
            requested: est_mesh_bytes,
            limit: config.budget.max_bytes,
        });
    }

    // Compute exact cancellation-free moments and verify volume conservation gate.
    let mut shard_moments = Vec::with_capacity(excavated_meshes.len());
    for m in &excavated_meshes {
        check_cx(cx)?;
        let pts = tagged_positions(m);
        shard_moments.push(MeshMoments::from_indexed(&pts, &m.triangles)?);
    }
    let mut remainder_moments = Vec::with_capacity(shell_remainders.len());
    for m in &shell_remainders {
        check_cx(cx)?;
        let pts = tagged_positions(m);
        remainder_moments.push(MeshMoments::from_indexed(&pts, &m.triangles)?);
    }

    let total_child_volume: f64 = shard_moments
        .iter()
        .chain(remainder_moments.iter())
        .map(|mm| mm.volume)
        .sum();
    let volume_rel_error = (total_child_volume - parent_volume).abs() / parent_volume;
    if !(volume_rel_error.is_finite() && volume_rel_error <= IMPACT_VOLUME_REL_TOL) {
        return Err(ImpactSplitError::VolumeConservationExceeded {
            rel_error: volume_rel_error,
            tolerance: IMPACT_VOLUME_REL_TOL,
        });
    }

    // Exact newly created single-sided interior fracture area across arbitrary
    // generations: every surviving parent boundary triangle (whether original
    // exterior or prior-generation cut face) appears once across all children,
    // whereas every new cut face created by THIS split appears twice.
    let total_child_area: f64 = shard_moments
        .iter()
        .chain(remainder_moments.iter())
        .map(|mm| mm.surface_area)
        .sum();
    let new_fracture_area_m2 = (0.5 * (total_child_area - parent_area)).max(0.0);
    let surface_fracture_work_j = target.material.brittle.mode_i_fracture_energy_j_m2 * new_fracture_area_m2;

    // First-Law thermodynamic energy allocation.
    let w_inelastic = impact.inelastic_work_j;
    let (crush_dissipation_j, target_recoil_energy_j, energy_deficit_j) =
        if surface_fracture_work_j > w_inelastic {
            match config.energy_policy {
                EnergyBudgetPolicy::StrictEnergy => {
                    return Ok(ImpactSplitOutcome::NoSplit {
                        reason: DeclineReason::SurfaceWorkExceedsBudget {
                            surface_work_j: surface_fracture_work_j,
                            inelastic_work_j: w_inelastic,
                        },
                        admissibility: Some(adm),
                    });
                }
                EnergyBudgetPolicy::ClampRecoil => {
                    (0.0, 0.0, surface_fracture_work_j - w_inelastic)
                }
            }
        } else {
            let after_surface = w_inelastic - surface_fracture_work_j;
            let raw_crush = target.material.crush_volume_fraction
                * target.material.crush_energy_density_j_m3
                * core_vol;
            let w_crush = raw_crush.min(after_surface);
            let residual = (after_surface - w_crush).max(0.0);
            let e_recoil = target.material.recoil_efficiency * residual;
            (w_crush, e_recoil, 0.0)
        };

    // Build child colliders: scale-normalized ConvexHull for excavated shards;
    // concavity-preserving DecomposedSolid for open shell remainders.
    let mut shard_hulls = Vec::with_capacity(excavated_meshes.len());
    for m in &excavated_meshes {
        check_cx(cx)?;
        let pts = tagged_positions(m);
        let (hull, mid, size) = ConvexHull::from_points_scale_normalized(&pts)?;
        shard_hulls.push(ScaleNormalizedHull { hull, mid, size });
    }

    let mut remainder_colliders = Vec::with_capacity(shell_remainders.len());
    let mut cumulative_bytes = est_mesh_bytes;
    for (r_idx, m) in shell_remainders.iter().enumerate() {
        check_cx(cx)?;
        let pts = tagged_positions(m);
        let r_ext = invariant_diameter(&pts, remainder_moments[r_idx].com);
        let tol = (0.05 * applied_r).min(0.02 * r_ext).max(1.0e-6 * diag);
        let dcfg = DecompConfig {
            concavity_tolerance_m: Some(tol),
            orientation_policy: OrientationPolicy::RefuseInverted,
            budget: config.budget.decomp,
        };
        let decomp = decompose_concave_indexed(&pts, &m.triangles, &dcfg, cx)?;
        cumulative_bytes = cumulative_bytes.saturating_add(estimate_decomp_bytes(&decomp));
        if cumulative_bytes > config.budget.max_bytes {
            return Err(ImpactSplitError::BudgetExceeded {
                resource: "max_bytes",
                requested: cumulative_bytes,
                limit: config.budget.max_bytes,
            });
        }
        remainder_colliders.push(decomp);
    }

    // Verify open crater clearance: every excavated shard COM should clear every
    // decomposed convex part of every concave shell remainder.
    let min_open_crater_clearance_m = if !remainder_colliders.is_empty() && !shard_moments.is_empty()
    {
        let mut min_clear = f64::INFINITY;
        for sm in &shard_moments {
            for rc in &remainder_colliders {
                for part in &rc.parts {
                    let sd = part.max_plane_signed_distance(sm.com);
                    if sd < min_clear {
                        min_clear = sd;
                    }
                }
            }
        }
        Some(min_clear)
    } else {
        None
    };

    // Exact mass allocation and linear/angular momentum projection.
    let n_shards = excavated_meshes.len();
    let n_total = total_children;
    let mut child_masses = Vec::with_capacity(n_total);
    let mut child_coms = Vec::with_capacity(n_total);
    let mut child_inertias = Vec::with_capacity(n_total);
    let mut all_moments = Vec::with_capacity(n_total);
    all_moments.extend(shard_moments.iter().copied());
    all_moments.extend(remainder_moments.iter().copied());

    for mm in &all_moments {
        // Exact mass conservation: sum_j m_j == parent_mass to machine epsilon.
        let m_j = parent_mass * (mm.volume / total_child_volume);
        let i_j = mm.inertia_for_mass(m_j);
        child_masses.push(m_j);
        child_coms.push(mm.com);
        child_inertias.push(i_j);
    }

    // Composite child COM (equals parent_moments.com up to volume closure rounding).
    let mut c_comp = [0.0; 3];
    for j in 0..n_total {
        let w = child_masses[j] / parent_mass;
        for k in 0..3 {
            c_comp[k] += w * child_coms[j][k];
        }
    }

    // Composite inertia about c_comp: I_comp = sum_j (I_j + m_j (|r_j|^2 Id - r_j r_j^T)).
    let mut i_comp = [[0.0; 3]; 3];
    let mut r_arms = Vec::with_capacity(n_total);
    for j in 0..n_total {
        let r = sub3(child_coms[j], c_comp);
        r_arms.push(r);
        let r2 = dot3(r, r);
        let m_j = child_masses[j];
        for row in 0..3 {
            for col in 0..3 {
                let parallel = if row == col {
                    m_j * (r2 - r[row] * r[col])
                } else {
                    -m_j * r[row] * r[col]
                };
                i_comp[row][col] += child_inertias[j][row][col] + parallel;
            }
        }
    }

    let v_p = target.kinematics.linear_velocity_m_s;
    let w_p = target.kinematics.angular_velocity_rad_s;

    // Pre-split rigid-body momentum and kinetic energy of the exact child mass distribution.
    let p_before = scale3(v_p, parent_mass);
    let l_before = mat3_vec(i_comp, w_p);
    let ke_before = 0.5 * parent_mass * dot3(v_p, v_p) + 0.5 * dot3(w_p, l_before);

    // Raw outward + impact-direction separation velocity on excavated shards ONLY.
    let mut dv_raw = vec![[0.0; 3]; n_total];
    if n_total >= 2 {
        for j in 0..n_shards {
            let radial = normalize3(sub3(child_coms[j], impact.hit_point_local_m))
                .unwrap_or(impact.cut_dir_local);
            dv_raw[j] = add3(impact.cut_dir_local, radial);
        }
    }

    // Project out net linear momentum and net angular momentum across ALL children
    // (excavated shards + concave remainders absorb equal-and-opposite recoil).
    let mut v_bar = [0.0; 3];
    for j in 0..n_total {
        let w = child_masses[j] / parent_mass;
        for k in 0..3 {
            v_bar[k] += w * dv_raw[j][k];
        }
    }
    let mut l_raw = [0.0; 3];
    for j in 0..n_total {
        let dv_centered = sub3(dv_raw[j], v_bar);
        let p_j = scale3(dv_centered, child_masses[j]);
        l_raw = add3(l_raw, cross3(r_arms[j], p_j));
    }

    let omega_proj = solve_spd_3x3(i_comp, l_raw).ok_or(ImpactSplitError::ConservationFailed {
        invariant: "composite_inertia_inversion",
        rel_error: f64::INFINITY,
        tolerance: IMPACT_CONSERVATION_REL_TOL,
    })?;

    let mut dv_proj = Vec::with_capacity(n_total);
    let domega_proj = scale3(omega_proj, -1.0);
    let mut e_unit = 0.0;
    for j in 0..n_total {
        let dv_j = sub3(sub3(dv_raw[j], v_bar), cross3(omega_proj, r_arms[j]));
        let ke_lin = 0.5 * child_masses[j] * dot3(dv_j, dv_j);
        let ke_rot = 0.5 * dot3(domega_proj, mat3_vec(child_inertias[j], domega_proj));
        e_unit += ke_lin + ke_rot;
        dv_proj.push(dv_j);
    }

    let alpha = if target_recoil_energy_j > 0.0 && e_unit > 1.0e-30 {
        det_sqrt(target_recoil_energy_j / e_unit)
    } else {
        0.0
    };

    // Apply projected separation field to inherited parent rigid velocity field.
    let mut final_v = Vec::with_capacity(n_total);
    let mut final_w = Vec::with_capacity(n_total);
    let mut applied_dv = Vec::with_capacity(n_total);
    let mut applied_dw = Vec::with_capacity(n_total);

    let mut p_after = [0.0; 3];
    let mut l_after = [0.0; 3];
    let mut ke_after = 0.0;
    let mut p_scale = norm3(p_before).max(1.0);
    let mut l_scale = norm3(l_before).max(1.0);

    for j in 0..n_total {
        let v_base = add3(v_p, cross3(w_p, r_arms[j]));
        let dv = scale3(dv_proj[j], alpha);
        let dw = scale3(domega_proj, alpha);
        let v_j = add3(v_base, dv);
        let w_j = add3(w_p, dw);

        let p_j = scale3(v_j, child_masses[j]);
        let l_spin_j = mat3_vec(child_inertias[j], w_j);
        let l_orb_j = cross3(r_arms[j], p_j);
        let l_j = add3(l_spin_j, l_orb_j);

        p_after = add3(p_after, p_j);
        l_after = add3(l_after, l_j);
        p_scale = p_scale.max(norm3(p_j));
        l_scale = l_scale.max(norm3(l_j));
        ke_after += 0.5 * child_masses[j] * dot3(v_j, v_j) + 0.5 * dot3(w_j, l_spin_j);

        final_v.push(v_j);
        final_w.push(w_j);
        applied_dv.push(dv);
        applied_dw.push(dw);
    }

    let linear_momentum_rel_error = norm3(sub3(p_after, p_before)) / p_scale;
    if !(linear_momentum_rel_error.is_finite()
        && linear_momentum_rel_error <= IMPACT_CONSERVATION_REL_TOL)
    {
        return Err(ImpactSplitError::ConservationFailed {
            invariant: "linear_momentum",
            rel_error: linear_momentum_rel_error,
            tolerance: IMPACT_CONSERVATION_REL_TOL,
        });
    }

    let angular_momentum_rel_error = norm3(sub3(l_after, l_before)) / l_scale;
    if !(angular_momentum_rel_error.is_finite()
        && angular_momentum_rel_error <= IMPACT_CONSERVATION_REL_TOL)
    {
        return Err(ImpactSplitError::ConservationFailed {
            invariant: "angular_momentum",
            rel_error: angular_momentum_rel_error,
            tolerance: IMPACT_CONSERVATION_REL_TOL,
        });
    }

    let separation_kinetic_energy_j = (ke_after - ke_before).max(0.0);
    let thermal_dissipation_j = if energy_deficit_j > 0.0 {
        0.0
    } else {
        (w_inelastic - surface_fracture_work_j - crush_dissipation_j - separation_kinetic_energy_j)
            .max(0.0)
    };
    let lhs_energy = w_inelastic + energy_deficit_j;
    let rhs_energy = surface_fracture_work_j
        + crush_dissipation_j
        + separation_kinetic_energy_j
        + thermal_dissipation_j;
    let first_law_rel_error = (lhs_energy - rhs_energy).abs() / lhs_energy.max(1.0);
    if !(first_law_rel_error.is_finite() && first_law_rel_error <= IMPACT_CONSERVATION_REL_TOL) {
        return Err(ImpactSplitError::ConservationFailed {
            invariant: "first_law_energy",
            rel_error: first_law_rel_error,
            tolerance: IMPACT_CONSERVATION_REL_TOL,
        });
    }

    // Assemble canonical child solids (excavated shards first, then concave remainders).
    let child_gen = target.generation.saturating_add(1);
    let mut children = Vec::with_capacity(n_total);
    for (idx, (mesh, hull)) in excavated_meshes
        .into_iter()
        .zip(shard_hulls.into_iter())
        .enumerate()
    {
        children.push(ImpactChildSolid {
            child_index: idx,
            generation: child_gen,
            parent_body_id: target.body_id,
            role: ChildRole::ExcavatedShard,
            mesh,
            moments: all_moments[idx],
            mass_kg: child_masses[idx],
            inertia_tensor_kg_m2: child_inertias[idx],
            linear_velocity_m_s: final_v[idx],
            angular_velocity_rad_s: final_w[idx],
            separation_dv_m_s: applied_dv[idx],
            separation_domega_rad_s: applied_dw[idx],
            collider: ChildCollider::Convex(hull),
        });
    }
    for (r_idx, (mesh, decomp)) in shell_remainders
        .into_iter()
        .zip(remainder_colliders.into_iter())
        .enumerate()
    {
        let idx = n_shards + r_idx;
        children.push(ImpactChildSolid {
            child_index: idx,
            generation: child_gen,
            parent_body_id: target.body_id,
            role: ChildRole::ConcaveRemainder,
            mesh,
            moments: all_moments[idx],
            mass_kg: child_masses[idx],
            inertia_tensor_kg_m2: child_inertias[idx],
            linear_velocity_m_s: final_v[idx],
            angular_velocity_rad_s: final_w[idx],
            separation_dv_m_s: applied_dv[idx],
            separation_domega_rad_s: applied_dw[idx],
            collider: ChildCollider::Concave(decomp),
        });
    }

    let receipt_digest = hash_split_receipt(
        target.body_id,
        impact.striker_body_id,
        &target.material.card_id,
        target.generation,
        applied_r,
        &children,
        surface_fracture_work_j,
        crush_dissipation_j,
        separation_kinetic_energy_j,
        thermal_dissipation_j,
    );

    let receipt = ImpactSplitReceipt {
        parent_body_id: target.body_id,
        striker_body_id: impact.striker_body_id,
        material_card_id: target.material.card_id.clone(),
        parent_generation: target.generation,
        contact_duration_s: impact.contact_duration_s,
        effective_loaded_edge_m: adm.effective_loaded_edge_m,
        peak_nominal_stress_pa: adm.peak_nominal_stress_pa,
        r_skin_m: adm.r_skin_m,
        r_bulk_m: adm.r_bulk_m,
        applied_crater_radius_m: applied_r,
        absorbed_full_body,
        retained_seed_count: retained_seeds.len(),
        seeds_on_material_count: seeds_on_material,
        sliver_merges_performed: sliver_merges,
        excavated_shard_count: n_shards,
        concave_remainder_count: n_total - n_shards,
        parent_volume_m3: parent_volume,
        total_child_volume_m3: total_child_volume,
        volume_rel_error,
        new_fracture_area_m2,
        inelastic_work_j: w_inelastic,
        surface_fracture_work_j,
        crush_dissipation_j,
        separation_kinetic_energy_j,
        thermal_dissipation_j,
        energy_deficit_j,
        first_law_rel_error,
        linear_momentum_rel_error,
        angular_momentum_rel_error,
        min_open_crater_clearance_m,
        fragmentation_authority: Color::Estimated {
            estimator: "fs-solid::brittle::impact_split::dual-crater-voronoi-v1".to_owned(),
            dispersion: 0.25,
        },
        conservation_authority: NumericalKind::Exact,
        receipt_digest,
    };

    Ok(ImpactSplitOutcome::Split(Box::new(ImpactSplitResult {
        children,
        retained_seeds_m: retained_seeds,
        receipt,
    })))
}

/// Deterministic batch execution entry containing assigned canonical child IDs.
#[derive(Clone, Debug, PartialEq)]
pub struct BatchImpactSplitEntry {
    /// Canonical parent body ID.
    pub parent_body_id: u64,
    /// Outcome of splitting this parent.
    pub outcome: ImpactSplitOutcome,
    /// Deterministically allocated child body IDs (empty on `NoSplit`), assigned
    /// in canonical sorted `parent_body_id` order regardless of worker thread count.
    pub assigned_child_ids: Vec<u64>,
}

/// Process multiple simultaneous impact splits deterministically in parallel
/// across `requested_threads` worker tiles, then allocate child lineage IDs and
/// emit results in canonical sorted `parent_body_id` order.
///
/// Guarantees bitwise identical meshes, poses, velocities, child IDs, and
/// receipts across `1..=8` worker threads.
///
/// # Errors
/// Returns the earliest canonical [`ImpactSplitError`] (in sorted `parent_body_id`
/// order) if any target fails or [`Cx`] is cancelled.
pub fn split_impacts_batch(
    targets: &[ImpactTargetSolid],
    contacts: &[ImpactContactSample],
    config: &ImpactSplitConfig,
    next_child_id_start: u64,
    requested_threads: usize,
    cx: &Cx<'_>,
) -> Result<Vec<BatchImpactSplitEntry>, ImpactSplitError> {
    check_cx(cx)?;
    validate_config(config)?;

    // Sort target indices canonically by `body_id` (breaking ties by input index).
    let mut order: Vec<usize> = (0..targets.len()).collect();
    order.sort_by_key(|&i| (targets[i].body_id, i));
    if order.is_empty() {
        return Ok(Vec::new());
    }

    struct ImpactSplitBatchKernel<'a> {
        targets: &'a [ImpactTargetSolid],
        contacts: &'a [ImpactContactSample],
        config: &'a ImpactSplitConfig,
        order: &'a [usize],
    }

    impl TileKernel for ImpactSplitBatchKernel<'_> {
        type Out = Vec<(usize, Result<ImpactSplitOutcome, ImpactSplitError>)>;

        fn tiles(&self) -> TilePlan {
            TilePlan::new(
                "fs-solid::brittle::split_impacts_batch",
                self.order.len() as u64,
            )
        }

        fn run(&self, tile: u64, tile_cx: &Cx<'_>) -> ControlFlow<Cancelled, Self::Out> {
            if tile_cx.checkpoint().is_err() {
                return ControlFlow::Break(Cancelled);
            }
            let pos = tile as usize;
            let target = &self.targets[self.order[pos]];
            let res = split_solid_on_impact(target, self.contacts, self.config, tile_cx);
            if matches!(res, Err(ImpactSplitError::Cancelled)) {
                return ControlFlow::Break(Cancelled);
            }
            ControlFlow::Continue(vec![(pos, res)])
        }
    }

    let kernel = ImpactSplitBatchKernel {
        targets,
        contacts,
        config,
        order: &order,
    };
    let mut pool_cfg = PoolConfig::for_host(requested_threads.clamp(1, 8), cx.stream_key().seed);
    pool_cfg.mode = cx.mode();
    let pool = TilePool::new(pool_cfg);
    let (run_result, _report) = pool.run_with_gate(&kernel, cx.cancel_gate());
    let results = run_result.map_err(|_| ImpactSplitError::Cancelled)?;

    // Commit and allocate deterministic child IDs strictly in canonical parent order.
    let mut next_id = next_child_id_start;
    let mut out = Vec::with_capacity(order.len());
    for (pos, res) in results {
        check_cx(cx)?;
        let t_idx = order[pos];
        let res = res?;
        let mut assigned_child_ids = Vec::new();
        if let ImpactSplitOutcome::Split(ref split) = res {
            assigned_child_ids.reserve(split.children.len());
            for _ in 0..split.children.len() {
                assigned_child_ids.push(next_id);
                next_id = next_id.saturating_add(1);
            }
        }
        out.push(BatchImpactSplitEntry {
            parent_body_id: targets[t_idx].body_id,
            outcome: res,
            assigned_child_ids,
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Internal geometry, seeding, sliver merging, and exact linear algebra
// ---------------------------------------------------------------------------

fn check_cx(cx: &Cx<'_>) -> Result<(), ImpactSplitError> {
    cx.checkpoint().map_err(|_| ImpactSplitError::Cancelled)
}

fn validate_config(config: &ImpactSplitConfig) -> Result<(), ImpactSplitError> {
    if config.max_core_fragments == 0 {
        return Err(ImpactSplitError::InvalidConfig(
            "max_core_fragments must be at least 1",
        ));
    }
    if config.budget.max_shards == 0 {
        return Err(ImpactSplitError::InvalidConfig(
            "budget.max_shards must be at least 1",
        ));
    }
    if config.budget.max_bytes == 0 {
        return Err(ImpactSplitError::InvalidConfig(
            "budget.max_bytes must be at least 1",
        ));
    }
    Ok(())
}

fn validate_parent_kinematics(k: ParentKinematics) -> Result<(), ImpactSplitError> {
    if !vec3_finite(k.linear_velocity_m_s) || !vec3_finite(k.angular_velocity_rad_s) {
        return Err(ImpactSplitError::InvalidTarget(
            "parent linear and angular velocities must be finite",
        ));
    }
    Ok(())
}

fn tagged_positions(mesh: &TaggedMesh) -> Vec<[f64; 3]> {
    mesh.positions.iter().map(|p| [p.x, p.y, p.z]).collect()
}

fn tagged_triangles_coords(mesh: &TaggedMesh) -> Vec<[[f64; 3]; 3]> {
    mesh.triangles
        .iter()
        .map(|&[a, b, c]| {
            let pa = mesh.positions[a as usize];
            let pb = mesh.positions[b as usize];
            let pc = mesh.positions[c as usize];
            [[pa.x, pa.y, pa.z], [pb.x, pb.y, pb.z], [pc.x, pc.y, pc.z]]
        })
        .collect()
}

/// SO(3)-invariant bounding diameter `2 * max_i ||p_i - center||`.
fn invariant_diameter(points: &[[f64; 3]], center: [f64; 3]) -> f64 {
    let mut max_r2 = 0.0_f64;
    for &p in points {
        let d = sub3(p, center);
        let r2 = dot3(d, d);
        if r2 > max_r2 {
            max_r2 = r2;
        }
    }
    (2.0 * det_sqrt(max_r2)).max(1.0e-12)
}

#[inline]
fn frame_coords(p: [f64; 3], origin: [f64; 3], frame: [[f64; 3]; 3]) -> [f64; 3] {
    let d = sub3(p, origin);
    [dot3(d, frame[0]), dot3(d, frame[1]), dot3(d, frame[2])]
}

#[inline]
fn from_frame_coords(local: [f64; 3], origin: [f64; 3], frame: [[f64; 3]; 3]) -> [f64; 3] {
    [
        origin[0] + local[0] * frame[0][0] + local[1] * frame[1][0] + local[2] * frame[2][0],
        origin[1] + local[0] * frame[0][1] + local[1] * frame[1][1] + local[2] * frame[2][1],
        origin[2] + local[0] * frame[0][2] + local[1] * frame[1][2] + local[2] * frame[2][2],
    ]
}

/// Build an SO(3)-equivariant orthonormal basis `[e_x, e_y, e_z]` with `e_z = cut_dir`
/// and `e_x` derived purely from the rotated mesh vertex array in canonical index order
/// (never from a world axis like `[1, 0, 0]`), guaranteeing exact rotational invariance.
fn build_equivariant_impact_frame(
    cut_dir: [f64; 3],
    hit_point: [f64; 3],
    positions: &[[f64; 3]],
    diag: f64,
) -> [[f64; 3]; 3] {
    let e_z = normalize3(cut_dir).unwrap_or([0.0, 0.0, 1.0]);
    let mut max_perp = 0.0_f64;
    for &p in positions {
        let d = sub3(p, hit_point);
        let perp = sub3(d, scale3(e_z, dot3(d, e_z)));
        let len = norm3(perp);
        if len > max_perp {
            max_perp = len;
        }
    }
    // Select the first vertex in canonical vertex order whose transverse distance
    // is at least 10% of `max_perp` — immune to floating-point argmax tie-flips on
    // symmetric cubes/cylinders under arbitrary SO(3) rotations!
    let thresh = (0.1 * max_perp).max(1.0e-12 * diag);
    let mut e_x_opt = None;
    for &p in positions {
        let d = sub3(p, hit_point);
        let perp = sub3(d, scale3(e_z, dot3(d, e_z)));
        if norm3(perp) >= thresh {
            e_x_opt = normalize3(perp);
            break;
        }
    }
    let e_x = e_x_opt.unwrap_or_else(|| {
        // Fallback only for collinear point sets.
        let axis = if e_z[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        normalize3(cross3(e_z, axis)).unwrap_or([1.0, 0.0, 0.0])
    });
    let e_y = normalize3(cross3(e_z, e_x)).unwrap_or([0.0, 1.0, 0.0]);
    [e_x, e_y, e_z]
}

/// Build the 20 outward face planes of a regular icosahedron with inradius `radius`
/// centered at `center` and oriented in `frame = [e_x, e_y, e_z]`.
fn icosahedron_outward_planes(
    center: [f64; 3],
    radius: f64,
    frame: [[f64; 3]; 3],
) -> Result<Vec<CutPlane>, ImpactSplitError> {
    let phi = 0.5 * (1.0 + det_sqrt(5.0));
    let raw_verts: [[f64; 3]; 12] = [
        [-1.0, phi, 0.0],
        [1.0, phi, 0.0],
        [-1.0, -phi, 0.0],
        [1.0, -phi, 0.0],
        [0.0, -1.0, phi],
        [0.0, 1.0, phi],
        [0.0, -1.0, -phi],
        [0.0, 1.0, -phi],
        [phi, 0.0, -1.0],
        [phi, 0.0, 1.0],
        [-phi, 0.0, -1.0],
        [-phi, 0.0, 1.0],
    ];
    let faces: [[usize; 3]; 20] = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];

    let mut planes = Vec::with_capacity(20);
    for [a, b, c] in faces {
        let local_n = normalize3(add3(add3(raw_verts[a], raw_verts[b]), raw_verts[c]))
            .ok_or(ImpactSplitError::InvalidTarget("degenerate icosahedron face"))?;
        let world_n = [
            local_n[0] * frame[0][0] + local_n[1] * frame[1][0] + local_n[2] * frame[2][0],
            local_n[0] * frame[0][1] + local_n[1] * frame[1][1] + local_n[2] * frame[2][1],
            local_n[0] * frame[0][2] + local_n[1] * frame[1][2] + local_n[2] * frame[2][2],
        ];
        let unit_n = normalize3(world_n)
            .ok_or(ImpactSplitError::InvalidTarget("non-unit crater normal"))?;
        let offset = dot3(unit_n, center) + radius;
        planes.push(CutPlane::from_unit_normal_offset(
            GeomVec3::new(unit_n[0], unit_n[1], unit_n[2]),
            offset,
        ));
    }
    Ok(planes)
}

/// Sample cut-surface-only Philox seeds guaranteed to lie on/inside the `core`
/// material (zero wasted void seeds even for curved hollow thin-walled shells),
/// then partition `core` with `voronoi_cut_tagged` and adaptively absorb any
/// undersized sliver seeds while preserving seed 0 (impact anchor).
#[allow(clippy::too_many_arguments)]
fn partition_core_with_sliver_merge(
    core: &TaggedMesh,
    hit_point: [f64; 3],
    frame: [[f64; 3]; 3],
    desired_seeds: usize,
    v_floor: f64,
    config: &ImpactSplitConfig,
    body_id: u64,
    cx: &Cx<'_>,
) -> Result<(Vec<TaggedMesh>, Vec<[f64; 3]>, usize, usize), ImpactSplitError> {
    check_cx(cx)?;
    let mut core_components: Vec<TaggedMesh> = core
        .split_connected_components()
        .into_iter()
        .filter(|c| c.signed_volume() >= v_floor * 0.5)
        .collect();
    if core_components.len() > 1 {
        core_components.sort_by(|a, b| {
            let (va, ca) = a.volume_and_centroid();
            let (vb, cb) = b.volume_and_centroid();
            let fa = frame_coords([ca.x, ca.y, ca.z], hit_point, frame);
            let fb = frame_coords([cb.x, cb.y, cb.z], hit_point, frame);
            vb.total_cmp(&va)
                .then_with(|| fa[2].total_cmp(&fb[2]))
                .then_with(|| fa[0].total_cmp(&fb[0]))
                .then_with(|| fa[1].total_cmp(&fb[1]))
        });
        let mut out_meshes = Vec::new();
        let mut out_seeds = Vec::new();
        let mut out_on_mat = 0usize;
        let mut out_merges = 0usize;
        for (ci, comp) in core_components.into_iter().enumerate() {
            let comp_vol = comp.signed_volume();
            let comp_desired = ((desired_seeds as f64) * (comp_vol / core.signed_volume().max(1e-30)))
                .round()
                .max(1.0) as usize;
            let (ms, ss, on_m, mg) = partition_single_connected_core(
                &comp,
                hit_point,
                frame,
                comp_desired,
                v_floor,
                config,
                body_id.wrapping_add(ci as u64),
                cx,
            )?;
            out_meshes.extend(ms);
            out_seeds.extend(ss);
            out_on_mat += on_m;
            out_merges += mg;
        }
        return Ok((out_meshes, out_seeds, out_on_mat, out_merges));
    }

    partition_single_connected_core(
        core,
        hit_point,
        frame,
        desired_seeds,
        v_floor,
        config,
        body_id,
        cx,
    )
}

#[allow(clippy::too_many_arguments)]
fn partition_single_connected_core(
    core: &TaggedMesh,
    hit_point: [f64; 3],
    frame: [[f64; 3]; 3],
    desired_seeds: usize,
    v_floor: f64,
    config: &ImpactSplitConfig,
    body_tile: u64,
    cx: &Cx<'_>,
) -> Result<(Vec<TaggedMesh>, Vec<[f64; 3]>, usize, usize), ImpactSplitError> {
    check_cx(cx)?;
    let core_pts = tagged_positions(core);
    let core_tris = tagged_triangles_coords(core);
    let (_, core_com_pt) = core.volume_and_centroid();
    let core_com = [core_com_pt.x, core_com_pt.y, core_com_pt.z];
    let diag = invariant_diameter(&core_pts, core_com);
    let min_sep = 1.0e-5 * diag;

    // Anchor seed 0 at `hit_point` if on/inside `core`; otherwise snap to the
    // nearest point on `core`'s surface/interior so 100% of seeds lie on/inside material.
    let seed0 = if is_on_or_inside_material(hit_point, &core_tris, diag) {
        hit_point
    } else {
        closest_surface_point_equivariant(hit_point, &core_tris, core_com, frame)
    };

    if desired_seeds <= 1 || core_pts.len() < 2 {
        return Ok((vec![core.clone()], vec![seed0], 1, 0));
    }

    // Compute the tight SO(3)-invariant bounding box of `core` expressed in the
    // equivariant `(seed0, frame)` coordinate system so Philox candidate seeds
    // are strictly invariant under arbitrary SO(3) rotations and independent of
    // cap triangulation or mesh vertex ordering.
    let mut local_lo = [f64::INFINITY; 3];
    let mut local_hi = [f64::NEG_INFINITY; 3];
    for &p in &core_pts {
        let lc = frame_coords(p, seed0, frame);
        for k in 0..3 {
            if lc[k] < local_lo[k] {
                local_lo[k] = lc[k];
            }
            if lc[k] > local_hi[k] {
                local_hi[k] = lc[k];
            }
        }
    }

    let mut stream = StreamKey {
        seed: config.seed,
        kernel: IMPACT_SPLIT_KERNEL_ID,
        tile: (body_tile ^ (body_tile >> 32)) as u32,
    }
    .stream();

    let mut seeds: Vec<[f64; 3]> = Vec::with_capacity(desired_seeds);
    seeds.push(seed0);

    // Sample candidate points strictly in the SO(3)-equivariant `(seed0, frame)`
    // core box; any draw falling outside wall material (e.g., curved hollow bore)
    // projects onto the closest point of `core`'s boundary so 100% of seeds stay
    // strictly on/inside material (0 wasted void seeds) while transforming exact
    // under any `R in SO(3)`.
    let max_attempts = (desired_seeds * 32).max(64);
    for _ in 0..max_attempts {
        if seeds.len() >= desired_seeds {
            break;
        }
        check_cx(cx)?;
        let u0 = stream.next_f64();
        let u1 = stream.next_f64();
        let u2 = stream.next_f64();
        let local = [
            local_lo[0] + u0 * (local_hi[0] - local_lo[0]),
            local_lo[1] + u1 * (local_hi[1] - local_lo[1]),
            local_lo[2] + u2 * (local_hi[2] - local_lo[2]),
        ];
        let sample_pt = from_frame_coords(local, seed0, frame);

        let candidate = if is_on_or_inside_material(sample_pt, &core_tris, diag) {
            sample_pt
        } else {
            closest_surface_point_equivariant(sample_pt, &core_tris, seed0, frame)
        };

        if seeds
            .iter()
            .all(|&existing| norm3(sub3(candidate, existing)) >= min_sep)
        {
            seeds.push(candidate);
        }
    }

    if seeds.len() < 2 {
        return Ok((vec![core.clone()], seeds, 1, 0));
    }

    // Adaptive sliver-absorbing neighbor merge loop (zero mass loss!).
    let mut merges = 0usize;
    loop {
        check_cx(cx)?;
        if seeds.len() < 2 {
            return Ok((vec![core.clone()], seeds, 1, merges));
        }
        let site_points: Vec<Point3> = seeds
            .iter()
            .map(|&s| Point3::new(s[0], s[1], s[2]))
            .collect();
        let vcfg = VoronoiCutConfig {
            pattern: FracturePattern::ExplicitSites {
                sites: site_points,
                metric: [1.0, 1.0, 1.0],
            },
            seed: config.seed,
            disconnected_policy: DisconnectedPiecePolicy::SplitIntoSeparatePieces,
            budget: config.budget.voronoi,
            use_hierarchical_windows: true,
        };
        let mut cut = voronoi_cut_tagged(core, &vcfg, cx)?;

        // Check whether every emitted piece satisfies `V >= V_floor`.
        let mut smallest_bad: Option<(usize, usize, f64)> = None; // (site_id, piece_idx, vol)
        for (p_idx, piece) in cut.pieces.iter().enumerate() {
            if piece.volume_m3 < v_floor {
                let replace = match smallest_bad {
                    None => true,
                    Some((best_sid, _, best_vol)) => {
                        piece.volume_m3 < best_vol
                            || (piece.volume_m3 == best_vol && piece.site_id < best_sid)
                    }
                };
                if replace {
                    smallest_bad = Some((piece.site_id, p_idx, piece.volume_m3));
                }
            }
        }

        let Some((bad_site, _, _)) = smallest_bad else {
            // Canonicalize piece order strictly by `(site_id, frame_coords(centroid))`
            // so even multi-component Voronoi cells preserve exact SO(3) ordering.
            cut.pieces.sort_by(|a, b| {
                a.site_id.cmp(&b.site_id).then_with(|| {
                    let fa = frame_coords(
                        [a.centroid_m.x, a.centroid_m.y, a.centroid_m.z],
                        seed0,
                        frame,
                    );
                    let fb = frame_coords(
                        [b.centroid_m.x, b.centroid_m.y, b.centroid_m.z],
                        seed0,
                        frame,
                    );
                    fa[2]
                        .total_cmp(&fb[2])
                        .then_with(|| fa[0].total_cmp(&fb[0]))
                        .then_with(|| fa[1].total_cmp(&fb[1]))
                })
            });
            // Every piece satisfies `V >= V_floor`!
            let on_mat = seeds
                .iter()
                .filter(|&&s| is_on_or_inside_material(s, &core_tris, diag))
                .count();
            let meshes = cut.pieces.into_iter().map(|p| p.mesh).collect();
            return Ok((meshes, seeds, on_mat, merges));
        };

        if merges >= MAX_SLIVER_MERGE_ITERS {
            return Ok((vec![core.clone()], vec![seeds[0]], 1, merges));
        }

        // Preserve seed 0 (the impact anchor at `p_hit`): if seed 0 produced an
        // undersized piece, absorb its nearest neighbor site instead!
        let remove_idx = if bad_site == 0 {
            let mut nearest_idx = 1usize;
            let mut nearest_d2 = f64::INFINITY;
            for (k, &s) in seeds.iter().enumerate().skip(1) {
                let d2 = dot3(sub3(s, seeds[0]), sub3(s, seeds[0]));
                if d2 < nearest_d2 {
                    nearest_d2 = d2;
                    nearest_idx = k;
                }
            }
            nearest_idx
        } else {
            bad_site
        };
        seeds.remove(remove_idx);
        merges += 1;
    }
}

/// True iff `p` lies inside the closed `core_tris` shell (solid-angle winding `> 0.5`)
/// OR within `1e-5 * diag` of any triangle on its boundary surface.
fn is_on_or_inside_material(p: [f64; 3], tris: &[[[f64; 3]; 3]], diag: f64) -> bool {
    let surf_tol = 1.0e-5 * diag;
    let surf_tol2 = surf_tol * surf_tol;
    for tri in tris {
        if point_triangle_dist_sq(p, *tri) <= surf_tol2 {
            return true;
        }
    }
    shell_winding_det(tris, p) > 0.5
}

fn closest_surface_point_equivariant(
    p: [f64; 3],
    tris: &[[[f64; 3]; 3]],
    origin: [f64; 3],
    frame: [[f64; 3]; 3],
) -> [f64; 3] {
    let mut best_pt = tris[0][0];
    let mut best_d2 = f64::INFINITY;
    let mut best_lc = [f64::INFINITY; 3];
    for tri in tris {
        let q = closest_point_on_triangle(p, *tri);
        let d2 = dot3(sub3(p, q), sub3(p, q));
        let lc = frame_coords(q, origin, frame);
        let better = if (d2 - best_d2).abs() <= 1.0e-24 * best_d2.max(1.0) {
            lc[2]
                .total_cmp(&best_lc[2])
                .then_with(|| lc[0].total_cmp(&best_lc[0]))
                .then_with(|| lc[1].total_cmp(&best_lc[1]))
                == std::cmp::Ordering::Less
        } else {
            d2 < best_d2
        };
        if better {
            best_d2 = d2;
            best_pt = q;
            best_lc = lc;
        }
    }
    best_pt
}

fn point_triangle_dist_sq(p: [f64; 3], tri: [[f64; 3]; 3]) -> f64 {
    let q = closest_point_on_triangle(p, tri);
    dot3(sub3(p, q), sub3(p, q))
}

/// Exact Ericson closest point on triangle `(a, b, c)` to query point `p`.
fn closest_point_on_triangle(p: [f64; 3], [a, b, c]: [[f64; 3]; 3]) -> [f64; 3] {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return add3(a, scale3(ab, v));
    }

    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return add3(a, scale3(ac, w));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return add3(b, scale3(sub3(c, b), w));
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    add3(add3(a, scale3(ab, v)), scale3(ac, w))
}

/// Diagonally-preconditioned exact 3x3 symmetric SPD solver with 2 steps of
/// residual iterative refinement for machine-precision angular momentum closure.
fn solve_spd_3x3(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    if a[0][0] <= 0.0 || a[1][1] <= 0.0 || a[2][2] <= 0.0 {
        return None;
    }
    let inv_s = [
        1.0 / det_sqrt(a[0][0]),
        1.0 / det_sqrt(a[1][1]),
        1.0 / det_sqrt(a[2][2]),
    ];
    let mut m = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            m[r][c] = a[r][c] * inv_s[r] * inv_s[c];
        }
    }
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if !(det.is_finite() && det > 1.0e-30) {
        return None;
    }
    let inv_det = 1.0 / det;
    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let m_inv = [
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ];

    let apply_inv = |rhs: [f64; 3]| -> [f64; 3] {
        let scaled = [rhs[0] * inv_s[0], rhs[1] * inv_s[1], rhs[2] * inv_s[2]];
        let y = mat3_vec(m_inv, scaled);
        [y[0] * inv_s[0], y[1] * inv_s[1], y[2] * inv_s[2]]
    };

    let mut x = apply_inv(b);
    for _ in 0..2 {
        let r = sub3(b, mat3_vec(a, x));
        let dx = apply_inv(r);
        x = add3(x, dx);
    }
    if vec3_finite(x) { Some(x) } else { None }
}

fn estimate_tagged_mesh_bytes(mesh: &TaggedMesh) -> usize {
    mesh.positions.len() * core::mem::size_of::<Point3>()
        + mesh.triangles.len() * core::mem::size_of::<[u32; 3]>()
        + mesh.source_face.len() * core::mem::size_of::<Option<u32>>()
}

fn estimate_decomp_bytes(decomp: &DecomposedSolid) -> usize {
    decomp
        .parts
        .iter()
        .map(|p| {
            p.world_vertices.len() * core::mem::size_of::<[f64; 3]>()
                + p.hull.vertices().len() * core::mem::size_of::<[f64; 3]>()
                + 256
        })
        .sum()
}

#[allow(clippy::too_many_arguments)]
fn hash_split_receipt(
    parent_body_id: u64,
    striker_body_id: u64,
    card_id: &str,
    parent_generation: u32,
    applied_r: f64,
    children: &[ImpactChildSolid],
    w_surf: f64,
    w_crush: f64,
    e_sep: f64,
    q_therm: f64,
) -> ContentHash {
    let mut h = DomainHasher::new("frankensim.impact_split.receipt.v1");
    h.update(&parent_body_id.to_le_bytes());
    h.update(&striker_body_id.to_le_bytes());
    h.update(&(card_id.len() as u64).to_le_bytes());
    h.update(card_id.as_bytes());
    h.update(&parent_generation.to_le_bytes());
    h.update(&canonical_f64_bits(applied_r).to_le_bytes());
    h.update(&(children.len() as u64).to_le_bytes());
    for c in children {
        h.update(&(c.child_index as u64).to_le_bytes());
        h.update(&c.generation.to_le_bytes());
        let role_byte: u8 = match c.role {
            ChildRole::ExcavatedShard => 1,
            ChildRole::ConcaveRemainder => 2,
        };
        h.update(&[role_byte]);
        h.update(&canonical_f64_bits(c.mass_kg).to_le_bytes());
        h.update(&canonical_f64_bits(c.moments.volume).to_le_bytes());
        for v in c.moments.com {
            h.update(&canonical_f64_bits(v).to_le_bytes());
        }
        for v in c.linear_velocity_m_s {
            h.update(&canonical_f64_bits(v).to_le_bytes());
        }
        for v in c.angular_velocity_rad_s {
            h.update(&canonical_f64_bits(v).to_le_bytes());
        }
        h.update(&(c.mesh.positions.len() as u64).to_le_bytes());
        for p in &c.mesh.positions {
            h.update(&canonical_f64_bits(p.x).to_le_bytes());
            h.update(&canonical_f64_bits(p.y).to_le_bytes());
            h.update(&canonical_f64_bits(p.z).to_le_bytes());
        }
        h.update(&(c.mesh.triangles.len() as u64).to_le_bytes());
        for &[ia, ib, ic] in &c.mesh.triangles {
            h.update(&ia.to_le_bytes());
            h.update(&ib.to_le_bytes());
            h.update(&ic.to_le_bytes());
        }
        h.update(&(c.mesh.source_face.len() as u64).to_le_bytes());
        for &sf in &c.mesh.source_face {
            match sf {
                Some(idx) => {
                    h.update(&[1]);
                    h.update(&idx.to_le_bytes());
                }
                None => {
                    h.update(&[0]);
                }
            }
        }
    }
    for e in [w_surf, w_crush, e_sep, q_therm] {
        h.update(&canonical_f64_bits(e).to_le_bytes());
    }
    h.finalize()
}

#[inline]
fn canonical_f64_bits(x: f64) -> u64 {
    if x == 0.0 { 0.0_f64.to_bits() } else { x.to_bits() }
}

#[inline]
fn vec3_finite(v: [f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0].mul_add(b[0], a[1].mul_add(b[1], a[2] * b[2]))
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    det_sqrt(dot3(a, a))
}

#[inline]
fn normalize3(a: [f64; 3]) -> Option<[f64; 3]> {
    if !vec3_finite(a) {
        return None;
    }
    let scale = a[0].abs().max(a[1].abs()).max(a[2].abs());
    if scale == 0.0 {
        return None;
    }
    let s = [a[0] / scale, a[1] / scale, a[2] / scale];
    let inv = 1.0 / det_sqrt(dot3(s, s));
    let out = [s[0] * inv, s[1] * inv, s[2] * inv];
    if vec3_finite(out) { Some(out) } else { None }
}

#[inline]
fn mat3_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [dot3(m[0], v), dot3(m[1], v), dot3(m[2], v)]
}
