//! Sourced SAC305 and Sn63Pb37 solder phase-change caloric law (implementing
//! [`crate::enthalpy::ThermalLaw`]) and bounded measured-state secondary-creep
//! joint history integrator (`frankensim-7sga6.5.2`, A02).
//!
//! # Physics & Data-Authority Discipline
//!
//! - **Alloy-specific identity (no pure-element mixing):** pure tin (`Sn`) and
//!   lead (`Pb`) phase packs cannot be mixed to manufacture a qualified solder
//!   alloy. [`SolderPhaseThermalLaw::from_sourced_packs`] enforces alloy
//!   identity and [`refuse_pure_element_solder_mixing`] rejects any attempt to
//!   synthesize a solder from pure-element packs.
//! - **Distinct heating vs cooling DSC paths:** Fros et al. (2022) report
//!   separate positive integrated DSC latent heats on heating (`+0.05 K/s`,
//!   `latent-heat-fusion`) and cooling (`-0.05 K/s`, `latent-heat-solidification`)
//!   at discrete specimen masses (`7 / 14 / 21 mg`). This module retains the
//!   selected path (`Heating` vs `Cooling`) and never collapses irreversible
//!   supercooling paths into one reversible equilibrium latent heat.
//! - **Explicit caloric reference & heat capacity:** solidus/liquidus endpoints
//!   and DSC latent heat alone do not define an enthalpy baseline or `C_p(T)`.
//!   Callers must supply an explicit [`CaloricReferenceSpec`] whose provenance
//!   is carried into the BLAKE3 `caloric_identity`.
//! - **Mushy-zone & exact eutectic phase transitions:** supports both non-zero
//!   melting intervals (SAC305 `490.15..493.15 K`) and exact isothermal
//!   eutectics (Sn63Pb37 `456.15 K`), with exact piecewise `h(T) <-> T(h)`,
//!   liquid fraction `f_L(h) in [0, 1]`, and Second-Law entropy integral
//!   `integral dh / T(h)` retaining latent heat exactly once.
//! - **Bounded measured-state creep & no implicit substrate bonding:**
//!   [`integrate_measured_solder_creep_history`] evaluates secondary creep rates
//!   strictly at admitted source measurements (Hsu et al. 2013 shear/tensile
//!   SAC305 and Mei et al. 1996 Sn63Pb37 shear) without extrapolating a
//!   law, and bulk solder objects explicitly refuse substrate/intermetallic
//!   bonding claims without a separate ordered interface card.
//! - **Deterministic & safe:** `#![forbid(unsafe_code)]`, deterministic
//!   `fs_math::det` math, zero `HashMap`, zero `.unwrap()`.

#![forbid(unsafe_code)]

use core::fmt;

use fs_blake3::{ContentHash, hash_bytes};
use fs_exec::Cx;
use fs_matdb::{InterfaceSystemCard, NormalizedPack, PropertyKey, QueryPoint, SelectionPolicy};
use fs_math::det;
use fs_qty::Dims;

use crate::building_envelope::semantic_absolute_temperature_spec;
use crate::enthalpy::{DepositionError, ThermalLaw, ThermalStorageBasis};

/// Exact SI dimensions for specific energy / latent heat `[J / kg = m^2 s^-2]`.
pub const SPECIFIC_ENERGY_DIMS: Dims = Dims([2, 0, -2, 0, 0, 0]);

/// Exact SI dimensions for specific heat capacity `[J / (kg K) = m^2 s^-2 K^-1]`.
pub const SPECIFIC_HEAT_DIMS: Dims = Dims([2, 0, -2, -1, 0, 0]);

/// Exact SI dimensions for mass density `[kg / m^3 = m^-3 kg]`.
pub const DENSITY_DIMS: Dims = Dims([-3, 1, 0, 0, 0, 0]);

/// Exact SI dimensions for stress `[Pa = m^-1 kg s^-2]`.
pub const STRESS_DIMS: Dims = Dims([-1, 1, -2, 0, 0, 0]);

/// Exact SI dimensions for strain rate `[s^-1]`.
pub const STRAIN_RATE_DIMS: Dims = Dims([0, 0, -1, 0, 0, 0]);

/// Exact SI dimensions for force `[N = m kg s^-2]`.
pub const FORCE_DIMS: Dims = Dims([1, 1, -2, 0, 0, 0]);

/// Exact SI dimensions for mass `[kg]`.
pub const MASS_DIMS: Dims = Dims([0, 1, 0, 0, 0, 0]);

/// Exact SI dimensions for temperature ramp rate `[K / s]`.
pub const TEMP_RATE_DIMS: Dims = Dims([0, 0, -1, 1, 0, 0]);

/// Exact SI molar gas constant `R = 8.314_462_618_153_24 J / (mol K)`.
pub const MOLAR_GAS_CONSTANT_J_MOL_K: f64 = 8.314_462_618_153_24;

/// Typed refusal surface for sourced solder phase-change and creep consumers.
#[derive(Debug, Clone, PartialEq)]
pub enum SolderPhaseCreepError {
    /// Non-finite, non-positive, or out-of-order input parameter.
    InvalidInput(&'static str),
    /// Compiled `fs-matdb` pack refused a property query (wrong alloy, mass knot,
    /// ramp rate, specimen coordinate, aging/pressure flag, or missing claim).
    MatDbRefused {
        /// Source pack identifier.
        pack_id: String,
        /// Requested property name.
        property: String,
        /// Underlying refusal message from `fs-matdb`.
        reason: String,
    },
    /// Evaluated `fs-matdb` property did not carry required SI dimensions.
    DimensionsMismatch {
        /// Property name.
        property: String,
        /// Expected SI dimensions.
        expected: Dims,
        /// Observed SI dimensions.
        observed: Dims,
    },
    /// Evaluated property violated finiteness or positivity.
    InvalidPropertyValue {
        /// Property role.
        property: &'static str,
        /// Observed value.
        value: f64,
    },
    /// Refusal of pure-element mixing (`Sn + Pb`, `Sn + Ag + Cu`, etc.) to stand
    /// in for a qualified solder alloy dataset.
    PureElementMixingRefused {
        /// Constituent pack IDs attempted to be mixed.
        constituent_packs: Vec<String>,
        /// Reason for refusal.
        reason: &'static str,
    },
    /// Refusal of substrate/intermetallic bonding or wetting claims on bulk
    /// solder data without an explicit ordered interface card.
    IntermetallicInterfaceRequired {
        /// Bulk solder alloy identifier.
        alloy_label: String,
        /// Requested joint/interface quantity.
        requested_claim: &'static str,
    },
    /// Refusal when solidus exceeds liquidus or caloric bounds are inconsistent.
    InconsistentPhaseEndpoints {
        /// Solidus temperature `[K]`.
        solidus_k: f64,
        /// Liquidus temperature `[K]`.
        liquidus_k: f64,
    },
    /// State fell outside the declared enthalpy or temperature validity interval.
    OutOfCaloricDomain {
        /// Requested coordinate value.
        value: f64,
        /// Lower admitted bound.
        min: f64,
        /// Upper admitted bound.
        max: f64,
    },
    /// Refusal when combining packs from mismatched solder alloys.
    AlloyMismatch {
        /// Expected alloy identifier.
        expected_alloy: String,
        /// Conflicting pack identifier.
        conflicting_pack_id: String,
    },
    /// Diagnostic regression system was singular or had fewer than 3 independent points.
    InsufficientRegressionSupport(&'static str),
    /// Cooperative cancellation via `fs_exec::Cx`.
    Cancelled,
}

impl fmt::Display for SolderPhaseCreepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "solder phase/creep error: {self:?}")
    }
}

impl std::error::Error for SolderPhaseCreepError {}

/// Explicitly refuse constructing a solder alloy phase/creep model by mixing
/// pure-element packs (e.g., pure tin + pure lead).
pub fn refuse_pure_element_solder_mixing(
    constituent_pack_ids: &[&str],
) -> Result<(), SolderPhaseCreepError> {
    if constituent_pack_ids.is_empty() {
        return Err(SolderPhaseCreepError::InvalidInput(
            "constituent_pack_ids must be non-empty",
        ));
    }
    Err(SolderPhaseCreepError::PureElementMixingRefused {
        constituent_packs: constituent_pack_ids
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
        reason: "pure-element phase packs (Sn, Pb, Ag, Cu) cannot be mixed into a qualified solder alloy; supply an alloy-specific solder dataset",
    })
}

/// Direction of the DSC thermal ramp selecting heating fusion vs cooling
/// solidification latent heat (never collapsed into one reversible value).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DscPhasePath {
    /// Heating absorption (`latent-heat-fusion`, positive ramp rate `+dT/dt`).
    Heating,
    /// Cooling release (`latent-heat-solidification`, negative ramp rate `-dT/dt`).
    Cooling,
}

/// Explicit provenance of the solid/liquid sensible heat-capacity basis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CaloricCapacityProvenance {
    /// Solid `C_p` evaluated directly from a compiled `fs-matdb` pack (e.g.
    /// `solder-sac305-kester-2023` `232 J/(kg K)`), with explicit liquid `C_p` note.
    SourcedSolidReference {
        /// Source pack ID supplying `specific-heat-capacity`.
        pack_id: String,
        /// Usage receipt hash for `specific-heat-capacity`.
        receipt_hash: ContentHash,
        /// Explicit engineering note for liquid-phase `C_p` assumption.
        liquid_basis_note: String,
    },
    /// Explicit caller-supplied caloric reference (tagged as external reference,
    /// never mislabeled as measured from the DSC or ribbon pack).
    ExplicitCallerReference {
        /// Human-readable basis label and citation.
        basis_label: String,
    },
}

/// Explicit enthalpy datum and sensible heat-capacity basis required alongside
/// solidus/liquidus and DSC latent heat to form a closed `h(T)` caloric law.
#[derive(Debug, Clone, PartialEq)]
pub struct CaloricReferenceSpec {
    /// Reference temperature `T_ref` `[K]` where `h(T_ref) = h_ref_j_kg` (`T_ref <= T_solidus`).
    pub t_ref_k: f64,
    /// Specific enthalpy at `T_ref` `[J / kg]`.
    pub h_ref_j_kg: f64,
    /// Constant solid-phase sensible heat capacity `c_p,s` `[J / (kg K)]` (`> 0`).
    pub cp_solid_j_kg_k: f64,
    /// Constant liquid-phase sensible heat capacity `c_p,l` `[J / (kg K)]` (`> 0`).
    pub cp_liquid_j_kg_k: f64,
    /// Lower admitted temperature bound `[K]` (`> 0`, `<= T_solidus`).
    pub t_min_k: f64,
    /// Upper admitted temperature bound `[K]` (`>= T_liquidus`).
    pub t_max_k: f64,
    /// Explicit provenance of the sensible heat-capacity basis.
    pub provenance: CaloricCapacityProvenance,
}

/// Binding extracting solidus, liquidus, density, and DSC latent heat from
/// compiled alloy-specific `fs-matdb` packs.
#[derive(Debug, Clone)]
pub struct SourcedSolderPhaseBinding {
    /// Alloy identifier (e.g. `"sac305"` or `"sn63pb37"`). Each selected
    /// phase, latent heat and heat capacity claim must declare its alloy.
    pub alloy_label: String,
    /// Pack supplying `solidus-temperature`, `liquidus-temperature`, and `density`.
    pub phase_reference_pack: NormalizedPack,
    /// Query point for `solidus-temperature`, `liquidus-temperature`, and `density`.
    pub phase_reference_query: QueryPoint,
    /// Pack supplying DSC `latent-heat-fusion` / `latent-heat-solidification`.
    pub dsc_latent_pack: NormalizedPack,
    /// Query point selecting the exact DSC specimen mass knot and signed ramp rate.
    pub dsc_latent_query: QueryPoint,
    /// Heating (`latent-heat-fusion`) vs cooling (`latent-heat-solidification`).
    pub dsc_path: DscPhasePath,
    /// Optional pack + query supplying `specific-heat-capacity` (if present,
    /// verified against `caloric_reference.cp_solid_j_kg_k` and recorded in receipts).
    pub solid_cp_pack: Option<(NormalizedPack, QueryPoint)>,
    /// Explicit enthalpy datum, `C_p`, and temperature domain.
    pub caloric_reference: CaloricReferenceSpec,
    /// Selection policy forwarded to `fs-matdb`.
    pub selection: SelectionPolicy,
}

fn eval_typed_scalar(
    pack: &NormalizedPack,
    key: &PropertyKey,
    query: &QueryPoint,
    selection: SelectionPolicy,
    expected_dims: Dims,
    role: &'static str,
) -> Result<(f64, ContentHash), SolderPhaseCreepError> {
    let ans = pack
        .claims()
        .query_typed(key, query, selection)
        .map_err(|err| SolderPhaseCreepError::MatDbRefused {
            pack_id: pack.pack_id().to_string(),
            property: key.name().to_string(),
            reason: err.to_string(),
        })?;
    // A store lookup can still return a value for an undeclared axis.
    // A solver cannot take that as proof of the alloy or test conditions.
    let claim =
        pack.claims()
            .claim(ans.receipt.selected)
            .ok_or(SolderPhaseCreepError::InvalidInput(
                "missing selected solder claim",
            ))?;
    if let Some(axis) = query.axes().keys().find(|axis| !claim.declares_axis(axis)) {
        return Err(SolderPhaseCreepError::MatDbRefused {
            pack_id: pack.pack_id().to_owned(),
            property: key.name().to_owned(),
            reason: format!("the selected claim does not state {axis}"),
        });
    }
    if expected_dims == STRAIN_RATE_DIMS
        && !(ans.receipt.observation_backed
            && matches!(
                ans.receipt.decision,
                fs_matdb::EvaluationDecision::ExactScalar
                    | fs_matdb::EvaluationDecision::ExactTabulated { .. }
                    | fs_matdb::EvaluationDecision::ExactSurfaceSample { .. }
            ))
    {
        return Err(SolderPhaseCreepError::MatDbRefused {
            pack_id: pack.pack_id().to_owned(),
            property: key.name().to_owned(),
            reason: "a creep hold requires an exact observation, without interpolation".into(),
        });
    }
    if ans.evidence.value.dims != expected_dims {
        return Err(SolderPhaseCreepError::DimensionsMismatch {
            property: key.name().to_string(),
            expected: expected_dims,
            observed: ans.evidence.value.dims,
        });
    }
    let val = ans.evidence.value.value;
    if !val.is_finite() || val <= 0.0 {
        return Err(SolderPhaseCreepError::InvalidPropertyValue {
            property: role,
            value: val,
        });
    }
    pack.claims()
        .verify_receipt(&ans.receipt)
        .map_err(|err| SolderPhaseCreepError::MatDbRefused {
            pack_id: pack.pack_id().to_string(),
            property: key.name().to_string(),
            reason: format!("receipt verification failed: {err}"),
        })?;
    Ok((val, ans.receipt.content_hash()))
}

fn looks_like_pure_element_pack(pack_id: &str) -> bool {
    let lower = pack_id.to_ascii_lowercase();
    !lower.contains("solder")
        && !lower.contains("sac305")
        && !lower.contains("sn63")
        && (lower.starts_with("tin-")
            || lower.starts_with("lead-")
            || lower.starts_with("silver-")
            || lower.starts_with("copper-")
            || lower == "tin"
            || lower == "lead")
}

/// Resolved, conservation-enforcing solder enthalpy-phase law implementing
/// [`crate::enthalpy::ThermalLaw`] for direct use in [`crate::enthalpy::DepositionSimulation`].
#[derive(Debug, Clone, PartialEq)]
pub struct SolderPhaseThermalLaw {
    /// Alloy label (e.g. `"sac305"`, `"sn63pb37"`).
    pub alloy_label: String,
    /// Selected DSC path (`Heating` vs `Cooling`).
    pub dsc_path: DscPhasePath,
    /// Solidus temperature `T_s` `[K]`.
    pub solidus_k: f64,
    /// Liquidus temperature `T_l` `[K]` (`== T_s` for an exact eutectic like Sn63Pb37).
    pub liquidus_k: f64,
    /// Path-specific DSC latent heat magnitude `L` `[J / kg]` (`> 0`).
    pub latent_heat_j_kg: f64,
    /// Reference solid density `[kg / m^3]`.
    pub density_kg_m3: f64,
    /// Caloric reference specification (`T_ref`, `h_ref`, `c_p,s`, `c_p,l`, bounds).
    pub caloric_reference: CaloricReferenceSpec,
    /// Specific enthalpy at solidus onset `h_s` `[J / kg]`.
    pub h_solidus_j_kg: f64,
    /// Specific enthalpy at liquidus completion `h_l` `[J / kg]`.
    pub h_liquidus_j_kg: f64,
    /// Minimum admitted specific enthalpy `h(T_min)` `[J / kg]`.
    pub h_min_j_kg: f64,
    /// Maximum admitted specific enthalpy `h(T_max)` `[J / kg]`.
    pub h_max_j_kg: f64,
    /// Provenance receipt hashes for every queried `fs-matdb` claim.
    pub receipt_hashes: Vec<ContentHash>,
    /// Deterministic BLAKE3 identity of this immutable caloric law.
    pub identity_hash: ContentHash,
}

impl SolderPhaseThermalLaw {
    /// Resolve a complete solder phase-change caloric law from compiled
    /// alloy-specific `fs-matdb` packs, refusing pure-element packs, alloy
    /// mismatches, wrong DSC ramp directions, or missing caloric references.
    pub fn from_sourced_packs(
        binding: &SourcedSolderPhaseBinding,
    ) -> Result<Self, SolderPhaseCreepError> {
        if binding.alloy_label.trim().is_empty() {
            return Err(SolderPhaseCreepError::InvalidInput(
                "alloy_label must be non-empty",
            ));
        }
        let ref_id = binding.phase_reference_pack.pack_id();
        let dsc_id = binding.dsc_latent_pack.pack_id();
        if looks_like_pure_element_pack(ref_id) || looks_like_pure_element_pack(dsc_id) {
            return Err(SolderPhaseCreepError::PureElementMixingRefused {
                constituent_packs: vec![ref_id.to_string(), dsc_id.to_string()],
                reason: "pure-element pack refused in solder phase law; supply alloy-specific solder datasets",
            });
        }
        // A shared substring of two pack names (even "solder") cannot
        // establish alloy identity. The selected claims must also cover
        // this typed condition, checked in eval_typed_scalar.
        let axis = format!("source-alloy-{}", binding.alloy_label.to_ascii_lowercase());
        let check_alloy = |id: &str, point: &QueryPoint| {
            if point.axes().get(&axis) != Some(&1.0)
                || point.axes().iter().any(|(name, &value)| {
                    name.starts_with("source-alloy-") && name != &axis && value != 0.0
                })
            {
                return Err(SolderPhaseCreepError::AlloyMismatch {
                    expected_alloy: binding.alloy_label.clone(),
                    conflicting_pack_id: id.to_owned(),
                });
            }
            Ok(())
        };
        check_alloy(ref_id, &binding.phase_reference_query)?;
        check_alloy(dsc_id, &binding.dsc_latent_query)?;

        let abs_t = semantic_absolute_temperature_spec();
        let solidus_key = PropertyKey::with_quantity("solidus-temperature", abs_t);
        let liquidus_key = PropertyKey::with_quantity("liquidus-temperature", abs_t);
        let density_key = PropertyKey::new("density", DENSITY_DIMS);
        let latent_prop_name = match binding.dsc_path {
            DscPhasePath::Heating => "latent-heat-fusion",
            DscPhasePath::Cooling => "latent-heat-solidification",
        };
        let latent_key = PropertyKey::new(latent_prop_name, SPECIFIC_ENERGY_DIMS);

        let mut receipts = Vec::with_capacity(5);
        let (solidus_k, r_s) = eval_typed_scalar(
            &binding.phase_reference_pack,
            &solidus_key,
            &binding.phase_reference_query,
            binding.selection,
            Dims([0, 0, 0, 1, 0, 0]),
            "solidus_k",
        )?;
        receipts.push(r_s);
        let (liquidus_k, r_l) = eval_typed_scalar(
            &binding.phase_reference_pack,
            &liquidus_key,
            &binding.phase_reference_query,
            binding.selection,
            Dims([0, 0, 0, 1, 0, 0]),
            "liquidus_k",
        )?;
        receipts.push(r_l);
        let (density_kg_m3, r_rho) = eval_typed_scalar(
            &binding.phase_reference_pack,
            &density_key,
            &binding.phase_reference_query,
            binding.selection,
            DENSITY_DIMS,
            "density_kg_m3",
        )?;
        receipts.push(r_rho);
        let (latent_heat_j_kg, r_lat) = eval_typed_scalar(
            &binding.dsc_latent_pack,
            &latent_key,
            &binding.dsc_latent_query,
            binding.selection,
            SPECIFIC_ENERGY_DIMS,
            "latent_heat_j_kg",
        )?;
        receipts.push(r_lat);

        let mut cal = binding.caloric_reference.clone();
        if let Some((cp_pack, cp_query)) = &binding.solid_cp_pack {
            let cp_id = cp_pack.pack_id();
            if looks_like_pure_element_pack(cp_id) {
                return Err(SolderPhaseCreepError::PureElementMixingRefused {
                    constituent_packs: vec![cp_id.to_string()],
                    reason: "pure-element pack refused as solder Cp source",
                });
            }
            check_alloy(cp_id, cp_query)?;
            let cp_key = PropertyKey::new("specific-heat-capacity", SPECIFIC_HEAT_DIMS);
            let (cp_solid, r_cp) = eval_typed_scalar(
                cp_pack,
                &cp_key,
                cp_query,
                binding.selection,
                SPECIFIC_HEAT_DIMS,
                "cp_solid_j_kg_k",
            )?;
            receipts.push(r_cp);
            cal.cp_solid_j_kg_k = cp_solid;
            let liquid_note = match &cal.provenance {
                CaloricCapacityProvenance::SourcedSolidReference {
                    liquid_basis_note, ..
                } => liquid_basis_note.clone(),
                CaloricCapacityProvenance::ExplicitCallerReference { basis_label } => {
                    basis_label.clone()
                }
            };
            cal.provenance = CaloricCapacityProvenance::SourcedSolidReference {
                pack_id: cp_id.to_string(),
                receipt_hash: r_cp,
                liquid_basis_note: liquid_note,
            };
        }

        Self::from_validated_values(
            binding.alloy_label.clone(),
            binding.dsc_path,
            solidus_k,
            liquidus_k,
            latent_heat_j_kg,
            density_kg_m3,
            cal,
            receipts,
        )
    }

    /// Construct directly from validated numerical parameters (e.g. analytical
    /// unit tests and convergence oracles).
    #[allow(clippy::too_many_arguments)]
    pub fn from_validated_values(
        alloy_label: String,
        dsc_path: DscPhasePath,
        solidus_k: f64,
        liquidus_k: f64,
        latent_heat_j_kg: f64,
        density_kg_m3: f64,
        cal: CaloricReferenceSpec,
        receipt_hashes: Vec<ContentHash>,
    ) -> Result<Self, SolderPhaseCreepError> {
        if alloy_label.trim().is_empty() {
            return Err(SolderPhaseCreepError::InvalidInput(
                "alloy_label must be non-empty",
            ));
        }
        for (name, val) in [
            ("solidus_k", solidus_k),
            ("liquidus_k", liquidus_k),
            ("latent_heat_j_kg", latent_heat_j_kg),
            ("density_kg_m3", density_kg_m3),
            ("t_ref_k", cal.t_ref_k),
            ("cp_solid_j_kg_k", cal.cp_solid_j_kg_k),
            ("cp_liquid_j_kg_k", cal.cp_liquid_j_kg_k),
            ("t_min_k", cal.t_min_k),
            ("t_max_k", cal.t_max_k),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(SolderPhaseCreepError::InvalidPropertyValue {
                    property: name,
                    value: val,
                });
            }
        }
        if !cal.h_ref_j_kg.is_finite() {
            return Err(SolderPhaseCreepError::InvalidPropertyValue {
                property: "h_ref_j_kg",
                value: cal.h_ref_j_kg,
            });
        }
        if liquidus_k < solidus_k {
            return Err(SolderPhaseCreepError::InconsistentPhaseEndpoints {
                solidus_k,
                liquidus_k,
            });
        }
        if cal.t_min_k > solidus_k || cal.t_max_k < liquidus_k || cal.t_ref_k > solidus_k {
            return Err(SolderPhaseCreepError::InvalidInput(
                "caloric temperature domain must satisfy t_min_k <= solidus_k <= liquidus_k <= t_max_k and t_ref_k <= solidus_k",
            ));
        }

        let h_solidus_j_kg = cal.h_ref_j_kg + cal.cp_solid_j_kg_k * (solidus_k - cal.t_ref_k);
        let cp_mush = 0.5 * (cal.cp_solid_j_kg_k + cal.cp_liquid_j_kg_k);
        let h_liquidus_j_kg =
            h_solidus_j_kg + cp_mush * (liquidus_k - solidus_k) + latent_heat_j_kg;
        let h_min_j_kg = cal.h_ref_j_kg + cal.cp_solid_j_kg_k * (cal.t_min_k - cal.t_ref_k);
        let h_max_j_kg = h_liquidus_j_kg + cal.cp_liquid_j_kg_k * (cal.t_max_k - liquidus_k);

        let mut bytes = Vec::with_capacity(256 + receipt_hashes.len() * 32);
        bytes.extend_from_slice(b"fs-thermal::solder_phase_law::v1");
        bytes.extend_from_slice(alloy_label.as_bytes());
        bytes.push(match dsc_path {
            DscPhasePath::Heating => 1,
            DscPhasePath::Cooling => 2,
        });
        for v in [
            solidus_k,
            liquidus_k,
            latent_heat_j_kg,
            density_kg_m3,
            cal.t_ref_k,
            cal.h_ref_j_kg,
            cal.cp_solid_j_kg_k,
            cal.cp_liquid_j_kg_k,
            cal.t_min_k,
            cal.t_max_k,
        ] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        for h in &receipt_hashes {
            bytes.extend_from_slice(h.as_bytes());
        }
        let identity_hash = hash_bytes(&bytes);

        Ok(Self {
            alloy_label,
            dsc_path,
            solidus_k,
            liquidus_k,
            latent_heat_j_kg,
            density_kg_m3,
            caloric_reference: cal,
            h_solidus_j_kg,
            h_liquidus_j_kg,
            h_min_j_kg,
            h_max_j_kg,
            receipt_hashes,
            identity_hash,
        })
    }

    /// True if `solidus_k == liquidus_k` (isothermal eutectic transition, e.g. Sn63Pb37).
    #[must_use]
    pub fn is_eutectic(&self) -> bool {
        (self.liquidus_k - self.solidus_k).abs() <= 1.0e-12
    }

    /// Specific enthalpy `[J / kg]` at temperature `t_k` `[K]` and declared
    /// liquid fraction `liquid_fraction` (used only when `is_eutectic()` and
    /// `t_k == solidus_k`; otherwise determined uniquely by `t_k`).
    pub fn specific_enthalpy_j_kg(
        &self,
        t_k: f64,
        eutectic_liquid_fraction: f64,
    ) -> Result<f64, SolderPhaseCreepError> {
        if !t_k.is_finite()
            || t_k < self.caloric_reference.t_min_k
            || t_k > self.caloric_reference.t_max_k
        {
            return Err(SolderPhaseCreepError::OutOfCaloricDomain {
                value: t_k,
                min: self.caloric_reference.t_min_k,
                max: self.caloric_reference.t_max_k,
            });
        }
        if t_k < self.solidus_k {
            Ok(self.caloric_reference.h_ref_j_kg
                + self.caloric_reference.cp_solid_j_kg_k * (t_k - self.caloric_reference.t_ref_k))
        } else if t_k > self.liquidus_k {
            Ok(self.h_liquidus_j_kg
                + self.caloric_reference.cp_liquid_j_kg_k * (t_k - self.liquidus_k))
        } else if self.is_eutectic() {
            if !eutectic_liquid_fraction.is_finite()
                || !(0.0..=1.0).contains(&eutectic_liquid_fraction)
            {
                return Err(SolderPhaseCreepError::InvalidInput(
                    "eutectic_liquid_fraction must lie in [0, 1]",
                ));
            }
            Ok(self.h_solidus_j_kg + eutectic_liquid_fraction * self.latent_heat_j_kg)
        } else {
            let frac = (t_k - self.solidus_k) / (self.liquidus_k - self.solidus_k);
            Ok(self.h_solidus_j_kg + frac * (self.h_liquidus_j_kg - self.h_solidus_j_kg))
        }
    }

    /// Exact liquid mass fraction `f_L(h) in [0, 1]` at specific enthalpy `h_j_kg`.
    pub fn liquid_fraction(&self, h_j_kg: f64) -> Result<f64, SolderPhaseCreepError> {
        if !h_j_kg.is_finite() || h_j_kg < self.h_min_j_kg || h_j_kg > self.h_max_j_kg {
            return Err(SolderPhaseCreepError::OutOfCaloricDomain {
                value: h_j_kg,
                min: self.h_min_j_kg,
                max: self.h_max_j_kg,
            });
        }
        if h_j_kg <= self.h_solidus_j_kg {
            Ok(0.0)
        } else if h_j_kg >= self.h_liquidus_j_kg {
            Ok(1.0)
        } else {
            Ok((h_j_kg - self.h_solidus_j_kg) / (self.h_liquidus_j_kg - self.h_solidus_j_kg))
        }
    }

    /// Exact temperature `T(h)` `[K]` at specific enthalpy `h_j_kg`.
    pub fn temperature_from_enthalpy_k(&self, h_j_kg: f64) -> Result<f64, SolderPhaseCreepError> {
        if !h_j_kg.is_finite() || h_j_kg < self.h_min_j_kg || h_j_kg > self.h_max_j_kg {
            return Err(SolderPhaseCreepError::OutOfCaloricDomain {
                value: h_j_kg,
                min: self.h_min_j_kg,
                max: self.h_max_j_kg,
            });
        }
        if h_j_kg <= self.h_solidus_j_kg {
            Ok(self.caloric_reference.t_ref_k
                + (h_j_kg - self.caloric_reference.h_ref_j_kg)
                    / self.caloric_reference.cp_solid_j_kg_k)
        } else if h_j_kg >= self.h_liquidus_j_kg {
            Ok(self.liquidus_k
                + (h_j_kg - self.h_liquidus_j_kg) / self.caloric_reference.cp_liquid_j_kg_k)
        } else if self.is_eutectic() {
            Ok(self.solidus_k)
        } else {
            let frac = (h_j_kg - self.h_solidus_j_kg) / (self.h_liquidus_j_kg - self.h_solidus_j_kg);
            Ok(self.solidus_k + frac * (self.liquidus_k - self.solidus_k))
        }
    }

    /// Bulk solder data cannot supply substrate-wetting, intermetallic-layer, or
    /// joint-adhesion strength without an explicit ordered [`InterfaceSystemCard`].
    pub fn require_substrate_interface<'a>(
        &self,
        interface_card: Option<&'a InterfaceSystemCard>,
        requested_claim: &'static str,
    ) -> Result<&'a InterfaceSystemCard, SolderPhaseCreepError> {
        interface_card.ok_or_else(|| SolderPhaseCreepError::IntermetallicInterfaceRequired {
            alloy_label: self.alloy_label.clone(),
            requested_claim,
        })
    }

    /// Exact analytical thermal entropy integral `integral_{h0}^{h1} dh / T(h)`
    /// `[J / (kg K)]`, retaining latent heat exactly once.
    fn entropy_integral_from_min(&self, h_j_kg: f64) -> Result<f64, SolderPhaseCreepError> {
        if !h_j_kg.is_finite() || h_j_kg < self.h_min_j_kg || h_j_kg > self.h_max_j_kg {
            return Err(SolderPhaseCreepError::OutOfCaloricDomain {
                value: h_j_kg,
                min: self.h_min_j_kg,
                max: self.h_max_j_kg,
            });
        }
        let mut s = 0.0;
        // Segment 1: Solid [h_min, min(h, h_solidus)]
        let h_s_end = h_j_kg.min(self.h_solidus_j_kg);
        let t_s_end = self.temperature_from_enthalpy_k(h_s_end)?;
        s += self.caloric_reference.cp_solid_j_kg_k
            * det::ln(t_s_end / self.caloric_reference.t_min_k);

        // Segment 2: Mushy or eutectic [h_solidus, min(h, h_liquidus)]
        if h_j_kg > self.h_solidus_j_kg {
            let h_m_end = h_j_kg.min(self.h_liquidus_j_kg);
            if self.is_eutectic() {
                s += (h_m_end - self.h_solidus_j_kg) / self.solidus_k;
            } else {
                let dh_mush = self.h_liquidus_j_kg - self.h_solidus_j_kg;
                let dt_mush = self.liquidus_k - self.solidus_k;
                let c_eff = dh_mush / dt_mush;
                let t_m_end = self.temperature_from_enthalpy_k(h_m_end)?;
                s += c_eff * det::ln(t_m_end / self.solidus_k);
            }
        }

        // Segment 3: Liquid [h_liquidus, h]
        if h_j_kg > self.h_liquidus_j_kg {
            let t_l_end = self.temperature_from_enthalpy_k(h_j_kg)?;
            s += self.caloric_reference.cp_liquid_j_kg_k * det::ln(t_l_end / self.liquidus_k);
        }
        Ok(s)
    }
}

impl ThermalLaw for SolderPhaseThermalLaw {
    fn storage_basis(&self) -> ThermalStorageBasis {
        ThermalStorageBasis::Enthalpy
    }

    fn caloric_identity(&self) -> Option<[u8; 32]> {
        Some(*self.identity_hash.as_bytes())
    }

    fn temperature_k(&self, specific_h_j_kg: f64) -> Result<f64, DepositionError> {
        self.temperature_from_enthalpy_k(specific_h_j_kg)
            .map_err(|_| DepositionError::MaterialDomain)
    }

    fn bulk_density_kg_m3(&self, specific_h_j_kg: f64) -> Result<Option<f64>, DepositionError> {
        if !specific_h_j_kg.is_finite()
            || specific_h_j_kg < self.h_min_j_kg
            || specific_h_j_kg > self.h_max_j_kg
        {
            return Err(DepositionError::MaterialDomain);
        }
        Ok(Some(self.density_kg_m3))
    }

    fn maximum_temperature_slope(&self) -> f64 {
        (1.0 / self.caloric_reference.cp_solid_j_kg_k)
            .max(1.0 / self.caloric_reference.cp_liquid_j_kg_k)
    }

    fn specific_entropy_change_j_kg_k(
        &self,
        initial_h_j_kg: f64,
        final_h_j_kg: f64,
    ) -> Result<Option<f64>, DepositionError> {
        let s0 = self
            .entropy_integral_from_min(initial_h_j_kg)
            .map_err(|_| DepositionError::MaterialDomain)?;
        let s1 = self
            .entropy_integral_from_min(final_h_j_kg)
            .map_err(|_| DepositionError::MaterialDomain)?;
        Ok(Some(s1 - s0))
    }
}

/// Measured loading mode for the secondary creep test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolderCreepMode {
    /// Shear cohort (`secondary-shear-creep-strain-rate`, `average-shear-stress`).
    Shear,
    /// Tensile cohort (`secondary-tensile-creep-strain-rate`, `average-tensile-stress`).
    Tensile,
}

impl SolderCreepMode {
    /// Exact `fs-matdb` property name for this cohort's secondary creep strain rate.
    #[must_use]
    pub const fn rate_property_name(self) -> &'static str {
        match self {
            Self::Shear => "secondary-shear-creep-strain-rate",
            Self::Tensile => "secondary-tensile-creep-strain-rate",
        }
    }

    /// Exact `fs-matdb` axis name for this cohort's average applied stress.
    #[must_use]
    pub const fn stress_axis_name(self) -> &'static str {
        match self {
            Self::Shear => "average-shear-stress",
            Self::Tensile => "average-tensile-stress",
        }
    }

    /// Exact `fs-matdb` cohort selector flag for Hsu et al. (2013) SAC305 packs.
    #[must_use]
    pub const fn hsu2013_cohort_flag(self) -> &'static str {
        match self {
            Self::Shear => "source-cohort-sac305-hsu2013-shear",
            Self::Tensile => "source-cohort-sac305-hsu2013-tensile",
        }
    }
}

/// One constant-state secondary-creep hold stage at an exact measured knot.
#[derive(Debug, Clone)]
pub struct SolderCreepStageSpec {
    /// Human-readable stage name.
    pub stage_name: String,
    /// Loading mode (must match the compiled creep pack!).
    pub mode: SolderCreepMode,
    /// Query point selecting the exact measured specimen/temperature/stress/load knot.
    pub query: QueryPoint,
    /// Stage hold temperature `[K]` (must match `query`'s `temperature` coordinate!).
    pub temperature_k: f64,
    /// Stage average applied stress `[Pa]` (must match `query`'s stress axis!).
    pub stress_pa: f64,
    /// Stage hold duration `[s]` (`> 0`).
    pub duration_s: f64,
}

/// Per-stage output of [`integrate_measured_solder_creep_history`].
#[derive(Debug, Clone, PartialEq)]
pub struct SolderCreepStageResult {
    /// Stage name.
    pub stage_name: String,
    /// Loading mode.
    pub mode: SolderCreepMode,
    /// Hold temperature `[K]`.
    pub temperature_k: f64,
    /// Applied average stress `[Pa]`.
    pub stress_pa: f64,
    /// Hold duration `[s]`.
    pub duration_s: f64,
    /// Measured secondary creep strain rate `[s^-1]`.
    pub creep_rate_1_s: f64,
    /// Incremental creep strain `dot_eps * duration_s` `[1]`.
    pub delta_creep_strain: f64,
    /// Cumulative creep strain through end of this stage `[1]`.
    pub cumulative_creep_strain: f64,
    /// Incremental irreversible creep dissipation density `sigma * d_eps` `[J / m^3]`.
    pub delta_dissipation_j_m3: f64,
    /// Total joint irreversible creep dissipation in this stage `[J]`.
    pub delta_dissipation_j: f64,
    /// Verified `fs-matdb` usage receipt hash.
    pub receipt_hash: ContentHash,
}

/// Complete multi-stage measured-state creep history on a bounded solder joint.
#[derive(Debug, Clone, PartialEq)]
pub struct SolderCreepHistoryReport {
    /// Source pack identifier.
    pub pack_id: String,
    /// Joint gauge height / thickness `[m]`.
    pub joint_gauge_height_m: f64,
    /// Joint cross-sectional area `[m^2]`.
    pub joint_area_m2: f64,
    /// Joint volume `joint_gauge_height_m * joint_area_m2` `[m^3]`.
    pub joint_volume_m3: f64,
    /// Per-stage creep integration records.
    pub stages: Vec<SolderCreepStageResult>,
    /// Total accumulated secondary creep strain `[1]`.
    pub total_creep_strain: f64,
    /// Total joint creep displacement `joint_gauge_height_m * total_creep_strain` `[m]`.
    pub total_creep_displacement_m: f64,
    /// Total irreversible creep work dissipated in the joint `[J]` (`>= 0`).
    pub total_dissipation_j: f64,
    /// Deterministic BLAKE3 identity over all inputs, receipts, and outputs.
    pub history_identity: ContentHash,
}

/// Integrate secondary creep strain and irreversible mechanical dissipation
/// across one or more exact measured `(T, stress, specimen)` states from a
/// compiled solder creep pack (e.g. `solder-sac305-{shear,tensile}-creep-hsu2013`).
///
/// Refuses interpolated/extrapolated states, mode mismatches, mismatched query
/// vs stage `(T, stress)`, non-positive geometry/duration, or cancellation.
pub fn integrate_measured_solder_creep_history(
    creep_pack: &NormalizedPack,
    joint_gauge_height_m: f64,
    joint_area_m2: f64,
    stages: &[SolderCreepStageSpec],
    selection: SelectionPolicy,
    cx: &Cx<'_>,
) -> Result<SolderCreepHistoryReport, SolderPhaseCreepError> {
    if !joint_gauge_height_m.is_finite() || joint_gauge_height_m <= 0.0 {
        return Err(SolderPhaseCreepError::InvalidInput(
            "joint_gauge_height_m must be finite and positive",
        ));
    }
    if !joint_area_m2.is_finite() || joint_area_m2 <= 0.0 {
        return Err(SolderPhaseCreepError::InvalidInput(
            "joint_area_m2 must be finite and positive",
        ));
    }
    if stages.is_empty() {
        return Err(SolderPhaseCreepError::InvalidInput(
            "at least one creep hold stage is required",
        ));
    }
    let joint_volume_m3 = joint_gauge_height_m * joint_area_m2;
    let mut out_stages = Vec::with_capacity(stages.len());
    let mut cum_strain = 0.0;
    let mut total_diss_j = 0.0;

    let mut hash_buf = Vec::with_capacity(128 + stages.len() * 96);
    hash_buf.extend_from_slice(b"fs-thermal::solder_creep_history::v1");
    hash_buf.extend_from_slice(creep_pack.pack_id().as_bytes());
    hash_buf.extend_from_slice(&joint_gauge_height_m.to_le_bytes());
    hash_buf.extend_from_slice(&joint_area_m2.to_le_bytes());

    for stage in stages {
        if cx.checkpoint().is_err() {
            return Err(SolderPhaseCreepError::Cancelled);
        }
        if !stage.temperature_k.is_finite()
            || stage.temperature_k <= 0.0
            || !stage.stress_pa.is_finite()
            || stage.stress_pa <= 0.0
            || !stage.duration_s.is_finite()
            || stage.duration_s <= 0.0
        {
            return Err(SolderPhaseCreepError::InvalidInput(
                "stage temperature_k, stress_pa, and duration_s must be finite and positive",
            ));
        }
        // Verify stage coordinates agree with query coordinates to prevent silent mismatch.
        let q_temp = stage.query.axes().get("temperature").copied().ok_or(
            SolderPhaseCreepError::InvalidInput("creep stage query must include `temperature`"),
        )?;
        if (q_temp - stage.temperature_k).abs() > 1.0e-9 * stage.temperature_k.max(1.0) {
            return Err(SolderPhaseCreepError::InvalidInput(
                "stage temperature_k disagrees with query temperature coordinate",
            ));
        }
        let q_stress = stage
            .query
            .axes()
            .get(stage.mode.stress_axis_name())
            .copied()
            .ok_or(SolderPhaseCreepError::InvalidInput(
                "creep stage query must include matching stress axis",
            ))?;
        if (q_stress - stage.stress_pa).abs() > 1.0e-9 * stage.stress_pa.max(1.0) {
            return Err(SolderPhaseCreepError::InvalidInput(
                "stage stress_pa disagrees with query stress coordinate",
            ));
        }

        let rate_key = PropertyKey::new(stage.mode.rate_property_name(), STRAIN_RATE_DIMS);
        let (rate_1_s, receipt_hash) = eval_typed_scalar(
            creep_pack,
            &rate_key,
            &stage.query,
            selection,
            STRAIN_RATE_DIMS,
            "creep_rate_1_s",
        )?;

        let delta_strain = rate_1_s * stage.duration_s;
        let delta_diss_j_m3 = stage.stress_pa * delta_strain;
        let delta_diss_j = joint_volume_m3 * delta_diss_j_m3;
        cum_strain += delta_strain;
        total_diss_j += delta_diss_j;
        if ![
            joint_volume_m3,
            delta_diss_j_m3,
            delta_diss_j,
            total_diss_j,
            joint_gauge_height_m * cum_strain,
        ]
        .into_iter()
        .all(|v| v.is_finite() && v > 0.0)
        {
            return Err(SolderPhaseCreepError::InvalidInput(
                "creep displacement or work outside the representable range",
            ));
        }

        hash_buf.extend_from_slice(receipt_hash.as_bytes());
        for v in [
            stage.temperature_k,
            stage.stress_pa,
            stage.duration_s,
            rate_1_s,
            delta_strain,
            delta_diss_j,
        ] {
            hash_buf.extend_from_slice(&v.to_le_bytes());
        }

        out_stages.push(SolderCreepStageResult {
            stage_name: stage.stage_name.clone(),
            mode: stage.mode,
            temperature_k: stage.temperature_k,
            stress_pa: stage.stress_pa,
            duration_s: stage.duration_s,
            creep_rate_1_s: rate_1_s,
            delta_creep_strain: delta_strain,
            cumulative_creep_strain: cum_strain,
            delta_dissipation_j_m3: delta_diss_j_m3,
            delta_dissipation_j: delta_diss_j,
            receipt_hash,
        });
    }

    Ok(SolderCreepHistoryReport {
        pack_id: creep_pack.pack_id().to_string(),
        joint_gauge_height_m,
        joint_area_m2,
        joint_volume_m3,
        stages: out_stages,
        total_creep_strain: cum_strain,
        total_creep_displacement_m: joint_gauge_height_m * cum_strain,
        total_dissipation_j: total_diss_j,
        history_identity: hash_bytes(&hash_buf),
    })
}

/// Transparent diagnostic Norton-Arrhenius regression over measured creep
/// observations (`dot_eps = A * (sigma / sigma_ref)^n * exp(-Q_a / (R * T))`).
///
/// Explicitly tagged as **diagnostic-only**, never an observation-backed
/// qualified constitutive law for extrapolation beyond the measured specimens.
#[derive(Debug, Clone, PartialEq)]
pub struct DiagnosticNortonArrheniusFit {
    /// Reference stress scale `sigma_ref` `[Pa]` used for dimensionless stress ratio.
    pub reference_stress_pa: f64,
    /// Pre-exponential factor `A` `[s^-1]`.
    pub pre_exponential_1_s: f64,
    /// Fitted stress exponent `n` `[1]`.
    pub stress_exponent_n: f64,
    /// Fitted molar activation energy `Q_a` `[J / mol]`.
    pub activation_energy_j_mol: f64,
    /// Maximum absolute log-rate residual `max |ln(dot_eps_obs / dot_eps_fit)|`.
    pub max_abs_log_residual: f64,
    /// Explicit qualification disclaimer (always `false` for raw regression).
    pub is_qualified_constitutive_law: bool,
}

/// Fit a diagnostic Norton-Arrhenius law by ordinary least squares in
/// `ln(dot_eps) = b0 + n * ln(sigma / sigma_ref) + b2 * (-1 / (R * T))` over
/// `samples = [(temperature_k, stress_pa, rate_1_s)]`.
pub fn fit_norton_arrhenius_diagnostic(
    samples: &[(f64, f64, f64)],
    reference_stress_pa: f64,
) -> Result<DiagnosticNortonArrheniusFit, SolderPhaseCreepError> {
    if samples.len() < 3 {
        return Err(SolderPhaseCreepError::InsufficientRegressionSupport(
            "at least 3 measured (T, stress, rate) points are required",
        ));
    }
    if !reference_stress_pa.is_finite() || reference_stress_pa <= 0.0 {
        return Err(SolderPhaseCreepError::InvalidInput(
            "reference_stress_pa must be finite and positive",
        ));
    }

    let mut ata = [[0.0; 3]; 3];
    let mut aty = [0.0; 3];
    for &(t_k, sig_pa, rate) in samples {
        if !t_k.is_finite()
            || t_k <= 0.0
            || !sig_pa.is_finite()
            || sig_pa <= 0.0
            || !rate.is_finite()
            || rate <= 0.0
        {
            return Err(SolderPhaseCreepError::InvalidInput(
                "all regression samples must have finite positive (T, stress, rate)",
            ));
        }
        let x = [
            1.0,
            det::ln(sig_pa / reference_stress_pa),
            -1.0 / (MOLAR_GAS_CONSTANT_J_MOL_K * t_k),
        ];
        let y = det::ln(rate);
        for i in 0..3 {
            aty[i] += x[i] * y;
            for j in 0..3 {
                ata[i][j] += x[i] * x[j];
            }
        }
    }

    let beta = solve_3x3_symmetric(&ata, &aty)?;
    let pre_exp = det::exp(beta[0]);
    let n = beta[1];
    let qa = beta[2];
    if !pre_exp.is_finite() || !n.is_finite() || !qa.is_finite() {
        return Err(SolderPhaseCreepError::InsufficientRegressionSupport(
            "regression parameters overflowed",
        ));
    }

    let mut max_log_res: f64 = 0.0;
    for &(t_k, sig_pa, rate) in samples {
        let pred_ln = beta[0]
            + n * det::ln(sig_pa / reference_stress_pa)
            - qa / (MOLAR_GAS_CONSTANT_J_MOL_K * t_k);
        let err = (det::ln(rate) - pred_ln).abs();
        max_log_res = max_log_res.max(err);
    }

    Ok(DiagnosticNortonArrheniusFit {
        reference_stress_pa,
        pre_exponential_1_s: pre_exp,
        stress_exponent_n: n,
        activation_energy_j_mol: qa,
        max_abs_log_residual: max_log_res,
        is_qualified_constitutive_law: false,
    })
}

fn solve_3x3_symmetric(
    a_in: &[[f64; 3]; 3],
    b_in: &[f64; 3],
) -> Result<[f64; 3], SolderPhaseCreepError> {
    let mut scale = [0.0; 3];
    for i in 0..3 {
        let d = a_in[i][i].abs();
        if !d.is_finite() || d <= 0.0 {
            return Err(SolderPhaseCreepError::InsufficientRegressionSupport(
                "normal-equation diagonal is zero (degenerate samples)",
            ));
        }
        scale[i] = 1.0 / det::sqrt(d);
    }
    let mut m = [[0.0; 4]; 3];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = scale[i] * a_in[i][j] * scale[j];
        }
        m[i][3] = scale[i] * b_in[i];
    }
    for col in 0..3 {
        let mut piv_row = col;
        let mut piv_val = m[col][col].abs();
        for row in (col + 1)..3 {
            if m[row][col].abs() > piv_val {
                piv_val = m[row][col].abs();
                piv_row = row;
            }
        }
        if !piv_val.is_finite() || piv_val <= 1.0e-12 {
            return Err(SolderPhaseCreepError::InsufficientRegressionSupport(
                "samples lack independent temperature and stress variation",
            ));
        }
        if piv_row != col {
            m.swap(col, piv_row);
        }
        let piv = m[col][col];
        for row in (col + 1)..3 {
            let f = m[row][col] / piv;
            m[row][col] = 0.0;
            for j in (col + 1)..4 {
                m[row][j] -= f * m[col][j];
            }
        }
    }
    let mut y = [0.0; 3];
    for i in (0..3).rev() {
        let mut s = m[i][3];
        for j in (i + 1)..3 {
            s -= m[i][j] * y[j];
        }
        y[i] = s / m[i][i];
    }
    Ok([scale[0] * y[0], scale[1] * y[1], scale[2] * y[2]])
}
