//! Sourced PCB / conductor / adhesive / solder electrothermal assembly solver
//! (`frankensim-7sga6.5.8` / A08).
//!
//! Composes existing FrankenSim material, interface, and thermal owners without
//! duplicating databases or substituting placeholder constants:
//!
//! - **Coupled Joule heating + through-thickness layered conduction**
//!   ([`solve_pcb_electrothermal_assembly`]): resolves temperature-dependent
//!   electrical resistivity `rho_e(T)` (`[3, 1, -3, 0, -2, 0]` = `Ohm m`) for
//!   each declared series conductor / solder segment directly from its compiled
//!   [`fs_matdb::NormalizedPack`], enforces optional solidus ceiling claims
//!   (e.g. SAC305 `solidus-temperature`), computes `R_total(T)` and Joule power
//!   `P = I^2 * R_total(T)`, and iterates to self-consistent electrothermal
//!   equilibrium against [`crate::building_envelope::solve_steady_layered_wall`].
//! - **Ordered thermal contact interface binding**
//!   ([`resolve_thermal_contact_resistance`]): resolves
//!   `area-specific-thermal-contact-resistance` (`[0, -1, 3, 1, 0, 0]` =
//!   `m^2 K / W`) from an immutable [`fs_matdb::InterfaceSystemCard`], strictly
//!   enforcing ordered `surface_a` -> `surface_b` texture frame identity and
//!   medium/environment before plugging into
//!   [`crate::building_envelope::EnvelopeLayerSpec::contact_resistance_after_m2_k_w`].
//! - **Directional finite thermal expansion**
//!   ([`evaluate_rebased_directional_expansion`]): queries sourced directional
//!   finite strain curves (e.g. G-10CR normal vs warp relative to 293 K) and
//!   computes exact rebased thermal strain `(1 + eps(T)) / (1 + eps(T_ref)) - 1`
//!   without forcing `eps(T_ref) = 0` or inferring isotropy.

#![forbid(unsafe_code)]

use core::fmt;

use fs_blake3::{ContentHash, DomainHasher};
use fs_exec::Cx;
use fs_matdb::{
    InterfaceSystemCard, MatDbError, NormalizedPack, PropertyKey, QueryPoint, SelectionPolicy,
};
use fs_qty::{Dims, QuantitySpec, Temperature};

use crate::building_envelope::{
    BuildingEnvelopeError, EnvelopeLayerSpec, EnvelopeSolveConfig, SteadyEnvelopeSolution,
    WallFaceBoundary, solve_steady_layered_wall,
};

/// Exact SI dimensions for electrical resistivity `Ohm * m = m^3 kg s^-3 A^-2`.
pub const ELECTRICAL_RESISTIVITY_DIMS: Dims = Dims([3, 1, -3, 0, -2, 0]);

/// Exact SI dimensions for area-specific thermal contact resistance
/// `m^2 K / W = kg^-1 s^3 K`.
pub const THERMAL_CONTACT_RESISTANCE_DIMS: Dims = Dims([0, -1, 3, 1, 0, 0]);

/// Exact SI dimensions for area-specific electrical contact resistance
/// `Ohm * m^2 = m^4 kg s^-3 A^-2`.
pub const ELECTRICAL_CONTACT_RESISTANCE_DIMS: Dims = Dims([4, 1, -3, 0, -2, 0]);

/// Canonical interface property name for area-specific thermal contact resistance.
pub const THERMAL_CONTACT_RESISTANCE_PROPERTY: &str = "area-specific-thermal-contact-resistance";

/// Typed refusal surface for sourced PCB electrothermal assembly calculations.
#[derive(Debug, Clone, PartialEq)]
pub enum PcbElectrothermalError {
    /// Invalid geometry, current, or solver configuration.
    InvalidInput(&'static str),
    /// Underlying `fs-matdb` claim query, domain, or receipt refusal.
    MatDb {
        /// Component / segment label.
        component: String,
        /// Property queried.
        property: String,
        /// Temperature [K] evaluated, if applicable.
        temperature_k: Option<f64>,
        /// Underlying `fs-matdb` refusal reason.
        reason: String,
    },
    /// Underlying thermal stackup solver refused (out-of-domain `k(T)`, invalid
    /// layer, cancellation, or non-convergence).
    Thermal(BuildingEnvelopeError),
    /// Ordered interface `surface_a` or `surface_b` disagreed with expected
    /// counterface identity (including swapped `A <-> B` order).
    CounterfaceMismatch {
        /// Role that disagreed (`"surface_a"` or `"surface_b"`).
        role: &'static str,
        /// Expected texture frame identity.
        expected: String,
        /// Observed texture frame identity on the card.
        observed: String,
    },
    /// Ordered interface medium disagreed with expected medium.
    MediumMismatch {
        /// Expected medium token.
        expected: String,
        /// Observed medium token.
        observed: String,
    },
    /// Solved conductor/joint temperature reached or exceeded a declared solidus
    /// or melting ceiling (refused rather than extrapolating through melt).
    SolidusExceeded {
        /// Segment label (e.g. `"sac305-solder-joint"`).
        segment: String,
        /// Solved segment temperature [K].
        temperature_k: f64,
        /// Source-declared solidus ceiling [K].
        solidus_k: f64,
    },
    /// Coupled electrothermal fixed-point iteration did not converge within
    /// configured tolerance and iteration budget (e.g. thermal runaway).
    CoupledNonConvergence {
        /// Iterations executed.
        iterations: usize,
        /// Last temperature update magnitude [K].
        last_delta_k: f64,
        /// Requested convergence tolerance [K].
        tolerance_k: f64,
    },
    /// Dimension mismatch on a resolved electrical or expansion property.
    DimensionsMismatch {
        /// Component label.
        component: String,
        /// Property name.
        property: String,
        /// Expected SI dimensions.
        expected: Dims,
        /// Observed SI dimensions.
        observed: Dims,
    },
    /// Non-finite or non-positive physical quantity evaluated from a pack.
    NonPositiveProperty {
        /// Component label.
        component: String,
        /// Property name.
        property: String,
        /// Observed value.
        value: f64,
    },
}

impl fmt::Display for PcbElectrothermalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "PCB electrothermal invalid input: {msg}"),
            Self::MatDb {
                component,
                property,
                temperature_k,
                reason,
            } => write!(
                f,
                "PCB electrothermal material refusal on '{component}' property '{property}' (T={temperature_k:?} K): {reason}"
            ),
            Self::Thermal(err) => write!(f, "PCB electrothermal thermal stackup error: {err}"),
            Self::CounterfaceMismatch {
                role,
                expected,
                observed,
            } => write!(
                f,
                "PCB interface {role} mismatch: expected '{expected}', observed '{observed}'"
            ),
            Self::MediumMismatch { expected, observed } => write!(
                f,
                "PCB interface medium mismatch: expected '{expected}', observed '{observed}'"
            ),
            Self::SolidusExceeded {
                segment,
                temperature_k,
                solidus_k,
            } => write!(
                f,
                "segment '{segment}' reached {temperature_k:.3} K >= declared solidus {solidus_k:.3} K; melt/reflow is outside model scope"
            ),
            Self::CoupledNonConvergence {
                iterations,
                last_delta_k,
                tolerance_k,
            } => write!(
                f,
                "coupled electrothermal iteration failed to converge in {iterations} steps (|dT|={last_delta_k:.3e} K > {tolerance_k:.3e} K)"
            ),
            Self::DimensionsMismatch {
                component,
                property,
                expected,
                observed,
            } => write!(
                f,
                "dimensions mismatch on '{component}' '{property}': expected {expected:?}, observed {observed:?}"
            ),
            Self::NonPositiveProperty {
                component,
                property,
                value,
            } => write!(
                f,
                "nonpositive or nonfinite value {value} for '{component}' '{property}'"
            ),
        }
    }
}

impl std::error::Error for PcbElectrothermalError {}

impl From<BuildingEnvelopeError> for PcbElectrothermalError {
    fn from(value: BuildingEnvelopeError) -> Self {
        Self::Thermal(value)
    }
}

fn require(ok: bool, msg: &'static str) -> Result<(), PcbElectrothermalError> {
    if ok {
        Ok(())
    } else {
        Err(PcbElectrothermalError::InvalidInput(msg))
    }
}

fn hash_f64(h: &mut DomainHasher, v: f64) {
    h.update(&v.to_bits().to_le_bytes());
}

fn hash_str(h: &mut DomainHasher, s: &str) {
    h.update(&(s.len() as u64).to_le_bytes());
    h.update(s.as_bytes());
}

fn query_at_temp(
    base: &QueryPoint,
    temperature_axis: &Option<(String, Option<QuantitySpec>)>,
    temperature_k: f64,
    component: &str,
    property: &str,
) -> Result<QueryPoint, PcbElectrothermalError> {
    let mut point = base.clone();
    if let Some((axis, maybe_spec)) = temperature_axis {
        point = match maybe_spec {
            Some(spec) => point.with_quantity(axis.as_str(), *spec, temperature_k),
            None => point.with(axis.as_str(), temperature_k),
        }
        .map_err(|err: MatDbError| PcbElectrothermalError::MatDb {
            component: component.to_owned(),
            property: property.to_owned(),
            temperature_k: Some(temperature_k),
            reason: err.to_string(),
        })?;
    }
    Ok(point)
}

// ============================================================================
// 1. Ordered Thermal Contact Interface Resolution
// ============================================================================

/// Verified area-specific thermal contact resistance resolved from an immutable
/// ordered [`InterfaceSystemCard`].
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedThermalContactInterface {
    /// Interface card identity.
    pub card_identity: ContentHash,
    /// Ordered surface A texture frame identity.
    pub surface_a_texture: String,
    /// Ordered surface B texture frame identity.
    pub surface_b_texture: String,
    /// Declared contact medium.
    pub medium: String,
    /// Verified area-specific thermal contact resistance `[m^2 K / W]`.
    pub resistance_m2_k_w: f64,
    /// Verified property-usage receipt hash.
    pub receipt_hash: ContentHash,
}

/// Resolve `area-specific-thermal-contact-resistance` from an ordered
/// [`InterfaceSystemCard`], strictly enforcing ordered `surface_a` -> `surface_b`
/// texture identities, contact medium, exact SI dimensions, and receipt validity.
pub fn resolve_thermal_contact_resistance(
    card: &InterfaceSystemCard,
    expected_surface_a_texture: &str,
    expected_surface_b_texture: &str,
    expected_medium: &str,
    point: &QueryPoint,
    selection: SelectionPolicy,
) -> Result<ResolvedThermalContactInterface, PcbElectrothermalError> {
    require(
        !expected_surface_a_texture.is_empty() && !expected_surface_b_texture.is_empty(),
        "ordered surface texture ids must be nonempty",
    )?;
    if card.surface_a().texture_frame != expected_surface_a_texture {
        return Err(PcbElectrothermalError::CounterfaceMismatch {
            role: "surface_a",
            expected: expected_surface_a_texture.to_owned(),
            observed: card.surface_a().texture_frame.clone(),
        });
    }
    if card.surface_b().texture_frame != expected_surface_b_texture {
        return Err(PcbElectrothermalError::CounterfaceMismatch {
            role: "surface_b",
            expected: expected_surface_b_texture.to_owned(),
            observed: card.surface_b().texture_frame.clone(),
        });
    }
    if card.medium() != expected_medium {
        return Err(PcbElectrothermalError::MediumMismatch {
            expected: expected_medium.to_owned(),
            observed: card.medium().to_owned(),
        });
    }

    let key = PropertyKey::new(
        THERMAL_CONTACT_RESISTANCE_PROPERTY,
        THERMAL_CONTACT_RESISTANCE_DIMS,
    );
    let answer = card
        .claims()
        .query_typed(&key, point, selection)
        .map_err(|err| PcbElectrothermalError::MatDb {
            component: format!("{expected_surface_a_texture}->{expected_surface_b_texture}"),
            property: THERMAL_CONTACT_RESISTANCE_PROPERTY.to_owned(),
            temperature_k: point.axes().get("T").copied(),
            reason: err.to_string(),
        })?;
    card.claims()
        .verify_receipt(&answer.receipt)
        .map_err(|err| PcbElectrothermalError::MatDb {
            component: format!("{expected_surface_a_texture}->{expected_surface_b_texture}"),
            property: THERMAL_CONTACT_RESISTANCE_PROPERTY.to_owned(),
            temperature_k: point.axes().get("T").copied(),
            reason: err.to_string(),
        })?;
    let sample = &answer.evidence.value;
    if sample.dims != THERMAL_CONTACT_RESISTANCE_DIMS {
        return Err(PcbElectrothermalError::DimensionsMismatch {
            component: expected_surface_a_texture.to_owned(),
            property: THERMAL_CONTACT_RESISTANCE_PROPERTY.to_owned(),
            expected: THERMAL_CONTACT_RESISTANCE_DIMS,
            observed: sample.dims,
        });
    }
    if !sample.value.is_finite() || sample.value <= 0.0 {
        return Err(PcbElectrothermalError::NonPositiveProperty {
            component: expected_surface_a_texture.to_owned(),
            property: THERMAL_CONTACT_RESISTANCE_PROPERTY.to_owned(),
            value: sample.value,
        });
    }
    Ok(ResolvedThermalContactInterface {
        card_identity: card.content_hash(),
        surface_a_texture: expected_surface_a_texture.to_owned(),
        surface_b_texture: expected_surface_b_texture.to_owned(),
        medium: expected_medium.to_owned(),
        resistance_m2_k_w: sample.value,
        receipt_hash: answer.receipt.content_hash(),
    })
}

// ============================================================================
// 2. Coupled Electrothermal PCB Conductor + Solder + Stackup Solver
// ============================================================================

/// One series electrical conductor or solder joint segment carrying current `I`
/// on the heated face of the PCB assembly.
#[derive(Clone, Debug)]
pub struct ConductorSegmentSpec {
    /// Human-readable segment name (e.g. `"copper-trace"`, `"sac305-solder-joint"`).
    pub name: String,
    /// Current path length [m].
    pub length_m: f64,
    /// Cross-sectional area perpendicular to current [m^2].
    pub cross_section_area_m2: f64,
    /// Compiled `fs-matdb` pack supplying `electrical_resistivity` (and optional solidus).
    pub pack: NormalizedPack,
    /// Resistivity property key (exact SI dims [`ELECTRICAL_RESISTIVITY_DIMS`]).
    pub resistivity_key: PropertyKey,
    /// Optional solidus / melt ceiling property key (exact SI dims `Temperature::DIMS`).
    pub solidus_key: Option<PropertyKey>,
    /// Fixed query coordinates (grade, alloy, pressure flags, etc.).
    pub base_query: QueryPoint,
    /// Optional temperature axis substituted at each Picard iteration.
    pub temperature_axis: Option<(String, Option<QuantitySpec>)>,
    /// Claim selection policy.
    pub selection: SelectionPolicy,
}

/// Evaluated state of one series conductor segment at the converged assembly
/// temperature.
#[derive(Clone, Debug, PartialEq)]
pub struct ConductorSegmentResult {
    /// Segment name.
    pub name: String,
    /// Source pack id.
    pub pack_id: String,
    /// Source pack content hash.
    pub pack_hash: ContentHash,
    /// Verified resistivity receipt hash at converged temperature.
    pub resistivity_receipt_hash: ContentHash,
    /// Evaluated temperature [K].
    pub temperature_k: f64,
    /// Evaluated electrical resistivity `rho_e(T)` [Ohm m].
    pub resistivity_ohm_m: f64,
    /// Segment electrical resistance `rho_e * L / A` [Ohm].
    pub resistance_ohm: f64,
    /// Segment Joule heating power `I^2 * R` [W].
    pub joule_power_w: f64,
    /// Optional verified solidus ceiling [K] and thermal margin `T_solidus - T` [K].
    pub solidus_margin_k: Option<(f64, f64)>,
}

/// Configuration for coupled electrothermal fixed-point convergence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ElectrothermalSolveConfig {
    /// Maximum coupled electrothermal Picard iterations (`>= 1`).
    pub max_coupled_iterations: usize,
    /// Convergence tolerance on trace temperature update `|T^{k+1} - T^k|` [K].
    pub temperature_tolerance_k: f64,
    /// Under-relaxation factor in `(0, 1]` (default `1.0`).
    pub relaxation: f64,
    /// Inner steady layered conduction solver configuration.
    pub thermal_config: EnvelopeSolveConfig,
}

impl Default for ElectrothermalSolveConfig {
    fn default() -> Self {
        Self {
            max_coupled_iterations: 64,
            temperature_tolerance_k: 1.0e-11,
            relaxation: 1.0,
            thermal_config: EnvelopeSolveConfig::default(),
        }
    }
}

/// Complete coupled electrothermal equilibrium solution for a sourced PCB
/// conductor / solder / adhesive / dielectric assembly.
#[derive(Clone, Debug, PartialEq)]
pub struct PcbElectrothermalSolution {
    /// Applied DC / RMS current [A].
    pub current_a: f64,
    /// Heated pad / thermal footprint area [m^2].
    pub thermal_footprint_area_m2: f64,
    /// Initial trace temperature guess [K].
    pub initial_temperature_guess_k: f64,
    /// Converged conductor / top-surface temperature [K].
    pub trace_temperature_k: f64,
    /// Cold-side (heatsink / bottom board face) surface temperature [K].
    pub cold_surface_temperature_k: f64,
    /// Total temperature rise across the board + interfaces (`T_trace - T_cold`) [K].
    pub stackup_delta_t_k: f64,
    /// Total electrical resistance across all series segments [Ohm].
    pub total_electrical_resistance_ohm: f64,
    /// Total voltage drop `I * R_total` [V].
    pub total_voltage_drop_v: f64,
    /// Total electrical Joule power `I^2 * R_total` [W].
    pub total_joule_power_w: f64,
    /// Thermal heat flux injected at the top of the stackup `P_joule / A_thermal` [W/m^2].
    pub top_heat_flux_w_m2: f64,
    /// Total thermal power exiting the cold sink face [W].
    pub sink_heat_rejection_w: f64,
    /// Relative electrothermal energy balance residual `|P_joule - Q_sink| / max(P_joule, 1e-30)`.
    pub relative_electrothermal_balance_err: f64,
    /// Per-segment resolved electrical results and provenance hashes.
    pub segments: Vec<ConductorSegmentResult>,
    /// Underlying steady multi-layer conduction solution from `building_envelope`.
    pub thermal: SteadyEnvelopeSolution,
    /// Number of outer coupled iterations executed.
    pub coupled_iterations: usize,
    /// Final outer temperature update `|T^{k+1} - T^k|` [K].
    pub final_temperature_delta_k: f64,
    /// Content hash chaining all conductor + thermal pack identities and state.
    pub solution_identity: ContentHash,
}

fn eval_segment(
    seg: &ConductorSegmentSpec,
    temperature_k: f64,
    current_a: f64,
) -> Result<ConductorSegmentResult, PcbElectrothermalError> {
    require(
        seg.length_m.is_finite() && seg.length_m > 0.0,
        "positive finite conductor segment length required",
    )?;
    require(
        seg.cross_section_area_m2.is_finite() && seg.cross_section_area_m2 > 0.0,
        "positive finite conductor cross-sectional area required",
    )?;
    if seg.resistivity_key.dims() != ELECTRICAL_RESISTIVITY_DIMS {
        return Err(PcbElectrothermalError::DimensionsMismatch {
            component: seg.name.clone(),
            property: seg.resistivity_key.name().to_owned(),
            expected: ELECTRICAL_RESISTIVITY_DIMS,
            observed: seg.resistivity_key.dims(),
        });
    }

    let point = query_at_temp(
        &seg.base_query,
        &seg.temperature_axis,
        temperature_k,
        &seg.name,
        seg.resistivity_key.name(),
    )?;
    let answer = seg
        .pack
        .claims()
        .query_typed(&seg.resistivity_key, &point, seg.selection)
        .map_err(|err| PcbElectrothermalError::MatDb {
            component: seg.name.clone(),
            property: seg.resistivity_key.name().to_owned(),
            temperature_k: Some(temperature_k),
            reason: err.to_string(),
        })?;
    seg.pack
        .claims()
        .verify_receipt(&answer.receipt)
        .map_err(|err| PcbElectrothermalError::MatDb {
            component: seg.name.clone(),
            property: seg.resistivity_key.name().to_owned(),
            temperature_k: Some(temperature_k),
            reason: err.to_string(),
        })?;
    let rho_e = answer.evidence.value.value;
    if !rho_e.is_finite() || rho_e <= 0.0 {
        return Err(PcbElectrothermalError::NonPositiveProperty {
            component: seg.name.clone(),
            property: seg.resistivity_key.name().to_owned(),
            value: rho_e,
        });
    }

    let solidus_margin_k = if let Some(sol_key) = &seg.solidus_key {
        if sol_key.dims() != Temperature::DIMS {
            return Err(PcbElectrothermalError::DimensionsMismatch {
                component: seg.name.clone(),
                property: sol_key.name().to_owned(),
                expected: Temperature::DIMS,
                observed: sol_key.dims(),
            });
        }
        let sol_ans = seg
            .pack
            .claims()
            .query_typed(sol_key, &seg.base_query, seg.selection)
            .map_err(|err| PcbElectrothermalError::MatDb {
                component: seg.name.clone(),
                property: sol_key.name().to_owned(),
                temperature_k: Some(temperature_k),
                reason: err.to_string(),
            })?;
        seg.pack
            .claims()
            .verify_receipt(&sol_ans.receipt)
            .map_err(|err| PcbElectrothermalError::MatDb {
                component: seg.name.clone(),
                property: sol_key.name().to_owned(),
                temperature_k: Some(temperature_k),
                reason: err.to_string(),
            })?;
        let solidus_k = sol_ans.evidence.value.value;
        if !solidus_k.is_finite() || solidus_k <= 0.0 {
            return Err(PcbElectrothermalError::NonPositiveProperty {
                component: seg.name.clone(),
                property: sol_key.name().to_owned(),
                value: solidus_k,
            });
        }
        if temperature_k >= solidus_k {
            return Err(PcbElectrothermalError::SolidusExceeded {
                segment: seg.name.clone(),
                temperature_k,
                solidus_k,
            });
        }
        Some((solidus_k, solidus_k - temperature_k))
    } else {
        None
    };

    let resistance_ohm = rho_e * (seg.length_m / seg.cross_section_area_m2);
    let joule_power_w = (current_a * current_a) * resistance_ohm;
    require(
        resistance_ohm.is_finite() && joule_power_w.is_finite(),
        "unrepresentable electrical resistance or Joule power",
    )?;

    Ok(ConductorSegmentResult {
        name: seg.name.clone(),
        pack_id: seg.pack.pack_id().to_owned(),
        pack_hash: seg.pack.content_hash(),
        resistivity_receipt_hash: answer.receipt.content_hash(),
        temperature_k,
        resistivity_ohm_m: rho_e,
        resistance_ohm,
        joule_power_w,
        solidus_margin_k,
    })
}

/// Solve a coupled steady electrothermal PCB assembly: series conductor/solder
/// Joule heating `P(T) = I^2 * R(T)` injecting heat through a sourced
/// multi-layer thermal stackup (solder / cured adhesive / FR-4 or G-10CR
/// laminate / ordered thermal contact interfaces) into a declared cold-side
/// sink boundary.
pub fn solve_pcb_electrothermal_assembly(
    segments: &[ConductorSegmentSpec],
    current_a: f64,
    thermal_layers: &[EnvelopeLayerSpec],
    thermal_footprint_area_m2: f64,
    cold_boundary: WallFaceBoundary,
    initial_temperature_guess_k: f64,
    config: ElectrothermalSolveConfig,
    cx: &Cx<'_>,
) -> Result<PcbElectrothermalSolution, PcbElectrothermalError> {
    require(!segments.is_empty(), "at least one conductor segment is required")?;
    require(
        current_a.is_finite() && current_a >= 0.0,
        "nonnegative finite current_a required",
    )?;
    require(
        thermal_footprint_area_m2.is_finite() && thermal_footprint_area_m2 > 0.0,
        "positive finite thermal footprint area required",
    )?;
    require(
        initial_temperature_guess_k.is_finite() && initial_temperature_guess_k > 0.0,
        "positive finite initial temperature guess required",
    )?;
    require(
        config.max_coupled_iterations >= 1
            && config.temperature_tolerance_k.is_finite()
            && config.temperature_tolerance_k > 0.0
            && config.relaxation.is_finite()
            && config.relaxation > 0.0
            && config.relaxation <= 1.0,
        "invalid coupled electrothermal solver configuration",
    )?;

    let mut t_trace = initial_temperature_guess_k;
    let mut last_delta = f64::INFINITY;
    let mut converged_iters = 0usize;
    let mut final_segments = Vec::new();
    let mut final_thermal: Option<SteadyEnvelopeSolution> = None;

    for iter in 1..=config.max_coupled_iterations {
        cx.checkpoint()
            .map_err(|_| PcbElectrothermalError::Thermal(BuildingEnvelopeError::Cancelled))?;

        let mut seg_results = Vec::with_capacity(segments.len());
        let mut p_total = 0.0;
        for seg in segments {
            let res = eval_segment(seg, t_trace, current_a)?;
            p_total += res.joule_power_w;
            seg_results.push(res);
        }
        let q_top = p_total / thermal_footprint_area_m2;
        require(q_top.is_finite(), "unrepresentable top heat flux")?;

        let thermal_sol = solve_steady_layered_wall(
            thermal_layers,
            thermal_footprint_area_m2,
            WallFaceBoundary::HeatFlux {
                inward_flux_w_m2: q_top,
            },
            cold_boundary,
            &config.thermal_config,
            cx,
        )?;
        let t_new_raw = thermal_sol.indoor_surface_temp_k;
        let delta = (t_new_raw - t_trace).abs();
        last_delta = delta;
        converged_iters = iter;

        if delta <= config.temperature_tolerance_k {
            // Re-evaluate all segments at the final converged surface temperature
            // so receipts, solidus margins, and R(T) match `t_new_raw` exactly.
            let mut exact_segs = Vec::with_capacity(segments.len());
            for seg in segments {
                exact_segs.push(eval_segment(seg, t_new_raw, current_a)?);
            }
            t_trace = t_new_raw;
            final_segments = exact_segs;
            final_thermal = Some(thermal_sol);
            break;
        }
        t_trace = t_trace + config.relaxation * (t_new_raw - t_trace);
    }

    let Some(thermal) = final_thermal else {
        return Err(PcbElectrothermalError::CoupledNonConvergence {
            iterations: converged_iters,
            last_delta_k: last_delta,
            tolerance_k: config.temperature_tolerance_k,
        });
    };

    let total_electrical_resistance_ohm: f64 =
        final_segments.iter().map(|s| s.resistance_ohm).sum();
    let total_joule_power_w: f64 = final_segments.iter().map(|s| s.joule_power_w).sum();
    let total_voltage_drop_v = current_a * total_electrical_resistance_ohm;
    let top_heat_flux_w_m2 = total_joule_power_w / thermal_footprint_area_m2;
    let sink_heat_rejection_w = thermal.outdoor_flux_w_m2 * thermal_footprint_area_m2;
    let relative_electrothermal_balance_err =
        (total_joule_power_w - sink_heat_rejection_w).abs() / total_joule_power_w.abs().max(1.0e-30);

    let mut h = DomainHasher::new("org.frankensim.fs-thermal.pcb-electrothermal-solution.v1");
    hash_f64(&mut h, current_a);
    hash_f64(&mut h, thermal_footprint_area_m2);
    hash_f64(&mut h, t_trace);
    hash_f64(&mut h, total_electrical_resistance_ohm);
    hash_f64(&mut h, total_joule_power_w);
    for seg in &final_segments {
        hash_str(&mut h, &seg.name);
        h.update(seg.pack_hash.as_bytes());
        h.update(seg.resistivity_receipt_hash.as_bytes());
        hash_f64(&mut h, seg.resistance_ohm);
    }
    for layer in thermal_layers {
        hash_str(&mut h, &layer.name);
        h.update(layer.pack.content_hash().as_bytes());
    }

    Ok(PcbElectrothermalSolution {
        current_a,
        thermal_footprint_area_m2,
        initial_temperature_guess_k,
        trace_temperature_k: t_trace,
        cold_surface_temperature_k: thermal.outdoor_surface_temp_k,
        stackup_delta_t_k: t_trace - thermal.outdoor_surface_temp_k,
        total_electrical_resistance_ohm,
        total_voltage_drop_v,
        total_joule_power_w,
        top_heat_flux_w_m2,
        sink_heat_rejection_w,
        relative_electrothermal_balance_err,
        segments: final_segments,
        thermal,
        coupled_iterations: converged_iters,
        final_temperature_delta_k: last_delta,
        solution_identity: h.finalize(),
    })
}

// ============================================================================
// 3. Directional Finite Thermal Expansion Evaluation (Rebased Exactly)
// ============================================================================

/// Result of evaluating a sourced directional finite thermal expansion curve
/// between `t_ref_k` and `t_eval_k`.
#[derive(Clone, Debug, PartialEq)]
pub struct DirectionalExpansionResult {
    /// Pack id and content hash.
    pub pack_id: String,
    /// Content hash of the source pack.
    pub pack_hash: ContentHash,
    /// Property name queried (e.g. `"linear-expansion-normal-relative-to-293k"`).
    pub property: String,
    /// Reference temperature [K].
    pub t_ref_k: f64,
    /// Target evaluation temperature [K].
    pub t_eval_k: f64,
    /// Raw source strain value at `t_ref_k`.
    pub raw_strain_at_ref: f64,
    /// Raw source strain value at `t_eval_k`.
    pub raw_strain_at_eval: f64,
    /// Exact rebased finite thermal strain `(1 + eps(T)) / (1 + eps(T_ref)) - 1`.
    pub rebased_strain: f64,
    /// Secant mean CTE over `[t_ref_k, t_eval_k]` [1/K] (`0.0` if `t_eval_k == t_ref_k`).
    pub secant_cte_per_k: f64,
    /// Verified receipts at `(t_ref_k, t_eval_k)`.
    pub receipt_hashes: [ContentHash; 2],
}

/// Evaluate a dimensionless finite relative-length-change curve `eps(T)` at
/// `t_ref_k` and `t_eval_k` and rebase exactly via
/// `(1 + eps(t_eval_k)) / (1 + eps(t_ref_k)) - 1`.
///
/// Preserves nonzero fit residuals at the nominal reference temperature and
/// refuses out-of-domain temperatures or wrong dimensions.
pub fn evaluate_rebased_directional_expansion(
    pack: &NormalizedPack,
    property_name: &str,
    base_query: &QueryPoint,
    temperature_axis: (&str, Option<QuantitySpec>),
    t_ref_k: f64,
    t_eval_k: f64,
    selection: SelectionPolicy,
) -> Result<DirectionalExpansionResult, PcbElectrothermalError> {
    require(
        t_ref_k.is_finite() && t_ref_k > 0.0 && t_eval_k.is_finite() && t_eval_k > 0.0,
        "positive finite reference and evaluation temperatures required",
    )?;
    let key = PropertyKey::new(property_name, Dims::NONE);
    let axis = Some((temperature_axis.0.to_owned(), temperature_axis.1));
    let q_ref = query_at_temp(base_query, &axis, t_ref_k, pack.pack_id(), property_name)?;
    let q_eval = query_at_temp(base_query, &axis, t_eval_k, pack.pack_id(), property_name)?;

    let ans_ref = pack
        .claims()
        .query_typed(&key, &q_ref, selection)
        .map_err(|err| PcbElectrothermalError::MatDb {
            component: pack.pack_id().to_owned(),
            property: property_name.to_owned(),
            temperature_k: Some(t_ref_k),
            reason: err.to_string(),
        })?;
    pack.claims()
        .verify_receipt(&ans_ref.receipt)
        .map_err(|err| PcbElectrothermalError::MatDb {
            component: pack.pack_id().to_owned(),
            property: property_name.to_owned(),
            temperature_k: Some(t_ref_k),
            reason: err.to_string(),
        })?;

    let ans_eval = pack
        .claims()
        .query_typed(&key, &q_eval, selection)
        .map_err(|err| PcbElectrothermalError::MatDb {
            component: pack.pack_id().to_owned(),
            property: property_name.to_owned(),
            temperature_k: Some(t_eval_k),
            reason: err.to_string(),
        })?;
    pack.claims()
        .verify_receipt(&ans_eval.receipt)
        .map_err(|err| PcbElectrothermalError::MatDb {
            component: pack.pack_id().to_owned(),
            property: property_name.to_owned(),
            temperature_k: Some(t_eval_k),
            reason: err.to_string(),
        })?;

    let eps_ref = ans_ref.evidence.value.value;
    let eps_eval = ans_eval.evidence.value.value;
    let denom = 1.0 + eps_ref;
    require(
        eps_ref.is_finite() && eps_eval.is_finite() && denom > 0.0,
        "invalid finite expansion strain value",
    )?;
    let rebased = (eps_eval - eps_ref) / denom;
    let dt = t_eval_k - t_ref_k;
    let secant_cte_per_k = if dt.abs() > 0.0 { rebased / dt } else { 0.0 };

    Ok(DirectionalExpansionResult {
        pack_id: pack.pack_id().to_owned(),
        pack_hash: pack.content_hash(),
        property: property_name.to_owned(),
        t_ref_k,
        t_eval_k,
        raw_strain_at_ref: eps_ref,
        raw_strain_at_eval: eps_eval,
        rebased_strain: rebased,
        secant_cte_per_k,
        receipt_hashes: [
            ans_ref.receipt.content_hash(),
            ans_eval.receipt.content_hash(),
        ],
    })
}
