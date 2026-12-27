//! Multi-layer 1-D building-envelope heat conduction driven directly by
//! compiled `fs-matdb::NormalizedPack` material cards (`frankensim-7sga6.4.14.2`,
//! B14b).
//!
//! # Physics & Data-Authority Contract
//!
//! - **Steady-state conduction** (`solve_steady_layered_wall`) requires ONLY a
//!   valid thermal conductivity claim (`thermal_conductivity`,
//!   `local_conductivity`, or another caller-declared conductivity property with
//!   exact SI dimensions `[1, 1, -3, -1, 0, 0]` = `W/(m K)`) at every cell state.
//!   A pack that declares conductivity without heat capacity (such as a thermal
//!   insulation product datasheet declaring `k` by thickness) succeeds in steady
//!   mode and never invents a missing `cp`.
//! - **Transient conduction** (`solve_transient_layered_wall` and
//!   [`LayeredWallComponent`]) additionally requires compatible volumetric heat
//!   capacity (`volumetric_capacity` `[−1, 1, −2, −1, 0, 0]` or `density`
//!   `[−3, 1, 0, 0, 0, 0]` paired with `specific_heat_capacity` / `specific_heat`
//!   `[2, 0, −2, −1, 0, 0]`) across the ENTIRE solved temperature trajectory. If
//!   any layer lacks heat capacity, or if any cell leaves its compiled pack's
//!   declared temperature/moisture/thickness `ValidityDomain`, the solver
//!   refuses with a typed [`BuildingEnvelopeError`].
//! - **Exact interface flux continuity:** adjacent finite cells across a layer
//!   boundary share the exact series harmonic face conductance
//!   `G = A / (dx_L / (2 k_L) + R_contact + dx_R / (2 k_R))`, so heat flux
//!   leaving layer `i` equals heat flux entering layer `i + 1` to solver
//!   precision even across 50x conductivity jumps.
//! - **Conservation & determinism:** transient stepping uses L-stable 2-stage
//!   SDIRK2 (`fs_time::SDIRK2_GAMMA`) in cancellation-free increment form with
//!   exact telescoping flux balance, deterministic arithmetic (zero `.powi`,
//!   `.powf`, or `.mul_add`), and `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use core::fmt;
use core::num::NonZeroUsize;

use fs_blake3::ContentHash;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_exec::{Cancelled, Cx};
use fs_la::tridiagonal::TridiagonalWorkspace;
use fs_matdb::{NormalizedPack, PropertyKey, QueryPoint, SelectionPolicy};
use fs_ports::StableId;
use fs_ports::component::{
    Class, Component, EndOfStep, PortRole, PortSpec, PortTangent, Proposal, Receipt,
};
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_qty::{Dims, QuantitySpec};
use fs_time::SDIRK2_GAMMA;

/// Hard upper bound on total 1-D finite cells across all envelope layers.
pub const MAX_ENVELOPE_CELLS: usize = 2_048;

/// Hard upper bound on finite cells inside [`LayeredWallComponent`], enabling
/// zero-allocation stack-resident Thomas solves in `propose`, `jvp`, and `vjp`.
pub const MAX_COMPONENT_CELLS: usize = 64;

/// Exact SI dimensions for thermal conductivity `W / (m K) = m kg s^-3 K^-1`.
pub const THERMAL_CONDUCTIVITY_DIMS: Dims = Dims([1, 1, -3, -1, 0, 0]);

/// Exact SI dimensions for volumetric heat capacity `J / (m^3 K) = m^-1 kg s^-2 K^-1`.
pub const VOLUMETRIC_CAPACITY_DIMS: Dims = Dims([-1, 1, -2, -1, 0, 0]);

/// Exact SI dimensions for mass density `kg / m^3 = m^-3 kg`.
pub const DENSITY_DIMS: Dims = Dims([-3, 1, 0, 0, 0, 0]);

/// Exact SI dimensions for specific heat capacity `J / (kg K) = m^2 s^-2 K^-1`.
pub const SPECIFIC_HEAT_DIMS: Dims = Dims([2, 0, -2, -1, 0, 0]);

/// Typed refusal surface for layered building-envelope heat calculations.
#[derive(Debug, Clone, PartialEq)]
pub enum BuildingEnvelopeError {
    /// Invalid, non-finite, empty, or out-of-budget geometry or solver input.
    InvalidInput(&'static str),
    /// A cell or boundary reached a non-positive thermodynamic temperature (`T <= 0 K`).
    NonPositiveTemperature {
        /// Cell index (or `usize::MAX` for a boundary input).
        cell: usize,
        /// Observed temperature [K].
        temperature_k: f64,
    },
    /// Compiled `fs-matdb` pack refused a property query (out-of-domain
    /// temperature, unsupported moisture/thickness state, ambiguity, or missing
    /// property).
    MatDbRefused {
        /// Zero-based layer index.
        layer_index: usize,
        /// Caller-assigned layer name.
        layer_name: String,
        /// Compiled material pack identifier.
        pack_id: String,
        /// Requested property name.
        property: String,
        /// Cell temperature [K] substituted onto `temperature_axis`, if any.
        temperature_k: Option<f64>,
        /// Underlying refusal message from `fs-matdb`.
        reason: String,
    },
    /// Transient simulation was requested on a layer whose compiled pack lacks
    /// compatible heat-capacity data (`volumetric_capacity` or `density` +
    /// `specific_heat_capacity`). Steady-state solves do NOT trigger this error.
    MissingHeatCapacityForTransient {
        /// Zero-based layer index.
        layer_index: usize,
        /// Caller-assigned layer name.
        layer_name: String,
        /// Compiled material pack identifier.
        pack_id: String,
        /// Exact diagnostic detailing which heat-capacity claims were absent or refused.
        detail: String,
    },
    /// Evaluated `fs-matdb` property did not match required SI dimensions.
    DimensionsMismatch {
        /// Zero-based layer index.
        layer_index: usize,
        /// Property name.
        property: String,
        /// Expected SI dimensions.
        expected: Dims,
        /// Observed SI dimensions on the compiled claim.
        observed: Dims,
    },
    /// Evaluated physical property was non-finite or non-positive.
    NonPositiveProperty {
        /// Zero-based layer index.
        layer_index: usize,
        /// Property role.
        property: &'static str,
        /// Observed value.
        value: f64,
    },
    /// Steady problem has no Dirichlet or positive-`h` convective boundary anchor.
    UnanchoredSteady,
    /// Tridiagonal direct solver reported breakdown or dimension mismatch.
    LinearSolverFailed(&'static str),
    /// Nonlinear Picard loop failed to converge within `max_nonlinear_iterations`.
    DidNotConverge {
        /// Completed iterations.
        iterations: usize,
        /// Last max relative temperature update.
        max_relative_change: f64,
    },
    /// Input/output slice width mismatch on [`LayeredWallComponent`].
    VectorLength {
        /// Vector role.
        vector: &'static str,
        /// Expected scalar count.
        expected: usize,
        /// Observed scalar count.
        actual: usize,
    },
    /// Cooperative cancellation requested through `Cx`.
    Cancelled,
}

impl From<Cancelled> for BuildingEnvelopeError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

impl fmt::Display for BuildingEnvelopeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "building envelope error: {self:?}")
    }
}

impl std::error::Error for BuildingEnvelopeError {}

/// Explicit declaration of how a layer's volumetric heat capacity `rho * cp`
/// `[J / (m^3 K)]` is obtained from its compiled `fs-matdb::NormalizedPack`.
#[derive(Debug, Clone, PartialEq)]
pub enum LayerHeatCapacitySource {
    /// Steady-state only: heat capacity is neither queried nor available.
    /// Any transient solve refuses with
    /// [`BuildingEnvelopeError::MissingHeatCapacityForTransient`].
    SteadyOnly,
    /// Direct volumetric heat capacity property (e.g. `"volumetric-heat-capacity"`
    /// or `"volumetric_capacity"`).
    VolumetricCapacity {
        /// Exact typed property key inside the compiled pack.
        key: PropertyKey,
    },
    /// Product of mass density and specific heat capacity (e.g. `"density"` and
    /// `"specific-heat-capacity"`).
    DensityTimesSpecificHeat {
        /// Exact typed mass-density property key.
        density_key: PropertyKey,
        /// Exact typed mass-specific heat capacity property key.
        specific_heat_key: PropertyKey,
    },
    /// Inspect the compiled pack for a registered volumetric heat capacity
    /// (`"volumetric-heat-capacity"` / `"volumetric_capacity"`), or else a
    /// compatible `("density", "specific-heat-capacity" | "specific_heat_capacity" | "specific-heat" | "specific_heat")`
    /// pair using each claim's registered `PropertyKey`. Never invoked by
    /// steady-state solves; missing capacity on transient solves refuses with
    /// [`BuildingEnvelopeError::MissingHeatCapacityForTransient`].
    Auto,
}

/// Complete specification of one wall/roof/floor layer backed by a compiled
/// `fs-matdb::NormalizedPack`.
#[derive(Debug, Clone)]
pub struct EnvelopeLayerSpec {
    /// Human-readable layer name (e.g. `"interior-gypsum"`).
    pub name: String,
    /// Layer physical thickness [m] (`> 0`).
    pub thickness_m: f64,
    /// Number of uniform 1-D finite cells inside this layer (`>= 1`).
    pub cells: usize,
    /// Canonical compiled material pack (loaded directly or from `fs-matdb-store`).
    pub pack: NormalizedPack,
    /// Exact typed thermal conductivity key inside `pack` (e.g.
    /// `PropertyKey::with_quantity("thermal-conductivity", QuantitySpec::semantic(...))`
    /// or `PropertyKey::new("thermal_conductivity", THERMAL_CONDUCTIVITY_DIMS)`).
    pub conductivity_key: PropertyKey,
    /// Explicit heat-capacity binding for transient runs.
    pub capacity_source: LayerHeatCapacitySource,
    /// Caller-declared non-temperature axes (moisture state, thickness, curing
    /// protocol, stock thickness, model opt-in flags, etc.).
    pub base_query: QueryPoint,
    /// Optional temperature axis name and optional quantity descriptor
    /// (`Some(("temperature", Some(semantic_absolute_temperature_spec())))` for
    /// `xtask matdb-pack` compiled packs, or `Some(("temperature", None))` for
    /// untyped validity boxes). When `None`, `base_query` is used verbatim so no
    /// fake temperature coordinate is injected into temperature-invariant claims.
    pub temperature_axis: Option<(String, Option<QuantitySpec>)>,
    /// Claim-selection policy forwarded to `fs-matdb`.
    pub selection: SelectionPolicy,
    /// Explicit interfacial thermal contact resistance `[m^2 K / W]` (`>= 0`)
    /// placed on the right-hand boundary between this layer and the next layer.
    /// Must be `0.0` on the final (outdoor-most) layer.
    pub contact_resistance_after_m2_k_w: f64,
}

/// Canonical semantic `QuantitySpec` for static thermal conductivity `[W/(m K)]`
/// as emitted by `xtask matdb-pack`.
#[must_use]
pub fn semantic_thermal_conductivity_key(name: impl Into<String>) -> PropertyKey {
    PropertyKey::with_quantity(
        name,
        QuantitySpec::semantic(SemanticType::new(
            QuantityKind::ThermalConductivity,
            ValueForm::Static,
        )),
    )
}

/// Canonical semantic `QuantitySpec` for absolute temperature `[K]` as emitted by
/// `xtask matdb-pack`.
#[must_use]
pub fn semantic_absolute_temperature_spec() -> QuantitySpec {
    QuantitySpec::semantic(SemanticType::new(
        QuantityKind::AbsoluteTemperature,
        ValueForm::Static,
    ))
}

/// Boundary condition on one face (`indoor` or `outdoor`) of the 1-D wall.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WallFaceBoundary {
    /// Fixed surface temperature `T_s` [K].
    Dirichlet {
        /// Prescribed surface temperature [K] (`> 0`).
        temperature_k: f64,
    },
    /// Convective film `q'' = h * (T_amb - T_surf)` (inward positive).
    Convective {
        /// Film heat-transfer coefficient `h` `[W / (m^2 K)]` (`> 0`).
        h_w_m2_k: f64,
        /// Bulk fluid / ambient temperature `T_amb` [K] (`> 0`).
        ambient_temp_k: f64,
    },
    /// Prescribed heat flux entering the wall face `[W / m^2]` (`+` = into wall).
    HeatFlux {
        /// Inward heat flux `[W / m^2]`.
        inward_flux_w_m2: f64,
    },
}

impl WallFaceBoundary {
    fn validate(self) -> Result<(), BuildingEnvelopeError> {
        match self {
            Self::Dirichlet { temperature_k } => {
                if !temperature_k.is_finite() || temperature_k <= 0.0 {
                    return Err(BuildingEnvelopeError::NonPositiveTemperature {
                        cell: usize::MAX,
                        temperature_k,
                    });
                }
                Ok(())
            }
            Self::Convective {
                h_w_m2_k,
                ambient_temp_k,
            } => {
                if !h_w_m2_k.is_finite() || h_w_m2_k <= 0.0 {
                    return Err(BuildingEnvelopeError::InvalidInput(
                        "convective h_w_m2_k must be finite and positive",
                    ));
                }
                if !ambient_temp_k.is_finite() || ambient_temp_k <= 0.0 {
                    return Err(BuildingEnvelopeError::NonPositiveTemperature {
                        cell: usize::MAX,
                        temperature_k: ambient_temp_k,
                    });
                }
                Ok(())
            }
            Self::HeatFlux { inward_flux_w_m2 } => {
                if !inward_flux_w_m2.is_finite() {
                    return Err(BuildingEnvelopeError::InvalidInput(
                        "inward_flux_w_m2 must be finite",
                    ));
                }
                Ok(())
            }
        }
    }

    fn anchor_temperature(self) -> Option<f64> {
        match self {
            Self::Dirichlet { temperature_k } => Some(temperature_k),
            Self::Convective { ambient_temp_k, .. } => Some(ambient_temp_k),
            Self::HeatFlux { .. } => None,
        }
    }
}

/// Numerical convergence controls for steady and transient layered wall solves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnvelopeSolveConfig {
    /// Relative temperature change tolerance for nonlinear `k(T)` / `C_v(T)` Picard loop.
    pub nonlinear_tolerance: f64,
    /// Maximum Picard iterations per steady solve or transient stage.
    pub max_nonlinear_iterations: usize,
    /// Under-relaxation factor in `(0, 1]` (`1.0` = full update).
    pub relaxation: f64,
    /// Relative linear residual tolerance checked on recomputed `||A x - b||_2 / ||b||_2`.
    pub linear_tolerance: f64,
}

impl Default for EnvelopeSolveConfig {
    fn default() -> Self {
        Self {
            nonlinear_tolerance: 1.0e-12,
            max_nonlinear_iterations: 64,
            relaxation: 1.0,
            linear_tolerance: 1.0e-11,
        }
    }
}

impl EnvelopeSolveConfig {
    fn validate(self) -> Result<(), BuildingEnvelopeError> {
        if !self.nonlinear_tolerance.is_finite() || self.nonlinear_tolerance <= 0.0 {
            return Err(BuildingEnvelopeError::InvalidInput(
                "nonlinear_tolerance must be finite and positive",
            ));
        }
        if self.max_nonlinear_iterations == 0 {
            return Err(BuildingEnvelopeError::InvalidInput(
                "max_nonlinear_iterations must be at least 1",
            ));
        }
        if !self.relaxation.is_finite() || self.relaxation <= 0.0 || self.relaxation > 1.0 {
            return Err(BuildingEnvelopeError::InvalidInput(
                "relaxation must lie in (0, 1]",
            ));
        }
        if !self.linear_tolerance.is_finite() || self.linear_tolerance <= 0.0 {
            return Err(BuildingEnvelopeError::InvalidInput(
                "linear_tolerance must be finite and positive",
            ));
        }
        Ok(())
    }
}

/// Per-layer diagnostic report emitted by [`solve_steady_layered_wall`].
#[derive(Debug, Clone, PartialEq)]
pub struct LayerSteadyReport {
    /// Zero-based layer index (indoor = `0` to outdoor = `L - 1`).
    pub layer_index: usize,
    /// Layer name.
    pub name: String,
    /// Source pack identifier from `fs-matdb`.
    pub pack_id: String,
    /// Canonical BLAKE3 content hash of the compiled `NormalizedPack`.
    pub pack_hash: ContentHash,
    /// Conductivity property name evaluated.
    pub conductivity_property: String,
    /// Layer thickness [m].
    pub thickness_m: f64,
    /// Finite cells in this layer.
    pub cells: usize,
    /// Temperature at the left (indoor-facing) surface of this layer [K].
    pub t_left_interface_k: f64,
    /// Temperature at the right (outdoor-facing) surface of this layer [K].
    pub t_right_interface_k: f64,
    /// Thickness-weighted mean temperature of this layer [K].
    pub t_mean_k: f64,
    /// Effective series conductivity `L / sum(dx_c / k_c)` `[W / (m K)]`.
    pub k_effective_w_m_k: f64,
    /// Layer conductive thermal resistance `sum(dx_c / k_c)` `[m^2 K / W]`.
    pub thermal_resistance_m2_k_w: f64,
    /// Declared interfacial contact resistance following this layer `[m^2 K / W]`.
    pub contact_resistance_after_m2_k_w: f64,
    /// Heat flux entering the left face of this layer `[W / m^2]` (`+` = indoor -> outdoor).
    pub flux_in_w_m2: f64,
    /// Heat flux leaving the right face of this layer `[W / m^2]` (`+` = indoor -> outdoor).
    pub flux_out_w_m2: f64,
    /// Absolute flux continuity defect `|flux_in - flux_out|` `[W / m^2]`.
    pub flux_continuity_err_w_m2: f64,
    /// Usage-receipt hash from the final conductivity evaluation on this layer.
    pub conductivity_receipt_hash: ContentHash,
}

/// Complete steady-state solution and conservation ledger for a multilayer wall.
#[derive(Debug, Clone, PartialEq)]
pub struct SteadyEnvelopeSolution {
    /// Wall cross-sectional area `[m^2]`.
    pub area_m2: f64,
    /// Total wall thickness `[m]`.
    pub total_thickness_m: f64,
    /// 1-D finite cell center positions from indoor face `[m]`.
    pub cell_centers_m: Vec<f64>,
    /// 1-D finite cell widths `[m]`.
    pub cell_widths_m: Vec<f64>,
    /// Solved cell temperatures `[K]`.
    pub cell_temperatures_k: Vec<f64>,
    /// Indoor surface temperature `[K]`.
    pub indoor_surface_temp_k: f64,
    /// Outdoor surface temperature `[K]`.
    pub outdoor_surface_temp_k: f64,
    /// Steady heat flux entering the indoor face `[W / m^2]` (`+` = indoor -> outdoor).
    pub indoor_flux_w_m2: f64,
    /// Steady heat flux leaving the outdoor face `[W / m^2]` (`+` = indoor -> outdoor).
    pub outdoor_flux_w_m2: f64,
    /// Total wall heat transfer rate `area_m2 * indoor_flux_w_m2` `[W]`.
    pub total_heat_rate_w: f64,
    /// Total wall thermal resistance including films and contacts `[m^2 K / W]`
    /// (for anchored convective/Dirichlet boundaries).
    pub total_thermal_resistance_m2_k_w: f64,
    /// Overall U-value `1 / total_thermal_resistance_m2_k_w` `[W / (m^2 K)]`.
    pub overall_u_value_w_m2_k: f64,
    /// Worst flux mismatch across all internal layer boundaries `[W / m^2]`.
    pub max_interface_flux_defect_w_m2: f64,
    /// Global steady balance residual `indoor_flux_w_m2 - outdoor_flux_w_m2` `[W / m^2]`.
    pub energy_balance_residual_w_m2: f64,
    /// Normalized global steady balance error.
    pub relative_energy_balance_err: f64,
    /// Recomputed Euclidean linear relative residual `||A T - b||_2 / ||b||_2`.
    pub linear_relative_residual: f64,
    /// Picard iterations performed (`1` when conductivity is temperature-independent).
    pub nonlinear_iterations: usize,
    /// Per-layer diagnostics in indoor-to-outdoor order.
    pub layers: Vec<LayerSteadyReport>,
}

/// Independent analytical series-resistance reference for constant-`k` layers.
#[derive(Debug, Clone, PartialEq)]
pub struct AnalyticalSeriesReference {
    /// Total thermal resistance `R_in + sum(L_i / k_i + R_c,i) + R_out` `[m^2 K / W]`.
    pub total_resistance_m2_k_w: f64,
    /// Overall U-value `1 / R_tot` `[W / (m^2 K)]`.
    pub u_value_w_m2_k: f64,
    /// Steady heat flux `(T_in - T_out) / R_tot` `[W / m^2]`.
    pub heat_flux_w_m2: f64,
    /// Analytical left/right temperatures `(T_left_i, T_right_i)` for every layer `[K]`.
    pub layer_interface_temps_k: Vec<(f64, f64)>,
}

/// Compute the exact analytical 1-D multilayer series thermal-resistance oracle
/// for constant layer conductivities `(thickness_m, k_w_m_k, contact_after_m2_k_w)`
/// between convective or Dirichlet indoor/outdoor faces.
///
/// # Errors
/// Refuses empty layers, non-positive thicknesses/conductivities, negative
/// contact resistances, or non-Dirichlet/non-Convective faces.
pub fn analytical_series_resistance(
    layers: &[(f64, f64, f64)],
    indoor: WallFaceBoundary,
    outdoor: WallFaceBoundary,
) -> Result<AnalyticalSeriesReference, BuildingEnvelopeError> {
    if layers.is_empty() {
        return Err(BuildingEnvelopeError::InvalidInput(
            "analytical series reference requires at least one layer",
        ));
    }
    indoor.validate()?;
    outdoor.validate()?;

    let (r_in, t_in) = match indoor {
        WallFaceBoundary::Dirichlet { temperature_k } => (0.0, temperature_k),
        WallFaceBoundary::Convective {
            h_w_m2_k,
            ambient_temp_k,
        } => (1.0 / h_w_m2_k, ambient_temp_k),
        WallFaceBoundary::HeatFlux { .. } => {
            return Err(BuildingEnvelopeError::InvalidInput(
                "analytical series resistance requires Dirichlet or Convective indoor face",
            ));
        }
    };
    let (r_out, t_out) = match outdoor {
        WallFaceBoundary::Dirichlet { temperature_k } => (0.0, temperature_k),
        WallFaceBoundary::Convective {
            h_w_m2_k,
            ambient_temp_k,
        } => (1.0 / h_w_m2_k, ambient_temp_k),
        WallFaceBoundary::HeatFlux { .. } => {
            return Err(BuildingEnvelopeError::InvalidInput(
                "analytical series resistance requires Dirichlet or Convective outdoor face",
            ));
        }
    };

    let mut r_tot = r_in + r_out;
    for (idx, &(len_m, k_val, r_c)) in layers.iter().enumerate() {
        if !len_m.is_finite() || len_m <= 0.0 {
            return Err(BuildingEnvelopeError::InvalidInput(
                "analytical layer thickness must be finite and positive",
            ));
        }
        if !k_val.is_finite() || k_val <= 0.0 {
            return Err(BuildingEnvelopeError::NonPositiveProperty {
                layer_index: idx,
                property: "thermal_conductivity",
                value: k_val,
            });
        }
        if !r_c.is_finite() || r_c < 0.0 {
            return Err(BuildingEnvelopeError::InvalidInput(
                "analytical contact resistance must be finite and non-negative",
            ));
        }
        r_tot += len_m / k_val + r_c;
    }

    let q_flux = (t_in - t_out) / r_tot;
    let mut t_cur = t_in - q_flux * r_in;
    let mut layer_interface_temps_k = Vec::with_capacity(layers.len());
    for &(len_m, k_val, r_c) in layers {
        let t_left = t_cur;
        let t_right = t_left - q_flux * (len_m / k_val);
        layer_interface_temps_k.push((t_left, t_right));
        t_cur = t_right - q_flux * r_c;
    }

    Ok(AnalyticalSeriesReference {
        total_resistance_m2_k_w: r_tot,
        u_value_w_m2_k: 1.0 / r_tot,
        heat_flux_w_m2: q_flux,
        layer_interface_temps_k,
    })
}

/// One step sample recorded by [`solve_transient_layered_wall`].
#[derive(Debug, Clone, PartialEq)]
pub struct TransientStepSample {
    /// Simulation time at the end of the step `[s]`.
    pub time_s: f64,
    /// Indoor wall surface temperature `[K]`.
    pub indoor_surface_temp_k: f64,
    /// Outdoor wall surface temperature `[K]`.
    pub outdoor_surface_temp_k: f64,
    /// Step-averaged heat flux entering the indoor face `[W / m^2]`.
    pub indoor_flux_w_m2: f64,
    /// Step-averaged heat flux leaving the outdoor face `[W / m^2]`.
    pub outdoor_flux_w_m2: f64,
    /// Discrete stored enthalpy increment over the step `[J]`.
    pub stored_energy_change_j: f64,
    /// Discrete step First-Law residual `Delta U - dt * A * (q_in - q_out)` `[J]`.
    pub energy_balance_residual_j: f64,
    /// Normalized First-Law error for this step.
    pub relative_energy_balance_err: f64,
}

/// Full transient solution and cumulative conservation ledger returned by
/// [`solve_transient_layered_wall`].
#[derive(Debug, Clone, PartialEq)]
pub struct TransientEnvelopeSolution {
    /// Wall cross-sectional area `[m^2]`.
    pub area_m2: f64,
    /// Total simulated duration `[s]`.
    pub total_time_s: f64,
    /// Cell center coordinates `[m]`.
    pub cell_centers_m: Vec<f64>,
    /// Cell widths `[m]`.
    pub cell_widths_m: Vec<f64>,
    /// Final cell temperatures `[K]`.
    pub final_temperatures_k: Vec<f64>,
    /// Cumulative heat entering indoor face `[J]`.
    pub cumulative_indoor_energy_j: f64,
    /// Cumulative heat leaving outdoor face `[J]`.
    pub cumulative_outdoor_energy_j: f64,
    /// Cumulative stored energy change `[J]`.
    pub cumulative_stored_change_j: f64,
    /// Worst relative First-Law error across all steps.
    pub max_step_relative_energy_err: f64,
    /// Cumulative First-Law residual `Delta U_tot - (Q_in_tot - Q_out_tot)` `[J]`.
    pub cumulative_energy_residual_j: f64,
    /// Normalized cumulative First-Law error.
    pub cumulative_relative_energy_err: f64,
    /// Per-step trajectory samples.
    pub steps: Vec<TransientStepSample>,
}

struct CellGridLayout {
    total_cells: usize,
    total_thickness_m: f64,
    cell_widths_m: Vec<f64>,
    cell_centers_m: Vec<f64>,
    layer_cell_ranges: Vec<(usize, usize)>,
    /// Interfacial contact resistance `[m^2 K / W]` on face `c + 1/2` (`len = total_cells - 1`).
    face_contact_r: Vec<f64>,
}

fn build_cell_layout(layers: &[EnvelopeLayerSpec]) -> Result<CellGridLayout, BuildingEnvelopeError> {
    if layers.is_empty() {
        return Err(BuildingEnvelopeError::InvalidInput(
            "layered wall requires at least one layer",
        ));
    }
    let mut total_cells = 0usize;
    let mut total_thickness_m = 0.0_f64;
    for (idx, layer) in layers.iter().enumerate() {
        if layer.name.trim().is_empty() {
            return Err(BuildingEnvelopeError::InvalidInput(
                "layer name must be non-empty",
            ));
        }
        if !layer.thickness_m.is_finite() || layer.thickness_m <= 0.0 {
            return Err(BuildingEnvelopeError::InvalidInput(
                "layer thickness_m must be finite and positive",
            ));
        }
        if layer.cells == 0 {
            return Err(BuildingEnvelopeError::InvalidInput(
                "layer cells must be at least 1",
            ));
        }
        if !layer.contact_resistance_after_m2_k_w.is_finite()
            || layer.contact_resistance_after_m2_k_w < 0.0
        {
            return Err(BuildingEnvelopeError::InvalidInput(
                "contact_resistance_after_m2_k_w must be finite and non-negative",
            ));
        }
        if idx + 1 == layers.len() && layer.contact_resistance_after_m2_k_w != 0.0 {
            return Err(BuildingEnvelopeError::InvalidInput(
                "last layer cannot declare trailing contact_resistance_after_m2_k_w",
            ));
        }
        total_cells = total_cells
            .checked_add(layer.cells)
            .ok_or(BuildingEnvelopeError::InvalidInput("cell count overflow"))?;
        if total_cells > MAX_ENVELOPE_CELLS {
            return Err(BuildingEnvelopeError::InvalidInput(
                "total cell count exceeds MAX_ENVELOPE_CELLS",
            ));
        }
        total_thickness_m += layer.thickness_m;
    }

    let mut cell_widths_m = Vec::with_capacity(total_cells);
    let mut cell_centers_m = Vec::with_capacity(total_cells);
    let mut layer_cell_ranges = Vec::with_capacity(layers.len());
    let mut face_contact_r = vec![0.0_f64; total_cells.saturating_sub(1)];

    let mut x_cursor = 0.0_f64;
    for (layer_idx, layer) in layers.iter().enumerate() {
        let start = cell_widths_m.len();
        let dx = layer.thickness_m / (layer.cells as f64);
        for _ in 0..layer.cells {
            cell_widths_m.push(dx);
            cell_centers_m.push(x_cursor + 0.5 * dx);
            x_cursor += dx;
        }
        let end = cell_widths_m.len();
        layer_cell_ranges.push((start, end));
        if layer_idx + 1 < layers.len() && end > 0 && end - 1 < face_contact_r.len() {
            face_contact_r[end - 1] = layer.contact_resistance_after_m2_k_w;
        }
    }

    Ok(CellGridLayout {
        total_cells,
        total_thickness_m,
        cell_widths_m,
        cell_centers_m,
        layer_cell_ranges,
        face_contact_r,
    })
}

fn query_point_at_temp(
    layer_index: usize,
    layer: &EnvelopeLayerSpec,
    property: &str,
    temp_k: f64,
) -> Result<(QueryPoint, Option<f64>), BuildingEnvelopeError> {
    if !temp_k.is_finite() || temp_k <= 0.0 {
        return Err(BuildingEnvelopeError::NonPositiveTemperature {
            cell: layer_index,
            temperature_k: temp_k,
        });
    }
    match &layer.temperature_axis {
        Some((axis, Some(spec))) => {
            let pt = layer
                .base_query
                .clone()
                .with_quantity(axis.as_str(), spec.clone(), temp_k)
                .map_err(|err| BuildingEnvelopeError::MatDbRefused {
                    layer_index,
                    layer_name: layer.name.clone(),
                    pack_id: layer.pack.pack_id().to_string(),
                    property: property.to_string(),
                    temperature_k: Some(temp_k),
                    reason: format!("{err}"),
                })?;
            Ok((pt, Some(temp_k)))
        }
        Some((axis, None)) => {
            let pt = layer
                .base_query
                .clone()
                .with(axis.as_str(), temp_k)
                .map_err(|err| BuildingEnvelopeError::MatDbRefused {
                    layer_index,
                    layer_name: layer.name.clone(),
                    pack_id: layer.pack.pack_id().to_string(),
                    property: property.to_string(),
                    temperature_k: Some(temp_k),
                    reason: format!("{err}"),
                })?;
            Ok((pt, Some(temp_k)))
        }
        None => Ok((layer.base_query.clone(), None)),
    }
}

fn eval_pack_scalar(
    layer_index: usize,
    layer: &EnvelopeLayerSpec,
    property: &PropertyKey,
    expected_dims: Dims,
    role: &'static str,
    temp_k: f64,
) -> Result<(f64, ContentHash), BuildingEnvelopeError> {
    let (point, used_temp) = query_point_at_temp(layer_index, layer, property.name(), temp_k)?;
    let answer = layer
        .pack
        .claims()
        .query_typed(property, &point, layer.selection)
        .map_err(|err| BuildingEnvelopeError::MatDbRefused {
            layer_index,
            layer_name: layer.name.clone(),
            pack_id: layer.pack.pack_id().to_string(),
            property: property.name().to_string(),
            temperature_k: used_temp,
            reason: format!("{err}"),
        })?;
    let sample = &answer.evidence.value;
    if sample.dims != expected_dims {
        return Err(BuildingEnvelopeError::DimensionsMismatch {
            layer_index,
            property: property.name().to_string(),
            expected: expected_dims,
            observed: sample.dims,
        });
    }
    if !sample.value.is_finite() || sample.value <= 0.0 {
        return Err(BuildingEnvelopeError::NonPositiveProperty {
            layer_index,
            property: role,
            value: sample.value,
        });
    }
    Ok((sample.value, answer.receipt.content_hash()))
}

fn registered_key(pack: &NormalizedPack, property: &str) -> Option<PropertyKey> {
    pack.claims()
        .claims_ordered()
        .find(|(_, claim)| claim.key.name() == property)
        .map(|(_, claim)| claim.key.clone())
}

fn eval_layer_volumetric_capacity(
    layer_index: usize,
    layer: &EnvelopeLayerSpec,
    temp_k: f64,
) -> Result<f64, BuildingEnvelopeError> {
    match &layer.capacity_source {
        LayerHeatCapacitySource::SteadyOnly => {
            Err(BuildingEnvelopeError::MissingHeatCapacityForTransient {
                layer_index,
                layer_name: layer.name.clone(),
                pack_id: layer.pack.pack_id().to_string(),
                detail: "layer capacity_source declared SteadyOnly".to_string(),
            })
        }
        LayerHeatCapacitySource::VolumetricCapacity { key } => {
            if registered_key(&layer.pack, key.name()).is_none() {
                return Err(BuildingEnvelopeError::MissingHeatCapacityForTransient {
                    layer_index,
                    layer_name: layer.name.clone(),
                    pack_id: layer.pack.pack_id().to_string(),
                    detail: format!("pack lacks volumetric capacity property `{}`", key.name()),
                });
            }
            let (cv, _) = eval_pack_scalar(
                layer_index,
                layer,
                key,
                VOLUMETRIC_CAPACITY_DIMS,
                "volumetric_capacity",
                temp_k,
            )?;
            Ok(cv)
        }
        LayerHeatCapacitySource::DensityTimesSpecificHeat {
            density_key,
            specific_heat_key,
        } => {
            if registered_key(&layer.pack, density_key.name()).is_none()
                || registered_key(&layer.pack, specific_heat_key.name()).is_none()
            {
                return Err(BuildingEnvelopeError::MissingHeatCapacityForTransient {
                    layer_index,
                    layer_name: layer.name.clone(),
                    pack_id: layer.pack.pack_id().to_string(),
                    detail: format!(
                        "pack requires both `{}` and `{}`",
                        density_key.name(),
                        specific_heat_key.name()
                    ),
                });
            }
            let (rho, _) = eval_pack_scalar(
                layer_index,
                layer,
                density_key,
                DENSITY_DIMS,
                "density",
                temp_k,
            )?;
            let (cp, _) = eval_pack_scalar(
                layer_index,
                layer,
                specific_heat_key,
                SPECIFIC_HEAT_DIMS,
                "specific_heat_capacity",
                temp_k,
            )?;
            let cv = rho * cp;
            if !cv.is_finite() || cv <= 0.0 {
                return Err(BuildingEnvelopeError::NonPositiveProperty {
                    layer_index,
                    property: "volumetric_capacity",
                    value: cv,
                });
            }
            Ok(cv)
        }
        LayerHeatCapacitySource::Auto => {
            for candidate in ["volumetric-heat-capacity", "volumetric_capacity"] {
                if let Some(key) = registered_key(&layer.pack, candidate) {
                    let (cv, _) = eval_pack_scalar(
                        layer_index,
                        layer,
                        &key,
                        VOLUMETRIC_CAPACITY_DIMS,
                        "volumetric_capacity",
                        temp_k,
                    )?;
                    return Ok(cv);
                }
            }
            let cp_key = [
                "specific-heat-capacity",
                "specific_heat_capacity",
                "specific-heat",
                "specific_heat",
            ]
            .iter()
            .find_map(|name| registered_key(&layer.pack, name));
            let Some(cp_key) = cp_key else {
                return Err(BuildingEnvelopeError::MissingHeatCapacityForTransient {
                    layer_index,
                    layer_name: layer.name.clone(),
                    pack_id: layer.pack.pack_id().to_string(),
                    detail: "pack provides neither volumetric heat capacity nor specific heat capacity"
                        .to_string(),
                });
            };
            let Some(rho_key) = registered_key(&layer.pack, "density") else {
                return Err(BuildingEnvelopeError::MissingHeatCapacityForTransient {
                    layer_index,
                    layer_name: layer.name.clone(),
                    pack_id: layer.pack.pack_id().to_string(),
                    detail: format!(
                        "pack has `{}` but lacks compatible `density` claim for transient storage",
                        cp_key.name()
                    ),
                });
            };
            let (rho, _) = eval_pack_scalar(
                layer_index,
                layer,
                &rho_key,
                DENSITY_DIMS,
                "density",
                temp_k,
            )?;
            let (cp, _) = eval_pack_scalar(
                layer_index,
                layer,
                &cp_key,
                SPECIFIC_HEAT_DIMS,
                "specific_heat_capacity",
                temp_k,
            )?;
            let cv = rho * cp;
            if !cv.is_finite() || cv <= 0.0 {
                return Err(BuildingEnvelopeError::NonPositiveProperty {
                    layer_index,
                    property: "volumetric_capacity",
                    value: cv,
                });
            }
            Ok(cv)
        }
    }
}

/// Evaluate secant-averaged volumetric heat capacity `bar_Cv(T_a, T_b)` using
/// composite Simpson/trapezoidal quadrature at `T_a`, `0.5*(T_a+T_b)`, and `T_b`.
/// Exact for constant and linear `C_v(T)` and checks validity at all three points.
fn eval_secant_volumetric_capacity(
    layer_index: usize,
    layer: &EnvelopeLayerSpec,
    t_a: f64,
    t_b: f64,
) -> Result<f64, BuildingEnvelopeError> {
    if layer.temperature_axis.is_none() {
        return eval_layer_volumetric_capacity(layer_index, layer, t_b);
    }
    let cv_a = eval_layer_volumetric_capacity(layer_index, layer, t_a)?;
    let t_mid = 0.5 * (t_a + t_b);
    let cv_mid = eval_layer_volumetric_capacity(layer_index, layer, t_mid)?;
    let cv_b = eval_layer_volumetric_capacity(layer_index, layer, t_b)?;
    Ok(0.25 * (cv_a + 2.0 * cv_mid + cv_b))
}

fn boundary_conductance_and_source(
    boundary: WallFaceBoundary,
    dx_cell: f64,
    k_cell: f64,
    area_m2: f64,
) -> (f64, f64) {
    // Returns (G_boundary [W/K], Q_fixed_in [W]) such that inward boundary heat
    // flow entering the adjacent boundary cell is `G_boundary * (T_ref - T_cell) + Q_fixed_in`.
    match boundary {
        WallFaceBoundary::Dirichlet { temperature_k } => {
            let g = area_m2 * (2.0 * k_cell / dx_cell);
            (g, g * temperature_k)
        }
        WallFaceBoundary::Convective {
            h_w_m2_k,
            ambient_temp_k,
        } => {
            let r_eff = 1.0 / h_w_m2_k + 0.5 * dx_cell / k_cell;
            let g = area_m2 / r_eff;
            (g, g * ambient_temp_k)
        }
        WallFaceBoundary::HeatFlux { inward_flux_w_m2 } => (0.0, area_m2 * inward_flux_w_m2),
    }
}

fn boundary_inward_heat_rate_w(
    boundary: WallFaceBoundary,
    dx_cell: f64,
    k_cell: f64,
    area_m2: f64,
    t_cell: f64,
) -> f64 {
    match boundary {
        WallFaceBoundary::Dirichlet { temperature_k } => {
            area_m2 * (2.0 * k_cell / dx_cell) * (temperature_k - t_cell)
        }
        WallFaceBoundary::Convective {
            h_w_m2_k,
            ambient_temp_k,
        } => {
            let r_eff = 1.0 / h_w_m2_k + 0.5 * dx_cell / k_cell;
            (area_m2 / r_eff) * (ambient_temp_k - t_cell)
        }
        WallFaceBoundary::HeatFlux { inward_flux_w_m2 } => area_m2 * inward_flux_w_m2,
    }
}

fn boundary_surface_temp_k(boundary: WallFaceBoundary, inward_flux_w_m2: f64, dx_cell: f64, k_cell: f64, t_cell: f64) -> f64 {
    match boundary {
        WallFaceBoundary::Dirichlet { temperature_k } => temperature_k,
        WallFaceBoundary::Convective {
            h_w_m2_k,
            ambient_temp_k,
        } => ambient_temp_k - inward_flux_w_m2 / h_w_m2_k,
        WallFaceBoundary::HeatFlux { .. } => t_cell + inward_flux_w_m2 * (0.5 * dx_cell / k_cell),
    }
}

fn face_conductances_w_k(
    layout: &CellGridLayout,
    cell_k: &[f64],
    area_m2: f64,
) -> Vec<f64> {
    let n = layout.total_cells;
    let mut g_faces = Vec::with_capacity(n.saturating_sub(1));
    for c in 0..n.saturating_sub(1) {
        let r_face = 0.5 * layout.cell_widths_m[c] / cell_k[c]
            + layout.face_contact_r[c]
            + 0.5 * layout.cell_widths_m[c + 1] / cell_k[c + 1];
        g_faces.push(area_m2 / r_face);
    }
    g_faces
}

fn tridiag_rel_residual(
    lower: &[f64],
    diag: &[f64],
    upper: &[f64],
    x: &[f64],
    rhs: &[f64],
) -> f64 {
    let n = diag.len();
    let mut err_sq = 0.0_f64;
    let mut rhs_sq = 0.0_f64;
    for i in 0..n {
        let mut ax = diag[i] * x[i];
        if i > 0 {
            ax += lower[i - 1] * x[i - 1];
        }
        if i + 1 < n {
            ax += upper[i] * x[i + 1];
        }
        let r = ax - rhs[i];
        err_sq += r * r;
        rhs_sq += rhs[i] * rhs[i];
    }
    let denom = fs_math::det::sqrt(rhs_sq).max(1.0e-30);
    fs_math::det::sqrt(err_sq) / denom
}

/// Solve steady-state 1-D multilayer heat conduction across compiled
/// `fs-matdb::NormalizedPack` layers.
///
/// Only thermal conductivity is queried; missing heat-capacity claims do NOT
/// block steady-state calculations.
///
/// # Errors
/// Returns [`BuildingEnvelopeError`] on invalid inputs, unanchored boundaries,
/// out-of-domain temperature/moisture/thickness queries, unit mismatches,
/// solver breakdown, non-convergence, or cancellation.
pub fn solve_steady_layered_wall(
    layers: &[EnvelopeLayerSpec],
    area_m2: f64,
    indoor: WallFaceBoundary,
    outdoor: WallFaceBoundary,
    config: &EnvelopeSolveConfig,
    cx: &Cx<'_>,
) -> Result<SteadyEnvelopeSolution, BuildingEnvelopeError> {
    cx.checkpoint()?;
    if !area_m2.is_finite() || area_m2 <= 0.0 {
        return Err(BuildingEnvelopeError::InvalidInput(
            "area_m2 must be finite and positive",
        ));
    }
    indoor.validate()?;
    outdoor.validate()?;
    config.validate()?;
    let layout = build_cell_layout(layers)?;

    let (t_seed_in, t_seed_out) = match (indoor.anchor_temperature(), outdoor.anchor_temperature())
    {
        (Some(ti), Some(to)) => (ti, to),
        (Some(t), None) | (None, Some(t)) => (t, t),
        (None, None) => return Err(BuildingEnvelopeError::UnanchoredSteady),
    };
    // Solve in cancellation-free offset coordinates `theta = T - t_ref` so
    // high-conductance concrete/metal layers do not lose ~12 mantissa bits
    // subtracting ~300 K temperatures on adjacent cells.
    let t_ref = t_seed_in.min(t_seed_out);

    let shifted_bc = |bc: WallFaceBoundary, dx: f64, k_val: f64| -> (f64, f64) {
        match bc {
            WallFaceBoundary::Dirichlet { temperature_k } => {
                let g = area_m2 * (2.0 * k_val / dx);
                (g, g * (temperature_k - t_ref))
            }
            WallFaceBoundary::Convective {
                h_w_m2_k,
                ambient_temp_k,
            } => {
                let g = area_m2 / (1.0 / h_w_m2_k + 0.5 * dx / k_val);
                (g, g * (ambient_temp_k - t_ref))
            }
            WallFaceBoundary::HeatFlux { inward_flux_w_m2 } => (0.0, area_m2 * inward_flux_w_m2),
        }
    };
    let shifted_inward_rate_w =
        |bc: WallFaceBoundary, dx: f64, k_val: f64, theta_cell: f64| -> f64 {
            match bc {
                WallFaceBoundary::Dirichlet { temperature_k } => {
                    area_m2 * (2.0 * k_val / dx) * ((temperature_k - t_ref) - theta_cell)
                }
                WallFaceBoundary::Convective {
                    h_w_m2_k,
                    ambient_temp_k,
                } => {
                    let r_eff = 1.0 / h_w_m2_k + 0.5 * dx / k_val;
                    (area_m2 / r_eff) * ((ambient_temp_k - t_ref) - theta_cell)
                }
                WallFaceBoundary::HeatFlux { inward_flux_w_m2 } => area_m2 * inward_flux_w_m2,
            }
        };

    let n = layout.total_cells;
    let mut theta = Vec::with_capacity(n);
    let mut temps = Vec::with_capacity(n);
    for &x in &layout.cell_centers_m {
        let frac = x / layout.total_thickness_m;
        let th = (t_seed_in - t_ref) + frac * (t_seed_out - t_seed_in);
        theta.push(th);
        temps.push(t_ref + th);
    }

    let any_temp_dependent = layers.iter().any(|l| l.temperature_axis.is_some());
    let mut ws = TridiagonalWorkspace::new(n)
        .map_err(|_| BuildingEnvelopeError::LinearSolverFailed("tridiagonal workspace init"))?;
    let mut lower = vec![0.0_f64; n.saturating_sub(1)];
    let mut diag = vec![0.0_f64; n];
    let mut upper = vec![0.0_f64; n.saturating_sub(1)];
    let mut rhs = vec![0.0_f64; n];
    let mut next_theta = vec![0.0_f64; n];
    let mut cell_k = vec![0.0_f64; n];
    let mut layer_receipts: Vec<Option<ContentHash>> = vec![None; layers.len()];

    let mut iterations = 0usize;
    let mut linear_rel_res = 0.0_f64;
    let mut last_max_rel_change = f64::INFINITY;
    let mut converged = false;

    for iter in 1..=config.max_nonlinear_iterations {
        cx.checkpoint()?;
        iterations = iter;

        // Evaluate thermal conductivity from compiled packs for every cell.
        for (layer_idx, layer) in layers.iter().enumerate() {
            let (start, end) = layout.layer_cell_ranges[layer_idx];
            if layer.temperature_axis.is_none() {
                let (k_val, receipt_hash) = eval_pack_scalar(
                    layer_idx,
                    layer,
                    &layer.conductivity_key,
                    THERMAL_CONDUCTIVITY_DIMS,
                    "thermal_conductivity",
                    temps[start],
                )?;
                layer_receipts[layer_idx] = Some(receipt_hash);
                for val in &mut cell_k[start..end] {
                    *val = k_val;
                }
            } else {
                let mut last_receipt: Option<ContentHash> = None;
                for c in start..end {
                    let (k_val, receipt_hash) = eval_pack_scalar(
                        layer_idx,
                        layer,
                        &layer.conductivity_key,
                        THERMAL_CONDUCTIVITY_DIMS,
                        "thermal_conductivity",
                        temps[c],
                    )?;
                    cell_k[c] = k_val;
                    last_receipt = Some(receipt_hash);
                }
                layer_receipts[layer_idx] = last_receipt;
            }
        }

        let g_faces = face_conductances_w_k(&layout, &cell_k, area_m2);
        let (g_in, q_in_src) = shifted_bc(indoor, layout.cell_widths_m[0], cell_k[0]);
        let (g_out, q_out_src) = shifted_bc(outdoor, layout.cell_widths_m[n - 1], cell_k[n - 1]);

        for c in 0..n {
            let mut d = 0.0_f64;
            let mut b = 0.0_f64;
            if c == 0 {
                d += g_in;
                b += q_in_src;
            } else {
                let g_l = g_faces[c - 1];
                lower[c - 1] = -g_l;
                d += g_l;
            }
            if c + 1 == n {
                d += g_out;
                b += q_out_src;
            } else {
                let g_r = g_faces[c];
                upper[c] = -g_r;
                d += g_r;
            }
            diag[c] = d;
            rhs[c] = b;
        }

        let mut cancelled = false;
        ws.solve_into(&lower, &diag, &upper, &rhs, &mut next_theta, || {
            if cx.checkpoint().is_err() {
                cancelled = true;
                true
            } else {
                false
            }
        })
        .map_err(|_| {
            if cancelled {
                BuildingEnvelopeError::Cancelled
            } else {
                BuildingEnvelopeError::LinearSolverFailed("steady tridiagonal solve")
            }
        })?;

        linear_rel_res = tridiag_rel_residual(&lower, &diag, &upper, &next_theta, &rhs);
        if !linear_rel_res.is_finite() || linear_rel_res > config.linear_tolerance {
            return Err(BuildingEnvelopeError::LinearSolverFailed(
                "steady linear residual exceeded linear_tolerance",
            ));
        }

        let mut max_rel_change = 0.0_f64;
        for c in 0..n {
            let th_updated = theta[c] + config.relaxation * (next_theta[c] - theta[c]);
            let t_updated = t_ref + th_updated;
            if !t_updated.is_finite() || t_updated <= 0.0 {
                return Err(BuildingEnvelopeError::NonPositiveTemperature {
                    cell: c,
                    temperature_k: t_updated,
                });
            }
            let rel = (th_updated - theta[c]).abs() / t_updated.abs().max(1.0);
            if rel > max_rel_change {
                max_rel_change = rel;
            }
            theta[c] = th_updated;
            temps[c] = t_updated;
        }

        last_max_rel_change = max_rel_change;

        if !any_temp_dependent {
            converged = true;
            break;
        }
        if max_rel_change <= config.nonlinear_tolerance {
            // Re-evaluate k(T_new) at the solved field and verify exact nonlinear
            // flux continuity in offset coordinates before accepting convergence.
            for (layer_idx, layer) in layers.iter().enumerate() {
                if layer.temperature_axis.is_some() {
                    let (start, end) = layout.layer_cell_ranges[layer_idx];
                    let mut last_receipt: Option<ContentHash> = None;
                    for c in start..end {
                        let (k_val, receipt_hash) = eval_pack_scalar(
                            layer_idx,
                            layer,
                            &layer.conductivity_key,
                            THERMAL_CONDUCTIVITY_DIMS,
                            "thermal_conductivity",
                            temps[c],
                        )?;
                        cell_k[c] = k_val;
                        last_receipt = Some(receipt_hash);
                    }
                    layer_receipts[layer_idx] = last_receipt;
                }
            }
            let g_check = face_conductances_w_k(&layout, &cell_k, area_m2);
            let q_in_check =
                shifted_inward_rate_w(indoor, layout.cell_widths_m[0], cell_k[0], theta[0])
                    / area_m2;
            let q_out_check = -shifted_inward_rate_w(
                outdoor,
                layout.cell_widths_m[n - 1],
                cell_k[n - 1],
                theta[n - 1],
            ) / area_m2;
            let mut max_flux_def = (q_in_check - q_out_check).abs();
            for (layer_idx, _) in layers.iter().enumerate() {
                let (start, end) = layout.layer_cell_ranges[layer_idx];
                let f_in = if layer_idx == 0 {
                    q_in_check
                } else {
                    g_check[start - 1] * (theta[start - 1] - theta[start]) / area_m2
                };
                let f_out = if layer_idx + 1 == layers.len() {
                    q_out_check
                } else {
                    g_check[end - 1] * (theta[end - 1] - theta[end]) / area_m2
                };
                let d = (f_in - f_out).abs();
                if d > max_flux_def {
                    max_flux_def = d;
                }
            }
            let flux_ref = q_in_check.abs().max(q_out_check.abs()).max(1.0);
            let flux_tol = config
                .linear_tolerance
                .max(10.0 * config.nonlinear_tolerance);
            if max_flux_def <= flux_tol * flux_ref {
                converged = true;
                break;
            }
        }
    }

    if !converged {
        return Err(BuildingEnvelopeError::DidNotConverge {
            iterations,
            max_relative_change: last_max_rel_change,
        });
    }

    // Recompute exact face conductances and interface fluxes in offset coordinates.
    let g_faces = face_conductances_w_k(&layout, &cell_k, area_m2);
    let q_in_w = shifted_inward_rate_w(indoor, layout.cell_widths_m[0], cell_k[0], theta[0]);
    let q_out_inward_w = shifted_inward_rate_w(
        outdoor,
        layout.cell_widths_m[n - 1],
        cell_k[n - 1],
        theta[n - 1],
    );
    let indoor_flux_w_m2 = q_in_w / area_m2;
    let outdoor_flux_w_m2 = -q_out_inward_w / area_m2;
    let indoor_surface_temp_k = boundary_surface_temp_k(
        indoor,
        indoor_flux_w_m2,
        layout.cell_widths_m[0],
        cell_k[0],
        temps[0],
    );
    let outdoor_surface_temp_k = boundary_surface_temp_k(
        outdoor,
        -outdoor_flux_w_m2,
        layout.cell_widths_m[n - 1],
        cell_k[n - 1],
        temps[n - 1],
    );

    let mut layer_reports = Vec::with_capacity(layers.len());
    let mut max_interface_flux_defect_w_m2 = 0.0_f64;

    for (layer_idx, layer) in layers.iter().enumerate() {
        let (start, end) = layout.layer_cell_ranges[layer_idx];
        let flux_in = if layer_idx == 0 {
            indoor_flux_w_m2
        } else {
            g_faces[start - 1] * (theta[start - 1] - theta[start]) / area_m2
        };
        let flux_out = if layer_idx + 1 == layers.len() {
            outdoor_flux_w_m2
        } else {
            g_faces[end - 1] * (theta[end - 1] - theta[end]) / area_m2
        };
        let defect = (flux_in - flux_out).abs();
        if defect > max_interface_flux_defect_w_m2 {
            max_interface_flux_defect_w_m2 = defect;
        }

        let t_left = if layer_idx == 0 {
            indoor_surface_temp_k
        } else {
            temps[start] + flux_in * (0.5 * layout.cell_widths_m[start] / cell_k[start])
        };
        let t_right = if layer_idx + 1 == layers.len() {
            outdoor_surface_temp_k
        } else {
            temps[end - 1] - flux_out * (0.5 * layout.cell_widths_m[end - 1] / cell_k[end - 1])
        };

        let mut r_layer = 0.0_f64;
        let mut t_weighted = 0.0_f64;
        for c in start..end {
            r_layer += layout.cell_widths_m[c] / cell_k[c];
            t_weighted += layout.cell_widths_m[c] * temps[c];
        }
        let k_eff = layer.thickness_m / r_layer;
        let t_mean = t_weighted / layer.thickness_m;

        layer_reports.push(LayerSteadyReport {
            layer_index: layer_idx,
            name: layer.name.clone(),
            pack_id: layer.pack.pack_id().to_string(),
            pack_hash: layer.pack.content_hash(),
            conductivity_property: layer.conductivity_key.name().to_string(),
            thickness_m: layer.thickness_m,
            cells: layer.cells,
            t_left_interface_k: t_left,
            t_right_interface_k: t_right,
            t_mean_k: t_mean,
            k_effective_w_m_k: k_eff,
            thermal_resistance_m2_k_w: r_layer,
            contact_resistance_after_m2_k_w: layer.contact_resistance_after_m2_k_w,
            flux_in_w_m2: flux_in,
            flux_out_w_m2: flux_out,
            flux_continuity_err_w_m2: defect,
            conductivity_receipt_hash: layer_receipts[layer_idx]
                .ok_or(BuildingEnvelopeError::InvalidInput("missing layer conductivity receipt"))?,
        });
    }

    let r_in_film = match indoor {
        WallFaceBoundary::Convective { h_w_m2_k, .. } => 1.0 / h_w_m2_k,
        WallFaceBoundary::Dirichlet { .. } | WallFaceBoundary::HeatFlux { .. } => 0.0,
    };
    let r_out_film = match outdoor {
        WallFaceBoundary::Convective { h_w_m2_k, .. } => 1.0 / h_w_m2_k,
        WallFaceBoundary::Dirichlet { .. } | WallFaceBoundary::HeatFlux { .. } => 0.0,
    };
    let mut r_total = r_in_film + r_out_film;
    for rep in &layer_reports {
        r_total += rep.thermal_resistance_m2_k_w + rep.contact_resistance_after_m2_k_w;
    }

    let balance_res = indoor_flux_w_m2 - outdoor_flux_w_m2;
    let flux_scale = indoor_flux_w_m2.abs().max(outdoor_flux_w_m2.abs()).max(1.0);

    Ok(SteadyEnvelopeSolution {
        area_m2,
        total_thickness_m: layout.total_thickness_m,
        cell_centers_m: layout.cell_centers_m,
        cell_widths_m: layout.cell_widths_m,
        cell_temperatures_k: temps,
        indoor_surface_temp_k,
        outdoor_surface_temp_k,
        indoor_flux_w_m2,
        outdoor_flux_w_m2,
        total_heat_rate_w: area_m2 * indoor_flux_w_m2,
        total_thermal_resistance_m2_k_w: r_total,
        overall_u_value_w_m2_k: 1.0 / r_total,
        max_interface_flux_defect_w_m2,
        energy_balance_residual_w_m2: balance_res,
        relative_energy_balance_err: balance_res.abs() / flux_scale,
        linear_relative_residual: linear_rel_res,
        nonlinear_iterations: iterations,
        layers: layer_reports,
    })
}

/// Evaluate net outward conductive+boundary heat rate `F_c(T)` `[W]` on each cell
/// `c = 0..n-1` at temperatures `t`, returning `(outward_rates, q_in_w, q_out_w)`.
fn eval_cell_net_outward_rates(
    layout: &CellGridLayout,
    cell_k: &[f64],
    g_faces: &[f64],
    area_m2: f64,
    indoor: WallFaceBoundary,
    outdoor: WallFaceBoundary,
    t: &[f64],
    out_f: &mut [f64],
) -> (f64, f64) {
    let n = layout.total_cells;
    for val in out_f.iter_mut() {
        *val = 0.0;
    }
    let q_in_w = boundary_inward_heat_rate_w(indoor, layout.cell_widths_m[0], cell_k[0], area_m2, t[0]);
    let q_out_inward_w = boundary_inward_heat_rate_w(
        outdoor,
        layout.cell_widths_m[n - 1],
        cell_k[n - 1],
        area_m2,
        t[n - 1],
    );
    out_f[0] -= q_in_w;
    out_f[n - 1] -= q_out_inward_w;
    for c in 0..n.saturating_sub(1) {
        let q_face = g_faces[c] * (t[c] - t[c + 1]);
        out_f[c] += q_face;
        out_f[c + 1] -= q_face;
    }
    (q_in_w, -q_out_inward_w)
}

#[allow(clippy::too_many_arguments)]
fn solve_sdirk_stage(
    layers: &[EnvelopeLayerSpec],
    layout: &CellGridLayout,
    area_m2: f64,
    t_base: &[f64],
    stage_weight_dt: f64,
    stage_dt: f64,
    explicit_f_term: Option<&[f64]>,
    indoor: WallFaceBoundary,
    outdoor: WallFaceBoundary,
    config: &EnvelopeSolveConfig,
    ws: &mut TridiagonalWorkspace,
    cx: &Cx<'_>,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64, f64), BuildingEnvelopeError> {
    // Solves for increment `delta_t = T_stage - T_base`:
    //   V_c * bar_Cv(T_base, T_stage) / stage_dt * delta_t_c
    //     + stage_weight_ratio * F_c(T_stage) + explicit_f_term[c] = 0
    // where `stage_weight_ratio = stage_weight_dt / stage_dt` (`1.0` for stage 1, `gamma` for stage 2).
    let n = layout.total_cells;
    let ratio = stage_weight_dt / stage_dt;
    let mut t_stage = t_base.to_vec();
    let mut delta_t = vec![0.0_f64; n];
    let mut cell_k = vec![0.0_f64; n];
    let mut cell_cv_sec = vec![0.0_f64; n];
    let mut lower = vec![0.0_f64; n.saturating_sub(1)];
    let mut diag = vec![0.0_f64; n];
    let mut upper = vec![0.0_f64; n.saturating_sub(1)];
    let mut rhs = vec![0.0_f64; n];
    let mut f_base = vec![0.0_f64; n];
    let mut f_stage = vec![0.0_f64; n];
    let mut next_delta = vec![0.0_f64; n];
    let any_temp_dependent = layers.iter().any(|l| l.temperature_axis.is_some());

    let mut last_rel = 0.0_f64;

    for _iter in 1..=config.max_nonlinear_iterations {
        cx.checkpoint()?;

        for (layer_idx, layer) in layers.iter().enumerate() {
            let (start, end) = layout.layer_cell_ranges[layer_idx];
            if layer.temperature_axis.is_none() {
                let (k_val, _) = eval_pack_scalar(
                    layer_idx,
                    layer,
                    &layer.conductivity_key,
                    THERMAL_CONDUCTIVITY_DIMS,
                    "thermal_conductivity",
                    t_stage[start],
                )?;
                let cv_val = eval_secant_volumetric_capacity(
                    layer_idx,
                    layer,
                    t_base[start],
                    t_stage[start],
                )?;
                for c in start..end {
                    cell_k[c] = k_val;
                    cell_cv_sec[c] = cv_val;
                }
            } else {
                for c in start..end {
                    let (k_val, _) = eval_pack_scalar(
                        layer_idx,
                        layer,
                        &layer.conductivity_key,
                        THERMAL_CONDUCTIVITY_DIMS,
                        "thermal_conductivity",
                        t_stage[c],
                    )?;
                    let cv_val =
                        eval_secant_volumetric_capacity(layer_idx, layer, t_base[c], t_stage[c])?;
                    cell_k[c] = k_val;
                    cell_cv_sec[c] = cv_val;
                }
            }
        }

        let g_faces = face_conductances_w_k(layout, &cell_k, area_m2);
        let (g_in, _) =
            boundary_conductance_and_source(indoor, layout.cell_widths_m[0], cell_k[0], area_m2);
        let (g_out, _) = boundary_conductance_and_source(
            outdoor,
            layout.cell_widths_m[n - 1],
            cell_k[n - 1],
            area_m2,
        );

        let _ = eval_cell_net_outward_rates(
            layout, &cell_k, &g_faces, area_m2, indoor, outdoor, t_base, &mut f_base,
        );

        for c in 0..n {
            let cap_over_dt = (area_m2 * layout.cell_widths_m[c] * cell_cv_sec[c]) / stage_dt;
            let mut d = cap_over_dt;
            if c == 0 {
                d += ratio * g_in;
            } else {
                let g_l = ratio * g_faces[c - 1];
                lower[c - 1] = -g_l;
                d += g_l;
            }
            if c + 1 == n {
                d += ratio * g_out;
            } else {
                let g_r = ratio * g_faces[c];
                upper[c] = -g_r;
                d += g_r;
            }
            diag[c] = d;
            let explicit_part = explicit_f_term.map_or(0.0, |v| v[c]);
            rhs[c] = -ratio * f_base[c] - explicit_part;
        }

        let mut cancelled = false;
        ws.solve_into(&lower, &diag, &upper, &rhs, &mut next_delta, || {
            if cx.checkpoint().is_err() {
                cancelled = true;
                true
            } else {
                false
            }
        })
        .map_err(|_| {
            if cancelled {
                BuildingEnvelopeError::Cancelled
            } else {
                BuildingEnvelopeError::LinearSolverFailed("transient SDIRK2 stage solve")
            }
        })?;

        let mut max_rel = 0.0_f64;
        for c in 0..n {
            let updated_delta = delta_t[c] + config.relaxation * (next_delta[c] - delta_t[c]);
            let t_new = t_base[c] + updated_delta;
            if !t_new.is_finite() || t_new <= 0.0 {
                return Err(BuildingEnvelopeError::NonPositiveTemperature {
                    cell: c,
                    temperature_k: t_new,
                });
            }
            let diff = (updated_delta - delta_t[c]).abs();
            let rel = diff / t_new.abs().max(1.0);
            if rel > max_rel {
                max_rel = rel;
            }
            delta_t[c] = updated_delta;
            t_stage[c] = t_new;
        }
        last_rel = max_rel;

        if !any_temp_dependent || max_rel <= config.nonlinear_tolerance {
            // Re-evaluate final stage fluxes with the converged conductivity field.
            let (q_in_w, q_out_w) = eval_cell_net_outward_rates(
                layout,
                &cell_k,
                &g_faces,
                area_m2,
                indoor,
                outdoor,
                &t_stage,
                &mut f_stage,
            );
            // Verify final stage temperatures are inside compiled pack domains.
            if any_temp_dependent {
                for (layer_idx, layer) in layers.iter().enumerate() {
                    if layer.temperature_axis.is_some() {
                        let (start, end) = layout.layer_cell_ranges[layer_idx];
                        for c in start..end {
                            let _ = eval_pack_scalar(
                                layer_idx,
                                layer,
                                &layer.conductivity_key,
                                THERMAL_CONDUCTIVITY_DIMS,
                                "thermal_conductivity",
                                t_stage[c],
                            )?;
                            let _ = eval_layer_volumetric_capacity(layer_idx, layer, t_stage[c])?;
                        }
                    }
                }
            }
            return Ok((
                t_stage,
                delta_t,
                cell_k,
                cell_cv_sec,
                f_stage,
                q_in_w,
                q_out_w,
            ));
        }
    }

    Err(BuildingEnvelopeError::DidNotConverge {
        iterations: config.max_nonlinear_iterations,
        max_relative_change: last_rel,
    })
}

/// Integrate transient 1-D multilayer building-envelope heat conduction with
/// L-stable 2-stage SDIRK2 (`fs_time::SDIRK2_GAMMA`).
///
/// Requires BOTH thermal conductivity AND compatible volumetric heat capacity
/// (`volumetric_capacity` or `density` + `specific_heat_capacity`) on every
/// layer across the entire solved temperature trajectory.
///
/// # Errors
/// Refuses missing heat capacity (`MissingHeatCapacityForTransient`),
/// out-of-domain temperatures/moisture/thickness (`MatDbRefused`), invalid
/// inputs, non-positive temperatures, solver breakdown, or cancellation.
#[allow(clippy::too_many_arguments)]
pub fn solve_transient_layered_wall<F>(
    layers: &[EnvelopeLayerSpec],
    area_m2: f64,
    initial_temperatures_k: &[f64],
    dt_s: f64,
    num_steps: usize,
    mut boundaries_at_time: F,
    config: &EnvelopeSolveConfig,
    cx: &Cx<'_>,
) -> Result<TransientEnvelopeSolution, BuildingEnvelopeError>
where
    F: FnMut(f64) -> (WallFaceBoundary, WallFaceBoundary),
{
    cx.checkpoint()?;
    if !area_m2.is_finite() || area_m2 <= 0.0 {
        return Err(BuildingEnvelopeError::InvalidInput(
            "area_m2 must be finite and positive",
        ));
    }
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(BuildingEnvelopeError::InvalidInput(
            "dt_s must be finite and positive",
        ));
    }
    if num_steps == 0 {
        return Err(BuildingEnvelopeError::InvalidInput(
            "num_steps must be at least 1",
        ));
    }
    config.validate()?;
    let layout = build_cell_layout(layers)?;
    let n = layout.total_cells;
    if initial_temperatures_k.len() != n {
        return Err(BuildingEnvelopeError::InvalidInput(
            "initial_temperatures_k length must match total cell count",
        ));
    }
    for (c, &t) in initial_temperatures_k.iter().enumerate() {
        if !t.is_finite() || t <= 0.0 {
            return Err(BuildingEnvelopeError::NonPositiveTemperature {
                cell: c,
                temperature_k: t,
            });
        }
    }

    // Up-front transient admission: every layer must provide valid conductivity
    // AND valid heat capacity at its initial temperature.
    for (layer_idx, layer) in layers.iter().enumerate() {
        let (start, end) = layout.layer_cell_ranges[layer_idx];
        for c in start..end {
            let _ = eval_pack_scalar(
                layer_idx,
                layer,
                &layer.conductivity_key,
                THERMAL_CONDUCTIVITY_DIMS,
                "thermal_conductivity",
                initial_temperatures_k[c],
            )?;
            let _ = eval_layer_volumetric_capacity(layer_idx, layer, initial_temperatures_k[c])?;
        }
    }

    let mut ws = TridiagonalWorkspace::new(n)
        .map_err(|_| BuildingEnvelopeError::LinearSolverFailed("transient tridiagonal init"))?;
    let mut temps = initial_temperatures_k.to_vec();
    let mut steps = Vec::with_capacity(num_steps);
    let mut cumulative_indoor_energy_j = 0.0_f64;
    let mut cumulative_outdoor_energy_j = 0.0_f64;
    let mut cumulative_stored_change_j = 0.0_f64;
    let mut max_step_relative_energy_err = 0.0_f64;
    let mut explicit_f = vec![0.0_f64; n];

    let g = SDIRK2_GAMMA;
    let one_minus_g = 1.0 - g;

    for step_idx in 0..num_steps {
        cx.checkpoint()?;
        let t_start = (step_idx as f64) * dt_s;
        let t_stage1 = t_start + g * dt_s;
        let t_end = ((step_idx + 1) as f64) * dt_s;

        let (in_1, out_1) = boundaries_at_time(t_stage1);
        in_1.validate()?;
        out_1.validate()?;
        let (in_2, out_2) = boundaries_at_time(t_end);
        in_2.validate()?;
        out_2.validate()?;

        // Stage 1: V * bar_Cv / (g * dt) * (T1 - Tn) + F(T1) = 0
        let (_t1, _dt1, _k1, _cv1, f1, q_in_1, q_out_1) = solve_sdirk_stage(
            layers,
            &layout,
            area_m2,
            &temps,
            g * dt_s,
            g * dt_s,
            None,
            in_1,
            out_1,
            config,
            &mut ws,
            cx,
        )?;

        // Stage 2: V * bar_Cv / dt * (Tn+1 - Tn) + (1 - g) * F(T1) + g * F(Tn+1) = 0
        for c in 0..n {
            explicit_f[c] = one_minus_g * f1[c];
        }
        let (t2, dt2, k2, cv2_sec, _f2, q_in_2, q_out_2) = solve_sdirk_stage(
            layers,
            &layout,
            area_m2,
            &temps,
            g * dt_s,
            dt_s,
            Some(&explicit_f),
            in_2,
            out_2,
            config,
            &mut ws,
            cx,
        )?;

        let mut stored_change_j = 0.0_f64;
        for c in 0..n {
            stored_change_j += area_m2 * layout.cell_widths_m[c] * cv2_sec[c] * dt2[c];
        }
        let q_in_avg_w = one_minus_g * q_in_1 + g * q_in_2;
        let q_out_avg_w = one_minus_g * q_out_1 + g * q_out_2;
        let step_in_j = dt_s * q_in_avg_w;
        let step_out_j = dt_s * q_out_avg_w;
        let step_res_j = stored_change_j - (step_in_j - step_out_j);
        let step_scale_j = stored_change_j
            .abs()
            .max(step_in_j.abs())
            .max(step_out_j.abs())
            .max(1.0);
        let step_rel_err = step_res_j.abs() / step_scale_j;
        if step_rel_err > max_step_relative_energy_err {
            max_step_relative_energy_err = step_rel_err;
        }

        let indoor_flux = q_in_avg_w / area_m2;
        let outdoor_flux = q_out_avg_w / area_m2;
        let indoor_surf = boundary_surface_temp_k(
            in_2,
            q_in_2 / area_m2,
            layout.cell_widths_m[0],
            k2[0],
            t2[0],
        );
        let outdoor_surf = boundary_surface_temp_k(
            out_2,
            -q_out_2 / area_m2,
            layout.cell_widths_m[n - 1],
            k2[n - 1],
            t2[n - 1],
        );

        cumulative_indoor_energy_j += step_in_j;
        cumulative_outdoor_energy_j += step_out_j;
        cumulative_stored_change_j += stored_change_j;
        temps = t2;

        steps.push(TransientStepSample {
            time_s: t_end,
            indoor_surface_temp_k: indoor_surf,
            outdoor_surface_temp_k: outdoor_surf,
            indoor_flux_w_m2: indoor_flux,
            outdoor_flux_w_m2: outdoor_flux,
            stored_energy_change_j: stored_change_j,
            energy_balance_residual_j: step_res_j,
            relative_energy_balance_err: step_rel_err,
        });
    }

    let cum_res_j =
        cumulative_stored_change_j - (cumulative_indoor_energy_j - cumulative_outdoor_energy_j);
    let cum_scale_j = cumulative_stored_change_j
        .abs()
        .max(cumulative_indoor_energy_j.abs())
        .max(cumulative_outdoor_energy_j.abs())
        .max(1.0);

    Ok(TransientEnvelopeSolution {
        area_m2,
        total_time_s: (num_steps as f64) * dt_s,
        cell_centers_m: layout.cell_centers_m,
        cell_widths_m: layout.cell_widths_m,
        final_temperatures_k: temps,
        cumulative_indoor_energy_j,
        cumulative_outdoor_energy_j,
        cumulative_stored_change_j,
        max_step_relative_energy_err,
        cumulative_energy_residual_j: cum_res_j,
        cumulative_relative_energy_err: cum_res_j.abs() / cum_scale_j,
        steps,
    })
}

/// Fixed-capacity zero-allocation state for [`LayeredWallComponent`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayeredWallState {
    /// Active cell count (`1..=MAX_COMPONENT_CELLS`).
    pub cell_count: usize,
    /// Cell center temperatures `[K]` for `0..cell_count` (unused entries `0.0`).
    pub cell_temps_k: [f64; MAX_COMPONENT_CELLS],
}

impl LayeredWallState {
    /// Create a uniform initial temperature state for `cell_count` cells.
    ///
    /// # Errors
    /// Refuses zero or oversized `cell_count` or non-positive temperature.
    pub fn uniform(cell_count: usize, temperature_k: f64) -> Result<Self, BuildingEnvelopeError> {
        if cell_count == 0 || cell_count > MAX_COMPONENT_CELLS {
            return Err(BuildingEnvelopeError::InvalidInput(
                "cell_count must lie in 1..=MAX_COMPONENT_CELLS",
            ));
        }
        if !temperature_k.is_finite() || temperature_k <= 0.0 {
            return Err(BuildingEnvelopeError::NonPositiveTemperature {
                cell: 0,
                temperature_k,
            });
        }
        let mut cell_temps_k = [0.0_f64; MAX_COMPONENT_CELLS];
        for slot in &mut cell_temps_k[..cell_count] {
            *slot = temperature_k;
        }
        Ok(Self {
            cell_count,
            cell_temps_k,
        })
    }

    fn is_valid_for(&self, expected_cells: usize) -> bool {
        if self.cell_count != expected_cells || expected_cells == 0 || expected_cells > MAX_COMPONENT_CELLS {
            return false;
        }
        self.cell_temps_k[..expected_cells]
            .iter()
            .all(|t| t.is_finite() && *t > 0.0)
    }
}

/// Zero-allocation L3 `Component` v1 + `PortTangent` owner representing a
/// resolved multi-layer building wall coupled to indoor and outdoor
/// `ThermalTempHeatFlow` ports.
///
/// Built directly from compiled `fs-matdb::NormalizedPack` layers via
/// [`Self::from_specs_at_reference`]. Uses unconditionally positive, strictly
/// diagonally dominant backward-Euler tridiagonal stepping on stack storage
/// (zero heap allocation in `propose`, `jvp`, and `vjp`) with exact First-Law
/// energy conservation and non-negative Second-Law entropy production.
#[derive(Debug, Clone)]
pub struct LayeredWallComponent {
    cell_count: usize,
    area_m2: f64,
    total_thickness_m: f64,
    h_indoor_w_m2_k: f64,
    h_outdoor_w_m2_k: f64,
    g_indoor_w_k: f64,
    g_outdoor_w_k: f64,
    cell_widths_m: [f64; MAX_COMPONENT_CELLS],
    cell_capacities_j_k: [f64; MAX_COMPONENT_CELLS],
    face_conductances_w_k: [f64; MAX_COMPONENT_CELLS],
    pack_hashes: Vec<ContentHash>,
    ports: [PortSpec; 5],
}

fn heat_effort_in_port(name: &'static str) -> Result<PortSpec, BuildingEnvelopeError> {
    let id = StableId::new(name)
        .map_err(|_| BuildingEnvelopeError::InvalidInput("invalid port StableId"))?;
    PortSpec::heat(id, PortRole::EffortIn)
        .map_err(|_| BuildingEnvelopeError::InvalidInput("invalid heat port specification"))
}

fn signal_out_port(name: &'static str) -> Result<PortSpec, BuildingEnvelopeError> {
    let id = StableId::new(name)
        .map_err(|_| BuildingEnvelopeError::InvalidInput("invalid port StableId"))?;
    Ok(PortSpec::signal_out(id, NonZeroUsize::MIN))
}

/// Stack-resident Thomas solver for strictly diagonally dominant SPD tridiagonal
/// system `diag[i] * x[i] + lower[i-1] * x[i-1] + upper[i] * x[i+1] = rhs[i]`.
fn solve_thomas_stack(
    n: usize,
    lower: &[f64; MAX_COMPONENT_CELLS],
    diag: &[f64; MAX_COMPONENT_CELLS],
    upper: &[f64; MAX_COMPONENT_CELLS],
    rhs: &[f64; MAX_COMPONENT_CELLS],
    out: &mut [f64; MAX_COMPONENT_CELLS],
) -> Result<(), BuildingEnvelopeError> {
    if n == 0 || n > MAX_COMPONENT_CELLS {
        return Err(BuildingEnvelopeError::LinearSolverFailed(
            "invalid stack tridiagonal dimension",
        ));
    }
    let mut c_prime = [0.0_f64; MAX_COMPONENT_CELLS];
    let mut d_prime = [0.0_f64; MAX_COMPONENT_CELLS];

    let b0 = diag[0];
    if !b0.is_finite() || b0 <= 0.0 {
        return Err(BuildingEnvelopeError::LinearSolverFailed(
            "non-positive first tridiagonal pivot",
        ));
    }
    if n > 1 {
        c_prime[0] = upper[0] / b0;
    }
    d_prime[0] = rhs[0] / b0;

    for i in 1..n {
        let m = diag[i] - lower[i - 1] * c_prime[i - 1];
        if !m.is_finite() || m <= 0.0 {
            return Err(BuildingEnvelopeError::LinearSolverFailed(
                "non-positive tridiagonal pivot",
            ));
        }
        if i + 1 < n {
            c_prime[i] = upper[i] / m;
        }
        d_prime[i] = (rhs[i] - lower[i - 1] * d_prime[i - 1]) / m;
    }

    out[n - 1] = d_prime[n - 1];
    if !out[n - 1].is_finite() {
        return Err(BuildingEnvelopeError::LinearSolverFailed(
            "non-finite tridiagonal solution",
        ));
    }
    for i in (0..(n - 1)).rev() {
        let val = d_prime[i] - c_prime[i] * out[i + 1];
        if !val.is_finite() {
            return Err(BuildingEnvelopeError::LinearSolverFailed(
                "non-finite tridiagonal back-substitution",
            ));
        }
        out[i] = val;
    }
    Ok(())
}

impl LayeredWallComponent {
    /// Construct a [`LayeredWallComponent`] directly from compiled
    /// `fs-matdb::NormalizedPack` layers evaluated at `reference_temp_k` [K],
    /// with convective indoor/outdoor film coefficients `h_indoor_w_m2_k` and
    /// `h_outdoor_w_m2_k` `[W / (m^2 K)]`.
    ///
    /// # Errors
    /// Refuses layers lacking heat capacity (`MissingHeatCapacityForTransient`),
    /// out-of-domain queries (`MatDbRefused`), invalid dimensions/films, or
    /// cell counts exceeding [`MAX_COMPONENT_CELLS`].
    pub fn from_specs_at_reference(
        layers: &[EnvelopeLayerSpec],
        area_m2: f64,
        h_indoor_w_m2_k: f64,
        h_outdoor_w_m2_k: f64,
        reference_temp_k: f64,
    ) -> Result<Self, BuildingEnvelopeError> {
        if !area_m2.is_finite() || area_m2 <= 0.0 {
            return Err(BuildingEnvelopeError::InvalidInput(
                "area_m2 must be finite and positive",
            ));
        }
        if !h_indoor_w_m2_k.is_finite() || h_indoor_w_m2_k <= 0.0 {
            return Err(BuildingEnvelopeError::InvalidInput(
                "h_indoor_w_m2_k must be finite and positive",
            ));
        }
        if !h_outdoor_w_m2_k.is_finite() || h_outdoor_w_m2_k <= 0.0 {
            return Err(BuildingEnvelopeError::InvalidInput(
                "h_outdoor_w_m2_k must be finite and positive",
            ));
        }
        if !reference_temp_k.is_finite() || reference_temp_k <= 0.0 {
            return Err(BuildingEnvelopeError::NonPositiveTemperature {
                cell: usize::MAX,
                temperature_k: reference_temp_k,
            });
        }
        let layout = build_cell_layout(layers)?;
        if layout.total_cells > MAX_COMPONENT_CELLS {
            return Err(BuildingEnvelopeError::InvalidInput(
                "LayeredWallComponent cell count exceeds MAX_COMPONENT_CELLS (64)",
            ));
        }

        let mut cell_k = [0.0_f64; MAX_COMPONENT_CELLS];
        let mut cell_widths_m = [0.0_f64; MAX_COMPONENT_CELLS];
        let mut cell_capacities_j_k = [0.0_f64; MAX_COMPONENT_CELLS];
        let mut pack_hashes = Vec::with_capacity(layers.len());

        for (layer_idx, layer) in layers.iter().enumerate() {
            let (k_val, _) = eval_pack_scalar(
                layer_idx,
                layer,
                &layer.conductivity_key,
                THERMAL_CONDUCTIVITY_DIMS,
                "thermal_conductivity",
                reference_temp_k,
            )?;
            let cv_val = eval_layer_volumetric_capacity(layer_idx, layer, reference_temp_k)?;
            pack_hashes.push(layer.pack.content_hash());
            let (start, end) = layout.layer_cell_ranges[layer_idx];
            for c in start..end {
                let dx = layout.cell_widths_m[c];
                cell_widths_m[c] = dx;
                cell_k[c] = k_val;
                cell_capacities_j_k[c] = area_m2 * dx * cv_val;
            }
        }

        let n = layout.total_cells;
        let mut face_conductances_w_k = [0.0_f64; MAX_COMPONENT_CELLS];
        for c in 0..n.saturating_sub(1) {
            let r_face = 0.5 * cell_widths_m[c] / cell_k[c]
                + layout.face_contact_r[c]
                + 0.5 * cell_widths_m[c + 1] / cell_k[c + 1];
            face_conductances_w_k[c] = area_m2 / r_face;
        }
        let g_indoor_w_k = area_m2 / (1.0 / h_indoor_w_m2_k + 0.5 * cell_widths_m[0] / cell_k[0]);
        let g_outdoor_w_k =
            area_m2 / (1.0 / h_outdoor_w_m2_k + 0.5 * cell_widths_m[n - 1] / cell_k[n - 1]);

        Ok(Self {
            cell_count: n,
            area_m2,
            total_thickness_m: layout.total_thickness_m,
            h_indoor_w_m2_k,
            h_outdoor_w_m2_k,
            g_indoor_w_k,
            g_outdoor_w_k,
            cell_widths_m,
            cell_capacities_j_k,
            face_conductances_w_k,
            pack_hashes,
            ports: [
                heat_effort_in_port("indoor_surface")?,
                heat_effort_in_port("outdoor_surface")?,
                signal_out_port("indoor_surface_temp_k")?,
                signal_out_port("outdoor_surface_temp_k")?,
                signal_out_port("mean_wall_temp_k")?,
            ],
        })
    }

    /// Number of finite cells owned by this component.
    #[must_use]
    pub const fn cell_count(&self) -> usize {
        self.cell_count
    }

    fn assemble_backward_euler_matrix(
        &self,
        dt_s: f64,
        lower: &mut [f64; MAX_COMPONENT_CELLS],
        diag: &mut [f64; MAX_COMPONENT_CELLS],
        upper: &mut [f64; MAX_COMPONENT_CELLS],
    ) {
        let n = self.cell_count;
        for c in 0..n {
            let mut d = self.cell_capacities_j_k[c] / dt_s;
            if c == 0 {
                d += self.g_indoor_w_k;
            } else {
                let g_l = self.face_conductances_w_k[c - 1];
                lower[c - 1] = -g_l;
                d += g_l;
            }
            if c + 1 == n {
                d += self.g_outdoor_w_k;
            } else {
                let g_r = self.face_conductances_w_k[c];
                upper[c] = -g_r;
                d += g_r;
            }
            diag[c] = d;
        }
    }

    fn parse_inputs(inputs: &[f64]) -> Result<(f64, f64), BuildingEnvelopeError> {
        if inputs.len() != 2 {
            return Err(BuildingEnvelopeError::VectorLength {
                vector: "inputs",
                expected: 2,
                actual: inputs.len(),
            });
        }
        let t_in = inputs[0];
        let t_out = inputs[1];
        if !t_in.is_finite() || t_in <= 0.0 {
            return Err(BuildingEnvelopeError::NonPositiveTemperature {
                cell: usize::MAX,
                temperature_k: t_in,
            });
        }
        if !t_out.is_finite() || t_out <= 0.0 {
            return Err(BuildingEnvelopeError::NonPositiveTemperature {
                cell: usize::MAX,
                temperature_k: t_out,
            });
        }
        Ok((t_in, t_out))
    }
}

impl Component for LayeredWallComponent {
    type State = LayeredWallState;
    type Error = BuildingEnvelopeError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-thermal::building_envelope::LayeredWallComponent",
        state_family: "layered-building-wall",
        schema_grammar: "cell_count u64; cell_temps_k [f64; cell_count]",
        codec_grammar: "u64 length prefix followed by cell_count IEEE-754 f64 bit words",
        codec_version: 1,
    });

    fn encode_state(&self, state: &LayeredWallState, words: &mut Vec<u64>) -> bool {
        if !state.is_valid_for(self.cell_count) {
            return false;
        }
        words.push(self.cell_count as u64);
        for &t in &state.cell_temps_k[..self.cell_count] {
            words.push(t.to_bits());
        }
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<LayeredWallState> {
        let (&count_word, tail) = words.split_first()?;
        if count_word != self.cell_count as u64 || tail.len() != self.cell_count {
            return None;
        }
        let mut cell_temps_k = [0.0_f64; MAX_COMPONENT_CELLS];
        for (idx, &bits) in tail.iter().enumerate() {
            cell_temps_k[idx] = f64::from_bits(bits);
        }
        let state = LayeredWallState {
            cell_count: self.cell_count,
            cell_temps_k,
        };
        state.is_valid_for(self.cell_count).then_some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend([
            self.cell_count as u64,
            self.area_m2.to_bits(),
            self.total_thickness_m.to_bits(),
            self.h_indoor_w_m2_k.to_bits(),
            self.h_outdoor_w_m2_k.to_bits(),
            self.g_indoor_w_k.to_bits(),
            self.g_outdoor_w_k.to_bits(),
        ]);
        for c in 0..self.cell_count {
            words.push(self.cell_widths_m[c].to_bits());
            words.push(self.cell_capacities_j_k[c].to_bits());
        }
        for c in 0..self.cell_count.saturating_sub(1) {
            words.push(self.face_conductances_w_k[c].to_bits());
        }
        for hash in &self.pack_hashes {
            for chunk in hash.as_bytes().chunks_exact(8) {
                let mut arr = [0u8; 8];
                arr.copy_from_slice(chunk);
                words.push(u64::from_le_bytes(arr));
            }
        }
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &LayeredWallState) -> Result<f64, BuildingEnvelopeError> {
        if !state.is_valid_for(self.cell_count) {
            return Err(BuildingEnvelopeError::InvalidInput(
                "invalid LayeredWallState in stored_energy_j",
            ));
        }
        let mut u = 0.0_f64;
        for c in 0..self.cell_count {
            u += self.cell_capacities_j_k[c] * state.cell_temps_k[c];
        }
        if !u.is_finite() {
            return Err(BuildingEnvelopeError::InvalidInput(
                "non-finite stored_energy_j",
            ));
        }
        Ok(u)
    }

    fn end_of_step(&self, _port: usize) -> EndOfStep {
        EndOfStep::Untold
    }

    fn propose(
        &self,
        old: &LayeredWallState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut LayeredWallState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, BuildingEnvelopeError> {
        cx.checkpoint()?;
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(BuildingEnvelopeError::InvalidInput(
                "dt_s must be finite and positive",
            ));
        }
        if outputs.len() != 5 {
            return Err(BuildingEnvelopeError::VectorLength {
                vector: "outputs",
                expected: 5,
                actual: outputs.len(),
            });
        }
        if !old.is_valid_for(self.cell_count) {
            return Err(BuildingEnvelopeError::InvalidInput(
                "invalid old LayeredWallState",
            ));
        }
        let (t_in, t_out) = Self::parse_inputs(inputs)?;
        let n = self.cell_count;

        let mut lower = [0.0_f64; MAX_COMPONENT_CELLS];
        let mut diag = [0.0_f64; MAX_COMPONENT_CELLS];
        let mut upper = [0.0_f64; MAX_COMPONENT_CELLS];
        let mut rhs = [0.0_f64; MAX_COMPONENT_CELLS];
        let mut delta_t = [0.0_f64; MAX_COMPONENT_CELLS];

        self.assemble_backward_euler_matrix(dt_s, &mut lower, &mut diag, &mut upper);

        // Cancellation-free increment RHS: net heat rate entering cell c at T_old.
        rhs[0] += self.g_indoor_w_k * (t_in - old.cell_temps_k[0]);
        rhs[n - 1] += self.g_outdoor_w_k * (t_out - old.cell_temps_k[n - 1]);
        for c in 0..n.saturating_sub(1) {
            let q_face = self.face_conductances_w_k[c]
                * (old.cell_temps_k[c] - old.cell_temps_k[c + 1]);
            rhs[c] -= q_face;
            rhs[c + 1] += q_face;
        }

        solve_thomas_stack(n, &lower, &diag, &upper, &rhs, &mut delta_t)?;

        let mut new_temps = [0.0_f64; MAX_COMPONENT_CELLS];
        let mut stored_change_j = 0.0_f64;
        let mut u_old = 0.0_f64;
        let mut u_new = 0.0_f64;
        let mut t_mean_num = 0.0_f64;
        for c in 0..n {
            let t_new = old.cell_temps_k[c] + delta_t[c];
            if !t_new.is_finite() || t_new <= 0.0 {
                return Ok(Proposal::Shorten { dt_s: 0.5 * dt_s });
            }
            new_temps[c] = t_new;
            let cap = self.cell_capacities_j_k[c];
            u_old += cap * old.cell_temps_k[c];
            u_new += cap * t_new;
            stored_change_j += cap * delta_t[c];
            t_mean_num += self.cell_widths_m[c] * t_new;
        }

        let q_indoor_in_w = self.g_indoor_w_k * (t_in - new_temps[0]);
        let q_outdoor_in_w = self.g_outdoor_w_k * (t_out - new_temps[n - 1]);
        let t_surf_in_k = t_in - q_indoor_in_w / (self.h_indoor_w_m2_k * self.area_m2);
        let t_surf_out_k = t_out - q_outdoor_in_w / (self.h_outdoor_w_m2_k * self.area_m2);
        let t_mean_k = t_mean_num / self.total_thickness_m;

        // Exact Second-Law conduction entropy production across boundary & interior conductances.
        let mut s_gen = 0.0_f64;
        let dt_in = t_in - new_temps[0];
        s_gen += dt_s * self.g_indoor_w_k * dt_in * dt_in / (t_in * new_temps[0]);
        let dt_out = t_out - new_temps[n - 1];
        s_gen += dt_s * self.g_outdoor_w_k * dt_out * dt_out / (t_out * new_temps[n - 1]);
        for c in 0..n.saturating_sub(1) {
            let d = new_temps[c] - new_temps[c + 1];
            s_gen += dt_s * self.face_conductances_w_k[c] * d * d
                / (new_temps[c] * new_temps[c + 1]);
        }

        let scale_j = u_old.abs()
            + u_new.abs()
            + stored_change_j.abs()
            + dt_s * (q_indoor_in_w.abs() + q_outdoor_in_w.abs());
        let energy_tol_j = (512.0 * f64::EPSILON * scale_j).max(1.0e-12);

        *new = LayeredWallState {
            cell_count: n,
            cell_temps_k: new_temps,
        };
        outputs[0] = q_indoor_in_w;
        outputs[1] = q_outdoor_in_w;
        outputs[2] = t_surf_in_k;
        outputs[3] = t_surf_out_k;
        outputs[4] = t_mean_k;

        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: s_gen.max(0.0),
            energy_tolerance_j: energy_tol_j,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl PortTangent for LayeredWallComponent {
    fn jvp(
        &self,
        old: &LayeredWallState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), BuildingEnvelopeError> {
        cx.checkpoint()?;
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(BuildingEnvelopeError::InvalidInput(
                "dt_s must be finite and positive",
            ));
        }
        if !old.is_valid_for(self.cell_count) {
            return Err(BuildingEnvelopeError::InvalidInput(
                "invalid old LayeredWallState",
            ));
        }
        let _ = Self::parse_inputs(inputs)?;
        if d_inputs.len() != 2 {
            return Err(BuildingEnvelopeError::VectorLength {
                vector: "d_inputs",
                expected: 2,
                actual: d_inputs.len(),
            });
        }
        if d_outputs.len() != 5 {
            return Err(BuildingEnvelopeError::VectorLength {
                vector: "d_outputs",
                expected: 5,
                actual: d_outputs.len(),
            });
        }
        if !d_inputs[0].is_finite() || !d_inputs[1].is_finite() {
            return Err(BuildingEnvelopeError::InvalidInput("d_inputs must be finite"));
        }

        let n = self.cell_count;
        let mut lower = [0.0_f64; MAX_COMPONENT_CELLS];
        let mut diag = [0.0_f64; MAX_COMPONENT_CELLS];
        let mut upper = [0.0_f64; MAX_COMPONENT_CELLS];
        let mut rhs = [0.0_f64; MAX_COMPONENT_CELLS];
        let mut d_temps = [0.0_f64; MAX_COMPONENT_CELLS];

        self.assemble_backward_euler_matrix(dt_s, &mut lower, &mut diag, &mut upper);
        rhs[0] += self.g_indoor_w_k * d_inputs[0];
        rhs[n - 1] += self.g_outdoor_w_k * d_inputs[1];

        solve_thomas_stack(n, &lower, &diag, &upper, &rhs, &mut d_temps)?;

        let dq_in = self.g_indoor_w_k * (d_inputs[0] - d_temps[0]);
        let dq_out = self.g_outdoor_w_k * (d_inputs[1] - d_temps[n - 1]);
        let dt_surf_in = d_inputs[0] - dq_in / (self.h_indoor_w_m2_k * self.area_m2);
        let dt_surf_out = d_inputs[1] - dq_out / (self.h_outdoor_w_m2_k * self.area_m2);
        let mut dt_mean_num = 0.0_f64;
        for c in 0..n {
            dt_mean_num += self.cell_widths_m[c] * d_temps[c];
        }

        d_outputs[0] = dq_in;
        d_outputs[1] = dq_out;
        d_outputs[2] = dt_surf_in;
        d_outputs[3] = dt_surf_out;
        d_outputs[4] = dt_mean_num / self.total_thickness_m;
        Ok(())
    }

    fn vjp(
        &self,
        old: &LayeredWallState,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), BuildingEnvelopeError> {
        cx.checkpoint()?;
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(BuildingEnvelopeError::InvalidInput(
                "dt_s must be finite and positive",
            ));
        }
        if !old.is_valid_for(self.cell_count) {
            return Err(BuildingEnvelopeError::InvalidInput(
                "invalid old LayeredWallState",
            ));
        }
        let _ = Self::parse_inputs(inputs)?;
        if bar_outputs.len() != 5 {
            return Err(BuildingEnvelopeError::VectorLength {
                vector: "bar_outputs",
                expected: 5,
                actual: bar_outputs.len(),
            });
        }
        if bar_inputs.len() != 2 {
            return Err(BuildingEnvelopeError::VectorLength {
                vector: "bar_inputs",
                expected: 2,
                actual: bar_inputs.len(),
            });
        }
        if bar_outputs.iter().any(|v| !v.is_finite()) {
            return Err(BuildingEnvelopeError::InvalidInput(
                "bar_outputs must be finite",
            ));
        }

        // Exact discrete adjoint using symmetry of M = diag(C/dt) + K:
        // d_outputs = J * d_inputs; assemble cotangents of d_temps and solve M * lambda = bar_temps.
        let n = self.cell_count;
        let mut lower = [0.0_f64; MAX_COMPONENT_CELLS];
        let mut diag = [0.0_f64; MAX_COMPONENT_CELLS];
        let mut upper = [0.0_f64; MAX_COMPONENT_CELLS];
        let mut bar_temps = [0.0_f64; MAX_COMPONENT_CELLS];
        let mut lambda = [0.0_f64; MAX_COMPONENT_CELLS];

        self.assemble_backward_euler_matrix(dt_s, &mut lower, &mut diag, &mut upper);

        let inv_h_in_a = 1.0 / (self.h_indoor_w_m2_k * self.area_m2);
        let inv_h_out_a = 1.0 / (self.h_outdoor_w_m2_k * self.area_m2);

        let bar_q_in = bar_outputs[0] - bar_outputs[2] * inv_h_in_a;
        let bar_q_out = bar_outputs[1] - bar_outputs[3] * inv_h_out_a;

        let mut bar_in_direct = bar_outputs[2] + self.g_indoor_w_k * bar_q_in;
        let mut bar_out_direct = bar_outputs[3] + self.g_outdoor_w_k * bar_q_out;

        bar_temps[0] -= self.g_indoor_w_k * bar_q_in;
        bar_temps[n - 1] -= self.g_outdoor_w_k * bar_q_out;
        let inv_len = 1.0 / self.total_thickness_m;
        for c in 0..n {
            bar_temps[c] += bar_outputs[4] * (self.cell_widths_m[c] * inv_len);
        }

        solve_thomas_stack(n, &lower, &diag, &upper, &bar_temps, &mut lambda)?;
        bar_in_direct += self.g_indoor_w_k * lambda[0];
        bar_out_direct += self.g_outdoor_w_k * lambda[n - 1];

        bar_inputs[0] = bar_in_direct;
        bar_inputs[1] = bar_out_direct;
        Ok(())
    }
}
