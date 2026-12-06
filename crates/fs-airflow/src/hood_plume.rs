//! Commercial kitchen Type I / Type II exhaust hood buoyant plume, plume-heat
//! capture, makeup-air (MUA) balance, and baffle-filter grease-aerosol
//! deposition physics. The capture model gives a smooth plume-heat capture
//! efficiency, not the measured capture-and-containment (no-spill) exhaust rate
//! of a hood test (see [`HoodCaptureSolution::required_exhaust_volume_flow_m3_s`]).
//!
//! Implements three composable, deterministic `fs_math::det` physics kernels
//! supporting `KM4.4` without hard-coded lookup tables:
//!
//! 1. **Heskestad (1984) virtual-origin buoyant thermal plume**
//!    ([`evaluate_heskestad_plume`]): computes virtual origin `z_0`, entrainment
//!    and total plume mass/volume flow `V_p(z)`, centerline velocity `u_c(z)`,
//!    centerline temperature rise `Delta_T_c(z)`, and Gaussian half-width
//!    `b_Delta(z)` over ranges, griddles, fryers, ovens, and charbroilers using
//!    altitude-aware ambient air density `rho(T_inf, P_atm)`.
//! 2. **Plume-heat capture & MUA balance (ASHRAE 154 hood classes)**
//!    ([`evaluate_hood_capture`]): computes smooth, mass-bounded capture
//!    efficiency `eta_cc` as a physical function of `V_hood / V_req`, overhang,
//!    side-panel fraction, and cross-draft-to-plume momentum flux ratio
//!    `(v_cd / u_c)^2`; conserves appliance convective + radiant heat split
//!    identically (`Q_captured + Q_room == Q_c + Q_r`); and flags kitchen
//!    negative-pressure backdraft risk from MUA deficit.
//! 3. **Stokes-number baffle-filter grease-aerosol capture**
//!    ([`evaluate_baffle_grease_capture`]): computes Cunningham-slip-corrected
//!    Stokes number `St` and inertial impaction capture efficiency
//!    `eta_grease(St, St_50, n)` with exact grease mass conservation between
//!    filter deposition and duct penetration.
//!
//! ## Scope & No-Claim Boundaries
//! - Explicitly `PreOperationalDesignScreen` (`Estimated` engineering model):
//!   never certifies UL 710 hood listing, UL 1046 grease-filter listing, NFPA 96
//!   fire/grease-duct code compliance, UL 300 suppression, or OSHA/ASHRAE
//!   regulatory sign-off.

use core::fmt;
use fs_math::det;

use crate::wbgt::{STANDARD_ATMOSPHERE_PA, STANDARD_GRAVITY_M_S2};

const DRY_AIR_GAS_CONSTANT_J_KG_K: f64 = 8.314_462_618 / 0.028_964_7;
const DEFAULT_AIR_CP_J_KG_K: f64 = 1005.0;
const ENVELOPE_LEAKAGE_CD: f64 = 0.61;
const BACKDRAFT_PRESSURE_THRESHOLD_PA: f64 = 5.0;
const MIN_MUA_BALANCE_RATIO: f64 = 0.70;
const MIN_TEMPERATURE_K: f64 = 200.0;
const MAX_TEMPERATURE_K: f64 = 1200.0;
const MIN_PRESSURE_PA: f64 = 10_000.0;
const MAX_PRESSURE_PA: f64 = 500_000.0;
/// Reference mean free path of dry air at 296.15 K, 101 325 Pa [m].
const AIR_MEAN_FREE_PATH_REF_M: f64 = 6.65e-8;
const AIR_MEAN_FREE_PATH_REF_T_K: f64 = 296.15;

/// Selection of the Heskestad (1984) plume virtual-origin prescription.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VirtualOriginMode {
    /// Non-flaming heated cooking surface (`z_0 = -1.02 * D_h`), appropriate for
    /// griddles, fryers, ranges, ovens, and radiant broilers.
    NonFlamingSurface,
    /// Flaming Heskestad (1984) fire/broiler plume (`z_0 = D_h * (-1.02 + 1.4 * Q*^(2/5))`)
    /// driven by total heat release rate `total_heat_rate_w >= convective_heat_rate_w`.
    FlamingHeskestad {
        /// Total heat release rate [W] (convective + radiant).
        total_heat_rate_w: f64,
    },
    /// Caller-supplied virtual origin elevation `z_0` relative to the cooking surface [m].
    ExplicitMeters(f64),
}

/// Inputs for evaluating a Heskestad (1984) buoyant thermal plume above an appliance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeskestadPlumeInputs {
    /// Convective heat release rate entering the buoyant plume `Q_c` [W] (`>= 0`).
    pub convective_heat_rate_w: f64,
    /// Radiant heat rate emitted directly into the room `Q_r` [W] (`>= 0`).
    /// Never captured by hood airflow; enters kitchen RTU/WBGT load.
    pub radiant_heat_rate_w: f64,
    /// Effective hydraulic diameter of the heated cooking surface `D_h` [m] (`> 0`).
    pub hydraulic_diameter_m: f64,
    /// Vertical evaluation height above the cooking surface `z` [m] (`> 0`).
    pub height_above_appliance_m: f64,
    /// Ambient kitchen air temperature `T_inf` [K].
    pub ambient_temperature_k: f64,
    /// Local barometric pressure `P_atm` [Pa] (default `101_325.0` Pa).
    pub barometric_pressure_pa: f64,
    /// Ambient air specific heat capacity `c_p` [J/(kg·K)] (default `1005.0`).
    pub ambient_cp_j_kg_k: f64,
    /// Gravitational acceleration `g` [m/s²] (default `9.80665`).
    pub gravity_m_s2: f64,
    /// Virtual-origin formulation.
    pub virtual_origin_mode: VirtualOriginMode,
}

impl HeskestadPlumeInputs {
    /// Construct sea-level non-flaming cooking-appliance plume inputs.
    #[must_use]
    pub const fn cooking_surface(
        convective_heat_rate_w: f64,
        radiant_heat_rate_w: f64,
        hydraulic_diameter_m: f64,
        height_above_appliance_m: f64,
        ambient_temperature_k: f64,
    ) -> Self {
        Self {
            convective_heat_rate_w,
            radiant_heat_rate_w,
            hydraulic_diameter_m,
            height_above_appliance_m,
            ambient_temperature_k,
            barometric_pressure_pa: STANDARD_ATMOSPHERE_PA,
            ambient_cp_j_kg_k: DEFAULT_AIR_CP_J_KG_K,
            gravity_m_s2: STANDARD_GRAVITY_M_S2,
            virtual_origin_mode: VirtualOriginMode::NonFlamingSurface,
        }
    }

    /// Override barometric pressure [Pa] (e.g., `83_500.0` Pa for Denver).
    #[must_use]
    pub const fn with_barometric_pressure_pa(mut self, barometric_pressure_pa: f64) -> Self {
        self.barometric_pressure_pa = barometric_pressure_pa;
        self
    }

    /// Override the virtual-origin mode.
    #[must_use]
    pub const fn with_virtual_origin_mode(mut self, mode: VirtualOriginMode) -> Self {
        self.virtual_origin_mode = mode;
        self
    }
}

/// Evaluated Heskestad (1984) buoyant plume state at height `z`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeskestadPlumeState {
    /// Ambient air density `rho_inf(T_inf, P_atm)` [kg/m³].
    pub ambient_density_kg_m3: f64,
    /// Virtual origin elevation `z_0` relative to the cooking surface [m].
    pub virtual_origin_m: f64,
    /// Effective plume rise height `z - z_0` [m].
    pub effective_height_m: f64,
    /// Pure far-field Heskestad entrainment mass flow `0.196 * rho * sqrt(g) * S^(1/3) * (z - z_0)^(5/3)` [kg/s].
    pub entrainment_mass_flow_kg_s: f64,
    /// Total plume mass flow rate including near-source thermal expansion term [kg/s].
    pub mass_flow_kg_s: f64,
    /// Plume bulk mean temperature rise `Q_c / (m_p * c_p)` [K].
    pub bulk_temperature_rise_k: f64,
    /// Plume bulk mean density at `T_inf + bulk_temperature_rise_k` [kg/m³].
    pub plume_bulk_density_kg_m3: f64,
    /// Convective plume volumetric flow rate `m_p / rho_p` [m³/s].
    pub volume_flow_m3_s: f64,
    /// Equivalent volumetric flow referenced to ambient density `m_p / rho_inf` [m³/s].
    pub ambient_equivalent_volume_flow_m3_s: f64,
    /// Heskestad plume centerline temperature rise `Delta_T_c(z)` [K].
    pub centerline_temperature_rise_k: f64,
    /// Heskestad plume centerline upward velocity `u_c(z)` [m/s].
    pub centerline_velocity_m_s: f64,
    /// Heskestad Gaussian temperature half-width radius `b_Delta(z)` [m].
    pub plume_half_radius_m: f64,
}

/// Commercial kitchen exhaust hood classification per IMC / ASHRAE 154.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HoodType {
    /// Type I grease-and-smoke exhaust hood (ranges, griddles, fryers, charbroilers).
    TypeI,
    /// Type II heat-and-condensate exhaust hood (dishwashers, booster heaters, steamers).
    TypeII,
}

/// Physical canopy geometry and explicit capture-transition parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HoodGeometry {
    /// Type I (grease) or Type II (heat/steam/condensate).
    pub hood_type: HoodType,
    /// Canopy intake height above the cooking surface `H_hood` [m] (`> 0`).
    pub height_above_appliance_m: f64,
    /// Canopy width along the cookline [m] (`> 0`).
    pub canopy_width_m: f64,
    /// Canopy depth front-to-back [m] (`> 0`).
    pub canopy_depth_m: f64,
    /// Canopy overhang beyond the appliance edge [m] (`>= 0`, ASHRAE 154 standard ~`0.15` m).
    pub overhang_m: f64,
    /// Side-panel enclosure fraction in `[0.0, 1.0]` (`0.0` = open ends, `1.0` = full side panels).
    pub side_panel_fraction: f64,
    /// Smooth capture-transition sharpness exponent `k > 0` (default `4.0`).
    pub capture_transition_sharpness: f64,
    /// Cross-draft momentum-ratio penalty coefficient `alpha_cd >= 0` (default `1.5`).
    pub crossdraft_sensitivity: f64,
}

impl HoodGeometry {
    /// Construct a standard Type I wall-canopy hood geometry with explicit defaults.
    #[must_use]
    pub const fn standard_type_i(
        height_above_appliance_m: f64,
        canopy_width_m: f64,
        canopy_depth_m: f64,
        overhang_m: f64,
        side_panel_fraction: f64,
    ) -> Self {
        Self {
            hood_type: HoodType::TypeI,
            height_above_appliance_m,
            canopy_width_m,
            canopy_depth_m,
            overhang_m,
            side_panel_fraction,
            capture_transition_sharpness: 4.0,
            crossdraft_sensitivity: 1.5,
        }
    }

    /// Construct a standard Type II condensate/heat hood geometry.
    #[must_use]
    pub const fn standard_type_ii(
        height_above_appliance_m: f64,
        canopy_width_m: f64,
        canopy_depth_m: f64,
        overhang_m: f64,
        side_panel_fraction: f64,
    ) -> Self {
        Self {
            hood_type: HoodType::TypeII,
            height_above_appliance_m,
            canopy_width_m,
            canopy_depth_m,
            overhang_m,
            side_panel_fraction,
            capture_transition_sharpness: 4.0,
            crossdraft_sensitivity: 1.5,
        }
    }
}

/// Hood exhaust, makeup-air, cross-draft, and envelope leakage operating point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HoodOperatingPoint {
    /// Actual hood exhaust volumetric flow rate `V_hood` [m³/s] (`>= 0`).
    pub exhaust_volume_flow_m3_s: f64,
    /// Dedicated makeup-air (MUA) supply volumetric flow rate `V_mua` [m³/s] (`>= 0`).
    pub mua_volume_flow_m3_s: f64,
    /// Local horizontal cross-draft velocity across the plume `v_cd` [m/s] (`>= 0`).
    pub crossdraft_velocity_m_s: f64,
    /// Optional effective kitchen building-envelope leakage area [m²] (`> 0`)
    /// used to estimate room negative pressure under MUA deficit.
    pub envelope_leakage_area_m2: Option<f64>,
}

/// Evaluated hood plume-heat capture, heat split, and MUA balance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HoodCaptureSolution {
    /// Underlying Heskestad buoyant plume evaluated at `hood.height_above_appliance_m`.
    pub plume: HeskestadPlumeState,
    /// Geometry credit factor from overhang and side panels (in `(0, 1]`).
    pub geometry_factor: f64,
    /// Cross-draft spillage penalty multiplier (`>= 1.0`).
    pub crossdraft_factor: f64,
    /// Exhaust volume flow `V_req` [m³/s] at capture ratio 1: the plume volume flow at the
    /// canopy lip times the geometry and cross-draft factors. There the smooth-min efficiency is
    /// `2^(-1/k)` (0.841 at the default `k = 4`), so `V_req` is a plume-heat capture point, not
    /// a measured capture-and-containment (no-spill) flow, which the model does not compute.
    pub required_exhaust_volume_flow_m3_s: f64,
    /// Dimensionless capture ratio `V_hood / V_req` (`0.0` when plume is dormant).
    pub capture_ratio: f64,
    /// Smooth mass-bounded plume-heat capture efficiency `eta_cc` in `[0.0, 1.0]`: `2^(-1/k)`
    /// at `V_hood = V_req`, approaching 1 only as `V_hood / V_req` grows.
    pub capture_efficiency: f64,
    /// Convective appliance heat captured into the exhaust duct `eta_cc * Q_c` [W].
    pub captured_convective_power_w: f64,
    /// Spilled convective appliance heat escaping into the kitchen room `(1 - eta_cc) * Q_c` [W].
    pub spilled_convective_power_w: f64,
    /// Radiant appliance heat entering the kitchen room `Q_r` [W] (never captured by exhaust air).
    pub room_radiant_power_w: f64,
    /// Total thermal load entering the kitchen room / RTU `spilled_convective + room_radiant` [W].
    pub total_room_heat_load_w: f64,
    /// Makeup-air volumetric deficit `V_hood - V_mua` [m³/s] (positive = under-supplied).
    pub mua_deficit_m3_s: f64,
    /// Ratio `V_mua / V_hood` (`1.0` when `V_hood == 0`).
    pub mua_supply_ratio: f64,
    /// Estimated kitchen negative-pressure differential [Pa] when `envelope_leakage_area_m2`
    /// is provided (positive = depressurized; negative = over-pressurized).
    pub kitchen_pressure_deficit_pa: Option<f64>,
    /// True if MUA deficit depressurizes the kitchen beyond `5 Pa` or `mua_supply_ratio < 0.70`.
    pub negative_pressure_backdraft_warning: bool,
}

/// Physical parameters of a Type I stainless baffle grease filter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaffleFilterSpec {
    /// Characteristic baffle slat/channel turning width `L_b` [m] (`> 0`, e.g., `0.020` m).
    pub characteristic_width_m: f64,
    /// Filter card 50% inertial impaction cut-point Stokes number `St_50` (`> 0`, e.g., `0.35`).
    pub critical_stokes_50: f64,
    /// S-curve inertial impaction steepness exponent `n` (`> 0`, default `2.0`).
    pub impaction_steepness: f64,
}

impl BaffleFilterSpec {
    /// Construct a baffle filter specification from explicit card parameters.
    #[must_use]
    pub const fn new(
        characteristic_width_m: f64,
        critical_stokes_50: f64,
        impaction_steepness: f64,
    ) -> Self {
        Self {
            characteristic_width_m,
            critical_stokes_50,
            impaction_steepness,
        }
    }
}

/// Grease-aerosol droplet and exhaust-gas stream state at the baffle filter face.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GreaseAerosolSpec {
    /// Aerosol droplet diameter `d_p` [m] (`> 0`, e.g., `1e-6..20e-6` m).
    pub particle_diameter_m: f64,
    /// Droplet liquid density `rho_p` [kg/m³] (`> 0`, e.g., `915.0` kg/m³ cooking oil).
    pub particle_density_kg_m3: f64,
    /// Gas velocity through the baffle slots `v_slot` [m/s] (`>= 0`).
    pub slot_velocity_m_s: f64,
    /// Exhaust gas temperature at the filter face [K].
    pub gas_temperature_k: f64,
    /// Local barometric pressure [Pa] (default `101_325.0` Pa).
    pub barometric_pressure_pa: f64,
    /// Incoming grease aerosol mass flow rate to the filter face [kg/s] (`>= 0`).
    pub incoming_grease_mass_rate_kg_s: f64,
}

impl GreaseAerosolSpec {
    /// Construct sea-level grease-aerosol inputs at the baffle slot face.
    #[must_use]
    pub const fn new(
        particle_diameter_m: f64,
        particle_density_kg_m3: f64,
        slot_velocity_m_s: f64,
        gas_temperature_k: f64,
        incoming_grease_mass_rate_kg_s: f64,
    ) -> Self {
        Self {
            particle_diameter_m,
            particle_density_kg_m3,
            slot_velocity_m_s,
            gas_temperature_k,
            barometric_pressure_pa: STANDARD_ATMOSPHERE_PA,
            incoming_grease_mass_rate_kg_s,
        }
    }

    /// Override barometric pressure [Pa].
    #[must_use]
    pub const fn with_barometric_pressure_pa(mut self, barometric_pressure_pa: f64) -> Self {
        self.barometric_pressure_pa = barometric_pressure_pa;
        self
    }
}

/// Stokes-number baffle-filter inertial impaction result and exact grease mass split.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaffleCaptureSolution {
    /// Gas dynamic viscosity at the baffle face [Pa·s].
    pub gas_viscosity_pa_s: f64,
    /// Gas mean free path at `(T_gas, P_atm)` [m].
    pub mean_free_path_m: f64,
    /// Knudsen number `2 * lambda / d_p`.
    pub knudsen_number: f64,
    /// Cunningham slip correction factor `C_c >= 1.0`.
    pub cunningham_slip: f64,
    /// Particle inertial Stokes number `St`.
    pub stokes_number: f64,
    /// Inertial impaction grease capture efficiency `eta_grease` in `[0.0, 1.0)`.
    pub capture_efficiency: f64,
    /// Grease mass rate deposited on the baffle filter [kg/s].
    pub deposited_grease_kg_s: f64,
    /// Grease mass rate penetrating into the exhaust duct [kg/s].
    pub duct_penetrating_grease_kg_s: f64,
}

/// Structured refusal reasons for invalid plume, hood, or baffle-filter inputs.
#[derive(Clone, Debug, PartialEq)]
pub enum HoodPlumeError {
    /// An input parameter is non-finite or violates its physical sign/range constraint.
    InvalidInput {
        /// Name of the invalid parameter.
        field: &'static str,
        /// Supplied invalid value.
        value: f64,
    },
    /// Evaluation height does not lie strictly above the virtual origin `z_0`.
    BelowVirtualOrigin {
        /// Requested elevation above cooking surface [m].
        height_m: f64,
        /// Computed virtual origin elevation [m].
        virtual_origin_m: f64,
    },
    /// Arithmetic overflowed or produced a non-finite quantity.
    NonFinite {
        /// Stage where non-finite arithmetic occurred.
        stage: &'static str,
    },
}

impl fmt::Display for HoodPlumeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { field, value } => {
                write!(f, "hood_plume: invalid input {field}={value}")
            }
            Self::BelowVirtualOrigin {
                height_m,
                virtual_origin_m,
            } => write!(
                f,
                "hood_plume: evaluation height {height_m} m must exceed virtual origin {virtual_origin_m} m"
            ),
            Self::NonFinite { stage } => write!(f, "hood_plume: non-finite result in {stage}"),
        }
    }
}

impl std::error::Error for HoodPlumeError {}

/// Evaluate the Heskestad (1984) buoyant thermal plume above a cooking appliance.
pub fn evaluate_heskestad_plume(
    inputs: HeskestadPlumeInputs,
) -> Result<HeskestadPlumeState, HoodPlumeError> {
    validate_plume_inputs(inputs)?;

    let rho_inf = inputs.barometric_pressure_pa
        / (DRY_AIR_GAS_CONSTANT_J_KG_K * inputs.ambient_temperature_k);
    let sqrt_g = det::sqrt(inputs.gravity_m_s2);
    let heat_scale = rho_inf * inputs.ambient_cp_j_kg_k * inputs.ambient_temperature_k * sqrt_g;
    let virtual_origin_m = resolve_virtual_origin_m(inputs, heat_scale)?;

    let z_eff = inputs.height_above_appliance_m - virtual_origin_m;
    if !z_eff.is_finite() || z_eff <= 0.0 {
        return Err(HoodPlumeError::BelowVirtualOrigin {
            height_m: inputs.height_above_appliance_m,
            virtual_origin_m,
        });
    }

    if inputs.convective_heat_rate_w == 0.0 {
        return Ok(dormant_plume_state(rho_inf, virtual_origin_m, z_eff));
    }

    let s = inputs.convective_heat_rate_w / heat_scale;
    let s_1_3 = det::pow(s, 1.0 / 3.0);
    let z_5_3 = det::pow(z_eff, 5.0 / 3.0);
    let z_1_3 = det::pow(z_eff, 1.0 / 3.0);

    // Exact Heskestad (1984) dimensional similarity laws (matching fs-convection::fire).
    let entrainment_mass_flow_kg_s = 0.196 * rho_inf * sqrt_g * s_1_3 * z_5_3;
    let mass_offset_kg_s = (0.196 * 2.9)
        * (inputs.convective_heat_rate_w / inputs.ambient_cp_j_kg_k / inputs.ambient_temperature_k);
    let mass_flow_kg_s = entrainment_mass_flow_kg_s + mass_offset_kg_s;

    let bulk_temperature_rise_k =
        inputs.convective_heat_rate_w / (mass_flow_kg_s * inputs.ambient_cp_j_kg_k);
    let t_bulk = inputs.ambient_temperature_k + bulk_temperature_rise_k;
    let plume_bulk_density_kg_m3 =
        inputs.barometric_pressure_pa / (DRY_AIR_GAS_CONSTANT_J_KG_K * t_bulk);
    let volume_flow_m3_s = mass_flow_kg_s / plume_bulk_density_kg_m3;
    let ambient_equivalent_volume_flow_m3_s = mass_flow_kg_s / rho_inf;

    let centerline_temperature_rise_k =
        9.1 * inputs.ambient_temperature_k * (s_1_3 * s_1_3) / z_5_3;
    let centerline_velocity_m_s = 3.4 * sqrt_g * s_1_3 / z_1_3;
    let plume_half_radius_m =
        0.12 * det::sqrt(
            (inputs.ambient_temperature_k + centerline_temperature_rise_k)
                / inputs.ambient_temperature_k,
        ) * z_eff;

    if ![
        rho_inf,
        virtual_origin_m,
        z_eff,
        entrainment_mass_flow_kg_s,
        mass_flow_kg_s,
        bulk_temperature_rise_k,
        plume_bulk_density_kg_m3,
        volume_flow_m3_s,
        ambient_equivalent_volume_flow_m3_s,
        centerline_temperature_rise_k,
        centerline_velocity_m_s,
        plume_half_radius_m,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(HoodPlumeError::NonFinite {
            stage: "Heskestad plume similarity evaluation",
        });
    }

    Ok(HeskestadPlumeState {
        ambient_density_kg_m3: rho_inf,
        virtual_origin_m,
        effective_height_m: z_eff,
        entrainment_mass_flow_kg_s,
        mass_flow_kg_s,
        bulk_temperature_rise_k,
        plume_bulk_density_kg_m3,
        volume_flow_m3_s,
        ambient_equivalent_volume_flow_m3_s,
        centerline_temperature_rise_k,
        centerline_velocity_m_s,
        plume_half_radius_m,
    })
}

/// Evaluate a kitchen hood's plume-heat capture efficiency, room vs exhaust heat
/// split, and makeup-air (MUA) deficit / backdraft warning.
pub fn evaluate_hood_capture(
    plume_inputs: HeskestadPlumeInputs,
    hood: HoodGeometry,
    operating: HoodOperatingPoint,
) -> Result<HoodCaptureSolution, HoodPlumeError> {
    validate_hood_geometry(hood)?;
    validate_operating_point(operating)?;

    let mut at_hood_height = plume_inputs;
    at_hood_height.height_above_appliance_m = hood.height_above_appliance_m;
    let plume = evaluate_heskestad_plume(at_hood_height)?;

    let overhang_ratio = hood.overhang_m / hood.height_above_appliance_m;
    let geometry_factor = 1.0 / (1.0 + 0.25 * hood.side_panel_fraction + 0.5 * overhang_ratio);

    let crossdraft_factor =
        if plume.centerline_velocity_m_s > 0.0 && operating.crossdraft_velocity_m_s > 0.0 {
            let velocity_ratio = operating.crossdraft_velocity_m_s / plume.centerline_velocity_m_s;
            let exposure = 1.0 - 0.6 * hood.side_panel_fraction;
            1.0 + hood.crossdraft_sensitivity * exposure * velocity_ratio * velocity_ratio
        } else {
            1.0
        };

    let required_exhaust_volume_flow_m3_s =
        plume.volume_flow_m3_s * geometry_factor * crossdraft_factor;

    let (capture_ratio, capture_efficiency) = if required_exhaust_volume_flow_m3_s <= 0.0 {
        (
            0.0,
            if operating.exhaust_volume_flow_m3_s > 0.0 {
                1.0
            } else {
                0.0
            },
        )
    } else if operating.exhaust_volume_flow_m3_s <= 0.0 {
        (0.0, 0.0)
    } else {
        let phi = operating.exhaust_volume_flow_m3_s / required_exhaust_volume_flow_m3_s;
        let k = hood.capture_transition_sharpness;
        // Overflow-safe smooth minimum: phi / (1 + phi^k)^(1/k) in (0, min(phi, 1)).
        let eta = if phi <= 1.0 {
            phi / det::pow(1.0 + det::pow(phi, k), 1.0 / k)
        } else {
            1.0 / det::pow(1.0 + det::pow(1.0 / phi, k), 1.0 / k)
        };
        (phi, eta)
    };

    let captured_convective_power_w = capture_efficiency * plume_inputs.convective_heat_rate_w;
    let spilled_convective_power_w =
        (1.0 - capture_efficiency) * plume_inputs.convective_heat_rate_w;
    let room_radiant_power_w = plume_inputs.radiant_heat_rate_w;
    let total_room_heat_load_w = spilled_convective_power_w + room_radiant_power_w;

    let mua_deficit_m3_s = operating.exhaust_volume_flow_m3_s - operating.mua_volume_flow_m3_s;
    let mua_supply_ratio = if operating.exhaust_volume_flow_m3_s > 0.0 {
        operating.mua_volume_flow_m3_s / operating.exhaust_volume_flow_m3_s
    } else {
        1.0
    };

    let kitchen_pressure_deficit_pa = operating.envelope_leakage_area_m2.map(|area_m2| {
        let v_eff = mua_deficit_m3_s / (ENVELOPE_LEAKAGE_CD * area_m2);
        let magnitude = 0.5 * plume.ambient_density_kg_m3 * v_eff * v_eff;
        if mua_deficit_m3_s >= 0.0 {
            magnitude
        } else {
            -magnitude
        }
    });

    let negative_pressure_backdraft_warning = (operating.exhaust_volume_flow_m3_s > 0.0
        && mua_supply_ratio < MIN_MUA_BALANCE_RATIO)
        || kitchen_pressure_deficit_pa.is_some_and(|dp| dp > BACKDRAFT_PRESSURE_THRESHOLD_PA);

    if ![
        geometry_factor,
        crossdraft_factor,
        required_exhaust_volume_flow_m3_s,
        capture_ratio,
        capture_efficiency,
        captured_convective_power_w,
        spilled_convective_power_w,
        total_room_heat_load_w,
        mua_deficit_m3_s,
        mua_supply_ratio,
    ]
    .iter()
    .all(|v| v.is_finite())
        || kitchen_pressure_deficit_pa.is_some_and(|dp| !dp.is_finite())
    {
        return Err(HoodPlumeError::NonFinite {
            stage: "hood plume-heat capture evaluation",
        });
    }

    Ok(HoodCaptureSolution {
        plume,
        geometry_factor,
        crossdraft_factor,
        required_exhaust_volume_flow_m3_s,
        capture_ratio,
        capture_efficiency,
        captured_convective_power_w,
        spilled_convective_power_w,
        room_radiant_power_w,
        total_room_heat_load_w,
        mua_deficit_m3_s,
        mua_supply_ratio,
        kitchen_pressure_deficit_pa,
        negative_pressure_backdraft_warning,
    })
}

/// Evaluate Type I baffle-filter inertial impaction grease-aerosol capture
/// efficiency `eta_grease(St, d_p)` and exact deposited vs duct-penetrating
/// grease mass rates.
pub fn evaluate_baffle_grease_capture(
    filter: BaffleFilterSpec,
    aerosol: GreaseAerosolSpec,
) -> Result<BaffleCaptureSolution, HoodPlumeError> {
    let check_positive = |field: &'static str, value: f64| -> Result<(), HoodPlumeError> {
        if value.is_finite() && value > 0.0 {
            Ok(())
        } else {
            Err(HoodPlumeError::InvalidInput { field, value })
        }
    };
    let check_nonnegative = |field: &'static str, value: f64| -> Result<(), HoodPlumeError> {
        if value.is_finite() && value >= 0.0 {
            Ok(())
        } else {
            Err(HoodPlumeError::InvalidInput { field, value })
        }
    };

    check_positive("characteristic_width_m", filter.characteristic_width_m)?;
    check_positive("critical_stokes_50", filter.critical_stokes_50)?;
    check_positive("impaction_steepness", filter.impaction_steepness)?;
    check_positive("particle_diameter_m", aerosol.particle_diameter_m)?;
    check_positive("particle_density_kg_m3", aerosol.particle_density_kg_m3)?;
    check_nonnegative("slot_velocity_m_s", aerosol.slot_velocity_m_s)?;
    check_nonnegative(
        "incoming_grease_mass_rate_kg_s",
        aerosol.incoming_grease_mass_rate_kg_s,
    )?;
    if !aerosol.gas_temperature_k.is_finite()
        || !(MIN_TEMPERATURE_K..=MAX_TEMPERATURE_K).contains(&aerosol.gas_temperature_k)
    {
        return Err(HoodPlumeError::InvalidInput {
            field: "gas_temperature_k",
            value: aerosol.gas_temperature_k,
        });
    }
    if !aerosol.barometric_pressure_pa.is_finite()
        || !(MIN_PRESSURE_PA..=MAX_PRESSURE_PA).contains(&aerosol.barometric_pressure_pa)
    {
        return Err(HoodPlumeError::InvalidInput {
            field: "barometric_pressure_pa",
            value: aerosol.barometric_pressure_pa,
        });
    }

    // Sutherland dynamic viscosity of exhaust air.
    let t = aerosol.gas_temperature_k;
    let gas_viscosity_pa_s = 1.458e-6 * t * det::sqrt(t) / (t + 110.4);
    let mean_free_path_m = AIR_MEAN_FREE_PATH_REF_M
        * (t / AIR_MEAN_FREE_PATH_REF_T_K)
        * (STANDARD_ATMOSPHERE_PA / aerosol.barometric_pressure_pa);
    let knudsen_number = 2.0 * mean_free_path_m / aerosol.particle_diameter_m;
    let cunningham_slip = 1.0 + knudsen_number * (1.257 + 0.4 * det::exp(-1.1 / knudsen_number));

    let stokes_number = aerosol.particle_density_kg_m3
        * aerosol.particle_diameter_m
        * aerosol.particle_diameter_m
        * cunningham_slip
        * aerosol.slot_velocity_m_s
        / (18.0 * gas_viscosity_pa_s * filter.characteristic_width_m);

    let capture_efficiency = if stokes_number <= 0.0 {
        0.0
    } else {
        let ratio = stokes_number / filter.critical_stokes_50;
        let n = filter.impaction_steepness;
        if ratio <= 1.0 {
            let rn = det::pow(ratio, n);
            rn / (1.0 + rn)
        } else {
            let inv_rn = det::pow(1.0 / ratio, n);
            1.0 / (1.0 + inv_rn)
        }
    };

    let deposited_grease_kg_s = capture_efficiency * aerosol.incoming_grease_mass_rate_kg_s;
    let duct_penetrating_grease_kg_s =
        (1.0 - capture_efficiency) * aerosol.incoming_grease_mass_rate_kg_s;

    if ![
        gas_viscosity_pa_s,
        mean_free_path_m,
        knudsen_number,
        cunningham_slip,
        stokes_number,
        capture_efficiency,
        deposited_grease_kg_s,
        duct_penetrating_grease_kg_s,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(HoodPlumeError::NonFinite {
            stage: "baffle grease-aerosol capture evaluation",
        });
    }

    Ok(BaffleCaptureSolution {
        gas_viscosity_pa_s,
        mean_free_path_m,
        knudsen_number,
        cunningham_slip,
        stokes_number,
        capture_efficiency,
        deposited_grease_kg_s,
        duct_penetrating_grease_kg_s,
    })
}

fn resolve_virtual_origin_m(
    inputs: HeskestadPlumeInputs,
    heat_scale: f64,
) -> Result<f64, HoodPlumeError> {
    let d = inputs.hydraulic_diameter_m;
    match inputs.virtual_origin_mode {
        VirtualOriginMode::NonFlamingSurface => Ok(-1.02 * d),
        VirtualOriginMode::FlamingHeskestad { total_heat_rate_w } => {
            if !total_heat_rate_w.is_finite() || total_heat_rate_w < inputs.convective_heat_rate_w {
                return Err(HoodPlumeError::InvalidInput {
                    field: "total_heat_rate_w",
                    value: total_heat_rate_w,
                });
            }
            if total_heat_rate_w == 0.0 {
                Ok(-1.02 * d)
            } else {
                let q_star = total_heat_rate_w / (heat_scale * d * d * det::sqrt(d));
                Ok(d * (-1.02 + 1.4 * det::pow(q_star, 0.4)))
            }
        }
        VirtualOriginMode::ExplicitMeters(z0) => {
            if !z0.is_finite() {
                return Err(HoodPlumeError::InvalidInput {
                    field: "virtual_origin_m",
                    value: z0,
                });
            }
            Ok(z0)
        }
    }
}

fn dormant_plume_state(rho_inf: f64, virtual_origin_m: f64, z_eff: f64) -> HeskestadPlumeState {
    HeskestadPlumeState {
        ambient_density_kg_m3: rho_inf,
        virtual_origin_m,
        effective_height_m: z_eff,
        entrainment_mass_flow_kg_s: 0.0,
        mass_flow_kg_s: 0.0,
        bulk_temperature_rise_k: 0.0,
        plume_bulk_density_kg_m3: rho_inf,
        volume_flow_m3_s: 0.0,
        ambient_equivalent_volume_flow_m3_s: 0.0,
        centerline_temperature_rise_k: 0.0,
        centerline_velocity_m_s: 0.0,
        plume_half_radius_m: 0.12 * z_eff,
    }
}

fn validate_plume_inputs(inputs: HeskestadPlumeInputs) -> Result<(), HoodPlumeError> {
    if !inputs.convective_heat_rate_w.is_finite() || inputs.convective_heat_rate_w < 0.0 {
        return Err(HoodPlumeError::InvalidInput {
            field: "convective_heat_rate_w",
            value: inputs.convective_heat_rate_w,
        });
    }
    if !inputs.radiant_heat_rate_w.is_finite() || inputs.radiant_heat_rate_w < 0.0 {
        return Err(HoodPlumeError::InvalidInput {
            field: "radiant_heat_rate_w",
            value: inputs.radiant_heat_rate_w,
        });
    }
    if !inputs.hydraulic_diameter_m.is_finite() || inputs.hydraulic_diameter_m <= 0.0 {
        return Err(HoodPlumeError::InvalidInput {
            field: "hydraulic_diameter_m",
            value: inputs.hydraulic_diameter_m,
        });
    }
    if !inputs.height_above_appliance_m.is_finite() || inputs.height_above_appliance_m <= 0.0 {
        return Err(HoodPlumeError::InvalidInput {
            field: "height_above_appliance_m",
            value: inputs.height_above_appliance_m,
        });
    }
    if !inputs.ambient_temperature_k.is_finite()
        || !(MIN_TEMPERATURE_K..=MAX_TEMPERATURE_K).contains(&inputs.ambient_temperature_k)
    {
        return Err(HoodPlumeError::InvalidInput {
            field: "ambient_temperature_k",
            value: inputs.ambient_temperature_k,
        });
    }
    if !inputs.barometric_pressure_pa.is_finite()
        || !(MIN_PRESSURE_PA..=MAX_PRESSURE_PA).contains(&inputs.barometric_pressure_pa)
    {
        return Err(HoodPlumeError::InvalidInput {
            field: "barometric_pressure_pa",
            value: inputs.barometric_pressure_pa,
        });
    }
    if !inputs.ambient_cp_j_kg_k.is_finite() || inputs.ambient_cp_j_kg_k <= 0.0 {
        return Err(HoodPlumeError::InvalidInput {
            field: "ambient_cp_j_kg_k",
            value: inputs.ambient_cp_j_kg_k,
        });
    }
    if !inputs.gravity_m_s2.is_finite() || inputs.gravity_m_s2 <= 0.0 {
        return Err(HoodPlumeError::InvalidInput {
            field: "gravity_m_s2",
            value: inputs.gravity_m_s2,
        });
    }
    Ok(())
}

fn validate_hood_geometry(hood: HoodGeometry) -> Result<(), HoodPlumeError> {
    for (field, value) in [
        ("height_above_appliance_m", hood.height_above_appliance_m),
        ("canopy_width_m", hood.canopy_width_m),
        ("canopy_depth_m", hood.canopy_depth_m),
        (
            "capture_transition_sharpness",
            hood.capture_transition_sharpness,
        ),
    ] {
        if !value.is_finite() || value <= 0.0 {
            return Err(HoodPlumeError::InvalidInput { field, value });
        }
    }
    if !hood.overhang_m.is_finite() || hood.overhang_m < 0.0 {
        return Err(HoodPlumeError::InvalidInput {
            field: "overhang_m",
            value: hood.overhang_m,
        });
    }
    if !hood.side_panel_fraction.is_finite() || !(0.0..=1.0).contains(&hood.side_panel_fraction) {
        return Err(HoodPlumeError::InvalidInput {
            field: "side_panel_fraction",
            value: hood.side_panel_fraction,
        });
    }
    if !hood.crossdraft_sensitivity.is_finite() || hood.crossdraft_sensitivity < 0.0 {
        return Err(HoodPlumeError::InvalidInput {
            field: "crossdraft_sensitivity",
            value: hood.crossdraft_sensitivity,
        });
    }
    Ok(())
}

fn validate_operating_point(operating: HoodOperatingPoint) -> Result<(), HoodPlumeError> {
    for (field, value) in [
        (
            "exhaust_volume_flow_m3_s",
            operating.exhaust_volume_flow_m3_s,
        ),
        ("mua_volume_flow_m3_s", operating.mua_volume_flow_m3_s),
        ("crossdraft_velocity_m_s", operating.crossdraft_velocity_m_s),
    ] {
        if !value.is_finite() || value < 0.0 {
            return Err(HoodPlumeError::InvalidInput { field, value });
        }
    }
    if let Some(area) = operating.envelope_leakage_area_m2
        && (!area.is_finite() || area <= 0.0)
    {
        return Err(HoodPlumeError::InvalidInput {
            field: "envelope_leakage_area_m2",
            value: area,
        });
    }
    Ok(())
}
