//! Frontier `[F]` 3D Boussinesq buoyant exhaust-hood plume capture benchmark (`KM4.4`).
//!
//! Wraps the native steady 3D finite-volume SIMPLEC + conjugate energy solver
//! ([`crate::conjugate::fv_natural_convection`]) on a voxelized commercial-kitchen
//! canopy hood domain featuring:
//! - a heated volumetric appliance source (`Q_c`) above a no-slip floor (`ZMin`),
//! - a physical conducting stainless-steel canopy ceiling (`ZMax`) with a central
//!   exhaust throat under explicit static suction pressure (`-dp_suction_pa`),
//! - front and rear canopy overhang valence skirts,
//! - optional solid canopy side panels reducing cross-draft entrainment, and
//! - a configurable lateral makeup-air (MUA) cross-draft inlet on `XMin` with
//!   ambient spillover on `XMax`.
//!
//! # `[S]` vs `[F]` Authority Comparison
//! Alongside the 3D Boussinesq capture efficiency `eta_capture_3d = Q_exhaust_3d / Q_c`,
//! [`run_hood_capture_3d`] evaluates the reduced-order `[S]` Heskestad (1984) +
//! ASHRAE 154 capture-and-containment reference at the **exact 3D-solved exhaust
//! volumetric flow rate** `V_exh_3d` and cross-draft velocity `v_crossdraft`,
//! reporting their signed and absolute discrepancy directly.
//!
//! # Physics & No-Claim Boundaries
//! - Explicitly tagged [`HOOD_LBM_FIDELITY_RUNG`] (`"[F]"`) and
//!   [`HOOD_LBM_AUTHORITY_TAG`] (`"PreOperationalDesignScreen"`).
//! - Uses a steady constant eddy-viscosity Boussinesq RANS closure (`nu_eff`, `Pr_t`)
//!   on a coarse staircase voxel grid so 3D capture-vs-crossdraft trends and
//!   conservation laws remain fast (`< 10 s`) and well inside steady laminar/eddy-viscous
//!   admission (`beta |T - T_amb| << 1`).
//! - Does NOT certify UL 710, UL 1046, NFPA 96, UL 300, or OSHA/ASHRAE regulatory
//!   compliance, and does NOT claim LES/DNS transient vortex shedding or mesh-independent
//!   certification from a single coarse grid.

#![warn(missing_docs)]

pub mod f1704;
pub mod kitchen_cfd_tables;

use core::fmt;

use fs_exec::CancelGate;
use fs_math::det;

use crate::conjugate::{
    ChtError, FluidProperties, FvBoundary, FvBuoyancyConfig, SimpleConfig, SolidMaterial,
    ThermalFace, ThermalSetup, Voxel, VoxelDomain, fv_natural_convection,
};
use crate::d3q19::Face3;

/// Explicit frontier fidelity rung label for the 3D hood capture benchmark.
pub const HOOD_LBM_FIDELITY_RUNG: &str = "[F]";

/// Explicit engineering-screen authority tag for the 3D hood capture benchmark.
pub const HOOD_LBM_AUTHORITY_TAG: &str = "PreOperationalDesignScreen";

/// Explicit regulatory no-claim boundary notice for the 3D hood capture benchmark.
pub const HOOD_LBM_NO_CERTIFICATION_NOTICE: &str = "NoRegulatoryCertification: PreOperationalDesignScreen [F] steady eddy-viscous Boussinesq 3D hood benchmark only; does NOT certify UL 710, UL 1046, NFPA 96, UL 300, or OSHA/ASHRAE regulatory compliance.";

const DRY_AIR_GAS_CONSTANT_J_KG_K: f64 = 8.314_462_618 / 0.028_964_7;
const AIR_CP_J_KG_K: f64 = 1_007.0;
const STANDARD_GRAVITY_M_S2: f64 = 9.806_65;
const STAINLESS_CONDUCTIVITY_W_M_K: f64 = 16.0;
const MIN_PRESSURE_PA: f64 = 10_000.0;
const MAX_PRESSURE_PA: f64 = 500_000.0;
const MIN_TEMP_K: f64 = 240.0;
const MAX_TEMP_K: f64 = 400.0;

/// Configuration for the `[F]` 3D Boussinesq buoyant exhaust-hood benchmark.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HoodLbmConfig {
    /// Grid cell counts `[nx, ny, nz]` (default `[12, 8, 10]`, requires `nx >= 8, ny >= 6, nz >= 6`).
    pub dims: [usize; 3],
    /// Uniform voxel spacing `dx` [m] (default `0.20` m).
    pub dx_m: f64,
    /// Convective appliance heat release rate `Q_c` [W] (`> 0`).
    pub convective_heat_rate_w: f64,
    /// Ambient kitchen air temperature `T_amb` [K] (`in [240, 400] K`).
    pub ambient_temperature_k: f64,
    /// Local barometric pressure `P_atm` [Pa] (`in [10_000, 500_000] Pa`).
    pub barometric_pressure_pa: f64,
    /// Static exhaust throat suction depression `dp_suction >= 0` [Pa]
    /// (applied as `FvBoundary::Pressure { pressure_pa: -dp_suction }` on `ZMax`).
    pub exhaust_suction_pa: f64,
    /// Lateral cross-draft velocity entering `XMin` along `+x` [m/s] (`>= 0`).
    pub crossdraft_velocity_m_s: f64,
    /// Whether physical solid canopy side panels are installed along the lateral edges.
    pub include_side_panels: bool,
    /// Effective turbulent eddy kinematic viscosity `nu_eff` [m²/s] (`> 0`, default `0.025`).
    pub eddy_kinematic_viscosity_m2_s: f64,
    /// Turbulent Prandtl number `Pr_t` (`> 0`, default `0.85`).
    pub turbulent_prandtl: f64,
    /// SIMPLEC velocity under-relaxation in `(0, 1)` (default `0.55`).
    pub velocity_relaxation: f64,
    /// Flow convergence tolerance (default `1e-5`).
    pub flow_tolerance: f64,
    /// Coupled temperature convergence tolerance (default `1e-5`).
    pub temperature_tolerance: f64,
    /// Maximum Boussinesq flow-energy coupling passes (default `300`).
    pub max_couplings: usize,
}

impl HoodLbmConfig {
    /// Construct a fast, steady baseline 3D kitchen hood configuration (`12 x 8 x 10`,
    /// `dx = 0.20 m`, `Q_c = 6000 W`, `T_amb = 297.15 K`, sea-level `101_325 Pa`).
    #[must_use]
    pub const fn standard_medium_duty(
        exhaust_suction_pa: f64,
        crossdraft_velocity_m_s: f64,
        include_side_panels: bool,
    ) -> Self {
        Self {
            dims: [12, 8, 10],
            dx_m: 0.20,
            convective_heat_rate_w: 6_000.0,
            ambient_temperature_k: 297.15,
            barometric_pressure_pa: 101_325.0,
            exhaust_suction_pa,
            crossdraft_velocity_m_s,
            include_side_panels,
            eddy_kinematic_viscosity_m2_s: 0.025,
            turbulent_prandtl: 0.85,
            velocity_relaxation: 0.55,
            flow_tolerance: 1.0e-5,
            temperature_tolerance: 1.0e-5,
            max_couplings: 300,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn validate(&self) -> Result<(), HoodLbmError> {
        let [nx, ny, nz] = self.dims;
        if nx < 8 || ny < 6 || nz < 6 {
            return Err(HoodLbmError::InvalidInput {
                field: "dims",
                reason: "grid must be at least 8 x 6 x 6 to resolve canopy throat and overhang",
            });
        }
        if !self.dx_m.is_finite() || self.dx_m <= 0.0 {
            return Err(HoodLbmError::InvalidInput {
                field: "dx_m",
                reason: "voxel spacing must be finite and positive",
            });
        }
        if !self.convective_heat_rate_w.is_finite() || self.convective_heat_rate_w <= 0.0 {
            return Err(HoodLbmError::InvalidInput {
                field: "convective_heat_rate_w",
                reason: "convective_heat_rate_w must be finite and positive",
            });
        }
        if !self.ambient_temperature_k.is_finite()
            || !(MIN_TEMP_K..=MAX_TEMP_K).contains(&self.ambient_temperature_k)
        {
            return Err(HoodLbmError::InvalidInput {
                field: "ambient_temperature_k",
                reason: "ambient_temperature_k must lie in [240, 400] K",
            });
        }
        if !self.barometric_pressure_pa.is_finite()
            || !(MIN_PRESSURE_PA..=MAX_PRESSURE_PA).contains(&self.barometric_pressure_pa)
        {
            return Err(HoodLbmError::InvalidInput {
                field: "barometric_pressure_pa",
                reason: "barometric_pressure_pa must lie in [10_000, 500_000] Pa",
            });
        }
        if !self.exhaust_suction_pa.is_finite() || self.exhaust_suction_pa < 0.0 {
            return Err(HoodLbmError::InvalidInput {
                field: "exhaust_suction_pa",
                reason: "exhaust_suction_pa must be finite and non-negative",
            });
        }
        if !self.crossdraft_velocity_m_s.is_finite() || self.crossdraft_velocity_m_s < 0.0 {
            return Err(HoodLbmError::InvalidInput {
                field: "crossdraft_velocity_m_s",
                reason: "crossdraft_velocity_m_s must be finite and non-negative",
            });
        }
        if !self.eddy_kinematic_viscosity_m2_s.is_finite()
            || self.eddy_kinematic_viscosity_m2_s <= 0.0
        {
            return Err(HoodLbmError::InvalidInput {
                field: "eddy_kinematic_viscosity_m2_s",
                reason: "eddy_kinematic_viscosity_m2_s must be finite and positive",
            });
        }
        if !self.turbulent_prandtl.is_finite() || self.turbulent_prandtl <= 0.0 {
            return Err(HoodLbmError::InvalidInput {
                field: "turbulent_prandtl",
                reason: "turbulent_prandtl must be finite and positive",
            });
        }
        if !self.velocity_relaxation.is_finite()
            || !(0.05..0.95).contains(&self.velocity_relaxation)
        {
            return Err(HoodLbmError::InvalidInput {
                field: "velocity_relaxation",
                reason: "velocity_relaxation must lie in [0.05, 0.95)",
            });
        }
        if !self.flow_tolerance.is_finite() || self.flow_tolerance <= 0.0 {
            return Err(HoodLbmError::InvalidInput {
                field: "flow_tolerance",
                reason: "flow_tolerance must be finite and positive",
            });
        }
        if !self.temperature_tolerance.is_finite() || self.temperature_tolerance <= 0.0 {
            return Err(HoodLbmError::InvalidInput {
                field: "temperature_tolerance",
                reason: "temperature_tolerance must be finite and positive",
            });
        }
        if self.max_couplings == 0 {
            return Err(HoodLbmError::InvalidInput {
                field: "max_couplings",
                reason: "max_couplings must be at least 1",
            });
        }
        Ok(())
    }
}

/// Reduced-order `[S]` Heskestad (1984) + ASHRAE 154 capture reference evaluated at
/// the same geometry, cross-draft, and exhaust volumetric flow as the 3D `[F]` run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SModelCaptureReference {
    /// Required capture-and-containment exhaust volume flow `V_req` [m³/s].
    pub required_exhaust_volume_flow_m3_s: f64,
    /// Plume centerline upward velocity `u_c` at canopy intake height [m/s].
    pub plume_centerline_velocity_m_s: f64,
    /// Smooth `[S]` capture-and-containment efficiency `eta_s` in `[0, 1]`.
    pub capture_efficiency: f64,
}

/// Structured report returned by [`run_hood_capture_3d`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HoodLbmBenchmarkReport {
    /// 3D Boussinesq capture efficiency `Q_exhaust_3d / Q_c` in `[0, 1]`.
    pub eta_capture_3d: f64,
    /// `[S]` Heskestad + ASHRAE 154 reference capture efficiency at `V_exh_3d`.
    pub eta_capture_s_model: f64,
    /// Signed `[F] - [S]` capture efficiency discrepancy (`eta_capture_3d - eta_capture_s_model`).
    pub s_vs_f_discrepancy: f64,
    /// Absolute `|[F] - [S]|` capture efficiency discrepancy.
    pub s_vs_f_abs_discrepancy: f64,
    /// Full `[S]` reference diagnostics at the 3D-solved exhaust volume flow.
    pub s_model_reference: SModelCaptureReference,
    /// Net volumetric exhaust flow leaving the 3D hood throat (`ZMax`) [m³/s].
    pub exhaust_volume_flow_m3_s: f64,
    /// Convective thermal power captured through the 3D hood throat (`ZMax`) [W].
    pub captured_power_w: f64,
    /// Convective thermal power escaping the hood into the room (`Q_c - Q_captured`) [W].
    pub spilled_power_w: f64,
    /// Advective thermal power measured leaving the open lateral faces (`XMin` + `XMax`) [W].
    pub lateral_advective_spill_w: f64,
    /// Global finite-volume energy balance relative residual from `fv_natural_convection`.
    pub energy_balance_relative_residual: f64,
    /// Largest per-cell discrete volumetric flow divergence [m³/s].
    pub max_divergence_m3_s: f64,
    /// Peak fluid cell temperature inside the 3D plume [K].
    pub max_temperature_k: f64,
    /// Dimensionless Boussinesq linearization check `beta * (T_max - T_amb)`.
    pub boussinesq_beta_delta_t: f64,
    /// Number of Boussinesq flow-energy coupling passes performed.
    pub couplings: usize,
    /// Total SIMPLEC sweeps performed.
    pub sweeps: usize,
    /// Effective appliance hydraulic diameter `D_h` resolved on the voxel grid [m].
    pub resolved_hydraulic_diameter_m: f64,
    /// Effective vertical rise height `H_hood` from appliance top to canopy intake [m].
    pub resolved_hood_height_m: f64,
}

/// One point in a 3D cross-draft velocity sweep returned by [`run_crossdraft_sweep_3d`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrossdraftSweepPoint {
    /// Lateral cross-draft velocity `v_cd` [m/s].
    pub crossdraft_velocity_m_s: f64,
    /// Full 3D `[F]` benchmark and `[S]` comparison report at `v_cd`.
    pub report: HoodLbmBenchmarkReport,
}

/// Structured refusal reasons for the `[F]` 3D hood capture benchmark.
#[derive(Clone, Debug, PartialEq)]
pub enum HoodLbmError {
    /// Invalid benchmark configuration parameter.
    InvalidInput {
        /// Parameter name.
        field: &'static str,
        /// Human-readable refusal reason.
        reason: &'static str,
    },
    /// Execution cancelled through [`CancelGate`].
    Cancelled,
    /// Underlying conjugate finite-volume solver refusal.
    Solver(ChtError),
}

impl fmt::Display for HoodLbmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { field, reason } => {
                write!(f, "hood-lbm invalid input {field}: {reason}")
            }
            Self::Cancelled => write!(f, "hood-lbm benchmark cancelled"),
            Self::Solver(err) => write!(f, "hood-lbm solver error: {err}"),
        }
    }
}

impl std::error::Error for HoodLbmError {}

impl From<ChtError> for HoodLbmError {
    fn from(value: ChtError) -> Self {
        match value {
            ChtError::Cancelled => Self::Cancelled,
            other => Self::Solver(other),
        }
    }
}

/// Evaluate the reduced-order `[S]` Heskestad (1984) + ASHRAE 154 capture-and-containment
/// reference law using deterministic `fs_math::det` arithmetic.
#[must_use]
pub fn s_model_capture_reference(
    convective_heat_rate_w: f64,
    hydraulic_diameter_m: f64,
    height_above_appliance_m: f64,
    ambient_temperature_k: f64,
    barometric_pressure_pa: f64,
    exhaust_volume_flow_m3_s: f64,
    crossdraft_velocity_m_s: f64,
    overhang_m: f64,
    side_panel_fraction: f64,
) -> SModelCaptureReference {
    let rho_inf = barometric_pressure_pa / (DRY_AIR_GAS_CONSTANT_J_KG_K * ambient_temperature_k);
    let sqrt_g = det::sqrt(STANDARD_GRAVITY_M_S2);
    let z0 = -1.02 * hydraulic_diameter_m;
    let z_eff = (height_above_appliance_m - z0).max(1.0e-6);

    if convective_heat_rate_w <= 0.0 {
        return SModelCaptureReference {
            required_exhaust_volume_flow_m3_s: 0.0,
            plume_centerline_velocity_m_s: 0.0,
            capture_efficiency: if exhaust_volume_flow_m3_s > 0.0 {
                1.0
            } else {
                0.0
            },
        };
    }

    let s_group =
        convective_heat_rate_w / (rho_inf * AIR_CP_J_KG_K * ambient_temperature_k * sqrt_g);
    let s_one_third = det::pow(s_group, 1.0 / 3.0);
    let z_five_thirds = det::pow(z_eff, 5.0 / 3.0);
    let m_ent = 0.196 * rho_inf * sqrt_g * s_one_third * z_five_thirds;
    let m_near = 0.0056 * (convective_heat_rate_w / 1_000.0);
    let m_p = m_ent + m_near;
    let dt_bulk = convective_heat_rate_w / (m_p * AIR_CP_J_KG_K);
    let rho_p = rho_inf * (ambient_temperature_k / (ambient_temperature_k + dt_bulk));
    let v_plume = m_p / rho_p;

    let q_kw_one_third = det::pow(convective_heat_rate_w / 1_000.0, 1.0 / 3.0);
    let u_c = 1.03 * q_kw_one_third * det::pow(z_eff, -1.0 / 3.0);

    // Matching ASHRAE 154 overhang + side-panel geometry credit and cross-draft penalty.
    let overhang_credit = (0.12 * (overhang_m / 0.15).min(2.0)).clamp(0.0, 0.24);
    let side_credit = 0.18 * side_panel_fraction.clamp(0.0, 1.0);
    let geometry_factor = (1.0 - overhang_credit - side_credit).clamp(0.55, 1.0);
    let momentum_ratio = if u_c > 1.0e-9 {
        let r = crossdraft_velocity_m_s / u_c;
        r * r
    } else {
        0.0
    };
    let crossdraft_factor = 1.0 + 1.5 * momentum_ratio;
    let v_req = (1.15 * v_plume * geometry_factor * crossdraft_factor).max(1.0e-9);

    let capture_efficiency = if exhaust_volume_flow_m3_s <= 0.0 {
        0.0
    } else {
        let ratio = exhaust_volume_flow_m3_s / v_req;
        let rk = det::pow(ratio, 4.0);
        (rk / (1.0 + rk)).clamp(0.0, 1.0)
    };

    SModelCaptureReference {
        required_exhaust_volume_flow_m3_s: v_req,
        plume_centerline_velocity_m_s: u_c,
        capture_efficiency,
    }
}

/// Run the `[F]` 3D steady Boussinesq buoyant exhaust-hood plume capture benchmark
/// and compare quantitatively against the `[S]` Heskestad / ASHRAE 154 model.
///
/// # Errors
/// Refuses invalid configuration parameters, tripped [`CancelGate`], or
/// underlying [`ChtError`] solver failure.
#[allow(clippy::too_many_lines)]
pub fn run_hood_capture_3d(
    config: HoodLbmConfig,
    gate: &CancelGate,
) -> Result<HoodLbmBenchmarkReport, HoodLbmError> {
    config.validate()?;
    if gate.is_requested() {
        return Err(HoodLbmError::Cancelled);
    }

    let [nx, ny, nz] = config.dims;
    let dx = config.dx_m;
    let mut domain = VoxelDomain::new(nx, ny, nz, dx)?;

    // Center the exhaust throat and appliance footprint inside the 3D domain.
    let throat_nx = (nx / 3).max(2);
    let throat_ny = (ny / 2).max(2);
    let tx0 = (nx - throat_nx) / 2;
    let tx1 = tx0 + throat_nx;
    let ty0 = (ny - throat_ny) / 2;
    let ty1 = ty0 + throat_ny;

    // 1. Top ceiling plane (z = nz - 1): solid stainless canopy everywhere EXCEPT the exhaust throat.
    for y in 0..ny {
        for x in 0..nx {
            let in_throat = x >= tx0 && x < tx1 && y >= ty0 && y < ty1;
            if !in_throat {
                domain.set(x, y, nz - 1, Voxel::Solid(0));
            }
        }
    }

    // 2. Front & back canopy overhang valence skirts (1 cell below ceiling, 1 cell overhang in x).
    let skirt_x_lo = tx0.saturating_sub(1);
    let skirt_x_hi = tx1.min(nx - 1);
    let skirt_z = nz - 2;
    for y in ty0..ty1 {
        if skirt_x_lo > 0 {
            domain.set(skirt_x_lo, y, skirt_z, Voxel::Solid(0));
        }
        if skirt_x_hi < nx - 1 {
            domain.set(skirt_x_hi, y, skirt_z, Voxel::Solid(0));
        }
    }

    // 3. Optional windward/leeward canopy end side panels extending downward from the
    // overhang lips across the plume cross-section, physically shielding the rising
    // thermal plume from lateral +x cross-draft while keeping lower air access open.
    if config.include_side_panels {
        let panel_z_lo = nz.saturating_sub(6).max(3);
        for z in panel_z_lo..skirt_z {
            for y in ty0..ty1 {
                if skirt_x_lo > 0 {
                    domain.set(skirt_x_lo, y, z, Voxel::Solid(0));
                }
                if skirt_x_hi < nx - 1 {
                    domain.set(skirt_x_hi, y, z, Voxel::Solid(0));
                }
            }
        }
    }

    // 4. Effective steady Boussinesq fluid properties (altitude-aware density + eddy closure).
    let rho_amb = config.barometric_pressure_pa
        / (DRY_AIR_GAS_CONSTANT_J_KG_K * config.ambient_temperature_k);
    let k_eff =
        rho_amb * AIR_CP_J_KG_K * config.eddy_kinematic_viscosity_m2_s / config.turbulent_prandtl;
    let fluid = FluidProperties {
        density_kg_m3: rho_amb,
        specific_heat_j_kg_k: AIR_CP_J_KG_K,
        conductivity_w_m_k: k_eff,
        kinematic_viscosity_m2_s: config.eddy_kinematic_viscosity_m2_s,
    };
    let solids = [SolidMaterial::new(
        "stainless-hood-canopy",
        STAINLESS_CONDUCTIVITY_W_M_K,
    )];

    // 5. Boundary conditions (Face3::ALL order: [XMin, XMax, YMin, YMax, ZMin, ZMax]).
    let (xmin_flow, xmin_thermal) = if config.crossdraft_velocity_m_s > 0.0 {
        (
            FvBoundary::Inlet {
                velocity: [config.crossdraft_velocity_m_s, 0.0, 0.0],
            },
            ThermalFace::Inflow {
                temperature: config.ambient_temperature_k,
            },
        )
    } else {
        (
            FvBoundary::Outlet,
            ThermalFace::Outflow {
                backflow_temperature: config.ambient_temperature_k,
            },
        )
    };

    let flow_faces = [
        xmin_flow,
        FvBoundary::Outlet,
        FvBoundary::Symmetry,
        FvBoundary::Symmetry,
        FvBoundary::wall(),
        FvBoundary::Pressure {
            pressure_pa: -config.exhaust_suction_pa,
        },
    ];
    let thermal_faces = [
        xmin_thermal,
        ThermalFace::Outflow {
            backflow_temperature: config.ambient_temperature_k,
        },
        ThermalFace::Adiabatic,
        ThermalFace::Adiabatic,
        ThermalFace::Adiabatic,
        ThermalFace::Outflow {
            backflow_temperature: config.ambient_temperature_k,
        },
    ];

    // 6. Volumetric convective heat source directly above the appliance surface (z == 1).
    let mut setup = ThermalSetup::new(thermal_faces);
    let x_lo = (tx0 as f64) * dx;
    let x_hi = (tx1 as f64) * dx;
    let y_lo = (ty0 as f64) * dx;
    let y_hi = (ty1 as f64) * dx;
    let z_lo = dx;
    let z_hi = 2.0 * dx;
    let heated_cells = setup.add_uniform_power(&domain, config.convective_heat_rate_w, |p| {
        p[0] > x_lo && p[0] < x_hi && p[1] > y_lo && p[1] < y_hi && p[2] > z_lo && p[2] < z_hi
    });
    if heated_cells == 0 {
        return Err(HoodLbmError::InvalidInput {
            field: "dims",
            reason: "heated appliance source region matched zero cells",
        });
    }

    let mut simple = SimpleConfig::new(flow_faces);
    simple.velocity_relaxation = config.velocity_relaxation;
    simple.tolerance = config.flow_tolerance;
    simple.max_iterations = 800;

    let beta = 1.0 / config.ambient_temperature_k;
    let mut buoyancy = FvBuoyancyConfig::new(
        [0.0, 0.0, -STANDARD_GRAVITY_M_S2],
        beta,
        config.ambient_temperature_k,
        simple,
    );
    buoyancy.sweeps_per_coupling = 5;
    buoyancy.max_couplings = config.max_couplings;
    buoyancy.temperature_tolerance = config.temperature_tolerance;

    // 7. Run steady 3D Boussinesq natural/mixed convection solve.
    let run = fv_natural_convection(&domain, &fluid, &solids, &setup, &buoyancy, gate)?;

    // 8. Extract exact 3D exhaust capture and lateral room spillage.
    let rho_cp = fluid.volumetric_heat_capacity();
    let t_amb = config.ambient_temperature_k;
    let v_exh_3d = run.flow.field.boundary_outflow(&domain, Face3::ZMax);

    let mut q_exhaust_3d = 0.0_f64;
    let mut q_lateral_adv_3d = 0.0_f64;
    let mut max_temp_k = t_amb;

    for c in 0..domain.cell_count() {
        if !domain.is_fluid(c) {
            continue;
        }
        let t_c = run.energy.temperature[c];
        if t_c > max_temp_k {
            max_temp_k = t_c;
        }
        let dt_c = t_c - t_amb;
        if domain.neighbor(c, Face3::ZMax as usize).is_none() {
            let flux = run.flow.field.outward(&domain, c, Face3::ZMax as usize);
            if flux > 0.0 {
                q_exhaust_3d += rho_cp * flux * dt_c;
            }
        }
        for side in [Face3::XMin as usize, Face3::XMax as usize] {
            if domain.neighbor(c, side).is_none() {
                let flux = run.flow.field.outward(&domain, c, side);
                if flux > 0.0 {
                    q_lateral_adv_3d += rho_cp * flux * dt_c;
                }
            }
        }
    }

    let eta_capture_3d = (q_exhaust_3d / config.convective_heat_rate_w).clamp(0.0, 1.0);
    let spilled_power_w = (config.convective_heat_rate_w - q_exhaust_3d).max(0.0);

    // 9. Compare quantitatively against [S] Heskestad + ASHRAE 154 at exact V_exh_3d.
    let width_x = (throat_nx as f64) * dx;
    let width_y = (throat_ny as f64) * dx;
    let resolved_dh = 2.0 * width_x * width_y / (width_x + width_y);
    let resolved_height = ((nz - 3) as f64) * dx;
    let side_panel_frac = if config.include_side_panels { 1.0 } else { 0.0 };
    let s_ref = s_model_capture_reference(
        config.convective_heat_rate_w,
        resolved_dh,
        resolved_height,
        t_amb,
        config.barometric_pressure_pa,
        v_exh_3d.max(0.0),
        config.crossdraft_velocity_m_s,
        dx,
        side_panel_frac,
    );
    let discrepancy = eta_capture_3d - s_ref.capture_efficiency;

    Ok(HoodLbmBenchmarkReport {
        eta_capture_3d,
        eta_capture_s_model: s_ref.capture_efficiency,
        s_vs_f_discrepancy: discrepancy,
        s_vs_f_abs_discrepancy: discrepancy.abs(),
        s_model_reference: s_ref,
        exhaust_volume_flow_m3_s: v_exh_3d,
        captured_power_w: q_exhaust_3d,
        spilled_power_w,
        lateral_advective_spill_w: q_lateral_adv_3d,
        energy_balance_relative_residual: run.energy.report.balance.relative_residual,
        max_divergence_m3_s: run.flow.field.max_divergence(&domain),
        max_temperature_k: max_temp_k,
        boussinesq_beta_delta_t: beta * (max_temp_k - t_amb),
        couplings: run.report.couplings,
        sweeps: run.report.sweeps,
        resolved_hydraulic_diameter_m: resolved_dh,
        resolved_hood_height_m: resolved_height,
    })
}

/// Sweep lateral cross-draft velocities on the `[F]` 3D hood benchmark, quantifying
/// 3D capture degradation vs the `[S]` Heskestad / ASHRAE 154 curve.
///
/// # Errors
/// Propagates any validation, cancellation, or solver refusal from [`run_hood_capture_3d`].
pub fn run_crossdraft_sweep_3d(
    base_config: HoodLbmConfig,
    crossdraft_velocities_m_s: &[f64],
    gate: &CancelGate,
) -> Result<Vec<CrossdraftSweepPoint>, HoodLbmError> {
    let mut results = Vec::with_capacity(crossdraft_velocities_m_s.len());
    for &v_cd in crossdraft_velocities_m_s {
        let mut cfg = base_config;
        cfg.crossdraft_velocity_m_s = v_cd;
        let report = run_hood_capture_3d(cfg, gate)?;
        results.push(CrossdraftSweepPoint {
            crossdraft_velocity_m_s: v_cd,
            report,
        });
    }
    Ok(results)
}
