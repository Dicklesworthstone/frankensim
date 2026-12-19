//! Offline 3-D conjugate CFD table generators for commercial kitchen modules
//! (`frankensim-jm0o9.4.3`, feature `hood-lbm`, native/offline only).
//!
//! Computes three commercial-kitchen transport tables directly from 3-D
//! finite-volume conservation laws (`fs-lbm::conjugate`) rather than hand-entered
//! scalars:
//!
//! 1. **Blast-chiller shelf air speed** ([`solve_blast_chiller_shelf_speed`]):
//!    steady `simple_flow` inside a closed recirculating 5-shelf GN 1/1 cabinet
//!    with the evaporator axial blower modeled as [`InternalFan`] + [`FanCurve`],
//!    the finned-tube evaporator coil as a Darcy–Forchheimer
//!    [`FlowResistance::Volume`] (*International Journal of Refrigeration*, 2002;
//!    *Applied Thermal Engineering*, 2008), hotel pans as solid voxels, and
//!    [`Turbulence::Lvel`]. Produces shelf-gap air speed `[m/s]` for
//!    `kitchen_cooling`'s `air_speed_m_s`.
//! 2. **Make-up air cross-drafts and ceiling diffusers**
//!    ([`solve_mua_crossdraft`]): steady `simple_flow` in a wall-canopy kitchen
//!    zone whose ceiling `Pressure` face carries [`SimpleConfig::pressure_profiles_pa`]
//!    prescribing suction at the canopy exhaust throat and supply overpressure
//!    at the ceiling MUA diffuser patch (*ASHRAE Transactions*, 2004, 2005;
//!    *HVAC&R Research*, 2007), with [`Turbulence::Lvel`]. Produces the
//!    area-averaged canopy-lip cross-draft velocity `[m/s]` replacing
//!    hand-entered `crossdraft_m_s`.
//! 3. **Walk-in door infiltration duration and strip-curtain closure**
//!    ([`solve_walkin_door_infiltration`]): transient Boussinesq lock-exchange
//!    via [`march_conjugate`] with [`UnsteadyConfig::opening_pressure_programs`]
//!    on the kitchen opening and an optional strip curtain modeled as
//!    [`FlowResistance::Planar`] across the doorway [`FacePatch`]
//!    (*Proceedings of the Institute of Refrigeration*, 1975;
//!    *International Journal of Refrigeration*, 1998, 2005;
//!    *Applied Thermal Engineering*, 2012). Produces dimensionless door-open
//!    duration factors `D_t(tau)` and strip-curtain transmission factors
//!    `(1 - E)` compiled into kitchen cold-storage modules.
//!
//! # Honest Provenance & No-Claim Boundaries
//! - Every table output carries `basis = "ungraded"`.
//! - No locked holdout reference is consulted or fitted.
//! - Runs strictly native/offline (`hood-lbm` feature); zero browser WASM bytes
//!   come from `fs-lbm`. Compiled-in numerical tables live in `fs-cli`.

#![warn(missing_docs)]

use fs_exec::CancelGate;
use fs_math::det;

use crate::conjugate::{
    Boussinesq, ConvectionScheme, EnergyConfig, FacePatch, FanCurve, FlowResistance,
    FluidProperties, FvBoundary, InternalFan, PressureOffsetProgram, SimpleConfig, SolidMaterial,
    ThermalFace, ThermalSetup, TimeScheme, Turbulence, UnsteadyConfig, Voxel, VoxelDomain,
    march_conjugate, simple_flow,
};
use crate::d3q19::Face3;

use super::HoodLbmError;

/// Explicit ungraded basis tag for every offline kitchen CFD table output.
pub const KITCHEN_CFD_TABLE_BASIS: &str = "ungraded";

const DRY_AIR_GAS_CONSTANT_J_KG_K: f64 = 8.314_462_618 / 0.028_964_7;
const STANDARD_ATMOSPHERE_PA: f64 = 101_325.0;
const STANDARD_GRAVITY_M_S2: f64 = 9.806_65;
/// Classic steady doorway buoyancy discharge coefficient
/// (*Proceedings of the Institute of Refrigeration*, 1975).
const GOSNEY_OLAMA_CD: f64 = 0.663;

fn dry_air_properties(temp_k: f64) -> FluidProperties {
    let rho = STANDARD_ATMOSPHERE_PA / (DRY_AIR_GAS_CONSTANT_J_KG_K * temp_k);
    // Sutherland-law dry-air dynamic viscosity [Pa s].
    let mu = 1.458e-6 * temp_k * det::sqrt(temp_k) / (temp_k + 110.4);
    let nu = mu / rho;
    // Standard dry-air thermal conductivity near 250..320 K [W/(m K)].
    let k = 0.0241 + 7.2e-5 * (temp_k - 273.15);
    FluidProperties {
        density_kg_m3: rho,
        specific_heat_j_kg_k: 1_006.0,
        conductivity_w_m_k: k,
        kinematic_viscosity_m2_s: nu,
    }
}

// =========================================================================
// 1. Blast-Chiller Shelf Air Speed (steady simple_flow + InternalFan +
//    FanCurve + FlowResistance::Volume + solid pans + Turbulence::Lvel)
// =========================================================================

/// Canonical commercial 5-shelf GN 1/1 blast-chiller rack loading profiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlastChillerRackProfile {
    /// Empty cabinet with zero pans (baseline airflow distribution).
    Empty,
    /// Two 65 mm GN 1/1 pans on alternating shelves.
    HalfLoad65mm,
    /// Four 65 mm GN 1/1 pans occupying every shelf slot.
    FullLoad65mm,
    /// Four deep 100 mm GN 1/1 pans occupying every shelf slot (tightest gap).
    FullLoad100mm,
}

impl BlastChillerRackProfile {
    /// Stable profile identifier used in compiled-in kitchen tables.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Empty => "empty",
            Self::HalfLoad65mm => "half_load_65mm",
            Self::FullLoad65mm => "full_load_65mm",
            Self::FullLoad100mm => "full_load_100mm",
        }
    }

    /// Nominal hotel-pan depth [mm] (0 for an empty cabinet).
    #[must_use]
    pub const fn pan_depth_mm(self) -> u16 {
        match self {
            Self::Empty => 0,
            Self::HalfLoad65mm | Self::FullLoad65mm => 65,
            Self::FullLoad100mm => 100,
        }
    }

    /// Number of loaded shelves.
    #[must_use]
    pub const fn shelves_loaded(self) -> u8 {
        match self {
            Self::Empty => 0,
            Self::HalfLoad65mm => 2,
            Self::FullLoad65mm | Self::FullLoad100mm => 4,
        }
    }

    /// All canonical blast-chiller profiles in ascending blockage order.
    pub const ALL: [Self; 4] = [
        Self::Empty,
        Self::HalfLoad65mm,
        Self::FullLoad65mm,
        Self::FullLoad100mm,
    ];
}

/// Configuration for the 3-D reach-in blast-chiller airflow solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlastChillerRig {
    /// Rack loading profile controlling solid hotel-pan voxel placement.
    pub profile: BlastChillerRackProfile,
    /// Cabinet air temperature [K] (default `275.15 K` / `2 C`).
    pub air_temp_k: f64,
    /// Uniform voxel spacing [m] (default `0.05 m` -> `14 x 13 x 17 = 3,094` cells).
    pub dx_m: f64,
    /// Evaporator coil Darcy permeability [m²] (default `2.5e-5 m²`).
    pub coil_permeability_m2: f64,
    /// Evaporator coil Forchheimer inertial coefficient [1/m] (default `18.0 m^-1`).
    pub coil_inertial_per_m: f64,
    /// SIMPLEC velocity under-relaxation factor.
    pub velocity_relaxation: f64,
    /// Maximum SIMPLEC outer sweeps.
    pub max_iterations: usize,
    /// Mass and momentum convergence tolerance.
    pub tolerance: f64,
}

impl BlastChillerRig {
    /// Pre-registered commercial GN 1/1 5-shelf horizontal-crossflow reach-in
    /// blast chiller rig.
    #[must_use]
    pub const fn commercial_gn11(profile: BlastChillerRackProfile) -> Self {
        Self {
            profile,
            air_temp_k: 275.15,
            dx_m: 0.05,
            coil_permeability_m2: 2.5e-5,
            coil_inertial_per_m: 12.0,
            velocity_relaxation: 0.30,
            max_iterations: 1200,
            tolerance: 1e-5,
        }
    }
}

/// Converged 3-D blast-chiller airflow summary for one rack loading profile.
#[derive(Debug, Clone, PartialEq)]
pub struct BlastChillerCfdResult {
    /// Explicit ungraded provenance tag.
    pub basis: &'static str,
    /// Rack loading profile evaluated.
    pub profile: BlastChillerRackProfile,
    /// Volume-averaged air speed over open fluid cells in the shelf pan zone [m/s].
    pub shelf_air_speed_m_s: f64,
    /// Peak air speed in the shelf pan zone [m/s].
    pub peak_shelf_speed_m_s: f64,
    /// Evaporator internal-fan operating volumetric flow [m³/s].
    pub fan_flow_m3_s: f64,
    /// Evaporator internal-fan static pressure rise [Pa].
    pub fan_pressure_rise_pa: f64,
    /// Total solid pan voxels occupying the shelf rack.
    pub pan_voxel_count: usize,
    /// Open fluid probe voxels sampled in the shelf zone.
    pub shelf_fluid_voxel_count: usize,
    /// Solver outer iterations taken.
    pub iterations: usize,
    /// Final SIMPLEC mass residual.
    pub mass_residual: f64,
    /// Final SIMPLEC momentum residual.
    pub momentum_residual: f64,
    /// Maximum per-cell divergence [m³/s].
    pub max_divergence_m3_s: f64,
}

/// Solve steady 3-D recirculating airflow inside a commercial reach-in blast
/// chiller using `simple_flow` + [`InternalFan`] + [`FanCurve`] +
/// [`FlowResistance::Volume`] + solid pan voxels + [`Turbulence::Lvel`].
///
/// # Errors
/// Returns [`HoodLbmError`] if input parameters are invalid or the conjugate
/// solver refuses/fails to converge.
pub fn solve_blast_chiller_shelf_speed(
    rig: &BlastChillerRig,
    gate: &CancelGate,
) -> Result<BlastChillerCfdResult, HoodLbmError> {
    if !rig.air_temp_k.is_finite() || rig.air_temp_k < 210.0 || rig.air_temp_k > 330.0 {
        return Err(HoodLbmError::InvalidInput {
            field: "air_temp_k",
            reason: "cabinet air temperature must lie in [210, 330] K",
        });
    }
    if !rig.dx_m.is_finite() || rig.dx_m <= 0.01 || rig.dx_m > 0.10 {
        return Err(HoodLbmError::InvalidInput {
            field: "dx_m",
            reason: "voxel spacing must lie in (0.01, 0.10] m",
        });
    }

    // Commercial horizontal-crossflow GN 1/1 reach-in blast chiller interior:
    // 0.80 m (X: left supply plenum + pan shelf bay + right return plenum) x
    // 0.65 m (Y: pan width + side rails) x 0.90 m (Z: bottom coil return duct + 4-shelf stack).
    let lx = 0.80;
    let ly = 0.65;
    let lz = 0.90;
    let nx = (lx / rig.dx_m).round() as usize;
    let ny = (ly / rig.dx_m).round() as usize;
    let nz = (lz / rig.dx_m).round() as usize;
    let dx = lx / (nx as f64);
    let dy = ly / (ny as f64);
    let dz = lz / (nz as f64);

    let mut domain = VoxelDomain::graded([vec![dx; nx], vec![dy; ny], vec![dz; nz]])?;

    // Horizontal deck at z = 0.15 m separates the bottom evaporator coil return duct
    // (z in [0.00, 0.15) m) from the shelf chamber (z in [0.20, 0.90) m), leaving
    // left supply riser x in [0.00, 0.15) m and right return drop x in [0.65, 0.80) m open.
    let left_plenum_x1 = ((0.15 / dx).round() as usize).clamp(2, nx / 4);
    let right_plenum_x0 = ((0.65 / dx).round() as usize).clamp(left_plenum_x1 + 4, nx - 2);
    let deck_iz = ((0.15 / dz).round() as usize).clamp(2, nz / 4);

    for iy in 0..ny {
        for ix in left_plenum_x1..right_plenum_x0 {
            domain.set(ix, iy, deck_iz, Voxel::Solid(0));
        }
    }

    // GN 1/1 pan footprint spans the cross-flow shelf bay x in [0.20, 0.60) m,
    // leaving narrow 0.05 m side rail clearances at y = 0 and y = ny - 1.
    let pan_x0 = ((0.20 / dx).round() as usize).clamp(left_plenum_x1 + 1, right_plenum_x0 - 2);
    let pan_x1 = ((0.60 / dx).round() as usize).clamp(pan_x0 + 2, right_plenum_x0);
    let pan_y0 = 1usize.min(ny.saturating_sub(2));
    let pan_y1 = ny.saturating_sub(1).max(pan_y0 + 1);

    // 4 shelf elevation bases inside z in [0.25, 0.85) m (150 mm shelf pitch).
    let shelf_z_ranges: Vec<(f64, f64)> = match rig.profile {
        BlastChillerRackProfile::Empty => Vec::new(),
        BlastChillerRackProfile::HalfLoad65mm => vec![(0.25, 0.30), (0.55, 0.60)],
        BlastChillerRackProfile::FullLoad65mm => {
            vec![(0.25, 0.30), (0.40, 0.45), (0.55, 0.60), (0.70, 0.75)]
        }
        BlastChillerRackProfile::FullLoad100mm => {
            vec![(0.25, 0.35), (0.40, 0.50), (0.55, 0.65), (0.70, 0.80)]
        }
    };

    let mut pan_voxel_count = 0usize;
    for (z_lo, z_hi) in &shelf_z_ranges {
        let iz0 = ((z_lo / dz).round() as usize).clamp(deck_iz + 1, nz - 2);
        let iz1 = ((z_hi / dz).round() as usize).clamp(iz0 + 1, nz - 1);
        for iz in iz0..iz1 {
            for iy in pan_y0..pan_y1 {
                for ix in pan_x0..pan_x1 {
                    if domain.is_fluid(domain.index(ix, iy, iz)) {
                        domain.set(ix, iy, iz, Voxel::Solid(0));
                        pan_voxel_count += 1;
                    }
                }
            }
        }
    }

    // Evaporator axial blower spans the entire left vertical riser (axis = Z, index = deck_iz + 1)
    // blowing upward into the left supply manifold so 100% of fan flow sweeps horizontally across
    // the hotel-pan shelf gaps to the right return plenum and back through the bottom coil duct.
    let fan_curve = FanCurve::new(&[(0.0, 140.0), (0.20, 108.0), (0.38, 56.0), (0.52, 0.0)])?;
    let internal_fan = InternalFan {
        patch: FacePatch {
            axis: 2,
            index: deck_iz + 1,
            lo: [0, 0, 0],
            hi: [left_plenum_x1, ny, 0],
        },
        blows_positive: true,
        curve: fan_curve,
    };

    // Finned-tube evaporator coil occupies the bottom horizontal return duct beneath the shelf deck.
    let coil = FlowResistance::Volume {
        lo: [left_plenum_x1, 0, 0],
        hi: [right_plenum_x0, ny, deck_iz],
        permeability_m2: [rig.coil_permeability_m2; 3],
        inertial_per_m: [rig.coil_inertial_per_m; 3],
    };

    let fluid = dry_air_properties(rig.air_temp_k);
    let mut cfg = SimpleConfig::new([FvBoundary::Wall { velocity: [0.0; 3] }; 6]);
    cfg.scheme = ConvectionScheme::PowerLaw;
    cfg.velocity_relaxation = rig.velocity_relaxation;
    cfg.max_iterations = rig.max_iterations;
    cfg.tolerance = rig.tolerance;
    cfg.turbulence = Turbulence::Lvel;
    cfg.internal_fans = vec![internal_fan];
    cfg.resistances = vec![coil];

    let flow = simple_flow(&domain, &fluid, &cfg, gate)?;
    let (fan_flow_m3_s, fan_pressure_rise_pa) = flow
        .report
        .internal_fans
        .first()
        .copied()
        .unwrap_or((0.0, 0.0));

    // Probe open fluid cells across the hotel-pan shelf channels above the bottom deck.
    let probe_z0 = deck_iz + 1;
    let probe_z1 = nz;
    let mut speed_vol_sum = 0.0;
    let mut vol_sum = 0.0;
    let mut peak_speed = 0.0f64;
    let mut shelf_fluid_voxel_count = 0usize;

    for iz in probe_z0..probe_z1 {
        for iy in pan_y0..pan_y1 {
            for ix in pan_x0..pan_x1 {
                let c = domain.index(ix, iy, iz);
                if !domain.is_fluid(c) {
                    continue;
                }
                let u = flow.velocity_m_s[c];
                let speed = det::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
                let vol = domain.volume(c);
                speed_vol_sum += speed * vol;
                vol_sum += vol;
                peak_speed = peak_speed.max(speed);
                shelf_fluid_voxel_count += 1;
            }
        }
    }

    let shelf_air_speed_m_s = if vol_sum > 0.0 {
        speed_vol_sum / vol_sum
    } else {
        0.0
    };

    Ok(BlastChillerCfdResult {
        basis: KITCHEN_CFD_TABLE_BASIS,
        profile: rig.profile,
        shelf_air_speed_m_s,
        peak_shelf_speed_m_s: peak_speed,
        fan_flow_m3_s,
        fan_pressure_rise_pa,
        pan_voxel_count,
        shelf_fluid_voxel_count,
        iterations: flow.report.iterations,
        mass_residual: flow.report.mass_residual,
        momentum_residual: flow.report.momentum_residual,
        max_divergence_m3_s: flow.report.max_divergence_m3_s,
    })
}

// =========================================================================
// 2. Make-Up Air Cross-Drafts & Ceiling Diffusers (steady simple_flow +
//    ceiling Pressure face with pressure_profiles_pa + Turbulence::Lvel)
// =========================================================================

/// Canonical ceiling make-up air (MUA) diffuser configurations in front of a
/// commercial wall-canopy exhaust hood (*ASHRAE Transactions*, 2004, 2005;
/// *HVAC&R Research*, 2007).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MuaDiffuserProfile {
    /// Low-throw perforated ceiling diffuser set 1.0 m in front of canopy lip.
    PerforatedFar,
    /// Perforated ceiling diffuser set 0.4 m in front of canopy lip.
    PerforatedNear,
    /// Narrower moderate-throw ceiling slot diffuser 0.6 m in front of canopy lip.
    SlotModerate,
    /// High-throw ceiling slot diffuser 0.2 m in front of canopy lip (adverse cross-draft).
    SlotClose,
}

impl MuaDiffuserProfile {
    /// Stable profile identifier used in compiled-in kitchen tables.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::PerforatedFar => "perforated_far",
            Self::PerforatedNear => "perforated_near",
            Self::SlotModerate => "slot_moderate",
            Self::SlotClose => "slot_close",
        }
    }

    /// All canonical diffuser configurations in ascending lip cross-draft order.
    pub const ALL: [Self; 4] = [
        Self::PerforatedFar,
        Self::PerforatedNear,
        Self::SlotModerate,
        Self::SlotClose,
    ];
}

/// Configuration for the 3-D wall-canopy + ceiling MUA diffuser cross-draft solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossdraftDiffuserRig {
    /// Diffuser class label.
    pub profile: MuaDiffuserProfile,
    /// Horizontal setback from canopy front lip (`y = 1.20 m`) to diffuser near edge [m].
    pub diffuser_offset_m: f64,
    /// Streamwise (Y) depth of the ceiling MUA diffuser grille [m].
    pub diffuser_depth_m: f64,
    /// Ceiling MUA supply gauge pressure over the diffuser patch [Pa] (positive).
    pub diffuser_pressure_pa: f64,
    /// Canopy exhaust throat gauge suction pressure [Pa] (positive magnitude; applied as `-value`).
    pub exhaust_suction_pa: f64,
    /// Uniform voxel spacing [m] (default `0.20 m` -> `12 x 14 x 13 = 2,184` cells).
    pub dx_m: f64,
    /// Room air temperature [K] (default `297.15 K` / `24 C`).
    pub room_temp_k: f64,
    /// SIMPLEC velocity under-relaxation factor.
    pub velocity_relaxation: f64,
    /// Maximum SIMPLEC outer sweeps.
    pub max_iterations: usize,
    /// Convergence tolerance.
    pub tolerance: f64,
}

impl CrossdraftDiffuserRig {
    /// Pre-registered commercial kitchen MUA diffuser rig for one profile
    /// (~1,100-1,300 cfm exhaust on a 5.25 ft wall canopy, ~75-95% ceiling MUA
    /// through realistic grease-filter and diffuser-grille planar resistances).
    #[must_use]
    pub const fn for_profile(profile: MuaDiffuserProfile) -> Self {
        let (diffuser_offset_m, diffuser_depth_m, diffuser_pressure_pa) = match profile {
            MuaDiffuserProfile::PerforatedFar => (1.00, 0.60, 4.0),
            MuaDiffuserProfile::PerforatedNear => (0.40, 0.60, 5.5),
            MuaDiffuserProfile::SlotModerate => (0.60, 0.20, 8.5),
            MuaDiffuserProfile::SlotClose => (0.20, 0.20, 13.0),
        };
        Self {
            profile,
            diffuser_offset_m,
            diffuser_depth_m,
            diffuser_pressure_pa,
            exhaust_suction_pa: 14.0,
            dx_m: 0.20,
            room_temp_k: 297.15,
            velocity_relaxation: 0.25,
            max_iterations: 1600,
            tolerance: 1e-4,
        }
    }
}

/// Converged 3-D MUA diffuser cross-draft summary at the canopy front lip.
#[derive(Debug, Clone, PartialEq)]
pub struct MuaCrossdraftCfdResult {
    /// Explicit ungraded provenance tag.
    pub basis: &'static str,
    /// Diffuser profile evaluated.
    pub profile: MuaDiffuserProfile,
    /// Area/volume-averaged horizontal cross-draft speed across the canopy front lip [m/s].
    pub canopy_lip_crossdraft_m_s: f64,
    /// Peak horizontal cross-draft speed at the canopy front lip [m/s].
    pub peak_lip_crossdraft_m_s: f64,
    /// Exhaust throat volumetric outflow [m³/s].
    pub exhaust_flow_m3_s: f64,
    /// Ceiling MUA diffuser volumetric inflow [m³/s].
    pub mua_flow_m3_s: f64,
    /// Solver outer iterations taken.
    pub iterations: usize,
    /// Final SIMPLEC mass residual.
    pub mass_residual: f64,
    /// Final SIMPLEC momentum residual.
    pub momentum_residual: f64,
    /// Maximum per-cell divergence [m³/s].
    pub max_divergence_m3_s: f64,
}

/// Solve steady 3-D kitchen make-up air flow from a ceiling `Pressure` face
/// with [`SimpleConfig::pressure_profiles_pa`] prescribing both the canopy
/// exhaust throat suction and the ceiling MUA diffuser supply pressure.
///
/// # Errors
/// Returns [`HoodLbmError`] on invalid inputs or solver failure.
pub fn solve_mua_crossdraft(
    rig: &CrossdraftDiffuserRig,
    gate: &CancelGate,
) -> Result<MuaCrossdraftCfdResult, HoodLbmError> {
    if !rig.diffuser_offset_m.is_finite()
        || rig.diffuser_offset_m < 0.0
        || rig.diffuser_offset_m > 1.4
    {
        return Err(HoodLbmError::InvalidInput {
            field: "diffuser_offset_m",
            reason: "diffuser offset must lie in [0.0, 1.4] m",
        });
    }
    if !rig.diffuser_depth_m.is_finite() || rig.diffuser_depth_m <= 0.0 {
        return Err(HoodLbmError::InvalidInput {
            field: "diffuser_depth_m",
            reason: "diffuser depth must be positive",
        });
    }
    if !rig.diffuser_pressure_pa.is_finite() || rig.diffuser_pressure_pa < 0.0 {
        return Err(HoodLbmError::InvalidInput {
            field: "diffuser_pressure_pa",
            reason: "diffuser supply gauge pressure must be finite and non-negative",
        });
    }
    if !rig.exhaust_suction_pa.is_finite() || rig.exhaust_suction_pa <= 0.0 {
        return Err(HoodLbmError::InvalidInput {
            field: "exhaust_suction_pa",
            reason: "exhaust suction pressure must be positive",
        });
    }
    if !rig.dx_m.is_finite() || rig.dx_m < 0.08 || rig.dx_m > 0.25 {
        return Err(HoodLbmError::InvalidInput {
            field: "dx_m",
            reason: "voxel spacing must lie in [0.08, 0.25] m",
        });
    }

    // Room slice: 2.40 m wide (X) x 3.60 m deep (Y) x 2.60 m ceiling (Z) so even
    // far ceiling diffusers (setback 1.0 m + depth 0.6 m = y up to 2.8 m) keep a
    // clean 0.8 m room buffer from the open YMax ambient boundary.
    let lx = 2.40;
    let ly = 3.60;
    let lz = 2.60;
    let nx = (lx / rig.dx_m).round() as usize;
    let ny = (ly / rig.dx_m).round() as usize;
    let nz = (lz / rig.dx_m).round() as usize;
    let dx = lx / (nx as f64);
    let dy = ly / (ny as f64);
    let dz = lz / (nz as f64);

    let mut domain = VoxelDomain::graded([vec![dx; nx], vec![dy; ny], vec![dz; nz]])?;

    // Coordinates of hood canopy, exhaust throat, ceiling MUA diffuser, and counter block.
    let hood_x0 = ((0.40 / dx).round() as usize).clamp(1, nx - 3);
    let hood_x1 = ((2.00 / dx).round() as usize).clamp(hood_x0 + 2, nx - 1);
    let canopy_y1 = ((1.20 / dy).round() as usize).clamp(3, ny - 3);
    let lip_iz = ((2.00 / dz).round() as usize).clamp(3, nz - 2);

    let throat_x0 = ((0.80 / dx).round() as usize).clamp(hood_x0 + 1, hood_x1 - 2);
    let throat_x1 = ((1.60 / dx).round() as usize).clamp(throat_x0 + 1, hood_x1 - 1);
    let throat_y0 = ((0.20 / dy).round() as usize).clamp(0, canopy_y1 - 2);
    let throat_y1 = ((0.80 / dy).round() as usize).clamp(throat_y0 + 1, canopy_y1 - 1);

    let diff_y0 = (((1.20 + rig.diffuser_offset_m) / dy).round() as usize).clamp(canopy_y1, ny - 2);
    let diff_y1 = (((1.20 + rig.diffuser_offset_m + rig.diffuser_depth_m) / dy).round() as usize)
        .clamp(diff_y0 + 1, ny - 1);

    // 1) Top ceiling deck (iz = nz - 1) is solid EVERYWHERE EXCEPT the canopy exhaust throat
    //    and the ceiling MUA diffuser opening. Only fluid-exposed ZMax cells load pressure_profiles_pa.
    let top_iz = nz - 1;
    let mut zmax_profile = vec![0.0; nx * ny];
    for iy in 0..ny {
        for ix in 0..nx {
            let in_throat = ix >= throat_x0 && ix < throat_x1 && iy >= throat_y0 && iy < throat_y1;
            let in_diffuser = ix >= hood_x0 && ix < hood_x1 && iy >= diff_y0 && iy < diff_y1;
            let plane_idx = ix + nx * iy;
            if in_throat {
                zmax_profile[plane_idx] = -rig.exhaust_suction_pa;
            } else if in_diffuser {
                zmax_profile[plane_idx] = rig.diffuser_pressure_pa;
            } else {
                domain.set(ix, iy, top_iz, Voxel::Solid(0));
            }
        }
    }

    // 2) Wall-canopy skirt walls from lip_iz up to top_iz (front skirt + side skirts).
    let front_skirt_iy = canopy_y1 - 1;
    for iz in lip_iz..top_iz {
        for ix in hood_x0..hood_x1 {
            domain.set(ix, front_skirt_iy, iz, Voxel::Solid(0));
        }
        for iy in 0..canopy_y1 {
            domain.set(hood_x0, iy, iz, Voxel::Solid(0));
            domain.set(hood_x1 - 1, iy, iz, Voxel::Solid(0));
        }
    }

    // 3) Appliance counter block beneath canopy (x in [0.60, 1.80), y in [0.20, 1.00), z < 0.80 m).
    let app_x0 = ((0.60 / dx).round() as usize).clamp(hood_x0, hood_x1 - 1);
    let app_x1 = ((1.80 / dx).round() as usize).clamp(app_x0 + 1, hood_x1);
    let app_y0 = ((0.20 / dy).round() as usize).clamp(0, front_skirt_iy);
    let app_y1 = ((1.00 / dy).round() as usize).clamp(app_y0 + 1, canopy_y1);
    let app_z1 = ((0.80 / dz).round() as usize).clamp(1, lip_iz - 1);
    for iz in 0..app_z1 {
        for iy in app_y0..app_y1 {
            for ix in app_x0..app_x1 {
                domain.set(ix, iy, iz, Voxel::Solid(0));
            }
        }
    }

    let fluid = dry_air_properties(rig.room_temp_k);
    // Face3::ALL order: [XMin, XMax, YMin, YMax, ZMin, ZMax].
    let mut cfg = SimpleConfig::new([
        FvBoundary::Wall { velocity: [0.0; 3] },   // XMin side wall
        FvBoundary::Wall { velocity: [0.0; 3] },   // XMax side wall
        FvBoundary::Wall { velocity: [0.0; 3] },   // YMin back wall
        FvBoundary::Pressure { pressure_pa: 0.0 }, // YMax open room ambient
        FvBoundary::Wall { velocity: [0.0; 3] },   // ZMin floor
        FvBoundary::Pressure { pressure_pa: 0.0 }, // ZMax ceiling throat + MUA diffuser
    ]);
    cfg.pressure_profiles_pa[Face3::ZMax as usize] = Some(zmax_profile);
    cfg.scheme = ConvectionScheme::PowerLaw;
    cfg.velocity_relaxation = rig.velocity_relaxation;
    cfg.max_iterations = rig.max_iterations;
    cfg.tolerance = rig.tolerance;
    cfg.turbulence = Turbulence::Lvel;

    // Realistic commercial hood grease-filter baffle (K_eff = 12 over dz) at the
    // canopy throat and ceiling diffuser face grille (K_eff = 25 perforated plenum,
    // K_eff = 6 louvered slot) modeled as Darcy-Forchheimer porous diffuser cells
    // so static pressure_profiles_pa drives realistic ~80% MUA-to-exhaust flow ratios.
    let (diffuser_c, diffuser_k_m2) = match rig.profile {
        MuaDiffuserProfile::PerforatedFar | MuaDiffuserProfile::PerforatedNear => {
            (25.0 / dz, 2.0e-4)
        }
        MuaDiffuserProfile::SlotModerate | MuaDiffuserProfile::SlotClose => (6.0 / dz, 5.0e-4),
    };
    cfg.resistances = vec![
        FlowResistance::Volume {
            lo: [throat_x0, throat_y0, top_iz],
            hi: [throat_x1, throat_y1, nz],
            permeability_m2: [4.0e-4; 3],
            inertial_per_m: [12.0 / dz; 3],
        },
        FlowResistance::Volume {
            lo: [hood_x0, diff_y0, top_iz],
            hi: [hood_x1, diff_y1, nz],
            permeability_m2: [diffuser_k_m2; 3],
            inertial_per_m: [diffuser_c; 3],
        },
    ];

    let flow = simple_flow(&domain, &fluid, &cfg, gate)?;

    // Measure exhaust outflow through throat cells and MUA inflow through diffuser cells on ZMax.
    let mut exhaust_flow_m3_s = 0.0;
    let mut mua_flow_m3_s = 0.0;
    for iy in 0..ny {
        for ix in 0..nx {
            let c = domain.index(ix, iy, top_iz);
            if !domain.is_fluid(c) {
                continue;
            }
            let out = flow.field.outward(&domain, c, Face3::ZMax as usize);
            let in_throat = ix >= throat_x0 && ix < throat_x1 && iy >= throat_y0 && iy < throat_y1;
            let in_diffuser = ix >= hood_x0 && ix < hood_x1 && iy >= diff_y0 && iy < diff_y1;
            if in_throat {
                exhaust_flow_m3_s += out.max(0.0);
            } else if in_diffuser {
                mua_flow_m3_s += (-out).max(0.0);
            }
        }
    }

    // Probe horizontal cross-draft speed across the canopy front lip
    // (x in [0.60, 1.80) m, y in [1.20, 1.40) m, z in [1.80, 2.20) m).
    let probe_y0 = canopy_y1;
    let probe_y1 = ((1.40 / dy).round() as usize).clamp(probe_y0 + 1, ny);
    let probe_z0 = ((1.80 / dz).round() as usize).clamp(app_z1, lip_iz);
    let probe_z1 = ((2.20 / dz).round() as usize).clamp(probe_z0 + 1, top_iz);

    let mut horiz_vol_sum = 0.0;
    let mut vol_sum = 0.0;
    let mut peak_lip_speed = 0.0f64;

    for iz in probe_z0..probe_z1 {
        for iy in probe_y0..probe_y1 {
            for ix in app_x0..app_x1 {
                let c = domain.index(ix, iy, iz);
                if !domain.is_fluid(c) {
                    continue;
                }
                let u = flow.velocity_m_s[c];
                let horiz = det::sqrt(u[0] * u[0] + u[1] * u[1]);
                let vol = domain.volume(c);
                horiz_vol_sum += horiz * vol;
                vol_sum += vol;
                peak_lip_speed = peak_lip_speed.max(horiz);
            }
        }
    }

    let canopy_lip_crossdraft_m_s = if vol_sum > 0.0 {
        horiz_vol_sum / vol_sum
    } else {
        0.0
    };

    Ok(MuaCrossdraftCfdResult {
        basis: KITCHEN_CFD_TABLE_BASIS,
        profile: rig.profile,
        canopy_lip_crossdraft_m_s,
        peak_lip_crossdraft_m_s: peak_lip_speed,
        exhaust_flow_m3_s,
        mua_flow_m3_s,
        iterations: flow.report.iterations,
        mass_residual: flow.report.mass_residual,
        momentum_residual: flow.report.momentum_residual,
        max_divergence_m3_s: flow.report.max_divergence_m3_s,
    })
}

// =========================================================================
// 3. Walk-In Door Buoyancy-Exchange Infiltration & Strip Curtain
//    (transient march_conjugate + Boussinesq + opening_pressure_programs +
//     FlowResistance::Planar)
// =========================================================================

/// Canonical vinyl strip-curtain porosity classes modeled across the walk-in
/// doorway as [`FlowResistance::Planar`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StripCurtainClass {
    /// Bare unobstructed doorway (`K = 0`).
    Bare,
    /// Worn / gapped vinyl strip curtain (`free_area = 0.35`, `K = 6.94`).
    WornGap,
    /// Standard commercial overlapped vinyl strip curtain (`free_area = 0.20`, `K = 28.43`).
    StandardOverlap,
    /// Tight heavy-overlap vinyl strip curtain (`free_area = 0.12`, `K = 88.24`).
    HeavyOverlap,
}

impl StripCurtainClass {
    /// Stable class identifier used in compiled-in kitchen tables.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Bare => "bare",
            Self::WornGap => "worn_gap",
            Self::StandardOverlap => "standard_overlap",
            Self::HeavyOverlap => "heavy_overlap",
        }
    }

    /// Open free-area ratio `f` in `(0, 1]` used in the Idelchik perforated-plate
    /// hydraulic loss formula ([`FlowResistance::perforated_plate_loss`]).
    #[must_use]
    pub const fn free_area_ratio(self) -> f64 {
        match self {
            Self::Bare => 1.0,
            Self::WornGap => 0.35,
            Self::StandardOverlap => 0.20,
            Self::HeavyOverlap => 0.12,
        }
    }

    /// Planar hydraulic loss coefficient `K` (`0.0` for bare doorway).
    #[must_use]
    pub fn loss_coefficient(self) -> f64 {
        match self {
            Self::Bare => 0.0,
            _ => FlowResistance::perforated_plate_loss(self.free_area_ratio()).unwrap_or(0.0),
        }
    }

    /// All canonical strip-curtain classes from unobstructed to tightest overlap.
    pub const ALL: [Self; 4] = [
        Self::Bare,
        Self::WornGap,
        Self::StandardOverlap,
        Self::HeavyOverlap,
    ];
}

/// Configuration for transient 3-D walk-in doorway buoyancy infiltration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WalkInDoorRig {
    /// Strip-curtain class across the doorway.
    pub curtain: StripCurtainClass,
    /// Door-open duration to march [s].
    pub duration_s: f64,
    /// Time step [s] (default `0.5 s`).
    pub time_step_s: f64,
    /// Uniform voxel spacing [m] (default `0.20 m` -> `25 x 11 x 12 = 3,300` cells).
    pub dx_m: f64,
    /// Initial walk-in cooler air temperature [K] (default `276.15 K` / `3 C`).
    pub box_temp_k: f64,
    /// Kitchen ambient air temperature [K] (default `297.15 K` / `24 C`).
    pub ambient_temp_k: f64,
    /// Optional brief door-swing pressure pulse peak on kitchen opening [Pa]
    /// (`0.0` = neutral ambient; when non-zero, opens a 0.2 m x 0.2 m walk-in
    /// ceiling pressure-relief equalization port on `XMin` so `opening_pressure_programs`
    /// drives physical differential pressure across the doorway rather than an
    /// incompressible datum shift).
    pub swing_pulse_pa: f64,
    /// SIMPLEC velocity under-relaxation inside each time step.
    pub velocity_relaxation: f64,
    /// Maximum SIMPLEC inner sweeps per time step.
    pub inner_iterations: usize,
    /// Inner mass and momentum convergence tolerance.
    pub inner_tolerance: f64,
}

impl WalkInDoorRig {
    /// Pre-registered commercial walk-in cooler (`3 C` box vs `24 C` kitchen,
    /// `1.0 m x 2.0 m` doorway) for a given duration and strip-curtain class.
    #[must_use]
    pub const fn commercial_cooler(curtain: StripCurtainClass, duration_s: f64) -> Self {
        Self {
            curtain,
            duration_s,
            time_step_s: 0.5,
            dx_m: 0.20,
            box_temp_k: 276.15,
            ambient_temp_k: 297.15,
            swing_pulse_pa: 0.0,
            velocity_relaxation: 0.45,
            inner_iterations: 160,
            inner_tolerance: 1e-4,
        }
    }
}

/// Converged transient 3-D walk-in door infiltration summary for one opening
/// duration and strip-curtain class.
#[derive(Debug, Clone, PartialEq)]
pub struct WalkInDoorCfdResult {
    /// Explicit ungraded provenance tag.
    pub basis: &'static str,
    /// Strip-curtain class evaluated.
    pub curtain: StripCurtainClass,
    /// Door-open duration marched [s].
    pub duration_s: f64,
    /// Cumulative sensible thermal energy gained by the walk-in box air [J].
    pub box_energy_gain_j: f64,
    /// Time-averaged sensible infiltration power `box_energy_gain_j / duration_s` [W].
    pub mean_sensible_power_w: f64,
    /// Steady analytical Gosney–Olama bare-doorway sensible power [W] at initial temperatures
    /// (*Proceedings of the Institute of Refrigeration*, 1975).
    pub steady_gosney_olama_sensible_w: f64,
    /// Dimensionless infiltration ratio `mean_sensible_power_w / steady_gosney_olama_sensible_w`.
    pub doorway_factor: f64,
    /// Time-averaged lower-doorway outflow velocity `u_x` over `[0, duration_s]` [m/s]
    /// (positive = cold air exiting box).
    pub lower_doorway_ux_m_s: f64,
    /// Time-averaged upper-doorway inflow velocity `u_x` over `[0, duration_s]` [m/s]
    /// (negative = warm air entering box).
    pub upper_doorway_ux_m_s: f64,
    /// Final-step mean walk-in box air temperature [K].
    pub final_box_mean_temp_k: f64,
    /// Maximum energy closure residual across all marched time steps [J].
    pub max_energy_closure_j: f64,
    /// Number of BDF2 time steps marched.
    pub steps: usize,
}

/// Steady dry-air analytical Gosney–Olama sensible infiltration power [W]
/// for a bare doorway of width `width_m` and height `height_m`
/// (*Proceedings of the Institute of Refrigeration*, 1975).
#[must_use]
pub fn steady_gosney_olama_dry_sensible_w(
    width_m: f64,
    height_m: f64,
    box_temp_k: f64,
    ambient_temp_k: f64,
) -> f64 {
    let rho_c = STANDARD_ATMOSPHERE_PA / (DRY_AIR_GAS_CONSTANT_J_KG_K * box_temp_k);
    let rho_w = STANDARD_ATMOSPHERE_PA / (DRY_AIR_GAS_CONSTANT_J_KG_K * ambient_temp_k);
    let (rho_heavy, rho_light) = if rho_c >= rho_w {
        (rho_c, rho_w)
    } else {
        (rho_w, rho_c)
    };
    let ratio_cbrt = det::pow(rho_heavy / rho_light, 1.0 / 3.0);
    let fm = det::pow(2.0 / (1.0 + ratio_cbrt), 1.5);
    let vol_flow_m3_s = (GOSNEY_OLAMA_CD / 3.0)
        * width_m
        * height_m
        * det::sqrt(STANDARD_GRAVITY_M_S2 * height_m * (rho_heavy - rho_light) / rho_heavy)
        * fm;
    // Mass flow referenced to infiltrating ambient air times cp * |dT|.
    let cp = 1_006.0;
    vol_flow_m3_s * rho_light * cp * (ambient_temp_k - box_temp_k).abs()
}

/// March transient 3-D Boussinesq lock-exchange infiltration across a walk-in
/// cooler doorway using [`march_conjugate`] + [`UnsteadyConfig::opening_pressure_programs`]
/// + optional strip curtain [`FlowResistance::Planar`].
///
/// # Errors
/// Returns [`HoodLbmError`] if inputs are invalid or the transient conjugate
/// march fails to converge.
pub fn solve_walkin_door_infiltration(
    rig: &WalkInDoorRig,
    gate: &CancelGate,
) -> Result<WalkInDoorCfdResult, HoodLbmError> {
    if !rig.duration_s.is_finite() || rig.duration_s <= 0.0 || rig.duration_s > 180.0 {
        return Err(HoodLbmError::InvalidInput {
            field: "duration_s",
            reason: "door-open duration must lie in (0, 180] s",
        });
    }
    if !rig.time_step_s.is_finite() || rig.time_step_s <= 0.0 || rig.time_step_s > rig.duration_s {
        return Err(HoodLbmError::InvalidInput {
            field: "time_step_s",
            reason: "time step must lie in (0, duration_s]",
        });
    }
    if !rig.box_temp_k.is_finite()
        || !rig.ambient_temp_k.is_finite()
        || rig.ambient_temp_k <= rig.box_temp_k
    {
        return Err(HoodLbmError::InvalidInput {
            field: "box_temp_k",
            reason: "ambient_temp_k must exceed box_temp_k",
        });
    }
    if !rig.dx_m.is_finite() || rig.dx_m < 0.10 || rig.dx_m > 0.25 {
        return Err(HoodLbmError::InvalidInput {
            field: "dx_m",
            reason: "voxel spacing must lie in [0.10, 0.25] m",
        });
    }

    // Two-zone box: cooler [0.0, 2.4) m + partition [2.4, 2.6) m + kitchen buffer [2.6, 5.0) m.
    // Width Y = 2.2 m, height Z = 2.4 m; clear doorway width 1.0 m (y in [0.6, 1.6)) x height 2.0 m.
    let lx = 5.00;
    let ly = 2.20;
    let lz = 2.40;
    let nx = (lx / rig.dx_m).round() as usize;
    let ny = (ly / rig.dx_m).round() as usize;
    let nz = (lz / rig.dx_m).round() as usize;
    let dx = lx / (nx as f64);
    let dy = ly / (ny as f64);
    let dz = lz / (nz as f64);

    let mut domain = VoxelDomain::graded([vec![dx; nx], vec![dy; ny], vec![dz; nz]])?;

    let wall_ix = ((2.40 / dx).round() as usize).clamp(4, nx - 5);
    let door_y0 = ((0.60 / dy).round() as usize).clamp(1, ny - 3);
    let door_y1 = ((1.60 / dy).round() as usize).clamp(door_y0 + 2, ny - 1);
    let door_z1 = ((2.00 / dz).round() as usize).clamp(2, nz - 1);

    for iz in 0..nz {
        for iy in 0..ny {
            let in_door = iy >= door_y0 && iy < door_y1 && iz < door_z1;
            if !in_door {
                domain.set(wall_ix, iy, iz, Voxel::Solid(0));
            }
        }
    }

    // When a differential kitchen door-swing / hood pressure pulse is active,
    // place a 1-cell walk-in pressure-relief equalization vent near the top of
    // the cooler back wall (XMin) while sealing the rest of XMin with solid wall voxels.
    let has_relief_vent = rig.swing_pulse_pa.abs() > 0.0;
    if has_relief_vent {
        let vent_iy = ny / 2;
        let vent_iz = nz - 2;
        for iz in 0..nz {
            for iy in 0..ny {
                if !(iy == vent_iy && iz == vent_iz) {
                    domain.set(0, iy, iz, Voxel::Solid(0));
                }
            }
        }
    }

    let door_width_m = ((door_y1 - door_y0) as f64) * dy;
    let door_height_m = (door_z1 as f64) * dz;

    let t_ref = 0.5 * (rig.box_temp_k + rig.ambient_temp_k);
    let fluid = dry_air_properties(t_ref);

    let mut panel_foam = SolidMaterial::new("insulated_walkin_partition", 0.025);
    panel_foam.volumetric_heat_capacity_j_m3_k = Some(5.0e4);
    let solids = [panel_foam];

    let mut initial_temperature = vec![rig.ambient_temp_k; domain.cell_count()];
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..wall_ix {
                initial_temperature[domain.index(ix, iy, iz)] = rig.box_temp_k;
            }
            // Insulated partition starts at the mean of cooler and kitchen temperatures.
            let c_wall = domain.index(wall_ix, iy, iz);
            if !domain.is_fluid(c_wall) {
                initial_temperature[c_wall] = t_ref;
            }
        }
    }

    let mut cfg = SimpleConfig::new([
        if has_relief_vent {
            FvBoundary::Pressure { pressure_pa: 0.0 } // XMin relief vent (rest solid wall)
        } else {
            FvBoundary::Wall { velocity: [0.0; 3] } // XMin sealed cooler back wall
        },
        FvBoundary::Pressure { pressure_pa: 0.0 }, // XMax open kitchen room
        FvBoundary::Wall { velocity: [0.0; 3] },   // YMin side wall
        FvBoundary::Wall { velocity: [0.0; 3] },   // YMax side wall
        FvBoundary::Wall { velocity: [0.0; 3] },   // ZMin floor
        FvBoundary::Wall { velocity: [0.0; 3] },   // ZMax ceiling
    ]);
    cfg.scheme = ConvectionScheme::PowerLaw;
    cfg.velocity_relaxation = rig.velocity_relaxation;
    cfg.turbulence = Turbulence::Lvel;

    let loss_k = rig.curtain.loss_coefficient();
    if loss_k > 0.0 {
        cfg.resistances = vec![FlowResistance::Planar {
            patch: FacePatch {
                axis: 0,
                index: wall_ix + 1,
                lo: [0, door_y0, 0],
                hi: [0, door_y1, door_z1],
            },
            loss_coefficient: loss_k,
        }];
    }

    let steps = (rig.duration_s / rig.time_step_s).round().max(1.0) as usize;
    let actual_dt = rig.duration_s / (steps as f64);
    let mut unsteady = UnsteadyConfig::new(actual_dt, steps);
    unsteady.scheme = TimeScheme::Bdf2;
    unsteady.inner_iterations = rig.inner_iterations;
    unsteady.inner_tolerance = rig.inner_tolerance;
    unsteady.average_from_step = 1;

    // Attach explicit opening_pressure_programs on the kitchen Pressure face (XMax).
    let xmax_program = if rig.swing_pulse_pa.abs() > 0.0 {
        PressureOffsetProgram::new(&[
            (0.0, 0.0),
            (0.5_f64.min(rig.duration_s * 0.25), rig.swing_pulse_pa),
            (2.0_f64.min(rig.duration_s), 0.0),
        ])?
    } else {
        PressureOffsetProgram::new(&[(0.0, 0.0), (rig.duration_s, 0.0)])?
    };
    unsteady.opening_pressure_programs[Face3::XMax as usize] = Some(xmax_program);

    let buoyancy = Boussinesq {
        gravity_m_s2: [0.0, 0.0, -STANDARD_GRAVITY_M_S2],
        expansion_per_k: 1.0 / t_ref,
        reference_temperature_k: t_ref,
    };

    let setup = ThermalSetup::new([
        if has_relief_vent {
            ThermalFace::Outflow {
                backflow_temperature: rig.box_temp_k,
            }
        } else {
            ThermalFace::Adiabatic
        },
        ThermalFace::Outflow {
            backflow_temperature: rig.ambient_temp_k,
        },
        ThermalFace::Adiabatic,
        ThermalFace::Adiabatic,
        ThermalFace::Adiabatic,
        ThermalFace::Adiabatic,
    ]);
    let energy = EnergyConfig {
        scheme: ConvectionScheme::PowerLaw,
        tolerance: 1e-10,
        max_iterations: 20_000,
    };

    let march = march_conjugate(
        &domain,
        &fluid,
        &solids,
        &setup,
        &cfg,
        &unsteady,
        Some(&buoyancy),
        &initial_temperature,
        |_| 1.0,
        |_| 1.0,
        &energy,
        None,
        gate,
    )?;

    // Integrate exact cumulative thermal energy gained by walk-in cooler air (ix < wall_ix).
    let rho_cp = fluid.volumetric_heat_capacity();
    let mut box_energy_gain_j = 0.0;
    let mut box_vol_m3 = 0.0;
    let mut box_temp_vol_sum = 0.0;
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..wall_ix {
                let c = domain.index(ix, iy, iz);
                if !domain.is_fluid(c) {
                    continue;
                }
                let vol = domain.volume(c);
                let t_final = march.temperature[c];
                box_energy_gain_j += rho_cp * vol * (t_final - rig.box_temp_k);
                box_temp_vol_sum += t_final * vol;
                box_vol_m3 += vol;
            }
        }
    }

    // Measure time-averaged doorway counterflow split over [0, duration_s] (lower vs upper half).
    let mid_z = door_z1 / 2;
    let mut lower_sum = 0.0;
    let mut lower_n = 0usize;
    let mut upper_sum = 0.0;
    let mut upper_n = 0usize;
    for iz in 0..door_z1 {
        for iy in door_y0..door_y1 {
            let c = domain.index(wall_ix, iy, iz);
            let ux = march.flow.mean_velocity_m_s[c][0];
            if iz < mid_z {
                lower_sum += ux;
                lower_n += 1;
            } else {
                upper_sum += ux;
                upper_n += 1;
            }
        }
    }

    let mean_sensible_power_w = box_energy_gain_j / rig.duration_s;
    let steady_go_w = steady_gosney_olama_dry_sensible_w(
        door_width_m,
        door_height_m,
        rig.box_temp_k,
        rig.ambient_temp_k,
    );
    let doorway_factor = if steady_go_w > 0.0 {
        mean_sensible_power_w / steady_go_w
    } else {
        0.0
    };
    let max_energy_closure_j = march
        .energy_records
        .iter()
        .map(|r| r.closure_j.abs())
        .fold(0.0f64, f64::max);

    Ok(WalkInDoorCfdResult {
        basis: KITCHEN_CFD_TABLE_BASIS,
        curtain: rig.curtain,
        duration_s: rig.duration_s,
        box_energy_gain_j,
        mean_sensible_power_w,
        steady_gosney_olama_sensible_w: steady_go_w,
        doorway_factor,
        lower_doorway_ux_m_s: if lower_n > 0 {
            lower_sum / (lower_n as f64)
        } else {
            0.0
        },
        upper_doorway_ux_m_s: if upper_n > 0 {
            upper_sum / (upper_n as f64)
        } else {
            0.0
        },
        final_box_mean_temp_k: if box_vol_m3 > 0.0 {
            box_temp_vol_sum / box_vol_m3
        } else {
            rig.box_temp_k
        },
        max_energy_closure_j,
        steps,
    })
}
