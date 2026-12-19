//! Compiled-in 3-D CFD lookup tables for commercial kitchen modules
//! (`frankensim-jm0o9.4.3`).
//!
//! Every numerical entry in this module is produced offline by the native
//! `fs-lbm::conjugate` 3-D finite-volume solver in
//! `crates/fs-lbm/src/hood_plume/kitchen_cfd_tables.rs` (feature `hood-lbm`)
//! and verified by `crates/fs-lbm/tests/kitchen_cfd_tables.rs`:
//!
//! 1. **Blast-chiller shelf air speed** ([`BLAST_CHILLER_SHELF_SPEED_TABLE`]):
//!    steady `simple_flow` + `InternalFan` + `FanCurve` + `FlowResistance::Volume`
//!    coil + solid GN 1/1 hotel pans + `Turbulence::Lvel` (`mass_res <= 1e-5`,
//!    `max_div <= 2.3e-17 m³/s`). Feeds `kitchen_cooling`'s `air_speed_m_s`.
//! 2. **Make-up air ceiling diffuser cross-drafts** ([`MUA_CROSSDRAFT_TABLE`]):
//!    steady `simple_flow` with ceiling `Pressure` face `pressure_profiles_pa`
//!    at canopy exhaust throat and ceiling MUA diffuser + `Turbulence::Lvel`
//!    (`mass_res <= 1e-4`, `max_div <= 2.8e-17 m³/s`, ~78-97% MUA/exhaust ratio;
//!    *ASHRAE Transactions*, 2004, 2005; *HVAC&R Research*, 2007). Replaces
//!    hand-entered `crossdraft_m_s`.
//! 3. **Walk-in door buoyancy-exchange duration factor and strip-curtain
//!    transmission** ([`WALKIN_DOOR_DURATION_TABLE`],
//!    [`WALKIN_STRIP_CURTAIN_TABLE`]): transient Boussinesq lock-exchange via
//!    `march_conjugate` + `opening_pressure_programs` + doorway
//!    `FlowResistance::Planar` (`closure_j <= 8.9e-6 J`; *Proceedings of the
//!    Institute of Refrigeration*, 1975; *International Journal of
//!    Refrigeration*, 1998, 2005; *Applied Thermal Engineering*, 2012).
//!
//! Pure data and piecewise-linear interpolation only: zero `fs-lbm`
//! dependency, zero clocks, zero threads, zero target/feature `cfg` branches,
//! and zero std transcendentals so native `frankensim` and browser
//! `apps/kitchen-lab/engine-run` (`wasm32`) stay byte-identical.
//!
//! All outputs produced from these tables carry `basis = "ungraded"`.

/// Explicit ungraded basis tag carried by any kitchen report entry using a
/// compiled-in offline CFD table.
pub const CFD_TABLES_BASIS: &str = "ungraded";

/// One rack-loading row of the offline 3-D blast-chiller airflow table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlastChillerShelfEntry {
    /// Stable rack-loading profile id.
    pub id: &'static str,
    /// Nominal GN 1/1 hotel-pan depth [mm] (`0` for empty cabinet).
    pub pan_depth_mm: u16,
    /// Loaded shelf count out of 4 rack levels.
    pub shelves_loaded: u8,
    /// Volume-averaged air speed across open shelf-gap fluid cells [m/s].
    pub shelf_air_speed_m_s: f64,
    /// Evaporator internal-fan operating volumetric flow [m³/s].
    pub fan_flow_m3_s: f64,
    /// Evaporator internal-fan static pressure rise [Pa].
    pub fan_pressure_rise_pa: f64,
}

/// Compiled-in 3-D blast-chiller shelf air speed table (`fs-lbm::conjugate`,
/// horizontal-crossflow GN 1/1 cabinet, `dx = 0.05 m`, `Turbulence::Lvel`).
pub const BLAST_CHILLER_SHELF_SPEED_TABLE: [BlastChillerShelfEntry; 4] = [
    BlastChillerShelfEntry {
        id: "empty",
        pan_depth_mm: 0,
        shelves_loaded: 0,
        shelf_air_speed_m_s: 1.5132,
        fan_flow_m3_s: 0.33282,
        fan_pressure_rise_pa: 69.63,
    },
    BlastChillerShelfEntry {
        id: "half_load_65mm",
        pan_depth_mm: 65,
        shelves_loaded: 2,
        shelf_air_speed_m_s: 1.2158,
        fan_flow_m3_s: 0.33371,
        fan_pressure_rise_pa: 69.37,
    },
    BlastChillerShelfEntry {
        id: "full_load_65mm",
        pan_depth_mm: 65,
        shelves_loaded: 4,
        shelf_air_speed_m_s: 1.1660,
        fan_flow_m3_s: 0.33304,
        fan_pressure_rise_pa: 69.57,
    },
    BlastChillerShelfEntry {
        id: "full_load_100mm",
        pan_depth_mm: 100,
        shelves_loaded: 4,
        shelf_air_speed_m_s: 1.5322,
        fan_flow_m3_s: 0.33065,
        fan_pressure_rise_pa: 70.26,
    },
];

/// Look up the compiled-in CFD blast-chiller shelf air speed [m/s] by rack
/// profile identifier.
///
/// # Errors
/// Returns an explanatory refusal naming the unknown profile and valid ids.
pub fn blast_chiller_shelf_speed(profile: &str) -> Result<f64, String> {
    BLAST_CHILLER_SHELF_SPEED_TABLE
        .iter()
        .find(|row| row.id == profile)
        .map(|row| row.shelf_air_speed_m_s)
        .ok_or_else(|| {
            format!(
                "unknown cfd_rack_profile {profile:?}; expected one of empty, \
                 half_load_65mm, full_load_65mm, full_load_100mm"
            )
        })
}

/// One ceiling make-up air diffuser row of the offline 3-D cross-draft table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MuaCrossdraftEntry {
    /// Stable diffuser profile id.
    pub id: &'static str,
    /// Horizontal setback from canopy front lip to diffuser near edge [m].
    pub diffuser_offset_m: f64,
    /// Streamwise diffuser grille depth [m].
    pub diffuser_depth_m: f64,
    /// Area/volume-averaged horizontal cross-draft speed at canopy front lip [m/s].
    pub canopy_lip_crossdraft_m_s: f64,
    /// Solved canopy exhaust throat volumetric flow [m³/s].
    pub exhaust_flow_m3_s: f64,
    /// Solved ceiling MUA diffuser volumetric flow [m³/s].
    pub mua_flow_m3_s: f64,
}

/// Compiled-in 3-D ceiling MUA diffuser canopy-lip cross-draft table
/// (`fs-lbm::conjugate`, `pressure_profiles_pa`, `dx = 0.20 m`, `Turbulence::Lvel`).
pub const MUA_CROSSDRAFT_TABLE: [MuaCrossdraftEntry; 4] = [
    MuaCrossdraftEntry {
        id: "perforated_far",
        diffuser_offset_m: 1.00,
        diffuser_depth_m: 0.60,
        canopy_lip_crossdraft_m_s: 0.1268,
        exhaust_flow_m3_s: 0.6304,
        mua_flow_m3_s: 0.4987,
    },
    MuaCrossdraftEntry {
        id: "perforated_near",
        diffuser_offset_m: 0.40,
        diffuser_depth_m: 0.60,
        canopy_lip_crossdraft_m_s: 0.1431,
        exhaust_flow_m3_s: 0.6295,
        mua_flow_m3_s: 0.5847,
    },
    MuaCrossdraftEntry {
        id: "slot_moderate",
        diffuser_offset_m: 0.60,
        diffuser_depth_m: 0.20,
        canopy_lip_crossdraft_m_s: 0.1655,
        exhaust_flow_m3_s: 0.6313,
        mua_flow_m3_s: 0.4922,
    },
    MuaCrossdraftEntry {
        id: "slot_close",
        diffuser_offset_m: 0.20,
        diffuser_depth_m: 0.20,
        canopy_lip_crossdraft_m_s: 0.2462,
        exhaust_flow_m3_s: 0.6281,
        mua_flow_m3_s: 0.6085,
    },
];

/// Look up the compiled-in CFD canopy-lip cross-draft velocity [m/s] by ceiling
/// make-up air diffuser profile identifier.
///
/// # Errors
/// Returns an explanatory refusal naming the unknown profile and valid ids.
pub fn mua_crossdraft_speed(profile: &str) -> Result<f64, String> {
    MUA_CROSSDRAFT_TABLE
        .iter()
        .find(|row| row.id == profile)
        .map(|row| row.canopy_lip_crossdraft_m_s)
        .ok_or_else(|| {
            format!(
                "unknown mua_diffuser_profile {profile:?}; expected one of perforated_far, \
                 perforated_near, slot_moderate, slot_close"
            )
        })
}

/// Compiled-in transient walk-in door buoyancy-exchange duration closure
/// `(open_seconds, doorway_factor D_t)` from 3-D Boussinesq `march_conjugate`
/// (`3 C` cooler vs `24 C` kitchen, `1.0 m x 2.0 m` clear doorway, BDF2 `dt = 0.5 s`,
/// normalized to steady Gosney–Olama dry-air sensible exchange).
///
/// Captures both early inertial spin-up (`2 s -> 5 s` peak) and finite-box cold-pool
/// depletion over longer openings (`5 s -> 60 s`).
pub const WALKIN_DOOR_DURATION_TABLE: [(f64, f64); 8] = [
    (2.0, 0.6459),
    (5.0, 0.8167),
    (10.0, 0.7743),
    (15.0, 0.6675),
    (20.0, 0.5878),
    (30.0, 0.4833),
    (45.0, 0.3875),
    (60.0, 0.3163),
];

/// Evaluate the dimensionless doorway duration factor `D_t(open_seconds)` in `[0, 1]`
/// by piecewise-linear interpolation on [`WALKIN_DOOR_DURATION_TABLE`].
///
/// Returns `0.0` for `open_seconds <= 0.0`, linearly ramps from `(0, 0)` to the
/// 2 s knot for `0 < open_seconds < 2`, interpolates between knots in `[2, 60] s`,
/// and clamps to the 60 s factor for `open_seconds >= 60 s`.
#[must_use]
pub fn walkin_door_duration_factor(open_seconds: f64) -> f64 {
    if !open_seconds.is_finite() || open_seconds <= 0.0 {
        return 0.0;
    }
    let first = WALKIN_DOOR_DURATION_TABLE[0];
    if open_seconds < first.0 {
        return first.1 * (open_seconds / first.0);
    }
    for pair in WALKIN_DOOR_DURATION_TABLE.windows(2) {
        let (t0, f0) = pair[0];
        let (t1, f1) = pair[1];
        if open_seconds <= t1 {
            let w = (open_seconds - t0) / (t1 - t0);
            return f0 + w * (f1 - f0);
        }
    }
    WALKIN_DOOR_DURATION_TABLE[WALKIN_DOOR_DURATION_TABLE.len() - 1].1
}

/// One vinyl strip-curtain row of the offline 3-D walk-in doorway table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WalkInStripCurtainEntry {
    /// Stable strip-curtain class id.
    pub id: &'static str,
    /// Open free-area ratio `f` in `(0, 1]`.
    pub free_area_ratio: f64,
    /// Planar hydraulic loss coefficient `K` (`FlowResistance::Planar`).
    pub loss_coefficient_k: f64,
    /// Time-integrated enthalpy transmission `E_curtain(15 s) / E_bare(15 s)` in `(0, 1]`.
    pub transmission: f64,
}

/// Compiled-in 3-D walk-in vinyl strip-curtain transmission table
/// (`fs-lbm::conjugate` transient Boussinesq `march_conjugate` + `FlowResistance::Planar`
/// across a `1.0 m x 2.0 m` doorway at 15 s opening duration).
pub const WALKIN_STRIP_CURTAIN_TABLE: [WalkInStripCurtainEntry; 4] = [
    WalkInStripCurtainEntry {
        id: "bare",
        free_area_ratio: 1.00,
        loss_coefficient_k: 0.00,
        transmission: 1.0000,
    },
    WalkInStripCurtainEntry {
        id: "worn_gap",
        free_area_ratio: 0.35,
        loss_coefficient_k: 12.15,
        transmission: 0.3470,
    },
    WalkInStripCurtainEntry {
        id: "standard_overlap",
        free_area_ratio: 0.20,
        loss_coefficient_k: 51.29,
        transmission: 0.2342,
    },
    WalkInStripCurtainEntry {
        id: "heavy_overlap",
        free_area_ratio: 0.12,
        loss_coefficient_k: 165.38,
        transmission: 0.1756,
    },
];

/// Look up the compiled-in CFD vinyl strip-curtain transmission `(1 - E)` by
/// curtain class identifier.
///
/// # Errors
/// Returns an explanatory refusal naming the unknown class and valid ids.
pub fn walkin_strip_curtain_transmission(profile: &str) -> Result<f64, String> {
    WALKIN_STRIP_CURTAIN_TABLE
        .iter()
        .find(|row| row.id == profile)
        .map(|row| row.transmission)
        .ok_or_else(|| {
            format!(
                "unknown strip_curtain_profile {profile:?}; expected one of bare, \
                 worn_gap, standard_overlap, heavy_overlap"
            )
        })
}
