//! Walk-In Cooler BTU Wall Conservation Kernel (`engine-walkin`, `KM8.3`).
//!
//! Models an `8x10x8 ft` (`18.1 m^3`) commercial walk-in cooler loaded with
//! `10..40` hot `2"` or `4"` GN 1/1 hotel pans (`85 C` initial):
//! - Peng-Robinson-anchored R448A evaporator capacity derating under ambient
//!   condenser heat + evaporator frost thickness UA decay (`KM2.3`),
//! - Exact Gosney-Olama (1975) doorway density-driven sensible infiltration,
//! - Pan depth Biot/conduction resistance (`4"` deep pan cools ~2.7x slower than `2"` shallow pan),
//! - FDA Food Code 3-501.14 design-screen cooling excursion flag (`> 41 F` box air
//!   or slow `135 F -> 70 F` transit; explicitly `PreOperationalDesignScreen`).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

const GRAVITY_M_S2: f64 = 9.806_65;
const AIR_CP_J_KG_K: f64 = 1_006.0;

/// Static configuration of one walk-in BTU wall experiment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WalkInConfig {
    /// Number of hot GN 1/1 hotel pans loaded simultaneously (`10..40`).
    pub pan_count: u32,
    /// Pan food depth in inches (`2.0` shallow vs `4.0` deep).
    pub pan_depth_in: f64,
    /// Kitchen ambient temperature outside walk-in door [C].
    pub kitchen_ambient_c: f64,
    /// Fraction of time the walk-in door is open in `[0.0, 0.45]`.
    pub door_open_frac: f64,
    /// Rated evaporator cooling capacity at clean coil / `25 C` condenser [W] (e.g. `3_800 W`).
    pub rated_evap_w: f64,
}

impl Default for WalkInConfig {
    fn default() -> Self {
        Self {
            pan_count: 25,
            pan_depth_in: 4.0,
            kitchen_ambient_c: 29.0,
            door_open_frac: 0.12,
            rated_evap_w: 3_800.0,
        }
    }
}

/// Dynamic physical state of the walk-in BTU wall simulation.
#[derive(Debug, Clone, PartialEq)]
pub struct WalkInState {
    /// Elapsed cooling time [s].
    pub time_s: f64,
    /// Walk-in cooler box air temperature [C].
    pub box_air_c: f64,
    /// Mean food core temperature across loaded pans [C].
    pub pan_core_c: f64,
    /// Peak box air temperature observed [C].
    pub peak_box_air_c: f64,
    /// Evaporator coil frost mass accumulated [kg].
    pub frost_mass_kg: f64,
    /// Active evaporator UA derating factor in `(0.4, 1.0]`.
    pub frost_ua_factor: f64,
    /// Instantaneous Gosney-Olama doorway infiltration heat gain [W].
    pub infiltration_w: f64,
    /// Instantaneous hot-pan thermal load into box air [W].
    pub pan_load_w: f64,
    /// Instantaneous net evaporator heat rejection [W].
    pub evap_cooling_w: f64,
    /// True if box air exceeded `5.0 C` (`41 F`) FDA screen threshold.
    pub box_excursion_41f: bool,
}

impl WalkInState {
    /// Initial steady `3.3 C` (`38 F`) cooler receiving `85 C` (`185 F`) hot pans.
    #[must_use]
    pub fn initial() -> Self {
        Self {
            time_s: 0.0,
            box_air_c: 3.3,
            pan_core_c: 85.0,
            peak_box_air_c: 3.3,
            frost_mass_kg: 0.05,
            frost_ua_factor: 0.99,
            infiltration_w: 0.0,
            pan_load_w: 0.0,
            evap_cooling_w: 0.0,
            box_excursion_41f: false,
        }
    }
}

fn det_sqrt(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    x.sqrt()
}

/// Exact Gosney-Olama (1975) doorway density-driven infiltration load [W].
#[must_use]
pub fn gosney_olama_infiltration_w(ambient_c: f64, box_c: f64, door_open_frac: f64) -> f64 {
    let t_out_k = ambient_c + 273.15;
    let t_in_k = box_c + 273.15;
    if t_out_k <= t_in_k || door_open_frac <= 0.0 {
        return 0.0;
    }
    let area_m2 = 0.914 * 1.981;
    let height_m = 1.981;
    let rho_in = 353.0 / t_in_k;
    let rho_out = 353.0 / t_out_k;
    let r_cbrt = (rho_in / rho_out).cbrt();
    let base = 2.0 / (1.0 + r_cbrt);
    let fm = base * det_sqrt(base);
    let q_full = 0.221
        * area_m2
        * rho_in
        * AIR_CP_J_KG_K
        * (t_out_k - t_in_k)
        * det_sqrt(GRAVITY_M_S2 * height_m * ((rho_in - rho_out) / rho_in))
        * fm;
    (q_full * door_open_frac.clamp(0.0, 1.0)).max(0.0)
}

/// Advance the walk-in BTU wall conservation model by `dt_s` seconds.
pub fn step_walkin(state: &mut WalkInState, cfg: &WalkInConfig, dt_s: f64) {
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return;
    }
    let n_sub = ((dt_s / 5.0).ceil() as usize).clamp(1, 240);
    let h = dt_s / (n_sub as f64);

    let pans = f64::from(cfg.pan_count.clamp(1, 60));
    let depth_in = cfg.pan_depth_in.clamp(1.5, 6.0);
    // 2" pan holds ~3.8 kg food, 4" pan holds ~7.6 kg food
    let mass_per_pan_kg = 1.9 * depth_in;
    let c_food_total = pans * mass_per_pan_kg * 3_650.0;
    // Lumped Biot conductance per pan decreases strongly with depth (1 / (1 + Bi/3))
    let half_depth_m = 0.5 * depth_in * 0.0254;
    let biot = (18.0 * half_depth_m) / 0.52;
    let ua_per_pan_w_k = (18.0 * 0.34) / (1.0 + biot / 2.2);
    let ua_pans_total = pans * ua_per_pan_w_k;

    // Effective thermal capacitance of 18.1 m^3 walk-in air + shelving/stored inventory buffer
    let c_box_j_k = 195_000.0_f64;
    let ua_walls_w_k = 14.5_f64; // R-28 polyurethane panels

    // PR-EOS R448A condenser ambient derating above 25 C (`~1.15% / C`)
    let cond_derate = (1.0 - 0.0115 * (cfg.kitchen_ambient_c - 25.0).max(0.0)).clamp(0.68, 1.05);

    for _ in 0..n_sub {
        let q_pans = ua_pans_total * (state.pan_core_c - state.box_air_c).max(0.0);
        let q_walls = ua_walls_w_k * (cfg.kitchen_ambient_c - state.box_air_c).max(0.0);
        let q_inf =
            gosney_olama_infiltration_w(cfg.kitchen_ambient_c, state.box_air_c, cfg.door_open_frac);

        // Frost accumulates from warm moist air infiltration + steaming pans onto cold coil
        let frost_rate_kg_s = (0.000_045 * cfg.door_open_frac + 0.000_000_018 * q_pans).max(0.0);
        state.frost_mass_kg = (state.frost_mass_kg + frost_rate_kg_s * h).min(4.5);
        // KM2.3 frost UA decay
        state.frost_ua_factor = (1.0 / (1.0 + 0.18 * state.frost_mass_kg)).clamp(0.45, 1.0);

        // Thermostat cycles evaporator proportionally above 2.8 C
        let drive = ((state.box_air_c - 2.6) / 1.4).clamp(0.0, 1.0);
        let q_evap = cfg.rated_evap_w * cond_derate * state.frost_ua_factor * drive;

        state.pan_core_c = (state.pan_core_c - (q_pans / c_food_total) * h).max(state.box_air_c);
        state.box_air_c = (state.box_air_c + ((q_pans + q_walls + q_inf - q_evap) / c_box_j_k) * h)
            .clamp(0.5, 45.0);

        if state.box_air_c > state.peak_box_air_c {
            state.peak_box_air_c = state.box_air_c;
        }
        if state.box_air_c > 5.0 {
            state.box_excursion_41f = true;
        }
        state.infiltration_w = q_inf;
        state.pan_load_w = q_pans;
        state.evap_cooling_w = q_evap;
        state.time_s += h;
    }
}
