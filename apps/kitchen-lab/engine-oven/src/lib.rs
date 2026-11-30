//! Combi Oven & Yeast Baking Conservation Kernel (`engine-oven`, `KM8.3`).
//!
//! Couples cavity dry-bulb temperature, steam relative humidity (`0..100%`),
//! convection fan speed (`0..100%`), and dough hydration (`55..85%`) to compute:
//! - Convective + condensing-steam boundary heat transfer (`h_conv + h_steam`),
//! - 1D crumb/crust thermal profile and porous moisture evaporation,
//! - CO2 + vapor **Oven Spring** volume expansion ratio (`1.0x -> 2.35x`) locked in
//!   once crumb reaches starch gelatinization / gluten set (`~68 C`),
//! - Arrhenius crust Maillard browning and exact `cook_yield_ppm`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

const R_GAS_J_MOL_K: f64 = 8.314_462_618;

/// Static configuration for one combi-oven baking or roasting run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OvenConfig {
    /// Cavity dry-bulb temperature setpoint [C] (`120.0..260.0`).
    pub cavity_temp_c: f64,
    /// Cavity steam relative humidity / saturation fraction in `[0.0, 1.0]`.
    pub steam_rh: f64,
    /// Convection fan speed fraction in `[0.0, 1.0]`.
    pub fan_speed: f64,
    /// Dough hydration fraction (water / flour mass ratio) in `[0.55, 0.85]`.
    pub hydration: f64,
    /// Initial raw dough/protein mass [g].
    pub initial_mass_g: f64,
}

impl Default for OvenConfig {
    fn default() -> Self {
        Self {
            cavity_temp_c: 215.0,
            steam_rh: 0.45,
            fan_speed: 0.70,
            hydration: 0.72,
            initial_mass_g: 850.0,
        }
    }
}

/// Dynamic physical state of the combi-oven & yeast baking lab.
#[derive(Debug, Clone, PartialEq)]
pub struct OvenState {
    /// Elapsed baking/roasting time [s].
    pub time_s: f64,
    /// Exterior crust temperature [C].
    pub crust_temp_c: f64,
    /// Interior crumb/core temperature [C].
    pub core_temp_c: f64,
    /// Current total mass [g].
    pub mass_g: f64,
    /// Live oven-spring volumetric expansion ratio relative to proofed dough (`>= 1.0`).
    pub oven_spring_ratio: f64,
    /// Crust gelatinization / starch set lock-in fraction `[0.0, 1.0]`.
    pub crust_set_frac: f64,
    /// Arrhenius crust Maillard browning progress `[0.0, 1.0]`.
    pub maillard_progress: f64,
    /// Exact cook yield in parts-per-million (`1_000_000 * mass_g / initial_mass_g`).
    pub cook_yield_ppm: i64,
    /// Instantaneous surface convective + steam condensation coefficient [W/(m^2 K)].
    pub effective_h_w_m2_k: f64,
}

impl OvenState {
    /// Initial chilled/proofed dough or protein state entering the combi cavity (`24 C`).
    #[must_use]
    pub fn initial(cfg: &OvenConfig) -> Self {
        Self {
            time_s: 0.0,
            crust_temp_c: 24.0,
            core_temp_c: 22.0,
            mass_g: cfg.initial_mass_g.clamp(100.0, 5_000.0),
            oven_spring_ratio: 1.0,
            crust_set_frac: 0.0,
            maillard_progress: 0.0,
            cook_yield_ppm: 1_000_000,
            effective_h_w_m2_k: 18.0,
        }
    }
}

fn det_exp(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_sign_positive() {
            f64::INFINITY
        } else {
            0.0
        };
    }
    if x > 700.0 {
        return f64::INFINITY;
    }
    if x < -700.0 {
        return 0.0;
    }
    let ln2 = core::f64::consts::LN_2;
    let k = (x / ln2).round();
    let r = x - k * ln2;
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    for n in 1..=16 {
        term *= r / (n as f64);
        sum += term;
    }
    let ki = k as i32;
    let scale = f64::from_bits(((1023_i64 + i64::from(ki)) as u64) << 52);
    sum * scale
}

/// Advance the combi-oven & yeast baking conservation model by `dt_s` seconds.
pub fn step_oven(state: &mut OvenState, cfg: &OvenConfig, dt_s: f64) {
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return;
    }
    let n_sub = ((dt_s / 0.25).ceil() as usize).clamp(1, 200);
    let h = dt_s / (n_sub as f64);

    let t_cav = cfg.cavity_temp_c.clamp(95.0, 280.0);
    let rh = cfg.steam_rh.clamp(0.0, 1.0);
    let fan = cfg.fan_speed.clamp(0.0, 1.0);
    let hyd = cfg.hydration.clamp(0.50, 0.90);
    let init_mass_g = cfg.initial_mass_g.clamp(100.0, 5_000.0);

    // Dew-point approximation for atmospheric combi steam chamber (60 C..100 C)
    let dew_point_c = 50.0 + 50.0 * rh;
    let area_m2 = 0.055_f64;
    let cp_dough = 2_850.0 + 1_100.0 * (hyd - 0.55);
    let c_crust = (0.28 * init_mass_g / 1000.0) * cp_dough;
    let c_core = (0.72 * init_mass_g / 1000.0) * cp_dough;
    let g_internal = 0.34 * area_m2 / 0.028;

    for _ in 0..n_sub {
        // Forced convection + radiative + latent steam condensation when crust < dew point
        let h_conv = 14.0 + 34.0 * fan;
        let h_rad = 9.5;
        let h_cond = if state.crust_temp_c < dew_point_c {
            145.0 * rh * ((dew_point_c - state.crust_temp_c) / 40.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let h_eff = h_conv + h_rad + h_cond;
        state.effective_h_w_m2_k = h_eff;

        let q_ext = h_eff * area_m2 * (t_cav - state.crust_temp_c);
        let q_cond_in = g_internal * (state.crust_temp_c - state.core_temp_c);

        // Porous moisture evaporation suppressed proportionally by cavity steam RH
        let dry_drive = (1.0 - 0.84 * rh).max(0.08);
        let evap_drive_c = (state.crust_temp_c - 58.0).max(0.0);
        let evap_rate_g_s =
            (0.0022 * dry_drive * (0.6 + 0.6 * fan) * evap_drive_c * (0.7 + 0.5 * hyd))
                .clamp(0.0, 0.65);
        let q_evap_w = evap_rate_g_s * 2_260.0;

        state.crust_temp_c = (state.crust_temp_c + ((q_ext - q_cond_in - q_evap_w) / c_crust) * h)
            .clamp(15.0, t_cav);
        state.core_temp_c = (state.core_temp_c + (q_cond_in / c_core) * h).clamp(15.0, 99.5);

        let min_mass_g = init_mass_g * 0.68;
        state.mass_g = (state.mass_g - evap_rate_g_s * h).max(min_mass_g);

        // Crust starch/gluten set delays under steam, permitting fuller CO2/vapor oven spring!
        if state.crust_temp_c > 68.0 {
            let set_rate = (0.0045 * (1.0 - 0.55 * rh)) * ((state.crust_temp_c - 68.0) / 40.0);
            state.crust_set_frac = (state.crust_set_frac + set_rate * h).clamp(0.0, 1.0);
        }

        // Yeast CO2 + thermal gas expansion drives oven spring while core is in 30..75 C and crust is pliable
        if state.core_temp_c > 26.0 && state.core_temp_c < 78.0 && state.crust_set_frac < 0.98 {
            let yeast_activity =
                det_exp(-0.0035 * (state.core_temp_c - 48.0) * (state.core_temp_c - 48.0));
            let mobility = (1.0 - state.crust_set_frac) * (0.75 + 0.65 * hyd);
            let max_spring = 1.45 + 0.85 * hyd + 0.25 * rh;
            let ds = 0.0042
                * yeast_activity
                * mobility
                * (max_spring - state.oven_spring_ratio).max(0.0);
            state.oven_spring_ratio = (state.oven_spring_ratio + ds * h).clamp(1.0, 2.45);
        }

        // Arrhenius Maillard browning on dry crust (`T_crust > 115 C`, slowed while wet steam condenses)
        if state.crust_temp_c > 115.0 {
            let tk = state.crust_temp_c + 273.15;
            let k_rate = 1.6e10 * det_exp(-105_000.0 / (R_GAS_J_MOL_K * tk)) * (1.0 - 0.35 * rh);
            state.maillard_progress = 1.0 - (1.0 - state.maillard_progress) * det_exp(-k_rate * h);
        }

        state.time_s += h;
    }

    let yield_ratio = (state.mass_g / init_mass_g).clamp(0.0, 1.0);
    state.cook_yield_ppm = (yield_ratio * 1_000_000.0).round() as i64;
}
