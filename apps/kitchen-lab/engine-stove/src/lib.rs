//! Stovetop Micro-Lab Conservation Kernel (`engine-stove`, `KM8.3`).
//!
//! Models coupled energy and mass conservation across:
//! - Heat source (`Gas`, `ElectricCoil`, `Induction` with ferromagnetic pan coupling),
//! - Pan material (`CastIron`, `TriPly`, `Stainless304`, `Aluminum`),
//! - Cooking fat film (`Butter`, `Canola`, `Lard` with smoke-point telemetry;
//!   emissivity and smoke thresholds carry explicit `fitted` provenance),
//! - 8-slice 1D finite-difference steak conduction + surface moisture evaporation
//!   + Arrhenius Maillard crust browning (`200 g` or `600 g` cut),
//! - Transient `120 mL` wine deglaze film-boiling quench and fond dissolution.
//!
//! Strictly deterministic pure Rust (`#![forbid(unsafe_code)]`, zero `.powi`/`.powf`).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

/// Number of finite-difference thermal slices through the protein thickness.
pub const STEAK_SLICES: usize = 8;

/// Universal gas constant [J/(mol K)].
const R_GAS_J_MOL_K: f64 = 8.314_462_618;

/// Heat-source selection for the stovetop micro-lab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum HeatSource {
    /// Open natural-gas flame ring (`18,000 BTU/h` ~ `5.27 kW` input, ~42% pan transfer).
    Gas = 0,
    /// Radiant electric coil (`2.5 kW`, ~68% contact/radiation transfer).
    ElectricCoil = 1,
    /// Commercial `3.5 kW` eddy-current induction hob (~88% ferromagnetic, ~6% non-magnetic Al).
    Induction = 2,
}

/// Pan metallurgy selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PanMaterial {
    /// Seasoned cast iron (high thermal mass, ferromagnetic, moderate diffusivity).
    CastIron = 0,
    /// Tri-ply clad stainless/aluminum/ferritic stainless (balanced mass + ferromagnetic).
    TriPly = 1,
    /// Monolithic 304 austenitic stainless steel (weak ferromagnetic coupling, lower k).
    Stainless304 = 2,
    /// Commercial heavy-gauge aluminum (high diffusivity, non-ferromagnetic).
    Aluminum = 3,
}

/// Cooking fat film selection (smoke point & emissivity marked `fitted`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CookingFat {
    /// Clarified/whole butter (`177 C` smoke point, `fitted`).
    Butter = 0,
    /// Refined canola oil (`204 C` smoke point, `fitted`).
    Canola = 1,
    /// Rendered lard (`190 C` smoke point, `fitted`).
    Lard = 2,
}

/// Static configuration of one stovetop experiment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StoveConfig {
    /// Heat source type.
    pub source: HeatSource,
    /// Pan metallurgy.
    pub pan: PanMaterial,
    /// Cooking fat film.
    pub fat: CookingFat,
    /// Burner throttle fraction in `[0.0, 1.0]`.
    pub power_frac: f64,
    /// Protein cut mass [g] (`200.0` or `600.0` typical).
    pub steak_mass_g: f64,
    /// Ambient kitchen air temperature [C].
    pub ambient_c: f64,
}

impl Default for StoveConfig {
    fn default() -> Self {
        Self {
            source: HeatSource::Induction,
            pan: PanMaterial::CastIron,
            fat: CookingFat::Canola,
            power_frac: 0.78,
            steak_mass_g: 200.0,
            ambient_c: 23.0,
        }
    }
}

/// Dynamic physical state of the stovetop micro-lab.
#[derive(Debug, Clone, PartialEq)]
pub struct StoveState {
    /// Elapsed simulation time [s].
    pub time_s: f64,
    /// Pan bottom layer temperature [C].
    pub pan_bottom_c: f64,
    /// Pan cooking surface temperature [C].
    pub pan_surface_c: f64,
    /// 8-slice 1D protein temperature profile [C] (index 0 = sear face, 7 = top face).
    pub slice_temps_c: [f64; STEAK_SLICES],
    /// Remaining steak mass [g].
    pub steak_mass_g: f64,
    /// Accumulated Maillard crust browning progress in `[0.0, 1.0]`.
    pub maillard_progress: f64,
    /// Remaining wine liquid mass on pan surface from deglaze impulse [g].
    pub deglaze_liquid_g: f64,
    /// Cumulative steam/ethanol vapor mass boiled off during deglaze [g].
    pub vapor_released_g: f64,
    /// Cumulative electrical/gas energy delivered to pan bottom [kJ].
    pub energy_input_kj: f64,
    /// True whenever pan surface exceeds selected fat smoke point.
    pub smoking: bool,
    /// Remaining caramelised fond dissolved fraction `[0.0, 1.0]`.
    pub fond_dissolved: f64,
    /// Current coupled net electrical/thermal power into pan [W].
    pub net_power_in_w: f64,
}

impl StoveState {
    /// Initialize a preheated pan (`195 C`) receiving a tempered steak (`14 C`).
    #[must_use]
    pub fn initial(cfg: &StoveConfig) -> Self {
        Self {
            time_s: 0.0,
            pan_bottom_c: 198.0,
            pan_surface_c: 192.0,
            slice_temps_c: [14.0; STEAK_SLICES],
            steak_mass_g: cfg.steak_mass_g.clamp(80.0, 1_200.0),
            maillard_progress: 0.0,
            deglaze_liquid_g: 0.0,
            vapor_released_g: 0.0,
            energy_input_kj: 0.0,
            smoking: false,
            fond_dissolved: 0.0,
            net_power_in_w: 0.0,
        }
    }

    /// Trigger the `"Deglaze w/ 120 mL Wine"` impulse (`118.8 g` aqueous ethanol at `18 C`).
    pub fn trigger_deglaze_120ml(&mut self) {
        self.deglaze_liquid_g += 118.8;
    }

    /// Protein core temperature [C] (midpoint slice).
    #[must_use]
    pub fn core_temp_c(&self) -> f64 {
        0.5 * (self.slice_temps_c[3] + self.slice_temps_c[4])
    }

    /// Cook yield in parts-per-million (`1_000_000 * m_now / m_initial`).
    #[must_use]
    pub fn cook_yield_ppm(&self, initial_mass_g: f64) -> i64 {
        let ratio = (self.steak_mass_g / initial_mass_g.max(1.0)).clamp(0.0, 1.0);
        (ratio * 1_000_000.0).round() as i64
    }
}

/// Pure safe deterministic exponential `exp(x)` matching IEEE-754 within `< 1e-13`.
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

/// Pan physical properties `(mass_kg, cp_j_kg_k, r_internal_k_w, induction_coupling)`.
#[must_use]
pub const fn pan_properties(pan: PanMaterial) -> (f64, f64, f64, f64) {
    match pan {
        PanMaterial::CastIron => (2.65, 460.0, 0.0085, 0.90),
        PanMaterial::TriPly => (1.45, 560.0, 0.0042, 0.84),
        PanMaterial::Stainless304 => (1.25, 500.0, 0.0145, 0.32),
        PanMaterial::Aluminum => (0.92, 900.0, 0.0022, 0.06),
    }
}

/// Fat smoke point [C] and contact conductance multiplier (`fitted` provenance).
#[must_use]
pub const fn fat_properties(fat: CookingFat) -> (f64, f64) {
    match fat {
        CookingFat::Butter => (177.0, 1.02),
        CookingFat::Canola => (204.0, 1.00),
        CookingFat::Lard => (190.0, 1.04),
    }
}

/// Effective electrical/thermal power coupled into the pan bottom [W].
#[must_use]
pub fn coupled_burner_power_w(cfg: &StoveConfig) -> f64 {
    let throttle = cfg.power_frac.clamp(0.0, 1.0);
    let (_, _, _, ind_eff) = pan_properties(cfg.pan);
    match cfg.source {
        HeatSource::Gas => 5_275.0 * 0.42 * throttle,
        HeatSource::ElectricCoil => 2_500.0 * 0.68 * throttle,
        HeatSource::Induction => 3_500.0 * ind_eff * throttle,
    }
}

/// Advance the stovetop conservation model by `dt_s` seconds (substepped internally at `<= 0.1 s`).
pub fn step_stove(state: &mut StoveState, cfg: &StoveConfig, dt_s: f64) {
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return;
    }
    let n_sub = ((dt_s / 0.1).ceil() as usize).clamp(1, 200);
    let h = dt_s / (n_sub as f64);

    let (pan_mass_kg, pan_cp, r_int, _) = pan_properties(cfg.pan);
    let (smoke_c, fat_h_mult) = fat_properties(cfg.fat);
    let c_half = 0.5 * pan_mass_kg * pan_cp;
    let p_in_w = coupled_burner_power_w(cfg);

    // Steak 1D slab geometry: area ~ 0.0135 m^2 (200 g -> 14 mm, 600 g -> 42 mm thick)
    let area_m2 = 0.0135_f64;
    let rho_meat = 1_055.0_f64;
    let cp_meat = 3_480.0_f64;
    let k_meat = 0.46_f64;
    let init_mass_kg = cfg.steak_mass_g.clamp(80.0, 1_200.0) / 1000.0;
    let thickness_m = (init_mass_kg / (rho_meat * area_m2)).max(0.008);
    let dz = thickness_m / (STEAK_SLICES as f64);
    let c_slice = (init_mass_kg / (STEAK_SLICES as f64)) * cp_meat;
    let g_slice = k_meat * area_m2 / dz;
    let h_contact_w_k = 580.0 * fat_h_mult * area_m2;
    let h_top_w_k = 14.0 * area_m2;

    for _ in 0..n_sub {
        // 1. Pan internal conduction + ambient radiative/convective loss
        let q_pan_int = (state.pan_bottom_c - state.pan_surface_c) / r_int;
        let q_pan_amb = 7.2 * (state.pan_surface_c - cfg.ambient_c).max(0.0);

        // 2. Contact heat flux into steak bottom slice (index 0)
        let q_contact = h_contact_w_k * (state.pan_surface_c - state.slice_temps_c[0]);

        // 3. Wine deglaze film boiling quench (`T_boil ~ 92 C` aqueous ethanol, `h_fg ~ 2050 kJ/kg`)
        let mut q_deglaze_w = 0.0_f64;
        if state.deglaze_liquid_g > 1.0e-4 {
            let dt_boil = (state.pan_surface_c - 92.0).max(0.0);
            // Nukiyama nucleate-to-film boiling heat flux capped by remaining wine enthalpy
            let q_raw = 38.0 * dt_boil + 180.0;
            let h_fg_j_g = 2_050.0_f64;
            let max_evap_g = (q_raw * h) / h_fg_j_g;
            let evap_g = max_evap_g.min(state.deglaze_liquid_g);
            state.deglaze_liquid_g = (state.deglaze_liquid_g - evap_g).max(0.0);
            state.vapor_released_g += evap_g;
            q_deglaze_w = (evap_g * h_fg_j_g) / h;
            let fond_gain = (evap_g / 90.0) * (0.25 + 0.75 * state.maillard_progress);
            state.fond_dissolved = (state.fond_dissolved + fond_gain).min(1.0);
        }

        // Update 2-layer pan temperatures
        state.pan_bottom_c += ((p_in_w - q_pan_int) / c_half) * h;
        state.pan_surface_c += ((q_pan_int - q_pan_amb - q_contact - q_deglaze_w) / c_half) * h;
        state.pan_bottom_c = state.pan_bottom_c.clamp(cfg.ambient_c, 420.0);
        state.pan_surface_c = state.pan_surface_c.clamp(cfg.ambient_c, 410.0);

        // 4. 8-slice 1D steak conduction + surface evaporation at slice 0 & slice 7
        let old = state.slice_temps_c;
        let mut next = old;
        let mut evap_rate_g_s = 0.0_f64;
        for i in 0..STEAK_SLICES {
            let mut q_net = 0.0_f64;
            if i == 0 {
                q_net += q_contact;
                // Surface water vaporization above 100 C draws latent heat
                if old[0] > 98.0 {
                    let q_evap = (old[0] - 98.0) * 18.5 * area_m2 * 100.0;
                    q_net -= q_evap;
                    evap_rate_g_s += q_evap / 2_260.0;
                }
            } else {
                q_net += g_slice * (old[i - 1] - old[i]);
            }
            if i + 1 == STEAK_SLICES {
                q_net -= h_top_w_k * (old[i] - cfg.ambient_c);
                if old[i] > 98.0 {
                    let q_evap_top = (old[i] - 98.0) * 4.0 * area_m2 * 100.0;
                    q_net -= q_evap_top;
                    evap_rate_g_s += q_evap_top / 2_260.0;
                }
            } else {
                q_net += g_slice * (old[i + 1] - old[i]);
            }
            next[i] = (old[i] + (q_net / c_slice) * h).clamp(0.0, 320.0);
        }
        state.slice_temps_c = next;

        // Bound moisture loss to realistic 38% maximum dehydration
        let min_mass_g = cfg.steak_mass_g * 0.62;
        state.steak_mass_g = (state.steak_mass_g - evap_rate_g_s * h).max(min_mass_g);

        // 5. Arrhenius Maillard crust kinetics on sear surface (`T_surf >= 110 C`)
        let t_sear = state.slice_temps_c[0];
        if t_sear > 110.0 {
            let tk = t_sear + 273.15;
            let k_rate = 1.9e10 * det_exp(-105_000.0 / (R_GAS_J_MOL_K * tk));
            state.maillard_progress = 1.0 - (1.0 - state.maillard_progress) * det_exp(-k_rate * h);
        }

        state.energy_input_kj += (p_in_w * h) / 1000.0;
        state.time_s += h;
    }

    state.net_power_in_w = p_in_w;
    state.smoking = state.pan_surface_c >= smoke_c;
}
