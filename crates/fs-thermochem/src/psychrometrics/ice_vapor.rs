//! Pure H2O coexistence. R10-06 ice and R6-95(2018) vapor share the
//! IAPWS-95 energy and entropy datum. Neither is shifted to match a fit.
//! See https://iapws.org/technical-guidance/release/IAPWS-95, §5 and Tables 1–2.

use super::{MIN_T_K, PsyError, TRIPLE_POINT_K};
use crate::water::{CRITICAL_DENSITY_KG_M3, CRITICAL_TEMPERATURE_K, ice::IceIhState};
use fs_math::det;
use fs_qty::{Pressure, Temperature};

/// Local pure-phase properties at the ice Ih sublimation pressure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IceVaporEquilibrium {
    /// Saturated vapor pressure [Pa].
    pub pressure_pa: f64,
    /// Vapor density [kg/m³].
    pub vapor_density_kg_m3: f64,
    /// Vapor minus ice specific enthalpy [J/kg].
    pub sublimation_enthalpy_j_kg: f64,
    /// Clapeyron slope dp/dT [Pa/K].
    pub slope_pa_k: f64,
    /// Vapor minus ice specific Gibbs energy [J/kg], a numerical residual.
    pub gibbs_residual_j_kg: f64,
}

/// Solve for the vapor in equilibrium with ice Ih at 173.15–273.16 K.
/// R6-95 §5 discusses extrapolating the dilute gas to the sublimation curve.
/// This is a pure-water boundary, without dry air or an enhancement factor.
pub fn ice_vapor_equilibrium(t_k: f64) -> Result<IceVaporEquilibrium, PsyError> {
    if !t_k.is_finite() {
        return Err(PsyError::NonFinite);
    }
    if !(MIN_T_K..=TRIPLE_POINT_K).contains(&t_k) {
        return Err(PsyError::OutsideDomain);
    }
    let ice_at = |p| {
        IceIhState::at_pressure_temperature(Pressure::new(p), Temperature::new(t_k))
            .map_err(|_| PsyError::OutsideDomain)
    };
    let rt = 461.518_05 * t_k;
    let tau = CRITICAL_TEMPERATURE_K / t_k;
    // Ideal Helmholtz energy excluding ln(delta), and tau times its tau derivative.
    let mut ideal = -8.320_446_483_749_7 + 6.683_210_527_593_2 * tau + 3.006_32 * det::ln(tau);
    let mut ideal_t = 6.683_210_527_593_2 * tau + 3.006_32;
    for (n, gamma) in [
        (0.012_436, 1.287_289_67),
        (0.973_15, 3.537_342_22),
        (1.279_50, 7.740_737_08),
        (0.969_56, 9.244_377_96),
        (0.248_73, 27.507_510_5),
    ] {
        let x = gamma * tau;
        let e = det::exp(-x);
        ideal += n * det::ln(1.0 - e);
        ideal_t += n * x * e / (1.0 - e);
    }

    // Solve g_v/RT = phi + Z = g_i/RT in log density. Start from the
    // ideal gas against zero-pressure ice. The derivative in this variable
    // is nearly one on the dilute branch. Check the actual residual on exit.
    let mut log_delta = ice_at(0.0)?.specific_gibbs_energy().value() / rt - ideal - 1.0;
    for _ in 0..12 {
        let delta = det::exp(log_delta);
        if !(delta > 0.0 && delta < 2e-5) {
            return Err(PsyError::OutsideDomain);
        }
        let rho = delta * CRITICAL_DENSITY_KG_M3;
        let mut residual = 0.0;
        let mut z = 1.0;
        let mut tau_phi_t = ideal_t;
        for (c, d, t, n) in TERMS {
            let damping = if c == 0 { 0.0 } else { det::powi(delta, c) };
            let term = n * det::powi(delta, d) * det::pow(tau, t) * det::exp(-damping);
            residual += term;
            z += term * (f64::from(d) - f64::from(c) * damping);
            tau_phi_t += t * term;
        }
        let pressure_pa = rho * rt * z;
        let ice = ice_at(pressure_pa)?;
        let gap = rt * (log_delta + ideal + residual + z) - ice.specific_gibbs_energy().value();
        if gap.abs() <= 1e-13 * rt {
            let latent = rt * (tau_phi_t + z) - ice.specific_enthalpy().value();
            return Ok(IceVaporEquilibrium {
                pressure_pa,
                vapor_density_kg_m3: rho,
                sublimation_enthalpy_j_kg: latent,
                slope_pa_k: latent / (t_k * (rho.recip() - ice.specific_volume().value())),
                gibbs_residual_j_kg: gap,
            });
        }
        log_delta -= gap / rt;
    }
    Err(PsyError::IceVaporImbalance)
}

// R6-95 Table 2, (c, d, t, n). In this chart tau >= 2.36 and delta < 2e-5.
// Gaussian terms 52–54 have damping below exp(-217) and critical terms
// 55–56 below exp(-1290). Their first derivatives are negligible here.
const TERMS: [(i32, i32, f64, f64); 51] = [
    (0, 1, -0.5, 0.012533547935523),
    (0, 1, 0.875, 7.8957634722828),
    (0, 1, 1.0, -8.7803203303561),
    (0, 2, 0.5, 0.31802509345418),
    (0, 2, 0.75, -0.26145533859358),
    (0, 3, 0.375, -0.0078199751687981),
    (0, 4, 1.0, 0.0088089493102134),
    (1, 1, 4.0, -0.66856572307965),
    (1, 1, 6.0, 0.20433810950965),
    (1, 1, 12.0, -0.000066212605039687),
    (1, 2, 1.0, -0.19232721156002),
    (1, 2, 5.0, -0.25709043003438),
    (1, 3, 4.0, 0.16074868486251),
    (1, 4, 2.0, -0.040092828925807),
    (1, 4, 13.0, 0.39343422603254e-6),
    (1, 5, 9.0, -0.75941377088144e-5),
    (1, 7, 3.0, 0.56250979351888e-3),
    (1, 9, 4.0, -0.15608652257135e-4),
    (1, 10, 11.0, 0.11537996422951e-8),
    (1, 11, 4.0, 0.36582165144204e-6),
    (1, 13, 13.0, -0.13251180074668e-11),
    (1, 15, 1.0, -0.62639586912454e-9),
    (2, 1, 7.0, -0.10793600908932),
    (2, 2, 1.0, 0.017611491008752),
    (2, 2, 9.0, 0.22132295167546),
    (2, 2, 10.0, -0.40247669763528),
    (2, 3, 10.0, 0.58083399985759),
    (2, 4, 3.0, 0.0049969146990806),
    (2, 4, 7.0, -0.031358700712549),
    (2, 4, 10.0, -0.74315929710341),
    (2, 5, 10.0, 0.47807329915480),
    (2, 6, 6.0, 0.020527940895948),
    (2, 6, 10.0, -0.13636435110343),
    (2, 7, 10.0, 0.014180634400617),
    (2, 9, 1.0, 0.0083326504880713),
    (2, 9, 2.0, -0.029052336009585),
    (2, 9, 3.0, 0.038615085574206),
    (2, 9, 4.0, -0.020393486513704),
    (2, 9, 8.0, -0.0016554050063734),
    (2, 10, 6.0, 0.0019955571979541),
    (2, 10, 9.0, 0.00015870308324157),
    (2, 12, 8.0, -0.000016388568342530),
    (3, 3, 16.0, 0.043613615723811),
    (3, 4, 22.0, 0.034994005463765),
    (3, 4, 23.0, -0.076788197844621),
    (3, 5, 23.0, 0.022446277332006),
    (4, 14, 10.0, -0.000062689710414685),
    (6, 3, 50.0, -0.55711118565645e-9),
    (6, 6, 44.0, -0.19905718354408),
    (6, 6, 46.0, 0.31777497330738),
    (6, 6, 50.0, -0.11841182425981),
];
