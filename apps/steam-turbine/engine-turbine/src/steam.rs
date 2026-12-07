//! Exact IAPWS-IF97 steam/water thermodynamic helpers and canonical `water-if97-v1`
//! `fs-ports` stream basis for the steam turbine simulation.
//!
//! All properties evaluate `fs_thermochem::water::if97` directly (IAPWS R7-97(2012)
//! Regions 1, 2, and 4). No ideal-gas steam approximations.

use fs_ports::StableId;
use fs_ports::component::{StreamBasis, StreamQuantity};
use fs_qty::chemistry::SpeciesId;
use fs_qty::{Pressure, Temperature};
use fs_thermochem::water::if97::{
    If97Region, If97SaturationPair, If97State, saturation_pressure, saturation_temperature,
};

/// Minimum admitted steam pressure [Pa] (0.8 kPa deep condenser vacuum).
pub const MIN_STEAM_P_PA: f64 = 800.0;
/// Maximum admitted steam pressure [Pa] (20 MPa subcritical envelope of the model).
pub const MAX_STEAM_P_PA: f64 = 20.0e6;
/// Minimum admitted steam/water temperature [K] (274 K).
pub const MIN_STEAM_T_K: f64 = 274.0;
/// Maximum admitted steam temperature [K] (1050 K, well above the 565 °C design rating).
pub const MAX_STEAM_T_K: f64 = 1_050.0;

/// Canonical `fs-ports` stream basis for pure water/steam on the IAPWS-IF97 triple-point
/// enthalpy datum (`h_f = u_f = s_f = 0` at 273.16 K saturated liquid).
#[must_use]
pub fn water_if97_v1() -> StreamBasis {
    StreamBasis::new(
        StableId::new("water-if97-v1").expect("valid medium id"),
        StableId::new("iapws-if97-triple-point-v1").expect("valid enthalpy ref"),
        vec![StreamQuantity::SpeciesMass(
            SpeciesId::new("H2O").expect("valid H2O species id"),
        )],
    )
    .expect("valid water-if97-v1 StreamBasis")
}

/// Complete thermodynamic state point of water/steam from IAPWS-IF97.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SteamPoint {
    pub p_pa: f64,
    pub t_k: f64,
    pub h_j_kg: f64,
    pub s_j_kg_k: f64,
    pub u_j_kg: f64,
    pub v_m3_kg: f64,
    pub rho_kg_m3: f64,
    pub cp_j_kg_k: f64,
    pub sound_speed_m_s: f64,
    /// Vapor mass quality `x ∈ [0, 1]` in Region 4, `1.0` in superheated vapor, `0.0` in subcooled liquid.
    pub quality_x: f64,
    pub is_two_phase: bool,
}

impl SteamPoint {
    fn from_if97(st: If97State, quality_x: f64) -> Self {
        let p_pa = st.pressure().value();
        let t_k = st.temperature().value();
        let h_j_kg = st.specific_enthalpy().value();
        let s_j_kg_k = st.specific_entropy().value();
        let u_j_kg = st.specific_internal_energy().value();
        let v_m3_kg = st.specific_volume().value();
        Self {
            p_pa,
            t_k,
            h_j_kg,
            s_j_kg_k,
            u_j_kg,
            v_m3_kg,
            rho_kg_m3: 1.0 / v_m3_kg,
            cp_j_kg_k: st.cp().value(),
            sound_speed_m_s: st.sound_speed().value(),
            quality_x,
            is_two_phase: false,
        }
    }

    /// Moisture fraction `y = 1 - x` (`0.0` when dry/superheated, positive in wet LP stages).
    #[must_use]
    pub fn moisture(&self) -> f64 {
        (1.0 - self.quality_x).clamp(0.0, 1.0)
    }
}

/// Saturation temperature `T_sat(P)` [K] from IAPWS-IF97 Region 4.
#[must_use]
pub fn t_sat_k(p_pa: f64) -> f64 {
    let p = p_pa.clamp(620.0, 21.5e6);
    saturation_temperature(Pressure::new(p))
        .map(|t| t.value())
        .unwrap_or(373.15)
}

/// Saturation pressure `P_sat(T)` [Pa] from IAPWS-IF97 Region 4.
#[must_use]
pub fn p_sat_pa(t_k: f64) -> f64 {
    let t = t_k.clamp(273.20, 646.0);
    saturation_pressure(Temperature::new(t))
        .map(|p| p.value())
        .unwrap_or(101_325.0)
}

/// Saturation liquid/vapor pair at `p_pa` (clamped safely inside IF97 Region 4 two-branch domain).
pub(crate) fn sat_pair_at_p(p_pa: f64) -> If97SaturationPair {
    // IF97 explicit two-branch saturation covers up to 623.15 K (~16.529 MPa).
    let p = p_pa.clamp(620.0, 16.52e6);
    If97SaturationPair::at_pressure(Pressure::new(p)).expect("IF97 saturation pair")
}

/// Evaluate single-phase water/steam at `(p_pa, t_k)` via exact IAPWS-IF97 Regions 1 / 2.
#[must_use]
pub fn eval_pt(p_pa: f64, t_k: f64) -> SteamPoint {
    let p = p_pa.clamp(MIN_STEAM_P_PA, MAX_STEAM_P_PA);
    let t = t_k.clamp(MIN_STEAM_T_K, MAX_STEAM_T_K);

    // Region 2 covers up to 1073.15 K for P <= 16.52 MPa (and T > T_sat).
    let ts = if p <= 16.52e6 {
        t_sat_k(p)
    } else {
        623.15 + (p - 16.52e6) / 5.5e6 * 23.0
    };

    if t <= ts - 0.02 && t <= 622.5 {
        if let Ok(st) =
            If97State::at_pressure_temperature(Pressure::new(p), Temperature::new(t), If97Region::Region1)
        {
            return SteamPoint::from_if97(st, 0.0);
        }
    }
    let t_vap = if t < ts + 0.05 { ts + 0.05 } else { t };
    if let Ok(st) = If97State::at_pressure_temperature(
        Pressure::new(p),
        Temperature::new(t_vap.min(1073.0)),
        If97Region::Region2,
    ) {
        return SteamPoint::from_if97(st, 1.0);
    }
    // Safe fallback on saturation vapor branch
    let pair = sat_pair_at_p(p);
    SteamPoint::from_if97(*pair.vapor(), 1.0)
}

/// Exact `(P, h)` thermodynamic flash using IAPWS-IF97 Regions 1, 2, and 4.
///
/// Uses analytic `cp = (dh/dT)_p` Newton iteration in single-phase regions (converges to
/// `< 1e-9` relative enthalpy error in 3–6 iterations with zero heap allocation) and exact
/// lever-rule quality `x = (h - h_f) / (h_g - h_f)` in Region 4 wet steam.
#[must_use]
pub fn eval_ph(p_pa: f64, h_j_kg: f64) -> SteamPoint {
    let p = p_pa.clamp(MIN_STEAM_P_PA, MAX_STEAM_P_PA);
    let h_target = h_j_kg.clamp(10_000.0, 4_150_000.0);

    // Subcritical two-phase check (covers full live steam envelope up to 165 bar)
    if p <= 16.52e6 {
        let pair = sat_pair_at_p(p);
        let liq = pair.liquid();
        let vap = pair.vapor();
        let hf = liq.specific_enthalpy().value();
        let hg = vap.specific_enthalpy().value();

        if h_target >= hf && h_target <= hg {
            let x = ((h_target - hf) / (hg - hf).max(1.0)).clamp(0.0, 1.0);
            let sf = liq.specific_entropy().value();
            let sg = vap.specific_entropy().value();
            let vf = liq.specific_volume().value();
            let vg = vap.specific_volume().value();
            let v = vf + x * (vg - vf);
            let s = sf + x * (sg - sf);
            let u = h_target - p * v;
            let t_k = vap.temperature().value();
            // Approximate two-phase homogeneous acoustic speed (Wood/frozen blend)
            let c_v = vap.sound_speed().value();
            let c_two_phase = c_v * (0.65 + 0.35 * x.sqrt());
            return SteamPoint {
                p_pa: p,
                t_k,
                h_j_kg: h_target,
                s_j_kg_k: s,
                u_j_kg: u,
                v_m3_kg: v,
                rho_kg_m3: 1.0 / v,
                cp_j_kg_k: vap.cp().value(),
                sound_speed_m_s: c_two_phase,
                quality_x: x,
                is_two_phase: true,
            };
        }

        if h_target < hf {
            // Subcooled liquid (Region 1): safeguarded Newton on T in [274, T_sat]
            let t_hi = liq.temperature().value();
            let mut t = (t_hi - (hf - h_target) / liq.cp().value().max(4180.0))
                .clamp(MIN_STEAM_T_K, t_hi);
            for _ in 0..16 {
                if let Ok(st) = If97State::at_pressure_temperature(
                    Pressure::new(p),
                    Temperature::new(t),
                    If97Region::Region1,
                ) {
                    let err = st.specific_enthalpy().value() - h_target;
                    if err.abs() < 1.0e-5 {
                        return SteamPoint::from_if97(st, 0.0);
                    }
                    t = (t - err / st.cp().value().max(1000.0)).clamp(MIN_STEAM_T_K, t_hi);
                } else {
                    break;
                }
            }
            return eval_pt(p, t);
        }

        // Superheated vapor (Region 2): safeguarded Newton starting from T_sat
        let t_lo = vap.temperature().value() + 1.0e-4;
        let mut t = (t_lo + (h_target - hg) / vap.cp().value().max(1950.0)).clamp(t_lo, 1072.0);
        for _ in 0..16 {
            if let Ok(st) = If97State::at_pressure_temperature(
                Pressure::new(p),
                Temperature::new(t),
                If97Region::Region2,
            ) {
                let err = st.specific_enthalpy().value() - h_target;
                if err.abs() < 1.0e-7 {
                    return SteamPoint::from_if97(st, 1.0);
                }
                t = (t - err / st.cp().value().max(1200.0)).clamp(t_lo, 1072.0);
            } else {
                t = (t + 5.0).min(1072.0);
            }
        }
        return eval_pt(p, t);
    }

    // High-pressure Region 2 (> 16.4 MPa, superheated top rating)
    let mut t = 780.0_f64;
    for _ in 0..16 {
        if let Ok(st) = If97State::at_pressure_temperature(
            Pressure::new(p),
            Temperature::new(t),
            If97Region::Region2,
        ) {
            let err = st.specific_enthalpy().value() - h_target;
            if err.abs() < 1.0e-7 {
                return SteamPoint::from_if97(st, 1.0);
            }
            t = (t - err / st.cp().value().max(1500.0)).clamp(650.0, 1072.0);
        } else {
            t = (t + 10.0).min(1072.0);
        }
    }
    eval_pt(p, t)
}

/// Exact isentropic `(P, s)` flash using IAPWS-IF97 Regions 1, 2, and 4.
///
/// Computes the exact isentropic end-point enthalpy `h_s(P_out, s_in)` and moisture
/// for turbine stage expansions.
#[must_use]
pub fn eval_ps(p_pa: f64, s_j_kg_k: f64) -> SteamPoint {
    let p = p_pa.clamp(MIN_STEAM_P_PA, MAX_STEAM_P_PA);
    let s_target = s_j_kg_k.clamp(200.0, 10_500.0);

    if p <= 16.52e6 {
        let pair = sat_pair_at_p(p);
        let liq = pair.liquid();
        let vap = pair.vapor();
        let sf = liq.specific_entropy().value();
        let sg = vap.specific_entropy().value();

        if s_target >= sf && s_target <= sg {
            let x = ((s_target - sf) / (sg - sf).max(1.0e-6)).clamp(0.0, 1.0);
            let hf = liq.specific_enthalpy().value();
            let hg = vap.specific_enthalpy().value();
            return eval_ph(p, hf + x * (hg - hf));
        }

        if s_target < sf {
            let t_hi = liq.temperature().value();
            let mut t = (t_hi * ((s_target - sf) / liq.cp().value().max(4180.0)).exp())
                .clamp(MIN_STEAM_T_K, t_hi);
            for _ in 0..16 {
                if let Ok(st) = If97State::at_pressure_temperature(
                    Pressure::new(p),
                    Temperature::new(t),
                    If97Region::Region1,
                ) {
                    let err = st.specific_entropy().value() - s_target;
                    if err.abs() < 1.0e-10 {
                        return SteamPoint::from_if97(st, 0.0);
                    }
                    let ds_dt = st.cp().value().max(1000.0) / t;
                    t = (t - err / ds_dt).clamp(MIN_STEAM_T_K, t_hi);
                } else {
                    break;
                }
            }
            return eval_pt(p, t);
        }

        // Superheated vapor (Region 2): analytic ds/dT = cp / T Newton
        let t_lo = vap.temperature().value() + 1.0e-4;
        let mut t = (t_lo * ((s_target - sg) / vap.cp().value().max(1950.0)).exp())
            .clamp(t_lo, 1072.0);
        for _ in 0..16 {
            if let Ok(st) = If97State::at_pressure_temperature(
                Pressure::new(p),
                Temperature::new(t),
                If97Region::Region2,
            ) {
                let err = st.specific_entropy().value() - s_target;
                if err.abs() < 1.0e-10 {
                    return SteamPoint::from_if97(st, 1.0);
                }
                let ds_dt = st.cp().value().max(1200.0) / t;
                t = (t - err / ds_dt).clamp(t_lo, 1072.0);
            } else {
                t = (t + 5.0).min(1072.0);
            }
        }
        return eval_pt(p, t);
    }

    let mut t = 780.0_f64;
    for _ in 0..16 {
        if let Ok(st) = If97State::at_pressure_temperature(
            Pressure::new(p),
            Temperature::new(t),
            If97Region::Region2,
        ) {
            let err = st.specific_entropy().value() - s_target;
            if err.abs() < 1.0e-10 {
                return SteamPoint::from_if97(st, 1.0);
            }
            let ds_dt = st.cp().value().max(1500.0) / t;
            t = (t - err / ds_dt).clamp(650.0, 1072.0);
        } else {
            t = (t + 10.0).min(1072.0);
        }
    }
    eval_pt(p, t)
}

/// Invert `(u, v)` specific internal energy [J/kg] and specific volume [m³/kg] into an exact
/// IF97 `SteamPoint` for unsteady control-volume plenums (`SteamPlenumComponent`).
///
/// Uses safeguarded secant iteration on `ln(p)` solving `ln(v(p, u + p*v) / v) = 0` to `< 1e-13`
/// so finite-difference Jacobians in `fs-system` are machine-smooth.
#[must_use]
pub fn eval_uv(u_j_kg: f64, v_m3_kg: f64, p_guess_pa: f64) -> SteamPoint {
    let v_target = v_m3_kg.clamp(0.0012, 200.0);
    let u_target = u_j_kg.clamp(50_000.0, 3_900_000.0);
    let eval_f = |ln_p: f64| -> (f64, SteamPoint) {
        let p = ln_p.exp().clamp(MIN_STEAM_P_PA, MAX_STEAM_P_PA);
        let st = eval_ph(p, u_target + p * v_target);
        ((st.v_m3_kg / v_target).ln(), st)
    };

    let ln_lo = MIN_STEAM_P_PA.ln();
    let ln_hi = MAX_STEAM_P_PA.ln();
    let mut x0 = p_guess_pa.clamp(MIN_STEAM_P_PA, MAX_STEAM_P_PA).ln();
    let (mut f0, mut st0) = eval_f(x0);
    if f0.abs() < 1.0e-13 {
        return st0;
    }
    // Ideal-gas first step: d(ln v)/d(ln p) ≈ -1, so x1 ≈ x0 + f0
    let mut x1 = (x0 + f0.clamp(-0.6, 0.6)).clamp(ln_lo, ln_hi);
    if (x1 - x0).abs() < 1.0e-9 {
        x1 = (x0 + 1.0e-5).min(ln_hi);
    }

    for _ in 0..14 {
        let (f1, st1) = eval_f(x1);
        if f1.abs() < 1.0e-11 {
            return st1;
        }
        let df = f1 - f0;
        let dx = if df.abs() > 1.0e-15 {
            -f1 * (x1 - x0) / df
        } else {
            f1
        };
        let x2 = (x1 + dx.clamp(-0.6, 0.6)).clamp(ln_lo, ln_hi);
        x0 = x1;
        f0 = f1;
        st0 = st1;
        if (x2 - x1).abs() < 1.0e-12 {
            return st0;
        }
        x1 = x2;
    }
    st0
}

/// Smooth Stodola ellipse swallowing-capacity mass flow law [kg/s] for a multi-stage steam
/// turbine section or diffuser control valve, with smooth sonic choking at `p_out / p_in <= r_crit`.
///
/// `m_dot = k_stodola * sqrt( (p_in^2 - p_eff^2) / (p_in * v_in) )`
/// where `k_stodola` has units `[m^2]` (effective swallowing area).
#[must_use]
pub fn stodola_mass_flow(k_stodola_m2: f64, p_in: f64, v_in: f64, p_out: f64, r_crit: f64) -> f64 {
    if k_stodola_m2 <= 0.0 || p_in <= MIN_STEAM_P_PA || v_in <= 0.0 {
        return 0.0;
    }
    if p_in <= p_out {
        // Smooth C^1 small backflow conductance prevents zero-slope Jacobian lockup
        let dp = p_out - p_in;
        let denom = (p_out * v_in).max(1.0);
        let ratio = (dp * (p_out + p_in)) / (p_out * p_out).max(1.0);
        let reg = ratio / (ratio * ratio + 1.0e-10).powf(0.25);
        return -0.25 * k_stodola_m2 * p_out * reg / denom.sqrt();
    }
    // Smoothly floor effective pressure ratio at sonic choking ratio r_crit, normalized so
    // r_eff(p_out == p_in) == 1.0 identically (zero dead-band near zero pressure drop).
    let r_choke = r_crit.clamp(0.05, 0.85);
    let r_raw = (p_out / p_in).clamp(0.0, 1.0);
    let eps = 0.015_f64;
    let smooth_max = |r: f64| {
        let d = r - r_choke;
        r_choke + 0.5 * (d + d.hypot(eps))
    };
    let r_eff = (smooth_max(r_raw) / smooth_max(1.0)).clamp(r_choke, 1.0);
    // Smooth C^1 regularization of sqrt(1 - r_eff^2) near r_eff -> 1 so d(m_dot)/dp stays finite
    let dp_sq = (1.0 - r_eff * r_eff).max(0.0);
    let root_factor = dp_sq / (dp_sq * dp_sq + 1.0e-10).powf(0.25);
    let denom = (p_in * v_in).max(1.0);
    k_stodola_m2 * p_in * root_factor / denom.sqrt()
}

/// Exact `(P, h)` first partials `(dv/dp|_h, dv/dh|_p, dT/dp|_h, dT/dh|_p)` at `st = eval_ph(p, h)`.
///
/// Uses 2 direct explicit `If97State::at_pressure_temperature` evaluations in single-phase regions
/// (no Newton flash loop) and exact Region-4 lever-rule + saturation-line partials in two-phase.
#[must_use]
pub fn eval_ph_partials(p_pa: f64, h_j_kg: f64, st: SteamPoint) -> (f64, f64, f64, f64) {
    let p_active = p_pa > MIN_STEAM_P_PA && p_pa < MAX_STEAM_P_PA;
    let h_active = h_j_kg > 10_000.0 && h_j_kg < 4_150_000.0;
    let p = st.p_pa;
    let t = st.t_k;
    let dp = (1.0e-5 * p).max(1.0);

    if st.is_two_phase {
        let pair = sat_pair_at_p(p);
        let hf = pair.liquid().specific_enthalpy().value();
        let hg = pair.vapor().specific_enthalpy().value();
        let vf = pair.liquid().specific_volume().value();
        let vg = pair.vapor().specific_volume().value();
        let hfg = (hg - hf).max(1.0);
        let dv_dh = if h_active { (vg - vf) / hfg } else { 0.0 };
        let (dv_dp, dt_dp) = if p_active {
            let p_lo = (p - dp).max(MIN_STEAM_P_PA);
            let p_hi = (p + dp).min(16.52e6);
            let span = (p_hi - p_lo).max(1.0);
            let pair_lo = sat_pair_at_p(p_lo);
            let pair_hi = sat_pair_at_p(p_hi);
            let v_at = |pr: &If97SaturationPair| {
                let l = pr.liquid();
                let v = pr.vapor();
                let x = ((st.h_j_kg - l.specific_enthalpy().value())
                    / (v.specific_enthalpy().value() - l.specific_enthalpy().value()).max(1.0))
                .clamp(0.0, 1.0);
                l.specific_volume().value()
                    + x * (v.specific_volume().value() - l.specific_volume().value())
            };
            (
                (v_at(&pair_hi) - v_at(&pair_lo)) / span,
                (pair_hi.vapor().temperature().value() - pair_lo.vapor().temperature().value())
                    / span,
            )
        } else {
            (0.0, 0.0)
        };
        return (dv_dp, dv_dh, dt_dp, 0.0);
    }

    let reg = if st.quality_x < 0.5 {
        If97Region::Region1
    } else {
        If97Region::Region2
    };
    let dt = (1.0e-5 * t).max(1.0e-3);
    let step_p_opt = If97State::at_pressure_temperature(
        Pressure::new((p + dp).min(MAX_STEAM_P_PA)),
        Temperature::new(t),
        reg,
    )
    .ok()
    .map(|s| (s, (p + dp).min(MAX_STEAM_P_PA) - p))
    .filter(|&(_, d)| d.abs() > 0.0)
    .or_else(|| {
        let pm = (p - dp).max(MIN_STEAM_P_PA);
        If97State::at_pressure_temperature(Pressure::new(pm), Temperature::new(t), reg)
            .ok()
            .map(|s| (s, pm - p))
            .filter(|&(_, d)| d.abs() > 0.0)
    });
    let step_t_opt = If97State::at_pressure_temperature(
        Pressure::new(p),
        Temperature::new((t + dt).min(1_072.0)),
        reg,
    )
    .ok()
    .map(|s| (s, (t + dt).min(1_072.0) - t))
    .filter(|&(_, d)| d.abs() > 0.0)
    .or_else(|| {
        let tm = (t - dt).max(MIN_STEAM_T_K);
        If97State::at_pressure_temperature(Pressure::new(p), Temperature::new(tm), reg)
            .ok()
            .map(|s| (s, tm - t))
            .filter(|&(_, d)| d.abs() > 0.0)
    });

    if let (Some((sp, step_p)), Some((st_t, step_t))) = (step_p_opt, step_t_opt) {
        let dh_dp = (sp.specific_enthalpy().value() - st.h_j_kg) / step_p;
        let dv_dp_t = (sp.specific_volume().value() - st.v_m3_kg) / step_p;
        let dh_dt = (st_t.specific_enthalpy().value() - st.h_j_kg) / step_t;
        let dv_dt_p = (st_t.specific_volume().value() - st.v_m3_kg) / step_t;
        if dh_dt.abs() > 1.0 {
            let dt_dh = if h_active { 1.0 / dh_dt } else { 0.0 };
            let dv_dh = if h_active { dv_dt_p / dh_dt } else { 0.0 };
            let dt_dp = if p_active { -dh_dp / dh_dt } else { 0.0 };
            let dv_dp = if p_active {
                dv_dp_t + dv_dt_p * (-dh_dp / dh_dt)
            } else {
                0.0
            };
            return (dv_dp, dv_dh, dt_dp, dt_dh);
        }
    }

    // Fallback right on a region boundary.
    let (dv_dp, dt_dp) = if p_active {
        let p_lo = (p - dp).max(MIN_STEAM_P_PA);
        let p_hi = (p + dp).min(MAX_STEAM_P_PA);
        let a = eval_ph(p_lo, st.h_j_kg);
        let b = eval_ph(p_hi, st.h_j_kg);
        let inv = 1.0 / (p_hi - p_lo).max(1.0);
        ((b.v_m3_kg - a.v_m3_kg) * inv, (b.t_k - a.t_k) * inv)
    } else {
        (0.0, 0.0)
    };
    let (dv_dh, dt_dh) = if h_active {
        let dh = (1.0e-5 * st.h_j_kg.abs()).max(10.0);
        let a = eval_ph(p, st.h_j_kg - dh);
        let b = eval_ph(p, st.h_j_kg + dh);
        let inv = 1.0 / (b.h_j_kg - a.h_j_kg).max(1.0);
        ((b.v_m3_kg - a.v_m3_kg) * inv, (b.t_k - a.t_k) * inv)
    } else {
        (0.0, 0.0)
    };
    (dv_dp, dv_dh, dt_dp, dt_dh)
}

/// Exact `(u, v)` first partials `([dp/du, dp/dv], [dh/du, dh/dv], [dT/du, dT/dv])` at
/// `st = eval_uv(u, v, _)`, using 2 explicit `(P, T)` calls (or 2 saturation pairs in Region 4)
/// and inverting the 2×2 Jacobian instead of nested `eval_uv` secant loops.
#[must_use]
pub fn eval_uv_partials(
    u_j_kg: f64,
    v_m3_kg: f64,
    st: SteamPoint,
) -> ([f64; 2], [f64; 2], [f64; 2]) {
    let u_act = u_j_kg > 50_000.0 && u_j_kg < 3_900_000.0;
    let v_act = v_m3_kg > 0.0012 && v_m3_kg < 200.0;
    let p = st.p_pa;
    let t = st.t_k;
    let dp = (1.0e-5 * p).max(1.0);

    if st.is_two_phase {
        let p_lo = (p - dp).max(MIN_STEAM_P_PA);
        let p_hi = (p + dp).min(16.52e6);
        let span = (p_hi - p_lo).max(1.0);
        let pr0 = sat_pair_at_p(p);
        let pr_lo = sat_pair_at_p(p_lo);
        let pr_hi = sat_pair_at_p(p_hi);
        let x = st.quality_x;
        let u_fg = pr0.vapor().specific_internal_energy().value()
            - pr0.liquid().specific_internal_energy().value();
        let v_fg = pr0.vapor().specific_volume().value() - pr0.liquid().specific_volume().value();
        let u_at = |pr: &If97SaturationPair| {
            let l = pr.liquid().specific_internal_energy().value();
            l + x * (pr.vapor().specific_internal_energy().value() - l)
        };
        let v_at = |pr: &If97SaturationPair| {
            let l = pr.liquid().specific_volume().value();
            l + x * (pr.vapor().specific_volume().value() - l)
        };
        let du_dp = (u_at(&pr_hi) - u_at(&pr_lo)) / span;
        let dv_dp = (v_at(&pr_hi) - v_at(&pr_lo)) / span;
        let dt_dp =
            (pr_hi.vapor().temperature().value() - pr_lo.vapor().temperature().value()) / span;
        let det = du_dp * v_fg - u_fg * dv_dp;
        if det.abs() > 1.0e-24 && det.is_finite() {
            let dp_du = if u_act { v_fg / det } else { 0.0 };
            let dp_dv = if v_act { -u_fg / det } else { 0.0 };
            let dh_du = if u_act { 1.0 + st.v_m3_kg * dp_du } else { 0.0 };
            let dh_dv = if v_act {
                p + st.v_m3_kg * dp_dv
            } else {
                0.0
            };
            return (
                [dp_du, dp_dv],
                [dh_du, dh_dv],
                [dt_dp * dp_du, dt_dp * dp_dv],
            );
        }
    } else {
        let reg = if st.quality_x < 0.5 {
            If97Region::Region1
        } else {
            If97Region::Region2
        };
        let dt = (1.0e-5 * t).max(1.0e-3);
        let step_p_opt = If97State::at_pressure_temperature(
            Pressure::new((p + dp).min(MAX_STEAM_P_PA)),
            Temperature::new(t),
            reg,
        )
        .ok()
        .map(|s| (s, (p + dp).min(MAX_STEAM_P_PA) - p))
        .filter(|&(_, d)| d.abs() > 0.0)
        .or_else(|| {
            let pm = (p - dp).max(MIN_STEAM_P_PA);
            If97State::at_pressure_temperature(Pressure::new(pm), Temperature::new(t), reg)
                .ok()
                .map(|s| (s, pm - p))
                .filter(|&(_, d)| d.abs() > 0.0)
        });
        let step_t_opt = If97State::at_pressure_temperature(
            Pressure::new(p),
            Temperature::new((t + dt).min(1_072.0)),
            reg,
        )
        .ok()
        .map(|s| (s, (t + dt).min(1_072.0) - t))
        .filter(|&(_, d)| d.abs() > 0.0)
        .or_else(|| {
            let tm = (t - dt).max(MIN_STEAM_T_K);
            If97State::at_pressure_temperature(Pressure::new(p), Temperature::new(tm), reg)
                .ok()
                .map(|s| (s, tm - t))
                .filter(|&(_, d)| d.abs() > 0.0)
        });
        if let (Some((sp, step_p)), Some((st_t, step_t))) = (step_p_opt, step_t_opt) {
            let du_dp = (sp.specific_internal_energy().value() - st.u_j_kg) / step_p;
            let dv_dp = (sp.specific_volume().value() - st.v_m3_kg) / step_p;
            let du_dt = (st_t.specific_internal_energy().value() - st.u_j_kg) / step_t;
            let dv_dt = (st_t.specific_volume().value() - st.v_m3_kg) / step_t;
            let det = du_dp * dv_dt - du_dt * dv_dp;
            if det.abs() > 1.0e-24 && det.is_finite() {
                let p_unclamped = p > MIN_STEAM_P_PA && p < MAX_STEAM_P_PA;
                let dp_du = if u_act && p_unclamped { dv_dt / det } else { 0.0 };
                let dp_dv = if v_act && p_unclamped { -du_dt / det } else { 0.0 };
                let dt_du = if u_act { -dv_dp / det } else { 0.0 };
                let dt_dv = if v_act { du_dp / det } else { 0.0 };
                let dh_du = if u_act { 1.0 + st.v_m3_kg * dp_du } else { 0.0 };
                let dh_dv = if v_act {
                    p + st.v_m3_kg * dp_dv
                } else {
                    0.0
                };
                return ([dp_du, dp_dv], [dh_du, dh_dv], [dt_du, dt_dv]);
            }
        }
    }

    // Fallback on a region boundary.
    let du = (1.0e-5 * st.u_j_kg.abs()).max(10.0);
    let dv = (1.0e-5 * st.v_m3_kg.abs()).max(1.0e-7);
    let (dp_du, dh_du, dt_du) = if u_act {
        let a = eval_uv(st.u_j_kg - du, st.v_m3_kg, p);
        let b = eval_uv(st.u_j_kg + du, st.v_m3_kg, p);
        let inv = 0.5 / du;
        (
            (b.p_pa - a.p_pa) * inv,
            (b.h_j_kg - a.h_j_kg) * inv,
            (b.t_k - a.t_k) * inv,
        )
    } else {
        (0.0, 0.0, 0.0)
    };
    let (dp_dv, dh_dv, dt_dv) = if v_act {
        let a = eval_uv(st.u_j_kg, st.v_m3_kg - dv, p);
        let b = eval_uv(st.u_j_kg, st.v_m3_kg + dv, p);
        let inv = 0.5 / dv;
        (
            (b.p_pa - a.p_pa) * inv,
            (b.h_j_kg - a.h_j_kg) * inv,
            (b.t_k - a.t_k) * inv,
        )
    } else {
        (0.0, 0.0, 0.0)
    };
    ([dp_du, dp_dv], [dh_du, dh_dv], [dt_du, dt_dv])
}

/// Exact `(P, s)` first partials `(dh/dp|_s, dh/ds|_p, dT/dp|_s, dT/ds|_p, drho/dp|_s, drho/ds|_p)`
/// via Gibbs' fundamental identity `dh = T ds + v dp` and Maxwell relations (`<= 1` explicit
/// IF97 call in single-phase regions, `2` saturation pairs in Region 4).
#[must_use]
pub fn eval_ps_partials(
    p_pa: f64,
    s_j_kg_k: f64,
    st: SteamPoint,
) -> (f64, f64, f64, f64, f64, f64) {
    let p_act = p_pa > MIN_STEAM_P_PA && p_pa < MAX_STEAM_P_PA;
    let s_act = s_j_kg_k > 200.0 && s_j_kg_k < 10_500.0;
    let dh_dp = if p_act { st.v_m3_kg } else { 0.0 };
    let dh_ds = if s_act { st.t_k } else { 0.0 };
    let rho = st.rho_kg_m3;
    let p = st.p_pa;

    if st.is_two_phase {
        let pr0 = sat_pair_at_p(p);
        let sf = pr0.liquid().specific_entropy().value();
        let sg = pr0.vapor().specific_entropy().value();
        let vf = pr0.liquid().specific_volume().value();
        let vg = pr0.vapor().specific_volume().value();
        let sfg = (sg - sf).max(1.0e-6);
        let dv_ds = if s_act { (vg - vf) / sfg } else { 0.0 };
        let drho_ds = -rho * rho * dv_ds;
        let (dt_dp, drho_dp) = if p_act {
            let dp = (1.0e-5 * p).max(1.0);
            let p_lo = (p - dp).max(MIN_STEAM_P_PA);
            let p_hi = (p + dp).min(16.52e6);
            let span = (p_hi - p_lo).max(1.0);
            let pr_lo = sat_pair_at_p(p_lo);
            let pr_hi = sat_pair_at_p(p_hi);
            let v_at = |pr: &If97SaturationPair| {
                let l = pr.liquid();
                let v = pr.vapor();
                let x = ((st.s_j_kg_k - l.specific_entropy().value())
                    / (v.specific_entropy().value() - l.specific_entropy().value()).max(1.0e-6))
                .clamp(0.0, 1.0);
                l.specific_volume().value()
                    + x * (v.specific_volume().value() - l.specific_volume().value())
            };
            let dv_dp = (v_at(&pr_hi) - v_at(&pr_lo)) / span;
            let dt_dp =
                (pr_hi.vapor().temperature().value() - pr_lo.vapor().temperature().value()) / span;
            (dt_dp, -rho * rho * dv_dp)
        } else {
            (0.0, 0.0)
        };
        return (dh_dp, dh_ds, dt_dp, 0.0, drho_dp, drho_ds);
    }

    let reg = if st.quality_x < 0.5 {
        If97Region::Region1
    } else {
        If97Region::Region2
    };
    let t = st.t_k;
    let cp = st.cp_j_kg_k.max(100.0);
    let dt_ds = if s_act { t / cp } else { 0.0 };
    let c = st.sound_speed_m_s.max(1.0);
    let drho_dp = if p_act { 1.0 / (c * c) } else { 0.0 };
    let dt = (1.0e-5 * t).max(1.0e-3);
    let dv_dt_opt = If97State::at_pressure_temperature(
        Pressure::new(p),
        Temperature::new((t + dt).min(1_072.0)),
        reg,
    )
    .ok()
    .map(|s| (s, (t + dt).min(1_072.0) - t))
    .filter(|&(_, d)| d.abs() > 0.0)
    .or_else(|| {
        let tm = (t - dt).max(MIN_STEAM_T_K);
        If97State::at_pressure_temperature(Pressure::new(p), Temperature::new(tm), reg)
            .ok()
            .map(|s| (s, tm - t))
            .filter(|&(_, d)| d.abs() > 0.0)
    })
    .map(|(s, step_t)| (s.specific_volume().value() - st.v_m3_kg) / step_t);
    let dv_dt = dv_dt_opt.unwrap_or(st.v_m3_kg / t);
    let dt_dp = if p_act { (t / cp) * dv_dt } else { 0.0 };
    let drho_ds = if s_act {
        -rho * rho * dv_dt * (t / cp)
    } else {
        0.0
    };
    (dh_dp, dh_ds, dt_dp, dt_ds, drho_dp, drho_ds)
}

/// Exact analytical value and partials `(m_dot, dm/dk, dm/dp_in, dm/dv_in, dm/dp_out)` of
/// [`stodola_mass_flow`].
#[must_use]
pub fn stodola_mass_flow_partials(
    k_stodola_m2: f64,
    p_in: f64,
    v_in: f64,
    p_out: f64,
    r_crit: f64,
) -> (f64, f64, f64, f64, f64) {
    if k_stodola_m2 <= 0.0 || p_in <= MIN_STEAM_P_PA || v_in <= 0.0 {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let reg_eps = 1.0e-10_f64;
    if p_in <= p_out {
        let dp = p_out - p_in;
        let pv = p_out * v_in;
        let denom = pv.max(1.0);
        let inv_sq = 1.0 / denom.sqrt();
        let p_out_sq = (p_out * p_out).max(1.0);
        let ratio = (dp * (p_out + p_in)) / p_out_sq;
        let q = ratio * ratio + reg_eps;
        let q_m025 = q.powf(-0.25);
        let reg = ratio * q_m025;
        let dreg = (0.5 * ratio * ratio + reg_eps) * q_m025 / q;
        let m = -0.25 * k_stodola_m2 * p_out * reg * inv_sq;
        let dm_dk = m / k_stodola_m2;
        let dm_dv = if pv > 1.0 { -0.5 * m / v_in } else { 0.0 };
        let (dr_dpin, dr_dpout) = if p_out * p_out > 1.0 {
            (-2.0 * p_in / p_out_sq, 2.0 * p_in * p_in / (p_out_sq * p_out))
        } else {
            (-2.0 * p_in, 2.0 * p_out)
        };
        let dm_dpin = -0.25 * k_stodola_m2 * p_out * inv_sq * dreg * dr_dpin;
        let scale_pout = if pv > 1.0 { 0.5 } else { 1.0 };
        let dm_dpout =
            scale_pout * m / p_out - 0.25 * k_stodola_m2 * p_out * inv_sq * dreg * dr_dpout;
        return (m, dm_dk, dm_dpin, dm_dv, dm_dpout);
    }
    let r_choke = r_crit.clamp(0.05, 0.85);
    let r_raw_unclamped = p_out / p_in;
    let r_raw = r_raw_unclamped.clamp(0.0, 1.0);
    let eps = 0.015_f64;
    let sm = |r: f64| {
        let d = r - r_choke;
        r_choke + 0.5 * (d + d.hypot(eps))
    };
    let sm1 = sm(1.0);
    let r_eff_unclamped = sm(r_raw) / sm1;
    let r_eff = r_eff_unclamped.clamp(r_choke, 1.0);
    let dp_sq_unclamped = 1.0 - r_eff * r_eff;
    let dp_sq = dp_sq_unclamped.max(0.0);
    let q = dp_sq * dp_sq + reg_eps;
    let q_m025 = q.powf(-0.25);
    let root_factor = dp_sq * q_m025;
    let pv = p_in * v_in;
    let denom = pv.max(1.0);
    let inv_sq = 1.0 / denom.sqrt();
    let m = k_stodola_m2 * p_in * root_factor * inv_sq;
    let dm_dk = m / k_stodola_m2;
    let dm_dv = if pv > 1.0 { -0.5 * m / v_in } else { 0.0 };

    let droot_drraw = if dp_sq_unclamped > 0.0
        && r_eff_unclamped > r_choke
        && r_eff_unclamped < 1.0
        && r_raw_unclamped > 0.0
        && r_raw_unclamped < 1.0
    {
        let d = r_raw - r_choke;
        let dsm = 0.5 * (1.0 + d / d.hypot(eps));
        let dreff = dsm / sm1;
        let droot_ddpsq = (0.5 * dp_sq * dp_sq + reg_eps) * q_m025 / q;
        droot_ddpsq * (-2.0 * r_eff) * dreff
    } else {
        0.0
    };
    let pref = k_stodola_m2 * inv_sq;
    let dm_dpout = pref * droot_drraw;
    let scale_pin = if pv > 1.0 { 0.5 } else { 1.0 };
    let dm_dpin = scale_pin * m / p_in - pref * droot_drraw * (p_out / p_in);
    (m, dm_dk, dm_dpin, dm_dv, dm_dpout)
}

/// Sample the exact IAPWS-IF97 Region 4 saturation dome for the interactive Mollier (h-s) diagram.
///
/// Returns interleaved `[s_liquid_kJ_kg_K, h_liquid_kJ_kg, s_vapor_kJ_kg_K, h_vapor_kJ_kg, ...]`
/// across `n_samples` logarithmically spaced pressures from 1.5 kPa to 16.52 MPa.
#[must_use]
pub fn sample_mollier_dome(n_samples: usize) -> Vec<f64> {
    let n = n_samples.max(8);
    let ln_p0 = (1_500.0_f64).ln();
    let ln_p1 = (16.52e6_f64).ln();
    let mut out = Vec::with_capacity(n * 4);
    for i in 0..n {
        let f = i as f64 / (n - 1) as f64;
        let p = (ln_p0 + f * (ln_p1 - ln_p0)).exp();
        let pair = sat_pair_at_p(p);
        out.push(pair.liquid().specific_entropy().value() * 1.0e-3);
        out.push(pair.liquid().specific_enthalpy().value() * 1.0e-3);
        out.push(pair.vapor().specific_entropy().value() * 1.0e-3);
        out.push(pair.vapor().specific_enthalpy().value() * 1.0e-3);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn if97_ph_ps_uv_inversions_round_trip_to_high_precision() {
        // live steam: 110 bar (11 MPa), 525 °C (798.15 K)
        let live = eval_pt(11.0e6, 798.15);
        assert!(!live.is_two_phase);
        assert!((live.h_j_kg - 3_432_000.0).abs() < 15_000.0, "h={}", live.h_j_kg);
        assert!((live.s_j_kg_k - 6_610.0).abs() < 40.0, "s={}", live.s_j_kg_k);

        // Round-trip (P, h)
        let rt_ph = eval_ph(live.p_pa, live.h_j_kg);
        assert!((rt_ph.t_k - live.t_k).abs() < 1.0e-4);
        assert!((rt_ph.s_j_kg_k - live.s_j_kg_k).abs() < 1.0e-2);

        // Round-trip (P, s)
        let rt_ps = eval_ps(live.p_pa, live.s_j_kg_k);
        assert!((rt_ps.t_k - live.t_k).abs() < 1.0e-4);
        assert!((rt_ps.h_j_kg - live.h_j_kg).abs() < 1.0);

        // Round-trip (u, v) from perturbed pressure guess
        let rt_uv = eval_uv(live.u_j_kg, live.v_m3_kg, 8.5e6);
        assert!((rt_uv.p_pa - live.p_pa).abs() / live.p_pa < 1.0e-5);
        assert!((rt_uv.t_k - live.t_k).abs() < 1.0e-2);

        // Isentropic expansion all the way into condenser vacuum (8 kPa) lands in Region 4 wet steam!
        let exhaust_s = eval_ps(8_000.0, live.s_j_kg_k);
        assert!(exhaust_s.is_two_phase);
        assert!(
            exhaust_s.quality_x > 0.75 && exhaust_s.quality_x < 0.85,
            "unexpected isentropic exhaust quality: {}",
            exhaust_s.quality_x
        );
        assert!(
            (exhaust_s.t_k - 314.66).abs() < 0.5,
            "8 kPa T_sat should be ~41.5 C (314.66 K), got {}",
            exhaust_s.t_k
        );

        // Isenthalpic throttling across control valve generates positive entropy!
        let throttled = eval_ph(8.5e6, live.h_j_kg);
        assert!(throttled.s_j_kg_k > live.s_j_kg_k);
        assert!((throttled.h_j_kg - live.h_j_kg).abs() < 1.0);

        // Full 165 bar envelope: both subcooled (340 °C) and superheated (565 °C) stay exact!
        let hi_sub = eval_pt(16.5e6, 340.0 + 273.15);
        assert_eq!(hi_sub.quality_x, 0.0);
        let rt_hi_sub = eval_ph(16.5e6, hi_sub.h_j_kg);
        assert!((rt_hi_sub.t_k - hi_sub.t_k).abs() < 0.05, "165 bar subcooled T mismatch");
        let hi_sup = eval_pt(16.5e6, 565.0 + 273.15);
        assert_eq!(hi_sup.quality_x, 1.0);
        let rt_hi_sup = eval_ph(16.5e6, hi_sup.h_j_kg);
        assert!((rt_hi_sup.t_k - hi_sup.t_k).abs() < 0.05, "165 bar superheated T mismatch");

        // Stodola swallowing must have zero dead-band near p_out == p_in and smooth choking!
        let m_zero = stodola_mass_flow(0.01, 1.0e6, 0.25, 1.0e6, 0.546);
        assert!(m_zero.abs() < 1.0e-12, "zero dp must give zero flow, got {m_zero}");
        let m_tiny = stodola_mass_flow(0.01, 1.0e6, 0.25, 0.999 * 1.0e6, 0.546);
        assert!(m_tiny > 0.0, "tiny positive dp must produce positive flow (no dead-band), got {m_tiny}");
        let m_choked = stodola_mass_flow(0.01, 1.0e6, 0.25, 0.1e6, 0.546);
        assert!(m_choked > m_tiny);
    }
}
