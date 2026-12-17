//! Isobaric adiabatic mixing, on the handbook dry-air enthalpy reference.

use super::{
    CP_DRY, CP_VAPOR, FREEZING_K, HANDBOOK_FUSION_J_KG, Mode, MoistAirState, PsyError, Spec,
    admit_mode, enthalpy, humidity_ratio, state, wick_h,
};

/// Outlet gas and separated condensed water, all on one kilogram of outlet dry air.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MixResult {
    /// Equilibrium gas at the common inlet pressure.
    pub state: MoistAirState,
    /// Total condensed water [kg/kg dry air].
    pub condensate_per_kg_da: f64,
    /// Liquid portion of the condensate [kg/kg dry air].
    pub liquid_per_kg_da: f64,
    /// Ice portion of the condensate [kg/kg dry air].
    pub ice_per_kg_da: f64,
}

fn gas_only(state: MoistAirState) -> MixResult {
    MixResult { state, condensate_per_kg_da: 0.0, liquid_per_kg_da: 0.0, ice_per_kg_da: 0.0 }
}

// Weights are scaled before summation. Interpolate from the dominant stream
// so a small minority contribution does not displace an identical endpoint.
fn weighted(a: f64, b: f64, wa: f64, wb: f64) -> f64 {
    if wa == wb {
        a.midpoint(b)
    } else if wa > wb {
        (b - a).mul_add(wb / (wa + wb), a)
    } else {
        (a - b).mul_add(wa / (wa + wb), b)
    }
}

fn gas_water(mode: Mode, p: f64, t: f64, total_w: f64) -> Result<f64, PsyError> {
    let ps = mode.saturation_pressure(t)?;
    if ps >= p {
        // There is no finite saturated vapor loading at this T and p.
        return Ok(total_w);
    }
    Ok(total_w.min(humidity_ratio(admit_mode(mode)?, p, ps)?))
}

fn equilibrium_h(mode: Mode, p: f64, t: f64, total_w: f64, ice: bool) -> Result<f64, PsyError> {
    let w = gas_water(mode, p, t, total_w)?;
    let condensed_h = if ice && t == FREEZING_K { -HANDBOOK_FUSION_J_KG } else { wick_h(t) };
    Ok((total_w - w).mul_add(condensed_h, enthalpy(t, w)))
}

/// Mix two gas streams adiabatically at equal pressure. The two flows are
/// nonnegative dry-air mass rates (or dry-air masses in a batch). Their common
/// scale cancels. Water can leave the gas as liquid or as ice. At 273.15 K the
/// energy balance determines the amounts of both phases. Condensate uses the
/// same handbook sensible and effective fusion enthalpies as the wet-bulb law.
///
/// # Errors
/// Refuses incompatible modes or pressures, invalid flow rates, invalid inlet
/// states and equilibria that cannot close the enthalpy balance at the
/// available floating-point temperature resolution.
pub fn mix(
    a: &MoistAirState, m_da_a: f64, b: &MoistAirState, m_da_b: f64,
) -> Result<MixResult, PsyError> {
    if a.mode != b.mode {
        return Err(PsyError::ModeMismatch);
    }
    admit_mode(a.mode)?;
    if !a.pressure_pa.is_finite() || !b.pressure_pa.is_finite() {
        return Err(PsyError::NonFinite);
    }
    if a.pressure_pa != b.pressure_pa {
        return Err(PsyError::PressureMismatch);
    }
    if !m_da_a.is_finite() || !m_da_b.is_finite() || m_da_a < 0.0 || m_da_b < 0.0
        || (m_da_a == 0.0 && m_da_b == 0.0)
    {
        return Err(PsyError::InvalidMassFlow);
    }
    let p = a.pressure_pa;
    // Reconstruct from primary coordinates even for a zero-flow inlet.
    let a = state(a.mode, p, a.temperature_k, a.humidity_ratio, Spec::TW)?;
    let b = state(b.mode, p, b.temperature_k, b.humidity_ratio, Spec::TW)?;
    if m_da_b == 0.0 { return Ok(gas_only(a)); }
    if m_da_a == 0.0 { return Ok(gas_only(b)); }

    let max_flow = m_da_a.max(m_da_b);
    let (ma, mb) = (m_da_a / max_flow, m_da_b / max_flow);
    let w = weighted(a.humidity_ratio, b.humidity_ratio, ma, mb);
    // With all water in the vapor phase, temperature is weighted by the
    // sensible heat capacities. This avoids subtracting a large vapor
    // reference enthalpy from the mixed enthalpy to recover temperature.
    let t_gas = weighted(
        a.temperature_k, b.temperature_k,
        ma * CP_VAPOR.mul_add(a.humidity_ratio, CP_DRY),
        mb * CP_VAPOR.mul_add(b.humidity_ratio, CP_DRY),
    );
    match state(a.mode, p, t_gas, w, Spec::TW) {
        Ok(out) => return Ok(gas_only(out)),
        Err(PsyError::Supersaturated) => {}
        Err(error) => return Err(error),
    }
    let h = weighted(a.enthalpy_j_per_kg_dry_air, b.enthalpy_j_per_kg_dry_air, ma, mb);
    let mut lo = t_gas;
    let mut hi = a.temperature_k.max(b.temperature_k);
    if lo <= FREEZING_K && FREEZING_K <= hi {
        let vapor = gas_water(a.mode, p, FREEZING_K, w)?;
        let condensed = w - vapor;
        let liquid_h = enthalpy(FREEZING_K, vapor);
        let ice_h = (-condensed).mul_add(HANDBOOK_FUSION_J_KG, liquid_h);
        if h < ice_h {
            hi = FREEZING_K;
        } else if h > liquid_h || condensed == 0.0 {
            lo = FREEZING_K;
        } else {
            let ice = ((liquid_h - h) / HANDBOOK_FUSION_J_KG).clamp(0.0, condensed);
            return Ok(MixResult {
                state: state(a.mode, p, FREEZING_K, 1.0, Spec::TPhi)?,
                condensate_per_kg_da: condensed,
                liquid_per_kg_da: condensed - ice,
                ice_per_kg_da: ice,
            });
        }
    }
    // Condensation warms the all-vapor trial. At the hotter inlet temperature
    // the entire water inventory can be vapor. Equilibrium enthalpy increases
    // between those bounds on each individual condensate-phase branch.
    let ice = hi <= FREEZING_K;
    for _ in 0..64 {
        let mid = lo.midpoint(hi);
        if mid == lo || mid == hi {
            break;
        }
        if equilibrium_h(a.mode, p, mid, w, ice)? < h {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let low_error = (equilibrium_h(a.mode, p, lo, w, ice)? - h).abs();
    let high_error = (equilibrium_h(a.mode, p, hi, w, ice)? - h).abs();
    let (t, error) = if low_error < high_error { (lo, low_error) } else { (hi, high_error) };
    let scale = h.abs() + CP_DRY * t + w * super::H_VAPOR_ZERO_C;
    if !(error <= 256.0 * f64::EPSILON * scale) {
        return Err(PsyError::IllConditionedPair);
    }
    let vapor = gas_water(a.mode, p, t, w)?;
    if vapor == w {
        return state(a.mode, p, t, w, Spec::TW).map(gas_only);
    }
    let condensed = w - vapor;
    Ok(MixResult {
        state: state(a.mode, p, t, 1.0, Spec::TPhi)?,
        condensate_per_kg_da: condensed,
        liquid_per_kg_da: if ice { 0.0 } else { condensed },
        ice_per_kg_da: if ice { condensed } else { 0.0 },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: f64 = 101_325.0;

    fn air(t: f64, rh: f64) -> MoistAirState {
        state(Mode::IdealGasHw, P, t, rh, Spec::TPhi).unwrap()
    }

    fn close(actual: f64, expected: f64, tolerance: f64) {
        assert!((actual - expected).abs() <= tolerance, "{actual} vs {expected}");
    }

    #[test]
    fn ice_liquid_and_freezing_coexistence_close_both_balances() {
        let a = air(253.15, 1.0);
        let b = air(293.15, 1.0);
        for (fraction, expected_t, expected_condensed, ice_share) in [
            (0.15, 262.673501453, 0.00121067146, 1.0),
            (0.36419386453005914, 273.15, 0.00198115050, 0.5),
            (0.8, 288.197179808, 0.00120252838, 0.0),
        ] {
            let out = mix(&a, 1.0 - fraction, &b, fraction).unwrap();
            close(out.state.temperature_k, expected_t, 1e-6);
            close(out.condensate_per_kg_da, expected_condensed, 1e-10);
            close(out.ice_per_kg_da / out.condensate_per_kg_da, ice_share, 1e-8);
            assert_eq!(out.state.relative_humidity, 1.0);
            let water_in = (1.0 - fraction) * a.humidity_ratio + fraction * b.humidity_ratio;
            let h_in = (1.0 - fraction) * a.enthalpy_j_per_kg_dry_air
                + fraction * b.enthalpy_j_per_kg_dry_air;
            let celsius = out.state.temperature_k - FREEZING_K;
            let h_out = out.state.enthalpy_j_per_kg_dry_air
                + out.liquid_per_kg_da * (4186.0 * celsius)
                + out.ice_per_kg_da * (2100.0 * celsius - 329_000.0);
            close(out.state.humidity_ratio + out.liquid_per_kg_da + out.ice_per_kg_da,
                water_in, 1e-15);
            close(h_out, h_in, 1e-7);
        }
    }

    #[test]
    fn unsaturated_mix_uses_dry_air_mass_and_canonical_inputs() {
        let mut a = air(291.15, 0.25);
        let b = air(305.15, 0.35);
        let h = 0.25 * a.enthalpy_j_per_kg_dry_air + 0.75 * b.enthalpy_j_per_kg_dry_air;
        a.enthalpy_j_per_kg_dry_air = f64::NAN;
        let out = mix(&a, 1.0, &b, 3.0).unwrap();
        close(out.state.enthalpy_j_per_kg_dry_air, h, 1e-8);
        close(out.state.humidity_ratio, 0.25*a.humidity_ratio + 0.75*b.humidity_ratio, 1e-15);
        assert_eq!(out.condensate_per_kg_da, 0.0);
        let huge = mix(&a, f64::MAX / 3.0, &b, f64::MAX).unwrap();
        close(huge.state.temperature_k, out.state.temperature_k, 1e-12);
        close(huge.state.humidity_ratio, out.state.humidity_ratio, 1e-15);
        assert_eq!(mix(&a, f64::MAX, &b, f64::MAX).unwrap(), mix(&a, 1.0, &b, 1.0).unwrap());
        assert_eq!(mix(&b, 3.0, &a, 1.0).unwrap(), out);
        assert_eq!(mix(&a, 0.0, &b, 1.0).unwrap().state, b);
    }

    #[test]
    fn rejects_incompatible_or_degenerate_streams() {
        let a = air(293.15, 0.5);
        let mut b = a;
        for mass in [-1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(mix(&a, 1.0, &b, mass), Err(PsyError::InvalidMassFlow));
        }
        assert_eq!(mix(&a, 0.0, &b, 0.0), Err(PsyError::InvalidMassFlow));
        b.pressure_pa *= 0.9;
        assert_eq!(mix(&a, 1.0, &b, 1.0), Err(PsyError::PressureMismatch));
        b = a;
        b.mode = Mode::Rp1485;
        assert_eq!(mix(&a, 1.0, &b, 1.0), Err(PsyError::ModeMismatch));
        assert_eq!(mix(&b, 1.0, &b, 1.0), Err(PsyError::Rp1485Unavailable));
        b = a;
        b.humidity_ratio = -1.0;
        assert_eq!(mix(&a, 1.0, &b, 0.0), Err(PsyError::OutsideDomain));
        b = a;
        b.pressure_pa = f64::NAN;
        assert_eq!(mix(&a, 1.0, &b, 1.0), Err(PsyError::NonFinite));
        assert_eq!(mix(&b, 1.0, &b, 1.0), Err(PsyError::NonFinite));
        b.mode = Mode::Rp1485;
        assert_eq!(mix(&b, 1.0, &b, 1.0), Err(PsyError::Rp1485Unavailable));
    }

    #[test]
    fn high_humidity_mix_matches_dry_air_not_moist_air_basis() {
        let warm = air(323.15, 1.0); // high W (~0.087 kg/kg_da)
        let cool = air(278.15, 1.0); // low W (~0.005 kg/kg_da)
        let out = mix(&warm, 1.0, &cool, 1.0).unwrap();
        let dry_w = 0.5 * (warm.humidity_ratio + cool.humidity_ratio);
        let dry_h = 0.5 * (warm.enthalpy_j_per_kg_dry_air + cool.enthalpy_j_per_kg_dry_air);
        // Contrast against erroneous moist-air total-mass weighting.
        let m_tot_warm = 1.0 + warm.humidity_ratio;
        let m_tot_cool = 1.0 + cool.humidity_ratio;
        let moist_w = (m_tot_warm * warm.humidity_ratio + m_tot_cool * cool.humidity_ratio)
            / (m_tot_warm + m_tot_cool);
        assert!((dry_w - moist_w).abs() > 1e-3);
        let out_w = out.state.humidity_ratio + out.liquid_per_kg_da + out.ice_per_kg_da;
        assert!((out_w - dry_w).abs() <= 1e-12 * dry_w);
        let t_c = out.state.temperature_k - FREEZING_K;
        let out_h = out.state.enthalpy_j_per_kg_dry_air
            + out.liquid_per_kg_da * (4186.0 * t_c)
            + out.ice_per_kg_da * (2100.0 * t_c - HANDBOOK_FUSION_J_KG);
        assert!((out_h - dry_h).abs() <= 1e-12 * dry_h.abs());
        assert!(out.liquid_per_kg_da > 0.0);
        assert_eq!(out.ice_per_kg_da, 0.0);
    }
}
