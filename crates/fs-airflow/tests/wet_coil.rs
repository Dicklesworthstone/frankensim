use fs_airflow::wet_coil::{
    CoilError, CoilParameters, CoilRegime, DryAirMassFlow, LiquidBoundary, LiquidInlet, WetCoil,
};
use fs_math::det;
use fs_thermochem::psychrometrics::{self as psy, Mode, Spec, state};

fn air(relative_humidity: f64) -> psy::MoistAirState {
    state(
        Mode::IdealGasHw,
        101_325.0,
        303.15,
        relative_humidity,
        Spec::TPhi,
    )
    .unwrap()
}
fn coil() -> WetCoil {
    WetCoil::new(CoilParameters {
        air_side_ua_w_per_k: 2000.0,
        liquid_side_ua_w_per_k: 5000.0,
        fin_efficiency: 1.0,
    })
}
fn coolant() -> LiquidInlet {
    LiquidInlet {
        temperature_k: 280.15,
        specific_heat_capacity_j_per_kg_k: 4186.0,
    }
}
fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "actual={actual:.15e}, expected={expected:.15e}, tolerance={tolerance:.3e}"
    );
}
fn assert_balance(
    input: psy::MoistAirState,
    output: fs_airflow::wet_coil::WetCoilOutput,
    m_da: f64,
    liquid: LiquidInlet,
    m_liquid: f64,
) {
    let out = output.air_outlet;
    let r = output.transfer;
    let water_in = m_da * input.humidity_ratio;
    let water_out = m_da * out.humidity_ratio + r.condensate_kg_per_s;
    close(water_out, water_in, 2e-14 * water_in.max(1.0));
    let air_loss = m_da * (input.enthalpy_j_per_kg_dry_air - out.enthalpy_j_per_kg_dry_air);
    let water_gain = m_liquid
        * liquid.specific_heat_capacity_j_per_kg_k
        * (r.liquid_outlet_temperature_k - liquid.temperature_k);
    let roundoff = 8.0
        * f64::EPSILON
        * m_da
        * input
            .enthalpy_j_per_kg_dry_air
            .abs()
            .max(out.enthalpy_j_per_kg_dry_air.abs());
    let capacity = m_liquid * liquid.specific_heat_capacity_j_per_kg_k;
    let boundary_error = capacity * coil().solver.boundary_temperature_tolerance_k;
    let water_roundoff = 8.0
        * f64::EPSILON
        * capacity
        * r.liquid_outlet_temperature_k
            .abs()
            .max(liquid.temperature_k.abs());
    close(
        air_loss,
        water_gain + r.condensate_enthalpy_flow_w,
        2.0 * boundary_error + roundoff + water_roundoff,
    );
    let arithmetic_roundoff = 8.0
        * f64::EPSILON
        * (air_loss.abs() + water_gain.abs() + r.condensate_enthalpy_flow_w.abs());
    close(
        r.energy_residual_w,
        air_loss - water_gain - r.condensate_enthalpy_flow_w,
        roundoff + arithmetic_roundoff + water_roundoff,
    );
    close(r.sensible_cooling_w + r.latent_cooling_w, water_gain, 1e-8);
    assert!(out.temperature_k <= input.temperature_k);
    assert!(out.humidity_ratio <= input.humidity_ratio);
    assert!(out.relative_humidity <= 1.0);
    assert!(r.liquid_outlet_temperature_k >= liquid.temperature_k);
    assert!(r.surface_temperature_at_air_outlet_k >= liquid.temperature_k);
    assert!(r.surface_temperature_at_air_inlet_k <= input.temperature_k);
}

#[test]
fn dry_counterflow_matches_epsilon_ntu_to_better_than_one_part_in_a_billion() {
    let input = air(0.1);
    let cp = input.heat_capacity_j_per_kg_dry_air_k().unwrap();
    for water_flow in [0.1, cp / 4186.0, 1.0, 10.0] {
        let output = coil()
            .step(
                &input,
                DryAirMassFlow::new(1.0).unwrap(),
                coolant(),
                water_flow,
            )
            .unwrap();
        let ca = cp;
        let cw = 4186.0 * water_flow;
        let ua = 1.0 / (1.0 / 2000.0 + 1.0 / 5000.0);
        let cr = ca.min(cw) / ca.max(cw);
        let ntu = ua / ca.min(cw);
        let effectiveness = if (1.0 - cr).abs() <= 8.0 * f64::EPSILON {
            ntu / (1.0 + ntu)
        } else {
            let decay = det::exp(-ntu * (1.0 - cr));
            (1.0 - decay) / (1.0 - cr * decay)
        };
        let expected = effectiveness * ca.min(cw) * 23.0;
        assert_eq!(output.transfer.regime, CoilRegime::Dry);
        close(
            output.transfer.liquid_heat_gain_w,
            expected,
            1e-9 * expected,
        );
        close(output.air_outlet.humidity_ratio, input.humidity_ratio, 0.0);
        close(output.transfer.condensate_kg_per_s, 0.0, 0.0);
        assert_balance(input, output, 1.0, coolant(), water_flow);
    }
}

#[test]
fn fully_wet_fixed_surface_matches_independent_local_cp_integral() {
    let input = air(0.5);
    let surface = 280.15;
    let saturated = state(input.mode, input.pressure_pa, surface, 1.0, Spec::TPhi).unwrap();
    let cp_sat = saturated.heat_capacity_j_per_kg_dry_air_k().unwrap();
    let cp_difference = input.heat_capacity_j_per_kg_dry_air_k().unwrap() - cp_sat;
    let flow = 1.0;
    for ua in [200.0, 800.0, 1600.0] {
        let mut exchanger = coil();
        exchanger.parameters.air_side_ua_w_per_k = ua;
        exchanger.parameters.liquid_side_ua_w_per_k = f64::INFINITY;
        exchanger.solver.relative_tolerance = 1e-11;
        exchanger.solver.absolute_enthalpy_tolerance_j_per_kg_da = 1e-8;
        exchanger.solver.absolute_humidity_ratio_tolerance = 1e-14;
        let output = exchanger
            .evaluate(
                &input,
                DryAirMassFlow::new(flow).unwrap(),
                LiquidBoundary {
                    inlet_temperature_k: surface,
                    heat_capacity_rate_w_per_k: f64::INFINITY,
                },
            )
            .unwrap();

        // With a fixed saturated surface, h-hs and W-Ws decay by the same
        // factor b. Integrating the local Cp(W) exactly gives
        // UA/m_da = -Cp(Ws) ln(b) + [Cp(Win)-Cp(Ws)] (1-b).
        // This differs from freezing Cp at inlet.
        let (mut lo, mut hi) = (0.0_f64, ua / (flow * cp_sat));
        for _ in 0..80 {
            let z = lo.midpoint(hi);
            let integral = cp_sat * z + cp_difference * (-det::expm1(-z));
            if integral < ua / flow {
                lo = z;
            } else {
                hi = z;
            }
        }
        let bypass = det::exp(-lo.midpoint(hi));
        let expected_w =
            saturated.humidity_ratio + (input.humidity_ratio - saturated.humidity_ratio) * bypass;
        let expected_h = saturated.enthalpy_j_per_kg_dry_air
            + (input.enthalpy_j_per_kg_dry_air - saturated.enthalpy_j_per_kg_dry_air) * bypass;
        assert_eq!(output.transfer.regime, CoilRegime::FullyWet);
        close(output.air_outlet.humidity_ratio, expected_w, 3e-11);
        close(
            output.air_outlet.enthalpy_j_per_kg_dry_air,
            expected_h,
            2e-4,
        );
        let expected_condensate = flow * (input.humidity_ratio - expected_w);
        let hc = psy::condensate_enthalpy(input.mode, surface).unwrap();
        close(
            output.transfer.condensate_kg_per_s,
            expected_condensate,
            3e-11,
        );
        close(
            output.transfer.condensate_enthalpy_flow_w,
            expected_condensate * hc,
            2e-6,
        );
        close(
            output.transfer.liquid_heat_gain_w + output.transfer.condensate_enthalpy_flow_w,
            output.transfer.air_enthalpy_removed_w,
            1e-9,
        );
    }
}

#[test]
fn g0_doorway_air_keeps_its_saturation_law_through_a_wet_coil() {
    let input = state(Mode::IdealGasWagner, 83_500.0, 303.15, 0.5, Spec::TPhi).unwrap();
    let output = coil()
        .step(&input, DryAirMassFlow::new(1.0).unwrap(), coolant(), 1.0)
        .unwrap();
    assert_eq!(output.air_outlet.mode, input.mode);
    assert_eq!(output.air_outlet.pressure_pa, input.pressure_pa);
    assert!(output.transfer.condensate_kg_per_s > 0.0);
    assert_balance(input, output, 1.0, coolant(), 1.0);
}

#[test]
fn finite_coolant_fully_wet_balance_keeps_drain_enthalpy() {
    let input = air(0.5);
    let output = coil()
        .step(&input, DryAirMassFlow::new(1.0).unwrap(), coolant(), 1.0)
        .unwrap();
    let r = output.transfer;
    assert_eq!(r.regime, CoilRegime::FullyWet);
    assert!(r.condensate_kg_per_s > 0.003);
    assert!(r.condensate_enthalpy_flow_w > 150.0);
    assert!(r.latent_cooling_w > 0.0);
    let shr = r.sensible_heat_ratio.unwrap();
    assert!(shr > 0.0 && shr < 1.0);
    let h_cold =
        psy::condensate_enthalpy(input.mode, r.surface_temperature_at_air_outlet_k).unwrap();
    let h_warm =
        psy::condensate_enthalpy(input.mode, r.surface_temperature_at_air_inlet_k).unwrap();
    assert!(r.condensate_enthalpy_flow_w >= r.condensate_kg_per_s * h_cold);
    assert!(r.condensate_enthalpy_flow_w <= r.condensate_kg_per_s * h_warm);
    for (gas, surface, water) in [
        (
            input,
            r.surface_temperature_at_air_inlet_k,
            r.liquid_outlet_temperature_k,
        ),
        (
            output.air_outlet,
            r.surface_temperature_at_air_outlet_k,
            coolant().temperature_k,
        ),
    ] {
        let saturated = state(gas.mode, gas.pressure_pa, surface, 1.0, Spec::TPhi).unwrap();
        let coefficient = 2000.0 / gas.heat_capacity_j_per_kg_dry_air_k().unwrap();
        let from_air =
            coefficient * (gas.enthalpy_j_per_kg_dry_air - saturated.enthalpy_j_per_kg_dry_air);
        let drain = coefficient
            * (gas.humidity_ratio - saturated.humidity_ratio)
            * psy::condensate_enthalpy(gas.mode, surface).unwrap();
        let to_water = 5000.0 * (surface - water);
        close(from_air - drain, to_water, 1e-5);
    }
    assert_balance(input, output, 1.0, coolant(), 1.0);
}

#[test]
fn partial_wet_boundary_is_resolved_and_refines_without_regime_blending() {
    let input = air(0.3);
    let first = coil()
        .step(&input, DryAirMassFlow::new(1.0).unwrap(), coolant(), 1.0)
        .unwrap();
    assert_eq!(first.transfer.regime, CoilRegime::PartiallyWet);
    assert!((0.30..0.33).contains(&first.transfer.wet_area_fraction));
    let warm = state(
        input.mode,
        input.pressure_pa,
        first.transfer.surface_temperature_at_air_inlet_k,
        1.0,
        Spec::TPhi,
    )
    .unwrap();
    let cold = state(
        input.mode,
        input.pressure_pa,
        first.transfer.surface_temperature_at_air_outlet_k,
        1.0,
        Spec::TPhi,
    )
    .unwrap();
    assert!(warm.humidity_ratio > input.humidity_ratio);
    assert!(cold.humidity_ratio < first.air_outlet.humidity_ratio);
    let mut refined = coil();
    refined.solver.relative_tolerance /= 16.0;
    refined.solver.wet_fraction_tolerance /= 16.0;
    refined.solver.absolute_enthalpy_tolerance_j_per_kg_da /= 16.0;
    refined.solver.absolute_humidity_ratio_tolerance /= 16.0;
    let fine = refined
        .step(&input, DryAirMassFlow::new(1.0).unwrap(), coolant(), 1.0)
        .unwrap();
    close(
        first.air_outlet.temperature_k,
        fine.air_outlet.temperature_k,
        3e-6,
    );
    close(
        first.air_outlet.humidity_ratio,
        fine.air_outlet.humidity_ratio,
        2e-10,
    );
    close(
        first.transfer.wet_area_fraction,
        fine.transfer.wet_area_fraction,
        5e-6,
    );
    assert_balance(input, first, 1.0, coolant(), 1.0);
    assert_balance(input, fine, 1.0, coolant(), 1.0);
}

#[test]
fn dry_to_wet_onset_is_continuous_in_water_and_energy() {
    // Locate the onset using the independent dry epsilon-NTU branch and its
    // cold-end surface temperature, not the wet solver's reported regime.
    let (mut lo, mut hi) = (0.002_f64, 0.01_f64);
    for _ in 0..60 {
        let w = lo.midpoint(hi);
        let inlet = state(Mode::IdealGasHw, 101325.0, 303.15, w, Spec::TW).unwrap();
        let ca = inlet.heat_capacity_j_per_kg_dry_air_k().unwrap();
        let cw = 4186.0;
        let ua = 1.0 / (1.0 / 2000.0 + 1.0 / 5000.0);
        let cr = ca / cw;
        let decay = det::exp(-ua / ca * (1.0 - cr));
        let q = (1.0 - decay) / (1.0 - cr * decay) * ca * 23.0;
        let dry_out = 303.15 - q / ca;
        let surface = (2000.0 * dry_out + 5000.0 * 280.15) / 7000.0;
        let ws = state(inlet.mode, inlet.pressure_pa, surface, 1.0, Spec::TPhi)
            .unwrap()
            .humidity_ratio;
        if w > ws {
            hi = w;
        } else {
            lo = w;
        }
    }
    let critical_w = lo.midpoint(hi);
    let below = state(
        Mode::IdealGasHw,
        101325.0,
        303.15,
        critical_w * (1.0 - 1e-5),
        Spec::TW,
    )
    .unwrap();
    let above = state(
        Mode::IdealGasHw,
        101325.0,
        303.15,
        critical_w * (1.0 + 1e-5),
        Spec::TW,
    )
    .unwrap();
    let dry = coil()
        .step(&below, DryAirMassFlow::new(1.0).unwrap(), coolant(), 1.0)
        .unwrap();
    let wet = coil()
        .step(&above, DryAirMassFlow::new(1.0).unwrap(), coolant(), 1.0)
        .unwrap();
    assert_eq!(dry.transfer.regime, CoilRegime::Dry);
    assert!(wet.transfer.condensate_kg_per_s > 0.0);
    close(
        dry.transfer.liquid_heat_gain_w,
        wet.transfer.liquid_heat_gain_w,
        0.1,
    );
    close(
        dry.air_outlet.temperature_k,
        wet.air_outlet.temperature_k,
        1e-4,
    );
    assert_balance(above, wet, 1.0, coolant(), 1.0);
}

#[test]
fn zero_transport_limits_pass_through_and_scale_invariance_holds() {
    let input = air(0.5);
    let zero_air = coil()
        .step(&input, DryAirMassFlow::new(0.0).unwrap(), coolant(), 1.0)
        .unwrap();
    let zero_water = coil()
        .step(&input, DryAirMassFlow::new(1.0).unwrap(), coolant(), 0.0)
        .unwrap();
    let mut no_transfer = coil();
    no_transfer.parameters.air_side_ua_w_per_k = 0.0;
    let zero_ua = no_transfer
        .step(&input, DryAirMassFlow::new(1.0).unwrap(), coolant(), 1.0)
        .unwrap();
    for output in [zero_air, zero_water, zero_ua] {
        close(output.transfer.liquid_heat_gain_w, 0.0, 0.0);
        close(output.transfer.condensate_kg_per_s, 0.0, 0.0);
        close(output.air_outlet.temperature_k, input.temperature_k, 1e-12);
        close(output.air_outlet.humidity_ratio, input.humidity_ratio, 0.0);
    }
    let baseline = coil()
        .step(&input, DryAirMassFlow::new(1.0).unwrap(), coolant(), 1.0)
        .unwrap();
    for scale in [0.001, 1000.0] {
        let mut scaled = coil();
        scaled.parameters.air_side_ua_w_per_k *= scale;
        scaled.parameters.liquid_side_ua_w_per_k *= scale;
        let output = scaled
            .step(
                &input,
                DryAirMassFlow::new(scale).unwrap(),
                coolant(),
                scale,
            )
            .unwrap();
        close(
            output.air_outlet.temperature_k,
            baseline.air_outlet.temperature_k,
            2e-6,
        );
        close(
            output.air_outlet.humidity_ratio,
            baseline.air_outlet.humidity_ratio,
            2e-10,
        );
        close(
            output.transfer.liquid_heat_gain_w / scale,
            baseline.transfer.liquid_heat_gain_w,
            2e-3,
        );
        assert_balance(input, output, scale, coolant(), scale);
    }
}

#[test]
fn canonical_inputs_override_corrupted_public_derived_fields() {
    let mut input = air(0.3);
    let expected = coil()
        .step(&input, DryAirMassFlow::new(1.0).unwrap(), coolant(), 1.0)
        .unwrap();
    input.enthalpy_j_per_kg_dry_air = f64::NAN;
    input.relative_humidity = 400.0;
    input.vapor_pressure_pa = -1.0;
    input.specific_volume_m3_per_kg_dry_air = 0.0;
    assert_eq!(
        coil()
            .step(&input, DryAirMassFlow::new(1.0).unwrap(), coolant(), 1.0)
            .unwrap(),
        expected
    );
}

#[test]
fn freezing_fog_unavailable_modes_and_cancellation_are_explicit() {
    let flow = DryAirMassFlow::new(1.0).unwrap();
    let mut liquid = coolant();
    liquid.temperature_k = 270.15;
    assert!(matches!(
        coil().step(&air(0.5), flow, liquid, 1.0),
        Err(CoilError::FreezingUnsupported)
    ));
    liquid.temperature_k = 310.15;
    assert!(matches!(
        coil().step(&air(0.5), flow, liquid, 1.0),
        Err(CoilError::HeatingUnsupported)
    ));
    assert!(matches!(
        coil().step(&air(0.5), flow, coolant(), -1.0),
        Err(CoilError::InvalidInput(_))
    ));
    let mut unsupported = air(0.5);
    unsupported.mode = Mode::Rp1485;
    assert!(matches!(
        coil().step(&unsupported, flow, coolant(), 1.0),
        Err(CoilError::Properties(psy::PsyError::Rp1485Unavailable))
    ));
    let mut fixed_surface = coil();
    fixed_surface.parameters.liquid_side_ua_w_per_k = f64::INFINITY;
    let boundary = LiquidBoundary {
        inlet_temperature_k: 280.15,
        heat_capacity_rate_w_per_k: f64::INFINITY,
    };
    assert!(matches!(
        fixed_surface.evaluate(&air(1.0), flow, boundary),
        Err(CoilError::BulkFogUnsupported)
    ));
    assert!(matches!(
        coil().evaluate_cancellable(&air(0.5), flow, boundary, &mut || true),
        Err(CoilError::Cancelled)
    ));
}

#[test]
fn caloric_transport_queries_share_the_canonical_reference_and_admit_no_new_state() {
    for temperature in [253.15, 273.15, 293.15, 323.15] {
        for rh in [0.0, 0.25, 1.0] {
            let admitted = state(Mode::IdealGasHw, 101325.0, temperature, rh, Spec::TPhi).unwrap();
            let caloric =
                psy::gas_caloric_properties(admitted.mode, temperature, admitted.humidity_ratio)
                    .unwrap();
            close(
                caloric.enthalpy_j_per_kg_dry_air,
                admitted.enthalpy_j_per_kg_dry_air,
                0.0,
            );
            close(
                psy::gas_caloric_temperature(
                    admitted.mode,
                    caloric.enthalpy_j_per_kg_dry_air,
                    admitted.humidity_ratio,
                )
                .unwrap(),
                temperature,
                1e-12,
            );
        }
    }
    let saturated = air(1.0);
    let continuation = psy::gas_caloric_properties(
        saturated.mode,
        saturated.temperature_k,
        2.0 * saturated.humidity_ratio,
    )
    .unwrap();
    assert!(continuation.enthalpy_j_per_kg_dry_air > saturated.enthalpy_j_per_kg_dry_air);
    assert!(matches!(
        state(
            saturated.mode,
            saturated.pressure_pa,
            saturated.temperature_k,
            2.0 * saturated.humidity_ratio,
            Spec::TW
        ),
        Err(psy::PsyError::Supersaturated)
    ));
    close(
        psy::condensate_enthalpy(Mode::IdealGasHw, 273.15).unwrap(),
        0.0,
        0.0,
    );
    close(
        psy::condensate_enthalpy(Mode::IdealGasHw, 293.15).unwrap(),
        83_720.0,
        1e-9,
    );
    assert!(psy::gas_caloric_properties(Mode::IdealGasHw, 200.0, -0.1).is_err());
    assert!(psy::gas_caloric_temperature(Mode::IdealGasHw, f64::NAN, 0.01).is_err());
}

#[test]
fn high_ntu_wet_coil_reduces_explicit_steps_instead_of_rejecting_valid_air() {
    let input = state(Mode::IdealGasHw, 101325.0, 333.15, 0.20, Spec::TPhi).unwrap();
    let surface = 280.15;
    let saturated = state(input.mode, input.pressure_pa, surface, 1.0, Spec::TPhi).unwrap();
    let exchanger = WetCoil::new(CoilParameters {
        air_side_ua_w_per_k: 100_000.0,
        liquid_side_ua_w_per_k: f64::INFINITY,
        fin_efficiency: 1.0,
    });
    let output = exchanger
        .evaluate(
            &input,
            DryAirMassFlow::new(1.0).unwrap(),
            LiquidBoundary {
                inlet_temperature_k: surface,
                heat_capacity_rate_w_per_k: f64::INFINITY,
            },
        )
        .unwrap();
    assert_eq!(output.transfer.regime, CoilRegime::FullyWet);
    assert!(output.transfer.integration_steps < exchanger.solver.max_steps_per_trial);
    // The independent fixed-surface integral gives a bypass below exp(-90),
    // so the saturated endpoint is reached to f64 precision.
    close(output.air_outlet.temperature_k, surface, 1e-8);
    close(
        output.air_outlet.humidity_ratio,
        saturated.humidity_ratio,
        1e-12,
    );
    let expected_condensate = input.humidity_ratio - saturated.humidity_ratio;
    close(
        output.transfer.condensate_kg_per_s,
        expected_condensate,
        1e-12,
    );
    close(
        output.transfer.condensate_enthalpy_flow_w,
        expected_condensate * psy::condensate_enthalpy(input.mode, surface).unwrap(),
        1e-6,
    );
}
