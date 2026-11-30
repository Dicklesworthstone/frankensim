//! Analytical, conservation, Chilton–Colburn Stefan evaporation, altitude
//! boiling-threshold refusal, and `PortTangent` tests for KM4.1
//! (`fs_convection::component::ConvectionEvaporationInterface`).
//!
//! Run with:
//! `cargo test -p fs-convection --features component --test conv_evap_component --locked`
#![cfg(feature = "component")]

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_convection::component::{
    ConvEvapError, ConvectionEvaporationConfig, ConvectionEvaporationInterface,
    H2O_MOLAR_MASS_KG_MOL, water_air_diffusivity_m2_s, water_boiling_temperature_k,
    water_liquid_enthalpy_janaf_j_kg, water_saturation_pressure_and_derivative,
    water_vapor_enthalpy_janaf_j_kg,
};
use fs_convection::{CorrelationId, CorrelationInputs};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::det;
use fs_ports::component::conformance::{
    Case, LadderSide, Observed, OrderGate, RefinementLadder, check_component,
};
use fs_ports::component::{Component, PortTangent, Proposal};
use fs_thermal::evaporation::MOLAR_GAS_CONSTANT;

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed: 4102,
            kernel_id: 4102,
            tile: 0,
            iteration: 0,
        };
        f(&Cx::new(
            &gate,
            arena,
            key,
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn flat_plate_laminar_config(dynamic_aw: bool, default_aw: f64) -> ConvectionEvaporationConfig {
    // Moist air at ~350 K, 1 atm over a 0.25 m food sheet in a laminar forced draft (Re = 5e4, Pr = 0.705).
    ConvectionEvaporationConfig {
        correlation: CorrelationId::FlatPlateLaminarAverage,
        correlation_inputs: CorrelationInputs::forced(5.0e4, 0.705),
        area_m2: 0.06,
        characteristic_length_m: 0.25,
        gas_conductivity_w_m_k: 0.0298,
        gas_density_kg_m3: 1.005,
        gas_cp_j_kg_k: 1_009.0,
        gas_viscosity_pa_s: 2.082e-5,
        binary_diffusivity_m2_s: 3.15e-5,
        default_surface_aw: default_aw,
        dynamic_surface_aw: dynamic_aw,
    }
}

/// Build the full port input slice `[T_s, T_g, liq_stream(10), gas_stream(11), optional a_w]`.
fn build_inputs(t_s: f64, t_g: f64, p_atm: f64, y_h2o: f64, aw: Option<f64>) -> Vec<f64> {
    let mut v = Vec::with_capacity(24);
    v.push(t_s);
    v.push(t_g);
    // liquid_stream (kitchen_liquid_v1): [P, h_l, H2O, C2H5OH, trig, ffa, gly, salt, sugar, fond]
    v.push(p_atm);
    v.push(water_liquid_enthalpy_janaf_j_kg(t_s));
    v.extend_from_slice(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    // gas_stream (kitchen_gas_v1): [P, h_g, H2O, C2H5OH, CO2, O2, N2, CH4, C3H8, CO, grease]
    let y_dry = 1.0 - y_h2o;
    v.push(p_atm);
    v.push(1_009.0 * (t_g - 298.15));
    v.extend_from_slice(&[
        y_h2o,
        0.0,
        0.0005 * y_dry,
        0.2315 * y_dry,
        0.7680 * y_dry,
        0.0,
        0.0,
        0.0,
        0.0,
    ]);
    if let Some(a) = aw {
        v.push(a);
    }
    v
}

#[test]
fn g1_flat_plate_chilton_colburn_stefan_evaporation_matches_analytical_benchmark() {
    let cfg = flat_plate_laminar_config(true, 0.98);
    let iface = ConvectionEvaporationInterface::new(cfg).expect("valid flat-plate interface");

    // Verify exact flat-plate laminar Blasius-Pohlhausen Nu = 0.664 Re^(1/2) Pr^(1/3)
    // and Chilton-Colburn Sh / Nu = (Sc / Pr)^(1/3).
    let nu_exact = 0.664 * det::sqrt(5.0e4) * det::pow(0.705, 1.0 / 3.0);
    assert!((iface.nusselt() - nu_exact).abs() <= 1.0e-12 * nu_exact);
    let pr = cfg.gas_viscosity_pa_s * cfg.gas_cp_j_kg_k / cfg.gas_conductivity_w_m_k;
    let sc = cfg.gas_viscosity_pa_s / (cfg.gas_density_kg_m3 * cfg.binary_diffusivity_m2_s);
    let sh_exact = nu_exact * det::pow(sc / pr, 1.0 / 3.0);
    assert!((iface.sherwood() - sh_exact).abs() <= 1.0e-12 * sh_exact);
    let hm_exact = sh_exact * cfg.binary_diffusivity_m2_s / cfg.characteristic_length_m;
    assert!((iface.h_mass_m_s() - hm_exact).abs() <= 1.0e-12 * hm_exact);

    // Evaluate coupled sensible + Stefan evaporation at T_s = 340 K, T_g = 420 K, sea level.
    let t_s = 340.0;
    let t_g = 420.0;
    let p_atm = 101_325.0;
    let p_v_inf = 2_500.0;
    let aw = 0.96;
    let rep = iface
        .evaluate_point(t_s, t_g, p_atm, p_v_inf, aw)
        .expect("sub-boiling evaluation");

    let (p_sat, _) = water_saturation_pressure_and_derivative(t_s).expect("p_sat");
    let t_f = 0.5 * (t_s + t_g);
    let j_exact = hm_exact
        * (H2O_MOLAR_MASS_KG_MOL / MOLAR_GAS_CONSTANT)
        * (p_atm / t_f)
        * det::ln((p_atm - p_v_inf) / (p_atm - aw * p_sat));
    let m_dot_exact = cfg.area_m2 * j_exact;
    assert!(
        (rep.mass_rate_kg_s - m_dot_exact).abs() <= 1.0e-8 * m_dot_exact.abs(),
        "Stefan mass rate mismatch: got {}, exact {}",
        rep.mass_rate_kg_s,
        m_dot_exact
    );
    assert!(
        rep.mass_rate_kg_s > 0.0,
        "wet 340 K surface must evaporate into dry 420 K air"
    );
    assert!(
        rep.sensible_heat_w < 0.0,
        "hot 420 K air heats 340 K surface sensibly"
    );
    assert!(
        rep.latent_heat_w > 0.0,
        "evaporation removes latent heat from surface"
    );

    // Single-counted latent heat closure across all 4 power/stream ports:
    let net_power = rep.surface_heat_in_w
        + rep.gas_heat_in_w
        + rep.liquid_enthalpy_in_w
        + rep.gas_enthalpy_in_w;
    let scale = rep.liquid_enthalpy_in_w.abs() + rep.gas_enthalpy_in_w.abs();
    assert!(
        net_power.abs() <= 1.0e-13 * scale,
        "exact enthalpy closure defect {net_power:e}"
    );
    assert!(rep.entropy_generation_rate_w_k > 0.0);

    // Lower surface a_w reduces evaporation monotonically.
    let rep_drier = iface
        .evaluate_point(t_s, t_g, p_atm, p_v_inf, 0.55)
        .expect("drier crust");
    assert!(rep_drier.mass_rate_kg_s < rep.mass_rate_kg_s);
}

#[test]
fn g0_component_conformance_conservation_and_codec() {
    let cfg = flat_plate_laminar_config(true, 0.95);
    let iface = ConvectionEvaporationInterface::new(cfg).expect("interface");
    let inputs = build_inputs(340.0, 410.0, 101_325.0, 0.015, Some(0.95));

    with_cx(|cx| {
        let case = Case {
            state: &(),
            stale: &(),
            dt_s: 1.5,
            inputs: &inputs,
        };
        let Observed::Stepped {
            receipt,
            audit,
            outputs,
        } = check_component(&iface, &case, cx)
            .expect("check_component passes full energy+mass+H2O audit")
        else {
            panic!("expected Stepped");
        };
        assert!(receipt.entropy_generated_j_per_k > 0.0);
        assert!(audit.balance_defect_j.abs() <= receipt.energy_tolerance_j);

        // Verify liquid and gas stream enthalpy jump equals exact h_fg(340 K) without double counting.
        let m_dot = outputs[2];
        let h_l_rate = outputs[3];
        let h_g_rate = outputs[13];
        let h_fg = water_vapor_enthalpy_janaf_j_kg(340.0) - water_liquid_enthalpy_janaf_j_kg(340.0);
        assert!(((h_l_rate + h_g_rate) + m_dot * h_fg).abs() <= 1.0e-10 * h_g_rate.abs());

        let mut words = Vec::new();
        assert!(iface.encode_state(&(), &mut words));
        assert!(words.is_empty());
        assert_eq!(iface.decode_state(&words), Some(()));
        assert_eq!(iface.decode_state(&[42]), None);
        let mut id_a = Vec::new();
        let mut id_b = Vec::new();
        iface.identity_words(&mut id_a);
        iface.identity_words(&mut id_b);
        assert_eq!(id_a, id_b);
        assert!(!id_a.is_empty());
    });
}

#[test]
fn g0_scaled_port_tangent_jvp_and_vjp_adjoint_checks() {
    let cfg = flat_plate_laminar_config(true, 0.95);
    let iface = ConvectionEvaporationInterface::new(cfg).expect("interface");
    let inputs = build_inputs(340.0, 410.0, 101_325.0, 0.015, Some(0.95));
    let out_len = 23_usize;

    with_cx(|cx| {
        let active_coords = [0_usize, 1, 12, 14, 16, 17, 18, 23];
        for &col in &active_coords {
            let h = if (14..23).contains(&col) {
                (1.0e-5 * inputs[col].abs().max(1.0e-2)).min(5.0e-7)
            } else {
                1.0e-5 * inputs[col].abs().max(1.0e-2)
            };
            let mut plus = inputs.clone();
            let mut minus = inputs.clone();
            plus[col] += h;
            minus[col] -= h;

            let mut out_p = vec![0.0; out_len];
            let mut out_m = vec![0.0; out_len];
            iface
                .propose(&(), 1.5, &plus, &mut (), &mut out_p, cx)
                .expect("plus");
            iface
                .propose(&(), 1.5, &minus, &mut (), &mut out_m, cx)
                .expect("minus");

            let mut d_in = vec![0.0; inputs.len()];
            d_in[col] = 1.0;
            let mut d_out = vec![0.0; out_len];
            iface
                .jvp(&(), 1.5, &inputs, &d_in, &mut d_out, cx)
                .expect("jvp");

            for row in 0..out_len {
                let fd = (out_p[row] - out_m[row]) / (2.0 * h);
                let scale = fd.abs().max(d_out[row].abs()).max(1.0);
                assert!(
                    (fd - d_out[row]).abs() <= 1.0e-6 * scale,
                    "JVP mismatch at col={col}, row={row}: fd={fd:e}, jvp={:e}",
                    d_out[row]
                );
            }
        }

        // Adjoint dot-product check: <bar_out, J * d_in> == <J^T * bar_out, d_in>.
        let d_in: Vec<f64> = (0..inputs.len())
            .map(|i| {
                if active_coords.contains(&i) {
                    0.37 * ((i as f64) + 1.0)
                } else {
                    0.0
                }
            })
            .collect();
        let bar_out: Vec<f64> = (0..out_len).map(|i| -0.21 * ((i as f64) + 1.0)).collect();
        let mut j_d = vec![0.0; out_len];
        let mut jt_bar = vec![0.0; inputs.len()];
        iface
            .jvp(&(), 1.5, &inputs, &d_in, &mut j_d, cx)
            .expect("jvp dot");
        iface
            .vjp(&(), 1.5, &inputs, &bar_out, &mut jt_bar, cx)
            .expect("vjp dot");
        let lhs: f64 = bar_out.iter().zip(&j_d).map(|(&a, &b)| a * b).sum();
        let rhs: f64 = jt_bar.iter().zip(&d_in).map(|(&a, &b)| a * b).sum();
        assert!(
            (lhs - rhs).abs() <= 1.0e-12 * lhs.abs().max(rhs.abs()).max(1.0),
            "VJP/JVP adjoint mismatch: lhs={lhs:e}, rhs={rhs:e}"
        );
    });
}

#[test]
fn single_source_boiling_threshold_refusal_at_sea_level_and_denver_83_4_kpa() {
    let sea_level_pa = 101_325.0;
    let denver_pa = 83_400.0;

    let t_boil_sea = water_boiling_temperature_k(sea_level_pa).expect("sea-level T_sat");
    let t_boil_denver = water_boiling_temperature_k(denver_pa).expect("Denver T_sat");
    assert!(
        (t_boil_sea - 373.124).abs() < 0.05,
        "sea level T_sat={t_boil_sea}"
    );
    assert!(
        t_boil_denver > 367.5 && t_boil_denver < 368.1,
        "Denver 83.4 kPa T_sat must be ~367.8 K (94.65 C), got {t_boil_denver}"
    );

    // Fuller diffusivity increases at lower Denver ambient pressure.
    let d_sea = water_air_diffusivity_m2_s(350.0, sea_level_pa).expect("D sea");
    let d_denver = water_air_diffusivity_m2_s(350.0, denver_pa).expect("D Denver");
    assert!(d_denver > 1.20 * d_sea);

    let cfg = flat_plate_laminar_config(false, 0.99);
    let iface = ConvectionEvaporationInterface::new(cfg).expect("interface");

    with_cx(|cx| {
        // At 369.0 K (95.85 C): strictly sub-boiling at sea level, MUST REFUSE in Denver (83.4 kPa)!
        let in_sea = build_inputs(369.0, 410.0, sea_level_pa, 0.015, None);
        let in_denver = build_inputs(369.0, 410.0, denver_pa, 0.015, None);
        let mut out = vec![0.0; 23];

        assert!(matches!(
            iface.propose(&(), 1.0, &in_sea, &mut (), &mut out, cx),
            Ok(Proposal::Step(_))
        ));
        assert!(matches!(
            iface.propose(&(), 1.0, &in_denver, &mut (), &mut out, cx),
            Err(ConvEvapError::BoilingThresholdExceeded {
                surface_temp_k,
                ambient_pressure_pa,
                ..
            }) if (surface_temp_k - 369.0).abs() < 1e-12 && (ambient_pressure_pa - denver_pa).abs() < 1e-12
        ));

        // At 374.0 K (100.85 C): MUST REFUSE at sea level too!
        let in_sea_boil = build_inputs(374.0, 420.0, sea_level_pa, 0.015, None);
        assert!(matches!(
            iface.propose(&(), 1.0, &in_sea_boil, &mut (), &mut out, cx),
            Err(ConvEvapError::BoilingThresholdExceeded { .. })
        ));

        // Planted negative: out-of-domain correlation inputs refuse cleanly at construction.
        let mut bad_cfg = cfg;
        bad_cfg.correlation_inputs = CorrelationInputs::forced(1.0e8, 0.705); // Re > laminar flat-plate max 5e5
        assert!(matches!(
            ConvectionEvaporationInterface::new(bad_cfg),
            Err(ConvEvapError::Correlation(_))
        ));
    });
}

#[test]
fn g1_port_tangent_jvp_and_saturation_derivative_pass_order_two_gate() {
    // 1. Wagner saturation-pressure derivative dP_sat/dT vs central-FD O(h^2) truncation ladder.
    let t0 = 342.0_f64;
    let (_, dp_dt_exact) = water_saturation_pressure_and_derivative(t0).expect("p_sat(342 K)");
    let hs_t = vec![4.0_f64, 2.0, 1.0, 0.5];
    let psat_errs: Vec<f64> = hs_t
        .iter()
        .map(|&h| {
            let (p_plus, _) = water_saturation_pressure_and_derivative(t0 + h).expect("p+");
            let (p_minus, _) = water_saturation_pressure_and_derivative(t0 - h).expect("p-");
            let fd = (p_plus - p_minus) / (2.0 * h);
            (fd - dp_dt_exact).abs()
        })
        .collect();
    let psat_ladder = RefinementLadder::new(hs_t, psat_errs).expect("psat ladder");
    let psat_verdict = OrderGate { theoretical: 2.0 }
        .check(
            "fs_convection::water_saturation_pressure_derivative_central_fd",
            LadderSide::Primal,
            &psat_ladder,
        )
        .expect("Wagner dP_sat/dT central-FD must converge at O(h^2)");
    assert!((psat_verdict.fit.observed - 2.0).abs() <= 0.05, "{psat_verdict:?}");
    let psat_jsonl = psat_verdict.json_line(true);
    assert!(psat_jsonl.contains("\"pass\":true"));
    println!("{psat_jsonl}");
    assert!(
        OrderGate { theoretical: 3.0 }
            .check(
                "fs_convection::water_saturation_pressure_derivative_neg3",
                LadderSide::Primal,
                &psat_ladder,
            )
            .is_err()
    );

    // 2. PortTangent::jvp along mixed perturbation across [T_s, T_g, a_w] vs central-FD O(h^2).
    let cfg = flat_plate_laminar_config(true, 0.92);
    let iface = ConvectionEvaporationInterface::new(cfg).expect("interface");
    let base = build_inputs(338.0, 415.0, 101_325.0, 0.014, Some(0.92));
    let mut dir = vec![0.0_f64; base.len()];
    dir[0] = 1.0; // dT_s = 1 K
    dir[1] = -0.6; // dT_g = -0.6 K
    dir[23] = 0.015; // da_w = 0.015

    with_cx(|cx| {
        let mut jvp_exact = vec![0.0_f64; 23];
        iface
            .jvp(&(), 1.0, &base, &dir, &mut jvp_exact, cx)
            .expect("jvp");

        let hs = vec![2.0_f64, 1.0, 0.5, 0.25];
        let jvp_errs: Vec<f64> = hs
            .iter()
            .map(|&h| {
                let plus: Vec<f64> = base.iter().zip(&dir).map(|(&x, &d)| x + h * d).collect();
                let minus: Vec<f64> = base.iter().zip(&dir).map(|(&x, &d)| x - h * d).collect();
                let mut out_p = vec![0.0_f64; 23];
                let mut out_m = vec![0.0_f64; 23];
                iface
                    .propose(&(), 1.0, &plus, &mut (), &mut out_p, cx)
                    .expect("plus");
                iface
                    .propose(&(), 1.0, &minus, &mut (), &mut out_m, cx)
                    .expect("minus");
                let mut err_l2_sq = 0.0_f64;
                for row in 0..23 {
                    let fd = (out_p[row] - out_m[row]) / (2.0 * h);
                    let diff = fd - jvp_exact[row];
                    err_l2_sq += diff * diff;
                }
                det::sqrt(err_l2_sq)
            })
            .collect();
        let jvp_ladder = RefinementLadder::new(hs, jvp_errs).expect("jvp ladder");
        let jvp_verdict = OrderGate { theoretical: 2.0 }
            .check(
                "fs_convection::ConvectionEvaporationInterface::jvp_central_fd",
                LadderSide::Primal,
                &jvp_ladder,
            )
            .expect("PortTangent::jvp central-FD must converge at O(h^2)");
        assert!((jvp_verdict.fit.observed - 2.0).abs() <= 0.05, "{jvp_verdict:?}");
        let jvp_jsonl = jvp_verdict.json_line(true);
        assert!(jvp_jsonl.contains("\"pass\":true"));
        println!("{jvp_jsonl}");
    });
}

#[test]
fn g1_conv_evap_trajectory_quadrature_midpoint_order_two_and_zoh_order_one() {
    let cfg = flat_plate_laminar_config(true, 0.92);
    let iface = ConvectionEvaporationInterface::new(cfg).expect("interface");
    let t_end = 1.0_f64;
    let p_atm = 101_325.0_f64;
    let y_h2o = 0.015_f64;
    let t_g = 415.0_f64;
    let aw = 0.92_f64;

    let temp_s = |t: f64| -> f64 { 335.0 + 12.0 * det::sin(2.0 * t) };

    // High-accuracy reference integral of [surface_heat_in_w, mass_rate_kg_s] over [0, 1]
    // using composite 4-point Gauss-Legendre on 64 subintervals (machine-precision oracle).
    const GL4_X: [f64; 4] = [
        -0.861_136_311_594_052_6,
        -0.339_981_043_584_856_26,
        0.339_981_043_584_856_26,
        0.861_136_311_594_052_6,
    ];
    const GL4_W: [f64; 4] = [
        0.347_854_845_137_453_85,
        0.652_145_154_862_546_1,
        0.652_145_154_862_546_1,
        0.347_854_845_137_453_85,
    ];
    let mut ref_heat_j = 0.0_f64;
    let mut ref_mass_kg = 0.0_f64;
    with_cx(|cx| {
        let mut out = vec![0.0_f64; 23];
        let panels = 64_usize;
        let dp = t_end / panels as f64;
        for k in 0..panels {
            let t0 = k as f64 * dp;
            for (&xi, &wi) in GL4_X.iter().zip(&GL4_W) {
                let t = t0 + 0.5 * dp * (1.0 + xi);
                let inp = build_inputs(temp_s(t), t_g, p_atm, y_h2o, Some(aw));
                iface
                    .propose(&(), 1.0, &inp, &mut (), &mut out, cx)
                    .expect("gl4");
                ref_heat_j += 0.5 * dp * wi * out[0];
                ref_mass_kg += 0.5 * dp * wi * out[2];
            }
        }

        let steps_list = [8_usize, 16, 32, 64];
        let mut dts = Vec::with_capacity(steps_list.len());
        let mut mid_errs = Vec::with_capacity(steps_list.len());
        let mut zoh_errs = Vec::with_capacity(steps_list.len());
        for &steps in &steps_list {
            let dt = t_end / steps as f64;
            let (mut q_mid, mut m_mid) = (0.0_f64, 0.0_f64);
            let (mut q_zoh, mut m_zoh) = (0.0_f64, 0.0_f64);
            for s in 0..steps {
                let t_left = s as f64 * dt;
                let t_mid = (s as f64 + 0.5) * dt;
                let inp_mid = build_inputs(temp_s(t_mid), t_g, p_atm, y_h2o, Some(aw));
                iface
                    .propose(&(), dt, &inp_mid, &mut (), &mut out, cx)
                    .expect("mid");
                q_mid += dt * out[0];
                m_mid += dt * out[2];

                let inp_left = build_inputs(temp_s(t_left), t_g, p_atm, y_h2o, Some(aw));
                iface
                    .propose(&(), dt, &inp_left, &mut (), &mut out, cx)
                    .expect("zoh");
                q_zoh += dt * out[0];
                m_zoh += dt * out[2];
            }
            let rel_mid = ((q_mid - ref_heat_j) / ref_heat_j)
                .hypot((m_mid - ref_mass_kg) / ref_mass_kg);
            let rel_zoh = ((q_zoh - ref_heat_j) / ref_heat_j)
                .hypot((m_zoh - ref_mass_kg) / ref_mass_kg);
            dts.push(dt);
            mid_errs.push(rel_mid);
            zoh_errs.push(rel_zoh);
        }

        let mid_ladder = RefinementLadder::new(dts.clone(), mid_errs).expect("mid ladder");
        let mid_verdict = OrderGate { theoretical: 2.0 }
            .check(
                "fs_convection::ConvectionEvaporationInterface::midpoint_flux",
                LadderSide::Primal,
                &mid_ladder,
            )
            .expect("midpoint verdict");
        assert!((mid_verdict.fit.observed - 2.0).abs() <= 0.05, "{mid_verdict:?}");
        let mid_jsonl = mid_verdict.json_line(true);
        assert!(mid_jsonl.contains("\"pass\":true"));
        println!("{mid_jsonl}");

        let zoh_ladder = RefinementLadder::new(dts, zoh_errs).expect("zoh ladder");
        let zoh_verdict = OrderGate { theoretical: 1.0 }
            .check(
                "fs_convection::ConvectionEvaporationInterface::zoh_flux",
                LadderSide::Primal,
                &zoh_ladder,
            )
            .expect("zoh verdict");
        assert!((zoh_verdict.fit.observed - 1.0).abs() <= 0.05, "{zoh_verdict:?}");
        let zoh_jsonl = zoh_verdict.json_line(true);
        assert!(zoh_jsonl.contains("\"pass\":true"));
        println!("{zoh_jsonl}");
    });
}
