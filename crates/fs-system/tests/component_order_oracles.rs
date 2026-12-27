//! Closed-form and law-point convergence order oracles for all kernel
//! Components and registry oracle-table enforcement
//! (`frankensim-rc-1109-root-3gc12.14.1`).
//!
//! Every test routes through `fs_ports::component::conformance::check_temporal_order`
//! or `fs_mms::{RefinementLadder, OrderGate}` and emits canonical JSONL
//! (`OrderVerdict::json_line`).

#![deny(unsafe_code)]

use core::f64::consts::PI;
use std::collections::BTreeSet;
use std::path::Path;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_evidence::ValidityDomain;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey,
    PropertyValue, Provenance, UncertaintyModel,
};
use fs_ports::PortKind;
use fs_ports::component::conformance::{
    LadderSide, OrderGate, OrderVerdict, RefinementLadder, check_temporal_order,
};
use fs_ports::component::{Class, Component, PortRole, PortSpec, Proposal, Receipt};
use fs_qty::{Dims, QtyAny};
use fs_scenario::assembly::draft::{
    DraftAssembly, DraftAssemblyInput, DraftEnvironment, DraftGeometrySource, DraftPartDecl,
    DraftPartKind, FidelityErrorBudget, FidelityPolicy, FidelityRung, PhysicsDomain,
    PrimitiveShape, StepPolicy, TimePlan, TimeScheme,
};
use fs_scenario::assembly::{MaterialRef, ReferenceState};
use fs_scenario::{EntityCatalog, EntityDeclaration, Environment, FrameId, Scenario};
use fs_system::elements::{
    Admittance, Conductance, ConductanceMatrix, ControlledSource, ControllerState, Damper,
    Escapement, EscapementParams, EscapementState, FlowSource, Force, GapField, GapFieldState,
    GasVolume, HeatCapacity, HeatNode, Heater, IdealSwitch, LookupSignal, LumpedChainBank,
    LumpedChainState, Mass, ModalBank, ModalBankState, Motion, MultiportInertia, Pose, PoseGap,
    Restriction, SampledController, SignalLimiter, Slider, Slip, SourceAccount, Spring, Storage,
    Waveform,
};
use fs_system::{
    CardStore, ComponentOracleRow, ComponentOracleTable, LoweredPartOutput, LoweringError,
    LoweringRegistry, OracleKind, PartLoweringKey, ProvenanceRecorder, RouteTemperature,
    SystemBuilder, canonical_component_name, heat_sink, try_register_kernel_defaults,
};

const ORDER_TOL: f64 = 0.2;

fn with_cx<R>(seed: u64, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let key = StreamKey {
            seed,
            kernel_id: 141,
            tile: 0,
            iteration: 0,
        };
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        f(&cx)
    })
}

fn gate_and_log(
    component: &str,
    case: &str,
    expected_order: f64,
    hs: Vec<f64>,
    errors: Vec<f64>,
) -> OrderVerdict {
    let ladder = RefinementLadder::new(hs, errors).expect("strictly refining ladder");
    let verdict = OrderGate {
        theoretical: expected_order,
    }
    .check(case, LadderSide::Primal, &ladder)
    .expect("order gate must pass");
    println!("{}", verdict.json_line(true));
    println!(
        "{{\"oracle_row\":\"{component}\",\"case\":\"{case}\",\"expected\":{expected_order:.6},\"observed\":{:.6},\"tol\":{ORDER_TOL:.6}}}",
        verdict.fit.observed
    );
    verdict
}

fn log_temporal(component: &str, case: &str, verdict: &OrderVerdict) {
    println!("{}", verdict.json_line(true));
    println!(
        "{{\"oracle_row\":\"{component}\",\"case\":\"{case}\",\"expected\":{:.6},\"observed\":{:.6},\"tol\":{ORDER_TOL:.6}}}",
        verdict.theoretical, verdict.fit.observed
    );
}

#[test]
fn mass_harmonic_forcing_temporal_order() {
    let name = canonical_component_name::<Mass>();
    assert_eq!(name, "fs_system::elements::Mass");
    let m = 2.5;
    let f0 = 3.0;
    let omega = 2.0 * PI * 1.25;
    let horizon = 0.4;
    let v0 = 0.3;
    let x0 = -0.1;
    let comp = Mass::new(m).expect("mass");
    let init = Motion {
        position_m: x0,
        velocity_m_s: v0,
    };

    // Exact closed form for m x'' = f0 cos(omega t):
    // v(t) = v0 + (f0 / (m omega)) sin(omega t)
    // x(t) = x0 + v0 t + (f0 / (m omega^2)) (1 - cos(omega t))
    let exact = |t: f64| -> (f64, f64) {
        let v = v0 + (f0 / (m * omega)) * (omega * t).sin();
        let x = x0 + v0 * t + (f0 / (m * omega * omega)) * (1.0 - (omega * t).cos());
        (x, v)
    };

    let report = with_cx(1, |cx| {
        check_temporal_order(
            &comp,
            "mass-harmonic-forcing",
            &init,
            horizon,
            &[16, 32, 64, 128],
            2.0,
            |t, dt, inputs| {
                inputs[0] = f0 * (omega * (t + 0.5 * dt)).cos();
            },
            |state, t| {
                let (xe, ve) = exact(t);
                (state.position_m - xe).hypot(state.velocity_m_s - ve)
            },
            cx,
        )
    })
    .expect("mass midpoint forcing must converge at 2nd order");
    log_temporal(&name, "mass-harmonic-forcing", &report.verdict);

    // Negative control: order-3 gate must reject the 2nd-order integrator.
    let neg = with_cx(2, |cx| {
        check_temporal_order(
            &comp,
            "mass-harmonic-neg-order3",
            &init,
            horizon,
            &[16, 32, 64, 128],
            3.0,
            |t, dt, inputs| {
                inputs[0] = f0 * (omega * (t + 0.5 * dt)).cos();
            },
            |state, t| {
                let (xe, ve) = exact(t);
                (state.position_m - xe).hypot(state.velocity_m_s - ve)
            },
            cx,
        )
    });
    assert!(neg.is_err(), "order-3 gate must refuse a 2nd-order rule");
}

#[test]
fn spring_nonlinear_harmonic_temporal_order() {
    let name = canonical_component_name::<Spring>();
    assert_eq!(name, "fs_system::elements::Spring");
    let comp = Spring::new(120.0, 45.0).expect("cubic spring");
    let v0 = 0.8;
    let omega = 2.0 * PI * 1.1;
    let horizon = 0.35;
    let e0 = 0.05;
    // Port inputs are (v_a, v_b) with extension rate de/dt = v_a - v_b.
    let exact_ext = |t: f64| e0 + (v0 / omega) * (1.0 - (omega * t).cos());

    let report = with_cx(3, |cx| {
        check_temporal_order(
            &comp,
            "spring-cubic-harmonic",
            &e0,
            horizon,
            &[16, 32, 64, 128],
            2.0,
            |t, dt, inputs| {
                inputs[0] = v0 * (omega * (t + 0.5 * dt)).sin();
                inputs[1] = 0.0;
            },
            |&ext, t| (ext - exact_ext(t)).abs(),
            cx,
        )
    })
    .expect("spring must converge at 2nd order");
    log_temporal(&name, "spring-cubic-harmonic", &report.verdict);
}

#[test]
fn damper_exponential_decay_and_heat_order() {
    let name = canonical_component_name::<Damper>();
    assert_eq!(name, "fs_system::elements::Damper");
    let m: f64 = 1.5;
    let c: f64 = 3.0;
    let v0: f64 = 2.4;
    let horizon: f64 = 0.5;
    let v_exact = v0 * (-c * horizon / m).exp();
    let heat_exact = 0.5 * m * (v0 * v0 - v_exact * v_exact);

    let mut dts = Vec::new();
    let mut errs = Vec::new();
    for steps in [16_usize, 32, 64, 128] {
        let dt = horizon / (steps as f64);
        let mut b = SystemBuilder::new();
        let mass = b
            .add_with_tangent_and_stage_residual(
                "m",
                Mass::new(m).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: v0,
                },
            )
            .unwrap();
        let damp = b
            .add_with_tangent_and_stage_residual("d", Damper::new(c).unwrap(), ())
            .unwrap();
        let sink = b
            .add_with_tangent_and_stage_residual("s", HeatCapacity::new(1000.0).unwrap(), 300.0)
            .unwrap();
        let mp = b.port(mass, "p").unwrap();
        let da = b.port(damp, "a").unwrap();
        let db = b.port(damp, "b").unwrap();
        let dh = b.port(damp, "heat").unwrap();
        let sp = b.port(sink, "heat").unwrap();
        b.common_flow(mp, &[da]).unwrap();
        b.boundary(db, Box::new(|_, _, out| out[0] = 0.0)).unwrap();
        b.heat_route(dh, &[(sp, 1.0)], None, RouteTemperature::Fixed(300.0))
            .unwrap();
        let mut sys = b.seal().unwrap();
        with_cx(4, |cx| {
            for _ in 0..steps {
                sys.step(dt, cx).expect("step");
            }
        });
        let v = sys.state::<Motion>(mass).unwrap().velocity_m_s;
        let q = 1000.0 * (*sys.state::<f64>(sink).unwrap() - 300.0);
        dts.push(dt);
        errs.push((v - v_exact).hypot(q - heat_exact));
    }
    gate_and_log(&name, "damper-exponential-decay", 2.0, dts, errs);
}

#[test]
fn heat_capacity_harmonic_heating_order() {
    let name = canonical_component_name::<HeatCapacity>();
    assert_eq!(name, "fs_system::elements::HeatCapacity");
    let c_th = 42.0;
    let q0 = 15.0;
    let omega = 2.0 * PI * 0.9;
    let t0 = 300.0;
    let horizon = 0.6;
    let comp = HeatCapacity::new(c_th).unwrap();
    let exact = |t: f64| t0 + (q0 / (c_th * omega)) * (1.0 - (omega * t).cos());

    let report = with_cx(5, |cx| {
        check_temporal_order(
            &comp,
            "heat-capacity-harmonic",
            &t0,
            horizon,
            &[16, 32, 64, 128],
            2.0,
            |t, dt, inputs| {
                inputs[0] = q0 * (omega * (t + 0.5 * dt)).sin();
            },
            |&temp, t| (temp - exact(t)).abs(),
            cx,
        )
    })
    .expect("heat capacity midpoint heating must converge at 2nd order");
    log_temporal(&name, "heat-capacity-harmonic", &report.verdict);
}

#[cfg(feature = "slices")]
#[test]
fn modulated_conductance_temperature_difference_order() {
    use fs_thermal::facility::ModulatedConductance;

    let name = canonical_component_name::<ModulatedConductance>();
    // With finite unequal capacities the difference alone obeys dD/dt = -k D.
    let (c1, c2, g, u, horizon) = (500.0_f64, 300.0_f64, 25.0_f64, 0.6_f64, 10.0_f64);
    let exact = 150.0 * (-g * u * (1.0 / c1 + 1.0 / c2) * horizon).exp();
    let mut widths = Vec::new();
    let mut errors = Vec::new();
    for steps in [8, 16, 32, 64] {
        let dt = horizon / f64::from(steps);
        let mut b = SystemBuilder::new();
        let hot = b
            .add_with_tangent("hot", HeatCapacity::new(c1).unwrap(), 450.0)
            .unwrap();
        let cold = b
            .add_with_tangent("cold", HeatCapacity::new(c2).unwrap(), 300.0)
            .unwrap();
        let link = b
            .add_with_tangent("link", ModulatedConductance::new(g).unwrap(), ())
            .unwrap();
        for (body, port) in [(hot, "a"), (cold, "b")] {
            b.bond(b.port(body, "heat").unwrap(), b.port(link, port).unwrap())
                .unwrap();
        }
        b.boundary(
            b.port(link, "u").unwrap(),
            Box::new(move |_, _, v| v[0] = u),
        )
        .unwrap();
        let mut system = b.seal().unwrap();
        assert!(system.guess(system.port(link, "a").unwrap(), &[450.0]));
        assert!(system.guess(system.port(link, "b").unwrap(), &[300.0]));
        with_cx(61, |cx| {
            for _ in 0..steps {
                system.step(dt, cx).unwrap();
            }
        });
        let diff = system.state::<f64>(hot).unwrap() - system.state::<f64>(cold).unwrap();
        if steps == 64 {
            let wrong = 150.0 * (-1.01 * g * u * (1.0 / c1 + 1.0 / c2) * horizon).exp();
            assert!(
                (diff - wrong).abs() > 0.001,
                "failed to discriminate a 1% conductance error"
            );
        }
        widths.push(dt);
        errors.push((diff - exact).abs());
    }
    println!("{name} T={horizon}s D={exact}K dt={widths:?} errors={errors:?}");
    assert!(errors[3] < 0.001, "{errors:?}");
    let verdict = gate_and_log(&name, "modulated thermal decay", 2.0, widths, errors);
    let table = ComponentOracleTable::tracked_defaults();
    let row = table
        .require_validated_type::<ModulatedConductance>()
        .unwrap();
    assert!((verdict.fit.observed - row.observed_order).abs() < 1e-5);
}

#[test]
fn thermal_conductance_two_body_relaxation_order() {
    let name = canonical_component_name::<Conductance>();
    assert_eq!(name, "fs_system::elements::Conductance");
    let (c1, c2, g): (f64, f64, f64) = (10.0, 25.0, 6.0);
    let (t1_0, t2_0): (f64, f64) = (400.0, 300.0);
    let horizon: f64 = 1.0;
    let rate = g * (1.0 / c1 + 1.0 / c2);
    let dt0 = t1_0 - t2_0;
    let dt_exact = dt0 * (-rate * horizon).exp();
    let t_eq = (c1 * t1_0 + c2 * t2_0) / (c1 + c2);
    let t1_exact = t_eq + (c2 / (c1 + c2)) * dt_exact;

    let mut dts = Vec::new();
    let mut errs = Vec::new();
    for steps in [16_usize, 32, 64, 128] {
        let dt = horizon / (steps as f64);
        let mut b = SystemBuilder::new();
        let n1 = b
            .add_with_tangent_and_stage_residual("b1", HeatCapacity::new(c1).unwrap(), t1_0)
            .unwrap();
        let n2 = b
            .add_with_tangent_and_stage_residual("b2", HeatCapacity::new(c2).unwrap(), t2_0)
            .unwrap();
        let nc = b
            .add_with_tangent_and_stage_residual("g", Conductance::new(g).unwrap(), ())
            .unwrap();
        let p1 = b.port(n1, "heat").unwrap();
        let p2 = b.port(n2, "heat").unwrap();
        let ga = b.port(nc, "a").unwrap();
        let gb = b.port(nc, "b").unwrap();
        b.bond(p1, ga).unwrap();
        b.bond(p2, gb).unwrap();
        let mut sys = b.seal().unwrap();
        let _ = sys.guess(ga, &[t1_0]);
        let _ = sys.guess(gb, &[t2_0]);
        with_cx(6, |cx| {
            for _ in 0..steps {
                sys.step(dt, cx).expect("step");
            }
        });
        let t1 = *sys.state::<f64>(n1).unwrap();
        dts.push(dt);
        errs.push((t1 - t1_exact).abs());
    }
    gate_and_log(&name, "conductance-two-body-relaxation", 2.0, dts, errs);
}

#[test]
fn conductance_matrix_gray_radiation_order() {
    let name = canonical_component_name::<ConductanceMatrix>();
    assert_eq!(
        name,
        "fs_system::elements::conductance_matrix::ConductanceMatrix"
    );
    let area = 0.25;
    let (eps_a, eps_b) = (0.8, 0.6);
    let sigma = 5.670_374_419e-8;
    let k_rad = sigma * area / (1.0 / eps_a + 1.0 / eps_b - 1.0);
    let rad = ConductanceMatrix::gray_radiation(area, [eps_a, eps_b]).unwrap();

    // Exact Stefan-Boltzmann law point check.
    let (ta_p, tb_p) = (600.0, 300.0);
    let mut out = [0.0; 2];
    with_cx(7, |cx| {
        let mut unit = ();
        let p = rad
            .propose(&(), 1.0, &[ta_p, tb_p], &mut unit, &mut out, cx)
            .expect("gray radiation propose");
        assert!(matches!(p, Proposal::Step(_)));
    });
    let q_law = k_rad * (ta_p.powi(4) - tb_p.powi(4));
    assert!(
        (out[0] - q_law).abs() <= 1.0e-11 * q_law.abs(),
        "Stefan-Boltzmann law point mismatch: {} vs {q_law}",
        out[0]
    );
    assert!((out[0] + out[1]).abs() <= 1.0e-12 * q_law.abs());

    // Closed-form cooling of body A (C = 2.0 J/K, T0 = 900 K) radiating to a
    // fixed bath T_b = 300 K:
    // C dT/dt = -k_rad (T^4 - T_b^4)
    // Exact integral: F(T) - F(T0) = -(4 k_rad T_b^3 / C) * t,
    // where F(T) = ln((T - T_b) / (T + T_b)) - 2 atan(T / T_b).
    let c_th = 2.0_f64;
    let t0 = 900.0_f64;
    let tb = 300.0_f64;
    let horizon = 1.5_f64;
    let antideriv = |t: f64| -> f64 { ((t - tb) / (t + tb)).ln() - 2.0 * (t / tb).atan() };
    let target = antideriv(t0) - (4.0 * k_rad * tb.powi(3) / c_th) * horizon;
    let mut lo = tb + 1.0e-3;
    let mut hi = t0;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if antideriv(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let t_exact = 0.5 * (lo + hi);
    assert!((antideriv(t_exact) - target).abs() <= 1.0e-13);

    let mut dts = Vec::new();
    let mut errs = Vec::new();
    for steps in [16_usize, 32, 64, 128] {
        let dt = horizon / (steps as f64);
        let mut b = SystemBuilder::new();
        let body = b
            .add_with_tangent_and_stage_residual("body", HeatCapacity::new(c_th).unwrap(), t0)
            .unwrap();
        let exch = b
            .add_with_tangent_and_stage_residual(
                "rad",
                ConductanceMatrix::gray_radiation(area, [eps_a, eps_b]).unwrap(),
                (),
            )
            .unwrap();
        let bp = b.port(body, "heat").unwrap();
        let ra = b.port(exch, "a").unwrap();
        let rb = b.port(exch, "b").unwrap();
        b.bond(bp, ra).unwrap();
        b.boundary(rb, Box::new(move |_, _, v| v[0] = tb)).unwrap();
        let mut sys = b.seal().unwrap();
        let _ = sys.guess(ra, &[t0]);
        with_cx(8, |cx| {
            for _ in 0..steps {
                sys.step(dt, cx).expect("rad step");
            }
        });
        let t_num = *sys.state::<f64>(body).unwrap();
        dts.push(dt);
        errs.push((t_num - t_exact).abs());
    }
    gate_and_log(&name, "conductance-matrix-gray-radiation", 2.0, dts, errs);
}

#[test]
#[allow(clippy::too_many_lines)]
fn electrical_rc_and_rlc_storage_admittance_order() {
    let storage_name = canonical_component_name::<Storage>();
    let admit_name = canonical_component_name::<Admittance>();
    assert_eq!(storage_name, "fs_system::elements::Storage");
    assert_eq!(admit_name, "fs_system::elements::Admittance");

    // 1. RC exponential discharge: q(t) = q0 exp(-G t / C), V = q / C.
    let (c_f, g_s, q0): (f64, f64, f64) = (2.0e-3, 0.01, 10.0e-3);
    let horizon_rc: f64 = 0.2;
    let q_rc_exact = q0 * (-g_s * horizon_rc / c_f).exp();
    let mut dts_rc = Vec::new();
    let mut errs_rc = Vec::new();
    for steps in [16_usize, 32, 64, 128] {
        let dt = horizon_rc / (steps as f64);
        let mut b = SystemBuilder::new();
        let cap = b
            .add_with_tangent_and_stage_residual(
                "cap",
                Storage::in_domain(PortKind::ElectricalVoltageCurrent, c_f).unwrap(),
                q0,
            )
            .unwrap();
        let res = b
            .add_with_tangent_and_stage_residual(
                "res",
                Admittance::in_domain(PortKind::ElectricalVoltageCurrent, g_s).unwrap(),
                (),
            )
            .unwrap();
        let cp = b.port(cap, "p").unwrap();
        let ra = b.port(res, "a").unwrap();
        let rb = b.port(res, "b").unwrap();
        let rh = b.port(res, "heat").unwrap();
        b.common_effort(cp, &[ra]).unwrap();
        b.boundary(rb, Box::new(|_, _, v| v[0] = 0.0)).unwrap();
        b.heat_route(
            rh,
            &[],
            Some(heat_sink("amb", 300.0).unwrap()),
            RouteTemperature::Fixed(300.0),
        )
        .unwrap();
        let mut sys = b.seal().unwrap();
        with_cx(9, |cx| {
            for _ in 0..steps {
                sys.step(dt, cx).expect("rc step");
            }
        });
        let q = *sys.state::<f64>(cap).unwrap();
        dts_rc.push(dt);
        errs_rc.push((q - q_rc_exact).abs());
    }
    gate_and_log(&admit_name, "electrical-rc-discharge", 2.0, dts_rc, errs_rc);

    // 2. Parallel RLC underdamped circuit:
    // C dV/dt + G V + I_L = 0, L dI_L/dt = V, V(0) = V0, I_L(0) = 0.
    let (l_h, c_rlc, g_rlc, v0): (f64, f64, f64, f64) = (0.05, 1.0e-3, 0.04, 12.0);
    let alpha = g_rlc / (2.0 * c_rlc);
    let w0_sq = 1.0 / (l_h * c_rlc);
    let wd = (w0_sq - alpha * alpha).sqrt();
    let horizon_rlc: f64 = 0.03;
    let v_rlc_exact = v0
        * (-alpha * horizon_rlc).exp()
        * ((wd * horizon_rlc).cos() - (alpha / wd) * (wd * horizon_rlc).sin());
    let il_rlc_exact = (v0 / (l_h * wd)) * (-alpha * horizon_rlc).exp() * (wd * horizon_rlc).sin();

    let mut dts_rlc = Vec::new();
    let mut errs_rlc = Vec::new();
    for steps in [32_usize, 64, 128, 256] {
        let dt = horizon_rlc / (steps as f64);
        let mut b = SystemBuilder::new();
        let cap = b
            .add_with_tangent_and_stage_residual(
                "cap",
                Storage::in_domain(PortKind::ElectricalVoltageCurrent, c_rlc).unwrap(),
                c_rlc * v0,
            )
            .unwrap();
        let res = b
            .add_with_tangent_and_stage_residual(
                "res",
                Admittance::in_domain(PortKind::ElectricalVoltageCurrent, g_rlc).unwrap(),
                (),
            )
            .unwrap();
        let ind = b
            .add_with_tangent_and_stage_residual(
                "ind",
                Mass::in_domain(PortKind::ElectricalVoltageCurrent, l_h).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: 0.0,
                },
            )
            .unwrap();
        let cp = b.port(cap, "p").unwrap();
        let ra = b.port(res, "a").unwrap();
        let rb = b.port(res, "b").unwrap();
        let rh = b.port(res, "heat").unwrap();
        let ip = b.port(ind, "p").unwrap();
        b.common_effort(cp, &[ra, ip]).unwrap();
        b.boundary(rb, Box::new(|_, _, v| v[0] = 0.0)).unwrap();
        b.heat_route(
            rh,
            &[],
            Some(heat_sink("amb", 300.0).unwrap()),
            RouteTemperature::Fixed(300.0),
        )
        .unwrap();
        let mut sys = b.seal().unwrap();
        with_cx(10, |cx| {
            for _ in 0..steps {
                sys.step(dt, cx).expect("rlc step");
            }
        });
        let v_num = *sys.state::<f64>(cap).unwrap() / c_rlc;
        let il_num = sys.state::<Motion>(ind).unwrap().velocity_m_s;
        dts_rlc.push(dt);
        errs_rlc.push((v_num - v_rlc_exact).hypot(il_num - il_rlc_exact));
    }
    gate_and_log(
        &storage_name,
        "electrical-parallel-rlc",
        2.0,
        dts_rlc,
        errs_rlc,
    );
}

#[test]
fn force_harmonic_drive_order() {
    let name = canonical_component_name::<Force>();
    assert_eq!(name, "fs_system::elements::Force");
    // m dv/dt + c v = F0 sin(omega t), v(0) = 0.
    let (m, c, f0, freq_hz) = (1.2, 2.4, 5.0, 1.5);
    let omega = 2.0 * PI * freq_hz;
    let horizon = 0.4;
    let denom = c * c + (m * omega) * (m * omega);
    let v_exact = (f0 / denom)
        * (c * (omega * horizon).sin() - m * omega * (omega * horizon).cos()
            + m * omega * (-c * horizon / m).exp());

    let mut dts = Vec::new();
    let mut errs = Vec::new();
    for steps in [16_usize, 32, 64, 128] {
        let dt = horizon / (steps as f64);
        let mut b = SystemBuilder::new();
        let mass = b
            .add_with_tangent_and_stage_residual(
                "m",
                Mass::new(m).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: 0.0,
                },
            )
            .unwrap();
        let damp = b
            .add_with_tangent_and_stage_residual("d", Damper::new(c).unwrap(), ())
            .unwrap();
        let force = b
            .add_with_tangent_and_stage_residual(
                "f",
                Force::new(Waveform::sine(f0, freq_hz, 0.0, 0.0).unwrap()),
                SourceAccount::default(),
            )
            .unwrap();
        let mp = b.port(mass, "p").unwrap();
        let da = b.port(damp, "a").unwrap();
        let db = b.port(damp, "b").unwrap();
        let dh = b.port(damp, "heat").unwrap();
        let fp = b.port(force, "p").unwrap();
        b.common_flow(mp, &[da, fp]).unwrap();
        b.boundary(db, Box::new(|_, _, v| v[0] = 0.0)).unwrap();
        b.heat_route(
            dh,
            &[],
            Some(heat_sink("amb", 300.0).unwrap()),
            RouteTemperature::Fixed(300.0),
        )
        .unwrap();
        let mut sys = b.seal().unwrap();
        with_cx(11, |cx| {
            for _ in 0..steps {
                sys.step(dt, cx).expect("force step");
            }
        });
        let v = sys.state::<Motion>(mass).unwrap().velocity_m_s;
        dts.push(dt);
        errs.push((v - v_exact).abs());
    }
    gate_and_log(&name, "force-harmonic-drive", 2.0, dts, errs);
}

#[test]
fn heater_harmonic_thermal_drive_order() {
    let name = canonical_component_name::<Heater>();
    assert_eq!(name, "fs_system::elements::Heater");
    // C dT/dt + G (T - T_amb) = Q_off + Q_amp sin(omega t), T(0) = T_amb.
    let (c_th, g, t_amb, q_off, q_amp, freq_hz) = (10.0, 4.0, 300.0, 20.0, 12.0, 0.8);
    let omega = 2.0 * PI * freq_hz;
    let horizon = 0.7;
    let denom = g * g + (c_th * omega) * (c_th * omega);
    let t_exact = t_amb
        + (q_off / g) * (1.0 - (-g * horizon / c_th).exp())
        + (q_amp / denom)
            * (g * (omega * horizon).sin() - c_th * omega * (omega * horizon).cos()
                + c_th * omega * (-g * horizon / c_th).exp());

    let mut dts = Vec::new();
    let mut errs = Vec::new();
    for steps in [16_usize, 32, 64, 128] {
        let dt = horizon / (steps as f64);
        let mut b = SystemBuilder::new();
        let cap = b
            .add_with_tangent_and_stage_residual("c", HeatCapacity::new(c_th).unwrap(), t_amb)
            .unwrap();
        let cond = b
            .add_with_tangent_and_stage_residual("g", Conductance::new(g).unwrap(), ())
            .unwrap();
        let htr = b
            .add_with_tangent_and_stage_residual(
                "h",
                Heater::new(Waveform::sine(q_amp, freq_hz, 0.0, q_off).unwrap()).unwrap(),
                SourceAccount::default(),
            )
            .unwrap();
        let cp = b.port(cap, "heat").unwrap();
        let ga = b.port(cond, "a").unwrap();
        let gb = b.port(cond, "b").unwrap();
        let hp = b.port(htr, "heat").unwrap();
        b.common_effort(cp, &[ga, hp]).unwrap();
        b.boundary(gb, Box::new(move |_, _, v| v[0] = t_amb))
            .unwrap();
        let mut sys = b.seal().unwrap();
        let _ = sys.guess(ga, &[t_amb]);
        let _ = sys.guess(hp, &[t_amb]);
        with_cx(12, |cx| {
            for _ in 0..steps {
                sys.step(dt, cx).expect("heater step");
            }
        });
        let temp = *sys.state::<f64>(cap).unwrap();
        dts.push(dt);
        errs.push((temp - t_exact).abs());
    }
    gate_and_log(&name, "heater-harmonic-thermal-drive", 2.0, dts, errs);
}

#[test]
fn flow_source_harmonic_storage_order() {
    let name = canonical_component_name::<FlowSource>();
    assert_eq!(name, "fs_system::elements::FlowSource");
    // Parallel RC driven by sinusoidal current FlowSource (-I_src enters capacitor):
    // C dV/dt + G V = I0 sin(omega t), V(0) = 0.
    let (c_f, g_s, i0, freq_hz) = (1.0e-2, 0.05, 0.4, 1.2);
    let omega = 2.0 * PI * freq_hz;
    let horizon = 0.35;
    let denom = g_s * g_s + (c_f * omega) * (c_f * omega);
    let v_exact = (i0 / denom)
        * (g_s * (omega * horizon).sin() - c_f * omega * (omega * horizon).cos()
            + c_f * omega * (-g_s * horizon / c_f).exp());

    let mut dts = Vec::new();
    let mut errs = Vec::new();
    for steps in [16_usize, 32, 64, 128] {
        let dt = horizon / (steps as f64);
        let mut b = SystemBuilder::new();
        let cap = b
            .add_with_tangent_and_stage_residual(
                "cap",
                Storage::in_domain(PortKind::ElectricalVoltageCurrent, c_f).unwrap(),
                0.0,
            )
            .unwrap();
        let res = b
            .add_with_tangent_and_stage_residual(
                "res",
                Admittance::in_domain(PortKind::ElectricalVoltageCurrent, g_s).unwrap(),
                (),
            )
            .unwrap();
        // FlowSource flow is positive INTO the source, so -i0 sin(wt) injects +i0 sin(wt) into cap.
        let src = b
            .add_with_tangent_and_stage_residual(
                "src",
                FlowSource::in_domain(
                    PortKind::ElectricalVoltageCurrent,
                    Waveform::sine(-i0, freq_hz, 0.0, 0.0).unwrap(),
                ),
                SourceAccount::default(),
            )
            .unwrap();
        let cp = b.port(cap, "p").unwrap();
        let ra = b.port(res, "a").unwrap();
        let rb = b.port(res, "b").unwrap();
        let rh = b.port(res, "heat").unwrap();
        let sp = b.port(src, "p").unwrap();
        b.common_effort(cp, &[ra, sp]).unwrap();
        b.boundary(rb, Box::new(|_, _, v| v[0] = 0.0)).unwrap();
        b.heat_route(
            rh,
            &[],
            Some(heat_sink("amb", 300.0).unwrap()),
            RouteTemperature::Fixed(300.0),
        )
        .unwrap();
        let mut sys = b.seal().unwrap();
        with_cx(13, |cx| {
            for _ in 0..steps {
                sys.step(dt, cx).expect("flow_source step");
            }
        });
        let v = *sys.state::<f64>(cap).unwrap() / c_f;
        dts.push(dt);
        errs.push((v - v_exact).abs());
    }
    gate_and_log(&name, "flow-source-harmonic-rc", 2.0, dts, errs);
}

#[test]
fn slider_coulomb_friction_curve_and_order() {
    let name = canonical_component_name::<Slider>();
    assert_eq!(name, "fs_system::elements::slider::Slider");
    let (normal_n, mu_s, mu_k) = (20.0, 0.4, 0.25);
    let slider = Slider::new(normal_n, mu_s, mu_k).unwrap();

    // Curve-point checks: sliding +v => F_a = +mu_k N, sliding -v => F_a = -mu_k N.
    with_cx(14, |cx| {
        let mut next = Slip::stuck();
        let mut out = [0.0; 3];
        for (v_rel, expected_f) in [
            (0.5, mu_k * normal_n),
            (2.0, mu_k * normal_n),
            (-0.7, -mu_k * normal_n),
        ] {
            let p = slider
                .propose(
                    &Slip::stuck(),
                    1.0e-3,
                    &[v_rel, 0.0, 300.0],
                    &mut next,
                    &mut out,
                    cx,
                )
                .expect("slider curve point");
            assert!(matches!(p, Proposal::Step(_)));
            assert!((out[0] - expected_f).abs() <= 1.0e-12);
            assert!((out[1] + expected_f).abs() <= 1.0e-12);
            // Heat port flow is positive INTO the component, so dissipated heat leaves as negative flow.
            assert!((out[2] + mu_k * normal_n * v_rel.abs()).abs() <= 1.0e-12);
        }
    });

    // Coupled Mass + Spring + Slider while strictly sliding (v(t) > 0 on [0, T]):
    // m x'' + k x = -mu_k N => x(t) = -mu_k N / k + (x0 + mu_k N / k) cos(w t) + (v0 / w) sin(w t).
    let (m, k, x0, v0): (f64, f64, f64, f64) = (1.0, 16.0, 0.0, 4.0);
    let w = (k / m).sqrt();
    let eq = -mu_k * normal_n / k;
    let horizon: f64 = 0.25; // v(t) stays > 0 over [0, 0.25] since w*T = 1.0 rad
    let x_exact = eq + (x0 - eq) * (w * horizon).cos() + (v0 / w) * (w * horizon).sin();
    let v_exact = -(x0 - eq) * w * (w * horizon).sin() + v0 * (w * horizon).cos();
    assert!(v_exact > 0.5);

    let mut dts = Vec::new();
    let mut errs = Vec::new();
    for steps in [16_usize, 32, 64, 128] {
        let dt = horizon / (steps as f64);
        let mut b = SystemBuilder::new();
        let mass = b
            .add_with_tangent_and_stage_residual(
                "m",
                Mass::new(m).unwrap(),
                Motion {
                    position_m: x0,
                    velocity_m_s: v0,
                },
            )
            .unwrap();
        let spr = b
            .add_with_tangent_and_stage_residual("k", Spring::new(k, 0.0).unwrap(), x0)
            .unwrap();
        let sl = b
            .add_on_line(
                "sl",
                Slider::new(normal_n, mu_s, mu_k).unwrap(),
                Slip::sliding(-v0),
            )
            .unwrap();
        let mp = b.port(mass, "p").unwrap();
        let ka = b.port(spr, "a").unwrap();
        let kb = b.port(spr, "b").unwrap();
        let sa = b.port(sl, "a").unwrap();
        let sb = b.port(sl, "b").unwrap();
        let sh = b.port(sl, "heat").unwrap();
        b.common_flow(mp, &[ka, sa]).unwrap();
        b.boundary(kb, Box::new(|_, _, v| v[0] = 0.0)).unwrap();
        b.boundary(sb, Box::new(|_, _, v| v[0] = 0.0)).unwrap();
        b.heat_route(
            sh,
            &[],
            Some(heat_sink("amb", 300.0).unwrap()),
            RouteTemperature::Fixed(300.0),
        )
        .unwrap();
        let mut sys = b.seal().unwrap();
        with_cx(15, |cx| {
            for _ in 0..steps {
                sys.step(dt, cx).expect("slider step");
            }
        });
        let st = sys.state::<Motion>(mass).unwrap();
        dts.push(dt);
        errs.push((st.position_m - x_exact).hypot(st.velocity_m_s - v_exact));
    }
    gate_and_log(&name, "slider-coulomb-oscillator", 2.0, dts, errs);
}

#[test]
fn ideal_switch_rc_discharge_order() {
    let name = canonical_component_name::<IdealSwitch>();
    assert_eq!(name, "fs_system::elements::electrical::IdealSwitch");
    // Mechanical IdealSwitch: closed=1 frees velocity (zero effort) so a damped
    // mass decays exponentially at v(t) = v0 exp(-c t / m); closed=0 holds v=0.
    let (m, c, v0, horizon): (f64, f64, f64, f64) = (2.0, 3.0, 1.8, 0.4);
    let v_exact = v0 * (-c * horizon / m).exp();

    // First verify open/hold law point (closed=0 holds mass at rest under force).
    let mut b_hold = SystemBuilder::new();
    let mh = b_hold
        .add_with_tangent_and_stage_residual(
            "m",
            Mass::new(m).unwrap(),
            Motion {
                position_m: 0.0,
                velocity_m_s: 0.0,
            },
        )
        .unwrap();
    let sw_hold = b_hold
        .add_on_line(
            "sw",
            IdealSwitch::in_domain(PortKind::MechanicalForceVelocity).unwrap(),
            (),
        )
        .unwrap();
    let fh = b_hold
        .add_with_tangent_and_stage_residual(
            "f",
            Force::new(Waveform::constant(10.0).unwrap()),
            SourceAccount::default(),
        )
        .unwrap();
    let mhp = b_hold.port(mh, "p").unwrap();
    let swp = b_hold.port(sw_hold, "p").unwrap();
    let swc = b_hold.port(sw_hold, "closed").unwrap();
    let fhp = b_hold.port(fh, "p").unwrap();
    b_hold.common_flow(mhp, &[swp, fhp]).unwrap();
    b_hold
        .boundary(swc, Box::new(|_, _, v| v[0] = 0.0))
        .unwrap();
    let mut sys_hold = b_hold.seal().unwrap();
    with_cx(16, |cx| sys_hold.step(0.01, cx).expect("hold step"));
    assert!(
        sys_hold.state::<Motion>(mh).unwrap().velocity_m_s.abs() <= 1.0e-14,
        "held mechanical switch must hold zero velocity"
    );

    // Freed switch (closed = 1) yields exact exponential decay through Damper.
    let mut dts = Vec::new();
    let mut errs = Vec::new();
    for steps in [16_usize, 32, 64, 128] {
        let dt = horizon / (steps as f64);
        let mut b = SystemBuilder::new();
        let mass = b
            .add_with_tangent_and_stage_residual(
                "m",
                Mass::new(m).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: v0,
                },
            )
            .unwrap();
        let damp = b
            .add_with_tangent_and_stage_residual("d", Damper::new(c).unwrap(), ())
            .unwrap();
        let sw = b
            .add_on_line(
                "sw",
                IdealSwitch::in_domain(PortKind::MechanicalForceVelocity).unwrap(),
                (),
            )
            .unwrap();
        let mp = b.port(mass, "p").unwrap();
        let da = b.port(damp, "a").unwrap();
        let db = b.port(damp, "b").unwrap();
        let dh = b.port(damp, "heat").unwrap();
        let sp = b.port(sw, "p").unwrap();
        let sc = b.port(sw, "closed").unwrap();
        b.common_flow(mp, &[da, sp]).unwrap();
        b.boundary(db, Box::new(|_, _, v| v[0] = 0.0)).unwrap();
        b.boundary(sc, Box::new(|_, _, v| v[0] = 1.0)).unwrap();
        b.heat_route(
            dh,
            &[],
            Some(heat_sink("amb", 300.0).unwrap()),
            RouteTemperature::Fixed(300.0),
        )
        .unwrap();
        let mut sys = b.seal().unwrap();
        with_cx(17, |cx| {
            for _ in 0..steps {
                sys.step(dt, cx).expect("switch step");
            }
        });
        let v = sys.state::<Motion>(mass).unwrap().velocity_m_s;
        dts.push(dt);
        errs.push((v - v_exact).abs());
    }
    gate_and_log(&name, "ideal-switch-freed-decay", 2.0, dts, errs);
}

#[test]
fn pose_gap_rotating_arm_temporal_order() {
    let name = canonical_component_name::<PoseGap>();
    assert_eq!(name, "fs_system::elements::pose_gap::PoseGap");
    let arm_m = 0.1;
    let theta_c = 0.15_f64;
    let gap = PoseGap::new(
        [0.0, 0.0],
        [0.0, 1.0],
        [arm_m, 0.0],
        [arm_m * theta_c.cos(), 0.0],
        [-1.0, 0.0],
    )
    .unwrap();
    let start = Pose {
        s_m: 0.0,
        theta_rad: 0.3,
    };
    let (v_s, w_amp, omega, horizon) = (0.2, 0.4, 2.0 * PI * 1.1, 0.3);
    // Ports of PoseGap: slide (FlowIn), theta (FlowIn), gap (EffortIn -> force input).
    let exact_pose = |t: f64| -> Pose {
        Pose {
            s_m: (v_s / omega) * (1.0 - (omega * t).cos()),
            theta_rad: 0.3 + (w_amp / omega) * (omega * t).sin(),
        }
    };

    let report = with_cx(18, |cx| {
        check_temporal_order(
            &gap,
            "pose-gap-rotating-arm",
            &start,
            horizon,
            &[16, 32, 64, 128],
            2.0,
            |t, dt, inputs| {
                let tm = t + 0.5 * dt;
                inputs[0] = v_s * (omega * tm).sin();
                inputs[1] = w_amp * (omega * tm).cos();
                inputs[2] = 0.0;
            },
            |st, t| {
                let pe = exact_pose(t);
                (st.s_m - pe.s_m).hypot(st.theta_rad - pe.theta_rad)
                    + (gap.gap_m(st) - gap.gap_m(&pe)).abs()
            },
            cx,
        )
    })
    .expect("PoseGap must converge at 2nd order");
    log_temporal(&name, "pose-gap-rotating-arm", &report.verdict);
}

#[test]
fn sampled_controller_zoh_pi_tracking_order() {
    let name = canonical_component_name::<SampledController>();
    assert_eq!(
        name,
        "fs_system::elements::sampled_controller::SampledController"
    );
    // Continuous proportional heating C dT/dt = K_p (T_set - T) (T0 < T_set so Q > 0)
    // has closed form T(t) = T_set + (T0 - T_set) exp(-K_p t / C).
    // With ZOH sampling at period h = dt, the held command produces 1st-order convergence.
    let (c_th, kp, t0, t_set, horizon): (f64, f64, f64, f64, f64) = (4.0, 3.0, 300.0, 320.0, 1.0);
    let t_exact = t_set + (t0 - t_set) * (-kp * horizon / c_th).exp();

    let mut dts = Vec::new();
    let mut errs = Vec::new();
    for steps in [16_usize, 32, 64, 128] {
        let dt = horizon / (steps as f64);
        // Discrete P controller: y[k] = -kp * (T[k] - t_set) = -kp * T[k] + kp * t_set.
        // State x[k] holds constant 1.0 via A=[1], B=[0], C=[kp * t_set], D=[-kp].
        let ctrl = SampledController::new(
            dt,
            1,
            1,
            1,
            vec![1.0],
            vec![0.0],
            vec![kp * t_set],
            vec![-kp],
        )
        .unwrap();
        let ctrl_st = ControllerState::new(&ctrl, vec![1.0]).unwrap();
        let mut b = SystemBuilder::new();
        let body = b
            .add_with_tangent("body", HeatCapacity::new(c_th).unwrap().publishing(), t0)
            .unwrap();
        let law = b.add_with_tangent("ctrl", ctrl, ctrl_st).unwrap();
        let act = b
            .add_with_tangent_and_stage_residual(
                "htr",
                Heater::commanded(),
                SourceAccount::default(),
            )
            .unwrap();
        let bp = b.port(body, "heat").unwrap();
        let bt = b.port(body, "temperature").unwrap();
        let ci = b.port(law, "input0").unwrap();
        let co = b.port(law, "output").unwrap();
        let ap = b.port(act, "heat").unwrap();
        let ac = b.port(act, "command").unwrap();
        b.bond(bp, ap).unwrap();
        b.signal(bt, ci).unwrap();
        b.signal(co, ac).unwrap();
        let mut sys = b.seal().unwrap();
        let _ = sys.guess(ap, &[t0]);
        with_cx(19, |cx| {
            for _ in 0..steps {
                sys.step(dt, cx).expect("sampled controller step");
            }
        });
        let temp = *sys.state::<f64>(body).unwrap();
        dts.push(dt);
        errs.push((temp - t_exact).abs());
    }
    gate_and_log(&name, "sampled-controller-zoh-tracking", 1.0, dts, errs);
}

#[test]
fn signal_limiter_clamp_curve_and_work_order() {
    let name = canonical_component_name::<SignalLimiter>();
    assert_eq!(name, "fs_system::elements::signal_limiter::SignalLimiter");
    let lim = SignalLimiter::new(vec![-5.0], vec![5.0]).unwrap();
    with_cx(20, |cx| {
        let mut out = [0.0];
        let mut u = ();
        for (inp, want) in [
            (-9.0, -5.0),
            (-5.0, -5.0),
            (2.25, 2.25),
            (5.0, 5.0),
            (11.0, 5.0),
        ] {
            lim.propose(&(), 0.01, &[inp], &mut u, &mut out, cx)
                .expect("clamp");
            assert!((out[0] - want).abs() <= 1.0e-15);
        }
    });

    // Clamped harmonic drive strictly inside bounds [-10, 10] driving Mass+Damper.
    let (m, c, f0, omega, horizon) = (1.0, 2.0, 4.0, 2.0 * PI * 1.0, 0.4);
    let denom = c * c + (m * omega) * (m * omega);
    let v_exact = (f0 / denom)
        * (c * (omega * horizon).sin() - m * omega * (omega * horizon).cos()
            + m * omega * (-c * horizon / m).exp());

    let mut dts = Vec::new();
    let mut errs = Vec::new();
    for steps in [16_usize, 32, 64, 128] {
        let dt = horizon / (steps as f64);
        let mut b = SystemBuilder::new();
        let mass = b
            .add_with_tangent_and_stage_residual(
                "m",
                Mass::new(m).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: 0.0,
                },
            )
            .unwrap();
        let damp = b
            .add_with_tangent_and_stage_residual("d", Damper::new(c).unwrap(), ())
            .unwrap();
        let limiter = b
            .add_with_tangent(
                "lim",
                SignalLimiter::new(vec![-10.0], vec![10.0]).unwrap(),
                (),
            )
            .unwrap();
        let act = b
            .add_with_tangent_and_stage_residual(
                "act",
                ControlledSource::effort(PortKind::MechanicalForceVelocity),
                SourceAccount::default(),
            )
            .unwrap();
        let mp = b.port(mass, "p").unwrap();
        let da = b.port(damp, "a").unwrap();
        let db = b.port(damp, "b").unwrap();
        let dh = b.port(damp, "heat").unwrap();
        let li = b.port(limiter, "input").unwrap();
        let lo = b.port(limiter, "output").unwrap();
        let ap = b.port(act, "p").unwrap();
        let ac = b.port(act, "command").unwrap();
        b.common_flow(mp, &[da, ap]).unwrap();
        b.boundary(db, Box::new(|_, _, v| v[0] = 0.0)).unwrap();
        b.boundary(
            li,
            Box::new(move |t, step, v| v[0] = f0 * (omega * (t + 0.5 * step)).sin()),
        )
        .unwrap();
        b.signal(lo, ac).unwrap();
        b.heat_route(
            dh,
            &[],
            Some(heat_sink("amb", 300.0).unwrap()),
            RouteTemperature::Fixed(300.0),
        )
        .unwrap();
        let mut sys = b.seal().unwrap();
        with_cx(21, |cx| {
            for _ in 0..steps {
                sys.step(dt, cx).expect("limiter step");
            }
        });
        let v = sys.state::<Motion>(mass).unwrap().velocity_m_s;
        dts.push(dt);
        errs.push((v - v_exact).abs());
    }
    gate_and_log(&name, "signal-limiter-clamped-drive", 2.0, dts, errs);
}

#[test]
fn lookup_signal_chord_interpolation_order() {
    let name = canonical_component_name::<LookupSignal>();
    assert_eq!(name, "fs_system::elements::lookup_signal::LookupSignal");
    // Piecewise-linear interpolation of f(x) = x^2 on [0, 1] with uniform grid
    // spacing h = 1/N has exact midpoint error h^2 / 4 => O(h^2) convergence.
    let mut hs = Vec::new();
    let mut errs = Vec::new();
    with_cx(22, |cx| {
        for n in [8_usize, 16, 32, 64] {
            let h = 1.0 / (n as f64);
            let knots: Vec<(f64, f64)> = (0..=n)
                .map(|i| {
                    let x = (i as f64) * h;
                    (x, x * x)
                })
                .collect();
            let lookup = LookupSignal::new(knots).unwrap();
            let mut max_err = 0.0_f64;
            let mut out = [0.0];
            let mut u = ();
            for i in 0..n {
                let xm = ((i as f64) + 0.5) * h;
                lookup
                    .propose(&(), 0.01, &[xm], &mut u, &mut out, cx)
                    .expect("lookup");
                max_err = max_err.max((out[0] - xm * xm).abs());
            }
            hs.push(h);
            errs.push(max_err);
        }
    });
    gate_and_log(&name, "lookup-signal-chord-order", 2.0, hs, errs);
}

#[test]
fn controlled_source_harmonic_drive_order() {
    let name = canonical_component_name::<ControlledSource>();
    assert_eq!(
        name,
        "fs_system::elements::controlled_source::ControlledSource"
    );
    let (m, c, f0, omega, horizon) = (1.5, 3.0, 6.0, 2.0 * PI * 1.2, 0.35);
    let denom = c * c + (m * omega) * (m * omega);
    let v_exact = (f0 / denom)
        * (c * (omega * horizon).sin() - m * omega * (omega * horizon).cos()
            + m * omega * (-c * horizon / m).exp());

    let mut dts = Vec::new();
    let mut errs = Vec::new();
    for steps in [16_usize, 32, 64, 128] {
        let dt = horizon / (steps as f64);
        let mut b = SystemBuilder::new();
        let mass = b
            .add_with_tangent_and_stage_residual(
                "m",
                Mass::new(m).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: 0.0,
                },
            )
            .unwrap();
        let damp = b
            .add_with_tangent_and_stage_residual("d", Damper::new(c).unwrap(), ())
            .unwrap();
        let act = b
            .add_with_tangent_and_stage_residual(
                "act",
                ControlledSource::effort(PortKind::MechanicalForceVelocity),
                SourceAccount::default(),
            )
            .unwrap();
        let mp = b.port(mass, "p").unwrap();
        let da = b.port(damp, "a").unwrap();
        let db = b.port(damp, "b").unwrap();
        let dh = b.port(damp, "heat").unwrap();
        let ap = b.port(act, "p").unwrap();
        let ac = b.port(act, "command").unwrap();
        b.common_flow(mp, &[da, ap]).unwrap();
        b.boundary(db, Box::new(|_, _, v| v[0] = 0.0)).unwrap();
        b.boundary(
            ac,
            Box::new(move |t, step, v| v[0] = f0 * (omega * (t + 0.5 * step)).sin()),
        )
        .unwrap();
        b.heat_route(
            dh,
            &[],
            Some(heat_sink("amb", 300.0).unwrap()),
            RouteTemperature::Fixed(300.0),
        )
        .unwrap();
        let mut sys = b.seal().unwrap();
        with_cx(23, |cx| {
            for _ in 0..steps {
                sys.step(dt, cx).expect("controlled source step");
            }
        });
        let v = sys.state::<Motion>(mass).unwrap().velocity_m_s;
        dts.push(dt);
        errs.push((v - v_exact).abs());
    }
    gate_and_log(&name, "controlled-source-harmonic", 2.0, dts, errs);
}

#[test]
fn heat_node_star_network_relaxation_order() {
    let name = canonical_component_name::<HeatNode>();
    assert_eq!(name, "fs_system::elements::node::HeatNode");
    // Two identical bodies (C, T1_0, T2_0) joined through a symmetric HeatNode
    // [G, G] with zero external source => series conductance G_eff = G / 2:
    // T1(t) - T2(t) = (T1_0 - T2_0) exp(-2 * (G / 2) * t / C) = DeltaT0 exp(-G t / C).
    let (c_th, g, t1_0, t2_0, horizon): (f64, f64, f64, f64, f64) = (12.0, 8.0, 380.0, 300.0, 1.0);
    let dt_exact = (t1_0 - t2_0) * (-g * horizon / c_th).exp();

    let mut dts = Vec::new();
    let mut errs = Vec::new();
    for steps in [16_usize, 32, 64, 128] {
        let dt = horizon / (steps as f64);
        let mut b = SystemBuilder::new();
        let b1 = b
            .add_with_tangent_and_stage_residual("b1", HeatCapacity::new(c_th).unwrap(), t1_0)
            .unwrap();
        let b2 = b
            .add_with_tangent_and_stage_residual("b2", HeatCapacity::new(c_th).unwrap(), t2_0)
            .unwrap();
        let hn = b
            .add_with_tangent("hn", HeatNode::new(&[g, g]).unwrap(), ())
            .unwrap();
        let p1 = b.port(b1, "heat").unwrap();
        let p2 = b.port(b2, "heat").unwrap();
        let hs = b.port(hn, "source").unwrap();
        let hb0 = b.port(hn, "body0").unwrap();
        let hb1 = b.port(hn, "body1").unwrap();
        b.bond(p1, hb0).unwrap();
        b.bond(p2, hb1).unwrap();
        b.boundary(hs, Box::new(|_, _, v| v[0] = 0.0)).unwrap();
        let mut sys = b.seal().unwrap();
        let _ = sys.guess(hb0, &[t1_0]);
        let _ = sys.guess(hb1, &[t2_0]);
        with_cx(24, |cx| {
            for _ in 0..steps {
                sys.step(dt, cx).expect("heat node step");
            }
        });
        let diff = *sys.state::<f64>(b1).unwrap() - *sys.state::<f64>(b2).unwrap();
        dts.push(dt);
        errs.push((diff - dt_exact).abs());
    }
    gate_and_log(&name, "heat-node-series-relaxation", 2.0, dts, errs);
}

#[test]
fn gas_volume_isentropic_compression_order() {
    let name = canonical_component_name::<GasVolume>();
    assert_eq!(name, "fs_system::elements::stream::GasVolume");
    let (r_gas, gamma) = (287.0, 1.4);
    let gas = GasVolume::new(r_gas, gamma, 0).unwrap().with_wall();
    let (p0, t0, v0) = (101_325.0, 300.0, 0.01);
    let init = gas.contents(p0, t0, v0, &[]).unwrap();
    let u0 = init.energy_j;
    let dv_amp = 0.002;
    let omega = 2.0 * PI * 1.5;
    let horizon = 0.3;

    // Wall port p receives rate at which wall TAKES volume from gas (-dV/dt).
    // With rate_in(t) = dv_amp * omega * sin(omega t),
    // V(t) = v0 - dv_amp * (1 - cos(omega t)),
    // and exact adiabatic reversible compression gives U(t) = u0 * (v0 / V(t))^(gamma - 1).
    let exact = |t: f64| -> (f64, f64) {
        let v = v0 - dv_amp * (1.0 - (omega * t).cos());
        let u = u0 * (v0 / v).powf(gamma - 1.0);
        (v, u)
    };

    // Ports: stream (2 inputs: m_dot, h_dot), heat (1 input: Q), p (1 input: -dV/dt).
    let report = with_cx(25, |cx| {
        check_temporal_order(
            &gas,
            "gas-volume-isentropic",
            &init,
            horizon,
            &[16, 32, 64, 128],
            2.0,
            |t, dt, inputs| {
                inputs[0] = 0.0;
                inputs[1] = 0.0;
                inputs[2] = 0.0;
                inputs[3] = dv_amp * omega * (omega * (t + 0.5 * dt)).sin();
            },
            |st, t| {
                let (ve, ue) = exact(t);
                ((st.volume_m3 - ve) / v0).hypot((st.energy_j - ue) / u0)
            },
            cx,
        )
    })
    .expect("GasVolume isentropic compression must converge at 2nd order");
    log_temporal(&name, "gas-volume-isentropic", &report.verdict);
}

#[test]
fn restriction_two_vessel_blowdown_order() {
    let name = canonical_component_name::<Restriction>();
    assert_eq!(name, "fs_system::elements::stream::Restriction");
    // Adiabatic discharge of one GasVolume (gamma = 2.0) through Restriction
    // into fixed pressure P_out < P_0 has an exact elementary closed form:
    // Outflow preserves U/U_0 = (m/m_0)^2 and P/P_0 = (m/m_0)^2, so
    // dm/dt = -k (P_0 (m/m_0)^2 - P_out).
    // With a = m_0 * sqrt(P_out / P_0),
    // ln((m(t) - a) / (m(t) + a)) = ln((m_0 - a) / (m_0 + a)) - (2 a k P_0 / m_0^2) t.
    let (r_gas, gamma) = (287.0, 2.0);
    let gas = GasVolume::new(r_gas, gamma, 0).unwrap();
    let (p0, p_out, t0, v0) = (200_000.0, 100_000.0, 300.0, 0.05);
    let k_cond = 2.0e-7;
    let init = gas.contents(p0, t0, v0, &[]).unwrap();
    let m0 = init.mass_kg;
    let u0 = init.energy_j;
    let a = m0 * (p_out / p0).sqrt();
    let horizon = 0.5;
    let ratio0 = (m0 - a) / (m0 + a);
    let ratio_t = ratio0 * (-(2.0 * a * k_cond * p0 / (m0 * m0)) * horizon).exp();
    let m_exact = a * (1.0 + ratio_t) / (1.0 - ratio_t);
    let u_exact = u0 * (m_exact / m0).powi(2);

    let mut dts = Vec::new();
    let mut errs = Vec::new();
    for steps in [16_usize, 32, 64, 128] {
        let dt = horizon / (steps as f64);
        let mut b = SystemBuilder::new();
        let gv = b.add_with_tangent("gv", gas.clone(), init.clone()).unwrap();
        let rest = b
            .add_with_tangent("r", Restriction::for_gas(k_cond, &gas).unwrap(), ())
            .unwrap();
        let gs = b.port(gv, "stream").unwrap();
        let gh = b.port(gv, "heat").unwrap();
        let ra = b.port(rest, "a").unwrap();
        let rb = b.port(rest, "b").unwrap();
        b.bond(gs, ra).unwrap();
        b.boundary(gh, Box::new(|_, _, v| v[0] = 0.0)).unwrap();
        let h_out = (gamma / (gamma - 1.0)) * r_gas * t0;
        b.boundary(
            rb,
            Box::new(move |_, _, v| {
                v[0] = p_out;
                v[1] = h_out;
            }),
        )
        .unwrap();
        let mut sys = b.seal().unwrap();
        let _ = sys.guess(ra, &[p0, h_out]);
        with_cx(26, |cx| {
            for _ in 0..steps {
                sys.step(dt, cx).expect("restriction step");
            }
        });
        let st = sys.state::<fs_system::elements::GasContents>(gv).unwrap();
        dts.push(dt);
        errs.push(((st.mass_kg - m_exact) / m0).hypot((st.energy_j - u_exact) / u0));
    }
    gate_and_log(&name, "restriction-adiabatic-blowdown", 2.0, dts, errs);
}

#[test]
fn gap_field_harmonic_transducer_order() {
    let name = canonical_component_name::<GapField>();
    assert_eq!(name, "fs_system::elements::gap_field::GapField");
    let scale = 1.0e-5;
    let comp = GapField::capacitor(scale, [1.0e-4, 1.0e-2]).unwrap();
    let start = GapFieldState {
        coordinate: 2.0e-4,
        gap_m: 2.0e-3,
    };
    let (i_amp, v_amp, omega, horizon) = (1.5e-4, 8.0e-4, 2.0 * PI * 1.3, 0.3);
    let exact = |t: f64| -> GapFieldState {
        GapFieldState {
            coordinate: start.coordinate + (i_amp / omega) * (omega * t).sin(),
            gap_m: start.gap_m + (v_amp / omega) * (1.0 - (omega * t).cos()),
        }
    };

    let report = with_cx(27, |cx| {
        check_temporal_order(
            &comp,
            "gap-field-harmonic",
            &start,
            horizon,
            &[16, 32, 64, 128],
            2.0,
            |t, dt, inputs| {
                let tm = t + 0.5 * dt;
                inputs[0] = i_amp * (omega * tm).cos();
                inputs[1] = v_amp * (omega * tm).sin();
            },
            |st, t| {
                let ex = exact(t);
                ((st.coordinate - ex.coordinate) / start.coordinate)
                    .hypot((st.gap_m - ex.gap_m) / start.gap_m)
            },
            cx,
        )
    })
    .expect("GapField must converge at 2nd order");
    log_temporal(&name, "gap-field-harmonic", &report.verdict);
}

#[test]
fn multiport_inertia_coupled_harmonic_order() {
    let name = canonical_component_name::<MultiportInertia>();
    assert_eq!(
        name,
        "fs_system::elements::multiport_inertia::MultiportInertia"
    );
    let mass_mat = vec![2.0, 0.5, 0.5, 1.5];
    let port_map = vec![1.0, 0.25, 0.0, 1.0];
    let comp =
        MultiportInertia::new(PortKind::MechanicalForceVelocity, mass_mat, port_map, 2).unwrap();
    let v0 = vec![0.2, -0.1];
    let (f0, f1, w0, w1, horizon) = (3.0, -2.0, 2.0 * PI * 1.1, 2.0 * PI * 1.7, 0.35);
    // Exact impulse integral: J = [int_0^T f0 cos(w0 t) dt, int_0^T f1 sin(w1 t) dt]
    // dv = M^-1 * G * J.
    let exact_v = |t: f64| -> [f64; 2] {
        let j0 = (f0 / w0) * (w0 * t).sin();
        let j1 = (f1 / w1) * (1.0 - (w1 * t).cos());
        let g0 = j0 + 0.25 * j1;
        let g1 = j1;
        let det = 2.0 * 1.5 - 0.5 * 0.5;
        let dv0 = (1.5 * g0 - 0.5 * g1) / det;
        let dv1 = (-0.5 * g0 + 2.0 * g1) / det;
        [v0[0] + dv0, v0[1] + dv1]
    };

    let report = with_cx(28, |cx| {
        check_temporal_order(
            &comp,
            "multiport-inertia-harmonic",
            &v0,
            horizon,
            &[16, 32, 64, 128],
            2.0,
            |t, dt, inputs| {
                let tm = t + 0.5 * dt;
                inputs[0] = f0 * (w0 * tm).cos();
                inputs[1] = f1 * (w1 * tm).sin();
            },
            |st, t| {
                let ex = exact_v(t);
                (st[0] - ex[0]).hypot(st[1] - ex[1])
            },
            cx,
        )
    })
    .expect("MultiportInertia must converge at 2nd order");
    log_temporal(&name, "multiport-inertia-harmonic", &report.verdict);
}

// ============================================================================
// Tracked Oracle Table & Registry Enforcement Gates (Do 2 + Do 3 + Accept)
// ============================================================================

#[derive(Debug, Clone)]
struct UnvalidatedToyComponent {
    ports: [PortSpec; 1],
}

impl UnvalidatedToyComponent {
    fn new() -> Self {
        let id = fs_ports::StableId::new("p").unwrap();
        let p = PortSpec::power(
            id,
            PortKind::MechanicalForceVelocity,
            PortRole::EffortIn,
            core::num::NonZeroUsize::MIN,
        )
        .unwrap();
        Self { ports: [p] }
    }
}

impl Component for UnvalidatedToyComponent {
    type State = f64;
    type Error = fs_system::elements::ElementError;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::ExactLinear
    }

    fn stored_energy_j(&self, state: &f64) -> Result<f64, Self::Error> {
        Ok(0.5 * state * state)
    }

    fn propose(
        &self,
        old: &f64,
        dt_s: f64,
        inputs: &[f64],
        new: &mut f64,
        out: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        cx.checkpoint()?;
        *new = *old + dt_s * inputs[0];
        out[0] = 0.5 * (*old + *new);
        let d_e = 0.5 * (*new * *new - *old * *old);
        Ok(Proposal::Step(Receipt::lossless(d_e, 1.0e-12)))
    }
}

fn minimal_rigid_body_draft() -> (DraftAssembly, CardStore) {
    let mut cards = CardStore::new();
    let mut claims = ClaimSet::new();
    let density_dims = Dims([-3, 1, 0, 0, 0, 0]);
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("density", density_dims),
            value: PropertyValue::Scalar {
                value: 7850.0,
                dims: density_dims,
            },
            validity: ValidityDomain::unconstrained().with("T", 200.0, 600.0),
            uncertainty: UncertaintyModel::HalfWidth {
                half_width: 10.0,
                confidence: 0.95,
            },
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            observations: Vec::new(),
            provenance: Provenance {
                source: "oracle-gate-test".to_owned(),
                license: "CC-BY-4.0".to_owned(),
                artifact: None,
            },
        })
        .unwrap();
    let card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: "steel".to_owned(),
            phase: "solid".to_owned(),
            process: "annealed".to_owned(),
            revision: 0,
        },
        claims,
        Vec::new(),
    )
    .unwrap();
    let card_hash = cards.insert_material(card);

    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("oracle_gate"))
        .unwrap();
    let body = catalog
        .declare(EntityDeclaration::part(root, "toy"))
        .unwrap();
    let scenario = Scenario::new("oracle_gate", 1, Environment::earth_lab());
    let draft = DraftAssembly::admit(
        DraftAssemblyInput {
            name: "oracle_gate".to_owned(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Unloaded),
            environment: DraftEnvironment::earth_lab_air(),
            time_plan: TimePlan {
                horizon: QtyAny::new(0.01, Dims([0, 0, 1, 0, 0, 0])),
                step_policy: StepPolicy::Fixed {
                    dt: QtyAny::new(1.0e-3, Dims([0, 0, 1, 0, 0, 0])),
                },
                default_sample_rate: QtyAny::new(1000.0, Dims([0, 0, -1, 0, 0, 0])),
                scheme: TimeScheme::Explicit,
            },
            parts: vec![DraftPartDecl {
                name: "toy".to_owned(),
                entity: body,
                kind: DraftPartKind::RigidBody,
                geometry: DraftGeometrySource::Primitive(PrimitiveShape::Sphere {
                    radius: QtyAny::new(0.02, Dims([1, 0, 0, 0, 0, 0])),
                }),
                materials: vec![MaterialRef {
                    card: card_hash,
                    query_point: Vec::new(),
                    frame: FrameId(0),
                    layer: None,
                    unknown: Vec::new(),
                }],
                physics: BTreeSet::from([PhysicsDomain::Mechanics]),
                fidelity: FidelityPolicy {
                    rungs: vec![FidelityRung::Lumped],
                    error_budget: FidelityErrorBudget {
                        relative_tol: 1.0e-6,
                        absolute_tol: QtyAny::dimensionless(1.0e-12),
                        max_work_units: Some(128),
                    },
                },
                uncertainty: Vec::new(),
                initial: None,
                nuclear_data: None,
                gravcomp: None,
            }],
            joints: Vec::new(),
            gear_meshes: Vec::new(),
            interfaces: Vec::new(),
            sources: Vec::new(),
            controllers: Vec::new(),
            probes: Vec::new(),
        },
        &scenario,
    )
    .unwrap();
    (draft, cards)
}

#[cfg(all(feature = "slices", feature = "machine-slices"))]
#[test]
fn owner_registration_respects_the_active_oracles() {
    use fs_system::lowering::owners::facility::{
        MODULATED_CONDUCTANCE_COMPONENT, register_facility_components,
    };
    use fs_system::lowering::owners::machine_slices::{
        CAM_FOLLOWER_COMPONENT, PLANAR_FOUR_BAR_COMPONENT, ROTATING_MACHINE_MONITOR_COMPONENT,
        register_machine_slice_components,
    };
    for name in [
        MODULATED_CONDUCTANCE_COMPONENT,
        PLANAR_FOUR_BAR_COMPONENT,
        CAM_FOLLOWER_COMPONENT,
        ROTATING_MACHINE_MONITOR_COMPONENT,
    ] {
        let mut absent = ComponentOracleTable::tracked_defaults();
        let original = absent
            .remove(name)
            .expect("owner requires tracked evidence");
        let mut demoted = absent.clone();
        let mut row = original.clone();
        row.counts_as_validation = false;
        row.oracle_kind = OracleKind::SelfConsistency;
        demoted.insert(row).unwrap();
        let mut outlier = absent.clone();
        let mut wrong = original;
        wrong.observed_order = wrong.expected_order + 2.0 * wrong.tolerance;
        assert!(
            matches!(outlier.insert(wrong), Err(LoweringError::MissingOracleRow { component, .. }) if component == name)
        );
        for table in [absent, demoted, outlier] {
            let mut reg = LoweringRegistry::with_kernel_defaults().with_oracle_table(table);
            let before = reg.declared_components().clone();
            let refusal = if name == MODULATED_CONDUCTANCE_COMPONENT {
                register_facility_components(&mut reg)
            } else {
                register_machine_slice_components(&mut reg)
            }
            .unwrap_err();
            println!("{name} {refusal:?}");
            assert!(
                matches!(refusal, LoweringError::MissingOracleRow { component, .. } if component == name)
            );
            assert_eq!(reg.declared_components(), &before);
            assert!(reg.oracle_table().require_validated(name).is_err());
            reg.verify_registered_oracles()
                .expect("kernel neighbors remain usable");
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn tracked_oracle_table_completeness_and_registry_enforcement() {
    let table = ComponentOracleTable::tracked_defaults();
    assert!(!table.is_empty());
    assert!(
        table.self_consistency_rows().count() >= 2,
        "self_consistency tests must be explicitly tracked with counts_as_validation=false"
    );

    // 1. Every tracked row must point to an existing repository test file and
    //    round-trip through canonical JSON.
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for row in table.rows() {
        row.validate().expect("every tracked row must be valid");
        let file_part = row
            .test_path
            .split("::")
            .next()
            .expect("test_path before ::");
        let abs = repo_root.join(file_part);
        assert!(
            abs.is_file(),
            "oracle row '{}' references missing test file '{}'",
            row.component,
            abs.display()
        );
        if row.oracle_kind == OracleKind::SelfConsistency {
            assert!(
                !row.counts_as_validation,
                "self_consistency row '{}' cannot count as validation",
                row.component
            );
            assert!(matches!(
                table.require_validated(&row.component),
                Err(LoweringError::MissingOracleRow { .. })
            ));
        }
    }
    let roundtrip = ComponentOracleTable::from_json_str(&table.canonical_json())
        .expect("canonical_json must round-trip cleanly");
    assert_eq!(roundtrip, table);

    // 2. Kernel defaults succeed against the tracked table and pass audit.
    let reg = LoweringRegistry::with_kernel_defaults();
    reg.verify_registered_oracles()
        .expect("kernel defaults must pass oracle verification");

    // 3. Empty oracle table refuses kernel default registration.
    let mut empty_reg = LoweringRegistry::new().with_oracle_table(ComponentOracleTable::empty());
    let err = try_register_kernel_defaults(&mut empty_reg)
        .expect_err("empty oracle table must refuse kernel default registration");
    assert!(matches!(err, LoweringError::MissingOracleRow { .. }));

    // 4. Verified constructor registration refuses an unregistered Component
    //    and leaves the registry unchanged.
    let mut custom_reg = LoweringRegistry::new();
    let key = PartLoweringKey::new(
        DraftPartKind::RigidBody,
        [PhysicsDomain::Mechanics],
        fs_system::FidelityRungKind::Lumped,
    );
    let toy_name = canonical_component_name::<UnvalidatedToyComponent>();
    let reg_err = custom_reg
        .register_part_verified(key.clone(), &[&toy_name], |_, _| unreachable!())
        .expect_err("unregistered component must be refused");
    assert!(matches!(
        reg_err,
        LoweringError::MissingOracleRow { ref component, .. } if component == &toy_name
    ));
    assert!(
        custom_reg.registered_part_keys().is_empty(),
        "failed verified registration must not mutate registry"
    );

    // 5. Forging self_consistency with counts_as_validation = true is refused!
    let forged_err = custom_reg
        .register_oracle_row(ComponentOracleRow {
            component: toy_name.clone(),
            oracle_kind: OracleKind::SelfConsistency,
            counts_as_validation: true,
            expected_order: 2.0,
            observed_order: 2.0,
            tolerance: 0.2,
            test_path: "crates/fs-system/tests/elements.rs".to_owned(),
        })
        .expect_err("self_consistency with counts_as_validation=true must be refused");
    assert!(matches!(forged_err, LoweringError::MissingOracleRow { .. }));

    // 6. Marking a Component as self_consistency (counts_as_validation = false)
    //    is accepted in the table as a non-validation record, AND STILL REFUSED
    //    by both verified registration AND LoweringGraph::add during lowering!
    custom_reg
        .register_oracle_row(ComponentOracleRow {
            component: toy_name.clone(),
            oracle_kind: OracleKind::SelfConsistency,
            counts_as_validation: false,
            expected_order: 0.0,
            observed_order: 0.0,
            tolerance: 0.2,
            test_path: "crates/fs-system/tests/elements.rs".to_owned(),
        })
        .expect("self_consistency row with counts_as_validation=false is tracked");
    let sc_reg_err = custom_reg
        .register_part_verified(key.clone(), &[&toy_name], |_, _| unreachable!())
        .expect_err("self_consistency row must NOT satisfy lowering registration gate");
    assert!(matches!(
        sc_reg_err,
        LoweringError::MissingOracleRow { ref detail, .. } if detail.contains("self_consistency")
    ));

    // Even if registered through the legacy unverified API, LoweringGraph::add
    // enforces the oracle table and refuses UnvalidatedToyComponent!
    custom_reg.register_part(key, |ctx, graph| {
        let node = graph.add(
            &ctx.part.name,
            Some(ctx.part.entity),
            UnvalidatedToyComponent::new(),
            0.0,
        )?;
        let p = graph.port(node, "p")?;
        graph.bind_zero_boundary(p);
        let mut rec = ProvenanceRecorder::default();
        rec.record_declared_field("m", 1.0, Dims([0, 1, 0, 0, 0, 0]), "toy", "m");
        let (property_receipts, parameter_sources) = rec.finish();
        Ok(LoweredPartOutput {
            created_nodes: vec![ctx.part.name.clone()],
            property_receipts,
            parameter_sources,
        })
    });
    let (draft, cards) = minimal_rigid_body_draft();
    let lower_err = custom_reg
        .lower(&draft, &cards)
        .err()
        .expect("LoweringGraph::add must refuse self_consistency-only Component");
    assert!(matches!(
        lower_err,
        LoweringError::MissingOracleRow { ref component, .. } if component == &toy_name
    ));

    // 7. Out-of-tolerance observed order is refused by ComponentOracleRow::validate.
    let tol_err = custom_reg
        .register_oracle_row(ComponentOracleRow {
            component: toy_name,
            oracle_kind: OracleKind::ClosedForm,
            counts_as_validation: true,
            expected_order: 2.0,
            observed_order: 1.5,
            tolerance: 0.2,
            test_path: "crates/fs-system/tests/component_order_oracles.rs".to_owned(),
        })
        .expect_err("observed order outside tolerance must be refused");
    assert!(matches!(tol_err, LoweringError::MissingOracleRow { .. }));
}

#[test]
fn escapement_harmonic_impulse_temporal_order() {
    let name = canonical_component_name::<Escapement>();
    assert_eq!(name, "fs_system::elements::escapement::Escapement");
    let params = EscapementParams {
        unlock_start_rad: -0.15,
        unlock_end_rad: -0.05,
        impulse_start_rad: -0.05,
        impulse_end_rad: 0.25,
        pallet_lift_angle_rad: 0.45,
        draw_angle_rad: 0.15,
        gear_ratio: 0.5,
        friction_coeff: 0.24,
    };
    let comp = Escapement::new(params).expect("escapement");
    let init = EscapementState::new(0.0, 0.0, 0.0, 1, 0, &params).expect("init state");
    let v0 = 1.5;
    let amp = 0.6;
    let omega = 2.0 * PI * 3.0;
    let tau_e = 1.0e-5;
    let horizon = 0.1;

    // Inside the smooth impulse interval [0, 0.18 rad] < impulse_end_rad (0.25),
    // theta_b(t) = v0 * t + (amp / omega) * sin(omega * t) and theta_e(t) = G * theta_b(t).
    let exact = |t: f64| -> (f64, f64) {
        let theta_b = v0 * t + (amp / omega) * (omega * t).sin();
        (theta_b, params.gear_ratio * theta_b)
    };

    let report = with_cx(301, |cx| {
        check_temporal_order(
            &comp,
            "escapement-harmonic-impulse",
            &init,
            horizon,
            &[16, 32, 64, 128],
            2.0,
            |t, dt, inputs| {
                inputs[0] = tau_e;
                inputs[1] = v0 + amp * (omega * (t + 0.5 * dt)).cos();
                inputs[2] = 293.15;
            },
            |state, t| {
                let (tb, te) = exact(t);
                (state.balance_angle_rad() - tb).hypot(state.escape_angle_rad() - te)
            },
            cx,
        )
    })
    .expect("escapement midpoint impulse quadrature must converge at 2nd order");
    log_temporal(&name, "escapement-harmonic-impulse", &report.verdict);

    // Negative control: order-3 gate must refuse the 2nd-order quadrature.
    let neg = with_cx(302, |cx| {
        check_temporal_order(
            &comp,
            "escapement-harmonic-impulse-neg-order3",
            &init,
            horizon,
            &[16, 32, 64, 128],
            3.0,
            |t, dt, inputs| {
                inputs[0] = tau_e;
                inputs[1] = v0 + amp * (omega * (t + 0.5 * dt)).cos();
                inputs[2] = 293.15;
            },
            |state, t| {
                let (tb, te) = exact(t);
                (state.balance_angle_rad() - tb).hypot(state.escape_angle_rad() - te)
            },
            cx,
        )
    });
    assert!(neg.is_err(), "order-3 gate must refuse a 2nd-order rule");
}

#[test]
fn modal_bank_damped_harmonic_temporal_order() {
    let name = canonical_component_name::<ModalBank>();
    assert_eq!(name, "fs_system::elements::modal_bank::ModalBank");
    let masses = vec![0.5, 0.3];
    let stiffnesses = vec![80.0, 210.0];
    let dampings = vec![0.4, 0.35];
    let phi = vec![1.0, 0.7];
    let comp = ModalBank::new(
        PortKind::MechanicalForceVelocity,
        masses.clone(),
        stiffnesses.clone(),
        dampings.clone(),
        phi,
    )
    .expect("modal bank");
    let q0 = vec![0.04, -0.025];
    let v0 = vec![0.3, -0.45];
    let init = ModalBankState::new(q0.clone(), v0.clone()).expect("init");
    let horizon = 0.25;

    let exact_mode = |k: usize, t: f64| -> (f64, f64) {
        let m = masses[k];
        let kk = stiffnesses[k];
        let c = dampings[k];
        let gamma = c / (2.0 * m);
        let w0_sq = kk / m;
        let wd = (w0_sq - gamma * gamma).sqrt();
        let env = (-gamma * t).exp();
        let cos = (wd * t).cos();
        let sin = (wd * t).sin();
        let q = env * (q0[k] * cos + ((v0[k] + gamma * q0[k]) / wd) * sin);
        let v = env * (v0[k] * cos - ((gamma * v0[k] + w0_sq * q0[k]) / wd) * sin);
        (q, v)
    };

    let report = with_cx(303, |cx| {
        check_temporal_order(
            &comp,
            "modal-bank-damped-harmonic",
            &init,
            horizon,
            &[16, 32, 64, 128],
            2.0,
            |_t, _dt, inputs| {
                inputs[0] = 0.0;
                inputs[1] = 300.0;
            },
            |state, t| {
                let mut err_sq = 0.0;
                for k in 0..2 {
                    let (qe, ve) = exact_mode(k, t);
                    err_sq += (state.displacement[k] - qe).powi(2)
                        + (state.velocity[k] - ve).powi(2);
                }
                err_sq.sqrt()
            },
            cx,
        )
    })
    .expect("ModalBank implicit midpoint must converge at 2nd order");
    log_temporal(&name, "modal-bank-damped-harmonic", &report.verdict);

    let neg = with_cx(304, |cx| {
        check_temporal_order(
            &comp,
            "modal-bank-neg-order3",
            &init,
            horizon,
            &[16, 32, 64, 128],
            3.0,
            |_t, _dt, inputs| {
                inputs[0] = 0.0;
                inputs[1] = 300.0;
            },
            |state, t| {
                let mut err_sq = 0.0;
                for k in 0..2 {
                    let (qe, ve) = exact_mode(k, t);
                    err_sq += (state.displacement[k] - qe).powi(2)
                        + (state.velocity[k] - ve).powi(2);
                }
                err_sq.sqrt()
            },
            cx,
        )
    });
    assert!(neg.is_err(), "order-3 gate must refuse a 2nd-order rule");
}

#[test]
fn lumped_chain_bank_coupled_modes_temporal_order() {
    let name = canonical_component_name::<LumpedChainBank>();
    assert_eq!(name, "fs_system::elements::chain_bank::LumpedChainBank");
    let m = 0.4;
    let k = 120.0;
    let c = 0.6;
    let comp = LumpedChainBank::grounded(
        PortKind::MechanicalForceVelocity,
        vec![m, m],
        vec![k, k],
        vec![c, c],
    )
    .expect("chain bank");

    // Fundamental eigenmode of K = k * [[1, -1], [-1, 2]] with proportional
    // damping C = (c / k) * K: lambda_1 = (3 - sqrt(5)) / 2, u_1 = [1, (sqrt(5)-1)/2].
    let sqrt5 = 5.0_f64.sqrt();
    let lam = 0.5 * (3.0 - sqrt5);
    let u = [1.0, 0.5 * (sqrt5 - 1.0)];
    let amp0 = 0.05;
    let q0 = vec![amp0 * u[0], amp0 * u[1]];
    let v0 = vec![0.0, 0.0];
    let e0 = vec![q0[0] - q0[1], q0[1]];
    let init = LumpedChainState::new(q0, v0, e0).expect("init");
    let horizon = 0.25;

    let gamma = (lam * c) / (2.0 * m);
    let w0_sq = (lam * k) / m;
    let wd = (w0_sq - gamma * gamma).sqrt();
    let exact = |t: f64| -> ([f64; 2], [f64; 2], [f64; 2]) {
        let env = (-gamma * t).exp();
        let cos = (wd * t).cos();
        let sin = (wd * t).sin();
        let a = env * amp0 * (cos + (gamma / wd) * sin);
        let da = -env * amp0 * (w0_sq / wd) * sin;
        let q = [a * u[0], a * u[1]];
        let v = [da * u[0], da * u[1]];
        let e = [q[0] - q[1], q[1]];
        (q, v, e)
    };

    let report = with_cx(305, |cx| {
        check_temporal_order(
            &comp,
            "lumped-chain-bank-eigenmode",
            &init,
            horizon,
            &[16, 32, 64, 128],
            2.0,
            |_t, _dt, inputs| {
                inputs[0] = 0.0;
                inputs[1] = 300.0;
            },
            |state, t| {
                let (qe, ve, ee) = exact(t);
                let mut err_sq = 0.0;
                for i in 0..2 {
                    err_sq += (state.position[i] - qe[i]).powi(2)
                        + (state.velocity[i] - ve[i]).powi(2)
                        + (state.extension[i] - ee[i]).powi(2);
                }
                err_sq.sqrt()
            },
            cx,
        )
    })
    .expect("LumpedChainBank implicit midpoint must converge at 2nd order");
    log_temporal(&name, "lumped-chain-bank-eigenmode", &report.verdict);

    let neg = with_cx(306, |cx| {
        check_temporal_order(
            &comp,
            "lumped-chain-bank-neg-order3",
            &init,
            horizon,
            &[16, 32, 64, 128],
            3.0,
            |_t, _dt, inputs| {
                inputs[0] = 0.0;
                inputs[1] = 300.0;
            },
            |state, t| {
                let (qe, ve, ee) = exact(t);
                let mut err_sq = 0.0;
                for i in 0..2 {
                    err_sq += (state.position[i] - qe[i]).powi(2)
                        + (state.velocity[i] - ve[i]).powi(2)
                        + (state.extension[i] - ee[i]).powi(2);
                }
                err_sq.sqrt()
            },
            cx,
        )
    });
    assert!(neg.is_err(), "order-3 gate must refuse a 2nd-order rule");
}
