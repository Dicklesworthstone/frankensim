//! Coupled kernel verification of `fs_nuclear::component::PointReactor` bonded
//! to `fs_system::elements::HeatCapacity` (`frankensim-rc-1109-root-3gc12.11.21.3`):
//! (a) Linear temperature-feedback invariant `n(I) = n0 + (rho0/Lambda)*I + (alpha*q/(2*Lambda*C))*I^2`
//!     converging at order >= 1 (midpoint ~order 2), plus agreement with the legacy
//!     frozen-feedback `fs_nuclear::thermal::kinetics::KineticHeating` pairing within
//!     its O(dt) frozen-feedback bound.
//! (b) Adiabatic prompt-supercritical Fuchs–Nordheim burst releasing `2*(rho-beta)*C/|alpha|`
//!     within 2% (including both beta=0 and delayed-neutron fast prompt burst cases).
//! (c) Post-shutdown decay power matching the delayed-energy groups' closed form to <= 1e-12 rel.

#![deny(unsafe_code)]

use std::sync::Arc;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_nuclear::component::{POWER_DECAY_W, POWER_FISSION_W, PointReactor, PointReactorState};
use fs_nuclear::kinetics::{
    DelayedNeutronGroup, KineticsBudget, PointKineticsModel, TemperatureFeedback,
    TemperatureFeedbackLaw,
};
use fs_nuclear::{DecayHeatGroup, EnergyChannels, FissionBudget, FissionModel};
use fs_system::SystemBuilder;
use fs_system::elements::HeatCapacity;

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 2026,
                kernel_id: 2130,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn default_budgets() -> (KineticsBudget, FissionBudget) {
    (
        KineticsBudget {
            max_delayed_groups: 8,
            max_squarings: 48,
            max_taylor_terms: 48,
            population_tolerance: 1.0e-10,
            integral_tolerance_population_s: 1.0e-10,
        },
        FissionBudget {
            max_decay_groups: 24,
            energy_tolerance_j: 1.0e-8,
            fuel_tolerance_nuclei: 1.0e-6,
        },
    )
}

#[test]
fn point_reactor_linear_feedback_invariant_order_and_legacy_parity() {
    // Matches the parameter scale of `fs_nuclear::thermal::kinetics::tests::
    // g3_temperature_feedback_closes_the_loop_and_converges_to_an_independent_invariant`:
    // C = 8 J/K, T0 = 300 K, Lambda = 1 s, rho0 = 0.05, alpha = -0.02 K^-1, n0 = 1.0,
    // constant prompt heating q = 20 J/s per unit n (so temperature rises cleanly without overflow).
    let heat_cap_j_k = 8.0_f64;
    let t0_k = 300.0_f64;
    let lambda_gen_s = 1.0_f64;
    let rho0 = 0.05_f64;
    let alpha = -0.02_f64;
    let q_j_per_fission = 20.0_f64;
    let horizon_s = 1.0_f64;

    let kin = Arc::new(
        PointKineticsModel::new("linear-feedback-oracle".into(), lambda_gen_s, vec![]).unwrap(),
    );
    let fiss = Arc::new(
        FissionModel::new(
            "prompt-20j".into(),
            EnergyChannels {
                deposited_j: q_j_per_fission,
                radiation_j: 0.0,
                escaped_j: 0.0,
            },
            vec![],
        )
        .unwrap(),
    );
    let fb = TemperatureFeedback::new(
        "linear-feedback-oracle-fb".into(),
        t0_k,
        250.0,
        2000.0,
        TemperatureFeedbackLaw::Linear {
            coefficient_per_kelvin: alpha,
        },
    )
    .unwrap();
    let (kb, fb_budget) = default_budgets();

    let mut errors = Vec::new();
    let mut final_n_at_fine = 0.0;
    let mut final_t_at_fine = 0.0;

    for &(dt, steps) in &[(0.1_f64, 10_usize), (0.05, 20), (0.025, 40)] {
        let reactor = PointReactor::new(
            Arc::clone(&kin),
            Arc::clone(&fiss),
            Some(fb.clone()),
            1.0,
            0.0,
            kb,
            1.0e-10,
            fb_budget,
        )
        .unwrap();
        let init = reactor.initial_state(1.0, vec![], 1.0e12, vec![]).unwrap();

        let mut b = SystemBuilder::new();
        let r_id = b.add("reactor", reactor, init).unwrap();
        let c_id = b
            .add("fuel", HeatCapacity::new(heat_cap_j_k).unwrap(), t0_k)
            .unwrap();
        let rh = b.port(r_id, "heat").unwrap();
        let rr = b.port(r_id, "reactivity").unwrap();
        let ch = b.port(c_id, "heat").unwrap();
        b.bond(rh, ch).unwrap();
        b.boundary(rr, Box::new(move |_, _, v| v[0] = rho0))
            .unwrap();

        let mut sys = b.seal().unwrap();
        let _ = sys.guess(rh, &[t0_k]);
        with_cx(|cx| {
            for _ in 0..steps {
                sys.step(dt, cx).expect("coupled feedback step");
            }
        });

        let r_state = sys.state::<PointReactorState>(r_id).unwrap();
        let fuel_t = *sys.state::<f64>(c_id).unwrap();
        let n_end = r_state.kinetics.neutron_population();
        let integrated = r_state.fission.cumulative_fissions();

        // Exact analytic quadratic invariant obtained by eliminating time t from
        // n' = (rho0 + alpha*(T - T0))/Lambda * n and C * T' = q * n:
        // n(I) = n0 + (rho0/Lambda)*I + (alpha*q/(2*Lambda*C))*I^2.
        // Because PointReactor + HeatCapacity form an implicit midpoint discretization
        // of this quadratic invariant, the discrete invariant is preserved to roundoff.
        let invariant_n = 1.0
            + (rho0 / lambda_gen_s) * integrated
            + (alpha * q_j_per_fission / (2.0 * lambda_gen_s * heat_cap_j_k))
                * integrated
                * integrated;
        let inv_err = (n_end - invariant_n).abs();
        assert!(
            inv_err < 1.0e-13,
            "discrete quadratic feedback invariant defect too large at dt={dt}: {inv_err:e}"
        );

        // Exact closed-form Fuchs-Nordheim time-domain solution n(t) for
        // I' = n, n' = (a - b*I)*n with a = rho0/Lambda, b = |alpha|*q/(Lambda*C) > 0,
        // Delta = sqrt(a^2 + 2*b*n0):
        //   I(t) = a/b + (Delta/b) * tanh(0.5*Delta*t - atanh(a/Delta)),
        //   n(t) = (Delta^2 / (2*b)) * sech^2(0.5*Delta*t - atanh(a/Delta)).
        let a = rho0 / lambda_gen_s;
        let b_coeff = alpha.abs() * q_j_per_fission / (lambda_gen_s * heat_cap_j_k);
        let delta = (a * a + 2.0 * b_coeff * 1.0).sqrt();
        let phase = 0.5 * delta * horizon_s - (a / delta).atanh();
        let th = phase.tanh();
        let sech2 = 1.0 - th * th;
        let exact_n = (delta * delta / (2.0 * b_coeff)) * sech2;
        let err = (n_end - exact_n).abs();
        errors.push(err);

        // Exact thermal energy conservation across the heat bond and global ledger.
        assert!(
            ((fuel_t - t0_k) * heat_cap_j_k - integrated * q_j_per_fission).abs() < 1.0e-9,
            "thermal energy mismatch"
        );
        assert!(
            sys.ledger().energy_residual_j().abs() < 1.0e-9,
            "ledger energy residual: {}",
            sys.ledger().energy_residual_j()
        );
        final_n_at_fine = n_end;
        final_t_at_fine = fuel_t;
    }

    let order = (errors[1] / errors[2]).log2();
    eprintln!("[3gc12.11.21.3-oracle] linear_feedback errors={errors:?} observed_order={order:.6}");
    assert!(
        order >= 1.8,
        "expected implicit midpoint order >= 1.8 (at least 1.0), got {order:.6} from {errors:?}"
    );
    assert!(errors[2] < 1.0e-6, "fine error too large: {}", errors[2]);

    // Compare against the legacy frozen-feedback start-of-step splitting scheme
    // (same algorithm as `fs_nuclear::thermal::kinetics::KineticHeating`) at dt = 0.025 s
    // and refined dt = 0.0005 s: both converge to the same continuous trajectory within O(dt).
    let run_frozen = |dt: f64| -> (f64, f64) {
        let steps = (horizon_s / dt).round() as usize;
        let mut ks =
            fs_nuclear::kinetics::PointKineticsState::new(Arc::clone(&kin), 1.0, vec![]).unwrap();
        let mut temp = t0_k;
        for _ in 0..steps {
            let rho = rho0 + fb.reactivity_shift(temp).unwrap();
            let st = ks.advance(dt, rho, 0.0, kb, || Ok(())).unwrap();
            temp += (st.integrated_population_s * q_j_per_fission) / heat_cap_j_k;
        }
        (ks.neutron_population(), temp)
    };
    let (legacy_coarse_n, legacy_coarse_t) = run_frozen(0.025);
    let (legacy_fine_n, legacy_fine_t) = run_frozen(0.0005);
    let frozen_bound_n = (legacy_coarse_n - legacy_fine_n).abs();
    let frozen_bound_t = (legacy_coarse_t - legacy_fine_t).abs();
    assert!(
        (final_n_at_fine - legacy_coarse_n).abs() <= frozen_bound_n * 1.1 + 1.0e-6,
        "implicit vs legacy frozen coarse n mismatch: {final_n_at_fine} vs {legacy_coarse_n} (bound {frozen_bound_n})"
    );
    assert!(
        (final_n_at_fine - legacy_fine_n).abs() < 2.0e-4,
        "implicit vs legacy fine reference n mismatch: {final_n_at_fine} vs {legacy_fine_n}"
    );
    assert!(
        (final_t_at_fine - legacy_fine_t).abs() < 2.0e-4 + frozen_bound_t * 0.1,
        "implicit vs legacy fine reference T mismatch: {final_t_at_fine} vs {legacy_fine_t}"
    );
}

#[test]
fn point_reactor_adiabatic_prompt_supercritical_matches_fuchs_nordheim_within_2_pct() {
    // Classic adiabatic Fuchs–Nordheim pulse:
    //   rho_ext = 0.013 (2 * beta), beta = 0.0065 (or beta = 0), Lambda = 1e-3 s,
    //   C = 1.0e4 J/K, alpha = -5.0e-5 K^-1.
    // Prompt excess reactivity rho_p = rho_ext - beta = 0.0065.
    // Asymptotic temperature rise = 2 * rho_p / |alpha| = 260 K.
    // Total prompt burst energy E_FN = 2 * (rho_ext - beta) * C / |alpha| = 2.60e6 J.
    let heat_cap_j_k = 1.0e4_f64;
    let t0_k = 300.0_f64;
    let alpha = -5.0e-5_f64;
    let (kb, fb_budget) = default_budgets();

    // Adiabatic Fuchs-Nordheim burst requires prompt rate omega_p = (rho_ext - beta)/Lambda
    // much faster than delayed decay lambda, evaluated past t_peak and well before 1/lambda.
    for &(label, lambda_gen_s, beta, rho_ext, horizon_s, dt_s) in &[
        ("prompt-only", 1.0e-3_f64, 0.0_f64, 0.0065_f64, 3.5_f64, 0.005_f64),
        (
            "one-group-delayed",
            1.0e-4_f64,
            0.0065_f64,
            0.0130_f64,
            0.42_f64,
            0.001_f64,
        ),
    ] {
        let groups = if beta > 0.0 {
            vec![DelayedNeutronGroup {
                delayed_fraction: beta,
                decay_constant_s_inv: 0.08,
            }]
        } else {
            vec![]
        };
        let kin = Arc::new(PointKineticsModel::new(label.into(), lambda_gen_s, groups).unwrap());
        let fiss = Arc::new(
            FissionModel::new(
                label.into(),
                EnergyChannels {
                    deposited_j: 3.2e-11,
                    radiation_j: 0.0,
                    escaped_j: 0.0,
                },
                vec![],
            )
            .unwrap(),
        );
        let fb = TemperatureFeedback::new(
            "doppler-linear".into(),
            t0_k,
            250.0,
            1500.0,
            TemperatureFeedbackLaw::Linear {
                coefficient_per_kelvin: alpha,
            },
        )
        .unwrap();
        // Low initial seed power P0 = 10 W (negligible vs peak power ~ 10 MW).
        let reactor = PointReactor::from_reference_power_w(
            kin,
            fiss,
            Some(fb),
            10.0,
            0.0,
            kb,
            1.0e-7,
            fb_budget,
        )
        .unwrap();
        let init = reactor
            .initial_state(1.0, vec![0.0; usize::from(beta > 0.0)], 1.0e22, vec![])
            .unwrap();

        let mut b = SystemBuilder::new();
        let r_id = b.add("reactor", reactor, init).unwrap();
        let c_id = b
            .add("fuel", HeatCapacity::new(heat_cap_j_k).unwrap(), t0_k)
            .unwrap();
        let rh = b.port(r_id, "heat").unwrap();
        let rr = b.port(r_id, "reactivity").unwrap();
        let ch = b.port(c_id, "heat").unwrap();
        b.bond(rh, ch).unwrap();
        b.boundary(rr, Box::new(move |_, _, v| v[0] = rho_ext))
            .unwrap();

        let mut sys = b.seal().unwrap();
        let _ = sys.guess(rh, &[t0_k]);
        let steps = (horizon_s / dt_s).round() as usize;
        with_cx(|cx| {
            for _ in 0..steps {
                sys.step(dt_s, cx)
                    .unwrap_or_else(|e| panic!("{label}: {e:?}"));
            }
        });

        let fuel_t = *sys.state::<f64>(c_id).unwrap();
        let released_j = heat_cap_j_k * (fuel_t - t0_k);
        let fuchs_nordheim_j = 2.0 * (rho_ext - beta) * heat_cap_j_k / alpha.abs();
        let rel_err = (released_j - fuchs_nordheim_j).abs() / fuchs_nordheim_j;
        eprintln!(
            "[3gc12.11.21.3-fn] {label}: released={released_j:.6e} J, FN={fuchs_nordheim_j:.6e} J, rel_err={rel_err:.4e}"
        );
        assert!(
            rel_err < 0.02,
            "{label}: Fuchs-Nordheim mismatch {rel_err:.4e} (released={released_j:.6e}, expected={fuchs_nordheim_j:.6e})"
        );
        assert!(
            sys.ledger().energy_residual_j().abs() < 1.0e-4 * fuchs_nordheim_j,
            "ledger residual: {}",
            sys.ledger().energy_residual_j()
        );
    }
}

#[test]
fn point_reactor_coupled_decay_heat_after_shutdown_matches_closed_form() {
    let heat_cap_j_k = 5.0e4_f64;
    let t0_k = 500.0_f64;
    let kin = Arc::new(
        PointKineticsModel::new(
            "decay-test".into(),
            1.0e-4,
            vec![DelayedNeutronGroup {
                delayed_fraction: 0.0065,
                decay_constant_s_inv: 0.08,
            }],
        )
        .unwrap(),
    );
    let fiss = Arc::new(
        FissionModel::new(
            "decay-2g".into(),
            EnergyChannels {
                deposited_j: 2.9e-11,
                radiation_j: 0.0,
                escaped_j: 1.4e-12,
            },
            vec![
                DecayHeatGroup {
                    decay_constant_s_inv: 0.4,
                    energy_per_fission: EnergyChannels {
                        deposited_j: 1.2e-12,
                        radiation_j: 0.0,
                        escaped_j: 0.0,
                    },
                },
                DecayHeatGroup {
                    decay_constant_s_inv: 0.05,
                    energy_per_fission: EnergyChannels {
                        deposited_j: 1.8e-12,
                        radiation_j: 0.0,
                        escaped_j: 0.0,
                    },
                },
            ],
        )
        .unwrap(),
    );
    let (kb, fb_budget) = default_budgets();
    let reactor =
        PointReactor::from_reference_power_w(kin, fiss, None, 10_000.0, 0.0, kb, 1.0e-8, fb_budget)
            .unwrap();
    let e0 = [2.0e5_f64, 6.0e5_f64];
    let init = reactor
        .initial_state(0.0, vec![0.0], 1.0e24, e0.to_vec())
        .unwrap();

    let mut b = SystemBuilder::new();
    let r_id = b.add("reactor", reactor, init).unwrap();
    let c_id = b
        .add("fuel", HeatCapacity::new(heat_cap_j_k).unwrap(), t0_k)
        .unwrap();
    let rh = b.port(r_id, "heat").unwrap();
    let rr = b.port(r_id, "reactivity").unwrap();
    let rp = b.port(r_id, "power").unwrap();
    let ch = b.port(c_id, "heat").unwrap();
    b.bond(rh, ch).unwrap();
    b.boundary(rr, Box::new(|_, _, v| v[0] = -0.065)).unwrap();

    let mut sys = b.seal().unwrap();
    let _ = sys.guess(rh, &[t0_k]);
    let dt = 2.0_f64;
    let steps = 10_usize;
    with_cx(|cx| {
        for _ in 0..steps {
            sys.step(dt, cx).expect("shutdown decay step");
        }
    });
    let t_end = dt * (steps as f64);
    let expected_released_j =
        e0[0] * (1.0 - (-0.4 * t_end).exp()) + e0[1] * (1.0 - (-0.05 * t_end).exp());
    let expected_decay_w =
        0.4 * e0[0] * (-0.4 * t_end).exp() + 0.05 * e0[1] * (-0.05 * t_end).exp();
    let fuel_t = *sys.state::<f64>(c_id).unwrap();
    let actual_released_j = heat_cap_j_k * (fuel_t - t0_k);
    assert!(
        (actual_released_j - expected_released_j).abs() <= 1.0e-11 * expected_released_j,
        "integrated decay heat mismatch: {actual_released_j} vs {expected_released_j}"
    );
    let r_state = sys.state::<PointReactorState>(r_id).unwrap();
    let actual_decay_w = r_state.fission.decay_power_w().unwrap().deposited_j;
    assert!(
        (actual_decay_w - expected_decay_w).abs() <= 1.0e-12 * expected_decay_w,
        "decay power mismatch: {actual_decay_w} vs {expected_decay_w}"
    );
    let power_wire = sys.last_output(rp);
    assert_eq!(power_wire[POWER_FISSION_W], 0.0);
    assert!((power_wire[POWER_DECAY_W] - expected_decay_w).abs() <= 1.0e-12 * expected_decay_w);
    assert!(sys.ledger().energy_residual_j().abs() < 1.0e-8);
}
