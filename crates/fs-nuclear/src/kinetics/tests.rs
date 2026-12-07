use super::*;

fn budget() -> KineticsBudget {
    KineticsBudget {
        max_delayed_groups: 8,
        max_squarings: 40,
        max_taylor_terms: 24,
        population_tolerance: 1.0e-7,
        integral_tolerance_population_s: 1.0e-6,
    }
}

fn model(generation: f64, groups: &[(f64, f64)]) -> Arc<PointKineticsModel> {
    Arc::new(
        PointKineticsModel::new(
            "synthetic-equation-verification-v1".into(),
            generation,
            groups
                .iter()
                .map(|&(fraction, decay)| DelayedNeutronGroup {
                    delayed_fraction: fraction,
                    decay_constant_s_inv: decay,
                })
                .collect(),
        )
        .unwrap(),
    )
}

fn near(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "actual={actual:.17e}, expected={expected:.17e}, tolerance={tolerance:.3e}"
    );
}

#[test]
fn g1_prompt_population_and_integral_match_affine_exponential() {
    for reactivity in [-0.4_f64, 0.0, 0.2] {
        let mut state = PointKineticsState::new(model(2.0, &[]), 3.0, vec![]).unwrap();
        let duration = 4.0;
        let source = 0.7;
        let rate = reactivity / 2.0;
        let (expected_n, expected_integral) = if rate == 0.0 {
            (
                3.0 + source * duration,
                3.0 * duration + 0.5 * source * duration * duration,
            )
        } else {
            let expm1 = (rate * duration).exp_m1();
            (
                3.0 * (rate * duration).exp() + source * expm1 / rate,
                3.0 * expm1 / rate + source * (expm1 / rate - duration) / rate,
            )
        };
        let step = state
            .advance(duration, reactivity, source, budget(), || Ok(()))
            .unwrap();
        near(state.neutron_population(), expected_n, 2.0e-13);
        near(step.integrated_population_s, expected_integral, 5.0e-13);
        near(step.external_neutrons, 2.8, 1.0e-15);
        assert!(step.population_balance_residual.abs() < 1.0e-12);
    }
}

#[test]
fn g1_one_group_matches_independent_two_eigenmode_solution() {
    let generation = 0.02;
    let beta = 0.1;
    let decay = 0.3;
    let n0 = 2.0;
    let c0 = 0.7;
    let duration = 2.0;
    for reactivity in [-0.02_f64, 0.01, 0.12] {
        let a = (reactivity - beta) / generation;
        let b = beta / generation;
        let separation = ((a + decay) * (a + decay) + 4.0 * decay * b).sqrt();
        let slow = 0.5 * (a - decay + separation);
        let fast = 0.5 * (a - decay - separation);
        let slow_coefficient = (a * n0 + decay * c0 - fast * n0) / separation;
        let fast_coefficient = n0 - slow_coefficient;
        let slow_n = slow_coefficient * (slow * duration).exp();
        let fast_n = fast_coefficient * (fast * duration).exp();
        let expected_n = slow_n + fast_n;
        let expected_c = (slow * slow_n + fast * fast_n - a * expected_n) / decay;
        let expected_integral = slow_coefficient * (slow * duration).exp_m1() / slow
            + fast_coefficient * (fast * duration).exp_m1() / fast;
        let mut state =
            PointKineticsState::new(model(generation, &[(beta, decay)]), n0, vec![c0]).unwrap();
        let step = state
            .advance(duration, reactivity, 0.0, budget(), || Ok(()))
            .unwrap();
        near(state.neutron_population(), expected_n, 5.0e-12);
        near(state.precursor_populations()[0], expected_c, 3.0e-11);
        near(step.integrated_population_s, expected_integral, 8.0e-12);
        assert!(state.neutron_population() >= 0.0 && state.precursor_populations()[0] >= 0.0);
    }
}

#[test]
fn g1_multigroup_critical_equilibrium_and_population_time_are_preserved() {
    let data = model(
        0.002,
        &[(0.001, 0.03), (0.002, 0.2), (0.001, 0.9), (0.0005, 3.0)],
    );
    let precursors = data.equilibrium_precursors(2.0).unwrap();
    let mut state = PointKineticsState::new(data, 2.0, precursors.clone()).unwrap();
    let step = state.advance(40.0, 0.0, 0.0, budget(), || Ok(())).unwrap();
    near(state.neutron_population(), 2.0, 2.0e-11);
    for (&actual, &expected) in state.precursor_populations().iter().zip(&precursors) {
        near(actual, expected, 3.0e-10);
    }
    near(step.integrated_population_s, 80.0, 1.0e-9);
    assert!(step.population_balance_residual.abs() < 1.0e-9);
}

#[test]
fn g1_stiff_prompt_relaxation_uses_logarithmic_scaling() {
    let generation = 1.0e-7;
    let beta = 0.1;
    let decay = 1.0;
    let rate = beta / generation + decay;
    let equilibrium_n = decay / rate;
    let mut state =
        PointKineticsState::new(model(generation, &[(beta, decay)]), 1.0, vec![0.0]).unwrap();
    let tolerance = KineticsBudget {
        population_tolerance: 1.0e-5,
        integral_tolerance_population_s: 1.0e-5,
        ..budget()
    };
    let step = state.advance(1.0, 0.0, 0.0, tolerance, || Ok(())).unwrap();
    let expected_n = equilibrium_n + (1.0 - equilibrium_n) * (-rate).exp();
    let expected_integral = equilibrium_n + (1.0 - equilibrium_n) * -(-rate).exp_m1() / rate;
    near(state.neutron_population(), expected_n, 2.0e-14);
    near(state.precursor_populations()[0], 1.0 - expected_n, 2.0e-8);
    near(step.integrated_population_s, expected_integral, 3.0e-14);
    assert!(step.squarings < 30 && step.taylor_terms <= 24);
}

#[test]
fn g1_source_builds_precursors_and_shutdown_retains_them() {
    let data = model(0.1, &[(0.1, 0.2)]);
    let mut state = PointKineticsState::new(data, 0.0, vec![0.0]).unwrap();
    let irradiation = state.advance(4.0, 0.0, 3.0, budget(), || Ok(())).unwrap();
    near(
        state.neutron_population() + state.precursor_populations()[0],
        12.0,
        3.0e-12,
    );
    assert!(irradiation.integrated_population_s > 0.0);
    let precursor_history = state.precursor_populations()[0];
    let cooled = state.advance(2.0, -0.4, 0.0, budget(), || Ok(())).unwrap();
    assert!(state.precursor_populations()[0] > 0.0);
    assert!(state.precursor_populations()[0] < precursor_history);
    assert!(state.neutron_population() > 0.0 && cooled.integrated_population_s > 0.0);
    near(cooled.population_balance_residual, 0.0, 1.0e-11);
}

#[test]
fn g3_partitioned_integrals_and_g5_checkpoint_replay_agree() {
    let data = model(0.07, &[(0.03, 0.2), (0.02, 0.9)]);
    let start = PointKineticsState::new(data, 1.7, vec![0.6, 0.2]).unwrap();
    let (whole, report) = start.trial(3.0, 0.01, 0.3, budget(), || Ok(())).unwrap();
    let replay = start.trial(3.0, 0.01, 0.3, budget(), || Ok(())).unwrap();
    assert_eq!((whole.clone(), report), replay);
    let mut partitioned = start;
    let mut integrated = 0.0;
    for _ in 0..30 {
        integrated += partitioned
            .advance(0.1, 0.01, 0.3, budget(), || Ok(()))
            .unwrap()
            .integrated_population_s;
    }
    near(
        partitioned.neutron_population(),
        whole.neutron_population(),
        2.0e-12,
    );
    for (&actual, &expected) in partitioned
        .precursor_populations()
        .iter()
        .zip(whole.precursor_populations())
    {
        near(actual, expected, 2.0e-12);
    }
    near(integrated, report.integrated_population_s, 4.0e-12);
}

#[test]
fn g0_zero_duration_and_vacuum_are_exact_but_validate_inputs() {
    let start = PointKineticsState::new(model(0.1, &[(0.2, 0.3)]), 2.0, vec![4.0]).unwrap();
    let no_work = KineticsBudget {
        max_squarings: 0,
        max_taylor_terms: 0,
        population_tolerance: 0.0,
        integral_tolerance_population_s: 0.0,
        ..budget()
    };
    let (unchanged, report) = start.trial(0.0, 0.1, 1.0, no_work, || Ok(())).unwrap();
    assert_eq!(unchanged, start);
    assert_eq!(report, KineticsStep::default());
    assert!(start.trial(0.0, f64::NAN, 0.0, no_work, || Ok(())).is_err());
    let vacuum = PointKineticsState::new(model(0.1, &[(0.2, 0.3)]), 0.0, vec![0.0]).unwrap();
    let (unchanged, report) = vacuum.trial(10.0, 0.5, 0.0, no_work, || Ok(())).unwrap();
    assert_eq!(unchanged, vacuum);
    assert_eq!(report.integrated_population_s, 0.0);
    assert_eq!(report.squarings, 0);
}

#[test]
fn g1_tiny_interval_retains_positive_population_time() {
    let mut state = PointKineticsState::new(model(0.001, &[(0.01, 0.1)]), 1.0, vec![0.0]).unwrap();
    let report = state
        .advance(1.0e-14, -0.02, 0.0, budget(), || Ok(()))
        .unwrap();
    assert!(report.integrated_population_s > 0.0);
    near(report.integrated_population_s, 1.0e-14, 2.0e-27);
    assert!(state.neutron_population() <= 1.0);
    assert!(state.precursor_populations()[0] > 0.0);
}

#[test]
fn g4_cancellation_work_accuracy_and_overflow_refuse_atomically() {
    let start = PointKineticsState::new(model(0.1, &[(0.2, 0.3)]), 2.0, vec![4.0]).unwrap();
    let mut state = start.clone();
    let mut polls = 0;
    let cancellation = state.advance(4.0, 0.1, 0.4, budget(), || {
        polls += 1;
        if polls == 30 {
            Err(KineticsError::Cancelled)
        } else {
            Ok(())
        }
    });
    assert_eq!(cancellation, Err(KineticsError::Cancelled));
    assert_eq!(state, start);
    for limited in [
        KineticsBudget {
            max_delayed_groups: 0,
            ..budget()
        },
        KineticsBudget {
            max_squarings: 0,
            ..budget()
        },
        KineticsBudget {
            max_taylor_terms: 1,
            ..budget()
        },
        KineticsBudget {
            population_tolerance: 0.0,
            ..budget()
        },
        KineticsBudget {
            integral_tolerance_population_s: 0.0,
            ..budget()
        },
    ] {
        assert!(matches!(
            state.advance(4.0, 0.1, 0.4, limited, || Ok(())),
            Err(KineticsError::Budget(_))
        ));
        assert_eq!(state, start);
    }
    let mut exploding = PointKineticsState::new(model(1.0e-6, &[]), 1.0, vec![]).unwrap();
    let before = exploding.clone();
    assert_eq!(
        exploding.advance(0.01, 0.5, 0.0, budget(), || Ok(())),
        Err(KineticsError::Arithmetic)
    );
    assert_eq!(exploding, before);
}

#[test]
fn g0_invalid_data_and_mismatched_precursor_history_are_rejected() {
    assert!(PointKineticsModel::new(" ".into(), 1.0, vec![]).is_err());
    assert!(PointKineticsModel::new("x".into(), 0.0, vec![]).is_err());
    assert!(
        PointKineticsModel::new(
            "x".into(),
            1.0,
            vec![DelayedNeutronGroup {
                delayed_fraction: 1.0,
                decay_constant_s_inv: 0.2,
            }]
        )
        .is_err()
    );
    assert!(
        PointKineticsModel::new(
            "x".into(),
            1.0,
            vec![DelayedNeutronGroup {
                delayed_fraction: -0.1,
                decay_constant_s_inv: 0.2,
            }]
        )
        .is_err()
    );
    let data = model(0.1, &[(0.2, 0.3)]);
    assert!(PointKineticsState::new(Arc::clone(&data), 1.0, vec![]).is_err());
    assert!(PointKineticsState::new(data, 1.0, vec![f64::NAN]).is_err());
}

#[test]
fn g1_explicit_linear_and_log_temperature_feedback_obey_domains() {
    let linear = TemperatureFeedback::new(
        "synthetic-linear-fit".into(),
        300.0,
        250.0,
        1200.0,
        TemperatureFeedbackLaw::Linear {
            coefficient_per_kelvin: -2.0e-5,
        },
    )
    .unwrap();
    let logarithmic = TemperatureFeedback::new(
        "synthetic-doppler-fit".into(),
        600.0,
        300.0,
        1500.0,
        TemperatureFeedbackLaw::Logarithmic {
            coefficient: -0.008,
        },
    )
    .unwrap();
    assert_eq!(linear.reactivity_shift(300.0).unwrap(), 0.0);
    near(linear.reactivity_shift(800.0).unwrap(), -0.01, 1.0e-17);
    near(
        logarithmic.reactivity_shift(1200.0).unwrap(),
        -0.008 * 2.0_f64.ln(),
        1.0e-17,
    );
    assert!(linear.reactivity_shift(1201.0).is_err());
    assert!(logarithmic.reactivity_shift(0.0).is_err());
    assert!(logarithmic.reactivity_shift(f64::NAN).is_err());
    let data = model(0.1, &[(0.01, 0.2)]);
    let equilibrium = data.equilibrium_precursors(1.0).unwrap();
    let start = PointKineticsState::new(data, 1.0, equilibrium).unwrap();
    let cool = start
        .trial(
            1.0,
            0.005 + linear.reactivity_shift(300.0).unwrap(),
            0.0,
            budget(),
            || Ok(()),
        )
        .unwrap();
    let hot = start
        .trial(
            1.0,
            0.005 + linear.reactivity_shift(800.0).unwrap(),
            0.0,
            budget(),
            || Ok(()),
        )
        .unwrap();
    assert!(cool.0.neutron_population() > 1.0);
    assert!(hot.0.neutron_population() < 1.0);
    assert!(hot.1.integrated_population_s < cool.1.integrated_population_s);
}

fn rel_near(actual: f64, expected: f64, max_rel_err: f64) {
    let denom = expected.abs().max(f64::MIN_POSITIVE);
    let rel = (actual - expected).abs() / denom;
    assert!(
        rel <= max_rel_err,
        "actual={actual:.17e}, expected={expected:.17e}, rel_err={rel:.3e}, max_rel_err={max_rel_err:.3e}"
    );
}

fn bisect_monotone(mut f: impl FnMut(f64) -> f64, mut lo: f64, mut hi: f64) -> f64 {
    let mut flo = f(lo);
    let fhi = f(hi);
    assert!(
        flo * fhi <= 0.0,
        "root not bracketed on [{lo:.12e}, {hi:.12e}]: f(lo)={flo:.3e}, f(hi)={fhi:.3e}"
    );
    for _ in 0..120 {
        let mid = 0.5 * (lo + hi);
        if mid == lo || mid == hi {
            return mid;
        }
        let fmid = f(mid);
        if fmid == 0.0 {
            return mid;
        }
        if (flo < 0.0 && fmid < 0.0) || (flo > 0.0 && fmid > 0.0) {
            lo = mid;
            flo = fmid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn g1_prompt_jump_matches_beta_over_beta_minus_rho_to_1e_8() {
    // Test fixture: Keepin (1965) U-235 thermal 6-group delayed fractions and decay constants,
    // plus a 1-group model, with small prompt generation time so t = 35 * Lambda / (beta - rho)
    // settles past the prompt transient (exp(-35) ~ 6e-16) before precursors drift by 1e-8.
    let one_group = [(0.006_502, 0.08)];
    let six_group = [
        (0.000_215, 0.0124),
        (0.001_424, 0.0305),
        (0.001_274, 0.111),
        (0.002_568, 0.301),
        (0.000_748, 1.14),
        (0.000_273, 3.01),
    ];
    let generation_s = 1.0e-12;
    let mut workspace = PointKineticsWorkspace::with_delayed_groups(6);

    for (label, groups) in [("one-group", &one_group[..]), ("six-group", &six_group[..])] {
        let data = model(generation_s, groups);
        let beta = data.delayed_fraction();
        let n0 = 2.5;
        let eq = data.equilibrium_precursors(n0).unwrap();
        let initial_total: f64 = n0 + eq.iter().sum::<f64>();
        for frac in [-0.5_f64, -0.1, 0.1, 0.25, 0.5] {
            let rho = frac * beta;
            let tau_prompt = generation_s / (beta - rho);
            let dt = 35.0 * tau_prompt;
            let expected_n = n0 * beta / (beta - rho);
            let scaled_budget = KineticsBudget {
                max_delayed_groups: 8,
                max_squarings: 48,
                max_taylor_terms: 48,
                population_tolerance: initial_total * 1.0e-9,
                integral_tolerance_population_s: (initial_total * dt * 1.0e-9).max(1.0e-15),
            };
            let mut state = PointKineticsState::new(Arc::clone(&data), n0, eq.clone()).unwrap();
            let step = state
                .advance_with_workspace(dt, rho, 0.0, scaled_budget, &mut workspace, || Ok(()))
                .unwrap_or_else(|e| panic!("{label} frac={frac} failed: {e}"));
            rel_near(state.neutron_population(), expected_n, 1.0e-8);

            // Cross-check parity against the retained Taylor reference solver.
            let ref_start = PointKineticsState::new(Arc::clone(&data), n0, eq.clone()).unwrap();
            let (ref_end, ref_step) = ref_start
                .trial_taylor_reference(dt, rho, 0.0, scaled_budget, || Ok(()))
                .unwrap_or_else(|e| panic!("{label} frac={frac} taylor ref failed: {e}"));
            rel_near(
                state.neutron_population(),
                ref_end.neutron_population(),
                1.0e-10,
            );
            rel_near(
                step.integrated_population_s,
                ref_step.integrated_population_s,
                1.0e-10,
            );
        }
    }
}

#[test]
fn g1_one_group_stable_period_matches_closed_form_to_1e_8() {
    let generation_s = 1.0e-4;
    let beta = 0.0065;
    let decay = 0.08;
    let data = model(generation_s, &[(beta, decay)]);
    let eq = data.equilibrium_precursors(1.0).unwrap();
    let mut workspace = PointKineticsWorkspace::with_delayed_groups(1);

    for frac in [-0.25_f64, -0.1, 0.1, 0.25, 0.5] {
        let rho = frac * beta;
        // Exact one-group inhour quadratic: Lambda*w^2 + (beta - rho + Lambda*lambda)*w - rho*lambda = 0.
        let b_coef = beta - rho + generation_s * decay;
        let disc = (b_coef * b_coef + 4.0 * generation_s * rho * decay).sqrt();
        // Cancellation-free dominant root w0 > -decay.
        let omega_0 = (2.0 * rho * decay) / (b_coef + disc);
        let expected_period = 1.0 / omega_0;

        // Advance well past the prompt root (~ -(beta - rho)/Lambda ~ -32.. -81 s^-1).
        let mut state = PointKineticsState::new(Arc::clone(&data), 1.0, eq.clone()).unwrap();
        let settle_dt = 2.0;
        let measure_dt = 5.0;
        let settle_scale: f64 = 1.0 + eq[0];
        let settle_budget = KineticsBudget {
            max_delayed_groups: 4,
            max_squarings: 48,
            max_taylor_terms: 48,
            population_tolerance: settle_scale * (omega_0 * settle_dt).exp().max(1.0) * 1.0e-9,
            integral_tolerance_population_s: settle_scale
                * settle_dt
                * (omega_0 * settle_dt).exp().max(1.0)
                * 1.0e-9,
        };
        state
            .advance_with_workspace(
                settle_dt,
                rho,
                0.0,
                settle_budget,
                &mut workspace,
                || Ok(()),
            )
            .unwrap();
        let n1 = state.neutron_population();
        let m_scale = n1 + state.precursor_populations()[0];
        let measure_budget = KineticsBudget {
            max_delayed_groups: 4,
            max_squarings: 48,
            max_taylor_terms: 48,
            population_tolerance: m_scale * (omega_0 * measure_dt).exp().max(1.0) * 1.0e-9,
            integral_tolerance_population_s: m_scale
                * measure_dt
                * (omega_0 * measure_dt).exp().max(1.0)
                * 1.0e-9,
        };
        state
            .advance_with_workspace(measure_dt, rho, 0.0, measure_budget, &mut workspace, || {
                Ok(())
            })
            .unwrap();
        let n2 = state.neutron_population();
        let measured_period = measure_dt / (n2 / n1).ln();
        rel_near(measured_period, expected_period, 1.0e-8);
    }
}

#[test]
fn g1_six_group_keepin_inhour_roots_match_to_1e_8() {
    // Keepin (1965) U-235 thermal fission 6-group delayed-neutron data (test oracle only).
    let groups = [
        (0.000_215, 0.0124),
        (0.001_424, 0.0305),
        (0.001_274, 0.111),
        (0.002_568, 0.301),
        (0.000_748, 1.14),
        (0.000_273, 3.01),
    ];
    let generation_s = 1.0e-4;
    let data = model(generation_s, &groups);
    let beta = data.delayed_fraction();
    let eq = data.equilibrium_precursors(1.0).unwrap();
    let eq_total: f64 = 1.0 + eq.iter().sum::<f64>();
    let mut workspace = PointKineticsWorkspace::with_delayed_groups(6);

    for (frac, settle_steps, step_dt) in [
        (0.1_f64, 120_usize, 10.0_f64),
        (-0.1_f64, 260_usize, 10.0_f64),
        (0.5_f64, 20_usize, 10.0_f64),
    ] {
        let rho = frac * beta;
        let inhour = |w: f64| -> f64 {
            w * generation_s
                + groups
                    .iter()
                    .map(|&(bi, li)| w * bi / (w + li))
                    .sum::<f64>()
                - rho
        };
        // Solve all 7 interlaced inhour roots:
        // omega_0 > -lambda_0 > omega_1 > -lambda_1 > ... > omega_5 > -lambda_5 > omega_6.
        let mut roots = [0.0_f64; 7];
        roots[0] = bisect_monotone(inhour, -groups[0].1 + 1.0e-12, 100.0);
        for i in 0..5 {
            roots[i + 1] =
                bisect_monotone(inhour, -groups[i + 1].1 + 1.0e-12, -groups[i].1 - 1.0e-12);
        }
        let mut low = -groups[5].1 - 1.0;
        while inhour(low) > 0.0 {
            low *= 2.0;
        }
        roots[6] = bisect_monotone(inhour, low, -groups[5].1 - 1.0e-12);

        // Exact Laplace-transform modal amplitudes from critical equilibrium n(0) = 1.
        let mut amps = [0.0_f64; 7];
        for (k, &wk) in roots.iter().enumerate() {
            let deriv = generation_s
                + groups
                    .iter()
                    .map(|&(bi, li)| bi * li / ((wk + li) * (wk + li)))
                    .sum::<f64>();
            amps[k] = rho / (wk * deriv);
        }
        rel_near(amps.iter().sum::<f64>(), 1.0, 1.0e-13);

        // 1. Verify full 7-mode spectral solution (prompt + all 6 delayed modes) across timescales.
        for dt in [0.005_f64, 0.05, 0.5, 5.0] {
            let expected_n: f64 = roots
                .iter()
                .zip(&amps)
                .map(|(&wk, &ak)| ak * (wk * dt).exp())
                .sum();
            let expected_int: f64 = roots
                .iter()
                .zip(&amps)
                .map(|(&wk, &ak)| ak * (wk * dt).exp_m1() / wk)
                .sum();
            let growth = (roots[0] * dt).exp().max(1.0);
            let b = KineticsBudget {
                max_delayed_groups: 8,
                max_squarings: 48,
                max_taylor_terms: 48,
                population_tolerance: eq_total * growth * 1.0e-8,
                integral_tolerance_population_s: eq_total * growth * dt * 1.0e-8,
            };
            let mut state = PointKineticsState::new(Arc::clone(&data), 1.0, eq.clone()).unwrap();
            let step = state
                .advance_with_workspace(dt, rho, 0.0, b, &mut workspace, || Ok(()))
                .unwrap();
            rel_near(state.neutron_population(), expected_n, 1.0e-8);
            rel_near(step.integrated_population_s, expected_int, 1.0e-8);
            for (i, &(bi, li)) in groups.iter().enumerate() {
                let expected_ci: f64 = roots
                    .iter()
                    .zip(&amps)
                    .map(|(&wk, &ak)| ak * bi / (generation_s * (wk + li)) * (wk * dt).exp())
                    .sum();
                rel_near(state.precursor_populations()[i], expected_ci, 1.0e-8);
            }
            if (dt - 0.5).abs() < 1.0e-12 {
                let ref_start =
                    PointKineticsState::new(Arc::clone(&data), 1.0, eq.clone()).unwrap();
                let (ref_end, ref_step) = ref_start
                    .trial_taylor_reference(dt, rho, 0.0, b, || Ok(()))
                    .unwrap();
                rel_near(
                    state.neutron_population(),
                    ref_end.neutron_population(),
                    1.0e-9,
                );
                rel_near(
                    step.integrated_population_s,
                    ref_step.integrated_population_s,
                    1.0e-9,
                );
            }
        }

        // 2. Verify direct dominant eigenvector invariance for omega_0.
        let eigen_precursors: Vec<f64> = groups
            .iter()
            .map(|&(bi, li)| bi / (generation_s * (roots[0] + li)))
            .collect();
        let eigen_total: f64 = 1.0 + eigen_precursors.iter().sum::<f64>();
        let eigen_dt = 4.0;
        let eigen_growth = (roots[0] * eigen_dt).exp();
        let eigen_budget = KineticsBudget {
            max_delayed_groups: 8,
            max_squarings: 48,
            max_taylor_terms: 48,
            population_tolerance: eigen_total * eigen_growth.max(1.0) * 1.0e-8,
            integral_tolerance_population_s: eigen_total
                * eigen_growth.max(1.0)
                * eigen_dt
                * 1.0e-8,
        };
        let mut eigen_state =
            PointKineticsState::new(Arc::clone(&data), 1.0, eigen_precursors.clone()).unwrap();
        eigen_state
            .advance_with_workspace(eigen_dt, rho, 0.0, eigen_budget, &mut workspace, || Ok(()))
            .unwrap();
        let measured_eigen_omega = eigen_state.neutron_population().ln() / eigen_dt;
        rel_near(measured_eigen_omega, roots[0], 1.0e-8);

        // 3. Verify asymptotic dominant inverse period emerges from critical equilibrium.
        let mut state = PointKineticsState::new(Arc::clone(&data), 1.0, eq.clone()).unwrap();
        let per_step_growth = (roots[0] * step_dt).exp().max(1.0);
        for _ in 0..settle_steps {
            let cur_total =
                state.neutron_population() + state.precursor_populations().iter().sum::<f64>();
            let b = KineticsBudget {
                max_delayed_groups: 8,
                max_squarings: 48,
                max_taylor_terms: 48,
                population_tolerance: cur_total * per_step_growth * 1.0e-8,
                integral_tolerance_population_s: cur_total * per_step_growth * step_dt * 1.0e-8,
            };
            state
                .advance_with_workspace(step_dt, rho, 0.0, b, &mut workspace, || Ok(()))
                .unwrap();
        }
        let n1 = state.neutron_population();
        let cur_total = n1 + state.precursor_populations().iter().sum::<f64>();
        let measure_budget = KineticsBudget {
            max_delayed_groups: 8,
            max_squarings: 48,
            max_taylor_terms: 48,
            population_tolerance: cur_total * per_step_growth * 1.0e-8,
            integral_tolerance_population_s: cur_total * per_step_growth * step_dt * 1.0e-8,
        };
        state
            .advance_with_workspace(step_dt, rho, 0.0, measure_budget, &mut workspace, || Ok(()))
            .unwrap();
        let measured_omega = (state.neutron_population() / n1).ln() / step_dt;
        rel_near(measured_omega, roots[0], 1.0e-8);
    }
}

#[test]
fn g4_extreme_stiffness_refuses_without_clamping() {
    let groups = [
        (0.000_215, 0.0124),
        (0.001_424, 0.0305),
        (0.001_274, 0.111),
        (0.002_568, 0.301),
        (0.000_748, 1.14),
        (0.000_273, 3.01),
    ];
    let data = model(1.0e-18, &groups);
    let start = PointKineticsState::new(Arc::clone(&data), 1.0, vec![0.0; 6]).unwrap();
    let mut state = start.clone();
    let mut workspace = PointKineticsWorkspace::with_delayed_groups(6);

    // R * dt ~ 6.5e-3 / 1e-18 * 100 = 6.5e17 (~60 squarings) exceeds max_squarings = 40.
    let err = state
        .advance_with_workspace(100.0, 0.001, 0.0, budget(), &mut workspace, || Ok(()))
        .expect_err("extreme stiffness beyond squaring budget must refuse, not clamp");
    assert_eq!(err, KineticsError::Budget("matrix squarings"));
    assert_eq!(state, start);

    // Even with generous squarings, unrepresentable roundoff amplification or underflow refuses atomically.
    let huge_squarings = KineticsBudget {
        max_squarings: 200,
        max_taylor_terms: 64,
        ..budget()
    };
    let err_loose = state
        .advance_with_workspace(100.0, 0.001, 0.0, huge_squarings, &mut workspace, || Ok(()))
        .expect_err("extreme cyclic binary64 stiffness must refuse, not clamp");
    assert!(
        matches!(
            err_loose,
            KineticsError::Budget(_) | KineticsError::Arithmetic
        ),
        "unexpected error variant: {err_loose:?}"
    );
    assert_eq!(state, start);

    // Rate overflow refuses as Arithmetic without clamping: (0.01 - (-10.0)) / MIN_POSITIVE > f64::MAX.
    let overflow_model = model(f64::MIN_POSITIVE, &[(0.01, 0.1)]);
    let overflow_start = PointKineticsState::new(overflow_model, 1.0, vec![0.0]).unwrap();
    let mut overflow_state = overflow_start.clone();
    let overflow_err = overflow_state
        .advance_with_workspace(1.0, -10.0, 0.0, budget(), &mut workspace, || Ok(()))
        .expect_err("overflowing removal rate must refuse");
    assert_eq!(overflow_err, KineticsError::Arithmetic);
    assert_eq!(overflow_state, overflow_start);
}
