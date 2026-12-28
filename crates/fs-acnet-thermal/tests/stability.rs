//! The classification on balances with closed forms: one or two temperatures
//! `x`, unit conductance, `dx/dt = made(x) - x`.

use fs_acnet_thermal::ElectrothermalError;
use fs_acnet_thermal::stability::{
    EnergyBalance, Equilibrium, Outcome, Question, StabilityControls, StabilityError, Transient,
    TransientEnd, classify, march,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};

struct Toy {
    made: fn(&[f64]) -> Vec<f64>,
    /// Where the table of `made` ends.
    top: f64,
    capacity: Vec<f64>,
}

impl EnergyBalance for Toy {
    fn heat(&self, x: &[f64], _: &Cx<'_>) -> Result<Vec<f64>, ElectrothermalError> {
        match x.iter().find(|x| **x > self.top) {
            Some(&temperature_k) => Err(ElectrothermalError::OutsideResistance {
                installation: "toy".to_string(),
                cable: "toy".to_string(),
                temperature_k,
            }),
            None => Ok((self.made)(x)),
        }
    }

    fn temperatures(&self, heat: &[f64], _: &Cx<'_>) -> Result<Vec<f64>, ElectrothermalError> {
        Ok(heat.to_vec())
    }

    fn capacity(&self) -> &[f64] {
        &self.capacity
    }
}

fn toy(made: fn(&[f64]) -> Vec<f64>) -> Toy {
    Toy {
        made,
        top: f64::INFINITY,
        capacity: vec![1.0],
    }
}

/// `a (1 + x^2) - x` is zero at `(1 -+ sqrt(1 - 4 a^2)) / (2 a)` and nowhere
/// for `a` above 0.5.
fn bent(x: &[f64]) -> Vec<f64> {
    vec![0.4 * x[0].mul_add(x[0], 1.0)]
}

fn past_the_fold(x: &[f64]) -> Vec<f64> {
    vec![0.6 * x[0].mul_add(x[0], 1.0)]
}

/// Counterexample D of the franken_electrician plan (App. B.15).
fn falling(x: &[f64]) -> Vec<f64> {
    vec![2.0 * (2.0 - x[0]).exp()]
}

fn controls() -> StabilityControls {
    StabilityControls {
        temperature_tolerance_k: 1e-7,
        newton_max_iterations: 20,
        least_current_step: 1e-3,
        largest_jump_k: 1.0,
        transient_tolerance_k: 1e-4,
        end_time_s: 1e3,
        max_time_steps: 20_000,
    }
}

fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let key = StreamKey {
            seed: 0x0000_57AB_1117_0001,
            kernel_id: 62,
            tile: 0,
            iteration: 0,
        };
        f(&Cx::new(
            gate,
            arena,
            key,
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn ask(balance: &Toy, limit: f64, near: Option<f64>) -> Result<Outcome, StabilityError> {
    ask_with(balance, limit, near, &controls())
}

fn ask_with(
    balance: &Toy,
    limit: f64,
    near: Option<f64>,
    controls: &StabilityControls,
) -> Result<Outcome, StabilityError> {
    let limits_k = vec![limit; balance.capacity.len()];
    let near: Option<Vec<f64>> = near.map(|x| vec![x]);
    let question = Question {
        limits_k: &limits_k,
        start_k: None,
        near_k: near.as_deref(),
    };
    with_cx(&CancelGate::new(), |cx| {
        classify(balance, &question, controls, cx)
    })
}

fn assert_near(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: {actual} against {expected}"
    );
}

fn assert_state(state: &Equilibrium, x: f64, rate: f64) {
    assert_near(state.temperatures_k[0], x, 1e-6, "equilibrium");
    assert_near(state.heat_w_per_m[0], x, 1e-6, "heat");
    let stability = state.stability;
    assert_near(stability.largest_real_part_per_s, rate, 1e-4, "rate");
    assert_eq!(stability.stable, rate < 0.0);
    assert_eq!(stability.negative_definite, Some(rate < 0.0));
}

#[test]
fn a_stable_state_whose_naive_iteration_diverges_is_stable() {
    let balance = toy(falling);
    match ask(&balance, 3.0, None).unwrap() {
        Outcome::EquilibriumWithinLimit(state) => assert_state(&state, 2.0, -3.0),
        other => panic!("{other:?}"),
    }
    // The planted mistake: judging by the iteration, which has slope -2.
    let mut x = [2.01];
    for _ in 0..20 {
        x[0] = falling(&x)[0];
    }
    assert!((x[0] - 2.0).abs() > 0.5, "{x:?}");
    // The same state above its limit.
    match ask(&balance, 1.5, None).unwrap() {
        Outcome::EquilibriumAboveLimit {
            equilibrium,
            conductors,
        } => {
            assert_state(&equilibrium, 2.0, -3.0);
            assert_eq!(conductors, [0]);
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn of_two_states_the_unloaded_one_leads_to_the_lower() {
    let balance = toy(bent);
    match ask(&balance, 5.0, None).unwrap() {
        Outcome::EquilibriumWithinLimit(state) => assert_state(&state, 0.5, -0.6),
        other => panic!("{other:?}"),
    }
    // The upper one is a balance too, and no operating point.
    match ask(&balance, 5.0, Some(2.1)).unwrap() {
        Outcome::UnstableEquilibrium {
            equilibrium,
            transient,
        } => {
            assert_state(&equilibrium, 2.0, 0.6);
            match transient.end {
                TransientEnd::Settled(state) => assert_state(&state, 0.5, -0.6),
                other => panic!("{other:?}"),
            }
        }
        other => panic!("{other:?}"),
    }
    // Above it the temperature runs away, below it falls back.
    let from = |x: f64| -> Transient {
        with_cx(&CancelGate::new(), |cx| {
            march(&balance, &[5.0], Some(&[x]), &controls(), cx)
        })
        .unwrap()
    };
    assert!(matches!(
        from(2.1).end,
        TransientEnd::Crossed {
            conductor: 0,
            least_rate_k_per_s,
            ..
        } if least_rate_k_per_s > 0.06
    ));
    assert!(matches!(from(1.9).end, TransientEnd::Settled(_)));
}

#[test]
fn past_the_fold_the_trajectory_shows_the_runaway() {
    match ask(&toy(past_the_fold), 5.0, None).unwrap() {
        Outcome::RunawayDemonstrated {
            conductor,
            rising_since_s,
            least_rate_k_per_s,
            trajectory,
        } => {
            assert_eq!((conductor, rising_since_s), (0, 0.0));
            // The smallest of 0.6 (1 + x^2) - x is 0.6 - 1/2.4.
            let slowest = 0.6 - 1.0 / 2.4;
            assert!(least_rate_k_per_s > slowest - 1e-4 && least_rate_k_per_s < slowest + 2e-3);
            // The time to reach x, in closed form.
            let w = 0.44f64.sqrt();
            for point in &trajectory {
                let x = point.temperatures_k[0];
                let time = 2.0 / w * ((1.2f64.mul_add(x, -1.0) / w).atan() + (1.0 / w).atan());
                assert_near(point.time_s, time, 3e-3, "time");
            }
            assert!(trajectory.last().unwrap().temperatures_k[0] > 5.0);
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn the_end_of_a_table_is_neither_runaway_nor_its_absence() {
    let ended = |balance: &Toy, limit: f64| match ask(balance, limit, None).unwrap() {
        Outcome::CardDomainExhausted { end, trajectory } => {
            assert!(matches!(end, ElectrothermalError::OutsideResistance { .. }));
            let last = trajectory.last().unwrap().temperatures_k[0];
            assert!(last > 2.9 && last <= 3.0, "{last}");
        }
        other => panic!("{other:?}"),
    };
    let mut runs_away = toy(past_the_fold);
    runs_away.top = 3.0;
    ended(&runs_away, 10.0);
    // This one has a stable state at 4, beyond the table.
    let mut settles_beyond = toy(|_| vec![4.0]);
    settles_beyond.top = 3.0;
    ended(&settles_beyond, 10.0);
    // A limit inside the table was passed before it ended.
    assert!(matches!(
        ask(&runs_away, 2.5, None).unwrap(),
        Outcome::RunawayDemonstrated { .. }
    ));
}

#[test]
fn a_search_that_does_not_finish_is_only_a_numerical_outcome() {
    let mut one_step = controls();
    one_step.newton_max_iterations = 1;
    one_step.max_time_steps = 200;
    for near in [None, Some(1.0)] {
        assert!(matches!(
            ask_with(&toy(falling), 3.0, near, &one_step),
            Err(StabilityError::NumericalNonconvergence { .. })
        ));
    }
    // Neither is a transient that is still moving when its time is up.
    let mut short = controls();
    short.end_time_s = 0.5;
    match ask_with(&toy(past_the_fold), 5.0, None, &short).unwrap_err() {
        StabilityError::Undecided {
            time_s,
            temperatures_k,
        } => {
            assert_near(time_s, 0.5, 1e-9, "time");
            assert!(temperatures_k[0] < 0.3);
        }
        other => panic!("{other:?}"),
    }
    let gate = CancelGate::new();
    gate.request();
    let question = Question {
        limits_k: &[3.0],
        start_k: None,
        near_k: None,
    };
    let cancelled = with_cx(&gate, |cx| {
        classify(&toy(falling), &question, &controls(), cx)
    });
    assert_eq!(cancelled.unwrap_err(), StabilityError::Cancelled);
}

/// `D - G = [[1, -4], [2, -3]]`, at rest at (1, 1).
fn turning(x: &[f64]) -> Vec<f64> {
    vec![
        2.0f64.mul_add(x[0], (-4.0f64).mul_add(x[1], 3.0)),
        2.0f64.mul_add(x[0], (-2.0f64).mul_add(x[1], 1.0)),
    ]
}

#[test]
fn without_symmetry_the_heat_capacities_decide() {
    let mut limits = controls();
    limits.largest_jump_k = 10.0;
    let mut balance = toy(turning);
    balance.capacity = vec![1.0, 1.0];
    match ask_with(&balance, 50.0, None, &limits).unwrap() {
        Outcome::EquilibriumWithinLimit(state) => {
            assert_near(state.temperatures_k[0], 1.0, 1e-6, "first");
            assert_near(state.temperatures_k[1], 1.0, 1e-6, "second");
            // -1 -+ 2i.
            assert_near(state.stability.largest_real_part_per_s, -1.0, 1e-6, "rate");
            assert_eq!(state.stability.negative_definite, None);
        }
        other => panic!("{other:?}"),
    }
    // The same balance with a tenth of the first capacity: 3.5 -+ 6.1i.
    balance.capacity = vec![0.1, 1.0];
    match ask_with(&balance, 50.0, None, &limits).unwrap() {
        Outcome::UnstableEquilibrium {
            equilibrium,
            transient,
        } => {
            let rate = equilibrium.stability.largest_real_part_per_s;
            assert_near(rate, 3.5, 1e-5, "rate");
            assert!(matches!(transient.end, TransientEnd::Crossed { .. }));
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn what_the_search_cannot_use_is_refused() {
    let change = |f: fn(&mut StabilityControls)| {
        let mut changed = controls();
        f(&mut changed);
        ask_with(&toy(falling), 3.0, None, &changed)
    };
    let refused = [
        change(|c| c.temperature_tolerance_k = 0.0),
        change(|c| c.newton_max_iterations = 0),
        change(|c| c.least_current_step = 0.5),
        change(|c| c.least_current_step = 1e-9),
        change(|c| c.largest_jump_k = f64::NAN),
        change(|c| c.transient_tolerance_k = -1.0),
        change(|c| c.end_time_s = f64::INFINITY),
        change(|c| c.max_time_steps = 0),
        ask(
            &Toy {
                capacity: vec![0.0],
                ..toy(falling)
            },
            3.0,
            None,
        ),
        ask(
            &Toy {
                capacity: Vec::new(),
                ..toy(falling)
            },
            3.0,
            None,
        ),
        ask(&toy(falling), f64::NAN, None),
        ask(&toy(falling), 3.0, Some(f64::INFINITY)),
    ];
    for (index, result) in refused.into_iter().enumerate() {
        assert!(
            matches!(result, Err(StabilityError::Invalid { .. })),
            "{index}: {result:?}"
        );
    }
}
