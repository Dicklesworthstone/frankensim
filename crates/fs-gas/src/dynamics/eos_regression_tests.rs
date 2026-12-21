//! Focused source-energy regressions; synthetic polynomials are analytic oracles.
use super::super::{
    Boundaries, Boundary, CellSourceBlock, Euler1d, MAX_EULER_WORKERS, Mesh1d, StepControl,
};
use std::sync::Arc;
use super::*;
use fs_evidence::ValidityDomain;
use fs_matdb::{ConstitutiveModelCard, InitialStatePolicy, LawId, LawParameter, Provenance};
use fs_qty::{Length, MolarMass, Time};
use fs_thermochem::{
    Composition, CompositionBasis, ElementalReferenceIdV1, Nasa9RegionV1,
    Nasa9StandardStateModelV1, ReferenceEquationOfStateV1, SpeciesId, StandardStateConventionV1,
    StandardStatePhaseV1, UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K as R, required_nasa9_parameter_dims,
};

fn gas(formation: f64) -> FrozenGas {
    let mut coefficients = [0.0; 9];
    coefficients[2] = 3.5;
    coefficients[3] = 0.4;
    coefficients[7] = formation;
    let mut parameters = std::collections::BTreeMap::new();
    for ((key, dims), value) in required_nasa9_parameter_dims()
        .into_iter()
        .take(9)
        .zip(coefficients)
    {
        parameters.insert(key.to_owned(), LawParameter { value, dims });
    }
    parameters.insert(
        "reference_pressure".into(),
        LawParameter {
            value: 1.0,
            dims: Pressure::DIMS,
        },
    );
    let card = ConstitutiveModelCard {
        law: LawId("nasa9-standard-state".into()),
        law_version: 1,
        parameters,
        state_schema_version: 0,
        initial_state: InitialStatePolicy::ZeroInternalState,
        validity: ValidityDomain::unconstrained().with("T", 0.001, 50.0),
        sources: vec![],
        provenance: Provenance {
            source: "analytic variable-Cp shock".into(),
            license: "CC0-1.0".into(),
            artifact: None,
        },
    };
    let species = Nasa9StandardStateModelV1::new(
        SpeciesId::new("caloric-shock").unwrap(),
        MolarMass::new(R),
        StandardStateConventionV1::new(
            StandardStatePhaseV1::Gas,
            ReferenceEquationOfStateV1::IdealGas,
            Pressure::new(1.0),
            ElementalReferenceIdV1::new("synthetic-frozen").unwrap(),
        )
        .unwrap(),
        vec![Nasa9RegionV1::from_card(card).unwrap()],
    )
    .unwrap();
    FrozenGas::new(
        FrozenIdealGasMixtureModelV1::new(
            vec![species],
            Composition::new(CompositionBasis::MoleFraction, vec![1.0]).unwrap(),
        )
        .unwrap(),
        CaloricDomain::new(Temperature::new(0.001), Temperature::new(50.0)),
        || false,
    )
    .unwrap()
}

#[test]
fn conservative_construction_refuses_erased_caloric_energy() {
    let gas = gas(0.0);
    // Previously this returned Ok with cached T=1 K, while decoding the
    // returned conservative state yielded Tmin=0.001 K: sensible energy had
    // vanished when added to kinetic energy, with all fields still finite.
    assert!(gas.conserved(1.0, 1e10, 1.0).is_err());
}

#[test]
fn admitted_construction_round_trips_within_declared_caloric_precision() {
    let gas = gas(-1e18);
    for temperature in [0.1, 1.0, 20.0] {
        for velocity in [-30.0, 0.0, 45.0] {
            let state = gas.conserved(0.8, velocity, 0.8 * temperature).unwrap();
            let recovered = gas.primitive(state, || false).unwrap();
            let error =
                gas.sensible(recovered.temperature).unwrap() - gas.sensible(temperature).unwrap();
            let tolerance = gas.domain().absolute_energy_tolerance
                + gas.domain().relative_energy_tolerance * gas.sensible(temperature).unwrap().abs();
            // Construction and inversion each have this declared tolerance.
            assert!(error.abs() <= 2.0 * tolerance);
        }
    }
}

#[test]
fn variable_cp_moving_shock_retains_source_heating_and_reference_invariance() {
    let normal = gas(0.0);
    let shifted = gas(1e18);
    let t1 = 1.0_f64;
    let u1 = 3.0 * ((3.5 + 0.4 * t1) / (2.5 + 0.4 * t1) * t1).sqrt();
    let b = u1 + t1 / u1;
    let mut lower = t1 / u1;
    let mut upper = u1;
    // Independent Rankine-Hugoniot energy root for analytic Cp=3.5+0.4*T.
    // Factoring u-u1 removes the reversible upstream root.
    for _ in 0..100 {
        let u = 0.5 * (lower + upper);
        let t = u * (b - u);
        let secant_cp = 3.5 + 0.2 * (t + t1);
        let residual = secant_cp * (t1 / u1 - u) + 0.5 * (u + u1);
        if residual > 0.0 {
            lower = u;
        } else {
            upper = u;
        }
    }
    let u2 = 0.5 * (lower + upper);
    let t2 = u2 * (b - u2);
    let rho2 = u1 / u2;
    let p2 = rho2 * t2;
    assert!(t2 > t1);
    let ds = normal
        .source()
        .specific_entropy_change(
            Temperature::new(t1),
            Pressure::new(1.0),
            Temperature::new(t2),
            Pressure::new(p2),
        )
        .unwrap()
        .value();
    assert!(ds > 0.0);
    let speed = 0.7;
    let initial_position = 0.35;
    let n = 160;
    let dx = 1.0 / n as f64;
    let make = |gas: FrozenGas| {
        let states = (0..n)
            .map(|i| {
                if (i as f64 + 0.5) * dx < initial_position {
                    gas.conserved(1.0, u1 + speed, 1.0).unwrap()
                } else {
                    gas.conserved(rho2, u2 + speed, p2).unwrap()
                }
            })
            .collect();
        Euler1d::new(
            gas,
            Length::new(dx),
            1.0,
            states,
            Boundaries::Ends {
                left: Boundary::Transmissive,
                right: Boundary::Transmissive,
            },
            || false,
        )
        .unwrap()
    };
    let mut a = make(normal);
    let mut b = make(shifted);
    let end = 0.1;
    let mut steps = 0;
    while a.time().value() < end {
        let dt = Time::new(end - a.time().value());
        let report = a.step(dt, StepControl::default(), || false).unwrap();
        let shifted_report = b.step(dt, StepControl::default(), || false).unwrap();
        assert_eq!(report, shifted_report);
        assert!(report.conservation_residual.energy.abs() < 2e-11);
        steps += 1;
        assert!(steps < 2000);
    }
    assert_eq!(a.states(), b.states());
    let face = a
        .states()
        .windows(2)
        .enumerate()
        .max_by(|(_, l), (_, r)| {
            (l[1].density - l[0].density)
                .abs()
                .total_cmp(&(r[1].density - r[0].density).abs())
        })
        .unwrap()
        .0
        + 1;
    let observed_position = face as f64 * dx;
    let predicted_position = initial_position + speed * end;
    assert!(
        (observed_position - predicted_position).abs() < 3.0 * dx,
        "moving shock: observed {observed_position}, predicted {predicted_position}"
    );
    let downstream = a.gas().primitive(a.states()[n * 3 / 4], || false).unwrap();
    assert!((downstream.temperature - t2).abs() < 1e-7);
}

fn four_species_air_like_gas() -> FrozenGas {
    let make_species = |name: &str, molar_mass: f64, coeffs: [f64; 9]| {
        let mut parameters = std::collections::BTreeMap::new();
        for ((key, dims), value) in required_nasa9_parameter_dims()
            .into_iter()
            .take(9)
            .zip(coeffs)
        {
            parameters.insert(key.to_owned(), LawParameter { value, dims });
        }
        parameters.insert(
            "reference_pressure".into(),
            LawParameter {
                value: 100_000.0,
                dims: Pressure::DIMS,
            },
        );
        let card = ConstitutiveModelCard {
            law: LawId("nasa9-standard-state".into()),
            law_version: 1,
            parameters,
            state_schema_version: 0,
            initial_state: InitialStatePolicy::ZeroInternalState,
            validity: ValidityDomain::unconstrained().with("T", 200.0, 1000.0),
            sources: vec![],
            provenance: Provenance {
                source: "synthetic 4-species NASA-9 parity".into(),
                license: "CC0-1.0".into(),
                artifact: None,
            },
        };
        Nasa9StandardStateModelV1::new(
            SpeciesId::new(name).unwrap(),
            MolarMass::new(molar_mass),
            StandardStateConventionV1::new(
                StandardStatePhaseV1::Gas,
                ReferenceEquationOfStateV1::IdealGas,
                Pressure::new(100_000.0),
                ElementalReferenceIdV1::new("synthetic-air").unwrap(),
            )
            .unwrap(),
            vec![Nasa9RegionV1::from_card(card).unwrap()],
        )
        .unwrap()
    };

    let species = vec![
        make_species(
            "N2",
            0.028_013_4,
            [
                2.210_371_497e4,
                -3.818_461_820e2,
                6.082_738_360,
                -8.530_914_410e-3,
                1.384_646_189e-5,
                -9.625_793_620e-9,
                2.519_705_809e-12,
                7.108_460_860e2,
                -1.076_003_744e1,
            ],
        ),
        make_species(
            "O2",
            0.031_998_8,
            [
                -3.425_563_420e4,
                4.847_000_970e2,
                1.119_010_961,
                4.293_889_240e-3,
                -6.836_300_520e-7,
                -2.023_372_700e-9,
                1.039_040_018e-12,
                -3.391_454_870e3,
                1.849_699_470e1,
            ],
        ),
        make_species(
            "Ar",
            0.039_948,
            [0.0, 0.0, 2.5, 0.0, 0.0, 0.0, 0.0, -7.453_750e2, 4.379_674_91],
        ),
        make_species(
            "CO2",
            0.044_009_5,
            [
                4.943_650_540e4,
                -6.264_116_010e2,
                5.301_725_240,
                2.503_813_816e-3,
                -2.127_308_728e-7,
                -7.689_988_780e-10,
                2.849_677_801e-13,
                -4.528_198_460e4,
                -7.048_279_440,
            ],
        ),
    ];
    let mixture = FrozenIdealGasMixtureModelV1::new(
        species,
        Composition::new(
            CompositionBasis::MoleFraction,
            vec![0.780_84, 0.209_46, 0.009_34, 0.000_36],
        )
        .unwrap(),
    )
    .unwrap();
    FrozenGas::new(
        mixture,
        CaloricDomain::new(
            Temperature::new(200.0),
            Temperature::new(1000.0_f64.next_down()),
        ),
        || false,
    )
    .unwrap()
}

#[test]
fn single_region_fast_caloric_and_primitive_cache_are_bit_exact() {
    let fast_gas = four_species_air_like_gas();
    assert!(fast_gas.fast.is_some(), "air on [200, 1000) must compile single-region cache");
    let mut ref_gas = fast_gas.clone();
    ref_gas.fast = None;

    // Exact endpoint sensible energies and decode branches (energy == 0 and energy == maximum_energy).
    let t_min = fast_gas.domain().minimum_temperature;
    let t_max = fast_gas.domain().maximum_temperature;
    for t_end in [t_min, t_max] {
        assert_eq!(
            fast_gas.sensible(t_end).unwrap().to_bits(),
            ref_gas.sensible(t_end).unwrap().to_bits(),
            "sensible mismatch at endpoint T={t_end}"
        );
    }
    for q_end in [
        Conserved {
            density: 1.25,
            momentum: 0.0,
            energy: 0.0,
        },
        Conserved {
            density: 1.0,
            momentum: 0.0,
            energy: fast_gas.maximum_energy,
        },
    ] {
        let d_f = fast_gas.decode(q_end, None, &mut || false).unwrap();
        let d_r = ref_gas.decode(q_end, None, &mut || false).unwrap();
        assert_eq!(d_f.pressure.to_bits(), d_r.pressure.to_bits());
        assert_eq!(d_f.temperature.to_bits(), d_r.temperature.to_bits());
        assert_eq!(d_f.sound_speed.to_bits(), d_r.sound_speed.to_bits());
    }

    for i in 0..=40 {
        let t = 201.0 + (798.0 * i as f64) / 40.0;
        assert_eq!(
            fast_gas.sensible(t).unwrap().to_bits(),
            ref_gas.sensible(t).unwrap().to_bits(),
            "sensible mismatch at T={t}"
        );
        let rho = 1.15 + 0.01 * i as f64;
        let u = -25.0 + 1.5 * i as f64;
        let p = rho * fast_gas.gas_constant() * t;
        let (q_f, p_f) = fast_gas.state_at(rho, u, p).unwrap();
        let (q_r, p_r) = ref_gas.state_at(rho, u, p).unwrap();
        assert_eq!(q_f.density.to_bits(), q_r.density.to_bits());
        assert_eq!(q_f.momentum.to_bits(), q_r.momentum.to_bits());
        assert_eq!(q_f.energy.to_bits(), q_r.energy.to_bits());
        assert_eq!(p_f.pressure.to_bits(), p_r.pressure.to_bits());
        assert_eq!(p_f.temperature.to_bits(), p_r.temperature.to_bits());
        assert_eq!(p_f.sound_speed.to_bits(), p_r.sound_speed.to_bits());

        for guess in [None, Some(293.15), Some(p_f.temperature)] {
            let d_f = fast_gas.decode(q_f, guess, &mut || false).unwrap();
            let d_r = ref_gas.decode(q_r, guess, &mut || false).unwrap();
            assert_eq!(d_f.pressure.to_bits(), d_r.pressure.to_bits());
            assert_eq!(d_f.temperature.to_bits(), d_r.temperature.to_bits());
            assert_eq!(d_f.sound_speed.to_bits(), d_r.sound_speed.to_bits());
        }
    }

    let n = 48;
    let dx = 0.005;
    let build = |g: FrozenGas| {
        let states = (0..n)
            .map(|i| {
                let p = if i < n / 2 { 103_500.0 } else { 101_325.0 };
                let rho = p / (g.gas_constant() * 293.15);
                g.conserved(rho, if i < n / 2 { 4.0 } else { 0.0 }, p)
                    .unwrap()
            })
            .collect();
        Euler1d::new(
            g,
            Length::new(dx),
            1.0e-4,
            states,
            Boundaries::Ends {
                left: Boundary::Reflecting,
                right: Boundary::Reflecting,
            },
            || false,
        )
        .unwrap()
    };
    let mut fast_solver = build(fast_gas.clone());
    let mut ref_solver = build(ref_gas.clone());
    for _ in 0..25 {
        // Force ref_solver to never hit cached_primitive_for.
        ref_solver.work.invalidate_primitive_cache();
        let r_f = fast_solver
            .step(Time::new(1.0e-5), StepControl::default(), || false)
            .unwrap();
        let r_r = ref_solver
            .step(Time::new(1.0e-5), StepControl::default(), || false)
            .unwrap();
        assert_eq!(r_f, r_r);

        ref_solver.work.invalidate_primitive_cache();
        fast_solver
            .apply_cell_sources(
                |_i, q, p| {
                    let v = 0.995 * p.velocity;
                    let t_new = p.temperature - 0.01 * (p.temperature - 293.15);
                    fast_gas.conserved(q.density, v, q.density * fast_gas.gas_constant() * t_new)
                },
                || false,
            )
            .unwrap();
        ref_solver
            .apply_cell_sources(
                |_i, q, p| {
                    let v = 0.995 * p.velocity;
                    let t_new = p.temperature - 0.01 * (p.temperature - 293.15);
                    ref_gas.conserved(q.density, v, q.density * ref_gas.gas_constant() * t_new)
                },
                || false,
            )
            .unwrap();
    }
    for (a, b) in fast_solver.states().iter().zip(ref_solver.states()) {
        assert_eq!(a.density.to_bits(), b.density.to_bits());
        assert_eq!(a.momentum.to_bits(), b.momentum.to_bits());
        assert_eq!(a.energy.to_bits(), b.energy.to_bits());
    }
}

struct DampSource {
    gas: FrozenGas,
    fail_at_cell: Option<usize>,
}

impl CellSourceBlock for DampSource {
    fn update_block(
        &self,
        _block_index: usize,
        start: usize,
        states: &[Conserved],
        primitives: &[Primitive],
        out: &mut [Conserved],
    ) -> Result<(), Error> {
        for local in 0..states.len() {
            let cell = start + local;
            if self.fail_at_cell == Some(cell) {
                return Err(Error::Invalid(if cell < 32 {
                    "early block failure"
                } else {
                    "late block failure"
                }));
            }
            let q = states[local];
            let p = primitives[local];
            let v = 0.996 * p.velocity;
            let t_new = p.temperature - 0.008 * (p.temperature - 293.15);
            out[local] =
                self.gas
                    .conserved(q.density, v, q.density * self.gas.gas_constant() * t_new)?;
        }
        Ok(())
    }
}

#[test]
fn euler_team_workers_1_to_4_are_bit_exact() {
    let gas = four_species_air_like_gas();
    let n = 80;
    let dx = 0.004;
    let positions: Vec<f64> = (0..=n).map(|i| i as f64 * dx).collect();
    let areas: Vec<f64> = (0..=n)
        .map(|i| {
            let base = if i < 40 { 1.0e-4 } else { 1.35e-4 };
            base * (1.0 + 0.002 * i as f64)
        })
        .collect();
    let step_after = areas[40] * 1.15;
    let volumes: Vec<f64> = (0..n)
        .map(|i| {
            let a_left = if i == 40 { step_after } else { areas[i] };
            0.5 * (a_left + areas[i + 1]) * dx
        })
        .collect();
    let build = |workers: usize| {
        let mesh = Mesh1d::new(positions.clone(), areas.clone(), volumes.clone()).unwrap();
        let states = (0..n)
            .map(|i| {
                let phase = (i as f64 / n as f64) * core::f64::consts::TAU;
                let p = 101_325.0 + 3_200.0 * phase.sin();
                let rho = p / (gas.gas_constant() * (293.15 + 1.5 * phase.cos()));
                gas.conserved(rho, 4.5 * phase.cos(), p).unwrap()
            })
            .collect();
        let reservoir = gas
            .conserved(
                101_325.0 / (gas.gas_constant() * 293.15),
                0.0,
                101_325.0,
            )
            .unwrap();
        let mut solver = Euler1d::new_on_stepped_mesh(
            gas.clone(),
            mesh,
            &[(40, step_after)],
            states,
            Boundaries::Ends {
                left: Boundary::Reflecting,
                right: Boundary::Reservoir(reservoir),
            },
            || false,
        )
        .unwrap();
        assert_eq!(solver.workers(), 1);
        solver.set_workers(workers).unwrap();
        assert_eq!(solver.workers(), workers);
        solver
    };

    let mut serial = build(1);
    assert!(serial.set_workers(0).is_err());
    assert!(serial.set_workers(MAX_EULER_WORKERS + 1).is_err());
    assert_eq!(serial.workers(), 1);

    let mut w2 = build(2);
    let mut w4 = build(4);
    let source: Arc<dyn CellSourceBlock> = Arc::new(DampSource {
        gas: gas.clone(),
        fail_at_cell: None,
    });

    for _ in 0..25 {
        let dt = Time::new(8.0e-6);
        let r1 = serial.step(dt, StepControl::default(), || false).unwrap();
        let r2 = w2.step(dt, StepControl::default(), || false).unwrap();
        let r4 = w4.step(dt, StepControl::default(), || false).unwrap();
        assert_eq!(r1, r2);
        assert_eq!(r1, r4);

        serial
            .apply_cell_sources_parallel(Arc::clone(&source), || false)
            .unwrap();
        w2.apply_cell_sources_parallel(Arc::clone(&source), || false)
            .unwrap();
        w4.apply_cell_sources_parallel(Arc::clone(&source), || false)
            .unwrap();
    }

    for (i, ((a, b), c)) in serial
        .states()
        .iter()
        .zip(w2.states())
        .zip(w4.states())
        .enumerate()
    {
        assert_eq!(a.density.to_bits(), b.density.to_bits(), "w2 rho cell {i}");
        assert_eq!(a.momentum.to_bits(), b.momentum.to_bits(), "w2 mom cell {i}");
        assert_eq!(a.energy.to_bits(), b.energy.to_bits(), "w2 ene cell {i}");
        assert_eq!(a.density.to_bits(), c.density.to_bits(), "w4 rho cell {i}");
        assert_eq!(a.momentum.to_bits(), c.momentum.to_bits(), "w4 mom cell {i}");
        assert_eq!(a.energy.to_bits(), c.energy.to_bits(), "w4 ene cell {i}");
    }

    // Deterministic first-error reduction across blocks, preserving state on refusal.
    struct DualFailSource;
    impl CellSourceBlock for DualFailSource {
        fn update_block(
            &self,
            _block_index: usize,
            start: usize,
            states: &[Conserved],
            _primitives: &[Primitive],
            out: &mut [Conserved],
        ) -> Result<(), Error> {
            out.copy_from_slice(states);
            if start == 16 {
                return Err(Error::Invalid("first failing block"));
            }
            if start == 48 {
                return Err(Error::Invalid("later failing block"));
            }
            Ok(())
        }
    }
    let before = w4.states().to_vec();
    let err = w4
        .apply_cell_sources_parallel(Arc::new(DualFailSource), || false)
        .unwrap_err();
    assert_eq!(err, Error::Invalid("first failing block"));
    assert_eq!(w4.states(), before.as_slice());

    // Switching back to 1 worker cleanly tears down the team and matches.
    w4.set_workers(1).unwrap();
    assert_eq!(w4.workers(), 1);
    let r1 = serial
        .step(Time::new(8.0e-6), StepControl::default(), || false)
        .unwrap();
    let r4_serial = w4
        .step(Time::new(8.0e-6), StepControl::default(), || false)
        .unwrap();
    assert_eq!(r1, r4_serial);
}

#[test]
#[ignore = "throughput microbenchmark comparing compiled single-region + primitive cache + team vs reference path"]
fn single_region_and_primitive_cache_speedup_profile() {
    let fast_gas = four_species_air_like_gas();
    let mut ref_gas = fast_gas.clone();
    ref_gas.fast = None;

    let n = 580;
    let dx = 0.0024;
    let steps = 200;
    let dt = Time::new(1.0e-6);
    let build = |g: FrozenGas| {
        let states = (0..n)
            .map(|i| {
                let phase = (i as f64 / n as f64) * core::f64::consts::TAU;
                let p = 101_325.0 + 2_500.0 * phase.sin();
                let rho = p / (g.gas_constant() * 293.15);
                g.conserved(rho, 3.0 * phase.cos(), p).unwrap()
            })
            .collect();
        Euler1d::new(
            g,
            Length::new(dx),
            1.0e-4,
            states,
            Boundaries::Ends {
                left: Boundary::Reflecting,
                right: Boundary::Reflecting,
            },
            || false,
        )
        .unwrap()
    };

    let ref_source: Arc<dyn CellSourceBlock> = Arc::new(DampSource {
        gas: ref_gas.clone(),
        fail_at_cell: None,
    });
    let fast_source: Arc<dyn CellSourceBlock> = Arc::new(DampSource {
        gas: fast_gas.clone(),
        fail_at_cell: None,
    });

    let mut ref_solver = build(ref_gas.clone());
    let t0 = std::time::Instant::now();
    for _ in 0..steps {
        ref_solver.work.invalidate_primitive_cache();
        ref_solver.step(dt, StepControl::default(), || false).unwrap();
        ref_solver.work.invalidate_primitive_cache();
        ref_solver
            .apply_cell_sources_parallel(Arc::clone(&ref_source), || false)
            .unwrap();
    }
    let ref_s = t0.elapsed().as_secs_f64();

    let mut fast_solver = build(fast_gas.clone());
    let t1 = std::time::Instant::now();
    for _ in 0..steps {
        fast_solver.step(dt, StepControl::default(), || false).unwrap();
        fast_solver
            .apply_cell_sources_parallel(Arc::clone(&fast_source), || false)
            .unwrap();
    }
    let fast_s = t1.elapsed().as_secs_f64();

    let mut team4_solver = build(fast_gas.clone());
    team4_solver.set_workers(4).unwrap();
    let t2 = std::time::Instant::now();
    for _ in 0..steps {
        team4_solver.step(dt, StepControl::default(), || false).unwrap();
        team4_solver
            .apply_cell_sources_parallel(Arc::clone(&fast_source), || false)
            .unwrap();
    }
    let team4_s = t2.elapsed().as_secs_f64();

    for ((a, b), c) in fast_solver
        .states()
        .iter()
        .zip(ref_solver.states())
        .zip(team4_solver.states())
    {
        assert_eq!(a.density.to_bits(), b.density.to_bits());
        assert_eq!(a.momentum.to_bits(), b.momentum.to_bits());
        assert_eq!(a.energy.to_bits(), b.energy.to_bits());
        assert_eq!(a.density.to_bits(), c.density.to_bits());
        assert_eq!(a.momentum.to_bits(), c.momentum.to_bits());
        assert_eq!(a.energy.to_bits(), c.energy.to_bits());
    }
    eprintln!(
        "EULER1D_PROFILE cells={n} steps={steps} ref_ms={:.2} fast_1w_ms={:.2} ({:.2}x) fast_4w_ms={:.2} ({:.2}x total, {:.2}x parallel) (bit-exact)",
        ref_s * 1e3,
        fast_s * 1e3,
        ref_s / fast_s,
        team4_s * 1e3,
        ref_s / team4_s,
        fast_s / team4_s
    );
}
