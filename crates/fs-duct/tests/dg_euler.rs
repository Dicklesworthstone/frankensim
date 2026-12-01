#![cfg(feature = "nonlinear-euler")]

use fs_duct::dg::euler::{DgEulerShockCapture, DgEulerStepControl, DgEulerStepper};
use fs_duct::dg::{DgBoundary, DgDuct, DgMesh, DgSidePort, PortId};
use fs_duct::{Duct, Segment};
use fs_evidence::ValidityDomain;
use fs_gas::multicomponent::{CaloricDomain, Conserved, Error, MixtureGas};
use fs_matdb::{ConstitutiveModelCard, InitialStatePolicy, LawId, LawParameter, Provenance};
use fs_material::gas::{GasSpec, GasState};
use fs_phs::ZkDiffusive;
use fs_qty::{MolarMass, Pressure, Temperature};
use fs_thermochem::equilibrium::composition::IdealGasEquilibriumV1;
use fs_thermochem::{
    ChargeVector, ElementId, ElementalMatrix, ElementalReferenceIdV1, Nasa9RegionV1,
    Nasa9StandardStateModelV1, ReferenceEquationOfStateV1, SpeciesId, StandardStateConventionV1,
    StandardStatePhaseV1, UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K as R, required_nasa9_parameter_dims,
};

const T0: f64 = 0.001;
const CALORIC: [[f64; 3]; 2] = [[3.5, 0.2, 1.0], [4.0, 0.4, 2.0]];
const R0: f64 = 0.04;
const R1: f64 = 0.12;
const LENGTH: f64 = 1.0;
const WALL_RADIUS: f64 = 0.001;
const WALL_POLES: usize = 19;
const WALL_BAND_HZ: [f64; 2] = [20.0, 20_000.0];
const WALL_FIT: f64 = 1e-4;

fn caloric_region(
    coeffs: [f64; 9],
    temperatures: [f64; 2],
    reference_pressure: f64,
    provenance: Provenance,
) -> Nasa9RegionV1 {
    let mut parameters: std::collections::BTreeMap<_, _> = required_nasa9_parameter_dims()
        .into_iter()
        .zip(coeffs)
        .map(|((name, dims), value)| (name.to_owned(), LawParameter { value, dims }))
        .collect();
    parameters.insert(
        "reference_pressure".into(),
        LawParameter {
            value: reference_pressure,
            dims: Pressure::DIMS,
        },
    );
    Nasa9RegionV1::from_card(ConstitutiveModelCard {
        law: LawId("nasa9-standard-state".into()),
        law_version: 1,
        parameters,
        state_schema_version: 0,
        initial_state: InitialStatePolicy::ZeroInternalState,
        validity: ValidityDomain::unconstrained().with("T", temperatures[0], temperatures[1]),
        sources: vec![],
        provenance,
    })
    .unwrap()
}

fn mixture() -> MixtureGas {
    let models = CALORIC
        .into_iter()
        .zip(["A", "B"])
        .map(|([a, b, mass], name)| {
            let coefficients = [0.0, 0.0, a, b, 0.0, 0.0, 0.0, 0.0, 0.0];
            let provenance = Provenance {
                source: "manufactured DG caloric polynomial".into(),
                license: "fixture".into(),
                artifact: None,
            };
            Nasa9StandardStateModelV1::new(
                SpeciesId::new(name).unwrap(),
                MolarMass::new(mass * R),
                StandardStateConventionV1::new(
                    StandardStatePhaseV1::Gas,
                    ReferenceEquationOfStateV1::IdealGas,
                    Pressure::new(1.0),
                    ElementalReferenceIdV1::new("dg-caloric-polynomial").unwrap(),
                )
                .unwrap(),
                vec![caloric_region(coefficients, [T0, 50.0], 1.0, provenance)],
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let ids: Vec<_> = models.iter().map(|m| m.species().clone()).collect();
    let source = IdealGasEquilibriumV1::new(
        ElementalMatrix::new(
            vec![ElementId::new("H").unwrap()],
            ids.clone(),
            vec![vec![1, 1]],
        )
        .unwrap(),
        ChargeVector::new(ids, vec![0; 2]).unwrap(),
        models,
    )
    .unwrap();
    MixtureGas::new(
        source,
        CaloricDomain::new(Temperature::new(T0), Temperature::new(50.0)),
        || false,
    )
    .unwrap()
}

fn nitrogen() -> MixtureGas {
    let text = include_str!("../../../data/matdb/seed-v1/nitrogen-nasa9-mcbride2002/nasa9.tsv");
    let mut coefficients = [0.0; 9];
    let mut count = 0;
    for line in text.lines() {
        if let ["coefficient", "N2", "low", key, value, _] =
            line.split('\t').collect::<Vec<_>>().as_slice()
        {
            let k: usize = key.strip_prefix('a').unwrap().parse().unwrap();
            coefficients[k] = value.parse().unwrap();
            count += 1;
        }
    }
    assert_eq!(count, 9);
    let reference_pressure = 100_000.0;
    let provenance = Provenance {
        source: "NASA/TP-2002-211556 nitrogen low-temperature region".into(),
        license: "US government technical report".into(),
        artifact: None,
    };
    nitrogen_caloric(coefficients, reference_pressure, provenance)
}

fn nitrogen_caloric(
    coefficients: [f64; 9],
    reference_pressure: f64,
    provenance: Provenance,
) -> MixtureGas {
    let id = SpeciesId::new("N2").unwrap();
    let model = Nasa9StandardStateModelV1::new(
        id.clone(),
        MolarMass::new(0.0280134),
        StandardStateConventionV1::new(
            StandardStatePhaseV1::Gas,
            ReferenceEquationOfStateV1::IdealGas,
            Pressure::new(reference_pressure),
            ElementalReferenceIdV1::new("nasa-glenn-2002-reference-elements").unwrap(),
        )
        .unwrap(),
        vec![caloric_region(
            coefficients,
            [200.0, 1000.0],
            reference_pressure,
            provenance,
        )],
    )
    .unwrap();
    let source = IdealGasEquilibriumV1::new(
        ElementalMatrix::new(
            vec![ElementId::new("N").unwrap()],
            vec![id.clone()],
            vec![vec![2]],
        )
        .unwrap(),
        ChargeVector::new(vec![id], vec![0]).unwrap(),
        vec![model],
    )
    .unwrap();
    MixtureGas::new(
        source,
        CaloricDomain::new(Temperature::new(200.0), Temperature::new(1000.0)),
        || false,
    )
    .unwrap()
}

fn tube(segments: Vec<Segment>, order: usize, ends: [DgBoundary; 2]) -> DgDuct {
    let medium = GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101_325.0).unwrap();
    DgDuct::new(
        &Duct { segments },
        &medium,
        DgMesh { elements: 3, order },
        ends[0],
        ends[1],
    )
    .unwrap()
}

fn taper() -> Vec<Segment> {
    vec![Segment::Cone {
        inlet_radius: R0,
        outlet_radius: R1,
        length: LENGTH,
    }]
}

fn state(gas: &MixtureGas, rho: [f64; 2], u: f64, t: f64) -> Conserved {
    gas.conserved(&rho, u, t * (rho[0] + 0.5 * rho[1])).unwrap()
}

/// Differentiate the manufactured physical entropy in the conservative variables.
fn entropy_conjugate(rho: [f64; 2], u: f64, t: f64) -> [f64; 4] {
    let species = |i: usize| {
        let [a, b, mass] = CALORIC[i];
        let energy = ((a - 1.0) * (t - T0) + 0.5 * b * (t * t - T0 * T0)) / mass;
        let entropy = ((a - 1.0) * t.ln() + b * t - (rho[i] / mass).ln()) / mass;
        (energy - 0.5 * u * u) / t + 1.0 / mass - entropy
    };
    [species(0), species(1), u / t, -1.0 / t]
}

#[test]
fn shared_entropy_transport_contracts_the_actual_flux_in_the_storage_chart() {
    let gas = mixture();
    let states = [
        state(&gas, [0.8, 0.2], -0.3, 2.0),
        state(&gas, [0.3, 0.7], 1.2, 7.0),
    ];
    let cells = [states[0].as_cell(), states[1].as_cell()];
    let account = gas
        .prepare_closed_storage_entropy(&states, &[2.0, 3.0], Default::default(), || false)
        .unwrap();
    let area = 0.125;
    let mut flux = [0.0; 4];
    gas.entropy_stable_flux(cells[0], cells[1], &mut flux, || false)
        .unwrap();
    for value in &mut flux {
        *value *= area;
    }
    // Direct derivatives of the manufactured caloric-law entropy at the
    // volume-weighted reference densities and first temperature.
    let rho_ref: [f64; 2] = core::array::from_fn(|k| {
        (2.0 * states[0].partial_densities[k] + 3.0 * states[1].partial_densities[k]) / 5.0
    });
    let primitives = cells.map(|q| gas.primitive(q, || false).unwrap());
    let t_ref = primitives[0].temperature;
    let mut transport = 0.0;
    for (q, primitive) in cells.into_iter().zip(primitives) {
        let t = primitive.temperature;
        let u = primitive.velocity;
        let mut v = [0.0; 4];
        for (k, [a, b, mass]) in CALORIC.into_iter().enumerate() {
            let energy = (a - 1.0) * (t - T0) + 0.5 * b * (t * t - T0 * T0);
            let entropy = (a - 1.0) * (t / t_ref).ln() + b * (t - t_ref)
                - (q.partial_densities[k] / rho_ref[k]).ln();
            v[k] = (energy / t - entropy) / mass - 0.5 * u * u / t;
        }
        v[2] = u / t;
        v[3] = -1.0 / t;
        let psi = u * (q.partial_densities[0] + 0.5 * q.partial_densities[1]);
        transport += 0.5 * (area * psi - v.into_iter().zip(flux).map(|(v, f)| v * f).sum::<f64>());
    }
    let reported = account
        .face_transport_w_k(cells, &flux, area, || false)
        .unwrap();
    assert!(
        (reported - transport).abs() < 2e-13,
        "{reported:e} != {transport:e}"
    );
    let reversed = account
        .face_transport_w_k([cells[1], cells[0]], &flux, area, || false)
        .unwrap();
    assert_eq!(reported, reversed);
}

#[test]
fn closed_taper_conserves_species_and_energy_and_reproduces_entropy_contraction() {
    let gas = mixture();
    for order in [1, 2, 3, 5, 8] {
        let duct = tube(taper(), order, [DgBoundary::Closed; 2]);
        let mut spatial = duct.nonlinear_euler_spatial(&gas).unwrap();
        let (states, conjugates): (Vec<_>, Vec<_>) = (0..3 * (order + 1))
            .map(|i| {
                let x = i as f64 / (3 * (order + 1) - 1) as f64;
                let rho = [0.85 - 0.5 * x, 0.2 + 0.4 * x];
                let u = 0.8 - 1.3 * x;
                let t = 2.0 + 5.0 * x;
                (state(&gas, rho, u, t), entropy_conjugate(rho, u, t))
            })
            .unzip();
        let mut rates = vec![0.0; states.len() * 4];
        let dg_report = spatial.residual(&states, &mut rates, || false).unwrap();
        let dg = rates.clone();
        let mut subcells = vec![0.0; rates.len()];
        for blend in [[0.0; 3], [1.0; 3], [0.0, 0.4, 1.0]] {
            let report = spatial
                .residual_with_subcell_blend(&states, &blend, &mut rates, || false)
                .unwrap();
            if blend == [0.0; 3] {
                assert_eq!(report, dg_report);
                assert!(
                    rates
                        .iter()
                        .zip(&dg)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                assert_eq!(report.subcell_entropy_production_w_k, 0.0);
            } else {
                assert!(report.subcell_entropy_production_w_k > 0.0);
            }
            if blend == [1.0; 3] {
                assert_eq!(report.volume_entropy_defect_w_k, 0.0);
                subcells.copy_from_slice(&rates);
            }
            let mut conserved_rates = [0.0; 4];
            let mut entropy_rate = 0.0;
            for (i, ((&volume, rate), conjugate)) in spatial
                .nodal_volumes_m3()
                .iter()
                .zip(rates.chunks_exact(4))
                .zip(&conjugates)
                .enumerate()
            {
                for k in 0..4 {
                    conserved_rates[k] += volume * rate[k];
                    entropy_rate += volume * rate[k] * conjugate[k];
                    if blend == [0.0, 0.4, 1.0] {
                        let theta = blend[i / (order + 1)];
                        let expected = (1.0 - theta) * dg[i * 4 + k] + theta * subcells[i * 4 + k];
                        assert!((rate[k] - expected).abs() < 2e-11);
                    }
                }
            }
            let defect = entropy_rate
                + report.face_entropy_production_w_k
                + report.volume_entropy_defect_w_k
                + report.subcell_entropy_production_w_k;
            println!(
                "order={order} blend={blend:?} totals={conserved_rates:?} entropy={entropy_rate:e} report={report:?} closure={defect:e}"
            );
            for k in [0, 1, 3] {
                assert!(conserved_rates[k].abs() < 2e-13);
            }
            assert!(report.face_entropy_production_w_k > 1e-4);
            assert!(report.volume_entropy_defect_w_k.abs() < 2e-13);
            assert!(defect.abs() < 2e-13);
        }
    }
}

#[test]
fn taper_balances_rest_and_includes_the_axial_area_source() {
    let gas = mixture();
    let order = 3;
    let duct = tube(taper(), order, [DgBoundary::Closed; 2]);
    let positions = duct.node_positions();
    let mut spatial = duct.nonlinear_euler_spatial(&gas).unwrap();
    let rest = state(&gas, [0.8, 0.4], 0.0, 2.0);
    let mut rates = vec![0.0; positions.len() * 4];
    let states = vec![rest; positions.len()];
    for blend in [[0.0; 3], [1.0; 3], [0.0, 0.4, 1.0]] {
        let report = spatial
            .residual_with_subcell_blend(&states, &blend, &mut rates, || false)
            .unwrap();
        assert!(rates.iter().all(|rate| rate.abs() < 1e-12));
        assert_eq!(report.face_entropy_production_w_k, 0.0);
        assert_eq!(report.subcell_entropy_production_w_k, 0.0);
    }

    let u = 0.7;
    let moving = state(&gas, [0.8, 0.4], u, 2.0);
    let flux_after_area_source = [
        0.8 * u,
        0.4 * u,
        moving.momentum * u,
        (moving.energy + 2.0) * u,
    ];
    spatial
        .residual(&vec![moving; positions.len()], &mut rates, || false)
        .unwrap();
    // The constant moving state is incompatible with rigid ends. At every
    // other node the cone's area is quadratic and its derivative is exact.
    for (rate, &x) in rates
        .chunks_exact(4)
        .zip(&positions)
        .skip(1)
        .take(positions.len() - 2)
    {
        let slope = (R1 - R0) / LENGTH;
        let log_area_derivative = 2.0 * slope / (R0 + slope * x);
        for (k, &f) in flux_after_area_source.iter().enumerate() {
            let expected = -f * log_area_derivative;
            assert!(
                (rate[k] - expected).abs() < 2e-11,
                "{x} {k}: {} != {expected}",
                rate[k]
            );
        }
    }
    let mut runner = spatial.into_stepper();
    let mut stationary = states.clone();
    let step = runner
        .advance(&mut stationary, &[0.0, 0.4, 1.0], control(1e-3), || false)
        .unwrap();
    assert_eq!(step.retries, 0);
    for (old, new) in states.iter().zip(&stationary) {
        assert_eq!(old.partial_densities, new.partial_densities);
        assert_eq!(old.energy, new.energy);
        assert!(new.momentum.abs() < 1e-14);
    }
    assert!(
        runner
            .last_element_entropy()
            .iter()
            .all(|e| e.produced_j_k().abs() < 1e-17)
    );
}

#[test]
fn unsupported_geometry_and_failed_residuals_preserve_the_caller_state() {
    let gas = mixture();
    let open = tube(taper(), 2, [DgBoundary::Closed, DgBoundary::Matched]);
    assert!(open.nonlinear_euler_spatial(&gas).is_err());
    let abrupt = tube(
        vec![
            Segment::Cylinder {
                radius: R0,
                length: 0.5,
            },
            Segment::Cylinder {
                radius: R1,
                length: 0.5,
            },
        ],
        2,
        [DgBoundary::Closed; 2],
    );
    assert!(abrupt.nonlinear_euler_spatial(&gas).is_err());
    let duct = tube(taper(), 2, [DgBoundary::Closed; 2]);
    let ported = duct
        .clone()
        .with_side_ports(&[DgSidePort {
            id: PortId(7),
            downstream_element: 1,
        }])
        .unwrap();
    assert!(ported.nonlinear_euler_spatial(&gas).is_err());
    let mut spatial = duct.nonlinear_euler_spatial(&gas).unwrap();
    let count = spatial.nodal_volumes_m3().len();
    let mut states = vec![state(&gas, [0.8, 0.4], 0.2, 3.0); count];
    let mut good = vec![0.0; count * 4];
    let mut polls = 0;
    let blend = [0.0, 0.4, 1.0];
    spatial
        .residual_with_subcell_blend(&states, &blend, &mut good, || {
            polls += 1;
            false
        })
        .unwrap();
    let mut out = vec![4.0; count * 4];
    for blend in [&[0.0, 1.0][..], &[0.0, -0.1, 0.5], &[1.0, f64::NAN, 1.0]] {
        assert!(
            spatial
                .residual_with_subcell_blend(&states, blend, &mut out, || false)
                .is_err()
        );
        assert!(out.iter().all(|&rate| rate == 4.0));
    }
    let mut observed = 0;
    assert_eq!(
        spatial.residual_with_subcell_blend(&states, &blend, &mut out, || {
            observed += 1;
            observed == polls
        }),
        Err(Error::Cancelled)
    );
    assert!(out.iter().all(|&rate| rate == 4.0));
    states[1].energy = f64::NAN;
    assert!(
        spatial
            .residual_with_subcell_blend(&states, &blend, &mut out, || false)
            .is_err()
    );
    assert!(out.iter().all(|&rate| rate == 4.0));
    states[1] = states[0].clone();
    spatial
        .residual_with_subcell_blend(&states, &blend, &mut out, || false)
        .unwrap();
    assert_eq!(good, out);
}

fn control(dt: f64) -> DgEulerStepControl {
    DgEulerStepControl {
        maximum_duration_s: dt,
        cfl: 0.25,
        entropy: Default::default(),
    }
}

fn run_fixed(
    runner: &mut DgEulerStepper<'_>,
    states: &mut [Conserved],
    duration: f64,
    steps: usize,
) {
    let dt = duration / steps as f64;
    let mut lowest = 0.0_f64;
    for _ in 0..steps {
        let step = runner.advance(states, &[], control(dt), || false).unwrap();
        assert_eq!(step.duration_s, dt);
        assert!(step.entropy.maximum_relative_species_residual < 1e-12);
        assert!(step.energy_residual_j.abs() < 1e-11);
        let elements = runner.last_element_entropy();
        assert_eq!(elements[0].left_transport_j_k, 0.0);
        assert_eq!(elements.last().unwrap().right_transport_j_k, 0.0);
        for pair in elements.windows(2) {
            assert_eq!(pair[0].right_transport_j_k, pair[1].left_transport_j_k);
        }
        let minimum = elements
            .iter()
            .map(|e| e.produced_j_k() / e.scale_j_k)
            .fold(f64::INFINITY, f64::min);
        assert_eq!(minimum, step.minimum_element_entropy_production_relative);
        assert!(minimum >= -1e-14);
        lowest = lowest.min(minimum);
        let storage: f64 = elements.iter().map(|e| e.storage_change_j_k).sum();
        assert!((storage - step.entropy.entropy_change_j_k).abs() < 1e-13);
    }
    println!("fixed_steps={steps} dt_s={dt:e} minimum_relative_local_entropy={lowest:e}");
}

#[test]
fn admitted_full_energy_step_converges_at_second_order() {
    let gas = mixture();
    let duct = tube(taper(), 3, [DgBoundary::Closed; 2]);
    let initial: Vec<_> = duct
        .node_positions()
        .iter()
        .map(|x| {
            state(
                &gas,
                [0.8, 0.4],
                0.0,
                3.0 + 0.08 * (std::f64::consts::PI * x).cos(),
            )
        })
        .collect();
    let mut runner = duct.nonlinear_euler_spatial(&gas).unwrap().into_stepper();
    // SSP quadrature at 1 ms admits the global state but violates the local
    // balance. Preserve that actual refusal before comparing fixed clocks.
    let mut retried = initial.clone();
    let retry = runner
        .advance(&mut retried, &[], control(1e-3), || false)
        .unwrap();
    assert_eq!(retry.local_entropy_retries, 1);
    assert_eq!(retry.duration_s, 5e-4);
    let retry_ledger = runner.last_element_entropy().to_vec();
    let mut direct = initial.clone();
    let accepted = runner
        .advance(&mut direct, &[], control(5e-4), || false)
        .unwrap();
    assert_eq!(accepted.retries, 0);
    assert_eq!(retry.entropy, accepted.entropy);
    assert_eq!(retried, direct);
    assert_eq!(runner.last_element_entropy(), retry_ledger);
    let solve = |steps, runner: &mut DgEulerStepper<'_>| {
        let mut states = initial.clone();
        run_fixed(runner, &mut states, 0.016, steps);
        states
    };
    let reference = solve(1024, &mut runner);
    let error = |states: Vec<Conserved>| {
        states
            .iter()
            .zip(&reference)
            .map(|(a, b)| (a.energy - b.energy).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let coarse = error(solve(32, &mut runner));
    let medium = error(solve(64, &mut runner));
    let fine = error(solve(128, &mut runner));
    let ratios = [coarse / medium, medium / fine];
    println!("temporal_errors={coarse:e},{medium:e},{fine:e} ratios={ratios:?}");
    assert!(fine > 0.0 && ratios.into_iter().all(|r| (3.5..=4.5).contains(&r)));
}

#[test]
fn full_energy_step_retries_caloric_limits_and_is_transactional() {
    let gas = mixture();
    let duct = tube(taper(), 2, [DgBoundary::Closed; 2]);
    let mut spatial = duct.nonlinear_euler_spatial(&gas).unwrap();
    let initial = vec![state(&gas, [0.8, 0.4], 0.2, 49.99); spatial.nodal_volumes_m3().len()];
    let mut rates = vec![0.0; 4 * initial.len()];
    spatial
        .residual_with_subcell_blend(&initial, &[1.0; 3], &mut rates, || false)
        .unwrap();
    let mut outlet = initial.last().unwrap().clone();
    let increments = &rates[rates.len() - 4..];
    for (density, delta) in outlet.partial_densities.iter_mut().zip(increments) {
        *density += 1e-3 * delta;
    }
    outlet.momentum += 1e-3 * increments[2];
    outlet.energy += 1e-3 * increments[3];
    assert!(matches!(
        gas.primitive(outlet.as_cell(), || false),
        Err(Error::EnergyDomain)
    ));
    let mut runner = spatial.into_stepper();
    let mut baseline = initial.clone();
    let mut polls = 0;
    let step = runner
        .advance(&mut baseline, &[1.0; 3], control(1e-3), || {
            polls += 1;
            false
        })
        .unwrap();
    println!(
        "caloric_retries={} accepted_duration_s={:e}",
        step.retries, step.duration_s
    );
    assert!(step.retries > 0 && step.duration_s < 1e-3);
    assert!(step.entropy.entropy_change_j_k >= -1e-10);
    let accepted_ledger = runner.last_element_entropy().to_vec();
    for q in &baseline {
        assert!(q.partial_densities.iter().all(|density| *density > 0.0));
        assert!(gas.primitive(q.as_cell(), || false).unwrap().temperature <= 50.0);
    }
    let mut states = initial.clone();
    let mut observed = 0;
    assert_eq!(
        runner.advance(&mut states, &[1.0; 3], control(1e-3), || {
            observed += 1;
            observed == polls
        }),
        Err(Error::Cancelled)
    );
    assert_eq!(states, initial);
    assert_eq!(runner.last_element_entropy(), accepted_ledger);
    states[2].partial_densities[0] = -1.0;
    let invalid = states.clone();
    assert!(
        runner
            .advance(&mut states, &[], control(1e-3), || false)
            .is_err()
    );
    assert_eq!(states, invalid);
    assert_eq!(runner.last_element_entropy(), accepted_ledger);
    states = initial;
    let replay = runner
        .advance(&mut states, &[1.0; 3], control(1e-3), || false)
        .unwrap();
    assert_eq!(step, replay);
    assert_eq!(states, baseline);
    assert_eq!(runner.last_element_entropy(), accepted_ledger);
}

#[test]
fn sourced_nitrogen_keeps_the_one_pascal_linear_limit() {
    use std::f64::consts::{FRAC_1_SQRT_2, PI};
    let gas = nitrogen();
    let duct = tube(
        vec![Segment::Cylinder {
            radius: R0,
            length: LENGTH,
        }],
        5,
        [DgBoundary::Closed; 2],
    );
    let pressure = 101_325.0;
    let density = pressure * 0.0280134 / (R * 293.15);
    let ambient = gas.conserved(&[density], 0.0, pressure).unwrap();
    let sound = gas
        .primitive(ambient.as_cell(), || false)
        .unwrap()
        .sound_speed;
    let mut states: Vec<_> = duct
        .node_positions()
        .iter()
        .map(|x| {
            let dp = (PI * x / LENGTH).cos();
            gas.conserved(&[density + dp / (sound * sound)], 0.0, pressure + dp)
                .unwrap()
        })
        .collect();
    let mut runner = duct.nonlinear_euler_spatial(&gas).unwrap().into_stepper();
    run_fixed(&mut runner, &mut states, LENGTH / (4.0 * sound), 256);
    let signal = gas
        .primitive(states[0].as_cell(), || false)
        .unwrap()
        .pressure
        - pressure;
    println!("sourced_nitrogen_signal_pa={signal:.12} expected={FRAC_1_SQRT_2:.12}");
    assert!((signal - FRAC_1_SQRT_2).abs() < 2e-3);
}

fn wall_duct(medium: &GasState, order: usize, elements: usize) -> DgDuct {
    DgDuct::new(
        &Duct {
            segments: vec![Segment::Cylinder {
                radius: WALL_RADIUS,
                length: LENGTH,
            }],
        },
        medium,
        DgMesh { elements, order },
        DgBoundary::Closed,
        DgBoundary::Closed,
    )
    .unwrap()
    .with_viscothermal(WALL_POLES, WALL_BAND_HZ, WALL_FIT)
    .unwrap()
}

fn gas_energy(states: &[Conserved], volumes: &[f64]) -> f64 {
    states
        .iter()
        .zip(volumes)
        .map(|(state, volume)| state.energy * volume)
        .sum()
}

#[test]
fn bessel_wall_closes_gas_energy_and_rolls_back_a_failed_source_or_cancellation() {
    let gas = mixture();
    let medium = GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101_325.0).unwrap();
    let duct = wall_duct(&medium, 3, 3);
    assert!(duct.nonlinear_euler_spatial(&gas).is_err());
    let mut stepper = duct.nonlinear_euler_viscous(&gas).unwrap();
    let mut control_stepper = duct.nonlinear_euler_viscous(&gas).unwrap();
    let mut states: Vec<_> = duct
        .node_positions()
        .iter()
        .map(|x| {
            state(
                &gas,
                [0.8, 0.4],
                0.6 * (std::f64::consts::PI * x).sin(),
                4.0,
            )
        })
        .collect();
    let volumes = stepper.nodal_volumes_m3().to_vec();
    let initial_energy = gas_energy(&states, &volumes);
    let mut reference = states.clone();
    let dt = 1e-5;
    let mut accumulated_heat = 0.0;
    let mut maximum_residual = 0.0_f64;
    for _ in 0..24 {
        let old_storage = stepper.viscous_wall_storage_j().unwrap();
        let old_gas_energy = gas_energy(&states, &volumes);
        let step = stepper
            .advance(&mut states, &[0.0, 0.4, 1.0], control(dt), || false)
            .unwrap();
        assert_eq!(step.duration_s, dt);
        let report = step.viscous.unwrap();
        let new_storage = stepper.viscous_wall_storage_j().unwrap();
        let new_gas_energy = gas_energy(&states, &volumes);
        let scaled = ((new_gas_energy - old_gas_energy) + (new_storage - old_storage)).abs()
            / initial_energy;
        maximum_residual = maximum_residual.max(scaled);
        assert!(scaled < 1e-12 && step.energy_residual_j.abs() < 1e-12 * initial_energy);
        assert!(
            (report.storage_change_j - (new_storage - old_storage)).abs() < 1e-14 * initial_energy
        );
        assert!(report.heat_j > 0.0 && report.maximum_relative_work_residual < 1e-12);
        let work_defect = (report.work_from_gas_j - report.storage_change_j - report.heat_j).abs();
        assert!(work_defect < 1e-11 * report.work_from_gas_j.abs());
        assert!(step.entropy.entropy_change_j_k > 0.0);
        accumulated_heat += report.heat_j;
        assert_eq!(
            control_stepper
                .advance(&mut reference, &[0.0, 0.4, 1.0], control(dt), || false)
                .unwrap(),
            step
        );
    }
    println!("wall_balance_relative={maximum_residual:e} positive_heat_j={accumulated_heat:e}");
    assert_eq!(states, reference);
    let checkpoint = states.clone();
    let storage = stepper.viscous_wall_storage_j();
    let ledger = stepper.last_element_entropy().to_vec();
    let mut hot = checkpoint.clone();
    *hot.last_mut().unwrap() = state(&gas, [0.8, 0.4], 15.0, 49.999_999_999);
    let hot_input = hot.clone();
    let error = stepper.advance(&mut hot, &[0.0, 0.4, 1.0], control(dt), || false);
    assert!(
        matches!(&error, Err(Error::StepRetries { last, .. }) if **last == Error::EnergyDomain),
        "{error:?}"
    );
    assert_eq!(hot, hot_input);
    assert_eq!(stepper.viscous_wall_storage_j(), storage);
    assert_eq!(stepper.last_element_entropy(), ledger);
    let mut polls = 0;
    let replay = control_stepper
        .advance(&mut reference, &[0.0, 0.4, 1.0], control(dt), || {
            polls += 1;
            false
        })
        .unwrap();
    let mut observed = 0;
    assert_eq!(
        stepper.advance(&mut states, &[0.0, 0.4, 1.0], control(dt), || {
            observed += 1;
            observed == polls
        }),
        Err(Error::Cancelled)
    );
    assert_eq!(states, checkpoint);
    assert_eq!(stepper.viscous_wall_storage_j(), storage);
    assert_eq!(stepper.last_element_entropy(), ledger);
    assert_eq!(
        stepper
            .advance(&mut states, &[0.0, 0.4, 1.0], control(dt), || false)
            .unwrap(),
        replay
    );
    assert_eq!(states, reference);
    assert_eq!(
        stepper.viscous_wall_storage_j(),
        control_stepper.viscous_wall_storage_j()
    );
    assert_eq!(
        stepper.last_element_entropy(),
        control_stepper.last_element_entropy()
    );
}

// Independent unsplit standing-mode ODE. All mode coordinates, including
// velocity and poles, have pressure units. Two-stage Radau IIA integrates
// the stiff rate spectrum and quadratures the instantaneous slip heat.
fn series_mode(
    law: &ZkDiffusive,
    omega: f64,
    density_ratio: f64,
    duration: f64,
    steps: usize,
) -> [f64; 3] {
    let n = 2 + law.series_terms().len();
    let drag = law.series_drag_per_s();
    let terms = law.series_terms();
    let mut generator = vec![0.0; n * n];
    generator[1] = -omega;
    generator[n] = omega;
    generator[n + 1] = -density_ratio * drag;
    for (k, pole) in terms.iter().enumerate() {
        let row = k + 2;
        let coupling = (pole.gain_per_s * pole.rate_per_s).sqrt();
        generator[n + 1] -= density_ratio * pole.gain_per_s;
        generator[n + row] = density_ratio * coupling;
        generator[row * n + 1] = coupling;
        generator[row * n + row] = -pole.rate_per_s;
    }
    let heating = |q: &[f64]| {
        drag * q[1] * q[1]
            + terms
                .iter()
                .enumerate()
                .map(|(k, pole)| {
                    (pole.gain_per_s.sqrt() * q[1] - pole.rate_per_s.sqrt() * q[k + 2]).powi(2)
                })
                .sum::<f64>()
    };
    let dt = duration / steps as f64;
    let mut matrix = vec![0.0; 4 * n * n];
    let tableau = [[5.0 / 12.0, -1.0 / 12.0], [0.75, 0.25]];
    for row in 0..2 * n {
        for col in 0..2 * n {
            let identity = if row == col { 1.0 } else { 0.0 };
            matrix[row * 2 * n + col] =
                identity - dt * tableau[row / n][col / n] * generator[(row % n) * n + col % n];
        }
    }
    let mut solve = fs_la::prepared_lu::LuWorkspace::new(2 * n).unwrap();
    solve.factor(&matrix).unwrap();
    let mut q = vec![0.0; n];
    q[0] = 1.0;
    let mut rhs = vec![0.0; 2 * n];
    let mut stages = rhs.clone();
    let mut heat = 0.0;
    for _ in 0..steps {
        rhs[..n].copy_from_slice(&q);
        rhs[n..].copy_from_slice(&q);
        solve.solve_factored_into(&rhs, &mut stages).unwrap();
        q.copy_from_slice(&stages[n..]);
        heat += dt * (0.75 * heating(&stages[..n]) + 0.25 * heating(&q));
    }
    [q[0], q[1], heat]
}

#[test]
fn bessel_series_one_pascal_clock_ladder_matches_independent_linear_mode_and_heat() {
    use std::f64::consts::{PI, TAU};
    let gas = nitrogen();
    let pressure = 101_325.0;
    let temperature = 293.15;
    let density = pressure * 0.0280134 / (R * temperature);
    let equilibrium = gas.conserved(&[density], 0.0, pressure).unwrap();
    let sound = gas
        .primitive(equilibrium.as_cell(), || false)
        .unwrap()
        .sound_speed;
    let spec = GasSpec {
        molar_mass: 0.0280134,
        gamma: density * sound * sound / pressure,
        ..GasSpec::dry_air_ussa1976()
    };
    let medium = GasState::try_new(&spec, temperature, pressure).unwrap();
    let duct = wall_duct(&medium, 5, 4);
    let law = ZkDiffusive::new(
        WALL_RADIUS,
        medium.density,
        medium.dynamic_viscosity,
        medium.gamma,
        medium.prandtl,
        WALL_POLES,
        WALL_BAND_HZ.map(|f| TAU * f),
        WALL_FIT,
    )
    .unwrap();
    let duration = LENGTH / (4.0 * sound);
    let mode = series_mode(
        &law,
        PI * sound / LENGTH,
        medium.density / density,
        duration,
        8192,
    );
    let reference_coarse = series_mode(
        &law,
        PI * sound / LENGTH,
        medium.density / density,
        duration,
        4096,
    );
    for (a, b) in mode.into_iter().zip(reference_coarse) {
        assert!(
            (a - b).abs() < 5e-10,
            "linear reference clock discrepancy: {a:e} vs {b:e}"
        );
    }
    let solve = |duct: &DgDuct, steps: usize| {
        let positions = duct.node_positions();
        let pressure_mode: Vec<_> = positions.iter().map(|x| (PI * x / LENGTH).cos()).collect();
        let velocity_mode: Vec<_> = positions.iter().map(|x| (PI * x / LENGTH).sin()).collect();
        let mut signals = Vec::new();
        let mut heat = 0.0;
        let mut expected_heat = 0.0;
        for sign in [-1.0, 1.0] {
            let mut stepper = duct.nonlinear_euler_viscous(&gas).unwrap();
            let volumes = stepper.nodal_volumes_m3().to_vec();
            let mut states: Vec<_> = pressure_mode
                .iter()
                .map(|shape| {
                    let dp = sign * shape;
                    gas.conserved(&[density + dp / (sound * sound)], 0.0, pressure + dp)
                        .unwrap()
                })
                .collect();
            let volume_mode = volumes
                .iter()
                .zip(&velocity_mode)
                .map(|(v, x)| v * x * x)
                .sum::<f64>();
            expected_heat = mode[2] * volume_mode * medium.density / (density * sound).powi(2);
            let initial_energy = gas_energy(&states, &volumes);
            let dt = duration / steps as f64;
            for _ in 0..steps {
                let step = stepper
                    .advance(&mut states, &[], control(dt), || false)
                    .unwrap();
                assert_eq!(step.duration_s, dt);
                assert!(step.energy_residual_j.abs() < 1e-12 * initial_energy);
                heat += 0.5 * step.viscous.unwrap().heat_j;
            }
            let combined =
                gas_energy(&states, &volumes) + stepper.viscous_wall_storage_j().unwrap();
            assert!((combined - initial_energy).abs() < 1e-12 * initial_energy);
            signals.push(
                states
                    .iter()
                    .map(|q| {
                        let p = gas.primitive(q.as_cell(), || false).unwrap();
                        [p.pressure, density * sound * p.velocity]
                    })
                    .collect::<Vec<_>>(),
            );
        }
        let response: Vec<_> = signals[0]
            .iter()
            .zip(&signals[1])
            .map(|(minus, plus)| [0.5 * (plus[0] - minus[0]), 0.5 * (plus[1] - minus[1])])
            .collect();
        let error = response
            .iter()
            .zip(pressure_mode.iter().zip(&velocity_mode))
            .map(|(field, (p, u))| {
                let dp = field[0] - p * mode[0];
                let du = field[1] - u * mode[1];
                dp.abs().max(du.abs())
            })
            .fold(0.0_f64, f64::max);
        println!(
            "bessel_clock_steps={steps} pressure_equivalent_error_pa={error:e} wall_heat_j={heat:e} oracle_heat_j={expected_heat:e}"
        );
        assert!(heat > 0.0 && (heat / expected_heat - 1.0).abs() < 1e-3);
        (response, error, (heat / expected_heat - 1.0).abs())
    };
    let ladder = [768, 1536, 3072, 6144].map(|steps| solve(&duct, steps));
    // Compare clocks on the same spatial operator before scoring absolute
    // error against the independent continuum mode at the finest clock.
    let adjacent: Vec<_> = ladder
        .windows(2)
        .map(|rungs| {
            rungs[0]
                .0
                .iter()
                .zip(&rungs[1].0)
                .map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()))
                .fold(0.0_f64, f64::max)
        })
        .collect();
    let ratios = [adjacent[0] / adjacent[1], adjacent[1] / adjacent[2]];
    let heat_ratios = [ladder[1].2 / ladder[2].2, ladder[2].2 / ladder[3].2];
    println!(
        "bessel_adjacent_clock_differences_pa={adjacent:?} field_ratios={ratios:?} heat_ratios={heat_ratios:?}"
    );
    assert!(ratios.into_iter().all(|r| (3.0..=5.0).contains(&r)));
    assert!(heat_ratios.into_iter().all(|r| (3.0..=5.0).contains(&r)));
    assert!(ladder[3].1 < 1e-6 && ladder[3].2 < 1e-5);
    let finer = wall_duct(&medium, 5, 8);
    let (_, space_error, _) = solve(&finer, 6144);
    println!("bessel_fine_mesh_error_pa={space_error:e}");
    assert!(space_error < 0.5 * ladder[3].1);
}

fn matched_nitrogen_medium(gas: &MixtureGas) -> (GasState, f64, f64) {
    let pressure = 101_325.0;
    let temperature = 293.15;
    let molar_mass = 0.0280134;
    let density = pressure * molar_mass / (R * temperature);
    let ambient = gas.conserved(&[density], 0.0, pressure).unwrap();
    let sound = gas
        .primitive(ambient.as_cell(), || false)
        .unwrap()
        .sound_speed;
    let spec = GasSpec {
        molar_mass: molar_mass * fs_material::gas::R_USSA_1976 / R,
        gamma: density * sound * sound / pressure,
        ..GasSpec::dry_air_ussa1976()
    };
    (
        GasState::try_new(&spec, temperature, pressure).unwrap(),
        density,
        sound,
    )
}

#[test]
fn bessel_thermal_wall_closes_combined_balance_and_rolls_back() {
    let gas = nitrogen();
    let (medium, density, _) = matched_nitrogen_medium(&gas);
    let duct = wall_duct(&medium, 3, 3);
    let mut stepper = duct.nonlinear_euler_viscothermal(&gas).unwrap();
    let mut twin = duct.nonlinear_euler_viscothermal(&gas).unwrap();
    let shunt = stepper.thermal_shunt_relative_error().unwrap();
    assert!(shunt < 1e-9);
    let ambient = gas.conserved(&[density], 0.0, medium.pressure).unwrap();
    let mut equilibrium = vec![ambient; duct.node_positions().len()];
    let quiet = stepper
        .advance(&mut equilibrium, &[], control(1e-6), || false)
        .unwrap();
    let quiet_thermal = quiet.thermal.unwrap();
    assert!(quiet_thermal.storage_change_j.abs() < 1e-15);
    assert!(quiet_thermal.reservoir_heat_j.abs() < 1e-15);
    assert!(quiet_thermal.entropy_production_j_k.abs() < 1e-26);
    for state in equilibrium {
        let prim = gas.primitive(state.as_cell(), || false).unwrap();
        assert!((prim.pressure - medium.pressure).abs() < 1e-9);
        assert!(prim.velocity.abs() < 1e-12);
    }
    let mut stepper = duct.nonlinear_euler_viscothermal(&gas).unwrap();
    let warm_pressure = medium.pressure * (320.0 / medium.temperature);
    let warm = gas.conserved(&[density], 0.0, warm_pressure).unwrap();
    let mut states = vec![warm; duct.node_positions().len()];
    let mut reference = states.clone();
    let volumes = stepper.nodal_volumes_m3().to_vec();
    let initial_energy = gas_energy(&states, &volumes);
    let mut worst_energy = 0.0_f64;
    let mut minimum_entropy = f64::INFINITY;
    let mut bath_heat = 0.0;
    let mut produced_entropy = 0.0;
    let dt = 1e-6;
    for _ in 0..24 {
        let old_thermal = stepper.thermal_wall_energy_j().unwrap();
        let step = stepper
            .advance(&mut states, &[], control(dt), || false)
            .unwrap();
        assert_eq!(step.duration_s, dt);
        let thermal = step.thermal.unwrap();
        let physical_entropy = step.entropy.entropy_change_j_k + thermal.wall_entropy_change_j_k;
        assert!(step.entropy.entropy_change_j_k < 0.0);
        assert!(physical_entropy > 0.0 && thermal.entropy_production_j_k > 0.0);
        assert!(
            (physical_entropy - thermal.entropy_production_j_k).abs()
                < 1e-7 * thermal.entropy_production_j_k,
            "gas-plus-wall entropy={physical_entropy:e} contact production={:e}",
            thermal.entropy_production_j_k
        );
        assert!(thermal.reservoir_heat_j > 0.0 && thermal.storage_change_j > 0.0);
        bath_heat += thermal.reservoir_heat_j;
        produced_entropy += thermal.entropy_production_j_k;
        let new_thermal = stepper.thermal_wall_energy_j().unwrap();
        let combined =
            gas_energy(&states, &volumes) + stepper.viscous_wall_storage_j().unwrap() + new_thermal;
        let residual = (combined - initial_energy).abs() / initial_energy.abs();
        worst_energy = worst_energy.max(residual);
        minimum_entropy = minimum_entropy.min(physical_entropy);
        assert!(residual < 1e-12 && step.energy_residual_j.abs() < 1e-12 * initial_energy.abs());
        let thermal_defect =
            new_thermal - old_thermal - thermal.storage_change_j - thermal.reservoir_heat_j;
        assert!(thermal_defect.abs() < 1e-13 * initial_energy.abs());
        assert_eq!(
            twin.advance(&mut reference, &[], control(dt), || false)
                .unwrap(),
            step
        );
    }
    println!(
        "thermal_shunt_error={shunt:e} gas_plus_wall_relative_energy={worst_energy:e} minimum_step_entropy_j_k={minimum_entropy:e} bath_heat_j={bath_heat:e} contact_entropy_j_k={produced_entropy:e}"
    );
    let checkpoint = states.clone();
    let viscous = stepper.viscous_wall_storage_j();
    let thermal = stepper.thermal_wall_energy_j();
    let elements = stepper.last_element_entropy().to_vec();
    let mut hot = checkpoint.clone();
    *hot.last_mut().unwrap() = gas
        .conserved(
            &[density],
            250.0,
            medium.pressure * (999.999_999_99 / medium.temperature),
        )
        .unwrap();
    let hot_checkpoint = hot.clone();
    let error = stepper.advance(&mut hot, &[], control(dt), || false);
    assert!(
        matches!(&error, Err(Error::StepRetries { last, .. }) if **last == Error::EnergyDomain),
        "{error:?}"
    );
    assert_eq!(hot, hot_checkpoint);
    assert_eq!(stepper.viscous_wall_storage_j(), viscous);
    assert_eq!(stepper.thermal_wall_energy_j(), thermal);
    assert_eq!(stepper.last_element_entropy(), elements);
    let mut polls = 0;
    let replay = twin
        .advance(&mut reference, &[], control(dt), || {
            polls += 1;
            false
        })
        .unwrap();
    let mut observed = 0;
    assert_eq!(
        stepper.advance(&mut states, &[], control(dt), || {
            observed += 1;
            observed == polls
        }),
        Err(Error::Cancelled)
    );
    assert_eq!(states, checkpoint);
    assert_eq!(stepper.viscous_wall_storage_j(), viscous);
    assert_eq!(stepper.thermal_wall_energy_j(), thermal);
    assert_eq!(stepper.last_element_entropy(), elements);
    assert_eq!(
        stepper
            .advance(&mut states, &[], control(dt), || false)
            .unwrap(),
        replay
    );
    assert_eq!(states, reference);
    assert_eq!(
        stepper.viscous_wall_storage_j(),
        twin.viscous_wall_storage_j()
    );
    assert_eq!(
        stepper.thermal_wall_energy_j(),
        twin.thermal_wall_energy_j()
    );
    assert_eq!(stepper.last_element_entropy(), twin.last_element_entropy());
}

#[test]
fn bessel_viscothermal_one_pascal_clock_ladder_matches_linear_dg() {
    use std::f64::consts::PI;

    let gas = nitrogen();
    let (medium, density, sound) = matched_nitrogen_medium(&gas);
    let duct = wall_duct(&medium, 5, 4);
    let area = PI * WALL_RADIUS.powi(2);
    let bulk = density * sound.powi(2);
    let duration = 240e-6;
    let linear_dt = 2e-6;
    let prop = duct.propagator(linear_dt, 2e-12).unwrap();
    let mut linear = duct.project_initial_state(|x| (PI * x / LENGTH).cos(), |_| 0.0);
    let initial_pressure = linear.pressure().to_vec();
    for _ in 0..120 {
        prop.step(&mut linear, &[]).unwrap();
    }
    prop.sync_nodal(&mut linear).unwrap();
    let norm = |a: &[[f64; 2]], b: &[[f64; 2]]| {
        a.iter().zip(b).fold([0.0_f64; 2], |mut out, (a, b)| {
            for i in 0..2 {
                out[i] = out[i].max((a[i] - b[i]).abs());
            }
            out
        })
    };
    let expected: Vec<_> = linear
        .pressure()
        .iter()
        .zip(linear.volume_flow())
        .map(|(&p, &q)| [p, density * sound * q / area])
        .collect();
    let solve = |steps: usize| {
        let dt = duration / steps as f64;
        let [minus, plus] = [-1.0, 1.0].map(|sign| {
            let mut stepper = duct.nonlinear_euler_viscothermal(&gas).unwrap();
            let mut states: Vec<_> = initial_pressure
                .iter()
                .map(|p| {
                    let dp = sign * p;
                    gas.conserved(&[density + dp / sound.powi(2)], 0.0, medium.pressure + dp)
                        .unwrap()
                })
                .collect();
            let volumes = stepper.nodal_volumes_m3().to_vec();
            let initial_energy = gas_energy(&states, &volumes);
            for _ in 0..steps {
                let step = stepper
                    .advance(&mut states, &[], control(dt), || false)
                    .unwrap();
                assert_eq!(step.duration_s, dt);
                assert!(step.energy_residual_j.abs() < 1e-12 * initial_energy.abs());
                assert!(step.thermal.unwrap().entropy_production_j_k >= 0.0);
            }
            let energy = gas_energy(&states, &volumes)
                + stepper.viscous_wall_storage_j().unwrap()
                + stepper.thermal_wall_energy_j().unwrap();
            assert!((energy - initial_energy).abs() < 1e-12 * initial_energy.abs());
            states
                .iter()
                .map(|state| {
                    let prim = gas.primitive(state.as_cell(), || false).unwrap();
                    [prim.pressure, density * sound * prim.velocity]
                })
                .collect::<Vec<_>>()
        });
        let field: Vec<_> = minus
            .iter()
            .zip(plus)
            .map(|(a, b)| [0.5 * (b[0] - a[0]), 0.5 * (b[1] - a[1])])
            .collect();
        let [p, u] = norm(&field, &expected);
        println!(
            "thermal_clock_steps={steps} pressure_gap_pa={p:e} velocity_gap_m_s={:e} normalized_gaps={:?}",
            u / (density * sound),
            [p / bulk, u / bulk]
        );
        assert!(p / bulk < 1e-8 && u / bulk < 1e-8);
        field
    };
    let ladder = [384, 768, 1536, 3072].map(solve);
    let adjacent = [0, 1, 2].map(|i| {
        let [p, u] = norm(&ladder[i], &ladder[i + 1]);
        p.max(u)
    });
    let ratios = [adjacent[0] / adjacent[1], adjacent[1] / adjacent[2]];
    println!("thermal_adjacent_clock_differences_pa={adjacent:?} ratios={ratios:?}");
    assert!(ratios.into_iter().all(|r| (3.0..=5.0).contains(&r)));
}

#[test]
fn piston_trace_matches_nonzero_constant_cp_characteristic_in_both_directions() {
    let gas = nitrogen_caloric(
        [0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        100_000.0,
        Provenance {
            source: "constant Cp characteristic fixture".into(),
            license: "fixture".into(),
            artifact: None,
        },
    );
    let t0: f64 = 293.15;
    let p0 = 101_325.0;
    let r = R / 0.0280134;
    let rho0 = p0 / (r * t0);
    let c0 = (1.4 * r * t0).sqrt();
    let reference = gas.conserved(&[rho0], 0.0, p0).unwrap();
    let gain = 0.3 * c0 / rho0;
    for sign in [-1.0, 1.0] {
        let u: f64 = sign * 7.0;
        let t = t0 + sign * 2.0;
        let inside_velocity = u - 5.0 * c0 * ((t / t0).sqrt() - 1.0);
        let inside = gas
            .conserved(
                &[rho0 * (t / t0).powf(2.5)],
                inside_velocity,
                p0 * (t / t0).powf(3.5),
            )
            .unwrap();
        let held = gain * rho0 * u - 0.5 * u * u;
        let mut trace = [0.0; 3];
        let (p, head) = gas
            .subsonic_right_impedance_trace(
                inside.as_cell(),
                reference.as_cell(),
                [gain, held],
                &mut trace,
                || false,
            )
            .unwrap();
        assert!((p.pressure - p0).abs() < 2e-8, "p={p:?}");
        assert!((p.velocity - u).abs() < 2e-10, "p={p:?}");
        assert!((p.temperature - t0).abs() < 2e-10, "p={p:?}");
        assert!((head - 0.5 * u * u).abs() < 2e-8);
    }
}

#[test]
fn full_piston_closes_exterior_balances_and_replays_both_flow_signs() {
    let gas = nitrogen();
    let (medium, rho0, sound) = matched_nitrogen_medium(&gas);
    let duct = wall_duct(&medium, 3, 3);
    let dt = 0.2e-6;
    let ambient = gas.conserved(&[rho0], 0.0, medium.pressure).unwrap();
    let bind = || {
        let mut step = duct.nonlinear_euler_viscothermal(&gas).unwrap();
        assert!(step.bind_baffled_piston_outlet(dt, &[1.01 * rho0]).is_err());
        step.bind_baffled_piston_outlet(dt, &[rho0]).unwrap();
        assert!(step.bind_baffled_piston_outlet(dt, &[rho0]).is_err());
        step
    };
    let positions = duct.node_positions();
    let mut rest = vec![ambient; positions.len()];
    let mut quiet = bind();
    let quiet_report = quiet
        .advance(&mut rest, &[], control(dt), || false)
        .unwrap();
    assert!(quiet_report.radiation.unwrap().dissipation_j < 1e-25);
    assert!(quiet.radiation_storage_j().unwrap() < 1e-25);
    for state in &rest {
        let p = gas.primitive(state.as_cell(), || false).unwrap();
        assert!((p.pressure - medium.pressure).abs() < 1e-9 && p.velocity.abs() < 1e-10);
    }

    for sign in [-1.0, 1.0] {
        let mut states: Vec<_> = positions
            .iter()
            .map(|x| {
                let pressure = sign * 600.0 * (0.25 + 0.75 * x / LENGTH);
                gas.conserved(
                    &[rho0 + pressure / sound.powi(2)],
                    0.0,
                    medium.pressure + pressure,
                )
                .unwrap()
            })
            .collect();
        let mut runner = bind();
        let mut twin = bind();
        let mut replay_states = states.clone();
        let volumes = runner.nodal_volumes_m3().to_vec();
        let total_mass = |states: &[Conserved]| {
            states
                .iter()
                .zip(&volumes)
                .map(|(state, v)| state.partial_densities[0] * v)
                .sum::<f64>()
        };
        let stored = |runner: &DgEulerStepper<'_>| {
            [
                runner.viscous_wall_storage_j().unwrap(),
                runner.thermal_wall_energy_j().unwrap(),
                runner.radiation_storage_j().unwrap(),
            ]
        };
        let initial_energy = gas_energy(&states, &volumes);
        let initial_mass = total_mass(&states);
        let mut outward_mass = 0.0;
        let mut exterior = 0.0;
        let mut loss = 0.0;
        let mut largest_work_defect = 0.0_f64;
        let mut minimum_entropy = f64::INFINITY;
        for _ in 0..24 {
            let step = runner
                .advance(&mut states, &[], control(dt), || false)
                .unwrap();
            let out = step.radiation.unwrap();
            assert!(
                out.stage_volume_flows_m3_s
                    .into_iter()
                    .all(|q| sign * q > 0.0)
            );
            assert!(out.dissipation_j > 0.0);
            outward_mass += out.exterior_species_kg[0];
            exterior += out.reservoir_energy_j;
            loss += out.dissipation_j;
            largest_work_defect = largest_work_defect.max(out.work_residual_j.abs());
            let entropy = step.entropy.source_entropy_change_j_k
                + out.exterior_entropy_j_k
                + step.thermal.unwrap().wall_entropy_change_j_k;
            minimum_entropy = minimum_entropy.min(entropy);
            assert!(entropy >= -1e-16, "signed entropy remainder {entropy:e}");
            assert_eq!(
                step,
                twin.advance(&mut replay_states, &[], control(dt), || false)
                    .unwrap()
            );
        }
        let energy =
            gas_energy(&states, &volumes) + stored(&runner).iter().sum::<f64>() + exterior + loss;
        let energy_error = (energy - initial_energy).abs() / initial_energy.abs();
        let mass_error = (total_mass(&states) + outward_mass - initial_mass).abs() / initial_mass;
        println!(
            "piston_sign={sign} combined_relative_energy={energy_error:e} relative_mass={mass_error:e} min_entropy_j_k={minimum_entropy:e} loss_j={loss:e} max_piston_work_defect_j={largest_work_defect:e}"
        );
        assert!(energy_error < 1e-12 && mass_error < 1e-12);
        let before = states.clone();
        let history = stored(&runner);
        let ledger = runner.last_element_entropy().to_vec();
        assert!(
            runner
                .advance(&mut states, &[], control(dt / 2.0), || false)
                .is_err()
        );
        let mut supersonic = states.clone();
        *supersonic.last_mut().unwrap() = gas
            .conserved(&[rho0], 1.2 * sound, medium.pressure)
            .unwrap();
        let refused = supersonic.clone();
        assert!(
            runner
                .advance(&mut supersonic, &[], control(dt), || false)
                .is_err()
        );
        assert_eq!(supersonic, refused);
        let mut polls = 0;
        let replay = twin
            .advance(&mut replay_states, &[], control(dt), || {
                polls += 1;
                false
            })
            .unwrap();
        let mut observed = 0;
        assert_eq!(
            runner.advance(&mut states, &[], control(dt), || {
                observed += 1;
                observed == polls
            }),
            Err(Error::Cancelled)
        );
        assert_eq!(states, before);
        assert_eq!(stored(&runner), history);
        assert_eq!(runner.last_element_entropy(), ledger);
        assert_eq!(
            runner
                .advance(&mut states, &[], control(dt), || false)
                .unwrap(),
            replay
        );
        assert_eq!(states, replay_states);
        assert_eq!(stored(&runner), stored(&twin));
        assert_eq!(runner.last_element_entropy(), twin.last_element_entropy());
    }
}

// Independent exponential action on the original wall-enabled linear DG
// generator with the same characteristic mouth. Positive-lag history is
// constant over the outer step, and the internal series also integrates
// the physical mean flow that fills the next history slot.
fn linear_piston_reference(
    medium: &GasState,
    mesh: DgMesh,
    initial_pressure: &[f64],
    [dt, imped, sound]: [f64; 3],
    steps: usize,
    refinement: usize,
) -> (Vec<[f64; 2]>, Vec<f64>) {
    let geometry = Duct {
        segments: vec![Segment::Cylinder {
            radius: WALL_RADIUS,
            length: LENGTH,
        }],
    };
    let taps =
        fs_math::special::semicircle_hat_weights(dt / (2.0 * WALL_RADIUS / sound), 16_384).unwrap();
    let gain: f64 = taps[1..].iter().sum();
    let beta = 1.0 / (1.0 + gain);
    let loaded = DgDuct::new(
        &geometry,
        medium,
        mesh,
        DgBoundary::Closed,
        DgBoundary::resistive(imped * gain).unwrap(),
    )
    .unwrap()
    .with_viscothermal(WALL_POLES, WALL_BAND_HZ, WALL_FIT)
    .unwrap();
    let port = DgDuct::new(
        &geometry,
        medium,
        mesh,
        DgBoundary::Closed,
        DgBoundary::Port(PortId(1)),
    )
    .unwrap();
    let port_operator = port.continuous_operator();
    let direction = &port_operator.ports()[0].1;
    let operator = loaded.continuous_operator();
    let n = operator.dimension();
    let nodes = initial_pressure.len();
    let mut forcing = vec![0.0; n];
    // M_q = Zc² M_p in this uniform cylinder. Both trace corrections
    // therefore use the pressure port column in energy coordinates.
    for i in 0..nodes {
        forcing[i] = -beta * direction[i];
        forcing[nodes + i] = beta * direction[i];
    }
    let rows: Vec<Vec<_>> = operator
        .generator_per_s()
        .chunks_exact(n)
        .map(|row| {
            row.iter()
                .copied()
                .enumerate()
                .filter(|&(_, a)| a != 0.0)
                .collect()
        })
        .collect();
    let bound = rows
        .iter()
        .map(|row| row.iter().map(|(_, a)| a.abs()).sum::<f64>())
        .fold(0.0_f64, f64::max);
    let substeps = refinement * ((2.0 * dt * bound).ceil() as usize).max(1);
    let d = dt / substeps as f64;
    assert!(d * bound <= 0.5);
    // The exponential Taylor remainder beyond degree 18 at norm <=0.5
    // is below 3e-23, before roundoff.
    let product = |row: &[(usize, f64)], x: &[f64]| row.iter().map(|&(j, a)| a * x[j]).sum::<f64>();
    let mut field = loaded.to_energy_coords(initial_pressure, &vec![0.0; nodes]);
    let mut flow = Vec::with_capacity(steps);
    let mut history = vec![0.0; taps.len() - 1];
    let mut term = vec![0.0; n];
    let mut scratch = vec![0.0; n];
    let mut mean = vec![0.0; n];
    for _ in 0..steps {
        let lag: f64 = taps[1..].iter().zip(&history).map(|(w, q)| w * q).sum();
        mean.fill(0.0);
        for _ in 0..substeps {
            for i in 0..n {
                term[i] = d * (product(&rows[i], &field) + forcing[i] * lag);
                mean[i] += field[i] + 0.5 * term[i];
            }
            for (value, &increment) in field.iter_mut().zip(&term) {
                *value += increment;
            }
            for order in 2..=18 {
                for i in 0..n {
                    scratch[i] = (d / f64::from(order)) * product(&rows[i], &term);
                    mean[i] += scratch[i] / f64::from(order + 1);
                    field[i] += scratch[i];
                }
                core::mem::swap(&mut scratch, &mut term);
            }
        }
        let (pressure, volume) = loaded.from_energy_coords(&mean);
        let outgoing = (pressure[nodes - 1] / imped + volume[nodes - 1]) / substeps as f64;
        let q = beta * (outgoing + lag);
        history.rotate_right(1);
        history[0] = q;
        flow.push(q);
    }
    let (pressure, volume) = loaded.from_energy_coords(&field);
    let fields = pressure
        .into_iter()
        .zip(volume)
        .map(|(p, q)| [p, imped * q])
        .collect();
    (fields, flow)
}

#[test]
fn full_piston_one_pascal_matches_wall_enabled_linear_dg() {
    use std::f64::consts::PI;

    let gas = nitrogen();
    let (medium, rho0, sound) = matched_nitrogen_medium(&gas);
    let area = PI * WALL_RADIUS.powi(2);
    let mesh = DgMesh {
        elements: 2,
        order: 5,
    };
    let duct = wall_duct(&medium, mesh.order, mesh.elements);
    let initial = duct.project_initial_state(|x| (0.5 * PI * x / LENGTH).cos(), |_| 0.0);
    let z0 = rho0 * sound / area;
    let duration = 240e-6;
    let bulk = rho0 * sound.powi(2);
    let norm = |a: &[[f64; 2]], b: &[[f64; 2]]| {
        a.iter().zip(b).fold([0.0_f64; 2], |mut out, (a, b)| {
            for i in 0..2 {
                out[i] = out[i].max((a[i] - b[i]).abs());
            }
            out
        })
    };
    let mut previous: Option<Vec<[f64; 2]>> = None;
    for steps in [192, 384, 768, 1536] {
        let dt = duration / steps as f64;
        let (target, linear_flow) =
            linear_piston_reference(&medium, mesh, initial.pressure(), [dt, z0, sound], steps, 1);
        if steps == 1536 {
            let (fine, fine_flows) = linear_piston_reference(
                &medium,
                mesh,
                initial.pressure(),
                [dt, z0, sound],
                steps,
                2,
            );
            let difference = norm(&target, &fine);
            let flow_difference = linear_flow
                .iter()
                .zip(fine_flows)
                .map(|(a, b)| z0 * (a - b).abs())
                .fold(0.0, f64::max);
            println!(
                "piston_linear_reference_refinement_pa={difference:?}, flow_equivalent_pa={flow_difference:e}"
            );
            assert!(difference.iter().all(|e| *e < 2e-10) && flow_difference < 2e-10);
        }
        let [minus, plus] = [-1.0, 1.0].map(|sign| {
            let mut runner = duct.nonlinear_euler_viscothermal(&gas).unwrap();
            runner.bind_baffled_piston_outlet(dt, &[rho0]).unwrap();
            let mut states: Vec<_> = initial
                .pressure()
                .iter()
                .map(|p| {
                    gas.conserved(
                        &[rho0 + sign * p / sound.powi(2)],
                        0.0,
                        medium.pressure + sign * p,
                    )
                    .unwrap()
                })
                .collect();
            let mut flow = Vec::new();
            let mut loss = 0.0;
            for _ in 0..steps {
                let step = runner
                    .advance(&mut states, &[], control(dt), || false)
                    .unwrap();
                assert_eq!(step.duration_s, dt);
                assert_eq!(step.retries, 0);
                let piston = step.radiation.unwrap();
                loss += piston.dissipation_j;
                flow.push(0.5 * piston.stage_volume_flows_m3_s.iter().sum::<f64>());
            }
            assert!(loss > 0.0);
            let field: Vec<_> = states
                .iter()
                .map(|state| {
                    let p = gas.primitive(state.as_cell(), || false).unwrap();
                    [p.pressure, rho0 * sound * p.velocity]
                })
                .collect();
            (field, flow)
        });
        let field: Vec<_> = minus
            .0
            .iter()
            .zip(&plus.0)
            .map(|(a, b)| [0.5 * (b[0] - a[0]), 0.5 * (b[1] - a[1])])
            .collect();
        let errors = norm(&field, &target);
        let maximum_flow = linear_flow.iter().map(|q| q.abs()).fold(0.0, f64::max);
        let error_flow = linear_flow
            .iter()
            .zip(minus.1.iter().zip(&plus.1))
            .map(|(q, (a, b))| (0.5 * (b - a) - q).abs())
            .fold(0.0, f64::max);
        let adjacent = previous.as_ref().map(|prev| norm(prev, &field));
        println!(
            "coupled_piston_steps={steps} pressure_error_pa={:e} velocity_error_m_s={:e} normalized_errors={:?} max_outlet_m3_s={maximum_flow:e} outlet_error_m3_s={error_flow:e} adjacent_pressure_equivalent_pa={adjacent:?}",
            errors[0],
            errors[1] / (rho0 * sound),
            errors.map(|e| e / bulk)
        );
        assert!(errors.iter().all(|e| e / bulk < 1e-8));
        assert!(maximum_flow > 0.0 && error_flow * z0 / bulk < 1e-8);
        previous = Some(field);
    }
}

#[test]
fn automatic_capture_preserves_resolved_flow_and_defends_the_localized_front() {
    use std::f64::consts::PI;

    let gas = nitrogen();
    let (medium, density, sound) = matched_nitrogen_medium(&gas);
    let duct = wall_duct(&medium, 3, 3);
    let controls = DgEulerShockCapture {
        minimum_signal_pa: 0.05,
        start: 0.02,
        full: 0.2,
        maximum_blend: 0.6,
        maximum_saturated_fraction: 0.5,
    };
    let bind = |dt| {
        let mut runner = duct.nonlinear_euler_viscothermal(&gas).unwrap();
        runner.bind_baffled_piston_outlet(dt, &[density]).unwrap();
        runner
    };
    let node_state = |p: f64| {
        gas.conserved(&[density + p / sound.powi(2)], 0.0, medium.pressure + p)
            .unwrap()
    };
    let positions = duct.node_positions();
    for clocks in [32, 64, 128] {
        let dt = 6.4e-6 / f64::from(clocks);
        let mut smooth: Vec<_> = positions
            .iter()
            .map(|x| node_state((0.5 * PI * x / LENGTH).cos()))
            .collect();
        let mut explicit = smooth.clone();
        let mut automatic = bind(dt);
        automatic.enable_shock_capture(controls).unwrap();
        let mut baseline = bind(dt);
        for _ in 0..clocks {
            let a = automatic
                .advance(&mut smooth, &[], control(dt), || false)
                .unwrap();
            let b = baseline
                .advance(&mut explicit, &[], control(dt), || false)
                .unwrap();
            assert_eq!(a, b);
            assert_eq!(
                automatic.last_automatic_subcell_fractions(),
                Some(&[0.0; 3][..])
            );
        }
        assert_eq!(smooth, explicit);
    }

    let dt = 2e-8;
    let element_nodes = fs_duct::dg::lgl_rule(3).unwrap().nodes;
    let mut initial = vec![node_state(0.0); positions.len()];
    for (state, &x) in initial[8..].iter_mut().zip(&element_nodes) {
        let legendre = 0.5 * x * (5.0 * x * x - 3.0);
        *state = node_state(200.0 * legendre);
    }
    // At the coarser fixed clock the discontinuous front excites a second
    // element above the same signal floor. A saturated fraction of two
    // thirds must refuse without publishing the attempted step.
    let coarse_dt = 2e-7;
    let mut coarse = bind(coarse_dt);
    coarse.enable_shock_capture(controls).unwrap();
    let mut coarse_states = initial.clone();
    coarse
        .advance(&mut coarse_states, &[], control(coarse_dt), || false)
        .unwrap();
    let coarse_before = coarse_states.clone();
    let coarse_piston = coarse.radiation_storage_j();
    assert_eq!(
        coarse.advance(&mut coarse_states, &[], control(coarse_dt), || false),
        Err(Error::Invalid(
            "full-energy DG capture saturated too many elements"
        ))
    );
    assert_eq!(coarse_states, coarse_before);
    assert_eq!(coarse.radiation_storage_j(), coarse_piston);
    assert_eq!(
        coarse.last_automatic_subcell_fractions(),
        Some(&[0.0, 0.0, 0.6][..])
    );
    let mut saturated = bind(dt);
    saturated
        .enable_shock_capture(DgEulerShockCapture {
            maximum_saturated_fraction: 0.0,
            ..controls
        })
        .unwrap();
    let mut rejected = initial.clone();
    assert_eq!(
        saturated.advance(&mut rejected, &[], control(dt), || false),
        Err(Error::Invalid(
            "full-energy DG capture saturated too many elements"
        ))
    );
    assert_eq!(rejected, initial);
    assert_eq!(
        saturated.last_automatic_subcell_fractions(),
        Some(&[0.0; 3][..])
    );
    assert_eq!(saturated.radiation_storage_j(), Some(0.0));

    let mut automatic = bind(dt);
    automatic.enable_shock_capture(controls).unwrap();
    let mut twin = bind(dt);
    twin.enable_shock_capture(controls).unwrap();
    let mut states = initial.clone();
    let mut control_states = initial.clone();
    let mut explicit = initial.clone();
    let mut unblended = initial;
    let volumes = automatic.nodal_volumes_m3().to_vec();
    let initial_energy = gas_energy(&states, &volumes);
    let manual = bind(dt)
        .advance(&mut explicit, &[0.0, 0.0, 0.6], control(dt), || false)
        .unwrap();
    bind(dt)
        .advance(&mut unblended, &[], control(dt), || false)
        .unwrap();
    let step = automatic
        .advance(&mut states, &[], control(dt), || false)
        .unwrap();
    assert_eq!(step, manual);
    assert!(states == explicit && states != unblended);
    assert_eq!(
        step,
        twin.advance(&mut control_states, &[], control(dt), || false)
            .unwrap()
    );
    let outlet = step.radiation.unwrap();
    let entropy = step.entropy.source_entropy_change_j_k
        + outlet.exterior_entropy_j_k
        + step.thermal.unwrap().wall_entropy_change_j_k;
    assert!(outlet.dissipation_j > 0.0 && entropy > 0.0);
    let combined_energy = gas_energy(&states, &volumes)
        + automatic.viscous_wall_storage_j().unwrap()
        + automatic.thermal_wall_energy_j().unwrap()
        + automatic.radiation_storage_j().unwrap()
        + outlet.reservoir_energy_j
        + outlet.dissipation_j;
    assert!((combined_energy - initial_energy).abs() < 1e-12 * initial_energy.abs());
    let fractions = automatic
        .last_automatic_subcell_fractions()
        .unwrap()
        .to_vec();
    assert_eq!(fractions, [0.0, 0.0, 0.6]);
    let before = states.clone();
    let before_storage = [
        automatic.viscous_wall_storage_j(),
        automatic.thermal_wall_energy_j(),
        automatic.radiation_storage_j(),
    ];
    let mut polls = 0;
    let expected = twin
        .advance(&mut control_states, &[], control(dt), || {
            polls += 1;
            false
        })
        .unwrap();
    let mut observed = 0;
    assert_eq!(
        automatic.advance(&mut states, &[], control(dt), || {
            observed += 1;
            observed == polls
        }),
        Err(Error::Cancelled)
    );
    assert_eq!(states, before);
    assert_eq!(
        automatic.last_automatic_subcell_fractions(),
        Some(fractions.as_slice())
    );
    assert_eq!(
        before_storage,
        [
            automatic.viscous_wall_storage_j(),
            automatic.thermal_wall_energy_j(),
            automatic.radiation_storage_j(),
        ]
    );
    assert_eq!(
        expected,
        automatic
            .advance(&mut states, &[], control(dt), || false)
            .unwrap()
    );
    assert_eq!(states, control_states);
    println!(
        "smooth_capture_clocks=32,64,128 activated_element_fractions={fractions:?} entropy_j_k={entropy:e} exterior_work_defect_j={:e}",
        outlet.work_residual_j
    );
}

fn driven_cylinder(length: f64, radius: f64) -> Duct {
    Duct {
        segments: vec![Segment::Cylinder { radius, length }],
    }
}

fn drive_pulse(t: f64, period: f64) -> f64 {
    let phase = std::f64::consts::PI * (t / period).clamp(0.0, 1.0);
    phase.sin().powi(2)
}

// Independent linear DG propagation with a characteristic source at the
// left. Both pressure and volume-velocity traces are forced by the incident
// pressure. Integrate the piecewise affine stage waveform by Taylor action.
fn linear_inlet_reference(
    geometry: &Duct,
    medium: &GasState,
    mesh: DgMesh,
    samples_pa: &[f64],
    dt: f64,
    area: f64,
) -> Vec<[f64; 2]> {
    let model = DgDuct::new(
        geometry,
        medium,
        mesh,
        DgBoundary::Matched,
        DgBoundary::Matched,
    )
    .unwrap()
    .with_viscothermal(WALL_POLES, WALL_BAND_HZ, WALL_FIT)
    .unwrap();
    let port = DgDuct::new(
        geometry,
        medium,
        mesh,
        DgBoundary::Port(PortId(1)),
        DgBoundary::Matched,
    )
    .unwrap();
    let port_view = port.continuous_operator();
    let vector = &port_view.ports()[0].1;
    let view = model.continuous_operator();
    let nodes = mesh.elements * (mesh.order + 1);
    let n = view.dimension();
    let impedance = medium.density * medium.sound_speed / area;
    let mut forcing = vec![0.0; n];
    for (i, b) in vector[..nodes].iter().enumerate() {
        forcing[i] = b / impedance;
        // On this uniform cylinder Mq = Zc² Mp.
        forcing[nodes + i] = forcing[i];
    }
    let rows: Vec<Vec<_>> = view
        .generator_per_s()
        .chunks_exact(n)
        .map(|row| {
            row.iter()
                .copied()
                .enumerate()
                .filter(|&(_, a)| a != 0.0)
                .collect()
        })
        .collect();
    let bound = rows
        .iter()
        .map(|row| row.iter().map(|(_, a)| a.abs()).sum::<f64>())
        .fold(0.0_f64, f64::max);
    let substeps = ((2.0 * dt * bound).ceil() as usize).max(1);
    let d = dt / substeps as f64;
    let product = |row: &[(usize, f64)], x: &[f64]| row.iter().map(|&(j, a)| a * x[j]).sum::<f64>();
    let mut field = vec![0.0; n];
    let mut term = vec![0.0; n];
    let mut scratch = vec![0.0; n];
    for pair in samples_pa.windows(2) {
        let increment = (pair[1] - pair[0]) / substeps as f64;
        for sub in 0..substeps {
            let input = pair[0] + increment * sub as f64;
            for i in 0..n {
                term[i] = d * (product(&rows[i], &field) + forcing[i] * input);
            }
            for i in 0..n {
                field[i] += term[i];
                scratch[i] = 0.5 * d * (product(&rows[i], &term) + forcing[i] * increment);
            }
            for i in 0..n {
                field[i] += scratch[i];
            }
            core::mem::swap(&mut term, &mut scratch);
            for order in 3..=18 {
                for i in 0..n {
                    scratch[i] = (d / f64::from(order)) * product(&rows[i], &term);
                    field[i] += scratch[i];
                }
                core::mem::swap(&mut term, &mut scratch);
            }
        }
    }
    let (pressure, volume) = model.from_energy_coords(&field);
    pressure
        .into_iter()
        .zip(volume)
        .map(|(p, q)| [p, impedance * q])
        .collect()
}

#[test]
fn driven_one_pascal_matches_viscothermal_linear_dg() {
    let gas = nitrogen();
    let (medium, rho0, sound) = matched_nitrogen_medium(&gas);
    let geometry = driven_cylinder(0.06, WALL_RADIUS);
    let mesh = DgMesh {
        elements: 2,
        order: 5,
    };
    let duct = DgDuct::new(
        &geometry,
        &medium,
        mesh,
        DgBoundary::Closed,
        DgBoundary::Closed,
    )
    .unwrap()
    .with_viscothermal(WALL_POLES, WALL_BAND_HZ, WALL_FIT)
    .unwrap();
    let period = 200e-6;
    let ambient = gas.conserved(&[rho0], 0.0, medium.pressure).unwrap();
    let bulk = rho0 * sound.powi(2);
    let area = std::f64::consts::PI * WALL_RADIUS.powi(2);
    for steps in [384, 768, 1536] {
        let dt = period / f64::from(steps);
        let samples: Vec<_> = (0..=steps)
            .map(|i| drive_pulse(f64::from(i) * dt, period))
            .collect();
        let target = linear_inlet_reference(&geometry, &medium, mesh, &samples, dt, area);
        let [minus, plus] = [-1.0, 1.0].map(|sign| {
            let mut runner = duct.nonlinear_euler_viscothermal(&gas).unwrap();
            runner.bind_acoustic_inlet(&[rho0]).unwrap();
            runner.bind_matched_outlet(&[rho0]).unwrap();
            let mut states = vec![ambient.clone(); duct.node_positions().len()];
            for pair in samples.windows(2) {
                let report = runner
                    .advance_driven(
                        &mut states,
                        &[],
                        control(dt),
                        [sign * pair[0], sign * pair[1]],
                        || false,
                    )
                    .unwrap();
                assert_eq!(report.duration_s, dt);
            }
            states
                .iter()
                .map(|state| {
                    let p = gas.primitive(state.as_cell(), || false).unwrap();
                    [p.pressure, rho0 * sound * p.velocity]
                })
                .collect::<Vec<_>>()
        });
        let mut errors = [0.0_f64; 2];
        for ((minus, plus), target) in minus.iter().zip(&plus).zip(&target) {
            for j in 0..2 {
                errors[j] = errors[j].max((0.5 * (plus[j] - minus[j]) - target[j]).abs());
            }
        }
        let normal = errors.map(|x| x / bulk);
        println!(
            "driven_1pa_steps={steps} pressure_gap_pa={:e} velocity_gap_m_s={:e} normalized={normal:?}",
            errors[0],
            errors[1] / (rho0 * sound)
        );
        assert!(
            normal.iter().all(|e| *e < 1e-8),
            "driven field gaps {normal:?}"
        );
    }
}

#[test]
fn driven_piston_closes_both_end_transfers_and_replays() {
    let gas = nitrogen();
    let (medium, rho0, _) = matched_nitrogen_medium(&gas);
    let duct = DgDuct::new(
        &driven_cylinder(0.018, WALL_RADIUS),
        &medium,
        DgMesh {
            elements: 2,
            order: 3,
        },
        DgBoundary::Closed,
        DgBoundary::Closed,
    )
    .unwrap()
    .with_viscothermal(WALL_POLES, WALL_BAND_HZ, WALL_FIT)
    .unwrap();
    let dt = 0.2e-6;
    let bind = || {
        let mut runner = duct.nonlinear_euler_viscothermal(&gas).unwrap();
        runner.bind_acoustic_inlet(&[rho0]).unwrap();
        runner.bind_baffled_piston_outlet(dt, &[rho0]).unwrap();
        runner
    };
    let mut runner = bind();
    let mut twin = bind();
    let ambient = gas.conserved(&[rho0], 0.0, medium.pressure).unwrap();
    let mut states = vec![ambient; duct.node_positions().len()];
    let quiet = runner
        .advance_driven(&mut states, &[], control(dt), [0.0; 2], || false)
        .unwrap();
    assert_eq!(quiet.acoustic[0].unwrap().exterior_energy_j, 0.0);
    let mut replay = states.clone();
    twin.advance_driven(&mut replay, &[], control(dt), [0.0; 2], || false)
        .unwrap();
    let volumes = runner.nodal_volumes_m3().to_vec();
    let mass = |states: &[Conserved]| {
        states
            .iter()
            .zip(&volumes)
            .map(|(s, v)| s.partial_densities[0] * v)
            .sum::<f64>()
    };
    let storage = |runner: &DgEulerStepper<'_>| {
        [
            runner.viscous_wall_storage_j().unwrap(),
            runner.thermal_wall_energy_j().unwrap(),
            runner.radiation_storage_j().unwrap(),
        ]
    };
    let energy = |runner: &DgEulerStepper<'_>, states: &[Conserved]| {
        gas_energy(states, &volumes) + storage(runner).iter().sum::<f64>()
    };
    let initial_energy = energy(&runner, &states);
    let initial_mass = mass(&states);
    let mut exterior = 0.0;
    let mut exported_mass = 0.0;
    let mut piston_loss = 0.0;
    let mut entropy = 0.0;
    let wave = |i| 300.0 * drive_pulse(f64::from(i) * dt, 31e-6);
    for step in 0..480 {
        let samples = [wave(step), wave(step + 1)];
        let report = runner
            .advance_driven(&mut states, &[], control(dt), samples, || false)
            .unwrap();
        assert_eq!(
            report,
            twin.advance_driven(&mut replay, &[], control(dt), samples, || false)
                .unwrap()
        );
        let inlet = report.acoustic[0].unwrap();
        let outlet = report.radiation.unwrap();
        exterior += inlet.exterior_energy_j + outlet.reservoir_energy_j + outlet.dissipation_j;
        exported_mass += inlet.exterior_species_kg[0] + outlet.exterior_species_kg[0];
        piston_loss += outlet.dissipation_j;
        let generation = report.entropy.source_entropy_change_j_k
            + inlet.exterior_entropy_j_k
            + outlet.exterior_entropy_j_k
            + report.thermal.unwrap().wall_entropy_change_j_k;
        assert!(generation >= -1e-16);
        entropy += generation;
    }
    let de = (energy(&runner, &states) + exterior - initial_energy).abs() / initial_energy.abs();
    let dm = (mass(&states) + exported_mass - initial_mass).abs() / initial_mass;
    println!(
        "driven_two_end_steps=480 energy_residual={de:e} mass_residual={dm:e} produced_entropy_j_k={entropy:e} piston_loss_j={piston_loss:e}"
    );
    assert!(de < 1e-12 && dm < 1e-12 && entropy > 0.0 && piston_loss > 0.0);
    let prior = states.clone();
    let memories = storage(&runner);
    let ledger = runner.last_element_entropy().to_vec();
    assert!(
        runner
            .advance_driven(&mut states, &[], control(dt / 2.0), [0.0; 2], || false)
            .is_err()
    );
    assert!(
        runner
            .advance_driven(
                &mut states,
                &[],
                control(dt),
                [0.0, -medium.pressure],
                || false
            )
            .is_err()
    );
    let mut polls = 0;
    let expected = twin
        .advance_driven(&mut replay, &[], control(dt), [0.0; 2], || {
            polls += 1;
            false
        })
        .unwrap();
    let mut cancelled = 0;
    assert_eq!(
        runner.advance_driven(&mut states, &[], control(dt), [0.0; 2], || {
            cancelled += 1;
            cancelled == polls
        }),
        Err(Error::Cancelled)
    );
    assert_eq!(states, prior);
    assert_eq!(storage(&runner), memories);
    assert_eq!(runner.last_element_entropy(), ledger);
    assert_eq!(
        runner
            .advance_driven(&mut states, &[], control(dt), [0.0; 2], || false)
            .unwrap(),
        expected
    );
    assert_eq!(states, replay);
}

#[test]
#[ignore = "explicit optimized full-energy driven shock-distance ladder"]
fn driven_shock_distance_full_energy() {
    use std::f64::consts::{PI, TAU};
    let gas = nitrogen_caloric(
        [0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        100_000.0,
        Provenance {
            source: "calorically perfect nitrogen simple-wave control".into(),
            license: "fixture".into(),
            artifact: None,
        },
    );
    let (medium, rho, sound) = matched_nitrogen_medium(&gas);
    let frequency: f64 = 1_000.0;
    let amplitude = 2_000.0;
    let period = frequency.recip();
    let omega = TAU * frequency;
    let gamma = medium.gamma;
    let beta = 0.5 * (gamma + 1.0);
    let exponent = (gamma - 1.0) / (2.0 * gamma);
    // Characteristics launched at t0 reach x at t0 + x/(c0 + beta*u(t0)).
    // The first crossing is the minimum of V²/V' over the emitted cycle.
    let oracle = (0..=65_536)
        .map(|i| -0.5 * PI + PI * f64::from(i) / 65_536.0)
        .filter_map(|phase| {
            let ratio = 1.0 + amplitude / medium.pressure * phase.sin();
            let u = 2.0 * sound / (gamma - 1.0) * (ratio.powf(exponent) - 1.0);
            let du_dt = 2.0 * sound / (gamma - 1.0)
                * exponent
                * ratio.powf(exponent - 1.0)
                * (amplitude / medium.pressure)
                * omega
                * phase.cos();
            (du_dt > 0.0).then(|| (sound + beta * u).powi(2) / (beta * du_dt))
        })
        .fold(f64::INFINITY, f64::min);
    let weak_wave_oracle = rho * sound.powi(3) / (beta * omega * amplitude);
    let length = 1.2 * oracle;
    let geometry = driven_cylinder(length, 0.01);
    let ambient = gas.conserved(&[rho], 0.0, medium.pressure).unwrap();
    let control_sensor = DgEulerShockCapture {
        minimum_signal_pa: 0.2,
        start: 0.5 / 4.0_f64.powi(4),
        full: 2.0 / 4.0_f64.powi(4),
        maximum_blend: 1.0,
        maximum_saturated_fraction: 0.25,
    };
    let wave = |time: f64| {
        let fade = (time / (2.0 * period)).min(1.0);
        amplitude * (0.5 - 0.5 * (PI * fade).cos()) * (omega * time).sin()
    };
    let rungs = [48, 80, 128, 192];
    let single = std::env::var("FRANKENSIM_DRIVEN_SHOCK_RUNG")
        .ok()
        .map(|value| value.parse::<usize>().expect("numeric shock rung"));
    assert!(single.is_none_or(|rung| rungs.contains(&rung)));
    let mut fine = Vec::new();
    for elements in rungs
        .into_iter()
        .filter(|rung| single.is_none_or(|n| n == *rung))
    {
        let duct = DgDuct::new(
            &geometry,
            &medium,
            DgMesh { elements, order: 4 },
            DgBoundary::Closed,
            DgBoundary::Closed,
        )
        .unwrap();
        let mut dg = duct.nonlinear_euler_spatial(&gas).unwrap().into_stepper();
        dg.enable_shock_capture(control_sensor).unwrap();
        dg.bind_acoustic_inlet(&[rho]).unwrap();
        dg.bind_matched_outlet(&[rho]).unwrap();
        let positions = duct.node_positions();
        let mut states = vec![ambient.clone(); positions.len()];
        // Order four LGL endpoint weight is 1/10.
        let dt = 0.22 * (length / elements as f64) * 0.05 / sound;
        let steps = ((length / sound + 3.0 * period) / dt).ceil() as usize;
        let probes: Vec<_> = [0.05, 0.25, 0.45, 0.65, 0.90, 1.30]
            .into_iter()
            .map(|x| {
                (0..elements)
                    .map(|i| 5 * i + 2)
                    .min_by(|&i, &j| {
                        (positions[i] - x)
                            .abs()
                            .total_cmp(&(positions[j] - x).abs())
                    })
                    .unwrap()
            })
            .collect();
        let xs: Vec<_> = probes.iter().map(|&i| positions[i]).collect();
        let start: Vec<_> = xs.iter().map(|&x| x / sound + 2.0 * period).collect();
        let mut traces = vec![Vec::new(); probes.len()];
        let mut probe_blends = vec![0.0_f64; probes.len()];
        let mut downstream = 0.0_f64;
        let mut min_entropy = 0.0_f64;
        let mut accepted_steps = 0;
        let mut entropy_refusals = 0;
        let mut deepest_split = 0;
        const MAX_HALVINGS: usize = 8;
        let mut intervals = Vec::with_capacity(MAX_HALVINGS + 1);
        println!(
            "driven_shock_start elements={elements} steps={steps} oracle_m={oracle:e} dt_s={dt:e}"
        );
        for step in 0..steps {
            let t0 = step as f64 * dt;
            let t1 = (step + 1) as f64 * dt;
            // Report on a uniform grid even when the entropy admission
            // requests a finer step. Each child interval provides its own
            // exact SSP samples. The lossless matched tube has no wall clock.
            intervals.push((t0, t1, 0));
            while let Some((begin, end, halvings)) = intervals.pop() {
                let row = match dg.advance_driven(
                    &mut states,
                    &[],
                    control(end - begin),
                    [wave(begin), wave(end)],
                    || false,
                ) {
                    Ok(row) => row,
                    Err(Error::LocalEntropyDecrease { .. }) if halvings < MAX_HALVINGS => {
                        let middle = 0.5 * (begin + end);
                        intervals.push((middle, end, halvings + 1));
                        intervals.push((begin, middle, halvings + 1));
                        entropy_refusals += 1;
                        continue;
                    }
                    Err(error) => panic!(
                        "full-energy driven rung {elements}, interval {step}, time {begin:e}, halvings {halvings}: {error}"
                    ),
                };
                accepted_steps += 1;
                deepest_split = deepest_split.max(halvings);
                min_entropy = min_entropy.min(row.minimum_element_entropy_production_relative);
                let fractions = dg.last_automatic_subcell_fractions().unwrap();
                for (k, &node) in probes.iter().enumerate() {
                    if end >= start[k] && end < start[k] + period {
                        probe_blends[k] = probe_blends[k].max(fractions[node / 5]);
                    }
                }
                if end > 2.0 * period + oracle / sound {
                    for (i, &fraction) in fractions.iter().enumerate() {
                        if positions[i * 5] > 1.05 * oracle {
                            downstream = downstream.max(fraction);
                        }
                    }
                }
            }
            for (k, &node) in probes.iter().enumerate() {
                if t1 >= start[k] && t1 < start[k] + period {
                    let p = gas.primitive(states[node].as_cell(), || false).unwrap();
                    traces[k].push(p.pressure - medium.pressure);
                }
            }
        }
        let slopes: Vec<_> = traces
            .iter()
            .map(|trace| {
                trace
                    .windows(5)
                    .map(|p| (8.0 * (p[3] - p[1]) - (p[4] - p[0])) / (12.0 * dt))
                    .fold(0.0, f64::max)
            })
            .collect();
        assert!(slopes.iter().all(|s| s.is_finite() && *s > 0.0));
        let ys: Vec<_> = slopes.iter().map(|s| s.recip()).collect();
        let count = xs.len() as f64;
        let xm = xs.iter().sum::<f64>() / count;
        let ym = ys.iter().sum::<f64>() / count;
        let slope = xs
            .iter()
            .zip(&ys)
            .map(|(x, y)| (x - xm) * (y - ym))
            .sum::<f64>()
            / xs.iter().map(|x| (x - xm).powi(2)).sum::<f64>();
        let estimate = xm - ym / slope;
        let error = (estimate / oracle - 1.0).abs();
        let weak_wave_error = (estimate / weak_wave_oracle - 1.0).abs();
        println!(
            "driven_shock_result elements={elements} steps={steps} accepted_steps={accepted_steps} entropy_refusals={entropy_refusals} deepest_split={deepest_split} min_entropy={min_entropy:e} probes_m={xs:?} slopes_pa_s={slopes:?} estimated_m={estimate:e} oracle_m={oracle:e} error={error:e} weak_wave_oracle_m={weak_wave_oracle:e} weak_wave_error={weak_wave_error:e} probe_blends={probe_blends:?} downstream_blend={downstream:e}"
        );
        assert!(estimate.is_finite() && downstream > 0.0 && min_entropy >= -1e-14);
        assert_eq!(accepted_steps, steps + entropy_refusals);
        if elements >= 128 {
            assert!(slope < 0.0 && error <= 0.01 && weak_wave_error <= 0.01);
            assert!(probe_blends.iter().all(|&x| x == 0.0));
            fine.push(estimate);
        }
    }
    if single.is_none() {
        assert_eq!(fine.len(), 2);
        assert!((fine[1] - fine[0]).abs() <= 0.005 * oracle);
    }
}
