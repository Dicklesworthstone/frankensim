#![cfg(feature = "nonlinear-euler")]

use fs_duct::dg::euler::{DgEulerStepControl, DgEulerStepper};
use fs_duct::dg::{DgBoundary, DgDuct, DgMesh, DgSidePort, PortId};
use fs_duct::{Duct, Segment};
use fs_evidence::ValidityDomain;
use fs_gas::multicomponent::{CaloricDomain, Conserved, Error, MixtureGas};
use fs_matdb::{ConstitutiveModelCard, InitialStatePolicy, LawId, LawParameter, Provenance};
use fs_material::gas::{GasSpec, GasState};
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
