#![cfg(feature = "nonlinear-euler")]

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

fn mixture() -> MixtureGas {
    let models = CALORIC
        .into_iter()
        .zip(["A", "B"])
        .map(|([a, b, mass], name)| {
            let coefficients = [0.0, 0.0, a, b, 0.0, 0.0, 0.0, 0.0, 0.0];
            let mut parameters: std::collections::BTreeMap<_, _> = required_nasa9_parameter_dims()
                .into_iter()
                .zip(coefficients)
                .map(|((name, dims), value)| (name.to_owned(), LawParameter { value, dims }))
                .collect();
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
                validity: ValidityDomain::unconstrained().with("T", T0, 50.0),
                sources: vec![],
                provenance: Provenance {
                    source: "manufactured DG caloric polynomial".into(),
                    license: "fixture".into(),
                    artifact: None,
                },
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
                vec![Nasa9RegionV1::from_card(card).unwrap()],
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
