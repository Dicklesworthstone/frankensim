//! The lumped reduced rung: its ODE, its validity gate, and — the test that
//! justifies the whole bead — a demonstration that the gate refuses exactly
//! the regime where the cheap model is wrong (bead
//! `frankensim-extreal-program-f85xj.5.13`).

mod support;

#[path = "lumped/exchange.rs"]
mod exchange;

use fs_blake3::ContentHash;
use fs_conduction::ConductionError;
use fs_conduction::bc::{ThermalBc, ThermalBoundary, ThermalBoundaryBuilder};
use fs_conduction::field::ScalarField;
use fs_conduction::fixtures::box_grid;
use fs_conduction::lumped::{
    BiotGate, LUMPED_BIOT_CEILING, LumpedEnthalpyBody, LumpedEnthalpyMarchConfig, LumpedNetwork,
    LumpedNode, LumpedThermalTransport, MAX_LUMPED_THERMAL_TRANSPORT_SAMPLES, ValidityVerdict,
    extract_node_from_steady_rise, solve_gated, solve_lumped_enthalpy,
};
use fs_conduction::material::{CONDUCTIVITY_DIMS, ConductivityModel};
use fs_conduction::mesh::ConductionMesh;
use fs_conduction::radiation::SURFACE_EMISSIVITY_PROPERTY;
use fs_conduction::solve::LinearConfig;
use fs_conduction::transient::{TransientConfig, TransientProblem, VolumetricHeatCapacity, march};
use fs_evidence::ValidityDomain;
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey,
    PropertyValue, Provenance, SelectionPolicy, UncertaintyModel,
};
use fs_material::phase::{EnthalpyPhaseKnot, EquilibriumEnthalpyPhaseCurve, SolidLiquidPhase};
use fs_qty::Dims;
use fs_rep_mesh::TetComplex;
use support::with_cx;

const K: f64 = 10.0;
const RHO_CP: f64 = 2.0e6;
const AMBIENT: f64 = 300.0;
const EXCESS: f64 = 100.0;

fn contact_resistance() -> fs_conduction::interface::SeriesThermalResistance {
    use fs_conduction::interface::{
        ResistanceUncertainty, SeriesThermalResistance, ThermalResistanceTerm,
    };
    SeriesThermalResistance::new(vec![
        ThermalResistanceTerm::declared(
            "analytic contact",
            1.0,
            ResistanceUncertainty::Unstated,
            "synthetic 1 K/W contact",
        )
        .unwrap(),
    ])
    .unwrap()
}

#[test]
fn g1_contact_entropy_closes_exact_storage_and_separates_numerical_entropy() {
    use fs_conduction::lumped::{LumpedContactStepConfig, solve_lumped_contact_step};
    let curve = phase_curve();
    let body = enthalpy_body(&curve);
    let resistance = contact_resistance();
    let config = LumpedContactStepConfig {
        specific_enthalpy_a_j_kg: 20_000.0,
        specific_enthalpy_b_j_kg: 10_000.0,
        supplied_heat_a_j: 0.0,
        supplied_heat_b_j: 0.0,
        duration_s: 100.0,
        energy_tolerance_j: 1e-8,
    };
    with_cx(|cx| {
        let step = solve_lumped_contact_step(cx, &body, &body, &resistance, config).unwrap();
        // Two 200 J/K bodies: backward Euler moves 5000 J, to 475 K and 425 K.
        assert!((step.heat_a_to_b_j - 5000.0).abs() < 1e-8);
        let entropy = step.entropy;
        let exact = [200.0 * (-0.05_f64).ln_1p(), 200.0 * 0.0625_f64.ln_1p()];
        for side in 0..2 {
            assert!((entropy.storage_change_j_k[side] - exact[side]).abs() < 1e-10);
            assert!(entropy.temporal_defect_j_k[side] > 0.0);
        }
        let physical = 5000.0 * 50.0 / (475.0 * 425.0);
        assert!((entropy.contact_generation_j_k - physical).abs() < 1e-10);
        let stored: f64 = entropy.storage_change_j_k.into_iter().sum();
        let temporal: f64 = entropy.temporal_defect_j_k.into_iter().sum();
        let algebraic: f64 = entropy.energy_residual_entropy_j_k.into_iter().sum();
        assert!(stored > entropy.contact_generation_j_k);
        assert!((stored - entropy.contact_generation_j_k - temporal - algebraic).abs() < 1e-12);
        assert_eq!(entropy.supplied_heat_at_body_temperature_j_k, [0.0; 2]);
        for stationary in [
            LumpedContactStepConfig { duration_s: 0.0, ..config },
            LumpedContactStepConfig { specific_enthalpy_b_j_kg: 20_000.0, ..config },
        ] {
            let stopped = solve_lumped_contact_step(cx, &body, &body, &resistance, stationary).unwrap();
            assert_eq!(stopped.entropy.storage_change_j_k, [0.0; 2]);
            assert_eq!(stopped.entropy.temporal_defect_j_k, [0.0; 2]);
            assert_eq!(stopped.entropy.energy_residual_entropy_j_k, [0.0; 2]);
            assert_eq!(stopped.entropy.contact_generation_j_k, 0.0);
        }
    });
}

#[test]
fn g3_contact_temporal_entropy_converges_under_timestep_refinement() {
    use fs_conduction::lumped::{LumpedContactStepConfig, solve_lumped_contact_step};
    let curve = phase_curve();
    let body = enthalpy_body(&curve);
    let resistance = contact_resistance();
    let defects: Vec<f64> = [20, 40, 80].into_iter().map(|steps| {
        with_cx(|cx| {
            let mut ha = 20_000.0;
            let mut hb = 10_000.0;
            let mut temporal = 0.0;
            let mut stored = 0.0;
            for _ in 0..steps {
                let step = solve_lumped_contact_step(cx, &body, &body, &resistance,
                    LumpedContactStepConfig {
                        specific_enthalpy_a_j_kg: ha,
                        specific_enthalpy_b_j_kg: hb,
                        supplied_heat_a_j: 0.0,
                        supplied_heat_b_j: 0.0,
                        duration_s: 100.0 / f64::from(steps),
                        energy_tolerance_j: 1e-8,
                    }).unwrap();
                assert!(step.entropy.contact_generation_j_k > 0.0);
                assert!(step.entropy.temporal_defect_j_k.iter().all(|v| *v >= -1e-12));
                temporal += step.entropy.temporal_defect_j_k.into_iter().sum::<f64>();
                stored += step.entropy.storage_change_j_k.into_iter().sum::<f64>();
                ha = step.state_a.specific_enthalpy_j_kg();
                hb = step.state_b.specific_enthalpy_j_kg();
            }
            let ta = curve.state_at_specific_enthalpy(ha).unwrap().temperature_k();
            let tb = curve.state_at_specific_enthalpy(hb).unwrap().temperature_k();
            let exact_storage = 200.0 * (ta / 500.0).ln() + 200.0 * (tb / 400.0).ln();
            assert!((stored - exact_storage).abs() < 1e-10);
            temporal
        })
    }).collect();
    for pair in defects.windows(2) {
        assert!((0.45..0.55).contains(&(pair[1] / pair[0])), "{defects:?}");
    }
}

#[test]
fn g1_finite_contact_adapter_counts_internal_heat_once() {
    use fs_conduction::lumped::LumpedFiniteThermalContact;
    let curve = phase_curve();
    let support = enthalpy_body(&curve);
    let resistance = contact_resistance();
    let adapter = LumpedFiniteThermalContact {
        support: &support,
        support_state: curve.state_at_specific_enthalpy(10_000.0).unwrap(),
        resistance: &resistance,
        specimen_transport: LumpedThermalTransport::try_declared(35.0, 0.0).unwrap(),
        energy_tolerance_j: 1e-8,
    };
    let input = fs_material::phase::UniformEnthalpyStepInput {
        curve: &curve,
        initial: curve.state_at_specific_enthalpy(20_000.0).unwrap(),
        mass_kg: 2.0,
        volume_m3: 0.0002,
        surface_area_m2: 0.01,
        internal_heat_j: 100.0,
        duration_s: 1.0,
    };
    let proposed = with_cx(|cx| adapter.advance(cx, input).unwrap());
    let expected_heat = 100.5 / 1.01; // Two 200 J/K bodies after source deposition.
    assert!((proposed.report.contact.heat_a_to_b_j - expected_heat).abs() < 1e-8);
    assert_eq!(
        proposed.external_heat_j,
        -proposed.report.contact.heat_a_to_b_j
    );
    assert_eq!(proposed.report.internal_heat_j, 100.0);
    assert!(proposed.report.total_energy_residual_j.abs() <= 1e-8);
    assert_eq!(
        adapter.support_state.specific_enthalpy_j_kg(),
        10_000.0,
        "proposal does not publish a support update"
    );
}

#[test]
fn g1_finite_contact_heating_remains_in_domain_with_simultaneous_cooling() {
    use fs_conduction::lumped::LumpedFiniteThermalContact;
    let curve = phase_curve();
    let support = enthalpy_body(&curve);
    let resistance = contact_resistance();
    let adapter = LumpedFiniteThermalContact {
        support: &support,
        support_state: curve.state_at_specific_enthalpy(10_000.0).unwrap(),
        resistance: &resistance,
        specimen_transport: LumpedThermalTransport::try_declared(35.0, 0.0).unwrap(),
        energy_tolerance_j: 1e-8,
    };
    let input = fs_material::phase::UniformEnthalpyStepInput {
        curve: &curve,
        initial: curve.state_at_specific_enthalpy(90_000.0).unwrap(),
        mass_kg: 2.0,
        volume_m3: 0.0002,
        surface_area_m2: 0.01,
        internal_heat_j: 40_000.0,
        duration_s: 200.0,
    };
    assert!(
        curve
            .advance_specific_energy(input.initial, 20_000.0)
            .is_err()
    );
    let step = with_cx(|cx| adapter.advance(cx, input).unwrap());
    // C_A=400 J/K, C_B=200 J/K: Q=200*(775+100-400)/(1+200/400+200/200).
    assert!((step.report.contact.heat_a_to_b_j - 38_000.0).abs() < 1e-8);
    assert!((step.state.temperature_k() - 780.0).abs() < 1e-8);
    assert!((step.report.contact.state_b.temperature_k() - 590.0).abs() < 1e-8);
    assert!(step.report.total_energy_residual_j.abs() <= 1e-8);
    let foreign = phase_curve_for(ContentHash([0x91; 32]));
    assert!(
        with_cx(|cx| adapter.advance(
            cx,
            fs_material::phase::UniformEnthalpyStepInput {
                initial: foreign.state_at_specific_enthalpy(90_000.0).unwrap(),
                ..input
            }
        ))
        .is_err()
    );
}

#[test]
fn g1_g3_finite_contact_balances_sources_on_both_bodies() {
    use fs_conduction::lumped::{LumpedContactStepConfig, solve_lumped_contact_step};
    let curve = phase_curve();
    let body = enthalpy_body(&curve);
    let resistance = contact_resistance();
    with_cx(|cx| {
        for heat_b in [300.0, -100.0] {
            let config = LumpedContactStepConfig {
                specific_enthalpy_a_j_kg: 20_000.0,
                specific_enthalpy_b_j_kg: 10_000.0,
                supplied_heat_a_j: 100.0,
                supplied_heat_b_j: heat_b,
                duration_s: 1.0,
                energy_tolerance_j: 1e-8,
            };
            let step = solve_lumped_contact_step(cx, &body, &body, &resistance, config).unwrap();
            let exact_q = (100.0 + (100.0 - heat_b) / 200.0) / 1.01;
            assert!((step.heat_a_to_b_j - exact_q).abs() < 1e-8);
            let entropy = step.entropy;
            assert_eq!(entropy.supplied_heat_at_body_temperature_j_k,
                [100.0 / step.state_a.temperature_k(), heat_b / step.state_b.temperature_k()]);
            let accounted = entropy.contact_generation_j_k
                + entropy.supplied_heat_at_body_temperature_j_k.into_iter().sum::<f64>()
                + entropy.temporal_defect_j_k.into_iter().sum::<f64>()
                + entropy.energy_residual_entropy_j_k.into_iter().sum::<f64>();
            assert!((entropy.storage_change_j_k.into_iter().sum::<f64>() - accounted).abs() < 1e-12);
            assert!(
                (2.0 * (step.state_a.specific_enthalpy_j_kg() - 20_000.0) + step.heat_a_to_b_j
                    - 100.0)
                    .abs()
                    < 1e-8
            );
            assert!(
                (2.0 * (step.state_b.specific_enthalpy_j_kg() - 10_000.0)
                    - step.heat_a_to_b_j
                    - heat_b)
                    .abs()
                    < 1e-8
            );
            let reverse = solve_lumped_contact_step(
                cx,
                &body,
                &body,
                &resistance,
                LumpedContactStepConfig {
                    specific_enthalpy_a_j_kg: config.specific_enthalpy_b_j_kg,
                    specific_enthalpy_b_j_kg: config.specific_enthalpy_a_j_kg,
                    supplied_heat_a_j: heat_b,
                    supplied_heat_b_j: 100.0,
                    ..config
                },
            )
            .unwrap();
            assert!((reverse.heat_a_to_b_j + step.heat_a_to_b_j).abs() < 1e-8);
            for invalid in [
                LumpedContactStepConfig {
                    duration_s: 0.0,
                    ..config
                },
                LumpedContactStepConfig {
                    supplied_heat_a_j: f64::NAN,
                    ..config
                },
            ] {
                assert!(solve_lumped_contact_step(cx, &body, &body, &resistance, invalid).is_err());
            }
        }
    });
}

#[test]
fn g1_finite_contact_equilibrates_with_conservative_first_order_refinement() {
    use fs_conduction::lumped::{LumpedContactStepConfig, solve_lumped_contact_step};
    let curve_a = phase_curve();
    let curve_b = phase_curve_for(ContentHash([0x72; 32]));
    let a = enthalpy_body(&curve_a);
    let b =
        LumpedEnthalpyBody::try_new("other material", 3.0, 0.01, 0.0, 0.0, 0.001, 35.0, &curve_b)
            .unwrap();
    let resistance = contact_resistance();
    // cp=100 J/kg/K on this part of both charts; C_A=200, C_B=300 J/K.
    // Equilibrium is 440 K, and the difference decays with tau=120 seconds.
    let exact_a = 440.0 + 60.0 * (-1.0_f64).exp();
    let errors: Vec<f64> = [120, 240, 480]
        .into_iter()
        .map(|steps| {
            with_cx(|cx| {
                let mut ha = 20_000.0;
                let mut hb = 10_000.0;
                for _ in 0..steps {
                    let config = LumpedContactStepConfig {
                        specific_enthalpy_a_j_kg: ha,
                        specific_enthalpy_b_j_kg: hb,
                        supplied_heat_a_j: 0.0,
                        supplied_heat_b_j: 0.0,
                        duration_s: 120.0 / f64::from(steps),
                        energy_tolerance_j: 1e-8,
                    };
                    let step = solve_lumped_contact_step(cx, &a, &b, &resistance, config).unwrap();
                    assert!(step.heat_a_to_b_j > 0.0);
                    assert!(step.energy_residual_j.abs() < 1e-8);
                    assert!(step.contact_residual_j.abs() <= 1e-8);
                    ha = step.state_a.specific_enthalpy_j_kg();
                    hb = step.state_b.specific_enthalpy_j_kg();
                }
                assert!((2.0 * ha + 3.0 * hb - 70_000.0).abs() < 1e-7);
                (curve_a
                    .state_at_specific_enthalpy(ha)
                    .unwrap()
                    .temperature_k()
                    - exact_a)
                    .abs()
            })
        })
        .collect();
    for pair in errors.windows(2) {
        assert!((0.45..0.55).contains(&(pair[1] / pair[0])), "{errors:?}");
    }
}

#[test]
fn g3_finite_contact_transfers_latent_heat_and_relabels_sides() {
    use fs_conduction::lumped::{LumpedContactStepConfig, solve_lumped_contact_step};
    let curve = phase_curve();
    let body = enthalpy_body(&curve);
    let resistance = contact_resistance();
    with_cx(|cx| {
        let config = LumpedContactStepConfig {
            specific_enthalpy_a_j_kg: 70_000.0,
            specific_enthalpy_b_j_kg: 30_000.0,
            supplied_heat_a_j: 0.0,
            supplied_heat_b_j: 0.0,
            duration_s: 1000.0,
            energy_tolerance_j: 1e-8,
        };
        let step = solve_lumped_contact_step(cx, &body, &body, &resistance, config).unwrap();
        assert_eq!(step.state_b.temperature_k(), 600.0);
        assert!(step.state_b.liquid_mass_fraction() > 0.0);
        assert!(step.state_b.liquid_mass_fraction() < 1.0);
        assert!((step.entropy.storage_change_j_k[1] - step.heat_a_to_b_j / 600.0).abs() < 1e-10);
        assert_eq!(step.entropy.temporal_defect_j_k[1], 0.0);
        assert!(step.entropy.contact_generation_j_k > 0.0);
        assert!(
            (step.heat_a_to_b_j - 2.0 * 25_000.0 * step.state_b.liquid_mass_fraction()).abs()
                < 1e-7
        );
        let reverse = solve_lumped_contact_step(
            cx,
            &body,
            &body,
            &resistance,
            LumpedContactStepConfig {
                specific_enthalpy_a_j_kg: config.specific_enthalpy_b_j_kg,
                specific_enthalpy_b_j_kg: config.specific_enthalpy_a_j_kg,
                ..config
            },
        )
        .unwrap();
        assert_eq!(step.state_a, reverse.state_b);
        assert_eq!(step.state_b, reverse.state_a);
        assert_eq!(step.heat_a_to_b_j, -reverse.heat_a_to_b_j);
        assert_eq!(step.entropy.storage_change_j_k,
            [reverse.entropy.storage_change_j_k[1], reverse.entropy.storage_change_j_k[0]]);
        assert_eq!(step.entropy.contact_generation_j_k, reverse.entropy.contact_generation_j_k);
        assert_eq!(step.entropy.temporal_defect_j_k,
            [reverse.entropy.temporal_defect_j_k[1], reverse.entropy.temporal_defect_j_k[0]]);
        let loose = solve_lumped_contact_step(
            cx,
            &body,
            &body,
            &resistance,
            LumpedContactStepConfig {
                energy_tolerance_j: 1e9,
                ..config
            },
        )
        .unwrap();
        assert!(loose.heat_a_to_b_j >= 0.0);
        assert!(
            loose.state_a.temperature_k() >= loose.state_b.temperature_k(),
            "a loose residual budget cannot make passive contact reverse the temperature order"
        );
        let zero = solve_lumped_contact_step(
            cx,
            &body,
            &body,
            &resistance,
            LumpedContactStepConfig {
                duration_s: 0.0,
                ..config
            },
        )
        .unwrap();
        assert_eq!(zero.heat_a_to_b_j, 0.0);
        assert_eq!(zero.state_a.specific_enthalpy_j_kg(), 70_000.0);
    });
}

#[test]
fn g4_finite_contact_refuses_domain_exit_and_cancellation() {
    use fs_conduction::lumped::{LumpedContactStepConfig, solve_lumped_contact_step};
    let curve = phase_curve();
    let mut hot_knots = curve.knots().to_vec();
    for knot in &mut hot_knots {
        knot.temperature_k += 500.0;
    }
    let hot_curve =
        EquilibriumEnthalpyPhaseCurve::try_new(ContentHash([0x73; 32]), hot_knots).unwrap();
    let hot = enthalpy_body(&hot_curve);
    let cold = enthalpy_body(&curve);
    let resistance = contact_resistance();
    let config = LumpedContactStepConfig {
        specific_enthalpy_a_j_kg: 20_000.0,
        specific_enthalpy_b_j_kg: 95_000.0,
        supplied_heat_a_j: 0.0,
        supplied_heat_b_j: 0.0,
        duration_s: 1.0,
        energy_tolerance_j: 1e-8,
    };
    with_cx(|cx| assert!(solve_lumped_contact_step(cx, &hot, &cold, &resistance, config).is_err()));
    support::with_cancelled_cx(|cx| {
        assert!(matches!(
            solve_lumped_contact_step(cx, &hot, &cold, &resistance, config),
            Err(ConductionError::Cancelled { .. })
        ))
    });
    let high_biot =
        LumpedEnthalpyBody::try_new("poor conductor", 2.0, 0.01, 0.0, 0.0, 0.1, 0.01, &curve)
            .unwrap();
    with_cx(|cx| {
        assert!(
            solve_lumped_contact_step(
                cx,
                &cold,
                &high_biot,
                &resistance,
                LumpedContactStepConfig {
                    specific_enthalpy_b_j_kg: 10_000.0,
                    ..config
                }
            )
            .is_err()
        )
    });
}

// Unit cube: V = 1 m^3, A = 6 m^2, so Lc = V/A = 1/6 and Bi = h/(6k).
const AREA: f64 = 6.0;
const CHAR_LENGTH: f64 = 1.0 / 6.0;

fn unit_mesh(n: usize) -> ConductionMesh {
    let (complex, positions) = box_grid([n, n, n], [1.0, 1.0, 1.0]);
    let complex = TetComplex::from_tets(positions.len(), complex.tets);
    ConductionMesh::new(complex, positions).expect("unit box mesh")
}

fn linear_config() -> LinearConfig {
    LinearConfig {
        tolerance: 1e-13,
        max_iterations: 60_000,
        restart: 60,
    }
}

fn htc_for(biot: f64) -> f64 {
    biot * K / CHAR_LENGTH
}

/// The reduced model of the unit cube at a given Biot number.
fn node_at(biot: f64) -> LumpedNode {
    LumpedNode::new(
        "cube",
        RHO_CP, // C = rho c_p V, V = 1
        htc_for(biot) * AREA,
        CHAR_LENGTH,
        K,
        AREA,
    )
    .expect("node admits")
}

fn network_at(biot: f64) -> LumpedNetwork {
    LumpedNetwork::new(vec![node_at(biot)], AMBIENT).expect("network admits")
}

fn phase_curve() -> EquilibriumEnthalpyPhaseCurve {
    phase_curve_for(ContentHash([0x71; 32]))
}

fn phase_curve_for(material_card_identity: ContentHash) -> EquilibriumEnthalpyPhaseCurve {
    EquilibriumEnthalpyPhaseCurve::try_new(
        material_card_identity,
        vec![
            EnthalpyPhaseKnot {
                specific_enthalpy_j_kg: 0.0,
                temperature_k: 300.0,
                liquid_mass_fraction: 0.0,
                bulk_density_kg_m3: 11_300.0,
            },
            EnthalpyPhaseKnot {
                specific_enthalpy_j_kg: 30_000.0,
                temperature_k: 600.0,
                liquid_mass_fraction: 0.0,
                bulk_density_kg_m3: 11_100.0,
            },
            EnthalpyPhaseKnot {
                specific_enthalpy_j_kg: 55_000.0,
                temperature_k: 600.0,
                liquid_mass_fraction: 1.0,
                bulk_density_kg_m3: 10_600.0,
            },
            EnthalpyPhaseKnot {
                specific_enthalpy_j_kg: 95_000.0,
                temperature_k: 800.0,
                liquid_mass_fraction: 1.0,
                bulk_density_kg_m3: 10_300.0,
            },
        ],
    )
    .expect("admitted synthetic phase curve")
}

fn thermal_material_card() -> MaterialCard {
    thermal_material_card_with_curves(None)
}

fn thermal_material_card_with_curves(
    curve: Option<(f64, f64, InterpolationPolicy)>,
) -> MaterialCard {
    let mut claims = ClaimSet::new();
    for (name, dims, value) in [
        ("thermal_conductivity", CONDUCTIVITY_DIMS, 35.0),
        (SURFACE_EMISSIVITY_PROPERTY, Dims::NONE, 0.5),
    ] {
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new(name, dims),
                value: match curve {
                    None => PropertyValue::Scalar { value, dims },
                    Some((k, epsilon, _)) => PropertyValue::Curve {
                        abscissa: "T".to_owned(),
                        abscissa_dims: Dims([0, 0, 0, 1, 0, 0]),
                        knots: vec![
                            (300.0, value),
                            (
                                500.0,
                                if name == "thermal_conductivity" {
                                    k
                                } else {
                                    epsilon
                                },
                            ),
                            (800.0, value),
                        ],
                        dims,
                    },
                },
                validity: ValidityDomain::unconstrained().with("T", 300.0, 800.0),
                uncertainty: UncertaintyModel::Unstated,
                interpolation: curve.map_or(InterpolationPolicy::ConstantWithinValidity, |c| c.2),
                observations: Vec::new(),
                provenance: Provenance {
                    source: format!("synthetic card-backed {name}"),
                    license: "CC0-1.0".to_owned(),
                    artifact: None,
                },
            })
            .expect("thermal property claim");
    }
    MaterialCard::assemble(
        MaterialStateId {
            chemistry: "synthetic phase-change metal".to_owned(),
            phase: "solid-liquid".to_owned(),
            process: "test".to_owned(),
            revision: 0,
        },
        claims,
        Vec::new(),
    )
    .expect("thermal material card")
}

fn enthalpy_body<'a>(curve: &'a EquilibriumEnthalpyPhaseCurve) -> LumpedEnthalpyBody<'a> {
    LumpedEnthalpyBody::try_new("phase body", 2.0, 0.01, 0.0, 0.0, 0.001, 35.0, curve)
        .expect("admitted phase body")
}

fn enthalpy_config() -> LumpedEnthalpyMarchConfig {
    LumpedEnthalpyMarchConfig {
        initial_specific_enthalpy_j_kg: 20_000.0,
        ambient_temperature_k: 300.0,
        radiation_temperature_k: 300.0,
        internal_power_w: 500.0,
        duration_s: 100.0,
        maximum_step_s: 1.0,
        maximum_steps: 100,
        enthalpy_tolerance_j_kg: 1.0e-8,
    }
}

/// Mean temperature of the FULL transient at one lumped time constant.
fn full_rung_mean_at_time_constant(biot: f64) -> f64 {
    let mesh = unit_mesh(3);
    let htc = htc_for(biot);
    let tau = RHO_CP / (htc * AREA);
    let boundary: ThermalBoundary = ThermalBoundaryBuilder::new(&mesh)
        .region(
            "ambient",
            |_face| true,
            ThermalBc::robin(htc, AMBIENT).expect("robin"),
        )
        .expect("region")
        .adiabatic_remainder()
        .finish()
        .expect("partition");
    let material = ConductivityModel::isotropic_declared(K).expect("material");
    let source = ScalarField::uniform("volumetric source", 0.0).expect("no source");
    let capacity = VolumetricHeatCapacity::declared(RHO_CP).expect("capacity");
    let steps = 400;
    let config =
        TransientConfig::crank_nicolson(tau / f64::from(steps), linear_config()).expect("config");
    let initial = vec![AMBIENT + EXCESS; mesh.vertex_count()];

    let solution = with_cx(|cx| {
        march(
            cx,
            TransientProblem {
                mesh: &mesh,
                boundary: &boundary,
                material: &material,
                source: &source,
                capacity,
            },
            &config,
            &initial,
            steps as usize,
        )
        .expect("full march")
    });
    volume_weighted_mean(&mesh, &solution.temperature)
}

/// Volume-weighted mean temperature, using the lumped nodal volumes
/// `w_a = (1/4) Σ_{e ∋ a} V_e`.
///
/// A plain VERTEX average would be wrong here and wrong in a way that looks
/// plausible: a coarse cube mesh carries most of its vertices on the boundary
/// (56 of 64 at n = 3), so an unweighted mean is dominated by the coldest
/// nodes and reports a body far cooler than it is. The lumped model's state
/// is a volumetric mean, so that is what it must be compared against.
fn volume_weighted_mean(mesh: &ConductionMesh, temperature: &[f64]) -> f64 {
    let mut weights = vec![0.0f64; mesh.vertex_count()];
    for element in 0..mesh.element_count() {
        let quarter = mesh.element_volume(element) / 4.0;
        for vertex in mesh.complex().tets[element] {
            weights[vertex as usize] += quarter;
        }
    }
    let total: f64 = weights.iter().sum();
    weights
        .iter()
        .zip(temperature.iter())
        .fold(0.0f64, |acc, (w, t)| w.mul_add(*t, acc))
        / total
}

// ---------------------------------------------------------------------------
// The reduced model's own behaviour.
// ---------------------------------------------------------------------------

#[test]
fn the_closed_form_response_satisfies_the_ode_it_claims_to_solve() {
    // Checking the analytic response against the exponential formula would be
    // circular — it IS that formula. The independent check is the DIFFERENTIAL
    // EQUATION: C dT/dt must equal P - hA (T - T_amb) at every instant.
    let network = network_at(0.05);
    let node = &network.nodes()[0];
    let power = [500.0f64];
    let initial = [AMBIENT + EXCESS];

    for t in [0.0f64, 0.25, 1.0, 3.0].map(|f| f * node.time_constant_s()) {
        let h = node.time_constant_s() * 1e-6;
        let now = network.response_at(&power, &initial, t).expect("t")[0];
        let later = network.response_at(&power, &initial, t + h).expect("t+h")[0];
        let numeric_rate = (later - now) / h;
        let ode_rate =
            (power[0] - node.conductance_w_per_k() * (now - AMBIENT)) / node.capacitance_j_per_k();
        assert!(
            (numeric_rate - ode_rate).abs() < 1e-6 * ode_rate.abs().max(1.0),
            "at t={t}: dT/dt {numeric_rate} does not satisfy the ODE ({ode_rate})"
        );
    }
}

#[test]
fn the_response_honours_its_endpoints_and_time_constant() {
    let network = network_at(0.05);
    let node = &network.nodes()[0];
    let power = [0.0f64];
    let initial = [AMBIENT + EXCESS];

    let at_zero = network.response_at(&power, &initial, 0.0).expect("t=0")[0];
    assert!((at_zero - (AMBIENT + EXCESS)).abs() < 1e-12);

    // One time constant is 1/e of the way, by definition.
    let at_tau = network
        .response_at(&power, &initial, node.time_constant_s())
        .expect("tau")[0];
    let expected = AMBIENT + EXCESS * (-1.0f64).exp();
    assert!((at_tau - expected).abs() < 1e-9, "{at_tau} != {expected}");

    // Far future settles on the steady state.
    let late = network
        .response_at(&power, &initial, node.time_constant_s() * 40.0)
        .expect("late")[0];
    assert!((late - AMBIENT).abs() < 1e-6);
}

#[test]
fn g1_lumped_temperature_deviation_has_its_declared_half_life() {
    let network = network_at(0.05);
    let half_life = network.nodes()[0].temperature_deviation_half_life_s();
    let power = [500.0];
    let equilibrium = network.steady(&power).unwrap()[0];
    let initial = [equilibrium + 128.0];
    for (halves, remaining) in [(1.0, 64.0), (2.0, 32.0), (3.0, 16.0)] {
        let actual = network
            .response_at(&power, &initial, halves * half_life)
            .unwrap()[0];
        assert!((actual - equilibrium - remaining).abs() < 2e-10);
    }
    let whole = network.response_at(&power, &initial, 3.0 * half_life).unwrap();
    let mut split = initial.to_vec();
    for _ in 0..3 {
        split = network.response_at(&power, &split, half_life).unwrap();
    }
    assert!((whole[0] - split[0]).abs() < 2e-10);
}

#[test]
fn g1_lumped_half_life_survives_time_constant_overflow() {
    let node = LumpedNode::new("range", f64::MAX, 0.8, 0.01, 1.0, 1.0).unwrap();
    assert!(node.time_constant_s().is_infinite());
    let half_life = node.temperature_deviation_half_life_s();
    assert!(half_life.is_finite());
    let network = LumpedNetwork::new(vec![node], 300.0).unwrap();
    let after = network.response_at(&[0.0], &[400.0], half_life).unwrap()[0];
    assert!((after - 350.0).abs() < 1e-12, "half-life response: {after}");
}

#[test]
fn g0_lumped_response_retains_initial_state_and_resolved_small_heating() {
    // Numerical range fixture, not a temperature/material calibration claim.
    let node = LumpedNode::new("range", 1.0, 1.0, 0.01, 1.0, 1.0).unwrap();
    let network = LumpedNetwork::new(vec![node], 300.0).unwrap();
    let power = [1e100];
    let at_zero = network.response_at(&power, &[300.0], 0.0).unwrap()[0];
    assert_eq!(at_zero.to_bits(), 300.0_f64.to_bits());
    // C*dT/dt = P - G*(T-300): one joule reaches a 1 J/K body in
    // this tiny interval, and the loss correction is below binary64 resolution.
    let tiny = network.response_at(&power, &[300.0], 1e-100).unwrap()[0];
    assert!((tiny - 301.0).abs() < 1e-12, "tiny response: {tiny}");

    // Positive finite C and G can have an unrepresentable ratio C/G.
    // The zero-time identity and the dimensionless exposure still exist.
    let minimum = f64::from_bits(1);
    let node = LumpedNode::new("range", minimum, 2.0, 0.01, 1.0, 1.0).unwrap();
    let network = LumpedNetwork::new(vec![node], 0.0).unwrap();
    let unchanged = network.response_at(&[0.0], &[1.0], 0.0).unwrap()[0];
    assert_eq!(unchanged.to_bits(), 1.0_f64.to_bits());
    let after = network.response_at(&[0.0], &[1.0], minimum).unwrap()[0];
    assert!((after - (-2.0_f64).exp()).abs() < 1e-15);
}

#[test]
fn g1_lumped_response_retains_a_resolvable_long_decay_tail() {
    // Independent 80-digit Decimal oracle for 1e300 * exp(-800).
    let node = LumpedNode::new("range", 1.0, 1.0, 0.01, 1.0, 1.0).unwrap();
    let network = LumpedNetwork::new(vec![node], 0.0).unwrap();
    let late = network.response_at(&[0.0], &[1e300], 800.0).unwrap()[0];
    let expected = 3.667_874_584_177_687e-48;
    assert!((late / expected - 1.0).abs() < 2e-14, "scaled tail: {late}");
}

#[test]
fn steady_temperature_is_ambient_plus_power_over_conductance() {
    let network = network_at(0.05);
    let node = &network.nodes()[0];
    let power = 750.0;
    let steady = network.steady(&[power]).expect("steady")[0];
    let expected = AMBIENT + power / node.conductance_w_per_k();
    assert!((steady - expected).abs() < 1e-9);
}

// ---------------------------------------------------------------------------
// The gate, and the regime it protects.
// ---------------------------------------------------------------------------

#[test]
fn the_declared_ceiling_matches_the_corpus_row() {
    // The ceiling is duplicated here because fs-conduction must not depend on
    // the corpus registry. This test is what stops the duplicate drifting.
    let case = fs_vvreg::thermal_level_a::thermal_level_a_cases()
        .iter()
        .find(|case| case.id == "thermal-a-lumped-transient")
        .expect("Level-A lumped row");
    let corpus_ceiling = case
        .context
        .iter()
        .find(|entry| entry.name == "biot-number")
        .map(|entry| entry.hi)
        .expect("the row declares a Biot ceiling");
    assert!(
        (LUMPED_BIOT_CEILING - corpus_ceiling).abs() < 1e-12,
        "the crate ceiling {LUMPED_BIOT_CEILING} drifted from the corpus row's {corpus_ceiling}"
    );
}

#[test]
fn the_gate_admits_inside_the_regime_and_refuses_outside_it() {
    let gate = BiotGate::corpus_default();

    match gate.adjudicate(&network_at(0.05)) {
        ValidityVerdict::Admitted { worst_biot } => {
            assert!((worst_biot - 0.05).abs() < 1e-12);
        }
        other => panic!("small Biot must be admitted, got {other:?}"),
    }

    match gate.adjudicate(&network_at(2.0)) {
        ValidityVerdict::Refused {
            node,
            biot,
            ceiling,
        } => {
            assert_eq!(node, "cube");
            assert!((biot - 2.0).abs() < 1e-12);
            assert!((ceiling - LUMPED_BIOT_CEILING).abs() < 1e-12);
        }
        other => panic!("large Biot must be refused, got {other:?}"),
    }
}

#[test]
fn solving_outside_the_regime_refuses_rather_than_returning_a_cheap_wrong_number() {
    let error = solve_gated(
        &network_at(2.0),
        BiotGate::corpus_default(),
        &[0.0],
        &[AMBIENT + EXCESS],
        1.0,
    )
    .expect_err("outside the regime must refuse");
    match error {
        ConductionError::ScenarioRow { region, what, fix } => {
            assert_eq!(region, "cube");
            assert!(what.contains("not isothermal"), "what: {what}");
            assert!(
                what.contains("escalating"),
                "the refusal must point at the full rung, not at loosening the gate: {what}"
            );
            assert!(fix.contains("escalate"));
        }
        other => panic!("expected a scenario-row refusal, got {other:?}"),
    }
}

#[test]
fn a_loosened_gate_reports_the_ceiling_it_actually_applied() {
    // Loosening is the caller's decision to own, so it must be visible in the
    // verdict rather than indistinguishable from the corpus default.
    let loose = BiotGate::at(5.0).expect("loosened gate");
    assert!((loose.ceiling() - 5.0).abs() < 1e-12);
    assert!(loose.adjudicate(&network_at(2.0)).admitted());
    assert!(
        !BiotGate::corpus_default()
            .adjudicate(&network_at(2.0))
            .admitted(),
        "the corpus gate must still refuse what a loosened one admits"
    );
    assert!(BiotGate::at(0.0).is_err());
    assert!(BiotGate::at(f64::NAN).is_err());
}

// ---------------------------------------------------------------------------
// THE point of the bead: cost and authority are separate axes.
// ---------------------------------------------------------------------------

#[test]
fn the_reduced_rung_agrees_with_the_full_one_inside_the_regime() {
    // Cheap does not mean wrong — inside its declared regime the reduced rung
    // must reproduce what the expensive one says, or it is not a rung of the
    // same graph.
    let biot = 0.05;
    let network = network_at(biot);
    let node = &network.nodes()[0];
    let reduced = solve_gated(
        &network,
        BiotGate::corpus_default(),
        &[0.0],
        &[AMBIENT + EXCESS],
        node.time_constant_s(),
    )
    .expect("inside the regime")
    .temperature_k[0];

    let full = full_rung_mean_at_time_constant(biot);
    let relative = (reduced - full).abs() / (full - AMBIENT);
    assert!(
        relative < 0.05,
        "inside the regime the rungs must agree: reduced {reduced} vs full {full} ({:.2}% apart)",
        relative * 100.0
    );
}

#[test]
fn the_reduced_rung_is_visibly_wrong_outside_the_regime_which_is_why_the_gate_exists() {
    // This is the test that justifies the gate rather than asserting it. At
    // high Biot the body is NOT isothermal: the surface cools fast while the
    // core lags, so the real mean retains more heat than a lumped model
    // predicts. The reduced rung is therefore not merely less precise here —
    // it is wrong by a margin that would change a decision.
    let biot = 2.0;
    let network = network_at(biot);
    let node = &network.nodes()[0];

    // Compute it anyway, THROUGH A LOOSENED GATE, purely to measure the error
    // the corpus gate is protecting against.
    let reduced = solve_gated(
        &network,
        BiotGate::at(10.0).expect("deliberately loosened"),
        &[0.0],
        &[AMBIENT + EXCESS],
        node.time_constant_s(),
    )
    .expect("loosened gate admits")
    .temperature_k[0];

    let full = full_rung_mean_at_time_constant(biot);
    let relative = (reduced - full).abs() / (full - AMBIENT);
    assert!(
        relative > 0.10,
        "outside the regime the rungs must visibly DISAGREE, else the gate is protecting nothing: \
         reduced {reduced} vs full {full} ({:.2}% apart)",
        relative * 100.0
    );

    // And the real body retains more heat than the lumped model claims,
    // which is the physical direction: the lagging core keeps the mean up.
    assert!(
        full > reduced,
        "a non-isothermal body should retain MORE heat than lumping predicts: full {full}, reduced {reduced}"
    );

    // The corpus gate refuses exactly this case.
    assert!(
        !BiotGate::corpus_default().adjudicate(&network).admitted(),
        "the gate must refuse the case just shown to be wrong"
    );
}

// ---------------------------------------------------------------------------
// Extraction and admission.
// ---------------------------------------------------------------------------

#[test]
fn extraction_recovers_the_conductance_that_produced_the_rise() {
    // hA = P / dT is the extraction. Round-tripping it is the check that the
    // arithmetic is the stated one; it says nothing about whether the rise it
    // was extracted from was itself trustworthy.
    let truth = node_at(0.05);
    let power = 900.0;
    let rise = power / truth.conductance_w_per_k();
    let extracted =
        extract_node_from_steady_rise("cube", power, rise, RHO_CP, CHAR_LENGTH, K, AREA)
            .expect("extraction admits");
    assert!(
        (extracted.conductance_w_per_k() - truth.conductance_w_per_k()).abs()
            < 1e-9 * truth.conductance_w_per_k()
    );
    assert!((extracted.biot() - truth.biot()).abs() < 1e-12);
}

#[test]
fn admission_refuses_degenerate_declarations() {
    assert!(
        LumpedNode::new("  ", 1.0, 1.0, 1.0, 1.0, 1.0).is_err(),
        "blank name"
    );
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(
            LumpedNode::new("n", bad, 1.0, 1.0, 1.0, 1.0).is_err(),
            "capacitance {bad}"
        );
        assert!(
            LumpedNode::new("n", 1.0, bad, 1.0, 1.0, 1.0).is_err(),
            "conductance {bad}"
        );
    }
    assert!(LumpedNetwork::new(Vec::new(), AMBIENT).is_err(), "no nodes");
    assert!(
        LumpedNetwork::new(vec![node_at(0.05), node_at(0.05)], AMBIENT).is_err(),
        "duplicate node name"
    );
    assert!(
        LumpedNetwork::new(vec![node_at(0.05)], f64::NAN).is_err(),
        "non-finite ambient"
    );

    let network = network_at(0.05);
    assert!(network.steady(&[]).is_err(), "power length mismatch");
    assert!(network.steady(&[-1.0]).is_err(), "negative node power");
    assert!(
        network.response_at(&[0.0], &[AMBIENT], -1.0).is_err(),
        "negative time"
    );
    assert!(
        network.response_at(&[0.0], &[], 1.0).is_err(),
        "initial length mismatch"
    );
    assert!(
        extract_node_from_steady_rise("n", 0.0, 1.0, 1.0, 1.0, 1.0, 1.0).is_err(),
        "zero extraction power"
    );
}

#[test]
fn the_reduced_rung_is_deterministic() {
    let network = network_at(0.05);
    let solve = || {
        solve_gated(
            &network,
            BiotGate::corpus_default(),
            &[400.0],
            &[AMBIENT + EXCESS],
            1000.0,
        )
        .expect("solve")
    };
    assert_eq!(solve(), solve());
}

#[test]
fn g1_enthalpy_march_conserves_energy_through_the_latent_heat_plateau() {
    let curve = phase_curve();
    let body = enthalpy_body(&curve);
    let march = with_cx(|cx| {
        solve_lumped_enthalpy(cx, &body, BiotGate::corpus_default(), enthalpy_config())
            .expect("Biot-admitted phase march")
    });

    let final_state = march.samples().last().expect("final sample").phase_state;
    assert_eq!(final_state.phase(), SolidLiquidPhase::SolidLiquid);
    assert!((final_state.temperature_k() - 600.0).abs() < 1.0e-10);
    assert!((final_state.specific_enthalpy_j_kg() - 45_000.0).abs() < 1.0e-6);
    assert!((final_state.liquid_mass_fraction() - 0.6).abs() < 1.0e-10);
    assert!(
        march.cumulative_absolute_energy_residual_j() < 1.0e-4,
        "discrete energy ledger drifted by {} J",
        march.cumulative_absolute_energy_residual_j()
    );
}

#[test]
fn g1_stiff_enthalpy_cooling_closes_the_actual_energy_balance() {
    let curve = phase_curve();
    let body = LumpedEnthalpyBody::try_new(
        "stiff cooling",
        2.0,
        0.01,
        1_000.0,
        0.0,
        0.001,
        35.0,
        &curve,
    )
    .unwrap();
    let config = LumpedEnthalpyMarchConfig {
        ambient_temperature_k: 400.0 + 1.0 / 7.0,
        internal_power_w: 0.0,
        duration_s: 100_000.0,
        maximum_step_s: 100_000.0,
        maximum_steps: 1,
        enthalpy_tolerance_j_kg: 1e-4,
        ..enthalpy_config()
    };
    let march =
        with_cx(|cx| solve_lumped_enthalpy(cx, &body, BiotGate::corpus_default(), config).unwrap());
    let sample = march.samples().last().unwrap();
    // In this sensible branch h = cp*(T-300), cp = 100 J/(kg K).
    // Solve the linear backward-Euler balance independently. A narrow h
    // bracket alone magnifies its error by 1 + dt*G/(m*cp) in the heat balance.
    let mass = 2.0;
    let conductance = 10.0;
    let cp = 100.0;
    let expected_h = (mass * config.initial_specific_enthalpy_j_kg
        + config.duration_s * conductance * (config.ambient_temperature_k - 300.0))
        / (mass + config.duration_s * conductance / cp);
    let h = sample.phase_state.specific_enthalpy_j_kg();
    let temperature = sample.phase_state.temperature_k();
    let residual = mass * (h - config.initial_specific_enthalpy_j_kg)
        - config.duration_s * conductance * (config.ambient_temperature_k - temperature);
    assert!((h - expected_h).abs() <= config.enthalpy_tolerance_j_kg);
    assert!(residual.abs() <= mass * config.enthalpy_tolerance_j_kg);
    assert!(sample.step_energy_residual_j.abs() <= mass * config.enthalpy_tolerance_j_kg);
    assert!(temperature >= config.ambient_temperature_k && temperature <= 500.0);
}

#[test]
fn g0_adiabatic_enthalpy_is_exact_even_with_an_inactive_extreme_reservoir() {
    let curve = phase_curve();
    let body = enthalpy_body(&curve);
    for h in [12_345.678_9, 45_000.0] {
        let config = LumpedEnthalpyMarchConfig {
            initial_specific_enthalpy_j_kg: h,
            radiation_temperature_k: 1e100,
            internal_power_w: 0.0,
            ..enthalpy_config()
        };
        let march = with_cx(|cx| {
            solve_lumped_enthalpy(cx, &body, BiotGate::corpus_default(), config).unwrap()
        });
        for sample in march.samples() {
            assert_eq!(
                sample.phase_state.specific_enthalpy_j_kg().to_bits(),
                h.to_bits()
            );
            assert_eq!(sample.net_power_into_body_w, 0.0);
            assert_eq!(sample.step_energy_residual_j, 0.0);
        }
        assert_eq!(march.cumulative_absolute_energy_residual_j(), 0.0);
    }
}

#[test]
fn g1_near_equilibrium_radiation_retains_the_physical_temperature_difference() {
    let curve = phase_curve();
    let body = LumpedEnthalpyBody::try_new(
        "near radiative equilibrium",
        2.0,
        0.01,
        0.0,
        0.8,
        0.001,
        35.0,
        &curve,
    )
    .unwrap();
    let temperature = 500.0_f64;
    let enclosure = temperature.next_up();
    let config = LumpedEnthalpyMarchConfig {
        radiation_temperature_k: enclosure,
        internal_power_w: 0.0,
        duration_s: 0.0,
        ..enthalpy_config()
    };
    let march =
        with_cx(|cx| solve_lumped_enthalpy(cx, &body, BiotGate::corpus_default(), config).unwrap());
    // For one-ULP separation the analytical derivative is accurate to f64
    // roundoff; subtracting rounded T^4 values loses substantial relative flux.
    let expected =
        4.0 * 0.8 * 5.670_374_419e-8 * 0.01 * temperature.powi(3) * (enclosure - temperature);
    let radiation = march.samples()[0].radiation_into_body_w;
    assert!(radiation > 0.0);
    assert!((radiation / expected - 1.0).abs() <= 4.0 * f64::EPSILON);
}

#[test]
fn g0_enthalpy_refuses_unrepresentable_energy_instead_of_publishing_it() {
    let curve = phase_curve();
    let body = enthalpy_body(&curve);
    let config = LumpedEnthalpyMarchConfig {
        internal_power_w: 1e-12,
        duration_s: 1.0,
        maximum_step_s: 1.0,
        maximum_steps: 1,
        enthalpy_tolerance_j_kg: 1e-16,
        ..enthalpy_config()
    };
    // The deposited energy lies below one ULP of this phase coordinate, but
    // above the explicitly admitted joule defect. No f64 endpoint can pass.
    let error = with_cx(|cx| {
        solve_lumped_enthalpy(cx, &body, BiotGate::corpus_default(), config).unwrap_err()
    });
    assert!(error.to_string().contains("representable enthalpy states"));

    let overflowing = LumpedEnthalpyBody::try_new(
        "unrepresentable radiation",
        2.0,
        1e307,
        0.0,
        0.5,
        0.001,
        35.0,
        &curve,
    )
    .unwrap();
    let error = with_cx(|cx| {
        solve_lumped_enthalpy(
            cx,
            &overflowing,
            BiotGate::corpus_default(),
            LumpedEnthalpyMarchConfig {
                radiation_temperature_k: 1_000.0,
                duration_s: 0.0,
                ..config
            },
        )
        .unwrap_err()
    });
    assert!(error.to_string().contains("power is not representable"));
}

#[test]
fn g1_distinct_fluid_and_radiation_reservoirs_hold_analytical_equilibrium() {
    let curve = phase_curve();
    let equilibrium = 500.0_f64;
    let sigma = 5.670_374_419e-8;
    for (fluid, enclosure) in [(300.0_f64, 600.0_f64), (600.0, 300.0)] {
        // Independently balance h(Tf-T) + epsilon sigma(Tr^4-T^4) = 0.
        let htc = 0.5 * sigma * (enclosure.powi(4) - equilibrium.powi(4)) / (equilibrium - fluid);
        let body = LumpedEnthalpyBody::try_new(
            "opposing reservoirs",
            0.1,
            0.02,
            htc,
            0.5,
            0.001,
            100.0,
            &curve,
        )
        .unwrap();
        let config = LumpedEnthalpyMarchConfig {
            ambient_temperature_k: fluid,
            radiation_temperature_k: enclosure,
            internal_power_w: 0.0,
            ..enthalpy_config()
        };
        let march = with_cx(|cx| {
            solve_lumped_enthalpy(cx, &body, BiotGate::corpus_default(), config).unwrap()
        });
        for sample in march.samples() {
            assert!((sample.phase_state.temperature_k() - equilibrium).abs() < 1e-8);
            assert_eq!(
                sample.convection_into_body_w.is_sign_positive(),
                fluid > equilibrium
            );
            assert_eq!(
                sample.radiation_into_body_w.is_sign_positive(),
                enclosure > equilibrium
            );
            assert!(sample.convection_into_body_w.abs() > 1.0);
            assert!(sample.net_power_into_body_w.abs() < 1e-8);
        }
        assert!(march.cumulative_absolute_energy_residual_j() < 1e-6);
    }
}

#[test]
fn g3_inactive_reservoir_does_not_change_enthalpy_but_remains_in_identity() {
    let curve = phase_curve();
    for (htc, emissivity) in [(1.0, 0.0), (0.0, 0.5)] {
        let body = LumpedEnthalpyBody::try_new(
            "one active reservoir",
            0.1,
            0.02,
            htc,
            emissivity,
            0.001,
            100.0,
            &curve,
        )
        .unwrap();
        let config = LumpedEnthalpyMarchConfig {
            ambient_temperature_k: 400.0,
            radiation_temperature_k: 400.0,
            internal_power_w: 0.0,
            duration_s: 1.0,
            ..enthalpy_config()
        };
        let mut changed = config;
        if htc == 0.0 {
            changed.ambient_temperature_k = 100_000.0;
        } else {
            changed.radiation_temperature_k = 100_000.0;
        }
        with_cx(|cx| {
            let run = |c| solve_lumped_enthalpy(cx, &body, BiotGate::corpus_default(), c).unwrap();
            let first = run(config);
            let second = run(changed);
            assert_eq!(first.samples(), second.samples());
            assert_ne!(first.identity(), second.identity());
        });
    }
}

#[test]
fn g0_radiation_reservoir_is_validated_and_controls_radiative_biot() {
    let curve = phase_curve();
    let body =
        LumpedEnthalpyBody::try_new("radiation gate", 0.1, 0.02, 0.0, 0.5, 0.001, 100.0, &curve)
            .unwrap();
    for temperature in [f64::NAN, f64::INFINITY, 0.0, -1.0, 100_000.0] {
        let config = LumpedEnthalpyMarchConfig {
            radiation_temperature_k: temperature,
            internal_power_w: 0.0,
            ..enthalpy_config()
        };
        let error = with_cx(|cx| {
            solve_lumped_enthalpy(cx, &body, BiotGate::corpus_default(), config).unwrap_err()
        });
        if temperature == 100_000.0 {
            assert!(error.to_string().contains("Biot"));
        } else {
            assert!(error.to_string().contains("radiation temperature"));
        }
    }
}

#[test]
fn g1_hot_environment_changes_phase_via_convection_and_radiation() {
    let curve = phase_curve();
    let body = LumpedEnthalpyBody::try_new(
        "radiatively heated body",
        0.1,
        0.02,
        20.0,
        0.5,
        0.001,
        100.0,
        &curve,
    )
    .expect("admitted body");
    let config = LumpedEnthalpyMarchConfig {
        initial_specific_enthalpy_j_kg: 20_000.0,
        ambient_temperature_k: 1_000.0,
        radiation_temperature_k: 1_000.0,
        internal_power_w: 0.0,
        // Long enough to enter the latent-heat interval, but intentionally
        // short of the phase curve's 95 kJ/kg evidence boundary. The solver
        // must refuse rather than extrapolate once that boundary is reached.
        duration_s: 10.0,
        maximum_step_s: 0.25,
        maximum_steps: 40,
        enthalpy_tolerance_j_kg: 1.0e-8,
    };
    let march = with_cx(|cx| {
        solve_lumped_enthalpy(cx, &body, BiotGate::corpus_default(), config)
            .expect("hot ambient march")
    });
    let initial = march.samples()[0].phase_state;
    let final_state = march.samples().last().expect("final sample").phase_state;
    assert_eq!(initial.phase(), SolidLiquidPhase::Solid);
    assert!(final_state.specific_enthalpy_j_kg() > initial.specific_enthalpy_j_kg());
    assert!(final_state.liquid_mass_fraction() > 0.0);
    assert!(
        march
            .samples()
            .iter()
            .skip(1)
            .all(|sample| sample.convection_into_body_w > 0.0
                && sample.radiation_into_body_w > 0.0)
    );
}

#[test]
fn g3_transport_preserves_source_extrema_independently_of_sampling_grid() {
    let card =
        thermal_material_card_with_curves(Some((1.0, 0.9, InterpolationPolicy::LinearInside)));
    let resolve = |grid: &[f64]| {
        LumpedThermalTransport::from_material_card(
            &card,
            "thermal_conductivity",
            grid,
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("continuously supported transport")
    };
    let coarse = resolve(&[300.0, 800.0]);
    let explicit = resolve(&[300.0, 500.0, 800.0]);
    assert_eq!(
        coarse, explicit,
        "caller grid cannot erase source knots or receipts"
    );
    let curve = phase_curve_for(card.content_hash());
    let body = LumpedEnthalpyBody::try_new_with_transport(
        "source extrema",
        0.1,
        0.02,
        20.0,
        0.001,
        coarse,
        &curve,
    )
    .expect("body");
    let expected = (20.0
        + 4.0 * 0.9 * fs_conduction::radiation::STEFAN_BOLTZMANN_W_M2_K4 * 800.0_f64.powi(3))
        * 0.001;
    assert!((body.maximum_biot(300.0) - expected).abs() < 1e-14);
    assert!(body.maximum_biot(f64::NAN).is_nan());
    assert!(body.maximum_biot(-1.0).is_nan());
    assert!(body.maximum_biot(f64::INFINITY).is_infinite());
    assert!(expected > LUMPED_BIOT_CEILING);
    with_cx(|cx| {
        assert!(
            solve_lumped_enthalpy(cx, &body, BiotGate::corpus_default(), enthalpy_config())
                .is_err(),
            "interior extrema must prevent false lumped admission"
        );
    });
}

#[test]
fn g0_transport_refuses_discrete_support_and_hidden_nonphysical_knots() {
    for curve in [
        (35.0, 0.5, InterpolationPolicy::TabulatedOnly),
        (0.0, 0.5, InterpolationPolicy::LinearInside),
        (35.0, 1.1, InterpolationPolicy::LinearInside),
    ] {
        let card = thermal_material_card_with_curves(Some(curve));
        assert!(
            LumpedThermalTransport::from_material_card(
                &card,
                "thermal_conductivity",
                &[300.0, 800.0],
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
            "unsupported transport {curve:?}"
        );
    }
    let card = thermal_material_card();
    for grid in [
        vec![],
        vec![300.0],
        vec![800.0, 300.0],
        vec![300.0, f64::NAN],
    ] {
        assert!(
            LumpedThermalTransport::from_material_card(
                &card,
                "thermal_conductivity",
                &grid,
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err()
        );
    }
}

#[test]
fn g1_card_backed_transport_drives_the_same_phase_curve_without_extrapolation() {
    let card = thermal_material_card();
    let oversized_grid = vec![300.0; MAX_LUMPED_THERMAL_TRANSPORT_SAMPLES + 1];
    assert!(
        LumpedThermalTransport::from_material_card(
            &card,
            "thermal_conductivity",
            &oversized_grid,
            SelectionPolicy::SingleClaimOnly,
        )
        .is_err(),
        "an unbounded material-query grid must refuse before sampling"
    );
    let curve = phase_curve_for(card.content_hash());
    let transport = LumpedThermalTransport::from_material_card(
        &card,
        "thermal_conductivity",
        &[300.0, 600.0, 800.0],
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("card-backed conductivity and emissivity");
    assert_eq!(
        transport.material_card_identity(),
        Some(card.content_hash())
    );
    let body = LumpedEnthalpyBody::try_new_with_transport(
        "card-backed phase body",
        0.1,
        0.02,
        20.0,
        0.001,
        transport,
        &curve,
    )
    .expect("body and transport share one card");
    let config = LumpedEnthalpyMarchConfig {
        initial_specific_enthalpy_j_kg: 20_000.0,
        ambient_temperature_k: 1_000.0,
        radiation_temperature_k: 1_000.0,
        internal_power_w: 0.0,
        duration_s: 10.0,
        maximum_step_s: 0.25,
        maximum_steps: 40,
        enthalpy_tolerance_j_kg: 1.0e-8,
    };
    let march = with_cx(|cx| {
        solve_lumped_enthalpy(cx, &body, BiotGate::corpus_default(), config)
            .expect("card-backed hot ambient march")
    });
    assert!(
        march
            .samples()
            .last()
            .expect("final sample")
            .phase_state
            .liquid_mass_fraction()
            > 0.0
    );

    let mismatched_curve = phase_curve();
    assert!(
        LumpedEnthalpyBody::try_new_with_transport(
            "mismatched card body",
            0.1,
            0.02,
            20.0,
            0.001,
            body.transport().clone(),
            &mismatched_curve,
        )
        .is_err(),
        "transport from one material card must not drive another card's phase curve"
    );
}

#[test]
fn g0_enthalpy_march_refuses_invalid_fidelity_or_missing_phase_domain() {
    let curve = phase_curve();
    let nonuniform =
        LumpedEnthalpyBody::try_new("nonuniform body", 1.0, 1.0, 20.0, 0.8, 0.1, 1.0, &curve)
            .expect("body declaration itself is valid");
    assert!(
        with_cx(|cx| solve_lumped_enthalpy(
            cx,
            &nonuniform,
            BiotGate::corpus_default(),
            enthalpy_config(),
        ))
        .is_err()
    );

    let body = enthalpy_body(&curve);
    let mut outside = enthalpy_config();
    outside.initial_specific_enthalpy_j_kg = 90_000.0;
    outside.internal_power_w = 1.0e6;
    outside.duration_s = 1.0;
    outside.maximum_step_s = 1.0;
    outside.maximum_steps = 1;
    assert!(
        with_cx(|cx| solve_lumped_enthalpy(cx, &body, BiotGate::corpus_default(), outside,))
            .is_err()
    );

    let mut unbounded_steps = enthalpy_config();
    unbounded_steps.duration_s = f64::MAX;
    unbounded_steps.maximum_step_s = f64::MIN_POSITIVE;
    assert!(
        with_cx(
            |cx| solve_lumped_enthalpy(cx, &body, BiotGate::corpus_default(), unbounded_steps,)
        )
        .is_err()
    );
}


// Synthetic source curve with a sharp emissivity decrease. C = m*cp = 100 J/K,
// A = 1 m2 and V/A = 1 mm independently admit the uniform-body approximation.
fn radiative_feedback_fixture(
    emissivity: &[(f64, f64)],
) -> (EquilibriumEnthalpyPhaseCurve, LumpedThermalTransport) {
    let mut claims = ClaimSet::new();
    for (name, dims, knots) in [
        (
            "thermal_conductivity",
            CONDUCTIVITY_DIMS,
            vec![(300.0, 100.0), (1200.0, 100.0)],
        ),
        (SURFACE_EMISSIVITY_PROPERTY, Dims::NONE, emissivity.to_vec()),
    ] {
        claims.insert_claim(PropertyClaim {
            key: PropertyKey::new(name, dims),
            value: PropertyValue::Curve {
                abscissa: "T".to_owned(),
                abscissa_dims: Dims([0, 0, 0, 1, 0, 0]),
                knots,
                dims,
            },
            validity: ValidityDomain::unconstrained().with("T", 300.0, 1200.0),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::LinearInside,
            observations: Vec::new(),
            provenance: Provenance {
                source: "synthetic radiative-feedback regression".to_owned(),
                license: "CC0-1.0".to_owned(),
                artifact: None,
            },
        }).unwrap();
    }
    let card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: "synthetic radiative-feedback specimen".to_owned(),
            phase: "solid".to_owned(),
            process: "declared regression".to_owned(),
            revision: 0,
        },
        claims,
        Vec::new(),
    ).unwrap();
    let curve = EquilibriumEnthalpyPhaseCurve::try_single_phase(
        card.content_hash(),
        SolidLiquidPhase::Solid,
        [300.0, 1200.0].into_iter().map(|temperature_k| EnthalpyPhaseKnot {
            specific_enthalpy_j_kg: 100.0 * (temperature_k - 300.0),
            temperature_k,
            liquid_mass_fraction: 0.0,
            bulk_density_kg_m3: 1000.0,
        }).collect(),
    ).unwrap();
    // Deliberately omit source-interior knots from the requested grid.
    let transport = LumpedThermalTransport::from_material_card(
        &card, "thermal_conductivity", &[300.0, 1200.0], SelectionPolicy::SingleClaimOnly,
    ).unwrap();
    (curve, transport)
}

fn radiative_feedback_body(
    curve: &EquilibriumEnthalpyPhaseCurve,
    transport: LumpedThermalTransport,
) -> LumpedEnthalpyBody<'_> {
    LumpedEnthalpyBody::try_new_with_transport(
        "radiative feedback", 1.0, 1.0, 0.0, 0.001, transport, curve,
    ).unwrap()
}

fn radiative_feedback_config() -> LumpedEnthalpyMarchConfig {
    LumpedEnthalpyMarchConfig {
        initial_specific_enthalpy_j_kg: 5000.0, // 350 K
        ambient_temperature_k: 300.0,
        radiation_temperature_k: 300.0,
        internal_power_w: 600.0,
        duration_s: 100.0,
        maximum_step_s: 100.0,
        maximum_steps: 1000,
        enthalpy_tolerance_j_kg: 1e-9,
    }
}

const FALLING_EMISSIVITY: [(f64, f64); 4] =
    [(300.0, 0.9), (400.0, 0.9), (500.0, 0.01), (1200.0, 0.01)];

#[test]
fn g1_radiative_feedback_cannot_jump_across_a_stable_thermal_equilibrium() {
    let (curve, transport) = radiative_feedback_fixture(&FALLING_EMISSIVITY);
    let body = radiative_feedback_body(&curve, transport);
    let sigma = 5.670_374_419e-8;
    let equilibrium = (600.0 / (0.9 * sigma) + 300.0_f64.powi(4)).sqrt().sqrt();
    let residual = |temperature: f64| {
        let emissivity = if temperature <= 400.0 { 0.9 } else if temperature < 500.0 {
            0.9 - 0.0089 * (temperature - 400.0)
        } else { 0.01 };
        100.0 * (temperature - 350.0)
            - 100.0 * (600.0 - emissivity * sigma * (temperature.powi(4) - 300.0_f64.powi(4)))
    };
    // The unqualified 100 s implicit balance has THREE roots. The old global
    // bracket chose the last, although the continuous trajectory cannot cross
    // the first stable equilibrium at 375.38635 K. Energy closure alone passes.
    for (left, right) in [(370.0, 380.0), (450.0, 490.0), (750.0, 780.0)] {
        assert!(residual(left) * residual(right) < 0.0);
    }
    assert!(residual(762.707_139_047_554_8).abs() < 1e-7);

    let coarse = with_cx(|cx| {
        solve_lumped_enthalpy(cx, &body, BiotGate::corpus_default(), radiative_feedback_config())
            .unwrap()
    });
    assert!(coarse.samples().len() > 2);
    assert_eq!(coarse.samples().last().unwrap().time_s, 100.0);
    let mut supplied_j = 0.0;
    for pair in coarse.samples().windows(2) {
        let dt = pair[1].time_s - pair[0].time_s;
        let before = pair[0].phase_state.temperature_k();
        let after = pair[1].phase_state.temperature_k();
        assert!(dt > 0.0 && dt < 2.0);
        assert!(after >= before && after < equilibrium);
        supplied_j += dt * pair[1].net_power_into_body_w;
    }
    let end = coarse.samples().last().unwrap();
    assert!((end.phase_state.specific_enthalpy_j_kg() - 5000.0 - supplied_j).abs() < 1e-6);

    // Independently integrate the low-temperature branch with explicit RK4;
    // two fine grids agree before comparison.
    let reference = |steps: usize| {
        let dt = 100.0 / steps as f64;
        let rate = |t: f64| (600.0 - 0.9 * sigma * (t.powi(4) - 300.0_f64.powi(4))) / 100.0;
        let mut t = 350.0;
        for _ in 0..steps {
            let a = rate(t);
            let b = rate(t + 0.5 * dt * a);
            let c = rate(t + 0.5 * dt * b);
            let d = rate(t + dt * c);
            t += dt * (a + 2.0 * b + 2.0 * c + d) / 6.0;
        }
        t
    };
    let truth = reference(2048);
    assert!((truth - reference(1024)).abs() < 1e-10);
    let fine = with_cx(|cx| {
        solve_lumped_enthalpy(cx, &body, BiotGate::corpus_default(),
            LumpedEnthalpyMarchConfig { maximum_step_s: 0.25, ..radiative_feedback_config() })
            .unwrap()
    });
    let coarse_error = (end.phase_state.temperature_k() - truth).abs();
    let fine_error = (fine.samples().last().unwrap().phase_state.temperature_k() - truth).abs();
    assert!(coarse_error < 0.002 && fine_error < coarse_error / 4.0);
}

#[test]
fn g4_radiative_feedback_refinement_respects_step_budget_and_cancellation() {
    let (curve, transport) = radiative_feedback_fixture(&FALLING_EMISSIVITY);
    let body = radiative_feedback_body(&curve, transport);
    let limited = LumpedEnthalpyMarchConfig { maximum_steps: 1, ..radiative_feedback_config() };
    assert!(with_cx(|cx| {
        solve_lumped_enthalpy(cx, &body, BiotGate::corpus_default(), limited)
    }).unwrap_err().to_string().contains("steps"));
    support::with_cancelled_cx(|cx| {
        assert!(matches!(
            solve_lumped_enthalpy(cx, &body, BiotGate::corpus_default(), radiative_feedback_config()),
            Err(ConductionError::Cancelled { .. })
        ));
    });
}

#[test]
fn g3_feedback_free_emissivity_retains_the_original_implicit_step() {
    for emissivity in [
        [(300.0, 0.9), (1200.0, 0.9)],
        [(300.0, 0.3), (1200.0, 0.9)],
    ] {
        let (curve, transport) = radiative_feedback_fixture(&emissivity);
        let body = radiative_feedback_body(&curve, transport);
        let config = LumpedEnthalpyMarchConfig { maximum_steps: 1, ..radiative_feedback_config() };
        let march = with_cx(|cx| {
            solve_lumped_enthalpy(cx, &body, BiotGate::corpus_default(), config).unwrap()
        });
        assert_eq!(march.samples().len(), 2);
        assert_eq!(march.samples()[1].time_s, 100.0);
        if emissivity[0].1 == emissivity[1].1 {
            let declared = LumpedEnthalpyBody::try_new(
                "same constant", 1.0, 1.0, 0.0, 0.9, 0.001, 100.0, &curve,
            ).unwrap();
            let original = with_cx(|cx| {
                solve_lumped_enthalpy(cx, &declared, BiotGate::corpus_default(), config).unwrap()
            });
            assert_eq!(march.samples(), original.samples());
        }
    }
}

#[test]
fn g1_spectral_heating_shares_feedback_admission_and_exact_source_energy() {
    use fs_conduction::lumped::interference::enthalpy::{
        LumpedEnthalpyPowerBinding, LumpedEnthalpySpectrumControls,
        solve_lumped_enthalpy_spectrum_cancellable,
    };
    use fs_fft::harmonic_window::{
        HarmonicProductInput, HarmonicProductLaw, HarmonicProductSpectrumLimits,
        PreparedHarmonicProductSpectrum,
    };
    use fs_math::dd::Dd;

    let (curve, transport) = radiative_feedback_fixture(&FALLING_EMISSIVITY);
    let body = radiative_feedback_body(&curve, transport);
    let source = PreparedHarmonicProductSpectrum::new(
        vec![HarmonicProductInput {
            left_frequency_hz: 0.0,
            right_frequency_hz: 0.0,
            left_amplitude: [Dd::from_f64(600.0), Dd::ZERO],
            right_amplitude: [Dd::ONE, Dd::ZERO],
            law: HarmonicProductLaw::Real,
        }],
        HarmonicProductSpectrumLimits {
            maximum_products: 1, maximum_generated_terms: 2, maximum_workspace_bytes: 64 * 1024,
        },
    ).unwrap();
    let binding = LumpedEnthalpyPowerBinding {
        body: &body, spectrum: &source, input_unit: "W", watts_per_spectrum_unit: 1.0,
        source_clock: "radiative-feedback regression",
    };
    let config = LumpedEnthalpyMarchConfig {
        internal_power_w: 0.0, ..radiative_feedback_config()
    };
    let controls = LumpedEnthalpySpectrumControls {
        start_s: 0.0, minimum_step_s: 1e-9, source_ripple_tolerance_j: 0.0,
        maximum_step_energy_residual_j: 1e-7, maximum_attempts: 2000,
        maximum_spectral_work: 1_000_000, maximum_output_samples: 1001,
        maximum_workspace_bytes: 8 * 1024 * 1024,
    };
    let run = solve_lumped_enthalpy_spectrum_cancellable(
        binding, BiotGate::corpus_default(), config, controls, || false,
    ).unwrap();
    assert!(run.samples().len() > 2);
    assert!(run.admitted_maximum_step_s() < 2.0);
    let endpoint = run.samples().last().unwrap();
    assert_eq!(endpoint.elapsed_s_dd().to_f64(), 100.0);
    assert!((endpoint.phase_state().temperature_k() - 375.385_777_894_759).abs() < 0.002);
    assert!((run.energy().source_input_j_dd().to_f64() - 60_000.0).abs() < 1e-9);
    assert!(run.energy().residual_j_dd().to_f64().abs() < 1e-5);
    for sample in run.samples() {
        assert_eq!(sample.source_ripple_bound_j(), 0.0);
    }
    let too_large_minimum = LumpedEnthalpySpectrumControls { minimum_step_s: 2.0, ..controls };
    assert!(solve_lumped_enthalpy_spectrum_cancellable(
        binding, BiotGate::corpus_default(), config, too_large_minimum, || false,
    ).unwrap_err().to_string().contains("minimum step"));
    assert!(solve_lumped_enthalpy_spectrum_cancellable(
        binding, BiotGate::corpus_default(),
        LumpedEnthalpyMarchConfig { maximum_steps: 1, ..config }, controls, || false,
    ).is_err());
    let mut polls = 0;
    assert!(matches!(solve_lumped_enthalpy_spectrum_cancellable(
        binding, BiotGate::corpus_default(), config, controls,
        || { polls += 1; polls == 20 },
    ), Err(ConductionError::Cancelled { .. })));
}

#[test]
fn g1_original_cp_extrema_keep_native_and_spectral_heating_on_the_physical_branch() {
    use fs_conduction::lumped::interference::enthalpy::{
        LumpedEnthalpyPowerBinding, LumpedEnthalpySpectrumControls,
        solve_lumped_enthalpy_spectrum_cancellable,
    };
    use fs_fft::harmonic_window::{
        HarmonicProductInput, HarmonicProductLaw, HarmonicProductSpectrumLimits,
        PreparedHarmonicProductSpectrum,
    };
    use fs_material::phase::HeatCapacityKnot;
    use fs_math::dd::Dd;

    let (original, transport) = radiative_feedback_fixture(&[
        (300.0, 0.9), (320.0, 0.9), (330.0, 0.01), (1200.0, 0.01),
    ]);
    let knots = [
        HeatCapacityKnot {
            temperature_k: 300.0, specific_heat_capacity_j_kg_k: 1.0,
            bulk_density_kg_m3: 1000.0,
        },
        HeatCapacityKnot {
            temperature_k: 1200.0, specific_heat_capacity_j_kg_k: 901.0,
            bulk_density_kg_m3: 1000.0,
        },
    ];
    let exact = EquilibriumEnthalpyPhaseCurve::try_from_heat_capacity_exact(
        original.material_card_identity(), SolidLiquidPhase::Solid, 0.0, &knots,
    ).unwrap();
    let subdivided = EquilibriumEnthalpyPhaseCurve::try_from_heat_capacity(
        original.material_card_identity(), SolidLiquidPhase::Solid, 0.0, &knots, 100.0,
    ).unwrap();
    assert_eq!(exact.knots().len(), 2);
    assert!(subdivided.knots().len() > 2);

    // Independently authored Cp(T)=1+(T-300) and h(T)=theta+theta^2/2.
    // Their public two-boundary chord has Cp=451, concealing the actual minimum
    // Cp=1. Using the chord admits the full 10 s step, whose balance has three
    // roots. The high root is above an equilibrium the physical ODE cannot cross.
    let h = |t: f64| { let theta = t - 300.0; theta + 0.5 * theta * theta };
    let sigma = 5.670_374_419e-8;
    let power = |t: f64| {
        let epsilon = if t <= 320.0 { 0.9 } else if t < 330.0 {
            0.9 - 0.089 * (t - 320.0)
        } else { 0.01 };
        100.0 - epsilon * sigma * (t.powi(4) - 300.0_f64.powi(4))
    };
    let residual = |t: f64| h(t) - h(310.0) - 10.0 * power(t);
    for (left, right) in [(315.0, 316.0), (325.0, 330.0), (344.0, 350.0)] {
        assert!(residual(left) * residual(right) < 0.0);
    }
    let feedback = sigma * 0.089 * (330.0_f64.powi(4) - 300.0_f64.powi(4));
    assert!(0.5 * 451.0 / feedback > 10.0);
    let step_limit = 0.5 / feedback;
    let equilibrium = (100.0 / (0.9 * sigma) + 300.0_f64.powi(4)).sqrt().sqrt();
    let config = LumpedEnthalpyMarchConfig {
        initial_specific_enthalpy_j_kg: h(310.0), internal_power_w: 100.0,
        duration_s: 10.0, maximum_step_s: 10.0, maximum_steps: 3000,
        ..radiative_feedback_config()
    };
    let body = radiative_feedback_body(&exact, transport.clone());
    let native = with_cx(|cx| {
        solve_lumped_enthalpy(cx, &body, BiotGate::corpus_default(), config).unwrap()
    });
    let mut heat = 0.0;
    for pair in native.samples().windows(2) {
        let dt = pair[1].time_s - pair[0].time_s;
        let before = pair[0].phase_state.temperature_k();
        let after = pair[1].phase_state.temperature_k();
        assert!(dt > 0.0 && dt <= step_limit * (1.0 + 1e-12));
        assert!(after >= before && after < equilibrium);
        assert!((pair[1].phase_state.specific_enthalpy_j_kg() - h(after)).abs() < 1e-9);
        assert!((h(after) - h(before) - dt * power(after)).abs() < 2e-9);
        heat += dt * power(after);
    }
    let endpoint = native.samples().last().unwrap();
    assert_eq!(endpoint.time_s, 10.0);
    assert!((h(endpoint.phase_state.temperature_k()) - h(310.0) - heat).abs() < 1e-6);

    // Changing only the public boundary subdivisions must not change the
    // capacity extremum, admitted step, or original nonlinear trajectory.
    let subdivided_body = radiative_feedback_body(&subdivided, transport);
    let subdivided_run = with_cx(|cx| {
        solve_lumped_enthalpy(cx, &subdivided_body, BiotGate::corpus_default(), config).unwrap()
    });
    assert_eq!(subdivided_run.samples().len(), native.samples().len());
    for (a, b) in native.samples().iter().zip(subdivided_run.samples()) {
        assert_eq!(a.time_s, b.time_s);
        assert!((a.phase_state.temperature_k() - b.phase_state.temperature_k()).abs() < 1e-8);
    }

    // A separate temperature-coordinate RK4 reference uses Cp(T) directly,
    // without consulting either production caloric inverse or its root solver.
    let reference = |steps: usize| {
        let dt = 10.0 / steps as f64;
        let rate = |t| power(t) / (1.0 + t - 300.0);
        let mut t = 310.0;
        for _ in 0..steps {
            let a = rate(t);
            let b = rate(t + 0.5 * dt * a);
            let c = rate(t + 0.5 * dt * b);
            let d = rate(t + dt * c);
            t += dt * (a + 2.0 * b + 2.0 * c + d) / 6.0;
        }
        t
    };
    let truth = reference(1024);
    assert!((truth - reference(512)).abs() < 1e-10);
    let fine = with_cx(|cx| {
        solve_lumped_enthalpy(cx, &body, BiotGate::corpus_default(),
            LumpedEnthalpyMarchConfig { maximum_step_s: 0.005, ..config }).unwrap()
    });
    let coarse_error = (endpoint.phase_state.temperature_k() - truth).abs();
    let fine_error = (fine.samples().last().unwrap().phase_state.temperature_k() - truth).abs();
    assert!(coarse_error < 0.003 && fine_error < coarse_error / 4.0);

    let spectrum = PreparedHarmonicProductSpectrum::new(
        vec![HarmonicProductInput {
            left_frequency_hz: 0.0, right_frequency_hz: 0.0,
            left_amplitude: [Dd::from_f64(100.0), Dd::ZERO],
            right_amplitude: [Dd::ONE, Dd::ZERO], law: HarmonicProductLaw::Real,
        }],
        HarmonicProductSpectrumLimits {
            maximum_products: 1, maximum_generated_terms: 2, maximum_workspace_bytes: 64 * 1024,
        },
    ).unwrap();
    let spectral = solve_lumped_enthalpy_spectrum_cancellable(
        LumpedEnthalpyPowerBinding {
            body: &body, spectrum: &spectrum, input_unit: "W", watts_per_spectrum_unit: 1.0,
            source_clock: "original Cp feedback regression",
        },
        BiotGate::corpus_default(),
        LumpedEnthalpyMarchConfig { internal_power_w: 0.0, ..config },
        LumpedEnthalpySpectrumControls {
            start_s: 0.0, minimum_step_s: 1e-9, source_ripple_tolerance_j: 0.0,
            maximum_step_energy_residual_j: 1e-9, maximum_attempts: 2000,
            maximum_spectral_work: 1_000_000, maximum_output_samples: 1001,
            maximum_workspace_bytes: 8 * 1024 * 1024,
        },
        || false,
    ).unwrap();
    assert!(spectral.admitted_maximum_step_s() <= step_limit * (1.0 + 1e-12));
    let last = spectral.samples().last().unwrap();
    assert_eq!(last.elapsed_s_dd().to_f64(), 10.0);
    assert!((last.phase_state().temperature_k() - endpoint.phase_state.temperature_k()).abs() < 1e-7);
    let energy = spectral.energy();
    assert!((energy.source_input_j_dd().to_f64() - 1000.0).abs() < 1e-10);
    assert!((energy.stored_energy_change_j_dd().to_f64()
        - (h(last.phase_state().temperature_k()) - h(310.0))).abs() < 1e-8);
    assert!(energy.residual_j_dd().to_f64().abs() < 1e-6);
}

#[test]
fn g1_discrete_gradient_contact_closes_original_caloric_entropy() {
    use fs_conduction::lumped::{
        LumpedContactStepConfig, solve_lumped_contact_step,
        solve_lumped_contact_step_discrete_gradient,
    };
    let curve = phase_curve();
    let body = enthalpy_body(&curve);
    let resistance = contact_resistance();
    let config = LumpedContactStepConfig {
        specific_enthalpy_a_j_kg: 20_000.0,
        specific_enthalpy_b_j_kg: 10_000.0,
        supplied_heat_a_j: 0.0,
        supplied_heat_b_j: 0.0,
        duration_s: 100.0,
        energy_tolerance_j: 1e-8,
    };
    with_cx(|cx| {
        let solved = solve_lumped_contact_step_discrete_gradient(
            cx, &body, &body, &resistance, config, 64,
        ).unwrap();
        let step = solved.step;
        let [ta, tb] = solved.mean_temperatures_k;
        // Independent constant-Cp logarithmic means on the actual sensible
        // branch. Endpoint temperatures still come from the source h chart.
        let final_a = step.state_a.temperature_k();
        let final_b = step.state_b.temperature_k();
        let expected_a = (final_a - 500.0) / (final_a / 500.0).ln();
        let expected_b = (final_b - 400.0) / (final_b / 400.0).ln();
        assert!((ta - expected_a).abs() < 1e-10);
        assert!((tb - expected_b).abs() < 1e-10);
        assert!((step.heat_a_to_b_j - 6668.71330353036).abs() < 1e-7);
        assert!((step.heat_a_to_b_j - 100.0 * (ta - tb)).abs() <= 1e-8);
        assert!(final_a > final_b);
        assert!(step.energy_residual_j.abs() <= 1e-8);
        assert!(step.contact_residual_j.abs() <= 1e-8);
        assert!(solved.entropy_intervals > 0 && solved.entropy_intervals <= 64);
        let entropy = step.entropy;
        let independent = [
            200.0 * (final_a / 500.0).ln(),
            200.0 * (final_b / 400.0).ln(),
        ];
        for side in 0..2 {
            assert!((entropy.storage_change_j_k[side] - independent[side]).abs() < 1e-10);
            assert!(entropy.temporal_defect_j_k[side].abs() < 1e-12);
        }
        assert!(entropy.contact_generation_j_k > 0.0);
        let storage = entropy.storage_change_j_k.into_iter().sum::<f64>();
        let defect = entropy.temporal_defect_j_k.into_iter().sum::<f64>();
        let algebraic = entropy.energy_residual_entropy_j_k.into_iter().sum::<f64>();
        assert!((storage - entropy.contact_generation_j_k - defect - algebraic).abs() < 1e-12);
        assert_eq!(entropy.supplied_heat_at_body_temperature_j_k, [0.0; 2]);
        assert_eq!(step.state_a.phase_curve_identity(), curve.identity());
        assert_eq!(step.state_b.phase_curve_identity(), curve.identity());

        // The original unresolved-stiffness option retains its endpoint law.
        let backward = solve_lumped_contact_step(cx, &body, &body, &resistance, config).unwrap();
        assert!((backward.heat_a_to_b_j - 5000.0).abs() < 1e-8);
        assert!(backward.entropy.temporal_defect_j_k.into_iter().sum::<f64>() > 0.6);
    });
}

#[test]
fn g3_discrete_gradient_contact_refines_at_second_order() {
    use fs_conduction::lumped::{LumpedContactStepConfig, solve_lumped_contact_step_discrete_gradient};
    let curve_a = phase_curve();
    let curve_b = phase_curve_for(ContentHash([0x7d; 32]));
    let a = enthalpy_body(&curve_a);
    let b = LumpedEnthalpyBody::try_new(
        "second source chart", 3.0, 0.01, 0.0, 0.0, 0.001, 35.0, &curve_b,
    ).unwrap();
    let resistance = contact_resistance();
    // C_A=200 J/K, C_B=300 J/K, R=1 K/W: tau=120 s and T_eq=440 K.
    let exact_a = 440.0 + 60.0 * (-1.0_f64).exp();
    let errors: Vec<f64> = [8, 16, 32].into_iter().map(|steps| {
        with_cx(|cx| {
            let mut ha = 20_000.0;
            let mut hb = 10_000.0;
            for _ in 0..steps {
                let result = solve_lumped_contact_step_discrete_gradient(
                    cx, &a, &b, &resistance,
                    LumpedContactStepConfig {
                        specific_enthalpy_a_j_kg: ha,
                        specific_enthalpy_b_j_kg: hb,
                        supplied_heat_a_j: 0.0,
                        supplied_heat_b_j: 0.0,
                        duration_s: 120.0 / f64::from(steps),
                        energy_tolerance_j: 1e-8,
                    },
                    128,
                ).unwrap();
                let step = result.step;
                assert!(step.heat_a_to_b_j > 0.0);
                assert!(step.state_a.temperature_k() >= step.state_b.temperature_k());
                assert!(step.entropy.temporal_defect_j_k.iter().all(|v| v.abs() < 1e-10));
                ha = step.state_a.specific_enthalpy_j_kg();
                hb = step.state_b.specific_enthalpy_j_kg();
            }
            assert!((2.0 * ha + 3.0 * hb - 70_000.0).abs() < 1e-7);
            (curve_a.temperature_at_specific_enthalpy(ha).unwrap() - exact_a).abs()
        })
    }).collect();
    for pair in errors.windows(2) {
        assert!((0.23..0.27).contains(&(pair[1] / pair[0])), "{errors:?}");
    }
}

#[test]
fn g1_discrete_gradient_contact_keeps_latent_heat_and_two_sources_on_one_balance() {
    use fs_conduction::lumped::{LumpedContactStepConfig, solve_lumped_contact_step_discrete_gradient};
    let curve = phase_curve();
    let body = enthalpy_body(&curve);
    let resistance = contact_resistance();
    let config = LumpedContactStepConfig {
        specific_enthalpy_a_j_kg: 70_000.0,
        specific_enthalpy_b_j_kg: 30_000.0,
        supplied_heat_a_j: 500.0,
        supplied_heat_b_j: -200.0,
        duration_s: 200.0,
        energy_tolerance_j: 1e-8,
    };
    with_cx(|cx| {
        let result = solve_lumped_contact_step_discrete_gradient(
            cx, &body, &body, &resistance, config, 128,
        ).unwrap();
        let step = result.step;
        assert_eq!(step.state_b.temperature_k(), 600.0);
        assert_eq!(result.mean_temperatures_k[1], 600.0);
        assert!(step.state_b.liquid_mass_fraction() > 0.0);
        assert!(step.state_b.liquid_mass_fraction() < 1.0);
        let net_b = step.heat_a_to_b_j - 200.0;
        assert!((net_b - 2.0 * 25_000.0 * step.state_b.liquid_mass_fraction()).abs() < 1e-7);
        assert!((step.entropy.storage_change_j_k[1] - net_b / 600.0).abs() < 1e-10);
        assert_eq!(step.entropy.temporal_defect_j_k[1], 0.0);
        assert_eq!(step.entropy.supplied_heat_at_body_temperature_j_k, [
            500.0 / result.mean_temperatures_k[0], -200.0 / 600.0,
        ]);
        let entropy = step.entropy;
        let accounted = entropy.contact_generation_j_k
            + entropy.supplied_heat_at_body_temperature_j_k.into_iter().sum::<f64>()
            + entropy.temporal_defect_j_k.into_iter().sum::<f64>()
            + entropy.energy_residual_entropy_j_k.into_iter().sum::<f64>();
        assert!((entropy.storage_change_j_k.into_iter().sum::<f64>() - accounted).abs() < 1e-12);
        assert!(step.energy_residual_j.abs() <= 1e-8);
        let reverse = solve_lumped_contact_step_discrete_gradient(
            cx, &body, &body, &resistance,
            LumpedContactStepConfig {
                specific_enthalpy_a_j_kg: config.specific_enthalpy_b_j_kg,
                specific_enthalpy_b_j_kg: config.specific_enthalpy_a_j_kg,
                supplied_heat_a_j: config.supplied_heat_b_j,
                supplied_heat_b_j: config.supplied_heat_a_j,
                ..config
            },
            128,
        ).unwrap();
        assert!((reverse.step.heat_a_to_b_j + step.heat_a_to_b_j).abs() < 1e-8);
        assert!((reverse.step.state_a.specific_enthalpy_j_kg()
            - step.state_b.specific_enthalpy_j_kg()).abs() < 1e-8);
        assert!((reverse.step.entropy.contact_generation_j_k
            - step.entropy.contact_generation_j_k).abs() < 1e-12);
    });
}

#[test]
fn g4_discrete_gradient_contact_preserves_equilibrium_and_bounds_original_chart_work() {
    use fs_conduction::lumped::{LumpedContactStepConfig, solve_lumped_contact_step_discrete_gradient};
    let curve = phase_curve();
    let body = enthalpy_body(&curve);
    let resistance = contact_resistance();
    let config = LumpedContactStepConfig {
        specific_enthalpy_a_j_kg: 20_000.0,
        specific_enthalpy_b_j_kg: 10_000.0,
        supplied_heat_a_j: 0.0,
        supplied_heat_b_j: 0.0,
        duration_s: 100.0,
        energy_tolerance_j: 1e-8,
    };
    with_cx(|cx| {
        let budget = solve_lumped_contact_step_discrete_gradient(
            cx, &body, &body, &resistance, config, 1,
        ).unwrap_err();
        assert!(budget.to_string().contains("original-interval budget"));
        let too_coarse = solve_lumped_contact_step_discrete_gradient(
            cx, &body, &body, &resistance,
            LumpedContactStepConfig { duration_s: 300.0, ..config }, 128,
        ).unwrap_err();
        assert!(too_coarse.to_string().contains("crosses thermal equilibrium"));
        for stationary in [
            LumpedContactStepConfig { duration_s: 0.0, ..config },
            LumpedContactStepConfig { specific_enthalpy_b_j_kg: 20_000.0, ..config },
        ] {
            let stopped = solve_lumped_contact_step_discrete_gradient(
                cx, &body, &body, &resistance, stationary, 0,
            ).unwrap();
            assert_eq!(stopped.step.heat_a_to_b_j, 0.0);
            assert_eq!(stopped.entropy_intervals, 0);
            assert_eq!(stopped.step.entropy.storage_change_j_k, [0.0; 2]);
        }
        let mut ha = config.specific_enthalpy_a_j_kg;
        let mut hb = config.specific_enthalpy_b_j_kg;
        for _ in 0..3 {
            let step = solve_lumped_contact_step_discrete_gradient(
                cx, &body, &body, &resistance,
                LumpedContactStepConfig {
                    specific_enthalpy_a_j_kg: ha, specific_enthalpy_b_j_kg: hb, ..config
                },
                64,
            ).unwrap().step;
            assert!(step.state_a.temperature_k() >= step.state_b.temperature_k());
            ha = step.state_a.specific_enthalpy_j_kg();
            hb = step.state_b.specific_enthalpy_j_kg();
        }
        let mut hot_knots = curve.knots().to_vec();
        for knot in &mut hot_knots {
            knot.temperature_k += 500.0;
        }
        let hot_curve = EquilibriumEnthalpyPhaseCurve::try_new(
            ContentHash([0x7f; 32]), hot_knots,
        ).unwrap();
        let hot = enthalpy_body(&hot_curve);
        let outside = solve_lumped_contact_step_discrete_gradient(
            cx, &hot, &body, &resistance,
            LumpedContactStepConfig { specific_enthalpy_b_j_kg: 95_000.0, ..config },
            64,
        ).unwrap_err();
        assert!(outside.to_string().contains("admitted enthalpy domain"));
        let high_biot = LumpedEnthalpyBody::try_new(
            "poor conductor", 2.0, 0.01, 0.0, 0.0, 0.1, 0.01, &curve,
        ).unwrap();
        assert!(solve_lumped_contact_step_discrete_gradient(
            cx, &body, &high_biot, &resistance, config, 128,
        ).is_err());
    });
    support::with_cancelled_cx(|cx| {
        assert!(matches!(
            solve_lumped_contact_step_discrete_gradient(
                cx, &body, &body, &resistance, config, 128,
            ),
            Err(ConductionError::Cancelled { .. }),
        ));
    });
}

#[test]
fn g1_discrete_gradient_support_callback_solves_source_and_contact_atomically() {
    use fs_conduction::lumped::LumpedFiniteThermalContact;
    let curve = phase_curve();
    let support = enthalpy_body(&curve);
    let resistance = contact_resistance();
    let adapter = LumpedFiniteThermalContact {
        support: &support,
        support_state: curve.state_at_specific_enthalpy(10_000.0).unwrap(),
        resistance: &resistance,
        specimen_transport: LumpedThermalTransport::try_declared(35.0, 0.0).unwrap(),
        energy_tolerance_j: 1e-8,
    };
    let input = fs_material::phase::UniformEnthalpyStepInput {
        curve: &curve,
        initial: curve.state_at_specific_enthalpy(90_000.0).unwrap(),
        mass_kg: 2.0,
        volume_m3: 0.0002,
        surface_area_m2: 0.01,
        internal_heat_j: 40_000.0,
        duration_s: 200.0,
    };
    // A separate source-only update would exceed this original chart.
    assert!(curve.advance_specific_energy(input.initial, 20_000.0).is_err());
    let proposed = with_cx(|cx| adapter.advance_discrete_gradient(cx, input, 256).unwrap());
    let contact = &proposed.report.contact;
    assert!((contact.step.heat_a_to_b_j - 50_125.27796315004).abs() < 1e-7);
    assert_eq!(proposed.external_heat_j, -contact.step.heat_a_to_b_j);
    assert_eq!(proposed.report.internal_heat_j, 40_000.0);
    assert!(proposed.report.total_energy_residual_j.abs() <= 1e-8);
    assert!(contact.step.entropy.temporal_defect_j_k.iter().all(|v| v.abs() < 1e-10));
    assert_eq!(proposed.state.phase_curve_identity(), curve.identity());
    assert_eq!(adapter.support_state.specific_enthalpy_j_kg(), 10_000.0);
    let foreign = phase_curve_for(ContentHash([0x7e; 32]));
    assert!(with_cx(|cx| adapter.advance_discrete_gradient(
        cx,
        fs_material::phase::UniformEnthalpyStepInput {
            initial: foreign.state_at_specific_enthalpy(90_000.0).unwrap(),
            ..input
        },
        256,
    )).is_err());
}
