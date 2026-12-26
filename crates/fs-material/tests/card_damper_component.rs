//! Live state-dependent `CardViscousDamper` conformance, coupled thermo-viscous
//! emergence ("heat changes oil viscosity, which changes friction"), domain-exit
//! refusal, and uncertainty propagation tests (bead
//! `frankensim-rc-1109-root-3gc12.11.4`, Do 3).

#![cfg(feature = "component")]
#![allow(clippy::float_cmp)]

use std::sync::Arc;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::ContentHash;
use fs_evidence::ValidityDomain;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey,
    PropertyValue, Provenance, QueryPoint, UncertaintyModel,
};
use fs_material::graph::{CardViscousDamper, ComponentParameterBlock, GraphError};
use fs_material::liquid::{DYNAMIC_VISCOSITY_DIMS, DYNAMIC_VISCOSITY_PROPERTY};
use fs_material::phase::component::UniformEnthalpyBody;
use fs_material::phase::{
    EnthalpyPhaseKnot, EquilibriumEnthalpyPhaseCurve, EquilibriumPhaseState, SolidLiquidPhase,
};
use fs_material::state_point::{
    MaterialPropertySelection, ScalarAdmissibility, ScalarPropertyRequirement,
};
use fs_ports::component::conformance::{Case, check_component, check_port_tangent};
use fs_ports::component::{Component, PortTangent};
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_qty::{Dims, QuantitySpec, Temperature};
use fs_system::{NodeId, PortRef, System, SystemBuilder};

const KELVIN: Dims = Dims([0, 0, 0, 1, 0, 0]);
const PA_S: Dims = Dims([-1, 1, -1, 0, 0, 0]);

// Manufactured VFT oil constants (synthetic software fixture; not measured data).
const VFT_MU0: f64 = 1.0e-4;
const VFT_B: f64 = 800.0;
const VFT_T0: f64 = 180.0;
const T_MIN: f64 = 280.0;
const T_MAX: f64 = 400.0;
const AREA_M2: f64 = 0.05;
const GAP_M: f64 = 1.0e-3;
const DT: f64 = 0.25;

const MU_KNOTS: [(f64, f64); 3] = [(280.0, 0.12), (340.0, 0.04), (400.0, 0.015)];

fn in_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        f(&Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 71,
                kernel_id: 114,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn close(actual: f64, expected: f64, relative: f64, absolute: f64) {
    assert!(actual.is_finite() && expected.is_finite());
    assert!(
        (actual - expected).abs() <= relative * actual.abs().max(expected.abs()) + absolute,
        "actual {actual:e}, expected {expected:e}, rel {relative:e}, abs {absolute:e}"
    );
}

fn absolute_temp_spec() -> QuantitySpec {
    QuantitySpec::semantic(SemanticType::new(
        QuantityKind::AbsoluteTemperature,
        ValueForm::Static,
    ))
}

fn provenance(tag: &str) -> Provenance {
    Provenance {
        source: format!("synthetic damper fixture: {tag}"),
        license: "CC0-1.0".into(),
        artifact: None,
    }
}

fn vft_oil_card(
    tag: &str,
    mu0_uncertainty: UncertaintyModel,
    b_uncertainty: UncertaintyModel,
    t0_uncertainty: UncertaintyModel,
) -> Arc<MaterialCard> {
    let mut claims = ClaimSet::new();
    let validity = ValidityDomain::unconstrained().with("T", T_MIN, T_MAX);
    for (name, value, dims, uncertainty) in [
        ("vft_mu_0", VFT_MU0, PA_S, mu0_uncertainty),
        ("vft_B", VFT_B, KELVIN, b_uncertainty),
        ("vft_T_0", VFT_T0, KELVIN, t0_uncertainty),
    ] {
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new(name, dims),
                value: PropertyValue::Scalar { value, dims },
                validity: validity.clone(),
                uncertainty,
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                observations: Vec::new(),
                provenance: provenance(tag),
            })
            .unwrap();
    }
    Arc::new(
        MaterialCard::assemble(
            MaterialStateId {
                chemistry: format!("synthetic-vft-oil-{tag}"),
                phase: "liquid".into(),
                process: "fixture".into(),
                revision: 0,
            },
            claims,
            vec![],
        )
        .unwrap(),
    )
}

fn curve_oil_card(uncertainty: UncertaintyModel) -> Arc<MaterialCard> {
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new(DYNAMIC_VISCOSITY_PROPERTY, DYNAMIC_VISCOSITY_DIMS),
            value: PropertyValue::Curve {
                abscissa: "T".into(),
                abscissa_dims: Temperature::DIMS,
                knots: MU_KNOTS.to_vec(),
                dims: DYNAMIC_VISCOSITY_DIMS,
            },
            validity: ValidityDomain::unconstrained().with_quantity(
                "T",
                absolute_temp_spec(),
                T_MIN,
                T_MAX,
            ),
            uncertainty,
            interpolation: InterpolationPolicy::LinearInside,
            observations: Vec::new(),
            provenance: provenance("curve"),
        })
        .unwrap();
    Arc::new(
        MaterialCard::assemble(
            MaterialStateId {
                chemistry: "synthetic-curve-oil".into(),
                phase: "liquid".into(),
                process: "fixture".into(),
                revision: 0,
            },
            claims,
            vec![],
        )
        .unwrap(),
    )
}

fn vft_mu(kelvin: f64) -> f64 {
    VFT_MU0 * fs_math::det::exp(VFT_B / (kelvin - VFT_T0))
}

fn curve_mu_and_slope(kelvin: f64) -> (f64, f64) {
    for pair in MU_KNOTS.windows(2) {
        let ((t0, y0), (t1, y1)) = (pair[0], pair[1]);
        if kelvin >= t0 && kelvin <= t1 {
            let slope = (y1 - y0) / (t1 - t0);
            return (y0 + slope * (kelvin - t0), slope);
        }
    }
    panic!("temperature {kelvin} outside curve support");
}

fn solid_thermal_chart() -> EquilibriumEnthalpyPhaseCurve {
    let knot = |kelvin: f64| EnthalpyPhaseKnot {
        specific_enthalpy_j_kg: 100.0 * (kelvin - 300.0),
        temperature_k: kelvin,
        liquid_mass_fraction: 0.0,
        bulk_density_kg_m3: 850.0,
    };
    EquilibriumEnthalpyPhaseCurve::try_single_phase(
        ContentHash([0x3c; 32]),
        SolidLiquidPhase::Solid,
        vec![knot(250.0), knot(2000.0)],
    )
    .unwrap()
}

fn build_heated_damper_system(
    damper: CardViscousDamper,
    velocity_m_s: f64,
    mass_kg: f64,
) -> (System, NodeId, NodeId, PortRef) {
    let chart = solid_thermal_chart();
    let mut builder = SystemBuilder::new();
    let damper_id = builder.add_with_tangent("damper", damper, ()).unwrap();
    let body_id = builder
        .add_with_tangent(
            "oil_body",
            UniformEnthalpyBody::new(chart.clone(), mass_kg).unwrap(),
            chart.state_at_specific_enthalpy(0.0).unwrap(),
        )
        .unwrap();
    let a = builder.port(damper_id, "a").unwrap();
    let b = builder.port(damper_id, "b").unwrap();
    let heat = builder.port(damper_id, "heat").unwrap();
    builder
        .boundary(a, Box::new(move |_, _, out| out[0] = velocity_m_s))
        .unwrap();
    builder
        .boundary(b, Box::new(|_, _, out| out[0] = 0.0))
        .unwrap();
    builder
        .common_effort(builder.port(body_id, "heat").unwrap(), &[heat])
        .unwrap();
    let mut system = builder.seal().unwrap();
    assert!(system.guess(heat, &[300.0]));
    (system, damper_id, body_id, a)
}

/// Independent backward-step oracle using logarithmic-mean port temperature of
/// the UniformEnthalpyBody (`C = 100 * mass_kg` J/K).
fn vft_heater_oracle(kelvin: f64, dv: f64, capacity_j_k: f64, dt: f64) -> (f64, f64) {
    let power = |next: f64| {
        let inc = next - kelvin;
        let t_port = if inc == 0.0 {
            kelvin
        } else {
            inc / (inc / kelvin).ln_1p()
        };
        vft_mu(t_port) * (AREA_M2 / GAP_M) * dv * dv
    };
    let mut lo = kelvin;
    let mut hi = kelvin + dt * power(kelvin) / capacity_j_k + 1.0;
    while hi - kelvin <= dt * power(hi) / capacity_j_k {
        hi = kelvin + 2.0 * (hi - kelvin);
    }
    for _ in 0..90 {
        let mid = 0.5 * lo + 0.5 * hi;
        if mid - kelvin < dt * power(mid) / capacity_j_k {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let next = 0.5 * lo + 0.5 * hi;
    (next, dt * power(next))
}

#[test]
fn vft_and_curve_dampers_pass_conformance_and_analytic_port_tangents() {
    let vft_card = vft_oil_card(
        "conformance",
        UncertaintyModel::RelativeHalfWidth {
            fraction: 0.03,
            confidence: 0.95,
        },
        UncertaintyModel::HalfWidth {
            half_width: 12.0,
            confidence: 0.95,
        },
        UncertaintyModel::HalfWidth {
            half_width: 2.0,
            confidence: 0.95,
        },
    );
    let vft_ref = QueryPoint::new().with("T", 300.0).unwrap();
    let vft_damper = CardViscousDamper::from_vft_card(
        "vft-damper",
        vft_card,
        &vft_ref,
        AREA_M2,
        GAP_M,
        MaterialPropertySelection::SingleClaimOnly,
    )
    .unwrap();

    let curve_card = curve_oil_card(UncertaintyModel::Unstated);
    let curve_ref = QueryPoint::new()
        .with_quantity("T", absolute_temp_spec(), 300.0)
        .unwrap();
    let curve_damper = CardViscousDamper::from_viscosity_card(
        "curve-damper",
        curve_card,
        &curve_ref,
        "T",
        AREA_M2,
        GAP_M,
        MaterialPropertySelection::SingleClaimOnly,
    )
    .unwrap();

    in_cx(&CancelGate::new_clock_free(), |cx| {
        for kelvin in [295.0, 325.0, 375.0] {
            let inputs = [1.4, -0.3, kelvin];
            let case = Case {
                state: &(),
                stale: &(),
                dt_s: DT,
                inputs: &inputs,
            };
            check_component(&vft_damper, &case, cx).unwrap();
            check_port_tangent(&vft_damper, &case, 2e-5, 1e-10, cx).unwrap();

            check_component(&curve_damper, &case, cx).unwrap();
            check_port_tangent(&curve_damper, &case, 2e-5, 1e-10, cx).unwrap();

            // Verify curve-damper outputs & temperature sensitivity match hand formula.
            let mut outputs = [0.0; 3];
            let mut next = ();
            vft_damper
                .propose(&(), DT, &inputs, &mut next, &mut outputs, cx)
                .unwrap();
            let dv = inputs[0] - inputs[1];
            let expected_f = vft_mu(kelvin) * (AREA_M2 / GAP_M) * dv;
            close(outputs[0], expected_f, 1e-12, 1e-15);
            close(outputs[1], -expected_f, 1e-12, 1e-15);
            close(outputs[2], -expected_f * dv, 1e-12, 1e-15);

            let mut curve_out = [0.0; 3];
            curve_damper
                .propose(&(), DT, &inputs, &mut next, &mut curve_out, cx)
                .unwrap();
            let (mu_c, dmu_c) = curve_mu_and_slope(kelvin);
            let f_c = mu_c * (AREA_M2 / GAP_M) * dv;
            close(curve_out[0], f_c, 1e-12, 1e-15);
            let mut jvp_t = [0.0; 3];
            curve_damper
                .jvp(&(), DT, &inputs, &[0.0, 0.0, 1.0], &mut jvp_t, cx)
                .unwrap();
            let df_dt = dmu_c * (AREA_M2 / GAP_M) * dv;
            close(jvp_t[0], df_dt, 1e-12, 1e-15);
            close(jvp_t[1], -df_dt, 1e-12, 1e-15);
            close(jvp_t[2], -df_dt * dv, 1e-12, 1e-15);
        }
    });
}

#[test]
fn viscous_heating_thins_vft_oil_and_lowers_drag_emergently_in_system() {
    let card = vft_oil_card(
        "coupled",
        UncertaintyModel::RelativeHalfWidth {
            fraction: 0.02,
            confidence: 0.95,
        },
        UncertaintyModel::HalfWidth {
            half_width: 5.0,
            confidence: 0.95,
        },
        UncertaintyModel::Unstated,
    );
    let ref_point = QueryPoint::new().with("T", 300.0).unwrap();
    let damper = CardViscousDamper::from_vft_card(
        "oil-film",
        card,
        &ref_point,
        AREA_M2,
        GAP_M,
        MaterialPropertySelection::SingleClaimOnly,
    )
    .unwrap();

    // 0.05 kg * 100 J/(kg K) = 5 J/K thermal capacity; dv = 2.5 m/s.
    let dv = 2.5;
    let mass_kg = 0.05;
    let capacity_j_k = 100.0 * mass_kg;
    let (mut system, damper_id, body_id, port_a) = build_heated_damper_system(damper, dv, mass_kg);

    let mut kelvin = 300.0;
    let mut total_heat = 0.0;
    let mut forces = Vec::new();
    let mut temps = Vec::new();
    let step_dt = 0.5;
    in_cx(&CancelGate::new_clock_free(), |cx| {
        for _ in 0..40 {
            let (next_k, step_q) = vft_heater_oracle(kelvin, dv, capacity_j_k, step_dt);
            kelvin = next_k;
            total_heat += step_q;
            system.step(step_dt, cx).unwrap();
            let state = system.state::<EquilibriumPhaseState>(body_id).unwrap();
            close(state.temperature_k(), kelvin, 0.0, 1e-8);
            temps.push(state.temperature_k());
            forces.push(system.last_output(port_a)[0]);
        }
    });

    assert!(
        kelvin > 335.0 && kelvin < T_MAX,
        "expected substantial warming within card bounds, got {kelvin} K"
    );
    assert!(
        temps.windows(2).all(|w| w[1] > w[0]),
        "oil must heat monotonically"
    );
    assert!(
        forces.windows(2).all(|w| w[1] < w[0]),
        "viscous drag force must drop monotonically as live VFT oil warms and thins"
    );
    assert!(
        forces[39] < 0.5 * forces[0],
        "expected >50% drag reduction from live oil thinning: {} -> {}",
        forces[0],
        forces[39]
    );

    let ledger = system.ledger();
    let stored = ledger.nodes[body_id.index()].stored_change_j.value();
    let dissipated = ledger.nodes[damper_id.index()].dissipated_j.value();
    let boundary_work: f64 = ledger
        .boundaries
        .iter()
        .map(|b| b.energy_in_j.value())
        .sum();
    close(stored, total_heat, 1e-9, 1e-9);
    close(dissipated, stored, 1e-9, 1e-9);
    close(boundary_work, stored, 1e-9, 1e-9);
    close(ledger.energy_residual_j(), 0.0, 0.0, 1e-8);
    assert!(
        ledger.nodes[damper_id.index()]
            .entropy_generated_j_per_k
            .value()
            > 0.0
    );
}

#[test]
fn leaving_card_validity_domain_refuses_atomically_standalone_and_in_system() {
    let card = vft_oil_card(
        "ood",
        UncertaintyModel::Unstated,
        UncertaintyModel::Unstated,
        UncertaintyModel::Unstated,
    );
    let ref_point = QueryPoint::new().with("T", 300.0).unwrap();
    let damper = CardViscousDamper::from_vft_card(
        "ood-damper",
        card,
        &ref_point,
        AREA_M2,
        GAP_M,
        MaterialPropertySelection::SingleClaimOnly,
    )
    .unwrap();

    // Standalone: past T_MAX (405 K) and below T_MIN (275 K) refuse without writing outputs.
    in_cx(&CancelGate::new_clock_free(), |cx| {
        for bad_t in [275.0, 405.0] {
            let sentinel = [42.0, -7.0, 99.0];
            let mut outputs = sentinel;
            let mut next = ();
            let err = damper
                .propose(&(), DT, &[1.0, 0.0, bad_t], &mut next, &mut outputs, cx)
                .unwrap_err();
            assert!(
                matches!(err, GraphError::Card(_)),
                "expected typed card domain-exit refusal at {bad_t} K, got {err:?}"
            );
            assert_eq!(outputs, sentinel, "refusal must not mutate outputs");
        }
    });

    // Coupled System: high shear speed heats past 400 K -> kernel refuses without mutating body.
    let (mut system, _damper_id, body_id, _a) = build_heated_damper_system(damper, 6.0, 0.02);
    in_cx(&CancelGate::new_clock_free(), |cx| {
        let mut refused = false;
        for _ in 0..40 {
            let before = *system.state::<EquilibriumPhaseState>(body_id).unwrap();
            if system.step(1.0, cx).is_err() {
                let after = *system.state::<EquilibriumPhaseState>(body_id).unwrap();
                assert_eq!(
                    after.temperature_k().to_bits(),
                    before.temperature_k().to_bits(),
                    "failed step past card validity must preserve state bit-for-bit"
                );
                refused = true;
                break;
            }
        }
        assert!(refused, "overheating past 400 K must refuse");
    });
}

/// The card spells it `dynamic_viscosity`; its user may write `dynamic-viscosity`.
#[test]
fn a_parameter_block_answers_to_the_name_it_was_asked_for() {
    let asked = "dynamic-viscosity";
    let card = curve_oil_card(UncertaintyModel::Unstated);
    let point = QueryPoint::new()
        .with_quantity("T", absolute_temp_spec(), 340.0)
        .unwrap();
    let selection = MaterialPropertySelection::SingleClaimOnly;
    let viscosity = ScalarPropertyRequirement::try_new(
        asked,
        DYNAMIC_VISCOSITY_DIMS,
        ScalarAdmissibility::StrictlyPositive,
    )
    .unwrap();
    let block = ComponentParameterBlock::from_material_card(
        "film",
        &card,
        &point,
        &[viscosity],
        selection.clone(),
    )
    .unwrap();
    let found = block
        .parameter(asked)
        .expect("under the name it was asked for");
    assert_eq!(found.value_si, 0.04);
    assert_eq!(found.property, DYNAMIC_VISCOSITY_PROPERTY);
    assert_eq!(block.unstated_properties, [asked]);
    let live = block.prepare_live_axis(&card, asked, "T", &selection);
    assert!(live.is_some(), "the curve can be followed live");
}

#[test]
fn uncertainty_reporting_and_state_identity_bind_card_and_geometry() {
    let stated_card = vft_oil_card(
        "stated",
        UncertaintyModel::RelativeHalfWidth {
            fraction: 0.05,
            confidence: 0.95,
        },
        UncertaintyModel::HalfWidth {
            half_width: 15.0,
            confidence: 0.95,
        },
        UncertaintyModel::HalfWidth {
            half_width: 1.5,
            confidence: 0.90,
        },
    );
    let unstated_card = vft_oil_card(
        "unstated",
        UncertaintyModel::Unstated,
        UncertaintyModel::HalfWidth {
            half_width: 15.0,
            confidence: 0.95,
        },
        UncertaintyModel::Unstated,
    );
    let ref_point = QueryPoint::new().with("T", 300.0).unwrap();
    let d_stated = CardViscousDamper::from_vft_card(
        "d-stated",
        stated_card,
        &ref_point,
        AREA_M2,
        GAP_M,
        MaterialPropertySelection::SingleClaimOnly,
    )
    .unwrap();
    let d_unstated = CardViscousDamper::from_vft_card(
        "d-unstated",
        unstated_card,
        &ref_point,
        AREA_M2,
        GAP_M,
        MaterialPropertySelection::SingleClaimOnly,
    )
    .unwrap();

    // Stated uncertainty converts to exact SI half-widths and sets has_unstated_uncertainty = false.
    assert!(!d_stated.parameter_block().has_unstated_uncertainty);
    assert!(d_stated.parameter_block().unstated_properties.is_empty());
    let (hw_mu0, conf_mu0) = d_stated
        .parameter_block()
        .uncertainty_half_width_si("vft_mu_0")
        .unwrap();
    close(hw_mu0, 0.05 * VFT_MU0, 1e-15, 0.0);
    assert_eq!(conf_mu0, 0.95);
    assert_eq!(
        d_stated
            .parameter_block()
            .uncertainty_half_width_si("vft_B"),
        Some((15.0, 0.95))
    );

    // Unstated uncertainty is explicitly flagged and named on the parameter block.
    assert!(d_unstated.parameter_block().has_unstated_uncertainty);
    assert_eq!(
        d_unstated.parameter_block().unstated_properties,
        vec!["vft_T_0".to_owned(), "vft_mu_0".to_owned()]
    );
    assert_eq!(
        d_unstated
            .parameter_block()
            .uncertainty_half_width_si("vft_mu_0"),
        None
    );

    // State charter, codec, and identity words distinguish cards and geometries.
    assert!(CardViscousDamper::STATE_CHARTER.is_some());
    let mut encoded = Vec::new();
    assert!(d_stated.encode_state(&(), &mut encoded));
    assert!(encoded.is_empty());
    assert_eq!(d_stated.decode_state(&[]), Some(()));
    assert_eq!(d_stated.decode_state(&[1]), None);

    let mut id_stated = Vec::new();
    let mut id_unstated = Vec::new();
    d_stated.identity_words(&mut id_stated);
    d_unstated.identity_words(&mut id_unstated);
    assert_ne!(id_stated, id_unstated);

    let d_wider = CardViscousDamper::from_vft_card(
        "d-stated",
        Arc::new(d_stated.card().clone()),
        &ref_point,
        AREA_M2 * 2.0,
        GAP_M,
        MaterialPropertySelection::SingleClaimOnly,
    )
    .unwrap();
    let mut id_wider = Vec::new();
    d_wider.identity_words(&mut id_wider);
    assert_ne!(id_stated, id_wider);
}
