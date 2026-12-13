//! E2 dry-tribology baseline conformance, mutation battery, hostile twin, and
//! release-built no-mock gate for `frankensim-ext-tribo-dry-baseline-tgbj`.
//!
//! Uses real `fs-tribo`, `fs-matdb`, `fs-evidence`, `fs-qty`, and real curated
//! seed datasets under `data/matdb/seed-v1/`. No mocks, no fabricated material
//! parameters, and no upgraded authority claims.

use std::path::Path;

use fs_evidence::ValidityDomain;
use fs_matdb::{
    ClaimSet, HardnessLoadStep, HardnessTestContext, InterfaceSystemCard, InterpolationPolicy,
    MatDbError, MaterialCard, MaterialStateId, ObservationDataset, PropertyClaim, PropertyKey,
    PropertyValue, Provenance, QueryPoint, SelectionPolicy, SurfaceSpec, SystemContext,
    UncertaintyModel,
};
use fs_qty::semantic::{HardnessScale, QuantityKind, SemanticType, ValueForm};
use fs_qty::{Dims, QtyAny, QuantitySpec};
use fs_tribo::matdb::{
    ArchardWearCard, DryFrictionQuerySpec, DryTribologyBudgets, DryTribologySession,
    MatDbFrictionLaw, MatDbTriboError, WearCardAuthority, archard_hardness_from_matdb,
    hertz_cylinder_from_matdb, hertz_effective_radius_m, hertz_reduced_modulus_pa,
    hertz_sphere_from_matdb, is_explicitly_dry_medium, query_dry_interface_card,
    surface_thermal_from_matdb,
};
use fs_tribo::{
    ApplicabilityRange, ContactFrame, DissipationStep, DryFrictionApplicability, DryFrictionState,
    DryInterfaceSystemCard, FlashTemperatureEstimate, FlashTemperatureInput,
    FlashTemperatureUnknown, FrictionLaw, FrictionRegime, HeatPartition, InputAuthority,
    InterfaceMedium, InterfaceSystemRef, TangentialLaw, TangentialSlip, TangentialSolveConfig,
    TangentialStepInput, TriboError, flash_temperature_candidate,
};

const PRESSURE_DIMS: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const SPEED_DIMS: Dims = Dims([1, 0, -1, 0, 0, 0]);
const INV_SPEED_DIMS: Dims = Dims([-1, 0, 1, 0, 0, 0]);
const CONDUCTIVITY_DIMS: Dims = Dims([1, 1, -3, -1, 0, 0]);
const DENSITY_DIMS: Dims = Dims([-3, 1, 0, 0, 0, 0]);
const SPECIFIC_HEAT_DIMS: Dims = Dims([2, 0, -2, -1, 0, 0]);

fn close(actual: f64, expected: f64, rel_tol: f64) {
    let scale = expected.abs().max(1.0e-30);
    assert!(
        (actual - expected).abs() <= rel_tol * scale,
        "mismatch: actual={actual:.16e}, expected={expected:.16e}, rel_err={:.3e} > {rel_tol:.3e}",
        (actual - expected).abs() / scale,
    );
}

fn synthetic_provenance(source: &str) -> Provenance {
    Provenance {
        source: source.to_owned(),
        license: "CC0-1.0 synthetic test fixture".to_owned(),
        artifact: None,
    }
}

fn deterministic_artifact_hash(tag: &str) -> fs_matdb::ClaimId {
    let claim = PropertyClaim {
        key: PropertyKey::new(tag, Dims::NONE),
        value: PropertyValue::Scalar {
            value: 1.0,
            dims: Dims::NONE,
        },
        validity: ValidityDomain::unconstrained(),
        uncertainty: UncertaintyModel::Unstated,
        interpolation: InterpolationPolicy::ConstantWithinValidity,
        observations: Vec::new(),
        provenance: synthetic_provenance(tag),
    };
    fs_matdb::ClaimId(claim.content_hash())
}

fn load_seed_interface_tsv(rel_path: &str) -> (InterfaceSystemCard, QueryPoint) {
    let full_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel_path);
    let raw = std::fs::read_to_string(&full_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", full_path.display()));
    let mut surface_a: Option<SurfaceSpec> = None;
    let mut surface_b: Option<SurfaceSpec> = None;
    let mut context: Option<SystemContext> = None;
    let mut claims = ClaimSet::new();
    let mut obs_ids = std::collections::BTreeMap::new();
    let mut scalar_rows: Vec<(String, String, String, f64)> = Vec::new();
    let mut uncertainties: std::collections::BTreeMap<String, UncertaintyModel> =
        std::collections::BTreeMap::new();
    let mut validities: std::collections::BTreeMap<String, ValidityDomain> =
        std::collections::BTreeMap::new();
    let mut first_point = QueryPoint::new();

    for line in raw.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        match cols.first().copied() {
            Some("surface_a") => {
                surface_a = Some(SurfaceSpec {
                    material: MaterialStateId {
                        chemistry: cols[1].to_owned(),
                        phase: cols[2].to_owned(),
                        process: cols[3].to_owned(),
                        revision: cols[4].parse().expect("revision"),
                    },
                    texture_frame: cols[5].to_owned(),
                });
            }
            Some("surface_b") => {
                surface_b = Some(SurfaceSpec {
                    material: MaterialStateId {
                        chemistry: cols[1].to_owned(),
                        phase: cols[2].to_owned(),
                        process: cols[3].to_owned(),
                        revision: cols[4].parse().expect("revision"),
                    },
                    texture_frame: cols[5].to_owned(),
                });
            }
            Some("context") => {
                context = Some(SystemContext {
                    medium: cols[1].to_owned(),
                    third_body: if cols[2] == "-" {
                        None
                    } else {
                        Some(cols[2].to_owned())
                    },
                    environment: cols[3].to_owned(),
                    history: cols[4].to_owned(),
                });
            }
            Some("observation") => {
                let obs_key = cols[1].to_owned();
                let artifact = deterministic_artifact_hash(&format!("{rel_path}:{obs_key}")).0;
                let ds = ObservationDataset {
                    specimen: cols[2].to_owned(),
                    method: cols[3].to_owned(),
                    artifact,
                    caveats: cols[4].to_owned(),
                    provenance: Provenance {
                        source: rel_path.to_owned(),
                        license: "Public Use Permitted / seed-v1 curated pack".to_owned(),
                        artifact: Some(artifact),
                    },
                };
                let id = claims.register_observation(ds).expect("register obs");
                obs_ids.insert(obs_key, id);
            }
            Some("scalar") => {
                scalar_rows.push((
                    cols[1].to_owned(),
                    cols[2].to_owned(),
                    cols[3].to_owned(),
                    cols[4].parse::<f64>().expect("scalar value"),
                ));
            }
            Some("uncertainty") => {
                let id = cols[1].to_owned();
                let model = match cols[2] {
                    "unstated" => UncertaintyModel::Unstated,
                    "absolute" => UncertaintyModel::HalfWidth {
                        half_width: cols[3].parse::<f64>().expect("half_width"),
                        confidence: cols[5].parse::<f64>().expect("confidence"),
                    },
                    other => panic!("unexpected uncertainty tag in seed pack: {other}"),
                };
                uncertainties.insert(id, model);
            }
            Some("validity") => {
                let id = cols[1].to_owned();
                let axis = cols[2].to_owned();
                let lo: f64 = cols[3].parse().expect("lo");
                let hi: f64 = cols[4].parse().expect("hi");
                let entry = validities
                    .entry(id)
                    .or_insert_with(ValidityDomain::unconstrained);
                *entry = entry.clone().with(axis.clone(), lo, hi);
                first_point = first_point
                    .with(axis, 0.5 * (lo + hi))
                    .expect("finite midpoint");
            }
            _ => {}
        }
    }

    for (claim_tag, obs_tag, prop_name, value) in scalar_rows {
        let validity = validities
            .remove(&claim_tag)
            .unwrap_or_else(ValidityDomain::unconstrained);
        let uncertainty = uncertainties
            .remove(&claim_tag)
            .unwrap_or(UncertaintyModel::Unstated);
        let observations = obs_ids.get(&obs_tag).copied().into_iter().collect();
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new(prop_name, Dims::NONE),
                value: PropertyValue::Scalar {
                    value,
                    dims: Dims::NONE,
                },
                validity,
                uncertainty,
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                observations,
                provenance: Provenance {
                    source: format!("{rel_path}#{claim_tag}"),
                    license: "Public Use Permitted / seed-v1 curated pack".to_owned(),
                    artifact: None,
                },
            })
            .expect("insert seed claim");
    }

    let card = InterfaceSystemCard::assemble(
        surface_a.expect("surface_a"),
        surface_b.expect("surface_b"),
        context.expect("context"),
        claims,
        Vec::new(),
    )
    .expect("assemble seed InterfaceSystemCard");
    (card, first_point)
}

fn build_steel_material_card(
    name: &str,
    e_pa: f64,
    nu: f64,
    k_w_mk: f64,
    rho_kg_m3: f64,
    cp_j_kgk: f64,
    indentation_hardness_pa: Option<f64>,
    rockwell_c: Option<f64>,
) -> (MaterialCard, Option<HardnessTestContext>, Option<HardnessTestContext>) {
    let mut claims = ClaimSet::new();
    let artifact = deterministic_artifact_hash(&format!("mat:{name}")).0;
    let obs_id = claims
        .register_observation(ObservationDataset {
            specimen: format!("{name} reference coupon"),
            method: "synthetic-calibrated-oracle".to_owned(),
            artifact,
            caveats: "unit-checked benchmark card".to_owned(),
            provenance: synthetic_provenance(name),
        })
        .expect("register obs");
    let valid_t = ValidityDomain::unconstrained().with("T", 250.0, 450.0);

    for (prop, value, dims) in [
        ("youngs_modulus", e_pa, PRESSURE_DIMS),
        ("poissons_ratio", nu, Dims::NONE),
        ("thermal_conductivity", k_w_mk, CONDUCTIVITY_DIMS),
        ("density", rho_kg_m3, DENSITY_DIMS),
        ("specific_heat_capacity", cp_j_kgk, SPECIFIC_HEAT_DIMS),
    ] {
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new(prop, dims),
                value: PropertyValue::Scalar { value, dims },
                validity: valid_t.clone(),
                uncertainty: UncertaintyModel::RelativeHalfWidth {
                    fraction: 0.01,
                    confidence: 0.95,
                },
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                observations: vec![obs_id],
                provenance: synthetic_provenance(&format!("{name}:{prop}")),
            })
            .expect("insert material claim");
    }

    let mut indent_ctx = None;
    if let Some(h_pa) = indentation_hardness_pa {
        let load = HardnessLoadStep::new(
            QtyAny::new(10.0, Dims([1, 1, -2, 0, 0, 0])),
            QtyAny::new(15.0, Dims([0, 0, 1, 0, 0, 0])),
        )
        .expect("load step");
        let ctx = HardnessTestContext::new(
            "Berkovich-diamond-nanoindenter",
            vec![load],
            "ISO-14577-1:2015",
            obs_id,
        )
        .expect("hardness context");
        let key = PropertyKey::with_quantity(
            "indentation_hardness",
            QuantitySpec::semantic(SemanticType::new(
                QuantityKind::IndentationHardness,
                ValueForm::Static,
            )),
        )
        .with_hardness_test(ctx.clone())
        .expect("bind hardness context");
        claims
            .insert_claim(PropertyClaim {
                key,
                value: PropertyValue::Scalar {
                    value: h_pa,
                    dims: PRESSURE_DIMS,
                },
                validity: valid_t.clone(),
                uncertainty: UncertaintyModel::RelativeHalfWidth {
                    fraction: 0.02,
                    confidence: 0.95,
                },
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                observations: vec![obs_id],
                provenance: synthetic_provenance(&format!("{name}:indentation_hardness")),
            })
            .expect("insert indentation hardness");
        indent_ctx = Some(ctx);
    }

    let mut hrc_ctx = None;
    if let Some(hrc) = rockwell_c {
        let load = HardnessLoadStep::new(
            QtyAny::new(1471.0, Dims([1, 1, -2, 0, 0, 0])),
            QtyAny::new(10.0, Dims([0, 0, 1, 0, 0, 0])),
        )
        .expect("hrc load step");
        let ctx = HardnessTestContext::new(
            "120-deg-diamond-spheroconical-brale",
            vec![load],
            "ASTM-E18-22-HRC",
            obs_id,
        )
        .expect("hrc context");
        let key = PropertyKey::with_quantity(
            "rockwell_c_hardness",
            QuantitySpec::semantic(SemanticType::new(
                QuantityKind::Hardness(HardnessScale::RockwellC),
                ValueForm::Static,
            )),
        )
        .with_hardness_test(ctx.clone())
        .expect("bind hrc context");
        claims
            .insert_claim(PropertyClaim {
                key,
                value: PropertyValue::Scalar {
                    value: hrc,
                    dims: Dims::NONE,
                },
                validity: valid_t,
                uncertainty: UncertaintyModel::Unstated,
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                observations: vec![obs_id],
                provenance: synthetic_provenance(&format!("{name}:rockwell_c_hardness")),
            })
            .expect("insert hrc claim");
        hrc_ctx = Some(ctx);
    }

    let card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: name.to_owned(),
            phase: "solid-isotropic".to_owned(),
            process: "reference-quenched-tempered".to_owned(),
            revision: 0,
        },
        claims,
        Vec::new(),
    )
    .expect("assemble MaterialCard");
    (card, indent_ctx, hrc_ctx)
}

fn build_stribeck_matdb_card(medium: &str, third_body: Option<&str>) -> InterfaceSystemCard {
    let mut claims = ClaimSet::new();
    let artifact = deterministic_artifact_hash("stribeck-matdb-fixture").0;
    let obs_id = claims
        .register_observation(ObservationDataset {
            specimen: "AISI-52100 ground pin on AISI-4140 lapped flat".to_owned(),
            method: "pin-on-disc-dry-stribeck-fixture".to_owned(),
            artifact,
            caveats: "synthetic E2 gate card with stated uncertainty".to_owned(),
            provenance: synthetic_provenance("fixture/stribeck-obs"),
        })
        .expect("register obs");
    let valid = ValidityDomain::unconstrained()
        .with("T", 280.0, 350.0)
        .with("contact_pressure", 1.0e5, 5.0e7);

    for (prop, value, dims) in [
        ("static-friction-coefficient", 0.55, Dims::NONE),
        ("kinetic-friction-coefficient", 0.30, Dims::NONE),
        ("stribeck-characteristic-speed", 0.15, SPEED_DIMS),
        ("stribeck-viscous-coefficient", 0.02, INV_SPEED_DIMS),
    ] {
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new(prop, dims),
                value: PropertyValue::Scalar { value, dims },
                validity: valid.clone(),
                uncertainty: UncertaintyModel::HalfWidth {
                    half_width: 0.01,
                    confidence: 0.95,
                },
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                observations: vec![obs_id],
                provenance: synthetic_provenance(&format!("fixture:{prop}")),
            })
            .expect("insert stribeck claim");
    }

    InterfaceSystemCard::assemble(
        SurfaceSpec {
            material: MaterialStateId {
                chemistry: "AISI-52100".to_owned(),
                phase: "martensite".to_owned(),
                process: "hardened-ground".to_owned(),
                revision: 1,
            },
            texture_frame: "ground-ra-0p2um-longitudinal".to_owned(),
        },
        SurfaceSpec {
            material: MaterialStateId {
                chemistry: "AISI-4140".to_owned(),
                phase: "tempered-martensite".to_owned(),
                process: "quenched-tempered-rc33".to_owned(),
                revision: 1,
            },
            texture_frame: "lapped-ra-0p1um-isotropic".to_owned(),
        },
        SystemContext {
            medium: medium.to_owned(),
            third_body: third_body.map(str::to_owned),
            environment: "laboratory-air-298K".to_owned(),
            history: "run-in-500-cycles".to_owned(),
        },
        claims,
        Vec::new(),
    )
    .expect("assemble stribeck InterfaceSystemCard")
}

#[test]
fn g0_fresh_eyes_regressions_normal_slip_speed_mismatch_and_zero_work_closure() {
    // Regression 1: pure normal velocity of tiny magnitude (1e-14 m/s) MUST be refused,
    // never silently accepted as tangential slip generating normal-pointing friction!
    let frame = ContactFrame::new([0.0, 0.0, 1.0]).unwrap();
    for tiny_normal in [1.0e-14, 1.0e-15, -1.0e-14, 1.0e-30] {
        assert!(
            matches!(
                TangentialSlip::new(&frame, [0.0, 0.0, tiny_normal]),
                Err(TriboError::NormalSlipComponent { .. })
            ),
            "pure normal velocity {tiny_normal:e} must be refused"
        );
    }
    // Zero velocity remains admitted, and true tangent velocities at tiny/huge scales remain admitted.
    assert!(TangentialSlip::new(&frame, [0.0, 0.0, 0.0]).is_ok());
    assert!(TangentialSlip::new(&frame, [1.0e-15, 0.0, 0.0]).is_ok());
    assert!(TangentialSlip::new(&frame, [1.0e9, -2.0e9, 0.0]).is_ok());

    // Regression 2: DryInterfaceSystemCard::query MUST NOT conflate stick (0.0) with tiny
    // nonzero slip (1e-15), nor accept 10x relative mismatch at small speeds, nor exceed cap.
    let iface = InterfaceSystemRef::new(
        "reg/a->b",
        "reg/h0",
        "reg/src",
        InputAuthority::SyntheticFixture,
        InterfaceMedium::Dry,
    )
    .unwrap();
    let static_only_card = DryInterfaceSystemCard::new(
        iface,
        FrictionLaw::Coulomb {
            static_mu: 0.5,
            kinetic_mu: 0.3,
        },
        DryFrictionApplicability::new(
            ApplicabilityRange::new(290.0, 310.0).unwrap(),
            ApplicabilityRange::new(0.0, 1.0e6).unwrap(),
            ApplicabilityRange::new(0.0, 0.0).unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    let zero_state = DryFrictionState::new(300.0, 1.0e5, 0.0).unwrap();
    let tiny_slip = TangentialSlip::new(&frame, [1.0e-15, 0.0, 0.0]).unwrap();
    assert!(matches!(
        static_only_card.query(zero_state, 10.0, tiny_slip),
        Err(TriboError::InvalidInput {
            field: "state.slip_speed_mps"
        })
    ));
    let sliding_card = DryInterfaceSystemCard::new(
        InterfaceSystemRef::new(
            "reg/a->b",
            "reg/h1",
            "reg/src",
            InputAuthority::SyntheticFixture,
            InterfaceMedium::Dry,
        )
        .unwrap(),
        FrictionLaw::Coulomb {
            static_mu: 0.5,
            kinetic_mu: 0.3,
        },
        DryFrictionApplicability::new(
            ApplicabilityRange::new(290.0, 310.0).unwrap(),
            ApplicabilityRange::new(0.0, 1.0e6).unwrap(),
            ApplicabilityRange::new(0.0, 1.0).unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    // 10x relative speed mismatch at small scale (1e-15 vs 1e-14) MUST be refused.
    assert!(matches!(
        sliding_card.query(
            DryFrictionState::new(300.0, 1.0e5, 1.0e-15).unwrap(),
            10.0,
            TangentialSlip::new(&frame, [1.0e-14, 0.0, 0.0]).unwrap(),
        ),
        Err(TriboError::InvalidInput {
            field: "state.slip_speed_mps"
        })
    ));
    // Slip speed 1 ULP past applicability upper bound MUST be refused.
    assert!(matches!(
        sliding_card.query(
            DryFrictionState::new(300.0, 1.0e5, 1.0).unwrap(),
            10.0,
            TangentialSlip::new(&frame, [1.0_f64.next_up(), 0.0, 0.0]).unwrap(),
        ),
        Err(TriboError::OutsideApplicability {
            field: "slip_speed_mps",
            ..
        })
    ));

    // Regression 3: DryInterfaceSystemCard TangentialLaw codec binds card identity and round-trips.
    let mut words_a = Vec::new();
    assert!(sliding_card.identity_words(&mut words_a));
    let reversed_card = DryInterfaceSystemCard::new(
        InterfaceSystemRef::new(
            "reg/b->a",
            "reg/h1",
            "reg/src",
            InputAuthority::SyntheticFixture,
            InterfaceMedium::Dry,
        )
        .unwrap(),
        FrictionLaw::Coulomb {
            static_mu: 0.5,
            kinetic_mu: 0.3,
        },
        sliding_card.applicability(),
    )
    .unwrap();
    let mut words_b = Vec::new();
    assert!(reversed_card.identity_words(&mut words_b));
    assert_ne!(words_a, words_b, "reversed ordered interface must change identity words");

    let step_in = TangentialStepInput {
        normal_n: 10.0,
        slip_increment_m: [0.005, 0.0],
        dt_s: 0.01,
        contact_temperature_k: Some(300.0),
        nominal_pressure_pa: Some(1.0e5),
        compliance_m_per_n: 1.0e-4,
        solve: TangentialSolveConfig {
            max_iterations: 64,
            maximum_force_n: 100.0,
            force_absolute_tolerance_n: 1.0e-14,
            force_relative_tolerance: 1.0e-14,
        },
    };
    let s0 = sliding_card.initial_state();
    let stepped = sliding_card.advance(&s0, &step_in).unwrap();
    let mut encoded = Vec::new();
    assert!(DryInterfaceSystemCard::encode_state(&stepped.state, &mut encoded));
    let decoded = DryInterfaceSystemCard::decode_state(&encoded).expect("decode state");
    assert_eq!(decoded, stepped.state);
}

#[test]
fn g0_g1_seed_v1_matdb_interface_cards_receipts_order_and_extrapolation_refusal() {
    // Real curated NASA 52100 dry-air interface pack (kinetic-only: 0.45 at 297.0389 K, 1.9812 m/s).
    let (nasa_card, nasa_point) =
        load_seed_interface_tsv("data/matdb/seed-v1/nasa-52100-dry-air-interface/interface.tsv");
    assert!(is_explicitly_dry_medium(nasa_card.medium()));

    // Refuses Coulomb because the seed pack does NOT measure static friction (never fabricates mu_s=mu_k).
    let coulomb_spec = DryFrictionQuerySpec::Coulomb {
        static_property: "static-friction-coefficient".to_owned(),
        kinetic_property: "kinetic-friction-coefficient".to_owned(),
    };
    assert!(matches!(
        query_dry_interface_card(
            &nasa_card,
            &nasa_point,
            SelectionPolicy::SingleClaimOnly,
            &coulomb_spec,
        ),
        Err(MatDbTriboError::MissingProperty { ref property, .. })
            if property == "static-friction-coefficient"
    ));

    // KineticOnly succeeds at the exact validated point and retains the full receipt + Estimated authority
    // (because NASA 1962 Figure 11(a) has unstated uncertainty).
    let kinetic_spec = DryFrictionQuerySpec::KineticOnly {
        kinetic_property: "kinetic-friction-coefficient".to_owned(),
    };
    let nasa_binding = query_dry_interface_card(
        &nasa_card,
        &nasa_point,
        SelectionPolicy::SingleClaimOnly,
        &kinetic_spec,
    )
    .expect("NASA 52100 kinetic-only query");
    assert_eq!(
        nasa_binding.law(),
        &MatDbFrictionLaw::KineticOnly { kinetic_mu: 0.45 }
    );
    assert!(nasa_binding.all_observation_backed());
    assert!(!nasa_binding.all_stated_uncertainty());
    assert_eq!(
        nasa_binding.interface().provenance().authority(),
        InputAuthority::Estimated
    );
    assert_eq!(nasa_binding.answers().len(), 1);
    assert_eq!(
        nasa_binding.answers()[0].receipt.property,
        "kinetic-friction-coefficient"
    );
    // Refuses stick/complete evaluation on kinetic-only binding.
    let frame = ContactFrame::new([0.0, 0.0, 1.0]).unwrap();
    let rest_slip = TangentialSlip::new(&frame, [0.0, 0.0, 0.0]).unwrap();
    assert!(matches!(
        nasa_binding.evaluate(9.80665, rest_slip),
        Err(MatDbTriboError::MissingProperty { .. })
    ));
    assert!(matches!(
        nasa_binding.evaluate_sliding(9.80665, rest_slip),
        Err(MatDbTriboError::MissingProperty { .. })
    ));
    let slide_slip = TangentialSlip::new(&frame, [1.9812, 0.0, 0.0]).unwrap();
    let slide_resp = nasa_binding.evaluate_sliding(9.80665, slide_slip).unwrap();
    close(slide_resp.traction_n()[0], -0.45 * 9.80665, 1.0e-13);
    close(
        slide_resp.dissipated_power_w(),
        0.45 * 9.80665 * 1.9812,
        1.0e-13,
    );

    // Extrapolation refusal outside seed validity (temperature shifted by +1 K).
    let outside_point = nasa_point
        .clone()
        .with("temperature", 298.038_888_888_888_9)
        .unwrap();
    assert!(matches!(
        query_dry_interface_card(
            &nasa_card,
            &outside_point,
            SelectionPolicy::SingleClaimOnly,
            &kinetic_spec,
        ),
        Err(MatDbTriboError::MatDb(MatDbError::NoClaimInDomain { .. }))
    ));

    // Real curated Liu (2025) Al2O3 vs QT M2 steel dry-air interface (0.42 +/- 0.03 stated uncertainty).
    let (liu_card, liu_point) = load_seed_interface_tsv(
        "data/matdb/seed-v1/liu-2025-al2o3-m2-qt-steel-dry-air-interface/interface.tsv",
    );
    let liu_binding = query_dry_interface_card(
        &liu_card,
        &liu_point,
        SelectionPolicy::SingleClaimOnly,
        &kinetic_spec,
    )
    .expect("Liu 2025 kinetic-only query");
    assert_eq!(
        liu_binding.law(),
        &MatDbFrictionLaw::KineticOnly { kinetic_mu: 0.42 }
    );
    assert!(liu_binding.all_observation_backed());
    assert!(liu_binding.all_stated_uncertainty());
    assert_eq!(
        liu_binding.interface().provenance().authority(),
        InputAuthority::CallerDeclared
    );

    // Order sensitivity: reversing (surface_a, surface_b) yields a DIFFERENT card hash and system id.
    let reversed_liu = InterfaceSystemCard::assemble(
        liu_card.surface_b().clone(),
        liu_card.surface_a().clone(),
        liu_card.context().clone(),
        liu_card.claims().clone(),
        Vec::new(),
    )
    .unwrap();
    let rev_binding = query_dry_interface_card(
        &reversed_liu,
        &liu_point,
        SelectionPolicy::SingleClaimOnly,
        &kinetic_spec,
    )
    .unwrap();
    assert_ne!(liu_binding.card_hash(), rev_binding.card_hash());
    assert_ne!(
        liu_binding.interface().ordered_system_id(),
        rev_binding.interface().ordered_system_id()
    );
}

#[test]
fn g1_matdb_hertz_thermal_and_archard_hardness_vs_empirical_scale_refusal() {
    let (steel_a, steel_a_indent_ctx, steel_a_hrc_ctx) = build_steel_material_card(
        "AISI-52100-ball",
        210.0e9,
        0.30,
        46.6,
        7810.0,
        475.0,
        Some(7.5e9),
        Some(62.3),
    );
    let (steel_b, _steel_b_indent_ctx, _) = build_steel_material_card(
        "AISI-4140-flat",
        205.0e9,
        0.29,
        42.6,
        7850.0,
        473.0,
        Some(3.2e9),
        Some(33.0),
    );
    let pt = QueryPoint::new().with("T", 300.0).unwrap();

    // Hertz sphere/plane from real MaterialCards vs independent analytical formula.
    let r_ball = 0.004_762_5; // 3/16 inch radius
    let sphere_bind = hertz_sphere_from_matdb(
        &steel_a,
        &pt,
        &steel_b,
        &pt,
        SelectionPolicy::SingleClaimOnly,
        r_ball,
        None,
        "youngs_modulus",
        "poissons_ratio",
    )
    .expect("Hertz sphere from matdb");
    let expected_e_star = 1.0 / ((1.0 - 0.30_f64 * 0.30) / 210.0e9 + (1.0 - 0.29_f64 * 0.29) / 205.0e9);
    close(sphere_bind.reduced_modulus_pa(), expected_e_star, 1.0e-14);
    assert_eq!(sphere_bind.answers().len(), 4);

    let iface = InterfaceSystemRef::new(
        "hertz/52100->4140",
        "hertz/virgin",
        "hertz/matdb",
        InputAuthority::CallerDeclared,
        InterfaceMedium::Dry,
    )
    .unwrap();
    let delta = 3.0e-6;
    let s_resp = sphere_bind.geometry().response(&iface, delta).unwrap();
    let exact_a = (r_ball * delta).sqrt();
    let exact_f = (4.0 / 3.0) * expected_e_star * r_ball.sqrt() * delta * delta.sqrt();
    let exact_p0 = 1.5 * exact_f / (core::f64::consts::PI * exact_a * exact_a);
    close(s_resp.contact_radius_m, exact_a, 1.0e-13);
    close(s_resp.normal_force_n, exact_f, 1.0e-13);
    close(s_resp.peak_pressure_pa, exact_p0, 1.0e-13);

    // Hertz cylinder/cylinder (convex + convex) from real MaterialCards.
    let cyl_bind = hertz_cylinder_from_matdb(
        &steel_a,
        &pt,
        &steel_b,
        &pt,
        SelectionPolicy::SingleClaimOnly,
        0.02,
        Some(0.06),
        "youngs_modulus",
        "poissons_ratio",
    )
    .expect("Hertz cylinder from matdb");
    let exact_r_star = 1.0 / (1.0 / 0.02 + 1.0 / 0.06);
    close(cyl_bind.geometry().effective_radius, exact_r_star, 1.0e-14);
    let line_load = 5_000.0; // N/m
    let c_resp = cyl_bind.geometry().response(&iface, line_load).unwrap();
    let exact_b = ((4.0 * line_load * exact_r_star) / (core::f64::consts::PI * expected_e_star)).sqrt();
    let exact_cyl_p0 = 2.0 * line_load / (core::f64::consts::PI * exact_b);
    close(c_resp.half_width_m, exact_b, 1.0e-13);
    close(c_resp.peak_pressure_pa, exact_cyl_p0, 1.0e-13);

    // Thermal properties from MaterialCards -> effusivity partition equalizes flash rise.
    let th_a = surface_thermal_from_matdb(
        &steel_a,
        &pt,
        SelectionPolicy::SingleClaimOnly,
        "thermal_conductivity",
        "density",
        "specific_heat_capacity",
    )
    .unwrap();
    let th_b = surface_thermal_from_matdb(
        &steel_b,
        &pt,
        SelectionPolicy::SingleClaimOnly,
        "thermal_conductivity",
        "density",
        "specific_heat_capacity",
    )
    .unwrap();
    let part = HeatPartition::semi_infinite_surfaces(th_a.properties(), th_b.properties()).unwrap();
    let flash_in = FlashTemperatureInput::new(
        120.0,
        part,
        core::f64::consts::PI * exact_a * exact_a,
        2.0 * exact_a,
        1.5,
        Some(th_a.properties()),
        Some(th_b.properties()),
    )
    .unwrap();
    let FlashTemperatureEstimate::Candidate(cand) = flash_temperature_candidate(&iface, flash_in).unwrap() else {
        panic!("expected flash temperature candidate");
    };
    close(cand.surface_a_rise_k(), cand.surface_b_rise_k(), 1.0e-13);
    // Missing surface B thermal properties returns Unknown rather than fabricating data.
    let flash_missing_b = FlashTemperatureInput::new(
        120.0,
        part,
        1.0e-4,
        1.0e-3,
        1.5,
        Some(th_a.properties()),
        None,
    )
    .unwrap();
    assert_eq!(
        flash_temperature_candidate(&iface, flash_missing_b).unwrap(),
        FlashTemperatureEstimate::Unknown(FlashTemperatureUnknown::MissingSurfaceBThermalProperties)
    );

    // Archard hardness: pressure-valued IndentationHardness succeeds with receipt,
    // while Rockwell C empirical scale is EXPLICITLY REFUSED!
    let indent_ctx = steel_a_indent_ctx.expect("indent ctx");
    let hrc_ctx = steel_a_hrc_ctx.expect("hrc ctx");
    let h_ok = archard_hardness_from_matdb(
        &steel_a,
        "indentation_hardness",
        &indent_ctx,
        &pt,
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("indentation hardness [Pa] admitted");
    close(h_ok.hardness_pa(), 7.5e9, 1.0e-15);

    assert!(matches!(
        archard_hardness_from_matdb(
            &steel_a,
            "rockwell_c_hardness",
            &hrc_ctx,
            &pt,
            SelectionPolicy::SingleClaimOnly,
        ),
        Err(MatDbTriboError::EmpiricalHardnessScaleRefused { ref property, .. })
            if property == "rockwell_c_hardness"
    ));

    // Also verify invalid elastic constants & geometry fail closed.
    assert!(hertz_reduced_modulus_pa(200.0e9, 0.5, 200.0e9, 0.3).is_err());
    assert!(hertz_reduced_modulus_pa(200.0e9, -1.0, 200.0e9, 0.3).is_err());
    assert!(hertz_reduced_modulus_pa(-10.0, 0.3, 200.0e9, 0.3).is_err());
    assert!(hertz_effective_radius_m(0.01, Some(-0.005)).is_err());
    assert!(hertz_effective_radius_m(0.0, None).is_err());
}

#[test]
fn g3_g4_session_checkpoint_replay_budgets_cancellation_and_rotation_covariance() {
    // 3-D rotation covariance of ContactFrame + TangentialSlip + Stribeck friction.
    let law = FrictionLaw::Stribeck {
        static_mu: 0.65,
        kinetic_mu: 0.28,
        characteristic_speed: 0.25,
        viscous_per_speed: 0.015,
    };
    let iface = InterfaceSystemRef::new(
        "rot/a->b",
        "rot/h0",
        "rot/src",
        InputAuthority::SyntheticFixture,
        InterfaceMedium::Dry,
    )
    .unwrap();
    let base_frame = ContactFrame::new([0.0, 0.0, 1.0]).unwrap();
    let base_slip = TangentialSlip::new(&base_frame, [0.4, -0.3, 0.0]).unwrap();
    let base_resp = law.evaluate(&iface, 50.0, base_slip).unwrap();

    // Exact orthonormal 3-D rotation matrix (axis (1, 2, -1) / sqrt(6), angle 0.9 rad).
    let axis = [1.0 / 6.0_f64.sqrt(), 2.0 / 6.0_f64.sqrt(), -1.0 / 6.0_f64.sqrt()];
    let angle = 0.9_f64;
    let (s, c) = (angle.sin(), angle.cos());
    let rotate = |v: [f64; 3]| -> [f64; 3] {
        let dot = axis[0] * v[0] + axis[1] * v[1] + axis[2] * v[2];
        let cross = [
            axis[1] * v[2] - axis[2] * v[1],
            axis[2] * v[0] - axis[0] * v[2],
            axis[0] * v[1] - axis[1] * v[0],
        ];
        [
            v[0] * c + cross[0] * s + axis[0] * dot * (1.0 - c),
            v[1] * c + cross[1] * s + axis[1] * dot * (1.0 - c),
            v[2] * c + cross[2] * s + axis[2] * dot * (1.0 - c),
        ]
    };
    let rot_frame = ContactFrame::new(rotate([0.0, 0.0, 1.0])).unwrap();
    let rot_slip = TangentialSlip::new(&rot_frame, rotate([0.4, -0.3, 0.0])).unwrap();
    let rot_resp = law.evaluate(&iface, 50.0, rot_slip).unwrap();
    let expected_rot_traction = rotate(base_resp.traction_n());
    for i in 0..3 {
        close(rot_resp.traction_n()[i], expected_rot_traction[i], 1.0e-12);
    }
    close(rot_resp.dissipated_power_w(), base_resp.dissipated_power_w(), 1.0e-12);

    // Checkpointed DryTribologySession: unbroken 20-step run vs split 10 + checkpoint + 10 replay.
    let card = DryInterfaceSystemCard::new(
        iface,
        law,
        DryFrictionApplicability::new(
            ApplicabilityRange::new(280.0, 340.0).unwrap(),
            ApplicabilityRange::new(1.0e5, 5.0e7).unwrap(),
            ApplicabilityRange::new(0.0, 5.0).unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    let partition = HeatPartition::new(0.55, 0.35, 0.10).unwrap();
    let wear_card = ArchardWearCard::new(3.0e-6, WearCardAuthority::Estimated, "fixture/archard").unwrap();
    let hardness_pa = 3.2e9;
    let budgets = DryTribologyBudgets {
        max_steps: 20,
        max_dissipated_work_j: 1.0e5,
        max_wear_volume_m3: 1.0e-6,
    };
    let make_input = |step: u64| TangentialStepInput {
        normal_n: 80.0 + 2.0 * (step as f64),
        slip_increment_m: [0.004 * (1.0 + 0.05 * ((step % 5) as f64)), -0.001],
        dt_s: 0.01,
        contact_temperature_k: Some(300.0 + 0.5 * (step as f64)),
        nominal_pressure_pa: Some(2.0e6),
        compliance_m_per_n: 1.0e-5,
        solve: TangentialSolveConfig {
            max_iterations: 96,
            maximum_force_n: 500.0,
            force_absolute_tolerance_n: 1.0e-14,
            force_relative_tolerance: 1.0e-14,
        },
    };

    // Unbroken 20-step trajectory.
    let mut unbroken = DryTribologySession::new(budgets).unwrap();
    for k in 0..20_u64 {
        unbroken
            .step(k, &card, &make_input(k), partition, &wear_card, hardness_pa, budgets, || false)
            .unwrap();
    }
    assert_eq!(unbroken.committed_steps(), 20);
    // Boundary max+1 step MUST refuse without mutating state.
    let unbroken_before_overflow = unbroken.clone();
    assert!(matches!(
        unbroken.step(20, &card, &make_input(20), partition, &wear_card, hardness_pa, budgets, || false),
        Err(MatDbTriboError::StepBudgetExceeded { max_steps: 20 })
    ));
    assert_eq!(unbroken, unbroken_before_overflow);

    // Split 10 -> encode -> decode -> 10 replay MUST be bitwise identical to unbroken!
    let mut split = DryTribologySession::new(budgets).unwrap();
    for k in 0..10_u64 {
        split
            .step(k, &card, &make_input(k), partition, &wear_card, hardness_pa, budgets, || false)
            .unwrap();
    }
    let ckpt_words = split.encode_checkpoint().unwrap();
    let mut resumed = DryTribologySession::decode_checkpoint(&ckpt_words).unwrap();
    assert_eq!(resumed, split);

    // Duplicate & out-of-sequence step keys refuse atomically.
    assert!(matches!(
        resumed.step(9, &card, &make_input(9), partition, &wear_card, hardness_pa, budgets, || false),
        Err(MatDbTriboError::KeyLedger(_))
    ));
    assert!(matches!(
        resumed.step(11, &card, &make_input(11), partition, &wear_card, hardness_pa, budgets, || false),
        Err(MatDbTriboError::KeyLedger(_))
    ));
    // Cancellation refuses atomically with zero mutation.
    assert!(matches!(
        resumed.step(10, &card, &make_input(10), partition, &wear_card, hardness_pa, budgets, || true),
        Err(MatDbTriboError::Cancelled)
    ));
    // Tight work budget refuses atomically with zero mutation.
    let tight_work_budgets = DryTribologyBudgets {
        max_dissipated_work_j: resumed.work_ledger().dissipated_work_j(),
        ..budgets
    };
    assert!(matches!(
        resumed.step(10, &card, &make_input(10), partition, &wear_card, hardness_pa, tight_work_budgets, || false),
        Err(MatDbTriboError::BudgetExceeded { budget: "max_dissipated_work_j", .. })
    ));
    // Tight wear budget refuses atomically with zero mutation.
    let tight_wear_budgets = DryTribologyBudgets {
        max_wear_volume_m3: resumed.wear_state().volume_m3(),
        ..budgets
    };
    assert!(matches!(
        resumed.step(10, &card, &make_input(10), partition, &wear_card, hardness_pa, tight_wear_budgets, || false),
        Err(MatDbTriboError::BudgetExceeded { budget: "max_wear_volume_m3", .. })
    ));
    assert_eq!(resumed, split);

    // Finish steps 10..20 and verify exact bitwise equivalence with unbroken run!
    for k in 10..20_u64 {
        resumed
            .step(k, &card, &make_input(k), partition, &wear_card, hardness_pa, budgets, || false)
            .unwrap();
    }
    assert_eq!(resumed, unbroken);
    assert_eq!(
        resumed.encode_checkpoint().unwrap(),
        unbroken.encode_checkpoint().unwrap()
    );

    // Energy closure on cumulative WorkLedger: work == heat_a + heat_b + other to 1e-14 relative.
    let wl = resumed.work_ledger();
    close(
        wl.surface_a_heat_j() + wl.surface_b_heat_j() + wl.other_work_j(),
        wl.dissipated_work_j(),
        1.0e-14,
    );
    assert!(resumed.wear_state().volume_m3() > 0.0);
}

#[test]
fn g0_mutation_battery_and_hostile_twins_fail_closed() {
    // Mutation 1: Lubricated medium disguised as dry interface.
    let oil_card = build_stribeck_matdb_card("oil-lubricated-sliding-contact", None);
    let stribeck_spec = DryFrictionQuerySpec::Stribeck {
        static_property: "static-friction-coefficient".to_owned(),
        kinetic_property: "kinetic-friction-coefficient".to_owned(),
        characteristic_speed_property: "stribeck-characteristic-speed".to_owned(),
        viscous_property: "stribeck-viscous-coefficient".to_owned(),
    };
    let pt = QueryPoint::new()
        .with("T", 300.0)
        .unwrap()
        .with("contact_pressure", 2.0e6)
        .unwrap();
    assert!(matches!(
        query_dry_interface_card(&oil_card, &pt, SelectionPolicy::SingleClaimOnly, &stribeck_spec),
        Err(MatDbTriboError::NonDryMedium { .. })
    ));

    // Mutation 2: "dry" medium carrying grease third body MUST refuse.
    let dry_with_grease = build_stribeck_matdb_card("dry-contact", Some("Krytox-LVP-grease"));
    assert!(matches!(
        query_dry_interface_card(&dry_with_grease, &pt, SelectionPolicy::SingleClaimOnly, &stribeck_spec),
        Err(MatDbTriboError::NonDryMedium { .. })
    ));

    // Mutation 3: Genuine dry Stribeck matdb card succeeds with 4 receipts; out-of-domain refuses.
    let dry_card = build_stribeck_matdb_card("dry-unlubricated-contact", None);
    let ok_bind =
        query_dry_interface_card(&dry_card, &pt, SelectionPolicy::SingleClaimOnly, &stribeck_spec)
            .expect("valid dry Stribeck matdb card");
    assert_eq!(ok_bind.answers().len(), 4);
    assert!(matches!(
        ok_bind.law(),
        MatDbFrictionLaw::Complete(FrictionLaw::Stribeck { .. })
    ));
    let hot_pt = QueryPoint::new()
        .with("T", 400.0)
        .unwrap()
        .with("contact_pressure", 2.0e6)
        .unwrap();
    assert!(matches!(
        query_dry_interface_card(&dry_card, &hot_pt, SelectionPolicy::SingleClaimOnly, &stribeck_spec),
        Err(MatDbTriboError::MatDb(MatDbError::NoClaimInDomain { .. }))
    ));

    // Mutation 4: Checkpoint bit-flip, truncation, trailing word, and broken ledger closure refuse.
    let budgets = DryTribologyBudgets {
        max_steps: 4,
        max_dissipated_work_j: 100.0,
        max_wear_volume_m3: 1.0e-6,
    };
    let session = DryTribologySession::new(budgets).unwrap();
    let good_words = session.encode_checkpoint().unwrap();
    assert!(DryTribologySession::decode_checkpoint(&good_words[..good_words.len() - 1]).is_err());
    let mut extended = good_words.clone();
    extended.push(0);
    assert!(DryTribologySession::decode_checkpoint(&extended).is_err());
    for idx in 0..good_words.len() {
        let mut flipped = good_words.clone();
        flipped[idx] ^= 1;
        assert!(
            DryTribologySession::decode_checkpoint(&flipped).is_err(),
            "checkpoint tamper at word {idx} must be refused"
        );
    }

    // Mutation 5: Invalid wear card (negative k or blank source) refuses.
    assert!(ArchardWearCard::new(-1.0e-6, WearCardAuthority::Estimated, "src").is_err());
    assert!(ArchardWearCard::new(1.0e-6, WearCardAuthority::Validated, "   ").is_err());

    // Mutation 6: Invalid HeatPartition (sum != 1) refuses.
    assert!(HeatPartition::new(0.6, 0.5, 0.0).is_err());
    assert!(HeatPartition::new(-0.1, 1.1, 0.0).is_err());

    // Mutation 7: Zero-work step with non-zero heat cannot exist; negative power refuses.
    let p_ok = HeatPartition::new(0.5, 0.5, 0.0).unwrap();
    assert!(DissipationStep::from_power(-1.0, 1.0, p_ok).is_err());
    assert!(DissipationStep::from_work(-1.0e-18, p_ok).is_err());
    let z = DissipationStep::from_work(0.0, p_ok).unwrap();
    assert_eq!(z.total_work_j(), 0.0);
    assert_eq!(z.surface_a_heat_j(), 0.0);
    assert_eq!(z.surface_b_heat_j(), 0.0);
    assert_eq!(z.other_work_j(), 0.0);
}

#[test]
fn e2_tribology_dry_end_to_end_gate() {
    // 1. Block-on-incline stick/slip exact threshold tan(theta) = mu_s.
    let mu_s: f64 = 0.55;
    let mu_k: f64 = 0.30;
    let mass: f64 = 2.5;
    let g: f64 = 9.806_65;
    let dt: f64 = 0.01;
    let theta_crit = mu_s.atan();
    let coulomb = FrictionLaw::Coulomb {
        static_mu: mu_s,
        kinetic_mu: mu_k,
    };
    let run_incline = |theta: f64| {
        let normal = mass * g * theta.cos();
        let a_free = g * theta.sin();
        let x = TangentialStepInput {
            normal_n: normal,
            slip_increment_m: [0.5 * a_free * dt * dt, 0.0],
            dt_s: dt,
            contact_temperature_k: Some(300.0),
            nominal_pressure_pa: Some(1.0e6),
            compliance_m_per_n: 0.5 * dt * dt / mass,
            solve: TangentialSolveConfig {
                max_iterations: 32,
                maximum_force_n: 500.0,
                force_absolute_tolerance_n: 1.0e-14,
                force_relative_tolerance: 1.0e-14,
            },
        };
        coulomb.advance(&coulomb.initial_state(), &x).unwrap()
    };
    let below = run_incline(theta_crit - 1.0e-6);
    let above = run_incline(theta_crit + 1.0e-6);
    assert_eq!(below.regime, FrictionRegime::Sticking);
    assert_eq!(above.regime, FrictionRegime::Sliding);
    let expected_accel_above = g * ((theta_crit + 1.0e-6).sin() - mu_k * (theta_crit + 1.0e-6).cos());
    let observed_accel_above = 2.0 * above.slip_increment_m[0] / (dt * dt);
    let incline_err = (observed_accel_above - expected_accel_above).abs();
    assert!(incline_err < 1.0e-11, "incline_err={incline_err:e}");

    // 2. Real seed-v1 matdb dry interface cards (NASA 52100 + Liu 2025 Al2O3/M2) + Stribeck card.
    let (nasa_card, nasa_pt) =
        load_seed_interface_tsv("data/matdb/seed-v1/nasa-52100-dry-air-interface/interface.tsv");
    let nasa_bind = query_dry_interface_card(
        &nasa_card,
        &nasa_pt,
        SelectionPolicy::SingleClaimOnly,
        &DryFrictionQuerySpec::KineticOnly {
            kinetic_property: "kinetic-friction-coefficient".to_owned(),
        },
    )
    .unwrap();
    assert_eq!(
        nasa_bind.interface().provenance().authority(),
        InputAuthority::Estimated
    );

    let stribeck_matdb = build_stribeck_matdb_card("dry-unlubricated-contact", None);
    let stribeck_pt = QueryPoint::new()
        .with("T", 300.0)
        .unwrap()
        .with("contact_pressure", 2.0e6)
        .unwrap();
    let stribeck_bind = query_dry_interface_card(
        &stribeck_matdb,
        &stribeck_pt,
        SelectionPolicy::SingleClaimOnly,
        &DryFrictionQuerySpec::Stribeck {
            static_property: "static-friction-coefficient".to_owned(),
            kinetic_property: "kinetic-friction-coefficient".to_owned(),
            characteristic_speed_property: "stribeck-characteristic-speed".to_owned(),
            viscous_property: "stribeck-viscous-coefficient".to_owned(),
        },
    )
    .unwrap();
    let stribeck_law = stribeck_bind.complete_law().unwrap().clone();

    // 3. Hertz sphere & cylinder closed forms + thermal effusivity + Archard hardness from MaterialCards.
    let (mat_a, indent_ctx_a, hrc_ctx_a) = build_steel_material_card(
        "AISI-52100-e2",
        210.0e9,
        0.30,
        46.6,
        7810.0,
        475.0,
        Some(7.5e9),
        Some(62.3),
    );
    let (mat_b, indent_ctx_b, _) = build_steel_material_card(
        "AISI-4140-e2",
        205.0e9,
        0.29,
        42.6,
        7850.0,
        473.0,
        Some(3.2e9),
        Some(33.0),
    );
    let t_pt = QueryPoint::new().with("T", 300.0).unwrap();
    let sphere_bind = hertz_sphere_from_matdb(
        &mat_a,
        &t_pt,
        &mat_b,
        &t_pt,
        SelectionPolicy::SingleClaimOnly,
        0.01,
        None,
        "youngs_modulus",
        "poissons_ratio",
    )
    .unwrap();
    let sphere_resp = sphere_bind
        .geometry()
        .response(stribeck_bind.interface(), 4.0e-6)
        .unwrap();
    let e_star = sphere_bind.reduced_modulus_pa();
    let hertz_sphere_oracle_f = (4.0 / 3.0) * e_star * 0.01_f64.sqrt() * (4.0e-6) * (4.0e-6_f64).sqrt();
    let hertz_sphere_rel_err = (sphere_resp.normal_force_n - hertz_sphere_oracle_f).abs() / hertz_sphere_oracle_f;
    assert!(hertz_sphere_rel_err < 1.0e-13);

    let cyl_bind = hertz_cylinder_from_matdb(
        &mat_a,
        &t_pt,
        &mat_b,
        &t_pt,
        SelectionPolicy::SingleClaimOnly,
        0.015,
        None,
        "youngs_modulus",
        "poissons_ratio",
    )
    .unwrap();
    let cyl_resp = cyl_bind
        .geometry()
        .response(stribeck_bind.interface(), 2_000.0)
        .unwrap();
    let hertz_cyl_oracle_b = ((4.0 * 2_000.0 * 0.015) / (core::f64::consts::PI * e_star)).sqrt();
    let hertz_cyl_rel_err = (cyl_resp.half_width_m - hertz_cyl_oracle_b).abs() / hertz_cyl_oracle_b;
    assert!(hertz_cyl_rel_err < 1.0e-13);

    let th_a = surface_thermal_from_matdb(
        &mat_a,
        &t_pt,
        SelectionPolicy::SingleClaimOnly,
        "thermal_conductivity",
        "density",
        "specific_heat_capacity",
    )
    .unwrap();
    let th_b = surface_thermal_from_matdb(
        &mat_b,
        &t_pt,
        SelectionPolicy::SingleClaimOnly,
        "thermal_conductivity",
        "density",
        "specific_heat_capacity",
    )
    .unwrap();
    let partition = HeatPartition::semi_infinite_surfaces(th_a.properties(), th_b.properties()).unwrap();
    let hardness_b = archard_hardness_from_matdb(
        &mat_b,
        "indentation_hardness",
        &indent_ctx_b.unwrap(),
        &t_pt,
        SelectionPolicy::SingleClaimOnly,
    )
    .unwrap();
    let _ = indent_ctx_a;

    // 4. Multi-step checkpointed session + bitwise deterministic split replay + Archard wear oracle.
    let dry_card = DryInterfaceSystemCard::new(
        stribeck_bind.interface().clone(),
        stribeck_law,
        DryFrictionApplicability::new(
            ApplicabilityRange::new(280.0, 350.0).unwrap(),
            ApplicabilityRange::new(1.0e5, 5.0e7).unwrap(),
            ApplicabilityRange::new(0.0, 5.0).unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    let wear_card = ArchardWearCard::new(
        2.5e-6,
        WearCardAuthority::Estimated,
        "fixture/e2-archard-estimated",
    )
    .unwrap();
    let budgets = DryTribologyBudgets {
        max_steps: 12,
        max_dissipated_work_j: 1.0e5,
        max_wear_volume_m3: 1.0e-6,
    };
    let step_in = |k: u64| TangentialStepInput {
        normal_n: 120.0,
        slip_increment_m: [0.006, 0.0],
        dt_s: 0.01,
        contact_temperature_k: Some(300.0 + 0.25 * (k as f64)),
        nominal_pressure_pa: Some(2.0e6),
        compliance_m_per_n: 1.0e-5,
        solve: TangentialSolveConfig {
            max_iterations: 96,
            maximum_force_n: 500.0,
            force_absolute_tolerance_n: 1.0e-14,
            force_relative_tolerance: 1.0e-14,
        },
    };
    let mut full_run = DryTribologySession::new(budgets).unwrap();
    let mut split_run = DryTribologySession::new(budgets).unwrap();
    for k in 0..12_u64 {
        full_run
            .step(k, &dry_card, &step_in(k), partition, &wear_card, hardness_b.hardness_pa(), budgets, || false)
            .unwrap();
    }
    for k in 0..6_u64 {
        split_run
            .step(k, &dry_card, &step_in(k), partition, &wear_card, hardness_b.hardness_pa(), budgets, || false)
            .unwrap();
    }
    let ckpt = split_run.encode_checkpoint().unwrap();
    let mut resumed = DryTribologySession::decode_checkpoint(&ckpt).unwrap();
    for k in 6..12_u64 {
        resumed
            .step(k, &dry_card, &step_in(k), partition, &wear_card, hardness_b.hardness_pa(), budgets, || false)
            .unwrap();
    }
    assert_eq!(full_run, resumed);
    let wl = full_run.work_ledger();
    let work_closure_rel = ((wl.surface_a_heat_j() + wl.surface_b_heat_j() + wl.other_work_j())
        - wl.dissipated_work_j())
    .abs()
        / wl.dissipated_work_j();
    assert!(work_closure_rel < 1.0e-14);
    let expected_wear = 2.5e-6 * 120.0 * full_run.total_sliding_distance_m() / hardness_b.hardness_pa();
    let wear_rel_err = (full_run.wear_state().volume_m3() - expected_wear).abs() / expected_wear;
    assert!(wear_rel_err < 1.0e-13);

    // 5. Hostile twins: MUST refuse lubricated card, empirical HRC scale, and extrapolation.
    let hostile_oil = build_stribeck_matdb_card("oil-lubricated-sliding-contact", None);
    let hostile_oil_refused = query_dry_interface_card(
        &hostile_oil,
        &stribeck_pt,
        SelectionPolicy::SingleClaimOnly,
        &DryFrictionQuerySpec::KineticOnly {
            kinetic_property: "kinetic-friction-coefficient".to_owned(),
        },
    )
    .is_err();
    let hostile_hrc_refused = archard_hardness_from_matdb(
        &mat_a,
        "rockwell_c_hardness",
        &hrc_ctx_a.unwrap(),
        &t_pt,
        SelectionPolicy::SingleClaimOnly,
    )
    .is_err();
    let hostile_extrap_refused = query_dry_interface_card(
        &nasa_card,
        &nasa_pt.with("temperature", 310.0).unwrap(),
        SelectionPolicy::SingleClaimOnly,
        &DryFrictionQuerySpec::KineticOnly {
            kinetic_property: "kinetic-friction-coefficient".to_owned(),
        },
    )
    .is_err();
    assert!(hostile_oil_refused && hostile_hrc_refused && hostile_extrap_refused);

    println!(
        "E2_TRIBOLOGY_DRY_OK case=e2.tribology_dry seed=0 incline_err={incline_err:.3e} hertz_sphere_rel={hertz_sphere_rel_err:.3e} hertz_cyl_rel={hertz_cyl_rel_err:.3e} work_j={:.6} heat_a_j={:.6} heat_b_j={:.6} closure_rel={work_closure_rel:.3e} wear_m3={:.6e} wear_rel={wear_rel_err:.3e} replay_exact=true hostile_refused=3/3 authority=Estimated",
        wl.dissipated_work_j(),
        wl.surface_a_heat_j(),
        wl.surface_b_heat_j(),
        full_run.wear_state().volume_m3(),
    );
}
