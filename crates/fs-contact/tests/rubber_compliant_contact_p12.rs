//! Focused analytical, thermodynamic, ordered-interface, and refusal tests for
//! `fs_contact::elastomer_contact` (`frankensim-7sga6.3.12` / P12).

use fs_contact::elastomer_contact::{
    CompliantElastomerPad, ElastomerContactError, ElastomerContactInterfaceBinding,
    OrderedRestitutionImpactInterface, OrderedViscoShearInterface,
};
use fs_evidence::ValidityDomain;
use fs_matdb::{
    ClaimSet, InterfaceSystemCard, InterpolationPolicy, MaterialCard, MaterialStateId,
    PropertyClaim, PropertyKey, PropertyValue, Provenance, QueryPoint, SelectionPolicy,
    SurfaceSpec, SystemContext, UncertaintyModel,
};
use fs_material::state_point::MaterialPropertySelection;
use fs_material::visco::source::{
    PronyReferenceLimits, PronyReferenceRequest, ResolvedPronyReference,
};
use fs_qty::{Dims, Pressure, QuantitySpec, Temperature};

fn test_provenance(label: &str) -> Provenance {
    Provenance {
        source: format!("synthetic P12 elastomer contact fixture: {label}"),
        license: "CC0-1.0".into(),
        artifact: None,
    }
}

fn scalar_claim(
    property: &str,
    value: f64,
    dims: Dims,
    validity: ValidityDomain,
) -> PropertyClaim {
    PropertyClaim {
        key: PropertyKey::new(property, dims),
        value: PropertyValue::Scalar { value, dims },
        validity,
        uncertainty: UncertaintyModel::Unstated,
        interpolation: InterpolationPolicy::ConstantWithinValidity,
        observations: vec![],
        provenance: test_provenance(property),
    }
}

/// Synthetic 2-branch elastomer card matching Smooth-Sil 950's published Prony spectrum
/// (`E_inf = 1.83221088 MPa`, `(0.3062256 MPa, 89.271 s)`, `(0.19916352 MPa, 1365 s)`).
fn make_silicone_prony_card() -> MaterialCard {
    let time = Dims([0, 0, 1, 0, 0, 0]);
    let validity = ValidityDomain::unconstrained()
        .with_quantity("temperature-known", QuantitySpec::dimensional(Dims::NONE), 0.0, 0.0)
        .with_quantity("preconditioned", QuantitySpec::dimensional(Dims::NONE), 1.0, 1.0)
        .with_quantity("relaxation-time", QuantitySpec::dimensional(time), 0.0, 3600.0);
    let mut claims = ClaimSet::new();
    for (name, val, dims) in [
        ("prony-branch-count", 2.0, Dims::NONE),
        ("prony-equilibrium-modulus", 1.832_210_88e6, Pressure::DIMS),
        ("prony-modulus-1", 0.306_225_6e6, Pressure::DIMS),
        ("prony-relaxation-time-1", 89.271, time),
        ("prony-modulus-2", 0.199_163_52e6, Pressure::DIMS),
        ("prony-relaxation-time-2", 1365.0, time),
    ] {
        claims
            .insert_claim(scalar_claim(name, val, dims, validity.clone()))
            .expect("add claim");
    }
    let state_id = MaterialStateId {
        chemistry: "silicone-950".into(),
        phase: "cast-room-temp".into(),
        process: "prony-v1".into(),
        revision: 0,
    };
    MaterialCard::assemble(state_id, claims, vec![]).expect("material card")
}

fn silicone_query() -> QueryPoint {
    let time = Dims([0, 0, 1, 0, 0, 0]);
    QueryPoint::new()
        .with_quantity("temperature-known", QuantitySpec::dimensional(Dims::NONE), 0.0)
        .unwrap()
        .with_quantity("preconditioned", QuantitySpec::dimensional(Dims::NONE), 1.0)
        .unwrap()
        .with_quantity("relaxation-time", QuantitySpec::dimensional(time), 0.0)
        .unwrap()
}

fn make_coulomb_interface_card(
    surface_a_tex: &str,
    surface_b_tex: &str,
    medium: &str,
    mu: f64,
) -> InterfaceSystemCard {
    let validity = ValidityDomain::unconstrained().with("T", 290.0, 300.0);
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(scalar_claim(
            "kinetic-friction-coefficient",
            mu,
            Dims::NONE,
            validity,
        ))
        .unwrap();
    let sa = SurfaceSpec {
        material: MaterialStateId {
            chemistry: "elastomer-a".into(),
            phase: "solid".into(),
            process: "pad".into(),
            revision: 1,
        },
        texture_frame: surface_a_tex.into(),
    };
    let sb = SurfaceSpec {
        material: MaterialStateId {
            chemistry: "steel-b".into(),
            phase: "solid".into(),
            process: "platen".into(),
            revision: 1,
        },
        texture_frame: surface_b_tex.into(),
    };
    InterfaceSystemCard::assemble(
        sa,
        sb,
        SystemContext {
            medium: medium.into(),
            third_body: None,
            environment: "dry-lab".into(),
            history: "steady".into(),
        },
        claims,
        vec![],
    )
    .unwrap()
}

fn make_wlf_shear_interface_card() -> InterfaceSystemCard {
    let stiffness = Dims([0, 1, -2, 0, 0, 0]);
    let time = Dims([0, 0, 1, 0, 0, 0]);
    let validity = ValidityDomain::unconstrained().with("T", 243.15, 303.15);
    let mut claims = ClaimSet::new();
    for (name, val, dims) in [
        ("stiffness_eq_x", 13_636.363_636_363_636, stiffness),
        ("stiffness_0_x", 3_909.090_909_090_909, stiffness),
        ("relaxation_time_0", 0.325, time),
        ("stiffness_1_x", 14_272.727_272_727_272, stiffness),
        ("relaxation_time_1", 0.0497, time),
        ("wlf_c1", 9.23, Dims::NONE),
        ("wlf_c2", 141.2, Temperature::DIMS),
        ("shift_reference_temperature", 293.15, Temperature::DIMS),
        ("shift_lowest_temperature", 243.15, Temperature::DIMS),
        ("shift_highest_temperature", 303.15, Temperature::DIMS),
    ] {
        claims
            .insert_claim(scalar_claim(name, val, dims, validity.clone()))
            .unwrap();
    }
    let sa = SurfaceSpec {
        material: MaterialStateId {
            chemistry: "self-adhesive-rubber".into(),
            phase: "solid".into(),
            process: "fixed".into(),
            revision: 1,
        },
        texture_frame: "rouleau-fixed-face".into(),
    };
    let sb = SurfaceSpec {
        material: MaterialStateId {
            chemistry: "self-adhesive-rubber".into(),
            phase: "solid".into(),
            process: "moving".into(),
            revision: 1,
        },
        texture_frame: "rouleau-moving-face".into(),
    };
    InterfaceSystemCard::assemble(
        sa,
        sb,
        SystemContext {
            medium: "relaxation-bushing".into(),
            third_body: None,
            environment: "dma-furnace".into(),
            history: "linear".into(),
        },
        claims,
        vec![],
    )
    .unwrap()
}

fn make_restitution_interface_card() -> InterfaceSystemCard {
    let validity = ValidityDomain::unconstrained()
        .with("impact_velocity", 1.74, 2.43)
        .with("grain_diameter", 0.004, 0.004);
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("coefficient-of-restitution", Dims::NONE),
            value: PropertyValue::Curve {
                abscissa: "impact_velocity".into(),
                abscissa_dims: Dims([1, 0, -1, 0, 0, 0]),
                dims: Dims::NONE,
                knots: vec![(1.74, 0.46), (2.06, 0.45), (2.43, 0.45)],
            },
            validity,
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::LinearInside,
            observations: vec![],
            provenance: test_provenance("coefficient-of-restitution"),
        })
        .unwrap();
    let sa = SurfaceSpec {
        material: MaterialStateId {
            chemistry: "glass-sphere".into(),
            phase: "solid".into(),
            process: "smooth-4mm".into(),
            revision: 1,
        },
        texture_frame: "glass-sphere-face".into(),
    };
    let sb = SurfaceSpec {
        material: MaterialStateId {
            chemistry: "rubber-block".into(),
            phase: "solid".into(),
            process: "flat".into(),
            revision: 1,
        },
        texture_frame: "rubber-block-face".into(),
    };
    InterfaceSystemCard::assemble(
        sa,
        sb,
        SystemContext {
            medium: "dry-normal-impact-contact".into(),
            third_body: None,
            environment: "lab-air".into(),
            history: "single-drop".into(),
        },
        claims,
        vec![],
    )
    .unwrap()
}

#[test]
fn unilateral_pad_approach_load_relax_unload_liftoff_and_energy_balance() {
    let card = make_silicone_prony_card();
    let req = PronyReferenceRequest {
        limits: PronyReferenceLimits {
            minimum_incremental_strain: -0.001,
            maximum_incremental_strain: 0.05,
            maximum_absolute_strain_rate_s: 0.1,
            maximum_elapsed_s: 2000.0,
        },
        original_length_axis: None,
        original_area_axis: None,
    };
    let reference = ResolvedPronyReference::resolve(
        &card,
        &silicone_query(),
        &req,
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("resolve silicone Prony reference");

    // Pad: L = 20 mm, A = 0.001 m^2 (10 cm^2), starting 0.2 mm above pad top.
    let thickness_m = 0.020;
    let area_m2 = 0.001;
    let mut pad = CompliantElastomerPad::new(
        reference,
        thickness_m,
        area_m2,
        -0.0002,
        ElastomerContactInterfaceBinding::FrictionlessNormal,
    )
    .expect("construct pad");

    // 1. Detached approach still separated (-0.0002 -> -0.0001 m).
    let s1 = pad.advance_platen(-0.0001, 1.0, [0.0, 0.0]).expect("approach");
    assert!(!s1.contact_active);
    assert!((s1.gap_m - 0.0001).abs() < 1e-15);
    assert_eq!(s1.normal_force_n, 0.0);
    assert_eq!(s1.normal_complementarity_residual_n, 0.0);

    // 2. Re-contact and compress to 0.4 mm (strain = 0.02) over 2.0 s.
    let s2 = pad.advance_platen(0.0004, 2.0, [0.0, 0.0]).expect("compress");
    assert!(s2.contact_active);
    assert!(s2.recontact_occurred);
    assert!((s2.recontact_time_s.unwrap() - 1.4).abs() < 1e-12);
    assert_eq!(s2.gap_m, 0.0);
    assert!(s2.normal_force_n > 0.0);
    assert!(s2.bulk_energy_balance_residual_j.abs() < 1e-14);
    assert!(s2.normal_complementarity_residual_n < 1e-12);
    // Peak force exceeds equilibrium stiffness force E_inf * A * eps = 36.644 N.
    let f_eq = 1.832_210_88e6 * area_m2 * (0.0004 / thickness_m);
    assert!(
        s2.normal_force_n > f_eq * 1.25,
        "initial compressed force {} should significantly exceed relaxed equilibrium {}",
        s2.normal_force_n,
        f_eq
    );

    // 3. Hold at constant 0.4 mm compression for 400 s -> contact force relaxes monotonically.
    let s3 = pad.advance_platen(0.0004, 400.0, [0.0, 0.0]).expect("hold relax");
    assert!(s3.contact_active);
    assert_eq!(s3.gap_m, 0.0);
    assert!(
        s3.normal_force_n < s2.normal_force_n && s3.normal_force_n > f_eq,
        "relaxed force {} should lie strictly between equilibrium {} and peak {}",
        s3.normal_force_n,
        f_eq,
        s2.normal_force_n
    );
    assert!(s3.incremental_bulk_dissipated_j > 0.0);
    assert!(s3.bulk_energy_balance_residual_j.abs() < 1e-14);

    // 4. Retract platen back to 0.0 m over 2.0 s -> VISCOELASTIC LIFT-OFF before u = 0!
    // Because internal dashpots relaxed during the 400 s hold, compressive force hits 0
    // at a strictly positive remaining indentation; pad cannot pull in tension!
    let s4 = pad.advance_platen(0.0, 2.0, [0.0, 0.0]).expect("unload with liftoff");
    assert!(!s4.contact_active, "pad must detach upon viscoelastic lift-off");
    assert!(s4.lift_off_occurred);
    assert!(
        s4.lift_off_compression_m.unwrap() > 1.0e-5,
        "lift-off must occur at strictly positive residual compression, got {:?}",
        s4.lift_off_compression_m
    );
    assert_eq!(s4.normal_force_n, 0.0, "unilateral contact cannot pull in tension");
    assert!(s4.gap_m > 0.0, "gap must open after lift-off: {}", s4.gap_m);
    assert!(s4.pad_compression_m > 0.0, "pad still recovering after lift-off");
    assert!(s4.bulk_energy_balance_residual_j.abs() < 1e-13);
    assert!(s4.normal_complementarity_residual_n < 1e-12);

    // 5. Continued stress-free recovery with platen parked at 0.0 m: pad shrinks toward 0.
    let s5 = pad.advance_platen(0.0, 500.0, [0.0, 0.0]).expect("free recovery");
    assert!(!s5.contact_active);
    assert!(s5.pad_compression_m < s4.pad_compression_m);
    assert!(s5.gap_m < s4.gap_m && s5.gap_m >= 0.0);
    assert_eq!(s5.normal_force_n, 0.0);
    assert!(s5.incremental_bulk_dissipated_j > 0.0);
    assert!(s5.bulk_energy_balance_residual_j.abs() < 1e-13);

    // 6. Tangential slip on frictionless binding MUST REFUSE (no universal rubber friction!).
    let err = pad.advance_platen(0.0002, 2.0, [1.0e-4, 0.0]);
    assert!(
        matches!(err, Err(ElastomerContactError::MissingTangentialInterfaceLaw)),
        "expected MissingTangentialInterfaceLaw, got {err:?}"
    );
}

#[test]
fn ordered_coulomb_interface_binding_and_swapped_counterface_refusal() {
    let card = make_silicone_prony_card();
    let req = PronyReferenceRequest {
        limits: PronyReferenceLimits {
            minimum_incremental_strain: -0.001,
            maximum_incremental_strain: 0.05,
            maximum_absolute_strain_rate_s: 0.1,
            maximum_elapsed_s: 100.0,
        },
        original_length_axis: None,
        original_area_axis: None,
    };
    let reference = ResolvedPronyReference::resolve(
        &card,
        &silicone_query(),
        &req,
        SelectionPolicy::SingleClaimOnly,
    )
    .unwrap();

    let iface = make_coulomb_interface_card("silicone-pad-face", "steel-platen-face", "dry", 0.55);
    let q_iface = QueryPoint::new().with("T", 295.0).unwrap();

    // Reversed A <-> B order MUST refuse.
    let swapped = ElastomerContactInterfaceBinding::resolve_ordered_coulomb(
        &iface,
        "steel-platen-face",
        "silicone-pad-face",
        "dry",
        &q_iface,
        MaterialPropertySelection::SingleClaimOnly,
    );
    assert!(matches!(
        swapped,
        Err(ElastomerContactError::CounterfaceMismatch {
            role: "surface_a",
            ..
        })
    ));

    // Wrong medium MUST refuse.
    let bad_med = ElastomerContactInterfaceBinding::resolve_ordered_coulomb(
        &iface,
        "silicone-pad-face",
        "steel-platen-face",
        "oil-lubricated",
        &q_iface,
        MaterialPropertySelection::SingleClaimOnly,
    );
    assert!(matches!(
        bad_med,
        Err(ElastomerContactError::MediumMismatch { .. })
    ));

    // Exact ordered binding admits coupled tangential dissipation and verifies Coulomb complementarity.
    let binding = ElastomerContactInterfaceBinding::resolve_ordered_coulomb(
        &iface,
        "silicone-pad-face",
        "steel-platen-face",
        "dry",
        &q_iface,
        MaterialPropertySelection::SingleClaimOnly,
    )
    .expect("valid ordered coulomb binding");
    let mut pad = CompliantElastomerPad::new(reference, 0.02, 0.001, 0.0, binding).unwrap();
    let step = pad
        .advance_platen(0.0002, 2.0, [0.001, 0.0])
        .expect("compressed sliding step");
    assert!(step.contact_active);
    let expected_ft = -0.55 * step.normal_force_n;
    assert!((step.tangential_force_n[0] - expected_ft).abs() < 1e-12);
    assert!((step.incremental_tangential_dissipated_j - 0.55 * step.normal_force_n * 0.001).abs() < 1e-12);
    assert!(step.tangential_complementarity_residual_n < 1e-11);
}

#[test]
fn ordered_wlf_shear_interface_temperature_shift_and_refusals() {
    let card = make_wlf_shear_interface_card();

    // Swapped counterfaces MUST refuse.
    assert!(matches!(
        OrderedViscoShearInterface::from_card(
            &card,
            "rouleau-moving-face",
            "rouleau-fixed-face",
            "relaxation-bushing",
            293.15,
            SelectionPolicy::SingleClaimOnly,
        ),
        Err(ElastomerContactError::CounterfaceMismatch {
            role: "surface_a",
            ..
        })
    ));

    // Out-of-domain temperatures MUST refuse (below 243.15 K and above 303.15 K).
    assert!(OrderedViscoShearInterface::from_card(
        &card,
        "rouleau-fixed-face",
        "rouleau-moving-face",
        "relaxation-bushing",
        230.0,
        SelectionPolicy::SingleClaimOnly,
    )
    .is_err());
    assert!(OrderedViscoShearInterface::from_card(
        &card,
        "rouleau-fixed-face",
        "rouleau-moving-face",
        "relaxation-bushing",
        315.0,
        SelectionPolicy::SingleClaimOnly,
    )
    .is_err());

    // Cold (253.15 K = -20 C) vs Reference (293.15 K = +20 C) vs Warm (303.15 K = +30 C).
    let mut cold = OrderedViscoShearInterface::from_card(
        &card,
        "rouleau-fixed-face",
        "rouleau-moving-face",
        "relaxation-bushing",
        253.15,
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("cold WLF");
    let mut ref_t = OrderedViscoShearInterface::from_card(
        &card,
        "rouleau-fixed-face",
        "rouleau-moving-face",
        "relaxation-bushing",
        293.15,
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("ref WLF");
    let mut warm = OrderedViscoShearInterface::from_card(
        &card,
        "rouleau-fixed-face",
        "rouleau-moving-face",
        "relaxation-bushing",
        303.15,
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("warm WLF");

    // Verify exact Rouleau 2015 WLF shift factors:
    // log10 a_T(-20 C) = -9.23 * (-40) / (141.2 - 40) = +3.6482213438735178
    assert!((cold.wlf().log10_shift_factor - (9.23 * 40.0 / 101.2)).abs() < 1e-13);
    assert!((ref_t.wlf().shift_factor_a_t - 1.0).abs() < 1e-15);
    assert!((warm.wlf().log10_shift_factor - (-9.23 * 10.0 / 151.2)).abs() < 1e-13);
    assert!(cold.wlf().shift_factor_a_t > 1000.0);
    assert!(warm.wlf().shift_factor_a_t < 0.3);

    // Same 10 um ramp + 0.2 s hold: colder rubber retains much higher shear force!
    let c_load = cold.advance_displacement(1.0e-5, 0.01).unwrap();
    let r_load = ref_t.advance_displacement(1.0e-5, 0.01).unwrap();
    let w_load = warm.advance_displacement(1.0e-5, 0.01).unwrap();
    let c_hold = cold.advance_displacement(1.0e-5, 0.2).unwrap();
    let r_hold = ref_t.advance_displacement(1.0e-5, 0.2).unwrap();
    let w_hold = warm.advance_displacement(1.0e-5, 0.2).unwrap();

    assert!(c_load.force_n > r_load.force_n && r_load.force_n > w_load.force_n);
    assert!(c_hold.force_n > r_hold.force_n && r_hold.force_n > w_hold.force_n);
    for res in [&c_load, &r_load, &w_load, &c_hold, &r_hold, &w_hold] {
        assert!(res.energy_balance_residual_j.abs() < 1e-15);
        assert!(res.incremental_dissipated_j >= 0.0);
    }
}

#[test]
fn ordered_restitution_impact_solves_and_refuses_wrong_speed_or_order() {
    let card = make_restitution_interface_card();

    // Swapped order MUST refuse.
    assert!(matches!(
        OrderedRestitutionImpactInterface::from_card(
            &card,
            "rubber-block-face",
            "glass-sphere-face",
            "dry-normal-impact-contact",
        ),
        Err(ElastomerContactError::CounterfaceMismatch {
            role: "surface_a",
            ..
        })
    ));

    let iface = OrderedRestitutionImpactInterface::from_card(
        &card,
        "glass-sphere-face",
        "rubber-block-face",
        "dry-normal-impact-contact",
    )
    .unwrap();

    // Query at 1.90 m/s -> interpolated e = 0.455.
    let q = QueryPoint::new()
        .with("impact_velocity", 1.90)
        .unwrap()
        .with("grain_diameter", 0.004)
        .unwrap();
    let mass_kg = 8.71268e-5; // 4 mm glass sphere
    let res = iface
        .solve_impact(
            &q,
            0.0,
            1.0e-6,
            1.90,
            1.0 / mass_kg,
            MaterialPropertySelection::SingleClaimOnly,
        )
        .expect("impact solve");
    assert!((res.restitution - 0.455).abs() < 1e-12);
    assert!((res.impact.relative_normal_speed_after - 0.455 * 1.90).abs() < 1e-14);
    let expected_loss = 0.5 * mass_kg * 1.90 * 1.90 * (1.0 - 0.455 * 0.455);
    assert!((res.impact.dissipated_energy - expected_loss).abs() < 1e-15);
    assert!(res.impact.impulse_velocity_residual.abs() < 1e-14);

    // Mismatched query velocity vs physical approach speed MUST refuse.
    let mismatch = iface.solve_impact(
        &q,
        0.0,
        1.0e-6,
        2.10,
        1.0 / mass_kg,
        MaterialPropertySelection::SingleClaimOnly,
    );
    assert!(matches!(
        mismatch,
        Err(ElastomerContactError::ImpactSpeedMismatch { .. })
    ));

    // Out-of-domain speed (1.50 m/s) MUST refuse.
    let ood = QueryPoint::new()
        .with("impact_velocity", 1.50)
        .unwrap()
        .with("grain_diameter", 0.004)
        .unwrap();
    assert!(iface
        .solve_impact(
            &ood,
            0.0,
            1.0e-6,
            1.50,
            1.0 / mass_kg,
            MaterialPropertySelection::SingleClaimOnly,
        )
        .is_err());
}

#[cfg(feature = "component")]
#[test]
fn elastomer_pad_component_v1_passes_conformance_kit() {
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_contact::elastomer_contact::ElastomerContactPadComponent;
    use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
    use fs_ports::component::Component;
    use fs_ports::component::conformance::{Case, Observed, check_component};

    let card = make_silicone_prony_card();
    let req = PronyReferenceRequest {
        limits: PronyReferenceLimits {
            minimum_incremental_strain: -0.001,
            maximum_incremental_strain: 0.05,
            maximum_absolute_strain_rate_s: 0.1,
            maximum_elapsed_s: 2000.0,
        },
        original_length_axis: None,
        original_area_axis: None,
    };
    let reference = ResolvedPronyReference::resolve(
        &card,
        &silicone_query(),
        &req,
        SelectionPolicy::SingleClaimOnly,
    )
    .unwrap();

    let comp = ElastomerContactPadComponent::from_reference(&reference, 0.020, 0.001)
        .expect("build component");
    let mut s0 = comp.initial_state(0.0).expect("initial state");
    let mut stale = comp.initial_state(-0.0005).expect("stale state");
    stale.elapsed_s = 12.0;

    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 12,
                kernel_id: 12,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );

        // Exercise loading through the full fs-ports Component v1 conformance kit.
        let load_inputs = [0.0002, 0.0, 298.15];
        let obs = check_component(
            &comp,
            &Case {
                state: &s0,
                stale: &stale,
                dt_s: 1.0,
                inputs: &load_inputs,
            },
            &cx,
        )
        .expect("conformance load step");
        assert!(matches!(obs, Observed::Stepped { .. }));

        // Advance into held compression, then verify unloading lift-off passes conformance!
        let mut s_loaded = s0;
        let mut out = [0.0; 5];
        let _ = comp
            .propose(&s0, 2.0, &load_inputs, &mut s_loaded, &mut out, &cx)
            .unwrap();
        let mut s_held = s_loaded;
        let _ = comp
            .propose(
                &s_loaded,
                300.0,
                &[0.0, 0.0, 298.15],
                &mut s_held,
                &mut out,
                &cx,
            )
            .unwrap();
        let unload_inputs = [-0.0002, 0.0, 298.15];
        let obs_unload = check_component(
            &comp,
            &Case {
                state: &s_held,
                stale: &s0,
                dt_s: 2.0,
                inputs: &unload_inputs,
            },
            &cx,
        )
        .expect("conformance unload lift-off step");
        assert!(matches!(obs_unload, Observed::Stepped { .. }));

        // Verify lift-off opened a positive gap and dropped force to 0!
        let _ = comp
            .propose(&s_held, 2.0, &unload_inputs, &mut s0, &mut out, &cx)
            .unwrap();
        assert!(out[3] > 0.0, "expected positive lift-off gap, got {}", out[3]);
        assert_eq!(out[4], 0.0, "expected zero normal force after lift-off");
    });
}
