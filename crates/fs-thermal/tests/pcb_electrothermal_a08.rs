//! Focused analytical, coupled electrothermal, directional expansion, ordered
//! interface, and refusal tests for `fs_thermal::pcb_electrothermal`
//! (`frankensim-7sga6.5.8` / A08).

#![deny(unsafe_code)]

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::hash_bytes;
use fs_evidence::ValidityDomain;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::{
    ClaimSet, InterfaceSystemCard, InterpolationPolicy, MaterialStateId, NormalizedPack,
    ObservationDataset, PropertyClaim, PropertyKey, PropertyValue, Provenance, QueryPoint,
    SelectionPolicy, SurfaceSpec, SystemContext, UncertaintyModel,
};
use fs_qty::{Dims, Temperature};
use fs_thermal::building_envelope::{
    EnvelopeLayerSpec, LayerHeatCapacitySource, THERMAL_CONDUCTIVITY_DIMS, WallFaceBoundary,
    semantic_absolute_temperature_spec as abs_temp_spec,
};

fn make_pack(pack_id: &str, claims: ClaimSet) -> NormalizedPack {
    NormalizedPack::new(
        pack_id,
        "fs-thermal-a08-test-v1",
        hash_bytes(pack_id.as_bytes()),
        "test-only oracle pack",
        claims,
        Vec::new(),
        Vec::new(),
    )
    .expect("pack")
}
use fs_thermal::pcb_electrothermal::{
    ConductorSegmentSpec, ELECTRICAL_RESISTIVITY_DIMS, ElectrothermalSolveConfig,
    PcbElectrothermalError, THERMAL_CONTACT_RESISTANCE_DIMS,
    THERMAL_CONTACT_RESISTANCE_PROPERTY, evaluate_rebased_directional_expansion,
    resolve_thermal_contact_resistance, solve_pcb_electrothermal_assembly,
};

fn with_cx<R>(seed: u64, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed,
            kernel_id: seed,
            tile: 0,
            iteration: 0,
        };
        f(&Cx::new(
            &gate,
            arena,
            key,
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn prov(label: &str) -> Provenance {
    Provenance {
        source: format!("fs-thermal A08 analytical oracle: {label}"),
        license: "CC0-1.0".to_string(),
        artifact: None,
    }
}

fn make_linear_conductor_pack(
    pack_id: &str,
    rho0: f64,
    slope: f64,
    t0: f64,
    t_lo: f64,
    t_hi: f64,
    solidus_k: Option<f64>,
) -> NormalizedPack {
    let mut claims = ClaimSet::new();
    let obs = claims
        .register_observation(ObservationDataset {
            specimen: format!("{pack_id} linear-TCR oracle"),
            method: "analytical".into(),
            artifact: hash_bytes(pack_id.as_bytes()),
            caveats: "test fixture".into(),
            provenance: prov(pack_id),
        })
        .unwrap();
    let rho_lo = rho0 + slope * (t_lo - t0);
    let rho_hi = rho0 + slope * (t_hi - t0);
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("electrical_resistivity", ELECTRICAL_RESISTIVITY_DIMS),
            value: PropertyValue::Curve {
                abscissa: "temperature".into(),
                abscissa_dims: Temperature::DIMS,
                dims: ELECTRICAL_RESISTIVITY_DIMS,
                knots: vec![(t_lo, rho_lo), (t_hi, rho_hi)],
            },
            validity: ValidityDomain::unconstrained().with_quantity(
                "temperature",
                abs_temp_spec(),
                t_lo,
                t_hi,
            ),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::LinearInside,
            observations: vec![obs],
            provenance: prov(pack_id),
        })
        .unwrap();
    if let Some(t_sol) = solidus_k {
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new("solidus-temperature", Temperature::DIMS),
                value: PropertyValue::Scalar {
                    value: t_sol,
                    dims: Temperature::DIMS,
                },
                validity: ValidityDomain::unconstrained(),
                uncertainty: UncertaintyModel::Unstated,
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                observations: vec![obs],
                provenance: prov(pack_id),
            })
            .unwrap();
    }
    make_pack(pack_id, claims)
}

fn make_constant_k_pack(pack_id: &str, k: f64) -> NormalizedPack {
    let mut claims = ClaimSet::new();
    let obs = claims
        .register_observation(ObservationDataset {
            specimen: format!("{pack_id} slab"),
            method: "analytical".into(),
            artifact: hash_bytes(pack_id.as_bytes()),
            caveats: "test fixture".into(),
            provenance: prov(pack_id),
        })
        .unwrap();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("thermal-conductivity", THERMAL_CONDUCTIVITY_DIMS),
            value: PropertyValue::Scalar {
                value: k,
                dims: THERMAL_CONDUCTIVITY_DIMS,
            },
            validity: ValidityDomain::unconstrained(),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            observations: vec![obs],
            provenance: prov(pack_id),
        })
        .unwrap();
    make_pack(pack_id, claims)
}

fn make_contact_interface(
    surface_a_tex: &str,
    surface_b_tex: &str,
    medium: &str,
    r_c: f64,
) -> InterfaceSystemCard {
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new(
                THERMAL_CONTACT_RESISTANCE_PROPERTY,
                THERMAL_CONTACT_RESISTANCE_DIMS,
            ),
            value: PropertyValue::Scalar {
                value: r_c,
                dims: THERMAL_CONTACT_RESISTANCE_DIMS,
            },
            validity: ValidityDomain::unconstrained().with("normal_pressure", 5.0e4, 5.0e6),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            observations: vec![],
            provenance: prov("contact-interface"),
        })
        .unwrap();
    let sa = SurfaceSpec {
        material: MaterialStateId {
            chemistry: "ofhc-copper".into(),
            phase: "solid".into(),
            process: "lathe".into(),
            revision: 0,
        },
        texture_frame: surface_a_tex.into(),
    };
    let sb = SurfaceSpec {
        material: MaterialStateId {
            chemistry: "ofhc-copper".into(),
            phase: "solid".into(),
            process: "lathe".into(),
            revision: 0,
        },
        texture_frame: surface_b_tex.into(),
    };
    InterfaceSystemCard::assemble(
        sa,
        sb,
        SystemContext {
            medium: medium.into(),
            third_body: None,
            environment: "vacuum".into(),
            history: "ascending".into(),
        },
        claims,
        vec![],
    )
    .unwrap()
}

#[test]
fn coupled_positive_tcr_joule_heating_matches_exact_closed_form() {
    // Analytical closed form for linear rho(T) = rho0 + s*(T - T_sink) over
    // a 2-layer stackup with total thermal resistance R_th_total = (L1/k1 + R_c + L2/k2 + 1/h) / A_th:
    //   T_trace - T_sink = R_th_total * I^2 * (L_cu/A_cu) * (rho0 + s*(T_trace - T_sink))
    // => T_trace - T_sink = (R_th_total * I^2 * (L_cu/A_cu) * rho0) / (1 - R_th_total * I^2 * (L_cu/A_cu) * s)!
    let t_sink = 293.15;
    let rho0 = 1.7241e-8;
    let slope = 6.81e-11; // NBS Handbook 100 exact copper volume-resistivity slope!
    let cu_pack = make_linear_conductor_pack("cu-hb100-oracle", rho0, slope, t_sink, 283.15, 373.15, None);

    let l_cu = 0.25; // 25 cm trace
    let a_cu = 3.5e-5 * 1.0e-3; // 1 oz copper (35 um) x 1 mm wide
    let a_th = 2.0e-4; // 2 cm^2 thermal pad footprint
    let current_a = 4.0;

    let iface = make_contact_interface("cu-face-a", "cu-face-b", "dry-contact", 1.2e-4);
    let rc = resolve_thermal_contact_resistance(
        &iface,
        "cu-face-a",
        "cu-face-b",
        "dry-contact",
        &QueryPoint::new().with("normal_pressure", 5.0e5).unwrap(),
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("resolve contact resistance");

    let l1 = 1.5e-4; // 0.15 mm adhesive
    let k1 = 1.905;
    let l2 = 1.6e-3; // 1.6 mm FR-4
    let k2 = 0.60;
    let h_sink = 500.0;

    let r_th_area = l1 / k1 + rc.resistance_m2_k_w + l2 / k2 + 1.0 / h_sink;
    let r_th_total = r_th_area / a_th;
    let geom_elec = l_cu / a_cu;
    let factor = r_th_total * current_a * current_a * geom_elec;
    let expected_dt = (factor * rho0) / (1.0 - factor * slope);
    let expected_t_trace = t_sink + expected_dt;
    let expected_r = geom_elec * (rho0 + slope * expected_dt);
    let expected_p = current_a * current_a * expected_r;

    let seg = ConductorSegmentSpec {
        name: "cu-trace".into(),
        length_m: l_cu,
        cross_section_area_m2: a_cu,
        pack: cu_pack,
        resistivity_key: PropertyKey::new("electrical_resistivity", ELECTRICAL_RESISTIVITY_DIMS),
        solidus_key: None,
        base_query: QueryPoint::new(),
        temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
        selection: SelectionPolicy::SingleClaimOnly,
    };
    let layers = vec![
        EnvelopeLayerSpec {
            name: "adhesive".into(),
            thickness_m: l1,
            cells: 4,
            pack: make_constant_k_pack("adh", k1),
            conductivity_key: PropertyKey::new("thermal-conductivity", THERMAL_CONDUCTIVITY_DIMS),
            capacity_source: LayerHeatCapacitySource::Auto,
            base_query: QueryPoint::new(),
            temperature_axis: None,
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: rc.resistance_m2_k_w,
        },
        EnvelopeLayerSpec {
            name: "fr4".into(),
            thickness_m: l2,
            cells: 6,
            pack: make_constant_k_pack("fr4", k2),
            conductivity_key: PropertyKey::new("thermal-conductivity", THERMAL_CONDUCTIVITY_DIMS),
            capacity_source: LayerHeatCapacitySource::Auto,
            base_query: QueryPoint::new(),
            temperature_axis: None,
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        },
    ];

    let sol = with_cx(808, |cx| {
        solve_pcb_electrothermal_assembly(
            &[seg],
            current_a,
            &layers,
            a_th,
            WallFaceBoundary::Convective {
                h_w_m2_k: h_sink,
                ambient_temp_k: t_sink,
            },
            t_sink,
            ElectrothermalSolveConfig::default(),
            cx,
        )
        .expect("coupled electrothermal solve")
    });

    assert!(
        (sol.trace_temperature_k - expected_t_trace).abs() < 1.0e-10,
        "trace T {} != exact {}",
        sol.trace_temperature_k,
        expected_t_trace
    );
    assert!((sol.total_electrical_resistance_ohm - expected_r).abs() < 1.0e-12);
    assert!((sol.total_joule_power_w - expected_p).abs() < 1.0e-12);
    assert!(sol.relative_electrothermal_balance_err < 1.0e-13);
    // Super-quadratic positive-TCR feedback: solved power strictly exceeds isothermal power at T_sink!
    let p_isothermal = current_a * current_a * geom_elec * rho0;
    assert!(sol.total_joule_power_w > p_isothermal * 1.10);
}

#[test]
fn solidus_ceiling_swapped_interface_and_rebased_expansion_work_as_specified() {
    // 1. Ordered thermal contact interface refuses swapped A <-> B and wrong medium.
    let iface = make_contact_interface("sample-25", "sample-26", "dry-contact", 1.1e-4);
    let q = QueryPoint::new().with("normal_pressure", 5.0e5).unwrap();
    assert!(matches!(
        resolve_thermal_contact_resistance(
            &iface,
            "sample-26",
            "sample-25",
            "dry-contact",
            &q,
            SelectionPolicy::SingleClaimOnly,
        ),
        Err(PcbElectrothermalError::CounterfaceMismatch {
            role: "surface_a",
            ..
        })
    ));
    assert!(matches!(
        resolve_thermal_contact_resistance(
            &iface,
            "sample-25",
            "sample-26",
            "air-gap",
            &q,
            SelectionPolicy::SingleClaimOnly,
        ),
        Err(PcbElectrothermalError::MediumMismatch { .. })
    ));

    // 2. Solidus exceedance refuses cleanly before returning a bogus molten-solder answer.
    let solder_pack = make_linear_conductor_pack(
        "solder-low-solidus",
        1.32e-7,
        0.0,
        293.15,
        250.0,
        500.0,
        Some(310.0), // low solidus ceiling for unit refusal test
    );
    let seg = ConductorSegmentSpec {
        name: "solder-joint".into(),
        length_m: 0.05,
        cross_section_area_m2: 1.0e-5,
        pack: solder_pack,
        resistivity_key: PropertyKey::new("electrical_resistivity", ELECTRICAL_RESISTIVITY_DIMS),
        solidus_key: Some(PropertyKey::new("solidus-temperature", Temperature::DIMS)),
        base_query: QueryPoint::new(),
        temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
        selection: SelectionPolicy::SingleClaimOnly,
    };
    let layers = vec![EnvelopeLayerSpec {
        name: "board".into(),
        thickness_m: 0.002,
        cells: 4,
        pack: make_constant_k_pack("board", 0.3),
        conductivity_key: PropertyKey::new("thermal-conductivity", THERMAL_CONDUCTIVITY_DIMS),
        capacity_source: LayerHeatCapacitySource::Auto,
        base_query: QueryPoint::new(),
        temperature_axis: None,
        selection: SelectionPolicy::SingleClaimOnly,
        contact_resistance_after_m2_k_w: 0.0,
    }];
    let err = with_cx(809, |cx| {
        solve_pcb_electrothermal_assembly(
            &[seg],
            30.0,
            &layers,
            1.0e-4,
            WallFaceBoundary::Dirichlet { temperature_k: 295.0 },
            295.0,
            ElectrothermalSolveConfig::default(),
            cx,
        )
    });
    assert!(
        matches!(err, Err(PcbElectrothermalError::SolidusExceeded { .. })),
        "expected SolidusExceeded, got {err:?}"
    );

    // 3. Rebased directional expansion handles nonzero fit residual at T_ref accurately.
    let mut claims = ClaimSet::new();
    let obs = claims
        .register_observation(ObservationDataset {
            specimen: "exp-oracle".into(),
            method: "analytical".into(),
            artifact: hash_bytes(b"exp-oracle"),
            caveats: "test".into(),
            provenance: prov("exp"),
        })
        .unwrap();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("linear-expansion-normal", Dims::NONE),
            value: PropertyValue::Curve {
                abscissa: "temperature".into(),
                abscissa_dims: Temperature::DIMS,
                dims: Dims::NONE,
                knots: vec![(293.0, -7.879_417_83e-6), (300.0, 2.938_7e-4)],
            },
            validity: ValidityDomain::unconstrained().with_quantity(
                "temperature",
                abs_temp_spec(),
                293.0,
                300.0,
            ),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::LinearInside,
            observations: vec![obs],
            provenance: prov("exp"),
        })
        .unwrap();
    let exp_pack = make_pack("exp-pack", claims);
    let exp = evaluate_rebased_directional_expansion(
        &exp_pack,
        "linear-expansion-normal",
        &QueryPoint::new(),
        ("temperature", Some(abs_temp_spec())),
        293.0,
        300.0,
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("rebased expansion");
    let expected = (2.938_7e-4 - (-7.879_417_83e-6)) / (1.0 - 7.879_417_83e-6);
    assert!((exp.rebased_strain - expected).abs() < 1.0e-15);
    assert!((exp.secant_cte_per_k - expected / 7.0).abs() < 1.0e-15);
}
