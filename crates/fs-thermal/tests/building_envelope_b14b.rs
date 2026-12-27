//! Unit, analytical-oracle, Component v1 conformance, and refusal tests for
//! `fs_thermal::building_envelope` (`frankensim-7sga6.4.14.2`, B14b).

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::hash_bytes;
use fs_evidence::ValidityDomain;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::{
    ClaimSet, InterpolationPolicy, NormalizedPack, ObservationDataset, PropertyClaim, PropertyKey,
    PropertyValue, Provenance, QueryPoint, SelectionPolicy, UncertaintyModel,
};
use fs_ports::component::conformance::{Case, Observed, check_component, check_port_tangent};
use fs_qty::Dims;
use fs_thermal::building_envelope::{
    BuildingEnvelopeError, DENSITY_DIMS, EnvelopeLayerSpec, EnvelopeSolveConfig,
    LayerHeatCapacitySource, LayeredWallComponent, LayeredWallState, SPECIFIC_HEAT_DIMS,
    THERMAL_CONDUCTIVITY_DIMS, VOLUMETRIC_CAPACITY_DIMS, WallFaceBoundary,
    analytical_series_resistance, solve_steady_layered_wall, solve_transient_layered_wall,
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

fn test_prov(label: &str) -> Provenance {
    Provenance {
        source: format!("fs-thermal building-envelope oracle: {label}"),
        license: "CC0-1.0".to_string(),
        artifact: None,
    }
}

fn constant_layer_pack(
    pack_id: &str,
    k_w_m_k: f64,
    rho_cp: Option<(f64, f64)>,
) -> NormalizedPack {
    let mut claims = ClaimSet::new();
    let obs = claims
        .register_observation(ObservationDataset {
            specimen: format!("{pack_id} reference specimen"),
            method: "analytical-oracle".to_string(),
            artifact: hash_bytes(pack_id.as_bytes()),
            caveats: "constant-property verification pack".to_string(),
            provenance: test_prov(pack_id),
        })
        .expect("register obs");
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("thermal_conductivity", THERMAL_CONDUCTIVITY_DIMS),
            value: PropertyValue::Scalar {
                value: k_w_m_k,
                dims: THERMAL_CONDUCTIVITY_DIMS,
            },
            validity: ValidityDomain::unconstrained().with("dry", 1.0, 1.0),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            observations: vec![obs],
            provenance: test_prov(pack_id),
        })
        .expect("insert k");
    if let Some((rho, cp)) = rho_cp {
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new("density", DENSITY_DIMS),
                value: PropertyValue::Scalar {
                    value: rho,
                    dims: DENSITY_DIMS,
                },
                validity: ValidityDomain::unconstrained().with("dry", 1.0, 1.0),
                uncertainty: UncertaintyModel::Unstated,
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                observations: vec![obs],
                provenance: test_prov(pack_id),
            })
            .expect("insert rho");
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new("specific_heat_capacity", SPECIFIC_HEAT_DIMS),
                value: PropertyValue::Scalar {
                    value: cp,
                    dims: SPECIFIC_HEAT_DIMS,
                },
                validity: ValidityDomain::unconstrained().with("dry", 1.0, 1.0),
                uncertainty: UncertaintyModel::Unstated,
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                observations: vec![obs],
                provenance: test_prov(pack_id),
            })
            .expect("insert cp");
    }
    NormalizedPack::new(
        pack_id,
        "fs-thermal-test-v1",
        hash_bytes(pack_id.as_bytes()),
        "test-only oracle pack",
        claims,
        Vec::new(),
        Vec::new(),
    )
    .expect("pack")
}

fn temp_dependent_pack(
    pack_id: &str,
    k_knots: Vec<(f64, f64)>,
    cv_knots: Vec<(f64, f64)>,
) -> NormalizedPack {
    let t_lo = k_knots[0].0;
    let t_hi = k_knots[k_knots.len() - 1].0;
    let cv_lo = cv_knots[0].0;
    let cv_hi = cv_knots[cv_knots.len() - 1].0;

    let mut claims = ClaimSet::new();
    let obs = claims
        .register_observation(ObservationDataset {
            specimen: format!("{pack_id} temp-curve specimen"),
            method: "analytical-curve-oracle".to_string(),
            artifact: hash_bytes(pack_id.as_bytes()),
            caveats: "linear temperature-dependent curve".to_string(),
            provenance: test_prov(pack_id),
        })
        .expect("register obs");
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("local_conductivity", THERMAL_CONDUCTIVITY_DIMS),
            value: PropertyValue::Curve {
                abscissa: "temperature".to_string(),
                abscissa_dims: Dims([0, 0, 0, 1, 0, 0]),
                dims: THERMAL_CONDUCTIVITY_DIMS,
                knots: k_knots,
            },
            validity: ValidityDomain::unconstrained().with("temperature", t_lo, t_hi),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::LinearInside,
            observations: vec![obs],
            provenance: test_prov(pack_id),
        })
        .expect("insert k curve");
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("volumetric_capacity", VOLUMETRIC_CAPACITY_DIMS),
            value: PropertyValue::Curve {
                abscissa: "temperature".to_string(),
                abscissa_dims: Dims([0, 0, 0, 1, 0, 0]),
                dims: VOLUMETRIC_CAPACITY_DIMS,
                knots: cv_knots,
            },
            validity: ValidityDomain::unconstrained().with("temperature", cv_lo, cv_hi),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::LinearInside,
            observations: vec![obs],
            provenance: test_prov(pack_id),
        })
        .expect("insert cv curve");
    NormalizedPack::new(
        pack_id,
        "fs-thermal-test-v1",
        hash_bytes(pack_id.as_bytes()),
        "test-only curve pack",
        claims,
        Vec::new(),
        Vec::new(),
    )
    .expect("pack")
}

#[test]
fn layered_wall_steady_matches_analytical_series_resistance_and_interface_flux_continuity() {
    with_cx(2026_1402_01, |cx| {
        let dry_q = QueryPoint::new().with("dry", 1.0).expect("dry query");
        let k_key = PropertyKey::new("thermal_conductivity", THERMAL_CONDUCTIVITY_DIMS);
        let layers = vec![
            EnvelopeLayerSpec {
                name: "gypsum".to_string(),
                thickness_m: 0.0128,
                cells: 4,
                pack: constant_layer_pack("oracle-gypsum", 0.152, Some((600.0, 1050.0))),
                conductivity_key: k_key.clone(),
                capacity_source: LayerHeatCapacitySource::Auto,
                base_query: dry_q.clone(),
                temperature_axis: None,
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.025,
            },
            EnvelopeLayerSpec {
                name: "mineral-wool".to_string(),
                thickness_m: 0.089,
                cells: 8,
                pack: constant_layer_pack("oracle-wool", 0.035, Some((45.0, 950.0))),
                conductivity_key: k_key.clone(),
                capacity_source: LayerHeatCapacitySource::Auto,
                base_query: dry_q.clone(),
                temperature_axis: None,
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.010,
            },
            EnvelopeLayerSpec {
                name: "concrete".to_string(),
                thickness_m: 0.150,
                cells: 6,
                pack: constant_layer_pack("oracle-concrete", 1.88, Some((2240.0, 816.4))),
                conductivity_key: k_key,
                capacity_source: LayerHeatCapacitySource::Auto,
                base_query: dry_q,
                temperature_axis: None,
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.0,
            },
        ];

        let indoor = WallFaceBoundary::Convective {
            h_w_m2_k: 8.0,
            ambient_temp_k: 295.15,
        };
        let outdoor = WallFaceBoundary::Convective {
            h_w_m2_k: 25.0,
            ambient_temp_k: 273.15,
        };
        let area_m2 = 12.0;

        let sol = solve_steady_layered_wall(
            &layers,
            area_m2,
            indoor,
            outdoor,
            &EnvelopeSolveConfig::default(),
            cx,
        )
        .expect("steady layered solve");

        let exact = analytical_series_resistance(
            &[
                (0.0128, 0.152, 0.025),
                (0.089, 0.035, 0.010),
                (0.150, 1.88, 0.0),
            ],
            indoor,
            outdoor,
        )
        .expect("analytical ref");

        println!(
            "steady_3layer: q_num={:.9} W/m2 q_exact={:.9} W/m2 R_num={:.9} R_exact={:.9} max_iface_defect={:.3e} rel_bal={:.3e}",
            sol.indoor_flux_w_m2,
            exact.heat_flux_w_m2,
            sol.total_thermal_resistance_m2_k_w,
            exact.total_resistance_m2_k_w,
            sol.max_interface_flux_defect_w_m2,
            sol.relative_energy_balance_err
        );

        assert_eq!(sol.nonlinear_iterations, 1);
        assert!((sol.indoor_flux_w_m2 - exact.heat_flux_w_m2).abs() < 1.0e-12);
        assert!((sol.outdoor_flux_w_m2 - exact.heat_flux_w_m2).abs() < 1.0e-12);
        assert!(
            (sol.total_thermal_resistance_m2_k_w - exact.total_resistance_m2_k_w).abs() < 1.0e-12
        );
        assert!((sol.overall_u_value_w_m2_k - exact.u_value_w_m2_k).abs() < 1.0e-12);
        assert!(sol.max_interface_flux_defect_w_m2 < 1.0e-12);
        assert!(sol.relative_energy_balance_err < 1.0e-13);

        for (rep, &(t_l_ref, t_r_ref)) in sol.layers.iter().zip(&exact.layer_interface_temps_k) {
            assert!(
                (rep.t_left_interface_k - t_l_ref).abs() < 1.0e-11,
                "layer {} left interface temp mismatch: {} vs {}",
                rep.name,
                rep.t_left_interface_k,
                t_l_ref
            );
            assert!(
                (rep.t_right_interface_k - t_r_ref).abs() < 1.0e-11,
                "layer {} right interface temp mismatch: {} vs {}",
                rep.name,
                rep.t_right_interface_k,
                t_r_ref
            );
            assert!(rep.flux_continuity_err_w_m2 < 1.0e-12);
        }
    });
}

#[test]
fn layered_wall_temperature_dependent_k_matches_kirchhoff_integral_and_refuses_out_of_domain() {
    with_cx(2026_1402_02, |cx| {
        // Linear k(T) from 0.030 at 285 K to 0.060 at 315 K (slope = 0.001 W/(m K^2)).
        // Exact analytical Kirchhoff flux across thickness L with Dirichlet faces T_L, T_R:
        //   q'' = (1/L) * integral_{T_R}^{T_L} k(T) dT = k((T_L + T_R)/2) * (T_L - T_R) / L.
        let pack = temp_dependent_pack(
            "oracle-linear-kt",
            vec![(285.0, 0.030), (315.0, 0.060)],
            vec![(285.0, 40_000.0), (315.0, 46_000.0)],
        );
        let l_m = 0.10;
        let t_l = 313.0;
        let t_r = 287.0;
        let layer = EnvelopeLayerSpec {
            name: "linear-kt-slab".to_string(),
            thickness_m: l_m,
            cells: 40,
            pack,
            conductivity_key: PropertyKey::new("local_conductivity", THERMAL_CONDUCTIVITY_DIMS),
            capacity_source: LayerHeatCapacitySource::VolumetricCapacity {
                key: PropertyKey::new("volumetric_capacity", VOLUMETRIC_CAPACITY_DIMS),
            },
            base_query: QueryPoint::new(),
            temperature_axis: Some(("temperature".to_string(), None)),
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        };

        let sol = solve_steady_layered_wall(
            std::slice::from_ref(&layer),
            1.0,
            WallFaceBoundary::Dirichlet { temperature_k: t_l },
            WallFaceBoundary::Dirichlet { temperature_k: t_r },
            &EnvelopeSolveConfig::default(),
            cx,
        )
        .expect("nonlinear k(T) steady solve");

        let t_avg = 0.5 * (t_l + t_r);
        let k_avg = 0.030 + 0.001 * (t_avg - 285.0);
        let q_kirchhoff = k_avg * (t_l - t_r) / l_m;
        let rel_err = (sol.indoor_flux_w_m2 - q_kirchhoff).abs() / q_kirchhoff;
        println!(
            "nonlinear_kt: iters={} q_num={:.9} q_kirchhoff={:.9} rel_err={:.3e} rel_bal={:.3e}",
            sol.nonlinear_iterations,
            sol.indoor_flux_w_m2,
            q_kirchhoff,
            rel_err,
            sol.relative_energy_balance_err
        );
        assert!(sol.nonlinear_iterations >= 2);
        assert!(rel_err < 1.0e-4, "finite-cell Kirchhoff error too large: {rel_err}");
        assert!(sol.relative_energy_balance_err < 1.0e-13);

        // Exceeding the pack's [285, 315] K validity domain must refuse cleanly.
        let err = solve_steady_layered_wall(
            &[layer],
            1.0,
            WallFaceBoundary::Dirichlet {
                temperature_k: 330.0,
            },
            WallFaceBoundary::Dirichlet { temperature_k: t_r },
            &EnvelopeSolveConfig::default(),
            cx,
        )
        .expect_err("out-of-domain temperature must refuse");
        assert!(
            matches!(err, BuildingEnvelopeError::MatDbRefused { .. }),
            "expected MatDbRefused, got {err:?}"
        );
    });
}

#[test]
fn layered_wall_steady_allows_k_only_pack_while_transient_refuses_missing_capacity() {
    with_cx(2026_1402_03, |cx| {
        let dry_q = QueryPoint::new().with("dry", 1.0).expect("dry query");
        let k_only_layer = EnvelopeLayerSpec {
            name: "k-only-xps".to_string(),
            thickness_m: 0.05,
            cells: 4,
            pack: constant_layer_pack("oracle-xps-k-only", 0.032, None),
            conductivity_key: PropertyKey::new("thermal_conductivity", THERMAL_CONDUCTIVITY_DIMS),
            capacity_source: LayerHeatCapacitySource::Auto,
            base_query: dry_q,
            temperature_axis: None,
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        };

        // Steady-state MUST succeed with k-only pack.
        let steady = solve_steady_layered_wall(
            std::slice::from_ref(&k_only_layer),
            2.0,
            WallFaceBoundary::Dirichlet {
                temperature_k: 295.0,
            },
            WallFaceBoundary::Dirichlet {
                temperature_k: 275.0,
            },
            &EnvelopeSolveConfig::default(),
            cx,
        )
        .expect("steady-state must succeed without heat capacity");
        assert!((steady.indoor_flux_w_m2 - (0.032 * 20.0 / 0.05)).abs() < 1.0e-12);

        // Transient MUST refuse with MissingHeatCapacityForTransient.
        let err = solve_transient_layered_wall(
            std::slice::from_ref(&k_only_layer),
            2.0,
            &[285.0; 4],
            10.0,
            5,
            |_| {
                (
                    WallFaceBoundary::Dirichlet {
                        temperature_k: 295.0,
                    },
                    WallFaceBoundary::Dirichlet {
                        temperature_k: 275.0,
                    },
                )
            },
            &EnvelopeSolveConfig::default(),
            cx,
        )
        .expect_err("transient must refuse pack lacking heat capacity");
        assert!(
            matches!(
                err,
                BuildingEnvelopeError::MissingHeatCapacityForTransient { .. }
            ),
            "expected MissingHeatCapacityForTransient, got {err:?}"
        );

        // Component construction must also refuse missing heat capacity.
        let comp_err = LayeredWallComponent::from_specs_at_reference(
            &[k_only_layer],
            2.0,
            8.0,
            25.0,
            290.0,
        )
        .expect_err("LayeredWallComponent must refuse missing heat capacity");
        assert!(matches!(
            comp_err,
            BuildingEnvelopeError::MissingHeatCapacityForTransient { .. }
        ));
    });
}

#[test]
fn layered_wall_transient_sdirk2_conservation_and_component_v1_conformance() {
    with_cx(2026_1402_04, |cx| {
        let dry_q = QueryPoint::new().with("dry", 1.0).expect("dry query");
        let curve_pack = temp_dependent_pack(
            "oracle-gypsum-curve",
            vec![(285.0, 0.150), (315.0, 0.156)],
            vec![(285.0, 610_000.0), (315.0, 650_000.0)],
        );
        let layers = vec![
            EnvelopeLayerSpec {
                name: "gypsum-curve".to_string(),
                thickness_m: 0.0128,
                cells: 4,
                pack: curve_pack,
                conductivity_key: PropertyKey::new("local_conductivity", THERMAL_CONDUCTIVITY_DIMS),
                capacity_source: LayerHeatCapacitySource::VolumetricCapacity {
                    key: PropertyKey::new("volumetric_capacity", VOLUMETRIC_CAPACITY_DIMS),
                },
                base_query: QueryPoint::new(),
                temperature_axis: Some(("temperature".to_string(), None)),
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.005,
            },
            EnvelopeLayerSpec {
                name: "concrete-mass".to_string(),
                thickness_m: 0.150,
                cells: 6,
                pack: constant_layer_pack("oracle-concrete", 1.88, Some((2240.0, 816.4))),
                conductivity_key: PropertyKey::new(
                    "thermal_conductivity",
                    THERMAL_CONDUCTIVITY_DIMS,
                ),
                capacity_source: LayerHeatCapacitySource::Auto,
                base_query: dry_q,
                temperature_axis: None,
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.0,
            },
        ];

        // 1. SDIRK2 transient integration with temperature-dependent k(T) & Cv(T).
        let sol = solve_transient_layered_wall(
            &layers,
            4.0,
            &[290.0; 10],
            60.0,
            60,
            |_| {
                (
                    WallFaceBoundary::Convective {
                        h_w_m2_k: 8.0,
                        ambient_temp_k: 310.0,
                    },
                    WallFaceBoundary::Convective {
                        h_w_m2_k: 25.0,
                        ambient_temp_k: 290.0,
                    },
                )
            },
            &EnvelopeSolveConfig::default(),
            cx,
        )
        .expect("SDIRK2 transient solve");

        println!(
            "sdirk2_transient: Q_in={:.2} J Q_out={:.2} J dU={:.2} J max_step_err={:.3e} cum_err={:.3e}",
            sol.cumulative_indoor_energy_j,
            sol.cumulative_outdoor_energy_j,
            sol.cumulative_stored_change_j,
            sol.max_step_relative_energy_err,
            sol.cumulative_relative_energy_err
        );
        assert!(sol.cumulative_stored_change_j > 1.0e5);
        assert!(sol.max_step_relative_energy_err < 1.0e-13);
        assert!(sol.cumulative_relative_energy_err < 1.0e-13);

        // 2. LayeredWallComponent passes full fs-ports Component v1 + PortTangent conformance.
        let comp = LayeredWallComponent::from_specs_at_reference(&layers, 4.0, 8.0, 25.0, 295.0)
            .expect("build LayeredWallComponent");
        let old = LayeredWallState::uniform(comp.cell_count(), 293.0).expect("state");
        let stale = LayeredWallState::uniform(comp.cell_count(), 286.0).expect("stale");
        let case = Case {
            state: &old,
            stale: &stale,
            dt_s: 30.0,
            inputs: &[308.0, 285.0],
        };
        let obs = check_component(&comp, &case, cx).expect("LayeredWallComponent conformance");
        assert!(matches!(obs, Observed::Stepped { .. }));
        check_port_tangent(&comp, &case, 1.0e-5, 1.0e-7, cx)
            .expect("LayeredWallComponent PortTangent JVP+VJP");
    });
}
