//! G1 analytic and G0 refusal coverage for matching-P1 thermal contact.
//!
//! The execution fixture is two disconnected tetrahedral slabs whose
//! coincident `x = 1 m` traces use distinct vertices.  The interface card
//! supplies `R'' = 0.1 m^2 K/W`; with unit area and two `L/(kA) = 0.1 K/W`
//! slab terms, the Level-A reference is exactly `0.3 K/W`.

mod support;

use fs_conduction::bc::{ThermalBc, ThermalBoundary, ThermalBoundaryBuilder};
use fs_conduction::field::ScalarField;
use fs_conduction::fixtures::{box_grid, on_box_face};
use fs_conduction::material::ConductivityModel;
use fs_conduction::mesh::ConductionMesh;
use fs_conduction::solve::{
    ConductionProblem, InitialGuess, LinearConfig, Nonlinearity, SolveConfig, StopRule, solve,
    solve_with_interfaces,
};
use fs_conduction::{
    AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS, AREA_SPECIFIC_THERMAL_RESISTANCE_PROPERTY,
    ConductionError, InterfaceFacePair, InterfaceResistance, InterfaceSurface,
    ResistanceUncertainty, ResistanceValueOrigin, SeriesThermalResistance, SlabTransportConstraint,
    ThermalInterfaces, ThermalResistanceTerm,
};
use fs_evidence::ValidityDomain;
use fs_matdb::{
    ClaimSet, InterfaceSystemCard, InterpolationPolicy, MaterialCard, MaterialStateId,
    PropertyClaim, PropertyKey, PropertyValue, Provenance, QueryPoint, SelectionPolicy,
    SurfaceSpec, SystemContext, UncertaintyModel,
};
use fs_qty::QuantitySpec;
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_rep_mesh::TetComplex;
use fs_vvreg::thermal_level_a::{
    ThermalLevelAAcceptance, ThermalLevelAKind, thermal_level_a_cases,
};
use support::with_cx;

const K: f64 = 10.0;
const T_HOT: f64 = 330.0;
const T_COLD: f64 = 300.0;
const AREA_SPECIFIC_RESISTANCE: f64 = 0.1;

fn config() -> SolveConfig {
    SolveConfig {
        nonlinearity: Nonlinearity::FixedPoint {
            relaxation: 1.0,
            max_backtracks: 8,
        },
        stop: StopRule {
            residual_rtol: 1e-11,
            residual_atol: 1e-24,
            step_atol: 0.0,
            max_iterations: 12,
        },
        linear: LinearConfig {
            tolerance: 1e-13,
            max_iterations: 60_000,
            restart: 60,
        },
        initial: InitialGuess::DirichletMean,
    }
}

fn surface(material: &str, texture: &str) -> SurfaceSpec {
    SurfaceSpec {
        material: MaterialStateId {
            chemistry: material.to_string(),
            phase: "solid".to_string(),
            process: "as-fixtured".to_string(),
            revision: 0,
        },
        texture_frame: texture.to_string(),
    }
}

fn contact_card(uncertainty: UncertaintyModel) -> InterfaceSystemCard {
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new(
                AREA_SPECIFIC_THERMAL_RESISTANCE_PROPERTY,
                AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS,
            ),
            value: PropertyValue::Scalar {
                value: AREA_SPECIFIC_RESISTANCE,
                dims: AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS,
            },
            validity: ValidityDomain::unconstrained(),
            uncertainty,
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            observations: Vec::new(),
            provenance: Provenance {
                source: "G1 two-slab declared contact fixture".to_string(),
                license: "internal-test-use".to_string(),
                artifact: None,
            },
        })
        .expect("contact resistance claim inserts");
    InterfaceSystemCard::assemble(
        surface("solid-a", "interface-normal-plus-x"),
        surface("solid-b", "interface-normal-minus-x"),
        SystemContext {
            medium: "dry".to_string(),
            third_body: Some("declared-contact-layer".to_string()),
            environment: "vacuum".to_string(),
            history: "unaged".to_string(),
        },
        claims,
        Vec::new(),
    )
    .expect("interface card assembles")
}

fn empty_contact_card() -> InterfaceSystemCard {
    InterfaceSystemCard::assemble(
        surface("solid-a", "interface-normal-plus-x"),
        surface("solid-b", "interface-normal-minus-x"),
        SystemContext {
            medium: "dry".to_string(),
            third_body: Some("declared-contact-layer".to_string()),
            environment: "vacuum".to_string(),
            history: "unaged".to_string(),
        },
        ClaimSet::new(),
        Vec::new(),
    )
    .expect("empty interface card is structurally valid")
}

fn bulk_conductivity_card(
    conductivity_w_per_mk: f64,
    lower_temperature_k: f64,
    upper_temperature_k: f64,
) -> (MaterialCard, PropertyKey) {
    let property = PropertyKey::with_quantity(
        "thermal-conductivity",
        QuantitySpec::semantic(SemanticType::new(
            QuantityKind::ThermalConductivity,
            ValueForm::Static,
        )),
    );
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(PropertyClaim {
            key: property.clone(),
            value: PropertyValue::Scalar {
                value: conductivity_w_per_mk,
                dims: fs_conduction::CONDUCTIVITY_DIMS,
            },
            validity: ValidityDomain::unconstrained().with(
                "T",
                lower_temperature_k,
                upper_temperature_k,
            ),
            uncertainty: UncertaintyModel::HalfWidth {
                half_width: 0.25,
                confidence: 0.95,
            },
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            observations: Vec::new(),
            provenance: Provenance {
                source: "G0 source-card slab fixture".to_string(),
                license: "internal-test-use".to_string(),
                artifact: None,
            },
        })
        .expect("bulk conductivity claim inserts");
    (
        MaterialCard::assemble(
            MaterialStateId {
                chemistry: "fixture-conductivity".to_string(),
                phase: "solid".to_string(),
                process: "source-card-slab".to_string(),
                revision: 0,
            },
            claims,
            Vec::new(),
        )
        .expect("bulk conductivity card assembles"),
        property,
    )
}

fn slab_chain_mesh(n: usize, slab_count: usize) -> (ConductionMesh, usize) {
    assert!(
        slab_count > 0,
        "a slab chain must contain at least one slab"
    );
    let mut tets = Vec::new();
    let mut positions = Vec::new();
    let mut vertices_per_slab = 0usize;
    for slab in 0..slab_count {
        let (complex, slab_positions) = box_grid([n, n, n], [1.0, 1.0, 1.0]);
        if slab == 0 {
            vertices_per_slab = slab_positions.len();
        } else {
            assert_eq!(
                slab_positions.len(),
                vertices_per_slab,
                "identical box-grid inputs must have identical vertex counts"
            );
        }
        let offset =
            u32::try_from(positions.len()).expect("fixture vertex count fits in a u32 index");
        tets.extend(
            complex
                .tets
                .into_iter()
                .map(|tet| tet.map(|vertex| vertex + offset)),
        );
        positions.extend(
            slab_positions
                .into_iter()
                .map(|[x, y, z]| [x + slab as f64, y, z]),
        );
    }
    let complex = TetComplex::from_tets(positions.len(), tets);
    (
        ConductionMesh::new(complex, positions).expect("slab-chain mesh"),
        vertices_per_slab,
    )
}

fn two_slab_mesh(n: usize) -> (ConductionMesh, usize) {
    slab_chain_mesh(n, 2)
}

fn two_tet_contact_mesh() -> ConductionMesh {
    let positions = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    ConductionMesh::new(
        TetComplex::from_tets(positions.len(), vec![[0, 1, 2, 3], [4, 5, 6, 7]]),
        positions,
    )
    .expect("two-tet matching-contact mesh")
}

#[test]
fn g0_region_owned_lowering_splits_only_cross_region_traces() {
    let positions = vec![
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ];
    let complex = TetComplex::from_tets(5, vec![[0, 1, 2, 3], [0, 2, 1, 4]]);

    let conformal = ConductionMesh::new(complex.clone(), positions.clone()).expect("conformal");
    assert!(
        ThermalInterfaces::coincident_face_pairs(&conformal)
            .expect("conformal candidate scan")
            .is_empty(),
        "a welded shared face cannot carry a temperature jump"
    );

    let split = ConductionMesh::new_region_owned(complex.clone(), positions.clone(), &[10, 20])
        .expect("two region-owned traces");
    assert_eq!(split.element_count(), conformal.element_count());
    assert_eq!(
        split.vertex_count(),
        8,
        "the three interface vertices split"
    );
    assert_eq!(
        split.total_volume().to_bits(),
        conformal.total_volume().to_bits(),
        "trace ownership changes topology, not geometry"
    );
    let pairs = ThermalInterfaces::coincident_face_pairs(&split).expect("split candidate scan");
    assert_eq!(pairs.len(), 1, "the shared face becomes one contact pair");
    let pair = pairs[0];
    let a = &split.boundary()[pair.side_a];
    let b = &split.boundary()[pair.side_b];
    assert_ne!(a.vertices, b.vertices, "the two traces own distinct DOFs");
    let mut owners = [a.element, b.element];
    owners.sort_unstable();
    assert_eq!(owners, [0, 1], "each region owns one side of the trace");
    let normal_dot = a.outward_normal[0] * b.outward_normal[0]
        + a.outward_normal[1] * b.outward_normal[1]
        + a.outward_normal[2] * b.outward_normal[2];
    assert!(
        normal_dot < -0.999_999,
        "contact normals must oppose: {normal_dot}"
    );

    let same_region = ConductionMesh::new_region_owned(complex, positions, &[10, 10])
        .expect("same-region neighbors stay conforming");
    assert_eq!(same_region.vertex_count(), 5);
    assert!(
        ThermalInterfaces::coincident_face_pairs(&same_region)
            .expect("same-region candidate scan")
            .is_empty()
    );
}

#[test]
fn g0_region_owned_lowering_refuses_label_length_mismatch() {
    let positions = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let error = ConductionMesh::new_region_owned(
        TetComplex::from_tets(4, vec![[0, 1, 2, 3]]),
        positions,
        &[],
    )
    .expect_err("one region id is required per tet");
    assert!(matches!(
        error,
        ConductionError::FieldLength {
            field: "region-of-element vector",
            expected: 1,
            found: 0,
        }
    ));
}

#[test]
fn g0_conduction_mesh_refuses_out_of_range_vertex_without_panicking() {
    let positions = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let error = ConductionMesh::new(TetComplex::from_tets(4, vec![[0, 1, 2, 4]]), positions)
        .expect_err("an out-of-range vertex must be a typed refusal");
    match error {
        ConductionError::Mesh { what, fix } => {
            assert!(what.contains("tet 0 references vertex 4"), "{what}");
            assert!(fix.contains("in-range vertex indices"), "{fix}");
        }
        other => panic!("unexpected refusal: {other}"),
    }
}

fn coincident_base_tet_mesh(apex_heights: &[f64]) -> ConductionMesh {
    assert!(
        apex_heights.len() >= 2,
        "the refusal fixture needs at least two coincident traces"
    );
    let mut positions = Vec::with_capacity(4 * apex_heights.len());
    let mut tets = Vec::with_capacity(apex_heights.len());
    for &height in apex_heights {
        let offset = u32::try_from(positions.len()).expect("fixture vertex count fits u32");
        positions.extend([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, height],
        ]);
        tets.push([offset, offset + 1, offset + 2, offset + 3]);
    }
    ConductionMesh::new(TetComplex::from_tets(positions.len(), tets), positions)
        .expect("coincident-base tetrahedra remain individually nondegenerate")
}

fn outer_boundary(mesh: &ConductionMesh, cold_x: f64) -> ThermalBoundary {
    ThermalBoundaryBuilder::new(mesh)
        .region(
            "hot",
            |face| on_box_face(face.centroid[0], 0.0),
            ThermalBc::dirichlet(T_HOT).expect("hot condition"),
        )
        .expect("hot boundary")
        .region(
            "cold",
            |face| on_box_face(face.centroid[0], cold_x),
            ThermalBc::dirichlet(T_COLD).expect("cold condition"),
        )
        .expect("cold boundary")
        .adiabatic_remainder()
        .finish()
        .expect("complete boundary partition")
}

fn boundary(mesh: &ConductionMesh) -> ThermalBoundary {
    outer_boundary(mesh, 2.0)
}

fn boundary_with_occupied_interface(mesh: &ConductionMesh) -> ThermalBoundary {
    ThermalBoundaryBuilder::new(mesh)
        .region(
            "hot",
            |face| on_box_face(face.centroid[0], 0.0),
            ThermalBc::dirichlet(T_HOT).expect("hot condition"),
        )
        .expect("hot boundary")
        .region(
            "cold",
            |face| on_box_face(face.centroid[0], 2.0),
            ThermalBc::dirichlet(T_COLD).expect("cold condition"),
        )
        .expect("cold boundary")
        .region(
            "occupied-contact",
            |face| on_box_face(face.centroid[0], 1.0),
            ThermalBc::neumann(0.0).expect("zero-flux condition"),
        )
        .expect("occupied interface boundary")
        .adiabatic_remainder()
        .finish()
        .expect("complete occupied-interface boundary")
}

fn adiabatic_boundary(mesh: &ConductionMesh) -> ThermalBoundary {
    ThermalBoundaryBuilder::new(mesh)
        .adiabatic_remainder()
        .finish()
        .expect("explicit all-adiabatic boundary")
}

fn resistance(card: &InterfaceSystemCard) -> InterfaceResistance {
    InterfaceResistance::from_card(
        "bondline",
        card,
        &QueryPoint::new(),
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("contact resistance query")
}

fn oriented_pairs(mesh: &ConductionMesh) -> Vec<InterfaceFacePair> {
    ThermalInterfaces::coincident_face_pairs(mesh)
        .expect("coincident pairs")
        .into_iter()
        .map(|pair| {
            if mesh.boundary()[pair.side_a].outward_normal[0] > 0.0 {
                pair
            } else {
                InterfaceFacePair {
                    side_a: pair.side_b,
                    side_b: pair.side_a,
                }
            }
        })
        .collect()
}

fn oriented_pairs_at_x(mesh: &ConductionMesh, x: f64) -> Vec<InterfaceFacePair> {
    oriented_pairs(mesh)
        .into_iter()
        .filter(|pair| on_box_face(mesh.boundary()[pair.side_a].centroid[0], x))
        .collect()
}

fn solve_contact_fixture(
    mesh: &ConductionMesh,
    boundary: &ThermalBoundary,
    interfaces: &ThermalInterfaces,
) -> fs_conduction::ConductionSolution {
    let material = ConductivityModel::isotropic_declared(K).expect("material");
    let source = ScalarField::Uniform(0.0);
    with_cx(|cx| {
        solve_with_interfaces(
            cx,
            ConductionProblem {
                element_materials: None,
                mesh,
                boundary,
                material: &material,
                source: &source,
            },
            interfaces,
            config(),
        )
        .expect("contact solve")
    })
}

fn binding_validation_error(
    mesh: &ConductionMesh,
    boundary: &ThermalBoundary,
    interfaces: &ThermalInterfaces,
) -> ConductionError {
    let material = ConductivityModel::isotropic_declared(K).expect("material");
    let source = ScalarField::Uniform(0.0);
    let temperature = vec![0.5 * (T_HOT + T_COLD); mesh.vertex_count()];
    with_cx(|cx| {
        match fs_conduction::assemble_operator_with_interfaces(
            cx,
            mesh,
            boundary,
            &material,
            &source,
            &temperature,
            interfaces,
        ) {
            Err(error) => error,
            Ok(_) => panic!("the changed mesh/boundary binding must refuse before assembly"),
        }
    })
}

fn assert_interface_refusal(error: ConductionError, expected_interface: &str, expected_what: &str) {
    match error {
        ConductionError::Interface {
            interface,
            what,
            fix,
        } => {
            assert_eq!(interface, expected_interface);
            assert!(
                what.contains(expected_what),
                "expected diagnosis containing {expected_what:?}, got {what:?}"
            );
            assert!(
                !fix.trim().is_empty(),
                "an interface refusal must retain an actionable fix"
            );
        }
        other => panic!("expected a typed interface refusal, got {other:?}"),
    }
}

fn level_a_contact_reference() -> (&'static fs_vvreg::thermal_level_a::ThermalLevelACase, f64) {
    let case = thermal_level_a_cases()
        .iter()
        .find(|case| case.id == "thermal-a-contact-series")
        .expect("Level-A contact row");
    assert_eq!(case.kind, ThermalLevelAKind::AnalyticReference);
    assert_eq!(case.metric, "thermal-resistance");
    (case, case.reference_value_si)
}

fn level_a_tolerance_error_and_limit(
    case: &fs_vvreg::thermal_level_a::ThermalLevelACase,
    observed: f64,
) -> (f64, f64) {
    let ThermalLevelAAcceptance::Tolerance { atol, rtol } = case.acceptance else {
        panic!("the Level-A contact row must retain a numerical tolerance");
    };
    let error = (observed - case.reference_value_si).abs();
    let limit = atol + rtol * case.reference_value_si.abs();
    assert!(
        atol.is_finite() && atol >= 0.0 && rtol.is_finite() && rtol >= 0.0,
        "the registry tolerance itself must be finite and non-negative"
    );
    assert!(
        limit.is_finite() && limit > 0.0,
        "the registry row must expose a non-vacuous positive comparison limit"
    );
    (error, limit)
}

#[test]
fn two_slab_contact_matches_level_a_series_and_retains_receipt() {
    let (mesh, left_vertex_count) = two_slab_mesh(4);
    let boundary = boundary(&mesh);
    let card = contact_card(UncertaintyModel::HalfWidth {
        half_width: 0.01,
        confidence: 0.95,
    });
    let resistance = resistance(&card);
    let card_identity = card.content_hash();
    let receipt_identity = resistance.receipt().content_hash();
    card.claims()
        .verify_receipt(resistance.receipt())
        .expect("retained property receipt replays");
    let interface = InterfaceSurface::new("bondline", oriented_pairs(&mesh), resistance.clone())
        .expect("interface surface");
    let interfaces = ThermalInterfaces::new(&mesh, &boundary, vec![interface])
        .expect("complete interface binding");
    assert_eq!(interfaces.surface_count(), 1);
    let solution = solve_contact_fixture(&mesh, &boundary, &interfaces);

    let mut max_error = 0.0f64;
    for (vertex, &point) in mesh.positions().iter().enumerate() {
        let exact = if vertex < left_vertex_count {
            T_HOT - 10.0 * point[0]
        } else {
            320.0 - 10.0 * point[0]
        };
        max_error = max_error.max((solution.temperature[vertex] - exact).abs());
    }
    assert!(
        max_error < 1e-8,
        "piecewise linear two-slab profile should be round-off exact; max error={max_error:e} K"
    );

    let flux = solution
        .report
        .interface_fluxes
        .first()
        .expect("one interface flux");
    assert_eq!(solution.report.interface_fluxes.len(), 1);
    assert_eq!(flux.interface, "bondline");
    assert!((flux.area_m2 - 1.0).abs() < 1e-14);
    assert!((flux.conductance_w_per_k - 10.0).abs() < 1e-12);
    assert!((flux.mean_jump_k - 10.0).abs() < 1e-8);
    assert!((flux.heat_rate_a_to_b_w - 100.0).abs() < 1e-7);
    assert_eq!(flux.card_identity, card_identity);
    assert_eq!(flux.receipt.content_hash(), receipt_identity);
    card.claims()
        .verify_receipt(&flux.receipt)
        .expect("reported receipt replays");
    let (level_a_case, reference) = level_a_contact_reference();
    let solved_resistance = (T_HOT - T_COLD) / flux.heat_rate_a_to_b_w;
    let (level_a_error, level_a_limit) =
        level_a_tolerance_error_and_limit(level_a_case, solved_resistance);
    assert!(
        level_a_error <= level_a_limit,
        "solve-derived resistance {solved_resistance:.16e} K/W differs from the \
         Level-A reference {reference:.16e} K/W by {level_a_error:.16e}, above \
         the registry limit {level_a_limit:.16e}"
    );

    let slab_a = ThermalResistanceTerm::slab(
        "slab-a",
        1.0,
        K,
        1.0,
        ResistanceUncertainty::HalfWidth {
            half_width: 0.0,
            confidence: 0.99,
        },
        "exact G1 fixture input",
    )
    .expect("slab-a term");
    let slab_b = ThermalResistanceTerm::slab(
        "slab-b",
        1.0,
        K,
        1.0,
        ResistanceUncertainty::HalfWidth {
            half_width: 0.0,
            confidence: 0.99,
        },
        "exact G1 fixture input",
    )
    .expect("slab-b term");
    let contact = resistance
        .term_for_area("bondline", flux.area_m2)
        .expect("contact term");
    let series =
        SeriesThermalResistance::new(vec![slab_b.clone(), contact.clone(), slab_a.clone()])
            .expect("series budget");
    assert!(
        (series.budget().value_k_per_w - reference).abs() <= f64::EPSILON,
        "the auxiliary three-term arithmetic budget must stay within one \
         absolute f64::EPSILON of the Level-A decimal reference"
    );
    assert_eq!(series.budget().complete_half_width_k_per_w(), Some(0.01));
    assert_eq!(series.budget().confidence_floor, Some(0.95));
    assert!(series.budget().unbounded_terms.is_empty());

    let permuted = SeriesThermalResistance::new(vec![contact, slab_a, slab_b])
        .expect("permuted series budget");
    assert_eq!(series, permuted, "input permutation must not move a bit");

    println!(
        "{{\"suite\":\"fs-conduction/contact\",\"case\":\"two-slab-series\",\
         \"level_a_case_id\":\"thermal-a-contact-series\",\"verdict\":\"pass\",\
         \"authority\":\"executed-matching-p1-interface-not-retained-registry-receipt\",\
         \"detail\":\"R_solved={solved_resistance:.16e} K/W; \
         R_budget={:.16e} K/W; max_nodal_error={max_error:.16e} K; \
         interface_heat_rate={:.16e} W; card_identity={card_identity}; receipt_identity={receipt_identity}\"}}",
        series.budget().value_k_per_w,
        flux.heat_rate_a_to_b_w,
    );
}

#[test]
fn mean_temperature_contact_equilibrium_preserves_jump_without_a_thermostat() {
    use fs_conduction::solve::{MeanTemperatureConfig, solve_mean_temperature_with_interfaces};
    let (mesh, split) = two_slab_mesh(2);
    let boundary = ThermalBoundaryBuilder::new(&mesh)
        .region(
            "out",
            |f| on_box_face(f.centroid[0], 0.0),
            ThermalBc::neumann(100.0).unwrap(),
        )
        .unwrap()
        .region(
            "in",
            |f| on_box_face(f.centroid[0], 2.0),
            ThermalBc::neumann(-100.0).unwrap(),
        )
        .unwrap()
        .adiabatic_remainder()
        .finish()
        .unwrap();
    let card = contact_card(UncertaintyModel::Unstated);
    let interfaces = ThermalInterfaces::new(
        &mesh,
        &boundary,
        vec![InterfaceSurface::new("bondline", oriented_pairs(&mesh), resistance(&card)).unwrap()],
    )
    .unwrap();
    let material = ConductivityModel::isotropic_declared(K).unwrap();
    let source = ScalarField::Uniform(0.0);
    let problem = ConductionProblem {
        mesh: &mesh,
        boundary: &boundary,
        material: &material,
        element_materials: None,
        source: &source,
    };
    for mean in [315.0, 615.0] {
        let solve = || {
            with_cx(|cx| {
                solve_mean_temperature_with_interfaces(
                    cx,
                    problem,
                    &interfaces,
                    mean,
                    MeanTemperatureConfig::default(),
                )
                .unwrap()
            })
        };
        let solution = solve();
        for (i, (position, &actual)) in mesh
            .positions()
            .iter()
            .zip(&solution.temperature)
            .enumerate()
        {
            let expected = mean - 15.0 + 10.0 * position[0] + if i < split { 0.0 } else { 10.0 };
            assert!(
                (actual - expected).abs() < 1e-7,
                "{actual} versus {expected}"
            );
        }
        assert_eq!(solution.report.free_dofs, mesh.vertex_count());
        assert_eq!(solution.report.energy.dirichlet_in_w, 0.0);
        assert!(solution.report.energy.closure_w.abs() < 1e-10);
        assert!(solution.report.final_residual <= solution.report.residual_threshold);
        let contact = &solution.report.interface_fluxes[0];
        assert!((contact.heat_rate_a_to_b_w + 100.0).abs() < 1e-7);
        assert!((contact.mean_jump_k + 10.0).abs() < 1e-8);
        assert_eq!(contact.receipt, resistance(&card).receipt().clone());
        assert_eq!(solution, solve());
    }
    // Global heat compatibility still applies even with a generous residual
    // allowance. Internal contact transfer cannot absorb net supplied power.
    let heating = ScalarField::Uniform(1.0);
    let error = with_cx(|cx| {
        solve_mean_temperature_with_interfaces(
            cx,
            ConductionProblem {
                source: &heating,
                ..problem
            },
            &interfaces,
            315.0,
            MeanTemperatureConfig {
                residual_atol_w: 1e6,
                ..Default::default()
            },
        )
        .unwrap_err()
    });
    assert!(error.to_string().contains("no steady heat balance"));
}

#[test]
fn mean_temperature_nonlinear_contact_matches_piecewise_manufactured_heat() {
    use fs_conduction::solve::{
        MeanTemperatureNewtonConfig, solve_mean_temperature_newton_with_interfaces,
    };
    let (mesh, split) = two_slab_mesh(2);
    // k(T)=T/100, T_a=280+20*x, T_b=306+(60/3.06)*(x-1).
    // The shared flux is -60 W/m2, so R''=0.1 gives T_a-T_b=-6 K.
    // In each slab, -div(k grad(T))=-slope^2/100 exactly.
    let right_slope = 60.0 / 3.06;
    let right_end = 306.0 + right_slope;
    let boundary = ThermalBoundaryBuilder::new(&mesh)
        .region(
            "left",
            |f| on_box_face(f.centroid[0], 0.0),
            ThermalBc::neumann(56.0).unwrap(),
        )
        .unwrap()
        .region(
            "right",
            |f| on_box_face(f.centroid[0], 2.0),
            ThermalBc::neumann(-right_end * right_slope / 100.0).unwrap(),
        )
        .unwrap()
        .adiabatic_remainder()
        .finish()
        .unwrap();
    let card = contact_card(UncertaintyModel::Unstated);
    let interfaces = ThermalInterfaces::new(
        &mesh,
        &boundary,
        vec![InterfaceSurface::new("bondline", oriented_pairs(&mesh), resistance(&card)).unwrap()],
    )
    .unwrap();
    let material = ConductivityModel::isotropic(
        fs_conduction::ConductivityTable::declared_curve(vec![(250.0, 2.5), (400.0, 4.0)]).unwrap(),
    );
    let source = ScalarField::Nodal(
        (0..mesh.vertex_count())
            .map(|i| {
                if i < split {
                    -4.0
                } else {
                    -right_slope * right_slope / 100.0
                }
            })
            .collect(),
    );
    let mean = 0.5 * (290.0 + 306.0 + 0.5 * right_slope);
    let problem = ConductionProblem {
        mesh: &mesh,
        boundary: &boundary,
        material: &material,
        element_materials: None,
        source: &source,
    };
    let solution = with_cx(|cx| {
        solve_mean_temperature_newton_with_interfaces(
            cx,
            problem,
            &interfaces,
            mean,
            MeanTemperatureNewtonConfig::default(),
        )
        .unwrap()
    });
    for (i, (position, &actual)) in mesh
        .positions()
        .iter()
        .zip(&solution.temperature)
        .enumerate()
    {
        let expected = if i < split {
            280.0 + 20.0 * position[0]
        } else {
            306.0 + right_slope * (position[0] - 1.0)
        };
        assert!(
            (actual - expected).abs() < 2e-7,
            "{actual} versus {expected}"
        );
    }
    let measured_mean = mesh
        .complex()
        .tets
        .iter()
        .enumerate()
        .map(|(e, tet)| {
            mesh.element_volume(e)
                * tet
                    .iter()
                    .map(|&v| solution.temperature[v as usize] / 4.0)
                    .sum::<f64>()
        })
        .sum::<f64>()
        / mesh.total_volume();
    assert!((measured_mean - mean).abs() < 1e-10);
    assert_eq!(solution.report.energy.dirichlet_in_w, 0.0);
    assert!(solution.report.energy.closure_w.abs() < 1e-10);
    assert!((solution.report.interface_fluxes[0].heat_rate_a_to_b_w + 60.0).abs() < 1e-7);
    assert!(solution.report.final_residual <= solution.report.residual_threshold);
    assert!(solution.report.iterations > 1);
}

#[test]
fn missing_interface_card_and_missing_binding_refuse_typed() {
    let missing = InterfaceResistance::from_card(
        "bondline",
        &empty_contact_card(),
        &QueryPoint::new(),
        SelectionPolicy::SingleClaimOnly,
    )
    .expect_err("a missing contact-resistance claim must refuse");
    assert!(matches!(
        missing,
        ConductionError::Interface { ref interface, .. } if interface == "bondline"
    ));

    let (mesh, _) = two_slab_mesh(1);
    let boundary = boundary(&mesh);
    let material = ConductivityModel::isotropic_declared(K).expect("material");
    let source = ScalarField::Uniform(0.0);
    let refusal = || {
        with_cx(|cx| {
            solve(
                cx,
                ConductionProblem {
                    element_materials: None,
                    mesh: &mesh,
                    boundary: &boundary,
                    material: &material,
                    source: &source,
                },
                config(),
            )
            .expect_err("coincident traces without an interface binding must refuse")
        })
    };
    let error = refusal();
    assert!(matches!(
        error,
        ConductionError::Interface { ref interface, .. } if interface == "<undeclared>"
    ));
    assert_eq!(error.rule(), "conduction-interface");
    // The mesh keeps its coincident pairs after the first scan: a second solve
    // refuses the same way, and the kept pairs equal a fresh mesh's scan.
    assert_eq!(format!("{:?}", refusal()), format!("{error:?}"));
    let (fresh, _) = two_slab_mesh(1);
    assert_eq!(
        ThermalInterfaces::coincident_face_pairs(&mesh).expect("kept pairs"),
        ThermalInterfaces::coincident_face_pairs(&fresh).expect("scanned pairs")
    );
}

#[test]
fn surface_declaration_and_binding_guards_each_refuse_their_own_defect() {
    let card = contact_card(UncertaintyModel::Unstated);
    let declared = resistance(&card);
    let (mesh, _) = two_slab_mesh(1);
    let boundary = boundary(&mesh);
    let pairs = oriented_pairs(&mesh);
    let pair = pairs[0];

    assert_interface_refusal(
        InterfaceSurface::new("   ", vec![pair], declared.clone())
            .expect_err("a blank interface name must refuse"),
        "<unnamed>",
        "name is blank",
    );
    assert_interface_refusal(
        InterfaceSurface::new("empty", Vec::new(), declared.clone())
            .expect_err("an empty interface surface must refuse"),
        "empty",
        "has no paired faces",
    );

    let duplicate_name = ThermalInterfaces::new(
        &mesh,
        &boundary,
        vec![
            InterfaceSurface::new("duplicate", vec![pair], declared.clone())
                .expect("first declaration"),
            InterfaceSurface::new("duplicate", vec![pair], declared.clone())
                .expect("second declaration"),
        ],
    )
    .expect_err("one semantic interface name cannot identify two surfaces");
    assert_interface_refusal(duplicate_name, "duplicate", "surface name is duplicated");

    let duplicate_pair = ThermalInterfaces::new(
        &mesh,
        &boundary,
        vec![
            InterfaceSurface::new("alpha", vec![pair], declared.clone())
                .expect("first pair declaration"),
            InterfaceSurface::new("beta", vec![pair], declared.clone())
                .expect("second pair declaration"),
        ],
    )
    .expect_err("one geometric face pair cannot be bound twice");
    assert_interface_refusal(duplicate_pair, "beta", "was bound more than once");

    let outside = ThermalInterfaces::new(
        &mesh,
        &boundary,
        vec![
            InterfaceSurface::new(
                "outside",
                vec![InterfaceFacePair {
                    side_a: mesh.boundary().len(),
                    side_b: pair.side_b,
                }],
                declared.clone(),
            )
            .expect("range validation belongs to mesh binding"),
        ],
    )
    .expect_err("an out-of-range boundary slot must refuse");
    assert_interface_refusal(outside, "outside", "is outside the");

    let self_pair = ThermalInterfaces::new(
        &mesh,
        &boundary,
        vec![
            InterfaceSurface::new(
                "self-pair",
                vec![InterfaceFacePair {
                    side_a: pair.side_a,
                    side_b: pair.side_a,
                }],
                declared.clone(),
            )
            .expect("self-pair validation belongs to mesh binding"),
        ],
    )
    .expect_err("a face cannot transfer heat to itself");
    assert_interface_refusal(self_pair, "self-pair", "is paired with itself");

    let hot_face = mesh
        .boundary()
        .iter()
        .position(|face| on_box_face(face.centroid[0], 0.0))
        .expect("the slab has a hot exterior face");
    let noncoincident = ThermalInterfaces::new(
        &mesh,
        &boundary,
        vec![
            InterfaceSurface::new(
                "noncoincident",
                vec![InterfaceFacePair {
                    side_a: pair.side_a,
                    side_b: hot_face,
                }],
                declared.clone(),
            )
            .expect("coincidence validation belongs to mesh binding"),
        ],
    )
    .expect_err("unrelated exterior faces cannot form a contact pair");
    assert_interface_refusal(noncoincident, "noncoincident", "is not exactly coincident");

    let occupied = ThermalInterfaces::new(
        &mesh,
        &boundary_with_occupied_interface(&mesh),
        vec![
            InterfaceSurface::new("occupied", pairs, declared)
                .expect("complete occupied interface declaration"),
        ],
    )
    .expect_err("an interface face cannot also carry an external boundary row");
    assert_interface_refusal(
        occupied,
        "occupied",
        "also carries an external boundary condition",
    );
}

#[test]
fn coincident_geometry_refuses_nonopposing_and_multi_owner_traces() {
    let same_side = coincident_base_tet_mesh(&[1.0, 2.0]);
    assert_interface_refusal(
        ThermalInterfaces::coincident_face_pairs(&same_side)
            .expect_err("same-side coincident traces have nonopposing normals"),
        "<geometry>",
        "do not have opposing normals",
    );

    let three_owner = coincident_base_tet_mesh(&[-1.0, 1.0, 2.0]);
    assert_interface_refusal(
        ThermalInterfaces::coincident_face_pairs(&three_owner)
            .expect_err("three boundary traces cannot own one geometric triangle"),
        "<geometry>",
        "3 boundary faces share one exact geometric triangle",
    );
}

#[test]
fn unstated_uncertainty_stays_incomplete() {
    let card = contact_card(UncertaintyModel::Unstated);
    let term = resistance(&card)
        .term_for_area("bondline", 1.0)
        .expect("contact term");
    let series = SeriesThermalResistance::new(vec![term]).expect("series budget");
    assert_eq!(series.budget().stated_half_width_k_per_w, 0.0);
    assert_eq!(series.budget().confidence_floor, None);
    assert_eq!(series.budget().unbounded_terms, ["bondline"]);
    assert_eq!(series.budget().complete_half_width_k_per_w(), None);
}

#[test]
fn series_uncertainty_overflow_refuses() {
    let term = |name| {
        ThermalResistanceTerm::declared(
            name,
            1.0,
            ResistanceUncertainty::HalfWidth {
                half_width: f64::MAX,
                confidence: 0.95,
            },
            "overflow refusal fixture",
        )
        .expect("individual term remains finite")
    };
    let error = SeriesThermalResistance::new(vec![term("a"), term("b")])
        .expect_err("the aggregate uncertainty band must remain finite");
    assert!(matches!(error, ConductionError::Interface { .. }));
    assert_eq!(error.rule(), "conduction-interface");
}

#[test]
fn a_bound_interface_refuses_a_different_face_set() {
    let card = contact_card(UncertaintyModel::Unstated);
    let (coarse_mesh, _) = two_slab_mesh(1);
    let coarse_boundary = boundary(&coarse_mesh);
    let interface =
        InterfaceSurface::new("bondline", oriented_pairs(&coarse_mesh), resistance(&card))
            .expect("coarse interface surface");
    let interfaces = ThermalInterfaces::new(&coarse_mesh, &coarse_boundary, vec![interface])
        .expect("coarse interface binding");

    let (fine_mesh, _) = two_slab_mesh(2);
    let fine_boundary = boundary(&fine_mesh);
    assert_interface_refusal(
        binding_validation_error(&fine_mesh, &fine_boundary, &interfaces),
        "<binding>",
        "face set does not match",
    );
}

#[test]
fn a_bound_interface_refuses_a_changed_boundary_condition() {
    let card = contact_card(UncertaintyModel::Unstated);
    let (mesh, _) = two_slab_mesh(1);
    let interfaces = ThermalInterfaces::new(
        &mesh,
        &boundary(&mesh),
        vec![
            InterfaceSurface::new("bondline", oriented_pairs(&mesh), resistance(&card))
                .expect("interface surface"),
        ],
    )
    .expect("interface binding");

    assert_interface_refusal(
        binding_validation_error(&mesh, &boundary_with_occupied_interface(&mesh), &interfaces),
        "bondline",
        "now carries an external boundary condition",
    );
}

#[test]
fn a_bound_interface_refuses_a_changed_exact_vertex_correspondence() {
    let card = contact_card(UncertaintyModel::Unstated);
    let mesh = two_tet_contact_mesh();
    let original_pairs =
        ThermalInterfaces::coincident_face_pairs(&mesh).expect("one coincident face pair");
    assert_eq!(original_pairs.len(), 1);
    let pair = original_pairs[0];
    let interfaces = ThermalInterfaces::new(
        &mesh,
        &adiabatic_boundary(&mesh),
        vec![
            InterfaceSurface::new("bondline", original_pairs.clone(), resistance(&card))
                .expect("interface surface"),
        ],
    )
    .expect("interface binding");

    let mut changed_positions = mesh.positions().to_vec();
    let side_b_vertices = mesh.boundary()[pair.side_b]
        .vertices
        .map(|vertex| vertex as usize);
    changed_positions.swap(side_b_vertices[0], side_b_vertices[1]);
    let changed_mesh = ConductionMesh::new(mesh.complex().clone(), changed_positions)
        .expect("swapping two face coordinates preserves nondegenerate tetrahedra");
    assert_eq!(
        ThermalInterfaces::coincident_face_pairs(&changed_mesh).expect("same face-pair slots"),
        original_pairs,
        "the fixture must isolate vertex correspondence rather than face-set drift"
    );
    assert_eq!(
        changed_mesh.boundary()[pair.side_a].area.to_bits(),
        mesh.boundary()[pair.side_a].area.to_bits(),
        "the fixture must isolate correspondence rather than area drift"
    );

    assert_interface_refusal(
        binding_validation_error(
            &changed_mesh,
            &adiabatic_boundary(&changed_mesh),
            &interfaces,
        ),
        "bondline",
        "changed after binding",
    );
}

// ---------------------------------------------------------------------------
// Why `matching_vertices`' non-unique-correspondence refusal has no test.
//
// interface.rs's `matching_vertices` refuses with "does not have a unique exact
// vertex correspondence" when a side-A vertex has anything other than exactly
// one bit-equal partner in side B. That branch is UNREACHABLE from every public
// entry point, and the two tests below are the reachability argument in code
// rather than a test of the branch itself:
//
//   * matches.len() == 0 is impossible because `ThermalInterfaces::new` refuses
//     any declared pair that is not in `coincident_candidates`, and candidacy is
//     equality of the SORTED triple of coordinate bit patterns -- so every
//     side-A key occurs in side B with the same multiplicity.
//   * matches.len() >= 2 needs two bit-identical vertices inside one boundary
//     triangle, which forces its parent tet to zero signed volume, which
//     `ConductionMesh::new` refuses before any interface code runs. That is
//     `a_face_with_two_bit_identical_vertices_cannot_be_meshed`.
//
// `ConductionMesh` exposes no post-construction mutator, so the invariant cannot
// be re-broken after `new` admits a mesh. The branch is therefore defensive
// depth, and no document may cite it as a covered refusal.
//
// This is not a paper argument. Deleting the candidacy guard from
// `ThermalInterfaces::new` and rerunning makes
// `the_candidacy_guard_is_what_keeps_vertex_matching_unreachable` fail by
// reporting interface `"<geometry>"` -- the literal name
// `matching_vertices` refuses under -- so the fall-through is observed, and the
// branch is live defensive code rather than something that could be deleted.
//
// Two corrections to the record, both against my own earlier report:
//   * the candidacy guard was ALREADY covered, by the "is not exactly
//     coincident" clause of
//     `surface_declaration_and_binding_guards_each_refuse_their_own_defect`.
//     A grep for the full message string missed it because that test asserts a
//     substring. The test below is kept for a different reason: under the guard
//     deletion above it is the fixture that reaches `matching_vertices`, while
//     the older one stops at the occupied-boundary guard.
//   * `a_bound_interface_refuses_a_changed_exact_vertex_correspondence` does NOT
//     reach `matching_vertices` despite its name; it perturbs an already-bound
//     mesh, so the "changed after binding" guard fires first.
// ---------------------------------------------------------------------------

#[test]
fn the_candidacy_guard_is_what_keeps_vertex_matching_unreachable() {
    let card = contact_card(UncertaintyModel::Unstated);
    let mesh = two_tet_contact_mesh();
    let pairs = ThermalInterfaces::coincident_face_pairs(&mesh).expect("one coincident face pair");
    assert_eq!(pairs.len(), 1);
    let pair = pairs[0];
    let unrelated = (0..mesh.boundary().len())
        .find(|slot| *slot != pair.side_a && *slot != pair.side_b)
        .expect("the fixture has boundary faces outside the contact plane");
    let bogus = InterfaceFacePair {
        side_a: pair.side_a,
        side_b: unrelated,
    };
    assert!(
        !pairs.iter().any(|candidate| {
            (candidate.side_a == bogus.side_a && candidate.side_b == bogus.side_b)
                || (candidate.side_a == bogus.side_b && candidate.side_b == bogus.side_a)
        }),
        "the fixture must declare a pair the geometry does not support"
    );

    let error = ThermalInterfaces::new(
        &mesh,
        &adiabatic_boundary(&mesh),
        vec![
            InterfaceSurface::new("bondline", vec![bogus], resistance(&card))
                .expect("interface surface"),
        ],
    )
    .expect_err("a non-coincident declared pair must refuse before vertex matching");
    assert_interface_refusal(
        error,
        "bondline",
        "not exactly coincident matching P1 geometry",
    );
}

#[test]
fn a_face_with_two_bit_identical_vertices_cannot_be_meshed() {
    // The last two vertices are bit-identical, so any boundary triangle using
    // both would give `matching_vertices` a two-way match. The tet's signed
    // volume is exactly zero, so the mesh never exists.
    let positions = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let error = ConductionMesh::new(
        TetComplex::from_tets(positions.len(), vec![[0, 1, 2, 3]]),
        positions,
    )
    .expect_err("a tet with two coincident vertices is degenerate");
    match error {
        ConductionError::DegenerateElement {
            element,
            signed_volume,
        } => {
            assert_eq!(element, 0);
            assert!(
                signed_volume == 0.0,
                "two coincident vertices must give exactly zero volume, got {signed_volume:e}"
            );
        }
        other => panic!("expected a typed degenerate-element refusal, got {other:?}"),
    }
}

#[test]
fn a_bound_interface_refuses_changed_face_area_bits() {
    let card = contact_card(UncertaintyModel::Unstated);
    let mesh = two_tet_contact_mesh();
    let original_pairs =
        ThermalInterfaces::coincident_face_pairs(&mesh).expect("one coincident face pair");
    let pair = original_pairs[0];
    let interfaces = ThermalInterfaces::new(
        &mesh,
        &adiabatic_boundary(&mesh),
        vec![
            InterfaceSurface::new("bondline", original_pairs.clone(), resistance(&card))
                .expect("interface surface"),
        ],
    )
    .expect("interface binding");

    let changed_positions = mesh
        .positions()
        .iter()
        .map(|&[x, y, z]| [2.0 * x, y, z])
        .collect();
    let changed_mesh = ConductionMesh::new(mesh.complex().clone(), changed_positions)
        .expect("uniform coordinate scaling preserves nondegenerate tetrahedra");
    assert_eq!(
        ThermalInterfaces::coincident_face_pairs(&changed_mesh).expect("same face-pair slots"),
        original_pairs,
        "the fixture must isolate area rather than face-set drift"
    );
    assert_eq!(
        changed_mesh.boundary()[pair.side_a].vertices,
        mesh.boundary()[pair.side_a].vertices,
        "the fixture must retain the bound vertex ids"
    );
    assert_ne!(
        changed_mesh.boundary()[pair.side_a].area.to_bits(),
        mesh.boundary()[pair.side_a].area.to_bits(),
        "the fixture must actually move the stored area bits"
    );

    assert_interface_refusal(
        binding_validation_error(
            &changed_mesh,
            &adiabatic_boundary(&changed_mesh),
            &interfaces,
        ),
        "bondline",
        "changed after binding",
    );
}

/// Solve the two-slab contact fixture with a caller-chosen area-specific bond
/// line and return the series resistance the SOLVE implies, `ΔT / Q`.
///
/// This is the quantity the Level-A registry row is about, derived exactly the
/// way the accepting test derives it. A falsifier built on it therefore has to
/// travel the whole card -> resistance -> binding -> assembly -> solve -> report
/// chain, instead of doing arithmetic on registry constants.
fn solved_series_resistance(area_specific_resistance_m2_k_w: f64) -> f64 {
    let (mesh, _) = two_slab_mesh(4);
    let boundary = boundary(&mesh);
    let card = contact_card(UncertaintyModel::HalfWidth {
        half_width: 0.01,
        confidence: 0.95,
    });
    let mut resistance = resistance(&card);
    if area_specific_resistance_m2_k_w.to_bits() != AREA_SPECIFIC_RESISTANCE.to_bits() {
        resistance = resistance
            .with_measured_value(
                area_specific_resistance_m2_k_w,
                UncertaintyModel::Unstated,
                "deliberate bond-line perturbation",
            )
            .expect("perturbed bond-line resistance");
    }
    let interface = InterfaceSurface::new("bondline", oriented_pairs(&mesh), resistance)
        .expect("interface surface");
    let interfaces = ThermalInterfaces::new(&mesh, &boundary, vec![interface])
        .expect("complete interface binding");
    let solution = solve_contact_fixture(&mesh, &boundary, &interfaces);
    let flux = solution
        .report
        .interface_fluxes
        .first()
        .expect("one interface flux");
    (T_HOT - T_COLD) / flux.heat_rate_a_to_b_w
}

/// The applied Level-A envelope must reject a bond line that is actually wrong.
///
/// The predecessor of this test set `outside = reference + 2 * limit` and then
/// asserted `|outside - reference| > limit`. That is unconditionally true for
/// any positive limit -- which the helper already asserts -- so it exercised no
/// production code at all: it was arithmetic on two registry constants wearing
/// the name of a tolerance check.
#[test]
fn contact_level_a_tolerance_rejects_a_wrong_bond_line_from_the_actual_solve() {
    let (case, reference) = level_a_contact_reference();
    // Registry pin, kept deliberately and labelled for what it is: a
    // change-detector on the row's stored value, not a check of anything this
    // crate computes.
    assert_eq!(reference.to_bits(), 0.3f64.to_bits());

    // DISCRIMINATION, not merely rejection. A gate that rejected everything
    // would satisfy the falsifier below and look identical to one that works,
    // so the accepting case is asserted here too rather than assumed from the
    // neighbouring test.
    let accepted = solved_series_resistance(AREA_SPECIFIC_RESISTANCE);
    let (accepted_error, accepted_limit) = level_a_tolerance_error_and_limit(case, accepted);
    assert!(
        accepted_error <= accepted_limit,
        "the card's own bond line must stay inside the Level-A envelope: solved \
         {accepted:.16e} K/W, error {accepted_error:.3e}, limit {accepted_limit:.3e}"
    );

    // HEADROOM, measured rather than assumed. The accepting case sits at
    // ~1.39e-14 against the row's 1.3e-12 limit, about 94x clear. Pin one order
    // of magnitude of that margin so a future solver or `config()` change that
    // eats it is caught while margin remains, instead of surfacing later as an
    // intermittent failure sitting on the registry bound.
    assert!(
        accepted_error * 10.0 < accepted_limit,
        "the accepting case must keep an order of magnitude of headroom below the \
         registry limit: error {accepted_error:.3e}, limit {accepted_limit:.3e}"
    );

    // The falsifier is a PLAUSIBLE modelling mistake -- a 1% bond-line error --
    // rather than a value constructed two tolerances away from the answer.
    const BOND_LINE_ERROR: f64 = 0.01;
    let rejected = solved_series_resistance(AREA_SPECIFIC_RESISTANCE * (1.0 + BOND_LINE_ERROR));
    let (rejected_error, rejected_limit) = level_a_tolerance_error_and_limit(case, rejected);
    assert!(
        rejected_error > rejected_limit,
        "a {BOND_LINE_ERROR} relative bond-line error must be rejected: solved \
         {rejected:.16e} K/W, error {rejected_error:.3e}, limit {rejected_limit:.3e}"
    );

    // And the perturbation must land where the physics says it does. The bond
    // line is one of three equal series terms over a 1 m² trace, so a relative
    // error in R'' moves the total by exactly `R'' * BOND_LINE_ERROR`. Without
    // this, the rejection above would also pass if the perturbation had
    // corrupted some unrelated term by an arbitrary amount.
    let observed_shift = rejected - accepted;
    let expected_shift = AREA_SPECIFIC_RESISTANCE * BOND_LINE_ERROR;
    assert!(
        (observed_shift - expected_shift).abs() < 1.0e-9,
        "the perturbation must move the series resistance by the bond-line delta: \
         expected {expected_shift:.16e} K/W, observed {observed_shift:.16e} K/W"
    );
}

// ---------------------------------------------------------------------------
// Map-valued (spatially varying) interface resistance — bead f85xj.12.9.
// ---------------------------------------------------------------------------

/// Build one per-face resistance list from the shared card, scaling the card
/// value by a per-face factor. This is the shape an as-built thickness map
/// takes once the caller has turned `t_i` into `R''_i = t_i / k`: the card
/// supplies `k` and the material authority, metrology supplies `t_i`.
fn scaled_face_resistances(
    card: &InterfaceSystemCard,
    factors: &[f64],
) -> Vec<InterfaceResistance> {
    let base = resistance(card);
    factors
        .iter()
        .map(|factor| {
            base.with_measured_value(
                AREA_SPECIFIC_RESISTANCE * factor,
                UncertaintyModel::Unstated,
                "synthetic as-built bond-line thickness map",
            )
            .expect("measured face resistance")
        })
        .collect()
}

#[test]
fn a_mapped_interface_applies_each_face_its_own_resistance() {
    let card = contact_card(UncertaintyModel::Unstated);
    let (mesh, _) = two_slab_mesh(2);
    let pairs = oriented_pairs(&mesh);
    // Every face gets a distinct multiplier so a single shared value, or a
    // silently reused first entry, cannot reproduce the expected conductance.
    let factors: Vec<f64> = (0..pairs.len())
        .map(|index| 1.0 + 0.5 * (index as f64))
        .collect();
    let surface = InterfaceSurface::new_mapped(
        "bondline",
        pairs.clone(),
        scaled_face_resistances(&card, &factors),
    )
    .expect("mapped interface admits");
    assert!(surface.is_mapped());
    assert!(
        surface.resistance().is_none(),
        "a mapped surface has no single resistance to report"
    );

    let boundary = boundary(&mesh);
    let interfaces =
        ThermalInterfaces::new(&mesh, &boundary, vec![surface]).expect("interfaces bind");
    assert_eq!(interfaces.surface_is_mapped("bondline"), Some(true));

    // Matching surfaces retain per-face-pair values in declared order, so
    // each face slot must carry its own supplied resistance (not merely the
    // same multiset under a permutation).
    let bound = interfaces
        .surface_face_resistances("bondline")
        .expect("bound resistances");
    let expected: Vec<f64> = factors
        .iter()
        .map(|factor| AREA_SPECIFIC_RESISTANCE * factor)
        .collect();
    assert_eq!(bound.len(), expected.len());
    for (index, (got, want)) in bound.iter().zip(expected.iter()).enumerate() {
        assert!(
            (got - want).abs() < 1e-15,
            "face {index}: bound {got} != supplied {want}"
        );
    }
}

#[test]
fn mapped_resistances_follow_their_face_pairs_through_the_deterministic_sort() {
    // THE hazard this bead exists to prevent. `ThermalInterfaces::new` sorts
    // face pairs into a deterministic order. If the resistance map were a
    // parallel array indexed after that sort, every face would silently get a
    // neighbour's value and nothing would report an error. Binding a
    // deliberately REVERSED declaration must produce exactly the same solve as
    // declaring the same (pair, resistance) association in sorted order.
    let card = contact_card(UncertaintyModel::Unstated);
    let (mesh, _) = two_slab_mesh(2);
    let boundary = boundary(&mesh);
    let pairs = oriented_pairs(&mesh);
    let factors: Vec<f64> = (0..pairs.len())
        .map(|index| 1.0 + 0.25 * (index as f64))
        .collect();

    let forward = InterfaceSurface::new_mapped(
        "bondline",
        pairs.clone(),
        scaled_face_resistances(&card, &factors),
    )
    .expect("forward mapped interface");

    // Reverse BOTH the pairs and their factors, preserving each pair's
    // association with its own value. The declaration order changes; the
    // physics must not.
    let mut reversed_pairs = pairs.clone();
    reversed_pairs.reverse();
    let mut reversed_factors = factors.clone();
    reversed_factors.reverse();
    let reversed = InterfaceSurface::new_mapped(
        "bondline",
        reversed_pairs,
        scaled_face_resistances(&card, &reversed_factors),
    )
    .expect("reversed mapped interface");

    let forward_bound = ThermalInterfaces::new(&mesh, &boundary, vec![forward])
        .expect("forward binds")
        .surface_face_resistances("bondline")
        .expect("forward resistances");
    let reversed_bound = ThermalInterfaces::new(&mesh, &boundary, vec![reversed])
        .expect("reversed binds")
        .surface_face_resistances("bondline")
        .expect("reversed resistances");

    assert_eq!(
        forward_bound.len(),
        reversed_bound.len(),
        "both declarations bind the same faces"
    );
    for (index, (forward_value, reversed_value)) in
        forward_bound.iter().zip(reversed_bound.iter()).enumerate()
    {
        assert!(
            (forward_value - reversed_value).abs() < 1e-15,
            "bound face {index} got {forward_value} from the forward declaration \
             and {reversed_value} from the reversed one; the sort separated a \
             face from its resistance"
        );
    }
    // And the values must not have collapsed to one number, or the test would
    // pass vacuously.
    let first = forward_bound[0];
    assert!(
        forward_bound
            .iter()
            .any(|value| (value - first).abs() > 1e-12),
        "the fixture must supply genuinely distinct per-face resistances"
    );
}

#[test]
fn two_named_surfaces_sort_deterministically_without_swapping_their_physics() {
    let card = contact_card(UncertaintyModel::Unstated);
    let base = resistance(&card);
    let higher_resistance = base
        .with_measured_value(
            2.0 * AREA_SPECIFIC_RESISTANCE,
            UncertaintyModel::Unstated,
            "second declared bond line",
        )
        .expect("second resistance");
    let (mesh, vertices_per_slab) = slab_chain_mesh(1, 3);
    let boundary = outer_boundary(&mesh, 3.0);
    let first_plane = oriented_pairs_at_x(&mesh, 1.0);
    let second_plane = oriented_pairs_at_x(&mesh, 2.0);
    assert!(
        !first_plane.is_empty() && !second_plane.is_empty(),
        "the fixture must contain two nonempty contact surfaces"
    );
    assert_eq!(
        first_plane.len() + second_plane.len(),
        oriented_pairs(&mesh).len(),
        "the two named surfaces must partition every coincident pair"
    );

    let bind = |reverse_declaration: bool| {
        let alpha = InterfaceSurface::new(
            "alpha-second-plane",
            second_plane.clone(),
            higher_resistance.clone(),
        )
        .expect("alpha surface");
        let zeta = InterfaceSurface::new("zeta-first-plane", first_plane.clone(), base.clone())
            .expect("zeta surface");
        let surfaces = if reverse_declaration {
            vec![zeta, alpha]
        } else {
            vec![alpha, zeta]
        };
        ThermalInterfaces::new(&mesh, &boundary, surfaces).expect("two-surface binding")
    };
    let name_order = bind(false);
    let reverse_order = bind(true);

    let mut temperature = vec![0.0; mesh.vertex_count()];
    for (vertex, value) in temperature.iter_mut().enumerate() {
        *value = match vertex / vertices_per_slab {
            0 => T_HOT,
            1 => 0.5 * (T_HOT + T_COLD),
            2 => T_COLD,
            other => panic!("unexpected slab index {other}"),
        };
    }
    let name_fluxes = name_order
        .fluxes(&temperature)
        .expect("name-order interface fluxes");
    let reverse_fluxes = reverse_order
        .fluxes(&temperature)
        .expect("reverse-order interface fluxes");
    assert_eq!(
        name_fluxes
            .iter()
            .map(|flux| flux.interface.as_str())
            .collect::<Vec<_>>(),
        ["alpha-second-plane", "zeta-first-plane"],
        "reported surfaces must follow stable name order"
    );
    assert_eq!(name_fluxes.len(), reverse_fluxes.len());
    for (name_flux, reverse_flux) in name_fluxes.iter().zip(&reverse_fluxes) {
        assert_eq!(name_flux.interface, reverse_flux.interface);
        assert_eq!(
            name_flux.conductance_w_per_k.to_bits(),
            reverse_flux.conductance_w_per_k.to_bits()
        );
        assert_eq!(
            name_flux.mean_jump_k.to_bits(),
            reverse_flux.mean_jump_k.to_bits()
        );
        assert_eq!(
            name_flux.heat_rate_a_to_b_w.to_bits(),
            reverse_flux.heat_rate_a_to_b_w.to_bits()
        );
    }
    assert!(
        (name_fluxes[0].heat_rate_a_to_b_w - name_fluxes[1].heat_rate_a_to_b_w).abs() > 1.0,
        "distinct resistances must make a surface swap observable"
    );
}

/// Drive `assemble_into` with MORE THAN ONE bound surface, against a closed
/// form, with a per-surface oracle.
///
/// The deterministic-sort test above binds two surfaces but stops at
/// `fluxes()`, so before this test the multi-surface assembly path was never
/// executed even though the contract talks about ordering stability "before
/// assembly or summation". Two unequal bond lines in series also give the
/// fixture a per-surface oracle: a total-heat check alone cannot see the two
/// surfaces swapped, because series conservation puts the same Q through both.
#[test]
fn two_named_surfaces_assemble_into_one_series_solve() {
    let card = contact_card(UncertaintyModel::Unstated);
    let base = resistance(&card);
    let doubled = base
        .with_measured_value(
            2.0 * AREA_SPECIFIC_RESISTANCE,
            UncertaintyModel::Unstated,
            "second declared bond line",
        )
        .expect("second resistance");
    let (mesh, _) = slab_chain_mesh(1, 3);
    let boundary = outer_boundary(&mesh, 3.0);
    let first_plane = oriented_pairs_at_x(&mesh, 1.0);
    let second_plane = oriented_pairs_at_x(&mesh, 2.0);
    assert!(
        !first_plane.is_empty() && !second_plane.is_empty(),
        "the fixture must contain two nonempty contact surfaces"
    );
    assert_eq!(
        first_plane.len() + second_plane.len(),
        oriented_pairs(&mesh).len(),
        "the two named surfaces must partition every coincident pair"
    );
    let interfaces = ThermalInterfaces::new(
        &mesh,
        &boundary,
        vec![
            InterfaceSurface::new("bond-thin", first_plane, base).expect("thin surface"),
            InterfaceSurface::new("bond-thick", second_plane, doubled).expect("thick surface"),
        ],
    )
    .expect("two-surface binding");
    assert_eq!(interfaces.surface_count(), 2);

    let solution = solve_contact_fixture(&mesh, &boundary, &interfaces);
    assert_eq!(
        solution.report.interface_fluxes.len(),
        2,
        "an assembled two-surface solve must report both interfaces"
    );
    let flux_for = |name: &str| {
        solution
            .report
            .interface_fluxes
            .iter()
            .find(|flux| flux.interface == name)
            .unwrap_or_else(|| panic!("missing reported interface {name}"))
    };
    let thin = flux_for("bond-thin");
    let thick = flux_for("bond-thick");

    // Closed form: three unit slabs at k = 10 W/m·K over a 1 m² trace give
    // 0.1 K/W each, and the two bond lines add 0.1 and 0.2 K/W, so
    // R_total = 0.6 K/W and Q = 30 K / 0.6 K/W = 50 W.
    const EXPECTED_HEAT_W: f64 = 50.0;
    for flux in [thin, thick] {
        assert!(
            (flux.heat_rate_a_to_b_w - EXPECTED_HEAT_W).abs() < 1e-7,
            "series conservation puts {EXPECTED_HEAT_W} W through {}, got {} W",
            flux.interface,
            flux.heat_rate_a_to_b_w
        );
    }

    // PER-SURFACE oracle. The jumps are Q·R_c, so they differ by construction
    // and identify which surface got which card. Swapping `base` and `doubled`
    // above leaves every heat rate untouched and fails exactly here.
    assert!(
        (thin.mean_jump_k - EXPECTED_HEAT_W * AREA_SPECIFIC_RESISTANCE).abs() < 1e-7,
        "the thin bond line must drop Q·R'' = 5 K, got {} K",
        thin.mean_jump_k
    );
    assert!(
        (thick.mean_jump_k - EXPECTED_HEAT_W * 2.0 * AREA_SPECIFIC_RESISTANCE).abs() < 1e-7,
        "the thick bond line must drop Q·2R'' = 10 K, got {} K",
        thick.mean_jump_k
    );
    assert!(
        (thick.mean_jump_k - thin.mean_jump_k).abs() > 1.0,
        "the two jumps must be far apart or the swap above is not observable: \
         {} K vs {} K",
        thin.mean_jump_k,
        thick.mean_jump_k
    );
}

#[test]
fn an_all_equal_map_reproduces_the_uniform_surface_exactly() {
    // Metamorphic: a map whose every entry equals the card value is the same
    // physics as the uniform declaration. Run BOTH solves and require their
    // jump-bearing fields and interface reports to agree bitwise; comparing
    // conductance at a uniform temperature would exercise input arithmetic
    // while leaving the jump operator completely unconstrained.
    let card = contact_card(UncertaintyModel::Unstated);
    let (mesh, _) = two_slab_mesh(2);
    let boundary = boundary(&mesh);
    let pairs = oriented_pairs(&mesh);
    let ones = vec![1.0f64; pairs.len()];

    let uniform = ThermalInterfaces::new(
        &mesh,
        &boundary,
        vec![InterfaceSurface::new("bondline", pairs.clone(), resistance(&card)).expect("uniform")],
    )
    .expect("uniform binds");
    let mapped = ThermalInterfaces::new(
        &mesh,
        &boundary,
        vec![
            InterfaceSurface::new_mapped("bondline", pairs, scaled_face_resistances(&card, &ones))
                .expect("mapped"),
        ],
    )
    .expect("mapped binds");

    let uniform_solution = solve_contact_fixture(&mesh, &boundary, &uniform);
    let mapped_solution = solve_contact_fixture(&mesh, &boundary, &mapped);
    assert_eq!(
        uniform_solution.temperature.len(),
        mapped_solution.temperature.len()
    );
    for (vertex, (&uniform_temperature, &mapped_temperature)) in uniform_solution
        .temperature
        .iter()
        .zip(&mapped_solution.temperature)
        .enumerate()
    {
        assert_eq!(
            uniform_temperature.to_bits(),
            mapped_temperature.to_bits(),
            "all-equal mapped and uniform solves differ at vertex {vertex}"
        );
    }
    let uniform_flux = &uniform_solution.report.interface_fluxes[0];
    let mapped_flux = &mapped_solution.report.interface_fluxes[0];
    assert_eq!(
        uniform_flux.conductance_w_per_k.to_bits(),
        mapped_flux.conductance_w_per_k.to_bits()
    );
    assert_eq!(
        uniform_flux.mean_jump_k.to_bits(),
        mapped_flux.mean_jump_k.to_bits(),
        "the executed jump must be bitwise identical"
    );
    assert_eq!(
        uniform_flux.heat_rate_a_to_b_w.to_bits(),
        mapped_flux.heat_rate_a_to_b_w.to_bits(),
        "the executed interface heat rate must be bitwise identical"
    );
    assert!(
        uniform_flux.mean_jump_k.abs() > 1.0 && uniform_flux.heat_rate_a_to_b_w.abs() > 1.0,
        "the comparison must remain jump-bearing and non-vacuous"
    );
    assert_eq!(
        uniform_flux.card_identity, mapped_flux.card_identity,
        "both cite the same material card"
    );
    assert_eq!(uniform.surface_is_mapped("bondline"), Some(false));
    assert_eq!(mapped.surface_is_mapped("bondline"), Some(true));
}

#[test]
fn a_thicker_bond_line_conducts_less() {
    // Directional solve: doubling every face's area-specific resistance —
    // what a uniformly thicker measured bond line means — lowers the
    // SERIES heat rate and increases the interface jump. The independent
    // three-term closed forms are 100 W at R''=0.1 and 75 W at R''=0.2.
    let card = contact_card(UncertaintyModel::Unstated);
    let (mesh, _) = two_slab_mesh(2);
    let boundary = boundary(&mesh);
    let pairs = oriented_pairs(&mesh);
    let nominal_interfaces = ThermalInterfaces::new(
        &mesh,
        &boundary,
        vec![
            InterfaceSurface::new_mapped(
                "bondline",
                pairs.clone(),
                scaled_face_resistances(&card, &vec![1.0; pairs.len()]),
            )
            .expect("nominal"),
        ],
    )
    .expect("nominal binds");

    let thick_interfaces = ThermalInterfaces::new(
        &mesh,
        &boundary,
        vec![
            InterfaceSurface::new_mapped(
                "bondline",
                pairs.clone(),
                scaled_face_resistances(&card, &vec![2.0; pairs.len()]),
            )
            .expect("thick"),
        ],
    )
    .expect("thick binds");

    let nominal_solution = solve_contact_fixture(&mesh, &boundary, &nominal_interfaces);
    let thick_solution = solve_contact_fixture(&mesh, &boundary, &thick_interfaces);
    let nominal = &nominal_solution.report.interface_fluxes[0];
    let thick = &thick_solution.report.interface_fluxes[0];

    assert!(
        (nominal.heat_rate_a_to_b_w - 100.0).abs() < 1e-7,
        "the nominal solve must reproduce the independent 100 W series value"
    );
    assert!(
        (thick.heat_rate_a_to_b_w - 75.0).abs() < 1e-7,
        "the thicker solve must reproduce the independent 75 W series value"
    );
    assert!(
        thick.heat_rate_a_to_b_w < nominal.heat_rate_a_to_b_w,
        "a thicker bond line must transfer less heat under the same end temperatures"
    );
    assert!(
        thick.mean_jump_k > nominal.mean_jump_k,
        "the added contact resistance must move more of the fixed temperature drop onto the interface"
    );
    assert!(
        (thick.conductance_w_per_k - 0.5 * nominal.conductance_w_per_k).abs()
            < 1e-12 * nominal.conductance_w_per_k,
        "doubling R'' must halve the input-derived interface conductance"
    );
}

#[test]
fn a_mapped_interface_refuses_a_count_mismatch() {
    let card = contact_card(UncertaintyModel::Unstated);
    let (mesh, _) = two_slab_mesh(2);
    let pairs = oriented_pairs(&mesh);
    assert!(pairs.len() > 1, "the fixture needs several faces");
    let error = InterfaceSurface::new_mapped(
        "bondline",
        pairs.clone(),
        scaled_face_resistances(&card, &[1.0]),
    )
    .expect_err("one resistance cannot cover many faces");
    assert!(matches!(
        error,
        ConductionError::Interface { ref interface, .. } if interface == "bondline"
    ));
}

#[test]
fn a_mapped_interface_refuses_faces_citing_different_cards() {
    // A resistance map varies the VALUE, not the AUTHORITY. Two different
    // cards under one interface name is two interfaces, and it must be
    // declared as two named surfaces rather than silently averaged or
    // silently attributed to whichever card happened to be first.
    let card = contact_card(UncertaintyModel::Unstated);
    let other = contact_card(UncertaintyModel::HalfWidth {
        half_width: 0.01,
        confidence: 0.95,
    });
    let (mesh, _) = two_slab_mesh(2);
    let pairs = oriented_pairs(&mesh);
    assert!(pairs.len() > 1, "the fixture needs several faces");

    let mut mixed = scaled_face_resistances(&card, &vec![1.0; pairs.len()]);
    mixed[1] = resistance(&other);
    assert_ne!(
        mixed[0].card_identity(),
        mixed[1].card_identity(),
        "the fixture must actually supply two distinct cards"
    );

    let error = InterfaceSurface::new_mapped("bondline", pairs, mixed)
        .expect_err("a mapped surface must cite one card");
    assert!(matches!(
        error,
        ConductionError::Interface { ref interface, .. } if interface == "bondline"
    ));
}

#[test]
fn a_measured_value_cannot_masquerade_as_the_cards_own_claim() {
    // The card identity records the MATERIAL authority. It must not be
    // readable as an endorsement of a number the card never claimed: a
    // measured bond line is `t / k` with `t` from metrology. The origin is
    // what keeps citing a card distinct from laundering a measurement
    // through one.
    let card = contact_card(UncertaintyModel::Unstated);
    let base = resistance(&card);
    assert_eq!(base.value_origin(), &ResistanceValueOrigin::CardClaim);

    let measured = base
        .with_measured_value(
            0.25,
            UncertaintyModel::HalfWidth {
                half_width: 0.02,
                confidence: 0.95,
            },
            "as-built bond-line thickness map, station 7",
        )
        .expect("measured value admits");

    assert_eq!(measured.card_identity(), base.card_identity());
    assert!(
        (measured.value_m2_k_per_w() - 0.25).abs() < 1e-15,
        "the supplied value is retained verbatim"
    );
    match measured.value_origin() {
        ResistanceValueOrigin::CallerSupplied { rationale } => {
            assert!(rationale.contains("station 7"));
        }
        ResistanceValueOrigin::CardClaim => {
            panic!("a measured value must not report itself as the card's claim")
        }
    }

    // The supplied uncertainty describes the SUPPLIED value, and an unstated
    // one stays an honest unknown rather than inheriting the card's band.
    assert!(matches!(
        measured.uncertainty(),
        UncertaintyModel::HalfWidth { .. }
    ));
    assert!(
        base.with_measured_value(0.25, UncertaintyModel::Unstated, "   ")
            .is_err(),
        "a blank rationale is refused"
    );
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(
            base.with_measured_value(bad, UncertaintyModel::Unstated, "probe")
                .is_err(),
            "{bad} must be refused; perfect contact is never an implicit default"
        );
    }
}

#[test]
fn anisotropic_slab_distinguishes_flux_and_gradient_constraints_in_series() {
    // Rotate diag(100, 1, 5) by 45 degrees. The two exact directional
    // reductions are R_gradient = 1/50.5 and R_flux = (1/100 + 1)/2.
    let model = ConductivityModel::constant_tensor([
        [50.5, 49.5, 0.0],
        [49.5, 50.5, 0.0],
        [0.0, 0.0, 5.0],
    ])
    .unwrap();
    let reduce = |normal, constraint| {
        ThermalResistanceTerm::slab_from_model(
            "anisotropic bulk",
            1.0,
            1.0,
            normal,
            300.0,
            &model,
            constraint,
        )
        .unwrap()
    };
    let gradient = reduce(
        [1.0, 0.0, 0.0],
        SlabTransportConstraint::NormalTemperatureGradient,
    );
    let flux = reduce([1.0, 0.0, 0.0], SlabTransportConstraint::NormalHeatFlux);
    assert!((gradient.value_k_per_w() - 1.0 / 50.5).abs() < 1e-14);
    assert!((flux.value_k_per_w() - 0.505).abs() < 1e-13);
    assert!((flux.value_k_per_w() / gradient.value_k_per_w() - 25.5025).abs() < 1e-11);

    // Normal sign and magnitude do not change a quadratic form. Principal
    // directions recover the original scalar conductivity in either case.
    for constraint in [
        SlabTransportConstraint::NormalHeatFlux,
        SlabTransportConstraint::NormalTemperatureGradient,
    ] {
        assert_eq!(
            reduce([-1e300, 0.0, 0.0], constraint).value_k_per_w(),
            reduce([1.0, 0.0, 0.0], constraint).value_k_per_w(),
        );
        assert!(
            (reduce([1.0, 1.0, 0.0], constraint).value_k_per_w() - 0.01).abs() < 1e-13
        );
        assert!(
            (reduce([1.0, -1.0, 0.0], constraint).value_k_per_w() - 1.0).abs() < 1e-13
        );
    }
    let interface = ThermalResistanceTerm::declared(
        "bondline",
        0.2,
        ResistanceUncertainty::Unstated,
        "analytic contact fixture",
    )
    .unwrap();
    let series = SeriesThermalResistance::new(vec![flux, interface]).unwrap();
    assert!((series.budget().value_k_per_w - 0.705).abs() < 1e-13);
    assert_eq!(series.budget().complete_half_width_k_per_w(), None);
}

#[test]
fn anisotropic_slab_reductions_match_spatial_fourier_flux_with_their_boundaries() {
    use fs_conduction::solve::element_heat_flux;

    let (complex, positions) = box_grid([2, 2, 2], [1.0; 3]);
    let mesh = ConductionMesh::new(complex, positions).unwrap();
    let model = ConductivityModel::constant_tensor([
        [50.5, 49.5, 0.0],
        [49.5, 50.5, 0.0],
        [0.0, 0.0, 5.0],
    ])
    .unwrap();
    let source = ScalarField::Uniform(0.0);
    for (constraint, gradient, expected_flux) in [
        (
            SlabTransportConstraint::NormalHeatFlux,
            [-50.5, 49.5, 0.0],
            [100.0, 0.0, 0.0],
        ),
        (
            SlabTransportConstraint::NormalTemperatureGradient,
            [-100.0, 0.0, 0.0],
            [5050.0, 4950.0, 0.0],
        ),
    ] {
        let exact: Vec<_> = mesh
            .positions()
            .iter()
            .map(|p| 400.0 + gradient[0] * p[0] + gradient[1] * p[1])
            .collect();
        let boundary = ThermalBoundaryBuilder::new(&mesh)
            .region(
                "prescribed affine traces",
                |face| {
                    constraint == SlabTransportConstraint::NormalTemperatureGradient
                        || on_box_face(face.centroid[0], 0.0)
                        || on_box_face(face.centroid[0], 1.0)
                },
                ThermalBc::Dirichlet {
                    temperature: ScalarField::Nodal(exact.clone()),
                },
            )
            .unwrap()
            .adiabatic_remainder()
            .finish()
            .unwrap();
        let solution = with_cx(|cx| {
            solve(
                cx,
                ConductionProblem {
                    mesh: &mesh,
                    boundary: &boundary,
                    material: &model,
                    source: &source,
                    element_materials: None,
                },
                config(),
            )
            .unwrap()
        });
        for (&actual, expected) in solution.temperature.iter().zip(&exact) {
            assert!((actual - expected).abs() < 1e-8);
        }
        let term = ThermalResistanceTerm::slab_from_model(
            "resolved bulk",
            1.0,
            1.0,
            [1.0, 0.0, 0.0],
            300.0,
            &model,
            constraint,
        )
        .unwrap();
        let reduced_heat = -gradient[0] / term.value_k_per_w();
        assert!((reduced_heat - expected_flux[0]).abs() < 1e-8);
        for flux in element_heat_flux(&mesh, &model, &solution.temperature).unwrap() {
            for i in 0..3 {
                assert!((flux[i] - expected_flux[i]).abs() < 1e-7);
            }
        }
    }
}

#[test]
fn anisotropic_slab_preserves_source_model_and_refuses_invalid_state_and_geometry() {
    use fs_conduction::{ConductivityTable, ResistanceOrigin};

    let (card, property) = bulk_conductivity_card(5.0, 295.0, 305.0);
    let points = [295.0, 305.0].map(|t| QueryPoint::new().with("T", t).unwrap());
    let table = ConductivityTable::from_claims_at_query_points(
        card.claims(),
        &property,
        "T",
        &points,
        SelectionPolicy::SingleClaimOnly,
    )
    .unwrap();
    let model = ConductivityModel::isotropic(table);
    let resolve = |length, area, normal, temperature, constraint| {
        ThermalResistanceTerm::slab_from_model(
            "sourced bulk",
            length,
            area,
            normal,
            temperature,
            &model,
            constraint,
        )
    };
    for constraint in [
        SlabTransportConstraint::NormalHeatFlux,
        SlabTransportConstraint::NormalTemperatureGradient,
    ] {
        let term = resolve(0.02, 0.004, [2.0, 0.0, 0.0], 300.0, constraint).unwrap();
        assert!((term.value_k_per_w() - 1.0).abs() < 1e-14);
        assert_eq!(term.uncertainty(), &ResistanceUncertainty::Unstated);
        match term.origin() {
            ResistanceOrigin::BulkConductivityModel {
                conductivity,
                reference_temperature_k,
                normal,
                constraint: retained_constraint,
                length_m,
                area_m2,
            } => {
                assert_eq!(conductivity.as_ref(), &model);
                assert_eq!(*reference_temperature_k, 300.0);
                assert_eq!(*normal, [1.0, 0.0, 0.0]);
                assert_eq!(*retained_constraint, constraint);
                assert_eq!((*length_m, *area_m2), (0.02, 0.004));
                assert!(!conductivity.receipts().is_empty());
                for receipt in conductivity.receipts() {
                    card.claims().verify_receipt(receipt).unwrap();
                }
            }
            other => panic!("tensor source was lost: {other:?}"),
        }
        assert!(
            (resolve(0.04, 0.004, [1.0, 0.0, 0.0], 300.0, constraint)
                .unwrap()
                .value_k_per_w()
                - 2.0)
                .abs()
                < 1e-14
        );
        assert!(
            (resolve(0.02, 0.008, [1.0, 0.0, 0.0], 300.0, constraint)
                .unwrap()
                .value_k_per_w()
                - 0.5)
                .abs()
                < 1e-14
        );
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(resolve(bad, 0.004, [1.0, 0.0, 0.0], 300.0, constraint).is_err());
            assert!(resolve(0.02, bad, [1.0, 0.0, 0.0], 300.0, constraint).is_err());
            assert!(resolve(0.02, 0.004, [1.0, 0.0, 0.0], bad, constraint).is_err());
        }
        for bad in [[0.0; 3], [f64::NAN, 0.0, 0.0], [0.0, f64::INFINITY, 0.0]] {
            assert!(resolve(0.02, 0.004, bad, 300.0, constraint).is_err());
        }
        for outside in [294.0, 306.0] {
            assert!(matches!(
                resolve(0.02, 0.004, [1.0, 0.0, 0.0], outside, constraint),
                Err(ConductionError::OutsideTemperatureSpan { .. }),
            ));
        }
    }
}

#[test]
fn g0_source_card_slab_retains_card_receipt_geometry_and_scaling() {
    let (card, property) = bulk_conductivity_card(5.0, 295.0, 305.0);
    let point = QueryPoint::new().with("T", 300.0).unwrap();
    let term = ThermalResistanceTerm::slab_from_card(
        "source-card slab",
        0.02,
        0.004,
        &card,
        &property,
        &point,
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("in-domain sourced conductivity resolves");

    assert!((term.value_k_per_w() - 1.0).abs() < 1.0e-15);
    assert_eq!(term.uncertainty(), &ResistanceUncertainty::Unstated);
    match term.origin() {
        fs_conduction::ResistanceOrigin::BulkMaterialCard {
            card_identity,
            receipt,
            conductivity_uncertainty,
            length_m,
            area_m2,
        } => {
            assert_eq!(*card_identity, card.content_hash());
            card.claims().verify_receipt(receipt).unwrap();
            assert_eq!(
                conductivity_uncertainty,
                &UncertaintyModel::HalfWidth {
                    half_width: 0.25,
                    confidence: 0.95,
                }
            );
            assert_eq!(*length_m, 0.02);
            assert_eq!(*area_m2, 0.004);
        }
        origin => panic!("expected bulk material-card provenance, got {origin:?}"),
    }

    let doubled_length = ThermalResistanceTerm::slab_from_card(
        "double length",
        0.04,
        0.004,
        &card,
        &property,
        &point,
        SelectionPolicy::SingleClaimOnly,
    )
    .unwrap();
    let doubled_area = ThermalResistanceTerm::slab_from_card(
        "double area",
        0.02,
        0.008,
        &card,
        &property,
        &point,
        SelectionPolicy::SingleClaimOnly,
    )
    .unwrap();
    assert_eq!(doubled_length.value_k_per_w(), 2.0);
    assert_eq!(doubled_area.value_k_per_w(), 0.5);
}

#[test]
fn g0_source_card_slab_refuses_invalid_property_state_and_geometry() {
    let (card, property) = bulk_conductivity_card(5.0, 295.0, 305.0);
    let in_domain = QueryPoint::new().with("T", 300.0).unwrap();
    let resolve =
        |length_m, area_m2, card: &MaterialCard, property: &PropertyKey, point: &QueryPoint| {
            ThermalResistanceTerm::slab_from_card(
                "source-card refusal",
                length_m,
                area_m2,
                card,
                property,
                point,
                SelectionPolicy::SingleClaimOnly,
            )
        };

    let wrong_kind = PropertyKey::with_quantity(
        "thermal-conductivity",
        QuantitySpec::semantic(SemanticType::new(
            QuantityKind::OpticalExtinctionCoefficient,
            ValueForm::Static,
        )),
    );
    assert!(resolve(0.02, 0.004, &card, &wrong_kind, &in_domain).is_err());
    assert!(
        resolve(
            0.02,
            0.004,
            &card,
            &property,
            &QueryPoint::new().with("T", 306.0).unwrap(),
        )
        .is_err()
    );

    let missing = MaterialCard::assemble(
        MaterialStateId {
            chemistry: "empty fixture".to_string(),
            phase: "solid".to_string(),
            process: "source-card-slab".to_string(),
            revision: 0,
        },
        ClaimSet::new(),
        Vec::new(),
    )
    .unwrap();
    assert!(resolve(0.02, 0.004, &missing, &property, &in_domain).is_err());

    for conductivity in [0.0, -5.0] {
        let (invalid, invalid_property) = bulk_conductivity_card(conductivity, 295.0, 305.0);
        assert!(resolve(0.02, 0.004, &invalid, &invalid_property, &in_domain).is_err());
    }
    for geometry in [0.0, -0.02, f64::NAN, f64::INFINITY] {
        assert!(resolve(geometry, 0.004, &card, &property, &in_domain).is_err());
        assert!(resolve(0.02, geometry, &card, &property, &in_domain).is_err());
    }
}

/// G1/G3: fixed contact resistance participates in the complete design
/// operator, while only the two bulk conductivities change with rho.
#[test]
fn conductivity_design_with_contact_matches_series_gradients_and_hessian() {
    use fs_conduction::adjoint::ConductivityDesign;

    let (mesh, left_vertices) = two_slab_mesh(1);
    let boundary = boundary(&mesh);
    let card = contact_card(UncertaintyModel::Unstated);
    let material = ConductivityModel::isotropic_declared(K).unwrap();
    let source = ScalarField::Uniform(0.0);
    let left: Vec<_> = mesh
        .complex()
        .tets
        .iter()
        .map(|tet| (tet[0] as usize) < left_vertices)
        .collect();
    let scales = [2.0_f64, 0.5_f64];
    let step = [0.3_f64, -0.2_f64];
    let rho: Vec<_> = left.iter().map(|&a| scales[usize::from(!a)]).collect();
    let direction: Vec<_> = left.iter().map(|&a| step[usize::from(!a)]).collect();
    let bulk = [1.0 / (K * scales[0]), 1.0 / (K * scales[1])];
    let total_resistance = bulk[0] + AREA_SPECIFIC_RESISTANCE + bulk[1];
    let heat = (T_HOT - T_COLD) / total_resistance;
    // J is the temperature jump across the fixed unit-area bondline.
    let exact_goal = heat * AREA_SPECIFIC_RESISTANCE;
    let numerator = (T_HOT - T_COLD) * AREA_SPECIFIC_RESISTANCE;

    for reversed in [false, true] {
        let pairs = oriented_pairs(&mesh)
            .into_iter()
            .map(|pair| {
                if reversed {
                    InterfaceFacePair {
                        side_a: pair.side_b,
                        side_b: pair.side_a,
                    }
                } else {
                    pair
                }
            })
            .collect();
        let interfaces = ThermalInterfaces::new(
            &mesh,
            &boundary,
            vec![InterfaceSurface::new("bondline", pairs, resistance(&card)).unwrap()],
        )
        .unwrap();
        let design = ConductivityDesign::new(
            ConductionProblem {
                mesh: &mesh,
                boundary: &boundary,
                material: &material,
                source: &source,
                element_materials: None,
            },
            config().linear,
        )
        .unwrap()
        .with_interfaces(&interfaces)
        .unwrap();
        // This one-cell-per-body mesh has only the eight trace vertices free.
        assert_eq!(design.dofs().n(), 8);
        let weights: Vec<_> = design
            .dofs()
            .free()
            .iter()
            .map(|&v| if v < left_vertices { 0.25 } else { -0.25 })
            .collect();

        with_cx(|cx| {
            let solved = design.solve(cx, &rho).unwrap();
            for (v, point) in mesh.positions().iter().enumerate() {
                let exact = if v < left_vertices {
                    T_HOT - heat * point[0] * bulk[0]
                } else {
                    T_COLD + heat * (2.0 - point[0]) * bulk[1]
                };
                assert!((solved.temperature[v] - exact).abs() < 1e-8);
            }
            let flux = interfaces.fluxes(&solved.temperature).unwrap();
            let signed_heat = if reversed { -heat } else { heat };
            assert!((flux[0].heat_rate_a_to_b_w - signed_heat).abs() < 1e-7);
            assert!((design.objective(cx, &rho, &weights).unwrap() - exact_goal).abs() < 1e-8);
            let (gradient, report) = design.gradient(cx, &rho, &weights).unwrap();
            assert!(report.converged);
            for (side, &scale) in scales.iter().enumerate() {
                let summed: f64 = gradient
                    .iter()
                    .zip(&left)
                    .filter(|(_, a)| usize::from(!**a) == side)
                    .map(|(g, _)| g)
                    .sum();
                let exact = numerator / (K * scale.powi(2) * total_resistance.powi(2));
                assert!((summed - exact).abs() < 1e-8 * exact.abs().max(1.0));
            }

            let goal = design.linearize_goal(cx, &rho, &weights).unwrap();
            assert!((goal.value() - exact_goal).abs() < 1e-8);
            for (&retained, &direct) in goal.gradient().iter().zip(&gradient) {
                assert!((retained - direct).abs() < 1e-10);
            }
            let discrepancy = design
                .discrete_goal_error(cx, &rho, &vec![315.0; weights.len()], &weights)
                .unwrap();
            assert!((discrepancy.signed_error - exact_goal).abs() < 1e-8);

            let hv = goal.hessian_vector_product(cx, &direction).unwrap();
            // Independently differentiate J = delta_T * R_contact / R_total.
            let dr = -step[0] / (K * scales[0].powi(2)) - step[1] / (K * scales[1].powi(2));
            let ddr = 2.0 * step[0].powi(2) / (K * scales[0].powi(3))
                + 2.0 * step[1].powi(2) / (K * scales[1].powi(3));
            let exact_curvature = numerator
                * (2.0 * dr.powi(2) / total_resistance.powi(3) - ddr / total_resistance.powi(2));
            let curvature: f64 = direction.iter().zip(&hv.values).map(|(v, h)| v * h).sum();
            assert!(exact_curvature.abs() > 0.1, "nonvacuous curvature");
            assert!((curvature - exact_curvature).abs() < 1e-7);

            // Check every element response, including cross-body coupling.
            let epsilon = 1e-4;
            let plus: Vec<_> = rho
                .iter()
                .zip(&direction)
                .map(|(r, v)| r + epsilon * v)
                .collect();
            let minus: Vec<_> = rho
                .iter()
                .zip(&direction)
                .map(|(r, v)| r - epsilon * v)
                .collect();
            let gp = design.gradient(cx, &plus, &weights).unwrap().0;
            let gm = design.gradient(cx, &minus, &weights).unwrap().0;
            let mut error_sq = 0.0;
            let mut norm_sq = 0.0;
            for ((&actual, a), b) in hv.values.iter().zip(gp).zip(gm) {
                error_sq += (actual - (a - b) / (2.0 * epsilon)).powi(2);
                norm_sq += actual.powi(2);
            }
            assert!(norm_sq > 0.0);
            assert!((error_sq / norm_sq).sqrt() < 2e-6);
        });
    }
}

#[test]
fn conductivity_design_contact_binding_rejects_changed_mesh_and_occupied_boundary() {
    use fs_conduction::adjoint::ConductivityDesign;

    let (mesh, _) = two_slab_mesh(1);
    let original_boundary = boundary(&mesh);
    let card = contact_card(UncertaintyModel::Unstated);
    let interfaces = ThermalInterfaces::new(
        &mesh,
        &original_boundary,
        vec![InterfaceSurface::new("bondline", oriented_pairs(&mesh), resistance(&card)).unwrap()],
    )
    .unwrap();
    let occupied = boundary_with_occupied_interface(&mesh);
    let (fine_mesh, _) = two_slab_mesh(2);
    let fine_boundary = boundary(&fine_mesh);
    let material = ConductivityModel::isotropic_declared(K).unwrap();
    let source = ScalarField::Uniform(0.0);
    for (mesh, boundary, name, diagnosis) in [
        (
            &mesh,
            &occupied,
            "bondline",
            "now carries an external boundary condition",
        ),
        (
            &fine_mesh,
            &fine_boundary,
            "<binding>",
            "face set does not match",
        ),
    ] {
        let result = ConductivityDesign::new(
            ConductionProblem {
                mesh,
                boundary,
                material: &material,
                source: &source,
                element_materials: None,
            },
            config().linear,
        )
        .unwrap()
        .with_interfaces(&interfaces);
        match result {
            Err(error) => assert_interface_refusal(error, name, diagnosis),
            Ok(_) => panic!("a changed contact binding must refuse at design construction"),
        }
    }
}
