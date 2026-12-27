//! Unit, Navier analytical-oracle, directional rotation, and refusal tests for
//! `fs_plate::directional_panel` (`frankensim-7sga6.4.14.1`, B14a).

use std::f64::consts::{FRAC_PI_2, PI};

use fs_blake3::hash_bytes;
use fs_evidence::ValidityDomain;
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, NormalizedPack,
    ObservationDataset, PropertyClaim, PropertyKey, PropertyValue, Provenance, QueryPoint,
    SelectionPolicy, UncertaintyModel,
};
use fs_material::state_point::{
    MaterialPropertySelection, OrthotropicRequirementSet, PoissonReciprocityRule,
    ReferenceRatioOrthotropicStatePoint,
    resolve_orthotropic_elastic_state_point_from_reference_ratios,
};
use fs_modal::SliceOptions;
use fs_plate::directional_panel::{
    DENSITY_DIMS, DirectionalPanelBinding, DirectionalPanelError, DirectionalPanelStrip,
    LumberPlatePlane, MODULUS_DIMS, PanelSizingPolicy, lumber_plate_section_from_resolved_state,
    navier_ss_orthotropic_mode_hz, navier_ss_orthotropic_sinusoidal_deflection_m,
};
use fs_plate::{AssemblyOptions, EdgeSupport, PlateMesh, assemble, modes};
use fs_qty::Dims;

fn oracle_prov(label: &str) -> Provenance {
    Provenance {
        source: format!("fs-plate directional_panel oracle: {label}"),
        license: "CC0-1.0".to_string(),
        artifact: None,
    }
}

fn synthetic_panel_pack(
    pack_id: &str,
    e_major_pa: f64,
    e_minor_pa: f64,
    rho_kg_m3: f64,
    g_planar_pa: Option<f64>,
) -> NormalizedPack {
    let mut claims = ClaimSet::new();
    let obs = claims
        .register_observation(ObservationDataset {
            specimen: format!("{pack_id} panel specimen"),
            method: "analytical-oracle".to_string(),
            artifact: hash_bytes(pack_id.as_bytes()),
            caveats: "1-D directional bending panel without in-plane G12/nu12".to_string(),
            provenance: oracle_prov(pack_id),
        })
        .expect("obs");

    let mut add = |name: &str, dims: Dims, value: f64, validity: ValidityDomain| {
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new(name, dims),
                value: PropertyValue::Scalar { value, dims },
                validity,
                uncertainty: UncertaintyModel::Unstated,
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                observations: vec![obs],
                provenance: oracle_prov(pack_id),
            })
            .expect("insert claim");
    };

    add(
        "bending-modulus",
        MODULUS_DIMS,
        e_major_pa,
        ValidityDomain::unconstrained().with("load-parallel", 1.0, 1.0),
    );
    add(
        "bending-modulus",
        MODULUS_DIMS,
        e_minor_pa,
        ValidityDomain::unconstrained().with("load-parallel", 0.0, 0.0),
    );
    add(
        "density",
        DENSITY_DIMS,
        rho_kg_m3,
        ValidityDomain::unconstrained(),
    );
    if let Some(g_r) = g_planar_pa {
        add(
            "planar-shear-modulus",
            MODULUS_DIMS,
            g_r,
            ValidityDomain::unconstrained(),
        );
    }

    NormalizedPack::new(
        pack_id,
        "fs-plate-test-v1",
        hash_bytes(pack_id.as_bytes()),
        "test-only panel oracle",
        claims,
        Vec::new(),
        Vec::new(),
    )
    .expect("pack")
}

#[test]
fn directional_panel_strip_matches_exact_eb_timoshenko_energy_and_refuses_2d_plate() {
    let pack = synthetic_panel_pack(
        "oracle-osb4-30mm",
        8.1e9,
        3.0e9,
        600.0,
        Some(40.0e6),
    );
    let binding = DirectionalPanelBinding {
        label: "Oracle OSB/4 30mm".to_string(),
        pack,
        nominal_thickness_m: 0.030,
        major_modulus_key: PropertyKey::new("bending-modulus", MODULUS_DIMS),
        major_modulus_query: QueryPoint::new().with("load-parallel", 1.0).expect("q1"),
        minor_modulus_key: PropertyKey::new("bending-modulus", MODULUS_DIMS),
        minor_modulus_query: QueryPoint::new().with("load-parallel", 0.0).expect("q0"),
        density_key: PropertyKey::new("density", DENSITY_DIMS),
        density_query: QueryPoint::new(),
        planar_shear_modulus: Some((
            PropertyKey::new("planar-shear-modulus", MODULUS_DIMS),
            QueryPoint::new(),
        )),
        in_plane_shear_modulus: None,
        in_plane_poisson_ratio: None,
        selection: SelectionPolicy::SingleClaimOnly,
    };

    let strip = DirectionalPanelStrip::resolve(&binding).expect("resolve panel strip");

    // 1. Fail-closed refusal when trying to claim a 2-D continuum plate without G_12 & nu_12.
    let err = strip
        .try_into_2d_plate_section(0.0)
        .expect_err("1-D bending panel must refuse 2-D continuum plate promotion");
    assert!(
        matches!(
            err,
            DirectionalPanelError::InsufficientConstantsFor2DPlate { .. }
        ),
        "expected InsufficientConstantsFor2DPlate, got {err:?}"
    );

    // 2. Fixed-geometry 3-point bending & Timoshenko rolling shear check.
    let rep_geo = strip
        .evaluate_strip_bending(0.60, 0.20, 1000.0, PanelSizingPolicy::FixedGeometry)
        .expect("fixed-geometry bending");
    assert!(rep_geo.matches_declared_thickness);
    assert!((rep_geo.modulus_anisotropy_ratio - 2.7).abs() < 1.0e-12);
    assert!(rep_geo.major.relative_energy_defect < 1.0e-14);
    assert!(rep_geo.minor.relative_energy_defect < 1.0e-14);

    // Independent exact calculation for 0.60 m x 0.20 m x 0.030 m under F = 1000 N:
    // I = 0.20 * 0.030^3 / 12 = 4.5e-7 m^4, A = 0.006 m^2.
    let i_m4 = 0.20 * 0.030_f64 * 0.030 * 0.030 / 12.0;
    let delta_eb_maj = 1000.0 * 0.60 * 0.60 * 0.60 / (48.0 * 8.1e9 * i_m4);
    let delta_sh = 1000.0 * 0.60 / (4.0 * (5.0 / 6.0) * 40.0e6 * 0.006);
    assert!((rep_geo.major.eb_deflection_m - delta_eb_maj).abs() < 1.0e-14);
    assert!((rep_geo.major.shear_deflection_m.expect("shear") - delta_sh).abs() < 1.0e-14);
    // Timoshenko frequency is strictly lower than Euler-Bernoulli due to rolling shear flexibility.
    assert!(
        rep_geo.major.timoshenko_fundamental_hz.expect("timo") < rep_geo.major.eb_fundamental_hz
    );

    // 3. Fixed-areal-mass policy scales thickness inversely with density.
    let rep_mass = strip
        .evaluate_strip_bending(
            0.60,
            0.20,
            1000.0,
            PanelSizingPolicy::FixedArealMass {
                target_areal_mass_kg_m2: 12.0,
            },
        )
        .expect("fixed-mass bending");
    assert!(!rep_mass.matches_declared_thickness);
    assert!((rep_mass.effective_thickness_m - 0.020).abs() < 1.0e-14);
    assert!((rep_mass.areal_mass_kg_m2 - 12.0).abs() < 1.0e-14);
    assert!(rep_mass.major.relative_energy_defect < 1.0e-14);
}

#[test]
fn lumber_plate_rotation_preserves_square_symmetry_and_shifts_rectangular_modes() {
    // Douglas-fir coast 12% MC constants (FPL GTR-282).
    let mut db = ClaimSet::new();
    let obs = db
        .register_observation(ObservationDataset {
            specimen: "Douglas-fir coast 12% MC".to_string(),
            method: "FPL-GTR-282 ch5".to_string(),
            artifact: hash_bytes(b"douglas-fir-oracle"),
            caveats: "unit-level orthotropic plate oracle".to_string(),
            provenance: oracle_prov("douglas-fir"),
        })
        .expect("obs");
    let mut add = |name: &str, dims: Dims, value: f64| {
        db.insert_claim(PropertyClaim {
            key: PropertyKey::new(name, dims),
            value: PropertyValue::Scalar { value, dims },
            validity: ValidityDomain::unconstrained().with("moisture_content", 0.12, 0.12),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            observations: vec![obs],
            provenance: oracle_prov("douglas-fir"),
        })
        .expect("claim");
    };
    add("young_modulus_longitudinal", MODULUS_DIMS, 14.74e9);
    add("er_over_el", Dims::NONE, 0.068);
    add("et_over_el", Dims::NONE, 0.050);
    add("glr_over_el", Dims::NONE, 0.064);
    add("glt_over_el", Dims::NONE, 0.078);
    add("grt_over_el", Dims::NONE, 0.007);
    add("nu_lr", Dims::NONE, 0.292);
    add("nu_lt", Dims::NONE, 0.449);
    add("nu_rt", Dims::NONE, 0.390);
    add("density", DENSITY_DIMS, 537.6);

    let card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: "douglas-fir-oracle".into(),
            phase: "clear wood".into(),
            process: "12% MC".into(),
            revision: 0,
        },
        db,
        vec![],
    )
    .expect("card");
    let pt = QueryPoint::new().with("moisture_content", 0.12).expect("q");
    let ReferenceRatioOrthotropicStatePoint::Full3d(state) =
        resolve_orthotropic_elastic_state_point_from_reference_ratios(
            &card,
            &pt,
            MaterialPropertySelection::SingleClaimOnly,
            0.01,
            OrthotropicRequirementSet::Full3d,
            PoissonReciprocityRule::MajorRatios,
        )
        .expect("resolve Full3d")
    else {
        panic!("expected Full3d");
    };

    let sec_0 = lumber_plate_section_from_resolved_state(
        &state,
        LumberPlatePlane::LongitudinalTangential,
        0.012,
        0.0,
    )
    .expect("0 deg section");
    let sec_90 = lumber_plate_section_from_resolved_state(
        &state,
        LumberPlatePlane::LongitudinalTangential,
        0.012,
        FRAC_PI_2,
    )
    .expect("90 deg section");

    // 1. Exact square-plate 90-deg rotation invariance on Navier analytical modes.
    let f11_sq_0 = navier_ss_orthotropic_mode_hz(&sec_0, 0.40, 0.40, 1, 1).expect("f11 0");
    let f11_sq_90 = navier_ss_orthotropic_mode_hz(&sec_90, 0.40, 0.40, 1, 1).expect("f11 90");
    assert!((f11_sq_0 - f11_sq_90).abs() / f11_sq_0 < 1.0e-13);

    // 2. Rectangular 0.60 m x 0.30 m plate: rotating grain from long axis (0 deg) to
    // short axis (90 deg) dramatically stiffens the fundamental mode and reduces deflection.
    let (a, b) = (0.60, 0.30);
    let f11_rect_0 = navier_ss_orthotropic_mode_hz(&sec_0, a, b, 1, 1).expect("rect 0");
    let f11_rect_90 = navier_ss_orthotropic_mode_hz(&sec_90, a, b, 1, 1).expect("rect 90");
    let w_rect_0 =
        navier_ss_orthotropic_sinusoidal_deflection_m(&sec_0, a, b, 1000.0).expect("w 0");
    let w_rect_90 =
        navier_ss_orthotropic_sinusoidal_deflection_m(&sec_90, a, b, 1000.0).expect("w 90");

    // Verify against real fs-plate DKT FEM modal solve on 16x12 mesh.
    let mesh = PlateMesh::rectangle(a, b, 16, 12);
    let boundary = PlateMesh::rectangle_boundary(16, 12);
    let opts = AssemblyOptions {
        pretension: 0.0,
        support: EdgeSupport::SimplySupported,
    };
    let m0 = assemble(&mesh, &sec_0, &boundary, &[], &opts).expect("assemble 0");
    let m90 = assemble(&mesh, &sec_90, &boundary, &[], &opts).expect("assemble 90");

    let w0_rad = 2.0 * PI * f11_rect_0;
    let w90_rad = 2.0 * PI * f11_rect_90;
    let rep0 = modes(&m0, (0.5 * w0_rad * w0_rad, 1.5 * w0_rad * w0_rad), &SliceOptions::default())
        .expect("modes 0");
    let rep90 = modes(
        &m90,
        (0.5 * w90_rad * w90_rad, 1.5 * w90_rad * w90_rad),
        &SliceOptions::default(),
    )
    .expect("modes 90");

    let fem_f0 = rep0.modes[0].lambda.sqrt() / (2.0 * PI);
    let fem_f90 = rep90.modes[0].lambda.sqrt() / (2.0 * PI);
    let err0 = (fem_f0 - f11_rect_0).abs() / f11_rect_0;
    let err90 = (fem_f90 - f11_rect_90).abs() / f11_rect_90;

    println!(
        "lumber_rect_plate: f0_fem={fem_f0:.2}Hz (navier={f11_rect_0:.2}Hz err={err0:.4}) f90_fem={fem_f90:.2}Hz (navier={f11_rect_90:.2}Hz err={err90:.4}) ratio={:.3} w_ratio={:.3}",
        fem_f90 / fem_f0,
        w_rect_0 / w_rect_90
    );
    assert!(err0 < 0.03, "0-deg DKT vs Navier error {err0}");
    assert!(err90 < 0.03, "90-deg DKT vs Navier error {err90}");
    assert!(fem_f90 > 2.2 * fem_f0, "90-deg grain across short span must stiffen >2.2x");
    assert!(w_rect_0 > 4.5 * w_rect_90, "sinusoidal deflection must drop >4.5x");
}
