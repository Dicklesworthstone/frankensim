//! Unit, analytical Classical Laminate Theory (CLT), FSDT, native DKT FEM,
//! thermal curvature/residual-stress, and refusal tests for `fs_plate::laminate`
//! (`frankensim-7sga6.5.5` A05 & `frankensim-7sga6.4.7` B07).

#![deny(unsafe_code)]

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

use fs_blake3::hash_bytes;
use fs_evidence::ValidityDomain;
use fs_matdb::{
    ClaimSet, InterpolationPolicy, NormalizedPack, ObservationDataset, PropertyClaim, PropertyKey,
    PropertyValue, Provenance, QueryPoint, SelectionPolicy, UncertaintyModel,
};
use fs_modal::SliceOptions;
use fs_plate::directional_panel::navier_ss_orthotropic_mode_hz;
use fs_plate::laminate::{
    DENSITY_DIMS, LaminateError, LaminateLayup, LaminateResultants, MODULUS_DIMS,
    OrthotropicPlySpec, PackScalarBinding, PlyModeLimits, PlyStrengthMode, PoissonProvenance,
    SourcedPlyBinding, SourcedPoissonBinding, resolve_ply_from_pack,
    resolve_ply_sensitivity_bracket,
};
use fs_plate::{AssemblyOptions, EdgeSupport, PlateMesh, assemble, modes};

fn oracle_prov(tag: &str) -> Provenance {
    Provenance {
        source: format!("fs-plate laminate oracle: {tag}"),
        license: "CC0-1.0".to_string(),
        artifact: None,
    }
}

fn cfrp_im7_8552_ply() -> OrthotropicPlySpec {
    // NCAMP CAM-RP-2009-015 Rev B Hexcel 8552/IM7 UD tape RTD measured means.
    OrthotropicPlySpec {
        label: "Hexcel IM7/8552 UD RTD".to_string(),
        source_pack_id: "cfrp-im7-8552-tape-ncamp-cam-rp-2009-015".to_string(),
        e1_pa: 162_095.74e6,
        e2_pa: 8_963.18e6,
        nu12: 0.316,
        poisson_provenance: PoissonProvenance::MeasuredFromPack,
        g12_pa: 4_688.43e6,
        density_kg_m3: 1580.0,
        transverse_shear_pa: Some((4_688.43e6, 3_200.0e6)),
        thermal_expansion_per_k: Some((-0.1e-6, 25.0e-6)),
        mode_limits: PlyModeLimits {
            axis1_tensile_strength_pa: Some(2_500.0e6),
            axis2_tensile_strength_pa: Some(64.0e6),
            shear_stress_02_percent_offset_pa: None,
            shear_stress_5_percent_strain_pa: None,
        },
        receipt_hashes: vec![hash_bytes(b"cfrp-im7-8552-oracle")],
    }
}

#[test]
fn clt_symmetric_cross_ply_and_quasi_isotropic_match_closed_form_and_dkt_fem() {
    let ply = cfrp_im7_8552_ply();
    let t_ply = 0.000_184; // 0.184 mm nominal cured UD ply thickness

    // 1. Unidirectional [0]_8 must reproduce single-layer orthotropic PlateSection identically.
    let ud_0 = LaminateLayup::uniform_material_from_degrees(&ply, t_ply, &[0.0; 8])
        .expect("build [0]_8");
    assert!(ud_0.is_symmetric());
    let sec_ud = ud_0.to_plate_section().expect("UD PlateSection");
    let eff_ud = ud_0.effective_moduli().expect("UD effective moduli");
    assert!((eff_ud.ex_membrane_pa - ply.e1_pa).abs() / ply.e1_pa < 1.0e-13);
    assert!((eff_ud.ey_membrane_pa - ply.e2_pa).abs() / ply.e2_pa < 1.0e-13);
    assert!((eff_ud.gxy_membrane_pa - ply.g12_pa).abs() / ply.g12_pa < 1.0e-13);
    assert!((eff_ud.nuxy_membrane - ply.nu12).abs() < 1.0e-13);
    assert!((eff_ud.ex_flexural_pa - ply.e1_pa).abs() / ply.e1_pa < 1.0e-13);

    // 2. Symmetric cross-ply [0/90/90/0] vs [90/0/0/90]:
    // Identical in-plane membrane stiffness A_11 == A_22,
    // but outer 0-deg plies dominate bending D_11 >> D_22 (exact analytical ratio!).
    let cp_0_out = LaminateLayup::uniform_material_from_degrees(
        &ply,
        t_ply,
        &[0.0, 90.0, 90.0, 0.0],
    )
    .expect("[0/90]_S");
    let cp_90_out = LaminateLayup::uniform_material_from_degrees(
        &ply,
        t_ply,
        &[90.0, 0.0, 0.0, 90.0],
    )
    .expect("[90/0]_S");
    assert!(cp_0_out.is_symmetric());
    assert!(cp_90_out.is_symmetric());
    // Membrane isotropy in x/y for balanced 50/50 cross-ply:
    assert!((cp_0_out.a_n_m[0] - cp_0_out.a_n_m[4]).abs() / cp_0_out.a_n_m[0] < 1.0e-13);
    assert!((cp_0_out.a_n_m[0] - cp_90_out.a_n_m[0]).abs() / cp_0_out.a_n_m[0] < 1.0e-13);
    // Exact analytical cross-ply bending ratio for equal-thickness 4-ply [0/90]_S:
    // Outer plies carry 7/8 of h^3/12, inner plies carry 1/8!
    let q = ply.reduced_stiffness_q().expect("Q");
    let h = 4.0 * t_ply;
    let h3_12 = h * h * h / 12.0;
    let d11_exact = h3_12 * (7.0 * q[0] + 1.0 * q[4]) / 8.0;
    let d22_exact = h3_12 * (1.0 * q[0] + 7.0 * q[4]) / 8.0;
    assert!((cp_0_out.d_n_m[0] - d11_exact).abs() / d11_exact < 1.0e-13);
    assert!((cp_0_out.d_n_m[4] - d22_exact).abs() / d22_exact < 1.0e-13);
    assert!((cp_90_out.d_n_m[0] - d22_exact).abs() / d22_exact < 1.0e-13);
    assert!((cp_90_out.d_n_m[4] - d11_exact).abs() / d11_exact < 1.0e-13);

    // 3. Quasi-isotropic [0/+45/-45/90]_S membrane stiffness must be invariant under
    // arbitrary laminate rotation (e.g. +27 deg), while bending D16/D26 is non-zero!
    let qi = LaminateLayup::uniform_material_from_degrees(
        &ply,
        t_ply,
        &[0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0],
    )
    .expect("QI laminate");
    let qi_rot = qi.rotated(27.0_f64.to_radians()).expect("rotated QI");
    assert!(qi.is_symmetric() && qi_rot.is_symmetric());
    assert!((qi.a_n_m[0] - qi.a_n_m[4]).abs() / qi.a_n_m[0] < 1.0e-13);
    assert!((qi.a_n_m[0] - qi_rot.a_n_m[0]).abs() / qi.a_n_m[0] < 1.0e-12);
    assert!(qi.a_n_m[2].abs() / qi.a_n_m[0] < 1.0e-13);
    assert!(qi_rot.a_n_m[2].abs() / qi_rot.a_n_m[0] < 1.0e-12);
    // Exact isotropic relation A_66 = (A_11 - A_12) / 2 in membrane:
    let a66_iso = 0.5 * (qi.a_n_m[0] - qi.a_n_m[1]);
    assert!((qi.a_n_m[8] - a66_iso).abs() / a66_iso < 1.0e-13);
    // Stacking order still creates non-zero D16/D26 bend-twist coupling:
    assert!(qi.d_n_m[2].abs() > 1.0e-4 * qi.d_n_m[0]);

    // 4. Native fs-plate DKT FEM modal solve on rectangular 0.30 m x 0.15 m panel:
    // comparing [0/90]_S vs [90/0]_S (swap outer plies -> dramatic frequency jump across short span!)
    let (a, b) = (0.30, 0.15);
    let sec_0_out = cp_0_out.to_plate_section().expect("sec [0/90]_S");
    let sec_90_out = cp_90_out.to_plate_section().expect("sec [90/0]_S");
    let nav_0 = navier_ss_orthotropic_mode_hz(&sec_0_out, a, b, 1, 1).expect("nav 0");
    let nav_90 = navier_ss_orthotropic_mode_hz(&sec_90_out, a, b, 1, 1).expect("nav 90");

    let mesh = PlateMesh::rectangle(a, b, 14, 10);
    let boundary = PlateMesh::rectangle_boundary(14, 10);
    let opts = AssemblyOptions {
        pretension: 0.0,
        support: EdgeSupport::SimplySupported,
    };
    let m0 = assemble(&mesh, &sec_0_out, &boundary, &[], &opts).expect("assemble [0/90]_S");
    let m90 = assemble(&mesh, &sec_90_out, &boundary, &[], &opts).expect("assemble [90/0]_S");
    let w0 = 2.0 * PI * nav_0;
    let w90 = 2.0 * PI * nav_90;
    let r0 = modes(&m0, (0.5 * w0 * w0, 1.5 * w0 * w0), &SliceOptions::default()).expect("modes 0");
    let r90 =
        modes(&m90, (0.5 * w90 * w90, 1.5 * w90 * w90), &SliceOptions::default()).expect("modes 90");
    let fem_0 = r0.modes[0].lambda.sqrt() / (2.0 * PI);
    let fem_90 = r90.modes[0].lambda.sqrt() / (2.0 * PI);
    let err_0 = (fem_0 - nav_0).abs() / nav_0;
    let err_90 = (fem_90 - nav_90).abs() / nav_90;
    assert!(err_0 < 0.03, "DKT vs Navier err_0={err_0}");
    assert!(err_90 < 0.03, "DKT vs Navier err_90={err_90}");
    // Putting 90-deg plies on the outside across the short 0.15 m span increases
    // f11 by the exact Navier cross-ply factor (~1.87x for IM7/8552 at a/b = 2):
    assert!(fem_90 > 1.80 * fem_0, "expected fem_90/fem_0 > 1.80, got {}", fem_90 / fem_0);
    assert!(
        ((fem_90 / fem_0) - (nav_90 / nav_0)).abs() < 0.05,
        "DKT ratio {:.4} drifted from Navier ratio {:.4}",
        fem_90 / fem_0,
        nav_90 / nav_0
    );

    // 5. Off-axis 45-deg modulus matches exact compliance transformation and UD PlateSection.
    let ex_45 = ply.off_axis_young_modulus_pa(FRAC_PI_4).expect("E_x(45)");
    let ud_45 = ud_0.rotated(FRAC_PI_4).expect("UD rotated 45");
    let eff_45 = ud_45.effective_moduli().expect("eff 45");
    assert!((eff_45.ex_membrane_pa - ex_45).abs() / ex_45 < 1.0e-12);
    assert!(ex_45 < 0.20 * ply.e1_pa, "45-deg CFRP drops sharply from fiber modulus");
    // Confirm UD [0]_8 PlateSection matches rotated [90]_8 on square plate.
    let sec_ud_90 = ud_0.rotated(FRAC_PI_2).expect("UD 90").to_plate_section().expect("sec 90");
    let f_sq_0 = navier_ss_orthotropic_mode_hz(&sec_ud, 0.25, 0.25, 1, 1).expect("sq 0");
    let f_sq_90 = navier_ss_orthotropic_mode_hz(&sec_ud_90, 0.25, 0.25, 1, 1).expect("sq 90");
    assert!((f_sq_0 - f_sq_90).abs() / f_sq_0 < 1.0e-13);

    println!(
        "clt_cfrp_oracle: [0/90]_S f11_fem={fem_0:.2}Hz (nav={nav_0:.2}Hz) [90/0]_S f11_fem={fem_90:.2}Hz (nav={nav_90:.2}Hz) Ex_45={:.2}GPa QI_Ex={:.2}GPa",
        ex_45 * 1e-9,
        qi.effective_moduli().unwrap().ex_membrane_pa * 1e-9
    );
}

#[test]
fn unsymmetric_thermal_warping_residual_stress_equilibrium_and_refusals() {
    let ply = cfrp_im7_8552_ply();
    let t_ply = 0.000_250;

    // 1. Unsymmetric [0/90] laminate has B != 0 -> MUST refuse direct 2-D PlateSection!
    let unsym = LaminateLayup::uniform_material_from_degrees(&ply, t_ply, &[0.0, 90.0])
        .expect("unsym [0/90]");
    assert!(!unsym.is_symmetric());
    assert!(unsym.relative_coupling_norm > 0.25);
    let err = unsym
        .to_plate_section()
        .expect_err("unsymmetric laminate must refuse pure-bending PlateSection");
    assert!(matches!(
        err,
        LaminateError::UnsymmetricLaminateForPlateSection { .. }
    ));

    // Under cooldown delta_T = -150 K (free edges: N_mech = 0, M_mech = 0),
    // unsymmetric [0/90] MUST warp into a saddle shape (kappa_x = -kappa_y != 0)
    // and ply stresses MUST integrate back to identically zero N and M!
    let free = LaminateResultants::default();
    let st_unsym = unsym
        .solve_midplane(&free, Some(-150.0))
        .expect("unsym thermal warp");
    assert!(st_unsym.relative_residual < 1.0e-13);
    assert!(st_unsym.curvature_1_m[0].abs() > 1.0);
    assert!(
        (st_unsym.curvature_1_m[0] + st_unsym.curvature_1_m[1]).abs()
            / st_unsym.curvature_1_m[0].abs()
            < 1.0e-12,
        "antisymmetric [0/90] thermal saddle curvature must satisfy kappa_x = -kappa_y"
    );
    let audit_unsym = unsym
        .recover_ply_stresses(&free, Some(-150.0), &st_unsym)
        .expect("recover unsym stresses");
    assert!(audit_unsym.max_force_equilibrium_err_n_m < 1.0e-7);
    assert!(audit_unsym.max_moment_equilibrium_err_n < 1.0e-10);

    // 2. Symmetric [0/90]_S under cooldown delta_T = -150 K stays flat (kappa = 0),
    // develops self-equilibrating residual transverse tension in matrix (+sigma_2 > 0)
    // and fiber compression (-sigma_1 < 0), and integrates to N = 0, M = 0.
    let sym = LaminateLayup::uniform_material_from_degrees(&ply, t_ply, &[0.0, 90.0, 90.0, 0.0])
        .expect("sym [0/90]_S");
    let st_sym = sym
        .solve_midplane(&free, Some(-150.0))
        .expect("sym thermal solve");
    assert!(st_sym.relative_residual < 1.0e-13);
    assert!(st_sym.curvature_1_m.iter().all(|k| k.abs() < 1.0e-12));
    let audit_sym = sym
        .recover_ply_stresses(&free, Some(-150.0), &st_sym)
        .expect("recover sym stresses");
    assert!(audit_sym.max_force_equilibrium_err_n_m < 1.0e-7);
    assert!(audit_sym.max_moment_equilibrium_err_n < 1.0e-10);
    // Transverse matrix stress is tensile (+sigma_2 > 0) during cooldown; axis-1 is compressive!
    let ply0 = &audit_sym.plies[0];
    assert!(ply0.stress_material_bottom_pa[1] > 10.0e6);
    assert!(ply0.stress_material_bottom_pa[0] < -10.0e6);
    // Checking axis-2 tension against measured axis-2 tensile strength succeeds:
    let util_t2 = sym
        .check_ply_mode_utilization(ply0, PlyStrengthMode::Axis2Tension)
        .expect("compatible tension check");
    assert!(util_t2 > 0.2 && util_t2 < 1.0);
    // Checking compressive sigma_1 against tension-only axis-1 strength MUST refuse!
    assert!(matches!(
        sym.check_ply_mode_utilization(ply0, PlyStrengthMode::Axis1Tension),
        Err(LaminateError::UnsupportedStrengthMode { .. })
    ));
    // Checking unmeasured shear mode MUST refuse!
    assert!(matches!(
        sym.check_ply_mode_utilization(ply0, PlyStrengthMode::InPlaneShearOffset02Percent),
        Err(LaminateError::UnsupportedStrengthMode { .. })
    ));

    // 3. FSDT strip deflection adds positive transverse shear compliance to bending.
    let (w_tot, w_bend, w_shear) = sym
        .fsdt_strip_center_deflection_m(0.10, 5_000.0)
        .expect("FSDT deflection");
    assert!(w_bend > 0.0 && w_shear > 0.0 && (w_tot - (w_bend + w_shear)).abs() < 1.0e-15);

    // 4. Pack lacking measured nu_12 MUST refuse single-point resolve_ply_from_pack,
    // while explicit sensitivity bracket succeeds with ExplicitSensitivityEndpoint provenance.
    let mut claims = ClaimSet::new();
    let obs = claims
        .register_observation(ObservationDataset {
            specimen: "s2-glass-no-nu".into(),
            method: "synthetic-oracle".into(),
            artifact: hash_bytes(b"s2-glass-no-nu"),
            caveats: "no nu12".into(),
            provenance: oracle_prov("gfrp"),
        })
        .expect("obs");
    for (name, dims, val) in [
        ("e1", MODULUS_DIMS, 28.5e9),
        ("e2", MODULUS_DIMS, 27.5e9),
        ("g12", MODULUS_DIMS, 3.8e9),
        ("rho", DENSITY_DIMS, 1790.0),
    ] {
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new(name, dims),
                value: PropertyValue::Scalar { value: val, dims },
                validity: ValidityDomain::unconstrained(),
                uncertainty: UncertaintyModel::Unstated,
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                observations: vec![obs],
                provenance: oracle_prov("gfrp"),
            })
            .expect("claim");
    }
    let pack = NormalizedPack::new(
        "oracle-gfrp-no-nu12",
        "test-v1",
        hash_bytes(b"oracle-gfrp-no-nu12"),
        "no nu12",
        claims,
        vec![],
        vec![],
    )
    .expect("pack");

    let binding = SourcedPlyBinding {
        label: "Oracle GFRP".into(),
        pack,
        e1: PackScalarBinding {
            key: PropertyKey::new("e1", MODULUS_DIMS),
            query: QueryPoint::new(),
        },
        e2: PackScalarBinding {
            key: PropertyKey::new("e2", MODULUS_DIMS),
            query: QueryPoint::new(),
        },
        g12: PackScalarBinding {
            key: PropertyKey::new("g12", MODULUS_DIMS),
            query: QueryPoint::new(),
        },
        nu12: SourcedPoissonBinding::UnmeasuredInPack,
        density: PackScalarBinding {
            key: PropertyKey::new("rho", DENSITY_DIMS),
            query: QueryPoint::new(),
        },
        transverse_shear: None,
        thermal_expansion: None,
        axis1_tensile_strength: None,
        axis2_tensile_strength: None,
        shear_stress_02_percent_offset: None,
        shear_stress_5_percent_strain: None,
        selection: SelectionPolicy::SingleClaimOnly,
    };
    assert!(matches!(
        resolve_ply_from_pack(&binding),
        Err(LaminateError::MissingPoissonRatio { .. })
    ));
    let (p_lo, p_hi) = resolve_ply_sensitivity_bracket(&binding, 0.10, 0.25).expect("bracket");
    assert_eq!(
        p_lo.poisson_provenance,
        PoissonProvenance::ExplicitSensitivityEndpoint {
            nu12_min: 0.10,
            nu12_max: 0.25,
        }
    );
    assert!(p_hi.reduced_stiffness_q().unwrap()[0] > p_lo.reduced_stiffness_q().unwrap()[0]);
    // Unadmissible nu12 >= sqrt(E1/E2) must refuse IndefiniteReducedStiffness:
    assert!(matches!(
        resolve_ply_sensitivity_bracket(&binding, 0.10, 1.05),
        Err(LaminateError::IndefiniteReducedStiffness { .. })
    ));
}

#[test]
fn cubic_crystal_001_wafer_anisotropy_born_stability_and_non_cubic_refusal() {
    // NASA RP-1057 single-crystal silicon cubic elastic constants at 25 C [Pa].
    let (c11, c12, c44, rho) = (165.773e9, 63.924e9, 79.619e9, 2329.0);
    let zener = OrthotropicPlySpec::zener_anisotropy_ratio(c11, c12, c44).expect("Zener A");
    assert!(
        (zener - 1.563_471_413_563_216).abs() < 1.0e-12,
        "unexpected Si Zener ratio: {zener}"
    );

    // Build exact 6x6 cubic stiffness tensor and validate from_resolved_cubic_elastic_tensor.
    let mut c6 = [[0.0_f64; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            c6[i][j] = if i == j { c11 } else { c12 };
        }
    }
    for i in 3..6 {
        c6[i][i] = c44;
    }
    let si_ply = OrthotropicPlySpec::from_resolved_cubic_elastic_tensor(
        "Si(001) 25C".into(),
        "silicon-cubic-25c-nasa-rp1057".into(),
        &c6,
        rho,
        Some((2.57e-6, 2.57e-6)),
        vec![hash_bytes(b"si-cubic-oracle")],
    )
    .expect("build Si(001) ply");

    // Exact <100> and <110> (45 deg) Young's moduli of (001) silicon wafer:
    let e_100_exact = (c11 - c12) * (c11 + 2.0 * c12) / (c11 + c12);
    let nu_100_exact = c12 / (c11 + c12);
    assert!((si_ply.e1_pa - e_100_exact).abs() / e_100_exact < 1.0e-14);
    assert!((si_ply.nu12 - nu_100_exact).abs() < 1.0e-14);
    let e_110 = si_ply.off_axis_young_modulus_pa(FRAC_PI_4).expect("E_<110>");
    let e_110_exact = 4.0 * c44 * (c11 - c12) * (c11 + 2.0 * c12)
        / (2.0 * c44 * c11 + (c11 - c12) * (c11 + 2.0 * c12));
    assert!((e_110 - e_110_exact).abs() / e_110_exact < 1.0e-13);
    assert!(
        (e_110 / e_100_exact - 1.299).abs() < 0.002,
        "Si <110>/<100> ratio should be ~1.299, got {}",
        e_110 / e_100_exact
    );

    // DKT FEM modal comparison on slender 0.06 m x 0.015 m (001) wafer strip:
    // rotating crystal [100] by 45 deg aligns stiffer <110> along both plate edges,
    // raising the fundamental frequency cleanly above the [100] strip!
    let t = 0.000_525; // standard 525 um silicon wafer
    let layup_100 = LaminateLayup::uniform_material_from_degrees(&si_ply, t, &[0.0]).expect("<100>");
    let layup_110 = layup_100.rotated(FRAC_PI_4).expect("<110>");
    let sec_100 = layup_100.to_plate_section().expect("sec <100>");
    let sec_110 = layup_110.to_plate_section().expect("sec <110>");
    let (a, b) = (0.06, 0.015);
    let nav_100 = navier_ss_orthotropic_mode_hz(&sec_100, a, b, 1, 1).expect("nav <100>");
    let nav_110 = navier_ss_orthotropic_mode_hz(&sec_110, a, b, 1, 1).expect("nav <110>");
    let mesh = PlateMesh::rectangle(a, b, 14, 6);
    let boundary = PlateMesh::rectangle_boundary(14, 6);
    let opts = AssemblyOptions {
        pretension: 0.0,
        support: EdgeSupport::SimplySupported,
    };
    let m100 = assemble(&mesh, &sec_100, &boundary, &[], &opts).expect("assemble <100>");
    let m110 = assemble(&mesh, &sec_110, &boundary, &[], &opts).expect("assemble <110>");
    let w100 = 2.0 * PI * nav_100;
    let w110 = 2.0 * PI * nav_110;
    let f100 = modes(&m100, (0.5 * w100 * w100, 1.5 * w100 * w100), &SliceOptions::default())
        .expect("modes <100>")
        .modes[0]
        .lambda
        .sqrt()
        / (2.0 * PI);
    let f110 = modes(&m110, (0.5 * w110 * w110, 1.5 * w110 * w110), &SliceOptions::default())
        .expect("modes <110>")
        .modes[0]
        .lambda
        .sqrt()
        / (2.0 * PI);
    assert!((f100 - nav_100).abs() / nav_100 < 0.03);
    assert!((f110 - nav_110).abs() / nav_110 < 0.03);
    // For (001) Si at a/b = 4, rotating [100] -> [110] raises Q11 by +20.3% while
    // lowering Q12 + 2*Q66, yielding exact analytical frequency ratio nav_110/nav_100 ~= 1.050.
    assert!(
        f110 > 1.04 * f100,
        "<110> wafer strip must be measurably stiffer than <100>: f100={f100:.2}Hz f110={f110:.2}Hz"
    );
    assert!(
        ((f110 / f100) - (nav_110 / nav_100)).abs() < 0.015,
        "DKT <110>/<100> ratio {:.4} drifted from Navier {:.4}",
        f110 / f100,
        nav_110 / nav_100
    );

    // Refusals: Born-unstable cubic constants and broken cubic symmetry MUST fail.
    assert!(OrthotropicPlySpec::zener_anisotropy_ratio(100e9, 105e9, 50e9).is_err());
    assert!(OrthotropicPlySpec::zener_anisotropy_ratio(100e9, -60e9, 50e9).is_err());
    let mut bad_c6 = c6;
    bad_c6[1][1] *= 1.05; // breaks C11 == C22 cubic symmetry
    assert!(
        OrthotropicPlySpec::from_resolved_cubic_elastic_tensor(
            "NonCubic".into(),
            "bad".into(),
            &bad_c6,
            rho,
            None,
            vec![],
        )
        .is_err()
    );
    let mut bad_coupling = c6;
    bad_coupling[0][3] = 1.0e9; // breaks zero shear-normal coupling
    assert!(
        OrthotropicPlySpec::from_resolved_cubic_elastic_tensor(
            "Coupled".into(),
            "bad".into(),
            &bad_coupling,
            rho,
            None,
            vec![],
        )
        .is_err()
    );

    println!(
        "si_cubic_oracle: Zener_A={zener:.4} E_<100>={:.2}GPa E_<110>={:.2}GPa f11_<100>={f100:.1}Hz f11_<110>={f110:.1}Hz",
        e_100_exact * 1e-9,
        e_110 * 1e-9
    );
}
