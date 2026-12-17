//! Canonical Phase E6 release gate (`e6.active_materials`) for bead
//! `frankensim-ext-active-materials-wccu`, exercising the landed production
//! active-material constitutive owners in `fs-material`:
//!
//! 1. **Piezoelectric (`LongitudinalPiezoelectric` + 3-D `TensorPiezoelectric`):**
//!    - Source-card resolution with retained `card_identity()` lineage.
//!    - Direct/converse constitutive reciprocity from one convex quadratic
//!      energy potential `W(strain, D) = 0.5 * (strain*stress + D*E)` (`< 1e-13`),
//!      plus exact finite-difference Maxwell cross-derivative equality
//!      `d(stress)/dD == dE/d(strain)`.
//!    - Full 64-component 3-D strain-charge tensor (`TensorPiezoelectric::resolve_strain_charge`),
//!      exact `field_response` / `charge_response` consistency, and exact `SO(3)`
//!      frame-rotation equivariance (`rotated`: `W(M*S, Q*D) == W(S, D)`,
//!      `T' == M*T`, `E' == Q*E`).
//! 2. **Magnetostrictive (`LongitudinalMagnetostrictive`):**
//!    - Explicit nonzero DC magnetic bias `bias_H` with dimensional `A/m` axis.
//!    - Exact direct/converse inversion, Maxwell cross-derivative symmetry
//!      `d(stress)/dB == dH/d(strain)`, and positive perturbation energy
//!      `W(strain, B) = 0.5 * (strain*stress + B*H)` (`< 1e-13`).
//! 3. **Thermoelectric (`ResolvedSeebeckSpan`):**
//!    - Piecewise-linear variable absolute Seebeck curve `S(T)` integrated across
//!      `[T_a, T_bulk, T_b]`, matching the exact analytic trapezoid integral
//!      `integral S(T) dT` (`< 1e-14`).
//!    - Exact Kelvin First-Law energy balance (`Q_a + Q_b + Q_bulk + P_elec == 0`,
//!      `< 1e-13`), exact Second-Law reversible entropy balance
//!      (`Q_a/T_a + Q_bulk/T_bulk + Q_b/T_b == 0`, `< 1e-13`), nonzero
//!      distributed Thomson `bulk_heat_w` for variable `S(T)`, and exact zero
//!      `bulk_heat_w` for constant `S`.
//! 4. **Determinism & Hostile Refusals:** Independent bitwise BLAKE3 replay +
//!    6/6 stable typed refusals (unstable piezo coupling `k^2 >= 1`, improper
//!    reflection `det(Q) = -1` on tensor rotation, zero H-bias magnetostriction,
//!    unstable magnetostrictive coupling, nonzero magnetic field `B != 0` on
//!    scalar Kelvin Seebeck span, and non-positive temperature endpoint).

use fs_blake3::{ContentHash, hash_bytes};
use fs_evidence::ValidityDomain;
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey,
    PropertyValue, Provenance, QueryPoint, UncertaintyModel,
};
use fs_material::field_storage::{ELECTRIC_PERMITTIVITY_DIMS, MAGNETIC_PERMEABILITY_DIMS};
use fs_material::magnetostrictive::{
    COMPLIANCE_33_H_PROPERTY, COMPLIANCE_DIMS as MAG_COMPLIANCE_DIMS, LongitudinalMagnetostrictive,
    MAGNETIC_FIELD_DIMS, MagnetostrictiveError, PERMEABILITY_33_T_PROPERTY,
    PIEZOMAGNETIC_33_PROPERTY, PIEZOMAGNETIC_DIMS,
};
use fs_material::piezoelectric::tensor::TensorPiezoelectric;
use fs_material::piezoelectric::{
    COMPLIANCE_33_E_PROPERTY, COMPLIANCE_DIMS as PIEZO_COMPLIANCE_DIMS, LongitudinalPiezoelectric,
    PERMITTIVITY_33_T_PROPERTY, PiezoelectricError, STRAIN_CHARGE_33_PROPERTY, STRAIN_CHARGE_DIMS,
};
use fs_material::state_point::MaterialPropertySelection;
use fs_material::tensor::{mandel_rotation, rotation};
use fs_material::thermoelectric::{
    ABSOLUTE_SEEBECK_PROPERTY, ResolvedSeebeckSpan, SEEBECK_DIMS, ThermoelectricError,
};
use fs_qty::{Density, Dims, QuantitySpec, Temperature};

fn synth_provenance(src: &str) -> Provenance {
    Provenance {
        source: src.into(),
        license: "CC0-1.0".into(),
        artifact: None,
    }
}

fn scalar_claim(name: &str, dims: Dims, value: f64, validity: ValidityDomain) -> PropertyClaim {
    PropertyClaim {
        key: PropertyKey::new(name, dims),
        value: PropertyValue::Scalar { value, dims },
        validity,
        uncertainty: UncertaintyModel::Unstated,
        interpolation: InterpolationPolicy::ConstantWithinValidity,
        observations: vec![],
        provenance: synth_provenance("e6.active_materials synthetic fixture"),
    }
}

fn piezo_1d_card(s_e: f64, d: f64, eps_t: f64, density: f64) -> MaterialCard {
    let mut claims = ClaimSet::new();
    let v = ValidityDomain::unconstrained().with("T", 250.0, 400.0);
    for (name, dims, val) in [
        (COMPLIANCE_33_E_PROPERTY, PIEZO_COMPLIANCE_DIMS, s_e),
        (STRAIN_CHARGE_33_PROPERTY, STRAIN_CHARGE_DIMS, d),
        (PERMITTIVITY_33_T_PROPERTY, ELECTRIC_PERMITTIVITY_DIMS, eps_t),
        ("density", Density::DIMS, density),
    ] {
        claims
            .insert_claim(scalar_claim(name, dims, val, v.clone()))
            .expect("valid piezo scalar claim");
    }
    MaterialCard::assemble(
        MaterialStateId {
            chemistry: "synthetic_pzt_axis3".into(),
            phase: "solid".into(),
            process: "poled_axis3".into(),
            revision: 0,
        },
        claims,
        vec![],
    )
    .expect("valid piezo 1d card")
}

fn piezo_3d_strain_charge_card(
    s: [[f64; 6]; 6],
    d: [[f64; 6]; 3],
    eps_t: [[f64; 3]; 3],
) -> MaterialCard {
    let mut claims = ClaimSet::new();
    let v = ValidityDomain::unconstrained().with("T", 250.0, 400.0);
    claims
        .insert_claim(scalar_claim("density", Density::DIMS, 7500.0, v.clone()))
        .expect("density claim");
    for i in 0..6 {
        for j in 0..6 {
            let name = format!("piezoelectric_compliance_e_mandel_{}{}", i + 1, j + 1);
            claims
                .insert_claim(scalar_claim(&name, PIEZO_COMPLIANCE_DIMS, s[i][j], v.clone()))
                .expect("compliance claim");
        }
    }
    for i in 0..3 {
        for j in 0..6 {
            let name = format!("piezoelectric_strain_charge_mandel_{}{}", i + 1, j + 1);
            claims
                .insert_claim(scalar_claim(&name, STRAIN_CHARGE_DIMS, d[i][j], v.clone()))
                .expect("strain-charge claim");
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            let name = format!("piezoelectric_permittivity_t_{}{}", i + 1, j + 1);
            claims
                .insert_claim(scalar_claim(&name, ELECTRIC_PERMITTIVITY_DIMS, eps_t[i][j], v.clone()))
                .expect("permittivity claim");
        }
    }
    MaterialCard::assemble(
        MaterialStateId {
            chemistry: "synthetic_piezo_3d".into(),
            phase: "solid".into(),
            process: "anisotropic_poled".into(),
            revision: 0,
        },
        claims,
        vec![],
    )
    .expect("valid 3d piezo card")
}

fn magnetostrictive_card(s_h: f64, d: f64, mu_t: f64) -> MaterialCard {
    let mut claims = ClaimSet::new();
    let v = ValidityDomain::unconstrained()
        .with("T", 250.0, 400.0)
        .with_quantity(
            "bias_H",
            QuantitySpec::dimensional(MAGNETIC_FIELD_DIMS),
            -1.0e5,
            1.0e5,
        );
    for (name, dims, val) in [
        (COMPLIANCE_33_H_PROPERTY, MAG_COMPLIANCE_DIMS, s_h),
        (PIEZOMAGNETIC_33_PROPERTY, PIEZOMAGNETIC_DIMS, d),
        (PERMEABILITY_33_T_PROPERTY, MAGNETIC_PERMEABILITY_DIMS, mu_t),
        ("density", Density::DIMS, 9250.0),
    ] {
        claims
            .insert_claim(scalar_claim(name, dims, val, v.clone()))
            .expect("valid magnetostrictive claim");
    }
    MaterialCard::assemble(
        MaterialStateId {
            chemistry: "synthetic_terfenol_axis3".into(),
            phase: "solid".into(),
            process: "dc_biased_tangent".into(),
            revision: 0,
        },
        claims,
        vec![],
    )
    .expect("valid magnetostrictive card")
}

fn seebeck_curve_card(knots: Vec<(f64, f64)>, constant: bool) -> MaterialCard {
    let mut claims = ClaimSet::new();
    let t_lo = knots.first().expect("nonempty knots").0;
    let t_hi = knots.last().expect("nonempty knots").0;
    let claim = if constant {
        PropertyClaim {
            key: PropertyKey::new(ABSOLUTE_SEEBECK_PROPERTY, SEEBECK_DIMS),
            value: PropertyValue::Scalar {
                value: knots[0].1,
                dims: SEEBECK_DIMS,
            },
            validity: ValidityDomain::unconstrained().with("T", t_lo, t_hi),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            observations: vec![],
            provenance: synth_provenance("e6.active_materials constant Seebeck fixture"),
        }
    } else {
        PropertyClaim {
            key: PropertyKey::new(ABSOLUTE_SEEBECK_PROPERTY, SEEBECK_DIMS),
            value: PropertyValue::Curve {
                abscissa: "T".into(),
                abscissa_dims: Temperature::DIMS,
                knots,
                dims: SEEBECK_DIMS,
            },
            validity: ValidityDomain::unconstrained().with("T", t_lo, t_hi),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::LinearInside,
            observations: vec![],
            provenance: synth_provenance("e6.active_materials variable Seebeck fixture"),
        }
    };
    claims.insert_claim(claim).expect("valid Seebeck claim");
    MaterialCard::assemble(
        MaterialStateId {
            chemistry: "synthetic_bismuth_telluride".into(),
            phase: "solid".into(),
            process: "p_type_span".into(),
            revision: 0,
        },
        claims,
        vec![],
    )
    .expect("valid thermoelectric card")
}

fn apply_mat<const R: usize, const C: usize>(m: &[[f64; C]; R], x: &[f64; C]) -> [f64; R] {
    core::array::from_fn(|i| m[i].iter().zip(x).map(|(a, b)| a * b).sum())
}

#[derive(Debug)]
struct ActiveMaterialsMetrics {
    piezo_1d_reciprocity_err: f64,
    piezo_1d_energy_err: f64,
    piezo_3d_frame_equiv_err: f64,
    piezo_3d_energy_inv_err: f64,
    mag_reciprocity_err: f64,
    mag_energy_err: f64,
    te_voltage_err: f64,
    te_first_law_err: f64,
    te_second_law_err: f64,
    te_thomson_bulk_w: f64,
    digest: [u8; 32],
}

fn run_active_materials_pipeline() -> ActiveMaterialsMetrics {
    let mut payload = Vec::<u8>::with_capacity(2048);
    let mut push_f64 = |v: f64| {
        assert!(v.is_finite(), "non-finite active-material metric: {v}");
        payload.extend_from_slice(&v.to_le_bytes());
    };

    let t_point = QueryPoint::new().with("T", 300.0).expect("valid T query");

    // =========================================================================
    // 1. Longitudinal + 3-D Tensor Piezoelectricity (reciprocity + SO(3) frame)
    // =========================================================================
    let s_e = 1.8e-11; // 1/Pa
    let d33 = 3.7e-10; // m/V = C/N
    let eps_t = 1.5e-8; // F/m (k^2 = d^2/(s_E eps_T) = 0.507 < 1)
    let card_p1 = piezo_1d_card(s_e, d33, eps_t, 7600.0);
    let piezo_1d = LongitudinalPiezoelectric::resolve(
        &card_p1,
        &t_point,
        MaterialPropertySelection::SingleClaimOnly,
    )
    .expect("admitted 1d piezoelectric card");
    assert_eq!(piezo_1d.material().card_identity(), card_p1.content_hash());

    let sigma_ref = 2.5e6;
    let e_ref = 1.2e5;
    let strain_1d = s_e * sigma_ref + d33 * e_ref;
    let disp_1d = d33 * sigma_ref + eps_t * e_ref;
    let r_p1 = piezo_1d
        .response(strain_1d, disp_1d)
        .expect("1d piezo response");
    let w_p1_exact = 0.5 * (strain_1d * sigma_ref + disp_1d * e_ref);
    let piezo_1d_energy_err = (r_p1.stored_energy_j_m3 - w_p1_exact).abs() / w_p1_exact.abs();
    assert!(
        piezo_1d_energy_err < 1e-13,
        "1d piezo stored energy must match 0.5*(strain*stress + D*E), err={piezo_1d_energy_err:.3e}"
    );
    // Exact finite-difference Maxwell cross-derivative symmetry: d(sigma)/dD == dE/d(strain)
    let h_s = 1e-8;
    let h_d = 1e-7;
    let dsigma_dd = (piezo_1d.response(strain_1d, disp_1d + h_d).unwrap().stress_pa
        - piezo_1d.response(strain_1d, disp_1d - h_d).unwrap().stress_pa)
        / (2.0 * h_d);
    let de_ds = (piezo_1d
        .response(strain_1d + h_s, disp_1d)
        .unwrap()
        .electric_field_v_m
        - piezo_1d
            .response(strain_1d - h_s, disp_1d)
            .unwrap()
            .electric_field_v_m)
        / (2.0 * h_s);
    let piezo_1d_reciprocity_err =
        (dsigma_dd - de_ds).abs() / dsigma_dd.abs().max(de_ds.abs()).max(1e-30);
    assert!(
        piezo_1d_reciprocity_err < 1e-11,
        "piezo Maxwell symmetry d(sigma)/dD == dE/d(strain) failed: {piezo_1d_reciprocity_err:.3e}"
    );
    push_f64(r_p1.stress_pa);
    push_f64(r_p1.electric_field_v_m);
    push_f64(r_p1.stored_energy_j_m3);

    // 3-D tensor piezoelectricity + SO(3) frame rotation equivariance
    let mut s3d = [[0.0_f64; 6]; 6];
    for (i, diag) in [2.0e-11, 2.4e-11, 1.9e-11, 4.2e-11, 4.8e-11, 5.2e-11]
        .into_iter()
        .enumerate()
    {
        s3d[i][i] = diag;
    }
    s3d[0][1] = -0.45e-11;
    s3d[1][0] = -0.45e-11;
    s3d[0][2] = -0.35e-11;
    s3d[2][0] = -0.35e-11;
    let d3d = [
        [1.5e-11, -0.8e-11, 0.9e-11, 3.0e-11, 0.0, 9.0e-11],
        [-2.0e-11, 0.8e-10, -3.0e-11, 0.0, 1.4e-10, 0.0],
        [-0.9e-10, -0.9e-10, 2.8e-10, 0.0, 0.0, 0.0],
    ];
    let eps3d = [
        [1.8e-8, 5.0e-10, -2.0e-10],
        [5.0e-10, 1.6e-8, 3.0e-10],
        [-2.0e-10, 3.0e-10, 1.4e-8],
    ];
    let card_p3 = piezo_3d_strain_charge_card(s3d, d3d, eps3d);
    let frame_a = ContentHash([0x11; 32]);
    let frame_b = ContentHash([0x22; 32]);
    let tensor_a = TensorPiezoelectric::resolve_strain_charge(
        &card_p3,
        &t_point,
        MaterialPropertySelection::SingleClaimOnly,
        frame_a,
    )
    .expect("admitted 64-component 3d piezo tensor");
    let axis_norm = (0.3_f64 * 0.3 + 0.7 * 0.7 + 0.5 * 0.5).sqrt();
    let q_rot = rotation([0.3 / axis_norm, -0.7 / axis_norm, 0.5 / axis_norm], 0.85);
    let m_rot = mandel_rotation(q_rot);
    let tensor_b = tensor_a
        .rotated(frame_b, q_rot)
        .expect("proper rotation of 3d piezo tensor must succeed");

    let strain_a = [1.2e-4, -0.7e-4, 2.1e-4, 0.4e-4, -0.9e-4, 0.6e-4];
    let field_a = [1.5e4, -2.2e4, 3.1e4];
    let resp_a = tensor_a
        .field_response(strain_a, field_a)
        .expect("3d field response in frame A");
    // Exact inverse consistency between field_response(S, E) and charge_response(S, D).
    let resp_a_charge = tensor_a
        .charge_response(strain_a, resp_a.displacement_c_m2)
        .expect("3d charge response in frame A");
    let inv_stress_err = resp_a_charge
        .stress_mandel_pa
        .iter()
        .zip(resp_a.stress_mandel_pa)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max)
        / resp_a
            .stress_mandel_pa
            .iter()
            .map(|x| x.abs())
            .fold(1e-30_f64, f64::max);
    let inv_field_err = resp_a_charge
        .electric_field_v_m
        .iter()
        .zip(field_a)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max)
        / field_a.iter().map(|x| x.abs()).fold(1e-30_f64, f64::max);
    let inv_energy_err = (resp_a_charge.stored_energy_j_m3 - resp_a.stored_energy_j_m3).abs()
        / resp_a.stored_energy_j_m3.abs().max(1e-30);
    assert!(
        inv_stress_err < 1e-12 && inv_field_err < 1e-12 && inv_energy_err < 1e-12,
        "3d piezo field/charge inverse consistency failed: stress={inv_stress_err:.3e}, field={inv_field_err:.3e}, energy={inv_energy_err:.3e}"
    );
    let strain_b = apply_mat(&m_rot, &strain_a);
    let field_b = apply_mat(&q_rot, &field_a);
    let resp_b = tensor_b
        .field_response(strain_b, field_b)
        .expect("3d field response in rotated frame B");
    let expected_stress_b = apply_mat(&m_rot, &resp_a.stress_mandel_pa);
    let expected_disp_b = apply_mat(&q_rot, &resp_a.displacement_c_m2);

    let stress_scale = expected_stress_b
        .iter()
        .map(|x| x.abs())
        .fold(1e-30_f64, f64::max);
    let disp_scale = expected_disp_b
        .iter()
        .map(|x| x.abs())
        .fold(1e-30_f64, f64::max);
    let stress_equiv_err = resp_b
        .stress_mandel_pa
        .iter()
        .zip(expected_stress_b)
        .map(|(a, b)| (a - b).abs() / stress_scale)
        .fold(0.0_f64, f64::max);
    let disp_equiv_err = resp_b
        .displacement_c_m2
        .iter()
        .zip(expected_disp_b)
        .map(|(a, b)| (a - b).abs() / disp_scale)
        .fold(0.0_f64, f64::max);
    let piezo_3d_frame_equiv_err = stress_equiv_err.max(disp_equiv_err);
    let piezo_3d_energy_inv_err = (resp_b.stored_energy_j_m3 - resp_a.stored_energy_j_m3).abs()
        / resp_a.stored_energy_j_m3.abs().max(1e-30);
    assert!(
        piezo_3d_frame_equiv_err < 1e-11 && piezo_3d_energy_inv_err < 1e-12,
        "3d piezo SO(3) equivariance failed: tensor_err={piezo_3d_frame_equiv_err:.3e}, energy_err={piezo_3d_energy_inv_err:.3e}"
    );
    push_f64(resp_b.stored_energy_j_m3);

    // =========================================================================
    // 2. Magnetostrictive Biased Reversible Tangent (reciprocity + energy)
    // =========================================================================
    let s_h = 3.2e-11; // 1/Pa
    let d_m = 1.2e-8; // m/A = T/Pa
    let mu_t = 1.0e-5; // H/m (k_m^2 = d^2/(s_H mu_T) = 0.45 < 1)
    let card_m = magnetostrictive_card(s_h, d_m, mu_t);
    let m_point = QueryPoint::new()
        .with("T", 300.0)
        .expect("T")
        .with_quantity(
            "bias_H",
            QuantitySpec::dimensional(MAGNETIC_FIELD_DIMS),
            2.5e4,
        )
        .expect("bias_H");
    let mag = LongitudinalMagnetostrictive::resolve(
        &card_m,
        &m_point,
        "bias_H",
        MaterialPropertySelection::SingleClaimOnly,
    )
    .expect("admitted biased magnetostrictive card");
    assert_eq!(mag.material().card_identity(), card_m.content_hash());

    let d_sigma = 1.5e6;
    let d_h = 800.0;
    let d_eps = s_h * d_sigma + d_m * d_h;
    let d_b = d_m * d_sigma + mu_t * d_h;
    let r_m = mag.response(d_eps, d_b).expect("magnetostrictive response");
    let w_m_exact = 0.5 * (d_eps * d_sigma + d_b * d_h);
    let mag_energy_err = (r_m.incremental_energy_j_m3 - w_m_exact).abs() / w_m_exact.abs();
    assert!(
        mag_energy_err < 1e-13 && r_m.incremental_energy_j_m3 > 0.0,
        "magnetostrictive energy balance failed: err={mag_energy_err:.3e}"
    );
    let hs_m = 1e-8;
    let hb_m = 1e-6;
    let dsigma_db = (mag.response(d_eps, d_b + hb_m).unwrap().stress_increment_pa
        - mag.response(d_eps, d_b - hb_m).unwrap().stress_increment_pa)
        / (2.0 * hb_m);
    let dh_deps = (mag.response(d_eps + hs_m, d_b).unwrap().field_increment_a_m
        - mag.response(d_eps - hs_m, d_b).unwrap().field_increment_a_m)
        / (2.0 * hs_m);
    let mag_reciprocity_err =
        (dsigma_db - dh_deps).abs() / dsigma_db.abs().max(dh_deps.abs()).max(1e-30);
    assert!(
        mag_reciprocity_err < 1e-11,
        "magnetostrictive Maxwell symmetry d(sigma)/dB == dH/d(strain) failed: {mag_reciprocity_err:.3e}"
    );
    push_f64(r_m.stress_increment_pa);
    push_f64(r_m.field_increment_a_m);
    push_f64(r_m.incremental_energy_j_m3);

    // =========================================================================
    // 3. Thermoelectric Variable-S(T) Kelvin Span (1st & 2nd Law + Thomson)
    // =========================================================================
    // Piecewise-linear S(T):
    //   [250, 350]: 1.2e-4 -> 2.0e-4 V/K (slope +8e-7 V/K^2)
    //   [350, 450]: 2.0e-4 -> 2.6e-4 V/K (slope +6e-7 V/K^2)
    let card_te = seebeck_curve_card(
        vec![(250.0, 1.2e-4), (350.0, 2.0e-4), (450.0, 2.6e-4)],
        false,
    );
    let t_a = 300.0;
    let t_bulk = 360.0;
    let t_b = 400.0;
    let ctx_te = QueryPoint::new().with("T", t_bulk).expect("bulk T");
    let span = ResolvedSeebeckSpan::resolve(
        &card_te,
        &ctx_te,
        "T",
        [t_a, t_b],
        MaterialPropertySelection::SingleClaimOnly,
    )
    .expect("admitted variable-S thermoelectric span");

    // Independent analytic integral of S(T) from T_a=300 to T_b=400 across knot T=350:
    // S(300) = 1.6e-4, S(350) = 2.0e-4, S(400) = 2.3e-4
    let v_exact = 0.5 * (1.6e-4 + 2.0e-4) * (350.0 - 300.0)
        + 0.5 * (2.0e-4 + 2.3e-4) * (400.0 - 350.0);
    let current_a = 4.5;
    let tr = span.transfer(current_a).expect("Kelvin transfer");
    let te_voltage_err = (tr.voltage_drop_v - v_exact).abs() / v_exact.abs();
    assert!(
        te_voltage_err < 1e-14,
        "integrated Seebeck EMF must match exact piecewise-linear integral, err={te_voltage_err:.3e}"
    );
    let first_law_sum =
        tr.terminal_heat_w[0] + tr.terminal_heat_w[1] + tr.bulk_heat_w + tr.electrical_supply_w;
    let power_scale = tr
        .terminal_heat_w[0]
        .abs()
        .max(tr.terminal_heat_w[1].abs())
        .max(1e-30);
    let te_first_law_err = first_law_sum.abs() / power_scale;
    let second_law_sum = tr.terminal_heat_w[0] / t_a
        + tr.bulk_heat_w / t_bulk
        + tr.terminal_heat_w[1] / t_b;
    let entropy_scale = (tr.terminal_heat_w[0].abs() / t_a)
        .max(tr.terminal_heat_w[1].abs() / t_b)
        .max(1e-30);
    let te_second_law_err = second_law_sum.abs() / entropy_scale;
    assert!(
        te_first_law_err < 1e-13 && te_second_law_err < 1e-13,
        "Kelvin First/Second Law balance failed: 1st={te_first_law_err:.3e}, 2nd={te_second_law_err:.3e}"
    );
    assert!(
        tr.bulk_heat_w.abs() > 1e-3,
        "variable S(T) must produce nonzero distributed Thomson bulk heat, got {}",
        tr.bulk_heat_w
    );

    // Constant-S control must yield exact zero Thomson bulk heat.
    let card_te_const = seebeck_curve_card(vec![(250.0, 1.8e-4), (450.0, 1.8e-4)], true);
    let span_const = ResolvedSeebeckSpan::resolve(
        &card_te_const,
        &ctx_te,
        "T",
        [t_a, t_b],
        MaterialPropertySelection::SingleClaimOnly,
    )
    .expect("constant-S thermoelectric span");
    let tr_const = span_const.transfer(current_a).expect("constant-S transfer");
    assert_eq!(
        tr_const.bulk_heat_w, 0.0,
        "constant Seebeck must have exact zero bulk Thomson heat"
    );

    push_f64(tr.voltage_drop_v);
    push_f64(tr.terminal_heat_w[0]);
    push_f64(tr.terminal_heat_w[1]);
    push_f64(tr.bulk_heat_w);
    push_f64(tr.electrical_supply_w);

    let digest = hash_bytes(&payload).0;
    ActiveMaterialsMetrics {
        piezo_1d_reciprocity_err,
        piezo_1d_energy_err,
        piezo_3d_frame_equiv_err,
        piezo_3d_energy_inv_err,
        mag_reciprocity_err,
        mag_energy_err,
        te_voltage_err,
        te_first_law_err,
        te_second_law_err,
        te_thomson_bulk_w: tr.bulk_heat_w,
        digest,
    }
}

#[test]
fn e6_active_materials_end_to_end_gate() {
    let run1 = run_active_materials_pipeline();
    let run2 = run_active_materials_pipeline();
    assert_eq!(
        run1.digest, run2.digest,
        "independent active-materials pipeline replay must be bitwise identical"
    );

    // =========================================================================
    // Hostile Negative Twin: 6/6 Stable Typed Refusals
    // =========================================================================
    let t_point = QueryPoint::new().with("T", 300.0).expect("valid T");

    // 1. Thermodynamically unstable piezoelectric coupling (d^2 >= s_E * eps_T)
    let bad_piezo = piezo_1d_card(1.0e-11, 5.0e-10, 1.0e-8, 7600.0); // k^2 = 2.5 > 1
    let err_p_unstable = LongitudinalPiezoelectric::resolve(
        &bad_piezo,
        &t_point,
        MaterialPropertySelection::SingleClaimOnly,
    )
    .expect_err("unstable piezo coupling k^2 > 1 must refuse");
    assert!(
        matches!(err_p_unstable, PiezoelectricError::Invalid(_)),
        "expected PiezoelectricError::Invalid, got {err_p_unstable:?}"
    );

    // 2. Improper reflection matrix (det(Q) = -1) on 3-D tensor rotation
    let mut s_id = [[0.0_f64; 6]; 6];
    for i in 0..6 {
        s_id[i][i] = 2.0e-11;
    }
    let d_zero = [[0.0_f64; 6]; 3];
    let eps_id = [[1.5e-8, 0.0, 0.0], [0.0, 1.5e-8, 0.0], [0.0, 0.0, 1.5e-8]];
    let tensor_valid = TensorPiezoelectric::resolve_strain_charge(
        &piezo_3d_strain_charge_card(s_id, d_zero, eps_id),
        &t_point,
        MaterialPropertySelection::SingleClaimOnly,
        ContentHash([0x33; 32]),
    )
    .expect("valid isotropic tensor");
    let reflection = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let err_reflect = tensor_valid
        .rotated(ContentHash([0x44; 32]), reflection)
        .expect_err("improper reflection det=-1 must refuse");
    assert!(
        matches!(err_reflect, PiezoelectricError::Invalid(_)),
        "expected PiezoelectricError::Invalid for reflection, got {err_reflect:?}"
    );

    // 3. Zero DC magnetic bias H=0 refuses local magnetostrictive tangent
    let good_mag = magnetostrictive_card(3.2e-11, 1.2e-8, 1.0e-5);
    let zero_bias_pt = QueryPoint::new()
        .with("T", 300.0)
        .expect("T")
        .with_quantity("bias_H", QuantitySpec::dimensional(MAGNETIC_FIELD_DIMS), 0.0)
        .expect("H=0");
    let err_zero_bias = LongitudinalMagnetostrictive::resolve(
        &good_mag,
        &zero_bias_pt,
        "bias_H",
        MaterialPropertySelection::SingleClaimOnly,
    )
    .expect_err("zero H bias must refuse local magnetostrictive tangent");
    assert!(
        matches!(err_zero_bias, MagnetostrictiveError::Invalid(_)),
        "expected MagnetostrictiveError::Invalid for H=0, got {err_zero_bias:?}"
    );

    // 4. Unstable magnetostrictive coupling (d^2 >= s_H * mu_T)
    let bad_mag = magnetostrictive_card(1.0e-11, 2.0e-8, 1.0e-5); // k_m^2 = 4.0 > 1
    let nonzero_bias_pt = QueryPoint::new()
        .with("T", 300.0)
        .expect("T")
        .with_quantity(
            "bias_H",
            QuantitySpec::dimensional(MAGNETIC_FIELD_DIMS),
            1.0e4,
        )
        .expect("bias_H");
    let err_mag_unstable = LongitudinalMagnetostrictive::resolve(
        &bad_mag,
        &nonzero_bias_pt,
        "bias_H",
        MaterialPropertySelection::SingleClaimOnly,
    )
    .expect_err("unstable magnetostrictive coupling must refuse");
    assert!(
        matches!(err_mag_unstable, MagnetostrictiveError::Invalid(_)),
        "expected MagnetostrictiveError::Invalid, got {err_mag_unstable:?}"
    );

    // 5. Nonzero magnetic field B != 0 refuses scalar Kelvin thermoelectric coupling
    let te_card = seebeck_curve_card(vec![(250.0, 1.2e-4), (450.0, 2.4e-4)], false);
    let b_ctx = QueryPoint::new()
        .with("T", 350.0)
        .expect("T")
        .with("B", 0.5)
        .expect("B");
    let err_te_bfield = ResolvedSeebeckSpan::resolve(
        &te_card,
        &b_ctx,
        "T",
        [300.0, 400.0],
        MaterialPropertySelection::SingleClaimOnly,
    )
    .expect_err("nonzero magnetic field must refuse scalar Kelvin coupling");
    assert!(
        matches!(err_te_bfield, ThermoelectricError::Invalid(_)),
        "expected ThermoelectricError::Invalid for B!=0, got {err_te_bfield:?}"
    );

    // 6. Non-positive absolute temperature endpoint refuses Kelvin span
    let ok_ctx = QueryPoint::new().with("T", 350.0).expect("T");
    let err_te_neg_t = ResolvedSeebeckSpan::resolve(
        &te_card,
        &ok_ctx,
        "T",
        [0.0, 400.0],
        MaterialPropertySelection::SingleClaimOnly,
    )
    .expect_err("non-positive absolute temperature must refuse");
    assert!(
        matches!(err_te_neg_t, ThermoelectricError::Invalid(_)),
        "expected ThermoelectricError::Invalid for T<=0, got {err_te_neg_t:?}"
    );

    println!(
        "E6_ACTIVE_MATERIALS_OK piezo_1d_recip={:.3e} piezo_1d_w={:.3e} piezo_3d_equiv={:.3e} piezo_3d_w_inv={:.3e} mag_recip={:.3e} mag_w={:.3e} te_v_err={:.3e} te_1st={:.3e} te_2nd={:.3e} te_thomson_w={:.4e} hostile_refusals=6/6 digest={:02x}{:02x}{:02x}{:02x}",
        run1.piezo_1d_reciprocity_err,
        run1.piezo_1d_energy_err,
        run1.piezo_3d_frame_equiv_err,
        run1.piezo_3d_energy_inv_err,
        run1.mag_reciprocity_err,
        run1.mag_energy_err,
        run1.te_voltage_err,
        run1.te_first_law_err,
        run1.te_second_law_err,
        run1.te_thomson_bulk_w,
        run1.digest[0],
        run1.digest[1],
        run1.digest[2],
        run1.digest[3],
    );
}
