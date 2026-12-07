//! Gauntlet G0/G1 verification tests for `fs_mbd_material::ellipsoid_fluid`:
//! - G1 Lamb virtual added mass via adaptive 15-pt Gauss-Kronrod (`G7/K15`)
//!   for spheres (`m_v_vol == 0.5 * V`, `i_v_vol == 0` to `<= 1e-13`), prolate,
//!   oblate, and triaxial ellipsoids.
//! - G1 Falling sphere terminal velocity in Stokes (`Re << 1`) and quadratic
//!   (`Re >> 1`) regimes (both `EllipsoidFluid` and `InertiaBoxFluid`).
//! - G0 Exact raw drag Jacobian vs central finite differences & zero power of
//!   Kutta lift, Magnus force, and Kirchhoff added-mass gyroscopic wrench.
//! - G0 Passivity (`F_drag . v_rel <= 0`) and strictly PSD 6x6 implicit damping
//!   metric block across 1,000 random `20:1` slender ellipsoids at low angles
//!   of attack (`0.01..5.0 deg`), reproducing MuJoCo 4.1.0 bug `82196b63e` on
//!   the raw symmetrized Jacobian.
//! - G0 Energy-ledger closure (`<= 1e-12 J`).
//! - G0 `fs-matdb` card resolution (`air`, `water`), `Estimate` authority,
//!   explicit `fitted` coefficient metadata, and typed refusals.
//!
//! NOTE: requires `pub mod ellipsoid_fluid;` in `crates/fs-mbd-material/src/lib.rs`
//! (deferred per bead `.36` orders to avoid colliding with pending `.27`).

#![forbid(unsafe_code)]

use core::f64::consts::PI;

use fs_evidence::ValidityDomain;
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey,
    PropertyValue, Provenance, QueryPoint, UncertaintyModel,
};
use fs_material::fluid_transport::FluidTransportState;
use fs_material::liquid::DYNAMIC_VISCOSITY_DIMS;
use fs_material::state_point::MaterialPropertySelection;
use fs_mbd_material::ellipsoid_fluid::{
    AmbientFluidFlow, EllipsoidFluid, EllipsoidFluidCoefs, EllipsoidFluidError, FluidAuthority,
    FluidCardSample, FluidStepReceipt, FluidValidRegime, InertiaBoxFluid, Matrix3x3, Matrix6x6,
    SpatialTwist6, compute_lamb_added_mass, lamb_kappa_gk15_single_panel, rotate_metric_block_6x6,
    symmetric_3x3_eigenvalues,
};
use fs_qty::{Density, Temperature};

struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0_f64 / ((1u64 << 53) as f64))
    }

    fn next_range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + self.next_unit() * (hi - lo)
    }
}

fn build_fluid_card(
    chemistry: &str,
    phase: &str,
    source: &str,
    rho_knots: &[(f64, f64)],
    mu_knots: &[(f64, f64)],
) -> MaterialCard {
    let mut claims = ClaimSet::new();
    let validity = ValidityDomain::unconstrained()
        .with("T", 250.0_f64, 400.0_f64)
        .with("p", 50_000.0_f64, 500_000.0_f64);
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("density", Density::DIMS),
            value: PropertyValue::Curve {
                abscissa: "T".into(),
                abscissa_dims: Temperature::DIMS,
                knots: rho_knots.to_vec(),
                dims: Density::DIMS,
            },
            validity: validity.clone(),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::LinearInside,
            observations: vec![],
            provenance: Provenance {
                source: source.into(),
                license: "CC0-1.0".into(),
                artifact: None,
            },
        })
        .expect("insert density");
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("dynamic_viscosity", DYNAMIC_VISCOSITY_DIMS),
            value: PropertyValue::Curve {
                abscissa: "T".into(),
                abscissa_dims: Temperature::DIMS,
                knots: mu_knots.to_vec(),
                dims: DYNAMIC_VISCOSITY_DIMS,
            },
            validity,
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::LinearInside,
            observations: vec![],
            provenance: Provenance {
                source: source.into(),
                license: "CC0-1.0".into(),
                artifact: None,
            },
        })
        .expect("insert dynamic_viscosity");
    MaterialCard::assemble(
        MaterialStateId {
            chemistry: chemistry.into(),
            phase: phase.into(),
            process: "reference fixture".into(),
            revision: 0,
        },
        claims,
        vec![],
    )
    .expect("assemble fluid card")
}

fn air_sample_293k() -> FluidCardSample {
    let card = build_fluid_card(
        "air",
        "gas",
        "ISO 2533 / Sutherland dry air reference fixture",
        &[
            (273.15_f64, 1.2922_f64),
            (293.15_f64, 1.2041_f64),
            (313.15_f64, 1.1272_f64),
        ],
        &[
            (273.15_f64, 1.716e-5_f64),
            (293.15_f64, 1.825e-5_f64),
            (313.15_f64, 1.919e-5_f64),
        ],
    );
    let pt = QueryPoint::new()
        .with("T", 293.15_f64)
        .unwrap()
        .with("p", 101_325.0_f64)
        .unwrap();
    FluidCardSample::from_material_card(&card, &pt, MaterialPropertySelection::SingleClaimOnly)
        .expect("resolve air card")
}

fn water_sample_293k() -> FluidCardSample {
    let card = build_fluid_card(
        "water",
        "liquid",
        "IAPWS liquid water reference fixture",
        &[
            (273.15_f64, 999.84_f64),
            (293.15_f64, 998.21_f64),
            (313.15_f64, 992.22_f64),
        ],
        &[
            (273.15_f64, 1.792e-3_f64),
            (293.15_f64, 1.002e-3_f64),
            (313.15_f64, 6.530e-4_f64),
        ],
    );
    let pt = QueryPoint::new()
        .with("T", 293.15_f64)
        .unwrap()
        .with("p", 101_325.0_f64)
        .unwrap();
    FluidCardSample::from_material_card(&card, &pt, MaterialPropertySelection::SingleClaimOnly)
        .expect("resolve water card")
}

fn cholesky_6x6_succeeds(a: &Matrix6x6) -> bool {
    let mut l = [[0.0_f64; 6]; 6];
    for i in 0..6 {
        for j in 0..=i {
            let mut sum = a[i][j];
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0_f64 {
                    return false;
                }
                l[i][j] = sum.sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    true
}

fn extract_3x3(m: &Matrix6x6, offset: usize) -> Matrix3x3 {
    [
        [
            m[offset][offset],
            m[offset][offset + 1],
            m[offset][offset + 2],
        ],
        [
            m[offset + 1][offset],
            m[offset + 1][offset + 1],
            m[offset + 1][offset + 2],
        ],
        [
            m[offset + 2][offset],
            m[offset + 2][offset + 1],
            m[offset + 2][offset + 2],
        ],
    ]
}

fn random_so3(rng: &mut SplitMix64) -> Matrix3x3 {
    // Deterministic Shoemake unit quaternion -> row-major SO(3).
    let u1 = rng.next_unit();
    let u2 = 2.0_f64 * PI * rng.next_unit();
    let u3 = 2.0_f64 * PI * rng.next_unit();
    let s1 = (1.0_f64 - u1).sqrt();
    let s2 = u1.sqrt();
    let x = s1 * u2.sin();
    let y = s1 * u2.cos();
    let z = s2 * u3.sin();
    let w = s2 * u3.cos();
    [
        [
            1.0_f64 - 2.0_f64 * (y * y + z * z),
            2.0_f64 * (x * y - z * w),
            2.0_f64 * (x * z + y * w),
        ],
        [
            2.0_f64 * (x * y + z * w),
            1.0_f64 - 2.0_f64 * (x * x + z * z),
            2.0_f64 * (y * z - x * w),
        ],
        [
            2.0_f64 * (x * z - y * w),
            2.0_f64 * (y * z + x * w),
            1.0_f64 - 2.0_f64 * (x * x + y * y),
        ],
    ]
}

// Closed-form Lamb (Hydrodynamics §114) constants for prolate spheroid a > b = c.
fn lamb_prolate_exact(a: f64, b: f64) -> (f64, f64) {
    let e = (1.0_f64 - (b / a) * (b / a)).sqrt();
    let e2 = e * e;
    let e3 = e2 * e;
    let ln_term = ((1.0_f64 + e) / (1.0_f64 - e)).ln();
    let alpha0 = (2.0_f64 * (1.0_f64 - e2) / e3) * (0.5_f64 * ln_term - e);
    let beta0 = (1.0_f64 / e2) - ((1.0_f64 - e2) / (2.0_f64 * e3)) * ln_term;
    (alpha0, beta0)
}

// Closed-form Lamb (Hydrodynamics §114) constants for oblate spheroid a < b = c.
fn lamb_oblate_exact(a: f64, b: f64) -> (f64, f64) {
    let ratio = a / b;
    let e = (1.0_f64 - ratio * ratio).sqrt();
    let e3 = e * e * e;
    let beta0 = (ratio / e3) * (e.asin() - e * ratio);
    let alpha0 = 2.0_f64 - 2.0_f64 * beta0;
    (alpha0, beta0)
}

// ---------------------------------------------------------------------------
// G1: Lamb virtual added mass (sphere, prolate, oblate, triaxial, scaling)
// ---------------------------------------------------------------------------

#[test]
fn g1_lamb_added_mass_sphere_prolate_oblate_and_gk15_diagnostics() {
    let water = water_sample_293k();

    for &r in &[0.01_f64, 0.37_f64, 1.0_f64, 4.5_f64] {
        let model = EllipsoidFluid::new([r, r, r], EllipsoidFluidCoefs::mujoco_default())
            .expect("sphere model");
        let rec = model.lamb_added_mass();
        let vol = (4.0_f64 / 3.0_f64) * PI * r * r * r;
        let want_mv = 0.5_f64 * vol; // == (2/3) * pi * r^3
        let phys_m = model.physical_added_mass_kg(&water);
        let phys_i = model.physical_added_inertia_kg_m2(&water);

        assert!((rec.volume_m3 - vol).abs() <= 1.0e-14_f64 * vol);
        assert!(rec.kappa_sum_defect <= 1.0e-14_f64);
        for axis in 0..3 {
            assert!(
                (rec.kappa[axis] - (2.0_f64 / 3.0_f64)).abs() <= 1.0e-14_f64,
                "r={r} axis={axis} kappa={}",
                rec.kappa[axis]
            );
            assert!(rec.kappa_error_est[axis] <= 1.0e-13_f64);
            assert!(
                (rec.m_v_vol_m3[axis] - want_mv).abs() <= 1.0e-13_f64 * want_mv.max(1.0_f64),
                "r={r} axis={axis} m_v={} want={want_mv}",
                rec.m_v_vol_m3[axis]
            );
            assert!(
                (phys_m[axis] - water.density_kg_m3 * want_mv).abs()
                    <= 1.0e-13_f64 * (water.density_kg_m3 * want_mv).max(1.0_f64)
            );
            assert_eq!(rec.i_v_vol_m5[axis], 0.0_f64);
            assert_eq!(phys_i[axis], 0.0_f64);
        }
    }

    // Prolate spheroids a > b = c vs exact Lamb §114 closed forms.
    for &(a, b) in &[(2.0_f64, 1.0_f64), (5.0_f64, 1.0_f64), (20.0_f64, 1.0_f64)] {
        let rec = compute_lamb_added_mass([a, b, b]).expect("prolate");
        let (alpha0, beta0) = lamb_prolate_exact(a, b);
        let vol = (4.0_f64 / 3.0_f64) * PI * a * b * b;
        assert!((rec.kappa[0] - alpha0).abs() <= 1.0e-13_f64);
        assert!((rec.kappa[1] - beta0).abs() <= 1.0e-13_f64);
        assert!((rec.kappa[2] - beta0).abs() <= 1.0e-13_f64);
        assert!(rec.kappa_sum_defect <= 1.0e-13_f64);
        assert_eq!(rec.i_v_vol_m5[0], 0.0_f64);
        let diff = a * a - b * b;
        let want_i_trans = (vol / 5.0_f64) * (diff * diff * (beta0 - alpha0))
            / (2.0_f64 * diff - (a * a + b * b) * (beta0 - alpha0));
        assert!(
            (rec.i_v_vol_m5[1] - want_i_trans).abs() <= 1.0e-12_f64 * want_i_trans,
            "prolate ({a},{b}) I_trans {} != {want_i_trans}",
            rec.i_v_vol_m5[1]
        );
        assert!((rec.i_v_vol_m5[2] - want_i_trans).abs() <= 1.0e-12_f64 * want_i_trans);
    }

    // Oblate spheroids a < b = c vs exact Lamb §114 closed forms.
    for &(a, b) in &[(0.25_f64, 1.0_f64), (0.05_f64, 1.0_f64)] {
        let rec = compute_lamb_added_mass([a, b, b]).expect("oblate");
        let (alpha0, beta0) = lamb_oblate_exact(a, b);
        assert!((rec.kappa[0] - alpha0).abs() <= 1.0e-13_f64);
        assert!((rec.kappa[1] - beta0).abs() <= 1.0e-13_f64);
        assert!((rec.kappa[2] - beta0).abs() <= 1.0e-13_f64);
        assert_eq!(rec.i_v_vol_m5[0], 0.0_f64);
        assert!(rec.i_v_vol_m5[1] > 0.0_f64);
        assert!((rec.i_v_vol_m5[1] - rec.i_v_vol_m5[2]).abs() <= 1.0e-14_f64 * rec.i_v_vol_m5[1]);
    }

    // Triaxial permutation & scale invariance.
    let base = compute_lamb_added_mass([0.8_f64, 0.5_f64, 0.2_f64]).unwrap();
    let perm = compute_lamb_added_mass([0.5_f64, 0.2_f64, 0.8_f64]).unwrap();
    assert!(base.kappa_sum_defect <= 1.0e-13_f64);
    assert!((base.kappa[0] - perm.kappa[2]).abs() <= 1.0e-14_f64);
    assert!((base.kappa[1] - perm.kappa[0]).abs() <= 1.0e-14_f64);
    assert!((base.kappa[2] - perm.kappa[1]).abs() <= 1.0e-14_f64);

    let tiny = compute_lamb_added_mass([0.8e-6_f64, 0.5e-6_f64, 0.2e-6_f64]).unwrap();
    let huge = compute_lamb_added_mass([0.8e6_f64, 0.5e6_f64, 0.2e6_f64]).unwrap();
    for k in 0..3 {
        assert!((tiny.kappa[k] - base.kappa[k]).abs() <= 1.0e-14_f64);
        assert!((huge.kappa[k] - base.kappa[k]).abs() <= 1.0e-14_f64);
    }

    // Single-panel K15/G7 diagnostic yields ~2.5e-7 sphere error with positive |K15 - G7|.
    let (k15_single, est_single) = lamb_kappa_gk15_single_panel(1.0_f64, 1.0_f64, 1.0_f64);
    assert!((k15_single - (2.0_f64 / 3.0_f64)).abs() < 1.0e-6_f64);
    assert!(est_single > 0.0_f64);
}

// ---------------------------------------------------------------------------
// G1: Falling sphere analytical Stokes (Re << 1) & quadratic (Re >> 1) terminal v
// ---------------------------------------------------------------------------

#[test]
fn g1_falling_sphere_stokes_and_quadratic_terminal_velocities() {
    let g = 9.806_65_f64;

    // 1. Stokes limit (Re << 1): viscous oil card (zero density for exact pure Stokes,
    //    plus finite-density Re << 1 glycerin verification).
    let radius_s = 1.0e-3_f64;
    let mu_oil = 1.2_f64; // Pa*s (high-viscosity glycerin-like fluid)
    let rho_ball = 7_800.0_f64;
    let vol_s = (4.0_f64 / 3.0_f64) * PI * radius_s * radius_s * radius_s;
    let mass_s = rho_ball * vol_s;
    let weight_s = mass_s * g;
    let v_term_stokes = weight_s / (6.0_f64 * PI * mu_oil * radius_s);

    let pure_stokes_fluid = FluidCardSample::try_new(
        "synthetic-oil",
        "liquid",
        "pure Stokes test fixture (rho=0)",
        0.0_f64,
        mu_oil,
        FluidValidRegime::default(),
    )
    .unwrap();
    let sphere_s = EllipsoidFluid::new(
        [radius_s, radius_s, radius_s],
        EllipsoidFluidCoefs::mujoco_default(),
    )
    .unwrap();
    let w_eq = sphere_s
        .eval_local(
            &pure_stokes_fluid,
            &SpatialTwist6::pure_linear([0.0_f64, 0.0_f64, -v_term_stokes]),
            None,
        )
        .unwrap();
    assert!((w_eq.total.force[2] - weight_s).abs() <= 1.0e-14_f64 * weight_s);

    // Integrate Stokes fall from rest with RK4 over 12 relaxation constants tau = m / (6*pi*mu*R).
    let tau = mass_s / (6.0_f64 * PI * mu_oil * radius_s);
    let dt = (12.0_f64 * tau) / 600.0_f64;
    let mut vz = 0.0_f64;
    let accel_stokes = |v: f64| -> f64 {
        let f = sphere_s
            .eval_local(
                &pure_stokes_fluid,
                &SpatialTwist6::pure_linear([0.0_f64, 0.0_f64, v]),
                None,
            )
            .unwrap()
            .total
            .force[2];
        (f - weight_s) / mass_s
    };
    for _ in 0..600 {
        let k1 = accel_stokes(vz);
        let k2 = accel_stokes(vz + 0.5_f64 * dt * k1);
        let k3 = accel_stokes(vz + 0.5_f64 * dt * k2);
        let k4 = accel_stokes(vz + dt * k3);
        vz += (dt / 6.0_f64) * ((k1 + 2.0_f64 * k2) + (2.0_f64 * k3 + k4));
    }
    let exact_vz = -v_term_stokes * (1.0_f64 - (-12.0_f64).exp());
    assert!(
        (vz - exact_vz).abs() <= 1.0e-9_f64 * v_term_stokes,
        "Stokes RK4 vz={vz} != exact={exact_vz}"
    );

    // Finite-density low-Re check (Re << 1 matches Stokes within 1e-3).
    let glycerin = FluidCardSample::try_new(
        "glycerin",
        "liquid",
        "low-Re reference fixture",
        1_260.0_f64,
        1.41_f64,
        FluidValidRegime::default(),
    )
    .unwrap();
    let net_w = (rho_ball - glycerin.density_kg_m3) * vol_s * g;
    let vt_glyc = net_w / (6.0_f64 * PI * glycerin.dynamic_viscosity_pa_s * radius_s);
    let re = glycerin.reynolds(vt_glyc, 2.0_f64 * radius_s).unwrap();
    assert!(re < 0.05_f64, "expected Re << 1, got {re}");
    let f_glyc = sphere_s
        .eval_local(
            &glycerin,
            &SpatialTwist6::pure_linear([0.0_f64, 0.0_f64, -vt_glyc]),
            None,
        )
        .unwrap()
        .total
        .force[2];
    assert!((f_glyc - net_w).abs() / net_w < 5.0e-3_f64);

    // 2. Quadratic limit (Re >> 1): heavy sphere in inviscid/air fluid.
    let air = air_sample_293k();
    let radius_q = 0.08_f64;
    let mass_q = 2.5_f64;
    let coefs = EllipsoidFluidCoefs::mujoco_default();
    let c_blunt = coefs.c_blunt.value; // 0.5 (= 0.5 * C_d)
    let area = PI * radius_q * radius_q;
    let weight_q = mass_q * g;
    let k_quad = c_blunt * air.density_kg_m3 * area;
    let v_term_quad = (weight_q / k_quad).sqrt();

    let pure_quad_fluid = FluidCardSample::try_new(
        "air-inviscid",
        "gas",
        "high-Re pure quadratic fixture (mu=0)",
        air.density_kg_m3,
        0.0_f64,
        FluidValidRegime::default(),
    )
    .unwrap();
    let sphere_q = EllipsoidFluid::new([radius_q, radius_q, radius_q], coefs).unwrap();
    let w_q = sphere_q
        .eval_local(
            &pure_quad_fluid,
            &SpatialTwist6::pure_linear([0.0_f64, 0.0_f64, -v_term_quad]),
            None,
        )
        .unwrap();
    assert!((w_q.total.force[2] - weight_q).abs() <= 1.0e-13_f64 * weight_q);

    // RK4 trajectory matches exact v(t) = -v_t * tanh(t / tau_q) (including virtual mass!).
    let m_eff = mass_q + sphere_q.physical_added_mass_kg(&pure_quad_fluid)[2];
    let tau_q = m_eff / (weight_q * k_quad).sqrt();
    let t_end = 4.0_f64 * tau_q;
    let dt_q = t_end / 800.0_f64;
    let mut vq = 0.0_f64;
    let accel_quad = |v: f64| -> f64 {
        let f = sphere_q
            .eval_local(
                &pure_quad_fluid,
                &SpatialTwist6::pure_linear([0.0_f64, 0.0_f64, v]),
                None,
            )
            .unwrap()
            .total
            .force[2];
        (f - weight_q) / m_eff
    };
    for _ in 0..800 {
        let k1 = accel_quad(vq);
        let k2 = accel_quad(vq + 0.5_f64 * dt_q * k1);
        let k3 = accel_quad(vq + 0.5_f64 * dt_q * k2);
        let k4 = accel_quad(vq + dt_q * k3);
        vq += (dt_q / 6.0_f64) * ((k1 + 2.0_f64 * k2) + (2.0_f64 * k3 + k4));
    }
    let exact_vq = -v_term_quad * (t_end / tau_q).tanh();
    assert!(
        (vq - exact_vq).abs() <= 1.0e-8_f64 * v_term_quad,
        "Quad RK4 vq={vq} != exact={exact_vq}"
    );

    // Full air card at Re >> 1 agrees with pure quadratic terminal velocity to < 1e-4.
    let re_q = air.reynolds(v_term_quad, 2.0_f64 * radius_q).unwrap();
    assert!(re_q > 1.0e4_f64, "expected Re >> 1, got {re_q}");
    let f_air = sphere_q
        .eval_local(
            &air,
            &SpatialTwist6::pure_linear([0.0_f64, 0.0_f64, -v_term_quad]),
            None,
        )
        .unwrap()
        .total
        .force[2];
    assert!((f_air - weight_q).abs() / weight_q < 1.0e-4_f64);

    // InertiaBoxFluid cube of side b = 0.2 m: I = m * b^2 / 6 on all axes.
    let b = 0.2_f64;
    let i_cube = mass_q * b * b / 6.0_f64;
    let box_model = InertiaBoxFluid::new(mass_q, [i_cube, i_cube, i_cube]).unwrap();
    for &side in &box_model.box_sides_m() {
        assert!((side - b).abs() <= 1.0e-15_f64);
    }
    let vt_box = (2.0_f64 * weight_q / (air.density_kg_m3 * b * b)).sqrt();
    let f_box = box_model
        .eval_local(
            &pure_quad_fluid,
            &SpatialTwist6::pure_linear([0.0_f64, 0.0_f64, -vt_box]),
        )
        .unwrap()
        .total
        .force[2];
    assert!((f_box - weight_q).abs() <= 1.0e-13_f64 * weight_q);

    // Ambient wind Galilean invariance.
    let id = [
        [1.0_f64, 0.0_f64, 0.0_f64],
        [0.0_f64, 1.0_f64, 0.0_f64],
        [0.0_f64, 0.0_f64, 1.0_f64],
    ];
    let wind = AmbientFluidFlow::uniform_wind([3.5_f64, -1.2_f64, 2.0_f64]);
    let body_v = SpatialTwist6::pure_linear([3.5_f64, -1.2_f64, 2.0_f64 - v_term_quad]);
    let rel = wind.relative_local_twist(&body_v, &id).unwrap();
    let f_wind = sphere_q.eval_local(&pure_quad_fluid, &rel, None).unwrap();
    assert!((f_wind.total.force[2] - weight_q).abs() <= 1.0e-12_f64 * weight_q);
}

// ---------------------------------------------------------------------------
// G0: Analytical drag Jacobian vs central finite differences & conservative lift
// ---------------------------------------------------------------------------

#[test]
fn g0_raw_drag_jacobian_matches_finite_differences_and_inertia_box() {
    let water = water_sample_293k();
    let vel = SpatialTwist6 {
        angular: [0.8_f64, -1.3_f64, 0.55_f64],
        linear: [2.4_f64, 0.35_f64, -0.18_f64],
    };
    let eps = 1.0e-7_f64;

    for axes in [[0.9_f64, 0.35_f64, 0.12_f64], [1.0_f64, 0.05_f64, 0.05_f64]] {
        let model = EllipsoidFluid::new(axes, EllipsoidFluidCoefs::mujoco_default()).unwrap();
        let jac = model.raw_drag_jacobian_6x6(&water, &vel).unwrap();
        let base_w = model.eval_local(&water, &vel, None).unwrap();

        // Kutta lift, Magnus force, and Kirchhoff added-mass gyroscopic wrench do ZERO work.
        let p_scale = (base_w.total.force[0].abs()
            + base_w.total.force[1].abs()
            + base_w.total.force[2].abs()
            + 1.0_f64)
            * 5.0_f64;
        assert!(base_w.kutta_lift.power_against(&vel).abs() <= 1.0e-13_f64 * p_scale);
        assert!(base_w.magnus_lift.power_against(&vel).abs() <= 1.0e-13_f64 * p_scale);
        assert!(base_w.added_mass_gyro.power_against(&vel).abs() <= 1.0e-13_f64 * p_scale);
        assert!(base_w.drag_total.power_against(&vel) < 0.0_f64);

        let mut max_j = 0.0_f64;
        for row in &jac {
            for &v in row {
                max_j = max_j.max(v.abs());
            }
        }
        for col in 0..6 {
            let mut vp = vel.to_array();
            let mut vm = vel.to_array();
            vp[col] += eps;
            vm[col] -= eps;
            let tp = SpatialTwist6 {
                angular: [vp[0], vp[1], vp[2]],
                linear: [vp[3], vp[4], vp[5]],
            };
            let tm = SpatialTwist6 {
                angular: [vm[0], vm[1], vm[2]],
                linear: [vm[3], vm[4], vm[5]],
            };
            let fp = model
                .eval_local(&water, &tp, None)
                .unwrap()
                .drag_total
                .to_array();
            let fm = model
                .eval_local(&water, &tm, None)
                .unwrap()
                .drag_total
                .to_array();
            for row in 0..6 {
                let fd = (fp[row] - fm[row]) / (2.0_f64 * eps);
                let err = (jac[row][col] - fd).abs();
                assert!(
                    err <= 1.0e-6_f64 * max_j.max(1.0_f64),
                    "axes={axes:?} J[{row}][{col}]={} fd={fd} err={err:.3e}",
                    jac[row][col]
                );
            }
        }
    }

    // InertiaBoxFluid exact diagonal metric vs central finite differences.
    let box_m = InertiaBoxFluid::new(4.0_f64, [0.42_f64, 0.58_f64, 0.70_f64]).unwrap();
    let d_box = box_m.dissipative_metric_block_6x6(&water, &vel).unwrap();
    for col in 0..6 {
        assert!(d_box[col][col] >= 0.0_f64);
        let mut vp = vel.to_array();
        let mut vm = vel.to_array();
        vp[col] += eps;
        vm[col] -= eps;
        let fp = box_m
            .eval_local(
                &water,
                &SpatialTwist6 {
                    angular: [vp[0], vp[1], vp[2]],
                    linear: [vp[3], vp[4], vp[5]],
                },
            )
            .unwrap()
            .drag_total
            .to_array();
        let fm = box_m
            .eval_local(
                &water,
                &SpatialTwist6 {
                    angular: [vm[0], vm[1], vm[2]],
                    linear: [vm[3], vm[4], vm[5]],
                },
            )
            .unwrap()
            .drag_total
            .to_array();
        for row in 0..6 {
            let fd_damp = -(fp[row] - fm[row]) / (2.0_f64 * eps);
            assert!(
                (d_box[row][col] - fd_damp).abs() <= 1.0e-6_f64 * (d_box[col][col] + 1.0_f64),
                "box D[{row}][{col}]={} fd={fd_damp}",
                d_box[row][col]
            );
        }
    }
}

// ---------------------------------------------------------------------------
// G0: Passivity & strictly PSD implicit metric (1,000 slender 20:1 low-AoA cases)
// ---------------------------------------------------------------------------

#[test]
fn g0_passivity_and_psd_metric_1000_slender_20_to_1_low_aoa() {
    let air = air_sample_293k();
    let mut rng = SplitMix64::new(0x36_8219_6B63);
    let mut indefinite_count = 0usize;
    let h = 0.01_f64;

    for case in 0..1_000usize {
        // Aspect ~20:1 slender wing or needle with randomized axis permutation.
        let major = rng.next_range(0.4_f64, 2.0_f64);
        let aspect = rng.next_range(18.0_f64, 24.0_f64);
        let minor = major / aspect;
        let mid = if case % 2 == 0 {
            minor * rng.next_range(1.0_f64, 1.5_f64) // needle
        } else {
            major * rng.next_range(0.35_f64, 0.9_f64) // slender flat blade
        };
        let mut axes = [major, mid, minor];
        let perm = case % 3;
        axes.rotate_left(perm);

        let coefs = if case % 3 == 0 {
            EllipsoidFluidCoefs::custom_fitted(
                1.0_f64,
                0.05_f64,
                1.5_f64,
                1.0_f64,
                1.0_f64,
                "high-contrast blunt/slender drag stress fixture",
            )
        } else {
            EllipsoidFluidCoefs::mujoco_default()
        };
        let model = EllipsoidFluid::new(axes, coefs).expect("valid slender ellipsoid");

        // Low angle of attack in [0.01 deg, 5.0 deg] relative to the major axis.
        let aoa_rad = rng.next_range(0.01_f64, 5.0_f64) * (PI / 180.0_f64);
        let az = rng.next_range(0.0_f64, 2.0_f64 * PI);
        let speed = rng.next_range(0.5_f64, 50.0_f64);
        let mut v_lin = [
            speed * aoa_rad.cos(),
            speed * aoa_rad.sin() * az.cos(),
            speed * aoa_rad.sin() * az.sin(),
        ];
        v_lin.rotate_left(perm);
        let w_ang = [
            rng.next_range(-4.0_f64, 4.0_f64),
            rng.next_range(-4.0_f64, 4.0_f64),
            rng.next_range(-4.0_f64, 4.0_f64),
        ];
        let vel = SpatialTwist6 {
            angular: w_ang,
            linear: v_lin,
        };

        // 1. Strict drag passivity: F_drag . v_rel <= 0.
        let wrench = model.eval_local(&air, &vel, None).unwrap();
        let drag_power = wrench.drag_total.power_against(&vel);
        assert!(
            drag_power <= 0.0_f64,
            "case {case}: passivity violated drag_power={drag_power}"
        );

        // 2. Raw symmetrized damping vs strictly PSD projected metric block.
        let raw_d = model.raw_symmetrized_damping_6x6(&air, &vel).unwrap();
        let raw_lin_eigs = symmetric_3x3_eigenvalues(&extract_3x3(&raw_d, 3)).unwrap();
        let raw_ang_eigs = symmetric_3x3_eigenvalues(&extract_3x3(&raw_d, 0)).unwrap();
        if raw_lin_eigs[0] < -1.0e-12_f64 || raw_ang_eigs[0] < -1.0e-12_f64 {
            indefinite_count += 1;
        }

        let metric = model.dissipative_metric_block_6x6(&air, &vel).unwrap();
        let d_psd = metric.block_6x6;
        for r in 0..6 {
            for c in 0..6 {
                assert_eq!(d_psd[r][c].to_bits(), d_psd[c][r].to_bits());
            }
        }
        let psd_ang_eigs = symmetric_3x3_eigenvalues(&extract_3x3(&d_psd, 0)).unwrap();
        let psd_lin_eigs = symmetric_3x3_eigenvalues(&extract_3x3(&d_psd, 3)).unwrap();
        for k in 0..3 {
            assert!(
                psd_ang_eigs[k] >= 0.0_f64,
                "case {case}: negative ang eig {}",
                psd_ang_eigs[k]
            );
            assert!(
                psd_lin_eigs[k] >= 0.0_f64,
                "case {case}: negative lin eig {}",
                psd_lin_eigs[k]
            );
        }

        // 3. Verify world-rotated congruence & Cholesky of M + h * D_world succeeds.
        if case % 10 == 0 {
            let rot = random_so3(&mut rng);
            let d_world = rotate_metric_block_6x6(&rot, &d_psd).unwrap();
            let mut m_eff = [[0.0_f64; 6]; 6];
            for i in 0..6 {
                m_eff[i][i] = if i < 3 { 1.0e-4_f64 } else { 1.0e-2_f64 };
                for j in 0..6 {
                    m_eff[i][j] += h * d_world[i][j];
                }
            }
            assert!(
                cholesky_6x6_succeeds(&m_eff),
                "case {case}: Cholesky of M + h*D_world failed"
            );
        }
    }

    // Confirm the sweep actually exercised MuJoCo 4.1.0 bug `82196b63e`!
    assert!(
        indefinite_count > 50,
        "expected many raw indefinite 20:1 low-AoA cases, saw only {indefinite_count}"
    );
}

// ---------------------------------------------------------------------------
// G0: Energy ledger closure (<= 1e-12 J)
// ---------------------------------------------------------------------------

#[test]
fn g0_energy_ledger_closure_within_1e_12_j() {
    let water = water_sample_293k();
    let axes = [0.40_f64, 0.22_f64, 0.12_f64];
    let model = EllipsoidFluid::new(axes, EllipsoidFluidCoefs::mujoco_default()).unwrap();
    let mv_phys = model.physical_added_mass_kg(&water);
    let iv_phys = model.physical_added_inertia_kg_m2(&water);

    // Homogeneous body mass + inertia plus Lamb virtual added mass -> M_eff diagonal in body frame.
    let rho_body = 2_000.0_f64;
    let vol = model.lamb_added_mass().volume_m3;
    let m_body = rho_body * vol;
    let i_body = [
        0.2_f64 * m_body * (axes[1] * axes[1] + axes[2] * axes[2]),
        0.2_f64 * m_body * (axes[2] * axes[2] + axes[0] * axes[0]),
        0.2_f64 * m_body * (axes[0] * axes[0] + axes[1] * axes[1]),
    ];
    let m_eff = [
        m_body + mv_phys[0],
        m_body + mv_phys[1],
        m_body + mv_phys[2],
    ];
    let i_eff = [
        i_body[0] + iv_phys[0],
        i_body[1] + iv_phys[1],
        i_body[2] + iv_phys[2],
    ];

    let total_ke = |s: &SpatialTwist6| -> f64 {
        let t_lin = m_eff[0] * s.linear[0] * s.linear[0]
            + m_eff[1] * s.linear[1] * s.linear[1]
            + m_eff[2] * s.linear[2] * s.linear[2];
        let t_ang = i_eff[0] * s.angular[0] * s.angular[0]
            + i_eff[1] * s.angular[1] * s.angular[1]
            + i_eff[2] * s.angular[2] * s.angular[2];
        0.5_f64 * (t_lin + t_ang)
    };

    // Body-frame Kirchhoff equations:
    //   M_eff * dv/dt = (M_body*v) x w + F_fluid(v, w)
    //   I_eff * dw/dt = (I_body*w) x w + tau_fluid(v, w)
    // Note: F_fluid already includes Kirchhoff added-mass gyro (M_v*v x w, M_v*v x v + I_v*w x w).
    // Implicit midpoint step: (s1 - s0)/dt = rhs(0.5*(s0 + s1)) conserves ALL quadratic
    // gyro/lift invariants EXACTLY so `KE(s0) - KE(s1) == -F_drag(s_mid) . s_mid * dt` to machine precision!
    let cross = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let rhs = |s: &SpatialTwist6| -> ([f64; 3], [f64; 3]) {
        let f = model.eval_local(&water, s, None).unwrap().total;
        let pb = [
            m_body * s.linear[0],
            m_body * s.linear[1],
            m_body * s.linear[2],
        ];
        let lb = [
            i_body[0] * s.angular[0],
            i_body[1] * s.angular[1],
            i_body[2] * s.angular[2],
        ];
        let gf = cross(pb, s.angular);
        let gt = cross(lb, s.angular);
        let dw = [
            (gt[0] + f.torque[0]) / i_eff[0],
            (gt[1] + f.torque[1]) / i_eff[1],
            (gt[2] + f.torque[2]) / i_eff[2],
        ];
        let dv = [
            (gf[0] + f.force[0]) / m_eff[0],
            (gf[1] + f.force[1]) / m_eff[1],
            (gf[2] + f.force[2]) / m_eff[2],
        ];
        (dw, dv)
    };

    let mut state = SpatialTwist6 {
        angular: [1.4_f64, -0.9_f64, 0.7_f64],
        linear: [1.8_f64, -0.6_f64, 0.45_f64],
    };
    let ke_initial = total_ke(&state);
    let dt = 2.0e-4_f64;
    let mut total_dissipated_j = 0.0_f64;

    for _ in 0..40 {
        // Fixed-point iteration for implicit midpoint s_mid = 0.5 * (s0 + s1).
        let s0 = state;
        let mut s1 = s0;
        for _ in 0..24 {
            let sm = SpatialTwist6 {
                angular: [
                    0.5_f64 * (s0.angular[0] + s1.angular[0]),
                    0.5_f64 * (s0.angular[1] + s1.angular[1]),
                    0.5_f64 * (s0.angular[2] + s1.angular[2]),
                ],
                linear: [
                    0.5_f64 * (s0.linear[0] + s1.linear[0]),
                    0.5_f64 * (s0.linear[1] + s1.linear[1]),
                    0.5_f64 * (s0.linear[2] + s1.linear[2]),
                ],
            };
            let (dw, dv) = rhs(&sm);
            s1 = SpatialTwist6 {
                angular: [
                    s0.angular[0] + dt * dw[0],
                    s0.angular[1] + dt * dw[1],
                    s0.angular[2] + dt * dw[2],
                ],
                linear: [
                    s0.linear[0] + dt * dv[0],
                    s0.linear[1] + dt * dv[1],
                    s0.linear[2] + dt * dv[2],
                ],
            };
        }
        let s_mid = SpatialTwist6 {
            angular: [
                0.5_f64 * (s0.angular[0] + s1.angular[0]),
                0.5_f64 * (s0.angular[1] + s1.angular[1]),
                0.5_f64 * (s0.angular[2] + s1.angular[2]),
            ],
            linear: [
                0.5_f64 * (s0.linear[0] + s1.linear[0]),
                0.5_f64 * (s0.linear[1] + s1.linear[1]),
                0.5_f64 * (s0.linear[2] + s1.linear[2]),
            ],
        };
        let (_, rec) = model.step_receipt(&water, &s_mid, None, dt).unwrap();
        assert!(rec.drag_power_w <= 0.0_f64);
        assert!(rec.dissipated_j >= 0.0_f64);
        assert!(rec.lift_power_w.abs() <= 1.0e-12_f64);
        assert!(rec.magnus_power_w.abs() <= 1.0e-12_f64);
        assert!(rec.added_mass_gyro_power_w.abs() <= 1.0e-12_f64);
        assert_eq!(rec.authority, FluidAuthority::Estimate);
        total_dissipated_j += rec.dissipated_j;
        state = s1;
    }

    let ke_final = total_ke(&state);
    assert!(total_dissipated_j > 1.0_f64);
    let defect_j = ((ke_initial - ke_final) - total_dissipated_j).abs();
    assert!(
        defect_j <= 1.0e-12_f64,
        "energy ledger closure defect {defect_j:.3e} J > 1e-12 J"
    );

    // Verify trapezoidal receipt helper matches average endpoint power * dt.
    let v0 = SpatialTwist6::pure_linear([2.0_f64, 0.5_f64, 0.0_f64]);
    let v1 = SpatialTwist6::pure_linear([1.6_f64, 0.4_f64, 0.0_f64]);
    let w0 = model.eval_local(&water, &v0, None).unwrap();
    let w1 = model.eval_local(&water, &v1, None).unwrap();
    let trap = FluidStepReceipt::from_trapezoidal_step(
        &water,
        &w0,
        &v0,
        &w1,
        &v1,
        model.lamb_added_mass().m_v_vol_m3,
        model.lamb_added_mass().i_v_vol_m5,
        0.005_f64,
    )
    .unwrap();
    let want_trap = -0.5_f64
        * (w0.drag_total.power_against(&v0) + w1.drag_total.power_against(&v1))
        * 0.005_f64;
    assert!((trap.dissipated_j - want_trap).abs() <= 1.0e-15_f64);
    assert!(trap.added_mass_ke_j > 0.0_f64);
}

// ---------------------------------------------------------------------------
// G0: fs-matdb card resolution, fitted provenance & typed refusals
// ---------------------------------------------------------------------------

#[test]
fn g0_fs_matdb_fluid_cards_provenance_and_typed_refusals() {
    let air = air_sample_293k();
    assert_eq!(air.card_chemistry, "air");
    assert_eq!(air.card_phase, "gas");
    assert!((air.density_kg_m3 - 1.2041_f64).abs() <= 1.0e-15_f64);
    assert!((air.dynamic_viscosity_pa_s - 1.825e-5_f64).abs() <= 1.0e-18_f64);
    assert_eq!(air.authority, FluidAuthority::Estimate);
    assert_eq!(air.valid_regime.temperature_k, Some(293.15_f64));
    assert_eq!(air.valid_regime.pressure_pa, Some(101_325.0_f64));
    assert!(air.kinematic_viscosity_m2_s().unwrap() > 1.0e-5_f64);

    let water = water_sample_293k();
    assert_eq!(water.card_chemistry, "water");
    assert!((water.density_kg_m3 - 998.21_f64).abs() <= 1.0e-12_f64);

    // FluidTransportState adapter.
    let transport =
        FluidTransportState::try_new(998.0_f64, 4182.0_f64, 0.6_f64, 1.0e-3_f64).unwrap();
    let from_tr = FluidCardSample::from_transport(
        "water",
        "liquid",
        "transport-snapshot",
        &transport,
        Some(293.15_f64),
        None,
    )
    .unwrap();
    assert_eq!(from_tr.density_kg_m3, 998.0_f64);
    assert_eq!(from_tr.dynamic_viscosity_pa_s, 1.0e-3_f64);

    // Every empirical default coefficient is explicitly marked fitted with source.
    let coefs = EllipsoidFluidCoefs::mujoco_default();
    for c in [
        &coefs.c_blunt,
        &coefs.c_slender,
        &coefs.c_angular,
        &coefs.c_kutta,
        &coefs.c_magnus,
    ] {
        assert!(c.fitted, "coefficient {} must be marked fitted", c.name);
        assert!(!c.source.is_empty());
    }

    // Typed refusals.
    assert!(matches!(
        compute_lamb_added_mass([0.0_f64, 1.0_f64, 1.0_f64]),
        Err(EllipsoidFluidError::InvalidParameter { .. })
    ));
    assert!(matches!(
        compute_lamb_added_mass([-0.2_f64, 1.0_f64, 1.0_f64]),
        Err(EllipsoidFluidError::InvalidParameter { .. })
    ));
    assert!(matches!(
        compute_lamb_added_mass([f64::NAN, 1.0_f64, 1.0_f64]),
        Err(EllipsoidFluidError::NonFinite { .. })
    ));
    assert!(matches!(
        FluidCardSample::try_new(
            "air",
            "gas",
            "s",
            -1.0_f64,
            1.0e-5_f64,
            FluidValidRegime::default()
        ),
        Err(EllipsoidFluidError::InvalidParameter { .. })
    ));
    assert!(matches!(
        FluidCardSample::try_new(
            "air",
            "gas",
            "s",
            1.2_f64,
            -1.0e-5_f64,
            FluidValidRegime::default()
        ),
        Err(EllipsoidFluidError::InvalidParameter { .. })
    ));
    assert!(matches!(
        FluidCardSample::try_new(
            "air",
            "gas",
            "s",
            f64::INFINITY,
            1.0e-5_f64,
            FluidValidRegime::default()
        ),
        Err(EllipsoidFluidError::NonFinite { .. })
    ));
    assert!(matches!(
        EllipsoidFluid::new(
            [1.0_f64; 3],
            EllipsoidFluidCoefs::custom_fitted(-0.1_f64, 0.25, 1.5, 1.0, 1.0, "src")
        ),
        Err(EllipsoidFluidError::InvalidParameter { .. })
    ));
    assert!(matches!(
        EllipsoidFluid::new(
            [1.0_f64; 3],
            EllipsoidFluidCoefs::custom_fitted(0.5, 0.25, 1.5, 1.0, 1.0, "  ")
        ),
        Err(EllipsoidFluidError::InvalidParameter { .. })
    ));

    // InertiaBoxFluid triangle inequality refusal + valid flat-plate boundary.
    assert!(matches!(
        InertiaBoxFluid::new(2.0_f64, [1.0_f64, 1.0_f64, 3.0_f64]),
        Err(EllipsoidFluidError::InertiaTriangleViolation { axis: 2, .. })
    ));
    let flat_plate = InertiaBoxFluid::new(2.0_f64, [1.0_f64, 1.0_f64, 2.0_f64])
        .expect("thin flat plate saturating triangle inequality is physical");
    assert_eq!(flat_plate.box_sides_m()[2], 0.0_f64);

    // Non-SO(3) reflection rejected by AmbientFluidFlow & rotate_metric_block_6x6.
    let refl = [
        [-1.0_f64, 0.0_f64, 0.0_f64],
        [0.0_f64, 1.0_f64, 0.0_f64],
        [0.0_f64, 0.0_f64, 1.0_f64],
    ];
    assert!(matches!(
        AmbientFluidFlow::STILL.relative_local_twist(&SpatialTwist6::ZERO, &refl),
        Err(EllipsoidFluidError::NotOrthonormal { .. })
    ));
    assert!(matches!(
        rotate_metric_block_6x6(&refl, &[[0.0_f64; 6]; 6]),
        Err(EllipsoidFluidError::NotOrthonormal { .. })
    ));

    // Negative dt refused on receipt.
    let sphere = EllipsoidFluid::new([0.1_f64; 3], EllipsoidFluidCoefs::mujoco_default()).unwrap();
    assert!(matches!(
        sphere.step_receipt(&air, &SpatialTwist6::ZERO, None, -0.01_f64),
        Err(EllipsoidFluidError::InvalidParameter { .. })
    ));
}
