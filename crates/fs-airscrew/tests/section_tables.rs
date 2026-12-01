//! Source-bound propeller sections: independent Reynolds, force and work oracles.

use fs_airfoil::fit::{BsplineAxis, DiffConstraint, DiffDirection, ResidualSurface};
use fs_airfoil::table::{
    ANGLES_ID, AXES_ID, CoefficientTable, ConventionBlock, MOMENT_SIGNS_ID, RegimePatch,
    SurfaceKind,
};
use fs_airscrew::{BladeStation, PreparedRotorSections, Rotor, RotorInput, bemt_solve};

#[path = "section_tables/flow_paths.rs"]
mod flow_paths;

const RHO: f64 = 1.294;
const MU: f64 = 1.7e-5;

fn rotor() -> Rotor {
    Rotor {
        radius_m: 1.2954,
        n_blades: 2,
        camber_ratio: 0.04,
        stations: [
            (0.30, 0.13, 40.0_f64),
            (0.45, 0.17, 30.0),
            (0.60, 0.20, 23.0),
            (0.75, 0.21, 18.5),
            (0.88, 0.20, 15.5),
            (0.96, 0.16, 14.0),
        ]
        .into_iter()
        .map(|(r_over_r, chord_m, degrees)| BladeStation {
            r_over_r,
            chord_m,
            beta_rad: degrees.to_radians(),
        })
        .collect(),
    }
}

/// A single cubic Bezier patch reproduces this affine residual exactly.
/// Independent equal-third Bezier control coordinates are used, not the
/// production Greville helper, fitting routine or table evaluator.
fn table(
    channel: &'static str,
    constant: f64,
    alpha_slope: f64,
    re_slope: f64,
) -> CoefficientTable {
    let alpha_lo = -std::f64::consts::PI;
    let alpha_hi = std::f64::consts::PI;
    let mut coef = Vec::new();
    for a in 0..4 {
        let alpha = alpha_lo + (alpha_hi - alpha_lo) * f64::from(a) / 3.0;
        for r in 0..4 {
            let log_re = 4.0 + 4.0 * f64::from(r) / 3.0;
            coef.push(constant + alpha_slope * alpha + re_slope * (log_re - 5.5));
        }
    }
    CoefficientTable {
        kind: SurfaceKind::Prop,
        channel,
        dossier_record: format!("manufactured-oracle/{channel}"),
        conventions: ConventionBlock {
            axes_id: AXES_ID.into(),
            moment_signs_id: MOMENT_SIGNS_ID.into(),
            angles_id: ANGLES_ID.into(),
            reference_area_convention: "local blade chord times radial strip width".into(),
            wind_reference: "not-applicable".into(),
        },
        patches: vec![RegimePatch {
            regime: "manufactured-reference",
            surface: ResidualSurface {
                axes: [
                    BsplineAxis {
                        name: "alpha_rad",
                        lo: alpha_lo,
                        hi: alpha_hi,
                        n_coef: 4,
                    },
                    BsplineAxis {
                        name: "log10_re",
                        lo: 4.0,
                        hi: 8.0,
                        n_coef: 4,
                    },
                    BsplineAxis {
                        name: "delta_rad",
                        lo: -0.1,
                        hi: 0.1,
                        n_coef: 1,
                    },
                ],
                coef,
                constraints: vec![],
            },
        }],
    }
}

fn tables() -> (CoefficientTable, CoefficientTable) {
    (
        table("cl-residual", 0.0, 0.025, 0.10),
        table("cd-residual", 0.02, 0.0, 0.003),
    )
}

fn coefficients(alpha: f64, camber: f64, log_re: f64) -> (f64, f64) {
    let attached_cl = std::f64::consts::TAU * (alpha + 2.0 * camber);
    let attached_cd = 0.012 + 0.8 * alpha * alpha;
    let blend_coordinate = ((alpha.abs() - 0.25) / 0.2).clamp(0.0, 1.0);
    let blend = blend_coordinate.powi(2) * (3.0 - 2.0 * blend_coordinate);
    // Independent normal pressure projection: Cn=1.98 sin(alpha), Ca=0.
    let normal = 1.98 * alpha.sin();
    let cl = (1.0 - blend) * attached_cl + blend * normal * alpha.cos();
    let cd = (1.0 - blend) * attached_cd + blend * normal * alpha.sin();
    (
        cl + 0.025 * alpha + 0.10 * (log_re - 5.5),
        cd + 0.02 + 0.003 * (log_re - 5.5),
    )
}

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
        "actual={actual:e}, expected={expected:e}"
    );
}

#[test]
fn actual_section_reynolds_uses_density_speed_chord_and_dynamic_viscosity() {
    let rotor = rotor();
    let (cl, cd) = tables();
    let model = PreparedRotorSections::new(&rotor, &cl, &cd, MU).unwrap();
    assert!(std::ptr::eq(model.lift_residual(), &cl));
    assert!(std::ptr::eq(model.drag_residual(), &cd));
    assert_eq!(model.dynamic_viscosity_pa_s(), MU);
    for index in 0..rotor.stations.len() {
        for alpha in [-0.65, -0.1, 0.12, 0.55] {
            for speed in [20.0, 50.0, 100.0] {
                let log_re = (RHO * speed * rotor.stations[index].chord_m / MU).log10();
                let expected = coefficients(alpha, rotor.camber_ratio, log_re);
                let actual = model.section_cl_cd(index, alpha, RHO, speed).unwrap();
                close(actual.0, expected.0, 3e-14);
                close(actual.1, expected.1, 3e-14);
            }
        }
    }
    let twice_viscosity = PreparedRotorSections::new(&rotor, &cl, &cd, 2.0 * MU).unwrap();
    let ordinary = model.section_cl_cd(2, 0.12, RHO, 50.0).unwrap();
    let viscous = twice_viscosity.section_cl_cd(2, 0.12, RHO, 50.0).unwrap();
    close(viscous.0 - ordinary.0, -0.1 * 2.0_f64.log10(), 1e-14);
    close(viscous.1 - ordinary.1, -0.003 * 2.0_f64.log10(), 1e-14);
    assert_eq!(
        twice_viscosity
            .section_cl_cd(2, 0.12, 2.0 * RHO, 50.0)
            .unwrap(),
        ordinary
    );
    assert_eq!(
        twice_viscosity.section_cl_cd(2, 0.12, RHO, 100.0).unwrap(),
        ordinary
    );
    let mut broad = rotor.clone();
    broad.stations[2].chord_m *= 2.0;
    let broad_model = PreparedRotorSections::new(&broad, &cl, &cd, 2.0 * MU).unwrap();
    assert_eq!(
        broad_model.section_cl_cd(2, 0.12, RHO, 50.0).unwrap(),
        ordinary
    );
}

#[test]
fn accepted_bemt_closes_independent_source_loads_momentum_and_profile_work() {
    let rotor = rotor();
    let (cl, cd) = tables();
    let model = PreparedRotorSections::new(&rotor, &cl, &cd, MU).unwrap();
    for (axial, omega) in [(0.0, 45.0), (10.0, 45.0), (14.0, 45.0)] {
        let solution = bemt_solve(&model, RHO, axial, omega).unwrap();
        let mut totals = [0.0; 4];
        for (index, receipt) in solution.stations.iter().enumerate() {
            let station = rotor.stations[index];
            let radius = rotor.radius_m * station.r_over_r;
            let axial_disk = axial + receipt.w_mps;
            let tangential = omega * radius;
            let speed = axial_disk.hypot(tangential);
            let phi = axial_disk.atan2(tangential);
            let alpha = station.beta_rad - phi;
            let log_re = (RHO * speed * station.chord_m / MU).log10();
            let (cl, cd) = coefficients(alpha, rotor.camber_ratio, log_re);
            let force = 0.5 * RHO * speed * speed * station.chord_m * f64::from(rotor.n_blades);
            let thrust = force * (cl * phi.cos() - cd * phi.sin());
            let torque = force * radius * (cl * phi.sin() + cd * phi.cos());
            let factor = |arm: f64| {
                if phi.sin().abs() <= 1e-9 {
                    1.0
                } else {
                    2.0 / std::f64::consts::PI
                        * (-f64::from(rotor.n_blades) * arm / (2.0 * radius * phi.sin().abs()))
                            .exp()
                            .acos()
                }
            };
            let prandtl = (factor(rotor.radius_m - radius)
                * factor(radius - 0.8 * rotor.stations[0].r_over_r * rotor.radius_m))
            .clamp(1e-3, 1.0);
            let momentum =
                4.0 * std::f64::consts::PI * radius * RHO * prandtl * axial_disk * receipt.w_mps;
            close(thrust, momentum, 4e-9);
            close(receipt.alpha_rad, alpha, 3e-14);
            close(receipt.prandtl_f, prandtl, 3e-14);
            let low = if index == 0 {
                0.8 * station.r_over_r
            } else {
                0.5 * (rotor.stations[index - 1].r_over_r + station.r_over_r)
            };
            let high = if index + 1 == rotor.stations.len() {
                1.0
            } else {
                0.5 * (station.r_over_r + rotor.stations[index + 1].r_over_r)
            };
            let width = (high - low) * rotor.radius_m;
            totals[0] += thrust * width;
            totals[1] += torque * width;
            totals[2] += thrust * receipt.w_mps * width;
            totals[3] += force * cd * speed * width;
        }
        close(solution.thrust_n, totals[0], 2e-13);
        close(solution.torque_nm, totals[1], 2e-13);
        close(solution.power.induced_power_w, totals[2], 2e-13);
        close(solution.power.profile_drag_power_w, totals[3], 2e-13);
        close(
            omega * totals[1],
            axial * totals[0] + totals[2] + totals[3],
            3e-13,
        );
        assert!(solution.power.profile_drag_power_w > 0.0);
        println!(
            "{{\"suite\":\"airscrew-sections\",\"case\":\"independent-forces\",\"axial_mps\":{axial},\"thrust_n\":{},\"profile_power_w\":{}}}",
            totals[0], totals[3]
        );
    }
}

#[test]
fn viscosity_changes_solved_rotor_and_matched_reynolds_preserves_similarity() {
    let rotor = rotor();
    let (cl, cd) = tables();
    let model = PreparedRotorSections::new(&rotor, &cl, &cd, MU).unwrap();
    let viscous = PreparedRotorSections::new(&rotor, &cl, &cd, 2.0 * MU).unwrap();
    let ordinary = bemt_solve(&model, RHO, 10.0, 45.0).unwrap();
    let changed = bemt_solve(&viscous, RHO, 10.0, 45.0).unwrap();
    assert!(
        ordinary.thrust_n - changed.thrust_n > 1.0,
        "Reynolds-dependent lift must affect the accepted momentum solution"
    );
    let fast = bemt_solve(&viscous, RHO, 20.0, 90.0).unwrap();
    close(fast.thrust_n, 4.0 * ordinary.thrust_n, 3e-9);
    close(fast.torque_nm, 4.0 * ordinary.torque_nm, 3e-9);
    close(
        fast.power.profile_drag_power_w,
        8.0 * ordinary.power.profile_drag_power_w,
        3e-9,
    );
    for (a, b) in ordinary.stations.iter().zip(&fast.stations) {
        close(b.w_mps, 2.0 * a.w_mps, 3e-9);
        close(b.alpha_rad, a.alpha_rad, 3e-10);
    }
    let dense = bemt_solve(&viscous, 2.0 * RHO, 10.0, 45.0).unwrap();
    close(dense.thrust_n, 2.0 * ordinary.thrust_n, 3e-10);
    close(dense.torque_nm, 2.0 * ordinary.torque_nm, 3e-10);
}

#[test]
fn zero_residuals_retain_original_analytic_bemt_results() {
    let rotor = rotor();
    let cl = table("cl-residual", 0.0, 0.0, 0.0);
    let cd = table("cd-residual", 0.0, 0.0, 0.0);
    let model = PreparedRotorSections::new(&rotor, &cl, &cd, MU).unwrap();
    for axial in [0.0, 10.0, 14.3] {
        assert_eq!(
            bemt_solve(&model, RHO, axial, 45.0).unwrap(),
            bemt_solve(&rotor, RHO, axial, 45.0).unwrap()
        );
    }
}

#[test]
fn source_admission_reuses_native_constraints_and_refuses_wrong_tables() {
    let rotor = rotor();
    let (cl, cd) = tables();
    for mu in [0.0, -MU, f64::NAN, f64::INFINITY] {
        assert_eq!(
            PreparedRotorSections::new(&rotor, &cl, &cd, mu)
                .unwrap_err()
                .code,
            "rotor-section-invalid"
        );
    }
    let mut wrong = cl.clone();
    wrong.kind = SurfaceKind::Wing;
    assert_eq!(
        PreparedRotorSections::new(&rotor, &wrong, &cd, MU)
            .unwrap_err()
            .code,
        "rotor-section-invalid"
    );
    assert_eq!(
        PreparedRotorSections::new(&rotor, &cd, &cl, MU)
            .unwrap_err()
            .code,
        "rotor-section-invalid"
    );
    wrong = cl.clone();
    wrong.dossier_record.clear();
    assert_eq!(
        PreparedRotorSections::new(&rotor, &wrong, &cd, MU)
            .unwrap_err()
            .code,
        "provenance-missing"
    );
    wrong = cl.clone();
    wrong.patches[0].surface.constraints.push(DiffConstraint {
        axis: 1,
        direction: DiffDirection::NonIncreasing,
    });
    assert_eq!(
        PreparedRotorSections::new(&rotor, &wrong, &cd, MU)
            .unwrap_err()
            .code,
        "fit-constraint-violated"
    );
    wrong = cl.clone();
    wrong.patches[0].surface.coef.pop();
    assert_eq!(
        PreparedRotorSections::new(&rotor, &wrong, &cd, MU)
            .unwrap_err()
            .code,
        "rotor-section-invalid"
    );
}

#[test]
fn local_out_of_domain_and_nonphysical_coefficients_never_fall_back() {
    let rotor = rotor();
    let (mut cl, cd) = tables();
    // Restrict a genuinely varying Reynolds axis; no silent spline clamping.
    cl.patches[0].surface.axes[1].lo = 6.5;
    cl.patches[0].surface.axes[1].hi = 7.0;
    let restricted = PreparedRotorSections::new(&rotor, &cl, &cd, MU).unwrap();
    assert_eq!(
        restricted
            .section_cl_cd(2, 0.1, RHO, 50.0)
            .unwrap_err()
            .code,
        "query-outside-fitted-domain"
    );
    assert_eq!(
        bemt_solve(&restricted, RHO, 10.0, 45.0).unwrap_err().code,
        "station-section-domain"
    );
    let (cl, cd) = tables();
    let ordinary = PreparedRotorSections::new(&rotor, &cl, &cd, MU).unwrap();
    assert_eq!(
        ordinary
            .section_cl_cd(2, f64::NAN, RHO, 50.0)
            .unwrap_err()
            .code,
        "non-finite-input"
    );
    assert!(ordinary.section_cl_cd(2, 0.1, RHO, f64::NAN).is_err());
    assert!(ordinary.section_cl_cd(2, 0.1, RHO, 0.0).is_err());
    assert!(ordinary.section_cl_cd(usize::MAX, 0.1, RHO, 50.0).is_err());
    let negative_drag = table("cd-residual", -1.0, 0.0, 0.0);
    let invalid = PreparedRotorSections::new(&rotor, &cl, &negative_drag, MU).unwrap();
    assert_eq!(
        invalid.section_cl_cd(2, 0.1, RHO, 50.0).unwrap_err().code,
        "rotor-section-invalid"
    );
    assert_eq!(
        bemt_solve(&invalid, RHO, 10.0, 45.0).unwrap_err().code,
        "station-section-domain"
    );
}
