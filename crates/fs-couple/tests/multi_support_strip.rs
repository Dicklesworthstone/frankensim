//! Multi-support tensioned strip bridging two or more independently moving supports.
//!
//! Verifies `frankensim-ppwh7`:
//! 1. Translating prestressed belt over two rollers recovering the analytical
//!    prestressed Euler--Bernoulli beam limit and monotone convergence of both
//!    reaction moment and internal bending moment under modal refinement.
//! 2. Load transfer between two moving rollers drawing momentum from ONE shared
//!    moving body (strictly distinct from duplicated independent followers),
//!    exact zero tensile reaction after lift, rotational angular-momentum balance,
//!    and exact closed mechanical work.
//! 3. Non-musical three-sheave cable fixture reusing the shared `fiber_ribbon`
//!    and `multiple/contact_load.rs` maps before a string crossing.
//! 4. Real two-string `MultiBowStringBank` crossing bridging both strings onto
//!    ONE shared tensioned strip via `multiple/contact_load.rs` joint compliance
//!    with unilateral separation and rotational balance.
//! 5. Width-quadrature invariance (distinct from `pexfp.154`) and error guards.

use fs_couple::bowed_string::runtime::reciprocal::bank::{
    MaterialStringSource, ReciprocalStringBank, StringBankOptions, StringBowLocation,
    multiple::{
        contact_load::contact_load_joint_compliance,
        stops::{MaterialStringStop, StringStopSide},
    },
    plate::{SharedMaterialPlateBody, SharedPlateBridge},
    polarization::{TransverseDirection, TransverseDirections},
};
use fs_couple::fiber_ribbon::{
    FiberDirection, FiberRibbonGeometry, FiberRibbonResolution, TensionedFiberRibbon,
    multi_support::{
        MultiSupportStrip, StripCarrierInertia, StripStepDrive, SupportContactInput,
        analytic_prestressed_beam_compliance, analytic_prestressed_beam_moment,
    },
};
use fs_couple::modal_acoustic_time::ModalAcousticTimeBudget;
use fs_couple::render::schedule::force::coupled::{
    ModalCouplingConfig,
    contact::{
        ModalContactConfig,
        friction::{ModalFrictionConfig, multiple::{MultiFrictionConfig, obstacles::FrictionObstacleConfig}},
    },
};
use fs_couple::string_specimen::{
    KELVIN_VOIGT_BENDING_VISCOSITY_PROPERTY as ETA, with_uniform_circular_material_state,
};
use fs_couple::thin_plate::{
    PlateMaterialModel, PlateThicknessConstraint, with_uniform_plate_material_state,
};
use fs_evidence::ValidityDomain;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey,
    PropertyValue, Provenance, QueryPoint, UncertaintyModel,
};
use fs_material::{
    gas::{GasSpec, GasState},
    section::{ConcentricElasticSection, ConcentricMaterialLayer, axial::YOUNG_VISCOSITY_PROPERTY},
    state_point::{
        MaterialPropertySelection, ResolvedMaterialStatePoint, ScalarAdmissibility,
        ScalarPropertyRequirement, resolve_material_state_point,
    },
};
use fs_qty::{Density, Dims, DynViscosity, Pressure};
use fs_scenario::{PrestressedString, ThinPlate};
use fs_tribo::FrictionLaw;

fn with_cx<T>(f: impl FnOnce(&Cx<'_>, &CancelGate) -> T) -> T {
    let gate = CancelGate::new_clock_free();
    fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default()).scope(|arena| {
        f(
            &Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 19,
                    kernel_id: 7,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            ),
            &gate,
        )
    })
}

fn fiber_material(rho: f64, young: f64, eta: f64) -> ResolvedMaterialStatePoint {
    let mut claims = ClaimSet::new();
    let mut requirements = Vec::new();
    for (key, dims, value) in [
        ("density", Density::DIMS, rho),
        ("young_modulus", Pressure::DIMS, young),
        ("poisson_ratio", Dims::NONE, 0.3),
        (ETA, DynViscosity::DIMS, eta),
        (YOUNG_VISCOSITY_PROPERTY, DynViscosity::DIMS, eta),
    ] {
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new(key, dims),
                value: PropertyValue::Scalar { value, dims },
                validity: ValidityDomain::unconstrained()
                    .with("T", 280.0, 310.0)
                    .with("omega", 0.0, 1e8),
                uncertainty: UncertaintyModel::Unstated,
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                observations: vec![],
                provenance: Provenance {
                    source: "multi-support strip fixture".into(),
                    license: "CC0-1.0".into(),
                    artifact: None,
                },
            })
            .unwrap();
        requirements.push(
            ScalarPropertyRequirement::try_new(key, dims, ScalarAdmissibility::Finite).unwrap(),
        );
    }
    let card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: "belt_polymer".into(),
            phase: "solid".into(),
            process: "fixture".into(),
            revision: 0,
        },
        claims,
        vec![],
    )
    .unwrap();
    resolve_material_state_point(
        &card,
        &QueryPoint::new()
            .with("T", 293.15)
            .unwrap()
            .with("omega", 1000.0)
            .unwrap(),
        &requirements,
        MaterialPropertySelection::SingleClaimOnly,
    )
    .unwrap()
}

fn make_belt_ribbon(
    cells: usize,
    transverse_modes: usize,
    tension_n: f64,
    rate_hz: u32,
    gate: &CancelGate,
) -> TensionedFiberRibbon {
    let section = ConcentricElasticSection::try_new(
        0.0,
        vec![ConcentricMaterialLayer {
            outer_radius_m: 1.2e-3,
            material: fiber_material(1400.0, 4.0e9, 2.0e3),
        }],
    )
    .unwrap();
    TensionedFiberRibbon::try_new(
        FiberRibbonGeometry {
            length_m: 1.0,
            width_m: 0.02,
            fiber_count: 10,
            tension_n,
        },
        FiberRibbonResolution {
            cells,
            axial_modes: 2,
            transverse_modes,
        },
        section
            .clone()
            .with_axial_viscosity(YOUNG_VISCOSITY_PROPERTY)
            .unwrap(),
        section.with_kelvin_voigt_bending(ETA).unwrap(),
        rate_hz,
        ModalAcousticTimeBudget::audible_reference(),
        gate,
    )
    .unwrap()
}

/// Solve exact 2-roller pinned prestressed Euler--Bernoulli equilibrium
/// `G R = delta_target` for an analytical prestressed beam with two interior
/// rollers indented by `delta_target = [d1, d2]` (or driven by load at `x_p`).
fn solve_2x2(g: [[f64; 2]; 2], rhs: [f64; 2]) -> [f64; 2] {
    let det = g[0][0] * g[1][1] - g[0][1] * g[1][0];
    [
        (g[1][1] * rhs[0] - g[0][1] * rhs[1]) / det,
        (g[0][0] * rhs[1] - g[1][0] * rhs[0]) / det,
    ]
}

#[test]
fn translating_belt_over_two_rollers_recovers_prestressed_beam_limit_and_moment_convergence() {
    // Prestressed Euler--Bernoulli belt (L = 1.0 m, T = 40 N, EI = 0.35 N m^2)
    // spanning two asymmetric rollers at x1 = 0.28 m and x2 = 0.76 m.
    // Under prescribed roller indentations d1 = 2.0 mm, d2 = 1.1 mm (so both
    // rollers bear unequal positive reactions), compare:
    //  (a) static 2x2 compliance matrix -> exact closed-form prestressed Green's function,
    //  (b) support reaction moment M_rxn = r1 R1 + r2 R2 -> analytical limit,
    //  (c) internal bending moment M_b(x_probe) at x_probe = 0.50 m -> analytical limit.
    let length_m = 1.0;
    let mass_kg = 0.12;
    let tension_n = 40.0;
    let ei = 0.35;
    let s1 = 0.28;
    let s2 = 0.76;
    let x1 = s1 * length_m;
    let x2 = s2 * length_m;
    let target = [2.0e-3, 1.1e-3];

    let g_exact = [
        [
            analytic_prestressed_beam_compliance(length_m, tension_n, ei, x1, x1).unwrap(),
            analytic_prestressed_beam_compliance(length_m, tension_n, ei, x1, x2).unwrap(),
        ],
        [
            analytic_prestressed_beam_compliance(length_m, tension_n, ei, x2, x1).unwrap(),
            analytic_prestressed_beam_compliance(length_m, tension_n, ei, x2, x2).unwrap(),
        ],
    ];
    let r_exact = solve_2x2(g_exact, target);
    assert!(r_exact[0] > 0.0 && r_exact[1] > 0.0);
    let r1_arm = x1 - 0.5 * length_m;
    let r2_arm = x2 - 0.5 * length_m;
    let exact_reaction_moment = r1_arm * r_exact[0] + r2_arm * r_exact[1];
    // Evaluate exact bending moment across a 31-point interior grid for L2 norm convergence
    // (free of single-point Fourier sign crossings) plus the primary roller station x1.
    let grid: Vec<f64> = (1..=31).map(|i| i as f64 / 32.0).collect();
    let exact_mb_at = |s: f64| {
        let x = s * length_m;
        let mb1 = analytic_prestressed_beam_moment(length_m, tension_n, ei, x, x1).unwrap();
        let mb2 = analytic_prestressed_beam_moment(length_m, tension_n, ei, x, x2).unwrap();
        -(r_exact[0] * mb1 + r_exact[1] * mb2)
    };
    let exact_mb_grid: Vec<f64> = grid.iter().map(|&s| exact_mb_at(s)).collect();
    let exact_mb_l2: f64 = exact_mb_grid.iter().map(|v| v * v).sum::<f64>().sqrt();
    let exact_mb_roller1 = exact_mb_at(s1);

    // Also verify pure beam (T = 0) and pure taut cable (EI = 0) limits directly.
    let pure_beam_mid =
        analytic_prestressed_beam_compliance(length_m, 0.0, ei, 0.5, 0.5).unwrap();
    assert!((pure_beam_mid - length_m.powi(3) / (48.0 * ei)).abs() < 1e-15);
    let pure_cable_mid =
        analytic_prestressed_beam_compliance(length_m, tension_n, 0.0, 0.5, 0.5).unwrap();
    assert!((pure_cable_mid - length_m / (4.0 * tension_n)).abs() < 1e-15);

    let mut prev_compliance_err = f64::INFINITY;
    let mut prev_rxn_moment_err = f64::INFINITY;
    let mut prev_bend_l2_err = f64::INFINITY;
    let mut prev_bend_roller1_err = f64::INFINITY;

    for modes in [4, 8, 16, 32, 64] {
        // Static compliance convergence at the two roller stations.
        let strip = MultiSupportStrip::try_new(
            200_000.0,
            length_m,
            mass_kg,
            tension_n,
            ei,
            0.05,
            modes,
            StripCarrierInertia::pinned(),
            2,
        )
        .unwrap();
        let comp = strip.joint_compliance(&[s1, s2]).unwrap();
        assert!((comp.static_elastic(0, 1) - comp.static_elastic(1, 0)).abs() < 1e-16);
        let g_modal = [
            [comp.static_elastic(0, 0), comp.static_elastic(0, 1)],
            [comp.static_elastic(1, 0), comp.static_elastic(1, 1)],
        ];
        let compliance_err = ((g_modal[0][0] - g_exact[0][0]).abs()
            + (g_modal[0][1] - g_exact[0][1]).abs()
            + (g_modal[1][1] - g_exact[1][1]).abs())
            / (g_exact[0][0] + g_exact[1][1]);
        let r_modal = solve_2x2(g_modal, target);
        let rxn_moment_modal = r1_arm * r_modal[0] + r2_arm * r_modal[1];
        let rxn_moment_err = (rxn_moment_modal - exact_reaction_moment).abs()
            / exact_reaction_moment.abs();

        // Settle the live dynamic strip onto the two rigid rollers and verify it
        // reproduces the static modal reaction moment and internal bending moment.
        let mut settled = MultiSupportStrip::try_new(
            4000.0,
            length_m,
            mass_kg,
            tension_n,
            ei,
            0.85,
            modes,
            StripCarrierInertia::pinned(),
            2,
        )
        .unwrap();
        let ramp = 400;
        let hold = 1600;
        let dt = settled.sample_period_s();
        let ramp_norm: f64 = (0..ramp)
            .map(|s| 1.0 - (2.0 * core::f64::consts::PI * (s as f64 + 0.5) / ramp as f64).cos())
            .sum();
        let mut last_rxn_moment = 0.0;
        for step in 0..(ramp + hold) {
            let weight = if step < ramp {
                (1.0 - (2.0 * core::f64::consts::PI * (step as f64 + 0.5) / ramp as f64).cos())
                    / (ramp_norm * dt)
            } else {
                0.0
            };
            let v1 = -target[0] * weight;
            let v2 = -target[1] * weight;
            let frame = settled
                .step_contacts(
                    &StripStepDrive::default(),
                    &[
                        SupportContactInput {
                            station_fraction: s1,
                            support_free_velocity_m_s: v1,
                            support_mobility_m_s_n: 0.0,
                            local_drive_n: 0.0,
                        },
                        SupportContactInput {
                            station_fraction: s2,
                            support_free_velocity_m_s: v2,
                            support_mobility_m_s_n: 0.0,
                            local_drive_n: 0.0,
                        },
                    ],
                )
                .unwrap();
            assert!(frame.energy_residual_j.abs() < 1e-13);
            last_rxn_moment = frame.reaction_moment_n_m;
        }
        assert!(
            (last_rxn_moment - rxn_moment_modal).abs() < 1e-10,
            "modes={modes}: dynamic settled reaction moment {last_rxn_moment} != static {rxn_moment_modal}"
        );
        let bend_l2_err = grid
            .iter()
            .zip(&exact_mb_grid)
            .map(|(&s, &exact)| {
                let d = settled.bending_moment_n_m(s).unwrap() - exact;
                d * d
            })
            .sum::<f64>()
            .sqrt()
            / exact_mb_l2;
        let bend_roller1_err =
            (settled.bending_moment_n_m(s1).unwrap() - exact_mb_roller1).abs()
                / exact_mb_roller1.abs();

        assert!(
            compliance_err < prev_compliance_err,
            "modes={modes}: compliance err {compliance_err} did not decrease below {prev_compliance_err}"
        );
        assert!(
            rxn_moment_err < prev_rxn_moment_err,
            "modes={modes}: reaction moment err {rxn_moment_err} did not decrease below {prev_rxn_moment_err}"
        );
        assert!(
            bend_l2_err < prev_bend_l2_err,
            "modes={modes}: L2 bending moment err {bend_l2_err} did not decrease below {prev_bend_l2_err}"
        );
        assert!(
            bend_roller1_err < prev_bend_roller1_err,
            "modes={modes}: roller-1 bending moment err {bend_roller1_err} did not decrease below {prev_bend_roller1_err}"
        );
        prev_compliance_err = compliance_err;
        prev_rxn_moment_err = rxn_moment_err;
        prev_bend_l2_err = bend_l2_err;
        prev_bend_roller1_err = bend_roller1_err;
    }

    assert!(prev_compliance_err < 2e-5, "final compliance err {prev_compliance_err}");
    assert!(prev_rxn_moment_err < 1e-4, "final reaction moment err {prev_rxn_moment_err}");
    assert!(prev_bend_l2_err < 2e-2, "final L2 bending moment err {prev_bend_l2_err}");
    assert!(prev_bend_roller1_err < 5e-2, "final roller-1 bending moment err {prev_bend_roller1_err}");
}

#[test]
fn translating_belt_load_transfer_zero_tensile_lift_rotational_balance_and_closed_work() {
    // One tensioned belt (from a real TensionedFiberRibbon) carried on a
    // translating & rotating carriage bridging two independently moving rollers.
    // Demonstrates:
    //  1. Coupled load transfer across the two rollers (distinct from duplicated followers).
    //  2. Exact zero tensile reaction after roller 2 withdraws (R2 == 0.0, gap2 > 0.0).
    //  3. Re-contact impact dissipation and load re-sharing when roller 2 returns.
    //  4. Exact linear momentum, angular momentum, and closed mechanical work every step.
    let gate = CancelGate::new_clock_free();
    let ribbon = make_belt_ribbon(1, 12, 60.0, 20000, &gate);
    let carrier = StripCarrierInertia::mounted(0.08, 0.012, 120.0, 1.5, 18.0, 0.25);
    let mut belt = MultiSupportStrip::from_ribbon(&ribbon, FiberDirection::Normal, carrier, 2).unwrap();
    let dt = belt.sample_period_s();

    // Verify rotational participation orthogonality & Bessel bound against M L^2 / 12.
    let rot_p = ribbon.rotation_participation(FiberDirection::Normal);
    let trans_p = ribbon.translation_participation(FiberDirection::Normal);
    for (g, l) in trans_p.iter().zip(&rot_p) {
        assert_eq!(g * l, 0.0, "odd/even participation must be orthogonal");
    }
    let rot_sum: f64 = rot_p.iter().map(|v| v * v).sum();
    assert!(rot_sum > 0.8 * ribbon.rotary_inertia_kg_m2());
    assert!(rot_sum < ribbon.rotary_inertia_kg_m2());

    // Verify off-diagonal joint compliance couples both rollers through ONE moving body.
    let comp = belt.joint_compliance(&[0.30, 0.72]).unwrap();
    assert!((comp.velocity_mobility(0, 1) - comp.velocity_mobility(1, 0)).abs() < 1e-16);
    assert!(comp.velocity_mobility(0, 1).abs() > 1e-6);

    // Compare single shared body against two duplicated independent 1-support bodies
    // under identical drive and roller motion.
    let mut dup_left = MultiSupportStrip::from_ribbon(&ribbon, FiberDirection::Normal, carrier, 1).unwrap();
    let mut dup_right = MultiSupportStrip::from_ribbon(&ribbon, FiberDirection::Normal, carrier, 1).unwrap();
    let shared_probe = belt.clone().step_contacts(
        &StripStepDrive {
            carrier_force_n: 8.0,
            carrier_torque_n_m: 0.4,
            point_loads: &[(0.45, 4.0)],
        },
        &[
            SupportContactInput {
                station_fraction: 0.30,
                support_free_velocity_m_s: -0.02,
                support_mobility_m_s_n: 0.005,
                local_drive_n: 0.0,
            },
            SupportContactInput {
                station_fraction: 0.72,
                support_free_velocity_m_s: 0.01,
                support_mobility_m_s_n: 0.005,
                local_drive_n: 0.0,
            },
        ],
    ).unwrap();
    let dup_l = dup_left.step_contacts(
        &StripStepDrive {
            carrier_force_n: 4.0,
            carrier_torque_n_m: 0.2,
            point_loads: &[(0.45, 2.0)],
        },
        &[SupportContactInput {
            station_fraction: 0.30,
            support_free_velocity_m_s: -0.02,
            support_mobility_m_s_n: 0.005,
            local_drive_n: 0.0,
        }],
    ).unwrap();
    let dup_r = dup_right.step_contacts(
        &StripStepDrive {
            carrier_force_n: 4.0,
            carrier_torque_n_m: 0.2,
            point_loads: &[(0.45, 2.0)],
        },
        &[SupportContactInput {
            station_fraction: 0.72,
            support_free_velocity_m_s: 0.01,
            support_mobility_m_s_n: 0.005,
            local_drive_n: 0.0,
        }],
    ).unwrap();
    assert!(
        (shared_probe.reactions_n[0] - dup_l.reactions_n[0]).abs() > 1e-3
            || (shared_probe.reactions_n[1] - dup_r.reactions_n[1]).abs() > 1e-3,
        "shared strip must transfer momentum differently from duplicated followers"
    );

    // Full dynamic trajectory:
    //  steps   0..120: belt translates over both rollers, torque shifts load from roller 1 -> 2
    //  steps 120..220: roller 2 withdraws rapidly -> exact lift (R2 == 0), all load on roller 1
    //  steps 220..360: roller 2 returns and re-engages with positive impact dissipation
    let mut both_bearing = false;
    let mut shifted_load = false;
    let mut lifted_cleanly = false;
    let mut reengaged = false;
    let mut prev_r1_ratio = None;
    let mut cum_ext = 0.0;
    let mut cum_sweep = 0.0;
    let mut cum_sup = 0.0;
    let mut cum_visc = 0.0;
    let mut cum_impact = 0.0;

    for step in 0..360 {
        let belt_shift = step as f64 * 1.5e-4; // translating belt sweeps rollers along span
        let s1 = 0.25 + belt_shift;
        let s2 = 0.68 + belt_shift;
        let torque = if step < 120 {
            -1.2 + 2.4 * (step as f64 / 120.0)
        } else {
            0.3
        };
        let v2 = if (120..210).contains(&step) {
            0.65 // withdraw roller 2 away from belt
        } else if (210..310).contains(&step) {
            -0.65 // return roller 2 into belt
        } else {
            0.0
        };

        let p_before = belt.linear_momentum_kg_m_s();
        let l_before = belt.angular_momentum_kg_m2_s();
        let (y_before, theta_before) = belt.carrier_pose();
        let (v_before, omega_before) = belt.carrier_velocity();
        let gap2_before = belt.seat_gap_m(1).unwrap();

        let drive = StripStepDrive {
            carrier_force_n: 12.0,
            carrier_torque_n_m: torque,
            point_loads: &[(0.45 + belt_shift, 4.0)],
        };
        let contacts = [
            SupportContactInput {
                station_fraction: s1,
                support_free_velocity_m_s: 0.0,
                support_mobility_m_s_n: 0.004,
                local_drive_n: 0.0,
            },
            SupportContactInput {
                station_fraction: s2,
                support_free_velocity_m_s: v2,
                support_mobility_m_s_n: 0.004,
                local_drive_n: 0.0,
            },
        ];
        let frame = belt.step_contacts(&drive, &contacts).unwrap();

        // 1. Complementarity and non-negativity on every support.
        for i in 0..2 {
            assert!(frame.reactions_n[i] >= 0.0);
            assert!(frame.gaps_m[i] >= 0.0);
            assert_eq!(frame.reactions_n[i] * frame.gaps_m[i], 0.0);
        }

        // 2. Exact discrete linear & angular impulse-momentum balance every step.
        let p_after = belt.linear_momentum_kg_m_s();
        let l_after = belt.angular_momentum_kg_m2_s();
        let y_mid = 0.5 * (y_before + frame.carrier_displacement_m);
        let v_mid = 0.5 * (v_before + frame.carrier_velocity_m_s);
        let theta_mid = 0.5 * (theta_before + frame.carrier_angle_rad);
        let omega_mid = 0.5 * (omega_before + frame.carrier_angular_velocity_rad_s);
        let f_ext_tot = drive.carrier_force_n + 4.0;
        let tau_ext_tot =
            drive.carrier_torque_n_m + (0.45 + belt_shift - 0.5) * ribbon.geometry().length_m * 4.0;
        let p_rate = (p_after - p_before) / dt;
        let expected_p_rate = f_ext_tot
            - carrier.translation_damping_n_s_m * v_mid
            - carrier.translation_stiffness_n_m * y_mid
            - frame.reaction_sum_n;
        assert!(
            (p_rate - expected_p_rate).abs() < 1e-9,
            "step {step}: linear momentum imbalance {} vs {}",
            p_rate,
            expected_p_rate
        );
        let l_rate = (l_after - l_before) / dt;
        let expected_l_rate = tau_ext_tot
            - carrier.rotation_damping_n_m_s_rad * omega_mid
            - carrier.rotation_stiffness_n_m_rad * theta_mid
            - frame.reaction_moment_n_m;
        assert!(
            (l_rate - expected_l_rate).abs() < 1e-9,
            "step {step}: angular momentum imbalance {} vs {}",
            l_rate,
            expected_l_rate
        );

        // 3. Exact per-step mechanical energy closure.
        assert!(
            frame.energy_residual_j.abs() < 1e-13,
            "step {step}: energy residual {}",
            frame.energy_residual_j
        );
        cum_ext += frame.external_work_j;
        cum_sweep += frame.sweep_work_j;
        cum_sup += frame.support_transfer_work_j;
        cum_visc += frame.viscous_dissipation_j;
        cum_impact += frame.impact_dissipation_j;

        // Track physical regimes.
        if step < 120 && frame.reactions_n[0] > 0.0 && frame.reactions_n[1] > 0.0 {
            both_bearing = true;
            let share_1 = frame.reactions_n[0] / frame.reaction_sum_n;
            if let Some(first) = prev_r1_ratio {
                if first - share_1 > 0.15 {
                    shifted_load = true;
                }
            } else if step > 10 {
                prev_r1_ratio = Some(share_1);
            }
        }
        if (150..210).contains(&step) && frame.reactions_n[1] == 0.0 && frame.gaps_m[1] > 0.0 {
            assert!(frame.reactions_n[0] > 0.0, "bearing roller must carry load after lift");
            lifted_cleanly = true;
        }
        if step >= 210 && gap2_before > 0.0 && frame.reactions_n[1] > 0.0 {
            assert!(frame.impact_dissipation_j > 0.0);
            reengaged = true;
        }
    }

    let (k_final, v_final) = belt.energy_j();
    let total_balance =
        (k_final + v_final) + cum_visc + cum_impact + cum_sup - cum_ext - cum_sweep;
    assert!(
        total_balance.abs() < 1e-12,
        "cumulative energy closure failed: {total_balance}"
    );
    assert!(both_bearing, "both rollers must bear during overlap");
    assert!(shifted_load, "load must transfer between rollers");
    assert!(lifted_cleanly, "lifted roller must carry exact zero tensile reaction");
    assert!(reengaged, "returning roller must re-engage cleanly");
}

#[test]
fn three_sheave_cable_fixture_bridges_three_moving_supports_before_string_crossing() {
    // Non-musical cable fixture: one prestressed steel cable bridging THREE
    // independently moving sheaves via `contact_load_joint_compliance` and
    // `MultiSupportStrip` (proving arbitrary k >= 3 supports on one body).
    let gate = CancelGate::new_clock_free();
    let cable_ribbon = make_belt_ribbon(1, 16, 120.0, 10000, &gate);
    let carrier = StripCarrierInertia::free_body(0.25, 0.04);
    let stations = [0.22, 0.50, 0.78];
    let sheave_mob = [0.002, 0.002, 0.002];

    let map = contact_load_joint_compliance(
        &cable_ribbon,
        &stations,
        &sheave_mob,
        carrier,
        cable_ribbon.cell_model().sample_period_s(),
    )
    .unwrap();
    assert_eq!(map.contact_count(), 3);
    for i in 0..3 {
        assert!(map.joint_mobility(i, i) > 0.0);
        for j in 0..3 {
            assert!((map.joint_mobility(i, j) - map.joint_mobility(j, i)).abs() < 1e-16);
        }
    }
    // Opening velocity at the middle sheave causes exact zero tensile reaction there
    // while outer sheaves balance both force and moment.
    let sol = map.solve_unilateral_reactions(&[0.5, -0.8, 0.5]).unwrap();
    assert_eq!(sol.reactions_n[1], 0.0);
    assert!(sol.reactions_n[0] > 0.0 && sol.reactions_n[2] > 0.0);
    assert!((sol.reactions_n[0] - sol.reactions_n[2]).abs() < 1e-12);
    assert!(sol.reaction_moment_n_m.abs() < 1e-12);

    // Run dynamic 3-sheave translation with middle sheave lift and re-engagement.
    let mut cable =
        MultiSupportStrip::from_ribbon(&cable_ribbon, FiberDirection::Normal, carrier, 3).unwrap();
    let mut mid_lifted = false;
    for step in 0..160 {
        let shift = step as f64 * 1.0e-4;
        let v_mid = if (40..100).contains(&step) { 0.8 } else { -0.05 };
        let frame = cable
            .step_contacts(
                &StripStepDrive {
                    carrier_force_n: 15.0,
                    carrier_torque_n_m: 0.0,
                    point_loads: &[],
                },
                &[
                    SupportContactInput {
                        station_fraction: 0.22 + shift,
                        support_free_velocity_m_s: 0.0,
                        support_mobility_m_s_n: 0.002,
                        local_drive_n: 0.0,
                    },
                    SupportContactInput {
                        station_fraction: 0.50 + shift,
                        support_free_velocity_m_s: v_mid,
                        support_mobility_m_s_n: 0.002,
                        local_drive_n: 0.0,
                    },
                    SupportContactInput {
                        station_fraction: 0.78 + shift,
                        support_free_velocity_m_s: 0.0,
                        support_mobility_m_s_n: 0.002,
                        local_drive_n: 0.0,
                    },
                ],
            )
            .unwrap();
        assert!(frame.energy_residual_j.abs() < 1e-13);
        for i in 0..3 {
            assert!(frame.reactions_n[i] >= 0.0);
            assert!(frame.gaps_m[i] >= 0.0);
            assert_eq!(frame.reactions_n[i] * frame.gaps_m[i], 0.0);
        }
        if step == 70 {
            assert_eq!(frame.reactions_n[1], 0.0);
            assert!(frame.reactions_n[0] > 0.0 && frame.reactions_n[2] > 0.0);
            mid_lifted = true;
        }
    }
    assert!(mid_lifted);
}

#[test]
fn multi_bow_string_bank_contact_load_joint_compliance_bridges_two_strings_without_duplicating_follower() {
    // Real two-string MultiBowStringBank where BOTH strings bridge ONE shared
    // TensionedFiberRibbon (1 cell, 2 distinct contact stations along the strip)
    // and share a coupled plate bridge.
    with_cx(|cx, gate| {
        let string_mat = fiber_material(7800.0, 200e9, 10.0);
        let make_string = |tension_n: f64| {
            let spec = PrestressedString {
                length_m: 0.5,
                tension_n,
                lin_density_kg_m: 1.0,
                axial_stiffness_n: 1.0,
                width_m: 1.0,
                n_modes: 4,
                damping_ratio: 0.0,
                rayleigh: None,
                bending_stiffness_n_m2: 0.0,
                kelvin_voigt_bending: None,
                relaxation_bending: None,
                polarization_detune: 0.0,
                moving_end: false,
                tension_loss_factor: None,
                bending_loss_factor: None,
            };
            MaterialStringSource::Homogeneous(
                with_uniform_circular_material_state(spec, 0.0003, &string_mat)
                    .unwrap()
                    .with_kelvin_voigt_bending_loss()
                    .unwrap(),
            )
            .with_transverse_polarizations(
                TransverseDirections::try_new([1.0, 0.0], [1.0, 0.0]).unwrap(),
            )
            .unwrap()
        };
        let plate = with_uniform_plate_material_state(
            ThinPlate {
                length_m: 0.4,
                width_m: 0.3,
                thickness_m: 1.0,
                density_kg_m3: 1.0,
                e1_pa: 1.0,
                e2_pa: 1.0,
                nu12: 0.0,
                g12_pa: 1.0,
                material_angle_rad: 0.0,
                damping_ratio: 0.0,
                thermoelastic: None,
                kelvin_voigt_bending: None,
                n_modes: 2,
                geometric_nonlinearity: false,
                pretension_n_m: 0.0,
                clamped: false,
            },
            &string_mat,
            PlateMaterialModel::Isotropic,
            PlateThicknessConstraint::FixedThickness(0.001),
        )
        .unwrap()
        .with_kelvin_voigt_bending_loss()
        .unwrap();
        let body = SharedMaterialPlateBody {
            specimen: plate,
            bridges: vec![
                SharedPlateBridge {
                    station_fraction: 0.8,
                    stiffness_n_m: 3000.0,
                    damping_n_s_m: 0.1,
                    rest_extension_m: 0.0,
                };
                2
            ],
            modal_budget: ModalAcousticTimeBudget::audible_reference(),
            listener_m: 1.0,
        };
        let gas = GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101325.0).unwrap();
        let law = FrictionLaw::Coulomb {
            static_mu: 0.8,
            kinetic_mu: 0.4,
        };
        let opts = StringBankOptions {
            sample_rate_hz: 48_000,
            bow: StringBowLocation {
                string: 0,
                station_fraction: 0.2,
            },
            string_budget: ModalAcousticTimeBudget::audible_reference(),
            network: ModalCouplingConfig {
                max_modes: 64,
                max_connections: 8,
                max_setup_terms: 65536,
                nyquist_guard_fraction: 0.9,
                maximum_total_energy_j: 100.0,
                maximum_abs_pressure_pa: 1e6,
                maximum_abs_connection_force_n: 100.0,
                solve_relative_tolerance: 1e-10,
                energy_absolute_tolerance_j: 1e-12,
                energy_relative_tolerance: 1e-8,
            },
            friction: ModalFrictionConfig {
                max_iterations: 96,
                maximum_force_n: 100.0,
                maximum_slip_speed_m_s: 10.0,
                force_absolute_tolerance_n: 1e-10,
                force_relative_tolerance: 1e-9,
                sticking_tolerance_m: 1e-12,
            },
        };
        let raw = ReciprocalStringBank::from_material_plate(
            cx,
            vec![make_string(20.0), make_string(28.0)],
            gas,
            body,
            law,
            opts,
            gate,
        )
        .unwrap();

        let hair_section = ConcentricElasticSection::try_new(
            0.0,
            vec![ConcentricMaterialLayer {
                outer_radius_m: 40e-6,
                material: fiber_material(1300.0, 3e9, 50.0),
            }],
        )
        .unwrap();
        let ribbon = TensionedFiberRibbon::try_new(
            FiberRibbonGeometry {
                length_m: 0.61,
                width_m: 0.01,
                fiber_count: 180,
                tension_n: 60.0,
            },
            FiberRibbonResolution {
                cells: 1,
                axial_modes: 2,
                transverse_modes: 6,
            },
            hair_section
                .clone()
                .with_axial_viscosity(YOUNG_VISCOSITY_PROPERTY)
                .unwrap(),
            hair_section.with_kelvin_voigt_bending(ETA).unwrap(),
            48_000,
            ModalAcousticTimeBudget::audible_reference(),
            gate,
        )
        .unwrap();

        let bank = raw
            .with_tensioned_fiber_ribbon(
                ribbon,
                0.40,
                MultiFrictionConfig {
                    max_ports: 4,
                    max_sweeps: 128,
                    max_setup_terms: 200_000,
                },
                gate,
            )
            .unwrap();
        // Attach TWO normal stops (one on string 0, one on string 1) to TWO
        // distinct moving stations along the SAME shared fiber strip!
        let fiber = bank.source().fiber_ribbon().unwrap();
        let recv_0 = fiber.normal_stop_receiver_at(0, 0.40).unwrap();
        let recv_1 = fiber.normal_stop_receiver_at(0, 0.46).unwrap();
        assert_eq!(recv_0.component, recv_1.component, "both strings share ONE strip body");

        let make_stop = |string: usize, station_fraction: f64, body| MaterialStringStop {
            location: StringBowLocation {
                string,
                station_fraction,
            },
            side: StringStopSide::Along(TransverseDirection::try_new([0.0, 1.0]).unwrap()),
            body: Some(body),
            law: fs_dcontact::Obstacle::new(
                vec![-1.0],
                1,
                1,
                vec![0.0],
                vec![1.0],
                5000.0,
                1.0,
                "crossing fixture".into(),
            )
            .unwrap(),
            limits: ModalContactConfig {
                max_iterations: 96,
                maximum_force_n: 10.0,
                maximum_penetration_m: 0.001,
                force_absolute_tolerance_n: 1e-11,
                force_relative_tolerance: 1e-9,
            },
        };
        let bank = bank
            .with_string_stops(
                vec![
                    make_stop(0, 0.20, recv_0),
                    make_stop(1, 0.20, recv_1),
                ],
                FrictionObstacleConfig {
                    max_contacts: 2,
                    max_setup_terms: 1_000_000,
                },
                gate,
            )
            .unwrap();

        let carrier = StripCarrierInertia::free_body(0.06, 0.002);
        let map = bank
            .multi_support_joint_compliance(&[0.40, 0.46], carrier, gate)
            .unwrap();
        assert_eq!(map.contact_count(), 2);
        assert!(map.joint_mobility(0, 0) > 0.0 && map.joint_mobility(1, 1) > 0.0);
        // Symmetric cross-compliance across the two distinct strings via the shared strip.
        assert!((map.joint_mobility(0, 1) - map.joint_mobility(1, 0)).abs() < 1e-16);
        assert!(map.joint_mobility(0, 1) > 0.0);
        // Support-side mobility includes both string normal mobilities without double-counting the strip.
        assert!(map.support_mobility_m_s_n[0] > 0.0 && map.support_mobility_m_s_n[3] > 0.0);

        // Unilateral crossing lift: string 0 opens while string 1 stays bearing.
        let sol = map.solve_unilateral_reactions(&[-0.25, 0.35]).unwrap();
        assert_eq!(sol.reactions_n[0], 0.0);
        assert!(sol.reactions_n[1] > 0.0);
        assert_eq!(sol.active_count, 1);

        // Step the bank's live shared MultiSupportStrip through a string-crossing transfer.
        let mut strip = bank.multi_support_strip(carrier).unwrap();
        let sup_mob_0 = map.support_mobility_m_s_n[0];
        let sup_mob_1 = map.support_mobility_m_s_n[3];
        let mut crossed = false;
        for step in 0..120 {
            let travel = step as f64 * 2.0e-4;
            let share_1 = (step as f64 / 80.0).clamp(0.0, 1.0);
            let roll_v = if step >= 80 { 0.4 } else { 0.0 };
            let frame = strip
                .step_contacts(
                    &StripStepDrive {
                        carrier_force_n: 1.2,
                        carrier_torque_n_m: 0.02 * (2.0 * share_1 - 1.0),
                        point_loads: &[],
                    },
                    &[
                        SupportContactInput {
                            station_fraction: 0.40 + travel,
                            support_free_velocity_m_s: roll_v,
                            support_mobility_m_s_n: sup_mob_0,
                            local_drive_n: 0.0,
                        },
                        SupportContactInput {
                            station_fraction: 0.46 + travel,
                            support_free_velocity_m_s: -0.02,
                            support_mobility_m_s_n: sup_mob_1,
                            local_drive_n: 0.0,
                        },
                    ],
                )
                .unwrap();
            assert!(frame.energy_residual_j.abs() < 1e-13);
            if step == 110 {
                assert_eq!(frame.reactions_n[0], 0.0);
                assert!(frame.reactions_n[1] > 0.0);
                crossed = true;
            }
        }
        assert!(crossed);
    });
}

#[test]
fn width_quadrature_invariance_and_error_guards() {
    // Whole-strip multi-support compliance is invariant to pexfp.154 width cell count.
    let gate = CancelGate::new_clock_free();
    let carrier = StripCarrierInertia::free_strip();
    let stations = [0.30, 0.70];
    let ref_ribbon = make_belt_ribbon(1, 8, 50.0, 48_000, &gate);
    let ref_comp = ref_ribbon
        .joint_compliance(
            &stations,
            FiberDirection::Normal,
            carrier,
            ref_ribbon.cell_model().sample_period_s(),
        )
        .unwrap();
    for cells in [3, 5] {
        let ribbon = make_belt_ribbon(cells, 8, 50.0, 48_000, &gate);
        let comp = ribbon
            .joint_compliance(
                &stations,
                FiberDirection::Normal,
                carrier,
                ribbon.cell_model().sample_period_s(),
            )
            .unwrap();
        for (a, b) in comp
            .velocity_mobility_m_s_n
            .iter()
            .zip(&ref_comp.velocity_mobility_m_s_n)
        {
            assert!((a - b).abs() < 1e-15);
        }
        for (a, b) in comp
            .static_elastic_m_n
            .iter()
            .zip(&ref_comp.static_elastic_m_n)
        {
            assert!((a - b).abs() < 1e-15);
        }
    }
    // Invalid endpoints, negative mobilities, and mismatched counts refuse cleanly.
    assert!(
        ref_ribbon
            .joint_compliance(&[0.0, 0.5], FiberDirection::Normal, carrier, 1e-4)
            .is_err()
    );
    assert!(
        contact_load_joint_compliance(&ref_ribbon, &stations, &[-0.1, 0.1], carrier, 1e-4).is_err()
    );
    assert!(
        contact_load_joint_compliance(&ref_ribbon, &stations, &[0.1], carrier, 1e-4).is_err()
    );
}
