//! Multi-opening single-chamber counterflow momentum transport (`frankensim-l9co6`).
//!
//! Verifies:
//! 1. Symmetric two-aperture tank: recovers exact equal-flow parallel Helmholtz
//!    limit, independently imposes opposite flow with exact zero net compression
//!    and finite kinetic storage, and verifies exponential decay under physical
//!    Bessel bore resistance with exact time-domain energy closure.
//! 2. Non-identical vents: proves physical bore viscosity couples the Helmholtz
//!    compression mode to the zero-frequency circulation state (`R_0/L_0 != R_1/L_1`),
//!    strictly distinct from discarding the zero eigenvector, while preserving
//!    exact L-orthogonal kinetic split and energy closure.
//! 3. 824 Hz counterflow wave (`bf6bq` mechanism): an antisymmetric interior
//!    standing mode coupled to a rocking zero-net-volume wall mode drives the
//!    two openings oppositely, exchanges wall kinetic energy reciprocally, and
//!    dissipates in the physical bores with zero uniform compression.
//! 4. Exact `fs-feec` `InteriorMultiport` + `fs-bem` `baffled_piston_array_impedance`
//!    composition on a symmetric 3D tank: decoupled common/difference coordinates,
//!    zero double-counting guards, reciprocity, and exact harmonic power closure.
//! 5. Held-out 3D closed shell (`SpherePanels` + `fs-bem` `aperture_impedance` +
//!    `fs-feec` `InteriorMultiport`) comparing non-identical openings: nonzero
//!    common-difference coupling, positive bore & BEM exterior radiation power,
//!    and exact reciprocal power closure.
//! 6. Three openings (`M = 3`, 1 common + 2 circulation states) with mutual
//!    inertance and attached multiport `RadiationModel` exterior load.

use fs_bem::helmholtz::aperture::{
    Aperture, ApertureRoute, BaffledPiston, aperture_impedance, baffled_piston_array_impedance,
};
use fs_bem::helmholtz::Medium as BemMedium;
use fs_bem::panel3d::SpherePanels;
use fs_couple::cavity_modal::multi_opening::{
    ChamberOpening, ChamberStandingMode, EndInertiaOwner, MultiOpeningCavity,
    common_difference_basis, compose_interior_baffled_impedance,
    compose_interior_exterior_impedance,
};
use fs_couple::cavity_modal::shared::CavitySurface;
use fs_couple::cavity_modal::{CavityNeckLoss, HelmholtzModalCavity};
use fs_couple::modal_acoustic_time::{
    ModalAcousticMode, ModalAcousticState, ModalAcousticTimeBudget, ModalAcousticTimeModel,
};
use fs_couple::render::plate::impact::radiation::{Model as RadiationModel, Pole as RadiationPole};
use fs_couple::render::schedule::force::coupled::ModalCouplingConfig;
use fs_exec::CancelGate;
use fs_feec::acoustics::helmholtz::multiport::{BoundaryMode, InteriorMultiport};
use fs_feec::acoustics::helmholtz::{HelmholtzFe, Medium as FeMedium};
use fs_feec::fixtures::kuhn_cube;
use fs_material::gas::{GasSpec, GasState};
use fs_math::c64::C64;
use fs_scenario::{HelmholtzCavity, NeckEnd};

fn dry_air() -> GasState {
    GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101325.0).unwrap()
}

fn coupling_config() -> ModalCouplingConfig {
    ModalCouplingConfig {
        max_modes: 64,
        max_connections: 32,
        max_setup_terms: 131_072,
        nyquist_guard_fraction: 0.9,
        maximum_total_energy_j: 100.0,
        maximum_abs_pressure_pa: 1e6,
        maximum_abs_connection_force_n: 1e5,
        solve_relative_tolerance: 1e-11,
        energy_absolute_tolerance_j: 1e-12,
        energy_relative_tolerance: 1e-9,
    }
}

fn scaled_box_pts(dims: [f64; 3], pts: &mut [[f64; 3]]) {
    for p in pts {
        p[0] *= dims[0];
        p[1] *= dims[1];
        p[2] *= dims[2];
    }
}

fn face_patch(fe: &HelmholtzFe<'_>, axis: usize, coord: f64) -> Vec<[u32; 3]> {
    fe.boundary_faces()
        .into_iter()
        .filter(|face| {
            face.iter()
                .all(|&v| (fe.positions()[v as usize][axis] - coord).abs() < 1e-12)
        })
        .collect()
}

fn closed_surface_from_fe(fe: &HelmholtzFe<'_>) -> (SpherePanels, Vec<[u32; 3]>) {
    let faces = fe.boundary_faces();
    let triangles = faces
        .iter()
        .map(|&face| {
            let mut tri = face.map(|v| fe.positions()[v as usize]);
            let (_, normal, _) = fe.boundary_geometry(face).unwrap();
            let a = [
                tri[1][0] - tri[0][0],
                tri[1][1] - tri[0][1],
                tri[1][2] - tri[0][2],
            ];
            let b = [
                tri[2][0] - tri[0][0],
                tri[2][1] - tri[0][1],
                tri[2][2] - tri[0][2],
            ];
            let cross = [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ];
            if cross[0] * normal[0] + cross[1] * normal[1] + cross[2] * normal[2] < 0.0 {
                tri.swap(1, 2);
            }
            tri
        })
        .collect();
    (SpherePanels::from_triangles(triangles).unwrap(), faces)
}

#[test]
fn symmetric_two_aperture_tank_recovers_helmholtz_limit_and_zero_compression_counterflow() {
    let gate = CancelGate::new_clock_free();
    let gas = dry_air();
    let volume_m3 = 0.004;
    let radius_m = 0.012;
    let bore_length_m = 0.020;
    let rate_hz = 48_000_u32;
    let dt = 1.0 / f64::from(rate_hz);

    // 1. Lossless symmetric two-aperture tank: verify exact equal-flow Helmholtz limit
    //    AND zero-compression opposite-flow circulation with constant kinetic storage.
    let op = ChamberOpening::circular_loss(
        radius_m,
        bore_length_m,
        EndInertiaOwner::Compact(NeckEnd::Flanged),
        EndInertiaOwner::Compact(NeckEnd::Flanged),
        0.0,
    )
    .unwrap();
    let l_single = op.local_inertance_kg_m4(&gas).unwrap();
    let c_ac = volume_m3 / (gas.density * gas.sound_speed * gas.sound_speed);
    // Two identical vents in parallel double conductance: omega_H = sqrt(2 / (C * L_1)).
    let expected_omega_h = (2.0 / (c_ac * l_single)).sqrt();

    // (a) Equal-flow Helmholtz mode: Q(0) = [+Q0, +Q0].
    let q0 = 2.0e-4;
    let mut helm = MultiOpeningCavity::new(
        volume_m3,
        gas,
        vec![op, op],
        None,
        vec![],
        vec![],
        rate_hz,
        &[q0, q0],
        ModalAcousticTimeBudget::audible_reference(),
        coupling_config(),
        &gate,
    )
    .unwrap();
    assert!((helm.helmholtz_omega_rad_s() - expected_omega_h).abs() < 1e-11 * expected_omega_h);
    // Also cross-check against single-neck HelmholtzModalCavity (half volume -> same omega_H).
    let single_half = HelmholtzModalCavity::new(
        HelmholtzCavity {
            volume_m3: 0.5 * volume_m3,
            neck_radius_m: radius_m,
            neck_length_m: bore_length_m,
            inner_end: NeckEnd::Flanged,
            outer_end: NeckEnd::Flanged,
        },
        gas,
        CavityNeckLoss::Resistance(0.0),
    )
    .unwrap();
    assert!(
        (helm.helmholtz_omega_rad_s() - single_half.isolated_omega_rad_s()).abs()
            < 1e-11 * expected_omega_h
    );

    let e0_helm = helm.observe().unwrap().opening_kinetic_energy_j;
    assert!((e0_helm - l_single * q0 * q0).abs() < 1e-16);
    for step in 1..=200 {
        let frame = helm.step(&[], &[0.0, 0.0], &gate).unwrap();
        assert!(frame.energy_residual_j.abs() <= frame.energy_tolerance_j);
        let obs = helm.observe().unwrap();
        let t = step as f64 * dt;
        let expected_q_com = 2.0 * q0 * (expected_omega_h * t).cos();
        let expected_p0 = -(2.0 * q0 / (expected_omega_h * c_ac)) * (expected_omega_h * t).sin();
        assert!((obs.common_flow_m3_s - expected_q_com).abs() < 1e-12 * q0);
        assert!((obs.uniform_pressure_increment_pa - expected_p0).abs() < 1e-10);
        assert!(obs.difference_flows_m3_s[0].abs() < 1e-15);
        assert!(obs.circulation_kinetic_energy_j < 1e-22);
        assert!((obs.compression_energy_j + obs.opening_kinetic_energy_j - e0_helm).abs() < 1e-15);
    }

    // (b) Opposite-flow circulation mode (lossless): Q(0) = [+Q0, -Q0].
    //     Must produce EXACT zero net compression and retain constant kinetic storage!
    let mut circ_lossless = MultiOpeningCavity::new(
        volume_m3,
        gas,
        vec![op, op],
        None,
        vec![],
        vec![],
        rate_hz,
        &[q0, -q0],
        ModalAcousticTimeBudget::audible_reference(),
        coupling_config(),
        &gate,
    )
    .unwrap();
    let expected_k_circ = l_single * q0 * q0;
    for _ in 0..200 {
        let frame = circ_lossless.step(&[], &[0.0, 0.0], &gate).unwrap();
        assert!(frame.energy_residual_j.abs() <= frame.energy_tolerance_j);
        let obs = circ_lossless.observe().unwrap();
        assert!(obs.common_flow_m3_s.abs() < 1e-17);
        assert!(obs.net_volume_change_m3.abs() < 1e-19);
        assert!(obs.uniform_pressure_increment_pa.abs() < 1e-14);
        assert!(obs.compression_energy_j < 1e-24);
        assert!(obs.common_kinetic_energy_j < 1e-24);
        assert!((obs.circulation_kinetic_energy_j - expected_k_circ).abs() < 1e-15);
        assert!((obs.opening_flows_m3_s[0] - q0).abs() < 1e-15);
        assert!((obs.opening_flows_m3_s[1] + q0).abs() < 1e-15);
    }

    // (c) Physical Bessel bore resistance: opposite flow decays exponentially at
    //     exact rate R_bore / L_1 with zero compression and exact energy closure!
    let op_visc = ChamberOpening::circular_bessel(
        radius_m,
        bore_length_m,
        EndInertiaOwner::Compact(NeckEnd::Flanged),
        EndInertiaOwner::Compact(NeckEnd::Flanged),
        &gas,
        expected_omega_h,
    )
    .unwrap();
    assert!(op_visc.bore_resistance_pa_s_m3 > 0.0);
    let decay_rate = op_visc.bore_resistance_pa_s_m3 / l_single;
    let mut circ_visc = MultiOpeningCavity::new(
        volume_m3,
        gas,
        vec![op_visc, op_visc],
        None,
        vec![],
        vec![],
        rate_hz,
        &[q0, -q0],
        ModalAcousticTimeBudget::audible_reference(),
        coupling_config(),
        &gate,
    )
    .unwrap();
    let mut cum_diss = 0.0;
    for step in 1..=600 {
        let frame = circ_visc.step(&[], &[0.0, 0.0], &gate).unwrap();
        cum_diss += frame.total_dissipation_j();
        assert!(frame.energy_residual_j.abs() <= frame.energy_tolerance_j);
        let obs = circ_visc.observe().unwrap();
        let t = step as f64 * dt;
        let expected_q = q0 * (-decay_rate * t).exp();
        assert!(obs.compression_energy_j < 1e-24);
        assert!((obs.opening_flows_m3_s[0] - expected_q).abs() < 1e-12 * q0);
        assert!((obs.opening_flows_m3_s[1] + expected_q).abs() < 1e-12 * q0);
        assert!((obs.circulation_kinetic_energy_j + cum_diss - expected_k_circ).abs() < 1e-13);
    }
    assert!(cum_diss > 0.0 && circ_visc.observe().unwrap().circulation_kinetic_energy_j < expected_k_circ);

    // (d) Driven opposite exterior pressures [+P, -P]: verify reciprocal power closure.
    let mut driven = MultiOpeningCavity::new(
        volume_m3,
        gas,
        vec![op_visc, op_visc],
        None,
        vec![],
        vec![],
        rate_hz,
        &[0.0, 0.0],
        ModalAcousticTimeBudget::audible_reference(),
        coupling_config(),
        &gate,
    )
    .unwrap();
    let mut work = 0.0;
    let mut diss = 0.0;
    for step in 0..240 {
        let p = 5.0 * (2.0 * core::f64::consts::PI * 180.0 * step as f64 * dt).sin();
        let frame = driven.step(&[], &[p, -p], &gate).unwrap();
        work += frame.external_work_j;
        diss += frame.total_dissipation_j();
        assert!(frame.energy_residual_j.abs() <= frame.energy_tolerance_j);
        let obs = driven.observe().unwrap();
        assert!(obs.compression_energy_j < 1e-22);
        assert!((obs.opening_flows_m3_s[0] + obs.opening_flows_m3_s[1]).abs() < 1e-15);
    }
    let obs_end = driven.observe().unwrap();
    assert!(obs_end.circulation_kinetic_energy_j > 0.0 && diss > 0.0);
    assert!((obs_end.circulation_kinetic_energy_j + diss - work).abs() < 1e-12);
}

#[test]
fn non_identical_vents_couple_compression_to_circulation_via_viscosity() {
    // Non-identical openings: vent 0 is wide & short, vent 1 is narrow & long,
    // so R_0/L_0 != R_1/L_1. Starting from a PURE Helmholtz flow split
    // (Q_j proportional to 1/L_j, so initial circulation kinetic energy == 0),
    // physical viscosity MUST transfer momentum into the zero-frequency
    // circulation state! Discarding the zero eigenvector omits this exchange.
    let gate = CancelGate::new_clock_free();
    let gas = dry_air();
    let volume_m3 = 0.005;
    let rate_hz = 24_000_u32;
    let omega_ref = 2.0 * core::f64::consts::PI * 220.0;

    // Amplify viscosity regime via realistic narrow vs wide bores (distinct R/L ratios).
    let vent_wide = ChamberOpening::circular_bessel(
        0.014,
        0.010,
        EndInertiaOwner::Compact(NeckEnd::Flanged),
        EndInertiaOwner::Compact(NeckEnd::Flanged),
        &gas,
        omega_ref,
    )
    .unwrap();
    let vent_narrow = ChamberOpening::circular_bessel(
        0.004,
        0.040,
        EndInertiaOwner::Compact(NeckEnd::Flanged),
        EndInertiaOwner::Compact(NeckEnd::Flanged),
        &gas,
        omega_ref,
    )
    .unwrap();
    let l0 = vent_wide.local_inertance_kg_m4(&gas).unwrap();
    let l1 = vent_narrow.local_inertance_kg_m4(&gas).unwrap();
    let tau0 = vent_wide.bore_resistance_pa_s_m3 / l0;
    let tau1 = vent_narrow.bore_resistance_pa_s_m3 / l1;
    assert!((tau1 / tau0) > 5.0, "vents must have strongly distinct R/L decay rates");

    // Pure Helmholtz initial velocity: Q_j = Q_tot * (L_par / L_j) => exact K_circ(0) == 0!
    let l_par = 1.0 / (1.0 / l0 + 1.0 / l1);
    let q_tot = 3.0e-4;
    let q_init = [q_tot * l_par / l0, q_tot * l_par / l1];

    let mut full = MultiOpeningCavity::new(
        volume_m3,
        gas,
        vec![vent_wide, vent_narrow],
        None,
        vec![],
        vec![],
        rate_hz,
        &q_init,
        ModalAcousticTimeBudget::audible_reference(),
        coupling_config(),
        &gate,
    )
    .unwrap();
    let obs0 = full.observe().unwrap();
    assert!(obs0.circulation_kinetic_energy_j < 1e-22, "initial state must be pure Helmholtz");

    // Compare against the truncated 1-mode lumped Helmholtz model that discards
    // the zero-frequency circulation state (effective parallel L_par and weighted R_eff).
    let r_eff = (l_par / l0).powi(2) * vent_wide.bore_resistance_pa_s_m3
        + (l_par / l1).powi(2) * vent_narrow.bore_resistance_pa_s_m3;
    let dt = 1.0 / f64::from(rate_hz);
    let c_ac = volume_m3 / (gas.density * gas.sound_speed * gas.sound_speed);
    // Exact 1-DOF damped oscillator state (u_com, q_com) for discarded-circulation comparison.
    let alpha = 0.5 * r_eff / l_par;
    let omega0 = (1.0 / (c_ac * l_par)).sqrt();
    let omega_d = (omega0 * omega0 - alpha * alpha).sqrt();

    let mut peak_circ_ke = 0.0_f64;
    let mut max_flow_divergence = 0.0_f64;
    let mut cum_diss = 0.0;
    for step in 1..=800 {
        let frame = full.step(&[], &[0.0, 0.0], &gate).unwrap();
        cum_diss += frame.total_dissipation_j();
        assert!(frame.energy_residual_j.abs() <= frame.energy_tolerance_j);
        let obs = full.observe().unwrap();
        // Exact L-orthogonal Pythagorean split holds at every step for non-identical vents.
        assert!(
            (obs.opening_kinetic_energy_j
                - (obs.common_kinetic_energy_j + obs.circulation_kinetic_energy_j))
                .abs()
                < 1e-16
        );
        peak_circ_ke = peak_circ_ke.max(obs.circulation_kinetic_energy_j);
        let t = step as f64 * dt;
        let q_truncated = q_tot * (-alpha * t).exp()
            * ((omega_d * t).cos() - (alpha / omega_d) * (omega_d * t).sin());
        max_flow_divergence = max_flow_divergence.max((obs.common_flow_m3_s - q_truncated).abs());
    }
    let obs_end = full.observe().unwrap();
    let e_init = obs0.opening_kinetic_energy_j;
    assert!(
        (obs_end.compression_energy_j + obs_end.opening_kinetic_energy_j + cum_diss - e_init).abs()
            < 1e-13
    );
    assert!(
        peak_circ_ke > 1e-6 * e_init,
        "non-identical vent viscosity must excite circulation kinetic energy: {peak_circ_ke}"
    );
    assert!(
        max_flow_divergence > 1e-6 * q_tot,
        "full closure must diverge measurably from discarded-zero-eigenvector truncation"
    );
}

#[test]
fn bf6bq_824hz_counterflow_wave_exchanges_wall_kinetic_energy_and_dissipates_in_bores() {
    // Reproduces the bf6bq 824 Hz cross-cavity dipole mechanism:
    // - Two identical f-hole openings on one chamber
    // - An 824 Hz antisymmetric interior standing mode with opposite traces [+1, -1]
    // - A flexible shell with TWO modes:
    //     mode 0: breathing wall mode (net volume projection A_0 > 0, zero dipole coupling)
    //     mode 1: rocking wall mode (ZERO net volume projection A_1 == 0, nonzero 824 Hz dipole coupling)
    // Driving ONLY the rocking wall mode produces zero uniform compression, drives
    // the two openings strictly oppositely, exchanges wall kinetic energy with the
    // counterflow air, and dissipates through physical bore viscosity.
    let gate = CancelGate::new_clock_free();
    let gas = dry_air();
    let volume_m3 = 0.025; // cello-scale air chamber (25 L)
    let rate_hz = 48_000_u32;
    let omega_824 = 2.0 * core::f64::consts::PI * 824.0;

    let f_hole = ChamberOpening::circular_bessel(
        0.018,
        0.0045,
        EndInertiaOwner::Compact(NeckEnd::Flanged),
        EndInertiaOwner::Compact(NeckEnd::Flanged),
        &gas,
        omega_824,
    )
    .unwrap();

    // Two shell wall modes: mode 0 breathing @ 190 Hz, mode 1 rocking @ 810 Hz.
    let mut wall_model = ModalAcousticTimeModel::try_new(
        rate_hz,
        vec![
            ModalAcousticMode {
                angular_frequency_rad_s: 2.0 * core::f64::consts::PI * 190.0,
                damping_ratio: 0.01,
                pressure_per_modal_velocity: C64::ZERO,
            },
            ModalAcousticMode {
                angular_frequency_rad_s: 2.0 * core::f64::consts::PI * 810.0,
                damping_ratio: 0.005,
                pressure_per_modal_velocity: C64::ZERO,
            },
        ],
        ModalAcousticTimeBudget::audible_reference(),
    )
    .unwrap();
    // Seed initial kinetic energy strictly in the rocking wall mode (mode 1).
    wall_model
        .restore_states(&[
            ModalAcousticState::default(),
            ModalAcousticState {
                displacement_m_sqrt_kg: 0.0,
                velocity_m_sqrt_kg_per_s: 0.25,
            },
        ])
        .unwrap();
    let wall = CavitySurface {
        model: wall_model,
        // Mode 0 breathes (0.04 m^2/sqrt(kg)); mode 1 rocks with ZERO net volume!
        outward_volume_shapes: vec![0.04, 0.0],
    };
    let wave_824 = ChamberStandingMode {
        angular_frequency_rad_s: omega_824,
        damping_ratio: 0.008,
        opening_traces: vec![1.0, -1.0],
        surface_projections: vec![0.0, 0.035],
    };

    let mut shell = MultiOpeningCavity::new(
        volume_m3,
        gas,
        vec![f_hole, f_hole],
        None,
        vec![wall],
        vec![wave_824],
        rate_hz,
        &[0.0, 0.0],
        ModalAcousticTimeBudget::audible_reference(),
        coupling_config(),
        &gate,
    )
    .unwrap();

    let e_initial = shell.network().total_energy_j().unwrap();
    let mut peak_counterflow = 0.0_f64;
    let mut peak_circ_ke = 0.0_f64;
    let mut cum_diss = 0.0;
    for _ in 0..480 {
        let frame = shell.step(&[0.0, 0.0], &[0.0, 0.0], &gate).unwrap();
        cum_diss += frame.total_dissipation_j();
        assert!(frame.energy_residual_j.abs() <= frame.energy_tolerance_j);
        let obs = shell.observe().unwrap();
        // Pure antisymmetric excitation: ZERO uniform chamber compression, STRICTLY opposite openings!
        assert!(obs.common_flow_m3_s.abs() < 1e-15);
        assert!(obs.uniform_pressure_increment_pa.abs() < 1e-12);
        assert!(obs.compression_energy_j < 1e-22);
        assert!((obs.opening_flows_m3_s[0] + obs.opening_flows_m3_s[1]).abs() < 1e-15);
        peak_counterflow = peak_counterflow.max(obs.opening_flows_m3_s[0].abs());
        peak_circ_ke = peak_circ_ke.max(obs.circulation_kinetic_energy_j);
    }
    let e_final = shell.network().total_energy_j().unwrap();
    assert!(peak_counterflow > 1e-4, "824 Hz wave must drive substantial opposite opening flow");
    assert!(peak_circ_ke > 1e-6, "wall kinetic energy must transfer into counterflow air");
    assert!(cum_diss > 1e-6, "counterflow + 824 Hz wave must dissipate energy");
    assert!((e_final + cum_diss - e_initial).abs() < 1e-11);
}

#[test]
fn compose_fs_feec_interior_and_fs_bem_baffled_symmetric_tank_reciprocity_and_power_closure() {
    // Symmetric 3D FE tank [0.24, 0.12, 0.12] m with TWO identical openings on
    // opposite faces x = 0 and x = 0.24 m, composed with fs-bem baffled piston
    // impedance and physical Bessel bore resistance.
    let gas = dry_air();
    let dims = [0.24, 0.12, 0.12];
    let (complex, mut pts) = kuhn_cube(2);
    scaled_box_pts(dims, &mut pts);
    let fe = HelmholtzFe::new(
        &complex,
        &pts,
        1,
        FeMedium {
            density_kg_m3: gas.density,
            sound_speed_m_s: gas.sound_speed,
        },
    )
    .unwrap();
    let left_faces = face_patch(&fe, 0, 0.0);
    let right_faces = face_patch(&fe, 0, dims[0]);
    let ports = vec![
        BoundaryMode::uniform(&left_faces),
        BoundaryMode::uniform(&right_faces),
    ];
    let interior = InteriorMultiport::new_full(&fe, &ports, 256, &|| false).unwrap();
    let areas = interior.port_areas_m2();
    assert!((areas[0] - areas[1]).abs() < 1e-14);
    let eq_radius = (areas[0] / core::f64::consts::PI).sqrt();

    let freq_hz = 120.0;
    let omega = 2.0 * core::f64::consts::PI * freq_hz;
    let k = omega / gas.sound_speed;
    let pistons = [
        BaffledPiston {
            center_m: [-0.12, 0.0],
            radius_m: eq_radius,
        },
        BaffledPiston {
            center_m: [0.12, 0.0],
            radius_m: eq_radius,
        },
    ];
    let bem_mech = baffled_piston_array_impedance(
        &pistons,
        k,
        BemMedium {
            density: gas.density,
            sound_speed: gas.sound_speed,
        },
    )
    .unwrap();

    // Non-double-counted openings: inner owned by fs-feec, outer owned by fs-bem!
    let bore_open = ChamberOpening::circular_bessel(
        eq_radius,
        0.015,
        EndInertiaOwner::SolvedInterior,
        EndInertiaOwner::SolvedExterior,
        &gas,
        omega,
    )
    .unwrap();

    // Double-counting guard: Compact inner OR outer MUST refuse when composing with solved fields!
    let bad_inner = ChamberOpening {
        inner_end: EndInertiaOwner::Compact(NeckEnd::Flanged),
        ..bore_open
    };
    let bad_outer = ChamberOpening {
        outer_end: EndInertiaOwner::Compact(NeckEnd::Flanged),
        ..bore_open
    };
    assert!(
        compose_interior_baffled_impedance(&interior, &bem_mech, freq_hz, &[bad_inner, bore_open], &gas, 1e-6, &|| false)
            .is_err()
    );
    assert!(
        compose_interior_baffled_impedance(&interior, &bem_mech, freq_hz, &[bore_open, bad_outer], &gas, 1e-6, &|| false)
            .is_err()
    );

    let row = compose_interior_baffled_impedance(
        &interior,
        &bem_mech,
        freq_hz,
        &[bore_open, bore_open],
        &gas,
        1e-6,
        &|| false,
    )
    .unwrap();
    assert!(row.reciprocity_defect < 1e-10);
    // Symmetric tank decouples common (0) and difference (1) coordinates!
    let z_cc = row.z_common_difference_pa_s_m3[0];
    let z_cd = row.z_common_difference_pa_s_m3[1];
    let z_dd = row.z_common_difference_pa_s_m3[3];
    assert!(
        z_cd.re.hypot(z_cd.im) < 1e-9 * z_cc.re.hypot(z_cc.im),
        "symmetric tank must decouple common and difference coordinates: {z_cd:?}"
    );
    // Under exp(-i omega t): common mode is compliance-dominated (+Im) at 120 Hz,
    // while difference (counterflow) mode has ZERO uniform compression and is mass-dominated (-Im)!
    assert!(z_cc.im > 0.0, "common mode must be stiffness-dominated below Helmholtz: {z_cc:?}");
    assert!(z_dd.im < 0.0, "difference mode must be inertia-dominated with zero net compression: {z_dd:?}");

    // Verify exact reciprocal power closure for BOTH equal-flow and opposite-flow excitations!
    for flows in [
        [C64::new(1.0e-4, 0.0), C64::new(1.0e-4, 0.0)],
        [C64::new(1.0e-4, 0.0), C64::new(-1.0e-4, 0.0)],
    ] {
        let audit = row.power_audit(&flows).unwrap();
        assert!(audit.bore_power_w > 0.0 && audit.exterior_power_w > 0.0);
        assert!(
            audit.closure_residual_w.abs() < 1e-14 * audit.input_power_w.abs().max(1.0),
            "power closure failed: {audit:?}"
        );
    }
}

#[test]
fn compare_non_identical_vents_and_held_out_3d_shell_with_fs_feec_and_fs_bem() {
    // Held-out 3D closed asymmetric shell [0.30, 0.16, 0.10] m with TWO
    // NON-IDENTICAL openings: opening 0 is the full x = 0 end patch (area = 0.016 m^2),
    // opening 1 is a single half-quad on the x = 0.30 face (area = 0.004 m^2, 4x smaller!),
    // with distinct bore depths. Composes full 3D fs-feec InteriorMultiport and
    // full 3D closed-shell fs-bem ApertureImpedance (Collocation route).
    let gate = CancelGate::new_clock_free();
    let gas = dry_air();
    let dims = [0.24, 0.14, 0.09];
    let (complex, mut pts) = kuhn_cube(3);
    scaled_box_pts(dims, &mut pts);
    let fe = HelmholtzFe::new(
        &complex,
        &pts,
        1,
        FeMedium {
            density_kg_m3: gas.density,
            sound_speed_m_s: gas.sound_speed,
        },
    )
    .unwrap();
    let full_left = face_patch(&fe, 0, 0.0);
    // Select strictly 2 adjacent triangles on x = 0.30 (quarter of the face area -> non-identical vent!).
    let all_right = face_patch(&fe, 0, dims[0]);
    let small_right: Vec<[u32; 3]> = all_right
        .iter()
        .copied()
        .filter(|face| {
            let cy: f64 = face.iter().map(|&v| fe.positions()[v as usize][1]).sum::<f64>() / 3.0;
            let cz: f64 = face.iter().map(|&v| fe.positions()[v as usize][2]).sum::<f64>() / 3.0;
            cy < 0.5 * dims[1] && cz < 0.5 * dims[2]
        })
        .collect();
    assert!(!small_right.is_empty() && small_right.len() < full_left.len());

    let ports = vec![
        BoundaryMode::uniform(&full_left),
        BoundaryMode::uniform(&small_right),
    ];
    let interior = InteriorMultiport::new_full(&fe, &ports, 256, &|| false).unwrap();
    let fe_areas = interior.port_areas_m2();
    assert!(fe_areas[0] > 2.0 * fe_areas[1], "held-out shell openings must be non-identical");

    // Build matching closed exterior BEM SpherePanels from the exact same shell faces.
    let (surface, all_faces) = closed_surface_from_fe(&fe);
    let make_aperture = |patch_faces: &[[u32; 3]], ref_pt: [f64; 3], normal: [f64; 3]| {
        let mut shape = vec![0.0; all_faces.len()];
        for (p_idx, f) in all_faces.iter().enumerate() {
            if patch_faces.contains(f) {
                shape[p_idx] = 1.0;
            }
        }
        Aperture {
            shape,
            reference_point: ref_pt,
            normal,
        }
    };
    let apertures = [
        make_aperture(&full_left, [0.0, 0.5 * dims[1], 0.5 * dims[2]], [-1.0, 0.0, 0.0]),
        make_aperture(&small_right, [dims[0], 0.25 * dims[1], 0.25 * dims[2]], [1.0, 0.0, 0.0]),
    ];

    let freq_low = 140.0;
    let freq_cross = 420.0; // resolved (>= 6 panels/wavelength) approaching the cross-shell wave
    let omegas = [
        2.0 * core::f64::consts::PI * freq_low,
        2.0 * core::f64::consts::PI * freq_cross,
    ];
    let bem = aperture_impedance(
        &surface,
        &apertures,
        &omegas,
        BemMedium {
            density: gas.density,
            sound_speed: gas.sound_speed,
        },
        &ApertureRoute::Collocation { iterative: None },
        &gate,
    )
    .unwrap();

    for (row_idx, &omega) in omegas.iter().enumerate() {
        let open_big = ChamberOpening::circular_bessel(
            (fe_areas[0] / core::f64::consts::PI).sqrt(),
            0.012,
            EndInertiaOwner::SolvedInterior,
            EndInertiaOwner::SolvedExterior,
            &gas,
            omega,
        )
        .unwrap();
        let open_small = ChamberOpening::circular_bessel(
            (fe_areas[1] / core::f64::consts::PI).sqrt(),
            0.028,
            EndInertiaOwner::SolvedInterior,
            EndInertiaOwner::SolvedExterior,
            &gas,
            omega,
        )
        .unwrap();

        let composed = compose_interior_exterior_impedance(
            &interior,
            &bem,
            row_idx,
            &[open_big, open_small],
            &gas,
            1e-6,
            &|| false,
        )
        .unwrap();
        // Non-identical openings on the held-out shell MUST couple common and difference modes!
        let z_cd = composed.z_common_difference_pa_s_m3[1];
        let z_cc = composed.z_common_difference_pa_s_m3[0];
        assert!(
            z_cd.re.hypot(z_cd.im) > 0.05 * z_cc.re.hypot(z_cc.im),
            "row {row_idx}: non-identical shell openings must produce strong common/difference coupling"
        );
        // Solve opposite pressure drive [+1, -1] Pa and verify exact power closure!
        let flows = composed
            .solve_flows(&[C64::new(1.0, 0.0), C64::new(-1.0, 0.0)], &|| false)
            .unwrap();
        assert!(flows[0].re.hypot(flows[0].im) > 0.0 && flows[1].re.hypot(flows[1].im) > 0.0);
        let audit = composed.power_audit(&flows).unwrap();
        assert!(audit.bore_power_w > 0.0 && audit.exterior_power_w > 0.0);
        assert!(
            audit.closure_residual_w.abs() < 1e-13 * audit.input_power_w.abs().max(1.0),
            "held-out shell power closure failed: {audit:?}"
        );
    }

    // Negative residual inertance must be refused (zero silent negative mass).
    let bad_residual = ChamberOpening {
        area_m2: fe_areas[0],
        bore_length_m: 0.012,
        inner_end: EndInertiaOwner::Residual {
            total_inertance_kg_m4: 5.0,
            resolved_inertance_kg_m4: 6.0,
        },
        outer_end: EndInertiaOwner::SolvedExterior,
        bore_resistance_pa_s_m3: 100.0,
    };
    assert!(bad_residual.local_inertance_kg_m4(&gas).is_err());
}

#[test]
fn three_openings_and_attached_exterior_radiation_preserve_counterflow_closure() {
    let gate = CancelGate::new_clock_free();
    let gas = dry_air();
    let rate_hz = 24_000_u32;
    let basis = common_difference_basis(3).unwrap();
    // Verify exact orthonormality T^T T = I_3.
    for a in 0..3 {
        for b in 0..3 {
            let dot: f64 = (0..3).map(|r| basis[r * 3 + a] * basis[r * 3 + b]).sum();
            let expected = if a == b { 1.0 } else { 0.0 };
            assert!((dot - expected).abs() < 1e-15);
        }
    }

    let op = ChamberOpening::circular_loss(
        0.010,
        0.018,
        EndInertiaOwner::Compact(NeckEnd::Flanged),
        EndInertiaOwner::SolvedExterior,
        500.0,
    )
    .unwrap();
    let mut mutual = vec![0.0; 9];
    // Symmetric positive mutual inertance between opening 0 and 1.
    mutual[1] = 8.0;
    mutual[3] = 8.0;

    // Pure counterflow across 3 openings: Q = [+1, -1, 0] * 1e-4 -> zero net volume flux!
    let q0 = [1.0e-4, -1.0e-4, 0.0];
    let chamber = MultiOpeningCavity::new(
        0.006,
        gas,
        vec![op, op, op],
        Some(&mutual),
        vec![],
        vec![],
        rate_hz,
        &q0,
        ModalAcousticTimeBudget::audible_reference(),
        coupling_config(),
        &gate,
    )
    .unwrap();

    // Attach a passive 3-port exterior radiation pole carrying both common & dipole coupling.
    let rad = RadiationModel {
        ports: 3,
        poles: vec![
            RadiationPole {
                omega: 1800.0,
                zeta: 0.35,
                coupling: vec![12.0, 12.0, 12.0],
            },
            RadiationPole {
                omega: 3200.0,
                zeta: 0.40,
                coupling: vec![8.0, -8.0, 0.0],
            },
        ],
    };
    let mut loaded = chamber
        .attach_exterior_radiation(&rad, &[], 8, &gate)
        .unwrap();

    // Verify refusal if an opening uses Compact outer end alongside attached exterior radiation.
    let compact_op = ChamberOpening {
        outer_end: EndInertiaOwner::Compact(NeckEnd::Flanged),
        ..op
    };
    let bad_chamber = MultiOpeningCavity::new(
        0.006,
        gas,
        vec![compact_op, op, op],
        None,
        vec![],
        vec![],
        rate_hz,
        &q0,
        ModalAcousticTimeBudget::audible_reference(),
        coupling_config(),
        &gate,
    )
    .unwrap();
    assert!(bad_chamber.attach_exterior_radiation(&rad, &[], 8, &gate).is_err());

    let e0 = loaded.network().total_energy_j().unwrap();
    let mut diss = 0.0;
    for _ in 0..200 {
        let frame = loaded.step(&[], &[0.0, 0.0, 0.0], &gate).unwrap();
        diss += frame.total_dissipation_j();
        assert!(frame.energy_residual_j.abs() <= frame.energy_tolerance_j);
        let obs = loaded.observe().unwrap();
        assert!(obs.compression_energy_j < 1e-22);
        assert!((obs.opening_kinetic_energy_j - (obs.common_kinetic_energy_j + obs.circulation_kinetic_energy_j)).abs() < 1e-16);
    }
    let e_end = loaded.network().total_energy_j().unwrap();
    assert!(diss > 0.0 && e_end < e0);
    assert!((e_end + diss - e0).abs() < 1e-12);
}
