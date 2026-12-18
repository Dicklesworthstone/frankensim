//! Gauntlet G0–G5 verification battery for `fs-acoustics`
//! (bead `frankensim-ext-acoustics-core-0ja4`):
//! - G0/G1 semantic logarithmic QoIs (SPL/SWL, IEC 61672 A/C/Z, Peak/RMS,
//!   transpose reciprocity vs Hermitian energy adjoint);
//! - G1 1-D duct networks (expansion-chamber muffler exact TL oracle including
//!   half-wave `kL = pi` passband, side-branch Helmholtz resonator notch,
//!   plane-wave reflection);
//! - G1 interior Helmholtz P1 FEM (O(h^2) plane-wave convergence + power balance)
//!   and time-domain symplectic cavity (1e-13 energy & dissipation closure);
//! - G1 power-reciprocal structural–acoustic coupling in both frequency and
//!   time domains;
//! - G1/G2 exterior radiation lane (pulsating sphere, baffled circular piston,
//!   and Burton–Miller resonance robustness vs plain CBIE at `ka = pi`);
//! - G4/G5 uniform convected Helmholtz, identity-preserving NVH source ladder,
//!   hostile refusals, cooperative cancellation, and bitwise determinism.

use core::f64::consts::PI;

use fs_acoustics::coupling::{
    CoupledOscillatorCavityTd, ModalStructureSpec, solve_coupled_harmonic_cavity,
};
use fs_acoustics::duct::{
    DuctElement, DuctNetwork, VolumeVelocitySource, compute_two_port_transmission_loss_db,
    plane_wave_reflection,
};
use fs_acoustics::exterior::{
    baffled_piston_analytic, icosphere_surface, pulsating_sphere_analytic, solve_exterior_bem,
};
use fs_acoustics::interior::{
    AcousticCavity1dTd, InteriorBoundaryBc, TimeDomainWallBc, solve_helmholtz_1d,
};
use fs_acoustics::qoi::{
    AcousticReference, BandwidthKind, FrequencyWeighting, ObservationGeometry, PhasorConvention,
    SoundPowerLevel, SoundPressureLevel, audit_reciprocity_vs_hermitian,
    combine_incoherent_levels_db, sesquilinear_power,
};
use fs_acoustics::sources::{
    MeanFlowRegime, NvhSourceMechanism, NvhSourceRecord, convected_duct_propagation,
};
use fs_acoustics::{AcousticError, AcousticMedium, MAX_DUCT_NODES};
use fs_bem::helmholtz::Formulation;
use fs_exec::CancelGate;
use fs_math::c64::C64;
use fs_math::det;

#[test]
fn g0_g1_semantic_qois_iec61672_and_phasor_conventions() {
    // 1 Pa RMS in air => 93.9794 dB re 20 uPa; 1 Pa Peak => 0.7071 Pa RMS => 90.9691 dB (-3.0103 dB).
    let spl_rms = SoundPressureLevel::from_phasor(
        C64::ONE,
        1000.0,
        AcousticReference::AirSoundPressure,
        FrequencyWeighting::A,
        BandwidthKind::Narrowband { df_hz: 1.0 },
        ObservationGeometry::FreeField {
            radius_m: 1.0,
            directivity_q: 1.0,
        },
        PhasorConvention::RmsExpMinusIwt,
    )
    .expect("RMS SPL");
    let spl_peak = SoundPressureLevel::from_phasor(
        C64::ONE,
        1000.0,
        AcousticReference::AirSoundPressure,
        FrequencyWeighting::A,
        BandwidthKind::Narrowband { df_hz: 1.0 },
        ObservationGeometry::FreeField {
            radius_m: 1.0,
            directivity_q: 1.0,
        },
        PhasorConvention::PeakExpMinusIwt,
    )
    .expect("Peak SPL");

    assert!((spl_rms.spl_db - 93.979_400_086_72).abs() < 1.0e-6);
    assert!((spl_rms.weighted_spl_db - spl_rms.spl_db).abs() < 1.0e-12); // A-weight is 0 dB at 1 kHz
    assert!(((spl_rms.spl_db - spl_peak.spl_db) - 3.010_299_956_6).abs() < 1.0e-6);

    // IEC 61672-1 A-weighting reference points: 100 Hz ≈ -19.1 dB, 2 kHz ≈ +1.2 dB, 10 kHz ≈ -2.5 dB.
    let a_100 = FrequencyWeighting::A.offset_db(100.0).unwrap();
    let a_2k = FrequencyWeighting::A.offset_db(2000.0).unwrap();
    let a_10k = FrequencyWeighting::A.offset_db(10_000.0).unwrap();
    let c_100 = FrequencyWeighting::C.offset_db(100.0).unwrap();
    assert!((a_100 - (-19.14)).abs() < 0.10, "A(100Hz) = {a_100}");
    assert!((a_2k - 1.20).abs() < 0.05, "A(2kHz) = {a_2k}");
    assert!((a_10k - (-2.49)).abs() < 0.10, "A(10kHz) = {a_10k}");
    assert!((c_100 - (-0.30)).abs() < 0.10, "C(100Hz) = {c_100}");

    // Incoherent decibel sum: two equal 60 dB sources => 63.0103 dB.
    let sum_db = combine_incoherent_levels_db(&[60.0, 60.0]).unwrap();
    assert!((sum_db - 63.010_299_956_6).abs() < 1.0e-6);

    // Free-field 1/r^2 spreading: doubling distance drops SPL by 6.0206 dB.
    let swl = SoundPowerLevel::from_power_w(
        1.0e-3,
        1000.0,
        AcousticReference::SoundPower,
        FrequencyWeighting::Z,
        PhasorConvention::PeakExpMinusIwt,
    )
    .unwrap();
    assert!((swl.swl_db - 90.0).abs() < 1.0e-10);
    let z0 = AcousticMedium::air_20c().specific_impedance();
    let lp_1m = swl.free_field_spl(1.0, 1.0, z0).unwrap();
    let lp_2m = swl.free_field_spl(2.0, 1.0, z0).unwrap();
    assert!(((lp_1m - lp_2m) - 6.020_599_913_3).abs() < 1.0e-6);

    // Peak vs RMS sesquilinear power factor = 2x.
    let p_peak = sesquilinear_power(
        &[C64::new(10.0, 4.0)],
        &[C64::new(2.0, -1.0)],
        PhasorConvention::PeakExpMinusIwt,
    )
    .unwrap();
    let p_rms = sesquilinear_power(
        &[C64::new(10.0, 4.0)],
        &[C64::new(2.0, -1.0)],
        PhasorConvention::RmsExpMinusIwt,
    )
    .unwrap();
    assert!((p_rms.active_w - 2.0 * p_peak.active_w).abs() < 1.0e-12);

    // Contrast transpose reciprocity vs Hermitian energy adjoint on a lossy symmetric duct!
    // In a passive lossy reciprocal network (`Y = Y^T`, `Y != Y^H`), transpose reciprocity
    // holds (`p_a^T q_b == p_b^T q_a` to 1e-13), while the Hermitian inner product differs!
    let medium = AcousticMedium::air_20c();
    let gate = CancelGate::new();
    let elems = vec![
        DuctElement::StraightDuct {
            node_a: 0,
            node_b: 1,
            length_m: 0.45,
            area_m2: 0.005,
            attenuation_np_m: 0.35,
        },
        DuctElement::ShuntImpedance {
            node: 0,
            impedance: C64::new(50_000.0, -15_000.0),
        },
        DuctElement::ShuntImpedance {
            node: 1,
            impedance: C64::new(35_000.0, 12_000.0),
        },
    ];
    let q_a = vec![C64::new(1.0e-3, 0.2e-3), C64::ZERO];
    let q_b = vec![C64::ZERO, C64::new(0.4e-3, -0.7e-3)];
    let rep_a = DuctNetwork {
        num_nodes: 2,
        elements: elems.clone(),
        sources: vec![VolumeVelocitySource {
            node: 0,
            volume_velocity: q_a[0],
        }],
    }
    .solve(medium, 420.0, PhasorConvention::PeakExpMinusIwt, &gate)
    .unwrap();
    let rep_b = DuctNetwork {
        num_nodes: 2,
        elements: elems,
        sources: vec![VolumeVelocitySource {
            node: 1,
            volume_velocity: q_b[1],
        }],
    }
    .solve(medium, 420.0, PhasorConvention::PeakExpMinusIwt, &gate)
    .unwrap();
    let audit =
        audit_reciprocity_vs_hermitian(&rep_a.nodal_pressures, &q_a, &rep_b.nodal_pressures, &q_b)
            .unwrap();
    assert!(
        audit.transpose_reciprocity_defect < 1.0e-12,
        "lossy symmetric duct must satisfy transpose reciprocity: {:e}",
        audit.transpose_reciprocity_defect
    );
    assert!(
        audit.hermitian_asymmetry > 1.0e-2,
        "lossy complex-symmetric network must show nonzero Hermitian asymmetry (got {:e})",
        audit.hermitian_asymmetry
    );
}

#[test]
fn g1_duct_networks_expansion_muffler_and_helmholtz_resonator() {
    let medium = AcousticMedium::air_20c();
    let gate = CancelGate::new();

    // 1. Expansion-chamber muffler closed-form Transmission Loss oracle:
    //    TL = 10 log10(1 + 0.25 * (m - 1/m)^2 * sin^2(k * L))
    let s1 = 0.002_f64;
    let s2 = 0.018_f64;
    let m = s2 / s1; // 9.0
    let len = 0.50_f64;
    let muffler = vec![DuctElement::StraightDuct {
        node_a: 0,
        node_b: 1,
        length_m: len,
        area_m2: s2,
        attenuation_np_m: 0.0,
    }];

    // Test 5 frequencies including exact quarter-wave peak (kL = pi/2) and exact half-wave
    // passband (kL = pi, where naive transfer matrices divide by sin(pi) = 0!).
    let f_half = medium.sound_speed_m_s / (2.0 * len);
    for &freq in &[0.35 * f_half, 0.50 * f_half, 0.80 * f_half, f_half, 1.50 * f_half] {
        let (_omega, k) = medium.omega_and_k(freq).unwrap();
        let sin_kl = det::sin(k * len);
        let exact_tl = 10.0
            * (det::ln(1.0 + 0.25 * (m - 1.0 / m) * (m - 1.0 / m) * sin_kl * sin_kl)
                / core::f64::consts::LN_10);

        let (tl_db, _trans, rep) = compute_two_port_transmission_loss_db(
            &muffler,
            2,
            0,
            s1,
            1,
            s1,
            medium,
            freq,
            PhasorConvention::PeakExpMinusIwt,
            &gate,
        )
        .expect("expansion chamber TL");
        assert!(
            (tl_db - exact_tl).abs() < 1.0e-9,
            "muffler TL mismatch at f={freq:.2} Hz: got {tl_db:.8} dB, exact {exact_tl:.8} dB"
        );
        // Active power conservation across the lossless chamber + matched terminations:
        let power_err = (rep.injected_power_w - rep.dissipated_shunt_and_series_power_w).abs()
            / rep.injected_power_w.abs().max(1.0e-30);
        assert!(
            power_err < 1.0e-12,
            "duct active power balance defect {:e} at f={freq:.2} Hz",
            power_err
        );
    }

    // 2. Side-branch Helmholtz resonator notch at exact f_0 = (c / 2pi) * sqrt(S_n / (V * L_eff)).
    let s_duct = 0.0025_f64;
    let s_neck = 2.0e-4_f64;
    let l_eff = 0.05_f64;
    let vol = 5.0e-4_f64;
    let f0 = (medium.sound_speed_m_s / (2.0 * PI)) * det::sqrt(s_neck / (vol * l_eff));
    let hr_elems = vec![DuctElement::SideBranchHelmholtz {
        node: 0,
        neck_area_m2: s_neck,
        neck_eff_length_m: l_eff,
        cavity_volume_m3: vol,
        neck_resistance: 250.0,
    }];
    let (tl_res, _, _) = compute_two_port_transmission_loss_db(
        &hr_elems,
        1,
        0,
        s_duct,
        0,
        s_duct,
        medium,
        f0,
        PhasorConvention::PeakExpMinusIwt,
        &gate,
    )
    .unwrap();
    let (tl_off, _, _) = compute_two_port_transmission_loss_db(
        &hr_elems,
        1,
        0,
        s_duct,
        0,
        s_duct,
        medium,
        2.0 * f0,
        PhasorConvention::PeakExpMinusIwt,
        &gate,
    )
    .unwrap();
    assert!(
        tl_res > tl_off + 20.0 && tl_res > 30.0,
        "Helmholtz resonator must produce deep notch at f0={f0:.1} Hz: TL(f0)={tl_res:.2} dB vs TL(2f0)={tl_off:.2} dB"
    );

    // 3. Plane-wave reflection oracles.
    let z0 = medium.specific_impedance();
    let (r_match, a_match) = plane_wave_reflection(C64::from_re(z0), medium).unwrap();
    assert!(r_match.abs() < 1.0e-15 && (a_match - 1.0).abs() < 1.0e-15);
    let (r_3z, a_3z) = plane_wave_reflection(C64::from_re(3.0 * z0), medium).unwrap();
    assert!((r_3z.re - 0.5).abs() < 1.0e-15 && (a_3z - 0.75).abs() < 1.0e-15);
}

#[test]
fn g1_interior_helmholtz_fem_and_symplectic_time_domain() {
    let medium = AcousticMedium::air_20c();
    let gate = CancelGate::new();
    let length = 1.0_f64;
    let area = 0.01_f64;
    let freq = 260.0_f64;
    let (_omega, k) = medium.omega_and_k(freq).unwrap();
    let u_src = C64::new(1.0e-3, 0.0);

    // Traveling plane wave p(x) = (rho c U_src / A) * exp(+i k x) on anechoic right end, rigid left end.
    let p_amp = medium.specific_impedance() * u_src.re / area;
    let mut errs = Vec::new();
    for &ne in &[20usize, 40, 80] {
        let rep = solve_helmholtz_1d(
            length,
            area,
            ne,
            medium,
            freq,
            InteriorBoundaryBc::Rigid,
            InteriorBoundaryBc::Anechoic,
            0,
            u_src,
            PhasorConvention::PeakExpMinusIwt,
            &gate,
        )
        .expect("Helmholtz FEM");
        assert!(
            rep.power_closure_defect < 1.0e-12,
            "interior Helmholtz active power defect {:e}",
            rep.power_closure_defect
        );
        let max_err = rep
            .x_m
            .iter()
            .zip(&rep.pressure)
            .map(|(&x, &p)| {
                let (s, c) = det::sin_cos(k * x);
                let exact = C64::new(p_amp * c, p_amp * s);
                (p - exact).abs() / p_amp
            })
            .fold(0.0_f64, f64::max);
        errs.push(max_err);
    }
    // Verify O(h^2) convergence (~4x reduction per 2x refinement).
    assert!(errs[0] / errs[1] > 3.7 && errs[1] / errs[2] > 3.8, "FEM convergence ratios failed: {errs:?}");
    assert!(errs[2] < 5.0e-3);

    // Verify e^{+i omega t} convention preserves identical active power and conjugates phase.
    let rep_minus_80 = solve_helmholtz_1d(
        length,
        area,
        80,
        medium,
        freq,
        InteriorBoundaryBc::Rigid,
        InteriorBoundaryBc::Anechoic,
        0,
        u_src,
        PhasorConvention::PeakExpMinusIwt,
        &gate,
    )
    .unwrap();
    let rep_plus = solve_helmholtz_1d(
        length,
        area,
        80,
        medium,
        freq,
        InteriorBoundaryBc::Rigid,
        InteriorBoundaryBc::Anechoic,
        0,
        u_src,
        PhasorConvention::PeakExpPlusIwt,
        &gate,
    )
    .unwrap();
    assert!(rep_plus.power_closure_defect < 1.0e-12);
    assert!(
        (rep_plus.power_injected_w - rep_minus_80.power_injected_w).abs()
            / rep_minus_80.power_injected_w.abs().max(1.0e-30)
            < 1.0e-12
    );
    let max_conj_diff = rep_plus
        .pressure
        .iter()
        .zip(&rep_minus_80.pressure)
        .map(|(pp, pm)| (*pp - pm.conj()).abs() / p_amp)
        .fold(0.0_f64, f64::max);
    assert!(max_conj_diff < 1.0e-12, "phase conjugation mismatch: {max_conj_diff:e}");
    assert!(
        (rep_plus.power_injected_w - 0.5 * p_amp * u_src.re).abs() / (0.5 * p_amp * u_src.re)
            < 1.0e-3,
        "injected power {} vs analytic {}",
        rep_plus.power_injected_w,
        0.5 * p_amp * u_src.re
    );

    // Time-domain rigid cavity: exact discrete energy conservation over 400 steps.
    let n_cells = 64usize;
    let mut cav_rigid = AcousticCavity1dTd::new(
        medium,
        length,
        area,
        n_cells,
        TimeDomainWallBc::Rigid,
        TimeDomainWallBc::Rigid,
    )
    .unwrap();
    for i in 0..n_cells {
        let x = (i as f64 + 0.5) * cav_rigid.dx_m;
        cav_rigid.pressure[i] = 100.0 * det::cos(PI * x / length);
    }
    let e0 = cav_rigid.acoustic_energy_j();
    let dt = 0.5 * cav_rigid.dx_m / medium.sound_speed_m_s;
    cav_rigid.advance(dt, 400, &gate).unwrap();
    let e1 = cav_rigid.acoustic_energy_j();
    assert!(
        (e1 - e0).abs() / e0 < 1.0e-12,
        "rigid time-domain cavity energy drift {:e}",
        (e1 - e0).abs() / e0
    );

    // Time-domain resistive (anechoic) wall: energy decays cleanly AND E_n + W_diss == E_0 to 1e-12.
    let mut cav_abs = AcousticCavity1dTd::new(
        medium,
        length,
        area,
        n_cells,
        TimeDomainWallBc::Rigid,
        TimeDomainWallBc::Resistive {
            specific_resistance: medium.specific_impedance(),
        },
    )
    .unwrap();
    for i in 0..n_cells {
        let x = (i as f64 + 0.5) * cav_abs.dx_m;
        cav_abs.pressure[i] = 100.0 * det::cos(PI * x / length);
    }
    let ea0 = cav_abs.acoustic_energy_j();
    cav_abs.advance(dt, 300, &gate).unwrap();
    let ea1 = cav_abs.acoustic_energy_j();
    assert!(ea1 < 0.05 * ea0, "anechoic termination must absorb >95% of wave energy");
    let closure = ((ea1 + cav_abs.cumulative_dissipated_j) - ea0).abs() / ea0;
    assert!(closure < 1.0e-12, "time-domain energy + dissipation closure defect {:e}", closure);
}

#[test]
fn g1_power_reciprocal_structural_acoustic_coupling_freq_and_time() {
    let medium = AcousticMedium::air_20c();
    let gate = CancelGate::new();

    // 1. Frequency-domain 2-mode structure coupled to 1-D cavity with complex impedance termination.
    let structure = ModalStructureSpec {
        modal_mass: vec![0.4, 0.15],
        modal_damping: vec![1.2, 0.6],
        modal_stiffness: vec![1.6e6, 2.4e6],
        coupling_area_m2: vec![0.015, -0.008],
    };
    let forces = [C64::new(5.0, 1.5), C64::new(-2.0, 3.0)];
    let z_term = C64::new(1.5 * medium.specific_impedance(), -0.4 * medium.specific_impedance());

    for &conv in &[PhasorConvention::PeakExpMinusIwt, PhasorConvention::RmsExpPlusIwt] {
        let rep = solve_coupled_harmonic_cavity(
            &structure,
            &forces,
            0.85,
            0.02,
            40,
            medium,
            350.0,
            InteriorBoundaryBc::SpecificImpedance(z_term),
            conv,
            &gate,
        )
        .expect("coupled harmonic solve");

        assert!(rep.power_external_w > 0.0);
        assert!(rep.power_acoustic_absorbed_w > 0.0);
        assert!(rep.power_struct_to_fluid_w > 0.0);
        assert!(
            rep.interface_power_closure_defect < 1.0e-13,
            "interface power reciprocity defect {:e} for {conv:?}",
            rep.interface_power_closure_defect
        );
        assert!(
            rep.global_power_balance_defect < 1.0e-12,
            "global power balance defect {:e} for {conv:?}",
            rep.global_power_balance_defect
        );
    }

    // 2. Time-domain lossless coupled piston + cavity: exact energy conservation & zero net interface work!
    let mut td_lossless = CoupledOscillatorCavityTd::new(
        medium,
        0.5,
        0.04,
        40,
        0.05,
        0.0,
        2.0e4,
        TimeDomainWallBc::Rigid,
    )
    .unwrap();
    td_lossless.piston_v_m_s = 0.25;
    let e0 = td_lossless.structural_energy_j() + td_lossless.acoustic_energy_j();
    let dt = 0.5 * td_lossless.dx_m / medium.sound_speed_m_s;
    td_lossless.advance(dt, 400, &gate).unwrap();
    let e_s = td_lossless.structural_energy_j();
    let e_a = td_lossless.acoustic_energy_j();
    assert!(e_a > 1.0e-3 * e0, "piston must genuinely radiate energy into cavity");
    assert!(
        (td_lossless.cumulative_work_s_to_f_j + td_lossless.cumulative_work_f_to_s_j).abs()
            < 1.0e-15
    );
    assert!(
        ((e_s + e_a) - e0).abs() / e0 < 1.0e-12,
        "lossless coupled time-domain energy drift {:e}",
        ((e_s + e_a) - e0).abs() / e0
    );

    // 3. Time-domain damped piston + anechoic resistive cavity: exact energy + dissipation ledger!
    let mut td_damped = CoupledOscillatorCavityTd::new(
        medium,
        0.5,
        0.04,
        40,
        0.05,
        2.0,
        2.0e4,
        TimeDomainWallBc::Resistive {
            specific_resistance: medium.specific_impedance(),
        },
    )
    .unwrap();
    td_damped.piston_v_m_s = 0.25;
    let ed0 = td_damped.structural_energy_j();
    td_damped.advance(dt, 400, &gate).unwrap();
    let ed_end = td_damped.structural_energy_j()
        + td_damped.acoustic_energy_j()
        + td_damped.cumulative_dissipated_j;
    assert!(td_damped.cumulative_dissipated_j > 0.1 * ed0);
    assert!(
        (ed_end - ed0).abs() / ed0 < 1.0e-12,
        "damped coupled time-domain energy closure defect {:e}",
        (ed_end - ed0).abs() / ed0
    );
}

#[test]
fn g1_g2_exterior_bem_pulsating_sphere_baffled_piston_and_burton_miller_resonance() {
    let medium = AcousticMedium::air_20c();
    let gate = CancelGate::new();
    let radius = 0.25_f64;
    let sphere = icosphere_surface(radius, 2).expect("320-panel icosphere");
    let v_uniform = vec![C64::ONE; sphere.centroids().len()];

    // 1. Off-resonance ka = 1.0: Burton-Miller matches exact pulsating sphere power & impedance.
    let f_ka1 = medium.sound_speed_m_s / (2.0 * PI * radius);
    let exact_1 = pulsating_sphere_analytic(
        radius,
        f_ka1,
        C64::ONE,
        medium,
        PhasorConvention::PeakExpMinusIwt,
    )
    .unwrap();
    let bm_1 = solve_exterior_bem(
        &sphere,
        f_ka1,
        medium,
        &v_uniform,
        Formulation::BurtonMiller,
        &gate,
    )
    .expect("BM ka=1");
    let rel_p1 = (bm_1.solution.radiated_power - exact_1.radiated_power_w).abs()
        / exact_1.radiated_power_w;
    assert!(
        rel_p1 < 0.08,
        "BM pulsating sphere ka=1 power error {:.2}% (BM={:.3}, exact={:.3})",
        100.0 * rel_p1,
        bm_1.solution.radiated_power,
        exact_1.radiated_power_w
    );
    assert!(bm_1.swl.is_some());

    // 2. Interior-resonance robustness at EXACT first Dirichlet resonance `ka = pi`:
    //    Plain CBIE suffers fictitious-resonance conditioning breakdown; Burton-Miller stays robust!
    let f_res = (PI * medium.sound_speed_m_s) / (2.0 * PI * radius);
    let exact_pi = pulsating_sphere_analytic(
        radius,
        f_res,
        C64::ONE,
        medium,
        PhasorConvention::PeakExpMinusIwt,
    )
    .unwrap();
    let bm_pi = solve_exterior_bem(
        &sphere,
        f_res,
        medium,
        &v_uniform,
        Formulation::BurtonMiller,
        &gate,
    )
    .expect("BM at ka=pi");
    let cbie_pi = solve_exterior_bem(
        &sphere,
        f_res,
        medium,
        &v_uniform,
        Formulation::PlainCbie,
        &gate,
    )
    .expect("PlainCbie at ka=pi");
    let bm_err_pi = (bm_pi.solution.radiated_power - exact_pi.radiated_power_w).abs()
        / exact_pi.radiated_power_w;
    assert!(
        bm_err_pi < 0.12,
        "Burton-Miller must stay accurate at interior resonance ka=pi (err={:.2}%)",
        100.0 * bm_err_pi
    );
    assert!(
        cbie_pi.solution.condition_lower_bound > 2.0 * bm_pi.solution.condition_lower_bound,
        "PlainCbie condition number ({:.2}) must degrade vs Burton-Miller ({:.2}) at ka=pi",
        cbie_pi.solution.condition_lower_bound,
        bm_pi.solution.condition_lower_bound
    );

    // 3. Baffled circular piston Bessel-Struve analytical limits:
    //    low ka => sigma ~ (ka)^2 / 2; high ka => sigma -> 1.0.
    let f_low = 0.1 * medium.sound_speed_m_s / (2.0 * PI * radius);
    let piston_low = baffled_piston_analytic(
        radius,
        f_low,
        C64::ONE,
        medium,
        PhasorConvention::PeakExpMinusIwt,
    )
    .unwrap();
    assert!((piston_low.radiation_efficiency - 0.5 * piston_low.ka * piston_low.ka).abs() < 5.0e-4);

    let f_high = 12.0 * medium.sound_speed_m_s / (2.0 * PI * radius);
    let piston_high = baffled_piston_analytic(
        radius,
        f_high,
        C64::ONE,
        medium,
        PhasorConvention::PeakExpMinusIwt,
    )
    .unwrap();
    assert!(
        (piston_high.radiation_efficiency - 1.0).abs() < 0.08,
        "baffled piston high-ka radiation efficiency should approach 1.0 (got {})",
        piston_high.radiation_efficiency
    );
}

#[test]
fn g4_g5_convected_flow_nvh_sources_refusals_cancellation_and_determinism() {
    let medium = AcousticMedium::air_20c();

    // 1. Convected Helmholtz Doppler split and reciprocity flag.
    let conv_m = convected_duct_propagation(
        1.0,
        medium,
        500.0,
        MeanFlowRegime::UniformSubsonic { mach_number: 0.2 },
        PhasorConvention::PeakExpMinusIwt,
    )
    .unwrap();
    let (_w, k) = medium.omega_and_k(500.0).unwrap();
    assert!((conv_m.k_downstream - k / 1.2).abs() < 1.0e-12);
    assert!((conv_m.k_upstream - k / 0.8).abs() < 1.0e-12);
    assert!(!conv_m.transpose_reciprocity_holds);

    let conv_0 = convected_duct_propagation(
        1.0,
        medium,
        500.0,
        MeanFlowRegime::UniformSubsonic { mach_number: 0.0 },
        PhasorConvention::PeakExpMinusIwt,
    )
    .unwrap();
    assert!(conv_0.transpose_reciprocity_holds);

    // 2. Escalation and stability refusals.
    assert!(matches!(
        convected_duct_propagation(
            1.0,
            medium,
            500.0,
            MeanFlowRegime::NonuniformVortical,
            PhasorConvention::PeakExpMinusIwt
        ),
        Err(AcousticError::EscalationRequired(_))
    ));
    assert!(matches!(
        convected_duct_propagation(
            1.0,
            medium,
            500.0,
            MeanFlowRegime::UniformSubsonic { mach_number: 1.05 },
            PhasorConvention::PeakExpMinusIwt
        ),
        Err(AcousticError::StabilityRefusal(_))
    ));
    assert!(matches!(
        plane_wave_reflection(C64::new(-10.0, 0.0), medium),
        Err(AcousticError::StabilityRefusal(_))
    ));

    // 3. Budget and cancellation refusals.
    let gate_ok = CancelGate::new();
    let too_big = DuctNetwork {
        num_nodes: MAX_DUCT_NODES + 1,
        elements: vec![],
        sources: vec![],
    };
    assert!(matches!(
        too_big.solve(medium, 100.0, PhasorConvention::PeakExpMinusIwt, &gate_ok),
        Err(AcousticError::BudgetExceeded(_))
    ));

    let gate_cancel = CancelGate::new();
    gate_cancel.request();
    assert_eq!(
        solve_helmholtz_1d(
            1.0,
            0.01,
            10,
            medium,
            200.0,
            InteriorBoundaryBc::Rigid,
            InteriorBoundaryBc::Anechoic,
            0,
            C64::ONE,
            PhasorConvention::PeakExpMinusIwt,
            &gate_cancel
        ),
        Err(AcousticError::Cancelled)
    );

    // CFL > 1 refused in time domain.
    let mut cav = AcousticCavity1dTd::new(
        medium,
        1.0,
        0.01,
        10,
        TimeDomainWallBc::Rigid,
        TimeDomainWallBc::Rigid,
    )
    .unwrap();
    assert!(matches!(
        cav.advance(2.0 * cav.dx_m / medium.sound_speed_m_s, 1, &gate_ok),
        Err(AcousticError::StabilityRefusal(_))
    ));

    // 4. Identity-preserving NVH source records & explicit propagator honesty flag.
    let em_src = NvhSourceRecord::new(
        "traction-motor-order-48",
        NvhSourceMechanism::RotatingEmOrder {
            shaft_rpm: 6000.0,
            order: 48.0,
            spatial_mode: 8,
        },
        PhasorConvention::PeakExpMinusIwt,
        0.25,
    )
    .unwrap();
    assert!((em_src.excitation_freq_hz - 4800.0).abs() < 1.0e-12);
    assert!(!em_src.source_validated_by_propagator_agreement);

    let fwh_src = NvhSourceRecord::new(
        "mirror-wake-fwh-01",
        NvhSourceMechanism::LighthillFwhSurface {
            surface_id: "cfd-mirror-permeable-v2".into(),
            quadrature_rule: "triangle-gauss-4x4".into(),
            propagation_model: "farassat-1a-subsonic".into(),
            source_model_discrepancy_note: "RANS/LES subgrid turbulence stress unvalidated".into(),
            freq_hz: 1250.0,
        },
        PhasorConvention::RmsExpMinusIwt,
        0.0,
    )
    .unwrap();
    assert!(!fwh_src.source_validated_by_propagator_agreement);

    // Missing FW-H discrepancy note must refuse.
    assert!(matches!(
        NvhSourceRecord::new(
            "bad-fwh",
            NvhSourceMechanism::LighthillFwhSurface {
                surface_id: "s1".into(),
                quadrature_rule: "q1".into(),
                propagation_model: "p1".into(),
                source_model_discrepancy_note: "   ".into(),
                freq_hz: 500.0,
            },
            PhasorConvention::PeakExpMinusIwt,
            0.0
        ),
        Err(AcousticError::InvalidInput(_))
    ));

    // 5. Strict bitwise determinism of BLAKE3 receipt across repeated runs.
    let r1 = solve_helmholtz_1d(
        1.0,
        0.01,
        32,
        medium,
        310.0,
        InteriorBoundaryBc::Rigid,
        InteriorBoundaryBc::Anechoic,
        0,
        C64::new(1.0e-3, -0.5e-3),
        PhasorConvention::PeakExpMinusIwt,
        &gate_ok,
    )
    .unwrap();
    let r2 = solve_helmholtz_1d(
        1.0,
        0.01,
        32,
        medium,
        310.0,
        InteriorBoundaryBc::Rigid,
        InteriorBoundaryBc::Anechoic,
        0,
        C64::new(1.0e-3, -0.5e-3),
        PhasorConvention::PeakExpMinusIwt,
        &gate_ok,
    )
    .unwrap();
    assert_eq!(r1.receipt_digest, r2.receipt_digest);
    assert_eq!(r1.pressure.len(), r2.pressure.len());
    for (a, b) in r1.pressure.iter().zip(&r2.pressure) {
        assert_eq!(a.re.to_bits(), b.re.to_bits());
        assert_eq!(a.im.to_bits(), b.im.to_bits());
    }
}
