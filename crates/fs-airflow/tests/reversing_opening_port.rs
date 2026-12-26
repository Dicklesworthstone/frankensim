//! Gauntlet G0-G5 verification for passive reversing flow separation at finite
//! openings (`frankensim-0vpnf`): sign reversal, single-counted end correction,
//! vanishing-amplitude BEM/linear limit, steady DG orifice limit, piston-cavity-vent
//! closure, bidirectional flexible-boundary coupling, refusals, and determinism.

use core::f64::consts::PI;

use fs_airflow::reversing_opening::{
    ControlVolumeSpec, EndCorrectionOwnership, FlexibleBoundarySpec, FlexibleBoundaryVentSystem,
    PistonCavityVentSystem, ReversingOpeningError, ReversingOpeningPort, ReversingOpeningSpec,
};

fn sharp_circular_vent_spec(
    radius_m: f64,
    neck_length_m: f64,
    end_correction: EndCorrectionOwnership,
    separation_enabled: bool,
) -> ReversingOpeningSpec {
    let area = PI * radius_m * radius_m;
    ReversingOpeningSpec {
        area_m2: area,
        hydraulic_diameter_m: 2.0 * radius_m,
        neck_length_m,
        edge_radius_ratio: 0.0,
        end_correction,
        fluid_density_kg_m3: 1.20,
        linear_viscous_resistance_pa_s_m3: 120.0,
        cd_outflow: 0.61,
        cd_inflow: 0.61,
        separation_formation_dh: 0.60,
        separation_enabled,
    }
}

/// G0: Sign-reversal odd symmetry (symmetric Cd), directional asymmetry
/// (asymmetric Cd), strict passivity, and single-counted end correction ownership.
#[test]
fn g0_sign_reversal_asymmetry_passivity_and_single_counted_end_correction() {
    let r = 0.015; // 15 mm radius circular vent
    let end_single = 0.85 * r; // Rayleigh flanged end correction

    // 1. Single-counted end correction ownership check.
    let spec_local = sharp_circular_vent_spec(
        r,
        0.005,
        EndCorrectionOwnership::LocalOnly {
            inner_end_length_m: end_single,
            outer_end_length_m: end_single,
        },
        true,
    );
    let spec_ext_inner = sharp_circular_vent_spec(
        r,
        0.005,
        EndCorrectionOwnership::ExternalInnerProvided {
            outer_end_length_m: end_single,
        },
        true,
    );
    let spec_ext_both = sharp_circular_vent_spec(
        r,
        0.005,
        EndCorrectionOwnership::ExternalBothProvided,
        true,
    );
    assert!(
        (spec_local.effective_inertance_length_m() - (0.005 + 2.0 * end_single)).abs() < 1.0e-15
    );
    assert!(
        (spec_ext_inner.effective_inertance_length_m() - (0.005 + end_single)).abs() < 1.0e-15
    );
    assert!((spec_ext_both.effective_inertance_length_m() - 0.005).abs() < 1.0e-15);
    assert!(spec_local.inertance_kg_m4() > spec_ext_inner.inertance_kg_m4());
    assert!(spec_ext_inner.inertance_kg_m4() > spec_ext_both.inertance_kg_m4());

    // 2. Exact odd sign-reversal symmetry when cd_outflow == cd_inflow.
    let mut port_pos = ReversingOpeningPort::new(spec_local).expect("pos port");
    let mut port_neg = ReversingOpeningPort::new(spec_local).expect("neg port");
    let dt = 2.0e-4;
    let mut max_res = 0.0_f64;
    for k in 0..80usize {
        let t = (k as f64 + 0.5) * dt;
        let dp = 65.0 * (2.0 * PI * 80.0 * t).sin();
        let rp = port_pos.step(dp, dt).expect("pos step");
        let rn = port_neg.step(-dp, dt).expect("neg step");

        assert!(
            (rp.end_flow_m3_s + rn.end_flow_m3_s).abs() <= 1.0e-15,
            "symmetric vent must invert flow exactly on sign reversal"
        );
        assert!(
            (rp.separation_dissipation_j - rn.separation_dissipation_j).abs() <= 1.0e-15,
            "symmetric vent must have identical separation dissipation under sign reversal"
        );
        assert!(rp.viscous_dissipation_j >= 0.0);
        assert!(rp.separation_dissipation_j >= 0.0);
        max_res = max_res
            .max(rp.energy_balance_residual_j.abs())
            .max(rn.energy_balance_residual_j.abs());
    }
    assert!(
        max_res < 1.0e-14,
        "standalone port First-Law residual must be machine epsilon, got {max_res:.3e} J"
    );

    // 3. Asymmetric beveled opening (cd_outflow = 0.82 > cd_inflow = 0.58):
    // steady outflow exceeds steady inflow at identical |Delta P| while staying strictly passive!
    let mut spec_asym = spec_local;
    spec_asym.cd_outflow = 0.82;
    spec_asym.cd_inflow = 0.58;
    let mut p_out = ReversingOpeningPort::new(spec_asym).expect("asym out");
    let mut p_in = ReversingOpeningPort::new(spec_asym).expect("asym in");
    for _ in 0..200 {
        let ro = p_out.step(40.0, 5.0e-4).expect("out");
        let ri = p_in.step(-40.0, 5.0e-4).expect("in");
        assert!(ro.separation_dissipation_j >= 0.0 && ri.separation_dissipation_j >= 0.0);
        assert!(ro.energy_balance_residual_j.abs() < 1.0e-13);
        assert!(ri.energy_balance_residual_j.abs() < 1.0e-13);
    }
    assert!(
        p_out.state().volume_flow_m3_s > p_in.state().volume_flow_m3_s.abs() * 1.25,
        "higher outflow Cd must yield larger steady flow than lower inflow Cd"
    );
}

/// G1: Verify BOTH asymptotic limits:
/// (a) Steady large-excursion limit matches exact Bernoulli/DG orifice law;
/// (b) Vanishing-amplitude limit matches exact linear aperture impedance and
///     Helmholtz resonance frequency with vanishing separation loss fraction.
#[test]
fn g1_steady_dg_orifice_limit_and_vanishing_amplitude_linear_limit() {
    let r = 0.014;
    let spec = sharp_circular_vent_spec(
        r,
        0.008,
        EndCorrectionOwnership::LocalOnly {
            inner_end_length_m: 0.85 * r,
            outer_end_length_m: 0.85 * r,
        },
        true,
    );

    // (a) Steady DG orifice limit under constant Delta P = 50 Pa.
    let dp_steady = 50.0;
    let mut port = ReversingOpeningPort::new(spec).expect("port");
    for _ in 0..800 {
        port.step(dp_steady, 5.0e-4).expect("steady step");
    }
    let q_ss = port.state().volume_flow_m3_s;
    let dp_from_orifice_law = spec.steady_orifice_pressure_drop_pa(q_ss);
    assert!(
        port.state().separation_fraction > 0.999999,
        "large sustained excursion must saturate separation fraction to 1"
    );
    assert!(
        (dp_from_orifice_law - dp_steady).abs() / dp_steady < 1.0e-8,
        "steady state must match exact Bernoulli/DG orifice law: {dp_from_orifice_law:.8} vs {dp_steady}"
    );

    // (b) Vanishing-amplitude limit: tiny harmonic pressure (stroke ~ 3e-6 D_h)
    // matches exact linear aperture impedance Z(omega) = R_visc + i*omega*M_port!
    let freq_hz = 120.0;
    let omega = 2.0 * PI * freq_hz;
    let z_lin = spec.linear_impedance_at_hz(freq_hz).expect("Z(omega)");
    let z_mag = (z_lin[0] * z_lin[0] + z_lin[1] * z_lin[1]).sqrt();
    let dp_tiny = 1.0e-3; // 1 mPa -> tiny acoustic amplitude
    // The port starts at rest. Lead the pressure by arg Z so the steady flow
    // also passes through zero at t = 0. Any other phase adds an offset that
    // decays only at R_visc / M_port = 1.9 1/s; a pure sine start still peaks
    // at 1.93 times the steady amplitude after four cycles.
    let lead = z_lin[1].atan2(z_lin[0]);
    let mut tiny_sep = ReversingOpeningPort::new(spec).expect("tiny sep");
    let mut tiny_lin = ReversingOpeningPort::new(ReversingOpeningSpec {
        separation_enabled: false,
        ..spec
    })
    .expect("tiny lin");

    let dt = 1.0 / (freq_hz * 120.0);
    let mut peak_q_sep = 0.0_f64;
    let mut max_diff_q = 0.0_f64;
    let mut total_d_visc = 0.0_f64;
    let mut total_d_sep = 0.0_f64;
    for k in 0..720usize {
        let t = (k as f64 + 0.5) * dt;
        let dp = dp_tiny * (omega * t + lead).sin();
        let rs = tiny_sep.step(dp, dt).expect("tiny sep step");
        let rl = tiny_lin.step(dp, dt).expect("tiny lin step");
        if k >= 480 {
            peak_q_sep = peak_q_sep.max(rs.end_flow_m3_s.abs());
            max_diff_q = max_diff_q.max((rs.end_flow_m3_s - rl.end_flow_m3_s).abs());
            total_d_visc += rs.viscous_dissipation_j;
            total_d_sep += rs.separation_dissipation_j;
        }
    }
    let expected_peak_q = dp_tiny / z_mag;
    assert!(
        (peak_q_sep - expected_peak_q).abs() / expected_peak_q < 5.0e-3,
        "vanishing-amplitude peak flow {peak_q_sep:.6e} must match linear |Delta P / Z(omega)| = {expected_peak_q:.6e}"
    );
    assert!(
        max_diff_q / peak_q_sep < 1.0e-5,
        "vanishing-amplitude separated port must match linear port to <1e-5: got {:.3e}",
        max_diff_q / peak_q_sep
    );
    assert!(
        total_d_sep < 1.0e-6 * total_d_visc,
        "separation dissipation must vanish relative to viscous loss at tiny amplitude"
    );
}

/// G1/G2: Piston + control volume + finite vent from a 0.02 D_h stroke to more
/// than one D_h verifies exact First-Law energy closure, Helmholtz
/// resonance recovery, and monotonic nonlinear separation damping!
#[test]
fn g1_piston_cavity_vent_energy_closure_and_amplitude_dependent_damping() {
    let cavity = ControlVolumeSpec {
        volume_m3: 0.008, // 8 liter resonator cavity
        fluid_density_kg_m3: 1.20,
        speed_of_sound_mps: 343.0,
    };
    let r = 0.016;
    let vent_sep = sharp_circular_vent_spec(
        r,
        0.012,
        EndCorrectionOwnership::LocalOnly {
            inner_end_length_m: 0.85 * r,
            outer_end_length_m: 0.85 * r,
        },
        true,
    );
    let vent_lin = ReversingOpeningSpec {
        separation_enabled: false,
        ..vent_sep
    };

    let sys_probe = PistonCavityVentSystem::new(cavity, vent_sep).expect("probe");
    let f_h = sys_probe.linear_helmholtz_frequency_hz();
    assert!(f_h > 50.0 && f_h < 300.0, "physical Helmholtz resonance: {f_h:.2} Hz");

    // Drive right at the linear Helmholtz resonance at 4 increasing piston amplitudes.
    let mut rms_ratio_sep_over_lin = Vec::new();
    let mut max_excursions_dh = Vec::new();
    let dt = 1.0 / (f_h * 80.0);
    let n_steps = 800usize; // 10 cycles

    for &q_amp in &[5.0e-6_f64, 5.0e-5, 5.0e-4, 4.0e-3] {
        let mut s_sep = PistonCavityVentSystem::new(cavity, vent_sep).expect("sep sys");
        let mut s_lin = PistonCavityVentSystem::new(cavity, vent_lin).expect("lin sys");
        let mut sum_p2_sep = 0.0;
        let mut sum_p2_lin = 0.0;
        let mut max_exc = 0.0_f64;
        let mut max_res = 0.0_f64;
        let mut total_sep_diss = 0.0_f64;

        for k in 0..n_steps {
            let t = (k as f64 + 0.5) * dt;
            let q_piston = q_amp * (2.0 * PI * f_h * t).sin();
            let rs = s_sep.step(q_piston, 0.0, dt).expect("sep step");
            let rl = s_lin.step(q_piston, 0.0, dt).expect("lin step");

            assert!(rs.viscous_dissipation_j >= 0.0 && rs.separation_dissipation_j >= 0.0);
            max_res = max_res
                .max(rs.energy_balance_residual_j.abs())
                .max(rl.energy_balance_residual_j.abs());
            max_exc = max_exc.max(rs.end_excursion_dh);
            total_sep_diss += rs.separation_dissipation_j;
            if k >= 400 {
                sum_p2_sep += rs.cavity_pressure_pa * rs.cavity_pressure_pa;
                sum_p2_lin += rl.cavity_pressure_pa * rl.cavity_pressure_pa;
            }
        }
        assert!(
            max_res < 1.0e-12,
            "piston-cavity-vent First-Law residual {max_res:.3e} J exceeded 1e-12 J"
        );
        assert!(total_sep_diss > 0.0);
        rms_ratio_sep_over_lin.push((sum_p2_sep / sum_p2_lin).sqrt());
        max_excursions_dh.push(max_exc);
    }

    // Nonlinear separation damps resonant cavity RMS pressure more strongly at larger excursions!
    // The gate grows as stroke^2 and the loss as gate * |Q|, so the first rung
    // (a tenth of the second) must sit within 1e-3 of the linear port.
    assert!(max_excursions_dh.is_sorted_by(|a, b| a < b));
    assert!(
        max_excursions_dh[0] < 0.05
            && rms_ratio_sep_over_lin[0] > 0.999
            && rms_ratio_sep_over_lin.is_sorted_by(|a, b| a > b)
            && rms_ratio_sep_over_lin[3] < rms_ratio_sep_over_lin[2] * 0.85,
        "RMS cavity pressure ratio (sep/lin) must stay ~1 at tiny amplitude and drop strongly at large excursion: {rms_ratio_sep_over_lin:?} (excursions_dh={max_excursions_dh:?})"
    );
}

/// G2: Bidirectional coupling between a flexible structural boundary, cavity,
/// and reversing separated-flow vent proves exact 3-way First-Law energy closure,
/// passive ringdown decay, and genuine bidirectional wall-amplitude damping!
#[test]
fn g2_bidirectional_flexible_boundary_coupling_work_closure_and_feedback() {
    let wall = FlexibleBoundarySpec {
        mass_kg: 0.08,
        stiffness_n_per_m: 18_000.0,
        damping_n_s_per_m: 0.4,
        coupling_area_m2: 0.035,
    };
    let cavity = ControlVolumeSpec {
        volume_m3: 0.010,
        fluid_density_kg_m3: 1.20,
        speed_of_sound_mps: 343.0,
    };
    let r = 0.014;
    let vent_sep = sharp_circular_vent_spec(
        r,
        0.008,
        EndCorrectionOwnership::LocalOnly {
            inner_end_length_m: 0.85 * r,
            outer_end_length_m: 0.85 * r,
        },
        true,
    );
    let vent_lin = ReversingOpeningSpec {
        separation_enabled: false,
        ..vent_sep
    };

    // 1. Passive unforced ringdown from initial wall deflection: total 3-way energy
    // decays monotonically and closes exact First Law to machine precision!
    let mut ring_sep = FlexibleBoundaryVentSystem::new(wall, cavity, vent_sep).expect("ring sep");
    let mut ring_lin = FlexibleBoundaryVentSystem::new(wall, cavity, vent_lin).expect("ring lin");
    ring_sep.set_wall_state(0.004, 0.0).expect("set wall");
    ring_lin.set_wall_state(0.004, 0.0).expect("set wall");

    let e0 = ring_sep.total_energy_j();
    let mut prev_e = e0;
    let mut max_ring_res = 0.0_f64;
    let mut sep_loss_total = 0.0_f64;
    let dt = 2.5e-4;
    for _ in 0..300 {
        let rs = ring_sep.step(0.0, 0.0, dt).expect("ring sep step");
        let _rl = ring_lin.step(0.0, 0.0, dt).expect("ring lin step");
        let e_now = ring_sep.total_energy_j();
        assert!(e_now <= prev_e + 1.0e-13, "unforced 3-way system must be passive");
        assert!(rs.wall_dissipation_j >= 0.0);
        assert!(rs.vent_viscous_dissipation_j >= 0.0);
        assert!(rs.vent_separation_dissipation_j >= 0.0);
        max_ring_res = max_ring_res.max(rs.energy_balance_residual_j.abs());
        sep_loss_total += rs.vent_separation_dissipation_j;
        prev_e = e_now;
    }
    assert!(
        max_ring_res < 1.0e-13,
        "3-way flexible-boundary ringdown First-Law residual too large: {max_ring_res:.3e} J"
    );
    assert!(sep_loss_total > 0.0);
    assert!(
        ring_sep.total_energy_j() < ring_lin.total_energy_j(),
        "bidirectional vent separation feedback must extract strictly more energy from the flexible wall+cavity than the unseparated linear vent"
    );

    // 2. Forced harmonic wall excitation: exact 3-way energy balance under nonzero external force.
    let mut forced = FlexibleBoundaryVentSystem::new(wall, cavity, vent_sep).expect("forced");
    let mut max_forced_res = 0.0_f64;
    let mut total_wall_work = 0.0_f64;
    for k in 0..240usize {
        let t = (k as f64 + 0.5) * dt;
        let f_ext = 25.0 * (2.0 * PI * 75.0 * t).sin();
        let r = forced.step(f_ext, 0.0, dt).expect("forced step");
        max_forced_res = max_forced_res.max(r.energy_balance_residual_j.abs());
        total_wall_work += r.wall_external_work_j;
    }
    assert!(max_forced_res < 1.0e-12);
    assert!(total_wall_work > 0.0);
}

/// G4 & G5: Hostile input refusals (no partial state mutation) and bitwise determinism.
#[test]
fn g4_g5_hostile_refusals_and_bitwise_determinism() {
    let mut bad = sharp_circular_vent_spec(
        0.015,
        0.005,
        EndCorrectionOwnership::ExternalBothProvided,
        true,
    );
    bad.neck_length_m = 0.0; // Zero neck + zero local end length => zero inertance -> refuse!
    assert!(matches!(
        ReversingOpeningPort::new(bad),
        Err(ReversingOpeningError::InvalidInput(_))
    ));

    let mut bad_cd = sharp_circular_vent_spec(
        0.015,
        0.005,
        EndCorrectionOwnership::ExternalBothProvided,
        true,
    );
    bad_cd.cd_inflow = 1.2;
    assert!(matches!(
        ReversingOpeningPort::new(bad_cd),
        Err(ReversingOpeningError::InvalidInput(_))
    ));

    let spec = sharp_circular_vent_spec(
        0.015,
        0.006,
        EndCorrectionOwnership::LocalOnly {
            inner_end_length_m: 0.01,
            outer_end_length_m: 0.01,
        },
        true,
    );
    let mut pa = ReversingOpeningPort::new(spec).expect("pa");
    let mut pb = ReversingOpeningPort::new(spec).expect("pb");
    for k in 0..25usize {
        let dp = 30.0 * ((k as f64) * 0.4).sin();
        let ra = pa.step(dp, 3.0e-4).expect("ra");
        let rb = pb.step(dp, 3.0e-4).expect("rb");
        assert_eq!(ra.end_flow_m3_s.to_bits(), rb.end_flow_m3_s.to_bits());
        assert_eq!(
            ra.separation_dissipation_j.to_bits(),
            rb.separation_dissipation_j.to_bits()
        );
        assert_eq!(
            ra.energy_balance_residual_j.to_bits(),
            rb.energy_balance_residual_j.to_bits()
        );
    }

    // Hostile step inputs leave port state bit-identical.
    let snap = pa.state();
    assert!(matches!(
        pa.step(10.0, 0.0),
        Err(ReversingOpeningError::InvalidInput(_))
    ));
    assert!(matches!(
        pa.step(f64::NAN, 1.0e-3),
        Err(ReversingOpeningError::InvalidInput(_))
    ));
    assert_eq!(pa.state(), snap);
}

/// G1: the losses alone, closed on a network that carries the slug's mass,
/// give the port that owns that mass. A room with a door ajar in gusty wind.
#[test]
fn g1_resistance_in_a_network_that_owns_the_mass_is_the_whole_port() {
    let end = 0.85 * 0.02;
    let mut spec = sharp_circular_vent_spec(
        0.02,
        0.004,
        EndCorrectionOwnership::LocalOnly {
            inner_end_length_m: end,
            outer_end_length_m: end,
        },
        true,
    );
    spec.cd_inflow = 0.72;
    let mut whole = ReversingOpeningPort::new(spec).expect("port with its own mass");
    let mut losses = ReversingOpeningPort::new(spec).expect("losses alone");
    let dt = 1.0e-4;
    let mobility = dt / (2.0 * spec.inertance_kg_m4());
    let (mut flow, mut heat, mut separated) = (0.0_f64, 0.0_f64, 0.0_f64);
    for k in 0..4000usize {
        let t = (k as f64 + 0.5) * dt;
        let gust = 40.0 * (2.0 * PI * 11.0 * t).sin() + 25.0 * (2.0 * PI * 37.0 * t).cos();
        let a = whole.step(gust, dt).expect("whole step");
        let open = flow + mobility * gust;
        let b = losses.resist(open, mobility, dt).expect("resisted step");
        flow = 2.0 * b.flow_m3_s - flow;
        assert!((a.midpoint_flow_m3_s - b.flow_m3_s).abs() < 1.0e-12);
        assert!((a.separation_dissipation_j - b.separation_dissipation_j).abs() < 1.0e-15);
        // The network sees exactly the drop it was charged for.
        assert!((open - mobility * b.pressure_drop_pa - b.flow_m3_s).abs() < 1.0e-14);
        heat += dt * b.pressure_drop_pa * b.flow_m3_s
            - (b.viscous_dissipation_j + b.separation_dissipation_j);
        separated += b.separation_dissipation_j;
    }
    assert!(heat.abs() < 1.0e-12 && separated > 1.0e-4, "{heat:.3e} {separated:.3e}");
    assert_eq!(losses.resist(0.0, mobility, dt).expect("calm").pressure_drop_pa, 0.0);
    let before = losses.state();
    assert!(losses.resist(f64::NAN, mobility, dt).is_err());
    assert!(losses.resist(0.1, 0.0, dt).is_err());
    assert_eq!(before, losses.state());
}
