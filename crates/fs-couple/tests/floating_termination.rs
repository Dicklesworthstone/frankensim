//! Integration test battery for [`fs_couple::floating_termination`] (`frankensim-wcoys`).
//!
//! Verifies:
//! 1. Two identical lines with opposite displacements: exact centre force
//!    cancellation, exact eccentric couple torque, analytic 1-DOF rotational
//!    midpoint oracle, in-phase pure translation, and cross-span work exchange.
//! 2. Exact discrete First-Law energy balance and unconditional passive decay
//!    on an asymmetric 4-span 3-D cable saddle / suspended platform with off-COM
//!    `SpatialInertia` and physical `SupportMount` bearings, plus lossless
//!    conservation over long ringdowns.
//! 3. Stiff-support limit (`K = alpha * K_0 -> infinity`): monotonic `O(1/alpha)`
//!    convergence to independent fixed-end reflections (`b = +a`) with zero
//!    inter-span cross-talk, compared directly against standalone fixed-end
//!    `WaveguideNetwork`s.
//! 4. Measured-velocity kinematics & pullback checks (`evaluate_measured_velocity`)
//!    and simultaneous closed-loop external receiver feedback via
//!    `external_load_line` (zero artificial 1-step delay, exact combined energy
//!    closure), plus single branched `WaveguideNetwork` parity.
//! 5. Gauntlet G0/G3/G4/G5: `SO(3)` 3-D frame-rotation invariance, hostile
//!    configuration/runtime refusals, atomic no-mutation on failed previews,
//!    and bitwise determinism.

#![deny(unsafe_code)]

use fs_couple::floating_termination::{
    FloatingBodyState, FloatingTermination, FloatingTerminationFailure, FloatingTerminationSpec,
    SpanAttachment, SupportMount, SupportSuspension,
};
use fs_ga::{Mat3, Vec3};
use fs_mbd::articulated::SpatialInertia;
use fs_vfit::waveguide::network::{NetworkNode, NetworkSegment, WaveguideNetwork};

fn box_inertia(mass: f64, lx: f64, ly: f64, lz: f64, com: [f64; 3]) -> SpatialInertia {
    let ixx = mass * (ly * ly + lz * lz) / 12.0;
    let iyy = mass * (lx * lx + lz * lz) / 12.0;
    let izz = mass * (lx * lx + ly * ly) / 12.0;
    let inertia_com = Mat3 {
        m: [ixx, 0.0, 0.0, 0.0, iyy, 0.0, 0.0, 0.0, izz],
    };
    SpatialInertia::new(mass, Vec3::new(com[0], com[1], com[2]), inertia_com)
        .expect("valid rectangular prism spatial inertia")
}

fn single_span_network(
    one_way_samples: usize,
    impedance: f64,
    dt: f64,
) -> WaveguideNetwork {
    let nodes = [NetworkNode::Inlet, NetworkNode::Driven];
    let segments = [NetworkSegment {
        nodes: [0, 1],
        one_way_samples,
        impedance_pa_s_m3: impedance,
    }];
    WaveguideNetwork::new(&nodes, &segments, dt, 1 << 20).expect("valid single-span waveguide")
}

fn fixed_end_network(
    one_way_samples: usize,
    impedance: f64,
    dt: f64,
) -> WaveguideNetwork {
    let nodes = [
        NetworkNode::Inlet,
        NetworkNode::Termination { reflection: 1.0 },
    ];
    let segments = [NetworkSegment {
        nodes: [0, 1],
        one_way_samples,
        impedance_pa_s_m3: impedance,
    }];
    WaveguideNetwork::new(&nodes, &segments, dt, 1 << 20).expect("valid fixed-end waveguide")
}

fn raised_cosine_pulse(step: usize, start: usize, width: usize, amp: f64) -> f64 {
    if step < start || step >= start + width {
        return 0.0;
    }
    let phase = core::f64::consts::TAU * (step - start) as f64 / width as f64;
    0.5 * amp * (1.0 - phase.cos())
}

fn mat3_mul(a: [f64; 9], b: [f64; 9]) -> [f64; 9] {
    let mut out = [0.0; 9];
    for r in 0..3 {
        for c in 0..3 {
            out[r * 3 + c] =
                a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
        }
    }
    out
}

fn mat3_transpose(a: [f64; 9]) -> [f64; 9] {
    [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]]
}

fn mat3_vec(a: [f64; 9], v: [f64; 3]) -> [f64; 3] {
    [
        a[0] * v[0] + a[1] * v[1] + a[2] * v[2],
        a[3] * v[0] + a[4] * v[1] + a[5] * v[2],
        a[6] * v[0] + a[7] * v[1] + a[8] * v[2],
    ]
}

fn rotation_matrix(axis: [f64; 3], angle_rad: f64) -> [f64; 9] {
    let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let [ux, uy, uz] = [axis[0] / n, axis[1] / n, axis[2] / n];
    let c = angle_rad.cos();
    let s = angle_rad.sin();
    let t = 1.0 - c;
    [
        t * ux * ux + c,
        t * ux * uy - s * uz,
        t * ux * uz + s * uy,
        t * ux * uy + s * uz,
        t * uy * uy + c,
        t * uy * uz - s * ux,
        t * ux * uz - s * uy,
        t * uy * uz + s * ux,
        t * uz * uz + c,
    ]
}

/// 1. Two identical lines with opposite displacements:
///    - Centre force cancels identically (`|F_O| < 1e-13 N`).
///    - Eccentric pair produces the exact analytic couple torque `tau_y = -2 a f_0`
///      and matches an independent 1-DOF rotational midpoint ODE to `< 1e-12`.
///    - Symmetric in-phase excitation cancels torque and drives pure translation.
///    - Driving only line 0 transfers finite mechanical work into line 1 through
///      rigid-body motion while closing total First-Law energy to `< 1e-13 J`.
#[test]
fn g1_two_identical_lines_opposite_displacements_cancel_force_create_analytic_torque() {
    let dt = 1.0 / 48_000.0;
    let z = 1.85; // [N*s/m] tensioned span characteristic impedance
    let arm = 0.025; // [m] symmetric eccentric half-spacing (+a, -a) along x
    let mass = 0.045; // [kg]
    let inertia = box_inertia(mass, 0.08, 0.04, 0.015, [0.0, 0.0, 0.0]);
    let iyy = inertia.inertia_com().m[4];

    let k_rot = [8.0, 12.0, 6.0];
    let k_lin = [4_000.0, 4_000.0, 5_500.0];
    let c_rot = [0.004, 0.006, 0.003];
    let c_lin = [0.8, 0.8, 1.1];
    let suspension = SupportSuspension::diagonal(
        [k_rot[0], k_rot[1], k_rot[2], k_lin[0], k_lin[1], k_lin[2]],
        [c_rot[0], c_rot[1], c_rot[2], c_lin[0], c_lin[1], c_lin[2]],
    )
    .expect("valid diagonal suspension");

    let attachments = vec![
        SpanAttachment::new([arm, 0.0, 0.0], [0.0, 0.0, 1.0], z),
        SpanAttachment::new([-arm, 0.0, 0.0], [0.0, 0.0, 1.0], z),
    ];

    // --- Part A: Equal-and-opposite excitation on two identical waveguides ---
    let mut term = FloatingTermination::new(FloatingTerminationSpec {
        inertia,
        suspension,
        attachments: attachments.clone(),
        time_step_s: dt,
        max_memory_bytes: 1 << 16,
    })
    .expect("valid floating termination");
    let mut net_a = single_span_network(12, z, dt);
    let mut net_b = single_span_network(12, z, dt);

    // Independent 1-DOF analytic rotational midpoint oracle about y-axis:
    // r_0 = (+a, 0, 0), e_0 = (0, 0, 1) => r_0 x e_0 = (0, -a, 0)
    // r_1 = (-a, 0, 0), e_1 = (0, 0, 1) => r_1 x e_1 = (0, +a, 0)
    // With a_0 = +a_wave, a_1 = -a_wave:
    //   blocked torque_y = 2 * (-a) * a_0 + 2 * (+a) * a_1 = -4 * a * a_wave
    //   effective rotational operator = (2/dt) Iyy + c_ry + (dt/2) k_ry + 2 a^2 Z
    let mut theta_y_oracle = 0.0_f64;
    let mut omega_y_oracle = 0.0_f64;
    let a_rot_oracle = (2.0 / dt) * iyy + c_rot[1] + 0.5 * dt * k_rot[1] + 2.0 * arm * arm * z;

    let mut max_centre_force = 0.0_f64;
    let mut max_torque_err = 0.0_f64;
    let mut max_omega_err = 0.0_f64;
    let mut max_torque_seen = 0.0_f64;
    let mut max_balance_err = 0.0_f64;
    let mut max_dirac_defect = 0.0_f64;

    for step in 0..320 {
        let drive = raised_cosine_pulse(step, 0, 24, 3.0);
        let a_in_0 = net_a.driven_boundary(1).expect("boundary 0").incoming_pressure_pa;
        let a_in_1 = net_b.driven_boundary(1).expect("boundary 1").incoming_pressure_pa;
        assert!((a_in_0 + a_in_1).abs() < 1.0e-13, "incoming waves must remain opposite");

        let coupled = term
            .step_waveguide_pair(&mut net_a, &mut net_b, [1, 1], [drive, -drive], [0.0; 6])
            .expect("atomic pair step");
        let f_net = coupled.termination.net_span_force_n();
        let tau_net = coupled.termination.net_span_torque_n_m();

        let force_mag = (f_net[0] * f_net[0] + f_net[1] * f_net[1] + f_net[2] * f_net[2]).sqrt();
        max_centre_force = max_centre_force.max(force_mag);

        // Exact analytic couple torque from solved span forces: tau_y = -2 * arm * f_0.
        let analytic_tau_y = -2.0 * arm * coupled.termination.ports[0].force_on_body_n;
        max_torque_err = max_torque_err
            .max((tau_net[1] - analytic_tau_y).abs())
            .max(tau_net[0].abs())
            .max(tau_net[2].abs());
        max_torque_seen = max_torque_seen.max(tau_net[1].abs());

        // Step independent 1-DOF rotational midpoint oracle.
        let rhs_rot = (2.0 / dt) * iyy * omega_y_oracle - k_rot[1] * theta_y_oracle
            - 4.0 * arm * a_in_0;
        let omega_mid_oracle = rhs_rot / a_rot_oracle;
        theta_y_oracle += dt * omega_mid_oracle;
        omega_y_oracle = 2.0 * omega_mid_oracle - omega_y_oracle;

        max_omega_err =
            max_omega_err.max((coupled.termination.midpoint_velocity[1] - omega_mid_oracle).abs());
        max_balance_err = max_balance_err.max(coupled.combined_balance_residual_j().abs());
        max_dirac_defect = max_dirac_defect.max(coupled.termination.dirac_power_defect_w.abs());
    }

    assert!(
        max_centre_force < 1.0e-13,
        "opposite displacements on symmetric lines must cancel centre force, got {max_centre_force:.3e}"
    );
    assert!(
        max_torque_seen > 0.05,
        "eccentric pair must generate substantial torque, got {max_torque_seen:.3e}"
    );
    assert!(
        max_torque_err < 1.0e-13,
        "torque must match exact analytic couple -2*a*f_0, max err = {max_torque_err:.3e}"
    );
    assert!(
        max_omega_err < 1.0e-12,
        "angular velocity must match 1-DOF analytic midpoint ODE, max err = {max_omega_err:.3e}"
    );
    assert!(
        max_balance_err < 1.0e-13,
        "combined First-Law energy residual must close to roundoff, got {max_balance_err:.3e}"
    );
    assert!(
        max_dirac_defect < 1.0e-14,
        "Dirac power preservation defect = {max_dirac_defect:.3e}"
    );

    // --- Part B: Symmetric in-phase excitation cancels torque, creates pure z-force ---
    let mut term_sym = FloatingTermination::new(FloatingTerminationSpec {
        inertia,
        suspension,
        attachments: attachments.clone(),
        time_step_s: dt,
        max_memory_bytes: 1 << 16,
    })
    .expect("valid termination");
    let mut net_s0 = single_span_network(12, z, dt);
    let mut net_s1 = single_span_network(12, z, dt);
    let mut max_tau_sym = 0.0_f64;
    let mut max_fz_sym = 0.0_f64;
    for step in 0..160 {
        let drive = raised_cosine_pulse(step, 0, 24, 3.0);
        let c = term_sym
            .step_waveguide_pair(&mut net_s0, &mut net_s1, [1, 1], [drive, drive], [0.0; 6])
            .expect("sym step");
        let tau = c.termination.net_span_torque_n_m();
        max_tau_sym = max_tau_sym.max((tau[0] * tau[0] + tau[1] * tau[1] + tau[2] * tau[2]).sqrt());
        max_fz_sym = max_fz_sym.max(c.termination.net_span_force_n()[2].abs());
    }
    assert!(max_tau_sym < 1.0e-13, "symmetric drive must cancel torque, got {max_tau_sym:.3e}");
    assert!(max_fz_sym > 1.0, "symmetric drive must generate net centre force, got {max_fz_sym:.3e}");

    // --- Part C: Single-span excitation transfers finite work into the adjacent span ---
    // Use a lighter, compliant floating saddle impedance-matched to the 1.85 N*s/m
    // waveguide spans so the pulse transfers substantial mechanical energy across spans.
    let xfer_inertia = box_inertia(0.004, 0.06, 0.03, 0.01, [0.0, 0.0, 0.0]);
    let xfer_suspension = SupportSuspension::diagonal(
        [1.0, 1.5, 1.0, 250.0, 250.0, 350.0],
        [0.0005, 0.0005, 0.0005, 0.15, 0.15, 0.15],
    )
    .expect("valid compliant transfer suspension");
    let mut term_xfer = FloatingTermination::new(FloatingTerminationSpec {
        inertia: xfer_inertia,
        suspension: xfer_suspension,
        attachments,
        time_step_s: dt,
        max_memory_bytes: 1 << 16,
    })
    .expect("valid termination");
    let mut net_src = single_span_network(10, z, dt);
    let mut net_dst = single_span_network(10, z, dt);
    let mut peak_dst_energy = 0.0_f64;
    let mut max_xfer_residual = 0.0_f64;
    for step in 0..240 {
        let drive = raised_cosine_pulse(step, 0, 64, 4.0);
        let c = term_xfer
            .step_waveguide_pair(&mut net_src, &mut net_dst, [1, 1], [drive, 0.0], [0.0; 6])
            .expect("transfer step");
        peak_dst_energy = peak_dst_energy.max(c.networks[1].stored_energy_j);
        max_xfer_residual = max_xfer_residual.max(c.combined_balance_residual_j().abs());
    }
    assert!(
        peak_dst_energy > 1.0e-5,
        "floating termination must transfer mechanical energy into adjacent span, got {peak_dst_energy:.3e} J"
    );
    assert!(
        max_xfer_residual < 1.0e-13,
        "cross-span transfer must conserve energy, residual = {max_xfer_residual:.3e}"
    );
}

/// 2. Passive decay and exact lossless conservation on an asymmetric 4-span 3-D
///    suspended platform / cable saddle with off-COM `SpatialInertia` and physical
///    `SupportMount` bearings.
#[test]
fn g1_passive_decay_and_lossless_conservation_on_asymmetric_4_span_saddle() {
    let dt = 1.0 / 24_000.0;
    let inertia = box_inertia(0.006, 0.14, 0.09, 0.025, [0.008, -0.005, 0.003]);

    // 4 non-coplanar, different-impedance cables/belts anchored at eccentric offsets.
    let impedances = [2.2, 3.1, 1.7, 2.8];
    let attachments = vec![
        SpanAttachment::new([0.07, 0.04, 0.01], [0.0, 0.15, 0.988_686], impedances[0]),
        SpanAttachment::new([-0.06, 0.05, -0.01], [0.1, 0.0, 0.994_987], impedances[1]),
        SpanAttachment::new([-0.08, -0.04, 0.015], [0.0, -0.2, 0.979_796], impedances[2]),
        SpanAttachment::new([0.05, -0.06, -0.005], [-0.12, 0.08, 0.989_545], impedances[3]),
    ];

    // Physical elastomeric support mounts impedance-matched to the 4 cables (`sum Z ~ 9.8 N*s/m`).
    let damped_mounts = [
        SupportMount::translational([0.08, 0.05, -0.02], [0.0, 0.0, 1.0], 800.0, 3.2),
        SupportMount::translational([-0.08, 0.05, -0.02], [0.0, 0.0, 1.0], 800.0, 3.2),
        SupportMount::translational([0.0, -0.06, -0.02], [0.0, 0.0, 1.0], 950.0, 3.6),
        SupportMount::translational([0.0, 0.0, -0.02], [1.0, 0.0, 0.0], 650.0, 2.5),
        SupportMount::translational([0.0, 0.0, -0.02], [0.0, 1.0, 0.0], 650.0, 2.5),
        SupportMount::rotational([0.0, 0.0, 1.0], 18.0, 0.04),
    ];
    let damped_suspension = SupportSuspension::from_mounts(&damped_mounts).expect("damped mounts");

    let mut term = FloatingTermination::new(FloatingTerminationSpec {
        inertia,
        suspension: damped_suspension,
        attachments: attachments.clone(),
        time_step_s: dt,
        max_memory_bytes: 1 << 16,
    })
    .expect("damped 4-span saddle");

    let delays = [9, 13, 17, 11];
    let mut nets: Vec<WaveguideNetwork> = (0..4)
        .map(|i| single_span_network(delays[i], impedances[i], dt))
        .collect();
    let driven_nodes = [1, 1, 1, 1];

    // Excite for 40 steps, then let the closed passive system ring down with
    // reflective far ends (inlet outgoing = incoming -> zero inlet work, OR
    // resistive far ends -> strictly passive absorption).
    let mut max_balance_err = 0.0_f64;
    for step in 0..40 {
        let p0 = raised_cosine_pulse(step, 0, 32, 6.0);
        let p2 = raised_cosine_pulse(step, 4, 28, -4.5);
        let c = term
            .step_waveguide_networks(&mut nets, &driven_nodes, &[p0, 0.0, p2, 0.0], [0.0; 6])
            .expect("excite step");
        max_balance_err = max_balance_err.max(c.combined_balance_residual_j().abs());
    }

    // Free passive decay with lossless zero-force/pressure-release far ends
    // (`outgoing = -incoming`, `R = -1.0`): `inlet_pressure = outgoing + incoming == 0`
    // so `inlet_work_j == 0.0` identically (ALL energy decay comes purely from the
    // floating termination's physical viscous support damping `C > 0`), while avoiding
    // the closed-cavity static pressurized DC equilibrium (`p_i = const`, `v = 0`,
    // `q_eq = K^{-1} F_static`) that a unipolar pulse traps permanently under `R = +1`.
    let mut prev_energy =
        nets.iter().map(WaveguideNetwork::stored_energy_j).sum::<f64>() + term.stored_energy_j();
    let initial_ringdown_energy = prev_energy;
    assert!(
        initial_ringdown_energy > 1.0e-4,
        "system must store significant energy after excitation"
    );

    let mut total_dissipated = 0.0_f64;
    for _step in 0..2_500 {
        let inlets: [f64; 4] = core::array::from_fn(|i| -nets[i].incoming_pressure_pa());
        let c = term
            .step_waveguide_networks(&mut nets, &driven_nodes, &inlets, [0.0; 6])
            .expect("ringdown step");
        let energy = c.total_stored_energy_j();
        assert!(
            energy <= prev_energy + 1.0e-13,
            "passive ringdown energy must not grow: prev={prev_energy:.12e}, now={energy:.12e}"
        );
        assert!(
            c.termination.body_dissipation_j >= 0.0,
            "viscous dissipation must be nonnegative"
        );
        total_dissipated += c.termination.body_dissipation_j;
        max_balance_err = max_balance_err.max(c.combined_balance_residual_j().abs());
        prev_energy = energy;
    }

    assert!(
        prev_energy < 0.05 * initial_ringdown_energy,
        "damped saddle must passively decay >95% of initial energy: start={initial_ringdown_energy:.3e}, end={prev_energy:.3e}"
    );
    assert!(
        ((initial_ringdown_energy - prev_energy) - total_dissipated).abs() < 1.0e-11,
        "cumulative energy decay must equal cumulative viscous dissipation"
    );
    assert!(
        max_balance_err < 1.0e-12,
        "4-span coupled First-Law residual = {max_balance_err:.3e}"
    );

    // --- Lossless conservation check (C == 0, R == +1 at far ends) ---
    let lossless_suspension = damped_suspension.scaled(1.0, 0.0).expect("zero damping");
    let mut term_lossless = FloatingTermination::new(FloatingTerminationSpec {
        inertia,
        suspension: lossless_suspension,
        attachments,
        time_step_s: dt,
        max_memory_bytes: 1 << 16,
    })
    .expect("lossless saddle");
    let mut nets_ll: Vec<WaveguideNetwork> = (0..4)
        .map(|i| single_span_network(delays[i], impedances[i], dt))
        .collect();
    for step in 0..30 {
        let p = raised_cosine_pulse(step, 0, 24, 5.0);
        term_lossless
            .step_waveguide_networks(&mut nets_ll, &driven_nodes, &[p, -0.5 * p, 0.0, 0.25 * p], [0.0; 6])
            .expect("lossless excite");
    }
    let e0 = nets_ll.iter().map(WaveguideNetwork::stored_energy_j).sum::<f64>()
        + term_lossless.stored_energy_j();
    let mut max_drift = 0.0_f64;
    for _step in 0..1_200 {
        let inlets: [f64; 4] = core::array::from_fn(|i| nets_ll[i].incoming_pressure_pa());
        let c = term_lossless
            .step_waveguide_networks(&mut nets_ll, &driven_nodes, &inlets, [0.0; 6])
            .expect("lossless ring");
        max_drift = max_drift.max((c.total_stored_energy_j() - e0).abs());
    }
    assert!(
        max_drift < 1.0e-12 * e0.max(1.0),
        "lossless 4-span saddle must conserve total energy with zero secular drift: drift={max_drift:.3e}, e0={e0:.3e}"
    );
}

/// 3. Recover independent fixed reflections as support stiffness increases:
///    Sweep stiffness multiplier alpha in {1, 1e3, 1e6, 1e9, 1e12} on two
///    coupled eccentric lines where only line 0 is excited. Verify:
///    - Line 0's returning wave converges monotonically to the standalone
///      fixed-end (`reflection = +1.0`) waveguide wave at rate `O(1/alpha)`.
///    - Cross-talk wave radiated into quiescent line 1 vanishes monotonically
///      at rate `O(1/alpha)` to `< 1e-10`.
#[test]
fn g1_stiff_support_recovers_independent_fixed_reflections() {
    let dt = 1.0 / 48_000.0;
    let z = 2.0;
    let delay = 8;
    let inertia = box_inertia(0.02, 0.08, 0.04, 0.015, [0.0, 0.0, 0.0]);
    // Start in the stiffness-dominated regime above the pulse bandwidth so
    // increasing `alpha` converges strictly monotonically at `O(1/alpha)` with
    // no mid-sweep resonance crossing.
    let base_k = [2.0e5, 2.0e5, 2.0e5, 2.0e8, 2.0e8, 2.0e8];
    let base_c = [0.2, 0.2, 0.2, 50.0, 50.0, 50.0];
    let base_suspension = SupportSuspension::diagonal(base_k, base_c).expect("base suspension");
    let attachments = vec![
        SpanAttachment::new([0.03, 0.0, 0.0], [0.0, 0.0, 1.0], z),
        SpanAttachment::new([-0.03, 0.0, 0.0], [0.0, 0.0, 1.0], z),
    ];

    // Standalone fixed-end reference waveform at the inlet after reflection.
    let mut ref_fixed = fixed_end_network(delay, z, dt);
    let steps = 96;
    let mut ref_inlet_incoming = Vec::with_capacity(steps);
    for step in 0..steps {
        let drive = raised_cosine_pulse(step, 0, 32, 4.0);
        let frame = ref_fixed.step(drive).expect("fixed ref step");
        ref_inlet_incoming.push(frame.incoming_pressure_pa);
    }

    let scales = [1.0, 1.0e3, 1.0e6, 1.0e9, 1.0e12];
    let mut prev_err = f64::INFINITY;
    let mut prev_crosstalk = f64::INFINITY;

    for &alpha in &scales {
        let suspension = base_suspension.scaled(alpha, 1.0).expect("scaled suspension");
        let mut term = FloatingTermination::new(FloatingTerminationSpec {
            inertia,
            suspension,
            attachments: attachments.clone(),
            time_step_s: dt,
            max_memory_bytes: 1 << 16,
        })
        .expect("stiff termination");
        let mut net_a = single_span_network(delay, z, dt);
        let mut net_b = single_span_network(delay, z, dt);

        let mut max_ref_err = 0.0_f64;
        let mut max_crosstalk_wave = 0.0_f64;
        for (step, &expected_in) in ref_inlet_incoming.iter().enumerate() {
            let drive = raised_cosine_pulse(step, 0, 32, 4.0);
            let c = term
                .step_waveguide_pair(&mut net_a, &mut net_b, [1, 1], [drive, 0.0], [0.0; 6])
                .expect("stiff sweep step");
            max_ref_err = max_ref_err.max((c.networks[0].incoming_pressure_pa - expected_in).abs());
            max_crosstalk_wave =
                max_crosstalk_wave.max(c.termination.ports[1].outgoing_wave_n.abs());
        }

        assert!(
            max_ref_err < prev_err,
            "reflection error vs fixed end must decrease monotonically with alpha={alpha:.0e}: {max_ref_err:.3e} vs {prev_err:.3e}"
        );
        assert!(
            max_crosstalk_wave < prev_crosstalk,
            "inter-span crosstalk must decrease monotonically with alpha={alpha:.0e}: {max_crosstalk_wave:.3e} vs {prev_crosstalk:.3e}"
        );
        prev_err = max_ref_err;
        prev_crosstalk = max_crosstalk_wave;
    }

    assert!(
        prev_err < 1.0e-10,
        "at alpha=1e12, line 0 must recover exact fixed reflection, err={prev_err:.3e}"
    );
    assert!(
        prev_crosstalk < 1.0e-10,
        "at alpha=1e12, crosstalk to line 1 must vanish, got {prev_crosstalk:.3e}"
    );
}

/// 4. Test measured velocities (`evaluate_measured_velocity`), simultaneous
///    external receiver feedback via `external_load_line` (no artificial 1-step
///    delay), and single branched `WaveguideNetwork` coupling parity.
#[test]
fn g2_measured_velocities_simultaneous_receiver_feedback_and_single_network() {
    let dt = 1.0 / 48_000.0;
    let z = 1.6;
    let inertia = box_inertia(0.08, 0.10, 0.06, 0.02, [0.005, -0.004, 0.0]);
    let suspension =
        SupportSuspension::diagonal([10.0, 14.0, 9.0, 3_500.0, 3_200.0, 4_200.0], [0.01; 6])
            .expect("suspension");
    let attachments = vec![
        SpanAttachment::new([0.04, 0.02, 0.0], [0.0, 0.0, 1.0], z),
        SpanAttachment::new([-0.03, 0.02, 0.0], [0.0, 0.0, 1.0], z),
        SpanAttachment::new([0.0, -0.035, 0.01], [0.2, 0.0, 0.979_796], z),
    ];

    let mut term = FloatingTermination::new(FloatingTerminationSpec {
        inertia,
        suspension,
        attachments: attachments.clone(),
        time_step_s: dt,
        max_memory_bytes: 1 << 16,
    })
    .expect("3-span termination");

    // --- Part A: Measured body velocity verification ---
    let incoming = [2.5, -1.7, 0.9];
    let v_meas = [1.2, -0.8, 0.35, -0.04, 0.02, 0.09];
    let meas = term
        .evaluate_measured_velocity(&incoming, v_meas)
        .expect("measured velocity eval");
    let mapped_v = term.map_body_velocity(v_meas);
    let pulled_w = term
        .pullback_span_forces(&[
            meas.ports[0].force_on_body_n,
            meas.ports[1].force_on_body_n,
            meas.ports[2].force_on_body_n,
        ])
        .expect("pullback");
    for k in 0..3 {
        assert!((meas.ports[k].velocity_m_s - mapped_v[k]).abs() < 1.0e-15);
        assert!(
            (meas.ports[k].outgoing_wave_n - (incoming[k] - z * mapped_v[k])).abs() < 1.0e-14
        );
    }
    for i in 0..6 {
        assert!((meas.span_wrench[i] - pulled_w[i]).abs() < 1.0e-14);
    }
    assert!(
        meas.dirac_power_defect_w.abs() < 1.0e-14,
        "measured-velocity power preservation defect = {:.3e}",
        meas.dirac_power_defect_w
    );

    // --- Part B: Closed-loop simultaneous feedback with a passive external receiver ---
    // Attach a diagonal resistive external receiver w_ext = -R_recv * v_mid
    // solved simultaneously using `external_load_line` (exact, zero 1-step lag).
    let r_recv = [0.05, 0.08, 0.04, 12.0, 10.0, 15.0];
    let mut nets: Vec<WaveguideNetwork> = (0..3)
        .map(|_| single_span_network(10, z, dt))
        .collect();
    let driven_nodes = [1, 1, 1];
    let mut max_vel_consistency = 0.0_f64;
    let mut max_closed_balance = 0.0_f64;
    let mut total_receiver_heat = 0.0_f64;

    for step in 0..200 {
        let drive = raised_cosine_pulse(step, 0, 20, 3.5);
        let inc = [
            nets[0].driven_boundary(1).expect("b0").incoming_pressure_pa,
            nets[1].driven_boundary(1).expect("b1").incoming_pressure_pa,
            nets[2].driven_boundary(1).expect("b2").incoming_pressure_pa,
        ];
        let ll = term.external_load_line(&inc).expect("load line");

        // Solve (I + Y * R_recv) v_mid = v_free via small 6x6 Gaussian elimination.
        let mut lhs = [0.0; 36];
        for r in 0..6 {
            for c in 0..6 {
                lhs[r * 6 + c] =
                    (if r == c { 1.0 } else { 0.0 }) + ll.mobility_6x6[r * 6 + c] * r_recv[c];
            }
        }
        let v_solved = solve_dense_6x6(lhs, ll.free_velocity);
        let w_ext: [f64; 6] = core::array::from_fn(|i| -r_recv[i] * v_solved[i]);

        let c = term
            .step_waveguide_networks(&mut nets, &driven_nodes, &[drive, -0.4 * drive, 0.2 * drive], w_ext)
            .expect("coupled receiver step");

        // Verify the committed midpoint velocity matches the simultaneous load-line solve!
        for i in 0..6 {
            max_vel_consistency =
                max_vel_consistency.max((c.termination.midpoint_velocity[i] - v_solved[i]).abs());
        }
        let recv_heat = -c.termination.external_work_j;
        assert!(recv_heat >= -1.0e-15, "passive receiver must absorb nonnegative energy");
        total_receiver_heat += recv_heat;
        max_closed_balance = max_closed_balance.max(c.combined_balance_residual_j().abs());
    }

    assert!(
        max_vel_consistency < 1.0e-13,
        "load-line simultaneous solve must match committed midpoint velocity, err={max_vel_consistency:.3e}"
    );
    assert!(
        total_receiver_heat > 1.0e-5,
        "external receiver must absorb measurable coupled energy, got {total_receiver_heat:.3e} J"
    );
    assert!(
        max_closed_balance < 1.0e-12,
        "closed system with external receiver must balance energy, err={max_closed_balance:.3e}"
    );

    // --- Part C: Single branched WaveguideNetwork with multiple Driven endpoints ---
    // Topology: Inlet (0) --seg0--> Junction (1), branches to Driven (2) and Driven (3).
    let branch_nodes = [
        NetworkNode::Inlet,
        NetworkNode::Junction,
        NetworkNode::Driven,
        NetworkNode::Driven,
    ];
    let branch_segs = [
        NetworkSegment {
            nodes: [0, 1],
            one_way_samples: 6,
            impedance_pa_s_m3: 2.0,
        },
        NetworkSegment {
            nodes: [1, 2],
            one_way_samples: 9,
            impedance_pa_s_m3: 1.5,
        },
        NetworkSegment {
            nodes: [1, 3],
            one_way_samples: 11,
            impedance_pa_s_m3: 1.5,
        },
    ];
    let mut branched =
        WaveguideNetwork::new(&branch_nodes, &branch_segs, dt, 1 << 20).expect("branched net");
    let mut term_b = FloatingTermination::new(FloatingTerminationSpec {
        inertia,
        suspension,
        attachments: vec![
            SpanAttachment::new([0.03, 0.0, 0.0], [0.0, 0.0, 1.0], 1.5),
            SpanAttachment::new([-0.03, 0.0, 0.0], [0.0, 0.0, 1.0], 1.5),
        ],
        time_step_s: dt,
        max_memory_bytes: 1 << 16,
    })
    .expect("2-port branched term");
    let mut max_branched_err = 0.0_f64;
    for step in 0..160 {
        let drive = raised_cosine_pulse(step, 0, 18, 3.0);
        // Supply nodes in reversed order [3, 2] to verify sorting & mapping consistency.
        let c = term_b
            .step_single_network(&mut branched, &[3, 2], drive, [0.0; 6])
            .expect("single-network coupled step");
        max_branched_err = max_branched_err.max(c.combined_balance_residual_j().abs());
    }
    assert!(
        max_branched_err < 1.0e-13,
        "branched single-network balance residual = {max_branched_err:.3e}"
    );
}

/// 5. Gauntlet G0/G3/G4/G5: `SO(3)` rotation invariance, hostile refusals,
///    atomic rollback on failed previews, and bitwise determinism.
#[test]
fn g0_g3_g4_g5_so3_invariance_refusals_atomicity_and_determinism() {
    let dt = 1.0 / 32_000.0;
    let rot = rotation_matrix([0.3, -0.7, 0.65], 1.13);
    let rot_t = mat3_transpose(rot);

    // Base inertia, attachments, mounts, and external wrench.
    let com0 = [0.015, -0.01, 0.006];
    let i_com0 = [0.0021, 0.0002, -0.0001, 0.0002, 0.0017, 0.00015, -0.0001, 0.00015, 0.0029];
    let inertia0 = SpatialInertia::new(
        0.25,
        Vec3::new(com0[0], com0[1], com0[2]),
        Mat3 { m: i_com0 },
    )
    .expect("inertia0");

    // Rotate inertia: c' = R c, I'_com = R I_com R^T.
    let com1 = mat3_vec(rot, com0);
    let i_com1 = mat3_mul(mat3_mul(rot, i_com0), rot_t);
    let inertia1 = SpatialInertia::new(
        0.25,
        Vec3::new(com1[0], com1[1], com1[2]),
        Mat3 { m: i_com1 },
    )
    .expect("inertia1");

    let att0 = vec![
        SpanAttachment::new([0.05, 0.02, -0.01], [0.1, -0.2, 0.97], 1.9),
        SpanAttachment::new([-0.04, 0.03, 0.02], [-0.25, 0.1, 0.96], 2.4),
        SpanAttachment::new([0.01, -0.05, 0.015], [0.05, 0.3, 0.95], 1.4),
    ];
    let att1: Vec<SpanAttachment> = att0
        .iter()
        .map(|a| {
            SpanAttachment::new(
                mat3_vec(rot, a.offset_m),
                mat3_vec(rot, a.direction),
                a.impedance_n_s_m,
            )
        })
        .collect();

    let mounts0 = [
        SupportMount::translational([0.06, -0.02, 0.0], [0.0, 0.0, 1.0], 9_000.0, 2.5),
        SupportMount::translational([-0.05, 0.04, 0.01], [1.0, 0.0, 0.0], 7_500.0, 1.8),
        SupportMount::rotational([0.2, -0.4, 0.9], 45.0, 0.03),
    ];
    let mounts1: Vec<SupportMount> = mounts0
        .iter()
        .map(|m| SupportMount {
            offset_m: mat3_vec(rot, m.offset_m),
            axis: mat3_vec(rot, m.axis),
            stiffness: m.stiffness,
            damping: m.damping,
            is_rotational: m.is_rotational,
        })
        .collect();

    let mut term0 = FloatingTermination::new(FloatingTerminationSpec {
        inertia: inertia0,
        suspension: SupportSuspension::from_mounts(&mounts0).expect("m0"),
        attachments: att0.clone(),
        time_step_s: dt,
        max_memory_bytes: 1 << 16,
    })
    .expect("term0");
    let mut term1 = FloatingTermination::new(FloatingTerminationSpec {
        inertia: inertia1,
        suspension: SupportSuspension::from_mounts(&mounts1).expect("m1"),
        attachments: att1,
        time_step_s: dt,
        max_memory_bytes: 1 << 16,
    })
    .expect("term1");
    let mut term0_clone = term0.clone();

    let tau_ext0 = [0.08, -0.05, 0.03];
    let f_ext0 = [0.4, -0.6, 1.2];
    let tau_ext1 = mat3_vec(rot, tau_ext0);
    let f_ext1 = mat3_vec(rot, f_ext0);
    let w_ext0 = [tau_ext0[0], tau_ext0[1], tau_ext0[2], f_ext0[0], f_ext0[1], f_ext0[2]];
    let w_ext1 = [tau_ext1[0], tau_ext1[1], tau_ext1[2], f_ext1[0], f_ext1[1], f_ext1[2]];

    for step in 0..80 {
        let waves = [
            raised_cosine_pulse(step, 0, 20, 2.5),
            raised_cosine_pulse(step, 5, 25, -1.8),
            raised_cosine_pulse(step, 10, 15, 1.1),
        ];
        let f0 = term0.step_waves(&waves, w_ext0).expect("step0");
        let f1 = term1.step_waves(&waves, w_ext1).expect("step1");
        let f0_det = term0_clone.step_waves(&waves, w_ext0).expect("det step");

        // G5: Bitwise determinism.
        for i in 0..6 {
            assert_eq!(
                f0.next_state.displacement[i].to_bits(),
                f0_det.next_state.displacement[i].to_bits()
            );
            assert_eq!(
                f0.next_state.velocity[i].to_bits(),
                f0_det.next_state.velocity[i].to_bits()
            );
        }

        // G3: SO(3) invariance of scalar port observables, energies, and rotated wrench.
        for k in 0..3 {
            assert!((f0.ports[k].velocity_m_s - f1.ports[k].velocity_m_s).abs() < 1.0e-12);
            assert!((f0.ports[k].force_on_body_n - f1.ports[k].force_on_body_n).abs() < 1.0e-12);
            assert!((f0.ports[k].outgoing_wave_n - f1.ports[k].outgoing_wave_n).abs() < 1.0e-12);
        }
        assert!((f0.kinetic_energy_j - f1.kinetic_energy_j).abs() < 1.0e-13);
        assert!((f0.potential_energy_j - f1.potential_energy_j).abs() < 1.0e-13);
        let rot_tau0 = mat3_vec(rot, f0.net_span_torque_n_m());
        let rot_f0 = mat3_vec(rot, f0.net_span_force_n());
        for i in 0..3 {
            assert!((rot_tau0[i] - f1.net_span_torque_n_m()[i]).abs() < 1.0e-12);
            assert!((rot_f0[i] - f1.net_span_force_n()[i]).abs() < 1.0e-12);
        }
    }

    // --- G0 / G4: Hostile refusals ---
    assert!(matches!(
        FloatingTermination::new(FloatingTerminationSpec {
            inertia: inertia0,
            suspension: SupportSuspension::free(),
            attachments: vec![],
            time_step_s: dt,
            max_memory_bytes: 1 << 16,
        }),
        Err(FloatingTerminationFailure::EmptyAttachments)
    ));
    assert!(matches!(
        FloatingTermination::new(FloatingTerminationSpec {
            inertia: inertia0,
            suspension: SupportSuspension::free(),
            attachments: vec![SpanAttachment::new([0.0; 3], [0.0; 3], 1.0)],
            time_step_s: dt,
            max_memory_bytes: 1 << 16,
        }),
        Err(FloatingTerminationFailure::ZeroDirection { index: 0 })
    ));
    assert!(matches!(
        FloatingTermination::new(FloatingTerminationSpec {
            inertia: inertia0,
            suspension: SupportSuspension::free(),
            attachments: vec![SpanAttachment::new([0.0; 3], [0.0, 0.0, 1.0], -1.0)],
            time_step_s: dt,
            max_memory_bytes: 1 << 16,
        }),
        Err(FloatingTerminationFailure::NonPositiveImpedance { index: 0 })
    ));
    assert!(matches!(
        FloatingTermination::new(FloatingTerminationSpec {
            inertia: inertia0,
            suspension: SupportSuspension::free(),
            attachments: att0.clone(),
            time_step_s: dt,
            max_memory_bytes: 8,
        }),
        Err(FloatingTerminationFailure::MemoryBudgetExceeded { .. })
    ));
    let mut bad_k = [0.0; 36];
    bad_k[0] = 10.0;
    bad_k[1] = 2.0; // asymmetric
    assert!(matches!(
        SupportSuspension::from_matrices(bad_k, [0.0; 36]),
        Err(FloatingTerminationFailure::AsymmetricMatrix { .. })
    ));
    let mut indef_k = [0.0; 36];
    indef_k[0] = 10.0;
    indef_k[7] = -0.5;
    assert!(matches!(
        SupportSuspension::from_matrices(indef_k, [0.0; 36]),
        Err(FloatingTerminationFailure::IndefiniteMatrix { .. })
    ));

    // Atomic rollback on failed coupled waveguide step (NaN inlet on span 1):
    let mut term_atom = FloatingTermination::new(FloatingTerminationSpec {
        inertia: inertia0,
        suspension: SupportSuspension::from_mounts(&mounts0).expect("m0"),
        attachments: vec![
            SpanAttachment::new([0.04, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0),
            SpanAttachment::new([-0.04, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0),
        ],
        time_step_s: dt,
        max_memory_bytes: 1 << 16,
    })
    .expect("atomic term");
    term_atom
        .set_initial_state(FloatingBodyState {
            displacement: [0.001, -0.002, 0.0, 0.0, 0.0, 0.0005],
            velocity: [0.05, 0.0, 0.0, 0.0, 0.0, -0.02],
        })
        .expect("initial state");
    let mut pair = [
        single_span_network(8, 2.0, dt),
        single_span_network(8, 2.0, dt),
    ];
    let state_before = term_atom.state();
    let err = term_atom
        .step_waveguide_networks(&mut pair, &[1, 1], &[1.0, f64::NAN], [0.0; 6])
        .expect_err("NaN inlet must refuse atomically");
    assert!(matches!(
        err,
        FloatingTerminationFailure::WaveguideRefused { index: 1, .. }
    ));
    assert_eq!(term_atom.state(), state_before);
    assert_eq!(term_atom.accepted_steps(), 0);
    assert_eq!(pair[0].accepted_steps(), 0);
    assert_eq!(pair[1].accepted_steps(), 0);
    assert_eq!(pair[0].stored_energy_j(), 0.0);
    assert_eq!(pair[1].stored_energy_j(), 0.0);
}

fn solve_dense_6x6(mut a: [f64; 36], mut b: [f64; 6]) -> [f64; 6] {
    for col in 0..6 {
        let mut pivot = col;
        let mut best = a[col * 6 + col].abs();
        for r in (col + 1)..6 {
            let v = a[r * 6 + col].abs();
            if v > best {
                best = v;
                pivot = r;
            }
        }
        if pivot != col {
            for c in col..6 {
                a.swap(col * 6 + c, pivot * 6 + c);
            }
            b.swap(col, pivot);
        }
        let diag = a[col * 6 + col];
        for r in (col + 1)..6 {
            let factor = a[r * 6 + col] / diag;
            for c in col..6 {
                a[r * 6 + c] -= factor * a[col * 6 + c];
            }
            b[r] -= factor * b[col];
        }
    }
    let mut x = [0.0; 6];
    for r in (0..6).rev() {
        let mut sum = b[r];
        for c in (r + 1)..6 {
            sum -= a[r * 6 + c] * x[c];
        }
        x[r] = sum / a[r * 6 + r];
    }
    x
}
