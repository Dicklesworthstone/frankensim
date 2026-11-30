//! fs-phs conformance battery: admission rejection, discrete-gradient
//! exactness, Gonzalez order-2 on non-quadratic H, interconnection vs
//! monolithic parity + associativity, per-step power balance, mutation
//! visibility through the supply-rate audit, and structure-preserving
//! reduction certified passive by the INDEPENDENT fs-vfit Hamiltonian
//! test.

use fs_math::c64::C64;
use fs_phs::{
    AcousticSection, AcousticTap, ChainOutlet, MouthFlange, NeckEnds, PhsError, PortHamiltonian,
    QuadraticStorage, Storage, ViscothermalPin, WallPin, acoustic_chain, acoustic_chain_mouth,
    acoustic_chain_mouth_wall, acoustic_chain_outlet_wall, acoustic_cylinder, acoustic_waveguide,
    baffled_piston_impedance, common_effort_capacitor, common_effort_dirac, common_effort_star,
    common_flow_dirac, compact_radiation_impedance, discrete_gradient, duffing_oscillator,
    foster_sqrt_omega_terms, helmholtz_natural_frequency, helmholtz_resonator,
    helmholtz_resonator_flow, helmholtz_resonator_radiating, interconnect, join_port,
    kirchhoff_parallel_step, lc_ladder, lc_ladder_terminated, mass_spring_damper, modal_bank,
    modal_bank_ports, moving_end_waveguide, neck_end_correction, reduce_galerkin,
    regularized_coulomb, series_impedance_ports, side_hole_inner_length, side_hole_mutual_length,
    side_hole_neck_length, side_hole_series_length, slice_linear_taper, spherical_cone, step,
    step_descriptor, transformer, wall_admittance_per_metre, wall_specific_impedance,
    zwikker_kosten_f,
};

/// A bottle-like neck: flush into the cavity wall, free outside.
const ENDS: NeckEnds = NeckEnds {
    inner: MouthFlange::Flanged,
    outer: MouthFlange::Unflanged,
};

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |a, &x| a.max(x.abs()))
}

fn relaxing_strain_port() -> PortHamiltonian {
    // Unit-volume specimen: imposed strain rate is the input, stress the output.
    PortHamiltonian::new(
        1,
        1,
        vec![0.0],
        vec![0.0],
        vec![1.0],
        Box::new(QuadraticStorage::new(vec![3.0], 1).unwrap()),
    )
    .unwrap()
    .with_relaxation_branches(vec![
        fs_phs::RelaxationBranch {
            projection: vec![1.0],
            stiffness: 4.0,
            relaxation_time_s: 0.1,
        },
        fs_phs::RelaxationBranch {
            projection: vec![1.0],
            stiffness: 9.0,
            relaxation_time_s: 0.4,
        },
    ])
    .unwrap()
}

#[test]
fn g1_relaxation_memory_matches_exponentials_and_physical_dissipation() {
    let sys = relaxing_strain_port();
    assert_eq!((sys.state_dim(), sys.port_dim()), (3, 1));
    let exact_stress = 0.2 * (3.0 + 4.0 * (-2.0_f64).exp() + 9.0 * (-0.5_f64).exp());
    let mut errors = Vec::new();
    for count in [100, 200] {
        // An instantaneous strain step: no prior viscous strain in either arm.
        let mut x = vec![0.2, 0.0, 0.0];
        let h0 = sys.hamiltonian(&x);
        let dt = 0.2 / f64::from(count);
        let mut lost = 0.0;
        for _ in 0..count {
            let rec = step(&sys, &x, &[0.0], dt).unwrap();
            assert!(rec.dissipated >= 0.0);
            assert!(rec.balance_residual().abs() < 1.0e-12);
            lost += rec.dissipated;
            x = rec.x;
        }
        assert!((x[0] - 0.2).abs() < 1.0e-12);
        errors.push((sys.output(&x)[0] - exact_stress).abs());
        // Independent integral of sum k*epsilon^2*exp(-2t/tau)/tau.
        let exact_loss = 0.5
            * 0.2_f64.powi(2)
            * (4.0 * (1.0 - (-4.0_f64).exp()) + 9.0 * (1.0 - (-1.0_f64).exp()));
        assert!((lost / exact_loss - 1.0).abs() < 2.0e-5);
        assert!((h0 - sys.hamiltonian(&x) - lost).abs() < 1.0e-11);
    }
    assert!((3.8..4.2).contains(&(errors[0] / errors[1])), "{errors:?}");
    // A fully relaxed held strain has zero branch stress and no subsequent creep.
    let x = [0.2, 2.0 * 0.2, 3.0 * 0.2];
    assert!((sys.output(&x)[0] - 0.6).abs() < 1.0e-14);
    let rec = step(&sys, &x, &[0.0], 0.01).unwrap();
    assert!(rec.x.iter().zip(x).all(|(a, b)| (a - b).abs() < 1.0e-14));
}

#[test]
fn g1_relaxation_memory_matches_hereditary_ramp_and_port_work() {
    let sys = relaxing_strain_port();
    let mut x = vec![0.0; 3];
    let mut supplied = 0.0;
    let mut dissipated = 0.0;
    for _ in 0..400 {
        let rec = step(&sys, &x, &[0.5], 0.001).unwrap();
        supplied += rec.supplied;
        dissipated += rec.dissipated;
        x = rec.x;
    }
    // Convolution of constant strain rate with E_inf + sum E_j exp(-t/tau_j).
    let stress = 3.0 * 0.2
        + 0.5 * (4.0 * 0.1 * (1.0 - (-4.0_f64).exp()) + 9.0 * 0.4 * (1.0 - (-1.0_f64).exp()));
    assert!((sys.output(&x)[0] / stress - 1.0).abs() < 1.0e-6);
    assert!((supplied - dissipated - sys.hamiltonian(&x)).abs() < 1.0e-11);
}

#[test]
fn g0_relaxation_memory_refuses_invalid_branches() {
    for (projection, stiffness, tau) in [
        (vec![], 1.0, 1.0),
        (vec![f64::from_bits(1); 3], 1.0e-20, 1.0),
        (vec![1.0; 3], -1.0, 1.0),
        (vec![1.0; 3], 1.0, 0.0),
        (vec![1.0; 3], 1.0, f64::from_bits(1)),
        (vec![f64::NAN; 3], 1.0, 1.0),
    ] {
        assert!(
            relaxing_strain_port()
                .with_relaxation_branches(vec![fs_phs::RelaxationBranch {
                    projection,
                    stiffness,
                    relaxation_time_s: tau
                }])
                .is_err()
        );
    }
    // Zero projection is admitted as an independent relaxing internal energy
    // coordinate (complete source tensors can contain uncoupled directions):
    // it retains its own storage and dissipation without adding mechanical stiffness.
    let uncoupled = relaxing_strain_port()
        .with_relaxation_branches(vec![fs_phs::RelaxationBranch {
            projection: vec![0.0; 3],
            stiffness: 1.0,
            relaxation_time_s: 1.0,
        }])
        .unwrap();
    assert_eq!(uncoupled.state_dim(), 4);
    let rec = step(&uncoupled, &[0.2, 0.0, 0.0, 0.5], &[0.0], 0.1).unwrap();
    assert!(rec.dissipated > 0.0);
    assert!((rec.delta_h + rec.dissipated - rec.supplied).abs() < 1.0e-12);
}

#[test]
fn admission_rejects_broken_structure() {
    let storage = || Box::new(QuadraticStorage::new(vec![1.0, 0.0, 0.0, 1.0], 2).expect("q"));
    // Non-skew J.
    let bad_j = PortHamiltonian::new(
        2,
        1,
        vec![0.0, 1.0, 1.0, 0.0],
        vec![0.0; 4],
        vec![0.0, 1.0],
        storage(),
    );
    assert!(matches!(bad_j, Err(PhsError::NotSymmetric { what: "J" })));
    // Negative-definite R.
    let bad_r = PortHamiltonian::new(
        2,
        1,
        vec![0.0, 1.0, -1.0, 0.0],
        vec![0.0, 0.0, 0.0, -0.5],
        vec![0.0, 1.0],
        storage(),
    );
    assert!(matches!(bad_r, Err(PhsError::NotPsd { what: "R" })));
    // Asymmetric R.
    let asym_r = PortHamiltonian::new(
        2,
        1,
        vec![0.0, 1.0, -1.0, 0.0],
        vec![0.0, 0.3, 0.0, 0.5],
        vec![0.0, 1.0],
        storage(),
    );
    assert!(matches!(asym_r, Err(PhsError::NotSymmetric { what: "R" })));
    // Non-PSD Q refuses at the storage.
    assert!(QuadraticStorage::new(vec![1.0, 0.0, 0.0, -1.0], 2).is_err());
}

#[test]
fn discrete_gradient_identity_and_lossless_conservation() {
    // The Gonzalez identity dg.(b-a) = H(b) - H(a) holds exactly.
    let q = QuadraticStorage::new(vec![4.0, 1.0, 1.0, 2.0], 2).expect("q");
    let (a, b) = ([0.3, -1.2], [0.9, 0.4]);
    let dg = discrete_gradient(&q, &a, &b);
    let lhs: f64 = dg
        .iter()
        .zip(b.iter().zip(&a))
        .map(|(&g, (&bi, &ai))| g * (bi - ai))
        .sum();
    let rhs = q.hamiltonian(&b) - q.hamiltonian(&a);
    assert!((lhs - rhs).abs() <= 1.0e-14 * rhs.abs().max(1.0));
    // Undriven lossless LC ladder: H conserved to machine epsilon over
    // thousands of steps (not just small — EXACT up to Newton tol).
    let sys = lc_ladder(4, 0.5, 2.0e-3).expect("lc");
    let mut x = vec![0.0; sys.state_dim()];
    x[0] = 1.0e-3;
    x[3] = 2.0e-4;
    let h0 = sys.hamiltonian(&x);
    let dt = 1.0e-3;
    let mut worst = 0.0f64;
    for _ in 0..2000 {
        let rec = step(&sys, &x, &[0.0], dt).expect("step");
        x = rec.x;
        worst = worst.max((sys.hamiltonian(&x) - h0).abs());
    }
    assert!(
        worst <= 1.0e-10 * h0,
        "lossless H drifted by {worst:.3e} (H0 = {h0:.3e})"
    );
    println!(
        "{{\"suite\":\"fs-phs\",\"case\":\"lossless-conservation\",\"rel_drift\":{:.3e},\"verdict\":\"pass\"}}",
        worst / h0
    );
}

#[test]
fn damped_ledger_matches_exactly() {
    // R > 0: per-step balance residual is solver-zero and the summed
    // ledger reproduces the total H drop.
    let sys = mass_spring_damper(0.02, 800.0, 0.15).expect("msd");
    let mut x = vec![5.0e-3, 0.0];
    let h0 = sys.hamiltonian(&x);
    let dt = 1.0e-4;
    let mut total_dissipated = 0.0;
    let mut worst_residual = 0.0f64;
    let (m, c) = (0.02, 0.15);
    let mut quad_dissipation = 0.0;
    let mut v_prev = x[1] / m;
    for _ in 0..5000 {
        let rec = step(&sys, &x, &[0.0], dt).expect("step");
        worst_residual = worst_residual.max(rec.balance_residual().abs());
        assert!(rec.dissipated >= 0.0, "admitted R cannot un-dissipate");
        total_dissipated += rec.dissipated;
        x = rec.x;
        let v = x[1] / m;
        quad_dissipation += 0.5 * c * (v_prev * v_prev + v * v) * dt;
        v_prev = v;
    }
    let h_end = sys.hamiltonian(&x);
    assert!(worst_residual <= 1.0e-12 * h0);
    // Ledger-vs-H-drop is the accumulated balance residual (same code
    // path — a consistency restatement, kept as a tripwire).
    assert!(
        ((h0 - h_end) - total_dissipated).abs() <= 1.0e-9 * h0,
        "ledger vs H drop mismatch"
    );
    // INDEPENDENT oracle (review finding): the dissipation ledger must
    // match a trapezoidal quadrature of c*v^2 computed from recorded
    // VELOCITIES (states, not StepRecords). Trapezoid error at ~50
    // samples/period is ~0.4%; 2% gate.
    assert!(
        (total_dissipated - quad_dissipation).abs() <= 0.02 * total_dissipated,
        "ledger {total_dissipated:.6e} vs c*v^2 quadrature {quad_dissipation:.6e}"
    );
    println!(
        "{{\"suite\":\"fs-phs\",\"case\":\"damped-ledger\",\"h_drop\":{:.6e},\"dissipated\":{total_dissipated:.6e},\"verdict\":\"pass\"}}",
        h0 - h_end
    );
}

#[test]
fn gonzalez_is_order_two_on_nonquadratic_h() {
    // Richardson on the Duffing oscillator: halving dt must cut the
    // endpoint state error by ~4 (order 2).
    let sys = duffing_oscillator(0.01, 200.0, 5.0e6, 0.0).expect("duffing");
    let x0 = vec![8.0e-3, 0.0];
    let t_end = 0.02;
    let run = |dt: f64| -> Vec<f64> {
        let mut x = x0.clone();
        let steps = (t_end / dt).round() as usize;
        for _ in 0..steps {
            x = step(&sys, &x, &[0.0], dt).expect("step").x;
        }
        x
    };
    let reference = run(t_end / 16384.0);
    let err = |x: &[f64]| -> f64 {
        x.iter()
            .zip(&reference)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f64, f64::max)
    };
    let e1 = err(&run(t_end / 256.0));
    let e2 = err(&run(t_end / 512.0));
    let ratio = e1 / e2;
    assert!(
        (3.5..4.5).contains(&ratio),
        "order-2 Richardson ratio {ratio:.3} (e1 {e1:.3e}, e2 {e2:.3e})"
    );
    // And energy is STILL conserved exactly despite the truncation
    // error in the trajectory (the discrete-gradient point).
    let h0 = sys.hamiltonian(&x0);
    let mut x = x0.clone();
    for _ in 0..200 {
        x = step(&sys, &x, &[0.0], t_end / 200.0).expect("step").x;
    }
    assert!((sys.hamiltonian(&x) - h0).abs() <= 1.0e-10 * h0);
    println!(
        "{{\"suite\":\"fs-phs\",\"case\":\"gonzalez-order2\",\"richardson\":{ratio:.3},\"verdict\":\"pass\"}}"
    );
}

/// Hand-assembled monolithic twin of `interconnect(a, b, [(0, 0)])`
/// for two mass-spring-dampers: block J with the +/- G_a G_b^T
/// coupling, block R, block Q.
fn monolithic_msd_pair(
    (m1, k1, c1): (f64, f64, f64),
    (m2, k2, c2): (f64, f64, f64),
) -> PortHamiltonian {
    let n = 4;
    let q = vec![
        k1,
        0.0,
        0.0,
        0.0, //
        0.0,
        1.0 / m1,
        0.0,
        0.0, //
        0.0,
        0.0,
        k2,
        0.0, //
        0.0,
        0.0,
        0.0,
        1.0 / m2,
    ];
    // J: intra blocks [[0,1],[-1,0]] plus coupling between the two
    // momentum states (g_a = e_p1, g_b = e_p2): -1 at (p1, p2), +1 at
    // (p2, p1).
    let mut j = vec![0.0; n * n];
    j[1] = 1.0;
    j[n] = -1.0;
    j[2 * n + 3] = 1.0;
    j[3 * n + 2] = -1.0;
    j[n + 3] = -1.0;
    j[3 * n + 1] = 1.0;
    let mut r = vec![0.0; n * n];
    r[n + 1] = c1;
    r[3 * n + 3] = c2;
    let g = vec![]; // no external ports after pairing
    let storage = Box::new(QuadraticStorage::new(q, n).expect("q"));
    PortHamiltonian::new(n, 0, j, r, g, storage).expect("monolithic")
}

#[test]
fn helmholtz_resonator_interconnects_with_a_modal_bank() {
    let cavity =
        helmholtz_resonator(0.0135, 0.043, 0.02, 1.2, 343.0, 0.0, ENDS).expect("helmholtz");
    let plate = modal_bank(&[2.0e3], &[0.0], &[1.0]).expect("plate");
    let coupled = interconnect(plate, cavity, &[(0, 0)]).expect("plate+cavity");
    assert_eq!(coupled.state_dim(), 4);
    assert_eq!(coupled.port_dim(), 0);
    let mut x = vec![1.0e-4, 0.0, 0.0, 0.0];
    let h0 = coupled.hamiltonian(&x);
    for _ in 0..200 {
        x = step(&coupled, &x, &[], 1.0e-5).expect("step").x;
    }
    let h1 = coupled.hamiltonian(&x);
    assert!(
        (h1 - h0).abs() <= 1.0e-8 * h0.abs().max(1.0e-18),
        "lossless plate+cavity must hold H ({h1} vs {h0})"
    );
    assert!(helmholtz_resonator(0.0, 0.01, 0.01, 1.2, 343.0, 0.0, ENDS).is_err());
}

#[test]
fn flow_driven_helmholtz_pressure_tracks_injected_volume() {
    let cav = helmholtz_resonator_flow(0.01, 0.02, 0.03, 1.2, 343.0, 0.0, ENDS).expect("flow");
    let mut x = vec![0.0, 0.0];
    let dt = 1.0e-5;
    for _ in 0..20 {
        x = step(&cav, &x, &[1.0e-4], dt).expect("step").x;
    }
    let p = cav.output(&x)[0];
    assert!(p > 0.0, "injected volume must raise cavity pressure, p={p}");
    assert!(helmholtz_resonator_flow(0.0, 0.02, 0.03, 1.2, 343.0, 0.0, ENDS).is_err());
}

#[test]
fn interconnection_matches_monolithic_trajectories() {
    let pa = (0.02, 800.0, 0.05);
    let pb = (0.05, 300.0, 0.02);
    let a = mass_spring_damper(pa.0, pa.1, pa.2).expect("a");
    let b = mass_spring_damper(pb.0, pb.1, pb.2).expect("b");
    let coupled = interconnect(a, b, &[(0, 0)]).expect("interconnect");
    assert_eq!(coupled.state_dim(), 4);
    assert_eq!(coupled.port_dim(), 0);
    let mono = monolithic_msd_pair(pa, pb);
    let mut xc = vec![4.0e-3, 0.0, -2.0e-3, 0.0];
    let mut xm = xc.clone();
    let dt = 5.0e-5;
    for _ in 0..4000 {
        xc = step(&coupled, &xc, &[], dt).expect("c").x;
        xm = step(&mono, &xm, &[], dt).expect("m").x;
    }
    let dev = xc
        .iter()
        .zip(&xm)
        .map(|(&p, &q)| (p - q).abs())
        .fold(0.0f64, f64::max);
    let scale = max_abs(&xm).max(1.0e-12);
    assert!(
        dev <= 1.0e-10 * scale,
        "interconnected vs monolithic drifted {dev:.3e}"
    );
    println!(
        "{{\"suite\":\"fs-phs\",\"case\":\"interconnect-monolithic\",\"rel_dev\":{:.3e},\"verdict\":\"pass\"}}",
        dev / scale
    );
}

#[test]
fn interconnection_is_associative_on_structure() {
    // ((A + B) + C) and (A + (B + C)) with the same disjoint pairings
    // must produce IDENTICAL structure matrices (state order [A B C]).
    let mk = |m: f64, k: f64, c: f64, ports: usize| -> PortHamiltonian {
        // msd with `ports` copies of the force port.
        let q = vec![k, 0.0, 0.0, 1.0 / m];
        let mut g = vec![0.0; 2 * ports];
        for p in 0..ports {
            g[ports + p] = 1.0;
        }
        PortHamiltonian::new(
            2,
            ports,
            vec![0.0, 1.0, -1.0, 0.0],
            vec![0.0, 0.0, 0.0, c],
            g,
            Box::new(QuadraticStorage::new(q, 2).expect("q")),
        )
        .expect("sys")
    };
    // A: ports {to B}; B: ports {to A, to C}; C: ports {to B}.
    let left = interconnect(
        interconnect(
            mk(0.02, 800.0, 0.01, 1),
            mk(0.05, 300.0, 0.02, 2),
            &[(0, 0)],
        )
        .expect("ab"),
        mk(0.03, 500.0, 0.03, 1),
        &[(0, 0)],
    )
    .expect("ab_c");
    let right = interconnect(
        mk(0.02, 800.0, 0.01, 1),
        interconnect(
            mk(0.05, 300.0, 0.02, 2),
            mk(0.03, 500.0, 0.03, 1),
            &[(1, 0)],
        )
        .expect("bc"),
        &[(0, 0)],
    )
    .expect("a_bc");
    let (jl, rl, gl) = left.structure();
    let (jr, rr, gr) = right.structure();
    assert_eq!(jl, jr, "J not associative");
    assert_eq!(rl, rr, "R not associative");
    assert_eq!(gl, gr, "G not associative");
}

#[test]
fn driven_power_balance_and_supply_audit() {
    let sys = mass_spring_damper(0.02, 800.0, 0.15).expect("msd");
    let mut x = vec![0.0, 0.0];
    let dt = 1.0e-4;
    let mut worst_defect = f64::NEG_INFINITY;
    for i in 0i32..3000 {
        let u = [0.4 * fs_math::det::sin(2.0 * core::f64::consts::PI * 150.0 * f64::from(i) * dt)];
        let rec = step(&sys, &x, &u, dt).expect("step");
        assert!(rec.balance_residual().abs() <= 1.0e-10);
        // Passive: energy gained never exceeds energy supplied.
        worst_defect = worst_defect.max(rec.supply_defect());
        x = rec.x;
    }
    assert!(
        worst_defect <= 1.0e-12,
        "supply audit violated by {worst_defect:.3e}"
    );
}

#[test]
fn mutations_caught_by_supply_audit() {
    // Symmetric J (energy-pumping "gyrator gone wrong") smuggled past
    // admission via from_raw_parts: the supply audit MUST fire.
    let q = QuadraticStorage::new(vec![800.0, 0.0, 0.0, 50.0], 2).expect("q");
    let sym_j = PortHamiltonian::from_raw_parts(
        2,
        0,
        vec![0.0, 1.0, 1.0, 0.0],
        vec![0.0; 4],
        vec![],
        Box::new(q.clone()),
    );
    let mut x = vec![1.0e-2, 1.0e-2];
    let mut fired = false;
    for _ in 0..2000 {
        let rec = step(&sym_j, &x, &[], 1.0e-4).expect("step");
        if rec.supply_defect() > 1.0e-12 {
            fired = true;
            break;
        }
        x = rec.x;
    }
    assert!(fired, "symmetrized J must violate the supply audit");
    // Sign-flipped R: undriven energy GROWS.
    let neg_r = PortHamiltonian::from_raw_parts(
        2,
        0,
        vec![0.0, 1.0, -1.0, 0.0],
        vec![0.0, 0.0, 0.0, -0.15],
        vec![],
        Box::new(q.clone()),
    );
    let mut x = vec![1.0e-2, 0.0];
    let mut fired = false;
    for _ in 0..2000 {
        let rec = step(&neg_r, &x, &[], 1.0e-4).expect("step");
        if rec.supply_defect() > 1.0e-12 {
            fired = true;
            break;
        }
        x = rec.x;
    }
    assert!(fired, "sign-flipped R must violate the supply audit");
    // Broken interconnection map (one-sided coupling): the composite J
    // is not skew, so ADMISSION refuses it by name — the same class
    // fs-couple's cross-row residual caught dynamically.
    let mut j = vec![0.0; 16];
    j[1] = 1.0;
    j[4] = -1.0;
    j[11] = 1.0;
    j[14] = -1.0;
    j[4 + 3] = -1.0; // coupling one way only
    let q4 = QuadraticStorage::new(
        vec![
            800.0, 0.0, 0.0, 0.0, //
            0.0, 50.0, 0.0, 0.0, //
            0.0, 0.0, 300.0, 0.0, //
            0.0, 0.0, 0.0, 20.0,
        ],
        4,
    )
    .expect("q4");
    let broken = PortHamiltonian::new(4, 0, j, vec![0.0; 16], vec![], Box::new(q4));
    assert!(matches!(broken, Err(PhsError::NotSymmetric { what: "J" })));
    println!("{{\"suite\":\"fs-phs\",\"case\":\"mutations\",\"verdict\":\"pass\"}}");
}

#[test]
#[allow(clippy::too_many_lines)] // one linear pipeline: reduce -> certify -> H-error
fn reduction_preserves_structure_and_passivity() {
    // 24-mode bank -> keep the 8 modes carrying the drive; the reduced
    // system must re-admit (structural preservation) and its impedance
    // must certify passive under the INDEPENDENT fs-vfit Hamiltonian
    // test (the vector-fitting bead's machinery).
    let nm = 24;
    let omegas: Vec<f64> = (0..nm)
        .map(|i| 2.0 * core::f64::consts::PI * 85.0f64.mul_add(i as f64, 100.0))
        .collect();
    let zetas: Vec<f64> = (0..nm).map(|i| 0.0005f64.mul_add(i as f64, 0.01)).collect();
    let drive: Vec<f64> = (0..nm)
        .map(|i| if i < 8 { 1.0 - 0.05 * i as f64 } else { 0.02 })
        .collect();
    let full = modal_bank(&omegas, &zetas, &drive).expect("bank");
    // Basis: unit vectors of the first 8 modes' (q, p) states.
    let (n, k) = (2 * nm, 16);
    let mut v = vec![0.0; n * k];
    for mode in 0..8 {
        v[(2 * mode) * k + 2 * mode] = 1.0;
        v[(2 * mode + 1) * k + 2 * mode + 1] = 1.0;
    }
    let red = reduce_galerkin(&full, &v, k).expect("reduced admits — structure preserved");
    assert_eq!(red.state_dim(), k);
    // H-error at t = 0 for a state INSIDE the basis is zero (exact
    // certified statement); for a state with energy outside, the
    // deficit equals that energy exactly.
    let mut x_in = vec![0.0; n];
    x_in[0] = 1.0e-3;
    let xr: Vec<f64> = (0..k)
        .map(|c| (0..n).map(|l| v[l * k + c] * x_in[l]).sum())
        .collect();
    assert!((red.hamiltonian(&xr) - full.hamiltonian(&x_in)).abs() <= 1.0e-15);
    // Impedance samples of the reduced system via its linear dynamics,
    // then fs-vfit certification.
    let (jm, rm, gm) = red.structure();
    let a_mat: Vec<f64> = {
        // A = (J - R) Q with Q recovered from unit gradients.
        let mut qm = vec![0.0; k * k];
        for col in 0..k {
            let mut basis = vec![0.0; k];
            basis[col] = 1.0;
            let mut grad = vec![0.0; k];
            // Reduced storage gradient IS linear (quadratic case).
            red_gradient(&red, &basis, &mut grad);
            for row in 0..k {
                qm[row * k + col] = grad[row];
            }
        }
        let mut a = vec![0.0; k * k];
        for i in 0..k {
            for l in 0..k {
                let mut acc = 0.0;
                for t in 0..k {
                    acc += (jm[i * k + t] - rm[i * k + t]) * qm[t * k + l];
                }
                a[i * k + l] = acc;
            }
        }
        // Fold Q into C as well: y = G^T Q x.
        let mut cq = vec![0.0; k];
        for l in 0..k {
            let mut acc = 0.0;
            for t in 0..k {
                acc += gm[t] * qm[t * k + l];
            }
            cq[l] = acc;
        }
        // Sample H(i w) = Cq (i w I - A)^{-1} G on a band and fit.
        let omega_grid: Vec<f64> = (0..300)
            .map(|i| {
                let t = f64::from(i) / 299.0;
                let lo = 300.0f64;
                let hi = 6000.0f64;
                2.0 * core::f64::consts::PI * lo * fs_math::det::exp(t * fs_math::det::ln(hi / lo))
            })
            .collect();
        let mut h = Vec::with_capacity(omega_grid.len());
        for &w in &omega_grid {
            let mut m = vec![C64::ZERO; k * k];
            for i in 0..k {
                for l in 0..k {
                    m[i * k + l] = C64::from_re(-a[i * k + l]);
                }
                m[i * k + i] = m[i * k + i] + C64::new(0.0, w);
            }
            let lu = fs_la::eigen_complex::lu_complex(&m, k).expect("lu");
            let mut xcol: Vec<C64> = gm.iter().map(|&x| C64::from_re(x)).collect();
            lu.solve(&mut xcol);
            let mut acc = C64::ZERO;
            for (ci, xi) in cq.iter().zip(&xcol) {
                acc = acc + xi.scale(*ci);
            }
            h.push(acc);
        }
        let fit = fs_vfit::vector_fit(
            &omega_grid,
            &h,
            &fs_vfit::FitOptions {
                fit_e: false,
                ..fs_vfit::FitOptions::new(16)
            },
        )
        .expect("fit");
        let report = fs_vfit::passivity::check_passivity(
            &fit.model,
            (omega_grid[0], *omega_grid.last().expect("grid")),
        )
        .expect("check");
        assert!(
            report.passive,
            "reduced modal bank must certify passive (worst Re = {:?})",
            report.worst
        );
        println!(
            "{{\"suite\":\"fs-phs\",\"case\":\"reduction-passivity\",\"class\":\"{:?}\",\"worst_re\":{:.3e},\"verdict\":\"pass\"}}",
            report.class, report.worst.0
        );
        a
    };
    let _ = a_mat;
    // Realized H-error on a validation input (drive within the kept
    // modes): logged, and gated by an authored envelope measured at
    // authoring time.
    let dt = 2.0e-5;
    let mut xf = vec![0.0; n];
    let mut xr = vec![0.0; k];
    let mut worst_h_dev = 0.0f64;
    let mut h_scale = 0.0f64;
    for i in 0i32..2000 {
        let u = [0.1 * fs_math::det::sin(2.0 * core::f64::consts::PI * 180.0 * f64::from(i) * dt)];
        xf = step(&full, &xf, &u, dt).expect("full").x;
        xr = step(&red, &xr, &u, dt).expect("red").x;
        let hf = full.hamiltonian(&xf);
        let hr = red.hamiltonian(&xr);
        h_scale = h_scale.max(hf);
        worst_h_dev = worst_h_dev.max((hf - hr).abs());
    }
    // Authored: the truncated modes carry only the residual 0.02 drive
    // weights; measured H deviation was ~2e-3 of peak H at authoring.
    // 2% is the envelope with wide headroom; a-priori trajectory
    // bounds are a recorded no-claim.
    assert!(
        worst_h_dev <= 0.02 * h_scale,
        "reduction H-error {worst_h_dev:.3e} above envelope ({h_scale:.3e} peak H)"
    );
    println!(
        "{{\"suite\":\"fs-phs\",\"case\":\"reduction-h-error\",\"realized\":{worst_h_dev:.3e},\"peak_h\":{h_scale:.3e},\"verdict\":\"pass\"}}"
    );
}

/// Gradient of a (known-quadratic) reduced system via its Storage —
/// helper for the impedance assembly above.
fn red_gradient(sys: &PortHamiltonian, x: &[f64], out: &mut [f64]) {
    // PortHamiltonian doesn't expose storage directly; use output-free
    // probing: gradient = d/dx H at x by central differences would be
    // inexact — instead use the public output() path? The cleanest
    // honest route: H is quadratic, so grad_i = H(x + e_i) - H(x - e_i)
    // over 2 is EXACT for quadratic H with unit steps scaled small
    // enough to avoid roundoff — use symmetric difference with h = 1.0
    // exactness of quadratics: grad(x) . e_i = [H(x + h e_i) - H(x - h
    // e_i)] / (2h) exactly for ANY h on a quadratic.
    let n = x.len();
    for i in 0..n {
        let mut xp = x.to_vec();
        let mut xm = x.to_vec();
        xp[i] += 1.0;
        xm[i] -= 1.0;
        out[i] = 0.5 * (sys.hamiltonian(&xp) - sys.hamiltonian(&xm));
    }
}

/// Reduction linearity probe at TINY gradient scales: a nonlinear
/// (Duffing) storage whose q-row gradients sit far below any absolute
/// floor must still REFUSE quadratic-only reduction, even with an O(1)
/// momentum row alongside (the mixed-scale masking case); a quadratic
/// system at the same tiny scale must still reduce.
#[test]
fn reduction_refuses_tiny_scale_nonlinear_storage_and_admits_tiny_quadratic() {
    let identity = vec![1.0, 0.0, 0.0, 1.0];
    let duffing = fs_phs::duffing_oscillator(1.0, 1.0e-10, 1.0e-9, 0.0).expect("duffing");
    assert!(matches!(
        fs_phs::reduce_galerkin(&duffing, &identity, 2),
        Err(fs_phs::PhsError::Dimension { .. })
    ));
    let msd = fs_phs::mass_spring_damper(1.0, 1.0e-10, 0.0).expect("msd");
    let reduced = fs_phs::reduce_galerkin(&msd, &identity, 2).expect("tiny quadratic reduces");
    assert_eq!(reduced.state_dim(), 2);
}

#[test]
fn compact_radiation_flanged_resists_more_than_unflanged() {
    let (ru, xu) = compact_radiation_impedance(1.2, 343.0, 0.02, 2.0e3, MouthFlange::Unflanged)
        .expect("unflanged");
    let (rf, xf) = compact_radiation_impedance(1.2, 343.0, 0.02, 2.0e3, MouthFlange::Flanged)
        .expect("flanged");
    assert!(ru > 0.0 && rf > ru, "flanged R {rf} vs unflanged {ru}");
    assert!(xu < 0.0 && xf < xu, "flanged mass load {xf} vs {xu}");
    let a = 0.02;
    let omega = 2.0e3;
    let area = core::f64::consts::PI * a * a;
    let l_end = -xu / omega;
    let want = 1.2 * 0.6133 * a / area;
    assert!(
        (l_end - want).abs() < 1.0e-12 * want,
        "unflanged X must be the Levine–Schwinger mass ({l_end} vs {want})"
    );
    assert!(compact_radiation_impedance(1.2, 343.0, 0.2, 2.0e4, MouthFlange::Flanged).is_err());
}

#[test]
fn radiating_helmholtz_dissipates_stored_energy() {
    let baffled = NeckEnds {
        inner: MouthFlange::Flanged,
        outer: MouthFlange::Flanged,
    };
    let sys = helmholtz_resonator_radiating(0.002, 0.012, 0.03, 1.2, 343.0, baffled, 0.0)
        .expect("radiating");
    let mut x = vec![1.0e-6, 0.0];
    let h0 = sys.hamiltonian(&x);
    for _ in 0..4000 {
        x = step(&sys, &x, &[0.0], 5.0e-5).expect("step").x;
    }
    let h1 = sys.hamiltonian(&x);
    assert!(
        h1 < 0.85 * h0,
        "mouth radiation must drain H ({h1} vs {h0})"
    );
}

/// G2, DEF-09: both neck ends take their correction from the reactance of
/// the compact-radiation owner, and the lumped resonance equals the closed
/// form f_H = (c/2π) √(S / (V (L + δ_in + δ_out))) for every pair.
#[test]
fn helmholtz_closed_form_for_every_termination_pair() {
    let (volume, a, length, rho, c) = (0.0135, 0.043, 0.02, 1.2, 343.0);
    let declared = |f: MouthFlange| match f {
        MouthFlange::Unflanged => 0.6133 * a,
        MouthFlange::Flanged => 0.8216 * a,
    };
    for flange in [MouthFlange::Unflanged, MouthFlange::Flanged] {
        let delta = neck_end_correction(a, flange).expect("end correction");
        assert!(
            (delta / declared(flange) - 1.0).abs() < 1e-12,
            "{flange:?}: {delta}"
        );
    }
    let area = core::f64::consts::PI * a * a;
    for inner in [MouthFlange::Unflanged, MouthFlange::Flanged] {
        for outer in [MouthFlange::Unflanged, MouthFlange::Flanged] {
            let ends = NeckEnds { inner, outer };
            let omega = helmholtz_natural_frequency(volume, a, length, rho, c, ends).unwrap();
            let l_eff = length + declared(inner) + declared(outer);
            let closed = c * (area / (volume * l_eff)).sqrt();
            assert!(
                (omega / closed - 1.0).abs() < 1e-12,
                "{ends:?}: {omega} vs {closed}"
            );
        }
    }
    assert!(neck_end_correction(0.0, MouthFlange::Flanged).is_err());
}

/// G2, DEF-09: the radiating variant's damper is the declared OUTER end's
/// compact radiation resistance at ω₀ plus the supplied neck resistance; a
/// `ka > 1` mouth refuses instead of being swallowed.
#[test]
fn radiating_helmholtz_uses_the_declared_outer_end() {
    let (volume, a, length, rho, c) = (0.002, 0.012, 0.03, 1.2, 343.0);
    for outer in [MouthFlange::Unflanged, MouthFlange::Flanged] {
        let ends = NeckEnds {
            inner: MouthFlange::Flanged,
            outer,
        };
        let omega = helmholtz_natural_frequency(volume, a, length, rho, c, ends).unwrap();
        let (r_rad, _) = compact_radiation_impedance(rho, c, a, omega, outer).unwrap();
        let neck = 3.0e4;
        let sys = helmholtz_resonator_radiating(volume, a, length, rho, c, ends, neck).unwrap();
        // mass_spring_damper: R = diag(0, r) on (volume displacement, momentum).
        let r = sys.structure().1[3];
        assert!(
            (r / (r_rad + neck) - 1.0).abs() < 1e-12,
            "{outer:?}: {r} vs {r_rad} + {neck}"
        );
        let lossless = helmholtz_resonator(volume, a, length, rho, c, 0.0, ends).unwrap();
        assert_eq!(lossless.structure().1[3], 0.0);
    }
    let wide = NeckEnds {
        inner: MouthFlange::Flanged,
        outer: MouthFlange::Unflanged,
    };
    assert!(helmholtz_resonator_radiating(1e-6, 0.2, 0.0, rho, c, wide, 0.0).is_err());
    assert!(helmholtz_resonator_radiating(volume, a, length, rho, c, wide, -1.0).is_err());
}

#[test]
fn series_flow_cavities_add_pressure() {
    let one = helmholtz_resonator_flow(0.01, 0.02, 0.03, 1.2, 343.0, 0.0, ENDS).expect("one");
    let series = series_impedance_ports(
        helmholtz_resonator_flow(0.01, 0.02, 0.03, 1.2, 343.0, 0.0, ENDS).expect("a"),
        helmholtz_resonator_flow(0.01, 0.02, 0.03, 1.2, 343.0, 0.0, ENDS).expect("b"),
    )
    .expect("series");
    let dt = 1.0e-5;
    let mut x1 = vec![0.0, 0.0];
    let mut xs = vec![0.0; 4];
    for _ in 0..30 {
        x1 = step(&one, &x1, &[1.0e-4], dt).expect("1").x;
        xs = step(&series, &xs, &[1.0e-4], dt).expect("s").x;
    }
    let p1 = one.output(&x1)[0];
    let ps = series.output(&xs)[0];
    assert!(p1 > 0.0);
    assert!(
        (ps / p1 - 2.0).abs() < 0.05,
        "series impedances must add pressures ({ps} vs 2*{p1})"
    );
    assert!(matches!(
        series_impedance_ports(mass_spring_damper(0.01, 10.0, 0.0).expect("a"), {
            let q = vec![10.0, 0.0, 0.0, 100.0];
            PortHamiltonian::new(
                2,
                2,
                vec![0.0, 1.0, -1.0, 0.0],
                vec![0.0; 4],
                vec![0.0, 1.0, 0.0, 1.0],
                Box::new(QuadraticStorage::new(q, 2).expect("q")),
            )
            .expect("two-port")
        },),
        Err(PhsError::BadPortPairing)
    ));
}

#[test]
fn stick_slip_on_a_modal_string_locks_the_bow() {
    assert!(regularized_coulomb(0.4, 1.0, 1.0, 0.01) < 0.0);
    assert!(
        (regularized_coulomb(0.4, 1.0, 0.3, 0.02) + regularized_coulomb(0.4, 1.0, -0.3, 0.02))
            .abs()
            < 1.0e-15
    );

    // 1-DOF slider: stick when |k q| < μN, then slip. Soft enough
    // that a laboratory bow force actually holds.
    let slider = mass_spring_damper(0.02, 80.0, 0.05).expect("slider");
    let v_bow = 0.08;
    let dt = 1.0e-4;
    let mut x = vec![0.0, 0.0];
    let mut stuck = 0usize;
    let mut seen = 0usize;
    let mut slips = 0usize;
    let mut last_stuck = true;
    for i in 0..8_000 {
        let v = slider.output(&x)[0];
        let f = regularized_coulomb(0.5, 4.0, v - v_bow, 0.003);
        x = step(&slider, &x, &[f], dt).expect("step").x;
        if i > 2_000 {
            seen += 1;
            let holding = (v - v_bow).abs() < 0.02;
            if holding {
                stuck += 1;
            } else if last_stuck {
                slips += 1;
            }
            last_stuck = holding;
        }
    }
    let frac = stuck as f64 / seen as f64;
    assert!(
        frac > 0.15 && frac < 0.98,
        "Coulomb port must stick a Helmholtz-like fraction of the cycle (stuck {frac})"
    );
    assert!(slips >= 1, "stick-slip must break at least once");

    // Same port on a modal string bowed at 1/4: even modes are silent
    // in a linear pluck at that point? No — sin(n π/4) is 1 at n=2.
    // The nonlinear force just has to put energy into mode 2.
    let omega1 = 2.0 * core::f64::consts::PI * 40.0;
    let omegas: Vec<f64> = (1..=4).map(|n| omega1 * f64::from(n)).collect();
    let zetas = vec![0.004; 4];
    let drive: Vec<f64> = (1..=4)
        .map(|n| fs_math::det::sin(f64::from(n) * core::f64::consts::PI * 0.25))
        .collect();
    let string = modal_bank(&omegas, &zetas, &drive).expect("string");
    let mut xs = vec![0.0; 8];
    for _ in 0..4_000 {
        let v = string.output(&xs)[0];
        let f = regularized_coulomb(0.6, 8.0, v - 0.05, 0.004);
        xs = step(&string, &xs, &[f], 5.0e-5).expect("string").x;
    }
    let e1 = f64::midpoint(xs[1] * xs[1], omegas[0] * omegas[0] * xs[0] * xs[0]);
    let e2 = f64::midpoint(xs[3] * xs[3], omegas[1] * omegas[1] * xs[2] * xs[2]);
    assert!(
        e1 > 0.0 && e2 > 0.05 * e1,
        "even string mode from friction ({e2} vs {e1})"
    );
}

#[test]
fn terminated_ladder_radiates_while_lossless_holds() {
    let live = lc_ladder(6, 1.0e-3, 2.0e-6).expect("live");
    let load = lc_ladder_terminated(6, 1.0e-3, 2.0e-6, 8.0).expect("load");
    let mut xl = vec![0.0; 12];
    let mut xd = vec![0.0; 12];
    xl[0] = 1.0e-4;
    xd[0] = 1.0e-4;
    let h0 = live.hamiltonian(&xl);
    let dt = 2.0e-5;
    for _ in 0..2500 {
        xl = step(&live, &xl, &[0.0], dt).expect("live").x;
        xd = step(&load, &xd, &[0.0], dt).expect("load").x;
    }
    let hl = live.hamiltonian(&xl);
    let hd = load.hamiltonian(&xd);
    assert!(
        (hl - h0).abs() <= 1.0e-8 * h0.abs().max(1.0e-18),
        "lossless ladder must hold H ({hl} vs {h0})"
    );
    assert!(
        hd < 0.5 * h0,
        "terminated ladder must radiate ({hd} vs {h0})"
    );
    assert!(lc_ladder_terminated(6, 1.0e-3, 2.0e-6, -1.0).is_err());
}

#[test]
fn common_effort_capacitor_shares_pressure() {
    let c = common_effort_capacitor(2.0e-8).expect("C");
    let mut x = vec![0.0];
    x = step(&c, &x, &[1.0e-4, 2.0e-4], 1.0e-4).expect("step").x;
    let y = c.output(&x);
    assert_eq!(y.len(), 2);
    assert!((y[0] - y[1]).abs() < 1.0e-15, "ports must share p ({y:?})");
    assert!(y[0] > 0.0, "injected volume must raise pressure");
    assert!(common_effort_capacitor(0.0).is_err());
}

#[test]
fn kirchhoff_parallel_splits_flow_at_common_pressure() {
    let a = helmholtz_resonator_flow(0.01, 0.02, 0.03, 1.2, 343.0, 0.0, ENDS).expect("a");
    let b = helmholtz_resonator_flow(0.01, 0.02, 0.03, 1.2, 343.0, 0.0, ENDS).expect("b");
    let xa = vec![0.0, 0.0];
    let xb = vec![0.0, 0.0];
    let u_ext = 2.0e-4;
    let (ra, rb) = kirchhoff_parallel_step(&a, &xa, &b, &xb, u_ext, 1.0e-4).expect("join");
    assert!(
        (ra.y[0] - rb.y[0]).abs() < 1.0e-8 * (1.0 + ra.y[0].abs()),
        "Kirchhoff must share pressure ({:?} vs {:?})",
        ra.y[0],
        rb.y[0]
    );
    // Identical branches take half the flow; one cavity at U_ext/2
    // must reprint the same pressure.
    let solo = step(&a, &xa, &[0.5 * u_ext], 1.0e-4).expect("solo");
    assert!((ra.y[0] - solo.y[0]).abs() < 1.0e-8 * (1.0 + solo.y[0].abs()));
}

#[test]
fn common_effort_dirac_is_the_kirchhoff_dae() {
    let a = helmholtz_resonator_flow(0.01, 0.02, 0.03, 1.2, 343.0, 0.0, ENDS).expect("a");
    let b = helmholtz_resonator_flow(0.01, 0.02, 0.03, 1.2, 343.0, 0.0, ENDS).expect("b");
    let sys = common_effort_dirac(
        helmholtz_resonator_flow(0.01, 0.02, 0.03, 1.2, 343.0, 0.0, ENDS).expect("a2"),
        helmholtz_resonator_flow(0.01, 0.02, 0.03, 1.2, 343.0, 0.0, ENDS).expect("b2"),
    )
    .expect("dirac");
    assert_eq!(sys.state_dim(), 5);
    assert_eq!(sys.differential_dim(), 4);
    assert_eq!(sys.port_dim(), 1);
    let n = sys.state_dim();
    let j = sys.dirac_j();
    for i in 0..n {
        for k in 0..n {
            assert!(
                (j[i * n + k] + j[k * n + i]).abs() < 1.0e-14,
                "composite J must be skew at ({i},{k})"
            );
        }
    }
    let u_ext = 2.0e-4;
    let dt = 1.0e-4;
    let rec = step_descriptor(&sys, &[0.0; 5], &[u_ext], dt).expect("descriptor step");
    assert_eq!(rec.x.len(), 5);
    let xa = vec![0.0, 0.0];
    let xb = vec![0.0, 0.0];
    let (ra, rb) = kirchhoff_parallel_step(&a, &xa, &b, &xb, u_ext, dt).expect("split");
    assert!(
        (rec.y[0] - ra.y[0]).abs() < 1.0e-6 * (1.0 + ra.y[0].abs()),
        "descriptor pressure {} must reprint the Newton split {}",
        rec.y[0],
        ra.y[0]
    );
    assert!((ra.y[0] - rb.y[0]).abs() < 1.0e-8 * (1.0 + ra.y[0].abs()));
    let e_a = a.output(&rec.x[..2]);
    let e_b = b.output(&rec.x[2..4]);
    assert!(
        (e_a[0] - e_b[0]).abs() < 1.0e-6 * (1.0 + e_a[0].abs()),
        "algebraic row must enforce p_a = p_b ({e_a:?} vs {e_b:?})"
    );
    assert!(common_effort_dirac(a, common_effort_capacitor(1.0e-8).expect("two-port")).is_err());
}

#[test]
fn kirchhoff_star_of_three_flow_cavities_splits_volume() {
    let mk = || helmholtz_resonator_flow(0.01, 0.02, 0.03, 1.2, 343.0, 0.0, ENDS).expect("cav");
    let sys = common_effort_star(vec![mk(), mk(), mk()]).expect("star");
    assert_eq!(sys.state_dim(), 2 * 3 + 2);
    assert_eq!(sys.differential_dim(), 6);
    let rec = step_descriptor(&sys, &vec![0.0; sys.state_dim()], &[3.0e-4], 1.0e-4).expect("step");
    let solo = step(&mk(), &[0.0, 0.0], &[1.0e-4], 1.0e-4).expect("solo");
    assert!(
        (rec.y[0] - solo.y[0]).abs() < 1.0e-6 * (1.0 + solo.y[0].abs()),
        "identical branches must reprint the 1/3 flow pressure ({} vs {})",
        rec.y[0],
        solo.y[0]
    );
}

#[test]
fn transformer_joins_a_mass_to_a_compliance() {
    let mass = mass_spring_damper(0.02, 0.0, 0.0).expect("mass");
    let cav = helmholtz_resonator_flow(0.01, 0.02, 0.03, 1.2, 343.0, 0.0, ENDS).expect("cav");
    let sys = transformer(mass, cav, 0, 0, 4.0e-4).expect("area");
    assert_eq!(sys.port_dim(), 0);
    let mut x = vec![0.0; sys.state_dim()];
    x[0] = 1.0e-4;
    let h0 = sys.hamiltonian(&x);
    let rec = step(&sys, &x, &[], 1.0e-4).expect("closed step");
    assert!(
        (rec.delta_h).abs() <= 1.0e-9 * h0.abs().max(1.0e-18),
        "lossless transformer must hold H (ΔH={}, H0={h0})",
        rec.delta_h
    );
}

#[test]
fn moving_end_waveguide_dirac_joins_a_mass() {
    let string = moving_end_waveguide(2, 0.65, 70.0, 5.0e-3, &[0.0, 0.0]).expect("string");
    let y0 = string.output(&vec![0.0; string.state_dim()]);
    assert_eq!(y0.len(), 1);
    let mass = mass_spring_damper(0.05, 2.0e4, 0.0).expect("bridge mass");
    let joined = common_flow_dirac(string, mass).expect("1-junction");
    let rec = step_descriptor(&joined, &vec![0.0; joined.state_dim()], &[1.0], 1.0e-5)
        .expect("join step");
    assert!(rec.y[0].is_finite());
    assert!(rec.x.iter().any(|v| v.abs() > 0.0));
}

#[test]
fn three_phs_string_plate_cavity_is_a_dirac_star_plus_transformer() {
    let string = moving_end_waveguide(1, 0.65, 70.0, 5.0e-3, &[0.0]).expect("string");
    let plate = modal_bank_ports(&[800.0], &[0.0], &[&[2.0], &[0.02]]).expect("plate");
    let cav = helmholtz_resonator_flow(0.002, 0.01, 0.02, 1.2, 343.0, 0.0, ENDS).expect("cav");
    let plate_cav = transformer(plate, cav, 1, 0, 1.0).expect("area in G");
    assert_eq!(plate_cav.port_dim(), 1);
    let sys = common_flow_dirac(string, plate_cav).expect("three-pHS");
    assert_eq!(sys.port_dim(), 1);
    let rec = step_descriptor(&sys, &vec![0.0; sys.state_dim()], &[0.5], 2.0e-5).expect("step");
    assert!(rec.y[0].is_finite());
    assert!(rec.solver_residual.is_finite());
}

#[test]
fn join_port_keeps_the_leftover_and_holds_energy_when_closed() {
    let mass = mass_spring_damper(0.02, 80.0, 0.0).expect("mass");
    let spring = mass_spring_damper(0.03, 120.0, 0.0).expect("spring");
    let closed = join_port(mass, spring, 0, 0).expect("closed 1-junction");
    assert_eq!(closed.port_dim(), 0);
    let mut x = vec![0.0; closed.state_dim()];
    x[0] = 1.0e-4;
    let h0 = closed.hamiltonian(&x);
    let rec = step_descriptor(&closed, &x, &[], 1.0e-4).expect("closed step");
    assert!(
        (closed.hamiltonian(&rec.x) - h0).abs() <= 1.0e-8 * (1.0 + h0.abs()),
        "closed join_port must hold H"
    );
    let two = modal_bank_ports(&[40.0], &[0.0], &[&[1.0], &[0.5]]).expect("two-port");
    let load = mass_spring_damper(0.01, 50.0, 0.0).expect("load");
    let open = join_port(two, load, 0, 0).expect("leftover");
    assert_eq!(open.port_dim(), 1);
    let rec = step_descriptor(&open, &vec![0.0; open.state_dim()], &[0.2], 1.0e-4).expect("drive");
    assert!(rec.y[0].is_finite());
    assert!(
        join_port(
            mass_spring_damper(0.02, 80.0, 0.0).expect("a"),
            mass_spring_damper(0.03, 120.0, 0.0).expect("b"),
            1,
            0,
        )
        .is_err()
    );
}

#[test]
fn acoustic_cylinder_rings_at_the_quarter_wave() {
    let l = 0.34;
    let c = 343.0;
    let sys = acoustic_cylinder(l, 0.012, 1.2, c, 8, false, 1).expect("closed");
    let dt = 1.0 / 8_000.0;
    let mut x = vec![0.0; sys.state_dim()];
    let mut p = Vec::new();
    for i in 0..640 {
        let u = if i < 16 {
            2.0e-5 * (core::f64::consts::PI * f64::from(i) / 16.0).sin()
        } else {
            0.0
        };
        let rec = step(&sys, &x, &[u], dt).expect("step");
        p.push(rec.y[0]);
        x = rec.x;
    }
    // Current drive into the first compliance + a lossless last
    // inertance is the quarter-wave (open-mouth / stop) family,
    // period 4L/c. Half-wave closed-closed would need U=0 at both
    // ends, which this Cauer form does not impose.
    let want = 4.0 * l / c;
    let got = dominant_zero_period(&p, dt);
    assert!(
        (got - want).abs() / want < 0.15,
        "cylinder period {got} vs 4L/c {want}"
    );
    assert!(acoustic_cylinder(l, 0.012, 1.2, c, 1, false, 1).is_err());
    let two = acoustic_cylinder(l, 0.012, 1.2, c, 8, false, 2).expect("two inlets");
    assert_eq!(two.port_dim(), 2);
}

#[test]
fn open_cylinder_rings_at_the_corrected_quarter_wave() {
    let l = 0.20;
    let a = 0.025;
    let c = 343.0;
    let closed = acoustic_cylinder(l, a, 1.2, c, 8, false, 1).expect("closed");
    let open = acoustic_cylinder(l, a, 1.2, c, 8, true, 1).expect("open");
    let dt = 1.0 / 48_000.0;
    let ring = |sys: &PortHamiltonian| {
        let mut x = vec![0.0; sys.state_dim()];
        let mut p = Vec::new();
        for i in 0..2400 {
            let u = if i < 48 {
                2.0e-5 * (core::f64::consts::PI * f64::from(i) / 48.0).sin()
            } else {
                0.0
            };
            let rec = step(sys, &x, &[u], dt).expect("step");
            p.push(rec.y[0]);
            x = rec.x;
        }
        dominant_zero_period(&p, dt)
    };
    let t_closed = ring(&closed);
    let t_open = ring(&open);
    let raw = 4.0 * l / c;
    let corrected = 4.0 * (l + 0.6133 * a) / c;
    assert!(
        t_open > t_closed,
        "mouth mass must lengthen the period ({t_open} vs {t_closed})"
    );
    assert!(
        (t_open - corrected).abs() < (t_open - raw).abs(),
        "open period {t_open} must sit nearer 4(L+0.6133a)/c {corrected} than 4L/c {raw}"
    );
    assert!(
        (t_closed - raw).abs() / raw < 0.15,
        "closed Cauer must stay in the 4L/c band ({t_closed} vs {raw})"
    );
}

#[test]
fn flanged_cylinder_adds_the_baffle_mass() {
    let l = 0.20;
    let a = 0.025;
    let c = 343.0;
    let sections = [AcousticSection {
        length: l,
        radius: a,
        outlet_radius: a,
        cells: 8,
    }];
    let unflanged = acoustic_chain(&sections, 1.2, c, true, 1, &[], None).expect("unflanged");
    let flanged = acoustic_chain_mouth(&sections, 1.2, c, Some(MouthFlange::Flanged), 1, &[], None)
        .expect("flanged");
    let n = unflanged.state_dim();
    let last = 2 * 8 - 1;
    let (_, r_u, _) = unflanged.structure();
    let (_, r_f, _) = flanged.structure();
    assert!(
        r_f[last * n + last] > r_u[last * n + last],
        "flanged Re Z_rad is twice the unflanged compact fit"
    );
    let last_l = |sys: &PortHamiltonian| {
        let mut x = vec![0.0; sys.state_dim()];
        x[last] = 1.0;
        0.5 / sys.hamiltonian(&x)
    };
    let l_u = last_l(&unflanged);
    let l_f = last_l(&flanged);
    let area = core::f64::consts::PI * a * a;
    let extra = 1.2 * (0.8216 - 0.6133) * a / area;
    assert!(
        (l_f - l_u - extra).abs() < 1.0e-9 * extra.max(l_u),
        "flanged mass must add ρ·0.2083·a/A ({l_f} vs {l_u} + {extra})"
    );
}

#[test]
fn baffled_piston_sits_on_the_rayleigh_mass() {
    let a = 0.02;
    let rho = 1.2;
    let c = 343.0;
    let omega = 800.0;
    let (rr, xx) = baffled_piston_impedance(rho, c, a, omega).expect("piston");
    let area = core::f64::consts::PI * a * a;
    let z0 = rho * c / area;
    let ka = omega / c * a;
    assert!(rr > 0.0 && xx < 0.0);
    let l_end = -xx / omega;
    let want = rho * 8.0 * a / (3.0 * core::f64::consts::PI) / area;
    assert!(
        (l_end - want).abs() < 0.15 * want,
        "low-ka piston mass ({l_end} vs {want})"
    );
    assert!(
        (rr / z0 - 0.5 * ka * ka).abs() < 0.25 * (0.5 * ka * ka).max(1.0e-6),
        "low-ka piston R/Z0"
    );
}

/// G2: analytic closed-form values, small-ka coefficients and high-ka limit.
#[test]
fn piston_closed_form_certified() {
    let start = std::time::Instant::now();
    let (rho, c, a) = (1.2, 343.0, 0.02);
    let z0 = rho * c / (core::f64::consts::PI * a * a);
    for (ka, r, x) in [
        (0.5, 0.119898828510133, -0.3969146724038888),
        (5.0, 0.9913054507662277, -0.17836649841890762),
        (100.0, 1.0005430453818238, -0.006519375112490656),
    ] {
        let (rr, xx) = baffled_piston_impedance(rho, c, a, ka * c / a).unwrap();
        assert!((rr / z0 / r - 1.0).abs() <= 1e-13, "R at ka={ka}");
        assert!((xx / z0 / x - 1.0).abs() <= 1e-13, "X at ka={ka}");
    }
    let ka = 1e-3;
    let (r, x) = baffled_piston_impedance(rho, c, a, ka * c / a).unwrap();
    let r = r / z0;
    let x = x / z0;
    let leading_x = -8.0 * ka / (3.0 * core::f64::consts::PI);
    let second_x = leading_x * (1.0 - 4.0 * ka * ka / 15.0);
    assert!((r - 0.5 * ka * ka).abs() < 1e-12);
    // Independent 180-decimal defining-series evaluation at ka=1e-3.
    assert!((x - (-0.0008488261368031041)).abs() < 1e-12);
    assert!((x - second_x).abs() < 1e-12);
    // The bead's leading-reactance-only 1e-12 band at ka=1e-3 is
    // mathematically inconsistent: retain the exact cubic remainder.
    assert!((x - leading_x).abs() > 1e-12);
    // H1(2ka)/ka = alpha*ka*(1 - 4ka²/15 + 16ka⁴/525 - ...).
    // At ka=1e-3 these terms decrease strictly. The alternating-series
    // remainder gives 0 < X+alpha*ka <= alpha*ka*4ka²/15.
    // The final 1e-18 allows binary64 rounding of X and the leading term.
    let remainder_bound = -leading_x * 4.0 * ka * ka / 15.0;
    assert!(x > leading_x && x - leading_x <= remainder_bound + 1e-18);
    assert!(((x - leading_x) / (-leading_x * 4.0 * ka * ka / 15.0) - 1.0).abs() < 2e-7);
    let (r_hi, x_hi) = baffled_piston_impedance(rho, c, a, 1e6 * c / a).unwrap();
    assert!((r_hi / z0 - 1.0).abs() < 1e-9);
    assert!((x_hi / z0).abs() < 1e-6);
    println!(
        "{{\"case\":\"piston_closed_form_certified\",\"inputs\":\"analytic Bessel-Struve; 180-decimal reference\",\"observed\":{},\"oracle\":\"O(ka^3) reactance remainder\",\"tol\":1e-12,\"verdict\":\"pass\",\"elapsed_ms\":{}}}",
        (x - second_x).abs(),
        start.elapsed().as_millis()
    );
}

/// G0: no defaults, no silent underflow/overflow, every physical input checked.
#[test]
fn piston_closed_form_refuses_invalid_parameters() {
    let valid = [1.2, 343.0, 0.02, 800.0];
    for index in 0..4 {
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut p = valid;
            p[index] = bad;
            assert!(baffled_piston_impedance(p[0], p[1], p[2], p[3]).is_err());
        }
    }
    assert!(baffled_piston_impedance(1.2, 343.0, 1e-300, 800.0).is_err());
    assert!(baffled_piston_impedance(1.2, 343.0, 1e300, 800.0).is_err());
}

#[test]
fn open_tap_raises_the_waveguide_frequency() {
    let l = 0.34;
    let c = 343.0;
    let plain = acoustic_waveguide(l, 0.012, 1.2, c, 8, false, 1, &[]).expect("plain");
    let vented = acoustic_waveguide(
        l,
        0.012,
        1.2,
        c,
        8,
        false,
        1,
        &[AcousticTap {
            station: 0.24,
            neck_length: 0.003,
            neck_radius: 0.003,
            open_fraction: 1.0,
        }],
    )
    .expect("vented");
    let dt = 1.0 / 8_000.0;
    let ring = |sys: &PortHamiltonian| {
        let mut x = vec![0.0; sys.state_dim()];
        let mut p = Vec::new();
        for i in 0..640 {
            let u = if i < 16 {
                2.0e-5 * (core::f64::consts::PI * f64::from(i) / 16.0).sin()
            } else {
                0.0
            };
            let rec = step(sys, &x, &[u], dt).expect("step");
            p.push(rec.y[0]);
            x = rec.x;
        }
        dominant_zero_period(&p, dt)
    };
    let t0 = ring(&plain);
    let t1 = ring(&vented);
    assert!(
        t1 < t0 * 0.98,
        "an open side branch must shorten the period ({t1} vs {t0})"
    );
}

#[test]
fn side_hole_inner_length_shortens_on_a_finite_bore() {
    let b = 1.5e-3;
    let isolated = side_hole_inner_length(b, 0.0);
    let disc = 8.0 / (3.0 * core::f64::consts::PI) * b;
    assert!((isolated - disc).abs() < 1.0e-15 * disc);
    let on_bore = side_hole_inner_length(b, 2.0e-3);
    assert!(
        on_bore < 0.6 * isolated,
        "Dalmont d=0.75 must cut the isolated disc ({on_bore} vs {isolated})"
    );
    let t = side_hole_neck_length(1.7e-3, b, 2.0e-3);
    assert!((t - (1.7e-3 + on_bore + 0.8216 * b)).abs() < 1.0e-15);
    let ts = side_hole_series_length(b, 2.0e-3);
    assert!(ts < 0.0 && ts > -b);
    #[allow(clippy::float_cmp)] // EXACT zero-return pin (never weakened for a lint)
    {
        assert_eq!(side_hole_series_length(b, 0.0), 0.0);
    }
    let a = 2.0e-3;
    let near = side_hole_mutual_length(b, b, a, a);
    let far = side_hole_mutual_length(b, b, a, 20.0 * a);
    assert!(near < 0.0 && near.abs() < ts.abs());
    assert!(
        far.abs() < 1.0e-6 * near.abs(),
        "mutual series must vanish at s/a ≫ 1 ({far} vs {near})"
    );
    #[allow(clippy::float_cmp)] // EXACT zero-return pin (never weakened for a lint)
    {
        assert_eq!(side_hole_mutual_length(b, b, a, 0.0), 0.0);
    }
}

#[test]
fn viscothermal_tap_damps_more_than_the_inviscid_vent() {
    let l = 0.34;
    let c = 343.0;
    let tap = [AcousticTap {
        station: 0.24,
        neck_length: 0.003,
        neck_radius: 0.0015,
        open_fraction: 1.0,
    }];
    let sections = [AcousticSection {
        length: l,
        radius: 0.012,
        outlet_radius: 0.012,
        cells: 8,
    }];
    let pin = ViscothermalPin {
        dynamic_viscosity: 1.8e-5,
        gamma: 1.4,
        prandtl: 0.71,
        foster_branches: 0,
    };
    let inviscid = acoustic_chain(&sections, 1.2, c, false, 1, &tap, None).expect("inviscid vent");
    let lossy = acoustic_chain(&sections, 1.2, c, false, 1, &tap, Some(&pin)).expect("lossy vent");
    let dt = 1.0 / 8_000.0;
    let ring = |sys: &PortHamiltonian| {
        let mut x = vec![0.0; sys.state_dim()];
        let mut p = Vec::new();
        for i in 0..640 {
            let u = if i < 16 {
                2.0e-5 * (core::f64::consts::PI * f64::from(i) / 16.0).sin()
            } else {
                0.0
            };
            let rec = step(sys, &x, &[u], dt).expect("step");
            p.push(rec.y[0]);
            x = rec.x;
        }
        p
    };
    let tail = |p: &[f64]| {
        let t = &p[p.len() * 3 / 4..];
        (t.iter().map(|x| x * x).sum::<f64>() / t.len() as f64).sqrt()
    };
    let e_inv = tail(&ring(&inviscid));
    let e_lossy = tail(&ring(&lossy));
    assert!(
        e_lossy < e_inv * 0.9,
        "a lossy neck must damp the vented line ({e_lossy} vs {e_inv})"
    );
}

#[test]
fn chimney_foster_adds_neck_states() {
    let l = 0.34;
    let c = 343.0;
    let tap = [AcousticTap {
        station: 0.24,
        neck_length: 0.003,
        neck_radius: 0.0015,
        open_fraction: 1.0,
    }];
    let sections = [AcousticSection {
        length: l,
        radius: 0.012,
        outlet_radius: 0.012,
        cells: 6,
    }];
    let lumped = ViscothermalPin {
        dynamic_viscosity: 1.8e-5,
        gamma: 1.4,
        prandtl: 0.71,
        foster_branches: 0,
    };
    let foster = ViscothermalPin {
        foster_branches: 3,
        ..lumped
    };
    let pin = acoustic_chain(&sections, 1.2, c, false, 1, &tap, Some(&lumped)).expect("lumped");
    let spec = acoustic_chain(&sections, 1.2, c, false, 1, &tap, Some(&foster)).expect("foster");
    // 6 cells × 3 branches × 2 (series+thermal) plus 3 on the neck.
    assert_eq!(spec.state_dim(), pin.state_dim() + 6 * 3 * 2 + 3);
    let sealed = [AcousticTap {
        station: 0.24,
        neck_length: 0.02,
        neck_radius: 0.006,
        open_fraction: 0.0,
    }];
    let pad_l = acoustic_chain(&sections, 1.2, c, false, 1, &sealed, Some(&lumped)).expect("pad L");
    let pad_f = acoustic_chain(&sections, 1.2, c, false, 1, &sealed, Some(&foster)).expect("pad F");
    assert_eq!(
        pad_f.state_dim(),
        pad_l.state_dim() + 6 * 3 * 2 + 3,
        "a sealed pad mints thermal Foster, not chimney series"
    );
}

#[test]
fn long_ode_chimney_is_not_a_lumped_inductor() {
    let l = 0.34;
    let c = 343.0;
    let rho = 1.2;
    let sections = [AcousticSection {
        length: l,
        radius: 0.012,
        outlet_radius: 0.012,
        cells: 6,
    }];
    let long = [AcousticTap {
        station: 0.24,
        neck_length: 0.05,
        neck_radius: 0.004,
        open_fraction: 1.0,
    }];
    let short = [AcousticTap {
        station: 0.24,
        neck_length: 0.003,
        neck_radius: 0.004,
        open_fraction: 1.0,
    }];
    let plain = acoustic_chain(&sections, rho, c, false, 1, &[], None).expect("plain");
    let line = acoustic_chain(&sections, rho, c, false, 1, &long, None).expect("line");
    let lump = acoustic_chain(&sections, rho, c, false, 1, &short, None).expect("lumped");
    assert_eq!(
        line.state_dim(),
        plain.state_dim() + 5,
        "a long neck is a 2-cell LC shunt, not one inductor"
    );
    assert_eq!(
        lump.state_dim(),
        plain.state_dim() + 1,
        "a compact neck must stay one inductor"
    );
    let base = 2 * 6;
    let elem = |sys: &PortHamiltonian, i: usize| {
        let mut x = vec![0.0; sys.state_dim()];
        x[i] = 1.0;
        0.5 / sys.hamiltonian(&x)
    };
    let area = core::f64::consts::PI * 0.004 * 0.004;
    let ell = 0.05 + side_hole_inner_length(0.004, 0.012);
    let dx = ell / 2.0;
    let l_cell = rho * dx / area;
    let c_cell = area * dx / (rho * c * c);
    let l_rad = rho * 0.8216 * 0.004 / area;
    assert!(
        (elem(&line, base) - c_cell).abs() < 1.0e-9 * c_cell,
        "first chimney C must be the cell compliance"
    );
    assert!(
        (elem(&line, base + 1) - 0.5 * l_cell).abs() < 1.0e-9 * l_cell,
        "first chimney L must be the half-cell inlet inertance"
    );
    assert!(
        (elem(&line, base + 2) - c_cell).abs() < 1.0e-9 * c_cell,
        "second chimney C must be the cell compliance"
    );
    assert!(
        (elem(&line, base + 3) - l_cell).abs() < 1.0e-9 * l_cell,
        "interior chimney L must retain the full-cell inertance"
    );
    assert!(
        (elem(&line, base + 4) - (0.5 * l_cell + l_rad)).abs() < 1.0e-9 * (l_cell + l_rad),
        "last chimney flux must carry the flanged mass ({})",
        elem(&line, base + 4)
    );
    let total_inertance = elem(&line, base + 1) + elem(&line, base + 3)
        + elem(&line, base + 4) - l_rad;
    assert!((total_inertance - rho * ell / area).abs() < 1e-12 * total_inertance);
    let total_compliance = elem(&line, base) + elem(&line, base + 2);
    assert!((total_compliance - area * ell / (rho * c * c)).abs() < 1e-12 * total_compliance);
    let foster = ViscothermalPin {
        dynamic_viscosity: 1.8e-5,
        gamma: 1.4,
        prandtl: 0.71,
        foster_branches: 3,
    };
    let line_f = acoustic_chain(&sections, rho, c, false, 1, &long, Some(&foster)).expect("line F");
    let lump_f =
        acoustic_chain(&sections, rho, c, false, 1, &short, Some(&foster)).expect("lump F");
    assert_eq!(
        line_f.state_dim(),
        line.state_dim() + 6 * 3 * 2 + 5 * 3,
        "a line chimney mints three series and two thermal Foster networks"
    );
    assert_eq!(
        lump_f.state_dim(),
        lump.state_dim() + 6 * 3 * 2 + 3,
        "a compact neck must keep lumped Foster counts"
    );
}

#[test]
fn long_ode_chimney_on_a_cone_is_not_a_lumped_inductor() {
    let c = 343.0;
    let long = [AcousticTap {
        station: 0.4,
        neck_length: 0.05,
        neck_radius: 0.004,
        open_fraction: 1.0,
    }];
    let short = [AcousticTap {
        station: 0.4,
        neck_length: 0.003,
        neck_radius: 0.004,
        open_fraction: 1.0,
    }];
    let plain = spherical_cone(0.006, 0.018, 0.34, 1.2, c, 4, None, 1, &[], None).expect("plain");
    let line = spherical_cone(0.006, 0.018, 0.34, 1.2, c, 4, None, 1, &long, None).expect("line");
    let lump = spherical_cone(0.006, 0.018, 0.34, 1.2, c, 4, None, 1, &short, None).expect("lump");
    assert_eq!(
        line.state_dim(),
        plain.state_dim() + 5,
        "a long neck on a ψ-cone is the same 2-cell physical line"
    );
    assert_eq!(
        lump.state_dim(),
        plain.state_dim() + 1,
        "a compact neck on a cone must stay one inductor"
    );
    let halves = [
        AcousticSection {
            length: 0.17,
            radius: 0.006,
            outlet_radius: 0.010,
            cells: 2,
        },
        AcousticSection {
            length: 0.17,
            radius: 0.010,
            outlet_radius: 0.018,
            cells: 2,
        },
    ];
    let web_plain = acoustic_chain(&halves, 1.2, c, false, 1, &[], None).expect("web plain");
    let web_line = acoustic_chain(&halves, 1.2, c, false, 1, &long, None).expect("web line");
    assert_eq!(
        web_line.state_dim(),
        web_plain.state_dim() + 5,
        "a long neck on a broken-line horn is still the 2-cell shunt"
    );
}

#[test]
fn mouth_foster_is_not_the_pin_radiation_r() {
    let l = 0.34;
    let c = 343.0;
    let sections = [AcousticSection {
        length: l,
        radius: 0.012,
        outlet_radius: 0.012,
        cells: 6,
    }];
    let lumped = ViscothermalPin {
        dynamic_viscosity: 1.8e-5,
        gamma: 1.4,
        prandtl: 0.71,
        foster_branches: 0,
    };
    let foster = ViscothermalPin {
        foster_branches: 3,
        ..lumped
    };
    let pin = acoustic_chain(&sections, 1.2, c, true, 1, &[], Some(&lumped)).expect("pin R");
    let spec = acoustic_chain(&sections, 1.2, c, true, 1, &[], Some(&foster)).expect("Foster R");
    let closed = acoustic_chain(&sections, 1.2, c, false, 1, &[], Some(&foster)).expect("closed");
    assert_eq!(
        spec.state_dim(),
        pin.state_dim() + 6 * 3 * 2 + 3,
        "an open mouth mints Foster on Re Z_rad, plus bore series+thermal"
    );
    assert_eq!(
        closed.state_dim() + 3,
        spec.state_dim(),
        "a closed mouth must not mint radiation Foster"
    );
    let last = 2 * 6 - 1;
    let n_pin = pin.state_dim();
    let n_spec = spec.state_dim();
    let (_, r_pin, _) = pin.structure();
    let (_, r_spec, _) = spec.structure();
    assert!(
        (r_spec[last * n_spec + last] - r_pin[last * n_pin + last]).abs() > 1.0e-12,
        "Foster mouth R must not reprint the pin Re Z"
    );
    let dt = 1.0 / 8_000.0;
    let ring = |sys: &PortHamiltonian| {
        let mut x = vec![0.0; sys.state_dim()];
        let mut p = Vec::new();
        for i in 0..320 {
            let u = if i < 16 {
                2.0e-5 * (core::f64::consts::PI * f64::from(i) / 16.0).sin()
            } else {
                0.0
            };
            let rec = step(sys, &x, &[u], dt).expect("step");
            p.push(rec.y[0]);
            x = rec.x;
        }
        p
    };
    let err: f64 = ring(&pin)
        .iter()
        .zip(ring(&spec))
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(
        err > 1.0e-8,
        "mouth Foster must not reprint the pin radiation R ({err})"
    );
}

#[test]
fn locally_reacting_wall_is_not_a_rigid_bore() {
    let l = 0.34;
    let c = 343.0;
    let sections = [AcousticSection {
        length: l,
        radius: 0.012,
        outlet_radius: 0.012,
        cells: 6,
    }];
    let rigid = acoustic_chain(&sections, 1.2, c, false, 1, &[], None).expect("rigid");
    let soft = WallPin {
        surface_density: 1.5,
        stiffness_per_area: 2.0e5,
        resistance: 0.0,
    };
    let yielding = acoustic_chain_mouth_wall(&sections, 1.2, c, None, 1, &[], None, Some(&soft))
        .expect("wall");
    assert_eq!(
        yielding.state_dim(),
        rigid.state_dim() + 12,
        "a locally reacting wall is one LC pair per cell"
    );
    assert!(
        acoustic_chain_mouth_wall(
            &sections,
            1.2,
            c,
            None,
            1,
            &[],
            None,
            Some(&WallPin {
                surface_density: 0.0,
                stiffness_per_area: 2.0e5,
                resistance: 0.0,
            }),
        )
        .is_err(),
        "a zero-density wall pin must refuse"
    );
    let stiff = WallPin {
        surface_density: 20.0,
        stiffness_per_area: 1.0e10,
        resistance: 0.0,
    };
    let heavy = acoustic_chain_mouth_wall(&sections, 1.2, c, None, 1, &[], None, Some(&stiff))
        .expect("stiff");
    let dt = 1.0 / 8_000.0;
    let ring = |sys: &PortHamiltonian| {
        let mut x = vec![0.0; sys.state_dim()];
        let mut p = Vec::new();
        for i in 0..640 {
            let u = if i < 16 {
                2.0e-5 * (core::f64::consts::PI * f64::from(i) / 16.0).sin()
            } else {
                0.0
            };
            let rec = step(sys, &x, &[u], dt).expect("step");
            p.push(rec.y[0]);
            x = rec.x;
        }
        dominant_zero_period(&p, dt)
    };
    let t_r = ring(&rigid);
    let t_s = ring(&yielding);
    let t_h = ring(&heavy);
    assert!(
        (t_s - t_r).abs() / t_r > 0.05,
        "a soft wall must move the ringing period ({t_s} vs {t_r})"
    );
    assert!(
        (t_h - t_r).abs() / t_r < 0.05,
        "a stiff heavy wall must sit near the rigid period ({t_h} vs {t_r})"
    );
    let z = wall_specific_impedance(&soft, 1.0e3).expect("Z'");
    assert!(
        z.im < 0.0,
        "mass-like wall X must be negative under e^{{-iωt}}"
    );
    let y = wall_admittance_per_metre(
        &WallPin {
            resistance: 80.0,
            ..soft
        },
        0.012,
        1.0e3,
    )
    .expect("Y'");
    assert!(y.re > 0.0, "a resistive wall must add a passive shunt");
}

#[test]
fn pad_foster_is_not_the_lumped_thermal_g() {
    let l = 0.34;
    let c = 343.0;
    let sealed = [AcousticTap {
        station: 0.24,
        neck_length: 0.02,
        neck_radius: 0.006,
        open_fraction: 0.0,
    }];
    let sections = [AcousticSection {
        length: l,
        radius: 0.012,
        outlet_radius: 0.012,
        cells: 6,
    }];
    let lumped = ViscothermalPin {
        dynamic_viscosity: 1.8e-5,
        gamma: 1.4,
        prandtl: 0.71,
        foster_branches: 0,
    };
    let foster = ViscothermalPin {
        foster_branches: 3,
        ..lumped
    };
    let pin = acoustic_chain(&sections, 1.2, c, false, 1, &sealed, Some(&lumped)).expect("lumped");
    let spec = acoustic_chain(&sections, 1.2, c, false, 1, &sealed, Some(&foster)).expect("foster");
    assert_eq!(spec.state_dim(), pin.state_dim() + 6 * 3 * 2 + 3);
    let dt = 1.0 / 8_000.0;
    let ring = |sys: &PortHamiltonian| {
        let mut x = vec![0.0; sys.state_dim()];
        let mut p = Vec::new();
        for i in 0..320 {
            let u = if i < 16 {
                2.0e-5 * (core::f64::consts::PI * f64::from(i) / 16.0).sin()
            } else {
                0.0
            };
            let rec = step(sys, &x, &[u], dt).expect("step");
            p.push(rec.y[0]);
            x = rec.x;
        }
        p
    };
    let err: f64 = ring(&pin)
        .iter()
        .zip(ring(&spec))
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(
        err > 1.0e-8,
        "pad thermal Foster must not reprint lumped G ({err})"
    );
}

#[test]
fn closed_pad_is_the_tmm_cavity_compliance() {
    let l = 0.34;
    let c = 343.0;
    let sections = [AcousticSection {
        length: l,
        radius: 0.012,
        outlet_radius: 0.012,
        cells: 8,
    }];
    let pad = [AcousticTap {
        station: 0.24,
        neck_length: 0.02,
        neck_radius: 0.006,
        open_fraction: 0.0,
    }];
    let plain = acoustic_chain(&sections, 1.2, c, false, 1, &[], None).expect("plain");
    let sealed = acoustic_chain(&sections, 1.2, c, false, 1, &pad, None).expect("pad");
    assert_eq!(
        sealed.state_dim(),
        plain.state_dim(),
        "a closed pad must not add a neck inductor"
    );
    let dt = 1.0 / 8_000.0;
    let ring = |sys: &PortHamiltonian| {
        let mut x = vec![0.0; sys.state_dim()];
        let mut p = Vec::new();
        for i in 0..640 {
            let u = if i < 16 {
                2.0e-5 * (core::f64::consts::PI * f64::from(i) / 16.0).sin()
            } else {
                0.0
            };
            let rec = step(sys, &x, &[u], dt).expect("step");
            p.push(rec.y[0]);
            x = rec.x;
        }
        dominant_zero_period(&p, dt)
    };
    let t0 = ring(&plain);
    let t1 = ring(&sealed);
    assert!(
        t1 > t0 * 1.01,
        "extra cavity C must lengthen the period ({t1} vs {t0})"
    );
}

#[test]
fn half_vent_sits_between_open_and_closed() {
    let l = 0.34;
    let c = 343.0;
    let sections = [AcousticSection {
        length: l,
        radius: 0.012,
        outlet_radius: 0.012,
        cells: 8,
    }];
    let tap = |frac: f64| {
        [AcousticTap {
            station: 0.24,
            neck_length: 0.02,
            neck_radius: 0.006,
            open_fraction: frac,
        }]
    };
    let closed = acoustic_chain(&sections, 1.2, c, false, 1, &tap(0.0), None).expect("closed");
    let half = acoustic_chain(&sections, 1.2, c, false, 1, &tap(0.5), None).expect("half");
    let open = acoustic_chain(&sections, 1.2, c, false, 1, &tap(1.0), None).expect("open");
    assert_eq!(half.state_dim(), open.state_dim());
    assert_eq!(closed.state_dim() + 1, open.state_dim());
    let dt = 1.0 / 8_000.0;
    let ring = |sys: &PortHamiltonian| {
        let mut x = vec![0.0; sys.state_dim()];
        let mut p = Vec::new();
        for i in 0..640 {
            let u = if i < 16 {
                2.0e-5 * (core::f64::consts::PI * f64::from(i) / 16.0).sin()
            } else {
                0.0
            };
            let rec = step(sys, &x, &[u], dt).expect("step");
            p.push(rec.y[0]);
            x = rec.x;
        }
        dominant_zero_period(&p, dt)
    };
    let tc = ring(&closed);
    let th = ring(&half);
    let to = ring(&open);
    assert!(
        to < th && th < tc,
        "half-hole period must sit between open and closed ({to} < {th} < {tc})"
    );
}

#[test]
fn two_close_open_holes_are_not_two_far_open_holes() {
    let l = 0.34;
    let c = 343.0;
    let sections = [AcousticSection {
        length: l,
        radius: 0.012,
        outlet_radius: 0.012,
        cells: 10,
    }];
    let pair = |s0: f64, s1: f64| {
        [
            AcousticTap {
                station: s0,
                neck_length: 0.003,
                neck_radius: 0.004,
                open_fraction: 1.0,
            },
            AcousticTap {
                station: s1,
                neck_length: 0.003,
                neck_radius: 0.004,
                open_fraction: 1.0,
            },
        ]
    };
    let close =
        acoustic_chain(&sections, 1.2, c, false, 1, &pair(0.40, 0.44), None).expect("close");
    let far = acoustic_chain(&sections, 1.2, c, false, 1, &pair(0.20, 0.80), None).expect("far");
    assert_eq!(close.state_dim(), far.state_dim());
    let dt = 1.0 / 8_000.0;
    let ring = |sys: &PortHamiltonian| {
        let mut x = vec![0.0; sys.state_dim()];
        let mut p = Vec::new();
        for i in 0..480 {
            let u = if i < 16 {
                2.0e-5 * (core::f64::consts::PI * f64::from(i) / 16.0).sin()
            } else {
                0.0
            };
            let rec = step(sys, &x, &[u], dt).expect("step");
            p.push(rec.y[0]);
            x = rec.x;
        }
        p
    };
    let err: f64 = ring(&close)
        .iter()
        .zip(&ring(&far))
        .map(|(x, y)| (x - y).abs())
        .sum();
    assert!(err > 1.0e-8, "close and far hole pairs must not reprint");
}

#[test]
fn equal_radius_chain_matches_a_uniform_waveguide() {
    let l = 0.34;
    let c = 343.0;
    let one = acoustic_waveguide(l, 0.012, 1.2, c, 8, false, 1, &[]).expect("one");
    let two = acoustic_chain(
        &[
            AcousticSection {
                length: 0.17,
                radius: 0.012,
                outlet_radius: 0.012,
                cells: 4,
            },
            AcousticSection {
                length: 0.17,
                radius: 0.012,
                outlet_radius: 0.012,
                cells: 4,
            },
        ],
        1.2,
        c,
        false,
        1,
        &[],
        None,
    )
    .expect("two");
    assert_eq!(one.state_dim(), two.state_dim());
    let dt = 1.0 / 8_000.0;
    let mut x1 = vec![0.0; one.state_dim()];
    let mut x2 = vec![0.0; two.state_dim()];
    for i in 0..32 {
        let u = if i < 8 {
            2.0e-5 * (core::f64::consts::PI * f64::from(i) / 8.0).sin()
        } else {
            0.0
        };
        let a = step(&one, &x1, &[u], dt).expect("a");
        let b = step(&two, &x2, &[u], dt).expect("b");
        assert!(
            (a.y[0] - b.y[0]).abs() <= 1.0e-12 * (1.0 + a.y[0].abs()),
            "equal-radius split must be the same LC line ({} vs {})",
            a.y[0],
            b.y[0]
        );
        x1 = a.x;
        x2 = b.x;
    }
}

#[test]
fn a_constriction_shifts_the_chain_period() {
    let l = 0.34;
    let c = 343.0;
    let plain = acoustic_waveguide(l, 0.012, 1.2, c, 8, false, 1, &[]).expect("plain");
    let stepped = acoustic_chain(
        &[
            AcousticSection {
                length: 0.17,
                radius: 0.012,
                outlet_radius: 0.012,
                cells: 4,
            },
            AcousticSection {
                length: 0.17,
                radius: 0.006,
                outlet_radius: 0.006,
                cells: 4,
            },
        ],
        1.2,
        c,
        false,
        1,
        &[],
        None,
    )
    .expect("stepped");
    let dt = 1.0 / 8_000.0;
    let ring = |sys: &PortHamiltonian| {
        let mut x = vec![0.0; sys.state_dim()];
        let mut p = Vec::new();
        for i in 0..640 {
            let u = if i < 16 {
                2.0e-5 * (core::f64::consts::PI * f64::from(i) / 16.0).sin()
            } else {
                0.0
            };
            let rec = step(sys, &x, &[u], dt).expect("step");
            p.push(rec.y[0]);
            x = rec.x;
        }
        dominant_zero_period(&p, dt)
    };
    let t0 = ring(&plain);
    let t1 = ring(&stepped);
    assert!(
        (t1 - t0).abs() > 0.02 * t0,
        "an area jump must move the ringing period ({t1} vs {t0})"
    );
    assert!(acoustic_chain(&[], 1.2, c, false, 1, &[], None).is_err());
    assert!(
        acoustic_chain(
            &[AcousticSection {
                length: 0.1,
                radius: 0.01,
                outlet_radius: 0.01,
                cells: 1,
            }],
            1.2,
            c,
            false,
            1,
            &[],
            None,
        )
        .is_err()
    );
}

#[test]
fn viscothermal_pin_damps_the_chain() {
    let l = 0.34;
    let c = 343.0;
    let sections = [AcousticSection {
        length: l,
        radius: 0.006,
        outlet_radius: 0.006,
        cells: 8,
    }];
    let lossless = acoustic_chain(&sections, 1.2, c, false, 1, &[], None).expect("lossless");
    let pin = ViscothermalPin {
        dynamic_viscosity: 1.8e-5,
        gamma: 1.4,
        prandtl: 0.71,
        foster_branches: 0,
    };
    let lossy = acoustic_chain(&sections, 1.2, c, false, 1, &[], Some(&pin)).expect("lossy");
    let zero = ViscothermalPin {
        dynamic_viscosity: 0.0,
        gamma: 1.4,
        prandtl: 0.71,
        foster_branches: 0,
    };
    let muted = acoustic_chain(&sections, 1.2, c, false, 1, &[], Some(&zero)).expect("zero mu");
    let dt = 1.0 / 8_000.0;
    let ring = |sys: &PortHamiltonian| {
        let mut x = vec![0.0; sys.state_dim()];
        let mut p = Vec::new();
        for i in 0..640 {
            let u = if i < 16 {
                2.0e-5 * (core::f64::consts::PI * f64::from(i) / 16.0).sin()
            } else {
                0.0
            };
            let rec = step(sys, &x, &[u], dt).expect("step");
            p.push(rec.y[0]);
            x = rec.x;
        }
        p
    };
    let p0 = ring(&lossless);
    let p1 = ring(&lossy);
    let p_z = ring(&muted);
    for i in 0..32 {
        assert!(
            (p0[i] - p_z[i]).abs() <= 1.0e-12 * (1.0 + p0[i].abs()),
            "zero viscosity must be the lossless mutation"
        );
    }
    let tail = |p: &[f64]| {
        let t = &p[p.len() / 2..];
        (t.iter().map(|x| x * x).sum::<f64>() / t.len() as f64).sqrt()
    };
    let e0 = tail(&p0);
    let e1 = tail(&p1);
    assert!(
        e1 < e0 * 0.85,
        "wide-tube pin must damp the tail ({e1} vs {e0})"
    );
    assert!(
        acoustic_chain(
            &sections,
            1.2,
            c,
            false,
            1,
            &[],
            Some(&ViscothermalPin {
                dynamic_viscosity: -1.0,
                gamma: 1.4,
                prandtl: 0.71,
                foster_branches: 0,
            }),
        )
        .is_err()
    );
}

#[test]
fn narrow_tube_pin_uses_poiseuille_and_still_damps() {
    let l = 0.05;
    let c = 343.0;
    let sections = [AcousticSection {
        length: l,
        radius: 2.0e-4,
        outlet_radius: 2.0e-4,
        cells: 6,
    }];
    let pin = ViscothermalPin {
        dynamic_viscosity: 1.8e-5,
        gamma: 1.4,
        prandtl: 0.71,
        foster_branches: 0,
    };
    let omega = core::f64::consts::PI * c / (2.0 * l);
    let rv = 2.0e-4 * (omega * 1.2 / 1.8e-5).sqrt();
    assert!(
        rv < 10.0,
        "fixture must sit in the Poiseuille branch (rv={rv})"
    );
    let lossless = acoustic_chain(&sections, 1.2, c, false, 1, &[], None).expect("lossless");
    let lossy = acoustic_chain(&sections, 1.2, c, false, 1, &[], Some(&pin)).expect("poiseuille");
    let dt = 1.0 / 16_000.0;
    let ring = |sys: &PortHamiltonian| {
        let mut x = vec![0.0; sys.state_dim()];
        let mut p = Vec::new();
        for i in 0..400 {
            let u = if i < 8 {
                1.0e-8 * (core::f64::consts::PI * f64::from(i) / 8.0).sin()
            } else {
                0.0
            };
            let rec = step(sys, &x, &[u], dt).expect("step");
            p.push(rec.y[0]);
            x = rec.x;
        }
        p
    };
    let p0 = ring(&lossless);
    let p1 = ring(&lossy);
    let tail = |p: &[f64]| {
        let t = &p[p.len() / 2..];
        (t.iter().map(|x| x * x).sum::<f64>() / t.len() as f64).sqrt()
    };
    assert!(
        tail(&p1) < tail(&p0) * 0.9,
        "Poiseuille pin must damp a capillary ({} vs {})",
        tail(&p1),
        tail(&p0)
    );
}

#[test]
fn foster_sqrt_omega_stays_positive_and_on_the_wall_law_inside_guarded_bands() {
    // The wide-tube wall loss fits √ω(1 - i) on a 64-fold guard around its
    // band with eight arms; s/(s+p) at s = -iω is (ω² - iωp)/(ω² + p²).
    // Collocating every pole returned negative residues on 200-400 Hz.
    let tau = core::f64::consts::TAU;
    for (f_lo, f_hi) in [(200.0_f64, 400.0_f64), (100.0, 1000.0), (50.0, 2000.0)] {
        let terms =
            foster_sqrt_omega_terms(1.0, tau * f_lo / 64.0, tau * f_hi * 64.0, 8).expect("terms");
        assert!(terms.iter().all(|&(g, w)| g > 0.0 && w > 0.0));
        for i in 0..=64 {
            let omega = tau * f_lo * (f_hi / f_lo).powf(f64::from(i) / 64.0);
            let (mut re, mut im) = (0.0, 0.0);
            for &(g, p) in &terms {
                let d = omega * omega + p * p;
                re += g * omega * omega / d;
                im -= g * omega * p / d;
            }
            let root = omega.sqrt();
            let err = (re - root).hypot(im + root) / (root * 2.0_f64.sqrt());
            assert!(err < 0.02, "{f_lo}-{f_hi} Hz at {omega} rad/s: {err}");
        }
    }
}

#[test]
fn foster_sqrt_omega_matches_the_wall_law_and_adds_states() {
    let gain = 2.0e-3;
    let terms = foster_sqrt_omega_terms(gain, 200.0, 12_800.0, 3).expect("terms");
    assert_eq!(terms.len(), 3);
    assert!(terms.iter().all(|&(g, w)| g > 0.0 && w > 0.0));
    let mid = 1_600.0;
    let re: f64 = terms
        .iter()
        .map(|&(g, w)| g * mid * mid / (mid * mid + w * w))
        .sum();
    let target = gain * mid.sqrt();
    assert!(
        (re - target).abs() < 0.25 * target,
        "Foster Re Z must sit on K√ω ({re} vs {target})"
    );
    let l = 0.34;
    let c = 343.0;
    let sections = [AcousticSection {
        length: l,
        radius: 0.006,
        outlet_radius: 0.006,
        cells: 6,
    }];
    let lumped = ViscothermalPin {
        dynamic_viscosity: 1.8e-5,
        gamma: 1.4,
        prandtl: 0.71,
        foster_branches: 0,
    };
    let foster = ViscothermalPin {
        foster_branches: 3,
        ..lumped
    };
    let lossless = acoustic_chain(&sections, 1.2, c, false, 1, &[], None).expect("lossless");
    let pin = acoustic_chain(&sections, 1.2, c, false, 1, &[], Some(&lumped)).expect("pin");
    let spec = acoustic_chain(&sections, 1.2, c, false, 1, &[], Some(&foster)).expect("foster");
    acoustic_chain(&sections, 1.2, c, true, 1, &[], Some(&foster))
        .expect("open Foster must stay PSD after adding Re Z_rad");
    assert_eq!(spec.state_dim(), pin.state_dim() + 6 * 3 * 2);
    let dt = 1.0 / 8_000.0;
    let ring = |sys: &PortHamiltonian| {
        let mut x = vec![0.0; sys.state_dim()];
        let mut p = Vec::new();
        for i in 0..480 {
            let u = if i < 16 {
                2.0e-5 * (core::f64::consts::PI * f64::from(i) / 16.0).sin()
            } else {
                0.0
            };
            let rec = step(sys, &x, &[u], dt).expect("step");
            p.push(rec.y[0]);
            x = rec.x;
        }
        p
    };
    let p0 = ring(&pin);
    let p1 = ring(&spec);
    let p_l = ring(&lossless);
    let err: f64 = p0.iter().zip(&p1).map(|(a, b)| (a - b).abs()).sum();
    assert!(
        err > 1.0e-8,
        "Bessel Foster must not reprint the lumped pin"
    );
    let tail = |p: &[f64]| {
        let t = &p[p.len() / 2..];
        (t.iter().map(|x| x * x).sum::<f64>() / t.len() as f64).sqrt()
    };
    assert!(
        tail(&p1) < tail(&p_l) * 0.85,
        "Bessel Foster must damp versus lossless ({} vs {})",
        tail(&p1),
        tail(&p_l)
    );
}

#[test]
fn linear_taper_is_not_the_inlet_cylinder() {
    let c = 343.0;
    let cyl = slice_linear_taper(0.006, 0.006, 0.34, 8).expect("cyl");
    let flare = slice_linear_taper(0.006, 0.018, 0.34, 8).expect("flare");
    assert_eq!(cyl.len(), 1);
    assert_eq!(flare.len(), 1);
    assert_eq!(flare[0].cells, 8);
    assert!(flare[0].outlet_radius > flare[0].radius);
    let a = acoustic_chain(&cyl, 1.2, c, false, 1, &[], None).expect("cyl chain");
    let b = acoustic_chain(&flare, 1.2, c, false, 1, &[], None).expect("flare chain");
    // Cylinder LC is 2 states/cell; the lone widening cone is a ψ line
    // with its one inlet near-field shunt inertance. Equal dimensions
    // would mean the flare reprinted the inlet ladder.
    assert_eq!(a.state_dim(), 16);
    assert_eq!(b.state_dim(), 17);
    let dt = 1.0 / 8_000.0;
    let ring = |sys: &PortHamiltonian| {
        let mut x = vec![0.0; sys.state_dim()];
        let mut p = Vec::new();
        for i in 0..640 {
            let u = if i < 16 {
                2.0e-5 * (core::f64::consts::PI * f64::from(i) / 16.0).sin()
            } else {
                0.0
            };
            let rec = step(sys, &x, &[u], dt).expect("step");
            p.push(rec.y[0]);
            x = rec.x;
        }
        p
    };
    let pa = ring(&a);
    let pb = ring(&b);
    let err: f64 = pa.iter().zip(&pb).map(|(x, y)| (x - y).abs()).sum();
    let peak_a = pa.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
    let peak_b = pb.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
    assert!(
        err > 1.0e-8 * (1.0 + peak_a) * pa.len() as f64
            || (peak_a - peak_b).abs() > 1.0e-8 * (1.0 + peak_a),
        "a linear flare must not reprint the inlet cylinder (err={err}, peaks {peak_a} vs {peak_b})"
    );
    assert!(slice_linear_taper(0.0, 0.01, 0.1, 4).is_err());
}

#[test]
fn spherical_cone_is_not_a_broken_line_horn() {
    let c = 343.0;
    let sph = spherical_cone(0.006, 0.018, 0.34, 1.2, c, 4, None, 1, &[], None).expect("ψ");
    // Four ψ cells plus the one inlet near-field shunt.
    assert_eq!(sph.state_dim(), 9);
    // Broken-line horn: two tapers, different slopes. Same-slope
    // halves would be one ψ-line; this must stay two.
    let halves = [
        AcousticSection {
            length: 0.17,
            radius: 0.006,
            outlet_radius: 0.010,
            cells: 2,
        },
        AcousticSection {
            length: 0.17,
            radius: 0.010,
            outlet_radius: 0.018,
            cells: 2,
        },
    ];
    let web = acoustic_chain(&halves, 1.2, c, false, 1, &[], None).expect("broken line");
    // Two tapered runs are four frustum LC cells.
    assert_eq!(web.state_dim(), 8);
    let dt = 1.0 / 8_000.0;
    let ring = |sys: &PortHamiltonian| {
        let mut x = vec![0.0; sys.state_dim()];
        let mut p = Vec::new();
        for i in 0..480 {
            let u = if i < 16 {
                2.0e-5 * (core::f64::consts::PI * f64::from(i) / 16.0).sin()
            } else {
                0.0
            };
            let rec = step(sys, &x, &[u], dt).expect("step");
            p.push(rec.y[0]);
            x = rec.x;
        }
        p
    };
    let pa = ring(&sph);
    let pb = ring(&web);
    let err: f64 = pa.iter().zip(&pb).map(|(x, y)| (x - y).abs()).sum();
    assert!(
        err > 1.0e-6,
        "a single cone must not reprint a broken-line pair of cones"
    );
    assert!(spherical_cone(0.01, 0.01, 0.2, 1.2, c, 4, None, 1, &[], None).is_err());
}

#[test]
fn mixed_cylinder_and_taper_is_not_the_pipe_or_the_full_cone() {
    let c = 343.0;
    let pipe = [AcousticSection {
        length: 0.34,
        radius: 0.006,
        outlet_radius: 0.006,
        cells: 8,
    }];
    let mix = [
        AcousticSection {
            length: 0.17,
            radius: 0.006,
            outlet_radius: 0.006,
            cells: 4,
        },
        AcousticSection {
            length: 0.17,
            radius: 0.006,
            outlet_radius: 0.018,
            cells: 4,
        },
    ];
    let cone = [AcousticSection {
        length: 0.34,
        radius: 0.006,
        outlet_radius: 0.018,
        cells: 8,
    }];
    let a = acoustic_chain(&pipe, 1.2, c, false, 1, &[], None).expect("pipe");
    let b = acoustic_chain(&mix, 1.2, c, false, 1, &[], None).expect("mix");
    let d = acoustic_chain(&cone, 1.2, c, false, 1, &[], None).expect("cone");
    // 8 LC cells each. The cylinder + taper run is frustum cells; the lone
    // widening cone is a ψ line with its one inlet near-field shunt.
    assert_eq!(a.state_dim(), 16);
    assert_eq!(b.state_dim(), 16);
    assert_eq!(d.state_dim(), 17);
    let dt = 1.0 / 8_000.0;
    let ring = |sys: &PortHamiltonian| {
        let mut x = vec![0.0; sys.state_dim()];
        let mut p = Vec::new();
        for i in 0..480 {
            let u = if i < 16 {
                2.0e-5 * (core::f64::consts::PI * f64::from(i) / 16.0).sin()
            } else {
                0.0
            };
            let rec = step(sys, &x, &[u], dt).expect("step");
            p.push(rec.y[0]);
            x = rec.x;
        }
        p
    };
    let pa = ring(&a);
    let pb = ring(&b);
    let pd = ring(&d);
    let err_pipe: f64 = pa.iter().zip(&pb).map(|(x, y)| (x - y).abs()).sum();
    let err_cone: f64 = pd.iter().zip(&pb).map(|(x, y)| (x - y).abs()).sum();
    assert!(
        err_pipe > 1.0e-6,
        "cyl+taper must not reprint the inlet pipe"
    );
    assert!(
        err_cone > 1.0e-6,
        "cyl+taper must not reprint a single full-length cone"
    );
}

#[test]
fn zwikker_kosten_f_hits_both_regime_limits() {
    let wide = zwikker_kosten_f(20.0).expect("wide");
    // Wide-tube: F ≈ (1−i) √2 / r_v, Re F ≈ Im(−F) ≈ √2 / 20.
    let eps = core::f64::consts::SQRT_2 / 20.0;
    assert!(
        (wide.re - eps).abs() < 0.4 * eps,
        "wide-tube Re F ({}) should sit near √2/r_v ({eps})",
        wide.re
    );
    let narrow = zwikker_kosten_f(1.0).expect("narrow");
    // r_v → 0 ⇒ F → 1; r_v = 1 is already close.
    assert!(
        (narrow.re - 1.0).abs() < 0.25,
        "narrow-tube Re F should approach 1, got {}",
        narrow.re
    );
    // 1−F for the series law must give Re Z > 0.
    let den = C64::new(1.0 - wide.re, -wide.im);
    assert!(den.im / den.norm_sq() > 0.0);
}

fn dominant_zero_period(x: &[f64], dt: f64) -> f64 {
    let mut prev = x[x.len() / 4];
    let mut times = Vec::new();
    for (i, &s) in x.iter().enumerate().skip(x.len() / 4 + 1) {
        if prev > 0.0 && s <= 0.0 {
            times.push(i as f64 * dt);
        }
        prev = s;
    }
    assert!(times.len() >= 3, "need crossings, got {}", times.len());
    (times[times.len() - 1] - times[0]) / (times.len() - 1) as f64
}

/// Lowest input-|Z| resonance [rad/s] of a single-port chain on
/// `[lo, hi]`: the first interior maximum of a uniform scan, refined by
/// golden section. An LU refusal is a lossless pole (`|Z| = inf`).
fn first_resonance(sys: &PortHamiltonian, lo: f64, hi: f64) -> f64 {
    let n = sys.state_dim();
    let (j, r, g) = sys.structure();
    let mut q = vec![0.0; n * n];
    let mut unit = vec![0.0; n];
    for col in 0..n {
        unit[col] = 1.0;
        for (row, value) in sys.effort(&unit).into_iter().enumerate() {
            q[row * n + col] = value;
        }
        unit[col] = 0.0;
    }
    let magnitude = |w: f64| {
        let mut m = vec![C64::ZERO; n * n];
        for i in 0..n {
            for k in 0..n {
                let a: f64 = (0..n)
                    .map(|l| (j[i * n + l] - r[i * n + l]) * q[l * n + k])
                    .sum();
                m[i * n + k] = C64::new(-a, if i == k { w } else { 0.0 });
            }
        }
        let Ok(lu) = fs_la::eigen_complex::lu_complex(&m, n) else {
            return f64::INFINITY;
        };
        let mut x: Vec<C64> = g.iter().map(|&v| C64::new(v, 0.0)).collect();
        lu.solve(&mut x);
        (0..n)
            .fold(C64::ZERO, |z, k| {
                z + x[k].scale((0..n).map(|i| g[i] * q[i * n + k]).sum())
            })
            .abs()
    };
    let samples = 600;
    let step = (hi - lo) / f64::from(samples);
    let (mut before, mut here) = (magnitude(lo), magnitude(lo + step));
    for i in 2..=samples {
        let after = magnitude(lo + step * f64::from(i));
        if here > before && here >= after {
            let (mut a, mut b) = (lo + step * f64::from(i - 2), lo + step * f64::from(i));
            let ratio = 0.5 * (5.0_f64.sqrt() - 1.0);
            for _ in 0..80 {
                let (c, d) = (b - ratio * (b - a), a + ratio * (b - a));
                if magnitude(c) > magnitude(d) {
                    b = d;
                } else {
                    a = c;
                }
            }
            return 0.5 * (a + b);
        }
        (before, here) = (here, after);
    }
    f64::NAN
}

/// G1 (frankensim-d1j6s): tapered chains converge to the lossless
/// spherical-wave resonance with p = 0 at the outlet. Oracles:
/// a truncated cone from x1 = L r1/(r2 - r1) has k L + atan(k x1) = pi;
/// a cylinder L1 feeding that cone (x1 = L2 a0/(a2 - a0)) has
/// sin(k L2 + t) cos(k L1) = sin(k L2) sin(t) sin(k L1), t = atan(k x1);
/// a broken-line horn's root zeroes its 4 x 4 inlet/joint/outlet determinant.
/// The psi chain that carried a near-field shunt on every cell drifted
/// AWAY from these (+60 / +110 / +174 % at 8 / 16 / 32 cells for the cone).
#[test]
fn tapered_chains_converge_to_the_spherical_wave_resonance() {
    let c = 343.0;
    // First sign change on [0.5, 20], then bisection.
    let root = |f: &dyn Fn(f64) -> f64| {
        let (mut lo, mut hi) = (0.5, 0.5);
        while f(hi).signum() == f(lo).signum() {
            hi += 1e-3;
            assert!(hi < 20.0, "no root");
        }
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if f(mid).signum() == f(lo).signum() {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };
    let (r1, r2, l) = (0.003, 0.02, 0.5);
    let x1 = l * r1 / (r2 - r1);
    let cone_k = root(&|k: f64| k * l + (k * x1).atan() - core::f64::consts::PI);
    let (l1, l2, a0, a2) = (0.25, 0.25, 0.0075, 0.02);
    let xh = l2 * a0 / (a2 - a0);
    let hybrid_k = root(&|k: f64| {
        let t = (k * xh).atan();
        (k * l2 + t).sin() * (k * l1).cos() - (k * l2).sin() * t.sin() * (k * l1).sin()
    });
    // A broken-line horn, 3 -> 8 -> 20 mm over two 0.25 m cones. In each cone
    // psi = a sin(k x) + b cos(k x) from its own apex, and U ∝ alpha (x psi' -
    // psi). A resonance is a nontrivial (a1, b1, a2, b2) with U = 0 at the
    // inlet, p and U continuous at the joint and p = 0 at the outlet.
    let (h1, h2) = ((0.25, 0.003, 0.008), (0.25, 0.008, 0.02));
    let slope = |(len, a, b): (f64, f64, f64)| (b - a) / len;
    let (s1, s2) = (slope(h1), slope(h2));
    let (x1a, x1b, x2a, x2b) = (h1.1 / s1, h1.2 / s1, h2.1 / s2, h2.2 / s2);
    let (al1, al2) = (s1 * s1, s2 * s2);
    let horn_k = root(&|k: f64| {
        let flow = |x: f64| {
            [
                k * x * (k * x).cos() - (k * x).sin(),
                -k * x * (k * x).sin() - (k * x).cos(),
            ]
        };
        let (f1a, f1b, f2a) = (flow(x1a), flow(x1b), flow(x2a));
        let mut m = [
            [f1a[0], f1a[1], 0.0, 0.0],
            [
                (k * x1b).sin() / x1b,
                (k * x1b).cos() / x1b,
                -(k * x2a).sin() / x2a,
                -(k * x2a).cos() / x2a,
            ],
            [al1 * f1b[0], al1 * f1b[1], -al2 * f2a[0], -al2 * f2a[1]],
            [0.0, 0.0, (k * x2b).sin(), (k * x2b).cos()],
        ];
        // Determinant by Gaussian elimination with partial pivoting.
        let mut det = 1.0;
        for col in 0..4 {
            let pivot = (col..4)
                .max_by(|&a, &b| m[a][col].abs().total_cmp(&m[b][col].abs()))
                .unwrap();
            if pivot != col {
                m.swap(pivot, col);
                det = -det;
            }
            det *= m[col][col];
            for row in col + 1..4 {
                let factor = m[row][col] / m[col][col];
                for c2 in col..4 {
                    m[row][c2] -= factor * m[col][c2];
                }
            }
        }
        det
    });
    let section = |length, radius, outlet_radius, cells| AcousticSection {
        length,
        radius,
        outlet_radius,
        cells,
    };
    // (case, exact k, finest-rung band of about 4x the measured error).
    let cases: [(&str, f64, f64); 4] = [
        ("cylinder", core::f64::consts::FRAC_PI_2 / 0.5, 0.06),
        ("cone", cone_k, 0.012),
        ("cylinder+cone", hybrid_k, 0.1),
        ("broken-line horn", horn_k, 0.15),
    ];
    for (name, k, band) in cases {
        let mut errors = Vec::new();
        for cells in [8, 16, 32] {
            let sections = match name {
                "cylinder" => vec![section(0.5, 0.0075, 0.0075, cells)],
                "cone" => vec![section(l, r1, r2, cells)],
                "cylinder+cone" => vec![
                    section(l1, a0, a0, cells / 2),
                    section(l2, a0, a2, cells / 2),
                ],
                _ => vec![
                    section(h1.0, h1.1, h1.2, cells / 2),
                    section(h2.0, h2.1, h2.2, cells / 2),
                ],
            };
            let sys = acoustic_chain_mouth(&sections, 1.2, c, None, 1, &[], None).unwrap();
            let w = first_resonance(&sys, 0.6 * k * c, 1.2 * k * c);
            errors.push(w / (k * c) - 1.0);
        }
        println!(
            "{{\"suite\":\"fs-phs\",\"case\":\"tapered-chain-resonance\",\"geometry\":\"{name}\",\"k_exact\":{k},\"cells\":[8,16,32],\"relative_error\":{errors:?},\"finest_band\":{band}}}"
        );
        assert!(
            errors.windows(2).all(|e| e[0].abs() >= 1.8 * e[1].abs()),
            "{name}: the chain must converge to the spherical-wave resonance: {errors:?}"
        );
        assert!(errors[2].abs() < band, "{name}: {errors:?}");
    }
}

/// G1 (frankensim-gs17m): a rigid outlet (U = 0) gives the half-wave
/// family under the flow-driven inlet, converging under refinement, where
/// the pressure-release end gives the quarter-wave. Oracles (lossless):
/// a cylinder has k L = pi; a truncated cone closed at both ends has
/// psi' = psi / x at x1 and x2, i.e. k L - atan(k x2) + atan(k x1) = pi.
#[test]
fn rigid_outlet_converges_to_the_closed_closed_resonance() {
    let c = 343.0;
    let (r1, r2, l) = (0.003, 0.02, 0.5);
    let (x1, x2) = (l * r1 / (r2 - r1), l * r2 / (r2 - r1));
    let f = |k: f64| k * l - (k * x2).atan() + (k * x1).atan() - core::f64::consts::PI;
    let (mut lo, mut hi) = (1.0, 20.0);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if f(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let cone_k = 0.5 * (lo + hi);
    // (case, inlet radius, exact k, finest-rung band of about 4-5x the
    // measured error: -4.0e-4 for the cylinder, whose N charges and N - 1
    // fluxes give the second-order sin(x)/x dispersion, and -2.5e-2 for the
    // first-order frustum cone, at 32 cells).
    let cases: [(&str, f64, f64, f64); 2] = [
        ("cylinder", 0.0075, core::f64::consts::PI / l, 2.0e-3),
        ("cone", r1, cone_k, 0.1),
    ];
    for (name, inlet, k, band) in cases {
        let outlet = if name == "cone" { r2 } else { inlet };
        let mut errors = Vec::new();
        for cells in [8, 16, 32] {
            let sections = [AcousticSection {
                length: l,
                radius: inlet,
                outlet_radius: outlet,
                cells,
            }];
            let rigid = acoustic_chain_outlet_wall(
                &sections,
                1.2,
                c,
                ChainOutlet::Rigid,
                1,
                &[],
                None,
                None,
            )
            .unwrap();
            let w = first_resonance(&rigid, 0.6 * k * c, 1.2 * k * c);
            errors.push(w / (k * c) - 1.0);
        }
        println!(
            "{{\"suite\":\"fs-phs\",\"case\":\"rigid-outlet-resonance\",\"geometry\":\"{name}\",\"k_exact\":{k},\"cells\":[8,16,32],\"relative_error\":{errors:?},\"finest_band\":{band}}}"
        );
        assert!(
            errors.windows(2).all(|e| e[0].abs() >= 1.8 * e[1].abs()),
            "{name}: the rigid chain must converge to the closed-closed resonance: {errors:?}"
        );
        assert!(errors[2].abs() < band, "{name}: {errors:?}");
    }
    // The pressure-release end of the same cylinder is the quarter-wave.
    let sections = [AcousticSection {
        length: l,
        radius: 0.0075,
        outlet_radius: 0.0075,
        cells: 32,
    }];
    let release = acoustic_chain_mouth(&sections, 1.2, c, None, 1, &[], None).unwrap();
    let k = core::f64::consts::FRAC_PI_2 / l;
    let w = first_resonance(&release, 0.6 * k * c, 1.2 * k * c);
    assert!((w / (k * c) - 1.0).abs() < 0.03, "{w}");
}
