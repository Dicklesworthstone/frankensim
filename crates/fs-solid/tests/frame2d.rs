//! G1/G2/G3 battery for planar distributed-plasticity frames: closed-form
//! elastic stiffness, the corotational pure-bending roll-up, axial-load
//! frequency softening toward Euler buckling, RC pushover equilibrium and
//! capacity, cyclic dissipation, SDOF dynamics against the exact solution,
//! and a multi-story RC frame under base motion with an energy ledger.

use fs_solid::fiber::rc_section;
use fs_solid::{Frame2d, Geometry, Rayleigh, SectionModel};

const E: f64 = 200e9;
const I: f64 = 8.0e-5;
const A: f64 = 1.0e-2;

fn elastic() -> SectionModel {
    SectionModel::Elastic {
        ea: E * A,
        ei: E * I,
    }
}

/// Vertical cantilever of `n` elements along +x from the origin, base fixed.
fn cantilever(geom: Geometry, l: f64, n: usize) -> (Frame2d, usize) {
    let mut f = Frame2d::new(geom);
    let mut prev = f.add_node(0.0, 0.0);
    f.fix(prev, [true, true, true]);
    for k in 1..=n {
        let node = f.add_node(l * k as f64 / n as f64, 0.0);
        f.add_element(prev, node, 5, 0.0, &elastic).unwrap();
        prev = node;
    }
    (f, prev)
}

#[test]
fn frame_g1_elastic_cantilever_matches_euler_bernoulli_exactly() {
    let (l, p) = (3.0, 1.0e4);
    let (mut f, tip) = cantilever(Geometry::Linear, l, 1);
    let mut load = vec![0.0; f.ndof()];
    load[3 * tip + 1] = p;
    load[3 * tip] = 5.0 * p;
    f.static_load(&load, 1).unwrap();
    let u = f.displacements();
    let v_exact = p * l.powi(3) / (3.0 * E * I);
    let th_exact = p * l * l / (2.0 * E * I);
    let ax_exact = 5.0 * p * l / (E * A);
    assert!(
        (u[3 * tip + 1] - v_exact).abs() < 1e-12 * v_exact.abs().max(1.0),
        "{}",
        u[3 * tip + 1]
    );
    assert!(
        (u[3 * tip + 2] - th_exact).abs() < 1e-12,
        "{}",
        u[3 * tip + 2]
    );
    assert!((u[3 * tip] - ax_exact).abs() < 1e-14, "{}", u[3 * tip]);
}

#[test]
fn release_frees_a_supported_tip_where_false_entries_of_fix_keep_it() {
    let (l, p) = (3.0, 1.0e4);
    let (mut f, tip) = cantilever(Geometry::Linear, l, 1);
    let mut load = vec![0.0; f.ndof()];
    load[3 * tip + 1] = p;
    load[3 * tip] = 5.0 * p;
    f.fix(tip, [true; 3]);
    f.static_load(&load, 1).unwrap();
    assert_eq!(&f.displacements()[3 * tip..], &[0.0; 3]);
    // fix() only adds supports: false entries keep the tip held.
    f.fix(tip, [false; 3]);
    f.static_load(&load, 1).unwrap();
    assert_eq!(&f.displacements()[3 * tip..], &[0.0; 3]);
    // Releasing the axial DOF alone frees only it: the tip stretches as a bar.
    f.release(tip, [true, false, false]);
    f.static_load(&load, 1).unwrap();
    let ax_exact = 5.0 * p * l / (E * A);
    assert!((f.displacements()[3 * tip] - ax_exact).abs() < 1e-14);
    assert_eq!(&f.displacements()[3 * tip + 1..3 * tip + 3], &[0.0; 2]);
    // Releasing the rest gives the free cantilever of the test above.
    f.release(tip, [false, true, true]);
    f.static_load(&load, 1).unwrap();
    let u = f.displacements();
    let v_exact = p * l.powi(3) / (3.0 * E * I);
    let th_exact = p * l * l / (2.0 * E * I);
    assert!((u[3 * tip + 1] - v_exact).abs() < 1e-12 * v_exact.abs().max(1.0));
    assert!((u[3 * tip + 2] - th_exact).abs() < 1e-12);
    assert!((u[3 * tip] - ax_exact).abs() < 1e-14);
}

#[test]
fn frame_g1_portal_lateral_stiffness_matches_closed_form() {
    // Fixed-base portal: K = (24 E I_c / h³)(6ρ + 1)/(6ρ + 4), ρ = (I_b/L)/(I_c/h).
    let (h, span) = (4.0, 6.0);
    let (ic, ib) = (I, 2.0 * I);
    let big = 1e6; // axially rigid members
    let mut f = Frame2d::new(Geometry::Linear);
    let n0 = f.add_node(0.0, 0.0);
    let n1 = f.add_node(0.0, h);
    let n2 = f.add_node(span, h);
    let n3 = f.add_node(span, 0.0);
    f.fix(n0, [true; 3]);
    f.fix(n3, [true; 3]);
    let col = || SectionModel::Elastic {
        ea: E * A * big,
        ei: E * ic,
    };
    let beam = || SectionModel::Elastic {
        ea: E * A * big,
        ei: E * ib,
    };
    f.add_element(n0, n1, 4, 0.0, &col).unwrap();
    f.add_element(n1, n2, 4, 0.0, &beam).unwrap();
    f.add_element(n3, n2, 4, 0.0, &col).unwrap();
    let mut load = vec![0.0; f.ndof()];
    load[3 * n1] = 1.0e5;
    f.static_load(&load, 1).unwrap();
    let drift = f.displacements()[3 * n1];
    let rho = (ib / span) / (ic / h);
    let k_exact = 24.0 * E * ic / h.powi(3) * (6.0 * rho + 1.0) / (6.0 * rho + 4.0);
    let k = 1.0e5 / drift;
    assert!((k - k_exact).abs() / k_exact < 1e-6, "k {k} vs {k_exact}");
}

#[test]
fn frame_g2_corotational_pure_bending_rolls_into_a_half_circle() {
    // Tip moment M = πEI/L bends the cantilever into a half circle of
    // radius L/π: tip at (0, 2L/π), tip rotation π.
    let l = 2.0_f64;
    let (mut f, tip) = cantilever(Geometry::Corotational, l, 20);
    let mut load = vec![0.0; f.ndof()];
    load[3 * tip + 2] = std::f64::consts::PI * E * I / l;
    f.static_load(&load, 40).unwrap();
    let u = f.displacements();
    let (x, y) = (l + u[3 * tip], u[3 * tip + 1]);
    assert!(x.abs() < 5e-3 * l, "tip x {x}");
    assert!(
        (y - 2.0 * l / std::f64::consts::PI).abs() < 5e-3 * l,
        "tip y {y}"
    );
    assert!(
        (u[3 * tip + 2] - std::f64::consts::PI).abs() < 1e-9,
        "tip rotation {}",
        u[3 * tip + 2]
    );
}

#[test]
fn frame_g1_tip_mass_frequency_and_buckling_softening() {
    // Massless cantilever column (along +y) with tip mass m:
    // ω₀ = √(3EI/(mL³)); under axial compression P the lateral frequency
    // softens toward zero at P_cr = π²EI/(4L²) (ω²/ω₀² ≈ 1 − P/P_cr).
    let (l, m) = (3.0, 2000.0);
    let build = || {
        let mut f = Frame2d::new(Geometry::Corotational);
        let mut prev = f.add_node(0.0, 0.0);
        f.fix(prev, [true; 3]);
        for k in 1..=8 {
            let node = f.add_node(0.0, l * f64::from(k) / 8.0);
            f.add_element(prev, node, 5, 0.0, &elastic).unwrap();
            prev = node;
        }
        f.add_mass(prev, m);
        (f, prev)
    };
    let (f0, _) = build();
    let w = f0.natural_frequencies().unwrap();
    let w0 = (3.0 * E * I / (m * l.powi(3))).sqrt();
    // Lowest frequency is lateral bending (axial is far stiffer).
    assert!((w[0] - w0).abs() / w0 < 1e-6, "ω {} vs {w0}", w[0]);
    let pcr = std::f64::consts::PI.powi(2) * E * I / (4.0 * l * l);
    let (mut f1, top) = build();
    let mut load = vec![0.0; f1.ndof()];
    load[3 * top + 1] = -0.5 * pcr;
    f1.static_load(&load, 5).unwrap();
    let w1 = f1.natural_frequencies().unwrap();
    let ratio = (w1[0] / w[0]).powi(2);
    assert!(
        (ratio - 0.5).abs() < 0.03,
        "ω²(P)/ω²(0) = {ratio}, expected ≈ 1 − P/P_cr = 0.5"
    );
}

fn rc() -> SectionModel {
    SectionModel::Fiber(rc_section(0.5, 0.5, 20, 1.5e-3))
}

/// Monotonic moment envelope peak of the RC section at N = 0 over
/// curvatures up to `kappa_max` (section Newton on ε₀ per κ) — an
/// independent oracle for the column's base moment.
fn section_capacity(kappa_max: f64) -> f64 {
    let SectionModel::Fiber(s) = rc() else {
        unreachable!()
    };
    let mut peak = 0.0f64;
    let mut e0 = 0.0;
    for k in 1..=800 {
        let kappa = kappa_max * f64::from(k) / 800.0;
        for _ in 0..60 {
            let r = s.respond(e0, kappa);
            if r.n.abs() < 1.0 {
                break;
            }
            e0 -= r.n / r.tangent[0][0];
        }
        peak = peak.max(s.respond(e0, kappa).m);
    }
    peak
}

#[test]
fn frame_g2_rc_pushover_equilibrium_and_capacity() {
    let l = 3.0;
    let mut f = Frame2d::new(Geometry::Linear);
    let base = f.add_node(0.0, 0.0);
    let top = f.add_node(0.0, l);
    f.fix(base, [true; 3]);
    f.add_element(base, top, 5, 0.0, &rc).unwrap();
    let mut pattern = vec![0.0; f.ndof()];
    pattern[3 * top] = 1.0;
    // Drift steps of 0.05 % to 2.5 %. The cover concrete's crushing strain (Mander eps_cu 0.005,
    // which the law refuses to pass) is reached in the base section's extreme cover fiber near
    // 2.55 % drift; the push stays inside the range its materials declare.
    let targets: Vec<f64> = (1..=50).map(|k| 0.025 * l * f64::from(k) / 50.0).collect();
    let steps = f.displacement_control(&pattern, 3 * top, &targets).unwrap();
    let base_kappa = f.section_deformations(0)[0].1.abs();
    let cap = section_capacity(1.01 * base_kappa);
    let peak_force = steps.iter().fold(0.0f64, |m, s| m.max(s.lambda));
    // Exact equilibrium: base moment = H·L, and it never exceeds the
    // independently computed section capacity.
    let q = f.element_forces(0);
    let h = steps.last().unwrap().lambda;
    assert!(
        (q[1].abs() - h * l).abs() < 1e-6 * h * l,
        "Mᵢ {} vs H·L {}",
        q[1],
        h * l
    );
    assert!(
        peak_force * l <= cap * 1.001,
        "base moment {} above capacity {cap}",
        peak_force * l
    );
    assert!(
        peak_force * l >= 0.85 * cap,
        "pushover peak {} far below capacity {cap}",
        peak_force * l
    );
    // Plasticity concentrates at the base: base curvature ≫ mid-height.
    let d = f.section_deformations(0);
    assert!(d[0].1.abs() > 5.0 * d[2].1.abs(), "{d:?}");
}

#[test]
fn frame_g3_cyclic_pushover_dissipates_energy() {
    let l = 3.0;
    let mut f = Frame2d::new(Geometry::Linear);
    let base = f.add_node(0.0, 0.0);
    let top = f.add_node(0.0, l);
    f.fix(base, [true; 3]);
    f.add_element(base, top, 5, 0.0, &rc).unwrap();
    let mut pattern = vec![0.0; f.ndof()];
    pattern[3 * top] = 1.0;
    let amp = 0.02 * l;
    let mut targets = Vec::new();
    for cycle in [0.5, 1.0] {
        for k in 0..=20 {
            targets.push(cycle * amp * f64::from(k) / 20.0);
        }
        for k in 1..=40 {
            targets.push(cycle * amp * (1.0 - f64::from(k) / 20.0));
        }
        for k in 1..=20 {
            targets.push(cycle * amp * (-1.0 + f64::from(k) / 20.0));
        }
    }
    let steps = f.displacement_control(&pattern, 3 * top, &targets).unwrap();
    let mut work = 0.0;
    let mut prev = (0.0, 0.0);
    for s in &steps {
        let x = s.u[3 * top];
        work += 0.5 * (s.lambda + prev.1) * (x - prev.0);
        prev = (x, s.lambda);
    }
    // Closed cycles back at zero drift: net work = hysteretic dissipation.
    assert!(prev.0.abs() < 1e-12);
    assert!(work > 0.0, "cyclic work {work} must be dissipative");
}

#[test]
fn frame_g1_elastic_sdof_newmark_matches_exact_response() {
    // Cantilever + tip mass under a ground half-sine pulse; compare with the
    // exact undamped SDOF Duhamel solution at the same ω.
    let (l, m) = (3.0, 2000.0);
    let mut f = Frame2d::new(Geometry::Linear);
    let base = f.add_node(0.0, 0.0);
    let top = f.add_node(0.0, l);
    f.fix(base, [true; 3]);
    f.fix(top, [false, true, false]);
    f.add_element(base, top, 5, 0.0, &elastic).unwrap();
    f.add_mass(top, m);
    let w = (3.0 * E * I / (m * l.powi(3))).sqrt();
    let period = 2.0 * std::f64::consts::PI / w;
    let dt = period / 400.0;
    let (ag0, tp) = (2.0, 0.5 * period);
    let nsteps = (2.0 * period / dt) as usize;
    let ground: Vec<f64> = (0..=nsteps)
        .map(|k| {
            let t = k as f64 * dt;
            if t <= tp {
                ag0 * (std::f64::consts::PI * t / tp).sin()
            } else {
                0.0
            }
        })
        .collect();
    let hist = f
        .newmark(&ground, dt, (1.0, 0.0), Rayleigh { a0: 0.0, a1: 0.0 })
        .unwrap();
    // Exact: ü + ω²u = −a_g(t), by numerical Duhamel with fine quadrature.
    let exact = |t: f64| -> f64 {
        let nq = 4000;
        let tau_max = t.min(tp);
        let h = tau_max / f64::from(nq);
        let mut s = 0.0;
        for q in 0..=nq {
            let tau = f64::from(q) * h;
            let wgt = if q == 0 || q == nq { 0.5 } else { 1.0 };
            s += wgt * ag0 * (std::f64::consts::PI * tau / tp).sin() * (w * (t - tau)).sin();
        }
        -s * h / w
    };
    let peak_exact = (0..=nsteps)
        .step_by(10)
        .map(|k| exact(k as f64 * dt).abs())
        .fold(0.0f64, f64::max);
    for k in (0..=nsteps).step_by(25) {
        let t = k as f64 * dt;
        let e = (hist.u[k][3 * top] - exact(t)).abs();
        assert!(
            e < 1e-3 * peak_exact,
            "t {t}: {} vs {}",
            hist.u[k][3 * top],
            exact(t)
        );
    }
    assert!(
        hist.energy_balance_error() < 1e-6,
        "{}",
        hist.energy_balance_error()
    );
}

/// A synthetic broadband ground motion: deterministic sum of sinusoids
/// under a trapezoidal envelope (peak ≈ 0.35 g).
fn ground_motion(dt: f64, duration: f64) -> Vec<f64> {
    let n = (duration / dt) as usize;
    (0..=n)
        .map(|k| {
            let t = k as f64 * dt;
            let env = (t / 1.0).min(1.0) * ((duration - t) / 2.0).clamp(0.0, 1.0);
            let s: f64 = [(1.1, 0.0), (2.3, 1.3), (3.7, 2.1), (5.9, 0.4), (8.3, 2.9)]
                .iter()
                .map(|(fr, ph)| (2.0 * std::f64::consts::PI * fr * t + ph).sin())
                .sum();
            0.35 * 9.81 * env * s / 2.2
        })
        .collect()
}

fn rc_frame(stories: usize, bays: usize) -> (Frame2d, Vec<usize>) {
    let (h, span, floor_mass) = (3.2, 5.0, 40_000.0);
    let mut f = Frame2d::new(Geometry::Corotational);
    let mut grid = vec![vec![0usize; bays + 1]; stories + 1];
    for (s, row) in grid.iter_mut().enumerate() {
        for (b, slot) in row.iter_mut().enumerate() {
            *slot = f.add_node(span * b as f64, h * s as f64);
        }
    }
    for b in 0..=bays {
        f.fix(grid[0][b], [true; 3]);
    }
    let beam = || SectionModel::Fiber(rc_section(0.6, 0.35, 16, 1.2e-3));
    for s in 1..=stories {
        for b in 0..=bays {
            f.add_element(grid[s - 1][b], grid[s][b], 5, 0.0, &rc)
                .unwrap();
            f.add_mass(grid[s][b], floor_mass / (bays + 1) as f64);
        }
        for b in 0..bays {
            f.add_element(grid[s][b], grid[s][b + 1], 4, 0.0, &beam)
                .unwrap();
        }
    }
    let left: Vec<usize> = (0..=stories).map(|s| grid[s][0]).collect();
    (f, left)
}

#[test]
fn frame_g2_multistory_rc_frame_time_history_with_energy_ledger() {
    let (mut f, left) = rc_frame(3, 2);
    // Gravity first (floor weight on the nodes), then the record.
    let mut gravity = vec![0.0; f.ndof()];
    for &n in &left[1..] {
        gravity[3 * n + 1] = -40_000.0 / 3.0 * 9.81;
    }
    f.static_load(&gravity, 4).unwrap();
    let w = f.natural_frequencies().unwrap();
    assert!(w.len() >= 3 && w[0] > 0.0);
    let t1 = 2.0 * std::f64::consts::PI / w[0];
    assert!(
        t1 > 0.1 && t1 < 2.0,
        "fundamental period {t1} s outside the plausible RC band"
    );
    let damping = Rayleigh::from_modes(0.05, w[0], w[2]);
    let dt = 0.01;
    let ground = ground_motion(dt, 8.0);
    let hist = f
        .newmark_with_load(&ground, dt, (1.0, 0.0), damping, &gravity)
        .unwrap();
    let roof = *left.last().unwrap();
    let peak_roof = hist.u.iter().fold(0.0f64, |m, u| m.max(u[3 * roof].abs()));
    let peak_shear = hist.base_shear.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(
        peak_roof > 1e-3 && peak_roof < 0.5,
        "roof drift {peak_roof}"
    );
    assert!(peak_shear > 0.0);
    assert!(
        hist.energy_balance_error() < 2e-2,
        "energy balance {}",
        hist.energy_balance_error()
    );
    // Damping and hysteresis both remove energy over the record.
    assert!(*hist.damping_energy.last().unwrap() > 0.0);
}

#[test]
fn frame_g5_time_history_replays_bit_identically() {
    let run = || {
        let (mut f, left) = rc_frame(2, 1);
        let ground = ground_motion(0.01, 2.0);
        let hist = f
            .newmark(&ground, 0.01, (1.0, 0.0), Rayleigh { a0: 0.3, a1: 0.002 })
            .unwrap();
        let roof = *left.last().unwrap();
        hist.u
            .iter()
            .map(|u| u[3 * roof].to_bits())
            .collect::<Vec<u64>>()
    };
    assert_eq!(run(), run());
}

#[test]
fn frame_falsifier_bad_inputs_are_refused() {
    let mut f = Frame2d::new(Geometry::Linear);
    let a = f.add_node(0.0, 0.0);
    let b = f.add_node(0.0, 0.0);
    assert!(
        f.add_element(a, b, 5, 0.0, &elastic).is_err(),
        "zero length"
    );
    let c = f.add_node(1.0, 0.0);
    assert!(
        f.add_element(a, c, 9, 0.0, &elastic).is_err(),
        "unsupported Lobatto count"
    );
    assert!(
        f.add_element(a, 99, 5, 0.0, &elastic).is_err(),
        "unknown node"
    );
    assert!(f.static_load(&[1.0], 1).is_err(), "wrong load length");
}

#[test]
fn frame_sustained_gravity_preserves_static_equilibrium() {
    let (l, m, g) = (3.0, 2000.0, 9.806_65);
    for geometry in [Geometry::Linear, Geometry::Corotational] {
        let mut frame = Frame2d::new(geometry);
        let base = frame.add_node(0.0, 0.0);
        let top = frame.add_node(0.0, l);
        frame.fix(base, [true; 3]);
        frame.fix(top, [true, false, true]);
        frame.add_element(base, top, 5, 0.0, &elastic).unwrap();
        frame.add_mass(top, m);
        let mut gravity = vec![0.0; frame.ndof()];
        gravity[3 * top + 1] = -m * g;
        frame.static_load(&gravity, 1).unwrap();
        let equilibrium = frame.displacements().to_vec();
        let settlement = m * g * l / (E * A);
        assert!((equilibrium[3 * top + 1] + settlement).abs() < 1e-12);
        let history = frame
            .newmark_with_load(
                &[0.0; 201],
                1e-4,
                (1.0, 0.0),
                Rayleigh { a0: 0.2, a1: 1e-5 },
                &gravity,
            )
            .unwrap();
        for u in &history.u {
            assert!(
                (u[3 * top + 1] - equilibrium[3 * top + 1]).abs() < 1e-8 * settlement,
                "gravity equilibrium changed: {} -> {}",
                equilibrium[3 * top + 1],
                u[3 * top + 1]
            );
        }
        assert!((frame.element_forces(0)[0] + m * g).abs() < 1e-8 * m * g);
        assert!(history.kinetic_energy.iter().all(|e| *e < 1e-16));
    }
}

#[test]
fn frame_sustained_load_response_superposes_and_accounts_for_work() {
    let (l, m) = (3.0, 2000.0);
    let mut frame = Frame2d::new(Geometry::Linear);
    let base = frame.add_node(0.0, 0.0);
    let top = frame.add_node(0.0, l);
    frame.fix(base, [true; 3]);
    frame.fix(top, [false, true, false]);
    frame.add_element(base, top, 5, 0.0, &elastic).unwrap();
    frame.add_mass(top, m);
    let mut loaded = frame.clone();
    let mut preload = vec![0.0; frame.ndof()];
    preload[3 * top] = 2e4;
    loaded.static_load(&preload, 1).unwrap();
    let u0 = loaded.displacements()[3 * top];
    let omega = (3.0 * E * I / (m * l.powi(3))).sqrt();
    let dt = 2.0 * std::f64::consts::PI / (200.0 * omega);
    let ground: Vec<f64> = (0..=375)
        .map(|i| 2.0 * (omega * i as f64 * dt).sin())
        .collect();
    let damping = Rayleigh { a0: 0.4, a1: 0.0 };
    let unloaded = frame.newmark(&ground, dt, (1.0, 0.0), damping).unwrap();
    let held = loaded
        .newmark_with_load(&ground, dt, (1.0, 0.0), damping, &preload)
        .unwrap();
    for k in 0..ground.len() {
        let displacement = held.u[k][3 * top] - u0;
        assert!((displacement - unloaded.u[k][3 * top]).abs() < 1e-10);
        let preload_work = preload[3 * top] * displacement;
        assert!((held.input_energy[k] - unloaded.input_energy[k] - preload_work).abs() < 1e-6);
        assert!((held.internal_work[k] - unloaded.internal_work[k] - preload_work).abs() < 1e-6);
    }
    assert!(held.energy_balance_error() < 1e-8);

    // Continuing a moving state must account for its initial kinetic energy.
    let continuation = loaded
        .newmark_with_load(&[0.0; 201], dt, (1.0, 0.0), damping, &preload)
        .unwrap();
    assert!(continuation.kinetic_energy[0] > 1.0);
    assert!(continuation.energy_balance_error() < 1e-8);
}

#[test]
fn frame_sustained_compression_retains_the_softened_vibration_frequency() {
    let (l, m) = (3.0, 2000.0);
    let (mut frame, tip) = cantilever(Geometry::Corotational, l, 1);
    frame.add_mass(tip, m);
    let omega_unloaded = frame.natural_frequencies().unwrap()[0];
    let p_euler = std::f64::consts::PI.powi(2) * E * I / (4.0 * l * l);
    let mut compression = vec![0.0; frame.ndof()];
    compression[3 * tip] = -0.2 * p_euler;
    frame.static_load(&compression, 2).unwrap();
    let omega = frame.natural_frequencies().unwrap()[0];
    assert!(omega < 0.95 * omega_unloaded);
    let period = 2.0 * std::f64::consts::PI / omega;
    let dt = period / 400.0;
    let amplitude = 0.01;
    let ground: Vec<f64> = (0..=800)
        .map(|i| {
            if i <= 200 {
                amplitude * (omega * i as f64 * dt).sin()
            } else {
                0.0
            }
        })
        .collect();
    let history = frame
        .newmark_with_load(
            &ground,
            dt,
            (0.0, 1.0),
            Rayleigh { a0: 0.0, a1: 0.0 },
            &compression,
        )
        .unwrap();
    // The small transverse motion obeys the gravity-loaded tangent oscillator.
    // After the resonant half-sine ends, its exact response is a free cosine.
    let peak = amplitude * std::f64::consts::PI / (2.0 * omega * omega);
    for i in (200..=800).step_by(25) {
        let exact = -peak * (omega * (i as f64 * dt - 0.5 * period)).cos();
        assert!(
            (history.u[i][3 * tip + 1] - exact).abs() < 3e-3 * peak,
            "step {i}: {} vs {exact} at compressed frequency {omega}",
            history.u[i][3 * tip + 1]
        );
    }
}

#[test]
fn frame_sustained_load_admission_preserves_the_committed_state() {
    let (mut frame, _) = cantilever(Geometry::Linear, 3.0, 1);
    let initial = frame.displacements().to_vec();
    let damping = Rayleigh { a0: 0.0, a1: 0.0 };
    for load in [vec![0.0; 1], vec![f64::NAN; frame.ndof()]] {
        let error = frame
            .newmark_with_load(&[0.0, 0.0], 0.01, (1.0, 0.0), damping, &load)
            .unwrap_err();
        assert!(matches!(error, fs_solid::SolidError::InvalidInput { .. }));
        assert_eq!(frame.displacements(), initial);
    }
}

fn nonlinear_damping_frame() -> Frame2d {
    let mut frame = Frame2d::new(Geometry::Corotational);
    let base = frame.add_node(0.0, 0.0);
    let tip = frame.add_node(1.0, 0.0);
    frame.fix(base, [true; 3]);
    frame.fix(tip, [true, false, true]);
    frame
        .add_element(base, tip, 3, 0.0, &|| SectionModel::Elastic {
            ea: 1e4,
            ei: 1.0,
        })
        .unwrap();
    frame.add_mass(tip, 1.0);
    frame
}

#[test]
fn frame_g3_split_nonlinear_record_retains_initial_rayleigh_damping() {
    let mut whole = nonlinear_damping_frame();
    let mut split = whole.clone();
    let damping = Rayleigh { a0: 0.1, a1: 0.03 };
    let dt = 0.002;
    let ground: Vec<f64> = (0..=1000)
        .map(|i| 0.4 * (3.4 * i as f64 * dt).sin())
        .collect();
    let expected = whole.newmark(&ground, dt, (0.0, 1.0), damping).unwrap();
    let cut = 413;
    let first = split
        .newmark(&ground[..=cut], dt, (0.0, 1.0), damping)
        .unwrap();
    let mut changed_law = split.clone();
    changed_law.reset_rayleigh_reference();
    let second = split
        .newmark(&ground[cut..], dt, (0.0, 1.0), damping)
        .unwrap();
    let refitted = changed_law
        .newmark(&ground[cut..], dt, (0.0, 1.0), damping)
        .unwrap();
    let mut refit_difference = 0.0_f64;
    for (i, u) in second.u.iter().enumerate() {
        for (actual, full) in u.iter().zip(&expected.u[cut + i]) {
            assert!((actual - full).abs() < 5e-9);
        }
        refit_difference = refit_difference.max((refitted.u[i][4] - u[4]).abs());
    }
    assert!(refit_difference > 1e-4, "the split must change the tangent");
    let joined_loss = first.damping_energy.last().unwrap() + second.damping_energy.last().unwrap();
    assert!((joined_loss - expected.damping_energy.last().unwrap()).abs() < 1e-9);
    assert!(second.damping_energy.windows(2).all(|e| e[1] >= e[0]));
}

#[test]
fn frame_g0_damping_admission_is_unconditional_and_preserves_state() {
    let mut frame = nonlinear_damping_frame();
    let valid = Rayleigh { a0: 0.1, a1: 0.03 };
    frame
        .newmark(&[0.0, 0.2, 0.4], 0.002, (0.0, 1.0), valid)
        .unwrap();
    let before = frame.displacements().to_vec();
    let forces = frame.element_forces(0);
    let mut baseline = frame.clone();
    for (damping, ground, direction) in [
        (Rayleigh { a0: -1.0, a1: 0.0 }, [0.0, 0.0], (0.0, 1.0)),
        (Rayleigh { a0: 0.0, a1: -1.0 }, [0.0, 0.0], (0.0, 1.0)),
        (
            Rayleigh {
                a0: f64::NAN,
                a1: 0.0,
            },
            [0.0, 0.0],
            (0.0, 1.0),
        ),
        (
            Rayleigh {
                a0: 0.0,
                a1: f64::INFINITY,
            },
            [0.0, 0.0],
            (0.0, 1.0),
        ),
        (
            Rayleigh {
                a0: 0.0,
                a1: f64::MAX,
            },
            [0.0, 0.0],
            (0.0, 1.0),
        ),
        (valid, [0.0, f64::NAN], (0.0, 1.0)),
        (valid, [0.0, 0.0], (f64::INFINITY, 1.0)),
    ] {
        let error = frame
            .newmark(&ground, 0.002, direction, damping)
            .unwrap_err();
        assert!(matches!(error, fs_solid::SolidError::InvalidInput { .. }));
        assert_eq!(frame.displacements(), before);
        assert_eq!(frame.element_forces(0), forces);
    }
    let continuation = [0.4, 0.3, 0.2, 0.1];
    assert_eq!(
        frame
            .newmark(&continuation, 0.002, (0.0, 1.0), valid)
            .unwrap(),
        baseline
            .newmark(&continuation, 0.002, (0.0, 1.0), valid)
            .unwrap(),
    );
}

#[test]
fn frame_g0_initial_buckling_cannot_become_negative_damping() {
    let mut frame = Frame2d::new(Geometry::Corotational);
    let base = frame.add_node(0.0, 0.0);
    let tip = frame.add_node(1.0, 0.0);
    frame.fix(base, [true; 3]);
    frame.fix(tip, [false, false, true]);
    frame
        .add_element(base, tip, 3, 0.0, &|| SectionModel::Elastic {
            ea: 1e4,
            ei: 1.0,
        })
        .unwrap();
    frame.add_mass(tip, 1.0);
    let mut compression = vec![0.0; frame.ndof()];
    compression[3 * tip] = -20.0;
    frame.static_load(&compression, 1).unwrap();
    frame.fix(tip, [true, false, true]);
    // At L=0.998, Kyy = 12/L^2 - 20/L < 0. A positive stiffness
    // coefficient alone would manufacture negative damping after buckling.
    let initial = frame.displacements().to_vec();
    let error = frame
        .newmark_with_load(
            &[0.0, 0.0],
            0.001,
            (0.0, 1.0),
            Rayleigh { a0: 0.0, a1: 0.1 },
            &compression,
        )
        .unwrap_err();
    assert!(matches!(error, fs_solid::SolidError::InvalidInput { .. }));
    assert_eq!(frame.displacements(), initial);
    // Instability itself is still represented. Zero loss, mass loss, and a
    // combined C made nonnegative by mass loss remain valid models.
    for damping in [
        Rayleigh { a0: 0.0, a1: 0.0 },
        Rayleigh { a0: 2.0, a1: 0.0 },
        Rayleigh { a0: 2.0, a1: 0.1 },
    ] {
        let history = frame
            .clone()
            .newmark_with_load(&[0.0, 0.0], 0.001, (0.0, 1.0), damping, &compression)
            .unwrap();
        assert_eq!(history.damping_energy, vec![0.0, 0.0]);
    }
}

#[test]
fn frame_g3_added_member_invalidates_the_damping_reference() {
    let mut changed = nonlinear_damping_frame();
    let mut fresh = changed.clone();
    let damping = Rayleigh { a0: 0.1, a1: 0.03 };
    changed.newmark(&[0.0], 0.002, (0.0, 1.0), damping).unwrap();
    for frame in [&mut changed, &mut fresh] {
        frame
            .add_element(0, 1, 3, 0.0, &|| SectionModel::Elastic { ea: 1e4, ei: 1.0 })
            .unwrap();
    }
    let ground = [0.0, 0.1, 0.2, 0.3, 0.4];
    assert_eq!(
        changed
            .newmark(&ground, 0.002, (0.0, 1.0), damping)
            .unwrap(),
        fresh.newmark(&ground, 0.002, (0.0, 1.0), damping).unwrap(),
    );
}

#[test]
fn frame_newmark_matches_fs_time_generalized_alpha_on_linear_sdof() {
    // 1-DOF linear cantilever (base fixed, tip axial & rotation fixed, tip transverse free)
    // with stiffness k = 12 EI / L^3 and lumped mass m = 100 kg under constant tip force F.
    let l = 2.0_f64;
    let ei = 1.0e5;
    let m = 100.0;
    let k = 12.0 * ei / l.powi(3);
    let a0 = 0.2;
    let a1 = 0.004;
    let c = a0 * m + a1 * k;
    let force_n = 500.0;
    let dt = 0.002;
    let steps = 40usize;

    let mut frame = Frame2d::new(Geometry::Linear);
    let base = frame.add_node(0.0, 0.0);
    let tip = frame.add_node(l, 0.0);
    frame.fix(base, [true, true, true]);
    frame.fix(tip, [true, false, true]);
    frame
        .add_element(base, tip, 3, 0.0, &|| SectionModel::Elastic {
            ea: 1.0e8,
            ei,
        })
        .unwrap();
    frame.add_mass(tip, m);
    let mut load = vec![0.0; frame.ndof()];
    load[3 * tip + 1] = force_n;
    let ground = vec![0.0; steps + 1];
    let hist = frame
        .newmark_with_load(&ground, dt, (0.0, 1.0), Rayleigh { a0, a1 }, &load)
        .unwrap();

    let ga = fs_time::GeneralizedAlpha::new(&[m], &[c], &[k], 1, dt, 1.0);
    let mut q = [0.0_f64];
    let mut v = [0.0_f64];
    let mut a = [force_n / m];
    for step in 1..=steps {
        fs_time::galpha_step(&ga, &mut q, &mut v, &mut a, &[force_n]);
        let actual_u = hist.u[step][3 * tip + 1];
        assert!(
            (actual_u - q[0]).abs() < 1.0e-11,
            "step {step}: frame u={actual_u} vs fs-time ga={}",
            q[0]
        );
    }
}
