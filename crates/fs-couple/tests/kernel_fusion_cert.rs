//! Kernel fusion certification suite (bead frankensim-rc-1109-root-3gc12.29.60).
//!
//! For each candidate kernel in `fs-couple`:
//! 1. Compares the fused / declared fast mode against its plain strict reference
//!    on 1,000 deterministic pseudorandom inputs and asserts agreement within the
//!    declared bound (recording max absolute and relative differences).
//! 2. Times before (plain) and after (fused) over 5 repeats on the same host and
//!    logs median timing, speedup, and difference.

use std::hint::black_box;
use std::time::Instant;

use fs_couple::fiber_pad::{self, State as FeltState, prepared::Site as FastFeltSite};
use fs_couple::modal_acoustic_time::{ModalAcousticState, ModalAcousticTimeBudget};
use fs_couple::reed_bore::{FastSolveStats, ReedSolverMode, solve_reed_wave_mode};
use fs_couple::render::ReedBoreVoice;
use fs_couple::render::plate::impact::linear::{
    LinearImpactConfig, LinearImpactSystem, VolumeConnection,
};
use fs_couple::render::plate::impact::{BodyPotential, ImpactBody, VolumeSpring};
use fs_couple::render::schedule::force::coupled::contact::multiple::MultiContactConfig;
use fs_couple::render::schedule::force::coupled::contact::{
    ModalContactConfig, solve_opening_contact,
};
use fs_couple::render::schedule::force::coupled::{ModalCouplingConfig, PreparedModalBudget};
use fs_couple::thin_plate::PlateBank;
use fs_dcontact::Obstacle;
use fs_duct::{Duct, Segment, Termination};
use fs_exec::CancelGate;
use fs_material::WoolFelt;
use fs_material::gas::{GasSpec, GasState};
use fs_scenario::BeatingReed;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform in [lo, hi).
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform()
    }
}

fn median5(mut v: [f64; 5]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[2]
}

fn build_drum_system(
    prepared: bool,
    fast_probe: bool,
    initial_states: &[ModalAcousticState],
    gate: &CancelGate,
) -> LinearImpactSystem {
    // 10-mode two-head drum + rigid stick + sealed-air cavity + Hertz/Hunt-Crossley tip contact,
    // matching `fs-diaphragm-live`'s exact coordinate structure (1 stick + 6 batter + 3 resonant).
    let batter_omegas = [1285.6, 2055.2, 2055.2, 2743.0, 2743.0, 2814.5];
    let resonant_omegas = [1659.5, 2652.0, 2652.0];
    let bodies = vec![
        ImpactBody {
            potential: BodyPotential::Linear(vec![0.0]),
            initial: vec![initial_states[0]],
            damping_per_s: vec![0.0],
        },
        ImpactBody {
            potential: BodyPotential::Linear(batter_omegas.to_vec()),
            initial: initial_states[1..7].to_vec(),
            damping_per_s: vec![12.0; 6],
        },
        ImpactBody {
            potential: BodyPotential::Linear(resonant_omegas.to_vec()),
            initial: initial_states[7..10].to_vec(),
            damping_per_s: vec![15.0; 3],
        },
    ];
    let mut row = vec![0.0; 10];
    row[0] = 1.0 / 0.00724_f64.sqrt();
    row[1] = -3.8;
    row[2] = -2.1;
    row[3] = 1.4;
    row[4] = -1.9;
    row[5] = 0.8;
    row[6] = -2.4;
    let contact = Obstacle::new(
        row,
        1,
        10,
        vec![0.0],
        vec![1.0],
        5.84e7,
        1.5,
        "drum stick certification".into(),
    )
    .expect("obstacle")
    .with_internal_loss(0.05)
    .expect("loss");
    let areas = vec![0.0, 0.42, 0.0, 0.0, 0.0, 0.0, -0.18, -0.55, 0.0, 0.0];
    let volumes = vec![VolumeConnection {
        spring: VolumeSpring {
            bulk_modulus_pa: 1.418e5,
            volume_m3: 0.015,
            areas,
        },
        reference_area_m2: 0.10,
    }];
    let cfg = LinearImpactConfig {
        sample_rate_hz: 192_000,
        max_steps: 1_000_000,
        maximum_generalized_force: 1e6,
        component: ModalAcousticTimeBudget {
            maximum_total_energy_j: 20.0,
            ..ModalAcousticTimeBudget::audible_reference()
        },
        coupling: ModalCouplingConfig {
            max_modes: 64,
            max_connections: 8,
            max_setup_terms: 100_000,
            nyquist_guard_fraction: 0.9,
            maximum_total_energy_j: 20.0,
            maximum_abs_pressure_pa: 1e6,
            maximum_abs_connection_force_n: 1e5,
            solve_relative_tolerance: 1e-10,
            energy_absolute_tolerance_j: 1e-9,
            energy_relative_tolerance: 1e-6,
        },
        contact: ModalContactConfig {
            max_iterations: 100,
            maximum_force_n: 1e4,
            maximum_penetration_m: 0.01,
            force_absolute_tolerance_n: 1e-9,
            force_relative_tolerance: 1e-9,
        },
        multiple: MultiContactConfig {
            max_contacts: 32,
            max_sweeps: 100,
            max_setup_terms: 100_000,
        },
    };
    if prepared {
        let budget = PreparedModalBudget {
            max_modes: 64,
            max_dense_bytes: 64 * 1024 * 1024,
            max_multiply_terms: 10_000_000_000,
        };
        LinearImpactSystem::new_prepared(
            bodies,
            vec![contact],
            volumes,
            Vec::new(),
            cfg,
            budget,
            fast_probe,
            gate,
        )
        .expect("prepared drum")
    } else {
        LinearImpactSystem::new_with_dampers(bodies, vec![contact], volumes, Vec::new(), cfg, gate)
            .expect("ordinary drum")
    }
}

#[test]
fn certify_modal_bank_prepared_vs_ordinary_1000_inputs_and_5_repeats() {
    let gate = CancelGate::new_clock_free();
    let mut rng = Rng::new(0x1111_2222_3333_4444);

    // 1,000 random single-step state/force transitions (spanning both free flight
    // and active Hertz/Hunt-Crossley contact).
    let mut max_state_abs = 0.0_f64;
    let mut max_state_rel = 0.0_f64;
    let mut max_energy_rel = 0.0_f64;
    let mut contact_cases = 0usize;

    // Build once with zero initial state and step through 1,000 random external-force
    // + contact-crossing steps from a struck trajectory so both systems see 1,000
    // distinct random inputs without paying 1,000 cold constructions.
    let root = 0.00724_f64.sqrt();
    let mut init = vec![ModalAcousticState::default(); 10];
    init[0] = ModalAcousticState {
        displacement_m_sqrt_kg: 1.5e-5 * root,
        velocity_m_sqrt_kg_per_s: 2.0 * root,
    };
    let mut plain = build_drum_system(false, false, &init, &gate);
    let mut fused = build_drum_system(true, true, &init, &gate);

    let mut forces = Vec::with_capacity(1_000);
    for _ in 0..1_000 {
        let mut f = [0.0; 10];
        for slot in &mut f {
            *slot = rng.range(-0.5, 0.5);
        }
        forces.push(f);
    }

    for (step, f) in forces.iter().enumerate() {
        let fp = plain.step(f, &gate).expect("plain step");
        let ff = fused.step(f, &gate).expect("fused step");
        if fp.nonlinear_iterations > 0 {
            contact_cases += 1;
        }
        let sp = plain.state();
        let sf = fused.state();
        let scale = sp.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1e-12);
        for (&a, &b) in sp.iter().zip(sf) {
            let d = (a - b).abs();
            max_state_abs = max_state_abs.max(d);
            max_state_rel = max_state_rel.max(d / scale);
        }
        let escale = fp.stored_energy_j.abs().max(1e-12);
        max_energy_rel = max_energy_rel.max((fp.stored_energy_j - ff.stored_energy_j).abs() / escale);
        assert!(
            max_state_rel < 1e-8,
            "modal bank diverged at step {step}: rel={max_state_rel:e} abs={max_state_abs:e}"
        );
    }
    assert!(contact_cases > 50, "expected >50 active contact steps, got {contact_cases}");

    // 5-repeat timing across 1,000 coupled steps (same random force schedule).
    let mut plain_t = [0.0; 5];
    let mut fused_t = [0.0; 5];
    for rep in 0..5 {
        let mut p = build_drum_system(false, false, &init, &gate);
        let t0 = Instant::now();
        for f in &forces {
            black_box(p.step(f, &gate).expect("plain timed"));
        }
        plain_t[rep] = t0.elapsed().as_secs_f64();

        let mut u = build_drum_system(true, true, &init, &gate);
        let t1 = Instant::now();
        for f in &forces {
            black_box(u.step(f, &gate).expect("fused timed"));
        }
        fused_t[rep] = t1.elapsed().as_secs_f64();
    }
    let mp = median5(plain_t);
    let mf = median5(fused_t);
    let profile = if cfg!(debug_assertions) { "debug" } else { "release" };
    println!(
        "CERT_MODAL_BANK\tprofile={profile}\tsteps=1000\tcontact_steps={contact_cases}\t\
         plain_median_s={mp:.6}\tfused_median_s={mf:.6}\tspeedup={:.3}x\t\
         max_state_abs={max_state_abs:e}\tmax_state_rel={max_state_rel:e}\tmax_energy_rel={max_energy_rel:e}",
        mp / mf.max(f64::MIN_POSITIVE)
    );
}

#[test]
fn certify_contact_probes_secant_vs_bisection_1000_inputs_and_5_repeats() {
    let mut rng = Rng::new(0x2222_3333_4444_5555);
    let cfg = ModalContactConfig {
        max_iterations: 100,
        maximum_force_n: 1e4,
        maximum_penetration_m: 0.01,
        force_absolute_tolerance_n: 1e-9,
        force_relative_tolerance: 1e-9,
    };

    struct Case {
        law: Obstacle,
        x0: f64,
        free: f64,
        compliance: f64,
        dt: f64,
    }

    let mut cases = Vec::with_capacity(1_000);
    for _ in 0..1_000 {
        let alpha = rng.range(1.0, 3.5);
        let stiffness = 10.0_f64.powf(rng.range(6.0, 8.5));
        let loss = rng.range(0.0, 0.35);
        let gap = rng.range(-1e-5, 2e-5);
        let x0 = gap + rng.range(-2e-5, 3e-4);
        let free = gap + rng.range(1e-6, 4e-4);
        let compliance = 10.0_f64.powf(rng.range(-7.0, -4.5));
        let dt = 1.0 / (48_000.0 * rng.range(1.0, 16.0));
        let law = Obstacle::new(
            vec![-1.0],
            1,
            1,
            vec![gap],
            vec![1.0],
            stiffness,
            alpha,
            "contact probe certification".into(),
        )
        .expect("obstacle")
        .with_internal_loss(loss)
        .expect("loss");
        // Keep only cases admitted below the force ceiling.
        if solve_opening_contact(&law, x0, free, compliance, dt, cfg, false).is_ok() {
            cases.push(Case { law, x0, free, compliance, dt });
        }
    }
    while cases.len() < 1_000 {
        let alpha = rng.range(1.2, 2.5);
        let stiffness = 10.0_f64.powf(rng.range(6.0, 7.8));
        let loss = rng.range(0.0, 0.25);
        let gap = 0.0;
        let x0 = rng.range(-1e-5, 1.5e-4);
        let free = rng.range(1e-6, 2e-4);
        let compliance = 10.0_f64.powf(rng.range(-6.5, -4.5));
        let dt = 1.0 / 192_000.0;
        let law = Obstacle::new(
            vec![-1.0],
            1,
            1,
            vec![gap],
            vec![1.0],
            stiffness,
            alpha,
            "contact probe certification".into(),
        )
        .expect("obstacle")
        .with_internal_loss(loss)
        .expect("loss");
        if solve_opening_contact(&law, x0, free, compliance, dt, cfg, false).is_ok() {
            cases.push(Case { law, x0, free, compliance, dt });
        }
    }

    let mut max_abs = 0.0_f64;
    let mut max_rel = 0.0_f64;
    let mut strict_iters = 0usize;
    let mut fast_iters = 0usize;
    for (idx, c) in cases.iter().enumerate() {
        let (r_strict, it_s) =
            solve_opening_contact(&c.law, c.x0, c.free, c.compliance, c.dt, cfg, false)
                .expect("strict solves");
        let (r_fast, it_f) =
            solve_opening_contact(&c.law, c.x0, c.free, c.compliance, c.dt, cfg, true)
                .expect("fast secant solves");
        strict_iters += it_s;
        fast_iters += it_f;
        let diff = (r_fast - r_strict).abs();
        let scale = 1.0_f64.max(r_strict.abs());
        max_abs = max_abs.max(diff);
        max_rel = max_rel.max(diff / scale);
        assert!(
            diff <= 1e-6 * scale,
            "contact probe mismatch on case {idx}: strict={r_strict:e} fast={r_fast:e} diff={diff:e}"
        );
    }

    let mut strict_t = [0.0; 5];
    let mut fast_t = [0.0; 5];
    for rep in 0..5 {
        let mut s_acc = 0.0;
        let t0 = Instant::now();
        for _ in 0..10 {
            for c in &cases {
                s_acc += solve_opening_contact(&c.law, c.x0, c.free, c.compliance, c.dt, cfg, false)
                    .expect("strict")
                    .0;
            }
        }
        strict_t[rep] = t0.elapsed().as_secs_f64();
        black_box(s_acc);

        let mut f_acc = 0.0;
        let t1 = Instant::now();
        for _ in 0..10 {
            for c in &cases {
                f_acc += solve_opening_contact(&c.law, c.x0, c.free, c.compliance, c.dt, cfg, true)
                    .expect("fast")
                    .0;
            }
        }
        fast_t[rep] = t1.elapsed().as_secs_f64();
        black_box(f_acc);
    }
    let ms = median5(strict_t);
    let mf = median5(fast_t);
    let profile = if cfg!(debug_assertions) { "debug" } else { "release" };
    println!(
        "CERT_CONTACT_PROBES\tprofile={profile}\tcases=1000\tstrict_avg_iters={:.2}\t\
         fast_avg_iters={:.2}\tplain_median_s={ms:.6}\tfused_median_s={mf:.6}\tspeedup={:.3}x\t\
         max_abs_n={max_abs:e}\tmax_rel={max_rel:e}",
        strict_iters as f64 / 1000.0,
        fast_iters as f64 / 1000.0,
        ms / mf.max(f64::MIN_POSITIVE)
    );
}

#[test]
fn certify_felt_step_prepared_vs_reference_1000_inputs_and_5_repeats() {
    let mut rng = Rng::new(0x3333_4444_5555_6666);
    let law = WoolFelt::new(1.0785e7, 0.2, 2.51, 3.21, 0.25, 0.8).expect("felt law");
    let thickness = 0.008;
    let area = 1.2e-4;
    let dt = 1.0 / 48_000.0;

    struct Case {
        state: FeltState,
        start_m: f64,
        free_m: f64,
        compliance: f64,
        rate: f64,
        warm: f64,
    }

    let mut cases = Vec::with_capacity(1_000);
    for idx in 0..1_000 {
        let eps_max = if idx % 3 == 0 { 0.0 } else { rng.range(0.01, 0.35) };
        let sig_max = if eps_max == 0.0 {
            0.0
        } else {
            law.f_ref * (eps_max / law.eps_ref).powf(law.p)
        };
        let state = FeltState { eps_max, sig_max };
        let start_m = rng.range(0.0, 0.45 * thickness);
        let free_m = (start_m + rng.range(-1e-4, 4e-4)).max(1e-6);
        let compliance = 10.0_f64.powf(rng.range(-6.0, -4.0));
        let rate = if idx % 2 == 0 { 0.0 } else { rng.range(0.0, 5.0e3) };
        let ref_f = fiber_pad::rate_solve(
            &law, &state, start_m, free_m, compliance, thickness, area, rate, dt,
        )
        .expect("ref felt solves");
        let warm = (ref_f * rng.range(0.85, 1.15)).max(0.0);
        cases.push(Case { state, start_m, free_m, compliance, rate, warm });
    }

    let mut max_abs = 0.0_f64;
    let mut max_rel = 0.0_f64;
    for (idx, c) in cases.iter().enumerate() {
        let ref_f = fiber_pad::rate_solve(
            &law, &c.state, c.start_m, c.free_m, c.compliance, thickness, area, c.rate, dt,
        )
        .expect("ref felt");
        let site = FastFeltSite::new(&law, &c.state, c.start_m, thickness, area).with_rate(c.rate, dt);
        let fast_f = site.solve(c.free_m, c.compliance, c.warm).expect("fast felt");
        let diff = (fast_f - ref_f).abs();
        let scale = 1.0_f64.max(ref_f.abs());
        max_abs = max_abs.max(diff);
        max_rel = max_rel.max(diff / scale);
        assert!(
            diff <= 1e-9 * scale,
            "felt step mismatch at case {idx}: ref={ref_f:e} fast={fast_f:e} diff={diff:e}"
        );
    }

    let mut ref_t = [0.0; 5];
    let mut fast_t = [0.0; 5];
    for rep in 0..5 {
        let mut r_acc = 0.0;
        let t0 = Instant::now();
        for _ in 0..10 {
            for c in &cases {
                r_acc += fiber_pad::rate_solve(
                    &law, &c.state, c.start_m, c.free_m, c.compliance, thickness, area, c.rate, dt,
                )
                .expect("ref");
            }
        }
        ref_t[rep] = t0.elapsed().as_secs_f64();
        black_box(r_acc);

        let mut f_acc = 0.0;
        let t1 = Instant::now();
        for _ in 0..10 {
            for c in &cases {
                let site = FastFeltSite::new(&law, &c.state, c.start_m, thickness, area)
                    .with_rate(c.rate, dt);
                f_acc += site.solve(c.free_m, c.compliance, c.warm).expect("fast");
            }
        }
        fast_t[rep] = t1.elapsed().as_secs_f64();
        black_box(f_acc);
    }
    let mr = median5(ref_t);
    let mf = median5(fast_t);
    let profile = if cfg!(debug_assertions) { "debug" } else { "release" };
    println!(
        "CERT_FELT_STEP\tprofile={profile}\tcases=1000\tplain_median_s={mr:.6}\t\
         fused_median_s={mf:.6}\tspeedup={:.3}x\tmax_abs_n={max_abs:e}\tmax_rel={max_rel:e}",
        mr / mf.max(f64::MIN_POSITIVE)
    );
}

#[test]
fn certify_aperture_solve_fast_newton_vs_strict_1000_inputs_and_5_repeats() {
    let mut rng = Rng::new(0x4444_5555_6666_7777);
    let gas = GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101_325.0).expect("air");
    let rho = gas.density;
    let r = 0.0022;
    let zc = gas.density * gas.sound_speed / (core::f64::consts::PI * r * r);
    let reed = BeatingReed {
        rest_opening_m: 4.0e-4,
        width_m: 0.013,
        closing_pressure_pa: 6_000.0,
        blowing_pressure_pa: 2_800.0,
        attack_s: 0.008,
        mass_kg: 0.0,
        stiffness_n_m: 0.0,
        damping_ratio: 0.35,
    };

    struct Case {
        r0: f64,
        p_minus_hist: f64,
        p_m: f64,
        guess: f64,
        u_body: f64,
    }

    let mut cases = Vec::with_capacity(1_000);
    for _ in 0..1_000 {
        let r0 = rng.range(-0.15, 0.15);
        let p_m = rng.range(300.0, 5_500.0);
        let p_minus_hist = rng.range(-1_500.0, 1_500.0);
        let u_body = rng.range(-1e-5, 1e-5);
        let mut dummy = FastSolveStats::default();
        let strict = solve_reed_wave_mode(
            ReedSolverMode::Strict, reed, rho, zc, r0, p_minus_hist, p_m, 0.25 * p_m, u_body,
            &mut dummy,
        )
        .expect("strict reed");
        // Realistic warm-seeded guess (within ±150 Pa of previous sample).
        let guess = strict + rng.range(-150.0, 150.0);
        cases.push(Case { r0, p_minus_hist, p_m, guess, u_body });
    }

    let mut max_abs_pa = 0.0_f64;
    let mut max_rel = 0.0_f64;
    let mut stats = FastSolveStats::default();
    let mut dummy = FastSolveStats::default();
    for (idx, c) in cases.iter().enumerate() {
        let p_strict = solve_reed_wave_mode(
            ReedSolverMode::Strict, reed, rho, zc, c.r0, c.p_minus_hist, c.p_m, c.guess, c.u_body,
            &mut dummy,
        )
        .expect("strict");
        let p_fast = solve_reed_wave_mode(
            ReedSolverMode::FastNewton, reed, rho, zc, c.r0, c.p_minus_hist, c.p_m, c.guess,
            c.u_body, &mut stats,
        )
        .expect("fast");
        let diff = (p_fast - p_strict).abs();
        let scale = 1.0_f64.max(p_strict.abs());
        max_abs_pa = max_abs_pa.max(diff);
        max_rel = max_rel.max(diff / scale);
        assert!(
            diff <= 1e-7 * scale,
            "aperture solve mismatch at case {idx}: strict={p_strict:e} fast={p_fast:e} diff={diff:e}"
        );
    }

    // 5-repeat micro-kernel timing (1,000 junctions × 20 reps per repeat).
    let mut strict_t = [0.0; 5];
    let mut fast_t = [0.0; 5];
    for rep in 0..5 {
        let mut s_acc = 0.0;
        let t0 = Instant::now();
        for _ in 0..20 {
            for c in &cases {
                s_acc += solve_reed_wave_mode(
                    ReedSolverMode::Strict, reed, rho, zc, c.r0, c.p_minus_hist, c.p_m, c.guess,
                    c.u_body, &mut dummy,
                )
                .expect("strict");
            }
        }
        strict_t[rep] = t0.elapsed().as_secs_f64();
        black_box(s_acc);

        let mut f_acc = 0.0;
        let mut fstats = FastSolveStats::default();
        let t1 = Instant::now();
        for _ in 0..20 {
            for c in &cases {
                f_acc += solve_reed_wave_mode(
                    ReedSolverMode::FastNewton, reed, rho, zc, c.r0, c.p_minus_hist, c.p_m,
                    c.guess, c.u_body, &mut fstats,
                )
                .expect("fast");
            }
        }
        fast_t[rep] = t1.elapsed().as_secs_f64();
        black_box(f_acc);
    }

    // Also time full ReedBoreVoice 0.25s block render (5 repeats).
    let duct = Duct {
        segments: vec![Segment::Cylinder { radius: 0.0022, length: 0.50 }],
    };
    let samples = 12_000usize;
    let mut voice_strict_t = [0.0; 5];
    let mut voice_fast_t = [0.0; 5];
    let mut voice_stats = FastSolveStats::default();
    for rep in 0..5 {
        let mut vs = ReedBoreVoice::new(
            &duct, &gas, reed, Termination::UnflangedOpen, PlateBank::default(), 1.0, 48_000,
            samples, None,
        )
        .expect("voice");
        vs.set_solver_mode(ReedSolverMode::Strict);
        let mut hist = vec![0.0; samples];
        let t0 = Instant::now();
        vs.step_block(&mut hist).expect("strict block");
        voice_strict_t[rep] = t0.elapsed().as_secs_f64();
        black_box(hist[samples - 1]);

        let mut vf = ReedBoreVoice::new(
            &duct, &gas, reed, Termination::UnflangedOpen, PlateBank::default(), 1.0, 48_000,
            samples, None,
        )
        .expect("voice");
        vf.set_solver_mode(ReedSolverMode::FastNewton);
        let mut hist = vec![0.0; samples];
        let t1 = Instant::now();
        vf.step_block(&mut hist).expect("fast block");
        voice_fast_t[rep] = t1.elapsed().as_secs_f64();
        voice_stats = vf.fast_solver_stats();
        black_box(hist[samples - 1]);
    }

    let ms = median5(strict_t);
    let mf = median5(fast_t);
    let mvs = median5(voice_strict_t);
    let mvf = median5(voice_fast_t);
    let profile = if cfg!(debug_assertions) { "debug" } else { "release" };
    println!(
        "CERT_APERTURE_SOLVE\tprofile={profile}\tcases=1000\tfallback_rate={:.4}\t\
         plain_median_s={ms:.6}\tfused_median_s={mf:.6}\tspeedup={:.3}x\t\
         voice_plain_s={mvs:.6}\tvoice_fused_s={mvf:.6}\tvoice_speedup={:.3}x\t\
         voice_fallback_rate={:.4}\tmax_abs_pa={max_abs_pa:e}\tmax_rel={max_rel:e}",
        stats.fallback_rate(),
        ms / mf.max(f64::MIN_POSITIVE),
        mvs / mvf.max(f64::MIN_POSITIVE),
        voice_stats.fallback_rate(),
    );
}
