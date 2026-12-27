//! Conformance, zero-allocation, and closed-form oracle verification for
//! rotational mechanism Components moved into `fs-mbd::component::mechanisms`
//! (bead `frankensim-rc-1109-root-3gc12.10.3`).
//!
//! Verifies:
//! 1. [`fs_mbd::component::mechanisms::CompliantGearMesh`]: `check_component`,
//!    `check_port_tangent`, `check_zero_alloc_propose` (0 warm allocs),
//!    snapshot codec round-trip, closed-form two-flywheel geared torsional
//!    oscillator natural frequency & damped decay, exact angular-momentum
//!    invariant `J_a * omega_a + ratio * J_b * omega_b == const`, thermal-sink
//!    energy/entropy closure, and measured 2nd-order convergence.
//! 2. [`fs_mbd::component::mechanisms::BacklashMesh`]: `check_component`,
//!    `check_port_tangent` (both inside flank AND across a deadband-to-flank
//!    impact crossing!), `check_zero_alloc_propose`, snapshot round-trip,
//!    deadband coast -> elastic/damped flank impact -> elastic rebound (zero
//!    tooth attraction during unloading), exact angular-momentum & first-law
//!    closure, and measured 2nd-order convergence.
//! 3. [`fs_mbd::component::mechanisms::DryClutch`]: `check_component`,
//!    `check_port_tangent`, `check_zero_alloc_propose`, snapshot round-trip,
//!    free two-flywheel clutch engagement reproducing the universal exact
//!    inelastic equal-momentum / slip-heat theorem
//!    `omega_final = (J_a * omega_a0 + ratio * J_b * omega_b0) / (J_a + ratio^2 * J_b)`
//!    and `Q_slip == E_kin_0 - E_kin_final` with exact ledger closure and
//!    measured 2nd-order convergence.

#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System as SysAlloc};
use std::cell::Cell;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_mbd::component::mechanisms::{
    BacklashFlankSpec, BacklashMesh, BacklashMeshState, CompliantGearMesh, DryClutch,
    GearMeshState, MechanismError, ToothGearMesh, ToothGearMeshState,
};
use fs_ports::PortKind;
use fs_ports::component::Component;
use fs_ports::component::conformance::{
    Case, check_component, check_port_tangent, check_zero_alloc_propose,
};
use fs_system::SystemBuilder;
use fs_system::elements::{HeatCapacity, Mass, Motion};

struct CountingAlloc;

thread_local! {
    static COUNTING_ENABLED: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

fn record_alloc() {
    if COUNTING_ENABLED.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        unsafe { SysAlloc.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        unsafe { SysAlloc.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        unsafe { SysAlloc.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { SysAlloc.dealloc(ptr, layout) }
    }
}

fn allocations_of<F: FnOnce()>(f: F) -> usize {
    ALLOC_COUNT.with(|c| c.set(0));
    COUNTING_ENABLED.with(|t| t.set(true));
    f();
    COUNTING_ENABLED.with(|t| t.set(false));
    ALLOC_COUNT.with(Cell::get)
}

fn with_cx<R>(seed: u64, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed,
                kernel_id: 103,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

#[test]
fn compliant_gear_mesh_conformance_zero_alloc_and_damped_geared_flywheel_oracle() {
    // 1. Parameter refusals
    assert!(matches!(
        CompliantGearMesh::new(0.0, 100.0, 1.0),
        Err(MechanismError::Invalid(_))
    ));
    assert!(matches!(
        CompliantGearMesh::new(2.0, 0.0, 1.0),
        Err(MechanismError::Invalid(_))
    ));
    assert!(matches!(
        CompliantGearMesh::new(2.0, 100.0, -0.1),
        Err(MechanismError::Invalid(_))
    ));

    let ratio = 2.5_f64;
    let k = 80.0_f64;
    let c = 0.6_f64;
    let mesh = CompliantGearMesh::new(ratio, k, c).expect("valid gear mesh");

    // 2. Full fs-ports conformance, PortTangent, zero-alloc, snapshot roundtrip
    let s0 = GearMeshState { twist_rad: 0.12 };
    let stale = GearMeshState { twist_rad: -0.45 };
    let inputs = [12.0, 3.5, 310.0];
    with_cx(1, |cx| {
        let case = Case {
            state: &s0,
            stale: &stale,
            dt_s: 0.01,
            inputs: &inputs,
        };
        check_component(&mesh, &case, cx).expect("CompliantGearMesh check_component");
        check_port_tangent(&mesh, &case, 1e-6, 1e-5, cx)
            .expect("CompliantGearMesh check_port_tangent");
        check_zero_alloc_propose(&mesh, &case, 2, 10, |f| allocations_of(f), cx)
            .expect("CompliantGearMesh zero-alloc propose");
    });
    let mut words = Vec::new();
    assert!(mesh.encode_state(&s0, &mut words));
    assert_eq!(mesh.decode_state(&words), Some(s0));

    // 3. Closed-form two-flywheel geared torsional oscillator:
    //    J_a * omega_a' = -tau,  J_b * omega_b' = +ratio * tau
    //    Effective reduced inertia for x = theta_a - ratio * theta_b:
    //      1 / J_eff = 1 / J_a + ratio^2 / J_b
    //      J_eff * x'' + c * x' + k * x = 0
    //    Exact angular momentum invariant:
    //      L = ratio * J_a * omega_a + J_b * omega_b  (Wait: d/dt(ratio*J_a*wa + J_b*wb)
    //        = -ratio*tau + ratio*tau = 0!)
    let j_a = 0.4_f64;
    let j_b = 1.5_f64;
    let inv_j_eff = 1.0 / j_a + ratio * ratio / j_b;
    let j_eff = 1.0 / inv_j_eff;
    let wn = (k / j_eff).sqrt();
    let zeta = c / (2.0 * (k * j_eff).sqrt());
    let wd = wn * (1.0 - zeta * zeta).sqrt();

    let omega_a0 = 10.0_f64;
    let omega_b0 = 1.0_f64;
    let v_rel0 = omega_a0 - ratio * omega_b0;
    let l0 = ratio * j_a * omega_a0 + j_b * omega_b0;
    let e_init = 0.5 * j_a * omega_a0 * omega_a0 + 0.5 * j_b * omega_b0 * omega_b0;
    let c_sink = 500.0_f64;
    let t0 = 300.0_f64;

    let run = |n_steps: usize| -> (f64, f64, f64, f64, f64) {
        let t_final = 0.4_f64;
        let dt = t_final / n_steps as f64;
        let mut b = SystemBuilder::new();
        let n_a = b
            .add_with_tangent(
                "flywheel_a",
                Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, j_a).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: omega_a0,
                },
            )
            .unwrap();
        let n_b = b
            .add_with_tangent(
                "flywheel_b",
                Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, j_b).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: omega_b0,
                },
            )
            .unwrap();
        let n_mesh = b
            .add_with_tangent("mesh", mesh.clone(), GearMeshState { twist_rad: 0.0 })
            .unwrap();
        let n_sink = b
            .add_with_tangent("housing", HeatCapacity::new(c_sink).unwrap(), t0)
            .unwrap();

        let pa = b.port(n_a, "p").unwrap();
        let pb = b.port(n_b, "p").unwrap();
        let ma = b.port(n_mesh, "shaft_a").unwrap();
        let mb = b.port(n_mesh, "shaft_b").unwrap();
        let mh = b.port(n_mesh, "heat").unwrap();
        let sh = b.port(n_sink, "heat").unwrap();
        b.bond(pa, ma).unwrap();
        b.bond(pb, mb).unwrap();
        b.bond(sh, mh).unwrap();

        let mut sys = b.seal().unwrap();
        sys.guess(mh, &[t0]);
        with_cx(2, |cx| {
            for _ in 0..n_steps {
                sys.step(dt, cx).expect("geared flywheel step");
            }
        });

        let ma_end: Motion = *sys.state(n_a).unwrap();
        let mb_end: Motion = *sys.state(n_b).unwrap();
        let mesh_end: GearMeshState = *sys.state(n_mesh).unwrap();
        let t_end: f64 = *sys.state(n_sink).unwrap();

        // Exact angular-momentum invariant & total energy conservation
        let l_end = ratio * j_a * ma_end.velocity_m_s + j_b * mb_end.velocity_m_s;
        assert!(
            (l_end - l0).abs() <= 1e-12,
            "geared angular momentum conserved: {l0} vs {l_end}"
        );
        let e_mech_end = 0.5 * j_a * ma_end.velocity_m_s.powi(2)
            + 0.5 * j_b * mb_end.velocity_m_s.powi(2)
            + 0.5 * k * mesh_end.twist_rad.powi(2);
        let q_sink = c_sink * (t_end - t0);
        assert!(
            ((e_mech_end + q_sink) - e_init).abs() <= 1e-9,
            "geared flywheel mechanical + thermal energy closure: {} vs {}",
            e_mech_end + q_sink,
            e_init
        );
        assert!(sys.ledger().energy_residual_j().abs() <= 1e-9);
        assert!(sys.ledger().entropy_generated_j_per_k() > 0.0);

        // `b.bond(effort_in, flow_in)` enforces common effort (tau_mass == tau_mesh)
        // and flow conservation (omega_mesh == -omega_mass), so mesh.twist_rad == -x_exact.
        let x_exact = -(v_rel0 / wd) * (-zeta * wn * t_final).exp() * (wd * t_final).sin();
        (
            (mesh_end.twist_rad - x_exact).abs(),
            mesh_end.twist_rad,
            x_exact,
            q_sink,
            sys.ledger().entropy_generated_j_per_k(),
        )
    };

    let (e_coarse, _, _, _, _) = run(80);
    let (e_fine, x_m, x_e, q_sink, ent) = run(160);
    let order = (e_coarse / e_fine).log2();
    assert!(
        (order - 2.0).abs() <= 0.05,
        "CompliantGearMesh midpoint order={order:.6} (e_c={e_coarse:.3e}, e_f={e_fine:.3e})"
    );
    assert!(q_sink > 1.0 && ent > 0.0);
    eprintln!(
        "CompliantGearMesh measured temporal order = {order:.6} (x={x_m:.6} vs {x_e:.6}, Q={q_sink:.4} J)"
    );
}

#[test]
fn backlash_mesh_conformance_zero_alloc_deadband_crossing_and_order_oracle() {
    let pos = BacklashFlankSpec {
        stiffness_nm_per_rad: 120.0,
        compression_damping_nms_per_rad: 0.8,
    };
    let neg = BacklashFlankSpec {
        stiffness_nm_per_rad: 90.0,
        compression_damping_nms_per_rad: 0.5,
    };
    let mesh = BacklashMesh::new(-1.5, 0.0, 0.05, pos, neg).expect("valid backlash mesh");

    // 1. Conformance & PortTangent inside flank AND across a deadband-to-flank crossing!
    let s_flank = BacklashMeshState { twist_rad: 0.09 };
    let s_cross = BacklashMeshState { twist_rad: 0.03 }; // starts in gap, enters +flank at 0.05
    let stale = BacklashMeshState { twist_rad: -0.20 };
    let inputs_flank = [4.0, -1.0, 305.0]; // v_rel = 4 - (-1.5)*(-1) = 2.5 rad/s -> compressing
    let inputs_cross = [5.0, 0.0, 305.0]; // dx = 0.05 rad -> x1 = 0.08 > 0.05!
    let inputs_unload = [-3.0, 0.0, 305.0]; // unloading on +flank -> zero dashpot attraction!

    with_cx(3, |cx| {
        for (label, state, inputs) in [
            ("in-flank compression", &s_flank, &inputs_flank),
            ("deadband-to-flank crossing", &s_cross, &inputs_cross),
            ("elastic unloading", &s_flank, &inputs_unload),
        ] {
            let case = Case {
                state,
                stale: &stale,
                dt_s: 0.01,
                inputs,
            };
            check_component(&mesh, &case, cx)
                .unwrap_or_else(|e| panic!("BacklashMesh check_component ({label}): {e:?}"));
            check_port_tangent(&mesh, &case, 1e-6, 1e-5, cx)
                .unwrap_or_else(|e| panic!("BacklashMesh check_port_tangent ({label}): {e:?}"));
        }
        let case = Case {
            state: &s_flank,
            stale: &stale,
            dt_s: 0.01,
            inputs: &inputs_flank,
        };
        check_zero_alloc_propose(&mesh, &case, 2, 10, |f| allocations_of(f), cx)
            .expect("BacklashMesh zero-alloc propose");
    });

    // Verify zero dissipation & zero tooth attraction during unloading inside positive flank
    with_cx(4, |cx| {
        let mut cand = BacklashMeshState::default();
        let mut out = [0.0; 3];
        let prop = mesh
            .propose(&s_flank, 0.005, &inputs_unload, &mut cand, &mut out, cx)
            .unwrap();
        let fs_ports::component::Proposal::Step(rcpt) = prop else {
            panic!("expected step");
        };
        assert_eq!(rcpt.dissipated_j, 0.0, "unloading must be purely elastic");
        assert_eq!(out[2], 0.0, "unloading must emit zero heat");
        assert!(out[0] > 0.0, "positive flank must push back, never attract");
    });

    // Snapshot codec round-trip
    let mut words = Vec::new();
    assert!(mesh.encode_state(&s_flank, &mut words));
    assert_eq!(mesh.decode_state(&words), Some(s_flank));

    // 2. Two-flywheel deadband coast -> positive-flank impact -> elastic rebound -> negative-flank
    //    Verified on exact energy + angular-momentum closure AND smooth in-flank 2nd-order oracle.
    let ratio = -1.5_f64;
    let j_a = 0.5_f64;
    let j_b = 0.8_f64;
    let c_sink = 400.0_f64;
    let t0 = 300.0_f64;

    let run_impact = || {
        let omega_a0 = 6.0_f64;
        let omega_b0 = 0.0_f64;
        let l0 = ratio * j_a * omega_a0 + j_b * omega_b0;
        let e0 = 0.5 * j_a * omega_a0 * omega_a0;
        let mut b = SystemBuilder::new();
        let n_a = b
            .add_with_tangent(
                "a",
                Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, j_a).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: omega_a0,
                },
            )
            .unwrap();
        let n_b = b
            .add_with_tangent(
                "b",
                Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, j_b).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: omega_b0,
                },
            )
            .unwrap();
        let n_m = b
            .add_with_tangent("backlash", mesh.clone(), BacklashMeshState { twist_rad: 0.0 })
            .unwrap();
        let n_s = b
            .add_with_tangent("sink", HeatCapacity::new(c_sink).unwrap(), t0)
            .unwrap();
        let (pa, pb) = (b.port(n_a, "p").unwrap(), b.port(n_b, "p").unwrap());
        let (ma, mb, mh) = (
            b.port(n_m, "shaft_a").unwrap(),
            b.port(n_m, "shaft_b").unwrap(),
            b.port(n_m, "heat").unwrap(),
        );
        let sh = b.port(n_s, "heat").unwrap();
        b.bond(pa, ma).unwrap();
        b.bond(pb, mb).unwrap();
        b.bond(sh, mh).unwrap();
        let mut sys = b.seal().unwrap();
        sys.guess(mh, &[t0]);
        let mut saw_positive_flank = false;
        let mut saw_rebound_into_gap = false;
        with_cx(5, |cx| {
            for step in 0..200 {
                sys.step(0.002, cx).expect("backlash impact step");
                let st: BacklashMeshState = *sys.state(n_m).unwrap();
                if step == 2 {
                    // Still coasting freely inside deadband: omega_b == 0!
                    let mb_now: Motion = *sys.state(n_b).unwrap();
                    assert_eq!(mb_now.velocity_m_s, 0.0, "deadband must transmit zero torque");
                }
                if st.twist_rad > 0.08 {
                    saw_positive_flank = true;
                }
                if saw_positive_flank && st.twist_rad < 0.05 {
                    saw_rebound_into_gap = true;
                }
            }
        });
        assert!(saw_positive_flank, "must enter positive flank after crossing deadband");
        assert!(saw_rebound_into_gap, "must rebound elastically back into gap");
        let ma_end: Motion = *sys.state(n_a).unwrap();
        let mb_end: Motion = *sys.state(n_b).unwrap();
        let m_end: BacklashMeshState = *sys.state(n_m).unwrap();
        let t_end: f64 = *sys.state(n_s).unwrap();
        let l_end = ratio * j_a * ma_end.velocity_m_s + j_b * mb_end.velocity_m_s;
        assert!((l_end - l0).abs() <= 1e-12);
        let e_end = 0.5 * j_a * ma_end.velocity_m_s.powi(2)
            + 0.5 * j_b * mb_end.velocity_m_s.powi(2)
            + mesh.stored_energy_j(&m_end).unwrap()
            + c_sink * (t_end - t0);
        assert!((e_end - e0).abs() <= 1e-10, "backlash energy closure: {e_end} vs {e0}");
        assert!(t_end > t0, "compression-only dashpot must heat sink during flank impact");
        assert!(sys.ledger().energy_residual_j().abs() <= 1e-11);
    };
    run_impact();

    // 3. Smooth in-flank compression closed-form 2nd-order convergence check
    let run_smooth = |n_steps: usize| -> f64 {
        let t_final = 0.04_f64;
        let dt = t_final / n_steps as f64;
        let mut b = SystemBuilder::new();
        let n_a = b
            .add_with_tangent(
                "a",
                Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, j_a).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: 3.0,
                },
            )
            .unwrap();
        let n_b = b
            .add_with_tangent(
                "b",
                Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, j_b).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: 0.0,
                },
            )
            .unwrap();
        let n_m = b
            .add_with_tangent(
                "backlash",
                mesh.clone(),
                BacklashMeshState { twist_rad: 0.12 },
            )
            .unwrap();
        let n_s = b
            .add_with_tangent("sink", HeatCapacity::new(c_sink).unwrap(), t0)
            .unwrap();
        let (pa, pb) = (b.port(n_a, "p").unwrap(), b.port(n_b, "p").unwrap());
        let (ma, mb, mh) = (
            b.port(n_m, "shaft_a").unwrap(),
            b.port(n_m, "shaft_b").unwrap(),
            b.port(n_m, "heat").unwrap(),
        );
        let sh = b.port(n_s, "heat").unwrap();
        b.bond(pa, ma).unwrap();
        b.bond(pb, mb).unwrap();
        b.bond(sh, mh).unwrap();
        let mut sys = b.seal().unwrap();
        sys.guess(mh, &[t0]);
        with_cx(6, |cx| {
            for _ in 0..n_steps {
                sys.step(dt, cx).unwrap();
            }
        });
        sys.state::<BacklashMeshState>(n_m).unwrap().twist_rad
    };
    let x16 = run_smooth(16);
    let x32 = run_smooth(32);
    let x64 = run_smooth(64);
    let order = ((x16 - x32).abs() / (x32 - x64).abs()).log2();
    assert!(
        (order - 2.0).abs() <= 0.05,
        "BacklashMesh midpoint order={order:.6}"
    );
    eprintln!("BacklashMesh measured temporal order = {order:.6}");
}

#[test]
fn dry_clutch_conformance_zero_alloc_and_flywheel_spinup_equal_momentum_oracle() {
    assert!(matches!(DryClutch::new(0.0, 0.1), Err(MechanismError::Invalid(_))));
    assert!(matches!(DryClutch::new(1.0, 0.0), Err(MechanismError::Invalid(_))));

    let ratio = 2.0_f64;
    let clutch = DryClutch::new(ratio, 0.05).expect("valid dry clutch");

    // 1. Conformance, PortTangent, zero-alloc, snapshot roundtrip
    let inputs = [18.0, 3.0, 25.0, 320.0]; // [omega_a, omega_b, clamp_torque, T_heat]
    with_cx(7, |cx| {
        let case = Case {
            state: &(),
            stale: &(),
            dt_s: 0.01,
            inputs: &inputs,
        };
        check_component(&clutch, &case, cx).expect("DryClutch check_component");
        check_port_tangent(&clutch, &case, 1e-6, 1e-5, cx)
            .expect("DryClutch check_port_tangent");
        check_zero_alloc_propose(&clutch, &case, 2, 10, |f| allocations_of(f), cx)
            .expect("DryClutch zero-alloc propose");
    });
    let mut words = Vec::new();
    assert!(clutch.encode_state(&(), &mut words));
    assert_eq!(clutch.decode_state(&words), Some(()));

    // 2. Universal free two-flywheel clutch engagement theorem:
    //    Flywheel A (J_a, omega_a0) engages stationary flywheel B (J_b, omega_b0 = 0)
    //    through gear ratio r (`omega_a_final = r * omega_b_final`).
    //    Exact angular-momentum invariant: L = r * J_a * omega_a + J_b * omega_b.
    //    Exact lockup speed:
    //      omega_b_eq = r * J_a * omega_a0 / (r^2 * J_a + J_b)
    //      omega_a_eq = r * omega_b_eq
    //    Exact universal slip heat (INDEPENDENT of clamp torque or friction law!):
    //      Q_slip_exact = 0.5 * J_a * omega_a0^2 * J_b / (r^2 * J_a + J_b)
    let j_a = 0.6_f64;
    let j_b = 1.6_f64;
    let omega_a0 = 20.0_f64;
    let l0 = ratio * j_a * omega_a0;
    let e0 = 0.5 * j_a * omega_a0 * omega_a0;
    let omega_b_eq = l0 / (ratio * ratio * j_a + j_b);
    let omega_a_eq = ratio * omega_b_eq;
    let q_slip_exact = e0 * j_b / (ratio * ratio * j_a + j_b);
    let c_sink = 500.0_f64;
    let t0 = 300.0_f64;
    let clamp_nm = 15.0_f64;

    let run_clutch = |n_steps: usize, t_final: f64| -> (f64, f64, f64, f64) {
        let dt = t_final / n_steps as f64;
        let mut b = SystemBuilder::new();
        let n_a = b
            .add_with_tangent(
                "driver",
                Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, j_a).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: omega_a0,
                },
            )
            .unwrap();
        let n_b = b
            .add_with_tangent(
                "load",
                Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, j_b).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: 0.0,
                },
            )
            .unwrap();
        let n_c = b.add_with_tangent("clutch", clutch.clone(), ()).unwrap();
        let n_s = b
            .add_with_tangent("plate_heat", HeatCapacity::new(c_sink).unwrap(), t0)
            .unwrap();
        let (pa, pb) = (b.port(n_a, "p").unwrap(), b.port(n_b, "p").unwrap());
        let (ca, cb, c_clamp, ch) = (
            b.port(n_c, "shaft_a").unwrap(),
            b.port(n_c, "shaft_b").unwrap(),
            b.port(n_c, "clamp_torque").unwrap(),
            b.port(n_c, "heat").unwrap(),
        );
        let sh = b.port(n_s, "heat").unwrap();
        b.bond(pa, ca).unwrap();
        b.bond(pb, cb).unwrap();
        b.bond(sh, ch).unwrap();
        b.boundary(c_clamp, Box::new(move |_t0, _t1, out| out[0] = clamp_nm))
            .unwrap();

        let mut sys = b.seal().unwrap();
        sys.guess(ch, &[t0]);
        with_cx(8, |cx| {
            for _ in 0..n_steps {
                sys.step(dt, cx).expect("dry clutch engagement step");
            }
        });
        let ma: Motion = *sys.state(n_a).unwrap();
        let mb: Motion = *sys.state(n_b).unwrap();
        let t_end: f64 = *sys.state(n_s).unwrap();
        let l_end = ratio * j_a * ma.velocity_m_s + j_b * mb.velocity_m_s;
        assert!((l_end - l0).abs() <= 1e-11, "clutch angular momentum conserved");
        let q_sink = c_sink * (t_end - t0);
        let e_kin = 0.5 * j_a * ma.velocity_m_s.powi(2) + 0.5 * j_b * mb.velocity_m_s.powi(2);
        assert!(
            ((e_kin + q_sink) - e0).abs() <= 1e-9,
            "clutch energy closure: {} vs {}",
            e_kin + q_sink,
            e0
        );
        assert!(sys.ledger().energy_residual_j().abs() <= 1e-9);
        assert!(sys.ledger().entropy_generated_j_per_k() > 0.0);
        (ma.velocity_m_s, mb.velocity_m_s, q_sink, sys.ledger().entropy_generated_j_per_k())
    };

    // Full engagement to lockup (t = 0.5 s >> slip time ~ 0.32 s)
    let (wa_end, wb_end, q_end, ent_end) = run_clutch(200, 0.5);
    assert!(
        (wa_end - omega_a_eq).abs() <= 1e-4 && (wb_end - omega_b_eq).abs() <= 1e-4,
        "clutch must lock at exact momentum-conserving speed: ({wa_end:.6}, {wb_end:.6}) vs ({omega_a_eq:.6}, {omega_b_eq:.6})"
    );
    assert!(
        (q_end - q_slip_exact).abs() / q_slip_exact <= 1e-4,
        "clutch slip heat must match universal theorem: {q_end:.6} J vs {q_slip_exact:.6} J"
    );
    assert!(ent_end > 0.0);

    // Smooth-regime 2nd-order convergence (nonlinear tanh knee with slip_scale = 2.0 rad/s)
    let smooth_clutch = DryClutch::new(ratio, 2.0).unwrap();
    let run_smooth_clutch = |n_steps: usize| -> f64 {
        let t_final = 0.25_f64;
        let dt = t_final / n_steps as f64;
        let mut b = SystemBuilder::new();
        let n_a = b
            .add_with_tangent(
                "driver",
                Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, j_a).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: 6.0,
                },
            )
            .unwrap();
        let n_b = b
            .add_with_tangent(
                "load",
                Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, j_b).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: 0.0,
                },
            )
            .unwrap();
        let n_c = b.add_with_tangent("clutch", smooth_clutch.clone(), ()).unwrap();
        let n_s = b
            .add_with_tangent("plate_heat", HeatCapacity::new(c_sink).unwrap(), t0)
            .unwrap();
        let (pa, pb) = (b.port(n_a, "p").unwrap(), b.port(n_b, "p").unwrap());
        let (ca, cb, c_clamp, ch) = (
            b.port(n_c, "shaft_a").unwrap(),
            b.port(n_c, "shaft_b").unwrap(),
            b.port(n_c, "clamp_torque").unwrap(),
            b.port(n_c, "heat").unwrap(),
        );
        let sh = b.port(n_s, "heat").unwrap();
        b.bond(pa, ca).unwrap();
        b.bond(pb, cb).unwrap();
        b.bond(sh, ch).unwrap();
        b.boundary(c_clamp, Box::new(move |_t0, _t1, out| out[0] = 5.0))
            .unwrap();
        let mut sys = b.seal().unwrap();
        sys.guess(ch, &[t0]);
        with_cx(9, |cx| {
            for _ in 0..n_steps {
                sys.step(dt, cx).unwrap();
            }
        });
        sys.state::<Motion>(n_a).unwrap().velocity_m_s
    };
    let w16 = run_smooth_clutch(16);
    let w32 = run_smooth_clutch(32);
    let w64 = run_smooth_clutch(64);
    let order = ((w16 - w32).abs() / (w32 - w64).abs()).log2();
    assert!(
        (order - 2.0).abs() <= 0.1,
        "DryClutch midpoint order={order:.6}"
    );
    eprintln!(
        "DryClutch measured temporal order = {order:.6} (Q_slip={q_end:.4} J vs exact {q_slip_exact:.4} J)"
    );
}

#[test]
fn tooth_gear_mesh_conformance_zero_alloc_energy_and_order_oracle() {
    // 20T/40T steel gear pair (m=2mm, b=15mm) periodic 2-D FE tooth stiffness & tip relief:
    let n = 64usize;
    let k_cycle: Vec<f64> = (0..n)
        .map(|j| {
            let phi = ((j as f64) + 0.5) / (n as f64);
            let k_base = 105_000.0;
            if phi < 0.635 {
                k_base * 1.18
            } else {
                k_base * 0.72
            }
        })
        .collect();
    let e_cycle: Vec<f64> = (0..n)
        .map(|j| {
            let phi = ((j as f64) + 0.5) / (n as f64);
            -4.0e-4 * (core::f64::consts::TAU * phi).cos()
        })
        .collect();
    let mesh = ToothGearMesh::from_cycle_samples(-2.0, 20.0, 0.25, &k_cycle, &e_cycle)
        .expect("valid ToothGearMesh");

    let s0 = ToothGearMeshState {
        driver_angle_rad: 0.17,
        twist_rad: 0.0025,
    };
    let stale = ToothGearMeshState {
        driver_angle_rad: -0.4,
        twist_rad: -0.01,
    };
    let inputs = [20.0, -9.5, 300.0];

    with_cx(11, |cx| {
        let case = Case {
            state: &s0,
            stale: &stale,
            dt_s: 1.0e-4,
            inputs: &inputs,
        };
        check_component(&mesh, &case, cx).expect("ToothGearMesh check_component");
        check_port_tangent(&mesh, &case, 1e-6, 1e-4, cx).expect("ToothGearMesh check_port_tangent");
        // Also test near-zero driver speed (small-dtheta Taylor branch):
        let inputs_slow = [1.0e-12, -2.0, 300.0];
        let case_slow = Case {
            state: &s0,
            stale: &stale,
            dt_s: 1.0e-4,
            inputs: &inputs_slow,
        };
        check_component(&mesh, &case_slow, cx).expect("ToothGearMesh check_component (slow)");
        check_port_tangent(&mesh, &case_slow, 1e-7, 1e-4, cx)
            .expect("ToothGearMesh check_port_tangent (slow)");
        check_zero_alloc_propose(&mesh, &case, 2, 10, |f| allocations_of(f), cx)
            .expect("ToothGearMesh zero-alloc propose");
    });

    // Snapshot codec round-trip:
    let mut words = Vec::new();
    assert!(mesh.encode_state(&s0, &mut words));
    assert_eq!(mesh.decode_state(&words), Some(s0));

    // Coupled two-flywheel 2nd-order convergence + exact energy closure with varying stiffness:
    let j_a = 1.48e-4_f64;
    let j_b = 2.36e-3_f64;
    let c_sink = 400.0_f64;
    let t0 = 300.0_f64;
    let run = |n_steps: usize| -> (f64, f64) {
        let t_final = 2.0e-4_f64;
        let dt = t_final / (n_steps as f64);
        let mut b = SystemBuilder::new();
        let n_a = b
            .add_with_tangent(
                "pinion",
                Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, j_a).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: 20.0,
                },
            )
            .unwrap();
        let n_b = b
            .add_with_tangent(
                "wheel",
                Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, j_b).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: 0.0,
                },
            )
            .unwrap();
        let n_m = b
            .add_with_tangent("mesh", mesh.clone(), ToothGearMeshState::default())
            .unwrap();
        let n_s = b
            .add_with_tangent("sink", HeatCapacity::new(c_sink).unwrap(), t0)
            .unwrap();
        let (pa, pb) = (b.port(n_a, "p").unwrap(), b.port(n_b, "p").unwrap());
        let (ma, mb, mh) = (
            b.port(n_m, "shaft_a").unwrap(),
            b.port(n_m, "shaft_b").unwrap(),
            b.port(n_m, "heat").unwrap(),
        );
        let sh = b.port(n_s, "heat").unwrap();
        b.bond(pa, ma).unwrap();
        b.bond(pb, mb).unwrap();
        b.bond(sh, mh).unwrap();
        let mut sys = b.seal().unwrap();
        sys.guess(mh, &[t0]);
        with_cx(12, |cx| {
            for _ in 0..n_steps {
                sys.step(dt, cx).expect("ToothGearMesh step");
            }
        });
        let m_end: ToothGearMeshState = *sys.state(n_m).unwrap();
        (m_end.twist_rad, sys.ledger().energy_residual_j())
    };

    let (x40, res40) = run(40);
    let (x80, res80) = run(80);
    let (x160, res160) = run(160);
    let order = ((x40 - x80).abs() / (x80 - x160).abs()).log2();
    assert!(
        res40.abs() < 1e-10 && res80.abs() < 1e-10 && res160.abs() < 1e-10,
        "ToothGearMesh energy residual must vanish to roundoff: {res40:.3e}, {res80:.3e}, {res160:.3e}"
    );
    assert!(
        (order - 2.0).abs() <= 0.15,
        "ToothGearMesh temporal convergence order={order:.6} (x40={x40:.8}, x80={x80:.8}, x160={x160:.8})"
    );
    eprintln!(
        "ToothGearMesh measured temporal order = {order:.6}, energy_residual = {res160:.3e} J"
    );
}
