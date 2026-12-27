//! Conformance, zero-allocation, analytic hover-tanh order-2, uniform-disk balance,
//! and Rankine–Froude ideal momentum efficiency tests for `fs_airscrew::component::RotorComponent`
//! (bead `frankensim-rc-1109-root-3gc12.11.20.4`).

#![cfg(feature = "component")]

use core::alloc::{GlobalAlloc, Layout};
use core::f64::consts::PI;
use std::alloc::System as SysAlloc;
use std::cell::Cell;

use fs_airscrew::component::{
    RotorComponent, RotorComponentError, RotorInflowMode, RotorInflowState,
};
use fs_airscrew::dynamic_inflow::AxialFlow;
use fs_airscrew::{BladeStation, Rotor, RotorInput, bemt_solve};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ports::component::Component;
use fs_ports::component::conformance::{Case, check_component, check_zero_alloc_propose};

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
        // SAFETY: delegates directly to the process system allocator with caller's layout.
        unsafe { SysAlloc.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY: delegates directly to the process system allocator with caller's layout.
        unsafe { SysAlloc.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        // SAFETY: delegates directly to the process system allocator with caller's invariants.
        unsafe { SysAlloc.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: delegates directly to the process system allocator with caller's invariants.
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

const RADIUS: f64 = 1.1;
const RHO: f64 = 1.225;
const T_AMB_K: f64 = 293.15;

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 1903,
                kernel_id: 17,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn sample_rotor() -> Rotor {
    Rotor {
        radius_m: RADIUS,
        n_blades: 2,
        camber_ratio: 0.02,
        stations: [
            (0.30, 0.10, 0.60),
            (0.55, 0.15, 0.42),
            (0.80, 0.12, 0.32),
        ]
        .map(|(r_over_r, chord_m, beta_rad)| BladeStation {
            r_over_r,
            chord_m,
            beta_rad,
        })
        .to_vec(),
    }
}

/// Ideal constant-thrust single-station `RotorInput` fixture (`cd = 0`, `cl` chosen so
/// axial thrust `T = target_thrust_n` independently of induced speed `v_i`) to test the
/// exact Carpenter–Fridovich hover `tanh` analytic solution through `RotorComponent::propose`.
struct ConstantThrustDisk {
    rotor: Rotor,
    target_thrust_n: f64,
    omega_rad_s: f64,
    profile_cd: f64,
}

impl ConstantThrustDisk {
    fn new(target_thrust_n: f64, omega_rad_s: f64, profile_cd: f64) -> Self {
        Self {
            rotor: Rotor {
                radius_m: RADIUS,
                n_blades: 2,
                camber_ratio: 0.0,
                stations: [
                    (0.30, 0.10, 0.40),
                    (0.55, 0.15, 0.40),
                    (0.80, 0.12, 0.40),
                ]
                .map(|(r_over_r, chord_m, beta_rad)| BladeStation {
                    r_over_r,
                    chord_m,
                    beta_rad,
                })
                .to_vec(),
            },
            target_thrust_n,
            omega_rad_s,
            profile_cd,
        }
    }
}

impl RotorInput for ConstantThrustDisk {
    fn geometry(&self) -> &Rotor {
        &self.rotor
    }

    fn section_cl_cd(
        &self,
        station_index: usize,
        alpha_rad: f64,
        density_kg_m3: f64,
        relative_speed_mps: f64,
    ) -> Result<(f64, f64), fs_airfoil::Refusal> {
        let station = &self.rotor.stations[station_index];
        let phi = station.beta_rad - alpha_rad;
        let low = if station_index == 0 {
            self.rotor.stations[0].r_over_r * 0.8
        } else {
            0.5 * (self.rotor.stations[station_index - 1].r_over_r + station.r_over_r)
        };
        let high = if station_index + 1 == self.rotor.stations.len() {
            1.0
        } else {
            0.5 * (station.r_over_r + self.rotor.stations[station_index + 1].r_over_r)
        };
        let width_m = (high - low) * self.rotor.radius_m;
        let per_station_thrust = self.target_thrust_n / (self.rotor.stations.len() as f64);
        let q = 0.5 * density_kg_m3 * relative_speed_mps * relative_speed_mps;
        let area = station.chord_m * width_m * f64::from(self.rotor.n_blades);
        let cd = self.profile_cd;
        // Choose cl so q * area * (cl * cos(phi) - cd * sin(phi)) == per_station_thrust.
        let _ = self.omega_rad_s;
        let cl = (per_station_thrust / (q * area) + cd * phi.sin()) / phi.cos();
        Ok((cl, cd))
    }
}

#[test]
fn rotor_component_conformance_zero_alloc_and_state_codec() {
    let dyn_comp = RotorComponent::dynamic_inflow(sample_rotor(), RHO).expect("dynamic rotor");
    let qs_comp = RotorComponent::quasi_steady(sample_rotor(), RHO).expect("quasi-steady rotor");

    // Port inputs: [-omega, -v_axial, +v_wind, T_amb].
    let dyn_state = RotorInflowState::new(1.25);
    let dyn_stale = RotorInflowState::new(7.5);
    let inputs = [-45.0, -4.0, 2.0, T_AMB_K];
    let dyn_case = Case {
        state: &dyn_state,
        stale: &dyn_stale,
        dt_s: 0.01,
        inputs: &inputs,
    };
    let qs_state = RotorInflowState::default();
    let qs_stale = RotorInflowState::new(3.0);
    let qs_case = Case {
        state: &qs_state,
        stale: &qs_stale,
        dt_s: 0.01,
        inputs: &inputs,
    };

    with_cx(|cx| {
        check_component(&dyn_comp, &dyn_case, cx).expect("dynamic RotorComponent check_component");
        check_zero_alloc_propose(&dyn_comp, &dyn_case, 2, 10, |f| allocations_of(f), cx)
            .expect("dynamic RotorComponent zero-alloc propose");
        check_component(&qs_comp, &qs_case, cx)
            .expect("quasi-steady RotorComponent check_component");
        check_zero_alloc_propose(&qs_comp, &qs_case, 2, 10, |f| allocations_of(f), cx)
            .expect("quasi-steady RotorComponent zero-alloc propose");
    });

    // State encode/decode round trip and refusal of corrupted words.
    let mut words = Vec::new();
    assert!(dyn_comp.encode_state(&dyn_state, &mut words));
    assert_eq!(words.len(), 2);
    assert_eq!(dyn_comp.decode_state(&words), Some(dyn_state));
    assert_eq!(dyn_comp.decode_state(&[0, dyn_state.induced_mps.to_bits()]), None);
    assert_eq!(dyn_comp.decode_state(&[words[0], f64::NAN.to_bits()]), None);

    // Typed refusals for reversed spin, reversed flow, and invalid ambient temperature.
    with_cx(|cx| {
        let mut next = dyn_state;
        let mut out = [0.0; 7];
        assert!(matches!(
            dyn_comp.propose(&dyn_state, 0.01, &[10.0, 0.0, 0.0, T_AMB_K], &mut next, &mut out, cx),
            Err(RotorComponentError::Invalid(_))
        ));
        assert!(matches!(
            dyn_comp.propose(&dyn_state, 0.01, &[-40.0, 5.0, 0.0, T_AMB_K], &mut next, &mut out, cx),
            Err(RotorComponentError::Invalid(_))
        ));
        assert!(matches!(
            dyn_comp.propose(&dyn_state, 0.01, &[-40.0, 0.0, 0.0, 0.0], &mut next, &mut out, cx),
            Err(RotorComponentError::TemperatureOutOfDomain(_))
        ));
        // A stopped blade in still ambient air still sees the residual wake.
        // It extracts that wake's energy while applying drag and shaft torque;
        // the locked body and shaft do no mechanical work.
        let decay = dyn_comp
            .propose(
                &dyn_state,
                0.05,
                &[0.0, 0.0, 0.0, T_AMB_K],
                &mut next,
                &mut out,
                cx,
            )
            .expect("still-air wake decay must succeed");
        let fs_ports::component::Proposal::Step(rcpt) = decay else {
            panic!("expected accepted decay step");
        };
        assert!(next.induced_mps >= 0.0 && next.induced_mps < dyn_state.induced_mps);
        assert!(
            out[0] > 0.0,
            "residual wake must exert windmilling shaft torque"
        );
        assert!(out[1] < 0.0, "stopped blades must oppose the residual wake");
        assert_eq!(out[2], -out[1]);
        assert!(rcpt.stored_change_j < 0.0);
        assert!((rcpt.dissipated_j + rcpt.stored_change_j).abs() < 1.0e-12);
        assert!((-out[3] * 0.05 - rcpt.dissipated_j).abs() < 1.0e-12);
    });
}

#[test]
fn dynamic_inflow_brackets_windmilling_when_held_thrust_seed_exceeds_braking_limit() {
    // Regression: when negative thrust `T(v_old)` is strong enough that holding it constant
    // through `step_held` exits the braking domain (`Err`), the coupled implicit-midpoint root
    // still exists inside `[v_min, v_old]` because `T(v_mid)` increases as `v_mid` decreases.
    let mut rotor = sample_rotor();
    rotor.n_blades = 4;
    let comp = RotorComponent::dynamic_inflow(rotor.clone(), RHO).expect("dynamic rotor");
    let v_rel = 18.0_f64;
    let omega = 12.0_f64;
    let v_old = 6.0_f64;
    let dt = 0.8_f64;

    let t_old = comp
        .inflow()
        .evaluate(&rotor, v_rel, v_old, omega)
        .expect("eval at v_old")
        .thrust_n;
    assert!(t_old < 0.0, "expected windmilling negative thrust, got {t_old}");
    assert!(
        comp.inflow().step_held(v_old, v_rel, t_old, dt).is_err(),
        "precondition: held-thrust seed must refuse at dt={dt} so bracket expansion from v_old is exercised"
    );

    let mut next = RotorInflowState::default();
    let mut out = [0.0_f64; 7];
    let prop = with_cx(|cx| {
        comp.propose(
            &RotorInflowState::new(v_old),
            dt,
            &[-omega, -v_rel, 0.0, T_AMB_K],
            &mut next,
            &mut out,
            cx,
        )
    })
    .expect("coupled implicit-midpoint solve must bracket windmilling root");
    let fs_ports::component::Proposal::Step(rcpt) = prop else {
        panic!("expected accepted windmilling step");
    };
    let v_mid = 0.5 * (v_old + next.induced_mps);
    assert!(v_mid >= -0.4 * v_rel && v_mid < v_old, "v_mid={v_mid}");
    assert!(next.induced_mps >= -0.4 * v_rel, "v_new={}", next.induced_mps);

    let ev_mid = comp.inflow().evaluate(&rotor, v_rel, v_mid, omega).unwrap();
    let m_a = comp.inflow().apparent_mass_kg();
    let k_mom = 2.0 * RHO * comp.inflow().area_m2();
    let g_mid = m_a * (next.induced_mps - v_old) / dt + k_mom * v_mid * (v_rel + v_mid)
        - ev_mid.thrust_n;
    assert!(g_mid.abs() < 1.0e-10 * (ev_mid.thrust_n.abs() + 1.0), "g_mid={g_mid}");
    assert!(rcpt.dissipated_j >= 0.0, "Second Law violated: {}", rcpt.dissipated_j);
    let p_mech_in = (-out[0]) * omega - out[1] * v_rel;
    let balance = p_mech_in * dt - rcpt.stored_change_j - rcpt.dissipated_j;
    assert!(balance.abs() < 1.0e-9 * (p_mech_in.abs() * dt + 1.0), "balance={balance}");
}

#[test]
fn hover_thrust_step_matches_analytic_tanh_at_second_order_with_closed_work() {
    // Reuses `hover_thrust_step_matches_analytic_tanh_with_second_order_and_closed_work`
    // from `tests/dynamic_inflow.rs:90` directly through `RotorComponent::propose`.
    let k_mom = 2.0 * RHO * PI * RADIUS * RADIUS;
    let v_eq = 4.0_f64;
    let thrust = k_mom * v_eq * v_eq;
    let omega = 45.0_f64;
    let end_time = 0.2_f64;

    let disk = ConstantThrustDisk::new(thrust, omega, 0.012);
    let comp = RotorComponent::dynamic_inflow(disk, RHO).expect("disk component");
    let m_a = comp.inflow().apparent_mass_kg();
    let exact = v_eq * (k_mom / m_a * v_eq * end_time).tanh();

    let mut errors = Vec::new();
    for count in [10_u32, 20, 40] {
        let dt = end_time / f64::from(count);
        let mut state = RotorInflowState::new(0.0);
        let mut next = state;
        let mut out = [0.0_f64; 7];
        let mut total_shaft_j = 0.0_f64;
        let mut total_heat_out_j = 0.0_f64;
        with_cx(|cx| {
            for _ in 0..count {
                let prop = comp
                    .propose(&state, dt, &[-omega, 0.0, 0.0, T_AMB_K], &mut next, &mut out, cx)
                    .expect("hover step");
                let fs_ports::component::Proposal::Step(rcpt) = prop else {
                    panic!("expected accepted step");
                };
                assert!((out[1] - thrust).abs() < 1.0e-10);
                assert!((out[2] + thrust).abs() < 1.0e-10);
                assert!((out[4] - thrust).abs() < 1.0e-10);
                assert!(rcpt.dissipated_j >= 0.0);
                assert!(rcpt.entropy_generated_j_per_k >= 0.0);
                total_shaft_j += out[0] * (-omega) * dt;
                total_heat_out_j += (-out[3]) * dt;
                state = next;
            }
        });
        let stored_j = comp.stored_energy_j(&state).unwrap();
        assert!(
            (total_shaft_j - total_heat_out_j - stored_j).abs() < 1.0e-9 * total_shaft_j.max(1.0),
            "hover energy balance drift: shaft={total_shaft_j} heat={total_heat_out_j} stored={stored_j}"
        );
        errors.push((state.induced_mps - exact).abs());
    }
    let order_01 = (errors[0] / errors[1]).log2();
    let order_12 = (errors[1] / errors[2]).log2();
    eprintln!(
        "[3gc12.11.20.4] hover tanh errors={errors:?} order_01={order_01:.6} order_12={order_12:.6}"
    );
    assert!((order_01 - 2.0).abs() < 0.08, "order_01={order_01}");
    assert!((order_12 - 2.0).abs() < 0.03, "order_12={order_12}");
}

#[test]
fn actual_blade_equilibrium_matches_uniform_disk_balance_and_galilean_invariance() {
    let rotor = sample_rotor();
    let comp = RotorComponent::dynamic_inflow(rotor.clone(), RHO).expect("dynamic rotor");
    let k_mom = 2.0 * RHO * PI * RADIUS * RADIUS;
    let v_rel = 6.0_f64;
    let omega = 45.0_f64;

    // Independent uniform-disk equilibrium solve `T(V, v_i, Omega) = 2 rho A v_i (V + v_i)`.
    let mut lo = 0.0_f64;
    let mut hi = 3.0_f64;
    for _ in 0..70 {
        let mid = 0.5 * (lo + hi);
        let ev = comp.inflow().evaluate(&rotor, v_rel, mid, omega).unwrap();
        if ev.thrust_n > k_mom * mid * (v_rel + mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let v_eq = 0.5 * (lo + hi);
    let eq_eval = comp.inflow().evaluate(&rotor, v_rel, v_eq, omega).unwrap();

    // At v_i = v_eq, RotorComponent must hold equilibrium invariant and stay Galilean-invariant
    // across arbitrary splits of v_rel = v_axial + v_wind.
    with_cx(|cx| {
        let st0 = RotorInflowState::new(v_eq);
        let mut st_a = st0;
        let mut out_a = [0.0; 7];
        comp.propose(&st0, 0.02, &[-omega, -v_rel, 0.0, T_AMB_K], &mut st_a, &mut out_a, cx)
            .unwrap();
        assert!((st_a.induced_mps - v_eq).abs() < 1.0e-13);
        assert!((out_a[1] - eq_eval.thrust_n).abs() < 1.0e-11);
        assert!((-out_a[0] - eq_eval.torque_nm).abs() < 1.0e-11);

        let mut st_b = st0;
        let mut out_b = [0.0; 7];
        comp.propose(&st0, 0.02, &[-omega, -2.5, 3.5, T_AMB_K], &mut st_b, &mut out_b, cx)
            .unwrap();
        assert!((st_b.induced_mps - st_a.induced_mps).abs() < 1.0e-14);
        assert!((out_b[1] - out_a[1]).abs() < 1.0e-12);
        assert!((out_b[0] - out_a[0]).abs() < 1.0e-12);
        assert!((out_b[3] - out_a[3]).abs() < 1.0e-11);
    });
}

/// Wind from behind a turning propeller, from a breath to a gale: the wake settles where the measured rotors in
/// axial descent put it, on momentum theory before and after that range. The wind builds up and the propeller keeps
/// its wake from one speed to the next: near 8 m/s these stalled blades have two steady wakes, and a propeller that
/// starts there from rest goes past the measured range to the other one. The normal wake, and the mode without a
/// stored wake, refuse a wind from behind.
#[test]
fn a_propeller_in_wind_from_behind_keeps_the_measured_induced_velocity() {
    let normal = RotorComponent::dynamic_inflow(sample_rotor(), RHO).unwrap();
    let comp = normal.clone().over(AxialFlow::Any);
    let steady = RotorComponent::quasi_steady(sample_rotor(), RHO)
        .unwrap()
        .over(AxialFlow::Any);
    let area = PI * RADIUS * RADIUS;
    with_cx(|cx| {
        let (mut descent, mut measured, mut windmill) = (0, 0, 0);
        let mut state = RotorInflowState::new(1.0);
        for step in 0..=300 {
            let tail = 0.1 * f64::from(step);
            let mut out = [0.0; 7];
            let mut next = state;
            for _ in 0..2000 {
                comp.propose(
                    &state,
                    0.01,
                    &[-45.0, 0.0, -tail, T_AMB_K],
                    &mut next,
                    &mut out,
                    cx,
                )
                .unwrap();
                state = next;
            }
            let thrust = out[1];
            assert!(
                thrust > 0.0,
                "a wind from behind pushes: {thrust} N at {tail} m/s"
            );
            let v_h = (thrust / (2.0 * RHO * area)).sqrt();
            let x = -tail / v_h;
            let expected = if x >= -1.5 {
                descent += 1;
                -0.5 * x + (0.25 * x * x + 1.0).sqrt()
            } else if x > -2.1 {
                measured += 1;
                johnson_baseline(x)
            } else {
                windmill += 1;
                -0.5 * x - (0.25 * x * x - 1.0).sqrt()
            };
            let actual = state.induced_mps / v_h;
            assert!(
                (actual - expected).abs() < 1.0e-6,
                "at V/v_h = {x}: v_i/v_h = {actual}, not {expected}"
            );
        }
        assert!(
            descent > 3 && measured > 3 && windmill > 3,
            "all three ranges: {descent}, {measured}, {windmill}"
        );
        let still = RotorInflowState::default();
        for refusing in [&normal, &steady] {
            let (mut next, mut out) = (still, [0.0; 7]);
            let inputs = [-45.0, 0.0, -0.5, T_AMB_K];
            assert!(matches!(
                refusing.propose(&still, 0.01, &inputs, &mut next, &mut out, cx),
                Err(RotorComponentError::Invalid(_))
            ));
        }
    });
}

/// Johnson's cubic between `x = -1.5` and `-2.1`, solved here from the conditions the report states: momentum
/// theory's value and slope at the first, its windmill value at the second.
fn johnson_baseline(x: f64) -> f64 {
    let (p, q) = (-1.5_f64, -2.1_f64);
    let root = (0.25 * p * p + 1.0).sqrt();
    let (value, slope) = (-0.5 * p + root, -0.5 + 0.25 * p / root);
    let far = -0.5 * q - (0.25 * q * q - 1.0).sqrt();
    // v = value + slope (x - p) + (x - p)^2 (m + n x), with v(0) = 0 and v(q) = far.
    let m = -(value - slope * p) / (p * p);
    let n = ((far - value - slope * (q - p)) / ((q - p) * (q - p)) - m) / q;
    value + slope * (x - p) + (x - p) * (x - p) * (m + n * x)
}

/// A stopped propeller, its blades stalled, feels wind from behind as it feels wind from ahead, turned round. Let go,
/// it turns the other way, and the wind loses the work that the blades' drag takes.
#[test]
fn wind_from_behind_turns_a_free_propeller_the_other_way() {
    let comp = RotorComponent::dynamic_inflow(sample_rotor(), RHO)
        .unwrap()
        .over(AxialFlow::Any);
    with_cx(|cx| {
        let loads = |wind: f64, omega: f64| {
            let state = RotorInflowState::default();
            let (mut next, mut out) = (state, [0.0; 7]);
            comp.propose(
                &state,
                1.0e-6,
                &[-omega, 0.0, wind, T_AMB_K],
                &mut next,
                &mut out,
                cx,
            )
            .unwrap();
            (out[4], out[5])
        };
        let ((ahead_n, ahead_nm), (behind_n, behind_nm)) = (loads(8.0, 0.0), loads(-8.0, 0.0));
        assert!(
            ahead_n < 0.0 && ahead_nm < 0.0,
            "{ahead_n} N, {ahead_nm} N m"
        );
        assert!((ahead_n + behind_n).abs() < 1.0e-9 * behind_n);
        assert!((ahead_nm + behind_nm).abs() < 1.0e-9 * behind_nm);

        let (mut state, mut omega) = (RotorInflowState::default(), 0.0_f64);
        for _ in 0..4000 {
            let (mut next, mut out) = (state, [0.0; 7]);
            comp.propose(
                &state,
                0.005,
                &[-omega, 0.0, -8.0, T_AMB_K],
                &mut next,
                &mut out,
                cx,
            )
            .unwrap();
            state = next;
            omega -= 0.005 * out[5] / 2.0;
        }
        assert!(
            omega < -1.0,
            "a free propeller turns backwards: {omega} rad/s"
        );
        let (_, torque_nm) = loads(-8.0, omega);
        assert!(torque_nm.is_finite());
    });
}

#[test]
fn propulsive_efficiency_never_exceeds_ideal_momentum_bound_across_advance_ratios() {
    let rotor = sample_rotor();
    let area = PI * RADIUS * RADIUS;
    let diameter = 2.0 * RADIUS;
    let omega = 45.0_f64;
    let n_rev_s = omega / (2.0 * PI);

    let qs = RotorComponent::quasi_steady(rotor.clone(), RHO).expect("quasi-steady rotor");
    let dyn_c = RotorComponent::dynamic_inflow(rotor.clone(), RHO).expect("dynamic rotor");

    for &j in &[0.10_f64, 0.25, 0.40, 0.55, 0.70, 0.85, 1.00] {
        let v_rel = j * n_rev_s * diameter;
        // 1. Quasi-steady mode matches `bemt_solve` directly and obeys ideal momentum efficiency.
        let mut st_qs = RotorInflowState::default();
        let mut out_qs = [0.0; 7];
        with_cx(|cx| {
            qs.propose(
                &RotorInflowState::default(),
                0.01,
                &[-omega, -v_rel, 0.0, T_AMB_K],
                &mut st_qs,
                &mut out_qs,
                cx,
            )
            .unwrap();
        });
        let ref_sol = bemt_solve(&rotor, RHO, v_rel, omega).expect("bemt_solve ref");
        let t_qs = out_qs[4];
        let q_qs = out_qs[5];
        assert_eq!(t_qs.to_bits(), ref_sol.thrust_n.to_bits());
        assert_eq!(q_qs.to_bits(), ref_sol.torque_nm.to_bits());
        if t_qs > 0.0 {
            let eta_qs = (t_qs * v_rel) / (q_qs * omega);
            let ct_disk = t_qs / (0.5 * RHO * v_rel * v_rel * area);
            let eta_ideal = 2.0 / (1.0 + (1.0 + ct_disk).sqrt());
            assert!(
                eta_qs > 0.0 && eta_qs <= eta_ideal + 1.0e-12,
                "quasi-steady J={j}: eta={eta_qs:.6} > eta_ideal={eta_ideal:.6}"
            );
        }

        // 2. Dynamic-inflow settled equilibrium also strictly obeys ideal momentum efficiency.
        let mut st = RotorInflowState::new(0.5);
        let mut next = st;
        let mut out = [0.0; 7];
        with_cx(|cx| {
            for _ in 0..80 {
                dyn_c
                    .propose(&st, 0.025, &[-omega, -v_rel, 0.0, T_AMB_K], &mut next, &mut out, cx)
                    .unwrap();
                st = next;
            }
        });
        let t_dyn = out[4];
        let q_dyn = out[5];
        if t_dyn > 0.0 {
            let eta_dyn = (t_dyn * v_rel) / (q_dyn * omega);
            let ct_disk = t_dyn / (0.5 * RHO * v_rel * v_rel * area);
            let eta_ideal = 2.0 / (1.0 + (1.0 + ct_disk).sqrt());
            assert!(
                eta_dyn > 0.0 && eta_dyn <= eta_ideal + 1.0e-12,
                "dynamic J={j}: eta={eta_dyn:.6} > eta_ideal={eta_ideal:.6}"
            );
        }
    }
}

struct NarrowAttachedRotor {
    rotor: Rotor,
    max_alpha_rad: f64,
}

impl RotorInput for NarrowAttachedRotor {
    fn geometry(&self) -> &Rotor {
        &self.rotor
    }

    fn section_cl_cd(
        &self,
        _station_index: usize,
        alpha_rad: f64,
        _density_kg_m3: f64,
        _relative_speed_mps: f64,
    ) -> Result<(f64, f64), fs_airfoil::Refusal> {
        if alpha_rad.abs() > self.max_alpha_rad {
            return Err(fs_airfoil::Refusal {
                code: "alpha-out-of-domain",
                message: format!("incidence {alpha_rad:.4} rad outside attached polar domain"),
                ranked_repairs: vec!["provide a full-circle post-stall section polar".into()],
            });
        }
        Ok((2.0 * PI * alpha_rad, 0.012 + 0.5 * alpha_rad * alpha_rad))
    }
}

struct ConstantCoeffRotor {
    rotor: Rotor,
    cl: f64,
    cd: f64,
}

impl RotorInput for ConstantCoeffRotor {
    fn geometry(&self) -> &Rotor {
        &self.rotor
    }

    fn section_cl_cd(
        &self,
        _station_index: usize,
        _alpha_rad: f64,
        _density_kg_m3: f64,
        _relative_speed_mps: f64,
    ) -> Result<(f64, f64), fs_airfoil::Refusal> {
        Ok((self.cl, self.cd))
    }
}

#[test]
fn stopped_rotor_in_axial_flow_gives_exact_drag_startup_torque_and_continuity() {
    let rotor = sample_rotor();
    let dyn_comp = RotorComponent::dynamic_inflow(rotor.clone(), RHO).expect("dynamic rotor");
    let qs_comp = RotorComponent::quasi_steady(rotor.clone(), RHO).expect("quasi-steady rotor");
    let v_rel = 6.0_f64;
    let dt = 1.0 / 120.0;
    let inputs_zero = [0.0, -v_rel, 0.0, T_AMB_K];
    let inputs_eps = [-1.0e-6, -v_rel, 0.0, T_AMB_K];

    // 1. Full conformance + zero-alloc at Omega == 0, V_rel == 6 m/s (1st/2nd law included).
    let dyn_state = RotorInflowState::new(0.0);
    let dyn_stale = RotorInflowState::new(1.5);
    let qs_state = RotorInflowState::default();
    let qs_stale = RotorInflowState::new(1.5);
    with_cx(|cx| {
        let dyn_case = Case {
            state: &dyn_state,
            stale: &dyn_stale,
            dt_s: dt,
            inputs: &inputs_zero,
        };
        let qs_case = Case {
            state: &qs_state,
            stale: &qs_stale,
            dt_s: dt,
            inputs: &inputs_zero,
        };
        check_component(&dyn_comp, &dyn_case, cx).expect("dynamic stopped-rotor conformance");
        check_zero_alloc_propose(&dyn_comp, &dyn_case, 2, 10, |f| allocations_of(f), cx)
            .expect("dynamic stopped-rotor zero-alloc");
        check_component(&qs_comp, &qs_case, cx).expect("quasi-steady stopped-rotor conformance");
        check_zero_alloc_propose(&qs_comp, &qs_case, 2, 10, |f| allocations_of(f), cx)
            .expect("quasi-steady stopped-rotor zero-alloc");

        // 2. DynamicInflow: negative axial thrust (drag), negative resisting Q (positive
        // windmilling start-up torque -Q > 0 on positive-pitch blades), exact midpoint
        // balance, positive dissipation, and smooth continuity from Omega -> 0+.
        let mut st_dyn = dyn_state;
        let mut out_dyn = [0.0; 7];
        let prop = dyn_comp
            .propose(&dyn_state, dt, &inputs_zero, &mut st_dyn, &mut out_dyn, cx)
            .expect("dynamic stopped-rotor step");
        let fs_ports::component::Proposal::Step(rcpt) = prop else {
            panic!("expected accepted stopped-rotor step");
        };
        let t_dyn = out_dyn[4];
        let q_dyn = out_dyn[5];
        assert!(t_dyn < 0.0, "expected axial braking drag T < 0, got {t_dyn}");
        assert!(
            q_dyn < 0.0 && out_dyn[0] > 0.0,
            "expected positive windmilling start-up torque (-Q > 0) for beta > 0, got Q={q_dyn}"
        );
        assert!(
            st_dyn.induced_mps < 0.0 && st_dyn.induced_mps > -0.4 * v_rel,
            "expected braking induction in (-0.4*V, 0), got {}",
            st_dyn.induced_mps
        );
        assert!(rcpt.dissipated_j > 0.0 && rcpt.entropy_generated_j_per_k > 0.0);

        // Exact independent blade-element integral at v_mid (phi = pi/2, alpha = beta - pi/2).
        let v_mid = 0.5 * st_dyn.induced_mps;
        let u_ax = v_rel + v_mid;
        let q_dyn_pa = 0.5 * RHO * u_ax * u_ax;
        let mut ref_t = 0.0;
        let mut ref_q = 0.0;
        for (i, st) in rotor.stations.iter().enumerate() {
            let alpha = st.beta_rad - core::f64::consts::FRAC_PI_2;
            let (cl, cd) = rotor.section_cl_cd(i, alpha, RHO, u_ax).unwrap();
            let low = if i == 0 {
                rotor.stations[0].r_over_r * 0.8
            } else {
                0.5 * (rotor.stations[i - 1].r_over_r + st.r_over_r)
            };
            let high = if i + 1 == rotor.stations.len() {
                1.0
            } else {
                0.5 * (st.r_over_r + rotor.stations[i + 1].r_over_r)
            };
            let dr = (high - low) * rotor.radius_m;
            let r = st.r_over_r * rotor.radius_m;
            ref_t -= q_dyn_pa * st.chord_m * cd * f64::from(rotor.n_blades) * dr;
            ref_q += q_dyn_pa * st.chord_m * cl * f64::from(rotor.n_blades) * r * dr;
        }
        assert!((t_dyn - ref_t).abs() < 1.0e-12 * ref_t.abs().max(1.0));
        assert!((q_dyn - ref_q).abs() < 1.0e-12 * ref_q.abs().max(1.0));
        let m_a = dyn_comp.inflow().apparent_mass_kg();
        let k_mom = 2.0 * RHO * dyn_comp.inflow().area_m2();
        let mid_res = (2.0 * m_a / dt) * v_mid + k_mom * v_mid * u_ax - ref_t;
        let mid_scale = (ref_t.abs() + 2.0 * m_a / dt).max(1.0);
        assert!(
            mid_res.abs() < 1.0e-12 * mid_scale,
            "midpoint residual {mid_res:.3e} (rel {:.3e})",
            mid_res.abs() / mid_scale
        );

        // Continuity as Omega -> 0+ in both DynamicInflow and QuasiSteady.
        let mut st_eps = dyn_state;
        let mut out_eps = [0.0; 7];
        dyn_comp
            .propose(&dyn_state, dt, &inputs_eps, &mut st_eps, &mut out_eps, cx)
            .expect("dynamic omega=1e-6 step");
        assert!((t_dyn - out_eps[4]).abs() <= 1.0e-6 * t_dyn.abs());
        assert!((q_dyn - out_eps[5]).abs() <= 1.0e-6 * q_dyn.abs());
        assert!((st_dyn.induced_mps - st_eps.induced_mps).abs() <= 1.0e-6 * st_dyn.induced_mps.abs());

        let mut st_qs = qs_state;
        let mut out_qs = [0.0; 7];
        let mut out_qs_eps = [0.0; 7];
        qs_comp
            .propose(&qs_state, dt, &inputs_zero, &mut st_qs, &mut out_qs, cx)
            .expect("quasi-steady stopped-rotor step");
        qs_comp
            .propose(&qs_state, dt, &inputs_eps, &mut st_qs, &mut out_qs_eps, cx)
            .expect("quasi-steady omega=1e-6 step");
        assert!(out_qs[4] < 0.0 && out_qs[5] < 0.0 && out_qs[6] < 0.0);
        assert!((out_qs[4] - out_qs_eps[4]).abs() <= 1.0e-6 * out_qs[4].abs());
        assert!((out_qs[5] - out_qs_eps[5]).abs() <= 1.0e-6 * out_qs[5].abs());

        // -0.0 and +0.0 shaft flow inputs must be bit-identical.
        let mut st_neg0 = dyn_state;
        let mut out_neg0 = [0.0; 7];
        dyn_comp
            .propose(&dyn_state, dt, &[-0.0, -v_rel, 0.0, T_AMB_K], &mut st_neg0, &mut out_neg0, cx)
            .expect("dynamic -0.0 shaft input");
        assert_eq!(st_neg0.induced_mps.to_bits(), st_dyn.induced_mps.to_bits());
        assert_eq!(out_neg0[4].to_bits(), out_dyn[4].to_bits());
        assert_eq!(out_neg0[5].to_bits(), out_dyn[5].to_bits());

        // 3. Exact cos(pi/2) == 0 trigonometric limit: symmetric drag-only blade yields exact
        // zero torque (0.0), and zero-drag blade yields exact zero thrust (0.0).
        let drag_only = RotorComponent::quasi_steady(
            ConstantCoeffRotor {
                rotor: rotor.clone(),
                cl: 0.0,
                cd: 1.98,
            },
            RHO,
        )
        .unwrap();
        let mut out_do = [0.0; 7];
        drag_only
            .propose(&qs_state, dt, &inputs_zero, &mut st_qs, &mut out_do, cx)
            .unwrap();
        assert!(out_do[4] < 0.0);
        assert_eq!(out_do[5], 0.0, "drag-only stopped blade must produce exact zero torque");

        let zero_drag = RotorComponent::quasi_steady(
            ConstantCoeffRotor {
                rotor: rotor.clone(),
                cl: -0.75,
                cd: 0.0,
            },
            RHO,
        )
        .unwrap();
        let mut out_zd = [0.0; 7];
        zero_drag
            .propose(&qs_state, dt, &inputs_zero, &mut st_qs, &mut out_zd, cx)
            .unwrap();
        assert_eq!(out_zd[4], 0.0, "zero-drag stopped blade must produce exact zero thrust");
        assert_eq!(out_zd[6], 0.0, "zero-drag stopped blade must produce exact zero induction");
        assert!(out_zd[5] < 0.0);

        // 4. Narrow attached-only polar still refuses honestly via station-section-domain.
        let narrow = NarrowAttachedRotor {
            rotor: rotor.clone(),
            max_alpha_rad: 0.30,
        };
        let narrow_dyn = RotorComponent::dynamic_inflow(narrow, RHO).unwrap();
        let narrow_qs = RotorComponent::quasi_steady(
            NarrowAttachedRotor {
                rotor: rotor.clone(),
                max_alpha_rad: 0.30,
            },
            RHO,
        )
        .unwrap();
        let mut out_err = [0.0; 7];
        match narrow_dyn.propose(&dyn_state, dt, &inputs_zero, &mut st_dyn, &mut out_err, cx) {
            Err(RotorComponentError::Refused(r)) => assert_eq!(r.code, "station-section-domain"),
            other => panic!("expected station-section-domain refusal in dynamic mode, got {other:?}"),
        }
        match narrow_qs.propose(&qs_state, dt, &inputs_zero, &mut st_qs, &mut out_err, cx) {
            Err(RotorComponentError::Refused(r)) => assert_eq!(r.code, "station-section-domain"),
            other => panic!("expected station-section-domain refusal in quasi-steady mode, got {other:?}"),
        }

        // 5. Analytic braking momentum equilibrium across all stations of sample_rotor():
        //    for constant cd = 1.98 at Omega == 0, k_i*(V+w_i)^2 = -(V+w_i)*w_i
        //    => w_i* = -(k_i / (1 + k_i)) * V where k_i = B*c_i*cd/(8*pi*r_i*F_i).
        let r_root = rotor.stations[0].r_over_r * 0.8 * rotor.radius_m;
        let b_f64 = f64::from(rotor.n_blades);
        let mut ref_t_do = 0.0;
        let mut ref_w_num = 0.0;
        let mut ref_span = 0.0;
        for (i, st) in rotor.stations.iter().enumerate() {
            let r = st.r_over_r * rotor.radius_m;
            let f_tip = (2.0 / PI) * (-0.5 * b_f64 * (rotor.radius_m - r) / r).exp().acos();
            let f_root = (2.0 / PI) * (-0.5 * b_f64 * (r - r_root) / r).exp().acos();
            let prandtl = (f_tip * f_root).clamp(1.0e-3, 1.0);
            let k_i = b_f64 * st.chord_m * 1.98 / (8.0 * PI * r * prandtl);
            let w_star = -(k_i / (1.0 + k_i)) * v_rel;
            let u_i = v_rel + w_star;
            let low = if i == 0 {
                rotor.stations[0].r_over_r * 0.8
            } else {
                0.5 * (rotor.stations[i - 1].r_over_r + st.r_over_r)
            };
            let high = if i + 1 == rotor.stations.len() {
                1.0
            } else {
                0.5 * (st.r_over_r + rotor.stations[i + 1].r_over_r)
            };
            let dr = (high - low) * rotor.radius_m;
            ref_t_do -= 0.5 * RHO * u_i * u_i * st.chord_m * 1.98 * b_f64 * dr;
            ref_w_num += w_star * dr;
            ref_span += dr;
        }
        assert!((out_do[4] - ref_t_do).abs() < 1.0e-9 * ref_t_do.abs());
        assert!((out_do[6] - ref_w_num / ref_span).abs() < 1.0e-9);

        // 6. Extreme drag solidity pushing braking induction past a = 0.4 refuses honestly.
        let mut dense_rotor = rotor;
        dense_rotor.n_blades = 8;
        let bluff_qs = RotorComponent::quasi_steady(
            ConstantCoeffRotor {
                rotor: dense_rotor.clone(),
                cl: 0.0,
                cd: 8.0,
            },
            RHO,
        )
        .unwrap();
        match bluff_qs.propose(&qs_state, dt, &inputs_zero, &mut st_qs, &mut out_err, cx) {
            Err(RotorComponentError::Refused(r)) => assert!(
                matches!(r.code, "station-wake-domain" | "station-did-not-converge"),
                "unexpected refusal code {}",
                r.code
            ),
            other => panic!("expected wake-domain/nonconvergence refusal for high-solidity drag, got {other:?}"),
        }
        let bluff_dyn = RotorComponent::dynamic_inflow(
            ConstantCoeffRotor {
                rotor: dense_rotor,
                cl: 0.0,
                cd: 8.0,
            },
            RHO,
        )
        .unwrap();
        assert!(
            bluff_dyn
                .propose(&dyn_state, 10.0, &inputs_zero, &mut st_dyn, &mut out_err, cx)
                .is_err(),
            "high-solidity dynamic stopped rotor exceeding a=0.4 must refuse"
        );
    });
}

#[test]
fn stopped_rotor_drag_and_windmilling_torque_conform_with_closed_work_in_both_modes() {
    let v_rel = 6.0_f64;
    let dt = 0.02;
    let old = RotorInflowState::default();
    let stale = RotorInflowState::new(1.5);
    let inputs = [0.0, -4.0, 2.0, T_AMB_K];

    for mode in [RotorInflowMode::DynamicInflow, RotorInflowMode::QuasiSteady] {
        let comp = RotorComponent::new(sample_rotor(), RHO, mode).unwrap();
        with_cx(|cx| {
            let case = Case {
                state: &old,
                stale: &stale,
                dt_s: dt,
                inputs: &inputs,
            };
            check_component(&comp, &case, cx).expect("stopped rotor must conform");
            check_zero_alloc_propose(&comp, &case, 2, 5, |f| allocations_of(f), cx)
                .expect("stopped rotor must keep zero warm allocations");

            let mut next = stale;
            let mut out = [f64::NAN; 7];
            let proposal = comp
                .propose(&old, dt, &inputs, &mut next, &mut out, cx)
                .unwrap();
            let fs_ports::component::Proposal::Step(receipt) = proposal else {
                panic!("stopped rotor must accept the proposed step");
            };
            assert!(out.iter().all(|value| value.is_finite()));
            assert!(
                out[4] < 0.0,
                "stopped blades must oppose axial flow: {out:?}"
            );
            assert!(
                out[5] < 0.0,
                "pitched blades must exert a windmilling torque: {out:?}"
            );
            assert_eq!(out[0], -out[5]);
            assert_eq!(out[1], out[4]);
            assert_eq!(out[2], -out[4]);
            assert!(out[6] < 0.0 && out[6] >= -0.4 * v_rel);

            // The locked shaft does no work, even though its aerodynamic
            // torque is nonzero. The incident air supplies drag work, wake
            // kinetic energy and heat through the existing physical ports.
            let work_j = dt * (out[0] * inputs[0] + out[1] * inputs[1] + out[2] * inputs[2]);
            let storage_j =
                comp.stored_energy_j(&next).unwrap() - comp.stored_energy_j(&old).unwrap();
            assert!(work_j > 0.0 && receipt.dissipated_j > 0.0);
            assert!((receipt.stored_change_j - storage_j).abs() < 1.0e-12);
            assert!((work_j - storage_j - receipt.dissipated_j).abs() < 1.0e-11 * work_j.max(1.0));
            assert!((-out[3] * dt - receipt.dissipated_j).abs() < 1.0e-12);
            assert!(
                (receipt.entropy_generated_j_per_k - receipt.dissipated_j / T_AMB_K).abs()
                    < 1.0e-14
            );
            assert_eq!(receipt.numerical_loss_j, 0.0);

            match mode {
                RotorInflowMode::DynamicInflow => {
                    assert!(next.induced_mps < 0.0 && storage_j > 0.0);
                    assert_eq!(out[6], next.induced_mps);
                    let midpoint = 0.5 * (old.induced_mps + next.induced_mps);
                    let inertia_n = comp.inflow().apparent_mass_kg()
                        * (next.induced_mps - old.induced_mps)
                        / dt;
                    let flux_n = 2.0 * RHO * PI * RADIUS * RADIUS * midpoint * (v_rel + midpoint);
                    assert!(
                        (inertia_n + flux_n - out[4]).abs() < 1.0e-10 * out[4].abs().max(1.0),
                        "stopped-rotor wake momentum must balance"
                    );
                }
                RotorInflowMode::QuasiSteady => {
                    assert_eq!(next.induced_mps, 0.0);
                    assert_eq!(storage_j, 0.0);
                }
            }

            // A negative wake state remains durable. Splitting the same
            // relative flow between body motion and wind changes no loads.
            let mut words = Vec::new();
            assert!(comp.encode_state(&next, &mut words));
            assert_eq!(comp.decode_state(&words), Some(next));
            let mut split_state = stale;
            let mut split_out = [0.0; 7];
            let split = comp
                .propose(
                    &old,
                    dt,
                    &[0.0, -v_rel, 0.0, T_AMB_K],
                    &mut split_state,
                    &mut split_out,
                    cx,
                )
                .unwrap();
            assert_eq!(split, proposal);
            assert_eq!(split_state, next);
            assert_eq!(split_out.map(f64::to_bits), out.map(f64::to_bits));
        });
    }
}

#[test]
fn stopped_rotor_is_the_continuous_limit_of_positive_spin_in_both_modes() {
    let old = RotorInflowState::default();
    for mode in [RotorInflowMode::DynamicInflow, RotorInflowMode::QuasiSteady] {
        let comp = RotorComponent::new(sample_rotor(), RHO, mode).unwrap();
        with_cx(|cx| {
            let evaluate = |omega: f64| {
                let mut next = old;
                let mut out = [0.0; 7];
                let proposal = comp
                    .propose(
                        &old,
                        0.02,
                        &[-omega, -6.0, 0.0, T_AMB_K],
                        &mut next,
                        &mut out,
                        cx,
                    )
                    .unwrap();
                assert!(matches!(proposal, fs_ports::component::Proposal::Step(_)));
                (next, out)
            };
            let (stopped, stopped_out) = evaluate(0.0);
            let mut previous_error = f64::INFINITY;
            for omega in [1.0e-3, 1.0e-4, 1.0e-5] {
                let (next, out) = evaluate(omega);
                let mut error = (next.induced_mps - stopped.induced_mps).abs()
                    / stopped.induced_mps.abs().max(1.0);
                for (actual, reference) in out.iter().zip(stopped_out) {
                    error = error.max((actual - reference).abs() / reference.abs().max(1.0));
                }
                assert!(error.is_finite());
                assert!(
                    error < 0.2 * previous_error,
                    "{mode:?}: response must approach the stopped limit as omega decreases: {error:e} vs {previous_error:e}"
                );
                previous_error = error;
            }
            assert!(
                previous_error < 2.0e-5,
                "{mode:?}: stopped limit error={previous_error:e}"
            );
        });
    }
}

struct ExplicitHubRotor {
    rotor: Rotor,
    hub_ratio: f64,
}

impl RotorInput for ExplicitHubRotor {
    fn geometry(&self) -> &Rotor {
        &self.rotor
    }

    fn hub_radius_ratio(&self) -> Option<f64> {
        Some(self.hub_ratio)
    }

    fn section_cl_cd(
        &self,
        station_index: usize,
        alpha_rad: f64,
        density_kg_m3: f64,
        relative_speed_mps: f64,
    ) -> Result<(f64, f64), fs_airfoil::Refusal> {
        self.rotor
            .section_cl_cd(station_index, alpha_rad, density_kg_m3, relative_speed_mps)
    }
}

#[test]
fn bemt_solve_honors_explicit_hub_radius_ratio_and_matches_quasi_steady_component() {
    let base = sample_rotor();
    let custom = ExplicitHubRotor {
        rotor: base.clone(),
        hub_ratio: 0.08,
    };
    let v_rel = 5.0;
    let omega = 42.0;
    let sol_default = bemt_solve(&base, RHO, v_rel, omega).expect("default bemt");
    let sol_custom = bemt_solve(&custom, RHO, v_rel, omega).expect("explicit-hub bemt");
    assert!(
        (sol_custom.thrust_n - sol_default.thrust_n).abs() > 1.0e-3,
        "explicit smaller hub cutout must widen station 0 and change thrust"
    );

    let qs = RotorComponent::quasi_steady(custom, RHO).expect("explicit-hub quasi-steady");
    let mut next = RotorInflowState::default();
    let mut out = [0.0; 7];
    with_cx(|cx| {
        qs.propose(
            &RotorInflowState::default(),
            0.01,
            &[-omega, -v_rel, 0.0, T_AMB_K],
            &mut next,
            &mut out,
            cx,
        )
        .unwrap();
    });
    assert_eq!(out[4].to_bits(), sol_custom.thrust_n.to_bits());
    assert_eq!(out[5].to_bits(), sol_custom.torque_nm.to_bits());

    // Invalid hub ratios must refuse cleanly.
    for bad in [-0.01, base.stations[0].r_over_r, f64::NAN] {
        let invalid = ExplicitHubRotor {
            rotor: base.clone(),
            hub_ratio: bad,
        };
        assert_eq!(
            bemt_solve(&invalid, RHO, v_rel, omega).unwrap_err().code,
            "operating-point-invalid"
        );
    }
}

struct ZeroAtOldDecreasingThrust {
    rotor: Rotor,
    v_rel: f64,
    v_old: f64,
    v_target: f64,
    t_target: f64,
}

impl RotorInput for ZeroAtOldDecreasingThrust {
    fn geometry(&self) -> &Rotor {
        &self.rotor
    }

    fn section_cl_cd(
        &self,
        station_index: usize,
        alpha_rad: f64,
        density_kg_m3: f64,
        relative_speed_mps: f64,
    ) -> Result<(f64, f64), fs_airfoil::Refusal> {
        let st = &self.rotor.stations[station_index];
        let phi = st.beta_rad - alpha_rad;
        let u_ax = relative_speed_mps * phi.sin();
        let v_mid = u_ax - self.v_rel;
        let total_t = self.t_target * (self.v_old - v_mid) / (self.v_old - self.v_target);
        let per_station = total_t / (self.rotor.stations.len() as f64);
        let low = if station_index == 0 {
            self.rotor.stations[0].r_over_r * 0.8
        } else {
            0.5 * (self.rotor.stations[station_index - 1].r_over_r + st.r_over_r)
        };
        let high = if station_index + 1 == self.rotor.stations.len() {
            1.0
        } else {
            0.5 * (st.r_over_r + self.rotor.stations[station_index + 1].r_over_r)
        };
        let dr = (high - low) * self.rotor.radius_m;
        let q = 0.5 * density_kg_m3 * relative_speed_mps * relative_speed_mps;
        let area = st.chord_m * dr * f64::from(self.rotor.n_blades);
        Ok((per_station / (q * area * phi.cos()), 0.0))
    }
}

#[test]
fn step_rotor_scales_midpoint_tolerance_when_loads_grow_past_initial_thrust() {
    // Start at v_old = 2000 where T(v_old) == 0 and (2*m_a/dt)*(v_old+1) << 1, so scale0 == 1.0,
    // while the exact admitted equilibrium sits at v_mid ≈ 1500.1234567890123 (v_new ≈ 1000.25 > 0)
    // with thrust ≈ flux ≈ 2.2e7 N (1 ULP ≈ 3.7e-9 N >> 1e-13 * scale0). Without local flux/thrust
    // tolerance scaling, bracket exhaustion triggers a false dynamic-inflow-nonconvergence refusal.
    let inflow = fs_airscrew::dynamic_inflow::UniformAxialInflow::new(RADIUS, RHO).unwrap();
    let v_rel = 100.0;
    let v_old = 2000.0;
    let v_target = 1500.123_456_789_012_3;
    let dt = 1.0e8;
    let t_target = 2.0 * RHO * inflow.area_m2() * v_target * (v_rel + v_target)
        + (2.0 * inflow.apparent_mass_kg() / dt) * (v_target - v_old);
    let rotor = ZeroAtOldDecreasingThrust {
        rotor: sample_rotor(),
        v_rel,
        v_old,
        v_target,
        t_target,
    };
    let step = inflow
        .step_rotor(&rotor, v_old, v_rel, 1000.0, dt)
        .expect("large-flux equilibrium from zero initial thrust must converge");
    let v_mid = step.inflow.midpoint_induced_mps;
    assert!((v_mid - v_target).abs() <= 1.0e-12 * v_target);
    let flux = 2.0 * RHO * inflow.area_m2() * v_mid * (v_rel + v_mid);
    let scale = flux.abs().max(step.thrust_n.abs()).max(1.0);
    let res = (2.0 * inflow.apparent_mass_kg() / dt) * (v_mid - v_old) + flux - step.thrust_n;
    assert!(
        res.abs() <= 1.0e-12 * scale,
        "rel residual {:.3e} exceeded 1e-12",
        res.abs() / scale
    );
}


#[test]
fn wake_power_port_exchanges_work_at_the_solved_midpoint_without_allocating() {
    let component = RotorComponent::dynamic_inflow_with_wake(sample_rotor(), RHO).unwrap();
    let old = RotorInflowState::new(0.5);
    let stale = RotorInflowState::new(2.0);
    let dt = 0.02;
    let omega = 45.0;
    let axial = 6.0;

    assert_eq!(component.ports().len(), 6);
    assert_eq!(component.ports()[5].id().as_str(), "wake");
    for port in 0..6 {
        assert_eq!(component.output_input_mask(port), 0b100111);
    }
    assert_eq!(component.output_input_mask(6), 0);

    with_cx(|cx| {
        let mut inductions = [0.0; 3];
        for (index, force) in [-5.0, 0.0, 5.0].into_iter().enumerate() {
            let inputs = [-omega, -axial, 0.0, T_AMB_K, force];
            let case = Case {
                state: &old,
                stale: &stale,
                dt_s: dt,
                inputs: &inputs,
            };
            check_component(&component, &case, cx).expect("loaded wake port conformance");
            check_zero_alloc_propose(&component, &case, 2, 10, |f| allocations_of(f), cx)
                .expect("loaded wake steps must not allocate");
            let mut next = stale;
            let mut out = [0.0; 8];
            let fs_ports::component::Proposal::Step(receipt) = component
                .propose(&old, dt, &inputs, &mut next, &mut out, cx)
                .unwrap()
            else {
                panic!("expected an accepted loaded wake step");
            };
            let midpoint = 0.5 * (old.induced_mps + next.induced_mps);
            assert!((out[7] - midpoint).abs() <= 4.0 * f64::EPSILON * midpoint.abs().max(1.0));
            let native = component
                .inflow()
                .step_rotor_with_load(component.input(), old.induced_mps, axial, omega, force, dt)
                .unwrap();
            assert_eq!(
                out[7].to_bits(),
                native.inflow.midpoint_induced_mps.to_bits()
            );
            assert_eq!(out[6].to_bits(), next.induced_mps.to_bits());
            assert_ne!(out[7].to_bits(), out[6].to_bits());
            let blade = component
                .inflow()
                .evaluate(component.input(), axial, midpoint, omega)
                .unwrap();
            assert!((out[4] - blade.thrust_n).abs() < 1.0e-12);
            assert!((out[5] - blade.torque_nm).abs() < 1.0e-12);

            // Independent momentum/work reconstruction from the public ports:
            // blade thrust and receiver force are separate momentum sources.
            let mass = (8.0 / 3.0) * RHO * RADIUS.powi(3);
            let flux = 2.0 * RHO * PI * RADIUS.powi(2) * midpoint * (axial + midpoint);
            let momentum_residual =
                mass * (next.induced_mps - old.induced_mps) / dt + flux - out[4] - force;
            assert!(momentum_residual.abs() < 1.0e-9, "{momentum_residual}");
            let storage = 0.5
                * mass
                * (next.induced_mps - old.induced_mps)
                * (next.induced_mps + old.induced_mps);
            let mechanical_work = dt
                * (out[0] * inputs[0]
                    + out[1] * inputs[1]
                    + out[2] * inputs[2]
                    + out[7] * inputs[4]);
            let heat_out = -dt * out[3];
            assert!((storage - receipt.stored_change_j).abs() < 1.0e-12);
            assert!((mechanical_work - storage - heat_out).abs() < 1.0e-10);
            assert!(heat_out >= 0.0);
            inductions[index] = next.induced_mps;
        }
        assert!(
            inductions[0] < inductions[1] && inductions[1] < inductions[2],
            "a signed receiver force must actually alter wake momentum: {inductions:?}"
        );
    });
}

#[test]
fn zero_wake_force_preserves_the_existing_component_and_loads_layout() {
    let legacy = RotorComponent::dynamic_inflow(sample_rotor(), RHO).unwrap();
    let loaded = RotorComponent::dynamic_inflow_with_wake(sample_rotor(), RHO).unwrap();
    assert_eq!(legacy.ports().len(), 5);
    let old = RotorInflowState::new(0.5);
    let inputs = [-45.0, -6.0, 0.0, T_AMB_K];
    with_cx(|cx| {
        let mut old_next = old;
        let mut new_next = old;
        let mut old_out = [0.0_f64; 7];
        let mut new_out = [0.0_f64; 8];
        let a = legacy
            .propose(&old, 0.01, &inputs, &mut old_next, &mut old_out, cx)
            .unwrap();
        let b = loaded
            .propose(
                &old,
                0.01,
                &[inputs[0], inputs[1], inputs[2], inputs[3], 0.0],
                &mut new_next,
                &mut new_out,
                cx,
            )
            .unwrap();
        assert_eq!(
            old_next.induced_mps.to_bits(),
            new_next.induced_mps.to_bits()
        );
        assert_eq!(
            old_out.map(f64::to_bits),
            std::array::from_fn::<_, 7, _>(|i| new_out[i].to_bits())
        );
        assert_eq!(
            a, b,
            "zero receiver force preserves the entire energy receipt"
        );

        let mut out = [0.0; 8];
        assert!(matches!(
            loaded.propose(&old, 0.01, &inputs, &mut new_next, &mut out, cx),
            Err(RotorComponentError::Invalid(_))
        ));
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                loaded.propose(
                    &old,
                    0.01,
                    &[-45.0, -6.0, 0.0, T_AMB_K, bad],
                    &mut new_next,
                    &mut out,
                    cx,
                ),
                Err(RotorComponentError::NonFinite)
            ));
        }
    });
}
