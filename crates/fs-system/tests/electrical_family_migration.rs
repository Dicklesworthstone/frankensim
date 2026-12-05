//! Electrical family migration onto the frozen `fs-ports::Component` v1 kernel
//! (bead `frankensim-rc-1109-root-3gc12.9.2`: `circuit_enthalpy` & `material_circuit`).
//!
//! Covers the complete set of `.9.2` family requirements on ONE `fs-system`
//! composition kernel:
//! 1. Closed-form RC and underdamped RLC step responses with Joule heating and
//!    exact ledger energy/entropy closure;
//! 2. Loaded DC motor closed-form 2-eigenvalue transient & steady-state step
//!    response with dual-body armature/load heating, PLUS direct coupling of a
//!    real `data/matdb` Nickel-200 `OhmicResistor(R(T))` + `Gyrator(K_t)` to a
//!    native 3-D `fs_mbd::component::RigidBody` rotor proving the universal
//!    equal-partition spin-up theorem (`E_rot == Q_Joule == 0.5 * W_src`);
//! 3. Standalone `MosfetSwitch` (`G(V_gs)` channel conductance + unilateral
//!    `BodyDiode` + `DeviceOperatingBounds` + `heat` port + exact `jvp`/`vjp`):
//!    conformance (`check_component`, `check_port_tangent`, zero-alloc warm
//!    `propose`), operating-envelope refusals, and a PWM-switched inductive
//!    half-bridge proving ON conduction loss, switching-ramp overlap loss, and
//!    freewheeling body-diode loss all close the energy/entropy ledger;
//! 4. `material_circuit` composition: `NonlinearCapacitor` (`Q(V)` spline from
//!    `fs-phs`) discharging into a real Nickel-200 card-backed `OhmicResistor(R(T))`
//!    with exact initial-storage == final-thermal-rise closure.

use std::alloc::{GlobalAlloc, Layout, System as SystemAllocator};
use std::cell::Cell;
use std::path::Path;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::{NormalizedMaterialCardPack, PropertyKey, QueryPoint};
use fs_material::conductor::component::{OhmicResistor, Terminals};
use fs_material::conductor::graph::MaterialOhmicNode;
use fs_material::conductor::{ElectricalPropertyBasis, resolve_conductor_state_with_property};
use fs_material::state_point::MaterialPropertySelection;
use fs_mbd::component::RigidBody;
use fs_mbd::{
    Gravity, MassProperties, Pose, RigidBodyIntegrator, RigidBodyState, UnitQuaternion, Vec3,
};
use fs_phs::circuit::converter::commutation::gate::GateConductanceCurve;
use fs_phs::circuit::converter::commutation::{BodyDiode, DeviceOperatingBounds};
use fs_ports::PortKind;
use fs_ports::component::Component;
use fs_ports::component::conformance::{
    Case, check_component, check_port_tangent, check_zero_alloc_propose,
};
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_qty::{Dims, QuantitySpec};
use fs_system::constitutive::{CapacitorChargeCurve, NonlinearCapacitor};
use fs_system::elements::{
    Admittance, Conductance, Damper, Force, Gyrator, HeatCapacity, Mass, Motion, SignalClock,
    SignalSource, SourceAccount, Spring, Storage, Waveform,
};
use fs_system::semiconductor::{MosfetSwitch, SemiconductorError};
use fs_system::{PortRef, SolveConfig, SystemBuilder};

struct Counting;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

fn record_alloc() {
    if TRACKING.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOCATIONS.try_with(|c| c.set(c.get() + 1));
    }
}

fn allocations_of(f: impl FnOnce()) -> usize {
    ALLOCATIONS.with(|c| c.set(0));
    TRACKING.with(|t| t.set(true));
    f();
    TRACKING.with(|t| t.set(false));
    ALLOCATIONS.with(Cell::get)
}

// SAFETY: pure forwarding wrapper over `std::alloc::System` with lock-free
// thread-local counting that never allocates or inspects delegated memory.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY: forwarded unchanged to the system allocator.
        unsafe { SystemAllocator.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY: forwarded unchanged to the system allocator.
        unsafe { SystemAllocator.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: pointer and layout came from the system allocator.
        unsafe { SystemAllocator.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        // SAFETY: pointer, layout, and new_size forwarded unchanged.
        unsafe { SystemAllocator.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn with_cx<R>(seed: u64, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed,
                kernel_id: 92,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn hold_zero(b: &mut SystemBuilder, port: PortRef) {
    b.boundary(port, Box::new(|_, _, v: &mut [f64]| v.fill(0.0)))
        .expect("hold zero boundary");
}

fn nickel200_resistor(length_m: f64, area_m2: f64, terminals: Terminals) -> OhmicResistor {
    let pack_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/system/nickel200/nickel-200-annealed.fsmcdpk");
    let pack = NormalizedMaterialCardPack::from_bytes(
        &std::fs::read(&pack_path).expect("read nickel-200-annealed.fsmcdpk"),
    )
    .expect("decode nickel-200-annealed.fsmcdpk");
    let card = pack.card();
    let qs_temp = QuantitySpec::semantic(SemanticType::new(
        QuantityKind::AbsoluteTemperature,
        ValueForm::Static,
    ));
    let dimless = QuantitySpec::dimensional(Dims::NONE);
    let qp = QueryPoint::new()
        .with_quantity("temperature", qs_temp, 293.15)
        .unwrap()
        .with_quantity("engineering-reference-model", dimless, 1.0)
        .unwrap()
        .with_quantity("source-specimens-matched", dimless, 0.0)
        .unwrap()
        .with_quantity("annealed-material", dimless, 1.0)
        .unwrap()
        .with_quantity("source-constant-temperature-known", dimless, 0.0)
        .unwrap()
        .with_quantity("source-constant-heat-treatment-known", dimless, 0.0)
        .unwrap();
    let basis = ElectricalPropertyBasis::Resistivity;
    let key = PropertyKey::new("electrical-resistivity", basis.dimensions());
    let resolved = resolve_conductor_state_with_property(
        card,
        &qp,
        MaterialPropertySelection::SingleClaimOnly,
        basis,
        &key,
    )
    .expect("resolve Nickel-200 resistivity");
    let node = MaterialOhmicNode::try_new(
        card,
        resolved,
        "temperature",
        [173.15, 1373.15],
        length_m,
        area_m2,
    )
    .expect("MaterialOhmicNode");
    OhmicResistor::new(node, terminals).expect("OhmicResistor")
}

#[test]
fn closed_form_rc_and_rlc_step_responses_with_joule_heating() {
    let elec = PortKind::ElectricalVoltageCurrent;

    // -------------------------------------------------------------------------
    // 1. Closed-form RC step response: V_0 = 12 V, R = 10 Ohm, C = 1e-3 F
    //    tau = R C = 0.01 s, V_C(t) = V_0 (1 - exp(-t / tau)),
    //    at t -> inf: E_C = Q_Joule = 0.5 C V_0^2 = 0.072 J.
    // -------------------------------------------------------------------------
    let v0 = 12.0;
    let r_ohm = 10.0;
    let c_f = 1.0e-3;
    let tau = r_ohm * c_f;
    let cap_th = 5.0;
    let t0_k = 300.0;

    let mut b = SystemBuilder::new();
    let src = b
        .add_with_tangent(
            "src",
            Force::in_domain(elec, Waveform::constant(v0).unwrap()),
            SourceAccount::default(),
        )
        .unwrap();
    let cap = b
        .add_with_tangent("cap", Storage::in_domain(elec, c_f).unwrap(), 0.0_f64)
        .unwrap();
    let res = b
        .add_with_tangent("res", Admittance::in_domain(elec, 1.0 / r_ohm).unwrap(), ())
        .unwrap();
    let sink = b
        .add_with_tangent("sink", HeatCapacity::new(cap_th).unwrap(), t0_k)
        .unwrap();
    let p = |b: &SystemBuilder, n, name| b.port(n, name).unwrap();
    b.common_effort(p(&b, src, "p"), &[p(&b, res, "a")]).unwrap();
    b.common_effort(p(&b, cap, "p"), &[p(&b, res, "b")]).unwrap();
    let h_res = p(&b, res, "heat");
    b.common_effort(p(&b, sink, "heat"), &[h_res]).unwrap();

    let mut sys = b.seal().unwrap();
    sys.guess(h_res, &[t0_k]);
    let dt = 2.0e-4; // tau / 50
    let mut max_rel_err = 0.0_f64;
    with_cx(1, |cx| {
        for step in 1..=700 {
            // 0.14 s = 14 tau
            sys.step(dt, cx).expect("RC step");
            let t = step as f64 * dt;
            let q: f64 = *sys.state(cap).unwrap();
            let vc = q / c_f;
            let exact = v0 * (1.0 - (-t / tau).exp());
            let rel = (vc - exact).abs() / v0;
            max_rel_err = max_rel_err.max(rel);
        }
    });
    assert!(
        max_rel_err <= 1.0e-4,
        "RC step response max relative error {max_rel_err} > 1e-4"
    );
    let q_end: f64 = *sys.state(cap).unwrap();
    let t_end: f64 = *sys.state(sink).unwrap();
    let src_end: SourceAccount = *sys.state(src).unwrap();
    let e_half = 0.5 * c_f * v0 * v0;
    let e_cap = 0.5 * q_end * q_end / c_f;
    let q_joule = sys.ledger().total_dissipated_j();
    let w_src = -src_end.energy_in_j;
    assert!((e_cap - e_half).abs() <= 1.0e-5 * e_half);
    assert!((q_joule - e_half).abs() <= 1.0e-5 * e_half);
    assert!((w_src - 2.0 * e_half).abs() <= 1.0e-5 * e_half);
    assert!((cap_th * (t_end - t0_k) - q_joule).abs() <= 1.0e-11);
    assert!(sys.ledger().energy_residual_j().abs() <= 1.0e-13);
    assert!(sys.ledger().entropy_generated_j_per_k() > 0.0);

    // -------------------------------------------------------------------------
    // 2. Closed-form underdamped series RLC step response:
    //    V_0 = 10 V, L = 0.05 H, R = 4.0 Ohm, C = 1e-3 F
    //    alpha = R / (2L) = 40 s^-1, omega_0 = 1 / sqrt(LC) = 141.421356 rad/s,
    //    omega_d = sqrt(omega_0^2 - alpha^2) = 135.646600 rad/s.
    //    i(t) = (V_0 / (omega_d L)) * exp(-alpha t) * sin(omega_d t).
    // -------------------------------------------------------------------------
    let v_rlc: f64 = 10.0;
    let l_h: f64 = 0.05;
    let r_rlc: f64 = 4.0;
    let c_rlc: f64 = 1.0e-3;
    let alpha = r_rlc / (2.0 * l_h);
    let omega_0_sq = 1.0 / (l_h * c_rlc);
    let omega_d = (omega_0_sq - alpha * alpha).sqrt();

    let mut b2 = SystemBuilder::new();
    let vsrc = b2
        .add_with_tangent(
            "vsrc",
            Force::in_domain(elec, Waveform::constant(v_rlc).unwrap()),
            SourceAccount::default(),
        )
        .unwrap();
    let ind = b2
        .add_with_tangent(
            "ind",
            Mass::in_domain(elec, l_h).unwrap(),
            Motion {
                position_m: 0.0,
                velocity_m_s: 0.0,
            },
        )
        .unwrap();
    let cap2 = b2
        .add_with_tangent(
            "cap",
            Spring::in_domain(elec, 1.0 / c_rlc, 0.0).unwrap(),
            0.0_f64,
        )
        .unwrap();
    let res2 = b2
        .add_with_tangent("res", Damper::in_domain(elec, r_rlc).unwrap(), ())
        .unwrap();
    let sink2 = b2
        .add_with_tangent("sink", HeatCapacity::new(cap_th).unwrap(), t0_k)
        .unwrap();

    let p2 = |b: &SystemBuilder, n, name| b.port(n, name).unwrap();
    // Series loop: `ind` (EffortIn) sets the loop current; `vsrc`, `cap2.a`, `res2.a`
    // share that current via `common_flow`, with `cap2.b` and `res2.b` held at 0.
    // Sign check: members receive `-i`, so `cap2.a` sees `-i` (`q' = -i`),
    // `res2.a` sees `-i` (`V_R = -R i`), and `ind` receives sum of member efforts
    // = `V_0 + V_cap + V_res = V_0 - (-q)/C - R i` when `vsrc` is `+V_0`!
    b2.common_flow(
        p2(&b2, ind, "p"),
        &[p2(&b2, vsrc, "p"), p2(&b2, cap2, "a"), p2(&b2, res2, "a")],
    )
    .unwrap();
    let cb = p2(&b2, cap2, "b");
    let rb = p2(&b2, res2, "b");
    hold_zero(&mut b2, cb);
    hold_zero(&mut b2, rb);
    let h2 = p2(&b2, res2, "heat");
    b2.common_effort(p2(&b2, sink2, "heat"), &[h2]).unwrap();

    let mut sys2 = b2.seal().unwrap();
    sys2.guess(h2, &[t0_k]);
    let dt2 = 2.0e-4; // ~1/230 of period
    let mut max_i_err = 0.0_f64;
    let i_scale = v_rlc / (omega_d * l_h);
    with_cx(2, |cx| {
        for step in 1..=1200 {
            // 0.24 s = 9.6 / alpha (settled)
            sys2.step(dt2, cx).expect("RLC step");
            let t = step as f64 * dt2;
            let m: Motion = *sys2.state(ind).unwrap();
            let exact_i = (v_rlc / (omega_d * l_h)) * (-alpha * t).exp() * (omega_d * t).sin();
            max_i_err = max_i_err.max((m.velocity_m_s - exact_i).abs() / i_scale);
        }
    });
    assert!(
        max_i_err <= 5.0e-4,
        "RLC current transient max relative error {max_i_err} > 5e-4"
    );
    let e_rlc_half = 0.5 * c_rlc * v_rlc * v_rlc;
    let q_rlc = sys2.ledger().total_dissipated_j();
    let t2_end: f64 = *sys2.state(sink2).unwrap();
    assert!((q_rlc - e_rlc_half).abs() <= 1.0e-4 * e_rlc_half);
    assert!((cap_th * (t2_end - t0_k) - q_rlc).abs() <= 1.0e-11);
    assert!(sys2.ledger().energy_residual_j().abs() <= 1.0e-13);
    assert!(sys2.ledger().entropy_generated_j_per_k() > 0.0);
}

#[test]
fn dc_motor_closed_form_and_fs_mbd_rigid_body_r_of_t_heating() {
    let elec = PortKind::ElectricalVoltageCurrent;
    let rot = PortKind::RotationalTorqueAngularVelocity;

    // -------------------------------------------------------------------------
    // 2a. Loaded DC motor step response vs exact 2-eigenvalue closed form:
    //     L di/dt = V_s - R i - K_t omega
    //     J d(omega)/dt = K_t i - B omega
    //     Armature Joule heat -> thermal_arm; viscous load heat -> thermal_load;
    //     coupled via thermal Conductance.
    // -------------------------------------------------------------------------
    let v_s: f64 = 24.0;
    let l_h: f64 = 0.02;
    let r_ohm: f64 = 2.0;
    let k_t: f64 = 0.5;
    let j_rot: f64 = 0.01;
    let b_visc: f64 = 0.04;

    // Exact eigenvalues of [[ -R/L, -K_t/L ], [ K_t/J, -B/J ]]:
    // trace = -(R/L + B/J) = -(100 + 4) = -104
    // det   = (R B + K_t^2) / (L J) = (0.08 + 0.25) / 2e-4 = 1650
    let tr = -(r_ohm / l_h + b_visc / j_rot);
    let det = (r_ohm * b_visc + k_t * k_t) / (l_h * j_rot);
    let disc = (tr * tr - 4.0 * det).sqrt();
    let lam1 = 0.5 * (tr + disc); // slower mechanical pole
    let lam2 = 0.5 * (tr - disc); // faster electrical pole
    let omega_inf = k_t * v_s / (r_ohm * b_visc + k_t * k_t);
    let i_inf = b_visc * v_s / (r_ohm * b_visc + k_t * k_t);
    // Initial conditions: omega(0)=0, omega'(0)=0 =>
    //   omega(t) = omega_inf * (1 + (lam2 * exp(lam1 t) - lam1 * exp(lam2 t)) / (lam1 - lam2))
    let exact_omega = |t: f64| {
        omega_inf
            * (1.0 + (lam2 * (lam1 * t).exp() - lam1 * (lam2 * t).exp()) / (lam1 - lam2))
    };
    let exact_i = |t: f64| {
        let domega_dt = omega_inf * (lam1 * lam2 / (lam1 - lam2))
            * ((lam1 * t).exp() - (lam2 * t).exp());
        (j_rot * domega_dt + b_visc * exact_omega(t)) / k_t
    };

    let c_arm = 50.0;
    let c_load = 80.0;
    let t0_k = 300.0;
    let mut b = SystemBuilder::new();
    let src = b
        .add_with_tangent(
            "v_s",
            Force::in_domain(elec, Waveform::constant(v_s).unwrap()),
            SourceAccount::default(),
        )
        .unwrap();
    let l_arm = b
        .add_with_tangent(
            "l_arm",
            Mass::in_domain(elec, l_h).unwrap(),
            Motion {
                position_m: 0.0,
                velocity_m_s: 0.0,
            },
        )
        .unwrap();
    let r_arm = b
        .add_with_tangent("r_arm", Damper::in_domain(elec, r_ohm).unwrap(), ())
        .unwrap();
    let gyr = b
        .add_with_tangent("gyr", Gyrator::new(elec, rot, k_t).unwrap(), ())
        .unwrap();
    let rotor = b
        .add_with_tangent(
            "rotor",
            Mass::in_domain(rot, j_rot).unwrap(),
            Motion {
                position_m: 0.0,
                velocity_m_s: 0.0,
            },
        )
        .unwrap();
    let load = b
        .add_with_tangent("load", Damper::in_domain(rot, b_visc).unwrap(), ())
        .unwrap();
    let th_arm = b
        .add_with_tangent("th_arm", HeatCapacity::new(c_arm).unwrap(), t0_k)
        .unwrap();
    let th_load = b
        .add_with_tangent("th_load", HeatCapacity::new(c_load).unwrap(), t0_k)
        .unwrap();
    let g_th = b
        .add_with_tangent("g_th", Conductance::new(2.0).unwrap(), ())
        .unwrap();

    let p = |b: &SystemBuilder, n, name| b.port(n, name).unwrap();
    // Sign check on Gyrator:
    //   outputs[0] = k_t * in[1], outputs[1] = -k_t * in[0].
    //   On `common_flow(l_arm, &[src, r_arm.a, gyr.a])`: `gyr.a` receives `in[0] = -i`,
    //   so `gyr.b` outputs `tau = -k_t * (-i) = +k_t * i` into `rotor`!
    //   And on `common_flow(rotor, &[gyr.b, load.a])`: `gyr.b` receives `in[1] = -omega`,
    //   so `gyr.a` outputs `e_a = k_t * (-omega) = -k_t * omega` back into `l_arm` (back-EMF opposing `V_s`)!
    b.common_flow(
        p(&b, l_arm, "p"),
        &[p(&b, src, "p"), p(&b, r_arm, "a"), p(&b, gyr, "a")],
    )
    .unwrap();
    b.common_flow(p(&b, rotor, "p"), &[p(&b, gyr, "b"), p(&b, load, "a")])
        .unwrap();
    let rb = p(&b, r_arm, "b");
    let lb = p(&b, load, "b");
    hold_zero(&mut b, rb);
    hold_zero(&mut b, lb);
    let ha = p(&b, r_arm, "heat");
    let hl = p(&b, load, "heat");
    let hga = p(&b, g_th, "a");
    let hgb = p(&b, g_th, "b");
    b.common_effort(p(&b, th_arm, "heat"), &[ha, hga]).unwrap();
    b.common_effort(p(&b, th_load, "heat"), &[hl, hgb]).unwrap();

    let mut sys = b.seal().unwrap();
    for hp in [ha, hl, hga, hgb] {
        sys.guess(hp, &[t0_k]);
    }
    let dt = 5.0e-4;
    let mut max_w_err = 0.0_f64;
    let mut max_i_err = 0.0_f64;
    with_cx(10, |cx| {
        for step in 1..=1400 {
            // 0.7 s (~13.7 slow time constants -> exponential tail ~1e-6)
            sys.step(dt, cx).expect("DC motor step");
            let t = step as f64 * dt;
            let im: Motion = *sys.state(l_arm).unwrap();
            let rm: Motion = *sys.state(rotor).unwrap();
            max_w_err = max_w_err.max((rm.velocity_m_s - exact_omega(t)).abs() / omega_inf);
            max_i_err = max_i_err.max((im.velocity_m_s - exact_i(t)).abs() / (v_s / r_ohm));
        }
    });
    assert!(max_w_err <= 1.0e-3, "DC motor omega transient err {max_w_err}");
    assert!(max_i_err <= 1.0e-3, "DC motor current transient err {max_i_err}");
    let im_end: Motion = *sys.state(l_arm).unwrap();
    let rm_end: Motion = *sys.state(rotor).unwrap();
    assert!((rm_end.velocity_m_s - omega_inf).abs() <= 1.0e-4 * omega_inf);
    assert!((im_end.velocity_m_s - i_inf).abs() <= 1.0e-4 * i_inf);
    let t_arm_end: f64 = *sys.state(th_arm).unwrap();
    let t_load_end: f64 = *sys.state(th_load).unwrap();
    assert!(t_arm_end > t0_k && t_load_end > t0_k);
    assert!(sys.ledger().energy_residual_j().abs() <= 1.0e-11);
    assert!(sys.ledger().entropy_generated_j_per_k() > 0.0);

    // -------------------------------------------------------------------------
    // 2b. Native 3-D `fs_mbd::component::RigidBody` rotor driven by real
    //     Nickel-200 `OhmicResistor(R(T))` + `Gyrator(K_t)` via `power_map`:
    //     proves zero-pairing-code electromechanical + card-backed R(T) coupling
    //     and the exact equal-partition spin-up theorem:
    //       E_rot = 0.5 * I_zz * (V_s / K_t)^2 == Q_Joule == 0.5 * W_source.
    // -------------------------------------------------------------------------
    let r_ni = nickel200_resistor(5.0, 2.0e-7, Terminals::Current); // R(293.15 K) = 2.4 Ohm
    // Assert zero warm allocations on OhmicResistor too.
    let ni_in = [2.0, 0.0, 293.15];
    let ni_case = Case {
        state: &(),
        stale: &(),
        dt_s: 1.0e-3,
        inputs: &ni_in,
    };
    with_cx(11, |cx| {
        check_zero_alloc_propose(&r_ni, &ni_case, 2, 10, |f| allocations_of(f), cx)
            .expect("OhmicResistor zero alloc");
    });

    let i_zz = 0.015;
    let props = MassProperties::new(1.5, Vec3::ZERO, Vec3::new(0.01, 0.01, i_zz)).unwrap();
    let rb = RigidBody::new(RigidBodyIntegrator::new(Gravity::ZERO), props).unwrap();
    let rb_init = RigidBodyState::new(
        Pose::new(Vec3::ZERO, UnitQuaternion::IDENTITY).unwrap(),
        Vec3::ZERO,
        Vec3::ZERO,
    )
    .unwrap();

    let v_spin = 12.0;
    let k_spin = 0.6; // no-load speed = 20 rad/s, E_rot = 0.5 * 0.015 * 400 = 3.0 J
    let c_wire = 5.0; // small thermal capacity -> ~0.6 K temperature rise -> real R(T) shift!
    let t_ni0 = 293.15;

    let mut b3 = SystemBuilder::new();
    let src3 = b3
        .add_with_tangent(
            "v_spin",
            Force::in_domain(elec, Waveform::constant(v_spin).unwrap()),
            SourceAccount::default(),
        )
        .unwrap();
    let l3 = b3
        .add_with_tangent(
            "l_spin",
            Mass::in_domain(elec, 5.0e-3).unwrap(),
            Motion {
                position_m: 0.0,
                velocity_m_s: 0.0,
            },
        )
        .unwrap();
    let res3 = b3.add_with_tangent("ni_arm", r_ni, ()).unwrap();
    let gyr3 = b3
        .add_with_tangent("gyr3", Gyrator::new(elec, rot, k_spin).unwrap(), ())
        .unwrap();
    let body = b3.add("rigid_rotor", rb, rb_init).unwrap();
    let th3 = b3
        .add_with_tangent("th_wire", HeatCapacity::new(c_wire).unwrap(), t_ni0)
        .unwrap();

    let p3 = |b: &SystemBuilder, n, name| b.port(n, name).unwrap();
    b3.common_flow(
        p3(&b3, l3, "p"),
        &[p3(&b3, src3, "p"), p3(&b3, res3, "a"), p3(&b3, gyr3, "a")],
    )
    .unwrap();
    let res3_b = p3(&b3, res3, "b");
    let body_f = p3(&b3, body, "force");
    hold_zero(&mut b3, res3_b);
    hold_zero(&mut b3, body_f);
    // Connect 3-axis RigidBody::torque (EffortIn, width 3) to scalar Gyrator.b (FlowIn, width 1)
    // along the body z-axis: f_b = -[0, 0, 1] * omega_body = -omega_z; tau_body = [0, 0, 1]^T * tau_gyr!
    b3.power_map(p3(&b3, body, "torque"), p3(&b3, gyr3, "b"), vec![0.0, 0.0, 1.0])
        .unwrap();
    let h3 = p3(&b3, res3, "heat");
    b3.common_effort(p3(&b3, th3, "heat"), &[h3]).unwrap();

    let mut sys3 = b3.seal().unwrap();
    sys3.guess(h3, &[t_ni0]);
    with_cx(12, |cx| {
        for _ in 0..800 {
            // 0.8 s (~8x mechanical time constant I_zz*R/K_t^2 = 0.1 s)
            sys3.step(1.0e-3, cx).expect("RigidBody DC spin-up step");
        }
    });

    let rb_end: RigidBodyState = *sys3.state(body).unwrap();
    let t_ni_end: f64 = *sys3.state(th3).unwrap();
    let src3_end: SourceAccount = *sys3.state(src3).unwrap();
    let omega_nl = v_spin / k_spin;
    let omega_z = rb_end.angular_momentum_body().z / i_zz;
    let e_rot_expected = 0.5 * i_zz * omega_nl * omega_nl;
    let e_rot_actual = 0.5 * i_zz * omega_z * omega_z;
    let q_joule_ni = sys3.ledger().total_dissipated_j();
    let w_src3 = -src3_end.energy_in_j;

    assert!(
        (omega_z - omega_nl).abs() <= 5.0e-3 * omega_nl,
        "RigidBody no-load speed {omega_z} vs V_s/K_t = {omega_nl}"
    );
    assert!(
        rb_end.angular_momentum_body().x.abs() <= 1.0e-14
            && rb_end.angular_momentum_body().y.abs() <= 1.0e-14,
        "off-axis angular momentum must stay zero"
    );
    assert!(t_ni_end > t_ni0 + 0.5, "Nickel-200 wire must heat up noticeably: {t_ni_end}");
    assert!(
        (e_rot_actual - e_rot_expected).abs() <= 1.0e-2 * e_rot_expected,
        "E_rot {e_rot_actual} vs {e_rot_expected}"
    );
    assert!(
        (q_joule_ni - e_rot_expected).abs() <= 1.0e-2 * e_rot_expected,
        "Equal-partition theorem with nonlinear R(T): Q_Joule={q_joule_ni} vs 0.5*I*w^2={e_rot_expected}"
    );
    assert!(
        (w_src3 - (e_rot_actual + q_joule_ni)).abs() <= 1.0e-3 * e_rot_expected,
        "global spin-up work {w_src3} vs E_rot + Q_Joule {}",
        e_rot_actual + q_joule_ni
    );
    assert!(sys3.ledger().energy_residual_j().abs() <= 1.0e-11);
    assert!(sys3.ledger().entropy_generated_j_per_k() > 0.0);
}

#[test]
fn mosfet_switch_conformance_zero_alloc_and_switched_inductive_converter_losses() {
    // 1. Standalone MosfetSwitch conformance, exact jvp/vjp tangent, zero-alloc, and refusals.
    let gate_curve = GateConductanceCurve::try_new(vec![
        (0.0, 1.0e-5), // 100 kOhm OFF leakage
        (2.5, 1.0e-3), // subthreshold knee
        (5.0, 5.0),    // active transition
        (10.0, 20.0),  // 50 mOhm ON resistance
    ])
    .expect("valid G(Vgs) curve");
    let body_diode = BodyDiode {
        forward_voltage_v: 0.7,
        differential_resistance_ohm: 0.1,
    };
    let bounds = DeviceOperatingBounds {
        maximum_reverse_voltage_v: 60.0,
        maximum_channel_current_a: 100.0,
        maximum_diode_current_a: 100.0,
    };
    let mosfet = MosfetSwitch::new(gate_curve, body_diode, bounds).expect("valid MosfetSwitch");
    assert!(MosfetSwitch::STATE_CHARTER.is_some());

    // Interior operating points away from kinks for full conformance + tangent + zero-alloc checks.
    let op_off = [24.0, 0.0, 300.0, 1.0];
    let op_active = [12.0, 2.0, 310.0, 6.5];
    let op_on = [24.0, 23.8, 320.0, 9.0];
    let op_diode = [-1.5, 0.0, 305.0, 1.0]; // V_sd = 1.5 V > 0.7 V -> body diode conducts!
    with_cx(20, |cx| {
        for (idx, inputs) in [op_off, op_active, op_on, op_diode].iter().enumerate() {
            let case = Case {
                state: &(),
                stale: &(),
                dt_s: 1.0e-5,
                inputs,
            };
            check_component(&mosfet, &case, cx)
                .unwrap_or_else(|e| panic!("MosfetSwitch case {idx} conformance failed: {e:?}"));
            check_port_tangent(&mosfet, &case, 1.0e-5, 1.0e-7, cx)
                .unwrap_or_else(|e| panic!("MosfetSwitch case {idx} tangent failed: {e:?}"));
            check_zero_alloc_propose(&mosfet, &case, 2, 10, |f| allocations_of(f), cx)
                .unwrap_or_else(|e| panic!("MosfetSwitch case {idx} zero-alloc failed: {e:?}"));
        }

        // Operating-envelope & out-of-support refusals (never silently clipped).
        let mut out = [0.0; 3];
        assert!(matches!(
            mosfet.propose(&(), 1.0e-5, &[65.0, 0.0, 300.0, 0.0], &mut (), &mut out, cx),
            Err(SemiconductorError::OperatingLimit {
                limit: "maximum_reverse_voltage_v",
                ..
            })
        ));
        assert!(matches!(
            mosfet.propose(&(), 1.0e-5, &[10.0, 0.0, 300.0, 10.0], &mut (), &mut out, cx),
            Err(SemiconductorError::OperatingLimit {
                limit: "maximum_channel_current_a",
                ..
            })
        ));
        assert!(matches!(
            mosfet.propose(&(), 1.0e-5, &[-15.0, 0.0, 300.0, 0.0], &mut (), &mut out, cx),
            Err(SemiconductorError::OperatingLimit {
                limit: "maximum_diode_current_a",
                ..
            })
        ));
        assert!(matches!(
            mosfet.propose(&(), 1.0e-5, &[10.0, 0.0, 300.0, 12.0], &mut (), &mut out, cx),
            Err(SemiconductorError::GateLaw(_))
        ));
    });

    // 2. Switched inductive half-bridge with finite-slope PWM gate drive:
    //    V_bus = 24 V -> high-side MosfetSwitch (ramped V_gs) -> V_sw (C_sw = 2e-6 F)
    //    V_sw -> low-side MosfetSwitch (V_gs = 0 V, freewheeling body diode to 0 V)
    //    V_sw -> Inductor L = 2e-3 H + Load Admittance (R_load = 12 Ohm)
    //    Separate thermal bodies `die_hi`, `die_lo`, `load_th` track every loss channel.
    let elec = PortKind::ElectricalVoltageCurrent;
    let v_bus = 24.0;
    // Ramped PWM pulse: ON ramp 0..20 us, ON hold 20..220 us, OFF ramp 220..240 us, OFF 240..700 us.
    let vgs_wave = Waveform::table(vec![
        (0.0, 0.0),
        (2.0e-5, 10.0),
        (2.2e-4, 10.0),
        (2.4e-4, 0.0),
        (7.0e-4, 0.0),
    ])
    .expect("valid PWM gate ramp");

    let c_die = 0.05;
    let c_load = 1.0;
    let t0_k = 300.0;

    let mut b = SystemBuilder::new();
    let bus = b
        .add_with_tangent(
            "bus",
            Force::in_domain(elec, Waveform::constant(v_bus).unwrap()),
            SourceAccount::default(),
        )
        .unwrap();
    let c_sw = b
        .add_with_tangent("c_sw", Storage::in_domain(elec, 2.0e-6).unwrap(), 0.0_f64)
        .unwrap();
    let hi = b.add_with_tangent("hi", mosfet.clone(), ()).unwrap();
    let lo = b.add_with_tangent("lo", mosfet, ()).unwrap();
    let ind = b
        .add_with_tangent(
            "ind",
            Mass::in_domain(elec, 2.0e-3).unwrap(),
            Motion {
                position_m: 0.0,
                velocity_m_s: 0.0,
            },
        )
        .unwrap();
    let r_load = b
        .add_with_tangent(
            "r_load",
            Admittance::in_domain(elec, 1.0 / 12.0).unwrap(),
            (),
        )
        .unwrap();
    let gate_drv = b
        .add_with_tangent(
            "gate_drv",
            SignalSource::new(vec![vgs_wave]).unwrap(),
            SignalClock::default(),
        )
        .unwrap();
    let die_hi = b
        .add_with_tangent("die_hi", HeatCapacity::new(c_die).unwrap(), t0_k)
        .unwrap();
    let die_lo = b
        .add_with_tangent("die_lo", HeatCapacity::new(c_die).unwrap(), t0_k)
        .unwrap();
    let load_th = b
        .add_with_tangent("load_th", HeatCapacity::new(c_load).unwrap(), t0_k)
        .unwrap();

    let p = |b: &SystemBuilder, n, name| b.port(n, name).unwrap();
    b.common_effort(p(&b, bus, "p"), &[p(&b, hi, "drain")]).unwrap();
    b.common_effort(
        p(&b, c_sw, "p"),
        &[
            p(&b, hi, "source"),
            p(&b, lo, "drain"),
            p(&b, ind, "p"),
            p(&b, r_load, "a"),
        ],
    )
    .unwrap();
    let lo_s = p(&b, lo, "source");
    let lo_vgs = p(&b, lo, "vgs");
    let rl_b = p(&b, r_load, "b");
    hold_zero(&mut b, lo_s);
    hold_zero(&mut b, lo_vgs);
    hold_zero(&mut b, rl_b);
    b.signal(p(&b, gate_drv, "output"), p(&b, hi, "vgs")).unwrap();

    let h_hi = p(&b, hi, "heat");
    let h_lo = p(&b, lo, "heat");
    let h_rl = p(&b, r_load, "heat");
    b.common_effort(p(&b, die_hi, "heat"), &[h_hi]).unwrap();
    b.common_effort(p(&b, die_lo, "heat"), &[h_lo]).unwrap();
    b.common_effort(p(&b, load_th, "heat"), &[h_rl]).unwrap();

    let mut sys = b.seal().unwrap();
    for hp in [h_hi, h_lo, h_rl] {
        sys.guess(hp, &[t0_k]);
    }
    sys.set_config(SolveConfig {
        absolute_tolerance: 1.0e-12,
        ..SolveConfig::default()
    });

    let dt = 2.0e-6; // 2 us resolves 20 us gate ramps & diode freewheeling
    let mut peak_i_l = 0.0_f64;
    let mut min_v_sw = f64::INFINITY;
    with_cx(21, |cx| {
        for _ in 0..350 {
            // 700 us full pulse + freewheel decay
            sys.step(dt, cx).expect("PWM converter step");
            let im: Motion = *sys.state(ind).unwrap();
            let q_sw: f64 = *sys.state(c_sw).unwrap();
            peak_i_l = peak_i_l.max(im.velocity_m_s);
            min_v_sw = min_v_sw.min(q_sw / 2.0e-6);
        }
    });

    let t_hi_end: f64 = *sys.state(die_hi).unwrap();
    let t_lo_end: f64 = *sys.state(die_lo).unwrap();
    let t_rl_end: f64 = *sys.state(load_th).unwrap();
    let bus_end: SourceAccount = *sys.state(bus).unwrap();
    let im_end: Motion = *sys.state(ind).unwrap();
    let q_sw_end: f64 = *sys.state(c_sw).unwrap();

    // 1. Inductor charged during ON pulse (~24 V * 220 us / 2 mH ~= 2.6 A).
    assert!(peak_i_l > 2.0, "inductor must charge during ON pulse: peak {peak_i_l}");
    // 2. Upon high-side turn-off, V_sw swung below -V_f = -0.7 V and low-side body diode clamped it!
    assert!(
        min_v_sw < -0.7 && min_v_sw > -2.0,
        "low-side body diode must clamp freewheeling switch node: min_v_sw = {min_v_sw}"
    );
    // 3. All three loss channels deposited strictly positive heat into their respective thermal bodies:
    let q_hi = c_die * (t_hi_end - t0_k);
    let q_lo = c_die * (t_lo_end - t0_k);
    let q_load = c_load * (t_rl_end - t0_k);
    assert!(q_hi > 1.0e-4, "high-side switching+conduction loss must heat die_hi: {q_hi} J");
    assert!(q_lo > 1.0e-3, "low-side body-diode freewheeling must heat die_lo: {q_lo} J");
    assert!(q_load > 1.0e-3, "load resistor must dissipate heat: {q_load} J");

    // 4. Exact first-law closure across bus source, inductor, switch-node cap, and all 3 thermal bodies.
    let e_stored = 0.5 * 2.0e-3 * im_end.velocity_m_s * im_end.velocity_m_s
        + 0.5 * q_sw_end * q_sw_end / 2.0e-6;
    let w_bus = -bus_end.energy_in_j;
    assert!(
        (w_bus - (e_stored + q_hi + q_lo + q_load)).abs() <= 1.0e-10,
        "converter first-law defect: W_bus={w_bus}, E_stored={e_stored}, Q_tot={}",
        q_hi + q_lo + q_load
    );
    assert!(sys.ledger().energy_residual_j().abs() <= 1.0e-12);
    assert!(sys.ledger().entropy_generated_j_per_k() > 0.0);
}

#[test]
fn material_circuit_nonlinear_storage_and_r_of_t_card_composition() {
    // Nonlinear capacitor Q(V) (decreasing differential capacitance with voltage,
    // like an X7R ceramic capacitor) discharging through a real Nickel-200
    // card-backed `OhmicResistor(R(T))` into a `HeatCapacity`!
    let curve = CapacitorChargeCurve::try_new(vec![
        (-0.02, -30.0),
        (-0.01, -10.0),
        (0.0, 0.0),
        (0.01, 10.0), // 1 mF incremental below 10 V
        (0.02, 30.0), // 0.5 mF incremental above 10 V
    ])
    .expect("valid nonlinear Q(V) curve");
    let q0 = 0.02; // starts at 30 V
    let u_cap_init = curve.stored_energy_j(q0).expect("initial stored energy");
    let nl_cap = NonlinearCapacitor::new(curve);
    let r_ni = nickel200_resistor(5.0, 2.0e-7, Terminals::Voltage); // R(293.15 K) = 2.4 Ohm
    let c_th = 0.5; // small thermal capacity -> ~0.5 K heating during discharge
    let t0_k = 293.15;

    let mut b = SystemBuilder::new();
    let cap = b.add_with_tangent("nl_cap", nl_cap, q0).unwrap();
    let res = b.add_with_tangent("ni_res", r_ni, ()).unwrap();
    let sink = b
        .add_with_tangent("sink", HeatCapacity::new(c_th).unwrap(), t0_k)
        .unwrap();

    let p = |b: &SystemBuilder, n, name| b.port(n, name).unwrap();
    b.common_effort(p(&b, cap, "p"), &[p(&b, res, "a")]).unwrap();
    let rb = p(&b, res, "b");
    hold_zero(&mut b, rb);
    let h = p(&b, res, "heat");
    b.common_effort(p(&b, sink, "heat"), &[h]).unwrap();

    let mut sys = b.seal().unwrap();
    sys.guess(h, &[t0_k]);
    with_cx(30, |cx| {
        for _ in 0..400 {
            // 0.04 s (~16 time constants -> full discharge)
            sys.step(1.0e-4, cx).expect("nonlinear RC material-card step");
        }
    });

    let q_end: f64 = *sys.state(cap).unwrap();
    let t_end: f64 = *sys.state(sink).unwrap();
    let q_diss = sys.ledger().total_dissipated_j();
    assert!(q_end.abs() <= 1.0e-6, "nonlinear capacitor must discharge: q_end={q_end}");
    assert!(
        (q_diss - u_cap_init).abs() <= 1.0e-6 * u_cap_init,
        "total Joule heat {q_diss} must match exact nonlinear initial energy {u_cap_init}"
    );
    assert!(
        (c_th * (t_end - t0_k) - q_diss).abs() <= 1.0e-11,
        "thermal rise {} vs dissipated {q_diss}",
        c_th * (t_end - t0_k)
    );
    assert!(sys.ledger().energy_residual_j().abs() <= 1.0e-12);
    assert!(sys.ledger().entropy_generated_j_per_k() > 0.0);
}
