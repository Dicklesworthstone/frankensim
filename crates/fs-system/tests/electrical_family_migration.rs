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
use fs_material::piezoelectric::component::{PiezoState, PiezoTransducer};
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

/// Measure dominant oscillation frequency [Hz] from positive-going zero crossings
/// of a discrete waveform sampled at constant `dt_s`.
fn measure_zero_crossing_freq_hz(samples: &[f64], dt_s: f64) -> f64 {
    let mut crossings = Vec::new();
    for i in 1..samples.len() {
        let a = samples[i - 1];
        let b = samples[i];
        if a <= 0.0 && b > 0.0 {
            let frac = -a / (b - a);
            crossings.push(((i - 1) as f64 + frac) * dt_s);
        }
    }
    assert!(
        crossings.len() >= 3,
        "expected >= 3 rising crossings, got {}",
        crossings.len()
    );
    let periods = (crossings.len() - 1) as f64;
    periods / (crossings.last().unwrap() - crossings[0])
}

/// Bead `.9.6`: Two-domain reciprocal `PiezoTransducer` conformance, zero-alloc
/// warm stepping, IEEE Std 176 series/parallel resonance & antiresonance, exact
/// coupling factor `k_33^2 = 1 - (f_s / f_p)^2`, and resistive shunt energy
/// harvesting closure.
#[test]
fn piezo_transducer_conformance_and_ieee176_resonance_antiresonance() {
    use fs_ports::component::conformance::check_exact_linear;

    // PZT-5H-class longitudinal parameters with exact k_33^2 = 0.50:
    // s33^E = 2.0e-11 [1/Pa], eps33^T = 3.0e-8 [F/m],
    // d33 = sqrt(0.50 * s33^E * eps33^T) = sqrt(3.0e-19) [m/V].
    let s_e: f64 = 2.0e-11;
    let eps_t: f64 = 3.0e-8;
    let k33_sq_expected: f64 = 0.50;
    let d33 = (k33_sq_expected * s_e * eps_t).sqrt();
    let area = 1.0e-4; // 1 cm^2
    let length = 1.0e-2; // 1 cm

    // Refuses unstable coupling k_33^2 >= 1.
    let d_unstable = (1.01 * s_e * eps_t).sqrt();
    assert!(PiezoTransducer::from_constants(s_e, d_unstable, eps_t, area, length).is_err());

    let piezo = PiezoTransducer::from_constants(s_e, d33, eps_t, area, length).unwrap();
    assert!((piezo.coupling_factor_sq() - k33_sq_expected).abs() <= 1.0e-14);

    // 1. Full Component v1 conformance + PortTangent + ExactLinear + 0 warm allocs.
    let state0 = PiezoState::new(1.2e-6, 4.5e-7).unwrap();
    let state1 = PiezoState::new(-0.8e-6, 1.1e-6).unwrap();
    let dt_c = 1.0e-5;
    let inputs0 = [0.025, -0.015];
    let inputs1 = [-0.04, 0.03];
    with_cx(30, |cx| {
        let case0 = Case {
            state: &state0,
            stale: &state1,
            dt_s: dt_c,
            inputs: &inputs0,
        };
        let case1 = Case {
            state: &state1,
            stale: &state0,
            dt_s: dt_c,
            inputs: &inputs1,
        };
        check_component(&piezo, &case0, cx).expect("PiezoTransducer check_component");
        check_port_tangent(&piezo, &case0, 1.0e-6, 1.0e-5, cx)
            .expect("PiezoTransducer check_port_tangent");
        check_exact_linear(&piezo, &case0, &case1, cx)
            .expect("PiezoTransducer check_exact_linear");
        check_zero_alloc_propose(&piezo, &case0, 2, 10, |f| allocations_of(f), cx)
            .expect("PiezoTransducer zero-alloc propose");
    });

    // Snapshot codec & identity_words round-trip.
    let mut words = Vec::new();
    assert!(piezo.encode_state(&state0, &mut words));
    assert_eq!(piezo.decode_state(&words), Some(state0));
    let mut id_words = Vec::new();
    piezo.identity_words(&mut id_words);
    assert!(!id_words.is_empty());

    // 2. IEEE Std 176 open-circuit (f_p) vs short-circuit (f_s) resonance on a
    //    coupled proof mass m = 0.05 kg:
    //    k_E = 5e8 N/m -> f_s = (1/2pi) sqrt(k_E / m) = 15,915.494 Hz
    //    k_D = 1e9 N/m -> f_p = (1/2pi) sqrt(k_D / m) = 22,507.908 Hz
    let mass_kg = 0.05;
    let f_s_exact = (piezo.short_circuit_stiffness_n_per_m() / mass_kg).sqrt() / core::f64::consts::TAU;
    let f_p_exact = (piezo.open_circuit_stiffness_n_per_m() / mass_kg).sqrt() / core::f64::consts::TAU;

    // (a) Open-circuit (i = 0 held on electrical port).
    let run_resonance = |short_circuit: bool| -> (f64, f64) {
        let mut b = SystemBuilder::new();
        let m = b
            .add_with_tangent(
                "mass",
                Mass::new(mass_kg).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: 0.01,
                },
            )
            .unwrap();
        let pz = b
            .add_with_tangent("piezo", piezo.clone(), PiezoState::relaxed())
            .unwrap();
        let p = |b: &SystemBuilder, n, name| b.port(n, name).unwrap();
        b.common_flow(p(&b, m, "p"), &[p(&b, pz, "mechanical")])
            .unwrap();
        let mut heat_guess = None;
        if short_circuit {
            // Low-impedance 100 Ohm shunt (G = 0.01 S; R << X_C = 1/(omega_s*C_S) ≈ 66.7 kOhm,
            // R/X_C = 1.5e-3 -> <3e-6 frequency shift) enforces short-circuit f_s cleanly.
            let g_short = b
                .add_with_tangent(
                    "short",
                    Admittance::in_domain(PortKind::ElectricalVoltageCurrent, 0.01).unwrap(),
                    (),
                )
                .unwrap();
            let gnd = b
                .add_with_tangent(
                    "gnd",
                    Force::in_domain(
                        PortKind::ElectricalVoltageCurrent,
                        Waveform::constant(0.0).unwrap(),
                    ),
                    SourceAccount::default(),
                )
                .unwrap();
            let sink = b
                .add_with_tangent("sink", HeatCapacity::new(100.0).unwrap(), 300.0)
                .unwrap();
            b.bond(p(&b, pz, "electrical"), p(&b, g_short, "a"))
                .unwrap();
            b.bond(p(&b, gnd, "p"), p(&b, g_short, "b")).unwrap();
            let h = p(&b, g_short, "heat");
            b.common_effort(p(&b, sink, "heat"), &[h]).unwrap();
            heat_guess = Some(h);
        } else {
            let pe = p(&b, pz, "electrical");
            hold_zero(&mut b, pe);
        }
        let mut sys = b.seal().unwrap();
        if let Some(h) = heat_guess {
            sys.guess(h, &[300.0]);
        }
        let dt = 2.0e-7; // ~314 steps/period at f_s, ~222 steps/period at f_p
        let mut xs = Vec::with_capacity(2000);
        with_cx(30, |cx| {
            for _ in 0..2000 {
                sys.step(dt, cx).expect("piezo resonance step");
                let st: Motion = *sys.state(m).unwrap();
                xs.push(st.position_m);
            }
        });
        let freq = measure_zero_crossing_freq_hz(&xs, dt);
        (freq, sys.ledger().energy_residual_j())
    };

    let (f_p_meas, res_open) = run_resonance(false);
    let (f_s_meas, res_short) = run_resonance(true);

    let err_p = (f_p_meas - f_p_exact).abs() / f_p_exact;
    let err_s = (f_s_meas - f_s_exact).abs() / f_s_exact;
    assert!(
        err_p <= 1.0e-3,
        "open-circuit f_p={f_p_meas:.3} Hz vs exact {f_p_exact:.3} Hz (rel={err_p:.4e})"
    );
    assert!(
        err_s <= 1.0e-3,
        "short-circuit f_s={f_s_meas:.3} Hz vs exact {f_s_exact:.3} Hz (rel={err_s:.4e})"
    );
    assert!(res_open.abs() <= 1.0e-12, "open-circuit residual={res_open}");
    assert!(res_short.abs() <= 1.0e-12, "short-circuit residual={res_short}");

    // Emergent IEEE Std 176 electromechanical coupling factor recovery:
    let k33_sq_meas = 1.0 - (f_s_meas / f_p_meas).powi(2);
    assert!(
        (k33_sq_meas - k33_sq_expected).abs() <= 2.0e-3,
        "emergent k_33^2={k33_sq_meas:.6} vs expected {k33_sq_expected:.6}"
    );

    // 2b. Temporal convergence order against closed-form open-circuit response
    //     x(t) = (v0 / omega_p) * sin(omega_p * t), verifying 2nd-order midpoint accuracy.
    let omega_p = core::f64::consts::TAU * f_p_exact;
    let eval_oc_err = |n_steps: usize| -> f64 {
        let t_final = 2.0e-5;
        let dt = t_final / n_steps as f64;
        let v_init = 0.01;
        let mut b = SystemBuilder::new();
        let m = b
            .add_with_tangent(
                "mass",
                Mass::new(mass_kg).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: v_init,
                },
            )
            .unwrap();
        let pz = b
            .add_with_tangent("piezo", piezo.clone(), PiezoState::relaxed())
            .unwrap();
        let p = |b: &SystemBuilder, n, name| b.port(n, name).unwrap();
        b.common_flow(p(&b, m, "p"), &[p(&b, pz, "mechanical")])
            .unwrap();
        let pe = p(&b, pz, "electrical");
        hold_zero(&mut b, pe);
        let mut sys = b.seal().unwrap();
        with_cx(30, |cx| {
            for _ in 0..n_steps {
                sys.step(dt, cx).expect("piezo order step");
            }
        });
        let st: Motion = *sys.state(m).unwrap();
        let x_exact = (v_init / omega_p) * (omega_p * t_final).sin();
        (st.position_m - x_exact).abs()
    };
    let e_coarse = eval_oc_err(40);
    let e_fine = eval_oc_err(80);
    let observed_order = (e_coarse / e_fine).log2();
    assert!(
        (observed_order - 2.0).abs() <= 0.1,
        "PiezoTransducer midpoint order={observed_order:.6} (e_coarse={e_coarse:.3e}, e_fine={e_fine:.3e})"
    );
    eprintln!("PiezoTransducer measured temporal order = {observed_order:.6}");

    // 3. Resistive shunt energy harvesting: optimal load R = 1 / (omega_0 * C_S)
    //    converts mechanical kinetic energy cleanly into thermal Joule heat.
    let omega_0 = core::f64::consts::TAU * (f_s_exact * f_p_exact).sqrt();
    let g_opt = omega_0 * piezo.clamped_capacitance_f();
    let v0 = 0.05;
    let e_init = 0.5 * mass_kg * v0 * v0;
    let mut b = SystemBuilder::new();
    let m = b
        .add_with_tangent(
            "mass",
            Mass::new(mass_kg).unwrap(),
            Motion {
                position_m: 0.0,
                velocity_m_s: v0,
            },
        )
        .unwrap();
    let pz = b
        .add_with_tangent("piezo", piezo.clone(), PiezoState::relaxed())
        .unwrap();
    let load = b
        .add_with_tangent(
            "shunt_load",
            Admittance::in_domain(PortKind::ElectricalVoltageCurrent, g_opt).unwrap(),
            (),
        )
        .unwrap();
    let gnd = b
        .add_with_tangent(
            "gnd",
            Force::in_domain(
                PortKind::ElectricalVoltageCurrent,
                Waveform::constant(0.0).unwrap(),
            ),
            SourceAccount::default(),
        )
        .unwrap();
    let sink = b
        .add_with_tangent("sink", HeatCapacity::new(10.0).unwrap(), 300.0)
        .unwrap();
    let p = |b: &SystemBuilder, n, name| b.port(n, name).unwrap();
    b.common_flow(p(&b, m, "p"), &[p(&b, pz, "mechanical")])
        .unwrap();
    b.bond(p(&b, pz, "electrical"), p(&b, load, "a")).unwrap();
    b.bond(p(&b, gnd, "p"), p(&b, load, "b")).unwrap();
    let h = p(&b, load, "heat");
    b.common_effort(p(&b, sink, "heat"), &[h]).unwrap();

    let mut sys = b.seal().unwrap();
    sys.guess(h, &[300.0]);
    with_cx(30, |cx| {
        for _ in 0..4000 {
            sys.step(5.0e-7, cx).expect("shunt harvesting step");
        }
    });
    let q_harvested = sys.ledger().total_dissipated_j();
    assert!(
        q_harvested > 0.90 * e_init,
        "shunt resistor must harvest >90% of initial mechanical energy: {q_harvested} vs {e_init}"
    );
    assert!(sys.ledger().energy_residual_j().abs() <= 1.0e-12);
    assert!(sys.ledger().entropy_generated_j_per_k() > 0.0);
}

/// Bead `.9.6`: Pure kernel composition of a 3-domain moving-coil loudspeaker
/// (`fs-couple::speaker` migration) in both sealed and vented Helmholtz
/// bass-reflex enclosures, verifying closed-form Thiele-Small resonance `f_c`,
/// twin bass-reflex peaks `f_L * f_H == f_s * f_b`, Helmholtz cone-notch
/// electrical impedance minimum at `f_b`, and exact 3-domain energy/entropy closure.
#[test]
fn helmholtz_speaker_box_sealed_and_vented_thiele_small_oracles() {
    // Standard 6.5-inch woofer Thiele-Small parameters (exact SI):
    let r_e = 6.0; // Voice coil DC resistance [Ohm]
    let l_e = 5.0e-4; // Voice coil inductance [H]
    let bl = 8.0; // Motor force factor [T*m = N/A]
    let m_ms = 0.015; // Moving mass [kg]
    let f_s: f64 = 40.0; // Free-air resonance [Hz]
    let omega_s = core::f64::consts::TAU * f_s;
    let k_ms = m_ms * omega_s * omega_s; // Suspension stiffness [N/m]
    let r_ms = 0.6; // Mechanical suspension damping [N*s/m]
    let s_d = 0.014; // Effective radiating cone area [m^2]

    // Box compliance chosen so compliance ratio alpha = V_as / V_b = S_d^2 / (k_ms * C_ab) = 1.25:
    let alpha = 1.25;
    let c_ab = (s_d * s_d) / (alpha * k_ms); // Acoustic box compliance [m^3/Pa]
    // Vent acoustic inertance tuned to f_b = f_s = 40.0 Hz:
    let f_b: f64 = 40.0;
    let omega_b = core::f64::consts::TAU * f_b;
    let m_ap = 1.0 / (omega_b * omega_b * c_ab); // Acoustic port mass [kg/m^4]
    let r_ap = 0.03 * omega_b * m_ap; // Low-loss Helmholtz port (Q_p ≈ 33)

    // 1. Sealed-box oracle (vent blocked): exact resonance f_c = f_s * sqrt(1 + alpha) = 60.0 Hz.
    let f_c_exact = f_s * (1.0 + alpha).sqrt();
    {
        let mut b = SystemBuilder::new();
        let cone = b
            .add_with_tangent(
                "cone",
                Mass::new(m_ms).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: 0.1,
                },
            )
            .unwrap();
        let susp = b
            .add_with_tangent("susp", Spring::new(k_ms, 0.0).unwrap(), 0.0)
            .unwrap();
        let box_c = b
            .add_with_tangent(
                "box_compliance",
                Spring::in_domain(PortKind::FluidPressureFlux, 1.0 / c_ab, 0.0).unwrap(),
                0.0,
            )
            .unwrap();
        let p = |b: &SystemBuilder, n, name| b.port(n, name).unwrap();
        b.common_flow_ratios(
            p(&b, cone, "p"),
            &[(p(&b, susp, "a"), 1.0), (p(&b, box_c, "a"), s_d)],
        )
        .unwrap();
        let sb = p(&b, susp, "b");
        let bb = p(&b, box_c, "b");
        hold_zero(&mut b, sb);
        hold_zero(&mut b, bb);

        let mut sys = b.seal().unwrap();
        let dt = 2.0e-4; // 5 kHz (~83 steps/period at 60 Hz)
        let mut xs = Vec::with_capacity(600);
        with_cx(30, |cx| {
            for _ in 0..600 {
                sys.step(dt, cx).expect("sealed speaker box step");
                let st: Motion = *sys.state(cone).unwrap();
                xs.push(st.position_m);
            }
        });
        let f_c_meas = measure_zero_crossing_freq_hz(&xs, dt);
        let rel = (f_c_meas - f_c_exact).abs() / f_c_exact;
        assert!(
            rel <= 2.0e-3,
            "sealed-box f_c={f_c_meas:.3} Hz vs exact {f_c_exact:.3} Hz (rel={rel:.4e})"
        );
        assert!(sys.ledger().energy_residual_j().abs() <= 1.0e-12);
    }

    // 2. Vented Helmholtz bass-reflex 3-domain oracle (Electrical + Mechanical + Acoustic):
    //    Exact closed-form complex electrical input impedance at angular frequency w:
    //      Z_ab(jw) = 1 / (j w C_ab)
    //      Z_ap(jw) = R_ap + j w M_ap
    //      Z_box_loaded(jw) = (Z_ab * Z_ap) / (Z_ab + Z_ap)
    //      Z_m_tot(jw) = R_ms + j (w M_ms - k_ms / w) + S_d^2 * Z_box_loaded(jw)
    //      Z_e_in(jw) = R_e + j w L_e + Bl^2 / Z_m_tot(jw)
    let z_analytic_mag = |freq_hz: f64| -> f64 {
        let w = core::f64::consts::TAU * freq_hz;
        let c_add = |a: (f64, f64), b: (f64, f64)| (a.0 + b.0, a.1 + b.1);
        let c_mul = |a: (f64, f64), b: (f64, f64)| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
        let c_div = |a: (f64, f64), b: (f64, f64)| {
            let d = b.0 * b.0 + b.1 * b.1;
            ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
        };
        let z_ab = (0.0, -1.0 / (w * c_ab));
        let z_ap = (r_ap, w * m_ap);
        let z_box = c_div(c_mul(z_ab, z_ap), c_add(z_ab, z_ap));
        let z_m = c_add(
            (r_ms, w * m_ms - k_ms / w),
            (s_d * s_d * z_box.0, s_d * s_d * z_box.1),
        );
        let z_motional = c_div((bl * bl, 0.0), z_m);
        let z_tot = c_add((r_e, w * l_e), z_motional);
        z_tot.0.hypot(z_tot.1)
    };

    // Exact undamped twin-peak frequencies from quartic:
    //   w^4 - (w_s^2 (1 + alpha) + w_b^2) w^2 + w_s^2 w_b^2 = 0
    let b_quad = omega_s * omega_s * (1.0 + alpha) + omega_b * omega_b;
    let c_quad = omega_s * omega_s * omega_b * omega_b;
    let disc = (b_quad * b_quad - 4.0 * c_quad).sqrt();
    let f_l = (0.5 * (b_quad - disc)).sqrt() / core::f64::consts::TAU;
    let f_h = (0.5 * (b_quad + disc)).sqrt() / core::f64::consts::TAU;
    assert!(
        (f_l * f_h - f_s * f_b).abs() <= 1.0e-10,
        "Thiele-Small geometric mean identity f_L * f_H == f_s * f_b"
    );

    // Measure live steady-state |Z(f)| from the sealed 3-domain fs-system graph!
    let measure_impedance_mag = |freq_hz: f64| -> (f64, f64, f64) {
        let v_amp = 4.0;
        let rest = Motion {
            position_m: 0.0,
            velocity_m_s: 0.0,
        };
        let mut b = SystemBuilder::new();
        let coil_l = b
            .add_with_tangent(
                "coil_l",
                Mass::in_domain(PortKind::ElectricalVoltageCurrent, l_e).unwrap(),
                rest,
            )
            .unwrap();
        let coil_r = b
            .add_with_tangent(
                "coil_r",
                Damper::in_domain(PortKind::ElectricalVoltageCurrent, r_e).unwrap(),
                (),
            )
            .unwrap();
        let drive = b
            .add_with_tangent(
                "v_drive",
                Force::in_domain(
                    PortKind::ElectricalVoltageCurrent,
                    Waveform::sine(v_amp, freq_hz, 0.0, 0.0).unwrap(),
                ),
                SourceAccount::default(),
            )
            .unwrap();
        let motor = b
            .add_with_tangent(
                "motor_bl",
                Gyrator::new(
                    PortKind::ElectricalVoltageCurrent,
                    PortKind::MechanicalForceVelocity,
                    bl,
                )
                .unwrap(),
                (),
            )
            .unwrap();
        let cone = b
            .add_with_tangent("cone", Mass::new(m_ms).unwrap(), rest)
            .unwrap();
        let susp = b
            .add_with_tangent("susp", Spring::new(k_ms, 0.0).unwrap(), 0.0)
            .unwrap();
        let damp_m = b
            .add_with_tangent("damp_m", Damper::new(r_ms).unwrap(), ())
            .unwrap();
        let box_c = b
            .add_with_tangent(
                "box_c",
                Spring::in_domain(PortKind::FluidPressureFlux, 1.0 / c_ab, 0.0).unwrap(),
                0.0,
            )
            .unwrap();
        let vent_m = b
            .add_with_tangent(
                "vent_m",
                Mass::in_domain(PortKind::FluidPressureFlux, m_ap).unwrap(),
                rest,
            )
            .unwrap();
        let vent_r = b
            .add_with_tangent(
                "vent_r",
                Damper::in_domain(PortKind::FluidPressureFlux, r_ap).unwrap(),
                (),
            )
            .unwrap();
        let sink = b
            .add_with_tangent("sink", HeatCapacity::new(50.0).unwrap(), 300.0)
            .unwrap();

        let p = |b: &SystemBuilder, n, name| b.port(n, name).unwrap();
        // Electrical loop: L_e + R_e + V_drive + Gyrator.a
        b.common_flow(
            p(&b, coil_l, "p"),
            &[p(&b, coil_r, "a"), p(&b, drive, "p"), p(&b, motor, "a")],
        )
        .unwrap();
        // Mechanical cone loop: M_ms + K_ms + R_ms + Gyrator.b + Box.a (area ratio S_d)
        b.common_flow_ratios(
            p(&b, cone, "p"),
            &[
                (p(&b, susp, "a"), 1.0),
                (p(&b, damp_m, "a"), 1.0),
                (p(&b, motor, "b"), 1.0),
                (p(&b, box_c, "a"), s_d),
            ],
        )
        .unwrap();
        // Acoustic Helmholtz vent loop: M_ap + R_ap + Box.b
        b.common_flow(
            p(&b, vent_m, "p"),
            &[p(&b, vent_r, "a"), p(&b, box_c, "b")],
        )
        .unwrap();
        // Ground free ends of two-port elements
        for port in [
            p(&b, coil_r, "b"),
            p(&b, susp, "b"),
            p(&b, damp_m, "b"),
            p(&b, vent_r, "b"),
        ] {
            hold_zero(&mut b, port);
        }
        // Route all 3 dissipative heat ports (electrical, mechanical, acoustic) to one sink
        let hr_e = p(&b, coil_r, "heat");
        let hr_m = p(&b, damp_m, "heat");
        let hr_a = p(&b, vent_r, "heat");
        b.common_effort(p(&b, sink, "heat"), &[hr_e, hr_m, hr_a])
            .unwrap();

        let mut sys = b.seal().unwrap();
        for h in [hr_e, hr_m, hr_a] {
            sys.guess(h, &[300.0]);
        }

        // Run 40 cycles to settle transient, then measure RMS current over 8 full cycles.
        let period = 1.0 / freq_hz;
        let steps_per_cycle = 48usize;
        let dt = period / steps_per_cycle as f64;
        let settle_steps = 40 * steps_per_cycle;
        let meas_steps = 8 * steps_per_cycle;
        let mut i_sq_sum = 0.0;
        with_cx(30, |cx| {
            for step in 0..(settle_steps + meas_steps) {
                sys.step(dt, cx).expect("vented Helmholtz speaker step");
                if step >= settle_steps {
                    let st: Motion = *sys.state(coil_l).unwrap();
                    i_sq_sum += st.velocity_m_s * st.velocity_m_s;
                }
            }
        });
        let i_rms = (i_sq_sum / meas_steps as f64).sqrt();
        let v_rms = v_amp / core::f64::consts::SQRT_2;
        (
            v_rms / i_rms,
            sys.ledger().energy_residual_j(),
            sys.ledger().entropy_generated_j_per_k(),
        )
    };

    let (z_l_meas, res_l, s_l) = measure_impedance_mag(f_l);
    let (z_b_meas, res_b, s_b) = measure_impedance_mag(f_b);
    let (z_h_meas, res_h, s_h) = measure_impedance_mag(f_h);

    let z_l_exact = z_analytic_mag(f_l);
    let z_b_exact = z_analytic_mag(f_b);
    let z_h_exact = z_analytic_mag(f_h);

    for (label, meas, exact, res, ent) in [
        ("f_L lower peak", z_l_meas, z_l_exact, res_l, s_l),
        ("f_b Helmholtz notch", z_b_meas, z_b_exact, res_b, s_b),
        ("f_H upper peak", z_h_meas, z_h_exact, res_h, s_h),
    ] {
        let rel = (meas - exact).abs() / exact;
        assert!(
            rel <= 1.5e-2,
            "{label}: measured |Z|={meas:.3} Ohm vs analytic {exact:.3} Ohm (rel={rel:.4e})"
        );
        assert!(res.abs() <= 1.0e-11, "{label}: energy residual={res}");
        assert!(ent > 0.0, "{label}: expected positive entropy generation");
    }
    // Signature twin-peak Helmholtz bass-reflex profile: Z(f_b) << Z(f_L), Z(f_H)!
    assert!(
        z_l_meas > 3.0 * z_b_meas && z_h_meas > 3.0 * z_b_meas,
        "expected twin peaks above Helmholtz notch: Z(f_L)={z_l_meas:.2}, Z(f_b)={z_b_meas:.2}, Z(f_H)={z_h_meas:.2}"
    );
}
