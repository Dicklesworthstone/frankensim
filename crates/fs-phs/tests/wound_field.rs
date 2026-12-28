//! The wound-field generator (FE B-W2-GEN.1). Its datasheet is made up.

// Exact outcomes are compared exactly.
#![allow(clippy::float_cmp)]

use std::f64::consts::PI;

use fs_math::c64::C64;
use fs_phs::circuit::synchronous::{SynchronousMotor, SynchronousMotorParameters};
use fs_phs::rms::{RmsError, alpha_beta_from_rms};
use fs_phs::wound_field::{
    Excitation, SustainedCurrent, WoundFieldCard, WoundFieldMachine, WoundFieldState,
};

const W: f64 = 2.0 * PI * 60.0;

fn card() -> WoundFieldCard {
    WoundFieldCard {
        rated_va: 100e3,
        rated_line_v: 480.0,
        angular_frequency_rad_s: W,
        pole_pairs: 2,
        xd_pu: 2.9,
        xd_transient_pu: 0.19,
        xd_subtransient_pu: 0.12,
        xq_pu: 1.7,
        xq_subtransient_pu: 0.15,
        td_transient_s: 0.1,
        td_subtransient_s: 0.01,
        tq_subtransient_s: 0.012,
        inertia_kg_m2: 1.5,
        excitation: Excitation::Pmg,
        sustained: Some(SustainedCurrent {
            current_pu: 3.0,
            duration_s: 10.0,
        }),
        dip_curve: Some(vec![
            [0.0, 0.0],
            [100e3, 0.12],
            [200e3, 0.22],
            [300e3, 0.30],
        ]),
    }
}

fn machine() -> WoundFieldMachine {
    WoundFieldMachine::new(card()).unwrap()
}

fn near(actual: f64, expected: f64, tolerance: f64, what: &str) {
    println!(
        "{{\"suite\":\"fs-phs/wound_field\",\"case\":\"{what}\",\"actual\":{actual:e},\"expected\":{expected:e}}}"
    );
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: {actual:e} against {expected:e}"
    );
}

/// Rated current at 0.8 lagging, on a terminal voltage turned by 0.4 rad.
fn loaded(m: &WoundFieldMachine) -> (C64, C64) {
    let turned = C64::new(0.4_f64.cos(), 0.4_f64.sin());
    let v = turned.scale(m.rated_phase_v());
    (v, turned * C64::new(0.8, -0.6).scale(m.rated_current_a()))
}

/// Classical fourth-order steps of the rotor's currents at a held voltage.
fn advance(
    m: &WoundFieldMachine,
    mut x: WoundFieldState,
    [angle, field_v]: [f64; 2],
    v: C64,
    (dt, steps): (f64, usize),
) -> WoundFieldState {
    let add = |x: WoundFieldState, k: WoundFieldState, h: f64| WoundFieldState {
        transient_d_a: x.transient_d_a + h * k.transient_d_a,
        subtransient_d_a: x.subtransient_d_a + h * k.subtransient_d_a,
        subtransient_q_a: x.subtransient_q_a + h * k.subtransient_q_a,
    };
    for _ in 0..steps {
        let k1 = m.rates(&x, angle, v, field_v);
        let k2 = m.rates(&add(x, k1, 0.5 * dt), angle, v, field_v);
        let k3 = m.rates(&add(x, k2, 0.5 * dt), angle, v, field_v);
        let k4 = m.rates(&add(x, k3, dt), angle, v, field_v);
        for (k, weight) in [(k1, 1.0), (k2, 2.0), (k3, 2.0), (k4, 1.0)] {
            x = add(x, k, weight * dt / 6.0);
        }
    }
    x
}

#[test]
fn a_steady_load_stays_where_it_is() {
    let m = machine();
    let (v, i) = loaded(&m);
    let at = m.equilibrium(v, i).unwrap();
    let out = m.current(&at.state, at.angle_rad, v);
    near((out - i).abs(), 0.0, 1e-12 * i.abs(), "steady_current");
    let r = m.rates(&at.state, at.angle_rad, v, at.field_v);
    for rate in [r.transient_d_a, r.subtransient_d_a, r.subtransient_q_a] {
        near(rate, 0.0, 1e-9 * i.abs(), "steady_rate");
    }
    let shaft = 0.8 * 100e3 / (W / 2.0);
    let torque = m.torque_nm(&at.state, at.angle_rad, v);
    near(torque, shaft, 1e-11 * shaft, "steady_torque");
    near(
        m.acceleration_rad_s2(shaft + 3.0, shaft),
        2.0,
        1e-12,
        "shaft",
    );
    assert!(m.equilibrium(C64::ZERO, C64::ZERO).is_err());
}

/// The same operating point in the crate's permanent-magnet machine, whose
/// magnet stands for the field: it must give the same terminal voltage and
/// torque from the same currents. Its currents flow in, so they change sign.
#[test]
fn the_steady_state_is_the_flux_models() {
    let m = machine();
    let (v, i) = loaded(&m);
    let at = m.equilibrium(v, i).unwrap();
    let [xd, ..] = m.direct_ohm();
    let [xq, _] = m.quadrature_ohm();
    let magnet = 3.0_f64.sqrt() * at.field_v / W;
    let flux_model = SynchronousMotor::new(SynchronousMotorParameters {
        d_inductance_h: xd / W,
        q_inductance_h: xq / W,
        winding_resistance_ohm: 0.0,
        pm_flux_linkage_wb: magnet,
        pole_pairs: 2,
        rotor_inertia_kg_m2: 1.5,
        stator_inertia_kg_m2: 1.0,
        bearing_drag_nm_s_per_rad: 0.0,
    })
    .unwrap();
    // The rotor's d axis lies on the model's alpha axis, a quarter turn
    // behind the q axis at `angle_rad`.
    let to_d = C64::new(at.angle_rad.sin(), at.angle_rad.cos());
    let point = |current: C64| {
        let state = flux_model
            .state(alpha_beta_from_rms(-(current * to_d)), 0.0, [W / 2.0, 0.0])
            .unwrap();
        flux_model.operating_point(&state).unwrap()
    };
    let right = point(i);
    let expected = alpha_beta_from_rms(v * to_d);
    for (voltage, expected) in right.speed_voltage_dq_v.into_iter().zip(expected) {
        near(voltage, expected, 1e-10 * v.abs(), "flux_model_voltage");
    }
    let torque = m.torque_nm(&at.state, at.angle_rad, v);
    near(
        -right.electromagnetic_torque_nm,
        torque,
        1e-10 * torque,
        "flux_model_torque",
    );
    // The planted faults: a conjugated current and a peak one miss both.
    for wrong in [i.conj(), i.scale(2.0_f64.sqrt())] {
        let point = point(wrong);
        assert!((point.speed_voltage_dq_v[1] - expected[1]).abs() > 0.05 * v.abs());
        assert!((-point.electromagnetic_torque_nm - torque).abs() > 0.05 * torque);
    }
}

#[test]
fn a_bolted_fault_follows_the_classical_decrement() {
    let m = machine();
    let e = m.rated_phase_v();
    let at = m.equilibrium(C64::from_re(e), C64::ZERO).unwrap();
    near(at.field_v, e, 1e-12 * e, "no_load_field");
    let [xd, xd1, xd2] = m.direct_ohm();
    let classical = |t: f64| {
        e * (1.0 / xd
            + (1.0 / xd1 - 1.0 / xd) * (-t / 0.1).exp()
            + (1.0 / xd2 - 1.0 / xd1) * (-t / 0.01).exp())
    };
    let fault = |x: &WoundFieldState| m.current(x, at.angle_rad, C64::ZERO).abs();
    near(fault(&at.state), e / xd2, 1e-11 * e / xd2, "fault_at_once");
    let dt = 1e-4;
    for (steps, what) in [
        (167, "fault_one_cycle"),
        (1_000, "fault_0.1_s"),
        (30_000, "fault_3_s"),
    ] {
        let x = advance(
            &m,
            at.state,
            [at.angle_rad, at.field_v],
            C64::ZERO,
            (dt, steps),
        );
        let expected = classical(dt * steps as f64);
        near(fault(&x), expected, 1e-8 * expected, what);
    }
    // Settled, it is the steady reactance's current: far below the first.
    near(classical(3.0), e / xd, 1e-9 * e / xd2, "fault_steady");
    // An exciter with no supply lets it fall to nothing.
    let x = advance(&m, at.state, [at.angle_rad, 0.0], C64::ZERO, (dt, 30_000));
    near(fault(&x), 0.0, 1e-9 * e / xd2, "fault_without_field");
}

/// Thrown off its load, the terminal voltage jumps to the voltage behind the
/// subtransient reactances and then moves towards the field's.
#[test]
fn a_rejected_load_leaves_the_subtransient_voltage() {
    let mut c = card();
    c.xq_subtransient_pu = c.xd_subtransient_pu;
    let m = WoundFieldMachine::new(c).unwrap();
    let (v, i) = loaded(&m);
    let at = m.equilibrium(v, i).unwrap();
    let [.., xd2] = m.direct_ohm();
    let behind = v + C64::new(0.0, xd2) * i;
    let left = m.current(&at.state, at.angle_rad, behind);
    near(left.abs(), 0.0, 1e-11 * i.abs(), "open_terminals");
    assert!(m.current(&at.state, at.angle_rad, v).abs() > 0.9 * i.abs());
}

#[test]
fn excitation_labels_are_exact() {
    let labels = Excitation::ALL.map(Excitation::label);
    assert_eq!(labels, ["shunt", "PMG", "AREP"]);
    for kind in Excitation::ALL {
        assert_eq!(kind.label().parse::<Excitation>().unwrap(), kind);
    }
    for label in ["Shunt", "pmg", "arep", "PMG ", "", "brushless"] {
        assert!(matches!(
            label.parse::<Excitation>(),
            Err(RmsError::Invalid { .. })
        ));
    }
    // A bolted fault takes a shunt exciter's supply and no other's.
    let supply = Excitation::ALL.map(|kind| kind.supply_ratio(0.0));
    assert_eq!(supply, [0.0, 1.0, 1.0]);
    assert_eq!(Excitation::Shunt.supply_ratio(0.7), 0.7);
}

#[test]
fn a_datasheet_that_lacks_something_is_refused() {
    let refused = |edit: fn(&mut WoundFieldCard)| {
        let mut c = card();
        edit(&mut c);
        matches!(WoundFieldMachine::new(c), Err(RmsError::Invalid { .. }))
    };
    assert!(!refused(|_| {}));
    assert!(refused(|c| c.sustained = None));
    assert!(refused(|c| c.excitation = Excitation::Shunt));
    assert!(!refused(|c| {
        c.excitation = Excitation::Shunt;
        c.sustained = None;
    }));
    assert!(refused(|c| c.sustained.as_mut().unwrap().duration_s = 0.0));
    assert!(refused(|c| c.xd_transient_pu = 0.1));
    assert!(refused(|c| c.xq_pu = 0.1));
    assert!(refused(|c| c.td_subtransient_s = 0.2));
    assert!(refused(|c| c.inertia_kg_m2 = f64::NAN));
    assert!(refused(|c| c.pole_pairs = 0));
    assert!(refused(|c| c.dip_curve = Some(vec![[0.0, 0.0], [1e5, 1.2]])));
    assert!(refused(|c| c.dip_curve = Some(vec![[1e4, 0.1], [1e5, 0.2]])));
}

#[test]
fn the_dip_curve_answers_only_where_it_is_stated() {
    let m = machine();
    near(m.dip_for_step(150e3).unwrap().unwrap(), 0.17, 1e-15, "dip");
    let beyond = m.dip_for_step(301e3);
    assert!(
        matches!(beyond, Err(RmsError::OutOfDomain { .. })),
        "{beyond:?}"
    );
    let mut c = card();
    c.dip_curve = None;
    let without = WoundFieldMachine::new(c).unwrap();
    assert_eq!(without.dip_for_step(150e3).unwrap(), None);
}
