//! Contact oracles for a finger pressing a tensioned cord onto a fixture.
//! Run from the fs-biomech manifest, without any instrument or sound model.
use fs_biomech::press::{Finger, Flexor, HAND_MM, Motion, Surface};

fn index() -> Finger {
    Finger::from_card(std::array::from_fn(|i| HAND_MM[0][i] * 0.001), None, false).unwrap()
}

#[test]
fn g1_flexor_holds_a_spring_button_then_releases_it() {
    let mut finger = Flexor::new(0, 0.048);
    let rest = finger.angles();
    let dt = 1. / 12000.;
    // Rest on the button at one quarter of the closing force. Its
    // spring alone supports the fingertip after the transient.
    for _ in 0..2400 {
        finger.touch(600., 0.002, 0.30, 1., dt);
    }
    assert!((finger.seated - 0.25).abs() < 0.001);
    assert!((finger.force - 0.30).abs() < 0.001);
    // 1.2 N closes the switch. The surplus is carried by its casing.
    for _ in 0..2400 {
        finger.step(600., 0.002, 1., 1., dt);
    }
    assert_eq!(finger.seated, 1.);
    assert!(finger.contact_time > 0.16);
    let q = finger.angles();
    let curl = q[0] - rest[0];
    let [a, b] = [HAND_MM[0][9] * 0.001, HAND_MM[0][10] * 0.001];
    let first = a * rest[0].cos();
    let second = first + b * (rest[0] + rest[1]).cos();
    // Independent virtual-work balance at rest (N m).
    let normal = 0.048 + 0.42 * (0.048 - first) + 0.21 * (0.048 - second);
    let return_torque = curl * (0.058 + 0.036 * 0.42_f64.powi(2) + 0.020 * 0.21_f64.powi(2));
    let pull = finger.tension() * (0.01548 + 0.42 * 0.01071 + 0.21 * 0.00771);
    assert!((pull - return_torque - finger.force * normal).abs() < 1e-7);
    assert!(finger.force > 1.2);
    for _ in 0..2400 {
        finger.step(600., 0.002, 0., 1., dt);
        assert!(finger.force >= 0.);
    }
    assert_eq!(finger.force, 0.);
    assert_eq!(finger.contact_time, 0.);
    assert!(finger.tension() < 1e-6);
}

#[test]
fn g1_one_fingertip_operates_two_spring_contacts_and_lifts() {
    let mut finger = Flexor::recruited(0, 0.048);
    let rest = finger.angles();
    let dt = 1. / 12000.;
    // Two 300 N/m springs in parallel. At half stroke each carries
    // 0.3 N. At full stroke each carries 0.6 N plus the backing load.
    for goal in [0.30, 1.10] {
        for _ in 0..2400 {
            finger.touch(600., 0.002, goal, 2., dt);
        }
        assert!((finger.force - goal).abs() < 1e-6);
        assert!((finger.seated - (goal / 0.6).min(1.)).abs() < 1e-6);
        let curl = finger.angles()[0] - rest[0];
        let first = 0.03918 * rest[0].cos();
        let second = first + 0.02134 * (rest[0] + rest[1]).cos();
        let normal = 0.048 + 0.42 * (0.048 - first) + 0.21 * (0.048 - second);
        let joint = curl * (0.058 + 0.036 * 0.42_f64.powi(2) + 0.020 * 0.21_f64.powi(2));
        let [deep, superficial, extensor, intrinsic] = finger.tensions();
        let a = 0.01548 + 0.42 * 0.01071 + 0.21 * 0.00771;
        let b = 0.01678 + 0.42 * 0.00907;
        let c = 0.010 - 0.42 * 0.004 - 0.21 * 0.002;
        let torque = deep * a + superficial * b + intrinsic * c;
        assert_eq!(deep, finger.tension());
        assert!(deep > 0. && superficial > 0. && intrinsic > 0. && extensor < 1e-6);
        assert!((deep / superficial - a / b).abs() < 1e-6);
        assert!((torque - joint - 2. * goal * normal).abs() < 1e-7);
    }
    let mut lift = 0.0_f64;
    for _ in 0..2400 {
        finger.touch(600., 0.002, 0., 2., dt);
        assert!(finger.tensions().iter().all(|&x| x >= 0.));
        lift = lift.max(finger.tensions()[2]);
    }
    assert!(lift > 0.1 && finger.force == 0.);
    assert!(finger.tensions().iter().all(|&x| x < 1e-5));
}

#[test]
fn g1_offset_cord_bears_the_load_until_the_fixture_takes_over() {
    let contact = Surface {
        gap: 0.001,
        action: 0.003,
        tension: 95.,
        left: 0.075,
        right: 0.225,
    };
    let system = index().mechanics(0.046, 0.051).unwrap();
    let mut motion = Motion::default();
    // Choose the deflection first. Resolve each support tension along
    // the pressing direction, independently of the contact search.
    for depth in [0.0005_f64, 0.0025, 0.004, 0.001] {
        let target = contact.tension
            * ((depth / contact.left).atan().sin() + (depth / contact.right).atan().sin());
        let mut touch = motion.millisecond(system, contact, target);
        for _ in 1..450 {
            touch = motion.millisecond(system, contact, target);
        }
        assert!((touch.displacement - depth.min(contact.action)).abs() < 1e-7);
        assert!((touch.force - target).abs() < 1e-4);
    }
}

#[test]
fn g3_a_grasp_remembers_loading_but_never_pulls_on_the_handle() {
    let system = index().mechanics(0.048, 0.05).unwrap();
    let mut warm = Motion::default();
    let mut cold = Motion::default();
    for _ in 0..160 {
        warm.support(system, 5., 0.001);
    }
    let loaded = warm.support(system, 2., 0.001);
    let fresh = cold.support(system, 2., 0.001);
    assert!(loaded.depth > fresh.depth);
    assert_eq!(loaded.force, fresh.force);
    let released = warm.support(system, 0., 0.001);
    assert_eq!(released.force, 0.);
    assert_eq!(released.depth, 0.);
}
