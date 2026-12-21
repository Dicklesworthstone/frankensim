//! Contact oracles for a finger pressing a tensioned cord onto a fixture.
//! Run from the fs-biomech manifest, without any instrument or sound model.
use fs_biomech::press::{Finger, Motion, Surface};

fn index() -> Finger {
    Finger::from_card(
        [
            0.0463, 0.027, 0.0183, 0.01548, 0.01071, 0.00771, 0.01678, 0.00907, 0.0085,
        ],
        None,
        false,
    )
    .unwrap()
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
