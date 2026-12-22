//! G1/G3. A cantilevered cleaning head drops onto a fixed roller.
//! Two light webs resist rotation. Compare to free rigid flight then
//! the half-period of the small-displacement tension spring.
use fs_sliding_spans::{
    RATE,
    moving_span::{Contact, MovingSpan},
    rebound::{Carrier, RockingGuide},
};

#[test]
fn drop_and_rebound_over_a_fixed_roller() {
    let (length, mass, inertia, torque) = (0.5, 0.00005, 0.005, 0.08);
    for (arm, tension) in [(0.18, 20.), (0.3, 20.), (0.18, 10.)] {
        let mut strips =
            std::array::from_fn(|_| MovingSpan::new(RATE, length, mass, tension, 0., 1000., 64));
        let port = Contact {
            fraction: arm / length,
            drive: 0.,
            free: 0.,
            mobility: 0.,
        };
        let angle = 0.003 / arm;
        let mut head = RockingGuide::new(inertia, angle, 0.).unwrap();
        let mut hit = None;
        let mut release = None;
        let mut impulse = 0.;
        for step in 0..24_000 {
            let drive = if hit.is_none() { torque } else { 0. };
            let [a, b] = head.advance(&mut strips, [port; 2], arm, drive).unwrap();
            assert!(a >= 0. && a == b);
            impulse += ((a + b) * arm - drive) / RATE;
            if a > 0. {
                hit.get_or_insert(step);
            }
            if hit.is_some() && head.angle_rad() > 0. && a == 0. {
                release = Some(step);
                break;
            }
        }
        let fall = (2. * angle * inertia / torque).sqrt();
        let hit = hit.unwrap();
        assert!((f64::from(hit) - RATE * fall).abs() < 2.);
        let stiffness = 2. * tension * length / (arm * (length - arm));
        let half_period = std::f64::consts::PI * (inertia / stiffness).sqrt() / arm;
        let time = f64::from(release.unwrap() - hit) / RATE;
        // Finite web mass, 64-mode truncation and nonzero loss.
        assert!(
            (time / half_period - 1.).abs() < 0.02,
            "{time} vs {half_period}"
        );
        assert!((inertia * head.speed_rad_s() - impulse).abs() < 1e-12);
        assert!((head.speed_rad_s() / (torque * fall / inertia) - 1.).abs() < 0.03);
    }
}

#[test]
fn free_carrier_bends_without_an_external_roller_impulse() {
    // 30 g uniform shaft, 1 g of web, 5 g at the head, 15 g at
    // the handle. Take moments directly about the hinge.
    let inertia = 0.031 * 0.25 / 3. + 0.005 * 0.25;
    let mut arm = RockingGuide::new(inertia, 0.02, 0.)
        .unwrap()
        .flexible(Carrier {
            mass: 0.051,
            balance_arm: (0.031 * 0.25 + 0.005 * 0.5) / 0.051,
            web_mass: 0.001,
            length: 0.5,
            overhang: 0.,
            midspan_n_m: 640.,
            quality: 2.,
        })
        .unwrap();
    let mut bands = std::array::from_fn(|_| MovingSpan::new(RATE, 0.5, 0.0005, 20., 0., 100., 32));
    let port = Contact {
        fraction: 0.5,
        drive: 0.,
        free: 0.,
        mobility: 0.,
    };
    let torque = 0.001;
    for _ in 0..9600 {
        assert_eq!(
            arm.advance(&mut bands, [port; 2], 0.25, torque),
            Some([0., 0.])
        );
    }
    // A uniformly accelerated cantilever under the resulting triangular
    // inertia load has tip displacement 11 w L^4 / (120 EI). The web
    // transmits its end reaction, not a distributed bending load.
    let alpha = torque / inertia;
    let ei = 640. * 0.5_f64.powi(3) / 48.;
    let distributed = 11. * 0.030 * alpha * 0.5_f64.powi(4) / (120. * ei);
    let end_force = (0.005 + 0.001 / 3.) * 0.5 * alpha;
    let flex = distributed + end_force * 0.5_f64.powi(3) / (3. * ei);
    assert!((arm.tip_m() / flex - 1.).abs() < 0.002);
    assert!((arm.speed_rad_s() + 0.1 * alpha).abs() < 1e-12);
    assert!(arm.grip_angle_rad() < arm.angle_rad());
}
