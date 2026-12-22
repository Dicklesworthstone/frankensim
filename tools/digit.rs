//! Grip experiments against the public mechanics interface.
#![deny(unsafe_code)]

#[cfg(test)]
mod tests {
    use fs_biomech::digit::*;

    const INDEX: [f64; DIM] = [
        0.045, 0.025, 0.020, 0.01927, 0.00603, 0.00613, 0.0154, 0.0107, 0.0076, 0.0167, 0.009, 0.,
        0.0074, 0.00111, 0.0046, 0.00052, 3e9, 0.0042, 0.00063, 0.00024, 0.69,
    ];

    fn index(tone: f64, left: bool) -> Digit {
        Digit::new(&INDEX, [0.5, -0.82, -1.41, -1.21, tone, 0.], false, left).unwrap()
    }

    #[test]
    fn g1_handle_load_is_invariant_under_a_quarter_turn() {
        let finger =
            |yaw| Digit::new(&INDEX, [0.5, -0.82, -1.41, yaw, 1.2, 0.55], false, true).unwrap();
        let a = finger(0.);
        let b = finger(std::f64::consts::FRAC_PI_2);
        let (mut q, mut r) = ([0.; DOF], [0.; DOF]);
        for _ in 0..2400 {
            a.advance_spatial(1. / 48000., &mut q, [0.4, 0., 1.]);
            b.advance(1. / 48000., &mut r, [0.4, 1.]);
        }
        assert!(a.axial_offset(&q) > 1e-5);
        assert!((a.axial_offset(&q) - b.offset(&r)[1]).abs() < 1e-14);
        assert!((a.offset(&q)[1] + b.axial_offset(&r)).abs() < 1e-14);
        assert!(q.iter().zip(r).all(|(x, y)| (x - y).abs() < 1e-12));
    }

    #[test]
    fn g1_button_travel_splits_between_pad_and_return_spring() {
        let d = index(1.2, true);
        let mut q = [0.; DOF];
        let spring = 5200.;
        // Manufacture a prescribed indentation and the approach that
        // would produce it. The skin and pulp displace in series.
        let area = (0.0046 + 2. * 0.00063) * (0.004 + 3. * 0.00063);
        let k = area / (0.0042 / 100_000. + 0.00063 / 1.5e6);
        for x in [0.0001_f64, 0.0009, 0.0016, 0.0013, 0.0003, 0., -0.0001] {
            let f = (k * (x + 10. * x.powi(3) / 0.0042_f64.powi(2) + 0.85 * (x - q[6]))).max(0.);
            let travel = x + f / spring;
            let depth = d.indentation(&q, travel, 1. / spring);
            assert!((depth - x).abs() < 1e-15);
            assert_eq!(d.indentation(&q, travel, 0.), travel);
            let [n, _] = d.pad(0.001, &mut q, depth, 0.);
            assert!((n - f).abs() < 1e-12);
        }
    }

    #[test]
    fn g1_opposed_pad_balances_and_creeps_under_constant_load() {
        let d = index(1.2, true);
        let dt = 1. / 48000.;
        let mut q = [0.; DOF];
        let mut first = 0.;
        for i in 0..2400 {
            let mut other = q;
            let x = d.support(dt, &mut q, 3.);
            if i == 0 {
                first = x;
            }
            let [f, _] = d.pad(dt, &mut other, x, 0.);
            assert!((f - 3.).abs() < 1e-12);
            assert_eq!(q, other);
            if i == 2399 {
                assert!(x > first);
            }
        }
        let memory = q[6];
        assert_eq!(d.support(dt, &mut q, 0.), 0.);
        assert!(q[6] > 0. && q[6] < memory);
    }

    #[test]
    fn g1_switch_load_balances_pad_stress_and_tissue_acceleration() {
        let d = index(1.2, true);
        let dt = 1. / 48000.;
        let (mut q, mut motion) = ([0.; DOF], [0.; 2]);
        let area = (0.0046 + 2. * 0.00063) * (0.004 + 3. * 0.00063);
        let k = area / (0.0042 + 0.00063 / 15.) * 100_000.;
        let mass = 1000. * area * (0.0042 + 0.00063) / 3.;
        for i in 0..4800 {
            let load = if i < 4000 { 3. } else { 0. };
            let old = motion[1];
            let memory = q[6];
            let force = d.support_motion(dt, &mut q, &mut motion, load, 0.75);
            let [x, v] = motion;
            if x > 0. {
                let stress = k * (1.85 * x + 10. * x.powi(3) / 0.0042_f64.powi(2) - 0.85 * memory);
                assert!((force - stress.max(0.) * (1. + 0.75 * v).max(0.)).abs() < 1e-10);
                assert!((force + mass * (v - old) / dt - load).abs() < 1e-7);
            }
            if i == 3999 {
                assert!((force - load).abs() < 1e-5);
            } else if i == 4000 {
                assert!(x > 0.001 && v < 0.);
            }
        }
        assert_eq!(motion, [0.; 2]);
    }

    #[test]
    fn g3_bracing_the_flexors_reduces_deflection_and_the_joint_unloads() {
        let mut soft = 0.;
        for tone in [0.75, 1.80] {
            let d = index(tone, true);
            let mut state = [0.; DOF];
            let mut load = 0.;
            for _ in 0..12000 {
                load = d.advance(1. / 48000., &mut state, [1., 0.])[0];
            }
            let x = d.offset(&state)[0];
            assert!(
                load > 4. * tone && x > 1e-5 && x < 0.004,
                "{tone} {load} {x}"
            );
            if soft > 0. {
                assert!(x < soft);
            }
            soft = x;
            for _ in 0..16000 {
                d.advance(1. / 48000., &mut state, [0., 0.]);
            }
            assert!(d.offset(&state)[0].abs() < x * 1e-3);
        }
    }

    #[test]
    fn g0_oblique_slip_uses_one_friction_limit() {
        let d = index(1., false);
        let mut q = [0.; DOF];
        let [n, x, y] = d.pad_spatial(1. / 48000., &mut q, 0.001, -0.003, 0.004);
        assert!((x + 0.60 * 0.69 * n).abs() < 1e-12);
        assert!((y - 0.80 * 0.69 * n).abs() < 1e-12);
        assert_eq!(q[7], x / d.shear());
        assert_eq!(
            d.pad_spatial(1. / 48000., &mut q, -0.001, 0., y / d.shear()),
            [0.; 3]
        );
    }

    #[test]
    fn g0_pad_relaxes_slips_and_separates() {
        let mut first = 0.;
        for left in [false, true] {
            let d = index(1., left);
            let mut state = [0.; DOF];
            let dt = 1. / 48000.;
            let [initial, t] = d.pad(dt, &mut state, 0.001, 0.01);
            assert!(initial > first && (t - initial * 0.69).abs() < 1e-11);
            first = initial;
            for _ in 0..2000 {
                d.pad(dt, &mut state, 0.001, 0.);
            }
            let [steady, _] = d.pad(dt, &mut state, 0.001, 0.);
            assert!(steady > 0. && steady < initial);
            assert_eq!(d.pad(dt, &mut state, -0.001, -0.005), [0., 0.]);
        }
    }
}
