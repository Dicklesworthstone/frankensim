//! Parallel operator preparation and a serial reference implementation for
//! mass-normalized modal groups attached to a common mobile support.
//!
//! The inputs are explicit mechanical operators. The caller owns event timing,
//! contact detection, rollback, and interpretation of physical observations.
#![forbid(unsafe_code)]

pub use fs_modal::bank_flow::image;
pub mod emulate;
pub mod plan;

#[cfg(test)]
mod tests {
    use super::emulate::Emulator;
    use super::image::{BankImage, DamperImage, ModeImage, PadImage, PortImage, UnitImage};
    use super::plan::Program;
    use fs_math::c64::C64;
    use fs_modal::time::{ModalAcousticMode, ModalAcousticTimeBudget, ModalAcousticTimeModel};

    const RATE: u32 = 8_000;
    const SPRING: f64 = 100.0;

    fn carriages() -> BankImage {
        // Two 1 kg test carriages on frictionless slides. The end springs are
        // 300 N/m each and the centre spring is 100 N/m. Measure the gap and
        // the second carriage velocity after displacing the first by 1 mm.
        let model = ModalAcousticTimeModel::try_new(
            RATE,
            vec![ModalAcousticMode {
                angular_frequency_rad_s: 20.0,
                damping_ratio: 0.0,
                pressure_per_modal_velocity: C64::new(0.0, 0.0),
            }],
            ModalAcousticTimeBudget::audible_reference(),
        )
        .unwrap();
        let (qq, qv, vq, vv, bq, bv) = model.probe_linear_map(0);
        BankImage {
            n: 1,
            r: 1,
            transition: vec![[qq, qv, vq, vv, bq, bv]; 2],
            modes: vec![ModeImage {
                port: 0,
                a: SPRING,
                beta: 0.25,
                contact_shape: 1.0,
            }],
            omega2: vec![400.0; 2],
            ports: vec![PortImage {
                modes: 0..1,
                support: vec![1.0],
                contact_lift: -1.0,
            }],
            groups: vec![0..1],
            schur_inverse: vec![1.0 / (1.0 / bq - 0.25 * SPRING * SPRING * bq)],
            support_half_damping: None,
            drag: None,
            contact_ports: vec![0],
            contact_response: vec![-1.0],
            support_stiffness: vec![400.0],
            q: vec![0.001, 0.0],
            v: vec![0.0, 0.0],
        }
    }

    #[test]
    fn g1_sliding_carriages_on_three_springs_exchange_energy_reciprocally() {
        let bank = carriages();
        let p = Program::new(&bank, None).unwrap();
        let (mut q, mut v) = (bank.q.clone(), bank.v.clone());
        let steps = 800;
        let (mut speed, mut gap) = (vec![0.0; steps], vec![0.0; steps]);
        let (loss, drag) = Emulator::new(&p).run(&p, &mut q, &mut v, steps, &mut speed, &mut gap);
        let (low, high) = (300_f64.sqrt(), 500_f64.sqrt());
        for i in 0..steps {
            let t = (i + 1) as f64 / f64::from(RATE);
            let expected = 0.0005 * (high * (high * t).sin() - low * (low * t).sin());
            assert!((speed[i] - expected).abs() < 1e-8);
            assert!((gap[i] - 0.001 * (high * t).cos()).abs() < 1e-9);
        }
        let energy = 0.5
            * (v[0] * v[0]
                + v[1] * v[1]
                + 300.0 * (q[0] * q[0] + q[1] * q[1])
                + SPRING * (q[0] - q[1]).powi(2));
        assert!((energy - 0.0002).abs() < 1e-14);
        assert!(loss.abs() < 1e-14 && drag == 0.0);

        let mut broken = bank;
        broken.groups[0] = 0..2;
        assert!(Program::new(&broken, None).is_err());
    }

    #[test]
    fn g4_brake_can_be_reloaded_but_a_moved_mount_requires_a_new_program() {
        let mut bank = carriages();
        let mut brake = DamperImage {
            support_start: 1,
            gram: vec![1.0],
            pads: vec![PadImage {
                actuator: 0,
                modes: 0..1,
                support: vec![1.0],
                support_norm2: 1.0,
                shape: vec![vec![1.0]],
                lift: vec![0.0],
                norm: vec![1.0],
                factor: vec![-0.2],
                unit: [(); 2].map(|()| UnitImage {
                    alpha: 0.0,
                    loss: 0.0,
                    speed: vec![0.0],
                    change: vec![0.0],
                }),
            }],
        };
        let mut p = Program::new(&bank, Some(&brake)).unwrap();
        p.set_dampers(Some(&brake), &[false], 0.0).unwrap();
        brake.pads[0].factor[0] = -0.25;
        p.set_dampers(Some(&brake), &[false], 0.0).unwrap();
        brake.pads[0].factor.clear();
        assert!(p.set_dampers(Some(&brake), &[false], 0.2).is_err());
        brake.pads[0].factor.push(-0.5);
        brake.pads[0].shape[0][0] = -1.0;
        assert!(p.set_dampers(Some(&brake), &[false], 0.2).is_err());
        assert!(p.set_dampers(None, &[false], f64::NAN).is_err());
        p.set_dampers(None, &[false], 0.0).unwrap();
        assert_eq!(p.pads[0].factor, [-0.25]);
        bank.q.fill(0.0);
        bank.v[0] = 1.0;
        let (_, dissipated) =
            Emulator::new(&p).run(&p, &mut bank.q, &mut bank.v, 1, &mut [0.0], &mut [0.0]);
        assert!(dissipated > 0.0);
        let stored = 0.5
            * (bank.v.iter().map(|v| v * v).sum::<f64>()
                + 300.0 * (bank.q[0].powi(2) + bank.q[1].powi(2))
                + SPRING * (bank.q[0] - bank.q[1]).powi(2));
        assert!((stored + dissipated - 0.5).abs() < 1e-12);
    }
}
