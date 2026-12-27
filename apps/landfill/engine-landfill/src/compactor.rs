//! Geometry, job and measured channels shared by the native and browser APIs.

pub use fs_runtime::landfill::compactor::*;

#[test]
fn the_original_browser_drive_and_lift_transition_are_preserved() {
    use fs_runtime::landfill::Machine;

    let mut machine = Machine::new(Job {
        passes: 1,
        ..Job::default()
    })
    .unwrap();
    let start = machine.lane_density(0);
    assert!((start - 237.0).abs() < 1e-5);
    machine.step(MAX_STEP_S / 2.0).unwrap();
    assert!(machine.step(f64::NAN).is_err());
    machine.step(0.0).unwrap();
    assert_eq!(machine.gauges().engine_work_j, 0.0);
    machine.step(MAX_STEP_S / 2.0).unwrap();
    for _ in 1..361 {
        machine.step(MAX_STEP_S).unwrap();
    }
    assert_eq!(machine.gauges().shaft_torque_nm, 0.0);
    machine.step(MAX_STEP_S).unwrap();
    assert!((machine.gauges().shaft_torque_nm - 17.099_861).abs() < 1e-4);
    for _ in 362..1200 {
        machine.step(MAX_STEP_S).unwrap();
    }

    // The former binding returned f32 values. Allow small native/WASM drift.
    let g = machine.gauges();
    for (observed, recorded) in [
        (machine.lane_density(0), 284.838_93),
        (g.slip, 0.010_420),
        (g.engine_work_j, 914_648.8),
        (g.compaction_work_j, 304_459.0),
        (g.shear_work_j, 126_773.0),
        (g.speed_m_s, 1.636_807),
        (g.lift_pa, 4_506_753.0),
    ] {
        assert!(
            (observed - recorded).abs() <= 1e-4 * recorded,
            "{observed} vs {recorded}"
        );
    }

    // One pass per lane. Continue from 5 s at ten frames per second.
    // The fresh layer changes density and raises the body at the third stop.
    for frame in 51..=365 {
        machine.step(0.1).unwrap();
        let g = machine.gauges();
        let pass = match frame {
            51..=134 => 0,
            135..=248 => 1,
            249..=364 => 2,
            _ => 3,
        };
        assert_eq!((g.pass, g.lane, g.lift), (pass, pass % 3, pass / 3));
        if frame == 364 {
            assert!((machine.lane_density(0) - 516.229_5).abs() < 0.05);
        }
    }
    assert!((machine.lane_density(0) - 241.970_5).abs() < 0.05);
    assert!((machine.pose().0.translation().z - 0.416_078).abs() < 1e-4);
}
