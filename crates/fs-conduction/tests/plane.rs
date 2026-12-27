//! Independent section controls. Conductivities below are mathematical inputs.

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_conduction::assemble::plane::{Condition, Probe, Region, Section, Segment};
use fs_conduction::{ConductionError, LinearConfig};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};

fn run(body: impl FnOnce(&Cx<'_>, &CancelGate)) {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed: 0,
            kernel_id: 11,
            tile: 0,
            iteration: 0,
        };
        body(
            &Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic),
            &gate,
        );
    });
}

fn edge(from_m: [f64; 2], to_m: [f64; 2], condition: Condition) -> Segment {
    Segment {
        from_m,
        to_m,
        condition,
    }
}

fn wall() -> Section {
    let bath = |bath_k| Condition::Film {
        coefficient_w_m2_k: 10.0,
        bath_k,
    };
    Section {
        regions: vec![
            Region {
                min_m: [0., 0.],
                max_m: [0.2, 0.5],
                conductivity_w_m_k: 2.0,
            },
            Region {
                min_m: [0.2, 0.],
                max_m: [0.5, 0.3],
                conductivity_w_m_k: 0.5,
            },
            Region {
                min_m: [0.2, 0.3],
                max_m: [0.5, 0.5],
                conductivity_w_m_k: 0.5,
            },
        ],
        segments: vec![
            edge([0., 0.], [0., 0.5], bath(320.)),
            edge([0.5, 0.5], [0.5, 0.], bath(300.)),
            edge([0., 0.], [0.5, 0.], Condition::Insulated),
            edge([0.5, 0.5], [0., 0.5], Condition::Insulated),
        ],
        probes: vec![
            Probe {
                point_m: [0.2, 0.14],
                region: Some(0),
            },
            Probe {
                point_m: [0.2, 0.14],
                region: Some(1),
            },
            Probe {
                point_m: [0.37, 0.34],
                region: None,
            },
        ],
        spacing_m: 0.05,
        max_cells: 256,
        linear: LinearConfig::default(),
    }
}

#[test]
fn plane_section_series_wall_and_temperature_jump_across_a_split_edge() {
    run(|cx, _| {
        let mut input = wall();
        for resistance in [0.0, 0.1] {
            if resistance > 0.0 {
                input.segments.push(edge(
                    [0.2, 0.],
                    [0.2, 0.5],
                    Condition::Contact {
                        resistance_m2_k_w: resistance,
                    },
                ));
            }
            let mesh = input.mesh(cx).unwrap();
            let s = mesh.solve(cx).unwrap();
            let q = 20.0 / (0.1 + 0.2 / 2.0 + resistance + 0.3 / 0.5 + 0.1);
            assert!((s.flows_w_m[0] / (-0.5 * q) - 1.0).abs() < 1e-10, "{s:?}");
            assert!((s.flows_w_m[1] / (0.5 * q) - 1.0).abs() < 1e-10);
            if resistance > 0.0 {
                assert!((s.flows_w_m[4] / (0.5 * q) - 1.0).abs() < 1e-10);
            }
            assert!(s.balance_w_m.abs() < 1e-9);
            let t = &s.temperatures_k;
            assert!((t[0] - (320.0 - q * 0.2)).abs() < 1e-9);
            assert!((t[0] - t[1] - q * resistance).abs() < 1e-9);
            assert!((t[2] - (300.0 + q * (0.1 + 0.13 / 0.5))).abs() < 1e-9);
        }
        input.probes[0].region = None;
        assert!(input.mesh(cx).is_err(), "ambiguous contact probe");
    });
}

#[test]
fn plane_section_refuses_bad_geometry_and_cancellation() {
    run(|cx, gate| {
        let mut overlap = wall();
        overlap.regions[0].max_m[0] = 0.21;
        assert!(overlap.mesh(cx).is_err());
        let mut gap = wall();
        gap.regions[0].max_m[0] = 0.19;
        assert!(gap.mesh(cx).is_err());
        let mut open = wall();
        open.segments.pop();
        assert!(open.mesh(cx).is_err());
        let mut duplicate = wall();
        duplicate.segments.push(duplicate.segments[0]);
        assert!(duplicate.mesh(cx).is_err());
        let mut outside = wall();
        outside.probes[0].point_m[1] = 0.6;
        assert!(outside.mesh(cx).is_err());
        let mut large = wall();
        large.spacing_m = 1e-30;
        assert!(large.mesh(cx).is_err());
        let input = wall();
        let mesh = input.mesh(cx).unwrap();
        gate.request();
        assert!(matches!(
            mesh.solve(cx),
            Err(ConductionError::Cancelled { .. })
        ));
        assert!(matches!(
            input.mesh(cx),
            Err(ConductionError::Cancelled { .. })
        ));
    });
}

/// ISO 10211 case 1, full square in similarity coordinates. The solution of
/// Laplace's equation with only the top edge heated is a sine series. At the
/// highest probe y = 7/8, omitted modes have a tail below 1e-18 K.
#[test]
fn plane_section_square_column_recovers_the_fourier_series_at_second_order() {
    use std::f64::consts::PI;
    run(|cx, _| {
        let cold = Condition::Fixed {
            temperature_k: 273.15,
        };
        let hot = Condition::Fixed {
            temperature_k: 293.15,
        };
        let mut input = Section {
            regions: vec![Region {
                min_m: [0.; 2],
                max_m: [1.; 2],
                conductivity_w_m_k: 1.,
            }],
            segments: vec![
                edge([0., 0.], [0., 1.], cold),
                edge([1., 0.], [1., 1.], cold),
                edge([0., 0.], [1., 0.], cold),
                edge([0., 1.], [1., 1.], hot),
            ],
            probes: Vec::new(),
            spacing_m: 1.0 / 16.0,
            max_cells: 4096,
            linear: LinearConfig::default(),
        };
        let mut reference = Vec::new();
        for i in 1..=4 {
            for j in 1..=7 {
                let (x, y) = (f64::from(i) / 8.0, f64::from(j) / 8.0);
                input.probes.push(Probe {
                    point_m: [x, y],
                    region: None,
                });
                let rise: f64 = (1..=121)
                    .step_by(2)
                    .map(|n| {
                        let a = PI * f64::from(n);
                        80.0 / a * (a * x).sin() * (a * y).sinh() / a.sinh()
                    })
                    .sum();
                reference.push(273.15 + rise);
            }
        }
        let mut errors = Vec::new();
        for cells in [16, 32, 64] {
            input.spacing_m = 1.0 / f64::from(cells);
            let s = input.mesh(cx).unwrap().solve(cx).unwrap();
            assert_eq!(s.temperatures_k.len(), 28);
            let err = s
                .temperatures_k
                .iter()
                .zip(&reference)
                .map(|(t, expected)| (t - expected).abs())
                .fold(0.0, f64::max);
            eprintln!(
                "case 1 n={cells} max_error_k={err} balance_w_m={}",
                s.balance_w_m
            );
            assert!(s.balance_w_m.abs() < 1e-8);
            assert!(err < 0.1);
            errors.push(err);
        }
        for pair in errors.windows(2) {
            let order = (pair[0] / pair[1]).log2();
            assert!(
                (1.8..2.1).contains(&order),
                "order {order}, errors {errors:?}"
            );
        }
    });
}
