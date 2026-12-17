//! Branch continuation and root disclosure in the simultaneous friction owner
//! (IRP pexfp.152).
//!
//! Two light attachments, each a single mode driven at constant speed into
//! stick-slip, are bowed jointly. Before every accepted step the test rebuilds
//! each port's endpoint load line (MagentaBadger 8060) from the network's own
//! prediction, including the
//! cross-port reaction committed in the same step and an interior stuck step's
//! accumulated slip (8297), and checks that the frame's
//! disclosed root count and committed index match an independent dense scan of
//! that line. Three-root steps must be taken stuck while sticking and on the
//! high branch while sliding, for both Stribeck and hyperbolic laws. The
//! receipt's stick-work totals must equal the frames' declared slip work booked
//! by each step's place in its stuck run.

use super::*;
use crate::modal_acoustic_time::{ModalAcousticMode, ModalAcousticTimeBudget};
use crate::render::schedule::force::coupled::{CoupledModalSystem, ModalCouplingConfig};
use fs_math::c64::C64;
#[path = "../../../../../../../../../fs-contact/tests/source_point/common.rs"]
mod point_fixture;

fn budgets() -> ModalCouplingConfig {
    ModalCouplingConfig {
        max_modes: 8,
        max_connections: 4,
        max_setup_terms: 4096,
        nyquist_guard_fraction: 0.9,
        maximum_total_energy_j: 100.0,
        maximum_abs_pressure_pa: 1e6,
        maximum_abs_connection_force_n: 1e6,
        solve_relative_tolerance: 1e-11,
        energy_absolute_tolerance_j: 1e-12,
        energy_relative_tolerance: 1e-8,
    }
}
fn config() -> ModalFrictionConfig {
    ModalFrictionConfig {
        max_iterations: 96,
        maximum_force_n: 50.0,
        maximum_slip_speed_m_s: 100.0,
        force_absolute_tolerance_n: 1e-12,
        force_relative_tolerance: 1e-10,
        sticking_tolerance_m: 1e-12,
    }
}
fn model(hz: f64) -> ModalAcousticTimeModel {
    ModalAcousticTimeModel::try_new(
        48_000,
        vec![ModalAcousticMode {
            angular_frequency_rad_s: core::f64::consts::TAU * hz,
            damping_ratio: 0.01,
            pressure_per_modal_velocity: C64::ZERO,
        }],
        ModalAcousticTimeBudget::audible_reference(),
    )
    .unwrap()
}
fn attach(component: usize) -> ModalAttachment {
    // A light mode (1/sqrt(1e-4 kg)): a large per-step mobility, so a 1 N load
    // opens a three-root window.
    ModalAttachment {
        component,
        shapes: vec![100.0],
    }
}
fn system(law: FrictionLaw) -> MultiFrictionModalSystem {
    system_with_second_port(law, config())
}
fn system_with_second_port(
    law: FrictionLaw,
    second: ModalFrictionConfig,
) -> MultiFrictionModalSystem {
    let gate = CancelGate::new_clock_free();
    let network =
        CoupledModalSystem::new(vec![model(180.0), model(260.0)], vec![], budgets(), &gate)
            .unwrap();
    let core = FrictionModalSystem::new(
        network,
        ModalFrictionPort {
            left: attach(0),
            right: None,
            law: law.clone(),
        },
        config(),
        &gate,
    )
    .unwrap();
    core.with_additional_ports(
        vec![(
            ModalFrictionPort {
                left: attach(1),
                right: None,
                law,
            },
            second,
        )],
        MultiFrictionConfig {
            max_ports: 4,
            max_sweeps: 128,
            max_setup_terms: 1_000_000,
        },
        &gate,
    )
    .unwrap()
}

#[test]
fn second_port_force_ceiling_is_inclusive_and_refusal_leaves_no_history() {
    let drives = two_drives();
    let external = [0.0; 2];
    let mut reference = system(hyperbolic());
    let expected = reference.step(&external, &drives).unwrap();
    let force = expected.ports[1].traction_n;
    assert!(force < 0.0);
    let mut second = config();
    second.maximum_force_n = force.abs();
    let mut at_limit = system_with_second_port(hyperbolic(), second);
    assert_eq!(at_limit.step(&external, &drives).unwrap(), expected);

    second.maximum_force_n = force.abs().next_down();
    let mut limited = system_with_second_port(hyperbolic(), second);
    let mut clean = system_with_second_port(hyperbolic(), second);
    let error = limited.step(&external, &drives).unwrap_err();
    assert!(matches!(
        error,
        ModalFrictionError::Network(ModalCouplingError::Budget {
            what: "friction traction", value, limit,
        }) if value == force.abs() && limit == second.maximum_force_n
    ));
    assert_eq!(limited.samples_rendered(), 0);
    assert!(limited.last_frame().is_none());
    for (after, before) in limited.components().iter().zip(clean.components()) {
        assert_eq!(after.states(), before.states());
    }
    let mut retry = drives;
    retry[1].normal_force_n = 0.0;
    assert_eq!(
        limited.step(&external, &retry).unwrap(),
        clean.step(&external, &retry).unwrap()
    );
}

/// Sliding roots of g on (0, s] by a dense scan, each refined by bisection.
fn scan_roots(s: f64, m: f64, normal: f64, law: &FrictionLaw) -> Vec<f64> {
    let g = |v: f64| {
        let mu = if v == 0.0 {
            law.zero_speed_kinetic_coefficient().unwrap()
        } else {
            law.kinetic_coefficient(v).unwrap()
        };
        v - s + m * normal * mu
    };
    let cells = 50_000_u32;
    let mut roots = Vec::new();
    let mut prev = (0.0, g(0.0));
    for i in 1..=cells {
        let v = s * f64::from(i) / f64::from(cells);
        let cur = g(v);
        if (prev.1 < 0.0) != (cur < 0.0) {
            let (mut lo, mut hi, below) = (prev.0, v, prev.1 < 0.0);
            loop {
                let mid = lo + 0.5 * (hi - lo);
                if mid <= lo || mid >= hi {
                    break;
                }
                if (g(mid) < 0.0) == below {
                    lo = mid
                } else {
                    hi = mid
                }
            }
            roots.push(hi);
        }
        prev = (v, cur);
    }
    roots
}

fn exercise(law: FrictionLaw) -> [usize; 2] {
    let mut system = system(law.clone());
    let drives = [
        FrictionDrive {
            speed_m_s: 0.2,
            normal_force_n: 1.0,
        },
        FrictionDrive {
            speed_m_s: -0.15,
            normal_force_n: 1.0,
        },
    ];
    let static_mu = law.static_coefficient().unwrap();
    let mut three_root = [0_usize; 2];
    let mut booked = [StickConstraintWork::default(); 2];
    let (mut run, mut later) = ([0_usize; 2], [0_usize; 2]);
    for _ in 0..4_000 {
        // Recompute each port's endpoint load line from the prediction plus
        // the cross-port reaction committed in this same step.
        system
            .core
            .network
            .prepare_prediction(&[0.0, 0.0], None)
            .unwrap();
        let mut free = [0.0_f64; 2];
        for i in 0..2 {
            // An interior stuck step's line is shifted by its run's accumulated slip (8297).
            free[i] = (drives[i].speed_m_s
                - dot(&system.points[i].column, &system.core.network.free_velocity).unwrap())
                * system.sample_period_s()
                + system.creep(i);
        }
        let frame = system.step(&[0.0, 0.0], &drives).unwrap().clone();
        // The receipt books each port's declared slip work by its place in the stuck run.
        for i in 0..2 {
            let port = &frame.ports[i];
            let declared = port.declared_slip_work_j;
            booked[i].drive_j += port.drive_work_j;
            if port.regime != ModalFrictionRegime::Sticking {
                run[i] = 0;
                booked[i].sliding_j += declared;
                continue;
            }
            run[i] += 1;
            if run[i] == 1 {
                booked[i].entry_j += declared;
            } else {
                booked[i].interior_j += declared;
                if run[i] == 2 {
                    booked[i].pos2_j += declared;
                }
                if run[i] == 3 {
                    booked[i].pos3_j += declared;
                }
                if run[i] > 3 {
                    later[i] += 1;
                }
            }
        }
        let p = 2;
        for i in 0..2 {
            let m = system.endpoint[i * p + i] / system.sample_period_s();
            // The same step's cross-port reaction shifts this port's free slip.
            let v_free = (free[i] - system.endpoint[i * p + (1 - i)] * system.tractions[1 - i])
                / system.sample_period_s();
            let port = &frame.ports[i];
            let roots = port
                .roots
                .expect("a loaded Stribeck/hyperbolic port discloses roots");
            let cone = v_free.abs() / m <= static_mu * drives[i].normal_force_n;
            let sliding = scan_roots(v_free.abs(), m, drives[i].normal_force_n, &law);
            assert_eq!(
                usize::from(roots.found),
                usize::from(cone) + sliding.len(),
                "port {i} intersections at v_free {v_free}"
            );
            assert!(roots.selected < roots.found);
            if port.regime == ModalFrictionRegime::Sticking {
                assert!(
                    cone && roots.selected == 0,
                    "port {i} stuck outside the cone"
                );
            } else {
                // The committed slide names a real sliding intersection (cone
                // first, then the sliding roots by speed). When three sliding
                // roots exist, sliding[1] is the unstable middle and is never
                // selected.
                let index = usize::from(roots.selected) - usize::from(cone);
                if sliding.len() == 3 {
                    assert_ne!(index, 1, "port {i} slide took the unstable middle root");
                }
                let expected = v_free.signum()
                    * law.kinetic_coefficient(sliding[index]).unwrap()
                    * drives[i].normal_force_n;
                assert!(
                    (port.traction_n - expected).abs() <= 1e-10 * expected.abs().max(1.0),
                    "port {i} traction {} vs selected root {expected}",
                    port.traction_n
                );
            }
            if roots.found == 3 {
                three_root[i] += 1;
            }
        }
    }
    assert_eq!(system.stick_constraint_work(), booked.as_slice());
    for (work, later) in booked.iter().zip(later) {
        // Every booked position occurred, so the comparison is not vacuous.
        assert!(
            work.drive_j > 0.0
                && work.entry_j != 0.0
                && work.pos2_j != 0.0
                && work.pos3_j != 0.0
                && later > 0,
            "{work:?}, {later} later stuck steps"
        );
    }
    three_root
}

#[test]
fn g1_multi_owner_discloses_roots_for_stribeck_and_hyperbolic() {
    for law in [
        FrictionLaw::Stribeck {
            static_mu: 1.2,
            kinetic_mu: 0.35,
            characteristic_speed: 0.05,
            viscous_per_speed: 0.0,
        },
        FrictionLaw::Hyperbolic {
            static_mu: 1.2,
            kinetic_mu: 0.35,
            characteristic_speed: 0.02,
        },
    ] {
        let three = exercise(law.clone());
        println!(
            "{{\"test\":\"multi_branch_continuation\",\"law\":\"{law:?}\",\"three_root_steps_per_port\":{three:?}}}"
        );
        assert!(
            three[0] > 0 && three[1] > 0,
            "both ports must visit a three-root window: {three:?}"
        );
    }
}

#[test]
fn g0_coulomb_multi_port_discloses_only_the_loaded_root() {
    let mut system = system(FrictionLaw::Coulomb {
        static_mu: 0.8,
        kinetic_mu: 0.4,
    });
    let frame = system
        .step(
            &[0.0, 0.0],
            &[
                FrictionDrive {
                    speed_m_s: 0.2,
                    normal_force_n: 1.0,
                },
                FrictionDrive {
                    speed_m_s: 0.2,
                    normal_force_n: 0.0,
                },
            ],
        )
        .unwrap();
    // The prescribed speed puts the first port beyond the static threshold.
    // Its positive kinetic branch meets the load line once.
    let loaded = &frame.ports[0];
    assert_eq!(loaded.regime, ModalFrictionRegime::Sliding);
    assert_eq!(loaded.roots, Some(FrictionRoots { found: 1, selected: 0 }));
    assert!((loaded.traction_n - 0.4).abs() < 1e-12);

    let released = &frame.ports[1];
    assert_eq!(released.regime, ModalFrictionRegime::Released);
    assert_eq!(released.roots, None);
    assert_eq!(released.traction_n, 0.0);
}

fn residual_system(g: Vec<f64>) -> MultiFrictionModalSystem {
    let joint = system(FrictionLaw::Coulomb { static_mu: 0.8, kinetic_mu: 0.4 });
    let maps = joint.points.iter().map(|p| surfaces::geometry::FrictionGeometry {
        left: p.port.left.clone(), right: p.port.right.clone(),
    }).collect();
    joint.with_friction_residual_ports(maps, g, &CancelGate::new_clock_free()).unwrap()
}

fn use_analytic_force_precision(joint: &mut MultiFrictionModalSystem) {
    // These fixtures compare against a direct solve at 1e-10 N. With
    // compliance on the order of 2e-5 m/N, the usual 1e-12 m sticking
    // tolerance can leave too much force error for that comparison.
    for point in &mut joint.points {
        point.config.sticking_tolerance_m = 1e-16;
    }
}

#[test]
fn friction_residual_cross_terms_match_the_analytic_first_sticking_step() {
    // Independent retained modes; the omitted spectrum supplies the only cross-term.
    let g = vec![2e-5, 5e-6, 5e-6, 4e-5];
    let mut joint = residual_system(g.clone());
    use_analytic_force_precision(&mut joint);
    let a: Vec<f64> = joint.compliance.iter().zip(&g).map(|(s,g)| s+g).collect();
    let drive = [FrictionDrive { speed_m_s: 0.0, normal_force_n: 1.0 },
        FrictionDrive { speed_m_s: 0.02, normal_force_n: 1.0 }];
    let distance = drive[1].speed_m_s*joint.sample_period_s();
    let determinant = a[0]*a[3]-a[1]*a[2];
    let expected = [-a[1]*distance/determinant, a[0]*distance/determinant];
    let f = joint.step(&[0.0,0.0], &drive).unwrap();
    for (port, force) in f.ports.iter().zip(expected) {
        assert_eq!(port.regime, ModalFrictionRegime::Sticking);
        assert!((port.traction_n - force).abs() < 1e-10, "actual={}, expected={force}", port.traction_n);
    }
    let storage = 0.5*(g[0]*expected[0]*expected[0]
        +2.0*g[1]*expected[0]*expected[1]+g[3]*expected[1]*expected[1]);
    assert!((f.friction_residual_energy_j-storage).abs() < 1e-14);
    assert_eq!(f.friction_residual_energy_j, f.friction_residual_loss_j);
    assert!(f.energy_residual_j.abs() <= f.energy_tolerance_j);
}

#[test]
fn friction_residual_and_material_drive_share_one_load_line_and_separate_losses() {
    let g = vec![2e-5, 5e-6, 5e-6, 4e-5];
    let gate = CancelGate::new_clock_free();
    let mut joint = residual_system(g.clone())
        .with_series_compliant_drives(vec![(0, 4e4, 0.4), (1, 7e4, 0.8)], &gate)
        .unwrap();
    use_analytic_force_precision(&mut joint);
    let dt = joint.sample_period_s();
    // Independent two-contact static solve: retained response + string tail +
    // hair compliance. Cross-port coupling belongs only to the original string.
    let a = joint.compliance[0] + g[0] + 1.0 / (0.5 * 4e4 + 0.4 / dt);
    let b = joint.compliance[1] + g[1];
    let d = joint.compliance[3] + g[3] + 1.0 / (0.5 * 7e4 + 0.8 / dt);
    let distance = 0.02 * dt;
    let determinant = a * d - b * b;
    let expected = [-b * distance / determinant, a * distance / determinant];
    let drive = [FrictionDrive { speed_m_s: 0.0, normal_force_n: 1.0 },
        FrictionDrive { speed_m_s: 0.02, normal_force_n: 1.0 }];
    let frame = joint.step(&[0.0, 0.0], &drive).unwrap().clone();
    let mut hair_storage = 0.0;
    let mut hair_loss = 0.0;
    for (i, (k, c)) in [(4e4, 0.4), (7e4, 0.8)].into_iter().enumerate() {
        let stretch = expected[i] / (0.5 * k + c / dt);
        let stored = 0.5 * k * stretch * stretch;
        let heat = c * stretch * stretch / dt;
        assert_eq!(frame.ports[i].regime, ModalFrictionRegime::Sticking);
        assert!(
            (frame.ports[i].traction_n - expected[i]).abs() < 1e-10,
            "actual={}, expected={}", frame.ports[i].traction_n, expected[i],
        );
        assert!((frame.ports[i].series_drive_dissipation_j - heat).abs() < 1e-14);
        assert_eq!(frame.ports[i].dissipation_j, 0.0);
        hair_storage += stored;
        hair_loss += heat;
    }
    let tail_storage = 0.5 * (g[0] * expected[0].powi(2)
        + 2.0 * g[1] * expected[0] * expected[1] + g[3] * expected[1].powi(2));
    assert!((frame.friction_residual_energy_j - tail_storage).abs() < 1e-14);
    assert_eq!(frame.friction_residual_energy_j, frame.friction_residual_loss_j);
    assert!((frame.friction_dissipation_j - hair_loss).abs() < 1e-14);
    let network_storage = joint.core.network.total_energy_j().unwrap();
    assert!((joint.total_energy_j().unwrap() - network_storage - hair_storage - tail_storage).abs() < 1e-14);
    assert!(frame.energy_residual_j.abs() <= frame.energy_tolerance_j);

    // A released interface must unload both stores rather than discard them.
    // The original series state and residual force carry the history through
    // reversal and release; numerical tail loss must never become hair heat.
    for i in 0..96 {
        let speed = if i < 32 { 0.02 } else { -0.03 };
        let normal = if i < 64 { 0.1 } else { 0.0 };
        let frame = joint.step(&[0.0, 0.0], &[
            FrictionDrive { speed_m_s: speed, normal_force_n: normal },
            FrictionDrive { speed_m_s: -speed, normal_force_n: normal },
        ]).unwrap();
        assert!(frame.energy_residual_j.abs() <= frame.energy_tolerance_j);
        assert!(frame.ports.iter().all(|p| p.series_drive_dissipation_j >= 0.0));
    }
    assert_eq!(joint.last_frame().unwrap().friction_residual_energy_j, 0.0);
}

#[test]
fn friction_residual_history_closes_work_through_drive_reversal_and_release() {
    let g = vec![2e-5, -5e-6, -5e-6, 4e-5];
    let mut joint = residual_system(g.clone());
    let mut old = [0.0;2];
    let mut numerical = 0.0;
    for step in 0..600 {
        let speed = if step < 200 {0.02} else {-0.03};
        let normal = if step < 400 {0.1} else {0.0};
        let drives = [FrictionDrive {speed_m_s:speed,normal_force_n:normal},
            FrictionDrive {speed_m_s:0.5*speed,normal_force_n:normal}];
        let before: Vec<f64> = joint.components().iter().map(|m|m.states()[0].displacement_m_sqrt_kg).collect();
        let f = joint.step(&[0.0,0.0], &drives).unwrap().clone();
        let force = [f.ports[0].traction_n,f.ports[1].traction_n];
        let delta = [force[0]-old[0],force[1]-old[1]];
        let energy = |x:[f64;2]|0.5*(g[0]*x[0]*x[0]+2.0*g[1]*x[0]*x[1]+g[3]*x[1]*x[1]);
        assert!((f.friction_residual_energy_j-energy(force)).abs()<1e-14);
        assert!((f.friction_residual_loss_j-energy(delta)).abs()<1e-14);
        assert!(f.energy_residual_j.abs()<=f.energy_tolerance_j);
        for i in 0..2 {
            let displacement = 100.0*(joint.components()[i].states()[0].displacement_m_sqrt_kg-before[i]);
            let slip = drives[i].speed_m_s*joint.sample_period_s()-displacement-g[2*i]*delta[0]-g[2*i+1]*delta[1];
            assert!((f.ports[i].slip_distance_m-slip).abs()<1e-13);
        }
        numerical += f.friction_residual_loss_j;
        old = force;
    }
    assert!(numerical>0.0 && joint.last_frame().unwrap().friction_residual_energy_j==0.0);
    let accepted=joint.last_frame().unwrap().clone();
    let energy=joint.total_energy_j().unwrap();
    let cancelled=CancelGate::new_clock_free();cancelled.request();
    assert!(joint.step_under_gate(&[0.0,0.0], &[FrictionDrive {speed_m_s:0.1,normal_force_n:1.0};2], &cancelled).is_err());
    assert_eq!(joint.last_frame(),Some(&accepted));
    assert_eq!(joint.total_energy_j().unwrap(),energy);
}

#[test]
fn friction_residual_refuses_nonpassive_matrices_and_moving_maps() {
    let gate=CancelGate::new_clock_free();
    for g in [vec![1e-5],vec![-1e-5,0.0,0.0,1e-5],vec![1e-5,2e-5,2e-5,1e-5],
        vec![1e-5,0.0,1e-6,1e-5],vec![f64::NAN,0.0,0.0,1e-5]] {
        let joint=system(FrictionLaw::Coulomb {static_mu:0.8,kinetic_mu:0.4});
        let maps=joint.points.iter().map(|p|surfaces::geometry::FrictionGeometry {
            left:p.port.left.clone(),right:p.port.right.clone(),
        }).collect();
        assert!(joint.with_friction_residual_ports(maps,g,&gate).is_err());
    }
    let joint=residual_system(vec![1e-5,0.0,0.0,1e-5]);
    assert!(joint.validate_friction_geometry_config(surfaces::geometry::FrictionGeometryConfig {
        max_update_terms:1_000_000,
    }).is_err());
}

// ----- Series compliant drive (bow-hair compliance, M4.4-W2) -----

fn stribeck() -> FrictionLaw {
    FrictionLaw::Stribeck {
        static_mu: 1.2,
        kinetic_mu: 0.35,
        characteristic_speed: 0.05,
        viscous_per_speed: 0.0,
    }
}
fn two_drives() -> [FrictionDrive; 2] {
    [
        FrictionDrive {
            speed_m_s: 0.2,
            normal_force_n: 1.0,
        },
        FrictionDrive {
            speed_m_s: -0.15,
            normal_force_n: 1.0,
        },
    ]
}

#[test]
fn g3_soft_series_drive_shifts_the_motion_and_keeps_the_energy_ledger() {
    // A soft, damped hair changes the motion relative to the rigid drive, yet
    // every joint step still closes the energy balance: the series spring energy
    // and the dashpot loss are both in the census, so the residual stays within
    // the frame's own tolerance (a step that did not balance would refuse).
    let gate = CancelGate::new_clock_free();
    let mut soft = system(stribeck())
        .with_series_compliant_drives(vec![(0, 2.0e4, 8.0), (1, 2.0e4, 8.0)], &gate)
        .unwrap();
    let mut rigid = system(stribeck());
    let drives = two_drives();
    let mut differed = false;
    for _ in 0..2_000 {
        let s = soft.step(&[0.0, 0.0], &drives).unwrap().clone();
        let r = rigid.step(&[0.0, 0.0], &drives).unwrap().clone();
        assert!(
            s.energy_residual_j.abs() <= s.energy_tolerance_j,
            "soft-drive energy residual {} exceeds tolerance {}",
            s.energy_residual_j,
            s.energy_tolerance_j
        );
        for i in 0..2 {
            if (s.ports[i].traction_n - r.ports[i].traction_n).abs()
                > 1e-4 * r.ports[i].traction_n.abs().max(1.0)
            {
                differed = true;
            }
        }
    }
    assert!(
        differed,
        "a soft hair must change the motion vs the rigid drive"
    );
}

#[test]
fn g3b_undamped_soft_series_drive_balances_with_spring_energy_only() {
    // Undamped hair: no dashpot loss, so the balance rests on the series spring
    // energy alone being accounted in the ledger.
    let gate = CancelGate::new_clock_free();
    let mut soft = system(stribeck())
        .with_series_compliant_drives(vec![(0, 1.0e4, 0.0), (1, 1.0e4, 0.0)], &gate)
        .unwrap();
    let drives = two_drives();
    for _ in 0..1_500 {
        let s = soft.step(&[0.0, 0.0], &drives).unwrap().clone();
        assert!(s.energy_residual_j.abs() <= s.energy_tolerance_j);
    }
}

#[test]
fn g4_series_drive_binding_refusals() {
    let gate = CancelGate::new_clock_free();
    // Unknown port.
    assert!(
        system(stribeck())
            .with_series_compliant_drives(vec![(9, 1.0e5, 1.0)], &gate)
            .is_err()
    );
    // Two bindings on one port.
    assert!(
        system(stribeck())
            .with_series_compliant_drives(vec![(0, 1.0e5, 1.0), (0, 1.0e5, 1.0)], &gate)
            .is_err()
    );
    // Non-physical stiffness.
    assert!(
        system(stribeck())
            .with_series_compliant_drives(vec![(0, -1.0, 1.0)], &gate)
            .is_err()
    );
    // After a sample has been rendered.
    let mut rendered = system(stribeck());
    rendered.step(&[0.0, 0.0], &two_drives()).unwrap();
    assert!(
        rendered
            .with_series_compliant_drives(vec![(0, 1.0e5, 1.0)], &gate)
            .is_err()
    );
}

#[test]
fn g4b_a_series_drive_on_one_port_keeps_the_whole_bank_on_the_displacement_line() {
    // Nothing mixes. The dry port beside the hair takes origin's line with it:
    // it carries no end slip, and its stuck steps close the step's displacement,
    // which a plain bank's endpoint stick does not.
    let gate = CancelGate::new_clock_free();
    let tolerance = config().sticking_tolerance_m;
    let mut plain = system(stribeck());
    let mut hair = system(stribeck())
        .with_series_compliant_drives(vec![(0, 1.0e5, 1.0)], &gate)
        .unwrap();
    let (mut plain_moved, mut hair_stuck) = (0, 0);
    for _ in 0..2_000 {
        let frame = plain.step(&[0.0, 0.0], &two_drives()).unwrap().clone();
        assert!(frame.ports.iter().all(|port| port.end_slip_speed_m_s.is_some()));
        let dry = &frame.ports[1];
        if dry.regime == ModalFrictionRegime::Sticking && dry.slip_distance_m.abs() > tolerance {
            plain_moved += 1;
        }
        let frame = hair.step(&[0.0, 0.0], &two_drives()).unwrap().clone();
        assert!(frame.ports.iter().all(|port| port.end_slip_speed_m_s.is_none()));
        let dry = &frame.ports[1];
        if dry.regime == ModalFrictionRegime::Sticking {
            hair_stuck += 1;
            assert!(dry.slip_distance_m.abs() <= tolerance);
        }
    }
    assert!(plain_moved > 0 && hair_stuck > 0, "plain moved {plain_moved}, hair stuck {hair_stuck}");
}

/// fs-contact's own Mindlin source (tests/source_mindlin.rs): the point-contact
/// cards plus an ordered-interface Coulomb claim, resolved at 20 um indentation.
fn mindlin_source() -> fs_contact::interface_binding::mindlin::SourceMindlinContact {
    use fs_contact::interface_binding::*;
    use fs_contact::normal_patch::source::{PointContactGeometry, SourcePointContact};
    use fs_evidence::ValidityDomain;
    use fs_matdb::{InterfaceSystemCard, InterpolationPolicy, PropertyClaim, PropertyKey,
        PropertyValue, Provenance, UncertaintyModel};
    use fs_material::state_point::{MaterialPropertySelection, ScalarAdmissibility,
        ScalarPropertyRequirement, resolve_interface_state_point, resolve_isotropic_solid_state_point};
    use fs_qty::Dims;
    const MU: &str = "local-coulomb-coefficient";
    let a = point_fixture::solid("Mindlin-A", 1000.0, 1e7);
    let b = point_fixture::solid("Mindlin-B", 2000.0, 2e7);
    let original = point_fixture::bind(&a, &b, None, 0.0);
    let card = original.normal_state().elastic().interface().card();
    let mut claims = card.claims().clone();
    claims.insert_claim(PropertyClaim {
        key: PropertyKey::new(MU, Dims::NONE),
        value: PropertyValue::Scalar { value: 0.6, dims: Dims::NONE },
        validity: ValidityDomain::unconstrained().with("T", 280.0, 320.0),
        uncertainty: UncertaintyModel::Unstated,
        interpolation: InterpolationPolicy::ConstantWithinValidity,
        observations: vec![],
        provenance: Provenance { source: "synthetic ordered-interface coefficient".into(),
            license: "CC0-1.0".into(), artifact: None },
    }).unwrap();
    let card = InterfaceSystemCard::assemble(card.surface_a().clone(), card.surface_b().clone(),
        card.context().clone(), claims, card.models().to_vec()).unwrap();
    let point = point_fixture::query();
    let selection = MaterialPropertySelection::SingleClaimOnly;
    let sa = resolve_isotropic_solid_state_point(&a, &point, selection.clone()).unwrap();
    let sb = resolve_isotropic_solid_state_point(&b, &point, selection.clone()).unwrap();
    let dry = bind_dry_interface_system_card(&card, fs_tribo::InputAuthority::SyntheticFixture).unwrap();
    let elastic = bind_isotropic_elastic_interface(&dry, &sa, &sb).unwrap();
    let interface = resolve_interface_state_point(&card, &point, &[ScalarPropertyRequirement::try_new(
        ADHESION_ENERGY_PROPERTY, ADHESION_ENERGY_DIMS, ScalarAdmissibility::NonNegative).unwrap()],
        selection.clone()).unwrap();
    let state = bind_normal_interface_state(&elastic, &interface).unwrap();
    let model = bind_normal_contact_model(&state, NormalContactModelSelection::SingleSupported).unwrap();
    let normal = SourcePointContact::new(model,
        PointContactGeometry::SpherePlane { effective_radius_m: 0.1 }, point_fixture::envelope()).unwrap();
    fs_contact::interface_binding::mindlin::SourceMindlinContact::resolve(normal, 2e-5,
        ScalarPropertyRequirement::try_new(MU, Dims::NONE, ScalarAdmissibility::NonNegative).unwrap(),
        selection, 64).unwrap()
}

#[test]
fn g4c_a_mindlin_contact_on_one_port_keeps_the_whole_bank_on_the_displacement_line() {
    // MagentaBadger 10663: a Mindlin contact on any port keeps the bank on the
    // displacement line, as a shear layer does. The same two ports without it
    // take the endpoint line. The cost: the dry port beside the contact keeps
    // that line's period-2 traction alternation.
    let gate = CancelGate::new_clock_free();
    let mut plain = system(stribeck());
    let mut contact = system(stribeck())
        .with_material_mindlin_contacts(vec![(0, mindlin_source())], &gate)
        .unwrap();
    // The Mindlin port prescribes no normal load: its Hertz preload is the
    // source's own. The dry port is driven as in g4b.
    let drives = [
        FrictionDrive { speed_m_s: 1e-3, normal_force_n: 0.0 },
        two_drives()[1],
    ];
    for _ in 0..32 {
        let frame = plain.step(&[0.0, 0.0], &drives).unwrap();
        assert!(frame.ports.iter().all(|port| port.end_slip_speed_m_s.is_some()));
        let frame = contact.step(&[0.0, 0.0], &drives).unwrap();
        assert!(frame.ports[0].mindlin.is_some());
        assert!(frame.ports.iter().all(|port| port.end_slip_speed_m_s.is_none()));
    }
}

// A friction port that misses at its ACTUAL endpoint (MagentaBadger 16225; the
// stops' pexfp.299 pattern, extended to ports). The sweep stops at the first sweep
// whose ports pass the per-port test, so a prediction can sit at the edge of the
// tolerance; the endpoint's slip is rounded along another path, and the
// hyperbolic law's slope (about 2e5 N/m on a bow station) turns a few ulps of slip
// into a force residual of the size of the tolerance. Gauntlet: G0 (the staging
// check keeps the unchanged tolerance; a second miss refuses), G3 (a step that
// passes the first time is unchanged).
fn hyperbolic() -> FrictionLaw {
    FrictionLaw::Hyperbolic {
        static_mu: 1.2,
        kinetic_mu: 0.35,
        characteristic_speed: 0.02,
    }
}
// Port 0 driven fast enough to slide on the first step (at 0.2 m/s the light mode sticks:
// it needs 0.96 N against a 1.2 N cone), so a slip error at its staging check is a
// force-law miss and not a sticking-tolerance miss.
fn sliding_drives() -> [FrictionDrive; 2] {
    [
        FrictionDrive { speed_m_s: 1.0, normal_force_n: 1.0 },
        FrictionDrive { speed_m_s: -0.15, normal_force_n: 1.0 },
    ]
}

#[test]
fn the_per_port_test_at_half_the_tolerance_refuses_what_the_full_tolerance_accepts() {
    let law = hyperbolic();
    let mut system = system(law.clone());
    let drives = two_drives();
    let dt = system.sample_period_s();
    // Port 0 slides at 0.05 m/s with a traction 0.9 of its tolerance off the law.
    let speed = 0.05;
    let expected = law.kinetic_coefficient(speed).unwrap() * drives[0].normal_force_n;
    let cfg = system.points[0].config;
    let residual = 0.9 * (cfg.force_absolute_tolerance_n + cfg.force_relative_tolerance * expected)
        / (1.0 - 0.9 * cfg.force_relative_tolerance);
    let traction = expected + residual;
    let tolerance = scalar::force_tolerance(cfg, traction, expected).unwrap();
    assert!(
        (residual / tolerance - 0.9).abs() < 1e-6,
        "seeded {}",
        residual / tolerance
    );
    system.tractions[0] = traction;
    system.regimes[0] = ModalFrictionRegime::Sliding;
    let line0: f64 = system.line(0)[0];
    system.free_slip[0] = speed * dt + line0 * traction;
    assert!(system.first_port_failure(&drives, None).unwrap().is_none());
    system.port_headroom = true;
    let failure = system.first_port_failure(&drives, None).unwrap();
    match failure {
        Some(ModalFrictionError::Network(ModalCouplingError::ContactSolve {
            residual_n,
            tolerance_n,
            ..
        })) => {
            assert!((tolerance_n / (0.5 * tolerance) - 1.0).abs() < 1e-6, "{tolerance_n}");
            assert!(residual_n.abs() > tolerance_n);
        }
        other => panic!("expected the half-tolerance refusal, got {other:?}"),
    }
}

#[test]
fn a_port_that_misses_at_its_actual_endpoint_is_solved_again_with_headroom_and_passes() {
    let drives = sliding_drives();
    let probe = system(hyperbolic()).step(&[0.0, 0.0], &drives).unwrap().ports[0].regime;
    assert_eq!(probe, ModalFrictionRegime::Sliding, "the planted miss needs a sliding port");
    let mut system = system(hyperbolic());
    // A slip error of 1e-12 m at port 0's staging check moves its residual by about
    // 9e-10 N (slope N mu' / dt) against a tolerance of about 4e-11 N: a miss at the actual endpoint.
    system.staging_slip_nudges = vec![1e-12];
    let frame = system.step(&[0.0, 0.0], &drives).unwrap().clone();
    assert_eq!(frame.ports[0].regime, ModalFrictionRegime::Sliding);
    assert_eq!(frame.port_resolves, 1);
    assert_eq!(frame.obstacle_resolves, 0);
    assert_eq!(system.port_resolves(), 1);
    assert!(system.staging_slip_nudges.is_empty());
    assert!(!system.port_headroom && !system.port_endpoint_missed);
    // The accepted step passes the UNCHANGED tolerance at its actual endpoint.
    let port = &frame.ports[0];
    let tolerance = scalar::force_tolerance(system.points[0].config, port.traction_n,
        port.traction_n - port.constitutive_residual_n).unwrap();
    assert!(port.constitutive_residual_n.abs() <= tolerance);
    // A step that passes the first time is not re-solved and is not counted.
    let frame = system.step(&[0.0, 0.0], &drives).unwrap();
    assert_eq!(frame.port_resolves, 0);
    assert_eq!(system.port_resolves(), 1);
    assert_eq!(system.samples_rendered(), 2);
}

#[test]
fn a_port_that_misses_again_after_the_headroom_re_solve_still_refuses() {
    let drives = sliding_drives();
    let mut system = system(hyperbolic());
    system.staging_slip_nudges = vec![1e-12, 1e-12];
    let error = system.step(&[0.0, 0.0], &drives).unwrap_err();
    assert!(
        matches!(error, ModalFrictionError::Network(ModalCouplingError::ContactSolve { .. })),
        "{error:?}"
    );
    // Today's refusal text, with the friction network's prefix.
    assert!(error.to_string().contains("modal contact residual"), "{error}");
    // The refusal publishes nothing, leaves no flag behind, and the step can be retried.
    assert_eq!(system.samples_rendered(), 0);
    assert_eq!(system.port_resolves(), 0);
    assert!(system.staging_slip_nudges.is_empty());
    assert!(!system.port_headroom && !system.port_endpoint_missed);
    let frame = system.step(&[0.0, 0.0], &drives).unwrap();
    assert_eq!(frame.port_resolves, 0);
    assert_eq!(system.samples_rendered(), 1);
}

// A STUCK port that misses at its actual endpoint (MagentaBadger 4967/4988). The
// sweep accepts a stuck port's predicted slip anywhere up to the sticking bound,
// and the slip of the stepped state, rounded along another path, can then pass
// that bound by round-off: YellowDog's bass A1 page refused 1.3e-19 m past
// 1e-12 m. A stuck port therefore gets the same one re-solve as a sliding one,
// with the per-port slip test at half the bound. The staging check keeps the
// unchanged bound, and a second miss refuses. Port 0 sticks under `two_drives`
// (0.2 m/s: 0.96 N against a 1.2 N cone).

#[test]
fn the_per_port_stick_test_at_half_the_bound_refuses_what_the_full_bound_accepts() {
    let mut system = system(hyperbolic());
    let drives = two_drives();
    let bound = system.points[0].config.sticking_tolerance_m;
    // Port 0 held stuck with a predicted slip 0.9 of the bound.
    let traction = 0.5;
    system.tractions[0] = traction;
    system.regimes[0] = ModalFrictionRegime::Sticking;
    let line0: f64 = system.line(0)[0];
    system.free_slip[0] = 0.9 * bound + line0 * traction;
    let seeded = system.free_slip[0] - line0 * traction;
    assert!((seeded / bound - 0.9).abs() < 1e-6, "seeded {}", seeded / bound);
    assert!(system.first_port_failure(&drives, None).unwrap().is_none());
    system.port_headroom = true;
    match system.first_port_failure(&drives, None).unwrap() {
        Some(ModalFrictionError::Sticking { residual_m, tolerance_m }) => {
            assert_eq!(tolerance_m, 0.5 * bound);
            assert!(residual_m.abs() > tolerance_m);
        }
        other => panic!("expected the half-bound stick refusal, got {other:?}"),
    }
}

#[test]
fn a_stuck_port_that_misses_at_its_actual_endpoint_is_solved_again_with_headroom_and_passes() {
    let drives = two_drives();
    let probe = system(hyperbolic()).step(&[0.0, 0.0], &drives).unwrap().ports[0].regime;
    assert_eq!(probe, ModalFrictionRegime::Sticking, "the planted miss needs a stuck port");
    let mut system = system(hyperbolic());
    let bound = system.points[0].config.sticking_tolerance_m;
    // A slip error of twice the bound at port 0's staging check: a stick miss at the actual endpoint.
    system.staging_slip_nudges = vec![2.0 * bound];
    let frame = system.step(&[0.0, 0.0], &drives)
        .unwrap_or_else(|error| panic!("the planted stick miss refused: {error}")).clone();
    assert_eq!(frame.ports[0].regime, ModalFrictionRegime::Sticking);
    assert_eq!(frame.port_resolves, 1);
    assert_eq!(frame.obstacle_resolves, 0);
    assert_eq!(system.port_resolves(), 1);
    assert!(system.staging_slip_nudges.is_empty());
    assert!(!system.port_headroom && !system.port_endpoint_missed);
    // The accepted stick passes the UNCHANGED bound at its actual endpoint (a first
    // step carries no creep, so its line slip is its end slip).
    let end_slip = frame.ports[0].end_slip_speed_m_s.unwrap() * system.sample_period_s();
    assert!(end_slip.abs() <= bound, "{end_slip}");
    // A step that passes the first time is not re-solved and is not counted.
    let frame = system.step(&[0.0, 0.0], &drives).unwrap();
    assert_eq!(frame.port_resolves, 0);
    assert_eq!(system.port_resolves(), 1);
    assert_eq!(system.samples_rendered(), 2);
}

#[test]
fn a_stuck_port_that_misses_again_after_the_headroom_re_solve_still_refuses() {
    let drives = two_drives();
    let mut system = system(hyperbolic());
    let bound = system.points[0].config.sticking_tolerance_m;
    system.staging_slip_nudges = vec![2.0 * bound, 2.0 * bound];
    let error = system.step(&[0.0, 0.0], &drives).unwrap_err();
    // Today's refusal, against the unchanged bound.
    match &error {
        ModalFrictionError::Sticking { tolerance_m, .. } => assert_eq!(*tolerance_m, bound),
        other => panic!("expected the stick refusal, got {other:?}"),
    }
    assert!(error.to_string().contains("sticking mismatch"), "{error}");
    // The refusal publishes nothing, leaves no flag behind, and the step can be retried.
    assert_eq!(system.samples_rendered(), 0);
    assert_eq!(system.port_resolves(), 0);
    assert!(system.staging_slip_nudges.is_empty());
    assert!(!system.port_headroom && !system.port_endpoint_missed);
    let frame = system.step(&[0.0, 0.0], &drives).unwrap();
    assert_eq!(frame.port_resolves, 0);
    assert_eq!(system.samples_rendered(), 1);
}
