//! Coupled kernel verification of `fs_airscrew::component::RotorComponent`
//! (bead `frankensim-rc-1109-root-3gc12.11.20.4`).

#![deny(unsafe_code)]

use core::f64::consts::PI;

use fs_airscrew::component::{RotorComponent, RotorInflowState};
use fs_airscrew::{BladeStation, Rotor, RotorInput};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ports::PortKind;
use fs_system::elements::{HeatCapacity, Mass, Motion};
use fs_system::{SolveConfig, SystemBuilder};

const RADIUS: f64 = 1.1;
const RHO: f64 = 1.225;
const T_AMB_K: f64 = 293.15;

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 1903,
                kernel_id: 204,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

/// Ideal constant-thrust 3-station `RotorInput` fixture producing exact thrust `target_thrust_n`
/// independently of `(v_i, omega)` so Carpenter–Fridovich hover startup follows the exact
/// closed-form `v_eq * tanh((2 rho A / m_a) * v_eq * t)` even while the coupled rotational
/// flywheel `Mass` physically decelerates under aerodynamic shaft torque `Q(v_i, omega)`.
struct ConstantThrustDisk {
    rotor: Rotor,
    target_thrust_n: f64,
    profile_cd: f64,
}

impl ConstantThrustDisk {
    fn new(target_thrust_n: f64, profile_cd: f64) -> Self {
        Self {
            rotor: Rotor {
                radius_m: RADIUS,
                n_blades: 2,
                camber_ratio: 0.0,
                stations: [(0.30, 0.10, 0.40), (0.55, 0.15, 0.40), (0.80, 0.12, 0.40)]
                    .map(|(r_over_r, chord_m, beta_rad)| BladeStation {
                        r_over_r,
                        chord_m,
                        beta_rad,
                    })
                    .to_vec(),
            },
            target_thrust_n,
            profile_cd,
        }
    }
}

impl RotorInput for ConstantThrustDisk {
    fn geometry(&self) -> &Rotor {
        &self.rotor
    }

    fn section_cl_cd(
        &self,
        station_index: usize,
        alpha_rad: f64,
        density_kg_m3: f64,
        relative_speed_mps: f64,
    ) -> Result<(f64, f64), fs_airscrew::SectionRefusal> {
        let station = &self.rotor.stations[station_index];
        let phi = station.beta_rad - alpha_rad;
        let low = if station_index == 0 {
            self.rotor.stations[0].r_over_r * 0.8
        } else {
            0.5 * (self.rotor.stations[station_index - 1].r_over_r + station.r_over_r)
        };
        let high = if station_index + 1 == self.rotor.stations.len() {
            1.0
        } else {
            0.5 * (station.r_over_r + self.rotor.stations[station_index + 1].r_over_r)
        };
        let width_m = (high - low) * self.rotor.radius_m;
        let per_station = self.target_thrust_n / (self.rotor.stations.len() as f64);
        let q = 0.5 * density_kg_m3 * relative_speed_mps * relative_speed_mps;
        let area = station.chord_m * width_m * f64::from(self.rotor.n_blades);
        let cd = self.profile_cd;
        let cl = (per_station / (q * area) + cd * phi.sin()) / phi.cos();
        Ok((cl, cd))
    }
}

#[test]
fn rotor_component_hover_tanh_order2_on_kernel_with_rotational_mass() {
    let k_mom = 2.0 * RHO * PI * RADIUS * RADIUS;
    let v_eq = 4.0_f64;
    let thrust = k_mom * v_eq * v_eq;
    let inertia_kg_m2 = 5.0_f64;
    let omega0 = 45.0_f64;
    let end_time = 0.2_f64;
    let m_a = (8.0 / 3.0) * RHO * RADIUS * RADIUS * RADIUS;
    let exact_vi = v_eq * (k_mom / m_a * v_eq * end_time).tanh();

    let mut errors = Vec::new();
    for count in [10_u32, 20, 40] {
        let dt = end_time / f64::from(count);
        let comp = RotorComponent::dynamic_inflow(ConstantThrustDisk::new(thrust, 0.012), RHO)
            .expect("disk component");
        let mut b = SystemBuilder::new();
        let shaft_mass = b
            .add(
                "flywheel",
                Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, inertia_kg_m2).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: omega0,
                },
            )
            .unwrap();
        let rotor = b.add("rotor", comp, RotorInflowState::new(0.0)).unwrap();
        let bath = b
            .add("ambient", HeatCapacity::new(1.0e5).unwrap(), T_AMB_K)
            .unwrap();

        let fp = b.port(shaft_mass, "p").unwrap();
        let rs = b.port(rotor, "shaft").unwrap();
        let rm = b.port(rotor, "mount").unwrap();
        let rw = b.port(rotor, "wind").unwrap();
        let rh = b.port(rotor, "heat").unwrap();
        let bh = b.port(bath, "heat").unwrap();

        b.bond(rs, fp).unwrap();
        b.bond(rh, bh).unwrap();
        b.boundary(rm, Box::new(|_, _, v| v[0] = 0.0)).unwrap();
        b.boundary(rw, Box::new(|_, _, v| v[0] = 0.0)).unwrap();

        let mut sys = b.seal().unwrap();
        let _ = sys.guess(rs, &[-omega0]);
        let _ = sys.guess(rh, &[T_AMB_K]);

        with_cx(|cx| {
            for _ in 0..count {
                sys.step(dt, cx).expect("coupled hover kernel step");
            }
        });

        let fw_state = sys.state::<Motion>(shaft_mass).unwrap();
        let rot_state = sys.state::<RotorInflowState>(rotor).unwrap();
        let bath_t = *sys.state::<f64>(bath).unwrap();
        assert!(
            fw_state.velocity_m_s < omega0 - 0.1,
            "flywheel must physically decelerate under aero torque: {}",
            fw_state.velocity_m_s
        );
        assert!(
            bath_t > T_AMB_K,
            "ambient bath must warm from induced + profile losses"
        );
        let dk_fw =
            0.5 * inertia_kg_m2 * (omega0 * omega0 - fw_state.velocity_m_s * fw_state.velocity_m_s);
        let de_wake = 0.5 * m_a * rot_state.induced_mps * rot_state.induced_mps;
        let de_bath = 1.0e5 * (bath_t - T_AMB_K);
        assert!(
            (dk_fw - de_wake - de_bath).abs() < 1.0e-8 * dk_fw,
            "coupled hover First Law mismatch: dk_fw={dk_fw} de_wake={de_wake} de_bath={de_bath}"
        );
        assert!(
            sys.ledger().energy_residual_j().abs() < 1.0e-8,
            "ledger energy residual: {}",
            sys.ledger().energy_residual_j()
        );
        errors.push((rot_state.induced_mps - exact_vi).abs());
    }
    let order = (errors[1] / errors[2]).log2();
    eprintln!("[3gc12.11.20.4-kernel] hover tanh errors={errors:?} observed_order={order:.6}");
    assert!(
        (order - 2.0).abs() < 0.05,
        "expected order ~2, got {order:.6}"
    );
}

#[test]
fn rotor_component_real_blade_spindown_closes_energy_on_kernel() {
    let rotor_geom = Rotor {
        radius_m: RADIUS,
        n_blades: 2,
        camber_ratio: 0.02,
        stations: [(0.30, 0.10, 0.60), (0.55, 0.15, 0.42), (0.80, 0.12, 0.32)]
            .map(|(r_over_r, chord_m, beta_rad)| BladeStation {
                r_over_r,
                chord_m,
                beta_rad,
            })
            .to_vec(),
    };
    let comp = RotorComponent::dynamic_inflow(rotor_geom, RHO).unwrap();
    let mut b = SystemBuilder::new();
    let fw = b
        .add(
            "flywheel",
            Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, 4.0).unwrap(),
            Motion {
                position_m: 0.0,
                velocity_m_s: 45.0,
            },
        )
        .unwrap();
    let rotor = b.add("rotor", comp, RotorInflowState::new(0.2)).unwrap();
    let bath = b
        .add("ambient", HeatCapacity::new(1.0e4).unwrap(), T_AMB_K)
        .unwrap();

    let fp = b.port(fw, "p").unwrap();
    let rs = b.port(rotor, "shaft").unwrap();
    let rm = b.port(rotor, "mount").unwrap();
    let rw = b.port(rotor, "wind").unwrap();
    let rh = b.port(rotor, "heat").unwrap();
    let bh = b.port(bath, "heat").unwrap();

    b.bond(rs, fp).unwrap();
    b.bond(rh, bh).unwrap();
    // Forward flight v_axial = 4.0 m/s (mount receives -4.0) + headwind v_wind = 2.0 m/s.
    b.boundary(rm, Box::new(|_, _, v| v[0] = -4.0)).unwrap();
    b.boundary(rw, Box::new(|_, _, v| v[0] = 2.0)).unwrap();

    let mut sys = b.seal().unwrap();
    let _ = sys.guess(rs, &[-45.0]);
    let _ = sys.guess(rh, &[T_AMB_K]);

    with_cx(|cx| {
        for _ in 0..20 {
            sys.step(0.01, cx).expect("forward-flight rotor step");
        }
    });

    let omega_end = sys.state::<Motion>(fw).unwrap().velocity_m_s;
    let vi_end = sys.state::<RotorInflowState>(rotor).unwrap().induced_mps;
    assert!(
        omega_end < 45.0 && omega_end > 20.0,
        "omega_end={omega_end}"
    );
    assert!(
        vi_end > 0.2,
        "wake inflow should spin up from 0.2 m/s, got {vi_end}"
    );
    assert!(
        sys.ledger().energy_residual_j().abs() < 1.0e-7,
        "forward-flight ledger residual: {}",
        sys.ledger().energy_residual_j()
    );
}

#[test]
fn stopped_real_rotor_windmills_from_rest_on_kernel_without_a_spin_seed() {
    let rotor_geom = Rotor {
        radius_m: RADIUS,
        n_blades: 2,
        camber_ratio: 0.02,
        stations: [(0.30, 0.10, 0.60), (0.55, 0.15, 0.42), (0.80, 0.12, 0.32)]
            .map(|(r_over_r, chord_m, beta_rad)| BladeStation {
                r_over_r,
                chord_m,
                beta_rad,
            })
            .to_vec(),
    };
    let comp = RotorComponent::dynamic_inflow(rotor_geom, RHO).unwrap();
    let apparent_mass = comp.inflow().apparent_mass_kg();
    let inertia = 4.0;
    let speed = 6.0;
    let dt = 0.01;
    let mut builder = SystemBuilder::new();
    let shaft = builder
        .add(
            "shaft",
            Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, inertia).unwrap(),
            Motion {
                position_m: 0.0,
                velocity_m_s: 0.0,
            },
        )
        .unwrap();
    let rotor = builder
        .add("rotor", comp, RotorInflowState::default())
        .unwrap();
    let shaft_port = builder.port(rotor, "shaft").unwrap();
    let loads_port = builder.port(rotor, "loads").unwrap();
    let heat_port = builder.port(rotor, "heat").unwrap();
    builder
        .bond(shaft_port, builder.port(shaft, "p").unwrap())
        .unwrap();
    for (port, value) in [("mount", -speed), ("wind", 0.0), ("heat", T_AMB_K)] {
        builder
            .boundary(
                builder.port(rotor, port).unwrap(),
                Box::new(move |_, _, values| values[0] = value),
            )
            .unwrap();
    }
    let mut system = builder.seal().unwrap();
    system.set_config(SolveConfig {
        absolute_tolerance: 1.0e-12,
        relative_tolerance: 1.0e-12,
        ..SolveConfig::default()
    });
    // The first smooth forward probe of -Omega crosses the refused reverse
    // branch. The kernel must recover with its opposite-side probe; neither
    // the accepted shaft state nor the Newton guess is given positive spin.
    assert!(system.guess(shaft_port, &[0.0]));
    let mut previous_omega = 0.0;
    let mut air_work_j = 0.0;
    let mut heat_j = 0.0;
    with_cx(|cx| {
        for _ in 0..8 {
            system
                .step(dt, cx)
                .expect("airflow must start a stopped rotor");
            let omega = system.state::<Motion>(shaft).unwrap().velocity_m_s;
            let loads = system.last_output(loads_port);
            assert!(loads[0] < 0.0 && loads[1] < 0.0);
            assert!(
                omega > previous_omega,
                "windmilling torque must accelerate the shaft"
            );
            assert!((inertia * (omega - previous_omega) + dt * loads[1]).abs() < 1.0e-10);
            air_work_j -= dt * loads[0] * speed;
            heat_j -= dt * system.last_output(heat_port)[0];
            previous_omega = omega;
        }
    });
    let induced = system.state::<RotorInflowState>(rotor).unwrap().induced_mps;
    assert!(induced < 0.0 && induced >= -0.4 * speed);
    let shaft_energy_j = 0.5 * inertia * previous_omega * previous_omega;
    let wake_energy_j = 0.5 * apparent_mass * induced * induced;
    assert!(shaft_energy_j > 0.0 && wake_energy_j > 0.0 && heat_j > 0.0);
    assert!(
        (air_work_j - shaft_energy_j - wake_energy_j - heat_j).abs() < 1.0e-9 * air_work_j.max(1.0),
        "air drag work must supply shaft/wake energy and heat"
    );
    assert!(system.ledger().energy_residual_j().abs() < 1.0e-9);
}
