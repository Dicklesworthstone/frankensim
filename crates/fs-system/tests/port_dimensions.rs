//! G0/G3: `fs-qty` dimensional admission on executable ports and connections,
//! while hot-path runtime stepping keeps plain `f64` slices.

use core::num::NonZeroUsize;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cancelled, Cx, ExecMode, StreamKey};
use fs_ports::component::{
    Class, Component, ContractViolation, DualityMetric, PortRole, PortSpec, PowerDimensions,
    Proposal, Receipt,
};
use fs_ports::{PortKind, StableId};
use fs_qty::{Area, Dims, Force, Length, Power, Pressure, Temperature, Velocity, Volume};
use fs_system::{AdmissionError, SystemBuilder};

fn id(name: &str) -> StableId {
    StableId::new(name).expect("valid id")
}

fn width(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).expect("positive width")
}

fn run_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let key = StreamKey {
            seed: 42,
            kernel_id: 7,
            tile: 0,
            iteration: 0,
        };
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        f(&cx)
    })
}

/// Signal emitter with declared `fs-qty` dimensions.
struct SignalSensor {
    value: f64,
    ports: [PortSpec; 1],
}

impl Component for SignalSensor {
    type State = f64;
    type Error = Cancelled;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::ExactLinear
    }

    fn stored_energy_j(&self, _state: &Self::State) -> Result<f64, Self::Error> {
        Ok(0.0)
    }

    fn propose(
        &self,
        _old: &Self::State,
        _dt_s: f64,
        _inputs: &[f64],
        new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        cx.checkpoint()?;
        *new = self.value;
        outputs[0] = self.value;
        Ok(Proposal::Step(Receipt::lossless(0.0, 0.0)))
    }
}

/// Signal sink recording the received scalar signal.
struct SignalController {
    ports: [PortSpec; 1],
}

impl Component for SignalController {
    type State = f64;
    type Error = Cancelled;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::ExactLinear
    }

    fn stored_energy_j(&self, _state: &Self::State) -> Result<f64, Self::Error> {
        Ok(0.0)
    }

    fn propose(
        &self,
        _old: &Self::State,
        _dt_s: f64,
        inputs: &[f64],
        new: &mut Self::State,
        _outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        cx.checkpoint()?;
        *new = inputs[0];
        Ok(Proposal::Step(Receipt::lossless(0.0, 0.0)))
    }
}

/// Surface inertia with areal mass density `sigma` and trace mass metric `M` [m^2].
struct TractionInertia {
    sigma: f64,
    metric: [f64; 4],
    ports: [PortSpec; 1],
}

impl Component for TractionInertia {
    type State = [f64; 2];
    type Error = Cancelled;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::ExactLinear
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        let m = self.metric;
        let q = state[0] * (m[0] * state[0] + m[1] * state[1])
            + state[1] * (m[2] * state[0] + m[3] * state[1]);
        Ok(0.5 * self.sigma * q)
    }

    fn propose(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        cx.checkpoint()?;
        let dv = [dt_s * inputs[0] / self.sigma, dt_s * inputs[1] / self.sigma];
        *new = [old[0] + dv[0], old[1] + dv[1]];
        let mean = [0.5 * (old[0] + new[0]), 0.5 * (old[1] + new[1])];
        outputs.copy_from_slice(&mean);
        let stored_change = self.stored_energy_j(new)? - self.stored_energy_j(old)?;
        let tol = 64.0
            * f64::EPSILON
            * (self.stored_energy_j(old)? + self.stored_energy_j(new)? + stored_change.abs());
        Ok(Proposal::Step(Receipt::lossless(stored_change, tol)))
    }
}

/// Elastic surface returning traction `t = -k * u` (`FlowIn` receives velocity).
struct TractionSpring {
    stiffness: f64,
    metric: [f64; 4],
    ports: [PortSpec; 1],
}

impl Component for TractionSpring {
    type State = [f64; 2];
    type Error = Cancelled;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::ExactLinear
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        let m = self.metric;
        let q = state[0] * (m[0] * state[0] + m[1] * state[1])
            + state[1] * (m[2] * state[0] + m[3] * state[1]);
        Ok(0.5 * self.stiffness * q)
    }

    fn propose(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        cx.checkpoint()?;
        *new = [old[0] + dt_s * inputs[0], old[1] + dt_s * inputs[1]];
        let mean_u = [0.5 * (old[0] + new[0]), 0.5 * (old[1] + new[1])];
        outputs[0] = self.stiffness * mean_u[0];
        outputs[1] = self.stiffness * mean_u[1];
        let stored_change = self.stored_energy_j(new)? - self.stored_energy_j(old)?;
        let tol = 64.0
            * f64::EPSILON
            * (self.stored_energy_j(old)? + self.stored_energy_j(new)? + stored_change.abs());
        Ok(Proposal::Step(Receipt::lossless(stored_change, tol)))
    }
}

/// Scalar 1-DOF linear inertia on a mechanical power port (`EffortIn`).
struct ScalarInertia {
    mass_kg: f64,
    ports: [PortSpec; 1],
}

impl Component for ScalarInertia {
    type State = f64;
    type Error = Cancelled;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::ExactLinear
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        Ok(0.5 * self.mass_kg * state * state)
    }

    fn propose(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        cx.checkpoint()?;
        *new = old + dt_s * inputs[0] / self.mass_kg;
        outputs[0] = 0.5 * (old + *new);
        let stored_change = self.stored_energy_j(new)? - self.stored_energy_j(old)?;
        let tol = 64.0
            * f64::EPSILON
            * (self.stored_energy_j(old)? + self.stored_energy_j(new)? + stored_change.abs());
        Ok(Proposal::Step(Receipt::lossless(stored_change, tol)))
    }
}

/// Scalar hydraulic accumulator (`FlowIn`: volume flow [m^3/s] -> pressure [Pa]).
struct HydraulicCompliance {
    bulk_stiffness_pa_per_m3: f64,
    ports: [PortSpec; 1],
}

impl Component for HydraulicCompliance {
    type State = f64;
    type Error = Cancelled;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::ExactLinear
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        Ok(0.5 * self.bulk_stiffness_pa_per_m3 * state * state)
    }

    fn propose(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        cx.checkpoint()?;
        *new = old + dt_s * inputs[0];
        outputs[0] = self.bulk_stiffness_pa_per_m3 * 0.5 * (old + *new);
        let stored_change = self.stored_energy_j(new)? - self.stored_energy_j(old)?;
        let tol = 64.0
            * f64::EPSILON
            * (self.stored_energy_j(old)? + self.stored_energy_j(new)? + stored_change.abs());
        Ok(Proposal::Step(Receipt::lossless(stored_change, tol)))
    }
}

#[test]
fn power_dimensions_enforces_watt_closure() {
    let traction = PowerDimensions::new(Pressure::DIMS, Velocity::DIMS, Area::DIMS)
        .expect("Pa * m^2 * m/s == W");
    assert_eq!(traction.effort(), Pressure::DIMS);
    assert_eq!(traction.flow(), Velocity::DIMS);
    assert_eq!(traction.metric(), Area::DIMS);

    // Force [N] * Length [m] * Velocity [m/s] == W*m != W -> refused.
    assert!(matches!(
        PowerDimensions::new(Force::DIMS, Velocity::DIMS, Length::DIMS),
        Err(ContractViolation::PortDimensions { .. })
    ));

    // Volumetric force density [N/m^3] * Volume [m^3] * Velocity [m/s] == W.
    let body_force_dims = Force::DIMS.checked_minus(Volume::DIMS).expect("N/m^3 dims");
    let volumetric = PowerDimensions::new(body_force_dims, Velocity::DIMS, Volume::DIMS)
        .expect("(N/m^3) * m^3 * (m/s) == W");
    assert_eq!(volumetric.metric(), Volume::DIMS);
}

#[test]
fn signal_ports_check_fs_qty_dimensions_at_admission() {
    // 1. Matching [K] -> [K] admits and delivers raw f64 at runtime.
    let mut b = SystemBuilder::new();
    let s = b
        .add(
            "temp_sensor",
            SignalSensor {
                value: 342.5,
                ports: [PortSpec::signal_out_with_dims(
                    id("out"),
                    width(1),
                    Temperature::DIMS,
                )],
            },
            0.0,
        )
        .expect("add sensor");
    let c = b
        .add(
            "temp_ctrl",
            SignalController {
                ports: [PortSpec::signal_in_with_dims(
                    id("in"),
                    width(1),
                    Temperature::DIMS,
                )],
            },
            0.0,
        )
        .expect("add ctrl");
    b.signal(b.port(s, "out").unwrap(), b.port(c, "in").unwrap())
        .expect("matching signal dims admitted");
    let mut sys = b.seal().expect("seal");
    run_cx(|cx| {
        sys.step(0.01, cx).expect("signal step");
    });
    assert_eq!(*sys.state::<f64>(c).expect("ctrl state"), 342.5);

    // 2. [K] -> [Pa] refused with AdmissionError::Dimensions.
    let mut bad = SystemBuilder::new();
    let s = bad
        .add(
            "temp_sensor",
            SignalSensor {
                value: 342.5,
                ports: [PortSpec::signal_out_with_dims(
                    id("out"),
                    width(1),
                    Temperature::DIMS,
                )],
            },
            0.0,
        )
        .unwrap();
    let c = bad
        .add(
            "press_ctrl",
            SignalController {
                ports: [PortSpec::signal_in_with_dims(
                    id("in"),
                    width(1),
                    Pressure::DIMS,
                )],
            },
            0.0,
        )
        .unwrap();
    assert!(matches!(
        bad.signal(bad.port(s, "out").unwrap(), bad.port(c, "in").unwrap()),
        Err(AdmissionError::Dimensions { .. })
    ));

    // 3. Typed [K] -> untyped signal refused (`None` is not a wildcard).
    let mut mixed = SystemBuilder::new();
    let s = mixed
        .add(
            "temp_sensor",
            SignalSensor {
                value: 342.5,
                ports: [PortSpec::signal_out_with_dims(
                    id("out"),
                    width(1),
                    Temperature::DIMS,
                )],
            },
            0.0,
        )
        .unwrap();
    let c = mixed
        .add(
            "raw_ctrl",
            SignalController {
                ports: [PortSpec::signal_in(id("in"), width(1))],
            },
            0.0,
        )
        .unwrap();
    assert!(matches!(
        mixed.signal(mixed.port(s, "out").unwrap(), mixed.port(c, "in").unwrap()),
        Err(AdmissionError::Dimensions { .. })
    ));
}

#[test]
fn field_ports_check_power_dimensions_and_conserve_energy() {
    let entries = [2.0, 0.5, 0.5, 1.5];
    let surface_dims =
        PowerDimensions::new(Pressure::DIMS, Velocity::DIMS, Area::DIMS).expect("surface dims");
    let body_force_dims = Force::DIMS.checked_minus(Volume::DIMS).unwrap();
    let volume_dims =
        PowerDimensions::new(body_force_dims, Velocity::DIMS, Volume::DIMS).expect("volume dims");

    // Matching surface traction ports admit and conserve energy to machine precision.
    let mut b = SystemBuilder::new();
    let m_a = DualityMetric::new(width(2), entries.to_vec()).unwrap();
    let m_b = DualityMetric::new(width(2), entries.to_vec()).unwrap();
    let inertia = b
        .add(
            "surface_inertia",
            TractionInertia {
                sigma: 2.5,
                metric: entries,
                ports: [PortSpec::field_power_with_dims(
                    id("p"),
                    PortKind::MechanicalForceVelocity,
                    PortRole::EffortIn,
                    m_a,
                    surface_dims,
                )
                .unwrap()],
            },
            [1.0, -0.5],
        )
        .unwrap();
    let spring = b
        .add(
            "surface_spring",
            TractionSpring {
                stiffness: 18.0,
                metric: entries,
                ports: [PortSpec::field_power_with_dims(
                    id("p"),
                    PortKind::MechanicalForceVelocity,
                    PortRole::FlowIn,
                    m_b,
                    surface_dims,
                )
                .unwrap()],
            },
            [0.2, 0.1],
        )
        .unwrap();
    b.bond(b.port(inertia, "p").unwrap(), b.port(spring, "p").unwrap())
        .expect("matching field power dims bond");
    let mut sys = b.seal().expect("seal");
    run_cx(|cx| {
        for _ in 0..5 {
            sys.step(0.01, cx).expect("field bond step");
        }
    });
    assert!(
        sys.ledger().energy_residual_j().abs() <= 1e-12,
        "residual={}",
        sys.ledger().energy_residual_j()
    );
    assert!(
        sys.ledger().connection_defect_j().abs() <= 1e-12,
        "connection defect={}",
        sys.ledger().connection_defect_j()
    );

    // Same PortKind and identical numeric matrix, but surface [m^2] vs volume [m^3]: refused!
    let mut mismatch = SystemBuilder::new();
    let m_a = DualityMetric::new(width(2), entries.to_vec()).unwrap();
    let m_b = DualityMetric::new(width(2), entries.to_vec()).unwrap();
    let a = mismatch
        .add(
            "surface_inertia",
            TractionInertia {
                sigma: 2.5,
                metric: entries,
                ports: [PortSpec::field_power_with_dims(
                    id("p"),
                    PortKind::MechanicalForceVelocity,
                    PortRole::EffortIn,
                    m_a,
                    surface_dims,
                )
                .unwrap()],
            },
            [1.0, -0.5],
        )
        .unwrap();
    let c = mismatch
        .add(
            "volume_spring",
            TractionSpring {
                stiffness: 18.0,
                metric: entries,
                ports: [PortSpec::field_power_with_dims(
                    id("p"),
                    PortKind::MechanicalForceVelocity,
                    PortRole::FlowIn,
                    m_b,
                    volume_dims,
                )
                .unwrap()],
            },
            [0.2, 0.1],
        )
        .unwrap();
    assert!(matches!(
        mismatch.bond(
            mismatch.port(a, "p").unwrap(),
            mismatch.port(c, "p").unwrap()
        ),
        Err(AdmissionError::Dimensions { .. })
    ));
}

#[test]
fn transformer_and_power_map_check_fs_qty_dimensions_at_admission() {
    // Piston transformer: mechanical (Force [N], Velocity [m/s]) <-> hydraulic (Pressure [Pa], Flow [m^3/s]).
    // F = A * p and Q = -A * v => ratio has Area::DIMS [m^2].
    let mut b = SystemBuilder::new();
    let piston = b
        .add(
            "piston",
            ScalarInertia {
                mass_kg: 4.0,
                ports: [PortSpec::power(
                    id("mech"),
                    PortKind::MechanicalForceVelocity,
                    PortRole::EffortIn,
                    width(1),
                )
                .unwrap()],
            },
            1.2,
        )
        .unwrap();
    let chamber = b
        .add(
            "chamber",
            HydraulicCompliance {
                bulk_stiffness_pa_per_m3: 1.0e6,
                ports: [PortSpec::power(
                    id("fluid"),
                    PortKind::FluidPressureFlux,
                    PortRole::FlowIn,
                    width(1),
                )
                .unwrap()],
            },
            2.0e-4,
        )
        .unwrap();
    let p_mech = b.port(piston, "mech").unwrap();
    let p_fluid = b.port(chamber, "fluid").unwrap();

    // Wrong dimensions refused without claiming the ports.
    assert!(matches!(
        b.transformer_with_dims(p_mech, p_fluid, 0.02, Length::DIMS),
        Err(AdmissionError::Dimensions { .. })
    ));
    assert!(matches!(
        b.transformer_with_dims(p_mech, p_fluid, 0.02, Dims::NONE),
        Err(AdmissionError::Dimensions { .. })
    ));

    // Exact piston area [m^2] admitted and conserves energy in raw f64 step.
    b.transformer_with_dims(p_mech, p_fluid, 0.02, Area::DIMS)
        .expect("piston area dims admitted");
    let mut sys = b.seal().expect("seal");
    run_cx(|cx| {
        for _ in 0..5 {
            sys.step(0.005, cx).expect("piston step");
        }
    });
    assert!(
        sys.ledger().energy_residual_j().abs() <= 1e-12,
        "piston residual={}",
        sys.ledger().energy_residual_j()
    );
    assert!(
        sys.ledger().connection_defect_j().abs() <= 1e-12,
        "piston defect={}",
        sys.ledger().connection_defect_j()
    );

    // Power map: 2-mode traction surface ([Pa], [m/s], metric [m^2]) -> scalar mechanical spring ([N], [m/s], metric [1]).
    // Velocity map P: [m/s] -> [m/s] is dimensionless (Dims::NONE); effort map M_a^-1 P^T F: [m^-2] * [1] * [N] = [Pa].
    let mut pm = SystemBuilder::new();
    let surface_dims =
        PowerDimensions::new(Pressure::DIMS, Velocity::DIMS, Area::DIMS).expect("surface dims");
    let entries = [2.0, 0.5, 0.5, 1.5];
    let surf = pm
        .add(
            "surf",
            TractionInertia {
                sigma: 2.0,
                metric: entries,
                ports: [PortSpec::field_power_with_dims(
                    id("p"),
                    PortKind::MechanicalForceVelocity,
                    PortRole::EffortIn,
                    DualityMetric::new(width(2), entries.to_vec()).unwrap(),
                    surface_dims,
                )
                .unwrap()],
            },
            [0.5, -0.25],
        )
        .unwrap();
    let rod = pm
        .add(
            "rod",
            HydraulicCompliance {
                bulk_stiffness_pa_per_m3: 25.0,
                ports: [PortSpec::power(
                    id("p"),
                    PortKind::MechanicalForceVelocity,
                    PortRole::FlowIn,
                    width(1),
                )
                .unwrap()],
            },
            0.1,
        )
        .unwrap();
    let p_surf = pm.port(surf, "p").unwrap();
    let p_rod = pm.port(rod, "p").unwrap();
    assert!(matches!(
        pm.power_map_with_dims(p_surf, p_rod, vec![0.6, 0.4], Area::DIMS),
        Err(AdmissionError::Dimensions { .. })
    ));
    pm.power_map_with_dims(p_surf, p_rod, vec![0.6, 0.4], Dims::NONE)
        .expect("dimensionless velocity projection admitted");
    let mut pm_sys = pm.seal().expect("seal power map");
    run_cx(|cx| {
        pm_sys.step(0.01, cx).expect("power map step");
    });
    assert!(
        pm_sys.ledger().energy_residual_j().abs() <= 1e-12,
        "power map residual={}",
        pm_sys.ledger().energy_residual_j()
    );
    assert!(
        pm_sys.ledger().connection_defect_j().abs() <= 1e-12,
        "power map defect={}",
        pm_sys.ledger().connection_defect_j()
    );
    let _ = Power::DIMS;
}
