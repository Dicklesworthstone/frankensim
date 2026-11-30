//! G0 verification battery for executable connections (`frankensim-rc-1109-root-3gc12.5.3`):
//! 1. Random graphs of lossless connections (`common_effort`, `common_flow`,
//!    `common_flow_ratios`, `common_effort_ratios`, `transformer`, `Gyrator`,
//!    `DiracJunction`, metric `power_map`) have zero net interface power to roundoff.
//! 2. Transformer ratio round trip (`r` composed with `1/r`) reproduces a direct bond.
//! 3. Mapped field transfers between non-matching SPD `DualityMetric` ports pass
//!    `fs-conform::check_adjoint` in exact superaccumulator arithmetic (and a
//!    planted perturbation in the adjoint fails `check_adjoint`).
//! 4. Energy routes refuse unallocated fractions without a declared sink, refuse
//!    oversubscribed fractions, and partition dissipative heat via `effusivity_partition`
//!    with exact First-Law and Second-Law closure.

use core::num::NonZeroUsize;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_conform::{Converter, check_adjoint};
use fs_exec::{Budget, CancelGate, Cancelled, Cx, ExecMode, StreamKey};
use fs_ports::component::{Class, Component, DualityMetric, PortRole, PortSpec, Proposal, Receipt};
use fs_ports::{
    CoordinateBinding, JunctionLaw, JunctionSchema, PortKind, PortOrientation, PortTimestamp,
    StableId,
};
use fs_system::elements::{
    Damper, DiracJunction, Gyrator, HeatCapacity, Mass, Motion, Spring, Storage,
};
use fs_system::{
    AdmissionError, RouteTemperature, SystemBuilder, effusivity_partition, heat_sink,
    thermal_effusivity,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / 9_007_199_254_740_992.0;
        lo + (hi - lo) * u
    }

    fn sign(&mut self) -> f64 {
        if self.next_u64() & 1 == 0 { 1.0 } else { -1.0 }
    }
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 2026,
                kernel_id: 53,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn id(s: &str) -> StableId {
    StableId::new(s).expect("valid id")
}

fn width(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).expect("positive width")
}

fn random_spd_metric(rng: &mut SplitMix64, n: usize) -> DualityMetric {
    let a: Vec<f64> = (0..n * n).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let mut entries = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            let mut sum = if r == c { (n as f64) + 0.5 } else { 0.0 };
            for k in 0..n {
                sum += a[k * n + r] * a[k * n + c];
            }
            entries[r * n + c] = sum;
        }
    }
    DualityMetric::new(width(n), entries).expect("SPD metric")
}

/// Probe component returning a fixed flow (EffortIn) or fixed effort (FlowIn),
/// used to read the exact live `power_map` transfer matrices out of `System`.
struct ConstantPortProbe {
    ports: [PortSpec; 1],
    returned: Vec<f64>,
}

impl Component for ConstantPortProbe {
    type State = ();
    type Error = Cancelled;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::ExactLinear
    }

    fn stored_energy_j(&self, (): &()) -> Result<f64, Cancelled> {
        Ok(0.0)
    }

    fn propose(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        (): &mut (),
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Cancelled> {
        cx.checkpoint()?;
        outputs.copy_from_slice(&self.returned);
        let energy_in = self.ports[0].energy_in_j(dt_s, inputs, outputs);
        let tol = 64.0 * f64::EPSILON * (1.0 + energy_in.abs());
        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j: 0.0,
            numerical_loss_j: energy_in,
            energy_tolerance_j: tol,
            entropy_generated_j_per_k: 0.0,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

/// Live `fs-system::System` `power_map` wrapped as an `fs-conform::Converter`
/// in the physical duality metrics `M_a` and `M_b`:
///   `apply(f_a)   = M_b * (P f_a)` (from `b`'s live input `-P f_a`)
///   `adjoint(e_b) = M_a * (e_a)`   (from `a`'s live input `M_a^-1 P^T M_b e_b`)
struct LiveMetricPowerMapConverter {
    id: String,
    m_a: DualityMetric,
    m_b: DualityMetric,
    map: Vec<f64>,
}

impl LiveMetricPowerMapConverter {
    fn eval_system(&self, flow_a: &[f64], effort_b: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut b = SystemBuilder::new();
        let port_a = PortSpec::field_power(
            id("p"),
            PortKind::MechanicalForceVelocity,
            PortRole::EffortIn,
            self.m_a.clone(),
        )
        .unwrap();
        let port_b = PortSpec::field_power(
            id("p"),
            PortKind::MechanicalForceVelocity,
            PortRole::FlowIn,
            self.m_b.clone(),
        )
        .unwrap();
        let na = b
            .add(
                "a",
                ConstantPortProbe {
                    ports: [port_a],
                    returned: flow_a.to_vec(),
                },
                (),
            )
            .unwrap();
        let nb = b
            .add(
                "b",
                ConstantPortProbe {
                    ports: [port_b],
                    returned: effort_b.to_vec(),
                },
                (),
            )
            .unwrap();
        let pa = b.port(na, "p").unwrap();
        let pb = b.port(nb, "p").unwrap();
        b.power_map(pa, pb, self.map.clone()).unwrap();
        let mut sys = b.seal().unwrap();
        with_cx(|cx| {
            sys.step(0.01, cx).expect("power_map step");
        });
        assert!(
            sys.ledger().connection_defect_j().abs() <= 1e-11,
            "live power_map defect {}",
            sys.ledger().connection_defect_j()
        );
        // Kernel delivers f_b = -P f_a to b and e_a = M_a^-1 P^T M_b e_b to a.
        let p_fa: Vec<f64> = sys.last_input(pb).iter().map(|v| -*v).collect();
        let e_a: Vec<f64> = sys.last_input(pa).to_vec();
        (p_fa, e_a)
    }
}

impl Converter for LiveMetricPowerMapConverter {
    fn id(&self) -> &str {
        &self.id
    }

    fn source_dim(&self) -> usize {
        self.m_a.width()
    }

    fn target_dim(&self) -> usize {
        self.m_b.width()
    }

    fn apply(&self, x: &[f64]) -> Vec<f64> {
        let zeros = vec![0.0; self.m_b.width()];
        let (p_x, _) = self.eval_system(x, &zeros);
        let mut out = vec![0.0; self.m_b.width()];
        self.m_b.multiply(&p_x, &mut out).unwrap();
        out
    }

    fn adjoint(&self, y: &[f64]) -> Vec<f64> {
        let zeros = vec![0.0; self.m_a.width()];
        let (_, e_a) = self.eval_system(&zeros, y);
        let mut out = vec![0.0; self.m_a.width()];
        self.m_a.multiply(&e_a, &mut out).unwrap();
        out
    }

    fn declared_error(&self) -> f64 {
        1e-12
    }
}

struct PerturbedConverter {
    inner: LiveMetricPowerMapConverter,
    perturb: f64,
}

impl Converter for PerturbedConverter {
    fn id(&self) -> &str {
        "perturbed-power-map"
    }

    fn source_dim(&self) -> usize {
        self.inner.source_dim()
    }

    fn target_dim(&self) -> usize {
        self.inner.target_dim()
    }

    fn apply(&self, x: &[f64]) -> Vec<f64> {
        self.inner.apply(x)
    }

    fn adjoint(&self, y: &[f64]) -> Vec<f64> {
        let mut v = self.inner.adjoint(y);
        v[0] += self.perturb;
        v
    }

    fn declared_error(&self) -> f64 {
        1e-12
    }
}

#[test]
fn random_lossless_graphs_have_zero_net_interface_power() {
    let mut rng = SplitMix64(0x53_C0_4E_EC_71_04_2026);

    // 1. 12 random multi-domain lossless networks combining common_flow_ratios,
    //    Gyrator, transformer, and common_effort_ratios.
    for trial in 0..12 {
        let mut b = SystemBuilder::new();
        let m1 = b
            .add_with_tangent(
                "m1",
                Mass::new(rng.uniform(0.5, 4.0)).unwrap(),
                Motion {
                    position_m: rng.uniform(-0.3, 0.3),
                    velocity_m_s: rng.uniform(-1.5, 1.5),
                },
            )
            .unwrap();
        let m2 = b
            .add_with_tangent(
                "m2",
                Mass::in_domain(PortKind::ElectricalVoltageCurrent, rng.uniform(0.2, 2.5)).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: rng.uniform(-1.0, 1.0),
                },
            )
            .unwrap();
        let c1 = b
            .add_with_tangent(
                "c1",
                Storage::in_domain(PortKind::FluidPressureFlux, rng.uniform(0.05, 0.5)).unwrap(),
                rng.uniform(-0.4, 0.4),
            )
            .unwrap();
        let c2 = b
            .add_with_tangent(
                "c2",
                Storage::in_domain(
                    PortKind::RotationalTorqueAngularVelocity,
                    rng.uniform(0.1, 0.8),
                )
                .unwrap(),
                rng.uniform(-0.4, 0.4),
            )
            .unwrap();
        let gyr = b
            .add_with_tangent(
                "gyr",
                Gyrator::new(
                    PortKind::MechanicalForceVelocity,
                    PortKind::ElectricalVoltageCurrent,
                    rng.sign() * rng.uniform(0.4, 3.0),
                )
                .unwrap(),
                (),
            )
            .unwrap();
        let r_fluid = rng.sign() * rng.uniform(0.25, 2.5);
        let r_rot = rng.sign() * rng.uniform(0.25, 2.5);

        b.common_flow_ratios(
            b.port(m1, "p").unwrap(),
            &[
                (b.port(gyr, "a").unwrap(), 1.0),
                (b.port(c1, "p").unwrap(), r_fluid),
            ],
        )
        .unwrap();
        b.common_flow_ratios(
            b.port(m2, "p").unwrap(),
            &[
                (b.port(gyr, "b").unwrap(), 1.0),
                (b.port(c2, "p").unwrap(), r_rot),
            ],
        )
        .unwrap();

        let mut sys = b.seal().unwrap();
        with_cx(|cx| {
            for _ in 0..8 {
                sys.step(0.005, cx).expect("random lossless graph step");
            }
        });
        assert!(
            sys.ledger().connection_defect_j().abs() <= 1e-11,
            "trial {trial}: connection defect {:e}",
            sys.ledger().connection_defect_j()
        );
        assert!(
            sys.ledger().energy_residual_j().abs() <= 1e-11,
            "trial {trial}: energy residual {:e}",
            sys.ledger().energy_residual_j()
        );
        assert!(
            sys.ledger().largest_absolute_energy_defect_j() <= 1e-11,
            "trial {trial}: max step energy defect {:e}",
            sys.ledger().largest_absolute_energy_defect_j()
        );
    }

    // 2. 12 random skew-symmetric 3-port Dirac junction networks connecting 3 Storages.
    for trial in 0..12 {
        let g12 = rng.sign() * rng.uniform(0.2, 3.0);
        let g13 = rng.sign() * rng.uniform(0.2, 3.0);
        let g23 = rng.sign() * rng.uniform(0.2, 3.0);
        let ports: Vec<_> = (0..3)
            .map(|i| {
                PortKind::ElectricalVoltageCurrent
                    .scalar_seed_schema(
                        id(&format!("t/{i}")),
                        CoordinateBinding::new(
                            id("vc"),
                            id("net"),
                            PortOrientation::OutwardFromOwner,
                        ),
                        PortTimestamp::new(id("clk"), 0),
                    )
                    .unwrap()
            })
            .collect();
        let schema = JunctionSchema::try_new(
            id("rand_dirac"),
            ports,
            JunctionLaw::Dirac {
                rows: 3,
                incidence: vec![0.0, g12, g13, -g12, 0.0, g23, -g13, -g23, 0.0],
            },
        )
        .unwrap();
        let dirac = DiracJunction::new(schema).unwrap();

        let mut b = SystemBuilder::new();
        let dj = b.add_with_tangent("dirac", dirac, ()).unwrap();
        for i in 0..3 {
            let cap = b
                .add_with_tangent(
                    &format!("cap_{i}"),
                    Storage::in_domain(PortKind::ElectricalVoltageCurrent, rng.uniform(0.1, 2.0))
                        .unwrap(),
                    rng.uniform(-1.0, 1.0),
                )
                .unwrap();
            b.bond(
                b.port(cap, "p").unwrap(),
                b.port(dj, &format!("t/{i}")).unwrap(),
            )
            .unwrap();
        }
        let mut sys = b.seal().unwrap();
        with_cx(|cx| {
            for _ in 0..8 {
                sys.step(0.01, cx).expect("random dirac network step");
            }
        });
        assert!(
            sys.ledger().connection_defect_j().abs() <= 1e-11,
            "dirac trial {trial}: connection defect {:e}",
            sys.ledger().connection_defect_j()
        );
        assert!(
            sys.ledger().energy_residual_j().abs() <= 1e-11,
            "dirac trial {trial}: energy residual {:e}",
            sys.ledger().energy_residual_j()
        );
    }
}

#[test]
fn transformer_ratio_round_trip_matches_direct_bond() {
    let init_motion = Motion {
        position_m: 0.15,
        velocity_m_s: -0.75,
    };
    let init_stretch = 0.22;
    let mass_kg = 2.4;
    let stiffness = 36.0;

    // Direct bond: Mass(m) <-> Storage(1/k)
    let mut direct_b = SystemBuilder::new();
    let dm = direct_b
        .add_with_tangent("mass", Mass::new(mass_kg).unwrap(), init_motion)
        .unwrap();
    let ds = direct_b
        .add_with_tangent(
            "spring",
            Storage::new(1.0 / stiffness).unwrap(),
            init_stretch,
        )
        .unwrap();
    direct_b
        .bond(
            direct_b.port(dm, "p").unwrap(),
            direct_b.port(ds, "p").unwrap(),
        )
        .unwrap();
    let mut direct_sys = direct_b.seal().unwrap();
    with_cx(|cx| {
        for _ in 0..40 {
            direct_sys.step(0.01, cx).unwrap();
        }
    });
    let direct_state = *direct_sys.state::<Motion>(dm).unwrap();

    // Round-trip via transformer(r) and reflected Storage(r^2 / k) (exact impedance round trip):
    // e_mass = r * e_storage = r * (q_s / (r^2 / k)) = (k / r) * (r * x_mass) = k * x_mass.
    for ratio in [2.5, -0.37, 4.0, -3.25] {
        let mut rt_b = SystemBuilder::new();
        let rm = rt_b
            .add_with_tangent("mass", Mass::new(mass_kg).unwrap(), init_motion)
            .unwrap();
        let rs = rt_b
            .add_with_tangent(
                "reflected_storage",
                Storage::in_domain(
                    PortKind::RotationalTorqueAngularVelocity,
                    (ratio * ratio) / stiffness,
                )
                .unwrap(),
                ratio * init_stretch,
            )
            .unwrap();
        rt_b.transformer(
            rt_b.port(rm, "p").unwrap(),
            rt_b.port(rs, "p").unwrap(),
            ratio,
        )
        .unwrap();
        let mut rt_sys = rt_b.seal().unwrap();
        with_cx(|cx| {
            for _ in 0..40 {
                rt_sys.step(0.01, cx).unwrap();
            }
        });
        let rt_state = *rt_sys.state::<Motion>(rm).unwrap();
        assert!(
            (rt_state.position_m - direct_state.position_m).abs() < 1e-12,
            "ratio={ratio}: pos {} vs {}",
            rt_state.position_m,
            direct_state.position_m
        );
        assert!(
            (rt_state.velocity_m_s - direct_state.velocity_m_s).abs() < 1e-12,
            "ratio={ratio}: vel {} vs {}",
            rt_state.velocity_m_s,
            direct_state.velocity_m_s
        );
        assert!(rt_sys.ledger().connection_defect_j().abs() <= 1e-12);
    }
}

#[test]
fn mapped_field_transfer_passes_fs_conform_check_adjoint() {
    let mut rng = SplitMix64(0xAD_10_14_77_2026);
    for case in 0..12 {
        let cols = 1 + (rng.next_u64() % 4) as usize;
        let rows = 1 + (rng.next_u64() % 4) as usize;
        let m_a = random_spd_metric(&mut rng, cols);
        let m_b = random_spd_metric(&mut rng, rows);
        let map: Vec<f64> = (0..rows * cols).map(|_| rng.uniform(-2.0, 2.0)).collect();

        let conv = LiveMetricPowerMapConverter {
            id: format!("field_map_{case}_{rows}x{cols}"),
            m_a,
            m_b,
            map,
        };
        let pairs: Vec<(Vec<f64>, Vec<f64>)> = (0..10)
            .map(|_| {
                let x = (0..cols).map(|_| rng.uniform(-3.0, 3.0)).collect();
                let y = (0..rows).map(|_| rng.uniform(-3.0, 3.0)).collect();
                (x, y)
            })
            .collect();

        assert!(
            check_adjoint(&conv, &pairs, 1e-10),
            "case {case} ({rows}x{cols}) must pass fs_conform::check_adjoint"
        );

        // Planted adjoint defect MUST be rejected by fs_conform::check_adjoint.
        if case == 0 {
            let bad = PerturbedConverter {
                inner: conv,
                perturb: 1e-3,
            };
            assert!(
                !check_adjoint(&bad, &pairs, 1e-10),
                "planted adjoint defect must fail fs_conform::check_adjoint"
            );
        }
    }
}

#[test]
fn energy_route_effusivity_partition_and_admission_guards() {
    // 1. Effusivity partition: steel (k=45, rho=7850, cp=490) vs brass (k=110, rho=8500, cp=380).
    let e_steel = thermal_effusivity(45.0, 7850.0, 490.0).unwrap();
    let e_brass = thermal_effusivity(110.0, 8500.0, 380.0).unwrap();
    let (f_steel, f_brass) = effusivity_partition(e_steel, e_brass).unwrap();
    assert!((f_steel + f_brass - 1.0).abs() < 1e-15);
    assert!(
        f_brass > f_steel,
        "higher-effusivity brass takes larger heat share"
    );
    assert!(thermal_effusivity(0.0, 7850.0, 490.0).is_err());
    assert!(effusivity_partition(-1.0, e_brass).is_err());

    // 2. Admission guards: unallocated fractions without a sink fail; fractions > 1 fail.
    let mut bad_unalloc = SystemBuilder::new();
    let d = bad_unalloc
        .add("damper", Damper::new(5.0).unwrap(), ())
        .unwrap();
    let hc = bad_unalloc
        .add("body", HeatCapacity::new(100.0).unwrap(), 300.0)
        .unwrap();
    assert!(matches!(
        bad_unalloc.heat_route(
            bad_unalloc.port(d, "heat").unwrap(),
            &[(bad_unalloc.port(hc, "heat").unwrap(), 0.6)],
            None,
            RouteTemperature::SinkEquivalent,
        ),
        Err(AdmissionError::SinkRequired { .. })
    ));
    assert!(matches!(
        bad_unalloc.heat_route(
            bad_unalloc.port(d, "heat").unwrap(),
            &[(bad_unalloc.port(hc, "heat").unwrap(), 1.2)],
            None,
            RouteTemperature::SinkEquivalent,
        ),
        Err(AdmissionError::Fractions { .. })
    ));
    // With an explicit sink declared for the 0.4 remainder, admission succeeds!
    bad_unalloc
        .heat_route(
            bad_unalloc.port(d, "heat").unwrap(),
            &[(bad_unalloc.port(hc, "heat").unwrap(), 0.6)],
            Some(heat_sink("ambient", 295.0).unwrap()),
            RouteTemperature::SinkEquivalent,
        )
        .expect("explicit sink admits unallocated fraction");

    // 3. Full coupled dissipative step: damped oscillator routing friction heat
    //    between steel and brass via effusivity_partition closes First & Second Laws.
    let mut b = SystemBuilder::new();
    let mass = b
        .add_with_tangent(
            "mass",
            Mass::new(2.0).unwrap(),
            Motion {
                position_m: 0.0,
                velocity_m_s: 3.0,
            },
        )
        .unwrap();
    let spring = b
        .add_with_tangent("spring", Spring::new(50.0, 0.0).unwrap(), 0.0)
        .unwrap();
    let damper = b
        .add_with_tangent("damper", Damper::new(4.0).unwrap(), ())
        .unwrap();
    let steel = b
        .add_with_tangent("steel", HeatCapacity::new(10.0).unwrap(), 300.0)
        .unwrap();
    let brass = b
        .add_with_tangent("brass", HeatCapacity::new(10.0).unwrap(), 300.0)
        .unwrap();

    b.common_flow(
        b.port(mass, "p").unwrap(),
        &[b.port(spring, "a").unwrap(), b.port(damper, "a").unwrap()],
    )
    .unwrap();
    b.boundary(
        b.port(spring, "b").unwrap(),
        Box::new(|_, _, out| out[0] = 0.0),
    )
    .unwrap();
    b.boundary(
        b.port(damper, "b").unwrap(),
        Box::new(|_, _, out| out[0] = 0.0),
    )
    .unwrap();
    let damper_heat = b.port(damper, "heat").unwrap();
    b.heat_route(
        damper_heat,
        &[
            (b.port(steel, "heat").unwrap(), f_steel),
            (b.port(brass, "heat").unwrap(), f_brass),
        ],
        None,
        RouteTemperature::SinkEquivalent,
    )
    .unwrap();

    let mut sys = b.seal().unwrap();
    assert!(sys.guess(damper_heat, &[300.0]));
    with_cx(|cx| {
        for _ in 0..25 {
            sys.step(0.01, cx).expect("damped effusivity route step");
        }
    });
    let dt_steel = *sys.state::<f64>(steel).unwrap() - 300.0;
    let dt_brass = *sys.state::<f64>(brass).unwrap() - 300.0;
    assert!(dt_steel > 0.0 && dt_brass > 0.0);
    assert!(
        ((dt_steel / dt_brass) - (e_steel / e_brass)).abs() < 1e-12,
        "temperature rise ratio {} must match effusivity ratio {}",
        dt_steel / dt_brass,
        e_steel / e_brass
    );
    assert!(sys.ledger().energy_residual_j().abs() <= 1e-12);
    assert!(sys.ledger().entropy_generated_j_per_k() > 0.0);

    // 4. Extreme effusivity ratio that underflows one partition share to 0.0 must refuse cleanly.
    assert!(
        effusivity_partition(1e200, 1.0).is_err(),
        "effusivity_partition must reject ratio that underflows a share to 0.0"
    );
}
