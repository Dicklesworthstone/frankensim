//! Closed-form convergence order oracles for all physics-owner Components
//! used by the gallery and owner lowering registry
//! (`frankensim-rc-1109-root-3gc12.14.1`).
//!
//! Run with:
//! `cargo test -p fs-system --features slices,plate-slices,conduction-slices --test owner_component_oracles -- --nocapture`

#![deny(unsafe_code)]

use core::f64::consts::PI;
use core::num::NonZeroUsize;
use std::path::Path;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_conduction::component::{ConductionBody, PatchPort};
use fs_conduction::fixtures::box_grid;
use fs_conduction::transient::VolumetricHeatCapacity;
use fs_conduction::transient::backward_euler::StepConfig as CondStepConfig;
use fs_conduction::{
    ConductionMesh, ConductivityModel, LinearConfig, ThermalBc, ThermalBoundaryBuilder,
};
use fs_dcontact::Obstacle;
use fs_dcontact::component::{ContactInterface, ContactSolve, ContactState};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_gas::component::{ClosedGasParcel, GasCavity, GasEnergySolve, parcel_from_material_card};
use fs_matdb::{NormalizedMaterialCardPack, QueryPoint};
use fs_mbd::component::RigidBody;
use fs_mbd::component::network::ViscousNetwork;
use fs_mbd::component::relaxation::{RelaxationNetwork, RelaxationState};
use fs_mbd::spatial_loads::internal_impulse::InternalWrenchImpulseControls;
use fs_mbd::spatial_loads::internal_impulse::viscous::network::driven::DrivenViscousNetworkLimits;
use fs_mbd::spatial_loads::internal_impulse::viscous::network::relaxation::{
    RelaxationNetworkLimits, RelaxationNetworkLink, SpatialRelaxationBranch,
};
use fs_mbd::spatial_loads::internal_impulse::viscous::network::{
    ViscousNetworkLimits, ViscousNetworkLink,
};
use fs_mbd::spatial_loads::internal_impulse::viscous::{
    BushingCoordinateScales, PassiveBushingMatrix, ViscousConnectorControls,
};
use fs_mbd::spatial_loads::internal_motion::viscous::network::ViscousNetworkMotionControls;
use fs_mbd::spatial_loads::internal_motion::viscous::network::relaxation::RelaxationNetworkMotionControls;
use fs_mbd::{
    Gravity, MassProperties, Pose, RigidBodyIntegrator, RigidBodyState, UnitQuaternion, Vec3,
};
use fs_nlmodal::component::{
    ModalAcousticState, ModalAcousticTimeBudget, ModalAttachment, ModalStructure,
};
use fs_ports::component::conformance::{OrderVerdict, check_temporal_order};
use fs_ports::component::{Component, Proposal};
use fs_ports::{PortKind, StableId};
use fs_qty::QuantitySpec;
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_system::elements::Conductance;
use fs_system::lowering::owners::try_register_owner_defaults;
use fs_system::{
    ComponentOracleTable, LoweringError, LoweringRegistry, SystemBuilder, canonical_component_name,
};
use fs_thermal::component::{ImplicitScheme, ThermalTimeline};
use fs_thermal::enthalpy::conduction::implicit::{
    ImplicitConductionControls, ImplicitConductionGraph, ImplicitConductionLaw,
    ImplicitConductionLinearControls, ImplicitConductionState,
};
use fs_thermal::enthalpy::conduction::{ConductionObserver, ConductiveLink, ConductivityLaw};
use fs_thermal::enthalpy::{
    Boundary, CellGeometry, CellId, DepositedCell, DepositionBudget, DepositionError,
    DepositionSimulation, Event, MaterialId, StepConfig as ThermalStepConfig, ThermalLaw,
    ThermalLink, TimedEvent,
};

const ORDER_TOL: f64 = 0.2;

fn with_cx<R>(seed: u64, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let key = StreamKey {
            seed,
            kernel_id: 1410,
            tile: 0,
            iteration: 0,
        };
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        f(&cx)
    })
}

fn log_verdict(component: &str, case: &str, verdict: &OrderVerdict) {
    println!("{}", verdict.json_line(true));
    println!(
        "{{\"oracle_row\":\"{component}\",\"case\":\"{case}\",\"expected\":{:.6},\"observed\":{:.6},\"tol\":{ORDER_TOL:.6}}}",
        verdict.theoretical, verdict.fit.observed
    );
}

// ============================================================================
// 1. fs_mbd::component::RigidBody — Torque-Free Precession (E and |L| exact)
// ============================================================================

#[test]
fn rigid_body_torque_free_precession_temporal_order() {
    let name = canonical_component_name::<RigidBody>();
    assert_eq!(name, "fs_mbd::component::RigidBody");

    let (i1, i3) = (0.04, 0.08);
    let props = MassProperties::new(2.0, Vec3::ZERO, Vec3::new(i1, i1, i3)).unwrap();
    let rb = RigidBody::new(RigidBodyIntegrator::new(Gravity::ZERO), props).unwrap();
    let (w1_0, w3_0) = (1.5, 4.0);
    let l_body_0 = props
        .angular_momentum_body_checked(Vec3::new(w1_0, 0.0, w3_0))
        .unwrap();
    let init = RigidBodyState::new(
        Pose::new(Vec3::ZERO, UnitQuaternion::IDENTITY).unwrap(),
        Vec3::ZERO,
        l_body_0,
    )
    .unwrap();
    let e0 = rb.stored_energy_j(&init).unwrap();
    let l0_mag = (l_body_0.x.powi(2) + l_body_0.y.powi(2) + l_body_0.z.powi(2)).sqrt();

    // Closed-form axisymmetric Euler precession:
    // Omega_p = ((I3 - I1) / I1) * omega_3
    // omega_1(t) = w1_0 cos(Omega_p t), omega_2(t) = -w1_0 sin(Omega_p t), omega_3(t) = w3_0.
    let omega_p = ((i3 - i1) / i1) * w3_0;
    let horizon = 0.5;

    let report = with_cx(101, |cx| {
        check_temporal_order(
            &rb,
            "rigid-body-torque-free-precession",
            &init,
            horizon,
            &[16, 32, 64, 128],
            2.0,
            |_, _, inputs| inputs.fill(0.0),
            |st, t| {
                // Verify energy and world angular momentum magnitude invariants.
                let e = rb.stored_energy_j(st).unwrap();
                assert!(
                    (e - e0).abs() <= 1.0e-12 * e0.abs().max(1.0),
                    "kinetic energy drifted: {e} vs {e0}"
                );
                let l_body = st.angular_momentum_body();
                let l_mag = (l_body.x.powi(2) + l_body.y.powi(2) + l_body.z.powi(2)).sqrt();
                assert!(
                    (l_mag - l0_mag).abs() <= 1.0e-12 * l0_mag.max(1.0),
                    "|L| drifted: {l_mag} vs {l0_mag}"
                );
                let w = props.angular_velocity_body_checked(l_body).unwrap();
                let w1_e = w1_0 * (omega_p * t).cos();
                let w2_e = w1_0 * (omega_p * t).sin();
                ((w.x - w1_e).powi(2) + (w.y - w2_e).powi(2) + (w.z - w3_0).powi(2)).sqrt()
            },
            cx,
        )
    })
    .expect("torque-free precession must converge at 2nd order");
    log_verdict(&name, "rigid-body-torque-free-precession", &report.verdict);

    // Negative control: 3rd-order gate must refuse.
    let neg = with_cx(102, |cx| {
        check_temporal_order(
            &rb,
            "rigid-body-precession-neg-order3",
            &init,
            horizon,
            &[16, 32, 64, 128],
            3.0,
            |_, _, inputs| inputs.fill(0.0),
            |st, t| {
                let w = props
                    .angular_velocity_body_checked(st.angular_momentum_body())
                    .unwrap();
                let w1_e = w1_0 * (omega_p * t).cos();
                let w2_e = w1_0 * (omega_p * t).sin();
                ((w.x - w1_e).powi(2) + (w.y - w2_e).powi(2) + (w.z - w3_0).powi(2)).sqrt()
            },
            cx,
        )
    });
    assert!(
        neg.is_err(),
        "order-3 gate must refuse 2nd-order precession"
    );
}

// ============================================================================
// 2. fs_mbd::component::network::ViscousNetwork
// ============================================================================

fn diag_bushing(diag: [f64; 6]) -> PassiveBushingMatrix {
    let mut c = [[0.0; 6]; 6];
    for (i, v) in diag.into_iter().enumerate() {
        c[i][i] = v;
    }
    PassiveBushingMatrix::try_new(
        c,
        BushingCoordinateScales {
            translation_m: 1.0,
            rotation_rad: 1.0,
        },
    )
    .unwrap()
}

fn viscous_controls() -> ViscousNetworkMotionControls {
    ViscousNetworkMotionControls {
        source: ViscousConnectorControls {
            impulse: InternalWrenchImpulseControls {
                angular_origin_world_m: Vec3::ZERO,
                linear_tolerance_ns: 1.0e-12,
                angular_tolerance_nms: 1.0e-12,
                work_tolerance_j: 1.0e-12,
            },
            linear_speed_tolerance_m_s: 1.0e-12,
            angular_speed_tolerance_rad_s: 1.0e-12,
        },
        source_substeps: 1,
        limits: ViscousNetworkLimits {
            maximum_bodies: 8,
            maximum_connectors: 8,
            maximum_pair_relaxations: 100_000,
            maximum_live_bytes: 1_000_000,
        },
    }
}

#[test]
fn viscous_network_damped_harmonic_temporal_order() {
    let name = canonical_component_name::<ViscousNetwork>();
    assert_eq!(name, "fs_mbd::component::network::ViscousNetwork");

    // Two equal 2 kg bodies on x-axis joined by axial damper c = 1.6 N s/m.
    // Reduced mass m_red = m / 2 = 1.0 kg. Symmetric forces F_0 = -F(t), F_1 = +F(t)
    // give du/dt + (c / m_red) u = (F(t) / m_red) with u = v_1 - v_0, u(0) = 0.
    let m = 2.0;
    let m_red = 0.5 * m;
    let c_damp = 1.6;
    let f0 = 3.0;
    let omega = 2.0 * PI * 1.1;
    let horizon = 0.4;
    let props = vec![
        MassProperties::new(m, Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0)).unwrap(),
        MassProperties::new(m, Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0)).unwrap(),
    ];
    let links = vec![ViscousNetworkLink {
        bodies: [0, 1],
        arms_body_m: [Vec3::ZERO; 2],
        damping: diag_bushing([c_damp, 0.0, 0.0, 0.0, 0.0, 0.0]),
    }];
    let net = ViscousNetwork::new(props.clone(), links, Gravity::ZERO, viscous_controls()).unwrap();
    let init = vec![
        RigidBodyState::new(
            Pose::new(Vec3::new(-0.5, 0.0, 0.0), UnitQuaternion::IDENTITY).unwrap(),
            Vec3::ZERO,
            Vec3::ZERO,
        )
        .unwrap(),
        RigidBodyState::new(
            Pose::new(Vec3::new(0.5, 0.0, 0.0), UnitQuaternion::IDENTITY).unwrap(),
            Vec3::ZERO,
            Vec3::ZERO,
        )
        .unwrap(),
    ];

    // Exact solution for u' + a u = b cos(w t), u(0) = 0:
    // u(t) = b / (a^2 + w^2) * (a cos(w t) + w sin(w t) - a exp(-a t)).
    let a = c_damp / m_red;
    let b_amp = f0 / m_red;
    let exact_u = |t: f64| -> f64 {
        (b_amp / (a * a + omega * omega))
            * (a * (omega * t).cos() + omega * (omega * t).sin() - a * (-a * t).exp())
    };

    // Ports: force0 (3), force1 (3), heat0 (1).
    let report = with_cx(103, |cx| {
        check_temporal_order(
            &net,
            "viscous-network-harmonic",
            &init,
            horizon,
            &[16, 32, 64, 128],
            2.0,
            |t, dt, inputs| {
                let f = f0 * (omega * (t + 0.5 * dt)).cos();
                inputs[0] = -f;
                inputs[3] = f;
                inputs[6] = 300.0;
            },
            |st, t| {
                let v0 = st[0].center_of_mass_velocity_world(props[0]).unwrap().x;
                let v1 = st[1].center_of_mass_velocity_world(props[1]).unwrap().x;
                ((v1 - v0) - exact_u(t)).abs()
            },
            cx,
        )
    })
    .expect("ViscousNetwork harmonic forcing must converge at 2nd order");
    log_verdict(&name, "viscous-network-harmonic", &report.verdict);
}

// ============================================================================
// 3. fs_mbd::component::relaxation::RelaxationNetwork
// ============================================================================

#[test]
fn relaxation_network_maxwell_harmonic_temporal_order() {
    let name = canonical_component_name::<RelaxationNetwork>();
    assert_eq!(name, "fs_mbd::component::relaxation::RelaxationNetwork");

    // Two 2 kg bodies on x-axis (reduced mass = 1.0 kg), Kelvin damper c = 0.4
    // and one Maxwell branch (root_k = 1.2, tau = 0.25 s) driven by symmetric
    // harmonic forces F(t) = f0 sin(omega t) from rest:
    // u' = -c u - k q + f0 sin(omega t), q' = k u - r q (r = 1 / tau).
    // Solved analytically via complex steady-state + damped homogeneous modes!
    let (m, c_damp, root_k, tau_s, f0, omega, horizon) =
        (2.0, 0.4, 1.2, 0.25, 2.5, 2.0 * PI * 0.8, 0.4);
    let r = 1.0 / tau_s;
    let props = vec![
        MassProperties::new(m, Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0)).unwrap(),
        MassProperties::new(m, Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0)).unwrap(),
    ];
    let mut rows = [[0.0; 6]; 6];
    rows[0][0] = root_k;
    let links = vec![RelaxationNetworkLink {
        viscous: ViscousNetworkLink {
            bodies: [0, 1],
            arms_body_m: [Vec3::ZERO; 2],
            damping: diag_bushing([c_damp, 0.0, 0.0, 0.0, 0.0, 0.0]),
        },
        branches: vec![SpatialRelaxationBranch::from_gram_rows(rows, tau_s).unwrap()],
    }];
    let ctrls = RelaxationNetworkMotionControls {
        source: viscous_controls().source,
        limits: RelaxationNetworkLimits {
            source: DrivenViscousNetworkLimits {
                maximum_bodies: 8,
                maximum_connectors: 8,
                maximum_live_bytes: 128_000_000,
                maximum_preparation_terms: 10_000_000_000,
            },
            maximum_branches: 8,
        },
    };
    let net = RelaxationNetwork::new(props.clone(), links, Gravity::ZERO, ctrls).unwrap();
    let init = RelaxationState {
        bodies: vec![
            RigidBodyState::new(
                Pose::new(Vec3::new(-0.5, 0.0, 0.0), UnitQuaternion::IDENTITY).unwrap(),
                Vec3::ZERO,
                Vec3::ZERO,
            )
            .unwrap(),
            RigidBodyState::new(
                Pose::new(Vec3::new(0.5, 0.0, 0.0), UnitQuaternion::IDENTITY).unwrap(),
                Vec3::ZERO,
                Vec3::ZERO,
            )
            .unwrap(),
        ],
        memory: vec![vec![[0.0; 6]]],
    };

    // Exact closed-form for u'' + (c + r) u' + (c r + k^2) u = f0 (r sin(wt) + w cos(wt)):
    // Eigenvalues: lam1, lam2 = (-(c+r) +/- sqrt((c-r)^2 - 4 k^2)) / 2 (real distinct here:
    // (c - r)^2 - 4 k^2 = (-3.6)^2 - 5.76 = 7.2 > 0!).
    let disc = ((c_damp - r).powi(2) - 4.0 * root_k * root_k).sqrt();
    let lam1 = 0.5 * (-(c_damp + r) + disc);
    let lam2 = 0.5 * (-(c_damp + r) - disc);
    // Particular solution u_p(t) = A sin(wt) + B cos(wt):
    // ((c r + k^2 - w^2) + i w (c + r)) U = f0 (r + i w) (for Im(e^{i w t}) = sin(wt))
    let re_d = c_damp * r + root_k * root_k - omega * omega;
    let im_d = omega * (c_damp + r);
    let d2 = re_d * re_d + im_d * im_d;
    // Complex quotient (r + i w) / (re_d + i im_d) = p_re + i p_im:
    // Im((p_re + i p_im)(cos wt + i sin wt)) = p_re sin(wt) + p_im cos(wt).
    let a_sin = f0 * (r * re_d + omega * im_d) / d2;
    let b_cos = f0 * (omega * re_d - r * im_d) / d2;
    // Initial conditions u(0) = 0, u'(0) = 0:
    // c1 + c2 = -b_cos, lam1 c1 + lam2 c2 = -a_sin * omega.
    let c1 = (-a_sin * omega + lam2 * b_cos) / (lam1 - lam2);
    let c2 = -b_cos - c1;
    let exact_u = |t: f64| -> f64 {
        a_sin * (omega * t).sin()
            + b_cos * (omega * t).cos()
            + c1 * (lam1 * t).exp()
            + c2 * (lam2 * t).exp()
    };

    let report = with_cx(104, |cx| {
        check_temporal_order(
            &net,
            "relaxation-network-maxwell-harmonic",
            &init,
            horizon,
            &[16, 32, 64, 128],
            2.0,
            |t, dt, inputs| {
                let f = f0 * (omega * (t + 0.5 * dt)).sin();
                inputs[0] = -f;
                inputs[3] = f;
                inputs[6] = 300.0;
            },
            |st, t| {
                let v0 = st.bodies[0]
                    .center_of_mass_velocity_world(props[0])
                    .unwrap()
                    .x;
                let v1 = st.bodies[1]
                    .center_of_mass_velocity_world(props[1])
                    .unwrap()
                    .x;
                ((v1 - v0) - exact_u(t)).abs()
            },
            cx,
        )
    })
    .expect("RelaxationNetwork Maxwell harmonic forcing must converge at 2nd order");
    log_verdict(
        &name,
        "relaxation-network-maxwell-harmonic",
        &report.verdict,
    );
}

// ============================================================================
// 4. fs_thermal::component::ThermalTimeline (SDIRK2 order 2 + BE order 1)
// ============================================================================

const CP_CELL: f64 = 500.0;
const MASS_CELL: f64 = 0.01;
const CAP_CELL: f64 = CP_CELL * MASS_CELL;
const LINK_G: f64 = 0.25;

struct LinearSensibleLaw;

impl ThermalLaw for LinearSensibleLaw {
    fn temperature_k(&self, specific_h_j_kg: f64) -> Result<f64, DepositionError> {
        Ok(300.0 + specific_h_j_kg / CP_CELL)
    }

    fn maximum_temperature_slope(&self) -> f64 {
        1.0 / CP_CELL
    }

    fn specific_entropy_change_j_kg_k(
        &self,
        initial_h_j_kg: f64,
        final_h_j_kg: f64,
    ) -> Result<Option<f64>, DepositionError> {
        let t0 = self.temperature_k(initial_h_j_kg)?;
        let t1 = self.temperature_k(final_h_j_kg)?;
        Ok(Some(CP_CELL * ((t1 - t0) / t0).ln_1p()))
    }
}

impl ConductivityLaw for LinearSensibleLaw {
    fn conductivity_w_m_k(&self, _specific_h_j_kg: f64) -> Result<f64, DepositionError> {
        Ok(1.0)
    }
}

impl ImplicitConductionLaw for LinearSensibleLaw {
    fn caloric_law(&self) -> &dyn ThermalLaw {
        self
    }

    fn conductivity_law(&self) -> &dyn ConductivityLaw {
        self
    }

    fn enthalpy_bounds_j_kg(&self) -> [f64; 2] {
        [-50.0 * CP_CELL, 100.0 * CP_CELL]
    }

    fn state_at_specific_enthalpy(
        &self,
        specific_h_j_kg: f64,
    ) -> Result<ImplicitConductionState, DepositionError> {
        Ok(ImplicitConductionState {
            temperature_k: self.temperature_k(specific_h_j_kg)?,
            temperature_slope_kg_k_j: 1.0 / CP_CELL,
            conductivity_w_m_k: 1.0,
            conductivity_slope_kg_w_m_k_j: 0.0,
        })
    }
}

static LINEAR_LAW: LinearSensibleLaw = LinearSensibleLaw;

#[test]
#[allow(clippy::too_many_lines)]
fn thermal_timeline_sdirk2_and_be_temporal_order() {
    let name = canonical_component_name::<ThermalTimeline<'static>>();
    assert_eq!(name, "fs_thermal::component::ThermalTimeline");

    let (a_id, b_id) = (CellId(1), CellId(2));
    let area = 1.0e-3;
    let ins = Boundary {
        ambient_k: 300.0,
        htc_w_m2_k: 0.0,
        reservoir: None,
        source_w: 0.0,
    };
    let mk_cell = |id: CellId, h_spec: f64| DepositedCell {
        id,
        segment_id: id.0,
        body_id: id.0,
        material_id: MaterialId(0),
        mass_kg: MASS_CELL,
        specific_h_j_kg: h_spec,
        geometry: CellGeometry {
            start_m: [0.0, id.0 as f64, 0.0],
            end_m: [0.1, id.0 as f64, 0.0],
            volume_m3: 1.0e-6,
            surface_area_m2: 0.01,
        },
        boundary: ins,
    };
    let events = vec![
        TimedEvent {
            time_s: 0.0,
            event: Event::Birth(mk_cell(a_id, CP_CELL * 40.0)), // 340 K
        },
        TimedEvent {
            time_s: 0.0,
            event: Event::Birth(mk_cell(b_id, 0.0)), // 300 K
        },
        TimedEvent {
            time_s: 0.0,
            event: Event::Contact(ThermalLink {
                id: 1,
                a: a_id,
                b: b_id,
                conductance_w_k: LINK_G,
                area_m2: area,
            }),
        },
    ];
    let budget = DepositionBudget {
        max_cells: 8,
        max_links: 8,
        max_events: 16,
        max_substeps: 100_000,
    };
    let sim = DepositionSimulation::new(
        events,
        &[(MaterialId(0), &LINEAR_LAW as &dyn ThermalLaw)],
        budget,
    )
    .unwrap();
    let (active, _) = sim
        .advance_to(
            0.0,
            ThermalStepConfig {
                max_dt_s: 0.1,
                energy_tolerance_j: 1.0e-12,
            },
            || Ok(()),
        )
        .unwrap();

    let half_m = area / (2.0 * LINK_G);
    let build_graph = || {
        let cond = ConductionObserver::new(
            &active,
            &[(MaterialId(0), &LINEAR_LAW as &dyn ConductivityLaw)],
            &[ConductiveLink {
                link_id: 1,
                half_distances_m: [half_m; 2],
                contact_resistance_m2_k_w: 0.0,
            }],
            &[],
            || Ok(()),
        )
        .unwrap();
        ImplicitConductionGraph::new(
            &active,
            &cond,
            &[(MaterialId(0), &LINEAR_LAW as &dyn ImplicitConductionLaw)],
            ImplicitConductionLinearControls::default(),
            || Ok(()),
        )
        .unwrap()
    };
    let controls = ImplicitConductionControls {
        maximum_dt_s: 2.0,
        cell_tolerance_j: 1.0e-12,
        total_tolerance_j: 1.0e-10,
        ..ImplicitConductionControls::default()
    };

    // Exact closed form: Delta T(t) = 40.0 * exp(-2 G t / C).
    let horizon = 8.0;
    let exact_diff = |t: f64| 40.0 * (-2.0 * LINK_G * t / CAP_CELL).exp();

    // 1. SDIRK2 -> 2nd order.
    let sdirk2 = ThermalTimeline::implicit(
        vec![a_id, b_id],
        build_graph(),
        controls,
        ImplicitScheme::Sdirk2,
    )
    .unwrap();
    let start_sdirk2 = sdirk2.start(&active).unwrap();
    let rep_sdirk2 = with_cx(105, |cx| {
        check_temporal_order(
            &sdirk2,
            "thermal-timeline-sdirk2",
            &start_sdirk2,
            horizon,
            &[8, 16, 32, 64],
            2.0,
            |_, _, inputs| {
                inputs[0] = 0.0;
                inputs[1] = 0.0;
                inputs[2] = 300.0;
            },
            |st, t| {
                let ta = st.simulation().temperature_k(a_id).unwrap();
                let tb = st.simulation().temperature_k(b_id).unwrap();
                ((ta - tb) - exact_diff(t)).abs()
            },
            cx,
        )
    })
    .expect("ThermalTimeline SDIRK2 must converge at 2nd order");
    log_verdict(&name, "thermal-timeline-sdirk2", &rep_sdirk2.verdict);

    // 2. BackwardEuler -> 1st order.
    let be = ThermalTimeline::implicit(
        vec![a_id, b_id],
        build_graph(),
        controls,
        ImplicitScheme::BackwardEuler,
    )
    .unwrap();
    let start_be = be.start(&active).unwrap();
    let rep_be = with_cx(106, |cx| {
        check_temporal_order(
            &be,
            "thermal-timeline-backward-euler",
            &start_be,
            horizon,
            &[8, 16, 32, 64],
            1.0,
            |_, _, inputs| {
                inputs[0] = 0.0;
                inputs[1] = 0.0;
                inputs[2] = 300.0;
            },
            |st, t| {
                let ta = st.simulation().temperature_k(a_id).unwrap();
                let tb = st.simulation().temperature_k(b_id).unwrap();
                ((ta - tb) - exact_diff(t)).abs()
            },
            cx,
        )
    })
    .expect("ThermalTimeline BackwardEuler must converge at 1st order");
    log_verdict(
        "fs_thermal::component::ThermalTimeline::BackwardEuler",
        "thermal-timeline-backward-euler",
        &rep_be.verdict,
    );
}

// ============================================================================
// 5. fs_conduction::component::ConductionBody (3D FE Diffusion Eigenmode)
// ============================================================================

#[test]
fn conduction_body_diffusion_decay_temporal_order() {
    let name = canonical_component_name::<ConductionBody<'static>>();
    assert_eq!(name, "fs_conduction::component::ConductionBody");

    // 3D FE box [0, L] x [0, W] x [0, W] with all-adiabatic boundaries and
    // initial 1st cosine Neumann eigenmode:
    // T(x, y, z, t) = T_mean + A * cos(pi x / L) * exp(-alpha * (pi / L)^2 * t).
    let (lx, w) = (0.1, 0.02);
    let (k_val, rho_c) = (25.0, 2.5e6);
    let alpha = k_val / rho_c; // 1.0e-5 m^2/s
    let (t_mean, amp) = (320.0, 20.0);
    let nx = 32_usize;
    let (complex, positions) = box_grid([nx, 1, 1], [lx, w, w]);
    let xs: Vec<f64> = positions.iter().map(|p| p[0]).collect();
    let mesh = ConductionMesh::new(complex, positions).unwrap();
    let boundary = ThermalBoundaryBuilder::new(&mesh)
        .region(
            "x_max",
            move |face| (face.centroid[0] - lx).abs() < 1.0e-9,
            ThermalBc::adiabatic(),
        )
        .unwrap()
        .adiabatic_remainder()
        .finish()
        .unwrap();
    let mat = ConductivityModel::isotropic_declared(k_val).unwrap();
    let cap = VolumetricHeatCapacity::declared(rho_c).unwrap();
    let cfg = CondStepConfig {
        linear: LinearConfig {
            tolerance: 1.0e-13,
            max_iterations: 4000,
            restart: 20,
        },
        energy_tolerance_j: 1.0e-8,
    };
    let body = with_cx(107, |cx| {
        ConductionBody::owned(
            cx,
            mesh,
            boundary,
            mat,
            cap,
            &[PatchPort::Trace("x_max")],
            cfg,
        )
        .unwrap()
    });
    let init: Vec<f64> = xs
        .iter()
        .map(|&x| t_mean + amp * (PI * x / lx).cos())
        .collect();
    // Choose horizon ~ 1 / decay_rate so temporal O(dt) dominates over O(h^2) (~8e-4).
    let lambda = alpha * (PI / lx).powi(2);
    let horizon = 1.0 / lambda;

    let report = with_cx(108, |cx| {
        check_temporal_order(
            &body,
            "conduction-body-neumann-eigenmode",
            &init,
            horizon,
            &[4, 8, 16, 32],
            1.0,
            |_, _, inputs| inputs.fill(0.0),
            |st, t| {
                let decay = (-lambda * t).exp();
                let mut sum_sq = 0.0;
                for (&temp, &x) in st.iter().zip(&xs) {
                    let exact = t_mean + amp * (PI * x / lx).cos() * decay;
                    sum_sq += (temp - exact).powi(2);
                }
                (sum_sq / (xs.len() as f64)).sqrt()
            },
            cx,
        )
    })
    .expect("ConductionBody BackwardEuler diffusion must converge at 1st order");
    log_verdict(&name, "conduction-body-neumann-eigenmode", &report.verdict);
}

// ============================================================================
// 6. fs_gas::component::GasCavity (Isentropic + Isothermal Limits)
// ============================================================================

fn load_nitrogen_card() -> fs_matdb::MaterialCard {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/assemblies/packs/nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk");
    NormalizedMaterialCardPack::from_bytes(&std::fs::read(path).unwrap())
        .unwrap()
        .card()
        .clone()
}

#[test]
#[allow(clippy::too_many_lines)]
fn gas_cavity_isentropic_and_isothermal_limits_order() {
    let name = canonical_component_name::<GasCavity>();
    assert_eq!(name, "fs_gas::component::GasCavity");

    let card = load_nitrogen_card();
    let (t0, p0, v0) = (300.0, 90_000.0, 1.0e-3);
    let qs = |k| QuantitySpec::semantic(SemanticType::new(k, ValueForm::Static));
    let qp = QueryPoint::new()
        .with_quantity("temperature", qs(QuantityKind::AbsoluteTemperature), t0)
        .unwrap()
        .with_quantity("pressure", qs(QuantityKind::Pressure), p0)
        .unwrap();
    let parcel0 = parcel_from_material_card(&card, qp, v0).unwrap();
    let controls = GasEnergySolve {
        minimum_temperature_k: 250.0,
        maximum_temperature_k: 500.0,
        energy_tolerance_j_kg: 1.0e-9,
        maximum_iterations: 64,
    };

    // 1. Isentropic limit (insulated GasCavity): harmonic compression
    // V(t) = v0 - dv * (1 - cos(omega t)).
    // Exact adiabatic reversible temperature T_exact(V) integrates
    // dT/dV = -(gamma(T) - 1) * T / V from v0 to v_end (512-step RK4, verified vs 256-step).
    let (dv, omega, horizon) = (3.0e-5, 2.0 * PI * 2.0, 0.2);
    let v_end = v0 - dv * (1.0 - (omega * horizon).cos());
    let integrate_isentrope = |n_rk: usize| -> f64 {
        let dv_step = (v_end - v0) / (n_rk as f64);
        let rhs = |v: f64, t: f64| -> f64 {
            let g = parcel0
                .at_volume_temperature(v, t)
                .unwrap()
                .state()
                .state()
                .gamma;
            -(g - 1.0) * t / v
        };
        let (mut v, mut t) = (v0, t0);
        for _ in 0..n_rk {
            let k1 = rhs(v, t);
            let k2 = rhs(v + 0.5 * dv_step, t + 0.5 * dv_step * k1);
            let k3 = rhs(v + 0.5 * dv_step, t + 0.5 * dv_step * k2);
            let k4 = rhs(v + dv_step, t + dv_step * k3);
            t += (dv_step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
            v += dv_step;
        }
        t
    };
    let t_iso_256 = integrate_isentrope(256);
    let t_iso_s = integrate_isentrope(512);
    assert!((t_iso_s - t_iso_256).abs() <= 1.0e-12 * t0);
    let p_isentropic_exact = parcel0.at_volume_temperature(v_end, t_iso_s).unwrap();

    let iso_cav = GasCavity::new(parcel0.clone(), controls)
        .unwrap()
        .insulated()
        .unwrap();
    let rep_iso = with_cx(109, |cx| {
        check_temporal_order(
            &iso_cav,
            "gas-cavity-isentropic-limit",
            &parcel0,
            horizon,
            &[8, 16, 32, 64],
            2.0,
            |t, dt, inputs| {
                // Positive piston volume flow reduces cavity volume (-dV/dt).
                inputs[0] = dv * omega * (omega * (t + 0.5 * dt)).sin();
            },
            |st, _t| {
                let t_err = (st.state().state().temperature - t_iso_s).abs() / t0;
                let p_err = (st.state().state().pressure
                    - p_isentropic_exact.state().state().pressure)
                    .abs()
                    / p0;
                t_err.hypot(p_err)
            },
            cx,
        )
    })
    .expect("GasCavity isentropic limit must converge at 2nd order");
    log_verdict(&name, "gas-cavity-isentropic-limit", &rep_iso.verdict);

    // 2. Isothermal limit: GasCavity coupled via large wall conductance G to
    // fixed ambient bath T0 under compression satisfies P * V = m R T0.
    let g_wall = 500.0;
    let cav = GasCavity::new(parcel0.clone(), controls).unwrap();
    let pv0 = p0 * v0;
    let mut b = SystemBuilder::new();
    let n_cav = b
        .add_with_tangent_and_stage_residual("cav", cav, parcel0.clone())
        .unwrap();
    let n_wall = b
        .add_with_tangent_and_stage_residual("wall", Conductance::new(g_wall).unwrap(), ())
        .unwrap();
    let cp = b.port(n_cav, "p").unwrap();
    let ch = b.port(n_cav, "heat").unwrap();
    let wa = b.port(n_wall, "a").unwrap();
    let wb = b.port(n_wall, "b").unwrap();
    b.bond(ch, wa).unwrap();
    b.boundary(wb, Box::new(move |_, _, v| v[0] = t0)).unwrap();
    let dv_slow = 3.0e-5;
    let t_slow = 2.0;
    let q_const = dv_slow / t_slow;
    b.boundary(cp, Box::new(move |_, _, v| v[0] = q_const))
        .unwrap();
    let mut sys = b.seal().unwrap();
    let _ = sys.guess(wa, &[t0]);
    with_cx(110, |cx| {
        for _ in 0..64 {
            sys.step(t_slow / 64.0, cx).expect("isothermal step");
        }
    });
    let st_end = sys.state::<ClosedGasParcel>(n_cav).unwrap();
    let pv_end = st_end.state().state().pressure * st_end.volume_m3();
    let temp_dev = (st_end.state().state().temperature - t0).abs() / t0;
    let pv_dev = (pv_end - pv0).abs() / pv0;
    assert!(
        temp_dev < 1.0e-3 && pv_dev < 1.0e-3,
        "isothermal limit violated: temp_dev={temp_dev:e}, pv_dev={pv_dev:e}"
    );
}

// ============================================================================
// 7. fs_dcontact::component::ContactInterface (Hertz Force-Displacement + Order)
// ============================================================================

#[test]
fn contact_interface_hertz_force_displacement_and_order() {
    let name = canonical_component_name::<ContactInterface>();
    assert_eq!(name, "fs_dcontact::component::ContactInterface");

    let k_hertz = 1.0e7;
    let solve = ContactSolve {
        max_iterations: 100,
        maximum_force_n: 1.0e6,
        maximum_penetration_m: 1.0e-2,
        force_absolute_tolerance_n: 1.0e-12,
        force_relative_tolerance: 1.0e-13,
    };
    let law = Obstacle::new(
        vec![-1.0],
        1,
        1,
        vec![0.0],
        vec![1.0],
        k_hertz,
        1.5,
        "hertz".into(),
    )
    .unwrap();
    let contact = ContactInterface::new(law, solve).unwrap();

    // 1. Exact Hertz force-displacement law point sweep:
    // F(delta) = K * delta^(3/2), U(delta) = (2/5) * K * delta^(5/2).
    with_cx(111, |cx| {
        for delta in [1.0e-5_f64, 2.5e-5, 5.0e-5, 1.0e-4, 2.0e-4] {
            let st = ContactState::at(delta);
            let u_num = contact.stored_energy_j(&st).unwrap();
            let u_exact = 0.4 * k_hertz * delta.powf(2.5);
            assert!(
                (u_num - u_exact).abs() <= 1.0e-12 * u_exact,
                "Hertz potential mismatch at delta={delta:e}: {u_num} vs {u_exact}"
            );
            let mut cand = st;
            let mut out = [0.0; 2];
            let prop = contact
                .propose(&st, 1.0e-5, &[0.0, 0.0], &mut cand, &mut out, cx)
                .expect("zero-velocity Hertz probe");
            assert!(matches!(prop, Proposal::Step(_)));
            let f_exact = k_hertz * delta.powf(1.5);
            assert!(
                (out[0].abs() - f_exact).abs() <= 1.0e-12 * f_exact,
                "Hertz force mismatch at delta={delta:e}: {} vs {f_exact}",
                out[0]
            );
            assert!((out[0] + out[1]).abs() <= 1.0e-12 * f_exact);
        }
    });

    // 2. Temporal convergence order under smooth harmonic compression
    // delta(t) = delta0 + amp * (1 - cos(omega t)).
    let (delta0, amp, omega, horizon) = (5.0e-5, 4.0e-5, 2.0 * PI * 4.0, 0.1);
    let init = ContactState::at(delta0);
    let exact_delta = |t: f64| delta0 + amp * (1.0 - (omega * t).cos());

    let report = with_cx(112, |cx| {
        check_temporal_order(
            &contact,
            "contact-interface-hertz-harmonic",
            &init,
            horizon,
            &[16, 32, 64, 128],
            2.0,
            |t, dt, inputs| {
                inputs[0] = amp * omega * (omega * (t + 0.5 * dt)).sin();
                inputs[1] = 0.0;
            },
            |st, t| {
                let d_e = exact_delta(t);
                let u_e = 0.4 * k_hertz * d_e.powf(2.5);
                let u_n = contact.stored_energy_j(st).unwrap();
                ((st.closure_m - d_e) / delta0).hypot((u_n - u_e) / u_e)
            },
            cx,
        )
    })
    .expect("ContactInterface Hertz harmonic compression must converge at 2nd order");
    log_verdict(&name, "contact-interface-hertz-harmonic", &report.verdict);
}

// ============================================================================
// 8. fs_nlmodal::component::ModalStructure (Midpoint order 2 + ZOH order 1)
// ============================================================================

#[test]
fn modal_structure_damped_harmonic_temporal_order() {
    let name = canonical_component_name::<ModalStructure>();
    assert_eq!(name, "fs_nlmodal::component::ModalStructure");

    let (wn, zeta, f0, w_drv, horizon) = (2.0 * PI * 120.0, 0.05, 1.5, 2.0 * PI * 80.0, 0.01);
    let att = vec![ModalAttachment {
        id: StableId::new("drive").unwrap(),
        kind: PortKind::MechanicalForceVelocity,
        width: NonZeroUsize::MIN,
        weights: vec![1.0],
    }];
    let modal = ModalStructure::from_modes(
        44_100,
        &[(wn, zeta)],
        ModalAcousticTimeBudget::audible_reference(),
        att,
    )
    .unwrap();
    let init = vec![ModalAcousticState {
        displacement_m_sqrt_kg: 0.0,
        velocity_m_sqrt_kg_per_s: 0.0,
    }];

    // Exact closed form for q'' + 2 zeta wn q' + wn^2 q = f0 cos(w_drv t), q(0)=q'(0)=0:
    let wd = wn * (1.0 - zeta * zeta).sqrt();
    let re = wn * wn - w_drv * w_drv;
    let im = 2.0 * zeta * wn * w_drv;
    let d2 = re * re + im * im;
    let a_cos = f0 * re / d2;
    let b_sin = f0 * im / d2;
    let c1 = -a_cos;
    let c2 = (zeta * wn * c1 - b_sin * w_drv) / wd;
    let exact = |t: f64| -> (f64, f64) {
        let env = (-zeta * wn * t).exp();
        let q = a_cos * (w_drv * t).cos()
            + b_sin * (w_drv * t).sin()
            + env * (c1 * (wd * t).cos() + c2 * (wd * t).sin());
        let v = -a_cos * w_drv * (w_drv * t).sin()
            + b_sin * w_drv * (w_drv * t).cos()
            + env
                * ((-zeta * wn * c1 + wd * c2) * (wd * t).cos()
                    + (-zeta * wn * c2 - wd * c1) * (wd * t).sin());
        (q, v)
    };

    // Midpoint forcing -> 2nd order.
    let rep_mid = with_cx(113, |cx| {
        check_temporal_order(
            &modal,
            "modal-structure-midpoint",
            &init,
            horizon,
            &[32, 64, 128, 256],
            2.0,
            |t, dt, inputs| {
                inputs[0] = f0 * (w_drv * (t + 0.5 * dt)).cos();
                inputs[1] = 300.0;
            },
            |st, t| {
                let (qe, ve) = exact(t);
                ((st[0].displacement_m_sqrt_kg - qe) * wn)
                    .hypot(st[0].velocity_m_sqrt_kg_per_s - ve)
            },
            cx,
        )
    })
    .expect("ModalStructure midpoint forcing must converge at 2nd order");
    log_verdict(&name, "modal-structure-midpoint", &rep_mid.verdict);

    // Zero-order-hold forcing -> 1st order.
    let rep_zoh = with_cx(114, |cx| {
        check_temporal_order(
            &modal,
            "modal-structure-zoh",
            &init,
            horizon,
            &[32, 64, 128, 256],
            1.0,
            |t, _dt, inputs| {
                inputs[0] = f0 * (w_drv * t).cos();
                inputs[1] = 300.0;
            },
            |st, t| {
                let (qe, ve) = exact(t);
                ((st[0].displacement_m_sqrt_kg - qe) * wn)
                    .hypot(st[0].velocity_m_sqrt_kg_per_s - ve)
            },
            cx,
        )
    })
    .expect("ModalStructure ZOH forcing must converge at 1st order");
    log_verdict(
        "fs_nlmodal::component::ModalStructure::ZOH",
        "modal-structure-zoh",
        &rep_zoh.verdict,
    );
}

// ============================================================================
// 9. Owner Registry Oracle Table Enforcement
// ============================================================================

#[test]
fn owner_registry_enforces_oracle_table() {
    let mut reg = LoweringRegistry::with_kernel_defaults();
    try_register_owner_defaults(&mut reg)
        .expect("tracked oracle table must cover every owner Component");
    reg.verify_registered_oracles()
        .expect("verified owner registrations must audit cleanly");

    // Removing ANY owner Component row from the table causes registration to refuse!
    for required in [
        "fs_mbd::component::network::ViscousNetwork",
        "fs_mbd::component::relaxation::RelaxationNetwork",
        "fs_thermal::component::ThermalTimeline",
        "fs_conduction::component::ConductionBody",
        "fs_gas::component::GasCavity",
        "fs_material::conductor::component::OhmicResistor",
        "fs_dcontact::component::ContactInterface",
        "fs_nlmodal::component::ModalStructure",
        "fs_system::elements::electrical::IdealSwitch",
        "fs_system::elements::pose_gap::PoseGap",
    ] {
        let mut pruned = ComponentOracleTable::tracked_defaults();
        assert!(
            pruned.remove(required).is_some(),
            "required owner row '{required}' must exist in tracked defaults"
        );
        let mut r = LoweringRegistry::new().with_oracle_table(pruned);
        let err = try_register_owner_defaults(&mut r).expect_err(&format!(
            "removing '{required}' must refuse owner registration"
        ));
        assert!(
            matches!(err, LoweringError::MissingOracleRow { ref component, .. } if component == required),
            "expected MissingOracleRow for '{required}', got {err}"
        );
    }
}

// ============================================================================
// 10. fs_material::conductor::component::OhmicResistor — Joule R(T) Heating,
//     Runaway Threshold I_crit, Out-of-Domain Refusal, and .fsim Lowering
// ============================================================================

#[test]
fn ohmic_resistor_joule_heating_and_runaway_order() {
    use std::collections::BTreeSet;

    use fs_matdb::PropertyKey;
    use fs_material::conductor::component::{OhmicResistor, Terminals};
    use fs_material::conductor::graph::MaterialOhmicNode;
    use fs_material::conductor::{ElectricalPropertyBasis, resolve_conductor_state_with_property};
    use fs_material::state_point::MaterialPropertySelection;
    use fs_qty::{Dims, QtyAny};
    use fs_scenario::assembly::draft::{
        DraftAssembly, DraftAssemblyInput, DraftEnvironment, DraftGeometrySource, DraftPartDecl,
        DraftPartKind, FidelityErrorBudget, FidelityPolicy, FidelityRung, PhysicsDomain,
        PrimitiveShape, SourceDecl, SourceTarget, StepPolicy, TimeHistory, TimePlan, TimeScheme,
    };
    use fs_scenario::assembly::{MaterialRef, ParameterKey, ReferenceState};
    use fs_scenario::{EntityCatalog, EntityDeclaration, FrameId, Scenario};
    use fs_system::elements::HeatCapacity;
    use fs_system::lowering::CardStore;
    use fs_system::SystemError;

    let name = canonical_component_name::<OhmicResistor>();
    assert_eq!(name, "fs_material::conductor::component::OhmicResistor");

    let pack_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/system/nickel200/nickel-200-annealed.fsmcdpk");
    let pack = NormalizedMaterialCardPack::from_bytes(
        &std::fs::read(&pack_path).expect("read nickel-200-annealed.fsmcdpk"),
    )
    .expect("decode nickel-200-annealed.fsmcdpk");
    let card = pack.card();

    // Primary-source Nickel-200 constants and exact linear knot segment [293.15, 373.15] K:
    // rho = 8890 kg/m^3, c_p = 456 J/(kg*K),
    // rho_e(293.15 K) = 9.6e-8 Ohm*m, rho_e(373.15 K) = 1.30e-7 Ohm*m.
    let t0 = 293.15_f64;
    let length_m = 1.0_f64;
    let area_m2 = 2.0e-7_f64; // Box 1.0 m x 0.5 mm x 0.4 mm
    let cap_j_k = 8890.0 * (length_m * area_m2) * 456.0;
    let rho0 = 9.6e-8_f64;
    let rho1 = 1.30e-7_f64;
    let alpha = (rho1 - rho0) / (80.0 * rho0);
    let r0 = rho0 * length_m / area_m2;

    let build_node = |terminals: Terminals| {
        let qs_temp = QuantitySpec::semantic(SemanticType::new(
            QuantityKind::AbsoluteTemperature,
            ValueForm::Static,
        ));
        let dimless = QuantitySpec::dimensional(Dims::NONE);
        let qp = QueryPoint::new()
            .with_quantity("temperature", qs_temp, t0)
            .unwrap()
            .with_quantity("engineering-reference-model", dimless, 1.0)
            .unwrap()
            .with_quantity("source-specimens-matched", dimless, 0.0)
            .unwrap()
            .with_quantity("annealed-material", dimless, 1.0)
            .unwrap()
            .with_quantity("source-constant-temperature-known", dimless, 0.0)
            .unwrap()
            .with_quantity("source-constant-heat-treatment-known", dimless, 0.0)
            .unwrap();
        let basis = ElectricalPropertyBasis::Resistivity;
        let key = PropertyKey::new("electrical-resistivity", basis.dimensions());
        let resolved = resolve_conductor_state_with_property(
            card,
            &qp,
            MaterialPropertySelection::SingleClaimOnly,
            basis,
            &key,
        )
        .expect("resolve Nickel-200 resistivity");
        let node =
            MaterialOhmicNode::try_new(card, resolved, "temperature", [173.15, 1373.15], length_m, area_m2)
                .expect("MaterialOhmicNode");
        OhmicResistor::new(node, terminals).expect("OhmicResistor")
    };

    // 1a. Constant-voltage PTC Joule heating: C dT/dt = V^2 / (R_0 (1 + alpha (T - T_0))).
    // Exact closed form: T(t) = T_0 + (sqrt(1 + 2 * alpha * V^2 * t / (C * R_0)) - 1) / alpha.
    // On a linear R(T) segment, midpoint is algebraically exact to floating-point roundoff!
    let v_drive = 1.0_f64;
    let horizon_v = 15.0_f64;
    let exact_temp_v = |t: f64| {
        t0 + ((1.0 + 2.0 * alpha * v_drive * v_drive * t / (cap_j_k * r0)).sqrt() - 1.0) / alpha
    };
    {
        let mut b = SystemBuilder::new();
        let wire = b
            .add_with_tangent("wire", build_node(Terminals::Voltage), ())
            .unwrap();
        let body = b
            .add_with_tangent("body", HeatCapacity::new(cap_j_k).unwrap(), t0)
            .unwrap();
        let pa = b.port(wire, "a").unwrap();
        let pb = b.port(wire, "b").unwrap();
        let wh = b.port(wire, "heat").unwrap();
        let bh = b.port(body, "heat").unwrap();
        b.boundary(pa, Box::new(move |_, _, out| out[0] = v_drive))
            .unwrap();
        b.boundary(pb, Box::new(|_, _, out| out[0] = 0.0)).unwrap();
        b.common_effort(bh, &[wh]).unwrap();
        let mut sys = b.seal().unwrap();
        assert!(sys.guess(wh, &[t0]));
        let dt = horizon_v / 32.0;
        with_cx(1001, |cx| {
            for _ in 0..32 {
                sys.step(dt, cx).expect("voltage Joule step");
            }
        });
        let got_t = *sys.state::<f64>(body).unwrap();
        let want_t = exact_temp_v(horizon_v);
        assert!(
            (got_t - want_t).abs() <= 1.0e-10,
            "voltage PTC exactness: got {got_t} vs exact {want_t}"
        );
        assert!(
            sys.ledger().energy_residual_j().abs() <= 1.0e-12,
            "energy residual = {}",
            sys.ledger().energy_residual_j()
        );
    }

    // 1b. Constant-current exponential heating convergence ladder:
    // C dT/dt = I^2 R_0 (1 + alpha (T - T_0)), exact T(t) = T_0 + (exp(lambda t) - 1) / alpha.
    // Midpoint (1,1) Pade approximant has exact 2nd-order O(dt^2) truncation error.
    let i_ladder = 6.0_f64;
    let horizon_i = 2.0_f64;
    let lambda_i = i_ladder * i_ladder * r0 * alpha / cap_j_k;
    let exact_temp_i = |t: f64| t0 + ((lambda_i * t).exp() - 1.0) / alpha;
    let steps_ladder = [4_usize, 8, 16, 32];
    let mut errors = Vec::with_capacity(steps_ladder.len());
    for &n_steps in &steps_ladder {
        let mut b = SystemBuilder::new();
        let wire = b
            .add_with_tangent("wire", build_node(Terminals::Current), ())
            .unwrap();
        let body = b
            .add_with_tangent("body", HeatCapacity::new(cap_j_k).unwrap(), t0)
            .unwrap();
        let pa = b.port(wire, "a").unwrap();
        let pb = b.port(wire, "b").unwrap();
        let wh = b.port(wire, "heat").unwrap();
        let bh = b.port(body, "heat").unwrap();
        b.boundary(pa, Box::new(move |_, _, out| out[0] = i_ladder))
            .unwrap();
        b.boundary(pb, Box::new(|_, _, out| out[0] = 0.0)).unwrap();
        b.common_effort(bh, &[wh]).unwrap();
        let mut sys = b.seal().unwrap();
        assert!(sys.guess(wh, &[t0]));
        let dt = horizon_i / n_steps as f64;
        with_cx(1005 + n_steps as u64, |cx| {
            for _ in 0..n_steps {
                sys.step(dt, cx).expect("current Joule step");
            }
        });
        let got_t = *sys.state::<f64>(body).unwrap();
        let want_t = exact_temp_i(horizon_i);
        assert!(got_t > t0 + 40.0 && got_t < 373.15, "got_t={got_t}");
        assert!(sys.ledger().energy_residual_j().abs() <= 1.0e-12);
        errors.push((got_t - want_t).abs());
    }
    let mut orders = Vec::new();
    for pair in errors.windows(2) {
        orders.push((pair[0] / pair[1]).log2());
    }
    let observed_order = *orders.last().unwrap();
    println!(
        "{{\"oracle_row\":\"{name}\",\"case\":\"joule-current-exponential\",\"expected\":2.000000,\"observed\":{observed_order:.6},\"tol\":{ORDER_TOL:.6},\"errors\":{errors:?}}}"
    );
    assert!(
        (observed_order - 2.0).abs() <= ORDER_TOL,
        "expected 2nd-order convergence on Joule R(T) current ODE, got {observed_order:.6} (errors={errors:?})"
    );

    // 2. Constant-current thermal runaway threshold I_crit = sqrt(G / (R_0 * alpha))
    //    with ambient cooling conductance G = 0.05 W/K.
    let g_cool = 0.05_f64;
    let i_crit = (g_cool / (r0 * alpha)).sqrt();
    for (label, current_a, t_end, tol_k) in [
        ("subcritical", 0.7 * i_crit, 5.0_f64, 5.0e-4),
        ("supercritical", 1.4 * i_crit, 2.0_f64, 5.0e-3),
    ] {
        let mut b = SystemBuilder::new();
        let wire = b
            .add_with_tangent("wire", build_node(Terminals::Current), ())
            .unwrap();
        let body = b
            .add_with_tangent("body", HeatCapacity::new(cap_j_k).unwrap(), t0)
            .unwrap();
        let cool = b
            .add_with_tangent("cool", Conductance::new(g_cool).unwrap(), ())
            .unwrap();
        let pa = b.port(wire, "a").unwrap();
        let pb = b.port(wire, "b").unwrap();
        let wh = b.port(wire, "heat").unwrap();
        let bh = b.port(body, "heat").unwrap();
        let ca = b.port(cool, "a").unwrap();
        let cb = b.port(cool, "b").unwrap();
        b.boundary(pa, Box::new(move |_, _, out| out[0] = current_a))
            .unwrap();
        b.boundary(pb, Box::new(|_, _, out| out[0] = 0.0)).unwrap();
        b.boundary(cb, Box::new(move |_, _, out| out[0] = t0))
            .unwrap();
        b.common_effort(bh, &[wh, ca]).unwrap();
        let mut sys = b.seal().unwrap();
        assert!(sys.guess(wh, &[t0]));
        assert!(sys.guess(ca, &[t0]));
        let n_steps = 200_usize;
        let dt = t_end / n_steps as f64;
        with_cx(1020, |cx| {
            for _ in 0..n_steps {
                sys.step(dt, cx).expect("runaway regime step");
            }
        });
        let got_t = *sys.state::<f64>(body).unwrap();
        let a_lin = (current_a * current_a * r0 * alpha - g_cool) / cap_j_k;
        let q0 = current_a * current_a * r0;
        let want_t = t0 + (q0 / (cap_j_k * a_lin)) * ((a_lin * t_end).exp() - 1.0);
        assert!(got_t < 373.15, "{label}: stayed inside linear knot segment ({got_t})");
        assert!(
            (got_t - want_t).abs() <= tol_k,
            "{label}: got {got_t} vs exact {want_t} (diff {})",
            (got_t - want_t).abs()
        );
        assert!(sys.ledger().energy_residual_j().abs() <= 1.0e-12);
    }

    // 3. Planted runaway past 1373.15 K triggers a typed out-of-domain refusal (no extrapolation).
    {
        let mut b = SystemBuilder::new();
        let wire = b
            .add_with_tangent("wire", build_node(Terminals::Current), ())
            .unwrap();
        let body = b
            .add_with_tangent("body", HeatCapacity::new(cap_j_k).unwrap(), 1350.0)
            .unwrap();
        let pa = b.port(wire, "a").unwrap();
        let pb = b.port(wire, "b").unwrap();
        let wh = b.port(wire, "heat").unwrap();
        let bh = b.port(body, "heat").unwrap();
        b.boundary(pa, Box::new(|_, _, out| out[0] = 20.0)).unwrap();
        b.boundary(pb, Box::new(|_, _, out| out[0] = 0.0)).unwrap();
        b.common_effort(bh, &[wh]).unwrap();
        let mut sys = b.seal().unwrap();
        assert!(sys.guess(wh, &[1350.0]));
        let mut refused = false;
        with_cx(1030, |cx| {
            for _ in 0..20 {
                match sys.step(0.5, cx) {
                    Ok(_) => {}
                    Err(SystemError::Component { node, .. }) if node == "wire" => {
                        refused = true;
                        break;
                    }
                    Err(other) => panic!("unexpected error on runaway limit: {other}"),
                }
            }
        });
        assert!(refused, "runaway past 1373.15 K must produce typed OhmicResistor refusal");
    }

    // 4. Declarative DraftAssembly lowering via owners::ohmic for both voltage and current drives.
    let mut cards = CardStore::new();
    let card_hash = cards.insert_material(card.clone());
    let mut reg = LoweringRegistry::with_kernel_defaults();
    try_register_owner_defaults(&mut reg).expect("register owner defaults");

    for (port_name, drive_qty, exact_end) in [
        ("voltage", QtyAny::new(v_drive, Dims([2, 1, -3, 0, -1, 0])), exact_temp_v(horizon_v)),
        (
            "current",
            QtyAny::new(2.0, Dims([0, 0, 0, 0, 1, 0])),
            t0 + (((2.0 * 2.0 * r0 * alpha * 5.0) / cap_j_k).exp() - 1.0) / alpha,
        ),
    ] {
        let horizon = if port_name == "voltage" { horizon_v } else { 5.0 };
        let dt = horizon / 64.0;
        let mut catalog = EntityCatalog::new();
        let root = catalog
            .declare(EntityDeclaration::assembly(&format!("ohmic_wire_{port_name}")))
            .unwrap();
        let wire_id = catalog
            .declare(EntityDeclaration::part(root, "wire"))
            .unwrap();
        let temp_dims = Dims([0, 0, 0, 1, 0, 0]);
        let mat_ref = MaterialRef {
            card: card_hash,
            query_point: vec![
                (ParameterKey::new("temperature", temp_dims), QtyAny::new(t0, temp_dims)),
                (
                    ParameterKey::new("engineering-reference-model", Dims::NONE),
                    QtyAny::dimensionless(1.0),
                ),
                (
                    ParameterKey::new("source-specimens-matched", Dims::NONE),
                    QtyAny::dimensionless(0.0),
                ),
                (
                    ParameterKey::new("annealed-material", Dims::NONE),
                    QtyAny::dimensionless(1.0),
                ),
                (
                    ParameterKey::new("source-constant-temperature-known", Dims::NONE),
                    QtyAny::dimensionless(0.0),
                ),
                (
                    ParameterKey::new("source-constant-heat-treatment-known", Dims::NONE),
                    QtyAny::dimensionless(0.0),
                ),
            ],
            frame: FrameId(0),
            layer: None,
            unknown: vec![],
        };
        let mut env = DraftEnvironment::earth_lab_air();
        env.base.ambient_temperature = QtyAny::new(t0, temp_dims);
        let scenario = Scenario::new(&format!("ohmic_wire_{port_name}"), 1, env.base.clone());
        let draft = DraftAssembly::admit(
            DraftAssemblyInput {
                name: format!("ohmic_wire_{port_name}"),
                root,
                catalog,
                reference_state: Some(ReferenceState::Assembled),
                environment: env,
                time_plan: TimePlan {
                    horizon: QtyAny::new(horizon, Dims([0, 0, 1, 0, 0, 0])),
                    step_policy: StepPolicy::Fixed {
                        dt: QtyAny::new(dt, Dims([0, 0, 1, 0, 0, 0])),
                    },
                    default_sample_rate: QtyAny::new(1.0 / dt, Dims([0, 0, -1, 0, 0, 0])),
                    scheme: TimeScheme::Explicit,
                },
                parts: vec![DraftPartDecl {
                    entity: wire_id,
                    name: "wire".into(),
                    kind: DraftPartKind::Solid,
                    geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                        lx: QtyAny::new(1.0, Dims([1, 0, 0, 0, 0, 0])),
                        ly: QtyAny::new(5.0e-4, Dims([1, 0, 0, 0, 0, 0])),
                        lz: QtyAny::new(4.0e-4, Dims([1, 0, 0, 0, 0, 0])),
                    }),
                    materials: vec![mat_ref],
                    physics: BTreeSet::from([PhysicsDomain::Thermal, PhysicsDomain::Electromagnetics]),
                    fidelity: FidelityPolicy {
                        rungs: vec![FidelityRung::Lumped],
                        error_budget: FidelityErrorBudget {
                            relative_tol: 1.0e-6,
                            absolute_tol: QtyAny::dimensionless(1.0e-12),
                            max_work_units: Some(128),
                        },
                    },
                    uncertainty: vec![],
                    initial: None,
                }],
                joints: Vec::new(),
                gear_meshes: Vec::new(),
                interfaces: Vec::new(),
                sources: vec![SourceDecl {
                    name: "drive".into(),
                    target: SourceTarget::Port {
                        entity: wire_id,
                        port: port_name.into(),
                    },
                    history: TimeHistory::Constant(drive_qty),
                }],
                probes: Vec::new(),
                controllers: Vec::new(),
            },
            &scenario,
        )
        .expect("admit ohmic wire draft");

        let mut lowered = reg.lower(&draft, &cards).expect("lower ohmic wire draft");
        lowered
            .receipt
            .verify_completeness()
            .expect("ohmic lowering provenance receipt must be complete");
        with_cx(1040, |cx| {
            for _ in 0..64 {
                lowered.system.step(dt, cx).expect("lowered ohmic step");
            }
        });
        let therm_node = lowered.node_map["wire.thermal"];
        let got_t = *lowered.system.state::<f64>(therm_node).unwrap();
        assert!(
            (got_t - exact_end).abs() <= 5.0e-3,
            "lowered {port_name}: got {got_t} vs exact {exact_end}"
        );
        assert!(
            lowered.system.ledger().energy_residual_j().abs() <= 1.0e-12,
            "lowered {port_name} energy residual: {}",
            lowered.system.ledger().energy_residual_j()
        );
    }
}
