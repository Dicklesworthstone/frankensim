//! Closed-form convergence order oracles for all physics-owner Components
//! used by the gallery and owner lowering registry
//! (`frankensim-rc-1109-root-3gc12.14.1`).
//!
//! Run with:
//! `cargo test -p fs-system --features slices,plate-slices,conduction-slices --test owner_component_oracles -- --nocapture`

#![deny(unsafe_code)]

#[path = "support/conduction_oracle.rs"]
mod conduction_oracle;

use core::f64::consts::PI;
use core::num::NonZeroUsize;
use std::path::Path;

use fs_alloc::{ArenaConfig, ArenaPool};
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
    let (row, verdict) = conduction_oracle::conduction_body_diffusion();
    log_verdict(
        &row.component,
        "conduction-body-neumann-eigenmode",
        &verdict,
    );
}

#[test]
fn enthalpy_body_diffusion_decay_temporal_order() {
    let (row, verdict) = conduction_oracle::enthalpy_body_diffusion();
    log_verdict(&row.component, "enthalpy-body-neumann-eigenmode", &verdict);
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
    use fs_system::SystemError;
    use fs_system::elements::HeatCapacity;
    use fs_system::lowering::CardStore;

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
        let node = MaterialOhmicNode::try_new(
            card,
            resolved,
            "temperature",
            [173.15, 1373.15],
            length_m,
            area_m2,
        )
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
        assert!(
            got_t < 373.15,
            "{label}: stayed inside linear knot segment ({got_t})"
        );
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
        assert!(
            refused,
            "runaway past 1373.15 K must produce typed OhmicResistor refusal"
        );
    }

    // 4. Declarative DraftAssembly lowering via owners::ohmic for both voltage and current drives.
    let mut cards = CardStore::new();
    let card_hash = cards.insert_material(card.clone());
    let mut reg = LoweringRegistry::with_kernel_defaults();
    try_register_owner_defaults(&mut reg).expect("register owner defaults");

    for (port_name, drive_qty, exact_end) in [
        (
            "voltage",
            QtyAny::new(v_drive, Dims([2, 1, -3, 0, -1, 0])),
            exact_temp_v(horizon_v),
        ),
        (
            "current",
            QtyAny::new(2.0, Dims([0, 0, 0, 0, 1, 0])),
            t0 + (((2.0 * 2.0 * r0 * alpha * 5.0) / cap_j_k).exp() - 1.0) / alpha,
        ),
    ] {
        let horizon = if port_name == "voltage" {
            horizon_v
        } else {
            5.0
        };
        let dt = horizon / 64.0;
        let mut catalog = EntityCatalog::new();
        let root = catalog
            .declare(EntityDeclaration::assembly(&format!(
                "ohmic_wire_{port_name}"
            )))
            .unwrap();
        let wire_id = catalog
            .declare(EntityDeclaration::part(root, "wire"))
            .unwrap();
        let temp_dims = Dims([0, 0, 0, 1, 0, 0]);
        let mat_ref = MaterialRef {
            card: card_hash,
            query_point: vec![
                (
                    ParameterKey::new("temperature", temp_dims),
                    QtyAny::new(t0, temp_dims),
                ),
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
                    physics: BTreeSet::from([
                        PhysicsDomain::Thermal,
                        PhysicsDomain::Electromagnetics,
                    ]),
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
                    nuclear_data: None,
                    gravcomp: None,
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

// ============================================================================
// 11. fs_tribo::journal::component::JournalBearing (Sommerfeld 1904 + live mu(T))
// ============================================================================

#[test]
fn sommerfeld_journal_bearing_conformance_order_live_card_and_lowering() {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    use fs_material::state_point::MaterialPropertySelection;
    use fs_ports::component::conformance::{
        Case, LadderSide, OrderGate, RefinementLadder, check_component, check_port_tangent,
    };
    use fs_qty::{Dims, QtyAny};
    use fs_scenario::assembly::draft::{
        DraftAssembly, DraftAssemblyInput, DraftEnvironment, DraftGeometrySource,
        DraftInitialState, DraftInterfaceDecl, DraftInterfaceKind, DraftPartDecl, DraftPartKind,
        FidelityErrorBudget, FidelityPolicy, FidelityRung, JointDecl, JointKind, PhysicsDomain,
        PrimitiveShape, StepPolicy, ThirdBodyDecl, TimePlan, TimeScheme,
    };
    use fs_scenario::assembly::{MaterialRef, ParameterKey, ReferenceState};
    use fs_scenario::entity::InterfacePair;
    use fs_scenario::{EntityCatalog, EntityDeclaration, FrameId, Scenario};
    use fs_system::elements::{HeatCapacity, Mass, Motion};
    use fs_system::lowering::CardStore;
    use fs_tribo::journal::JournalGeometry;
    use fs_tribo::journal::component::{
        JournalBearing, JournalViscositySource, sommerfeld_torque_multiplier,
    };

    let name = canonical_component_name::<JournalBearing>();
    assert_eq!(name, "fs_tribo::journal::component::JournalBearing");

    // 1. Exact Sommerfeld (1904) identities & planted bad parameter refusals.
    let geom = JournalGeometry {
        inner_radius_m: 0.025,
        outer_radius_m: 0.0252,
        length_m: 0.05,
    };
    assert!((sommerfeld_torque_multiplier(0.0).unwrap() - 1.0).abs() <= 1.0e-15);
    assert!(sommerfeld_torque_multiplier(-0.01).is_err());
    assert!(sommerfeld_torque_multiplier(1.0).is_err());
    assert!(sommerfeld_torque_multiplier(f64::NAN).is_err());
    assert!(
        JournalBearing::constant(
            JournalGeometry {
                inner_radius_m: 0.025,
                outer_radius_m: 0.025, // zero clearance
                length_m: 0.05,
            },
            0.5,
            0.02,
        )
        .is_err()
    );
    assert!(JournalBearing::constant(geom, 0.5, 0.0).is_err());

    let eps = 0.5;
    let mu_const = 0.018236;
    let bearing_const = JournalBearing::constant(geom, eps, mu_const).expect("constant bearing");
    let expected_mult =
        2.0 * (1.0 + 2.0 * eps * eps) / ((2.0 + eps * eps) * (1.0 - eps * eps).sqrt());
    assert!((bearing_const.sommerfeld_multiplier() - expected_mult).abs() <= 1.0e-15);
    let expected_fric = (1.0 + 2.0 * eps * eps) / (3.0 * eps);
    assert!(
        (bearing_const.petrov_sommerfeld_friction_number().unwrap() - expected_fric).abs()
            <= 1.0e-15
    );
    let c = geom.outer_radius_m - geom.inner_radius_m;
    let omega_ref = 100.0;
    let expected_load =
        (12.0 * PI * mu_const * omega_ref * geom.length_m * geom.inner_radius_m.powi(3) / (c * c))
            * (eps / ((2.0 + eps * eps) * (1.0 - eps * eps).sqrt()));
    assert!(
        (bearing_const.sommerfeld_load_n(mu_const, omega_ref) - expected_load).abs() <= 1.0e-11
    );

    // 2. Full fs-ports conformance (check_component + check_port_tangent + mask audits)
    //    on BOTH constant and live-card Shell Heat Transfer Oil S2 bearings.
    let const_inputs = [120.0, -15.0, 323.15];
    let const_case = Case {
        state: &(),
        stale: &(),
        dt_s: 1.0e-3,
        inputs: &const_inputs,
    };
    with_cx(1101, |cx| {
        check_component(&bearing_const, &const_case, cx).unwrap();
        check_port_tangent(&bearing_const, &const_case, 1.0e-6, 1.0e-5, cx).unwrap();
    });

    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let oil_pack_bytes = std::fs::read(
        repo_root.join("examples/assemblies/packs/shell-heat-transfer-oil-s2-2011.fsmcdpk"),
    )
    .expect("read Shell S2 oil pack");
    let oil_pack = NormalizedMaterialCardPack::from_bytes(&oil_pack_bytes).expect("parse oil pack");
    let oil_card = Arc::new(oil_pack.card().clone());
    let abs_temp_spec = QuantitySpec::semantic(SemanticType::new(
        QuantityKind::AbsoluteTemperature,
        ValueForm::Static,
    ));
    let dimless_spec = QuantitySpec::dimensional(Dims::NONE);
    let oil_qp = QueryPoint::new()
        .with_quantity("temperature", abs_temp_spec, 323.15)
        .unwrap()
        .with_quantity("source-formulation-shell-s2-2011", dimless_spec, 1.0)
        .unwrap()
        .with_quantity("phase-liquid", dimless_spec, 1.0)
        .unwrap()
        .with_quantity("source-pressure-known", dimless_spec, 0.0)
        .unwrap()
        .with_quantity("aged-oil", dimless_spec, 0.0)
        .unwrap();
    let bearing_live = JournalBearing::from_card(
        "shell_s2_bearing",
        geom,
        eps,
        Arc::clone(&oil_card),
        &oil_qp,
        Some("temperature".to_owned()),
        JournalViscositySource::DensityTimesKinematic {
            density_property: "density".to_owned(),
            kinematic_property: "kinematic_viscosity".to_owned(),
        },
        MaterialPropertySelection::SingleClaimOnly,
    )
    .expect("live Shell S2 bearing");
    assert!(bearing_live.is_temperature_dependent());
    let (mu_323, dmu_323) = bearing_live
        .viscosity_and_slope(323.15)
        .expect("mu at 323.15 K");
    assert!(
        mu_323 > 0.01 && mu_323 < 0.03,
        "unexpected Shell S2 mu={mu_323}"
    );
    assert!(
        dmu_323 < 0.0,
        "oil viscosity must decrease with temperature, got {dmu_323}"
    );

    with_cx(1102, |cx| {
        check_component(&bearing_live, &const_case, cx).unwrap();
        check_port_tangent(&bearing_live, &const_case, 1.0e-5, 1.0e-4, cx).unwrap();
    });

    // Planted out-of-domain temperature (500 K > 473.15 K Shell S2 ceiling) must refuse loudly.
    assert!(
        bearing_live.viscosity_and_slope(500.0).is_err(),
        "out-of-domain oil temperature 500 K must refuse"
    );
    let mut ood_out = [0.0; 3];
    let mut ood_st = ();
    let ood_res = with_cx(1103, |cx| {
        bearing_live.propose(
            &(),
            1.0e-3,
            &[100.0, 0.0, 500.0],
            &mut ood_st,
            &mut ood_out,
            cx,
        )
    });
    assert!(ood_res.is_err(), "propose at 500 K must refuse");

    // 3. Closed-form 2nd-order Sommerfeld spindown convergence ladder:
    //    I * d(omega)/dt = -K_geom * mu * omega => omega(t) = omega_0 * exp(-K_geom * mu / I * t),
    //    T(t) = T_0 + 0.5 * I * (omega_0^2 - omega(t)^2) / C_th.
    let inertia = 8.0e-5;
    let c_th = 1.5;
    let omega_0 = 200.0;
    let t_0 = 323.15;
    let horizon = 0.2;
    let rate = bearing_const.torque_factor_m3() * mu_const / inertia;
    let exact_omega = omega_0 * (-rate * horizon).exp();
    let exact_temp = t_0 + 0.5 * inertia * (omega_0 * omega_0 - exact_omega * exact_omega) / c_th;

    let mut dts = Vec::new();
    let mut errs = Vec::new();
    for steps in [16_usize, 32, 64, 128] {
        let dt = horizon / (steps as f64);
        let mut b = SystemBuilder::new();
        let shaft = b
            .add_with_tangent(
                "shaft",
                Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, inertia).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: omega_0,
                },
            )
            .unwrap();
        let jb = b
            .add_with_tangent("bearing", bearing_const.clone(), ())
            .unwrap();
        let housing = b
            .add_with_tangent("housing", HeatCapacity::new(c_th).unwrap(), t_0)
            .unwrap();
        b.bond(b.port(shaft, "p").unwrap(), b.port(jb, "a").unwrap())
            .unwrap();
        b.boundary(b.port(jb, "b").unwrap(), Box::new(|_, _, v| v[0] = 0.0))
            .unwrap();
        b.bond(
            b.port(jb, "heat").unwrap(),
            b.port(housing, "heat").unwrap(),
        )
        .unwrap();
        let mut sys = b.seal().unwrap();
        assert!(sys.guess(sys.port(jb, "heat").unwrap(), &[t_0]));
        assert!(
            sys.execution_plan().blocks[0].linear_core_cached,
            "constant-viscosity JournalBearing must cache its linear core"
        );
        with_cx(1104, |cx| {
            for _ in 0..steps {
                sys.step(dt, cx).expect("spindown step");
            }
        });
        assert!(sys.ledger().energy_residual_j().abs() <= 1.0e-12);
        let w_end = sys.state::<Motion>(shaft).unwrap().velocity_m_s;
        let t_end = *sys.state::<f64>(housing).unwrap();
        dts.push(dt);
        errs.push((w_end - exact_omega).hypot(t_end - exact_temp));
    }
    let ladder = RefinementLadder::new(dts.clone(), errs.clone()).expect("strict ladder");
    let verdict = OrderGate { theoretical: 2.0 }
        .check("sommerfeld-journal-spindown", LadderSide::Primal, &ladder)
        .expect("Sommerfeld spindown must converge at 2nd order");
    log_verdict(&name, "sommerfeld-journal-spindown", &verdict);
    assert!(
        OrderGate { theoretical: 3.0 }
            .check("sommerfeld-journal-neg-order3", LadderSide::Primal, &ladder)
            .is_err(),
        "order-3 gate must refuse 2nd-order midpoint rule"
    );

    // 4. Live two-way thermo-hydrodynamic Shell S2 coupling vs frozen viscosity:
    //    heating reduces oil viscosity mu(T), so the shaft spins down slower than frozen mu(T_0).
    let run_live_vs_frozen = |live: bool| -> (f64, f64) {
        let mut b = SystemBuilder::new();
        let shaft = b
            .add_with_tangent(
                "shaft",
                Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, inertia).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: omega_0,
                },
            )
            .unwrap();
        let jb_comp = if live {
            bearing_live.clone()
        } else {
            JournalBearing::constant(geom, eps, mu_323).unwrap()
        };
        let jb = b.add_with_tangent("bearing", jb_comp, ()).unwrap();
        let housing = b
            .add_with_tangent("housing", HeatCapacity::new(0.4).unwrap(), t_0)
            .unwrap();
        b.bond(b.port(shaft, "p").unwrap(), b.port(jb, "a").unwrap())
            .unwrap();
        b.boundary(b.port(jb, "b").unwrap(), Box::new(|_, _, v| v[0] = 0.0))
            .unwrap();
        b.bond(
            b.port(jb, "heat").unwrap(),
            b.port(housing, "heat").unwrap(),
        )
        .unwrap();
        let mut sys = b.seal().unwrap();
        assert!(sys.guess(sys.port(jb, "heat").unwrap(), &[t_0]));
        let dt = horizon / 64.0;
        with_cx(1105, |cx| {
            for _ in 0..64 {
                sys.step(dt, cx).expect("thermo-hydrodynamic step");
            }
        });
        assert!(sys.ledger().energy_residual_j().abs() <= 1.0e-12);
        (
            sys.state::<Motion>(shaft).unwrap().velocity_m_s,
            *sys.state::<f64>(housing).unwrap(),
        )
    };
    let (w_live, t_live) = run_live_vs_frozen(true);
    let (w_frozen, t_frozen) = run_live_vs_frozen(false);
    assert!(
        t_live > t_0 + 3.0,
        "bearing housing should heat > 3 K, got {} K",
        t_live - t_0
    );
    assert!(
        w_live > w_frozen + 1.0,
        "live mu(T) thinning must leave higher shaft speed: live={w_live} vs frozen={w_frozen}"
    );
    assert!(
        t_live < t_frozen,
        "slower spindown leaves more shaft KE so less dissipated heat: live={t_live} vs frozen={t_frozen}"
    );

    // 5. End-to-end declarative DraftAssembly lowering via owners::journal.
    let al_bytes = std::fs::read(
        repo_root.join("examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk"),
    )
    .expect("read pure Al thermal pack");
    let al_pack = NormalizedMaterialCardPack::from_bytes(&al_bytes).expect("parse Al pack");
    let al_hash = al_pack.card().content_hash();
    let oil_hash = oil_pack.card().content_hash();

    let mut cards = CardStore::new();
    cards.insert_material(al_pack.card().clone());
    cards.insert_material(oil_pack.card().clone());

    let mut reg = LoweringRegistry::with_kernel_defaults();
    try_register_owner_defaults(&mut reg).expect("register owner defaults including journal");

    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("sommerfeld_journal_draft"))
        .unwrap();
    let shaft_id = catalog
        .declare(EntityDeclaration::part(root, "shaft"))
        .unwrap();
    let frame_id = catalog
        .declare(EntityDeclaration::part(root, "frame"))
        .unwrap();
    let housing_id = catalog
        .declare(EntityDeclaration::part(root, "housing"))
        .unwrap();
    let shaft_surf = catalog
        .declare(EntityDeclaration::surface(shaft_id, "journal_face"))
        .unwrap();
    let frame_surf = catalog
        .declare(EntityDeclaration::surface(frame_id, "ground_face"))
        .unwrap();
    let housing_surf = catalog
        .declare(EntityDeclaration::surface(housing_id, "housing_face"))
        .unwrap();
    let bearing_id = catalog
        .declare(EntityDeclaration::interface(
            root,
            "bearing",
            InterfacePair::ordered(shaft_surf, frame_surf),
        ))
        .unwrap();
    let route_id = catalog
        .declare(EntityDeclaration::interface(
            root,
            "bearing_heat",
            InterfacePair::ordered(shaft_surf, housing_surf),
        ))
        .unwrap();

    let len_dims = Dims([1, 0, 0, 0, 0, 0]);
    let temp_dims = Dims([0, 0, 0, 1, 0, 0]);
    let vel_dims = Dims([1, 0, -1, 0, 0, 0]);
    let ang_vel_dims = Dims([0, 0, -1, 0, 0, 0]);
    let power_dims = Dims([2, 1, -3, 0, 0, 0]);

    let al_ref = MaterialRef {
        card: al_hash,
        query_point: vec![(
            ParameterKey::new("T", temp_dims),
            QtyAny::new(293.15, temp_dims),
        )],
        frame: FrameId(0),
        layer: None,
        unknown: vec![],
    };
    let mut env = DraftEnvironment::earth_lab_air();
    env.base.ambient_temperature = QtyAny::new(t_0, temp_dims);
    let scenario = Scenario::new("sommerfeld_journal_draft", 1, env.base.clone());
    let dt = 0.0025;
    let draft = DraftAssembly::admit(
        DraftAssemblyInput {
            name: "sommerfeld_journal_draft".into(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Unloaded),
            environment: env,
            time_plan: TimePlan {
                horizon: QtyAny::new(0.25, Dims([0, 0, 1, 0, 0, 0])),
                step_policy: StepPolicy::Fixed {
                    dt: QtyAny::new(dt, Dims([0, 0, 1, 0, 0, 0])),
                },
                default_sample_rate: QtyAny::new(400.0, Dims([0, 0, -1, 0, 0, 0])),
                scheme: TimeScheme::Explicit,
            },
            parts: vec![
                DraftPartDecl {
                    entity: frame_id,
                    name: "frame".into(),
                    kind: DraftPartKind::DrivenBody,
                    geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                        lx: QtyAny::new(0.08, len_dims),
                        ly: QtyAny::new(0.08, len_dims),
                        lz: QtyAny::new(0.06, len_dims),
                    }),
                    materials: vec![],
                    physics: BTreeSet::from([PhysicsDomain::Mechanics]),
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
                    nuclear_data: None,
                    gravcomp: None,
                },
                DraftPartDecl {
                    entity: shaft_id,
                    name: "shaft".into(),
                    kind: DraftPartKind::RigidBody,
                    geometry: DraftGeometrySource::Primitive(PrimitiveShape::Cylinder {
                        radius: QtyAny::new(0.025, len_dims),
                        height: QtyAny::new(0.05, len_dims),
                    }),
                    materials: vec![al_ref.clone()],
                    physics: BTreeSet::from([PhysicsDomain::Mechanics]),
                    fidelity: FidelityPolicy {
                        rungs: vec![FidelityRung::Lumped],
                        error_budget: FidelityErrorBudget {
                            relative_tol: 1.0e-6,
                            absolute_tol: QtyAny::dimensionless(1.0e-12),
                            max_work_units: Some(128),
                        },
                    },
                    uncertainty: vec![],
                    initial: Some(DraftInitialState {
                        position: [QtyAny::new(0.0, len_dims); 3],
                        orientation: [1.0, 0.0, 0.0, 0.0],
                        linear_velocity: [QtyAny::new(0.0, vel_dims); 3],
                        angular_velocity: [
                            QtyAny::new(0.0, ang_vel_dims),
                            QtyAny::new(0.0, ang_vel_dims),
                            QtyAny::new(omega_0, ang_vel_dims),
                        ],
                        temperature: None,
                        fission_power: None,
                    }),
                    nuclear_data: None,
                    gravcomp: None,
                },
                DraftPartDecl {
                    entity: housing_id,
                    name: "housing".into(),
                    kind: DraftPartKind::Solid,
                    geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                        lx: QtyAny::new(0.01, len_dims),
                        ly: QtyAny::new(0.01, len_dims),
                        lz: QtyAny::new(0.005, len_dims),
                    }),
                    materials: vec![al_ref],
                    physics: BTreeSet::from([PhysicsDomain::Thermal]),
                    fidelity: FidelityPolicy {
                        rungs: vec![FidelityRung::Lumped],
                        error_budget: FidelityErrorBudget {
                            relative_tol: 1.0e-6,
                            absolute_tol: QtyAny::dimensionless(1.0e-12),
                            max_work_units: Some(128),
                        },
                    },
                    uncertainty: vec![],
                    initial: Some(DraftInitialState {
                        position: [QtyAny::new(0.0, len_dims); 3],
                        orientation: [1.0, 0.0, 0.0, 0.0],
                        linear_velocity: [QtyAny::new(0.0, vel_dims); 3],
                        angular_velocity: [QtyAny::new(0.0, ang_vel_dims); 3],
                        temperature: Some(QtyAny::new(t_0, temp_dims)),
                        fission_power: None,
                    }),
                    nuclear_data: None,
                    gravcomp: None,
                },
            ],
            joints: vec![JointDecl {
                name: "spindle".into(),
                parent: root,
                child: shaft_id,
                frame: FrameId(0),
                kind: JointKind::Revolute,
                axis: [0.0, 0.0, 1.0],
                pitch: None,
                limits: None,
                damping: None,
                stiffness: None,
                spring: None,
                rest: None,
                armature: None,
                frictionloss: None,
            }],
            gear_meshes: Vec::new(),
            interfaces: vec![
                DraftInterfaceDecl {
                    entity: bearing_id,
                    name: "bearing".into(),
                    feature_a: shaft_surf,
                    feature_b: frame_surf,
                    kind: DraftInterfaceKind::ShearFilm {
                        third_body: ThirdBodyDecl {
                            material_card: oil_hash,
                            film_thickness: QtyAny::new(0.0002, len_dims),
                            query_point: vec![
                                (
                                    ParameterKey::new("temperature", temp_dims),
                                    QtyAny::new(t_0, temp_dims),
                                ),
                                (
                                    ParameterKey::new(
                                        "source-formulation-shell-s2-2011",
                                        Dims::NONE,
                                    ),
                                    QtyAny::dimensionless(1.0),
                                ),
                                (
                                    ParameterKey::new("phase-liquid", Dims::NONE),
                                    QtyAny::dimensionless(1.0),
                                ),
                                (
                                    ParameterKey::new("source-pressure-known", Dims::NONE),
                                    QtyAny::dimensionless(0.0),
                                ),
                                (
                                    ParameterKey::new("aged-oil", Dims::NONE),
                                    QtyAny::dimensionless(0.0),
                                ),
                            ],
                        },
                        state: vec![
                            (
                                ParameterKey::new("inner_radius", len_dims),
                                QtyAny::new(0.025, len_dims),
                            ),
                            (
                                ParameterKey::new("length", len_dims),
                                QtyAny::new(0.05, len_dims),
                            ),
                            (
                                ParameterKey::new("eccentricity_ratio", Dims::NONE),
                                QtyAny::dimensionless(0.5),
                            ),
                        ],
                    },
                },
                DraftInterfaceDecl {
                    entity: route_id,
                    name: "bearing_heat".into(),
                    feature_a: shaft_surf,
                    feature_b: housing_surf,
                    kind: DraftInterfaceKind::HeatRoute {
                        state: vec![(
                            ParameterKey::new("fraction", Dims::NONE),
                            QtyAny::dimensionless(1.0),
                        )],
                    },
                },
            ],
            sources: Vec::new(),
            probes: Vec::new(),
            controllers: Vec::new(),
        },
        &scenario,
    )
    .expect("admit sommerfeld journal draft");

    let mut lowered = reg
        .lower(&draft, &cards)
        .expect("lower sommerfeld journal draft");
    lowered
        .receipt
        .verify_completeness()
        .expect("journal bearing provenance receipt must be complete");
    assert!(
        lowered.node_map.contains_key("interface.bearing"),
        "expected lowered JournalBearing node"
    );
    with_cx(1106, |cx| {
        for _ in 0..100 {
            lowered.system.step(dt, cx).expect("lowered journal step");
        }
    });
    assert!(
        lowered.system.ledger().energy_residual_j().abs() <= 1.0e-12,
        "lowered journal energy residual: {}",
        lowered.system.ledger().energy_residual_j()
    );
    let shaft_node = lowered.node_map["shaft"];
    let housing_node = lowered.node_map["housing"];
    let w_final = lowered
        .system
        .state::<Motion>(shaft_node)
        .unwrap()
        .velocity_m_s;
    let t_final = *lowered.system.state::<f64>(housing_node).unwrap();
    assert!(
        w_final > 15.0 && w_final < 45.0,
        "unexpected final spin {w_final}"
    );
    assert!(
        t_final > t_0 + 1.0 && t_final < t_0 + 2.0,
        "unexpected final housing T={t_final}"
    );
}

// ============================================================================
// 12. fs_em::conduction::eddy_brake_component::EddyCurrentBrake (2-D FEEC + live sigma(T))
// ============================================================================

#[test]
fn eddy_current_brake_feec_order_live_card_and_lowering() {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    use fs_em::conduction::eddy_brake_component::{
        EddyBrakeConfig, EddyCurrentBrake, EddyMotionKind,
    };
    use fs_material::conductor::ElectricalPropertyBasis;
    use fs_material::state_point::MaterialPropertySelection;
    use fs_ports::component::conformance::{
        Case, LadderSide, OrderGate, RefinementLadder, check_component, check_port_tangent,
    };
    use fs_qty::{Dims, QtyAny};
    use fs_scenario::assembly::draft::{
        DraftAssembly, DraftAssemblyInput, DraftEnvironment, DraftGeometrySource,
        DraftInitialState, DraftPartDecl, DraftPartKind, FidelityErrorBudget, FidelityPolicy,
        FidelityRung, PhysicsDomain, PrimitiveShape, SourceDecl, SourceTarget, StepPolicy,
        TimeHistory, TimePlan, TimeScheme,
    };
    use fs_scenario::assembly::{MaterialRef, ParameterKey, ReferenceState};
    use fs_scenario::{EntityCatalog, EntityDeclaration, FrameId, Scenario};
    use fs_system::elements::{HeatCapacity, Mass, Motion};
    use fs_system::lowering::CardStore;

    let name = canonical_component_name::<EddyCurrentBrake>();
    assert_eq!(
        name,
        "fs_em::conduction::eddy_brake_component::EddyCurrentBrake"
    );

    // 1. Exact physics limits & planted bad configs:
    //    (a) Uniform B_z over the ENTIRE insulated plate screens V = -u*B*y => G_em = 0!
    let full_pole = EddyBrakeConfig {
        plate_length_x_m: 0.16,
        plate_width_y_m: 0.10,
        thickness_m: 0.004,
        pole_length_x_m: 0.16,
        pole_width_y_m: 0.10,
        flux_density_t: 0.8,
        nx: 8,
        ny: 6,
        motion: EddyMotionKind::Translational,
    };
    let screened = EddyCurrentBrake::constant(full_pole, 1.0e7).expect("uniform pole");
    assert!(
        screened.feec_braking_factor_t2_m3() <= 1.0e-12,
        "uniform B over insulated plate must screen EMF with 0 braking, got {}",
        screened.feec_braking_factor_t2_m3()
    );

    //    (b) Planted refusals: pole > plate, zero B, zero conductivity, nx < 2.
    let mut bad_pole = full_pole;
    bad_pole.pole_length_x_m = 0.20;
    assert!(EddyCurrentBrake::constant(bad_pole, 1.0e7).is_err());
    let mut bad_b = full_pole;
    bad_b.flux_density_t = 0.0;
    assert!(EddyCurrentBrake::constant(bad_b, 1.0e7).is_err());
    assert!(EddyCurrentBrake::constant(full_pole, 0.0).is_err());

    //    (c) Localized pole footprint: emergent 2-D FEEC return-path factor alpha in (0, 1)
    //        and monotone mesh convergence under h -> h/2 refinement.
    let mut alphas = Vec::new();
    for (nx, ny) in [(8_usize, 6_usize), (16, 12), (32, 24)] {
        let cfg = EddyBrakeConfig {
            plate_length_x_m: 0.16,
            plate_width_y_m: 0.10,
            thickness_m: 0.004,
            pole_length_x_m: 0.06,
            pole_width_y_m: 0.05,
            flux_density_t: 0.6,
            nx,
            ny,
            motion: EddyMotionKind::Translational,
        };
        let b = EddyCurrentBrake::constant(cfg, 1.0e7).expect("feec brake");
        let a = b.return_path_factor();
        assert!(
            a > 0.1 && a < 0.9,
            "emergent alpha must lie strictly in (0,1), got {a}"
        );
        assert!(b.feec_power_balance_residual_w() <= 1.0e-10);
        alphas.push(a);
    }
    let diff_coarse = (alphas[1] - alphas[0]).abs();
    let diff_fine = (alphas[2] - alphas[1]).abs();
    assert!(
        diff_fine < diff_coarse,
        "FEEC return-path factor must converge under refinement: coarse={diff_coarse}, fine={diff_fine}, alphas={alphas:?}"
    );

    // 2. Full fs-ports conformance (check_component + check_port_tangent + mask audits)
    //    on BOTH constant and live-card Nickel 200 (1 / rho(T)) eddy brakes.
    let cfg = EddyBrakeConfig {
        plate_length_x_m: 0.16,
        plate_width_y_m: 0.10,
        thickness_m: 0.004,
        pole_length_x_m: 0.06,
        pole_width_y_m: 0.05,
        flux_density_t: 0.6,
        nx: 16,
        ny: 12,
        motion: EddyMotionKind::Translational,
    };
    let sigma_const = 1.0e7;
    let brake_const = EddyCurrentBrake::constant(cfg, sigma_const).expect("const eddy brake");
    let inputs = [20.0, -2.0, 293.15];
    let case = Case {
        state: &(),
        stale: &(),
        dt_s: 1.0e-3,
        inputs: &inputs,
    };
    with_cx(1201, |cx| {
        check_component(&brake_const, &case, cx).unwrap();
        check_port_tangent(&brake_const, &case, 1.0e-6, 1.0e-5, cx).unwrap();
    });

    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let ni_bytes =
        std::fs::read(repo_root.join("examples/system/nickel200/nickel-200-annealed.fsmcdpk"))
            .expect("read Nickel 200 pack");
    let ni_pack = NormalizedMaterialCardPack::from_bytes(&ni_bytes).expect("parse Nickel 200");
    let ni_card = Arc::new(ni_pack.card().clone());
    let qs_temp = QuantitySpec::semantic(SemanticType::new(
        QuantityKind::AbsoluteTemperature,
        ValueForm::Static,
    ));
    let dimless = QuantitySpec::dimensional(Dims::NONE);
    let ni_qp = QueryPoint::new()
        .with_quantity("temperature", qs_temp, 293.15)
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
    let brake_live = EddyCurrentBrake::from_card(
        "ni200_eddy_brake",
        cfg,
        Arc::clone(&ni_card),
        &ni_qp,
        Some("temperature".to_owned()),
        "electrical-resistivity",
        ElectricalPropertyBasis::Resistivity,
        MaterialPropertySelection::SingleClaimOnly,
    )
    .expect("live Nickel 200 eddy brake");
    assert!(brake_live.is_temperature_dependent());
    let (sigma_293, dsigma_293) = brake_live
        .conductivity_and_slope(293.15)
        .expect("sigma 293K");
    assert!(
        sigma_293 > 1.0e6 && sigma_293 < 5.0e7,
        "unexpected Ni200 sigma={sigma_293}"
    );
    assert!(
        dsigma_293 < 0.0,
        "metal conductivity must drop with rising T, got {dsigma_293}"
    );

    // Test inside interior of linear resistivity segment (310 K, away from 293.15 K knot).
    let live_inputs = [20.0, 0.0, 310.0];
    let live_case = Case {
        state: &(),
        stale: &(),
        dt_s: 1.0e-3,
        inputs: &live_inputs,
    };
    with_cx(1202, |cx| {
        check_component(&brake_live, &live_case, cx).unwrap();
        check_port_tangent(&brake_live, &live_case, 1.0e-5, 1.0e-4, cx).unwrap();
    });

    // Planted out-of-domain temperature (1400 K > 1273.15 K ceiling) refuses loudly.
    assert!(brake_live.conductivity_and_slope(1400.0).is_err());

    // 3. Closed-form 2nd-order exponential eddy-braking ladder:
    //    m dv/dt = -G_em * sigma * v => v(t) = v0 * exp(-G_em * sigma / m * t),
    //    T(t) = T0 + 0.5 * m * (v0^2 - v(t)^2) / C_th.
    let m_plate = 0.56896;
    let c_th = 259.45;
    let v0 = 30.0;
    let t0 = 293.15;
    let horizon = 0.08;
    let rate = brake_const.port_factor() * sigma_const / m_plate;
    let exact_v = v0 * (-rate * horizon).exp();
    let exact_t = t0 + 0.5 * m_plate * (v0 * v0 - exact_v * exact_v) / c_th;

    let mut dts = Vec::new();
    let mut errs = Vec::new();
    for steps in [16_usize, 32, 64, 128] {
        let dt = horizon / (steps as f64);
        let mut b = SystemBuilder::new();
        let plate_m = b
            .add_with_tangent(
                "plate_m",
                Mass::new(m_plate).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: v0,
                },
            )
            .unwrap();
        let eb = b
            .add_with_tangent("brake", brake_const.clone(), ())
            .unwrap();
        let plate_t = b
            .add_with_tangent("plate_t", HeatCapacity::new(c_th).unwrap(), t0)
            .unwrap();
        b.bond(b.port(plate_m, "p").unwrap(), b.port(eb, "a").unwrap())
            .unwrap();
        b.boundary(b.port(eb, "b").unwrap(), Box::new(|_, _, v| v[0] = 0.0))
            .unwrap();
        b.bond(
            b.port(eb, "heat").unwrap(),
            b.port(plate_t, "heat").unwrap(),
        )
        .unwrap();
        let mut sys = b.seal().unwrap();
        assert!(sys.guess(sys.port(eb, "heat").unwrap(), &[t0]));
        assert!(
            sys.execution_plan().blocks[0].linear_core_cached,
            "constant-sigma EddyCurrentBrake must cache its linear core"
        );
        with_cx(1203, |cx| {
            for _ in 0..steps {
                sys.step(dt, cx).expect("eddy brake step");
            }
        });
        assert!(sys.ledger().energy_residual_j().abs() <= 1.0e-12);
        let v_end = sys.state::<Motion>(plate_m).unwrap().velocity_m_s;
        let t_end = *sys.state::<f64>(plate_t).unwrap();
        dts.push(dt);
        errs.push((v_end - exact_v).hypot(t_end - exact_t));
    }
    let ladder = RefinementLadder::new(dts, errs).expect("strict ladder");
    let verdict = OrderGate { theoretical: 2.0 }
        .check(
            "eddy-current-brake-exponential",
            LadderSide::Primal,
            &ladder,
        )
        .expect("eddy-current brake must converge at 2nd order");
    log_verdict(&name, "eddy-current-brake-exponential", &verdict);
    assert!(
        OrderGate { theoretical: 3.0 }
            .check("eddy-current-brake-neg-order3", LadderSide::Primal, &ladder)
            .is_err(),
        "order-3 gate must refuse 2nd-order midpoint rule"
    );

    // 4. Live thermal fade: Joule heating raises Nickel 200 resistivity -> weakens braking
    //    relative to frozen sigma(293.15 K), while closing energy <= 1e-12 J.
    let run_thermal_fade = |live: bool| -> (f64, f64) {
        let mut b = SystemBuilder::new();
        let pm = b
            .add_with_tangent(
                "pm",
                Mass::new(m_plate).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: 120.0,
                },
            )
            .unwrap();
        let eb_comp = if live {
            brake_live.clone()
        } else {
            EddyCurrentBrake::constant(cfg, sigma_293).unwrap()
        };
        let eb = b.add_with_tangent("eb", eb_comp, ()).unwrap();
        let pt = b
            .add_with_tangent("pt", HeatCapacity::new(c_th).unwrap(), t0)
            .unwrap();
        b.bond(b.port(pm, "p").unwrap(), b.port(eb, "a").unwrap())
            .unwrap();
        b.boundary(b.port(eb, "b").unwrap(), Box::new(|_, _, v| v[0] = 0.0))
            .unwrap();
        b.bond(b.port(eb, "heat").unwrap(), b.port(pt, "heat").unwrap())
            .unwrap();
        let mut sys = b.seal().unwrap();
        assert!(sys.guess(sys.port(eb, "heat").unwrap(), &[t0]));
        let dt = 0.04 / 40.0;
        with_cx(1204, |cx| {
            for _ in 0..40 {
                sys.step(dt, cx).expect("fade step");
            }
        });
        let res = sys.ledger().energy_residual_j().abs();
        let ke0 = 0.5 * m_plate * 120.0 * 120.0;
        assert!(
            res <= 1.0e-11 * ke0,
            "eddy brake thermal fade energy residual {res:.3e} J exceeded 1e-11 * KE0 ({ke0:.1} J)"
        );
        (
            sys.state::<Motion>(pm).unwrap().velocity_m_s,
            *sys.state::<f64>(pt).unwrap(),
        )
    };
    let (v_live, t_live) = run_thermal_fade(true);
    let (v_frozen, _) = run_thermal_fade(false);
    assert!(
        t_live > t0 + 10.0,
        "high-speed brake should warm > 10 K, got {}",
        t_live - t0
    );
    assert!(
        v_live > v_frozen + 0.5,
        "thermal fade must leave higher speed than frozen sigma: live={v_live} vs frozen={v_frozen}"
    );

    // 5. End-to-end declarative DraftAssembly lowering via owners::eddy_brake.
    let mut cards = CardStore::new();
    let ni_hash = ni_pack.card().content_hash();
    cards.insert_material(ni_pack.card().clone());
    let mut reg = LoweringRegistry::with_kernel_defaults();
    try_register_owner_defaults(&mut reg).expect("register owner defaults including eddy_brake");

    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("eddy_brake_draft"))
        .unwrap();
    let plate_id = catalog
        .declare(EntityDeclaration::part(root, "plate"))
        .unwrap();
    let len_dims = Dims([1, 0, 0, 0, 0, 0]);
    let temp_dims = Dims([0, 0, 0, 1, 0, 0]);
    let vel_dims = Dims([1, 0, -1, 0, 0, 0]);
    let ang_vel_dims = Dims([0, 0, -1, 0, 0, 0]);
    let power_dims = Dims([2, 1, -3, 0, 0, 0]);
    let b_dims = Dims([0, 1, -2, 0, -1, 0]);
    let mut env = DraftEnvironment::earth_lab_air();
    env.base.ambient_temperature = QtyAny::new(t0, temp_dims);
    let scenario = Scenario::new("eddy_brake_draft", 1, env.base.clone());
    let dt = 0.001;
    let draft = DraftAssembly::admit(
        DraftAssemblyInput {
            name: "eddy_brake_draft".into(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Assembled),
            environment: env,
            time_plan: TimePlan {
                horizon: QtyAny::new(0.08, Dims([0, 0, 1, 0, 0, 0])),
                step_policy: StepPolicy::Fixed {
                    dt: QtyAny::new(dt, Dims([0, 0, 1, 0, 0, 0])),
                },
                default_sample_rate: QtyAny::new(1000.0, Dims([0, 0, -1, 0, 0, 0])),
                scheme: TimeScheme::Explicit,
            },
            parts: vec![DraftPartDecl {
                entity: plate_id,
                name: "plate".into(),
                kind: DraftPartKind::Solid,
                geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                    lx: QtyAny::new(0.16, len_dims),
                    ly: QtyAny::new(0.10, len_dims),
                    lz: QtyAny::new(0.004, len_dims),
                }),
                materials: vec![MaterialRef {
                    card: ni_hash,
                    query_point: vec![
                        (
                            ParameterKey::new("temperature", temp_dims),
                            QtyAny::new(t0, temp_dims),
                        ),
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
                }],
                physics: BTreeSet::from([
                    PhysicsDomain::Mechanics,
                    PhysicsDomain::Thermal,
                    PhysicsDomain::Electromagnetics,
                ]),
                fidelity: FidelityPolicy {
                    rungs: vec![FidelityRung::Lumped],
                    error_budget: FidelityErrorBudget {
                        relative_tol: 1.0e-6,
                        absolute_tol: QtyAny::dimensionless(1.0e-12),
                        max_work_units: Some(128),
                    },
                },
                uncertainty: vec![],
                initial: Some(DraftInitialState {
                    position: [QtyAny::new(0.0, len_dims); 3],
                    orientation: [1.0, 0.0, 0.0, 0.0],
                    linear_velocity: [
                        QtyAny::new(v0, vel_dims),
                        QtyAny::new(0.0, vel_dims),
                        QtyAny::new(0.0, vel_dims),
                    ],
                    angular_velocity: [QtyAny::new(0.0, ang_vel_dims); 3],
                    temperature: Some(QtyAny::new(t0, temp_dims)),
                    fission_power: None,
                }),
                nuclear_data: None,
                gravcomp: None,
            }],
            joints: Vec::new(),
            gear_meshes: Vec::new(),
            interfaces: Vec::new(),
            sources: vec![
                SourceDecl {
                    name: "magnet".into(),
                    target: SourceTarget::Port {
                        entity: plate_id,
                        port: "magnetic-flux-density".into(),
                    },
                    history: TimeHistory::Constant(QtyAny::new(0.6, b_dims)),
                },
                SourceDecl {
                    name: "pole_x".into(),
                    target: SourceTarget::Port {
                        entity: plate_id,
                        port: "pole-length-x".into(),
                    },
                    history: TimeHistory::Constant(QtyAny::new(0.06, len_dims)),
                },
                SourceDecl {
                    name: "pole_y".into(),
                    target: SourceTarget::Port {
                        entity: plate_id,
                        port: "pole-width-y".into(),
                    },
                    history: TimeHistory::Constant(QtyAny::new(0.05, len_dims)),
                },
            ],
            probes: Vec::new(),
            controllers: Vec::new(),
        },
        &scenario,
    )
    .expect("admit eddy brake draft");

    let mut lowered = reg.lower(&draft, &cards).expect("lower eddy brake draft");
    lowered
        .receipt
        .verify_completeness()
        .expect("eddy brake lowering provenance receipt must be complete");
    assert!(lowered.node_map.contains_key("plate.eddy_brake"));
    with_cx(1205, |cx| {
        for _ in 0..80 {
            lowered
                .system
                .step(dt, cx)
                .expect("lowered eddy brake step");
        }
    });
    let lowered_res = lowered.system.ledger().energy_residual_j().abs();
    let lowered_ke0 = 0.5 * m_plate * v0 * v0;
    assert!(
        lowered_res <= 1.0e-11 * lowered_ke0,
        "lowered eddy brake energy residual {lowered_res:.3e} J exceeded 1e-11 * KE0 ({lowered_ke0:.1} J)"
    );
    let m_node = lowered.node_map["plate.mass"];
    let t_node = lowered.node_map["plate.thermal"];
    let v_end = lowered.system.state::<Motion>(m_node).unwrap().velocity_m_s;
    let t_end = *lowered.system.state::<f64>(t_node).unwrap();
    assert!(
        v_end > 0.0 && v_end < 15.0,
        "plate must brake significantly, got {v_end} m/s"
    );
    assert!(
        t_end > t0 + 0.5,
        "plate must warm via Joule heating, got {} K",
        t_end - t0
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn luikov_porous_body_order2_and_lowering() {
    use core::f64::consts::PI;
    use std::collections::BTreeSet;
    use std::path::Path;

    use fs_matdb::NormalizedMaterialCardPack;
    use fs_porous::component::{PorousBody1d, PorousBody1dConfig, PorousBodyState};
    use fs_porous::kinetics::KineticsPack;
    use fs_porous::solver1d::{
        AleDeformationSpec, CapillaryClosureSpec, ConstantThermalOverride, Geometry1d,
        LuikovCouplingSpec, PorousMaterialSpec, StepConfig1d,
    };
    use fs_ports::component::conformance::{LadderSide, OrderGate, RefinementLadder};
    use fs_qty::{Dims, QtyAny};
    use fs_scenario::assembly::draft::{
        DraftAssembly, DraftAssemblyInput, DraftEnvironment, DraftGeometrySource,
        DraftInitialState, DraftPartDecl, DraftPartKind, FidelityErrorBudget, FidelityPolicy,
        FidelityRung, PhysicsDomain, PrimitiveShape, SourceDecl, SourceTarget, StepPolicy,
        TimeHistory, TimePlan, TimeScheme,
    };
    use fs_scenario::assembly::{MaterialRef, ParameterKey, ReferenceState};
    use fs_scenario::entity::{EntityCatalog, EntityDeclaration};
    use fs_scenario::{FrameId, Scenario};
    use fs_system::lowering::owners::try_register_owner_defaults;
    use fs_system::lowering::{CardStore, LoweringRegistry};

    let name = canonical_component_name::<PorousBody1d>();
    assert_eq!(name, "fs_porous::component::PorousBody1d");

    // 1. Exact analytical 1-D Neumann Luikov coupled heat + moisture + Soret benchmark
    //    stepped directly through fs_system::System on PorousBody1d (zero boundary heat
    //    and zero boundary gas stream flux):
    //      dT/dt = alpha_q * d^2T/dx^2,   dT/dx(0) = dT/dx(L) = 0
    //      dX/dt = D_m * d^2X/dx^2 + D_m * delta_T * d^2T/dx^2,  dX/dx(0) = dX/dx(L) = 0
    //    Initial cosine eigenmode (kappa = pi / L):
    //      T(x,0) = T_s + A_T cos(kappa x),  X(x,0) = X_s + A_X cos(kappa x)
    //    Exact closed-form solution:
    //      T(x,t) = T_s + A_T exp(-kappa^2 alpha_q t) cos(kappa x)
    //      X(x,t) = X_s + [ A_X exp(-kappa^2 D_m t)
    //                       + (D_m delta_T / (alpha_q - D_m)) A_T
    //                         * (exp(-kappa^2 alpha_q t) - exp(-kappa^2 D_m t)) ] cos(kappa x).
    let l_m = 0.04;
    let t_s = 320.0;
    let x_s = 0.20;
    let a_t = 12.0;
    let a_x = 0.04;
    let d_m = 4.0e-6;
    let delta_t = 0.002;
    let k_q = 0.45;
    let cp_s = 2_000.0;
    let t_end = 15.0;
    let kappa = PI / l_m;

    let run_luikov_system = |n_cells: usize, steps: usize, soret_delta: f64| -> (f64, f64) {
        let mut mat = PorousMaterialSpec::potato_fry().expect("base porous spec");
        mat.initial_gas_volume_fraction = 0.005;
        mat.capillary = CapillaryClosureSpec::zero_transport();
        mat.ale = AleDeformationSpec::rigid();
        mat.kinetics = KineticsPack::inert();
        mat.luikov = LuikovCouplingSpec {
            enabled: true,
            moisture_diffusivity_m2_s: d_m,
            thermogradient_coeff_1_per_k: soret_delta,
            phase_change_criterion: 0.0,
            latent_vaporization_j_kg: 2_260_000.0,
        };
        mat.constant_thermal_override = Some(ConstantThermalOverride {
            cp_liquid_j_kg_k: 1.0e-3,
            cp_ice_j_kg_k: 1.0e-3,
            cp_solid_j_kg_k: cp_s,
            k_liquid_w_m_k: k_q,
            k_ice_w_m_k: k_q,
            latent_fusion_j_kg: 0.0,
            t_freeze_k: 200.0,
            mushy_delta_t_k: 1.0,
        });
        let body = PorousBody1d::new(PorousBody1dConfig {
            geometry: Geometry1d::Slab {
                area_m2: 1.0,
                thickness_m: l_m,
            },
            n_cells,
            material: mat,
            step_config: StepConfig1d {
                theta: 0.5,
                max_newton_iters: 16,
                thermal_rel_tol: 1.0e-13,
            },
            include_inner_heat_port: true,
            include_liquid_stream: false,
            include_volumetric_heat: false,
        })
        .expect("build PorousBody1d");

        let dx = l_m / (n_cells as f64);
        let mut t0 = Vec::with_capacity(n_cells);
        let mut x0 = Vec::with_capacity(n_cells);
        for i in 0..n_cells {
            let xc = ((i as f64) + 0.5) * dx;
            let c = (kappa * xc).cos();
            t0.push(t_s + a_t * c);
            x0.push(x_s + a_x * c);
        }
        let init_state = body
            .initial_profile_state(&t0, &x0, None)
            .expect("initial Luikov profile");
        let c_vol = body
            .solver()
            .cell_heat_capacity_j_k(&init_state.inner.cells[0], t_s)
            / init_state.inner.cells[0].volume_m3;
        let alpha_q = k_q / c_vol;
        let h0 = init_state.inner.total_enthalpy_j();
        let m0 = init_state.total_mass_kg();

        let mut b = SystemBuilder::new();
        let node = b.add("slab", body, init_state).unwrap();
        b.boundary(
            b.port(node, "surface_heat_inner").unwrap(),
            Box::new(|_, _, v| v.fill(0.0)),
        )
        .unwrap();
        b.boundary(
            b.port(node, "surface_heat_outer").unwrap(),
            Box::new(|_, _, v| v.fill(0.0)),
        )
        .unwrap();
        b.boundary(
            b.port(node, "surface_gas_stream").unwrap(),
            Box::new(|_, _, v| v.fill(0.0)),
        )
        .unwrap();
        let mut sys = b.seal().unwrap();
        let dt = t_end / (steps as f64);
        with_cx(1301, |cx| {
            for _ in 0..steps {
                sys.step(dt, cx).expect("Luikov System step");
            }
        });

        let st = sys.state::<PorousBodyState>(node).unwrap();
        assert!(
            (st.total_mass_kg() - m0).abs() <= 1.0e-11 * m0.max(1.0),
            "Luikov mass drift {}",
            (st.total_mass_kg() - m0).abs()
        );
        assert!(
            sys.ledger().energy_residual_j().abs() <= 1.0e-12 * h0.abs().max(1.0),
            "Luikov energy residual {} J (H0={h0:.3e} J)",
            sys.ledger().energy_residual_j()
        );

        let e_q = (-kappa * kappa * alpha_q * t_end).exp();
        let e_m = (-kappa * kappa * d_m * t_end).exp();
        let amp_t_exact = a_t * e_q;
        let amp_x_exact = a_x * e_m + (d_m * delta_t / (alpha_q - d_m)) * a_t * (e_q - e_m);
        let mut t_l2 = 0.0;
        let mut x_l2 = 0.0;
        for (i, cell) in st.inner.cells.iter().enumerate() {
            let xc = ((i as f64) + 0.5) * dx;
            let c = (kappa * xc).cos();
            let t_ex = t_s + amp_t_exact * c;
            let x_ex = x_s + amp_x_exact * c;
            let x_got = cell.m_w / cell.m_s;
            t_l2 += (cell.temperature_k - t_ex).powi(2) * dx;
            x_l2 += (x_got - x_ex).powi(2) * dx;
        }
        ((t_l2 / l_m).sqrt(), (x_l2 / l_m).sqrt())
    };

    // Simultaneous 2nd-order space-time refinement (N = 8, 16, 32, 64; steps = 20, 40, 80, 160).
    let mut hs = Vec::new();
    let mut errs = Vec::new();
    let mut x_errs = Vec::new();
    for (n_cells, steps) in [(8_usize, 20_usize), (16, 40), (32, 80), (64, 160)] {
        let (et, ex) = run_luikov_system(n_cells, steps, delta_t);
        hs.push(l_m / (n_cells as f64));
        errs.push((et / a_t).hypot(ex / a_x));
        x_errs.push(ex);
    }
    let ladder = RefinementLadder::new(hs, errs).expect("Luikov refinement ladder");
    let verdict = OrderGate { theoretical: 2.0 }
        .check(
            "luikov-coupled-heat-moisture-soret",
            LadderSide::Primal,
            &ladder,
        )
        .expect("PorousBody1d Luikov coupling must converge at 2nd order");
    log_verdict(&name, "luikov-coupled-heat-moisture-soret", &verdict);
    assert!(
        OrderGate { theoretical: 3.0 }
            .check("luikov-neg-order3", LadderSide::Primal, &ladder)
            .is_err(),
        "order-3 gate must refuse 2nd-order Crank-Nicolson FV scheme"
    );

    // Planted Soret ablation: setting delta_T = 0 misses the coupled moisture solution by > 20x.
    let (_, ex_no_soret) = run_luikov_system(64, 160, 0.0);
    assert!(
        ex_no_soret > 20.0 * x_errs[3],
        "Soret thermodiffusion must be live: with delta_T=0 err={ex_no_soret:.3e} vs coupled={:.3e}",
        x_errs[3]
    );

    // 2. End-to-end declarative DraftAssembly lowering via owners::porous.
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let st_bytes =
        std::fs::read(repo_root.join("examples/system/steel316/stainless-316-nasa.fsmcdpk"))
            .expect("read stainless-316 pack");
    let st_pack = NormalizedMaterialCardPack::from_bytes(&st_bytes).expect("parse stainless-316");
    let st_hash = st_pack.card().content_hash();

    let mut cards = CardStore::new();
    cards.insert_material(st_pack.card().clone());
    let mut reg = LoweringRegistry::with_kernel_defaults();
    try_register_owner_defaults(&mut reg).expect("register owner defaults including porous");

    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("luikov_plate_draft"))
        .unwrap();
    let slab_id = catalog
        .declare(EntityDeclaration::part(root, "slab"))
        .unwrap();

    let len_dims = Dims([1, 0, 0, 0, 0, 0]);
    let temp_dims = Dims([0, 0, 0, 1, 0, 0]);
    let vel_dims = Dims([1, 0, -1, 0, 0, 0]);
    let ang_vel_dims = Dims([0, 0, -1, 0, 0, 0]);
    let power_dims = Dims([2, 1, -3, 0, 0, 0]);
    let diff_dims = Dims([2, 0, -1, 0, 0, 0]);
    let inv_t_dims = Dims([0, 0, 0, -1, 0, 0]);
    let power_dims = Dims([2, 1, -3, 0, 0, 0]);

    let t_init = 300.0;
    let mut env = DraftEnvironment::earth_lab_air();
    env.base.ambient_temperature = QtyAny::new(t_init, temp_dims);
    let scenario = Scenario::new("luikov_plate_draft", 0x141F, env.base.clone());
    let draft = DraftAssembly::admit(
        DraftAssemblyInput {
            name: "luikov_plate_draft".into(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Assembled),
            environment: env,
            time_plan: TimePlan {
                horizon: QtyAny::new(20.0, Dims([0, 0, 1, 0, 0, 0])),
                step_policy: StepPolicy::Fixed {
                    dt: QtyAny::new(0.5, Dims([0, 0, 1, 0, 0, 0])),
                },
                default_sample_rate: QtyAny::new(2.0, Dims([0, 0, -1, 0, 0, 0])),
                scheme: TimeScheme::Explicit,
            },
            parts: vec![DraftPartDecl {
                entity: slab_id,
                name: "slab".into(),
                kind: DraftPartKind::Solid,
                geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                    lx: QtyAny::new(0.04, len_dims),
                    ly: QtyAny::new(0.10, len_dims),
                    lz: QtyAny::new(0.10, len_dims),
                }),
                materials: vec![MaterialRef {
                    card: st_hash,
                    query_point: vec![
                        (
                            ParameterKey::new("temperature", temp_dims),
                            QtyAny::new(300.0, temp_dims),
                        ),
                        (
                            ParameterKey::new("source-generic-316-identity", Dims::NONE),
                            QtyAny::dimensionless(1.0),
                        ),
                        (
                            ParameterKey::new("source-uns-designation-known", Dims::NONE),
                            QtyAny::dimensionless(0.0),
                        ),
                        (
                            ParameterKey::new("source-heat-treatment-known", Dims::NONE),
                            QtyAny::dimensionless(0.0),
                        ),
                        (
                            ParameterKey::new("source-product-form-known", Dims::NONE),
                            QtyAny::dimensionless(0.0),
                        ),
                        (
                            ParameterKey::new("source-pressure-known", Dims::NONE),
                            QtyAny::dimensionless(0.0),
                        ),
                    ],
                    frame: FrameId(0),
                    layer: None,
                    unknown: vec![],
                }],
                physics: BTreeSet::from([PhysicsDomain::Thermal, PhysicsDomain::Fluid]),
                fidelity: FidelityPolicy {
                    rungs: vec![FidelityRung::OneDField { cells: 16 }],
                    error_budget: FidelityErrorBudget {
                        relative_tol: 1.0e-6,
                        absolute_tol: QtyAny::dimensionless(1.0e-12),
                        max_work_units: Some(128),
                    },
                },
                uncertainty: vec![],
                initial: Some(DraftInitialState {
                    position: [QtyAny::new(0.0, len_dims); 3],
                    orientation: [1.0, 0.0, 0.0, 0.0],
                    linear_velocity: [QtyAny::new(0.0, vel_dims); 3],
                    angular_velocity: [QtyAny::new(0.0, ang_vel_dims); 3],
                    temperature: Some(QtyAny::new(t_init, temp_dims)),
                    fission_power: None,
                }),
                nuclear_data: None,
                gravcomp: None,
            }],
            joints: Vec::new(),
            gear_meshes: Vec::new(),
            interfaces: Vec::new(),
            sources: vec![
                SourceDecl {
                    name: "diffusivity".into(),
                    target: SourceTarget::Port {
                        entity: slab_id,
                        port: "moisture-diffusivity".into(),
                    },
                    history: TimeHistory::Constant(QtyAny::new(4.0e-6, diff_dims)),
                },
                SourceDecl {
                    name: "soret".into(),
                    target: SourceTarget::Port {
                        entity: slab_id,
                        port: "thermogradient-coeff".into(),
                    },
                    history: TimeHistory::Constant(QtyAny::new(0.005, inv_t_dims)),
                },
                SourceDecl {
                    name: "init_x".into(),
                    target: SourceTarget::Port {
                        entity: slab_id,
                        port: "initial-moisture".into(),
                    },
                    history: TimeHistory::Constant(QtyAny::dimensionless(0.20)),
                },
                SourceDecl {
                    name: "outer_heater".into(),
                    target: SourceTarget::Port {
                        entity: slab_id,
                        port: "thermal".into(),
                    },
                    history: TimeHistory::Constant(QtyAny::new(400.0, power_dims)),
                },
            ],
            probes: Vec::new(),
            controllers: Vec::new(),
        },
        &scenario,
    )
    .expect("admit Luikov draft");

    let mut lowered = reg.lower(&draft, &cards).expect("lower Luikov draft");
    lowered
        .receipt
        .verify_completeness()
        .expect("Luikov lowering provenance receipt must be complete");
    let p_node = lowered.node_map["slab.porous"];
    let st0 = lowered.system.state::<PorousBodyState>(p_node).unwrap();
    let m0 = st0.total_mass_kg();
    let h0 = st0.inner.total_enthalpy_j();
    with_cx(1302, |cx| {
        for _ in 0..40 {
            lowered.system.step(0.5, cx).expect("lowered Luikov step");
        }
    });
    let st_end = lowered.system.state::<PorousBodyState>(p_node).unwrap();
    let t_inner = st_end.inner.cells[0].temperature_k;
    let t_outer = st_end.inner.cells[15].temperature_k;
    let x_inner = st_end.inner.cells[0].m_w / st_end.inner.cells[0].m_s;
    let x_outer = st_end.inner.cells[15].m_w / st_end.inner.cells[15].m_s;
    assert!(
        t_outer > t_inner + 3.0,
        "heating outer face must establish thermal gradient: T_outer={t_outer} vs T_inner={t_inner}"
    );
    assert!(
        x_inner > 0.20 + 1.0e-4 && x_outer < 0.20 - 1.0e-4,
        "Soret thermodiffusion must drive moisture from hot outer face toward cold inner face: X_inner={x_inner}, X_outer={x_outer}"
    );
    assert!(
        (st_end.total_mass_kg() - m0).abs() <= 1.0e-11 * m0.max(1.0),
        "impermeable slab must conserve total mass"
    );
    assert!(
        lowered.system.ledger().energy_residual_j().abs() <= 1.0e-12 * h0.abs().max(1.0),
        "lowered Luikov energy residual {} J (H0={h0:.3e} J)",
        lowered.system.ledger().energy_residual_j()
    );
}

// ============================================================================
// 14. Neumann (1860) Stefan freezing/melting front on PorousBody1d + lowering
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn neumann_stefan_melting_front_order2_and_lowering() {
    use std::collections::BTreeSet;
    use std::path::Path;

    use fs_matdb::NormalizedMaterialCardPack;
    use fs_math::det::{erf, erfc, exp, sqrt};
    use fs_porous::component::{PorousBody1d, PorousBody1dConfig, PorousBodyState};
    use fs_porous::solver1d::{
        ConstantThermalOverride, Geometry1d, PorousMaterialSpec, StepConfig1d,
    };
    use fs_ports::component::conformance::{LadderSide, OrderGate, RefinementLadder};
    use fs_qty::{Dims, QtyAny};
    use fs_scenario::assembly::draft::{
        DraftAssembly, DraftAssemblyInput, DraftEnvironment, DraftGeometrySource,
        DraftInitialState, DraftPartDecl, DraftPartKind, FidelityErrorBudget, FidelityPolicy,
        FidelityRung, PhysicsDomain, PrimitiveShape, SourceDecl, SourceTarget, StepPolicy,
        TimeHistory, TimePlan, TimeScheme,
    };
    use fs_scenario::assembly::{MaterialRef, ParameterKey, ReferenceState};
    use fs_scenario::{EntityCatalog, EntityDeclaration, FrameId, Scenario};
    use fs_system::elements::Conductance;
    use fs_system::lowering::CardStore;

    // Exact Neumann (1860) two-phase transcendental root:
    //   Ste_s / (exp(lam^2) erf(lam)) - Ste_l / (nu * exp(nu^2 lam^2) erfc(nu lam)) = lam * sqrt(pi)
    fn solve_neumann_lambda(ste_s: f64, ste_l: f64, nu: f64) -> f64 {
        let f = |lam: f64| -> f64 {
            let t1 = ste_s / (exp(lam * lam) * erf(lam));
            let t2 = ste_l / (nu * exp(nu * nu * lam * lam) * erfc(nu * lam));
            t1 - t2 - lam * sqrt(PI)
        };
        let (mut lo, mut hi) = (1.0e-5, 2.0);
        for _ in 0..100 {
            let mid = 0.5 * (lo + hi);
            if f(mid) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }

    let water_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/assemblies/packs/water-liquid-iapws-sr6-08.fsmcdpk");
    let water_pack = NormalizedMaterialCardPack::from_bytes(
        &std::fs::read(&water_path).expect("read IAPWS water pack"),
    )
    .expect("decode IAPWS water pack");
    let water_hash = water_pack.card().content_hash();

    let mut cards = CardStore::new();
    cards.insert_material(water_pack.card().clone());
    let mut reg = LoweringRegistry::with_kernel_defaults();
    try_register_owner_defaults(&mut reg).expect("register owner defaults");

    let len_dims = Dims([1, 0, 0, 0, 0, 0]);
    let temp_dims = Dims([0, 0, 0, 1, 0, 0]);
    let press_dims = Dims([-1, 1, -2, 0, 0, 0]);
    let vel_dims = Dims([1, 0, -1, 0, 0, 0]);
    let ang_vel_dims = Dims([0, 0, -1, 0, 0, 0]);
    let power_dims = Dims([2, 1, -3, 0, 0, 0]);
    let spec_e_dims = Dims([2, 0, -2, 0, 0, 0]);
    let spec_cp_dims = Dims([2, 0, -2, -1, 0, 0]);
    let k_dims = Dims([1, 1, -3, -1, 0, 0]);
    let htc_dims = Dims([0, 1, -3, -1, 0, 0]);

    let l_m = 0.06;
    let t_init = 283.15;
    let t_cold = 253.15;
    let t_m = 273.15;
    let cp_ice = 2_100.0;
    let k_ice = 2.20;
    let l_f = 333_600.0;

    let build_and_run_lowered =
        |n_cells: u32, latent_j_kg: f64, t_final_s: f64| -> (f64, f64, f64, f64, f64, f64) {
            let mut catalog = EntityCatalog::new();
            let root = catalog
                .declare(EntityDeclaration::assembly("neumann_stefan_draft"))
                .unwrap();
            let slab_id = catalog
                .declare(EntityDeclaration::part(root, "slab"))
                .unwrap();
            let mut env = DraftEnvironment::earth_lab_air();
            env.base.ambient_temperature = QtyAny::new(t_init, temp_dims);
            env.base.ambient_pressure = QtyAny::new(100_000.0, press_dims);
            let scenario = Scenario::new("neumann_stefan_draft", 0x57EF, env.base.clone());

            let draft = DraftAssembly::admit(
                DraftAssemblyInput {
                    name: "neumann_stefan_draft".into(),
                    root,
                    catalog,
                    reference_state: Some(ReferenceState::Assembled),
                    environment: env,
                    time_plan: TimePlan {
                        horizon: QtyAny::new(t_final_s, Dims([0, 0, 1, 0, 0, 0])),
                        step_policy: StepPolicy::Fixed {
                            dt: QtyAny::new(1.0, Dims([0, 0, 1, 0, 0, 0])),
                        },
                        default_sample_rate: QtyAny::new(1.0, Dims([0, 0, -1, 0, 0, 0])),
                        scheme: TimeScheme::Explicit,
                    },
                    parts: vec![DraftPartDecl {
                        entity: slab_id,
                        name: "slab".into(),
                        kind: DraftPartKind::Solid,
                        geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                            lx: QtyAny::new(l_m, len_dims),
                            ly: QtyAny::new(0.10, len_dims),
                            lz: QtyAny::new(0.10, len_dims),
                        }),
                        materials: vec![MaterialRef {
                            card: water_hash,
                            query_point: vec![
                                (
                                    ParameterKey::new("temperature", temp_dims),
                                    QtyAny::new(t_init, temp_dims),
                                ),
                                (
                                    ParameterKey::new("pressure", press_dims),
                                    QtyAny::new(100_000.0, press_dims),
                                ),
                                (
                                    ParameterKey::new("phase-liquid", Dims::NONE),
                                    QtyAny::dimensionless(1.0),
                                ),
                            ],
                            frame: FrameId(0),
                            layer: None,
                            unknown: vec![],
                        }],
                        physics: BTreeSet::from([PhysicsDomain::Thermal, PhysicsDomain::Fluid]),
                        fidelity: FidelityPolicy {
                            rungs: vec![FidelityRung::OneDField { cells: n_cells }],
                            error_budget: FidelityErrorBudget {
                                relative_tol: 1.0e-6,
                                absolute_tol: QtyAny::dimensionless(1.0e-12),
                                max_work_units: Some(128),
                            },
                        },
                        uncertainty: vec![],
                        initial: Some(DraftInitialState {
                            position: [QtyAny::new(0.0, len_dims); 3],
                            orientation: [1.0, 0.0, 0.0, 0.0],
                            linear_velocity: [QtyAny::new(0.0, vel_dims); 3],
                            angular_velocity: [QtyAny::new(0.0, ang_vel_dims); 3],
                            temperature: Some(QtyAny::new(t_init, temp_dims)),
                            fission_power: None,
                        }),
                        nuclear_data: None,
                        gravcomp: None,
                    }],
                    joints: Vec::new(),
                    gear_meshes: Vec::new(),
                    interfaces: Vec::new(),
                    sources: vec![
                        SourceDecl {
                            name: "latent_fusion".into(),
                            target: SourceTarget::Port {
                                entity: slab_id,
                                port: "latent-fusion".into(),
                            },
                            history: TimeHistory::Constant(QtyAny::new(latent_j_kg, spec_e_dims)),
                        },
                        SourceDecl {
                            name: "melting_temp".into(),
                            target: SourceTarget::Port {
                                entity: slab_id,
                                port: "melting-temp".into(),
                            },
                            history: TimeHistory::Constant(QtyAny::new(t_m, temp_dims)),
                        },
                        SourceDecl {
                            name: "mushy_width".into(),
                            target: SourceTarget::Port {
                                entity: slab_id,
                                port: "mushy-delta-t".into(),
                            },
                            history: TimeHistory::Constant(QtyAny::new(0.25, temp_dims)),
                        },
                        SourceDecl {
                            name: "ice_cp".into(),
                            target: SourceTarget::Port {
                                entity: slab_id,
                                port: "solid-specific-heat".into(),
                            },
                            history: TimeHistory::Constant(QtyAny::new(cp_ice, spec_cp_dims)),
                        },
                        SourceDecl {
                            name: "ice_k".into(),
                            target: SourceTarget::Port {
                                entity: slab_id,
                                port: "solid-conductivity".into(),
                            },
                            history: TimeHistory::Constant(QtyAny::new(k_ice, k_dims)),
                        },
                        SourceDecl {
                            name: "cold_wall_temp".into(),
                            target: SourceTarget::Port {
                                entity: slab_id,
                                port: "x_min-temp".into(),
                            },
                            history: TimeHistory::Constant(QtyAny::new(t_cold, temp_dims)),
                        },
                        SourceDecl {
                            name: "cold_wall_htc".into(),
                            target: SourceTarget::Port {
                                entity: slab_id,
                                port: "x_min-htc".into(),
                            },
                            history: TimeHistory::Constant(QtyAny::new(50_000.0, htc_dims)),
                        },
                        SourceDecl {
                            name: "warm_wall_temp".into(),
                            target: SourceTarget::Port {
                                entity: slab_id,
                                port: "x_max-temp".into(),
                            },
                            history: TimeHistory::Constant(QtyAny::new(t_init, temp_dims)),
                        },
                        SourceDecl {
                            name: "warm_wall_htc".into(),
                            target: SourceTarget::Port {
                                entity: slab_id,
                                port: "x_max-htc".into(),
                            },
                            history: TimeHistory::Constant(QtyAny::new(50_000.0, htc_dims)),
                        },
                    ],
                    probes: Vec::new(),
                    controllers: Vec::new(),
                },
                &scenario,
            )
            .expect("admit Stefan draft");

            let mut lowered = reg.lower(&draft, &cards).expect("lower Stefan draft");
            lowered
                .receipt
                .verify_completeness()
                .expect("Stefan lowering provenance receipt must be complete");
            let p_node = lowered.node_map["slab.porous"];
            let st0 = lowered.system.state::<PorousBodyState>(p_node).unwrap();
            let m0 = st0.total_mass_kg();
            let h0 = st0.inner.total_enthalpy_j();
            let rho_eff = m0 / (l_m * 0.01);
            let n_steps = t_final_s.round() as usize;
            with_cx(1401, |cx| {
                for _ in 0..n_steps {
                    lowered.system.step(1.0, cx).expect("lowered Stefan step");
                }
            });
            let st_end = lowered.system.state::<PorousBodyState>(p_node).unwrap();
            let dx = l_m / f64::from(n_cells);
            let mut s_num = 0.0;
            for i in 0..(n_cells as usize - 1) {
                let t0_c = st_end.inner.cells[i].temperature_k;
                let t1_c = st_end.inner.cells[i + 1].temperature_k;
                if t0_c <= t_m && t1_c >= t_m {
                    let frac = (t_m - t0_c) / (t1_c - t0_c).max(1.0e-12);
                    s_num = ((i as f64) + 0.5 + frac) * dx;
                    break;
                }
            }
            let mass_err = (st_end.total_mass_kg() - m0).abs();
            let e_res = lowered.system.ledger().energy_residual_j().abs();
            (s_num, rho_eff, m0, h0, mass_err, e_res)
        };

    // 1. Exact Neumann (1860) freezing front through full declarative lowering on N = 64 cells
    //    (L = 60 mm, t = 180 s, finite high-Biot wall h = 50 kW/(m^2 K) -> Bi_L = 1364).
    //    On N = 64 (dx = 0.9375 mm), cell-center isotherm localization + finite convective
    //    wall resistance agrees with infinite-Biot Neumann within < 6% (< 0.4 * dx).
    let t_final = 180.0;
    let (s_num, rho_eff, m0, h0, mass_err, e_res) = build_and_run_lowered(64, l_f, t_final);
    // IAPWS SR6-08 liquid water properties at 283.15 K (from the card).
    let cp_liq = 4_195.142_262_509_76;
    let k_liq = 0.578_787_260_736_538;
    let alpha_ice = k_ice / (rho_eff * cp_ice);
    let alpha_liq = k_liq / (rho_eff * cp_liq);
    let ste_ice = cp_ice * (t_m - t_cold) / (0.99 * l_f);
    let ste_liq = cp_liq * (t_init - t_m) / (0.99 * l_f);
    let nu = sqrt(alpha_ice / alpha_liq);
    let lam = solve_neumann_lambda(ste_ice, ste_liq, nu);
    let s_exact = 2.0 * lam * sqrt(alpha_ice * t_final);
    let rel_front_err = (s_num - s_exact).abs() / s_exact;
    assert!(
        rel_front_err < 0.06,
        "declarative Neumann Stefan front mismatch: s_num={s_num:.5} m vs s_exact={s_exact:.5} m (rel={rel_front_err:.4})"
    );
    assert!(mass_err <= 1.0e-11 * m0.max(1.0), "mass drift {mass_err}");
    assert!(
        e_res <= 1.0e-11 * h0.abs().max(1.0),
        "Stefan enthalpy ledger residual {e_res:.3e} J (H0={h0:.3e} J)"
    );

    // 2. Planted ablation: collapsing latent fusion to 1.0 J/kg over-advances the front > 30%.
    let (s_ablated, _, _, _, _, _) = build_and_run_lowered(64, 1.0, t_final);
    assert!(
        s_ablated > 1.30 * s_exact,
        "ablating latent heat must advance 273.15 K isotherm far past Neumann front: s_ablated={s_ablated:.5} m vs s_exact={s_exact:.5} m"
    );

    // 3. Strict 2nd-order temporal convergence (OrderGate) + spatial refinement liveness
    //    through PorousBody1d + Conductance inside System on smooth regularized Stefan freezing.
    let run_smooth_stefan_system = |n_cells: usize, n_steps: usize| -> Vec<f64> {
        let mut mat = PorousMaterialSpec::stefan_water_slab(t_m).expect("stefan preset");
        mat.solid_density_kg_m3 = 999.7;
        mat.constant_thermal_override = Some(ConstantThermalOverride {
            cp_liquid_j_kg_k: 4_180.0,
            cp_ice_j_kg_k: cp_ice,
            cp_solid_j_kg_k: 4_180.0,
            k_liquid_w_m_k: 0.58,
            k_ice_w_m_k: k_ice,
            latent_fusion_j_kg: l_f,
            t_freeze_k: t_m,
            mushy_delta_t_k: 5.0,
        });
        let body = PorousBody1d::new(PorousBody1dConfig {
            geometry: Geometry1d::Slab {
                area_m2: 1.0,
                thickness_m: l_m,
            },
            n_cells,
            material: mat,
            step_config: StepConfig1d {
                theta: 0.5,
                max_newton_iters: 64,
                thermal_rel_tol: 1.0e-14,
            },
            include_inner_heat_port: true,
            include_liquid_stream: false,
            include_volumetric_heat: false,
        })
        .expect("smooth stefan body");
        let dx = l_m / (n_cells as f64);
        let mut t0 = Vec::with_capacity(n_cells);
        let mut x0 = Vec::with_capacity(n_cells);
        for i in 0..n_cells {
            let xc = ((i as f64) + 0.5) * dx;
            t0.push(t_cold + (t_init - t_cold) * (0.5 * PI * xc / l_m).sin());
            x0.push(99.0);
        }
        let st0 = body
            .initial_profile_state(&t0, &x0, None)
            .expect("init profile");
        let mut b = SystemBuilder::new();
        let pn = b.add("slab", body, st0).unwrap();
        let c_in = b
            .add_with_tangent_and_stage_residual("c_in", Conductance::new(50_000.0).unwrap(), ())
            .unwrap();
        let c_out = b
            .add_with_tangent_and_stage_residual("c_out", Conductance::new(50_000.0).unwrap(), ())
            .unwrap();
        b.boundary(
            b.port(c_in, "a").unwrap(),
            Box::new(move |_, _, v| v[0] = t_cold),
        )
        .unwrap();
        b.boundary(
            b.port(c_out, "a").unwrap(),
            Box::new(move |_, _, v| v[0] = t_init),
        )
        .unwrap();
        b.bond(
            b.port(c_in, "b").unwrap(),
            b.port(pn, "surface_heat_inner").unwrap(),
        )
        .unwrap();
        b.bond(
            b.port(c_out, "b").unwrap(),
            b.port(pn, "surface_heat_outer").unwrap(),
        )
        .unwrap();
        b.boundary(
            b.port(pn, "surface_gas_stream").unwrap(),
            Box::new(|_, _, v| v.fill(0.0)),
        )
        .unwrap();
        let mut sys = b.seal().unwrap();
        assert!(sys.guess(sys.port(c_in, "b").unwrap(), &[t_cold]));
        assert!(sys.guess(sys.port(c_out, "b").unwrap(), &[t_init]));
        let dt = 32.0 / (n_steps as f64);
        with_cx(1402, |cx| {
            for _ in 0..n_steps {
                sys.step(dt, cx).expect("smooth stefan step");
            }
        });
        sys.state::<PorousBodyState>(pn)
            .unwrap()
            .inner
            .cells
            .iter()
            .map(|c| c.temperature_k)
            .collect()
    };
    // Temporal order-2 ladder at fixed N = 32 (dt = 4, 2, 1, 0.5 s vs fine dt_ref = 0.0625 s).
    let t_ref_dt = run_smooth_stefan_system(32, 512);
    let mut dts = Vec::new();
    let mut dt_errs = Vec::new();
    for steps in [8_usize, 16, 32, 64] {
        let tn = run_smooth_stefan_system(32, steps);
        let l2_sq: f64 = tn
            .iter()
            .zip(&t_ref_dt)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            / (tn.len() as f64);
        dts.push(32.0 / (steps as f64));
        dt_errs.push(l2_sq.sqrt());
    }
    let ladder = RefinementLadder::new(dts, dt_errs).expect("Stefan temporal refinement ladder");
    let verdict = OrderGate { theoretical: 2.0 }
        .check("neumann-stefan-mushy-temporal", LadderSide::Primal, &ladder)
        .expect("Stefan PorousBody1d temporal ladder must converge at order 2");
    log_verdict(
        "fs_porous::component::PorousBody1d",
        "neumann-stefan-mushy-temporal",
        &verdict,
    );
    eprintln!(
        "ORACLE_ROW neumann_stefan_melting_front observed_order={:.6} s_num={s_num:.5} s_exact={s_exact:.5} rel_err={rel_front_err:.4}",
        verdict.fit.observed
    );
    assert!(
        OrderGate { theoretical: 3.0 }
            .check("neumann-stefan-neg-order3", LadderSide::Primal, &ladder)
            .is_err(),
        "order-3 negative control must refuse"
    );
    // Spatial axis liveness: monotonic L2 error reduction across N = 16 -> 32 -> 64 vs N = 128.
    let t_ref_x = run_smooth_stefan_system(128, 32);
    let mut x_errs = Vec::new();
    for n in [16_usize, 32, 64] {
        let tn = run_smooth_stefan_system(n, 32);
        let ratio = 128 / n;
        let mut l2_sq = 0.0;
        for i in 0..n {
            let ref_avg: f64 =
                t_ref_x[i * ratio..(i + 1) * ratio].iter().sum::<f64>() / (ratio as f64);
            let diff = tn[i] - ref_avg;
            l2_sq += diff * diff / (n as f64);
        }
        x_errs.push(l2_sq.sqrt());
    }
    assert!(
        x_errs[1] < x_errs[0] && x_errs[2] < x_errs[1] && x_errs[0] / x_errs[1] > 3.2,
        "Stefan spatial refinement must decrease quadratically: {x_errs:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn neumann_stefan_melting_front_halved_step() {
    use std::collections::BTreeSet;
    use std::path::Path;

    use fs_matdb::NormalizedMaterialCardPack;
    use fs_math::det::{erf, erfc, exp, sqrt};
    use fs_porous::component::PorousBodyState;
    use fs_qty::{Dims, QtyAny};
    use fs_scenario::assembly::draft::{
        DraftAssembly, DraftAssemblyInput, DraftEnvironment, DraftGeometrySource,
        DraftInitialState, DraftPartDecl, DraftPartKind, FidelityErrorBudget, FidelityPolicy,
        FidelityRung, PhysicsDomain, PrimitiveShape, SourceDecl, SourceTarget, StepPolicy,
        TimeHistory, TimePlan, TimeScheme,
    };
    use fs_scenario::assembly::{MaterialRef, ParameterKey, ReferenceState};
    use fs_scenario::{EntityCatalog, EntityDeclaration, FrameId, Scenario};
    use fs_system::lowering::CardStore;

    fn solve_neumann_lambda(ste_s: f64, ste_l: f64, nu: f64) -> f64 {
        let f = |lam: f64| -> f64 {
            let t1 = ste_s / (exp(lam * lam) * erf(lam));
            let t2 = ste_l / (nu * exp(nu * nu * lam * lam) * erfc(nu * lam));
            t1 - t2 - lam * sqrt(PI)
        };
        let (mut lo, mut hi) = (1.0e-5, 2.0);
        for _ in 0..100 {
            let mid = 0.5 * (lo + hi);
            if f(mid) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }

    let water_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/assemblies/packs/water-liquid-iapws-sr6-08.fsmcdpk");
    let water_pack = NormalizedMaterialCardPack::from_bytes(
        &std::fs::read(&water_path).expect("read IAPWS water pack"),
    )
    .expect("decode IAPWS water pack");
    let water_hash = water_pack.card().content_hash();

    let mut cards = CardStore::new();
    cards.insert_material(water_pack.card().clone());
    let mut reg = LoweringRegistry::with_kernel_defaults();
    try_register_owner_defaults(&mut reg).expect("register owner defaults");

    let len_dims = Dims([1, 0, 0, 0, 0, 0]);
    let temp_dims = Dims([0, 0, 0, 1, 0, 0]);
    let press_dims = Dims([-1, 1, -2, 0, 0, 0]);
    let vel_dims = Dims([1, 0, -1, 0, 0, 0]);
    let ang_vel_dims = Dims([0, 0, -1, 0, 0, 0]);
    let spec_e_dims = Dims([2, 0, -2, 0, 0, 0]);
    let spec_cp_dims = Dims([2, 0, -2, -1, 0, 0]);
    let k_dims = Dims([1, 1, -3, -1, 0, 0]);
    let htc_dims = Dims([0, 1, -3, -1, 0, 0]);

    let l_m = 0.06;
    let n_cells = 64_u32;
    let t_init = 283.15;
    let t_cold = 253.15;
    let t_m = 273.15;
    let cp_ice = 2_100.0;
    let k_ice = 2.20;
    let l_f = 333_600.0;
    let t_final = 180.0;

    let run_at_dt = |dt_s: f64| -> (f64, f64, f64, f64, f64) {
        let mut catalog = EntityCatalog::new();
        let root = catalog
            .declare(EntityDeclaration::assembly("neumann_stefan_melting_front"))
            .unwrap();
        let slab_id = catalog
            .declare(EntityDeclaration::part(root, "slab"))
            .unwrap();
        let mut env = DraftEnvironment::earth_lab_air();
        env.base.ambient_temperature = QtyAny::new(t_init, temp_dims);
        env.base.ambient_pressure = QtyAny::new(100_000.0, press_dims);
        let scenario = Scenario::new("neumann_stefan_melting_front", 0x57EF, env.base.clone());

        let draft = DraftAssembly::admit(
            DraftAssemblyInput {
                name: "neumann_stefan_melting_front".into(),
                root,
                catalog,
                reference_state: Some(ReferenceState::Assembled),
                environment: env,
                time_plan: TimePlan {
                    horizon: QtyAny::new(t_final, Dims([0, 0, 1, 0, 0, 0])),
                    step_policy: StepPolicy::Fixed {
                        dt: QtyAny::new(dt_s, Dims([0, 0, 1, 0, 0, 0])),
                    },
                    default_sample_rate: QtyAny::new(1.0, Dims([0, 0, -1, 0, 0, 0])),
                    scheme: TimeScheme::Sdirk2,
                },
                parts: vec![DraftPartDecl {
                    entity: slab_id,
                    name: "slab".into(),
                    kind: DraftPartKind::Solid,
                    geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                        lx: QtyAny::new(l_m, len_dims),
                        ly: QtyAny::new(0.10, len_dims),
                        lz: QtyAny::new(0.10, len_dims),
                    }),
                    materials: vec![MaterialRef {
                        card: water_hash,
                        query_point: vec![
                            (
                                ParameterKey::new("temperature", temp_dims),
                                QtyAny::new(t_init, temp_dims),
                            ),
                            (
                                ParameterKey::new("pressure", press_dims),
                                QtyAny::new(100_000.0, press_dims),
                            ),
                            (
                                ParameterKey::new("phase-liquid", Dims::NONE),
                                QtyAny::dimensionless(1.0),
                            ),
                        ],
                        frame: FrameId(0),
                        layer: None,
                        unknown: vec![],
                    }],
                    physics: BTreeSet::from([PhysicsDomain::Thermal, PhysicsDomain::Fluid]),
                    fidelity: FidelityPolicy {
                        rungs: vec![FidelityRung::OneDField { cells: n_cells }],
                        error_budget: FidelityErrorBudget {
                            relative_tol: 1.0e-6,
                            absolute_tol: QtyAny::dimensionless(1.0e-12),
                            max_work_units: Some(128),
                        },
                    },
                    uncertainty: vec![],
                    initial: Some(DraftInitialState {
                        position: [QtyAny::new(0.0, len_dims); 3],
                        orientation: [1.0, 0.0, 0.0, 0.0],
                        linear_velocity: [QtyAny::new(0.0, vel_dims); 3],
                        angular_velocity: [QtyAny::new(0.0, ang_vel_dims); 3],
                        temperature: Some(QtyAny::new(t_init, temp_dims)),
                        fission_power: None,
                    }),
                    nuclear_data: None,
                    gravcomp: None,
                }],
                joints: Vec::new(),
                gear_meshes: Vec::new(),
                interfaces: Vec::new(),
                sources: vec![
                    SourceDecl {
                        name: "latent_fusion".into(),
                        target: SourceTarget::Port {
                            entity: slab_id,
                            port: "latent-fusion".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(l_f, spec_e_dims)),
                    },
                    SourceDecl {
                        name: "melting_temp".into(),
                        target: SourceTarget::Port {
                            entity: slab_id,
                            port: "melting-temp".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(t_m, temp_dims)),
                    },
                    SourceDecl {
                        name: "mushy_width".into(),
                        target: SourceTarget::Port {
                            entity: slab_id,
                            port: "mushy-delta-t".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(0.25, temp_dims)),
                    },
                    SourceDecl {
                        name: "ice_cp".into(),
                        target: SourceTarget::Port {
                            entity: slab_id,
                            port: "solid-specific-heat".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(cp_ice, spec_cp_dims)),
                    },
                    SourceDecl {
                        name: "ice_k".into(),
                        target: SourceTarget::Port {
                            entity: slab_id,
                            port: "solid-conductivity".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(k_ice, k_dims)),
                    },
                    SourceDecl {
                        name: "cold_wall_temp".into(),
                        target: SourceTarget::Port {
                            entity: slab_id,
                            port: "x_min-temp".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(t_cold, temp_dims)),
                    },
                    SourceDecl {
                        name: "cold_wall_htc".into(),
                        target: SourceTarget::Port {
                            entity: slab_id,
                            port: "x_min-htc".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(50_000.0, htc_dims)),
                    },
                    SourceDecl {
                        name: "warm_wall_temp".into(),
                        target: SourceTarget::Port {
                            entity: slab_id,
                            port: "x_max-temp".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(t_init, temp_dims)),
                    },
                    SourceDecl {
                        name: "warm_wall_htc".into(),
                        target: SourceTarget::Port {
                            entity: slab_id,
                            port: "x_max-htc".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(50_000.0, htc_dims)),
                    },
                ],
                probes: Vec::new(),
                controllers: Vec::new(),
            },
            &scenario,
        )
        .expect("admit Stefan draft");

        let mut lowered = reg.lower(&draft, &cards).expect("lower Stefan draft");
        let p_node = lowered.node_map["slab.porous"];
        let st0 = lowered.system.state::<PorousBodyState>(p_node).unwrap();
        let m0 = st0.total_mass_kg();
        let h0 = st0.inner.total_enthalpy_j();
        let rho_eff = m0 / (l_m * 0.01);
        let n_steps = (t_final / dt_s).round() as usize;
        with_cx(1402, |cx| {
            for k in 0..n_steps {
                lowered
                    .system
                    .step(dt_s, cx)
                    .unwrap_or_else(|e| panic!("Stefan step failed at dt={dt_s} step={k}: {e}"));
            }
        });
        let st_end = lowered.system.state::<PorousBodyState>(p_node).unwrap();
        let dx = l_m / f64::from(n_cells);
        let mut s_num = 0.0;
        for i in 0..(n_cells as usize - 1) {
            let t0_c = st_end.inner.cells[i].temperature_k;
            let t1_c = st_end.inner.cells[i + 1].temperature_k;
            if t0_c <= t_m && t1_c >= t_m {
                let frac = (t_m - t0_c) / (t1_c - t0_c).max(1.0e-12);
                s_num = ((i as f64) + 0.5 + frac) * dx;
                break;
            }
        }
        let mass_err = (st_end.total_mass_kg() - m0).abs();
        let e_res = lowered.system.ledger().energy_residual_j().abs();
        (s_num, rho_eff, h0, mass_err, e_res)
    };

    let (s_half, rho_eff, h0_half, mass_err_half, e_res_half) = run_at_dt(0.5);
    let (s_full, _, h0_full, mass_err_full, e_res_full) = run_at_dt(1.0);

    let cp_liq = 4_195.142_262_509_76;
    let k_liq = 0.578_787_260_736_538;
    let alpha_ice = k_ice / (rho_eff * cp_ice);
    let alpha_liq = k_liq / (rho_eff * cp_liq);
    let ste_ice = cp_ice * (t_m - t_cold) / (0.99 * l_f);
    let ste_liq = cp_liq * (t_init - t_m) / (0.99 * l_f);
    let nu = sqrt(alpha_ice / alpha_liq);
    let lam = solve_neumann_lambda(ste_ice, ste_liq, nu);
    let s_exact = 2.0 * lam * sqrt(alpha_ice * t_final);

    let rel_half = (s_half - s_exact).abs() / s_exact;
    let rel_full = (s_full - s_exact).abs() / s_exact;
    assert!(
        rel_full < 0.06,
        "dt=1.0s Stefan front mismatch: s_full={s_full:.5} m vs s_exact={s_exact:.5} m (rel={rel_full:.4})"
    );
    assert!(
        rel_half < 0.06,
        "dt=0.5s Stefan front mismatch: s_half={s_half:.5} m vs s_exact={s_exact:.5} m (rel={rel_half:.4})"
    );
    assert!(
        (s_half - s_full).abs() / s_exact < 0.01,
        "halved and nominal Stefan fronts must agree within 1%: s_half={s_half:.5} vs s_full={s_full:.5}"
    );
    assert!(mass_err_half <= 1.0e-11, "halved mass drift {mass_err_half}");
    assert!(mass_err_full <= 1.0e-11, "nominal mass drift {mass_err_full}");
    assert!(e_res_half <= 1.0e-11 * h0_half.abs().max(1.0), "halved energy residual {e_res_half}");
    assert!(e_res_full <= 1.0e-11 * h0_full.abs().max(1.0), "nominal energy residual {e_res_full}");
}

// ============================================================================
// 15. fs_material::visco::slab_ted::component::ZenerThermoelasticBeam
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn zener_thermoelastic_beam_loss_peak_order2_and_lowering() {
    use std::collections::BTreeSet;
    use std::path::Path;

    use fs_matdb::NormalizedMaterialCardPack;
    use fs_material::visco::slab_ted::component::{
        ZenerBeamSpec, ZenerBeamState, ZenerThermoelasticBeam,
    };
    use fs_ports::component::conformance::{
        Case, LadderSide, OrderGate, RefinementLadder, check_component, check_port_tangent,
        check_stage_residual,
    };
    use fs_qty::{Dims, QtyAny};
    use fs_scenario::assembly::draft::{
        DraftAssembly, DraftAssemblyInput, DraftEnvironment, DraftGeometrySource,
        DraftInitialState, DraftPartDecl, DraftPartKind, FidelityErrorBudget, FidelityPolicy,
        FidelityRung, PhysicsDomain, PrimitiveShape, StepPolicy, TimePlan, TimeScheme,
    };
    use fs_scenario::assembly::{MaterialRef, ParameterKey, ReferenceState};
    use fs_scenario::{EntityCatalog, EntityDeclaration, FrameId, Scenario};
    use fs_system::elements::{HeatCapacity, Mass, Motion};
    use fs_system::lowering::CardStore;

    let name = canonical_component_name::<ZenerThermoelasticBeam>();
    assert_eq!(
        name,
        "fs_material::visco::slab_ted::component::ZenerThermoelasticBeam"
    );

    // NASA TN D-6448 Aluminum 2024-T3 properties at 300 K.
    let e_pa = 72.4e9;
    let nu = 0.33;
    let alpha = 23.0e-6;
    let rho = 2_705.0;
    let cp = 840.0;
    let k_th = 126.0;
    let t0 = 300.0;
    let len_m = 0.098;
    let width_m = 0.010;
    let thick_m = 0.001;
    let lambda1 = 1.875_104_068_711_961_3_f64;
    let m_eff = 0.25 * rho * width_m * thick_m * len_m;
    let k_iso =
        (fs_math::det::powi(lambda1, 4) / 48.0) * e_pa * width_m * thick_m.powi(3) / len_m.powi(3);
    let c_th = rho * cp * width_m * thick_m * len_m;
    let omega1 = (k_iso / m_eff).sqrt();

    let base_spec = ZenerBeamSpec {
        young_modulus_pa: e_pa,
        poisson_ratio: nu,
        thermal_expansion_per_k: alpha,
        density_kg_m3: rho,
        specific_heat_j_kg_k: cp,
        conductivity_w_m_k: k_th,
        reference_temperature_k: t0,
        thickness_m: thick_m,
        isothermal_stiffness_n_m: k_iso,
        band_rad_s: (0.0, 20.0 * omega1),
        truncation_tolerance: 1.0e-4,
        max_branches: 12,
    };

    // 1. Planted bad parameter refusals.
    assert!(
        ZenerThermoelasticBeam::new(ZenerBeamSpec {
            thickness_m: 0.0,
            ..base_spec
        })
        .is_err()
    );
    assert!(
        ZenerThermoelasticBeam::new(ZenerBeamSpec {
            poisson_ratio: 0.5,
            ..base_spec
        })
        .is_err()
    );
    assert!(
        ZenerThermoelasticBeam::new(ZenerBeamSpec {
            max_branches: 0,
            ..base_spec
        })
        .is_err()
    );

    let beam = ZenerThermoelasticBeam::new(base_spec).expect("admit Zener beam");
    let tau0 = beam.first_relaxation_time_s();

    // 2. Full conformance kit: Component, PortTangent, StageResidual.
    let s0 = ZenerBeamState::at_displacement(1.0e-3, beam.branch_count()).unwrap();
    let mut stale = ZenerBeamState::at_displacement(-2.0e-3, beam.branch_count()).unwrap();
    stale.branch_stretch_m[0] = 5.0e-4;
    let case = Case {
        state: &s0,
        stale: &stale,
        dt_s: 5.0e-4,
        inputs: &[0.25, 300.0],
    };
    with_cx(1501, |cx| {
        check_component(&beam, &case, cx).expect("ZenerThermoelasticBeam Component conformance");
        check_port_tangent(&beam, &case, 1.0e-6, 1.0e-5, cx)
            .expect("ZenerThermoelasticBeam PortTangent conformance");
        check_stage_residual(&beam, &case, &[], 1.0e-6, 1.0e-5, cx)
            .expect("ZenerThermoelasticBeam StageResidual conformance");
    });

    // 3. Exact Zener (1937) / Lifshitz-Roukes (2000) loss-factor spectrum & peak at omega*tau0 ~ 1.
    let q_low = beam.loss_factor(0.1 / tau0);
    let q_peak = beam.loss_factor(1.0 / tau0);
    let q_high = beam.loss_factor(10.0 / tau0);
    assert!(
        q_peak > 4.0 * q_low && q_peak > 4.0 * q_high,
        "Zener Debye loss peak must occur near omega*tau0=1: low={q_low:.3e}, peak={q_peak:.3e}, high={q_high:.3e}"
    );
    for factor in [0.1, 0.5, 1.0, 2.0, 10.0] {
        let omega = factor / tau0;
        let prony = beam.loss_factor(omega);
        let exact = beam.exact_slab_loss_factor(omega);
        let rel = (prony - exact).abs() / exact;
        assert!(
            rel < 1.0e-3,
            "Zener loss mismatch at omega*tau0={factor}: prony={prony:.6e} vs exact={exact:.6e} (rel={rel:.3e})"
        );
    }

    // 4. Planted ablation: alpha = 0 collapses thermoelastic dissipation to exact zero.
    let beam_zero_alpha = ZenerThermoelasticBeam::new(ZenerBeamSpec {
        thermal_expansion_per_k: 0.0,
        ..base_spec
    })
    .expect("zero-alpha ablation beam");
    assert_eq!(beam_zero_alpha.relaxation_strength(), 0.0);
    assert_eq!(beam_zero_alpha.loss_factor(1.0 / tau0), 0.0);

    // 5. Coupled Mass + ZenerThermoelasticBeam + HeatCapacity: linear_core_cached + 2nd-order temporal ladder.
    let run_coupled = |beam_inst: ZenerThermoelasticBeam,
                       dt_s: f64,
                       n_steps: usize|
     -> (f64, f64, f64, bool, f64) {
        let v0 = 1.0;
        let z0 = beam_inst.zero_state();
        let mut b = SystemBuilder::new();
        let mn = b
            .add_with_tangent_and_stage_residual(
                "mass",
                Mass::new(m_eff).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: v0,
                },
            )
            .unwrap();
        let bn = b
            .add_with_tangent_and_stage_residual("beam", beam_inst, z0)
            .unwrap();
        let tn = b
            .add_with_tangent_and_stage_residual("therm", HeatCapacity::new(c_th).unwrap(), t0)
            .unwrap();
        b.bond(b.port(mn, "p").unwrap(), b.port(bn, "a").unwrap())
            .unwrap();
        b.bond(b.port(tn, "heat").unwrap(), b.port(bn, "heat").unwrap())
            .unwrap();
        let mut sys = b.seal().unwrap();
        assert!(sys.guess(sys.port(bn, "heat").unwrap(), &[t0]));
        let cached = sys.execution_plan().blocks[0].linear_core_cached;
        with_cx(1502, |cx| {
            for _ in 0..n_steps {
                sys.step(dt_s, cx).expect("coupled zener beam step");
            }
        });
        let m_end = *sys.state::<Motion>(mn).unwrap();
        let t_end = *sys.state::<f64>(tn).unwrap();
        let res = sys.ledger().energy_residual_j().abs();
        (m_end.position_m, m_end.velocity_m_s, t_end, cached, res)
    };

    let horizon = 0.02;
    let (q_ref, v_ref, t_ref, cached_ref, res_ref) =
        run_coupled(beam.clone(), horizon / 2048.0, 2048);
    assert!(
        cached_ref,
        "ZenerThermoelasticBeam + Mass + HeatCapacity must enable linear_core_cached"
    );
    assert!(res_ref <= 1.0e-12, "reference energy residual {res_ref}");
    assert!(
        t_ref > t0,
        "coupled Zener ring-down must heat the beam: t_ref={t_ref} vs t0={t0}"
    );
    let (_, _, t_ablate, _, _) = run_coupled(beam_zero_alpha, horizon / 128.0, 128);
    assert!(
        (t_ablate - t0).abs() <= 1.0e-15,
        "alpha=0 ablation must produce zero heating: t_ablate={t_ablate}"
    );

    let mut hs = Vec::new();
    let mut errs = Vec::new();
    for n in [32_usize, 64, 128, 256] {
        let dt = horizon / (n as f64);
        let (q_n, v_n, _, cached, res) = run_coupled(beam.clone(), dt, n);
        assert!(cached);
        assert!(res <= 1.0e-12, "energy residual {res} at n={n}");
        let err = ((q_n - q_ref).powi(2) + ((v_n - v_ref) / omega1).powi(2)).sqrt();
        hs.push(dt);
        errs.push(err);
    }
    let ladder = RefinementLadder::new(hs, errs).expect("Zener refinement ladder");
    let verdict = OrderGate { theoretical: 2.0 }
        .check("zener-thermoelastic-midpoint", LadderSide::Primal, &ladder)
        .expect("ZenerThermoelasticBeam midpoint ring-down must converge at order 2");
    log_verdict(&name, "zener-thermoelastic-midpoint", &verdict);
    eprintln!(
        "ORACLE_ROW ZenerThermoelasticBeam observed_order={:.6} q_peak={q_peak:.6e} delta_T={:.3e} K",
        verdict.fit.observed,
        t_ref - t0
    );
    assert!(
        OrderGate { theoretical: 3.0 }
            .check("zener-neg-order3", LadderSide::Primal, &ladder)
            .is_err(),
        "order-3 negative control must refuse"
    );

    // 6. End-to-end declarative DraftAssembly lowering with real NASA TN D-6448 pack.
    let al_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/assemblies/packs/aluminum-2024-t3-nasa-tn-d6448.fsmcdpk");
    let al_pack = NormalizedMaterialCardPack::from_bytes(
        &std::fs::read(&al_path).expect("read NASA TN D-6448 pack"),
    )
    .expect("decode NASA TN D-6448 pack");
    let al_hash = al_pack.card().content_hash();

    let mut cards = CardStore::new();
    cards.insert_material(al_pack.card().clone());
    let mut reg = LoweringRegistry::with_kernel_defaults();
    try_register_owner_defaults(&mut reg).expect("register owner defaults including thermoelastic");

    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("zener_beam_draft"))
        .unwrap();
    let beam_id = catalog
        .declare(EntityDeclaration::part(root, "beam"))
        .unwrap();
    let len_dims = Dims([1, 0, 0, 0, 0, 0]);
    let temp_dims = Dims([0, 0, 0, 1, 0, 0]);
    let vel_dims = Dims([1, 0, -1, 0, 0, 0]);
    let ang_vel_dims = Dims([0, 0, -1, 0, 0, 0]);
    let power_dims = Dims([2, 1, -3, 0, 0, 0]);

    let mut env = DraftEnvironment::earth_lab_air();
    env.base.ambient_temperature = QtyAny::new(t0, temp_dims);
    let scenario = Scenario::new("zener_beam_draft", 0x2E4E, env.base.clone());
    let draft = DraftAssembly::admit(
        DraftAssemblyInput {
            name: "zener_beam_draft".into(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Assembled),
            environment: env,
            time_plan: TimePlan {
                horizon: QtyAny::new(0.1, Dims([0, 0, 1, 0, 0, 0])),
                step_policy: StepPolicy::Fixed {
                    dt: QtyAny::new(5.0e-4, Dims([0, 0, 1, 0, 0, 0])),
                },
                default_sample_rate: QtyAny::new(2_000.0, Dims([0, 0, -1, 0, 0, 0])),
                scheme: TimeScheme::Explicit,
            },
            parts: vec![DraftPartDecl {
                entity: beam_id,
                name: "beam".into(),
                kind: DraftPartKind::Solid,
                geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                    lx: QtyAny::new(len_m, len_dims),
                    ly: QtyAny::new(width_m, len_dims),
                    lz: QtyAny::new(thick_m, len_dims),
                }),
                materials: vec![MaterialRef {
                    card: al_hash,
                    query_point: vec![(
                        ParameterKey::new("T", temp_dims),
                        QtyAny::new(t0, temp_dims),
                    )],
                    frame: FrameId(0),
                    layer: None,
                    unknown: vec![],
                }],
                physics: BTreeSet::from([PhysicsDomain::Mechanics, PhysicsDomain::Thermal]),
                fidelity: FidelityPolicy {
                    rungs: vec![FidelityRung::Modal { mode_count: 6 }],
                    error_budget: FidelityErrorBudget {
                        relative_tol: 1.0e-6,
                        absolute_tol: QtyAny::dimensionless(1.0e-12),
                        max_work_units: Some(128),
                    },
                },
                uncertainty: vec![],
                initial: Some(DraftInitialState {
                    position: [QtyAny::new(0.0, len_dims); 3],
                    orientation: [1.0, 0.0, 0.0, 0.0],
                    linear_velocity: [
                        QtyAny::new(0.0, vel_dims),
                        QtyAny::new(0.0, vel_dims),
                        QtyAny::new(1.0, vel_dims),
                    ],
                    angular_velocity: [QtyAny::new(0.0, ang_vel_dims); 3],
                    temperature: Some(QtyAny::new(t0, temp_dims)),
                    fission_power: None,
                }),
                nuclear_data: None,
                gravcomp: None,
            }],
            joints: Vec::new(),
            gear_meshes: Vec::new(),
            interfaces: Vec::new(),
            sources: Vec::new(),
            probes: Vec::new(),
            controllers: Vec::new(),
        },
        &scenario,
    )
    .expect("admit Zener beam draft");

    let mut lowered = reg.lower(&draft, &cards).expect("lower Zener beam draft");
    lowered
        .receipt
        .verify_completeness()
        .expect("Zener lowering provenance receipt must be complete");
    let m_node = lowered.node_map["beam.mass"];
    let t_node = lowered.node_map["beam.thermal"];
    let z_node = lowered.node_map["beam.zener"];
    let e_mech_0 = 0.5 * m_eff * 1.0_f64.powi(2);
    with_cx(1503, |cx| {
        for _ in 0..200 {
            lowered.system.step(5.0e-4, cx).expect("lowered Zener step");
        }
    });
    let m_end = *lowered.system.state::<Motion>(m_node).unwrap();
    let t_end = *lowered.system.state::<f64>(t_node).unwrap();
    let z_end = *lowered.system.state::<ZenerBeamState>(z_node).unwrap();
    let e_kin_end = 0.5 * m_eff * m_end.velocity_m_s * m_end.velocity_m_s;
    let e_pot_end = 0.5 * k_iso * z_end.displacement_m * z_end.displacement_m;
    let heated_j = c_th * (t_end - t0);
    assert!(
        heated_j > 0.05 * e_mech_0 && e_kin_end + e_pot_end < 0.95 * e_mech_0,
        "Zener thermoelastic ring-down over 0.1 s (~9 cycles at peak) must dissipate > 5% mechanical energy into beam heat: heated_j={heated_j:.6e}, e_mech_0={e_mech_0:.6e}"
    );
    assert!(
        lowered.system.ledger().energy_residual_j().abs() <= 1.0e-12,
        "lowered Zener beam energy residual {} J",
        lowered.system.ledger().energy_residual_j()
    );
    assert!(
        lowered.system.ledger().entropy_generated_j_per_k() > 0.0,
        "lowered Zener beam must produce strictly positive entropy"
    );
}

// ============================================================================
// 16. fs_lbm::conjugate::component::VoxelChtDomain (L4 Pires-Fonseca CHT bridge)
// ============================================================================

#[cfg(feature = "cht-slices")]
#[test]
#[allow(clippy::too_many_lines)]
fn voxel_cht_l4_pires_fonseca_equiv_and_order1() {
    use std::collections::BTreeSet;
    use std::path::Path;

    use fs_lbm::conjugate::component::{MAX_LAMINAR_FLAT_FIN_RE, VoxelChtDomain, VoxelChtState};
    use fs_lbm::conjugate::{
        ConvectionScheme, EnergyConfig, FluidProperties, FvBoundary, MomentumReconstruction,
        SimpleConfig, SolidMaterial, ThermalFace, ThermalSetup, Voxel, VoxelDomain, simple_flow,
        solve_energy,
    };
    use fs_lbm::d3q19::Face3;
    use fs_matdb::NormalizedMaterialCardPack;
    use fs_ports::component::conformance::{
        Case, LadderSide, OrderGate, RefinementLadder, check_component, check_port_tangent,
    };
    use fs_qty::{Dims, QtyAny};
    use fs_scenario::assembly::draft::{
        DraftAssembly, DraftAssemblyInput, DraftEnvironment, DraftGeometrySource,
        DraftInitialState, DraftPartDecl, DraftPartKind, FidelityErrorBudget, FidelityPolicy,
        FidelityRung, PhysicsDomain, PrimitiveShape, SourceDecl, SourceTarget, StepPolicy,
        TimeHistory, TimePlan, TimeScheme,
    };
    use fs_scenario::assembly::{MaterialRef, ParameterKey, ReferenceState};
    use fs_scenario::{EntityCatalog, EntityDeclaration, FrameId, Scenario};
    use fs_system::lowering::CardStore;

    let name = canonical_component_name::<VoxelChtDomain>();
    assert_eq!(name, "fs_lbm::conjugate::component::VoxelChtDomain");

    // Pires & Fonseca (2024) Model 2 flat-strip aluminum fins (Table 1 geometry & fluid).
    let l_pf = 0.090_f64;
    let hf_pf = 0.0113_f64;
    let b_pf = 0.00186_f64;
    let t_pf = 0.00086_f64;
    let dh_pf = 2.0 * b_pf * hf_pf / (b_pf + hf_pf);
    let (rho_a, nu_a, k_a, cp_a, k_al) = (1.204, 1.516e-5, 0.02514, 1007.0, 200.0);
    let (t_in_pf, t_b_pf) = (291.15, 313.15);
    let dt_pf = t_b_pf - t_in_pf;
    let y_fl_pf = 0.5 * b_pf;
    let y_tot_pf = 0.5 * (b_pf + t_pf);
    let ab_half = l_pf * y_fl_pf;
    let af_half = l_pf * hf_pf;

    let solve_nu_pf = |q_half: f64| -> f64 {
        let mut h = (q_half / dt_pf) / (ab_half + af_half);
        for _ in 0..50 {
            let m = (2.0 * h / (k_al * t_pf)).sqrt();
            let mh = m * hf_pf;
            let eta = if mh > 1.0e-12 { mh.tanh() / mh } else { 1.0 };
            h = (q_half / dt_pf) / (ab_half + eta * af_half);
        }
        h * dh_pf / k_a
    };

    let build_pf_inputs = |nx: usize, ny_f: usize, ny_s: usize, nz: usize, re_v: f64| {
        let v_in = re_v * nu_a / dh_pf;
        let wx = vec![l_pf / (nx as f64); nx];
        let mut wy = Vec::with_capacity(ny_f + ny_s);
        wy.extend(std::iter::repeat_n(y_fl_pf / (ny_f as f64), ny_f));
        wy.extend(std::iter::repeat_n(
            (y_tot_pf - y_fl_pf) / (ny_s as f64),
            ny_s,
        ));
        let wz = vec![hf_pf / (nz as f64); nz];
        let domain = VoxelDomain::graded_from_fn([wx, wy, wz], |[_x, y, _z]| {
            if y >= y_fl_pf {
                Voxel::Solid(0)
            } else {
                Voxel::Fluid
            }
        })
        .expect("graded Pires-Fonseca domain");
        let fluid = FluidProperties {
            density_kg_m3: rho_a,
            specific_heat_j_kg_k: cp_a,
            conductivity_w_m_k: k_a,
            kinematic_viscosity_m2_s: nu_a,
        };
        let mut solid = SolidMaterial::new("aluminium", k_al);
        solid.volumetric_heat_capacity_j_m3_k = Some(2_700.0 * 945.584);
        let mut flow_cfg = SimpleConfig::new([
            FvBoundary::Inlet {
                velocity: [v_in, 0.0, 0.0],
            },
            FvBoundary::Outlet,
            FvBoundary::Symmetry,
            FvBoundary::Symmetry,
            FvBoundary::wall(),
            FvBoundary::wall(),
        ]);
        flow_cfg.scheme = ConvectionScheme::Upwind;
        flow_cfg.momentum_reconstruction = MomentumReconstruction::Minmod;
        flow_cfg.tolerance = 1.0e-6;
        let setup = ThermalSetup::new([
            ThermalFace::Inflow {
                temperature: t_in_pf,
            },
            ThermalFace::Outflow {
                backflow_temperature: t_in_pf,
            },
            ThermalFace::Adiabatic,
            ThermalFace::Adiabatic,
            ThermalFace::Temperature(t_b_pf),
            ThermalFace::Adiabatic,
        ]);
        let ecfg = EnergyConfig {
            scheme: ConvectionScheme::Exponential,
            tolerance: 1.0e-12,
            max_iterations: 50_000,
        };
        (domain, fluid, vec![solid], flow_cfg, setup, ecfg)
    };

    // 1. Planted negative controls: Re > 2000 and nonfinite fluid property refuse loudly.
    with_cx(1601, |cx| {
        let (dom, fl, sol, fcfg, tset, ecfg) = build_pf_inputs(6, 2, 1, 4, 2_400.0);
        assert!(
            VoxelChtDomain::from_laminar_flow(
                dom,
                fl,
                sol,
                &fcfg,
                tset,
                ecfg,
                Face3::ZMin,
                Face3::XMin,
                Face3::XMax,
                2_400.0,
                MAX_LAMINAR_FLAT_FIN_RE,
                cx,
            )
            .is_err(),
            "supercritical Re = 2400 > 2000 must refuse loudly"
        );

        let (dom, mut fl, sol, fcfg, tset, ecfg) = build_pf_inputs(6, 2, 1, 4, 1_200.0);
        fl.conductivity_w_m_k = f64::NAN;
        assert!(
            VoxelChtDomain::from_laminar_flow(
                dom,
                fl,
                sol,
                &fcfg,
                tset,
                ecfg,
                Face3::ZMin,
                Face3::XMin,
                Face3::XMax,
                1_200.0,
                MAX_LAMINAR_FLAT_FIN_RE,
                cx,
            )
            .is_err(),
            "nonfinite fluid card conductivity must refuse loudly"
        );
    });

    // 2. Full v1 Component + PortTangent conformance kit on a compact 4x(2+1)x4 CHT domain.
    let small_cht = with_cx(1602, |cx| {
        let (dom, fl, sol, fcfg, tset, ecfg) = build_pf_inputs(4, 2, 1, 4, 1_200.0);
        VoxelChtDomain::from_laminar_flow(
            dom,
            fl,
            sol,
            &fcfg,
            tset,
            ecfg,
            Face3::ZMin,
            Face3::XMin,
            Face3::XMax,
            1_200.0,
            MAX_LAMINAR_FLAT_FIN_RE,
            cx,
        )
        .expect("build compact laminar CHT component")
    });
    let s0 = small_cht.uniform_state(t_in_pf).unwrap();
    let stale = small_cht.uniform_state(350.0).unwrap();
    let case = Case {
        state: &s0,
        stale: &stale,
        dt_s: 0.5,
        inputs: &[t_b_pf, t_in_pf, 0.25],
    };
    with_cx(1603, |cx| {
        check_component(&small_cht, &case, cx).expect("VoxelChtDomain Component conformance");
        check_port_tangent(&small_cht, &case, 1.0e-4, 1.0e-4, cx)
            .expect("VoxelChtDomain PortTangent conformance");
    });

    // 3. Exact <= 1e-10 equivalence against standalone fs-lbm::conjugate (cooling-cht) across
    //    all 4 Pires-Fonseca 2024 laminar points (Re = 820, 1200, 1600, 2000) + L4 <= 9.81% check.
    let tsv_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/vv-corpus/level-c/pires-fonseca-2024/digitized.tsv");
    let tsv = std::fs::read_to_string(&tsv_path).expect("read Pires-Fonseca digitized.tsv");
    let mut pf_points: Vec<(f64, f64, f64)> = Vec::new();
    for line in tsv.lines().skip(1) {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.first() == Some(&"flat-plate-fins") {
            let re_v: f64 = cols[1].parse().unwrap();
            let nu_exp: f64 = cols[2].parse().unwrap();
            let re_hw: f64 = cols[3].parse().unwrap();
            let nu_hw: f64 = cols[4].parse().unwrap();
            if re_v <= 2_000.0 {
                // Canonical L4 Table 4 + digitization envelope from scripts/e2e/level_c_validation.sh.
                let env_rel = 0.030 + 0.52 * 0.052 + (nu_hw / nu_exp) + 0.52 * (re_hw / re_v);
                pf_points.push((re_v, nu_exp, env_rel));
            }
        }
    }
    assert_eq!(
        pf_points.len(),
        4,
        "expected 4 laminar flat-plate-fins points"
    );

    let mut max_equiv_rel = 0.0_f64;
    let mut max_exp_rel = 0.0_f64;
    for &(re_v, nu_exp, env_rel) in &pf_points {
        with_cx(1604, |cx| {
            let (dom, fl, sol, fcfg, tset, ecfg) = build_pf_inputs(12, 4, 2, 8, re_v);
            // Standalone cooling-cht path.
            let ref_flow = simple_flow(&dom, &fl, &fcfg, cx.cancel_gate()).unwrap();
            let ref_en = solve_energy(
                &dom,
                &fl,
                &sol,
                &ref_flow.field,
                &tset,
                &ecfg,
                cx.cancel_gate(),
            )
            .unwrap();
            let q_ref = ref_en.report.balance.advective_outflow_w;
            let nu_ref = solve_nu_pf(q_ref);

            // Component bridge path.
            let comp = VoxelChtDomain::from_laminar_flow(
                dom,
                fl,
                sol,
                &fcfg,
                tset,
                ecfg,
                Face3::ZMin,
                Face3::XMin,
                Face3::XMax,
                re_v,
                MAX_LAMINAR_FLAT_FIN_RE,
                cx,
            )
            .expect("Pires-Fonseca VoxelChtDomain");
            let comp_steady = comp
                .solve_steady(t_b_pf, t_in_pf, 0.0, cx)
                .expect("VoxelChtDomain steady solve");
            let q_comp = comp_steady.report.balance.advective_outflow_w;
            let nu_comp = solve_nu_pf(q_comp);

            let equiv_rel = (q_comp - q_ref).abs() / q_ref.abs().max(1.0e-12);
            let nu_equiv_rel = (nu_comp - nu_ref).abs() / nu_ref.abs().max(1.0e-12);
            max_equiv_rel = max_equiv_rel.max(equiv_rel).max(nu_equiv_rel);
            assert!(
                equiv_rel <= 1.0e-10 && nu_equiv_rel <= 1.0e-10,
                "Re={re_v}: Component vs standalone cooling-cht mismatch q_rel={equiv_rel:.3e}, nu_rel={nu_equiv_rel:.3e}"
            );

            let exp_rel = (nu_comp - nu_exp).abs() / nu_exp;
            max_exp_rel = max_exp_rel.max(exp_rel);
            assert!(
                exp_rel <= env_rel && exp_rel <= 0.100,
                "Re={re_v}: Rung-0 L4 envelope exceeded: Nu_sim={nu_comp:.6} vs Nu_exp={nu_exp:.3} (rel={exp_rel:.6} > env={env_rel:.6})"
            );
        });
    }
    // Also pin the worst-case Re=1200 point on the finest L4 receipt rung 27x(9+3)x15 (<= 9.82%, receipt 9.8133%).
    with_cx(1608, |cx| {
        let (re_v, nu_exp, env_rel) = pf_points[1];
        assert!((re_v - 1_200.0).abs() <= 1.0e-9);
        let (dom, fl, sol, fcfg, tset, ecfg) = build_pf_inputs(27, 9, 3, 15, re_v);
        let comp = VoxelChtDomain::from_laminar_flow(
            dom,
            fl,
            sol,
            &fcfg,
            tset,
            ecfg,
            Face3::ZMin,
            Face3::XMin,
            Face3::XMax,
            re_v,
            MAX_LAMINAR_FLAT_FIN_RE,
            cx,
        )
        .expect("Pires-Fonseca Rung-2 VoxelChtDomain");
        let comp_steady = comp
            .solve_steady(t_b_pf, t_in_pf, 0.0, cx)
            .expect("Rung-2 steady solve");
        let nu_comp = solve_nu_pf(comp_steady.report.balance.advective_outflow_w);
        let finest_rel = (nu_comp - nu_exp).abs() / nu_exp;
        assert!(
            finest_rel <= 0.0982 && finest_rel <= env_rel,
            "Rung-2 Re=1200 L4 receipt exceeded: Nu_sim={nu_comp:.6} vs Nu_exp={nu_exp:.3} (rel={finest_rel:.6})"
        );
    });

    // 4. First-order backward-Euler temporal convergence ladder through SystemBuilder (OrderGate 1.0).
    let run_transient = |n_steps: usize| -> (Vec<f64>, f64) {
        let mut b = SystemBuilder::new();
        let node = b
            .add_with_tangent("cht", small_cht.clone(), s0.clone())
            .unwrap();
        b.boundary(
            b.port(node, "base_heat").unwrap(),
            Box::new(move |_, _, v| v[0] = t_b_pf),
        )
        .unwrap();
        b.boundary(
            b.port(node, "convection_sink").unwrap(),
            Box::new(move |_, _, v| v[0] = t_in_pf),
        )
        .unwrap();
        b.boundary(
            b.port(node, "source_heat").unwrap(),
            Box::new(|_, _, v| v[0] = 0.0),
        )
        .unwrap();
        let mut sys = b.seal().unwrap();
        let dt = 2.0 / (n_steps as f64);
        with_cx(1605, |cx| {
            for _ in 0..n_steps {
                sys.step(dt, cx).expect("VoxelChtDomain System step");
            }
        });
        let st = sys
            .state::<VoxelChtState>(node)
            .unwrap()
            .temperature_k
            .clone();
        let res = sys.ledger().energy_residual_j().abs();
        (st, res)
    };
    let (t_ref, res_ref) = run_transient(512);
    assert!(
        res_ref <= 1.0e-10,
        "CHT reference energy residual {res_ref}"
    );
    let mut dts = Vec::new();
    let mut errs = Vec::new();
    for steps in [4_usize, 8, 16, 32] {
        let (tn, res) = run_transient(steps);
        assert!(res <= 1.0e-10, "CHT energy residual {res} at steps={steps}");
        let l2: f64 = (tn
            .iter()
            .zip(&t_ref)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            / (tn.len() as f64))
            .sqrt();
        dts.push(2.0 / (steps as f64));
        errs.push(l2);
    }
    let ladder = RefinementLadder::new(dts, errs).expect("CHT temporal ladder");
    let verdict = OrderGate { theoretical: 1.0 }
        .check("voxel-cht-backward-euler", LadderSide::Primal, &ladder)
        .expect("VoxelChtDomain backward Euler must converge at order 1");
    log_verdict(&name, "voxel-cht-backward-euler", &verdict);
    eprintln!(
        "ORACLE_ROW VoxelChtDomain observed_order={:.6} max_equiv_rel={max_equiv_rel:.3e} max_l4_exp_rel={max_exp_rel:.4}",
        verdict.fit.observed
    );
    assert!(
        OrderGate { theoretical: 2.0 }
            .check("voxel-cht-neg-order2", LadderSide::Primal, &ladder)
            .is_err(),
        "order-2 negative control must refuse backward Euler"
    );

    // 5. End-to-end declarative DraftAssembly lowering via owners::cht + Re > 2000 refusal.
    let al_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk");
    let al_pack = NormalizedMaterialCardPack::from_bytes(
        &std::fs::read(&al_path).expect("read pure Al pack"),
    )
    .expect("decode pure Al pack");
    let al_hash = al_pack.card().content_hash();

    let mut cards = CardStore::new();
    cards.insert_material(al_pack.card().clone());
    let mut reg = LoweringRegistry::with_kernel_defaults();
    try_register_owner_defaults(&mut reg).expect("register owner defaults including cht");

    let build_cht_draft = |re_v: f64| {
        let v_in = re_v * nu_a / dh_pf;
        let mut catalog = EntityCatalog::new();
        let root = catalog
            .declare(EntityDeclaration::assembly("pf_cht_draft"))
            .unwrap();
        let fin_id = catalog
            .declare(EntityDeclaration::part(root, "fin_channel"))
            .unwrap();
        let len_dims = Dims([1, 0, 0, 0, 0, 0]);
        let temp_dims = Dims([0, 0, 0, 1, 0, 0]);
        let vel_dims = Dims([1, 0, -1, 0, 0, 0]);
        let ang_vel_dims = Dims([0, 0, -1, 0, 0, 0]);
        let rho_dims = Dims([-3, 1, 0, 0, 0, 0]);
        let cp_dims = Dims([2, 0, -2, -1, 0, 0]);
        let k_dims = Dims([1, 1, -3, -1, 0, 0]);
        let nu_dims = Dims([2, 0, -1, 0, 0, 0]);

        let mut env = DraftEnvironment::earth_lab_air();
        env.base.ambient_temperature = QtyAny::new(t_in_pf, temp_dims);
        let scenario = Scenario::new("pf_cht_draft", 0x4C34, env.base.clone());
        DraftAssembly::admit(
            DraftAssemblyInput {
                name: "pf_cht_draft".into(),
                root,
                catalog,
                reference_state: Some(ReferenceState::Assembled),
                environment: env,
                time_plan: TimePlan {
                    horizon: QtyAny::new(40.0, Dims([0, 0, 1, 0, 0, 0])),
                    step_policy: StepPolicy::Fixed {
                        dt: QtyAny::new(4.0, Dims([0, 0, 1, 0, 0, 0])),
                    },
                    default_sample_rate: QtyAny::new(0.25, Dims([0, 0, -1, 0, 0, 0])),
                    scheme: TimeScheme::Explicit,
                },
                parts: vec![DraftPartDecl {
                    entity: fin_id,
                    name: "fin_channel".into(),
                    kind: DraftPartKind::Solid,
                    geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                        lx: QtyAny::new(l_pf, len_dims),
                        ly: QtyAny::new(y_tot_pf, len_dims),
                        lz: QtyAny::new(hf_pf, len_dims),
                    }),
                    materials: vec![MaterialRef {
                        card: al_hash,
                        query_point: vec![(
                            ParameterKey::new("T", temp_dims),
                            QtyAny::new(293.15, temp_dims),
                        )],
                        frame: FrameId(0),
                        layer: None,
                        unknown: vec![],
                    }],
                    physics: BTreeSet::from([PhysicsDomain::Thermal, PhysicsDomain::Fluid]),
                    fidelity: FidelityPolicy {
                        rungs: vec![FidelityRung::LatticeBoltzmann {
                            dx: QtyAny::new(0.0075, len_dims),
                        }],
                        error_budget: FidelityErrorBudget {
                            relative_tol: 1.0e-6,
                            absolute_tol: QtyAny::dimensionless(1.0e-12),
                            max_work_units: Some(128),
                        },
                    },
                    uncertainty: vec![],
                    initial: Some(DraftInitialState {
                        position: [QtyAny::new(0.0, len_dims); 3],
                        orientation: [1.0, 0.0, 0.0, 0.0],
                        linear_velocity: [QtyAny::new(0.0, vel_dims); 3],
                        angular_velocity: [QtyAny::new(0.0, ang_vel_dims); 3],
                        temperature: Some(QtyAny::new(t_in_pf, temp_dims)),
                        fission_power: None,
                    }),
                    nuclear_data: None,
                    gravcomp: None,
                }],
                joints: Vec::new(),
                gear_meshes: Vec::new(),
                interfaces: Vec::new(),
                sources: vec![
                    SourceDecl {
                        name: "channel_half_width".into(),
                        target: SourceTarget::Port {
                            entity: fin_id,
                            port: "channel-half-width".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(y_fl_pf, len_dims)),
                    },
                    SourceDecl {
                        name: "inlet_velocity".into(),
                        target: SourceTarget::Port {
                            entity: fin_id,
                            port: "inlet-velocity".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(v_in, vel_dims)),
                    },
                    SourceDecl {
                        name: "fin_alloy_k".into(),
                        target: SourceTarget::Port {
                            entity: fin_id,
                            port: "solid-conductivity".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(k_al, k_dims)),
                    },
                    SourceDecl {
                        name: "air_rho".into(),
                        target: SourceTarget::Port {
                            entity: fin_id,
                            port: "fluid-density".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(rho_a, rho_dims)),
                    },
                    SourceDecl {
                        name: "air_cp".into(),
                        target: SourceTarget::Port {
                            entity: fin_id,
                            port: "fluid-specific-heat".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(cp_a, cp_dims)),
                    },
                    SourceDecl {
                        name: "air_k".into(),
                        target: SourceTarget::Port {
                            entity: fin_id,
                            port: "fluid-conductivity".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(k_a, k_dims)),
                    },
                    SourceDecl {
                        name: "air_nu".into(),
                        target: SourceTarget::Port {
                            entity: fin_id,
                            port: "fluid-kinematic-viscosity".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(nu_a, nu_dims)),
                    },
                    SourceDecl {
                        name: "base_temp".into(),
                        target: SourceTarget::Port {
                            entity: fin_id,
                            port: "base-temp".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(t_b_pf, temp_dims)),
                    },
                    SourceDecl {
                        name: "inlet_temp".into(),
                        target: SourceTarget::Port {
                            entity: fin_id,
                            port: "inlet-temp".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(t_in_pf, temp_dims)),
                    },
                    SourceDecl {
                        name: "grid_nx".into(),
                        target: SourceTarget::Port {
                            entity: fin_id,
                            port: "nx".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::dimensionless(12.0)),
                    },
                    SourceDecl {
                        name: "grid_ny_fluid".into(),
                        target: SourceTarget::Port {
                            entity: fin_id,
                            port: "ny-fluid".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::dimensionless(4.0)),
                    },
                    SourceDecl {
                        name: "grid_ny_solid".into(),
                        target: SourceTarget::Port {
                            entity: fin_id,
                            port: "ny-solid".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::dimensionless(2.0)),
                    },
                    SourceDecl {
                        name: "grid_nz".into(),
                        target: SourceTarget::Port {
                            entity: fin_id,
                            port: "nz".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::dimensionless(8.0)),
                    },
                ],
                probes: Vec::new(),
                controllers: Vec::new(),
            },
            &scenario,
        )
        .expect("admit CHT draft")
    };

    // Supercritical Re = 2400 must refuse during declarative lowering.
    let bad_draft = build_cht_draft(2_400.0);
    assert!(
        reg.lower(&bad_draft, &cards).is_err(),
        "declarative CHT lowering must refuse Re > 2000"
    );

    // Valid laminar Re = 1200 lowers, steps to steady equilibrium, and matches cooling-cht <= 1e-10.
    let good_draft = build_cht_draft(1_200.0);
    let mut lowered = reg.lower(&good_draft, &cards).expect("lower CHT draft");
    lowered
        .receipt
        .verify_completeness()
        .expect("CHT lowering receipt must be complete");
    let cht_node = lowered.node_map["fin_channel.cht"];
    with_cx(1606, |cx| {
        // Large backward-Euler steps converge rapidly to steady-state temperature field.
        for _ in 0..8 {
            lowered.system.step(100.0, cx).expect("lowered CHT step");
        }
    });
    let st_end = lowered.system.state::<VoxelChtState>(cht_node).unwrap();
    assert!(
        lowered.system.ledger().energy_residual_j().abs() <= 1.0e-9,
        "lowered CHT energy residual {} J",
        lowered.system.ledger().energy_residual_j()
    );
    // Compare steady-limit temperature field from lowered System against standalone cooling-cht!
    with_cx(1607, |cx| {
        let (dom, fl, sol, fcfg, tset, ecfg) = build_pf_inputs(12, 4, 2, 8, 1_200.0);
        let ref_flow = simple_flow(&dom, &fl, &fcfg, cx.cancel_gate()).unwrap();
        let ref_en = solve_energy(
            &dom,
            &fl,
            &sol,
            &ref_flow.field,
            &tset,
            &ecfg,
            cx.cancel_gate(),
        )
        .unwrap();
        let max_t_diff = st_end
            .temperature_k
            .iter()
            .zip(&ref_en.temperature)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_t_diff <= 1.0e-8,
            "lowered CHT steady-limit field vs standalone cooling-cht max |dT| = {max_t_diff:.3e} K"
        );
    });
}

// ============================================================================
// 17. fs_lbm::core2::component::ChannelFsi2d (Gap #7: Turek-Hron 2-D FSI)
// ============================================================================

#[cfg(feature = "cht-slices")]
#[test]
fn turek_hron_fsi_poiseuille_and_two_way_coupling_oracle() {
    use fs_lbm::core2::component::{
        ChannelFsi2d, ChannelFsiSpec, CylinderObstacle2d, ElasticFlag2d,
    };
    use fs_matdb::NormalizedMaterialCardPack;
    use fs_ports::component::Component;
    use fs_ports::component::conformance::{
        Case, LadderSide, OrderGate, RefinementLadder, check_component, check_port_tangent,
    };
    use fs_qty::{Dims, QtyAny};
    use fs_scenario::assembly::draft::{
        DraftAssembly, DraftAssemblyInput, DraftEnvironment, DraftGeometrySource,
        DraftInitialState, DraftPartDecl, DraftPartKind, FidelityErrorBudget, FidelityPolicy,
        FidelityRung, PhysicsDomain, PrimitiveShape, SourceDecl, SourceTarget, StepPolicy,
        TimeHistory, TimePlan, TimeScheme,
    };
    use fs_scenario::assembly::{MaterialRef, ParameterKey, ReferenceState};
    use fs_scenario::entity::{EntityCatalog, EntityDeclaration};
    use fs_scenario::{FrameId, Scenario};
    use fs_system::elements::Motion;
    use fs_system::lowering::owners::try_register_owner_defaults;
    use fs_system::lowering::{CardStore, LoweringRegistry};
    use std::collections::BTreeSet;
    use std::path::Path;

    let name = canonical_component_name::<ChannelFsi2d>();
    assert_eq!(name, "fs_lbm::core2::component::ChannelFsi2d");

    // 1. Planted negative controls: bad tau, non-finite fluid, low-Mach overflow, wall contact.
    let bad_tau = ChannelFsi2d::new(ChannelFsiSpec {
        length_m: 0.12,
        height_m: 0.04,
        span_width_m: 1.0,
        ny_fluid: 8,
        fluid_density_kg_m3: 1_000.0,
        fluid_kinematic_viscosity_m2_s: 1.0e-3,
        tau: 0.501,
        cylinder: None,
        flag: None,
    });
    assert!(bad_tau.is_err(), "tau below MIN_LBM_TAU must refuse loudly");

    let bad_nu = ChannelFsi2d::new(ChannelFsiSpec {
        length_m: 0.12,
        height_m: 0.04,
        span_width_m: 1.0,
        ny_fluid: 8,
        fluid_density_kg_m3: 1_000.0,
        fluid_kinematic_viscosity_m2_s: f64::NAN,
        tau: 0.8,
        cylinder: None,
        flag: None,
    });
    assert!(bad_nu.is_err(), "NaN viscosity must refuse loudly");

    // 2. Full v1 Component + PortTangent conformance on a compact Turek-Hron cylinder + flag channel.
    let small_fsi = ChannelFsi2d::new(ChannelFsiSpec {
        length_m: 0.90,
        height_m: 0.41,
        span_width_m: 1.0,
        ny_fluid: 12,
        fluid_density_kg_m3: 1_000.0,
        fluid_kinematic_viscosity_m2_s: 1.0e-3,
        tau: 0.53,
        cylinder: Some(CylinderObstacle2d {
            center_x_m: 0.20,
            center_y_m: 0.20,
            radius_m: 0.05,
        }),
        flag: Some(ElasticFlag2d {
            root_x_m: 0.25,
            center_y_m: 0.20,
            length_m: 0.30,
            thickness_m: 0.02,
        }),
    })
    .expect("construct compact Turek-Hron ChannelFsi2d");

    // Supercritical Mach inlet velocity refuses loudly.
    assert!(
        small_fsi.poiseuille_state(5.0).is_err(),
        "supercritical Mach inlet velocity must refuse loudly"
    );

    let s0 = small_fsi
        .poiseuille_state(0.10)
        .expect("subcritical poiseuille state");
    let mut stale = small_fsi.rest_state();
    stale.flag_displacement_m = 0.01;
    let q_in_small = 0.10 * 0.41 * 1.0;
    let case = Case {
        state: &s0,
        stale: &stale,
        dt_s: 0.02,
        inputs: &[0.002, q_in_small, 293.15],
    };
    with_cx(1701, |cx| {
        check_component(&small_fsi, &case, cx).expect("ChannelFsi2d Component v1 conformance");
        check_port_tangent(&small_fsi, &case, 1.0e-4, 1.0e-4, cx)
            .expect("ChannelFsi2d PortTangent conformance");

        // Planted flag-wall contact refusal.
        let mut wall_hit = s0.clone();
        wall_hit.flag_displacement_m = 0.19;
        let mut out_state = small_fsi.rest_state();
        let mut outs = [0.0; 7];
        assert!(
            small_fsi
                .propose(
                    &wall_hit,
                    0.02,
                    &[0.0, q_in_small, 293.15],
                    &mut out_state,
                    &mut outs,
                    cx
                )
                .is_err(),
            "flag intersecting channel wall must refuse loudly"
        );
    });

    // 3. Analytical 2-D Poiseuille laminar channel oracle + 2nd-order spatial convergence
    //    (OrderGate { theoretical: 2.0 } + order-3 negative control) and viscous dissipation check.
    let h_ch = 0.04_f64;
    let l_ch = 0.12_f64;
    let rho_f = 1_000.0_f64;
    let nu_f = 1.0e-3_f64;
    let u_bar = 0.05_f64;
    let q_ch = u_bar * h_ch;
    let mut hs = Vec::new();
    let mut errs = Vec::new();
    let mut finest_visc_rel = 1.0_f64;
    for ny_fluid in [8_usize, 12, 16, 24] {
        let ch = ChannelFsi2d::new(ChannelFsiSpec {
            length_m: l_ch,
            height_m: h_ch,
            span_width_m: 1.0,
            ny_fluid,
            fluid_density_kg_m3: rho_f,
            fluid_kinematic_viscosity_m2_s: nu_f,
            tau: 0.8,
            cylinder: None,
            flag: None,
        })
        .expect("poiseuille channel");
        let mut st = ch.poiseuille_state(u_bar).expect("poiseuille init");
        let mut next = ch.rest_state();
        let mut outs = [0.0; 7];
        let step_dt = 0.15;
        with_cx(1702, |cx| {
            for _ in 0..4 {
                ch.propose(&st, step_dt, &[0.0, q_ch, 293.15], &mut next, &mut outs, cx)
                    .expect("poiseuille step");
                std::mem::swap(&mut st, &mut next);
            }
        });
        let (nx, _) = ch.grid_dims();
        let mid_u = ch.column_velocity_x_m_s(&st, nx / 2);
        let nf = ny_fluid as f64;
        let l2: f64 = (mid_u
            .iter()
            .enumerate()
            .map(|(k, &u)| {
                let eta = (k as f64 + 0.5) / nf;
                let u_exact = 6.0 * u_bar * eta * (1.0 - eta);
                (u - u_exact) * (u - u_exact)
            })
            .sum::<f64>()
            / nf)
            .sqrt();
        hs.push(ch.dx_m());
        errs.push(l2);

        if ny_fluid == 24 {
            let p_visc_exact = 12.0 * (rho_f * nu_f) * u_bar * u_bar * l_ch / h_ch;
            let p_visc_meas = -outs[2];
            finest_visc_rel = (p_visc_meas - p_visc_exact).abs() / p_visc_exact;
            assert!(
                finest_visc_rel < 0.05,
                "Poiseuille viscous dissipation mismatch: meas={p_visc_meas:.6} W vs exact={p_visc_exact:.6} W (rel={finest_visc_rel:.4})"
            );
        }
    }
    let ladder = RefinementLadder::new(hs, errs).expect("Poiseuille spatial ladder");
    let verdict = OrderGate { theoretical: 2.0 }
        .check(
            "channel-fsi-poiseuille-spatial",
            LadderSide::Primal,
            &ladder,
        )
        .expect("ChannelFsi2d Poiseuille must converge at 2nd order in space");
    log_verdict(&name, "channel-fsi-poiseuille-spatial", &verdict);
    eprintln!(
        "ORACLE_ROW ChannelFsi2d observed_order={:.6} finest_visc_rel={finest_visc_rel:.4}",
        verdict.fit.observed
    );
    assert!(
        OrderGate { theoretical: 3.0 }
            .check("channel-fsi-neg-order3", LadderSide::Primal, &ladder)
            .is_err(),
        "order-3 negative control must refuse 2nd-order D2Q9 Poiseuille"
    );

    // 4. Full declarative DraftAssembly lowering (`owners::fsi`) for Turek-Hron 2006 FSI-1:
    //    - Asymmetric off-center cylinder (y = 0.20 m vs H/2 = 0.205 m) deflects the elastic flag.
    //    - Centered symmetric ablation (y = 0.205 m) drops flag deflection by > 1000x (zero put-in lift).
    //    - Supercritical Mach inlet velocity refuses during lowering.
    let water_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/assemblies/packs/water-liquid-iapws-sr6-08.fsmcdpk");
    let water_pack = NormalizedMaterialCardPack::from_bytes(
        &std::fs::read(&water_path).expect("read IAPWS water pack"),
    )
    .expect("decode IAPWS water pack");
    let water_hash = water_pack.card().content_hash();

    let mut cards = CardStore::new();
    cards.insert_material(water_pack.card().clone());
    let mut reg = LoweringRegistry::with_kernel_defaults();
    try_register_owner_defaults(&mut reg).expect("register owner defaults including fsi");

    let build_fsi_draft = |cyl_y: f64, u_in: f64| {
        let mut catalog = EntityCatalog::new();
        let root = catalog
            .declare(EntityDeclaration::assembly("turek_hron_draft"))
            .unwrap();
        let ch_id = catalog
            .declare(EntityDeclaration::part(root, "channel_fsi"))
            .unwrap();
        let len_dims = Dims([1, 0, 0, 0, 0, 0]);
        let temp_dims = Dims([0, 0, 0, 1, 0, 0]);
        let vel_dims = Dims([1, 0, -1, 0, 0, 0]);
        let ang_vel_dims = Dims([0, 0, -1, 0, 0, 0]);
        let press_dims = Dims([-1, 1, -2, 0, 0, 0]);
        let rho_dims = Dims([-3, 1, 0, 0, 0, 0]);
        let nu_dims = Dims([2, 0, -1, 0, 0, 0]);

        let mut env = DraftEnvironment::earth_lab_air();
        env.base.ambient_temperature = QtyAny::new(293.15, temp_dims);
        let scenario = Scenario::new("turek_hron_draft", 0xF511, env.base.clone());
        DraftAssembly::admit(
            DraftAssemblyInput {
                name: "turek_hron_draft".into(),
                root,
                catalog,
                reference_state: Some(ReferenceState::Assembled),
                environment: env,
                time_plan: TimePlan {
                    horizon: QtyAny::new(0.20, Dims([0, 0, 1, 0, 0, 0])),
                    step_policy: StepPolicy::Fixed {
                        dt: QtyAny::new(0.01, Dims([0, 0, 1, 0, 0, 0])),
                    },
                    default_sample_rate: QtyAny::new(100.0, Dims([0, 0, -1, 0, 0, 0])),
                    scheme: TimeScheme::Explicit,
                },
                parts: vec![DraftPartDecl {
                    entity: ch_id,
                    name: "channel_fsi".into(),
                    kind: DraftPartKind::Cavity,
                    geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                        lx: QtyAny::new(1.23, len_dims),
                        ly: QtyAny::new(0.41, len_dims),
                        lz: QtyAny::new(1.0, len_dims),
                    }),
                    materials: vec![MaterialRef {
                        card: water_hash,
                        query_point: vec![
                            (
                                ParameterKey::new("temperature", temp_dims),
                                QtyAny::new(283.15, temp_dims),
                            ),
                            (
                                ParameterKey::new("pressure", press_dims),
                                QtyAny::new(100_000.0, press_dims),
                            ),
                            (
                                ParameterKey::new("phase-liquid", Dims::NONE),
                                QtyAny::dimensionless(1.0),
                            ),
                        ],
                        frame: FrameId(0),
                        layer: None,
                        unknown: vec![],
                    }],
                    physics: BTreeSet::from([PhysicsDomain::Fluid, PhysicsDomain::Mechanics]),
                    fidelity: FidelityPolicy {
                        rungs: vec![FidelityRung::LatticeBoltzmann {
                            dx: QtyAny::new(0.0205, len_dims),
                        }],
                        error_budget: FidelityErrorBudget {
                            relative_tol: 1.0e-5,
                            absolute_tol: QtyAny::dimensionless(1.0e-12),
                            max_work_units: Some(128),
                        },
                    },
                    uncertainty: vec![],
                    initial: Some(DraftInitialState {
                        position: [QtyAny::new(0.0, len_dims); 3],
                        orientation: [1.0, 0.0, 0.0, 0.0],
                        linear_velocity: [QtyAny::new(0.0, vel_dims); 3],
                        angular_velocity: [QtyAny::new(0.0, ang_vel_dims); 3],
                        temperature: Some(QtyAny::new(293.15, temp_dims)),
                        fission_power: None,
                    }),
                    nuclear_data: None,
                    gravcomp: None,
                }],
                joints: Vec::new(),
                gear_meshes: Vec::new(),
                interfaces: Vec::new(),
                sources: vec![
                    SourceDecl {
                        name: "inlet_vel".into(),
                        target: SourceTarget::Port {
                            entity: ch_id,
                            port: "inlet-velocity".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(u_in, vel_dims)),
                    },
                    SourceDecl {
                        name: "fluid_nu".into(),
                        target: SourceTarget::Port {
                            entity: ch_id,
                            port: "fluid-kinematic-viscosity".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(1.0e-3, nu_dims)),
                    },
                    SourceDecl {
                        name: "lbm_tau".into(),
                        target: SourceTarget::Port {
                            entity: ch_id,
                            port: "tau".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::dimensionless(0.53)),
                    },
                    SourceDecl {
                        name: "cyl_x".into(),
                        target: SourceTarget::Port {
                            entity: ch_id,
                            port: "cylinder-x".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(0.20, len_dims)),
                    },
                    SourceDecl {
                        name: "cyl_y".into(),
                        target: SourceTarget::Port {
                            entity: ch_id,
                            port: "cylinder-y".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(cyl_y, len_dims)),
                    },
                    SourceDecl {
                        name: "cyl_r".into(),
                        target: SourceTarget::Port {
                            entity: ch_id,
                            port: "cylinder-radius".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(0.05, len_dims)),
                    },
                    SourceDecl {
                        name: "flag_rx".into(),
                        target: SourceTarget::Port {
                            entity: ch_id,
                            port: "flag-root-x".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(0.25, len_dims)),
                    },
                    SourceDecl {
                        name: "flag_cy".into(),
                        target: SourceTarget::Port {
                            entity: ch_id,
                            port: "flag-center-y".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(cyl_y, len_dims)),
                    },
                    SourceDecl {
                        name: "flag_l".into(),
                        target: SourceTarget::Port {
                            entity: ch_id,
                            port: "flag-length".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(0.35, len_dims)),
                    },
                    SourceDecl {
                        name: "flag_h".into(),
                        target: SourceTarget::Port {
                            entity: ch_id,
                            port: "flag-thickness".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(0.02, len_dims)),
                    },
                    SourceDecl {
                        name: "flag_rho".into(),
                        target: SourceTarget::Port {
                            entity: ch_id,
                            port: "flag-density".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(1_000.0, rho_dims)),
                    },
                    SourceDecl {
                        name: "flag_e".into(),
                        target: SourceTarget::Port {
                            entity: ch_id,
                            port: "flag-young-modulus".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(1_400_000.0, press_dims)),
                    },
                    SourceDecl {
                        name: "flag_zeta".into(),
                        target: SourceTarget::Port {
                            entity: ch_id,
                            port: "flag-damping-ratio".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::dimensionless(0.05)),
                    },
                ],
                probes: Vec::new(),
                controllers: Vec::new(),
            },
            &scenario,
        )
        .expect("admit Turek-Hron FSI draft")
    };

    // Supercritical Mach velocity must refuse during declarative lowering.
    let bad_mach_draft = build_fsi_draft(0.20, 5.0);
    assert!(
        reg.lower(&bad_mach_draft, &cards).is_err(),
        "declarative FSI lowering must refuse supercritical Mach inlet speed"
    );

    // Off-center Turek-Hron FSI-1 (cy = 0.20 m vs H/2 = 0.205 m) deflects the elastic flag.
    let asym_draft = build_fsi_draft(0.20, 0.20);
    let mut asym_lowered = reg
        .lower(&asym_draft, &cards)
        .expect("lower asymmetric FSI");
    asym_lowered
        .receipt
        .verify_completeness()
        .expect("FSI lowering receipt must be complete");
    let mass_node = asym_lowered.node_map["channel_fsi.flag_mass"];
    let mut peak_asym_y = 0.0_f64;
    with_cx(1703, |cx| {
        for _ in 0..20 {
            asym_lowered
                .system
                .step(0.01, cx)
                .expect("two-way coupled FSI step");
            let m = asym_lowered.system.state::<Motion>(mass_node).unwrap();
            peak_asym_y = peak_asym_y.max(m.position_m.abs());
        }
    });
    assert!(
        peak_asym_y > 1.0e-6,
        "off-center Turek-Hron cylinder + flag must produce emergent non-zero deflection, got {peak_asym_y:.3e} m"
    );
    assert!(
        asym_lowered.system.ledger().energy_residual_j().abs() <= 1.0e-10,
        "lowered FSI energy residual {} J",
        asym_lowered.system.ledger().energy_residual_j()
    );
    assert!(
        asym_lowered.system.ledger().entropy_generated_j_per_k() > 0.0,
        "viscous laminar FSI flow must generate strictly positive entropy"
    );

    // Symmetry ablation: centered cylinder + flag (cy = H/2 = 0.205 m) has zero vertical asymmetry.
    let sym_draft = build_fsi_draft(0.205, 0.20);
    let mut sym_lowered = reg.lower(&sym_draft, &cards).expect("lower symmetric FSI");
    let sym_mass = sym_lowered.node_map["channel_fsi.flag_mass"];
    let mut peak_sym_y = 0.0_f64;
    with_cx(1704, |cx| {
        for _ in 0..20 {
            sym_lowered
                .system
                .step(0.01, cx)
                .expect("symmetric FSI step");
            let m = sym_lowered.system.state::<Motion>(sym_mass).unwrap();
            peak_sym_y = peak_sym_y.max(m.position_m.abs());
        }
    });
    assert!(
        peak_sym_y < 1.0e-3 * peak_asym_y && peak_sym_y < 1.0e-10,
        "centered symmetric cylinder must suppress transverse lift by >1000x: sym={peak_sym_y:.3e} m vs asym={peak_asym_y:.3e} m"
    );
    eprintln!(
        "TUREK_HRON_FSI peak_asym_y={peak_asym_y:.6e} m peak_sym_y={peak_sym_y:.3e} m energy_res={:.3e} J entropy={:.3e} J/K",
        asym_lowered.system.ledger().energy_residual_j(),
        asym_lowered.system.ledger().entropy_generated_j_per_k(),
    );
}

// ============================================================================
// 26. fs_em::induction_component::InductionCoilComponent (2-D planar eddy
//     skin-depth + implicit-midpoint temporal order 2 + declarative lowering)
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn induction_coil_skin_depth_cutout_and_lowering() {
    use std::collections::BTreeSet;

    use fs_em::induction_component::{
        CookwareBaseSpec, InductionCoilComponent, InductionCoilConfig, InductionCoilState,
        MU_0_H_PER_M, finite_slab_surface_impedance_ohm, skin_depth_m,
    };
    use fs_qty::{Dims, QtyAny};
    use fs_scenario::assembly::draft::{
        DraftAssembly, DraftAssemblyInput, DraftEnvironment, DraftGeometrySource,
        DraftInitialState, DraftPartDecl, DraftPartKind, FidelityErrorBudget, FidelityPolicy,
        FidelityRung, PhysicsDomain, PrimitiveShape, SourceDecl, SourceTarget, StepPolicy,
        TimeHistory, TimePlan, TimeScheme,
    };
    use fs_scenario::assembly::{MaterialRef, ParameterKey, ReferenceState};
    use fs_scenario::{EntityCatalog, EntityDeclaration, FrameId, Scenario};
    use fs_system::lowering::CardStore;

    let name = canonical_component_name::<InductionCoilComponent>();
    assert_eq!(name, "fs_em::induction_component::InductionCoilComponent");

    // 1. Closed-form skin-depth and thick-slab surface impedance oracle.
    let freq_hz = 25_000.0;
    let mu_r = 120.0;
    let sigma = 1.1e6;
    let omega = 2.0 * PI * freq_hz;
    let expected_delta = (2.0 / (omega * MU_0_H_PER_M * mu_r * sigma)).sqrt();
    let expected_rs = 1.0 / (sigma * expected_delta);
    assert!((skin_depth_m(freq_hz, mu_r, sigma).unwrap() / expected_delta - 1.0).abs() < 1.0e-12);
    let z_thick =
        finite_slab_surface_impedance_ohm(freq_hz, mu_r, sigma, 12.0 * expected_delta).unwrap();
    assert!((z_thick.re / expected_rs - 1.0).abs() < 1.0e-4);
    assert!((z_thick.im / expected_rs - 1.0).abs() < 1.0e-4);

    // 2. Closed-form implicit-midpoint temporal convergence order (order 2.0)
    //    for coil winding thermal relaxation C dT/dt = -G (T - T_amb).
    let cfg = InductionCoilConfig::commercial_3500w(CookwareBaseSpec::tri_ply_stainless(0.24), 1);
    let c_coil = cfg.coil_heat_capacity_j_per_k;
    let g_amb = cfg.coil_ambient_conductance_w_per_k;
    let comp = InductionCoilComponent::with_mesh_rings(cfg, 4).expect("4-ring induction coil");
    let t0_coil = 360.0;
    let t_amb = 298.15;
    let init = InductionCoilState::new(t0_coil);
    let horizon = 30.0;
    let report = with_cx(2601, |cx| {
        check_temporal_order(
            &comp,
            "induction-coil-midpoint-cooling",
            &init,
            horizon,
            &[8, 16, 32, 64],
            2.0,
            |_, _, inputs| {
                inputs[0] = 240.0;
                inputs[1] = 0.0;
                inputs[2] = 25_000.0;
                inputs[3] = 0.004;
                inputs[4] = 300.0;
                inputs[5] = t_amb;
            },
            |st, t| {
                let exact = t_amb + (t0_coil - t_amb) * (-(g_amb / c_coil) * t).exp();
                (st.coil_temp_k - exact).abs()
            },
            cx,
        )
    })
    .expect("induction coil implicit midpoint must converge at 2nd order");
    log_verdict(&name, "induction-coil-midpoint-cooling", &report.verdict);

    let neg = with_cx(2602, |cx| {
        check_temporal_order(
            &comp,
            "induction-coil-midpoint-neg-order3",
            &init,
            horizon,
            &[8, 16, 32, 64],
            3.0,
            |_, _, inputs| {
                inputs[0] = 240.0;
                inputs[1] = 0.0;
                inputs[2] = 25_000.0;
                inputs[3] = 0.004;
                inputs[4] = 300.0;
                inputs[5] = t_amb;
            },
            |st, t| {
                let exact = t_amb + (t0_coil - t_amb) * (-(g_amb / c_coil) * t).exp();
                (st.coil_temp_k - exact).abs()
            },
            cx,
        )
    });
    assert!(
        neg.is_err(),
        "3rd-order gate must refuse 2nd-order midpoint"
    );

    // 3. Declarative lowering on (Solid, {Thermal, Electromagnetics}, OneDField):
    //    3-rung radial eddy-mesh refinement + First/Second Law ledger + pure-Al cutout.
    let water_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/assemblies/packs/water-liquid-iapws-sr6-08.fsmcdpk");
    let water_pack = NormalizedMaterialCardPack::from_bytes(
        &std::fs::read(&water_path).expect("read IAPWS water pack"),
    )
    .expect("decode IAPWS water pack");
    let water_hash = water_pack.card().content_hash();
    let mut cards = CardStore::new();
    cards.insert_material(water_pack.card().clone());

    let mut reg = LoweringRegistry::with_kernel_defaults();
    try_register_owner_defaults(&mut reg).expect("register owner defaults");

    let len_dims = Dims([1, 0, 0, 0, 0, 0]);
    let temp_dims = Dims([0, 0, 0, 1, 0, 0]);
    let press_dims = Dims([-1, 1, -2, 0, 0, 0]);
    let vel_dims = Dims([1, 0, -1, 0, 0, 0]);
    let ang_vel_dims = Dims([0, 0, -1, 0, 0, 0]);
    let power_dims = Dims([2, 1, -3, 0, 0, 0]);
    let volt_dims = Dims([2, 1, -3, 0, -1, 0]);
    let freq_dims = Dims([0, 0, -1, 0, 0, 0]);
    let cap_dims = Dims([2, 1, -2, -1, 0, 0]);

    let build_draft = |cells: u32, pan_preset: f64| -> DraftAssembly {
        let mut catalog = EntityCatalog::new();
        let root = catalog
            .declare(EntityDeclaration::assembly("induction_lowering_oracle"))
            .expect("declare root");
        let pot_id = catalog
            .declare(EntityDeclaration::part(root, "pot"))
            .expect("declare pot");
        let env = DraftEnvironment::earth_lab_air();
        let scenario = Scenario::new("induction_lowering_oracle", 2603, env.base.clone());
        DraftAssembly::admit(
            DraftAssemblyInput {
                name: format!("induction_r{cells}_p{}", pan_preset as u32),
                root,
                catalog,
                reference_state: Some(ReferenceState::Assembled),
                environment: env,
                time_plan: TimePlan {
                    horizon: QtyAny::new(10.0, Dims([0, 0, 1, 0, 0, 0])),
                    step_policy: StepPolicy::Fixed {
                        dt: QtyAny::new(1.0, Dims([0, 0, 1, 0, 0, 0])),
                    },
                    default_sample_rate: QtyAny::new(1.0, Dims([0, 0, -1, 0, 0, 0])),
                    scheme: TimeScheme::Explicit,
                },
                parts: vec![DraftPartDecl {
                    entity: pot_id,
                    name: "pot".into(),
                    kind: DraftPartKind::Solid,
                    geometry: DraftGeometrySource::Primitive(PrimitiveShape::Cylinder {
                        radius: QtyAny::new(0.16, len_dims),
                        height: QtyAny::new(0.1128, len_dims),
                    }),
                    materials: vec![MaterialRef {
                        card: water_hash,
                        query_point: vec![
                            (
                                ParameterKey::new("temperature", temp_dims),
                                QtyAny::new(293.15, temp_dims),
                            ),
                            (
                                ParameterKey::new("pressure", press_dims),
                                QtyAny::new(100_000.0, press_dims),
                            ),
                            (
                                ParameterKey::new("phase-liquid", Dims::NONE),
                                QtyAny::dimensionless(1.0),
                            ),
                        ],
                        frame: FrameId(0),
                        layer: None,
                        unknown: vec![],
                    }],
                    physics: BTreeSet::from([
                        PhysicsDomain::Thermal,
                        PhysicsDomain::Electromagnetics,
                    ]),
                    fidelity: FidelityPolicy {
                        rungs: vec![FidelityRung::OneDField { cells }],
                        error_budget: FidelityErrorBudget {
                            relative_tol: 1.0e-5,
                            absolute_tol: QtyAny::dimensionless(1.0e-12),
                            max_work_units: Some(128),
                        },
                    },
                    uncertainty: vec![],
                    initial: Some(DraftInitialState {
                        position: [QtyAny::new(0.0, len_dims); 3],
                        orientation: [1.0, 0.0, 0.0, 0.0],
                        linear_velocity: [QtyAny::new(0.0, vel_dims); 3],
                        angular_velocity: [QtyAny::new(0.0, ang_vel_dims); 3],
                        temperature: Some(QtyAny::new(294.26, temp_dims)),
                        fission_power: None,
                    }),
                    nuclear_data: None,
                    gravcomp: None,
                }],
                joints: Vec::new(),
                gear_meshes: Vec::new(),
                interfaces: Vec::new(),
                sources: vec![
                    SourceDecl {
                        name: "hob_power".into(),
                        target: SourceTarget::Port {
                            entity: pot_id,
                            port: "power-command".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(2_600.0, power_dims)),
                    },
                    SourceDecl {
                        name: "hob_voltage".into(),
                        target: SourceTarget::Port {
                            entity: pot_id,
                            port: "supply-voltage".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(240.0, volt_dims)),
                    },
                    SourceDecl {
                        name: "hob_freq".into(),
                        target: SourceTarget::Port {
                            entity: pot_id,
                            port: "frequency-hz".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(25_000.0, freq_dims)),
                    },
                    SourceDecl {
                        name: "pan_gap".into(),
                        target: SourceTarget::Port {
                            entity: pot_id,
                            port: "pan-gap".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(0.004, len_dims)),
                    },
                    SourceDecl {
                        name: "pan_preset".into(),
                        target: SourceTarget::Port {
                            entity: pot_id,
                            port: "pan-preset".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::dimensionless(pan_preset)),
                    },
                    SourceDecl {
                        name: "vessel_cap".into(),
                        target: SourceTarget::Port {
                            entity: pot_id,
                            port: "vessel-heat-capacity".into(),
                        },
                        history: TimeHistory::Constant(QtyAny::new(900.0, cap_dims)),
                    },
                ],
                probes: Vec::new(),
                controllers: Vec::new(),
            },
            &scenario,
        )
        .expect("admit induction draft")
    };

    // 3-rung radial FEM refinement ladder: cells = 4, 8, 16 on tri-ply stainless cookware.
    let mut final_temps = Vec::new();
    for cells in [4_u32, 8, 16] {
        let draft = build_draft(cells, 1.0);
        let mut lowered = reg.lower(&draft, &cards).expect("lower induction cooktop");
        lowered
            .receipt
            .verify_completeness()
            .expect("induction receipt complete");
        let therm_node = lowered.node_map["pot.thermal"];
        with_cx(2610 + u64::from(cells), |cx| {
            for _ in 0..10 {
                lowered
                    .system
                    .step(1.0, cx)
                    .expect("induction coupled step");
            }
        });
        let t_final = *lowered.system.state::<f64>(therm_node).unwrap();
        assert!(
            t_final > 294.75 && t_final < 295.05,
            "tri-ply 2.6 kW heating for 10 s must raise ~9 kg water by ~0.55-0.62 K, got T={t_final:.4} K"
        );
        assert!(
            lowered.system.ledger().energy_residual_j().abs() <= 1.0e-9,
            "induction ledger energy residual {} J",
            lowered.system.ledger().energy_residual_j()
        );
        assert!(
            lowered.system.ledger().entropy_generated_j_per_k() > 0.0,
            "induction heating must generate strictly positive entropy"
        );
        final_temps.push(t_final);
    }
    let coarse_diff = (final_temps[1] - final_temps[0]).abs();
    let fine_diff = (final_temps[2] - final_temps[1]).abs();
    assert!(
        fine_diff <= coarse_diff + 1.0e-5,
        "radial eddy mesh refinement must stabilize temperature: temps={final_temps:?}"
    );

    // Pure non-magnetic aluminum (pan-preset = 3): safety cutout drops pan heating to 0 W.
    let al_draft = build_draft(8, 3.0);
    let mut al_lowered = reg.lower(&al_draft, &cards).expect("lower pure-Al cooktop");
    let al_node = al_lowered.node_map["pot.thermal"];
    with_cx(2620, |cx| {
        for _ in 0..10 {
            al_lowered
                .system
                .step(1.0, cx)
                .expect("pure-Al cutout step");
        }
    });
    let t_al = *al_lowered.system.state::<f64>(al_node).unwrap();
    assert!(
        (t_al - 294.26).abs() < 1.0e-9,
        "pure aluminum must trip CutoutLowImpedance with 0 W pan heat, got T={t_al:.6} K"
    );

    // Invalid cells > 32 must refuse at lowering.
    let bad_draft = build_draft(33, 1.0);
    assert!(
        reg.lower(&bad_draft, &cards).is_err(),
        "cells > 32 must refuse induction lowering"
    );
}

#[cfg(feature = "conduction-slices")]
#[test]
fn conduction_3d_box_positioned_thermocouple_reads_interior_center_not_mean() {
    use std::collections::BTreeSet;

    use fs_qty::{Dims, QtyAny};
    use fs_scenario::assembly::draft::{
        DraftAssembly, DraftAssemblyInput, DraftEnvironment, DraftGeometrySource,
        DraftInitialState, DraftPartDecl, DraftPartKind, FidelityErrorBudget, FidelityPolicy,
        FidelityRung, PhysicsDomain, PrimitiveShape, ProbeDecl, ProbeKind, SourceDecl,
        SourceTarget, StepPolicy, TimeHistory, TimePlan, TimeScheme,
    };
    use fs_scenario::assembly::{MaterialRef, ParameterKey, ReferenceState};
    use fs_scenario::{EntityCatalog, EntityDeclaration, FrameId, Scenario};
    use fs_system::lowering::{CardStore, Observed};

    let water_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/assemblies/packs/water-liquid-iapws-sr6-08.fsmcdpk");
    let water_pack = NormalizedMaterialCardPack::from_bytes(
        &std::fs::read(&water_path).expect("read IAPWS water pack"),
    )
    .expect("decode IAPWS water pack");
    let water_hash = water_pack.card().content_hash();
    let mut cards = CardStore::new();
    cards.insert_material(water_pack.card().clone());

    let mut reg = LoweringRegistry::with_kernel_defaults();
    try_register_owner_defaults(&mut reg).expect("register owner defaults");

    let len_dims = Dims([1, 0, 0, 0, 0, 0]);
    let temp_dims = Dims([0, 0, 0, 1, 0, 0]);
    let press_dims = Dims([-1, 1, -2, 0, 0, 0]);
    let vel_dims = Dims([1, 0, -1, 0, 0, 0]);
    let ang_vel_dims = Dims([0, 0, -1, 0, 0, 0]);
    let power_dims = Dims([2, 1, -3, 0, 0, 0]);

    let build_box = |pos: [f64; 3]| -> DraftAssembly {
        let mut catalog = EntityCatalog::new();
        let root = catalog
            .declare(EntityDeclaration::assembly("positioned_tc_3d"))
            .expect("declare root");
        let pan_id = catalog
            .declare(EntityDeclaration::part(root, "pan"))
            .expect("declare pan");
        let env = DraftEnvironment::earth_lab_air();
        let scenario = Scenario::new("positioned_tc_3d", 2630, env.base.clone());
        DraftAssembly::admit(
            DraftAssemblyInput {
                name: "positioned_tc_3d".into(),
                root,
                catalog,
                reference_state: Some(ReferenceState::Assembled),
                environment: env,
                time_plan: TimePlan {
                    horizon: QtyAny::new(600.0, Dims([0, 0, 1, 0, 0, 0])),
                    step_policy: StepPolicy::Fixed {
                        dt: QtyAny::new(60.0, Dims([0, 0, 1, 0, 0, 0])),
                    },
                    default_sample_rate: QtyAny::new(1.0 / 60.0, Dims([0, 0, -1, 0, 0, 0])),
                    scheme: TimeScheme::BackwardEuler,
                },
                parts: vec![DraftPartDecl {
                    entity: pan_id,
                    name: "pan".into(),
                    kind: DraftPartKind::Solid,
                    geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                        lx: QtyAny::new(0.30, len_dims),
                        ly: QtyAny::new(0.50, len_dims),
                        lz: QtyAny::new(0.08, len_dims),
                    }),
                    materials: vec![MaterialRef {
                        card: water_hash,
                        query_point: vec![
                            (
                                ParameterKey::new("temperature", temp_dims),
                                QtyAny::new(300.0, temp_dims),
                            ),
                            (
                                ParameterKey::new("pressure", press_dims),
                                QtyAny::new(100_000.0, press_dims),
                            ),
                            (
                                ParameterKey::new("phase-liquid", Dims::NONE),
                                QtyAny::dimensionless(1.0),
                            ),
                        ],
                        frame: FrameId(0),
                        layer: None,
                        unknown: vec![],
                    }],
                    physics: BTreeSet::from([PhysicsDomain::Thermal]),
                    fidelity: FidelityPolicy {
                        rungs: vec![FidelityRung::FiniteElement {
                            order: 1,
                            h_target: QtyAny::new(0.04, len_dims),
                        }],
                        error_budget: FidelityErrorBudget {
                            relative_tol: 1.0e-5,
                            absolute_tol: QtyAny::dimensionless(1.0e-12),
                            max_work_units: Some(128),
                        },
                    },
                    uncertainty: vec![],
                    initial: Some(DraftInitialState {
                        position: [QtyAny::new(0.0, len_dims); 3],
                        orientation: [1.0, 0.0, 0.0, 0.0],
                        linear_velocity: [QtyAny::new(0.0, vel_dims); 3],
                        angular_velocity: [QtyAny::new(0.0, ang_vel_dims); 3],
                        temperature: Some(QtyAny::new(300.0, temp_dims)),
                        fission_power: None,
                    }),
                    nuclear_data: None,
                    gravcomp: None,
                }],
                joints: Vec::new(),
                gear_meshes: Vec::new(),
                interfaces: Vec::new(),
                sources: vec![SourceDecl {
                    name: "top_heating".into(),
                    target: SourceTarget::Port {
                        entity: pan_id,
                        port: "z_max".into(),
                    },
                    history: TimeHistory::Constant(QtyAny::new(400.0, power_dims)),
                }],
                probes: vec![ProbeDecl {
                    name: "core_tc".into(),
                    frame: FrameId(0),
                    sample_rate: QtyAny::new(0.1, Dims([0, 0, -1, 0, 0, 0])),
                    kind: ProbeKind::Thermocouple {
                        location: pan_id,
                        position: [
                            QtyAny::new(pos[0], len_dims),
                            QtyAny::new(pos[1], len_dims),
                            QtyAny::new(pos[2], len_dims),
                        ],
                        time_constant: None,
                    },
                }],
                controllers: Vec::new(),
            },
            &scenario,
        )
        .expect("admit 3D box")
    };

    // Out-of-box thermocouple position must refuse at lowering time.
    assert!(
        reg.lower(&build_box([0.50, 0.25, 0.04]), &cards).is_err(),
        "out-of-box thermocouple position must refuse"
    );

    // Valid interior center registers a dedicated `probe_observers["core_tc"]`,
    // reads 300.0 K at t = 0, and stays strictly cooler than the part volume mean
    // after 600 s of top-face heating (+400 W on z_max).
    let draft = build_box([0.15, 0.25, 0.04]);
    let pan_entity = draft.input().parts[0].entity;
    let mut lowered = reg
        .lower(&draft, &cards)
        .expect("lower positioned 3D thermocouple");
    let read_core_t0 =
        lowered
            .probe_observers
            .get("core_tc")
            .expect("positioned thermocouple must register probe observer")(&lowered.system);
    match read_core_t0 {
        Some(Observed::Cell(t)) => assert!((t - 300.0).abs() < 1.0e-12, "got {t}"),
        other => panic!("expected Observed::Cell(300.0), got {other:?}"),
    }
    with_cx(2631, |cx| {
        for _ in 0..10 {
            lowered
                .system
                .step(60.0, cx)
                .expect("3D conduction heating step");
        }
    });
    let t_core = match lowered.probe_observers["core_tc"](&lowered.system) {
        Some(Observed::Cell(t)) => t,
        other => panic!("expected Observed::Cell from core_tc, got {other:?}"),
    };
    let t_mean = match lowered.observers[&pan_entity](&lowered.system) {
        Some(Observed::Cell(t)) => t,
        other => panic!("expected Observed::Cell from volume mean, got {other:?}"),
    };
    assert!(
        t_mean > 302.0 && t_core > 300.0 && t_core < t_mean - 0.5,
        "interior center thermocouple must lag strictly cooler than volume mean during top heating: core={t_core:.4} K, mean={t_mean:.4} K"
    );
    assert!(
        lowered.system.ledger().energy_residual_j().abs() <= 1.0e-6,
        "3D conduction energy residual {} J",
        lowered.system.ledger().energy_residual_j()
    );
}
