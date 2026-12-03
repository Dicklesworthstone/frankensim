//! Closed-form temporal convergence order tests for `fs_thermal::component::ThermalTimeline`
//! (explicit Forward Euler, implicit Backward Euler, and implicit SDIRK2) gated through
//! `fs_ports::component::conformance::check_temporal_order` (`fs_mms::OrderGate`) with
//! canonical JSONL ladder output (bead `frankensim-rc-1109-root-3gc12.14.1`).

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::det;
use fs_ports::component::conformance::{Failure, check_temporal_order};
use fs_thermal::component::{ImplicitScheme, ThermalTimeline, TimelineState};
use fs_thermal::enthalpy::conduction::implicit::{
    ImplicitConductionControls, ImplicitConductionGraph, ImplicitConductionLaw,
    ImplicitConductionLinearControls, ImplicitConductionState,
};
use fs_thermal::enthalpy::conduction::{ConductionObserver, ConductiveLink, ConductivityLaw};
use fs_thermal::enthalpy::{
    Boundary, CellGeometry, CellId, DepositedCell, DepositionBudget, DepositionError,
    DepositionSimulation, Event, MaterialId, StepConfig, ThermalLaw, ThermalLink, TimedEvent,
};

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed: 14103,
            kernel_id: 14103,
            tile: 0,
            iteration: 0,
        };
        f(&Cx::new(
            &gate,
            arena,
            key,
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

/// Linear constant-heat-capacity, constant-conductivity law:
/// `T(h) = 300 + h / cp`, `k(h) = k_w_m_k`.
struct LinearThermalLaw {
    cp_j_kg_k: f64,
    k_w_m_k: f64,
}

impl ThermalLaw for LinearThermalLaw {
    fn temperature_k(&self, h: f64) -> Result<f64, DepositionError> {
        let t = 300.0 + h / self.cp_j_kg_k;
        if !(100.0..=2_000.0).contains(&t) {
            return Err(DepositionError::MaterialDomain);
        }
        Ok(t)
    }

    fn maximum_temperature_slope(&self) -> f64 {
        1.0 / self.cp_j_kg_k
    }

    fn specific_entropy_change_j_kg_k(
        &self,
        a: f64,
        b: f64,
    ) -> Result<Option<f64>, DepositionError> {
        self.temperature_k(a)?;
        self.temperature_k(b)?;
        Ok(Some(
            self.cp_j_kg_k * ((b - a) / (300.0 * self.cp_j_kg_k + a)).ln_1p(),
        ))
    }
}

impl ConductivityLaw for LinearThermalLaw {
    fn conductivity_w_m_k(&self, h: f64) -> Result<f64, DepositionError> {
        self.temperature_k(h)?;
        Ok(self.k_w_m_k)
    }
}

impl ImplicitConductionLaw for LinearThermalLaw {
    fn caloric_law(&self) -> &dyn ThermalLaw {
        self
    }

    fn conductivity_law(&self) -> &dyn ConductivityLaw {
        self
    }

    fn enthalpy_bounds_j_kg(&self) -> [f64; 2] {
        [-100.0 * self.cp_j_kg_k, 1_500.0 * self.cp_j_kg_k]
    }

    fn state_at_specific_enthalpy(
        &self,
        h: f64,
    ) -> Result<ImplicitConductionState, DepositionError> {
        Ok(ImplicitConductionState {
            temperature_k: self.temperature_k(h)?,
            temperature_slope_kg_k_j: 1.0 / self.cp_j_kg_k,
            conductivity_w_m_k: self.k_w_m_k,
            conductivity_slope_kg_w_m_k_j: 0.0,
        })
    }
}

const C1: f64 = 2.0; // J/K (mass = 1 kg, cp = 2 J/(kg K))
const C2: f64 = 4.0; // J/K (mass = 1 kg, cp = 4 J/(kg K))
const G_LINK: f64 = 1.0; // W/K (k = 1 W/(m K), A = 1 m^2, L = 0.5 + 0.5 = 1 m)
const LAMBDA: f64 = G_LINK * (1.0 / C1 + 1.0 / C2); // 0.75 s^-1

static LAW_A: LinearThermalLaw = LinearThermalLaw {
    cp_j_kg_k: C1,
    k_w_m_k: 1.0,
};
static LAW_B: LinearThermalLaw = LinearThermalLaw {
    cp_j_kg_k: C2,
    k_w_m_k: 1.0,
};

fn build_two_cell_simulation(t1_0: f64, t2_0: f64) -> DepositionSimulation<'static> {
    let h1 = C1 * (t1_0 - 300.0);
    let h2 = C2 * (t2_0 - 300.0);
    let make_cell = |id: u64, mat: u64, h: f64| DepositedCell {
        id: CellId(id),
        segment_id: id,
        body_id: id,
        material_id: MaterialId(mat),
        mass_kg: 1.0,
        specific_h_j_kg: h,
        geometry: CellGeometry {
            start_m: [id as f64, 0.0, 0.0],
            end_m: [id as f64 + 1.0, 0.0, 0.0],
            volume_m3: 1.0,
            surface_area_m2: 1.0,
        },
        boundary: Boundary {
            ambient_k: 300.0,
            htc_w_m2_k: 0.0,
            source_w: 0.0,
            reservoir: None,
        },
    };
    let events = vec![
        TimedEvent {
            time_s: 0.0,
            event: Event::Birth(make_cell(1, 1, h1)),
        },
        TimedEvent {
            time_s: 0.0,
            event: Event::Birth(make_cell(2, 2, h2)),
        },
        TimedEvent {
            time_s: 0.0,
            event: Event::Contact(ThermalLink {
                id: 7,
                a: CellId(1),
                b: CellId(2),
                area_m2: 1.0,
                conductance_w_k: G_LINK,
            }),
        },
    ];
    DepositionSimulation::new(
        events,
        &[
            (MaterialId(1), &LAW_A as &dyn ThermalLaw),
            (MaterialId(2), &LAW_B as &dyn ThermalLaw),
        ],
        DepositionBudget {
            max_cells: 8,
            max_links: 8,
            max_events: 16,
            max_substeps: 100_000,
        },
    )
    .expect("valid simulation")
    .advance_to(
        0.0,
        StepConfig {
            max_dt_s: 1.0,
            energy_tolerance_j: 1.0e-12,
        },
        || Ok(()),
    )
    .expect("apply t=0 births")
    .0
}

fn build_implicit_graph(sim: &DepositionSimulation<'static>) -> ImplicitConductionGraph<'static> {
    let conduction = ConductionObserver::new(
        sim,
        &[(MaterialId(1), &LAW_A), (MaterialId(2), &LAW_B)],
        &[ConductiveLink {
            link_id: 7,
            half_distances_m: [0.5, 0.5],
            contact_resistance_m2_k_w: 0.0,
        }],
        &[],
        || Ok(()),
    )
    .expect("conduction observer");
    ImplicitConductionGraph::new(
        sim,
        &conduction,
        &[(MaterialId(1), &LAW_A), (MaterialId(2), &LAW_B)],
        ImplicitConductionLinearControls::default(),
        || Ok(()),
    )
    .expect("implicit conduction graph")
}

fn implicit_controls() -> ImplicitConductionControls {
    ImplicitConductionControls {
        maximum_dt_s: 1.0,
        cell_tolerance_j: 1.0e-13,
        total_tolerance_j: 1.0e-12,
        ..ImplicitConductionControls::default()
    }
}

/// Exact temperature difference `D(t) = T1(t) - T2(t)` for two coupled cells with
/// `Q1(t) = amp * sin(omega * t)` and `Q2(t) = -amp * sin(omega * t)`:
/// `D'(t) + LAMBDA * D(t) = f0 * sin(omega * t)`, `f0 = amp * (1/C1 + 1/C2)`.
fn exact_temp_diff(t: f64, d0: f64, amp: f64, omega: f64) -> f64 {
    let f0 = amp * (1.0 / C1 + 1.0 / C2);
    let denom = LAMBDA * LAMBDA + omega * omega;
    let particular = (f0 / denom) * (LAMBDA * det::sin(omega * t) - omega * det::cos(omega * t));
    let c_hom = d0 + f0 * omega / denom;
    c_hom * det::exp(-LAMBDA * t) + particular
}

fn temp_diff_error(state: &TimelineState<'_>, expected_d: f64) -> f64 {
    let t1 = state.simulation().temperature_k(CellId(1)).expect("T1");
    let t2 = state.simulation().temperature_k(CellId(2)).expect("T2");
    ((t1 - t2) - expected_d).abs()
}

/// Pure conductive relaxation (`Q1 = Q2 = 0`):
/// - Explicit `ThermalTimeline::new` converges at first order (`p = 1.0`),
///   and fails a 2nd-order gate (planted negative control).
/// - Implicit `ImplicitScheme::BackwardEuler` (both mean-temperature and
///   end-temperature modes) converges at first order (`p = 1.0`).
/// - Implicit `ImplicitScheme::Sdirk2` converges at second order (`p = 2.0`),
///   and fails a 3rd-order gate (planted negative control).
#[test]
fn thermal_timeline_explicit_be_and_sdirk2_pass_relaxation_order_gates() {
    let t1_0 = 400.0;
    let t2_0 = 300.0;
    let d0 = t1_0 - t2_0;
    let horizon_s = 1.0;
    let sim = build_two_cell_simulation(t1_0, t2_0);
    let step_counts = [4_usize, 8, 16, 32];

    with_cx(|cx| {
        // 1. Explicit Forward Euler (`ThermalTimeline::new`) -> order 1.0.
        let explicit = ThermalTimeline::new(
            vec![CellId(1), CellId(2)],
            false,
            StepConfig {
                max_dt_s: 1.0,
                energy_tolerance_j: 1.0e-12,
            },
        )
        .expect("explicit timeline");
        let start_exp = explicit.start(&sim).expect("start explicit");
        let exp_obs = check_temporal_order(
            &explicit,
            "fs_thermal::ThermalTimeline::explicit_relaxation",
            &start_exp,
            horizon_s,
            &step_counts,
            1.0,
            |_, _, inputs| {
                inputs[0] = 0.0;
                inputs[1] = 0.0;
            },
            |s, t| temp_diff_error(s, exact_temp_diff(t, d0, 0.0, 0.0)),
            cx,
        )
        .expect("explicit timeline must converge at order 1.0");
        assert!(
            (exp_obs.verdict.fit.observed - 1.0).abs() <= 0.10,
            "explicit observed order: {:?}",
            exp_obs.verdict
        );
        let exp_jsonl = exp_obs.verdict.json_line(true);
        assert!(exp_jsonl.contains("\"pass\":true"));
        println!("{exp_jsonl}");

        // Negative control: explicit first-order scheme must fail an order-2 gate.
        let neg_exp = check_temporal_order(
            &explicit,
            "fs_thermal::ThermalTimeline::explicit_neg_p2",
            &start_exp,
            horizon_s,
            &step_counts,
            2.0,
            |_, _, inputs| {
                inputs[0] = 0.0;
                inputs[1] = 0.0;
            },
            |s, t| temp_diff_error(s, exact_temp_diff(t, d0, 0.0, 0.0)),
            cx,
        );
        assert!(matches!(neg_exp, Err(Failure::Law { .. })));

        // 2. Implicit Backward Euler (mean-temperature and end-temperature) -> order 1.0.
        for (name, end_temps) in [
            (
                "fs_thermal::ThermalTimeline::backward_euler_relaxation",
                false,
            ),
            (
                "fs_thermal::ThermalTimeline::backward_euler_end_temp_relaxation",
                true,
            ),
        ] {
            let graph = build_implicit_graph(&sim);
            let mut be = ThermalTimeline::implicit(
                vec![CellId(1), CellId(2)],
                graph,
                implicit_controls(),
                ImplicitScheme::BackwardEuler,
            )
            .expect("BE timeline");
            if end_temps {
                be = be.returning_end_temperatures().expect("end temps");
            }
            let start_be = be.start(&sim).expect("start BE");
            let be_obs = check_temporal_order(
                &be,
                name,
                &start_be,
                horizon_s,
                &step_counts,
                1.0,
                |_, _, inputs| {
                    inputs[0] = 0.0;
                    inputs[1] = 0.0;
                    inputs[2] = 300.0;
                },
                |s, t| temp_diff_error(s, exact_temp_diff(t, d0, 0.0, 0.0)),
                cx,
            )
            .expect("Backward Euler timeline must converge at order 1.0");
            assert!(
                (be_obs.verdict.fit.observed - 1.0).abs() <= 0.10,
                "BE observed order: {:?}",
                be_obs.verdict
            );
            let be_jsonl = be_obs.verdict.json_line(true);
            assert!(be_jsonl.contains("\"pass\":true"));
            println!("{be_jsonl}");
        }

        // 3. Implicit SDIRK2 -> order 2.0 (plus negative control at order 3.0).
        let graph_sdirk = build_implicit_graph(&sim);
        let sdirk = ThermalTimeline::implicit(
            vec![CellId(1), CellId(2)],
            graph_sdirk,
            implicit_controls(),
            ImplicitScheme::Sdirk2,
        )
        .expect("SDIRK2 timeline");
        let start_sdirk = sdirk.start(&sim).expect("start SDIRK2");
        let sdirk_obs = check_temporal_order(
            &sdirk,
            "fs_thermal::ThermalTimeline::sdirk2_relaxation",
            &start_sdirk,
            horizon_s,
            &step_counts,
            2.0,
            |_, _, inputs| {
                inputs[0] = 0.0;
                inputs[1] = 0.0;
                inputs[2] = 300.0;
            },
            |s, t| temp_diff_error(s, exact_temp_diff(t, d0, 0.0, 0.0)),
            cx,
        )
        .expect("SDIRK2 timeline must converge at order 2.0");
        assert!(
            (sdirk_obs.verdict.fit.observed - 2.0).abs() <= 0.10,
            "SDIRK2 observed order: {:?}",
            sdirk_obs.verdict
        );
        let sdirk_jsonl = sdirk_obs.verdict.json_line(true);
        assert!(sdirk_jsonl.contains("\"pass\":true"));
        println!("{sdirk_jsonl}");

        let neg_sdirk = check_temporal_order(
            &sdirk,
            "fs_thermal::ThermalTimeline::sdirk2_neg_p3",
            &start_sdirk,
            horizon_s,
            &step_counts,
            3.0,
            |_, _, inputs| {
                inputs[0] = 0.0;
                inputs[1] = 0.0;
                inputs[2] = 300.0;
            },
            |s, t| temp_diff_error(s, exact_temp_diff(t, d0, 0.0, 0.0)),
            cx,
        );
        assert!(matches!(neg_sdirk, Err(Failure::Law { .. })));
    });
}

/// Time-varying harmonic port heat exchange `Q1(t) = A sin(omega t)`,
/// `Q2(t) = -A sin(omega t)` sampled at step midpoints `t + dt/2`:
/// SDIRK2 achieves full second-order temporal convergence (`p = 2.0`), while
/// Backward Euler remains first-order (`p = 1.0`).
#[test]
fn thermal_timeline_harmonic_port_forcing_sdirk2_order_two_and_be_order_one() {
    let t1_0 = 360.0;
    let t2_0 = 310.0;
    let d0 = t1_0 - t2_0;
    let amp = 35.0;
    let omega = 2.5;
    let horizon_s = 1.0;
    let sim = build_two_cell_simulation(t1_0, t2_0);
    let step_counts = [8_usize, 16, 32, 64];

    let midpoint_inputs = |t: f64, dt: f64, inputs: &mut [f64]| {
        let q = amp * det::sin(omega * (t + 0.5 * dt));
        inputs[0] = q;
        inputs[1] = -q;
        inputs[2] = 300.0;
    };

    with_cx(|cx| {
        let sdirk = ThermalTimeline::implicit(
            vec![CellId(1), CellId(2)],
            build_implicit_graph(&sim),
            implicit_controls(),
            ImplicitScheme::Sdirk2,
        )
        .expect("SDIRK2 timeline");
        let start_sdirk = sdirk.start(&sim).expect("start SDIRK2");
        let sdirk_obs = check_temporal_order(
            &sdirk,
            "fs_thermal::ThermalTimeline::sdirk2_harmonic_forcing",
            &start_sdirk,
            horizon_s,
            &step_counts,
            2.0,
            midpoint_inputs,
            |s, t| temp_diff_error(s, exact_temp_diff(t, d0, amp, omega)),
            cx,
        )
        .expect("SDIRK2 with midpoint harmonic port forcing must converge at order 2.0");
        assert!(
            (sdirk_obs.verdict.fit.observed - 2.0).abs() <= 0.10,
            "SDIRK2 harmonic order: {:?}",
            sdirk_obs.verdict
        );
        let sdirk_jsonl = sdirk_obs.verdict.json_line(true);
        assert!(sdirk_jsonl.contains("\"pass\":true"));
        println!("{sdirk_jsonl}");

        let be = ThermalTimeline::implicit(
            vec![CellId(1), CellId(2)],
            build_implicit_graph(&sim),
            implicit_controls(),
            ImplicitScheme::BackwardEuler,
        )
        .expect("BE timeline");
        let start_be = be.start(&sim).expect("start BE");
        let be_obs = check_temporal_order(
            &be,
            "fs_thermal::ThermalTimeline::backward_euler_harmonic_forcing",
            &start_be,
            horizon_s,
            &step_counts,
            1.0,
            midpoint_inputs,
            |s, t| temp_diff_error(s, exact_temp_diff(t, d0, amp, omega)),
            cx,
        )
        .expect("Backward Euler with harmonic port forcing must converge at order 1.0");
        assert!(
            (be_obs.verdict.fit.observed - 1.0).abs() <= 0.10,
            "BE harmonic order: {:?}",
            be_obs.verdict
        );
        let be_jsonl = be_obs.verdict.json_line(true);
        assert!(be_jsonl.contains("\"pass\":true"));
        println!("{be_jsonl}");
    });
}

#[allow(clippy::float_cmp)]
mod impulses {
    use super::*;
    use fs_ports::component::{Component, Proposal, audit_heat_impulse};

    // Manufactured cp=2 sensible branches, with 200 J/kg latent heat at
    // 350 K. The boolean tests the native law's explicit missing-entropy case.
    struct LatentLaw(bool);

    impl ThermalLaw for LatentLaw {
        fn temperature_k(&self, h: f64) -> Result<f64, DepositionError> {
            if !(-100.0..=500.0).contains(&h) {
                return Err(DepositionError::MaterialDomain);
            }
            Ok(if h <= 100.0 {
                300.0 + h / 2.0
            } else if h <= 300.0 {
                350.0
            } else {
                350.0 + (h - 300.0) / 2.0
            })
        }
        fn maximum_temperature_slope(&self) -> f64 {
            0.5
        }
        fn specific_entropy_change_j_kg_k(
            &self,
            a: f64,
            b: f64,
        ) -> Result<Option<f64>, DepositionError> {
            if !self.0 {
                return Ok(None);
            }
            let entropy = |h: f64| -> Result<f64, DepositionError> {
                let t = self.temperature_k(h)?;
                Ok(2.0 * (t / 300.0).ln() + (h - 100.0).clamp(0.0, 200.0) / 350.0)
            };
            Ok(Some(entropy(b)? - entropy(a)?))
        }
    }
    impl ConductivityLaw for LatentLaw {
        fn conductivity_w_m_k(&self, h: f64) -> Result<f64, DepositionError> {
            self.temperature_k(h)?;
            Ok(1.0)
        }
    }
    impl ImplicitConductionLaw for LatentLaw {
        fn caloric_law(&self) -> &dyn ThermalLaw {
            self
        }
        fn conductivity_law(&self) -> &dyn ConductivityLaw {
            self
        }
        fn enthalpy_bounds_j_kg(&self) -> [f64; 2] {
            [-100.0, 500.0]
        }
        fn state_at_specific_enthalpy(
            &self,
            h: f64,
        ) -> Result<ImplicitConductionState, DepositionError> {
            Ok(ImplicitConductionState {
                temperature_k: self.temperature_k(h)?,
                temperature_slope_kg_k_j: if (100.0..300.0).contains(&h) {
                    0.0
                } else {
                    0.5
                },
                conductivity_w_m_k: 1.0,
                conductivity_slope_kg_w_m_k_j: 0.0,
            })
        }
    }

    fn fixture(
        law: &LatentLaw,
        scheme: Option<ImplicitScheme>,
    ) -> (ThermalTimeline<'_>, TimelineState<'_>) {
        let boundary = Boundary {
            ambient_k: 300.0,
            htc_w_m2_k: 0.0,
            source_w: 2.0,
            reservoir: None,
        };
        let config = StepConfig {
            max_dt_s: 1.0,
            energy_tolerance_j: 1.0e-10,
        };
        let simulation = DepositionSimulation::new(
            vec![
                TimedEvent {
                    time_s: 0.0,
                    event: Event::Birth(DepositedCell {
                        id: CellId(1),
                        segment_id: 7,
                        body_id: 9,
                        material_id: MaterialId(1),
                        mass_kg: 1.0,
                        specific_h_j_kg: 0.0,
                        geometry: CellGeometry {
                            start_m: [0.0; 3],
                            end_m: [1.0, 0.0, 0.0],
                            volume_m3: 1.0,
                            surface_area_m2: 1.0,
                        },
                        boundary,
                    }),
                },
                TimedEvent {
                    time_s: 1.0,
                    event: Event::Boundary(
                        CellId(1),
                        Boundary {
                            source_w: 5.0,
                            ..boundary
                        },
                    ),
                },
            ],
            &[(MaterialId(1), law)],
            DepositionBudget {
                max_cells: 2,
                max_links: 2,
                max_events: 4,
                max_substeps: 100,
            },
        )
        .unwrap()
        .advance_to(0.0, config, || Ok(()))
        .unwrap()
        .0;
        let component = if let Some(scheme) = scheme {
            let conduction =
                ConductionObserver::new(&simulation, &[(MaterialId(1), law)], &[], &[], || Ok(()))
                    .unwrap();
            let graph = ImplicitConductionGraph::new(
                &simulation,
                &conduction,
                &[(MaterialId(1), law)],
                ImplicitConductionLinearControls::default(),
                || Ok(()),
            )
            .unwrap();
            ThermalTimeline::implicit(vec![CellId(1)], graph, implicit_controls(), scheme).unwrap()
        } else {
            ThermalTimeline::new(vec![CellId(1)], true, config).unwrap()
        }
        .publishing(vec![CellId(1)])
        .unwrap();
        let state = component.start(&simulation).unwrap();
        (component, state)
    }

    #[test]
    fn all_drivers_absorb_latent_heat_without_advancing_sources_or_scheduled_events() {
        let law = LatentLaw(true);
        with_cx(|cx| {
            for scheme in [
                None,
                Some(ImplicitScheme::BackwardEuler),
                Some(ImplicitScheme::Sdirk2),
            ] {
                let (component, old) = fixture(&law, scheme);
                let mut next = old.clone();
                for (heat_j, kelvin, entropy) in [
                    (50.0, 325.0, 2.0 * (325.0_f64 / 300.0).ln()),
                    (200.0, 350.0, 2.0 * (350.0_f64 / 300.0).ln() + 100.0 / 350.0),
                    (400.0, 400.0, 2.0 * (400.0_f64 / 300.0).ln() + 200.0 / 350.0),
                ] {
                    let impulse = component
                        .receive_heat_impulse(&old, 0, heat_j, &mut next, cx)
                        .unwrap()
                        .unwrap();
                    assert_eq!(next.simulation().time_s(), 0.0);
                    assert_eq!(next.simulation().next_event_time_s(), Some(1.0));
                    assert!(next.simulation().shares_timeline(old.simulation()));
                    let mut expected_cell = old.simulation().cells()[&CellId(1)].clone();
                    expected_cell.specific_h_j_kg = heat_j;
                    assert_eq!(next.simulation().cells()[&CellId(1)], expected_cell);
                    assert_eq!(next.simulation().temperature_k(CellId(1)).unwrap(), kelvin);
                    assert!((heat_j / impulse.temperature_k - entropy).abs() < 1.0e-12);
                    audit_heat_impulse(
                        component.ports(),
                        0,
                        heat_j,
                        &impulse,
                        component.stored_energy_j(&old).unwrap(),
                        component.stored_energy_j(&next).unwrap(),
                    )
                    .unwrap();
                }
                // A refusal must preserve an already populated, different candidate.
                let stale = next.clone();
                for heat_j in [-1.0, f64::NAN, f64::INFINITY, 501.0] {
                    assert!(
                        component
                            .receive_heat_impulse(&old, 0, heat_j, &mut next, cx)
                            .is_err()
                    );
                    assert_eq!(next, stale);
                    assert_eq!(old.simulation().energy_j(), 0.0);
                }
                for port in [1, 2] {
                    // environment and published temperature
                    assert!(
                        component
                            .receive_heat_impulse(&old, port, 1.0, &mut next, cx)
                            .unwrap()
                            .is_none()
                    );
                    assert_eq!(next, stale);
                }
                // Finite-time evolution still integrates the original 2 W source,
                // then applies the 5 W boundary change exactly at the scheduled time.
                for time_s in [0.5, 1.0] {
                    let prior = next.clone();
                    let mut outputs = [f64::NAN; 3];
                    assert!(matches!(
                        component
                            .propose(&prior, 0.5, &[0.0, 300.0, 0.0], &mut next, &mut outputs, cx)
                            .unwrap(),
                        Proposal::Step(_)
                    ));
                    assert_eq!(next.simulation().time_s(), time_s);
                    assert!((next.simulation().energy_j() - (400.0 + 2.0 * time_s)).abs() < 1.0e-9);
                }
                assert_eq!(next.simulation().next_event_time_s(), None);
                assert_eq!(next.simulation().cells()[&CellId(1)].boundary.source_w, 5.0);
            }
        });
    }

    #[test]
    fn missing_material_entropy_and_cancellation_refuse_without_publishing_heat() {
        let missing = LatentLaw(false);
        let supplied = LatentLaw(true);
        with_cx(|cx| {
            let (component, old) = fixture(&missing, None);
            let mut next = old.clone();
            let error = component
                .receive_heat_impulse(&old, 0, 200.0, &mut next, cx)
                .unwrap_err();
            assert!(format!("{error}").contains("original material entropy integral"));
            assert_eq!(next, old);
            let (component, old) = fixture(&supplied, None);
            let mut next = old.clone();
            cx.cancel_gate().request();
            assert!(
                component
                    .receive_heat_impulse(&old, 0, 200.0, &mut next, cx)
                    .is_err()
            );
            assert_eq!(next, old);
        });
    }
}
