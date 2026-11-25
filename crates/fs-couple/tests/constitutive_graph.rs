//! Native material cards and closed electrothermal feedback through public residuals.
#[path = "constitutive_graph/enthalpy.rs"]
mod enthalpy;

use fs_couple::constitutive_graph::*;
use fs_evidence::ValidityDomain;
use fs_exec::{CancelGate, Cx};
use fs_matdb::{ConstitutiveModelCard, InitialStatePolicy, LawId, LawParameter, Provenance};
use fs_material::graph::*;
use fs_material::hyper::cards::register_hyperelastic_laws;
use fs_qty::Dims;
use fs_solver::{NewtonKrylovConfig, NonlinearProblem};
use std::collections::BTreeMap;

const PA: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const K: Dims = Dims([0, 0, 0, 1, 0, 0]);
const A: Dims = Dims([0, 0, 0, 0, 1, 0]);
const V: Dims = Dims([2, 1, -3, 0, -1, 0]);
const W: Dims = Dims([2, 1, -3, 0, 0, 0]);

fn key(node: &str, port: &str) -> PortKey {
    (node.into(), port.into())
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-8 * b.abs().max(1.0), "{a} != {b}");
}
fn controls() -> MaterialGraphSolve {
    MaterialGraphSolve {
        maximum_unknowns: 8,
        maximum_terms: 32,
        maximum_evaluations: 400,
        maximum_iterations: 24,
        equation_tolerance: 1e-10,
        newton: NewtonKrylovConfig {
            absolute_tolerance: 1e-12,
            relative_tolerance: 1e-12,
            linear_restart: 8,
            ..NewtonKrylovConfig::default()
        },
    }
}
fn with_cx<R>(run: impl FnOnce(&Cx<'_>, &CancelGate) -> R) -> R {
    let gate = CancelGate::new();
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            fs_exec::StreamKey {
                seed: 81,
                kernel_id: 4,
                tile: 0,
                iteration: 0,
            },
            fs_exec::Budget::INFINITE,
            fs_exec::ExecMode::Deterministic,
        );
        run(&cx, &gate)
    })
}

fn hyperelastic_graph(mu_pa: f64) -> ConstitutiveGraph {
    let source = fs_blake3::hash_bytes(b"synthetic registered hyperelastic traction fixture");
    let card = ConstitutiveModelCard {
        law: LawId("neo-hookean-log".into()),
        law_version: 1,
        parameters: [
            (
                "mu".into(),
                LawParameter {
                    value: mu_pa,
                    dims: PA,
                },
            ),
            (
                "lambda".into(),
                LawParameter {
                    value: 0.0,
                    dims: PA,
                },
            ),
            (
                "stretch_limit".into(),
                LawParameter {
                    value: 5.0,
                    dims: Dims::NONE,
                },
            ),
        ]
        .into(),
        state_schema_version: 1,
        initial_state: InitialStatePolicy::ZeroInternalState,
        validity: ValidityDomain::unconstrained(),
        sources: vec![source],
        provenance: Provenance {
            source: "synthetic traction fixture".into(),
            license: "CC0-1.0".into(),
            artifact: Some(source),
        },
    };
    let mut registry = LawRegistry::new();
    register_hyperelastic_laws(&mut registry);
    let mut graph = ConstitutiveGraph::new();
    graph
        .add_node("solid", registry.instantiate("solid", &card).unwrap())
        .unwrap();
    graph
}

#[test]
fn native_model_card_solves_prescribed_traction_and_material_only_swap() {
    with_cx(|cx, _| {
        let mut displacements = Vec::new();
        for mu in [3e5, 6e5] {
            let graph = hyperelastic_graph(mu);
            let fixed = (1..9)
                .map(|i| (key("solid", &format!("H_{}{}", i / 3, i % 3)), 0.0))
                .collect();
            let load = 1.5e5;
            let residual = MaterialGraphResidual::new(
                cx,
                &graph,
                graph.state_schema().version(),
                &[],
                fixed,
                vec![MaterialUnknown {
                    input: key("solid", "H_00"),
                    dims: Dims::NONE,
                    scale_si: 0.1,
                }],
                vec![MaterialEquation {
                    terms: vec![(1.0, MaterialValue::Output(key("solid", "P_00")))],
                    dims: PA,
                    target_si: load,
                    scale_si: load,
                }],
                controls(),
            )
            .unwrap();
            let solution = residual.solve(vec![0.0]).unwrap();
            // lambda=0 gives P=mu*(stretch-1/stretch), a quadratic independent
            // of the native constitutive implementation and Newton driver.
            let ratio = load / mu;
            let stretch = 0.5 * (ratio + (ratio * ratio + 4.0).sqrt());
            close(solution.external[&key("solid", "H_00")], stretch - 1.0);
            close(solution.graph.outputs[&key("solid", "P_00")], load);
            assert!(solution.graph.next_state.is_empty());
            assert!(
                solution.evaluations > 1 && solution.evaluations <= controls().maximum_evaluations
            );
            displacements.push(solution.external[&key("solid", "H_00")]);
        }
        assert!(displacements[1] < displacements[0]);
    });
}

fn declaration(
    name: &str,
    inputs: &[(&str, Dims)],
    outputs: &[(&str, Dims)],
    state: &[&str],
) -> NodeDeclaration {
    let ports = |values: &[(&str, Dims)]| {
        values
            .iter()
            .map(|(name, dims)| Port {
                name: (*name).into(),
                dims: *dims,
                parity: TimeParity::Even,
            })
            .collect()
    };
    NodeDeclaration {
        law: LawId(name.into()),
        law_version: 1,
        role: NodeRole::InternalMemory,
        inputs: ports(inputs),
        outputs: ports(outputs),
        state_slots: state.iter().map(|s| (*s).into()).collect(),
        state_schema_version: 1,
        calibration: ValidityDomain::unconstrained(),
        differentiability: Differentiability::Smooth,
        energy: EnergyBehavior::Empirical,
        tangent_claimed: true,
    }
}

struct Resistor {
    declaration: NodeDeclaration,
    reference_ohm: f64,
    alpha_per_k: f64,
}
impl Resistor {
    fn resistance(&self, t: f64) -> f64 {
        self.reference_ohm * (1.0 + self.alpha_per_k * (t - 300.0))
    }
}
impl LawNode for Resistor {
    fn declaration(&self) -> &NodeDeclaration {
        &self.declaration
    }
    fn evaluate(&self, _state: &[f64], inputs: &[f64]) -> Result<NodeOutput, GraphError> {
        if !(0.0..=500.0).contains(&inputs[0]) {
            return Err(GraphError::CardMismatch {
                law: "synthetic-resistor".into(),
                obligation: "temperature outside fixture source",
            });
        }
        let r = self.resistance(inputs[0]);
        let voltage = inputs[1] * r;
        let power = voltage * inputs[1];
        Ok(NodeOutput {
            outputs: vec![voltage, power],
            next_state: vec![],
            dissipation_rate: Some(power),
        })
    }
    fn tangent(&self, _state: &[f64], inputs: &[f64]) -> Option<Vec<f64>> {
        let dr = self.reference_ohm * self.alpha_per_k;
        let i = inputs[1];
        let r = self.resistance(inputs[0]);
        Some(vec![i * dr, r, i * i * dr, 2.0 * i * r])
    }
}
struct Caloric {
    declaration: NodeDeclaration,
    dt_over_capacity: f64,
}
impl LawNode for Caloric {
    fn declaration(&self) -> &NodeDeclaration {
        &self.declaration
    }
    fn evaluate(&self, state: &[f64], inputs: &[f64]) -> Result<NodeOutput, GraphError> {
        let next = state[0] + self.dt_over_capacity * inputs[0];
        Ok(NodeOutput {
            outputs: vec![next],
            next_state: vec![next],
            dissipation_rate: None,
        })
    }
    fn tangent(&self, _state: &[f64], _inputs: &[f64]) -> Option<Vec<f64>> {
        Some(vec![self.dt_over_capacity])
    }
}

fn electrothermal_graph() -> ConstitutiveGraph {
    let mut graph = ConstitutiveGraph::new();
    let mut resistor = declaration(
        "synthetic-resistor",
        &[("temperature", K), ("current", A)],
        &[("voltage", V), ("heat", W)],
        &[],
    );
    resistor.energy = EnergyBehavior::NonNegativeDissipation;
    graph
        .add_node(
            "resistor",
            Box::new(Resistor {
                declaration: resistor,
                reference_ohm: 2.0,
                alpha_per_k: 0.001,
            }),
        )
        .unwrap();
    graph
        .add_node(
            "thermal",
            Box::new(Caloric {
                declaration: declaration(
                    "finite-capacity",
                    &[("heat", W)],
                    &[("temperature", K)],
                    &["temperature"],
                ),
                dt_over_capacity: 0.2,
            }),
        )
        .unwrap();
    graph
        .connect(Edge {
            from: "resistor".into(),
            from_port: "heat".into(),
            to: "thermal".into(),
            to_port: "heat".into(),
        })
        .unwrap();
    graph
}

#[test]
fn prescribed_inputs_use_native_zero_iteration_admission_and_one_history_update() {
    with_cx(|cx, _| {
        let graph = electrothermal_graph();
        let state = [300.0];
        let fixed = BTreeMap::from([
            (key("resistor", "temperature"), 310.0),
            (key("resistor", "current"), 2.0),
        ]);
        let mut budget = controls();
        budget.maximum_unknowns = 0;
        budget.maximum_evaluations = 2;
        let residual = MaterialGraphResidual::new(
            cx,
            &graph,
            graph.state_schema().version(),
            &state,
            fixed,
            vec![],
            vec![],
            budget,
        )
        .unwrap();
        let candidate = residual.solve(vec![]).unwrap();
        close(candidate.graph.outputs[&key("resistor", "voltage")], 4.04);
        close(candidate.graph.outputs[&key("resistor", "heat")], 8.08);
        close(candidate.graph.next_state[0], 300.0 + 0.2 * 8.08);
        assert!(candidate.coordinates.is_empty());
        assert_eq!(candidate.nonlinear.iterations, 0);
        assert!(candidate.nonlinear.converged);
        assert_eq!(candidate.evaluations, 2);
        assert_eq!(state, [300.0]);
    });
}

#[test]
fn empty_algebraic_block_still_propagates_source_budget_and_cancellation_refusals() {
    with_cx(|cx, gate| {
        let graph = electrothermal_graph();
        let state = [300.0];
        for (temperature, allowance) in [(600.0, 2), (310.0, 1)] {
            let mut budget = controls();
            budget.maximum_evaluations = allowance;
            let fixed = BTreeMap::from([
                (key("resistor", "temperature"), temperature),
                (key("resistor", "current"), 2.0),
            ]);
            let residual = MaterialGraphResidual::new(
                cx,
                &graph,
                graph.state_schema().version(),
                &state,
                fixed,
                vec![],
                vec![],
                budget,
            )
            .unwrap();
            let error = residual.solve(vec![]).unwrap_err();
            if allowance == 1 {
                assert!(matches!(error, MaterialGraphError::EvaluationBudget));
            } else {
                assert!(matches!(
                    error,
                    MaterialGraphError::Graph(GraphError::CardMismatch { .. })
                ));
            }
            assert_eq!(state, [300.0]);
        }
        let residual = MaterialGraphResidual::new(
            cx,
            &graph,
            graph.state_schema().version(),
            &state,
            BTreeMap::new(),
            vec![],
            vec![],
            controls(),
        )
        .unwrap();
        assert!(matches!(
            residual.solve(vec![]),
            Err(MaterialGraphError::Graph(_))
        ));
        gate.request();
        assert!(matches!(
            MaterialGraphResidual::new(
                cx,
                &graph,
                graph.state_schema().version(),
                &state,
                BTreeMap::new(),
                vec![],
                vec![],
                controls()
            ),
            Err(MaterialGraphError::Cancelled)
        ));
        assert_eq!(state, [300.0]);
    });
}
fn unknowns() -> Vec<MaterialUnknown> {
    vec![
        MaterialUnknown {
            input: key("resistor", "temperature"),
            dims: K,
            scale_si: 300.0,
        },
        MaterialUnknown {
            input: key("resistor", "current"),
            dims: A,
            scale_si: 5.0,
        },
    ]
}
fn equations() -> Vec<MaterialEquation> {
    vec![
        MaterialEquation {
            terms: vec![(1.0, MaterialValue::Output(key("resistor", "voltage")))],
            dims: V,
            target_si: 10.0,
            scale_si: 10.0,
        },
        MaterialEquation {
            terms: vec![
                (1.0, MaterialValue::Input(key("resistor", "temperature"))),
                (-1.0, MaterialValue::Output(key("thermal", "temperature"))),
            ],
            dims: K,
            target_si: 0.0,
            scale_si: 300.0,
        },
    ]
}

#[test]
fn closed_electrothermal_feedback_uses_one_committed_history_for_every_probe() {
    with_cx(|cx, _| {
        let graph = electrothermal_graph();
        let original = vec![300.0];
        let residual = MaterialGraphResidual::new(
            cx,
            &graph,
            graph.state_schema().version(),
            &original,
            BTreeMap::new(),
            unknowns(),
            equations(),
            controls(),
        )
        .unwrap();
        let mut first = [0.0; 2];
        let mut repeated = [0.0; 2];
        residual.residual(&[1.0, 1.0], &mut first);
        residual.residual(&[1.0, 1.0], &mut repeated);
        assert_eq!(first, repeated);
        let mut action = [0.0; 2];
        residual.jacobian_apply(&[1.0, 1.0], &[0.25, -0.5], &mut action);
        // Exact derivative of (I R(T)/10-1, (T-Told-.2 I²R(T))/300).
        close(action[0], 0.3 * 0.25 - 0.5);
        close(action[1], 0.99 * 0.25 - (1.0 / 15.0) * -0.5);
        assert_eq!(original, vec![300.0]);
        let solution = residual.solve(vec![1.0, 1.0]).unwrap();
        let rise = 20.0 / (1.0 + 1.04_f64.sqrt());
        close(
            solution.external[&key("resistor", "temperature")],
            300.0 + rise,
        );
        close(
            solution.external[&key("resistor", "current")],
            10.0 / (2.0 * (1.0 + 0.001 * rise)),
        );
        close(solution.graph.next_state[0], 300.0 + rise);
        close(solution.graph.total_dissipation * 0.2, rise);
        assert_eq!(original, vec![300.0]);
        // Continuing uses precisely the accepted memory, once, without any
        // probe count appearing in physical time or accumulated heat.
        let continued = MaterialGraphResidual::new(
            cx,
            &graph,
            graph.state_schema().version(),
            &solution.graph.next_state,
            BTreeMap::new(),
            unknowns(),
            equations(),
            controls(),
        )
        .unwrap()
        .solve(solution.coordinates.clone())
        .unwrap();
        close(
            continued.graph.next_state[0] - solution.graph.next_state[0],
            0.2 * continued.graph.total_dissipation,
        );
    });
}

#[test]
fn equation_dimensions_evaluation_budget_and_source_failure_cannot_become_convergence() {
    with_cx(|cx, gate| {
        let graph = electrothermal_graph();
        let state = [300.0];
        let version = graph.state_schema().version();
        let mut wrong = equations();
        wrong[0].dims = W;
        assert!(matches!(
            MaterialGraphResidual::new(
                cx,
                &graph,
                version,
                &state,
                BTreeMap::new(),
                unknowns(),
                wrong,
                controls()
            ),
            Err(MaterialGraphError::Invalid(_))
        ));
        let mut limited = controls();
        limited.maximum_evaluations = 1;
        let residual = MaterialGraphResidual::new(
            cx,
            &graph,
            version,
            &state,
            BTreeMap::new(),
            unknowns(),
            equations(),
            limited,
        )
        .unwrap();
        let mut output = [0.0; 2];
        residual.residual(&[1.0, 1.0], &mut output);
        assert!(output.iter().all(|x| x.is_finite()));
        residual.jacobian_apply(&[1.0, 1.0], &[1.0, 0.0], &mut output);
        assert!(output.iter().all(|x| x.is_nan()));
        assert!(matches!(
            residual.take_failure(),
            Some(MaterialGraphError::EvaluationBudget)
        ));
        assert!(residual.has_failed());
        residual.residual(&[1.0, 1.0], &mut output);
        assert!(output.iter().all(|x| x.is_nan()));
        assert!(residual.has_failed());
        let source = MaterialGraphResidual::new(
            cx,
            &graph,
            version,
            &state,
            BTreeMap::new(),
            unknowns(),
            equations(),
            controls(),
        )
        .unwrap();
        assert!(matches!(
            source.solve(vec![2.0, 1.0]),
            Err(MaterialGraphError::Graph(GraphError::CardMismatch { .. }))
        ));
        assert_eq!(state, [300.0]);
        gate.request();
        assert!(matches!(
            MaterialGraphResidual::new(
                cx,
                &graph,
                version,
                &state,
                BTreeMap::new(),
                unknowns(),
                equations(),
                controls()
            ),
            Err(MaterialGraphError::Cancelled)
        ));
    });
}

struct OffsetCaloric {
    declaration: NodeDeclaration,
    dt_over_capacity: f64,
}
impl LawNode for OffsetCaloric {
    fn declaration(&self) -> &NodeDeclaration {
        &self.declaration
    }
    fn evaluate(&self, state: &[f64], inputs: &[f64]) -> Result<NodeOutput, GraphError> {
        // inputs: [heat (W), offset (K)]
        let next = state[0] + inputs[1] + self.dt_over_capacity * inputs[0];
        Ok(NodeOutput {
            outputs: vec![next],
            next_state: vec![next],
            dissipation_rate: None,
        })
    }
    fn tangent(&self, _state: &[f64], _inputs: &[f64]) -> Option<Vec<f64>> {
        Some(vec![self.dt_over_capacity, 1.0])
    }
}

fn electrothermal_component_graph() -> ConstitutiveGraph {
    let mut graph = ConstitutiveGraph::new();
    let mut resistor = declaration(
        "synthetic-resistor",
        &[("temperature", K), ("current", A)],
        &[("voltage", V), ("heat", W)],
        &[],
    );
    resistor.energy = EnergyBehavior::NonNegativeDissipation;
    graph
        .add_node(
            "resistor",
            Box::new(Resistor {
                declaration: resistor,
                reference_ohm: 2.0,
                alpha_per_k: 0.001,
            }),
        )
        .unwrap();
    graph
        .add_node(
            "thermal",
            Box::new(OffsetCaloric {
                declaration: declaration(
                    "finite-capacity-offset",
                    &[("heat", W), ("offset", K)],
                    &[("temperature", K)],
                    &["temperature"],
                ),
                dt_over_capacity: 0.2,
            }),
        )
        .unwrap();
    graph
        .connect(Edge {
            from: "resistor".into(),
            from_port: "heat".into(),
            to: "thermal".into(),
            to_port: "heat".into(),
        })
        .unwrap();
    graph
}

#[test]
fn residual_jacobian_transpose_matches_jacobian_apply_and_component_conforms() {
    use fs_ports::StableId;
    use fs_ports::component::Component;
    use fs_ports::component::conformance::{
        Case, check_component, check_port_tangent, check_stage_residual,
    };
    use fs_system::SystemBuilder;

    with_cx(|cx, _| {
        // 1. MaterialGraphResidual::jacobian_transpose_apply exact dot-product test.
        let graph = electrothermal_graph();
        let state = vec![300.0];
        let residual = MaterialGraphResidual::new(
            cx,
            &graph,
            graph.state_schema().version(),
            &state,
            BTreeMap::new(),
            unknowns(),
            equations(),
            controls(),
        )
        .unwrap();
        let x = [1.02, 0.96];
        let dx = [0.35, -0.75];
        let bar_r = [-0.6, 1.15];
        let mut j_dx = [0.0; 2];
        let mut jt_bar = [0.0; 2];
        residual.jacobian_apply(&x, &dx, &mut j_dx);
        residual.jacobian_transpose_apply(&x, &bar_r, &mut jt_bar);
        assert!(!residual.has_failed());
        let lhs: f64 = j_dx.iter().zip(&bar_r).map(|(a, b)| a * b).sum();
        let rhs: f64 = dx.iter().zip(&jt_bar).map(|(a, b)| a * b).sum();
        assert!(
            (lhs - rhs).abs() < 1e-13 * lhs.abs().max(rhs.abs()).max(1.0),
            "residual transpose mismatch: lhs={lhs}, rhs={rhs}"
        );

        // 2. Closed nonlinear ConstitutiveGraphComponent with Component, PortTangent, StageResidual.
        let component = ConstitutiveGraphComponent::new(
            electrothermal_component_graph(),
            BTreeMap::new(),
            vec![ConstitutiveInputPort {
                id: StableId::new("temp_offset").unwrap(),
                target: key("thermal", "offset"),
                dims: K,
            }],
            vec![
                ConstitutiveOutputPort {
                    id: StableId::new("voltage").unwrap(),
                    source: MaterialValue::Output(key("resistor", "voltage")),
                    dims: V,
                },
                ConstitutiveOutputPort {
                    id: StableId::new("temperature").unwrap(),
                    source: MaterialValue::Output(key("thermal", "temperature")),
                    dims: K,
                },
                ConstitutiveOutputPort {
                    id: StableId::new("current").unwrap(),
                    source: MaterialValue::Input(key("resistor", "current")),
                    dims: A,
                },
            ],
            unknowns(),
            equations(),
            vec![1.0, 1.0],
            controls(),
        )
        .unwrap();

        let state = vec![300.0];
        let stale = vec![285.0];
        let inputs = [4.0];
        let dt_s = 0.05;
        let case = Case {
            state: &state,
            stale: &stale,
            dt_s,
            inputs: &inputs,
        };
        check_component(&component, &case, cx).expect("closed ConstitutiveGraphComponent check_component");
        check_port_tangent(&component, &case, 1e-5, 1e-9, cx)
            .expect("closed ConstitutiveGraphComponent check_port_tangent");
        let z_sol = component.solve_stage(&state, dt_s, &inputs, cx).unwrap();
        check_stage_residual(&component, &case, &z_sol, 1e-5, 1e-9, cx)
            .expect("closed ConstitutiveGraphComponent check_stage_residual");

        // State codec round-trip.
        let mut words = Vec::new();
        assert!(component.encode_state(&state, &mut words));
        assert_eq!(component.decode_state(&words), Some(state.clone()));

        // Compose inside fs-system::System with full tangent + stage residual registration.
        let mut builder = SystemBuilder::new();
        let node = builder
            .add_with_tangent_and_stage_residual("mat", component, state.clone())
            .unwrap();
        builder
            .boundary(
                builder.port(node, "temp_offset").unwrap(),
                Box::new(|_, _, values| values[0] = 4.0),
            )
            .unwrap();
        let mut system = builder.seal().unwrap();
        system.step(dt_s, cx).unwrap();
        let updated = system.state::<Vec<f64>>(node).unwrap();
        assert!(
            updated[0] > 304.0,
            "expected Joule heating + 4K offset to raise temperature above 304 K, got {}",
            updated[0]
        );

        // 3. Open-loop (0 unknowns) registered hyperelastic card component conforms on Component + PortTangent.
        let fixed_h: BTreeMap<PortKey, f64> = (1..9)
            .map(|i| (key("solid", &format!("H_{}{}", i / 3, i % 3)), 0.0))
            .collect();
        let open_loop = ConstitutiveGraphComponent::new(
            hyperelastic_graph(3e5),
            fixed_h,
            vec![ConstitutiveInputPort {
                id: StableId::new("h00").unwrap(),
                target: key("solid", "H_00"),
                dims: Dims::NONE,
            }],
            vec![ConstitutiveOutputPort {
                id: StableId::new("p00").unwrap(),
                source: MaterialValue::Output(key("solid", "P_00")),
                dims: PA,
            }],
            vec![],
            vec![],
            vec![],
            controls(),
        )
        .unwrap();
        let empty: Vec<f64> = vec![];
        let open_case = Case {
            state: &empty,
            stale: &empty,
            dt_s: 0.01,
            inputs: &[0.25],
        };
        check_component(&open_loop, &open_case, cx).expect("open-loop hyperelastic check_component");
        check_port_tangent(&open_loop, &open_case, 1e-5, 1e-6, cx)
            .expect("open-loop hyperelastic check_port_tangent");
    });
}
