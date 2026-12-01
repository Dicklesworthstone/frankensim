//! G0/G1/G3 checks through the native graph, fan and derivative owners.

#![cfg(feature = "coupled-networks")]

use fs_airflow::graph::{FixedPressure, GraphBranch, GraphSolveConfig, PowerLawLossElement};
use fs_airflow::leakage::PowerLaw;
use fs_airflow::{LossElement, LossResistance, SourceProvenance, ToleranceBasis};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_airflow::graph::{GraphFanConfig, LinearLossElement, LinearLossResistance, LossGraph, PassiveBranch};
use fs_airflow::graph::sensitivity::{FlowWeight, GraphSensitivityConfig, PressureWeight};
use fs_airflow::{FanArrangement, FanBank, FanCurve, FanPoint};
use fs_qty::{Pressure, VolumetricFlowRate};
use fs_solver::CheckedCgConfig;

fn source() -> SourceProvenance {
    SourceProvenance::new("authored analytic crack fixture", "power-law-graph-v1")
}
fn loss(name: &str, c: f64, n: f64, eps: f64) -> PowerLawLossElement {
    PowerLawLossElement::new(name,c,n,eps,0.0,source(),ToleranceBasis::Analytic).unwrap()
}
fn branch(name: &str, from: usize, to: usize, c: f64, n: f64, eps: f64) -> PassiveBranch {
    PassiveBranch::PowerLaw { from, to, loss: loss(name,c,n,eps) }
}
fn sensitivity() -> GraphSensitivityConfig {
    GraphSensitivityConfig {
        minimum_absolute_flow: VolumetricFlowRate::new(0.0),
        linear: CheckedCgConfig { tolerance: 1e-12, max_iterations: 128, max_corrections: 2 },
    }
}

#[test]
fn g1_linear_orifice_and_source_retention_through_original_graph() {
    for n in [0.5, 1.0] {
        let law = loss("crack",0.25,n,0.01);
        let graph = LossGraph::new_mixed(2,vec![PassiveBranch::PowerLaw {
            from: 0, to: 1, loss: law.clone(),
        }]).unwrap();
        let reference = if n == 0.5 {
            LossGraph::new(2,vec![edge("orifice",0,1,16.0)]).unwrap()
        } else {
            LossGraph::new_mixed(2,vec![PassiveBranch::Linear {
                from: 0, to: 1,
                loss: LinearLossElement::new("linear",LinearLossResistance::new(4.0),
                    0.0,source(),ToleranceBasis::Analytic).unwrap(),
            }]).unwrap()
        };
        for p in [-50.0,-0.01,0.0,0.01,50.0] {
            with_cx(|cx| {
                let boundaries = [boundary(0,p),boundary(1,0.0)];
                let answer = graph.solve(&boundaries,config(),cx).unwrap();
                let original = reference.solve(&boundaries,config(),cx).unwrap();
                close(answer.branches[0].flow.value(),original.branches[0].flow.value());
                assert_eq!(answer.branches[0].power_law_loss.as_deref(),Some(&law));
                assert_eq!(graph.power_law_losses()[0].as_deref(),Some(&law));
                assert_eq!(answer.branches[0].loss.resistance.value(),0.0);
            });
        }
    }
}

#[test]
fn g1_manufactured_loop_conserves_with_reverse_fractional_leakage() {
    let declarations: [(usize,usize,f64,f64); 5] = [
        (0,1,3.0,0.65),(1,3,2.0,0.5),(2,1,-1.0,0.8),
        (0,2,1.0,1.0),(2,3,2.0,0.7),
    ];
    let pressures: [f64; 4] = [25.0,16.0,9.0,0.0];
    let branches = declarations.iter().enumerate().map(|(i,&(from,to,q,n))| {
        let c = q.abs()/(pressures[from]-pressures[to]).abs().powf(n);
        branch(&format!("crack-{i}"),from,to,c,n,0.1)
    }).collect();
    let graph = LossGraph::new_mixed(4,branches).unwrap();
    for sign in [-1.0,1.0] {
        let result = with_cx(|cx| graph.solve(
            &[boundary(0,sign*25.0),boundary(3,0.0)],config(),cx)).unwrap();
        let mut independent = [0.0;4];
        for (actual,&(from,to,q,_)) in result.branches.iter().zip(&declarations) {
            close(actual.flow.value(),sign*q);
            independent[from] += actual.flow.value();
            independent[to] -= actual.flow.value();
            assert!(actual.flow.value()*actual.dissipative_pressure_drop.value() >= 0.0);
        }
        for (actual,p) in result.pressures.iter().zip(pressures) { close(actual.value(),sign*p); }
        assert!(independent[1].abs()<1e-10 && independent[2].abs()<1e-10);
        assert!(independent.iter().sum::<f64>().abs()<1e-12);
    }
}

#[test]
fn g1_zero_flow_network_has_finite_conservative_tangent() {
    let graph = LossGraph::new_mixed(3,vec![
        branch("a",0,1,0.02,0.65,0.1),
        branch("b",1,2,0.02,0.65,0.1),
    ]).unwrap();
    with_cx(|cx| {
        let linearized = graph.solve_linearized(
            &[boundary(0,0.0),boundary(2,0.0)],config(),sensitivity(),cx).unwrap();
        assert!(linearized.solution().branches.iter().all(|b| b.flow.value()==0.0));
        let tangent = linearized.tangent(&[0.0,0.0],&[Pressure::new(1.0),Pressure::new(0.0)],cx).unwrap();
        let g = PowerLaw::new(0.02,0.65,0.1).unwrap().evaluate(0.0).unwrap().dq_ddp_m3_s_pa;
        close(tangent.pressures[1].value(),0.5);
        close(tangent.flows[0].value(),0.5*g);
        close(tangent.flows[1].value(),0.5*g);
        assert!(tangent.max_node_imbalance.value()<1e-12);
    });
}

#[test]
fn g3_pressure_and_inverse_resistance_tangents_match_independent_perturbations() {
    for dp in [-20.0,-0.03,0.0,0.03,20.0] {
        let c = 0.02;
        let n = 0.65;
        let eps = 0.1;
        let graph = LossGraph::new_mixed(2,vec![branch("a",0,1,c,n,eps)]).unwrap();
        with_cx(|cx| {
            let linearized = graph.solve_linearized(
                &[boundary(0,dp),boundary(1,0.0)],config(),sensitivity(),cx).unwrap();
            let pressure_direction = 0.7;
            let resistance_direction = -0.3;
            let tangent = linearized.tangent(&[resistance_direction],
                &[Pressure::new(pressure_direction),Pressure::new(0.0)],cx).unwrap();
            let h = 1e-6;
            let evaluate = |delta: f64| {
                let scale = (delta*resistance_direction).exp();
                let varied = LossGraph::new_mixed(2,vec![branch("a",0,1,
                    c*scale.powf(-n),n,eps*scale)]).unwrap();
                varied.solve(&[boundary(0,dp+delta*pressure_direction),boundary(1,0.0)],
                    config(),cx).unwrap().branches[0].flow.value()
            };
            let difference = (evaluate(h)-evaluate(-h))/(2.0*h);
            close(tangent.flows[0].value(),difference);
            let gradient = linearized.adjoint(
                &[PressureWeight::new(0.0);2],&[FlowWeight::new(1.0)],cx).unwrap();
            close(tangent.flows[0].value(),
                gradient.log_resistances[0]*resistance_direction
                +gradient.boundary_pressures[0].value()*pressure_direction);
        });
    }
}

#[test]
fn g1_fan_intersection_uses_actual_power_law_instead_of_quadratic_scaling() {
    // The independent solution is Q=1 at dp=90 Pa on dp_fan=100-10Q.
    let n = 0.65;
    let graph = LossGraph::new_mixed(2,vec![branch("leak",0,1,1.0/90_f64.powf(n),n,0.1)]).unwrap();
    let fan = FanBank::new(
        FanCurve::new("linear fan",vec![
            FanPoint::new(VolumetricFlowRate::new(0.0),Pressure::new(100.0)),
            FanPoint::new(VolumetricFlowRate::new(10.0),Pressure::new(0.0)),
        ],source(),0.0,ToleranceBasis::Analytic,VolumetricFlowRate::new(0.0),(0.5,2.0)).unwrap(),
        1,FanArrangement::Series,1.0,
    ).unwrap();
    let result = with_cx(|cx| graph.solve_with_fan(0,1,&fan,config(),GraphFanConfig {
        max_iterations: 128,
        absolute_flow_tolerance: VolumetricFlowRate::new(1e-10),
        absolute_pressure_tolerance: Pressure::new(1e-8),
    },cx)).unwrap();
    close(result.network.branches[0].flow.value(),1.0);
    close(result.network.pressures[0].value(),90.0);
}

#[test]
fn g1_inertial_step_uses_same_inverse_law_and_dissipation() {
    use fs_airflow::graph::inertial::{InertialBranch,InertialGraph,InertialGraphControls};
    use fs_qty::Density;
    let graph = LossGraph::new_mixed(2,vec![branch("leak",0,1,0.1,0.65,0.1)]).unwrap();
    let law = graph.power_law_losses()[0].as_ref().unwrap().law;
    for q in [-0.2,-0.02,0.0,0.02,0.2] {
        with_cx(|cx| {
            let boundaries = [boundary(0,0.0),boundary(1,0.0)];
            let state = InertialGraph::try_new(cx,&graph,Density::new(1.0),
                &[InertialBranch { length_m: 1.0, flow_area_m2: 1.0 }],
                &boundaries,&[0.0],0.0,8).unwrap();
            let dt = 0.01;
            let pressure_loss = law.pressure_drop_pa(q).unwrap();
            let drive = 2.0*q/dt+pressure_loss;
            let (_,report) = state.propose(cx,&graph,&boundaries,&[drive],&[q],dt,
                InertialGraphControls { maximum_drag_step: 2.0,
                    maximum_neglected_power_w: 1e6, maximum_neglected_energy_j: 1e6 })
                .unwrap().accept(cx,1e-10,1e-10).unwrap();
            close(report.average_volume_flows_m3_s[0],q);
            close(report.final_flows_m3_s[0],2.0*q);
            close(report.hydraulic_loss_j,dt*pressure_loss*q);
            assert!(report.hydraulic_loss_j>=0.0);
            assert!(report.mechanical_balance_residual_j.abs()<1e-10);
        });
    }
}

#[test]
fn g4_mutated_authority_and_invalid_topology_refuse() {
    let mut unsourced = loss("leak",0.1,0.65,0.1);
    unsourced.source.identifier.clear();
    assert!(LossGraph::new_mixed(2,vec![PassiveBranch::PowerLaw {
        from:0,to:1,loss:unsourced,
    }]).is_err());
    assert!(LossGraph::new_mixed(2,vec![branch("leak",0,0,0.1,0.65,0.1)]).is_err());
    assert!(LossGraph::new_mixed(2,vec![
        branch("same",0,1,0.1,0.65,0.1),branch("same",0,1,0.1,0.65,0.1),
    ]).is_err());
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| f(&Cx::new(
        &gate,arena,StreamKey {seed:17,kernel_id:711,tile:0,iteration:0},
        Budget::INFINITE,ExecMode::Deterministic,
    )))
}
fn config() -> GraphSolveConfig {
    GraphSolveConfig {
        max_sweeps:4096,max_node_iterations:80,
        absolute_flow_tolerance:VolumetricFlowRate::new(1e-12),
        relative_flow_tolerance:1e-12,
    }
}
fn boundary(node:usize,pressure:f64) -> FixedPressure {
    FixedPressure {node,pressure:Pressure::new(pressure)}
}
fn edge(name:&str,from:usize,to:usize,resistance:f64) -> GraphBranch {
    GraphBranch {from,to,loss:LossElement::new(name,LossResistance::new(resistance),
        0.0,source(),ToleranceBasis::Analytic).unwrap()}
}
fn close(actual:f64,expected:f64) {
    assert!((actual-expected).abs()<2e-7*expected.abs().max(1.0),
        "actual={actual:e}, expected={expected:e}");
}
