//! Canonical E7 release gate for `e7.workflow_interop` (`frankensim-ext-workflow-interop-lz8f`).
//!
//! Proves end-to-end:
//! 1. Checked 10-stage engineering workflow spine over an admitted Machine graph,
//!    with actionable diagnostics on stage order/count/graph mismatches.
//! 2. Pure-Rust deterministic SSP 2.0 export (`export_machine_graph_ssp20_v1`)
//!    preserving every durable Machine-IR and workflow identity, self-verified
//!    through the SSP 2.0 structural preflight, with bit-exact export hashes and
//!    clean round-trip re-entry through quarantined preflight + admission.
//! 3. FMI 3.0.2 and SSP 2.0 quarantined foreign execution admitting outputs ONLY
//!    at `ColorRank::Estimated` with infinite dispersion and explicit no-authority
//!    policy, while refusing quarantine-escape laundering (`Validated`, `Verified`),
//!    DTD/ENTITY injection, bad standard coordinates, and content-hash tampering.
//! 4. CAD-vocabulary Row 3: geometric-predicate region BCs (`RegionPredicateSpecV1`
//!    + `fs_scenario::BoundaryCondition` + durable `SurfacePatchId`) surviving a
//!    topology-changing parameter sweep (genus 0 -> genus 1 -> genus 2 split)
//!    without orphaning any BC, while refusing truly orphaned BCs and cancellation.
//! 5. FrankenScript `VersionedProgram` s-expr <-> JSON round-trip isomorphism and
//!    bit-exact BLAKE3 replay across independent runs.

use core::num::NonZeroU64;

use fs_blake3::identity::StrongIdentity;
use fs_blake3::{ContentHash, hash_bytes, hash_domain};
use fs_evidence::{ColorRank, NumericalCertificate};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_geom::{Aabb, Chart, ChartSample, Point3, TraceStepClaim, Vec3};
use fs_ir::machine::interop::*;
use fs_ir::machine::{
    AdmittedMachineGraph, BodyId, ClockId, ClockSpec, FrameBinding, InterfaceBinding,
    InterfaceCardRef, InterfaceId, InterfaceOrientation, MachineClock, MachineGraphDraft,
    MaterialBinding, MaterialCardRef, MaterialTarget, ModelRef, OrientationParity, PortEnergyRole,
    PortId, PortSpec, RelationId, RelationMode, RelationSpec, StateSlotId, SubsystemId,
    SubsystemSpec, SurfacePatchId, TerminalCausality, TerminalId, TerminalQuantitySpec,
    TerminalShape, TerminalSpec,
};
use fs_ir::{VersionedProgram, sexpr};
use fs_qty::Dims;
use fs_scenario::{BcKind, BoundaryCondition, Physics};

fn nz(v: u64) -> NonZeroU64 {
    NonZeroU64::new(v).expect("nonzero test constant")
}

fn test_digest(label: &str) -> ContentHash {
    hash_domain(
        "org.frankensim.fs-ir.workflow-interop-e7.v1",
        label.as_bytes(),
    )
}

fn test_artifact(ns: &str, label: &str) -> InteropArtifactRefV1 {
    InteropArtifactRefV1::new(ns, nz(1), test_digest(label)).expect("valid artifact ref")
}

fn with_cx<R>(cancelled: bool, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    if cancelled {
        gate.request();
    }
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0xE7_0001,
                kernel_id: 7,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

/// Parameterized implicit cold-plate geometry (`[-0.05, 0.05] x [-0.04, 0.04] x [0, 0.02]`)
/// supporting a topology-changing parameter sweep:
/// - `hole_centers = []` -> genus-0 solid block
/// - `hole_centers = [(0.0, 0.0)]` -> genus-1 block with central vertical through-hole
/// - `hole_centers = [(-0.018, 0.0), (0.018, 0.0)]` -> genus-2 block with two through-holes
///   cutting across the central strip (splitting the top face into disconnected webs)
struct ParameterizedColdPlateChart {
    half_extents: [f64; 3],
    center: Point3,
    hole_centers_xy: Vec<(f64, f64)>,
    hole_radius_m: f64,
}

impl ParameterizedColdPlateChart {
    fn new(hole_centers_xy: Vec<(f64, f64)>, hole_radius_m: f64) -> Self {
        Self {
            half_extents: [0.05, 0.04, 0.01],
            center: Point3::new(0.0, 0.0, 0.01),
            hole_centers_xy,
            hole_radius_m,
        }
    }

    fn box_sdf(&self, p: Point3) -> f64 {
        let qx = (p.x - self.center.x).abs() - self.half_extents[0];
        let qy = (p.y - self.center.y).abs() - self.half_extents[1];
        let qz = (p.z - self.center.z).abs() - self.half_extents[2];
        let ox = qx.max(0.0);
        let oy = qy.max(0.0);
        let oz = qz.max(0.0);
        let outside = (ox * ox + oy * oy + oz * oz).sqrt();
        let inside = qx.max(qy).max(qz).min(0.0);
        outside + inside
    }

    fn sdf_raw(&self, p: Point3) -> f64 {
        let mut d = self.box_sdf(p);
        for &(cx, cy) in &self.hole_centers_xy {
            let dx = p.x - cx;
            let dy = p.y - cy;
            let cyl = (dx * dx + dy * dy).sqrt() - self.hole_radius_m;
            // Boolean subtraction: max(d_block, -d_cylinder).
            d = d.max(-cyl);
        }
        d
    }
}

impl Chart for ParameterizedColdPlateChart {
    fn eval(&self, x: Point3, _cx: &Cx<'_>) -> ChartSample {
        let d = self.sdf_raw(x);
        let eps = 1.0e-6;
        let gx = (self.sdf_raw(Point3::new(x.x + eps, x.y, x.z))
            - self.sdf_raw(Point3::new(x.x - eps, x.y, x.z)))
            / (2.0 * eps);
        let gy = (self.sdf_raw(Point3::new(x.x, x.y + eps, x.z))
            - self.sdf_raw(Point3::new(x.x, x.y - eps, x.z)))
            / (2.0 * eps);
        let gz = (self.sdf_raw(Point3::new(x.x, x.y, x.z + eps))
            - self.sdf_raw(Point3::new(x.x, x.y, x.z - eps)))
            / (2.0 * eps);
        let grad = Vec3::new(gx, gy, gz);
        let gradient = if grad.norm() > 1.0e-9 {
            Some(grad.scale(1.0 / grad.norm()))
        } else {
            None
        };
        ChartSample {
            signed_distance: d,
            gradient,
            lipschitz: Some(1.0),
            error: NumericalCertificate::exact(d),
        }
    }

    fn name(&self) -> &'static str {
        "parameterized-cold-plate"
    }

    fn support(&self) -> Aabb {
        Aabb::new(
            Point3::new(
                self.center.x - self.half_extents[0],
                self.center.y - self.half_extents[1],
                self.center.z - self.half_extents[2],
            ),
            Point3::new(
                self.center.x + self.half_extents[0],
                self.center.y + self.half_extents[1],
                self.center.z + self.half_extents[2],
            ),
        )
    }

    fn trace_step_claim(&self) -> TraceStepClaim {
        TraceStepClaim::ExactDistance
    }
}

fn build_cold_plate_machine_graph(model_tag: u8) -> AdmittedMachineGraph {
    let clock = ClockId::new("clock/continuous").expect("clock");
    let sub_drive = SubsystemId::new("subsystem/drive-module").expect("sub drive");
    let sub_plate = SubsystemId::new("subsystem/cold-plate").expect("sub plate");

    let body_drive = BodyId::new("body/power-module").expect("body drive");
    let body_plate = BodyId::new("body/cold-plate").expect("body plate");
    let patch_footprint =
        SurfacePatchId::new("surface/module-footprint").expect("patch footprint");
    let patch_inlet = SurfacePatchId::new("surface/inlet-port").expect("patch inlet");
    let state_temp = StateSlotId::new("state/plate-temperature").expect("state temp");
    let state_flux = StateSlotId::new("state/module-heat-flux").expect("state flux");

    // Power-conjugate effort (temperature [K] = [0,0,0,0,1,0]) and flow (heat flow [W] = [2,1,-3,0,0,0])
    // Wait: effort*flow must equal POWER_DIMS [2,1,-3,0,0,0], so use force [1,1,-2,0,0,0] and velocity [1,0,-1,0,0,0]
    // for mechanical port compatibility!
    let force_dims = Dims([1, 1, -2, 0, 0, 0]);
    let vel_dims = Dims([1, 0, -1, 0, 0, 0]);
    let frame = FrameBinding::new("world/cold-plate", OrientationParity::Preserving).expect("frame");

    let t_drive_eff = TerminalSpec {
        id: TerminalId::new("terminal/drive-effort").expect("t1"),
        owner: sub_drive.clone(),
        quantity: TerminalQuantitySpec::Dimensional(force_dims),
        shape: TerminalShape::Scalar,
        causality: TerminalCausality::Output,
        clock: clock.clone(),
        frame: frame.clone(),
    };
    let t_drive_flow = TerminalSpec {
        id: TerminalId::new("terminal/drive-flow").expect("t2"),
        owner: sub_drive.clone(),
        quantity: TerminalQuantitySpec::Dimensional(vel_dims),
        shape: TerminalShape::Scalar,
        causality: TerminalCausality::Input,
        clock: clock.clone(),
        frame: frame.clone(),
    };
    let t_plate_eff = TerminalSpec {
        id: TerminalId::new("terminal/plate-effort").expect("t3"),
        owner: sub_plate.clone(),
        quantity: TerminalQuantitySpec::Dimensional(force_dims),
        shape: TerminalShape::Scalar,
        causality: TerminalCausality::Input,
        clock: clock.clone(),
        frame: frame.clone(),
    };
    let t_plate_flow = TerminalSpec {
        id: TerminalId::new("terminal/plate-flow").expect("t4"),
        owner: sub_plate.clone(),
        quantity: TerminalQuantitySpec::Dimensional(vel_dims),
        shape: TerminalShape::Scalar,
        causality: TerminalCausality::Output,
        clock: clock.clone(),
        frame,
    };

    let port_drive = PortSpec {
        id: PortId::new("port/drive-mount").expect("port drive"),
        owner: sub_drive.clone(),
        effort: t_drive_eff.id.clone(),
        flow: t_drive_flow.id.clone(),
        energy_role: PortEnergyRole::OutOfSubsystem,
    };
    let port_plate = PortSpec {
        id: PortId::new("port/plate-mount").expect("port plate"),
        owner: sub_plate.clone(),
        effort: t_plate_eff.id.clone(),
        flow: t_plate_flow.id.clone(),
        energy_role: PortEnergyRole::IntoSubsystem,
    };

    MachineGraphDraft {
        clocks: vec![ClockSpec {
            id: clock,
            clock: MachineClock::Continuous,
        }],
        subsystems: vec![
            SubsystemSpec {
                id: sub_drive,
                model: ModelRef::new("models/drive-module", nz(1), [model_tag; 32]).expect("m1"),
                bodies: vec![body_drive.clone()],
                surface_patches: Vec::new(),
                contact_features: Vec::new(),
                state_slots: vec![state_flux.clone()],
            },
            SubsystemSpec {
                id: sub_plate,
                model: ModelRef::new("models/cold-plate", nz(1), [model_tag ^ 0x33; 32])
                    .expect("m2"),
                bodies: vec![body_plate.clone()],
                surface_patches: vec![patch_footprint.clone(), patch_inlet],
                contact_features: Vec::new(),
                state_slots: vec![state_temp.clone()],
            },
        ],
        terminals: vec![
            t_drive_eff.clone(),
            t_drive_flow.clone(),
            t_plate_eff.clone(),
            t_plate_flow.clone(),
        ],
        ports: vec![port_drive.clone(), port_plate.clone()],
        relations: vec![
            RelationSpec {
                id: RelationId::new("relation/effort-to-plate").expect("r1"),
                source: t_drive_eff.id,
                target: t_plate_eff.id,
                mode: RelationMode::Stateful {
                    state_slot: state_temp,
                },
            },
            RelationSpec {
                id: RelationId::new("relation/flow-to-drive").expect("r2"),
                source: t_plate_flow.id,
                target: t_drive_flow.id,
                mode: RelationMode::Stateful {
                    state_slot: state_flux,
                },
            },
        ],
        materials: vec![
            MaterialBinding {
                target: MaterialTarget::Body(body_plate),
                material: MaterialCardRef::new("materials/al-6061-t6", nz(1), [0x61; 32])
                    .expect("mat1"),
            },
            MaterialBinding {
                target: MaterialTarget::SurfacePatch(patch_footprint),
                material: MaterialCardRef::new("materials/tim-grease", nz(1), [0x62; 32])
                    .expect("mat2"),
            },
        ],
        interfaces: vec![InterfaceBinding {
            id: InterfaceId::new("interface/drive-plate-mount").expect("iface"),
            negative: port_drive.id,
            positive: port_plate.id,
            interface: InterfaceCardRef::new("interfaces/bolted-tim", nz(1), [0x71; 32])
                .expect("icard"),
            orientation: InterfaceOrientation::Aligned,
        }],
    }
    .admit()
    .expect("cold-plate machine graph admits")
}

fn build_full_workflow(graph: &AdmittedMachineGraph, tag: &str) -> AdmittedMachineWorkflowV1 {
    let steps = MachineWorkflowStageV1::ORDERED
        .into_iter()
        .map(|stage| MachineWorkflowStepV1 {
            stage,
            artifact: test_artifact(
                &format!("workflow/{}", stage.name()),
                &format!("{}-{tag}", stage.name()),
            ),
        })
        .collect();
    MachineWorkflowDraftV1 {
        machine_graph_id: graph.identity(),
        steps,
    }
    .admit_against(graph)
    .expect("complete 10-stage workflow admits")
}

const FMI302_MODEL_XML: &[u8] = b"<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
<fmiModelDescription fmiVersion=\"3.0\" modelName=\"ExternalColdPlateFMU\" instantiationToken=\"e7-fmi-token-01\">\n\
  <CoSimulation modelIdentifier=\"ExternalColdPlateFMU\"/>\n\
</fmiModelDescription>\n";

fn run_e7_pipeline() -> (ContentHash, usize, usize, usize, usize, usize, usize) {
    let graph = build_cold_plate_machine_graph(0xA5);
    let workflow = build_full_workflow(&graph, "e7-run");
    assert_eq!(workflow.steps().len(), MACHINE_WORKFLOW_STAGE_COUNT_V1);

    // 1. Export admitted Machine graph + workflow to deterministic SSP 2.0 XML.
    let ssp_export = export_machine_graph_ssp20_v1(&graph, "ColdPlate Assembly <v1>", Some(&workflow))
        .expect("SSP 2.0 export succeeds");
    assert!(
        ssp20_export_preserves_machine_identity_v1(ssp_export.xml(), &graph, Some(&workflow)),
        "exported SSP 2.0 must preserve every Machine-IR and workflow identity"
    );
    let ssp_export_repeat =
        export_machine_graph_ssp20_v1(&graph, "ColdPlate Assembly <v1>", Some(&workflow))
            .expect("repeat SSP 2.0 export succeeds");
    assert_eq!(ssp_export.content_hash(), ssp_export_repeat.content_hash());
    assert_eq!(ssp_export.xml(), ssp_export_repeat.xml());

    // 2. Round-trip exported SSP 2.0 bytes back through quarantined preflight & admission.
    let ssp_draft = ForeignExecutionDraftV1 {
        machine_graph_id: graph.identity(),
        workflow_id: workflow.identity(),
        standard: InterchangeStandardV1::Ssp20,
        model_description: ssp_export
            .artifact_ref("interop/ssp20-roundtrip")
            .expect("ssp artifact ref"),
        adapter: test_artifact("external/ssp-adapter", "ssp-runner-v1"),
        isolation_receipt: test_artifact("external/isolation", "sandbox-ssp-01"),
        claimed_rank: ColorRank::Estimated,
        outputs: vec![ForeignOutputBindingV1 {
            name: "plate/temp-estimate".to_owned(),
            target: ForeignOutputTargetV1::StateSlot(
                StateSlotId::new("state/plate-temperature").expect("state id"),
            ),
            artifact: test_artifact("external/output", "ssp-plate-temp"),
        }],
    };
    let ssp_admitted = ssp_draft
        .preflight_model_description(ssp_export.xml_bytes())
        .expect("exported SSP 2.0 passes preflight")
        .admit_against(&workflow, &graph)
        .expect("round-trip SSP 2.0 admits in Estimated quarantine");
    assert_eq!(ssp_admitted.execution().evidence_rank(), ColorRank::Estimated);
    assert!(ssp_admitted.execution().estimated_dispersion().is_infinite());
    assert_eq!(
        ssp_admitted.execution().no_authority_policy(),
        FOREIGN_EXECUTION_NO_AUTHORITY_POLICY_V1
    );

    // 3. FMI 3.0.2 external model import + preflight + isolated Estimated admission.
    let fmi_draft = ForeignExecutionDraftV1 {
        machine_graph_id: graph.identity(),
        workflow_id: workflow.identity(),
        standard: InterchangeStandardV1::Fmi302,
        model_description: InteropArtifactRefV1::new(
            "external/fmi-model-description",
            nz(1),
            hash_bytes(FMI302_MODEL_XML),
        )
        .expect("fmi ref"),
        adapter: test_artifact("external/fmi-adapter", "fmi302-isolated-v1"),
        isolation_receipt: test_artifact("external/isolation", "sandbox-fmi-01"),
        claimed_rank: ColorRank::Estimated,
        outputs: vec![ForeignOutputBindingV1 {
            name: "plate/flow-estimate".to_owned(),
            target: ForeignOutputTargetV1::Terminal(
                TerminalId::new("terminal/plate-flow").expect("term id"),
            ),
            artifact: test_artifact("external/output", "fmi-plate-flow"),
        }],
    };
    let fmi_admitted = fmi_draft
        .preflight_model_description(FMI302_MODEL_XML)
        .expect("FMI 3.0.2 XML passes preflight")
        .admit_against(&workflow, &graph)
        .expect("FMI 3.0.2 admits strictly at Estimated");
    assert_eq!(fmi_admitted.execution().evidence_rank(), ColorRank::Estimated);

    // 4. CAD-vocabulary Row 3: topology-changing parameter sweep (genus 0 -> 1 -> 2)
    //    never orphans geometric-predicate BCs bound to durable SurfacePatchId + fs-scenario Bc.
    let patch_footprint =
        SurfacePatchId::new("surface/module-footprint").expect("patch footprint");
    let patch_inlet = SurfacePatchId::new("surface/inlet-port").expect("patch inlet");

    let scenario_bc_footprint = BoundaryCondition {
        region: patch_footprint.canonical_key().to_owned(),
        physics: Physics::Thermal,
        kind: BcKind::Neumann,
        value: None,
        compatibility: None,
        frame: 0,
    };
    let scenario_bc_inlet = BoundaryCondition {
        region: patch_inlet.canonical_key().to_owned(),
        physics: Physics::IncompressibleFlow,
        kind: BcKind::MassFlowInlet,
        value: None,
        compatibility: None,
        frame: 0,
    };

    let pred_footprint = RegionPredicateSpecV1 {
        surface_patch: patch_footprint.clone(),
        scenario_region: scenario_bc_footprint.region.clone(),
        // Top face z = 0.02 within module footprint [-0.04, 0.04] x [-0.03, 0.03]
        bounds: Aabb::new(
            Point3::new(-0.04, -0.03, 0.0195),
            Point3::new(0.04, 0.03, 0.0205),
        ),
        boundary_tolerance_m: 1.0e-3,
        normal_alignment: Some((Vec3::new(0.0, 0.0, 1.0), 0.9)),
        sample_grid: [13, 11, 3],
    };
    let pred_inlet = RegionPredicateSpecV1 {
        surface_patch: patch_inlet.clone(),
        scenario_region: scenario_bc_inlet.region.clone(),
        // Left inlet face x = -0.05
        bounds: Aabb::new(
            Point3::new(-0.0505, -0.02, 0.004),
            Point3::new(-0.0495, 0.02, 0.016),
        ),
        boundary_tolerance_m: 1.0e-3,
        normal_alignment: Some((Vec3::new(-1.0, 0.0, 0.0), 0.9)),
        sample_grid: [3, 9, 5],
    };

    let sweep_topologies: &[(&str, Vec<(f64, f64)>, f64)] = &[
        ("genus-0-solid", vec![], 0.0),
        ("genus-1-single-hole", vec![(0.0, 0.0)], 0.008),
        (
            "genus-2-split-face",
            vec![(-0.018, 0.0), (0.018, 0.0)],
            0.009,
        ),
    ];

    let mut topo_hashes = Vec::new();
    let mut topo_ok = 0usize;
    with_cx(false, |cx| {
        for (_label, holes, radius) in sweep_topologies {
            let chart = ParameterizedColdPlateChart::new(holes.clone(), *radius);
            let r_foot = evaluate_region_predicate_binding_v1(&graph, &chart, &pred_footprint, cx)
                .expect("footprint BC survives topology change");
            let r_inlet = evaluate_region_predicate_binding_v1(&graph, &chart, &pred_inlet, cx)
                .expect("inlet port BC survives topology change");
            assert_eq!(r_foot.machine_graph_id(), graph.identity());
            assert_eq!(r_foot.surface_patch(), &patch_footprint);
            assert_eq!(r_foot.scenario_region(), scenario_bc_footprint.region);
            assert!(r_foot.matched_samples() > 0);
            assert_eq!(r_inlet.surface_patch(), &patch_inlet);
            assert_eq!(r_inlet.scenario_region(), scenario_bc_inlet.region);
            assert!(r_inlet.matched_samples() > 0);
            topo_hashes.push(r_foot.content_hash());
            topo_hashes.push(r_inlet.content_hash());
            topo_ok += 1;
        }
    });

    // 5. FrankenScript VersionedProgram s-expr <-> JSON canonical round-trip.
    let program_src = "(study :name \"cold-plate-e7\" :seed 0x00E70001 :target 1.0e-3)";
    let parsed = sexpr::parse(program_src).expect("parse FrankenScript");
    let versioned = VersionedProgram::try_current(parsed).expect("version-bind FrankenScript");
    let json_text = versioned.print_json_checked().expect("print JSON");
    let sexpr_text = versioned.print_sexpr_checked().expect("print sexpr");
    let from_json = VersionedProgram::parse_json(&json_text).expect("parse JSON");
    let from_sexpr = VersionedProgram::parse_sexpr(&sexpr_text).expect("parse sexpr");
    assert_eq!(from_json.print_sexpr_checked().unwrap(), sexpr_text);
    assert_eq!(from_sexpr.print_json_checked().unwrap(), json_text);

    // 6. Hostile negative twin battery (8/8 deterministic refusals).
    let mut hostile_refused = 0usize;

    // H1: Quarantine-escape laundering attempt (FMU claiming Verified).
    let laundering_verified = ForeignExecutionDraftV1 {
        machine_graph_id: graph.identity(),
        workflow_id: workflow.identity(),
        standard: InterchangeStandardV1::Fmi302,
        model_description: InteropArtifactRefV1::new(
            "external/fmi-model-description",
            nz(1),
            hash_bytes(FMI302_MODEL_XML),
        )
        .unwrap(),
        adapter: test_artifact("external/fmi-adapter", "fmi302-isolated-v1"),
        isolation_receipt: test_artifact("external/isolation", "sandbox-fmi-01"),
        claimed_rank: ColorRank::Verified,
        outputs: vec![ForeignOutputBindingV1 {
            name: "plate/laundered".to_owned(),
            target: ForeignOutputTargetV1::Terminal(
                TerminalId::new("terminal/plate-flow").unwrap(),
            ),
            artifact: test_artifact("external/output", "laundered"),
        }],
    }
    .admit_against(&workflow, &graph);
    assert!(matches!(
        laundering_verified,
        Err(ForeignExecutionRefusalV1::EvidenceLaundering {
            claimed: ColorRank::Verified,
            maximum: ColorRank::Estimated
        })
    ));
    hostile_refused += 1;

    // H2: Quarantine-escape laundering attempt (claiming Validated).
    let laundering_validated = ForeignExecutionDraftV1 {
        machine_graph_id: graph.identity(),
        workflow_id: workflow.identity(),
        standard: InterchangeStandardV1::Ssp20,
        model_description: ssp_export.artifact_ref("interop/ssp20-roundtrip").unwrap(),
        adapter: test_artifact("external/ssp-adapter", "ssp-runner-v1"),
        isolation_receipt: test_artifact("external/isolation", "sandbox-ssp-01"),
        claimed_rank: ColorRank::Validated,
        outputs: vec![ForeignOutputBindingV1 {
            name: "plate/laundered-val".to_owned(),
            target: ForeignOutputTargetV1::StateSlot(
                StateSlotId::new("state/plate-temperature").unwrap(),
            ),
            artifact: test_artifact("external/output", "laundered-val"),
        }],
    }
    .admit_against(&workflow, &graph);
    assert!(matches!(
        laundering_validated,
        Err(ForeignExecutionRefusalV1::EvidenceLaundering {
            claimed: ColorRank::Validated,
            maximum: ColorRank::Estimated
        })
    ));
    hostile_refused += 1;

    // H3: Workflow out-of-order stage refusal with actionable diagnostic.
    let mut bad_steps: Vec<_> = MachineWorkflowStageV1::ORDERED
        .into_iter()
        .map(|stage| MachineWorkflowStepV1 {
            stage,
            artifact: test_artifact(&format!("workflow/{}", stage.name()), stage.name()),
        })
        .collect();
    bad_steps.swap(6, 7); // swap CalibrateTrainingData and ValidateHoldouts
    let wf_err = MachineWorkflowDraftV1 {
        machine_graph_id: graph.identity(),
        steps: bad_steps,
    }
    .admit_against(&graph)
    .expect_err("reordered workflow must refuse");
    assert_eq!(wf_err.code(), "MachineWorkflowStageOrder");
    assert!(!wf_err.fix().is_empty());
    hostile_refused += 1;

    // H4: DTD/ENTITY XML bomb injection refused at preflight.
    let dtd_xml = b"<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!DOCTYPE fmiModelDescription [<!ENTITY xxe \"boom\">]>\n<fmiModelDescription fmiVersion=\"3.0\" modelName=\"Bad\" instantiationToken=\"tok\"/>";
    let dtd_draft = ForeignExecutionDraftV1 {
        machine_graph_id: graph.identity(),
        workflow_id: workflow.identity(),
        standard: InterchangeStandardV1::Fmi302,
        model_description: InteropArtifactRefV1::new(
            "external/fmi-dtd",
            nz(1),
            hash_bytes(dtd_xml),
        )
        .unwrap(),
        adapter: test_artifact("external/fmi-adapter", "a"),
        isolation_receipt: test_artifact("external/isolation", "i"),
        claimed_rank: ColorRank::Estimated,
        outputs: vec![ForeignOutputBindingV1 {
            name: "plate/dtd".to_owned(),
            target: ForeignOutputTargetV1::Terminal(
                TerminalId::new("terminal/plate-flow").unwrap(),
            ),
            artifact: test_artifact("external/output", "o"),
        }],
    };
    assert!(matches!(
        dtd_draft.preflight_model_description(dtd_xml),
        Err(ModelDescriptionPreflightRefusalV1::ForbiddenDeclaration { .. })
    ));
    hostile_refused += 1;

    // H5: Tampered content hash refused at preflight.
    let mut tampered_bytes = ssp_export.xml_bytes().to_vec();
    tampered_bytes.push(b' ');
    let tamper_draft = ForeignExecutionDraftV1 {
        machine_graph_id: graph.identity(),
        workflow_id: workflow.identity(),
        standard: InterchangeStandardV1::Ssp20,
        model_description: ssp_export.artifact_ref("interop/ssp20-tamper").unwrap(),
        adapter: test_artifact("external/ssp-adapter", "a"),
        isolation_receipt: test_artifact("external/isolation", "i"),
        claimed_rank: ColorRank::Estimated,
        outputs: vec![ForeignOutputBindingV1 {
            name: "plate/tamper".to_owned(),
            target: ForeignOutputTargetV1::StateSlot(
                StateSlotId::new("state/plate-temperature").unwrap(),
            ),
            artifact: test_artifact("external/output", "o"),
        }],
    };
    assert!(matches!(
        tamper_draft.preflight_model_description(&tampered_bytes),
        Err(ModelDescriptionPreflightRefusalV1::ContentHashMismatch { .. })
    ));
    hostile_refused += 1;

    // H6: SSP export with empty name refused.
    assert!(matches!(
        export_machine_graph_ssp20_v1(&graph, "   ", Some(&workflow)),
        Err(Ssp20ExportRefusalV1::EmptySystemName)
    ));
    hostile_refused += 1;

    // H7: Orphaned geometric-predicate BC outside geometry refused fail-closed.
    let orphan_pred = RegionPredicateSpecV1 {
        surface_patch: patch_inlet,
        scenario_region: "surface/orphan-region".to_owned(),
        bounds: Aabb::new(
            Point3::new(1.0, 1.0, 1.0),
            Point3::new(1.1, 1.1, 1.1),
        ),
        boundary_tolerance_m: 1.0e-3,
        normal_alignment: None,
        sample_grid: [5, 5, 5],
    };
    with_cx(false, |cx| {
        let chart = ParameterizedColdPlateChart::new(vec![], 0.0);
        assert!(matches!(
            evaluate_region_predicate_binding_v1(&graph, &chart, &orphan_pred, cx),
            Err(RegionPredicateRefusalV1::OrphanedBoundaryCondition { .. })
        ));
    });
    hostile_refused += 1;

    // H8: Cooperative cancellation refuses cleanly.
    with_cx(true, |cx| {
        let chart = ParameterizedColdPlateChart::new(vec![], 0.0);
        assert!(matches!(
            evaluate_region_predicate_binding_v1(&graph, &chart, &pred_footprint, cx),
            Err(RegionPredicateRefusalV1::Cancelled)
        ));
    });
    hostile_refused += 1;

    // Combine all deterministic artifacts into one replay hash.
    let mut replay_buf = Vec::new();
    replay_buf.extend_from_slice(graph.identity().as_bytes());
    replay_buf.extend_from_slice(workflow.identity().as_bytes());
    replay_buf.extend_from_slice(ssp_export.content_hash().as_bytes());
    replay_buf.extend_from_slice(ssp_admitted.execution().identity().as_bytes());
    replay_buf.extend_from_slice(fmi_admitted.execution().identity().as_bytes());
    for h in &topo_hashes {
        replay_buf.extend_from_slice(h.as_bytes());
    }
    replay_buf.extend_from_slice(json_text.as_bytes());
    let replay_hash = hash_bytes(&replay_buf);

    (
        replay_hash,
        workflow.steps().len(),
        ssp_export.component_count(),
        ssp_export.connector_count(),
        ssp_export.connection_count(),
        topo_ok,
        hostile_refused,
    )
}

#[test]
fn e7_workflow_interop_end_to_end_gate() {
    let (h1, stages, comps, conns_port, conns_edge, topo_ok, hostile_refused) = run_e7_pipeline();
    let (h2, _, _, _, _, _, _) = run_e7_pipeline();
    let replay_exact = h1 == h2;
    assert!(replay_exact, "E7 workflow interop replay must be bit-exact");
    assert_eq!(stages, 10);
    assert_eq!(comps, 2);
    assert_eq!(conns_port, 4);
    assert_eq!(conns_edge, 2);
    assert_eq!(topo_ok, 3);
    assert_eq!(hostile_refused, 8);

    println!(
        "E7_WORKFLOW_INTEROP_OK stages={stages} ssp_components={comps} ssp_connectors={conns_port} ssp_connections={conns_edge} topo_sweep_ok={topo_ok}/3 hostile_refused={hostile_refused}/8 replay_exact={replay_exact}"
    );
}

#[test]
fn ssp20_export_hostile_refusals_and_workflow_graph_binding() {
    let graph_a = build_cold_plate_machine_graph(0x11);
    let graph_b = build_cold_plate_machine_graph(0x22);
    let wf_b = build_full_workflow(&graph_b, "other-graph");

    let err = export_machine_graph_ssp20_v1(&graph_a, "MismatchSystem", Some(&wf_b))
        .expect_err("workflow from graph_b must not export with graph_a");
    assert_eq!(err.code(), "Ssp20ExportWorkflowGraphMismatch");
    assert!(!err.fix().is_empty());

    let long_name = "x".repeat(MAX_SSP20_EXPORT_NAME_BYTES_V1 + 1);
    let err_len = export_machine_graph_ssp20_v1(&graph_a, &long_name, None)
        .expect_err("oversized system name must refuse");
    assert_eq!(err_len.code(), "Ssp20ExportSystemNameTooLong");

    let err_ctrl = export_machine_graph_ssp20_v1(&graph_a, "Bad\nName", None)
        .expect_err("control byte in system name must refuse");
    assert_eq!(err_ctrl.code(), "Ssp20ExportForbiddenNameByte");

    // Verify identity preservation detects tampered XML.
    let good = export_machine_graph_ssp20_v1(&graph_a, "ValidSystem", None).unwrap();
    assert!(ssp20_export_preserves_machine_identity_v1(good.xml(), &graph_a, None));
    assert!(!ssp20_export_preserves_machine_identity_v1(good.xml(), &graph_b, None));
}

#[test]
fn region_predicate_rejects_unknown_patch_and_invalid_parameters() {
    let graph = build_cold_plate_machine_graph(0x55);
    let chart = ParameterizedColdPlateChart::new(vec![], 0.0);
    let unknown_patch = SurfacePatchId::new("surface/nonexistent").unwrap();

    let bad_patch = RegionPredicateSpecV1 {
        surface_patch: unknown_patch,
        scenario_region: "surface/nonexistent".to_owned(),
        bounds: chart.support(),
        boundary_tolerance_m: 1.0e-3,
        normal_alignment: None,
        sample_grid: [3, 3, 3],
    };
    with_cx(false, |cx| {
        let err = evaluate_region_predicate_binding_v1(&graph, &chart, &bad_patch, cx)
            .expect_err("unknown patch refuses");
        assert_eq!(err.code(), "RegionPredicateUnknownSurfacePatch");
    });

    let known_patch = SurfacePatchId::new("surface/inlet-port").unwrap();
    let bad_tol = RegionPredicateSpecV1 {
        surface_patch: known_patch.clone(),
        scenario_region: "surface/inlet-port".to_owned(),
        bounds: chart.support(),
        boundary_tolerance_m: 0.0,
        normal_alignment: None,
        sample_grid: [3, 3, 3],
    };
    with_cx(false, |cx| {
        let err = evaluate_region_predicate_binding_v1(&graph, &chart, &bad_tol, cx)
            .expect_err("zero tolerance refuses");
        assert_eq!(err.code(), "RegionPredicateInvalidTolerance");
    });

    let bad_grid = RegionPredicateSpecV1 {
        surface_patch: known_patch,
        scenario_region: "surface/inlet-port".to_owned(),
        bounds: chart.support(),
        boundary_tolerance_m: 1.0e-3,
        normal_alignment: None,
        sample_grid: [100, 100, 100],
    };
    with_cx(false, |cx| {
        let err = evaluate_region_predicate_binding_v1(&graph, &chart, &bad_grid, cx)
            .expect_err("oversized sample grid refuses");
        assert_eq!(err.code(), "RegionPredicateInvalidSampleGrid");
    });
}
