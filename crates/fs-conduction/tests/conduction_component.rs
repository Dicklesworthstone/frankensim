//! The transient finite-element body on the composition kernel.
//!
//! `fs_conduction::component::ConductionBody` puts the backward-Euler owner
//! behind heat ports on named boundary patches. Here it passes the
//! conformance kit, a heater through the kernel steps it exactly as the
//! owner steps itself, and a lump joined to it through a conductance resolved
//! from a contact interface card meets the step condensed from the owner's
//! own responses and reaches the two bodies' shared equilibrium. A body whose
//! conductivity depends on temperature passes the same kit and heater on the
//! owner's Newton endpoint. Every body passes the stage-residual laws too,
//! and a loop of a lump and a body solved monolithically through them meets
//! the same loop by interface Newton. The state codec reads what it wrote, and the
//! identity a durable snapshot is bound to follows what fixes the body's
//! steps. Run with
//! `cargo test -p fs-conduction --features component --test conduction_component`.
#![cfg(feature = "component")]
// Exact float comparisons here assert bitwise agreement with the owner.
#![allow(clippy::float_cmp)]

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_conduction::component::{ConductionBody, PatchPort};
use fs_conduction::fixtures::{box_grid, on_box_face};
use fs_conduction::transient::VolumetricHeatCapacity;
use fs_conduction::transient::backward_euler::{
    ArealHeatCapacity, BackwardEuler, NonlinearStepConfig, StepConfig, SurfaceHeatCapacity,
};
use fs_conduction::{
    AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS, AREA_SPECIFIC_THERMAL_RESISTANCE_PROPERTY,
    ConductionError, ConductionMesh, ConductionProblem, ConductivityModel, ConductivityTable,
    InterfaceResistance, LinearConfig, ResistanceOrigin, ScalarField, SurfaceHeatConduction,
    ThermalBc, ThermalBoundary, ThermalBoundaryBuilder,
};
use fs_evidence::ValidityDomain;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::{
    ClaimSet, InterfaceSystemCard, InterpolationPolicy, MaterialStateId, PropertyClaim,
    PropertyKey, PropertyValue, Provenance, QueryPoint, SelectionPolicy, SurfaceSpec,
    SystemContext, UncertaintyModel,
};
use fs_ports::component::conformance::{
    Case, Observed, check_component, check_port_tangent, check_stage_residual,
};
use fs_ports::component::{Component, Proposal};
use fs_system::elements::{Conductance, HeatCapacity, Heater, SourceAccount, Waveform};
use fs_system::{BlockSolveMode, BlockSolverPolicy, SystemBuilder};

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed: 65,
            kernel_id: 1109,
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

/// A 30 x 20 x 20 mm block of 72 tetrahedra: steel-like `k` and `rho c`.
const LENGTH_M: f64 = 0.03;
const CONDUCTIVITY_W_M_K: f64 = 15.0;
const RHO_C_J_M3_K: f64 = 3.6e6;

/// The owner's step configuration. The Krylov tolerance is tight enough that
/// the solve's noise stays below the kernel's interface tolerance.
fn config() -> StepConfig {
    StepConfig {
        linear: LinearConfig {
            tolerance: 1.0e-13,
            max_iterations: 2000,
            restart: 20,
        },
        energy_tolerance_j: 1.0e-8,
    }
}

/// The owner's inputs, leaked: a body in a System lives as long as it does.
#[derive(Clone, Copy)]
struct Parts {
    mesh: &'static ConductionMesh,
    boundary: &'static ThermalBoundary,
    material: &'static ConductivityModel,
    source: &'static ScalarField,
}

fn leak<T>(value: T) -> &'static T {
    Box::leak(Box::new(value))
}

fn mesh() -> &'static ConductionMesh {
    let (complex, positions) = box_grid([3, 2, 2], [LENGTH_M, 0.02, 0.02]);
    leak(ConductionMesh::new(complex, positions).unwrap())
}

/// Two insulated end faces, `left` (x = 0) and `right` (x = L), and an
/// insulated remainder; each end has its own law.
fn boundary(mesh: &ConductionMesh, left: ThermalBc, right: ThermalBc) -> &'static ThermalBoundary {
    let length_m = mesh.positions().iter().map(|p| p[0]).fold(0.0, f64::max);
    leak(
        ThermalBoundaryBuilder::new(mesh)
            .region("left", |face| on_box_face(face.centroid[0], 0.0), left)
            .unwrap()
            .region(
                "right",
                |face| on_box_face(face.centroid[0], length_m),
                right,
            )
            .unwrap()
            .adiabatic_remainder()
            .finish()
            .unwrap(),
    )
}

fn parts() -> Parts {
    let mesh = mesh();
    Parts {
        mesh,
        boundary: boundary(mesh, ThermalBc::adiabatic(), ThermalBc::adiabatic()),
        material: leak(ConductivityModel::isotropic_declared(CONDUCTIVITY_W_M_K).unwrap()),
        source: leak(ScalarField::Uniform(0.0)),
    }
}

fn problem(parts: Parts) -> ConductionProblem<'static> {
    ConductionProblem {
        mesh: parts.mesh,
        boundary: parts.boundary,
        material: parts.material,
        element_materials: None,
        source: parts.source,
    }
}

fn solver(cx: &Cx<'_>, mesh: &'static ConductionMesh) -> BackwardEuler<'static> {
    BackwardEuler::uniform(
        cx,
        mesh,
        VolumetricHeatCapacity::declared(RHO_C_J_M3_K).unwrap(),
    )
    .unwrap()
}

fn try_body(
    cx: &Cx<'_>,
    parts: Parts,
    ports: &[&str],
) -> Result<ConductionBody<'static>, ConductionError> {
    let ports: Vec<PatchPort<'_>> = ports.iter().map(|&name| PatchPort::Mean(name)).collect();
    ConductionBody::new(solver(cx, parts.mesh), problem(parts), &ports, config())
}

fn body(cx: &Cx<'_>, parts: Parts, ports: &[&str]) -> ConductionBody<'static> {
    try_body(cx, parts, ports).unwrap()
}

/// 300 K at the left end rising to 360 K at the right.
fn initial(parts: Parts) -> Vec<f64> {
    parts
        .mesh
        .positions()
        .iter()
        .map(|p| 300.0 + 2000.0 * p[0])
        .collect()
}

/// One step of the body as a Component, returning the end field and the
/// ports' temperatures.
fn step(
    body: &ConductionBody<'_>,
    old: &Vec<f64>,
    dt_s: f64,
    heat_w: &[f64],
    cx: &Cx<'_>,
) -> (Vec<f64>, Vec<f64>) {
    let mut new = Vec::new();
    let mut means = vec![0.0; heat_w.len()];
    let proposal = body
        .propose(old, dt_s, heat_w, &mut new, &mut means, cx)
        .unwrap();
    assert!(matches!(proposal, Proposal::Step(_)));
    (new, means)
}

fn largest_gap(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

/// Claim, declared before its first run, of the stage residual in this test
/// and in the trace and k(T) tests: at the step's own end field it passes
/// the kit's `StageResidual` laws, vanishing within 1e-8 J and differentiated
/// within 1e-6 relative.
#[test]
fn the_body_conforms_and_its_tangent_is_the_derivative_of_its_step() {
    with_cx(|cx| {
        let parts = parts();
        let body = body(cx, parts, &["left", "right"]);
        let old = initial(parts);
        let stale = vec![1000.0; old.len()];
        let capacity_j_k = body.stored_energy_j(&vec![1.0; old.len()]).unwrap();
        // The declared rho c over the block's volume, to rounding.
        let volume_m3 = LENGTH_M * 0.02 * 0.02;
        assert!((capacity_j_k - RHO_C_J_M3_K * volume_m3).abs() <= 1.0e-12 * capacity_j_k);
        for (dt_s, heat_w) in [
            (0.5, [12.0, -3.0]),
            (2.0, [0.0, 0.0]),
            (10.0, [-40.0, 25.0]),
            (1.0e-3, [5.0, 5.0]),
            (4.0, [30.0, -30.0]),
        ] {
            let case = Case {
                state: &old,
                stale: &stale,
                dt_s,
                inputs: &heat_w,
            };
            let observed = check_component(&body, &case, cx)
                .unwrap_or_else(|failure| panic!("{dt_s} s, {heat_w:?} W: {failure}"));
            let Observed::Stepped {
                receipt,
                audit,
                outputs,
            } = observed
            else {
                panic!("{dt_s} s, {heat_w:?} W: the body asked for a shorter step");
            };
            // All the heat that came in is stored: backward Euler with
            // Neumann data conserves 1ᵀ C T to its solve and rounding.
            let heat_j = dt_s * (heat_w[0] + heat_w[1]);
            assert!(
                receipt.numerical_loss_j.abs() <= 1.0e-9 * (1.0 + heat_j.abs()),
                "{dt_s} s, {heat_w:?} W: {receipt:?}"
            );
            assert!((audit.port_energy_in_j - heat_j).abs() <= 1.0e-12 * (1.0 + heat_j.abs()));
            // Insulated, the field relaxes: the cold end warms, the hot end cools.
            if heat_w == [0.0, 0.0] {
                assert!(outputs[0] > 300.0 && outputs[1] < 360.0, "{outputs:?}");
            }
            // The kit differences at a step of cbrt(eps) of the largest input,
            // and the patch temperatures are rounded at eps of 400 K: below
            // that the difference cannot see the slope (at 1 ms it is 1e-4 K/W).
            let difference_step_w =
                heat_w.iter().fold(1.0_f64, |m, q| m.max(q.abs())) * f64::EPSILON.cbrt();
            let floor_k_w = 8.0 * f64::EPSILON * 400.0 / difference_step_w;
            check_port_tangent(&body, &case, 1.0e-6, floor_k_w, cx)
                .unwrap_or_else(|failure| panic!("tangent at {dt_s} s, {heat_w:?} W: {failure}"));
            let (end, _) = step(&body, &old, dt_s, &heat_w, cx);
            check_stage_residual(&body, &case, &end, 1.0e-6, 1.0e-8, cx)
                .unwrap_or_else(|failure| panic!("stage at {dt_s} s, {heat_w:?} W: {failure}"));
        }
        // Equal heat in and out stores nothing: the field only relaxes.
        let (end, _) = step(&body, &old, 4.0, &[30.0, -30.0], cx);
        let stored = body.stored_energy_j(&end).unwrap() - body.stored_energy_j(&old).unwrap();
        assert!(
            stored.abs() <= 1.0e-9 * body.stored_energy_j(&old).unwrap(),
            "{stored} J"
        );
    });
}

/// Integrate the P1 endpoint itself, independently of its heat-capacity matrix.
fn volume_mean(mesh: &ConductionMesh, field: &[f64]) -> f64 {
    mesh.complex()
        .tets
        .iter()
        .enumerate()
        .map(|(element, vertices)| {
            mesh.element_volume(element) * vertices.iter().map(|&v| field[v as usize]).sum::<f64>()
                / 4.0
        })
        .sum::<f64>()
        / mesh.total_volume()
}

/// An insulated uniform body gains Q dt / (rho c V) kelvin everywhere. The
/// scalar input is total watts, and the output is the END volume temperature.
#[test]
fn a_volume_port_heats_and_cools_an_insulated_body_by_its_total_power() {
    with_cx(|cx| {
        let parts = parts();
        let body = body_of(
            cx,
            parts,
            RHO_C_J_M3_K,
            &[PatchPort::Volume("bulk")],
            converged(),
        );
        assert_eq!(body.patch_area_m2(0), 0.0);
        assert!(body.trace_vertices(0).is_none());
        let old = vec![300.0; parts.mesh.vertex_count()];
        let stale = vec![900.0; old.len()];
        for (dt_s, power_w) in [(0.5, 12.0), (3.0, -9.0)] {
            let inputs = [power_w];
            let case = Case {
                state: &old,
                stale: &stale,
                dt_s,
                inputs: &inputs,
            };
            let Observed::Stepped { receipt, audit, .. } =
                check_component(&body, &case, cx).unwrap()
            else {
                panic!("uniform volume heating requested a shorter step");
            };
            let heat_j = power_w * dt_s;
            assert!((audit.port_energy_in_j - heat_j).abs() < 1.0e-12);
            assert!((receipt.stored_change_j - heat_j).abs() < 1.0e-8);
            let expected = 300.0 + heat_j / (RHO_C_J_M3_K * parts.mesh.total_volume());
            let (end, outputs) = step(&body, &old, dt_s, &inputs, cx);
            assert!(end.iter().all(|t| (t - expected).abs() < 1.0e-9));
            assert!((outputs[0] - expected).abs() < 1.0e-9);
            let floor = 8.0 * f64::EPSILON * 400.0 / (power_w.abs() * f64::EPSILON.cbrt());
            check_port_tangent(&body, &case, 1.0e-6, floor, cx).unwrap();
            check_stage_residual(&body, &case, &end, 1.0e-6, 1.0e-8, cx).unwrap();
        }
    });
}

/// Two independently named volume sources sum physically while a boundary
/// port removes heat. The native source and Neumann accounts remain distinct.
#[test]
fn volume_and_boundary_ports_match_native_sources_and_close_the_total_energy() {
    with_cx(|cx| {
        let parts = parts();
        let body = body_of(
            cx,
            parts,
            RHO_C_J_M3_K,
            &[
                PatchPort::Volume("chip"),
                PatchPort::Mean("left"),
                PatchPort::Volume("board"),
            ],
            converged(),
        );
        let inputs = [18.0, -7.0, 4.0];
        let dt_s = 2.0;
        let old = initial(parts);
        let (end, outputs) = step(&body, &old, dt_s, &inputs, cx);
        let generation_w = inputs[0] + inputs[2];
        let heated = Parts {
            boundary: boundary(
                parts.mesh,
                ThermalBc::neumann(-inputs[1] / body.patch_area_m2(1)).unwrap(),
                ThermalBc::adiabatic(),
            ),
            source: leak(ScalarField::Uniform(
                generation_w / parts.mesh.total_volume(),
            )),
            ..parts
        };
        let native = solver(cx, parts.mesh)
            .advance(cx, problem(heated), None, &old, dt_s, converged())
            .unwrap();
        assert!(largest_gap(&end, &native.temperature) < 1.0e-9);
        assert!((native.source_w - generation_w).abs() < 1.0e-12);
        assert!((native.neumann_out_w + inputs[1]).abs() < 1.0e-12);
        let heat_j = dt_s * inputs.iter().sum::<f64>();
        assert!((native.stored_energy_change_j - heat_j).abs() < 1.0e-8);
        assert!((outputs[0] - volume_mean(parts.mesh, &end)).abs() < 1.0e-10);
        assert_eq!(outputs[0].to_bits(), outputs[2].to_bits());

        let stale = vec![900.0; old.len()];
        let case = Case {
            state: &old,
            stale: &stale,
            dt_s,
            inputs: &inputs,
        };
        let Observed::Stepped { receipt, audit, .. } = check_component(&body, &case, cx).unwrap()
        else {
            panic!("mixed source heating requested a shorter step");
        };
        assert!((audit.port_energy_in_j - heat_j).abs() < 1.0e-12);
        assert!((receipt.stored_change_j - heat_j).abs() < 1.0e-8);
        let floor = 8.0 * f64::EPSILON * 400.0 / (18.0 * f64::EPSILON.cbrt());
        check_port_tangent(&body, &case, 1.0e-6, floor, cx).unwrap();
        check_stage_residual(&body, &case, &end, 1.0e-6, 1.0e-8, cx).unwrap();
    });
}

/// A spatially varying capacity must not turn uniform watts per volume into
/// capacity-weighted heating, or turn the returned temperature into an energy
/// average. Compare the full nonlinear field with the existing source owner.
#[test]
fn nonlinear_volume_heating_uses_geometry_even_with_heterogeneous_capacity() {
    with_cx(|cx| {
        let parts = dependent_parts();
        let capacities: Vec<_> = parts
            .mesh
            .complex()
            .tets
            .iter()
            .map(|vertices| {
                let mean_x = vertices
                    .iter()
                    .map(|&v| parts.mesh.positions()[v as usize][0])
                    .sum::<f64>()
                    / 4.0;
                VolumetricHeatCapacity::declared(RHO_C_J_M3_K * (1.0 + 2.0 * mean_x / LENGTH_M))
                    .unwrap()
            })
            .collect();
        let prepare = || BackwardEuler::per_element(cx, parts.mesh, &capacities).unwrap();
        let body = ConductionBody::temperature_dependent(
            prepare(),
            problem(parts),
            &[PatchPort::Volume("bulk"), PatchPort::Mean("right")],
            converged(),
            newton(),
        )
        .unwrap();
        let inputs = [11.0, -4.0];
        let dt_s = 1.5;
        let old = initial(parts);
        let heated = Parts {
            boundary: boundary(
                parts.mesh,
                ThermalBc::adiabatic(),
                ThermalBc::neumann(-inputs[1] / body.patch_area_m2(1)).unwrap(),
            ),
            source: leak(ScalarField::Uniform(inputs[0] / parts.mesh.total_volume())),
            ..parts
        };
        let native = prepare()
            .advance_nonlinear(cx, problem(heated), None, &old, dt_s, converged(), newton())
            .unwrap();
        let (end, outputs) = step(&body, &old, dt_s, &inputs, cx);
        assert!(native.nonlinear_iterations > 0);
        assert!(largest_gap(&end, &native.step.temperature) < 1.0e-9);
        assert!((native.step.source_w - inputs[0]).abs() < 1.0e-12);
        assert!((native.step.neumann_out_w + inputs[1]).abs() < 1.0e-12);
        let heat_j = dt_s * inputs.iter().sum::<f64>();
        assert!((native.step.stored_energy_change_j - heat_j).abs() < 1.0e-8);
        assert!((outputs[0] - volume_mean(parts.mesh, &end)).abs() < 1.0e-10);
        let energy_mean = body.stored_energy_j(&end).unwrap()
            / body.stored_energy_j(&vec![1.0; end.len()]).unwrap();
        assert!((outputs[0] - energy_mean).abs() > 0.1);

        let stale = vec![400.0; old.len()];
        let case = Case {
            state: &old,
            stale: &stale,
            dt_s,
            inputs: &inputs,
        };
        check_component(&body, &case, cx).unwrap();
        let floor = (8.0 * f64::EPSILON * 400.0 + 1.0e-9) / (11.0 * f64::EPSILON.cbrt());
        check_port_tangent(&body, &case, 1.0e-6, floor, cx).unwrap();
        check_stage_residual(&body, &case, &end, 1.0e-6, 1.0e-8, cx).unwrap();
    });
}

/// Port kind is part of restart identity even when its name is unchanged.
/// Rejected input leaves the candidate untouched and cannot affect a replay.
#[test]
fn volume_port_identity_snapshots_and_refusals_preserve_replay() {
    with_cx(|cx| {
        let parts = parts();
        let build = |port| body_of(cx, parts, RHO_C_J_M3_K, &[port], converged());
        let body = build(PatchPort::Volume("left"));
        assert_eq!(identity(&body), identity(&build(PatchPort::Volume("left"))));
        assert_ne!(identity(&body), identity(&build(PatchPort::Mean("left"))));
        assert_ne!(identity(&body), identity(&build(PatchPort::Volume("bulk"))));
        assert!(
            ConductionBody::new(
                solver(cx, parts.mesh),
                problem(parts),
                &[PatchPort::Volume("left"), PatchPort::Mean("left")],
                config(),
            )
            .is_err()
        );
        // A source outside the declared port must still be refused.
        let hidden_source = Parts {
            source: leak(ScalarField::Uniform(1.0)),
            ..parts
        };
        assert!(
            ConductionBody::new(
                solver(cx, parts.mesh),
                problem(hidden_source),
                &[PatchPort::Volume("bulk")],
                config(),
            )
            .is_err()
        );

        let old = initial(parts);
        let (end, _) = step(&body, &old, 0.5, &[12.0], cx);
        let mut words = Vec::new();
        assert!(body.encode_state(&end, &mut words));
        let restored = body.decode_state(&words).unwrap();
        assert_eq!(restored, end);
        let expected = step(&body, &end, 0.5, &[-3.0], cx);
        let mut candidate = vec![777.0; old.len()];
        let untouched = candidate.clone();
        let mut outputs = [888.0];
        assert!(
            body.propose(
                &restored,
                0.5,
                &[f64::NAN],
                &mut candidate,
                &mut outputs,
                cx
            )
            .is_err()
        );
        assert_eq!(candidate, untouched);
        assert_eq!(outputs, [888.0]);
        assert_eq!(step(&body, &restored, 0.5, &[-3.0], cx), expected);
    });
}

/// A trace port hands the body one load per vertex of its patch. Given the
/// consistent loads of a uniform flux, `A_f / 3` of each face's share on each
/// of its vertices, it is the mean port's step: the claim, declared before
/// the first run, is that the two end fields agree within 1e-9 K.
#[test]
fn a_trace_port_conforms_and_steps_the_body_as_the_mean_port_under_a_uniform_flux() {
    with_cx(|cx| {
        let parts = parts();
        let ports = [PatchPort::Trace("left"), PatchPort::Mean("right")];
        let traced =
            ConductionBody::new(solver(cx, parts.mesh), problem(parts), &ports, config()).unwrap();
        let vertices = traced.trace_vertices(0).unwrap().to_vec();
        assert!(traced.trace_vertices(1).is_none());
        // The left end of the 3 x 2 x 2 grid: nine vertices, in ascending order, all at x = 0.
        assert_eq!(vertices.len(), 9);
        assert!(vertices.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(
            vertices
                .iter()
                .all(|&v| parts.mesh.positions()[v][0] == 0.0)
        );
        let old = initial(parts);
        let stale = vec![1000.0; old.len()];
        // The consistent loads of one watt spread uniformly over the left end.
        let area_m2 = traced.patch_area_m2(0);
        let mut uniform = [0.0; 9];
        for face in parts.mesh.boundary() {
            if on_box_face(face.centroid[0], 0.0) {
                for vertex in face.vertices {
                    let point = vertices.binary_search(&(vertex as usize)).unwrap();
                    uniform[point] += face.area / 3.0 / area_m2;
                }
            }
        }
        assert!((uniform.iter().sum::<f64>() - 1.0).abs() <= 8.0 * f64::EPSILON);
        let meaned = body(cx, parts, &["left", "right"]);
        for (dt_s, left_w, right_w) in [(0.5, 12.0, -3.0), (4.0, -40.0, 25.0)] {
            let mut inputs: Vec<f64> = uniform.iter().map(|share| share * left_w).collect();
            inputs.push(right_w);
            let (end, readings) = step(&traced, &old, dt_s, &inputs, cx);
            let (expected, means) = step(&meaned, &old, dt_s, &[left_w, right_w], cx);
            let gap_k = largest_gap(&end, &expected);
            eprintln!("{dt_s} s, {left_w} W: trace against mean port, largest gap {gap_k:e} K");
            assert!(gap_k <= 1.0e-9, "{dt_s} s: {gap_k} K");
            // A trace port returns the end temperature at each of its points.
            for (reading, &vertex) in readings.iter().zip(&vertices) {
                assert_eq!(reading.to_bits(), end[vertex].to_bits());
            }
            assert!((readings[9] - means[1]).abs() <= 1.0e-9);
            // Loads that are not a uniform flux: the kit's laws and the tangent.
            for (point, load) in inputs[..9].iter_mut().enumerate() {
                *load += 0.3 * left_w * (point as f64 - 4.0) / 9.0;
            }
            let case = Case {
                state: &old,
                stale: &stale,
                dt_s,
                inputs: &inputs,
            };
            let observed = check_component(&traced, &case, cx)
                .unwrap_or_else(|failure| panic!("{dt_s} s: {failure}"));
            let Observed::Stepped { receipt, audit, .. } = observed else {
                panic!("{dt_s} s: the body asked for a shorter step");
            };
            let heat_j = dt_s * inputs.iter().sum::<f64>();
            assert!(receipt.numerical_loss_j.abs() <= 1.0e-9 * (1.0 + heat_j.abs()));
            assert!((audit.port_energy_in_j - heat_j).abs() <= 1.0e-12 * (1.0 + heat_j.abs()));
            let difference_step_w =
                inputs.iter().fold(1.0_f64, |m, q| m.max(q.abs())) * f64::EPSILON.cbrt();
            let floor_k_w = 8.0 * f64::EPSILON * 400.0 / difference_step_w;
            check_port_tangent(&traced, &case, 1.0e-6, floor_k_w, cx)
                .unwrap_or_else(|failure| panic!("tangent at {dt_s} s: {failure}"));
            let (end, _) = step(&traced, &old, dt_s, &inputs, cx);
            check_stage_residual(&traced, &case, &end, 1.0e-6, 1.0e-8, cx)
                .unwrap_or_else(|failure| panic!("stage at {dt_s} s: {failure}"));
        }
    });
}

#[test]
fn a_heater_through_the_kernel_steps_the_body_as_the_owner_does() {
    const POWER_W: f64 = 20.0;
    const DT_S: f64 = 0.5;
    with_cx(|cx| {
        let parts = parts();
        let mut builder = SystemBuilder::new();
        let node = builder
            .add_with_tangent("body", body(cx, parts, &["left"]), initial(parts))
            .unwrap();
        let heater = builder
            .add_with_tangent(
                "heater",
                Heater::new(Waveform::constant(POWER_W).unwrap()).unwrap(),
                SourceAccount::default(),
            )
            .unwrap();
        let heat = builder.port(heater, "heat").unwrap();
        builder
            .bond(builder.port(node, "left").unwrap(), heat)
            .unwrap();
        let mut system = builder.seal().unwrap();
        // The bond is a loop, so the heater's temperature input needs a
        // starting value.
        assert!(system.guess(heat, &[300.0]));

        // The owner driven directly: its left end prescribes the flux -P / A.
        let area_m2 = body(cx, parts, &["left"]).patch_area_m2(0);
        let heated = Parts {
            boundary: boundary(
                parts.mesh,
                ThermalBc::neumann(-POWER_W / area_m2).unwrap(),
                ThermalBc::adiabatic(),
            ),
            ..parts
        };
        let owner = solver(cx, parts.mesh);
        let mut field = initial(parts);
        let start_j = body(cx, parts, &["left"]).stored_energy_j(&field).unwrap();
        for index in 0..8 {
            system.step(DT_S, cx).unwrap();
            field = owner
                .advance(cx, problem(heated), None, &field, DT_S, config())
                .unwrap()
                .temperature;
            let kernel = system.state::<Vec<f64>>(node).unwrap();
            assert!(
                kernel
                    .iter()
                    .zip(&field)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "step {index}: the kernel's body differs from the owner by {} K",
                largest_gap(kernel, &field)
            );
        }
        // The heater's 80 J are in the body and the window closes.
        let stored_j = body(cx, parts, &["left"]).stored_energy_j(&field).unwrap() - start_j;
        assert!(
            (stored_j - 8.0 * DT_S * POWER_W).abs() <= 1.0e-9 * start_j,
            "{stored_j} J"
        );
        let ledger = system.ledger();
        assert!(
            ledger.energy_residual_j().abs() <= 1.0e-9 * start_j,
            "{}",
            ledger.energy_residual_j()
        );
        // The heater dissipates its power at the body's patch temperature.
        assert!(ledger.entropy_generated_j_per_k() > 0.0);
    });
}

/// The declared contact between the lump and the body's left patch: one
/// area-specific resistance claim on an ordered interface card.
const CONTACT_M2_K_W: f64 = 8.0e-4;

fn contact_card() -> InterfaceSystemCard {
    let surface = |chemistry: &str, texture_frame: &str| SurfaceSpec {
        material: MaterialStateId {
            chemistry: chemistry.to_string(),
            phase: "solid".to_string(),
            process: "as-fixtured".to_string(),
            revision: 0,
        },
        texture_frame: texture_frame.to_string(),
    };
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new(
                AREA_SPECIFIC_THERMAL_RESISTANCE_PROPERTY,
                AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS,
            ),
            value: PropertyValue::Scalar {
                value: CONTACT_M2_K_W,
                dims: AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS,
            },
            validity: ValidityDomain::unconstrained(),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            observations: Vec::new(),
            provenance: Provenance {
                source: "conduction_component lump-to-body declared contact fixture".to_string(),
                license: "internal-test-use".to_string(),
                artifact: None,
            },
        })
        .unwrap();
    InterfaceSystemCard::assemble(
        surface("lump", "interface-normal-plus-x"),
        surface("body", "interface-normal-minus-x"),
        SystemContext {
            medium: "dry".to_string(),
            third_body: Some("declared-contact-layer".to_string()),
            environment: "vacuum".to_string(),
            history: "unaged".to_string(),
        },
        claims,
        Vec::new(),
    )
    .unwrap()
}

/// The wall's conductance from the card: the resolved claim, its receipt
/// replayed against the card, one series term `R'' / A` over the patch whose
/// origin cites the card and that receipt.
fn card_wall_w_k(area_m2: f64) -> f64 {
    let card = contact_card();
    let contact = InterfaceResistance::from_card(
        "lump-body",
        &card,
        &QueryPoint::new(),
        SelectionPolicy::SingleClaimOnly,
    )
    .unwrap();
    card.claims().verify_receipt(contact.receipt()).unwrap();
    assert_eq!(contact.value_m2_k_per_w(), CONTACT_M2_K_W);
    let term = contact.term_for_area("lump-body", area_m2).unwrap();
    let ResistanceOrigin::InterfaceCard {
        card_identity,
        receipt,
    } = term.origin()
    else {
        panic!("the term cites {:?}, not the card", term.origin());
    };
    assert_eq!(*card_identity, card.content_hash());
    assert_eq!(receipt, contact.receipt());
    1.0 / term.value_k_per_w()
}

#[test]
fn a_lump_through_a_card_contact_meets_the_condensed_step_and_the_shared_equilibrium() {
    const LUMP_J_K: f64 = 20.0;
    const LUMP_START_K: f64 = 420.0;
    const DT_S: f64 = 2.0;
    const REFERENCE_W: f64 = 10.0;
    // 3000 s: some fifty times the slowest joint mode (about 60 s).
    const STEPS: usize = 1500;
    with_cx(|cx| {
        let parts = parts();
        // The owner's own responses, read through an unconnected copy.
        let probe = body(cx, parts, &["left"]);
        // 8e-4 m^2 K/W over the 20 x 20 mm patch: 0.5 W/K.
        let wall_w_k = card_wall_w_k(probe.patch_area_m2(0));
        assert!((wall_w_k - 0.5).abs() <= 1.0e-12, "{wall_w_k} W/K");
        let mut builder = SystemBuilder::new();
        let node = builder
            .add_with_tangent("body", body(cx, parts, &["left"]), initial(parts))
            .unwrap();
        let lump = builder
            .add_with_tangent("lump", HeatCapacity::new(LUMP_J_K).unwrap(), LUMP_START_K)
            .unwrap();
        let wall = builder
            .add_with_tangent("wall", Conductance::new(wall_w_k).unwrap(), ())
            .unwrap();
        let (a, b) = (
            builder.port(wall, "a").unwrap(),
            builder.port(wall, "b").unwrap(),
        );
        builder
            .bond(builder.port(lump, "heat").unwrap(), a)
            .unwrap();
        builder
            .bond(b, builder.port(node, "left").unwrap())
            .unwrap();
        let mut system = builder.seal().unwrap();
        assert!(system.guess(a, &[LUMP_START_K]));
        assert!(system.guess(b, &[300.0]));

        let body_j_k = probe
            .stored_energy_j(&vec![1.0; parts.mesh.vertex_count()])
            .unwrap();
        let start = initial(parts);
        let start_j = LUMP_J_K * LUMP_START_K + probe.stored_energy_j(&start).unwrap();
        let equilibrium_k = start_j / (LUMP_J_K + body_j_k);
        let mut worst_k = 0.0_f64;
        for index in 0..STEPS {
            let lump_k = *system.state::<f64>(lump).unwrap();
            let field = system.state::<Vec<f64>>(node).unwrap().clone();
            // The body's patch temperature is affine in its heat: T = a + r Q
            // from two owner steps. The lump's is its mean over the step,
            // T_L - dt Q / (2 C_L), so the wall's heat Q = G (T_L - T) is
            // Q = G (T_L - a) / (1 + G (dt / (2 C_L) + r)).
            let (_, at_zero) = step(&probe, &field, DT_S, &[0.0], cx);
            let (_, at_reference) = step(&probe, &field, DT_S, &[REFERENCE_W], cx);
            let slope_k_w = (at_reference[0] - at_zero[0]) / REFERENCE_W;
            let heat_w = wall_w_k * (lump_k - at_zero[0])
                / (1.0 + wall_w_k * (0.5 * DT_S / LUMP_J_K + slope_k_w));
            let (expected, _) = step(&probe, &field, DT_S, &[heat_w], cx);

            system.step(DT_S, cx).unwrap();
            let lump_gap =
                (*system.state::<f64>(lump).unwrap() - (lump_k - DT_S * heat_w / LUMP_J_K)).abs();
            let body_gap = largest_gap(system.state::<Vec<f64>>(node).unwrap(), &expected);
            worst_k = worst_k.max(lump_gap).max(body_gap);
            assert!(
                lump_gap <= 1.0e-10 && body_gap <= 1.0e-10,
                "step {index}: {lump_gap} K, {body_gap} K"
            );
        }
        // Closed: the two bodies hold the energy they started with, and both
        // reach the temperature that shares it.
        let lump_k = *system.state::<f64>(lump).unwrap();
        let field = system.state::<Vec<f64>>(node).unwrap();
        let end_j = LUMP_J_K * lump_k + probe.stored_energy_j(field).unwrap();
        assert!(
            (end_j - start_j).abs() <= 1.0e-9 * start_j,
            "{} J",
            end_j - start_j
        );
        assert!(
            (lump_k - equilibrium_k).abs() <= 1.0e-10,
            "lump {lump_k} K, shared {equilibrium_k} K"
        );
        let spread = field
            .iter()
            .map(|t| (t - equilibrium_k).abs())
            .fold(0.0, f64::max);
        assert!(spread <= 1.0e-10, "body {spread} K from {equilibrium_k} K");
        assert!(system.ledger().energy_residual_j().abs() <= 1.0e-9 * start_j);
        eprintln!(
            "condensed step: largest gap {worst_k:e} K over {STEPS} steps; lump {lump_k} K, body within {spread:e} K of the shared {equilibrium_k} K"
        );
    });
}

/// Claims, declared before the first run: with every node offering its
/// stage residual, the kernel's default policy solves the loop of the lump,
/// the card wall and the body monolithically. Over 100 steps of 2 s the
/// body's field and the lump stay within 1e-9 K of the same loop solved by
/// interface Newton, and on every step the body's monolithic receipt books
/// the entropy its own `propose` books at the converged port heat within
/// 1e-9 relative.
#[test]
fn a_monolithic_solve_of_the_lump_loop_meets_interface_newton_and_the_owner_receipt() {
    const DT_S: f64 = 2.0;
    with_cx(|cx| {
        let parts = parts();
        let probe = body(cx, parts, &["left"]);
        let wall_w_k = card_wall_w_k(probe.patch_area_m2(0));
        let build = || {
            let mut builder = SystemBuilder::new();
            let body = body(cx, parts, &["left"]);
            let node = builder
                .add_with_tangent_and_stage_residual("body", body, initial(parts))
                .unwrap();
            let capacity = HeatCapacity::new(20.0).unwrap();
            let lump = builder
                .add_with_tangent_and_stage_residual("lump", capacity, 420.0)
                .unwrap();
            let conductance = Conductance::new(wall_w_k).unwrap();
            let wall = builder
                .add_with_tangent_and_stage_residual("wall", conductance, ())
                .unwrap();
            let (a, b) = (
                builder.port(wall, "a").unwrap(),
                builder.port(wall, "b").unwrap(),
            );
            builder
                .bond(builder.port(lump, "heat").unwrap(), a)
                .unwrap();
            let left = builder.port(node, "left").unwrap();
            builder.bond(b, left).unwrap();
            let mut system = builder.seal().unwrap();
            assert!(system.guess(a, &[420.0]) && system.guess(b, &[300.0]));
            (system, node, lump, left)
        };
        let (mut monolithic, node, lump, left) = build();
        let (mut interface, ..) = build();
        interface.set_solver_policy(BlockSolverPolicy::InterfaceNewton);
        assert_eq!(
            monolithic.block_modes(),
            [BlockSolveMode::MonolithicNewtonKrylov]
        );
        assert_eq!(interface.block_modes(), [BlockSolveMode::InterfaceNewton]);
        let (mut worst_k, mut worst_entropy) = (0.0_f64, 0.0_f64);
        for index in 0..100 {
            let old = monolithic.state::<Vec<f64>>(node).unwrap().clone();
            monolithic.step(DT_S, cx).unwrap();
            interface.step(DT_S, cx).unwrap();
            let lumps = [&monolithic, &interface].map(|system| *system.state::<f64>(lump).unwrap());
            let gap_k = largest_gap(
                monolithic.state::<Vec<f64>>(node).unwrap(),
                interface.state::<Vec<f64>>(node).unwrap(),
            )
            .max((lumps[0] - lumps[1]).abs());
            let heat_w = monolithic.last_input(left).to_vec();
            let (mut new, mut reading) = (Vec::new(), [0.0]);
            let proposal = probe.propose(&old, DT_S, &heat_w, &mut new, &mut reading, cx);
            let Ok(Proposal::Step(owner)) = proposal else {
                panic!("step {index}: {proposal:?}");
            };
            let booked = monolithic.last_receipts()[node.index()].entropy_generated_j_per_k;
            let owner_j_k = owner.entropy_generated_j_per_k;
            let entropy = (booked - owner_j_k).abs() / owner_j_k;
            worst_k = worst_k.max(gap_k);
            worst_entropy = worst_entropy.max(entropy);
            assert!(
                gap_k <= 1.0e-9 && entropy <= 1.0e-9,
                "step {index}: {gap_k} K; {booked} against {owner_j_k} J/K"
            );
        }
        eprintln!(
            "monolithic against interface Newton over 100 steps: largest gap {worst_k:e} K, entropy {worst_entropy:e} relative"
        );
    });
}

/// Claims, declared before the first run: 10 W from a heater into the left
/// end leaves the right end through a 0.5 W/K wall into a 1e11 J/K lump. The
/// run is steady at the first 500 s step that changes the body's stored
/// energy by at most 1e-9 of the `Q dt` crossing it, within 100 steps. From
/// there the body's own step with `Q` in at the left and out at the right
/// generates `dt Q (1/T_right - 1/T_left)` of its two port temperatures
/// within 1e-9 relative, and the ledger's last step books that within 1e-8.
#[test]
fn a_steady_slab_generates_its_heat_times_the_difference_of_its_end_reciprocals() {
    const POWER_W: f64 = 10.0;
    const DT_S: f64 = 500.0;
    with_cx(|cx| {
        let parts = parts();
        let probe = body(cx, parts, &["left", "right"]);
        let mut builder = SystemBuilder::new();
        let ends = body(cx, parts, &["left", "right"]);
        let node = builder
            .add_with_tangent("body", ends, initial(parts))
            .unwrap();
        let heater = Heater::new(Waveform::constant(POWER_W).unwrap()).unwrap();
        let heater = builder
            .add_with_tangent("heater", heater, SourceAccount::default())
            .unwrap();
        let wall = builder
            .add_with_tangent("wall", Conductance::new(0.5).unwrap(), ())
            .unwrap();
        let lump = builder
            .add_with_tangent("lump", HeatCapacity::new(1.0e11).unwrap(), 300.0)
            .unwrap();
        let heat = builder.port(heater, "heat").unwrap();
        let a = builder.port(wall, "a").unwrap();
        let b = builder.port(wall, "b").unwrap();
        for (one, other) in [
            (builder.port(node, "left").unwrap(), heat),
            (builder.port(node, "right").unwrap(), a),
            (b, builder.port(lump, "heat").unwrap()),
        ] {
            builder.bond(one, other).unwrap();
        }
        let mut system = builder.seal().unwrap();
        assert!(system.guess(heat, &[370.0]) && system.guess(a, &[320.0]));
        assert!(system.guess(b, &[300.0]));
        let booked =
            |system: &fs_system::System| system.ledger().nodes[0].entropy_generated_j_per_k.value();
        let (mut steps, mut stored_j, mut last_j_per_k) = (0, f64::INFINITY, 0.0);
        while stored_j.abs() > 1.0e-9 * POWER_W * DT_S {
            assert!(steps < 100, "not steady after {steps} steps: {stored_j} J");
            let old = system.state::<Vec<f64>>(node).unwrap().clone();
            let before = booked(&system);
            system.step(DT_S, cx).unwrap();
            let field = system.state::<Vec<f64>>(node).unwrap();
            stored_j = probe.stored_energy_j(field).unwrap() - probe.stored_energy_j(&old).unwrap();
            (steps, last_j_per_k) = (steps + 1, booked(&system) - before);
        }
        assert_eq!(system.ledger().nodes[0].name, "body");
        let field = system.state::<Vec<f64>>(node).unwrap();
        let (mut end, mut ends_k) = (Vec::new(), [0.0; 2]);
        let heat_w = [POWER_W, -POWER_W];
        let proposal = probe.propose(field, DT_S, &heat_w, &mut end, &mut ends_k, cx);
        let Ok(Proposal::Step(receipt)) = proposal else {
            panic!("the body did not step");
        };
        let generated = receipt.entropy_generated_j_per_k;
        let expected = DT_S * POWER_W * (1.0 / ends_k[1] - 1.0 / ends_k[0]);
        let gap = (generated - expected).abs() / expected;
        let booked_gap = (last_j_per_k - generated).abs() / expected;
        eprintln!(
            "steady after {steps} steps: {generated} J/K a step, dt Q (1/Tc - 1/Th) {expected} J/K, {gap:e} relative; the ledger's last step {booked_gap:e} from it"
        );
        assert!(gap <= 1.0e-9 && booked_gap <= 1.0e-8);
    });
}

#[test]
fn the_body_refuses_what_it_cannot_carry_through_its_ports() {
    with_cx(|cx| {
        let parts = parts();
        let refused = |parts: Parts, ports: &[&str], what: &str| match try_body(cx, parts, ports) {
            Err(ConductionError::Config {
                parameter: "conduction body",
                what: why,
            }) => {
                assert!(why.contains(what), "{why:?} does not say {what:?}");
            }
            Err(other) => panic!("{what}: {other:?}"),
            Ok(_) => panic!("{what}: accepted"),
        };
        let with_right = |right: ThermalBc| Parts {
            boundary: boundary(parts.mesh, ThermalBc::adiabatic(), right),
            ..parts
        };
        refused(
            with_right(ThermalBc::dirichlet(300.0).unwrap()),
            &["left"],
            "region right is a dirichlet row",
        );
        refused(
            with_right(ThermalBc::robin(40.0, 300.0).unwrap()),
            &["left"],
            "region right is a robin row",
        );
        refused(
            with_right(ThermalBc::neumann(5.0).unwrap()),
            &["left"],
            "region right is a neumann row",
        );
        // A port's own region may not carry a flux of its own either.
        refused(
            with_right(ThermalBc::neumann(5.0).unwrap()),
            &["left", "right"],
            "region right",
        );
        refused(
            Parts {
                source: leak(ScalarField::Uniform(1.0e4)),
                ..parts
            },
            &["left"],
            "volumetric source",
        );
        let curve = ConductivityTable::declared_curve(vec![(250.0, 10.0), (450.0, 20.0)]).unwrap();
        refused(
            Parts {
                material: leak(ConductivityModel::isotropic(curve)),
                ..parts
            },
            &["left"],
            "conductivity",
        );
        refused(parts, &["top"], "port top names no boundary region");
        refused(parts, &["left", "left"], "port left is named twice");
        refused(parts, &[], "at least one port");
        // A solver prepared on another mesh of the same shape.
        let other = solver(cx, mesh());
        match ConductionBody::new(other, problem(parts), &[PatchPort::Mean("left")], config()) {
            Err(ConductionError::Config { what, .. }) => {
                assert!(what.contains("same mesh"), "{what}");
            }
            other => panic!("another mesh: {other:?}"),
        }
        // A step the owner refuses comes back as the owner's error.
        let body = body(cx, parts, &["left"]);
        let mut new = Vec::new();
        let mut out = [0.0];
        assert!(
            body.propose(&vec![300.0; 3], 1.0, &[1.0], &mut new, &mut out, cx)
                .is_err()
        );
        assert!(
            body.propose(&initial(parts), 1.0, &[f64::NAN], &mut new, &mut out, cx)
                .is_err()
        );
    });
}

/// A conductivity linear in temperature, 10 W/m/K at 250 K to 20 W/m/K at
/// 450 K, with no knot in between: the tangent sees no kink.
fn dependent_parts() -> Parts {
    let curve = ConductivityTable::declared_curve(vec![(250.0, 10.0), (450.0, 20.0)]).unwrap();
    Parts {
        material: leak(ConductivityModel::isotropic(curve)),
        ..parts()
    }
}

/// The owner's Newton policy, tighter than its default so that where Newton
/// stops lies far below what the kit's difference quotient can see.
fn newton() -> NonlinearStepConfig {
    NonlinearStepConfig {
        residual_rtol: 1.0e-12,
        residual_atol_j: 1.0e-12,
        ..NonlinearStepConfig::default()
    }
}

fn try_dependent(
    cx: &Cx<'_>,
    parts: Parts,
    ports: &[&str],
    config: StepConfig,
    policy: NonlinearStepConfig,
) -> Result<ConductionBody<'static>, ConductionError> {
    let ports: Vec<PatchPort<'_>> = ports.iter().map(|&name| PatchPort::Mean(name)).collect();
    ConductionBody::temperature_dependent(
        solver(cx, parts.mesh),
        problem(parts),
        &ports,
        config,
        policy,
    )
}

/// The owner's step configuration with its Krylov solves taken to 1e-15.
/// A k(T) body's step Jacobian is not symmetric, so the tangent's forward
/// and adjoint solves agree only as far as each converges, not to rounding
/// as for a constant conductivity, where both apply one symmetric
/// polynomial of the same matrix. The kit's transpose law allows rounding
/// only: at 1e-13 the first run broke it at 4 s by 5e-13 relative.
fn converged() -> StepConfig {
    let mut config = config();
    config.linear.tolerance = 1.0e-15;
    config
}

/// Claims, declared before the first run: the k(T) body passes the
/// conformance kit, and its port tangent is the difference quotient of its
/// step within 1e-6 relative, above a floor of the patch rounding plus
/// 1e-9 K for where Newton stops. The kit runs on `converged`.
#[test]
fn a_temperature_dependent_body_conforms_and_its_tangent_differentiates_its_newton_step() {
    with_cx(|cx| {
        let parts = dependent_parts();
        let body = try_dependent(cx, parts, &["left", "right"], converged(), newton()).unwrap();
        let old = initial(parts);
        let stale = vec![1000.0; old.len()];
        for (dt_s, heat_w) in [
            (0.5, [12.0, -3.0]),
            (2.0, [0.0, 0.0]),
            (10.0, [-40.0, 25.0]),
            (4.0, [30.0, -30.0]),
        ] {
            let case = Case {
                state: &old,
                stale: &stale,
                dt_s,
                inputs: &heat_w,
            };
            let observed = check_component(&body, &case, cx)
                .unwrap_or_else(|failure| panic!("{dt_s} s, {heat_w:?} W: {failure}"));
            let Observed::Stepped { receipt, audit, .. } = observed else {
                panic!("{dt_s} s, {heat_w:?} W: the body asked for a shorter step");
            };
            let heat_j = dt_s * (heat_w[0] + heat_w[1]);
            assert!(
                receipt.numerical_loss_j.abs() <= 1.0e-9 * (1.0 + heat_j.abs()),
                "{dt_s} s, {heat_w:?} W: {receipt:?}"
            );
            assert!((audit.port_energy_in_j - heat_j).abs() <= 1.0e-12 * (1.0 + heat_j.abs()));
            let difference_step_w =
                heat_w.iter().fold(1.0_f64, |m, q| m.max(q.abs())) * f64::EPSILON.cbrt();
            let floor_k_w = (8.0 * f64::EPSILON * 400.0 + 1.0e-9) / difference_step_w;
            check_port_tangent(&body, &case, 1.0e-6, floor_k_w, cx)
                .unwrap_or_else(|failure| panic!("tangent at {dt_s} s, {heat_w:?} W: {failure}"));
            let (end, _) = step(&body, &old, dt_s, &heat_w, cx);
            check_stage_residual(&body, &case, &end, 1.0e-6, 1.0e-8, cx)
                .unwrap_or_else(|failure| panic!("stage at {dt_s} s, {heat_w:?} W: {failure}"));
        }
    });
}

/// Claims, declared before the first run. A block 100 times as long, wide and
/// high holds about 14 GJ, whose last bit is 2e-6 J: it steps all the same,
/// passes the kit, its stage laws and the tangent check, with a constant and
/// with a temperature-dependent conductivity, and stores the heat it is given
/// to within the rounding its receipt states. The balance still refuses a
/// solve that stops early.
#[test]
fn a_block_of_metres_steps_although_its_heat_is_not_known_to_the_energy_check() {
    with_cx(|cx| {
        let (complex, positions) = box_grid([3, 2, 2], [100.0 * LENGTH_M, 2.0, 2.0]);
        let mesh = leak(ConductionMesh::new(complex, positions).unwrap());
        let metres = |parts: Parts| Parts {
            mesh,
            boundary: boundary(mesh, ThermalBc::adiabatic(), ThermalBc::adiabatic()),
            ..parts
        };
        let ports = ["left", "right"];
        let dependent = metres(dependent_parts());
        let bodies = [
            body(cx, metres(parts()), &ports),
            try_dependent(cx, dependent, &ports, converged(), newton()).unwrap(),
        ];
        let old: Vec<f64> = mesh
            .positions()
            .iter()
            .map(|p| 300.0 + 20.0 * p[0])
            .collect();
        let stale = vec![1000.0; old.len()];
        for (index, body) in bodies.iter().enumerate() {
            for (dt_s, heat_w) in [
                (100.0, [2.0e4, -5.0e3]),
                (3600.0, [0.0, 0.0]),
                (1800.0, [-1.0e4, 1.0e4]),
            ] {
                let at = format!("body {index}, {dt_s} s, {heat_w:?} W");
                let case = Case {
                    state: &old,
                    stale: &stale,
                    dt_s,
                    inputs: &heat_w,
                };
                let observed = check_component(body, &case, cx)
                    .unwrap_or_else(|failure| panic!("{at}: {failure}"));
                let Observed::Stepped { receipt, .. } = observed else {
                    panic!("{at}: the body asked for a shorter step");
                };
                assert!(receipt.energy_tolerance_j > 1.0e-5, "{at}: {receipt:?}");
                assert!(
                    receipt.numerical_loss_j.abs() <= receipt.energy_tolerance_j,
                    "{at}: {receipt:?}"
                );
                let (end, _) = step(body, &old, dt_s, &heat_w, cx);
                check_stage_residual(body, &case, &end, 1.0e-6, 1.0e-3, cx)
                    .unwrap_or_else(|failure| panic!("stage of {at}: {failure}"));
                let difference_step_w =
                    heat_w.iter().fold(1.0_f64, |m, q| m.max(q.abs())) * f64::EPSILON.cbrt();
                let floor_k_w = (8.0 * f64::EPSILON * 400.0 + 1.0e-9) / difference_step_w;
                check_port_tangent(body, &case, 1.0e-6, floor_k_w, cx)
                    .unwrap_or_else(|failure| panic!("tangent of {at}: {failure}"));
            }
        }

        let mut early = config();
        early.linear.tolerance = 1.0e-3;
        let early = ConductionBody::new(
            solver(cx, mesh),
            problem(metres(parts())),
            &ports.map(PatchPort::Mean),
            early,
        )
        .unwrap();
        let (mut new, mut means) = (Vec::new(), [0.0; 2]);
        let refused = early.propose(&old, 100.0, &[2.0e4, -5.0e3], &mut new, &mut means, cx);
        assert!(
            matches!(&refused, Err(ConductionError::Config { what, .. })
                if what.contains("transient energy residual")),
            "{refused:?}"
        );
    });
}

/// Claim, declared before the first run: a heater through the kernel steps
/// the k(T) body bit for bit as the owner's `advance_nonlinear` steps
/// itself, and the window closes.
#[test]
fn a_heater_through_the_kernel_steps_a_temperature_dependent_body_as_the_owner_by_newton() {
    const POWER_W: f64 = 20.0;
    const DT_S: f64 = 0.5;
    with_cx(|cx| {
        let parts = dependent_parts();
        let body = try_dependent(cx, parts, &["left"], config(), newton()).unwrap();
        let mut builder = SystemBuilder::new();
        let node = builder
            .add_with_tangent(
                "body",
                try_dependent(cx, parts, &["left"], config(), newton()).unwrap(),
                initial(parts),
            )
            .unwrap();
        let heater = builder
            .add_with_tangent(
                "heater",
                Heater::new(Waveform::constant(POWER_W).unwrap()).unwrap(),
                SourceAccount::default(),
            )
            .unwrap();
        let heat = builder.port(heater, "heat").unwrap();
        builder
            .bond(builder.port(node, "left").unwrap(), heat)
            .unwrap();
        let mut system = builder.seal().unwrap();
        assert!(system.guess(heat, &[300.0]));
        let area_m2 = body.patch_area_m2(0);
        let heated = Parts {
            boundary: boundary(
                parts.mesh,
                ThermalBc::neumann(-POWER_W / area_m2).unwrap(),
                ThermalBc::adiabatic(),
            ),
            ..parts
        };
        let owner = solver(cx, parts.mesh);
        let mut field = initial(parts);
        let start_j = body.stored_energy_j(&field).unwrap();
        let mut newton_steps = 0;
        for index in 0..8 {
            system.step(DT_S, cx).unwrap();
            let solved = owner
                .advance_nonlinear(cx, problem(heated), None, &field, DT_S, config(), newton())
                .unwrap();
            newton_steps += solved.nonlinear_iterations;
            field = solved.step.temperature;
            let kernel = system.state::<Vec<f64>>(node).unwrap();
            assert!(
                kernel
                    .iter()
                    .zip(&field)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "step {index}: the kernel's body differs from the owner by {} K",
                largest_gap(kernel, &field)
            );
        }
        let stored_j = body.stored_energy_j(&field).unwrap() - start_j;
        eprintln!(
            "k(T) body, 8 steps of {DT_S} s at {POWER_W} W: {newton_steps} Newton updates, stored {stored_j} J"
        );
        assert!(newton_steps >= 8, "Newton did no work: {newton_steps}");
        assert!(
            (stored_j - 8.0 * DT_S * POWER_W).abs() <= 1.0e-9 * start_j,
            "{stored_j} J"
        );
        let ledger = system.ledger();
        assert!(
            ledger.energy_residual_j().abs() <= 1.0e-9 * start_j,
            "{}",
            ledger.energy_residual_j()
        );
    });
}

#[test]
fn a_body_is_put_behind_ports_on_the_path_its_conductivity_needs() {
    with_cx(|cx| {
        let says =
            |result: Result<ConductionBody<'static>, ConductionError>, what: &str| match result {
                Err(error) => {
                    let why = error.to_string();
                    assert!(why.contains(what), "{why:?} does not say {what:?}");
                }
                Ok(_) => panic!("{what}: accepted"),
            };
        says(
            try_body(cx, dependent_parts(), &["left"]),
            "ConductionBody::temperature_dependent",
        );
        says(
            try_dependent(cx, parts(), &["left"], config(), newton()),
            "ConductionBody::new",
        );
        says(
            try_dependent(
                cx,
                dependent_parts(),
                &["left"],
                config(),
                NonlinearStepConfig {
                    max_iterations: 0,
                    ..newton()
                },
            ),
            "positive Newton budget",
        );
        // An endpoint beyond the curve's 450 K is the owner's refusal.
        let body = try_dependent(cx, dependent_parts(), &["left"], config(), newton()).unwrap();
        let old = vec![440.0; dependent_parts().mesh.vertex_count()];
        let mut new = Vec::new();
        let mut out = [0.0];
        let refused = body.propose(&old, 10.0, &[2000.0], &mut new, &mut out, cx);
        eprintln!("440 K and 2000 W for 10 s: {refused:?}");
        assert!(refused.is_err());
        assert!(new.is_empty());
    });
}

/// The words a component appends as its identity.
fn identity(component: &impl Component) -> Vec<u64> {
    let mut words = Vec::new();
    component.identity_words(&mut words);
    words
}

/// A body of `parts` with the volumetric heat capacity `rho_c` on `ports`,
/// stepped under `config`.
fn body_of(
    cx: &Cx<'_>,
    parts: Parts,
    rho_c: f64,
    ports: &[PatchPort<'_>],
    config: StepConfig,
) -> ConductionBody<'static> {
    let capacity = VolumetricHeatCapacity::declared(rho_c).unwrap();
    let solver = BackwardEuler::uniform(cx, parts.mesh, capacity).unwrap();
    ConductionBody::new(solver, problem(parts), ports, config).unwrap()
}

/// Claims, declared before the first run. A body writes its state as the
/// vertex count and every temperature's bits and reads the same bits back.
/// It refuses its words with another count, a word short, a word over, and
/// a temperature that is NaN, infinite, zero or negative. A body whose
/// boundary carries a conducting sheet, or whose solver keeps a coating's
/// storage beside its bulk matrix, has a part no identity binds: it writes
/// no words and reads none.
#[test]
fn the_state_codec_reads_what_it_wrote_and_refuses_other_words() {
    with_cx(|cx| {
        let parts = parts();
        let ends = [PatchPort::Mean("left"), PatchPort::Mean("right")];
        let first = body_of(cx, parts, RHO_C_J_M3_K, &ends, config());
        assert!(<ConductionBody<'static> as Component>::STATE_CHARTER.is_some());

        let field = initial(parts);
        let mut words = Vec::new();
        assert!(first.encode_state(&field, &mut words));
        assert_eq!(words.len(), field.len() + 1);
        assert_eq!(words[0], field.len() as u64);
        let read = first.decode_state(&words).expect("the body's own words");
        assert_eq!(read.len(), field.len());
        assert!(
            read.iter()
                .zip(&field)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        let refused = |change: &dyn Fn(&mut Vec<u64>)| {
            let mut changed = words.clone();
            change(&mut changed);
            first.decode_state(&changed).is_none()
        };
        assert!(refused(&|words| words[0] += 1), "another count");
        assert!(
            refused(&|words| words.truncate(words.len() - 1)),
            "a word short"
        );
        assert!(
            refused(&|words| words.push(300.0_f64.to_bits())),
            "a word over"
        );
        for value in [f64::NAN, f64::INFINITY, 0.0, -300.0] {
            assert!(refused(&|words| words[1] = value.to_bits()), "{value} K");
        }
        assert!(first.decode_state(&[]).is_none(), "no words");

        // A sheet of 5e-3 W/K (5 W/m K, 1 mm thick) on one boundary face:
        // the body admits it, since it does not depend on temperature.
        let sheet = SurfaceHeatConduction::uniform(0, 5.0e-3).unwrap();
        let coated = parts
            .boundary
            .clone()
            .with_surface_heat_conduction(cx, parts.mesh, &[sheet])
            .unwrap();
        let coated = Parts {
            boundary: leak(coated),
            ..parts
        };
        let coated = body_of(cx, coated, RHO_C_J_M3_K, &ends, config());
        let mut none = Vec::new();
        assert!(!coated.encode_state(&field, &mut none) && none.is_empty());
        assert!(coated.decode_state(&words).is_none());

        // A coating of 2 J/m^2 K on one boundary face: the solver then
        // retains its bulk matrix beside the combined one.
        let film = SurfaceHeatCapacity::uniform(0, ArealHeatCapacity::declared(2.0).unwrap());
        let capacity = VolumetricHeatCapacity::declared(RHO_C_J_M3_K).unwrap();
        let filmed = BackwardEuler::uniform(cx, parts.mesh, capacity)
            .unwrap()
            .with_surface_heat_capacity(cx, &[film])
            .unwrap();
        let filmed = ConductionBody::new(filmed, problem(parts), &ends, config()).unwrap();
        assert!(!filmed.encode_state(&field, &mut none) && none.is_empty());
        assert!(filmed.decode_state(&words).is_none());
    });
}

/// Claims, declared before the first run. A body's identity is four words,
/// equal for two bodies built the same way and different, from that and
/// from each other, for another conductivity, another mesh, another heat
/// capacity, another port set, a trace in place of a mean port, another
/// Krylov tolerance, a conductivity that depends on temperature, and that
/// body under another Newton policy. Two systems that differ in the body's
/// conductivity alone are different problems.
#[test]
fn the_identity_follows_what_fixes_the_steps_and_reaches_the_kernel() {
    with_cx(|cx| {
        let parts = parts();
        let ends = [PatchPort::Mean("left"), PatchPort::Mean("right")];
        let build = |parts, rho_c, ports: &[PatchPort<'_>], config| {
            identity(&body_of(cx, parts, rho_c, ports, config))
        };
        let longer = {
            let (complex, positions) = box_grid([4, 2, 2], [LENGTH_M, 0.02, 0.02]);
            let mesh = leak(ConductionMesh::new(complex, positions).unwrap());
            Parts {
                mesh,
                boundary: boundary(mesh, ThermalBc::adiabatic(), ThermalBc::adiabatic()),
                ..parts
            }
        };
        let other_k = Parts {
            material: leak(ConductivityModel::isotropic_declared(16.0).unwrap()),
            ..parts
        };
        let traced = [PatchPort::Trace("left"), PatchPort::Mean("right")];
        let dependent = |policy| {
            let ports = ["left", "right"];
            identity(&try_dependent(cx, dependent_parts(), &ports, config(), policy).unwrap())
        };
        let identities = [
            (
                "the first body",
                build(parts, RHO_C_J_M3_K, &ends, config()),
            ),
            (
                "another conductivity",
                build(other_k, RHO_C_J_M3_K, &ends, config()),
            ),
            ("another mesh", build(longer, RHO_C_J_M3_K, &ends, config())),
            (
                "another heat capacity",
                build(parts, 2.0 * RHO_C_J_M3_K, &ends, config()),
            ),
            (
                "another port set",
                build(parts, RHO_C_J_M3_K, &ends[..1], config()),
            ),
            (
                "a trace port",
                build(parts, RHO_C_J_M3_K, &traced, config()),
            ),
            (
                "another Krylov tolerance",
                build(parts, RHO_C_J_M3_K, &ends, converged()),
            ),
            ("a k(T) body", dependent(NonlinearStepConfig::default())),
            ("another Newton policy", dependent(newton())),
        ];
        assert_eq!(build(parts, RHO_C_J_M3_K, &ends, config()), identities[0].1);
        for (index, (name, words)) in identities.iter().enumerate() {
            assert_eq!(words.len(), 4, "{name}");
            for (other, earlier) in &identities[..index] {
                assert_ne!(words, earlier, "{name} has the identity of {other}");
            }
        }

        // The identity reaches the kernel: the same graph around a body of
        // another conductivity is another problem.
        let problem_of = |parts: Parts| {
            let mut builder = SystemBuilder::new();
            let node = builder
                .add_with_tangent("body", body(cx, parts, &["left"]), initial(parts))
                .unwrap();
            let heater = builder
                .add_with_tangent(
                    "heater",
                    Heater::new(Waveform::constant(20.0).unwrap()).unwrap(),
                    SourceAccount::default(),
                )
                .unwrap();
            let heat = builder.port(heater, "heat").unwrap();
            builder
                .bond(builder.port(node, "left").unwrap(), heat)
                .unwrap();
            builder.seal().unwrap().problem_id()
        };
        assert_eq!(problem_of(parts), problem_of(parts));
        assert_ne!(problem_of(parts), problem_of(other_k));
    });
}

fn owned_box_mesh(
    counts: [usize; 3],
    extent: [f64; 3],
    face_name: &str,
    face_x: f64,
) -> (ConductionMesh, ThermalBoundary) {
    let (complex, positions) = box_grid(counts, extent);
    let mesh = ConductionMesh::new(complex, positions).unwrap();
    let boundary = ThermalBoundaryBuilder::new(&mesh)
        .region(
            face_name,
            |f| on_box_face(f.centroid[0], face_x),
            ThermalBc::adiabatic(),
        )
        .unwrap()
        .adiabatic_remainder()
        .finish()
        .unwrap();
    (mesh, boundary)
}

#[test]
fn owned_conduction_body_matches_borrowed_step_tangent_and_identity() {
    use fs_ports::component::{PortTangent, StageResidual};

    with_cx(|cx| {
        let extent = [LENGTH_M, 0.02, 0.02];
        let cap = VolumetricHeatCapacity::declared(RHO_C_J_M3_K).unwrap();
        let mat = ConductivityModel::isotropic_declared(CONDUCTIVITY_W_M_K).unwrap();

        let (m_own, bc_own) = owned_box_mesh([3, 2, 2], extent, "right", LENGTH_M);
        let owned = ConductionBody::owned(
            cx,
            m_own,
            bc_own,
            mat.clone(),
            cap,
            &[PatchPort::Trace("right")],
            config(),
        )
        .unwrap();

        let (m_bor, bc_bor) = owned_box_mesh([3, 2, 2], extent, "right", LENGTH_M);
        let src = ScalarField::Uniform(0.0);
        let solver = BackwardEuler::uniform(cx, &m_bor, cap).unwrap();
        let prob = ConductionProblem {
            mesh: &m_bor,
            boundary: &bc_bor,
            material: &mat,
            element_materials: None,
            source: &src,
        };
        let borrowed =
            ConductionBody::new(solver, prob, &[PatchPort::Trace("right")], config()).unwrap();

        let n = owned.vertex_count();
        assert_eq!(n, m_bor.vertex_count());
        let expected_c = RHO_C_J_M3_K * extent[0] * extent[1] * extent[2];
        assert!((owned.total_capacitance_j_per_k() - expected_c).abs() <= 1.0e-12 * expected_c);
        let (mut id_own, mut id_bor) = (Vec::new(), Vec::new());
        owned.identity_words(&mut id_own);
        borrowed.identity_words(&mut id_bor);
        assert_eq!(id_own, id_bor);

        let old = vec![300.0; n];
        let inputs: Vec<f64> = (0_u8..9).map(|i| 0.5 + 0.1 * f64::from(i)).collect();
        let (mut new_o, mut out_o) = (vec![0.0; n], vec![0.0; 9]);
        let (mut new_b, mut out_b) = (vec![0.0; n], vec![0.0; 9]);
        let Proposal::Step(r_o) = owned
            .propose(&old, 0.5, &inputs, &mut new_o, &mut out_o, cx)
            .unwrap()
        else {
            panic!("owned step");
        };
        let Proposal::Step(r_b) = borrowed
            .propose(&old, 0.5, &inputs, &mut new_b, &mut out_b, cx)
            .unwrap()
        else {
            panic!("borrowed step");
        };
        assert_eq!(new_o, new_b);
        assert_eq!(out_o, out_b);
        assert_eq!(r_o.stored_change_j, r_b.stored_change_j);
        let mean_t = owned.mean_temperature_k(&new_o).unwrap();
        assert!(((mean_t - 300.0) * expected_c - r_o.stored_change_j).abs() <= 1.0e-10);

        let d_in: Vec<f64> = (0_i8..9).map(|i| 0.25 * f64::from(i - 4)).collect();
        let (mut d_out_o, mut d_out_b) = (vec![0.0; 9], vec![0.0; 9]);
        owned
            .jvp(&old, 0.5, &inputs, &d_in, &mut d_out_o, cx)
            .unwrap();
        borrowed
            .jvp(&old, 0.5, &inputs, &d_in, &mut d_out_b, cx)
            .unwrap();
        assert_eq!(d_out_o, d_out_b);

        let (mut res_o, mut res_b) = (vec![0.0; n], vec![0.0; n]);
        owned
            .residual(&old, 0.5, &inputs, &new_o, &mut res_o, &mut d_out_o, cx)
            .unwrap();
        borrowed
            .residual(&old, 0.5, &inputs, &new_b, &mut res_b, &mut d_out_b, cx)
            .unwrap();
        assert_eq!(res_o, res_b);

        let (mut w_o, mut w_b) = (Vec::new(), Vec::new());
        assert!(owned.encode_state(&new_o, &mut w_o));
        assert!(borrowed.encode_state(&new_b, &mut w_b));
        assert_eq!(w_o, w_b);
        assert_eq!(owned.decode_state(&w_o).unwrap(), new_o);
    });
}

#[test]
fn owned_conduction_body_mapped_contact_and_refusals() {
    use fs_conduction::interface::NonmatchingOptions;

    with_cx(|cx| {
        let extent = [LENGTH_M, 0.02, 0.02];
        let cap = VolumetricHeatCapacity::declared(RHO_C_J_M3_K).unwrap();
        let mat = ConductivityModel::isotropic_declared(CONDUCTIVITY_W_M_K).unwrap();
        let src = ScalarField::Uniform(0.0);

        let (m_a_o, bc_a_o) = owned_box_mesh([3, 2, 2], extent, "right", LENGTH_M);
        let owned_a = ConductionBody::owned(
            cx,
            m_a_o,
            bc_a_o,
            mat.clone(),
            cap,
            &[PatchPort::Trace("right")],
            config(),
        )
        .unwrap();
        let (m_b_o, bc_b_o) = owned_box_mesh([3, 3, 3], extent, "left", 0.0);
        let owned_b = ConductionBody::owned(
            cx,
            m_b_o,
            bc_b_o,
            mat.clone(),
            cap,
            &[PatchPort::Trace("left")],
            config(),
        )
        .unwrap();

        let (m_a_b, bc_a_b) = owned_box_mesh([3, 2, 2], extent, "right", LENGTH_M);
        let (m_b_b, bc_b_b) = owned_box_mesh([3, 3, 3], extent, "left", 0.0);
        let bor_a = ConductionBody::new(
            BackwardEuler::uniform(cx, &m_a_b, cap).unwrap(),
            ConductionProblem {
                mesh: &m_a_b,
                boundary: &bc_a_b,
                material: &mat,
                element_materials: None,
                source: &src,
            },
            &[PatchPort::Trace("right")],
            config(),
        )
        .unwrap();
        let bor_b = ConductionBody::new(
            BackwardEuler::uniform(cx, &m_b_b, cap).unwrap(),
            ConductionProblem {
                mesh: &m_b_b,
                boundary: &bc_b_b,
                material: &mat,
                element_materials: None,
                source: &src,
            },
            &[PatchPort::Trace("left")],
            config(),
        )
        .unwrap();

        let card = contact_card();
        let res = InterfaceResistance::from_card(
            "joint",
            &card,
            &QueryPoint::new(),
            SelectionPolicy::SingleClaimOnly,
        )
        .unwrap();
        let opts = NonmatchingOptions {
            plane_tolerance_m: 1.0e-12,
            coverage_relative_tolerance: 1.0e-10,
            max_pair_tests: 100_000,
            max_overlap_triangles: 10_000,
        };
        let j_own = owned_a
            .mapped_contact(cx, 0, &owned_b, 0, [LENGTH_M, 0.0, 0.0], &res, opts)
            .unwrap();
        let j_bor = bor_a
            .mapped_contact(cx, 0, &bor_b, 0, [LENGTH_M, 0.0, 0.0], &res, opts)
            .unwrap();
        assert_eq!(j_own, j_bor);
    });
}

#[test]
fn owned_conduction_body_refuses_temperature_dependent_and_dirichlet() {
    with_cx(|cx| {
        let extent = [LENGTH_M, 0.02, 0.02];
        let cap = VolumetricHeatCapacity::declared(RHO_C_J_M3_K).unwrap();
        let mat = ConductivityModel::isotropic_declared(CONDUCTIVITY_W_M_K).unwrap();
        let (m_bad, bc_bad) = owned_box_mesh([2, 2, 2], extent, "right", LENGTH_M);
        let k_dep = ConductivityModel::isotropic(
            ConductivityTable::declared_curve(vec![(280.0, 15.0), (400.0, 20.0)]).unwrap(),
        );
        assert!(matches!(
            ConductionBody::owned(
                cx,
                m_bad,
                bc_bad,
                k_dep,
                cap,
                &[PatchPort::Trace("right")],
                config(),
            ),
            Err(ConductionError::Config { .. })
        ));
        let (c_dir, p_dir) = box_grid([2, 2, 2], extent);
        let m_dir = ConductionMesh::new(c_dir, p_dir).unwrap();
        let bc_dir = ThermalBoundaryBuilder::new(&m_dir)
            .region(
                "right",
                |f| on_box_face(f.centroid[0], LENGTH_M),
                ThermalBc::dirichlet(300.0).unwrap(),
            )
            .unwrap()
            .adiabatic_remainder()
            .finish()
            .unwrap();
        assert!(matches!(
            ConductionBody::owned(
                cx,
                m_dir,
                bc_dir,
                mat,
                cap,
                &[PatchPort::Trace("right")],
                config(),
            ),
            Err(ConductionError::Config { .. })
        ));
    });
}

#[test]
fn cached_linear_body_matches_cold_body_bit_for_bit_and_preserves_refusals() {
    use fs_ports::component::{PortTangent, Proposal, StageResidual};

    with_cx(|cx| {
        let extent = [LENGTH_M, 0.02, 0.02];
        let cap = VolumetricHeatCapacity::declared(RHO_C_J_M3_K).unwrap();
        let mat = ConductivityModel::isotropic_declared(CONDUCTIVITY_W_M_K).unwrap();
        let build = || {
            let (mesh, boundary) = owned_box_mesh([3, 2, 2], extent, "right", LENGTH_M);
            ConductionBody::owned(
                cx,
                mesh,
                boundary,
                mat.clone(),
                cap,
                &[PatchPort::Trace("right")],
                config(),
            )
            .unwrap()
        };

        let warm = build();
        let n = warm.vertex_count();
        let width = 9;
        let old_1: Vec<f64> = (0..n).map(|i| 300.0 + 0.25 * (i as f64)).collect();
        let old_2: Vec<f64> = (0..n).map(|i| 315.0 - 0.1 * (i as f64)).collect();
        let inputs_1: Vec<f64> = (0..width).map(|i| 0.4 + 0.1 * (i as f64)).collect();
        let inputs_2: Vec<f64> = (0..width).map(|i| -0.6 + 0.2 * (i as f64)).collect();

        // Warm caches at dt = 0.5 with old_1 / inputs_1: propose, residual,
        // accept, and unit-basis jvp columns.
        let mut z_1 = vec![0.0; n];
        let mut out_warm = vec![0.0; width];
        warm.propose(&old_1, 0.5, &inputs_1, &mut z_1, &mut out_warm, cx)
            .unwrap();
        let mut r_warm = vec![0.0; n];
        warm.residual(&old_1, 0.5, &inputs_1, &z_1, &mut r_warm, &mut out_warm, cx)
            .unwrap();
        let mut new_warm = vec![0.0; n];
        warm.accept(&old_1, 0.5, &inputs_1, &z_1, &mut new_warm, cx)
            .unwrap();
        for j in 0..width {
            let mut e_j = vec![0.0; width];
            e_j[j] = 1.0;
            let mut d_out = vec![0.0; width];
            warm.jvp(&old_1, 0.5, &inputs_1, &e_j, &mut d_out, cx)
                .unwrap();
        }

        // Now evaluate on DIFFERENT (old_2, inputs_2) at the SAME dt = 0.5 AND
        // compare every cached path bit-for-bit against a fresh cold body.
        let cold = build();
        let (mut z_2_w, mut z_2_c) = (vec![0.0; n], vec![0.0; n]);
        let (mut p_w, mut p_c) = (vec![0.0; width], vec![0.0; width]);
        let Proposal::Step(pr_w) = warm
            .propose(&old_2, 0.5, &inputs_2, &mut z_2_w, &mut p_w, cx)
            .unwrap()
        else {
            panic!("warm propose");
        };
        let Proposal::Step(pr_c) = cold
            .propose(&old_2, 0.5, &inputs_2, &mut z_2_c, &mut p_c, cx)
            .unwrap()
        else {
            panic!("cold propose");
        };
        assert_eq!(
            z_2_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            z_2_c.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            pr_w.entropy_generated_j_per_k.to_bits(),
            pr_c.entropy_generated_j_per_k.to_bits()
        );
        let (mut acc_w, mut acc_c) = (vec![0.0; n], vec![0.0; n]);
        let ar_w = warm
            .accept(&old_2, 0.5, &inputs_2, &z_2_w, &mut acc_w, cx)
            .unwrap();
        let ar_c = cold
            .accept(&old_2, 0.5, &inputs_2, &z_2_c, &mut acc_c, cx)
            .unwrap();
        assert_eq!(
            ar_w.stored_change_j.to_bits(),
            ar_c.stored_change_j.to_bits()
        );
        assert_eq!(
            ar_w.entropy_generated_j_per_k.to_bits(),
            ar_c.entropy_generated_j_per_k.to_bits()
        );
        assert_eq!(
            ar_w.numerical_loss_j.to_bits(),
            ar_c.numerical_loss_j.to_bits()
        );
        assert_eq!(
            ar_w.energy_tolerance_j.to_bits(),
            ar_c.energy_tolerance_j.to_bits()
        );

        let (mut r_w, mut r_c) = (vec![0.0; n], vec![0.0; n]);
        let (mut o_w, mut o_c) = (vec![0.0; width], vec![0.0; width]);
        warm.residual(&old_2, 0.5, &inputs_2, &old_1, &mut r_w, &mut o_w, cx)
            .unwrap();
        cold.residual(&old_2, 0.5, &inputs_2, &old_1, &mut r_c, &mut o_c, cx)
            .unwrap();
        assert_eq!(
            r_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            r_c.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            o_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            o_c.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        let dz: Vec<f64> = (0..n).map(|i| 0.05 * ((i % 7) as f64 - 3.0)).collect();
        let (mut dr_w, mut dr_c) = (vec![0.0; n], vec![0.0; n]);
        let (mut do_w, mut do_c) = (vec![0.0; width], vec![0.0; width]);
        warm.jvp_z(
            &old_2, 0.5, &inputs_2, &old_1, &dz, &mut dr_w, &mut do_w, cx,
        )
        .unwrap();
        cold.jvp_z(
            &old_2, 0.5, &inputs_2, &old_1, &dz, &mut dr_c, &mut do_c, cx,
        )
        .unwrap();
        assert_eq!(
            dr_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            dr_c.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            do_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            do_c.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        let bar_out: Vec<f64> = (0..width).map(|i| 0.3 * (i as f64) - 1.0).collect();
        let (mut bz_w, mut bz_c) = (vec![0.0; n], vec![0.0; n]);
        warm.vjp_z(&old_2, 0.5, &inputs_2, &old_1, &dz, &bar_out, &mut bz_w, cx)
            .unwrap();
        cold.vjp_z(&old_2, 0.5, &inputs_2, &old_1, &dz, &bar_out, &mut bz_c, cx)
            .unwrap();
        assert_eq!(
            bz_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            bz_c.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // Unit-basis jvp column hits on different (old_2, inputs_2) match cold bit-for-bit.
        for j in [0, 4, 8] {
            let mut e_j = vec![0.0; width];
            e_j[j] = 1.0;
            let (mut d_w, mut d_c) = (vec![0.0; width], vec![0.0; width]);
            warm.jvp(&old_2, 0.5, &inputs_2, &e_j, &mut d_w, cx)
                .unwrap();
            cold.jvp(&old_2, 0.5, &inputs_2, &e_j, &mut d_c, cx)
                .unwrap();
            assert_eq!(
                d_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                d_c.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }

        // Changing dt invalidates cached unit-basis columns and matches cold bit-for-bit.
        let mut e0 = vec![0.0; width];
        e0[0] = 1.0;
        let (mut d_w2, mut d_c2) = (vec![0.0; width], vec![0.0; width]);
        warm.jvp(&old_2, 0.25, &inputs_2, &e0, &mut d_w2, cx)
            .unwrap();
        cold.jvp(&old_2, 0.25, &inputs_2, &e0, &mut d_c2, cx)
            .unwrap();
        assert_eq!(
            d_w2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            d_c2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        // dt = 0.25 must actually differ from dt = 0.5.
        let mut d_half = vec![0.0; width];
        warm.jvp(&old_2, 0.5, &inputs_2, &e0, &mut d_half, cx)
            .unwrap();
        assert_ne!(d_w2[0].to_bits(), d_half[0].to_bits());

        // Refusal fidelity on warm cache: NaN old, huge overflowing old, NaN input, non-positive dt, NaN direction.
        let mut bad_old = old_2.clone();
        bad_old[0] = f64::NAN;
        assert!(
            warm.jvp(&bad_old, 0.5, &inputs_2, &e0, &mut d_w2, cx)
                .is_err()
        );
        let huge_old = vec![1.0e308; n];
        assert!(
            warm.jvp(&huge_old, 0.5, &inputs_2, &e0, &mut d_w2, cx)
                .is_err()
        );
        let mut bad_in = inputs_2.clone();
        bad_in[0] = f64::INFINITY;
        assert!(warm.jvp(&old_2, 0.5, &bad_in, &e0, &mut d_w2, cx).is_err());
        assert!(
            warm.jvp(&old_2, 0.0, &inputs_2, &e0, &mut d_w2, cx)
                .is_err()
        );
        let mut bad_dir = e0.clone();
        bad_dir[1] = f64::NAN;
        assert!(
            warm.jvp(&old_2, 0.5, &inputs_2, &bad_dir, &mut d_w2, cx)
                .is_err()
        );
    });
}

#[test]
fn nonlinear_failed_trial_invalidates_scratch_cache_and_jvp_refuses_nonfinite_direction() {
    use fs_ports::component::{PortTangent, StageResidual};

    with_cx(|cx| {
        let parts = dependent_parts();
        let warm = try_dependent(cx, parts, &["left", "right"], converged(), newton()).unwrap();
        let cold = try_dependent(cx, parts, &["left", "right"], converged(), newton()).unwrap();
        let old = initial(parts);
        let dt_s = 0.5;
        let inputs = [12.0, -3.0];
        let n = old.len();

        let (z_valid, _) = step(&warm, &old, dt_s, &inputs, cx);
        let mut z_oos = z_valid.clone();
        z_oos[n - 1] = 600.0; // outside declared [250, 450] K curve

        let mut cold_new = Vec::new();
        let cold_receipt = cold
            .accept(&old, dt_s, &inputs, &z_valid, &mut cold_new, cx)
            .unwrap();
        assert!(
            cold_receipt.entropy_generated_j_per_k > 0.0,
            "expected positive conduction entropy generation on non-uniform endpoint, got {}",
            cold_receipt.entropy_generated_j_per_k
        );

        let mut residual = vec![0.0; n];
        let mut out = [0.0; 2];
        let mut warm_new = Vec::new();

        // 1. Failed StageResidual::residual after warming k_values at z_valid must not leave stale tag.
        warm.residual(&old, dt_s, &inputs, &z_valid, &mut residual, &mut out, cx)
            .unwrap();
        assert!(
            warm.residual(&old, dt_s, &inputs, &z_oos, &mut residual, &mut out, cx)
                .is_err()
        );
        let after_res_err = warm
            .accept(&old, dt_s, &inputs, &z_valid, &mut warm_new, cx)
            .unwrap();
        assert_eq!(
            after_res_err.entropy_generated_j_per_k.to_bits(),
            cold_receipt.entropy_generated_j_per_k.to_bits()
        );

        // 2. Failed propose (advance_nonlinear_pure_neumann_into) after warming k_values at z_valid.
        warm.residual(&old, dt_s, &inputs, &z_valid, &mut residual, &mut out, cx)
            .unwrap();
        assert!(
            warm.propose(&z_oos, dt_s, &inputs, &mut warm_new, &mut out, cx)
                .is_err()
        );
        let after_prop_err = warm
            .accept(&old, dt_s, &inputs, &z_valid, &mut warm_new, cx)
            .unwrap();
        assert_eq!(
            after_prop_err.entropy_generated_j_per_k.to_bits(),
            cold_receipt.entropy_generated_j_per_k.to_bits()
        );

        // 3. Failed StageResidual::accept (stage_entropy_nonlinear_pattern_into) after warming k_values.
        warm.residual(&old, dt_s, &inputs, &z_valid, &mut residual, &mut out, cx)
            .unwrap();
        assert!(
            warm.accept(&old, dt_s, &inputs, &z_oos, &mut warm_new, cx)
                .is_err()
        );
        let after_acc_err = warm
            .accept(&old, dt_s, &inputs, &z_valid, &mut warm_new, cx)
            .unwrap();
        assert_eq!(
            after_acc_err.entropy_generated_j_per_k.to_bits(),
            cold_receipt.entropy_generated_j_per_k.to_bits()
        );

        // 4. Failed nonlinear jvp primal solve must not leave stale cached_primal_temp tag.
        let mut d_ref = [0.0; 2];
        warm.jvp(&old, dt_s, &inputs, &[1.0, 0.0], &mut d_ref, cx)
            .unwrap();
        let sentinel = [-77.0, 88.0];
        let mut d_out = sentinel;
        assert!(
            warm.jvp(&z_oos, dt_s, &inputs, &[1.0, 0.0], &mut d_out, cx)
                .is_err()
        );
        assert_eq!(d_out, sentinel);
        warm.jvp(&old, dt_s, &inputs, &[1.0, 0.0], &mut d_out, cx)
            .unwrap();
        assert_eq!(
            [d_out[0].to_bits(), d_out[1].to_bits()],
            [d_ref[0].to_bits(), d_ref[1].to_bits()]
        );

        // 5. Nonlinear jvp must refuse non-finite tangent directions (never fold NaN to scale == 0.0).
        for bad_dir in [
            [f64::NAN, 0.0],
            [f64::NAN, f64::NAN],
            [f64::INFINITY, 0.0],
            [f64::NEG_INFINITY, 1.0],
        ] {
            d_out = sentinel;
            assert!(
                warm.jvp(&old, dt_s, &inputs, &bad_dir, &mut d_out, cx)
                    .is_err(),
                "expected NonFinite refusal for bad_dir={bad_dir:?}, got d_out={d_out:?}"
            );
            assert_eq!(d_out, sentinel);
        }

        // 6. encode_state refuses wrong length and non-positive/non-finite temperatures without appending.
        let mut words = vec![0xDEAD_BEEF_u64];
        assert!(!warm.encode_state(&old[..n - 1].to_vec(), &mut words));
        assert_eq!(words, vec![0xDEAD_BEEF_u64]);
        for bad_t in [0.0, -10.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bad_state = old.clone();
            bad_state[0] = bad_t;
            assert!(!warm.encode_state(&bad_state, &mut words));
            assert_eq!(words, vec![0xDEAD_BEEF_u64]);
        }
    });
}
