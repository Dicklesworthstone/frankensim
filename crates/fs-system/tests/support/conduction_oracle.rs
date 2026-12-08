//! Shared FE diffusion oracle, measured through the real Component evolution.
//! Assembly tests may register the returned row after this convergence gate
//! passes; no observed order is assumed or written to the tracked table.

use core::f64::consts::PI;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_conduction::component::{ConductionBody, EnthalpyBody, PatchPort};
use fs_conduction::fixtures::box_grid;
use fs_conduction::transient::VolumetricHeatCapacity;
use fs_conduction::transient::backward_euler::StepConfig as CondStepConfig;
use fs_conduction::transient::enthalpy::EnthalpyStepConfig;
use fs_conduction::{
    ConductionMesh, ConductivityModel, LinearConfig, ThermalBc, ThermalBoundary,
    ThermalBoundaryBuilder,
};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_material::phase::{EnthalpyPhaseKnot, EquilibriumEnthalpyPhaseCurve, SolidLiquidPhase};
use fs_ports::component::conformance::{OrderVerdict, check_temporal_order};
use fs_system::{ComponentOracleRow, OracleKind, canonical_component_name};

const ORDER_TOL: f64 = 0.2;
const DIFFUSION_LENGTH_M: f64 = 0.1;
const DIFFUSION_CONDUCTIVITY_W_M_K: f64 = 25.0;
const DIFFUSION_RHO_C_J_M3_K: f64 = 2.5e6;
const DIFFUSION_STEP_COUNTS: [usize; 4] = [4, 8, 16, 32];

fn with_cx<R>(seed: u64, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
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

fn measured_row(component: String, test: &str, verdict: &OrderVerdict) -> ComponentOracleRow {
    assert!((verdict.fit.observed - 1.0).abs() <= ORDER_TOL);
    let row = ComponentOracleRow {
        component,
        oracle_kind: OracleKind::ClosedForm,
        counts_as_validation: true,
        expected_order: verdict.theoretical,
        observed_order: verdict.fit.observed,
        tolerance: ORDER_TOL,
        test_path: format!("crates/fs-system/tests/owner_component_oracles.rs::{test}"),
    };
    row.validate().expect("measured diffusion oracle row");
    row
}

fn diffusion_decay_rate() -> f64 {
    DIFFUSION_CONDUCTIVITY_W_M_K / DIFFUSION_RHO_C_J_M3_K * (PI / DIFFUSION_LENGTH_M).powi(2)
}

fn diffusion_temperature(x_m: f64, t_s: f64) -> f64 {
    320.0 + 20.0 * (PI * x_m / DIFFUSION_LENGTH_M).cos() * (-diffusion_decay_rate() * t_s).exp()
}

fn diffusion_temperature_error(temperature: &[f64], xs: &[f64], t_s: f64) -> f64 {
    let sum_sq: f64 = temperature
        .iter()
        .zip(xs)
        .map(|(&value, &x)| (value - diffusion_temperature(x, t_s)).powi(2))
        .sum();
    (sum_sq / xs.len() as f64).sqrt()
}

fn diffusion_fixture() -> (ConductionMesh, ThermalBoundary, ConductivityModel, Vec<f64>) {
    // 3D FE box [0, L] x [0, W] x [0, W] with all-adiabatic boundaries and
    // initial 1st cosine Neumann eigenmode:
    // T(x, y, z, t) = T_mean + A * cos(pi x / L) * exp(-alpha * (pi / L)^2 * t).
    let (lx, w) = (DIFFUSION_LENGTH_M, 0.02);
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
    let mat = ConductivityModel::isotropic_declared(DIFFUSION_CONDUCTIVITY_W_M_K).unwrap();
    (mesh, boundary, mat, xs)
}

// The assembly tests consume only the enthalpy result; the owner oracle suite
// also runs this original temperature-state fixture.
#[allow(dead_code)]
pub fn conduction_body_diffusion() -> (ComponentOracleRow, OrderVerdict) {
    let name = canonical_component_name::<ConductionBody<'static>>();
    assert_eq!(name, "fs_conduction::component::ConductionBody");
    let (mesh, boundary, mat, xs) = diffusion_fixture();
    let cap = VolumetricHeatCapacity::declared(DIFFUSION_RHO_C_J_M3_K).unwrap();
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
    let init: Vec<f64> = xs.iter().map(|&x| diffusion_temperature(x, 0.0)).collect();
    // Choose horizon ~ 1 / decay_rate so temporal O(dt) dominates over O(h^2) (~8e-4).
    let horizon = 1.0 / diffusion_decay_rate();
    let report = with_cx(108, |cx| {
        check_temporal_order(
            &body,
            "conduction-body-neumann-eigenmode",
            &init,
            horizon,
            &DIFFUSION_STEP_COUNTS,
            1.0,
            |_, _, inputs| inputs.fill(0.0),
            |st, t| diffusion_temperature_error(st, &xs, t),
            cx,
        )
    })
    .expect("ConductionBody BackwardEuler diffusion must converge at 1st order");
    let row = measured_row(
        name,
        "conduction_body_diffusion_decay_temporal_order",
        &report.verdict,
    );
    (row, report.verdict)
}

pub fn enthalpy_body_diffusion() -> (ComponentOracleRow, OrderVerdict) {
    let name = canonical_component_name::<EnthalpyBody<'static, 'static>>();
    assert_eq!(name, "fs_conduction::component::enthalpy::EnthalpyBody");
    let (mesh, boundary, mat, xs) = diffusion_fixture();
    // A declared constant-Cp chart makes the original enthalpy balance reduce
    // to the same diffusion PDE, with its native lumped reference masses.
    let (rho, cp, reference_k) = (5000.0, 500.0, 280.0);
    assert_eq!(rho * cp, DIFFUSION_RHO_C_J_M3_K);
    let curve = EquilibriumEnthalpyPhaseCurve::try_single_phase(
        fs_blake3::hash_bytes(b"enthalpy diffusion oracle: declared constant Cp"),
        SolidLiquidPhase::Solid,
        [280.0, 380.0]
            .into_iter()
            .map(|temperature_k| EnthalpyPhaseKnot {
                specific_enthalpy_j_kg: cp * (temperature_k - reference_k),
                temperature_k,
                liquid_mass_fraction: 0.0,
                bulk_density_kg_m3: rho,
            })
            .collect(),
    )
    .unwrap();
    let config = EnthalpyStepConfig {
        newton: fs_solver::NewtonKrylovConfig {
            absolute_tolerance: 1.0e-10,
            relative_tolerance: 1.0e-12,
            linear_restart: 30,
            max_linear_cycles: 12,
            forcing_minimum: 1.0e-12,
            forcing_maximum: 1.0e-4,
            ..fs_solver::NewtonKrylovConfig::default()
        },
        max_newton_iterations: 16,
        energy_tolerance_j: 1.0e-8,
    };
    let body = with_cx(1107, |cx| {
        EnthalpyBody::owned(
            cx,
            mesh,
            boundary,
            mat,
            curve,
            rho,
            &[PatchPort::Trace("x_max")],
            config,
            LinearConfig {
                tolerance: 1.0e-13,
                max_iterations: 4000,
                restart: 20,
            },
        )
        .unwrap()
    });
    let init: Vec<f64> = xs
        .iter()
        .map(|&x| cp * (diffusion_temperature(x, 0.0) - reference_k))
        .collect();
    let report = with_cx(1108, |cx| {
        check_temporal_order(
            &body,
            "enthalpy-body-neumann-eigenmode",
            &init,
            1.0 / diffusion_decay_rate(),
            &DIFFUSION_STEP_COUNTS,
            1.0,
            |_, _, inputs| inputs.fill(0.0),
            |state, time| {
                let temperature: Vec<_> = state
                    .iter()
                    .map(|&h| {
                        body.phase_curve()
                            .temperature_at_specific_enthalpy(h)
                            .unwrap()
                    })
                    .collect();
                diffusion_temperature_error(&temperature, &xs, time)
            },
            cx,
        )
    })
    .expect("EnthalpyBody BackwardEuler diffusion must converge at 1st order");
    let row = measured_row(
        name,
        "enthalpy_body_diffusion_decay_temporal_order",
        &report.verdict,
    );
    (row, report.verdict)
}
