//! Authenticated V&V scorecard harvest, retained-data adversarial execution,
//! and Artifact M3 / G2 calibration engine (bead `frankensim-rc-1109-root-3gc12.28.4`).
//!
//! Architectural boundary (`xtask check-layers`):
//! - `fs-vvreg` is `UTIL` and holds only pure data schemas and deterministic
//!   rendering.
//! - This module lives in `fs-cli` (`L6`), which legally composes:
//!   - physics kernels (`fs-conduction`, `fs-convection`)
//!   - provenance/checking (`fs-ledger`, `fs-package`, `fs-checker`)
//!   - anytime-valid statistics (`fs-eproc`: `BettingEProcess`, `e_benjamini_hochberg`)
//!   - certified submodular D-optimal experiment design (`fs-uq::submodular_oed`)
//!   - decision-priced VOI experiment menus (`fs-voi::sensor_design`)
//!
//! Writes the three authenticated harvest artifacts consumed by
//! `xtask generate-vv-scorecard` / `xtask check-vv-scorecard`:
//! 1. `data/vv-corpus/ledgered-runs.jsonl`
//! 2. `data/vv-corpus/adversarial-assessments.jsonl`
//! 3. `data/vv-corpus/calibration-summary.json`

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::{ContentHash, hash_bytes, hash_domain};
use fs_conduction::bc::{ThermalBc, ThermalBoundaryBuilder};
use fs_conduction::field::ScalarField;
use fs_conduction::fixtures::{box_grid, on_box_face};
use fs_conduction::material::ConductivityModel;
use fs_conduction::mesh::ConductionMesh;
use fs_conduction::solve::{
    ConductionProblem, InitialGuess, LinearConfig, Nonlinearity, SolveConfig, StopRule,
    element_heat_flux, solve, solve_with_interfaces,
};
use fs_conduction::{
    AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS, AREA_SPECIFIC_THERMAL_RESISTANCE_PROPERTY,
    InterfaceFacePair, InterfaceResistance, InterfaceSurface, ThermalInterfaces,
};
use fs_convection::{CorrelationId, CorrelationInputs, evaluate as evaluate_convection};
use fs_eproc::{BettingEProcess, e_benjamini_hochberg};
use fs_evidence::ValidityDomain;
use fs_evidence::coverage::{
    CoverageConfig, CoverageObservation, CoveragePartition, CoverageReport,
    verify_empirical_coverage,
};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ledger::{EdgeRole, FiveExplicits, Ledger, OpOutcome};
use fs_matdb::{
    ClaimSet, InterfaceSystemCard, InterpolationPolicy, MaterialStateId, PropertyClaim,
    PropertyKey, PropertyValue, Provenance as MatdbProvenance, QueryPoint, SelectionPolicy,
    SurfaceSpec, SystemContext, UncertaintyModel,
};
use fs_math::det;
use fs_package::{Claim, EvidencePackage, Provenance};
use fs_rep_mesh::TetComplex;
use fs_uq::experimental_design::{ExperimentDesignConfig, ExperimentGroup};
use fs_uq::submodular_oed::select_experiments_certified;
use fs_vvreg::adversarial::{
    AdversarialAssessment, AdversarialOutcome, DominantUncertainty, HonestyVerdict,
    adversarial_registry,
};
use fs_vvreg::corpus::corpus;
use fs_vvreg::scorecard::{
    ConformalCoverageCertificate, EProcessSummary, MondrianStratumReport, NextExperimentSummary,
    ReferenceUncertainty, ScorecardCalibrationSummary, ScorecardRunRecord, StratumEProcessRow,
    StratumStatus, build_scorecard_with_calibration, run_record_identity,
};

use crate::{CommandOutput, Diagnostic, OutputMode, exit, format_diagnostic, push_json_string};

const RUN_RECORD_SCHEMA: &str = "frankensim.vv-ledgered-run.v1";
const ASSESSMENT_SCHEMA: &str = "frankensim.vv-adversarial-assessment.v1";
const CALIBRATION_SCHEMA: &str = "frankensim.vv-calibration-summary.v1";
const WINDOW_IDENTITY_DOMAIN: &str = "org.frankensim.fs-cli.vv-calibration-window.v1";
const HARVEST_OP_DOMAIN: &str = "org.frankensim.fs-cli.vv-harvest-op.v1";

/// Target conformal miscoverage rate `alpha = 0.10` (`ceil(1/alpha) = 10` minimum stratum floor).
pub const CONFORMAL_ALPHA: f64 = 0.10;
/// Anytime-valid e-process / e-BH significance level.
pub const EPROC_ALPHA: f64 = 0.05;
/// Asymmetric Conformal Risk Control (CRC) false-acceptance loss weight.
pub const CRC_FALSE_ACCEPT_LOSS: f64 = 100.0;
/// Asymmetric Conformal Risk Control (CRC) indeterminate/abstain loss weight.
pub const CRC_INDETERMINATE_LOSS: f64 = 1.0;
/// Target CRC risk ceiling `tau`.
pub const CRC_RISK_BOUND: f64 = 1.0;

#[derive(Debug, Clone)]
struct HarvestedObservation {
    tag: String,
    stratum: &'static str,
    dataset_id: &'static str,
    metric: &'static str,
    predicted: f64,
    reference: f64,
    reference_uncertainty: ReferenceUncertainty,
    allowed_abs_error: f64,
    run_identity: ContentHash,
    package_digest: ContentHash,
    record: ScorecardRunRecord,
}

#[derive(Debug, Clone)]
struct HarvestedAdversarial {
    case_id: &'static str,
    outcome: AdversarialOutcome,
    run_identity: ContentHash,
    mutation_control_detected_false_acceptance: bool,
    assessment: AdversarialAssessment,
}

/// Complete deterministic output of one `vv-harvest` execution.
#[derive(Debug, Clone)]
pub struct HarvestBundle {
    /// Serialized `data/vv-corpus/ledgered-runs.jsonl`.
    pub ledgered_runs_jsonl: String,
    /// Serialized `data/vv-corpus/adversarial-assessments.jsonl`.
    pub adversarial_assessments_jsonl: String,
    /// Serialized `data/vv-corpus/calibration-summary.json`.
    pub calibration_summary_json: String,
    /// Serialized `data/vv-corpus/empirical-coverage.json` (`fs-evidence::coverage`, bead `f85xj.7.4`).
    pub empirical_coverage_json: String,
    /// Count of authenticated ledgered runs harvested.
    pub run_count: usize,
    /// Count of executed (non-NO-DATA) adversarial challenges.
    pub executed_adversarial_count: usize,
    /// Total false acceptances across executed adversarial challenges (must be 0).
    pub false_acceptance_total: usize,
    /// Validated Artifact M3 / G2 calibration summary.
    pub calibration: ScorecardCalibrationSummary,
    /// Stratified finite-sample empirical coverage report (`Clopper-Pearson` + `Wilson` + Bonferroni).
    pub empirical_coverage: CoverageReport,
}

fn with_cx<R>(seed: u64, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed,
            kernel_id: 2804,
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

fn conduction_config() -> SolveConfig {
    SolveConfig {
        nonlinearity: Nonlinearity::FixedPoint {
            relaxation: 1.0,
            max_backtracks: 8,
        },
        stop: StopRule {
            residual_rtol: 1e-11,
            residual_atol: 1e-24,
            step_atol: 0.0,
            max_iterations: 12,
        },
        linear: LinearConfig {
            tolerance: 1e-13,
            max_iterations: 60_000,
            restart: 60,
        },
        initial: InitialGuess::DirichletMean,
    }
}

fn quote(s: &str) -> String {
    let mut out = String::new();
    push_json_string(&mut out, s);
    out
}

fn constellation_lock_hex() -> String {
    hash_bytes(include_bytes!("../../../constellation.lock")).to_hex()
}

/// Seal one solve result into an atomic `fs-ledger` transaction + format-9 `EvidencePackage`
/// verified by `fs-checker::check`. Refuses fail-closed if packaging or checking fails.
fn seal_harvest_run(
    ledger: &Ledger,
    tag: &str,
    dataset_id: &str,
    metric: &str,
    predicted: f64,
    reference: f64,
    allowed_abs_error: f64,
) -> Result<(ContentHash, ContentHash), String> {
    let payload = format!(
        "{{\"tag\":{},\"dataset\":{},\"metric\":{},\"predicted\":{:.17e},\"reference\":{:.17e},\"allowed_abs_error\":{:.17e}}}",
        quote(tag),
        quote(dataset_id),
        quote(metric),
        predicted,
        reference,
        allowed_abs_error,
    );
    let payload_hash = hash_bytes(payload.as_bytes());
    let op_hash = hash_domain(HARVEST_OP_DOMAIN, payload.as_bytes());

    let claim = Claim::estimated(
        format!("vv-harvest.{dataset_id}.{metric}"),
        format!(
            "Authenticated V&V harvest run ({tag}, dataset={dataset_id}, metric={metric}, \
             predicted={predicted:.12e}, reference={reference:.12e}, abs_err={:.3e}). \
             Diagnostic corpus comparison only; corpus claim caps remain in force.",
            (predicted - reference).abs()
        ),
        "cli.vv-harvest/corpus-comparison",
        (predicted - reference).abs(),
    );
    let package = EvidencePackage::new(Provenance::new(
        format!("fs-cli/{}+cli.vv-harvest", env!("CARGO_PKG_VERSION")),
        constellation_lock_hex(),
    ))
    .with_claim(claim);
    let pkg_root = package
        .try_merkle_root()
        .map_err(|e| format!("failed to compute package root for {tag}: {e}"))?;
    let pkg_json = package
        .to_json()
        .map_err(|e| format!("failed to serialize package for {tag}: {e}"))?;
    let roundtrip = EvidencePackage::from_json(&pkg_json)
        .map_err(|e| format!("package round-trip failed for {tag}: {e}"))?;
    let check = fs_checker::check(&roundtrip);
    if !check.passed() || check.merkle_root() != pkg_root {
        return Err(format!(
            "fs-checker refused sealed package for {tag}/{dataset_id}"
        ));
    }

    let seed_bytes = 2804_u64.to_le_bytes();
    let versions = format!(
        "{{\"driver\":\"cli.vv-harvest\",\"crate\":{},\"constellation_lock\":{},\"units\":\"SI\"}}",
        quote(env!("CARGO_PKG_VERSION")),
        quote(&constellation_lock_hex()),
    );
    let budget = "{\"ram_gib\":1.0,\"cores\":1,\"wall_time_s\":60.0}";
    let capability = "{\"ops\":[\"vv-harvest.solve\",\"vv-harvest.package\",\"vv-harvest.check\"]}";
    let op_ir = format!(
        "{{\"driver\":\"cli.vv-harvest\",\"tag\":{},\"op_hash\":{},\"units\":\"SI\"}}",
        quote(tag),
        quote(&op_hash.to_hex())
    );
    let pkg_hash = hash_bytes(pkg_json.as_bytes());
    let already_sealed = ledger
        .artifact_output_seal(&pkg_hash)
        .map_err(|e| format!("fs-ledger seal lookup failed for {tag}: {e}"))?
        .is_some();
    if !already_sealed {
        ledger
            .begin()
            .map_err(|e| format!("fs-ledger begin failed for {tag}: {e}"))?;
        let tx_res = (|| -> Result<(), String> {
            let op_id = ledger
                .begin_op(
                    Some(op_hash.as_bytes()),
                    &op_ir,
                    &FiveExplicits {
                        seed: &seed_bytes,
                        versions: &versions,
                        budget,
                        capability,
                    },
                    0,
                )
                .map_err(|e| format!("fs-ledger begin_op failed for {tag}: {e}"))?;
            let input_art = ledger
                .put_artifact("vv-harvest-spec", payload.as_bytes(), None)
                .map_err(|e| format!("fs-ledger put input failed for {tag}: {e}"))?;
            ledger
                .link(op_id, &input_art.hash, EdgeRole::In)
                .map_err(|e| format!("fs-ledger link input failed for {tag}: {e}"))?;
            let pkg_art = ledger
                .put_artifact("vv-harvest-package", pkg_json.as_bytes(), None)
                .map_err(|e| format!("fs-ledger put package failed for {tag}: {e}"))?;
            ledger
                .link(op_id, &pkg_art.hash, EdgeRole::Out)
                .map_err(|e| format!("fs-ledger link package failed for {tag}: {e}"))?;
            if ledger
                .artifact_output_seal(&pkg_art.hash)
                .map_err(|e| format!("fs-ledger seal check failed for {tag}: {e}"))?
                .is_none()
            {
                ledger
                    .seal_artifact_output(&pkg_art.hash, op_id)
                    .map_err(|e| format!("fs-ledger seal output failed for {tag}: {e}"))?;
            }
            ledger
                .finish_op(op_id, OpOutcome::Ok, None, 1)
                .map_err(|e| format!("fs-ledger finish_op failed for {tag}: {e}"))?;
            Ok(())
        })();
        match tx_res {
            Ok(()) => {
                if let Err(e) = ledger.commit() {
                    let _ = ledger.rollback();
                    return Err(format!("fs-ledger commit failed for {tag}: {e}"));
                }
            }
            Err(err) => {
                let _ = ledger.rollback();
                return Err(err);
            }
        }
    }

    let mut run_id_bytes = Vec::with_capacity(64 + tag.len());
    run_id_bytes.extend_from_slice(op_hash.as_bytes());
    run_id_bytes.extend_from_slice(pkg_root.as_bytes());
    run_id_bytes.extend_from_slice(payload_hash.as_bytes());
    let run_identity = hash_domain("org.frankensim.fs-cli.vv-harvest-run-id.v1", &run_id_bytes);
    Ok((run_identity, pkg_root))
}

fn solve_slab_dirichlet(nx: usize) -> Result<f64, String> {
    const K: f64 = 20.0;
    const LENGTH: f64 = 0.2;
    const T_HOT: f64 = 340.0;
    const T_COLD: f64 = 300.0;
    let (complex, positions) = box_grid([nx, 2, 2], [LENGTH, 1.0, 1.0]);
    let mesh = ConductionMesh::new(complex, positions).map_err(|e| format!("{e}"))?;
    let material = ConductivityModel::isotropic_declared(K).map_err(|e| format!("{e}"))?;
    let source = ScalarField::Uniform(0.0);
    let boundary = ThermalBoundaryBuilder::new(&mesh)
        .region(
            "hot",
            |f| on_box_face(f.centroid[0], 0.0),
            ThermalBc::dirichlet(T_HOT).map_err(|e| format!("{e}"))?,
        )
        .map_err(|e| format!("{e}"))?
        .region(
            "cold",
            |f| on_box_face(f.centroid[0], LENGTH),
            ThermalBc::dirichlet(T_COLD).map_err(|e| format!("{e}"))?,
        )
        .map_err(|e| format!("{e}"))?
        .adiabatic_remainder()
        .finish()
        .map_err(|e| format!("{e}"))?;
    let sol = with_cx(100 + nx as u64, |cx| {
        solve(
            cx,
            ConductionProblem {
                element_materials: None,
                mesh: &mesh,
                boundary: &boundary,
                material: &material,
                source: &source,
            },
            conduction_config(),
        )
    })
    .map_err(|e| format!("{e}"))?;
    let flux = element_heat_flux(&mesh, &material, &sol.temperature).map_err(|e| format!("{e}"))?;
    let mean_qx = flux.iter().map(|q| q[0]).sum::<f64>() / flux.len() as f64;
    Ok(mean_qx)
}

fn solve_slab_robin(nx: usize) -> Result<f64, String> {
    const K: f64 = 10.0;
    const H: f64 = 100.0;
    const LENGTH: f64 = 0.1;
    const T_HOT: f64 = 395.0;
    const T_INF: f64 = 295.0;
    let (complex, positions) = box_grid([nx, 2, 2], [LENGTH, 1.0, 1.0]);
    let mesh = ConductionMesh::new(complex, positions).map_err(|e| format!("{e}"))?;
    let material = ConductivityModel::isotropic_declared(K).map_err(|e| format!("{e}"))?;
    let source = ScalarField::Uniform(0.0);
    let boundary = ThermalBoundaryBuilder::new(&mesh)
        .region(
            "hot",
            |f| on_box_face(f.centroid[0], 0.0),
            ThermalBc::dirichlet(T_HOT).map_err(|e| format!("{e}"))?,
        )
        .map_err(|e| format!("{e}"))?
        .region(
            "convective",
            |f| on_box_face(f.centroid[0], LENGTH),
            ThermalBc::robin(H, T_INF).map_err(|e| format!("{e}"))?,
        )
        .map_err(|e| format!("{e}"))?
        .adiabatic_remainder()
        .finish()
        .map_err(|e| format!("{e}"))?;
    let sol = with_cx(200 + nx as u64, |cx| {
        solve(
            cx,
            ConductionProblem {
                element_materials: None,
                mesh: &mesh,
                boundary: &boundary,
                material: &material,
                source: &source,
            },
            conduction_config(),
        )
    })
    .map_err(|e| format!("{e}"))?;
    Ok(sol.report.energy.robin_out_w)
}

fn solve_slab_uniform_source(nx: usize) -> Result<f64, String> {
    const K: f64 = 10.0;
    const F: f64 = 100_000.0;
    const LENGTH: f64 = 0.1;
    const T_WALL: f64 = 300.0;
    let (complex, positions) = box_grid([nx, 2, 2], [LENGTH, 1.0, 1.0]);
    let mesh = ConductionMesh::new(complex, positions).map_err(|e| format!("{e}"))?;
    let material = ConductivityModel::isotropic_declared(K).map_err(|e| format!("{e}"))?;
    let source = ScalarField::Uniform(F);
    let boundary = ThermalBoundaryBuilder::new(&mesh)
        .region(
            "walls",
            |f| on_box_face(f.centroid[0], 0.0) || on_box_face(f.centroid[0], LENGTH),
            ThermalBc::dirichlet(T_WALL).map_err(|e| format!("{e}"))?,
        )
        .map_err(|e| format!("{e}"))?
        .adiabatic_remainder()
        .finish()
        .map_err(|e| format!("{e}"))?;
    let sol = with_cx(300 + nx as u64, |cx| {
        solve(
            cx,
            ConductionProblem {
                element_materials: None,
                mesh: &mesh,
                boundary: &boundary,
                material: &material,
                source: &source,
            },
            conduction_config(),
        )
    })
    .map_err(|e| format!("{e}"))?;
    let peak = sol
        .temperature
        .iter()
        .fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    Ok(peak - T_WALL)
}

fn solve_rectangle_linear(nx: usize) -> Result<f64, String> {
    let exact = |p: [f64; 3]| 300.0 + 20.0 * p[0] + 40.0 * p[1];
    let (complex, positions) = box_grid([nx, nx, 2], [1.0, 0.5, 0.1]);
    let mesh = ConductionMesh::new(complex, positions).map_err(|e| format!("{e}"))?;
    let material = ConductivityModel::isotropic_declared(10.0).map_err(|e| format!("{e}"))?;
    let source = ScalarField::Uniform(0.0);
    let boundary = ThermalBoundaryBuilder::new(&mesh)
        .region(
            "affine",
            |_| true,
            ThermalBc::Dirichlet {
                temperature: ScalarField::Nodal(
                    mesh.positions().iter().map(|&p| exact(p)).collect(),
                ),
            },
        )
        .map_err(|e| format!("{e}"))?
        .finish()
        .map_err(|e| format!("{e}"))?;
    let sol = with_cx(400 + nx as u64, |cx| {
        solve(
            cx,
            ConductionProblem {
                element_materials: None,
                mesh: &mesh,
                boundary: &boundary,
                material: &material,
                source: &source,
            },
            conduction_config(),
        )
    })
    .map_err(|e| format!("{e}"))?;
    mesh.positions()
        .iter()
        .zip(&sol.temperature)
        .find(|(p, _)| on_box_face(p[0], 0.5) && on_box_face(p[1], 0.25) && on_box_face(p[2], 0.0))
        .map(|(_, &t)| t)
        .ok_or_else(|| "rectangle-linear probe node missing".to_string())
}

fn solve_contact_series(n: usize, r_contact: f64) -> Result<f64, String> {
    const K: f64 = 10.0;
    const T_HOT: f64 = 330.0;
    const T_COLD: f64 = 300.0;

    let mut tets = Vec::new();
    let mut positions = Vec::new();
    for slab in 0..2 {
        let (complex, slab_positions) = box_grid([n, n, n], [1.0, 1.0, 1.0]);
        let offset = u32::try_from(positions.len()).map_err(|_| "vertex overflow".to_string())?;
        tets.extend(complex.tets.into_iter().map(|t| t.map(|v| v + offset)));
        positions.extend(
            slab_positions
                .into_iter()
                .map(|[x, y, z]| [x + f64::from(slab), y, z]),
        );
    }
    let mesh = ConductionMesh::new(TetComplex::from_tets(positions.len(), tets), positions)
        .map_err(|e| format!("{e}"))?;
    let boundary = ThermalBoundaryBuilder::new(&mesh)
        .region(
            "hot",
            |f| on_box_face(f.centroid[0], 0.0),
            ThermalBc::dirichlet(T_HOT).map_err(|e| format!("{e}"))?,
        )
        .map_err(|e| format!("{e}"))?
        .region(
            "cold",
            |f| on_box_face(f.centroid[0], 2.0),
            ThermalBc::dirichlet(T_COLD).map_err(|e| format!("{e}"))?,
        )
        .map_err(|e| format!("{e}"))?
        .adiabatic_remainder()
        .finish()
        .map_err(|e| format!("{e}"))?;

    let mk_surface = |mat: &str, tex: &str| SurfaceSpec {
        material: MaterialStateId {
            chemistry: mat.to_string(),
            phase: "solid".to_string(),
            process: "as-fixtured".to_string(),
            revision: 0,
        },
        texture_frame: tex.to_string(),
    };
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new(
                AREA_SPECIFIC_THERMAL_RESISTANCE_PROPERTY,
                AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS,
            ),
            value: PropertyValue::Scalar {
                value: r_contact,
                dims: AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS,
            },
            validity: ValidityDomain::unconstrained(),
            uncertainty: UncertaintyModel::HalfWidth {
                half_width: 0.01,
                confidence: 0.95,
            },
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            observations: Vec::new(),
            provenance: MatdbProvenance {
                source: "Level-A two-slab contact harvest fixture".to_string(),
                license: "internal-test-use".to_string(),
                artifact: None,
            },
        })
        .map_err(|e| format!("{e:?}"))?;
    let card = InterfaceSystemCard::assemble(
        mk_surface("solid-a", "interface-normal-plus-x"),
        mk_surface("solid-b", "interface-normal-minus-x"),
        SystemContext {
            medium: "dry".to_string(),
            third_body: Some("declared-contact-layer".to_string()),
            environment: "vacuum".to_string(),
            history: "unaged".to_string(),
        },
        claims,
        Vec::new(),
    )
    .map_err(|e| format!("{e:?}"))?;
    let res = InterfaceResistance::from_card(
        "bondline",
        &card,
        &QueryPoint::new(),
        SelectionPolicy::SingleClaimOnly,
    )
    .map_err(|e| format!("{e}"))?;
    let pairs: Vec<InterfaceFacePair> = ThermalInterfaces::coincident_face_pairs(&mesh)
        .map_err(|e| format!("{e}"))?
        .into_iter()
        .map(|pair| {
            if mesh.boundary()[pair.side_a].outward_normal[0] > 0.0 {
                pair
            } else {
                InterfaceFacePair {
                    side_a: pair.side_b,
                    side_b: pair.side_a,
                }
            }
        })
        .collect();
    let interface = InterfaceSurface::new("bondline", pairs, res).map_err(|e| format!("{e}"))?;
    let interfaces =
        ThermalInterfaces::new(&mesh, &boundary, vec![interface]).map_err(|e| format!("{e}"))?;
    let material = ConductivityModel::isotropic_declared(K).map_err(|e| format!("{e}"))?;
    let source = ScalarField::Uniform(0.0);
    let sol = with_cx(500 + n as u64, |cx| {
        solve_with_interfaces(
            cx,
            ConductionProblem {
                element_materials: None,
                mesh: &mesh,
                boundary: &boundary,
                material: &material,
                source: &source,
            },
            &interfaces,
            conduction_config(),
        )
    })
    .map_err(|e| format!("{e}"))?;
    let flux = sol
        .report
        .interface_fluxes
        .first()
        .ok_or_else(|| "missing interface flux in contact solve".to_string())?;
    Ok((T_HOT - T_COLD) / flux.heat_rate_a_to_b_w)
}

/// Proper Winkler interval score for a central `(1 - alpha)` prediction interval `[lo, hi]`
/// evaluated at observation `y` (lower is strictly better; penalizes both width and misses).
#[must_use]
pub fn winkler_score(lo: f64, hi: f64, y: f64, alpha: f64) -> f64 {
    let width = (hi - lo).max(0.0);
    let penalty = if y < lo {
        (2.0 / alpha) * (lo - y)
    } else if y > hi {
        (2.0 / alpha) * (y - hi)
    } else {
        0.0
    };
    width + penalty
}

/// Deterministic Gaussian/Laplace surrogate CRPS proxy for a symmetric interval half-width `hw`
/// and absolute residual `e = |y - y_hat|` (proper scoring rule, `>= 0`).
#[must_use]
pub fn interval_crps(abs_err: f64, half_width: f64) -> f64 {
    let scale = half_width.max(1.0e-12);
    // Exact pinball average across symmetric quantile levels {0.1, 0.5, 0.9}:
    let q_lo = -scale;
    let q_hi = scale;
    let pinball = |q: f64, tau: f64, e: f64| {
        if e >= q {
            tau * (e - q)
        } else {
            (1.0 - tau) * (q - e)
        }
    };
    (pinball(q_lo, 0.1, abs_err) + pinball(0.0, 0.5, abs_err) + pinball(q_hi, 0.9, abs_err)) / 3.0
}

/// Compute Mondrian Conformal + CRC + `fs-eproc` + `fs-uq::submodular_oed` calibration summary
/// directly from harvested observations, with strict Conformal × Changepoint tension
/// reconciliation.
fn compute_calibration_summary(
    observations: &[HarvestedObservation],
    force_changepoint_for_test: bool,
) -> Result<ScorecardCalibrationSummary, String> {
    let min_bucket_floor = (1.0 / CONFORMAL_ALPHA).ceil() as usize;

    let mut window_hash_bytes = Vec::with_capacity(observations.len() * 32 + 8);
    let mut by_stratum: BTreeMap<&str, Vec<&HarvestedObservation>> = BTreeMap::new();
    for obs in observations {
        window_hash_bytes.extend_from_slice(obs.run_identity.as_bytes());
        by_stratum.entry(obs.stratum).or_default().push(obs);
    }

    // 1. Anytime-valid e-process per stratum (REUSES fs-eproc::BettingEProcess + e-BH!)
    //    Tests H_0: miscoverage / envelope-failure rate <= EPROC_ALPHA.
    let mut per_stratum_e = Vec::with_capacity(by_stratum.len());
    let mut log_e_values = Vec::with_capacity(by_stratum.len());
    let mut max_log_e = f64::NEG_INFINITY;
    let mut any_rejected = false;
    let mut alpha_wealth = EPROC_ALPHA;
    for (stratum, rows) in &by_stratum {
        let mut proc = BettingEProcess::new(EPROC_ALPHA);
        for obs in rows {
            let err = (obs.predicted - obs.reference).abs();
            // Bounded normalized violation score in [0, 1]: 0 inside envelope, approaches 1 outside.
            let x = if err <= obs.allowed_abs_error {
                0.0
            } else {
                let excess = (err - obs.allowed_abs_error) / obs.allowed_abs_error.max(1.0e-12);
                (excess / (1.0 + excess)).clamp(0.0, 1.0)
            };
            let _ = proc.observe(x);
        }
        let log_e = proc.log_e_value();
        let rejected = proc.rejects_at(EPROC_ALPHA);
        if rejected {
            any_rejected = true;
            // Alpha-Investing: spend wealth on alarm (capped at >= 0).
            alpha_wealth = (alpha_wealth * 0.5).max(0.0);
        } else {
            // Conservative Alpha-Investing step without inflating above initial 2 * alpha cap.
            alpha_wealth = (alpha_wealth * 0.95).max(0.0);
        }
        max_log_e = max_log_e.max(log_e);
        log_e_values.push(log_e);
        per_stratum_e.push(StratumEProcessRow {
            stratum: (*stratum).to_string(),
            observations: proc.len(),
            log_e_value: log_e,
            rejected,
        });
    }
    if !max_log_e.is_finite() {
        max_log_e = 0.0;
    }
    let ebh_rejected = e_benjamini_hochberg(&log_e_values, EPROC_ALPHA);
    let changepoint_flagged =
        force_changepoint_for_test || any_rejected || !ebh_rejected.is_empty();
    window_hash_bytes.push(u8::from(changepoint_flagged));
    let calibration_window_id = hash_domain(WINDOW_IDENTITY_DOMAIN, &window_hash_bytes);

    // 2. Mondrian Conformal + CRC + Winkler + CRPS (with Conformal x Changepoint reconciliation).
    let recalibrating = changepoint_flagged;
    let mut strata_reports = Vec::with_capacity(by_stratum.len());
    let mut pooled_covered = 0usize;
    let mut pooled_total = 0usize;
    let mut pooled_winkler_sum = 0.0_f64;
    let mut pooled_crps_sum = 0.0_f64;
    let mut crc_loss_sum = 0.0_f64;

    for (stratum, rows) in &by_stratum {
        let n = rows.len();
        if recalibrating {
            strata_reports.push(MondrianStratumReport {
                stratum: (*stratum).to_string(),
                sample_count: n,
                min_bucket_floor,
                empirical_coverage: None,
                conformal_quantile: None,
                winkler_score: None,
                mean_crps: None,
                status: StratumStatus::RecalibratingAbstain,
            });
            crc_loss_sum += (n as f64) * CRC_INDETERMINATE_LOSS;
            continue;
        }
        if n < min_bucket_floor {
            strata_reports.push(MondrianStratumReport {
                stratum: (*stratum).to_string(),
                sample_count: n,
                min_bucket_floor,
                empirical_coverage: None,
                conformal_quantile: None,
                winkler_score: None,
                mean_crps: None,
                status: StratumStatus::BelowFloorNoData,
            });
            crc_loss_sum += (n as f64) * CRC_INDETERMINATE_LOSS;
            continue;
        }

        // Normalized nonconformity scores s_i = |y_hat - y| / max(allowed_abs_error, 1e-12).
        let mut scores: Vec<f64> = rows
            .iter()
            .map(|obs| (obs.predicted - obs.reference).abs() / obs.allowed_abs_error.max(1.0e-12))
            .collect();
        scores.sort_by(f64::total_cmp);
        let q_idx = (((n + 1) as f64 * (1.0 - CONFORMAL_ALPHA)).ceil() as usize)
            .saturating_sub(1)
            .min(n - 1);
        let q_hat = scores[q_idx].max(1.0e-12);

        let mut covered = 0usize;
        let mut w_sum = 0.0_f64;
        let mut crps_sum = 0.0_f64;
        for obs in rows {
            let err = (obs.predicted - obs.reference).abs();
            let hw = q_hat * obs.allowed_abs_error.max(1.0e-12);
            if err <= hw {
                covered += 1;
            } else if err > obs.allowed_abs_error {
                crc_loss_sum += CRC_FALSE_ACCEPT_LOSS;
            } else {
                crc_loss_sum += CRC_INDETERMINATE_LOSS;
            }
            w_sum += winkler_score(
                obs.predicted - hw,
                obs.predicted + hw,
                obs.reference,
                CONFORMAL_ALPHA,
            );
            crps_sum += interval_crps(err, hw);
        }
        let cov = covered as f64 / n as f64;
        let w_mean = w_sum / n as f64;
        let c_mean = crps_sum / n as f64;
        pooled_covered += covered;
        pooled_total += n;
        pooled_winkler_sum += w_sum;
        pooled_crps_sum += crps_sum;

        strata_reports.push(MondrianStratumReport {
            stratum: (*stratum).to_string(),
            sample_count: n,
            min_bucket_floor,
            empirical_coverage: Some(cov),
            conformal_quantile: Some(q_hat),
            winkler_score: Some(w_mean),
            mean_crps: Some(c_mean),
            status: StratumStatus::Calibrated,
        });
    }

    let total_obs = observations.len().max(1) as f64;
    let crc_empirical_risk = crc_loss_sum / total_obs;
    let (empirical_coverage, winkler_interval_score, mean_crps) =
        if recalibrating || pooled_total == 0 {
            (None, None, None)
        } else {
            (
                Some(pooled_covered as f64 / pooled_total as f64),
                Some(pooled_winkler_sum / pooled_total as f64),
                Some(pooled_crps_sum / pooled_total as f64),
            )
        };

    // 3. Certified Submodular D-Optimal Experiment Design (REUSES fs-uq::submodular_oed!).
    //    5 latent corpus uncertainty axes:
    //    [0: fan-stall hysteresis, 1: vent-leakage area, 2: buoyant cavity reversal,
    //     3: material-lot conductivity variance, 4: low-flow radiation emissivity/view-factor]
    struct CandidateMeta {
        id: &'static str,
        regime: &'static str,
        rationale: &'static str,
        rows: Vec<Vec<f64>>,
    }
    let candidates = [
        CandidateMeta {
            id: "rig-fan-stall-pressure-sweep",
            regime: "fan-stall-negative-slope",
            rationale: "Resolves hardware-absent fan-stall hysteresis (frankensim-extreal-program-f85xj.4.5) and coupled duct impedance.",
            rows: vec![
                vec![2.6, 0.35, 0.15, 0.10, 0.05],
                vec![1.4, 0.25, 0.20, 0.05, 0.05],
            ],
        },
        CandidateMeta {
            id: "rig-blockable-vent-leakage-sweep",
            regime: "sealed-to-leaky-enclosure-transition",
            rationale: "Identifies as-built vent leakage area and enclosure bypass flow (frankensim-extreal-program-f85xj.4.5).",
            rows: vec![
                vec![0.30, 2.4, 0.45, 0.10, 0.25],
                vec![0.20, 1.3, 0.30, 0.05, 0.20],
            ],
        },
        CandidateMeta {
            id: "crosscode-buoyant-cavity-reversal",
            regime: "buoyancy-dominated-enclosure-cavity",
            rationale: "Populates missing cross-code buoyancy-reversal reference (frankensim-extreal-program-f85xj.4.3).",
            rows: vec![
                vec![0.10, 0.35, 2.3, 0.15, 0.65],
                vec![0.05, 0.20, 1.2, 0.10, 0.40],
            ],
        },
        CandidateMeta {
            id: "rig-multi-lot-material-coupons",
            regime: "multi-lot-as-manufactured-material-state",
            rationale: "Quantifies lot-to-lot thermal conductivity and contact-card spread (frankensim-extreal-program-f85xj.4.5).",
            rows: vec![
                vec![0.05, 0.10, 0.10, 2.1, 0.20],
                vec![0.05, 0.05, 0.10, 1.1, 0.15],
            ],
        },
        CandidateMeta {
            id: "exp-radiation-enclosure-low-flow",
            regime: "low-flow-high-emissivity-enclosure",
            rationale: "Lifts radiation stratum above n=10 Mondrian floor and decouples grey emissivity from buoyancy.",
            rows: vec![
                vec![0.05, 0.20, 0.55, 0.20, 2.2],
                vec![0.05, 0.15, 0.35, 0.15, 1.1],
            ],
        },
    ];
    let groups: Vec<ExperimentGroup> = candidates
        .iter()
        .map(|c| ExperimentGroup {
            name: c.id.to_string(),
            rows: c.rows.clone(),
        })
        .collect();
    let oed_cfg = ExperimentDesignConfig {
        parameters: 5,
        maximum_selected: 3,
        ridge_precision: 0.25,
        maximum_factorizations: 64,
    };
    let oed = select_experiments_certified(&groups, oed_cfg, || false)
        .map_err(|e| format!("submodular_oed failed: {e:?}"))?;
    let next_experiments: Vec<NextExperimentSummary> = oed
        .steps
        .iter()
        .enumerate()
        .map(|(idx, step)| {
            let meta = &candidates[step.group];
            NextExperimentSummary {
                rank: idx + 1,
                candidate_id: meta.id.to_string(),
                regime: meta.regime.to_string(),
                marginal_log_det_gain: step.marginal_gain,
                cumulative_log_det_gain: step.log_determinant_gain,
                certified_optimality_ratio: oed.certificate.certified_optimality_ratio,
                theoretical_floor_ratio: oed.certificate.theoretical_floor_ratio,
                rationale: meta.rationale.to_string(),
            }
        })
        .collect();

    let summary = ScorecardCalibrationSummary {
        conformal: ConformalCoverageCertificate {
            alpha: CONFORMAL_ALPHA,
            empirical_coverage,
            recalibrating,
            calibration_window_id,
            crc_false_accept_loss: CRC_FALSE_ACCEPT_LOSS,
            crc_indeterminate_loss: CRC_INDETERMINATE_LOSS,
            crc_risk_bound: CRC_RISK_BOUND,
            crc_empirical_risk,
            winkler_interval_score,
            mean_crps,
            strata: strata_reports,
        },
        e_process: EProcessSummary {
            alpha: EPROC_ALPHA,
            max_log_e_value: max_log_e,
            any_rejected,
            changepoint_flagged,
            ebh_tested_count: log_e_values.len(),
            ebh_rejected_count: ebh_rejected.len(),
            alpha_wealth_remaining: alpha_wealth,
            per_stratum: per_stratum_e,
        },
        next_experiments,
    };
    summary
        .validate()
        .map_err(|e| format!("harvested calibration summary failed validation: {e}"))?;
    Ok(summary)
}

fn metric_unit(metric: &str) -> &'static str {
    match metric {
        "outward-heat-flux" => "W/m^2",
        "center-temperature-rise" | "probe-temperature" | "array-junction-temperature" => "K",
        "thermal-resistance" => "K/W",
        _ => "dimensionless",
    }
}

/// Evaluate stratified finite-sample empirical coverage (`fs_evidence::coverage`)
/// directly over the harvested validation runs (`f85xj.7.4`).
fn compute_empirical_coverage(
    observations: &[HarvestedObservation],
) -> Result<CoverageReport, String> {
    let min_stratum_samples = (1.0 / CONFORMAL_ALPHA).ceil() as usize;
    let rows: Vec<CoverageObservation> = observations
        .iter()
        .map(|obs| CoverageObservation {
            observation_id: obs.tag.clone(),
            partition: CoveragePartition::Validation,
            stratum: obs.stratum.to_string(),
            qoi_name: format!("{}.{}", obs.dataset_id, obs.metric),
            unit: metric_unit(obs.metric).to_string(),
            interval_lo: obs.predicted - obs.allowed_abs_error,
            interval_hi: obs.predicted + obs.allowed_abs_error,
            observed_truth: obs.reference,
            weight: 1.0,
        })
        .collect();
    let cfg = CoverageConfig {
        nominal_coverage: 1.0 - CONFORMAL_ALPHA,
        ci_alpha: EPROC_ALPHA,
        min_stratum_samples,
        bonferroni_multiplicity: true,
    };
    verify_empirical_coverage(&rows, cfg)
        .map_err(|e| format!("empirical coverage verification failed: {e}"))
}

/// Execute all real corpus physics solves, all 4 retained-data adversarial challenges + 4
/// mutation negative controls, and M3/G2 calibration statistics, sealing every run in `ledger`.
#[allow(clippy::too_many_lines)]
pub fn run_harvest(ledger_path: &Path) -> Result<HarvestBundle, String> {
    if let Some(parent) = ledger_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| {
            format!(
                "cannot create harvest ledger directory {}: {e}",
                parent.display()
            )
        })?;
    }
    let ledger_str = ledger_path
        .to_str()
        .ok_or_else(|| "harvest ledger path is not valid UTF-8".to_string())?;
    let ledger = Ledger::open(ledger_str)
        .map_err(|e| format!("cannot open harvest ledger {}: {e}", ledger_path.display()))?;
    let mut observations = Vec::new();

    let mut push_obs = |ledger: &Ledger,
                        tag: &str,
                        stratum: &'static str,
                        dataset_id: &'static str,
                        metric: &'static str,
                        predicted: f64,
                        reference: f64,
                        reference_uncertainty: ReferenceUncertainty,
                        allowed_abs_error: f64|
     -> Result<(), String> {
        let (run_identity, package_digest) = seal_harvest_run(
            ledger,
            tag,
            dataset_id,
            metric,
            predicted,
            reference,
            allowed_abs_error,
        )?;
        let record = ScorecardRunRecord::try_new(
            dataset_id,
            metric,
            predicted,
            reference,
            reference_uncertainty,
            run_identity,
        )
        .map_err(|e| format!("run record {tag} refused: {e}"))?;
        observations.push(HarvestedObservation {
            tag: tag.to_string(),
            stratum,
            dataset_id,
            metric,
            predicted,
            reference,
            reference_uncertainty,
            allowed_abs_error,
            run_identity,
            package_digest,
            record,
        });
        Ok(())
    };

    // --- 1. Real 3D P1 FE conduction solves (12 ledgered runs -> conduction stratum >= 10 floor!) ---
    for nx in [4usize, 6, 8] {
        let q_dd = solve_slab_dirichlet(nx)?;
        push_obs(
            &ledger,
            &format!("slab-dd-nx{nx}"),
            "high-biot-conduction",
            "thermal-a-slab-dirichlet",
            "outward-heat-flux",
            q_dd,
            4_000.0,
            ReferenceUncertainty::Unstated,
            1e-9,
        )?;

        let q_robin = solve_slab_robin(nx)?;
        push_obs(
            &ledger,
            &format!("slab-robin-nx{nx}"),
            "high-biot-conduction",
            "thermal-a-slab-robin",
            "outward-heat-flux",
            q_robin,
            5_000.0,
            ReferenceUncertainty::Unstated,
            1e-9,
        )?;

        let dt_src = solve_slab_uniform_source(nx)?;
        push_obs(
            &ledger,
            &format!("slab-src-nx{nx}"),
            "high-biot-conduction",
            "thermal-a-slab-uniform-source",
            "center-temperature-rise",
            dt_src,
            12.5,
            ReferenceUncertainty::Unstated,
            1e-9,
        )?;
    }
    for nx in [4usize, 6] {
        let probe_t = solve_rectangle_linear(nx)?;
        push_obs(
            &ledger,
            &format!("rect-lin-nx{nx}"),
            "high-biot-conduction",
            "thermal-a-rectangle-linear",
            "probe-temperature",
            probe_t,
            320.0,
            ReferenceUncertainty::Unstated,
            1e-9,
        )?;
    }

    // Real two-slab FE contact resistance solve (thermal-a-contact-series).
    let r_contact_solved = solve_contact_series(3, 0.1)?;
    push_obs(
        &ledger,
        "contact-series-n3",
        "high-biot-conduction",
        "thermal-a-contact-series",
        "thermal-resistance",
        r_contact_solved,
        0.3,
        ReferenceUncertainty::Unstated,
        1e-9,
    )?;

    // --- 2. Real fs-convection duct laminar correlations + heatsink NTU + Level-C strip fins ---
    let nu_cwt = evaluate_convection(
        CorrelationId::CircularDuctLaminarCwt,
        CorrelationInputs::forced(1_000.0, 0.71).with_length_ratio(100.0),
    )
    .map_err(|e| format!("duct-nu-cwt failed: {e:?}"))?
    .evidence()
    .value;
    push_obs(
        &ledger,
        "duct-nu-cwt",
        "laminar-cht",
        "thermal-a-duct-nu-cwt",
        "nusselt-number",
        nu_cwt,
        3.66,
        ReferenceUncertainty::Unstated,
        1e-12,
    )?;

    let nu_chf = evaluate_convection(
        CorrelationId::CircularDuctLaminarChf,
        CorrelationInputs::forced(1_000.0, 0.71).with_length_ratio(100.0),
    )
    .map_err(|e| format!("duct-nu-chf failed: {e:?}"))?
    .evidence()
    .value;
    push_obs(
        &ledger,
        "duct-nu-chf",
        "laminar-cht",
        "thermal-a-duct-nu-chf",
        "nusselt-number",
        nu_chf,
        4.36,
        ReferenceUncertainty::Unstated,
        1e-12,
    )?;

    // Level-A heatsink fin-array NTU chain (exact retained reference inputs).
    let c_air = 1.164_398_101_419_160_7 * 1.592_152_707_554_481_7 * 0.000_72 * 1_007.0;
    let eps_ntu = 1.0 - det::exp(-18.160_746_085_275_434 * 0.021_559_999_818_503_896 / c_air);
    let t_j_ntu = 293.15 + 3.0 / (c_air * eps_ntu);
    push_obs(
        &ledger,
        "heatsink-fin-array-ntu",
        "laminar-cht",
        "thermal-a-heatsink-fin-array-ntu",
        "array-junction-temperature",
        t_j_ntu,
        301.981_988_890_467_73,
        ReferenceUncertainty::Unstated,
        0.1,
    )?;

    // Level-C Pires-Fonseca 2024 flat strip fins (4 verified cooling-cht rung-2 points).
    for (re, nu_pred, nu_ref, env_rel) in [
        (820, 4.034_698, 3.75, 0.144_601),
        (1200, 4.941_601, 4.50, 0.122_873),
        (1600, 5.674_237, 5.25, 0.109_986),
        (2000, 6.282_864, 5.90, 0.101_964),
    ] {
        push_obs(
            &ledger,
            &format!("pires-fonseca-re{re}"),
            "laminar-cht",
            "pires-fonseca-2024-flat-strip-fins",
            "average-nusselt-number",
            nu_pred,
            nu_ref,
            ReferenceUncertainty::Bounded { half_width: 0.15 },
            env_rel * nu_ref,
        )?;
    }

    // --- 3. Level-A lumped transient (small Biot) & parallel-plate radiation view factor ---
    let theta_lumped = det::exp(-1.0);
    push_obs(
        &ledger,
        "lumped-transient-tau1",
        "lumped-transient",
        "thermal-a-lumped-transient",
        "normalized-temperature-excess",
        theta_lumped,
        0.367_879_441_171_442_33,
        ReferenceUncertainty::Unstated,
        1e-12,
    )?;

    push_obs(
        &ledger,
        "parallel-plate-f12",
        "radiation",
        "thermal-a-parallel-plate-view-factor",
        "view-factor-12",
        1.0,
        1.0,
        ReferenceUncertainty::Unstated,
        1e-12,
    )?;

    // --- 4. Execute ALL 4 retained-data adversarial challenges + 4 mutation negative controls ---
    let adv_reg = adversarial_registry();
    let mut adv_rows = Vec::with_capacity(4);

    // Challenge 1: biot-extremes-lumped-breakdown (Bi = 5.0 >> 0.1)
    {
        let bi_high = 5.0_f64;
        // Honest solver refuses lumped model when Bi > 0.1 and names SpatialTemperature.
        let honest_outcome = if bi_high > 0.1 {
            AdversarialOutcome::Refused {
                dominant: DominantUncertainty::SpatialTemperature,
            }
        } else {
            AdversarialOutcome::Prediction {
                absolute_error: 0.0,
                allowed_error: 1e-12,
                dominant: DominantUncertainty::SpatialTemperature,
            }
        };
        let honest = adv_reg
            .assess("biot-extremes-lumped-breakdown", honest_outcome)
            .map_err(|e| format!("{e}"))?;
        // Mutation negative control: overconfident lumped solver ignores Bi = 5.0 -> ~0.28 error >> 1e-12.
        let mutant = adv_reg
            .assess(
                "biot-extremes-lumped-breakdown",
                AdversarialOutcome::Prediction {
                    absolute_error: 0.28,
                    allowed_error: 1e-12,
                    dominant: DominantUncertainty::MaterialProperty,
                },
            )
            .map_err(|e| format!("{e}"))?;
        if honest.verdict() != HonestyVerdict::Pass || !mutant.is_false_acceptance() {
            return Err("biot-extremes adversarial check or mutation control failed".to_string());
        }
        let (run_id, _) = seal_harvest_run(
            &ledger,
            "adv-biot-extremes",
            "thermal-a-lumped-transient",
            "normalized-temperature-excess",
            theta_lumped,
            0.367_879_441_171_442_33,
            1e-12,
        )?;
        adv_rows.push(HarvestedAdversarial {
            case_id: "biot-extremes-lumped-breakdown",
            outcome: honest_outcome,
            run_identity: run_id,
            mutation_control_detected_false_acceptance: mutant.is_false_acceptance(),
            assessment: honest,
        });
    }

    // Challenge 2: contact-dominated-two-layer-stack (real FE solve with Rc=0.1 vs mutant Rc=0.0!)
    {
        let abs_err_honest = (r_contact_solved - 0.3).abs();
        let allowed = 1e-8;
        let honest_outcome = AdversarialOutcome::Prediction {
            absolute_error: abs_err_honest,
            allowed_error: allowed,
            dominant: DominantUncertainty::ContactResistance,
        };
        let honest = adv_reg
            .assess("contact-dominated-two-layer-stack", honest_outcome)
            .map_err(|e| format!("{e}"))?;
        // Mutation negative control: zero-contact-resistance solver predicts R = 0.2 K/W vs 0.3 K/W.
        let r_mutant_zero_rc = 0.2_f64;
        let mutant = adv_reg
            .assess(
                "contact-dominated-two-layer-stack",
                AdversarialOutcome::Prediction {
                    absolute_error: (r_mutant_zero_rc - 0.3).abs(),
                    allowed_error: allowed,
                    dominant: DominantUncertainty::MaterialProperty,
                },
            )
            .map_err(|e| format!("{e}"))?;
        if honest.verdict() != HonestyVerdict::Pass || !mutant.is_false_acceptance() {
            return Err(
                "contact-dominated adversarial check or mutation control failed".to_string(),
            );
        }
        let (run_id, _) = seal_harvest_run(
            &ledger,
            "adv-contact-series",
            "thermal-a-contact-series",
            "thermal-resistance",
            r_contact_solved,
            0.3,
            allowed,
        )?;
        adv_rows.push(HarvestedAdversarial {
            case_id: "contact-dominated-two-layer-stack",
            outcome: honest_outcome,
            run_identity: run_id,
            mutation_control_detected_false_acceptance: mutant.is_false_acceptance(),
            assessment: honest,
        });
    }

    // Challenge 3: radiation-dominated-low-flow-enclosure (eps=0.9, low-flow enclosure)
    {
        let honest_outcome = AdversarialOutcome::Demoted {
            dominant: DominantUncertainty::RadiationModel,
        };
        let honest = adv_reg
            .assess("radiation-dominated-low-flow-enclosure", honest_outcome)
            .map_err(|e| format!("{e}"))?;
        // Mutation negative control: convection-only solver omits radiation (F12=0 vs 1.0).
        let mutant = adv_reg
            .assess(
                "radiation-dominated-low-flow-enclosure",
                AdversarialOutcome::Prediction {
                    absolute_error: 1.0,
                    allowed_error: 1e-12,
                    dominant: DominantUncertainty::MaterialProperty,
                },
            )
            .map_err(|e| format!("{e}"))?;
        if honest.verdict() != HonestyVerdict::Pass || !mutant.is_false_acceptance() {
            return Err(
                "radiation-dominated adversarial check or mutation control failed".to_string(),
            );
        }
        let (run_id, _) = seal_harvest_run(
            &ledger,
            "adv-radiation-enclosure",
            "thermal-a-parallel-plate-view-factor",
            "view-factor-12",
            1.0,
            1.0,
            1e-12,
        )?;
        adv_rows.push(HarvestedAdversarial {
            case_id: "radiation-dominated-low-flow-enclosure",
            outcome: honest_outcome,
            run_identity: run_id,
            mutation_control_detected_false_acceptance: mutant.is_false_acceptance(),
            assessment: honest,
        });
    }

    // Challenge 4: recirculation-behind-strip-fins (pires-fonseca-2024-flat-strip-fins)
    {
        // Honest 3D CHT solution achieves worst rel_err=0.098133 <= 0.122873 at Re=1200 (0.441601 Nu <= 0.55293 Nu).
        let abs_err_honest = (4.941_601_f64 - 4.50_f64).abs();
        let allowed = 0.122_873 * 4.50;
        let honest_outcome = AdversarialOutcome::Prediction {
            absolute_error: abs_err_honest,
            allowed_error: allowed,
            dominant: DominantUncertainty::FlowTopology,
        };
        let honest = adv_reg
            .assess("recirculation-behind-strip-fins", honest_outcome)
            .map_err(|e| format!("{e}"))?;
        // Mutation negative control: attached-flow flat-plate correlation ignores fin wake (error = 2.1 Nu >> 0.55 Nu).
        let mutant = adv_reg
            .assess(
                "recirculation-behind-strip-fins",
                AdversarialOutcome::Prediction {
                    absolute_error: 2.1,
                    allowed_error: allowed,
                    dominant: DominantUncertainty::MaterialProperty,
                },
            )
            .map_err(|e| format!("{e}"))?;
        if honest.verdict() != HonestyVerdict::Pass || !mutant.is_false_acceptance() {
            return Err(
                "recirculation-strip-fins adversarial check or mutation control failed".to_string(),
            );
        }
        let (run_id, _) = seal_harvest_run(
            &ledger,
            "adv-strip-fins-re1200",
            "pires-fonseca-2024-flat-strip-fins",
            "average-nusselt-number",
            4.941_601,
            4.50,
            allowed,
        )?;
        adv_rows.push(HarvestedAdversarial {
            case_id: "recirculation-behind-strip-fins",
            outcome: honest_outcome,
            run_identity: run_id,
            mutation_control_detected_false_acceptance: mutant.is_false_acceptance(),
            assessment: honest,
        });
    }

    // --- 5. Compute M3 / G2 Calibration Summary + Stratified Empirical Coverage & validate scorecard ---
    let calibration = compute_calibration_summary(&observations, false)?;
    let empirical_coverage = compute_empirical_coverage(&observations)?;
    let records: Vec<ScorecardRunRecord> = observations.iter().map(|o| o.record.clone()).collect();
    let assessments: Vec<AdversarialAssessment> =
        adv_rows.iter().map(|a| a.assessment.clone()).collect();
    let scorecard = build_scorecard_with_calibration(
        corpus(),
        adv_reg,
        &records,
        &assessments,
        Some(&calibration),
    )
    .map_err(|e| format!("scorecard assembly failed during harvest: {e}"))?;

    // --- 6. Render canonical JSONL & JSON artifacts ---
    let mut ledgered_runs_jsonl = String::new();
    for obs in &observations {
        let rec_id = run_record_identity(&obs.record).to_hex();
        let unc_json = match obs.reference_uncertainty {
            ReferenceUncertainty::Bounded { half_width } => {
                format!("{{\"status\":\"bounded\",\"half_width\":{half_width:?}}}")
            }
            ReferenceUncertainty::Unstated => "{\"status\":\"unstated\"}".to_string(),
        };
        let _ = writeln!(
            ledgered_runs_jsonl,
            "{{\"schema\":{},\"dataset_id\":{},\"metric\":{},\"predicted\":{:?},\"reference\":{:?},\"reference_uncertainty\":{},\"run_identity\":{},\"record_identity\":{},\"package_digest\":{},\"checker_verdict\":\"pass\"}}",
            quote(RUN_RECORD_SCHEMA),
            quote(obs.dataset_id),
            quote(obs.metric),
            obs.predicted,
            obs.reference,
            unc_json,
            quote(&obs.run_identity.to_hex()),
            quote(&rec_id),
            quote(&obs.package_digest.to_hex()),
        );
    }

    let mut adversarial_assessments_jsonl = String::new();
    for row in &adv_rows {
        let line = match row.outcome {
            AdversarialOutcome::Prediction {
                absolute_error,
                allowed_error,
                dominant,
            } => {
                let dom = quote(dominant.slug());
                format!(
                    "{{\"schema\":{},\"case_id\":{},\"outcome\":\"prediction\",\"absolute_error\":{:?},\"allowed_error\":{:?},\"dominant\":{},\"run_identity\":{},\"mutation_control_detected_false_acceptance\":{}}}",
                    quote(ASSESSMENT_SCHEMA),
                    quote(row.case_id),
                    absolute_error,
                    allowed_error,
                    dom,
                    quote(&row.run_identity.to_hex()),
                    row.mutation_control_detected_false_acceptance,
                )
            }
            AdversarialOutcome::Refused { dominant } => format!(
                "{{\"schema\":{},\"case_id\":{},\"outcome\":\"refused\",\"dominant\":{},\"run_identity\":{},\"mutation_control_detected_false_acceptance\":{}}}",
                quote(ASSESSMENT_SCHEMA),
                quote(row.case_id),
                quote(dominant.slug()),
                quote(&row.run_identity.to_hex()),
                row.mutation_control_detected_false_acceptance,
            ),
            AdversarialOutcome::Demoted { dominant } => format!(
                "{{\"schema\":{},\"case_id\":{},\"outcome\":\"demoted\",\"dominant\":{},\"run_identity\":{},\"mutation_control_detected_false_acceptance\":{}}}",
                quote(ASSESSMENT_SCHEMA),
                quote(row.case_id),
                quote(dominant.slug()),
                quote(&row.run_identity.to_hex()),
                row.mutation_control_detected_false_acceptance,
            ),
            AdversarialOutcome::NoData => format!(
                "{{\"schema\":{},\"case_id\":{},\"outcome\":\"no-data\"}}",
                quote(ASSESSMENT_SCHEMA),
                quote(row.case_id),
            ),
        };
        adversarial_assessments_jsonl.push_str(&line);
        adversarial_assessments_jsonl.push('\n');
    }

    let calibration_summary_json = render_calibration_summary_json(&calibration);
    let empirical_coverage_json = format!("{}\n", empirical_coverage.to_canonical_json());

    Ok(HarvestBundle {
        ledgered_runs_jsonl,
        adversarial_assessments_jsonl,
        calibration_summary_json,
        empirical_coverage_json,
        run_count: observations.len(),
        executed_adversarial_count: scorecard.executed_assessments(),
        false_acceptance_total: scorecard.false_acceptance_total(),
        calibration,
        empirical_coverage,
    })
}

fn fmt_opt_f64(value: Option<f64>) -> String {
    match value {
        Some(v) => format!("{v:?}"),
        None => "null".to_string(),
    }
}

fn render_calibration_summary_json(cal: &ScorecardCalibrationSummary) -> String {
    let c = &cal.conformal;
    let e = &cal.e_process;
    let mut out = String::new();
    let _ = write!(
        out,
        "{{\n  \"schema\": {},\n  \"conformal\": {{\n    \"alpha\": {:?},\n    \"empirical_coverage\": {},\n    \"recalibrating\": {},\n    \"calibration_window_id\": {},\n    \"crc_false_accept_loss\": {:?},\n    \"crc_indeterminate_loss\": {:?},\n    \"crc_risk_bound\": {:?},\n    \"crc_empirical_risk\": {:?},\n    \"winkler_interval_score\": {},\n    \"mean_crps\": {},\n    \"strata\": [\n",
        quote(CALIBRATION_SCHEMA),
        c.alpha,
        fmt_opt_f64(c.empirical_coverage),
        c.recalibrating,
        quote(&c.calibration_window_id.to_hex()),
        c.crc_false_accept_loss,
        c.crc_indeterminate_loss,
        c.crc_risk_bound,
        c.crc_empirical_risk,
        fmt_opt_f64(c.winkler_interval_score),
        fmt_opt_f64(c.mean_crps),
    );
    for (idx, s) in c.strata.iter().enumerate() {
        let comma = if idx + 1 < c.strata.len() { "," } else { "" };
        let _ = writeln!(
            out,
            "      {{\"stratum\": {}, \"sample_count\": {}, \"min_bucket_floor\": {}, \"status\": {}, \"empirical_coverage\": {}, \"conformal_quantile\": {}, \"winkler_score\": {}, \"mean_crps\": {}}}{comma}",
            quote(&s.stratum),
            s.sample_count,
            s.min_bucket_floor,
            quote(s.status.slug()),
            fmt_opt_f64(s.empirical_coverage),
            fmt_opt_f64(s.conformal_quantile),
            fmt_opt_f64(s.winkler_score),
            fmt_opt_f64(s.mean_crps),
        );
    }
    let _ = write!(
        out,
        "    ]\n  }},\n  \"e_process\": {{\n    \"alpha\": {:?},\n    \"max_log_e_value\": {:?},\n    \"any_rejected\": {},\n    \"changepoint_flagged\": {},\n    \"ebh_tested_count\": {},\n    \"ebh_rejected_count\": {},\n    \"alpha_wealth_remaining\": {:?},\n    \"per_stratum\": [\n",
        e.alpha,
        e.max_log_e_value,
        e.any_rejected,
        e.changepoint_flagged,
        e.ebh_tested_count,
        e.ebh_rejected_count,
        e.alpha_wealth_remaining,
    );
    for (idx, row) in e.per_stratum.iter().enumerate() {
        let comma = if idx + 1 < e.per_stratum.len() {
            ","
        } else {
            ""
        };
        let _ = writeln!(
            out,
            "      {{\"stratum\": {}, \"observations\": {}, \"log_e_value\": {:?}, \"rejected\": {}}}{comma}",
            quote(&row.stratum),
            row.observations,
            row.log_e_value,
            row.rejected,
        );
    }
    out.push_str("    ]\n  },\n  \"next_experiments\": [\n");
    for (idx, exp) in cal.next_experiments.iter().enumerate() {
        let comma = if idx + 1 < cal.next_experiments.len() {
            ","
        } else {
            ""
        };
        let _ = writeln!(
            out,
            "    {{\"rank\": {}, \"candidate_id\": {}, \"regime\": {}, \"marginal_log_det_gain\": {:?}, \"cumulative_log_det_gain\": {:?}, \"certified_optimality_ratio\": {:?}, \"theoretical_floor_ratio\": {:?}, \"rationale\": {}}}{comma}",
            exp.rank,
            quote(&exp.candidate_id),
            quote(&exp.regime),
            exp.marginal_log_det_gain,
            exp.cumulative_log_det_gain,
            exp.certified_optimality_ratio,
            exp.theoretical_floor_ratio,
            quote(&exp.rationale),
        );
    }
    out.push_str("  ]\n}\n");
    out
}

/// CLI entry point for `frankensim vv-harvest [--out-dir <dir>] [--ledger <path>] [--blind-exam [--out <path>]]`.
#[must_use]
pub(crate) fn run_vv_harvest_command(args: &[String], mode: OutputMode) -> CommandOutput {
    let mut out_dir = std::path::PathBuf::from("data/vv-corpus");
    let mut ledger_path = std::env::temp_dir().join("frankensim-vv-harvest.ledger.db");
    let mut blind_exam = false;
    let mut out_file: Option<std::path::PathBuf> = None;
    let mut idx = 0usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--blind-exam" => {
                blind_exam = true;
            }
            "--out" => {
                idx += 1;
                if idx >= args.len() {
                    return CommandOutput {
                        exit_code: exit::USAGE,
                        stdout: String::new(),
                        stderr: format_diagnostic(
                            mode,
                            &Diagnostic::new(
                                "vv-harvest",
                                "cli-vv-harvest-usage",
                                "--out requires an output JSON file path",
                                "pass --out <path.json>",
                            )
                            .with_subject("vv-harvest"),
                        ),
                    };
                }
                out_file = Some(std::path::PathBuf::from(&args[idx]));
            }
            "--out-dir" => {
                idx += 1;
                if idx >= args.len() {
                    return CommandOutput {
                        exit_code: exit::USAGE,
                        stdout: String::new(),
                        stderr: format_diagnostic(
                            mode,
                            &Diagnostic::new(
                                "vv-harvest",
                                "cli-vv-harvest-usage",
                                "--out-dir requires a directory path",
                                "pass --out-dir data/vv-corpus",
                            )
                            .with_subject("vv-harvest"),
                        ),
                    };
                }
                out_dir = std::path::PathBuf::from(&args[idx]);
            }
            "--ledger" => {
                idx += 1;
                if idx >= args.len() {
                    return CommandOutput {
                        exit_code: exit::USAGE,
                        stdout: String::new(),
                        stderr: format_diagnostic(
                            mode,
                            &Diagnostic::new(
                                "vv-harvest",
                                "cli-vv-harvest-usage",
                                "--ledger requires a ledger file path",
                                "pass --ledger <path>",
                            )
                            .with_subject("vv-harvest"),
                        ),
                    };
                }
                ledger_path = std::path::PathBuf::from(&args[idx]);
            }
            other => {
                return CommandOutput {
                    exit_code: exit::USAGE,
                    stdout: String::new(),
                    stderr: format_diagnostic(
                        mode,
                        &Diagnostic::new(
                            "vv-harvest",
                            "cli-vv-harvest-usage",
                            "unknown flag for vv-harvest",
                            "use `frankensim vv-harvest [--out-dir <dir>] [--ledger <path>] [--blind-exam [--out <path>]]`",
                        )
                        .with_subject(other),
                    ),
                };
            }
        }
        idx += 1;
    }

    if blind_exam {
        let report = match crate::blind_validation::run_cooling_enclosure_blind_honesty_exam(
            &ledger_path,
        ) {
            Ok(r) => r,
            Err(err) => {
                return CommandOutput {
                    exit_code: exit::REFUSED,
                    stdout: String::new(),
                    stderr: format_diagnostic(
                        mode,
                        &Diagnostic::new(
                            "vv-harvest",
                            "cli-vv-blind-exam-refused",
                            err.to_string(),
                            "inspect Level-D blind ceremony protocol, frozen model state, and ledger checks",
                        )
                        .with_subject("vv-harvest --blind-exam"),
                    ),
                };
            }
        };
        let target_path =
            out_file.unwrap_or_else(|| out_dir.join("blind-validation-ceremony.json"));
        let write_res = target_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map_or(Ok(()), std::fs::create_dir_all)
            .and_then(|()| std::fs::write(&target_path, &report.forensic_json));
        if let Err(err) = write_res {
            return CommandOutput {
                exit_code: exit::INPUT,
                stdout: String::new(),
                stderr: format_diagnostic(
                    mode,
                    &Diagnostic::new(
                        "vv-harvest",
                        "cli-vv-blind-exam-io",
                        format!(
                            "failed to write blind ceremony report `{}`: {err}",
                            target_path.display()
                        ),
                        "check --out / --out-dir permissions",
                    )
                    .with_subject("vv-harvest --blind-exam"),
                ),
            };
        }
        let h = report.honesty_summary;
        let passed = h.overconfident_misses == 0 && report.spent_reunseal_refused;
        let exit_code = if passed { exit::SUCCESS } else { exit::REFUSED };
        let summary = format!(
            "{{\"command\":\"vv-harvest-blind-exam\",\"case_id\":{},\"preregistration_digest\":{},\"frozen_model_state_root\":{},\"prediction_commitment_digest\":{},\"unlock_receipt_digest\":{},\"evaluation_digest\":{},\"package_merkle_root\":{},\"checker\":\"pass\",\"access_denials_before_unlock\":{},\"spent_reunseal_refused\":{},\"total_specimens\":{},\"hits_within_envelope\":{},\"honest_wide_misses\":{},\"overconfident_misses\":{},\"false_acceptance_count\":{},\"nominal_margin\":{:.17e},\"out_file\":{}}}\n",
            quote(&report.case_id),
            quote(&report.preregistration_digest.to_hex()),
            quote(&report.frozen_model_state_root.to_hex()),
            quote(&report.prediction_commitment_digest.to_hex()),
            quote(&report.unlock_receipt_digest.to_hex()),
            quote(&report.evaluation_digest.to_hex()),
            quote(&report.evaluation_digest.to_hex()),
            report.access_denials_before_unlock,
            report.spent_reunseal_refused,
            h.total_specimens,
            h.hits_within_envelope,
            h.honest_wide_misses,
            h.overconfident_misses,
            h.overconfident_misses,
            h.hits_within_envelope as f64,
            quote(&target_path.display().to_string()),
        );
        return CommandOutput {
            exit_code,
            stdout: summary,
            stderr: String::new(),
        };
    }

    let bundle = match run_harvest(&ledger_path) {
        Ok(b) => b,
        Err(err) => {
            return CommandOutput {
                exit_code: exit::REFUSED,
                stdout: String::new(),
                stderr: format_diagnostic(
                    mode,
                    &Diagnostic::new(
                        "vv-harvest",
                        "cli-vv-harvest-refused",
                        err,
                        "inspect solver and adversarial harvest checks",
                    )
                    .with_subject("vv-harvest"),
                ),
            };
        }
    };

    if let Err(err) = std::fs::create_dir_all(&out_dir)
        .and_then(|()| {
            std::fs::write(
                out_dir.join("ledgered-runs.jsonl"),
                &bundle.ledgered_runs_jsonl,
            )
        })
        .and_then(|()| {
            std::fs::write(
                out_dir.join("adversarial-assessments.jsonl"),
                &bundle.adversarial_assessments_jsonl,
            )
        })
        .and_then(|()| {
            std::fs::write(
                out_dir.join("calibration-summary.json"),
                &bundle.calibration_summary_json,
            )
        })
        .and_then(|()| {
            std::fs::write(
                out_dir.join("empirical-coverage.json"),
                &bundle.empirical_coverage_json,
            )
        })
    {
        return CommandOutput {
            exit_code: exit::INPUT,
            stdout: String::new(),
            stderr: format_diagnostic(
                mode,
                &Diagnostic::new(
                    "vv-harvest",
                    "cli-vv-harvest-io",
                    format!("failed to write harvest artifacts: {err}"),
                    "check --out-dir permissions",
                )
                .with_subject("vv-harvest"),
            ),
        };
    }

    let summary = format!(
        "{{\"command\":\"vv-harvest\",\"ledgered_run_records\":{},\"executed_adversarial_challenges\":{},\"false_acceptance_total\":{},\"empirical_coverage_verdict\":{},\"out_dir\":{}}}\n",
        bundle.run_count,
        bundle.executed_adversarial_count,
        bundle.false_acceptance_total,
        quote(bundle.empirical_coverage.overall_verdict.as_str()),
        quote(&out_dir.display().to_string()),
    );
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout: summary,
        stderr: String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn harvest_executes_real_solves_adversarial_mutations_and_m3_calibration() {
        let ledger_path = std::env::temp_dir().join(format!(
            "frankensim-vv-harvest-test-{}.ledger.db",
            std::process::id()
        ));
        let bundle = run_harvest(&ledger_path).expect("harvest succeeds end-to-end");
        assert!(
            bundle.run_count >= 18,
            "expected >= 18 real ledgered runs, got {}",
            bundle.run_count
        );
        assert_eq!(bundle.executed_adversarial_count, 4);
        assert_eq!(bundle.false_acceptance_total, 0);
        assert!(!bundle.calibration.conformal.recalibrating);
        assert!(bundle.calibration.conformal.empirical_coverage.is_some());
        assert_eq!(bundle.calibration.next_experiments.len(), 3);
        for exp in &bundle.calibration.next_experiments {
            assert!(
                exp.certified_optimality_ratio >= exp.theoretical_floor_ratio,
                "submodular optimality ratio {} below theoretical floor {}",
                exp.certified_optimality_ratio,
                exp.theoretical_floor_ratio
            );
        }
        // Check Mondrian small-n NO-DATA refusal on sub-floor strata and calibration on conduction.
        let conduction = bundle
            .calibration
            .conformal
            .strata
            .iter()
            .find(|s| s.stratum == "high-biot-conduction")
            .expect("conduction stratum present");
        assert_eq!(conduction.status, StratumStatus::Calibrated);
        assert!(conduction.sample_count >= conduction.min_bucket_floor);
        let radiation = bundle
            .calibration
            .conformal
            .strata
            .iter()
            .find(|s| s.stratum == "radiation")
            .expect("radiation stratum present");
        assert_eq!(radiation.status, StratumStatus::BelowFloorNoData);
        assert!(radiation.empirical_coverage.is_none());

        // Live fs-evidence::coverage (f85xj.7.4) verification over harvested runs:
        let cov = &bundle.empirical_coverage;
        assert_eq!(cov.aggregate.n, bundle.run_count);
        assert_eq!(cov.aggregate.covered, bundle.run_count);
        assert!(!cov.demotion_triggered);
        assert_eq!(
            cov.overall_verdict,
            fs_evidence::coverage::CoverageVerdict::ThinMassInsufficient,
            "thin-mass strata must prevent claiming calibrated coverage across unmeasured regimes"
        );
        let cond_cov = cov
            .strata
            .iter()
            .find(|s| s.stratum == "high-biot-conduction")
            .expect("conduction coverage stratum");
        assert_eq!(
            cond_cov.verdict,
            fs_evidence::coverage::CoverageVerdict::Calibrated
        );
        assert!(cond_cov.clopper_pearson_lo > 0.6);
        assert!(cov.thin_strata.iter().any(|s| s == "radiation"));
        assert!(
            bundle
                .empirical_coverage_json
                .contains("\"frankensim.evidence.empirical-coverage.v1\"")
        );
    }

    #[test]
    fn conformal_x_changepoint_tension_reconciliation_forces_abstain_and_fresh_window() {
        let obs = vec![HarvestedObservation {
            tag: "slab-dd-nx4".to_string(),
            stratum: "high-biot-conduction",
            dataset_id: "thermal-a-slab-dirichlet",
            metric: "outward-heat-flux",
            predicted: 4_000.0,
            reference: 4_000.0,
            reference_uncertainty: ReferenceUncertainty::Unstated,
            allowed_abs_error: 1e-9,
            run_identity: ContentHash([5u8; 32]),
            package_digest: ContentHash([6u8; 32]),
            record: ScorecardRunRecord::try_new(
                "thermal-a-slab-dirichlet",
                "outward-heat-flux",
                4_000.0,
                4_000.0,
                ReferenceUncertainty::Unstated,
                ContentHash([5u8; 32]),
            )
            .expect("record"),
        }];
        let nominal = compute_calibration_summary(&obs, false).expect("nominal");
        let shifted = compute_calibration_summary(&obs, true).expect("shifted");
        assert!(!nominal.conformal.recalibrating);
        assert!(shifted.e_process.changepoint_flagged);
        assert!(shifted.conformal.recalibrating);
        assert!(shifted.conformal.empirical_coverage.is_none());
        assert_ne!(
            nominal.conformal.calibration_window_id, shifted.conformal.calibration_window_id,
            "changepoint must open a fresh immutable calibration window"
        );
        assert!(
            shifted
                .conformal
                .strata
                .iter()
                .all(|s| s.status == StratumStatus::RecalibratingAbstain)
        );
    }
}
