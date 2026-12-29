//! Canonical `.fsim` recorded-motion seismic RC moment-frame flagship study driver
//! (`frankensim-rc-1109-root-3gc12.29.14`).
//!
//! Routes `(fsim-study :version 1 ... (physics :type seismic-frame-2d ...) ...)`
//! files through `fs-solid`'s corotational force-based Gauss-Lobatto fiber
//! [`Frame2d`] engine (`ManderConcrete` + `MenegottoPintoSteel` via [`RcSection`])
//! driven by [`AdmittedMotionPack`] recorded earthquake acceleration histories
//! (`fs-uq::seismic::recorded_pack`), with:
//! - fail-closed motion-pack licence and checksum verification;
//! - built-in reinforced-concrete section catalogue resolution + explicit dimensions;
//! - per-evaluation SQLite [`Ledger`] checkpointing, budget interruption, and resume;
//! - anytime-valid sequential exceedance probability intervals (`GaussianMixtureCs`)
//!   that count `frankensim-dzl4c` concrete-domain refusals openly and conservatively
//!   rather than silently dropping refused motions;
//! - lightest admissible section selection minimizing actual physical steel mass
//!   (and total RC reference mass);
//! - retained JSON + HTML report and `fs-checker`-verified [`EvidencePackage`].

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

use fs_blake3::{ContentHash, hash_bytes, hash_domain};
use fs_ir::ast::{Node, NodeKind};
use fs_ledger::{EdgeRole, FiveExplicits, Ledger, LedgerError, OpOutcome};
use fs_material::fiber::{ManderConcrete, MenegottoPintoSteel};
use fs_package::{EvidencePackage, Provenance};
use fs_robust::empirical_cvar;
use fs_solid::fiber::material::{FiberMaterial, RcSection, RcSectionGeometry};
use fs_solid::frame2d::{FrameMassFormulation, FrameModeStatus};
use fs_solid::{Frame2d, Geometry, Rayleigh, SectionModel, SolidError};
use fs_uq::seismic::recorded_pack::{
    AdmittedGroundMotion, AdmittedMotionPack, DEFAULT_MAX_SAMPLES_PER_MOTION,
    RecordedPackError, SequentialExceedanceSummary, SequentialExceedanceTracker,
};

use super::{
    STUDY_OP_END_T, STUDY_OP_START_T, STUDY_RUN_RECEIPT_SCHEMA, record_study_wall_s,
    resolve_study_wall_s, retained_study_receipts,
};
use crate::json_read::JsonValue;
use crate::{
    CommandOutput, Diagnostic, MAX_PROJECT_BYTES, OutputMode, exit, push_json_string, refusal,
};

const DRIVER: &str = "seismic-frame-recorded-study-v1";
const RECEIPT_KIND: &str = "study-run-receipt";
const CHECKPOINT_KIND: &str = "study-seismic-checkpoint";
const MAX_ARTIFACT_BYTES: u64 = 16 * 1024 * 1024;
const ID_DOMAIN: &str = "org.frankensim.cli.seismic-frame-recorded.v1";
const G_ACCEL: f64 = 9.806_65;
const NO_CLAIM: &str = "Planar corotational force-based Gauss-Lobatto reinforced-concrete moment frame (Mander concrete + Menegotto-Pinto steel) under recorded ground motions with explicit licence provenance. Rigid beam-column joints, fixed bases, no shear failure or bond-slip, and floor mass lumped at beam-column nodes. Refusals at large concrete compressive strain (frankensim-dzl4c) are retained and counted openly and conservatively rather than silently dropped. Exceedance intervals reflect the admitted motion pack only, not site-specific seismic hazard curves or measured building qualification.";

type Result<T> = std::result::Result<T, Failure>;

#[derive(Debug)]
pub(crate) struct Failure {
    pub(crate) code: &'static str,
    pub(crate) message: String,
    pub(crate) exit: u8,
}

impl From<LedgerError> for Failure {
    fn from(error: LedgerError) -> Self {
        fail("cli-study-seismic-ledger", error.to_string())
    }
}

fn fail(code: &'static str, message: impl Into<String>) -> Failure {
    Failure {
        code,
        message: message.into(),
        exit: exit::REFUSED,
    }
}

fn quoted(value: &str) -> String {
    let mut text = String::new();
    push_json_string(&mut text, value);
    text
}

fn failure_output(command: &'static str, mode: OutputMode, error: Failure) -> CommandOutput {
    refusal(
        mode,
        error.exit,
        &Diagnostic::new(
            command,
            error.code,
            error.message,
            "use examples/marquee/seismic-frame-recorded.fsim with a licensed recorded ground-motion pack",
        ),
        None,
    )
}

/// One rectangular reinforced-concrete cross-section specification (catalog or explicit).
#[derive(Debug, Clone, PartialEq)]
pub struct RcCatalogSection {
    /// Human-readable catalogue designation (e.g. `RC-450x450-8D25`).
    pub name: String,
    /// Section depth in the bending plane [m].
    pub depth_m: f64,
    /// Section width perpendicular to the bending plane [m].
    pub width_m: f64,
    /// Clear concrete cover to longitudinal bar centroid envelope [m].
    pub cover_m: f64,
    /// Total longitudinal reinforcement area on EACH symmetric face [m^2].
    pub steel_area_per_face_m2: f64,
}

/// Resolve a standard rectangular reinforced-concrete section from the built-in
/// seismic frame catalogue (`RC-<depth_mm>x<width_mm>-<bars>`).
#[must_use]
pub fn lookup_rc_catalog_section(name: &str) -> Option<RcCatalogSection> {
    let (depth_m, width_m, cover_m, steel_area_per_face_m2) = match name {
        // 4-D20 (2 bars/face, D=20 mm -> 628.3 mm^2/face)
        "RC-350x350-4D20" => (0.35, 0.35, 0.040, 6.283_185_3e-4),
        // 6-D22 (3 bars/face, D=22 mm -> 1140.4 mm^2/face)
        "RC-400x400-6D22" => (0.40, 0.40, 0.040, 1.140_398_1e-3),
        // 8-D25 (4 bars/face, D=25 mm -> 1963.5 mm^2/face)
        "RC-450x450-8D25" => (0.45, 0.45, 0.045, 1.963_495_4e-3),
        // 8-D25 on 500x500 column
        "RC-500x500-8D25" => (0.50, 0.50, 0.045, 1.963_495_4e-3),
        // 8-D28 (4 bars/face, D=28 mm -> 2463.0 mm^2/face)
        "RC-550x550-8D28" => (0.55, 0.55, 0.050, 2.463_008_6e-3),
        // 10-D28 (5 bars/face, D=28 mm -> 3078.8 mm^2/face)
        "RC-600x600-10D28" => (0.60, 0.60, 0.050, 3.078_760_8e-3),
        // Typical ductile frame beams
        "RC-500x350-6D22" => (0.50, 0.35, 0.040, 1.140_398_1e-3),
        "RC-600x350-6D22" => (0.60, 0.35, 0.040, 1.140_398_1e-3),
        "RC-600x400-8D25" => (0.60, 0.40, 0.045, 1.963_495_4e-3),
        _ => return None,
    };
    Some(RcCatalogSection {
        name: name.to_owned(),
        depth_m,
        width_m,
        cover_m,
        steel_area_per_face_m2,
    })
}

/// Complete material & geometry definition for the recorded-motion seismic frame study.
#[derive(Debug, Clone, PartialEq)]
pub struct SeismicFrameStudySpec {
    /// Study name.
    pub name: String,
    /// Deterministic seed recorded in provenance.
    pub seed: u64,
    /// Number of stories (>= 1).
    pub stories: usize,
    /// Number of bays (>= 1).
    pub bays: usize,
    /// Uniform story height [m].
    pub story_height_m: f64,
    /// Uniform bay width [m].
    pub bay_width_m: f64,
    /// Lumped seismic floor mass per story (excluding member line mass) [kg].
    pub floor_mass_kg: f64,
    /// Modal viscous damping ratio for Rayleigh fit (`0 <= zeta < 1`).
    pub damping_ratio: f64,
    /// Gauss-Lobatto integration sections per member (`3..=7`).
    pub sections_per_member: usize,
    /// Confined concrete peak compressive strength [Pa].
    pub concrete_fc_pa: f64,
    /// Strain at confined concrete peak compressive strength.
    pub concrete_eps_cc: f64,
    /// Concrete initial elastic modulus [Pa].
    pub concrete_ec_pa: f64,
    /// Ultimate concrete compressive strain refusal ceiling (`frankensim-dzl4c`).
    pub concrete_eps_cu: f64,
    /// Concrete mass density [kg/m^3].
    pub concrete_density_kg_m3: f64,
    /// Reinforcing steel elastic modulus [Pa].
    pub steel_e_pa: f64,
    /// Reinforcing steel yield stress [Pa].
    pub steel_fy_pa: f64,
    /// Reinforcing steel post-yield kinematic hardening ratio.
    pub steel_hardening: f64,
    /// Reinforcing steel mass density [kg/m^3].
    pub steel_density_kg_m3: f64,
    /// Beam section shared across all candidate frames.
    pub beam: RcCatalogSection,
    /// Candidate column sections evaluated against drift exceedance and mass.
    pub column_catalog: Vec<RcCatalogSection>,
    /// Piecewise-linear time-step subdivision factor (`1..=16`).
    pub dt_substeps: usize,
    /// Peak inter-story drift ratio limit (e.g. `0.02` for 2%).
    pub drift_limit: f64,
    /// Maximum admissible conservative drift exceedance probability.
    pub target_probability: f64,
    /// Significance level `alpha` for anytime-valid confidence sequences.
    pub alpha: f64,
    /// Target sequential confidence-sequence radius margin.
    pub margin: f64,
    /// Empirical CVaR tail level `beta` in `(0, 1)`.
    pub cvar_beta: f64,
}

/// Gravity-preloaded corotational RC moment frame ready to run recorded ground motions.
#[derive(Debug, Clone)]
pub struct BuiltSeismicFrame {
    frame: Frame2d,
    floors: Vec<Vec<usize>>,
    stories: usize,
    story_height_m: f64,
    periods_s: Vec<f64>,
    damping: Rayleigh,
    gravity_n: Vec<f64>,
    reference_mass_kg: f64,
    steel_mass_kg: f64,
}

/// Per-motion evaluation outcome for one candidate frame.
#[derive(Debug, Clone, PartialEq)]
pub struct MotionEvalRecord {
    /// Candidate column section index in `column_catalog`.
    pub candidate_index: usize,
    /// Candidate column section name.
    pub candidate_name: String,
    /// Motion index in `pack.motions`.
    pub motion_index: usize,
    /// Motion identifier.
    pub motion_id: String,
    /// Station name.
    pub station: String,
    /// Applied scale factor.
    pub scale_factor: f64,
    /// Effective integration timestep [s].
    pub dt_s: f64,
    /// Total Newmark step count (`samples - 1`).
    pub step_count: usize,
    /// `true` when nonlinear Newmark converged; `false` when refused (`frankensim-dzl4c`, etc.).
    pub converged: bool,
    /// Peak inter-story drift ratio per story (bottom first), empty if refused.
    pub storey_peak_drifts: Vec<f64>,
    /// Maximum inter-story drift ratio across all stories, `None` if refused.
    pub peak_drift_ratio: Option<f64>,
    /// Peak base shear magnitude [N], `None` if refused.
    pub peak_base_shear_n: Option<f64>,
    /// Relative energy-balance error of the time integration, `None` if refused.
    pub energy_balance_error: Option<f64>,
    /// Exact solver refusal text when `converged == false`.
    pub refusal_reason: Option<String>,
    /// Exceeded `drift_limit` (or `true` conservatively when refused).
    pub exceeded_or_refused: bool,
    /// Sequential confidence-sequence lower bound immediately after this motion.
    pub cs_lower: f64,
    /// Sequential confidence-sequence upper bound immediately after this motion.
    pub cs_upper: f64,
}

/// Complete evaluation summary for one candidate column section across the motion pack.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateSummary {
    /// Candidate index in `column_catalog`.
    pub candidate_index: usize,
    /// Candidate column section name.
    pub section_name: String,
    /// Fundamental lateral period [s].
    pub fundamental_period_s: f64,
    /// Total reinforcing steel mass in all columns and beams [kg].
    pub steel_mass_kg: f64,
    /// Total physical reference mass (floors + concrete + steel) [kg].
    pub total_mass_kg: f64,
    /// Anytime-valid sequential exceedance statistics (including honest refusal count).
    pub sequential: SequentialExceedanceSummary,
    /// Empirical CVaR of converged peak drifts (when at least one motion converged).
    pub empirical_cvar_drift: Option<f64>,
    /// Worst converged peak inter-story drift ratio observed.
    pub max_converged_drift: Option<f64>,
    /// Whether `sequential.empirical_p_conservative <= target_probability` and zero unaccepted collapse.
    pub admissible: bool,
    /// Ordered per-motion evaluation records for this candidate.
    pub motions: Vec<MotionEvalRecord>,
}

/// Complete report produced by [`evaluate_seismic_frame_study`].
#[derive(Debug, Clone, PartialEq)]
pub struct SeismicFrameStudyReport {
    /// Study name.
    pub name: String,
    /// Pack identifier.
    pub pack_id: String,
    /// Pack source citation.
    pub pack_source: String,
    /// Pack licence.
    pub pack_license: String,
    /// Pack manifest BLAKE3 digest.
    pub pack_manifest_blake3: String,
    /// Drift limit evaluated.
    pub drift_limit: f64,
    /// Target conservative exceedance probability.
    pub target_probability: f64,
    /// Significance level `alpha`.
    pub alpha: f64,
    /// Per-candidate evaluation summaries in catalog order.
    pub candidates: Vec<CandidateSummary>,
    /// Index of the lightest admissible candidate (minimum `steel_mass_kg`, breaking ties by `total_mass_kg`).
    pub selected_candidate_index: Option<usize>,
    /// Human-readable one-line headline summary.
    pub headline: String,
}

fn build_rc_section(
    spec: &SeismicFrameStudySpec,
    sec: &RcCatalogSection,
) -> std::result::Result<RcSection, SolidError> {
    let core_law = ManderConcrete::new(
        spec.concrete_fc_pa,
        spec.concrete_eps_cc,
        spec.concrete_ec_pa,
        spec.concrete_eps_cu,
    )
    .map_err(|e| SolidError::InvalidInput {
        what: format!("confined concrete law for `{}`: {e}", sec.name),
    })?;
    let cover_fc = 0.85 * spec.concrete_fc_pa;
    let cover_law = ManderConcrete::new(
        cover_fc,
        0.002_0_f64.min(spec.concrete_eps_cc),
        spec.concrete_ec_pa,
        spec.concrete_eps_cu,
    )
    .map_err(|e| SolidError::InvalidInput {
        what: format!("cover concrete law for `{}`: {e}", sec.name),
    })?;
    let steel_law = MenegottoPintoSteel::new(
        spec.steel_e_pa,
        spec.steel_fy_pa,
        spec.steel_hardening,
    )
    .map_err(|e| SolidError::InvalidInput {
        what: format!("reinforcing steel law for `{}`: {e}", sec.name),
    })?;

    let map_rc_err = |e: fs_solid::fiber::material::RcSectionError| SolidError::InvalidInput {
        what: format!("RC section `{}`: {e}", sec.name),
    };
    let core = FiberMaterial::concrete(core_law, spec.concrete_density_kg_m3).map_err(map_rc_err)?;
    let cover =
        FiberMaterial::concrete(cover_law, spec.concrete_density_kg_m3).map_err(map_rc_err)?;
    let steel = FiberMaterial::steel(steel_law, spec.steel_density_kg_m3).map_err(map_rc_err)?;

    let core_width = sec.width_m - 2.0 * sec.cover_m;
    let core_half_depth = 0.5 * sec.depth_m - sec.cover_m;
    let half_band = 0.5 * sec.steel_area_per_face_m2 / core_width.max(1e-9);
    let steel_centroid_y_m = core_half_depth - half_band - 0.005;

    RcSection::new(
        RcSectionGeometry {
            depth_m: sec.depth_m,
            width_m: sec.width_m,
            cover_m: sec.cover_m,
            concrete_layers: 16,
            steel_area_per_face_m2: sec.steel_area_per_face_m2,
            steel_centroid_y_m,
        },
        core,
        cover,
        steel,
    )
    .map_err(map_rc_err)
}

/// Assemble, gravity-preload, and modally damp one corotational RC moment frame
/// using the exact `fs-solid::Frame2d` + `RcSection` physics of `fs-flagship-e2e`.
pub fn build_seismic_frame(
    spec: &SeismicFrameStudySpec,
    column_sec: &RcCatalogSection,
) -> std::result::Result<BuiltSeismicFrame, SolidError> {
    let col_rc = build_rc_section(spec, column_sec)?;
    let beam_rc = build_rc_section(spec, &spec.beam)?;
    let col_line_mass = col_rc.line_mass_kg_m();
    let beam_line_mass = beam_rc.line_mass_kg_m();
    let col_model = SectionModel::Fiber(col_rc.section().clone());
    let beam_model = SectionModel::Fiber(beam_rc.section().clone());

    let mut frame = Frame2d::with_mass_formulation(Geometry::Corotational, FrameMassFormulation::Lumped);
    let mut floors = Vec::with_capacity(spec.stories + 1);
    for s in 0..=spec.stories {
        let row: Vec<usize> = (0..=spec.bays)
            .map(|b| frame.add_node(spec.bay_width_m * b as f64, spec.story_height_m * s as f64))
            .collect();
        floors.push(row);
    }
    for &n in &floors[0] {
        frame.fix(n, [true; 3]);
    }
    let np = spec.sections_per_member;
    let node_mass = spec.floor_mass_kg / (spec.bays + 1) as f64;
    let col_fn = || col_model.clone();
    let beam_fn = || beam_model.clone();
    for s in 1..=spec.stories {
        for b in 0..=spec.bays {
            frame.add_element(floors[s - 1][b], floors[s][b], np, col_line_mass, &col_fn)?;
            frame.add_mass(floors[s][b], node_mass);
        }
        for b in 0..spec.bays {
            frame.add_element(floors[s][b], floors[s][b + 1], np, beam_line_mass, &beam_fn)?;
        }
    }

    let accel: Vec<f64> = (0..frame.ndof())
        .map(|d| if d % 3 == 1 { -G_ACCEL } else { 0.0 })
        .collect();
    let gravity_n = frame.inertial_forces(&accel)?;
    frame.static_load(&gravity_n, 4)?;
    let modes = frame.modal_analysis()?;
    if modes
        .base_influence_mass_kg
        .iter()
        .any(|m| !m.is_finite() || *m <= 0.0)
    {
        return Err(SolidError::InvalidInput {
            what: "seismic frame reference physical mass must be finite and positive".into(),
        });
    }
    if let Some(m) = modes
        .modes
        .iter()
        .find(|m| m.status() != FrameModeStatus::Oscillatory)
    {
        return Err(SolidError::InvalidInput {
            what: format!("gravity-loaded frame tangent has non-oscillatory mode: {:?}", m.status()),
        });
    }
    let floor_part = 256.0 * f64::EPSILON * modes.base_influence_mass_kg[0];
    let lateral: Vec<f64> = modes
        .modes
        .iter()
        .filter(|m| m.effective_mass_kg[0] > floor_part)
        .map(|m| m.eigenvalue_per_s2.sqrt())
        .collect();
    let w1 = *lateral.first().ok_or_else(|| SolidError::InternalInvariant {
        what: "seismic frame has no horizontally participating lateral mode".into(),
    })?;
    let w2 = lateral
        .get(spec.stories.min(lateral.len()) - 1)
        .copied()
        .unwrap_or(w1);
    let damping = if w2 > w1 {
        Rayleigh::from_modes(spec.damping_ratio, w1, w2)
    } else {
        Rayleigh {
            a0: 2.0 * spec.damping_ratio * w1,
            a1: 0.0,
        }
    };
    let periods_s: Vec<f64> = lateral
        .iter()
        .map(|w| 2.0 * core::f64::consts::PI / w)
        .collect();

    let n_cols = spec.stories * (spec.bays + 1);
    let n_beams = spec.stories * spec.bays;
    let steel_mass_kg = (n_cols as f64 * spec.story_height_m * 2.0 * column_sec.steel_area_per_face_m2
        + n_beams as f64 * spec.bay_width_m * 2.0 * spec.beam.steel_area_per_face_m2)
        * spec.steel_density_kg_m3;

    Ok(BuiltSeismicFrame {
        frame,
        floors,
        stories: spec.stories,
        story_height_m: spec.story_height_m,
        periods_s,
        damping,
        gravity_n,
        reference_mass_kg: modes.base_influence_mass_kg[0],
        steel_mass_kg,
    })
}

impl BuiltSeismicFrame {
    /// Fundamental horizontal period [s].
    #[must_use]
    pub fn fundamental_period_s(&self) -> f64 {
        self.periods_s.first().copied().unwrap_or(0.0)
    }

    /// Total physical reference mass (floors + concrete + steel) [kg].
    #[must_use]
    pub fn reference_mass_kg(&self) -> f64 {
        self.reference_mass_kg
    }

    /// Total longitudinal steel reinforcement mass [kg].
    #[must_use]
    pub fn steel_mass_kg(&self) -> f64 {
        self.steel_mass_kg
    }

    /// Run one recorded horizontal ground-acceleration history on a fresh clone
    /// of this gravity-preloaded frame.
    ///
    /// # Errors
    /// Propagates any `fs-solid` refusal (including `frankensim-dzl4c` concrete
    /// compression strain exceedance) verbatim without dropping or clipping.
    pub fn run_motion(
        &self,
        ag_m_s2: &[f64],
        dt_s: f64,
    ) -> std::result::Result<(Vec<f64>, f64, f64, f64), SolidError> {
        let mut trial = self.frame.clone();
        let u_grav = trial.displacements().to_vec();
        let hist = trial.newmark_with_load(
            ag_m_s2,
            dt_s,
            (1.0, 0.0),
            self.damping,
            &self.gravity_n,
        )?;
        let floor_ux = |u: &[f64], level: usize| -> f64 {
            let row = &self.floors[level];
            row.iter().map(|&n| u[3 * n] - u_grav[3 * n]).sum::<f64>() / row.len() as f64
        };
        let mut storey_peaks = vec![0.0_f64; self.stories];
        for u in &hist.u {
            let mut below = 0.0;
            for s in 1..=self.stories {
                let here = floor_ux(u, s);
                let drift = ((here - below) / self.story_height_m).abs();
                storey_peaks[s - 1] = storey_peaks[s - 1].max(drift);
                below = here;
            }
        }
        let peak_drift = storey_peaks.iter().copied().fold(0.0_f64, f64::max);
        let peak_base_shear = hist.base_shear.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let energy_err = hist.energy_balance_error();
        Ok((storey_peaks, peak_drift, peak_base_shear, energy_err))
    }
}

/// Evaluate a single-degree-of-freedom elastic column in `fs-solid::Frame2d`
/// (shear-frame top rotation restrained, `k = 12 EI / H^3`, `T = 2*pi*sqrt(m/k)`)
/// under an [`AdmittedGroundMotion`] for direct verification against
/// `GroundMotionRecord::linear_response_spectrum`.
///
/// Returns `(peak_roof_displacement_m, peak_drift_ratio, natural_period_s)`.
pub fn evaluate_elastic_sdof_column_against_record(
    height_m: f64,
    mass_kg: f64,
    target_period_s: f64,
    damping_ratio: f64,
    motion: &AdmittedGroundMotion,
    dt_substeps: usize,
) -> std::result::Result<(f64, f64, f64), String> {
    let omega = 2.0 * core::f64::consts::PI / target_period_s;
    let k_lat = mass_kg * omega * omega;
    let ei = k_lat * height_m.powi(3) / 12.0;
    let ea = 1.0e12; // axially rigid column for pure lateral SDOF kinematics

    let mut frame = Frame2d::with_mass_formulation(Geometry::Linear, FrameMassFormulation::Lumped);
    let n0 = frame.add_node(0.0, 0.0);
    let n1 = frame.add_node(0.0, height_m);
    frame.fix(n0, [true, true, true]);
    frame.fix(n1, [false, true, true]); // pure lateral shear SDOF
    frame
        .add_element(n0, n1, 3, 0.0, &|| SectionModel::Elastic { ea, ei })
        .map_err(|e| e.to_string())?;
    frame.add_mass(n1, mass_kg);

    let damping = Rayleigh {
        a0: 2.0 * damping_ratio * omega,
        a1: 0.0,
    };
    let (ag, dt) = motion
        .scaled_acceleration_m_s2(dt_substeps)
        .map_err(|e| e.to_string())?;
    let zero_load = vec![0.0; frame.ndof()];
    let hist = frame
        .newmark_with_load(&ag, dt, (1.0, 0.0), damping, &zero_load)
        .map_err(|e| e.to_string())?;
    let peak_disp = hist
        .u
        .iter()
        .map(|u| u[3 * n1].abs())
        .fold(0.0_f64, f64::max);
    Ok((peak_disp, peak_disp / height_m, target_period_s))
}

/// Direct crate-level evaluation of a recorded-motion seismic frame study.
///
/// The CLI executes this exact same step function (with per-evaluation ledger
/// checkpointing), guaranteeing CLI == crate numerical identity for identical
/// specifications and motion packs.
pub fn evaluate_seismic_frame_study(
    spec: &SeismicFrameStudySpec,
    pack: &AdmittedMotionPack,
) -> std::result::Result<SeismicFrameStudyReport, String> {
    let frames: Vec<BuiltSeismicFrame> = spec
        .column_catalog
        .iter()
        .map(|sec| build_seismic_frame(spec, sec).map_err(|e| e.to_string()))
        .collect::<std::result::Result<Vec<_>, _>>()?;

    let mut all_records = Vec::with_capacity(frames.len() * pack.motions.len());
    for (ci, frame) in frames.iter().enumerate() {
        let mut tracker = SequentialExceedanceTracker::new(spec.alpha);
        for (mi, motion) in pack.motions.iter().enumerate() {
            let rec = evaluate_one_pair(spec, frame, ci, motion, mi, &mut tracker)?;
            all_records.push(rec);
        }
    }
    Ok(assemble_report(spec, pack, &frames, &all_records))
}

fn evaluate_one_pair(
    spec: &SeismicFrameStudySpec,
    frame: &BuiltSeismicFrame,
    candidate_index: usize,
    motion: &AdmittedGroundMotion,
    motion_index: usize,
    tracker: &mut SequentialExceedanceTracker,
) -> std::result::Result<MotionEvalRecord, String> {
    let (ag, dt_s) = motion
        .scaled_acceleration_m_s2(spec.dt_substeps)
        .map_err(|e| e.to_string())?;
    let step_count = ag.len().saturating_sub(1);
    let candidate_name = spec.column_catalog[candidate_index].name.clone();

    match frame.run_motion(&ag, dt_s) {
        Ok((storey_peak_drifts, peak_drift, peak_base_shear, energy_err)) => {
            let exceeded = peak_drift > spec.drift_limit;
            tracker.observe_converged(exceeded);
            let s = tracker.summary().expect("at least one observation");
            Ok(MotionEvalRecord {
                candidate_index,
                candidate_name,
                motion_index,
                motion_id: motion.id.clone(),
                station: motion.station.clone(),
                scale_factor: motion.resolved_scale_factor,
                dt_s,
                step_count,
                converged: true,
                storey_peak_drifts,
                peak_drift_ratio: Some(peak_drift),
                peak_base_shear_n: Some(peak_base_shear),
                energy_balance_error: Some(energy_err),
                refusal_reason: None,
                exceeded_or_refused: exceeded,
                cs_lower: s.cs_lower,
                cs_upper: s.cs_upper,
            })
        }
        Err(err) => {
            // Keep frankensim-dzl4c refusal open and count it conservatively.
            tracker.observe_refused();
            let s = tracker.summary().expect("at least one observation");
            Ok(MotionEvalRecord {
                candidate_index,
                candidate_name,
                motion_index,
                motion_id: motion.id.clone(),
                station: motion.station.clone(),
                scale_factor: motion.resolved_scale_factor,
                dt_s,
                step_count,
                converged: false,
                storey_peak_drifts: Vec::new(),
                peak_drift_ratio: None,
                peak_base_shear_n: None,
                energy_balance_error: None,
                refusal_reason: Some(err.to_string()),
                exceeded_or_refused: true,
                cs_lower: s.cs_lower,
                cs_upper: s.cs_upper,
            })
        }
    }
}

fn assemble_report(
    spec: &SeismicFrameStudySpec,
    pack: &AdmittedMotionPack,
    frames: &[BuiltSeismicFrame],
    records: &[MotionEvalRecord],
) -> SeismicFrameStudyReport {
    let mut candidates = Vec::with_capacity(frames.len());
    let mut selected_candidate_index: Option<usize> = None;

    for (ci, frame) in frames.iter().enumerate() {
        let mut tracker = SequentialExceedanceTracker::new(spec.alpha);
        let mut motions: Vec<MotionEvalRecord> = records
            .iter()
            .filter(|r| r.candidate_index == ci)
            .cloned()
            .collect();
        motions.sort_by_key(|r| r.motion_index);

        let mut converged_drifts = Vec::new();
        for m in &motions {
            if m.converged {
                let d = m.peak_drift_ratio.unwrap_or(0.0);
                converged_drifts.push(d);
                tracker.observe_converged(d > spec.drift_limit);
            } else {
                tracker.observe_refused();
            }
        }
        let sequential = tracker.summary().unwrap_or(SequentialExceedanceSummary {
            attempted: 0,
            converged: 0,
            exceedances: 0,
            refused: 0,
            empirical_p_converged: f64::NAN,
            empirical_p_conservative: 1.0,
            cs_lower: 0.0,
            cs_center: 1.0,
            cs_upper: 1.0,
            cs_radius: 1.0,
        });
        let empirical_cvar_drift = if converged_drifts.is_empty() {
            None
        } else {
            empirical_cvar(&converged_drifts, spec.cvar_beta)
                .ok()
                .map(|r| r.cvar())
        };
        let max_converged_drift = converged_drifts
            .iter()
            .copied()
            .reduce(f64::max);
        let admissible = sequential.attempted > 0
            && sequential.empirical_p_conservative <= spec.target_probability;

        if admissible {
            let better = selected_candidate_index.is_none_or(|prev_idx| {
                let prev: &CandidateSummary = &candidates[prev_idx];
                frame.steel_mass_kg < prev.steel_mass_kg
                    || ((frame.steel_mass_kg - prev.steel_mass_kg).abs() <= 1e-9
                        && frame.reference_mass_kg < prev.total_mass_kg)
            });
            if better {
                selected_candidate_index = Some(ci);
            }
        }

        candidates.push(CandidateSummary {
            candidate_index: ci,
            section_name: spec.column_catalog[ci].name.clone(),
            fundamental_period_s: frame.fundamental_period_s(),
            steel_mass_kg: frame.steel_mass_kg,
            total_mass_kg: frame.reference_mass_kg,
            sequential,
            empirical_cvar_drift,
            max_converged_drift,
            admissible,
            motions,
        });
    }

    let headline = if let Some(sel_idx) = selected_candidate_index {
        let c = &candidates[sel_idx];
        format!(
            "Probability of exceeding {:.1}% drift under this motion set: {:.4} (sequential interval [{:.4}, {:.4}], {}/{} motions converged, {} refused); lightest admissible section: {} (steel mass {:.1} kg, total mass {:.1} kg).",
            spec.drift_limit * 100.0,
            c.sequential.empirical_p_conservative,
            c.sequential.cs_lower,
            c.sequential.cs_upper,
            c.sequential.converged,
            c.sequential.attempted,
            c.sequential.refused,
            c.section_name,
            c.steel_mass_kg,
            c.total_mass_kg,
        )
    } else if let Some(best) = candidates.iter().min_by(|a, b| {
        a.sequential
            .empirical_p_conservative
            .total_cmp(&b.sequential.empirical_p_conservative)
    }) {
        format!(
            "Probability of exceeding {:.1}% drift under this motion set: {:.4} (sequential interval [{:.4}, {:.4}], {}/{} motions converged, {} refused); no catalog section met target probability {:.4} (closest: {}).",
            spec.drift_limit * 100.0,
            best.sequential.empirical_p_conservative,
            best.sequential.cs_lower,
            best.sequential.cs_upper,
            best.sequential.converged,
            best.sequential.attempted,
            best.sequential.refused,
            spec.target_probability,
            best.section_name,
        )
    } else {
        "No catalog candidates evaluated.".to_owned()
    };

    SeismicFrameStudyReport {
        name: spec.name.clone(),
        pack_id: pack.pack_id.clone(),
        pack_source: pack.source.clone(),
        pack_license: pack.license.clone(),
        pack_manifest_blake3: pack.manifest_blake3.clone(),
        drift_limit: spec.drift_limit,
        target_probability: spec.target_probability,
        alpha: spec.alpha,
        candidates,
        selected_candidate_index,
        headline,
    }
}

// -----------------------------------------------------------------------------
// `.fsim` S-expression study parser + CLI ledger/checkpoint/resume driver.
// -----------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SeismicFileSpec {
    study: SeismicFrameStudySpec,
    canonical: String,
    id: ContentHash,
    wall_s: f64,
    memory_bytes: u64,
    max_iterations: usize,
    pack_path: String,
    source_dir: Option<PathBuf>,
}

fn list<'a>(node: &'a Node, what: &'static str) -> Result<&'a [Node]> {
    match &node.kind {
        NodeKind::List(items) => Ok(items),
        _ => Err(fail("cli-study-seismic-shape", format!("{what} must be a list"))),
    }
}

fn section<'a>(root: &'a Node, name: &'static str) -> Result<&'a [Node]> {
    let items = list(root, "study root")?;
    for item in items {
        let NodeKind::List(fields) = &item.kind else {
            continue;
        };
        if fields
            .first()
            .is_some_and(|first| matches!(&first.kind, NodeKind::Symbol(v) if v == name))
        {
            return Ok(fields);
        }
    }
    Err(fail(
        "cli-study-seismic-section",
        format!("missing ({name} ...) section"),
    ))
}

fn opt_field<'a>(fields: &'a [Node], key: &'static str) -> Option<&'a Node> {
    for pair in fields.windows(2) {
        if matches!(&pair[0].kind, NodeKind::Keyword(v) if v == key) {
            return Some(&pair[1]);
        }
    }
    None
}

fn field<'a>(fields: &'a [Node], key: &'static str) -> Result<&'a Node> {
    opt_field(fields, key).ok_or_else(|| {
        fail("cli-study-seismic-field", format!("missing explicit :{key}"))
    })
}

fn number(node: &Node, what: &'static str) -> Result<f64> {
    let v = match node.kind {
        NodeKind::Float(v) => v,
        NodeKind::Int(v) => v as f64,
        _ => {
            return Err(fail(
                "cli-study-seismic-number",
                format!("{what} must be numeric"),
            ));
        }
    };
    if !v.is_finite() {
        return Err(fail(
            "cli-study-seismic-number",
            format!("{what} must be finite"),
        ));
    }
    Ok(v)
}

fn positive(node: &Node, what: &'static str) -> Result<f64> {
    let v = number(node, what)?;
    if v <= 0.0 {
        return Err(fail(
            "cli-study-seismic-positive",
            format!("{what} must be strictly positive, got {v}"),
        ));
    }
    Ok(v)
}

fn usize_field(node: &Node, what: &'static str) -> Result<usize> {
    match node.kind {
        NodeKind::Int(v) if v >= 0 => usize::try_from(v)
            .map_err(|_| fail("cli-study-seismic-int", format!("{what} overflows usize"))),
        _ => Err(fail(
            "cli-study-seismic-int",
            format!("{what} must be a non-negative integer"),
        )),
    }
}

fn u64_field(node: &Node, what: &'static str) -> Result<u64> {
    match node.kind {
        NodeKind::Int(v) if v >= 0 => Ok(v as u64),
        NodeKind::Seed(v) => Ok(v),
        _ => Err(fail(
            "cli-study-seismic-int",
            format!("{what} must be a non-negative integer"),
        )),
    }
}

fn string_or_sym<'a>(node: &'a Node, what: &'static str) -> Result<&'a str> {
    match &node.kind {
        NodeKind::Str(s) | NodeKind::Symbol(s) => Ok(s.as_str()),
        _ => Err(fail(
            "cli-study-seismic-string",
            format!("{what} must be a string or symbol"),
        )),
    }
}

fn parse_rc_section_node(node: &Node, what: &'static str) -> Result<RcCatalogSection> {
    let items = list(node, what)?;
    let name = string_or_sym(field(items, "name")?, "section.name")?.to_owned();
    if opt_field(items, "depth-m").is_none()
        && opt_field(items, "width-m").is_none()
        && opt_field(items, "steel-area-m2").is_none()
    {
        return lookup_rc_catalog_section(&name).ok_or_else(|| {
            fail(
                "cli-study-seismic-catalog",
                format!(
                    "unknown RC catalog section `{name}`; declare explicit :depth-m/:width-m/:cover-m/:steel-area-m2 or pick a built-in RC-* section"
                ),
            )
        });
    }
    let depth_m = positive(field(items, "depth-m")?, "section.depth-m")?;
    let width_m = positive(field(items, "width-m")?, "section.width-m")?;
    let cover_m = opt_field(items, "cover-m")
        .map(|n| positive(n, "section.cover-m"))
        .transpose()?
        .unwrap_or(0.040);
    let steel_area_per_face_m2 = positive(field(items, "steel-area-m2")?, "section.steel-area-m2")?;
    Ok(RcCatalogSection {
        name,
        depth_m,
        width_m,
        cover_m,
        steel_area_per_face_m2,
    })
}

fn parse_file_spec(source: &str, source_dir: Option<PathBuf>) -> Result<SeismicFileSpec> {
    let root = fs_ir::sexpr::parse(source)
        .map_err(|e| fail("cli-study-seismic-syntax", format!("s-expr parse error: {e}")))?;
    if root.head() != Some("fsim-study") {
        return Err(fail(
            "cli-study-seismic-root",
            "seismic frame study must start with (fsim-study :version 1 ...)",
        ));
    }
    let root_items = list(&root, "study root")?;
    let version = usize_field(field(root_items, "version")?, "version")?;
    if version != 1 {
        return Err(fail(
            "cli-study-seismic-version",
            format!("unsupported study version {version}; expected 1"),
        ));
    }
    let meta = section(&root, "metadata")?;
    let name = string_or_sym(field(meta, "name")?, "metadata.name")?.to_owned();
    let seeds = section(&root, "seeds")?;
    let seed = u64_field(field(seeds, "root")?, "seeds.root")?;
    let budgets = section(&root, "budgets")?;
    let wall_s = positive(field(budgets, "wall-time")?, "budgets.wall-time")?;
    let memory_bytes = u64_field(field(budgets, "memory")?, "budgets.memory")?;
    let max_iterations = usize_field(field(budgets, "max-iterations")?, "budgets.max-iterations")?;
    if max_iterations == 0 {
        return Err(fail(
            "cli-study-seismic-budget",
            "budgets.max-iterations must be >= 1",
        ));
    }

    let phys = section(&root, "physics")?;
    let ptype = string_or_sym(field(phys, "type")?, "physics.type")?;
    if ptype != "seismic-frame-2d" {
        return Err(fail(
            "cli-study-seismic-physics",
            format!("expected physics :type seismic-frame-2d, got `{ptype}`"),
        ));
    }
    let stories = usize_field(field(phys, "stories")?, "physics.stories")?;
    let bays = usize_field(field(phys, "bays")?, "physics.bays")?;
    if stories == 0 || bays == 0 {
        return Err(fail(
            "cli-study-seismic-geometry",
            "stories and bays must both be >= 1",
        ));
    }
    let story_height_m = positive(field(phys, "story-height-m")?, "physics.story-height-m")?;
    let bay_width_m = positive(field(phys, "bay-width-m")?, "physics.bay-width-m")?;
    let floor_mass_kg = positive(field(phys, "floor-mass-kg")?, "physics.floor-mass-kg")?;
    let damping_ratio = number(field(phys, "damping-ratio")?, "physics.damping-ratio")?;
    if !(0.0..1.0).contains(&damping_ratio) {
        return Err(fail(
            "cli-study-seismic-damping",
            format!("damping-ratio must lie in [0, 1), got {damping_ratio}"),
        ));
    }
    let sections_per_member = opt_field(phys, "sections-per-member")
        .map(|n| usize_field(n, "physics.sections-per-member"))
        .transpose()?
        .unwrap_or(5);
    if !(3..=7).contains(&sections_per_member) {
        return Err(fail(
            "cli-study-seismic-quadrature",
            "sections-per-member must lie in 3..=7",
        ));
    }
    let concrete_fc_pa = opt_field(phys, "concrete-fc-pa")
        .map(|n| positive(n, "physics.concrete-fc-pa"))
        .transpose()?
        .unwrap_or(35.0e6);
    let concrete_eps_cc = opt_field(phys, "concrete-eps-cc")
        .map(|n| positive(n, "physics.concrete-eps-cc"))
        .transpose()?
        .unwrap_or(0.0022);
    let concrete_ec_pa = opt_field(phys, "concrete-ec-pa")
        .map(|n| positive(n, "physics.concrete-ec-pa"))
        .transpose()?
        .unwrap_or(28.0e9);
    let concrete_eps_cu = opt_field(phys, "concrete-eps-cu")
        .map(|n| positive(n, "physics.concrete-eps-cu"))
        .transpose()?
        .unwrap_or(0.018);
    let concrete_density_kg_m3 = opt_field(phys, "concrete-density-kg-m3")
        .map(|n| positive(n, "physics.concrete-density-kg-m3"))
        .transpose()?
        .unwrap_or(2_400.0);
    let steel_e_pa = opt_field(phys, "steel-e-pa")
        .map(|n| positive(n, "physics.steel-e-pa"))
        .transpose()?
        .unwrap_or(200.0e9);
    let steel_fy_pa = opt_field(phys, "steel-fy-pa")
        .map(|n| positive(n, "physics.steel-fy-pa"))
        .transpose()?
        .unwrap_or(420.0e6);
    let steel_hardening = opt_field(phys, "steel-hardening")
        .map(|n| number(n, "physics.steel-hardening"))
        .transpose()?
        .unwrap_or(0.01);
    let steel_density_kg_m3 = opt_field(phys, "steel-density-kg-m3")
        .map(|n| positive(n, "physics.steel-density-kg-m3"))
        .transpose()?
        .unwrap_or(7_850.0);

    let secs = section(&root, "sections")?;
    let beam = parse_rc_section_node(field(secs, "beam")?, "sections.beam")?;
    let col_nodes = list(field(secs, "column-catalog")?, "sections.column-catalog")?;
    if col_nodes.is_empty() {
        return Err(fail(
            "cli-study-seismic-catalog",
            "sections.column-catalog must declare at least one column section",
        ));
    }
    let mut column_catalog = Vec::with_capacity(col_nodes.len());
    for cnode in col_nodes {
        column_catalog.push(parse_rc_section_node(cnode, "sections.column-catalog[]")?);
    }

    let motions_sec = section(&root, "motions")?;
    let pack_path = string_or_sym(field(motions_sec, "pack")?, "motions.pack")?.to_owned();
    let dt_substeps = opt_field(motions_sec, "dt-substeps")
        .map(|n| usize_field(n, "motions.dt-substeps"))
        .transpose()?
        .unwrap_or(1);
    if !(1..=16).contains(&dt_substeps) {
        return Err(fail(
            "cli-study-seismic-substeps",
            "motions.dt-substeps must lie in 1..=16",
        ));
    }

    let crit = section(&root, "criterion")?;
    let drift_limit = positive(field(crit, "drift-limit")?, "criterion.drift-limit")?;
    let target_probability = number(
        field(crit, "target-probability")?,
        "criterion.target-probability",
    )?;
    if !(0.0..=1.0).contains(&target_probability) {
        return Err(fail(
            "cli-study-seismic-target",
            "criterion.target-probability must lie in [0, 1]",
        ));
    }
    let alpha = opt_field(crit, "alpha")
        .map(|n| positive(n, "criterion.alpha"))
        .transpose()?
        .unwrap_or(0.05);
    let margin = opt_field(crit, "margin")
        .map(|n| positive(n, "criterion.margin"))
        .transpose()?
        .unwrap_or(0.05);
    let cvar_beta = opt_field(crit, "cvar-beta")
        .map(|n| positive(n, "criterion.cvar-beta"))
        .transpose()?
        .unwrap_or(0.80);

    let canonical = source.trim().to_owned();
    let id = hash_domain(ID_DOMAIN, canonical.as_bytes());

    Ok(SeismicFileSpec {
        study: SeismicFrameStudySpec {
            name,
            seed,
            stories,
            bays,
            story_height_m,
            bay_width_m,
            floor_mass_kg,
            damping_ratio,
            sections_per_member,
            concrete_fc_pa,
            concrete_eps_cc,
            concrete_ec_pa,
            concrete_eps_cu,
            concrete_density_kg_m3,
            steel_e_pa,
            steel_fy_pa,
            steel_hardening,
            steel_density_kg_m3,
            beam,
            column_catalog,
            dt_substeps,
            drift_limit,
            target_probability,
            alpha,
            margin,
            cvar_beta,
        },
        canonical,
        id,
        wall_s,
        memory_bytes,
        max_iterations,
        pack_path,
        source_dir,
    })
}

fn resolve_pack_path(file: &SeismicFileSpec) -> PathBuf {
    let raw = PathBuf::from(&file.pack_path);
    if raw.is_absolute() {
        return raw;
    }
    if let Some(dir) = &file.source_dir {
        let joined = dir.join(&raw);
        if joined.exists() {
            return joined;
        }
    }
    raw
}

fn admit_pack_for_file(file: &SeismicFileSpec) -> Result<AdmittedMotionPack> {
    let resolved = resolve_pack_path(file);
    AdmittedMotionPack::load_from_file(&resolved, DEFAULT_MAX_SAMPLES_PER_MOTION).map_err(|e| {
        let code = match e {
            RecordedPackError::MissingLicense => "cli-study-seismic-license",
            RecordedPackError::ChecksumMismatch { .. } => "cli-study-seismic-checksum",
            _ => "cli-study-seismic-pack",
        };
        fail(code, e.to_string())
    })
}

fn parse_budget_override(override_text: Option<&str>) -> Result<Option<usize>> {
    override_text
        .map(|text| {
            text.trim()
                .parse::<usize>()
                .ok()
                .filter(|&n| (1..=10_000).contains(&n))
                .ok_or_else(|| {
                    fail(
                        "cli-study-budget-override",
                        "--budget must be an integer in 1..=10000",
                    )
                })
        })
        .transpose()
}

fn serialize_eval_records_json(records: &[MotionEvalRecord]) -> String {
    let mut out = String::from("[");
    for (idx, r) in records.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let storeys: Vec<String> = r
            .storey_peak_drifts
            .iter()
            .map(|v| format!("{v:.15e}"))
            .collect();
        let pd = r
            .peak_drift_ratio
            .map_or("null".to_owned(), |v| format!("{v:.15e}"));
        let bs = r
            .peak_base_shear_n
            .map_or("null".to_owned(), |v| format!("{v:.15e}"));
        let ee = r
            .energy_balance_error
            .map_or("null".to_owned(), |v| format!("{v:.15e}"));
        let reason = r
            .refusal_reason
            .as_deref()
            .map_or("null".to_owned(), quoted);
        let _ = write!(
            out,
            "{{\"candidate_index\":{},\"candidate_name\":{},\"motion_index\":{},\"motion_id\":{},\"station\":{},\"scale_factor\":{:.15e},\"dt_s\":{:.15e},\"step_count\":{},\"converged\":{},\"storey_peak_drifts\":[{}],\"peak_drift_ratio\":{pd},\"peak_base_shear_n\":{bs},\"energy_balance_error\":{ee},\"refusal_reason\":{reason},\"exceeded_or_refused\":{},\"cs_lower\":{:.15e},\"cs_upper\":{:.15e}}}",
            r.candidate_index,
            quoted(&r.candidate_name),
            r.motion_index,
            quoted(&r.motion_id),
            quoted(&r.station),
            r.scale_factor,
            r.dt_s,
            r.step_count,
            r.converged,
            storeys.join(","),
            r.exceeded_or_refused,
            r.cs_lower,
            r.cs_upper,
        );
    }
    out.push(']');
    out
}

fn parse_eval_records_json(text: &str) -> Result<Vec<MotionEvalRecord>> {
    let val = JsonValue::parse(text)
        .map_err(|e| fail("cli-study-seismic-checkpoint", format!("invalid checkpoint JSON: {e}")))?;
    let arr = val
        .as_array()
        .ok_or_else(|| fail("cli-study-seismic-checkpoint", "checkpoint must be a JSON array"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let req_usize = |k: &str| -> Result<usize> {
            item.f64_field(k)
                .map(|v| v as usize)
                .ok_or_else(|| fail("cli-study-seismic-checkpoint", format!("missing {k}")))
        };
        let req_f64 = |k: &str| -> Result<f64> {
            item.f64_field(k)
                .ok_or_else(|| fail("cli-study-seismic-checkpoint", format!("missing {k}")))
        };
        let req_str = |k: &str| -> Result<String> {
            item.str_field(k)
                .map(str::to_owned)
                .ok_or_else(|| fail("cli-study-seismic-checkpoint", format!("missing {k}")))
        };
        let converged = matches!(item.get("converged"), Some(JsonValue::Bool(true)));
        let exceeded_or_refused =
            matches!(item.get("exceeded_or_refused"), Some(JsonValue::Bool(true)));
        let storey_peak_drifts = item
            .get("storey_peak_drifts")
            .and_then(JsonValue::as_array)
            .map(|a| a.iter().filter_map(JsonValue::as_f64).collect())
            .unwrap_or_default();
        out.push(MotionEvalRecord {
            candidate_index: req_usize("candidate_index")?,
            candidate_name: req_str("candidate_name")?,
            motion_index: req_usize("motion_index")?,
            motion_id: req_str("motion_id")?,
            station: req_str("station")?,
            scale_factor: req_f64("scale_factor")?,
            dt_s: req_f64("dt_s")?,
            step_count: req_usize("step_count")?,
            converged,
            storey_peak_drifts,
            peak_drift_ratio: item.f64_field("peak_drift_ratio"),
            peak_base_shear_n: item.f64_field("peak_base_shear_n"),
            energy_balance_error: item.f64_field("energy_balance_error"),
            refusal_reason: item.str_field("refusal_reason").map(str::to_owned),
            exceeded_or_refused,
            cs_lower: req_f64("cs_lower")?,
            cs_upper: req_f64("cs_upper")?,
        });
    }
    Ok(out)
}

fn format_log_lines(records: &[MotionEvalRecord]) -> String {
    let mut out = String::new();
    for r in records {
        let storeys: Vec<String> = r
            .storey_peak_drifts
            .iter()
            .enumerate()
            .map(|(i, d)| format!("s{}={:.5}", i + 1, d))
            .collect();
        let status = if r.converged { "ok" } else { "refused" };
        let pd = r
            .peak_drift_ratio
            .map_or("refused".to_owned(), |v| format!("{v:.6}"));
        let _ = writeln!(
            out,
            "candidate={} motion={} status={} storey=[{}] peak_drift={} steps={} dt_s={:.5} cs=[{:.4},{:.4}]",
            r.candidate_name,
            r.motion_id,
            status,
            storeys.join(","),
            pd,
            r.step_count,
            r.dt_s,
            r.cs_lower,
            r.cs_upper,
        );
    }
    out
}

fn build_report_json(
    file: &SeismicFileSpec,
    report: &SeismicFrameStudyReport,
    wall_s: f64,
) -> String {
    let mut cands = String::from("[");
    for (idx, c) in report.candidates.iter().enumerate() {
        if idx > 0 {
            cands.push(',');
        }
        let emp_conv = if c.sequential.empirical_p_converged.is_finite() {
            format!("{:.15e}", c.sequential.empirical_p_converged)
        } else {
            "null".to_owned()
        };
        let cvar_s = c
            .empirical_cvar_drift
            .map_or("null".to_owned(), |v| format!("{v:.15e}"));
        let max_d = c
            .max_converged_drift
            .map_or("null".to_owned(), |v| format!("{v:.15e}"));
        let motions_json = serialize_eval_records_json(&c.motions);
        let _ = write!(
            cands,
            "{{\"candidate_index\":{},\"section_name\":{},\"fundamental_period_s\":{:.12e},\"steel_mass_kg\":{:.12e},\"total_mass_kg\":{:.12e},\"admissible\":{},\"attempted_motions\":{},\"converged_motions\":{},\"exceedances\":{},\"refused_motions\":{},\"empirical_p_converged\":{emp_conv},\"empirical_p_conservative\":{:.15e},\"cs_lower\":{:.15e},\"cs_center\":{:.15e},\"cs_upper\":{:.15e},\"cs_radius\":{:.15e},\"empirical_cvar_drift\":{cvar_s},\"max_converged_drift\":{max_d},\"motions\":{motions_json}}}",
            c.candidate_index,
            quoted(&c.section_name),
            c.fundamental_period_s,
            c.steel_mass_kg,
            c.total_mass_kg,
            c.admissible,
            c.sequential.attempted,
            c.sequential.converged,
            c.sequential.exceedances,
            c.sequential.refused,
            c.sequential.empirical_p_conservative,
            c.sequential.cs_lower,
            c.sequential.cs_center,
            c.sequential.cs_upper,
            c.sequential.cs_radius,
        );
    }
    cands.push(']');

    let sel_idx = report
        .selected_candidate_index
        .map_or("null".to_owned(), |i| i.to_string());
    let sel_name = report
        .selected_candidate_index
        .map_or("null".to_owned(), |i| quoted(&report.candidates[i].section_name));

    format!(
        "{{\"driver\":{DRIVER:?},\"study_id\":\"{}\",\"name\":{},\"status\":\"completed\",\"headline\":{},\"pack\":{{\"pack_id\":{},\"source\":{},\"license\":{},\"manifest_blake3\":{}}},\"criterion\":{{\"drift_limit\":{:.12e},\"target_probability\":{:.12e},\"alpha\":{:.12e},\"dt_substeps\":{}}},\"selected_candidate_index\":{sel_idx},\"selected_section\":{sel_name},\"wall_s\":{:.6},\"candidates\":{cands},\"no_claim\":{}}}",
        file.id.to_hex(),
        quoted(&report.name),
        quoted(&report.headline),
        quoted(&report.pack_id),
        quoted(&report.pack_source),
        quoted(&report.pack_license),
        quoted(&report.pack_manifest_blake3),
        report.drift_limit,
        report.target_probability,
        report.alpha,
        file.study.dt_substeps,
        wall_s,
        quoted(NO_CLAIM),
    )
}

fn build_report_html(report: &SeismicFrameStudyReport, wall_s: f64) -> String {
    let mut rows = String::new();
    for c in &report.candidates {
        let _ = writeln!(
            rows,
            "<tr><td>{}</td><td>{:.3}</td><td>{:.1}</td><td>{:.1}</td><td>{}/{} ({} refused)</td><td>{:.4} [{:.4}, {:.4}]</td><td>{}</td></tr>",
            c.section_name,
            c.fundamental_period_s,
            c.steel_mass_kg,
            c.total_mass_kg,
            c.sequential.converged,
            c.sequential.attempted,
            c.sequential.refused,
            c.sequential.empirical_p_conservative,
            c.sequential.cs_lower,
            c.sequential.cs_upper,
            if c.admissible { "admissible" } else { "inadmissible" },
        );
    }
    format!(
        "<!doctype html><html lang=\"en\"><meta charset=\"utf-8\"><title>Seismic frame study: {}</title><body><h1>Recorded-motion seismic frame flagship: {}</h1><p><strong>{}</strong></p><p>Motion pack: {} (licence: {}) — {}</p><p>{NO_CLAIM}</p><h2>Candidate catalogue evaluation</h2><table><tr><th>Column Section</th><th>T1 (s)</th><th>Steel Mass (kg)</th><th>Total Mass (kg)</th><th>Motions</th><th>P(drift &gt; {:.1}%) &amp; Sequential CI</th><th>Verdict</th></tr>{rows}</table><p>Wall time: {:.3} s.</p></body></html>",
        report.name,
        report.name,
        report.headline,
        report.pack_id,
        report.pack_license,
        report.pack_source,
        report.drift_limit * 100.0,
        wall_s,
    )
}

#[derive(Debug)]
struct Outcome {
    pointer: String,
    receipt: String,
    status: &'static str,
    headline: String,
    log_text: String,
}

#[allow(clippy::too_many_arguments)]
fn persist_state(
    file: &SeismicFileSpec,
    pack: &AdmittedMotionPack,
    frames: &[BuiltSeismicFrame],
    records: &[MotionEvalRecord],
    total_evals: usize,
    status: &'static str,
    ledger: &Ledger,
    wall_s: f64,
    predecessor: Option<ContentHash>,
) -> Result<Outcome> {
    let checkpoint_json = serialize_eval_records_json(records);
    let source_hash = hash_bytes(file.canonical.as_bytes());
    let log_text = format_log_lines(records);

    let (report_opt, extra_artifacts): (Option<SeismicFrameStudyReport>, Vec<(&str, &str, Vec<u8>)>) =
        if status == "completed" {
            let rep = assemble_report(&file.study, pack, frames, records);
            let rjson = build_report_json(file, &rep, wall_s);
            let rhtml = build_report_html(&rep, wall_s);
            let package = EvidencePackage::new(Provenance::new(
                format!("fs-cli/{}+{DRIVER}", env!("CARGO_PKG_VERSION")),
                hash_bytes(include_bytes!("../../../constellation.lock")).to_hex(),
            ));
            let pjson = package
                .to_json()
                .map_err(|e| fail("cli-study-seismic-package", e.to_string()))?;
            if !fs_checker::check(&package).passed() {
                return Err(fail(
                    "cli-study-seismic-package",
                    "checker refused seismic frame evidence package",
                ));
            }
            (
                Some(rep),
                vec![
                    ("report_json", "study-report-json", rjson.into_bytes()),
                    ("report_html", "study-report-html", rhtml.into_bytes()),
                    ("package", "study-package", pjson.into_bytes()),
                ],
            )
        } else {
            (None, Vec::new())
        };

    let headline = report_opt.as_ref().map_or_else(
        || {
            format!(
                "Interrupted seismic frame study checkpoint: {}/{total_evals} evaluations retained.",
                records.len()
            )
        },
        |r| r.headline.clone(),
    );

    let mut refs = format!(
        ",\"checkpoint\":\"{}\"",
        hash_bytes(checkpoint_json.as_bytes()).to_hex()
    );
    for (k, _, bytes) in &extra_artifacts {
        let _ = write!(refs, ",{k:?}:\"{}\"", hash_bytes(bytes).to_hex());
    }
    let pred_json = predecessor.map_or("null".to_owned(), |h| quoted(&h.to_hex()));
    let sel_json = report_opt
        .as_ref()
        .and_then(|r| r.selected_candidate_index.map(|i| quoted(&r.candidates[i].section_name)))
        .unwrap_or_else(|| "null".to_owned());

    let receipt = format!(
        "{{\"schema\":{STUDY_RUN_RECEIPT_SCHEMA:?},\"driver\":{DRIVER:?},\"study_id\":\"{}\",\"status\":{status:?},\"source\":\"{}\",\"source_dir\":{},\"pack_manifest_blake3\":{},\"evaluations_completed\":{},\"evaluations_total\":{total_evals},\"predecessor\":{pred_json},\"selected_section\":{sel_json},\"headline\":{}{refs}}}",
        file.id.to_hex(),
        source_hash.to_hex(),
        file.source_dir
            .as_ref()
            .map_or("null".to_owned(), |d| quoted(&d.to_string_lossy())),
        quoted(&pack.manifest_blake3),
        records.len(),
        quoted(&headline),
    );

    let receipt_hash = hash_bytes(receipt.as_bytes());
    if status == "completed" && ledger.artifact_output_seal(&receipt_hash)?.is_some() {
        return Ok(Outcome {
            pointer: format!("study-{}", receipt_hash.to_hex()),
            receipt,
            status,
            headline,
            log_text,
        });
    }

    let versions = format!(
        "{{\"driver\":{DRIVER:?},\"crate\":{:?},\"constellation_lock\":\"{}\"}}",
        env!("CARGO_PKG_VERSION"),
        hash_bytes(include_bytes!("../../../constellation.lock")).to_hex()
    );
    let budget_json = format!(
        "{{\"wall_s\":{},\"memory_bytes\":{},\"max_iterations\":{}}}",
        file.wall_s, file.memory_bytes, file.max_iterations
    );
    let ir = format!(
        "{{\"driver\":{DRIVER:?},\"study_id\":\"{}\",\"evaluations_completed\":{},\"units\":\"SI\"}}",
        file.id.to_hex(),
        records.len()
    );
    let seed = file.study.seed.to_le_bytes();

    ledger.begin_write()?;
    let res = (|| -> Result<Outcome> {
        let op = ledger.begin_op(
            Some(file.id.as_bytes()),
            &ir,
            &FiveExplicits {
                seed: &seed,
                versions: &versions,
                budget: &budget_json,
                capability: "{\"ops\":[\"physics.frame2d.fiber\",\"uq.recorded-seismic\",\"optimization.rc-catalog\"]}",
            },
            STUDY_OP_START_T,
        )?;
        let src_art = ledger.put_artifact("study-source", file.canonical.as_bytes(), None)?;
        ledger.link(op, &src_art.hash, EdgeRole::In)?;
        if let Some(prev) = predecessor {
            ledger.link(op, &prev, EdgeRole::In)?;
        }
        let ck_art = ledger.put_artifact(CHECKPOINT_KIND, checkpoint_json.as_bytes(), None)?;
        ledger.link(op, &ck_art.hash, EdgeRole::Out)?;
        for (_, kind, bytes) in &extra_artifacts {
            let art = ledger.put_artifact(kind, bytes, None)?;
            ledger.link(op, &art.hash, EdgeRole::Out)?;
        }
        let rec_art = ledger.put_artifact(RECEIPT_KIND, receipt.as_bytes(), None)?;
        ledger.link(op, &rec_art.hash, EdgeRole::Out)?;
        if ledger.artifact_output_seal(&rec_art.hash)?.is_none() {
            ledger.seal_artifact_output(&rec_art.hash, op)?;
        }
        record_study_wall_s(ledger, op, wall_s)?;
        ledger.finish_op(op, OpOutcome::Ok, None, STUDY_OP_END_T)?;
        Ok(Outcome {
            pointer: format!("study-{}", rec_art.hash.to_hex()),
            receipt,
            status,
            headline,
            log_text,
        })
    })();
    match res {
        Ok(out) => {
            if let Err(e) = ledger.commit() {
                let _ = ledger.rollback();
                return Err(e.into());
            }
            Ok(out)
        }
        Err(e) => {
            let _ = ledger.rollback();
            Err(e)
        }
    }
}

struct Loaded {
    hash: ContentHash,
    value: JsonValue,
    bytes: String,
}

fn load(ledger: &Ledger, pointer: &str) -> Result<Loaded> {
    let hex = pointer.strip_prefix("study-").ok_or_else(|| {
        fail(
            "cli-study-seismic-pointer",
            "seismic study pointer must start with `study-`",
        )
    })?;
    let hash = ContentHash::from_hex(hex)
        .ok_or_else(|| fail("cli-study-seismic-pointer", "invalid study receipt hash"))?;
    let info = ledger
        .artifact_info(&hash)?
        .ok_or_else(|| fail("cli-study-seismic-missing", "study receipt not found in ledger"))?;
    if info.kind != RECEIPT_KIND {
        return Err(fail(
            "cli-study-seismic-kind",
            format!("expected {RECEIPT_KIND}, found {}", info.kind),
        ));
    }
    let raw = ledger
        .get_artifact_bounded(&hash, MAX_ARTIFACT_BYTES)?
        .ok_or_else(|| fail("cli-study-seismic-missing", "missing receipt payload"))?;
    let text = String::from_utf8(raw)
        .map_err(|e| fail("cli-study-seismic-utf8", format!("receipt is not UTF-8: {e}")))?;
    let value = JsonValue::parse(&text)
        .map_err(|e| fail("cli-study-seismic-json", format!("receipt JSON invalid: {e}")))?;
    if value.str_field("schema") != Some(STUDY_RUN_RECEIPT_SCHEMA)
        || value.str_field("driver") != Some(DRIVER)
    {
        return Err(fail(
            "cli-study-seismic-driver",
            "receipt does not belong to seismic-frame-recorded-study-v1",
        ));
    }
    Ok(Loaded {
        hash,
        value,
        bytes: text,
    })
}

fn linked(ledger: &Ledger, value: &JsonValue, key: &str, kind: &str) -> Result<Vec<u8>> {
    let hash = value
        .str_field(key)
        .and_then(ContentHash::from_hex)
        .ok_or_else(|| fail("cli-study-seismic-receipt", format!("missing {key} hash")))?;
    let info = ledger
        .artifact_info(&hash)?
        .ok_or_else(|| fail("cli-study-seismic-artifact", format!("missing {kind} artifact")))?;
    if info.kind != kind {
        return Err(fail(
            "cli-study-seismic-artifact",
            format!("expected {kind}, found {}", info.kind),
        ));
    }
    ledger
        .get_artifact_bounded(&hash, MAX_ARTIFACT_BYTES)?
        .ok_or_else(|| fail("cli-study-seismic-artifact", format!("missing {kind} bytes")))
}

fn drive(
    file: &SeismicFileSpec,
    ledger: &Ledger,
    cap: Option<usize>,
    prior: Option<&Loaded>,
) -> Result<Outcome> {
    let pack = admit_pack_for_file(file)?;
    let total_evals = file.study.column_catalog.len() * pack.motions.len();
    let max_this_run = cap.unwrap_or(total_evals);

    // Check for an already-completed identical run when not starting from a checkpoint or cap.
    if prior.is_none() && cap.is_none() {
        for hash in retained_study_receipts(ledger, file.id, RECEIPT_KIND)? {
            let pointer = format!("study-{}", hash.to_hex());
            if let Ok(loaded) = load(ledger, &pointer)
                && loaded.value.str_field("status") == Some("completed")
                && loaded.value.str_field("pack_manifest_blake3")
                    == Some(pack.manifest_blake3.as_str())
                && resolve_study_wall_s(ledger, &loaded.hash, &loaded.value).is_ok()
            {
                let headline = loaded.value.str_field("headline").unwrap_or("").to_owned();
                let ck_bytes = linked(ledger, &loaded.value, "checkpoint", CHECKPOINT_KIND)?;
                let ck_text = String::from_utf8(ck_bytes)
                    .map_err(|e| fail("cli-study-seismic-utf8", e.to_string()))?;
                let recs = parse_eval_records_json(&ck_text)?;
                return Ok(Outcome {
                    pointer,
                    receipt: loaded.bytes,
                    status: "completed",
                    headline,
                    log_text: format_log_lines(&recs),
                });
            }
        }
    }

    let mut records: Vec<MotionEvalRecord> = Vec::new();
    let mut prior_wall_s = 0.0_f64;
    let mut predecessor = None;
    if let Some(old) = prior {
        if old.value.str_field("study_id") != Some(file.id.to_hex().as_str()) {
            return Err(fail(
                "cli-study-seismic-resume-identity",
                "retained seismic study identity changed",
            ));
        }
        if old.value.str_field("pack_manifest_blake3") != Some(pack.manifest_blake3.as_str()) {
            return Err(fail(
                "cli-study-seismic-resume-pack",
                "recorded ground-motion pack manifest changed since checkpoint",
            ));
        }
        prior_wall_s = resolve_study_wall_s(ledger, &old.hash, &old.value)
            .map_err(|e| fail("cli-study-seismic-resume-budget", e))?;
        let ck_bytes = linked(ledger, &old.value, "checkpoint", CHECKPOINT_KIND)?;
        let ck_text = String::from_utf8(ck_bytes)
            .map_err(|e| fail("cli-study-seismic-utf8", e.to_string()))?;
        records = parse_eval_records_json(&ck_text)?;
        predecessor = Some(old.hash);
    }

    let frames: Vec<BuiltSeismicFrame> = file
        .study
        .column_catalog
        .iter()
        .map(|sec| {
            build_seismic_frame(&file.study, sec)
                .map_err(|e| fail("cli-study-seismic-build", e.to_string()))
        })
        .collect::<Result<Vec<_>>>()?;

    let started = Instant::now();
    let mut ran_this_call = 0usize;
    let mut hit_budget = false;

    for (ci, frame) in frames.iter().enumerate() {
        let mut tracker = SequentialExceedanceTracker::new(file.study.alpha);
        // Replay existing retained observations for this candidate into the sequential tracker.
        let mut already_done = 0usize;
        for r in records.iter().filter(|r| r.candidate_index == ci) {
            if r.converged {
                tracker.observe_converged(r.peak_drift_ratio.unwrap_or(0.0) > file.study.drift_limit);
            } else {
                tracker.observe_refused();
            }
            already_done += 1;
        }
        for (mi, motion) in pack.motions.iter().enumerate().skip(already_done) {
            let elapsed = prior_wall_s + started.elapsed().as_secs_f64();
            if ran_this_call >= max_this_run || elapsed >= file.wall_s {
                hit_budget = true;
                break;
            }
            let rec = evaluate_one_pair(&file.study, frame, ci, motion, mi, &mut tracker)
                .map_err(|e| fail("cli-study-seismic-eval", e))?;
            records.push(rec);
            ran_this_call += 1;
        }
        if hit_budget {
            break;
        }
    }

    let total_wall_s = prior_wall_s + started.elapsed().as_secs_f64();
    let status = if records.len() >= total_evals {
        "completed"
    } else {
        "budget_exceeded"
    };
    persist_state(
        file,
        &pack,
        &frames,
        &records,
        total_evals,
        status,
        ledger,
        total_wall_s,
        predecessor,
    )
}

fn render(command: &'static str, out: Outcome, mode: OutputMode) -> CommandOutput {
    let exit_code = match out.status {
        "completed" => exit::SUCCESS,
        "cancelled" => exit::CANCELLED,
        _ => exit::BUDGET,
    };
    let stdout = match mode {
        OutputMode::Json => format!(
            "{{\"command\":{command:?},\"status\":{:?},\"run_id\":{:?},\"run\":{:?},\"headline\":{},\"receipt\":{}}}\n",
            out.status,
            out.pointer,
            out.pointer,
            quoted(&out.headline),
            out.receipt
        ),
        OutputMode::Text => format!(
            "command={command}\nstatus={}\nrun={}\nauthority=recorded-motion-fiber-frame\n{}\n",
            out.status, out.pointer, out.headline
        ),
    };
    CommandOutput {
        exit_code,
        stdout,
        stderr: out.log_text,
    }
}

/// Prepared seismic frame study model admitted by `study.run`.
pub(super) struct PreparedStudy(SeismicFileSpec);

impl PreparedStudy {
    pub(super) fn parse(source: &str) -> std::result::Result<Self, String> {
        parse_file_spec(source, None)
            .map(Self)
            .map_err(|e| format!("{}: {}", e.code, e.message))
    }

    pub(super) fn source(&self) -> &str {
        &self.0.canonical
    }

    pub(super) fn seed(&self) -> u64 {
        self.0.study.seed
    }

    pub(super) fn budget_limits(&self) -> (f64, u64) {
        (self.0.wall_s, self.0.memory_bytes)
    }

    pub(super) fn check_budget(&self, text: Option<&str>) -> std::result::Result<(), String> {
        parse_budget_override(text)
            .map(|_| ())
            .map_err(|e| format!("{}: {}", e.code, e.message))
    }

    pub(super) fn run(
        &self,
        ledger_path: &Path,
        override_text: Option<&str>,
        mode: OutputMode,
    ) -> CommandOutput {
        let res = (|| -> Result<Outcome> {
            let cap = parse_budget_override(override_text)?;
            let ledger = Ledger::open(
                ledger_path
                    .to_str()
                    .ok_or_else(|| fail("cli-study-seismic-ledger-path", "ledger path not UTF-8"))?,
            )?;
            drive(&self.0, &ledger, cap, None)
        })();
        match res {
            Ok(out) => render("study", out, mode),
            Err(err) => failure_output("study", mode, err),
        }
    }
}

pub(crate) fn looks_like(path: &Path) -> bool {
    if path.extension().and_then(|v| v.to_str()) != Some("fsim") {
        return false;
    }
    let Ok(file) = std::fs::File::open(path) else {
        return false;
    };
    let mut bytes = Vec::new();
    if file
        .take(MAX_PROJECT_BYTES + 1)
        .read_to_end(&mut bytes)
        .is_err()
        || bytes.len() as u64 > MAX_PROJECT_BYTES
    {
        return false;
    }
    std::str::from_utf8(&bytes).is_ok_and(looks_like_source)
}

pub(super) fn looks_like_source(source: &str) -> bool {
    let Ok(root) = fs_ir::sexpr::parse(source) else {
        return false;
    };
    if root.head() != Some("fsim-study") {
        return false;
    }
    root.items().is_some_and(|items| {
        items
            .iter()
            .filter(|item| item.head() == Some("physics"))
            .filter_map(Node::items)
            .any(|items| {
                items.windows(2).any(|pair| {
                    matches!(&pair[0].kind, NodeKind::Keyword(k) if k == "type")
                        && matches!(&pair[1].kind, NodeKind::Symbol(n) | NodeKind::Str(n) if n == "seismic-frame-2d")
                })
            })
    })
}

pub(crate) fn owns_run(pointer: &str, ledger_path: &Path) -> bool {
    let Some(path_str) = ledger_path.to_str() else {
        return false;
    };
    let Ok(ledger) = Ledger::open(path_str) else {
        return false;
    };
    load(&ledger, pointer).is_ok()
}

pub(crate) fn study_path(
    path: &Path,
    ledger_path: &Path,
    override_text: Option<&str>,
    mode: OutputMode,
) -> CommandOutput {
    let res = (|| -> Result<Outcome> {
        let cap = parse_budget_override(override_text)?;
        let bytes = super::read_input_snapshot(path, MAX_PROJECT_BYTES)
            .map_err(|e| fail("cli-study-seismic-read", e))?;
        let text = std::str::from_utf8(&bytes)
            .map_err(|e| fail("cli-study-seismic-utf8", e.to_string()))?;
        let source_dir = path.parent().map(Path::to_path_buf);
        let file = parse_file_spec(text, source_dir)?;
        let ledger = Ledger::open(
            ledger_path
                .to_str()
                .ok_or_else(|| fail("cli-study-seismic-ledger-path", "ledger path not UTF-8"))?,
        )?;
        drive(&file, &ledger, cap, None)
    })();
    match res {
        Ok(out) => render("study", out, mode),
        Err(err) => failure_output("study", mode, err),
    }
}

pub(crate) fn resume_path(
    pointer: &str,
    ledger_path: &Path,
    override_text: Option<&str>,
    mode: OutputMode,
) -> CommandOutput {
    let res = (|| -> Result<Outcome> {
        let cap = parse_budget_override(override_text)?;
        let ledger = Ledger::open(
            ledger_path
                .to_str()
                .ok_or_else(|| fail("cli-study-seismic-ledger-path", "ledger path not UTF-8"))?,
        )?;
        let loaded = load(&ledger, pointer)?;
        if loaded.value.str_field("status") == Some("completed") {
            resolve_study_wall_s(&ledger, &loaded.hash, &loaded.value)
                .map_err(|e| fail("cli-study-seismic-receipt", e))?;
            let headline = loaded.value.str_field("headline").unwrap_or("").to_owned();
            return Ok(Outcome {
                pointer: pointer.to_owned(),
                receipt: loaded.bytes,
                status: "completed",
                headline,
                log_text: String::new(),
            });
        }
        let src_bytes = linked(&ledger, &loaded.value, "source", "study-source")?;
        let src_text = String::from_utf8(src_bytes)
            .map_err(|e| fail("cli-study-seismic-utf8", e.to_string()))?;
        let source_dir = loaded
            .value
            .str_field("source_dir")
            .map(PathBuf::from);
        let file = parse_file_spec(&src_text, source_dir)?;
        drive(&file, &ledger, cap, Some(&loaded))
    })();
    match res {
        Ok(out) => render("resume", out, mode),
        Err(err) => failure_output("resume", mode, err),
    }
}

pub(crate) fn export(
    command: &'static str,
    pointer: &str,
    path: Option<&Path>,
    mode: OutputMode,
) -> CommandOutput {
    let res = (|| -> Result<String> {
        let path = path.filter(|v| v.is_file()).ok_or_else(|| {
            fail(
                "cli-study-seismic-ledger-missing",
                "study export requires an existing ledger operand",
            )
        })?;
        let ledger = Ledger::open(
            path.to_str()
                .ok_or_else(|| fail("cli-study-seismic-ledger-path", "ledger path not UTF-8"))?,
        )?;
        let loaded = load(&ledger, pointer)?;
        if loaded.value.str_field("status") != Some("completed") {
            return Err(fail(
                "cli-study-seismic-incomplete",
                "cannot export report/package for an incomplete seismic study checkpoint; resume it first",
            ));
        }
        let dir = path.parent().unwrap_or_else(|| Path::new("."));
        let fields: &[(&str, &str, &str)] = if command == "package" {
            &[("package", "study-package", "fspkg")]
        } else {
            &[
                ("report_html", "study-report-html", "html"),
                ("report_json", "study-report-json", "json"),
            ]
        };
        let mut paths = String::new();
        for &(key, kind, ext) in fields {
            let bytes = linked(&ledger, &loaded.value, key, kind)?;
            if key == "package" {
                let text = std::str::from_utf8(&bytes)
                    .map_err(|e| fail("cli-study-seismic-package", e.to_string()))?;
                let package = EvidencePackage::from_json(text)
                    .map_err(|e| fail("cli-study-seismic-package", e.to_string()))?;
                if !fs_checker::check(&package).passed() {
                    return Err(fail(
                        "cli-study-seismic-package",
                        "retained seismic frame package failed structural verification",
                    ));
                }
            }
            let dest = dir.join(format!("{pointer}.{ext}"));
            crate::report::write_retained(&dest, &bytes)
                .map_err(|e| fail("cli-study-seismic-export", e))?;
            let _ = write!(paths, ",{key:?}:{}", quoted(&dest.to_string_lossy()));
        }
        Ok(format!(
            "{{\"command\":{command:?},\"status\":\"ok\",\"run\":{pointer:?},\"study_status\":\"completed\",\"authority\":\"recorded-motion-fiber-frame\",\"verification\":\"sealed-evidence\"{}{paths}}}\n",
            if command == "package" {
                ",\"checker\":\"pass\",\"checker_authority\":\"structural-integrity-only\""
            } else {
                ""
            }
        ))
    })();
    match res {
        Ok(mut stdout) => {
            if matches!(mode, OutputMode::Text) {
                let value = JsonValue::parse(&stdout).expect("generated seismic export JSON");
                stdout = format!(
                    "command={command}\nstatus=ok\nrun={pointer}\nauthority=recorded-motion-fiber-frame\n"
                );
                for key in ["study_status", "report_html", "report_json", "package", "checker"] {
                    if let Some(v) = value.str_field(key) {
                        let _ = writeln!(stdout, "{key}={}", crate::escape_text(v));
                    }
                }
            }
            CommandOutput {
                exit_code: exit::SUCCESS,
                stdout,
                stderr: String::new(),
            }
        }
        Err(err) => failure_output(command, mode, err),
    }
}
