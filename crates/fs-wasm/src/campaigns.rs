//! fs-wasm · CAMPAIGN tier (Tier IV) — ten evidence-bearing end-to-end campaign
//! pipelines in the browser.
//!
//! Each function here runs a real FrankenSim campaign targeted at
//! `wasm32-unknown-unknown`. There are no mock results; where browser-only
//! constraints require a checked transcription, that boundary is called out.
//! The
//! sum-of-squares global-optimality proofs, the numerical homogenization, the
//! Lyapunov/spectral flutter certificates, the tropical critical-path
//! scheduler, the PDHG truss layout LP, the Kalman/VoI sensor planner, the
//! interval-certified neural SDF, the MAP-Elites grammar illuminator, the
//! anytime-valid Bayesian-optimization stop, and the lattice-Boltzmann
//! credibility map are composed from the same pure-Rust numerical leaves.
//!
//! SAFETY CONTRACT (identical to the rest of the crate): `unsafe_code` is
//! forbidden, every input is clamped to a safe range, every fallible kernel
//! result is folded to `NaN` / an empty vector, and every documented panic
//! precondition of the composed crates is respected (`fs_eproc::
//! BettingEProcess::new` needs `0 < null_mean < 1`; `::observe` needs
//! `x ∈ [0, 1]`; `fs_archive::MapElites::add` needs `fitness ≥ 0` and finite;
//! `fs_lbm::plan_scaling` needs positive Reynolds and length). Nothing here
//! can trap — a wasm trap would kill the whole page.
//!
//! Where a campaign's `run_campaign` returns only final scalars but the viz
//! needs a per-iteration trajectory / geometry, the campaign's `run_campaign`
//! body is transcribed here using the same public APIs (and the campaign
//! crate's public helpers) so results stay aligned with the native conformance
//! tests. Those campaigns are: AnytimeBO, GrammarForge, and TrussPath.
//! CampaignSchedule now exposes its visualization fields directly and is
//! invoked through its canonical admitted API. FlowCert calls `run_campaign`
//! outright — every claim it publishes is the report's — and re-marches only
//! the two spotlight velocity profiles, which the report does not carry.

use fs_archive::MapElites;
use fs_bo::{Gp, Kernel, Matern, expected_improvement};
use fs_eproc::{BettingEProcess, GaussianMixtureCs};
use fs_evidence::{Color, ColorRank};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_lbm::{Lbm, plan_scaling, poiseuille_analytic};
use fs_flagship_e2e::campaigns::neuroshape::{
    CancellationDetail, ComponentCountEvidence, LocalizationStage,
    NEUROSHAPE_COMPONENT_EVIDENCE_SCHEMA_VERSION, NEUROSHAPE_LOCALIZATION_SCHEMA_VERSION,
    NeuroShapeReport, StageDetail, SurfaceLocalization, SurfaceLocalizationStatus,
};
use fs_rep_neural::{Layer, MlpSdf, SafeStepStatus};
use fs_flagship_e2e::campaigns::schedule::{ScheduleDisposition, Study};
use fs_shapeprog::max_sdf_discrepancy;
use fs_sparse::{Coo, Csr};
use fs_truss::{LayoutCertificateLimits, LayoutCertificateProblem, PdhgSettings};
use fs_flagship_e2e::campaigns::truss::{
    LOAD_PATH_ACTIVE_FORCE_FLOOR, LOAD_PATH_ACTIVE_RELATIVE_THRESHOLD, LoadPathCertificateStatus,
    analyze_load_path, certify_load_path, estimated_optimality_color,
    load_path_color_from_certificate, optimality_color_from_certificate,
};
use fs_viz::Grid2;
use fs_voi::{Action, ActionKind, DesignEstimate, Uncertainty};

/* ======================================================================= */
/*  Small shared helpers                                                    */
/* ======================================================================= */

/// Map an epistemic [`ColorRank`] to the wire code `2 = Verified`,
/// `1 = Validated`, `0 = Estimated`.
pub(crate) fn rank_code(r: ColorRank) -> f64 {
    match r {
        ColorRank::Verified => 2.0,
        ColorRank::Validated => 1.0,
        ColorRank::Estimated => 0.0,
    }
}

/// `(verified_flag, lo, hi)` for a [`Color`] — the `Verified` interval, or
/// `(0, NaN, NaN)` for anything weaker.
pub(crate) fn verified_bounds(c: &Color) -> (f64, f64, f64) {
    match c {
        Color::Verified { lo, hi } => (1.0, *lo, *hi),
        _ => (0.0, f64::NAN, f64::NAN),
    }
}

/// Construct the bounded deterministic context used only by cold certificate
/// work in browser campaigns. No task, thread, or context escapes this scope.
pub(crate) fn with_certificate_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0x7A55_5741_534D_0001,
                kernel_id: 1,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

/// A finite value passes through; `±∞` / `NaN` fold to `NaN` (log/plot-safe).
fn fon(x: f64) -> f64 {
    if x.is_finite() { x } else { f64::NAN }
}

/// `n` evenly spaced points on `[lo, hi]` inclusive (`n == 1` ⇒ just `lo`).
fn linspace(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![lo];
    }
    (0..n)
        .map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64)
        .collect()
}

/* ======================================================================= */
/*  1 · ProofRobust — fs-robustopt-e2e (fs-sos × fs-robust × fs-evidence)   */
/* ======================================================================= */

/// **ProofRobust**: three design families whose nominal global optima are each
/// PROVEN by an executable sum-of-squares certificate ([`fs_sos`]), then ranked
/// by worst-case CVaR under a `±sigma` manufacturing-tolerance grid
/// ([`fs_robust`]). The lowest-nominal family is not the robust winner — a
/// flatter family wins under CVaR — and both facts carry honest colors
/// ([`fs_evidence`]): the nominal optimum is `Verified`, the CVaR is
/// `Estimated`. Runs the real `fs_flagship_e2e::campaigns::robustopt::run_campaign` on the fixed
/// `demo_families()` (curvatures 1.0 / 0.5 / 2.0, all with `x* = 2`).
///
/// `alpha` — CVaR confidence (clamped `0.5..=0.999`); `sigma` — tolerance
/// half-width (clamped `0..=5`); `n` — tolerance grid points (clamped
/// `3..=201`). Default `(0.9, 2.0, 41)`.
///
/// Output layout (length `6 + 6·F`, `F` = family count = 3):
/// - `[0]` — `F`.
/// - `[1]` — `certified_count` (families with an SOS-proven optimum).
/// - `[2]` — `reorders` (1 if the robust winner ≠ the nominal winner).
/// - `[3]` — `headline_rank` (2 Verified / 1 Validated / 0 Estimated — the
///   robust winner's weakest input color; `Estimated` for a CVaR).
/// - `[4]` — `nominal_winner_idx` (family index, lowest nominal cost).
/// - `[5]` — `robust_winner_idx` (family index, lowest robust CVaR cost).
/// - then `F` blocks of 6: `[x_star, nominal_cost, robust_cost, verified_flag,
///   cert_lo, cert_hi]` — the proven optimizer, its proven nominal cost, its
///   worst-case CVaR cost, whether the SOS proof checked, and the certified
///   `[lo, hi]` enclosure of the nominal optimum (`NaN` if unverified).
pub fn proofrobust(alpha: f64, sigma: f64, n: usize) -> Vec<f64> {
    let alpha = alpha.clamp(0.5, 0.999);
    let sigma = sigma.clamp(0.0, 5.0);
    let n = n.clamp(3, 201);

    let families = fs_flagship_e2e::campaigns::robustopt::demo_families();
    let report = fs_flagship_e2e::campaigns::robustopt::run_campaign(&families, alpha, sigma, n);
    let idx_of = |name: &str| -> f64 {
        report
            .families
            .iter()
            .position(|f| f.name == name)
            .map_or(-1.0, |i| i as f64)
    };

    let f = report.families.len();
    let mut out = Vec::with_capacity(6 + 6 * f);
    out.push(f as f64);
    out.push(report.certified_count as f64);
    out.push(if report.robustness_reorders { 1.0 } else { 0.0 });
    out.push(rank_code(report.headline_rank));
    out.push(idx_of(&report.nominal_winner));
    out.push(idx_of(&report.robust_winner));
    for v in &report.families {
        let (vf, lo, hi) = verified_bounds(&v.nominal_color);
        out.push(v.x_star);
        out.push(fon(v.nominal_cost));
        out.push(fon(v.robust_cost));
        out.push(vf);
        out.push(lo);
        out.push(hi);
    }
    out
}

/* ======================================================================= */
/*  2 · MetamatCert — fs-metamat-e2e (fs-lattice × fs-sos × fs-evidence)     */
/* ======================================================================= */

/// **MetamatCert**: the certified stiffness-density frontier of a holed-plate
/// metamaterial. Numerical homogenization ([`fs_lattice`]) gives each porosity
/// an effective Voigt tensor and density; every point is PROVEN PSD-stable
/// (`fs_sos::is_psd`) and Voigt-admissible (`fs_lattice::voigt_bound`). An
/// all-stable, all-admissible frontier is `Verified`. Runs the real
/// `fs_flagship_e2e::campaigns::metamat::run_campaign` on `radii = linspace(0, rmax, points)`.
///
/// `n` — unit-cell resolution (clamped `6..=14`); `points` — frontier
/// resolution (clamped `2..=12`); `rmax` — max hole radius (clamped
/// `0.05..=0.45`). Default `(10, 6, 0.40)` (reproduces `default_radii()`).
///
/// Output layout (length `7 + 6·P`, `P` = frontier points):
/// - `[0]` — `P`.
/// - `[1]` — `c_solid` (solid-cell axial stiffness `C₁₁ˢᵒˡⁱᵈ`).
/// - `[2]` — `all_stable` (0/1).
/// - `[3]` — `all_admissible` (0/1).
/// - `[4]` — `stiffness_monotone` (0/1 — `C₁₁` decreasing in porosity).
/// - `[5]` — `solid_specific_optimal` (0/1 — Voigt proves the solid maximizes
///   specific stiffness).
/// - `[6]` — `color_verified` (0/1 — the frontier's stability color).
/// - then `P` blocks of 6: `[r, density, c11, specific_stiffness, stable,
///   admissible]`.
pub fn metamatcert(n: usize, points: usize, rmax: f64) -> Vec<f64> {
    let n = n.clamp(6, 14);
    let points = points.clamp(2, 12);
    let rmax = rmax.clamp(0.05, 0.45);
    let radii = linspace(0.0, rmax, points);

    let report = fs_flagship_e2e::campaigns::metamat::run_campaign(n, &radii);
    let p = report.frontier.len();
    let mut out = Vec::with_capacity(7 + 6 * p);
    out.push(p as f64);
    out.push(fon(report.c_solid));
    out.push(if report.all_stable { 1.0 } else { 0.0 });
    out.push(if report.all_admissible { 1.0 } else { 0.0 });
    out.push(if report.stiffness_monotone { 1.0 } else { 0.0 });
    out.push(if report.solid_is_specific_optimal {
        1.0
    } else {
        0.0
    });
    out.push(
        if matches!(report.stability_color, Color::Verified { .. }) {
            1.0
        } else {
            0.0
        },
    );
    for c in &report.frontier {
        out.push(c.r);
        out.push(fon(c.density));
        out.push(fon(c.c11));
        out.push(fon(c.specific_stiffness));
        out.push(if c.stable { 1.0 } else { 0.0 });
        out.push(if c.admissible { 1.0 } else { 0.0 });
    }
    out
}

/* ======================================================================= */
/*  3 · FlutterCert — fs-flutter-e2e (fs-sos × fs-spectral × fs-couple)      */
/* ======================================================================= */

/// **FlutterCert**: the added-mass flutter boundary `μ* = 2` PROVEN by a
/// Lyapunov certificate (`fs_sos::lyapunov_certifies_stability`) and
/// cross-checked against the necessary-AND-sufficient eigenvalue criterion —
/// `A(μ)`'s ACTUAL eigenvalues `−1 ± √(μ−1)`, a genuinely different function of
/// μ than the (merely sufficient) `P = I` Lyapunov condition. Index `[3]` is `1`
/// only when both criteria witness the SAME adjacent stable-to-unstable bracket
/// and classify every sample alike; two co-truncated stable maxima are not
/// agreement. Separately, [`fs_spectral`] recomputes the symmetric-part
/// abscissa, which IS the `P = I` Lyapunov condition (`−1 + μ/2 < 0`), so that
/// agreement is an IMPLEMENTATION cross-check between two crates, not
/// independent evidence, and it is not serialized here. A partitioned coupled
/// solve ([`fs_couple`]) shows naive staggering diverges early while Aitken
/// relaxation reaches the boundary. Runs the real
/// `fs_flagship_e2e::campaigns::flutter::run_campaign`.
///
/// `lo`/`hi` — μ sweep bounds (clamped `lo ∈ 0.05..=2.9`,
/// `hi ∈ lo+0.1..=3.0`); `steps` — samples (clamped `2..=200`). Default
/// `(0.55, 2.45, 20)`.
///
/// Output layout (length `9 + 5·S`, `S` = sample count):
/// - `[0]` — `S`.
/// - `[1]` — `lyapunov_boundary` (largest sampled μ the Lyapunov proof
///   certifies stable; a lower-side sample, not by itself a boundary location).
/// - `[2]` — `eigen_boundary` (largest sampled μ the independent
///   actual-eigenvalue criterion calls stable; likewise not a location).
/// - `[3]` — `boundaries_agree` (0/1) — both criteria witnessed the same
///   ordered stable-to-unstable bracket.
/// - `[4]` — `naive_boundary` (largest μ the naive solve converged).
/// - `[5]` — `aitken_boundary` (largest μ Aitken converged).
/// - `[6]` — `aitken_beats_naive` (0/1).
/// - `[7]` — `witness_mu` (`NaN` if none) — a μ where the proof holds, naive
///   fails, Aitken succeeds.
/// - `[8]` — `witness_decay_rate_verified` (0/1): the witness carries a
///   `Verified` enclosure of ONE named quantity — the LARGEST eigenvalue real
///   part of `A(witness_mu)`, the asymptotic decay rate — whose endpoints are
///   `fs_flagship_e2e::campaigns::flutter::spectral_abscissa_interval`'s outward-rounded ones. It is
///   NOT an enclosure of the operator's spectrum: for `μ > 1` the second
///   eigenvalue's real part `−1 − √(μ−1)` lies strictly below it. The endpoints
///   themselves are not serialized in this layout.
/// - then `S` blocks of 5: `[mu, lyapunov_stable, spectral_abscissa,
///   naive_converged, aitken_converged]`, where `spectral_abscissa` is the
///   largest real part of `A(μ)`'s actual eigenvalues (the independent
///   criterion), NOT the `fs_spectral` symmetric-part value.
pub fn fluttercert(lo: f64, hi: f64, steps: usize) -> Vec<f64> {
    let lo = lo.clamp(0.05, 2.9);
    let hi = hi.clamp(lo + 0.1, 3.0);
    let steps = steps.clamp(2, 200);

    let report = fs_flagship_e2e::campaigns::flutter::run_campaign(lo, hi, steps);
    let s = report.samples.len();
    let mut out = Vec::with_capacity(9 + 5 * s);
    out.push(s as f64);
    out.push(fon(report.lyapunov_boundary));
    out.push(fon(report.eigen_boundary));
    out.push(if report.boundaries_agree { 1.0 } else { 0.0 });
    out.push(fon(report.naive_boundary));
    out.push(fon(report.aitken_boundary));
    out.push(if report.aitken_beats_naive { 1.0 } else { 0.0 });
    out.push(report.witness_mu.map_or(f64::NAN, fon));
    out.push(
        if matches!(
            report.witness_decay_rate_color,
            Some(Color::Verified { .. })
        ) {
            1.0
        } else {
            0.0
        },
    );
    for sm in &report.samples {
        out.push(sm.mu);
        out.push(if sm.lyapunov_stable { 1.0 } else { 0.0 });
        out.push(fon(sm.spectral_abscissa));
        out.push(if sm.naive_converged { 1.0 } else { 0.0 });
        out.push(if sm.aitken_converged { 1.0 } else { 0.0 });
    }
    out
}

/* ======================================================================= */
/*  4 · CampaignSchedule — fs-schedule-e2e (fs-tropical × fs-voi)            */
/* ======================================================================= */

/// **CampaignSchedule**: the outward-bounded makespan of a design campaign as a
/// tropical (max-plus) critical path ([`fs_tropical`]) — `Verified` by an
/// enclosure —
/// plus an EVPI-driven Act/Stop recommendation over the candidate designs
/// ([`fs_voi`]). The canonical [`fs_flagship_e2e::campaigns::schedule::run_campaign`] admission path
/// supplies the per-study slack vector and typed disposition for the viz.
///
/// Fixed scenario (studies `surrogate-B(2)`, `hifi-B(8,[0])`,
/// `sample-scenarios(4)`, `windtunnel-A(latency)`, `decide(1,[1,2,3])`;
/// designs A/B/C; actions hifi-B/sample-B/windtunnel-A), parametrized by the
/// long-pole latency, the contender B's mean cost, and the stop threshold.
///
/// `windtunnel_latency` — clamped `5..=15` (default 12); `design_b_mean` —
/// clamped `0.60..=1.10` (default 0.65); `stop_threshold` — clamped
/// `0..=1e3` (default 1e-6).
///
/// Output layout (length `12 + 2·N + P`, `N` = studies = 5, `P` = critical
/// path length):
/// - `[0]` — `makespan`.
/// - `[1]`,`[2]` — outward-rounded `makespan_lo`, `makespan_hi` (the
///   `Verified` interval containing `makespan`).
/// - `[3]` — `N` (study count).
/// - `[4]` — `P` (critical-path length).
/// - `[5]` — `bottleneck_idx` (study index; `-1` if none).
/// - `[6]` — `evpi`.
/// - `[7]` — `flip_risk` (top-two ranking-flip probability).
/// - `[8]` — `should_stop` (0/1).
/// - `[9]` — `leading_design_idx` (0=A,1=B,2=C — lowest cost).
/// - `[10]` — `rec_code` (0 = Act, 1 = robust Stop, 2 = expand menu).
/// - `[11]` — `value_per_cost` of the recommended action (`NaN` if Stop).
/// - then `N` study latencies; then `N` study slacks; then `P` critical-path
///   study indices (source → sink).
pub fn schedule_campaign(
    windtunnel_latency: f64,
    design_b_mean: f64,
    stop_threshold: f64,
) -> Vec<f64> {
    let wt = windtunnel_latency.clamp(5.0, 15.0);
    let b_mean = design_b_mean.clamp(0.60, 1.10);
    let thr = stop_threshold.clamp(0.0, 1.0e3);

    let studies = vec![
        Study::new("surrogate-B", 2.0, vec![]),
        Study::new("hifi-B", 8.0, vec![0]),
        Study::new("sample-scenarios", 4.0, vec![]),
        Study::new("windtunnel-A", wt, vec![]),
        Study::new("decide", 1.0, vec![1, 2, 3]),
    ];
    let latencies: Vec<f64> = studies.iter().map(|study| study.latency).collect();
    let n = studies.len();

    // Candidate designs (fs-voi MINIMIZES; lower cost is better).
    let designs = vec![
        DesignEstimate::new(
            "A",
            0.60,
            Uncertainty {
                numerical: 0.05,
                statistical: 0.05,
                model: 0.08,
            },
        ),
        DesignEstimate::new(
            "B",
            b_mean,
            Uncertainty {
                numerical: 0.08,
                statistical: 0.06,
                model: 0.10,
            },
        ),
        DesignEstimate::new(
            "C",
            0.90,
            Uncertainty {
                numerical: 0.05,
                statistical: 0.05,
                model: 0.05,
            },
        ),
    ];
    let actions = vec![
        Action {
            name: "hifi-B".into(),
            kind: ActionKind::Simulate,
            target_design: "B".into(),
            reduction: 0.9,
            cost: 8.0,
        },
        Action {
            name: "sample-B".into(),
            kind: ActionKind::Sample,
            target_design: "B".into(),
            reduction: 0.7,
            cost: 4.0,
        },
        Action {
            name: "windtunnel-A".into(),
            kind: ActionKind::Test,
            target_design: "A".into(),
            reduction: 0.8,
            cost: 12.0,
        },
    ];

    let Ok(report) = fs_flagship_e2e::campaigns::schedule::run_campaign(&studies, &designs, &actions, thr) else {
        let mut out = vec![f64::NAN; 12];
        out[3] = n as f64;
        out[4] = 0.0;
        out.extend_from_slice(&latencies);
        out.extend(std::iter::repeat_n(f64::NAN, n));
        return out;
    };
    let (makespan_lo, makespan_hi) = match &report.makespan_color {
        Color::Verified { lo, hi } => (*lo, *hi),
        _ => (f64::NAN, f64::NAN),
    };
    let leading_idx = designs
        .iter()
        .position(|design| design.name == report.leading_design)
        .map_or(-1.0, |index| index as f64);
    let rec_code = match report.disposition {
        ScheduleDisposition::Act => 0.0,
        ScheduleDisposition::RobustStop => 1.0,
        ScheduleDisposition::NoEffectiveAction => 2.0,
    };

    let p = report.critical_path.len();
    let mut out = Vec::with_capacity(12 + 2 * n + p);
    out.push(report.makespan);
    out.push(makespan_lo);
    out.push(makespan_hi);
    out.push(n as f64);
    out.push(p as f64);
    out.push(report.bottleneck_index.map_or(-1.0, |index| index as f64));
    out.push(fon(report.evpi));
    out.push(fon(report.flip_risk));
    out.push(if report.should_stop { 1.0 } else { 0.0 });
    out.push(leading_idx);
    out.push(rec_code);
    out.push(fon(report
        .recommendation_value_per_cost
        .unwrap_or(f64::NAN)));
    out.extend_from_slice(&latencies);
    for &s in &report.slack {
        out.push(fon(s));
    }
    for &i in &report.critical_path {
        out.push(i as f64);
    }
    out
}

/* ======================================================================= */
/*  5 · TrussPath — fs-truss-e2e (fs-truss × fs-tropical)                    */
/* ======================================================================= */

/// A lean, **fnx-free** ground structure — exactly the fields the truss LP and
/// the critical-path logic actually read (`nodes`, `members`, `lengths`).
///
/// WHY THIS EXISTS: `fs_truss::GroundStructure::try_grid` additionally builds
/// an `fnx_classes::Graph`, whose internal compatibility-evidence path reads a
/// platform time source during construction (fine natively) that *compiles but TRAPS at
/// runtime* on `wasm32-unknown-unknown` ("time not implemented on this
/// platform") — killing the page. The truss LP never reads that graph, so the
/// grid enumeration, the numerical core of LP `try_assemble`, and the PDHG
/// `solve`/`diagnostics` are transcribed here so the wasm runtime path never
/// touches fnx. It shares the
/// same bounded tropical analysis, but cross-implementation bit identity is not
/// claimed until a retained native/WASM golden verifies it.
struct LeanGround {
    nodes: Vec<[f64; 2]>,
    members: Vec<(usize, usize)>,
    lengths: Vec<f64>,
}

/// Replicates the candidate enumeration in `GroundStructure::try_grid`
/// (ground.rs) WITHOUT the fnx
/// `Graph`: the node grid, the length-bound filter, and the collinear-through-
/// node skip. (Our rules carry an empty `angles` set, so the direction filter
/// is a no-op and is omitted.)
fn truss_grid(nx: usize, ny: usize, w: f64, h: f64, min_len: f64, max_len: f64) -> LeanGround {
    let mut nodes = Vec::with_capacity(nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            nodes.push([
                w * i as f64 / (nx - 1) as f64,
                h * j as f64 / (ny - 1) as f64,
            ]);
        }
    }
    let n = nodes.len();
    let mut members = Vec::new();
    let mut lengths = Vec::new();
    for a in 0..n {
        for b in (a + 1)..n {
            let dx = nodes[b][0] - nodes[a][0];
            let dy = nodes[b][1] - nodes[a][1];
            let len = dx.hypot(dy);
            if len < min_len || len > max_len {
                continue;
            }
            // Skip members that pass exactly through another node.
            let mut through = false;
            for (c, node) in nodes.iter().enumerate() {
                if c == a || c == b {
                    continue;
                }
                let cx = node[0] - nodes[a][0];
                let cy = node[1] - nodes[a][1];
                let cross = cx * dy - cy * dx;
                let dot = cx * dx + cy * dy;
                if cross.abs() < 1e-9 * len && dot > 1e-12 && dot < len * len - 1e-12 {
                    through = true;
                    break;
                }
            }
            if through {
                continue;
            }
            members.push((a, b));
            lengths.push(len);
        }
    }
    LeanGround {
        nodes,
        members,
        lengths,
    }
}

/// The assembled layout LP (fs-sparse only) — a transcription of
/// `fs_truss::LayoutLp` over the lean ground structure.
struct LeanLp {
    a: Csr,
    at: Csr,
    c: Vec<f64>,
    b: Vec<f64>,
    norm_est: f64,
}

/// The PDHG solve diagnostics.
struct LeanReport {
    iters: usize,
    volume: f64,
    gap: f64,
    eq_residual: f64,
}

impl LeanLp {
    /// Numerical transcription of `fs_truss::LayoutLp::try_assemble` (lp.rs),
    /// without the native admitted-value and `Cx` boundary.
    fn assemble(
        gs: &LeanGround,
        supported: &dyn Fn(usize, usize) -> bool,
        loads: &dyn Fn(usize) -> [f64; 2],
        sigma_y: f64,
    ) -> LeanLp {
        let n = gs.nodes.len();
        let mut dof_map: Vec<Option<usize>> = Vec::with_capacity(2 * n);
        let mut nf = 0usize;
        for node in 0..n {
            for comp in 0..2 {
                if supported(node, comp) {
                    dof_map.push(None);
                } else {
                    dof_map.push(Some(nf));
                    nf += 1;
                }
            }
        }
        let m = gs.members.len();
        let mut coo = Coo::new(nf, 2 * m);
        for (k, &(a, b)) in gs.members.iter().enumerate() {
            let dx = (gs.nodes[b][0] - gs.nodes[a][0]) / gs.lengths[k];
            let dy = (gs.nodes[b][1] - gs.nodes[a][1]) / gs.lengths[k];
            // Match `fs_truss::lp::member_equilibrium_entries`: a tensile member
            // pulls inward; the balancing applied loads point outward.
            let entries = [(2 * a, -dx), (2 * a + 1, -dy), (2 * b, dx), (2 * b + 1, dy)];
            for (dof, v) in entries {
                if let Some(row) = dof_map[dof] {
                    coo.push(row, k, v);
                    coo.push(row, m + k, -v);
                }
            }
        }
        let a_mat = coo.assemble();
        let at = fs_sparse::ops::transpose(&a_mat);
        let mut b_vec = vec![0.0f64; nf];
        for node in 0..n {
            let f = loads(node);
            for comp in 0..2 {
                if let Some(row) = dof_map[2 * node + comp] {
                    b_vec[row] = f[comp];
                }
            }
        }
        let mut c = Vec::with_capacity(2 * m);
        for &l in &gs.lengths {
            c.push(l / sigma_y);
        }
        for &l in &gs.lengths {
            c.push(l / sigma_y);
        }
        // Power iteration for ‖A‖ (deterministic start).
        let mut v: Vec<f64> = (0..2 * m).map(|i| 1.0 + ((i % 7) as f64) * 0.1).collect();
        let mut norm_est = 1.0;
        let mut av = vec![0.0f64; nf];
        for _ in 0..30 {
            a_mat.spmv(&v, &mut av);
            let mut atv = vec![0.0f64; 2 * m];
            at.spmv(&av, &mut atv);
            let nrm = atv.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-30);
            norm_est = nrm.sqrt();
            for (vi, ai) in v.iter_mut().zip(&atv) {
                *vi = ai / nrm;
            }
        }
        LeanLp {
            a: a_mat,
            at,
            c,
            b: b_vec,
            norm_est,
        }
    }

    /// Faithful transcription of `fs_truss::LayoutLp::diagnostics`.
    fn diagnostics(&self, x: &[f64], y: &[f64], bnorm: f64) -> (f64, f64, f64) {
        let primal: f64 = self.c.iter().zip(x).map(|(c, x)| c * x).sum();
        let mut aty = vec![0.0f64; self.c.len()];
        self.at.spmv(y, &mut aty);
        let mut scale = 1.0f64;
        for (a, c) in aty.iter().zip(&self.c) {
            if *a < -c && *a < 0.0 {
                scale = scale.min(-c / a);
            }
        }
        let dual: f64 = -(y.iter().zip(&self.b).map(|(y, b)| y * b).sum::<f64>()) * scale.max(0.0);
        let mut ax = vec![0.0f64; self.b.len()];
        self.a.spmv(x, &mut ax);
        let eq_res = ax
            .iter()
            .zip(&self.b)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt()
            / bnorm;
        let gap = (primal - dual).abs() / primal.abs().max(1e-30);
        (gap, eq_res, primal)
    }

    /// Faithful transcription of `fs_truss::LayoutLp::solve` (cold start,
    /// PDHG / Chambolle–Pock; trace dropped — the viz does not draw it).
    fn solve(
        &self,
        max_iters: usize,
        gap_tol: f64,
        check_every: usize,
    ) -> (Vec<f64>, Vec<f64>, LeanReport) {
        let nvar = self.c.len();
        let nrow = self.b.len();
        let mut x = vec![0.0; nvar];
        let mut y = vec![0.0; nrow];
        let step = 0.95 / self.norm_est.max(1e-30);
        let (tau, sigma) = (step, step);
        let bnorm = self.b.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);
        let mut report = LeanReport {
            iters: 0,
            volume: 0.0,
            gap: 0.0,
            eq_residual: 0.0,
        };
        let mut aty = vec![0.0f64; nvar];
        let mut ax = vec![0.0f64; nrow];
        let mut x_prev = x.clone();
        let mut xbar = vec![0.0f64; nvar];
        for it in 0..max_iters {
            self.at.spmv(&y, &mut aty);
            x_prev.copy_from_slice(&x);
            for i in 0..nvar {
                x[i] = (x[i] - tau * (self.c[i] + aty[i])).max(0.0);
            }
            for ((extrapolated, xi), previous) in xbar.iter_mut().zip(&x).zip(&x_prev) {
                *extrapolated = 2.0 * xi - previous;
            }
            self.a.spmv(&xbar, &mut ax);
            for r in 0..nrow {
                y[r] += sigma * (ax[r] - self.b[r]);
            }
            if (it + 1) % check_every == 0 || it + 1 == max_iters {
                let (gap, eq_res, primal) = self.diagnostics(&x, &y, bnorm);
                report.iters = it + 1;
                report.volume = primal;
                report.gap = gap;
                report.eq_residual = eq_res;
                if gap < gap_tol && eq_res < gap_tol {
                    break;
                }
            }
        }
        (x, y, report)
    }
}

/// **TrussPath**: a Michell ground-structure truss iterated toward minimum
/// volume and equilibrium by a first-order PDHG LP ([`fs_truss`], emitting a
/// reported objective-separation diagnostic), then an advisory tropical load
/// path through thresholded active bars. The checked endpoint/path analyzer is
/// shared with [`fs_truss_e2e`]; the solver body remains transcribed so the node
/// coordinates and per-member draw fields are available. Cantilever on
/// `[0,4]×[0,2]`, left edge supported, unit downward load at the free
/// bottom-right corner.
///
/// `nx`/`ny` — grid nodes per axis (clamped `2..=5` / `2..=4`); `gap_tol` —
/// PDHG relative-gap tolerance (clamped `1e-8..=1e-1`). Default `(4, 3, 1e-4)`
/// (43 candidate bars → 6 active, gap ≈ 7.8e-5).
///
/// Output layout (a flat array the viz slices):
/// - `[0]` — `M` (candidate members).
/// - `[1]` — `num_active`.
/// - `[2]` — `total_volume`.
/// - `[3]` — `gap` (PDHG relative primal/dual objective separation).
/// - `[4]` — `eq_residual`.
/// - `[5]` — `iters`.
/// - `[6]` — `solver_converged` (0/1; not a finite optimum certificate).
/// - `[7]` — `P` (critical-path length).
/// - `[8]` — `critical_path_volume`.
/// - `[9]` — `bottleneck_member_idx` (original member index; `-1` if none).
/// - `[10]` — `Nn` (node count).
/// - `[11]` — `load_node_idx`.
/// - then `2·Nn` node coordinates (`x, y` interleaved).
/// - then `M` blocks of 5: `[node_a, node_b, force, volume, is_active]`.
/// - then `P` critical-path member indices (original bar indices, load →
///   support).
/// - then 6 load-path proof fields: `[path_rank, path_verified, path_lo,
///   path_hi, replay_golden_low32, replay_golden_high32]`. The two golden words
///   are an exact wire representation of the non-authoritative drift sentinel;
///   authority remains the retained exact receipt and BLAKE3 solver identity.
/// - final 4 fields: `[optimality_rank, verified_flag, optimum_lo,
///   optimum_hi]`, where rank `2` and finite endpoints can come only from the
///   shared native/browser certificate-promotion gate.
pub fn trusspath(nx: usize, ny: usize, gap_tol: f64) -> Vec<f64> {
    let nx = nx.clamp(2, 5);
    let ny = ny.clamp(2, 4);
    let gap_tol = if gap_tol.is_finite() {
        gap_tol.clamp(1e-8, 1e-1)
    } else {
        1e-4
    };
    let (w, h) = (4.0f64, 2.0f64);

    // Fabrication rules (empty angle set): min/max member length.
    let min_len = 0.1;
    let max_len = w.hypot(h) / 1.5;
    let gs = truss_grid(nx, ny, w, h, min_len, max_len);
    let m = gs.members.len();
    let nn = gs.nodes.len();

    let support_nodes: Vec<usize> = (0..ny).map(|row| row * nx).collect();
    let supported = |node: usize, _comp: usize| node.is_multiple_of(nx);
    let load_node = nx - 1;
    let loads = |node: usize| {
        if node == load_node {
            [0.0, -1.0]
        } else {
            [0.0, 0.0]
        }
    };

    // Degenerate grid: no members ⇒ emit a minimal, non-trapping header.
    if m == 0 {
        let mut out = vec![0.0, 0.0, 0.0, f64::NAN, f64::NAN, 0.0, 0.0, 0.0, 0.0, -1.0];
        out.push(nn as f64);
        out.push(load_node as f64);
        for p in &gs.nodes {
            out.push(p[0]);
            out.push(p[1]);
        }
        out.extend_from_slice(&[
            0.0,
            0.0,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            0.0,
            0.0,
            f64::NAN,
            f64::NAN,
        ]);
        return out;
    }

    let lp = LeanLp::assemble(&gs, &supported, &loads, 1.0);
    let settings = PdhgSettings {
        max_iters: 60_000,
        gap_tol,
        check_every: 500,
    };
    let (x, y, report) = lp.solve(settings.max_iters, settings.gap_tol, settings.check_every);
    let force = |k: usize| x[k] - x[m + k];
    let volume = |k: usize| lp.c[k] * x[k] + lp.c[m + k] * x[m + k];
    let max_force = (0..m).map(|k| force(k).abs()).fold(0.0, f64::max);
    let active_tol =
        LOAD_PATH_ACTIVE_RELATIVE_THRESHOLD * max_force.max(LOAD_PATH_ACTIVE_FORCE_FLOOR);

    let active: Vec<usize> = (0..m).filter(|&k| force(k).abs() > active_tol).collect();

    let volumes: Vec<f64> = (0..m).map(volume).collect();
    let advisory_load_path = analyze_load_path(
        &gs.nodes,
        &gs.members,
        &active,
        &volumes,
        load_node,
        &support_nodes,
    )
    .ok();

    let (optimality_color, load_path_status) =
        match LayoutCertificateProblem::try_new(&lp.a, &lp.c, &lp.b) {
            Ok(problem) => with_certificate_cx(|cx| {
                let Ok(status) = problem.certify_optimum(
                    &x,
                    &y,
                    settings,
                    LayoutCertificateLimits::default(),
                    cx,
                ) else {
                    return (
                        estimated_optimality_color(report.gap, report.eq_residual),
                        None,
                    );
                };
                let optimality = optimality_color_from_certificate(
                    &problem,
                    &x,
                    &y,
                    settings,
                    &status,
                    report.gap,
                    report.eq_residual,
                    cx,
                )
                .unwrap_or_else(|_| estimated_optimality_color(report.gap, report.eq_residual));
                let load_path = certify_load_path(
                    &problem,
                    &x,
                    &y,
                    settings,
                    &status,
                    &gs.nodes,
                    &gs.members,
                    load_node,
                    &support_nodes,
                    cx,
                )
                .ok();
                (optimality, load_path)
            }),
            Err(_) => (
                estimated_optimality_color(report.gap, report.eq_residual),
                None,
            ),
        };
    let certified_path = load_path_status.as_ref().and_then(|status| match status {
        LoadPathCertificateStatus::Certified(certificate) => Some(certificate),
        LoadPathCertificateStatus::Unavailable(_) => None,
    });
    let selected_active = certified_path.map_or(active.as_slice(), |certificate| {
        certificate.active_members()
    });
    let num_active = selected_active.len();
    let selected_path = certified_path
        .map(|certificate| certificate.analysis().clone())
        .or(advisory_load_path);
    let (critical_path, critical_path_volume, bottleneck_member) = match selected_path {
        Some(path) => (path.members, path.weight, path.bottleneck_member),
        None => (Vec::new(), f64::NAN, None),
    };
    let load_path_color = load_path_status.as_ref().map_or_else(
        || Color::Estimated {
            estimator: "interval-load-path-hard-refusal-v1".to_string(),
            dispersion: f64::INFINITY,
        },
        load_path_color_from_certificate,
    );

    let solver_converged = report.gap.is_finite()
        && report.eq_residual.is_finite()
        && report.gap >= 0.0
        && report.eq_residual >= 0.0
        && report.gap < gap_tol
        && report.eq_residual < gap_tol;

    let p = critical_path.len();
    let mut out = Vec::with_capacity(12 + 2 * nn + 5 * m + p + 10);
    out.push(m as f64);
    out.push(num_active as f64);
    out.push(fon(report.volume));
    out.push(fon(report.gap));
    out.push(fon(report.eq_residual));
    out.push(report.iters as f64);
    out.push(if solver_converged { 1.0 } else { 0.0 });
    out.push(p as f64);
    out.push(fon(critical_path_volume));
    out.push(bottleneck_member.map_or(-1.0, |i| i as f64));
    out.push(nn as f64);
    out.push(load_node as f64);
    for pnode in &gs.nodes {
        out.push(pnode[0]);
        out.push(pnode[1]);
    }
    let active_set: std::collections::BTreeSet<usize> = selected_active.iter().copied().collect();
    for k in 0..m {
        let (a, b) = gs.members[k];
        out.push(a as f64);
        out.push(b as f64);
        out.push(fon(force(k)));
        out.push(fon(volume(k)));
        out.push(if active_set.contains(&k) { 1.0 } else { 0.0 });
    }
    for &k in &critical_path {
        out.push(k as f64);
    }
    let (path_verified, path_lo, path_hi) = verified_bounds(&load_path_color);
    let (golden_low, golden_high) = certified_path.map_or((f64::NAN, f64::NAN), |certificate| {
        let golden = certificate.replay_golden();
        (
            f64::from(golden as u32),
            f64::from(u32::try_from(golden >> 32).unwrap_or(u32::MAX)),
        )
    });
    out.push(rank_code(load_path_color.rank()));
    out.push(path_verified);
    out.push(path_lo);
    out.push(path_hi);
    out.push(golden_low);
    out.push(golden_high);
    let (verified, optimum_lo, optimum_hi) = verified_bounds(&optimality_color);
    out.push(rank_code(optimality_color.rank()));
    out.push(verified);
    out.push(optimum_lo);
    out.push(optimum_hi);
    out
}

/* ======================================================================= */
/*  6 · SensorForge — fs-oed-e2e (fs-assimilate × fs-voi × fs-toleralloc)    */
/* ======================================================================= */

/// **SensorForge**: greedy value-of-information sensor placement. Each
/// candidate design is a Gaussian belief ([`fs_assimilate`]); at every step the
/// EVPI-driven `recommend` ([`fs_voi`]) places the next sensor on the candidate
/// whose measurement most sharpens the DECISION, fuses it with the exact scalar
/// Kalman update, and STOPS the instant the decision is robust. This calls the
/// checked `fs_oed_e2e::run_campaign` directly and serializes its native EVPI
/// trace, posterior summaries, and allocation. Rust callers that already own
/// an execution scope should use [`sensorforge_with_cx`] so cancellation,
/// budgets, mode, and stream identity propagate without a hidden wrapper.
/// This browser-facing adapter supplies the fixed clock-free deterministic
/// context required by the JavaScript ABI. Uses the fixed `demo_candidates()`
/// (A/B/C/D), whose objective and relative acquisition weights are explicitly
/// dimensionless, with B's prior mean and truth set to `b_prior_mean`. Native
/// physical-unit campaigns use `ObjectiveValue` directly and are not flattened
/// through this fixed demo ABI.
///
/// `threshold` — EVPI stop threshold (clamped `1e-6..=1.0`, default 0.01);
/// `max_sensors` — placement cap (clamped `0..=64`, default 12); `b_prior_mean`
/// — B's prior mean & truth (clamped `0.60..=0.90`, default 0.65).
///
/// Output layout (a flat array the viz slices; `C` = candidates = 4,
/// `S` = sensors placed, `T = S + 1`):
/// - `[0]` — `C`.
/// - `[1]` — `S`.
/// - `[2]` — `prior_total_var`.
/// - `[3]` — `posterior_total_var`.
/// - `[4]` — `variance_reduction`.
/// - `[5]` — `initial_evpi`.
/// - `[6]` — `final_evpi`.
/// - `[7]` — `decision_robust` (0/1 — planner chose to STOP).
/// - `[8]` — `chosen_candidate_idx` (lowest-cost posterior).
/// - `[9]` — `T` (EVPI trace length).
/// - then `T` per-step EVPI values (`[0]` = initial, one per placement after).
/// - then `S` placed candidate indices.
/// - then `C` blocks of 2: `[posterior_mean, posterior_var]`.
/// - then `C` allocation tolerances (candidate order; NaN if unconstrained).
pub fn sensorforge(threshold: f64, max_sensors: usize, b_prior_mean: f64) -> Vec<f64> {
    with_certificate_cx(|cx| sensorforge_with_cx(threshold, max_sensors, b_prior_mean, cx))
}

/// Run the SensorForge browser serialization under a caller-owned execution
/// context.
///
/// Cancellation or budget refusal returns an empty browser payload, matching
/// the crate's fallible-kernel ABI policy, while the native campaign retains
/// its structured error for direct Rust users.
pub fn sensorforge_with_cx(
    threshold: f64,
    max_sensors: usize,
    b_prior_mean: f64,
    cx: &Cx<'_>,
) -> Vec<f64> {
    let threshold = if threshold.is_finite() {
        threshold.clamp(1e-6, 1.0)
    } else {
        0.01
    };
    let max_sensors = max_sensors.min(64);
    let b_prior_mean = if b_prior_mean.is_finite() {
        b_prior_mean.clamp(0.60, 0.90)
    } else {
        0.65
    };

    let Ok(mut cands) = fs_oed_e2e::demo_candidates() else {
        return Vec::new();
    };
    let Some(default_b) = cands.get(1) else {
        return Vec::new();
    };
    let Ok(b) = fs_oed_e2e::Candidate::new(
        default_b.name(),
        fs_oed_e2e::ObjectiveValue::dimensionless(b_prior_mean)
            .expect("finite clamped SensorForge truth"),
        fs_oed_e2e::ObjectiveValue::dimensionless(b_prior_mean)
            .expect("finite clamped SensorForge prior mean"),
        default_b.prior_variance(),
        default_b.sensor_noise_variance(),
        default_b.sensor_cost(),
    ) else {
        return Vec::new();
    };
    cands[1] = b;
    let c = cands.len();
    let Ok(report) = fs_oed_e2e::run_campaign(
        &cands,
        fs_oed_e2e::ObjectiveValue::dimensionless(threshold)
            .expect("finite clamped SensorForge threshold"),
        max_sensors,
        cx,
    ) else {
        return Vec::new();
    };
    let Some(placements): Option<Vec<usize>> = report
        .placements()
        .iter()
        .map(|name| cands.iter().position(|candidate| candidate.name() == name))
        .collect()
    else {
        return Vec::new();
    };
    let chosen_idx = cands
        .iter()
        .position(|candidate| candidate.name() == report.chosen_design())
        .map_or(-1.0, |index| index as f64);
    if report.posteriors().len() != c {
        return Vec::new();
    }
    let allocation: std::collections::BTreeMap<&str, f64> = report
        .allocation()
        .iter()
        .map(|(name, tolerance)| (name.as_str(), *tolerance))
        .collect();

    let s = placements.len();
    let t = report.evpi_trace().len();
    let mut out = Vec::with_capacity(10 + t + s + 2 * c + c);
    out.push(c as f64);
    out.push(s as f64);
    out.push(fon(report.prior_total_variance().value));
    out.push(fon(report.posterior_total_variance().value));
    out.push(fon(report.variance_reduction()));
    out.push(fon(report.initial_evpi().value()));
    out.push(fon(report.final_evpi().value()));
    out.push(if report.decision_robust() { 1.0 } else { 0.0 });
    out.push(chosen_idx);
    out.push(t as f64);
    for e in report.evpi_trace() {
        out.push(fon(e.value()));
    }
    for &i in &placements {
        out.push(i as f64);
    }
    for posterior in report.posteriors() {
        out.push(fon(posterior.mean().value()));
        out.push(fon(posterior.variance().value));
    }
    for cand in &cands {
        out.push(fon(allocation
            .get(cand.name())
            .copied()
            .unwrap_or(f64::NAN)));
    }
    out
}

/* ======================================================================= */
/*  7 · NeuroShapeCert — fs-neuroshape-e2e (fs-rep-neural × fs-viz)          */
/* ======================================================================= */

const COMPONENT_COUNT_UNKNOWN: f64 = -1.0;
const COMPONENT_EVIDENCE_UNKNOWN: f64 = 0.0;
const COMPONENT_EVIDENCE_CERTIFIED_LOWER_BOUND: f64 = 1.0;

/// Wire schema version of the whole NeuroShape payload, in header slot `[22]`.
/// A consumer must refuse an unrecognized value there before reading any other
/// slot.
///
/// Version `1` carried `NEUROSHAPE_COMPONENT_EVIDENCE_SCHEMA_VERSION = 1` in
/// that slot and published slot `[5]` as `safe_radius = |f(0)|/L`, where `f(0)`
/// was an ordinary round-to-nearest forward pass: an ESTIMATED quantity
/// published as a proven no-tunnel step, since the forward pass's own evaluation
/// error was unaccounted for and the quotient could exceed the true `|f(0)|/L`.
/// Version `2` keeps every version-1 field at its position and republishes `[5]`
/// as the downward-rounded radius of `fs_rep_neural::derive_safe_step`, whose
/// authority is the certified sign margin of the degenerate IBP enclosure at the
/// origin. It adds that margin at `[23]`, the derivation's typed status at
/// `[24]`, and moves the component-evidence semantics version to `[25]`, leaving
/// `[26]` reserved. A version-1 consumer that gated on `[22] == 1` therefore
/// refuses this payload instead of reading the new `[5]` under the old meaning.
/// Version `3` keeps every version-2 field at its position and extends the
/// header to 30 slots so the report's typed zero-set localization outcome
/// (`fs_flagship_e2e::campaigns::neuroshape::SurfaceLocalization`, bead frankensim-o33vo) crosses the
/// ABI: stable status code at `[26]` (previously the reserved zero), producing
/// stage code at `[27]`, and `NEUROSHAPE_LOCALIZATION_SCHEMA_VERSION` at `[28]`;
/// `[29]` stays a reserved zero. Version `4` preserves `[0..=28]`, expands the
/// header to 52 slots, and replaces reserved `[29]` with the detailed refusal
/// record: diagnostic/cancellation and phase/axis codes plus fixed `u32` lanes
/// for every `u128`/`u64` context value. This avoids the lossy integer-to-f64
/// cast that would collapse native indices above `2^53`. Legacy slots
/// `[6]`/`[7]`/`[15]` remain derived, non-authoritative views of the outcome.
pub const NEUROSHAPE_SCHEMA_VERSION: u32 = 4;

/// Length of the NeuroShape header preceding the SDF field.
const NEUROSHAPE_HEADER_LEN: usize = 52;

// Detailed localization slots `[29..52)`. Status `[26]` selects the
// interpretation: ordinary refusals use StageDetail; Cancelled uses
// CancellationDetail.
const LOCALIZATION_DETAIL_START: usize = 29;
const LOCALIZATION_DETAIL_LEN: usize = 23;

// Wire codes for `fs_rep_neural::SafeStepStatus` in slot `[24]`. `0` is the
// no-claim code, matching `COMPONENT_EVIDENCE_UNKNOWN`'s convention.
const SAFE_STEP_NO_FINITE_SIGN_MARGIN: f64 = 0.0;
const SAFE_STEP_SIGN_SEPARATED: f64 = 1.0;
const SAFE_STEP_INVALID_ENCLOSURE: f64 = 2.0;
const SAFE_STEP_INVALID_LIPSCHITZ: f64 = 3.0;

/// Wire code for a safe-step derivation status.
fn safe_step_status_code(status: SafeStepStatus) -> f64 {
    match status {
        SafeStepStatus::SignSeparated => SAFE_STEP_SIGN_SEPARATED,
        SafeStepStatus::NoFiniteSignMargin => SAFE_STEP_NO_FINITE_SIGN_MARGIN,
        SafeStepStatus::InvalidEnclosure => SAFE_STEP_INVALID_ENCLOSURE,
        SafeStepStatus::InvalidLipschitz => SAFE_STEP_INVALID_LIPSCHITZ,
    }
}

/// Wire codes for `fs_flagship_e2e::campaigns::neuroshape::SurfaceLocalizationStatus` in slot
/// `[26]`. `0` stays the reserved no-claim code, matching the other status
/// slots; a conforming v4 producer never serializes it.
const LOCALIZATION_STATUS_LOCALIZED: f64 = 1.0;
const LOCALIZATION_STATUS_VALID_EMPTY: f64 = 2.0;
const LOCALIZATION_STATUS_INVALID_INPUT: f64 = 3.0;
const LOCALIZATION_STATUS_UNREPRESENTABLE: f64 = 4.0;
const LOCALIZATION_STATUS_RESOURCE_REFUSED: f64 = 5.0;
const LOCALIZATION_STATUS_CANCELLED: f64 = 6.0;
const LOCALIZATION_STATUS_ALLOCATION_REFUSED: f64 = 7.0;
const LOCALIZATION_STATUS_INTERNAL_FAULT: f64 = 8.0;

/// Wire codes for `fs_flagship_e2e::campaigns::neuroshape::LocalizationStage` in slot `[27]`.
/// `0` means success (no single refusing stage).
const LOCALIZATION_STAGE_NONE: f64 = 0.0;
const LOCALIZATION_STAGE_GRID_CONSTRUCTION: f64 = 1.0;
const LOCALIZATION_STAGE_ISOCONTOUR_EXTRACTION: f64 = 2.0;

/// Wire code for a typed localization outcome status.
fn localization_status_code(localization: &SurfaceLocalization) -> f64 {
    match localization.status() {
        SurfaceLocalizationStatus::Localized => LOCALIZATION_STATUS_LOCALIZED,
        SurfaceLocalizationStatus::ValidEmpty => LOCALIZATION_STATUS_VALID_EMPTY,
        SurfaceLocalizationStatus::InvalidInput => LOCALIZATION_STATUS_INVALID_INPUT,
        SurfaceLocalizationStatus::Unrepresentable => LOCALIZATION_STATUS_UNREPRESENTABLE,
        SurfaceLocalizationStatus::ResourceRefused => LOCALIZATION_STATUS_RESOURCE_REFUSED,
        SurfaceLocalizationStatus::Cancelled => LOCALIZATION_STATUS_CANCELLED,
        SurfaceLocalizationStatus::AllocationRefused => LOCALIZATION_STATUS_ALLOCATION_REFUSED,
        SurfaceLocalizationStatus::InternalFault => LOCALIZATION_STATUS_INTERNAL_FAULT,
    }
}

/// Wire code for the stage that produced a typed localization outcome.
fn localization_stage_code(localization: &SurfaceLocalization) -> f64 {
    match localization.stage() {
        None => LOCALIZATION_STAGE_NONE,
        Some(LocalizationStage::GridConstruction) => LOCALIZATION_STAGE_GRID_CONSTRUCTION,
        Some(LocalizationStage::IsoContourExtraction) => LOCALIZATION_STAGE_ISOCONTOUR_EXTRACTION,
    }
}

/// Write a `u64` as two exact high-to-low `u32` lanes. Every lane is exactly
/// representable in binary64 and survives the JSON numeric boundary.
fn write_u64_lanes(target: &mut [f64], offset: usize, value: u64) {
    let [a, b, c, d, e, f, g, h] = value.to_be_bytes();
    target[offset] = f64::from(u32::from_be_bytes([a, b, c, d]));
    target[offset + 1] = f64::from(u32::from_be_bytes([e, f, g, h]));
}

/// Write a `u128` as four exact high-to-low `u32` lanes.
fn write_u128_lanes(target: &mut [f64], offset: usize, value: u128) {
    let [a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p] = value.to_be_bytes();
    target[offset] = f64::from(u32::from_be_bytes([a, b, c, d]));
    target[offset + 1] = f64::from(u32::from_be_bytes([e, f, g, h]));
    target[offset + 2] = f64::from(u32::from_be_bytes([i, j, k, l]));
    target[offset + 3] = f64::from(u32::from_be_bytes([m, n, o, p]));
}

fn encode_stage_detail(words: &mut [f64], detail: &StageDetail) {
    words[0] = f64::from(detail.diagnostic.code());
    words[1] = f64::from(detail.axis);
    write_u128_lanes(words, 2, detail.first_index);
    write_u128_lanes(words, 6, detail.second_index);
    write_u64_lanes(words, 10, detail.scalar_bits);
    write_u64_lanes(words, 12, detail.second_bits);
    write_u128_lanes(words, 14, detail.required);
    write_u128_lanes(words, 18, detail.limit);
    words[22] = f64::from(detail.aux);
}

fn encode_cancellation_detail(words: &mut [f64], detail: &CancellationDetail) {
    words[0] = f64::from(detail.kind.code());
    words[1] = f64::from(detail.phase_code().code());
    write_u128_lanes(words, 2, u128::from(detail.deadline_ns));
    write_u128_lanes(words, 6, u128::from(detail.observed_ns));
    write_u64_lanes(words, 10, detail.quota_context_a);
    write_u64_lanes(words, 12, detail.quota_context_b);
    write_u128_lanes(words, 14, u128::from(detail.quota_context_c));
}

/// Fixed-width, lossless wire detail. `u32::MAX` in an unused lane is the
/// native undefined sentinel split into its exact lane representation.
fn localization_detail_words(localization: &SurfaceLocalization) -> [f64; LOCALIZATION_DETAIL_LEN] {
    let mut words = [f64::from(u32::MAX); LOCALIZATION_DETAIL_LEN];
    match localization {
        SurfaceLocalization::Localized { .. } | SurfaceLocalization::ValidEmpty => {
            words[0] = 0.0;
            words[1] = 0.0;
        }
        SurfaceLocalization::InvalidInput(detail)
        | SurfaceLocalization::Unrepresentable(detail)
        | SurfaceLocalization::ResourceRefused(detail)
        | SurfaceLocalization::AllocationRefused(detail)
        | SurfaceLocalization::InternalFault(detail) => encode_stage_detail(&mut words, detail),
        SurfaceLocalization::Cancelled(detail) => encode_cancellation_detail(&mut words, detail),
    }
    words
}

/// Build the tunable blob SDF network. `MlpSdf::new` spectral-normalizes every
/// layer to `√18`, so `L = 18`; the output bias `lift` raises the field
/// (default 6.5 reproduces `blob_sdf_net()`).
fn neuro_net(lift: f64) -> MlpSdf {
    let l1 = Layer::new(
        vec![
            vec![3.0, 0.0],
            vec![-3.0, 0.0],
            vec![0.0, 3.0],
            vec![0.0, -3.0],
        ],
        vec![-2.1, -2.1, -2.1, -2.1],
    );
    let l2 = Layer::new(vec![vec![1.0, 1.0, 1.0, 1.0]], vec![lift]);
    MlpSdf::new(vec![l1, l2], (18.0_f64).sqrt())
}

/// **NeuroShapeCert**: certified facts about a neural implicit shape. A small spectral-
/// normalized `tanh`-MLP SDF ([`fs_rep_neural`]) with certified Lipschitz upper
/// bound `L = 18` gives a no-tunnel sphere-trace step: the degenerate IBP
/// enclosure at the origin supplies a CERTIFIED lower bound on `|f(0)|` (an
/// interval sign margin, not the nominal forward pass), and dividing it by `L`
/// with the quotient rounded DOWN cannot overstate the clearance; sound
/// Interval Bound Propagation proves a central box strictly inside (`hi < 0`)
/// and the four boundary strips of a bounding box each strictly outside
/// (`lo > 0`); tiled together (corners overlap) they wall off the interior into
/// a CLOSED frame `{f<0}` provably cannot cross. This certifies that at least
/// one enclosed component exists, not that it is the only component. The
/// positive-definite finite-difference Hessian at the origin is curvature
/// corroboration only: without a zero-gradient certificate it does not prove a
/// critical point or minimum and never upgrades that lower bound into an exact
/// count. The frame is a proof, not a mesh, and is strictly stronger than
/// spot-checking discrete ring boxes.
/// Runs the real `fs_flagship_e2e::campaigns::neuroshape::run_campaign` for the certificate, then
/// renders a 64×64 SDF field for the viz.
///
/// `lift` — output bias (clamped `2.0..=12.0`, default 6.5; past ≈8.23 the
/// interior empties and the certificate flips `Verified → Estimated`); `ring_r`
/// — boundary-frame half-width (clamped `1.0..=4.0`, default 2.5); `inner` —
/// central box half-width (clamped `0.05..=1.0`, default 0.3).
///
/// Output layout, schema version [`NEUROSHAPE_SCHEMA_VERSION`] (length
/// `52 + 4096`; empty on an admission refusal):
/// - `[0]` — `grid_n` (64).
/// - `[1]`,`[2]` — `win_lo`, `win_hi` (the render window `[win_lo, win_hi]²`,
///   `win_lo = -(ring_r+0.5)`).
/// - `[3]` — `L` (certified Lipschitz upper bound, 18).
/// - `[4]` — `origin_value` — the NOMINAL round-to-nearest forward pass at the
///   origin, for display only. It is not the safe step's certificate and
///   `|origin_value|/L` must not be used as one.
/// - `[5]` — `safe_step_radius`: the downward-rounded no-tunnel sphere-trace
///   step, `magnitude_lower_bound / L` from `fs_rep_neural::derive_safe_step`.
///   Exactly `0` whenever `[24] != 1`, i.e. whenever no certified sign margin
///   was established; `NaN` in the (unreachable here, `L = 18`) case of an
///   infinite clearance.
/// - `[6]` — `nearest_surface_radius` (`NaN` if no crossings).
/// - `[7]` — `max_crossing_radius`.
/// - `[8]`,`[9]` — `inside_lo`, `inside_hi` (IBP enclosure over the central
///   box).
/// - `[10]` — `certified_inside` (0/1 — `hi < 0`).
/// - `[11]` — `boundary_certified` (boundary strips proven strictly outside).
/// - `[12]` — `boundary_segments` (total strips forming the closed frame, 4).
/// - `[13]` — `boundary_frame_certified` (0/1 — every boundary strip is
///   certified strictly outside; only typed status `[20]` establishes that the
///   negative central witness is validly enclosed by this frame).
/// - `[14]` — `origin_hessian_positive_definite` (0/1 — finite-difference
///   curvature check only; criticality is not certified).
/// - `[15]` — `surface_crossings`.
/// - `[16]` — `enclosed_component_verified` (0/1).
/// - `[17]` — `exact_component_count` (`-1` = unknown; this tranche never
///   serializes an exact count).
/// - `[18]`,`[19]` — `ring_r`, `inner`.
/// - `[20]` — `component_evidence_status` (`0` = unknown, `1` = certified
///   enclosed-component lower bound).
/// - `[21]` — `component_count_lower_bound` (0 or 1).
/// - `[22]` — `payload_schema_version` ([`NEUROSHAPE_SCHEMA_VERSION`],
///   currently `4`; consumers must refuse unsupported versions before
///   interpreting any other slot).
/// - `[23]` — `safe_step_magnitude_lower_bound`: the CERTIFIED lower bound on
///   `|f(0)|` taken from the inward endpoint of the origin enclosure, `0` when
///   the enclosure does not exclude zero.
/// - `[24]` — `safe_step_status` (`1` = sign-separated, the only code under
///   which `[5]` is a certified step; `0` = no finite sign margin;
///   `2` = malformed enclosure; `3` = invalid Lipschitz bound).
/// - `[25]` — `component_evidence_schema_version`
///   (`NEUROSHAPE_COMPONENT_EVIDENCE_SCHEMA_VERSION`, currently `1`) — the
///   topology-semantics version gating `[16]`, `[17]`, `[20]`, and `[21]`.
/// - `[26]` — `surface_localization_status`: stable
///   `fs_flagship_e2e::campaigns::neuroshape::SurfaceLocalizationStatus` code (`1` localized,
///   `2` valid-empty, `3` invalid input, `4` unrepresentable, `5` resource
///   refused, `6` cancelled, `7` allocation refused, `8` internal fault).
///   This is the authoritative localization record; `[6]`, `[7]`, and `[15]`
///   are derived non-authoritative views of it.
/// - `[27]` — `surface_localization_stage` (`0` success/no single stage,
///   `1` grid construction, `2` isocontour extraction).
/// - `[28]` — `localization_schema_version`
///   (`NEUROSHAPE_LOCALIZATION_SCHEMA_VERSION`, currently `3`) — the version
///   gating `[26..=51]`.
/// - `[29]` — exact diagnostic code (`LocalizationDiagnostic`) for ordinary
///   refusals, cancellation-kind code for `Cancelled`, or `0` on success.
/// - `[30]` — offending axis for ordinary refusals, stable cancellation phase
///   code for `Cancelled`, or `0` on success.
/// - `[31..=34]`, `[35..=38]` — high-to-low exact `u32` lanes of
///   `first_index`/`second_index`; cancellation reuses them for the `u64`
///   deadline/observed clock, zero-extended to `u128`.
/// - `[39..=40]`, `[41..=42]` — exact `u32` lanes of `scalar_bits` and
///   `second_bits`; cancellation reuses them for quota contexts A and B.
/// - `[43..=46]`, `[47..=50]` — exact `u32` lanes of `required` and `limit`;
///   cancellation zero-extends quota context C into the first range.
/// - `[51]` — diagnostic auxiliary code. Every unused lane is `u32::MAX`;
///   integer context never passes through a lossy direct f64 cast.
/// - then `64·64` SDF field row-major (`j` outer / y, `i` inner / x) over the
///   render window.
pub fn neuroshape(lift: f64, ring_r: f64, inner: f64) -> Vec<f64> {
    let lift = lift.clamp(2.0, 12.0);
    let ring_r = ring_r.clamp(1.0, 4.0);
    let inner = inner.clamp(0.05, 1.0);
    let grid_n = 64usize;

    let net = neuro_net(lift);
    // The fallible admission path: a browser call must never trap, and a
    // refusal must not be serialized as a campaign that ran.
    let Ok(report) = fs_flagship_e2e::campaigns::neuroshape::try_run_campaign(&net, ring_r, inner) else {
        return Vec::new();
    };

    let win_lo = -(ring_r + 0.5);
    let win_hi = ring_r + 0.5;
    let Ok(field) = Grid2::from_fn(
        grid_n,
        grid_n,
        [win_lo, win_lo],
        [win_hi, win_hi],
        grid_n * grid_n,
        |p| net.eval(&[p[0], p[1]]),
    ) else {
        return Vec::new();
    };

    neuroshape_payload(&report, &field, grid_n, win_lo, win_hi, ring_r, inner)
}

/// Encode one NeuroShape v4 wire payload from an already-admitted report and
/// its visualization field. Separated from [`neuroshape`] so tests can drive
/// the encoder with synthesized typed localization outcomes.
fn neuroshape_payload(
    report: &NeuroShapeReport,
    field: &Grid2,
    grid_n: usize,
    win_lo: f64,
    win_hi: f64,
    ring_r: f64,
    inner: f64,
) -> Vec<f64> {
    let (component_evidence_status, component_count_lower_bound, enclosed_component_verified) =
        match &report.component_count_evidence {
            ComponentCountEvidence::LowerBound(_) => (
                COMPONENT_EVIDENCE_CERTIFIED_LOWER_BOUND,
                report.component_count_evidence.lower_bound() as f64,
                1.0,
            ),
            _ => (COMPONENT_EVIDENCE_UNKNOWN, 0.0, 0.0),
        };

    let mut out = Vec::with_capacity(NEUROSHAPE_HEADER_LEN + grid_n * grid_n);
    out.push(grid_n as f64);
    out.push(win_lo);
    out.push(win_hi);
    out.push(fon(report.lipschitz));
    out.push(fon(report.origin_value));
    // `derive_safe_step` already fails closed to a zero radius for every status
    // other than `SignSeparated`, so `fon` only folds the infinite-clearance
    // case (`L = 0`, unreachable through this fixed net) to NaN.
    out.push(fon(report.safe_step.radius()));
    out.push(fon(report.nearest_surface_radius));
    out.push(fon(report.max_crossing_radius));
    out.push(fon(report.inside_interval.0));
    out.push(fon(report.inside_interval.1));
    out.push(if report.certified_inside { 1.0 } else { 0.0 });
    out.push(report.boundary_certified as f64);
    out.push(report.boundary_segments as f64);
    out.push(if report.boundary_frame_certified {
        1.0
    } else {
        0.0
    });
    out.push(if report.origin_hessian_positive_definite {
        1.0
    } else {
        0.0
    });
    out.push(report.surface_crossings as f64);
    out.push(enclosed_component_verified);
    out.push(COMPONENT_COUNT_UNKNOWN);
    out.push(ring_r);
    out.push(inner);
    out.extend_from_slice(&[
        component_evidence_status,
        component_count_lower_bound,
        f64::from(NEUROSHAPE_SCHEMA_VERSION),
        fon(report.safe_step.magnitude_lower_bound()),
        safe_step_status_code(report.safe_step.status()),
        f64::from(NEUROSHAPE_COMPONENT_EVIDENCE_SCHEMA_VERSION),
        localization_status_code(&report.surface_localization),
        localization_stage_code(&report.surface_localization),
        f64::from(NEUROSHAPE_LOCALIZATION_SCHEMA_VERSION),
    ]);
    debug_assert_eq!(out.len(), LOCALIZATION_DETAIL_START);
    out.extend_from_slice(&localization_detail_words(&report.surface_localization));
    debug_assert_eq!(out.len(), NEUROSHAPE_HEADER_LEN);
    for j in 0..grid_n {
        for i in 0..grid_n {
            out.push(fon(field.at(i, j)));
        }
    }
    out
}

/* ======================================================================= */
/*  8 · GrammarForge — fs-grammar-e2e (fs-shapeprog × fs-archive × fs-fab)   */
/* ======================================================================= */

/// The deterministic 7³ sample grid over `[-2, 2]³` (private in the campaign
/// crate; reconstructed here).
fn grammar_sample_points() -> Vec<[f64; 3]> {
    let mut pts = Vec::with_capacity(343);
    let n = 7;
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let c = |t: usize| -2.0 + 4.0 * t as f64 / (n - 1) as f64;
                pts.push([c(i), c(j), c(k)]);
            }
        }
    }
    pts
}

/// **GrammarForge**: certified-fabricable geometric-program discovery. A
/// deterministic sweep of CSG programs ([`fs_shapeprog`]) is illuminated by
/// MAP-Elites ([`fs_archive`]) over (total material × dipole separation),
/// keeping the best-matching program in each of 6×4 niches. Each elite is
/// simplified with a fidelity certificate, then INDEPENDENTLY re-measured to
/// confirm the bound holds (certifying the certifier), and scored for
/// minimum-feature-size fabricability ([`fs_fab`]). The `run_campaign` body is
/// transcribed here so the niche grid and a representative best-program SDF can
/// be drawn.
///
/// `match_tol` — SDF-discrepancy match threshold (clamped `0.01..=1.0`,
/// default 0.2); `simplify_radius_threshold` — strict local dropped-offset
/// radius threshold (clamped `0.0..=0.2`, default 0.03; the live knob — at 0.03
/// the admitted offsets drop 108→99). It is not the returned global error
/// envelope: an admitted radius `0.02` has certificate `0.04`. NaN is preserved
/// as a fail-closed typed simplifier refusal.
///
/// Output layout (length `32 + 24 + 4096`):
/// - `[0]`,`[1]` — `r_bins` (6), `d_bins` (4).
/// - `[2]` — `num_elites`.
/// - `[3]` — `capacity` (24).
/// - `[4]` — `coverage`.
/// - `[5]` — `qd_score`.
/// - `[6]` — `best_discrepancy`.
/// - `[7..11]` — `best_params` `[r1, r2, d, o]`.
/// - `[11]` — `size_before` (total elite program size).
/// - `[12]` — `size_after`.
/// - `[13]` — `simplified_count`.
/// - `[14]` — `max_certified_error`.
/// - `[15]` — complete-all-elites `simplification_sound` (0/1).
/// - `[16]` — `fab_satisfied`.
/// - `[17]` — `headline_verified` (0/1).
/// - `[18]` — `repr_grid_n` (64).
/// - `[19]`,`[20]` — `repr_lo` (-2), `repr_hi` (2).
/// - `[21]` — clamped local simplification radius threshold.
/// - `[22]` — maximum admitted outward finite-sample simplification check.
/// - `[23]` — aggregate [`fs_flagship_e2e::campaigns::grammar::SimplificationCheckStatus::wire_code`].
/// - `[24]` — observed simplification-assessment count (must equal `[2]`).
/// - `[25]` — transactional simplifier-refusal count.
/// - `[26]` — non-finite certificate count.
/// - `[27]` — invalid finite-negative certificate count.
/// - `[28]` — discrepancy-evidence refusal count.
/// - `[29]` — admitted structural-empty agreement count.
/// - `[30]` — conservative certificate-check-exceedance count.
/// - `[31]` — mixed-threshold mismatch count.
/// - then `6·4` niche fitness grid row-major (r-bin outer, d-bin inner;
///   `-1` = empty niche).
/// - then `64·64` SDF slice (`z = 0`) of the best program over `[-2,2]²`,
///   row-major (`j` outer / y, `i` inner / x).
pub fn grammarforge(match_tol: f64, simplify_radius_threshold: f64) -> Vec<f64> {
    let match_tol = match_tol.clamp(0.01, 1.0);
    let simplify_radius_threshold = simplify_radius_threshold.clamp(0.0, 0.2);

    // The headline and every certificate/status field come from the native
    // campaign. The browser keeps its grid only as visualization data; it
    // must not independently recompute the campaign decision that users see.
    let report = fs_flagship_e2e::campaigns::grammar::run_campaign(match_tol, simplify_radius_threshold);
    let simplification = &report.simplification;

    let target = fs_flagship_e2e::campaigns::grammar::target();
    let samples = grammar_sample_points();

    let r_vals = [0.7, 0.9, 1.0, 1.1];
    let d_vals = [0.6, 0.8, 1.0];
    let o_vals = [0.0, 0.02, 0.05];

    let mut archive = MapElites::new(vec![1.3, 0.5], vec![2.3, 1.1], vec![6, 4]);
    for &r1 in &r_vals {
        for &r2 in &r_vals {
            for &d in &d_vals {
                for &o in &o_vals {
                    let prog = fs_flagship_e2e::campaigns::grammar::build_program(r1, r2, d, o);
                    let disc = max_sdf_discrepancy(&prog, &target, &samples);
                    let fitness = 1.0 / (1.0 + disc);
                    if fitness.is_finite() && fitness >= 0.0 {
                        archive.add(vec![r1, r2, d, o], vec![r1 + r2, d], fitness);
                    }
                }
            }
        }
    }

    // Niche grid (6 r-bins × 4 d-bins), row-major r-bin outer.
    let mut grid = vec![-1.0f64; 24];
    for e in archive.elites() {
        let cell = archive.cell_of(&e.descriptor);
        let (rb, db) = (cell[0], cell[1]);
        grid[rb * 4 + db] = e.fitness;
    }

    // Representative shape: best program z=0 slice, 64×64 over [-2,2]².
    let repr_n = 64usize;
    let repr = fs_flagship_e2e::campaigns::grammar::build_program(
        report.best_params[0],
        report.best_params[1],
        report.best_params[2],
        report.best_params[3],
    );

    let mut out = Vec::with_capacity(32 + 24 + repr_n * repr_n);
    out.push(6.0);
    out.push(4.0);
    out.push(report.num_elites as f64);
    out.push(archive.capacity() as f64);
    out.push(fon(report.coverage));
    out.push(fon(report.qd_score));
    out.push(fon(report.best_discrepancy));
    out.extend_from_slice(&report.best_params);
    out.push(report.size_before as f64);
    out.push(report.size_after as f64);
    out.push(report.simplified_count as f64);
    out.push(fon(simplification.max_certified_error()));
    out.push(if report.simplification_sound {
        1.0
    } else {
        0.0
    });
    out.push(report.fab_satisfied as f64);
    out.push(if matches!(report.headline_color, Color::Verified { .. }) {
        1.0
    } else {
        0.0
    });
    out.push(repr_n as f64);
    out.push(-2.0);
    out.push(2.0);
    out.push(fon(simplification.radius_threshold()));
    out.push(fon(simplification.max_sampled_discrepancy()));
    out.push(f64::from(simplification.status().wire_code()));
    out.push(simplification.assessments() as f64);
    out.push(simplification.simplifier_refusals() as f64);
    out.push(simplification.non_finite_certificates() as f64);
    out.push(simplification.negative_certificates() as f64);
    out.push(simplification.discrepancy_evidence_refusals() as f64);
    out.push(simplification.structural_empty_agreements() as f64);
    out.push(simplification.certificate_check_exceedances() as f64);
    out.push(simplification.threshold_mismatches() as f64);
    out.extend_from_slice(&grid);
    for j in 0..repr_n {
        let y = -2.0 + 4.0 * j as f64 / (repr_n as f64 - 1.0);
        for i in 0..repr_n {
            let x = -2.0 + 4.0 * i as f64 / (repr_n as f64 - 1.0);
            out.push(fon(repr.sdf([x, y, 0.0])));
        }
    }
    out
}

/* ======================================================================= */
/*  9 · AnytimeBO — fs-adaptbo-e2e (fs-bo × fs-eproc)                        */
/* ======================================================================= */

fn bo_argmin(xs: &[Vec<f64>], ys: &[f64]) -> (f64, f64) {
    let mut bi = 0usize;
    for i in 1..ys.len() {
        if ys[i] < ys[bi] {
            bi = i;
        }
    }
    (xs[bi][0], ys[bi])
}

/// **AnytimeBO**: Bayesian optimization that provably knows when to stop. A
/// Matérn-5⁄2 GP with closed-form Expected Improvement ([`fs_bo`]) drives a
/// deterministic minimization of a tilted double well on `[0,4]`; a betting
/// e-process ([`fs_eproc`]) watches a per-iteration STALL indicator and stops
/// the search the instant its log-e-value crosses the Ville threshold
/// `−ln α` — an anytime-valid decision (no alpha-spending). The loop is
/// transcribed here to capture the per-iteration `[x, y, incumbent, log_e]`
/// trajectory.
///
/// `max_iters` — iteration cap (clamped `1..=40`, default 30); `delta` —
/// improvement threshold for "not stalled" (clamped `1e-6..=1.0`, default
/// 0.02); `alpha` — anytime level (clamped `1e-3..=0.5`, default 0.05).
///
/// Output layout (a flat array the viz slices; `I` = iterations run,
/// `G` = grid = 81):
/// - `[0]` — `iters_run` (`I`).
/// - `[1]` — `ville_threshold` (`−ln α`).
/// - `[2]` — `stopped_early` (0/1).
/// - `[3]` — `best_x`.
/// - `[4]` — `best_value`.
/// - `[5]` — `evaluations` (`3 + I`).
/// - `[6]`,`[7]` — `ci_center`, `ci_radius` (anytime confidence sequence on
///   the best-value trace).
/// - `[8]` — `n_init` (3); then 3 `[x_init, y_init]` pairs.
/// - then `I`; then `I` blocks of 4: `[x, y, incumbent, log_e]`.
/// - then `G` (81); then `G` blocks of 2: `[x, objective(x)]`.
pub fn anytimebo(max_iters: usize, delta: f64, alpha: f64) -> Vec<f64> {
    let max_iters = max_iters.clamp(1, 40);
    let delta = delta.clamp(1e-6, 1.0);
    let alpha = alpha.clamp(1e-3, 0.5);

    let grid: Vec<f64> = (0..=80).map(|i| 4.0 * f64::from(i) / 80.0).collect();
    let mut xs: Vec<Vec<f64>> = vec![vec![0.4], vec![2.6], vec![3.6]];
    let mut ys: Vec<f64> = xs.iter().map(|x| fs_flagship_e2e::campaigns::adaptbo::objective(x[0])).collect();

    let kernel = Kernel {
        family: Matern::FiveHalves,
        signal: 1.0,
        lengthscales: vec![0.5],
    };
    let mut eproc = BettingEProcess::new(0.3);
    let mut cs = GaussianMixtureCs::new(1.0, 4.0, alpha);
    let (_, mut best_value) = bo_argmin(&xs, &ys);
    cs.observe(best_value);

    let mut iter_rows: Vec<[f64; 4]> = Vec::new();
    let mut stopped_early = false;
    for _ in 0..max_iters {
        let Some(gp) = Gp::try_fit(&xs, &ys, kernel.clone(), 1e-6) else {
            break;
        };
        let f_best = ys.iter().copied().fold(f64::INFINITY, f64::min);
        let mut best_ei = f64::NEG_INFINITY;
        let mut x_next = grid[0];
        for &g in &grid {
            let ei = expected_improvement(&gp, &[g], f_best, 0.01);
            if ei > best_ei {
                best_ei = ei;
                x_next = g;
            }
        }
        let y_next = fs_flagship_e2e::campaigns::adaptbo::objective(x_next);
        xs.push(vec![x_next]);
        ys.push(y_next);

        let new_best = best_value.min(y_next);
        let improvement = best_value - new_best;
        best_value = new_best;
        cs.observe(new_best);
        let stall = if improvement < delta { 1.0 } else { 0.0 };
        eproc.observe(stall);
        iter_rows.push([x_next, y_next, new_best, eproc.log_e_value()]);
        if eproc.rejects_at(alpha) {
            stopped_early = true;
            break;
        }
    }

    let (best_x, best_val) = bo_argmin(&xs, &ys);
    let (ci_center, ci_radius) = cs.interval().unwrap_or((best_val, f64::INFINITY));
    let ville = -alpha.ln();
    let i = iter_rows.len();
    let g = grid.len();

    let mut out = Vec::with_capacity(8 + 1 + 6 + 1 + 4 * i + 1 + 2 * g);
    out.push(i as f64);
    out.push(fon(ville));
    out.push(if stopped_early { 1.0 } else { 0.0 });
    out.push(fon(best_x));
    out.push(fon(best_val));
    out.push(ys.len() as f64);
    out.push(fon(ci_center));
    out.push(fon(ci_radius));
    out.push(3.0);
    out.push(0.4);
    out.push(fon(fs_flagship_e2e::campaigns::adaptbo::objective(0.4)));
    out.push(2.6);
    out.push(fon(fs_flagship_e2e::campaigns::adaptbo::objective(2.6)));
    out.push(3.6);
    out.push(fon(fs_flagship_e2e::campaigns::adaptbo::objective(3.6)));
    out.push(i as f64);
    for r in &iter_rows {
        out.push(fon(r[0]));
        out.push(fon(r[1]));
        out.push(fon(r[2]));
        out.push(fon(r[3]));
    }
    out.push(g as f64);
    for &x in &grid {
        out.push(x);
        out.push(fon(fs_flagship_e2e::campaigns::adaptbo::objective(x)));
    }
    out
}

/* ======================================================================= */
/*  10 · FlowCert — fs-flowcert-e2e (fs-lbm × fs-archive)                    */
/* ======================================================================= */

/// Wire-schema version of the [`flowcert`] payload. Version-aware consumers
/// must refuse an unrecognized value in slot `[8]` before interpreting any
/// other slot.
///
/// Version `1` (unversioned, historical) was a browser-local transcription that
/// ran a FIXED step budget (`lbm.run(steps)`) with no convergence test: its
/// `accurate` bit was `profile_error <= tol` on whatever transient the budget
/// happened to produce, and its `map_color_rank` was recomputed in the browser
/// rather than read from the campaign. Version `2` runs the native
/// [`fs_flagship_e2e::campaigns::flowcert::run_campaign`], so `accurate` is gated on `converged`,
/// appends `converged`/`steps_run` to every point block (the payload can now
/// express an unresolved point), and adds this version plus an `all_converged`
/// bit to the header.
pub const FLOWCERT_SCHEMA_VERSION: u32 = 2;

/// The captured velocity profiles for one spotlight operating point, plus the
/// convergence state of the march that produced them.
struct FlowProfiles {
    /// Numeric LBM profile at the end of the chunked steady-state march.
    numeric: Vec<f64>,
    /// Analytic Poiseuille profile at the same lattice parameters.
    analytic: Vec<f64>,
    /// Did the march reach steady state within `max_steps`? NOT serialized —
    /// the published `converged` bit is the campaign's. This exists so
    /// `flowcert_spotlight_march_matches_native` can pin the transcription.
    #[cfg_attr(not(test), allow(dead_code))]
    converged: bool,
    /// Steps actually marched; same role as `converged`.
    #[cfg_attr(not(test), allow(dead_code))]
    steps_run: usize,
}

/// Re-march ONE operating point with the same chunked steady-state loop as
/// `fs_flagship_e2e::campaigns::flowcert::certify_point`, capturing the numeric & analytic velocity
/// profiles the native `OperatingPoint` does not carry.
///
/// The loop is a literal transcription of `certify_point`'s march — chunks of
/// `2000` steps, stopping once the per-chunk relative change falls below `1e-4`,
/// capped at `max_steps` — so `converged` / `steps_run` reproduce the published
/// point's. `flowcert_spotlight_march_matches_native` pins that correspondence;
/// nothing here mints a claim, the campaign's own `OperatingPoint` does.
fn flow_profiles(reynolds: f64, ny: usize, u_lattice: f64, max_steps: usize) -> FlowProfiles {
    let plan = plan_scaling(reynolds, ny as f64, u_lattice);
    let nu = plan.viscosity;
    let tau = plan.tau;
    let gx = 8.0 * nu * u_lattice / (ny as f64).powi(2);

    let mut lbm = Lbm::channel(4, ny, tau, gx);
    let chunk = 2000usize;
    let mut profile = lbm.x_velocity_profile();
    let mut steps_run = 0usize;
    let mut converged = false;
    while steps_run < max_steps {
        lbm.run(chunk);
        steps_run += chunk;
        let next = lbm.x_velocity_profile();
        let (mut delta, mut scale) = (0.0_f64, 1e-12_f64);
        for (a, b) in next.iter().zip(&profile) {
            delta = delta.max((a - b).abs());
            scale = scale.max(a.abs());
        }
        profile = next;
        if delta / scale < 1e-4 {
            converged = true;
            break;
        }
    }

    let mut analytic = Vec::with_capacity(profile.len());
    for y in 0..profile.len() {
        analytic.push(poiseuille_analytic(gx, nu, ny, y));
    }

    FlowProfiles {
        numeric: profile,
        analytic,
        converged,
        steps_run,
    }
}

/// **FlowCert**: a certified credibility map for a lattice-Boltzmann channel
/// flow. The campaign itself is [`fs_flagship_e2e::campaigns::flowcert::run_campaign`]: each
/// (Reynolds × resolution) operating point is marched to STEADY STATE in chunks
/// ([`fs_lbm`]), capped at `steps`, and compared to the ANALYTIC Poiseuille
/// solution (a manufactured-solution accuracy certificate); the scaling planner
/// flags the regime `Verified` only when comfortably stable, and MAP-Elites
/// ([`fs_archive`]) illuminates the atlas. Every headline field below — the
/// atlas statistics, `all_accurate`, and `map_color_rank` — is that report's,
/// not a browser-local recomputation. The two spotlight profiles (numeric vs
/// analytic) are re-marched here with the same chunked loop because the native
/// `OperatingPoint` does not carry the velocity profile. Fixed sweep
/// `Re ∈ {20, 60, 120}`, `ny ∈ {16, 24, 32}` (9 points): low-Re points sit in
/// the comfortable-`τ` regime, high-Re points are regime-flagged.
///
/// ACCURACY IS GATED ON CONVERGENCE: a point's `accurate` bit is
/// `converged && profile_error <= tol`. A point whose march exhausts the step
/// cap without reaching steady state is published as `converged = 0`,
/// `accurate = 0` — unresolved, not accurate and not a clean miss — and any such
/// point drops the whole map's color out of `Verified`. This sweep's diffusive
/// transients are long relative to the admitted cap, so at the default
/// `steps = 12000` only the coarsest low-Re points (`Re = 20`, `ny = 16` and
/// `24`) actually reach steady state; the rest are honestly unresolved rather
/// than silently accurate.
///
/// `steps` — the step CAP for the steady-state march (clamped `500..=12000`,
/// default 12000; the march advances in 2000-step chunks, so the smallest
/// admitted cap still runs one chunk); `tol` — relative-error accuracy
/// tolerance (clamped `1e-3..=0.5`, default 0.03).
///
/// Output layout, schema version [`FLOWCERT_SCHEMA_VERSION`] (a flat array the
/// viz slices; `P` = 9, `S` = 2 spotlights):
/// - `[0]` — `P`.
/// - `[1]` — `coverage`.
/// - `[2]` — `qd_score`.
/// - `[3]` — `num_niches`.
/// - `[4]` — `best_error`.
/// - `[5]` — `stable_fraction`.
/// - `[6]` — `all_accurate` (0/1).
/// - `[7]` — `map_color_rank` (2/1/0), the rank of the campaign's own
///   `credibility_color`.
/// - `[8]` — `schema_version` (currently `2`); consumers must refuse an
///   unrecognized value before reading any other slot.
/// - `[9]` — `all_converged` (0/1) — 0 means at least one point exhausted the
///   step cap and the map is unresolved there.
/// - then `P` blocks of 10: `[Re, ny, max_error, accurate, regime_stable,
///   fully_credible, tau, viscosity, converged, steps_run]`
///   (`accurate = converged && max_error <= tol`;
///   `fully_credible = accurate && regime_stable`). Slots `[0..=7]` of each
///   block keep their version-1 positions; `converged`/`steps_run` are appended.
/// - then `S` (2); then each spotlight: `[Re, ny, then ny pairs of
///   (u_numeric, u_analytic)]` — spotlight 0 = (Re 20, ny 32) credible,
///   spotlight 1 = (Re 120, ny 32) flagged. A spotlight's own convergence state
///   is the `converged` slot of its point block.
pub fn flowcert(steps: usize, tol: f64) -> Vec<f64> {
    let max_steps = steps.clamp(500, 12_000);
    let tol = tol.clamp(1e-3, 0.5);
    let u_lat = 0.05;

    let reynolds = [20.0f64, 60.0, 120.0];
    let resolutions = [16usize, 24, 32];

    // The campaign, not a transcription of it: `accurate` is gated on
    // `converged` and `credibility_color` is minted inside fs-flowcert-e2e.
    let report = fs_flagship_e2e::campaigns::flowcert::run_campaign(&reynolds, &resolutions, max_steps, tol);
    let points = &report.points;
    let n = points.len();
    let all_converged = points.iter().all(|p| p.converged);

    // Spotlights: (Re 20, ny 32) credible and (Re 120, ny 32) flagged. Only the
    // velocity profiles are recomputed; every published claim stays the
    // campaign's.
    let mut spots: Vec<(usize, FlowProfiles)> = Vec::with_capacity(2);
    for (re, ny) in [(20.0f64, 32usize), (120.0f64, 32usize)] {
        if let Some(i) = points
            .iter()
            .position(|p| (p.reynolds - re).abs() < 1e-9 && p.ny == ny)
        {
            spots.push((i, flow_profiles(re, ny, u_lat, max_steps)));
        }
    }

    let spot_len: usize = spots.iter().map(|(i, _)| 2 + 2 * points[*i].ny).sum();
    let mut out = Vec::with_capacity(10 + 10 * n + 1 + spot_len);
    out.push(n as f64);
    out.push(fon(report.coverage));
    out.push(fon(report.qd_score));
    out.push(report.num_niches as f64);
    out.push(fon(report.best_error));
    out.push(fon(report.stable_fraction));
    out.push(if report.all_accurate { 1.0 } else { 0.0 });
    out.push(rank_code(report.credibility_color.rank()));
    out.push(f64::from(FLOWCERT_SCHEMA_VERSION));
    out.push(if all_converged { 1.0 } else { 0.0 });
    for p in points {
        let fully = p.accurate && p.regime_stable;
        out.push(p.reynolds);
        out.push(p.ny as f64);
        out.push(fon(p.profile_error));
        out.push(if p.accurate { 1.0 } else { 0.0 });
        out.push(if p.regime_stable { 1.0 } else { 0.0 });
        out.push(if fully { 1.0 } else { 0.0 });
        out.push(fon(p.tau));
        out.push(fon(p.viscosity));
        out.push(if p.converged { 1.0 } else { 0.0 });
        out.push(p.steps_run as f64);
    }
    out.push(spots.len() as f64);
    for (i, prof) in &spots {
        let p = &points[*i];
        out.push(p.reynolds);
        out.push(p.ny as f64);
        for y in 0..p.ny {
            out.push(fon(prof.numeric.get(y).copied().unwrap_or(f64::NAN)));
            out.push(fon(prof.analytic.get(y).copied().unwrap_or(f64::NAN)));
        }
    }
    out
}

/* ======================================================================= */
/*  Regression tests — the certified headline numbers must reproduce.       */
/* ======================================================================= */

#[cfg(test)]
mod tests {
    use super::*;
    use fs_flagship_e2e::campaigns::grammar::SimplificationCheckStatus;
    use fs_flagship_e2e::campaigns::neuroshape::{
        CancellationKind, LocalizationCancellationPhase, LocalizationDiagnostic,
    };

    fn is_u32_lane(value: f64) -> bool {
        value.is_finite() && value >= 0.0 && value <= f64::from(u32::MAX) && value.fract() == 0.0
    }

    /// A decoder-shaped reader: refuse an unrecognized payload version before
    /// reading any slot, exactly as a browser consumer must.
    fn require_supported_neuroshape_schema(encoded: &[f64]) -> Result<(), &'static str> {
        if encoded.len() < NEUROSHAPE_HEADER_LEN {
            return Err("NeuroShape payload is shorter than its 52-value header");
        }
        let version = encoded[22];
        if version.to_bits() != f64::from(NEUROSHAPE_SCHEMA_VERSION).to_bits() {
            return Err("unsupported NeuroShape payload schema");
        }
        if encoded[25].to_bits()
            != f64::from(NEUROSHAPE_COMPONENT_EVIDENCE_SCHEMA_VERSION).to_bits()
        {
            return Err("unsupported NeuroShape component-evidence schema");
        }
        if encoded[28].to_bits() != f64::from(NEUROSHAPE_LOCALIZATION_SCHEMA_VERSION).to_bits() {
            return Err("unsupported NeuroShape localization schema");
        }
        let status = encoded[26];
        if !(LOCALIZATION_STATUS_LOCALIZED..=LOCALIZATION_STATUS_INTERNAL_FAULT).contains(&status)
            || status.fract() != 0.0
        {
            return Err("unknown NeuroShape surface-localization status code");
        }
        let stage = encoded[27];
        if !(LOCALIZATION_STAGE_NONE..=LOCALIZATION_STAGE_ISOCONTOUR_EXTRACTION).contains(&stage)
            || stage.fract() != 0.0
        {
            return Err("unknown NeuroShape surface-localization stage code");
        }
        if encoded[LOCALIZATION_DETAIL_START..NEUROSHAPE_HEADER_LEN]
            .iter()
            .any(|value| !is_u32_lane(*value))
        {
            return Err("NeuroShape localization detail contains a malformed u32 lane");
        }
        let detail_code = encoded[LOCALIZATION_DETAIL_START];
        let axis_or_phase = encoded[LOCALIZATION_DETAIL_START + 1];
        if status == LOCALIZATION_STATUS_LOCALIZED || status == LOCALIZATION_STATUS_VALID_EMPTY {
            if stage != LOCALIZATION_STAGE_NONE || detail_code != 0.0 || axis_or_phase != 0.0 {
                return Err("successful NeuroShape localization carries refusal detail");
            }
        } else if status == LOCALIZATION_STATUS_CANCELLED {
            if stage != LOCALIZATION_STAGE_ISOCONTOUR_EXTRACTION
                || !(f64::from(CancellationKind::CancelledAtCheckpoint.code())
                    ..=f64::from(CancellationKind::CostQuotaExhausted.code()))
                    .contains(&detail_code)
                || !(0.0..=f64::from(LocalizationCancellationPhase::Unknown.code()))
                    .contains(&axis_or_phase)
            {
                return Err("NeuroShape cancellation detail has an unknown code");
            }
        } else if stage == LOCALIZATION_STAGE_NONE
            || !(f64::from(LocalizationDiagnostic::GridInvalidDimensions.code())
                ..=f64::from(LocalizationDiagnostic::IsoNonFiniteGeometry.code()))
                .contains(&detail_code)
        {
            return Err("NeuroShape stage detail has an unknown code");
        }
        Ok(())
    }

    #[test]
    fn proofrobust_defaults() {
        let v = proofrobust(0.9, 2.0, 41);
        assert_eq!(v[0], 3.0, "F");
        assert_eq!(v[1], 3.0, "certified_count");
        assert_eq!(v[2], 1.0, "reorders");
        // headline rank Estimated (CVaR), winners differ.
        assert_eq!(v[3], 0.0, "headline_rank");
        assert_ne!(v[4], v[5], "nominal_winner_idx != robust_winner_idx");
        assert_eq!(v[4], 0.0, "nominal winner = champion (idx 0)");
        assert_eq!(v[5], 1.0, "robust winner = flat (idx 1)");
    }

    #[test]
    fn metamatcert_defaults() {
        let v = metamatcert(10, 6, 0.40);
        let p = v[0] as usize;
        assert_eq!(p, 6);
        assert_eq!(v[2], 1.0, "all_stable");
        assert_eq!(v[3], 1.0, "all_admissible");
        // c11 first (r=0) ~3.5, last (r=0.40) ~0.8; decreasing.
        let first_c11 = v[7 + 2];
        let last_c11 = v[7 + 6 * (p - 1) + 2];
        assert!(first_c11 > 3.0 && first_c11 < 4.0, "first c11 {first_c11}");
        assert!(last_c11 > 0.5 && last_c11 < 1.2, "last c11 {last_c11}");
        assert!(first_c11 > last_c11, "c11 decreasing");
    }

    #[test]
    fn fluttercert_defaults() {
        let v = fluttercert(0.55, 2.45, 20);
        // boundaries agree, near mu=2.
        assert_eq!(v[3], 1.0, "boundaries_agree");
        assert!((v[1] - v[2]).abs() < 1e-9, "lyapunov ~ spectral");
        assert!(v[1] > 1.7 && v[1] < 2.05, "lyapunov_boundary {}", v[1]);
    }

    /// Regression for bead `frankensim-extreal-program-f85xj.2.34` at the WASM
    /// boundary. Slot `[8]` is the flag of a color that now names ONE quantity —
    /// the largest eigenvalue real part at `witness_mu` — and whose endpoints
    /// come from an outward-rounded interval evaluation, not from the
    /// round-to-nearest `spectral_abscissa`. The bead's reaching input is
    /// `fluttercert(1.2, 1.9, 8)`, whose witness has `μ > 1` (the default sweep
    /// is the graceful fixture).
    #[test]
    fn fluttercert_witness_flag_tracks_the_named_outward_rounded_decay_rate() {
        let v = fluttercert(1.2, 1.9, 8);
        let native = fs_flagship_e2e::campaigns::flutter::run_campaign(1.2, 1.9, 8);
        let mu = native.witness_mu.expect("the bead's repro has a witness");
        assert_eq!(v[7].to_bits(), mu.to_bits(), "witness_mu");
        assert!(mu > 1.0, "the reaching input must be on the real branch");

        let Some(Color::Verified { lo, hi }) = native.witness_decay_rate_color else {
            panic!("expected a Verified decay-rate enclosure");
        };
        assert_eq!(v[8], 1.0, "witness_decay_rate_verified");
        let enclosure = fs_flagship_e2e::campaigns::flutter::spectral_abscissa_interval(mu);
        assert_eq!(lo.to_bits(), enclosure.lo().to_bits());
        assert_eq!(hi.to_bits(), enclosure.hi().to_bits());
        // The endpoints are outward of the nearest-rounded diagnostic, and the
        // second eigenvalue is deliberately outside the named claim.
        let nearest = fs_flagship_e2e::campaigns::flutter::spectral_abscissa(mu);
        assert!(lo < nearest && nearest < hi, "[{lo}, {hi}] vs {nearest}");
        assert!(
            -1.0 - (mu - 1.0).sqrt() < lo,
            "second eigenvalue inside claim"
        );
    }

    #[test]
    fn schedule_defaults() {
        let v = schedule_campaign(12.0, 0.65, 1e-6);
        assert_eq!(v[0], 13.0, "makespan");
        assert!(v[1] <= v[0], "lower bound {} > {}", v[1], v[0]);
        assert!(v[0] <= v[2], "{} > upper bound {}", v[0], v[2]);
        assert_eq!(v[8], 0.0, "should_stop = false");
        assert_eq!(v[9], 0.0, "leading design A (idx 0)");
        assert_eq!(v[10], 0.0, "rec = Act");
        // critical path [3, 4]; bottleneck study idx 3 (windtunnel-A).
        assert_eq!(v[4], 2.0, "path len 2");
        assert_eq!(v[5], 3.0, "bottleneck idx 3");
    }

    #[test]
    fn trusspath_defaults() {
        let v = trusspath(4, 3, 1e-4);
        let m = v[0] as usize;
        assert_eq!(m, 43, "members");
        assert_eq!(v[1], 6.0, "active");
        assert!(v[3] < 1e-3, "gap {}", v[3]);
        assert_eq!(v[6], 1.0, "solver_converged");
        assert!(v[7] >= 2.0, "connected path length {}", v[7]);
        assert!(v[8].is_finite() && v[8] > 0.0, "path weight {}", v[8]);
        let path_claim = &v[v.len() - 10..v.len() - 4];
        let claim = &v[v.len() - 4..];
        assert_eq!(claim[0], 2.0, "optimality rank must be Verified");
        assert_eq!(claim[1], 1.0, "verified interval flag");
        assert!(claim[2].is_finite() && claim[3].is_finite());
        assert!(claim[2] > 0.0 && claim[2] <= claim[3]);

        let native = with_certificate_cx(|cx| {
            fs_flagship_e2e::campaigns::truss::run_campaign(4, 3, 4.0, 2.0, 1e-4, cx).expect("native TrussPath campaign")
        });
        let native_claim = verified_bounds(&native.optimality_color);
        assert_eq!(claim[0], rank_code(native.optimality_color.rank()));
        assert_eq!(claim[1], native_claim.0);
        assert_eq!(claim[2].to_bits(), native_claim.1.to_bits());
        assert_eq!(claim[3].to_bits(), native_claim.2.to_bits());
        let native_path_claim = verified_bounds(&native.load_path_color);
        assert_eq!(path_claim[0], rank_code(native.load_path_color.rank()));
        assert_eq!(path_claim[1], native_path_claim.0);
        assert_eq!(path_claim[2].to_bits(), native_path_claim.1.to_bits());
        assert_eq!(path_claim[3].to_bits(), native_path_claim.2.to_bits());
        match &native.load_path_status {
            LoadPathCertificateStatus::Certified(native_path) => {
                assert!(path_claim[4].is_finite() && path_claim[5].is_finite());
                let serialized_golden = (path_claim[4] as u64) | ((path_claim[5] as u64) << 32);
                assert_eq!(serialized_golden, native_path.replay_golden());
            }
            LoadPathCertificateStatus::Unavailable(_) => {
                assert_eq!(path_claim[1], 0.0);
                assert!(path_claim[2..].iter().all(|value| value.is_nan()));
            }
        }
    }

    #[test]
    fn trusspath_non_finite_tolerance_uses_the_bounded_default() {
        let default = trusspath(4, 3, 1e-4);
        let non_finite = trusspath(4, 3, f64::NAN);
        assert_eq!(non_finite.len(), default.len());
        assert!(
            non_finite
                .iter()
                .zip(default.iter())
                .all(|(left, right)| left.to_bits() == right.to_bits())
        );
    }

    #[test]
    fn sensorforge_defaults() {
        let v = sensorforge(0.01, 12, 0.65);
        let native_cands = fs_oed_e2e::demo_candidates().expect("demo candidates");
        let native = with_certificate_cx(|cx| {
            fs_oed_e2e::run_campaign(
                &native_cands,
                fs_oed_e2e::ObjectiveValue::dimensionless(0.01).expect("threshold"),
                12,
                cx,
            )
            .expect("native SensorForge campaign")
        });
        let s = v[1] as usize;
        assert_eq!(s, native.placements().len(), "placements count");
        assert_eq!(v[7], 1.0, "decision_robust");
        assert_eq!(v[8], 0.0, "chosen A (idx 0)");
        let initial = v[5];
        let final_evpi = v[6];
        // Under the full 4-alternative opportunity-loss algebra (bead sj31i.5),
        // initial EVPI strictly exceeds the retired top-two lower bound (~0.163)
        // and matches the native campaign bit-for-bit.
        assert_eq!(initial.to_bits(), native.initial_evpi().value().to_bits());
        assert_eq!(final_evpi.to_bits(), native.final_evpi().value().to_bits());
        assert!(
            initial > 0.163 && initial < 0.25,
            "full opportunity-loss initial_evpi {initial}"
        );
        assert!(
            final_evpi <= 0.01 + 1e-9 && final_evpi < initial,
            "final_evpi {final_evpi} did not drop below threshold from {initial}"
        );
        // trace[0] = initial, trace[last] = final, and matches native trace bit-for-bit.
        let t = v[9] as usize;
        assert_eq!(t, s + 1, "trace len");
        assert_eq!(t, native.evpi_trace().len(), "native trace len");
        for (idx, expected) in native.evpi_trace().enumerate() {
            assert_eq!(
                v[10 + idx].to_bits(),
                expected.value().to_bits(),
                "evpi_trace[{idx}]"
            );
        }
        let trace0 = v[10];
        let trace_last = v[10 + t - 1];
        assert_eq!(trace0.to_bits(), initial.to_bits());
        assert_eq!(trace_last.to_bits(), final_evpi.to_bits());
    }

    #[test]
    fn sensorforge_strict_math_trace_is_bit_stable() {
        // SensorForge's EVPI trace passes through fs-voi's strict normal-CDF
        // path. Keep the browser serialization bit-stable, not merely close.
        let first = sensorforge(0.01, 12, 0.65);
        let second = sensorforge(0.01, 12, 0.65);
        assert_eq!(first.len(), second.len());
        assert!(
            first
                .iter()
                .zip(&second)
                .all(|(left, right)| left.to_bits() == right.to_bits()),
            "SensorForge payload drifted despite strict-math EVPI"
        );
    }

    #[test]
    fn sensorforge_explicit_context_matches_the_adapter_and_observes_cancellation() {
        let explicit = with_certificate_cx(|cx| sensorforge_with_cx(0.01, 12, 0.65, cx));
        assert_eq!(explicit, sensorforge(0.01, 12, 0.65));

        let gate = CancelGate::new_clock_free();
        gate.request();
        let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
        let cancelled = pool.scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 0x7A55_5741_534D_0001,
                    kernel_id: 1,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            sensorforge_with_cx(0.01, 12, 0.65, &cx)
        });
        assert!(cancelled.is_empty());
    }

    #[test]
    fn neuroshape_defaults() {
        let v = neuroshape(6.5, 2.5, 0.3);
        assert_eq!(require_supported_neuroshape_schema(&v), Ok(()));
        assert_eq!(v[0], 64.0, "grid_n");
        assert!((v[3] - 18.0).abs() < 1e-6, "L {}", v[3]);
        assert_eq!(v[13], 1.0, "boundary_frame_certified");
        assert_eq!(v[14], 1.0, "positive-definite origin Hessian cross-check");
        assert_eq!(v[16], 1.0, "enclosed_component_verified");
        assert_eq!(v[17], -1.0, "exact component count remains unknown");
        assert_eq!(v[20], 1.0, "certified lower-bound evidence");
        assert_eq!(v[21], 1.0, "component-count lower bound");
        assert_eq!(
            v[22],
            f64::from(NEUROSHAPE_SCHEMA_VERSION),
            "payload schema version"
        );
        assert_eq!(
            v[25],
            f64::from(NEUROSHAPE_COMPONENT_EVIDENCE_SCHEMA_VERSION),
            "component-evidence schema version"
        );
        assert_eq!(
            v[26], LOCALIZATION_STATUS_LOCALIZED,
            "default campaign localizes the sampled zero set"
        );
        assert_eq!(
            v[27], LOCALIZATION_STAGE_NONE,
            "success has no refusing stage"
        );
        assert_eq!(
            v[28],
            f64::from(NEUROSHAPE_LOCALIZATION_SCHEMA_VERSION),
            "localization schema version"
        );
        assert_eq!(v[29], 0.0, "successful localization has no detail code");
        assert_eq!(v[30], 0.0, "successful localization has no axis/phase code");
        assert!(
            v[15] > 0.0 && !v[6].is_nan(),
            "derived crossing views stay populated"
        );
    }

    /// Regression for bead `frankensim-extreal-program-f85xj.2.39`.
    ///
    /// Slot `[5]` used to be `next_down(|origin_value| / L)` — a nominal
    /// round-to-nearest forward pass divided by `L`, published as a proven
    /// no-tunnel step. It must now be the campaign's interval-derived
    /// derivation, bit for bit, and it must be STRICTLY below the old nominal
    /// quotient for this net (the nominal magnitude overstates the certified
    /// sign margin by 35 ulps here).
    #[test]
    fn neuroshape_safe_step_is_the_interval_sign_margin_not_the_nominal_quotient() {
        let v = neuroshape(6.5, 2.5, 0.3);
        assert_eq!(require_supported_neuroshape_schema(&v), Ok(()));
        let net = neuro_net(6.5);
        let native = fs_flagship_e2e::campaigns::neuroshape::run_campaign(&net, 2.5, 0.3);

        assert_eq!(native.safe_step.status(), SafeStepStatus::SignSeparated);
        assert_eq!(v[24], SAFE_STEP_SIGN_SEPARATED, "safe-step status code");
        assert_eq!(
            v[23].to_bits(),
            native.safe_step.magnitude_lower_bound().to_bits(),
            "published margin is the campaign's certified |f(0)| lower bound"
        );
        assert_eq!(
            v[5].to_bits(),
            native.safe_step.radius().to_bits(),
            "published step is the campaign's downward-rounded radius"
        );
        assert_eq!(v[4].to_bits(), native.origin_value.to_bits());

        // The certified margin can only be tighter than the nominal magnitude,
        // and the published step can only be shorter than the nominal quotient.
        let origin_enclosure = net.eval_interval(&[0.0, 0.0], &[0.0, 0.0]);
        assert_eq!(native.safe_step.enclosure(), origin_enclosure);
        assert!(
            v[23] < v[4].abs(),
            "certified margin {} must be below the nominal magnitude {}",
            v[23],
            v[4].abs()
        );
        let nominal_quotient = v[4].abs() / v[3];
        assert!(
            v[5] < nominal_quotient,
            "published step {} must be below the nominal |f|/L {nominal_quotient}",
            v[5]
        );
        // ... and it still under-estimates the sampled distance to the surface.
        assert!(
            v[5] > 0.0 && v[5] < v[6],
            "step {} vs nearest {}",
            v[5],
            v[6]
        );
    }

    /// A refused campaign serializes nothing, and the payload never trades a
    /// certified step for a nominal one when the sign margin is missing.
    #[test]
    fn neuroshape_publishes_zero_when_no_certified_sign_margin_exists() {
        // A degenerate zero field: the origin enclosure straddles zero, so no
        // sign margin exists even though the nominal value is exactly 0.0.
        let flat = MlpSdf::new(
            vec![
                Layer::new(vec![vec![0.0, 0.0]], vec![0.0]),
                Layer::new(vec![vec![0.0]], vec![0.0]),
            ],
            1.0,
        );
        let report = fs_flagship_e2e::campaigns::neuroshape::run_campaign(&flat, 2.5, 0.3);
        assert_eq!(
            report.safe_step.status(),
            SafeStepStatus::NoFiniteSignMargin
        );
        assert_eq!(report.safe_step.radius(), 0.0);
        assert_eq!(safe_step_status_code(report.safe_step.status()), 0.0);
        assert_eq!(
            safe_step_status_code(SafeStepStatus::InvalidEnclosure),
            SAFE_STEP_INVALID_ENCLOSURE
        );
        assert_eq!(
            safe_step_status_code(SafeStepStatus::InvalidLipschitz),
            SAFE_STEP_INVALID_LIPSCHITZ
        );
    }

    /// Encode one payload whose report carries a synthesized typed
    /// localization outcome, with the derived legacy views kept consistent
    /// exactly as `try_run_campaign` would leave them.
    fn encoded_with_localization(localization: SurfaceLocalization) -> Vec<f64> {
        let net = neuro_net(6.5);
        let mut report = fs_flagship_e2e::campaigns::neuroshape::run_campaign(&net, 2.5, 0.3);
        let (crossings, max_r, nearest_r) = match &localization {
            SurfaceLocalization::Localized {
                crossings,
                max_radius,
                nearest_radius,
            } => (*crossings, *max_radius, *nearest_radius),
            SurfaceLocalization::ValidEmpty => (0, 0.0, f64::INFINITY),
            _ => (0, f64::NAN, f64::NAN),
        };
        report.surface_crossings = crossings;
        report.max_crossing_radius = max_r;
        report.nearest_surface_radius = nearest_r;
        report.surface_localization = localization;
        let ring_r = 2.5;
        let inner = 0.3;
        let win_lo = -(ring_r + 0.5);
        let win_hi = ring_r + 0.5;
        let field = Grid2::from_fn(64, 64, [win_lo, win_lo], [win_hi, win_hi], 64 * 64, |p| {
            net.eval(&[p[0], p[1]])
        })
        .expect("viz grid admits");
        neuroshape_payload(&report, &field, 64, win_lo, win_hi, ring_r, inner)
    }

    /// G0/G3: every stable status code crosses the ABI, the stage code names
    /// the exact refusing stage, and the derived legacy views agree — so a
    /// JSON/JS consumer reading slots `[26]`/`[27]` sees the same outcome as
    /// the native report.
    #[test]
    fn neuroshape_wire_carries_every_typed_localization_outcome() {
        use fs_flagship_e2e::campaigns::neuroshape::{
            CancellationDetail, CancellationKind, LocalizationDiagnostic, StageDetail,
        };

        let cases: [(SurfaceLocalization, f64, f64); 10] = [
            (
                SurfaceLocalization::Localized {
                    crossings: 42,
                    max_radius: 2.25,
                    nearest_radius: 1.125,
                },
                LOCALIZATION_STATUS_LOCALIZED,
                LOCALIZATION_STAGE_NONE,
            ),
            (
                SurfaceLocalization::ValidEmpty,
                LOCALIZATION_STATUS_VALID_EMPTY,
                LOCALIZATION_STAGE_NONE,
            ),
            (
                SurfaceLocalization::InvalidInput(StageDetail::new(
                    LocalizationStage::IsoContourExtraction,
                    LocalizationDiagnostic::IsoNonFiniteLevel,
                )),
                LOCALIZATION_STATUS_INVALID_INPUT,
                LOCALIZATION_STAGE_ISOCONTOUR_EXTRACTION,
            ),
            (
                SurfaceLocalization::Unrepresentable(StageDetail::new(
                    LocalizationStage::GridConstruction,
                    LocalizationDiagnostic::GridUnrepresentableCoordinates,
                )),
                LOCALIZATION_STATUS_UNREPRESENTABLE,
                LOCALIZATION_STAGE_GRID_CONSTRUCTION,
            ),
            (
                SurfaceLocalization::ResourceRefused(StageDetail::new(
                    LocalizationStage::IsoContourExtraction,
                    LocalizationDiagnostic::IsoOperationBudgetExceeded,
                )),
                LOCALIZATION_STATUS_RESOURCE_REFUSED,
                LOCALIZATION_STAGE_ISOCONTOUR_EXTRACTION,
            ),
            (
                SurfaceLocalization::Cancelled(CancellationDetail {
                    stage: LocalizationStage::IsoContourExtraction,
                    kind: CancellationKind::CancelledAtCheckpoint,
                    phase: "fs-viz.isocontour.edge-chunk",
                    deadline_ns: u64::MAX,
                    observed_ns: u64::MAX,
                    quota_context_a: u64::MAX,
                    quota_context_b: u64::MAX,
                    quota_context_c: u64::MAX,
                }),
                LOCALIZATION_STATUS_CANCELLED,
                LOCALIZATION_STAGE_ISOCONTOUR_EXTRACTION,
            ),
            (
                SurfaceLocalization::AllocationRefused(StageDetail::new(
                    LocalizationStage::GridConstruction,
                    LocalizationDiagnostic::GridAllocationFailed,
                )),
                LOCALIZATION_STATUS_ALLOCATION_REFUSED,
                LOCALIZATION_STAGE_GRID_CONSTRUCTION,
            ),
            (
                SurfaceLocalization::InternalFault(StageDetail::new(
                    LocalizationStage::IsoContourExtraction,
                    LocalizationDiagnostic::IsoPlanOverflow,
                )),
                LOCALIZATION_STATUS_INTERNAL_FAULT,
                LOCALIZATION_STAGE_ISOCONTOUR_EXTRACTION,
            ),
            // A second grid-stage refusal pins the grid diagnostic family and
            // stable code independently of the unrepresentable case above.
            (
                SurfaceLocalization::InvalidInput(StageDetail::new(
                    LocalizationStage::GridConstruction,
                    LocalizationDiagnostic::GridInvalidBounds,
                )),
                LOCALIZATION_STATUS_INVALID_INPUT,
                LOCALIZATION_STAGE_GRID_CONSTRUCTION,
            ),
            (
                SurfaceLocalization::Unrepresentable(StageDetail::new(
                    LocalizationStage::IsoContourExtraction,
                    LocalizationDiagnostic::IsoCoincidentLevelEdge,
                )),
                LOCALIZATION_STATUS_UNREPRESENTABLE,
                LOCALIZATION_STAGE_ISOCONTOUR_EXTRACTION,
            ),
        ];
        for (case_index, (localization, status, stage)) in cases.iter().enumerate() {
            let v = encoded_with_localization(localization.clone());
            assert_eq!(
                require_supported_neuroshape_schema(&v),
                Ok(()),
                "case {case_index} must serialize a schema-valid payload"
            );
            assert_eq!(v[26], *status, "case {case_index} status code");
            assert_eq!(v[27], *stage, "case {case_index} stage code");
            assert_eq!(v[28], f64::from(NEUROSHAPE_LOCALIZATION_SCHEMA_VERSION));
            match localization {
                SurfaceLocalization::Localized { .. } | SurfaceLocalization::ValidEmpty => {
                    assert_eq!(v[29], 0.0, "case {case_index} has no refusal code");
                    assert_eq!(v[30], 0.0, "case {case_index} has no axis/phase");
                }
                SurfaceLocalization::InvalidInput(detail)
                | SurfaceLocalization::Unrepresentable(detail)
                | SurfaceLocalization::ResourceRefused(detail)
                | SurfaceLocalization::AllocationRefused(detail)
                | SurfaceLocalization::InternalFault(detail) => {
                    assert_eq!(
                        v[29],
                        f64::from(detail.diagnostic.code()),
                        "case {case_index} diagnostic code"
                    );
                    assert_eq!(v[30], f64::from(detail.axis), "case {case_index} axis");
                }
                SurfaceLocalization::Cancelled(detail) => {
                    assert_eq!(
                        v[29],
                        f64::from(detail.kind.code()),
                        "case {case_index} cancellation kind"
                    );
                    assert_eq!(
                        v[30],
                        f64::from(detail.phase_code().code()),
                        "case {case_index} cancellation phase"
                    );
                }
            }
            // Derived legacy views agree bit-for-bit with the authoritative
            // record: `[15]` count, `[6]` nearest radius, `[7]` max radius.
            let (crossings_view, nearest_view, max_view) = match localization {
                SurfaceLocalization::Localized {
                    crossings,
                    max_radius,
                    nearest_radius,
                } => (
                    *crossings as f64,
                    nearest_radius.to_bits(),
                    max_radius.to_bits(),
                ),
                // `fon` folds every non-finite legacy view to NaN on the
                // JSON-safe wire, so valid-empty's `+inf` nearest radius is
                // serialized as NaN; slot `[26] = 2` carries the validity.
                SurfaceLocalization::ValidEmpty => (0.0, f64::NAN.to_bits(), 0.0f64.to_bits()),
                _ => (0.0, f64::NAN.to_bits(), f64::NAN.to_bits()),
            };
            assert_eq!(v[15], crossings_view, "case {case_index} derived count");
            assert_eq!(
                v[6].to_bits(),
                nearest_view,
                "case {case_index} nearest view"
            );
            assert_eq!(v[7].to_bits(), max_view, "case {case_index} max view");
        }

        // Wide indices and every fixed-width context field survive the f64 ABI
        // as exact u32 lanes; direct numeric casts would collide above 2^53.
        let mut detail = StageDetail::new(
            LocalizationStage::IsoContourExtraction,
            LocalizationDiagnostic::IsoUnrepresentableIntersection,
        );
        detail.axis = 1;
        detail.first_index = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;
        detail.second_index = 0xffff_ffff_0000_0001_8000_0000_0000_0002;
        detail.scalar_bits = 0x7ff8_0000_0000_1234;
        detail.second_bits = 0x3ff0_0000_0000_0001;
        detail.required = 0x1111_2222_3333_4444_ffff_ffff_ffff_fffe;
        detail.limit = 0xaaaa_bbbb_cccc_dddd_0123_4567_89ab_cdef;
        detail.aux = 13;
        let detailed = encoded_with_localization(SurfaceLocalization::Unrepresentable(detail));
        assert_eq!(require_supported_neuroshape_schema(&detailed), Ok(()));
        assert_eq!(detailed[29], f64::from(detail.diagnostic.code()));
        assert_eq!(detailed[30], 1.0);
        let mut expected_u128 = [0.0; 4];
        write_u128_lanes(&mut expected_u128, 0, detail.first_index);
        assert_eq!(&detailed[31..35], &expected_u128);
        write_u128_lanes(&mut expected_u128, 0, detail.second_index);
        assert_eq!(&detailed[35..39], &expected_u128);
        let mut expected_u64 = [0.0; 2];
        write_u64_lanes(&mut expected_u64, 0, detail.scalar_bits);
        assert_eq!(&detailed[39..41], &expected_u64);
        write_u64_lanes(&mut expected_u64, 0, detail.second_bits);
        assert_eq!(&detailed[41..43], &expected_u64);
        write_u128_lanes(&mut expected_u128, 0, detail.required);
        assert_eq!(&detailed[43..47], &expected_u128);
        write_u128_lanes(&mut expected_u128, 0, detail.limit);
        assert_eq!(&detailed[47..51], &expected_u128);
        assert_eq!(detailed[51], 13.0);

        let cancellation = CancellationDetail {
            stage: LocalizationStage::IsoContourExtraction,
            kind: CancellationKind::CostQuotaExhausted,
            phase: "fs-viz.isocontour.identity-finalize",
            deadline_ns: 11,
            observed_ns: 12,
            quota_context_a: 13,
            quota_context_b: 14,
            quota_context_c: u64::MAX,
        };
        let cancelled = encoded_with_localization(SurfaceLocalization::Cancelled(cancellation));
        assert_eq!(require_supported_neuroshape_schema(&cancelled), Ok(()));
        assert_eq!(cancelled[29], f64::from(cancellation.kind.code()));
        assert_eq!(
            cancelled[30],
            f64::from(LocalizationCancellationPhase::IdentityFinalize.code())
        );
        for (range, value) in [
            (31..35, u128::from(cancellation.deadline_ns)),
            (35..39, u128::from(cancellation.observed_ns)),
        ] {
            write_u128_lanes(&mut expected_u128, 0, value);
            assert_eq!(&cancelled[range], &expected_u128);
        }
        for (range, value) in [
            (39..41, cancellation.quota_context_a),
            (41..43, cancellation.quota_context_b),
        ] {
            write_u64_lanes(&mut expected_u64, 0, value);
            assert_eq!(&cancelled[range], &expected_u64);
        }
        write_u128_lanes(
            &mut expected_u128,
            0,
            u128::from(cancellation.quota_context_c),
        );
        assert_eq!(&cancelled[43..47], &expected_u128);
        assert_eq!(
            &cancelled[47..52],
            &[f64::from(u32::MAX); 5],
            "unused cancellation limit and auxiliary lanes stay undefined"
        );
    }

    /// A live all-positive campaign serializes ValidEmpty without any
    /// refusal detail, distinct from every error path. On the wire its
    /// `+inf` nearest view folds to NaN; only the typed status slot
    /// distinguishes it from a refusal.
    #[test]
    fn neuroshape_live_valid_empty_is_not_a_refusal() {
        let net = neuro_net(12.0);
        let report = fs_flagship_e2e::campaigns::neuroshape::run_campaign(&net, 2.5, 0.3);
        assert_eq!(
            report.surface_localization,
            SurfaceLocalization::ValidEmpty,
            "the lift-12 field is strictly positive on the window"
        );
        assert_eq!(report.surface_crossings, 0);
        assert_eq!(report.max_crossing_radius.to_bits(), 0.0f64.to_bits());
        assert!(report.nearest_surface_radius.is_infinite());
    }

    #[test]
    fn neuroshape_schema_reader_refuses_legacy_future_nonfinite_and_truncated_headers() {
        let current = neuroshape(6.5, 2.5, 0.3);

        // `1.0` is the version-1 payload, whose `[5]` meant `|f_nominal|/L`: a
        // v1-shaped consumer must be forced to migrate, not silently re-read.
        // `2.0` predates typed localization; `3.0` has only coarse status/stage
        // and therefore cannot be allowed to masquerade as the detailed v4 ABI.
        for unsupported in [0.0, 1.0, 2.0, 3.0, 5.0, 1.5, f64::NAN, f64::INFINITY] {
            let mut mutated = current.clone();
            mutated[22] = unsupported;
            assert!(
                require_supported_neuroshape_schema(&mutated).is_err(),
                "accepted unsupported schema bits 0x{:016x}",
                unsupported.to_bits()
            );
        }
        for unsupported in [0.0, 2.0, 1.5, f64::NAN] {
            let mut mutated = current.clone();
            mutated[25] = unsupported;
            assert!(
                require_supported_neuroshape_schema(&mutated).is_err(),
                "accepted unsupported component-evidence schema bits 0x{:016x}",
                unsupported.to_bits()
            );
        }
        // Localization schema 1 used colliding 32-bit endpoint lanes; schema 2
        // did not carry the native detail over WASM. Every legacy/future or
        // non-integral value refuses under current schema 3.
        for unsupported in [0.0, 1.0, 2.0, 4.0, 9.0, 1.5, f64::NAN] {
            let mut mutated = current.clone();
            mutated[28] = unsupported;
            assert!(
                require_supported_neuroshape_schema(&mutated).is_err(),
                "accepted unsupported localization schema bits 0x{:016x}",
                unsupported.to_bits()
            );
        }
        for bad_status in [0.0, 9.0, -1.0, 1.5, f64::NAN] {
            let mut mutated = current.clone();
            mutated[26] = bad_status;
            assert!(
                require_supported_neuroshape_schema(&mutated).is_err(),
                "accepted unknown localization status bits 0x{:016x}",
                bad_status.to_bits()
            );
        }
        for bad_stage in [3.0, -1.0, 0.5, f64::NAN] {
            let mut mutated = current.clone();
            mutated[27] = bad_stage;
            assert!(
                require_supported_neuroshape_schema(&mutated).is_err(),
                "accepted unknown localization stage bits 0x{:016x}",
                bad_stage.to_bits()
            );
        }
        let mut malformed_detail = current.clone();
        malformed_detail[31] = f64::NAN;
        assert!(
            require_supported_neuroshape_schema(&malformed_detail).is_err(),
            "accepted a non-finite integer lane"
        );
        let mut success_with_refusal = current.clone();
        success_with_refusal[29] = 1.0;
        assert!(
            require_supported_neuroshape_schema(&success_with_refusal).is_err(),
            "accepted refusal detail on a successful status"
        );
        let cancelled =
            encoded_with_localization(SurfaceLocalization::Cancelled(CancellationDetail {
                stage: LocalizationStage::IsoContourExtraction,
                kind: CancellationKind::CancelledAtCheckpoint,
                phase: "fs-viz.isocontour.publish",
                deadline_ns: u64::MAX,
                observed_ns: u64::MAX,
                quota_context_a: u64::MAX,
                quota_context_b: u64::MAX,
                quota_context_c: u64::MAX,
            }));
        for (slot, bad_code) in [(29, 8.0), (30, 11.0)] {
            let mut mutated = cancelled.clone();
            mutated[slot] = bad_code;
            assert!(
                require_supported_neuroshape_schema(&mutated).is_err(),
                "accepted bad cancellation detail code {bad_code} in slot {slot}"
            );
        }
        for truncated_len in 0..NEUROSHAPE_HEADER_LEN {
            assert!(
                require_supported_neuroshape_schema(&current[..truncated_len]).is_err(),
                "accepted truncated header length {truncated_len}"
            );
        }
    }

    #[test]
    fn neuroshape_unenclosed_case_does_not_claim_exact_zero_components() {
        let v = neuroshape(12.0, 2.5, 0.3);
        assert_eq!(require_supported_neuroshape_schema(&v), Ok(()));
        assert_eq!(v[16], 0.0, "no enclosed-component certificate");
        assert_eq!(v[17], -1.0, "exact component count remains unknown");
        assert_eq!(v[20], 0.0, "component evidence is unknown");
        assert_eq!(v[21], 0.0, "only the trivial lower bound is available");
        assert_eq!(
            v[22],
            f64::from(NEUROSHAPE_SCHEMA_VERSION),
            "schema version applies independently of evidence status"
        );
        assert_eq!(
            v[25],
            f64::from(NEUROSHAPE_COMPONENT_EVIDENCE_SCHEMA_VERSION),
            "component-evidence schema version"
        );
        assert_eq!(
            v[26], LOCALIZATION_STATUS_VALID_EMPTY,
            "the all-positive lift-12 field has no zero crossing anywhere"
        );
        assert_eq!(v[27], LOCALIZATION_STAGE_NONE, "valid empty has no stage");
        assert_eq!(v[15], 0.0, "derived crossing count for a valid empty grid");
        assert!(
            v[6].is_nan(),
            "valid-empty nearest view is the fon-folded +inf (NaN)"
        );
        assert_eq!(v[7], 0.0, "valid-empty max-radius sentinel is +0");
        assert_eq!(
            v.len(),
            NEUROSHAPE_HEADER_LEN + 64 * 64,
            "wire length remains stable"
        );
        // The field is positive at the origin here: the sign margin is still
        // certified, so a step is still published — just from the other side.
        assert_eq!(v[24], SAFE_STEP_SIGN_SEPARATED);
        assert!(v[23] > 0.0 && v[5] > 0.0);
    }

    #[test]
    fn grammarforge_defaults() {
        let v = grammarforge(0.2, 0.03);
        let native = fs_flagship_e2e::campaigns::grammar::run_campaign(0.2, 0.03);
        let summary = native.simplification;
        assert_eq!(v[2], 18.0, "num_elites");
        assert_eq!(v[3], 24.0, "capacity");
        assert_eq!(v[11], 108.0, "size_before");
        assert_eq!(v[12], 99.0, "size_after");
        assert_eq!(v[15], 1.0, "simplification_sound");
        assert_eq!(v[17], 1.0, "headline_verified");
        assert_eq!(v[21].to_bits(), 0.03_f64.to_bits(), "local threshold");
        assert!(
            v[22] <= v[14],
            "max sampled discrepancy {} exceeded max certificate {}",
            v[22],
            v[14]
        );
        // Mirror `fs-flagship-e2e/tests/campaign_grammar.rs`: verify the
        // 0.02-offset -> 0.04-certificate > 0.03-threshold rewrite-class
        // separation on the deterministic witness rather than the archive's
        // winning-niche lottery (where exact o=0.0 elites legitimately yield 0.0).
        let witness = fs_flagship_e2e::campaigns::grammar::build_program(1.0, 1.0, 0.8, 0.02);
        let witness_assessment = fs_flagship_e2e::campaigns::grammar::assess_simplification(
            &witness,
            0.03,
            &grammar_sample_points(),
        );
        let witness_cert = witness_assessment
            .certified_error()
            .expect("deterministic witness offset rewrite must produce a certificate");
        assert_eq!(witness_cert.to_bits(), 0.04_f64.to_bits(), "witness max certificate");
        assert!(witness_cert > v[21], "certificate is not the local threshold");
        assert_eq!(v[23], 0.0, "certified status code");
        assert_eq!(v[24], v[2], "every elite has one assessment");
        assert_eq!(&v[25..32], &[0.0; 7], "all exceptional counts");

        // The browser header is now a lossless projection of the canonical
        // native report. Its visualization grid may be recomputed, but it
        // cannot choose a different campaign winner or headline.
        assert_eq!(v[4].to_bits(), native.coverage.to_bits());
        assert_eq!(v[5].to_bits(), native.qd_score.to_bits());
        assert_eq!(v[6].to_bits(), native.best_discrepancy.to_bits());
        assert_eq!(&v[7..11], &native.best_params);
        assert_eq!(v[16], native.fab_satisfied as f64);
        assert_eq!(
            v[17],
            if matches!(native.headline_color, Color::Verified { .. }) {
                1.0
            } else {
                0.0
            }
        );

        // Every typed assessment/status field also remains exact.
        assert_eq!(v[2], summary.assessments() as f64);
        assert_eq!(v[11], summary.size_before() as f64);
        assert_eq!(v[12], summary.size_after() as f64);
        assert_eq!(v[13], summary.simplified_count() as f64);
        assert_eq!(v[14].to_bits(), summary.max_certified_error().to_bits());
        assert_eq!(
            v[15],
            if summary.is_complete_and_sound(native.num_elites) {
                1.0
            } else {
                0.0
            }
        );
        assert_eq!(v[21].to_bits(), summary.radius_threshold().to_bits());
        assert_eq!(v[22].to_bits(), summary.max_sampled_discrepancy().to_bits());
        assert_eq!(v[23], f64::from(summary.status().wire_code()));
        assert_eq!(v[24], summary.assessments() as f64);
        assert_eq!(v[25], summary.simplifier_refusals() as f64);
        assert_eq!(v[26], summary.non_finite_certificates() as f64);
        assert_eq!(v[27], summary.negative_certificates() as f64);
        assert_eq!(v[28], summary.discrepancy_evidence_refusals() as f64);
        assert_eq!(v[29], summary.structural_empty_agreements() as f64);
        assert_eq!(v[30], summary.certificate_check_exceedances() as f64);
        assert_eq!(v[31], summary.threshold_mismatches() as f64);
        assert_eq!(v.len(), 32 + 24 + 64 * 64, "total length");
    }

    #[test]
    fn grammarforge_serializes_invalid_threshold_as_typed_refusal() {
        let v = grammarforge(0.2, f64::NAN);
        let native = fs_flagship_e2e::campaigns::grammar::run_campaign(0.2, f64::NAN).simplification;
        assert_eq!(v[15], 0.0, "refusal is not simplification soundness");
        assert_eq!(v[17], 0.0, "refusal cannot promote the headline");
        assert!(v[21].is_nan(), "invalid threshold sentinel");
        assert_eq!(
            v[23],
            f64::from(SimplificationCheckStatus::SimplifierRefused.wire_code()),
            "typed refusal status"
        );
        assert_eq!(v[24], v[2], "every elite was assessed");
        assert_eq!(v[25], v[2], "every elite refused simplification");
        assert_eq!(v[26], 0.0, "no non-finite certificate was published");
        assert_eq!(v[27], 0.0, "no negative certificate was published");
        assert_eq!(v[28], 0.0, "refusal precedes discrepancy checking");
        assert_eq!(v[2], native.assessments() as f64, "native assessment count");
        assert_eq!(v[21].to_bits(), native.radius_threshold().to_bits());
        assert_eq!(v[23], f64::from(native.status().wire_code()));
        assert_eq!(v[24], native.assessments() as f64);
        assert_eq!(v[25], native.simplifier_refusals() as f64);
        assert_eq!(v[26], native.non_finite_certificates() as f64);
        assert_eq!(v[27], native.negative_certificates() as f64);
        assert_eq!(v[28], native.discrepancy_evidence_refusals() as f64);
        assert!(!native.is_sound());
    }

    #[test]
    fn anytimebo_defaults() {
        let v = anytimebo(30, 0.02, 0.05);
        let iters = v[0] as usize;
        assert_eq!(v[2], 1.0, "stopped_early");
        assert!((v[1] - 2.9957).abs() < 0.001, "ville {}", v[1]);
        assert!((v[3] - 3.0).abs() < 0.1, "best_x {}", v[3]);
        assert!((v[4] + 0.45).abs() < 0.1, "best_value {}", v[4]);
        assert!((8..=16).contains(&iters), "iters {iters}");
    }

    /// FlowCert wire geometry: a 10-value header carrying the pinned schema
    /// version, then 10-value point blocks.
    const FLOWCERT_HEADER: usize = 10;
    const FLOWCERT_BLOCK: usize = 10;

    fn flowcert_block(v: &[f64], i: usize) -> &[f64] {
        &v[FLOWCERT_HEADER + FLOWCERT_BLOCK * i..FLOWCERT_HEADER + FLOWCERT_BLOCK * (i + 1)]
    }

    #[test]
    fn flowcert_defaults() {
        let v = flowcert(12_000, 0.03);
        assert_eq!(v[0], 9.0, "P");
        assert_eq!(v[8], f64::from(FLOWCERT_SCHEMA_VERSION), "schema version");
        // points row-major: Re=20 rows are 0,1,2, Re=120 rows are 6,7,8.
        for i in 0..3 {
            assert_eq!(flowcert_block(&v, i)[0], 20.0, "Re=20 row");
        }
        for i in 6..9 {
            let b = flowcert_block(&v, i);
            assert_eq!(b[0], 120.0, "Re=120 row");
            assert_eq!(b[5], 0.0, "Re=120 flagged");
        }
        // Re=20 / ny=16 is the one point that both converges and matches the
        // analytic profile within tolerance at the default budget.
        let b = flowcert_block(&v, 0);
        assert_eq!(b[1], 16.0, "Re=20 ny=16 row");
        assert_eq!(b[8], 1.0, "converged");
        assert_eq!(b[5], 1.0, "fully_credible");
    }

    /// The payload is the campaign's, field for field — including the map
    /// color rank, which must be the rank of `FlowReport::credibility_color`
    /// and not a browser-local recomputation.
    #[test]
    fn flowcert_payload_is_the_native_campaigns() {
        let v = flowcert(12_000, 0.03);
        let native =
            fs_flagship_e2e::campaigns::flowcert::run_campaign(&[20.0, 60.0, 120.0], &[16, 24, 32], 12_000, 0.03);

        let n = native.points.len();
        assert_eq!(v[0], n as f64, "P");
        assert_eq!(v[1], native.coverage, "coverage");
        assert_eq!(v[2], native.qd_score, "qd_score");
        assert_eq!(v[3], native.num_niches as f64, "num_niches");
        assert_eq!(v[4], native.best_error, "best_error");
        assert_eq!(v[5], native.stable_fraction, "stable_fraction");
        assert_eq!(
            v[6],
            f64::from(u8::from(native.all_accurate)),
            "all_accurate"
        );
        assert_eq!(
            v[7],
            rank_code(native.credibility_color.rank()),
            "map_color_rank must be the campaign's credibility color"
        );
        assert_eq!(v[8], f64::from(FLOWCERT_SCHEMA_VERSION), "schema version");
        assert_eq!(
            v[9],
            f64::from(u8::from(native.points.iter().all(|p| p.converged))),
            "all_converged"
        );

        for (i, p) in native.points.iter().enumerate() {
            let b = flowcert_block(&v, i);
            assert_eq!(b[0], p.reynolds, "point {i} Re");
            assert_eq!(b[1], p.ny as f64, "point {i} ny");
            assert_eq!(b[2], p.profile_error, "point {i} profile_error");
            assert_eq!(b[3], f64::from(u8::from(p.accurate)), "point {i} accurate");
            assert_eq!(
                b[4],
                f64::from(u8::from(p.regime_stable)),
                "point {i} regime_stable"
            );
            assert_eq!(
                b[5],
                f64::from(u8::from(p.accurate && p.regime_stable)),
                "point {i} fully_credible"
            );
            assert_eq!(b[6], p.tau, "point {i} tau");
            assert_eq!(b[7], p.viscosity, "point {i} viscosity");
            assert_eq!(
                b[8],
                f64::from(u8::from(p.converged)),
                "point {i} converged"
            );
            assert_eq!(b[9], p.steps_run as f64, "point {i} steps_run");
        }

        let s_off = FLOWCERT_HEADER + FLOWCERT_BLOCK * n;
        assert_eq!(v[s_off], 2.0, "two spotlights");
        assert_eq!(v.len(), s_off + 1 + 2 * (2 + 2 * 32), "payload length");
    }

    /// Accuracy is gated on convergence. At the default budget the (Re 20,
    /// ny 32) point's profile error is FAR inside tolerance yet its march never
    /// reaches steady state, so it must be published as unresolved — the
    /// fixed-step-budget payload reported `accurate = 1` and
    /// `fully_credible = 1` for exactly this point.
    #[test]
    fn flowcert_gates_accuracy_on_convergence() {
        let tol = 0.03;
        let v = flowcert(12_000, tol);
        let n = v[0] as usize;

        for i in 0..n {
            let b = flowcert_block(&v, i);
            assert!(
                b[3] == 0.0 || b[8] == 1.0,
                "point {i} claims accurate={} on converged={}",
                b[3],
                b[8]
            );
        }

        // Re=20, ny=32 — row 2 of the row-major sweep.
        let b = flowcert_block(&v, 2);
        assert_eq!(b[0], 20.0);
        assert_eq!(b[1], 32.0);
        assert!(
            b[2] <= tol,
            "the gap needs a point inside tolerance, error {}",
            b[2]
        );
        assert_eq!(b[8], 0.0, "this point does not reach steady state by 12000");
        assert_eq!(b[3], 0.0, "an unresolved point is not accurate");
        assert_eq!(b[5], 0.0, "an unresolved point is not fully credible");
        assert_eq!(
            v[9], 0.0,
            "all_converged is 0 while any point is unresolved"
        );
    }

    /// The bead's repro: the minimum step budget with the maximum admitted
    /// tolerance. Every point is unresolved, so nothing may be published as
    /// accurate and the map cannot be `Verified`.
    #[test]
    fn flowcert_minimum_budget_publishes_unresolved_points() {
        let v = flowcert(500, 0.5);
        let n = v[0] as usize;
        assert_eq!(n, 9);
        for i in 0..n {
            let b = flowcert_block(&v, i);
            assert_eq!(b[8], 0.0, "point {i} converged at the minimum budget");
            assert_eq!(b[3], 0.0, "point {i} accurate while unresolved");
            assert_eq!(b[5], 0.0, "point {i} fully credible while unresolved");
        }
        assert_eq!(v[6], 0.0, "all_accurate");
        assert_eq!(v[9], 0.0, "all_converged");
        assert!(v[7] < 2.0, "an unresolved map cannot rank Verified");
    }

    /// The spotlight profiles are re-marched locally because the campaign does
    /// not return them; that march must be the SAME chunked steady-state loop,
    /// so its convergence state reproduces the published point's.
    #[test]
    fn flowcert_spotlight_march_matches_native() {
        let max_steps = 12_000;
        let native =
            fs_flagship_e2e::campaigns::flowcert::run_campaign(&[20.0, 60.0, 120.0], &[16, 24, 32], max_steps, 0.03);
        for (re, ny) in [(20.0f64, 32usize), (120.0f64, 32usize)] {
            let p = native
                .points
                .iter()
                .find(|p| (p.reynolds - re).abs() < 1e-9 && p.ny == ny)
                .expect("spotlight point");
            let prof = flow_profiles(re, ny, 0.05, max_steps);
            assert_eq!(prof.converged, p.converged, "converged at Re={re} ny={ny}");
            assert_eq!(prof.steps_run, p.steps_run, "steps_run at Re={re} ny={ny}");
            assert_eq!(prof.numeric.len(), ny, "numeric profile length");
            assert_eq!(prof.analytic.len(), ny, "analytic profile length");
            assert!(
                prof.numeric.iter().all(|u| u.is_finite()),
                "finite numeric profile"
            );
        }
    }
}
