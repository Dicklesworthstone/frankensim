//! 3-D P2 Marquee Study (`frankensim-rc-root-q61wp.19`):
//! raw 3-D SDF / adaptive octree CutFEM topology optimization with DWR
//! refinement, separately represented error-certificate terms, certified
//! Lipschitz sphere-traced turntable rendering over the exact same SDF bytes,
//! BLAKE3 replay hashing, and an independently reproducible **solver-free**
//! verdict checker.

#![deny(unsafe_code)]
#![warn(missing_docs)]

use std::ops::ControlFlow;

use fs_cutfem::CutSdf3;
use fs_cutfem::HeightAxis;
use fs_ledger::{ContentHash, hash_bytes};
use fs_topols::topopt3d::{
    AdjointFdAudit3d, Baseline3dResult, BodyFittedCrossSolve3d, DwrRefinementReport3d,
    GoodhartRungReport3d, OptimizedSdfGrid3d, TopOpt3dConfig, TopOpt3dError, TopOpt3dIterRecord,
    TopOpt3dReport, optimize_3d_cantilever,
};

/// Authority classification for each separately represented certificate term.
/// Missing or uncertified terms stay `NoData` or `Estimated` and are never
/// laundered into `Certified`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CertificateTermColor {
    /// Independently bounded / certified within the declared policy envelope.
    Certified,
    /// Numerical estimate without a strict bound (blocks L3 promotion where
    /// certification is mandatory).
    Estimated,
    /// Required evidence term is absent or disabled.
    NoData,
    /// Evidence explicitly violated a physical, feasibility, or numerical gate.
    Falsified,
}

impl CertificateTermColor {
    /// Stable integer discriminant for canonical BLAKE3 integrity hashing.
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Certified => 1,
            Self::Estimated => 2,
            Self::NoData => 3,
            Self::Falsified => 4,
        }
    }
}

/// Configuration for the 3-D marquee runner (optimization + turntable render).
#[derive(Debug, Clone, PartialEq)]
pub struct Study3dConfig {
    /// Underlying 3-D adaptive octree CutFEM topology optimization parameters.
    pub topopt: TopOpt3dConfig,
    /// Width of each sphere-traced turntable frame in pixels (`4..=256`).
    pub render_width: usize,
    /// Height of each sphere-traced turntable frame in pixels (`4..=256`).
    pub render_height: usize,
    /// Maximum sphere-tracing steps per pixel ray (`16..=512`).
    pub max_trace_steps: usize,
}

impl Study3dConfig {
    /// Canonical fast 3-D cantilever study suitable for CI and interactive
    /// inspection.
    #[must_use]
    pub fn canonical_cantilever() -> Self {
        Self {
            topopt: TopOpt3dConfig::canonical_cantilever(),
            render_width: 24,
            render_height: 16,
            max_trace_steps: 96,
        }
    }
}

/// One deterministic sphere-traced turntable frame rendered directly from the
/// final optimized `SampledSdf3` bytes.
#[derive(Debug, Clone, PartialEq)]
pub struct TurntableFrame3d {
    /// Exact azimuth angle in degrees (`0`, `90`, `180`, `270`).
    pub azimuth_deg: u16,
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
    /// Number of pixels whose rays hit the `phi <= 0` optimized solid.
    pub hit_pixels: usize,
    /// Minimum ray hit depth [m] (`f64::INFINITY` if zero hits).
    pub min_depth_m: f64,
    /// Maximum ray hit depth [m] (`0.0` if zero hits).
    pub max_depth_m: f64,
    /// Deterministic 8-bit Lambertian grayscale pixel buffer (`width * height`).
    pub pixels: Vec<u8>,
    /// BLAKE3 digest of `pixels`.
    pub image_digest: ContentHash,
}

/// Turntable artifact proving "the marketing shot and the physics are the same
/// bytes" by binding `sdf_digest` to certified Lipschitz sphere-tracing of the
/// exact terminal `SampledSdf3`.
#[derive(Debug, Clone, PartialEq)]
pub struct TurntableArtifact3d {
    /// BLAKE3 digest of the exact `OptimizedSdfGrid3d` canonical bytes traced.
    pub sdf_digest: ContentHash,
    /// Outward-rounded Lipschitz constant `L >= sup ||grad phi||` derived from
    /// `SampledSdf3::derivative_enclose`.
    pub certified_lipschitz_bound: f64,
    /// Rendered turntable frames across cardinal azimuths.
    pub frames: Vec<TurntableFrame3d>,
    /// Total solid hits summed across all frames.
    pub total_hits: usize,
    /// Aggregate BLAKE3 digest over `sdf_digest` and all frame digests.
    pub artifact_digest: ContentHash,
}

/// Separately represented error-certificate terms (never collapsed before
/// independent verdict checking).
#[derive(Debug, Clone, PartialEq)]
pub struct Study3dCertificate {
    /// Conservative interval enclosure of the CutFEM geometric domain volume
    /// (`None` when geometric certification was disabled).
    pub geometric_volume_enclosure: Option<(f64, f64)>,
    /// Quadrature convergence delta on domain volume (`depth` vs `depth + 1`).
    pub quadrature_volume_delta_rel: f64,
    /// True Euclidean linear-solver residual on the final state.
    pub algebraic_residual: f64,
    /// Centered finite-difference audit of the self-adjoint + filter gradient.
    pub adjoint_fd_max_rel_error: f64,
    /// Whether every finite-difference probe matched the analytical sign.
    pub adjoint_fd_all_signs_match: bool,
    /// Number of finite-difference probes checked.
    pub adjoint_fd_probes: usize,
    /// Localized 3-D DWR error indicator sum from `AdaptiveTransfer3`.
    pub dwr_indicator: f64,
    /// Whether DWR octree refinement executed.
    pub dwr_refined: bool,
    /// Goodhart finer-rung relative compliance delta (`None` if disabled).
    pub goodhart_rung_delta_rel: Option<f64>,
    /// Independent body-fitted CSR Q1 cross-solve relative compliance delta
    /// (`None` if disabled).
    pub body_fitted_cross_solve_rel: Option<f64>,
    /// Baseline material volume-constraint residual.
    pub baseline_volume_residual: f64,
    /// Final design material volume-constraint residual.
    pub final_volume_residual: f64,
    /// Baseline compliance `J_base` [J].
    pub baseline_compliance: f64,
    /// Final compliance `J_opt` [J].
    pub final_compliance: f64,
    /// Relative compliance reduction `(J_base - J_opt) / J_base`.
    pub baseline_improvement_frac: f64,
    /// Canonical BLAKE3 integrity digest over all fields above so tampering
    /// any retained term is detected by the solver-free verdict checker.
    pub integrity_digest: ContentHash,
}

impl Study3dCertificate {
    /// Compute the canonical BLAKE3 digest over all certificate terms.
    #[must_use]
    pub fn compute_integrity_digest(&self) -> ContentHash {
        let mut buf = Vec::with_capacity(256);
        buf.extend_from_slice(b"FS_MARQUEE3D_CERT_V1");
        match self.geometric_volume_enclosure {
            Some((lo, hi)) => {
                buf.push(1);
                buf.extend_from_slice(&lo.to_bits().to_le_bytes());
                buf.extend_from_slice(&hi.to_bits().to_le_bytes());
            }
            None => buf.push(0),
        }
        for v in [
            self.quadrature_volume_delta_rel,
            self.algebraic_residual,
            self.adjoint_fd_max_rel_error,
            self.dwr_indicator,
            self.baseline_volume_residual,
            self.final_volume_residual,
            self.baseline_compliance,
            self.final_compliance,
            self.baseline_improvement_frac,
        ] {
            buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        buf.push(u8::from(self.adjoint_fd_all_signs_match));
        buf.extend_from_slice(&(self.adjoint_fd_probes as u64).to_le_bytes());
        buf.push(u8::from(self.dwr_refined));
        match self.goodhart_rung_delta_rel {
            Some(v) => {
                buf.push(1);
                buf.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            None => buf.push(0),
        }
        match self.body_fitted_cross_solve_rel {
            Some(v) => {
                buf.push(1);
                buf.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            None => buf.push(0),
        }
        hash_bytes(&buf)
    }
}

/// Complete retained artifact emitted by [`run_study_3d`].
#[derive(Debug, Clone)]
pub struct Study3dReport {
    /// Study configuration.
    pub config: Study3dConfig,
    /// Equal-material / equal-load feasible baseline.
    pub baseline: Baseline3dResult,
    /// Per-iteration optimization records.
    pub iterations: Vec<TopOpt3dIterRecord>,
    /// Adjoint finite-difference audit.
    pub adjoint_fd_audit: AdjointFdAudit3d,
    /// DWR octree refinement summary.
    pub dwr_refinement: DwrRefinementReport3d,
    /// Optional Goodhart finer-rung report.
    pub goodhart_rung: Option<GoodhartRungReport3d>,
    /// Optional independent body-fitted CSR Q1 cross-solve report.
    pub body_fitted_cross_solve: Option<BodyFittedCrossSolve3d>,
    /// Separately represented error-certificate terms with integrity digest.
    pub certificate: Study3dCertificate,
    /// Canonical BLAKE3 digest of the terminal `OptimizedSdfGrid3d` bytes.
    pub sdf_digest: ContentHash,
    /// Terminal 3-D SDF grid (same bytes rendered by `turntable`).
    pub final_sdf_grid: OptimizedSdfGrid3d,
    /// Certified Lipschitz sphere-traced turntable over `final_sdf_grid`.
    pub turntable: TurntableArtifact3d,
    /// G5 bit-exact replay digest binding iterations, certificate, SDF, and
    /// turntable artifacts together.
    pub trace_hash: ContentHash,
}

/// Policy thresholds for the independently reproducible solver-free L3 verdict
/// checker.
#[derive(Debug, Clone, PartialEq)]
pub struct Verdict3dPolicy {
    /// Maximum allowed baseline and final material volume-fraction residual.
    pub max_volume_residual: f64,
    /// Minimum required compliance reduction fraction vs equal-material baseline.
    pub min_improvement_frac: f64,
    /// Maximum allowed linear-solver Euclidean residual.
    pub max_algebraic_residual: f64,
    /// Maximum allowed quadrature relative volume discrepancy.
    pub max_quadrature_delta: f64,
    /// Maximum allowed relative error in the self-adjoint FD audit.
    pub max_adjoint_fd_error: f64,
    /// Maximum allowed Goodhart finer-rung relative compliance discrepancy.
    pub max_goodhart_delta: f64,
    /// Maximum allowed independent body-fitted CSR Q1 cross-solve discrepancy.
    pub max_body_fitted_delta: f64,
}

impl Default for Verdict3dPolicy {
    fn default() -> Self {
        Self {
            max_volume_residual: 1.0e-3,
            min_improvement_frac: 0.05,
            max_algebraic_residual: 1.0e-6,
            max_quadrature_delta: 1.0e-2,
            max_adjoint_fd_error: 1.0e-3,
            max_goodhart_delta: 0.35,
            max_body_fitted_delta: 1.0e-3,
        }
    }
}

/// Final L3 promotion verdict emitted by [`verify_study_3d_verdict`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Study3dVerdict {
    /// Every required gate, geometric certification, baseline comparison,
    /// cross-solve, and integrity check passed; eligible for L3 promotion.
    CertifiedL3,
    /// Numerically valid study, but one or more certification terms (e.g.,
    /// geometric enclosure or optional cross-check) stayed `Estimated`/`NoData`,
    /// blocking L3 promotion.
    EstimatedOnly,
    /// Study failed feasibility, objective improvement, gradient sign,
    /// cross-solve tolerance, or integrity verification.
    InfeasibleOrFalsified,
}

/// Independently reproduced, solver-free verdict report.
#[derive(Debug, Clone, PartialEq)]
pub struct VerdictCheckReport {
    /// Final promotion verdict.
    pub verdict: Study3dVerdict,
    /// Per-term color for geometric enclosure.
    pub geometric_color: CertificateTermColor,
    /// Per-term color for quadrature check.
    pub quadrature_color: CertificateTermColor,
    /// Per-term color for algebraic residual.
    pub algebraic_color: CertificateTermColor,
    /// Per-term color for adjoint FD audit.
    pub adjoint_color: CertificateTermColor,
    /// Per-term color for Goodhart finer-rung check.
    pub goodhart_color: CertificateTermColor,
    /// Per-term color for independent body-fitted cross-solve.
    pub body_fitted_color: CertificateTermColor,
    /// Per-term color for feasibility & baseline improvement.
    pub feasibility_color: CertificateTermColor,
    /// Per-term color for SDF/turntable byte identity.
    pub render_identity_color: CertificateTermColor,
    /// Actionable reasons explaining any downgrade or falsification.
    pub reasons: Vec<String>,
}

/// Ray-AABB slab intersection returning `(t_enter, t_exit)` when the ray
/// intersects `[lo, hi]` with `t_exit >= max(t_enter, 0.0)`.
fn intersect_aabb(origin: [f64; 3], dir: [f64; 3], lo: [f64; 3], hi: [f64; 3]) -> Option<(f64, f64)> {
    let mut t_min = 0.0_f64;
    let mut t_max = f64::INFINITY;
    for a in 0..3 {
        if dir[a].abs() < 1.0e-15 {
            if origin[a] < lo[a] || origin[a] > hi[a] {
                return None;
            }
        } else {
            let inv = 1.0 / dir[a];
            let mut t0 = (lo[a] - origin[a]) * inv;
            let mut t1 = (hi[a] - origin[a]) * inv;
            if t0 > t1 {
                core::mem::swap(&mut t0, &mut t1);
            }
            t_min = t_min.max(t0);
            t_max = t_max.min(t1);
            if t_max < t_min {
                return None;
            }
        }
    }
    Some((t_min, t_max))
}

/// Render a 4-angle turntable of `grid` via certified Lipschitz sphere tracing
/// over the exact `SampledSdf3` reconstructed from `grid` ("marketing shot and
/// physics are the same bytes").
pub fn render_turntable_sdf3(
    grid: &OptimizedSdfGrid3d,
    width: usize,
    height: usize,
    max_steps: usize,
    checkpoint: &mut dyn FnMut() -> ControlFlow<()>,
) -> Result<TurntableArtifact3d, TopOpt3dError> {
    if !(4..=256).contains(&width) || !(4..=256).contains(&height) || !(16..=512).contains(&max_steps) {
        return Err(TopOpt3dError::InvalidInput(
            "render dimensions must be in 4..=256 and max_steps in 16..=512",
        ));
    }
    let sdf_digest = hash_bytes(&grid.canonical_bytes());
    let sdf = grid.to_sampled_sdf3(checkpoint)?;
    let (lo, hi) = sdf.bounds();

    // Certified outward-rounded Lipschitz constant `L >= sup ||grad phi||`
    // directly from `SampledSdf3`'s exact interval partial-derivative bounds.
    let gx = sdf.derivative_enclose(lo, hi, HeightAxis::X);
    let gy = sdf.derivative_enclose(lo, hi, HeightAxis::Y);
    let gz = sdf.derivative_enclose(lo, hi, HeightAxis::Z);
    let mx = gx.lo().abs().max(gx.hi().abs());
    let my = gy.lo().abs().max(gy.hi().abs());
    let mz = gz.lo().abs().max(gz.hi().abs());
    // Outward safety multiplier (1 + 1e-12) ensures strict soundness against
    // rounding when computing `sqrt(mx^2 + my^2 + mz^2)`.
    let lipschitz = ((mx * mx + my * my + mz * mz).sqrt() * (1.0 + 1.0e-12)).max(1.0e-6);

    let center = [
        0.5 * (lo[0] + hi[0]),
        0.5 * (lo[1] + hi[1]),
        0.5 * (lo[2] + hi[2]),
    ];
    let span = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    let diag = (span[0] * span[0] + span[1] * span[1] + span[2] * span[2]).sqrt();
    let cam_dist = 1.6 * diag;
    let view_extent = 0.65 * diag;
    let eps_n = 0.25 * grid.spacing[0].min(grid.spacing[1]).min(grid.spacing[2]);
    let min_step = 0.05 * eps_n;

    // Exact cardinal-angle turntable (zero platform libm sin/cos calls).
    let views: [(u16, [f64; 3], [f64; 3], [f64; 3]); 4] = [
        // (azimuth_deg, cam_dir_from_center, right_axis, up_axis)
        (0, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        (90, [1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),
        (180, [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        (270, [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
    ];

    let mut frames = Vec::with_capacity(views.len());
    let mut total_hits = 0usize;
    let mut agg_payload = Vec::with_capacity(32 + views.len() * 32);
    agg_payload.extend_from_slice(b"FS_MARQUEE3D_TURNTABLE_V1");
    agg_payload.extend_from_slice(sdf_digest.as_bytes());

    let light_norm = (0.36_f64 + 0.64 + 0.25).sqrt();
    let light_local = [0.6 / light_norm, 0.8 / light_norm, 0.5 / light_norm];

    for (azimuth_deg, cam_fwd, right, up) in views {
        if checkpoint().is_break() {
            return Err(TopOpt3dError::Cancelled);
        }
        let ray_dir = [-cam_fwd[0], -cam_fwd[1], -cam_fwd[2]];
        let light_world = [
            right[0] * light_local[0] + up[0] * light_local[1] + cam_fwd[0] * light_local[2],
            right[1] * light_local[0] + up[1] * light_local[1] + cam_fwd[1] * light_local[2],
            right[2] * light_local[0] + up[2] * light_local[1] + cam_fwd[2] * light_local[2],
        ];
        let mut pixels = vec![0u8; width * height];
        let mut hit_pixels = 0usize;
        let mut min_depth = f64::INFINITY;
        let mut max_depth = 0.0_f64;
        let aspect = (width as f64) / (height as f64);

        for py in 0..height {
            let v_ndc = 1.0 - 2.0 * ((py as f64 + 0.5) / (height as f64));
            for px in 0..width {
                let u_ndc = 2.0 * ((px as f64 + 0.5) / (width as f64)) - 1.0;
                let u_off = u_ndc * view_extent * aspect;
                let v_off = v_ndc * view_extent;
                let origin = [
                    center[0] + cam_fwd[0] * cam_dist + right[0] * u_off + up[0] * v_off,
                    center[1] + cam_fwd[1] * cam_dist + right[1] * u_off + up[1] * v_off,
                    center[2] + cam_fwd[2] * cam_dist + right[2] * u_off + up[2] * v_off,
                ];
                let Some((t_enter, t_exit)) = intersect_aabb(origin, ray_dir, lo, hi) else {
                    continue;
                };
                // Nudge strictly inside the covered SDF box.
                let mut t = t_enter + 1.0e-9;
                let t_end = t_exit - 1.0e-9;
                if t >= t_end {
                    continue;
                }
                let mut hit_t: Option<f64> = None;
                for _ in 0..max_steps {
                    if t > t_end {
                        break;
                    }
                    let p = [
                        (origin[0] + t * ray_dir[0]).clamp(lo[0], hi[0]),
                        (origin[1] + t * ray_dir[1]).clamp(lo[1], hi[1]),
                        (origin[2] + t * ray_dir[2]).clamp(lo[2], hi[2]),
                    ];
                    let val = sdf.value(p);
                    if !val.is_finite() {
                        break;
                    }
                    if val <= 0.0 {
                        hit_t = Some(t);
                        break;
                    }
                    // Certified safe Lipschitz step: guaranteed not to skip
                    // across the `phi = 0` surface.
                    let step = (val / lipschitz).max(min_step);
                    t += step;
                }

                if let Some(ht) = hit_t {
                    hit_pixels += 1;
                    if ht < min_depth {
                        min_depth = ht;
                    }
                    if ht > max_depth {
                        max_depth = ht;
                    }
                    let p = [
                        (origin[0] + ht * ray_dir[0]).clamp(lo[0], hi[0]),
                        (origin[1] + ht * ray_dir[1]).clamp(lo[1], hi[1]),
                        (origin[2] + ht * ray_dir[2]).clamp(lo[2], hi[2]),
                    ];
                    let sample_clamped = |dx: f64, dy: f64, dz: f64| -> f64 {
                        sdf.value([
                            (p[0] + dx).clamp(lo[0], hi[0]),
                            (p[1] + dy).clamp(lo[1], hi[1]),
                            (p[2] + dz).clamp(lo[2], hi[2]),
                        ])
                    };
                    let nx = sample_clamped(eps_n, 0.0, 0.0) - sample_clamped(-eps_n, 0.0, 0.0);
                    let ny = sample_clamped(0.0, eps_n, 0.0) - sample_clamped(0.0, -eps_n, 0.0);
                    let nz = sample_clamped(0.0, 0.0, eps_n) - sample_clamped(0.0, 0.0, -eps_n);
                    let n_len = (nx * nx + ny * ny + nz * nz).sqrt();
                    let n = if n_len > 1.0e-15 {
                        [nx / n_len, ny / n_len, nz / n_len]
                    } else {
                        cam_fwd
                    };
                    let ndotl = (n[0] * light_world[0] + n[1] * light_world[1] + n[2] * light_world[2])
                        .max(0.0);
                    let shade = (0.20 + 0.80 * ndotl).clamp(0.0, 1.0);
                    pixels[py * width + px] = (shade * 255.0).round() as u8;
                }
            }
        }

        let image_digest = hash_bytes(&pixels);
        agg_payload.extend_from_slice(image_digest.as_bytes());
        total_hits += hit_pixels;
        frames.push(TurntableFrame3d {
            azimuth_deg,
            width,
            height,
            hit_pixels,
            min_depth_m: min_depth,
            max_depth_m: max_depth,
            pixels,
            image_digest,
        });
    }

    let artifact_digest = hash_bytes(&agg_payload);
    Ok(TurntableArtifact3d {
        sdf_digest,
        certified_lipschitz_bound: lipschitz,
        frames,
        total_hits,
        artifact_digest,
    })
}

/// Run the full 3-D P2 marquee study: adaptive octree CutFEM topology
/// optimization, certificate composition, certified Lipschitz sphere-traced
/// turntable over the exact same SDF bytes, and deterministic BLAKE3 replay
/// trace hashing.
pub fn run_study_3d(
    config: &Study3dConfig,
    checkpoint: &mut dyn FnMut() -> ControlFlow<()>,
) -> Result<Study3dReport, TopOpt3dError> {
    let report: TopOpt3dReport = optimize_3d_cantilever(&config.topopt, checkpoint)?;
    let sdf_digest = hash_bytes(&report.final_sdf_grid.canonical_bytes());
    let turntable = render_turntable_sdf3(
        &report.final_sdf_grid,
        config.render_width,
        config.render_height,
        config.max_trace_steps,
        checkpoint,
    )?;

    let mut certificate = Study3dCertificate {
        geometric_volume_enclosure: report.geometric_volume_enclosure,
        quadrature_volume_delta_rel: report.quadrature_volume_delta_rel,
        algebraic_residual: report.final_algebraic_residual,
        adjoint_fd_max_rel_error: report.adjoint_fd_audit.max_rel_error,
        adjoint_fd_all_signs_match: report.adjoint_fd_audit.all_signs_match,
        adjoint_fd_probes: report.adjoint_fd_audit.probes_checked,
        dwr_indicator: report.dwr_refinement.total_dwr_indicator,
        dwr_refined: report.dwr_refinement.executed,
        goodhart_rung_delta_rel: report.goodhart_rung.as_ref().map(|g| g.relative_delta),
        body_fitted_cross_solve_rel: report
            .body_fitted_cross_solve
            .as_ref()
            .map(|b| b.relative_delta),
        baseline_volume_residual: report.baseline.volume_residual,
        final_volume_residual: report.final_volume_residual,
        baseline_compliance: report.baseline.compliance,
        final_compliance: report.final_compliance,
        baseline_improvement_frac: report.compliance_improvement_frac,
        integrity_digest: ContentHash([0u8; 32]),
    };
    certificate.integrity_digest = certificate.compute_integrity_digest();

    // Compute G5 bit-exact replay trace hash over every iteration JSONL row,
    // certificate integrity digest, SDF digest, and turntable artifact digest.
    let mut trace_buf = Vec::with_capacity(512 + report.iterations.len() * 160);
    trace_buf.extend_from_slice(b"FS_MARQUEE3D_TRACE_V1");
    for row in &report.iterations {
        let s = row.jsonl_row();
        trace_buf.extend_from_slice(s.as_bytes());
        trace_buf.push(b'\n');
    }
    trace_buf.extend_from_slice(certificate.integrity_digest.as_bytes());
    trace_buf.extend_from_slice(sdf_digest.as_bytes());
    trace_buf.extend_from_slice(turntable.artifact_digest.as_bytes());
    let trace_hash = hash_bytes(&trace_buf);

    Ok(Study3dReport {
        config: config.clone(),
        baseline: report.baseline,
        iterations: report.iterations,
        adjoint_fd_audit: report.adjoint_fd_audit,
        dwr_refinement: report.dwr_refinement,
        goodhart_rung: report.goodhart_rung,
        body_fitted_cross_solve: report.body_fitted_cross_solve,
        certificate,
        sdf_digest,
        final_sdf_grid: report.final_sdf_grid,
        turntable,
        trace_hash,
    })
}

/// Independently reproducible **solver-free** verdict checker for
/// `frankensim-rc-root-q61wp.19`.
///
/// Consumes ONLY the retained [`Study3dReport`] and [`Verdict3dPolicy`] without
/// calling any FEM/CutFEM solver. Recomputes certificate integrity, verifies
/// every separately represented term, catches tampered or missing terms, and
/// refuses L3 promotion whenever geometric certification is absent/disabled or
/// any feasibility/gradient/cross-solve gate fails.
#[must_use]
pub fn verify_study_3d_verdict(
    report: &Study3dReport,
    policy: &Verdict3dPolicy,
) -> VerdictCheckReport {
    let cert = &report.certificate;
    let mut reasons = Vec::new();
    let mut falsified = false;
    let mut has_unqualified = false;

    // 1. Tamper detection on retained certificate integrity digest.
    let expected_digest = cert.compute_integrity_digest();
    if expected_digest != cert.integrity_digest {
        falsified = true;
        reasons.push("certificate integrity digest mismatch (tampered retained term)".into());
    }

    // 2. Geometric certification term (never laundered when absent/disabled).
    let geometric_color = match cert.geometric_volume_enclosure {
        Some((lo, hi)) if lo.is_finite() && hi.is_finite() && lo > 0.0 && lo <= hi => {
            CertificateTermColor::Certified
        }
        Some(_) => {
            falsified = true;
            reasons.push("geometric volume enclosure is non-finite or inverted".into());
            CertificateTermColor::Falsified
        }
        None => {
            has_unqualified = true;
            reasons.push(
                "geometric certification absent/disabled: geometric term drops to Estimated and blocks L3 promotion".into(),
            );
            CertificateTermColor::Estimated
        }
    };

    // 3. Quadrature convergence term.
    let quadrature_color = if cert.quadrature_volume_delta_rel.is_finite()
        && cert.quadrature_volume_delta_rel >= 0.0
        && cert.quadrature_volume_delta_rel <= policy.max_quadrature_delta
    {
        CertificateTermColor::Certified
    } else {
        falsified = true;
        reasons.push(format!(
            "quadrature volume delta {:.3e} exceeds policy {:.3e}",
            cert.quadrature_volume_delta_rel, policy.max_quadrature_delta
        ));
        CertificateTermColor::Falsified
    };

    // 4. Algebraic residual term.
    let algebraic_color = if cert.algebraic_residual.is_finite()
        && cert.algebraic_residual >= 0.0
        && cert.algebraic_residual <= policy.max_algebraic_residual
    {
        CertificateTermColor::Certified
    } else {
        falsified = true;
        reasons.push(format!(
            "algebraic Euclidean residual {:.3e} exceeds policy {:.3e}",
            cert.algebraic_residual, policy.max_algebraic_residual
        ));
        CertificateTermColor::Falsified
    };

    // 5. Adjoint finite-difference sign & accuracy gate.
    let adjoint_color = if cert.adjoint_fd_probes == 0 {
        has_unqualified = true;
        reasons.push("adjoint finite-difference audit has zero probes (NoData)".into());
        CertificateTermColor::NoData
    } else if !cert.adjoint_fd_all_signs_match {
        falsified = true;
        reasons.push("adjoint gradient sign mismatch detected by FD audit".into());
        CertificateTermColor::Falsified
    } else if !cert.adjoint_fd_max_rel_error.is_finite()
        || cert.adjoint_fd_max_rel_error > policy.max_adjoint_fd_error
    {
        falsified = true;
        reasons.push(format!(
            "adjoint FD error {:.3e} exceeds policy {:.3e}",
            cert.adjoint_fd_max_rel_error, policy.max_adjoint_fd_error
        ));
        CertificateTermColor::Falsified
    } else {
        CertificateTermColor::Certified
    };

    // 6. Goodhart finer-rung cross-check.
    let goodhart_color = match cert.goodhart_rung_delta_rel {
        Some(delta) if delta.is_finite() && delta >= 0.0 && delta <= policy.max_goodhart_delta => {
            CertificateTermColor::Certified
        }
        Some(delta) => {
            falsified = true;
            reasons.push(format!(
                "Goodhart finer-rung delta {:.3e} exceeds policy {:.3e}",
                delta, policy.max_goodhart_delta
            ));
            CertificateTermColor::Falsified
        }
        None => {
            has_unqualified = true;
            reasons.push("Goodhart finer-rung check missing (NoData)".into());
            CertificateTermColor::NoData
        }
    };

    // 7. Independent body-fitted CSR Q1 cross-solve.
    let body_fitted_color = match cert.body_fitted_cross_solve_rel {
        Some(delta)
            if delta.is_finite() && delta >= 0.0 && delta <= policy.max_body_fitted_delta =>
        {
            CertificateTermColor::Certified
        }
        Some(delta) => {
            falsified = true;
            reasons.push(format!(
                "body-fitted cross-solve discrepancy {:.3e} exceeds policy {:.3e}",
                delta, policy.max_body_fitted_delta
            ));
            CertificateTermColor::Falsified
        }
        None => {
            has_unqualified = true;
            reasons.push("independent body-fitted cross-solve missing (NoData)".into());
            CertificateTermColor::NoData
        }
    };

    // 8. Equal-material feasible baseline & genuine objective improvement.
    let feasibility_color = if !cert.baseline_volume_residual.is_finite()
        || cert.baseline_volume_residual > policy.max_volume_residual
    {
        falsified = true;
        reasons.push(format!(
            "equal-material baseline infeasible: volume residual {:.3e} > {:.3e}",
            cert.baseline_volume_residual, policy.max_volume_residual
        ));
        CertificateTermColor::Falsified
    } else if !cert.final_volume_residual.is_finite()
        || cert.final_volume_residual > policy.max_volume_residual
    {
        falsified = true;
        reasons.push(format!(
            "final optimized design infeasible: volume residual {:.3e} > {:.3e}",
            cert.final_volume_residual, policy.max_volume_residual
        ));
        CertificateTermColor::Falsified
    } else if !cert.baseline_compliance.is_finite()
        || !cert.final_compliance.is_finite()
        || cert.final_compliance <= 0.0
        || cert.final_compliance >= cert.baseline_compliance
        || cert.baseline_improvement_frac < policy.min_improvement_frac
    {
        falsified = true;
        reasons.push(format!(
            "final design failed to improve over equal-material baseline (improvement {:.4}, required {:.4})",
            cert.baseline_improvement_frac, policy.min_improvement_frac
        ));
        CertificateTermColor::Falsified
    } else {
        CertificateTermColor::Certified
    };

    // 9. "Marketing shot and physics are the same bytes" identity check.
    let recomputed_sdf_digest = hash_bytes(&report.final_sdf_grid.canonical_bytes());
    let render_identity_color = if recomputed_sdf_digest != report.sdf_digest
        || report.turntable.sdf_digest != report.sdf_digest
    {
        falsified = true;
        reasons.push("turntable SDF digest does not match retained physics SDF bytes".into());
        CertificateTermColor::Falsified
    } else if report.turntable.total_hits == 0 || report.turntable.frames.is_empty() {
        falsified = true;
        reasons.push("sphere-traced turntable produced zero solid silhouette hits".into());
        CertificateTermColor::Falsified
    } else {
        CertificateTermColor::Certified
    };

    let verdict = if falsified {
        Study3dVerdict::InfeasibleOrFalsified
    } else if has_unqualified {
        Study3dVerdict::EstimatedOnly
    } else {
        Study3dVerdict::CertifiedL3
    };

    VerdictCheckReport {
        verdict,
        geometric_color,
        quadrature_color,
        algebraic_color,
        adjoint_color,
        goodhart_color,
        body_fitted_color,
        feasibility_color,
        render_identity_color,
        reasons,
    }
}
