//! Robust glossy/transmissive path transport: unbiased Russian roulette,
//! bounce-level finite guards, and explicitly labeled biased firefly display
//! derivatives (bead `frankensim-h7xu5.4.5`).
//!
//! # Guarantees & Boundaries
//! - Legacy entry points (`render`, `render_range`, `render_cinematic`, etc.)
//!   retain fixed-depth traversal and bit-frozen random streams.
//! - [`RussianRouletteConfig`] draws from a dedicated Philox counter domain
//!   ([`RUSSIAN_ROULETTE_SAMPLE_DOMAIN_V1`]) indexed by `(pixel, sample, depth,
//!   branch_tag)` so it is strictly independent of all BSDF/light/wavelength
//!   draws and preserves exact Veach MIS unbiasedness (`w_nee + w_bsdf == 1`).
//! - Survival probabilities optionally apply dielectric radiance-scaling
//!   compensation (`(eta_current / eta_initial)^2`, PBRT 4e §14.4.2) so paths
//!   inside high-IOR glass are not prematurely terminated before exiting.
//! - [`FireflyMitigationConfig`] NEVER modifies [`RobustRenderOutput::raw_master`].
//!   Clamping is emitted solely into [`FireflyDisplayDerivative`] carrying a
//!   non-removable bias provenance record, a distinct domain-separated content
//!   digest, clamped sample counts, and exact discarded XYZ energy.

use super::*;

/// Bit-affecting semantic version of the robust transport path.
pub const ROBUST_TRANSPORT_SEMANTICS_VERSION: u32 = 1;

/// Domain tag for raw master film content digests.
pub const RAW_MASTER_DIGEST_DOMAIN: &str = "org.frankensim.render.raw-master-film.v1";

/// Distinct domain tag for biased firefly display derivative digests so raw
/// master and display-derivative digests can never collide even when zero
/// samples exceed the ceiling.
pub const FIREFLY_DERIVATIVE_DIGEST_DOMAIN: &str =
    "org.frankensim.render.firefly-display-derivative.v1";

/// Dedicated Philox counter domain for deterministic Russian roulette draws
/// (`"rrou"`). Disjoint from `PathRng`, Sobol QMC, lens, diffraction, and
/// moving-thermal streams.
const RUSSIAN_ROULETTE_SAMPLE_DOMAIN_V1: u32 = 0x7272_6f75;

/// Typed fail-closed errors for robust transport admission and execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RobustTransportError {
    /// Russian roulette `min_depth` must be at least 1 so primary camera rays
    /// are never terminated before hitting the first surface.
    InvalidMinDepth,
    /// Survival probability bounds must be finite with `0 < min <= max <= 1`.
    InvalidSurvivalProbability,
    /// Firefly luminance ceiling must be finite and strictly positive.
    InvalidFireflyCeiling,
    /// A path produced non-finite or negative throughput/radiance at `depth`.
    NonFiniteTransport {
        /// Bounce depth at which the invalid state was caught.
        depth: u32,
    },
    /// Accumulator configuration did not match the progressive render call.
    AccumulatorConfigMismatch,
    /// Underlying spectral path tracer refusal.
    Tracer(TracerError),
}

impl core::fmt::Display for RobustTransportError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidMinDepth => {
                f.write_str("Russian roulette min_depth must be at least 1")
            }
            Self::InvalidSurvivalProbability => f.write_str(
                "Russian roulette survival probability bounds must satisfy 0 < min <= max <= 1",
            ),
            Self::InvalidFireflyCeiling => {
                f.write_str("firefly luminance ceiling must be finite and strictly positive")
            }
            Self::NonFiniteTransport { depth } => {
                write!(f, "non-finite or negative path transport state at depth {depth}")
            }
            Self::AccumulatorConfigMismatch => {
                f.write_str("robust film accumulator config does not match render call")
            }
            Self::Tracer(err) => write!(f, "{err}"),
        }
    }
}

impl core::error::Error for RobustTransportError {}

impl From<TracerError> for RobustTransportError {
    fn from(value: TracerError) -> Self {
        Self::Tracer(value)
    }
}

/// Validated unbiased Russian roulette termination policy.
///
/// For every continuation bounce at `depth >= min_depth`, a deterministic coin
/// flip with survival probability `p` in `[min_survival_probability,
/// max_survival_probability]` either terminates the path (`u >= p`) or divides
/// every spectral lane of `throughput` by `p` (`u < p`). Because `p` depends
/// solely on the incoming throughput and active medium index (independent of
/// all future draws), the estimator expectation is mathematically unchanged.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RussianRouletteConfig {
    min_depth: u32,
    min_survival_probability: f64,
    max_survival_probability: f64,
    eta_scale_compensation: bool,
}

impl RussianRouletteConfig {
    /// Construct and validate a Russian roulette configuration.
    pub fn try_new(
        min_depth: u32,
        min_survival_probability: f64,
        max_survival_probability: f64,
        eta_scale_compensation: bool,
    ) -> Result<Self, RobustTransportError> {
        if min_depth < 1 {
            return Err(RobustTransportError::InvalidMinDepth);
        }
        if !min_survival_probability.is_finite()
            || !max_survival_probability.is_finite()
            || min_survival_probability <= 0.0
            || max_survival_probability > 1.0
            || min_survival_probability > max_survival_probability
        {
            return Err(RobustTransportError::InvalidSurvivalProbability);
        }
        Ok(Self {
            min_depth,
            min_survival_probability,
            max_survival_probability,
            eta_scale_compensation,
        })
    }

    /// Standard PBRT-style unbiased roulette (`min_depth = 3`, survival in
    /// `[0.05, 0.95]`, dielectric `eta^2` scale compensation enabled).
    #[must_use]
    pub const fn standard() -> Self {
        Self {
            min_depth: 3,
            min_survival_probability: 0.05,
            max_survival_probability: 0.95,
            eta_scale_compensation: true,
        }
    }

    /// Minimum bounce depth (`>= 1`) at which roulette activates.
    #[must_use]
    pub const fn min_depth(self) -> u32 {
        self.min_depth
    }

    /// Lower survival-probability clamp (prevents extreme `1/p` variance spikes).
    #[must_use]
    pub const fn min_survival_probability(self) -> f64 {
        self.min_survival_probability
    }

    /// Upper survival-probability cap (`<= 1.0`).
    #[must_use]
    pub const fn max_survival_probability(self) -> f64 {
        self.max_survival_probability
    }

    /// Whether survival probability compensates for dielectric radiance scaling.
    #[must_use]
    pub const fn eta_scale_compensation(self) -> bool {
        self.eta_scale_compensation
    }

    /// Compute the deterministic survival probability for an effective peak
    /// throughput value. Returns `0.0` iff `effective_throughput <= 0.0`.
    #[must_use]
    pub fn survival_probability(self, effective_throughput: f64) -> f64 {
        if !effective_throughput.is_finite() || effective_throughput <= 0.0 {
            0.0
        } else {
            effective_throughput
                .clamp(self.min_survival_probability, self.max_survival_probability)
        }
    }
}

/// Validated **explicitly biased** firefly clamping configuration for display
/// derivatives only.
///
/// Applying this policy NEVER mutates [`RobustRenderOutput::raw_master`]; it
/// produces a separate [`FireflyDisplayDerivative`] carrying explicit bias
/// provenance and discarded energy accounting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FireflyMitigationConfig {
    max_sample_luminance: f64,
    indirect_only: bool,
}

impl FireflyMitigationConfig {
    /// Construct and validate a biased firefly clamping policy.
    ///
    /// - `max_sample_luminance`: strictly positive finite CIE `Y` ceiling per
    ///   sample.
    /// - `indirect_only`: when `true`, clamps only indirect bounce luminance
    ///   (`depth >= 2` / indirect NEE) while preserving primary emission and
    ///   direct-lighting luminance; when `false`, clamps total sample luminance.
    pub fn try_new(
        max_sample_luminance: f64,
        indirect_only: bool,
    ) -> Result<Self, RobustTransportError> {
        if !max_sample_luminance.is_finite() || max_sample_luminance <= 0.0 {
            return Err(RobustTransportError::InvalidFireflyCeiling);
        }
        Ok(Self {
            max_sample_luminance,
            indirect_only,
        })
    }

    /// Positive CIE `Y` sample luminance ceiling.
    #[must_use]
    pub const fn max_sample_luminance(self) -> f64 {
        self.max_sample_luminance
    }

    /// Whether clamping is restricted to indirect bounce contributions.
    #[must_use]
    pub const fn indirect_only(self) -> bool {
        self.indirect_only
    }

    /// Apply chromaticity-preserving luminance clamping to one traced sample.
    /// Returns `(mitigated_xyz, was_clamped, raw_target_luminance)`.
    pub(super) fn mitigate_sample(self, sample: &PathTraceSample) -> ([f64; 3], bool, f64) {
        if self.indirect_only
            && let Some(split) = sample.contribution_split
        {
            let target = split.indirect_xyz;
            let lum = target[1].max(0.0);
            if lum > self.max_sample_luminance {
                let scale = self.max_sample_luminance / lum;
                let reduction = 1.0 - scale;
                let mitigated = [
                    sample.xyz[0] - target[0] * reduction,
                    sample.xyz[1] - target[1] * reduction,
                    sample.xyz[2] - target[2] * reduction,
                ];
                return (mitigated, true, lum);
            }
            return (sample.xyz, false, lum);
        }

        let lum = sample.xyz[1].max(0.0);
        if lum > self.max_sample_luminance {
            let scale = self.max_sample_luminance / lum;
            let mitigated = [
                sample.xyz[0] * scale,
                sample.xyz[1] * scale,
                sample.xyz[2] * scale,
            ];
            (mitigated, true, lum)
        } else {
            (sample.xyz, false, lum)
        }
    }
}

/// Opt-in configuration for robust glossy/transmissive path transport.
///
/// [`RobustTransportConfig::default`] disables both Russian roulette and
/// firefly display derivatives, matching legacy [`render`] bit-for-bit.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RobustTransportConfig {
    /// Optional unbiased Russian roulette configuration.
    pub roulette: Option<RussianRouletteConfig>,
    /// Optional **explicitly biased** display-only firefly mitigation policy.
    /// Never modifies `raw_master`.
    pub firefly_display_mitigation: Option<FireflyMitigationConfig>,
}

/// Deterministic execution diagnostics emitted by robust transport runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RobustTransportDiagnostics {
    /// Number of primary pixel samples traced.
    pub total_paths: u64,
    /// Total surface/volume bounce steps executed (across all branches).
    pub total_bounces_traced: u64,
    /// Maximum bounce depth reached (`1..=max_depth`).
    pub max_depth_reached: u32,
    /// Number of Russian roulette decisions evaluated.
    pub roulette_evaluations: u64,
    /// Number of paths terminated by Russian roulette.
    pub roulette_terminations: u64,
    /// Number of paths surviving Russian roulette (with `1/p` compensation).
    pub roulette_survivals: u64,
    /// Number of zero-throughput continuations short-circuited cleanly.
    pub zero_throughput_terminations: u64,
}

/// Non-removable bias provenance record attached to every
/// [`FireflyDisplayDerivative`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FireflyDerivativeProvenance {
    /// Always `true`: marks this derivative as explicitly biased.
    pub is_biased_display_derivative: bool,
    /// Always `true`: forbids treating this buffer as unbiased radiometry.
    pub not_valid_for_physical_radiometry: bool,
    /// Semantic version of the robust transport & clamping convention.
    pub semantics_version: u32,
    /// Clamping configuration that generated this derivative.
    pub config: FireflyMitigationConfig,
    /// Content digest of the paired unbiased raw master film.
    pub raw_master_digest: ContentHash,
    /// Domain-separated content digest of this biased derivative film.
    pub derivative_digest: ContentHash,
    /// Exact count of individual samples whose luminance was clamped.
    pub clamped_samples: u64,
    /// Exact cumulative raw XYZ energy removed by clamping (`raw - derivative`).
    pub clamped_energy_delta_xyz: [f64; 3],
    /// Maximum raw sample target luminance observed across all samples.
    pub max_raw_sample_luminance: f64,
}

/// Explicitly biased firefly-clamped display derivative.
///
/// The inner [`Film`] is private to prevent silent substitution into raw
/// radiometric pipelines; callers inspect it explicitly via [`Self::film`] and
/// [`Self::provenance`].
#[derive(Debug, Clone, PartialEq)]
pub struct FireflyDisplayDerivative {
    film: Film,
    provenance: FireflyDerivativeProvenance,
}

impl FireflyDisplayDerivative {
    /// Borrow the biased display film buffer.
    #[must_use]
    pub const fn film(&self) -> &Film {
        &self.film
    }

    /// Non-removable provenance and energy-loss accounting.
    #[must_use]
    pub const fn provenance(&self) -> &FireflyDerivativeProvenance {
        &self.provenance
    }

    /// Convert the display derivative to linear sRGB planes.
    #[must_use]
    pub fn to_linear_srgb(&self) -> [Vec<f32>; 3] {
        self.film.to_linear_srgb()
    }
}

/// Complete output of a robust transport render: always includes the unbiased
/// [`Self::raw_master`], optional biased [`Self::firefly_display_derivative`],
/// and exact transport diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct RobustRenderOutput {
    /// Pure, unclamped, unbiased Monte-Carlo master film.
    pub raw_master: Film,
    /// Domain-separated BLAKE3 digest of `raw_master`.
    pub raw_master_digest: ContentHash,
    /// Exact bounce and Russian roulette counters.
    pub diagnostics: RobustTransportDiagnostics,
    /// Optional explicitly labeled biased firefly display derivative.
    pub firefly_display_derivative: Option<FireflyDisplayDerivative>,
}

/// Progressive, transactional accumulator for [`render_robust_range`].
#[derive(Debug, Clone, PartialEq)]
pub struct RobustFilmAccumulator {
    config: RobustTransportConfig,
    raw_master: Film,
    firefly_film: Option<Film>,
    clamped_samples: u64,
    clamped_energy_delta_xyz: [f64; 3],
    max_raw_sample_luminance: f64,
    diagnostics: RobustTransportDiagnostics,
}

impl RobustFilmAccumulator {
    /// Create an empty progressive accumulator for the given dimensions and
    /// validated [`RobustTransportConfig`].
    pub fn try_new(
        width: u32,
        height: u32,
        config: RobustTransportConfig,
    ) -> Result<Self, RobustTransportError> {
        let raw_master = Film::try_new(width, height)?;
        let firefly_film = if config.firefly_display_mitigation.is_some() {
            Some(Film::try_new(width, height)?)
        } else {
            None
        };
        Ok(Self {
            config,
            raw_master,
            firefly_film,
            clamped_samples: 0,
            clamped_energy_delta_xyz: [0.0; 3],
            max_raw_sample_luminance: 0.0,
            diagnostics: RobustTransportDiagnostics::default(),
        })
    }

    /// Borrow the unbiased raw master film accumulated so far.
    #[must_use]
    pub const fn raw_master(&self) -> &Film {
        &self.raw_master
    }

    /// Borrow current diagnostics.
    #[must_use]
    pub const fn diagnostics(&self) -> &RobustTransportDiagnostics {
        &self.diagnostics
    }

    /// Finalize into a [`RobustRenderOutput`] with domain-separated digests and
    /// non-removable bias provenance (when firefly mitigation was enabled).
    #[must_use]
    pub fn finish(self) -> RobustRenderOutput {
        let raw_master_digest = digest_film(RAW_MASTER_DIGEST_DOMAIN, &self.raw_master);
        let firefly_display_derivative =
            match (self.firefly_film, self.config.firefly_display_mitigation) {
                (Some(film), Some(cfg)) => {
                    let derivative_digest =
                        digest_firefly_derivative(&film, raw_master_digest, cfg);
                    Some(FireflyDisplayDerivative {
                        film,
                        provenance: FireflyDerivativeProvenance {
                            is_biased_display_derivative: true,
                            not_valid_for_physical_radiometry: true,
                            semantics_version: ROBUST_TRANSPORT_SEMANTICS_VERSION,
                            config: cfg,
                            raw_master_digest,
                            derivative_digest,
                            clamped_samples: self.clamped_samples,
                            clamped_energy_delta_xyz: self.clamped_energy_delta_xyz,
                            max_raw_sample_luminance: self.max_raw_sample_luminance,
                        },
                    })
                }
                _ => None,
            };
        RobustRenderOutput {
            raw_master: self.raw_master,
            raw_master_digest,
            diagnostics: self.diagnostics,
            firefly_display_derivative,
        }
    }
}

/// Internal runtime state threaded into `trace_path_with_regions` when robust
/// transport is active. Unused (`None`) by all legacy entry points.
pub(super) struct RouletteRuntime<'a> {
    pub(super) config: Option<RussianRouletteConfig>,
    pub(super) diagnostics: &'a mut RobustTransportDiagnostics,
    pub(super) initial_ior: Option<[f64; PACKET]>,
    pub(super) non_finite_depth: Option<u32>,
}

/// Collision-free branch tag evolution for smooth/dispersive dielectric splits.
#[inline]
pub(super) const fn next_rr_branch_tag(parent: u32, code: u32) -> u32 {
    parent.wrapping_mul(7).wrapping_add(code)
}

/// Deterministic Russian roulette uniform draw in `[0, 1)` under the dedicated
/// [`RUSSIAN_ROULETTE_SAMPLE_DOMAIN_V1`] Philox counter domain.
#[inline]
pub(super) fn draw_roulette_u(
    key: [u32; 2],
    pixel: u32,
    sample: u32,
    depth: u32,
    branch_tag: u32,
) -> f64 {
    let tag_depth = ((branch_tag & 0xffff) << 16) | (depth & 0xffff);
    let bits = philox4x32_10(
        [pixel, sample, RUSSIAN_ROULETTE_SAMPLE_DOMAIN_V1, tag_depth],
        key,
    );
    u32_unit(bits[0])
}

/// Compute domain-separated BLAKE3 digest over a [`Film`]'s exact dimensions,
/// sample count, and IEEE-754 `f64` XYZ bits.
#[must_use]
pub fn digest_film(domain: &str, film: &Film) -> ContentHash {
    let mut hasher = DomainHasher::new(domain);
    hasher.update(&ROBUST_TRANSPORT_SEMANTICS_VERSION.to_le_bytes());
    hasher.update(&film.width.to_le_bytes());
    hasher.update(&film.height.to_le_bytes());
    hasher.update(&film.spp_done.to_le_bytes());
    for pixel in &film.xyz {
        for &ch in pixel {
            let bits = if ch == 0.0 { 0.0_f64.to_bits() } else { ch.to_bits() };
            hasher.update(&bits.to_le_bytes());
        }
    }
    hasher.finalize()
}

fn digest_firefly_derivative(
    film: &Film,
    raw_master_digest: ContentHash,
    cfg: FireflyMitigationConfig,
) -> ContentHash {
    let mut hasher = DomainHasher::new(FIREFLY_DERIVATIVE_DIGEST_DOMAIN);
    hasher.update(&ROBUST_TRANSPORT_SEMANTICS_VERSION.to_le_bytes());
    hasher.update(raw_master_digest.as_bytes());
    hasher.update(&cfg.max_sample_luminance.to_bits().to_le_bytes());
    hasher.update(&[u8::from(cfg.indirect_only), 1]);
    hasher.update(&film.width.to_le_bytes());
    hasher.update(&film.height.to_le_bytes());
    hasher.update(&film.spp_done.to_le_bytes());
    for pixel in &film.xyz {
        for &ch in pixel {
            let bits = if ch == 0.0 { 0.0_f64.to_bits() } else { ch.to_bits() };
            hasher.update(&bits.to_le_bytes());
        }
    }
    hasher.finalize()
}

/// Render samples `[from, to)` into a [`RobustFilmAccumulator`] with full
/// transactional cancellation and replay guarantees.
pub fn render_robust_range(
    scene: &Scene,
    cx: &Cx<'_>,
    settings: &Settings,
    config: RobustTransportConfig,
    accumulator: &mut RobustFilmAccumulator,
    from: u32,
    to: u32,
) -> Result<(), RobustTransportError> {
    if accumulator.config != config {
        return Err(RobustTransportError::AccumulatorConfigMismatch);
    }
    let (lighting, requested_mode) = preflight_render_with_medium_emission(
        scene,
        cx,
        settings,
        Some(&accumulator.raw_master),
        from,
        to,
        None,
        CameraPath::Legacy,
        false,
    )?;
    if let Some(firefly_film) = &accumulator.firefly_film {
        if firefly_film.width != settings.width
            || firefly_film.height != settings.height
            || firefly_film.spp_done != from
            || firefly_film.xyz.len() != accumulator.raw_master.xyz.len()
        {
            return Err(RobustTransportError::Tracer(TracerError::InvalidInput));
        }
        validate_film_time_mode(firefly_film, requested_mode)?;
    }
    cx.checkpoint().map_err(TracerError::from)?;
    if to == from {
        return Ok(());
    }

    let key = [(settings.seed & 0xffff_ffff) as u32, (settings.seed >> 32) as u32];
    let sobol = pixel_sobol(settings.sampler, settings.seed);
    let path_sobol = path_sobol(settings.sampler);
    let kn = 1.0 / y_integral();
    let capture_primary = config
        .firefly_display_mitigation
        .is_some_and(FireflyMitigationConfig::indirect_only);

    // Transactional staging: cancellation or failure leaves `accumulator`
    // bit-for-bit untouched.
    let mut staged_raw = Vec::new();
    staged_raw
        .try_reserve_exact(accumulator.raw_master.xyz.len())
        .map_err(|_| TracerError::InvalidInput)?;
    for chunk in accumulator.raw_master.xyz.chunks(4096) {
        cx.checkpoint().map_err(TracerError::from)?;
        staged_raw.extend_from_slice(chunk);
    }
    let mut staged_firefly = match &accumulator.firefly_film {
        Some(film) => {
            let mut buf = Vec::new();
            buf.try_reserve_exact(film.xyz.len())
                .map_err(|_| TracerError::InvalidInput)?;
            for chunk in film.xyz.chunks(4096) {
                cx.checkpoint().map_err(TracerError::from)?;
                buf.extend_from_slice(chunk);
            }
            Some(buf)
        }
        None => None,
    };
    let mut staged_diag = accumulator.diagnostics;
    let mut staged_clamped_samples = accumulator.clamped_samples;
    let mut staged_clamped_delta = accumulator.clamped_energy_delta_xyz;
    let mut staged_max_lum = accumulator.max_raw_sample_luminance;

    let render_cx = cx.with_stream_seed(settings.seed);
    for py in 0..settings.height {
        cx.checkpoint().map_err(TracerError::from)?;
        for px in 0..settings.width {
            let pixel = py * settings.width + px;
            let raw_slot = &mut staged_raw[pixel as usize];
            for sample in from..to {
                cx.checkpoint().map_err(TracerError::from)?;
                let (jx, jy, ul) = pixel_dims(settings, sobol.as_ref(), key, pixel, sample)?;
                staged_diag.total_paths += 1;
                let mut rr_runtime = RouletteRuntime {
                    config: config.roulette,
                    diagnostics: &mut staged_diag,
                    initial_ior: None,
                    non_finite_depth: None,
                };
                let trace_result = trace_path_with_regions(
                    scene,
                    &lighting,
                    &render_cx,
                    settings,
                    kn,
                    pixel,
                    sample,
                    jx,
                    jy,
                    ul,
                    None,
                    CameraPath::Legacy,
                    capture_primary,
                    path_sobol.as_ref(),
                    None,
                    #[cfg(feature = "volumes")]
                    None,
                    #[cfg(feature = "photometry")]
                    None,
                    #[cfg(feature = "volumes")]
                    None,
                    Some(&mut rr_runtime),
                );
                let traced = match trace_result {
                    Ok(value) => value,
                    Err(err) => {
                        if let Some(depth) = rr_runtime.non_finite_depth {
                            return Err(RobustTransportError::NonFiniteTransport { depth });
                        }
                        return Err(RobustTransportError::Tracer(err));
                    }
                };
                if traced.xyz.iter().any(|ch| !ch.is_finite()) {
                    return Err(RobustTransportError::NonFiniteTransport {
                        depth: settings.max_depth,
                    });
                }
                raw_slot[0] += traced.xyz[0];
                raw_slot[1] += traced.xyz[1];
                raw_slot[2] += traced.xyz[2];
                if raw_slot.iter().any(|ch| !ch.is_finite()) {
                    return Err(RobustTransportError::NonFiniteTransport {
                        depth: settings.max_depth,
                    });
                }

                if let (Some(ff_cfg), Some(ff_buf)) =
                    (config.firefly_display_mitigation, staged_firefly.as_mut())
                {
                    let (mitigated, clamped, raw_lum) = ff_cfg.mitigate_sample(&traced);
                    if raw_lum > staged_max_lum {
                        staged_max_lum = raw_lum;
                    }
                    if clamped {
                        staged_clamped_samples += 1;
                        staged_clamped_delta[0] += traced.xyz[0] - mitigated[0];
                        staged_clamped_delta[1] += traced.xyz[1] - mitigated[1];
                        staged_clamped_delta[2] += traced.xyz[2] - mitigated[2];
                    }
                    let ff_slot = &mut ff_buf[pixel as usize];
                    ff_slot[0] += mitigated[0];
                    ff_slot[1] += mitigated[1];
                    ff_slot[2] += mitigated[2];
                }
            }
        }
    }

    cx.checkpoint().map_err(TracerError::from)?;
    accumulator.raw_master.xyz = staged_raw;
    accumulator.raw_master.spp_done = to;
    if accumulator.raw_master.time_mode == FilmTimeMode::Uninitialized {
        accumulator.raw_master.time_mode = requested_mode;
    }
    if let (Some(ff_film), Some(ff_buf)) = (accumulator.firefly_film.as_mut(), staged_firefly) {
        ff_film.xyz = ff_buf;
        ff_film.spp_done = to;
        if ff_film.time_mode == FilmTimeMode::Uninitialized {
            ff_film.time_mode = requested_mode;
        }
    }
    accumulator.diagnostics = staged_diag;
    accumulator.clamped_samples = staged_clamped_samples;
    accumulator.clamped_energy_delta_xyz = staged_clamped_delta;
    accumulator.max_raw_sample_luminance = staged_max_lum;
    Ok(())
}

/// One-shot robust transport render producing [`RobustRenderOutput`].
pub fn render_robust(
    scene: &Scene,
    cx: &Cx<'_>,
    settings: &Settings,
    config: RobustTransportConfig,
) -> Result<RobustRenderOutput, RobustTransportError> {
    let mut acc = RobustFilmAccumulator::try_new(settings.width, settings.height, config)?;
    render_robust_range(scene, cx, settings, config, &mut acc, 0, settings.spp)?;
    Ok(acc.finish())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::{Aperture, PhysicalCamera};
    use crate::dielectric::{BeerLambertAbsorption, CauchyIor};
    use crate::motion::{ShotTimeBounds, ShutterConvention, ShutterDistribution};
    use crate::spectral::lift_rgb;
    use fs_exec::{CancelGate, StreamKey};

    fn with_local_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
        let gate = CancelGate::new();
        let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
        pool.scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 0x524f_4255,
                    kernel_id: 45,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            f(&cx)
        })
    }

    fn box_enclosure_inward(half: f64) -> TriMesh {
        // Closed cube centered at origin with INWARD normals for white-furnace tests.
        let h = half;
        TriMesh::new(
            vec![
                [-h, -h, -h],
                [h, -h, -h],
                [h, h, -h],
                [-h, h, -h],
                [-h, -h, h],
                [h, -h, h],
                [h, h, h],
                [-h, h, h],
            ],
            vec![
                // -Z face (+Z normal)
                [0, 1, 2],
                [0, 2, 3],
                // +Z face (-Z normal)
                [4, 6, 5],
                [4, 7, 6],
                // -Y face (+Y normal)
                [0, 5, 1],
                [0, 4, 5],
                // +Y face (-Y normal)
                [3, 2, 6],
                [3, 6, 7],
                // -X face (+X normal)
                [0, 3, 7],
                [0, 7, 4],
                // +X face (-X normal)
                [1, 5, 6],
                [1, 6, 2],
            ],
        )
    }

    fn closed_slab_outward(x_half: f64, y_half: f64, z_bot: f64, z_top: f64) -> TriMesh {
        TriMesh::new(
            vec![
                [-x_half, -y_half, z_bot],
                [x_half, -y_half, z_bot],
                [x_half, y_half, z_bot],
                [-x_half, y_half, z_bot],
                [-x_half, -y_half, z_top],
                [x_half, -y_half, z_top],
                [x_half, y_half, z_top],
                [-x_half, y_half, z_top],
            ],
            vec![
                [0, 2, 1],
                [0, 3, 2],
                [4, 5, 6],
                [4, 6, 7],
                [0, 1, 5],
                [0, 5, 4],
                [1, 2, 6],
                [1, 6, 5],
                [2, 3, 7],
                [2, 7, 6],
                [3, 0, 4],
                [3, 4, 7],
            ],
        )
    }

    fn plane_quad(half: f64, z: f64, normal_up: bool) -> TriMesh {
        let tris = if normal_up {
            vec![[0, 1, 2], [0, 2, 3]]
        } else {
            vec![[0, 2, 1], [0, 3, 2]]
        };
        TriMesh::new(
            vec![
                [-half, -half, z],
                [half, -half, z],
                [half, half, z],
                [-half, half, z],
            ],
            tris,
        )
    }

    fn instanced(mesh: TriMesh, object_id: u64) -> Shape {
        let geom_id = fs_blake3::hash_domain(
            "org.frankensim.fs-render.test.robust-transport.geom.v1",
            &object_id.to_le_bytes(),
        );
        Shape::Instance(
            GeometryInstance::try_new(
                object_id,
                geom_id,
                SharedGeometry::mesh(mesh),
                RigidTransform::identity(),
            )
            .expect("valid rigid instance"),
        )
    }

    fn mean_and_stderr(values: &[f64]) -> (f64, f64) {
        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        let var = values
            .iter()
            .map(|v| {
                let d = *v - mean;
                d * d
            })
            .sum::<f64>()
            / (n - 1.0);
        (mean, (var / n).sqrt())
    }

    /// 1. White furnace unbiasedness under Russian roulette (Lambertian + GGX):
    /// verifies zero systematic energy drift against fixed-depth oracle while
    /// materially reducing traced bounces.
    #[test]
    fn furnace_white_russian_roulette_unbiased_and_reduces_bounces() {
        with_local_cx(|cx| {
            let rho = 0.72;
            let wall_spec = lift_rgb([rho, rho, rho]);
            let emit_spec = lift_rgb([1.0, 1.0, 1.0]);
            let scene = Scene {
                primitives: vec![Primitive {
                    shape: Shape::Mesh(box_enclosure_inward(4.0)),
                    material: Material::Lambertian {
                        reflectance: wall_spec,
                    },
                    emission: Some((emit_spec, 1.0)),
                }],
                lights: Vec::new(),
                environment: None,
                camera: Camera {
                    eye: Point3::new(0.0, 0.0, 0.0),
                    forward: Vec3::new(0.0, 0.0, -1.0),
                    up: Vec3::new(0.0, 1.0, 0.0),
                    half_tan: 0.4,
                },
            };

            let max_depth = 10_u32;
            let rr_cfg = RobustTransportConfig {
                roulette: Some(RussianRouletteConfig::try_new(2, 0.05, 0.85, true).unwrap()),
                firefly_display_mitigation: None,
            };
            let fixed_cfg = RobustTransportConfig::default();

            let mut fixed_y = Vec::new();
            let mut rr_y = Vec::new();
            let mut fixed_bounces = 0_u64;
            let mut rr_bounces = 0_u64;
            let mut rr_terms = 0_u64;

            for trial in 0..24_u64 {
                let settings = Settings {
                    width: 2,
                    height: 2,
                    spp: 64,
                    max_depth,
                    sampler: Sampler::Iid,
                    strategy: DirectStrategy::BsdfOnly,
                    seed: 1000 + trial,
                };
                let out_fixed = render_robust(&scene, cx, &settings, fixed_cfg).unwrap();
                let out_rr = render_robust(&scene, cx, &settings, rr_cfg).unwrap();

                let n_pix = (settings.width * settings.height) as f64;
                let inv = 1.0 / (n_pix * f64::from(settings.spp));
                fixed_y.push(out_fixed.raw_master.xyz.iter().map(|c| c[1]).sum::<f64>() * inv);
                rr_y.push(out_rr.raw_master.xyz.iter().map(|c| c[1]).sum::<f64>() * inv);
                fixed_bounces += out_fixed.diagnostics.total_bounces_traced;
                rr_bounces += out_rr.diagnostics.total_bounces_traced;
                rr_terms += out_rr.diagnostics.roulette_terminations;
            }

            let (mean_fixed, se_fixed) = mean_and_stderr(&fixed_y);
            let (mean_rr, se_rr) = mean_and_stderr(&rr_y);
            let combined_se = (se_fixed * se_fixed + se_rr * se_rr).sqrt();
            let z_score = (mean_rr - mean_fixed).abs() / combined_se.max(1.0e-12);
            eprintln!(
                "FURNACE_RR_AUDIT mean_fixed={mean_fixed:.6} se_fixed={se_fixed:.6} \
                 mean_rr={mean_rr:.6} se_rr={se_rr:.6} z={z_score:.3} \
                 fixed_bounces={fixed_bounces} rr_bounces={rr_bounces} rr_terms={rr_terms}"
            );
            assert!(rr_terms > 0, "Russian roulette must actively terminate paths");
            assert!(
                rr_bounces < fixed_bounces / 2,
                "Russian roulette must cut bounce work materially: rr={rr_bounces} vs fixed={fixed_bounces}"
            );
            assert!(
                z_score < 3.0,
                "Russian roulette furnace mean drifted beyond 3-sigma: fixed={mean_fixed} rr={mean_rr} z={z_score}"
            );
            // Also verify closed-form geometric series sum_{d=0}^{D-1} rho^d.
            let mut analytic = 0.0;
            let mut p = 1.0;
            for _ in 0..max_depth {
                analytic += p;
                p *= rho;
            }
            assert!(
                (mean_fixed - analytic).abs() < 0.03 * analytic,
                "fixed furnace mean {mean_fixed} diverged from analytic {analytic}"
            );
            assert!(
                (mean_rr - analytic).abs() < 0.04 * analytic,
                "RR furnace mean {mean_rr} diverged from analytic {analytic}"
            );
        });
    }

    /// 2. Roughness extremes & grazing-angle VNDF / rough-dielectric robustness:
    /// covers `alpha` from `1e-4` to `1.0` and grazing cosines down to `1e-3`.
    #[test]
    fn vndf_and_rough_dielectric_extremes_stay_finite_and_normalized() {
        let n = Vec3::new(0.0, 0.0, 1.0);
        let alphas = [1.0e-4, 1.0e-3, 1.0e-2, 0.1, 0.5, 1.0];
        let cosines = [1.0e-3, 1.0e-2, 0.1, 0.5, 1.0];
        let samples = [(0.01, 0.03), (0.37, 0.61), (0.89, 0.17), (0.999, 0.999)];
        let glass = DielectricGlass::representative_crown();

        for &alpha in &alphas {
            let cond_surface = ConductorSurface::try_rough(alpha).unwrap();
            let cond_mat = Material::Conductor {
                optics: ConductorOptics::representative_stainless_steel(),
                surface: cond_surface,
            };
            let diel_surface = DielectricSurface::try_rough(alpha).unwrap();
            for &cos_o in &cosines {
                let sin_o = (1.0_f64 - cos_o * cos_o).max(0.0).sqrt();
                let wo = Vec3::new(sin_o, 0.0, cos_o);
                for &(u1, u2) in &samples {
                    if let Some((wi, pdf)) = bsdf_sample(&cond_mat, n, wo, u1, u2, None) {
                        assert!(wi.x.is_finite() && wi.y.is_finite() && wi.z.is_finite());
                        assert!((wi.norm() - 1.0).abs() < 1.0e-11);
                        assert!(pdf.is_finite() && pdf > 0.0);
                        let eval_pdf = bsdf_pdf(&cond_mat, n, wo, wi, None);
                        assert!(eval_pdf.is_finite() && eval_pdf > 0.0);
                        assert!(
                            (pdf / eval_pdf - 1.0).abs() < 1.0e-6,
                            "conductor VNDF PDF mismatch at alpha={alpha} cos_o={cos_o}: {pdf} vs {eval_pdf}"
                        );
                        let f = opaque_bsdf_eval(&cond_mat, n, wo, wi, 550.0, None, None).unwrap();
                        let weight = f * n.dot(wi).max(0.0) / pdf;
                        assert!(
                            weight.is_finite() && weight >= 0.0 && weight <= 1.000_001,
                            "conductor weight out of passive bounds at alpha={alpha} cos_o={cos_o}: {weight}"
                        );
                    }

                    // Rough dielectric reflection + transmission extremes.
                    let _ = diel_surface;
                    for event_u in [0.02, 0.5, 0.98] {
                        let eta_i = 1.0;
                        let eta_t = glass.ior().eval(550.0).unwrap();
                        if let Some(sampled) = sample_rough_dielectric(
                            n, wo, eta_i, eta_t, alpha, u1, u2, event_u,
                        )
                        .unwrap()
                        {
                            assert!(
                                sampled.direction.x.is_finite()
                                    && sampled.direction.y.is_finite()
                                    && sampled.direction.z.is_finite()
                            );
                            assert!((sampled.direction.norm() - 1.0).abs() < 1.0e-10);
                            assert!(sampled.pdf.is_finite() && sampled.pdf > 0.0);
                            assert!(
                                sampled.radiance_weight.is_finite()
                                    && sampled.radiance_weight >= 0.0
                            );
                            let eval = evaluate_rough_dielectric(
                                n,
                                wo,
                                sampled.direction,
                                eta_i,
                                eta_t,
                                alpha,
                            )
                            .unwrap();
                            assert!(eval.pdf.is_finite() && eval.value.is_finite());
                        }
                    }
                }
            }
        }
    }

    /// 3. Long specular chains: parallel smooth mirrors + double glass slabs on
    /// a glossy conductor base must traverse deep bounce chains with zero
    /// self-intersection artifacts, zero NaNs, and unbiased RR compensation.
    #[test]
    fn long_specular_chains_stay_finite_and_traverse_deep_bounces() {
        with_local_cx(|cx| {
            let white = lift_rgb([1.0, 1.0, 1.0]);
            let glass = DielectricGlass::new(
                CauchyIor::try_constant(1.52).unwrap(),
                BeerLambertAbsorption::try_constant(0.0).unwrap(),
                GlassProvenance::Custom,
            );
            let scene = Scene {
                primitives: vec![
                    // Glossy metal base at z = -1.0
                    Primitive {
                        shape: Shape::Mesh(plane_quad(4.0, -1.0, true)),
                        material: Material::Conductor {
                            optics: ConductorOptics::representative_stainless_steel(),
                            surface: ConductorSurface::SMOOTH,
                        },
                        emission: None,
                    },
                    // Smooth glass slab 1 above base
                    Primitive {
                        shape: instanced(closed_slab_outward(3.0, 3.0, -0.6, -0.35), 101),
                        material: Material::Dielectric {
                            glass,
                            surface: DielectricSurface::SMOOTH,
                        },
                        emission: None,
                    },
                    // Smooth glass slab 2 above slab 1
                    Primitive {
                        shape: instanced(closed_slab_outward(3.0, 3.0, -0.15, 0.1), 102),
                        material: Material::Dielectric {
                            glass,
                            surface: DielectricSurface::SMOOTH,
                        },
                        emission: None,
                    },
                    // Overhead area emitter at z = 2.0
                    Primitive {
                        shape: Shape::Mesh(plane_quad(2.0, 2.0, false)),
                        material: Material::Lambertian {
                            reflectance: lift_rgb([0.0, 0.0, 0.0]),
                        },
                        emission: Some((white, 5.0)),
                    },
                ],
                lights: vec![RectLight {
                    corner: Point3::new(-2.0, -2.0, 2.0),
                    edge_u: Vec3::new(4.0, 0.0, 0.0),
                    edge_v: Vec3::new(0.0, 4.0, 0.0),
                    prim: 3,
                    emission: (white, 5.0),
                }],
                environment: None,
                camera: Camera {
                    eye: Point3::new(0.0, -0.25, 1.5),
                    forward: Vec3::new(0.0, 0.1, -0.994_987_437_106_62),
                    up: Vec3::new(0.0, 0.994_987_437_106_62, 0.1),
                    half_tan: 0.25,
                },
            };

            let settings = Settings {
                width: 2,
                height: 2,
                spp: 32,
                max_depth: 18,
                sampler: Sampler::Iid,
                strategy: DirectStrategy::Mis,
                seed: 2026,
            };

            let fixed = render_robust(&scene, cx, &settings, RobustTransportConfig::default())
                .expect("fixed long specular chain must succeed");
            let rr = render_robust(
                &scene,
                cx,
                &settings,
                RobustTransportConfig {
                    roulette: Some(RussianRouletteConfig::standard()),
                    firefly_display_mitigation: None,
                },
            )
            .expect("RR long specular chain must succeed");

            assert!(
                fixed.diagnostics.max_depth_reached >= 10,
                "expected deep specular chain traversal, got max_depth_reached={}",
                fixed.diagnostics.max_depth_reached
            );
            for (label, film) in [("fixed", &fixed.raw_master), ("rr", &rr.raw_master)] {
                let sum_y: f64 = film.xyz.iter().map(|c| c[1]).sum();
                assert!(
                    sum_y.is_finite() && sum_y > 0.0,
                    "{label} long specular chain produced invalid luminance {sum_y}"
                );
                for px in &film.xyz {
                    assert!(px.iter().all(|v| v.is_finite() && *v >= 0.0));
                }
            }
            assert!(
                rr.diagnostics.total_bounces_traced < fixed.diagnostics.total_bounces_traced,
                "RR must prune deep specular bounces: rr={} fixed={}",
                rr.diagnostics.total_bounces_traced,
                fixed.diagnostics.total_bounces_traced
            );
        });
    }

    /// 4. Dielectric `eta^2` scale compensation inside high-IOR glass preserves
    /// unbiasedness while preventing premature termination inside glass.
    #[test]
    fn roulette_eta_scale_compensation_inside_high_ior_glass_is_unbiased() {
        with_local_cx(|cx| {
            let white = lift_rgb([1.0, 1.0, 1.0]);
            let high_ior_glass = DielectricGlass::new(
                CauchyIor::try_constant(2.0).unwrap(),
                BeerLambertAbsorption::try_constant(0.0).unwrap(),
                GlassProvenance::Custom,
            );
            let scene = Scene {
                primitives: vec![
                    Primitive {
                        shape: instanced(closed_slab_outward(3.0, 3.0, -0.4, 0.4), 201),
                        material: Material::Dielectric {
                            glass: high_ior_glass,
                            surface: DielectricSurface::try_rough(0.15).unwrap(),
                        },
                        emission: None,
                    },
                    Primitive {
                        shape: Shape::Mesh(plane_quad(4.0, -1.2, true)),
                        material: Material::Lambertian {
                            reflectance: lift_rgb([0.0, 0.0, 0.0]),
                        },
                        emission: Some((white, 4.0)),
                    },
                ],
                lights: vec![RectLight {
                    corner: Point3::new(-4.0, -4.0, -1.2),
                    edge_u: Vec3::new(8.0, 0.0, 0.0),
                    edge_v: Vec3::new(0.0, 8.0, 0.0),
                    prim: 1,
                    emission: (white, 4.0),
                }],
                environment: None,
                camera: Camera {
                    eye: Point3::new(0.0, 0.0, 1.8),
                    forward: Vec3::new(0.0, 0.0, -1.0),
                    up: Vec3::new(0.0, 1.0, 0.0),
                    half_tan: 0.25,
                },
            };

            let cfg_fixed = RobustTransportConfig::default();
            let cfg_eta = RobustTransportConfig {
                roulette: Some(RussianRouletteConfig::try_new(1, 0.05, 0.95, true).unwrap()),
                firefly_display_mitigation: None,
            };
            let cfg_no_eta = RobustTransportConfig {
                roulette: Some(RussianRouletteConfig::try_new(1, 0.05, 0.95, false).unwrap()),
                firefly_display_mitigation: None,
            };

            let mut y_fixed = Vec::new();
            let mut y_eta = Vec::new();
            let mut y_no_eta = Vec::new();
            let mut terms_eta = 0_u64;
            let mut terms_no_eta = 0_u64;

            for trial in 0..20_u64 {
                let settings = Settings {
                    width: 2,
                    height: 2,
                    spp: 48,
                    max_depth: 8,
                    sampler: Sampler::Iid,
                    strategy: DirectStrategy::BsdfOnly,
                    seed: 5000 + trial,
                };
                let inv = 1.0 / f64::from(settings.width * settings.height * settings.spp);
                let of = render_robust(&scene, cx, &settings, cfg_fixed).unwrap();
                let oe = render_robust(&scene, cx, &settings, cfg_eta).unwrap();
                let on = render_robust(&scene, cx, &settings, cfg_no_eta).unwrap();
                y_fixed.push(of.raw_master.xyz.iter().map(|c| c[1]).sum::<f64>() * inv);
                y_eta.push(oe.raw_master.xyz.iter().map(|c| c[1]).sum::<f64>() * inv);
                y_no_eta.push(on.raw_master.xyz.iter().map(|c| c[1]).sum::<f64>() * inv);
                terms_eta += oe.diagnostics.roulette_terminations;
                terms_no_eta += on.diagnostics.roulette_terminations;
            }

            let (mf, sef) = mean_and_stderr(&y_fixed);
            let (me, see) = mean_and_stderr(&y_eta);
            let (mn, sen) = mean_and_stderr(&y_no_eta);
            let z_eta = (me - mf).abs() / (sef * sef + see * see).sqrt().max(1.0e-12);
            let z_no_eta = (mn - mf).abs() / (sef * sef + sen * sen).sqrt().max(1.0e-12);
            eprintln!(
                "GLASS_ETA_RR_AUDIT fixed={mf:.5}±{sef:.5} eta={me:.5}±{see:.5} (z={z_eta:.2}, terms={terms_eta}) \
                 no_eta={mn:.5}±{sen:.5} (z={z_no_eta:.2}, terms={terms_no_eta})"
            );
            assert!(mf > 0.1, "expected significant transmitted glass energy");
            assert!(z_eta < 3.0, "eta-compensated RR drifted: z={z_eta}");
            assert!(z_no_eta < 3.0, "uncompensated RR drifted: z={z_no_eta}");
            assert!(
                terms_eta <= terms_no_eta,
                "eta^2 compensation should not terminate MORE interior glass paths than uncompensated RR"
            );
        });
    }

    /// 5. Bright caustic fixture convergence & equal-spp variance quantification:
    /// glass slab on a glossy metal base lit by a small bright overhead source.
    /// Compares unidirectional NEE+MIS, unidirectional RR, BDPT, and labeled
    /// firefly display mitigation with 95% confidence intervals.
    #[test]
    fn bright_caustic_fixture_equal_spp_variance_and_ci_audit() {
        with_local_cx(|cx| {
            let white = lift_rgb([1.0, 1.0, 1.0]);
            let glass = DielectricGlass::new(
                CauchyIor::try_constant(1.5).unwrap(),
                BeerLambertAbsorption::try_constant(0.0).unwrap(),
                GlassProvenance::Custom,
            );
            let camera_spec = Camera {
                eye: Point3::new(0.0, -1.6, 1.15),
                forward: unit(Vec3::new(0.0, 1.6, -1.35)),
                up: unit(Vec3::new(0.0, 1.35, 1.6)),
                half_tan: 0.35,
            };
            let scene = Scene {
                primitives: vec![
                    // Glossy conductor base at z = -0.2
                    Primitive {
                        shape: Shape::Mesh(plane_quad(3.0, -0.2, true)),
                        material: Material::Conductor {
                            optics: ConductorOptics::representative_stainless_steel(),
                            surface: ConductorSurface::try_rough(0.18).unwrap(),
                        },
                        emission: None,
                    },
                    // Refractive glass block resting above the glossy base
                    Primitive {
                        shape: instanced(closed_slab_outward(0.6, 0.6, -0.15, 0.25), 301),
                        material: Material::Dielectric {
                            glass,
                            surface: DielectricSurface::try_rough(0.06).unwrap(),
                        },
                        emission: None,
                    },
                    // Small bright overhead area light (caustic generator)
                    Primitive {
                        shape: Shape::Mesh(plane_quad(0.22, 1.8, false)),
                        material: Material::Lambertian {
                            reflectance: lift_rgb([0.0, 0.0, 0.0]),
                        },
                        emission: Some((white, 40.0)),
                    },
                ],
                lights: vec![RectLight {
                    corner: Point3::new(-0.22, -0.22, 1.8),
                    edge_u: Vec3::new(0.44, 0.0, 0.0),
                    edge_v: Vec3::new(0.0, 0.44, 0.0),
                    prim: 2,
                    emission: (white, 40.0),
                }],
                environment: None,
                camera: camera_spec,
            };

            let physical = PhysicalCamera::try_legacy_compatible(
                camera_spec.eye,
                camera_spec.forward,
                camera_spec.up,
                camera_spec.half_tan,
                2.0,
                Aperture::try_circular(0.0).unwrap(),
            )
            .unwrap();
            let anim_cam = AnimatedCamera::try_static(1, 0.0, 1.0, physical).unwrap();
            let shutter = ShutterInterval::resolve(
                0.5,
                0.0,
                ShutterConvention::Centered,
                ShutterDistribution::StratifiedCounterV1 { strata: 4 },
                ShotTimeBounds::try_new(0.0, 1.0).unwrap(),
            )
            .unwrap();

            let cfg_uni = RobustTransportConfig::default();
            let cfg_rr = RobustTransportConfig {
                roulette: Some(RussianRouletteConfig::standard()),
                firefly_display_mitigation: Some(
                    FireflyMitigationConfig::try_new(4.0, true).unwrap(),
                ),
            };

            let mut uni_means = Vec::new();
            let mut rr_means = Vec::new();
            let mut bdpt_means = Vec::new();
            let mut ff_means = Vec::new();
            let mut uni_bounces = 0_u64;
            let mut rr_bounces = 0_u64;
            let mut total_clamped = 0_u64;

            for trial in 0..12_u64 {
                let settings = Settings {
                    width: 4,
                    height: 4,
                    spp: 16,
                    max_depth: 8,
                    sampler: Sampler::Iid,
                    strategy: DirectStrategy::Mis,
                    seed: 9000 + trial,
                };
                let inv = 1.0 / f64::from(settings.width * settings.height * settings.spp);
                let out_uni = render_robust(&scene, cx, &settings, cfg_uni).unwrap();
                let out_rr = render_robust(&scene, cx, &settings, cfg_rr).unwrap();
                let out_bdpt = render_cinematic_bidirectional(
                    &scene,
                    &anim_cam,
                    CutSide::After,
                    cx,
                    &settings,
                    shutter,
                )
                .unwrap();

                uni_means.push(out_uni.raw_master.xyz.iter().map(|c| c[1]).sum::<f64>() * inv);
                rr_means.push(out_rr.raw_master.xyz.iter().map(|c| c[1]).sum::<f64>() * inv);
                bdpt_means.push(out_bdpt.film.xyz.iter().map(|c| c[1]).sum::<f64>() * inv);
                let deriv = out_rr.firefly_display_derivative.as_ref().unwrap();
                ff_means.push(deriv.film().xyz.iter().map(|c| c[1]).sum::<f64>() * inv);
                uni_bounces += out_uni.diagnostics.total_bounces_traced;
                rr_bounces += out_rr.diagnostics.total_bounces_traced;
                total_clamped += deriv.provenance().clamped_samples;
            }

            let (m_uni, se_uni) = mean_and_stderr(&uni_means);
            let (m_rr, se_rr) = mean_and_stderr(&rr_means);
            let (m_bdpt, se_bdpt) = mean_and_stderr(&bdpt_means);
            let (m_ff, se_ff) = mean_and_stderr(&ff_means);
            let ci95_uni = 1.96 * se_uni;
            let ci95_rr = 1.96 * se_rr;
            let ci95_bdpt = 1.96 * se_bdpt;
            let z_uni_rr = (m_uni - m_rr).abs() / (se_uni * se_uni + se_rr * se_rr).sqrt().max(1.0e-12);
            eprintln!(
                "CAUSTIC_CONVERGENCE_AUDIT uni={m_uni:.5}±{ci95_uni:.5} (bounces={uni_bounces}) \
                 rr={m_rr:.5}±{ci95_rr:.5} (bounces={rr_bounces}, z_uni_rr={z_uni_rr:.2}) \
                 bdpt={m_bdpt:.5}±{ci95_bdpt:.5} firefly_deriv={m_ff:.5}±{:.5} (clamped={total_clamped})",
                1.96 * se_ff
            );
            assert!(m_uni.is_finite() && m_uni > 0.0);
            assert!(m_rr.is_finite() && m_rr > 0.0);
            assert!(m_bdpt.is_finite() && m_bdpt > 0.0);
            assert!(z_uni_rr < 3.0, "unidirectional vs RR caustic mean drifted: z={z_uni_rr}");
            assert!(m_ff <= m_rr + 1.0e-12, "biased firefly clamp cannot exceed raw mean");
        });
    }

    /// 6. Firefly label propagation, raw-master bitwise isolation, energy-loss
    /// accounting, and domain-separated digest distinction even at zero clamps.
    #[test]
    fn firefly_display_derivative_preserves_raw_master_and_propagates_bias_labels() {
        with_local_cx(|cx| {
            let white = lift_rgb([1.0, 1.0, 1.0]);
            let scene = Scene {
                primitives: vec![
                    Primitive {
                        shape: Shape::Mesh(plane_quad(3.0, -0.5, true)),
                        material: Material::Ggx {
                            reflectance: lift_rgb([0.85, 0.85, 0.85]),
                            alpha: 0.08,
                        },
                        emission: None,
                    },
                    Primitive {
                        shape: Shape::Mesh(plane_quad(0.6, 1.2, false)),
                        material: Material::Lambertian {
                            reflectance: lift_rgb([0.0, 0.0, 0.0]),
                        },
                        emission: Some((white, 30.0)),
                    },
                ],
                lights: vec![RectLight {
                    corner: Point3::new(-0.6, -0.6, 1.2),
                    edge_u: Vec3::new(1.2, 0.0, 0.0),
                    edge_v: Vec3::new(0.0, 1.2, 0.0),
                    prim: 1,
                    emission: (white, 30.0),
                }],
                environment: None,
                camera: Camera {
                    eye: Point3::new(0.0, -1.2, 0.8),
                    forward: unit(Vec3::new(0.0, 1.2, -1.3)),
                    up: unit(Vec3::new(0.0, 1.3, 1.2)),
                    half_tan: 0.4,
                },
            };

            let settings = Settings {
                width: 4,
                height: 4,
                spp: 16,
                max_depth: 5,
                sampler: Sampler::Iid,
                strategy: DirectStrategy::Mis,
                seed: 777,
            };

            // Legacy render vs default RobustTransportConfig must match bit-for-bit.
            let legacy = render(&scene, cx, &settings).unwrap();
            let raw_only =
                render_robust(&scene, cx, &settings, RobustTransportConfig::default()).unwrap();
            assert_eq!(legacy, raw_only.raw_master);
            assert!(raw_only.firefly_display_derivative.is_none());

            // Tight firefly clamping: raw_master MUST stay bit-for-bit identical,
            // while derivative is explicitly labeled and tracks exact delta energy.
            let tight_cfg = RobustTransportConfig {
                roulette: None,
                firefly_display_mitigation: Some(
                    FireflyMitigationConfig::try_new(0.15, false).unwrap(),
                ),
            };
            let with_ff = render_robust(&scene, cx, &settings, tight_cfg).unwrap();
            assert_eq!(with_ff.raw_master, raw_only.raw_master);
            assert_eq!(with_ff.raw_master_digest, raw_only.raw_master_digest);

            let deriv = with_ff
                .firefly_display_derivative
                .as_ref()
                .expect("derivative must be present");
            let prov = deriv.provenance();
            assert!(prov.is_biased_display_derivative);
            assert!(prov.not_valid_for_physical_radiometry);
            assert_eq!(prov.raw_master_digest, with_ff.raw_master_digest);
            assert_ne!(prov.derivative_digest, with_ff.raw_master_digest);
            assert!(prov.clamped_samples > 0, "tight ceiling should clamp samples");
            assert!(prov.clamped_energy_delta_xyz[1] > 0.0);

            // Exact energy conservation accounting: raw_sum - deriv_sum == delta.
            for ch in 0..3 {
                let raw_sum: f64 = with_ff.raw_master.xyz.iter().map(|p| p[ch]).sum();
                let deriv_sum: f64 = deriv.film().xyz.iter().map(|p| p[ch]).sum();
                let diff = raw_sum - deriv_sum;
                assert!(
                    (diff - prov.clamped_energy_delta_xyz[ch]).abs() < 1.0e-10 * (1.0 + raw_sum.abs()),
                    "channel {ch} energy delta mismatch: observed={diff} recorded={}",
                    prov.clamped_energy_delta_xyz[ch]
                );
            }

            // Even with a huge ceiling (0 clamped samples), domain separation keeps
            // raw_master_digest != derivative_digest and bias flag true.
            let loose_cfg = RobustTransportConfig {
                roulette: None,
                firefly_display_mitigation: Some(
                    FireflyMitigationConfig::try_new(1.0e9, true).unwrap(),
                ),
            };
            let loose = render_robust(&scene, cx, &settings, loose_cfg).unwrap();
            let loose_deriv = loose.firefly_display_derivative.as_ref().unwrap();
            assert_eq!(loose_deriv.provenance().clamped_samples, 0);
            assert!(loose_deriv.provenance().is_biased_display_derivative);
            assert_ne!(
                loose_deriv.provenance().derivative_digest,
                loose.raw_master_digest
            );
        });
    }

    /// 7. Config admission refusals, transactional cancellation, deterministic
    /// replay, and bit-exact progressive checkpoint splitting.
    #[test]
    fn robust_transport_refusals_cancellation_and_progressive_replay() {
        // Fail-closed parameter refusals.
        assert_eq!(
            RussianRouletteConfig::try_new(0, 0.05, 0.95, true),
            Err(RobustTransportError::InvalidMinDepth)
        );
        assert_eq!(
            RussianRouletteConfig::try_new(2, 0.0, 0.95, true),
            Err(RobustTransportError::InvalidSurvivalProbability)
        );
        assert_eq!(
            RussianRouletteConfig::try_new(2, 0.5, 1.01, true),
            Err(RobustTransportError::InvalidSurvivalProbability)
        );
        assert_eq!(
            RussianRouletteConfig::try_new(2, 0.8, 0.5, true),
            Err(RobustTransportError::InvalidSurvivalProbability)
        );
        assert_eq!(
            RussianRouletteConfig::try_new(2, f64::NAN, 0.9, true),
            Err(RobustTransportError::InvalidSurvivalProbability)
        );
        assert_eq!(
            FireflyMitigationConfig::try_new(0.0, false),
            Err(RobustTransportError::InvalidFireflyCeiling)
        );
        assert_eq!(
            FireflyMitigationConfig::try_new(-1.0, true),
            Err(RobustTransportError::InvalidFireflyCeiling)
        );
        assert_eq!(
            FireflyMitigationConfig::try_new(f64::INFINITY, false),
            Err(RobustTransportError::InvalidFireflyCeiling)
        );

        let white = lift_rgb([1.0, 1.0, 1.0]);
        let scene = Scene {
            primitives: vec![Primitive {
                shape: Shape::Mesh(box_enclosure_inward(3.0)),
                material: Material::Lambertian {
                    reflectance: lift_rgb([0.6, 0.6, 0.6]),
                },
                emission: Some((white, 1.0)),
            }],
            lights: Vec::new(),
            environment: None,
            camera: Camera {
                eye: Point3::new(0.0, 0.0, 0.0),
                forward: Vec3::new(0.0, 0.0, -1.0),
                up: Vec3::new(0.0, 1.0, 0.0),
                half_tan: 0.4,
            },
        };
        let settings = Settings {
            width: 3,
            height: 2,
            spp: 16,
            max_depth: 8,
            sampler: Sampler::OwenSobolFullPath,
            strategy: DirectStrategy::BsdfOnly,
            seed: 4242,
        };
        let cfg = RobustTransportConfig {
            roulette: Some(RussianRouletteConfig::try_new(2, 0.05, 0.9, true).unwrap()),
            firefly_display_mitigation: Some(FireflyMitigationConfig::try_new(1.5, false).unwrap()),
        };

        // Pre-cancelled context must refuse transactionally without mutating accumulator.
        let gate = CancelGate::new();
        gate.request();
        let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
        pool.scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 1,
                    kernel_id: 1,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            let mut acc = RobustFilmAccumulator::try_new(3, 2, cfg).unwrap();
            let before = acc.clone();
            let err = render_robust_range(&scene, &cx, &settings, cfg, &mut acc, 0, 8);
            assert_eq!(err, Err(RobustTransportError::Tracer(TracerError::Cancelled)));
            assert_eq!(acc, before);
        });

        // Deterministic replay + progressive [0, 7) then [7, 16) matches [0, 16) bit-for-bit.
        with_local_cx(|cx| {
            let one_shot_a = render_robust(&scene, cx, &settings, cfg).unwrap();
            let one_shot_b = render_robust(&scene, cx, &settings, cfg).unwrap();
            assert_eq!(one_shot_a, one_shot_b);

            let mut acc = RobustFilmAccumulator::try_new(3, 2, cfg).unwrap();
            render_robust_range(&scene, cx, &settings, cfg, &mut acc, 0, 7).unwrap();
            render_robust_range(&scene, cx, &settings, cfg, &mut acc, 7, 16).unwrap();
            let split = acc.finish();
            assert_eq!(split, one_shot_a);
        });
    }
}
