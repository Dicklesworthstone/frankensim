//! SPECTRAL PATH TRACER v1 (bead 872c, WS3; [F] — behind the `tracer`
//! feature): hero-wavelength Monte-Carlo transport with next-event
//! estimation + BSDF sampling combined by the crate's MIS balance
//! heuristic, over the certified chart/BVH backends, producing CIE XYZ
//! film and byte-exact EXR through fs-img.
//!
//! DETERMINISM: every random draw comes from a counter-based stream
//! keyed by `(pixel, sample, bounce-dimension)` — Philox 4×32-10 for
//! path decisions, optionally Owen-scrambled Sobol' for the pixel/
//! wavelength dimensions ([`Sampler::OwenSobol`], decorrelated across
//! pixels by a Philox-derived scramble seed), or independently scrambled
//! light/BSDF/event blocks at each bounce
//! ([`Sampler::OwenSobolFullPath`]). No draw depends on
//! scheduling, so images are bitwise invariant to tile traversal and
//! worker count, and a render RESUMED from an `spp` checkpoint equals
//! the straight-through render bitwise (the pause–serialize–resume
//! doctrine applied to images). All transcendentals in the radiance
//! path go through `fs_math::det` (goldens hash these bits — no
//! platform libm), and Fresnel/roughness powers are explicit
//! multiplications, never `powi` (the a55x/4xnt hazard class).
//!
//! The legacy one-rectangle/no-environment path retains its v1 random stream.
//! Lighting bit-semantics v2 made rectangle forward/reverse support identical;
//! v3 maps the same two dimensions through an exact solid-angle rectangle
//! proposal, with a matched exact uniform-area fallback for tiny projections.
//! The opt-in lighting-v1 extension admits multiple static
//! rectangular area lights and one canonical lat-long environment, ordered and
//! importance-sampled independently of caller construction order. Rectangular
//! lights are also scene geometry so BSDF paths find them (MIS-weighted both
//! ways); materials are Lambertian, legacy Schlick-GGX, exact-Fresnel rough
//! conductors, and smooth/rough spectral dielectrics. With `volumes`, the
//! `render_absorbing` entry integrates borrowed physical absorption/emission
//! fields on the same camera and shadow paths. `render_scattering` adds
//! spectral free flight, multiple scattering and phase-function/light MIS.
//! The physical grid is the ambient medium, displaced by closed dielectric
//! interiors. Refracted paths retain the same field and the glass's own
//! absorption. Specialized refractive NEE connectors remain surface-only;
//! physical media use the complete interface random walk. There is no Russian
//! roulette (fixed depth keeps work deterministic).

use crate::animated_instances::{AnimatedGeometryInstance, AnimatedInstanceError};
use crate::aov::{
    AdaptiveAovAccumulator, AdaptiveCinematicAovFilm, AlignedAovPrimary, AlignedAovSample,
    CinematicAovConfig, CinematicAovError, CinematicAovFilm, CinematicAovPalette,
    CinematicAovTileAccumulator, FixedSampleCinematicAovFilm, MAX_EXACT_F32_INTEGER,
    adaptive_render_binding, render_binding, validate_binding, validate_reference_times,
};
use crate::camera::{
    AnimatedCamera, CameraError, CameraExposure, CutSide, KeyframeFocus, LayeredDiffraction,
    LensSample, OpticalCenterProjection, PhysicalCamera, ProjectedPupilFootprint,
    SequentialProjectionError, SequentialProjectionOptions,
};
use crate::charts::{Hit, Ray, TraceTermination, TriMesh, sphere_trace};
use crate::conductor::{
    CONDUCTOR_BSDF_SEMANTICS_VERSION, ConductorError, ConductorOptics, ConductorSurface,
};
use crate::dielectric::{
    BeerLambertParameters, DielectricError, DielectricEvent, DielectricGlass, DielectricIor,
    DielectricSurface, FresnelDielectric, GlassProvenance, evaluate_rough_dielectric, fresnel_dielectric,
    sample_rough_dielectric, sample_smooth_dielectric,
};
#[cfg(test)]
use crate::hero_wavelengths;
use crate::instances::{
    GeometryInstance, InstanceError, InstanceHit, InstanceSurfaceFeature, RigidTransform,
    SharedGeometry,
};
use crate::lighting::{AdmittedLighting, EnvironmentMap, LightSample, LightingError};
use crate::motion::{NormalizedShutterTime, ShutterInterval, TimedRay};
use crate::motion_vectors::{
    MotionEndpoint, MotionFrame, MotionVectorComputation, MotionVectorError, PrimarySurfaceSample,
    RasterSize, compute_geometric_dispersive_motion_vectors, compute_motion_vectors,
    compute_sequential_motion_vectors,
};
use crate::spectral::{
    LAMBDA_MAX, LAMBDA_MIN, LiftedSpectrum, cie_x, cie_y, cie_z, xyz_e_to_d65, xyz_to_linear_srgb,
    y_integral,
};
use crate::{balance_heuristic, hero_wavelength_packet, power_heuristic};
use core::mem::size_of;
use fs_alloc::{AllocError, LeaseCharge, LeaseReceipt, LeaseRefusal, OperationMemoryLease};
use fs_blake3::{ContentHash, DomainHasher};
use fs_exec::{
    Budget, Cancelled, Cx, ExecMode, LocalTaskCaps, ParkedTilePool, PoolConfig, RunError, RunId,
    RunReport, TileKernel, TilePlan, TilePool,
};
use fs_geom::{Chart, Point3, Vec3};
use fs_math::det;
use fs_rand::philox::philox4x32_10;
use fs_rand::qmc::Sobol;
use manifold::{
    PlaneFrame, reflected_target_area_per_source_solid_angle,
    solve_three_planar_interfaces_one_reflection, solve_two_planar_interfaces,
    target_area_per_source_solid_angle,
};
use std::collections::BTreeSet;
use std::num::NonZeroU32;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;
use transport::DirectionalPdfPair;

mod checkpoint;
mod camera_lanes;
use camera_lanes::{has_spectral_camera_geometry, spectral_camera_launches};
pub use checkpoint::{
    RENDER_CHECKPOINT_CONTENT_DOMAIN, RENDER_CHECKPOINT_EXECUTION_ENVIRONMENT_DOMAIN,
    RENDER_CHECKPOINT_JOB_DOMAIN, RENDER_CHECKPOINT_SCHEMA_VERSION, RenderCheckpointBinding,
    RenderCheckpointError, RenderCheckpointKind, RenderCheckpointReceipt,
    RenderCheckpointWriteError, adaptive_checkpoint_job_identity, uniform_checkpoint_job_identity,
};
mod sharding;
pub use sharding::{
    RENDER_SHARD_ARTIFACT_DOMAIN, RENDER_SHARD_IDENTITY_DOMAIN, RENDER_SHARD_SCHEMA_VERSION,
    RENDER_SHARD_SEMANTICS_VERSION, RenderShardError, RenderShardLimits, RenderShardMergeLimits,
    UniformRenderShardResult, UniformRenderShardSpec, merge_uniform_shards, render_cinematic_shard,
    render_motion_shard, render_static_shard,
};
mod bdpt;
mod broad_phase;
pub use broad_phase::{SceneBroadPhase, SceneBroadPhaseStats};
mod coated_diffuse;
mod initial_medium;
mod chart_departure;
#[cfg(test)]
mod immersed_wave_tests;
mod manifold;
pub use bdpt::{
    BIDIRECTIONAL_TRACER_SEMANTICS_VERSION, BidirectionalExecutionReport,
    BidirectionalRenderExecutionOutput, BidirectionalRenderOutput, BidirectionalStrategySet,
    BidirectionalStrategyStats, render_cinematic_bidirectional,
    render_cinematic_bidirectional_with_execution,
    render_cinematic_bidirectional_with_execution_and_strategy_set,
    render_cinematic_bidirectional_with_strategy_set,
};
#[cfg(feature = "volumes")]
mod absorbing;
#[cfg(feature = "volumes")]
mod scattering;
#[cfg(feature = "volumes")]
use scattering::PathMedium;
#[cfg(feature = "volumes")]
mod medium_exposure;
#[cfg(feature = "volumes")]
mod medium_region;
#[cfg(feature = "volumes")]
use medium_region::MediumRegion;
#[cfg(feature = "volumes")]
mod scene_media;
#[cfg(feature = "volumes")]
pub use scene_media::{
    InteriorMedium, SceneMedia, SceneMediaBudget, SceneMediaError, SceneMediaFilm,
    render_scene_media, render_scene_media_range, render_scene_media_range_with_execution,
    render_scene_media_with_execution,
};
#[cfg(feature = "volumes")]
mod volume_emission;
#[cfg(feature = "volumes")]
use medium_exposure::MediumInput;
#[cfg(feature = "volumes")]
pub use medium_exposure::{
    MediumExposure, MediumExposureFilm, render_medium_exposure, render_medium_exposure_range,
    render_medium_exposure_range_with_execution, render_medium_exposure_with_execution,
};
mod scene_exposure;
mod thermal_lighting;
#[cfg(feature = "volumes")]
pub use absorbing::{AbsorbingFilm, render_absorbing, render_absorbing_range};
#[cfg(feature = "volumes")]
pub use scattering::{
    SCATTERING_TRACER_SEMANTICS_VERSION, ScatteringFilm, render_absorbing_range_with_execution,
    render_absorbing_with_execution, render_scattering, render_scattering_range,
    render_scattering_range_with_execution, render_scattering_with_execution,
};
pub use scene_exposure::{
    SceneExposure, SceneExposureBudget, SceneExposureError, SceneExposureFilm, SceneFrame,
    render_scene_exposure, render_scene_exposure_range, render_scene_exposure_range_with_execution,
    render_scene_exposure_with_execution,
};
mod robust_transport;
pub use robust_transport::{
    FIREFLY_DERIVATIVE_DIGEST_DOMAIN, FireflyDerivativeProvenance, FireflyDisplayDerivative,
    FireflyMitigationConfig, RAW_MASTER_DIGEST_DOMAIN, ROBUST_TRANSPORT_SEMANTICS_VERSION,
    RobustFilmAccumulator, RobustRenderOutput, RobustTransportConfig, RobustTransportDiagnostics,
    RobustTransportError, RussianRouletteConfig, digest_film, render_robust, render_robust_range,
};
#[cfg(feature = "photometry")]
pub(crate) mod photometric;
mod transport;
#[cfg(test)]
mod ggx_sampling_tests;

/// Bit-affecting semantic surface version of the tracer (see
/// golden-couplings.json): the path-integrator estimator shape, the
/// Philox/Sobol stream keying, the BSDF forms, the CMF/adaptation
/// constants it inherits from `spectral`, and the EXR channel layout.
/// Bump ONLY with a semantic justification per docs/GOLDEN_POLICY.md.
/// Version 6 aims finite visibility rays at the physical emitter endpoint and
/// compares reconstructed endpoint positions after the bounded origin shift.
/// Version 7 shares the all-sphere orthonormal frame with diffuse reflection,
/// retaining unit ray directions and the cosine proposal at both poles.
/// Version 8 uses native chart departure bounds for continuations and shadows,
/// preserving resolvable nearby surfaces without changing physical hit points.
/// Version 9 correlates GGX masking and shadowing through their shared facet
/// height, retaining the original visible-normal proposal and its density.
/// Version 10 bounds opaque GGX visible-normal proposals to a spherical cap,
/// with matching scalar/polarized forward and reverse sampling densities.
pub const TRACER_BIT_SEMANTICS_VERSION: u32 = 10;

/// Bit-affecting semantics of the optional motion-time path. This is versioned
/// separately because the legacy static entry points do not draw a shutter
/// dimension and retain their existing image bits.
pub const MOTION_TRACER_BIT_SEMANTICS_VERSION: u32 = 1;

/// Bit-affecting semantics of the opt-in cinematic-camera path. This is
/// versioned independently so adding lens and camera-trajectory dimensions
/// cannot silently change the legacy pinhole tracer's frozen stream.
pub const CINEMATIC_CAMERA_TRACER_BIT_SEMANTICS_VERSION: u32 = 1;

/// Bit-affecting semantics specific to the opt-in spectral dielectric path.
/// Shared mesh-origin behavior is also versioned by the general tracer surface.
// v17 shares stable bare Fresnel powers and critical-angle geometry with
// polarized transport, retaining positive T when grazing R rounds to one.
// v18 reconstructs dielectric mesh vertices from their triangle witness and
// projects floating-point position error onto the normal. A fixed metric
// displacement must not jump over a thin material's opposite interface.
// v19 carries native chart departures through both dielectric hemispheres and
// the matching finite-interface proposal/reverse-MIS source records.
// v20 shares height-correlated Smith geometry with conductor reflection for
// both reflected and transmitted rough events, including polarized consumers.
pub const DIELECTRIC_TRACER_BIT_SEMANTICS_VERSION: u32 = 20;

/// Radiance-mode shading-normal projection for brushed GGX conductors.
/// Version 2 removes spurious gain at geometric grazing incidence.
/// Version 3 uses height-correlated Smith masking and shadowing.
/// Version 4 uses the bounded visible-normal reflection proposal.
pub const BRUSHED_CONDUCTOR_BSDF_SEMANTICS_VERSION: u32 = 4;

/// Domain for deterministic identities of complete tracer material values.
pub const MATERIAL_CONTENT_IDENTITY_DOMAIN: &str = "org.frankensim.render.material.v1";

/// Bit-affecting semantics of construction-order-independent multi-light and
/// environment sampling. The legacy one-rectangle/no-environment path remains
/// under [`TRACER_BIT_SEMANTICS_VERSION`] and keeps its frozen stream.
// v6 samples rigidly moving thermal meshes through prepared body-local
// hierarchies at the path's absolute time. Static-only streams are unchanged.
pub const LIGHTING_TRACER_BIT_SEMANTICS_VERSION: u32 = 6;

/// Dedicated Philox counter domain for the two lens coordinates. Lens draws
/// never advance [`PathRng`] and therefore cannot perturb light or BSDF draws.
const CAMERA_LENS_SAMPLE_DOMAIN_V1: u32 = 0x6c65_6e73;
/// Independent pupil diffraction coordinates; no existing stream is
/// advanced, including the geometric lens and hero-wavelength streams.
const CAMERA_DIFFRACTION_SAMPLE_DOMAIN_V1: u32 = 0x6469_6672;
/// Moving thermal proposals have disjoint support from the static mixture and
/// a separate counter domain, preserving its light/BSDF/lens/flight streams.
const MOVING_THERMAL_SAMPLE_DOMAIN_V1: u32 = 0x6d74_6872;

const PI: f64 = core::f64::consts::PI;
/// Hero-wavelength packet width (the bead's 4-wavelength packets).
pub const PACKET: usize = 4;
/// Path-local cap on exact smooth-dielectric reflection/transmission splits.
///
/// Two boundaries cover entry followed by the immediate internal
/// reflection/exit decision without permitting an unbounded specular tree.
const SMOOTH_DIELECTRIC_SPLIT_BUDGET: u8 = 2;
#[cfg(test)]
const FORCED_TRANSMISSION_EVENT_SAMPLE: f64 = 1.0 - f64::EPSILON;
/// Self-intersection offset along the normal when spawning rays.
const RAY_EPS: f64 = 1e-6;
/// Sphere-trace surface tolerance.
const TRACE_EPS: f64 = 1e-7;
const MAX_MEDIUM_STACK_DEPTH: usize = 64;
const RECT_LIGHT_GEOMETRY_REL_TOLERANCE: f64 = 1.0e-10;
const SLAB_PARALLEL_COSINE_TOLERANCE: f64 = 2.0e-10;
const SLAB_CONNECTION_REL_TOLERANCE: f64 = 2.0e-8;
const SLAB_CONNECTION_BISECTION_STEPS: usize = 80;
const PATH_ANIMATED_INSTANCE_CACHE_CAPACITY: usize = 4;

struct PathTime {
    interval: ShutterInterval,
    normalized: NormalizedShutterTime,
    cached_animated: [Option<CachedAnimatedInstance>; PATH_ANIMATED_INSTANCE_CACHE_CAPACITY],
}

struct CachedAnimatedInstance {
    primitive_index: usize,
    instance: GeometryInstance,
}

/// Per-admission light preparation shared unchanged by all paths and workers.
/// The static mixture keeps its existing PDFs; moving thermal sources are a
/// disjoint direct-light technique with their own matching hit density.
struct SceneLighting<'scene> {
    stationary: AdmittedLighting<'scene>,
    moving: Option<thermal_lighting::MovingThermalLights<'scene>>,
    // Prepared once at admission, including glass that a camera path has
    // already exited when it reaches its terminal opaque receiver.
    has_dielectric_materials: bool,
    initial_media: initial_medium::InitialMedia<'scene>,
    chart_departure: Option<chart_departure::Prepared<'scene>>,
    broad_phase: Option<broad_phase::SceneBroadPhase>,
}

impl<'scene> core::ops::Deref for SceneLighting<'scene> {
    type Target = AdmittedLighting<'scene>;

    fn deref(&self) -> &Self::Target {
        &self.stationary
    }
}

impl<'scene> From<AdmittedLighting<'scene>> for SceneLighting<'scene> {
    fn from(stationary: AdmittedLighting<'scene>) -> Self {
        Self {
            stationary,
            moving: None,
            has_dielectric_materials: false,
            initial_media: initial_medium::InitialMedia::default(),
            chart_departure: None,
            broad_phase: None,
        }
    }
}

impl SceneLighting<'_> {
    #[inline]
    fn intersect_scene(
        &self,
        scene: &Scene,
        cx: &Cx<'_>,
        ray: &Ray,
        ray_time: Option<&PathTime>,
    ) -> Result<Option<SceneIntersection>, TracerError> {
        self.intersect_scene_bounded(scene, cx, ray, ray_time, None)
    }

    #[inline]
    fn intersect_scene_bounded(
        &self,
        scene: &Scene,
        cx: &Cx<'_>,
        ray: &Ray,
        ray_time: Option<&PathTime>,
        max_t: Option<f64>,
    ) -> Result<Option<SceneIntersection>, TracerError> {
        intersect_with_broad_phase(scene, self.broad_phase.as_ref(), cx, ray, ray_time, max_t)
    }
    fn sample_moving_thermal(
        &self,
        cx: &Cx<'_>,
        time: Option<&PathTime>,
        point: Point3,
        rng: &PathRng,
        depth: u32,
    ) -> Result<Option<crate::lighting::ThermalLightSample<'_>>, TracerError> {
        let Some(moving) = &self.moving else {
            return Ok(None);
        };
        let [u0, u1, u2, _] = philox4x32_10(
            [
                rng.pixel,
                rng.sample,
                depth,
                MOVING_THERMAL_SAMPLE_DOMAIN_V1,
            ],
            rng.key,
        )
        .map(u32_unit);
        moving.sample(cx, time, point, [u0, u1, u2])
    }
}

#[derive(Clone, Copy)]
struct SceneIntersection {
    primitive_index: usize,
    hit: Hit,
    instance_hit: Option<InstanceHit>,
    boundary_origin: Option<BoundaryOrigin>,
}

/// Unoffset mesh vertex and its numerical uncertainty. Physical
/// transport uses `point`; only spawned rays receive the normal displacement.
#[derive(Clone, Copy)]
struct MeshBoundaryOrigin {
    point: Point3,
    normal_error: f64,
}

impl SceneIntersection {
    fn spawn_boundary_ray(self, normal: Vec3, direction: Vec3) -> Result<Point3, TracerError> {
        boundary_ray_origin(self.hit.point, normal, direction, self.boundary_origin)
    }
}

#[derive(Clone, Copy)]
enum BoundaryOrigin {
    Mesh(MeshBoundaryOrigin),
    Chart(chart_departure::ChartOrigin),
    // Intersections used only for visibility or emission need no departure.
    // A chart that reaches a continuation must pass through prepared geometry.
    UnpreparedChart,
}

// The existing finite-interface connectors keep their mesh source arithmetic.
// A chart source must retain the same certified departure in its forward
// proposal and the reverse MIS replay of that proposal.
fn chart_origin_only(origin: Option<BoundaryOrigin>) -> Option<BoundaryOrigin> {
    origin.filter(|origin| matches!(origin, BoundaryOrigin::Chart(_) | BoundaryOrigin::UnpreparedChart))
}

fn boundary_ray_origin(
    point: Point3,
    normal: Vec3,
    direction: Vec3,
    origin: Option<BoundaryOrigin>,
) -> Result<Point3, TracerError> {
    match origin {
        Some(BoundaryOrigin::Mesh(origin)) => Ok(origin.spawn(normal, direction)),
        Some(BoundaryOrigin::Chart(origin)) => origin.spawn(direction),
        Some(BoundaryOrigin::UnpreparedChart) => Err(TracerError::InvalidInput),
        None => Ok(dielectric_spawn_origin(point, normal, direction)),
    }
}

/// Accepted frontmost surface for one beauty-path sample.
///
/// `primitive_index` is scene-local diagnostic metadata, not a stable object
/// identity. Instanced geometry additionally carries [`PrimarySurfaceSample`],
/// whose object/geometry/material/feature tuple is stable across rigid poses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrimaryTraceHit {
    /// Index of the accepted primitive in [`Scene::primitives`].
    pub primitive_index: usize,
    /// Exact world-space hit shaded by the beauty path.
    pub hit: Hit,
    /// Face-forwarded world-space surface frame actually consumed by the
    /// current beauty integrator. This remains separate from the backend's
    /// pre-face-forward `Hit::shading_normal` diagnostic.
    pub beauty_shading_normal_world: Vec3,
    /// Deterministic identity of the complete material value on that primitive.
    pub material_identity: ContentHash,
    /// Stable local-space identity and correspondence for instanced geometry.
    /// Direct legacy mesh/chart primitives have no object identity and return
    /// `None` rather than inventing one.
    pub surface: Option<PrimarySurfaceSample>,
}

/// Exact optical realization of the hero lane that owns the primary AOV hit.
/// A fixed wavelength and original pupil draw retain its geometric or real-lens branch.
#[derive(Clone, Copy, Debug, PartialEq)]
struct SpectralMotionWitness {
    wavelength_nm: f64,
    lens_sample: LensSample,
    initial_tangent_xy: [f64; 2],
}

struct PathTraceSample {
    xyz: [f64; 3],
    primary: Option<PrimaryTraceHit>,
    spectral_motion: Option<SpectralMotionWitness>,
    absolute_time_s: Option<f64>,
    pixel_jitter: [f64; 2],
    contribution_split: Option<PathContributionSplit>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct PathContributionSplit {
    direct_xyz: [f64; 3],
    indirect_xyz: [f64; 3],
    emission_xyz: [f64; 3],
}

impl PathContributionSplit {
    const ZERO: Self = Self {
        direct_xyz: [0.0; 3],
        indirect_xyz: [0.0; 3],
        emission_xyz: [0.0; 3],
    };

    fn add_assign(&mut self, other: Self) {
        add_xyz(&mut self.direct_xyz, other.direct_xyz);
        add_xyz(&mut self.indirect_xyz, other.indirect_xyz);
        add_xyz(&mut self.emission_xyz, other.emission_xyz);
    }
}

fn add_xyz(target: &mut [f64; 3], value: [f64; 3]) {
    for channel in 0..3 {
        target[channel] += value[channel];
    }
}

#[derive(Clone, Copy)]
enum PathContributionClass {
    Direct,
    Indirect,
    Emission,
}

#[derive(Clone, Copy)]
struct PathContributionRadiance {
    direct: [f64; PACKET],
    indirect: [f64; PACKET],
    emission: [f64; PACKET],
}

impl PathContributionRadiance {
    const ZERO: Self = Self {
        direct: [0.0; PACKET],
        indirect: [0.0; PACKET],
        emission: [0.0; PACKET],
    };

    fn record(&mut self, class: PathContributionClass, lane: usize, value: f64) {
        let target = match class {
            PathContributionClass::Direct => &mut self.direct,
            PathContributionClass::Indirect => &mut self.indirect,
            PathContributionClass::Emission => &mut self.emission,
        };
        target[lane] += value;
    }
}

/// One deterministic cinematic beauty sample and its exactly aligned primary
/// surface record.
///
/// This is the lossless producer seam for depth, normal, identity, and motion
/// AOVs. It reports the accepted primary hit from the same path traversal that
/// produced `xyz`; it does not retrace the pixel. Visibility at a different
/// reference time still requires [`crate::motion_vectors::validate_reprojection`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CinematicPixelSample {
    /// Unaccumulated CIE XYZ beauty contribution for this logical sample.
    pub xyz: [f64; 3],
    /// Absolute shutter time in seconds used by camera and animated geometry.
    pub absolute_time_s: f64,
    /// Linear-light direct-illumination contribution in CIE XYZ.
    pub direct_xyz: [f64; 3],
    /// Linear-light multi-bounce contribution in CIE XYZ.
    pub indirect_xyz: [f64; 3],
    /// Camera-visible emitter/environment contribution in CIE XYZ.
    pub emission_xyz: [f64; 3],
    /// Frontmost accepted surface, or `None` for a background ray.
    pub primary: Option<PrimaryTraceHit>,
}

#[derive(Clone, Copy)]
struct SurfaceFrame {
    oriented: Vec3,
    geometric: Vec3,
    entering: bool,
}

#[derive(Clone, Copy)]
struct MediumEntry<'scene> {
    boundary_primitive: usize,
    // Materials are immutable for a complete trace. Borrow the scene's optical
    // law so spectral tables are not replicated 64 times in every path suffix.
    glass: &'scene DielectricGlass,
}

#[derive(Clone, Copy)]
struct MediumStack<'scene> {
    entries: [Option<MediumEntry<'scene>>; MAX_MEDIUM_STACK_DEPTH],
    len: usize,
}

impl<'scene> MediumStack<'scene> {
    const fn new() -> Self {
        Self {
            entries: [None; MAX_MEDIUM_STACK_DEPTH],
            len: 0,
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    fn last(&self) -> Option<&MediumEntry<'scene>> {
        self.len
            .checked_sub(1)
            .and_then(|index| self.entries[index].as_ref())
    }

    fn get(&self, index: usize) -> Option<&MediumEntry<'scene>> {
        (index < self.len)
            .then(|| self.entries[index].as_ref())
            .flatten()
    }

    fn iter(&self) -> impl Iterator<Item = &MediumEntry<'scene>> {
        self.entries[..self.len]
            .iter()
            .map(|entry| entry.as_ref().expect("occupied medium-stack prefix"))
    }

    fn push(&mut self, entry: MediumEntry<'scene>) -> Result<(), TracerError> {
        if self.len == MAX_MEDIUM_STACK_DEPTH {
            return Err(TracerError::MediumStackOverflow);
        }
        self.entries[self.len] = Some(entry);
        self.len += 1;
        Ok(())
    }

    fn pop(&mut self) {
        if let Some(index) = self.len.checked_sub(1) {
            self.entries[index] = None;
            self.len = index;
        }
    }
}

#[derive(Clone, Copy)]
enum MediumTransition<'scene> {
    Enter(MediumEntry<'scene>),
    Exit { boundary_primitive: usize },
}

#[derive(Clone, Copy)]
struct BoundaryMedia<'scene> {
    incident: Option<DielectricGlass>,
    transmitted: Option<DielectricGlass>,
    transition: MediumTransition<'scene>,
}

impl BoundaryMedia<'_> {
    const fn coating_reversed(&self) -> bool {
        matches!(self.transition, MediumTransition::Exit { .. })
    }
}

#[derive(Clone, Copy)]
struct PreviousBsdf {
    pdf: DirectionalPdfPair,
    /// Whether the previous ambient vertex also sampled the volume source.
    /// This competitor acts on the complete source integral before free flight,
    /// independently of the escape-weighted surface-light PDF below.
    #[cfg(feature = "volumes")]
    volume_emission_competitor: bool,
    /// Only opaque source vertices are covered by the parallel-slab NEE
    /// technique. Retaining the oriented geometric normal also lets reverse
    /// MIS replay the exact straight shadow-ray spawn used by forward NEE.
    /// `None` prevents a rough-dielectric vertex from acquiring a competitor
    /// that cannot evaluate its source BSDF.
    opaque_source_geometric_normal: Option<Vec3>,
    source_boundary_origin: Option<BoundaryOrigin>,
    smooth_slab: Option<SmoothSlabPath>,
}

#[derive(Clone, Copy)]
enum SmoothSlabPath {
    Entered(SmoothSlabEntry),
    Exited(SmoothSlabExit),
    ManifoldEntered(PlanarManifoldEntry),
    ManifoldExited(PlanarManifoldExit),
    ReflectedManifoldExited(PlanarReflectedManifoldExit),
    ManifoldReflected(PlanarManifoldReflected),
}

#[derive(Clone, Copy)]
struct SmoothSlabEntry {
    source_origin: Point3,
    source_geometric_normal: Vec3,
    source_boundary_origin: Option<BoundaryOrigin>,
    source_direction: Vec3,
    source_pdf_solid_angle: f64,
    slab: ParallelSlab,
    entry_event_probability: f64,
}

#[derive(Clone, Copy)]
struct SmoothSlabExit {
    source_origin: Point3,
    source_geometric_normal: Vec3,
    source_boundary_origin: Option<BoundaryOrigin>,
    source_direction: Vec3,
    source_pdf_solid_angle: f64,
    slab: ParallelSlab,
    transmission_probability: f64,
}

#[derive(Clone, Copy)]
struct PlanarManifoldEntry {
    source_origin: Point3,
    source_geometric_normal: Vec3,
    source_boundary_origin: Option<BoundaryOrigin>,
    source_direction: Vec3,
    source_pdf_solid_angle: f64,
    boundary_primitive: usize,
    glass: DielectricGlass,
    entry_event_probability: f64,
}

#[derive(Clone, Copy)]
struct PlanarManifoldExit {
    source_origin: Point3,
    source_geometric_normal: Vec3,
    source_boundary_origin: Option<BoundaryOrigin>,
    source_direction: Vec3,
    source_pdf_solid_angle: f64,
    boundary_primitive: usize,
    glass: DielectricGlass,
    transmission_probability: f64,
}

#[derive(Clone, Copy)]
struct PlanarReflectedManifoldExit {
    source_origin: Point3,
    source_geometric_normal: Vec3,
    source_boundary_origin: Option<BoundaryOrigin>,
    source_direction: Vec3,
    source_pdf_solid_angle: f64,
    boundary_primitive: usize,
    glass: DielectricGlass,
    reflection_triangle_index: u32,
    event_probability: f64,
}

#[derive(Clone, Copy)]
struct PlanarManifoldReflected {
    source_origin: Point3,
    source_geometric_normal: Vec3,
    source_boundary_origin: Option<BoundaryOrigin>,
    source_direction: Vec3,
    source_pdf_solid_angle: f64,
    boundary_primitive: usize,
    glass: DielectricGlass,
    reflection_triangle_index: u32,
    entry_reflection_probability: f64,
}

#[derive(Clone, Copy)]
struct DielectricPathSample {
    direction: Vec3,
    event: DielectricEvent,
    pdf: f64,
    delta: bool,
    weights: [f64; PACKET],
}

#[derive(Clone, Copy)]
struct DielectricLaneContinuation {
    direction: Vec3,
    event: DielectricEvent,
    weight: f64,
    pdf: f64,
    delta: bool,
}

#[derive(Clone, Copy)]
struct SpectralPathState<'scene> {
    ray: Ray,
    throughput: [f64; PACKET],
    previous_bsdf: Option<PreviousBsdf>,
    prev_origin: Point3,
    segment_origin: Point3,
    medium_stack: MediumStack<'scene>,
    rng: PathRng,
    next_depth: u32,
    /// `None` is the unsplit four-wavelength packet. At the first wavelength-
    /// dependent dielectric boundary, each continuation owns exactly one
    /// active lane and can never split again.
    active_lane: Option<usize>,
    /// Exact reflection/transmission branching budget. Two forced splits remove
    /// primary and immediate secondary smooth-glass Fresnel roulette; every
    /// child consumes one split so the remaining specular tree stays bounded.
    remaining_smooth_dielectric_splits: u8,
    /// Deterministic branch identifier for Russian roulette draws across
    /// recursive dielectric splits (`0` for the primary path).
    rr_branch_tag: u32,
}

#[derive(Clone, Copy)]
enum DirectLightTarget {
    Rectangle {
        primitive_index: usize,
        distance_m: f64,
        point: Point3,
        normal: Vec3,
    },
    Environment,
}

#[derive(Clone, Copy)]
struct PreparedDirectLight {
    direction: Vec3,
    emission: (LiftedSpectrum, f64),
    pdf_solid_angle: f64,
    target: DirectLightTarget,
}

impl PreparedDirectLight {
    /// Numerical visibility follows the shifted origin to the actual endpoint.
    /// The original direction and distance still own BSDFs, PDFs and attenuation.
    fn shadow_ray(self, origin: Point3) -> Result<Ray, TracerError> {
        let direction = match self.target {
            DirectLightTarget::Rectangle { point, .. } => {
                let displacement = point.delta_from(origin);
                let distance = displacement.norm();
                if !distance.is_finite() || distance <= 0.0 {
                    return Err(TracerError::InvalidInput);
                }
                displacement.scale(1.0 / distance)
            }
            DirectLightTarget::Environment => self.direction,
        };
        Ok(Ray { origin, dir: direction })
    }

    fn is_visible(self, source: Point3, hit: Option<SceneIntersection>) -> bool {
        match (self.target, hit) {
            (
                DirectLightTarget::Rectangle { primitive_index, point, distance_m, .. },
                Some(hit),
            ) => {
                let scale = [source.x, source.y, source.z, point.x, point.y, point.z]
                    .into_iter()
                    .map(f64::abs)
                    .fold(distance_m, f64::max);
                // Match the photometric area endpoint's coordinate-error bound;
                // a shifted ray parameter is not the unshifted physical distance.
                let tolerance = 128.0 * f64::EPSILON * scale;
                hit.primitive_index == primitive_index
                    && hit.hit.point.delta_from(point).norm() <= tolerance
            }
            (DirectLightTarget::Environment, None) => true,
            (DirectLightTarget::Rectangle { .. }, None)
            | (DirectLightTarget::Environment, Some(_)) => false,
        }
    }
}

#[derive(Clone, Copy)]
struct ParallelSlab {
    boundary_primitive: usize,
    glass: DielectricGlass,
    entry_reference: Point3,
    exit_reference: Point3,
    /// Unit normal from the incident ambient half-space through the slab.
    axis: Vec3,
    thickness_m: f64,
}

#[derive(Clone, Copy)]
struct SlabConnectionGeometry {
    incident_direction: Vec3,
    internal_direction: Vec3,
    /// `dA_light / dOmega_source` for a finite rectangle.  Infinite
    /// environment directions use the identity angular map instead.
    light_area_jacobian: Option<f64>,
}

#[derive(Clone, Copy)]
struct EnvironmentManifoldGeometry {
    entry_point: Point3,
    exit_point: Point3,
    incident_direction: Vec3,
    internal_direction: Vec3,
    target_solid_angle_per_source_solid_angle: f64,
}

#[derive(Clone, Copy)]
struct SlabDirectLane {
    incident_direction: Vec3,
    nee_pdf_solid_angle: f64,
    transmission_probability: f64,
    /// Ordered stochastic T/T or T/R/T proposals; unused trailing event is one.
    /// Forced smooth splits remove the corresponding leading roulette factors.
    event_probabilities: [f64; 3],
    radiance_transport: f64,
    visible: bool,
    reflection_triangle_index: Option<u32>,
}

#[derive(Clone, Copy)]
struct PlanarManifoldBoundary {
    boundary_primitive: usize,
    glass: DielectricGlass,
    entry_triangle_index: u32,
}

type PreparedReflectedManifoldPlane = (u32, PlaneFrame, Point3, Point3);
type PreparedReflectedManifoldPrimitive = (
    Vec<PlanarManifoldBoundary>,
    Vec<PreparedReflectedManifoldPlane>,
);

#[derive(Clone, Copy)]
struct SmoothDirectConnectors {
    parallel_slab: Option<ParallelSlab>,
    planar_manifold: Option<PlanarManifoldBoundary>,
}

#[derive(Clone, Copy)]
enum CameraPath<'a> {
    Legacy,
    Cinematic {
        camera: &'a AnimatedCamera,
        exposure: CameraExposure<'a>,
    },
}

/// The per-draw uniform stream: Philox keyed by (pixel, sample,
/// dimension). Counter-based — random access, no state shared between
/// pixels/samples/workers.
#[derive(Clone, Copy)]
struct PathRng {
    pixel: u32,
    sample: u32,
    dim: u32,
    key: [u32; 2],
    qmc_depth: u32,
    qmc_values: [f64; PATH_QMC_DIMENSIONS],
    qmc_valid: bool,
}

impl PathRng {
    fn next2(&mut self) -> (f64, f64) {
        let out = philox4x32_10([self.pixel, self.sample, self.dim, 0x7261_7972], self.key);
        self.dim += 1;
        (u32_unit(out[0]), u32_unit(out[1]))
    }

    fn path_pair(&mut self, sobol: Option<&Sobol>, depth: u32, slot: usize) -> (f64, f64) {
        let Some(sobol) = sobol else {
            return self.next2();
        };
        debug_assert!(slot < PATH_QMC_PAIR_SLOTS);
        if !self.qmc_valid || self.qmc_depth != depth {
            let seed_words =
                philox4x32_10([self.pixel, depth, PATH_QMC_SCRAMBLE_DOMAIN, 0], self.key);
            let scramble_seed = u64::from(seed_words[0]) | (u64::from(seed_words[1]) << 32);
            sobol.point_with_owen_scramble(self.sample, &mut self.qmc_values, scramble_seed);
            self.qmc_depth = depth;
            self.qmc_valid = true;
        }
        let first = slot * 2;
        (self.qmc_values[first], self.qmc_values[first + 1])
    }
}

const PATH_QMC_PAIR_SLOTS: usize = 3;
const PATH_QMC_DIMENSIONS: usize = PATH_QMC_PAIR_SLOTS * 2;
const PATH_QMC_SCRAMBLE_DOMAIN: u32 = 0x5041_5448;

fn u32_unit(x: u32) -> f64 {
    f64::from(x) / 4_294_967_296.0
}

fn prepare_direct_light(origin: Point3, sample: LightSample<'_>) -> Option<PreparedDirectLight> {
    let prepared = match sample {
        LightSample::Rectangle(sample) => {
            let displacement = sample.point.delta_from(origin);
            let distance_squared = displacement.dot(displacement);
            if !(distance_squared > 0.0 && distance_squared.is_finite()) {
                return None;
            }
            let distance_m = distance_squared.sqrt();
            PreparedDirectLight {
                direction: displacement.scale(1.0 / distance_m),
                emission: sample.emission,
                pdf_solid_angle: sample.pdf_solid_angle,
                target: DirectLightTarget::Rectangle {
                    primitive_index: sample.primitive_index,
                    distance_m,
                    point: sample.point,
                    normal: sample.normal,
                },
            }
        }
        LightSample::Environment(sample) => PreparedDirectLight {
            direction: sample.direction,
            emission: sample.emission,
            pdf_solid_angle: sample.pdf_solid_angle,
            target: DirectLightTarget::Environment,
        },
        // Thermal emission has a physical spectrum and a continuing reflective
        // surface; it is evaluated by thermal_lighting, without an RGB lift.
        LightSample::ThermalSurface(_) => return None,
    };
    (prepared.pdf_solid_angle > 0.0
        && prepared.pdf_solid_angle.is_finite()
        && prepared.direction.x.is_finite()
        && prepared.direction.y.is_finite()
        && prepared.direction.z.is_finite())
    .then_some(prepared)
}

/// Pixel-space sampler for the (jitter-x, jitter-y, hero-λ) dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sampler {
    /// Independent Philox draws for every dimension.
    Iid,
    /// Owen-scrambled Sobol' over the three pixel dimensions,
    /// decorrelated across pixels by a Philox-derived scramble seed
    /// (the ambition-round upgrade; its equal-spp variance claim is
    /// measured in the battery, not assumed).
    OwenSobol,
    /// Owen-scrambled Sobol' for camera/wavelength dimensions plus an
    /// independently nested-uniform-scrambled six-dimensional block at each
    /// path bounce: light selection/sample, BSDF direction, and dielectric
    /// event. Every `(pixel, depth)` owns a disjoint Owen tree. This is an
    /// unbiased randomized blocked-QMC estimator at fixed SPP, not a claim of
    /// one monolithic high-dimensional Sobol' net. Data-dependent adaptive
    /// stopping remains a biased presentation/diagnostic policy unless a
    /// separate sequential-estimation argument is supplied.
    OwenSobolFullPath,
}

const fn sampler_uses_pixel_sobol(sampler: Sampler) -> bool {
    matches!(sampler, Sampler::OwenSobol | Sampler::OwenSobolFullPath)
}

const fn sampler_uses_path_sobol(sampler: Sampler) -> bool {
    matches!(sampler, Sampler::OwenSobolFullPath)
}

fn pixel_sobol(sampler: Sampler, seed: u64) -> Option<Sobol> {
    sampler_uses_pixel_sobol(sampler).then(|| Sobol::scrambled(3, seed))
}

fn path_sobol(sampler: Sampler) -> Option<Sobol> {
    sampler_uses_path_sobol(sampler).then(|| Sobol::new(PATH_QMC_DIMENSIONS))
}

const fn sampler_direction_bytes(sampler: Sampler) -> u64 {
    let dimensions = if sampler_uses_path_sobol(sampler) {
        3 + PATH_QMC_DIMENSIONS
    } else if sampler_uses_pixel_sobol(sampler) {
        3
    } else {
        0
    };
    dimensions as u64 * size_of::<[u32; 32]>() as u64
}

/// How direct lighting is estimated — [`DirectStrategy::Mis`] is the
/// product setting; the single-technique modes exist so the battery
/// can MEASURE that MIS beats either alone (the bead's acceptance).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectStrategy {
    /// Next-event estimation only.
    NeeOnly,
    /// BSDF sampling only.
    BsdfOnly,
    /// Both, combined with the balance heuristic.
    Mis,
    /// Both, combined with the squared power heuristic. This remains an
    /// unbiased MIS estimator; compared with [`Self::Mis`], it more strongly
    /// suppresses rare samples from a proposal whose competing proposal has a
    /// much larger density.
    PowerMis,
}

/// A surface material.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Material {
    /// Ideal diffuse with a spectral reflectance.
    Lambertian {
        /// Reflectance spectrum (bounded (0,1) by construction).
        reflectance: LiftedSpectrum,
    },
    /// Passive ideal diffuse surface with an explicitly tabulated visible
    /// reflectance. The original curve is evaluated at each path wavelength;
    /// it does not emit light or imply measured calibration accuracy.
    SpectralDiffuse {
        /// Validated piecewise-linear reflectance in [0,1], including exact
        /// black and white. Wavelengths and interpolation remain explicit.
        reflectance: crate::spectral::SpectralReflectance,
    },
    /// Energy-preserving Oren--Nayar reflection from isotropic diffuse facets.
    /// The spectrum is their single-scattering albedo; repeated facet returns
    /// retain its wavelength dependence and the model's reciprocal energy law.
    RoughDiffuse {
        reflectance: crate::spectral::SpectralReflectance,
        surface: crate::rough_diffuse::RoughDiffuseSurface,
    },
    /// Smooth dielectric coat over a spectral depolarizing diffuse substrate.
    /// The collapsed layer retains entry/exit Fresnel, Snell etendue, optional
    /// homogeneous gray Beer absorption and every internal diffuse return.
    /// The actual exterior medium must match the declared constant index;
    /// both reflection branches stay in that medium.
    CoatedDiffuse {
        /// Prepared indices, gray bulk path and cached escape/absorption.
        coating: crate::coated_diffuse::SmoothDiffuseCoating,
        /// Original wavelength-resolved substrate reflectance in [0,1].
        reflectance: crate::spectral::SpectralReflectance,
    },
    /// Explicit opaque gray/diffuse equilibrium surface. It emits physical
    /// Planck radiance and still reflects with albedo `1-emissivity`.
    /// `Primitive::emission` must be absent: this is its sole emission owner.
    GrayDiffuseThermal {
        /// Accepted temperature, gray emissivity and physical-source identity.
        surface: crate::thermal_surface::GrayDiffuseThermalSurface,
    },
    /// Opaque diffuse equilibrium surface with explicit visible-band spectral
    /// emissivity. Each wavelength emits `epsilon * B_lambda(T)` and reflects
    /// `1-epsilon`; the visible table supplies no broadband cooling model.
    /// `Primitive::emission` must be absent.
    SpectralDiffuseThermal {
        /// Accepted temperature, bounded spectral law and source identity.
        surface: crate::thermal_surface::SpectralDiffuseThermalSurface,
    },
    /// Original EON facet spectrum with directional Kirchhoff/Planck emission.
    /// `Primitive::emission` must be absent; this is the physical source owner.
    RoughDiffuseThermal {
        surface: crate::thermal_surface::RoughDiffuseThermalSurface,
    },
    /// GGX microfacet (Smith separable shadowing, Schlick Fresnel with
    /// the spectral reflectance as F0).
    Ggx {
        /// F0 reflectance spectrum.
        reflectance: LiftedSpectrum,
        /// Roughness α (GGX convention, > 0).
        alpha: f64,
    },
    /// Opaque spectral conductor using exact complex-IOR Fresnel, optional
    /// coherent transparent or absorbing-film interference, and either an
    /// exact smooth mirror or an isotropic single-scattering GGX surface.
    Conductor {
        /// Validated absolute complex-index table and honest provenance.
        optics: ConductorOptics,
        /// Explicit smooth-delta or validated isotropic GGX surface.
        surface: ConductorSurface,
    },
    /// Brushed conductor: the same exact complex-IOR Fresnel over the
    /// ANISOTROPIC GGX pair derived from a validated surface-detail
    /// parameter set (bead h7xu5.4.3). Detail is shading-only: the
    /// tangent frame comes from the hit's object-local coordinates and
    /// never touches intersection or motion.
    BrushedConductor {
        /// Validated absolute complex-index table and honest provenance.
        optics: ConductorOptics,
        /// Validated shading-detail parameters (alpha pair, brushing
        /// pattern, bounded normal perturbation, optional spin mark).
        detail: crate::surface_detail::SurfaceDetail,
    },
    /// Homogeneous spectral dielectric boundary. Geometry must be a closed,
    /// consistently outward-oriented solid; encountered violations refuse
    /// through the path-local medium stack.
    Dielectric {
        /// Validated interior glass definition.
        glass: DielectricGlass,
        /// Smooth-delta or GGX boundary treatment. An anisotropic surface's
        /// authored tangent axis is geometry-local and follows rigid placement.
        surface: DielectricSurface,
    },
}

impl Material {
    /// Borrow a common thermal source view without copying a spectral table
    /// into every triangle or light sample. Gray source arithmetic is retained.
    #[must_use]
    pub const fn thermal_surface(
        &self,
    ) -> Option<crate::thermal_surface::DiffuseThermalSurface<'_>> {
        match self {
            Self::GrayDiffuseThermal { surface } => Some(
                crate::thermal_surface::DiffuseThermalSurface::Gray(*surface),
            ),
            Self::SpectralDiffuseThermal { surface } => Some(
                crate::thermal_surface::DiffuseThermalSurface::Spectral(surface),
            ),
            Self::RoughDiffuseThermal { surface } => Some(
                crate::thermal_surface::DiffuseThermalSurface::Rough(surface),
            ),
            _ => None,
        }
    }

    /// Deterministic content identity of this complete tracer material value.
    ///
    /// This binds the numerical visual model, including declared glass
    /// provenance, but is not evidence that those parameters match a physical
    /// specimen. Gray/diffuse thermal emission is included in this material's
    /// identity; other emission remains separate primitive metadata.
    #[must_use]
    pub fn content_identity(self) -> ContentHash {
        let mut hasher = DomainHasher::new(MATERIAL_CONTENT_IDENTITY_DOMAIN);
        match self {
            Self::Lambertian { reflectance } => {
                hasher.update(&[0]);
                update_material_scalars(&mut hasher, reflectance.c);
            }
            Self::SpectralDiffuse { reflectance } => {
                // Additive tag: existing material identities remain unchanged.
                hasher.update(&[8]);
                hasher.update(&[reflectance.knots().len() as u8]);
                for &(wavelength_nm, value) in reflectance.knots() {
                    update_material_scalar(&mut hasher, wavelength_nm);
                    update_material_scalar(&mut hasher, value);
                }
            }
            Self::CoatedDiffuse { coating, reflectance } => {
                hasher.update(&[11]);
                hasher.update(b"smooth-diffuse-coating.v1");
                update_material_scalar(&mut hasher, coating.exterior_index());
                update_material_scalar(&mut hasher, coating.coating_index());
                if coating.thickness_m() != 0.0 || coating.absorption_per_m() != 0.0 {
                    hasher.update(b"incoherent-gray-beer.v1");
                    update_material_scalar(&mut hasher, coating.thickness_m());
                    update_material_scalar(&mut hasher, coating.absorption_per_m());
                }
                hasher.update(&[reflectance.knots().len() as u8]);
                for &(wavelength_nm, value) in reflectance.knots() {
                    update_material_scalar(&mut hasher, wavelength_nm);
                    update_material_scalar(&mut hasher, value);
                }
            }
            Self::GrayDiffuseThermal { surface } => {
                hasher.update(&[6]);
                hasher.update(surface.identity().as_bytes());
            }
            Self::RoughDiffuse { reflectance, surface } => {
                hasher.update(&[12]);
                hasher.update(b"energy-preserving-oren-nayar.v1");
                hasher.update(&crate::rough_diffuse::ROUGH_DIFFUSE_SAMPLING_SEMANTICS_VERSION.to_le_bytes());
                update_material_scalar(&mut hasher, surface.roughness());
                hasher.update(&[reflectance.knots().len() as u8]);
                for &(wavelength_nm, value) in reflectance.knots() {
                    update_material_scalar(&mut hasher, wavelength_nm);
                    update_material_scalar(&mut hasher, value);
                }
            }
            Self::SpectralDiffuseThermal { surface } => {
                hasher.update(&[7]);
                hasher.update(surface.identity().as_bytes());
            }
            Self::RoughDiffuseThermal { surface } => {
                hasher.update(&[13]);
                hasher.update(&crate::rough_diffuse::ROUGH_DIFFUSE_SAMPLING_SEMANTICS_VERSION.to_le_bytes());
                hasher.update(surface.identity().as_bytes());
            }
            Self::Ggx { reflectance, alpha } => {
                hasher.update(&[1]);
                update_material_scalars(&mut hasher, reflectance.c);
                update_material_scalar(&mut hasher, alpha);
            }
            Self::Dielectric { glass, surface } => {
                match glass.ior() {
                    DielectricIor::Cauchy(law) => {
                        // Preserve existing Cauchy material identities.
                        hasher.update(&[2]);
                        update_material_scalars(&mut hasher, law.coefficients());
                    }
                    DielectricIor::Sellmeier(law) => {
                        hasher.update(&[9]);
                        let (strengths, resonances_um2) = law.coefficients();
                        update_material_scalars(&mut hasher, strengths);
                        update_material_scalars(&mut hasher, resonances_um2);
                        law.update_identity_band(&mut hasher);
                    }
                    DielectricIor::Tabulated(ior) => {
                        hasher.update(&[4]);
                        if ior.max_knot_span_nm() != crate::dielectric::MAX_DIELECTRIC_KNOT_SPAN_NM {
                            hasher.update(b"declared-knot-span.v1");
                            update_material_scalar(&mut hasher, ior.max_knot_span_nm());
                        }
                        for sample in ior.samples() {
                            update_material_scalar(&mut hasher, sample.wavelength_nm());
                            update_material_scalar(&mut hasher, sample.index());
                        }
                    }
                    #[cfg(feature = "material-state")]
                    DielectricIor::Water(law) => {
                        hasher.update(&[10]);
                        hasher.update(law.source_identity().as_bytes());
                        update_material_scalar(&mut hasher, law.temperature_k());
                        update_material_scalar(&mut hasher, law.density_kg_m3());
                    }
                    #[cfg(feature = "material-state")]
                    DielectricIor::Air(law) => {
                        hasher.update(&[14]);
                        hasher.update(law.content_identity().as_bytes());
                    }
                    #[cfg(feature = "material-state")]
                    DielectricIor::AirRelativeSellmeier(law) => {
                        hasher.update(&[15]);
                        hasher.update(law.content_identity().as_bytes());
                    }
                    #[cfg(feature = "material-state")]
                    DielectricIor::ThermoOptic(law) => {
                        hasher.update(&[16]);
                        hasher.update(law.content_identity().as_bytes());
                    }
                }
                match glass.absorption_ref().parameters() {
                    BeerLambertParameters::Clear => hasher.update(&[0]),
                    BeerLambertParameters::Constant { extinction_per_m } => {
                        hasher.update(&[1]);
                        update_material_scalar(&mut hasher, extinction_per_m);
                    }
                    BeerLambertParameters::ReferenceRgb {
                        linear_rgb,
                        distance_m,
                    } => {
                        hasher.update(&[2]);
                        update_material_scalars(&mut hasher, linear_rgb);
                        update_material_scalar(&mut hasher, distance_m);
                    }
                    BeerLambertParameters::Spectral { spectrum } => {
                        hasher.update(&[3]);
                        hasher.update(&(spectrum.knots().len() as u64).to_le_bytes());
                        for &(wavelength_nm, extinction_per_m) in spectrum.knots() {
                            update_material_scalar(&mut hasher, wavelength_nm);
                            update_material_scalar(&mut hasher, extinction_per_m);
                        }
                    }
                    BeerLambertParameters::ExtinctionIndex { spectrum } => {
                        hasher.update(&[4]);
                        hasher.update(&(spectrum.knots().len() as u64).to_le_bytes());
                        for &(wavelength_nm, k) in spectrum.knots() {
                            update_material_scalar(&mut hasher, wavelength_nm);
                            update_material_scalar(&mut hasher, k);
                        }
                    }
                    #[cfg(feature = "material-state")]
                    BeerLambertParameters::HaleQuerryWater25C => {
                        hasher.update(&[5]);
                        hasher.update(
                            fs_material::water_absorption::HaleQuerryWaterAbsorption::source_identity()
                                .as_bytes(),
                        );
                    }
                }
                hasher.update(&[match glass.provenance() {
                    GlassProvenance::Custom => 0,
                    GlassProvenance::RepresentativeBorosilicateV1 => 1,
                    GlassProvenance::RepresentativeCrownV1 => 2,
                    GlassProvenance::CharmsCorning7980V1 => 3,
                }]);
                match surface.roughness_alpha() {
                    None => hasher.update(&[0]),
                    Some(alpha) => {
                        hasher.update(&[1]);
                        update_material_scalar(&mut hasher, alpha);
                    }
                }
                if let Some(law) = surface.anisotropy() {
                    hasher.update(b"anisotropic-dielectric-ggx.v1");
                    for alpha in law.alphas() {
                        update_material_scalar(&mut hasher, alpha);
                    }
                    let axis = law.tangent_axis();
                    update_material_scalars(&mut hasher, [axis.x, axis.y, axis.z]);
                }
                if let Some(coating) = surface.coating() {
                    hasher.update(b"lossless-dielectric-coating.v1");
                    hasher.update(coating.content_identity().as_bytes());
                }
            }
            Self::Conductor { optics, surface } => {
                // Tags 0--2 are frozen legacy identities. Conductor is an
                // additive material family with independently versioned bits.
                hasher.update(&[3]);
                hasher.update(&CONDUCTOR_BSDF_SEMANTICS_VERSION.to_le_bytes());
                hasher.update(optics.content_identity().as_bytes());
                update_material_scalar(&mut hasher, surface.roughness_alpha());
            }
            Self::BrushedConductor { optics, detail } => {
                // Additive family tag 5 (4 is the tabulated dielectric
                // phase-index law above). The complete detail
                // identity binds every shading parameter, so an anisotropy
                // or spin-mark swap re-keys the material.
                hasher.update(&[5]);
                hasher.update(&BRUSHED_CONDUCTOR_BSDF_SEMANTICS_VERSION.to_le_bytes());
                hasher.update(optics.content_identity().as_bytes());
                hasher.update(detail.identity().as_bytes());
            }
        }
        hasher.finalize()
    }
}

fn update_material_scalars(hasher: &mut DomainHasher, values: [f64; 3]) {
    for value in values {
        update_material_scalar(hasher, value);
    }
}

fn update_material_scalar(hasher: &mut DomainHasher, value: f64) {
    hasher.update(&value.to_bits().to_le_bytes());
}

/// Scene geometry: a triangle mesh (BVH) or any certified chart
/// (sphere-traced SDF/F-rep through the default [S] backend surface hardened by
/// bead 8ll9).
pub enum Shape {
    /// Triangle mesh over the deterministic median-split BVH.
    Mesh(TriMesh),
    /// A certified-Lipschitz chart, sphere-traced.
    Chart(Box<dyn Chart>),
    /// Shared immutable chart/mesh placed by a validated proper-rigid transform.
    Instance(GeometryInstance),
    /// Shared immutable chart/mesh evaluated from a rigid trajectory at the
    /// current path's absolute shutter time.
    AnimatedInstance(AnimatedGeometryInstance),
}

/// One scene object.
pub struct Primitive {
    /// Geometry.
    pub shape: Shape,
    /// Surface scattering, including on emitting geometry. Use zero spectral
    /// diffuse reflectance for a purely emitting, nonreflecting opaque surface.
    pub material: Material,
    /// Emitted radiance: spectrum × scale (None = non-emissive).
    pub emission: Option<(LiftedSpectrum, f64)>,
}

/// Rectangular area-light metadata remains re-exported here for the existing
/// tracer API; validation and sampling live in [`crate::lighting`].
pub use crate::lighting::RectLight;

/// Pinhole camera. `half_tan` is tan(fov/2) supplied directly — the
/// library takes no trig on its API surface.
#[derive(Clone, Copy)]
pub struct Camera {
    /// Eye point.
    pub eye: Point3,
    /// Unit view direction.
    pub forward: Vec3,
    /// Unit up (orthogonal to forward).
    pub up: Vec3,
    /// tan(vertical fov / 2).
    pub half_tan: f64,
}

/// A renderable scene.
pub struct Scene {
    /// Objects (lights included as emissive primitives).
    pub primitives: Vec<Primitive>,
    /// Static rectangular emitters eligible for next-event estimation.
    pub lights: Vec<RectLight>,
    /// Optional canonical lat-long environment emitter.
    pub environment: Option<EnvironmentMap>,
    /// Camera.
    pub camera: Camera,
}

/// Render settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Settings {
    /// Image width (pixels).
    pub width: u32,
    /// Image height (pixels).
    pub height: u32,
    /// Samples per pixel.
    pub spp: u32,
    /// Maximum path depth (bounces).
    pub max_depth: u32,
    /// Pixel-dimension sampler.
    pub sampler: Sampler,
    /// Direct-lighting strategy.
    pub strategy: DirectStrategy,
    /// Stream seed (the replay identity).
    pub seed: u64,
}

/// Bit-affecting semantics of the deterministic adaptive stopping estimator.
///
/// Version 1 uses per-channel Welford means and second moments, checks only the
/// declared fixed sample checkpoints, and compares an IID standard-error
/// estimate against `absolute + relative * max(abs(mean), dark_floor)`. For
/// Owen-Sobol this same quantity is only a within-stream dispersion proxy; a
/// confidence interval would require independent scrambles.
pub const ADAPTIVE_SAMPLING_SEMANTICS_VERSION: u32 = 1;

/// Invalid adaptive policy or non-finite raw estimator state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdaptiveSamplingError {
    /// At least two samples are required before a sample variance exists.
    InvalidMinimumSamples,
    /// A decision batch must contain at least one sample.
    InvalidBatchSamples,
    /// [`Settings::spp`] was below the declared adaptive minimum.
    MaximumBelowMinimum,
    /// A tolerance was negative or non-finite.
    InvalidThreshold {
        /// Rejected policy field.
        field: &'static str,
    },
    /// A traced XYZ sample was non-finite.
    NonFiniteSample,
    /// A running sum, mean, or second moment became non-finite or invalid.
    InvalidMoment,
    /// The per-pixel sample counter overflowed.
    SampleCountOverflow,
}

impl core::fmt::Display for AdaptiveSamplingError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidMinimumSamples => {
                formatter.write_str("adaptive minimum samples must be at least two")
            }
            Self::InvalidBatchSamples => {
                formatter.write_str("adaptive decision batch must be nonzero")
            }
            Self::MaximumBelowMinimum => {
                formatter.write_str("render sample ceiling is below adaptive minimum")
            }
            Self::InvalidThreshold { field } => {
                write!(
                    formatter,
                    "adaptive threshold {field} must be finite and nonnegative"
                )
            }
            Self::NonFiniteSample => formatter.write_str("adaptive sample was non-finite"),
            Self::InvalidMoment => {
                formatter.write_str("adaptive running moment became non-finite or negative")
            }
            Self::SampleCountOverflow => {
                formatter.write_str("adaptive per-pixel sample count overflowed")
            }
        }
    }
}

impl core::error::Error for AdaptiveSamplingError {}

/// Deterministic raw-estimator stopping policy.
///
/// Decisions occur first at `minimum_samples`, then every `batch_samples`, and
/// finally at [`Settings::spp`] even when the ceiling is not batch-aligned.
/// Denoised pixels are deliberately absent from this API: only raw path
/// samples can satisfy the estimator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveSamplingConfig {
    minimum_samples: u32,
    batch_samples: u32,
    absolute_error: f64,
    relative_error: f64,
    dark_floor: f64,
}

impl AdaptiveSamplingConfig {
    /// Validate a deterministic adaptive policy.
    pub fn try_new(
        minimum_samples: u32,
        batch_samples: u32,
        absolute_error: f64,
        relative_error: f64,
        dark_floor: f64,
    ) -> Result<Self, AdaptiveSamplingError> {
        if minimum_samples < 2 {
            return Err(AdaptiveSamplingError::InvalidMinimumSamples);
        }
        if batch_samples == 0 {
            return Err(AdaptiveSamplingError::InvalidBatchSamples);
        }
        for (field, value) in [
            ("absolute_error", absolute_error),
            ("relative_error", relative_error),
            ("dark_floor", dark_floor),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(AdaptiveSamplingError::InvalidThreshold { field });
            }
        }
        let canonical_zero = |value: f64| if value == 0.0 { 0.0 } else { value };
        Ok(Self {
            minimum_samples,
            batch_samples,
            absolute_error: canonical_zero(absolute_error),
            relative_error: canonical_zero(relative_error),
            dark_floor: canonical_zero(dark_floor),
        })
    }

    /// First sample count at which convergence may be declared.
    #[must_use]
    pub const fn minimum_samples(self) -> u32 {
        self.minimum_samples
    }

    /// Spacing between deterministic decision checkpoints.
    #[must_use]
    pub const fn batch_samples(self) -> u32 {
        self.batch_samples
    }

    /// Per-channel absolute dispersion allowance in raw XYZ units.
    #[must_use]
    pub const fn absolute_error(self) -> f64 {
        self.absolute_error
    }

    /// Per-channel relative dispersion allowance.
    #[must_use]
    pub const fn relative_error(self) -> f64 {
        self.relative_error
    }

    /// Lower scale used by the relative term for dark channels.
    #[must_use]
    pub const fn dark_floor(self) -> f64 {
        self.dark_floor
    }

    fn validate_maximum(self, maximum_samples: u32) -> Result<(), AdaptiveSamplingError> {
        if maximum_samples < self.minimum_samples {
            Err(AdaptiveSamplingError::MaximumBelowMinimum)
        } else {
            Ok(())
        }
    }

    fn is_checkpoint(self, samples: u32, maximum_samples: u32) -> bool {
        samples == maximum_samples
            || (samples >= self.minimum_samples
                && (samples - self.minimum_samples).is_multiple_of(self.batch_samples))
    }

    fn accepts(self, dispersion: f64, mean: f64) -> bool {
        if !dispersion.is_finite() {
            return false;
        }
        if dispersion <= self.absolute_error {
            return true;
        }
        let scale = mean.abs().max(self.dark_floor);
        scale > 0.0 && (dispersion - self.absolute_error) / scale <= self.relative_error
    }
}

/// Bit-affecting semantics of independent-pilot production allocation.
///
/// Version 1 converts each pilot pixel's maximum per-channel sample variance
/// into a fixed production count using the declared absolute/relative error
/// scale and safety factor. The pilot is never included in the production
/// mean. Consequently, conditional on the completed pilot plan, production is
/// the ordinary fixed-count path estimator at every pixel.
pub const INDEPENDENT_PILOT_ALLOCATION_SEMANTICS_VERSION: u32 = 1;

/// Invalid independent-pilot allocation request or pilot state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndependentPilotAllocationError {
    /// The minimum production count was zero.
    ZeroMinimumSamples,
    /// The maximum production count was below the minimum.
    MaximumBelowMinimum,
    /// A threshold or safety factor was negative, zero where prohibited, or
    /// non-finite.
    InvalidParameter {
        /// Rejected configuration field.
        field: &'static str,
    },
    /// Pilot and production reused the same counter-stream seed.
    NonIndependentSeed,
    /// The pilot had no pixels or contained inconsistent retained planes.
    InvalidPilotShape,
    /// A pilot mean or variance was non-finite or otherwise invalid.
    InvalidPilotStatistics,
    /// Production render settings did not match the plan's shape, ceiling, or
    /// independent stream seed.
    ProductionSettingsMismatch,
}

impl core::fmt::Display for IndependentPilotAllocationError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::ZeroMinimumSamples => {
                formatter.write_str("production minimum samples must be nonzero")
            }
            Self::MaximumBelowMinimum => {
                formatter.write_str("production maximum samples are below the minimum")
            }
            Self::InvalidParameter { field } => write!(
                formatter,
                "independent-pilot allocation parameter {field} is invalid"
            ),
            Self::NonIndependentSeed => formatter.write_str(
                "pilot and production seeds must differ so pilot samples cannot enter or select the production stream",
            ),
            Self::InvalidPilotShape => {
                formatter.write_str("pilot film has inconsistent or empty pixel state")
            }
            Self::InvalidPilotStatistics => {
                formatter.write_str("pilot film contains invalid mean or variance state")
            }
            Self::ProductionSettingsMismatch => formatter.write_str(
                "production settings do not match the independent-pilot sample plan",
            ),
        }
    }
}

impl core::error::Error for IndependentPilotAllocationError {}

/// Quality target used to turn an independent pilot into fixed per-pixel
/// production counts.
///
/// For channel `c`, the target standard-error scale is
/// `absolute_error + relative_error * max(abs(pilot_mean[c]), dark_floor)`.
/// The estimated required count is `safety_factor^2 * variance[c] / scale^2`;
/// the largest channel requirement is rounded upward and clamped to the
/// declared sample interval. This is an allocation heuristic, not a confidence
/// interval: within-stream Owen-Sobol variance is not an IID error estimate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IndependentPilotAllocationConfig {
    minimum_samples: u32,
    maximum_samples: u32,
    absolute_error: f64,
    relative_error: f64,
    dark_floor: f64,
    safety_factor: f64,
}

impl IndependentPilotAllocationConfig {
    /// Validate an independent-pilot allocation policy.
    pub fn try_new(
        minimum_samples: u32,
        maximum_samples: u32,
        absolute_error: f64,
        relative_error: f64,
        dark_floor: f64,
        safety_factor: f64,
    ) -> Result<Self, IndependentPilotAllocationError> {
        if minimum_samples == 0 {
            return Err(IndependentPilotAllocationError::ZeroMinimumSamples);
        }
        if maximum_samples < minimum_samples {
            return Err(IndependentPilotAllocationError::MaximumBelowMinimum);
        }
        for (field, value) in [
            ("absolute_error", absolute_error),
            ("relative_error", relative_error),
            ("dark_floor", dark_floor),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(IndependentPilotAllocationError::InvalidParameter { field });
            }
        }
        if !safety_factor.is_finite() || safety_factor <= 0.0 {
            return Err(IndependentPilotAllocationError::InvalidParameter {
                field: "safety_factor",
            });
        }
        let canonical_zero = |value: f64| if value == 0.0 { 0.0 } else { value };
        Ok(Self {
            minimum_samples,
            maximum_samples,
            absolute_error: canonical_zero(absolute_error),
            relative_error: canonical_zero(relative_error),
            dark_floor: canonical_zero(dark_floor),
            safety_factor,
        })
    }

    /// Smallest fixed production count assigned to any pixel.
    #[must_use]
    pub const fn minimum_samples(self) -> u32 {
        self.minimum_samples
    }

    /// Largest fixed production count assigned to any pixel.
    #[must_use]
    pub const fn maximum_samples(self) -> u32 {
        self.maximum_samples
    }

    /// Absolute component of the per-channel pilot error scale.
    #[must_use]
    pub const fn absolute_error(self) -> f64 {
        self.absolute_error
    }

    /// Relative component of the per-channel pilot error scale.
    #[must_use]
    pub const fn relative_error(self) -> f64 {
        self.relative_error
    }

    /// Lower mean magnitude used by the relative component.
    #[must_use]
    pub const fn dark_floor(self) -> f64 {
        self.dark_floor
    }

    /// Multiplicative guard applied to the pilot standard deviation.
    #[must_use]
    pub const fn safety_factor(self) -> f64 {
        self.safety_factor
    }

    fn count_for(
        self,
        mean_xyz: [f64; 3],
        variance_xyz: [f64; 3],
    ) -> Result<u32, IndependentPilotAllocationError> {
        if mean_xyz.iter().any(|value| !value.is_finite())
            || variance_xyz
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(IndependentPilotAllocationError::InvalidPilotStatistics);
        }
        let safety_squared = self.safety_factor * self.safety_factor;
        let mut required = f64::from(self.minimum_samples);
        for channel in 0..3 {
            if variance_xyz[channel] == 0.0 {
                continue;
            }
            let scale = self.absolute_error
                + self.relative_error * mean_xyz[channel].abs().max(self.dark_floor);
            if scale == 0.0 {
                return Ok(self.maximum_samples);
            }
            required = required.max(safety_squared * variance_xyz[channel] / (scale * scale));
        }
        if required >= f64::from(self.maximum_samples) {
            return Ok(self.maximum_samples);
        }
        let truncated = required as u32;
        let rounded_up = truncated + u32::from(f64::from(truncated) < required);
        Ok(rounded_up.clamp(self.minimum_samples, self.maximum_samples))
    }
}

/// Why one adaptive pixel stopped consuming paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AdaptiveDecision {
    /// All three raw XYZ standard-error proxies met the declared threshold at
    /// a deterministic decision checkpoint.
    ErrorThreshold,
    /// The hard [`Settings::spp`] ceiling was reached without satisfying the
    /// threshold. When both happen at the final checkpoint,
    /// [`Self::ErrorThreshold`] wins so the decision records that the target
    /// was achieved.
    MaximumSamples,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AdaptivePixelAccumulator {
    sum_xyz: [f64; 3],
    mean_xyz: [f64; 3],
    m2_xyz: [f64; 3],
    samples: u32,
    decision: Option<AdaptiveDecision>,
}

impl AdaptivePixelAccumulator {
    pub(crate) const EMPTY: Self = Self {
        sum_xyz: [0.0; 3],
        mean_xyz: [0.0; 3],
        m2_xyz: [0.0; 3],
        samples: 0,
        decision: None,
    };

    pub(crate) fn push(&mut self, xyz: [f64; 3]) -> Result<(), AdaptiveSamplingError> {
        if xyz.iter().any(|value| !value.is_finite()) {
            return Err(AdaptiveSamplingError::NonFiniteSample);
        }
        let next_samples = self
            .samples
            .checked_add(1)
            .ok_or(AdaptiveSamplingError::SampleCountOverflow)?;
        let mut next_sum_xyz = self.sum_xyz;
        let mut next_mean_xyz = self.mean_xyz;
        let mut next_m2_xyz = self.m2_xyz;
        for channel in 0..3 {
            let next_sum = self.sum_xyz[channel] + xyz[channel];
            let delta = xyz[channel] - self.mean_xyz[channel];
            let next_mean = self.mean_xyz[channel] + delta / f64::from(next_samples);
            let next_m2 = delta.mul_add(xyz[channel] - next_mean, self.m2_xyz[channel]);
            if !next_sum.is_finite()
                || !next_mean.is_finite()
                || !next_m2.is_finite()
                || next_m2 < 0.0
            {
                return Err(AdaptiveSamplingError::InvalidMoment);
            }
            next_sum_xyz[channel] = next_sum;
            next_mean_xyz[channel] = next_mean;
            next_m2_xyz[channel] = if next_m2 == 0.0 { 0.0 } else { next_m2 };
        }
        self.sum_xyz = next_sum_xyz;
        self.mean_xyz = next_mean_xyz;
        self.m2_xyz = next_m2_xyz;
        self.samples = next_samples;
        Ok(())
    }

    pub(crate) fn mean_xyz(self) -> [f64; 3] {
        self.mean_xyz
    }

    pub(crate) const fn sample_count(self) -> u32 {
        self.samples
    }

    fn sample_variance_xyz(self) -> [f64; 3] {
        if self.samples < 2 {
            return [f64::INFINITY; 3];
        }
        let inverse = 1.0 / f64::from(self.samples - 1);
        self.m2_xyz.map(|m2| m2 * inverse)
    }

    pub(crate) fn dispersion_proxy_xyz(self) -> [f64; 3] {
        let inverse_samples = 1.0 / f64::from(self.samples.max(1));
        self.sample_variance_xyz()
            .map(|variance| det::sqrt(variance * inverse_samples))
    }

    fn meets(self, policy: AdaptiveSamplingConfig) -> bool {
        let mean = self.mean_xyz();
        self.dispersion_proxy_xyz()
            .into_iter()
            .zip(mean)
            .all(|(dispersion, mean)| policy.accepts(dispersion, mean))
    }

    fn decision(
        self,
        policy: AdaptiveSamplingConfig,
        maximum_samples: u32,
    ) -> Option<AdaptiveDecision> {
        if !policy.is_checkpoint(self.samples, maximum_samples) {
            return None;
        }
        if self.meets(policy) {
            Some(AdaptiveDecision::ErrorThreshold)
        } else if self.samples == maximum_samples {
            Some(AdaptiveDecision::MaximumSamples)
        } else {
            None
        }
    }
}

/// Largest admitted edge of one logical image tile. This is an allocation
/// guard, not a performance recommendation; cinematic quality profiles use
/// 32 x 32 tiles today.
pub const MAX_RENDER_TILE_EDGE: u32 = 4_096;
/// Defensive ceiling on renderer-created worker threads.
pub const MAX_RENDER_WORKERS: usize = 256;
const RENDER_TILE_KERNEL: &str = "fs-render/spectral-film-tile-v1";
const CINEMATIC_AOV_TILE_KERNEL: &str = "fs-render/cinematic-aov-tile-v1";
const FIXED_SAMPLE_CINEMATIC_AOV_TILE_KERNEL: &str = "fs-render/fixed-sample-cinematic-aov-tile-v1";
/// Independent tile program identity for the adaptive cinematic AOV path.
///
/// The adaptive stop decision remains local to each pixel and uses only the
/// raw XYZ Welford state.  The co-staged AOV tile observes that same accepted
/// prefix, but is deliberately not part of this kernel's decision identity.
const ADAPTIVE_CINEMATIC_AOV_TILE_KERNEL: &str = "fs-render/adaptive-cinematic-aov-tile-v1";
const PENDING_ADAPTIVE_RENDER_TILE_KERNEL: &str =
    "fs-render/pending-adaptive-spectral-film-tile-v1";

/// Invalid explicit tile-render execution policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderExecutionConfigError {
    /// A tile edge was zero or exceeded [`MAX_RENDER_TILE_EDGE`].
    InvalidTileShape,
    /// Worker count was zero or exceeded [`MAX_RENDER_WORKERS`].
    InvalidWorkerCount,
    /// The operation memory ceiling was zero.
    InvalidMemoryLimit,
    /// Explicit worker weights did not provide one positive value per worker.
    InvalidWorkerWeights,
    /// A job requested a worker count, scheduling weights, or execution mode
    /// different from the already-parked render crew.
    ParkedCrewMismatch,
    /// A resumable job was retried under a different execution mode than the
    /// one bound when its private state was created.
    ResumeModeMismatch {
        /// Mode bound into the pending job.
        expected: ExecMode,
        /// Mode supplied by the retry context.
        actual: ExecMode,
    },
    /// A resumable job was retried under a different admitted compute budget.
    ResumeBudgetMismatch,
    /// Image dimensions were zero or exceeded the frozen `u32` pixel-identity
    /// domain used by tracer-v1 random streams.
    InvalidImageDimensions,
}

impl core::fmt::Display for RenderExecutionConfigError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidTileShape => formatter.write_str("invalid render tile shape"),
            Self::InvalidWorkerCount => formatter.write_str("invalid render worker count"),
            Self::InvalidMemoryLimit => {
                formatter.write_str("invalid render operation memory limit")
            }
            Self::InvalidWorkerWeights => formatter.write_str("invalid render worker weights"),
            Self::ParkedCrewMismatch => {
                formatter.write_str("render job does not match the parked worker crew")
            }
            Self::ResumeModeMismatch { expected, actual } => write!(
                formatter,
                "pending render mode mismatch: expected {}, got {}",
                expected.name(),
                actual.name()
            ),
            Self::ResumeBudgetMismatch => {
                formatter.write_str("pending render budget differs from its admitted budget")
            }
            Self::InvalidImageDimensions => {
                formatter.write_str("image exceeds the tracer-v1 pixel identity domain")
            }
        }
    }
}

impl core::error::Error for RenderExecutionConfigError {}

/// Explicit, replayable execution policy for the tile-parallel tracer.
///
/// Tile geometry is independent of worker count. Worker weights affect only
/// scheduling, never the pixel/sample/dimension random stream or arithmetic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderExecutionConfig {
    tile_width: u32,
    tile_height: u32,
    workers: usize,
    memory_limit_bytes: u64,
    run_id: RunId,
    quantum_weights: Vec<u32>,
}

impl RenderExecutionConfig {
    /// Validate a bounded deterministic execution policy. An empty weight
    /// vector selects equal weights; use [`Self::with_quantum_weights`] for an
    /// explicit heterogeneous schedule.
    pub fn try_new(
        tile_width: u32,
        tile_height: u32,
        workers: usize,
        memory_limit_bytes: u64,
        run_id: RunId,
    ) -> Result<Self, RenderExecutionConfigError> {
        if tile_width == 0
            || tile_height == 0
            || tile_width > MAX_RENDER_TILE_EDGE
            || tile_height > MAX_RENDER_TILE_EDGE
        {
            return Err(RenderExecutionConfigError::InvalidTileShape);
        }
        if workers == 0 || workers > MAX_RENDER_WORKERS {
            return Err(RenderExecutionConfigError::InvalidWorkerCount);
        }
        if memory_limit_bytes == 0 {
            return Err(RenderExecutionConfigError::InvalidMemoryLimit);
        }
        Ok(Self {
            tile_width,
            tile_height,
            workers,
            memory_limit_bytes,
            run_id,
            quantum_weights: Vec::new(),
        })
    }

    /// Select one positive initial-share weight per worker. This is useful for
    /// heterogeneous cores and for proving schedule independence.
    pub fn with_quantum_weights(
        mut self,
        quantum_weights: Vec<u32>,
    ) -> Result<Self, RenderExecutionConfigError> {
        if quantum_weights.len() != self.workers || quantum_weights.contains(&0) {
            return Err(RenderExecutionConfigError::InvalidWorkerWeights);
        }
        self.quantum_weights = quantum_weights;
        Ok(self)
    }

    /// Logical tile width in pixels.
    #[must_use]
    pub const fn tile_width(&self) -> u32 {
        self.tile_width
    }

    /// Logical tile height in pixels.
    #[must_use]
    pub const fn tile_height(&self) -> u32 {
        self.tile_height
    }

    /// Worker count used to construct the throughput lane.
    #[must_use]
    pub const fn workers(&self) -> usize {
        self.workers
    }

    /// Hard operation-memory ceiling, including retained input film (for a
    /// progressive append), staging film, tile scratch, and executor metadata.
    #[must_use]
    pub const fn memory_limit_bytes(&self) -> u64 {
        self.memory_limit_bytes
    }

    /// Caller-ledgered logical run identity.
    #[must_use]
    pub const fn run_id(&self) -> RunId {
        self.run_id
    }

    /// Explicit scheduling weights, or an empty equal-weight request.
    #[must_use]
    pub fn quantum_weights(&self) -> &[u32] {
        &self.quantum_weights
    }
}

fn equivalent_quantum_weights(left: &[u32], right: &[u32], workers: usize) -> bool {
    left == right
        || (left.is_empty() && right.len() == workers && right.iter().all(|weight| *weight == 1))
        || (right.is_empty() && left.len() == workers && left.iter().all(|weight| *weight == 1))
}

/// Reusable worker topology for a sequence of render jobs.
///
/// Call [`Self::with_parked_crew_local`] once around an animation or batch.
/// The callback receives a [`ParkedRenderScope`] whose jobs wake the same
/// worker crew instead of spawning and joining threads for every frame.
pub struct RenderWorkerPool {
    pool: TilePool,
    mode: ExecMode,
    workers: usize,
    quantum_weights: Vec<u32>,
}

impl RenderWorkerPool {
    /// Probe host placement once and prepare a reusable pool. The scheduler
    /// seed affects placement only; pixel/sample random streams remain keyed
    /// exclusively by [`Settings::seed`].
    #[must_use]
    pub fn new(execution: &RenderExecutionConfig, mode: ExecMode, scheduler_seed: u64) -> Self {
        let pool = build_render_pool(execution, mode, scheduler_seed);
        Self {
            pool,
            mode,
            workers: execution.workers,
            quantum_weights: execution.quantum_weights.clone(),
        }
    }

    /// Park the configured workers for the complete callback. All render jobs
    /// issued through the supplied scope must use the same worker count,
    /// scheduling weights, and execution mode, but may choose their own tile
    /// shape, memory ceiling, and logical run identity.
    pub fn with_parked_crew_local<R>(
        &self,
        operation: impl FnOnce(&ParkedRenderScope<'_>) -> R,
    ) -> R {
        self.pool.with_parked_crew_local(|parked| {
            let scope = ParkedRenderScope {
                pool: parked,
                mode: self.mode,
                workers: self.workers,
                quantum_weights: &self.quantum_weights,
            };
            operation(&scope)
        })
    }
}

/// Callback-scoped renderer backed by an already-parked worker crew.
///
/// This value cannot escape [`RenderWorkerPool::with_parked_crew_local`], so
/// worker lifetime remains structurally joined even on unwind.
pub struct ParkedRenderScope<'a> {
    pool: &'a ParkedTilePool<'a, LocalTaskCaps>,
    mode: ExecMode,
    workers: usize,
    quantum_weights: &'a [u32],
}

impl ParkedRenderScope<'_> {
    fn validate_job(
        &self,
        cx: &Cx<'_>,
        execution: &RenderExecutionConfig,
    ) -> Result<(), RenderExecutionError> {
        if cx.mode() != self.mode
            || execution.workers != self.workers
            || !equivalent_quantum_weights(
                &execution.quantum_weights,
                self.quantum_weights,
                self.workers,
            )
        {
            return Err(RenderExecutionError::Config(
                RenderExecutionConfigError::ParkedCrewMismatch,
            ));
        }
        Ok(())
    }

    /// Calibrated jobs reuse the native parked crew while retaining their own
    /// bounded, atomic wave publication and typed physics-failure channel.
    #[cfg(feature = "photometry")]
    pub(crate) fn run_photometric_kernel<K: TileKernel<Out = ()>>(
        &self,
        cx: &Cx<'_>,
        kernel: &K,
        execution: &RenderExecutionConfig,
        lease: &OperationMemoryLease,
    ) -> Result<RunReport, RenderExecutionError> {
        self.validate_job(cx, execution)?;
        let (outcome, report) =
            self.pool
                .run_declared_leased_with_cx(cx, kernel, execution.run_id, lease);
        match outcome {
            Ok(()) => Ok(report),
            Err(RunError::Cancelled { .. }) => {
                Err(RenderExecutionError::Tracer(TracerError::Cancelled))
            }
            Err(error) => Err(RenderExecutionError::Executor(error)),
        }
    }

    /// Render a progressive static range on the parked crew.
    #[allow(clippy::too_many_arguments)]
    pub fn render_range(
        &self,
        scene: &Scene,
        cx: &Cx<'_>,
        settings: &Settings,
        film: &mut Film,
        from: u32,
        to: u32,
        execution: &RenderExecutionConfig,
    ) -> Result<RenderExecutionReport, RenderExecutionError> {
        self.validate_job(cx, execution)?;
        render_range_with_execution_impl(
            scene,
            cx,
            settings,
            film,
            from,
            to,
            None,
            CameraPath::Legacy,
            execution,
            self.pool,
        )
    }

    /// Render a progressive motion-blurred range on the parked crew.
    #[allow(clippy::too_many_arguments)]
    pub fn render_motion_range(
        &self,
        scene: &Scene,
        cx: &Cx<'_>,
        settings: &Settings,
        film: &mut Film,
        from: u32,
        to: u32,
        shutter: ShutterInterval,
        execution: &RenderExecutionConfig,
    ) -> Result<RenderExecutionReport, RenderExecutionError> {
        self.validate_job(cx, execution)?;
        render_range_with_execution_impl(
            scene,
            cx,
            settings,
            film,
            from,
            to,
            Some(shutter),
            CameraPath::Legacy,
            execution,
            self.pool,
        )
    }

    /// Render a progressive cinematic-camera range on the parked crew.
    #[allow(clippy::too_many_arguments)]
    pub fn render_cinematic_range(
        &self,
        scene: &Scene,
        camera: &AnimatedCamera,
        cut_side: CutSide,
        cx: &Cx<'_>,
        settings: &Settings,
        film: &mut Film,
        from: u32,
        to: u32,
        shutter: ShutterInterval,
        execution: &RenderExecutionConfig,
    ) -> Result<RenderExecutionReport, RenderExecutionError> {
        self.validate_job(cx, execution)?;
        let exposure = camera
            .admit_shutter(cx, shutter, cut_side)
            .map_err(TracerError::from)?;
        render_range_with_execution_impl(
            scene,
            cx,
            settings,
            film,
            from,
            to,
            Some(shutter),
            CameraPath::Cinematic { camera, exposure },
            execution,
            self.pool,
        )
    }

    /// Render a fresh static film on the parked crew.
    pub fn render(
        &self,
        scene: &Scene,
        cx: &Cx<'_>,
        settings: &Settings,
        execution: &RenderExecutionConfig,
    ) -> Result<RenderExecutionOutput, RenderExecutionError> {
        self.validate_job(cx, execution)?;
        render_fresh_with_execution_impl(
            scene,
            cx,
            settings,
            None,
            CameraPath::Legacy,
            execution,
            self.pool,
        )
    }

    /// Render a fresh motion-blurred film on the parked crew.
    pub fn render_motion(
        &self,
        scene: &Scene,
        cx: &Cx<'_>,
        settings: &Settings,
        shutter: ShutterInterval,
        execution: &RenderExecutionConfig,
    ) -> Result<RenderExecutionOutput, RenderExecutionError> {
        self.validate_job(cx, execution)?;
        render_fresh_with_execution_impl(
            scene,
            cx,
            settings,
            Some(shutter),
            CameraPath::Legacy,
            execution,
            self.pool,
        )
    }

    /// Render a fresh cinematic-camera film on the parked crew.
    #[allow(clippy::too_many_arguments)]
    pub fn render_cinematic(
        &self,
        scene: &Scene,
        camera: &AnimatedCamera,
        cut_side: CutSide,
        cx: &Cx<'_>,
        settings: &Settings,
        shutter: ShutterInterval,
        execution: &RenderExecutionConfig,
    ) -> Result<RenderExecutionOutput, RenderExecutionError> {
        self.validate_job(cx, execution)?;
        let exposure = camera
            .admit_shutter(cx, shutter, cut_side)
            .map_err(TracerError::from)?;
        render_fresh_with_execution_impl(
            scene,
            cx,
            settings,
            Some(shutter),
            CameraPath::Cinematic { camera, exposure },
            execution,
            self.pool,
        )
    }

    /// Render a complete cinematic frame with strategy-complete finite-light
    /// bidirectional path tracing on this parked worker crew. Logical work is
    /// partitioned by fixed sample blocks rather than image tiles because
    /// light-subpath camera connections may splat into arbitrary pixels.
    #[allow(clippy::too_many_arguments)]
    pub fn render_cinematic_bidirectional(
        &self,
        scene: &Scene,
        camera: &AnimatedCamera,
        cut_side: CutSide,
        cx: &Cx<'_>,
        settings: &Settings,
        shutter: ShutterInterval,
        execution: &RenderExecutionConfig,
    ) -> Result<BidirectionalRenderExecutionOutput, RenderExecutionError> {
        self.validate_job(cx, execution)?;
        bdpt::render_cinematic_bidirectional_execution_impl(
            scene,
            camera,
            cut_side,
            cx,
            settings,
            shutter,
            BidirectionalStrategySet::Complete,
            execution,
            self.pool,
        )
    }

    /// Render finite-light BDPT using an explicit admitted strategy set on
    /// this parked worker crew.
    #[allow(clippy::too_many_arguments)]
    pub fn render_cinematic_bidirectional_with_strategy_set(
        &self,
        scene: &Scene,
        camera: &AnimatedCamera,
        cut_side: CutSide,
        cx: &Cx<'_>,
        settings: &Settings,
        shutter: ShutterInterval,
        strategy_set: BidirectionalStrategySet,
        execution: &RenderExecutionConfig,
    ) -> Result<BidirectionalRenderExecutionOutput, RenderExecutionError> {
        self.validate_job(cx, execution)?;
        bdpt::render_cinematic_bidirectional_execution_impl(
            scene,
            camera,
            cut_side,
            cx,
            settings,
            shutter,
            strategy_set,
            execution,
            self.pool,
        )
    }

    /// Render a fresh cinematic production film with a discarded-pilot fixed
    /// sample plan on this already parked worker crew.
    #[allow(clippy::too_many_arguments)]
    pub fn render_cinematic_with_independent_pilot(
        &self,
        scene: &Scene,
        camera: &AnimatedCamera,
        cut_side: CutSide,
        cx: &Cx<'_>,
        settings: &Settings,
        plan: IndependentPilotSamplePlan,
        shutter: ShutterInterval,
        execution: &RenderExecutionConfig,
    ) -> Result<FixedSampleRenderOutput, RenderExecutionError> {
        self.validate_job(cx, execution)?;
        render_cinematic_with_independent_pilot_execution_impl(
            scene, camera, cut_side, cx, settings, plan, shutter, execution, self.pool,
        )
    }

    /// Render a fresh cinematic-camera film with exactly aligned AOVs on this
    /// already parked worker crew. The film remains private until all tiles,
    /// the executor drain, and the final cancellation checkpoint succeed.
    #[allow(clippy::too_many_arguments)]
    pub fn render_cinematic_with_aovs(
        &self,
        scene: &Scene,
        camera: &AnimatedCamera,
        cut_side: CutSide,
        cx: &Cx<'_>,
        settings: &Settings,
        shutter: ShutterInterval,
        config: CinematicAovConfig,
        execution: &RenderExecutionConfig,
    ) -> Result<CinematicAovExecutionOutput, CinematicAovExecutionError> {
        self.validate_job(cx, execution)
            .map_err(CinematicAovExecutionError::Execution)?;
        render_cinematic_with_aovs_execution_impl(
            scene, camera, cut_side, cx, settings, shutter, config, execution, self.pool,
        )
    }

    /// Render fixed-plan production beauty and exactly aligned cinematic AOVs
    /// on this already parked worker crew.
    #[allow(clippy::too_many_arguments)]
    pub fn render_cinematic_with_independent_pilot_aovs(
        &self,
        scene: &Scene,
        camera: &AnimatedCamera,
        cut_side: CutSide,
        cx: &Cx<'_>,
        settings: &Settings,
        plan: IndependentPilotSamplePlan,
        shutter: ShutterInterval,
        config: CinematicAovConfig,
        execution: &RenderExecutionConfig,
    ) -> Result<FixedSampleCinematicAovExecutionOutput, CinematicAovExecutionError> {
        self.validate_job(cx, execution)
            .map_err(CinematicAovExecutionError::Execution)?;
        render_cinematic_with_independent_pilot_aovs_execution_impl(
            scene, camera, cut_side, cx, settings, plan, shutter, config, execution, self.pool,
        )
    }

    /// Render a fresh adaptive cinematic-camera film with AOVs aligned to each
    /// pixel's exact accepted sample prefix on this already parked crew.
    ///
    /// As with the serial oracle, denoising and diagnostic AOVs observe the
    /// Welford-selected prefix but cannot affect its stopping decision.  No
    /// state becomes public unless every tile drains successfully.
    #[allow(clippy::too_many_arguments)]
    pub fn render_cinematic_adaptive_with_aovs(
        &self,
        scene: &Scene,
        camera: &AnimatedCamera,
        cut_side: CutSide,
        cx: &Cx<'_>,
        settings: &Settings,
        policy: AdaptiveSamplingConfig,
        shutter: ShutterInterval,
        config: CinematicAovConfig,
        execution: &RenderExecutionConfig,
    ) -> Result<AdaptiveCinematicAovExecutionOutput, CinematicAovExecutionError> {
        self.validate_job(cx, execution)
            .map_err(CinematicAovExecutionError::Execution)?;
        render_cinematic_adaptive_with_aovs_execution_impl(
            scene, camera, cut_side, cx, settings, policy, shutter, config, execution, self.pool,
        )
    }

    /// Render a fresh static adaptive film on the parked crew.
    pub fn render_adaptive(
        &self,
        scene: &Scene,
        cx: &Cx<'_>,
        settings: &Settings,
        policy: AdaptiveSamplingConfig,
        execution: &RenderExecutionConfig,
    ) -> Result<AdaptiveRenderOutput, RenderExecutionError> {
        self.validate_job(cx, execution)?;
        render_adaptive_parallel_impl(
            scene,
            cx,
            settings,
            policy,
            None,
            CameraPath::Legacy,
            execution,
            self.pool,
        )
    }

    /// Render a fresh legacy-camera motion adaptive film on the parked crew.
    #[allow(clippy::too_many_arguments)]
    pub fn render_motion_adaptive(
        &self,
        scene: &Scene,
        cx: &Cx<'_>,
        settings: &Settings,
        policy: AdaptiveSamplingConfig,
        shutter: ShutterInterval,
        execution: &RenderExecutionConfig,
    ) -> Result<AdaptiveRenderOutput, RenderExecutionError> {
        self.validate_job(cx, execution)?;
        render_adaptive_parallel_impl(
            scene,
            cx,
            settings,
            policy,
            Some(shutter),
            CameraPath::Legacy,
            execution,
            self.pool,
        )
    }

    /// Render a fresh cinematic-camera adaptive film on the parked crew.
    #[allow(clippy::too_many_arguments)]
    pub fn render_cinematic_adaptive(
        &self,
        scene: &Scene,
        camera: &AnimatedCamera,
        cut_side: CutSide,
        cx: &Cx<'_>,
        settings: &Settings,
        policy: AdaptiveSamplingConfig,
        shutter: ShutterInterval,
        execution: &RenderExecutionConfig,
    ) -> Result<AdaptiveRenderOutput, RenderExecutionError> {
        self.validate_job(cx, execution)?;
        let exposure = camera
            .admit_shutter(cx, shutter, cut_side)
            .map_err(TracerError::from)?;
        render_adaptive_parallel_impl(
            scene,
            cx,
            settings,
            policy,
            Some(shutter),
            CameraPath::Cinematic { camera, exposure },
            execution,
            self.pool,
        )
    }
}

/// Exact bounds of one row-major logical image tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderTileBounds {
    /// Inclusive x origin.
    pub x: u32,
    /// Inclusive y origin.
    pub y: u32,
    /// Width, clipped at the image edge.
    pub width: u32,
    /// Height, clipped at the image edge.
    pub height: u32,
}

/// Validated fixed logical tile layout, independent of worker count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderTileLayout {
    image_width: u32,
    image_height: u32,
    tile_width: u32,
    tile_height: u32,
    tiles_x: u32,
    tiles_y: u32,
    tile_count: u64,
}

impl RenderTileLayout {
    /// Plan row-major tiles and reject images outside tracer-v1's frozen
    /// `u32` pixel identity domain.
    pub fn try_new(
        image_width: u32,
        image_height: u32,
        tile_width: u32,
        tile_height: u32,
    ) -> Result<Self, RenderExecutionConfigError> {
        if image_width == 0 || image_height == 0 || image_width.checked_mul(image_height).is_none()
        {
            return Err(RenderExecutionConfigError::InvalidImageDimensions);
        }
        if tile_width == 0
            || tile_height == 0
            || tile_width > MAX_RENDER_TILE_EDGE
            || tile_height > MAX_RENDER_TILE_EDGE
        {
            return Err(RenderExecutionConfigError::InvalidTileShape);
        }
        let tiles_x = 1 + (image_width - 1) / tile_width;
        let tiles_y = 1 + (image_height - 1) / tile_height;
        let tile_count = u64::from(tiles_x) * u64::from(tiles_y);
        Ok(Self {
            image_width,
            image_height,
            tile_width,
            tile_height,
            tiles_x,
            tiles_y,
            tile_count,
        })
    }

    /// Number of logical tiles.
    #[must_use]
    pub const fn tile_count(self) -> u64 {
        self.tile_count
    }

    /// Image width bound into this layout.
    #[must_use]
    pub const fn image_width(self) -> u32 {
        self.image_width
    }

    /// Image height bound into this layout.
    #[must_use]
    pub const fn image_height(self) -> u32 {
        self.image_height
    }

    /// Unclipped logical tile width.
    #[must_use]
    pub const fn tile_width(self) -> u32 {
        self.tile_width
    }

    /// Unclipped logical tile height.
    #[must_use]
    pub const fn tile_height(self) -> u32 {
        self.tile_height
    }

    /// Number of tile columns.
    #[must_use]
    pub const fn tiles_x(self) -> u32 {
        self.tiles_x
    }

    /// Number of tile rows.
    #[must_use]
    pub const fn tiles_y(self) -> u32 {
        self.tiles_y
    }

    /// Bounds for a logical row-major tile ID.
    #[must_use]
    pub fn bounds(self, tile: u64) -> Option<RenderTileBounds> {
        if tile >= self.tile_count {
            return None;
        }
        let tile = u32::try_from(tile).ok()?;
        let tile_x = tile % self.tiles_x;
        let tile_y = tile / self.tiles_x;
        let x = tile_x * self.tile_width;
        let y = tile_y * self.tile_height;
        Some(RenderTileBounds {
            x,
            y,
            width: self.tile_width.min(self.image_width - x),
            height: self.tile_height.min(self.image_height - y),
        })
    }

    /// Exact pixel count in a half-open contiguous row-major tile range.
    ///
    /// This is constant-time even for a layout containing billions of tiny
    /// tiles, so resource admission never has to enumerate untrusted work.
    #[must_use]
    pub fn pixel_count_in_range(self, start: u64, end: u64) -> Option<u64> {
        if start > end || end > self.tile_count {
            return None;
        }
        let start_pixels = self.pixel_prefix(start)?;
        let end_pixels = self.pixel_prefix(end)?;
        end_pixels.checked_sub(start_pixels)
    }

    fn pixel_prefix(self, tile: u64) -> Option<u64> {
        if tile > self.tile_count {
            return None;
        }
        let tiles_x = u64::from(self.tiles_x);
        let row = tile / tiles_x;
        let column = tile % tiles_x;
        let row_origin = row.checked_mul(u64::from(self.tile_height))?;
        let completed_height = row_origin.min(u64::from(self.image_height));
        let completed_rows = completed_height.checked_mul(u64::from(self.image_width))?;
        let current_height = u64::from(self.image_height)
            .saturating_sub(row_origin)
            .min(u64::from(self.tile_height));
        let current_width = column
            .checked_mul(u64::from(self.tile_width))?
            .min(u64::from(self.image_width));
        completed_rows.checked_add(current_height.checked_mul(current_width)?)
    }
}

/// Structured failure of an explicit tile-render operation. Tracer/domain
/// failures remain distinct from memory admission and executor containment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RenderExecutionError {
    /// Invalid explicit policy or image layout.
    Config(RenderExecutionConfigError),
    /// Geometry, lighting, camera, or cancellation failure from the tracer.
    Tracer(TracerError),
    /// The hard operation-memory lease refused retained or staging storage.
    Memory(LeaseRefusal),
    /// A tile-local admitted allocation failed.
    Allocation(AllocError),
    /// Adaptive-policy validation or raw moment accumulation refused.
    Adaptive(AdaptiveSamplingError),
    /// Independent-pilot plan construction or production binding refused.
    SamplePlan(IndependentPilotAllocationError),
    /// The throughput lane contained a panic, spawn failure, or internal
    /// execution refusal and drained all children before returning.
    Executor(RunError),
    /// A defensive renderer invariant failed without publishing a film.
    Internal(&'static str),
}

impl core::fmt::Display for RenderExecutionError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Config(error) => write!(formatter, "tile render configuration refused: {error}"),
            Self::Tracer(error) => write!(formatter, "tile render refused: {error}"),
            Self::Memory(error) => write!(formatter, "tile render memory refused: {error}"),
            Self::Allocation(error) => write!(formatter, "tile render allocation refused: {error}"),
            Self::Adaptive(error) => write!(formatter, "adaptive render refused: {error}"),
            Self::SamplePlan(error) => {
                write!(formatter, "independent-pilot render refused: {error}")
            }
            Self::Executor(error) => write!(formatter, "tile render execution failed: {error}"),
            Self::Internal(detail) => write!(formatter, "tile render invariant failed: {detail}"),
        }
    }
}

impl core::error::Error for RenderExecutionError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Config(error) => Some(error),
            Self::Tracer(error) => Some(error),
            Self::Allocation(error) => Some(error),
            Self::Adaptive(error) => Some(error),
            Self::SamplePlan(error) => Some(error),
            Self::Executor(error) => Some(error),
            Self::Memory(_) | Self::Internal(_) => None,
        }
    }
}

impl From<TracerError> for RenderExecutionError {
    fn from(error: TracerError) -> Self {
        Self::Tracer(error)
    }
}

impl From<AdaptiveSamplingError> for RenderExecutionError {
    fn from(error: AdaptiveSamplingError) -> Self {
        Self::Adaptive(error)
    }
}

impl From<IndependentPilotAllocationError> for RenderExecutionError {
    fn from(error: IndependentPilotAllocationError) -> Self {
        Self::SamplePlan(error)
    }
}

impl From<Cancelled> for RenderExecutionError {
    fn from(_: Cancelled) -> Self {
        Self::Tracer(TracerError::Cancelled)
    }
}

/// Structured failure of deterministic tile-parallel cinematic AOV rendering.
/// AOV alignment and profile refusals remain distinct from executor, memory,
/// and tracer execution failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CinematicAovExecutionError {
    /// AOV admission, alignment, accumulation, or artifact-state refusal.
    Aov(CinematicAovError),
    /// Tile policy, operation-memory, tracer, or executor refusal.
    Execution(RenderExecutionError),
}

impl core::fmt::Display for CinematicAovExecutionError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Aov(error) => write!(formatter, "parallel cinematic AOV render refused: {error}"),
            Self::Execution(error) => error.fmt(formatter),
        }
    }
}

impl core::error::Error for CinematicAovExecutionError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Aov(error) => Some(error),
            Self::Execution(error) => Some(error),
        }
    }
}

impl From<CinematicAovError> for CinematicAovExecutionError {
    fn from(error: CinematicAovError) -> Self {
        Self::Aov(error)
    }
}

impl From<RenderExecutionError> for CinematicAovExecutionError {
    fn from(error: RenderExecutionError) -> Self {
        Self::Execution(error)
    }
}

/// Actionable measured report for one tile-render run. Timing fields are
/// diagnostics only and never enter image semantics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderExecutionReport {
    /// Fixed logical tile layout.
    pub layout: RenderTileLayout,
    /// Caller-requested worker ceiling.
    pub requested_workers: usize,
    /// Workers actually admitted for this tile count. The throughput lane
    /// never launches more workers than logical tiles.
    pub workers: usize,
    /// One-based attempt number for resumable jobs. Compatibility one-shot
    /// runs use one; no-work reports use zero.
    pub attempt_index: u64,
    /// Bytes charged for an already-retained progressive input film or a
    /// fixed per-pixel production count plan. Zero for ordinary fresh
    /// rendering and empty progressive ranges.
    pub retained_film_bytes: u64,
    /// Bytes charged for private all-or-nothing output state. A fresh uniform
    /// render owns one XYZ film payload; an adaptive render additionally owns
    /// its Welford, count, and decision AOVs.
    pub staging_film_bytes: u64,
    /// Worst-case concurrent tile/row pixel-accumulator scratch reserved before
    /// dispatch.
    pub tile_scratch_envelope_bytes: u64,
    /// Shared Sobol direction-state payload charged for this run; zero for IID.
    pub sampler_state_bytes: u64,
    /// Retained per-tile row-prefix checkpoint payload. Zero for the
    /// compatibility all-or-nothing APIs.
    pub progress_state_bytes: u64,
    /// Setup and admission wall time. Resumable jobs retain their original
    /// admission time in every later attempt report.
    pub setup_ns: u64,
    /// Throughput-lane wall time, including drain on failure.
    pub traversal_ns: u64,
    /// Sum of per-tile compute time across workers.
    pub tile_compute_ns: u64,
    /// Sum of per-tile staging-copy time across workers.
    pub tile_merge_ns: u64,
    /// Final failure-free film publication time.
    pub publication_ns: u64,
    /// Conservative worker-capacity time not accounted for by tile compute or
    /// staging copies. Scheduling and measurement overhead are included.
    pub idle_worker_ns: u64,
    /// Executor scheduling, completion, and cancellation diagnostics.
    pub executor: RunReport,
    /// Exact operation-memory admission trace after transient charges release.
    /// For a resumable job, counters and peak are cumulative from admission
    /// through this attempt. Executor and traversal/compute/merge/publication
    /// timings describe this attempt; `setup_ns` remains the initial resumable
    /// job admission time.
    pub memory: LeaseReceipt,
}

/// Fresh film plus the execution evidence that produced it.
#[derive(Debug, Clone, PartialEq)]
pub struct RenderExecutionOutput {
    /// Fully published film.
    pub film: Film,
    /// Tile, scheduling, timing, and memory evidence.
    pub report: RenderExecutionReport,
}

/// Fixed-plan variable-sample film plus execution evidence.
#[derive(Debug, Clone, PartialEq)]
pub struct FixedSampleRenderOutput {
    /// Fully published production-only film.
    pub film: FixedSampleFilm,
    /// Tile, scheduling, timing, and memory evidence.
    pub report: RenderExecutionReport,
}

/// Fully published aligned cinematic AOV film plus deterministic tile
/// execution evidence.
#[derive(Debug, PartialEq)]
pub struct CinematicAovExecutionOutput {
    /// Complete private-until-success beauty and aligned AOV state.
    pub film: CinematicAovFilm,
    /// Tile, scheduling, timing, and memory evidence.
    pub report: RenderExecutionReport,
}

/// Fully published adaptive cinematic AOV film plus the deterministic tile
/// execution evidence.  Each AOV sample is aligned to that pixel's terminal
/// Welford-selected prefix; `report` is observational and does not enter the
/// raw estimator or adaptive decision semantics.
#[derive(Debug, PartialEq)]
pub struct AdaptiveCinematicAovExecutionOutput {
    /// Complete private-until-success adaptive beauty and aligned AOV state.
    pub film: AdaptiveCinematicAovFilm,
    /// Tile, scheduling, timing, and memory evidence.
    pub report: RenderExecutionReport,
}

/// Fully published fixed-plan production beauty and aligned AOVs plus tile
/// execution evidence.
#[derive(Debug, PartialEq)]
pub struct FixedSampleCinematicAovExecutionOutput {
    /// Production-only variable-count beauty and exactly matching guides.
    pub film: FixedSampleCinematicAovFilm,
    /// Tile, scheduling, timing, and memory evidence.
    pub report: RenderExecutionReport,
}

/// Adaptive film plus execution evidence and exact raw path-count summary.
#[derive(Debug, Clone, PartialEq)]
pub struct AdaptiveRenderOutput {
    /// Fully published adaptive film and statistical AOVs.
    pub film: AdaptiveFilm,
    /// Tile, scheduling, timing, and memory evidence.
    pub report: RenderExecutionReport,
}

impl AdaptiveRenderOutput {
    /// Deterministic aggregate of the authoritative film sample-count and
    /// decision maps.
    #[must_use]
    pub fn summary(&self) -> AdaptiveRenderSummary {
        self.film.summary()
    }
}

/// Public progress of one opaque in-memory render job. Counts never expose a
/// partially updated film.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderProgress {
    /// Tile rows committed atomically into the private eventual film.
    pub committed_tile_rows: u64,
    /// Total tile rows in the fixed logical layout.
    pub total_tile_rows: u64,
    /// Tiles whose every row is committed.
    pub completed_tiles: u64,
    /// Total logical tiles.
    pub total_tiles: u64,
    /// Execution API attempts already made, including failed, cancelled, and
    /// completed-job calls that require no worker dispatch.
    pub attempts: u64,
}

struct PendingRenderState {
    xyz: Vec<[f64; 3]>,
    next_row: Vec<u32>,
}

struct PendingAdaptiveRenderState {
    film: AdaptiveRenderState,
    next_row: Vec<u32>,
}

/// Opaque, single-buffer fresh render that can retain completed row prefixes
/// across cancellation or a contained worker failure.
///
/// The job borrows its exact scene/camera assets and owns its settings,
/// execution policy, mode, and budget, eventual film buffer, and row-prefix
/// checkpoints. Resume therefore cannot substitute a different scene, sample
/// range, layout, mode, budget, or `RunId`. The only public image is returned
/// after complete success.
#[must_use = "resume or retain the pending render; dropping it discards private progress"]
pub struct PendingRender<'assets> {
    scene: &'assets Scene,
    lighting: SceneLighting<'assets>,
    settings: Settings,
    shutter: Option<ShutterInterval>,
    camera_path: CameraPath<'assets>,
    requested_mode: FilmTimeMode,
    execution_mode: ExecMode,
    execution_budget: Budget,
    execution: RenderExecutionConfig,
    layout: RenderTileLayout,
    state: Mutex<PendingRenderState>,
    sobol: Option<Sobol>,
    path_sobol: Option<Sobol>,
    lease: OperationMemoryLease,
    film_charge: Option<LeaseCharge>,
    progress_charge: Option<LeaseCharge>,
    sampler_charge: Option<LeaseCharge>,
    film_bytes: u64,
    progress_state_bytes: u64,
    sampler_state_bytes: u64,
    setup_ns: u64,
    attempts: u64,
}

/// Failed/cancelled attempt that retains the opaque job and its committed row
/// prefixes for an exact retry under a fresh `Cx` cancellation authority.
#[must_use = "inspect or resume the suspension; dropping it discards private progress"]
pub struct RenderSuspension<'assets> {
    work: PendingRender<'assets>,
    cause: RenderExecutionError,
    attempt: RenderExecutionReport,
}

/// Successful bounded render attempt that intentionally yielded at a
/// row-atomic safe point without publishing a partial film.
#[must_use = "checkpoint or resume the yielded render; dropping it discards private progress"]
pub struct RenderCheckpointYield<'assets> {
    work: PendingRender<'assets>,
    attempt: RenderExecutionReport,
}

/// Opaque adaptive render that retains only complete tile-row prefixes across
/// cancellation or contained worker failure.
///
/// The exact scene/camera assets, settings, adaptive policy, estimator
/// version, sampler stream, execution mode, budget, layout, and `RunId` are
/// bound at construction. No partial row or public film is observable.
#[must_use = "resume or retain the pending adaptive render; dropping it discards private progress"]
pub struct PendingAdaptiveRender<'assets> {
    scene: &'assets Scene,
    lighting: SceneLighting<'assets>,
    settings: Settings,
    policy: AdaptiveSamplingConfig,
    shutter: Option<ShutterInterval>,
    camera_path: CameraPath<'assets>,
    requested_mode: FilmTimeMode,
    execution_mode: ExecMode,
    execution_budget: Budget,
    execution: RenderExecutionConfig,
    layout: RenderTileLayout,
    state: Mutex<PendingAdaptiveRenderState>,
    sobol: Option<Sobol>,
    path_sobol: Option<Sobol>,
    lease: OperationMemoryLease,
    state_charge: Option<LeaseCharge>,
    progress_charge: Option<LeaseCharge>,
    sampler_charge: Option<LeaseCharge>,
    state_bytes: u64,
    progress_state_bytes: u64,
    sampler_state_bytes: u64,
    setup_ns: u64,
    attempts: u64,
}

/// Failed/cancelled adaptive attempt retaining the exact private job for a
/// later retry.
#[must_use = "inspect or resume the adaptive suspension; dropping it discards private progress"]
pub struct AdaptiveRenderSuspension<'assets> {
    work: PendingAdaptiveRender<'assets>,
    cause: RenderExecutionError,
    attempt: RenderExecutionReport,
}

/// Successful bounded adaptive attempt that intentionally yielded at a
/// row-atomic safe point without publishing partial estimator AOVs.
#[must_use = "checkpoint or resume the yielded adaptive render; dropping it discards private progress"]
pub struct AdaptiveRenderCheckpointYield<'assets> {
    work: PendingAdaptiveRender<'assets>,
    attempt: RenderExecutionReport,
}

impl core::fmt::Debug for PendingRender<'_> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("PendingRender")
            .field("settings", &self.settings)
            .field("execution", &self.execution)
            .field("layout", &self.layout)
            .field("progress", &self.progress())
            .finish_non_exhaustive()
    }
}

impl core::fmt::Debug for RenderSuspension<'_> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("RenderSuspension")
            .field("cause", &self.cause)
            .field("attempt", &self.attempt)
            .field("progress", &self.progress())
            .finish_non_exhaustive()
    }
}

impl core::fmt::Debug for RenderCheckpointYield<'_> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("RenderCheckpointYield")
            .field("attempt", &self.attempt)
            .field("progress", &self.progress())
            .finish_non_exhaustive()
    }
}

impl core::fmt::Debug for PendingAdaptiveRender<'_> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("PendingAdaptiveRender")
            .field("settings", &self.settings)
            .field("policy", &self.policy)
            .field("execution", &self.execution)
            .field("layout", &self.layout)
            .field("progress", &self.progress())
            .finish_non_exhaustive()
    }
}

impl core::fmt::Debug for AdaptiveRenderSuspension<'_> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("AdaptiveRenderSuspension")
            .field("cause", &self.cause)
            .field("attempt", &self.attempt)
            .field("progress", &self.progress())
            .finish_non_exhaustive()
    }
}

impl core::fmt::Debug for AdaptiveRenderCheckpointYield<'_> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("AdaptiveRenderCheckpointYield")
            .field("attempt", &self.attempt)
            .field("progress", &self.progress())
            .finish_non_exhaustive()
    }
}

impl<'assets> RenderSuspension<'assets> {
    /// Structured cause of the most recent attempt.
    #[must_use]
    pub const fn cause(&self) -> &RenderExecutionError {
        &self.cause
    }

    /// Drain, timing, and progress evidence for the most recent attempt.
    /// Memory counters are job-cumulative through that attempt, and a
    /// suspended job legitimately retains nonzero lease bytes.
    #[must_use]
    pub const fn attempt_report(&self) -> &RenderExecutionReport {
        &self.attempt
    }

    /// Current opaque progress without exposing film pixels.
    #[must_use]
    pub fn progress(&self) -> RenderProgress {
        self.work.progress()
    }

    /// Recover the pending job for a later retry.
    #[must_use]
    pub fn into_pending(self) -> PendingRender<'assets> {
        self.work
    }
}

impl<'assets> RenderCheckpointYield<'assets> {
    /// Drain/timing evidence for the successful bounded attempt.
    #[must_use]
    pub const fn attempt_report(&self) -> &RenderExecutionReport {
        &self.attempt
    }

    /// Row-atomic progress retained by the opaque pending job.
    #[must_use]
    pub fn progress(&self) -> RenderProgress {
        self.work.progress()
    }

    /// Recover the pending job for durable checkpointing or another attempt.
    #[must_use]
    pub fn into_pending(self) -> PendingRender<'assets> {
        self.work
    }
}

impl<'assets> AdaptiveRenderSuspension<'assets> {
    /// Structured cause of the most recent adaptive attempt.
    #[must_use]
    pub const fn cause(&self) -> &RenderExecutionError {
        &self.cause
    }

    /// Drain, timing, and cumulative memory evidence for the last attempt.
    #[must_use]
    pub const fn attempt_report(&self) -> &RenderExecutionReport {
        &self.attempt
    }

    /// Current opaque row/tile progress.
    #[must_use]
    pub fn progress(&self) -> RenderProgress {
        self.work.progress()
    }

    /// Recover the exact pending adaptive job for retry.
    #[must_use]
    pub fn into_pending(self) -> PendingAdaptiveRender<'assets> {
        self.work
    }
}

impl<'assets> AdaptiveRenderCheckpointYield<'assets> {
    /// Drain/timing evidence for the successful bounded adaptive attempt.
    #[must_use]
    pub const fn attempt_report(&self) -> &RenderExecutionReport {
        &self.attempt
    }

    /// Row-atomic progress retained by the opaque adaptive job.
    #[must_use]
    pub fn progress(&self) -> RenderProgress {
        self.work.progress()
    }

    /// Recover the pending job for durable checkpointing or another attempt.
    #[must_use]
    pub fn into_pending(self) -> PendingAdaptiveRender<'assets> {
        self.work
    }
}

/// Fail-closed spectral-tracer diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TracerError {
    /// The supplied execution context requested cancellation.
    Cancelled,
    /// A chart backend stopped in a state other than a clean miss or certified
    /// residual hit.
    BackendFailure(TraceTermination),
    /// A chart returned a terminal result without retaining its typed
    /// no-tunneling claim. Uncertified misses are not geometry absence.
    UncertifiedTrace,
    /// A used chart departure could not establish native separation or
    /// clearance from another surface within its bounded work envelope.
    BoundaryDeparture(crate::charts::proximity::ProximityError),
    /// A progressive sample range had its exclusive end before its start.
    InvalidRange {
        /// Inclusive start of the rejected sample range.
        from: u32,
        /// Exclusive end of the rejected sample range.
        to: u32,
    },
    /// Render dimensions or a public film buffer were structurally invalid or
    /// could not be allocated without exceeding address-space bounds.
    InvalidInput,
    /// Shading requires a finite surface normal; no arbitrary fallback normal
    /// may be minted.
    MissingNormal,
    /// Instance construction, placement, hit data, or object IDs were invalid.
    InvalidInstance,
    /// The accepted instance hit could not form a valid stable surface record.
    MotionVector(MotionVectorError),
    /// An animated instance was supplied to a static render entry point.
    MissingRayTime,
    /// The resolved shutter extends beyond an animated instance trajectory.
    MotionOutsideTrajectory,
    /// A progressive append attempted to mix static, legacy-motion, or
    /// cinematic samples, or changed the admitted shutter, stream, or shot.
    ProgressiveTimeModeMismatch,
    /// The v1 NEE light is static metadata and cannot name animated geometry.
    AnimatedLightUnsupported,
    /// Legacy refusal retained for error compatibility. Native bidirectional
    /// transport now retains brushed frames and supports their importance adjoint.
    BrushedConductorUnsupported,
    /// The bidirectional light-source construction does not yet sample thermal
    /// surfaces. Ordinary camera-path transport supports this material.
    ThermalSurfaceUnsupported,
    /// The gray/diffuse Planck law is defined for an exterior vacuum/air side;
    /// emission into an active dielectric needs a different radiative model.
    ThermalSurfaceMediumUnsupported,
    /// A primitive supplied both a physical thermal material and another
    /// emission value, which would bypass or duplicate its physical spectrum.
    DuplicateThermalEmission,
    /// Rectangular light metadata did not name a matching emissive primitive.
    LightPrimitiveMismatch {
        /// Primitive index named by the rejected light.
        light_primitive: usize,
    },
    /// A cinematic camera was malformed, evaluated outside its admitted shot,
    /// or cancelled. The nested error retains ranked admission fixes.
    Camera(CameraError),
    /// Validated dielectric evaluation unexpectedly refused.
    Dielectric(DielectricError),
    /// Validated conductor evaluation unexpectedly refused.
    Conductor(ConductorError),
    /// Lighting artifact, selection, or probability admission refused.
    Lighting(LightingError),
    /// Accepted scene states or their exposure/preparation budget were invalid.
    SceneExposure(SceneExposureError),
    /// A physical field could not be bound to its dielectric region.
    #[cfg(feature = "volumes")]
    SceneMedia(SceneMediaError),
    /// A calibrated fixture connection exceeded its admitted physical domain.
    #[cfg(feature = "photometry")]
    FixtureConnection {
        /// Fixture in caller order.
        source: usize,
        /// Stable reason for refusing the connection.
        reason: &'static str,
    },
    /// A calibrated source refused spectral or angular evaluation.
    #[cfg(feature = "photometry")]
    FixtureSource(crate::photometry::source::SourceError),
    /// A calibrated path segment exceeded the declared metre-valued range.
    #[cfg(feature = "photometry")]
    FixturePathRange,
    /// Borrowed density/temperature transport refused a ray, field or budget.
    #[cfg(feature = "volumes")]
    Volume(crate::volumes::transport::VolumeTransportError),
    /// Accepted physical history does not cover an exposure or is malformed.
    #[cfg(feature = "volumes")]
    MediumTimeline(crate::volumes::transport::timeline::TimelineError),
    /// Participating-cell transport cannot yet follow the curved
    /// multi-interface paths used by the dielectric NEE connectors.
    #[cfg(feature = "volumes")]
    VolumeDielectricUnsupported,
    /// An encountered dielectric boundary violated strict LIFO nesting or was
    /// oriented as an exit while the path remained in ambient air.
    MediumStackMismatch {
        /// Boundary primitive being processed.
        boundary_primitive: usize,
        /// Active top boundary, if any.
        active_boundary: Option<usize>,
    },
    /// The defensive nested-medium ceiling was exceeded.
    MediumStackOverflow,
    /// Launch-point membership or nesting could not be established without
    /// guessing a dielectric medium.
    InitialMedium {
        /// Boundary requiring repair or a supported containment witness.
        boundary_primitive: usize,
        /// Stable refusal class.
        reason: &'static str,
    },
    /// A direct-light sample first encountered a dielectric, but the geometry
    /// or material was outside both exact smooth homogeneous connector classes:
    /// the analytic parallel slab and the finite convex planar manifold.
    /// Treating an unsupported transparent blocker as either opaque or
    /// undeviating would bias the raw estimator.
    UnsupportedSlabNee {
        /// First dielectric primitive on the attempted connection.
        boundary_primitive: usize,
        /// Stable, actionable refusal class.
        reason: &'static str,
    },
    /// A ray missed all geometry while still inside a declared closed medium.
    UnclosedMedium {
        /// Active top boundary at the miss.
        boundary_primitive: usize,
        /// Integrator operation whose ray escaped the declared closed medium.
        context: &'static str,
        /// Film pixel's deterministic linear index.
        pixel: u32,
        /// Deterministic sample index within the pixel.
        sample: u32,
        /// Path depth at which the invalid miss occurred.
        depth: u32,
        /// Active spectral lane after a dispersive split, if any.
        active_lane: Option<usize>,
        /// Exact IEEE-754 bits of the escaped ray origin.
        origin_bits: [u64; 3],
        /// Exact IEEE-754 bits of the escaped ray direction.
        direction_bits: [u64; 3],
        /// Geometric surface normal at a next-event shadow-ray spawn, if any.
        geometric_normal_bits: Option<[u64; 3]>,
        /// Incident path direction at a next-event shadow-ray spawn, if any.
        incident_direction_bits: Option<[u64; 3]>,
        /// Oriented-normal dot shadow-direction bits, if applicable.
        shadow_side_dot_bits: Option<u64>,
    },
}

impl core::fmt::Display for TracerError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Cancelled => formatter.write_str("spectral render cancelled"),
            Self::BackendFailure(termination) => {
                write!(formatter, "chart backend stopped with {termination:?}")
            }
            Self::UncertifiedTrace => {
                formatter.write_str("chart backend produced an uncertified trace result")
            }
            Self::BoundaryDeparture(error) => {
                write!(formatter, "chart boundary departure is unresolved: {error:?}")
            }
            Self::InvalidRange { from, to } => {
                write!(formatter, "invalid progressive sample range {from}..{to}")
            }
            Self::InvalidInput => formatter.write_str("invalid spectral render input"),
            Self::MissingNormal => formatter.write_str("surface hit has no finite normal"),
            Self::InvalidInstance => formatter.write_str("invalid rigid render instance"),
            Self::MotionVector(error) => write!(
                formatter,
                "primary motion/AOV surface record refused: {error}"
            ),
            Self::MissingRayTime => {
                formatter.write_str("animated render instance requires explicit shutter time")
            }
            Self::MotionOutsideTrajectory => {
                formatter.write_str("render shutter lies outside an instance trajectory")
            }
            Self::ProgressiveTimeModeMismatch => {
                formatter.write_str("progressive film camera/time checkpoint mismatch")
            }
            Self::BrushedConductorUnsupported => {
                formatter.write_str("bidirectional transport does not support brushed conductors")
            }
            Self::ThermalSurfaceUnsupported => formatter
                .write_str("bidirectional transport does not support diffuse thermal sources"),
            Self::ThermalSurfaceMediumUnsupported => {
                formatter.write_str("diffuse thermal emission requires an exterior vacuum/air side")
            }
            Self::DuplicateThermalEmission => {
                formatter.write_str("a diffuse thermal surface must own its primitive's emission")
            }
            Self::AnimatedLightUnsupported => {
                formatter.write_str("animated area-light geometry is unsupported")
            }
            Self::LightPrimitiveMismatch { light_primitive } => write!(
                formatter,
                "area light does not match emissive primitive {light_primitive}"
            ),
            Self::Camera(error) => write!(formatter, "cinematic camera refused: {error}"),
            Self::Dielectric(error) => write!(formatter, "dielectric transport refused: {error}"),
            Self::Conductor(error) => write!(formatter, "conductor transport refused: {error}"),
            Self::Lighting(error) => write!(formatter, "scene lighting refused: {error}"),
            Self::SceneExposure(error) => write!(formatter, "scene exposure refused: {error}"),
            #[cfg(feature = "volumes")]
            Self::SceneMedia(error) => write!(formatter, "scene media refused: {error}"),
            #[cfg(feature = "photometry")]
            Self::FixtureConnection { source, reason } => {
                write!(formatter, "fixture {source} connection refused: {reason}")
            }
            #[cfg(feature = "photometry")]
            Self::FixtureSource(error) => write!(formatter, "fixture source refused: {error}"),
            #[cfg(feature = "photometry")]
            Self::FixturePathRange => {
                formatter.write_str("calibrated path exceeds its distance budget")
            }
            #[cfg(feature = "volumes")]
            Self::Volume(error) => write!(formatter, "scene medium refused: {error}"),
            #[cfg(feature = "volumes")]
            Self::MediumTimeline(error) => write!(formatter, "medium exposure refused: {error}"),
            #[cfg(feature = "volumes")]
            Self::VolumeDielectricUnsupported => formatter
                .write_str("physical scene media do not yet support dielectric boundary transport"),
            Self::MediumStackMismatch {
                boundary_primitive,
                active_boundary,
            } => write!(
                formatter,
                "dielectric boundary {boundary_primitive} violated LIFO nesting; active boundary {active_boundary:?}"
            ),
            Self::MediumStackOverflow => formatter.write_str("dielectric medium stack overflow"),
            Self::InitialMedium {
                boundary_primitive,
                reason,
            } => write!(
                formatter,
                "initial dielectric medium for boundary {boundary_primitive} refused: {reason}"
            ),
            Self::UnsupportedSlabNee {
                boundary_primitive,
                reason,
            } => write!(
                formatter,
                "smooth parallel-slab next-event connection through dielectric boundary {boundary_primitive} refused: {reason}"
            ),
            Self::UnclosedMedium {
                boundary_primitive,
                context,
                pixel,
                sample,
                depth,
                active_lane,
                origin_bits,
                direction_bits,
                geometric_normal_bits,
                incident_direction_bits,
                shadow_side_dot_bits,
            } => {
                let origin = origin_bits.map(f64::from_bits);
                let direction = direction_bits.map(f64::from_bits);
                let geometric_normal = geometric_normal_bits.map(|bits| bits.map(f64::from_bits));
                let incident_direction =
                    incident_direction_bits.map(|bits| bits.map(f64::from_bits));
                let shadow_side_dot = shadow_side_dot_bits.map(f64::from_bits);
                write!(
                    formatter,
                    "ray missed while still inside dielectric boundary {boundary_primitive}; context={context} pixel={pixel} sample={sample} depth={depth} active_lane={active_lane:?} origin={origin:?} direction={direction:?} geometric_normal={geometric_normal:?} incident_direction={incident_direction:?} shadow_side_dot={shadow_side_dot:?}"
                )
            }
        }
    }
}

impl core::error::Error for TracerError {}

impl From<Cancelled> for TracerError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

impl From<InstanceError> for TracerError {
    fn from(error: InstanceError) -> Self {
        match error {
            InstanceError::Cancelled => Self::Cancelled,
            InstanceError::BackendFailure(termination) => Self::BackendFailure(termination),
            InstanceError::UncertifiedTrace => Self::UncertifiedTrace,
            InstanceError::MissingNormal => Self::MissingNormal,
            InstanceError::InvalidTransform
            | InstanceError::InvalidObjectId
            | InstanceError::InvalidGeometryIdentity
            | InstanceError::DuplicateObjectId
            | InstanceError::TooManyInstances
            | InstanceError::InvalidIntersectionInput
            | InstanceError::InvalidHit => Self::InvalidInstance,
        }
    }
}

impl From<AnimatedInstanceError> for TracerError {
    fn from(error: AnimatedInstanceError) -> Self {
        match error {
            AnimatedInstanceError::Cancelled => Self::Cancelled,
            AnimatedInstanceError::ShutterOutsideTrajectory
            | AnimatedInstanceError::Extrapolation => Self::MotionOutsideTrajectory,
            AnimatedInstanceError::Instance(error) => error.into(),
            AnimatedInstanceError::EmptyTrajectory
            | AnimatedInstanceError::InvalidKeyframeTime
            | AnimatedInstanceError::InvalidKeyframeVelocity
            | AnimatedInstanceError::NonIncreasingKeyframeTime
            | AnimatedInstanceError::InvalidEvaluationTime
            | AnimatedInstanceError::InvalidInterpolation => Self::InvalidInstance,
        }
    }
}

impl From<MotionVectorError> for TracerError {
    fn from(error: MotionVectorError) -> Self {
        match error {
            MotionVectorError::Cancelled => Self::Cancelled,
            other => Self::MotionVector(other),
        }
    }
}

impl From<CameraError> for TracerError {
    fn from(error: CameraError) -> Self {
        match error {
            CameraError::Cancelled => Self::Cancelled,
            other => Self::Camera(other),
        }
    }
}

impl From<DielectricError> for TracerError {
    fn from(error: DielectricError) -> Self {
        Self::Dielectric(error)
    }
}

impl From<ConductorError> for TracerError {
    fn from(error: ConductorError) -> Self {
        Self::Conductor(error)
    }
}

impl From<LightingError> for TracerError {
    fn from(error: LightingError) -> Self {
        match error {
            LightingError::Cancelled => Self::Cancelled,
            other => Self::Lighting(other),
        }
    }
}

#[cfg(feature = "volumes")]
impl From<crate::volumes::transport::VolumeTransportError> for TracerError {
    fn from(error: crate::volumes::transport::VolumeTransportError) -> Self {
        match error {
            crate::volumes::transport::VolumeTransportError::Cancelled => Self::Cancelled,
            other => Self::Volume(other),
        }
    }
}

/// Time semantics already committed to a progressive film.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FilmTimeMode {
    /// No non-empty sample range has committed yet.
    Uninitialized,
    /// Samples came from the legacy static render path.
    Static,
    /// Samples came from one exact admitted shutter and render stream.
    Motion {
        /// Complete shutter definition used by every committed path.
        shutter: ShutterInterval,
        /// Render seed that domain-separated the shutter-time stream.
        stream_identity: u64,
    },
    /// Samples came from one admitted cinematic-camera shot. The stable shot
    /// ID prevents progressive appends from crossing a hard-cut side or
    /// silently switching between legacy and cinematic ray generation.
    Cinematic {
        /// Complete shutter definition used by every committed path.
        shutter: ShutterInterval,
        /// Render seed that domain-separated shutter and lens streams.
        stream_identity: u64,
        /// Stable nonzero identity of the shot that owns the exposure.
        shot_id: u64,
    },
}

/// Accumulated CIE XYZ film: `spp` samples summed per pixel (divide on
/// output). Checkpointable: rendering samples `[a, b)` then `[b, c)`
/// into the same film equals rendering `[a, c)` bitwise.
#[derive(Debug, Clone, PartialEq)]
pub struct Film {
    /// Width.
    pub width: u32,
    /// Height.
    pub height: u32,
    /// Row-major XYZ sums.
    pub xyz: Vec<[f64; 3]>,
    /// Samples accumulated so far.
    pub spp_done: u32,
    /// Camera path and exact-shutter provenance required for the next append.
    pub time_mode: FilmTimeMode,
}

impl Film {
    /// An empty film.
    #[must_use]
    pub fn new(width: u32, height: u32) -> Film {
        Self::try_new(width, height).expect("film dimensions must fit the address space")
    }

    /// Allocate an empty film without panicking on malformed or excessive
    /// dimensions.
    pub fn try_new(width: u32, height: u32) -> Result<Film, TracerError> {
        let len = checked_pixel_len(width, height)?;
        let mut xyz = Vec::new();
        xyz.try_reserve_exact(len)
            .map_err(|_| TracerError::InvalidInput)?;
        xyz.resize(len, [0.0; 3]);
        Ok(Film {
            width,
            height,
            xyz,
            spp_done: 0,
            time_mode: FilmTimeMode::Uninitialized,
        })
    }

    /// Linear-sRGB planes (R, G, B row-major), Bradford-adapted like
    /// the rest of the spectral pipeline; sums divided by `spp_done`.
    #[must_use]
    pub fn to_linear_srgb(&self) -> [Vec<f32>; 3] {
        let n = self.xyz.len();
        let mut planes = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];
        let inv = if self.spp_done == 0 {
            0.0
        } else {
            1.0 / f64::from(self.spp_done)
        };
        for (i, xyz) in self.xyz.iter().enumerate() {
            let rgb = xyz_to_linear_srgb(xyz_e_to_d65([xyz[0] * inv, xyz[1] * inv, xyz[2] * inv]));
            for (p, v) in planes.iter_mut().zip(rgb) {
                #[allow(clippy::cast_possible_truncation)]
                {
                    p[i] = v as f32;
                }
            }
        }
        planes
    }
}

/// Raw adaptive film and its per-pixel statistical AOVs.
///
/// `xyz` remains an unnormalised path sum, exactly like [`Film::xyz`], but
/// every pixel has its own divisor in `sample_counts`. The second central
/// moment is retained so checkpointing and later adaptive batches never need
/// to infer variance from quantised output pixels. The retained sampler,
/// policy, seed, and time mode are diagnostic estimator provenance, not a
/// complete replay identity: this film does not bind the full [`Settings`] or
/// scene content.
#[derive(Debug, Clone, PartialEq)]
pub struct AdaptiveFilm {
    width: u32,
    height: u32,
    xyz: Vec<[f64; 3]>,
    mean_xyz_aov: Vec<[f64; 3]>,
    m2_xyz: Vec<[f64; 3]>,
    sample_counts: Vec<u32>,
    decisions: Vec<AdaptiveDecision>,
    maximum_samples: u32,
    policy: AdaptiveSamplingConfig,
    sampler: Sampler,
    stream_seed: u64,
    semantics_version: u32,
    time_mode: FilmTimeMode,
}

impl AdaptiveFilm {
    /// Width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Row-major raw XYZ sums. These preserve the existing uniform tracer's
    /// per-pixel sequential addition order.
    #[must_use]
    pub fn xyz_sums(&self) -> &[[f64; 3]] {
        &self.xyz
    }

    /// Row-major Welford means retained for stable exact resume.
    #[must_use]
    pub fn running_means_xyz(&self) -> &[[f64; 3]] {
        &self.mean_xyz_aov
    }

    /// Row-major Welford second central moments.
    #[must_use]
    pub fn m2_xyz(&self) -> &[[f64; 3]] {
        &self.m2_xyz
    }

    /// Row-major number of raw path samples actually consumed.
    #[must_use]
    pub fn sample_counts(&self) -> &[u32] {
        &self.sample_counts
    }

    /// Row-major deterministic stopping decisions.
    #[must_use]
    pub fn decisions(&self) -> &[AdaptiveDecision] {
        &self.decisions
    }

    /// Hard sample ceiling supplied through [`Settings::spp`].
    #[must_use]
    pub const fn maximum_samples(&self) -> u32 {
        self.maximum_samples
    }

    /// Exact adaptive policy bound into this film's decisions.
    #[must_use]
    pub const fn policy(&self) -> AdaptiveSamplingConfig {
        self.policy
    }

    /// Raw sample-sequence family used by the estimator.
    #[must_use]
    pub const fn sampler(&self) -> Sampler {
        self.sampler
    }

    /// Replay seed for absolute `(pixel, sample, dimension)` streams.
    #[must_use]
    pub const fn stream_seed(&self) -> u64 {
        self.stream_seed
    }

    /// Bit-affecting adaptive estimator/stopping version.
    #[must_use]
    pub const fn semantics_version(&self) -> u32 {
        self.semantics_version
    }

    /// Camera path and exact-shutter provenance shared by every sample.
    #[must_use]
    pub const fn time_mode(&self) -> FilmTimeMode {
        self.time_mode
    }

    /// Per-pixel Welford running mean used by the stopping estimator.
    ///
    /// This value is retained independently from the raw beauty sum. Call
    /// [`Self::beauty_mean_xyz`] when converting or comparing rendered
    /// radiance so the existing uniform tracer's sequential summation order
    /// remains the oracle.
    #[must_use]
    pub fn estimator_mean_xyz(&self, pixel: usize) -> Option<[f64; 3]> {
        self.mean_xyz_aov.get(pixel).copied()
    }

    /// Per-pixel beauty mean computed from the raw sequential sum and the
    /// exact number of traced paths.
    #[must_use]
    pub fn beauty_mean_xyz(&self, pixel: usize) -> Option<[f64; 3]> {
        let sum = *self.xyz.get(pixel)?;
        let samples = *self.sample_counts.get(pixel)?;
        if samples == 0 {
            Some([0.0; 3])
        } else {
            let inverse = 1.0 / f64::from(samples);
            Some(sum.map(|value| value * inverse))
        }
    }

    /// Bessel-corrected per-channel sample variance for one pixel. At a fixed
    /// IID sample count this is unbiased; adaptive stopping removes that
    /// general guarantee. For Owen-Sobol it is only within-stream dispersion.
    /// Before two samples, the estimator is undefined and this returns
    /// positive infinity.
    #[must_use]
    pub fn sample_variance_xyz(&self, pixel: usize) -> Option<[f64; 3]> {
        let m2 = *self.m2_xyz.get(pixel)?;
        let samples = *self.sample_counts.get(pixel)?;
        if m2.iter().any(|value| !value.is_finite() || *value < 0.0) {
            return None;
        }
        if samples < 2 {
            Some([f64::INFINITY; 3])
        } else {
            let inverse = 1.0 / f64::from(samples - 1);
            Some(m2.map(|value| value * inverse))
        }
    }

    /// IID standard-error estimate, or a within-stream dispersion proxy for
    /// Owen-Sobol. This is not a confidence interval or image-error
    /// certificate.
    #[must_use]
    pub fn dispersion_proxy_xyz(&self, pixel: usize) -> Option<[f64; 3]> {
        let samples = *self.sample_counts.get(pixel)?;
        let inverse_samples = 1.0 / f64::from(samples.max(1));
        Some(
            self.sample_variance_xyz(pixel)?
                .map(|variance| det::sqrt(variance * inverse_samples)),
        )
    }

    /// Linear-sRGB planes normalised by each pixel's actual raw sample count.
    #[must_use]
    pub fn to_linear_srgb(&self) -> [Vec<f32>; 3] {
        let n = self.xyz.len();
        let mut planes = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];
        for pixel in 0..n {
            let xyz = self
                .beauty_mean_xyz(pixel)
                .expect("adaptive film owns shape-matched private buffers");
            let rgb = xyz_to_linear_srgb(xyz_e_to_d65(xyz));
            for (plane, value) in planes.iter_mut().zip(rgb) {
                #[allow(clippy::cast_possible_truncation)]
                {
                    plane[pixel] = value as f32;
                }
            }
        }
        planes
    }

    /// Deterministic aggregate counters for progress, cost, and checkpoint
    /// metadata. This is a raw path-count summary, not a quality certificate.
    #[must_use]
    pub fn summary(&self) -> AdaptiveRenderSummary {
        let mut minimum_samples = u32::MAX;
        let mut maximum_samples = 0_u32;
        let mut total_samples = 0_u64;
        let mut converged_pixels = 0_u64;
        for pixel in 0..self.sample_counts.len() {
            let samples = self.sample_counts[pixel];
            let decision = self.decisions[pixel];
            minimum_samples = minimum_samples.min(samples);
            maximum_samples = maximum_samples.max(samples);
            total_samples += u64::from(samples);
            converged_pixels += u64::from(decision == AdaptiveDecision::ErrorThreshold);
        }
        if self.sample_counts.is_empty() {
            minimum_samples = 0;
        }
        AdaptiveRenderSummary {
            pixels: self.sample_counts.len() as u64,
            minimum_samples,
            maximum_samples,
            total_samples,
            converged_pixels,
            maximum_sample_pixels: self.sample_counts.len() as u64 - converged_pixels,
        }
    }

    /// Deterministic row-major aggregate for one logical tile. This reports a
    /// maximum dispersion proxy, never an average mislabeled as tile
    /// variance.
    #[must_use]
    pub fn tile_summary(&self, layout: RenderTileLayout, tile: u64) -> Option<AdaptiveTileSummary> {
        if (layout.image_width, layout.image_height) != (self.width, self.height) {
            return None;
        }
        let bounds = layout.bounds(tile)?;
        let mut minimum_samples = u32::MAX;
        let mut maximum_samples = 0_u32;
        let mut total_samples = 0_u64;
        let mut converged_pixels = 0_u64;
        let mut maximum_dispersion_xyz = [0.0_f64; 3];
        for y in bounds.y..bounds.y + bounds.height {
            for x in bounds.x..bounds.x + bounds.width {
                let pixel = y as usize * self.width as usize + x as usize;
                let samples = self.sample_counts[pixel];
                minimum_samples = minimum_samples.min(samples);
                maximum_samples = maximum_samples.max(samples);
                total_samples += u64::from(samples);
                converged_pixels +=
                    u64::from(self.decisions[pixel] == AdaptiveDecision::ErrorThreshold);
                let dispersion = self.dispersion_proxy_xyz(pixel)?;
                for channel in 0..3 {
                    maximum_dispersion_xyz[channel] =
                        maximum_dispersion_xyz[channel].max(dispersion[channel]);
                }
            }
        }
        let pixels = u64::from(bounds.width) * u64::from(bounds.height);
        Some(AdaptiveTileSummary {
            bounds,
            pixels,
            minimum_samples,
            maximum_samples,
            total_samples,
            converged_pixels,
            maximum_sample_pixels: pixels - converged_pixels,
            maximum_dispersion_xyz,
        })
    }
}

/// Fixed row-major production counts derived from a discarded independent
/// pilot film.
///
/// The plan contains no radiance samples. It only selects a count before the
/// production stream begins, and it refuses seed reuse. A production render
/// using this plan is therefore a fixed-count estimator conditional on the
/// pilot. The allocation heuristic can be imperfect without biasing the
/// retained production means; it affects variance and cost only.
#[derive(Debug, Clone, PartialEq)]
pub struct IndependentPilotSamplePlan {
    width: u32,
    height: u32,
    sample_counts: Vec<u32>,
    config: IndependentPilotAllocationConfig,
    pilot_seed: u64,
    production_seed: u64,
    pilot_sampler: Sampler,
    semantics_version: u32,
}

impl IndependentPilotSamplePlan {
    /// Build a fixed production plan from a completed pilot film.
    ///
    /// The caller must render production with `production_seed`; reusing the
    /// pilot seed is rejected. Pilot counts must all be at least two so every
    /// per-channel sample variance is defined.
    pub fn try_from_pilot(
        pilot: &AdaptiveFilm,
        production_seed: u64,
        config: IndependentPilotAllocationConfig,
    ) -> Result<Self, IndependentPilotAllocationError> {
        if production_seed == pilot.stream_seed() {
            return Err(IndependentPilotAllocationError::NonIndependentSeed);
        }
        let expected = usize::try_from(pilot.width())
            .ok()
            .and_then(|width| {
                usize::try_from(pilot.height())
                    .ok()
                    .and_then(|height| width.checked_mul(height))
            })
            .filter(|pixels| *pixels != 0)
            .ok_or(IndependentPilotAllocationError::InvalidPilotShape)?;
        if pilot.xyz_sums().len() != expected
            || pilot.running_means_xyz().len() != expected
            || pilot.m2_xyz().len() != expected
            || pilot.sample_counts().len() != expected
            || pilot.decisions().len() != expected
            || pilot.sample_counts().iter().any(|samples| *samples < 2)
        {
            return Err(IndependentPilotAllocationError::InvalidPilotShape);
        }
        let mut sample_counts = Vec::new();
        sample_counts
            .try_reserve_exact(expected)
            .map_err(|_| IndependentPilotAllocationError::InvalidPilotShape)?;
        for pixel in 0..expected {
            let mean = pilot
                .estimator_mean_xyz(pixel)
                .ok_or(IndependentPilotAllocationError::InvalidPilotShape)?;
            let variance = pilot
                .sample_variance_xyz(pixel)
                .ok_or(IndependentPilotAllocationError::InvalidPilotStatistics)?;
            sample_counts.push(config.count_for(mean, variance)?);
        }
        Ok(Self {
            width: pilot.width(),
            height: pilot.height(),
            sample_counts,
            config,
            pilot_seed: pilot.stream_seed(),
            production_seed,
            pilot_sampler: pilot.sampler(),
            semantics_version: INDEPENDENT_PILOT_ALLOCATION_SEMANTICS_VERSION,
        })
    }

    /// Plan width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Plan height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Exact fixed production count for every row-major pixel.
    #[must_use]
    pub fn sample_counts(&self) -> &[u32] {
        &self.sample_counts
    }

    /// Allocation policy that produced the count map.
    #[must_use]
    pub const fn config(&self) -> IndependentPilotAllocationConfig {
        self.config
    }

    /// Counter-stream seed used only by the discarded pilot.
    #[must_use]
    pub const fn pilot_seed(&self) -> u64 {
        self.pilot_seed
    }

    /// Counter-stream seed required for retained production paths.
    #[must_use]
    pub const fn production_seed(&self) -> u64 {
        self.production_seed
    }

    /// Sampler family used to estimate pilot variance.
    #[must_use]
    pub const fn pilot_sampler(&self) -> Sampler {
        self.pilot_sampler
    }

    /// Bit-affecting allocation semantics version.
    #[must_use]
    pub const fn semantics_version(&self) -> u32 {
        self.semantics_version
    }

    /// Exact number of retained production paths selected by the plan.
    #[must_use]
    pub fn total_samples(&self) -> u64 {
        self.sample_counts
            .iter()
            .map(|samples| u64::from(*samples))
            .sum()
    }

    fn validate_settings(
        &self,
        settings: &Settings,
    ) -> Result<(), IndependentPilotAllocationError> {
        if (settings.width, settings.height) != (self.width, self.height)
            || settings.spp != self.config.maximum_samples
            || settings.seed != self.production_seed
        {
            return Err(IndependentPilotAllocationError::ProductionSettingsMismatch);
        }
        Ok(())
    }
}

/// Raw production film rendered with an independent-pilot fixed sample plan.
///
/// Every pixel is normalized by its own preselected count. Pilot radiance is
/// absent by construction. This type intentionally does not expose progressive
/// append: changing a count after seeing production samples would invalidate
/// the fixed-plan estimator boundary.
#[derive(Debug, Clone, PartialEq)]
pub struct FixedSampleFilm {
    width: u32,
    height: u32,
    xyz: Vec<[f64; 3]>,
    plan: IndependentPilotSamplePlan,
    sampler: Sampler,
    time_mode: FilmTimeMode,
}

impl FixedSampleFilm {
    /// Film width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Film height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Unnormalized row-major CIE XYZ production sums.
    #[must_use]
    pub fn xyz_sums(&self) -> &[[f64; 3]] {
        &self.xyz
    }

    /// Complete independent-pilot count plan and seed provenance.
    #[must_use]
    pub const fn sample_plan(&self) -> &IndependentPilotSamplePlan {
        &self.plan
    }

    /// Production sampler family.
    #[must_use]
    pub const fn sampler(&self) -> Sampler {
        self.sampler
    }

    /// Camera path and exact-shutter provenance shared by production paths.
    #[must_use]
    pub const fn time_mode(&self) -> FilmTimeMode {
        self.time_mode
    }

    /// Per-pixel production mean in CIE XYZ.
    #[must_use]
    pub fn beauty_mean_xyz(&self, pixel: usize) -> Option<[f64; 3]> {
        let sum = *self.xyz.get(pixel)?;
        let samples = *self.plan.sample_counts.get(pixel)?;
        let inverse = 1.0 / f64::from(samples);
        Some(sum.map(|value| value * inverse))
    }

    /// Linear-sRGB planes normalized by each pixel's fixed production count.
    #[must_use]
    pub fn to_linear_srgb(&self) -> [Vec<f32>; 3] {
        let n = self.xyz.len();
        let mut planes = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];
        for pixel in 0..n {
            let rgb = xyz_to_linear_srgb(xyz_e_to_d65(
                self.beauty_mean_xyz(pixel)
                    .expect("fixed-sample film owns shape-matched private buffers"),
            ));
            for (plane, value) in planes.iter_mut().zip(rgb) {
                #[allow(clippy::cast_possible_truncation)]
                {
                    plane[pixel] = value as f32;
                }
            }
        }
        planes
    }
}

/// Exact aggregate of one adaptive film's decision map.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdaptiveRenderSummary {
    /// Number of image pixels.
    pub pixels: u64,
    /// Smallest per-pixel sample count.
    pub minimum_samples: u32,
    /// Largest per-pixel sample count.
    pub maximum_samples: u32,
    /// Total raw paths consumed across all pixels.
    pub total_samples: u64,
    /// Pixels stopped by the declared error proxy.
    pub converged_pixels: u64,
    /// Pixels stopped only by the hard sample ceiling.
    pub maximum_sample_pixels: u64,
}

/// Deterministic raw-statistics aggregate for one logical image tile.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveTileSummary {
    /// Exact tile bounds.
    pub bounds: RenderTileBounds,
    /// Number of pixels in the clipped tile.
    pub pixels: u64,
    /// Smallest per-pixel sample count in the tile.
    pub minimum_samples: u32,
    /// Largest per-pixel sample count in the tile.
    pub maximum_samples: u32,
    /// Exact raw paths consumed by the tile.
    pub total_samples: u64,
    /// Pixels stopped by the declared error proxy.
    pub converged_pixels: u64,
    /// Pixels stopped only by the hard ceiling.
    pub maximum_sample_pixels: u64,
    /// Per-channel maximum IID standard-error estimate or Owen-Sobol
    /// within-stream dispersion proxy.
    pub maximum_dispersion_xyz: [f64; 3],
}

/// Render samples `[from, to)` for every pixel into `film` (progressive
/// accumulation; `film.spp_done` must equal `from`).
///
/// This compatibility path is intentionally serial and serves as the bitwise
/// oracle for [`render_range_with_execution`]. Shape, checkpoint, and range
/// mismatches are returned as structured errors without changing `film`.
pub fn render_range(
    scene: &Scene,
    cx: &Cx<'_>,
    s: &Settings,
    film: &mut Film,
    from: u32,
    to: u32,
) -> Result<(), TracerError> {
    render_range_impl(scene, cx, s, film, from, to, None, CameraPath::Legacy)
}

/// Render a progressive sample range with one deterministic shutter-time draw
/// per camera path. Every secondary and shadow ray in that path retains the
/// same physical time. The operation is transactional just like
/// [`render_range`].
pub fn render_motion_range(
    scene: &Scene,
    cx: &Cx<'_>,
    s: &Settings,
    film: &mut Film,
    from: u32,
    to: u32,
    shutter: ShutterInterval,
) -> Result<(), TracerError> {
    render_range_impl(
        scene,
        cx,
        s,
        film,
        from,
        to,
        Some(shutter),
        CameraPath::Legacy,
    )
}

/// Render a progressive range with a validated thin-lens/keyframed camera.
/// Camera and geometry share the one absolute shutter time drawn for each
/// path. The complete exposure must belong to one camera shot; a positive
/// shutter crossing a hard cut refuses before film publication.
#[allow(clippy::too_many_arguments)]
pub fn render_cinematic_range(
    scene: &Scene,
    camera: &AnimatedCamera,
    cut_side: CutSide,
    cx: &Cx<'_>,
    s: &Settings,
    film: &mut Film,
    from: u32,
    to: u32,
    shutter: ShutterInterval,
) -> Result<(), TracerError> {
    let exposure = camera
        .admit_shutter(cx, shutter, cut_side)
        .map_err(TracerError::from)?;
    render_range_impl(
        scene,
        cx,
        s,
        film,
        from,
        to,
        Some(shutter),
        CameraPath::Cinematic { camera, exposure },
    )
}

#[allow(clippy::too_many_arguments)]// private seam keeps legacy public APIs unchanged
fn render_range_impl(
    scene: &Scene,
    cx: &Cx<'_>,
    s: &Settings,
    film: &mut Film,
    from: u32,
    to: u32,
    shutter: Option<ShutterInterval>,
    camera_path: CameraPath<'_>,
) -> Result<(), TracerError> {
    render_range_with_medium_impl(
        scene,
        cx,
        s,
        film,
        from,
        to,
        shutter,
        camera_path,
        #[cfg(feature = "volumes")]
        None,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn render_range_with_medium_impl(
    scene: &Scene,
    cx: &Cx<'_>,
    s: &Settings,
    film: &mut Film,
    from: u32,
    to: u32,
    shutter: Option<ShutterInterval>,
    camera_path: CameraPath<'_>,
    #[cfg(feature = "volumes")] medium: Option<MediumInput<'_, '_>>,
    has_medium_emission: bool,
) -> Result<(), TracerError> {
    render_range_with_scene_exposure_impl(
        scene,
        cx,
        s,
        film,
        from,
        to,
        shutter,
        camera_path,
        #[cfg(feature = "volumes")]
        medium,
        has_medium_emission,
        None,
        #[cfg(feature = "volumes")]
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn render_range_with_scene_exposure_impl(
    scene: &Scene,
    cx: &Cx<'_>,
    s: &Settings,
    film: &mut Film,
    from: u32,
    to: u32,
    shutter: Option<ShutterInterval>,
    camera_path: CameraPath<'_>,
    #[cfg(feature = "volumes")] medium: Option<MediumInput<'_, '_>>,
    has_medium_emission: bool,
    scene_exposure: Option<&SceneExposure<'_>>,
    #[cfg(feature = "volumes")] scene_media: Option<&SceneMedia<'_, '_>>,
) -> Result<(), TracerError> {
    let prepared_lighting = scene_exposure.is_some();
    #[cfg(feature = "volumes")]
    let prepared_lighting = prepared_lighting || scene_media.is_some();
    let (owned_lighting, requested_mode) = if prepared_lighting {
        if defocused_exposure_camera(camera_path)?.is_some() {
            // A history can change the primary plane or conceal a pupil
            // occluder. Its ordinary lighting admission does not prove the
            // static single-plane optical contract.
            return Err(CameraError::InvalidDiffraction.into());
        }
        (
            None,
            preflight_render_buffers(cx, s, Some(film), from, to, shutter, camera_path)?,
        )
    } else {
        let (lighting, mode) = preflight_render_with_medium_emission(
            scene,
            cx,
            s,
            Some(film),
            from,
            to,
            shutter,
            camera_path,
            has_medium_emission,
        )?;
        (Some(lighting), mode)
    };
    let lighting = match &owned_lighting {
        Some(lighting) => lighting,
        #[cfg(feature = "volumes")]
        None if scene_media.is_some() => &scene_media.ok_or(TracerError::InvalidInput)?.lighting,
        None => {
            scene_exposure
                .ok_or(TracerError::InvalidInput)?
                .at_time(shutter.ok_or(TracerError::InvalidInput)?.open_s())?
                .1
        }
    };
    cx.checkpoint()?;
    if to == from {
        return Ok(());
    }
    let key = [(s.seed & 0xffff_ffff) as u32, (s.seed >> 32) as u32];
    let sobol = pixel_sobol(s.sampler, s.seed);
    let path_sobol = path_sobol(s.sampler);
    let kn = 1.0 / y_integral();
    // Cancellation and backend refusals are transactional: a failed range
    // leaves both the accumulated sums and checkpoint unchanged, so retrying
    // cannot double-count a partially completed range.
    let mut staged_xyz = Vec::new();
    staged_xyz
        .try_reserve_exact(film.xyz.len())
        .map_err(|_| TracerError::InvalidInput)?;
    for chunk in film.xyz.chunks(4096) {
        cx.checkpoint()?;
        staged_xyz.extend_from_slice(chunk);
    }
    for py in 0..s.height {
        cx.checkpoint()?;
        for px in 0..s.width {
            let pixel = py * s.width + px;
            let slot = &mut staged_xyz[pixel as usize];
            for sample in from..to {
                cx.checkpoint()?;
                let xyz = trace_pixel_sample_with_scene_exposure(
                    scene,
                    lighting,
                    cx,
                    s,
                    kn,
                    sobol.as_ref(),
                    path_sobol.as_ref(),
                    key,
                    pixel,
                    sample,
                    shutter,
                    camera_path,
                    false,
                    #[cfg(feature = "volumes")]
                    medium,
                    scene_exposure,
                    #[cfg(feature = "volumes")]
                    scene_media,
                )?
                .xyz;
                slot[0] += xyz[0];
                slot[1] += xyz[1];
                slot[2] += xyz[2];
                if slot.iter().any(|channel| !channel.is_finite()) {
                    return Err(TracerError::InvalidInput);
                }
            }
        }
    }
    cx.checkpoint()?;
    film.xyz = staged_xyz;
    film.spp_done = to;
    if film.time_mode == FilmTimeMode::Uninitialized {
        film.time_mode = requested_mode;
    }
    Ok(())
}

#[derive(Debug, Clone)]
enum RenderTileFailure {
    Tracer(TracerError),
    Allocation(AllocError),
    Adaptive(AdaptiveSamplingError),
    Internal(&'static str),
}

struct ParallelRenderKernel<'run, 'assets> {
    scene: &'assets Scene,
    lighting: &'run SceneLighting<'assets>,
    scene_exposure: Option<&'run SceneExposure<'assets>>,
    #[cfg(feature = "volumes")]
    scene_media: Option<&'run SceneMedia<'run, 'assets>>,
    settings: &'run Settings,
    base_xyz: Option<&'run [[f64; 3]]>,
    staging: &'run Mutex<Vec<[f64; 3]>>,
    failures: &'run Mutex<Option<(u64, RenderTileFailure)>>,
    layout: RenderTileLayout,
    from: u32,
    to: u32,
    sample_counts: Option<&'run [u32]>,
    shutter: Option<ShutterInterval>,
    camera_path: CameraPath<'assets>,
    #[cfg(feature = "volumes")]
    medium: Option<MediumInput<'run, 'assets>>,
    sobol: Option<&'run Sobol>,
    path_sobol: Option<&'run Sobol>,
    compute_ns: &'run AtomicU64,
    merge_ns: &'run AtomicU64,
}

impl ParallelRenderKernel<'_, '_> {
    fn fail(&self, tile: u64, failure: RenderTileFailure) -> ControlFlow<Cancelled, ()> {
        let mut recorded = self
            .failures
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if recorded
            .as_ref()
            .is_none_or(|(recorded_tile, _)| tile < *recorded_tile)
        {
            *recorded = Some((tile, failure));
        }
        ControlFlow::Break(Cancelled)
    }

    fn run_tile(&self, tile: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, ()> {
        if cx.checkpoint().is_err() {
            return ControlFlow::Break(Cancelled);
        }
        let Some(bounds) = self.layout.bounds(tile) else {
            return self.fail(
                tile,
                RenderTileFailure::Internal("tile outside planned layout"),
            );
        };
        let Some(pixel_count) = bounds
            .width
            .checked_mul(bounds.height)
            .and_then(|count| usize::try_from(count).ok())
        else {
            return self.fail(
                tile,
                RenderTileFailure::Internal("tile pixel count overflow"),
            );
        };
        let mut pixels = Vec::new();
        if pixels.try_reserve_exact(pixel_count).is_err() {
            return self.fail(
                tile,
                RenderTileFailure::Allocation(AllocError::OutOfMemory {
                    site: "render-tile-pixels",
                    requested_bytes: pixel_count.saturating_mul(size_of::<[f64; 3]>()),
                }),
            );
        }
        let compute_started = Instant::now();
        let key = [
            (self.settings.seed & 0xffff_ffff) as u32,
            (self.settings.seed >> 32) as u32,
        ];
        let kn = 1.0 / y_integral();
        for py in bounds.y..bounds.y + bounds.height {
            if cx.checkpoint().is_err() {
                atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                return ControlFlow::Break(Cancelled);
            }
            for px in bounds.x..bounds.x + bounds.width {
                let Some(pixel) = py
                    .checked_mul(self.settings.width)
                    .and_then(|row| row.checked_add(px))
                else {
                    atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                    return self.fail(
                        tile,
                        RenderTileFailure::Internal("pixel identity overflow after preflight"),
                    );
                };
                let mut xyz = self.base_xyz.map_or([0.0; 3], |base| base[pixel as usize]);
                let sample_to = self
                    .sample_counts
                    .map_or(self.to, |counts| counts[pixel as usize]);
                for sample in self.from..sample_to {
                    if cx.checkpoint().is_err() {
                        atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                        return ControlFlow::Break(Cancelled);
                    }
                    let sample_xyz = match trace_pixel_sample_with_scene_exposure(
                        self.scene,
                        self.lighting,
                        cx,
                        self.settings,
                        kn,
                        self.sobol,
                        self.path_sobol,
                        key,
                        pixel,
                        sample,
                        self.shutter,
                        self.camera_path,
                        false,
                        #[cfg(feature = "volumes")]
                        self.medium,
                        self.scene_exposure,
                        #[cfg(feature = "volumes")]
                        self.scene_media,
                    ) {
                        Ok(sample) => sample.xyz,
                        Err(TracerError::Cancelled) => {
                            atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                            return ControlFlow::Break(Cancelled);
                        }
                        Err(error) => {
                            atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                            return self.fail(tile, RenderTileFailure::Tracer(error));
                        }
                    };
                    xyz[0] += sample_xyz[0];
                    xyz[1] += sample_xyz[1];
                    xyz[2] += sample_xyz[2];
                    if xyz.iter().any(|channel| !channel.is_finite()) {
                        atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                        return self
                            .fail(tile, RenderTileFailure::Tracer(TracerError::InvalidInput));
                    }
                }
                pixels.push(xyz);
            }
        }
        atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
        if cx.checkpoint().is_err() {
            return ControlFlow::Break(Cancelled);
        }

        let mut staging = self
            .staging
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let merge_started = Instant::now();
        let mut source_offset = 0usize;
        for py in bounds.y..bounds.y + bounds.height {
            if cx.checkpoint().is_err() {
                atomic_saturating_add(self.merge_ns, elapsed_ns(merge_started));
                return ControlFlow::Break(Cancelled);
            }
            let destination = (py as usize) * (self.settings.width as usize) + bounds.x as usize;
            let source_end = source_offset + bounds.width as usize;
            staging[destination..destination + bounds.width as usize]
                .copy_from_slice(&pixels[source_offset..source_end]);
            source_offset = source_end;
        }
        atomic_saturating_add(self.merge_ns, elapsed_ns(merge_started));
        ControlFlow::Continue(())
    }
}

impl TileKernel for ParallelRenderKernel<'_, '_> {
    type Out = ();

    fn tiles(&self) -> TilePlan {
        TilePlan::new(RENDER_TILE_KERNEL, self.layout.tile_count())
    }

    fn run(&self, tile: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, Self::Out> {
        self.run_tile(tile, cx)
    }
}

#[derive(Debug, Clone)]
enum CinematicAovTileFailure {
    Aov(CinematicAovError),
    Internal(&'static str),
}

struct ParallelCinematicAovKernel<'run, 'assets> {
    scene: &'assets Scene,
    lighting: &'run SceneLighting<'assets>,
    camera: &'assets AnimatedCamera,
    exposure: CameraExposure<'assets>,
    cut_side: CutSide,
    settings: &'run Settings,
    config: CinematicAovConfig,
    palette: &'run CinematicAovPalette,
    albedo_cache: &'run AovAlbedoCache,
    staging: &'run Mutex<CinematicAovFilm>,
    failures: &'run Mutex<Option<(u64, CinematicAovTileFailure)>>,
    layout: RenderTileLayout,
    shutter: ShutterInterval,
    camera_path: CameraPath<'assets>,
    sobol: Option<&'run Sobol>,
    path_sobol: Option<&'run Sobol>,
    compute_ns: &'run AtomicU64,
    merge_ns: &'run AtomicU64,
}

impl ParallelCinematicAovKernel<'_, '_> {
    fn fail(&self, tile: u64, failure: CinematicAovTileFailure) -> ControlFlow<Cancelled, ()> {
        let mut recorded = self
            .failures
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if recorded
            .as_ref()
            .is_none_or(|(recorded_tile, _)| tile < *recorded_tile)
        {
            *recorded = Some((tile, failure));
        }
        ControlFlow::Break(Cancelled)
    }

    fn aov_error(&self, tile: u64, error: CinematicAovError) -> ControlFlow<Cancelled, ()> {
        if matches!(error, CinematicAovError::Tracer(TracerError::Cancelled)) {
            ControlFlow::Break(Cancelled)
        } else {
            self.fail(tile, CinematicAovTileFailure::Aov(error))
        }
    }

    #[allow(clippy::too_many_lines)]
    fn run_tile(&self, tile: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, ()> {
        if cx.checkpoint().is_err() {
            return ControlFlow::Break(Cancelled);
        }
        let Some(bounds) = self.layout.bounds(tile) else {
            return self.fail(
                tile,
                CinematicAovTileFailure::Internal("AOV tile outside planned layout"),
            );
        };
        let Some(pixel_count) = bounds
            .width
            .checked_mul(bounds.height)
            .and_then(|count| usize::try_from(count).ok())
        else {
            return self.fail(
                tile,
                CinematicAovTileFailure::Internal("AOV tile pixel count overflow"),
            );
        };
        let mut pixels =
            match CinematicAovTileAccumulator::try_new(pixel_count, self.config.profile()) {
                Ok(pixels) => pixels,
                Err(error) => return self.aov_error(tile, error),
            };

        let compute_started = Instant::now();
        let key = [
            (self.settings.seed & 0xffff_ffff) as u32,
            (self.settings.seed >> 32) as u32,
        ];
        let kn = 1.0 / y_integral();
        let capture_primary = self.config.captures_primary();
        let capture_ids = self.config.captures_ids();
        let mut local_pixel = 0usize;
        for py in bounds.y..bounds.y + bounds.height {
            if cx.checkpoint().is_err() {
                atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                return ControlFlow::Break(Cancelled);
            }
            for px in bounds.x..bounds.x + bounds.width {
                let Some(pixel) = py
                    .checked_mul(self.settings.width)
                    .and_then(|row| row.checked_add(px))
                else {
                    atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                    return self.fail(
                        tile,
                        CinematicAovTileFailure::Internal(
                            "AOV pixel identity overflow after preflight",
                        ),
                    );
                };
                for sample in 0..self.settings.spp {
                    if cx.checkpoint().is_err() {
                        atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                        return ControlFlow::Break(Cancelled);
                    }
                    let traced = match trace_pixel_sample_with_primary(
                        self.scene,
                        self.lighting,
                        cx,
                        self.settings,
                        kn,
                        self.sobol,
                        self.path_sobol,
                        key,
                        pixel,
                        sample,
                        Some(self.shutter),
                        self.camera_path,
                        capture_primary,
                    ) {
                        Ok(traced) => traced,
                        Err(TracerError::Cancelled) => {
                            atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                            return ControlFlow::Break(Cancelled);
                        }
                        Err(error) => {
                            atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                            return self.aov_error(tile, CinematicAovError::Tracer(error));
                        }
                    };
                    let aligned = if capture_primary {
                        let Some(split) = traced.contribution_split else {
                            atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                            return self
                                .aov_error(tile, CinematicAovError::SampleAlignmentMismatch);
                        };
                        let Some(absolute_time_s) = traced.absolute_time_s else {
                            atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                            return self.aov_error(
                                tile,
                                CinematicAovError::Tracer(TracerError::MissingRayTime),
                            );
                        };
                        let primary = match prepare_aligned_aov_primary(
                            self.scene,
                            self.camera,
                            self.exposure,
                            self.cut_side,
                            cx,
                            self.settings,
                            self.config.provenance(),
                            self.palette,
                            self.albedo_cache,
                            capture_ids,
                            absolute_time_s,
                            traced.primary.as_ref(),
                            traced.spectral_motion,
                        ) {
                            Ok(primary) => primary,
                            Err(error) => {
                                atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                                return self.aov_error(tile, error);
                            }
                        };
                        Some(AlignedAovSample {
                            beauty_xyz: traced.xyz,
                            direct_xyz: split.direct_xyz,
                            indirect_xyz: split.indirect_xyz,
                            emission_xyz: split.emission_xyz,
                            pixel_jitter: traced.pixel_jitter,
                            absolute_sample: sample,
                            primary,
                        })
                    } else {
                        None
                    };
                    if let Err(error) = pixels.push(local_pixel, traced.xyz, aligned) {
                        atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                        return self.aov_error(tile, error);
                    }
                }
                local_pixel += 1;
            }
        }
        atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
        if local_pixel != pixel_count {
            return self.fail(
                tile,
                CinematicAovTileFailure::Internal("AOV tile accumulator length mismatch"),
            );
        }
        if cx.checkpoint().is_err() {
            return ControlFlow::Break(Cancelled);
        }

        let mut staging = self
            .staging
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let merge_started = Instant::now();
        let copied = staging.copy_fresh_tile(
            bounds.x,
            bounds.y,
            bounds.width,
            bounds.height,
            &pixels,
            || cx.checkpoint().is_ok(),
        );
        atomic_saturating_add(self.merge_ns, elapsed_ns(merge_started));
        match copied {
            Ok(()) => ControlFlow::Continue(()),
            Err(error) => self.aov_error(tile, error),
        }
    }
}

impl TileKernel for ParallelCinematicAovKernel<'_, '_> {
    type Out = ();

    fn tiles(&self) -> TilePlan {
        TilePlan::new(CINEMATIC_AOV_TILE_KERNEL, self.layout.tile_count())
    }

    fn run(&self, tile: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, Self::Out> {
        self.run_tile(tile, cx)
    }
}

struct FixedSampleCinematicAovStaging {
    xyz: Vec<[f64; 3]>,
    aov: AdaptiveAovAccumulator,
}

struct ParallelFixedSampleCinematicAovKernel<'run, 'assets> {
    scene: &'assets Scene,
    lighting: &'run SceneLighting<'assets>,
    camera: &'assets AnimatedCamera,
    exposure: CameraExposure<'assets>,
    cut_side: CutSide,
    settings: &'run Settings,
    plan: &'run IndependentPilotSamplePlan,
    config: CinematicAovConfig,
    palette: &'run CinematicAovPalette,
    albedo_cache: &'run AovAlbedoCache,
    staging: &'run Mutex<FixedSampleCinematicAovStaging>,
    failures: &'run Mutex<Option<(u64, CinematicAovTileFailure)>>,
    layout: RenderTileLayout,
    shutter: ShutterInterval,
    camera_path: CameraPath<'assets>,
    sobol: Option<&'run Sobol>,
    path_sobol: Option<&'run Sobol>,
    compute_ns: &'run AtomicU64,
    merge_ns: &'run AtomicU64,
}

impl ParallelFixedSampleCinematicAovKernel<'_, '_> {
    fn fail(&self, tile: u64, failure: CinematicAovTileFailure) -> ControlFlow<Cancelled, ()> {
        let mut recorded = self
            .failures
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if recorded
            .as_ref()
            .is_none_or(|(recorded_tile, _)| tile < *recorded_tile)
        {
            *recorded = Some((tile, failure));
        }
        ControlFlow::Break(Cancelled)
    }

    fn aov_error(&self, tile: u64, error: CinematicAovError) -> ControlFlow<Cancelled, ()> {
        if matches!(error, CinematicAovError::Tracer(TracerError::Cancelled)) {
            ControlFlow::Break(Cancelled)
        } else {
            self.fail(tile, CinematicAovTileFailure::Aov(error))
        }
    }

    #[allow(clippy::too_many_lines)]
    fn run_tile(&self, tile: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, ()> {
        if cx.checkpoint().is_err() {
            return ControlFlow::Break(Cancelled);
        }
        let Some(bounds) = self.layout.bounds(tile) else {
            return self.fail(
                tile,
                CinematicAovTileFailure::Internal("fixed-plan AOV tile outside planned layout"),
            );
        };
        let Some(pixel_count) = bounds
            .width
            .checked_mul(bounds.height)
            .and_then(|count| usize::try_from(count).ok())
        else {
            return self.fail(
                tile,
                CinematicAovTileFailure::Internal("fixed-plan AOV tile pixel count overflow"),
            );
        };
        let mut pixels =
            match CinematicAovTileAccumulator::try_new(pixel_count, self.config.profile()) {
                Ok(pixels) => pixels,
                Err(error) => return self.aov_error(tile, error),
            };

        let compute_started = Instant::now();
        let key = [
            (self.settings.seed & 0xffff_ffff) as u32,
            (self.settings.seed >> 32) as u32,
        ];
        let kn = 1.0 / y_integral();
        let capture_primary = self.config.captures_primary();
        let capture_ids = self.config.captures_ids();
        let mut local_pixel = 0usize;
        for py in bounds.y..bounds.y + bounds.height {
            if cx.checkpoint().is_err() {
                atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                return ControlFlow::Break(Cancelled);
            }
            for px in bounds.x..bounds.x + bounds.width {
                let Some(pixel) = py
                    .checked_mul(self.settings.width)
                    .and_then(|row| row.checked_add(px))
                else {
                    atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                    return self.fail(
                        tile,
                        CinematicAovTileFailure::Internal(
                            "fixed-plan AOV pixel identity overflow after preflight",
                        ),
                    );
                };
                let samples = self.plan.sample_counts()[pixel as usize];
                for sample in 0..samples {
                    if cx.checkpoint().is_err() {
                        atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                        return ControlFlow::Break(Cancelled);
                    }
                    let traced = match trace_pixel_sample_with_primary(
                        self.scene,
                        self.lighting,
                        cx,
                        self.settings,
                        kn,
                        self.sobol,
                        self.path_sobol,
                        key,
                        pixel,
                        sample,
                        Some(self.shutter),
                        self.camera_path,
                        capture_primary,
                    ) {
                        Ok(traced) => traced,
                        Err(TracerError::Cancelled) => {
                            atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                            return ControlFlow::Break(Cancelled);
                        }
                        Err(error) => {
                            atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                            return self.aov_error(tile, CinematicAovError::Tracer(error));
                        }
                    };
                    let aligned = if capture_primary {
                        let Some(split) = traced.contribution_split else {
                            atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                            return self
                                .aov_error(tile, CinematicAovError::SampleAlignmentMismatch);
                        };
                        let Some(absolute_time_s) = traced.absolute_time_s else {
                            atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                            return self.aov_error(
                                tile,
                                CinematicAovError::Tracer(TracerError::MissingRayTime),
                            );
                        };
                        let primary = match prepare_aligned_aov_primary(
                            self.scene,
                            self.camera,
                            self.exposure,
                            self.cut_side,
                            cx,
                            self.settings,
                            self.config.provenance(),
                            self.palette,
                            self.albedo_cache,
                            capture_ids,
                            absolute_time_s,
                            traced.primary.as_ref(),
                            traced.spectral_motion,
                        ) {
                            Ok(primary) => primary,
                            Err(error) => {
                                atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                                return self.aov_error(tile, error);
                            }
                        };
                        Some(AlignedAovSample {
                            beauty_xyz: traced.xyz,
                            direct_xyz: split.direct_xyz,
                            indirect_xyz: split.indirect_xyz,
                            emission_xyz: split.emission_xyz,
                            pixel_jitter: traced.pixel_jitter,
                            absolute_sample: sample,
                            primary,
                        })
                    } else {
                        None
                    };
                    if let Err(error) = pixels.push(local_pixel, traced.xyz, aligned) {
                        atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                        return self.aov_error(tile, error);
                    }
                }
                local_pixel += 1;
            }
        }
        atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
        if local_pixel != pixel_count {
            return self.fail(
                tile,
                CinematicAovTileFailure::Internal(
                    "fixed-plan AOV tile accumulator length mismatch",
                ),
            );
        }
        if cx.checkpoint().is_err() {
            return ControlFlow::Break(Cancelled);
        }

        let mut staging = self
            .staging
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let merge_started = Instant::now();
        let mut source_offset = 0usize;
        for py in bounds.y..bounds.y + bounds.height {
            if cx.checkpoint().is_err() {
                atomic_saturating_add(self.merge_ns, elapsed_ns(merge_started));
                return ControlFlow::Break(Cancelled);
            }
            let destination = py as usize * self.settings.width as usize + bounds.x as usize;
            let source_end = source_offset + bounds.width as usize;
            staging.xyz[destination..destination + bounds.width as usize]
                .copy_from_slice(&pixels.beauty_sums()[source_offset..source_end]);
            source_offset = source_end;
        }
        let copied = staging.aov.copy_fresh_tile(
            bounds.x,
            bounds.y,
            bounds.width,
            bounds.height,
            &pixels,
            || cx.checkpoint().is_ok(),
        );
        atomic_saturating_add(self.merge_ns, elapsed_ns(merge_started));
        match copied {
            Ok(()) => ControlFlow::Continue(()),
            Err(error) => self.aov_error(tile, error),
        }
    }
}

impl TileKernel for ParallelFixedSampleCinematicAovKernel<'_, '_> {
    type Out = ();

    fn tiles(&self) -> TilePlan {
        TilePlan::new(
            FIXED_SAMPLE_CINEMATIC_AOV_TILE_KERNEL,
            self.layout.tile_count(),
        )
    }

    fn run(&self, tile: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, Self::Out> {
        self.run_tile(tile, cx)
    }
}

struct AdaptiveRenderState {
    xyz: Vec<[f64; 3]>,
    mean_xyz: Vec<[f64; 3]>,
    m2_xyz: Vec<[f64; 3]>,
    sample_counts: Vec<u32>,
    decisions: Vec<AdaptiveDecision>,
}

impl AdaptiveRenderState {
    fn try_new(pixel_count: usize, state_bytes: u64) -> Result<Self, RenderExecutionError> {
        let allocation_error = |site| {
            RenderExecutionError::Allocation(AllocError::OutOfMemory {
                site,
                requested_bytes: usize::try_from(state_bytes).unwrap_or(usize::MAX),
            })
        };
        let mut xyz = Vec::new();
        xyz.try_reserve_exact(pixel_count)
            .map_err(|_| allocation_error("render-adaptive-xyz"))?;
        xyz.resize(pixel_count, [0.0; 3]);
        let mut mean_xyz = Vec::new();
        mean_xyz
            .try_reserve_exact(pixel_count)
            .map_err(|_| allocation_error("render-adaptive-mean"))?;
        mean_xyz.resize(pixel_count, [0.0; 3]);
        let mut m2_xyz = Vec::new();
        m2_xyz
            .try_reserve_exact(pixel_count)
            .map_err(|_| allocation_error("render-adaptive-m2"))?;
        m2_xyz.resize(pixel_count, [0.0; 3]);
        let mut sample_counts = Vec::new();
        sample_counts
            .try_reserve_exact(pixel_count)
            .map_err(|_| allocation_error("render-adaptive-sample-counts"))?;
        sample_counts.resize(pixel_count, 0);
        let mut decisions = Vec::new();
        decisions
            .try_reserve_exact(pixel_count)
            .map_err(|_| allocation_error("render-adaptive-decisions"))?;
        decisions.resize(pixel_count, AdaptiveDecision::MaximumSamples);
        Ok(Self {
            xyz,
            mean_xyz,
            m2_xyz,
            sample_counts,
            decisions,
        })
    }

    fn into_film(
        self,
        settings: &Settings,
        policy: AdaptiveSamplingConfig,
        time_mode: FilmTimeMode,
    ) -> AdaptiveFilm {
        AdaptiveFilm {
            width: settings.width,
            height: settings.height,
            xyz: self.xyz,
            mean_xyz_aov: self.mean_xyz,
            m2_xyz: self.m2_xyz,
            sample_counts: self.sample_counts,
            decisions: self.decisions,
            maximum_samples: settings.spp,
            policy,
            sampler: settings.sampler,
            stream_seed: settings.seed,
            semantics_version: ADAPTIVE_SAMPLING_SEMANTICS_VERSION,
            time_mode,
        }
    }
}

/// Private all-or-nothing state for one adaptive cinematic AOV render.
///
/// A single mutex protects the beauty Welford state and its corresponding AOV
/// planes at tile publication.  Tiles own disjoint pixels, so lock ordering
/// cannot alter arithmetic; the mutex only prevents a partially copied tile
/// from ever becoming a public result after cancellation or failure.
struct AdaptiveCinematicAovStaging {
    beauty: AdaptiveRenderState,
    aov: AdaptiveAovAccumulator,
}

struct ParallelAdaptiveCinematicAovKernel<'run, 'assets> {
    scene: &'assets Scene,
    lighting: &'run SceneLighting<'assets>,
    camera: &'assets AnimatedCamera,
    exposure: CameraExposure<'assets>,
    cut_side: CutSide,
    settings: &'run Settings,
    policy: AdaptiveSamplingConfig,
    config: CinematicAovConfig,
    palette: &'run CinematicAovPalette,
    albedo_cache: &'run AovAlbedoCache,
    staging: &'run Mutex<AdaptiveCinematicAovStaging>,
    failures: &'run Mutex<Option<(u64, CinematicAovTileFailure)>>,
    layout: RenderTileLayout,
    shutter: ShutterInterval,
    camera_path: CameraPath<'assets>,
    sobol: Option<&'run Sobol>,
    path_sobol: Option<&'run Sobol>,
    compute_ns: &'run AtomicU64,
    merge_ns: &'run AtomicU64,
}

impl ParallelAdaptiveCinematicAovKernel<'_, '_> {
    fn fail(&self, tile: u64, failure: CinematicAovTileFailure) -> ControlFlow<Cancelled, ()> {
        let mut recorded = self
            .failures
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if recorded
            .as_ref()
            .is_none_or(|(recorded_tile, _)| tile < *recorded_tile)
        {
            *recorded = Some((tile, failure));
        }
        ControlFlow::Break(Cancelled)
    }

    fn aov_error(&self, tile: u64, error: CinematicAovError) -> ControlFlow<Cancelled, ()> {
        if matches!(error, CinematicAovError::Tracer(TracerError::Cancelled)) {
            ControlFlow::Break(Cancelled)
        } else {
            self.fail(tile, CinematicAovTileFailure::Aov(error))
        }
    }

    #[allow(clippy::too_many_lines)]
    fn run_tile(&self, tile: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, ()> {
        if cx.checkpoint().is_err() {
            return ControlFlow::Break(Cancelled);
        }
        let Some(bounds) = self.layout.bounds(tile) else {
            return self.fail(
                tile,
                CinematicAovTileFailure::Internal("adaptive AOV tile outside planned layout"),
            );
        };
        let Some(pixel_count) = bounds
            .width
            .checked_mul(bounds.height)
            .and_then(|count| usize::try_from(count).ok())
        else {
            return self.fail(
                tile,
                CinematicAovTileFailure::Internal("adaptive AOV tile pixel count overflow"),
            );
        };
        let mut aov_pixels =
            match CinematicAovTileAccumulator::try_new(pixel_count, self.config.profile()) {
                Ok(pixels) => pixels,
                Err(error) => return self.aov_error(tile, error),
            };
        let mut adaptive_pixels = Vec::new();
        if adaptive_pixels.try_reserve_exact(pixel_count).is_err() {
            return self.fail(
                tile,
                CinematicAovTileFailure::Aov(CinematicAovError::AllocationRefused),
            );
        }

        let compute_started = Instant::now();
        let key = [
            (self.settings.seed & 0xffff_ffff) as u32,
            (self.settings.seed >> 32) as u32,
        ];
        let kn = 1.0 / y_integral();
        let capture_primary = self.config.captures_primary();
        let capture_ids = self.config.captures_ids();
        for py in bounds.y..bounds.y + bounds.height {
            if cx.checkpoint().is_err() {
                atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                return ControlFlow::Break(Cancelled);
            }
            for px in bounds.x..bounds.x + bounds.width {
                let Some(pixel) = py
                    .checked_mul(self.settings.width)
                    .and_then(|row| row.checked_add(px))
                else {
                    atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                    return self.fail(
                        tile,
                        CinematicAovTileFailure::Internal(
                            "adaptive AOV pixel identity overflow after preflight",
                        ),
                    );
                };
                let local_pixel = adaptive_pixels.len();
                let mut accumulator = AdaptivePixelAccumulator::EMPTY;
                for sample in 0..self.settings.spp {
                    if cx.checkpoint().is_err() {
                        atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                        return ControlFlow::Break(Cancelled);
                    }
                    let traced = match trace_pixel_sample_with_primary(
                        self.scene,
                        self.lighting,
                        cx,
                        self.settings,
                        kn,
                        self.sobol,
                        self.path_sobol,
                        key,
                        pixel,
                        sample,
                        Some(self.shutter),
                        self.camera_path,
                        capture_primary,
                    ) {
                        Ok(traced) => traced,
                        Err(TracerError::Cancelled) => {
                            atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                            return ControlFlow::Break(Cancelled);
                        }
                        Err(error) => {
                            atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                            return self.aov_error(tile, CinematicAovError::Tracer(error));
                        }
                    };
                    if let Err(error) = accumulator.push(traced.xyz) {
                        atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                        return self.aov_error(tile, CinematicAovError::Adaptive(error));
                    }
                    let aligned = if capture_primary {
                        let Some(split) = traced.contribution_split else {
                            atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                            return self
                                .aov_error(tile, CinematicAovError::SampleAlignmentMismatch);
                        };
                        let Some(absolute_time_s) = traced.absolute_time_s else {
                            atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                            return self.aov_error(
                                tile,
                                CinematicAovError::Tracer(TracerError::MissingRayTime),
                            );
                        };
                        let primary = match prepare_aligned_aov_primary(
                            self.scene,
                            self.camera,
                            self.exposure,
                            self.cut_side,
                            cx,
                            self.settings,
                            self.config.provenance(),
                            self.palette,
                            self.albedo_cache,
                            capture_ids,
                            absolute_time_s,
                            traced.primary.as_ref(),
                            traced.spectral_motion,
                        ) {
                            Ok(primary) => primary,
                            Err(error) => {
                                atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                                return self.aov_error(tile, error);
                            }
                        };
                        Some(AlignedAovSample {
                            beauty_xyz: traced.xyz,
                            direct_xyz: split.direct_xyz,
                            indirect_xyz: split.indirect_xyz,
                            emission_xyz: split.emission_xyz,
                            pixel_jitter: traced.pixel_jitter,
                            absolute_sample: sample,
                            primary,
                        })
                    } else {
                        None
                    };
                    if let Err(error) = aov_pixels.push(local_pixel, traced.xyz, aligned) {
                        atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                        return self.aov_error(tile, error);
                    }
                    if let Some(decision) = accumulator.decision(self.policy, self.settings.spp) {
                        accumulator.decision = Some(decision);
                        break;
                    }
                }
                if accumulator.decision.is_none() {
                    atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                    return self.fail(
                        tile,
                        CinematicAovTileFailure::Internal(
                            "adaptive AOV pixel had no terminal decision",
                        ),
                    );
                }
                adaptive_pixels.push(accumulator);
            }
        }
        atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
        if adaptive_pixels.len() != pixel_count {
            return self.fail(
                tile,
                CinematicAovTileFailure::Internal("adaptive AOV tile accumulator length mismatch"),
            );
        }
        if cx.checkpoint().is_err() {
            return ControlFlow::Break(Cancelled);
        }

        let mut staging = self
            .staging
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let merge_started = Instant::now();
        let mut source_offset = 0usize;
        for py in bounds.y..bounds.y + bounds.height {
            if cx.checkpoint().is_err() {
                atomic_saturating_add(self.merge_ns, elapsed_ns(merge_started));
                return ControlFlow::Break(Cancelled);
            }
            let destination = py as usize * self.settings.width as usize + bounds.x as usize;
            for column in 0..bounds.width as usize {
                let pixel = adaptive_pixels[source_offset + column];
                let index = destination + column;
                staging.beauty.xyz[index] = pixel.sum_xyz;
                staging.beauty.mean_xyz[index] = pixel.mean_xyz;
                staging.beauty.m2_xyz[index] = pixel.m2_xyz;
                staging.beauty.sample_counts[index] = pixel.samples;
                let Some(decision) = pixel.decision else {
                    atomic_saturating_add(self.merge_ns, elapsed_ns(merge_started));
                    return self.fail(
                        tile,
                        CinematicAovTileFailure::Internal(
                            "adaptive AOV pixel lost terminal decision before merge",
                        ),
                    );
                };
                staging.beauty.decisions[index] = decision;
            }
            source_offset += bounds.width as usize;
        }
        let copied = staging.aov.copy_fresh_tile(
            bounds.x,
            bounds.y,
            bounds.width,
            bounds.height,
            &aov_pixels,
            || cx.checkpoint().is_ok(),
        );
        atomic_saturating_add(self.merge_ns, elapsed_ns(merge_started));
        match copied {
            Ok(()) => ControlFlow::Continue(()),
            Err(error) => self.aov_error(tile, error),
        }
    }
}

impl TileKernel for ParallelAdaptiveCinematicAovKernel<'_, '_> {
    type Out = ();

    fn tiles(&self) -> TilePlan {
        TilePlan::new(ADAPTIVE_CINEMATIC_AOV_TILE_KERNEL, self.layout.tile_count())
    }

    fn run(&self, tile: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, Self::Out> {
        self.run_tile(tile, cx)
    }
}

fn adaptive_state_bytes(pixel_count: usize) -> Result<u64, RenderExecutionError> {
    let bytes_per_pixel = size_of::<[f64; 3]>()
        .checked_mul(3)
        .and_then(|bytes| bytes.checked_add(size_of::<u32>()))
        .and_then(|bytes| bytes.checked_add(size_of::<AdaptiveDecision>()))
        .ok_or(RenderExecutionError::Internal(
            "adaptive bytes-per-pixel overflow",
        ))?;
    u64::try_from(pixel_count)
        .ok()
        .and_then(|count| count.checked_mul(bytes_per_pixel as u64))
        .ok_or(RenderExecutionError::Config(
            RenderExecutionConfigError::InvalidImageDimensions,
        ))
}

#[allow(clippy::too_many_arguments)]
fn trace_adaptive_pixel(
    scene: &Scene,
    lighting: &SceneLighting<'_>,
    cx: &Cx<'_>,
    settings: &Settings,
    policy: AdaptiveSamplingConfig,
    kn: f64,
    sobol: Option<&Sobol>,
    path_sobol: Option<&Sobol>,
    key: [u32; 2],
    pixel: u32,
    shutter: Option<ShutterInterval>,
    camera_path: CameraPath<'_>,
) -> Result<AdaptivePixelAccumulator, RenderTileFailure> {
    let mut accumulator = AdaptivePixelAccumulator::EMPTY;
    for sample in 0..settings.spp {
        cx.checkpoint()
            .map_err(|_| RenderTileFailure::Tracer(TracerError::Cancelled))?;
        let xyz = trace_pixel_sample(
            scene,
            lighting,
            cx,
            settings,
            kn,
            sobol,
            path_sobol,
            key,
            pixel,
            sample,
            shutter,
            camera_path,
        )
        .map_err(RenderTileFailure::Tracer)?;
        accumulator.push(xyz).map_err(RenderTileFailure::Adaptive)?;
        if let Some(decision) = accumulator.decision(policy, settings.spp) {
            accumulator.decision = Some(decision);
            return Ok(accumulator);
        }
    }
    Err(RenderTileFailure::Internal(
        "adaptive pixel reached no terminal decision",
    ))
}

struct AdaptiveRenderKernel<'run, 'assets> {
    scene: &'assets Scene,
    lighting: &'run SceneLighting<'assets>,
    settings: &'run Settings,
    policy: AdaptiveSamplingConfig,
    state: &'run Mutex<AdaptiveRenderState>,
    failures: &'run Mutex<Option<(u64, RenderTileFailure)>>,
    layout: RenderTileLayout,
    shutter: Option<ShutterInterval>,
    camera_path: CameraPath<'assets>,
    sobol: Option<&'run Sobol>,
    path_sobol: Option<&'run Sobol>,
    compute_ns: &'run AtomicU64,
    merge_ns: &'run AtomicU64,
}

impl AdaptiveRenderKernel<'_, '_> {
    fn fail(&self, tile: u64, failure: RenderTileFailure) -> ControlFlow<Cancelled, ()> {
        let mut recorded = self
            .failures
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if recorded
            .as_ref()
            .is_none_or(|(recorded_tile, _)| tile < *recorded_tile)
        {
            *recorded = Some((tile, failure));
        }
        ControlFlow::Break(Cancelled)
    }

    fn run_tile(&self, tile: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, ()> {
        if cx.checkpoint().is_err() {
            return ControlFlow::Break(Cancelled);
        }
        let Some(bounds) = self.layout.bounds(tile) else {
            return self.fail(
                tile,
                RenderTileFailure::Internal("adaptive tile outside planned layout"),
            );
        };
        let Some(pixel_count) = bounds
            .width
            .checked_mul(bounds.height)
            .and_then(|count| usize::try_from(count).ok())
        else {
            return self.fail(
                tile,
                RenderTileFailure::Internal("adaptive tile pixel count overflow"),
            );
        };
        let mut pixels = Vec::new();
        if pixels.try_reserve_exact(pixel_count).is_err() {
            return self.fail(
                tile,
                RenderTileFailure::Allocation(AllocError::OutOfMemory {
                    site: "render-adaptive-tile-pixels",
                    requested_bytes: pixel_count
                        .saturating_mul(size_of::<AdaptivePixelAccumulator>()),
                }),
            );
        }
        let compute_started = Instant::now();
        let key = [
            (self.settings.seed & 0xffff_ffff) as u32,
            (self.settings.seed >> 32) as u32,
        ];
        let kn = 1.0 / y_integral();
        for py in bounds.y..bounds.y + bounds.height {
            if cx.checkpoint().is_err() {
                atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                return ControlFlow::Break(Cancelled);
            }
            for px in bounds.x..bounds.x + bounds.width {
                let Some(pixel) = py
                    .checked_mul(self.settings.width)
                    .and_then(|row| row.checked_add(px))
                else {
                    atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                    return self.fail(
                        tile,
                        RenderTileFailure::Internal("adaptive pixel identity overflow"),
                    );
                };
                match trace_adaptive_pixel(
                    self.scene,
                    self.lighting,
                    cx,
                    self.settings,
                    self.policy,
                    kn,
                    self.sobol,
                    self.path_sobol,
                    key,
                    pixel,
                    self.shutter,
                    self.camera_path,
                ) {
                    Ok(pixel) => pixels.push(pixel),
                    Err(RenderTileFailure::Tracer(TracerError::Cancelled)) => {
                        atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                        return ControlFlow::Break(Cancelled);
                    }
                    Err(error) => {
                        atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                        return self.fail(tile, error);
                    }
                }
            }
        }
        atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
        if cx.checkpoint().is_err() {
            return ControlFlow::Break(Cancelled);
        }

        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let merge_started = Instant::now();
        let mut source_offset = 0usize;
        for py in bounds.y..bounds.y + bounds.height {
            if cx.checkpoint().is_err() {
                atomic_saturating_add(self.merge_ns, elapsed_ns(merge_started));
                return ControlFlow::Break(Cancelled);
            }
            let destination = py as usize * self.settings.width as usize + bounds.x as usize;
            for column in 0..bounds.width as usize {
                let pixel = pixels[source_offset + column];
                let index = destination + column;
                state.xyz[index] = pixel.sum_xyz;
                state.mean_xyz[index] = pixel.mean_xyz;
                state.m2_xyz[index] = pixel.m2_xyz;
                state.sample_counts[index] = pixel.samples;
                let Some(decision) = pixel.decision else {
                    atomic_saturating_add(self.merge_ns, elapsed_ns(merge_started));
                    return self.fail(
                        tile,
                        RenderTileFailure::Internal("adaptive pixel had no terminal decision"),
                    );
                };
                state.decisions[index] = decision;
            }
            source_offset += bounds.width as usize;
        }
        atomic_saturating_add(self.merge_ns, elapsed_ns(merge_started));
        ControlFlow::Continue(())
    }
}

impl TileKernel for AdaptiveRenderKernel<'_, '_> {
    type Out = ();

    fn tiles(&self) -> TilePlan {
        TilePlan::new(
            "fs-render/adaptive-spectral-film-tile-v1",
            self.layout.tile_count(),
        )
    }

    fn run(&self, tile: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, Self::Out> {
        self.run_tile(tile, cx)
    }
}

struct PendingAdaptiveRenderKernel<'run, 'assets> {
    scene: &'assets Scene,
    lighting: &'run SceneLighting<'assets>,
    settings: &'run Settings,
    policy: AdaptiveSamplingConfig,
    state: &'run Mutex<PendingAdaptiveRenderState>,
    failures: &'run Mutex<Option<(u64, RenderTileFailure)>>,
    layout: RenderTileLayout,
    shutter: Option<ShutterInterval>,
    camera_path: CameraPath<'assets>,
    sobol: Option<&'run Sobol>,
    path_sobol: Option<&'run Sobol>,
    row_quota: Option<NonZeroU32>,
    compute_ns: &'run AtomicU64,
    merge_ns: &'run AtomicU64,
}

impl PendingAdaptiveRenderKernel<'_, '_> {
    fn fail(&self, tile: u64, failure: RenderTileFailure) -> ControlFlow<Cancelled, ()> {
        let mut recorded = self
            .failures
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if recorded
            .as_ref()
            .is_none_or(|(recorded_tile, _)| tile < *recorded_tile)
        {
            *recorded = Some((tile, failure));
        }
        ControlFlow::Break(Cancelled)
    }

    fn run_tile(&self, tile: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, ()> {
        if cx.checkpoint().is_err() {
            return ControlFlow::Break(Cancelled);
        }
        let Some(bounds) = self.layout.bounds(tile) else {
            return self.fail(
                tile,
                RenderTileFailure::Internal("pending adaptive tile outside planned layout"),
            );
        };
        let initial_row = {
            let state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.next_row.get(tile as usize).copied()
        };
        let Some(initial_row) = initial_row else {
            return self.fail(
                tile,
                RenderTileFailure::Internal("pending adaptive row state outside layout"),
            );
        };
        if initial_row >= bounds.height {
            return ControlFlow::Continue(());
        }
        let terminal_row = self.row_quota.map_or(bounds.height, |quota| {
            initial_row.saturating_add(quota.get()).min(bounds.height)
        });
        let row_pixels = bounds.width as usize;
        let mut pixels = Vec::new();
        if pixels.try_reserve_exact(row_pixels).is_err() {
            return self.fail(
                tile,
                RenderTileFailure::Allocation(AllocError::OutOfMemory {
                    site: "render-pending-adaptive-row-pixels",
                    requested_bytes: row_pixels
                        .saturating_mul(size_of::<AdaptivePixelAccumulator>()),
                }),
            );
        }
        let key = [
            (self.settings.seed & 0xffff_ffff) as u32,
            (self.settings.seed >> 32) as u32,
        ];
        let kn = 1.0 / y_integral();

        loop {
            if cx.checkpoint().is_err() {
                return ControlFlow::Break(Cancelled);
            }
            let row_offset = {
                let state = self
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let Some(row) = state.next_row.get(tile as usize) else {
                    return self.fail(
                        tile,
                        RenderTileFailure::Internal("pending adaptive row state outside layout"),
                    );
                };
                *row
            };
            if row_offset >= terminal_row {
                return ControlFlow::Continue(());
            }

            let compute_started = Instant::now();
            pixels.clear();
            let y = bounds.y + row_offset;
            for column in 0..row_pixels {
                let x = bounds.x + column as u32;
                let Some(pixel) = y
                    .checked_mul(self.settings.width)
                    .and_then(|row| row.checked_add(x))
                else {
                    atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                    return self.fail(
                        tile,
                        RenderTileFailure::Internal("pending adaptive pixel identity overflow"),
                    );
                };
                match trace_adaptive_pixel(
                    self.scene,
                    self.lighting,
                    cx,
                    self.settings,
                    self.policy,
                    kn,
                    self.sobol,
                    self.path_sobol,
                    key,
                    pixel,
                    self.shutter,
                    self.camera_path,
                ) {
                    Ok(pixel) => pixels.push(pixel),
                    Err(RenderTileFailure::Tracer(TracerError::Cancelled)) => {
                        atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                        return ControlFlow::Break(Cancelled);
                    }
                    Err(error) => {
                        atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                        return self.fail(tile, error);
                    }
                }
            }
            atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
            if cx.checkpoint().is_err() {
                return ControlFlow::Break(Cancelled);
            }

            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let merge_started = Instant::now();
            if state.next_row[tile as usize] != row_offset {
                atomic_saturating_add(self.merge_ns, elapsed_ns(merge_started));
                return self.fail(
                    tile,
                    RenderTileFailure::Internal(
                        "pending adaptive row commit lost exclusive ownership",
                    ),
                );
            }
            let start = y as usize * self.settings.width as usize + bounds.x as usize;
            for (column, pixel) in pixels.iter().copied().enumerate() {
                let Some(decision) = pixel.decision else {
                    atomic_saturating_add(self.merge_ns, elapsed_ns(merge_started));
                    return self.fail(
                        tile,
                        RenderTileFailure::Internal(
                            "pending adaptive pixel had no terminal decision",
                        ),
                    );
                };
                let index = start + column;
                state.film.xyz[index] = pixel.sum_xyz;
                state.film.mean_xyz[index] = pixel.mean_xyz;
                state.film.m2_xyz[index] = pixel.m2_xyz;
                state.film.sample_counts[index] = pixel.samples;
                state.film.decisions[index] = decision;
            }
            state.next_row[tile as usize] = row_offset + 1;
            atomic_saturating_add(self.merge_ns, elapsed_ns(merge_started));
        }
    }
}

impl TileKernel for PendingAdaptiveRenderKernel<'_, '_> {
    type Out = ();

    fn tiles(&self) -> TilePlan {
        TilePlan::new(
            PENDING_ADAPTIVE_RENDER_TILE_KERNEL,
            self.layout.tile_count(),
        )
    }

    fn run(&self, tile: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, Self::Out> {
        self.run_tile(tile, cx)
    }
}

struct PendingRenderKernel<'run, 'assets> {
    scene: &'assets Scene,
    lighting: &'run SceneLighting<'assets>,
    settings: &'run Settings,
    state: &'run Mutex<PendingRenderState>,
    failures: &'run Mutex<Option<(u64, RenderTileFailure)>>,
    layout: RenderTileLayout,
    shutter: Option<ShutterInterval>,
    camera_path: CameraPath<'assets>,
    sobol: Option<&'run Sobol>,
    path_sobol: Option<&'run Sobol>,
    row_quota: Option<NonZeroU32>,
    compute_ns: &'run AtomicU64,
    merge_ns: &'run AtomicU64,
}

impl PendingRenderKernel<'_, '_> {
    fn fail(&self, tile: u64, failure: RenderTileFailure) -> ControlFlow<Cancelled, ()> {
        let mut recorded = self
            .failures
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if recorded
            .as_ref()
            .is_none_or(|(recorded_tile, _)| tile < *recorded_tile)
        {
            *recorded = Some((tile, failure));
        }
        ControlFlow::Break(Cancelled)
    }

    fn run_tile(&self, tile: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, ()> {
        if cx.checkpoint().is_err() {
            return ControlFlow::Break(Cancelled);
        }
        let Some(bounds) = self.layout.bounds(tile) else {
            return self.fail(
                tile,
                RenderTileFailure::Internal("pending tile outside planned layout"),
            );
        };
        let initial_row = {
            let state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.next_row.get(tile as usize).copied()
        };
        let Some(initial_row) = initial_row else {
            return self.fail(
                tile,
                RenderTileFailure::Internal("pending row state outside planned layout"),
            );
        };
        if initial_row >= bounds.height {
            return ControlFlow::Continue(());
        }
        let terminal_row = self.row_quota.map_or(bounds.height, |quota| {
            initial_row.saturating_add(quota.get()).min(bounds.height)
        });
        let row_pixels = bounds.width as usize;
        let mut pixels = Vec::new();
        if pixels.try_reserve_exact(row_pixels).is_err() {
            return self.fail(
                tile,
                RenderTileFailure::Allocation(AllocError::OutOfMemory {
                    site: "render-pending-row-pixels",
                    requested_bytes: row_pixels.saturating_mul(size_of::<[f64; 3]>()),
                }),
            );
        }
        let key = [
            (self.settings.seed & 0xffff_ffff) as u32,
            (self.settings.seed >> 32) as u32,
        ];
        let kn = 1.0 / y_integral();

        loop {
            if cx.checkpoint().is_err() {
                return ControlFlow::Break(Cancelled);
            }
            let row_offset = {
                let state = self
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let Some(row) = state.next_row.get(tile as usize) else {
                    return self.fail(
                        tile,
                        RenderTileFailure::Internal("pending row state outside planned layout"),
                    );
                };
                *row
            };
            if row_offset >= terminal_row {
                return ControlFlow::Continue(());
            }

            let compute_started = Instant::now();
            pixels.clear();
            {
                let state = self
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if state.next_row[tile as usize] != row_offset {
                    atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                    return self.fail(
                        tile,
                        RenderTileFailure::Internal("pending tile row advanced concurrently"),
                    );
                }
                let y = bounds.y + row_offset;
                let start = y as usize * self.settings.width as usize + bounds.x as usize;
                pixels.extend_from_slice(&state.xyz[start..start + row_pixels]);
            }
            let y = bounds.y + row_offset;
            for (column, xyz) in pixels.iter_mut().enumerate() {
                let x = bounds.x + column as u32;
                let Some(pixel) = y
                    .checked_mul(self.settings.width)
                    .and_then(|row| row.checked_add(x))
                else {
                    atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                    return self.fail(
                        tile,
                        RenderTileFailure::Internal("pending pixel identity overflow"),
                    );
                };
                for sample in 0..self.settings.spp {
                    if cx.checkpoint().is_err() {
                        atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                        return ControlFlow::Break(Cancelled);
                    }
                    let sample_xyz = match trace_pixel_sample(
                        self.scene,
                        self.lighting,
                        cx,
                        self.settings,
                        kn,
                        self.sobol,
                        self.path_sobol,
                        key,
                        pixel,
                        sample,
                        self.shutter,
                        self.camera_path,
                    ) {
                        Ok(sample_xyz) => sample_xyz,
                        Err(TracerError::Cancelled) => {
                            atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                            return ControlFlow::Break(Cancelled);
                        }
                        Err(error) => {
                            atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
                            return self.fail(tile, RenderTileFailure::Tracer(error));
                        }
                    };
                    xyz[0] += sample_xyz[0];
                    xyz[1] += sample_xyz[1];
                    xyz[2] += sample_xyz[2];
                }
            }
            atomic_saturating_add(self.compute_ns, elapsed_ns(compute_started));
            if cx.checkpoint().is_err() {
                return ControlFlow::Break(Cancelled);
            }

            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let merge_started = Instant::now();
            if state.next_row[tile as usize] != row_offset {
                atomic_saturating_add(self.merge_ns, elapsed_ns(merge_started));
                return self.fail(
                    tile,
                    RenderTileFailure::Internal("pending row commit lost exclusive ownership"),
                );
            }
            let start = y as usize * self.settings.width as usize + bounds.x as usize;
            state.xyz[start..start + row_pixels].copy_from_slice(&pixels);
            state.next_row[tile as usize] = row_offset + 1;
            atomic_saturating_add(self.merge_ns, elapsed_ns(merge_started));
        }
    }
}

impl TileKernel for PendingRenderKernel<'_, '_> {
    type Out = ();

    fn tiles(&self) -> TilePlan {
        TilePlan::new(RENDER_TILE_KERNEL, self.layout.tile_count())
    }

    fn run(&self, tile: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, Self::Out> {
        self.run_tile(tile, cx)
    }
}

trait RenderPoolRunner {
    fn run_render<K: TileKernel<Out = ()>>(
        &self,
        cx: &Cx<'_>,
        kernel: &K,
        run: RunId,
        lease: &OperationMemoryLease,
    ) -> (Result<(), RunError>, RunReport);
}

impl RenderPoolRunner for TilePool {
    fn run_render<K: TileKernel<Out = ()>>(
        &self,
        cx: &Cx<'_>,
        kernel: &K,
        run: RunId,
        lease: &OperationMemoryLease,
    ) -> (Result<(), RunError>, RunReport) {
        self.run_declared_leased_with_cx(cx, kernel, run, lease)
    }
}

impl RenderPoolRunner for ParkedTilePool<'_, LocalTaskCaps> {
    fn run_render<K: TileKernel<Out = ()>>(
        &self,
        cx: &Cx<'_>,
        kernel: &K,
        run: RunId,
        lease: &OperationMemoryLease,
    ) -> (Result<(), RunError>, RunReport) {
        self.run_declared_leased_with_cx(cx, kernel, run, lease)
    }
}

fn build_render_pool(
    execution: &RenderExecutionConfig,
    mode: ExecMode,
    scheduler_seed: u64,
) -> TilePool {
    let mut config = PoolConfig::for_host(execution.workers, scheduler_seed);
    config.mode = mode;
    config
        .quantum_weights
        .clone_from(&execution.quantum_weights);
    TilePool::new(config)
}

struct ParallelRenderResult {
    xyz: Option<Vec<[f64; 3]>>,
    requested_mode: FilmTimeMode,
    report: RenderExecutionReport,
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn render_range_parallel_impl<R: RenderPoolRunner>(
    scene: &Scene,
    cx: &Cx<'_>,
    settings: &Settings,
    base_film: Option<&Film>,
    sample_plan: Option<&IndependentPilotSamplePlan>,
    from: u32,
    to: u32,
    shutter: Option<ShutterInterval>,
    camera_path: CameraPath<'_>,
    execution: &RenderExecutionConfig,
    runner: &R,
) -> Result<ParallelRenderResult, RenderExecutionError> {
    render_range_parallel_with_medium_impl(
        scene,
        cx,
        settings,
        base_film,
        sample_plan,
        from,
        to,
        shutter,
        camera_path,
        execution,
        runner,
        #[cfg(feature = "volumes")]
        None,
        false,
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn render_range_parallel_with_medium_impl<R: RenderPoolRunner>(
    scene: &Scene,
    cx: &Cx<'_>,
    settings: &Settings,
    base_film: Option<&Film>,
    sample_plan: Option<&IndependentPilotSamplePlan>,
    from: u32,
    to: u32,
    shutter: Option<ShutterInterval>,
    camera_path: CameraPath<'_>,
    execution: &RenderExecutionConfig,
    runner: &R,
    #[cfg(feature = "volumes")] medium: Option<MediumInput<'_, '_>>,
    has_medium_emission: bool,
) -> Result<ParallelRenderResult, RenderExecutionError> {
    render_range_parallel_with_scene_exposure_impl(
        scene,
        cx,
        settings,
        base_film,
        sample_plan,
        from,
        to,
        shutter,
        camera_path,
        execution,
        runner,
        #[cfg(feature = "volumes")]
        medium,
        has_medium_emission,
        None,
        #[cfg(feature = "volumes")]
        None,
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn render_range_parallel_with_scene_exposure_impl<R: RenderPoolRunner>(
    scene: &Scene,
    cx: &Cx<'_>,
    settings: &Settings,
    base_film: Option<&Film>,
    sample_plan: Option<&IndependentPilotSamplePlan>,
    from: u32,
    to: u32,
    shutter: Option<ShutterInterval>,
    camera_path: CameraPath<'_>,
    execution: &RenderExecutionConfig,
    runner: &R,
    #[cfg(feature = "volumes")] medium: Option<MediumInput<'_, '_>>,
    has_medium_emission: bool,
    scene_exposure: Option<&SceneExposure<'_>>,
    #[cfg(feature = "volumes")] scene_media: Option<&SceneMedia<'_, '_>>,
) -> Result<ParallelRenderResult, RenderExecutionError> {
    let setup_started = Instant::now();
    if sample_plan.is_some() && (base_film.is_some() || from != 0 || to != settings.spp) {
        return Err(RenderExecutionError::Internal(
            "fixed sample plan is valid only for a fresh complete production render",
        ));
    }
    let prepared_lighting = scene_exposure.is_some();
    #[cfg(feature = "volumes")]
    let prepared_lighting = prepared_lighting || scene_media.is_some();
    let (owned_lighting, requested_mode) = if prepared_lighting {
        if defocused_exposure_camera(camera_path)
            .map_err(TracerError::from)?
            .is_some()
        {
            return Err(TracerError::Camera(CameraError::InvalidDiffraction).into());
        }
        (
            None,
            preflight_render_buffers(cx, settings, base_film, from, to, shutter, camera_path)?,
        )
    } else {
        let (lighting, mode) = preflight_render_with_medium_emission(
            scene,
            cx,
            settings,
            base_film,
            from,
            to,
            shutter,
            camera_path,
            has_medium_emission,
        )?;
        (Some(lighting), mode)
    };
    let lighting = match &owned_lighting {
        Some(lighting) => lighting,
        #[cfg(feature = "volumes")]
        None if scene_media.is_some() => &scene_media.ok_or(TracerError::InvalidInput)?.lighting,
        None => {
            scene_exposure
                .ok_or(TracerError::InvalidInput)?
                .at_time(shutter.ok_or(TracerError::InvalidInput)?.open_s())?
                .1
        }
    };
    cx.checkpoint()?;
    let layout = RenderTileLayout::try_new(
        settings.width,
        settings.height,
        execution.tile_width,
        execution.tile_height,
    )
    .map_err(RenderExecutionError::Config)?;
    let lease = OperationMemoryLease::bounded(execution.memory_limit_bytes);

    if to == from && base_film.is_some() {
        return Ok(ParallelRenderResult {
            xyz: None,
            requested_mode,
            report: empty_parallel_report(
                cx,
                layout,
                execution,
                RENDER_TILE_KERNEL,
                elapsed_ns(setup_started),
                0,
                0,
                lease.receipt(),
            ),
        });
    }

    let pixel_count = checked_pixel_len(settings.width, settings.height)?;
    let film_bytes = u64::try_from(pixel_count)
        .ok()
        .and_then(|count| count.checked_mul(size_of::<[f64; 3]>() as u64))
        .ok_or(RenderExecutionError::Config(
            RenderExecutionConfigError::InvalidImageDimensions,
        ))?;
    let sample_plan_bytes = sample_plan
        .map(|plan| {
            u64::try_from(plan.sample_counts.len())
                .ok()
                .and_then(|count| count.checked_mul(size_of::<u32>() as u64))
                .ok_or(RenderExecutionError::Internal(
                    "fixed sample plan byte accounting overflow",
                ))
        })
        .transpose()?;
    let retained_input_bytes = if base_film.is_some() {
        film_bytes
    } else {
        sample_plan_bytes.unwrap_or(0)
    };
    let retained_charge = (retained_input_bytes != 0)
        .then(|| lease.reserve("render-retained-input", retained_input_bytes))
        .transpose()
        .map_err(RenderExecutionError::Memory)?;
    let staging_charge = lease
        .reserve("render-staging-film", film_bytes)
        .map_err(RenderExecutionError::Memory)?;
    let mut staged_xyz = Vec::new();
    staged_xyz.try_reserve_exact(pixel_count).map_err(|_| {
        RenderExecutionError::Allocation(AllocError::OutOfMemory {
            site: "render-staging-film",
            requested_bytes: usize::try_from(film_bytes).unwrap_or(usize::MAX),
        })
    })?;
    staged_xyz.resize(pixel_count, [0.0; 3]);

    if to == from {
        drop(staging_charge);
        drop(retained_charge);
        let memory = lease.receipt();
        return Ok(ParallelRenderResult {
            xyz: Some(staged_xyz),
            requested_mode,
            report: empty_parallel_report(
                cx,
                layout,
                execution,
                RENDER_TILE_KERNEL,
                elapsed_ns(setup_started),
                0,
                film_bytes,
                memory,
            ),
        });
    }

    let max_tile_pixels = u64::from(execution.tile_width.min(settings.width))
        .checked_mul(u64::from(execution.tile_height.min(settings.height)))
        .ok_or(RenderExecutionError::Internal(
            "tile scratch pixel envelope overflow",
        ))?;
    let active_worker_ceiling = u64::try_from(execution.workers)
        .unwrap_or(u64::MAX)
        .min(layout.tile_count());
    let tile_scratch_envelope_bytes = max_tile_pixels
        .checked_mul(size_of::<[f64; 3]>() as u64)
        .and_then(|bytes| bytes.checked_mul(active_worker_ceiling))
        .ok_or(RenderExecutionError::Internal(
            "tile scratch byte envelope overflow",
        ))?;
    // Hold one worst-case charge across the run. Tile bodies allocate raw
    // fallible Vec storage inside this already-admitted aggregate envelope,
    // so scheduling overlap cannot turn memory admission into a race.
    let tile_scratch_charge = lease
        .reserve("render-tile-scratch-envelope", tile_scratch_envelope_bytes)
        .map_err(RenderExecutionError::Memory)?;
    let sobol_bytes = sampler_direction_bytes(settings.sampler);
    let sobol_charge = (sobol_bytes != 0)
        .then(|| lease.reserve("render-sobol-directions", sobol_bytes))
        .transpose()
        .map_err(RenderExecutionError::Memory)?;
    let sobol = pixel_sobol(settings.sampler, settings.seed);
    let path_sobol = path_sobol(settings.sampler);
    let staging = Mutex::new(staged_xyz);
    let failures = Mutex::new(None);
    let compute_ns = AtomicU64::new(0);
    let merge_ns = AtomicU64::new(0);
    let kernel = ParallelRenderKernel {
        scene,
        lighting,
        scene_exposure,
        #[cfg(feature = "volumes")]
        scene_media,
        settings,
        base_xyz: base_film.map(|film| film.xyz.as_slice()),
        staging: &staging,
        failures: &failures,
        layout,
        from,
        to,
        sample_counts: sample_plan.map(IndependentPilotSamplePlan::sample_counts),
        shutter,
        camera_path,
        #[cfg(feature = "volumes")]
        medium,
        sobol: sobol.as_ref(),
        path_sobol: path_sobol.as_ref(),
        compute_ns: &compute_ns,
        merge_ns: &merge_ns,
    };
    let setup_ns = elapsed_ns(setup_started);
    let traversal_started = Instant::now();
    let (outcome, executor) = runner.run_render(cx, &kernel, execution.run_id, &lease);
    let traversal_ns = elapsed_ns(traversal_started);
    let failure = failures
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    match outcome {
        Err(RunError::Cancelled { .. }) => {
            if let Some((_tile, failure)) = failure {
                return Err(match failure {
                    RenderTileFailure::Tracer(error) => RenderExecutionError::Tracer(error),
                    RenderTileFailure::Allocation(error) => RenderExecutionError::Allocation(error),
                    RenderTileFailure::Adaptive(error) => RenderExecutionError::Adaptive(error),
                    RenderTileFailure::Internal(detail) => RenderExecutionError::Internal(detail),
                });
            }
            return Err(RenderExecutionError::Tracer(TracerError::Cancelled));
        }
        Err(error) => return Err(RenderExecutionError::Executor(error)),
        Ok(()) => {
            if failure.is_some() {
                return Err(RenderExecutionError::Internal(
                    "tile failure side channel disagreed with executor outcome",
                ));
            }
        }
    }
    cx.checkpoint()?;
    drop(kernel);
    let staged_xyz = staging
        .into_inner()
        .map_err(|_| RenderExecutionError::Internal("successful staging mutex was poisoned"))?;
    let tile_compute_ns = compute_ns.load(Ordering::Relaxed);
    let tile_merge_ns = merge_ns.load(Ordering::Relaxed);
    let active_workers = executor.tiles_by_worker.len();
    let worker_capacity_ns = traversal_ns.saturating_mul(active_workers as u64);
    let idle_worker_ns =
        worker_capacity_ns.saturating_sub(tile_compute_ns.saturating_add(tile_merge_ns));
    drop(sobol);
    drop(sobol_charge);
    drop(tile_scratch_charge);
    drop(staging_charge);
    drop(retained_charge);
    let memory = lease.receipt();
    Ok(ParallelRenderResult {
        xyz: Some(staged_xyz),
        requested_mode,
        report: RenderExecutionReport {
            layout,
            requested_workers: execution.workers,
            workers: active_workers,
            attempt_index: 1,
            retained_film_bytes: retained_input_bytes,
            staging_film_bytes: film_bytes,
            tile_scratch_envelope_bytes,
            sampler_state_bytes: sobol_bytes,
            progress_state_bytes: 0,
            setup_ns,
            traversal_ns,
            tile_compute_ns,
            tile_merge_ns,
            publication_ns: 0,
            idle_worker_ns,
            executor,
            memory,
        },
    })
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn render_cinematic_with_aovs_execution_impl<R: RenderPoolRunner>(
    scene: &Scene,
    camera: &AnimatedCamera,
    cut_side: CutSide,
    cx: &Cx<'_>,
    settings: &Settings,
    shutter: ShutterInterval,
    config: CinematicAovConfig,
    execution: &RenderExecutionConfig,
    runner: &R,
) -> Result<CinematicAovExecutionOutput, CinematicAovExecutionError> {
    let setup_started = Instant::now();
    cx.checkpoint().map_err(RenderExecutionError::from)?;
    validate_reference_times(config, shutter)?;
    if config.captures_ids() && settings.spp > MAX_EXACT_F32_INTEGER {
        return Err(CinematicAovError::InexactSampleCount {
            samples: settings.spp,
        }
        .into());
    }
    let exposure = camera
        .admit_shutter(cx, shutter, cut_side)
        .map_err(TracerError::from)
        .map_err(RenderExecutionError::from)?;
    let camera_path = CameraPath::Cinematic { camera, exposure };
    let (lighting, requested_mode) = preflight_render(
        scene,
        cx,
        settings,
        None,
        0,
        settings.spp,
        Some(shutter),
        camera_path,
    )
    .map_err(RenderExecutionError::from)?;
    let capture_ids = config.captures_ids();
    let palette = CinematicAovPalette::try_from_scene(scene, config.limits(), capture_ids, cx)?;
    let continuity_fingerprint = cinematic_input_continuity_fingerprint(scene, camera, cx)?;
    let layout = RenderTileLayout::try_new(
        settings.width,
        settings.height,
        execution.tile_width,
        execution.tile_height,
    )
    .map_err(RenderExecutionError::Config)?;
    let lease = OperationMemoryLease::bounded(execution.memory_limit_bytes);
    let (pixel_count, staging_film_bytes) =
        CinematicAovFilm::admitted_retained_bytes(settings.width, settings.height, config)?;
    let staging_charge = lease
        .reserve("render-cinematic-aov-staging-film", staging_film_bytes)
        .map_err(RenderExecutionError::Memory)?;
    let staged = CinematicAovFilm::try_new(settings.width, settings.height, config)?;
    validate_binding(
        &staged,
        *settings,
        shutter,
        exposure.shot_id(),
        cut_side,
        &palette,
        continuity_fingerprint,
    )?;

    if settings.spp == 0 {
        drop(staging_charge);
        let memory = lease.receipt();
        return Ok(CinematicAovExecutionOutput {
            film: staged,
            report: empty_parallel_report(
                cx,
                layout,
                execution,
                CINEMATIC_AOV_TILE_KERNEL,
                elapsed_ns(setup_started),
                0,
                staging_film_bytes,
                memory,
            ),
        });
    }

    let albedo_cache = AovAlbedoCache::try_new(scene.primitives.len(), config.captures_primary())?;
    let max_tile_pixels_u64 = u64::from(execution.tile_width.min(settings.width))
        .checked_mul(u64::from(execution.tile_height.min(settings.height)))
        .ok_or(RenderExecutionError::Internal(
            "cinematic AOV tile scratch pixel envelope overflow",
        ))?;
    let max_tile_pixels = usize::try_from(max_tile_pixels_u64).map_err(|_| {
        RenderExecutionError::Internal("cinematic AOV tile scratch length overflow")
    })?;
    let active_worker_ceiling = u64::try_from(execution.workers)
        .unwrap_or(u64::MAX)
        .min(layout.tile_count());
    let tile_scratch_envelope_bytes =
        CinematicAovTileAccumulator::retained_bytes(max_tile_pixels, config.profile())?
            .checked_mul(active_worker_ceiling)
            .ok_or(RenderExecutionError::Internal(
                "cinematic AOV tile scratch byte envelope overflow",
            ))?;
    let tile_scratch_charge = lease
        .reserve(
            "render-cinematic-aov-tile-scratch-envelope",
            tile_scratch_envelope_bytes,
        )
        .map_err(RenderExecutionError::Memory)?;
    let sobol_bytes = sampler_direction_bytes(settings.sampler);
    let sobol_charge = (sobol_bytes != 0)
        .then(|| lease.reserve("render-cinematic-aov-sobol-directions", sobol_bytes))
        .transpose()
        .map_err(RenderExecutionError::Memory)?;
    let sobol = pixel_sobol(settings.sampler, settings.seed);
    let path_sobol = path_sobol(settings.sampler);
    let staging = Mutex::new(staged);
    let failures = Mutex::new(None);
    let compute_ns = AtomicU64::new(0);
    let merge_ns = AtomicU64::new(0);
    let kernel = ParallelCinematicAovKernel {
        scene,
        lighting: &lighting,
        camera,
        exposure,
        cut_side,
        settings,
        config,
        palette: &palette,
        albedo_cache: &albedo_cache,
        staging: &staging,
        failures: &failures,
        layout,
        shutter,
        camera_path,
        sobol: sobol.as_ref(),
        path_sobol: path_sobol.as_ref(),
        compute_ns: &compute_ns,
        merge_ns: &merge_ns,
    };
    let setup_ns = elapsed_ns(setup_started);
    let traversal_started = Instant::now();
    let (outcome, executor) = runner.run_render(cx, &kernel, execution.run_id, &lease);
    let traversal_ns = elapsed_ns(traversal_started);
    let failure = failures
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    match outcome {
        Err(RunError::Cancelled { .. }) => {
            if let Some((_tile, failure)) = failure {
                return Err(match failure {
                    CinematicAovTileFailure::Aov(error) => CinematicAovExecutionError::Aov(error),
                    CinematicAovTileFailure::Internal(detail) => {
                        CinematicAovExecutionError::Execution(RenderExecutionError::Internal(
                            detail,
                        ))
                    }
                });
            }
            return Err(CinematicAovExecutionError::Execution(
                RenderExecutionError::Tracer(TracerError::Cancelled),
            ));
        }
        Err(error) => {
            return Err(CinematicAovExecutionError::Execution(
                RenderExecutionError::Executor(error),
            ));
        }
        Ok(()) => {
            if failure.is_some() {
                return Err(CinematicAovExecutionError::Execution(
                    RenderExecutionError::Internal(
                        "cinematic AOV tile failure disagreed with executor outcome",
                    ),
                ));
            }
        }
    }
    cx.checkpoint().map_err(RenderExecutionError::from)?;
    drop(kernel);
    let mut film = staging.into_inner().map_err(|_| {
        CinematicAovExecutionError::Execution(RenderExecutionError::Internal(
            "successful cinematic AOV staging mutex was poisoned",
        ))
    })?;
    let publication_started = Instant::now();
    film.beauty_mut().spp_done = settings.spp;
    film.beauty_mut().time_mode = requested_mode;
    film.bind(render_binding(
        *settings,
        shutter,
        exposure.shot_id(),
        cut_side,
        palette,
        continuity_fingerprint,
    ));
    let publication_ns = elapsed_ns(publication_started);
    let tile_compute_ns = compute_ns.load(Ordering::Relaxed);
    let tile_merge_ns = merge_ns.load(Ordering::Relaxed);
    let active_workers = executor.tiles_by_worker.len();
    let worker_capacity_ns = traversal_ns.saturating_mul(active_workers as u64);
    let idle_worker_ns =
        worker_capacity_ns.saturating_sub(tile_compute_ns.saturating_add(tile_merge_ns));
    drop(sobol);
    drop(sobol_charge);
    drop(tile_scratch_charge);
    drop(staging_charge);
    let memory = lease.receipt();
    debug_assert_eq!(film.beauty().xyz.len(), pixel_count);
    Ok(CinematicAovExecutionOutput {
        film,
        report: RenderExecutionReport {
            layout,
            requested_workers: execution.workers,
            workers: active_workers,
            attempt_index: 1,
            retained_film_bytes: 0,
            staging_film_bytes,
            tile_scratch_envelope_bytes,
            sampler_state_bytes: sobol_bytes,
            progress_state_bytes: 0,
            setup_ns,
            traversal_ns,
            tile_compute_ns,
            tile_merge_ns,
            publication_ns,
            idle_worker_ns,
            executor,
            memory,
        },
    })
}

/// Tile-parallel fixed-plan cinematic render with AOVs co-staged against each
/// pixel's complete preselected production prefix.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn render_cinematic_with_independent_pilot_aovs_execution_impl<R: RenderPoolRunner>(
    scene: &Scene,
    camera: &AnimatedCamera,
    cut_side: CutSide,
    cx: &Cx<'_>,
    settings: &Settings,
    plan: IndependentPilotSamplePlan,
    shutter: ShutterInterval,
    config: CinematicAovConfig,
    execution: &RenderExecutionConfig,
    runner: &R,
) -> Result<FixedSampleCinematicAovExecutionOutput, CinematicAovExecutionError> {
    let setup_started = Instant::now();
    cx.checkpoint().map_err(RenderExecutionError::from)?;
    plan.validate_settings(settings)
        .map_err(RenderExecutionError::from)?;
    validate_reference_times(config, shutter)?;
    let exposure = camera
        .admit_shutter(cx, shutter, cut_side)
        .map_err(TracerError::from)
        .map_err(RenderExecutionError::from)?;
    let camera_path = CameraPath::Cinematic { camera, exposure };
    let (lighting, requested_mode) = preflight_render(
        scene,
        cx,
        settings,
        None,
        0,
        settings.spp,
        Some(shutter),
        camera_path,
    )
    .map_err(RenderExecutionError::from)?;
    let capture_ids = config.captures_ids();
    let palette = CinematicAovPalette::try_from_scene(scene, config.limits(), capture_ids, cx)?;
    let albedo_cache = AovAlbedoCache::try_new(scene.primitives.len(), config.captures_primary())?;
    let continuity_fingerprint = cinematic_input_continuity_fingerprint(scene, camera, cx)?;
    let layout = RenderTileLayout::try_new(
        settings.width,
        settings.height,
        execution.tile_width,
        execution.tile_height,
    )
    .map_err(RenderExecutionError::Config)?;
    let lease = OperationMemoryLease::bounded(execution.memory_limit_bytes);
    let (pixel_count, retained_payload_bytes) =
        AdaptiveAovAccumulator::admitted_fixed_retained_bytes(
            settings.width,
            settings.height,
            settings.spp,
            config,
        )?;
    let plan_bytes = u64::try_from(pixel_count)
        .ok()
        .and_then(|pixels| pixels.checked_mul(size_of::<u32>() as u64))
        .ok_or(RenderExecutionError::Internal(
            "fixed-plan cinematic AOV count-map byte overflow",
        ))?;
    let staging_film_bytes =
        retained_payload_bytes
            .checked_sub(plan_bytes)
            .ok_or(RenderExecutionError::Internal(
                "fixed-plan cinematic AOV byte accounting underflow",
            ))?;
    let retained_plan_charge = lease
        .reserve("render-retained-independent-pilot-plan", plan_bytes)
        .map_err(RenderExecutionError::Memory)?;
    let staging_charge = lease
        .reserve(
            "render-fixed-sample-cinematic-aov-staging-film",
            staging_film_bytes,
        )
        .map_err(RenderExecutionError::Memory)?;
    let xyz_bytes = u64::try_from(pixel_count)
        .ok()
        .and_then(|pixels| pixels.checked_mul(size_of::<[f64; 3]>() as u64))
        .ok_or(RenderExecutionError::Internal(
            "fixed-plan cinematic AOV beauty byte overflow",
        ))?;
    let mut xyz = Vec::new();
    xyz.try_reserve_exact(pixel_count).map_err(|_| {
        RenderExecutionError::Allocation(AllocError::OutOfMemory {
            site: "render-fixed-sample-cinematic-aov-beauty",
            requested_bytes: usize::try_from(xyz_bytes).unwrap_or(usize::MAX),
        })
    })?;
    xyz.resize(pixel_count, [0.0; 3]);
    let staging = FixedSampleCinematicAovStaging {
        xyz,
        aov: AdaptiveAovAccumulator::try_new_fixed(
            settings.width,
            settings.height,
            settings.spp,
            config,
        )?,
    };

    let max_tile_pixels_u64 = u64::from(execution.tile_width.min(settings.width))
        .checked_mul(u64::from(execution.tile_height.min(settings.height)))
        .ok_or(RenderExecutionError::Internal(
            "fixed-plan cinematic AOV tile scratch pixel envelope overflow",
        ))?;
    let max_tile_pixels = usize::try_from(max_tile_pixels_u64).map_err(|_| {
        RenderExecutionError::Internal("fixed-plan cinematic AOV tile scratch length overflow")
    })?;
    let active_worker_ceiling = u64::try_from(execution.workers)
        .unwrap_or(u64::MAX)
        .min(layout.tile_count());
    let tile_scratch_envelope_bytes =
        CinematicAovTileAccumulator::retained_bytes(max_tile_pixels, config.profile())?
            .checked_mul(active_worker_ceiling)
            .ok_or(RenderExecutionError::Internal(
                "fixed-plan cinematic AOV tile scratch byte envelope overflow",
            ))?;
    let tile_scratch_charge = lease
        .reserve(
            "render-fixed-sample-cinematic-aov-tile-scratch-envelope",
            tile_scratch_envelope_bytes,
        )
        .map_err(RenderExecutionError::Memory)?;
    let sobol_bytes = sampler_direction_bytes(settings.sampler);
    let sobol_charge = (sobol_bytes != 0)
        .then(|| {
            lease.reserve(
                "render-fixed-sample-cinematic-aov-sobol-directions",
                sobol_bytes,
            )
        })
        .transpose()
        .map_err(RenderExecutionError::Memory)?;
    let sobol = pixel_sobol(settings.sampler, settings.seed);
    let path_sobol = path_sobol(settings.sampler);
    let staging = Mutex::new(staging);
    let failures = Mutex::new(None);
    let compute_ns = AtomicU64::new(0);
    let merge_ns = AtomicU64::new(0);
    let kernel = ParallelFixedSampleCinematicAovKernel {
        scene,
        lighting: &lighting,
        camera,
        exposure,
        cut_side,
        settings,
        plan: &plan,
        config,
        palette: &palette,
        albedo_cache: &albedo_cache,
        staging: &staging,
        failures: &failures,
        layout,
        shutter,
        camera_path,
        sobol: sobol.as_ref(),
        path_sobol: path_sobol.as_ref(),
        compute_ns: &compute_ns,
        merge_ns: &merge_ns,
    };
    let setup_ns = elapsed_ns(setup_started);
    let traversal_started = Instant::now();
    let (outcome, executor) = runner.run_render(cx, &kernel, execution.run_id, &lease);
    let traversal_ns = elapsed_ns(traversal_started);
    let failure = failures
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    match outcome {
        Err(RunError::Cancelled { .. }) => {
            if let Some((_tile, failure)) = failure {
                return Err(match failure {
                    CinematicAovTileFailure::Aov(error) => CinematicAovExecutionError::Aov(error),
                    CinematicAovTileFailure::Internal(detail) => {
                        CinematicAovExecutionError::Execution(RenderExecutionError::Internal(
                            detail,
                        ))
                    }
                });
            }
            return Err(CinematicAovExecutionError::Execution(
                RenderExecutionError::Tracer(TracerError::Cancelled),
            ));
        }
        Err(error) => {
            return Err(CinematicAovExecutionError::Execution(
                RenderExecutionError::Executor(error),
            ));
        }
        Ok(()) => {
            if failure.is_some() {
                return Err(CinematicAovExecutionError::Execution(
                    RenderExecutionError::Internal(
                        "fixed-plan cinematic AOV tile failure disagreed with executor outcome",
                    ),
                ));
            }
        }
    }
    cx.checkpoint().map_err(RenderExecutionError::from)?;
    drop(kernel);
    let staged = staging.into_inner().map_err(|_| {
        CinematicAovExecutionError::Execution(RenderExecutionError::Internal(
            "successful fixed-plan cinematic AOV staging mutex was poisoned",
        ))
    })?;
    let publication_started = Instant::now();
    let beauty = FixedSampleFilm {
        width: settings.width,
        height: settings.height,
        xyz: staged.xyz,
        plan,
        sampler: settings.sampler,
        time_mode: requested_mode,
    };
    let film = staged.aov.publish_fixed(
        beauty,
        render_binding(
            *settings,
            shutter,
            exposure.shot_id(),
            cut_side,
            palette,
            continuity_fingerprint,
        ),
    )?;
    let publication_ns = elapsed_ns(publication_started);
    let tile_compute_ns = compute_ns.load(Ordering::Relaxed);
    let tile_merge_ns = merge_ns.load(Ordering::Relaxed);
    let active_workers = executor.tiles_by_worker.len();
    let worker_capacity_ns = traversal_ns.saturating_mul(active_workers as u64);
    let idle_worker_ns =
        worker_capacity_ns.saturating_sub(tile_compute_ns.saturating_add(tile_merge_ns));
    drop(sobol);
    drop(sobol_charge);
    drop(tile_scratch_charge);
    drop(staging_charge);
    drop(retained_plan_charge);
    let memory = lease.receipt();
    Ok(FixedSampleCinematicAovExecutionOutput {
        film,
        report: RenderExecutionReport {
            layout,
            requested_workers: execution.workers,
            workers: active_workers,
            attempt_index: 1,
            retained_film_bytes: plan_bytes,
            staging_film_bytes,
            tile_scratch_envelope_bytes,
            sampler_state_bytes: sobol_bytes,
            progress_state_bytes: 0,
            setup_ns,
            traversal_ns,
            tile_compute_ns,
            tile_merge_ns,
            publication_ns,
            idle_worker_ns,
            executor,
            memory,
        },
    })
}

/// Tile-parallel adaptive cinematic render with AOVs co-staged against the
/// exact per-pixel accepted path prefix.  The serial adaptive-AOV API remains
/// the arithmetic oracle; this function changes only execution topology.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn render_cinematic_adaptive_with_aovs_execution_impl<R: RenderPoolRunner>(
    scene: &Scene,
    camera: &AnimatedCamera,
    cut_side: CutSide,
    cx: &Cx<'_>,
    settings: &Settings,
    policy: AdaptiveSamplingConfig,
    shutter: ShutterInterval,
    config: CinematicAovConfig,
    execution: &RenderExecutionConfig,
    runner: &R,
) -> Result<AdaptiveCinematicAovExecutionOutput, CinematicAovExecutionError> {
    let setup_started = Instant::now();
    cx.checkpoint().map_err(RenderExecutionError::from)?;
    policy
        .validate_maximum(settings.spp)
        .map_err(CinematicAovError::Adaptive)?;
    validate_reference_times(config, shutter)?;
    let exposure = camera
        .admit_shutter(cx, shutter, cut_side)
        .map_err(TracerError::from)
        .map_err(RenderExecutionError::from)?;
    let camera_path = CameraPath::Cinematic { camera, exposure };
    let (lighting, requested_mode) = preflight_render(
        scene,
        cx,
        settings,
        None,
        0,
        settings.spp,
        Some(shutter),
        camera_path,
    )
    .map_err(RenderExecutionError::from)?;
    let capture_ids = config.captures_ids();
    let palette = CinematicAovPalette::try_from_scene(scene, config.limits(), capture_ids, cx)?;
    let albedo_cache = AovAlbedoCache::try_new(scene.primitives.len(), config.captures_primary())?;
    let continuity_fingerprint = cinematic_input_continuity_fingerprint(scene, camera, cx)?;
    let layout = RenderTileLayout::try_new(
        settings.width,
        settings.height,
        execution.tile_width,
        execution.tile_height,
    )
    .map_err(RenderExecutionError::Config)?;
    let lease = OperationMemoryLease::bounded(execution.memory_limit_bytes);
    let (pixel_count, staging_film_bytes) = AdaptiveAovAccumulator::admitted_retained_bytes(
        settings.width,
        settings.height,
        settings.spp,
        config,
    )?;
    let beauty_state_bytes = adaptive_state_bytes(pixel_count)?;
    let aov_only_bytes = staging_film_bytes.checked_sub(beauty_state_bytes).ok_or(
        RenderExecutionError::Internal("adaptive cinematic AOV staging byte accounting underflow"),
    )?;
    let staging_charge = lease
        .reserve(
            "render-adaptive-cinematic-aov-staging-film",
            staging_film_bytes,
        )
        .map_err(RenderExecutionError::Memory)?;
    let staging = AdaptiveCinematicAovStaging {
        beauty: AdaptiveRenderState::try_new(pixel_count, beauty_state_bytes)?,
        aov: AdaptiveAovAccumulator::try_new(
            settings.width,
            settings.height,
            settings.spp,
            config,
        )?,
    };

    let max_tile_pixels_u64 = u64::from(execution.tile_width.min(settings.width))
        .checked_mul(u64::from(execution.tile_height.min(settings.height)))
        .ok_or(RenderExecutionError::Internal(
            "adaptive cinematic AOV tile scratch pixel envelope overflow",
        ))?;
    let max_tile_pixels = usize::try_from(max_tile_pixels_u64).map_err(|_| {
        RenderExecutionError::Internal("adaptive cinematic AOV tile scratch length overflow")
    })?;
    let active_worker_ceiling = u64::try_from(execution.workers)
        .unwrap_or(u64::MAX)
        .min(layout.tile_count());
    let per_tile_scratch_bytes =
        CinematicAovTileAccumulator::retained_bytes(max_tile_pixels, config.profile())?
            .checked_add(
                u64::try_from(max_tile_pixels)
                    .ok()
                    .and_then(|pixels| {
                        pixels.checked_mul(size_of::<AdaptivePixelAccumulator>() as u64)
                    })
                    .ok_or(RenderExecutionError::Internal(
                        "adaptive cinematic AOV adaptive tile scratch byte overflow",
                    ))?,
            )
            .ok_or(RenderExecutionError::Internal(
                "adaptive cinematic AOV tile scratch byte envelope overflow",
            ))?;
    let tile_scratch_envelope_bytes = per_tile_scratch_bytes
        .checked_mul(active_worker_ceiling)
        .ok_or(RenderExecutionError::Internal(
            "adaptive cinematic AOV tile scratch worker envelope overflow",
        ))?;
    let tile_scratch_charge = lease
        .reserve(
            "render-adaptive-cinematic-aov-tile-scratch-envelope",
            tile_scratch_envelope_bytes,
        )
        .map_err(RenderExecutionError::Memory)?;
    let sobol_bytes = sampler_direction_bytes(settings.sampler);
    let sobol_charge = (sobol_bytes != 0)
        .then(|| {
            lease.reserve(
                "render-adaptive-cinematic-aov-sobol-directions",
                sobol_bytes,
            )
        })
        .transpose()
        .map_err(RenderExecutionError::Memory)?;
    let sobol = pixel_sobol(settings.sampler, settings.seed);
    let path_sobol = path_sobol(settings.sampler);
    let staging = Mutex::new(staging);
    let failures = Mutex::new(None);
    let compute_ns = AtomicU64::new(0);
    let merge_ns = AtomicU64::new(0);
    let kernel = ParallelAdaptiveCinematicAovKernel {
        scene,
        lighting: &lighting,
        camera,
        exposure,
        cut_side,
        settings,
        policy,
        config,
        palette: &palette,
        albedo_cache: &albedo_cache,
        staging: &staging,
        failures: &failures,
        layout,
        shutter,
        camera_path,
        sobol: sobol.as_ref(),
        path_sobol: path_sobol.as_ref(),
        compute_ns: &compute_ns,
        merge_ns: &merge_ns,
    };
    let setup_ns = elapsed_ns(setup_started);
    let traversal_started = Instant::now();
    let (outcome, executor) = runner.run_render(cx, &kernel, execution.run_id, &lease);
    let traversal_ns = elapsed_ns(traversal_started);
    let failure = failures
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    match outcome {
        Err(RunError::Cancelled { .. }) => {
            if let Some((_tile, failure)) = failure {
                return Err(match failure {
                    CinematicAovTileFailure::Aov(error) => CinematicAovExecutionError::Aov(error),
                    CinematicAovTileFailure::Internal(detail) => {
                        CinematicAovExecutionError::Execution(RenderExecutionError::Internal(
                            detail,
                        ))
                    }
                });
            }
            return Err(CinematicAovExecutionError::Execution(
                RenderExecutionError::Tracer(TracerError::Cancelled),
            ));
        }
        Err(error) => {
            return Err(CinematicAovExecutionError::Execution(
                RenderExecutionError::Executor(error),
            ));
        }
        Ok(()) => {
            if failure.is_some() {
                return Err(CinematicAovExecutionError::Execution(
                    RenderExecutionError::Internal(
                        "adaptive cinematic AOV tile failure disagreed with executor outcome",
                    ),
                ));
            }
        }
    }
    cx.checkpoint().map_err(RenderExecutionError::from)?;
    drop(kernel);
    let staging = staging.into_inner().map_err(|_| {
        CinematicAovExecutionError::Execution(RenderExecutionError::Internal(
            "successful adaptive cinematic AOV staging mutex was poisoned",
        ))
    })?;
    let tile_compute_ns = compute_ns.load(Ordering::Relaxed);
    let tile_merge_ns = merge_ns.load(Ordering::Relaxed);
    let active_workers = executor.tiles_by_worker.len();
    let idle_worker_ns = traversal_ns
        .saturating_mul(active_workers as u64)
        .saturating_sub(tile_compute_ns.saturating_add(tile_merge_ns));
    drop(sobol);
    drop(sobol_charge);
    drop(tile_scratch_charge);
    // Publication transfers the adaptive beauty state and aligned AOV planes
    // to the returned film, so this operation lease no longer owns them.
    drop(staging_charge);
    let memory = lease.receipt();
    let publication_started = Instant::now();
    let beauty = staging.beauty.into_film(settings, policy, requested_mode);
    let film = staging.aov.publish(
        beauty,
        adaptive_render_binding(
            *settings,
            shutter,
            exposure.shot_id(),
            cut_side,
            palette,
            continuity_fingerprint,
            policy,
        ),
    )?;
    let publication_ns = elapsed_ns(publication_started);
    debug_assert_eq!(film.beauty().xyz_sums().len(), pixel_count);
    debug_assert_eq!(
        film.retained_bytes(),
        aov_only_bytes.saturating_add(beauty_state_bytes),
        "AOV retained-byte contract must continue to include adaptive beauty state"
    );
    Ok(AdaptiveCinematicAovExecutionOutput {
        film,
        report: RenderExecutionReport {
            layout,
            requested_workers: execution.workers,
            workers: active_workers,
            attempt_index: 1,
            retained_film_bytes: 0,
            staging_film_bytes,
            tile_scratch_envelope_bytes,
            sampler_state_bytes: sobol_bytes,
            progress_state_bytes: 0,
            setup_ns,
            traversal_ns,
            tile_compute_ns,
            tile_merge_ns,
            publication_ns,
            idle_worker_ns,
            executor,
            memory,
        },
    })
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn render_adaptive_parallel_impl<R: RenderPoolRunner>(
    scene: &Scene,
    cx: &Cx<'_>,
    settings: &Settings,
    policy: AdaptiveSamplingConfig,
    shutter: Option<ShutterInterval>,
    camera_path: CameraPath<'_>,
    execution: &RenderExecutionConfig,
    runner: &R,
) -> Result<AdaptiveRenderOutput, RenderExecutionError> {
    let setup_started = Instant::now();
    policy.validate_maximum(settings.spp)?;
    let (lighting, requested_mode) = preflight_render(
        scene,
        cx,
        settings,
        None,
        0,
        settings.spp,
        shutter,
        camera_path,
    )?;
    let layout = RenderTileLayout::try_new(
        settings.width,
        settings.height,
        execution.tile_width,
        execution.tile_height,
    )
    .map_err(RenderExecutionError::Config)?;
    let lease = OperationMemoryLease::bounded(execution.memory_limit_bytes);
    let pixel_count = checked_pixel_len(settings.width, settings.height)?;
    let state_bytes = adaptive_state_bytes(pixel_count)?;
    let state_charge = lease
        .reserve("render-adaptive-film", state_bytes)
        .map_err(RenderExecutionError::Memory)?;
    let state = AdaptiveRenderState::try_new(pixel_count, state_bytes)?;

    let max_tile_pixels = u64::from(execution.tile_width.min(settings.width))
        .checked_mul(u64::from(execution.tile_height.min(settings.height)))
        .ok_or(RenderExecutionError::Internal(
            "adaptive tile scratch pixel envelope overflow",
        ))?;
    let active_worker_ceiling = u64::try_from(execution.workers)
        .unwrap_or(u64::MAX)
        .min(layout.tile_count());
    let tile_scratch_envelope_bytes = max_tile_pixels
        .checked_mul(size_of::<AdaptivePixelAccumulator>() as u64)
        .and_then(|bytes| bytes.checked_mul(active_worker_ceiling))
        .ok_or(RenderExecutionError::Internal(
            "adaptive tile scratch byte envelope overflow",
        ))?;
    let tile_scratch_charge = lease
        .reserve(
            "render-adaptive-tile-scratch-envelope",
            tile_scratch_envelope_bytes,
        )
        .map_err(RenderExecutionError::Memory)?;
    let sampler_state_bytes = sampler_direction_bytes(settings.sampler);
    let sampler_charge = (sampler_state_bytes != 0)
        .then(|| lease.reserve("render-adaptive-sobol-directions", sampler_state_bytes))
        .transpose()
        .map_err(RenderExecutionError::Memory)?;
    let sobol = pixel_sobol(settings.sampler, settings.seed);
    let path_sobol = path_sobol(settings.sampler);
    let state = Mutex::new(state);
    let failures = Mutex::new(None);
    let compute_ns = AtomicU64::new(0);
    let merge_ns = AtomicU64::new(0);
    let kernel = AdaptiveRenderKernel {
        scene,
        lighting: &lighting,
        settings,
        policy,
        state: &state,
        failures: &failures,
        layout,
        shutter,
        camera_path,
        sobol: sobol.as_ref(),
        path_sobol: path_sobol.as_ref(),
        compute_ns: &compute_ns,
        merge_ns: &merge_ns,
    };
    let setup_ns = elapsed_ns(setup_started);
    let traversal_started = Instant::now();
    let (outcome, executor) = runner.run_render(cx, &kernel, execution.run_id, &lease);
    let traversal_ns = elapsed_ns(traversal_started);
    let failure = failures
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    if let Some(error) = render_outcome_error(outcome, failure) {
        return Err(error);
    }
    cx.checkpoint()?;
    drop(kernel);
    let state = state
        .into_inner()
        .map_err(|_| RenderExecutionError::Internal("adaptive state mutex was poisoned"))?;
    let tile_compute_ns = compute_ns.load(Ordering::Relaxed);
    let tile_merge_ns = merge_ns.load(Ordering::Relaxed);
    let active_workers = executor.tiles_by_worker.len();
    let idle_worker_ns = traversal_ns
        .saturating_mul(active_workers as u64)
        .saturating_sub(tile_compute_ns.saturating_add(tile_merge_ns));
    drop(sobol);
    drop(sampler_charge);
    drop(tile_scratch_charge);
    // Publication transfers every adaptive AOV allocation to the returned
    // film, so the operation lease no longer owns those bytes.
    drop(state_charge);
    let memory = lease.receipt();
    let publication_started = Instant::now();
    let film = state.into_film(settings, policy, requested_mode);
    let publication_ns = elapsed_ns(publication_started);
    Ok(AdaptiveRenderOutput {
        film,
        report: RenderExecutionReport {
            layout,
            requested_workers: execution.workers,
            workers: active_workers,
            attempt_index: 1,
            retained_film_bytes: 0,
            staging_film_bytes: state_bytes,
            tile_scratch_envelope_bytes,
            sampler_state_bytes,
            progress_state_bytes: 0,
            setup_ns,
            traversal_ns,
            tile_compute_ns,
            tile_merge_ns,
            publication_ns,
            idle_worker_ns,
            executor,
            memory,
        },
    })
}

fn empty_parallel_report(
    cx: &Cx<'_>,
    layout: RenderTileLayout,
    execution: &RenderExecutionConfig,
    kernel: &'static str,
    setup_ns: u64,
    retained_film_bytes: u64,
    staging_film_bytes: u64,
    memory: LeaseReceipt,
) -> RenderExecutionReport {
    RenderExecutionReport {
        layout,
        requested_workers: execution.workers,
        workers: 0,
        attempt_index: 0,
        retained_film_bytes,
        staging_film_bytes,
        tile_scratch_envelope_bytes: 0,
        sampler_state_bytes: 0,
        progress_state_bytes: 0,
        setup_ns,
        traversal_ns: 0,
        tile_compute_ns: 0,
        tile_merge_ns: 0,
        publication_ns: 0,
        idle_worker_ns: 0,
        executor: RunReport {
            kernel,
            mode: cx.mode().name(),
            declared_run: execution.run_id,
            completed: 0,
            total: 0,
            steals: 0,
            cross_ccd_steals: 0,
            cancel_latencies_ns: Vec::new(),
            tiles_by_worker: Vec::new(),
        },
        memory,
    }
}

fn elapsed_ns(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

fn atomic_saturating_add(target: &AtomicU64, value: u64) {
    let _ = target.try_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
        Some(current.saturating_add(value))
    });
}

impl<'assets> PendingRender<'assets> {
    /// Begin a fresh static render whose partial pixels remain opaque until a
    /// complete attempt publishes the final film.
    pub fn begin_static(
        scene: &'assets Scene,
        cx: &Cx<'_>,
        settings: Settings,
        execution: RenderExecutionConfig,
    ) -> Result<Self, RenderExecutionError> {
        Self::begin_impl(scene, cx, settings, None, CameraPath::Legacy, execution)
    }

    /// Begin a fresh legacy-camera motion render.
    pub fn begin_motion(
        scene: &'assets Scene,
        cx: &Cx<'_>,
        settings: Settings,
        shutter: ShutterInterval,
        execution: RenderExecutionConfig,
    ) -> Result<Self, RenderExecutionError> {
        Self::begin_impl(
            scene,
            cx,
            settings,
            Some(shutter),
            CameraPath::Legacy,
            execution,
        )
    }

    /// Begin a fresh cinematic-camera render with one admitted exposure.
    #[allow(clippy::too_many_arguments)]
    pub fn begin_cinematic(
        scene: &'assets Scene,
        camera: &'assets AnimatedCamera,
        cut_side: CutSide,
        cx: &Cx<'_>,
        settings: Settings,
        shutter: ShutterInterval,
        execution: RenderExecutionConfig,
    ) -> Result<Self, RenderExecutionError> {
        let exposure = camera
            .admit_shutter(cx, shutter, cut_side)
            .map_err(TracerError::from)?;
        Self::begin_impl(
            scene,
            cx,
            settings,
            Some(shutter),
            CameraPath::Cinematic { camera, exposure },
            execution,
        )
    }

    fn begin_impl(
        scene: &'assets Scene,
        cx: &Cx<'_>,
        settings: Settings,
        shutter: Option<ShutterInterval>,
        camera_path: CameraPath<'assets>,
        execution: RenderExecutionConfig,
    ) -> Result<Self, RenderExecutionError> {
        let setup_started = Instant::now();
        let (lighting, requested_mode) = preflight_render(
            scene,
            cx,
            &settings,
            None,
            0,
            settings.spp,
            shutter,
            camera_path,
        )?;
        let layout = RenderTileLayout::try_new(
            settings.width,
            settings.height,
            execution.tile_width,
            execution.tile_height,
        )
        .map_err(RenderExecutionError::Config)?;
        let lease = OperationMemoryLease::bounded(execution.memory_limit_bytes);
        let pixel_count = checked_pixel_len(settings.width, settings.height)?;
        let film_bytes = u64::try_from(pixel_count)
            .ok()
            .and_then(|count| count.checked_mul(size_of::<[f64; 3]>() as u64))
            .ok_or(RenderExecutionError::Config(
                RenderExecutionConfigError::InvalidImageDimensions,
            ))?;
        let film_charge = lease
            .reserve("render-pending-film", film_bytes)
            .map_err(RenderExecutionError::Memory)?;
        let mut xyz = Vec::new();
        xyz.try_reserve_exact(pixel_count).map_err(|_| {
            RenderExecutionError::Allocation(AllocError::OutOfMemory {
                site: "render-pending-film",
                requested_bytes: usize::try_from(film_bytes).unwrap_or(usize::MAX),
            })
        })?;
        xyz.resize(pixel_count, [0.0; 3]);

        let tile_count = usize::try_from(layout.tile_count()).map_err(|_| {
            RenderExecutionError::Internal("pending tile count exceeds address space")
        })?;
        let progress_state_bytes = u64::try_from(tile_count)
            .ok()
            .and_then(|count| count.checked_mul(size_of::<u32>() as u64))
            .ok_or(RenderExecutionError::Internal(
                "pending row-prefix byte count overflow",
            ))?;
        let progress_charge = lease
            .reserve("render-pending-row-prefixes", progress_state_bytes)
            .map_err(RenderExecutionError::Memory)?;
        let mut next_row = Vec::new();
        next_row.try_reserve_exact(tile_count).map_err(|_| {
            RenderExecutionError::Allocation(AllocError::OutOfMemory {
                site: "render-pending-row-prefixes",
                requested_bytes: usize::try_from(progress_state_bytes).unwrap_or(usize::MAX),
            })
        })?;
        next_row.resize(tile_count, 0);
        if settings.spp == 0 {
            for (tile, row) in next_row.iter_mut().enumerate() {
                *row = layout
                    .bounds(tile as u64)
                    .ok_or(RenderExecutionError::Internal(
                        "pending zero-sample tile outside layout",
                    ))?
                    .height;
            }
        }

        let needs_sobol = settings.spp != 0 && sampler_uses_pixel_sobol(settings.sampler);
        let sampler_state_bytes = if settings.spp == 0 {
            0
        } else {
            sampler_direction_bytes(settings.sampler)
        };
        let sampler_charge = (sampler_state_bytes != 0)
            .then(|| lease.reserve("render-pending-sobol-directions", sampler_state_bytes))
            .transpose()
            .map_err(RenderExecutionError::Memory)?;
        let sobol = needs_sobol.then(|| Sobol::scrambled(3, settings.seed));
        let path_sobol = (settings.spp != 0)
            .then(|| path_sobol(settings.sampler))
            .flatten();
        Ok(Self {
            scene,
            lighting,
            settings,
            shutter,
            camera_path,
            requested_mode,
            execution_mode: cx.mode(),
            execution_budget: cx.budget(),
            execution,
            layout,
            state: Mutex::new(PendingRenderState { xyz, next_row }),
            sobol,
            path_sobol,
            lease,
            film_charge: Some(film_charge),
            progress_charge: Some(progress_charge),
            sampler_charge,
            film_bytes,
            progress_state_bytes,
            sampler_state_bytes,
            setup_ns: elapsed_ns(setup_started),
            attempts: 0,
        })
    }

    /// Current row/tile progress without exposing partially accumulated pixels.
    #[must_use]
    pub fn progress(&self) -> RenderProgress {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        pending_progress(self.layout, &state.next_row, self.attempts)
    }

    /// Resume using a one-shot scoped worker lane. On refusal, the returned
    /// suspension owns this exact job for retry under a fresh `Cx`.
    pub fn resume(self, cx: &Cx<'_>) -> Result<RenderExecutionOutput, RenderSuspension<'assets>> {
        let mut work = self;
        work.start_attempt();
        if cx.mode() != work.execution_mode {
            let cause =
                RenderExecutionError::Config(RenderExecutionConfigError::ResumeModeMismatch {
                    expected: work.execution_mode,
                    actual: cx.mode(),
                });
            return Err(work.suspend_without_dispatch(cx, cause));
        }
        if cx.budget() != work.execution_budget {
            return Err(work.suspend_without_dispatch(
                cx,
                RenderExecutionError::Config(RenderExecutionConfigError::ResumeBudgetMismatch),
            ));
        }
        let pool = build_render_pool(&work.execution, cx.mode(), work.settings.seed);
        work.resume_with_runner(cx, &pool)
    }

    /// Resume on an already-parked animation/batch crew.
    pub fn resume_on_parked(
        mut self,
        renderer: &ParkedRenderScope<'_>,
        cx: &Cx<'_>,
    ) -> Result<RenderExecutionOutput, RenderSuspension<'assets>> {
        self.start_attempt();
        if cx.mode() != self.execution_mode {
            let cause =
                RenderExecutionError::Config(RenderExecutionConfigError::ResumeModeMismatch {
                    expected: self.execution_mode,
                    actual: cx.mode(),
                });
            return Err(self.suspend_without_dispatch(cx, cause));
        }
        if cx.budget() != self.execution_budget {
            return Err(self.suspend_without_dispatch(
                cx,
                RenderExecutionError::Config(RenderExecutionConfigError::ResumeBudgetMismatch),
            ));
        }
        if let Err(cause) = renderer.validate_job(cx, &self.execution) {
            return Err(self.suspend_without_dispatch(cx, cause));
        }
        self.resume_with_runner(cx, renderer.pool)
    }

    /// Advance every tile that was incomplete at attempt start by at most
    /// `rows_per_incomplete_tile` complete rows, then intentionally yield the
    /// still-opaque job at a durable-checkpoint safe point.
    ///
    /// This is a successful bounded attempt, not cancellation. Even when the
    /// quota completes the final rows, the film remains private until a later
    /// ordinary [`Self::resume`] publishes it.
    pub fn advance_to_safe_point(
        self,
        cx: &Cx<'_>,
        rows_per_incomplete_tile: NonZeroU32,
    ) -> Result<RenderCheckpointYield<'assets>, RenderSuspension<'assets>> {
        let mut work = self;
        work.start_attempt();
        if cx.mode() != work.execution_mode {
            let cause =
                RenderExecutionError::Config(RenderExecutionConfigError::ResumeModeMismatch {
                    expected: work.execution_mode,
                    actual: cx.mode(),
                });
            return Err(work.suspend_without_dispatch(cx, cause));
        }
        if cx.budget() != work.execution_budget {
            return Err(work.suspend_without_dispatch(
                cx,
                RenderExecutionError::Config(RenderExecutionConfigError::ResumeBudgetMismatch),
            ));
        }
        let pool = build_render_pool(&work.execution, cx.mode(), work.settings.seed);
        work.advance_to_safe_point_with_runner(cx, &pool, rows_per_incomplete_tile)
    }

    /// Bounded safe-point attempt on an already parked animation/batch crew.
    pub fn advance_to_safe_point_on_parked(
        mut self,
        renderer: &ParkedRenderScope<'_>,
        cx: &Cx<'_>,
        rows_per_incomplete_tile: NonZeroU32,
    ) -> Result<RenderCheckpointYield<'assets>, RenderSuspension<'assets>> {
        self.start_attempt();
        if cx.mode() != self.execution_mode {
            let cause =
                RenderExecutionError::Config(RenderExecutionConfigError::ResumeModeMismatch {
                    expected: self.execution_mode,
                    actual: cx.mode(),
                });
            return Err(self.suspend_without_dispatch(cx, cause));
        }
        if cx.budget() != self.execution_budget {
            return Err(self.suspend_without_dispatch(
                cx,
                RenderExecutionError::Config(RenderExecutionConfigError::ResumeBudgetMismatch),
            ));
        }
        if let Err(cause) = renderer.validate_job(cx, &self.execution) {
            return Err(self.suspend_without_dispatch(cx, cause));
        }
        self.advance_to_safe_point_with_runner(cx, renderer.pool, rows_per_incomplete_tile)
    }

    fn advance_to_safe_point_with_runner<R: RenderPoolRunner>(
        self,
        cx: &Cx<'_>,
        runner: &R,
        rows_per_incomplete_tile: NonZeroU32,
    ) -> Result<RenderCheckpointYield<'assets>, RenderSuspension<'assets>> {
        if cx.checkpoint().is_err() {
            return Err(self.suspend_without_dispatch(
                cx,
                RenderExecutionError::Tracer(TracerError::Cancelled),
            ));
        }
        if self.progress().completed_tiles == self.layout.tile_count() {
            return self.yield_without_dispatch(cx);
        }

        let row_pixels = u64::from(self.execution.tile_width.min(self.settings.width));
        let active_worker_ceiling = u64::try_from(self.execution.workers)
            .unwrap_or(u64::MAX)
            .min(self.layout.tile_count());
        let tile_scratch_envelope_bytes = row_pixels
            .checked_mul(size_of::<[f64; 3]>() as u64)
            .and_then(|bytes| bytes.checked_mul(active_worker_ceiling))
            .ok_or(RenderExecutionError::Internal(
                "pending row-scratch envelope overflow",
            ));
        let tile_scratch_envelope_bytes = match tile_scratch_envelope_bytes {
            Ok(bytes) => bytes,
            Err(cause) => return Err(self.suspend_without_dispatch(cx, cause)),
        };
        let tile_scratch_charge = match self.lease.reserve(
            "render-pending-row-scratch-envelope",
            tile_scratch_envelope_bytes,
        ) {
            Ok(charge) => charge,
            Err(error) => {
                return Err(self.suspend_without_dispatch(cx, RenderExecutionError::Memory(error)));
            }
        };

        let failures = Mutex::new(None);
        let compute_ns = AtomicU64::new(0);
        let merge_ns = AtomicU64::new(0);
        let kernel = PendingRenderKernel {
            scene: self.scene,
            lighting: &self.lighting,
            settings: &self.settings,
            state: &self.state,
            failures: &failures,
            layout: self.layout,
            shutter: self.shutter,
            camera_path: self.camera_path,
            sobol: self.sobol.as_ref(),
            path_sobol: self.path_sobol.as_ref(),
            row_quota: Some(rows_per_incomplete_tile),
            compute_ns: &compute_ns,
            merge_ns: &merge_ns,
        };
        let traversal_started = Instant::now();
        let (outcome, executor) =
            runner.run_render(cx, &kernel, self.execution.run_id, &self.lease);
        let traversal_ns = elapsed_ns(traversal_started);
        drop(tile_scratch_charge);
        let failure = failures
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let cause = render_outcome_error(outcome, failure);
        let tile_compute_ns = compute_ns.load(Ordering::Relaxed);
        let tile_merge_ns = merge_ns.load(Ordering::Relaxed);
        let active_workers = executor.tiles_by_worker.len();
        let idle_worker_ns = traversal_ns
            .saturating_mul(active_workers as u64)
            .saturating_sub(tile_compute_ns.saturating_add(tile_merge_ns));
        let mut report = RenderExecutionReport {
            layout: self.layout,
            requested_workers: self.execution.workers,
            workers: active_workers,
            attempt_index: self.attempts,
            retained_film_bytes: 0,
            staging_film_bytes: self.film_bytes,
            tile_scratch_envelope_bytes,
            sampler_state_bytes: self.sampler_state_bytes,
            progress_state_bytes: self.progress_state_bytes,
            setup_ns: self.setup_ns,
            traversal_ns,
            tile_compute_ns,
            tile_merge_ns,
            publication_ns: 0,
            idle_worker_ns,
            executor,
            memory: self.lease.receipt(),
        };
        if let Some(cause) = cause {
            report.memory = self.lease.receipt();
            return Err(RenderSuspension {
                work: self,
                cause,
                attempt: report,
            });
        }
        if cx.checkpoint().is_err() {
            report.memory = self.lease.receipt();
            return Err(RenderSuspension {
                work: self,
                cause: RenderExecutionError::Tracer(TracerError::Cancelled),
                attempt: report,
            });
        }
        Ok(RenderCheckpointYield {
            work: self,
            attempt: report,
        })
    }

    fn resume_with_runner<R: RenderPoolRunner>(
        self,
        cx: &Cx<'_>,
        runner: &R,
    ) -> Result<RenderExecutionOutput, RenderSuspension<'assets>> {
        if cx.checkpoint().is_err() {
            return Err(self.suspend_without_dispatch(
                cx,
                RenderExecutionError::Tracer(TracerError::Cancelled),
            ));
        }
        if self.progress().completed_tiles == self.layout.tile_count() {
            return self.publish_without_dispatch(cx);
        }

        let row_pixels = u64::from(self.execution.tile_width.min(self.settings.width));
        let active_worker_ceiling = u64::try_from(self.execution.workers)
            .unwrap_or(u64::MAX)
            .min(self.layout.tile_count());
        let tile_scratch_envelope_bytes = row_pixels
            .checked_mul(size_of::<[f64; 3]>() as u64)
            .and_then(|bytes| bytes.checked_mul(active_worker_ceiling))
            .ok_or(RenderExecutionError::Internal(
                "pending row-scratch envelope overflow",
            ));
        let tile_scratch_envelope_bytes = match tile_scratch_envelope_bytes {
            Ok(bytes) => bytes,
            Err(cause) => return Err(self.suspend_without_dispatch(cx, cause)),
        };
        let tile_scratch_charge = match self.lease.reserve(
            "render-pending-row-scratch-envelope",
            tile_scratch_envelope_bytes,
        ) {
            Ok(charge) => charge,
            Err(error) => {
                return Err(self.suspend_without_dispatch(cx, RenderExecutionError::Memory(error)));
            }
        };

        let failures = Mutex::new(None);
        let compute_ns = AtomicU64::new(0);
        let merge_ns = AtomicU64::new(0);
        let kernel = PendingRenderKernel {
            scene: self.scene,
            lighting: &self.lighting,
            settings: &self.settings,
            state: &self.state,
            failures: &failures,
            layout: self.layout,
            shutter: self.shutter,
            camera_path: self.camera_path,
            sobol: self.sobol.as_ref(),
            path_sobol: self.path_sobol.as_ref(),
            row_quota: None,
            compute_ns: &compute_ns,
            merge_ns: &merge_ns,
        };
        let traversal_started = Instant::now();
        let (outcome, executor) =
            runner.run_render(cx, &kernel, self.execution.run_id, &self.lease);
        let traversal_ns = elapsed_ns(traversal_started);
        drop(tile_scratch_charge);
        let failure = failures
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let cause = render_outcome_error(outcome, failure);
        let tile_compute_ns = compute_ns.load(Ordering::Relaxed);
        let tile_merge_ns = merge_ns.load(Ordering::Relaxed);
        let active_workers = executor.tiles_by_worker.len();
        let idle_worker_ns = traversal_ns
            .saturating_mul(active_workers as u64)
            .saturating_sub(tile_compute_ns.saturating_add(tile_merge_ns));
        let mut report = RenderExecutionReport {
            layout: self.layout,
            requested_workers: self.execution.workers,
            workers: active_workers,
            attempt_index: self.attempts,
            retained_film_bytes: 0,
            staging_film_bytes: self.film_bytes,
            tile_scratch_envelope_bytes,
            sampler_state_bytes: self.sampler_state_bytes,
            progress_state_bytes: self.progress_state_bytes,
            setup_ns: self.setup_ns,
            traversal_ns,
            tile_compute_ns,
            tile_merge_ns,
            publication_ns: 0,
            idle_worker_ns,
            executor,
            memory: self.lease.receipt(),
        };
        if let Some(cause) = cause {
            report.memory = self.lease.receipt();
            return Err(RenderSuspension {
                work: self,
                cause,
                attempt: report,
            });
        }
        if self.progress().completed_tiles != self.layout.tile_count() {
            return Err(RenderSuspension {
                work: self,
                cause: RenderExecutionError::Internal(
                    "executor succeeded before every pending row committed",
                ),
                attempt: report,
            });
        }
        if cx.checkpoint().is_err() {
            report.memory = self.lease.receipt();
            return Err(RenderSuspension {
                work: self,
                cause: RenderExecutionError::Tracer(TracerError::Cancelled),
                attempt: report,
            });
        }
        Ok(self.publish(report))
    }

    fn start_attempt(&mut self) {
        self.attempts = self.attempts.saturating_add(1);
    }

    fn suspend_without_dispatch(
        self,
        cx: &Cx<'_>,
        cause: RenderExecutionError,
    ) -> RenderSuspension<'assets> {
        let mut report = empty_parallel_report(
            cx,
            self.layout,
            &self.execution,
            RENDER_TILE_KERNEL,
            self.setup_ns,
            0,
            self.film_bytes,
            self.lease.receipt(),
        );
        report.attempt_index = self.attempts;
        report.sampler_state_bytes = self.sampler_state_bytes;
        report.progress_state_bytes = self.progress_state_bytes;
        RenderSuspension {
            work: self,
            cause,
            attempt: report,
        }
    }

    fn yield_without_dispatch(
        self,
        cx: &Cx<'_>,
    ) -> Result<RenderCheckpointYield<'assets>, RenderSuspension<'assets>> {
        if cx.checkpoint().is_err() {
            return Err(self.suspend_without_dispatch(
                cx,
                RenderExecutionError::Tracer(TracerError::Cancelled),
            ));
        }
        let mut report = empty_parallel_report(
            cx,
            self.layout,
            &self.execution,
            RENDER_TILE_KERNEL,
            self.setup_ns,
            0,
            self.film_bytes,
            self.lease.receipt(),
        );
        report.attempt_index = self.attempts;
        report.sampler_state_bytes = self.sampler_state_bytes;
        report.progress_state_bytes = self.progress_state_bytes;
        Ok(RenderCheckpointYield {
            work: self,
            attempt: report,
        })
    }

    fn publish_without_dispatch(
        self,
        cx: &Cx<'_>,
    ) -> Result<RenderExecutionOutput, RenderSuspension<'assets>> {
        if cx.checkpoint().is_err() {
            return Err(self.suspend_without_dispatch(
                cx,
                RenderExecutionError::Tracer(TracerError::Cancelled),
            ));
        }
        let mut report = empty_parallel_report(
            cx,
            self.layout,
            &self.execution,
            RENDER_TILE_KERNEL,
            self.setup_ns,
            0,
            self.film_bytes,
            self.lease.receipt(),
        );
        report.attempt_index = self.attempts;
        report.sampler_state_bytes = self.sampler_state_bytes;
        report.progress_state_bytes = self.progress_state_bytes;
        Ok(self.publish(report))
    }

    fn publish(mut self, mut report: RenderExecutionReport) -> RenderExecutionOutput {
        let publication_started = Instant::now();
        let state = self
            .state
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let PendingRenderState { xyz, next_row } = state;
        drop(next_row);
        drop(self.progress_charge.take());
        drop(self.sobol);
        drop(self.path_sobol);
        drop(self.sampler_charge.take());
        // Publication transfers the film allocation to the returned value, so
        // it leaves the operation lease even though `xyz` remains live.
        drop(self.film_charge.take());
        report.memory = self.lease.receipt();
        let film = Film {
            width: self.settings.width,
            height: self.settings.height,
            xyz,
            spp_done: self.settings.spp,
            time_mode: if self.settings.spp == 0 {
                FilmTimeMode::Uninitialized
            } else {
                self.requested_mode
            },
        };
        report.publication_ns = elapsed_ns(publication_started);
        RenderExecutionOutput { film, report }
    }
}

impl<'assets> PendingAdaptiveRender<'assets> {
    /// Begin a fresh static adaptive render.
    pub fn begin_static(
        scene: &'assets Scene,
        cx: &Cx<'_>,
        settings: Settings,
        policy: AdaptiveSamplingConfig,
        execution: RenderExecutionConfig,
    ) -> Result<Self, RenderExecutionError> {
        Self::begin_impl(
            scene,
            cx,
            settings,
            policy,
            None,
            CameraPath::Legacy,
            execution,
        )
    }

    /// Begin a fresh legacy-camera motion adaptive render.
    pub fn begin_motion(
        scene: &'assets Scene,
        cx: &Cx<'_>,
        settings: Settings,
        policy: AdaptiveSamplingConfig,
        shutter: ShutterInterval,
        execution: RenderExecutionConfig,
    ) -> Result<Self, RenderExecutionError> {
        Self::begin_impl(
            scene,
            cx,
            settings,
            policy,
            Some(shutter),
            CameraPath::Legacy,
            execution,
        )
    }

    /// Begin a fresh cinematic-camera adaptive render.
    #[allow(clippy::too_many_arguments)]
    pub fn begin_cinematic(
        scene: &'assets Scene,
        camera: &'assets AnimatedCamera,
        cut_side: CutSide,
        cx: &Cx<'_>,
        settings: Settings,
        policy: AdaptiveSamplingConfig,
        shutter: ShutterInterval,
        execution: RenderExecutionConfig,
    ) -> Result<Self, RenderExecutionError> {
        let exposure = camera
            .admit_shutter(cx, shutter, cut_side)
            .map_err(TracerError::from)?;
        Self::begin_impl(
            scene,
            cx,
            settings,
            policy,
            Some(shutter),
            CameraPath::Cinematic { camera, exposure },
            execution,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn begin_impl(
        scene: &'assets Scene,
        cx: &Cx<'_>,
        settings: Settings,
        policy: AdaptiveSamplingConfig,
        shutter: Option<ShutterInterval>,
        camera_path: CameraPath<'assets>,
        execution: RenderExecutionConfig,
    ) -> Result<Self, RenderExecutionError> {
        let setup_started = Instant::now();
        policy.validate_maximum(settings.spp)?;
        let (lighting, requested_mode) = preflight_render(
            scene,
            cx,
            &settings,
            None,
            0,
            settings.spp,
            shutter,
            camera_path,
        )?;
        let layout = RenderTileLayout::try_new(
            settings.width,
            settings.height,
            execution.tile_width,
            execution.tile_height,
        )
        .map_err(RenderExecutionError::Config)?;
        let lease = OperationMemoryLease::bounded(execution.memory_limit_bytes);
        let pixel_count = checked_pixel_len(settings.width, settings.height)?;
        let state_bytes = adaptive_state_bytes(pixel_count)?;
        let state_charge = lease
            .reserve("render-pending-adaptive-film", state_bytes)
            .map_err(RenderExecutionError::Memory)?;
        let film = AdaptiveRenderState::try_new(pixel_count, state_bytes)?;

        let tile_count = usize::try_from(layout.tile_count()).map_err(|_| {
            RenderExecutionError::Internal("pending adaptive tile count exceeds address space")
        })?;
        let progress_state_bytes = u64::try_from(tile_count)
            .ok()
            .and_then(|count| count.checked_mul(size_of::<u32>() as u64))
            .ok_or(RenderExecutionError::Internal(
                "pending adaptive row-prefix byte count overflow",
            ))?;
        let progress_charge = lease
            .reserve("render-pending-adaptive-row-prefixes", progress_state_bytes)
            .map_err(RenderExecutionError::Memory)?;
        let mut next_row = Vec::new();
        next_row.try_reserve_exact(tile_count).map_err(|_| {
            RenderExecutionError::Allocation(AllocError::OutOfMemory {
                site: "render-pending-adaptive-row-prefixes",
                requested_bytes: usize::try_from(progress_state_bytes).unwrap_or(usize::MAX),
            })
        })?;
        next_row.resize(tile_count, 0);

        let sampler_state_bytes = if settings.spp == 0 {
            0
        } else {
            sampler_direction_bytes(settings.sampler)
        };
        let sampler_charge = (sampler_state_bytes != 0)
            .then(|| {
                lease.reserve(
                    "render-pending-adaptive-sobol-directions",
                    sampler_state_bytes,
                )
            })
            .transpose()
            .map_err(RenderExecutionError::Memory)?;
        let sobol = (settings.spp != 0)
            .then(|| pixel_sobol(settings.sampler, settings.seed))
            .flatten();
        let path_sobol = (settings.spp != 0)
            .then(|| path_sobol(settings.sampler))
            .flatten();
        Ok(Self {
            scene,
            lighting,
            settings,
            policy,
            shutter,
            camera_path,
            requested_mode,
            execution_mode: cx.mode(),
            execution_budget: cx.budget(),
            execution,
            layout,
            state: Mutex::new(PendingAdaptiveRenderState { film, next_row }),
            sobol,
            path_sobol,
            lease,
            state_charge: Some(state_charge),
            progress_charge: Some(progress_charge),
            sampler_charge,
            state_bytes,
            progress_state_bytes,
            sampler_state_bytes,
            setup_ns: elapsed_ns(setup_started),
            attempts: 0,
        })
    }

    /// Current row/tile progress without exposing partial film state.
    #[must_use]
    pub fn progress(&self) -> RenderProgress {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        pending_progress(self.layout, &state.next_row, self.attempts)
    }

    /// Resume on a one-shot scoped worker lane.
    pub fn resume(
        self,
        cx: &Cx<'_>,
    ) -> Result<AdaptiveRenderOutput, AdaptiveRenderSuspension<'assets>> {
        let mut work = self;
        work.start_attempt();
        if cx.mode() != work.execution_mode {
            let cause =
                RenderExecutionError::Config(RenderExecutionConfigError::ResumeModeMismatch {
                    expected: work.execution_mode,
                    actual: cx.mode(),
                });
            return Err(work.suspend_without_dispatch(cx, cause));
        }
        if cx.budget() != work.execution_budget {
            return Err(work.suspend_without_dispatch(
                cx,
                RenderExecutionError::Config(RenderExecutionConfigError::ResumeBudgetMismatch),
            ));
        }
        let pool = build_render_pool(&work.execution, cx.mode(), work.settings.seed);
        work.resume_with_runner(cx, &pool)
    }

    /// Resume on an already-parked animation/batch crew.
    pub fn resume_on_parked(
        mut self,
        renderer: &ParkedRenderScope<'_>,
        cx: &Cx<'_>,
    ) -> Result<AdaptiveRenderOutput, AdaptiveRenderSuspension<'assets>> {
        self.start_attempt();
        if cx.mode() != self.execution_mode {
            let cause =
                RenderExecutionError::Config(RenderExecutionConfigError::ResumeModeMismatch {
                    expected: self.execution_mode,
                    actual: cx.mode(),
                });
            return Err(self.suspend_without_dispatch(cx, cause));
        }
        if cx.budget() != self.execution_budget {
            return Err(self.suspend_without_dispatch(
                cx,
                RenderExecutionError::Config(RenderExecutionConfigError::ResumeBudgetMismatch),
            ));
        }
        if let Err(cause) = renderer.validate_job(cx, &self.execution) {
            return Err(self.suspend_without_dispatch(cx, cause));
        }
        self.resume_with_runner(cx, renderer.pool)
    }

    /// Advance every adaptive tile that was incomplete at attempt start by at
    /// most `rows_per_incomplete_tile` complete rows, then intentionally yield
    /// the opaque sums, moments, counts, and decisions at a safe point.
    pub fn advance_to_safe_point(
        self,
        cx: &Cx<'_>,
        rows_per_incomplete_tile: NonZeroU32,
    ) -> Result<AdaptiveRenderCheckpointYield<'assets>, AdaptiveRenderSuspension<'assets>> {
        let mut work = self;
        work.start_attempt();
        if cx.mode() != work.execution_mode {
            let cause =
                RenderExecutionError::Config(RenderExecutionConfigError::ResumeModeMismatch {
                    expected: work.execution_mode,
                    actual: cx.mode(),
                });
            return Err(work.suspend_without_dispatch(cx, cause));
        }
        if cx.budget() != work.execution_budget {
            return Err(work.suspend_without_dispatch(
                cx,
                RenderExecutionError::Config(RenderExecutionConfigError::ResumeBudgetMismatch),
            ));
        }
        let pool = build_render_pool(&work.execution, cx.mode(), work.settings.seed);
        work.advance_to_safe_point_with_runner(cx, &pool, rows_per_incomplete_tile)
    }

    /// Bounded adaptive safe-point attempt on a parked animation/batch crew.
    pub fn advance_to_safe_point_on_parked(
        mut self,
        renderer: &ParkedRenderScope<'_>,
        cx: &Cx<'_>,
        rows_per_incomplete_tile: NonZeroU32,
    ) -> Result<AdaptiveRenderCheckpointYield<'assets>, AdaptiveRenderSuspension<'assets>> {
        self.start_attempt();
        if cx.mode() != self.execution_mode {
            let cause =
                RenderExecutionError::Config(RenderExecutionConfigError::ResumeModeMismatch {
                    expected: self.execution_mode,
                    actual: cx.mode(),
                });
            return Err(self.suspend_without_dispatch(cx, cause));
        }
        if cx.budget() != self.execution_budget {
            return Err(self.suspend_without_dispatch(
                cx,
                RenderExecutionError::Config(RenderExecutionConfigError::ResumeBudgetMismatch),
            ));
        }
        if let Err(cause) = renderer.validate_job(cx, &self.execution) {
            return Err(self.suspend_without_dispatch(cx, cause));
        }
        self.advance_to_safe_point_with_runner(cx, renderer.pool, rows_per_incomplete_tile)
    }

    fn advance_to_safe_point_with_runner<R: RenderPoolRunner>(
        self,
        cx: &Cx<'_>,
        runner: &R,
        rows_per_incomplete_tile: NonZeroU32,
    ) -> Result<AdaptiveRenderCheckpointYield<'assets>, AdaptiveRenderSuspension<'assets>> {
        if cx.checkpoint().is_err() {
            return Err(self.suspend_without_dispatch(
                cx,
                RenderExecutionError::Tracer(TracerError::Cancelled),
            ));
        }
        if self.progress().completed_tiles == self.layout.tile_count() {
            return self.yield_without_dispatch(cx);
        }

        let row_pixels = u64::from(self.execution.tile_width.min(self.settings.width));
        let active_worker_ceiling = u64::try_from(self.execution.workers)
            .unwrap_or(u64::MAX)
            .min(self.layout.tile_count());
        let tile_scratch_envelope_bytes = row_pixels
            .checked_mul(size_of::<AdaptivePixelAccumulator>() as u64)
            .and_then(|bytes| bytes.checked_mul(active_worker_ceiling))
            .ok_or(RenderExecutionError::Internal(
                "pending adaptive row-scratch envelope overflow",
            ));
        let tile_scratch_envelope_bytes = match tile_scratch_envelope_bytes {
            Ok(bytes) => bytes,
            Err(cause) => return Err(self.suspend_without_dispatch(cx, cause)),
        };
        let tile_scratch_charge = match self.lease.reserve(
            "render-pending-adaptive-row-scratch-envelope",
            tile_scratch_envelope_bytes,
        ) {
            Ok(charge) => charge,
            Err(error) => {
                return Err(self.suspend_without_dispatch(cx, RenderExecutionError::Memory(error)));
            }
        };

        let failures = Mutex::new(None);
        let compute_ns = AtomicU64::new(0);
        let merge_ns = AtomicU64::new(0);
        let kernel = PendingAdaptiveRenderKernel {
            scene: self.scene,
            lighting: &self.lighting,
            settings: &self.settings,
            policy: self.policy,
            state: &self.state,
            failures: &failures,
            layout: self.layout,
            shutter: self.shutter,
            camera_path: self.camera_path,
            sobol: self.sobol.as_ref(),
            path_sobol: self.path_sobol.as_ref(),
            row_quota: Some(rows_per_incomplete_tile),
            compute_ns: &compute_ns,
            merge_ns: &merge_ns,
        };
        let traversal_started = Instant::now();
        let (outcome, executor) =
            runner.run_render(cx, &kernel, self.execution.run_id, &self.lease);
        let traversal_ns = elapsed_ns(traversal_started);
        drop(tile_scratch_charge);
        let failure = failures
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let cause = render_outcome_error(outcome, failure);
        let tile_compute_ns = compute_ns.load(Ordering::Relaxed);
        let tile_merge_ns = merge_ns.load(Ordering::Relaxed);
        let active_workers = executor.tiles_by_worker.len();
        let idle_worker_ns = traversal_ns
            .saturating_mul(active_workers as u64)
            .saturating_sub(tile_compute_ns.saturating_add(tile_merge_ns));
        let mut report = RenderExecutionReport {
            layout: self.layout,
            requested_workers: self.execution.workers,
            workers: active_workers,
            attempt_index: self.attempts,
            retained_film_bytes: 0,
            staging_film_bytes: self.state_bytes,
            tile_scratch_envelope_bytes,
            sampler_state_bytes: self.sampler_state_bytes,
            progress_state_bytes: self.progress_state_bytes,
            setup_ns: self.setup_ns,
            traversal_ns,
            tile_compute_ns,
            tile_merge_ns,
            publication_ns: 0,
            idle_worker_ns,
            executor,
            memory: self.lease.receipt(),
        };
        if let Some(cause) = cause {
            report.memory = self.lease.receipt();
            return Err(AdaptiveRenderSuspension {
                work: self,
                cause,
                attempt: report,
            });
        }
        if cx.checkpoint().is_err() {
            report.memory = self.lease.receipt();
            return Err(AdaptiveRenderSuspension {
                work: self,
                cause: RenderExecutionError::Tracer(TracerError::Cancelled),
                attempt: report,
            });
        }
        Ok(AdaptiveRenderCheckpointYield {
            work: self,
            attempt: report,
        })
    }

    fn resume_with_runner<R: RenderPoolRunner>(
        self,
        cx: &Cx<'_>,
        runner: &R,
    ) -> Result<AdaptiveRenderOutput, AdaptiveRenderSuspension<'assets>> {
        if cx.checkpoint().is_err() {
            return Err(self.suspend_without_dispatch(
                cx,
                RenderExecutionError::Tracer(TracerError::Cancelled),
            ));
        }
        if self.progress().completed_tiles == self.layout.tile_count() {
            return self.publish_without_dispatch(cx);
        }

        let row_pixels = u64::from(self.execution.tile_width.min(self.settings.width));
        let active_worker_ceiling = u64::try_from(self.execution.workers)
            .unwrap_or(u64::MAX)
            .min(self.layout.tile_count());
        let tile_scratch_envelope_bytes = row_pixels
            .checked_mul(size_of::<AdaptivePixelAccumulator>() as u64)
            .and_then(|bytes| bytes.checked_mul(active_worker_ceiling))
            .ok_or(RenderExecutionError::Internal(
                "pending adaptive row-scratch envelope overflow",
            ));
        let tile_scratch_envelope_bytes = match tile_scratch_envelope_bytes {
            Ok(bytes) => bytes,
            Err(cause) => return Err(self.suspend_without_dispatch(cx, cause)),
        };
        let tile_scratch_charge = match self.lease.reserve(
            "render-pending-adaptive-row-scratch-envelope",
            tile_scratch_envelope_bytes,
        ) {
            Ok(charge) => charge,
            Err(error) => {
                return Err(self.suspend_without_dispatch(cx, RenderExecutionError::Memory(error)));
            }
        };

        let failures = Mutex::new(None);
        let compute_ns = AtomicU64::new(0);
        let merge_ns = AtomicU64::new(0);
        let kernel = PendingAdaptiveRenderKernel {
            scene: self.scene,
            lighting: &self.lighting,
            settings: &self.settings,
            policy: self.policy,
            state: &self.state,
            failures: &failures,
            layout: self.layout,
            shutter: self.shutter,
            camera_path: self.camera_path,
            sobol: self.sobol.as_ref(),
            path_sobol: self.path_sobol.as_ref(),
            row_quota: None,
            compute_ns: &compute_ns,
            merge_ns: &merge_ns,
        };
        let traversal_started = Instant::now();
        let (outcome, executor) =
            runner.run_render(cx, &kernel, self.execution.run_id, &self.lease);
        let traversal_ns = elapsed_ns(traversal_started);
        drop(tile_scratch_charge);
        let failure = failures
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let cause = render_outcome_error(outcome, failure);
        let tile_compute_ns = compute_ns.load(Ordering::Relaxed);
        let tile_merge_ns = merge_ns.load(Ordering::Relaxed);
        let active_workers = executor.tiles_by_worker.len();
        let idle_worker_ns = traversal_ns
            .saturating_mul(active_workers as u64)
            .saturating_sub(tile_compute_ns.saturating_add(tile_merge_ns));
        let mut report = RenderExecutionReport {
            layout: self.layout,
            requested_workers: self.execution.workers,
            workers: active_workers,
            attempt_index: self.attempts,
            retained_film_bytes: 0,
            staging_film_bytes: self.state_bytes,
            tile_scratch_envelope_bytes,
            sampler_state_bytes: self.sampler_state_bytes,
            progress_state_bytes: self.progress_state_bytes,
            setup_ns: self.setup_ns,
            traversal_ns,
            tile_compute_ns,
            tile_merge_ns,
            publication_ns: 0,
            idle_worker_ns,
            executor,
            memory: self.lease.receipt(),
        };
        if let Some(cause) = cause {
            report.memory = self.lease.receipt();
            return Err(AdaptiveRenderSuspension {
                work: self,
                cause,
                attempt: report,
            });
        }
        if self.progress().completed_tiles != self.layout.tile_count() {
            return Err(AdaptiveRenderSuspension {
                work: self,
                cause: RenderExecutionError::Internal(
                    "executor succeeded before every pending adaptive row committed",
                ),
                attempt: report,
            });
        }
        if cx.checkpoint().is_err() {
            report.memory = self.lease.receipt();
            return Err(AdaptiveRenderSuspension {
                work: self,
                cause: RenderExecutionError::Tracer(TracerError::Cancelled),
                attempt: report,
            });
        }
        Ok(self.publish(report))
    }

    fn start_attempt(&mut self) {
        self.attempts = self.attempts.saturating_add(1);
    }

    fn suspend_without_dispatch(
        self,
        cx: &Cx<'_>,
        cause: RenderExecutionError,
    ) -> AdaptiveRenderSuspension<'assets> {
        let mut report = empty_parallel_report(
            cx,
            self.layout,
            &self.execution,
            PENDING_ADAPTIVE_RENDER_TILE_KERNEL,
            self.setup_ns,
            0,
            self.state_bytes,
            self.lease.receipt(),
        );
        report.attempt_index = self.attempts;
        report.sampler_state_bytes = self.sampler_state_bytes;
        report.progress_state_bytes = self.progress_state_bytes;
        AdaptiveRenderSuspension {
            work: self,
            cause,
            attempt: report,
        }
    }

    fn yield_without_dispatch(
        self,
        cx: &Cx<'_>,
    ) -> Result<AdaptiveRenderCheckpointYield<'assets>, AdaptiveRenderSuspension<'assets>> {
        if cx.checkpoint().is_err() {
            return Err(self.suspend_without_dispatch(
                cx,
                RenderExecutionError::Tracer(TracerError::Cancelled),
            ));
        }
        let mut report = empty_parallel_report(
            cx,
            self.layout,
            &self.execution,
            PENDING_ADAPTIVE_RENDER_TILE_KERNEL,
            self.setup_ns,
            0,
            self.state_bytes,
            self.lease.receipt(),
        );
        report.attempt_index = self.attempts;
        report.sampler_state_bytes = self.sampler_state_bytes;
        report.progress_state_bytes = self.progress_state_bytes;
        Ok(AdaptiveRenderCheckpointYield {
            work: self,
            attempt: report,
        })
    }

    fn publish_without_dispatch(
        self,
        cx: &Cx<'_>,
    ) -> Result<AdaptiveRenderOutput, AdaptiveRenderSuspension<'assets>> {
        if cx.checkpoint().is_err() {
            return Err(self.suspend_without_dispatch(
                cx,
                RenderExecutionError::Tracer(TracerError::Cancelled),
            ));
        }
        let mut report = empty_parallel_report(
            cx,
            self.layout,
            &self.execution,
            PENDING_ADAPTIVE_RENDER_TILE_KERNEL,
            self.setup_ns,
            0,
            self.state_bytes,
            self.lease.receipt(),
        );
        report.attempt_index = self.attempts;
        report.sampler_state_bytes = self.sampler_state_bytes;
        report.progress_state_bytes = self.progress_state_bytes;
        Ok(self.publish(report))
    }

    fn publish(mut self, mut report: RenderExecutionReport) -> AdaptiveRenderOutput {
        let publication_started = Instant::now();
        let state = self
            .state
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let PendingAdaptiveRenderState { film, next_row } = state;
        drop(next_row);
        drop(self.progress_charge.take());
        drop(self.sobol);
        drop(self.path_sobol);
        drop(self.sampler_charge.take());
        // Publication transfers all adaptive AOV allocations to the returned
        // film, so those bytes leave the operation lease while remaining live.
        drop(self.state_charge.take());
        report.memory = self.lease.receipt();
        let film = film.into_film(&self.settings, self.policy, self.requested_mode);
        report.publication_ns = elapsed_ns(publication_started);
        AdaptiveRenderOutput { film, report }
    }
}

fn pending_progress(layout: RenderTileLayout, next_row: &[u32], attempts: u64) -> RenderProgress {
    let mut committed_tile_rows = 0_u64;
    let mut total_tile_rows = 0_u64;
    let mut completed_tiles = 0_u64;
    for tile in 0..layout.tile_count() {
        let bounds = layout
            .bounds(tile)
            .expect("validated pending tile remains inside its layout");
        let committed = next_row[tile as usize].min(bounds.height);
        committed_tile_rows += u64::from(committed);
        total_tile_rows += u64::from(bounds.height);
        completed_tiles += u64::from(committed == bounds.height);
    }
    RenderProgress {
        committed_tile_rows,
        total_tile_rows,
        completed_tiles,
        total_tiles: layout.tile_count(),
        attempts,
    }
}

fn render_outcome_error(
    outcome: Result<(), RunError>,
    failure: Option<(u64, RenderTileFailure)>,
) -> Option<RenderExecutionError> {
    match outcome {
        Err(RunError::Cancelled { .. }) => Some(match failure {
            Some((_tile, RenderTileFailure::Tracer(error))) => RenderExecutionError::Tracer(error),
            Some((_tile, RenderTileFailure::Allocation(error))) => {
                RenderExecutionError::Allocation(error)
            }
            Some((_tile, RenderTileFailure::Adaptive(error))) => {
                RenderExecutionError::Adaptive(error)
            }
            Some((_tile, RenderTileFailure::Internal(detail))) => {
                RenderExecutionError::Internal(detail)
            }
            None => RenderExecutionError::Tracer(TracerError::Cancelled),
        }),
        Err(error) => Some(RenderExecutionError::Executor(error)),
        Ok(()) if failure.is_some() => Some(RenderExecutionError::Internal(
            "tile failure side channel disagreed with executor outcome",
        )),
        Ok(()) => None,
    }
}

/// Tile-parallel progressive static render under an explicit worker, tile,
/// memory, and run-identity policy. Publication is all-or-nothing.
pub fn render_range_with_execution(
    scene: &Scene,
    cx: &Cx<'_>,
    settings: &Settings,
    film: &mut Film,
    from: u32,
    to: u32,
    execution: &RenderExecutionConfig,
) -> Result<RenderExecutionReport, RenderExecutionError> {
    let pool = build_render_pool(execution, cx.mode(), settings.seed);
    render_range_with_execution_impl(
        scene,
        cx,
        settings,
        film,
        from,
        to,
        None,
        CameraPath::Legacy,
        execution,
        &pool,
    )
}

/// Tile-parallel progressive motion render under an explicit execution policy.
#[allow(clippy::too_many_arguments)]
pub fn render_motion_range_with_execution(
    scene: &Scene,
    cx: &Cx<'_>,
    settings: &Settings,
    film: &mut Film,
    from: u32,
    to: u32,
    shutter: ShutterInterval,
    execution: &RenderExecutionConfig,
) -> Result<RenderExecutionReport, RenderExecutionError> {
    let pool = build_render_pool(execution, cx.mode(), settings.seed);
    render_range_with_execution_impl(
        scene,
        cx,
        settings,
        film,
        from,
        to,
        Some(shutter),
        CameraPath::Legacy,
        execution,
        &pool,
    )
}

/// Tile-parallel progressive cinematic-camera render under an explicit
/// execution policy.
#[allow(clippy::too_many_arguments)]
pub fn render_cinematic_range_with_execution(
    scene: &Scene,
    camera: &AnimatedCamera,
    cut_side: CutSide,
    cx: &Cx<'_>,
    settings: &Settings,
    film: &mut Film,
    from: u32,
    to: u32,
    shutter: ShutterInterval,
    execution: &RenderExecutionConfig,
) -> Result<RenderExecutionReport, RenderExecutionError> {
    let pool = build_render_pool(execution, cx.mode(), settings.seed);
    let exposure = camera
        .admit_shutter(cx, shutter, cut_side)
        .map_err(TracerError::from)?;
    render_range_with_execution_impl(
        scene,
        cx,
        settings,
        film,
        from,
        to,
        Some(shutter),
        CameraPath::Cinematic { camera, exposure },
        execution,
        &pool,
    )
}

#[allow(clippy::too_many_arguments)]
fn render_range_with_execution_impl<R: RenderPoolRunner>(
    scene: &Scene,
    cx: &Cx<'_>,
    settings: &Settings,
    film: &mut Film,
    from: u32,
    to: u32,
    shutter: Option<ShutterInterval>,
    camera_path: CameraPath<'_>,
    execution: &RenderExecutionConfig,
    runner: &R,
) -> Result<RenderExecutionReport, RenderExecutionError> {
    let result = render_range_parallel_impl(
        scene,
        cx,
        settings,
        Some(film),
        None,
        from,
        to,
        shutter,
        camera_path,
        execution,
        runner,
    )?;
    let mut report = result.report;
    if let Some(xyz) = result.xyz {
        let publication_started = Instant::now();
        film.xyz = xyz;
        film.spp_done = to;
        if film.time_mode == FilmTimeMode::Uninitialized {
            film.time_mode = result.requested_mode;
        }
        report.publication_ns = elapsed_ns(publication_started);
    }
    Ok(report)
}

/// Render a fresh static film with one image-sized allocation plus bounded
/// per-tile scratch. Unlike progressive append, no second retained film is
/// required for transactional publication.
pub fn render_with_execution(
    scene: &Scene,
    cx: &Cx<'_>,
    settings: &Settings,
    execution: &RenderExecutionConfig,
) -> Result<RenderExecutionOutput, RenderExecutionError> {
    let pool = build_render_pool(execution, cx.mode(), settings.seed);
    render_fresh_with_execution_impl(
        scene,
        cx,
        settings,
        None,
        CameraPath::Legacy,
        execution,
        &pool,
    )
}

/// Render a fresh motion-blurred film with explicit tile execution.
pub fn render_motion_with_execution(
    scene: &Scene,
    cx: &Cx<'_>,
    settings: &Settings,
    shutter: ShutterInterval,
    execution: &RenderExecutionConfig,
) -> Result<RenderExecutionOutput, RenderExecutionError> {
    let pool = build_render_pool(execution, cx.mode(), settings.seed);
    render_fresh_with_execution_impl(
        scene,
        cx,
        settings,
        Some(shutter),
        CameraPath::Legacy,
        execution,
        &pool,
    )
}

/// Render a fresh cinematic-camera film with explicit tile execution.
#[allow(clippy::too_many_arguments)]
pub fn render_cinematic_with_execution(
    scene: &Scene,
    camera: &AnimatedCamera,
    cut_side: CutSide,
    cx: &Cx<'_>,
    settings: &Settings,
    shutter: ShutterInterval,
    execution: &RenderExecutionConfig,
) -> Result<RenderExecutionOutput, RenderExecutionError> {
    let pool = build_render_pool(execution, cx.mode(), settings.seed);
    let exposure = camera
        .admit_shutter(cx, shutter, cut_side)
        .map_err(TracerError::from)?;
    render_fresh_with_execution_impl(
        scene,
        cx,
        settings,
        Some(shutter),
        CameraPath::Cinematic { camera, exposure },
        execution,
        &pool,
    )
}

/// Render a fresh cinematic production film using fixed per-pixel counts from
/// a discarded independent pilot.
///
/// `plan` is consumed so the returned film retains the exact count map and
/// seed provenance used to normalize every pixel. Production settings must
/// use the plan's declared seed and maximum sample ceiling.
#[allow(clippy::too_many_arguments)]
pub fn render_cinematic_with_independent_pilot_execution(
    scene: &Scene,
    camera: &AnimatedCamera,
    cut_side: CutSide,
    cx: &Cx<'_>,
    settings: &Settings,
    plan: IndependentPilotSamplePlan,
    shutter: ShutterInterval,
    execution: &RenderExecutionConfig,
) -> Result<FixedSampleRenderOutput, RenderExecutionError> {
    let pool = build_render_pool(execution, cx.mode(), settings.seed);
    render_cinematic_with_independent_pilot_execution_impl(
        scene, camera, cut_side, cx, settings, plan, shutter, execution, &pool,
    )
}

/// Render a fresh cinematic-camera film with exactly aligned AOVs under an
/// explicit deterministic tile policy. The existing serial AOV API remains the
/// progressive oracle; this entry point owns one private staging film and
/// publishes it only after complete executor drain and final cancellation
/// admission.
#[allow(clippy::too_many_arguments)]
pub fn render_cinematic_with_aovs_execution(
    scene: &Scene,
    camera: &AnimatedCamera,
    cut_side: CutSide,
    cx: &Cx<'_>,
    settings: &Settings,
    shutter: ShutterInterval,
    config: CinematicAovConfig,
    execution: &RenderExecutionConfig,
) -> Result<CinematicAovExecutionOutput, CinematicAovExecutionError> {
    let pool = build_render_pool(execution, cx.mode(), settings.seed);
    render_cinematic_with_aovs_execution_impl(
        scene, camera, cut_side, cx, settings, shutter, config, execution, &pool,
    )
}

/// Render fixed-plan production beauty and exactly aligned cinematic AOVs
/// under an explicit deterministic tile policy.
#[allow(clippy::too_many_arguments)]
pub fn render_cinematic_with_independent_pilot_aovs_execution(
    scene: &Scene,
    camera: &AnimatedCamera,
    cut_side: CutSide,
    cx: &Cx<'_>,
    settings: &Settings,
    plan: IndependentPilotSamplePlan,
    shutter: ShutterInterval,
    config: CinematicAovConfig,
    execution: &RenderExecutionConfig,
) -> Result<FixedSampleCinematicAovExecutionOutput, CinematicAovExecutionError> {
    let pool = build_render_pool(execution, cx.mode(), settings.seed);
    render_cinematic_with_independent_pilot_aovs_execution_impl(
        scene, camera, cut_side, cx, settings, plan, shutter, config, execution, &pool,
    )
}

/// Render a fresh adaptive cinematic-camera film with exactly aligned AOVs
/// under an explicit deterministic tile policy.
///
/// This is the parallel counterpart of
/// [`render_cinematic_adaptive_with_aovs`].  It retains every pixel's exact
/// accepted `0..terminal_count` prefix, then publishes raw beauty and AOVs
/// only after all tiles have drained and the final cancellation checkpoint has
/// succeeded.
#[allow(clippy::too_many_arguments)]
pub fn render_cinematic_adaptive_with_aovs_execution(
    scene: &Scene,
    camera: &AnimatedCamera,
    cut_side: CutSide,
    cx: &Cx<'_>,
    settings: &Settings,
    policy: AdaptiveSamplingConfig,
    shutter: ShutterInterval,
    config: CinematicAovConfig,
    execution: &RenderExecutionConfig,
) -> Result<AdaptiveCinematicAovExecutionOutput, CinematicAovExecutionError> {
    let pool = build_render_pool(execution, cx.mode(), settings.seed);
    render_cinematic_adaptive_with_aovs_execution_impl(
        scene, camera, cut_side, cx, settings, policy, shutter, config, execution, &pool,
    )
}

/// Render a fresh static adaptive film with explicit deterministic tile
/// execution. The existing uniform APIs remain the final-quality fallback and
/// bitwise oracle.
pub fn render_adaptive_with_execution(
    scene: &Scene,
    cx: &Cx<'_>,
    settings: &Settings,
    policy: AdaptiveSamplingConfig,
    execution: &RenderExecutionConfig,
) -> Result<AdaptiveRenderOutput, RenderExecutionError> {
    let pool = build_render_pool(execution, cx.mode(), settings.seed);
    render_adaptive_parallel_impl(
        scene,
        cx,
        settings,
        policy,
        None,
        CameraPath::Legacy,
        execution,
        &pool,
    )
}

/// Render a fresh motion-blurred adaptive film with explicit tile execution.
#[allow(clippy::too_many_arguments)]
pub fn render_motion_adaptive_with_execution(
    scene: &Scene,
    cx: &Cx<'_>,
    settings: &Settings,
    policy: AdaptiveSamplingConfig,
    shutter: ShutterInterval,
    execution: &RenderExecutionConfig,
) -> Result<AdaptiveRenderOutput, RenderExecutionError> {
    let pool = build_render_pool(execution, cx.mode(), settings.seed);
    render_adaptive_parallel_impl(
        scene,
        cx,
        settings,
        policy,
        Some(shutter),
        CameraPath::Legacy,
        execution,
        &pool,
    )
}

/// Render a fresh cinematic-camera adaptive film with explicit tile
/// execution.
#[allow(clippy::too_many_arguments)]
pub fn render_cinematic_adaptive_with_execution(
    scene: &Scene,
    camera: &AnimatedCamera,
    cut_side: CutSide,
    cx: &Cx<'_>,
    settings: &Settings,
    policy: AdaptiveSamplingConfig,
    shutter: ShutterInterval,
    execution: &RenderExecutionConfig,
) -> Result<AdaptiveRenderOutput, RenderExecutionError> {
    let pool = build_render_pool(execution, cx.mode(), settings.seed);
    let exposure = camera
        .admit_shutter(cx, shutter, cut_side)
        .map_err(TracerError::from)?;
    render_adaptive_parallel_impl(
        scene,
        cx,
        settings,
        policy,
        Some(shutter),
        CameraPath::Cinematic { camera, exposure },
        execution,
        &pool,
    )
}

fn render_fresh_with_execution_impl<R: RenderPoolRunner>(
    scene: &Scene,
    cx: &Cx<'_>,
    settings: &Settings,
    shutter: Option<ShutterInterval>,
    camera_path: CameraPath<'_>,
    execution: &RenderExecutionConfig,
    runner: &R,
) -> Result<RenderExecutionOutput, RenderExecutionError> {
    let result = render_range_parallel_impl(
        scene,
        cx,
        settings,
        None,
        None,
        0,
        settings.spp,
        shutter,
        camera_path,
        execution,
        runner,
    )?;
    let publication_started = Instant::now();
    let film = Film {
        width: settings.width,
        height: settings.height,
        xyz: result.xyz.ok_or(RenderExecutionError::Internal(
            "fresh render omitted staging film",
        ))?,
        spp_done: settings.spp,
        time_mode: if settings.spp == 0 {
            FilmTimeMode::Uninitialized
        } else {
            result.requested_mode
        },
    };
    let mut report = result.report;
    report.publication_ns = elapsed_ns(publication_started);
    Ok(RenderExecutionOutput { film, report })
}

#[allow(clippy::too_many_arguments)]
fn render_cinematic_with_independent_pilot_execution_impl<R: RenderPoolRunner>(
    scene: &Scene,
    camera: &AnimatedCamera,
    cut_side: CutSide,
    cx: &Cx<'_>,
    settings: &Settings,
    plan: IndependentPilotSamplePlan,
    shutter: ShutterInterval,
    execution: &RenderExecutionConfig,
    runner: &R,
) -> Result<FixedSampleRenderOutput, RenderExecutionError> {
    plan.validate_settings(settings)?;
    let exposure = camera
        .admit_shutter(cx, shutter, cut_side)
        .map_err(TracerError::from)?;
    let result = render_range_parallel_impl(
        scene,
        cx,
        settings,
        None,
        Some(&plan),
        0,
        settings.spp,
        Some(shutter),
        CameraPath::Cinematic { camera, exposure },
        execution,
        runner,
    )?;
    let publication_started = Instant::now();
    let film = FixedSampleFilm {
        width: settings.width,
        height: settings.height,
        xyz: result.xyz.ok_or(RenderExecutionError::Internal(
            "fixed-plan render omitted staging film",
        ))?,
        plan,
        sampler: settings.sampler,
        time_mode: result.requested_mode,
    };
    let mut report = result.report;
    report.publication_ns = elapsed_ns(publication_started);
    Ok(FixedSampleRenderOutput { film, report })
}

/// Render the full image (fresh film, samples `[0, spp)`).
pub fn render(scene: &Scene, cx: &Cx<'_>, s: &Settings) -> Result<Film, TracerError> {
    cx.checkpoint()?;
    let mut film = Film::try_new(s.width, s.height)?;
    render_range(scene, cx, s, &mut film, 0, s.spp)?;
    Ok(film)
}

/// Render a fresh film with deterministic motion blur over `shutter`.
pub fn render_motion(
    scene: &Scene,
    cx: &Cx<'_>,
    s: &Settings,
    shutter: ShutterInterval,
) -> Result<Film, TracerError> {
    cx.checkpoint()?;
    let mut film = Film::try_new(s.width, s.height)?;
    render_motion_range(scene, cx, s, &mut film, 0, s.spp, shutter)?;
    Ok(film)
}

/// Render a fresh film with a validated physical/keyframed camera.
pub fn render_cinematic(
    scene: &Scene,
    camera: &AnimatedCamera,
    cut_side: CutSide,
    cx: &Cx<'_>,
    s: &Settings,
    shutter: ShutterInterval,
) -> Result<Film, TracerError> {
    cx.checkpoint()?;
    let mut film = Film::try_new(s.width, s.height)?;
    render_cinematic_range(scene, camera, cut_side, cx, s, &mut film, 0, s.spp, shutter)?;
    Ok(film)
}

/// Render a fresh cinematic beauty film with an exactly aligned opt-in AOV
/// profile. Legacy [`render_cinematic`] and [`film_to_exr`] behavior is not
/// changed by this entry point.
#[allow(clippy::too_many_arguments)]
pub fn render_cinematic_with_aovs(
    scene: &Scene,
    camera: &AnimatedCamera,
    cut_side: CutSide,
    cx: &Cx<'_>,
    settings: &Settings,
    shutter: ShutterInterval,
    config: crate::aov::CinematicAovConfig,
) -> Result<CinematicAovFilm, CinematicAovError> {
    cx.checkpoint().map_err(TracerError::from)?;
    let mut film = CinematicAovFilm::try_new(settings.width, settings.height, config)?;
    render_cinematic_range_with_aovs(
        scene,
        camera,
        cut_side,
        cx,
        settings,
        &mut film,
        0,
        settings.spp,
        shutter,
    )?;
    Ok(film)
}

/// Render a fresh deterministic adaptive cinematic film with exactly aligned
/// denoising and diagnostic AOVs.
///
/// Adaptive decisions use only the existing raw XYZ Welford estimator. AOVs
/// observe, but never alter, the accepted `0..terminal_count` sample prefix for
/// each pixel. The complete result remains private until every pixel and a
/// final cancellation checkpoint succeed.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn render_cinematic_adaptive_with_aovs(
    scene: &Scene,
    camera: &AnimatedCamera,
    cut_side: CutSide,
    cx: &Cx<'_>,
    settings: &Settings,
    policy: AdaptiveSamplingConfig,
    shutter: ShutterInterval,
    config: crate::aov::CinematicAovConfig,
) -> Result<AdaptiveCinematicAovFilm, CinematicAovError> {
    cx.checkpoint().map_err(TracerError::from)?;
    policy.validate_maximum(settings.spp)?;
    validate_reference_times(config, shutter)?;
    let exposure = camera
        .admit_shutter(cx, shutter, cut_side)
        .map_err(TracerError::from)?;
    let camera_path = CameraPath::Cinematic { camera, exposure };
    let (lighting, requested_mode) = preflight_render(
        scene,
        cx,
        settings,
        None,
        0,
        settings.spp,
        Some(shutter),
        camera_path,
    )?;
    let capture_ids = config.captures_ids();
    let palette = CinematicAovPalette::try_from_scene(scene, config.limits(), capture_ids, cx)?;
    let albedo_cache = AovAlbedoCache::try_new(scene.primitives.len(), config.captures_primary())?;
    let continuity_fingerprint = cinematic_input_continuity_fingerprint(scene, camera, cx)?;
    let pixel_count = checked_pixel_len(settings.width, settings.height)?;
    // This constructor performs the complete AOV pixel and retained-memory
    // admission before the larger adaptive beauty allocation below. A request
    // outside its declared resource envelope therefore fails without first
    // consuming the very memory it refused.
    let mut aov =
        AdaptiveAovAccumulator::try_new(settings.width, settings.height, settings.spp, config)?;
    let state_bytes =
        adaptive_state_bytes(pixel_count).map_err(|_| CinematicAovError::AllocationRefused)?;
    let mut beauty_state = AdaptiveRenderState::try_new(pixel_count, state_bytes)
        .map_err(|_| CinematicAovError::AllocationRefused)?;
    let key = [
        (settings.seed & 0xffff_ffff) as u32,
        (settings.seed >> 32) as u32,
    ];
    let sobol = pixel_sobol(settings.sampler, settings.seed);
    let path_sobol = path_sobol(settings.sampler);
    let kn = 1.0 / y_integral();
    let capture_primary = config.captures_primary();

    for py in 0..settings.height {
        cx.checkpoint().map_err(TracerError::from)?;
        for px in 0..settings.width {
            let pixel = py
                .checked_mul(settings.width)
                .and_then(|row| row.checked_add(px))
                .ok_or(TracerError::InvalidInput)?;
            let mut accumulator = AdaptivePixelAccumulator::EMPTY;
            for sample in 0..settings.spp {
                cx.checkpoint().map_err(TracerError::from)?;
                let traced = trace_pixel_sample_with_primary(
                    scene,
                    &lighting,
                    cx,
                    settings,
                    kn,
                    sobol.as_ref(),
                    path_sobol.as_ref(),
                    key,
                    pixel,
                    sample,
                    Some(shutter),
                    camera_path,
                    capture_primary,
                )?;
                accumulator.push(traced.xyz)?;
                if capture_primary {
                    let split = traced
                        .contribution_split
                        .ok_or(CinematicAovError::SampleAlignmentMismatch)?;
                    let absolute_time_s =
                        traced.absolute_time_s.ok_or(TracerError::MissingRayTime)?;
                    let primary = prepare_aligned_aov_primary(
                        scene,
                        camera,
                        exposure,
                        cut_side,
                        cx,
                        settings,
                        config.provenance(),
                        &palette,
                        &albedo_cache,
                        capture_ids,
                        absolute_time_s,
                        traced.primary.as_ref(),
                        traced.spectral_motion,
                    )?;
                    aov.push(
                        pixel as usize,
                        AlignedAovSample {
                            beauty_xyz: traced.xyz,
                            direct_xyz: split.direct_xyz,
                            indirect_xyz: split.indirect_xyz,
                            emission_xyz: split.emission_xyz,
                            pixel_jitter: traced.pixel_jitter,
                            absolute_sample: sample,
                            primary,
                        },
                    )?;
                }
                if let Some(decision) = accumulator.decision(policy, settings.spp) {
                    accumulator.decision = Some(decision);
                    break;
                }
            }
            let Some(decision) = accumulator.decision else {
                return Err(CinematicAovError::SampleAlignmentMismatch);
            };
            let index = pixel as usize;
            beauty_state.xyz[index] = accumulator.sum_xyz;
            beauty_state.mean_xyz[index] = accumulator.mean_xyz;
            beauty_state.m2_xyz[index] = accumulator.m2_xyz;
            beauty_state.sample_counts[index] = accumulator.samples;
            beauty_state.decisions[index] = decision;
        }
    }
    cx.checkpoint().map_err(TracerError::from)?;
    let beauty = beauty_state.into_film(settings, policy, requested_mode);
    aov.publish(
        beauty,
        adaptive_render_binding(
            *settings,
            shutter,
            exposure.shot_id(),
            cut_side,
            palette,
            continuity_fingerprint,
            policy,
        ),
    )
}

/// Transactionally append one absolute sample range to aligned cinematic
/// beauty and AOV state.
///
/// The accepted primary, material, depth, normals, contribution split, and
/// shutter time all come from the same path traversal. Any cancellation,
/// geometry refusal, AOV refusal, or allocation failure leaves `film`
/// unchanged.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn render_cinematic_range_with_aovs(
    scene: &Scene,
    camera: &AnimatedCamera,
    cut_side: CutSide,
    cx: &Cx<'_>,
    settings: &Settings,
    film: &mut CinematicAovFilm,
    from: u32,
    to: u32,
    shutter: ShutterInterval,
) -> Result<(), CinematicAovError> {
    cx.checkpoint().map_err(TracerError::from)?;
    // A committed AOV prefix is resumable only inside the sample ceiling
    // carried by `Settings`. Refuse before scene/camera admission so a
    // successful public render cannot later become uncheckpointable.
    if to > settings.spp {
        return Err(TracerError::InvalidInput.into());
    }
    if film.config().captures_ids() && to > MAX_EXACT_F32_INTEGER {
        return Err(CinematicAovError::InexactSampleCount { samples: to });
    }
    let exposure = camera
        .admit_shutter(cx, shutter, cut_side)
        .map_err(TracerError::from)?;
    let camera_path = CameraPath::Cinematic { camera, exposure };
    let (lighting, requested_mode) = preflight_render(
        scene,
        cx,
        settings,
        Some(film.beauty()),
        from,
        to,
        Some(shutter),
        camera_path,
    )?;
    let capture_ids = film.config().captures_ids();
    let palette =
        CinematicAovPalette::try_from_scene(scene, film.config().limits(), capture_ids, cx)?;
    let continuity_fingerprint = cinematic_input_continuity_fingerprint(scene, camera, cx)?;
    validate_binding(
        film,
        *settings,
        shutter,
        exposure.shot_id(),
        cut_side,
        &palette,
        continuity_fingerprint,
    )?;
    if to == from {
        return Ok(());
    }

    let albedo_cache =
        AovAlbedoCache::try_new(scene.primitives.len(), film.config().captures_primary())?;
    let mut staged = film.try_clone_for_stage(cx)?;
    let key = [
        (settings.seed & 0xffff_ffff) as u32,
        (settings.seed >> 32) as u32,
    ];
    let sobol = pixel_sobol(settings.sampler, settings.seed);
    let path_sobol = path_sobol(settings.sampler);
    let kn = 1.0 / y_integral();
    let capture_primary = film.config().captures_primary();
    for py in 0..settings.height {
        cx.checkpoint().map_err(TracerError::from)?;
        for px in 0..settings.width {
            let pixel = py * settings.width + px;
            for sample in from..to {
                cx.checkpoint().map_err(TracerError::from)?;
                let traced = trace_pixel_sample_with_primary(
                    scene,
                    &lighting,
                    cx,
                    settings,
                    kn,
                    sobol.as_ref(),
                    path_sobol.as_ref(),
                    key,
                    pixel,
                    sample,
                    Some(shutter),
                    camera_path,
                    capture_primary,
                )?;
                let beauty = &mut staged.beauty_mut().xyz[pixel as usize];
                beauty[0] += traced.xyz[0];
                beauty[1] += traced.xyz[1];
                beauty[2] += traced.xyz[2];

                if capture_primary {
                    let split = traced
                        .contribution_split
                        .ok_or(CinematicAovError::SampleAlignmentMismatch)?;
                    let absolute_time_s =
                        traced.absolute_time_s.ok_or(TracerError::MissingRayTime)?;
                    let primary = prepare_aligned_aov_primary(
                        scene,
                        camera,
                        exposure,
                        cut_side,
                        cx,
                        settings,
                        film.config().provenance(),
                        &palette,
                        &albedo_cache,
                        capture_ids,
                        absolute_time_s,
                        traced.primary.as_ref(),
                        traced.spectral_motion,
                    )?;
                    staged.push(
                        pixel as usize,
                        AlignedAovSample {
                            beauty_xyz: traced.xyz,
                            direct_xyz: split.direct_xyz,
                            indirect_xyz: split.indirect_xyz,
                            emission_xyz: split.emission_xyz,
                            pixel_jitter: traced.pixel_jitter,
                            absolute_sample: sample,
                            primary,
                        },
                    )?;
                }
            }
        }
    }
    cx.checkpoint().map_err(TracerError::from)?;
    staged.beauty_mut().spp_done = to;
    if staged.beauty().time_mode == FilmTimeMode::Uninitialized {
        staged.beauty_mut().time_mode = requested_mode;
    }
    if staged.binding().is_none() {
        staged.bind(render_binding(
            *settings,
            shutter,
            exposure.shot_id(),
            cut_side,
            palette,
            continuity_fingerprint,
        ));
    }
    *film = staged;
    Ok(())
}

type CachedAovAlbedo = Result<Option<[f64; 3]>, ()>;

/// Per-render lazy cache for the scene-linear albedo guide.
///
/// `LiftedSpectrum::rgb` performs the deterministic 80-bin spectral round
/// trip.  The material is immutable for a render, so repeating that work for
/// every primary sample only burns cycles; caching its exact `f64` result does
/// not change estimator or guide bits.  Lazy initialization preserves the
/// previous fail-closed behavior for invalid materials that are never hit.
struct AovAlbedoCache {
    by_primitive: Vec<OnceLock<CachedAovAlbedo>>,
}

impl AovAlbedoCache {
    fn try_new(primitive_count: usize, enabled: bool) -> Result<Self, CinematicAovError> {
        let count = if enabled { primitive_count } else { 0 };
        let mut by_primitive = Vec::new();
        by_primitive
            .try_reserve_exact(count)
            .map_err(|_| CinematicAovError::AllocationRefused)?;
        by_primitive.resize_with(count, OnceLock::new);
        Ok(Self { by_primitive })
    }

    fn get(
        &self,
        primitive_index: usize,
        material: Material,
    ) -> Result<Option<[f64; 3]>, CinematicAovError> {
        let slot = self
            .by_primitive
            .get(primitive_index)
            .ok_or(CinematicAovError::InvalidPrimary)?;
        match *slot.get_or_init(|| match material {
            Material::GrayDiffuseThermal { surface } => Ok(Some([surface.reflectance(); 3])),
            Material::SpectralDiffuse { reflectance }
            | Material::RoughDiffuse { reflectance, .. } => {
                // Display/AOV projection only; physical paths retain rho(lambda).
                let xyz = crate::spectral::xyz_of_spectrum(|lambda| {
                    reflectance.at(lambda).unwrap_or(f64::NAN)
                });
                let rgb = xyz_to_linear_srgb(xyz_e_to_d65(xyz));
                if rgb.iter().any(|value| !value.is_finite()) {
                    Err(())
                } else {
                    Ok(Some(rgb.map(|value| value.clamp(0.0, 1.0))))
                }
            }
            Material::SpectralDiffuseThermal { surface } => {
                // This cached display/AOV projection is separate from the
                // physical spectrum used by every path wavelength.
                let xyz = crate::spectral::xyz_of_spectrum(|lambda| {
                    surface.reflectance(lambda).unwrap_or(f64::NAN)
                });
                let rgb = xyz_to_linear_srgb(xyz_e_to_d65(xyz));
                if rgb.iter().any(|value| !value.is_finite()) {
                    Err(())
                } else {
                    Ok(Some(rgb.map(|value| value.clamp(0.0, 1.0))))
                }
            }
            Material::RoughDiffuseThermal { surface } => {
                // Display projection of declared facet albedo only.
                let xyz = crate::spectral::xyz_of_spectrum(|lambda| {
                    surface.facet_albedo().at(lambda).unwrap_or(f64::NAN)
                });
                let rgb = xyz_to_linear_srgb(xyz_e_to_d65(xyz));
                if rgb.iter().any(|value| !value.is_finite()) {
                    Err(())
                } else {
                    Ok(Some(rgb.map(|value| value.clamp(0.0, 1.0))))
                }
            }
            Material::Lambertian { reflectance } | Material::Ggx { reflectance, .. } => {
                let rgb = reflectance.rgb();
                if rgb.iter().any(|value| !value.is_finite()) {
                    Err(())
                } else {
                    Ok(Some([
                        rgb[0].clamp(0.0, 1.0),
                        rgb[1].clamp(0.0, 1.0),
                        rgb[2].clamp(0.0, 1.0),
                    ]))
                }
            }
            Material::CoatedDiffuse { .. }
            | Material::Conductor { .. }
            | Material::BrushedConductor { .. }
            | Material::Dielectric { .. } => Ok(None),
        }) {
            Ok(albedo) => Ok(albedo),
            Err(()) => Err(CinematicAovError::InvalidPrimary),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_aligned_aov_primary(
    scene: &Scene,
    camera: &AnimatedCamera,
    exposure: CameraExposure<'_>,
    cut_side: CutSide,
    cx: &Cx<'_>,
    settings: &Settings,
    provenance: crate::aov::CinematicAovProvenance,
    palette: &CinematicAovPalette,
    albedo_cache: &AovAlbedoCache,
    capture_ids: bool,
    absolute_time_s: f64,
    primary: Option<&PrimaryTraceHit>,
    spectral_motion: Option<SpectralMotionWitness>,
) -> Result<Option<AlignedAovPrimary>, CinematicAovError> {
    let Some(primary) = primary else {
        return Ok(None);
    };
    let primitive = scene
        .primitives
        .get(primary.primitive_index)
        .ok_or(CinematicAovError::InvalidPrimary)?;
    let physical = camera
        .evaluate_exposure(cx, exposure, absolute_time_s)
        .map_err(TracerError::from)?;
    let depth_m = if has_spectral_camera_geometry(&physical) {
        if spectral_motion.is_none() {
            return Err(CinematicAovError::SampleAlignmentMismatch);
        }
        // Wavelength-specific lens geometry has no single optical-centre
        // image, but axial scene depth remains defined in the authored frame.
        let depth = physical.forward().dot(primary.hit.point.delta_from(physical.eye()));
        if !depth.is_finite() || depth <= 0.0 {
            return Err(CinematicAovError::InvalidPrimary);
        }
        depth
    } else {
        match physical
            .project_from_optical_center(primary.hit.point, settings.camera_aspect())
            .map_err(TracerError::from)?
        {
            OpticalCenterProjection::InFront { depth_m, .. } => depth_m,
            OpticalCenterProjection::BehindCamera { .. } => {
                return Err(CinematicAovError::InvalidPrimary);
            }
        }
    };
    let geometric_normal_world = aov_unit_normal(primary.hit.normal)?;
    let shading_normal_world = aov_unit_normal(Some(primary.beauty_shading_normal_world))?;
    let albedo_linear_rgb = albedo_cache.get(primary.primitive_index, primitive.material)?;
    let material_palette_index = if capture_ids {
        palette.material_index(primary.material_identity)?
    } else {
        0
    };
    let object_palette_index = if capture_ids {
        primary
            .surface
            .map(|surface| palette.object_index(surface.identity().object_id()))
            .transpose()?
            .unwrap_or(0)
    } else {
        0
    };
    let previous_motion_pixels = primary
        .surface
        .map(|surface| {
            aligned_previous_motion(
                cx,
                camera,
                exposure,
                cut_side,
                &primitive.shape,
                surface,
                provenance,
                settings,
                absolute_time_s,
                physical.clone(),
                spectral_motion,
            )
        })
        .transpose()?
        .flatten();
    Ok(Some(AlignedAovPrimary {
        primitive_index: primary.primitive_index,
        object_palette_index,
        material_palette_index,
        albedo_linear_rgb,
        geometric_normal_world,
        shading_normal_world,
        // The v1 beauty integrator shades with its face-forwarded geometric
        // frame, not the backend-authored shading normal. Keep the authored
        // validity bit clear until a transport-correct shading-normal design
        // is implemented.
        has_authored_shading_normal: false,
        depth_m,
        previous_motion_pixels,
    }))
}

#[allow(clippy::too_many_arguments)]
fn aligned_previous_motion(
    cx: &Cx<'_>,
    camera: &AnimatedCamera,
    exposure: CameraExposure<'_>,
    cut_side: CutSide,
    shape: &Shape,
    surface: PrimarySurfaceSample,
    provenance: crate::aov::CinematicAovProvenance,
    settings: &Settings,
    absolute_time_s: f64,
    current_camera: PhysicalCamera,
    spectral_motion: Option<SpectralMotionWitness>,
) -> Result<Option<[f64; 2]>, CinematicAovError> {
    let sequential = current_camera.sequential_lens().is_some();
    let spectral_geometry = has_spectral_camera_geometry(&current_camera);
    if spectral_geometry && spectral_motion.is_none() {
        return Err(CinematicAovError::SampleAlignmentMismatch);
    }
    let previous_sample_time_s =
        shutter_aligned_previous_reference_time(provenance, absolute_time_s);
    let Some(previous) =
        motion_frame_for_shape(cx, camera, cut_side, shape, previous_sample_time_s, None)?
    else {
        return Err(CinematicAovError::InvalidPrimary);
    };
    let Some(current) = motion_frame_for_shape(
        cx,
        camera,
        cut_side,
        shape,
        absolute_time_s,
        Some((exposure.shot_id(), current_camera)),
    )?
    else {
        return Err(CinematicAovError::InvalidPrimary);
    };
    // The aligned AOV exports only previous motion. Supplying the current
    // frame as the unused next endpoint avoids evaluating beyond a terminal
    // trajectory cut while preserving the low-level three-frame API.
    let raster =
        RasterSize::try_new(settings.width, settings.height).map_err(TracerError::MotionVector)?;
    let motion = if sequential {
        let witness = spectral_motion.ok_or(CinematicAovError::SampleAlignmentMismatch)?;
        compute_sequential_motion_vectors(
            cx,
            surface,
            &previous,
            &current,
            &current,
            raster,
            witness.wavelength_nm,
            witness.lens_sample,
            SequentialProjectionOptions {
                initial_tangent_xy: witness.initial_tangent_xy,
                ..SequentialProjectionOptions::default()
            },
        )
    } else if spectral_geometry {
        let witness = spectral_motion.ok_or(CinematicAovError::SampleAlignmentMismatch)?;
        compute_geometric_dispersive_motion_vectors(
            cx, surface, &previous, &current, &current, raster,
            witness.wavelength_nm, witness.lens_sample, 1e-8,
        )
    } else {
        compute_motion_vectors(surface, &previous, &current, &current, raster)
    };
    let motion = match motion {
        Ok(motion) => motion,
        Err(error @ MotionVectorError::SequentialProjection(
            SequentialProjectionError::InvalidOptions,
        )) => return Err(TracerError::from(error).into()),
        // Clipping, an unresolved local inverse or its bounded work limit
        // clears only motion validity. It never invents a zero displacement.
        Err(MotionVectorError::SequentialProjection(_)) => return Ok(None),
        Err(MotionVectorError::Camera(CameraError::DispersiveLensOutsideModel))
            if spectral_geometry => return Ok(None),
        // Preserve the cancellation category used by transactional AOV tiles.
        Err(error) => return Err(TracerError::from(error).into()),
    };
    match motion {
        MotionVectorComputation::Available(sample) => match sample.previous {
            MotionEndpoint::Projected {
                displacement_pixels,
                ..
            } => Ok(Some(displacement_pixels)),
            MotionEndpoint::CameraCut { .. } | MotionEndpoint::BehindCamera { .. } => Ok(None),
        },
        MotionVectorComputation::Unavailable { .. } => Ok(None),
    }
}

/// Map one accepted shutter sample to the same shutter phase in the preceding
/// presentation interval. The provenance times are presentation timestamps,
/// not necessarily the mechanics times sampled by a front- or back-loaded
/// exposure. Using the timestamps themselves would therefore over- or
/// under-shoot the immediately preceding shutter-integrated image.
fn shutter_aligned_previous_reference_time(
    provenance: crate::aov::CinematicAovProvenance,
    absolute_time_s: f64,
) -> f64 {
    let previous_cadence_s = provenance.frame_time_s() - provenance.previous_frame_time_s();
    absolute_time_s - previous_cadence_s
}

fn motion_frame_for_shape(
    cx: &Cx<'_>,
    camera: &AnimatedCamera,
    cut_side: CutSide,
    shape: &Shape,
    absolute_time_s: f64,
    current_camera: Option<(u64, PhysicalCamera)>,
) -> Result<Option<MotionFrame>, CinematicAovError> {
    let (shot_id, physical) = match current_camera {
        Some(current) => current,
        None => {
            let evaluated = camera
                .evaluate_with_shot(cx, absolute_time_s, cut_side)
                .map_err(TracerError::from)?;
            (evaluated.shot_id(), evaluated.into_camera())
        }
    };
    let frame = match shape {
        Shape::Instance(instance) => {
            MotionFrame::from_instance(absolute_time_s, shot_id, physical, instance)
                .map_err(TracerError::MotionVector)?
        }
        Shape::AnimatedInstance(instance) => {
            let evaluated = instance
                .instance_at(cx, absolute_time_s)
                .map_err(TracerError::from)?;
            MotionFrame::from_instance(absolute_time_s, shot_id, physical, &evaluated)
                .map_err(TracerError::MotionVector)?
        }
        Shape::Mesh(_) | Shape::Chart(_) => return Ok(None),
    };
    Ok(Some(frame))
}

fn aov_unit_normal(normal: Option<Vec3>) -> Result<[f64; 3], CinematicAovError> {
    let normal = normal.ok_or(CinematicAovError::InvalidPrimary)?;
    let scale = normal.x.abs().max(normal.y.abs()).max(normal.z.abs());
    if scale == 0.0 || !scale.is_finite() {
        return Err(CinematicAovError::InvalidPrimary);
    }
    let scaled = [normal.x / scale, normal.y / scale, normal.z / scale];
    let norm =
        scale * (scaled[0] * scaled[0] + scaled[1] * scaled[1] + scaled[2] * scaled[2]).sqrt();
    if norm == 0.0 || !norm.is_finite() {
        return Err(CinematicAovError::InvalidPrimary);
    }
    Ok([normal.x / norm, normal.y / norm, normal.z / norm])
}

const CINEMATIC_AOV_CONTINUITY_DOMAIN: &str =
    "org.frankensim.render.cinematic-aov-continuity-guard.v1";

/// Build a process-local progressive-continuity guard from every borrowed
/// scene and camera value that can affect cinematic path samples. The result is
/// deliberately not an authority-bearing content identity: direct chart
/// backends have no general content-addressing contract, so their allocation
/// address is included only to detect replacement during this process.
fn cinematic_input_continuity_fingerprint(
    scene: &Scene,
    camera: &AnimatedCamera,
    cx: &Cx<'_>,
) -> Result<ContentHash, CinematicAovError> {
    let mut hasher = DomainHasher::new(CINEMATIC_AOV_CONTINUITY_DOMAIN);
    update_scene_continuity(&mut hasher, scene, cx)?;
    update_camera_continuity(&mut hasher, camera, cx)?;
    cx.checkpoint().map_err(TracerError::from)?;
    Ok(hasher.finalize())
}

/// Numeric scene continuity guard. Chart allocations are process-local guards,
/// not portable content identities, because the chart trait cannot expose all
/// backend state. Meshes, materials, sources and trajectories are hashed by value.
fn scene_continuity_fingerprint(scene: &Scene, cx: &Cx<'_>) -> Result<ContentHash, TracerError> {
    let mut hasher = DomainHasher::new("org.frankensim.render.scene-exposure-state.v1");
    update_scene_continuity(&mut hasher, scene, cx)?;
    cx.checkpoint()?;
    Ok(hasher.finalize())
}

fn update_scene_continuity(
    hasher: &mut DomainHasher,
    scene: &Scene,
    cx: &Cx<'_>,
) -> Result<(), TracerError> {
    hasher.update(&(scene.primitives.len() as u64).to_le_bytes());
    for (primitive_index, primitive) in scene.primitives.iter().enumerate() {
        if primitive_index.is_multiple_of(1_024) {
            cx.checkpoint().map_err(TracerError::from)?;
        }
        update_shape_continuity(hasher, &primitive.shape, cx)?;
        hasher.update(primitive.material.content_identity().as_bytes());
        match primitive.emission {
            None => hasher.update(&[0]),
            Some((spectrum, scale)) => {
                hasher.update(&[1]);
                update_continuity_f64s(hasher, spectrum.c);
                update_continuity_f64(hasher, scale);
            }
        }
    }
    hasher.update(&(scene.lights.len() as u64).to_le_bytes());
    for light in &scene.lights {
        hasher.update(light.identity().as_bytes());
        hasher.update(&(light.prim as u64).to_le_bytes());
    }
    match &scene.environment {
        None => hasher.update(&[0]),
        Some(environment) => {
            hasher.update(&[1]);
            hasher.update(environment.semantic_hash().as_bytes());
        }
    }
    update_continuity_point(hasher, scene.camera.eye);
    update_continuity_vec(hasher, scene.camera.forward);
    update_continuity_vec(hasher, scene.camera.up);
    update_continuity_f64(hasher, scene.camera.half_tan);
    Ok(())
}

fn camera_continuity_fingerprint(
    cx: &Cx<'_>,
    camera: &AnimatedCamera,
) -> Result<ContentHash, TracerError> {
    // Preserve the original medium-exposure camera identity for existing films.
    let mut hasher = DomainHasher::new("org.frankensim.render.medium-exposure-camera.v1");
    update_camera_continuity(&mut hasher, camera, cx)?;
    cx.checkpoint()?;
    Ok(hasher.finalize())
}

fn update_camera_continuity(
    hasher: &mut DomainHasher,
    camera: &AnimatedCamera,
    cx: &Cx<'_>,
) -> Result<(), TracerError> {
    hasher.update(&(camera.shots().len() as u64).to_le_bytes());
    for shot in camera.shots() {
        cx.checkpoint()?;
        hasher.update(&shot.shot_id().to_le_bytes());
        update_continuity_f64(hasher, shot.start_s());
        update_continuity_f64(hasher, shot.end_s());
        hasher.update(&(shot.keyframes().len() as u64).to_le_bytes());
        for keyframe in shot.keyframes() {
            cx.checkpoint()?;
            update_continuity_f64(hasher, keyframe.absolute_time_s());
            update_physical_camera_continuity(hasher, keyframe.camera());
            match keyframe.focus() {
                KeyframeFocus::AxialDistance => hasher.update(&[0]),
                KeyframeFocus::WorldPoint(point) => {
                    hasher.update(&[1]);
                    update_continuity_point(hasher, point);
                }
            }
        }
    }
    Ok(())
}

fn update_shape_continuity(
    hasher: &mut DomainHasher,
    shape: &Shape,
    cx: &Cx<'_>,
) -> Result<(), TracerError> {
    match shape {
        Shape::Mesh(mesh) => {
            hasher.update(&[0]);
            update_mesh_continuity(hasher, mesh, cx)?;
        }
        Shape::Chart(chart) => {
            hasher.update(&[1]);
            let address = std::ptr::from_ref::<dyn Chart>(&**chart).cast::<()>() as usize as u64;
            hasher.update(&address.to_le_bytes());
        }
        Shape::Instance(instance) => {
            hasher.update(&[2]);
            hasher.update(&instance.object_id().to_le_bytes());
            hasher.update(instance.geometry_identity().as_bytes());
            hasher.update(instance.transform().content_identity().as_bytes());
            update_shared_geometry_continuity(hasher, instance.geometry(), cx)?;
        }
        Shape::AnimatedInstance(instance) => {
            hasher.update(&[3]);
            hasher.update(&instance.object_id().to_le_bytes());
            hasher.update(instance.geometry_identity().as_bytes());
            update_shared_geometry_continuity(hasher, instance.geometry(), cx)?;
            hasher.update(&(instance.trajectory().keyframes().len() as u64).to_le_bytes());
            for keyframe in instance.trajectory().keyframes() {
                update_continuity_f64(&mut *hasher, keyframe.absolute_time_s());
                hasher.update(keyframe.transform().content_identity().as_bytes());
                update_continuity_f64s(hasher, keyframe.linear_velocity_m_per_s());
            }
        }
    }
    Ok(())
}

fn update_shared_geometry_continuity(
    hasher: &mut DomainHasher,
    geometry: &SharedGeometry,
    cx: &Cx<'_>,
) -> Result<(), TracerError> {
    match geometry {
        SharedGeometry::Mesh(mesh) => {
            hasher.update(&[0]);
            update_mesh_continuity(hasher, mesh, cx)
        }
        SharedGeometry::Chart(chart) => {
            hasher.update(&[1]);
            let address = std::sync::Arc::as_ptr(chart).cast::<()>() as usize as u64;
            hasher.update(&address.to_le_bytes());
            Ok(())
        }
    }
}

fn update_mesh_continuity(
    hasher: &mut DomainHasher,
    mesh: &TriMesh,
    cx: &Cx<'_>,
) -> Result<(), TracerError> {
    hasher.update(&(mesh.vertices.len() as u64).to_le_bytes());
    for (index, vertex) in mesh.vertices.iter().enumerate() {
        if index.is_multiple_of(1_024) {
            cx.checkpoint().map_err(TracerError::from)?;
        }
        update_continuity_f64s(hasher, *vertex);
    }
    hasher.update(&(mesh.triangles.len() as u64).to_le_bytes());
    for triangle in &mesh.triangles {
        for index in triangle {
            hasher.update(&index.to_le_bytes());
        }
    }
    Ok(())
}

fn update_physical_camera_continuity(hasher: &mut DomainHasher, camera: &PhysicalCamera) {
    update_continuity_point(hasher, camera.eye());
    update_continuity_vec(hasher, camera.forward());
    update_continuity_vec(hasher, camera.up());
    update_continuity_vec(hasher, camera.right());
    let projection = camera.projection();
    update_continuity_f64(hasher, projection.vertical_half_tan());
    match (
        projection.focal_length_m(),
        projection.sensor_height_m(),
        projection.vertical_fov_rad(),
    ) {
        (Some(focal), Some(sensor), None) => {
            hasher.update(&[0]);
            update_continuity_f64(hasher, focal);
            update_continuity_f64(hasher, sensor);
        }
        (None, None, Some(fov)) => {
            hasher.update(&[1]);
            update_continuity_f64(hasher, fov);
        }
        _ => hasher.update(&[2]),
    }
    update_continuity_f64(hasher, camera.focus_distance_m());
    let aperture = camera.aperture();
    let rectangular_dimensions = aperture.rectangular_dimensions_m();
    let pair_dimensions = aperture.rectangular_pair_dimensions_m();
    let array_dimensions = aperture.rectangular_array_dimensions_m();
    let aperture_tag = if aperture.is_pinhole() {
        0
    } else if aperture.is_annular() {
        3
    } else if aperture.blades().is_some() {
        2
    } else if rectangular_dimensions.is_some() {
        4
    } else if pair_dimensions.is_some() {
        5
    } else if array_dimensions.is_some() {
        6
    } else {
        1
    };
    hasher.update(&[aperture_tag]);
    update_continuity_f64(hasher, aperture.radius_m());
    hasher.update(&[aperture.blades().unwrap_or(0)]);
    update_continuity_f64(hasher, aperture.rotation_rad().unwrap_or(0.0));
    if aperture.is_annular() {
        // The obscuration changes both geometric bokeh and the coherent
        // pupil transform. Keep existing clear-pupil continuity bytes intact.
        update_continuity_f64(hasher, aperture.inner_radius_m());
    }
    if let Some(dimensions) = rectangular_dimensions {
        // Equal diagonals do not imply equal geometric or diffracted images.
        // Append dimensions only for rectangles, retaining old-shape bytes.
        update_continuity_f64s(hasher, dimensions);
    }
    if let Some(dimensions) = pair_dimensions {
        update_continuity_f64s(hasher, dimensions);
    } else if let Some((openings, dimensions)) = array_dimensions {
        hasher.update(&openings.to_le_bytes());
        update_continuity_f64s(hasher, dimensions);
    }
    let exposure = camera.exposure_metadata();
    update_continuity_f64(hasher, exposure.sensitivity_iso());
    update_continuity_f64(hasher, exposure.compensation_ev());
    if let Some(diffraction) = camera.in_focus_diffraction() {
        // Leave geometric-camera continuity bytes unchanged. An opt-in wave
        // model must never share a render binding with its geometric camera.
        hasher.update(b"focused-circular-diffraction-v1");
        update_continuity_f64(hasher, diffraction.maximum_defocus_phase_rad());
    }
    if let Some(diffraction) = camera.defocused_diffraction() {
        hasher.update(b"single-plane-defocused-diffraction-v1");
        match diffraction.object_distance_m() {
            Some(distance) => {
                hasher.update(&[1]);
                update_continuity_f64(hasher, distance);
            }
            None => hasher.update(&[0]),
        }
        update_continuity_f64(hasher, diffraction.maximum_depth_phase_error_rad());
    }
    if let Some(diffraction) = camera.layered_diffraction() {
        hasher.update(b"source-depth-layered-diffraction-v1");
        hasher.update(&(diffraction.object_distances_m().len() as u64).to_le_bytes());
        for &depth in diffraction.object_distances_m() {
            update_continuity_f64(hasher, depth);
        }
        update_continuity_f64(hasher, diffraction.maximum_depth_phase_error_rad());
    }
    if let Some(lens) = camera.dispersive_lens() {
        // Keep every pre-existing camera identity byte unchanged when absent.
        // Both material dispersion and reference focus calibration determine
        // the PSF; a matching reference focal length alone is insufficient.
        hasher.update(b"native-material-dispersive-thin-lens-v1");
        update_continuity_f64(hasher, lens.reference_wavelength_nm());
        hasher.update(&(lens.elements().len() as u64).to_le_bytes());
        for element in lens.elements() {
            update_continuity_f64s(hasher, element.curvatures_per_m());
            update_continuity_ior(hasher, element.ior());
        }
        if let Some(exterior) = lens.exterior_ior() {
            // Changing only the surrounding medium changes both lens power
            // and diffraction. Keep legacy index-one bytes unchanged, while
            // retaining the complete explicit exterior law and source state.
            hasher.update(b"native-thin-lens-exterior.v1");
            update_continuity_ior(hasher, exterior);
        }
    }
    if let Some(lens) = camera.sequential_lens() {
        hasher.update(b"native-sequential-spectral-lens.v2");
        update_continuity_f64(hasher, lens.reference_wavelength_nm());
        if let Some(probability) = lens.ghost_direct_probability() {
            hasher.update(b"native-sequential-two-reflection-ghosts.v1");
            update_continuity_f64(hasher, probability);
        }
        if let Some(glass) = lens.sensor_medium() {
            // Preserve the original vacuum prescription's identity while
            // retaining the full immersed sensor law, including absorption.
            hasher.update(b"native-sequential-sensor-medium.v1");
            hasher.update(Material::Dielectric {
                glass: *glass, surface: DielectricSurface::SMOOTH,
            }.content_identity().as_bytes());
        }
        hasher.update(&(lens.surfaces().len() as u64).to_le_bytes());
        for (surface_index, surface) in lens.surfaces().iter().enumerate() {
            update_continuity_f64s(hasher, [
                surface.vertex_z_m(), surface.curvature_per_m(), surface.clear_radius_m(),
            ]);
            if let Some(coating) = lens.spectral_coating(surface_index) {
                hasher.update(b"native-sequential-spectral-coating.v1");
                hasher.update(coating.content_identity().as_bytes());
            } else if let Some(coating) = surface.coating() {
                hasher.update(b"native-sequential-coating.v1");
                hasher.update(coating.content_identity().as_bytes());
            }
            let coefficients = surface.even_aspheric_coefficients();
            if surface.conic_constant() != 0.0 || coefficients.iter().any(|&v| v != 0.0) {
                // A change in off-axis sag changes refraction even when the
                // paraxial focal length and all materials remain identical.
                // Keep the original spherical prescription's bytes intact.
                hasher.update(b"native-sequential-even-asphere.v1");
                update_continuity_f64(hasher, surface.conic_constant());
                for &coefficient in coefficients.iter() {
                    update_continuity_f64(hasher, coefficient);
                }
            }
            if let Some(glass) = surface.medium_after() {
                hasher.update(&[1]);
                hasher.update(Material::Dielectric {
                    glass: *glass, surface: DielectricSurface::SMOOTH,
                }.content_identity().as_bytes());
            } else {
                hasher.update(&[0]);
            }
        }
    }
}

fn update_continuity_ior(hasher: &mut DomainHasher, ior: &DielectricIor) {
    match ior {
        DielectricIor::Cauchy(law) => {
            hasher.update(&[0]);
            update_continuity_f64s(hasher, law.coefficients());
        }
        DielectricIor::Sellmeier(law) => {
            hasher.update(&[1]);
            let (strengths, resonances_um2) = law.coefficients();
            update_continuity_f64s(hasher, strengths);
            update_continuity_f64s(hasher, resonances_um2);
            law.update_identity_band(hasher);
        }
        DielectricIor::Tabulated(law) => {
            hasher.update(&[2]);
            if law.max_knot_span_nm() != crate::dielectric::MAX_DIELECTRIC_KNOT_SPAN_NM {
                hasher.update(b"declared-knot-span.v1");
                update_continuity_f64(hasher, law.max_knot_span_nm());
            }
            for sample in law.samples() {
                update_continuity_f64(hasher, sample.wavelength_nm());
                update_continuity_f64(hasher, sample.index());
            }
        }
        #[cfg(feature = "material-state")]
        DielectricIor::Water(law) => {
            hasher.update(&[3]);
            hasher.update(law.source_identity().as_bytes());
            update_continuity_f64(hasher, law.temperature_k());
            update_continuity_f64(hasher, law.density_kg_m3());
        }
        #[cfg(feature = "material-state")]
        DielectricIor::Air(law) => {
            hasher.update(&[4]);
            hasher.update(law.content_identity().as_bytes());
        }
        #[cfg(feature = "material-state")]
        DielectricIor::AirRelativeSellmeier(law) => {
            hasher.update(&[5]);
            hasher.update(law.content_identity().as_bytes());
        }
        #[cfg(feature = "material-state")]
        DielectricIor::ThermoOptic(law) => {
            hasher.update(&[6]);
            hasher.update(law.content_identity().as_bytes());
        }
    }
}

fn update_continuity_point(hasher: &mut DomainHasher, point: Point3) {
    update_continuity_f64s(hasher, [point.x, point.y, point.z]);
}

fn update_continuity_vec(hasher: &mut DomainHasher, vector: Vec3) {
    update_continuity_f64s(hasher, [vector.x, vector.y, vector.z]);
}

fn update_continuity_f64s<const N: usize>(hasher: &mut DomainHasher, values: [f64; N]) {
    for value in values {
        update_continuity_f64(hasher, value);
    }
}

fn update_continuity_f64(hasher: &mut DomainHasher, value: f64) {
    let value = if value == 0.0 { 0.0 } else { value };
    hasher.update(&value.to_bits().to_le_bytes());
}

/// Trace one absolute logical cinematic sample and retain the exact primary
/// hit accepted by the beauty path.
///
/// `pixel` is a row-major index into `settings.width × settings.height`, and
/// `sample` is the same absolute sample identity used by progressive renders.
/// The call performs the same scene/camera/shutter admission as
/// [`render_cinematic`] but does not allocate or mutate a [`Film`].
#[allow(clippy::too_many_arguments)]
pub fn trace_cinematic_pixel_sample(
    scene: &Scene,
    camera: &AnimatedCamera,
    cut_side: CutSide,
    cx: &Cx<'_>,
    settings: &Settings,
    shutter: ShutterInterval,
    pixel: u32,
    sample: u32,
) -> Result<CinematicPixelSample, TracerError> {
    cx.checkpoint()?;
    let pixel_count = checked_pixel_len(settings.width, settings.height)?;
    if usize::try_from(pixel).map_or(true, |index| index >= pixel_count) {
        return Err(TracerError::InvalidInput);
    }
    let exposure = camera.admit_shutter(cx, shutter, cut_side)?;
    let camera_path = CameraPath::Cinematic { camera, exposure };
    let (lighting, _) =
        preflight_render(scene, cx, settings, None, 0, 1, Some(shutter), camera_path)?;
    let key = [
        (settings.seed & 0xffff_ffff) as u32,
        (settings.seed >> 32) as u32,
    ];
    let sobol = pixel_sobol(settings.sampler, settings.seed);
    let path_sobol = path_sobol(settings.sampler);
    let traced = trace_pixel_sample_with_primary(
        scene,
        &lighting,
        cx,
        settings,
        1.0 / y_integral(),
        sobol.as_ref(),
        path_sobol.as_ref(),
        key,
        pixel,
        sample,
        Some(shutter),
        camera_path,
        true,
    )?;
    let split = traced.contribution_split.ok_or(TracerError::InvalidInput)?;
    Ok(CinematicPixelSample {
        xyz: traced.xyz,
        absolute_time_s: traced.absolute_time_s.ok_or(TracerError::MissingRayTime)?,
        direct_xyz: split.direct_xyz,
        indirect_xyz: split.indirect_xyz,
        emission_xyz: split.emission_xyz,
        primary: traced.primary,
    })
}

/// The (jitter-x, jitter-y, hero-λ) dimensions for one (pixel, sample).
#[allow(clippy::too_many_arguments)]
fn trace_pixel_sample(
    scene: &Scene,
    lighting: &SceneLighting<'_>,
    cx: &Cx<'_>,
    settings: &Settings,
    kn: f64,
    sobol: Option<&Sobol>,
    path_sobol: Option<&Sobol>,
    key: [u32; 2],
    pixel: u32,
    sample: u32,
    shutter: Option<ShutterInterval>,
    camera_path: CameraPath<'_>,
) -> Result<[f64; 3], TracerError> {
    Ok(trace_pixel_sample_with_primary(
        scene,
        lighting,
        cx,
        settings,
        kn,
        sobol,
        path_sobol,
        key,
        pixel,
        sample,
        shutter,
        camera_path,
        false,
    )?
    .xyz)
}

#[allow(clippy::too_many_arguments)]
fn trace_pixel_sample_with_primary(
    scene: &Scene,
    lighting: &SceneLighting<'_>,
    cx: &Cx<'_>,
    settings: &Settings,
    kn: f64,
    sobol: Option<&Sobol>,
    path_sobol: Option<&Sobol>,
    key: [u32; 2],
    pixel: u32,
    sample: u32,
    shutter: Option<ShutterInterval>,
    camera_path: CameraPath<'_>,
    capture_primary: bool,
) -> Result<PathTraceSample, TracerError> {
    trace_pixel_sample_with_primary_and_medium(
        scene,
        lighting,
        cx,
        settings,
        kn,
        sobol,
        path_sobol,
        key,
        pixel,
        sample,
        shutter,
        camera_path,
        capture_primary,
        #[cfg(feature = "volumes")]
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn trace_pixel_sample_with_primary_and_medium(
    scene: &Scene,
    lighting: &SceneLighting<'_>,
    cx: &Cx<'_>,
    settings: &Settings,
    kn: f64,
    sobol: Option<&Sobol>,
    path_sobol: Option<&Sobol>,
    key: [u32; 2],
    pixel: u32,
    sample: u32,
    shutter: Option<ShutterInterval>,
    camera_path: CameraPath<'_>,
    capture_primary: bool,
    #[cfg(feature = "volumes")] medium: Option<MediumInput<'_, '_>>,
) -> Result<PathTraceSample, TracerError> {
    trace_pixel_sample_with_scene_exposure(
        scene,
        lighting,
        cx,
        settings,
        kn,
        sobol,
        path_sobol,
        key,
        pixel,
        sample,
        shutter,
        camera_path,
        capture_primary,
        #[cfg(feature = "volumes")]
        medium,
        None,
        #[cfg(feature = "volumes")]
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn trace_pixel_sample_with_scene_exposure(
    scene: &Scene,
    lighting: &SceneLighting<'_>,
    cx: &Cx<'_>,
    settings: &Settings,
    kn: f64,
    sobol: Option<&Sobol>,
    path_sobol: Option<&Sobol>,
    key: [u32; 2],
    pixel: u32,
    sample: u32,
    shutter: Option<ShutterInterval>,
    camera_path: CameraPath<'_>,
    capture_primary: bool,
    #[cfg(feature = "volumes")] medium: Option<MediumInput<'_, '_>>,
    scene_exposure: Option<&SceneExposure<'_>>,
    #[cfg(feature = "volumes")] scene_media: Option<&SceneMedia<'_, '_>>,
) -> Result<PathTraceSample, TracerError> {
    // Pool seeds control scheduling/placement only. Bind downstream chart,
    // camera, and intersection work to the public render seed while retaining
    // the executor's logical tile/iteration and refusal routing.
    let render_cx = cx.with_stream_seed(settings.seed);
    let (jx, jy, ul) = pixel_dims(settings, sobol, key, pixel, sample)?;
    let sampled_time = shutter.map(|interval| {
        let normalized =
            interval.sample_for_stream(settings.seed, u64::from(pixel), u64::from(sample));
        (interval, normalized)
    });
    // Physical owners use exactly the geometry frame's accepted clock. The
    // lookup happens once per primary sample; recursive continuations retain
    // the selected owner, including its ambient field and prepared lighting.
    #[cfg(feature = "volumes")]
    let scene_media = match scene_exposure {
        Some(exposure) => {
            let (interval, normalized) = sampled_time.ok_or(TracerError::InvalidInput)?;
            exposure.media_at_time(interval.time_at(normalized))?
        }
        None => scene_media,
    };
    // Select before caching moving geometry and keep this state for the entire
    // path, including all spectral/Fresnel continuations and light proposals.
    let (scene, lighting) = match scene_exposure {
        #[cfg(feature = "volumes")]
        Some(_) if scene_media.is_some() => {
            let media = scene_media.ok_or(TracerError::InvalidInput)?;
            (media.scene, &media.lighting)
        }
        Some(exposure) => {
            let (interval, normalized) = sampled_time.ok_or(TracerError::InvalidInput)?;
            exposure.at_time(interval.time_at(normalized))?
        }
        None => (scene, lighting),
    };
    let ray_time = match sampled_time {
        Some((interval, normalized)) => {
            let absolute_time_s = interval.time_at(normalized);
            let mut cached_animated = std::array::from_fn(|_| None);
            let mut cached_count = 0;
            for (primitive_index, primitive) in scene.primitives.iter().enumerate() {
                if let Shape::AnimatedInstance(instance) = &primitive.shape {
                    let Some(slot) = cached_animated.get_mut(cached_count) else {
                        break;
                    };
                    *slot = Some(CachedAnimatedInstance {
                        primitive_index,
                        instance: instance.instance_at(&render_cx, absolute_time_s)?,
                    });
                    cached_count += 1;
                }
            }
            Some(PathTime {
                interval,
                normalized,
                cached_animated,
            })
        }
        None => None,
    };
    #[cfg(feature = "volumes")]
    let medium = match scene_media {
        Some(media) => media.ambient_path(),
        None => medium
            .map(|source| {
                source.at_time(
                    ray_time
                        .as_ref()
                        .map(|time| time.interval.time_at(time.normalized)),
                )
            })
            .transpose()?
            .flatten(),
    };
    trace_path_with_regions(
        scene,
        lighting,
        &render_cx,
        settings,
        kn,
        pixel,
        sample,
        jx,
        jy,
        ul,
        ray_time.as_ref(),
        camera_path,
        capture_primary,
        path_sobol,
        None,
        #[cfg(feature = "volumes")]
        medium,
        #[cfg(feature = "photometry")]
        None,
        #[cfg(feature = "volumes")]
        scene_media,
        None,
    )
}

/// The (jitter-x, jitter-y, hero-λ) dimensions for one (pixel, sample).
fn pixel_dims(
    s: &Settings,
    sobol: Option<&Sobol>,
    key: [u32; 2],
    pixel: u32,
    sample: u32,
) -> Result<(f64, f64, f64), TracerError> {
    match s.sampler {
        Sampler::Iid => {
            let a = philox4x32_10([pixel, sample, 0xdead_0001, 0], key);
            Ok((u32_unit(a[0]), u32_unit(a[1]), u32_unit(a[2])))
        }
        Sampler::OwenSobol | Sampler::OwenSobolFullPath => {
            let sobol = sobol.ok_or(TracerError::InvalidInput)?;
            // One Sobol' point per sample index; Cranley–Patterson-free
            // decorrelation across pixels via a per-pixel Philox shift
            // of the SAMPLE INDEX ordering is not net-preserving, so
            // instead the scramble seed is shared and the pixel enters
            // through a Philox-derived toroidal shift of the point —
            // net-preserving per pixel, decorrelated across pixels.
            let mut pt = [0.0f64; 3];
            sobol.point(sample, &mut pt);
            let shift = philox4x32_10([pixel, 0x50b0_1000, 0, 0], key);
            let wrap = |x: f64, u: u32| {
                let v = x + u32_unit(u);
                if v >= 1.0 { v - 1.0 } else { v }
            };
            Ok((
                wrap(pt[0], shift[0]),
                wrap(pt[1], shift[1]),
                wrap(pt[2], shift[2]),
            ))
        }
    }
}

fn unclosed_medium_error(
    boundary_primitive: usize,
    context: &'static str,
    pixel: u32,
    sample: u32,
    depth: u32,
    active_lane: Option<usize>,
    ray: &Ray,
    surface_context: Option<(Vec3, Vec3, f64)>,
) -> TracerError {
    let (geometric_normal_bits, incident_direction_bits, shadow_side_dot_bits) = surface_context
        .map_or((None, None, None), |(normal, incident, side_dot)| {
            (
                Some([normal.x.to_bits(), normal.y.to_bits(), normal.z.to_bits()]),
                Some([
                    incident.x.to_bits(),
                    incident.y.to_bits(),
                    incident.z.to_bits(),
                ]),
                Some(side_dot.to_bits()),
            )
        });
    TracerError::UnclosedMedium {
        boundary_primitive,
        context,
        pixel,
        sample,
        depth,
        active_lane,
        origin_bits: [
            ray.origin.x.to_bits(),
            ray.origin.y.to_bits(),
            ray.origin.z.to_bits(),
        ],
        direction_bits: [
            ray.dir.x.to_bits(),
            ray.dir.y.to_bits(),
            ray.dir.z.to_bits(),
        ],
        geometric_normal_bits,
        incident_direction_bits,
        shadow_side_dot_bits,
    }
}

fn slab_nee_refusal(boundary_primitive: usize, reason: &'static str) -> TracerError {
    TracerError::UnsupportedSlabNee {
        boundary_primitive,
        reason,
    }
}

fn finite_unit_direction(direction: Vec3) -> bool {
    direction.x.is_finite()
        && direction.y.is_finite()
        && direction.z.is_finite()
        && (direction.norm() - 1.0).abs() <= 8.0e-12
}

fn vec_add(left: Vec3, right: Vec3) -> Vec3 {
    Vec3::new(left.x + right.x, left.y + right.y, left.z + right.z)
}

fn vec_sub(left: Vec3, right: Vec3) -> Vec3 {
    Vec3::new(left.x - right.x, left.y - right.y, left.z - right.z)
}

fn parallel_directions(left: Vec3, right: Vec3) -> bool {
    finite_unit_direction(left)
        && finite_unit_direction(right)
        && left.dot(right) >= 1.0 - SLAB_PARALLEL_COSINE_TOLERANCE
}

fn mesh_vertex(vertex: [f64; 3]) -> Vec3 {
    Vec3::new(vertex[0], vertex[1], vertex[2])
}

fn normalized_cross(left: Vec3, right: Vec3) -> Option<Vec3> {
    let normal = cross(left, right);
    let norm = normal.norm();
    (norm.is_finite() && norm > 0.0).then(|| normal.scale(1.0 / norm))
}

fn mesh_projection_bounds(mesh: &TriMesh, axis: Vec3) -> Option<(f64, f64, f64)> {
    let mut minimum = f64::INFINITY;
    let mut maximum = f64::NEG_INFINITY;
    let mut coordinate_scale = 1.0_f64;
    for &vertex in &mesh.vertices {
        let point = mesh_vertex(vertex);
        let projection = point.dot(axis);
        if !point.x.is_finite()
            || !point.y.is_finite()
            || !point.z.is_finite()
            || !projection.is_finite()
        {
            return None;
        }
        minimum = minimum.min(projection);
        maximum = maximum.max(projection);
        coordinate_scale = coordinate_scale
            .max(point.x.abs())
            .max(point.y.abs())
            .max(point.z.abs());
    }
    (minimum.is_finite() && maximum.is_finite() && maximum > minimum).then_some((
        minimum,
        maximum,
        coordinate_scale,
    ))
}

/// Projection bounds for two axes in one vertex-memory pass.
///
/// Each axis keeps the same row order and `min`/`max` arithmetic as two calls
/// to `mesh_projection_bounds`; only the redundant vertex load and unused
/// coordinate-scale reductions are removed.
fn mesh_projection_bounds_pair(
    mesh: &TriMesh,
    first_axis: Vec3,
    second_axis: Vec3,
) -> Option<((f64, f64), (f64, f64))> {
    let mut first_minimum = f64::INFINITY;
    let mut first_maximum = f64::NEG_INFINITY;
    let mut second_minimum = f64::INFINITY;
    let mut second_maximum = f64::NEG_INFINITY;
    for &vertex in &mesh.vertices {
        let point = mesh_vertex(vertex);
        let first_projection = point.dot(first_axis);
        let second_projection = point.dot(second_axis);
        if !point.x.is_finite()
            || !point.y.is_finite()
            || !point.z.is_finite()
            || !first_projection.is_finite()
            || !second_projection.is_finite()
        {
            return None;
        }
        first_minimum = first_minimum.min(first_projection);
        first_maximum = first_maximum.max(first_projection);
        second_minimum = second_minimum.min(second_projection);
        second_maximum = second_maximum.max(second_projection);
    }
    (first_minimum.is_finite()
        && first_maximum.is_finite()
        && first_maximum > first_minimum
        && second_minimum.is_finite()
        && second_maximum.is_finite()
        && second_maximum > second_minimum)
        .then_some((
            (first_minimum, first_maximum),
            (second_minimum, second_maximum),
        ))
}

fn triangle_unit_normal(mesh: &TriMesh, triangle_index: u32) -> Option<Vec3> {
    let triangle = *mesh.triangles.get(usize::try_from(triangle_index).ok()?)?;
    let a = mesh_vertex(*mesh.vertices.get(usize::try_from(triangle[0]).ok()?)?);
    let b = mesh_vertex(*mesh.vertices.get(usize::try_from(triangle[1]).ok()?)?);
    let c = mesh_vertex(*mesh.vertices.get(usize::try_from(triangle[2]).ok()?)?);
    normalized_cross(vec_sub(b, a), vec_sub(c, a))
}

fn triangle_is_on_mesh_support_plane(
    mesh: &TriMesh,
    triangle_index: u32,
    axis: Vec3,
    minimum: f64,
    maximum: f64,
    tolerance: f64,
) -> bool {
    let Some(triangle) = mesh
        .triangles
        .get(usize::try_from(triangle_index).unwrap_or(usize::MAX))
    else {
        return false;
    };
    let mut on_minimum = true;
    let mut on_maximum = true;
    for &vertex_index in triangle {
        let Some(&vertex) = mesh
            .vertices
            .get(usize::try_from(vertex_index).unwrap_or(usize::MAX))
        else {
            return false;
        };
        let projection = mesh_vertex(vertex).dot(axis);
        on_minimum &= (projection - minimum).abs() <= tolerance;
        on_maximum &= (projection - maximum).abs() <= tolerance;
    }
    on_minimum || on_maximum
}

fn mesh_face_has_admitted_thin_axis(
    mesh: &TriMesh,
    triangle_index: u32,
    local_geometric_normal: Vec3,
) -> bool {
    // Slab NEE deliberately admits only a support face whose through-mesh
    // extent is strictly smaller than both deterministic orthogonal extents.
    // This cheap O(vertices) test accepts the Euler plate's broad central
    // faces while refusing its vertical and chamfer faces; it is an admission
    // boundary, not a closed-solid or global thickness certificate.
    let Some(face_axis) = triangle_unit_normal(mesh, triangle_index) else {
        return false;
    };
    let local_normal_norm = local_geometric_normal.norm();
    if !local_normal_norm.is_finite() || local_normal_norm <= 0.0 {
        return false;
    }
    let local_geometric_normal = local_geometric_normal.scale(1.0 / local_normal_norm);
    if face_axis.dot(local_geometric_normal).abs() < 1.0 - SLAB_PARALLEL_COSINE_TOLERANCE {
        return false;
    }
    let Some((minimum, maximum, coordinate_scale)) = mesh_projection_bounds(mesh, face_axis) else {
        return false;
    };
    let support_tolerance = 128.0 * f64::EPSILON * coordinate_scale;
    if !triangle_is_on_mesh_support_plane(
        mesh,
        triangle_index,
        face_axis,
        minimum,
        maximum,
        support_tolerance,
    ) {
        return false;
    }
    let candidate_width = maximum - minimum;
    let (tangent, bitangent) = basis_all_sphere(face_axis);
    let Some(((tangent_minimum, tangent_maximum), (bitangent_minimum, bitangent_maximum))) =
        mesh_projection_bounds_pair(mesh, tangent, bitangent)
    else {
        return false;
    };
    let tangent_width = tangent_maximum - tangent_minimum;
    let bitangent_width = bitangent_maximum - bitangent_minimum;
    let comparison_scale = candidate_width
        .max(tangent_width)
        .max(bitangent_width)
        .max(f64::MIN_POSITIVE);
    let comparison_tolerance = SLAB_CONNECTION_REL_TOLERANCE * comparison_scale;
    candidate_width + comparison_tolerance < tangent_width
        && candidate_width + comparison_tolerance < bitangent_width
}

fn require_instanced_mesh_face_witness(
    scene: &Scene,
    intersection: SceneIntersection,
    missing_reason: &'static str,
    non_slab_reason: &'static str,
) -> Result<(), TracerError> {
    let Some(primitive) = scene.primitives.get(intersection.primitive_index) else {
        return Err(slab_nee_refusal(
            intersection.primitive_index,
            missing_reason,
        ));
    };
    let geometry = match &primitive.shape {
        Shape::Instance(instance) => instance.geometry(),
        Shape::AnimatedInstance(instance) => instance.geometry(),
        Shape::Mesh(_) | Shape::Chart(_) => {
            return Err(slab_nee_refusal(
                intersection.primitive_index,
                missing_reason,
            ));
        }
    };
    let SharedGeometry::Mesh(mesh) = geometry else {
        return Err(slab_nee_refusal(
            intersection.primitive_index,
            missing_reason,
        ));
    };
    let Some(instance_hit) = intersection.instance_hit else {
        return Err(slab_nee_refusal(
            intersection.primitive_index,
            missing_reason,
        ));
    };
    let InstanceSurfaceFeature::MeshTriangle { triangle_index, .. } = instance_hit.surface_feature
    else {
        return Err(slab_nee_refusal(
            intersection.primitive_index,
            missing_reason,
        ));
    };
    let Some(local_geometric_normal) = instance_hit.local_hit.normal else {
        return Err(slab_nee_refusal(
            intersection.primitive_index,
            missing_reason,
        ));
    };
    if !mesh_face_has_admitted_thin_axis(mesh, triangle_index, local_geometric_normal) {
        return Err(slab_nee_refusal(
            intersection.primitive_index,
            non_slab_reason,
        ));
    }
    Ok(())
}

fn discover_parallel_slab(
    scene: &Scene,
    cx: &Cx<'_>,
    first_ray: &Ray,
    first_hit: SceneIntersection,
    ray_time: Option<&PathTime>,
) -> Result<ParallelSlab, TracerError> {
    discover_parallel_slab_with_probe(scene, first_ray, first_hit, |probe| {
        intersect(scene, cx, probe, ray_time)
    })
}

/// Share the original slab admission while allowing selected-image consumers
/// to discover the authored body independently of unrelated occluders. The
/// caller still owns full-scene visibility along the solved optical path.
fn discover_parallel_slab_with_probe(
    scene: &Scene,
    first_ray: &Ray,
    first_hit: SceneIntersection,
    intersect_probe: impl FnOnce(&Ray) -> Result<Option<SceneIntersection>, TracerError>,
) -> Result<ParallelSlab, TracerError> {
    let boundary_primitive = first_hit.primitive_index;
    require_instanced_mesh_face_witness(
        scene,
        first_hit,
        "first slab interface lacks an instanced triangle-mesh face witness",
        "first slab interface lacks admitted thin-axis support",
    )?;
    let (glass, surface) = match scene.primitives[boundary_primitive].material {
        Material::Dielectric { glass, surface } => (glass, surface),
        Material::Lambertian { .. }
        | Material::SpectralDiffuse { .. }
        | Material::RoughDiffuse { .. }
        | Material::RoughDiffuseThermal { .. }
        | Material::CoatedDiffuse { .. }
        | Material::GrayDiffuseThermal { .. }
        | Material::SpectralDiffuseThermal { .. }
        | Material::Ggx { .. }
        | Material::Conductor { .. }
        | Material::BrushedConductor { .. } => {
            return Err(slab_nee_refusal(
                boundary_primitive,
                "first connection blocker is not dielectric",
            ));
        }
    };
    if !surface.is_delta() {
        return Err(slab_nee_refusal(
            boundary_primitive,
            "first dielectric blocker is rough",
        ));
    }
    let entry_frame = surface_frame(&first_hit.hit, first_ray)?;
    if !entry_frame.entering {
        return Err(slab_nee_refusal(
            boundary_primitive,
            "first interface is not an ambient-to-slab entry",
        ));
    }
    let axis = entry_frame.geometric.scale(-1.0);
    let probe = Ray {
        origin: first_hit.spawn_boundary_ray(entry_frame.geometric, axis)?,
        dir: axis,
    };
    let Some(opposite) = intersect_probe(&probe)? else {
        return Err(slab_nee_refusal(
            boundary_primitive,
            "normal probe escaped before finding the opposite interface",
        ));
    };
    if opposite.primitive_index != boundary_primitive {
        return Err(slab_nee_refusal(
            boundary_primitive,
            "normal probe encountered overlapping or nested geometry",
        ));
    }
    require_instanced_mesh_face_witness(
        scene,
        opposite,
        "opposite slab interface lacks an instanced triangle-mesh face witness",
        "opposite slab interface lacks admitted thin-axis support",
    )?;
    let exit_frame = surface_frame(&opposite.hit, &probe)?;
    if exit_frame.entering
        || entry_frame.geometric.dot(exit_frame.geometric) > -1.0 + SLAB_PARALLEL_COSINE_TOLERANCE
    {
        return Err(slab_nee_refusal(
            boundary_primitive,
            "opposite interface is not parallel with reversed orientation",
        ));
    }
    let separation = opposite.hit.point.delta_from(first_hit.hit.point);
    let thickness_m = separation.dot(axis);
    let tangential = vec_sub(separation, axis.scale(thickness_m));
    let scale = thickness_m.abs().max(
        first_hit
            .hit
            .point
            .delta_from(Point3::new(0.0, 0.0, 0.0))
            .norm()
            * f64::EPSILON,
    );
    if !thickness_m.is_finite()
        || thickness_m <= 2.0 * RAY_EPS
        || tangential.norm() > SLAB_CONNECTION_REL_TOLERANCE * scale.max(RAY_EPS)
    {
        return Err(slab_nee_refusal(
            boundary_primitive,
            "normal probe did not establish a positive planar thickness",
        ));
    }
    Ok(ParallelSlab {
        boundary_primitive,
        glass,
        entry_reference: first_hit.hit.point,
        exit_reference: opposite.hit.point,
        axis,
        thickness_m,
    })
}

/// Solve the unique axisymmetric two-interface Snell connection to a finite
/// point.  A parallel slab returns the outgoing ray to the incident external
/// direction, but shifts its line laterally by a direction-dependent amount;
/// merely aiming the shadow ray at the light point is therefore wrong.
fn slab_connection_to_point(
    source: Point3,
    target: Point3,
    light_normal: Vec3,
    slab_axis: Vec3,
    thickness_m: f64,
    eta_ambient_over_glass: f64,
) -> Result<SlabConnectionGeometry, &'static str> {
    if !finite_unit_direction(slab_axis)
        || !finite_unit_direction(light_normal)
        || !thickness_m.is_finite()
        || thickness_m <= 0.0
        || !eta_ambient_over_glass.is_finite()
        || !(0.0..=1.0).contains(&eta_ambient_over_glass)
        || eta_ambient_over_glass == 0.0
    {
        return Err("invalid slab connection parameters");
    }
    let displacement = target.delta_from(source);
    let normal_distance = displacement.dot(slab_axis);
    let external_normal_distance = normal_distance - thickness_m;
    if !normal_distance.is_finite() || external_normal_distance <= 0.0 {
        return Err("source and finite light do not bracket the slab in ambient");
    }
    let tangent = vec_sub(displacement, slab_axis.scale(normal_distance));
    let tangent_distance = tangent.norm();
    if !tangent_distance.is_finite() {
        return Err("finite-light tangential displacement is invalid");
    }

    let ratio = eta_ambient_over_glass;
    let radial_residual = |sine: f64| {
        let cosine = (1.0 - sine * sine).max(0.0).sqrt();
        let internal_cosine = (1.0 - ratio * ratio * sine * sine).max(0.0).sqrt();
        external_normal_distance * sine / cosine + thickness_m * ratio * sine / internal_cosine
            - tangent_distance
    };
    let sine = if tangent_distance == 0.0 {
        0.0
    } else {
        let mut low = 0.0;
        let mut high = 1.0_f64.next_down();
        let high_residual = radial_residual(high);
        if !high_residual.is_finite() || high_residual <= 0.0 {
            return Err("finite-light Snell connection has no propagating root");
        }
        for _ in 0..SLAB_CONNECTION_BISECTION_STEPS {
            let middle = 0.5 * (low + high);
            if radial_residual(middle) < 0.0 {
                low = middle;
            } else {
                high = middle;
            }
        }
        0.5 * (low + high)
    };
    let cosine = (1.0 - sine * sine).max(0.0).sqrt();
    let internal_sine = ratio * sine;
    let internal_cosine = (1.0 - internal_sine * internal_sine).max(0.0).sqrt();
    if cosine <= 0.0 || internal_cosine <= 0.0 {
        return Err("finite-light Snell connection is grazing or evanescent");
    }
    let tangent_direction = if tangent_distance == 0.0 {
        basis_all_sphere(slab_axis).0
    } else {
        tangent.scale(1.0 / tangent_distance)
    };
    let incident_direction = vec_add(tangent_direction.scale(sine), slab_axis.scale(cosine));
    let internal_direction = vec_add(
        tangent_direction.scale(internal_sine),
        slab_axis.scale(internal_cosine),
    );

    // The outgoing external ray is parallel to `incident_direction` and can
    // be represented by a direction-dependent virtual-origin shift
    //   delta(w) = h [r/c_g - 1/c] w_t.
    // Differentiate that shift in an orthonormal tangent basis of the source
    // sphere.  Projection of the two ray differentials onto the emitter plane
    // gives dA/dOmega = |w.(a1 x a2)| / |n_L.w|.
    let tangent_component = vec_sub(
        incident_direction,
        slab_axis.scale(incident_cosine(incident_direction, slab_axis)),
    );
    let shift_coefficient = ratio / internal_cosine - 1.0 / cosine;
    let shift_derivative = 1.0 / (cosine * cosine)
        - ratio * ratio * ratio * cosine / (internal_cosine * internal_cosine * internal_cosine);
    let ray_parameter = normal_distance / cosine;
    let shift_differential = |sphere_tangent: Vec3| {
        let dc = slab_axis.dot(sphere_tangent);
        let dt = vec_sub(sphere_tangent, slab_axis.scale(dc));
        vec_add(
            dt.scale(thickness_m * shift_coefficient),
            tangent_component.scale(thickness_m * shift_derivative * dc),
        )
    };
    let (sphere_tangent, sphere_bitangent) = basis_all_sphere(incident_direction);
    let differential_u = vec_add(
        sphere_tangent.scale(ray_parameter),
        shift_differential(sphere_tangent),
    );
    let differential_v = vec_add(
        sphere_bitangent.scale(ray_parameter),
        shift_differential(sphere_bitangent),
    );
    let light_cosine = light_normal.dot(incident_direction).abs();
    if light_cosine <= 1.0e-12 {
        return Err("connected finite light is grazing");
    }
    let light_area_jacobian = incident_direction
        .dot(cross(differential_u, differential_v))
        .abs()
        / light_cosine;
    if !light_area_jacobian.is_finite() || light_area_jacobian <= 0.0 {
        return Err("finite-light slab Jacobian is singular");
    }

    let lateral_shift = tangent_component.scale(thickness_m * shift_coefficient);
    let reconstructed = source
        .offset(lateral_shift)
        .offset(incident_direction.scale(ray_parameter));
    let residual = reconstructed.delta_from(target).norm();
    let scale = normal_distance
        .abs()
        .max(tangent_distance)
        .max(thickness_m)
        .max(RAY_EPS);
    if !residual.is_finite() || residual > SLAB_CONNECTION_REL_TOLERANCE * scale {
        return Err("finite-light Snell solve failed its endpoint residual");
    }
    Ok(SlabConnectionGeometry {
        incident_direction,
        internal_direction,
        light_area_jacobian: Some(light_area_jacobian),
    })
}

fn incident_cosine(direction: Vec3, slab_axis: Vec3) -> f64 {
    direction.dot(slab_axis).clamp(0.0, 1.0)
}

fn slab_connection_to_environment(
    direction: Vec3,
    slab_axis: Vec3,
    eta_ambient_over_glass: f64,
) -> Result<SlabConnectionGeometry, &'static str> {
    if !finite_unit_direction(direction)
        || !finite_unit_direction(slab_axis)
        || !eta_ambient_over_glass.is_finite()
        || !(0.0..=1.0).contains(&eta_ambient_over_glass)
        || eta_ambient_over_glass == 0.0
    {
        return Err("invalid environment slab connection parameters");
    }
    let cosine = direction.dot(slab_axis);
    if cosine <= 0.0 {
        return Err("sampled environment direction does not cross the slab");
    }
    let tangent = vec_sub(direction, slab_axis.scale(cosine));
    let internal_tangent = tangent.scale(eta_ambient_over_glass);
    let internal_cosine = (1.0 - internal_tangent.dot(internal_tangent))
        .max(0.0)
        .sqrt();
    if internal_cosine <= 0.0 {
        return Err("sampled environment direction has no propagating slab path");
    }
    Ok(SlabConnectionGeometry {
        incident_direction: direction,
        internal_direction: vec_add(internal_tangent, slab_axis.scale(internal_cosine)),
        // A parallel slab embedded in the same ambient medium returns every
        // external direction unchanged, so its environment angular Jacobian
        // is exactly one.
        light_area_jacobian: None,
    })
}

/// Exact target-at-infinity connector for two planar dielectric interfaces.
///
/// Reverse Snell transport fixes both segment directions without a nonlinear
/// solve; their positive intersections with the support planes then fix the
/// finite points. The angular Jacobian is the two-interface etendue ratio.
/// Both endpoints are ambient, so the two `eta^2` factors cancel.
fn planar_manifold_connection_to_environment(
    source: Point3,
    entry: PlaneFrame,
    exit: PlaneFrame,
    target_direction: Vec3,
    eta_glass: f64,
) -> Option<EnvironmentManifoldGeometry> {
    if !finite_unit_direction(target_direction)
        || !finite_unit_direction(entry.outward_normal)
        || !finite_unit_direction(exit.outward_normal)
        || !eta_glass.is_finite()
        || eta_glass < 1.0
        || target_direction.dot(exit.outward_normal) <= 0.0
    {
        return None;
    }
    let reverse_outgoing = target_direction.scale(-1.0);
    let (reverse_internal, _) =
        deterministic_snell_transmission(exit.outward_normal, reverse_outgoing, 1.0, eta_glass)
            .ok()?;
    let internal_direction = reverse_internal.scale(-1.0);
    let (reverse_incident, _) = deterministic_snell_transmission(
        entry.outward_normal.scale(-1.0),
        reverse_internal,
        eta_glass,
        1.0,
    )
    .ok()?;
    let incident_direction = reverse_incident.scale(-1.0);

    let entry_denominator = incident_direction.dot(entry.outward_normal);
    if !entry_denominator.is_finite() || entry_denominator >= -1.0e-14 {
        return None;
    }
    let entry_distance =
        entry.origin.delta_from(source).dot(entry.outward_normal) / entry_denominator;
    if !entry_distance.is_finite() || entry_distance <= RAY_EPS {
        return None;
    }
    let entry_point = source.offset(incident_direction.scale(entry_distance));

    let exit_denominator = internal_direction.dot(exit.outward_normal);
    if !exit_denominator.is_finite() || exit_denominator <= 1.0e-14 {
        return None;
    }
    let internal_distance =
        exit.origin.delta_from(entry_point).dot(exit.outward_normal) / exit_denominator;
    if !internal_distance.is_finite() || internal_distance <= RAY_EPS {
        return None;
    }
    let exit_point = entry_point.offset(internal_direction.scale(internal_distance));

    let source_cosine = -incident_direction.dot(entry.outward_normal);
    let internal_entry_cosine = -internal_direction.dot(entry.outward_normal);
    let internal_exit_cosine = internal_direction.dot(exit.outward_normal);
    let target_cosine = target_direction.dot(exit.outward_normal);
    let target_solid_angle_per_source_solid_angle =
        source_cosine * internal_exit_cosine / (internal_entry_cosine * target_cosine);
    if !target_solid_angle_per_source_solid_angle.is_finite()
        || target_solid_angle_per_source_solid_angle <= 0.0
    {
        return None;
    }
    Some(EnvironmentManifoldGeometry {
        entry_point,
        exit_point,
        incident_direction,
        internal_direction,
        target_solid_angle_per_source_solid_angle,
    })
}

fn deterministic_snell_transmission(
    normal_toward_incident: Vec3,
    travel_direction: Vec3,
    eta_i: f64,
    eta_t: f64,
) -> Result<(Vec3, f64), TracerError> {
    let incident_cosine = normal_toward_incident
        .dot(travel_direction.scale(-1.0))
        .clamp(0.0, 1.0);
    let fresnel = fresnel_dielectric(incident_cosine, eta_i, eta_t)?;
    deterministic_transmission_direction(normal_toward_incident, travel_direction,
        eta_i, eta_t, incident_cosine, fresnel)
}

/// A forced connector carries physical normal power independently of the
/// random walk's conditional survival proposal. They coincide for lossless
/// interfaces; an absorbing film makes their distinction essential to MIS.
struct SurfaceTransmission {
    direction: Vec3,
    transmittance: f64,
    probability: f64,
}

#[allow(clippy::too_many_arguments)]
fn deterministic_surface_transmission(
    normal_toward_incident: Vec3, travel_direction: Vec3, eta_i: f64, eta_t: f64,
    surface: &DielectricSurface, wavelength_nm: f64, reverse: bool,
) -> Result<SurfaceTransmission, TracerError> {
    let cosine = normal_toward_incident.dot(travel_direction.scale(-1.0)).clamp(0.0, 1.0);
    let fresnel = surface.interface(wavelength_nm, reverse)?.fresnel(cosine, eta_i, eta_t)?;
    let (direction, transmittance) = deterministic_transmission_direction(
        normal_toward_incident, travel_direction, eta_i, eta_t, cosine, fresnel)?;
    Ok(SurfaceTransmission {
        direction,
        transmittance,
        probability: fresnel.event_probabilities()[1],
    })
}

fn dielectric_surface(scene: &Scene, primitive: usize) -> Result<&DielectricSurface, TracerError> {
    match scene.primitives.get(primitive).map(|primitive| &primitive.material) {
        Some(Material::Dielectric { surface, .. }) => Ok(surface),
        _ => Err(TracerError::InvalidInput),
    }
}

fn deterministic_transmission_direction(
    normal_toward_incident: Vec3, travel_direction: Vec3, eta_i: f64, eta_t: f64,
    incident_cosine: f64, fresnel: FresnelDielectric,
) -> Result<(Vec3, f64), TracerError> {
    if fresnel.total_internal_reflection {
        return Err(TracerError::Dielectric(DielectricError::InvalidInterface));
    }
    let eta = eta_i / eta_t;
    let direction = vec_add(
        normal_toward_incident.scale(eta * incident_cosine - fresnel.transmitted_cosine),
        travel_direction.scale(eta),
    );
    let norm = direction.norm();
    if !norm.is_finite() || norm <= 0.0 {
        return Err(TracerError::Dielectric(DielectricError::InvalidDirection));
    }
    let direction = direction.scale(1.0 / norm);
    if normal_toward_incident.dot(direction) >= 0.0 {
        return Err(TracerError::Dielectric(DielectricError::InvalidDirection));
    }
    Ok((direction, fresnel.transmittance))
}

fn primitive_is_dielectric(scene: &Scene, primitive_index: usize) -> bool {
    scene
        .primitives
        .get(primitive_index)
        .is_some_and(|primitive| matches!(primitive.material, Material::Dielectric { .. }))
}

#[allow(clippy::too_many_arguments)]
fn trace_parallel_slab_direct_lane(
    scene: &Scene,
    cx: &Cx<'_>,
    ray_time: Option<&PathTime>,
    source_point: Point3,
    source_geometric_normal: Vec3,
    source_boundary_origin: Option<BoundaryOrigin>,
    slab: ParallelSlab,
    direct: PreparedDirectLight,
    wavelength_nm: f64,
) -> Result<SlabDirectLane, TracerError> {
    let eta_glass = slab.glass.ior().eval(wavelength_nm)?;
    let ratio = 1.0 / eta_glass;
    let geometry = match direct.target {
        DirectLightTarget::Rectangle { point, normal, .. } => slab_connection_to_point(
            source_point,
            point,
            normal,
            slab.axis,
            slab.thickness_m,
            ratio,
        )
        .map_err(|reason| slab_nee_refusal(slab.boundary_primitive, reason))?,
        DirectLightTarget::Environment => {
            slab_connection_to_environment(direct.direction, slab.axis, ratio)
                .map_err(|reason| slab_nee_refusal(slab.boundary_primitive, reason))?
        }
    };
    let nee_pdf_solid_angle = match direct.target {
        DirectLightTarget::Rectangle {
            distance_m, normal, ..
        } => {
            let direct_light_cosine = normal.dot(direct.direction).abs();
            let area_pdf = direct.pdf_solid_angle * direct_light_cosine / (distance_m * distance_m);
            area_pdf
                * geometry
                    .light_area_jacobian
                    .ok_or(TracerError::InvalidInput)?
        }
        DirectLightTarget::Environment => direct.pdf_solid_angle,
    };
    if !nee_pdf_solid_angle.is_finite() || nee_pdf_solid_angle <= 0.0 {
        return Err(slab_nee_refusal(
            slab.boundary_primitive,
            "connected light density is non-positive or non-finite",
        ));
    }

    let entry_ray = Ray {
        origin: boundary_ray_origin(source_point, source_geometric_normal, geometry.incident_direction, source_boundary_origin)?,
        dir: geometry.incident_direction,
    };
    let Some(entry) = intersect(scene, cx, &entry_ray, ray_time)? else {
        return Err(slab_nee_refusal(
            slab.boundary_primitive,
            "connected source ray missed the discovered slab",
        ));
    };
    if entry.primitive_index != slab.boundary_primitive {
        if primitive_is_dielectric(scene, entry.primitive_index) {
            return Err(slab_nee_refusal(
                slab.boundary_primitive,
                "connected source ray encountered a nested dielectric",
            ));
        }
        return Ok(SlabDirectLane {
            incident_direction: geometry.incident_direction,
            nee_pdf_solid_angle,
            transmission_probability: 0.0,
            event_probabilities: [0.0, 0.0, 1.0],
            radiance_transport: 0.0,
            visible: false,
            reflection_triangle_index: None,
        });
    }
    require_instanced_mesh_face_witness(
        scene,
        entry,
        "connected slab entry lacks an instanced triangle-mesh face witness",
        "connected slab entry lacks admitted thin-axis support",
    )?;
    let entry_frame = surface_frame(&entry.hit, &entry_ray)?;
    if !entry_frame.entering
        || entry_frame.geometric.dot(slab.axis.scale(-1.0)) < 1.0 - SLAB_PARALLEL_COSINE_TOLERANCE
    {
        return Err(slab_nee_refusal(
            slab.boundary_primitive,
            "connected entry lies on a nonparallel slab face",
        ));
    }
    let source_clearance = entry.hit.point.delta_from(source_point).dot(slab.axis);
    let target_clearance = match direct.target {
        DirectLightTarget::Rectangle { point, .. } => {
            point.delta_from(slab.exit_reference).dot(slab.axis)
        }
        DirectLightTarget::Environment => f64::INFINITY,
    };
    if source_clearance <= 0.0 || target_clearance <= 0.0 {
        return Err(slab_nee_refusal(
            slab.boundary_primitive,
            "connected source and target do not lie in opposite ambient half-spaces",
        ));
    }

    let SurfaceTransmission {
        direction: internal_direction,
        transmittance: entry_transmittance,
        probability: entry_transmission_probability,
    } = deterministic_surface_transmission(
        entry_frame.geometric,
        geometry.incident_direction,
        1.0,
        eta_glass,
        dielectric_surface(scene, slab.boundary_primitive)?, wavelength_nm, false,
    )?;
    if !parallel_directions(internal_direction, geometry.internal_direction) {
        return Err(slab_nee_refusal(
            slab.boundary_primitive,
            "connected entry refraction disagrees with the slab solve",
        ));
    }
    let internal_ray = Ray {
        origin: entry.spawn_boundary_ray(entry_frame.geometric, internal_direction)?,
        dir: internal_direction,
    };
    let Some(exit) = intersect(scene, cx, &internal_ray, ray_time)? else {
        return Err(slab_nee_refusal(
            slab.boundary_primitive,
            "connected internal ray escaped the declared closed slab",
        ));
    };
    if exit.primitive_index != slab.boundary_primitive {
        return Err(slab_nee_refusal(
            slab.boundary_primitive,
            "connected internal ray encountered overlapping or nested geometry",
        ));
    }
    require_instanced_mesh_face_witness(
        scene,
        exit,
        "connected slab exit lacks an instanced triangle-mesh face witness",
        "connected slab exit lacks admitted thin-axis support",
    )?;
    let exit_frame = surface_frame(&exit.hit, &internal_ray)?;
    if exit_frame.entering
        || entry_frame.geometric.dot(exit_frame.geometric) > -1.0 + SLAB_PARALLEL_COSINE_TOLERANCE
    {
        return Err(slab_nee_refusal(
            slab.boundary_primitive,
            "connected exit is not the parallel opposite interface",
        ));
    }
    let internal_segment = exit.hit.point.delta_from(entry.hit.point);
    let actual_thickness = internal_segment.dot(slab.axis);
    let thickness_scale = slab.thickness_m.max(RAY_EPS);
    if (actual_thickness - slab.thickness_m).abs() > SLAB_CONNECTION_REL_TOLERANCE * thickness_scale
    {
        return Err(slab_nee_refusal(
            slab.boundary_primitive,
            "connected path observes a nonuniform slab thickness",
        ));
    }
    let SurfaceTransmission {
        direction: outgoing_direction,
        transmittance: exit_transmittance,
        probability: exit_transmission_probability,
    } = deterministic_surface_transmission(
        exit_frame.geometric.scale(-1.0),
        internal_direction,
        eta_glass,
        1.0,
        dielectric_surface(scene, slab.boundary_primitive)?, wavelength_nm, true,
    )?;
    if !parallel_directions(outgoing_direction, geometry.incident_direction) {
        return Err(slab_nee_refusal(
            slab.boundary_primitive,
            "two-interface refraction did not restore the external direction",
        ));
    }
    let exit_ray = Ray {
        origin: exit.spawn_boundary_ray(exit_frame.geometric, outgoing_direction)?,
        dir: outgoing_direction,
    };
    let final_hit = intersect(scene, cx, &exit_ray, ray_time)?;
    let visible = match (direct.target, final_hit) {
        (
            DirectLightTarget::Rectangle {
                primitive_index,
                point,
                ..
            },
            Some(hit),
        ) if hit.primitive_index == primitive_index => {
            let point_error = hit.hit.point.delta_from(point).norm();
            let distance_scale = point.delta_from(exit.hit.point).norm().max(RAY_EPS);
            if point_error > 4.0 * RAY_EPS + SLAB_CONNECTION_REL_TOLERANCE * distance_scale {
                return Err(slab_nee_refusal(
                    slab.boundary_primitive,
                    "connected ray reached the sampled emitter at the wrong point",
                ));
            }
            true
        }
        (DirectLightTarget::Rectangle { .. }, Some(hit))
        | (DirectLightTarget::Environment, Some(hit)) => {
            if primitive_is_dielectric(scene, hit.primitive_index) {
                return Err(slab_nee_refusal(
                    slab.boundary_primitive,
                    "post-slab connection encountered another dielectric",
                ));
            }
            false
        }
        (DirectLightTarget::Rectangle { .. }, None) => false,
        (DirectLightTarget::Environment, None) => true,
    };
    let internal_distance_m = internal_segment.norm();
    let beer = medium_transmittance(Some(slab.glass), wavelength_nm, internal_distance_m)?;
    let transmission_probability = entry_transmission_probability * exit_transmission_probability;
    // Each delta BTDF carries its radiance-mode eta factor.  For the same
    // ambient on both sides the reciprocal factors cancel analytically, but
    // retaining both terms pins the transport convention and catches a future
    // one-interface omission.
    let entry_btdf = entry_transmittance * ratio * ratio;
    let exit_eta_ratio = eta_glass;
    let exit_btdf = exit_transmittance * exit_eta_ratio * exit_eta_ratio;
    let radiance_transport = entry_btdf * exit_btdf * beer;
    if !transmission_probability.is_finite()
        || transmission_probability < 0.0
        || !radiance_transport.is_finite()
        || radiance_transport < 0.0
    {
        return Err(slab_nee_refusal(
            slab.boundary_primitive,
            "slab Fresnel or Beer-Lambert transport became invalid",
        ));
    }
    Ok(SlabDirectLane {
        incident_direction: geometry.incident_direction,
        nee_pdf_solid_angle,
        transmission_probability,
        event_probabilities: [entry_transmission_probability, exit_transmission_probability, 1.0],
        radiance_transport,
        visible,
        reflection_triangle_index: None,
    })
}

fn placed_instanced_geometry(
    scene: &Scene,
    primitive_index: usize,
    ray_time: Option<&PathTime>,
) -> Option<(SharedGeometry, RigidTransform)> {
    match &scene.primitives.get(primitive_index)?.shape {
        Shape::Instance(instance) => Some((instance.geometry().clone(), instance.transform())),
        Shape::AnimatedInstance(_) => {
            let time = ray_time?;
            let instance = time
                .cached_animated
                .iter()
                .flatten()
                .find(|cached| cached.primitive_index == primitive_index)?;
            Some((
                instance.instance.geometry().clone(),
                instance.instance.transform(),
            ))
        }
        Shape::Mesh(_) | Shape::Chart(_) => None,
    }
}

/// Derive the material tangent frame for brushed conductors and anisotropic
/// dielectrics. Both use their authored geometry-local axes and actual rigid
/// placement; no camera-space or world-fixed direction is substituted.
///
/// Brushing is BODY-LOCKED: the frame is derived in the geometry's local
/// coordinates (where the radial-mark chart lives) and rotated to world
/// through the validated rigid placement, so a spinning disc carries its
/// grooves with it. Non-instanced shapes are authored in world coordinates,
/// so body frame == world frame there.
///
/// `Ok(None)` for isotropic materials AND for the brushed-conductor pole refusal
/// ([`SurfaceDetailError::PoleTangentUndefined`]): on the spin axis brushing
/// has no direction, and callers fall back to the isotropic base alpha.
fn brushed_shading_frame(
    scene: &Scene,
    primitive_index: usize,
    instance_hit: Option<&InstanceHit>,
    hit: &Hit,
    oriented_normal: Vec3,
    ray_time: Option<&PathTime>,
) -> Result<Option<crate::surface_detail::ShadingFrame>, TracerError> {
    let (detail, dielectric_roughness) = match &scene.primitives[primitive_index].material {
        Material::BrushedConductor { detail, .. } => (Some(detail), None),
        Material::Dielectric { surface, .. } if surface.anisotropy().is_some() => {
            (None, surface.anisotropy())
        }
        _ => return Ok(None),
    };
    let placement = match instance_hit {
        Some(_) => Some(
            placed_instanced_geometry(scene, primitive_index, ray_time)
                .ok_or(TracerError::InvalidInput)?
                .1,
        ),
        None => None,
    };
    let (local_point, local_normal) = match (instance_hit, &placement) {
        (Some(instance_hit), Some(transform)) => (
            instance_hit.local_hit.point,
            transform
                .inverse()
                .map_err(|_| TracerError::InvalidInput)?
                .transform_vector(oriented_normal),
        ),
        _ => (hit.point, oriented_normal),
    };
    let local_frame = if let Some(law) = dielectric_roughness {
        let (tangent, bitangent) = law.tangent_frame(local_normal)?;
        let normal = local_normal.scale(1.0 / local_normal.norm());
        Ok(crate::surface_detail::ShadingFrame {
            geometric_normal: normal,
            shading_normal: normal,
            tangent,
            bitangent,
            mark_covered: false,
        })
    } else {
        crate::surface_detail::shading_frame(
            detail.ok_or(TracerError::InvalidInput)?, local_point, local_normal,
        )
    };
    match local_frame {
        Ok(local_frame) => Ok(Some(match &placement {
            Some(transform) => crate::surface_detail::ShadingFrame {
                geometric_normal: transform.transform_vector(local_frame.geometric_normal),
                shading_normal: transform.transform_vector(local_frame.shading_normal),
                tangent: transform.transform_vector(local_frame.tangent),
                bitangent: transform.transform_vector(local_frame.bitangent),
                mark_covered: local_frame.mark_covered,
            },
            None => local_frame,
        })),
        Err(crate::surface_detail::SurfaceDetailError::PoleTangentUndefined) => Ok(None),
        Err(_) => Err(TracerError::InvalidInput),
    }
}

/// Bind a body-authored dielectric to the one world tangent retained at its
/// physical contact. The same copy is used by sampling, reciprocal densities,
/// packet weights and every direct-source receiver at this vertex.
fn dielectric_surface_in_frame(
    surface: DielectricSurface,
    frame: Option<&crate::surface_detail::ShadingFrame>,
) -> Result<DielectricSurface, TracerError> {
    if surface.anisotropy().is_none() {
        return Ok(surface);
    }
    let frame = frame.ok_or(DielectricError::UnsupportedAnisotropicTransport)?;
    Ok(surface.with_tangent_axis(frame.tangent)?)
}

fn mesh_is_convex_with_outward_faces(mesh: &TriMesh) -> bool {
    let coordinate_scale = mesh
        .vertices
        .iter()
        .flatten()
        .map(|coordinate| coordinate.abs())
        .fold(1.0_f64, f64::max);
    let tolerance = 512.0 * f64::EPSILON * coordinate_scale;
    mesh.triangles
        .iter()
        .enumerate()
        .all(|(triangle_index, triangle)| {
            let Some(normal) = triangle_unit_normal(mesh, triangle_index as u32) else {
                return false;
            };
            let Some(&origin) = mesh.vertices.get(triangle[0] as usize) else {
                return false;
            };
            let origin = mesh_vertex(origin);
            mesh.vertices
                .iter()
                .all(|&vertex| vec_sub(mesh_vertex(vertex), origin).dot(normal) <= tolerance)
        })
}

fn world_triangle_plane(
    mesh: &TriMesh,
    transform: RigidTransform,
    triangle_index: u32,
) -> Option<PlaneFrame> {
    let triangle = *mesh.triangles.get(triangle_index as usize)?;
    let a = transform.transform_point(Point3::new(
        mesh.vertices.get(triangle[0] as usize)?[0],
        mesh.vertices.get(triangle[0] as usize)?[1],
        mesh.vertices.get(triangle[0] as usize)?[2],
    ));
    let b = transform.transform_point(Point3::new(
        mesh.vertices.get(triangle[1] as usize)?[0],
        mesh.vertices.get(triangle[1] as usize)?[1],
        mesh.vertices.get(triangle[1] as usize)?[2],
    ));
    let c = transform.transform_point(Point3::new(
        mesh.vertices.get(triangle[2] as usize)?[0],
        mesh.vertices.get(triangle[2] as usize)?[1],
        mesh.vertices.get(triangle[2] as usize)?[2],
    ));
    let edge = b.delta_from(a);
    let edge_norm = edge.norm();
    if !edge_norm.is_finite() || edge_norm <= 0.0 {
        return None;
    }
    let tangent = edge.scale(1.0 / edge_norm);
    let outward_normal = normalized_cross(edge, c.delta_from(a))?;
    let bitangent = cross(outward_normal, tangent);
    Some(PlaneFrame {
        origin: a,
        tangent,
        bitangent,
        outward_normal,
    })
}

/// Return the lowest triangle index whose world-space support plane contains
/// `triangle_index`. A tessellated planar face is one optical interface, not
/// one interface per triangle: retaining a raw triangle ID would make forward
/// manifold NEE and reverse BSDF replay disagree on opposite sides of a quad's
/// diagonal.
fn canonical_support_plane_triangle_index(
    mesh: &TriMesh,
    transform: RigidTransform,
    triangle_index: u32,
) -> Option<u32> {
    let plane = world_triangle_plane(mesh, transform, triangle_index)?;
    for candidate in 0..triangle_index {
        if world_triangle_plane(mesh, transform, candidate)
            .is_some_and(|candidate_plane| same_support_plane(candidate_plane, plane))
        {
            return Some(candidate);
        }
    }
    Some(triangle_index)
}

/// Enumerate each finite planar interface once, retaining its deterministic
/// lowest-index triangle as the support-plane identity.
fn canonical_world_triangle_planes(
    mesh: &TriMesh,
    transform: RigidTransform,
) -> Vec<(u32, PlaneFrame)> {
    let mut planes = Vec::new();
    for triangle_index in 0..mesh.triangles.len() {
        let Some(plane) = world_triangle_plane(mesh, transform, triangle_index as u32) else {
            continue;
        };
        if planes
            .iter()
            .any(|(_, canonical)| same_support_plane(*canonical, plane))
        {
            continue;
        }
        planes.push((triangle_index as u32, plane));
    }
    planes
}

fn discover_planar_manifold_boundary(
    scene: &Scene,
    first_ray: &Ray,
    first_hit: SceneIntersection,
    ray_time: Option<&PathTime>,
) -> Result<PlanarManifoldBoundary, TracerError> {
    let boundary_primitive = first_hit.primitive_index;
    let (glass, surface) = match scene.primitives[boundary_primitive].material {
        Material::Dielectric { glass, surface } => (glass, surface),
        Material::Lambertian { .. }
        | Material::SpectralDiffuse { .. }
        | Material::RoughDiffuse { .. }
        | Material::RoughDiffuseThermal { .. }
        | Material::CoatedDiffuse { .. }
        | Material::GrayDiffuseThermal { .. }
        | Material::SpectralDiffuseThermal { .. }
        | Material::Ggx { .. }
        | Material::Conductor { .. }
        | Material::BrushedConductor { .. } => {
            return Err(slab_nee_refusal(
                boundary_primitive,
                "first manifold blocker is not dielectric",
            ));
        }
    };
    if !surface.is_delta() {
        return Err(slab_nee_refusal(
            boundary_primitive,
            "first manifold dielectric blocker is rough",
        ));
    }
    let entry_frame = surface_frame(&first_hit.hit, first_ray)?;
    if !entry_frame.entering {
        return Err(slab_nee_refusal(
            boundary_primitive,
            "first manifold interface is not an ambient entry",
        ));
    }
    let Some(InstanceHit {
        surface_feature: InstanceSurfaceFeature::MeshTriangle { triangle_index, .. },
        ..
    }) = first_hit.instance_hit
    else {
        return Err(slab_nee_refusal(
            boundary_primitive,
            "manifold interface lacks an instanced triangle face witness",
        ));
    };
    let Some((geometry, transform)) =
        placed_instanced_geometry(scene, boundary_primitive, ray_time)
    else {
        return Err(slab_nee_refusal(
            boundary_primitive,
            "manifold interface placement is unavailable at the path time",
        ));
    };
    let SharedGeometry::Mesh(mesh) = geometry else {
        return Err(slab_nee_refusal(
            boundary_primitive,
            "manifold interface is not a triangle mesh",
        ));
    };
    if !mesh_is_convex_with_outward_faces(&mesh) {
        return Err(slab_nee_refusal(
            boundary_primitive,
            "manifold dielectric mesh is not locally certified convex with outward faces",
        ));
    }
    let plane = world_triangle_plane(&mesh, transform, triangle_index).ok_or_else(|| {
        slab_nee_refusal(boundary_primitive, "manifold entry triangle is degenerate")
    })?;
    if plane.outward_normal.dot(entry_frame.geometric) < 1.0 - SLAB_PARALLEL_COSINE_TOLERANCE {
        return Err(slab_nee_refusal(
            boundary_primitive,
            "manifold entry witness disagrees with the traced geometric normal",
        ));
    }
    Ok(PlanarManifoldBoundary {
        boundary_primitive,
        glass,
        entry_triangle_index: triangle_index,
    })
}

/// Deterministically enumerate the canonical entry support faces for the
/// bounded T-R-T proposal. Unlike the zero-reflection connector, a same-side
/// reflected path need not intersect the dielectric on the straight
/// source-to-target chord. Admission therefore starts from the scene's already
/// supported isolated-convex representation, while actual traversal below
/// still rejects overlap, nesting, and finite-face misses.
fn reflected_manifold_boundaries(
    scene: &Scene,
    source: Point3,
    target: Point3,
    ray_time: Option<&PathTime>,
) -> Vec<PlanarManifoldBoundary> {
    let mut boundaries = Vec::new();
    for (boundary_primitive, primitive) in scene.primitives.iter().enumerate() {
        let Material::Dielectric { glass, surface } = primitive.material else {
            continue;
        };
        if !surface.is_delta() {
            continue;
        }
        let Some((geometry, transform)) =
            placed_instanced_geometry(scene, boundary_primitive, ray_time)
        else {
            continue;
        };
        let SharedGeometry::Mesh(mesh) = geometry else {
            continue;
        };
        if !mesh_is_convex_with_outward_faces(&mesh) {
            continue;
        }
        for (triangle_index, plane) in canonical_world_triangle_planes(&mesh, transform) {
            if source.delta_from(plane.origin).dot(plane.outward_normal) <= RAY_EPS
                || target.delta_from(plane.origin).dot(plane.outward_normal) <= RAY_EPS
            {
                continue;
            }
            boundaries.push(PlanarManifoldBoundary {
                boundary_primitive,
                glass,
                entry_triangle_index: triangle_index,
            });
        }
    }
    boundaries
}

fn project_to_plane(point: Point3, plane: PlaneFrame) -> Point3 {
    let offset = -point.delta_from(plane.origin).dot(plane.outward_normal);
    point.offset(plane.outward_normal.scale(offset))
}

fn prepare_reflected_manifold_boundary(
    scene: &Scene,
    ray_time: Option<&PathTime>,
    source: Point3,
    target: Point3,
    boundary: PlanarManifoldBoundary,
) -> Option<PreparedReflectedManifoldPrimitive> {
    let (geometry, transform) =
        placed_instanced_geometry(scene, boundary.boundary_primitive, ray_time)?;
    let SharedGeometry::Mesh(mesh) = geometry else {
        return None;
    };
    let midpoint = Point3::new(
        0.5 * (source.x + target.x),
        0.5 * (source.y + target.y),
        0.5 * (source.z + target.z),
    );
    let planes = canonical_world_triangle_planes(&mesh, transform)
        .into_iter()
        .map(|(triangle_index, plane)| {
            (
                triangle_index,
                plane,
                project_to_plane(midpoint, plane),
                project_to_plane(target, plane),
            )
        })
        .collect();
    Some((vec![boundary], planes))
}

fn prepare_reflected_manifold_boundaries(
    scene: &Scene,
    ray_time: Option<&PathTime>,
    source: Point3,
    direct: PreparedDirectLight,
) -> Vec<PreparedReflectedManifoldPrimitive> {
    let DirectLightTarget::Rectangle { point: target, .. } = direct.target else {
        return Vec::new();
    };
    let boundaries = reflected_manifold_boundaries(scene, source, target, ray_time);
    boundaries
        .chunk_by(|left, right| left.boundary_primitive == right.boundary_primitive)
        .filter_map(|boundaries| {
            let mut prepared = prepare_reflected_manifold_boundary(
                scene,
                ray_time,
                source,
                target,
                boundaries[0],
            )?;
            prepared.0 = boundaries.to_vec();
            Some(prepared)
        })
        .collect()
}

fn straight_plane_seed(source: Point3, target: Point3, plane: PlaneFrame) -> Option<(f64, Point3)> {
    let displacement = target.delta_from(source);
    let denominator = displacement.dot(plane.outward_normal);
    if !denominator.is_finite() || denominator.abs() <= 1.0e-14 {
        return None;
    }
    let fraction = plane.origin.delta_from(source).dot(plane.outward_normal) / denominator;
    (fraction.is_finite() && (0.0..1.0).contains(&fraction))
        .then(|| (fraction, source.offset(displacement.scale(fraction))))
}

fn same_support_plane(left: PlaneFrame, right: PlaneFrame) -> bool {
    left.outward_normal.dot(right.outward_normal) >= 1.0 - SLAB_PARALLEL_COSINE_TOLERANCE
        && right
            .origin
            .delta_from(left.origin)
            .dot(left.outward_normal)
            .abs()
            <= 4.0 * RAY_EPS
}

/// Necessary angular-support test for a planar `T-R-T` stationary path.
///
/// Air-to-glass Snell transmission confines the internal incident direction to
/// a cone of half-angle `theta` about the inward entry normal, with
/// `sin(theta) = 1 / eta`. Specular reflection is an orthogonal map, so it maps
/// that cone to an equal cone about the reflected entry axis. A subsequent
/// glass-to-air transmission must lie within the equal critical cone about the
/// outward exit normal. If those cones are strictly disjoint, or the entry cone
/// cannot point toward the reflection plane, no finite-face Fermat solution can
/// exist. The comparison guard deliberately fails open at either boundary.
fn reflected_manifold_cones_may_connect(
    entry_outward_normal: Vec3,
    reflection_outward_normal: Vec3,
    exit_outward_normal: Vec3,
    eta_glass: f64,
) -> bool {
    if !finite_unit_direction(entry_outward_normal)
        || !finite_unit_direction(reflection_outward_normal)
        || !finite_unit_direction(exit_outward_normal)
        || !eta_glass.is_finite()
        || eta_glass < 1.0
    {
        // This is only an optional impossibility cull. Retain the solver's
        // existing validation and refusal behavior for malformed inputs.
        return true;
    }

    let inverse_eta = eta_glass.recip();
    let comparison_guard = SLAB_PARALLEL_COSINE_TOLERANCE
        + 32.0 * f64::EPSILON * (1.0 + eta_glass.abs() + inverse_eta.abs());
    let entry_axis = entry_outward_normal.scale(-1.0);

    // C(entry_axis, theta) contains a direction that can hit the reflection
    // plane only if entry_axis . n_r >= -sin(theta). Equality is tangential;
    // retain it conservatively instead of making a rounding-sensitive cull.
    if entry_axis.dot(reflection_outward_normal) + comparison_guard < -inverse_eta {
        return false;
    }

    let reflected_entry_axis = vec_add(
        reflection_outward_normal.scale(-2.0 * entry_axis.dot(reflection_outward_normal)),
        entry_axis,
    );
    // Equal cones intersect only if their axes differ by at most 2*theta.
    // cos(2*theta) = 1 - 2*sin(theta)^2 avoids inverse trigonometry entirely.
    let minimum_axis_cosine = 1.0 - 2.0 * inverse_eta * inverse_eta;
    reflected_entry_axis.dot(exit_outward_normal) + comparison_guard >= minimum_axis_cosine
}

fn point_matches(actual: Point3, expected: Point3, scale: f64) -> bool {
    actual.delta_from(expected).norm()
        <= 4.0 * RAY_EPS + SLAB_CONNECTION_REL_TOLERANCE * scale.max(RAY_EPS)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn trace_planar_manifold_direct_lanes(
    scene: &Scene,
    cx: &Cx<'_>,
    ray_time: Option<&PathTime>,
    source_point: Point3,
    source_geometric_normal: Vec3,
    source_boundary_origin: Option<BoundaryOrigin>,
    boundary: PlanarManifoldBoundary,
    direct: PreparedDirectLight,
    wavelength_nm: f64,
) -> Result<Vec<SlabDirectLane>, TracerError> {
    match direct.target {
        DirectLightTarget::Rectangle { .. } => trace_planar_manifold_rectangle_direct_lanes(
            scene,
            cx,
            ray_time,
            source_point,
            source_geometric_normal,
            source_boundary_origin,
            boundary,
            direct,
            wavelength_nm,
        ),
        DirectLightTarget::Environment => trace_planar_manifold_environment_direct_lanes(
            scene,
            cx,
            ray_time,
            source_point,
            source_geometric_normal,
            source_boundary_origin,
            boundary,
            direct,
            wavelength_nm,
        ),
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn trace_planar_manifold_rectangle_direct_lanes(
    scene: &Scene,
    cx: &Cx<'_>,
    ray_time: Option<&PathTime>,
    source_point: Point3,
    source_geometric_normal: Vec3,
    source_boundary_origin: Option<BoundaryOrigin>,
    boundary: PlanarManifoldBoundary,
    direct: PreparedDirectLight,
    wavelength_nm: f64,
) -> Result<Vec<SlabDirectLane>, TracerError> {
    let DirectLightTarget::Rectangle {
        primitive_index: light_primitive,
        distance_m,
        point: target_point,
        normal: light_normal,
    } = direct.target
    else {
        return Ok(Vec::new());
    };
    let Some((geometry, transform)) =
        placed_instanced_geometry(scene, boundary.boundary_primitive, ray_time)
    else {
        return Ok(Vec::new());
    };
    let SharedGeometry::Mesh(mesh) = geometry else {
        return Ok(Vec::new());
    };
    let Some(entry_plane) = world_triangle_plane(&mesh, transform, boundary.entry_triangle_index)
    else {
        return Ok(Vec::new());
    };
    let source_to_target = target_point.delta_from(source_point);
    let source_target_scale = source_to_target.norm();
    let straight_light_cosine = light_normal.dot(direct.direction).abs();
    let area_pdf = direct.pdf_solid_angle * straight_light_cosine / (distance_m * distance_m);
    if !area_pdf.is_finite() || area_pdf <= 0.0 {
        return Ok(Vec::new());
    }
    let eta_glass = boundary.glass.ior().eval(wavelength_nm)?;
    let light_tangent = basis_all_sphere(light_normal).0;
    let light_bitangent = cross(light_normal, light_tangent);
    let first_ray = Ray {
        origin: boundary_ray_origin(source_point, source_geometric_normal, direct.direction, source_boundary_origin)?,
        dir: direct.direction,
    };
    let Some(first_hit) = intersect(scene, cx, &first_ray, ray_time)? else {
        return Ok(Vec::new());
    };
    if first_hit.primitive_index != boundary.boundary_primitive {
        return Ok(Vec::new());
    }
    let entry_seed = first_hit.hit.point;
    let entry_fraction = entry_seed.delta_from(source_point).norm() / source_target_scale;

    let mut admitted: Vec<(f64, SlabDirectLane)> = Vec::new();
    for triangle_index in 0..mesh.triangles.len() {
        cx.checkpoint()?;
        let Some(exit_plane) = world_triangle_plane(&mesh, transform, triangle_index as u32) else {
            continue;
        };
        if same_support_plane(entry_plane, exit_plane)
            || target_point
                .delta_from(exit_plane.origin)
                .dot(exit_plane.outward_normal)
                <= 0.0
        {
            continue;
        }
        let Some((exit_fraction, exit_seed)) =
            straight_plane_seed(source_point, target_point, exit_plane)
        else {
            continue;
        };
        if exit_fraction <= entry_fraction {
            continue;
        }
        let Some(connection) = solve_two_planar_interfaces(
            source_point,
            target_point,
            entry_plane,
            exit_plane,
            eta_glass,
            entry_seed,
            exit_seed,
        ) else {
            continue;
        };
        let Some(area_jacobian) = target_area_per_source_solid_angle(
            source_point,
            target_point,
            entry_plane,
            exit_plane,
            eta_glass,
            connection,
            light_tangent,
            light_bitangent,
        ) else {
            continue;
        };
        let nee_pdf_solid_angle = area_pdf * area_jacobian;
        if !nee_pdf_solid_angle.is_finite() || nee_pdf_solid_angle <= 0.0 {
            continue;
        }

        let entry_ray = Ray {
            origin: boundary_ray_origin(source_point, source_geometric_normal, connection.incident_direction, source_boundary_origin)?,
            dir: connection.incident_direction,
        };
        let Some(entry_hit) = intersect(scene, cx, &entry_ray, ray_time)? else {
            continue;
        };
        if entry_hit.primitive_index != boundary.boundary_primitive
            || !point_matches(
                entry_hit.hit.point,
                connection.entry_point,
                source_target_scale,
            )
        {
            continue;
        }
        let entry_frame = surface_frame(&entry_hit.hit, &entry_ray)?;
        if !entry_frame.entering {
            continue;
        }
        let SurfaceTransmission {
            direction: internal_direction,
            transmittance: entry_transmittance,
            probability: entry_transmission_probability,
        } = deterministic_surface_transmission(
                entry_frame.geometric,
                connection.incident_direction,
                1.0,
                eta_glass,
                dielectric_surface(scene, boundary.boundary_primitive)?, wavelength_nm, false,
            )?;
        if !parallel_directions(internal_direction, connection.internal_direction) {
            continue;
        }
        let internal_ray = Ray {
            origin: entry_hit.spawn_boundary_ray(
                entry_frame.geometric,
                internal_direction,
            )?,
            dir: internal_direction,
        };
        let Some(exit_hit) = intersect(scene, cx, &internal_ray, ray_time)? else {
            continue;
        };
        if exit_hit.primitive_index != boundary.boundary_primitive
            || !point_matches(
                exit_hit.hit.point,
                connection.exit_point,
                source_target_scale,
            )
        {
            continue;
        }
        let exit_frame = surface_frame(&exit_hit.hit, &internal_ray)?;
        if exit_frame.entering
            || exit_frame.geometric.dot(exit_plane.outward_normal)
                < 1.0 - SLAB_PARALLEL_COSINE_TOLERANCE
        {
            continue;
        }
        let SurfaceTransmission {
            direction: outgoing_direction,
            transmittance: exit_transmittance,
            probability: exit_transmission_probability,
        } = deterministic_surface_transmission(
            exit_frame.geometric.scale(-1.0),
            internal_direction,
            eta_glass,
            1.0,
            dielectric_surface(scene, boundary.boundary_primitive)?, wavelength_nm, true,
        )?;
        if !parallel_directions(outgoing_direction, connection.outgoing_direction) {
            continue;
        }
        let exit_ray = Ray {
            origin: exit_hit.spawn_boundary_ray(
                exit_frame.geometric,
                outgoing_direction,
            )?,
            dir: outgoing_direction,
        };
        let Some(light_hit) = intersect(scene, cx, &exit_ray, ray_time)? else {
            continue;
        };
        if light_hit.primitive_index != light_primitive
            || !point_matches(light_hit.hit.point, target_point, source_target_scale)
        {
            continue;
        }

        let internal_distance_m = exit_hit.hit.point.delta_from(entry_hit.hit.point).norm();
        let beer = medium_transmittance(Some(boundary.glass), wavelength_nm, internal_distance_m)?;
        let transmission_probability =
            entry_transmission_probability * exit_transmission_probability;
        let entry_eta_ratio = 1.0 / eta_glass;
        let entry_btdf = entry_transmittance * entry_eta_ratio * entry_eta_ratio;
        let exit_btdf = exit_transmittance * eta_glass * eta_glass;
        let radiance_transport = entry_btdf * exit_btdf * beer;
        let lane = SlabDirectLane {
            incident_direction: connection.incident_direction,
            nee_pdf_solid_angle,
            transmission_probability,
            event_probabilities: [entry_transmission_probability, exit_transmission_probability, 1.0],
            radiance_transport,
            visible: true,
            reflection_triangle_index: None,
        };
        if admitted.iter().any(|(_, existing)| {
            parallel_directions(existing.incident_direction, lane.incident_direction)
        }) {
            continue;
        }
        admitted.push((connection.optical_path_length_m, lane));
    }
    admitted.sort_by(|left, right| left.0.total_cmp(&right.0));
    Ok(admitted.into_iter().map(|(_, lane)| lane).collect())
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn trace_prepared_planar_reflected_manifold_rectangle_direct_lanes(
    scene: &Scene,
    cx: &Cx<'_>,
    ray_time: Option<&PathTime>,
    source_point: Point3,
    source_geometric_normal: Vec3,
    source_boundary_origin: Option<BoundaryOrigin>,
    boundary: PlanarManifoldBoundary,
    planes: &[PreparedReflectedManifoldPlane],
    direct: PreparedDirectLight,
    wavelength_nm: f64,
) -> Result<Vec<SlabDirectLane>, TracerError> {
    let DirectLightTarget::Rectangle {
        primitive_index: light_primitive,
        distance_m,
        point: target_point,
        normal: light_normal,
    } = direct.target
    else {
        return Ok(Vec::new());
    };
    let Some(entry) = planes
        .iter()
        .find(|plane| plane.0 == boundary.entry_triangle_index)
    else {
        return Ok(Vec::new());
    };
    let entry_plane = entry.1;
    let source_target_scale = target_point.delta_from(source_point).norm();
    let straight_light_cosine = light_normal.dot(direct.direction).abs();
    let area_pdf = direct.pdf_solid_angle * straight_light_cosine / (distance_m * distance_m);
    if !area_pdf.is_finite() || area_pdf <= 0.0 {
        return Ok(Vec::new());
    }
    let eta_glass = boundary.glass.ior().eval(wavelength_nm)?;
    let light_tangent = basis_all_sphere(light_normal).0;
    let light_bitangent = cross(light_normal, light_tangent);
    let mut admitted: Vec<(f64, SlabDirectLane)> = Vec::new();
    for &(reflection_triangle, reflection_plane, reflection_seed, _) in planes {
        if same_support_plane(entry_plane, reflection_plane) {
            continue;
        }
        for &(_, exit_plane, _, exit_seed) in planes {
            cx.checkpoint()?;
            if same_support_plane(reflection_plane, exit_plane)
                || target_point
                    .delta_from(exit_plane.origin)
                    .dot(exit_plane.outward_normal)
                    <= 0.0
                || !reflected_manifold_cones_may_connect(
                    entry_plane.outward_normal,
                    reflection_plane.outward_normal,
                    exit_plane.outward_normal,
                    eta_glass,
                )
            {
                continue;
            }
            let Some(connection) = solve_three_planar_interfaces_one_reflection(
                source_point,
                target_point,
                entry_plane,
                reflection_plane,
                exit_plane,
                eta_glass,
                entry.2,
                reflection_seed,
                exit_seed,
            ) else {
                continue;
            };
            let Some(area_jacobian) = reflected_target_area_per_source_solid_angle(
                source_point,
                target_point,
                entry_plane,
                reflection_plane,
                exit_plane,
                eta_glass,
                connection,
                light_tangent,
                light_bitangent,
            ) else {
                continue;
            };
            let nee_pdf_solid_angle = area_pdf * area_jacobian;
            if !nee_pdf_solid_angle.is_finite() || nee_pdf_solid_angle <= 0.0 {
                continue;
            }

            let entry_ray = Ray {
                origin: boundary_ray_origin(source_point, source_geometric_normal, connection.incident_direction, source_boundary_origin)?,
                dir: connection.incident_direction,
            };
            let Some(entry_hit) = intersect(scene, cx, &entry_ray, ray_time)? else {
                continue;
            };
            if entry_hit.primitive_index != boundary.boundary_primitive
                || !point_matches(
                    entry_hit.hit.point,
                    connection.entry_point,
                    source_target_scale,
                )
            {
                continue;
            }
            let entry_frame = surface_frame(&entry_hit.hit, &entry_ray)?;
            let SurfaceTransmission {
                direction: internal_incident,
                transmittance: entry_transmittance,
                probability: entry_transmission_probability,
            } = deterministic_surface_transmission(
                entry_frame.geometric,
                connection.incident_direction,
                1.0,
                eta_glass,
                dielectric_surface(scene, boundary.boundary_primitive)?, wavelength_nm, false,
            )?;
            if !entry_frame.entering
                || !parallel_directions(internal_incident, connection.internal_incident_direction)
            {
                continue;
            }
            let reflection_ray = Ray {
                origin: entry_hit.spawn_boundary_ray(
                    entry_frame.geometric,
                    internal_incident,
                )?,
                dir: internal_incident,
            };
            let Some(reflection_hit) = intersect(scene, cx, &reflection_ray, ray_time)? else {
                continue;
            };
            if reflection_hit.primitive_index != boundary.boundary_primitive
                || !point_matches(
                    reflection_hit.hit.point,
                    connection.reflection_point,
                    source_target_scale,
                )
            {
                continue;
            }
            let reflection_frame = surface_frame(&reflection_hit.hit, &reflection_ray)?;
            if reflection_frame.entering
                || reflection_frame
                    .geometric
                    .dot(reflection_plane.outward_normal)
                    < 1.0 - SLAB_PARALLEL_COSINE_TOLERANCE
            {
                continue;
            }
            let reflected = vec_add(
                reflection_frame
                    .geometric
                    .scale(-2.0 * internal_incident.dot(reflection_frame.geometric)),
                internal_incident,
            );
            if !parallel_directions(reflected, connection.internal_reflected_direction) {
                continue;
            }
            let reflection_fresnel = dielectric_surface(scene, boundary.boundary_primitive)?
                .interface(wavelength_nm, true)?.fresnel(
                internal_incident
                    .dot(reflection_frame.geometric)
                    .clamp(0.0, 1.0),
                eta_glass,
                1.0,
            )?;
            let exit_ray = Ray {
                origin: reflection_hit.spawn_boundary_ray(
                    reflection_frame.geometric,
                    reflected,
                )?,
                dir: reflected,
            };
            let Some(exit_hit) = intersect(scene, cx, &exit_ray, ray_time)? else {
                continue;
            };
            if exit_hit.primitive_index != boundary.boundary_primitive
                || !point_matches(
                    exit_hit.hit.point,
                    connection.exit_point,
                    source_target_scale,
                )
            {
                continue;
            }
            let exit_frame = surface_frame(&exit_hit.hit, &exit_ray)?;
            let SurfaceTransmission {
                direction: outgoing,
                transmittance: exit_transmittance,
                probability: exit_transmission_probability,
            } = deterministic_surface_transmission(
                exit_frame.geometric.scale(-1.0),
                reflected,
                eta_glass,
                1.0,
                dielectric_surface(scene, boundary.boundary_primitive)?, wavelength_nm, true,
            )?;
            if exit_frame.entering
                || exit_frame.geometric.dot(exit_plane.outward_normal)
                    < 1.0 - SLAB_PARALLEL_COSINE_TOLERANCE
                || !parallel_directions(outgoing, connection.outgoing_direction)
            {
                continue;
            }
            let light_ray = Ray {
                origin: exit_hit.spawn_boundary_ray(exit_frame.geometric, outgoing)?,
                dir: outgoing,
            };
            let Some(light_hit) = intersect(scene, cx, &light_ray, ray_time)? else {
                continue;
            };
            if light_hit.primitive_index != light_primitive
                || !point_matches(light_hit.hit.point, target_point, source_target_scale)
            {
                continue;
            }
            let internal_distance = reflection_hit
                .hit
                .point
                .delta_from(entry_hit.hit.point)
                .norm()
                + exit_hit
                    .hit
                    .point
                    .delta_from(reflection_hit.hit.point)
                    .norm();
            let beer =
                medium_transmittance(Some(boundary.glass), wavelength_nm, internal_distance)?;
            let reflection_probability = reflection_fresnel.event_probabilities()[0];
            let event_probability = entry_transmission_probability
                * reflection_probability * exit_transmission_probability;
            let radiance_transport =
                entry_transmittance * reflection_fresnel.reflectance * exit_transmittance * beer;
            let lane = SlabDirectLane {
                incident_direction: connection.incident_direction,
                nee_pdf_solid_angle,
                transmission_probability: event_probability,
                event_probabilities: [entry_transmission_probability, reflection_probability,
                    exit_transmission_probability],
                radiance_transport,
                visible: true,
                reflection_triangle_index: Some(reflection_triangle),
            };
            if admitted.iter().any(|(_, existing)| {
                parallel_directions(existing.incident_direction, lane.incident_direction)
            }) {
                continue;
            }
            admitted.push((connection.optical_path_length_m, lane));
        }
    }
    admitted.sort_by(|left, right| left.0.total_cmp(&right.0));
    Ok(admitted.into_iter().map(|(_, lane)| lane).collect())
}

#[allow(clippy::too_many_arguments)]
fn trace_planar_reflected_manifold_rectangle_direct_lanes(
    scene: &Scene,
    cx: &Cx<'_>,
    ray_time: Option<&PathTime>,
    source_point: Point3,
    source_geometric_normal: Vec3,
    source_boundary_origin: Option<BoundaryOrigin>,
    boundary: PlanarManifoldBoundary,
    direct: PreparedDirectLight,
    wavelength_nm: f64,
) -> Result<Vec<SlabDirectLane>, TracerError> {
    let DirectLightTarget::Rectangle {
        point: target_point,
        ..
    } = direct.target
    else {
        return Ok(Vec::new());
    };
    let Some(prepared) =
        prepare_reflected_manifold_boundary(scene, ray_time, source_point, target_point, boundary)
    else {
        return Ok(Vec::new());
    };
    trace_prepared_planar_reflected_manifold_rectangle_direct_lanes(
        scene,
        cx,
        ray_time,
        source_point,
        source_geometric_normal,
        source_boundary_origin,
        boundary,
        &prepared.1,
        direct,
        wavelength_nm,
    )
}

fn append_unique_reflected_lanes(admitted: &mut Vec<SlabDirectLane>, lanes: Vec<SlabDirectLane>) {
    for lane in lanes {
        if !admitted.iter().any(|existing| {
            parallel_directions(existing.incident_direction, lane.incident_direction)
        }) {
            admitted.push(lane);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn trace_prepared_reflected_manifold_rectangle_direct_lanes(
    scene: &Scene,
    cx: &Cx<'_>,
    ray_time: Option<&PathTime>,
    source_point: Point3,
    source_geometric_normal: Vec3,
    source_boundary_origin: Option<BoundaryOrigin>,
    prepared: Option<&[PreparedReflectedManifoldPrimitive]>,
    direct: PreparedDirectLight,
    wavelength_nm: f64,
) -> Result<Vec<SlabDirectLane>, TracerError> {
    let mut admitted = Vec::new();
    if let Some(prepared) = prepared {
        for primitive in prepared {
            for &boundary in &primitive.0 {
                append_unique_reflected_lanes(
                    &mut admitted,
                    trace_prepared_planar_reflected_manifold_rectangle_direct_lanes(
                        scene,
                        cx,
                        ray_time,
                        source_point,
                        source_geometric_normal,
                        source_boundary_origin,
                        boundary,
                        &primitive.1,
                        direct,
                        wavelength_nm,
                    )?,
                );
            }
        }
    } else {
        let DirectLightTarget::Rectangle { point: target, .. } = direct.target else {
            return Ok(Vec::new());
        };
        for boundary in reflected_manifold_boundaries(scene, source_point, target, ray_time) {
            append_unique_reflected_lanes(
                &mut admitted,
                trace_planar_reflected_manifold_rectangle_direct_lanes(
                    scene,
                    cx,
                    ray_time,
                    source_point,
                    source_geometric_normal,
                    source_boundary_origin,
                    boundary,
                    direct,
                    wavelength_nm,
                )?,
            );
        }
    }
    Ok(admitted)
}

#[allow(clippy::too_many_arguments)]
fn trace_reflected_manifold_rectangle_direct_lanes(
    scene: &Scene,
    cx: &Cx<'_>,
    ray_time: Option<&PathTime>,
    source_point: Point3,
    source_geometric_normal: Vec3,
    source_boundary_origin: Option<BoundaryOrigin>,
    direct: PreparedDirectLight,
    wavelength_nm: f64,
) -> Result<Vec<SlabDirectLane>, TracerError> {
    trace_prepared_reflected_manifold_rectangle_direct_lanes(
        scene,
        cx,
        ray_time,
        source_point,
        source_geometric_normal,
        source_boundary_origin,
        None,
        direct,
        wavelength_nm,
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn trace_planar_manifold_environment_direct_lanes(
    scene: &Scene,
    cx: &Cx<'_>,
    ray_time: Option<&PathTime>,
    source_point: Point3,
    source_geometric_normal: Vec3,
    source_boundary_origin: Option<BoundaryOrigin>,
    boundary: PlanarManifoldBoundary,
    direct: PreparedDirectLight,
    wavelength_nm: f64,
) -> Result<Vec<SlabDirectLane>, TracerError> {
    if !matches!(direct.target, DirectLightTarget::Environment)
        || !direct.pdf_solid_angle.is_finite()
        || direct.pdf_solid_angle <= 0.0
    {
        return Ok(Vec::new());
    }
    let Some((geometry, transform)) =
        placed_instanced_geometry(scene, boundary.boundary_primitive, ray_time)
    else {
        return Ok(Vec::new());
    };
    let SharedGeometry::Mesh(mesh) = geometry else {
        return Ok(Vec::new());
    };
    let Some(entry_plane) = world_triangle_plane(&mesh, transform, boundary.entry_triangle_index)
    else {
        return Ok(Vec::new());
    };
    let first_ray = Ray {
        origin: boundary_ray_origin(source_point, source_geometric_normal, direct.direction, source_boundary_origin)?,
        dir: direct.direction,
    };
    let Some(first_hit) = intersect(scene, cx, &first_ray, ray_time)? else {
        return Ok(Vec::new());
    };
    if first_hit.primitive_index != boundary.boundary_primitive {
        return Ok(Vec::new());
    }
    let eta_glass = boundary.glass.ior().eval(wavelength_nm)?;
    let mut admitted: Vec<(f64, SlabDirectLane)> = Vec::new();
    for triangle_index in 0..mesh.triangles.len() {
        cx.checkpoint()?;
        let Some(exit_plane) = world_triangle_plane(&mesh, transform, triangle_index as u32) else {
            continue;
        };
        if same_support_plane(entry_plane, exit_plane)
            || direct.direction.dot(exit_plane.outward_normal) <= 0.0
        {
            continue;
        }
        let Some(connection) = planar_manifold_connection_to_environment(
            source_point,
            entry_plane,
            exit_plane,
            direct.direction,
            eta_glass,
        ) else {
            continue;
        };
        let nee_pdf_solid_angle =
            direct.pdf_solid_angle * connection.target_solid_angle_per_source_solid_angle;
        if !nee_pdf_solid_angle.is_finite() || nee_pdf_solid_angle <= 0.0 {
            continue;
        }

        let entry_ray = Ray {
            origin: boundary_ray_origin(source_point, source_geometric_normal, connection.incident_direction, source_boundary_origin)?,
            dir: connection.incident_direction,
        };
        let Some(entry_hit) = intersect(scene, cx, &entry_ray, ray_time)? else {
            continue;
        };
        let connection_scale = connection.exit_point.delta_from(source_point).norm();
        if entry_hit.primitive_index != boundary.boundary_primitive
            || !point_matches(
                entry_hit.hit.point,
                connection.entry_point,
                connection_scale,
            )
        {
            continue;
        }
        let entry_frame = surface_frame(&entry_hit.hit, &entry_ray)?;
        if !entry_frame.entering {
            continue;
        }
        let SurfaceTransmission {
            direction: internal_direction,
            transmittance: entry_transmittance,
            probability: entry_transmission_probability,
        } = deterministic_surface_transmission(
                entry_frame.geometric,
                connection.incident_direction,
                1.0,
                eta_glass,
                dielectric_surface(scene, boundary.boundary_primitive)?, wavelength_nm, false,
            )?;
        if !parallel_directions(internal_direction, connection.internal_direction) {
            continue;
        }
        let internal_ray = Ray {
            origin: entry_hit.spawn_boundary_ray(
                entry_frame.geometric,
                internal_direction,
            )?,
            dir: internal_direction,
        };
        let Some(exit_hit) = intersect(scene, cx, &internal_ray, ray_time)? else {
            continue;
        };
        if exit_hit.primitive_index != boundary.boundary_primitive
            || !point_matches(exit_hit.hit.point, connection.exit_point, connection_scale)
        {
            continue;
        }
        let exit_frame = surface_frame(&exit_hit.hit, &internal_ray)?;
        if exit_frame.entering
            || exit_frame.geometric.dot(exit_plane.outward_normal)
                < 1.0 - SLAB_PARALLEL_COSINE_TOLERANCE
        {
            continue;
        }
        let SurfaceTransmission {
            direction: outgoing_direction,
            transmittance: exit_transmittance,
            probability: exit_transmission_probability,
        } = deterministic_surface_transmission(
            exit_frame.geometric.scale(-1.0),
            internal_direction,
            eta_glass,
            1.0,
            dielectric_surface(scene, boundary.boundary_primitive)?, wavelength_nm, true,
        )?;
        if !parallel_directions(outgoing_direction, direct.direction) {
            continue;
        }
        let exit_ray = Ray {
            origin: exit_hit.spawn_boundary_ray(
                exit_frame.geometric,
                outgoing_direction,
            )?,
            dir: outgoing_direction,
        };
        if intersect(scene, cx, &exit_ray, ray_time)?.is_some() {
            continue;
        }

        let internal_distance_m = exit_hit.hit.point.delta_from(entry_hit.hit.point).norm();
        let beer = medium_transmittance(Some(boundary.glass), wavelength_nm, internal_distance_m)?;
        let transmission_probability =
            entry_transmission_probability * exit_transmission_probability;
        let entry_eta_ratio = 1.0 / eta_glass;
        let entry_btdf = entry_transmittance * entry_eta_ratio * entry_eta_ratio;
        let exit_btdf = exit_transmittance * eta_glass * eta_glass;
        let radiance_transport = entry_btdf * exit_btdf * beer;
        let lane = SlabDirectLane {
            incident_direction: connection.incident_direction,
            nee_pdf_solid_angle,
            transmission_probability,
            event_probabilities: [entry_transmission_probability, exit_transmission_probability, 1.0],
            radiance_transport,
            visible: true,
            reflection_triangle_index: None,
        };
        if admitted.iter().any(|(_, existing)| {
            parallel_directions(existing.incident_direction, lane.incident_direction)
        }) {
            continue;
        }
        admitted.push((internal_distance_m, lane));
    }
    admitted.sort_by(|left, right| left.0.total_cmp(&right.0));
    Ok(admitted.into_iter().map(|(_, lane)| lane).collect())
}

#[allow(clippy::too_many_arguments)]
fn previous_after_dielectric_sample(
    scene: &Scene,
    cx: &Cx<'_>,
    ray_time: Option<&PathTime>,
    previous: Option<PreviousBsdf>,
    previous_origin: Point3,
    medium_stack: &MediumStack,
    boundary_primitive: usize,
    glass: DielectricGlass,
    surface: DielectricSurface,
    frame: SurfaceFrame,
    intersection: SceneIntersection,
    incident_ray: Ray,
    sampled_direction: Vec3,
    sampled_event: DielectricEvent,
    sampled_event_is_forced: bool,
    sampled_pdf: f64,
    sampled_delta: bool,
    wavelength_nm: f64,
) -> Result<PreviousBsdf, TracerError> {
    let SceneIntersection { hit, instance_hit, .. } = intersection;
    let boundary = boundary_media(boundary_primitive, &glass, frame.entering, medium_stack)?;
    let mut next = PreviousBsdf {
        #[cfg(feature = "volumes")]
        volume_emission_competitor: false,
        pdf: if sampled_delta {
            DirectionalPdfPair::delta()
        } else {
            let reverse_pdf = reverse_dielectric_pdf(
                frame.oriented,
                incident_ray.dir.scale(-1.0),
                sampled_direction,
                surface,
                boundary,
                wavelength_nm,
            )?;
            DirectionalPdfPair::continuous(sampled_pdf, reverse_pdf)
                .ok_or(TracerError::InvalidInput)?
        },
        opaque_source_geometric_normal: None,
        source_boundary_origin: None,
        smooth_slab: None,
    };
    if surface.is_delta()
        && sampled_event == DielectricEvent::Reflection
        && !frame.entering
        && medium_stack.len() == 1
        && let Some(entry) = previous.and_then(|value| match value.smooth_slab {
            Some(SmoothSlabPath::Entered(entry)) => Some(PlanarManifoldEntry {
                source_origin: entry.source_origin,
                source_geometric_normal: entry.source_geometric_normal,
                source_boundary_origin: entry.source_boundary_origin,
                source_direction: entry.source_direction,
                source_pdf_solid_angle: entry.source_pdf_solid_angle,
                boundary_primitive: entry.slab.boundary_primitive,
                glass: entry.slab.glass,
                entry_event_probability: entry.entry_event_probability,
            }),
            Some(SmoothSlabPath::ManifoldEntered(entry)) => Some(entry),
            _ => None,
        })
        && entry.boundary_primitive == boundary_primitive
        && entry.glass == glass
    {
        let actual_reflection_triangle_index = match instance_hit {
            Some(InstanceHit {
                surface_feature: InstanceSurfaceFeature::MeshTriangle { triangle_index, .. },
                ..
            }) => triangle_index,
            _ => return Ok(next),
        };
        let Some((geometry, transform)) =
            placed_instanced_geometry(scene, boundary_primitive, ray_time)
        else {
            return Ok(next);
        };
        let SharedGeometry::Mesh(mesh) = geometry else {
            return Ok(next);
        };
        let Some(reflection_triangle_index) = canonical_support_plane_triangle_index(
            &mesh,
            transform,
            actual_reflection_triangle_index,
        ) else {
            return Ok(next);
        };
        let eta_glass = glass.ior().eval(wavelength_nm)?;
        let reflection_probability = if sampled_event_is_forced { 1.0 } else {
            surface.interface(wavelength_nm, true)?.fresnel(
                incident_ray.dir.dot(frame.geometric).clamp(0.0, 1.0),
                eta_glass,
                1.0,
            )?.event_probabilities()[0]
        };
        next.smooth_slab = Some(SmoothSlabPath::ManifoldReflected(PlanarManifoldReflected {
            source_origin: entry.source_origin,
            source_geometric_normal: entry.source_geometric_normal,
            source_boundary_origin: entry.source_boundary_origin,
            source_direction: entry.source_direction,
            source_pdf_solid_angle: entry.source_pdf_solid_angle,
            boundary_primitive,
            glass,
            reflection_triangle_index,
            entry_reflection_probability: entry.entry_event_probability * reflection_probability,
        }));
        return Ok(next);
    }
    if !surface.is_delta() || sampled_event != DielectricEvent::Transmission {
        return Ok(next);
    }
    let eta_i = medium_ior(boundary.incident, wavelength_nm)?;
    let eta_t = medium_ior(boundary.transmitted, wavelength_nm)?;
    let transmission_probability = if sampled_event_is_forced { 1.0 } else {
        deterministic_surface_transmission(frame.oriented, incident_ray.dir, eta_i, eta_t,
            &surface, wavelength_nm, !frame.entering)?.probability
    };

    if frame.entering && medium_stack.len() == 0 {
        let Some(source) = previous.filter(|source| {
            source.opaque_source_geometric_normal.is_some()
                && !source.pdf.is_delta()
                && source.smooth_slab.is_none()
        }) else {
            return Ok(next);
        };
        let first_hit = intersection;
        let source_geometric_normal = source
            .opaque_source_geometric_normal
            .ok_or(TracerError::InvalidInput)?;
        next.smooth_slab =
            match discover_parallel_slab(scene, cx, &incident_ray, first_hit, ray_time) {
                Ok(slab) => Some(SmoothSlabPath::Entered(SmoothSlabEntry {
                    source_origin: previous_origin,
                    source_geometric_normal,
                    source_boundary_origin: source.source_boundary_origin,
                    source_direction: incident_ray.dir,
                    source_pdf_solid_angle: source.pdf.forward_solid_angle(),
                    slab,
                    entry_event_probability: if sampled_event_is_forced {
                        1.0
                    } else {
                        transmission_probability
                    },
                })),
                Err(TracerError::UnsupportedSlabNee { .. }) => {
                    match discover_planar_manifold_boundary(
                        scene,
                        &incident_ray,
                        first_hit,
                        ray_time,
                    ) {
                        Ok(boundary) => {
                            Some(SmoothSlabPath::ManifoldEntered(PlanarManifoldEntry {
                                source_origin: previous_origin,
                                source_geometric_normal,
                                source_boundary_origin: source.source_boundary_origin,
                                source_direction: incident_ray.dir,
                                source_pdf_solid_angle: source.pdf.forward_solid_angle(),
                                boundary_primitive: boundary.boundary_primitive,
                                glass: boundary.glass,
                                entry_event_probability: if sampled_event_is_forced {
                                    1.0
                                } else {
                                    transmission_probability
                                },
                            }))
                        }
                        // Optional NEE support never restricts the ordinary random
                        // walk. A non-admitted solid simply has no competitor.
                        Err(TracerError::UnsupportedSlabNee { .. }) => None,
                        Err(error) => return Err(error),
                    }
                }
                Err(error) => return Err(error),
            };
        return Ok(next);
    }

    if !frame.entering
        && medium_stack.len() == 1
        && let Some(reflected) = previous.and_then(|value| match value.smooth_slab {
            Some(SmoothSlabPath::ManifoldReflected(path)) => Some(path),
            _ => None,
        })
        && reflected.boundary_primitive == boundary_primitive
        && reflected.glass == glass
    {
        next.smooth_slab = Some(SmoothSlabPath::ReflectedManifoldExited(
            PlanarReflectedManifoldExit {
                source_origin: reflected.source_origin,
                source_geometric_normal: reflected.source_geometric_normal,
                source_boundary_origin: reflected.source_boundary_origin,
                source_direction: reflected.source_direction,
                source_pdf_solid_angle: reflected.source_pdf_solid_angle,
                boundary_primitive,
                glass,
                reflection_triangle_index: reflected.reflection_triangle_index,
                event_probability: reflected.entry_reflection_probability
                    * transmission_probability,
            },
        ));
    }
    if !frame.entering
        && medium_stack.len() == 1
        && let Some(SmoothSlabPath::Entered(entry)) = previous.and_then(|value| value.smooth_slab)
        && entry.slab.boundary_primitive == boundary_primitive
        && entry.slab.glass == glass
        && frame.geometric.dot(entry.slab.axis) >= 1.0 - SLAB_PARALLEL_COSINE_TOLERANCE
        && parallel_directions(sampled_direction, entry.source_direction)
    {
        require_instanced_mesh_face_witness(
            scene,
            intersection,
            "sampled slab exit lacks an instanced triangle-mesh face witness",
            "sampled slab exit lacks admitted thin-axis support",
        )?;
        let observed_thickness = hit
            .point
            .delta_from(entry.slab.entry_reference)
            .dot(entry.slab.axis);
        if (observed_thickness - entry.slab.thickness_m).abs()
            <= SLAB_CONNECTION_REL_TOLERANCE * entry.slab.thickness_m.max(RAY_EPS)
        {
            next.smooth_slab = Some(SmoothSlabPath::Exited(SmoothSlabExit {
                source_origin: entry.source_origin,
                source_geometric_normal: entry.source_geometric_normal,
                source_boundary_origin: entry.source_boundary_origin,
                source_direction: entry.source_direction,
                source_pdf_solid_angle: entry.source_pdf_solid_angle,
                slab: entry.slab,
                transmission_probability: entry.entry_event_probability * transmission_probability,
            }));
        }
    }
    if !frame.entering
        && medium_stack.len() == 1
        && next.smooth_slab.is_none()
        && let Some(SmoothSlabPath::Entered(entry)) = previous.and_then(|value| value.smooth_slab)
        && entry.slab.boundary_primitive == boundary_primitive
        && entry.slab.glass == glass
    {
        // A random path can enter through the broad face used by the analytic
        // slab specialization yet leave through a bevel. Preserve that path as
        // a generic finite-face candidate so reverse MIS replays the same
        // per-wavelength slab-refusal fallback as forward NEE.
        next.smooth_slab = Some(SmoothSlabPath::ManifoldExited(PlanarManifoldExit {
            source_origin: entry.source_origin,
            source_geometric_normal: entry.source_geometric_normal,
            source_boundary_origin: entry.source_boundary_origin,
            source_direction: entry.source_direction,
            source_pdf_solid_angle: entry.source_pdf_solid_angle,
            boundary_primitive,
            glass,
            transmission_probability: entry.entry_event_probability * transmission_probability,
        }));
    }
    if !frame.entering
        && medium_stack.len() == 1
        && let Some(SmoothSlabPath::ManifoldEntered(entry)) =
            previous.and_then(|value| value.smooth_slab)
        && entry.boundary_primitive == boundary_primitive
        && entry.glass == glass
    {
        next.smooth_slab = Some(SmoothSlabPath::ManifoldExited(PlanarManifoldExit {
            source_origin: entry.source_origin,
            source_geometric_normal: entry.source_geometric_normal,
            source_boundary_origin: entry.source_boundary_origin,
            source_direction: entry.source_direction,
            source_pdf_solid_angle: entry.source_pdf_solid_angle,
            boundary_primitive,
            glass,
            transmission_probability: entry.entry_event_probability * transmission_probability,
        }));
    }
    Ok(next)
}

fn reverse_dielectric_pdf(
    normal: Vec3,
    wo: Vec3,
    wi: Vec3,
    surface: DielectricSurface,
    boundary: BoundaryMedia,
    wavelength_nm: f64,
) -> Result<f64, TracerError> {
    let Some(alpha) = surface.roughness_alpha() else {
        return Ok(0.0);
    };
    let eta_i = medium_ior(boundary.incident, wavelength_nm)?;
    let eta_t = medium_ior(boundary.transmitted, wavelength_nm)?;
    let reflection = normal.dot(wi) > 0.0;
    let evaluation = if reflection {
        surface.interface(wavelength_nm, boundary.coating_reversed())?
            .evaluate_rough(normal, wi, wo, eta_i, eta_t, alpha)?
    } else {
        // Reversing a transmitted edge changes both the incident half-space
        // and the oriented normal. The directions remain surface-to-vertex
        // vectors, so they are swapped without negation.
        surface.interface(wavelength_nm, !boundary.coating_reversed())?
            .evaluate_rough(normal.scale(-1.0), wi, wo, eta_t, eta_i, alpha)?
    };
    Ok(evaluation.pdf)
}

fn same_local_parallel_face_pair(left: ParallelSlab, right: ParallelSlab) -> bool {
    if left.boundary_primitive != right.boundary_primitive
        || left.glass != right.glass
        || !parallel_directions(left.axis, right.axis)
    {
        return false;
    }
    let scale = left
        .thickness_m
        .abs()
        .max(right.thickness_m.abs())
        .max(RAY_EPS);
    let tolerance = 4.0 * RAY_EPS + SLAB_CONNECTION_REL_TOLERANCE * scale;
    (left.thickness_m - right.thickness_m).abs() <= tolerance
        && right
            .entry_reference
            .delta_from(left.entry_reference)
            .dot(left.axis)
            .abs()
            <= tolerance
        && right
            .exit_reference
            .delta_from(left.exit_reference)
            .dot(left.axis)
            .abs()
            <= tolerance
}

/// Replay the exact straight shadow-ray eligibility test performed before the
/// forward slab-NEE branch. A completed BSDF slab path has no competing NEE
/// density when that ray misses the slab or first meets any other primitive.
/// If it first meets the same dielectric primitive, its local planar face pair
/// must still admit before the forward technique has a nonzero density. A
/// refusal therefore removes the competing NEE proposal instead of invalidating
/// the completed BSDF path.
fn replay_forward_slab_eligibility(
    scene: &Scene,
    cx: &Cx<'_>,
    ray_time: Option<&PathTime>,
    slab_path: SmoothSlabExit,
    straight_direction: Vec3,
) -> Result<Option<ParallelSlab>, TracerError> {
    let source_normal = slab_path.source_geometric_normal;
    let source_normal_norm = source_normal.norm();
    if !source_normal.x.is_finite()
        || !source_normal.y.is_finite()
        || !source_normal.z.is_finite()
        || !source_normal_norm.is_finite()
        || source_normal_norm <= 0.0
        || !finite_unit_direction(straight_direction)
    {
        return Err(slab_nee_refusal(
            slab_path.slab.boundary_primitive,
            "reverse slab MIS retained an invalid source frame or direction",
        ));
    }
    if slab_path.source_geometric_normal.dot(straight_direction) <= 0.0 {
        return Ok(None);
    }
    let straight_shadow = Ray {
        origin: if slab_path.source_boundary_origin.is_some() {
            boundary_ray_origin(slab_path.source_origin, slab_path.source_geometric_normal,
                straight_direction, slab_path.source_boundary_origin)?
        } else {
            slab_path.source_origin.offset(slab_path.source_geometric_normal.scale(RAY_EPS))
        },
        dir: straight_direction,
    };
    let Some(first_blocker) = intersect(scene, cx, &straight_shadow, ray_time)? else {
        return Ok(None);
    };
    if first_blocker.primitive_index != slab_path.slab.boundary_primitive {
        return Ok(None);
    }
    let replayed =
        match discover_parallel_slab(scene, cx, &straight_shadow, first_blocker, ray_time) {
            Ok(replayed) => replayed,
            Err(TracerError::UnsupportedSlabNee { .. }) => return Ok(None),
            Err(error) => return Err(error),
        };
    if !same_local_parallel_face_pair(slab_path.slab, replayed) {
        return Err(slab_nee_refusal(
            slab_path.slab.boundary_primitive,
            "forward straight shadow and BSDF path do not cross the same local planar face pair",
        ));
    }
    Ok(Some(replayed))
}

fn completed_slab_rectangle_nee_pdf(
    scene: &Scene,
    lighting: &AdmittedLighting<'_>,
    cx: &Cx<'_>,
    ray_time: Option<&PathTime>,
    slab_path: SmoothSlabExit,
    light_index: usize,
    light_point: Point3,
    wavelength_nm: f64,
) -> Result<f64, TracerError> {
    let light = scene
        .lights
        .get(light_index)
        .ok_or(TracerError::InvalidInput)?;
    let direct_pdf = lighting.rect_mixture_pdf(light_index, slab_path.source_origin, light_point);
    if direct_pdf == 0.0 {
        return Ok(0.0);
    }
    let displacement = light_point.delta_from(slab_path.source_origin);
    let distance_squared = displacement.dot(displacement);
    if !(distance_squared > 0.0 && distance_squared.is_finite()) {
        return Err(TracerError::InvalidInput);
    }
    let direct_direction = displacement.scale(1.0 / distance_squared.sqrt());
    let Some(replayed_slab) =
        replay_forward_slab_eligibility(scene, cx, ray_time, slab_path, direct_direction)?
    else {
        return Ok(0.0);
    };
    let distance_m = distance_squared.sqrt();
    let direct = PreparedDirectLight {
        direction: direct_direction,
        emission: light.emission,
        pdf_solid_angle: direct_pdf,
        target: DirectLightTarget::Rectangle {
            primitive_index: light.prim,
            distance_m,
            point: light_point,
            normal: light.normal(),
        },
    };
    let connection = match trace_parallel_slab_direct_lane(
        scene,
        cx,
        ray_time,
        slab_path.source_origin,
        slab_path.source_geometric_normal,
        slab_path.source_boundary_origin,
        replayed_slab,
        direct,
        wavelength_nm,
    ) {
        Ok(connection) => connection,
        Err(TracerError::UnsupportedSlabNee { .. }) => return Ok(0.0),
        Err(error) => return Err(error),
    };
    if !connection.visible {
        return Ok(0.0);
    }
    if !parallel_directions(connection.incident_direction, slab_path.source_direction) {
        return Err(slab_nee_refusal(
            slab_path.slab.boundary_primitive,
            "BSDF slab path disagrees with the corresponding NEE connection",
        ));
    }
    Ok(connection.nee_pdf_solid_angle)
}

fn completed_manifold_rectangle_nee_pdf(
    scene: &Scene,
    lighting: &AdmittedLighting<'_>,
    cx: &Cx<'_>,
    ray_time: Option<&PathTime>,
    path: PlanarManifoldExit,
    light_index: usize,
    light_point: Point3,
    wavelength_nm: f64,
) -> Result<f64, TracerError> {
    let light = scene
        .lights
        .get(light_index)
        .ok_or(TracerError::InvalidInput)?;
    let direct_pdf = lighting.rect_mixture_pdf(light_index, path.source_origin, light_point);
    if direct_pdf == 0.0 {
        return Ok(0.0);
    }
    let displacement = light_point.delta_from(path.source_origin);
    let distance_squared = displacement.dot(displacement);
    if !(distance_squared > 0.0 && distance_squared.is_finite()) {
        return Err(TracerError::InvalidInput);
    }
    let distance_m = distance_squared.sqrt();
    let direction = displacement.scale(1.0 / distance_m);
    if path.source_geometric_normal.dot(direction) <= 0.0 {
        return Ok(0.0);
    }
    let shadow = Ray {
        origin: if path.source_boundary_origin.is_some() {
            boundary_ray_origin(path.source_origin, path.source_geometric_normal,
                direction, path.source_boundary_origin)?
        } else {
            path.source_origin.offset(path.source_geometric_normal.scale(RAY_EPS))
        },
        dir: direction,
    };
    let Some(first_blocker) = intersect(scene, cx, &shadow, ray_time)? else {
        return Ok(0.0);
    };
    if first_blocker.primitive_index != path.boundary_primitive {
        return Ok(0.0);
    }
    let replayed_slab = match discover_parallel_slab(scene, cx, &shadow, first_blocker, ray_time) {
        Ok(slab) => Some(slab),
        Err(TracerError::UnsupportedSlabNee { .. }) => None,
        Err(error) => return Err(error),
    };
    let boundary = match discover_planar_manifold_boundary(scene, &shadow, first_blocker, ray_time)
    {
        Ok(boundary) if boundary.glass == path.glass => boundary,
        Ok(_) | Err(TracerError::UnsupportedSlabNee { .. }) => return Ok(0.0),
        Err(error) => return Err(error),
    };
    let direct = PreparedDirectLight {
        direction,
        emission: light.emission,
        pdf_solid_angle: direct_pdf,
        target: DirectLightTarget::Rectangle {
            primitive_index: light.prim,
            distance_m,
            point: light_point,
            normal: light.normal(),
        },
    };
    if let Some(slab) = replayed_slab {
        match trace_parallel_slab_direct_lane(
            scene,
            cx,
            ray_time,
            path.source_origin,
            path.source_geometric_normal,
            path.source_boundary_origin,
            slab,
            direct,
            wavelength_nm,
        ) {
            // Forward selection prefers the analytic slab only when its actual
            // wavelength-specific finite-face connection exists. Merely
            // admitting the straight probe is insufficient because refraction
            // can leave that face through a bevel.
            Ok(_) => return Ok(0.0),
            Err(TracerError::UnsupportedSlabNee { .. }) => {}
            Err(error) => return Err(error),
        }
    }
    let connections = trace_planar_manifold_direct_lanes(
        scene,
        cx,
        ray_time,
        path.source_origin,
        path.source_geometric_normal,
        path.source_boundary_origin,
        boundary,
        direct,
        wavelength_nm,
    )?;
    let mut matching_pdf = None;
    for connection in connections {
        if parallel_directions(connection.incident_direction, path.source_direction) {
            if matching_pdf.is_some() {
                return Err(slab_nee_refusal(
                    path.boundary_primitive,
                    "reverse manifold MIS found duplicate matching stationary paths",
                ));
            }
            matching_pdf = Some(connection.nee_pdf_solid_angle);
        }
    }
    Ok(matching_pdf.unwrap_or(0.0))
}

#[allow(clippy::too_many_arguments)]
fn completed_reflected_manifold_rectangle_nee_pdf(
    scene: &Scene,
    lighting: &AdmittedLighting<'_>,
    cx: &Cx<'_>,
    ray_time: Option<&PathTime>,
    path: PlanarReflectedManifoldExit,
    light_index: usize,
    light_point: Point3,
    wavelength_nm: f64,
) -> Result<f64, TracerError> {
    let light = scene
        .lights
        .get(light_index)
        .ok_or(TracerError::InvalidInput)?;
    let direct_pdf = lighting.rect_mixture_pdf(light_index, path.source_origin, light_point);
    if direct_pdf == 0.0 {
        return Ok(0.0);
    }
    let displacement = light_point.delta_from(path.source_origin);
    let distance_squared = displacement.dot(displacement);
    if !(distance_squared > 0.0 && distance_squared.is_finite()) {
        return Err(TracerError::InvalidInput);
    }
    let distance_m = distance_squared.sqrt();
    let direction = displacement.scale(1.0 / distance_m);
    if path.source_geometric_normal.dot(direction) <= 0.0 {
        return Ok(0.0);
    }
    let direct = PreparedDirectLight {
        direction,
        emission: light.emission,
        pdf_solid_angle: direct_pdf,
        target: DirectLightTarget::Rectangle {
            primitive_index: light.prim,
            distance_m,
            point: light_point,
            normal: light.normal(),
        },
    };
    let mut matching_pdf = None;
    for boundary in reflected_manifold_boundaries(scene, path.source_origin, light_point, ray_time)
        .into_iter()
        .filter(|boundary| {
            boundary.boundary_primitive == path.boundary_primitive && boundary.glass == path.glass
        })
    {
        for connection in trace_planar_reflected_manifold_rectangle_direct_lanes(
            scene,
            cx,
            ray_time,
            path.source_origin,
            path.source_geometric_normal,
            path.source_boundary_origin,
            boundary,
            direct,
            wavelength_nm,
        )? {
            if connection.reflection_triangle_index == Some(path.reflection_triangle_index)
                && parallel_directions(connection.incident_direction, path.source_direction)
            {
                if matching_pdf.is_some() {
                    return Err(slab_nee_refusal(
                        path.boundary_primitive,
                        "reverse reflected-manifold MIS found duplicate matching stationary paths",
                    ));
                }
                matching_pdf = Some(connection.nee_pdf_solid_angle);
            }
        }
    }
    Ok(matching_pdf.unwrap_or(0.0))
}

#[allow(clippy::too_many_arguments)]
fn completed_slab_environment_nee_pdf(
    scene: &Scene,
    cx: &Cx<'_>,
    ray_time: Option<&PathTime>,
    slab_path: SmoothSlabExit,
    direction: Vec3,
    direct_pdf: f64,
    wavelength_nm: f64,
) -> Result<f64, TracerError> {
    if !direct_pdf.is_finite() || direct_pdf <= 0.0 {
        return Ok(0.0);
    }
    let Some(replayed_slab) =
        replay_forward_slab_eligibility(scene, cx, ray_time, slab_path, direction)?
    else {
        return Ok(0.0);
    };
    let direct = PreparedDirectLight {
        direction,
        // The transport validator does not consume radiance. Retain a finite
        // placeholder so reverse MIS can replay exactly the same geometric
        // support test as the forward environment proposal.
        emission: (LiftedSpectrum { c: [0.0; 3] }, 1.0),
        pdf_solid_angle: direct_pdf,
        target: DirectLightTarget::Environment,
    };
    let connection = match trace_parallel_slab_direct_lane(
        scene,
        cx,
        ray_time,
        slab_path.source_origin,
        slab_path.source_geometric_normal,
        slab_path.source_boundary_origin,
        replayed_slab,
        direct,
        wavelength_nm,
    ) {
        Ok(connection) => connection,
        Err(TracerError::UnsupportedSlabNee { .. }) => return Ok(0.0),
        Err(error) => return Err(error),
    };
    if !connection.visible {
        return Ok(0.0);
    }
    if !parallel_directions(connection.incident_direction, slab_path.source_direction) {
        return Err(slab_nee_refusal(
            replayed_slab.boundary_primitive,
            "BSDF environment slab path disagrees with the corresponding NEE connection",
        ));
    }
    Ok(connection.nee_pdf_solid_angle)
}

#[allow(clippy::too_many_arguments)]
fn completed_manifold_environment_nee_pdf(
    scene: &Scene,
    cx: &Cx<'_>,
    ray_time: Option<&PathTime>,
    path: PlanarManifoldExit,
    direction: Vec3,
    direct_pdf: f64,
    wavelength_nm: f64,
) -> Result<f64, TracerError> {
    if !direct_pdf.is_finite()
        || direct_pdf <= 0.0
        || path.source_geometric_normal.dot(direction) <= 0.0
    {
        return Ok(0.0);
    }
    let shadow = Ray {
        origin: boundary_ray_origin(
            path.source_origin, path.source_geometric_normal, direction, path.source_boundary_origin,
        )?,
        dir: direction,
    };
    let Some(first_blocker) = intersect(scene, cx, &shadow, ray_time)? else {
        return Ok(0.0);
    };
    if first_blocker.primitive_index != path.boundary_primitive {
        return Ok(0.0);
    }
    let replayed_slab = match discover_parallel_slab(scene, cx, &shadow, first_blocker, ray_time) {
        Ok(slab) => Some(slab),
        Err(TracerError::UnsupportedSlabNee { .. }) => None,
        Err(error) => return Err(error),
    };
    let boundary = match discover_planar_manifold_boundary(scene, &shadow, first_blocker, ray_time)
    {
        Ok(boundary) if boundary.glass == path.glass => boundary,
        Ok(_) | Err(TracerError::UnsupportedSlabNee { .. }) => return Ok(0.0),
        Err(error) => return Err(error),
    };
    let direct = PreparedDirectLight {
        direction,
        emission: (LiftedSpectrum { c: [0.0; 3] }, 1.0),
        pdf_solid_angle: direct_pdf,
        target: DirectLightTarget::Environment,
    };
    if let Some(slab) = replayed_slab {
        match trace_parallel_slab_direct_lane(
            scene,
            cx,
            ray_time,
            path.source_origin,
            path.source_geometric_normal,
            path.source_boundary_origin,
            slab,
            direct,
            wavelength_nm,
        ) {
            Ok(_) => return Ok(0.0),
            Err(TracerError::UnsupportedSlabNee { .. }) => {}
            Err(error) => return Err(error),
        }
    }
    let connections = trace_planar_manifold_direct_lanes(
        scene,
        cx,
        ray_time,
        path.source_origin,
        path.source_geometric_normal,
        path.source_boundary_origin,
        boundary,
        direct,
        wavelength_nm,
    )?;
    let mut matching_pdf = None;
    for connection in connections {
        if parallel_directions(connection.incident_direction, path.source_direction) {
            if matching_pdf.is_some() {
                return Err(slab_nee_refusal(
                    path.boundary_primitive,
                    "reverse environment manifold MIS found duplicate stationary paths",
                ));
            }
            matching_pdf = Some(connection.nee_pdf_solid_angle);
        }
    }
    Ok(matching_pdf.unwrap_or(0.0))
}

fn completed_slab_mis_weight(
    strategy: DirectStrategy,
    slab_path: SmoothSlabExit,
    nee_pdf_solid_angle: f64,
) -> f64 {
    match strategy {
        DirectStrategy::BsdfOnly => 1.0,
        DirectStrategy::NeeOnly => 0.0,
        DirectStrategy::Mis => balance_heuristic(
            1,
            slab_path.source_pdf_solid_angle * slab_path.transmission_probability,
            1,
            nee_pdf_solid_angle,
        ),
        DirectStrategy::PowerMis => power_heuristic(
            1,
            slab_path.source_pdf_solid_angle * slab_path.transmission_probability,
            1,
            nee_pdf_solid_angle,
        ),
    }
}

fn completed_manifold_mis_weight(
    strategy: DirectStrategy,
    path: PlanarManifoldExit,
    nee_pdf_solid_angle: f64,
) -> f64 {
    match strategy {
        DirectStrategy::BsdfOnly => 1.0,
        DirectStrategy::NeeOnly => 0.0,
        DirectStrategy::Mis => balance_heuristic(
            1,
            path.source_pdf_solid_angle * path.transmission_probability,
            1,
            nee_pdf_solid_angle,
        ),
        DirectStrategy::PowerMis => power_heuristic(
            1,
            path.source_pdf_solid_angle * path.transmission_probability,
            1,
            nee_pdf_solid_angle,
        ),
    }
}

fn completed_reflected_manifold_mis_weight(
    strategy: DirectStrategy,
    path: PlanarReflectedManifoldExit,
    nee_pdf_solid_angle: f64,
) -> f64 {
    match strategy {
        DirectStrategy::BsdfOnly => 1.0,
        DirectStrategy::NeeOnly => 0.0,
        DirectStrategy::Mis => balance_heuristic(
            1,
            path.source_pdf_solid_angle * path.event_probability,
            1,
            nee_pdf_solid_angle,
        ),
        DirectStrategy::PowerMis => power_heuristic(
            1,
            path.source_pdf_solid_angle * path.event_probability,
            1,
            nee_pdf_solid_angle,
        ),
    }
}

fn slab_nee_mis_weight(
    strategy: DirectStrategy,
    nee_pdf_solid_angle: f64,
    source_bsdf_pdf_solid_angle: f64,
    transmission_probability: f64,
    competing_bsdf_path_is_evaluated: bool,
) -> Result<f64, TracerError> {
    match strategy {
        DirectStrategy::NeeOnly => Ok(1.0),
        DirectStrategy::BsdfOnly => Err(TracerError::InvalidInput),
        DirectStrategy::Mis | DirectStrategy::PowerMis if !competing_bsdf_path_is_evaluated => {
            Ok(1.0)
        }
        DirectStrategy::Mis => Ok(balance_heuristic(
            1,
            nee_pdf_solid_angle,
            1,
            source_bsdf_pdf_solid_angle * transmission_probability,
        )),
        DirectStrategy::PowerMis => Ok(power_heuristic(
            1,
            nee_pdf_solid_angle,
            1,
            source_bsdf_pdf_solid_angle * transmission_probability,
        )),
    }
}

fn competing_dielectric_event_probability(
    event_probabilities: [f64; 3],
    remaining_splits: u8,
) -> Result<f64, TracerError> {
    if event_probabilities.iter().any(|p| !p.is_finite() || !(0.0..=1.0).contains(p)) {
        return Err(TracerError::InvalidInput);
    }
    Ok(event_probabilities.iter().skip(remaining_splits as usize).product())
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]// one integrator, one story
fn trace_path<'scene>(
    scene: &'scene Scene,
    lighting: &SceneLighting<'_>,
    cx: &Cx<'_>,
    s: &Settings,
    kn: f64,
    pixel: u32,
    sample: u32,
    jx: f64,
    jy: f64,
    ul: f64,
    ray_time: Option<&PathTime>,
    camera_path: CameraPath<'_>,
    capture_primary: bool,
    path_sobol: Option<&Sobol>,
    resume: Option<SpectralPathState<'scene>>,
) -> Result<PathTraceSample, TracerError> {
    trace_path_with_medium(
        scene,
        lighting,
        cx,
        s,
        kn,
        pixel,
        sample,
        jx,
        jy,
        ul,
        ray_time,
        camera_path,
        capture_primary,
        path_sobol,
        resume,
        #[cfg(feature = "volumes")]
        None,
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn trace_path_with_medium<'scene>(
    scene: &'scene Scene,
    lighting: &SceneLighting<'_>,
    cx: &Cx<'_>,
    s: &Settings,
    kn: f64,
    pixel: u32,
    sample: u32,
    jx: f64,
    jy: f64,
    ul: f64,
    ray_time: Option<&PathTime>,
    camera_path: CameraPath<'_>,
    capture_primary: bool,
    path_sobol: Option<&Sobol>,
    resume: Option<SpectralPathState<'scene>>,
    #[cfg(feature = "volumes")] medium: Option<PathMedium<'_, '_>>,
) -> Result<PathTraceSample, TracerError> {
    trace_path_with_emitters(
        scene,
        lighting,
        cx,
        s,
        kn,
        pixel,
        sample,
        jx,
        jy,
        ul,
        ray_time,
        camera_path,
        capture_primary,
        path_sobol,
        resume,
        #[cfg(feature = "volumes")]
        medium,
        #[cfg(feature = "photometry")]
        None,
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn trace_path_with_emitters<'scene>(
    scene: &'scene Scene,
    lighting: &SceneLighting<'_>,
    cx: &Cx<'_>,
    s: &Settings,
    kn: f64,
    pixel: u32,
    sample: u32,
    jx: f64,
    jy: f64,
    ul: f64,
    ray_time: Option<&PathTime>,
    camera_path: CameraPath<'_>,
    capture_primary: bool,
    path_sobol: Option<&Sobol>,
    resume: Option<SpectralPathState<'scene>>,
    #[cfg(feature = "volumes")] medium: Option<PathMedium<'_, '_>>,
    #[cfg(feature = "photometry")] fixtures: Option<&photometric::FixtureLighting<'_>>,
) -> Result<PathTraceSample, TracerError> {
    trace_path_with_regions(
        scene,
        lighting,
        cx,
        s,
        kn,
        pixel,
        sample,
        jx,
        jy,
        ul,
        ray_time,
        camera_path,
        capture_primary,
        path_sobol,
        resume,
        #[cfg(feature = "volumes")]
        medium,
        #[cfg(feature = "photometry")]
        fixtures,
        #[cfg(feature = "volumes")]
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn trace_path_with_regions<'scene>(
    scene: &'scene Scene,
    lighting: &SceneLighting<'_>,
    cx: &Cx<'_>,
    s: &Settings,
    kn: f64,
    pixel: u32,
    sample: u32,
    jx: f64,
    jy: f64,
    ul: f64,
    ray_time: Option<&PathTime>,
    camera_path: CameraPath<'_>,
    capture_primary: bool,
    path_sobol: Option<&Sobol>,
    resume: Option<SpectralPathState<'scene>>,
    #[cfg(feature = "volumes")] medium: Option<PathMedium<'_, '_>>,
    #[cfg(feature = "photometry")] fixtures: Option<&photometric::FixtureLighting<'_>>,
    #[cfg(feature = "volumes")] scene_media: Option<&SceneMedia<'_, '_>>,
    mut roulette: Option<&mut robust_transport::RouletteRuntime<'_>>,
) -> Result<PathTraceSample, TracerError> {
    let legacy_light_weights = lighting.is_legacy_compatibility_path()
        && lighting.moving.is_none()
        && !lighting.has_dielectric_materials;
    // The frozen surface-only estimator predates terminal-vertex NEE weights.
    // Physical media are a new estimator and must not inherit its missing
    // energy when the final vertex has no evaluated BSDF continuation.
    #[cfg(feature = "volumes")]
    let legacy_light_weights = legacy_light_weights && medium.is_none() && scene_media.is_none();
    // Existing finite-interface NEE connectors omit physical-field segments.
    // Their reverse competitor must be disabled together with the proposal;
    // the ordinary refractive random walk retains all of those paths.
    #[cfg(feature = "volumes")]
    let allow_dielectric_connectors = medium.is_none() && scene_media.is_none();
    #[cfg(not(feature = "volumes"))]
    let allow_dielectric_connectors = true;
    // Those proposals target legacy rectangle/environment sources only.
    // Calibrated mesh emitters retain complete refractive random walks and
    // have no manifold competitor, so do not discover or track one for them.
    #[cfg(feature = "photometry")]
    let allow_dielectric_connectors = allow_dielectric_connectors && fixtures.is_none();
    let key = [(s.seed & 0xffff_ffff) as u32, (s.seed >> 32) as u32];
    let rng = PathRng {
        pixel,
        sample,
        dim: 1,
        key,
        qmc_depth: 0,
        qmc_values: [0.0; PATH_QMC_DIMENSIONS],
        qmc_valid: false,
    };
    // Hero wavelengths: one stratified draw covers the packet.
    let hero = LAMBDA_MIN + ul * (LAMBDA_MAX - LAMBDA_MIN);
    #[cfg(feature = "photometry")]
    let lambdas = if fixtures.is_some() {
        // The calibrated sources use the declared 80-bin midpoint observer.
        // Probe NEE and incoming paths must use the same spectral packet.
        photometric::wavelength_packet(ul)
    } else {
        hero_wavelength_packet::<PACKET>(hero, LAMBDA_MIN, LAMBDA_MAX)
    };
    #[cfg(not(feature = "photometry"))]
    let lambdas = hero_wavelength_packet::<PACKET>(hero, LAMBDA_MIN, LAMBDA_MAX);
    let mut diffraction_camera = None;
    // A layered camera must know the sampled source before weighting it.
    // Cache this one traversal, including an explicit miss, for the ordinary
    // first-vertex shading/AOV path below; do not trace the primary ray twice.
    let mut initial_intersection: Option<Option<SceneIntersection>> = None;
    let state = if let Some(state) = resume {
        state
    } else {
        // Camera ray. Keep the legacy branch expression-for-expression compatible;
        // the opt-in cinematic branch owns separate lens dimensions and evaluates
        // at the same absolute time already carried by animated geometry.
        let px = pixel % s.width;
        let py = pixel / s.width;
        let (w, h) = (f64::from(s.width), f64::from(s.height));
        let (ray, camera_weights) = match camera_path {
            CameraPath::Legacy => {
                let ndc_x = (2.0 * (f64::from(px) + jx) / w - 1.0)
                    * s.camera_aspect()
                    * scene.camera.half_tan;
                let ndc_y = (1.0 - 2.0 * (f64::from(py) + jy) / h) * scene.camera.half_tan;
                (
                    legacy_camera_ray(&scene.camera, ndc_x, ndc_y),
                    [1.0; PACKET],
                )
            }
            CameraPath::Cinematic { camera, exposure } => {
                let time = ray_time.ok_or(TracerError::MissingRayTime)?;
                let physical = camera.evaluate_exposure(
                    cx,
                    exposure,
                    time.interval.time_at(time.normalized),
                )?;
                let half_tan = physical.raster_vertical_half_tan();
                // Admit the complete requested raster field, independently of
                // where this pixel's jitter happened to land. PSF tails are
                // propagated afterwards and are never cut to this field limit.
                physical.admit_dispersive_raster(half_tan * s.camera_aspect(), half_tan)?;
                let x_tan = (2.0 * (f64::from(px) + jx) / w - 1.0) * s.camera_aspect() * half_tan;
                let y_tan = (1.0 - 2.0 * (f64::from(py) + jy) / h) * half_tan;
                if has_spectral_camera_geometry(&physical) {
                    // Continue each material-dependent lens ray on its own
                    // original path, with the packet measure and RNG identity.
                    // Real-lens clipping remains zero mass; the ideal phase
                    // model retains its native unit camera throughput.
                    let lens_sample = camera_lens_sample(key, pixel, sample)?;
                    let optical = spectral_camera_launches(
                        cx, &physical, [x_tan, y_tan], lens_sample, &lambdas,
                    )?;
                    let mut result = PathTraceSample {
                        xyz: [0.0; 3],
                        primary: None,
                        spectral_motion: None,
                        absolute_time_s: Some(time.interval.time_at(time.normalized)),
                        pixel_jitter: [jx, jy],
                        contribution_split: capture_primary.then_some(PathContributionSplit::ZERO),
                    };
                    for (lane, optical) in optical.into_iter().enumerate() {
                        let Some(optical) = optical else { continue };
                        if optical.weight == 0.0 {
                            continue;
                        }
                        let medium_stack = lighting.initial_media
                            .stack(scene, cx, optical.ray.origin, ray_time)?;
                        if medium_ior(
                            medium_stack.last().map(|entry| *entry.glass), lambdas[lane],
                        )? != optical.scene_phase_index {
                            return Err(if physical.sequential_lens().is_some() {
                                CameraError::SequentialLensOutsideModel
                            } else {
                                CameraError::DispersiveLensOutsideModel
                            }.into());
                        }
                        let mut throughput = [0.0; PACKET];
                        throughput[lane] = optical.weight;
                        let child = trace_path_with_regions(
                            scene, lighting, cx, s, kn, pixel, sample, jx, jy, ul,
                            ray_time, camera_path, capture_primary, path_sobol,
                            Some(SpectralPathState {
                                ray: optical.ray,
                                throughput,
                                previous_bsdf: None,
                                prev_origin: optical.ray.origin,
                                segment_origin: optical.ray.origin,
                                medium_stack,
                                rng,
                                next_depth: 0,
                                active_lane: Some(lane),
                                remaining_smooth_dielectric_splits: SMOOTH_DIELECTRIC_SPLIT_BUDGET,
                                rr_branch_tag: (lane as u32) + 1,
                            }),
                            #[cfg(feature = "volumes")]
                            medium,
                            #[cfg(feature = "photometry")]
                            fixtures,
                            #[cfg(feature = "volumes")]
                            scene_media,
                            roulette.as_deref_mut(),
                        )?;
                        add_xyz(&mut result.xyz, child.xyz);
                        if let (Some(total), Some(part)) = (
                            &mut result.contribution_split, child.contribution_split,
                        ) {
                            total.add_assign(part);
                        }
                        // AOV geometry follows the hero ray, including a
                        // genuinely clipped hero. No other colour borrows it.
                        if lane == 0 {
                            result.primary = child.primary;
                            if capture_primary && result.primary.is_some() {
                                result.spectral_motion = Some(SpectralMotionWitness {
                                    // Keep the actual lane, including photometry packets.
                                    wavelength_nm: lambdas[0],
                                    lens_sample,
                                    initial_tangent_xy: [x_tan, y_tan],
                                });
                            }
                        }
                    }
                    return Ok(result);
                }
                #[cfg(feature = "volumes")]
                if physical.has_diffraction()
                    && (medium.is_some() || scene_media.is_some())
                {
                    // A single primary depth cannot certify distributed
                    // volume emission or scattering against the phase budget.
                    return Err(CameraError::InvalidDiffraction.into());
                }
                #[cfg(feature = "photometry")]
                if physical.has_diffraction() && fixtures.is_some() {
                    return Err(CameraError::InvalidDiffraction.into());
                }
                let diffraction_sample = if physical.has_diffraction() {
                    camera_diffraction_sample(key, pixel, sample)?
                } else {
                    LensSample::CENTER
                };
                let spectral_ray = if physical.layered_diffraction().is_some() {
                    let pending = physical.sample_layered_diffraction_ray(
                        cx, x_tan, y_tan, diffraction_sample, &lambdas,
                    )?;
                    let hit = lighting.intersect_scene(scene, cx, &pending.ray(), ray_time)?;
                    initial_intersection = Some(hit);
                    pending.resolve_source(cx, hit.map(|value| value.hit.point))?
                } else {
                    physical.generate_spectral_ray_from_tangent_offsets(
                        cx,
                        x_tan,
                        y_tan,
                        camera_lens_sample(key, pixel, sample)?,
                        diffraction_sample,
                        &lambdas,
                    )?
                };
                if physical.has_diffraction() {
                    diffraction_camera = Some(physical);
                }
                (spectral_ray.ray, spectral_ray.weights)
            }
        };
        let medium_stack = lighting
            .initial_media
            .stack(scene, cx, ray.origin, ray_time)?;
        if let Some(camera) = &diffraction_camera
            && let Some(lens) = camera.dispersive_lens()
        {
            for &wavelength in &lambdas {
                let actual = medium_ior(medium_stack.last().map(|entry| *entry.glass), wavelength)?;
                lens.admit_exterior_phase_index(wavelength, actual)?;
            }
        }
        SpectralPathState {
            ray,
            throughput: camera_weights,
            previous_bsdf: None,
            prev_origin: ray.origin,
            segment_origin: ray.origin,
            medium_stack,
            rng,
            next_depth: 0,
            active_lane: None,
            remaining_smooth_dielectric_splits: SMOOTH_DIELECTRIC_SPLIT_BUDGET,
            rr_branch_tag: 0,
        }
    };
    let mut radiance = [0.0f64; PACKET];
    let mut contribution_radiance = capture_primary.then_some(PathContributionRadiance::ZERO);
    let mut resumed_xyz = [0.0; 3];
    let mut resumed_contribution_split = capture_primary.then_some(PathContributionSplit::ZERO);
    let mut primary = None;
    let mut ray = state.ray;
    let mut throughput = state.throughput;
    let mut previous_bsdf = state.previous_bsdf;
    let mut prev_origin = state.prev_origin;
    let mut segment_origin = state.segment_origin;
    let mut medium_stack = state.medium_stack;
    let mut rng = state.rng;
    let active_lane = state.active_lane;
    let remaining_smooth_dielectric_splits = state.remaining_smooth_dielectric_splits;
    let rr_branch_tag = state.rr_branch_tag;
    if let Some(rr) = roulette.as_deref_mut()
        && rr.initial_ior.is_none()
    {
        let mut init_ior = [1.0; PACKET];
        for (lane, &lambda) in lambdas.iter().enumerate() {
            init_ior[lane] = medium_ior(medium_stack.last().map(|entry| *entry.glass), lambda)?;
        }
        rr.initial_ior = Some(init_ior);
    }
    for depth in state.next_depth..s.max_depth {
        cx.checkpoint()?;
        if let Some(rr) = roulette.as_deref_mut() {
            for &w in &throughput {
                if !w.is_finite() || w < 0.0 {
                    rr.non_finite_depth = Some(depth);
                    return Err(TracerError::InvalidInput);
                }
            }
            if rr.config.is_some() && depth > 0 && throughput.iter().all(|&w| w == 0.0) {
                rr.diagnostics.zero_throughput_terminations += 1;
                break;
            }
            if let Some(cfg) = rr.config
                && depth >= cfg.min_depth()
            {
                let init_ior = rr.initial_ior.unwrap_or([1.0; PACKET]);
                let mut max_eff = 0.0_f64;
                for (lane, &lambda) in lambdas.iter().enumerate() {
                    if active_lane.is_some() && active_lane != Some(lane) {
                        continue;
                    }
                    let eta_factor = if cfg.eta_scale_compensation() {
                        let cur_n =
                            medium_ior(medium_stack.last().map(|entry| *entry.glass), lambda)?;
                        let ratio = cur_n / init_ior[lane];
                        ratio * ratio
                    } else {
                        1.0
                    };
                    let eff = throughput[lane] * eta_factor;
                    if !eff.is_finite() || eff < 0.0 {
                        rr.non_finite_depth = Some(depth);
                        return Err(TracerError::InvalidInput);
                    }
                    if eff > max_eff {
                        max_eff = eff;
                    }
                }
                let p_survive = cfg.survival_probability(max_eff);
                rr.diagnostics.roulette_evaluations += 1;
                if p_survive <= 0.0 {
                    rr.diagnostics.roulette_terminations += 1;
                    break;
                }
                if p_survive < 1.0 {
                    let u_rr = robust_transport::draw_roulette_u(
                        key,
                        pixel,
                        sample,
                        depth,
                        rr_branch_tag,
                    );
                    if u_rr >= p_survive {
                        rr.diagnostics.roulette_terminations += 1;
                        break;
                    }
                    rr.diagnostics.roulette_survivals += 1;
                    let inv_p = 1.0 / p_survive;
                    for w in &mut throughput {
                        *w *= inv_p;
                    }
                } else {
                    rr.diagnostics.roulette_survivals += 1;
                }
            }
            rr.diagnostics.total_bounces_traced += 1;
            rr.diagnostics.max_depth_reached = rr.diagnostics.max_depth_reached.max(depth + 1);
        }
        #[cfg(feature = "volumes")]
        let active_region = MediumRegion::incident(&medium_stack, medium, scene_media);
        #[cfg(feature = "volumes")]
        let has_volume_source_nee = active_region.has_source_proposal(s.strategy);
        #[cfg(feature = "photometry")]
        let intersection = if let Some(hit) = initial_intersection.take() {
            hit
        } else if let Some(fixtures) = fixtures {
            // Calibrated mesh instances must not inherit the legacy 10 km
            // traversal ceiling. Find the actual first surface, then enforce
            // the caller's physical range in admit_segment below. Instances
            // require a finite traversal bound, even for this unbounded search.
            fixtures
                .geometry
                .intersect_scene(&scene.primitives, cx, &ray, f64::MAX)?
        } else {
            lighting.intersect_scene(scene, cx, &ray, ray_time)?
        };
        #[cfg(not(feature = "photometry"))]
        let intersection = match initial_intersection.take() {
            Some(hit) => hit,
            None => lighting.intersect_scene(scene, cx, &ray, ray_time)?,
        };
        if depth == 0
            && let Some(camera) = &diffraction_camera
            && (intersection.is_some() || scene.environment.is_some())
        {
            camera.admit_diffraction_depth(intersection.map(|hit| hit.hit.point), &lambdas)?;
            if let Some(hit) = intersection
                && !matches!(
                    scene.primitives[hit.primitive_index].material,
                    Material::Lambertian { .. }
                        | Material::SpectralDiffuse { .. }
                        | Material::GrayDiffuseThermal { .. }
                        | Material::SpectralDiffuseThermal { .. }
                )
            {
                // A specular first hit images a reflected/refracted virtual
                // object. Its surface depth cannot bound that object's pupil
                // phase, even if the same primitive also carries emission.
                return Err(CameraError::InvalidDiffraction.into());
            }
        }
        #[cfg(feature = "photometry")]
        let fixture_segment_length = fixtures
            .map(|fixtures| {
                fixtures.admit_segment(
                    cx,
                    segment_origin,
                    ray.dir,
                    intersection.map(|hit| hit.hit.point),
                )
            })
            .transpose()?;
        #[cfg(feature = "volumes")]
        if let Some(medium) = active_region.volume {
            // The top nested boundary selects exactly one physical owner.
            // Explicit interiors replace the host's homogeneous extinction;
            // unbound glass still displaces the ambient field as before.
            // The numerical ray starts off the surface to avoid self-hits.
            // Integrate between the retained physical endpoints, including
            // thin cells next to the terminal surface, rather than extending
            // that offset direction from a different origin.
            let (direction, distance) = intersection.map_or((ray.dir, f64::INFINITY), |hit| {
                let displacement = hit.hit.point.delta_from(segment_origin);
                let distance = displacement.norm();
                let direction = if distance > 0.0 {
                    displacement.scale(1.0 / distance)
                } else {
                    ray.dir
                };
                (direction, distance)
            });
            #[cfg(feature = "photometry")]
            let distance = fixture_segment_length.unwrap_or(distance);
            let transport = medium.sample_segment(
                cx,
                segment_origin,
                direction,
                distance,
                &lambdas,
                &mut rng,
                path_sobol,
                depth,
            )?;
            let source_weight = if transport
                .emission_w_m2_sr_nm
                .iter()
                .any(|value| *value > 0.0)
            {
                volume_emission::continuation_weight(
                    cx,
                    s.strategy,
                    medium,
                    previous_bsdf,
                    segment_origin,
                    ray.dir,
                )?
            } else {
                1.0
            };
            for lane in 0..PACKET {
                let emitted = throughput[lane]
                    * volume_emission::lte_radiance_in_host(
                        transport.emission_w_m2_sr_nm[lane],
                        active_region.host,
                        lambdas[lane],
                    )?
                    * source_weight;
                radiance[lane] += emitted;
                if let Some(contributions) = &mut contribution_radiance {
                    contributions.record(emissive_contribution_class(depth), lane, emitted);
                }
                throughput[lane] *= transport.weight[lane];
            }
            if let Some(event) = transport.event {
                // A volume collision replaces the surface vertex at this
                // depth. Its phase function uses the same direct-light and
                // continuation MIS as an ordinary surface, without a cosine.
                let phase = medium.phase_at_cell(event.cell_index)?;
                if throughput.iter().all(|value| *value == 0.0) {
                    break;
                }
                #[cfg(feature = "photometry")]
                if let Some(fixtures) = fixtures {
                    let direct = photometric::volume_contribution(
                        scene,
                        fixtures,
                        cx,
                        medium,
                        phase,
                        event.position,
                        direction,
                        &lambdas,
                        &rng,
                        depth,
                    )?;
                    for lane in 0..PACKET {
                        let contribution = throughput[lane] * direct[lane];
                        radiance[lane] += contribution;
                        if let Some(contributions) = &mut contribution_radiance {
                            contributions.record(
                                direct_contribution_class(depth),
                                lane,
                                contribution,
                            );
                        }
                    }
                    if fixtures.areas.has_emission() {
                        let direct = fixtures.areas.direct_contribution(
                            scene,
                            fixtures,
                            cx,
                            s,
                            depth,
                            Some(medium),
                            event.position,
                            photometric::area::Receiver::Phase {
                                phase,
                                incoming_travel: direction,
                            },
                            &lambdas,
                            None,
                            &rng,
                        )?;
                        for lane in 0..PACKET {
                            let contribution = throughput[lane] * direct[lane];
                            radiance[lane] += contribution;
                            if let Some(contributions) = &mut contribution_radiance {
                                contributions.record(
                                    direct_contribution_class(depth),
                                    lane,
                                    contribution,
                                );
                            }
                        }
                    }
                }
                if has_volume_source_nee {
                    let direct = volume_emission::direct_contribution(
                        scene,
                        lighting.broad_phase.as_ref(),
                        cx,
                        ray_time,
                        s,
                        depth,
                        medium,
                        active_region.host,
                        event.position,
                        volume_emission::Receiver::Phase {
                            phase,
                            incoming_travel: direction,
                        },
                        &lambdas,
                        None,
                        &rng,
                        #[cfg(feature = "photometry")]
                        fixtures,
                    )?;
                    for lane in 0..PACKET {
                        let contribution = throughput[lane] * direct[lane];
                        radiance[lane] += contribution;
                        if let Some(contributions) = &mut contribution_radiance {
                            contributions.record(
                                direct_contribution_class(depth),
                                lane,
                                contribution,
                            );
                        }
                    }
                }
                if s.strategy != DirectStrategy::BsdfOnly {
                    if let Some(light) =
                        lighting.sample_moving_thermal(cx, ray_time, event.position, &rng, depth)?
                    {
                        let direct = scattering::direct_contribution(
                            scene,
                            lighting.broad_phase.as_ref(),
                            cx,
                            ray_time,
                            s,
                            depth,
                            medium,
                            active_region.host,
                            phase,
                            event.position,
                            direction,
                            LightSample::ThermalSurface(light),
                            &lambdas,
                        )?;
                        for lane in 0..PACKET {
                            let contribution = throughput[lane] * direct[lane];
                            radiance[lane] += contribution;
                            if let Some(contributions) = &mut contribution_radiance {
                                contributions.record(
                                    direct_contribution_class(depth),
                                    lane,
                                    contribution,
                                );
                            }
                        }
                    }
                    let (u1, u2) = rng.path_pair(path_sobol, depth, 0);
                    if let Some(light) = lighting.sample(event.position, u1, u2) {
                        let direct = scattering::direct_contribution(
                            scene,
                            lighting.broad_phase.as_ref(),
                            cx,
                            ray_time,
                            s,
                            depth,
                            medium,
                            active_region.host,
                            phase,
                            event.position,
                            direction,
                            light,
                            &lambdas,
                        )?;
                        for lane in 0..PACKET {
                            let contribution = throughput[lane] * direct[lane];
                            radiance[lane] += contribution;
                            if let Some(contributions) = &mut contribution_radiance {
                                contributions.record(
                                    direct_contribution_class(depth),
                                    lane,
                                    contribution,
                                );
                            }
                        }
                    }
                }
                if depth + 1 == s.max_depth {
                    break;
                }
                let (u1, u2) = rng.path_pair(path_sobol, depth, 1);
                let sampled_phase = phase.sample_packet(&lambdas, direction, u1, u2)?;
                let next_direction = sampled_phase.direction;
                let pdf = sampled_phase.pdf;
                for (value, weight) in throughput.iter_mut().zip(sampled_phase.weight) {
                    *value *= weight;
                    if !value.is_finite() {
                        return Err(TracerError::InvalidInput);
                    }
                }
                previous_bsdf = Some(PreviousBsdf {
                    #[cfg(feature = "volumes")]
                    volume_emission_competitor: has_volume_source_nee,
                    pdf: DirectionalPdfPair::continuous(pdf, pdf)
                        .ok_or(TracerError::InvalidInput)?,
                    opaque_source_geometric_normal: None,
                    source_boundary_origin: None,
                    smooth_slab: None,
                });
                prev_origin = event.position;
                segment_origin = event.position;
                ray = Ray {
                    origin: event.position,
                    dir: next_direction,
                };
                continue;
            }
            // The continuation technique must also survive this segment.
            // Direct-light MIS uses the same packet escape probability on
            // its shadow segment; comparing only one side would bias energy.
            if let Some(previous) = &mut previous_bsdf
                && !previous.pdf.is_delta()
            {
                previous.pdf = DirectionalPdfPair::continuous(
                    previous.pdf.forward_solid_angle() * transport.escape_probability,
                    previous.pdf.reverse_solid_angle() * transport.escape_probability,
                )
                .ok_or(TracerError::InvalidInput)?;
            }
        }
        let Some(intersection) = intersection else {
            if let Some(active) = medium_stack.last() {
                return Err(unclosed_medium_error(
                    active.boundary_primitive,
                    "path_miss",
                    pixel,
                    sample,
                    depth,
                    active_lane,
                    &ray,
                    None,
                ));
            }
            let completed_slab = previous_bsdf.and_then(|previous| match previous.smooth_slab {
                Some(SmoothSlabPath::Exited(slab)) => Some(slab),
                Some(
                    SmoothSlabPath::Entered(_)
                    | SmoothSlabPath::ManifoldEntered(_)
                    | SmoothSlabPath::ManifoldExited(_)
                    | SmoothSlabPath::ManifoldReflected(_)
                    | SmoothSlabPath::ReflectedManifoldExited(_),
                )
                | None => None,
            });
            let completed_manifold =
                previous_bsdf.and_then(|previous| match previous.smooth_slab {
                    Some(SmoothSlabPath::ManifoldExited(path)) => Some(path),
                    Some(
                        SmoothSlabPath::Entered(_)
                        | SmoothSlabPath::Exited(_)
                        | SmoothSlabPath::ManifoldEntered(_)
                        | SmoothSlabPath::ManifoldReflected(_)
                        | SmoothSlabPath::ReflectedManifoldExited(_),
                    )
                    | None => None,
                });
            let environment_origin = completed_slab
                .map(|slab| slab.source_origin)
                .or_else(|| completed_manifold.map(|path| path.source_origin))
                .unwrap_or(prev_origin);
            if let Some(environment) = lighting.environment_evaluation(environment_origin, ray.dir)
            {
                let ordinary_weight = (completed_slab.is_none() && completed_manifold.is_none())
                    .then(|| {
                        emissive_hit_weight(
                            s.strategy,
                            previous_bsdf,
                            previous_bsdf.map(|_| environment.pdf_solid_angle),
                        )
                    });
                let (spectrum, scale) = environment.emission;
                for (lane, &lambda) in lambdas.iter().enumerate() {
                    let weight = if let Some(slab) = completed_slab {
                        let nee_pdf = completed_slab_environment_nee_pdf(
                            scene,
                            cx,
                            ray_time,
                            slab,
                            ray.dir,
                            environment.pdf_solid_angle,
                            lambda,
                        )?;
                        completed_slab_mis_weight(s.strategy, slab, nee_pdf)
                    } else if let Some(path) = completed_manifold {
                        let nee_pdf = completed_manifold_environment_nee_pdf(
                            scene,
                            cx,
                            ray_time,
                            path,
                            ray.dir,
                            environment.pdf_solid_angle,
                            lambda,
                        )?;
                        completed_manifold_mis_weight(s.strategy, path, nee_pdf)
                    } else {
                        ordinary_weight.expect("ordinary environment MIS weight")
                    };
                    let before = radiance[lane];
                    radiance[lane] += throughput[lane] * spectrum.eval(lambda) * scale * weight;
                    if let Some(contributions) = &mut contribution_radiance {
                        contributions.record(
                            emissive_contribution_class(depth),
                            lane,
                            radiance[lane] - before,
                        );
                    }
                }
            }
            break;
        };
        let intersection = chart_departure::prepare(
            intersection, lighting.chart_departure.as_ref(), cx, ray_time,
        )?;
        let SceneIntersection {
            primitive_index: prim_idx,
            hit,
            instance_hit,
            ..
        } = intersection;
        #[cfg(feature = "volumes")]
        let use_homogeneous_absorption = !active_region.replaces_host_extinction;
        #[cfg(not(feature = "volumes"))]
        let use_homogeneous_absorption = true;
        if use_homogeneous_absorption {
            attenuate_segment(
                &mut throughput,
                &lambdas,
                &medium_stack,
                segment_origin,
                &hit,
            )?;
        }
        let prim = &scene.primitives[prim_idx];
        let frame = surface_frame(&hit, &ray)?;
        if capture_primary && depth == 0 {
            let material_identity = prim.material.content_identity();
            let surface = instance_hit
                .as_ref()
                .map(|instance_hit| {
                    PrimarySurfaceSample::try_from_instance_hit(instance_hit, material_identity)
                })
                .transpose()?;
            primary = Some(PrimaryTraceHit {
                primitive_index: prim_idx,
                hit,
                beauty_shading_normal_world: frame.oriented,
                material_identity,
                surface,
            });
        }
        let n = frame.oriented;
        let brushed_frame =
            brushed_shading_frame(scene, prim_idx, instance_hit.as_ref(), &hit, n, ray_time)?;
        #[cfg(feature = "photometry")]
        if let Some(fixtures) = fixtures
            && fixtures.areas.has_emission()
        {
            let emitted = fixtures.areas.hit_radiance(
                cx,
                s.strategy,
                prim_idx,
                prev_origin,
                hit.point,
                frame.geometric,
                ray.dir.scale(-1.0),
                previous_bsdf,
                &lambdas,
            )?;
            for lane in 0..PACKET {
                let contribution = throughput[lane] * emitted[lane];
                radiance[lane] += contribution;
                if let Some(contributions) = &mut contribution_radiance {
                    contributions.record(emissive_contribution_class(depth), lane, contribution);
                }
            }
            // Emission does not replace this primitive's reflected material
            // response. Its original BSDF continues below like any surface.
        }
        if let Some((spec, scale)) = &prim.emission {
            // MIS weight against NEE for this light, seen from the
            // previous vertex.
            let light_index = lighting.rect_index_for_primitive(prim_idx);
            let completed_slab = previous_bsdf.and_then(|previous| match previous.smooth_slab {
                Some(SmoothSlabPath::Exited(slab)) => Some(slab),
                Some(
                    SmoothSlabPath::Entered(_)
                    | SmoothSlabPath::ManifoldEntered(_)
                    | SmoothSlabPath::ManifoldExited(_)
                    | SmoothSlabPath::ManifoldReflected(_)
                    | SmoothSlabPath::ReflectedManifoldExited(_),
                )
                | None => None,
            });
            let completed_manifold =
                previous_bsdf.and_then(|previous| match previous.smooth_slab {
                    Some(SmoothSlabPath::ManifoldExited(path)) => Some(path),
                    Some(
                        SmoothSlabPath::Entered(_)
                        | SmoothSlabPath::Exited(_)
                        | SmoothSlabPath::ManifoldEntered(_)
                        | SmoothSlabPath::ManifoldReflected(_)
                        | SmoothSlabPath::ReflectedManifoldExited(_),
                    )
                    | None => None,
                });
            let completed_reflected_manifold =
                previous_bsdf.and_then(|previous| match previous.smooth_slab {
                    Some(SmoothSlabPath::ReflectedManifoldExited(path)) => Some(path),
                    _ => None,
                });
            let ordinary_nee_pdf = if completed_slab.is_none()
                && completed_manifold.is_none()
                && completed_reflected_manifold.is_none()
                && matches!(s.strategy, DirectStrategy::Mis | DirectStrategy::PowerMis)
                && previous_bsdf.is_some()
            {
                light_index.map(|light_index| {
                    lighting.rect_mixture_pdf(light_index, prev_origin, hit.point)
                })
            } else {
                None
            };
            for (k, &l) in lambdas.iter().enumerate() {
                if (completed_slab.is_some()
                    || completed_manifold.is_some()
                    || completed_reflected_manifold.is_some())
                    && throughput[k].to_bits() == 0.0_f64.to_bits()
                {
                    continue;
                }
                let weight = if let (Some(slab), Some(light_index)) = (completed_slab, light_index)
                {
                    let nee_pdf = completed_slab_rectangle_nee_pdf(
                        scene,
                        lighting,
                        cx,
                        ray_time,
                        slab,
                        light_index,
                        hit.point,
                        l,
                    )?;
                    completed_slab_mis_weight(s.strategy, slab, nee_pdf)
                } else if let (Some(path), Some(light_index)) = (completed_manifold, light_index) {
                    let nee_pdf = completed_manifold_rectangle_nee_pdf(
                        scene,
                        lighting,
                        cx,
                        ray_time,
                        path,
                        light_index,
                        hit.point,
                        l,
                    )?;
                    completed_manifold_mis_weight(s.strategy, path, nee_pdf)
                } else if let (Some(path), Some(light_index)) =
                    (completed_reflected_manifold, light_index)
                {
                    let nee_pdf = completed_reflected_manifold_rectangle_nee_pdf(
                        scene,
                        lighting,
                        cx,
                        ray_time,
                        path,
                        light_index,
                        hit.point,
                        l,
                    )?;
                    completed_reflected_manifold_mis_weight(s.strategy, path, nee_pdf)
                } else {
                    emissive_hit_weight(s.strategy, previous_bsdf, ordinary_nee_pdf)
                };
                let before = radiance[k];
                radiance[k] += throughput[k] * spec.eval(l) * scale * weight;
                if let Some(contributions) = &mut contribution_radiance {
                    contributions.record(
                        emissive_contribution_class(depth),
                        k,
                        radiance[k] - before,
                    );
                }
            }
            // Source radiance is additive to the authored surface response.
            // Only this emitted term receives the previous-vertex MIS weight;
            // reflected/transmitted continuation keeps the original throughput
            // and is sampled by this primitive's BSDF below.
        }

        if let Some(surface) = prim.material.thermal_surface() {
            if medium_stack.len() != 0 {
                return Err(TracerError::ThermalSurfaceMediumUnsupported);
            }
            // Only straight thermal connections compete with this hit. A path
            // through smooth refractive interfaces has no thermal manifold
            // proposal and retains its full camera-path contribution.
            let moving_pdf = if let Some(moving) = &lighting.moving
                && previous_bsdf.is_some_and(|previous| {
                    !previous.pdf.is_delta() && previous.smooth_slab.is_none()
                })
                && s.strategy != DirectStrategy::BsdfOnly
            {
                moving.hit_pdf(cx, ray_time, prim_idx, prev_origin, hit.point)?
            } else {
                0.0
            };
            let weight = if moving_pdf > 0.0 {
                emissive_hit_weight(s.strategy, previous_bsdf, Some(moving_pdf))
            } else {
                thermal_lighting::hit_weight(
                    lighting,
                    s.strategy,
                    previous_bsdf,
                    prim_idx,
                    prev_origin,
                    hit.point,
                )
            };
            for (lane, &lambda) in lambdas.iter().enumerate() {
                let emitted = surface
                    .directional_radiance_w_m2_sr_nm(
                        lambda,
                        hit.normal
                            .ok_or(TracerError::MissingNormal)?
                            .dot(ray.dir)
                            .abs()
                            .min(1.0),
                    )
                    .map_err(|_| TracerError::InvalidInput)?;
                let contribution = throughput[lane] * emitted * weight;
                radiance[lane] += contribution;
                if let Some(contributions) = &mut contribution_radiance {
                    contributions.record(emissive_contribution_class(depth), lane, contribution);
                }
            }
        }

        let dielectric_boundary = match &prim.material {
            Material::Dielectric { glass, .. } => Some(boundary_media(
                prim_idx,
                glass,
                frame.entering,
                &medium_stack,
            )?),
            Material::Lambertian { .. }
            | Material::SpectralDiffuse { .. }
            | Material::RoughDiffuse { .. }
            | Material::RoughDiffuseThermal { .. }
            | Material::CoatedDiffuse { .. }
            | Material::GrayDiffuseThermal { .. }
            | Material::SpectralDiffuseThermal { .. }
            | Material::Ggx { .. }
            | Material::Conductor { .. }
            | Material::BrushedConductor { .. } => None,
        };
        let smooth_conductor = matches!(prim.material,
            Material::Conductor { surface, .. } if surface.is_delta());
        // A split path has one physical wavelength at this coated surface.
        // Filter material responses only; the full packet still owns every
        // medium transmittance, free-flight proposal and MIS escape density.
        let coated_active_lane = match prim.material {
            Material::CoatedDiffuse { .. } => active_lane,
            _ => None,
        };
        #[cfg(feature = "volumes")]
        let transmitted_region = dielectric_boundary.map(|boundary| {
            MediumRegion::transmitted(&medium_stack, boundary.transition, medium, scene_media)
        });

        #[cfg(feature = "photometry")]
        if !smooth_conductor && let Some(fixtures) = fixtures {
            let direct = photometric::surface_contribution(
                scene,
                fixtures,
                cx,
                medium,
                &prim.material,
                hit.point,
                n,
                ray.dir.scale(-1.0),
                brushed_frame.as_ref(),
                &lambdas,
                &rng,
                depth,
            )?;
            for lane in 0..PACKET {
                let contribution = throughput[lane] * direct[lane];
                radiance[lane] += contribution;
                if let Some(contributions) = &mut contribution_radiance {
                    contributions.record(direct_contribution_class(depth), lane, contribution);
                }
            }
            if fixtures.areas.has_emission() {
                let direct = fixtures.areas.direct_contribution(
                    scene,
                    fixtures,
                    cx,
                    s,
                    depth,
                    medium,
                    hit.point,
                    photometric::area::Receiver::Surface {
                        material: &prim.material,
                        frame,
                        outgoing: ray.dir.scale(-1.0),
                        incident_medium: medium_stack.last().map(|entry| *entry.glass),
                        boundary: dielectric_boundary,
                        brushed: brushed_frame.as_ref(),
                        intersection: &intersection,
                        incoming_ray: &ray,
                    },
                    &lambdas,
                    coated_active_lane,
                    &rng,
                )?;
                for lane in 0..PACKET {
                    let contribution = throughput[lane] * direct[lane];
                    radiance[lane] += contribution;
                    if let Some(contributions) = &mut contribution_radiance {
                        contributions.record(direct_contribution_class(depth), lane, contribution);
                    }
                }
            }
        }
        #[cfg(feature = "volumes")]
        for (source_region, source_side) in [
            (Some(active_region), volume_emission::SourceSide::Incident),
            (transmitted_region, volume_emission::SourceSide::Transmitted),
        ] {
            let Some(source_region) = source_region else {
                continue;
            };
            let Some(source_medium) = source_region.volume else {
                continue;
            };
            if source_region.has_source_proposal(s.strategy) {
                let receiver = match (&prim.material, dielectric_boundary) {
                    (Material::Dielectric { surface, .. }, Some(boundary)) => {
                        let surface = dielectric_surface_in_frame(*surface, brushed_frame.as_ref())?;
                        surface.roughness_alpha().map(|alpha| volume_emission::Receiver::Dielectric {
                            frame,
                            boundary_origin: intersection.boundary_origin,
                            outgoing: ray.dir.scale(-1.0),
                            boundary,
                            alpha,
                            surface,
                            source_side,
                        })
                    }
                    (_, None) if !smooth_conductor => Some(volume_emission::Receiver::Surface {
                        material: &prim.material,
                        frame,
                        boundary_origin: intersection.boundary_origin,
                        outgoing: ray.dir.scale(-1.0),
                        brushed: brushed_frame.as_ref(),
                        incident_glass: source_region.host,
                    }),
                    _ => None,
                };
                let Some(receiver) = receiver else {
                    continue;
                };
                // Each side has its own complete source proposal. Hemisphere
                // supports are disjoint, so there is no factor of one half
                // and a continuation competes only with its outgoing region.
                let direct = volume_emission::direct_contribution(
                    scene,
                    lighting.broad_phase.as_ref(),
                    cx,
                    ray_time,
                    s,
                    depth,
                    source_medium,
                    source_region.host,
                    hit.point,
                    receiver,
                    &lambdas,
                    coated_active_lane,
                    &rng,
                    #[cfg(feature = "photometry")]
                    fixtures,
                )?;
                for lane in 0..PACKET {
                    let contribution = throughput[lane] * direct[lane];
                    radiance[lane] += contribution;
                    if let Some(contributions) = &mut contribution_radiance {
                        contributions.record(direct_contribution_class(depth), lane, contribution);
                    }
                }
            }
        }

        // Next-event estimation.
        if !smooth_conductor && s.strategy != DirectStrategy::BsdfOnly {
            let moving_receiver = match prim.material {
                Material::Dielectric { surface, .. } => surface.roughness_alpha().is_some(),
                _ => true,
            };
            if moving_receiver
                && let Some(light) =
                    lighting.sample_moving_thermal(cx, ray_time, hit.point, &rng, depth)?
            {
                let direct = thermal_lighting::direct_contribution(
                    scene,
                    lighting.broad_phase.as_ref(),
                    cx,
                    ray_time,
                    s,
                    depth,
                    light,
                    &prim.material,
                    hit.point,
                    intersection.boundary_origin,
                    frame,
                    ray.dir.scale(-1.0),
                    &medium_stack,
                    dielectric_boundary,
                    brushed_frame.as_ref(),
                    &lambdas,
                    #[cfg(feature = "volumes")]
                    medium,
                )?;
                for lane in 0..PACKET {
                    let contribution = throughput[lane] * direct[lane];
                    radiance[lane] += contribution;
                    if let Some(contributions) = &mut contribution_radiance {
                        contributions.record(direct_contribution_class(depth), lane, contribution);
                    }
                }
            }
            match prim.material {
                Material::Dielectric { surface, .. } => {
                    let surface = dielectric_surface_in_frame(surface, brushed_frame.as_ref())?;
                    if let Some(alpha) = surface.roughness_alpha() {
                        let boundary = dielectric_boundary.ok_or(TracerError::InvalidInput)?;
                        let (u1, u2) = rng.path_pair(path_sobol, depth, 0);
                        let light_sample = lighting.sample(hit.point, u1, u2);
                        if let Some(LightSample::ThermalSurface(light)) = light_sample {
                            let values = thermal_lighting::direct_contribution(
                                scene,
                                lighting.broad_phase.as_ref(),
                                cx,
                                ray_time,
                                s,
                                depth,
                                light,
                                &prim.material,
                                hit.point,
                                intersection.boundary_origin,
                                frame,
                                ray.dir.scale(-1.0),
                                &medium_stack,
                                dielectric_boundary,
                                brushed_frame.as_ref(),
                                &lambdas,
                                #[cfg(feature = "volumes")]
                                medium,
                            )?;
                            for lane in 0..PACKET {
                                let contribution = throughput[lane] * values[lane];
                                radiance[lane] += contribution;
                                if let Some(contributions) = &mut contribution_radiance {
                                    contributions.record(
                                        direct_contribution_class(depth),
                                        lane,
                                        contribution,
                                    );
                                }
                            }
                        }
                        if let Some(direct) =
                            light_sample.and_then(|sample| prepare_direct_light(hit.point, sample))
                        {
                            let wi = direct.direction;
                            let cos_s = n.dot(wi).abs();
                            let wo = ray.dir.scale(-1.0);
                            if cos_s > 0.0 {
                                let shadow = direct.shadow_ray(
                                    intersection.spawn_boundary_ray(frame.geometric, wi)?,
                                )?;
                                let shadow_hit =
                                    lighting.intersect_scene(scene, cx, &shadow, ray_time)?;
                                let visible = direct.is_visible(hit.point, shadow_hit);
                                if visible {
                                    let pdf_nee = direct.pdf_solid_angle;
                                    let shadow_medium = if n.dot(wi) > 0.0 {
                                        boundary.incident
                                    } else {
                                        boundary.transmitted
                                    };
                                    #[cfg(feature = "volumes")]
                                    let shadow_region = if n.dot(wi) > 0.0 {
                                        active_region
                                    } else {
                                        transmitted_region.ok_or(TracerError::InvalidInput)?
                                    };
                                    if matches!(direct.target, DirectLightTarget::Environment)
                                        && shadow_medium.is_some()
                                    {
                                        return Err(unclosed_medium_error(
                                            medium_stack.last().map_or(prim_idx, |active| {
                                                active.boundary_primitive
                                            }),
                                            "dielectric_nee_environment",
                                            pixel,
                                            sample,
                                            depth,
                                            active_lane,
                                            &shadow,
                                            Some((frame.geometric, ray.dir, n.dot(wi))),
                                        ));
                                    }
                                    #[cfg(feature = "volumes")]
                                    let volume_transmittance = if let Some(medium) =
                                        shadow_region.volume
                                    {
                                        let distance = match direct.target {
                                            DirectLightTarget::Rectangle { distance_m, .. } => {
                                                distance_m
                                            }
                                            DirectLightTarget::Environment => f64::INFINITY,
                                        };
                                        medium
                                            .transmittance(cx, hit.point, wi, distance, &lambdas)?
                                    } else {
                                        [1.0; PACKET]
                                    };
                                    let (emission, emission_scale) = direct.emission;
                                    for (lane, &lambda) in lambdas.iter().enumerate() {
                                        if throughput[lane].to_bits() == 0.0_f64.to_bits() {
                                            continue;
                                        }
                                        let eta_i = medium_ior(boundary.incident, lambda)?;
                                        let eta_t = medium_ior(boundary.transmitted, lambda)?;
                                        let evaluation = surface.interface(lambda, boundary.coating_reversed())?.evaluate_rough(
                                            n, wo, wi, eta_i, eta_t, alpha,
                                        )?;
                                        if evaluation.value <= 0.0 {
                                            continue;
                                        }
                                        // The first dispersive boundary fans out before
                                        // event selection, so every active wavelength is
                                        // sampled from its own complete BSDF. The competing
                                        // MIS density is therefore this lane's native PDF;
                                        // there is no hero-lane proposal ratio here.
                                        let competing_pdf = evaluation.pdf;
                                        #[cfg(feature = "volumes")]
                                        let competing_pdf = competing_pdf
                                            * shadow_region.volume.map_or(1.0, |medium| {
                                                medium.escape_probability(&volume_transmittance)
                                            });
                                        let weight = match s.strategy {
                                            DirectStrategy::Mis | DirectStrategy::PowerMis
                                                if depth + 1 == s.max_depth =>
                                            {
                                                1.0
                                            }
                                            DirectStrategy::Mis => {
                                                balance_heuristic(1, pdf_nee, 1, competing_pdf)
                                            }
                                            DirectStrategy::PowerMis => {
                                                power_heuristic(1, pdf_nee, 1, competing_pdf)
                                            }
                                            DirectStrategy::NeeOnly => 1.0,
                                            DirectStrategy::BsdfOnly => {
                                                return Err(TracerError::InvalidInput);
                                            }
                                        };
                                        #[cfg(feature = "volumes")]
                                        let absorption_medium = shadow_region.homogeneous_host();
                                        #[cfg(not(feature = "volumes"))]
                                        let absorption_medium = shadow_medium;
                                        let attenuation = match direct.target {
                                            DirectLightTarget::Rectangle { distance_m, .. } => {
                                                medium_transmittance(
                                                    absorption_medium,
                                                    lambda,
                                                    distance_m,
                                                )?
                                            }
                                            DirectLightTarget::Environment => 1.0,
                                        };
                                        #[cfg(feature = "volumes")]
                                        let attenuation = attenuation * volume_transmittance[lane];
                                        let before = radiance[lane];
                                        radiance[lane] += throughput[lane]
                                            * evaluation.value
                                            * cos_s
                                            * attenuation
                                            * emission.eval(lambda)
                                            * emission_scale
                                            / pdf_nee
                                            * weight;
                                        if let Some(contributions) = &mut contribution_radiance {
                                            contributions.record(
                                                direct_contribution_class(depth),
                                                lane,
                                                radiance[lane] - before,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Material::Lambertian { .. }
                | Material::SpectralDiffuse { .. }
                | Material::RoughDiffuse { .. }
                | Material::RoughDiffuseThermal { .. }
                | Material::CoatedDiffuse { .. }
                | Material::GrayDiffuseThermal { .. }
                | Material::SpectralDiffuseThermal { .. }
                | Material::Ggx { .. }
                | Material::Conductor { .. }
                | Material::BrushedConductor { .. } => {
                    // The opaque estimator retains its draw order; mesh
                    // visibility shares the bounded origin used by continuation.
                    let (u1, u2) = rng.path_pair(path_sobol, depth, 0);
                    let light_sample = lighting.sample(hit.point, u1, u2);
                    if let Some(LightSample::ThermalSurface(light)) = light_sample {
                        let values = thermal_lighting::direct_contribution(
                            scene,
                            lighting.broad_phase.as_ref(),
                            cx,
                            ray_time,
                            s,
                            depth,
                            light,
                            &prim.material,
                            hit.point,
                            intersection.boundary_origin,
                            frame,
                            ray.dir.scale(-1.0),
                            &medium_stack,
                            dielectric_boundary,
                            brushed_frame.as_ref(),
                            &lambdas,
                            #[cfg(feature = "volumes")]
                            medium,
                        )?;
                        for lane in 0..PACKET {
                            let contribution = throughput[lane] * values[lane];
                            radiance[lane] += contribution;
                            if let Some(contributions) = &mut contribution_radiance {
                                contributions.record(
                                    direct_contribution_class(depth),
                                    lane,
                                    contribution,
                                );
                            }
                        }
                    }
                    if let Some(direct) =
                        light_sample.and_then(|sample| prepare_direct_light(hit.point, sample))
                    {
                        let wi = direct.direction;
                        let cos_s = n.dot(wi);
                        if cos_s > 0.0 {
                            let shadow = direct.shadow_ray(
                                intersection.spawn_boundary_ray(frame.geometric, wi)?,
                            )?;
                            let shadow_hit =
                                lighting.intersect_scene(scene, cx, &shadow, ray_time)?;
                            let visible = direct.is_visible(hit.point, shadow_hit);
                            // A one-reflection path can return to the same side of
                            // a dielectric without the straight source-light chord
                            // touching it. Enumerate this bounded technique
                            // independently; the zero-reflection TT route below
                            // intentionally remains first-blocker gated.
                            if allow_dielectric_connectors
                                && medium_stack.len() == 0
                                && matches!(direct.target, DirectLightTarget::Rectangle { .. })
                                && throughput
                                    .iter()
                                    .any(|value| value.to_bits() != 0.0_f64.to_bits())
                            {
                                let wo = ray.dir.scale(-1.0);
                                let (espec, escale) = direct.emission;
                                let prepared = (throughput
                                    .iter()
                                    .filter(|value| value.to_bits() != 0.0_f64.to_bits())
                                    .count()
                                    >= 2)
                                    .then(|| {
                                        prepare_reflected_manifold_boundaries(
                                            scene, ray_time, hit.point, direct,
                                        )
                                    });
                                for (lane, &lambda) in lambdas.iter().enumerate() {
                                    if throughput[lane].to_bits() == 0.0_f64.to_bits() {
                                        continue;
                                    }
                                    for connection in
                                        trace_prepared_reflected_manifold_rectangle_direct_lanes(
                                            scene,
                                            cx,
                                            ray_time,
                                            hit.point,
                                            frame.geometric,
                                            chart_origin_only(intersection.boundary_origin),
                                            prepared.as_deref(),
                                            direct,
                                            lambda,
                                        )?
                                    {
                                        let cos_connected = n.dot(connection.incident_direction);
                                        if !connection.visible
                                            || connection.radiance_transport == 0.0
                                            || cos_connected <= 0.0
                                        {
                                            continue;
                                        }
                                        let source_bsdf_pdf = bsdf_pdf(
                                            &prim.material,
                                            n,
                                            wo,
                                            connection.incident_direction,
                                            brushed_frame.as_ref(),
                                        );
                                        let competing_bsdf_path_is_evaluated =
                                            depth.checked_add(4).is_some_and(|emitter_depth| {
                                                emitter_depth < s.max_depth
                                            });
                                        let weight = slab_nee_mis_weight(
                                            s.strategy,
                                            connection.nee_pdf_solid_angle,
                                            source_bsdf_pdf,
                                            competing_dielectric_event_probability(
                                                connection.event_probabilities,
                                                remaining_smooth_dielectric_splits,
                                            )?,
                                            competing_bsdf_path_is_evaluated,
                                        )?;
                                        let f = opaque_bsdf_eval(
                                            &prim.material,
                                            n,
                                            wo,
                                            connection.incident_direction,
                                            lambda,
                                            None,
                                            brushed_frame.as_ref(),
                                        )?;
                                        let before = radiance[lane];
                                        radiance[lane] += throughput[lane]
                                            * f
                                            * cos_connected
                                            * connection.radiance_transport
                                            * espec.eval(lambda)
                                            * escale
                                            / connection.nee_pdf_solid_angle
                                            * weight;
                                        if let Some(contributions) = &mut contribution_radiance {
                                            contributions.record(
                                                direct_contribution_class(depth),
                                                lane,
                                                radiance[lane] - before,
                                            );
                                        }
                                    }
                                }
                            }
                            if visible {
                                if matches!(direct.target, DirectLightTarget::Environment)
                                    && let Some(active) = medium_stack.last()
                                {
                                    return Err(unclosed_medium_error(
                                        active.boundary_primitive,
                                        "opaque_nee_environment",
                                        pixel,
                                        sample,
                                        depth,
                                        active_lane,
                                        &shadow,
                                        Some((frame.geometric, ray.dir, n.dot(wi))),
                                    ));
                                }
                                let pdf_nee = direct.pdf_solid_angle;
                                let wo = ray.dir.scale(-1.0);
                                let bsdf_pdf =
                                    bsdf_pdf(&prim.material, n, wo, wi, brushed_frame.as_ref());
                                #[cfg(feature = "volumes")]
                                let volume_transmittance = if let Some(medium) =
                                    active_region.volume
                                {
                                    let distance = match direct.target {
                                        DirectLightTarget::Rectangle { distance_m, .. } => {
                                            distance_m
                                        }
                                        DirectLightTarget::Environment => f64::INFINITY,
                                    };
                                    medium.transmittance(cx, hit.point, wi, distance, &lambdas)?
                                } else {
                                    [1.0; PACKET]
                                };
                                #[cfg(feature = "volumes")]
                                let bsdf_pdf = bsdf_pdf
                                    * active_region.volume.map_or(1.0, |medium| {
                                        medium.escape_probability(&volume_transmittance)
                                    });
                                let weight = match s.strategy {
                                    DirectStrategy::Mis | DirectStrategy::PowerMis
                                        if depth + 1 == s.max_depth && !legacy_light_weights =>
                                    {
                                        1.0
                                    }
                                    DirectStrategy::Mis => {
                                        balance_heuristic(1, pdf_nee, 1, bsdf_pdf)
                                    }
                                    DirectStrategy::PowerMis => {
                                        power_heuristic(1, pdf_nee, 1, bsdf_pdf)
                                    }
                                    _ => 1.0,
                                };
                                let (espec, escale) = direct.emission;
                                if let Some(active) = medium_stack.last() {
                                    if let DirectLightTarget::Rectangle { distance_m, .. } =
                                        direct.target
                                    {
                                        for (k, &l) in lambdas.iter().enumerate() {
                                            if coated_active_lane.is_some_and(|active| active != k) {
                                                continue;
                                            }
                                            let f = opaque_bsdf_eval(
                                                &prim.material,
                                                n,
                                                wo,
                                                wi,
                                                l,
                                                Some(*active.glass),
                                                brushed_frame.as_ref(),
                                            )?;
                                            #[cfg(feature = "volumes")]
                                            let absorption_medium =
                                                active_region.homogeneous_host();
                                            #[cfg(not(feature = "volumes"))]
                                            let absorption_medium = Some(*active.glass);
                                            let attenuation = medium_transmittance(
                                                absorption_medium,
                                                l,
                                                distance_m,
                                            )?;
                                            #[cfg(feature = "volumes")]
                                            let attenuation = attenuation * volume_transmittance[k];
                                            let before = radiance[k];
                                            radiance[k] += throughput[k]
                                                * f
                                                * cos_s
                                                * attenuation
                                                * espec.eval(l)
                                                * escale
                                                / pdf_nee
                                                * weight;
                                            if let Some(contributions) = &mut contribution_radiance
                                            {
                                                contributions.record(
                                                    direct_contribution_class(depth),
                                                    k,
                                                    radiance[k] - before,
                                                );
                                            }
                                        }
                                    }
                                } else {
                                    // Keep the ambient opaque tracer-v1 arithmetic
                                    // bit-for-bit identical to its frozen path.
                                    for (k, &l) in lambdas.iter().enumerate() {
                                        if coated_active_lane.is_some_and(|active| active != k) {
                                            continue;
                                        }
                                        let f = opaque_bsdf_eval(
                                            &prim.material,
                                            n,
                                            wo,
                                            wi,
                                            l,
                                            None,
                                            brushed_frame.as_ref(),
                                        )?;
                                        let before = radiance[k];
                                        let contribution =
                                            throughput[k] * f * cos_s * espec.eval(l) * escale
                                                / pdf_nee
                                                * weight;
                                        #[cfg(feature = "volumes")]
                                        let contribution = contribution * volume_transmittance[k];
                                        radiance[k] += contribution;
                                        if let Some(contributions) = &mut contribution_radiance {
                                            contributions.record(
                                                direct_contribution_class(depth),
                                                k,
                                                radiance[k] - before,
                                            );
                                        }
                                    }
                                }
                            } else if let Some(blocker) = shadow_hit
                                && primitive_is_dielectric(scene, blocker.primitive_index)
                            {
                                'optional_smooth_dielectric_nee: {
                                    if !allow_dielectric_connectors {
                                        break 'optional_smooth_dielectric_nee;
                                    }
                                    // Both finite connectors model one isolated smooth
                                    // dielectric solid in ambient. A source already in a
                                    // medium would require a nested-interface manifold;
                                    // ordinary BSDF transport retains that support.
                                    if medium_stack.len() != 0 {
                                        break 'optional_smooth_dielectric_nee;
                                    }
                                    let parallel_slab = match discover_parallel_slab(
                                        scene, cx, &shadow, blocker, ray_time,
                                    ) {
                                        Ok(slab) => Some(slab),
                                        Err(TracerError::UnsupportedSlabNee { .. }) => None,
                                        Err(error) => return Err(error),
                                    };
                                    let planar_manifold = match discover_planar_manifold_boundary(
                                        scene, &shadow, blocker, ray_time,
                                    ) {
                                        Ok(manifold) => Some(manifold),
                                        // Rough, non-instanced, or non-convex
                                        // geometry has no finite-manifold
                                        // proposal. The random walk remains
                                        // support-complete.
                                        Err(TracerError::UnsupportedSlabNee { .. }) => None,
                                        Err(error) => return Err(error),
                                    };
                                    let connectors = SmoothDirectConnectors {
                                        parallel_slab,
                                        planar_manifold,
                                    };
                                    if connectors.parallel_slab.is_none()
                                        && connectors.planar_manifold.is_none()
                                    {
                                        break 'optional_smooth_dielectric_nee;
                                    }
                                    let wo = ray.dir.scale(-1.0);
                                    let (espec, escale) = direct.emission;
                                    for (lane, &lambda) in lambdas.iter().enumerate() {
                                        if throughput[lane].to_bits() == 0.0_f64.to_bits() {
                                            continue;
                                        }
                                        let mut single_connection = None;
                                        let mut manifold_connections = Vec::new();
                                        if let Some(slab) = connectors.parallel_slab {
                                            match trace_parallel_slab_direct_lane(
                                                scene,
                                                cx,
                                                ray_time,
                                                hit.point,
                                                frame.geometric,
                                                chart_origin_only(intersection.boundary_origin),
                                                slab,
                                                direct,
                                                lambda,
                                            ) {
                                                Ok(connection) => {
                                                    single_connection = Some(connection);
                                                }
                                                // Slab discovery is wavelength-independent,
                                                // but refraction can leave its finite parallel
                                                // face through a bevel. In that case the
                                                // generic finite-face connector is the forward
                                                // proposal for this wavelength.
                                                Err(TracerError::UnsupportedSlabNee { .. }) => {}
                                                Err(error) => return Err(error),
                                            }
                                        }
                                        if single_connection.is_none()
                                            && let Some(manifold) = connectors.planar_manifold
                                        {
                                            manifold_connections =
                                                trace_planar_manifold_direct_lanes(
                                                    scene,
                                                    cx,
                                                    ray_time,
                                                    hit.point,
                                                    frame.geometric,
                                                    chart_origin_only(intersection.boundary_origin),
                                                    manifold,
                                                    direct,
                                                    lambda,
                                                )?;
                                        }
                                        let connections: &[SlabDirectLane] =
                                            if single_connection.is_some() {
                                                single_connection.as_slice()
                                            } else {
                                                manifold_connections.as_slice()
                                            };
                                        for &connection in connections {
                                            let cos_connected =
                                                n.dot(connection.incident_direction);
                                            if !connection.visible
                                                || connection.radiance_transport == 0.0
                                                || cos_connected <= 0.0
                                            {
                                                continue;
                                            }
                                            let source_bsdf_pdf = bsdf_pdf(
                                                &prim.material,
                                                n,
                                                wo,
                                                connection.incident_direction,
                                                brushed_frame.as_ref(),
                                            );
                                            let competing_bsdf_path_is_evaluated =
                                                depth.checked_add(3).is_some_and(|emitter_depth| {
                                                    emitter_depth < s.max_depth
                                                });
                                            let weight = slab_nee_mis_weight(
                                                s.strategy,
                                                connection.nee_pdf_solid_angle,
                                                source_bsdf_pdf,
                                                competing_dielectric_event_probability(
                                                    connection.event_probabilities,
                                                    remaining_smooth_dielectric_splits,
                                                )?,
                                                competing_bsdf_path_is_evaluated,
                                            )?;
                                            let f = opaque_bsdf_eval(
                                                &prim.material,
                                                n,
                                                wo,
                                                connection.incident_direction,
                                                lambda,
                                                None,
                                                brushed_frame.as_ref(),
                                            )?;
                                            let before = radiance[lane];
                                            radiance[lane] += throughput[lane]
                                                * f
                                                * cos_connected
                                                * connection.radiance_transport
                                                * espec.eval(lambda)
                                                * escale
                                                / connection.nee_pdf_solid_angle
                                                * weight;
                                            if let Some(contributions) = &mut contribution_radiance
                                            {
                                                contributions.record(
                                                    direct_contribution_class(depth),
                                                    lane,
                                                    radiance[lane] - before,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // BSDF sampling for the next bounce.
        let (u1, u2) = rng.path_pair(path_sobol, depth, 1);
        let wo = ray.dir.scale(-1.0);
        let connector_previous = allow_dielectric_connectors
            .then_some(previous_bsdf)
            .flatten();
        match prim.material {
            Material::Dielectric { glass, surface } => {
                let surface = dielectric_surface_in_frame(surface, brushed_frame.as_ref())?;
                let boundary = dielectric_boundary.ok_or(TracerError::InvalidInput)?;
                let proposal_lane = active_lane.unwrap_or(0);
                let event_sample = if surface.is_delta() {
                    u1
                } else if allow_dielectric_connectors {
                    rng.path_pair(path_sobol, depth, 2).0
                } else {
                    // Physical free flight already owns the third bounce
                    // pair. Rough-interface Fresnel selection needs another
                    // independent variate, including after spectral splitting.
                    u32_unit(philox4x32_10([pixel, sample, depth, 0x676c_6173], key)[0])
                };
                if surface.is_delta() && remaining_smooth_dielectric_splits > 0 {
                    let child_smooth_dielectric_splits =
                        consume_smooth_dielectric_split(remaining_smooth_dielectric_splits)
                            .ok_or(TracerError::InvalidInput)?;
                    let proposal_lambda = lambdas[proposal_lane];
                    let reflection_direction =
                        vec_add(n.scale(2.0 * admitted_unit_dot(n, wo)), wo.scale(-1.0));
                    if !finite_unit_direction(reflection_direction) {
                        return Err(TracerError::InvalidInput);
                    }
                    let split_dispersion =
                        should_split_dispersive_boundary(active_lane, &boundary, &lambdas)?;
                    let mut reflection_weights = [0.0; PACKET];
                    let mut transmission_weights = [0.0; PACKET];
                    let mut transmission_directions = [None; PACKET];
                    let incident_cosine = admitted_unit_dot(n, wo).clamp(0.0, 1.0);
                    for (lane, &lambda) in lambdas.iter().enumerate() {
                        let eta_i = medium_ior(boundary.incident, lambda)?;
                        let eta_t = medium_ior(boundary.transmitted, lambda)?;
                        let fresnel = surface.interface(lambda, boundary.coating_reversed())?
                            .fresnel(incident_cosine, eta_i, eta_t)?;
                        reflection_weights[lane] = fresnel.reflectance;
                        if !fresnel.total_internal_reflection {
                            let (direction, transmission_probability) =
                                deterministic_transmission_direction(n, ray.dir, eta_i, eta_t,
                                    incident_cosine, fresnel)?;
                            transmission_directions[lane] = Some(direction);
                            let eta_ratio = eta_i / eta_t;
                            transmission_weights[lane] =
                                transmission_probability * eta_ratio * eta_ratio;
                        }
                    }

                    let run_child =
                        |direction: Vec3,
                         child_throughput: [f64; PACKET],
                         child_previous_bsdf: PreviousBsdf,
                         child_medium_stack: MediumStack<'scene>,
                         child_active_lane: Option<usize>,
                         child_rr_branch_tag: u32,
                         child_roulette: Option<&mut robust_transport::RouletteRuntime<'_>>| {
                            trace_path_with_regions(
                                scene,
                                lighting,
                                cx,
                                s,
                                kn,
                                pixel,
                                sample,
                                jx,
                                jy,
                                ul,
                                ray_time,
                                camera_path,
                                capture_primary,
                                path_sobol,
                                Some(SpectralPathState {
                                    ray: Ray {
                                        origin: intersection.spawn_boundary_ray(
                                            frame.geometric,
                                            direction,
                                        )?,
                                        dir: direction,
                                    },
                                    throughput: child_throughput,
                                    previous_bsdf: Some(child_previous_bsdf),
                                    prev_origin: hit.point,
                                    segment_origin: hit.point,
                                    medium_stack: child_medium_stack,
                                    rng,
                                    next_depth: depth + 1,
                                    active_lane: child_active_lane,
                                    remaining_smooth_dielectric_splits:
                                        child_smooth_dielectric_splits,
                                    rr_branch_tag: child_rr_branch_tag,
                                }),
                                #[cfg(feature = "volumes")]
                                medium,
                                #[cfg(feature = "photometry")]
                                fixtures,
                                #[cfg(feature = "volumes")]
                                scene_media,
                                child_roulette,
                            )
                        };

                    let reflection_previous = previous_after_dielectric_sample(
                        scene,
                        cx,
                        ray_time,
                        connector_previous,
                        prev_origin,
                        &medium_stack,
                        prim_idx,
                        glass,
                        surface,
                        frame,
                        intersection,
                        ray,
                        reflection_direction,
                        DielectricEvent::Reflection,
                        true,
                        0.0,
                        true,
                        proposal_lambda,
                    )?;
                    let mut reflection_throughput = throughput;
                    for (lane, weight) in reflection_weights.into_iter().enumerate() {
                        reflection_throughput[lane] *= weight;
                    }
                    if reflection_throughput
                        .iter()
                        .any(|weight| weight.to_bits() != 0.0_f64.to_bits())
                    {
                        let child = run_child(
                            reflection_direction,
                            reflection_throughput,
                            reflection_previous,
                            medium_stack,
                            active_lane,
                            robust_transport::next_rr_branch_tag(rr_branch_tag, 1),
                            roulette.as_deref_mut(),
                        )?;
                        add_xyz(&mut resumed_xyz, child.xyz);
                        if let Some(total) = &mut resumed_contribution_split {
                            total.add_assign(
                                child.contribution_split.ok_or(TracerError::InvalidInput)?,
                            );
                        }
                    }

                    if split_dispersion {
                        for lane in 0..PACKET {
                            let Some(direction) = transmission_directions[lane] else {
                                continue;
                            };
                            let weight = throughput[lane] * transmission_weights[lane];
                            if weight.to_bits() == 0.0_f64.to_bits() {
                                continue;
                            }
                            let transmission_previous = previous_after_dielectric_sample(
                                scene,
                                cx,
                                ray_time,
                                connector_previous,
                                prev_origin,
                                &medium_stack,
                                prim_idx,
                                glass,
                                surface,
                                frame,
                                intersection,
                                ray,
                                direction,
                                DielectricEvent::Transmission,
                                true,
                                0.0,
                                true,
                                lambdas[lane],
                            )?;
                            let mut child_medium_stack = medium_stack;
                            apply_medium_transition(&mut child_medium_stack, boundary.transition)?;
                            let mut child_throughput = [0.0; PACKET];
                            child_throughput[lane] = weight;
                            let child = run_child(
                                direction,
                                child_throughput,
                                transmission_previous,
                                child_medium_stack,
                                Some(lane),
                                robust_transport::next_rr_branch_tag(
                                    rr_branch_tag,
                                    3 + lane as u32,
                                ),
                                roulette.as_deref_mut(),
                            )?;
                            add_xyz(&mut resumed_xyz, child.xyz);
                            if let Some(total) = &mut resumed_contribution_split {
                                total.add_assign(
                                    child.contribution_split.ok_or(TracerError::InvalidInput)?,
                                );
                            }
                        }
                    } else if let Some(direction) = transmission_directions[proposal_lane] {
                        let transmission_previous = previous_after_dielectric_sample(
                            scene,
                            cx,
                            ray_time,
                            connector_previous,
                            prev_origin,
                            &medium_stack,
                            prim_idx,
                            glass,
                            surface,
                            frame,
                            intersection,
                            ray,
                            direction,
                            DielectricEvent::Transmission,
                            true,
                            0.0,
                            true,
                            proposal_lambda,
                        )?;
                        let mut child_medium_stack = medium_stack;
                        apply_medium_transition(&mut child_medium_stack, boundary.transition)?;
                        let mut child_throughput = throughput;
                        for (lane, weight) in transmission_weights.into_iter().enumerate() {
                            child_throughput[lane] *= weight;
                        }
                        if child_throughput
                            .iter()
                            .any(|weight| weight.to_bits() != 0.0_f64.to_bits())
                        {
                            let child = run_child(
                                direction,
                                child_throughput,
                                transmission_previous,
                                child_medium_stack,
                                active_lane,
                                robust_transport::next_rr_branch_tag(rr_branch_tag, 2),
                                roulette.as_deref_mut(),
                            )?;
                            add_xyz(&mut resumed_xyz, child.xyz);
                            if let Some(total) = &mut resumed_contribution_split {
                                total.add_assign(
                                    child.contribution_split.ok_or(TracerError::InvalidInput)?,
                                );
                            }
                        }
                    }
                    break;
                }
                if should_split_spectral_boundary(active_lane, &surface, &boundary, &lambdas)? {
                    let continuations = sample_dispersive_dielectric_lanes(
                        n,
                        wo,
                        surface,
                        &boundary,
                        &lambdas,
                        u1,
                        u2,
                        event_sample,
                    )?;
                    // Split before conditioning on any one wavelength's event.
                    // This also retains support when an interference null at
                    // the hero wavelength leaves companion reflection nonzero,
                    // even with wavelength-independent Snell directions.
                    // Each suffix runs to completion before the next fixed lane,
                    // so at most two states are live. `active_lane` prevents a
                    // child from splitting again.
                    for (lane, continuation) in continuations.into_iter().enumerate() {
                        let Some(continuation) = continuation else {
                            continue;
                        };
                        if throughput[lane].to_bits() == 0.0_f64.to_bits()
                            || continuation.weight.to_bits() == 0.0_f64.to_bits()
                        {
                            continue;
                        }
                        let child_previous_bsdf = previous_after_dielectric_sample(
                            scene,
                            cx,
                            ray_time,
                            connector_previous,
                            prev_origin,
                            &medium_stack,
                            prim_idx,
                            glass,
                            surface,
                            frame,
                            intersection,
                            ray,
                            continuation.direction,
                            continuation.event,
                            false,
                            continuation.pdf,
                            continuation.delta,
                            lambdas[lane],
                        )?;
                        #[cfg(feature = "volumes")]
                        let child_previous_bsdf = PreviousBsdf {
                            volume_emission_competitor: !continuation.delta
                                && match continuation.event {
                                    DielectricEvent::Reflection => has_volume_source_nee,
                                    DielectricEvent::Transmission => transmitted_region
                                        .is_some_and(|region| {
                                            region.has_source_proposal(s.strategy)
                                        }),
                                },
                            ..child_previous_bsdf
                        };
                        let mut child_medium_stack = medium_stack;
                        if continuation.event == DielectricEvent::Transmission {
                            apply_medium_transition(&mut child_medium_stack, boundary.transition)?;
                        }
                        let mut child_throughput = [0.0; PACKET];
                        child_throughput[lane] = throughput[lane] * continuation.weight;
                        let child = trace_path_with_regions(
                            scene,
                            lighting,
                            cx,
                            s,
                            kn,
                            pixel,
                            sample,
                            jx,
                            jy,
                            ul,
                            ray_time,
                            camera_path,
                            capture_primary,
                            path_sobol,
                            Some(SpectralPathState {
                                ray: Ray {
                                    origin: intersection.spawn_boundary_ray(
                                        frame.geometric,
                                        continuation.direction,
                                    )?,
                                    dir: continuation.direction,
                                },
                                throughput: child_throughput,
                                previous_bsdf: Some(child_previous_bsdf),
                                prev_origin: hit.point,
                                segment_origin: hit.point,
                                medium_stack: child_medium_stack,
                                rng,
                                next_depth: depth + 1,
                                active_lane: Some(lane),
                                remaining_smooth_dielectric_splits,
                                rr_branch_tag: robust_transport::next_rr_branch_tag(
                                    rr_branch_tag,
                                    3 + lane as u32,
                                ),
                            }),
                            #[cfg(feature = "volumes")]
                            medium,
                            #[cfg(feature = "photometry")]
                            fixtures,
                            #[cfg(feature = "volumes")]
                            scene_media,
                            roulette.as_deref_mut(),
                        )?;
                        add_xyz(&mut resumed_xyz, child.xyz);
                        if let Some(total) = &mut resumed_contribution_split {
                            total.add_assign(
                                child.contribution_split.ok_or(TracerError::InvalidInput)?,
                            );
                        }
                    }
                    break;
                }
                let Some(sampled) = sample_dielectric_path(
                    n,
                    wo,
                    surface,
                    &boundary,
                    &lambdas,
                    proposal_lane,
                    u1,
                    u2,
                    event_sample,
                )?
                else {
                    break;
                };
                for (lane, weight) in sampled.weights.into_iter().enumerate() {
                    throughput[lane] *= weight;
                }
                let next_previous_bsdf = previous_after_dielectric_sample(
                    scene,
                    cx,
                    ray_time,
                    connector_previous,
                    prev_origin,
                    &medium_stack,
                    prim_idx,
                    glass,
                    surface,
                    frame,
                    intersection,
                    ray,
                    sampled.direction,
                    sampled.event,
                    false,
                    sampled.pdf,
                    sampled.delta,
                    lambdas[proposal_lane],
                )?;
                #[cfg(feature = "volumes")]
                let next_previous_bsdf = PreviousBsdf {
                    volume_emission_competitor: !sampled.delta
                        && match sampled.event {
                            DielectricEvent::Reflection => has_volume_source_nee,
                            DielectricEvent::Transmission => transmitted_region
                                .is_some_and(|region| region.has_source_proposal(s.strategy)),
                        },
                    ..next_previous_bsdf
                };
                if sampled.event == DielectricEvent::Transmission {
                    apply_medium_transition(&mut medium_stack, boundary.transition)?;
                }
                previous_bsdf = Some(next_previous_bsdf);
                prev_origin = hit.point;
                segment_origin = hit.point;
                ray = Ray {
                    origin: intersection.spawn_boundary_ray(frame.geometric, sampled.direction)?,
                    dir: sampled.direction,
                };
            }
            Material::CoatedDiffuse { coating, reflectance } => {
                let Some(sampled) = coated_diffuse::sample(coating, n, wo, u1, u2)? else {
                    break;
                };
                let incident = medium_stack.last().map(|entry| *entry.glass);
                for (lane, &lambda) in lambdas.iter().enumerate() {
                    if throughput[lane] == 0.0 {
                        continue;
                    }
                    coated_diffuse::admit_medium(coating, incident, lambda)?;
                    let rho = reflectance.at(lambda).map_err(|_| TracerError::InvalidInput)?;
                    throughput[lane] *= sampled.weight(coating, rho)?;
                }
                previous_bsdf = Some(PreviousBsdf {
                    #[cfg(feature = "volumes")]
                    volume_emission_competitor: !sampled.delta && has_volume_source_nee,
                    pdf: if sampled.delta {
                        DirectionalPdfPair::delta()
                    } else {
                        DirectionalPdfPair::continuous(sampled.pdf_fwd, sampled.pdf_rev)
                            .ok_or(TracerError::InvalidInput)?
                    },
                    opaque_source_geometric_normal: Some(n),
                    source_boundary_origin: chart_origin_only(intersection.boundary_origin),
                    smooth_slab: None,
                });
                prev_origin = hit.point;
                segment_origin = hit.point;
                ray = Ray {
                    origin: intersection.spawn_boundary_ray(frame.geometric, sampled.direction)?,
                    dir: sampled.direction,
                };
            }
            Material::Conductor { optics, surface } if surface.is_delta() => {
                let wi = smooth_conductor_direction(n, wo)?;
                for (lane, &lambda) in lambdas.iter().enumerate() {
                    let eta = medium_ior(medium_stack.last().map(|entry| *entry.glass), lambda)?;
                    throughput[lane] *= optics.fresnel(lambda, eta, n.dot(wo).clamp(0.0, 1.0))?;
                }
                // The single reflected event has unit probability. Fresnel
                // power stays in throughput, while its solid-angle density
                // is zero. An emitter reached from here has no NEE competitor.
                previous_bsdf = Some(PreviousBsdf {
                    #[cfg(feature = "volumes")]
                    volume_emission_competitor: false,
                    pdf: DirectionalPdfPair::delta(),
                    opaque_source_geometric_normal: Some(n),
                    source_boundary_origin: chart_origin_only(intersection.boundary_origin),
                    smooth_slab: None,
                });
                prev_origin = hit.point;
                segment_origin = hit.point;
                ray = Ray {
                    origin: intersection.spawn_boundary_ray(frame.geometric, wi)?,
                    dir: wi,
                };
            }
            Material::Lambertian { .. }
            | Material::SpectralDiffuse { .. }
            | Material::RoughDiffuse { .. }
            | Material::RoughDiffuseThermal { .. }
            | Material::GrayDiffuseThermal { .. }
            | Material::SpectralDiffuseThermal { .. }
            | Material::Ggx { .. }
            | Material::Conductor { .. }
            | Material::BrushedConductor { .. } => {
                let Some((wi, pdf)) =
                    bsdf_sample(&prim.material, n, wo, u1, u2, brushed_frame.as_ref())
                else {
                    break;
                };
                let cos_s = n.dot(wi).max(0.0);
                if pdf <= 0.0 || cos_s <= 0.0 {
                    break;
                }
                for (k, &l) in lambdas.iter().enumerate() {
                    throughput[k] *= opaque_bsdf_eval(
                        &prim.material,
                        n,
                        wo,
                        wi,
                        l,
                        medium_stack.last().map(|active| *active.glass),
                        brushed_frame.as_ref(),
                    )? * cos_s
                        / pdf;
                }
                previous_bsdf = Some(PreviousBsdf {
                    #[cfg(feature = "volumes")]
                    volume_emission_competitor: has_volume_source_nee,
                    pdf: DirectionalPdfPair::continuous(
                        pdf,
                        bsdf_pdf(&prim.material, n, wi, wo, brushed_frame.as_ref()),
                    )
                    .ok_or(TracerError::InvalidInput)?,
                    opaque_source_geometric_normal: Some(n),
                    source_boundary_origin: chart_origin_only(intersection.boundary_origin),
                    smooth_slab: None,
                });
                prev_origin = hit.point;
                segment_origin = hit.point;
                ray = Ray {
                    origin: intersection.spawn_boundary_ray(frame.geometric, wi)?,
                    dir: wi,
                };
            }
        }
    }
    // Calibrated transport uses one published observer for both normalization
    // and every XYZ contribution. Display callers retain their original fit
    // and arithmetic. The photopic efficacy alone cannot correct a mismatched
    // observer after wavelength-dependent filtering/reflection.
    let to_xyz = |radiance| {
        #[cfg(feature = "photometry")]
        if fixtures.is_some() {
            return photometric::packet_radiance_to_photometric_xyz(radiance, &lambdas, kn);
        }
        packet_radiance_to_xyz(radiance, &lambdas, kn)
    };
    let mut xyz = to_xyz(radiance);
    add_xyz(&mut xyz, resumed_xyz);
    if let Some(rr) = roulette.as_deref_mut()
        && (radiance.iter().any(|v| !v.is_finite() || *v < 0.0)
            || xyz.iter().any(|v| !v.is_finite()))
    {
        rr.non_finite_depth = Some(s.max_depth);
        return Err(TracerError::InvalidInput);
    }
    let contribution_split = contribution_radiance.map(|contributions| {
        let mut split = PathContributionSplit {
            direct_xyz: to_xyz(contributions.direct),
            indirect_xyz: to_xyz(contributions.indirect),
            emission_xyz: to_xyz(contributions.emission),
        };
        split
            .add_assign(resumed_contribution_split.expect("captured recursive contribution split"));
        split
    });
    Ok(PathTraceSample {
        xyz,
        primary,
        // A resumed spectral lane never replaces the outer camera witness.
        spectral_motion: None,
        absolute_time_s: ray_time.map(|time| time.interval.time_at(time.normalized)),
        pixel_jitter: [jx, jy],
        contribution_split,
    })
}

const fn emissive_contribution_class(depth: u32) -> PathContributionClass {
    match depth {
        0 => PathContributionClass::Emission,
        1 => PathContributionClass::Direct,
        _ => PathContributionClass::Indirect,
    }
}

const fn direct_contribution_class(depth: u32) -> PathContributionClass {
    if depth == 0 {
        PathContributionClass::Direct
    } else {
        PathContributionClass::Indirect
    }
}

fn packet_radiance_to_xyz(radiance: [f64; PACKET], lambdas: &[f64], kn: f64) -> [f64; 3] {
    let range = LAMBDA_MAX - LAMBDA_MIN;
    let mut xyz = [0.0; 3];
    for (k, &lambda) in lambdas.iter().enumerate() {
        let weight = radiance[k] * range / PACKET as f64 * kn;
        xyz[0] += weight * cie_x(lambda);
        xyz[1] += weight * cie_y(lambda);
        xyz[2] += weight * cie_z(lambda);
    }
    xyz
}

/// Preserve the exact v1 camera arithmetic as one explicit compatibility
/// branch. In particular, a zero-aperture cinematic camera must call this
/// helper rather than construct and subtract a focus point: those expressions
/// are mathematically equivalent but are not generally bit-equivalent.
fn legacy_camera_ray(camera: &Camera, ndc_x: f64, ndc_y: f64) -> Ray {
    let right = cross(camera.forward, camera.up);
    let dir = unit(Vec3::new(
        camera.forward.x + ndc_x * right.x + ndc_y * camera.up.x,
        camera.forward.y + ndc_x * right.y + ndc_y * camera.up.y,
        camera.forward.z + ndc_x * right.z + ndc_y * camera.up.z,
    ));
    Ray {
        origin: camera.eye,
        dir,
    }
}

fn camera_lens_sample(key: [u32; 2], pixel: u32, sample: u32) -> Result<LensSample, TracerError> {
    let u = philox4x32_10([pixel, sample, CAMERA_LENS_SAMPLE_DOMAIN_V1, 1], key);
    let v = philox4x32_10([pixel, sample, CAMERA_LENS_SAMPLE_DOMAIN_V1, 2], key);
    Ok(LensSample::try_new(u32_unit(u[0]), u32_unit(v[0]))?)
}

fn camera_diffraction_sample(
    key: [u32; 2],
    pixel: u32,
    sample: u32,
) -> Result<LensSample, TracerError> {
    let values = philox4x32_10([pixel, sample, CAMERA_DIFFRACTION_SAMPLE_DOMAIN_V1, 1], key);
    Ok(LensSample::try_new(
        u32_unit(values[0]),
        u32_unit(values[1]),
    )?)
}

fn surface_frame(hit: &Hit, ray: &Ray) -> Result<SurfaceFrame, TracerError> {
    let geometric = hit.normal.ok_or(TracerError::MissingNormal)?;
    if !geometric.x.is_finite()
        || !geometric.y.is_finite()
        || !geometric.z.is_finite()
        || geometric.norm() <= 0.0
    {
        return Err(TracerError::MissingNormal);
    }
    let norm = geometric.norm();
    let geometric_unit = geometric.scale(1.0 / norm);
    let entering = geometric.dot(ray.dir) <= 0.0;
    let oriented = if geometric.dot(ray.dir) > 0.0 {
        geometric.scale(-1.0)
    } else {
        geometric
    };
    Ok(SurfaceFrame {
        oriented,
        geometric: geometric_unit,
        entering,
    })
}

fn boundary_media<'scene>(
    boundary_primitive: usize,
    glass: &'scene DielectricGlass,
    entering: bool,
    stack: &MediumStack<'scene>,
) -> Result<BoundaryMedia<'scene>, TracerError> {
    if entering {
        if stack.len() >= MAX_MEDIUM_STACK_DEPTH {
            return Err(TracerError::MediumStackOverflow);
        }
        if stack
            .iter()
            .any(|entry| entry.boundary_primitive == boundary_primitive)
        {
            return Err(TracerError::MediumStackMismatch {
                boundary_primitive,
                active_boundary: stack.last().map(|entry| entry.boundary_primitive),
            });
        }
        Ok(BoundaryMedia {
            incident: stack.last().map(|entry| *entry.glass),
            transmitted: Some(*glass),
            transition: MediumTransition::Enter(MediumEntry {
                boundary_primitive,
                glass,
            }),
        })
    } else {
        let Some(active) = stack.last() else {
            return Err(TracerError::MediumStackMismatch {
                boundary_primitive,
                active_boundary: None,
            });
        };
        if active.boundary_primitive != boundary_primitive || active.glass != glass {
            return Err(TracerError::MediumStackMismatch {
                boundary_primitive,
                active_boundary: Some(active.boundary_primitive),
            });
        }
        Ok(BoundaryMedia {
            incident: Some(*active.glass),
            transmitted: stack
                .len()
                .checked_sub(2)
                .and_then(|index| stack.get(index))
                .map(|entry| *entry.glass),
            transition: MediumTransition::Exit { boundary_primitive },
        })
    }
}

fn apply_medium_transition<'scene>(
    stack: &mut MediumStack<'scene>,
    transition: MediumTransition<'scene>,
) -> Result<(), TracerError> {
    match transition {
        MediumTransition::Enter(entry) => {
            if stack.len() >= MAX_MEDIUM_STACK_DEPTH
                || stack
                    .iter()
                    .any(|active| active.boundary_primitive == entry.boundary_primitive)
            {
                return Err(if stack.len() >= MAX_MEDIUM_STACK_DEPTH {
                    TracerError::MediumStackOverflow
                } else {
                    TracerError::MediumStackMismatch {
                        boundary_primitive: entry.boundary_primitive,
                        active_boundary: stack.last().map(|active| active.boundary_primitive),
                    }
                });
            }
            stack.push(entry)?;
        }
        MediumTransition::Exit { boundary_primitive } => {
            if stack.last().map(|entry| entry.boundary_primitive) != Some(boundary_primitive) {
                return Err(TracerError::MediumStackMismatch {
                    boundary_primitive,
                    active_boundary: stack.last().map(|entry| entry.boundary_primitive),
                });
            }
            stack.pop();
        }
    }
    Ok(())
}

fn medium_ior(medium: Option<DielectricGlass>, wavelength_nm: f64) -> Result<f64, TracerError> {
    medium.map_or(Ok(1.0), |glass| {
        glass.ior().eval(wavelength_nm).map_err(Into::into)
    })
}

fn medium_transmittance(
    medium: Option<DielectricGlass>,
    wavelength_nm: f64,
    distance_m: f64,
) -> Result<f64, TracerError> {
    medium.map_or(Ok(1.0), |glass| {
        glass
            .absorption_ref()
            .transmittance(wavelength_nm, distance_m)
            .map_err(Into::into)
    })
}

fn attenuate_segment(
    throughput: &mut [f64; PACKET],
    lambdas: &[f64],
    medium_stack: &MediumStack,
    physical_origin: Point3,
    hit: &Hit,
) -> Result<(), TracerError> {
    let Some(active) = medium_stack.last() else {
        return Ok(());
    };
    // Intersection rays are numerically offset from the preceding boundary;
    // absorption is measured from the unshifted physical vertex so the offset
    // cannot silently shorten every path through a thin medium.
    let distance_m = hit.point.delta_from(physical_origin).norm();
    if !distance_m.is_finite() || distance_m < 0.0 {
        return Err(TracerError::Dielectric(DielectricError::InvalidAbsorption));
    }
    for (lane, &lambda) in lambdas.iter().enumerate() {
        if throughput[lane].to_bits() != 0.0_f64.to_bits() {
            throughput[lane] *= active
                .glass
                .absorption_ref()
                .transmittance(lambda, distance_m)?;
        }
    }
    Ok(())
}

fn boundary_direction_is_wavelength_dependent(
    boundary: &BoundaryMedia,
    lambdas: &[f64],
) -> Result<bool, TracerError> {
    let Some((&first, remaining)) = lambdas.split_first() else {
        return Err(TracerError::InvalidInput);
    };
    let first_ratio =
        medium_ior(boundary.incident, first)? / medium_ior(boundary.transmitted, first)?;
    for &lambda in remaining {
        let ratio =
            medium_ior(boundary.incident, lambda)? / medium_ior(boundary.transmitted, lambda)?;
        if ratio.to_bits() != first_ratio.to_bits() {
            return Ok(true);
        }
    }
    Ok(false)
}

fn should_split_dispersive_boundary(
    active_lane: Option<usize>,
    boundary: &BoundaryMedia,
    lambdas: &[f64],
) -> Result<bool, TracerError> {
    if active_lane.is_some() {
        return Ok(false);
    }
    boundary_direction_is_wavelength_dependent(boundary, lambdas)
}

fn should_split_spectral_boundary(
    active_lane: Option<usize>,
    surface: &DielectricSurface,
    boundary: &BoundaryMedia,
    lambdas: &[f64],
) -> Result<bool, TracerError> {
    Ok(should_split_dispersive_boundary(active_lane, boundary, lambdas)?
        || (active_lane.is_none()
            && surface.coating().is_some_and(|coating| coating.periodic().unit_cell()
                .iter().any(|layer| layer.thickness_m() != 0.0))))
}

const fn consume_smooth_dielectric_split(remaining: u8) -> Option<u8> {
    if remaining == 0 {
        None
    } else {
        Some(remaining - 1)
    }
}

#[cfg(test)]
const fn maximum_spectral_suffixes(active_lane: bool, remaining_splits: u8) -> u64 {
    if remaining_splits == 0 {
        // An unsplit packet can still encounter its one stochastic dispersive
        // fan-out after the forced-split budget is exhausted. A lane child can
        // never fan out again.
        if active_lane { 1 } else { PACKET as u64 }
    } else if active_lane {
        // A monochromatic child retains both exact Fresnel suffixes.
        2 * maximum_spectral_suffixes(true, remaining_splits - 1)
    } else {
        let packet_child = maximum_spectral_suffixes(false, remaining_splits - 1);
        let lane_child = maximum_spectral_suffixes(true, remaining_splits - 1);
        // A nondispersive boundary creates two packet children. At a
        // dispersive boundary reflection remains a packet while transmission
        // creates one child per wavelength lane. Take the larger support set.
        let nondispersive = 2 * packet_child;
        let dispersive = packet_child + PACKET as u64 * lane_child;
        if nondispersive > dispersive {
            nondispersive
        } else {
            dispersive
        }
    }
}

#[cfg(test)]
const fn maximum_spectral_traversals(max_depth: u32) -> u64 {
    max_depth as u64 * maximum_spectral_suffixes(false, SMOOTH_DIELECTRIC_SPLIT_BUDGET)
}

/// Sample one complete dielectric continuation for every wavelength at the
/// first dispersive boundary. All lanes share the admitted microfacet and
/// event uniforms as a variance-reducing correlation, but each marginal uses
/// its own Fresnel event probability, Snell direction, throughput, and PDF.
/// Splitting before event conditioning is essential: at an exit boundary one
/// wavelength may undergo TIR while another still has nonzero BTDF support.
#[allow(clippy::too_many_arguments)]
fn sample_dispersive_dielectric_lanes(
    normal: Vec3,
    wo: Vec3,
    surface: DielectricSurface,
    boundary: &BoundaryMedia,
    lambdas: &[f64],
    microfacet_u: f64,
    microfacet_v: f64,
    event_sample: f64,
) -> Result<[Option<DielectricLaneContinuation>; PACKET], TracerError> {
    if lambdas.len() != PACKET || !event_sample.is_finite() || !(0.0..1.0).contains(&event_sample) {
        return Err(TracerError::InvalidInput);
    }
    let mut continuations = [None; PACKET];
    for (lane, &lambda) in lambdas.iter().enumerate() {
        let eta_i = medium_ior(boundary.incident, lambda)?;
        let eta_t = medium_ior(boundary.transmitted, lambda)?;
        let continuation = if let Some(alpha) = surface.roughness_alpha() {
            surface.interface(lambda, boundary.coating_reversed())?.sample_rough(
                normal,
                wo,
                eta_i,
                eta_t,
                alpha,
                microfacet_u,
                microfacet_v,
                event_sample,
            )?
            .map(|sample| DielectricLaneContinuation {
                direction: sample.direction,
                event: sample.event,
                weight: sample.radiance_weight,
                pdf: if sample.delta { 0.0 } else { sample.pdf },
                delta: sample.delta,
            })
        } else {
            let sample = surface.interface(lambda, boundary.coating_reversed())?
                .sample_smooth(normal, wo, eta_i, eta_t, event_sample)?;
            Some(DielectricLaneContinuation {
                direction: sample.direction,
                event: sample.event,
                weight: sample.radiance_weight,
                pdf: 0.0,
                delta: true,
            })
        };
        if let Some(continuation) = continuation {
            if !continuation.weight.is_finite()
                || continuation.weight < 0.0
                || !continuation.pdf.is_finite()
                || continuation.pdf < 0.0
            {
                return Err(TracerError::InvalidInput);
            }
        }
        continuations[lane] = continuation;
    }
    Ok(continuations)
}

#[allow(clippy::too_many_arguments)]
fn sample_dielectric_path(
    normal: Vec3,
    wo: Vec3,
    surface: DielectricSurface,
    boundary: &BoundaryMedia,
    lambdas: &[f64],
    proposal_lane: usize,
    microfacet_u: f64,
    microfacet_v: f64,
    event_sample: f64,
) -> Result<Option<DielectricPathSample>, TracerError> {
    let proposal_lambda = *lambdas
        .get(proposal_lane)
        .ok_or(TracerError::InvalidInput)?;
    let proposal_eta_i = medium_ior(boundary.incident, proposal_lambda)?;
    let proposal_eta_t = medium_ior(boundary.transmitted, proposal_lambda)?;
    if let Some(alpha) = surface.roughness_alpha() {
        let Some(sample) = surface.interface(proposal_lambda, boundary.coating_reversed())?.sample_rough(
            normal,
            wo,
            proposal_eta_i,
            proposal_eta_t,
            alpha,
            microfacet_u,
            microfacet_v,
            event_sample,
        )?
        else {
            return Ok(None);
        };
        let mut weights = [0.0; PACKET];
        if sample.delta {
            weights.fill(sample.radiance_weight);
        } else {
            let sampled_cosine = admitted_unit_dot(normal, sample.direction)
                .abs()
                .clamp(0.0, 1.0);
            for (lane, &lambda) in lambdas.iter().enumerate() {
                let eta_i = medium_ior(boundary.incident, lambda)?;
                let eta_t = medium_ior(boundary.transmitted, lambda)?;
                let evaluation =
                    surface.interface(lambda, boundary.coating_reversed())?
                        .evaluate_rough(normal, wo, sample.direction, eta_i, eta_t, alpha)?;
                weights[lane] = evaluation.value * sampled_cosine / sample.pdf;
            }
        }
        return Ok(Some(DielectricPathSample {
            direction: sample.direction,
            event: sample.event,
            pdf: if sample.delta { 0.0 } else { sample.pdf },
            delta: sample.delta,
            weights,
        }));
    }

    let sample =
        surface.interface(proposal_lambda, boundary.coating_reversed())?
            .sample_smooth(normal, wo, proposal_eta_i, proposal_eta_t, event_sample)?;
    let mut weights = [0.0; PACKET];
    // The dielectric sampler has already admitted and normalized this frame.
    // Clamp the independently recomputed cosine so a final binary64 ulp above
    // one cannot make companion-wavelength Fresnel evaluation refuse.
    let incident_cosine = admitted_unit_dot(normal, wo).clamp(0.0, 1.0);
    for (lane, &lambda) in lambdas.iter().enumerate() {
        let eta_i = medium_ior(boundary.incident, lambda)?;
        let eta_t = medium_ior(boundary.transmitted, lambda)?;
        let fresnel = surface.interface(lambda, boundary.coating_reversed())?
            .fresnel(incident_cosine, eta_i, eta_t)?;
        weights[lane] = match sample.event {
            DielectricEvent::Reflection => fresnel.reflectance / sample.probability,
            DielectricEvent::Transmission => {
                let eta_ratio = eta_i / eta_t;
                fresnel.transmittance * eta_ratio * eta_ratio / sample.probability
            }
        };
    }
    Ok(Some(DielectricPathSample {
        direction: sample.direction,
        event: sample.event,
        pdf: 0.0,
        delta: true,
        weights,
    }))
}

/// Reproduce the dielectric module's normalization after its sampler has
/// admitted the frame; this keeps packet-lane weights on the sampled BSDF's
/// cosine convention without adding a second public validation surface.
fn admitted_unit_dot(left: Vec3, right: Vec3) -> f64 {
    let left = left.scale(1.0 / left.norm());
    let right = right.scale(1.0 / right.norm());
    left.dot(right)
}

impl MeshBoundaryOrigin {
    fn from_triangle(
        mesh: &TriMesh,
        triangle_index: u32,
        barycentric: [f64; 3],
        transform: RigidTransform,
        normal: Vec3,
    ) -> Option<(Self, Point3)> {
        let triangle = mesh.triangles.get(triangle_index as usize)?;
        let vertices = triangle.map(|index| mesh.vertices[index as usize]);
        let mut position = [0.0; 3];
        let mut error = [0.0; 3];
        // Barycentric reconstruction avoids cancellation in origin + t*dir.
        // The componentwise gamma(7) bound follows PBRT 4e §6.8.5; using
        // EPSILON rather than unit roundoff leaves an extra factor of two.
        // https://pbr-book.org/4ed/Shapes/Managing_Rounding_Error
        let gamma7 = 7.0 * f64::EPSILON / (1.0 - 7.0 * f64::EPSILON);
        for axis in 0..3 {
            let terms: [f64; 3] = core::array::from_fn(|i| barycentric[i] * vertices[i][axis]);
            position[axis] = (terms[0] + terms[1]) + terms[2];
            error[axis] = gamma7 * (terms[0].abs() + terms[1].abs() + terms[2].abs());
        }
        let local = Point3::new(position[0], position[1], position[2]);
        let point = transform.transform_point(local);
        if transform != RigidTransform::identity() {
            let axes = [
                transform.transform_vector(Vec3::new(1.0, 0.0, 0.0)),
                transform.transform_vector(Vec3::new(0.0, 1.0, 0.0)),
                transform.transform_vector(Vec3::new(0.0, 0.0, 1.0)),
            ];
            let rotated = [
                axes[0].x.abs() * error[0] + axes[1].x.abs() * error[1] + axes[2].x.abs() * error[2],
                axes[0].y.abs() * error[0] + axes[1].y.abs() * error[1] + axes[2].y.abs() * error[2],
                axes[0].z.abs() * error[0] + axes[1].z.abs() * error[1] + axes[2].z.abs() * error[2],
            ];
            // Include the quaternion rotation and translation arithmetic;
            // tangential world translation does not become normal thickness.
            let gamma64 = 64.0 * f64::EPSILON / (1.0 - 64.0 * f64::EPSILON);
            let local_scale = position.iter().map(|value| value.abs()).sum::<f64>();
            let translation = transform.translation_m();
            for axis in 0..3 {
                error[axis] = rotated[axis] + gamma64 * (local_scale + translation[axis].abs());
            }
        }
        let normal_error = normal.x.abs() * error[0]
            + normal.y.abs() * error[1]
            + normal.z.abs() * error[2];
        ([point.x, point.y, point.z, normal_error].iter().all(|value| value.is_finite())
            && normal_error >= 0.0)
            .then_some((Self { point, normal_error }, local))
    }

    fn reconstruct_instance_hit(
        instance: &GeometryInstance,
        hit: &mut InstanceHit,
    ) -> Option<Self> {
        let SharedGeometry::Mesh(mesh) = instance.geometry() else { return None; };
        let InstanceSurfaceFeature::MeshTriangle { triangle_index, barycentric } = hit.surface_feature
        else { return None; };
        let (origin, local_point) = Self::from_triangle(
            mesh, triangle_index, barycentric, instance.transform(), hit.hit.normal?,
        )?;
        // Keep the original ray parameter for traversal and tie-breaking.
        // The physical world/local vertices must share the feature witness;
        // inverse-transforming the world point would reintroduce cancellation.
        hit.hit.point = origin.point;
        hit.local_hit.point = local_point;
        Some(origin)
    }

    fn spawn(self, normal: Vec3, direction: Vec3) -> Point3 {
        let side = if normal.dot(direction) >= 0.0 { 1.0 } else { -1.0 };
        let signed_normal = normal.scale(side);
        let offset = signed_normal.scale(self.normal_error);
        let outward = |coordinate: f64, displacement: f64, component: f64| {
            let shifted = coordinate + displacement;
            // An exactly representable plane can have zero computed error.
            // Still advance one representable coordinate to choose its side.
            if component > 0.0 { shifted.next_up() }
            else if component < 0.0 { shifted.next_down() }
            else { coordinate }
        };
        Point3::new(
            outward(self.point.x, offset.x, signed_normal.x),
            outward(self.point.y, offset.y, signed_normal.y),
            outward(self.point.z, offset.z, signed_normal.z),
        )
    }
}

fn dielectric_spawn_origin(point: Point3, geometric_normal: Vec3, direction: Vec3) -> Point3 {
    let side = if geometric_normal.dot(direction) >= 0.0 {
        1.0
    } else {
        -1.0
    };
    // Keep the metric displacement independent of world translation, then
    // step each affected coordinate outward so rounding cannot erase it.
    let offset = geometric_normal.scale(side * RAY_EPS);
    Point3::new(
        offset_component(point.x, offset.x),
        offset_component(point.y, offset.y),
        offset_component(point.z, offset.z),
    )
}

fn offset_component(coordinate: f64, offset: f64) -> f64 {
    let shifted = coordinate + offset;
    if offset > 0.0 {
        shifted.next_up()
    } else if offset < 0.0 {
        shifted.next_down()
    } else {
        coordinate
    }
}

fn emissive_hit_weight(
    strategy: DirectStrategy,
    previous_bsdf: Option<PreviousBsdf>,
    designated_light_nee_pdf: Option<f64>,
) -> f64 {
    let Some(previous) = previous_bsdf else {
        return 1.0;
    };
    if previous.pdf.is_delta() {
        return 1.0;
    }
    match strategy {
        DirectStrategy::BsdfOnly => 1.0,
        DirectStrategy::NeeOnly => 0.0,
        DirectStrategy::Mis => designated_light_nee_pdf.map_or(1.0, |nee_pdf| {
            balance_heuristic(1, previous.pdf.forward_solid_angle(), 1, nee_pdf)
        }),
        DirectStrategy::PowerMis => designated_light_nee_pdf.map_or(1.0, |nee_pdf| {
            power_heuristic(1, previous.pdf.forward_solid_angle(), 1, nee_pdf)
        }),
    }
}

impl Settings {
    fn camera_aspect(&self) -> f64 {
        f64::from(self.width) / f64::from(self.height)
    }
}

#[inline]
fn intersect_with_broad_phase(
    scene: &Scene,
    broad_phase: Option<&broad_phase::SceneBroadPhase>,
    cx: &Cx<'_>,
    ray: &Ray,
    ray_time: Option<&PathTime>,
    max_t: Option<f64>,
) -> Result<Option<SceneIntersection>, TracerError> {
    if let Some(bp) = broad_phase {
        bp.intersect(&scene.primitives, cx, ray, ray_time, max_t)
    } else {
        intersect_primitives(&scene.primitives, cx, ray, ray_time, max_t)
    }
}

fn intersect(
    scene: &Scene,
    cx: &Cx<'_>,
    ray: &Ray,
    ray_time: Option<&PathTime>,
) -> Result<Option<SceneIntersection>, TracerError> {
    intersect_primitives(&scene.primitives, cx, ray, ray_time, None)
}

/// Shared geometry traversal for calibrated finite light connections. The
/// legacy tracer passes no override and keeps its original distance policy.
fn intersect_primitives(
    primitives: &[Primitive],
    cx: &Cx<'_>,
    ray: &Ray,
    ray_time: Option<&PathTime>,
    distance_limit: Option<f64>,
) -> Result<Option<SceneIntersection>, TracerError> {
    let mut best: Option<SceneIntersection> = None;
    for (i, prim) in primitives.iter().enumerate() {
        let current_best_t = best.as_ref().map(|current| current.hit.t);
        if let Some(candidate) =
            intersect_primitive(i, prim, cx, ray, ray_time, distance_limit, current_best_t)?
        {
            if scene_hit_precedes(primitives, &candidate, best.as_ref()) {
                best = Some(candidate);
            }
        }
    }
    Ok(best)
}

/// The native leaf is shared by linear and prepared traversal. Keeping its
/// current-best bound and its caller's primitive order preserves mesh hit
/// diagnostics, material frames and coincident-instance tie behavior.
fn intersect_primitive(
    i: usize,
    prim: &Primitive,
    cx: &Cx<'_>,
    ray: &Ray,
    ray_time: Option<&PathTime>,
    distance_limit: Option<f64>,
    current_best_t: Option<f64>,
) -> Result<Option<SceneIntersection>, TracerError> {
    cx.checkpoint()?;
    let mut candidate = match &prim.shape {
        Shape::Mesh(mesh) => mesh
            .intersect_surface_with_cx_bounded(
                cx,
                ray,
                current_best_t.unwrap_or(distance_limit.unwrap_or(f64::INFINITY)),
            )?
            .map(|mut surface_hit| {
                let boundary_origin = surface_hit.hit.normal.and_then(|normal| MeshBoundaryOrigin::from_triangle(
                        mesh, surface_hit.triangle_index, surface_hit.barycentric,
                        RigidTransform::identity(), normal,
                    )).map(|(origin, _)| origin);
                if let Some(origin) = boundary_origin {
                    // Retain the kernel's t for nearest-hit ordering. Recover
                    // physical distances from the unoffset surface witness,
                    // never from a cancelling ray.origin + t * ray.direction.
                    surface_hit.hit.point = origin.point;
                }
                SceneIntersection {
                    primitive_index: i,
                    hit: surface_hit.hit,
                    instance_hit: None,
                    boundary_origin: boundary_origin.map(BoundaryOrigin::Mesh),
                }
            }),
        Shape::Chart(chart) => {
            let (hit, audit) = sphere_trace(
                chart.as_ref(),
                cx,
                ray,
                distance_limit.unwrap_or(1e4),
                TRACE_EPS,
                1.0,
            );
            if matches!(
                audit.termination,
                TraceTermination::Hit | TraceTermination::ResidualLimit | TraceTermination::Miss
            ) && !audit.certified
            {
                return Err(TracerError::UncertifiedTrace);
            }
            match audit.termination {
                TraceTermination::Cancelled => return Err(TracerError::Cancelled),
                TraceTermination::Miss => None,
                TraceTermination::Hit => Some(SceneIntersection {
                    primitive_index: i,
                    hit: hit.ok_or(TracerError::BackendFailure(TraceTermination::Hit))?,
                    instance_hit: None,
                    boundary_origin: None,
                }),
                termination => return Err(TracerError::BackendFailure(termination)),
            }
        }
        Shape::Instance(instance) => {
            let limit = distance_limit.unwrap_or(1e4);
            let t_max = match instance.geometry() {
                SharedGeometry::Mesh(_) => current_best_t.map_or(limit, |t| t.min(limit)),
                SharedGeometry::Chart(_) => limit,
            };
            instance
                .intersect(cx, ray, t_max, TRACE_EPS)?
                .map(|mut instance_hit| {
                    let boundary_origin =
                        MeshBoundaryOrigin::reconstruct_instance_hit(instance, &mut instance_hit);
                    SceneIntersection {
                        primitive_index: i,
                        hit: instance_hit.hit,
                        instance_hit: Some(instance_hit),
                        boundary_origin: boundary_origin.map(BoundaryOrigin::Mesh),
                    }
                })
        }
        Shape::AnimatedInstance(instance) => {
            let time = ray_time.ok_or(TracerError::MissingRayTime)?;
            let limit = distance_limit.unwrap_or(1e4);
            let t_max = match instance.geometry() {
                SharedGeometry::Mesh(_) => current_best_t.map_or(limit, |t| t.min(limit)),
                SharedGeometry::Chart(_) => limit,
            };
            let (instance_hit, boundary_origin) = if let Some(cached) = time
                .cached_animated
                .iter()
                .flatten()
                .find(|cached| cached.primitive_index == i)
            {
                let mut hit = cached.instance.intersect(cx, ray, t_max, TRACE_EPS)?;
                let origin = hit.as_mut().and_then(|hit|
                    MeshBoundaryOrigin::reconstruct_instance_hit(&cached.instance, hit));
                (hit, origin)
            } else {
                let timed_ray = TimedRay::at_normalized(*ray, time.interval, time.normalized);
                let placed = instance.instance_at(cx, timed_ray.absolute_time_s())?;
                let mut hit = placed.intersect(cx, ray, t_max, TRACE_EPS)?;
                let origin = hit.as_mut().and_then(|hit|
                    MeshBoundaryOrigin::reconstruct_instance_hit(&placed, hit));
                (hit, origin)
            };
            instance_hit.map(|instance_hit| SceneIntersection {
                primitive_index: i,
                hit: instance_hit.hit,
                instance_hit: Some(instance_hit),
                boundary_origin: boundary_origin.map(BoundaryOrigin::Mesh),
            })
        }
    };
    if chart_departure::has_chart(&prim.shape) {
        if let Some(hit) = &mut candidate {
            hit.boundary_origin = Some(BoundaryOrigin::UnpreparedChart);
        }
    }
    Ok(candidate)
}

fn scene_hit_precedes(
    primitives: &[Primitive],
    candidate: &SceneIntersection,
    current: Option<&SceneIntersection>,
) -> bool {
    match current {
        None => true,
        Some(best_hit) if candidate.hit.t < best_hit.hit.t => true,
        Some(best_hit)
            if candidate.hit.t.total_cmp(&best_hit.hit.t) == core::cmp::Ordering::Equal =>
        {
            instance_object_id(&primitives[candidate.primitive_index].shape)
                .zip(instance_object_id(
                    &primitives[best_hit.primitive_index].shape,
                ))
                .is_some_and(|(candidate, current)| candidate < current)
        }
        Some(_) => false,
    }
}

#[cfg(all(feature = "photometry", test))]
pub(crate) fn photometric_intersect(
    primitives: &[Primitive],
    cx: &Cx<'_>,
    ray: &Ray,
    distance_m: f64,
) -> Result<Option<(usize, Hit)>, TracerError> {
    intersect_primitives(primitives, cx, ray, None, Some(distance_m))
        .map(|hit| hit.map(|hit| (hit.primitive_index, hit.hit)))
}

/// Evaluate the same spectral opaque material law for a calibrated direct
/// fixture connection in an index-one medium. Photometry admission excludes
/// dielectric and anisotropic tangent-frame materials before this call.
#[cfg(feature = "photometry")]
pub(crate) fn photometric_brdf(
    material: &Material,
    normal: Vec3,
    outgoing: Vec3,
    incoming: Vec3,
    wavelength_nm: f64,
) -> Result<f64, TracerError> {
    opaque_bsdf_eval(
        material,
        normal,
        outgoing,
        incoming,
        wavelength_nm,
        None,
        None,
    )
}

fn validate_scene<'scene>(
    scene: &'scene Scene,
    cx: &Cx<'_>,
    shutter: Option<ShutterInterval>,
) -> Result<SceneLighting<'scene>, TracerError> {
    validate_scene_with_medium_emission(scene, cx, shutter, false)
}

fn validate_scene_with_medium_emission<'scene>(
    scene: &'scene Scene,
    cx: &Cx<'_>,
    shutter: Option<ShutterInterval>,
    has_medium_emission: bool,
) -> Result<SceneLighting<'scene>, TracerError> {
    let mut thermal_emission = false;
    let mut hit_only_emission = false;
    let mut has_dielectric_materials = false;
    for primitive in &scene.primitives {
        cx.checkpoint()?;
        has_dielectric_materials |= matches!(primitive.material, Material::Dielectric { .. });
        if let Some(surface) = primitive.material.thermal_surface() {
            if primitive.emission.is_some() {
                return Err(TracerError::DuplicateThermalEmission);
            }
            thermal_emission |= surface.is_emitting();
        }
        hit_only_emission |=
            matches!(primitive.emission, Some((_, scale)) if scale.is_finite() && scale > 0.0);
    }
    let lighting = if thermal_emission || has_medium_emission {
        AdmittedLighting::with_thermal_surface_emission(
            cx,
            &scene.lights,
            scene.environment.as_ref(),
            thermal_lighting::triangles(scene, cx)?,
            true,
        )?
    } else if hit_only_emission {
        // The flag also carries non-thermal, hit-only emission that camera and BSDF hits add.
        AdmittedLighting::with_thermal_surface_emission(
            cx,
            &scene.lights,
            scene.environment.as_ref(),
            Vec::new(),
            true,
        )?
    } else {
        AdmittedLighting::try_new_cancellable(cx, &scene.lights, scene.environment.as_ref())?
    };
    for light in &scene.lights {
        cx.checkpoint()?;
        let Some(light_primitive) = scene.primitives.get(light.prim) else {
            return Err(TracerError::LightPrimitiveMismatch {
                light_primitive: light.prim,
            });
        };
        if matches!(&light_primitive.shape, Shape::AnimatedInstance(_)) {
            return Err(TracerError::AnimatedLightUnsupported);
        }
        if !rectangle_light_matches_primitive(light, light_primitive) {
            return Err(TracerError::LightPrimitiveMismatch {
                light_primitive: light.prim,
            });
        }
    }
    cx.checkpoint()?;
    let mut object_ids = BTreeSet::new();
    for primitive in &scene.primitives {
        cx.checkpoint()?;
        let Some(object_id) = instance_object_id(&primitive.shape) else {
            continue;
        };
        if !object_ids.insert(object_id) {
            return Err(TracerError::InvalidInstance);
        }
        if let Shape::AnimatedInstance(instance) = &primitive.shape {
            let shutter = shutter.ok_or(TracerError::MissingRayTime)?;
            instance.trajectory().admit_shutter(shutter)?;
        }
    }
    let mut lighting = SceneLighting::from(lighting);
    lighting.has_dielectric_materials = has_dielectric_materials;
    lighting.chart_departure = chart_departure::Prepared::for_scene(scene, cx)?;
    lighting.broad_phase = broad_phase::SceneBroadPhase::for_scene(scene, shutter, cx)?;
    if has_dielectric_materials {
        lighting.initial_media = initial_medium::InitialMedia::try_new(scene, cx)?;
    }
    if thermal_emission {
        let moving = thermal_lighting::MovingThermalLights::try_new(scene, cx)?;
        if !moving.is_empty() {
            lighting.moving = Some(moving);
        }
    }
    cx.checkpoint()?;
    Ok(lighting)
}

fn defocused_exposure_camera<'a>(
    camera_path: CameraPath<'a>,
) -> Result<Option<&'a PhysicalCamera>, CameraError> {
    let CameraPath::Cinematic { camera, exposure } = camera_path else {
        return Ok(None);
    };
    let shot = camera
        .shots()
        .iter()
        .find(|shot| shot.shot_id() == exposure.shot_id())
        .ok_or(CameraError::InvalidShot)?;
    let physical = shot
        .keyframes()
        .first()
        .ok_or(CameraError::InvalidKeyframes)?
        .camera();
    Ok(
        (physical.defocused_diffraction().is_some() || physical.layered_diffraction().is_some())
            .then_some(physical),
    )
}

/// A single depth check on a sampled centre ray cannot detect a partially
/// occluded pupil. This bounded scene class establishes that every primary
/// pupil-to-object segment is clear: all forward geometry shares one axial
/// plane, and all other geometry lies strictly behind the pupil plane.
/// Inspect vertices once per render admission, never once per camera sample.
fn admit_defocused_scene(
    scene: &Scene,
    cx: &Cx<'_>,
    camera_path: CameraPath<'_>,
) -> Result<(), TracerError> {
    let Some(physical) = defocused_exposure_camera(camera_path)? else {
        return Ok(());
    };
    if physical.layered_diffraction().is_some() {
        return admit_layered_diffraction_scene(scene, cx, camera_path, physical);
    }
    let policy = physical
        .defocused_diffraction()
        .ok_or(CameraError::InvalidDiffraction)?;
    let CameraPath::Cinematic { camera, exposure } = camera_path else {
        return Err(CameraError::InvalidDiffraction.into());
    };
    let shot = camera
        .shots()
        .iter()
        .find(|shot| shot.shot_id() == exposure.shot_id())
        .ok_or(CameraError::InvalidShot)?;
    let eye = physical.eye();
    let forward = physical.forward();
    for keyframe in shot.keyframes() {
        cx.checkpoint()?;
        let state = keyframe.camera();
        let other_eye = state.eye();
        let axial_translation = other_eye.delta_from(eye).dot(forward);
        let eye_scale = [eye.x, eye.y, eye.z, other_eye.x, other_eye.y, other_eye.z]
            .into_iter()
            .map(f64::abs)
            .fold(1.0_f64, f64::max);
        if !axial_translation.is_finite()
            || axial_translation.abs() > 128.0 * f64::EPSILON * eye_scale
            || state.forward() != forward
            || state.up() != physical.up()
            || state.right() != physical.right()
        {
            // CameraShot linearly interpolates the eye. Equal axial eye
            // coordinates and a fixed orientation keep both planes invariant
            // throughout a lateral pan; focus racks remain admitted too.
            // Axial motion or rotation needs a different source-plane model.
            return Err(CameraError::InvalidDiffraction.into());
        }
    }
    if policy.object_distance_m().is_some() && scene.environment.is_some() {
        return Err(CameraError::InvalidDiffraction.into());
    }
    let mut object_plane: Option<(f64, f64)> = None;
    for primitive in &scene.primitives {
        cx.checkpoint()?;
        let (mesh, transform): (&TriMesh, Option<RigidTransform>) = match &primitive.shape {
            Shape::Mesh(mesh) => (mesh, None),
            Shape::Instance(instance) => match instance.geometry() {
                SharedGeometry::Mesh(mesh) => (mesh.as_ref(), Some(instance.transform())),
                SharedGeometry::Chart(_) => return Err(CameraError::InvalidDiffraction.into()),
            },
            Shape::Chart(_) | Shape::AnimatedInstance(_) => {
                return Err(CameraError::InvalidDiffraction.into());
            }
        };
        let mut behind_pupil = None;
        for (index, &vertex) in mesh.vertices.iter().enumerate() {
            if index % 256 == 0 {
                cx.checkpoint()?;
            }
            let point = Point3::new(vertex[0], vertex[1], vertex[2]);
            let point = transform.map_or(point, |transform| transform.transform_point(point));
            let depth = point.delta_from(eye).dot(forward);
            let scale = [point.x, point.y, point.z, eye.x, eye.y, eye.z]
                .into_iter()
                .map(f64::abs)
                .fold(1.0_f64, f64::max);
            let roundoff_m = 128.0 * f64::EPSILON * scale;
            if !depth.is_finite() || !roundoff_m.is_finite() || depth.abs() <= roundoff_m {
                return Err(CameraError::InvalidDiffraction.into());
            }
            let behind = depth < 0.0;
            if behind_pupil.is_some_and(|previous| previous != behind) {
                return Err(CameraError::InvalidDiffraction.into());
            }
            behind_pupil = Some(behind);
            if behind {
                continue;
            }
            if policy.object_distance_m().is_none()
                || !matches!(
                    primitive.material,
                    Material::Lambertian { .. }
                        | Material::SpectralDiffuse { .. }
                        | Material::GrayDiffuseThermal { .. }
                        | Material::SpectralDiffuseThermal { .. }
                )
            {
                return Err(CameraError::InvalidDiffraction.into());
            }
            if let Some((plane_depth, plane_roundoff)) = object_plane {
                if (depth - plane_depth).abs() > roundoff_m + plane_roundoff {
                    return Err(CameraError::InvalidDiffraction.into());
                }
            } else {
                object_plane = Some((depth, roundoff_m));
            }
            // Geometric coplanarity above is independent of the optical
            // residual phase budget. A shallow 3D occluder cannot be admitted
            // merely because its phase differs by less than that budget.
            physical.admit_diffraction_depth(Some(point), &[LAMBDA_MIN])?;
        }
    }
    cx.checkpoint()?;
    Ok(())
}

/// Establish pupil-independent visibility across explicitly declared depths.
/// For every near/far pair, the entire far footprint expanded by the complete
/// pupil and lateral camera trajectory must miss the near layer. The bounded
/// rectangle proof can refuse safe scenes; it never replaces partial pupil
/// occlusion with an unchanged, merely depth-conditioned PSF.
fn admit_layered_diffraction_scene(
    scene: &Scene,
    cx: &Cx<'_>,
    camera_path: CameraPath<'_>,
    physical: &PhysicalCamera,
) -> Result<(), TracerError> {
    let policy = physical
        .layered_diffraction()
        .ok_or(CameraError::InvalidDiffraction)?;
    let CameraPath::Cinematic { camera, exposure } = camera_path else {
        return Err(CameraError::InvalidDiffraction.into());
    };
    if scene.environment.is_some() {
        return Err(CameraError::InvalidDiffraction.into());
    }
    let shot = camera
        .shots()
        .iter()
        .find(|shot| shot.shot_id() == exposure.shot_id())
        .ok_or(CameraError::InvalidShot)?;
    let eye = physical.eye();
    let forward = physical.forward();
    let radius = physical.aperture().radius_m();
    let mut pupil_lower = [-radius; 2];
    let mut pupil_upper = [radius; 2];
    let mut axial_roundoff_excursion = 0.0_f64;
    for keyframe in shot.keyframes() {
        cx.checkpoint()?;
        let state = keyframe.camera();
        let other_eye = state.eye();
        let displacement = other_eye.delta_from(eye);
        let axial_translation = displacement.dot(forward);
        let scale = [eye.x, eye.y, eye.z, other_eye.x, other_eye.y, other_eye.z]
            .into_iter()
            .map(f64::abs)
            .fold(1.0_f64, f64::max);
        let roundoff = 128.0 * f64::EPSILON * scale;
        if !axial_translation.is_finite()
            || axial_translation.abs() > roundoff
            || state.forward() != forward
            || state.up() != physical.up()
            || state.right() != physical.right()
        {
            return Err(CameraError::InvalidDiffraction.into());
        }
        axial_roundoff_excursion = axial_roundoff_excursion.max(axial_translation.abs());
        let lateral = [
            displacement.dot(physical.right()),
            displacement.dot(physical.up()),
        ];
        for axis in 0..2 {
            let lo = ((lateral[axis] - radius) - roundoff).next_down();
            let hi = ((lateral[axis] + radius) + roundoff).next_up();
            if !lo.is_finite() || !hi.is_finite() {
                return Err(CameraError::InvalidDiffraction.into());
            }
            pupil_lower[axis] = pupil_lower[axis].min(lo);
            pupil_upper[axis] = pupil_upper[axis].max(hi);
        }
    }
    let mut planes: [Option<ProjectedPupilFootprint>; LayeredDiffraction::MAX_PLANES] =
        [None; LayeredDiffraction::MAX_PLANES];
    for primitive in &scene.primitives {
        cx.checkpoint()?;
        let (mesh, transform): (&TriMesh, Option<RigidTransform>) = match &primitive.shape {
            Shape::Mesh(mesh) => (mesh, None),
            Shape::Instance(instance) => match instance.geometry() {
                SharedGeometry::Mesh(mesh) => (mesh.as_ref(), Some(instance.transform())),
                SharedGeometry::Chart(_) => return Err(CameraError::InvalidDiffraction.into()),
            },
            Shape::Chart(_) | Shape::AnimatedInstance(_) => {
                return Err(CameraError::InvalidDiffraction.into());
            }
        };
        let mut behind_pupil = None;
        let mut primitive_plane = None;
        for (index, &vertex) in mesh.vertices.iter().enumerate() {
            if index % 256 == 0 {
                cx.checkpoint()?;
            }
            let point = Point3::new(vertex[0], vertex[1], vertex[2]);
            let point = transform.map_or(point, |transform| transform.transform_point(point));
            let displacement = point.delta_from(eye);
            let depth = displacement.dot(forward);
            let scale = [point.x, point.y, point.z, eye.x, eye.y, eye.z]
                .into_iter()
                .map(f64::abs)
                .fold(1.0_f64, f64::max);
            let roundoff_m = 128.0 * f64::EPSILON * scale;
            if !depth.is_finite() || depth.abs() <= roundoff_m + axial_roundoff_excursion {
                return Err(CameraError::InvalidDiffraction.into());
            }
            let behind = depth < 0.0;
            if behind_pupil.is_some_and(|previous| previous != behind) {
                return Err(CameraError::InvalidDiffraction.into());
            }
            behind_pupil = Some(behind);
            if behind {
                continue;
            }
            if !matches!(
                primitive.material,
                Material::Lambertian { .. }
                    | Material::SpectralDiffuse { .. }
                    | Material::GrayDiffuseThermal { .. }
                    | Material::SpectralDiffuseThermal { .. }
            ) {
                return Err(CameraError::InvalidDiffraction.into());
            }
            let mut matched = None;
            for (layer, &declared) in policy.object_distances_m().iter().enumerate() {
                let tolerance = roundoff_m + 128.0 * f64::EPSILON * declared.max(1.0);
                if (depth - declared).abs() <= tolerance {
                    if matched.is_some() {
                        return Err(CameraError::InvalidDiffraction.into());
                    }
                    matched = Some(layer);
                }
            }
            let layer = matched.ok_or(CameraError::InvalidDiffraction)?;
            if primitive_plane.is_some_and(|previous| previous != layer) {
                return Err(CameraError::InvalidDiffraction.into());
            }
            primitive_plane = Some(layer);
            physical.admit_diffraction_depth(Some(point), &[LAMBDA_MIN])?;
            let footprint = ProjectedPupilFootprint::point(
                [
                    displacement.dot(physical.right()),
                    displacement.dot(physical.up()),
                    depth,
                ],
                // A numerically lateral keyframe may have a bounded axial
                // roundoff residual. Enclose source coordinates relative to
                // every such pupil plane before the perspective proof.
                roundoff_m + axial_roundoff_excursion,
            )
            .ok_or(CameraError::InvalidDiffraction)?;
            if let Some(existing) = &mut planes[layer] {
                existing.include(footprint);
            } else {
                planes[layer] = Some(footprint);
            }
        }
    }
    for near in 0..policy.object_distances_m().len() {
        cx.checkpoint()?;
        let Some(front) = planes[near] else {
            continue;
        };
        for back in planes
            .iter()
            .take(policy.object_distances_m().len())
            .skip(near + 1)
            .flatten()
        {
            if !front.clears(*back, pupil_lower, pupil_upper) {
                return Err(CameraError::InvalidDiffraction.into());
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn preflight_render<'a>(
    scene: &'a Scene,
    cx: &Cx<'_>,
    settings: &Settings,
    film: Option<&Film>,
    from: u32,
    to: u32,
    shutter: Option<ShutterInterval>,
    camera_path: CameraPath<'_>,
) -> Result<(SceneLighting<'a>, FilmTimeMode), TracerError> {
    preflight_render_with_medium_emission(
        scene,
        cx,
        settings,
        film,
        from,
        to,
        shutter,
        camera_path,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn preflight_render_with_medium_emission<'a>(
    scene: &'a Scene,
    cx: &Cx<'_>,
    settings: &Settings,
    film: Option<&Film>,
    from: u32,
    to: u32,
    shutter: Option<ShutterInterval>,
    camera_path: CameraPath<'_>,
    has_medium_emission: bool,
) -> Result<(SceneLighting<'a>, FilmTimeMode), TracerError> {
    let requested_mode =
        preflight_render_buffers(cx, settings, film, from, to, shutter, camera_path)?;
    admit_defocused_scene(scene, cx, camera_path)?;
    let lighting = validate_scene_with_medium_emission(scene, cx, shutter, has_medium_emission)?;
    cx.checkpoint()?;
    Ok((lighting, requested_mode))
}

/// Admission shared by prepared histories and ordinary single-scene renders.
/// Accepted histories have already validated each state over its own interval.
#[allow(clippy::too_many_arguments)]
fn preflight_render_buffers(
    cx: &Cx<'_>,
    settings: &Settings,
    film: Option<&Film>,
    from: u32,
    to: u32,
    shutter: Option<ShutterInterval>,
    camera_path: CameraPath<'_>,
) -> Result<FilmTimeMode, TracerError> {
    cx.checkpoint()?;
    let expected_len = checked_pixel_len(settings.width, settings.height)?;
    if to < from {
        return Err(TracerError::InvalidRange { from, to });
    }
    let requested_mode = requested_time_mode(shutter, settings.seed, camera_path)?;
    if let Some(film) = film {
        if (film.width, film.height) != (settings.width, settings.height)
            || film.xyz.len() != expected_len
            || film.spp_done != from
        {
            return Err(TracerError::InvalidInput);
        }
        validate_film_time_mode(film, requested_mode)?;
    } else if from != 0 {
        return Err(TracerError::InvalidInput);
    }
    Ok(requested_mode)
}

fn checked_pixel_len(width: u32, height: u32) -> Result<usize, TracerError> {
    let pixel_count = width.checked_mul(height).ok_or(TracerError::InvalidInput)?;
    if pixel_count == 0 {
        return Err(TracerError::InvalidInput);
    }
    usize::try_from(pixel_count).map_err(|_| TracerError::InvalidInput)
}

/// Shared original-geometry/emission predicate for scalar and native optical
/// camera admission. A rectangle is proposal metadata, not another emitter.
pub(crate) fn rectangle_light_matches_primitive(light: &RectLight, primitive: &Primitive) -> bool {
    emissions_match(primitive.emission, Some(light.emission))
        && light_geometry_matches(light, &primitive.shape)
}

fn light_geometry_matches(light: &RectLight, shape: &Shape) -> bool {
    match shape {
        Shape::Mesh(mesh) => rectangle_mesh_matches(light, mesh, |point| point),
        Shape::Instance(instance) => match instance.geometry() {
            SharedGeometry::Mesh(mesh) => {
                let transform = instance.transform();
                rectangle_mesh_matches(light, mesh, |point| transform.transform_point(point))
            }
            SharedGeometry::Chart(_) => false,
        },
        Shape::Chart(_) | Shape::AnimatedInstance(_) => false,
    }
}

fn rectangle_mesh_matches(
    light: &RectLight,
    mesh: &TriMesh,
    to_world: impl Fn(Point3) -> Point3,
) -> bool {
    if mesh.vertices.len() != 4 || mesh.triangles.len() != 2 {
        return false;
    }
    let expected = [
        light.corner,
        light.corner.offset(light.edge_u),
        light.corner.offset(light.edge_u).offset(light.edge_v),
        light.corner.offset(light.edge_v),
    ];
    let edge_scale = light.edge_u.norm().max(light.edge_v.norm());
    let coordinate_scale = expected
        .iter()
        .flat_map(|point| [point.x.abs(), point.y.abs(), point.z.abs()])
        .fold(0.0_f64, f64::max);
    let tolerance =
        RECT_LIGHT_GEOMETRY_REL_TOLERANCE * edge_scale + 8.0 * f64::EPSILON * coordinate_scale;

    let mut actual_to_expected = [usize::MAX; 4];
    let mut expected_used = [false; 4];
    for (actual_index, vertex) in mesh.vertices.iter().enumerate() {
        let actual = to_world(Point3::new(vertex[0], vertex[1], vertex[2]));
        let mut matched = None;
        for (expected_index, expected_point) in expected.iter().enumerate() {
            if !expected_used[expected_index] && points_match(actual, *expected_point, tolerance) {
                if matched.is_some() {
                    return false;
                }
                matched = Some(expected_index);
            }
        }
        let Some(expected_index) = matched else {
            return false;
        };
        expected_used[expected_index] = true;
        actual_to_expected[actual_index] = expected_index;
    }

    let mut topology = [[usize::MAX; 3]; 2];
    for (triangle_index, triangle) in mesh.triangles.iter().enumerate() {
        if triangle
            .iter()
            .any(|index| *index as usize >= actual_to_expected.len())
        {
            return false;
        }
        topology[triangle_index] = triangle.map(|index| actual_to_expected[index as usize]);
        topology[triangle_index].sort_unstable();
        if topology[triangle_index][0] == topology[triangle_index][1]
            || topology[triangle_index][1] == topology[triangle_index][2]
        {
            return false;
        }
    }
    topology.sort_unstable();
    topology == [[0, 1, 2], [0, 2, 3]] || topology == [[0, 1, 3], [1, 2, 3]]
}

fn points_match(left: Point3, right: Point3, tolerance: f64) -> bool {
    [
        (left.x - right.x).abs(),
        (left.y - right.y).abs(),
        (left.z - right.z).abs(),
    ]
    .into_iter()
    .all(|difference| difference.is_finite() && difference <= tolerance)
}

fn emissions_match(
    left: Option<(LiftedSpectrum, f64)>,
    right: Option<(LiftedSpectrum, f64)>,
) -> bool {
    let canonical_bits = |value: f64| {
        if value == 0.0 {
            0.0_f64.to_bits()
        } else {
            value.to_bits()
        }
    };
    match (left, right) {
        (Some((left_spectrum, left_scale)), Some((right_spectrum, right_scale))) => {
            left_spectrum
                .c
                .into_iter()
                .zip(right_spectrum.c)
                .all(|(left, right)| canonical_bits(left) == canonical_bits(right))
                && canonical_bits(left_scale) == canonical_bits(right_scale)
        }
        (None, None) => true,
        (Some(_), None) | (None, Some(_)) => false,
    }
}

fn requested_time_mode(
    shutter: Option<ShutterInterval>,
    stream_identity: u64,
    camera_path: CameraPath<'_>,
) -> Result<FilmTimeMode, TracerError> {
    match (shutter, camera_path) {
        (None, CameraPath::Legacy) => Ok(FilmTimeMode::Static),
        (Some(shutter), CameraPath::Legacy) => Ok(FilmTimeMode::Motion {
            shutter,
            stream_identity,
        }),
        (Some(shutter), CameraPath::Cinematic { exposure, .. }) => Ok(FilmTimeMode::Cinematic {
            shutter,
            stream_identity,
            shot_id: exposure.shot_id(),
        }),
        (None, CameraPath::Cinematic { .. }) => Err(TracerError::InvalidInput),
    }
}

fn validate_film_time_mode(film: &Film, requested: FilmTimeMode) -> Result<(), TracerError> {
    match (film.spp_done, film.time_mode) {
        (0, FilmTimeMode::Uninitialized) => Ok(()),
        (
            0,
            FilmTimeMode::Static | FilmTimeMode::Motion { .. } | FilmTimeMode::Cinematic { .. },
        )
        | (1.., FilmTimeMode::Uninitialized) => Err(TracerError::InvalidInput),
        (_, accepted) if accepted == requested => Ok(()),
        _ => Err(TracerError::ProgressiveTimeModeMismatch),
    }
}

fn instance_object_id(shape: &Shape) -> Option<u64> {
    match shape {
        Shape::Instance(instance) => Some(instance.object_id()),
        Shape::AnimatedInstance(instance) => Some(instance.object_id()),
        Shape::Mesh(_) | Shape::Chart(_) => None,
    }
}

#[cfg(test)]
#[path = "tracer/aspheric_lens_tests.rs"]
mod aspheric_lens_tests;

#[cfg(test)]
mod tests {
    mod sequential_motion;
    mod geometric_motion;

    #[test]
    fn rough_diffuse_proposals_share_thermal_paths_and_reverse_densities() {
        use super::*;
        use crate::rough_diffuse::RoughDiffuseSurface;
        use crate::spectral::SpectralReflectance;
        use crate::thermal_surface::RoughDiffuseThermalSurface;
        let reflectance = SpectralReflectance::table(&[(380.0, 0.4), (780.0, 0.4)]).unwrap();
        let plain = Material::SpectralDiffuse { reflectance };
        for normal in [Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 0.0, -1.0),
            Vec3::new(1.0, -2.0, 3.0)] {
            let normal = normal.scale(1.0 / normal.norm());
            let wo = to_world_all_sphere(normal, [(1.0_f64 - 0.02 * 0.02).sqrt(), 0.0, 0.02]);
            let wo = wo.scale(1.0 / wo.norm());
            for roughness in [0.0, 0.6, 1.0] {
                let surface = RoughDiffuseSurface::try_new(roughness).unwrap();
                let material = Material::RoughDiffuse { reflectance, surface };
                let thermal = Material::RoughDiffuseThermal { surface:
                    RoughDiffuseThermalSurface::try_new(1200.0, reflectance, surface,
                        ContentHash([71; 32])).unwrap() };
                for draw in [[0.0, 0.2], [0.12, 0.1], [0.7, 0.8], [0.9999999, 0.33]] {
                    let sample = bsdf_sample(&material, normal, wo, draw[0], draw[1], None).unwrap();
                    assert_eq!(Some(sample), bsdf_sample(&thermal, normal, wo, draw[0], draw[1], None));
                    let (wi, pdf) = sample;
                    assert!(finite_unit_direction(wi) && normal.dot(wi) > 0.0);
                    assert!((pdf - bsdf_pdf(&material, normal, wo, wi, None)).abs() < 2e-12);
                    let reverse = bsdf_pdf(&material, normal, wi, wo, None);
                    let mu_i = normal.dot(wi).clamp(0.0, 1.0);
                    let mu_o = normal.dot(wo).clamp(0.0, 1.0);
                    let projected = (-mu_i).mul_add(mu_o, wi.dot(wo));
                    assert!((reverse - surface.pdf_admitted(mu_i, mu_o, projected)).abs() < 2e-12);
                    if roughness == 0.0 {
                        assert_eq!(Some(sample), bsdf_sample(&plain, normal, wo, draw[0], draw[1], None));
                        assert_eq!(reverse, bsdf_pdf(&plain, normal, wi, wo, None));
                    }
                }
            }
        }
    }

    #[test]
    fn rough_diffuse_native_bsdf_sampling_spectra_and_identity() {
        use super::*;
        use crate::rough_diffuse::RoughDiffuseSurface;
        use crate::spectral::SpectralReflectance;
        let reflectance = SpectralReflectance::table(&[(380.0, 0.1), (780.0, 0.9)]).unwrap();
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let wo = Vec3::new(0.8, 0.0, 0.6);
        let smooth = Material::SpectralDiffuse { reflectance };
        for roughness in [0.0, 0.5, 1.0] {
            let surface = RoughDiffuseSurface::try_new(roughness).unwrap();
            let material = Material::RoughDiffuse { reflectance, surface };
            assert_ne!(material.content_identity(), smooth.content_identity());
            for draw in [[0.0, 0.2], [0.2, 0.1], [0.8, 0.7], [0.999, 0.3]] {
                let (wi, pdf) = bsdf_sample(&material, normal, wo, draw[0], draw[1], None).unwrap();
                assert!((pdf - bsdf_pdf(&material, normal, wo, wi, None)).abs() < 2e-14);
                for lambda in [400.0, 550.0, 750.0] {
                    let f = opaque_bsdf_eval(&material, normal, wo, wi, lambda, None, None).unwrap();
                    let reverse = opaque_bsdf_eval(&material, normal, wi, wo, lambda, None, None).unwrap();
                    assert!((f-reverse).abs() < 2e-14);
                    let rho = reflectance.at(lambda).unwrap();
                    let expected = surface.brdf(normal.dot(wi), normal.dot(wo),
                        wi.dot(wo)-normal.dot(wi)*normal.dot(wo), rho).unwrap();
                    assert!((f-expected).abs() < 2e-14);
                    if roughness == 0.0 {
                        assert_eq!(f, opaque_bsdf_eval(&smooth, normal, wo, wi, lambda, None, None).unwrap());
                    }
                }
            }
            assert!(opaque_bsdf_eval(&material, normal, wo, normal, 900.0, None, None).is_err());
        }
        assert_ne!(Material::RoughDiffuse { reflectance,
            surface: RoughDiffuseSurface::try_new(0.4).unwrap() }.content_identity(),
            Material::RoughDiffuse { reflectance,
            surface: RoughDiffuseSurface::try_new(0.5).unwrap() }.content_identity());
    }

    use super::*;
    use crate::aov::{CinematicAovLimits, CinematicAovProfile, CinematicAovProvenance};
    use crate::camera::Aperture;
    use crate::dielectric::{BeerLambertAbsorption, CauchyIor};
    use crate::instances::RigidTransform;
    use crate::motion::{ShotTimeBounds, ShutterConvention, ShutterDistribution};
    use crate::spectral::lift_rgb;
    use fs_blake3::hash_domain;
    use fs_exec::{CancelGate, StreamKey};
    use fs_geom::fixtures::SphereChart;

    fn with_test_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
        let gate = CancelGate::new();
        let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
        pool.scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 0x534c_4142_4e45_4531,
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

    fn assert_near(actual: f64, expected: f64, tolerance: f64, context: &str) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{context}: actual={actual:.17e}, expected={expected:.17e}, tolerance={tolerance:.3e}"
        );
    }

    fn test_path_rng(pixel: u32, sample: u32) -> PathRng {
        PathRng {
            pixel,
            sample,
            dim: 1,
            key: [0x0123_4567, 0x89ab_cdef],
            qmc_depth: 0,
            qmc_values: [0.0; PATH_QMC_DIMENSIONS],
            qmc_valid: false,
        }
    }

    #[test]
    fn g0_rectangular_pupils_rekey_continuity_for_equal_diagonals() {
        use crate::camera::CameraProjection;

        let identity = |aperture: Aperture| {
            let camera = PhysicalCamera::try_look_at(
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.0, 0.0, 1.0),
                Vec3::new(0.0, 1.0, 0.0),
                CameraProjection::try_focal_sensor(0.05, 0.024).unwrap(),
                1.0,
                aperture,
            )
            .unwrap();
            let mut hasher = DomainHasher::new("org.frankensim.render.rectangular-camera-test.v1");
            update_physical_camera_continuity(&mut hasher, &camera);
            hasher.finalize()
        };
        // Both Pythagorean rectangles have exactly the same binary64
        // circumradius, but different transmitting areas and diffraction zeros.
        let wide = Aperture::try_rectangular(15.0 / 1024.0, 20.0 / 1024.0, 0.0).unwrap();
        let narrow = Aperture::try_rectangular(7.0 / 1024.0, 24.0 / 1024.0, 0.0).unwrap();
        assert_eq!(wide.radius_m().to_bits(), narrow.radius_m().to_bits());
        let circle = Aperture::try_circular(wide.radius_m()).unwrap();
        let wide_identity = identity(wide.clone());
        assert_ne!(wide_identity, identity(narrow));
        assert_ne!(wide_identity, identity(circle));
        assert_eq!(wide_identity, identity(wide));
    }

    #[test]
    fn g0_paired_pupils_rekey_equal_outer_shapes() {
        use crate::camera::CameraProjection;
        let identity = |aperture: Aperture| {
            let camera = PhysicalCamera::try_look_at(
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.0, 0.0, 1.0),
                Vec3::new(0.0, 1.0, 0.0),
                CameraProjection::try_focal_sensor(0.05, 0.024).unwrap(),
                1.0,
                aperture,
            )
            .unwrap();
            let mut hasher = DomainHasher::new("org.frankensim.render.paired-camera-test.v1");
            update_physical_camera_continuity(&mut hasher, &camera);
            hasher.finalize()
        };
        let first =
            Aperture::try_rectangular_pair(1.0 / 1024.0, 2.0 / 1024.0, 7.0 / 1024.0, 0.0)
                .unwrap();
        let second =
            Aperture::try_rectangular_pair(2.0 / 1024.0, 2.0 / 1024.0, 6.0 / 1024.0, 0.0)
                .unwrap();
        let filled = Aperture::try_rectangular(8.0 / 1024.0, 2.0 / 1024.0, 0.0).unwrap();
        assert_eq!(first.radius_m().to_bits(), second.radius_m().to_bits());
        assert_eq!(first.radius_m().to_bits(), filled.radius_m().to_bits());
        let original = identity(first.clone());
        assert_ne!(original, identity(second));
        assert_ne!(original, identity(filled));
        assert_eq!(original, identity(first));
    }

    #[test]
    fn g0_full_path_qmc_replays_logical_slots_and_decorrelates_bounces() {
        let sobol = Sobol::new(PATH_QMC_DIMENSIONS);
        let mut first = test_path_rng(19, 7);
        let first_pairs = [
            first.path_pair(Some(&sobol), 3, 0),
            first.path_pair(Some(&sobol), 3, 1),
            first.path_pair(Some(&sobol), 3, 2),
        ];
        assert_eq!(
            first.dim, 1,
            "QMC path blocks must not consume Philox draws"
        );

        let mut replay = test_path_rng(19, 7);
        let replay_pairs = [
            replay.path_pair(Some(&sobol), 3, 0),
            replay.path_pair(Some(&sobol), 3, 1),
            replay.path_pair(Some(&sobol), 3, 2),
        ];
        assert_eq!(first_pairs, replay_pairs);

        let mut next_bounce = test_path_rng(19, 7);
        let changed = next_bounce.path_pair(Some(&sobol), 4, 0);
        assert_ne!(first_pairs[0], changed);

        let mut legacy = test_path_rng(19, 7);
        let expected = legacy.next2();
        let mut through_compatibility_path = test_path_rng(19, 7);
        assert_eq!(
            through_compatibility_path.path_pair(None, 3, 0),
            expected,
            "the established Owen-pixel and IID path streams must remain bit-identical"
        );
        assert_eq!(through_compatibility_path.dim, 2);
    }

    #[test]
    fn g0_full_path_qmc_preserves_power_of_two_one_dimensional_strata() {
        let sobol = Sobol::new(PATH_QMC_DIMENSIONS);
        const SAMPLE_COUNT: usize = 16;
        let mut occupancy = [[0_u8; SAMPLE_COUNT]; PATH_QMC_DIMENSIONS];
        for sample in 0..SAMPLE_COUNT as u32 {
            let mut rng = test_path_rng(29, sample);
            for slot in 0..PATH_QMC_PAIR_SLOTS {
                let pair = rng.path_pair(Some(&sobol), 5, slot);
                for (component, value) in [pair.0, pair.1].into_iter().enumerate() {
                    let stratum = (value * SAMPLE_COUNT as f64) as usize;
                    assert!(stratum < SAMPLE_COUNT);
                    occupancy[2 * slot + component][stratum] += 1;
                }
            }
        }
        for dimension in occupancy {
            assert_eq!(dimension, [1; SAMPLE_COUNT]);
        }
    }

    fn two_pixel_uniform_pilot(seed: u64) -> AdaptiveFilm {
        AdaptiveFilm {
            width: 2,
            height: 1,
            xyz: vec![[3.0, 3.0, 3.0], [0.0; 3]],
            mean_xyz_aov: vec![[1.0; 3], [0.0; 3]],
            // Three pilot samples make the first channel's sample variance
            // exactly 16 and every variance of the second pixel exactly zero.
            m2_xyz: vec![[32.0, 0.0, 0.0], [0.0; 3]],
            sample_counts: vec![3, 3],
            decisions: vec![
                AdaptiveDecision::MaximumSamples,
                AdaptiveDecision::MaximumSamples,
            ],
            maximum_samples: 3,
            policy: AdaptiveSamplingConfig::try_new(3, 1, 0.0, 0.0, 0.0).unwrap(),
            sampler: Sampler::OwenSobolFullPath,
            stream_seed: seed,
            semantics_version: ADAPTIVE_SAMPLING_SEMANTICS_VERSION,
            time_mode: FilmTimeMode::Static,
        }
    }

    #[test]
    fn g0_independent_pilot_allocation_is_fixed_clamped_and_seed_separated() {
        let config = IndependentPilotAllocationConfig::try_new(2, 8, 1.0, 0.0, 0.0, 1.0).unwrap();
        let pilot = two_pixel_uniform_pilot(41);
        assert_eq!(
            IndependentPilotSamplePlan::try_from_pilot(&pilot, 41, config),
            Err(IndependentPilotAllocationError::NonIndependentSeed)
        );

        let plan = IndependentPilotSamplePlan::try_from_pilot(&pilot, 73, config).unwrap();
        assert_eq!(plan.sample_counts(), &[8, 2]);
        assert_eq!(plan.total_samples(), 10);
        assert_eq!(plan.pilot_seed(), 41);
        assert_eq!(plan.production_seed(), 73);
        assert_eq!(plan.pilot_sampler(), Sampler::OwenSobolFullPath);
        assert_eq!(
            plan.semantics_version(),
            INDEPENDENT_PILOT_ALLOCATION_SEMANTICS_VERSION
        );

        let matching = Settings {
            width: 2,
            height: 1,
            spp: 8,
            max_depth: 4,
            sampler: Sampler::OwenSobolFullPath,
            strategy: DirectStrategy::Mis,
            seed: 73,
        };
        assert_eq!(plan.validate_settings(&matching), Ok(()));
        assert_eq!(
            plan.validate_settings(&Settings {
                seed: 74,
                ..matching
            }),
            Err(IndependentPilotAllocationError::ProductionSettingsMismatch)
        );
    }

    #[test]
    fn g0_independent_pilot_allocation_refuses_invalid_policy_and_statistics() {
        assert_eq!(
            IndependentPilotAllocationConfig::try_new(0, 8, 0.0, 0.1, 0.01, 1.0),
            Err(IndependentPilotAllocationError::ZeroMinimumSamples)
        );
        assert_eq!(
            IndependentPilotAllocationConfig::try_new(4, 3, 0.0, 0.1, 0.01, 1.0),
            Err(IndependentPilotAllocationError::MaximumBelowMinimum)
        );
        assert_eq!(
            IndependentPilotAllocationConfig::try_new(2, 8, 0.0, 0.1, 0.01, 0.0),
            Err(IndependentPilotAllocationError::InvalidParameter {
                field: "safety_factor"
            })
        );

        let config = IndependentPilotAllocationConfig::try_new(2, 8, 1.0, 0.0, 0.0, 1.0).unwrap();
        let mut invalid = two_pixel_uniform_pilot(41);
        invalid.m2_xyz[0][0] = f64::NAN;
        assert_eq!(
            IndependentPilotSamplePlan::try_from_pilot(&invalid, 73, config),
            Err(IndependentPilotAllocationError::InvalidPilotStatistics)
        );
    }

    #[test]
    fn g0_fixed_plan_production_equals_the_corresponding_uniform_prefixes() {
        let white = lift_rgb([1.0, 1.0, 1.0]);
        let scene = Scene {
            primitives: vec![Primitive {
                shape: Shape::Mesh(horizontal_quad(0.0, 1.0)),
                material: Material::Lambertian { reflectance: white },
                emission: Some((white, 2.0)),
            }],
            lights: vec![RectLight {
                corner: Point3::new(-1.0, -1.0, 0.0),
                edge_u: Vec3::new(2.0, 0.0, 0.0),
                edge_v: Vec3::new(0.0, 2.0, 0.0),
                prim: 0,
                emission: (white, 2.0),
            }],
            environment: None,
            camera: Camera {
                eye: Point3::new(0.0, 0.0, 2.0),
                forward: Vec3::new(0.0, 0.0, -1.0),
                up: Vec3::new(0.0, 1.0, 0.0),
                half_tan: 0.25,
            },
        };
        let physical = PhysicalCamera::try_legacy_compatible(
            scene.camera.eye,
            scene.camera.forward,
            scene.camera.up,
            scene.camera.half_tan,
            2.0,
            Aperture::try_circular(0.0).unwrap(),
        )
        .unwrap();
        let camera = AnimatedCamera::try_static(7, 0.0, 1.0, physical).unwrap();
        let shutter = ShutterInterval::resolve(
            0.5,
            0.0,
            ShutterConvention::FrontLoaded,
            ShutterDistribution::StratifiedCounterV1 { strata: 8 },
            ShotTimeBounds::try_new(0.0, 1.0).unwrap(),
        )
        .unwrap();
        let settings = Settings {
            width: 2,
            height: 1,
            spp: 8,
            max_depth: 1,
            sampler: Sampler::Iid,
            strategy: DirectStrategy::Mis,
            seed: 73,
        };
        let plan = IndependentPilotSamplePlan {
            width: 2,
            height: 1,
            sample_counts: vec![8, 2],
            config: IndependentPilotAllocationConfig::try_new(2, 8, 1.0, 0.0, 0.0, 1.0).unwrap(),
            pilot_seed: 41,
            production_seed: 73,
            pilot_sampler: Sampler::Iid,
            semantics_version: INDEPENDENT_PILOT_ALLOCATION_SEMANTICS_VERSION,
        };
        let execution =
            RenderExecutionConfig::try_new(1, 1, 2, 16 * 1024 * 1024, RunId(9)).unwrap();

        with_test_cx(|cx| {
            let full = render_cinematic_with_execution(
                &scene,
                &camera,
                CutSide::After,
                cx,
                &settings,
                shutter,
                &execution,
            )
            .unwrap();
            let prefix = render_cinematic_with_execution(
                &scene,
                &camera,
                CutSide::After,
                cx,
                &Settings { spp: 2, ..settings },
                shutter,
                &execution,
            )
            .unwrap();
            let aov = render_cinematic_with_independent_pilot_aovs_execution(
                &scene,
                &camera,
                CutSide::After,
                cx,
                &settings,
                plan.clone(),
                shutter,
                CinematicAovConfig::new(
                    CinematicAovProfile::FinalDiagnostic,
                    CinematicAovProvenance::try_new(
                        0,
                        0.5,
                        0.0,
                        1.0,
                        hash_domain("org.frankensim.test.pilot.trajectory", b"trajectory"),
                        hash_domain("org.frankensim.test.pilot.scene", b"scene"),
                        hash_domain("org.frankensim.test.pilot.composition", b"composition"),
                    )
                    .unwrap(),
                    CinematicAovLimits::default(),
                ),
                &execution,
            )
            .unwrap();
            let planned = render_cinematic_with_independent_pilot_execution(
                &scene,
                &camera,
                CutSide::After,
                cx,
                &settings,
                plan,
                shutter,
                &execution,
            )
            .unwrap();
            assert_eq!(planned.film.xyz_sums()[0], full.film.xyz[0]);
            assert_eq!(planned.film.xyz_sums()[1], prefix.film.xyz[1]);
            assert_eq!(planned.film.sample_plan().sample_counts(), &[8, 2]);
            assert_eq!(aov.film.beauty().xyz_sums(), planned.film.xyz_sums());
            assert_eq!(aov.film.beauty().sample_plan().sample_counts(), &[8, 2]);
            assert_eq!(aov.film.denoise_guides().unwrap().width(), 2);
            let decoded = fs_img::read_exr(&aov.film.to_exr().unwrap()).unwrap();
            let samples = decoded
                .channels
                .iter()
                .find(|channel| channel.name == "samples")
                .unwrap();
            assert_eq!(samples.data, [8.0, 2.0]);
            let sample_mode = decoded
                .attributes
                .iter()
                .find(|attribute| attribute.name == "frankensim.render.sampleMode")
                .unwrap();
            assert_eq!(sample_mode.value, b"independent-pilot-fixed-v1");
            let pilot_plan = decoded
                .attributes
                .iter()
                .find(|attribute| attribute.name == "frankensim.render.pilotPlan")
                .unwrap();
            assert!(pilot_plan.value.starts_with(b"version=1;pilotSeed=41;"));
        });
    }

    #[test]
    fn g0_shutter_sample_previous_motion_preserves_phase_across_frame_cadence() {
        let identity = hash_domain("shutter-aligned-motion-reference-test", b"identity");
        let provenance = crate::aov::CinematicAovProvenance::try_new(
            1,
            1.0 / 24.0,
            0.0,
            2.0 / 24.0,
            identity,
            identity,
            identity,
        )
        .unwrap();
        // At 24 fps and a 15-degree back-loaded shutter, frame one covers
        // [47/576, 48/576]. Its midpoint must map to the same phase in frame
        // zero [23/576, 24/576].
        let current_midpoint_s = 47.5 / 576.0;
        let previous_s = shutter_aligned_previous_reference_time(provenance, current_midpoint_s);
        assert_near(
            previous_s,
            23.5 / 576.0,
            f64::EPSILON,
            "previous matched shutter phase",
        );

        let first_frame = crate::aov::CinematicAovProvenance::try_new(
            0,
            0.0,
            0.0,
            1.0 / 24.0,
            identity,
            identity,
            identity,
        )
        .unwrap();
        let first_midpoint_s = 23.5 / 576.0;
        let cut_previous_s = shutter_aligned_previous_reference_time(first_frame, first_midpoint_s);
        assert_eq!(cut_previous_s.to_bits(), first_midpoint_s.to_bits());
    }

    #[test]
    fn equal_ior_slab_connection_is_the_unoccluded_area_estimator_exactly() {
        let source = Point3::new(0.0, 0.0, 0.0);
        let target = Point3::new(0.4, -0.2, 3.0);
        let axis = Vec3::new(0.0, 0.0, 1.0);
        let light_normal = axis;
        let connection =
            slab_connection_to_point(source, target, light_normal, axis, 0.5, 1.0).unwrap();
        let displacement = target.delta_from(source);
        let distance = displacement.norm();
        let direct = displacement.scale(1.0 / distance);
        assert!(parallel_directions(connection.incident_direction, direct));
        assert!(parallel_directions(connection.internal_direction, direct));
        assert_near(
            connection.light_area_jacobian.unwrap(),
            distance * distance / light_normal.dot(direct).abs(),
            2.0e-12,
            "equal-IOR dA/dOmega",
        );
    }

    #[test]
    fn normal_glass_slab_has_the_closed_form_paraxial_jacobian() {
        let source = Point3::new(0.0, 0.0, 0.0);
        let target = Point3::new(0.0, 0.0, 3.0);
        let axis = Vec3::new(0.0, 0.0, 1.0);
        let thickness = 0.6;
        let ratio = 2.0 / 3.0;
        let connection =
            slab_connection_to_point(source, target, axis, axis, thickness, ratio).unwrap();
        assert_eq!(connection.incident_direction, axis);
        assert_eq!(connection.internal_direction, axis);
        let effective_paraxial_distance = 3.0 - thickness + thickness * ratio;
        assert_near(
            connection.light_area_jacobian.unwrap(),
            effective_paraxial_distance * effective_paraxial_distance,
            3.0e-14,
            "normal-incidence slab Jacobian",
        );
    }

    fn slab_ray_plane_endpoint(
        source: Point3,
        direction: Vec3,
        axis: Vec3,
        thickness: f64,
        ratio: f64,
        plane_point: Point3,
        plane_normal: Vec3,
    ) -> Point3 {
        let cosine = axis.dot(direction);
        let tangent = vec_sub(direction, axis.scale(cosine));
        let internal_cosine = (1.0 - ratio * ratio * tangent.dot(tangent)).sqrt();
        let shift = tangent.scale(thickness * (ratio / internal_cosine - 1.0 / cosine));
        let shifted_origin = source.offset(shift);
        let parameter =
            plane_point.delta_from(shifted_origin).dot(plane_normal) / plane_normal.dot(direction);
        shifted_origin.offset(direction.scale(parameter))
    }

    #[test]
    fn finite_light_slab_jacobian_matches_an_independent_ray_differential() {
        let source = Point3::new(-0.2, 0.1, -0.7);
        let target = Point3::new(0.8, -0.35, 2.4);
        let axis = Vec3::new(0.0, 0.0, 1.0);
        let light_normal = unit(Vec3::new(0.15, -0.25, 1.0));
        let thickness = 0.45;
        let ratio = 1.0 / 1.52;
        let connection =
            slab_connection_to_point(source, target, light_normal, axis, thickness, ratio).unwrap();
        let (u, v) = basis_all_sphere(connection.incident_direction);
        let epsilon = 2.0e-6;
        let endpoint = |tangent: Vec3, sign: f64| {
            let perturbed = unit(vec_add(
                connection.incident_direction,
                tangent.scale(sign * epsilon),
            ));
            slab_ray_plane_endpoint(
                source,
                perturbed,
                axis,
                thickness,
                ratio,
                target,
                light_normal,
            )
        };
        let du = endpoint(u, 1.0)
            .delta_from(endpoint(u, -1.0))
            .scale(0.5 / epsilon);
        let dv = endpoint(v, 1.0)
            .delta_from(endpoint(v, -1.0))
            .scale(0.5 / epsilon);
        let finite_difference = cross(du, dv).norm();
        assert_near(
            connection.light_area_jacobian.unwrap(),
            finite_difference,
            2.0e-8 * finite_difference,
            "finite-difference dA/dOmega",
        );
    }

    #[test]
    fn slab_mis_uses_both_fresnel_event_probabilities_without_bias() {
        let nee_pdf = 0.73;
        let source_bsdf_pdf = 0.29;
        let two_interface_transmission_probability = 0.81 * 0.76;
        let nee_weight = slab_nee_mis_weight(
            DirectStrategy::Mis,
            nee_pdf,
            source_bsdf_pdf,
            two_interface_transmission_probability,
            true,
        )
        .unwrap();
        let bsdf_weight = completed_slab_mis_weight(
            DirectStrategy::Mis,
            SmoothSlabExit {
                source_origin: Point3::new(0.0, 0.0, 0.0),
                source_geometric_normal: Vec3::new(0.0, 0.0, 1.0),
                source_boundary_origin: None,
                source_direction: Vec3::new(0.0, 0.0, 1.0),
                source_pdf_solid_angle: source_bsdf_pdf,
                slab: ParallelSlab {
                    boundary_primitive: 0,
                    glass: DielectricGlass::representative_crown(),
                    entry_reference: Point3::new(0.0, 0.0, 0.0),
                    exit_reference: Point3::new(0.0, 0.0, 0.1),
                    axis: Vec3::new(0.0, 0.0, 1.0),
                    thickness_m: 0.1,
                },
                transmission_probability: two_interface_transmission_probability,
            },
            nee_pdf,
        );
        assert_near(
            nee_weight + bsdf_weight,
            1.0,
            2.0 * f64::EPSILON,
            "paired slab MIS weights",
        );
    }

    #[test]
    fn forced_split_mis_density_omits_every_unsampled_event() {
        let entry_t = 0.91;
        let exit_t = 0.83;
        let internal_r = 0.17;
        let trt_physical = entry_t * internal_r * exit_t;
        assert_near(
            competing_dielectric_event_probability([entry_t, exit_t, 1.0], 1).unwrap(),
            exit_t,
            2.0 * f64::EPSILON,
            "forced TT event density",
        );
        assert_near(
            competing_dielectric_event_probability([entry_t, exit_t, 1.0], 0).unwrap(),
            entry_t * exit_t,
            2.0 * f64::EPSILON,
            "sampled TT event density",
        );
        assert_near(
            competing_dielectric_event_probability([entry_t, internal_r, exit_t], 1).unwrap(),
            internal_r * exit_t,
            2.0 * f64::EPSILON,
            "forced TRT event density",
        );
        assert_near(
            competing_dielectric_event_probability([entry_t, internal_r, exit_t], 0).unwrap(),
            entry_t * internal_r * exit_t,
            2.0 * f64::EPSILON,
            "sampled TRT event density",
        );
        assert_eq!(competing_dielectric_event_probability([entry_t, exit_t, 1.0], 2).unwrap(), 1.0);
        assert_eq!(competing_dielectric_event_probability([entry_t, internal_r, exit_t], 2).unwrap(), exit_t);
        // Dividing a full product would lose this surviving support after
        // underflow. Forced events have no roulette probability to remove.
        assert_eq!(competing_dielectric_event_probability([1.0e-200, 1.0e-200, exit_t], 2).unwrap(), exit_t);
        let nee_pdf = 0.37;
        let source_pdf = 0.29;
        for event_probability in [1.0, exit_t, entry_t * exit_t, internal_r * exit_t, trt_physical] {
            for strategy in [DirectStrategy::Mis, DirectStrategy::PowerMis] {
                let nee =
                    slab_nee_mis_weight(strategy, nee_pdf, source_pdf, event_probability, true)
                        .unwrap();
                let bsdf = match strategy {
                    DirectStrategy::Mis => {
                        balance_heuristic(1, source_pdf * event_probability, 1, nee_pdf)
                    }
                    DirectStrategy::PowerMis => {
                        power_heuristic(1, source_pdf * event_probability, 1, nee_pdf)
                    }
                    _ => unreachable!(),
                };
                assert_near(
                    nee + bsdf,
                    1.0,
                    2.0 * f64::EPSILON,
                    "independent forced/sampled event-density MIS partition",
                );
            }
        }
    }

    fn closed_test_slab(z_bottom: f64, z_top: f64) -> TriMesh {
        closed_test_slab_with_extent(z_bottom, z_top, 4.0)
    }

    fn closed_test_slab_with_extent(z_bottom: f64, z_top: f64, half_extent: f64) -> TriMesh {
        let lo = -half_extent;
        let hi = half_extent;
        TriMesh::new(
            vec![
                [lo, lo, z_bottom],
                [hi, lo, z_bottom],
                [hi, hi, z_bottom],
                [lo, hi, z_bottom],
                [lo, lo, z_top],
                [hi, lo, z_top],
                [hi, hi, z_top],
                [lo, hi, z_top],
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

    #[test]
    fn g0_first_smooth_dielectric_boundary_sums_fresnel_branches_without_roulette() {
        with_test_cx(|cx| {
            let white = lift_rgb([1.0; 3]);
            let black = lift_rgb([0.0; 3]);
            let scene = Scene {
                primitives: vec![
                    Primitive {
                        shape: instanced_test_mesh(closed_test_slab(0.0, 0.2), 49),
                        material: Material::Dielectric {
                            glass: DielectricGlass::new(
                                CauchyIor::try_constant(1.5).unwrap(),
                                BeerLambertAbsorption::try_constant(0.0).unwrap(),
                                GlassProvenance::Custom,
                            ),
                            surface: DielectricSurface::SMOOTH,
                        },
                        emission: None,
                    },
                    // The transmitted child terminates on a black absorber
                    // before reaching the slab's second interface, so no
                    // secondary branch can contribute to this fixture.
                    Primitive {
                        shape: Shape::Mesh(horizontal_quad(0.1, 3.0)),
                        material: Material::Lambertian { reflectance: black },
                        emission: None,
                    },
                    // The reflected child reaches a constant emitter behind
                    // the camera. Its contribution must be the physical
                    // Fresnel weight on every sample, not a rare 1/p event.
                    Primitive {
                        shape: Shape::Mesh(horizontal_quad(-2.0, 3.0)),
                        material: Material::Lambertian { reflectance: white },
                        emission: Some((white, 4.0)),
                    },
                ],
                lights: vec![RectLight {
                    corner: Point3::new(-3.0, -3.0, -2.0),
                    edge_u: Vec3::new(6.0, 0.0, 0.0),
                    edge_v: Vec3::new(0.0, 6.0, 0.0),
                    prim: 2,
                    emission: (white, 4.0),
                }],
                environment: None,
                camera: Camera {
                    eye: Point3::new(0.0, 0.0, -1.0),
                    forward: Vec3::new(0.0, 0.0, 1.0),
                    up: Vec3::new(0.0, 1.0, 0.0),
                    half_tan: 0.0,
                },
            };
            let lighting =
                SceneLighting::from(AdmittedLighting::try_new(&scene.lights, None).unwrap());
            let settings = Settings {
                width: 1,
                height: 1,
                spp: 64,
                max_depth: 2,
                sampler: Sampler::Iid,
                strategy: DirectStrategy::BsdfOnly,
                seed: 0x4652_4553_4e45_4c,
            };
            let mut reference = None;
            for sample in 0..settings.spp {
                let traced = trace_path(
                    &scene,
                    &lighting,
                    cx,
                    &settings,
                    1.0 / y_integral(),
                    0,
                    sample,
                    0.5,
                    0.5,
                    0.5,
                    None,
                    CameraPath::Legacy,
                    false,
                    None,
                    None,
                )
                .unwrap();
                assert!(
                    traced
                        .xyz
                        .into_iter()
                        .all(|value| value.is_finite() && value > 0.0)
                );
                if let Some(expected) = reference {
                    assert_eq!(traced.xyz.map(f64::to_bits), expected);
                } else {
                    reference = Some(traced.xyz.map(f64::to_bits));
                }
            }
        });
    }

    #[test]
    fn g0_second_smooth_dielectric_boundary_sums_internal_reflection_without_roulette() {
        with_test_cx(|cx| {
            let white = lift_rgb([1.0; 3]);
            // Retain crown-like dispersion while removing the preset's tint:
            // this fixture isolates exact Fresnel branching, while absorption
            // is covered independently by the dielectric battery.
            let glass = DielectricGlass::new(
                CauchyIor::try_new(1.5046, 0.004_20, 0.0).unwrap(),
                BeerLambertAbsorption::CLEAR,
                GlassProvenance::Custom,
            );
            let emission_scale = 4.0;
            let scene = Scene {
                primitives: vec![
                    Primitive {
                        shape: instanced_test_mesh(closed_test_slab(0.0, 0.2), 50),
                        material: Material::Dielectric {
                            glass,
                            surface: DielectricSurface::SMOOTH,
                        },
                        emission: None,
                    },
                    // This internal emitter is behind the resumed ray, so it
                    // is reached only by the reflection suffix at the slab's
                    // second boundary. It isolates that estimator transition;
                    // it is not intended as a physical luminaire model.
                    Primitive {
                        shape: Shape::Mesh(horizontal_quad(0.05, 0.5)),
                        material: Material::Lambertian { reflectance: white },
                        emission: Some((white, emission_scale)),
                    },
                ],
                lights: vec![RectLight {
                    corner: Point3::new(-0.5, -0.5, 0.05),
                    edge_u: Vec3::new(1.0, 0.0, 0.0),
                    edge_v: Vec3::new(0.0, 1.0, 0.0),
                    prim: 1,
                    emission: (white, emission_scale),
                }],
                environment: None,
                camera: Camera {
                    eye: Point3::new(0.0, 0.0, -1.0),
                    forward: Vec3::new(0.0, 0.0, 1.0),
                    up: Vec3::new(0.0, 1.0, 0.0),
                    half_tan: 0.0,
                },
            };
            let lighting =
                SceneLighting::from(AdmittedLighting::try_new(&scene.lights, None).unwrap());
            let settings = Settings {
                width: 1,
                height: 1,
                spp: 64,
                max_depth: 2,
                sampler: Sampler::Iid,
                strategy: DirectStrategy::BsdfOnly,
                seed: 0x5345_434f_4e44_5254,
            };
            let kn = 1.0 / y_integral();
            let ul = 0.5;
            let hero = LAMBDA_MIN + ul * (LAMBDA_MAX - LAMBDA_MIN);
            let lambdas = hero_wavelength_packet::<PACKET>(hero, LAMBDA_MIN, LAMBDA_MAX);
            let remaining_after_entry =
                consume_smooth_dielectric_split(SMOOTH_DIELECTRIC_SPLIT_BUDGET).unwrap();
            assert_eq!(remaining_after_entry, 1);

            for lane in 0..PACKET {
                let wavelength = lambdas[lane];
                let ior = glass.ior().eval(wavelength).unwrap();
                let entry = fresnel_dielectric(1.0, 1.0, ior).unwrap();
                let exit = fresnel_dielectric(1.0, ior, 1.0).unwrap();
                assert!(!entry.total_internal_reflection);
                assert!(!exit.total_internal_reflection);

                // This is the exact throughput of the corresponding
                // single-wavelength child after the already-forced entry
                // transmission. The reciprocal eta factor is the radiance-
                // transport convention used by the production branch.
                let mut throughput = [0.0; PACKET];
                throughput[lane] = (1.0 - entry.reflectance) * (1.0 / ior) * (1.0 / ior);
                let mut expected_radiance = [0.0; PACKET];
                expected_radiance[lane] =
                    throughput[lane] * exit.reflectance * white.eval(wavelength) * emission_scale;
                let expected_xyz = packet_radiance_to_xyz(expected_radiance, &lambdas, kn);

                let mut medium_stack = MediumStack::new();
                medium_stack
                    .push(MediumEntry {
                        boundary_primitive: 0,
                        glass: &glass,
                    })
                    .unwrap();
                let origin = Point3::new(0.0, 0.0, 0.1);
                let mut reference_bits = None;
                for sample in 0..settings.spp {
                    let traced = trace_path(
                        &scene,
                        &lighting,
                        cx,
                        &settings,
                        kn,
                        0,
                        sample,
                        0.5,
                        0.5,
                        ul,
                        None,
                        CameraPath::Legacy,
                        false,
                        None,
                        Some(SpectralPathState {
                            ray: Ray {
                                origin,
                                dir: Vec3::new(0.0, 0.0, 1.0),
                            },
                            throughput,
                            previous_bsdf: None,
                            prev_origin: origin,
                            segment_origin: origin,
                            medium_stack,
                            rng: PathRng {
                                pixel: 0,
                                sample,
                                dim: 1,
                                key: [0x5345_434f, 0x4e44_5254],
                                qmc_depth: 0,
                                qmc_values: [0.0; PATH_QMC_DIMENSIONS],
                                qmc_valid: false,
                            },
                            next_depth: 0,
                            active_lane: Some(lane),
                            remaining_smooth_dielectric_splits: remaining_after_entry,
                            rr_branch_tag: 0,
                        }),
                    )
                    .unwrap();
                    for channel in 0..3 {
                        assert_relative_close(
                            traced.xyz[channel],
                            expected_xyz[channel],
                            4.0e-12,
                            "second-interface exact Fresnel energy",
                        );
                    }
                    if let Some(expected_bits) = reference_bits {
                        assert_eq!(traced.xyz.map(f64::to_bits), expected_bits);
                    } else {
                        reference_bits = Some(traced.xyz.map(f64::to_bits));
                    }
                }
            }
        });
    }

    fn instanced_test_mesh(mesh: TriMesh, object_id: u64) -> Shape {
        let identity = hash_domain(
            "org.frankensim.fs-render.test.slab-mesh",
            &object_id.to_le_bytes(),
        );
        Shape::Instance(
            GeometryInstance::try_new(
                object_id,
                identity,
                SharedGeometry::mesh(mesh),
                RigidTransform::identity(),
            )
            .unwrap(),
        )
    }

    fn closed_test_wedge() -> TriMesh {
        let lo = -4.0;
        let hi = 4.0;
        TriMesh::new(
            vec![
                [lo, lo, 0.0],
                [hi, lo, 0.0],
                [hi, hi, 0.0],
                [lo, hi, 0.0],
                [lo, lo, 0.2],
                [hi, lo, 0.6],
                [hi, hi, 0.6],
                [lo, hi, 0.2],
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

    fn chamfered_plate_face_mesh() -> TriMesh {
        // An open extrusion of the same eight-edge x/z profile used by the
        // Euler studio's beveled plate. The test intentionally claims only
        // local face geometry, not watertightness of this compact fixture.
        let profile = [
            [-0.95, 0.0],
            [0.95, 0.0],
            [1.0, 0.05],
            [1.0, 0.15],
            [0.95, 0.2],
            [-0.95, 0.2],
            [-1.0, 0.15],
            [-1.0, 0.05],
        ];
        let mut vertices = Vec::with_capacity(2 * profile.len());
        for [x, z] in profile {
            vertices.push([x, -1.0, z]);
            vertices.push([x, 1.0, z]);
        }
        let mut triangles = Vec::with_capacity(2 * profile.len());
        for index in 0..profile.len() {
            let next = (index + 1) % profile.len();
            let a = u32::try_from(2 * index).unwrap();
            let b = a + 1;
            let d = u32::try_from(2 * next).unwrap();
            let c = d + 1;
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
        }
        TriMesh::new(vertices, triangles)
    }

    fn horizontal_quad(z: f64, half_extent: f64) -> TriMesh {
        horizontal_quad_at(z, 0.0, 0.0, half_extent)
    }

    fn horizontal_quad_at(z: f64, center_x: f64, center_y: f64, half_extent: f64) -> TriMesh {
        TriMesh::new(
            vec![
                [center_x - half_extent, center_y - half_extent, z],
                [center_x + half_extent, center_y - half_extent, z],
                [center_x + half_extent, center_y + half_extent, z],
                [center_x - half_extent, center_y + half_extent, z],
            ],
            vec![[0, 1, 2], [0, 2, 3]],
        )
    }

    fn reverse_finite_parallel_face_pair() -> TriMesh {
        // The refracted connection enters the narrow lower patch near x=.492,
        // exits the upper patch near x=.429, and the normal discovery probe
        // from the entry still reaches the upper patch. The corresponding
        // straight source-to-emitter ray crosses x=.505 at z=0 and x=.406 at
        // z=.2, so it genuinely misses both finite interfaces.
        TriMesh::new(
            vec![
                [-1.000, -0.2, 0.0],
                [0.500, -0.2, 0.0],
                [0.500, 0.2, 0.0],
                [-1.000, 0.2, 0.0],
                [0.420, -0.2, 0.2],
                [2.000, -0.2, 0.2],
                [2.000, 0.2, 0.2],
                [0.420, 0.2, 0.2],
            ],
            vec![[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]],
        )
    }

    fn slab_visibility_scene(with_blocker: bool) -> (Scene, PreparedDirectLight) {
        let white = lift_rgb([1.0, 1.0, 1.0]);
        let glass = DielectricGlass::new(
            CauchyIor::try_constant(1.5).unwrap(),
            BeerLambertAbsorption::try_constant(0.0).unwrap(),
            GlassProvenance::Custom,
        );
        let mut primitives = vec![Primitive {
            shape: instanced_test_mesh(closed_test_slab(0.0, 0.2), 1),
            material: Material::Dielectric {
                glass,
                surface: DielectricSurface::SMOOTH,
            },
            emission: None,
        }];
        if with_blocker {
            primitives.push(Primitive {
                shape: Shape::Mesh(horizontal_quad(1.0, 2.0)),
                material: Material::Lambertian { reflectance: white },
                emission: None,
            });
        }
        let light_primitive = primitives.len();
        let emission = (white, 2.0);
        primitives.push(Primitive {
            shape: Shape::Mesh(horizontal_quad(2.0, 2.0)),
            material: Material::Lambertian { reflectance: white },
            emission: Some(emission),
        });
        let source = Point3::new(0.0, 0.0, -1.0);
        let target = Point3::new(0.35, -0.15, 2.0);
        let displacement = target.delta_from(source);
        let distance = displacement.norm();
        let direct = PreparedDirectLight {
            direction: displacement.scale(1.0 / distance),
            emission,
            pdf_solid_angle: 0.8,
            target: DirectLightTarget::Rectangle {
                primitive_index: light_primitive,
                distance_m: distance,
                point: target,
                normal: Vec3::new(0.0, 0.0, 1.0),
            },
        };
        (
            Scene {
                primitives,
                lights: Vec::new(),
                environment: None,
                camera: Camera {
                    eye: source,
                    forward: Vec3::new(0.0, 0.0, 1.0),
                    up: Vec3::new(0.0, 1.0, 0.0),
                    half_tan: 0.0,
                },
            },
            direct,
        )
    }

    #[test]
    fn slab_connection_traces_both_interfaces_and_respects_post_slab_visibility() {
        with_test_cx(|cx| {
            for (with_blocker, expected_visible) in [(false, true), (true, false)] {
                let (scene, direct) = slab_visibility_scene(with_blocker);
                let source = scene.camera.eye;
                let straight_ray = Ray {
                    origin: source.offset(Vec3::new(0.0, 0.0, RAY_EPS)),
                    dir: direct.direction,
                };
                let first = intersect(&scene, cx, &straight_ray, None)
                    .unwrap()
                    .expect("straight sample first reaches the slab");
                assert_eq!(first.primitive_index, 0);
                let slab = discover_parallel_slab(&scene, cx, &straight_ray, first, None).unwrap();
                let lane = trace_parallel_slab_direct_lane(
                    &scene,
                    cx,
                    None,
                    source,
                    Vec3::new(0.0, 0.0, 1.0),
                    None,
                    slab,
                    direct,
                    550.0,
                )
                .unwrap();
                assert_eq!(lane.visible, expected_visible);
                assert!(lane.nee_pdf_solid_angle.is_finite());
                assert!(lane.nee_pdf_solid_angle > 0.0);
                assert_near(
                    lane.radiance_transport,
                    lane.transmission_probability,
                    2.0e-15,
                    "lossless reciprocal eta factors",
                );
            }
        });
    }

    #[test]
    fn environment_slab_connection_preserves_the_external_direction_and_pdf() {
        with_test_cx(|cx| {
            let (mut scene, _) = slab_visibility_scene(false);
            scene.primitives.truncate(1);
            let source = scene.camera.eye;
            let tangent = 0.3_f64;
            let direction = Vec3::new(tangent, 0.0, (1.0 - tangent * tangent).sqrt());
            let direct = PreparedDirectLight {
                direction,
                emission: (lift_rgb([1.0; 3]), 1.0),
                pdf_solid_angle: 0.37,
                target: DirectLightTarget::Environment,
            };
            let straight_ray = Ray {
                origin: source.offset(Vec3::new(0.0, 0.0, RAY_EPS)),
                dir: direction,
            };
            let first = intersect(&scene, cx, &straight_ray, None)
                .unwrap()
                .expect("environment ray first reaches the slab");
            let slab = discover_parallel_slab(&scene, cx, &straight_ray, first, None).unwrap();
            let lane = trace_parallel_slab_direct_lane(
                &scene,
                cx,
                None,
                source,
                Vec3::new(0.0, 0.0, 1.0),
                None,
                slab,
                direct,
                550.0,
            )
            .unwrap();
            assert!(lane.visible);
            assert!(parallel_directions(lane.incident_direction, direction));
            assert_eq!(
                lane.nee_pdf_solid_angle.to_bits(),
                direct.pdf_solid_angle.to_bits(),
                "parallel slab has an identity external angular map"
            );
        });
    }

    #[test]
    fn reverse_environment_slab_pdf_replays_the_forward_straight_shadow_gate() {
        with_test_cx(|cx| {
            let (mut scene, _) = slab_visibility_scene(false);
            scene.primitives.truncate(1);
            let source = scene.camera.eye;
            let tangent = 0.24_f64;
            let direction = Vec3::new(tangent, 0.0, (1.0 - tangent * tangent).sqrt());
            let straight_ray = Ray {
                origin: source.offset(Vec3::new(0.0, 0.0, RAY_EPS)),
                dir: direction,
            };
            let first = intersect(&scene, cx, &straight_ray, None)
                .unwrap()
                .expect("forward environment shadow must first meet the slab");
            let slab = discover_parallel_slab(&scene, cx, &straight_ray, first, None).unwrap();
            let retained_path = SmoothSlabExit {
                source_origin: source,
                source_geometric_normal: Vec3::new(0.0, 0.0, 1.0),
                source_boundary_origin: None,
                source_direction: direction,
                source_pdf_solid_angle: 0.29,
                slab,
                transmission_probability: 0.74,
            };
            let direct_pdf = 0.37;
            assert_eq!(
                completed_slab_environment_nee_pdf(
                    &scene,
                    cx,
                    None,
                    retained_path,
                    direction,
                    direct_pdf,
                    550.0,
                )
                .unwrap()
                .to_bits(),
                direct_pdf.to_bits(),
                "reverse environment MIS must retain the forward-eligible NEE density"
            );
        });
    }

    #[test]
    fn slab_nee_refuses_rough_nonparallel_and_nested_dielectrics() {
        with_test_cx(|cx| {
            let (mut rough_scene, direct) = slab_visibility_scene(false);
            let Material::Dielectric { glass, .. } = rough_scene.primitives[0].material else {
                unreachable!();
            };
            rough_scene.primitives[0].material = Material::Dielectric {
                glass,
                surface: DielectricSurface::try_rough(0.15).unwrap(),
            };
            let source = rough_scene.camera.eye;
            let straight_ray = Ray {
                origin: source.offset(Vec3::new(0.0, 0.0, RAY_EPS)),
                dir: direct.direction,
            };
            let first = intersect(&rough_scene, cx, &straight_ray, None)
                .unwrap()
                .unwrap();
            assert!(matches!(
                discover_parallel_slab(&rough_scene, cx, &straight_ray, first, None),
                Err(TracerError::UnsupportedSlabNee {
                    reason: "first dielectric blocker is rough",
                    ..
                })
            ));

            let (mut wedge_scene, direct) = slab_visibility_scene(false);
            wedge_scene.primitives[0].shape = instanced_test_mesh(closed_test_wedge(), 1);
            let straight_ray = Ray {
                origin: source.offset(Vec3::new(0.0, 0.0, RAY_EPS)),
                dir: direct.direction,
            };
            let first = intersect(&wedge_scene, cx, &straight_ray, None)
                .unwrap()
                .unwrap();
            assert!(matches!(
                discover_parallel_slab(&wedge_scene, cx, &straight_ray, first, None),
                Err(TracerError::UnsupportedSlabNee {
                    reason: "opposite interface is not parallel with reversed orientation",
                    ..
                })
            ));

            let (mut nested_scene, direct) = slab_visibility_scene(true);
            nested_scene.primitives[1].material = Material::Dielectric {
                glass,
                surface: DielectricSurface::SMOOTH,
            };
            let straight_ray = Ray {
                origin: source.offset(Vec3::new(0.0, 0.0, RAY_EPS)),
                dir: direct.direction,
            };
            let first = intersect(&nested_scene, cx, &straight_ray, None)
                .unwrap()
                .unwrap();
            let slab = discover_parallel_slab(&nested_scene, cx, &straight_ray, first, None)
                .expect("first plate remains a supported slab");
            assert!(matches!(
                trace_parallel_slab_direct_lane(
                    &nested_scene,
                    cx,
                    None,
                    source,
                    Vec3::new(0.0, 0.0, 1.0),
                    None,
                    slab,
                    direct,
                    550.0,
                ),
                Err(TracerError::UnsupportedSlabNee {
                    reason: "post-slab connection encountered another dielectric",
                    ..
                })
            ));
        });
    }

    #[test]
    fn nested_medium_opaque_source_omits_optional_slab_nee_without_refusing_path() {
        with_test_cx(|cx| {
            let white = lift_rgb([1.0, 1.0, 1.0]);
            let glass = DielectricGlass::new(
                CauchyIor::try_constant(1.5).unwrap(),
                BeerLambertAbsorption::try_constant(0.0).unwrap(),
                GlassProvenance::Custom,
            );
            let emission = (white, 2.0);
            let light_primitive = 2;
            let scene = Scene {
                primitives: vec![
                    Primitive {
                        // Enclosing medium: the resumed path starts inside it.
                        shape: instanced_test_mesh(
                            closed_test_slab_with_extent(-1.0, 3.0, 8.0),
                            91,
                        ),
                        material: Material::Dielectric {
                            glass,
                            surface: DielectricSurface::SMOOTH,
                        },
                        emission: None,
                    },
                    Primitive {
                        // A second dielectric blocks the straight light sample.
                        shape: instanced_test_mesh(closed_test_slab(0.8, 1.0), 92),
                        material: Material::Dielectric {
                            glass,
                            surface: DielectricSurface::SMOOTH,
                        },
                        emission: None,
                    },
                    Primitive {
                        shape: Shape::Mesh(horizontal_quad(2.0, 2.0)),
                        material: Material::Lambertian { reflectance: white },
                        emission: Some(emission),
                    },
                    Primitive {
                        // The resumed camera ray reaches this opaque source surface
                        // without crossing either dielectric boundary.
                        shape: Shape::Mesh(horizontal_quad(0.0, 4.0)),
                        material: Material::Lambertian { reflectance: white },
                        emission: None,
                    },
                ],
                lights: vec![RectLight {
                    corner: Point3::new(-2.0, -2.0, 2.0),
                    edge_u: Vec3::new(4.0, 0.0, 0.0),
                    edge_v: Vec3::new(0.0, 4.0, 0.0),
                    prim: light_primitive,
                    emission,
                }],
                environment: None,
                camera: Camera {
                    eye: Point3::new(0.0, 0.0, 0.25),
                    forward: Vec3::new(0.0, 0.0, -1.0),
                    up: Vec3::new(0.0, 1.0, 0.0),
                    half_tan: 0.0,
                },
            };
            let lighting =
                SceneLighting::from(AdmittedLighting::try_new(&scene.lights, None).unwrap());
            let settings = Settings {
                width: 1,
                height: 1,
                spp: 1,
                max_depth: 1,
                sampler: Sampler::Iid,
                strategy: DirectStrategy::Mis,
                seed: 0x4e45_5354_4544,
            };
            let mut medium_stack = MediumStack::new();
            medium_stack
                .push(MediumEntry {
                    boundary_primitive: 0,
                    glass: &glass,
                })
                .unwrap();
            let origin = Point3::new(0.0, 0.0, 0.25);
            let result = trace_path(
                &scene,
                &lighting,
                cx,
                &settings,
                1.0 / y_integral(),
                0,
                0,
                0.5,
                0.5,
                0.5,
                None,
                CameraPath::Legacy,
                false,
                None,
                Some(SpectralPathState {
                    ray: Ray {
                        origin,
                        dir: Vec3::new(0.0, 0.0, -1.0),
                    },
                    throughput: [1.0; PACKET],
                    previous_bsdf: None,
                    prev_origin: origin,
                    segment_origin: origin,
                    medium_stack,
                    rng: PathRng {
                        pixel: 0,
                        sample: 0,
                        dim: 1,
                        key: [0, 0],
                        qmc_depth: 0,
                        qmc_values: [0.0; PATH_QMC_DIMENSIONS],
                        qmc_valid: false,
                    },
                    next_depth: 0,
                    active_lane: None,
                    remaining_smooth_dielectric_splits: SMOOTH_DIELECTRIC_SPLIT_BUDGET,
                    rr_branch_tag: 0,
                }),
            );
            let sample = result.expect(
                "unsupported nested-media slab NEE must be omitted, not refuse the BSDF path",
            );
            assert!(sample.xyz.into_iter().all(f64::is_finite));
        });
    }

    #[test]
    fn slab_nee_refuses_a_smooth_chart_sphere_even_on_a_centered_chord() {
        with_test_cx(|cx| {
            let glass = DielectricGlass::representative_crown();
            let geometry_identity = hash_domain(
                "org.frankensim.fs-render.test.slab-chart",
                b"centered-sphere",
            );
            let sphere = GeometryInstance::try_new(
                41,
                geometry_identity,
                SharedGeometry::chart(SphereChart {
                    center: Point3::new(0.0, 0.0, 0.0),
                    radius: 0.5,
                }),
                RigidTransform::identity(),
            )
            .unwrap();
            let scene = Scene {
                primitives: vec![Primitive {
                    shape: Shape::Instance(sphere),
                    material: Material::Dielectric {
                        glass,
                        surface: DielectricSurface::SMOOTH,
                    },
                    emission: None,
                }],
                lights: Vec::new(),
                environment: None,
                camera: Camera {
                    eye: Point3::new(0.0, 0.0, -2.0),
                    forward: Vec3::new(0.0, 0.0, 1.0),
                    up: Vec3::new(0.0, 1.0, 0.0),
                    half_tan: 0.0,
                },
            };
            let ray = Ray {
                origin: scene.camera.eye,
                dir: scene.camera.forward,
            };
            let first = intersect(&scene, cx, &ray, None)
                .unwrap()
                .expect("centered ray must hit the certified sphere chart");
            assert!(matches!(
                discover_parallel_slab(&scene, cx, &ray, first, None),
                Err(TracerError::UnsupportedSlabNee {
                    reason: "first slab interface lacks an instanced triangle-mesh face witness",
                    ..
                })
            ));
            let retained_path = SmoothSlabExit {
                source_origin: scene.camera.eye,
                source_geometric_normal: scene.camera.forward,
                source_boundary_origin: None,
                source_direction: scene.camera.forward,
                source_pdf_solid_angle: 0.25,
                slab: ParallelSlab {
                    boundary_primitive: 0,
                    glass,
                    entry_reference: Point3::new(0.0, 0.0, -0.5),
                    exit_reference: Point3::new(0.0, 0.0, 0.5),
                    axis: Vec3::new(0.0, 0.0, 1.0),
                    thickness_m: 1.0,
                },
                transmission_probability: 0.8,
            };
            assert!(
                replay_forward_slab_eligibility(
                    &scene,
                    cx,
                    None,
                    retained_path,
                    scene.camera.forward,
                )
                .expect("an unsupported forward proposal is not a BSDF-path error")
                .is_none(),
                "the unsupported chart sphere must contribute zero competing NEE density"
            );
        });
    }

    #[test]
    fn paired_mesh_projection_scan_preserves_sequential_bound_bits() {
        let mesh = chamfered_plate_face_mesh();
        let first_axis = unit(Vec3::new(0.3, -0.4, 0.5));
        let second_axis = unit(Vec3::new(-0.2, 0.7, 0.1));
        let first = mesh_projection_bounds(&mesh, first_axis).unwrap();
        let second = mesh_projection_bounds(&mesh, second_axis).unwrap();
        let paired = mesh_projection_bounds_pair(&mesh, first_axis, second_axis).unwrap();

        assert_eq!(
            [paired.0.0.to_bits(), paired.0.1.to_bits()],
            [first.0.to_bits(), first.1.to_bits()]
        );
        assert_eq!(
            [paired.1.0.to_bits(), paired.1.1.to_bits()],
            [second.0.to_bits(), second.1.to_bits()]
        );
    }

    #[test]
    fn slab_nee_admits_chamfered_plate_faces_only_on_the_thin_axis() {
        with_test_cx(|cx| {
            let scene = Scene {
                primitives: vec![Primitive {
                    shape: instanced_test_mesh(chamfered_plate_face_mesh(), 57),
                    material: Material::Dielectric {
                        glass: DielectricGlass::representative_crown(),
                        surface: DielectricSurface::SMOOTH,
                    },
                    emission: None,
                }],
                lights: Vec::new(),
                environment: None,
                camera: Camera {
                    eye: Point3::new(0.0, 0.0, -1.0),
                    forward: Vec3::new(0.0, 0.0, 1.0),
                    up: Vec3::new(0.0, 1.0, 0.0),
                    half_tan: 0.0,
                },
            };
            let central_ray = Ray {
                origin: scene.camera.eye,
                dir: scene.camera.forward,
            };
            let central_hit = intersect(&scene, cx, &central_ray, None)
                .unwrap()
                .expect("central ray must hit the retained lower principal face");
            let slab = discover_parallel_slab(&scene, cx, &central_ray, central_hit, None)
                .expect("central principal faces are the plate's thin-axis slab pair");
            assert_near(slab.thickness_m, 0.2, 4.0 * f64::EPSILON, "plate thickness");

            let bevel_outward = unit(Vec3::new(1.0, 0.0, -1.0));
            let bevel_center = Point3::new(0.975, 0.0, 0.025);
            let bevel_ray = Ray {
                origin: bevel_center.offset(bevel_outward.scale(0.5)),
                dir: bevel_outward.scale(-1.0),
            };
            let bevel_hit = intersect(&scene, cx, &bevel_ray, None)
                .unwrap()
                .expect("normal ray must hit the lower-right chamfer face");
            assert!(matches!(
                discover_parallel_slab(&scene, cx, &bevel_ray, bevel_hit, None),
                Err(TracerError::UnsupportedSlabNee {
                    reason: "first slab interface lacks admitted thin-axis support",
                    ..
                })
            ));

            let side_ray = Ray {
                origin: Point3::new(2.0, 0.0, 0.1),
                dir: Vec3::new(-1.0, 0.0, 0.0),
            };
            let side_hit = intersect(&scene, cx, &side_ray, None)
                .unwrap()
                .expect("normal ray must hit the retained vertical side face");
            assert!(matches!(
                discover_parallel_slab(&scene, cx, &side_ray, side_hit, None),
                Err(TracerError::UnsupportedSlabNee {
                    reason: "first slab interface lacks admitted thin-axis support",
                    ..
                })
            ));
        });
    }

    #[test]
    fn planar_manifold_nee_connects_nonparallel_convex_dielectric_and_replays_pdf() {
        with_test_cx(|cx| {
            let white = lift_rgb([1.0; 3]);
            let glass = DielectricGlass::new(
                CauchyIor::try_constant(1.5).unwrap(),
                BeerLambertAbsorption::try_constant(0.0).unwrap(),
                GlassProvenance::Custom,
            );
            let light_primitive = 1;
            let light = RectLight {
                corner: Point3::new(-2.0, 2.0, 2.0),
                edge_u: Vec3::new(4.0, 0.0, 0.0),
                edge_v: Vec3::new(0.0, -4.0, 0.0),
                prim: light_primitive,
                emission: (white, 8.0),
            };
            let scene = Scene {
                primitives: vec![
                    Primitive {
                        shape: instanced_test_mesh(closed_test_wedge(), 61),
                        material: Material::Dielectric {
                            glass,
                            surface: DielectricSurface::SMOOTH,
                        },
                        emission: None,
                    },
                    Primitive {
                        shape: Shape::Mesh(horizontal_quad(2.0, 2.0)),
                        material: Material::Lambertian { reflectance: white },
                        emission: Some(light.emission),
                    },
                ],
                lights: vec![light],
                environment: None,
                camera: Camera {
                    eye: Point3::new(0.0, 0.0, -1.0),
                    forward: Vec3::new(0.0, 0.0, 1.0),
                    up: Vec3::new(0.0, 1.0, 0.0),
                    half_tan: 0.0,
                },
            };
            let source = Point3::new(0.0, 0.0, -1.0);
            let target = Point3::new(0.7, 0.0, 2.0);
            let displacement = target.delta_from(source);
            let distance = displacement.norm();
            let straight_direction = displacement.scale(1.0 / distance);
            let shadow = Ray {
                origin: source,
                dir: straight_direction,
            };
            let first = intersect(&scene, cx, &shadow, None)
                .unwrap()
                .expect("straight source-to-light ray must enter the wedge");
            assert!(matches!(
                discover_parallel_slab(&scene, cx, &shadow, first, None),
                Err(TracerError::UnsupportedSlabNee { .. })
            ));
            let boundary = discover_planar_manifold_boundary(&scene, &shadow, first, None)
                .expect("closed convex wedge must admit the finite manifold connector");
            let lighting =
                SceneLighting::from(AdmittedLighting::try_new(&scene.lights, None).unwrap());
            let direct_pdf = lighting.rect_mixture_pdf(0, source, target);
            let direct = PreparedDirectLight {
                direction: straight_direction,
                emission: light.emission,
                pdf_solid_angle: direct_pdf,
                target: DirectLightTarget::Rectangle {
                    primitive_index: light_primitive,
                    distance_m: distance,
                    point: target,
                    normal: light.normal(),
                },
            };
            let lanes = trace_planar_manifold_direct_lanes(
                &scene,
                cx,
                None,
                source,
                Vec3::new(0.0, 0.0, 1.0),
                None,
                boundary,
                direct,
                550.0,
            )
            .unwrap();
            assert_eq!(lanes.len(), 1, "convex wedge has one stationary path");
            let lane = lanes[0];
            assert!(lane.visible);
            assert!(lane.nee_pdf_solid_angle > 0.0);
            assert!(lane.radiance_transport > 0.0 && lane.radiance_transport <= 1.0);

            let replayed_pdf = completed_manifold_rectangle_nee_pdf(
                &scene,
                &lighting,
                cx,
                None,
                PlanarManifoldExit {
                    source_origin: source,
                    source_geometric_normal: Vec3::new(0.0, 0.0, 1.0),
                    source_boundary_origin: None,
                    source_direction: lane.incident_direction,
                    source_pdf_solid_angle: 0.25,
                    boundary_primitive: 0,
                    glass,
                    transmission_probability: lane.transmission_probability,
                },
                0,
                target,
                550.0,
            )
            .unwrap();
            assert_eq!(replayed_pdf.to_bits(), lane.nee_pdf_solid_angle.to_bits());
        });
    }

    #[test]
    fn g0_reflected_manifold_cone_cull_keeps_and_separates_exact_boundaries() {
        let eta_glass: f64 = 1.5;
        let inverse_eta = 1.0 / eta_glass;
        let entry_normal = Vec3::new(0.0, 0.0, 1.0);
        let entry_axis = entry_normal.scale(-1.0);

        let reflection_boundary =
            Vec3::new((1.0 - inverse_eta * inverse_eta).sqrt(), 0.0, inverse_eta);
        let reflected_boundary_axis = vec_add(
            reflection_boundary.scale(-2.0 * entry_axis.dot(reflection_boundary)),
            entry_axis,
        );
        assert!(
            reflected_manifold_cones_may_connect(
                entry_normal,
                reflection_boundary,
                reflected_boundary_axis,
                eta_glass,
            ),
            "the reflection-reachability equality must fail open"
        );

        let separated_reflection_z = inverse_eta + 1.0e-6;
        let separated_reflection = Vec3::new(
            (1.0 - separated_reflection_z * separated_reflection_z).sqrt(),
            0.0,
            separated_reflection_z,
        );
        assert!(
            !reflected_manifold_cones_may_connect(
                entry_normal,
                separated_reflection,
                reflected_boundary_axis,
                eta_glass,
            ),
            "a reflection plane strictly outside the entry Snell cone is impossible"
        );

        let reflection_normal = Vec3::new(0.0, 0.0, -1.0);
        let double_angle_cosine = 1.0 - 2.0 * inverse_eta * inverse_eta;
        let exit_boundary = Vec3::new(
            (1.0 - double_angle_cosine * double_angle_cosine).sqrt(),
            0.0,
            double_angle_cosine,
        );
        assert!(
            reflected_manifold_cones_may_connect(
                entry_normal,
                reflection_normal,
                exit_boundary,
                eta_glass,
            ),
            "touching reflected and exit cones must fail open"
        );

        let separated_exit_cosine = double_angle_cosine - 1.0e-6;
        let separated_exit = Vec3::new(
            (1.0 - separated_exit_cosine * separated_exit_cosine).sqrt(),
            0.0,
            separated_exit_cosine,
        );
        assert!(
            !reflected_manifold_cones_may_connect(
                entry_normal,
                reflection_normal,
                separated_exit,
                eta_glass,
            ),
            "strictly separated reflected and exit Snell cones are impossible"
        );
        assert!(reflected_manifold_cones_may_connect(
            entry_normal,
            reflection_normal,
            Vec3::new(0.0, 0.0, 1.0),
            eta_glass,
        ));
    }

    #[test]
    fn reflected_planar_manifold_canonicalizes_second_triangle_for_reverse_mis() {
        with_test_cx(|cx| {
            let white = lift_rgb([1.0; 3]);
            let glass = DielectricGlass::new(
                CauchyIor::try_constant(1.5).unwrap(),
                BeerLambertAbsorption::try_constant(0.0).unwrap(),
                GlassProvenance::Custom,
            );
            // Swapping x and y in the reciprocal kernel's reference fixture
            // places the stationary reflection strictly in x < y: the second
            // triangle of the upper quad, whose canonical support-plane ID is
            // the first triangle.
            let source = Point3::new(0.08, -0.35, -0.9);
            let target = Point3::new(-0.12, 0.55, -0.7);
            let light_primitive = 1;
            let light = RectLight {
                corner: Point3::new(-0.32, 0.75, -0.7),
                edge_u: Vec3::new(0.4, 0.0, 0.0),
                edge_v: Vec3::new(0.0, -0.4, 0.0),
                prim: light_primitive,
                emission: (white, 8.0),
            };
            let scene = Scene {
                primitives: vec![
                    Primitive {
                        shape: instanced_test_mesh(closed_test_slab(0.0, 0.25), 63),
                        material: Material::Dielectric {
                            glass,
                            surface: DielectricSurface::SMOOTH,
                        },
                        emission: None,
                    },
                    Primitive {
                        shape: Shape::Mesh(horizontal_quad_at(-0.7, -0.12, 0.55, 0.2)),
                        material: Material::Lambertian { reflectance: white },
                        emission: Some(light.emission),
                    },
                ],
                lights: vec![light],
                environment: None,
                camera: Camera {
                    eye: Point3::new(-0.35, 0.08, -0.9),
                    forward: Vec3::new(0.0, 0.0, 1.0),
                    up: Vec3::new(0.0, 1.0, 0.0),
                    half_tan: 0.0,
                },
            };
            let displacement = target.delta_from(source);
            let distance = displacement.norm();
            let direction = displacement.scale(1.0 / distance);
            let shadow = Ray {
                origin: source,
                dir: direction,
            };
            assert_eq!(
                intersect(&scene, cx, &shadow, None)
                    .unwrap()
                    .expect("straight chord must reach the sampled light")
                    .primitive_index,
                light_primitive,
                "canonical same-side T-R-T path must not rely on a dielectric blocker"
            );
            let lighting =
                SceneLighting::from(AdmittedLighting::try_new(&scene.lights, None).unwrap());
            let direct_pdf = lighting.rect_mixture_pdf(0, source, target);
            let direct = PreparedDirectLight {
                direction,
                emission: light.emission,
                pdf_solid_angle: direct_pdf,
                target: DirectLightTarget::Rectangle {
                    primitive_index: light_primitive,
                    distance_m: distance,
                    point: target,
                    normal: light.normal(),
                },
            };
            let lanes = trace_reflected_manifold_rectangle_direct_lanes(
                &scene,
                cx,
                None,
                source,
                Vec3::new(0.0, 0.0, 1.0),
                None,
                direct,
                550.0,
            )
            .unwrap();
            let lane = *lanes
                .first()
                .expect("fixture must have a finite T-R-T stationary path");
            let source_normal = Vec3::new(0.0, 0.0, 1.0);
            let entry_ray = Ray {
                origin: dielectric_spawn_origin(source, source_normal, lane.incident_direction),
                dir: lane.incident_direction,
            };
            let entry_hit = intersect(&scene, cx, &entry_ray, None)
                .unwrap()
                .expect("stationary path must enter the slab");
            let entry_frame = surface_frame(&entry_hit.hit, &entry_ray).unwrap();
            let (internal_direction, _) = deterministic_snell_transmission(
                entry_frame.geometric,
                lane.incident_direction,
                1.0,
                1.5,
            )
            .unwrap();
            let reflection_ray = Ray {
                origin: dielectric_spawn_origin(
                    entry_hit.hit.point,
                    entry_frame.geometric,
                    internal_direction,
                ),
                dir: internal_direction,
            };
            let reflection_hit = intersect(&scene, cx, &reflection_ray, None)
                .unwrap()
                .expect("stationary path must reach the upper reflecting face");
            let reflection_frame = surface_frame(&reflection_hit.hit, &reflection_ray).unwrap();
            let actual_triangle = match reflection_hit.instance_hit {
                Some(InstanceHit {
                    surface_feature: InstanceSurfaceFeature::MeshTriangle { triangle_index, .. },
                    ..
                }) => triangle_index,
                _ => panic!("reflection must retain its finite triangle witness"),
            };
            let (geometry, transform) = placed_instanced_geometry(&scene, 0, None).unwrap();
            let SharedGeometry::Mesh(mesh) = geometry else {
                panic!("fixture boundary must remain an instanced mesh");
            };
            let canonical_triangle =
                canonical_support_plane_triangle_index(&mesh, transform, actual_triangle).unwrap();
            assert_eq!(
                actual_triangle, 3,
                "path must hit the quad's second triangle"
            );
            assert_eq!(
                canonical_triangle, 2,
                "upper support plane uses its lowest ID"
            );
            let mut medium_stack = MediumStack::new();
            medium_stack
                .push(MediumEntry {
                    boundary_primitive: 0,
                    glass: &glass,
                })
                .unwrap();
            let reflected_direction = vec_add(
                reflection_frame
                    .geometric
                    .scale(-2.0 * internal_direction.dot(reflection_frame.geometric)),
                internal_direction,
            );
            let reflected_previous = previous_after_dielectric_sample(
                &scene,
                cx,
                None,
                Some(PreviousBsdf {
                    #[cfg(feature = "volumes")]
                    volume_emission_competitor: false,
                    pdf: DirectionalPdfPair::delta(),
                    opaque_source_geometric_normal: None,
                    source_boundary_origin: None,
                    smooth_slab: Some(SmoothSlabPath::ManifoldEntered(PlanarManifoldEntry {
                        source_origin: source,
                        source_geometric_normal: source_normal,
                        source_boundary_origin: None,
                        source_direction: lane.incident_direction,
                        source_pdf_solid_angle: 0.25,
                        boundary_primitive: 0,
                        glass,
                        entry_event_probability: 1.0,
                    })),
                }),
                entry_hit.hit.point,
                &medium_stack,
                0,
                glass,
                DielectricSurface::SMOOTH,
                reflection_frame,
                reflection_hit,
                reflection_ray,
                reflected_direction,
                DielectricEvent::Reflection,
                true,
                0.0,
                true,
                550.0,
            )
            .unwrap();
            let stored_reflection_triangle = match reflected_previous.smooth_slab {
                Some(SmoothSlabPath::ManifoldReflected(path)) => path.reflection_triangle_index,
                _ => panic!("random walk must retain the reflected-manifold marker"),
            };
            assert_eq!(
                stored_reflection_triangle, canonical_triangle,
                "random-walk marker must canonicalize the actual second-triangle hit"
            );
            assert_eq!(
                lane.reflection_triangle_index,
                Some(stored_reflection_triangle),
                "forward NEE must record the same canonical ID as random-walk replay"
            );
            assert!(
                lane.transmission_probability > 0.0 && lane.transmission_probability < 1.0,
                "non-grazing T-R-T event probability must retain a strict Fresnel R factor"
            );
            let replayed_pdf = completed_reflected_manifold_rectangle_nee_pdf(
                &scene,
                &lighting,
                cx,
                None,
                PlanarReflectedManifoldExit {
                    source_origin: source,
                    source_geometric_normal: source_normal,
                    source_boundary_origin: None,
                    source_direction: lane.incident_direction,
                    source_pdf_solid_angle: 0.25,
                    boundary_primitive: 0,
                    glass,
                    reflection_triangle_index: stored_reflection_triangle,
                    event_probability: lane.transmission_probability,
                },
                0,
                target,
                550.0,
            )
            .unwrap();
            assert_eq!(replayed_pdf.to_bits(), lane.nee_pdf_solid_angle.to_bits());
            for strategy in [DirectStrategy::Mis, DirectStrategy::PowerMis] {
                let nee_weight = slab_nee_mis_weight(
                    strategy,
                    lane.nee_pdf_solid_angle,
                    0.25,
                    lane.transmission_probability,
                    true,
                )
                .unwrap();
                let bsdf_weight = completed_reflected_manifold_mis_weight(
                    strategy,
                    PlanarReflectedManifoldExit {
                        source_origin: source,
                        source_geometric_normal: source_normal,
                        source_boundary_origin: None,
                        source_direction: lane.incident_direction,
                        source_pdf_solid_angle: 0.25,
                        boundary_primitive: 0,
                        glass,
                        reflection_triangle_index: stored_reflection_triangle,
                        event_probability: lane.transmission_probability,
                    },
                    replayed_pdf,
                );
                assert_near(
                    nee_weight + bsdf_weight,
                    1.0,
                    4.0 * f64::EPSILON,
                    "forward/reverse reflected-manifold MIS partition",
                );
            }
        });
    }

    #[test]
    fn planar_manifold_environment_connector_has_exact_pdf_and_reverse_replay() {
        with_test_cx(|cx| {
            let white = lift_rgb([1.0; 3]);
            let glass = DielectricGlass::new(
                CauchyIor::try_constant(1.5).unwrap(),
                BeerLambertAbsorption::try_constant(0.0).unwrap(),
                GlassProvenance::Custom,
            );
            let scene = Scene {
                primitives: vec![Primitive {
                    shape: instanced_test_mesh(closed_test_wedge(), 62),
                    material: Material::Dielectric {
                        glass,
                        surface: DielectricSurface::SMOOTH,
                    },
                    emission: None,
                }],
                lights: Vec::new(),
                environment: None,
                camera: Camera {
                    eye: Point3::new(0.0, 0.0, -1.0),
                    forward: Vec3::new(0.0, 0.0, 1.0),
                    up: Vec3::new(0.0, 1.0, 0.0),
                    half_tan: 0.0,
                },
            };
            let source = scene.camera.eye;
            let source_normal = scene.camera.forward;
            let environment_direction = unit(Vec3::new(0.2, 0.05, 1.0));
            let shadow = Ray {
                origin: source.offset(source_normal.scale(RAY_EPS)),
                dir: environment_direction,
            };
            let first = intersect(&scene, cx, &shadow, None)
                .unwrap()
                .expect("straight environment sample must enter the wedge");
            assert!(matches!(
                discover_parallel_slab(&scene, cx, &shadow, first, None),
                Err(TracerError::UnsupportedSlabNee { .. })
            ));
            let boundary = discover_planar_manifold_boundary(&scene, &shadow, first, None)
                .expect("closed convex wedge admits the environment manifold connector");
            let direct_pdf = 0.37;
            let direct = PreparedDirectLight {
                direction: environment_direction,
                emission: (white, 2.0),
                pdf_solid_angle: direct_pdf,
                target: DirectLightTarget::Environment,
            };
            let lanes = trace_planar_manifold_direct_lanes(
                &scene,
                cx,
                None,
                source,
                source_normal,
                None,
                boundary,
                direct,
                550.0,
            )
            .unwrap();
            assert_eq!(lanes.len(), 1, "convex wedge has one stationary path");
            let lane = lanes[0];
            assert!(lane.visible);
            assert!(lane.radiance_transport > 0.0 && lane.radiance_transport <= 1.0);

            let (SharedGeometry::Mesh(mesh), transform) =
                placed_instanced_geometry(&scene, 0, None).unwrap()
            else {
                unreachable!();
            };
            let entry_plane =
                world_triangle_plane(&mesh, transform, boundary.entry_triangle_index).unwrap();
            let exit_plane = world_triangle_plane(&mesh, transform, 2).unwrap();
            let geometry = planar_manifold_connection_to_environment(
                source,
                entry_plane,
                exit_plane,
                environment_direction,
                1.5,
            )
            .unwrap();
            let transparent_limit = planar_manifold_connection_to_environment(
                source,
                entry_plane,
                exit_plane,
                environment_direction,
                1.0,
            )
            .expect("the admitted unit-index limit is an undeviated connector");
            assert!(parallel_directions(
                transparent_limit.incident_direction,
                environment_direction
            ));
            assert_near(
                transparent_limit.target_solid_angle_per_source_solid_angle,
                1.0,
                8.0 * f64::EPSILON,
                "unit-index environment angular map",
            );
            assert!(parallel_directions(
                geometry.incident_direction,
                lane.incident_direction
            ));
            assert_near(
                lane.nee_pdf_solid_angle,
                direct_pdf * geometry.target_solid_angle_per_source_solid_angle,
                2.0e-15,
                "analytic environment angular density",
            );

            let target_tangent = basis_all_sphere(environment_direction).0;
            let target_bitangent = cross(environment_direction, target_tangent);
            let epsilon = 1.0e-5;
            let perturbed_incident = |axis: Vec3, sign: f64| {
                let perturbed = unit(vec_add(environment_direction, axis.scale(sign * epsilon)));
                planar_manifold_connection_to_environment(
                    source,
                    entry_plane,
                    exit_plane,
                    perturbed,
                    1.5,
                )
                .unwrap()
                .incident_direction
            };
            let derivative_tangent = vec_sub(
                perturbed_incident(target_tangent, 1.0),
                perturbed_incident(target_tangent, -1.0),
            )
            .scale(0.5 / epsilon);
            let derivative_bitangent = vec_sub(
                perturbed_incident(target_bitangent, 1.0),
                perturbed_incident(target_bitangent, -1.0),
            )
            .scale(0.5 / epsilon);
            let finite_difference = 1.0
                / geometry
                    .incident_direction
                    .dot(cross(derivative_tangent, derivative_bitangent))
                    .abs();
            assert_near(
                geometry.target_solid_angle_per_source_solid_angle,
                finite_difference,
                3.0e-7 * finite_difference,
                "environment angular Jacobian central difference",
            );

            let retained_path = PlanarManifoldExit {
                source_origin: source,
                source_geometric_normal: source_normal,
                source_boundary_origin: None,
                source_direction: lane.incident_direction,
                source_pdf_solid_angle: 0.25,
                boundary_primitive: 0,
                glass,
                transmission_probability: lane.transmission_probability,
            };
            let replayed_pdf = completed_manifold_environment_nee_pdf(
                &scene,
                cx,
                None,
                retained_path,
                environment_direction,
                direct_pdf,
                550.0,
            )
            .unwrap();
            assert_eq!(replayed_pdf.to_bits(), lane.nee_pdf_solid_angle.to_bits());
            for strategy in [DirectStrategy::Mis, DirectStrategy::PowerMis] {
                let nee_weight = slab_nee_mis_weight(
                    strategy,
                    lane.nee_pdf_solid_angle,
                    retained_path.source_pdf_solid_angle,
                    lane.transmission_probability,
                    true,
                )
                .unwrap();
                let bsdf_weight =
                    completed_manifold_mis_weight(strategy, retained_path, replayed_pdf);
                assert_near(
                    nee_weight + bsdf_weight,
                    1.0,
                    4.0 * f64::EPSILON,
                    "forward/reverse manifold MIS partition",
                );
            }
        });
    }

    fn reverse_edge_fixture(
        cx: &Cx<'_>,
        with_opaque_straight_blocker: bool,
    ) -> (Scene, SmoothSlabExit, Point3) {
        let white = lift_rgb([1.0; 3]);
        let glass = DielectricGlass::new(
            CauchyIor::try_constant(1.5).unwrap(),
            BeerLambertAbsorption::try_constant(0.0).unwrap(),
            GlassProvenance::Custom,
        );
        let source = Point3::new(1.0, 0.0, -1.0);
        let target = Point3::new(-0.485, 0.0, 2.0);
        let source_normal = Vec3::new(0.0, 0.0, 1.0);
        let slab_axis = source_normal;
        let connection =
            slab_connection_to_point(source, target, slab_axis, slab_axis, 0.2, 1.0 / 1.5).unwrap();
        let mut primitives = vec![Primitive {
            shape: instanced_test_mesh(reverse_finite_parallel_face_pair(), 71),
            material: Material::Dielectric {
                glass,
                surface: DielectricSurface::SMOOTH,
            },
            emission: None,
        }];
        if with_opaque_straight_blocker {
            let straight_halfway_x = source.x + (target.x - source.x) / 6.0;
            primitives.push(Primitive {
                shape: Shape::Mesh(horizontal_quad_at(-0.5, straight_halfway_x, 0.0, 1.0e-3)),
                material: Material::Lambertian { reflectance: white },
                emission: None,
            });
        }
        let light_primitive = primitives.len();
        let emission = (white, 1.0);
        primitives.push(Primitive {
            shape: Shape::Mesh(horizontal_quad(2.0, 2.0)),
            material: Material::Lambertian { reflectance: white },
            emission: Some(emission),
        });
        let light = RectLight {
            corner: Point3::new(-2.0, -2.0, 2.0),
            edge_u: Vec3::new(4.0, 0.0, 0.0),
            edge_v: Vec3::new(0.0, 4.0, 0.0),
            prim: light_primitive,
            emission,
        };
        let scene = Scene {
            primitives,
            lights: vec![light],
            environment: None,
            camera: Camera {
                eye: source,
                forward: source_normal,
                up: Vec3::new(0.0, 1.0, 0.0),
                half_tan: 0.0,
            },
        };
        let connected_ray = Ray {
            origin: source.offset(source_normal.scale(RAY_EPS)),
            dir: connection.incident_direction,
        };
        let first = intersect(&scene, cx, &connected_ray, None)
            .unwrap()
            .expect("the physical refracted connection must enter the finite face pair");
        assert_eq!(first.primitive_index, 0);
        let slab = discover_parallel_slab(&scene, cx, &connected_ray, first, None).unwrap();
        (
            scene,
            SmoothSlabExit {
                source_origin: source,
                source_geometric_normal: source_normal,
                source_boundary_origin: None,
                source_direction: connection.incident_direction,
                source_pdf_solid_angle: 0.31,
                slab,
                transmission_probability: 0.72,
            },
            target,
        )
    }

    #[test]
    fn reverse_slab_mis_has_no_competitor_when_the_straight_ray_misses_a_finite_plate() {
        with_test_cx(|cx| {
            let (scene, slab_path, target) = reverse_edge_fixture(cx, false);
            let lighting =
                SceneLighting::from(AdmittedLighting::try_new(&scene.lights, None).unwrap());
            let straight = unit(target.delta_from(slab_path.source_origin));
            let first = intersect(
                &scene,
                cx,
                &Ray {
                    origin: slab_path
                        .source_origin
                        .offset(slab_path.source_geometric_normal.scale(RAY_EPS)),
                    dir: straight,
                },
                None,
            )
            .unwrap()
            .expect("the straight ray must reach the emitter after missing the finite plate");
            assert_eq!(first.primitive_index, scene.lights[0].prim);
            let nee_pdf = completed_slab_rectangle_nee_pdf(
                &scene, &lighting, cx, None, slab_path, 0, target, 550.0,
            )
            .unwrap();
            assert_eq!(nee_pdf.to_bits(), 0.0_f64.to_bits());
            assert_eq!(
                completed_slab_mis_weight(DirectStrategy::Mis, slab_path, nee_pdf).to_bits(),
                1.0_f64.to_bits(),
                "a forward-ineligible slab NEE technique must not downweight the BSDF path"
            );
        });
    }

    #[test]
    fn reverse_slab_mis_has_no_competitor_when_an_opaque_primitive_blocks_the_straight_ray() {
        with_test_cx(|cx| {
            let (scene, slab_path, target) = reverse_edge_fixture(cx, true);
            let lighting =
                SceneLighting::from(AdmittedLighting::try_new(&scene.lights, None).unwrap());
            let straight = unit(target.delta_from(slab_path.source_origin));
            let first = intersect(
                &scene,
                cx,
                &Ray {
                    origin: slab_path
                        .source_origin
                        .offset(slab_path.source_geometric_normal.scale(RAY_EPS)),
                    dir: straight,
                },
                None,
            )
            .unwrap()
            .expect("the straight ray must meet the purpose-built blocker");
            assert_eq!(first.primitive_index, 1);
            assert!(!primitive_is_dielectric(&scene, first.primitive_index));
            let nee_pdf = completed_slab_rectangle_nee_pdf(
                &scene, &lighting, cx, None, slab_path, 0, target, 550.0,
            )
            .unwrap();
            assert_eq!(nee_pdf.to_bits(), 0.0_f64.to_bits());
            assert_eq!(
                completed_slab_mis_weight(DirectStrategy::Mis, slab_path, nee_pdf).to_bits(),
                1.0_f64.to_bits(),
                "an opaque-first straight shadow must remove the slab NEE competitor"
            );
        });
    }

    #[test]
    fn aov_albedo_cache_preserves_direct_spectral_round_trip_bits() {
        let reflectance = lift_rgb([0.2, 0.4, 0.8]);
        let material = Material::Lambertian { reflectance };
        let direct = reflectance.rgb().map(|value| value.clamp(0.0, 1.0));
        let cache = AovAlbedoCache::try_new(2, true).unwrap();
        let first = cache.get(0, material).unwrap().unwrap();
        let second = cache.get(0, material).unwrap().unwrap();

        assert_eq!(first.map(f64::to_bits), direct.map(f64::to_bits));
        assert_eq!(second.map(f64::to_bits), direct.map(f64::to_bits));
        assert_eq!(
            cache
                .get(
                    1,
                    Material::Dielectric {
                        glass: DielectricGlass::representative_crown(),
                        surface: DielectricSurface::SMOOTH,
                    },
                )
                .unwrap(),
            None
        );
    }

    #[test]
    fn material_content_identity_is_deterministic_and_value_complete() {
        let reflectance = lift_rgb([0.2, 0.4, 0.8]);
        let diffuse = Material::Lambertian { reflectance };
        let smoother = Material::Ggx {
            reflectance,
            alpha: 0.1,
        };
        let rougher = Material::Ggx {
            reflectance,
            alpha: 0.2,
        };

        assert_eq!(diffuse.content_identity(), diffuse.content_identity());
        assert_ne!(diffuse.content_identity(), smoother.content_identity());
        assert_ne!(smoother.content_identity(), rougher.content_identity());
    }

    #[test]
    fn sellmeier_material_identity_retains_original_source_band() {
        use crate::dielectric::SellmeierIor;

        let make = |ior| Material::Dielectric {
            glass: DielectricGlass::new(ior, BeerLambertAbsorption::CLEAR, GlassProvenance::Custom),
            surface: DielectricSurface::SMOOTH,
        };
        let coefficients = ([1.1, 0.2, 0.8], [0.01, 0.04, 100.0]);
        let original = make(SellmeierIor::try_new(coefficients.0, coefficients.1).unwrap());
        let explicit_visible = make(
            SellmeierIor::try_new_in_band(coefficients.0, coefficients.1, (380.0, 780.0)).unwrap(),
        );
        let broad = make(
            SellmeierIor::try_new_in_band(coefficients.0, coefficients.1, (300.0, 2500.0)).unwrap(),
        );
        assert_eq!(
            original.content_identity(),
            explicit_visible.content_identity()
        );
        assert_ne!(original.content_identity(), broad.content_identity());
    }

    #[test]
    fn smooth_conductor_camera_paths_retain_fresnel_and_delta_mis() {
        use crate::conductor::CoherentDielectricCoating;

        let bare = ConductorOptics::representative_tungsten();
        let coated = bare.with_coating(CoherentDielectricCoating::try_new(
            CauchyIor::try_constant(1.45).unwrap(), 125.0e-9, bare.source(),
        ).unwrap());
        let white = lift_rgb([1.0; 3]);
        with_test_cx(|cx| {
            for optics in [bare, coated] {
                for cosine in [1.0_f64, 0.2, 0.01] {
                    let sine = (1.0 - cosine * cosine).sqrt();
                    for finite_emitter in [false, true] {
                        let mut scene = Scene {
                            primitives: vec![Primitive {
                                shape: Shape::Mesh(TriMesh::new(
                                    vec![[-10.0, -10.0, 0.0], [10.0, -10.0, 0.0],
                                        [10.0, 10.0, 0.0], [-10.0, 10.0, 0.0]],
                                    vec![[0, 1, 2], [0, 2, 3]],
                                )),
                                material: Material::Conductor { optics, surface: ConductorSurface::SMOOTH },
                                emission: None,
                            }],
                            lights: Vec::new(),
                            environment: if finite_emitter { None } else { Some(
                                crate::lighting::EnvironmentMap::try_from_linear_srgb(
                                    1, 1, vec![[1.0; 3]], 0.0,
                                ).unwrap()
                            ) },
                            camera: Camera {
                                eye: Point3::new(-sine, 0.0, cosine),
                                forward: Vec3::new(sine, 0.0, -cosine),
                                up: Vec3::new(0.0, 1.0, 0.0), half_tan: 0.2,
                            },
                        };
                        if finite_emitter {
                            // Only the exact mirror ray reaches this small source.
                            // Its straight connection is not a competing proposal.
                            let x = 2.0 * sine / cosine;
                            scene.primitives.push(Primitive {
                                shape: Shape::Mesh(TriMesh::new(
                                    vec![[x - 0.5, -0.5, 2.0], [x + 0.5, -0.5, 2.0],
                                        [x + 0.5, 0.5, 2.0], [x - 0.5, 0.5, 2.0]],
                                    vec![[0, 1, 2], [0, 2, 3]],
                                )),
                                material: Material::Lambertian { reflectance: white },
                                emission: Some((white, 1.0)),
                            });
                            scene.lights.push(RectLight {
                                corner: Point3::new(x - 0.5, -0.5, 2.0),
                                edge_u: Vec3::new(1.0, 0.0, 0.0), edge_v: Vec3::new(0.0, 1.0, 0.0),
                                prim: 1, emission: (white, 1.0),
                            });
                        }
                        let lighting = validate_scene(&scene, cx, None).unwrap();
                        for hero in [0.0, 0.173] {
                            let wavelengths = hero_wavelength_packet::<PACKET>(
                                LAMBDA_MIN + hero * (LAMBDA_MAX - LAMBDA_MIN), LAMBDA_MIN, LAMBDA_MAX,
                            );
                            let expected = packet_radiance_to_xyz(wavelengths.map(|lambda|
                                optics.fresnel(lambda, 1.0, cosine).unwrap() * white.eval(lambda)),
                                &wavelengths, 1.0);
                            for strategy in [DirectStrategy::BsdfOnly, DirectStrategy::NeeOnly,
                                DirectStrategy::Mis, DirectStrategy::PowerMis] {
                                let settings = Settings { width: 1, height: 1, spp: 1,
                                    max_depth: 2, sampler: Sampler::Iid, strategy, seed: 73 };
                                for sample in [0, 17] {
                                    let actual = trace_path(&scene, &lighting, cx, &settings, 1.0,
                                        0, sample, 0.5, 0.5, hero, None, CameraPath::Legacy,
                                        false, None, None).unwrap();
                                    for (observed, expected) in actual.xyz.into_iter().zip(expected) {
                                        assert!(expected > 0.0);
                                        assert_near(observed, expected, 2.0e-11 * expected,
                                            "smooth metal must retain every spectral Fresnel power without MIS loss");
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });
    }

    #[test]
    fn emitting_surfaces_add_source_radiance_to_the_original_bsdf() {
        let white = lift_rgb([1.0; 3]);
        let bare = ConductorOptics::representative_tungsten();
        let coated = bare.with_coating(crate::conductor::CoherentDielectricCoating::try_new(
            CauchyIor::try_constant(1.45).unwrap(), 125e-9, bare.source(),
        ).unwrap());
        let diffuse = crate::spectral::SpectralReflectance::constant(0.4).unwrap();
        let materials = [
            Material::Lambertian { reflectance: lift_rgb([0.2, 0.4, 0.8]) },
            Material::SpectralDiffuse { reflectance: diffuse },
            Material::CoatedDiffuse {
                coating: crate::coated_diffuse::SmoothDiffuseCoating::try_new(1.0, 1.5).unwrap(),
                reflectance: diffuse,
            },
            Material::Ggx { reflectance: lift_rgb([0.3; 3]), alpha: 0.25 },
            Material::Conductor { optics: bare, surface: ConductorSurface::SMOOTH },
            Material::Conductor { optics: coated, surface: ConductorSurface::SMOOTH },
            Material::Conductor { optics: coated, surface: ConductorSurface::try_rough(0.2).unwrap() },
            Material::BrushedConductor { optics: bare,
                detail: crate::surface_detail::SurfaceDetail::try_new(0.15, 2.0,
                    crate::surface_detail::BrushingPattern::Circular, 0.0, None).unwrap() },
            Material::SpectralDiffuse {
                reflectance: crate::spectral::SpectralReflectance::constant(0.0).unwrap(),
            },
        ];
        let hero = 0.173;
        let wavelengths = hero_wavelength_packet::<PACKET>(
            LAMBDA_MIN + hero * (LAMBDA_MAX - LAMBDA_MIN), LAMBDA_MIN, LAMBDA_MAX,
        );
        let emitted = packet_radiance_to_xyz(wavelengths.map(|lambda| 2.0 * white.eval(lambda)),
            &wavelengths, 1.0);
        let settings = Settings { width: 1, height: 1, spp: 1, max_depth: 2,
            sampler: Sampler::Iid, strategy: DirectStrategy::BsdfOnly, seed: 73 };
        with_test_cx(|cx| {
            for material in materials {
                let mut scene = Scene {
                    primitives: vec![Primitive { shape: Shape::Mesh(horizontal_quad(0.0, 10.0)),
                        material, emission: None }],
                    lights: Vec::new(),
                    environment: Some(crate::lighting::EnvironmentMap::try_from_linear_srgb(
                        1, 1, vec![[1.0; 3]], 0.0,
                    ).unwrap()),
                    camera: Camera { eye: Point3::new(0.3, 0.2, 1.0),
                        forward: Vec3::new(0.0, 0.0, -1.0), up: Vec3::new(0.0, 1.0, 0.0),
                        half_tan: 0.2 },
                };
                for sample in [0, 17, 31] {
                    scene.primitives[0].emission = None;
                    let reflected = {
                        let lighting = validate_scene(&scene, cx, None).unwrap();
                        trace_path(&scene, &lighting, cx, &settings, 1.0, 0, sample, 0.5, 0.5,
                            hero, None, CameraPath::Legacy, false, None, None).unwrap().xyz
                    };
                    scene.primitives[0].emission = Some((white, 2.0));
                    let lighting = validate_scene(&scene, cx, None).unwrap();
                    let actual = trace_path(&scene, &lighting, cx, &settings, 1.0, 0, sample,
                        0.5, 0.5, hero, None, CameraPath::Legacy, false, None, None).unwrap().xyz;
                    for channel in 0..3 {
                        let expected = emitted[channel] + reflected[channel];
                        assert_near(actual[channel], expected, 2e-12 * expected,
                            "surface emission must preserve the original reflected path");
                        if material == (Material::SpectralDiffuse { reflectance: diffuse }) {
                            assert_near(actual[channel], 1.2 * emitted[channel],
                                2e-12 * expected, "emitting diffuse furnace: Le + rho * Lenv");
                        }
                    }
                }
            }
        });
    }

    #[test]
    fn emitting_mirror_retains_finite_source_reflection_for_every_mis_strategy() {
        let white = lift_rgb([1.0; 3]);
        let optics = ConductorOptics::representative_tungsten();
        with_test_cx(|cx| {
            let scene = Scene {
                primitives: vec![
                    Primitive { shape: Shape::Mesh(horizontal_quad(0.0, 1.0)),
                        material: Material::Conductor { optics, surface: ConductorSurface::SMOOTH },
                        emission: Some((white, 2.0)) },
                    Primitive { shape: Shape::Mesh(horizontal_quad(3.0, 1.0)),
                        material: Material::SpectralDiffuse {
                            reflectance: crate::spectral::SpectralReflectance::constant(0.0).unwrap(),
                        }, emission: Some((white, 3.0)) },
                ],
                lights: [0.0, 3.0].into_iter().enumerate().map(|(prim, z)| RectLight {
                    corner: Point3::new(-1.0, -1.0, z), edge_u: Vec3::new(2.0, 0.0, 0.0),
                    edge_v: Vec3::new(0.0, 2.0, 0.0), prim,
                    emission: (white, if prim == 0 { 2.0 } else { 3.0 }),
                }).collect(),
                environment: None,
                camera: Camera { eye: Point3::new(0.0, 0.0, 1.0),
                    forward: Vec3::new(0.0, 0.0, -1.0), up: Vec3::new(0.0, 1.0, 0.0),
                    half_tan: 0.2 },
            };
            let lighting = validate_scene(&scene, cx, None).unwrap();
            for hero in [0.0, 0.173] {
                let wavelengths = hero_wavelength_packet::<PACKET>(
                    LAMBDA_MIN + hero * (LAMBDA_MAX - LAMBDA_MIN), LAMBDA_MIN, LAMBDA_MAX,
                );
                let expected = packet_radiance_to_xyz(wavelengths.map(|lambda|
                    white.eval(lambda) * (2.0 + 3.0 * optics.fresnel(lambda, 1.0, 1.0).unwrap())),
                    &wavelengths, 1.0);
                for strategy in [DirectStrategy::BsdfOnly, DirectStrategy::NeeOnly,
                    DirectStrategy::Mis, DirectStrategy::PowerMis] {
                    let settings = Settings { width: 1, height: 1, spp: 1, max_depth: 2,
                        sampler: Sampler::Iid, strategy, seed: 73 };
                    let actual = trace_path(&scene, &lighting, cx, &settings, 1.0, 0, 0, 0.5,
                        0.5, hero, None, CameraPath::Legacy, false, None, None).unwrap().xyz;
                    for (observed, expected) in actual.into_iter().zip(expected) {
                        assert_near(observed, expected, 2e-12 * expected,
                            "emitting mirror: Le + Fresnel * second source, counted once");
                    }
                }
            }
        });
    }

    #[test]
    fn rectangle_visibility_preserves_metre_gaps_at_large_world_translation() {
        let white = lift_rgb([1.0; 3]);
        let glass = DielectricGlass::new(
            CauchyIor::try_constant(1.5).unwrap(),
            BeerLambertAbsorption::CLEAR,
            GlassProvenance::Custom,
        );
        let settings = Settings { width: 1, height: 1, spp: 1, max_depth: 1,
            sampler: Sampler::Iid, strategy: DirectStrategy::NeeOnly, seed: 73 };
        with_test_cx(|cx| {
            for material in [
                Material::Lambertian { reflectance: white },
                Material::Dielectric { glass, surface: DielectricSurface::try_rough(0.2).unwrap() },
            ] {
                let mut reference = [[0.0; 3]; 8];
                for (placement, base_z) in [0.0, 1.0e12].into_iter().enumerate() {
                    let emitter_z = base_z + 1.0;
                    let scene = Scene {
                        primitives: vec![
                            Primitive {
                                shape: Shape::Mesh(closed_test_slab(base_z - 1.0, base_z)),
                                material,
                                emission: None,
                            },
                            Primitive {
                                shape: Shape::Mesh(horizontal_quad(emitter_z, 0.5)),
                                material: Material::Lambertian { reflectance: lift_rgb([0.0; 3]) },
                                emission: Some((white, 3.0)),
                            },
                        ],
                        lights: vec![RectLight {
                            corner: Point3::new(-0.5, -0.5, emitter_z),
                            edge_u: Vec3::new(1.0, 0.0, 0.0),
                            edge_v: Vec3::new(0.0, 1.0, 0.0),
                            prim: 1,
                            emission: (white, 3.0),
                        }],
                        environment: None,
                        camera: Camera {
                            eye: Point3::new(0.0, 0.0, base_z + 0.5),
                            forward: Vec3::new(0.0, 0.0, -1.0),
                            up: Vec3::new(0.0, 1.0, 0.0),
                            half_tan: 0.2,
                        },
                    };
                    let lighting = validate_scene(&scene, cx, None).unwrap();
                    for (sample, expected) in reference.iter_mut().enumerate() {
                        let actual = trace_path(&scene, &lighting, cx, &settings, 1.0,
                            0, sample as u32, 0.5, 0.5, 0.173, None, CameraPath::Legacy,
                            false, None, None).unwrap().xyz;
                        if placement == 0 {
                            assert!(actual[1] > 0.0, "the rectangle directly lights the receiver");
                            *expected = actual;
                        } else {
                            for (observed, expected) in actual.into_iter().zip(*expected) {
                                assert_near(observed, expected, 2e-12 * expected,
                                    "bounded ray origins must preserve translated finite-light visibility");
                            }
                        }
                    }
                }
            }
        });
    }

    #[test]
    fn opaque_reflection_preserves_resolvable_submicrometre_gaps() {
        let white = lift_rgb([1.0; 3]);
        let optics = ConductorOptics::representative_tungsten();
        let diffuse = crate::spectral::SpectralReflectance::constant(0.4).unwrap();
        let hero = 0.173;
        let wavelengths = hero_wavelength_packet::<PACKET>(
            LAMBDA_MIN + hero * (LAMBDA_MAX - LAMBDA_MIN), LAMBDA_MIN, LAMBDA_MAX,
        );
        with_test_cx(|cx| {
            for instanced in [false, true] {
                for base_z in [0.0, 17.0, 1.0e6] {
                    for side in [-1.0, 1.0] {
                        for gap in [0.5e-6, 5.0e-6] {
                            for material in [
                                Material::Conductor { optics, surface: ConductorSurface::SMOOTH },
                                Material::SpectralDiffuse { reflectance: diffuse },
                            ] {
                                let mirror = horizontal_quad(base_z, 10.0);
                                let emitter_z = base_z + side * gap;
                                let scene = Scene {
                                    primitives: vec![
                                        Primitive {
                                            shape: if instanced { instanced_test_mesh(mirror, 801) }
                                                else { Shape::Mesh(mirror) },
                                            material,
                                            emission: None,
                                        },
                                        Primitive {
                                            shape: Shape::Mesh(horizontal_quad(emitter_z, 10.0)),
                                            material: Material::SpectralDiffuse {
                                                reflectance: crate::spectral::SpectralReflectance::constant(0.0).unwrap(),
                                            },
                                            emission: Some((white, 3.0)),
                                        },
                                    ],
                                    lights: vec![RectLight {
                                        corner: Point3::new(-10.0, -10.0, emitter_z),
                                        edge_u: Vec3::new(20.0, 0.0, 0.0),
                                        edge_v: Vec3::new(0.0, 20.0, 0.0),
                                        prim: 1,
                                        emission: (white, 3.0),
                                    }],
                                    environment: None,
                                    camera: Camera {
                                        eye: Point3::new(0.0, 0.0, base_z + side * gap * 0.5),
                                        forward: Vec3::new(0.0, 0.0, -side),
                                        up: Vec3::new(0.0, 1.0, 0.0),
                                        half_tan: 0.2,
                                    },
                                };
                                let lighting = validate_scene(&scene, cx, None).unwrap();
                                let expected = packet_radiance_to_xyz(wavelengths.map(|lambda| {
                                    let reflectance = if matches!(material, Material::Conductor { .. }) {
                                        optics.fresnel(lambda, 1.0, 1.0).unwrap()
                                    } else { 0.4 };
                                    3.0 * white.eval(lambda) * reflectance
                                }), &wavelengths, 1.0);
                                let strategies = if matches!(material, Material::Conductor { .. }) {
                                    &[DirectStrategy::BsdfOnly, DirectStrategy::NeeOnly,
                                        DirectStrategy::Mis, DirectStrategy::PowerMis][..]
                                } else { &[DirectStrategy::BsdfOnly][..] };
                                for &strategy in strategies {
                                    let settings = Settings { width: 1, height: 1, spp: 1, max_depth: 2,
                                        sampler: Sampler::Iid, strategy, seed: 73 };
                                    let actual = trace_path(&scene, &lighting, cx, &settings, 1.0,
                                        0, 0, 0.5, 0.5, hero, None, CameraPath::Legacy, false,
                                        None, None).unwrap().xyz;
                                    for (observed, expected) in actual.into_iter().zip(expected) {
                                        assert_near(observed, expected, 2e-12 * expected,
                                            "opaque reflected rays must not skip a nearby emitter");
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });
    }

    #[test]
    fn opaque_shadow_rays_cannot_jump_over_a_nearby_occluder() {
        let white = lift_rgb([1.0; 3]);
        let mut scene = Scene {
            primitives: vec![Primitive {
                shape: Shape::Mesh(horizontal_quad(0.0, 10.0)),
                material: Material::Lambertian { reflectance: white },
                emission: None,
            }],
            lights: Vec::new(),
            environment: Some(crate::lighting::EnvironmentMap::try_from_linear_srgb(
                1, 1, vec![[1.0; 3]], 0.0,
            ).unwrap()),
            camera: Camera {
                eye: Point3::new(0.0, 0.0, 0.25e-6),
                forward: Vec3::new(0.0, 0.0, -1.0),
                up: Vec3::new(0.0, 1.0, 0.0),
                half_tan: 0.2,
            },
        };
        let settings = Settings { width: 1, height: 1, spp: 1, max_depth: 1,
            sampler: Sampler::Iid, strategy: DirectStrategy::NeeOnly, seed: 73 };
        with_test_cx(|cx| {
            let sample_direct = |scene: &Scene| {
                let lighting = validate_scene(scene, cx, None).unwrap();
                (0..32).map(|sample| trace_path(scene, &lighting, cx, &settings, 1.0,
                    0, sample, 0.5, 0.5, 0.173, None, CameraPath::Legacy, false,
                    None, None).unwrap().xyz[1]).sum::<f64>()
            };
            assert!(sample_direct(&scene) > 0.0, "the sampled environment lights the receiver");
            scene.primitives.push(Primitive {
                shape: Shape::Mesh(horizontal_quad(0.5e-6, 10.0)),
                material: Material::SpectralDiffuse {
                    reflectance: crate::spectral::SpectralReflectance::constant(0.0).unwrap(),
                },
                emission: None,
            });
            assert_eq!(sample_direct(&scene), 0.0,
                "a resolvable submicrometre occluder must block reflected environment light");
        });
    }

    #[test]
    fn emitting_dielectric_keeps_its_initial_host_and_beer_attenuation() {
        let white = lift_rgb([1.0; 3]);
        let glass = DielectricGlass::new(CauchyIor::try_constant(1.5).unwrap(),
            BeerLambertAbsorption::try_constant(0.4).unwrap(), GlassProvenance::Custom);
        let scene = Scene {
            primitives: vec![Primitive { shape: Shape::Mesh(closed_test_slab(-1.0, 1.0)),
                material: Material::Dielectric { glass, surface: DielectricSurface::SMOOTH },
                emission: Some((white, 2.0)) }],
            lights: Vec::new(),
            environment: Some(crate::lighting::EnvironmentMap::try_from_linear_srgb(
                1, 1, vec![[1.0; 3]], 0.0,
            ).unwrap()),
            camera: Camera { eye: Point3::new(0.0, 0.0, 0.0),
                forward: Vec3::new(0.0, 0.0, 1.0), up: Vec3::new(0.0, 1.0, 0.0), half_tan: 0.2 },
        };
        with_test_cx(|cx| {
            let lighting = validate_scene(&scene, cx, None).unwrap();
            let initial = lighting.initial_media.stack(&scene, cx, scene.camera.eye, None).unwrap();
            assert_eq!(initial.len(), 1);
            assert_eq!(initial.last().unwrap().boundary_primitive, 0);
            let hero = 0.173;
            let wavelengths = hero_wavelength_packet::<PACKET>(
                LAMBDA_MIN + hero * (LAMBDA_MAX - LAMBDA_MIN), LAMBDA_MIN, LAMBDA_MAX,
            );
            let expected = packet_radiance_to_xyz(wavelengths.map(|lambda|
                2.0 * white.eval(lambda) * (-0.4_f64).exp()), &wavelengths, 1.0);
            let settings = Settings { width: 1, height: 1, spp: 1, max_depth: 1,
                sampler: Sampler::Iid, strategy: DirectStrategy::BsdfOnly, seed: 73 };
            let actual = trace_path(&scene, &lighting, cx, &settings, 1.0, 0, 0, 0.5, 0.5,
                hero, None, CameraPath::Legacy, false, None, None).unwrap().xyz;
            for (observed, expected) in actual.into_iter().zip(expected) {
                assert_near(observed, expected, 2e-12 * expected,
                    "emitting glass must attenuate the one-metre interior camera segment");
            }
        });
    }

    #[test]
    fn smooth_conductor_is_discrete_and_distinct_from_polished_ggx() {
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let wo = Vec3::new(0.6, 0.0, 0.8);
        let wi = smooth_conductor_direction(normal, wo).unwrap();
        assert_eq!(wi, Vec3::new(-0.6, 0.0, 0.8));
        let optics = ConductorOptics::representative_tungsten();
        let mirror = Material::Conductor { optics, surface: ConductorSurface::SMOOTH };
        let polished = Material::Conductor { optics,
            surface: ConductorSurface::try_rough(1.0e-4).unwrap() };
        assert_ne!(mirror.content_identity(), polished.content_identity());
        assert!(ConductorSurface::SMOOTH.is_delta());
        assert!(ConductorSurface::try_rough(0.0).is_err());
        assert_eq!(opaque_bsdf_eval(&mirror, normal, wo, wi, 550.0, None, None).unwrap(), 0.0);
        assert_eq!(bsdf_pdf(&mirror, normal, wo, wi, None), 0.0);
        assert!(bsdf_sample(&mirror, normal, wo, 0.2, 0.7, None).is_none());
        assert!(opaque_bsdf_eval(&polished, normal, wo, wi, 550.0, None, None).unwrap() > 0.0);
    }

    #[test]
    fn conductor_material_identity_binds_optics_and_surface_independently() {
        let smooth = ConductorSurface::try_rough(0.08).unwrap();
        let rough = ConductorSurface::try_rough(0.24).unwrap();
        let tungsten = ConductorOptics::representative_tungsten();
        let stainless = ConductorOptics::representative_stainless_steel();
        let tungsten_smooth = Material::Conductor {
            optics: tungsten,
            surface: smooth,
        };
        let tungsten_rough = Material::Conductor {
            optics: tungsten,
            surface: rough,
        };
        let stainless_smooth = Material::Conductor {
            optics: stainless,
            surface: smooth,
        };

        assert_eq!(
            tungsten_smooth.content_identity(),
            tungsten_smooth.content_identity()
        );
        assert_ne!(
            tungsten_smooth.content_identity(),
            tungsten_rough.content_identity()
        );
        assert_ne!(
            tungsten_smooth.content_identity(),
            stainless_smooth.content_identity()
        );
    }

    #[test]
    fn g1_coherent_film_reaches_isotropic_and_brushed_bsdfs() {
        use crate::conductor::{
            CoherentDielectricCoating, ConductorDataStatus, ConductorIorSample, ConductorSource,
        };
        use crate::dielectric::CauchyIor;

        let source = ConductorSource::try_new(
            hash_domain("org.frankensim.test.film-bsdf", b"synthetic"),
            ConductorDataStatus::Representative,
        )
        .unwrap();
        let samples = core::array::from_fn(|i| {
            ConductorIorSample::try_new(380.0 + 50.0 * i as f64, 2.25, 1.0e-8).unwrap()
        });
        let bare = ConductorOptics::try_new(samples, source).unwrap();
        let coated = bare.with_coating(
            CoherentDielectricCoating::try_new(
                CauchyIor::try_constant(1.5).unwrap(),
                100.0e-9,
                source,
            )
            .unwrap(),
        );
        let detail = crate::surface_detail::SurfaceDetail::none(0.18);
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let frame =
            crate::surface_detail::shading_frame(&detail, Point3::new(0.4, 0.25, 0.1), normal)
                .unwrap();
        for brushed in [false, true] {
            let material = |optics| {
                if brushed {
                    Material::BrushedConductor { optics, detail }
                } else {
                    Material::Conductor {
                        optics,
                        surface: ConductorSurface::try_rough(0.18).unwrap(),
                    }
                }
            };
            let (plain_material, film_material) = (material(bare), material(coated));
            assert_ne!(
                plain_material.content_identity(),
                film_material.content_identity()
            );
            for wavelength in [430.0, 600.0, 780.0] {
                let value = |mat| {
                    opaque_bsdf_eval(
                        mat,
                        normal,
                        normal,
                        normal,
                        wavelength,
                        None,
                        brushed.then_some(&frame),
                    )
                    .unwrap()
                };
                let plain = value(&plain_material);
                let film = value(&film_material);
                let expected_ratio = coated.fresnel(wavelength, 1.0, 1.0).unwrap()
                    / bare.fresnel(wavelength, 1.0, 1.0).unwrap();
                assert!((film / plain - expected_ratio).abs() < 1.0e-13);
                if wavelength == 600.0 {
                    assert!(
                        film < 1.0e-15 * plain,
                        "quarter-wave interference must reach transport"
                    );
                }
                // The film changes the optical weight, not the admitted
                // geometric direction proposal or its MIS density.
                assert_eq!(
                    bsdf_pdf(
                        &plain_material,
                        normal,
                        normal,
                        normal,
                        brushed.then_some(&frame)
                    )
                    .to_bits(),
                    bsdf_pdf(
                        &film_material,
                        normal,
                        normal,
                        normal,
                        brushed.then_some(&frame)
                    )
                    .to_bits(),
                );
            }
        }
    }

    #[test]
    fn g1_absorbing_film_reaches_isotropic_and_brushed_bsdfs() {
        use crate::conductor::{
            CoatingIorSample, CoherentAbsorbingCoating, ConductorDataStatus, ConductorIorSample,
            ConductorSource,
        };

        let source = ConductorSource::try_new(
            hash_domain("org.frankensim.test.absorbing-film-bsdf", b"synthetic"),
            ConductorDataStatus::Representative,
        )
        .unwrap();
        let bare = ConductorOptics::try_new(
            core::array::from_fn(|i| {
                ConductorIorSample::try_new(380.0 + 50.0 * i as f64, 0.17, 3.1).unwrap()
            }),
            source,
        )
        .unwrap();
        let coated = bare.with_absorbing_coating(
            CoherentAbsorbingCoating::try_new(
                core::array::from_fn(|i| {
                    CoatingIorSample::try_new(
                        380.0 + 50.0 * i as f64,
                        1.8 + 0.01 * i as f64,
                        0.2 + 0.05 * i as f64,
                    )
                    .unwrap()
                }),
                35.0e-9,
                source,
            )
            .unwrap(),
        );
        let detail = crate::surface_detail::SurfaceDetail::none(0.18);
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let frame =
            crate::surface_detail::shading_frame(&detail, Point3::new(0.4, 0.25, 0.1), normal)
                .unwrap();
        for brushed in [false, true] {
            let material = |optics| {
                if brushed {
                    Material::BrushedConductor { optics, detail }
                } else {
                    Material::Conductor {
                        optics,
                        surface: ConductorSurface::try_rough(0.18).unwrap(),
                    }
                }
            };
            let (plain, film) = (material(bare), material(coated));
            assert_ne!(plain.content_identity(), film.content_identity());
            for wavelength in [380.0, 505.0, 780.0] {
                let evaluate = |mat| {
                    opaque_bsdf_eval(
                        mat,
                        normal,
                        normal,
                        normal,
                        wavelength,
                        None,
                        brushed.then_some(&frame),
                    )
                    .unwrap()
                };
                let expected_ratio = coated.fresnel(wavelength, 1.0, 1.0).unwrap()
                    / bare.fresnel(wavelength, 1.0, 1.0).unwrap();
                assert!((evaluate(&film) / evaluate(&plain) - expected_ratio).abs() < 1.0e-13);
                assert!(
                    (expected_ratio - 1.0).abs() > 0.1,
                    "film must change actual transport"
                );
            }
        }
    }

    #[test]
    fn g1_multilayer_bragg_coating_reaches_isotropic_and_brushed_bsdfs() {
        use crate::conductor::{
            CauchyCoatingLayer, CoherentPeriodicCoating, ConductorDataStatus,
            ConductorIorSample, ConductorSource,
        };
        let source = ConductorSource::try_new(
            hash_domain("org.frankensim.test.multilayer-bsdf", b"synthetic"),
            ConductorDataStatus::Representative,
        )
        .unwrap();
        let bare = ConductorOptics::try_new(
            core::array::from_fn(|i| {
                ConductorIorSample::try_new(380.0 + 50.0 * i as f64, 0.25, 2.7).unwrap()
            }),
            source,
        )
        .unwrap();
        let cell = [2.4, 1.4].map(|eta| {
            CauchyCoatingLayer::try_new(
                crate::dielectric::CauchyIor::try_constant(eta).unwrap(),
                0.0,
                550.0e-9 / (4.0 * eta),
            )
            .unwrap()
        });
        let coated = bare.with_periodic_coating(
            CoherentPeriodicCoating::try_new(&cell, 5, source).unwrap(),
        );
        let detail = crate::surface_detail::SurfaceDetail::none(0.18);
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let frame =
            crate::surface_detail::shading_frame(&detail, Point3::new(0.4, 0.25, 0.1), normal)
                .unwrap();
        for brushed in [false, true] {
            let material = |optics| {
                if brushed {
                    Material::BrushedConductor { optics, detail }
                } else {
                    Material::Conductor {
                        optics,
                        surface: ConductorSurface::try_rough(0.18).unwrap(),
                    }
                }
            };
            let (plain, stack) = (material(bare), material(coated));
            assert_ne!(plain.content_identity(), stack.content_identity());
            for wavelength in [380.0, 550.0, 780.0] {
                let evaluate = |mat| {
                    opaque_bsdf_eval(
                        mat, normal, normal, normal, wavelength, None,
                        brushed.then_some(&frame),
                    )
                    .unwrap()
                };
                let ratio = coated.fresnel(wavelength, 1.0, 1.0).unwrap()
                    / bare.fresnel(wavelength, 1.0, 1.0).unwrap();
                assert!((evaluate(&stack) / evaluate(&plain) - ratio).abs() < 1.0e-13);
                if wavelength == 550.0 {
                    assert!(ratio > 1.1, "Bragg interference must reach actual transport");
                }
                assert_eq!(
                    bsdf_pdf(&plain, normal, normal, normal, brushed.then_some(&frame)).to_bits(),
                    bsdf_pdf(&stack, normal, normal, normal, brushed.then_some(&frame)).to_bits(),
                );
            }
        }
    }

    #[test]
    fn aniso_reduces_to_isotropic_and_samples_match_pdf() {
        // Reduction: alpha_x == alpha_y must reproduce the isotropic
        // kernels exactly (same algebra, so exact equality is demanded).
        let alpha = 0.23;
        for cos_m in [0.05_f64, 0.3, 0.7, 0.99] {
            let sin_m = (1.0 - cos_m * cos_m).sqrt();
            let m_local = [sin_m * 0.6, sin_m * 0.8, cos_m];
            let iso = ggx_d(alpha, cos_m);
            let aniso = ggx_d_aniso(alpha, alpha, m_local);
            assert!(
                (iso - aniso).abs() <= 1e-12 * iso.max(1.0),
                "NDF reduction at cos_m={cos_m}: {iso} vs {aniso}"
            );
        }
        for cos_v in [0.05_f64, 0.4, 0.9] {
            let sin_v = (1.0 - cos_v * cos_v).sqrt();
            let v_local = [sin_v, 0.0, cos_v];
            let iso = smith_g1(alpha, cos_v);
            let aniso = smith_g1_aniso(alpha, alpha, v_local);
            assert!(
                (iso - aniso).abs() <= 1e-12,
                "G1 reduction at cos_v={cos_v}: {iso} vs {aniso}"
            );
        }

        // Anisotropic sampling: every accepted sample's returned pdf must
        // equal the analytic pdf recomputed from its own microfacet, and
        // the lobe must be visibly TIGHTER along x for alpha_x << alpha_y.
        let (alpha_x, alpha_y) = (0.05, 0.4);
        let wo_local = {
            let raw = [0.3_f64, -0.2, 0.9];
            let len = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
            raw.map(|component| component / len)
        };
        let mut spread_x = 0.0_f64;
        let mut spread_y = 0.0_f64;
        let mut accepted = 0u32;
        fn uniform(state: &mut u64) -> f64 {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((*state >> 11) as f64) / ((1u64 << 53) as f64)
        }
        let mut state = 0x5eed_u64;
        for _ in 0..512 {
            let (u1, u2) = (uniform(&mut state), uniform(&mut state));
            let Some((wi_local, pdf)) =
                sample_ggx_vndf_reflection_aniso(wo_local, alpha_x, alpha_y, u1, u2)
            else {
                continue;
            };
            accepted += 1;
            // Recompute the half-vector and its analytic pdf.
            let mut half = [
                wo_local[0] + wi_local[0],
                wo_local[1] + wi_local[1],
                wo_local[2] + wi_local[2],
            ];
            let len = (half[0] * half[0] + half[1] * half[1] + half[2] * half[2]).sqrt();
            half = half.map(|component| component / len);
            let analytic = ggx_vndf_reflection_pdf_aniso(alpha_x, alpha_y, wo_local, half);
            assert!(
                (pdf - analytic).abs() <= 1e-9 * analytic.max(1.0),
                "sample pdf {pdf} vs analytic {analytic}"
            );
            spread_x += (wi_local[0] - wo_local[0] * -1.0).abs();
            spread_y += (wi_local[1] - wo_local[1] * -1.0).abs();
            let _ = (spread_x, spread_y);
        }
        assert!(accepted > 400, "sampler must accept most draws: {accepted}");

        // Directional anisotropy: variance of wi components across the
        // batch is smaller along the tight axis (x) than the wide axis (y).
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        state = 0x5eed;
        for _ in 0..512 {
            let (u1, u2) = (uniform(&mut state), uniform(&mut state));
            if let Some((wi_local, _)) =
                sample_ggx_vndf_reflection_aniso(wo_local, alpha_x, alpha_y, u1, u2)
            {
                xs.push(wi_local[0]);
                ys.push(wi_local[1]);
            }
        }
        let variance = |values: &[f64]| {
            let mean = values.iter().sum::<f64>() / values.len() as f64;
            values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / values.len() as f64
        };
        assert!(
            variance(&xs) < variance(&ys),
            "the reflected lobe must be tighter along the small-alpha axis:              var_x={} var_y={}",
            variance(&xs),
            variance(&ys)
        );
    }

    fn diffuse_reflection_normals() -> [Vec3; 12] {
        [
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, 0.0, -1.0),
            Vec3::new(1.0e-8, 0.0, -1.0),
            Vec3::new(2.0e-5, -3.0e-5, -1.0),
            Vec3::new(3.162_277_7e-4, 0.0, -1.0),
            Vec3::new(0.0, -3.162_277_7e-4, -1.0),
            // Both sides of the old n.z = -0.9999999 frame cutoff.
            Vec3::new(4.46e-4, 0.0, -1.0),
            Vec3::new(4.48e-4, 0.0, -1.0),
            Vec3::new(0.3, -0.4, -0.5),
            Vec3::new(-0.7, 0.2, 0.0),
            Vec3::new(0.3, 0.4, 0.5),
            Vec3::new(-0.2, -0.5, -0.7),
        ]
        .map(|normal| normal.scale(1.0 / normal.norm()))
    }

    #[test]
    fn diffuse_reflection_preserves_unit_rays_and_cosine_pdf_at_both_poles() {
        for normal in diffuse_reflection_normals() {
            for u1 in [0.0_f64, 0.25, 0.5, 0.95, 1.0 - 1.0e-8, 1.0 - f64::EPSILON] {
                for u2 in [0.0, 0.137, 0.25, 0.5, 0.75] {
                    let (wi, sampled_pdf) = cosine_sample(normal, u1, u2);
                    assert_near(wi.norm(), 1.0, 2.0e-13, "diffuse ray length");
                    assert!(normal.dot(wi) > 0.0, "diffuse ray crossed the horizon");
                    assert_near(
                        normal.dot(wi),
                        (1.0 - u1).sqrt(),
                        2.0e-14,
                        "diffuse local-to-world cosine",
                    );
                    assert_near(
                        normal.dot(wi) / PI,
                        sampled_pdf,
                        2.0e-14,
                        "diffuse sampled/evaluated solid-angle density",
                    );
                }
            }
        }
    }

    #[test]
    fn diffuse_reflection_furnace_weight_is_independent_of_surface_orientation() {
        use crate::thermal_surface::{
            GrayDiffuseThermalSurface, SpectralDiffuseThermalSurface, SpectralEmissivity,
        };
        let lifted = lift_rgb([0.7; 3]);
        let materials = [
            (
                Material::Lambertian {
                    reflectance: lifted,
                },
                lifted.eval(550.0),
            ),
            (
                Material::SpectralDiffuse {
                    reflectance: crate::spectral::SpectralReflectance::constant(0.7).unwrap(),
                },
                0.7,
            ),
            (
                Material::GrayDiffuseThermal {
                    surface: GrayDiffuseThermalSurface::try_new(300.0, 0.3, ContentHash([81; 32]))
                        .unwrap(),
                },
                0.7,
            ),
            (
                Material::SpectralDiffuseThermal {
                    surface: SpectralDiffuseThermalSurface::try_new(
                        300.0,
                        SpectralEmissivity::constant(0.3).unwrap(),
                        ContentHash([82; 32]),
                    )
                    .unwrap(),
                },
                0.7,
            ),
        ];
        for (material, reflectance) in materials {
            for normal in diffuse_reflection_normals() {
                for u1 in [0.0, 0.5, 0.9, 1.0 - 1.0e-6] {
                    for u2 in [0.0, 0.137, 0.25, 0.5, 0.75] {
                        let (wi, pdf) =
                            bsdf_sample(&material, normal, normal, u1, u2, None).unwrap();
                        assert_near(
                            bsdf_pdf(&material, normal, normal, wi, None),
                            pdf,
                            2.0e-14,
                            "native diffuse BSDF density",
                        );
                        let f = opaque_bsdf_eval(&material, normal, normal, wi, 550.0, None, None)
                            .unwrap();
                        assert_near(
                            f * normal.dot(wi) / pdf,
                            reflectance,
                            5.0e-12,
                            "diffuse furnace sample weight",
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn diffuse_reflection_matches_rotated_quadratic_illumination() {
        // For cosine-weighted directions, E[wi wi^T] = (I + n n^T)/4.
        // Thus L(wi)=1+(axis.wi)^2 has an independent exact reflected integral.
        // Midpoint radial and azimuthal quadrature integrates this quadratic
        // exactly; normalizing a faulty warp cannot restore its distribution.
        const SIDE: u32 = 16;
        for normal in diffuse_reflection_normals() {
            for axis in [Vec3::new(0.6, 0.0, 0.8), Vec3::new(0.0, 0.8, -0.6)] {
                let mut radiance = 0.0;
                for y in 0..SIDE {
                    for x in 0..SIDE {
                        let u1 = (f64::from(y) + 0.5) / f64::from(SIDE);
                        let u2 = (f64::from(x) + 0.5) / f64::from(SIDE);
                        let (wi, pdf) = cosine_sample(normal, u1, u2);
                        let directional = axis.dot(wi);
                        let incident = 1.0 + directional * directional;
                        radiance += incident * (0.7 / PI) * normal.dot(wi) / pdf;
                    }
                }
                radiance /= f64::from(SIDE * SIDE);
                let cosine = axis.dot(normal);
                let expected = 0.7 * (1.25 + 0.25 * cosine * cosine);
                assert_near(radiance, expected, 2.0e-12, "rotated diffuse illumination");
            }
        }
    }

    #[test]
    fn ggx_visible_normal_sampling_matches_pdf_at_grazing_and_both_poles() {
        let materials = [
            Material::Ggx {
                reflectance: lift_rgb([0.72; 3]),
                alpha: 0.2,
            },
            Material::Conductor {
                optics: ConductorOptics::representative_tungsten(),
                surface: ConductorSurface::try_rough(0.2).unwrap(),
            },
        ];
        let near_south = Vec3::new(2.0e-5, -3.0e-5, -1.0);
        let near_south = near_south.scale(1.0 / near_south.norm());
        for material in materials {
            for normal in [
                Vec3::new(0.0, 0.0, 1.0),
                Vec3::new(0.0, 0.0, -1.0),
                near_south,
            ] {
                let (tangent, _) = basis_all_sphere(normal);
                for cos_o in [1.0, 0.08] {
                    let sin_o = (1.0_f64 - cos_o * cos_o).sqrt();
                    let wo = Vec3::new(
                        tangent.x * sin_o + normal.x * cos_o,
                        tangent.y * sin_o + normal.y * cos_o,
                        tangent.z * sin_o + normal.z * cos_o,
                    );
                    let mut accepted = 0_usize;
                    for (u1, u2) in [
                        (0.0, 0.0),
                        (0.01, 0.13),
                        (0.08, 0.17),
                        (0.21, 0.43),
                        (0.55, 0.79),
                        (0.93, 0.97),
                    ] {
                        let Some((wi, sampled_pdf)) =
                            bsdf_sample(&material, normal, wo, u1, u2, None)
                        else {
                            continue;
                        };
                        accepted += 1;
                        assert!(wi.x.is_finite() && wi.y.is_finite() && wi.z.is_finite());
                        assert!((wi.norm() - 1.0).abs() <= 3.0e-12);
                        assert!(normal.dot(wi) > 0.0);
                        let evaluated_pdf = bsdf_pdf(&material, normal, wo, wi, None);
                        let tolerance = 4.0e-12 * sampled_pdf.abs().max(1.0);
                        assert!(
                            (evaluated_pdf - sampled_pdf).abs() <= tolerance,
                            "GGX VNDF sample/PDF mismatch at normal={normal:?}, cos_o={cos_o}: sampled={sampled_pdf:.17e}, evaluated={evaluated_pdf:.17e}"
                        );
                    }
                    assert!(
                        accepted >= 4,
                        "too few admitted VNDF samples at normal={normal:?}, cos_o={cos_o}: {accepted}"
                    );
                }
            }
        }
    }

    #[test]
    fn ggx_visible_normal_directional_pdf_integrates_to_its_acceptance_mass() {
        const SIDE: u32 = 512;
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let cos_o = 0.08_f64;
        let wo = Vec3::new((1.0 - cos_o * cos_o).sqrt(), 0.0, cos_o);
        let material = Material::Ggx {
            reflectance: lift_rgb([0.72; 3]),
            alpha: 0.12,
        };

        let mut pdf_sum = 0.0;
        let mut accepted = 0_u64;
        for y in 0..SIDE {
            let z = (f64::from(y) + 0.5) / f64::from(SIDE);
            let radial = (1.0 - z * z).sqrt();
            for x in 0..SIDE {
                let azimuth = 2.0 * PI * (f64::from(x) + 0.5) / f64::from(SIDE);
                let wi = Vec3::new(radial * det::cos(azimuth), radial * det::sin(azimuth), z);
                pdf_sum += bsdf_pdf(&material, normal, wo, wi, None);

                let u1 = (f64::from(x) + 0.5) / f64::from(SIDE);
                let u2 = (f64::from(y) + 0.5) / f64::from(SIDE);
                if bsdf_sample(&material, normal, wo, u1, u2, None).is_some() {
                    accepted += 1;
                }
            }
        }
        let samples = f64::from(SIDE * SIDE);
        let integrated_mass = pdf_sum * (2.0 * PI) / samples;
        let sampled_mass = accepted as f64 / samples;
        assert!((0.0..=1.0).contains(&integrated_mass));
        assert!((0.0..=1.0).contains(&sampled_mass));
        assert!(
            (integrated_mass - sampled_mass).abs() <= 4.0e-3,
            "VNDF reflection density mass disagrees with sampler acceptance: integral={integrated_mass:.9}, sampled={sampled_mass:.9}"
        );
    }

    fn sample_ggx_ndf_reflection_for_comparison(
        n: Vec3,
        wo: Vec3,
        alpha: f64,
        u1: f64,
        u2: f64,
    ) -> Option<(Vec3, f64)> {
        let alpha_squared = alpha * alpha;
        let cos_m_squared = ((1.0 - u1) / (u1 * (alpha_squared - 1.0) + 1.0)).clamp(0.0, 1.0);
        let cos_m = cos_m_squared.sqrt();
        let sin_m = (1.0 - cos_m_squared).sqrt();
        let phi = 2.0 * PI * u2;
        let m = to_world_all_sphere(n, [sin_m * det::cos(phi), sin_m * det::sin(phi), cos_m]);
        let wo_dot_m = wo.dot(m);
        if wo_dot_m <= 0.0 {
            return None;
        }
        let wi = Vec3::new(
            2.0 * wo_dot_m * m.x - wo.x,
            2.0 * wo_dot_m * m.y - wo.y,
            2.0 * wo_dot_m * m.z - wo.z,
        );
        if n.dot(wi) <= 0.0 {
            return None;
        }
        let pdf = ggx_d(alpha, n.dot(m)) * n.dot(m).max(0.0) / (4.0 * wo_dot_m);
        (pdf > 0.0).then_some((wi, pdf))
    }

    fn conductor_furnace_sample(
        material: &Material,
        normal: Vec3,
        wo: Vec3,
        sample: Option<(Vec3, f64)>,
    ) -> f64 {
        let Some((wi, pdf)) = sample else {
            return 0.0;
        };
        opaque_bsdf_eval(material, normal, wo, wi, 550.0, None, None).unwrap() * normal.dot(wi)
            / pdf
    }

    #[test]
    fn ggx_vndf_reduces_equal_cost_grazing_conductor_variance_without_bias() {
        const SAMPLES: u32 = 1 << 16;
        const REFERENCE_SIDE: u32 = 512;
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let cos_o = 0.08_f64;
        let wo = Vec3::new((1.0 - cos_o * cos_o).sqrt(), 0.0, cos_o);
        let alpha = 0.12;
        let material = Material::Conductor {
            optics: ConductorOptics::representative_tungsten(),
            surface: ConductorSurface::try_rough(alpha).unwrap(),
        };
        let mut ndf = AdaptivePixelAccumulator::EMPTY;
        let mut vndf = AdaptivePixelAccumulator::EMPTY;
        for sample in 0..SAMPLES {
            let draws = philox4x32_10(
                [sample, 0x766e_6466, 0x6767_7802, 0],
                [0x4752_415a, 0x494e_475f],
            );
            let u1 = u32_unit(draws[0]);
            let u2 = u32_unit(draws[1]);
            let ndf_sample = conductor_furnace_sample(
                &material,
                normal,
                wo,
                sample_ggx_ndf_reflection_for_comparison(normal, wo, alpha, u1, u2),
            );
            let vndf_sample = conductor_furnace_sample(
                &material,
                normal,
                wo,
                bsdf_sample(&material, normal, wo, u1, u2, None),
            );
            ndf.push([ndf_sample; 3]).unwrap();
            vndf.push([vndf_sample; 3]).unwrap();
        }

        let mut reference = 0.0;
        for y in 0..REFERENCE_SIDE {
            for x in 0..REFERENCE_SIDE {
                let u1 = (f64::from(x) + 0.5) / f64::from(REFERENCE_SIDE);
                let u2 = (f64::from(y) + 0.5) / f64::from(REFERENCE_SIDE);
                let (wi, _) = cosine_sample(normal, u1, u2);
                reference +=
                    opaque_bsdf_eval(&material, normal, wo, wi, 550.0, None, None).unwrap() * PI;
            }
        }
        reference /= f64::from(REFERENCE_SIDE * REFERENCE_SIDE);

        let ndf_mean = ndf.mean_xyz()[0];
        let vndf_mean = vndf.mean_xyz()[0];
        let ndf_error = (ndf_mean - reference).abs();
        let vndf_error = (vndf_mean - reference).abs();
        let ndf_variance = ndf.sample_variance_xyz()[0];
        let vndf_variance = vndf.sample_variance_xyz()[0];
        assert!(
            ndf_error <= 1.5e-2 && vndf_error <= 1.5e-2,
            "GGX estimators disagree with the independent furnace integral: reference={reference:.9}, NDF={:.9}, VNDF={:.9}",
            ndf_mean,
            vndf_mean,
        );
        assert!(
            vndf_variance < 0.35 * ndf_variance,
            "VNDF did not materially reduce equal-cost grazing variance: NDF={ndf_variance:.9e}, VNDF={vndf_variance:.9e}"
        );
        eprintln!(
            "GGX grazing furnace: reference={reference:.9}, NDF_mean={:.9}, VNDF_mean={:.9}, NDF_variance={ndf_variance:.9e}, VNDF_variance={vndf_variance:.9e}",
            ndf_mean, vndf_mean,
        );
    }

    #[test]
    fn g1_grazing_reflection_uses_shared_height_visibility() {
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let cosine = 0.1_f64;
        let sine = (1.0 - cosine * cosine).sqrt();
        let wo = Vec3::new(sine, 0.0, cosine);
        let wi = Vec3::new(-sine, 0.0, cosine);
        let alpha = 0.5_f64;
        let optics = ConductorOptics::representative_tungsten();
        let legacy = Material::Ggx { reflectance: lift_rgb([0.8; 3]), alpha };
        let conductor = Material::Conductor {
            optics,
            surface: ConductorSurface::try_rough(alpha).unwrap(),
        };
        // Independent slope-form Lambda and the analytic D at the normal.
        let lambda = 0.5 * ((1.0 + alpha * alpha * sine * sine / (cosine * cosine)).sqrt() - 1.0);
        let geometry = 1.0 / (1.0 + 2.0 * lambda);
        let independent = 1.0 / ((1.0 + lambda) * (1.0 + lambda));
        assert!(geometry > 1.5 * independent);
        let distribution = 1.0 / (PI * alpha * alpha);
        for material in [legacy, conductor] {
            let fresnel = match &material {
                Material::Ggx { reflectance, .. } => {
                    let f0 = reflectance.eval(550.0);
                    f0 + (1.0 - f0) * (1.0 - cosine).powi(5)
                }
                Material::Conductor { optics, .. } => optics.fresnel(550.0, 1.0, cosine).unwrap(),
                _ => unreachable!(),
            };
            let expected = fresnel * distribution * geometry / (4.0 * cosine * cosine);
            let actual = opaque_bsdf_eval(&material, normal, wo, wi, 550.0, None, None).unwrap();
            assert!((actual / expected - 1.0).abs() < 2.0e-14);
            let reverse = opaque_bsdf_eval(&material, normal, wi, wo, 550.0, None, None).unwrap();
            assert_eq!(actual, reverse);
        }
    }

    #[test]
    fn conductor_bsdf_is_reciprocal_medium_aware_and_energy_bounded() {
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let wo_raw = Vec3::new(0.23, -0.11, 0.97);
        let wi_raw = Vec3::new(-0.31, 0.19, 0.93);
        let wo = wo_raw.scale(1.0 / wo_raw.norm());
        let wi = wi_raw.scale(1.0 / wi_raw.norm());
        for optics in [
            ConductorOptics::representative_tungsten(),
            ConductorOptics::representative_stainless_steel(),
        ] {
            let material = Material::Conductor {
                optics,
                surface: ConductorSurface::try_rough(0.18).unwrap(),
            };
            let forward = opaque_bsdf_eval(&material, normal, wo, wi, 550.0, None, None).unwrap();
            let reverse = opaque_bsdf_eval(&material, normal, wi, wo, 550.0, None, None).unwrap();
            assert!(forward.is_finite() && forward >= 0.0);
            assert!((forward - reverse).abs() <= 2.0e-14 * forward.abs().max(1.0));

            let crown = opaque_bsdf_eval(
                &material,
                normal,
                wo,
                wi,
                550.0,
                Some(DielectricGlass::representative_crown()),
                None,
            )
            .unwrap();
            assert_ne!(
                forward.to_bits(),
                crown.to_bits(),
                "conductor Fresnel ignored the active incident medium"
            );

            let mut reflected_energy = 0.0;
            const SIDE: u32 = 48;
            for y in 0..SIDE {
                for x in 0..SIDE {
                    let u1 = (f64::from(x) + 0.5) / f64::from(SIDE);
                    let u2 = (f64::from(y) + 0.5) / f64::from(SIDE);
                    let (sampled_wi, _) = cosine_sample(normal, u1, u2);
                    reflected_energy +=
                        opaque_bsdf_eval(&material, normal, normal, sampled_wi, 550.0, None, None)
                            .unwrap()
                            * PI;
                }
            }
            reflected_energy /= f64::from(SIDE * SIDE);
            assert!(
                reflected_energy.is_finite() && (0.0..=1.0 + 1.0e-10).contains(&reflected_energy),
                "single-scattering conductor furnace escaped its energy bound: {reflected_energy:.17e}"
            );
        }
    }

    #[test]
    fn brushed_conductor_zero_detail_and_pole_fallback_match_isotropic_conductor() {
        let optics = ConductorOptics::representative_stainless_steel();
        let detail = crate::surface_detail::SurfaceDetail::none(0.18);
        let brushed = Material::BrushedConductor {
            optics: optics.clone(),
            detail,
        };
        let conductor = Material::Conductor {
            optics,
            surface: ConductorSurface::try_rough(0.18).unwrap(),
        };
        let n = Vec3::new(0.0, 0.0, 1.0);
        let frame =
            crate::surface_detail::shading_frame(&detail, Point3::new(0.4, 0.25, 0.1), n).unwrap();
        let cos_o = 0.42_f64;
        let wo = Vec3::new((1.0 - cos_o * cos_o).sqrt(), 0.0, cos_o);
        let cos_i = 0.77_f64;
        let radial = (1.0 - cos_i * cos_i).sqrt();
        let wi = Vec3::new(
            radial * 0.31,
            radial * (1.0 - 0.31_f64 * 0.31).sqrt(),
            cos_i,
        );

        // Zero-detail through the derived frame: the aniso kernels collapse
        // to the isotropic ones (within the proven 1e-12 reduction bound).
        let iso = opaque_bsdf_eval(&conductor, n, wo, wi, 550.0, None, None).unwrap();
        let zero_detail = opaque_bsdf_eval(&brushed, n, wo, wi, 550.0, None, Some(&frame)).unwrap();
        assert!(iso > 0.0);
        assert!(
            (zero_detail - iso).abs() <= 1.0e-11 * iso,
            "zero-detail brushed eval diverged from isotropic: {zero_detail:.17e} vs {iso:.17e}"
        );
        let iso_pdf = bsdf_pdf(&conductor, n, wo, wi, None);
        let zero_detail_pdf = bsdf_pdf(&brushed, n, wo, wi, Some(&frame));
        assert!(
            (zero_detail_pdf - iso_pdf).abs() <= 1.0e-11 * iso_pdf,
            "zero-detail brushed pdf diverged: {zero_detail_pdf:.17e} vs {iso_pdf:.17e}"
        );

        // Pole fallback (no derivable frame): EXACTLY the isotropic
        // conductor at the base alpha, bit for bit.
        let pole = opaque_bsdf_eval(&brushed, n, wo, wi, 550.0, None, None).unwrap();
        assert_eq!(pole.to_bits(), iso.to_bits());
        assert_eq!(
            bsdf_pdf(&brushed, n, wo, wi, None).to_bits(),
            iso_pdf.to_bits()
        );
        let iso_sample = bsdf_sample(&conductor, n, wo, 0.37, 0.61, None).unwrap();
        let pole_sample = bsdf_sample(&brushed, n, wo, 0.37, 0.61, None).unwrap();
        assert_eq!(pole_sample.0.x.to_bits(), iso_sample.0.x.to_bits());
        assert_eq!(pole_sample.0.y.to_bits(), iso_sample.0.y.to_bits());
        assert_eq!(pole_sample.0.z.to_bits(), iso_sample.0.z.to_bits());
        assert_eq!(pole_sample.1.to_bits(), iso_sample.1.to_bits());
    }

    #[test]
    fn brushed_conductor_anisotropy_is_real_reciprocal_and_sample_pdf_consistent() {
        let detail = crate::surface_detail::SurfaceDetail::try_new(
            0.12,
            3.0,
            crate::surface_detail::BrushingPattern::Circular,
            0.0,
            None,
        )
        .unwrap();
        let brushed = Material::BrushedConductor {
            optics: ConductorOptics::representative_stainless_steel(),
            detail,
        };
        let n = Vec3::new(0.0, 0.0, 1.0);
        let frame =
            crate::surface_detail::shading_frame(&detail, Point3::new(0.5, -0.2, 0.0), n).unwrap();

        // The anisotropy must be OBSERVABLE: equal polar angle, azimuth
        // along the groove tangent vs across it, materially different lobes.
        let wo = Vec3::new(0.0, 0.0, 1.0);
        let cos_i = 0.6_f64;
        let radial = (1.0 - cos_i * cos_i).sqrt();
        let along = Vec3::new(
            radial * frame.tangent.x + cos_i * n.x,
            radial * frame.tangent.y + cos_i * n.y,
            radial * frame.tangent.z + cos_i * n.z,
        );
        let across = Vec3::new(
            radial * frame.bitangent.x + cos_i * n.x,
            radial * frame.bitangent.y + cos_i * n.y,
            radial * frame.bitangent.z + cos_i * n.z,
        );
        let f_along = opaque_bsdf_eval(&brushed, n, wo, along, 550.0, None, Some(&frame)).unwrap();
        let f_across =
            opaque_bsdf_eval(&brushed, n, wo, across, 550.0, None, Some(&frame)).unwrap();
        assert!(f_along > 0.0 && f_across > 0.0);
        assert!(
            f_across > 1.5 * f_along,
            "3:1 groove anisotropy must widen the cross-groove lobe: along={f_along:.6e}, across={f_across:.6e}"
        );

        // Helmholtz reciprocity: D and Smith G are wo/wi symmetric and the
        // conductor Fresnel reads the shared half vector.
        let wo_grazing = Vec3::new(0.55, 0.35, (1.0 - 0.55_f64 * 0.55 - 0.35 * 0.35).sqrt());
        let forward =
            opaque_bsdf_eval(&brushed, n, wo_grazing, across, 550.0, None, Some(&frame)).unwrap();
        let reverse =
            opaque_bsdf_eval(&brushed, n, across, wo_grazing, 550.0, None, Some(&frame)).unwrap();
        assert!(forward.is_finite() && forward > 0.0);
        assert!((forward - reverse).abs() <= 2.0e-14 * forward.abs().max(1.0));

        // Sampled directions must report their own pdf through bsdf_pdf.
        let mut accepted = 0_usize;
        for (u1, u2) in [
            (0.02, 0.11),
            (0.23, 0.47),
            (0.5, 0.5),
            (0.71, 0.09),
            (0.88, 0.93),
        ] {
            let Some((wi, sampled_pdf)) =
                bsdf_sample(&brushed, n, wo_grazing, u1, u2, Some(&frame))
            else {
                continue;
            };
            accepted += 1;
            assert!((wi.norm() - 1.0).abs() <= 3.0e-12);
            assert!(n.dot(wi) > 0.0);
            let evaluated_pdf = bsdf_pdf(&brushed, n, wo_grazing, wi, Some(&frame));
            assert!(
                (evaluated_pdf - sampled_pdf).abs() <= 4.0e-12 * sampled_pdf.abs().max(1.0),
                "brushed VNDF sample/pdf mismatch: sampled={sampled_pdf:.17e}, evaluated={evaluated_pdf:.17e}"
            );
        }
        assert!(
            accepted >= 3,
            "too few admitted brushed samples: {accepted}"
        );
    }

    #[test]
    fn tilted_brushed_reflection_preserves_unit_rays_and_matching_density() {
        use crate::surface_detail::{BrushingPattern, MAX_NORMAL_PERTURBATION_RAD, SurfaceDetail};

        let n = Vec3::new(0.0, 0.0, 1.0);
        let mut accepted = 0;
        for pattern in [BrushingPattern::Circular, BrushingPattern::Radial] {
            for angle in [0.05, 0.2, MAX_NORMAL_PERTURBATION_RAD] {
                let detail = SurfaceDetail::try_new(0.12, 3.0, pattern, angle, None).unwrap();
                let material = Material::BrushedConductor {
                    optics: ConductorOptics::representative_stainless_steel(),
                    detail,
                };
                let frame =
                    crate::surface_detail::shading_frame(&detail, Point3::new(0.5, 0.0, 0.0), n)
                        .unwrap();
                for wo in [
                    n,
                    unit(Vec3::new(0.55, 0.35, 0.4)),
                    unit(Vec3::new(-0.55, -0.35, 0.1)),
                ] {
                    let local = brushed_local(&frame, wo);
                    let round_trip = brushed_world(&frame, local);
                    assert!((round_trip.x - wo.x).abs() < 1.0e-12);
                    assert!((round_trip.y - wo.y).abs() < 1.0e-12);
                    assert!((round_trip.z - wo.z).abs() < 1.0e-12);
                    for (u1, u2) in [
                        (0.02, 0.11),
                        (0.23, 0.47),
                        (0.5, 0.5),
                        (0.71, 0.09),
                        (0.88, 0.93),
                    ] {
                        let Some((wi, sampled_pdf)) =
                            bsdf_sample(&material, n, wo, u1, u2, Some(&frame))
                        else {
                            continue;
                        };
                        accepted += 1;
                        assert!((wi.norm() - 1.0).abs() < 3.0e-12);
                        assert!(n.dot(wi) > 0.0 && frame.shading_normal.dot(wi) > 0.0);
                        let evaluated_pdf = bsdf_pdf(&material, n, wo, wi, Some(&frame));
                        assert!(
                            (evaluated_pdf - sampled_pdf).abs()
                                <= 4.0e-12 * sampled_pdf.abs().max(1.0),
                            "tilted brushed reflection density: {sampled_pdf} vs {evaluated_pdf}"
                        );
                    }
                }

                // A geometric-front direction may lie behind the tilted
                // shading plane. The VNDF sampler cannot return it, so its
                // competing density in direct-light MIS must be zero.
                let cosine = n.dot(frame.shading_normal);
                let toward_geometric = unit(Vec3::new(
                    n.x - cosine * frame.shading_normal.x,
                    n.y - cosine * frame.shading_normal.y,
                    n.z - cosine * frame.shading_normal.z,
                ));
                let wi = unit(Vec3::new(
                    toward_geometric.x - 0.01 * frame.shading_normal.x,
                    toward_geometric.y - 0.01 * frame.shading_normal.y,
                    toward_geometric.z - 0.01 * frame.shading_normal.z,
                ));
                assert!(n.dot(wi) > 0.0 && frame.shading_normal.dot(wi) < 0.0);
                assert_eq!(bsdf_pdf(&material, n, n, wi, Some(&frame)), 0.0);
                assert_eq!(
                    opaque_bsdf_eval(&material, n, n, wi, 550.0, None, Some(&frame)).unwrap(),
                    0.0
                );
            }
        }
        assert!(
            accepted >= 30,
            "too few accepted tilted reflections: {accepted}"
        );
    }

    #[test]
    fn tilted_brushed_radiance_preserves_the_local_reciprocal_law() {
        use crate::surface_detail::{BrushingPattern, SurfaceDetail};

        let n = Vec3::new(0.0, 0.0, 1.0);
        let detail =
            SurfaceDetail::try_new(0.2, 2.0, BrushingPattern::Circular, 0.35, None).unwrap();
        let material = Material::BrushedConductor {
            optics: ConductorOptics::representative_stainless_steel(),
            detail,
        };
        let frame =
            crate::surface_detail::shading_frame(&detail, Point3::new(0.5, 0.0, 0.0), n).unwrap();
        let wi = unit(Vec3::new(-0.4, 0.3, 1.0));
        for cosine in [0.1_f64, 1.0e-3, 1.0e-6] {
            let wo = Vec3::new(-(1.0 - cosine * cosine).sqrt(), 0.0, cosine);
            let forward =
                opaque_bsdf_eval(&material, n, wo, wi, 550.0, None, Some(&frame)).unwrap();
            let reverse =
                opaque_bsdf_eval(&material, n, wi, wo, 550.0, None, Some(&frame)).unwrap();
            assert!(forward > 0.0 && reverse > 0.0);

            // Remove each radiance projection to recover the same reciprocal
            // local GGX law. The effective geometric-measure BSDF itself is
            // non-symmetric; its importance adjoint swaps these arguments.
            let local_forward = forward * n.dot(wi) / frame.shading_normal.dot(wi);
            let local_reverse = reverse * n.dot(wo) / frame.shading_normal.dot(wo);
            assert!(
                (local_forward - local_reverse).abs() <= 2.0e-12 * local_forward.abs().max(1.0),
                "incorrect radiance/adjoint projection: {local_forward} vs {local_reverse}"
            );
            assert!(
                (forward - reverse).abs() > 0.01,
                "a tilted effective radiance BSDF must retain its non-symmetry"
            );
        }
    }

    #[test]
    fn tilted_brushed_furnace_stays_passive_at_geometric_grazing() {
        use crate::surface_detail::{BrushingPattern, SurfaceDetail};

        let n = Vec3::new(0.0, 0.0, 1.0);
        let detail =
            SurfaceDetail::try_new(0.2, 2.0, BrushingPattern::Circular, 0.35, None).unwrap();
        let material = Material::BrushedConductor {
            optics: ConductorOptics::representative_stainless_steel(),
            detail,
        };
        let frame =
            crate::surface_detail::shading_frame(&detail, Point3::new(0.5, 0.0, 0.0), n).unwrap();
        const SIDE: u32 = 64;

        // Independent uniform-solid-angle quadrature of the analytic
        // height-correlated anisotropic GGX law with real-form conductor Fresnel:
        // 256 cosine bins x 512 azimuth bins, stainless eta=2.718, k=3.948
        // at 550 nm. These are numerical references, not measured materials.
        for (cosine, reference) in [
            (0.1_f64, 0.496_370_141_914_479_9),
            (1.0e-3, 0.497_495_761_396_914_6),
            (1.0e-6, 0.497_534_729_034_272_6),
        ] {
            let wo = Vec3::new(-(1.0 - cosine * cosine).sqrt(), 0.0, cosine);
            let mut radiance = 0.0;
            let mut accepted = 0;
            for i in 0..SIDE {
                for j in 0..SIDE {
                    let u1 = (f64::from(i) + 0.5) / f64::from(SIDE);
                    let u2 = (f64::from(j) + 0.5) / f64::from(SIDE);
                    let Some((wi, pdf)) = bsdf_sample(&material, n, wo, u1, u2, Some(&frame))
                    else {
                        continue;
                    };
                    accepted += 1;
                    let value =
                        opaque_bsdf_eval(&material, n, wo, wi, 550.0, None, Some(&frame)).unwrap();
                    let weight = value * n.dot(wi) / pdf;
                    // For this visible-normal proposal the radiance weight
                    // reduces to Fresnel * G2/G1(wo), bounded by one. Rejected
                    // directions contribute zero; do not renormalize them.
                    assert!(
                        weight.is_finite() && (0.0..=1.0 + 1.0e-10).contains(&weight),
                        "passive tilted reflection gained radiance: {weight}"
                    );
                    radiance += weight;
                }
            }
            assert!(accepted > 3000);
            radiance /= f64::from(SIDE * SIDE);
            assert!(
                (radiance - reference).abs() < 3.0e-3,
                "tilted furnace at cosine {cosine}: {radiance} vs {reference}"
            );
        }
    }

    #[test]
    fn brushed_radial_mark_changes_shading_and_preserves_sample_pdf_agreement() {
        let detail = crate::surface_detail::SurfaceDetail::try_new(
            0.12,
            2.0,
            crate::surface_detail::BrushingPattern::Circular,
            0.0,
            Some(crate::surface_detail::RadialMark {
                azimuth_rad: 0.0,
                half_width_rad: 0.1,
            }),
        )
        .unwrap();
        let brushed = Material::BrushedConductor {
            optics: ConductorOptics::representative_stainless_steel(),
            detail,
        };
        let n = Vec3::new(0.0, 0.0, 1.0);
        let marked =
            crate::surface_detail::shading_frame(&detail, Point3::new(0.5, 0.0, 0.0), n).unwrap();
        assert!(marked.mark_covered);
        let plain =
            crate::surface_detail::shading_frame(&detail, Point3::new(0.0, 0.5, 0.0), n).unwrap();
        assert!(
            !plain.mark_covered,
            "off-sector radial point must take the unmarked brushed branch"
        );

        let wo = Vec3::new(
            0.3,
            0.2,
            (1.0_f64 - 0.3_f64 * 0.3_f64 - 0.2_f64 * 0.2_f64).sqrt(),
        );
        let expected_frame_pdf = |frame: &crate::surface_detail::ShadingFrame, wi: Vec3| {
            let half = unit(Vec3::new(wo.x + wi.x, wo.y + wi.y, wo.z + wi.z));
            let (alpha_x, alpha_y) = detail.alpha_pair_for_mark(frame.mark_covered);
            ggx_vndf_reflection_pdf_aniso(
                alpha_x,
                alpha_y,
                brushed_local(frame, wo),
                brushed_local(frame, half),
            )
        };
        let (wi, sampled_pdf) = bsdf_sample(&brushed, n, wo, 0.37, 0.61, Some(&marked))
            .expect("admitted marked sample");
        let expected_pdf = expected_frame_pdf(&marked, wi);
        assert!(
            (sampled_pdf - expected_pdf).abs() <= 4.0e-12 * sampled_pdf.abs().max(1.0),
            "marked sampler must use marked roughness: sampled={sampled_pdf:.17e}, expected={expected_pdf:.17e}"
        );
        let evaluated_pdf = bsdf_pdf(&brushed, n, wo, wi, Some(&marked));
        assert!(
            (sampled_pdf - evaluated_pdf).abs() <= 4.0e-12 * sampled_pdf.abs().max(1.0),
            "marked sample/pdf mismatch: sampled={sampled_pdf:.17e}, evaluated={evaluated_pdf:.17e}"
        );
        let (plain_wi, plain_sampled_pdf) = bsdf_sample(&brushed, n, wo, 0.37, 0.61, Some(&plain))
            .expect("admitted unmarked sample");
        let plain_expected_pdf = expected_frame_pdf(&plain, plain_wi);
        assert!(
            (plain_sampled_pdf - plain_expected_pdf).abs()
                <= 4.0e-12 * plain_sampled_pdf.abs().max(1.0),
            "unmarked sampler must use base roughness: sampled={plain_sampled_pdf:.17e}, expected={plain_expected_pdf:.17e}"
        );
        let plain_evaluated_pdf = bsdf_pdf(&brushed, n, wo, plain_wi, Some(&plain));
        assert!(
            (plain_sampled_pdf - plain_evaluated_pdf).abs()
                <= 4.0e-12 * plain_sampled_pdf.abs().max(1.0),
            "unmarked sample/pdf mismatch: sampled={plain_sampled_pdf:.17e}, evaluated={plain_evaluated_pdf:.17e}"
        );
        let marked_eval =
            opaque_bsdf_eval(&brushed, n, wo, wi, 550.0, None, Some(&marked)).unwrap();
        let plain_eval = opaque_bsdf_eval(&brushed, n, wo, wi, 550.0, None, Some(&plain)).unwrap();
        assert!(
            (marked_eval - plain_eval).abs() > 1.0e-12 * plain_eval.abs().max(1.0),
            "radial mark must reach the BSDF rather than remain identity-only"
        );
    }

    #[test]
    fn brushed_shading_frame_is_body_locked_through_instance_placement() {
        let detail = crate::surface_detail::SurfaceDetail::try_new(
            0.12,
            3.0,
            crate::surface_detail::BrushingPattern::Circular,
            0.0,
            None,
        )
        .unwrap();
        let material = Material::BrushedConductor {
            optics: ConductorOptics::representative_stainless_steel(),
            detail,
        };
        // 90-degree yaw about z: a body-locked groove chart must rotate WITH
        // the geometry, so the world tangent rotates by the same yaw.
        let half = std::f64::consts::FRAC_1_SQRT_2;
        let placement = RigidTransform::try_new([0.0, 0.0, half, half], [0.0; 3]).unwrap();
        let mesh = closed_test_slab(-0.25, 0.0);
        let placed = Scene {
            primitives: vec![Primitive {
                shape: Shape::Instance(
                    GeometryInstance::try_new(
                        9,
                        hash_domain("org.frankensim.fs-render.test.brushed-slab", &[9]),
                        SharedGeometry::mesh(mesh.clone()),
                        placement,
                    )
                    .unwrap(),
                ),
                material: material.clone(),
                emission: None,
            }],
            lights: vec![],
            environment: None,
            camera: Camera {
                eye: Point3::new(0.0, 0.0, 2.0),
                forward: Vec3::new(0.0, 0.0, -1.0),
                up: Vec3::new(0.0, 1.0, 0.0),
                half_tan: 0.25,
            },
        };
        let identity = Scene {
            primitives: vec![Primitive {
                shape: Shape::Mesh(mesh),
                material: material.clone(),
                emission: None,
            }],
            lights: vec![],
            environment: None,
            camera: Camera {
                eye: Point3::new(0.0, 0.0, 2.0),
                forward: Vec3::new(0.0, 0.0, -1.0),
                up: Vec3::new(0.0, 1.0, 0.0),
                half_tan: 0.25,
            },
        };
        with_test_cx(|cx| {
            let ray = Ray {
                origin: Point3::new(0.25, 0.4, 1.0),
                dir: Vec3::new(0.0, 0.0, -1.0),
            };
            let placed_hit = intersect(&placed, cx, &ray, None).unwrap().unwrap();
            let n = surface_frame(&placed_hit.hit, &ray).unwrap().oriented;
            let placed_frame = brushed_shading_frame(
                &placed,
                0,
                placed_hit.instance_hit.as_ref(),
                &placed_hit.hit,
                n,
                None,
            )
            .unwrap()
            .expect("off-axis hit must derive a groove frame");
            // Same MATERIAL point queried without placement: local frame.
            let local_ray = Ray {
                origin: placement
                    .inverse()
                    .unwrap()
                    .transform_point(Point3::new(0.25, 0.4, 1.0)),
                dir: Vec3::new(0.0, 0.0, -1.0),
            };
            let local_hit = intersect(&identity, cx, &local_ray, None).unwrap().unwrap();
            let n_local = surface_frame(&local_hit.hit, &local_ray).unwrap().oriented;
            let local_frame =
                brushed_shading_frame(&identity, 0, None, &local_hit.hit, n_local, None)
                    .unwrap()
                    .expect("off-axis hit must derive a groove frame");
            let rotated = placement.transform_vector(local_frame.tangent);
            assert!(
                (rotated.x - placed_frame.tangent.x).abs() <= 1.0e-12
                    && (rotated.y - placed_frame.tangent.y).abs() <= 1.0e-12
                    && (rotated.z - placed_frame.tangent.z).abs() <= 1.0e-12,
                "instance groove tangent must be the rotated body tangent: rotated={rotated:?}, placed={:?}",
                placed_frame.tangent
            );
        });
    }

    #[test]
    fn brushed_detail_is_shading_only_for_intersection_fingerprints_and_motion_vectors() {
        use crate::camera::{Aperture, CameraProjection};
        use crate::motion_vectors::{
            MotionFrame, MotionVectorComputation, PrimarySurfaceSample, RasterSize,
            compute_motion_vectors,
        };
        let detail = crate::surface_detail::SurfaceDetail::try_new(
            0.12,
            3.0,
            crate::surface_detail::BrushingPattern::Circular,
            0.2,
            Some(crate::surface_detail::RadialMark {
                azimuth_rad: 0.4,
                half_width_rad: 0.1,
            }),
        )
        .unwrap();
        let optics = ConductorOptics::representative_stainless_steel();
        let brushed = Material::BrushedConductor {
            optics: optics.clone(),
            detail,
        };
        let base = Material::Conductor {
            optics,
            surface: ConductorSurface::try_rough(0.12).unwrap(),
        };
        assert_ne!(
            brushed.content_identity(),
            base.content_identity(),
            "detail must mint a distinct material identity"
        );
        let half = std::f64::consts::FRAC_1_SQRT_2;
        let placement = RigidTransform::try_new([0.0, 0.0, half, half], [0.1, -0.2, 0.0]).unwrap();
        let scene_with = |material: Material| Scene {
            primitives: vec![Primitive {
                shape: Shape::Instance(
                    GeometryInstance::try_new(
                        11,
                        hash_domain("org.frankensim.fs-render.test.brushed-mv-slab", &[11]),
                        SharedGeometry::mesh(closed_test_slab(-0.25, 0.0)),
                        placement,
                    )
                    .unwrap(),
                ),
                material,
                emission: None,
            }],
            lights: vec![],
            environment: None,
            camera: Camera {
                eye: Point3::new(0.0, 0.0, 2.0),
                forward: Vec3::new(0.0, 0.0, -1.0),
                up: Vec3::new(0.0, 1.0, 0.0),
                half_tan: 0.25,
            },
        };
        let brushed_scene = scene_with(brushed.clone());
        let base_scene = scene_with(base.clone());
        with_test_cx(|cx| {
            let ray = Ray {
                origin: Point3::new(0.3, 0.15, 1.5),
                dir: Vec3::new(0.0, 0.0, -1.0),
            };
            let hit_a = intersect(&brushed_scene, cx, &ray, None).unwrap().unwrap();
            let hit_b = intersect(&base_scene, cx, &ray, None).unwrap().unwrap();
            // Shading detail may never move geometry: world hit, local hit,
            // and every stable fingerprint agree bit for bit.
            assert_eq!(hit_a.hit.t.to_bits(), hit_b.hit.t.to_bits());
            let ia = hit_a.instance_hit.as_ref().unwrap();
            let ib = hit_b.instance_hit.as_ref().unwrap();
            assert_eq!(ia.geometry_identity, ib.geometry_identity);
            assert_eq!(ia.frame_identity, ib.frame_identity);
            assert_eq!(ia.local_hit.t.to_bits(), ib.local_hit.t.to_bits());
            assert_eq!(
                ia.local_hit.point.x.to_bits(),
                ib.local_hit.point.x.to_bits()
            );
            assert_eq!(
                ia.local_hit.point.y.to_bits(),
                ib.local_hit.point.y.to_bits()
            );
            assert_eq!(
                ia.local_hit.point.z.to_bits(),
                ib.local_hit.point.z.to_bits()
            );

            // Motion vectors read the geometric instance hit, never the
            // brushed shading frame: identical samples under both materials.
            let raster = RasterSize::try_new(64, 64).unwrap();
            let camera = PhysicalCamera::try_look_at(
                Point3::new(0.0, 0.0, 2.0),
                Point3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                CameraProjection::try_half_tangent(0.5).unwrap(),
                5.0,
                Aperture::try_circular(0.0).unwrap(),
            )
            .unwrap();
            let Shape::Instance(instance) = &brushed_scene.primitives[0].shape else {
                unreachable!()
            };
            let frame_at =
                |time: f64| MotionFrame::from_instance(time, 7, camera.clone(), instance).unwrap();
            let mv = |instance_hit: &InstanceHit, material: &Material| {
                let sample = PrimarySurfaceSample::try_from_instance_hit(
                    instance_hit,
                    material.content_identity(),
                )
                .unwrap();
                compute_motion_vectors(
                    sample,
                    &frame_at(0.0),
                    &frame_at(0.1),
                    &frame_at(0.2),
                    raster,
                )
                .unwrap()
            };
            let mv_brushed = mv(ia, &brushed);
            let mv_base = mv(ib, &base);
            let (
                MotionVectorComputation::Available(sample_a),
                MotionVectorComputation::Available(sample_b),
            ) = (mv_brushed, mv_base)
            else {
                panic!("both materials must yield available motion vectors");
            };
            // Everything except the material identity label agrees exactly.
            assert_eq!(sample_a.identity.object_id(), sample_b.identity.object_id());
            assert_eq!(
                sample_a.identity.geometry_identity(),
                sample_b.identity.geometry_identity()
            );
            assert_eq!(
                format!("{:?}", sample_a.identity.feature()),
                format!("{:?}", sample_b.identity.feature())
            );
            assert_eq!(
                format!("{:?}", sample_a.current),
                format!("{:?}", sample_b.current)
            );
            assert_eq!(
                format!("{:?}", sample_a.previous),
                format!("{:?}", sample_b.previous)
            );
            assert_eq!(
                format!("{:?}", sample_a.next),
                format!("{:?}", sample_b.next)
            );
            assert_eq!(
                format!("{:?}", sample_a.geometric_normal_world),
                format!("{:?}", sample_b.geometric_normal_world)
            );
            assert_eq!(
                format!("{:?}", sample_a.shading_normal_world),
                format!("{:?}", sample_b.shading_normal_world)
            );
        });
    }

    #[test]
    fn lighting_admission_cancellation_preserves_tracer_cancellation_authority() {
        assert_eq!(
            TracerError::from(LightingError::Cancelled),
            TracerError::Cancelled
        );
    }

    #[test]
    fn mis_weights_only_emitters_reachable_by_the_nee_technique() {
        let bsdf_pdf = 0.25;
        let nee_pdf = 0.75;
        let previous = Some(PreviousBsdf {
            #[cfg(feature = "volumes")]
            volume_emission_competitor: false,
            pdf: DirectionalPdfPair::continuous(bsdf_pdf, bsdf_pdf).unwrap(),
            opaque_source_geometric_normal: Some(Vec3::new(0.0, 0.0, 1.0)),
            source_boundary_origin: None,
            smooth_slab: None,
        });
        assert_eq!(
            emissive_hit_weight(DirectStrategy::Mis, previous, None).to_bits(),
            1.0_f64.to_bits(),
            "an emitter absent from NEE has no competing technique"
        );
        assert_eq!(
            emissive_hit_weight(DirectStrategy::Mis, previous, Some(nee_pdf)).to_bits(),
            balance_heuristic(1, bsdf_pdf, 1, nee_pdf).to_bits()
        );
        let power_bsdf_weight =
            emissive_hit_weight(DirectStrategy::PowerMis, previous, Some(nee_pdf));
        let power_nee_weight = power_heuristic(1, nee_pdf, 1, bsdf_pdf);
        assert_eq!(
            power_bsdf_weight.to_bits(),
            power_heuristic(1, bsdf_pdf, 1, nee_pdf).to_bits()
        );
        assert_eq!(
            (power_bsdf_weight + power_nee_weight).to_bits(),
            1.0_f64.to_bits(),
            "the power-MIS BSDF-hit and NEE weights must partition one"
        );
        assert_eq!(
            emissive_hit_weight(DirectStrategy::PowerMis, previous, None).to_bits(),
            1.0_f64.to_bits(),
            "power MIS must not downweight an emitter outside NEE support"
        );
        assert_eq!(
            emissive_hit_weight(DirectStrategy::NeeOnly, previous, None).to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            emissive_hit_weight(
                DirectStrategy::NeeOnly,
                Some(PreviousBsdf {
                    #[cfg(feature = "volumes")]
                    volume_emission_competitor: false,
                    pdf: DirectionalPdfPair::delta(),
                    opaque_source_geometric_normal: None,
                    source_boundary_origin: None,
                    smooth_slab: None,
                }),
                Some(nee_pdf),
            )
            .to_bits(),
            1.0_f64.to_bits(),
            "a delta path has no competing solid-angle NEE technique"
        );
    }

    #[test]
    fn cinematic_lens_stream_v1_has_frozen_replay_bits_and_keying() {
        let sample = camera_lens_sample([0x89ab_cdef, 0x0123_4567], 17, 29).unwrap();
        assert_eq!(sample.u().to_bits(), 0x3f9f_babf_b800_0000);
        assert_eq!(sample.v().to_bits(), 0x3fe1_6175_5c60_0000);

        let reseeded = camera_lens_sample([0x89ab_cdee, 0x0123_4567], 17, 29).unwrap();
        assert_ne!(
            [sample.u().to_bits(), sample.v().to_bits()],
            [reseeded.u().to_bits(), reseeded.v().to_bits()],
            "lens stream ignored the explicit render key"
        );
    }

    #[test]
    fn dielectric_offset_is_independent_of_unrelated_world_translation() {
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let positive = Vec3::new(0.0, 0.0, 1.0);
        let negative = Vec3::new(0.0, 0.0, -1.0);
        let local = Point3::new(0.0, 0.0, 0.0);
        let translated = Point3::new(1.0e9, 0.0, 0.0);

        let local_positive = dielectric_spawn_origin(local, normal, positive);
        let translated_positive = dielectric_spawn_origin(translated, normal, positive);
        let local_negative = dielectric_spawn_origin(local, normal, negative);
        let translated_negative = dielectric_spawn_origin(translated, normal, negative);

        assert_eq!(translated_positive.x.to_bits(), translated.x.to_bits());
        assert_eq!(translated_negative.x.to_bits(), translated.x.to_bits());
        assert_eq!(translated_positive.z.to_bits(), local_positive.z.to_bits());
        assert_eq!(translated_negative.z.to_bits(), local_negative.z.to_bits());
        assert!(local_positive.z > RAY_EPS);
        assert!(local_negative.z < -RAY_EPS);
    }

    #[test]
    fn medium_stack_borrows_optical_tables_without_replicating_them() {
        assert_eq!(
            size_of::<MediumStack<'_>>(),
            (2 * MAX_MEDIUM_STACK_DEPTH + 1) * size_of::<usize>(),
            "a path stack stores only boundary IDs and optical-law references",
        );
        let glass = DielectricGlass::representative_crown();
        let mut original = MediumStack::new();
        for boundary_primitive in 0..MAX_MEDIUM_STACK_DEPTH {
            original
                .push(MediumEntry {
                    boundary_primitive,
                    glass: &glass,
                })
                .unwrap();
        }
        let mut continuation = original;
        continuation.pop();
        assert_eq!(original.len(), MAX_MEDIUM_STACK_DEPTH);
        assert_eq!(continuation.len(), MAX_MEDIUM_STACK_DEPTH - 1);
        for entry in original.iter().chain(continuation.iter()) {
            assert!(core::ptr::eq(entry.glass, &glass));
        }
    }

    #[test]
    fn exiting_medium_selects_ambient_or_the_actual_enclosing_layer() {
        let glass = DielectricGlass::representative_crown();
        let inner = MediumEntry {
            boundary_primitive: 7,
            glass: &glass,
        };

        let mut single_layer = MediumStack::new();
        single_layer.push(inner).unwrap();
        let exit_to_ambient = boundary_media(7, &glass, false, &single_layer).unwrap();
        assert_eq!(exit_to_ambient.incident, Some(glass));
        assert_eq!(exit_to_ambient.transmitted, None);

        let mut nested = MediumStack::new();
        nested
            .push(MediumEntry {
                boundary_primitive: 3,
                glass: &glass,
            })
            .unwrap();
        nested.push(inner).unwrap();
        let exit_to_enclosing_layer = boundary_media(7, &glass, false, &nested).unwrap();
        assert_eq!(exit_to_enclosing_layer.incident, Some(glass));
        assert_eq!(exit_to_enclosing_layer.transmitted, Some(glass));
    }

    fn test_entry_boundary(glass: &DielectricGlass) -> BoundaryMedia<'_> {
        BoundaryMedia {
            incident: None,
            transmitted: Some(*glass),
            transition: MediumTransition::Enter(MediumEntry {
                boundary_primitive: 7,
                glass,
            }),
        }
    }

    fn test_exit_boundary(glass: &DielectricGlass) -> BoundaryMedia<'_> {
        BoundaryMedia {
            incident: Some(*glass),
            transmitted: None,
            transition: MediumTransition::Exit {
                boundary_primitive: 7,
            },
        }
    }

    fn test_oblique_wo() -> Vec3 {
        let raw = Vec3::new(0.6, 0.0, 0.8);
        raw.scale(1.0 / raw.norm())
    }

    #[test]
    fn g1_absorbing_coated_connectors_distinguish_power_from_mis_probability() {
        use crate::conductor::{
            CauchyCoatingLayer, CoherentPeriodicCoating, ConductorDataStatus, ConductorSource,
        };
        use crate::dielectric::DielectricCoating;
        let source = ConductorSource::try_new(
            hash_domain("org.frankensim.test.absorbing-connector", b"declared-film"),
            ConductorDataStatus::Representative,
        ).unwrap();
        let coating = DielectricCoating::try_new(CoherentPeriodicCoating::try_new(
            &[CauchyCoatingLayer::try_new(
                CauchyIor::try_constant(1.8).unwrap(), 0.25, 130.0e-9,
            ).unwrap()], 1, source,
        ).unwrap()).unwrap();
        let surface = DielectricSurface::SMOOTH.with_coating(coating);
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let close = |actual: f64, expected: f64| {
            assert!((actual - expected).abs() <= 2.0e-14,
                "actual={actual:.17e}, expected={expected:.17e}");
        };
        for wavelength in [420.0, 550.0, 720.0] {
            for cosine in [0.55_f64, 1.0] {
                let travel = Vec3::new((1.0 - cosine * cosine).sqrt(), 0.0, -cosine);
                let entry = deterministic_surface_transmission(normal, travel,
                    1.0, 1.5, &surface, wavelength, false).unwrap();
                let exit = deterministic_surface_transmission(normal, entry.direction,
                    1.5, 1.0, &surface, wavelength, true).unwrap();
                let entry_fresnel = surface.interface(wavelength, false).unwrap()
                    .fresnel(cosine, 1.0, 1.5).unwrap();
                let internal_fresnel = surface.interface(wavelength, true).unwrap()
                    .fresnel(-entry.direction.z, 1.5, 1.0).unwrap();
                close(entry.transmittance, entry_fresnel.transmittance);
                close(exit.transmittance, internal_fresnel.transmittance);
                assert!(entry.probability > entry.transmittance + 0.1);
                assert!(exit.probability > exit.transmittance + 0.1);
                let transmitted = [0.0, 1.0_f64.next_down()].into_iter().find_map(|u| {
                    let sample = surface.interface(wavelength, false).unwrap()
                        .sample_smooth(normal, travel.scale(-1.0), 1.0, 1.5, u).unwrap();
                    (sample.event == DielectricEvent::Transmission).then_some(sample)
                }).unwrap();
                close(entry.probability, transmitted.probability);
                close(entry.transmittance,
                    transmitted.probability * transmitted.radiance_weight * 1.5_f64.powi(2));
                // TT and TRT have different powers and branch densities. The
                // reciprocal radiance eta factors cancel between entry/exit.
                for (powers, proposals) in [
                    ([entry.transmittance, exit.transmittance, 1.0],
                        [entry.probability, exit.probability, 1.0]),
                    ([entry.transmittance, internal_fresnel.reflectance, exit.transmittance],
                        [entry.probability, internal_fresnel.event_probabilities()[0], exit.probability]),
                ] {
                    let physical = powers.into_iter().product::<f64>();
                    let full_probability = proposals.into_iter().product::<f64>();
                    assert!(full_probability > physical);
                    for remaining_splits in 0..=2 {
                        let probability = competing_dielectric_event_probability(
                            proposals, remaining_splits,
                        ).unwrap();
                        let random_walk_weight = powers.into_iter().zip(proposals).enumerate()
                            .map(|(i, (power, proposal))| if i < remaining_splits as usize {
                                power
                            } else { power / proposal }).product::<f64>();
                        close(probability * random_walk_weight, physical);
                        for strategy in [DirectStrategy::Mis, DirectStrategy::PowerMis] {
                            let nee = slab_nee_mis_weight(strategy, 0.73, 0.29, probability, true).unwrap();
                            let bsdf = match strategy {
                                DirectStrategy::Mis => balance_heuristic(1, 0.29 * probability, 1, 0.73),
                                DirectStrategy::PowerMis => power_heuristic(1, 0.29 * probability, 1, 0.73),
                                _ => unreachable!(),
                            };
                            close(nee + bsdf, 1.0);
                            close(nee * physical + bsdf * probability * random_walk_weight, physical);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn g1_coated_dielectric_packets_connectors_and_reverse_pdf_share_optics() {
        use crate::conductor::{
            CauchyCoatingLayer, CoherentPeriodicCoating, ConductorDataStatus, ConductorSource,
        };
        use crate::dielectric::DielectricCoating;
        let source = ConductorSource::try_new(
            hash_domain("org.frankensim.test.dielectric-coating-transport", b"synthetic"),
            ConductorDataStatus::Representative,
        )
        .unwrap();
        let coating = DielectricCoating::try_new(
            CoherentPeriodicCoating::try_new(
                &[CauchyCoatingLayer::try_new(
                    CauchyIor::try_constant(1.5).unwrap(), 0.0, 550.0e-9 / 6.0,
                )
                .unwrap()],
                1,
                source,
            )
            .unwrap(),
        )
        .unwrap();
        let glass = DielectricGlass::new(
            CauchyIor::try_constant(2.25).unwrap(), BeerLambertAbsorption::CLEAR,
            GlassProvenance::Custom,
        );
        let surface = DielectricSurface::SMOOTH.with_coating(coating);
        let boundary = test_entry_boundary(&glass);
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let wavelengths = [450.0, 550.0, 650.0, 750.0];
        let sample = sample_dielectric_path(normal, normal, surface, &boundary,
            &wavelengths, 1, 0.2, 0.7, 0.8).unwrap().unwrap();
        assert_eq!(sample.event, DielectricEvent::Transmission);
        assert!(sample.delta);
        for (lane, wavelength) in wavelengths.into_iter().enumerate() {
            let response = surface.interface(wavelength, false).unwrap().fresnel(1.0, 1.0, 2.25).unwrap();
            assert_relative_close(sample.weights[lane], response.transmittance / 2.25_f64.powi(2),
                3.0e-14, "coherent packet transmission");
        }
        let connector = deterministic_surface_transmission(normal, normal.scale(-1.0),
            1.0, 2.25, &surface, 550.0, false).unwrap();
        assert_eq!(connector.direction, sample.direction);
        assert_relative_close(connector.probability, 1.0, 3.0e-14, "coated connector probability");
        let rough = DielectricSurface::try_rough(0.18).unwrap().with_coating(coating);
        let rough_sample = sample_dielectric_path(normal, test_oblique_wo(), rough, &boundary,
            &wavelengths, 0, 0.21, 0.67, 0.999).unwrap().unwrap();
        assert_eq!(rough_sample.event, DielectricEvent::Transmission);
        let reverse = reverse_dielectric_pdf(normal, test_oblique_wo(), rough_sample.direction,
            rough, boundary, wavelengths[0]).unwrap();
        let expected = rough.interface(wavelengths[0], true).unwrap().evaluate_rough(
            normal.scale(-1.0), rough_sample.direction, test_oblique_wo(), 2.25, 1.0, 0.18,
        ).unwrap();
        assert_eq!(reverse, expected.pdf);
        assert_ne!(Material::Dielectric { glass, surface }.content_identity(),
            Material::Dielectric { glass, surface: DielectricSurface::SMOOTH }.content_identity());
    }

    #[test]
    fn g1_absorbing_packets_and_slab_connectors_separate_power_from_proposal() {
        use crate::conductor::{CauchyCoatingLayer, CoherentPeriodicCoating,
            ConductorDataStatus, ConductorSource};
        use crate::dielectric::DielectricCoating;
        let source = ConductorSource::try_new(
            hash_domain("org.frankensim.test.absorbing-dielectric", b"synthetic-passive-film"),
            ConductorDataStatus::Representative,
        ).unwrap();
        let coating = DielectricCoating::try_new(CoherentPeriodicCoating::try_new(
            &[CauchyCoatingLayer::try_new(CauchyIor::try_constant(1.7).unwrap(),
                0.22, 73.0e-9).unwrap()], 1, source,
        ).unwrap()).unwrap();
        let surface = DielectricSurface::SMOOTH.with_coating(coating);
        let glass = DielectricGlass::new(CauchyIor::try_constant(1.5).unwrap(),
            BeerLambertAbsorption::try_constant(0.4).unwrap(), GlassProvenance::Custom);
        let boundary = test_entry_boundary(&glass);
        let normal = Vec3::new(0.0, 0.0, 1.0);
        // Independent single-film Airy powers, not an R+T=1 construction.
        let (r, t) = (0.1083666104871264, 0.6299495843544911);
        for (u, event, weight) in [
            (0.0, DielectricEvent::Reflection, r + t),
            (0.999, DielectricEvent::Transmission, (r + t) / 2.25),
        ] {
            let actual = sample_dielectric_path(normal, normal, surface, &boundary,
                &[550.0; PACKET], 0, 0.0, 0.0, u).unwrap().unwrap();
            assert_eq!(actual.event, event);
            for lane in actual.weights { assert_near(lane, weight, 2.0e-12, "absorbing packet weight"); }
        }
        let event = deterministic_surface_transmission(normal, normal.scale(-1.0),
            1.0, 1.5, &surface, 550.0, false).unwrap();
        assert_near(event.transmittance, t, 2.0e-12, "physical coating power");
        assert_near(event.probability, t / (r + t), 2.0e-12, "surviving event proposal");
        assert!(event.probability > event.transmittance + 0.1);

        with_test_cx(|cx| {
            let (mut scene, direct) = slab_visibility_scene(false);
            scene.primitives[0].material = Material::Dielectric { glass, surface };
            let origin = scene.camera.eye;
            let ray = Ray { origin: origin.offset(normal.scale(RAY_EPS)), dir: direct.direction };
            let hit = intersect(&scene, cx, &ray, None).unwrap().unwrap();
            let slab = discover_parallel_slab(&scene, cx, &ray, hit, None).unwrap();
            let lane = trace_parallel_slab_direct_lane(&scene, cx, None,
                origin, normal, None, slab, direct, 550.0).unwrap();
            assert!(lane.visible);
            let entry = surface.interface(550.0, false).unwrap()
                .fresnel(lane.incident_direction.z, 1.0, 1.5).unwrap();
            let exit = surface.interface(550.0, true).unwrap()
                .fresnel(entry.transmitted_cosine, 1.5, 1.0).unwrap();
            let probabilities = [entry.transmittance / (entry.reflectance + entry.transmittance),
                exit.transmittance / (exit.reflectance + exit.transmittance), 1.0];
            for (actual, expected) in lane.event_probabilities.into_iter().zip(probabilities) {
                assert_near(actual, expected, 2.0e-12, "connector conditional probability");
            }
            assert_near(lane.transmission_probability, probabilities[0] * probabilities[1],
                2.0e-12, "connector stochastic density");
            let beer = (-0.4 * slab.thickness_m / entry.transmitted_cosine).exp();
            assert_near(lane.radiance_transport, entry.transmittance * exit.transmittance * beer,
                2.0e-12, "coating and independent bulk absorption");
            assert!(lane.radiance_transport < lane.transmission_probability);
            assert_eq!(competing_dielectric_event_probability(lane.event_probabilities, 2).unwrap(), 1.0);
        });
    }

    #[test]
    fn g1_coating_null_splits_packet_before_hero_event_conditioning() {
        use crate::conductor::{
            CauchyCoatingLayer, CoherentPeriodicCoating, ConductorDataStatus, ConductorSource,
        };
        use crate::dielectric::DielectricCoating;
        let source = ConductorSource::try_new(
            hash_domain("org.frankensim.test.coating-null-support", b"synthetic"),
            ConductorDataStatus::Representative,
        ).unwrap();
        // n(500 nm)=1.5 exactly, equal to both bulk media. The film is optically
        // null only in that lane; the other phase indices and reflections differ.
        let cell = [CauchyCoatingLayer::try_new(
            CauchyIor::try_new(1.0, 0.125, 0.0).unwrap(), 0.0, 120.0e-9,
        ).unwrap()];
        let surface = DielectricSurface::SMOOTH.with_coating(DielectricCoating::try_new(
            CoherentPeriodicCoating::try_new(&cell, 1, source).unwrap(),
        ).unwrap());
        let glass = DielectricGlass::new(CauchyIor::try_constant(1.5).unwrap(),
            BeerLambertAbsorption::CLEAR, GlassProvenance::Custom);
        let boundary = BoundaryMedia {
            incident: Some(glass), transmitted: Some(glass),
            transition: MediumTransition::Enter(MediumEntry { boundary_primitive: 7, glass: &glass }),
        };
        let wavelengths = [400.0, 500.0, 600.0, 700.0];
        assert!(!should_split_dispersive_boundary(None, &boundary, &wavelengths).unwrap());
        assert!(should_split_spectral_boundary(None, &surface, &boundary, &wavelengths).unwrap());
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let lanes = sample_dispersive_dielectric_lanes(normal, normal, surface, &boundary,
            &wavelengths, 0.2, 0.7, 0.0).unwrap();
        assert_eq!(lanes[1].unwrap().event, DielectricEvent::Transmission);
        for lane in [0, 2, 3] {
            assert_eq!(lanes[lane].unwrap().event, DielectricEvent::Reflection);
            assert!(lanes[lane].unwrap().weight > 0.0);
        }
        for lane in 0..PACKET {
            assert!(!should_split_spectral_boundary(Some(lane), &surface, &boundary, &wavelengths).unwrap());
        }
        assert_eq!(maximum_spectral_suffixes(false, SMOOTH_DIELECTRIC_SPLIT_BUDGET), 16);
    }

    fn assert_relative_close(observed: f64, expected: f64, tolerance: f64, context: &str) {
        assert!(
            (observed - expected).abs() <= tolerance * observed.abs().max(expected.abs()).max(1.0),
            "{context}: observed={observed:.17e}, expected={expected:.17e}"
        );
    }

    #[test]
    fn dispersive_split_is_unbiased_deterministic_and_uses_lane_snell_directions() {
        let glass = DielectricGlass::representative_crown();
        let boundary = test_entry_boundary(&glass);
        let lambdas = hero_wavelengths(411.25, PACKET, LAMBDA_MIN, LAMBDA_MAX);
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let wo = test_oblique_wo();
        let reflected = sample_dispersive_dielectric_lanes(
            normal,
            wo,
            DielectricSurface::SMOOTH,
            &boundary,
            &lambdas,
            0.2,
            0.7,
            0.0,
        )
        .unwrap();
        let transmitted = sample_dispersive_dielectric_lanes(
            normal,
            wo,
            DielectricSurface::SMOOTH,
            &boundary,
            &lambdas,
            0.2,
            0.7,
            FORCED_TRANSMISSION_EVENT_SAMPLE,
        )
        .unwrap();
        let replay = sample_dispersive_dielectric_lanes(
            normal,
            wo,
            DielectricSurface::SMOOTH,
            &boundary,
            &lambdas,
            0.2,
            0.7,
            FORCED_TRANSMISSION_EVENT_SAMPLE,
        )
        .unwrap();
        for lane in 0..PACKET {
            let reflection = reflected[lane].unwrap();
            let continuation = transmitted[lane].unwrap();
            let replayed = replay[lane].unwrap();
            assert_eq!(reflection.event, DielectricEvent::Reflection);
            assert_eq!(continuation.event, DielectricEvent::Transmission);
            assert_eq!(continuation.direction, replayed.direction);
            assert_eq!(continuation.weight.to_bits(), replayed.weight.to_bits());
            let eta_i = medium_ior(boundary.incident, lambdas[lane]).unwrap();
            let eta_t = medium_ior(boundary.transmitted, lambdas[lane]).unwrap();
            let fresnel = fresnel_dielectric(normal.dot(wo), eta_i, eta_t).unwrap();
            let expected = fresnel.reflectance
                + (1.0 - fresnel.reflectance) * (eta_i / eta_t) * (eta_i / eta_t);
            let observed = fresnel.reflectance * reflection.weight
                + (1.0 - fresnel.reflectance) * continuation.weight;
            assert_relative_close(observed, expected, 4.0e-14, "smooth split expectation");
        }
        assert_ne!(
            transmitted[0].unwrap().direction.x.to_bits(),
            transmitted[3].unwrap().direction.x.to_bits(),
            "dispersive companions followed one refracted direction"
        );
    }

    #[test]
    fn rough_split_proposal_replays_bsdf_and_children_cannot_resplit() {
        let glass = DielectricGlass::representative_crown();
        let boundary = test_entry_boundary(&glass);
        let lambdas = hero_wavelengths(437.0, PACKET, LAMBDA_MIN, LAMBDA_MAX);
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let wo = test_oblique_wo();
        let split = sample_dispersive_dielectric_lanes(
            normal,
            wo,
            DielectricSurface::POLISHED,
            &boundary,
            &lambdas,
            0.31,
            0.67,
            FORCED_TRANSMISSION_EVENT_SAMPLE,
        )
        .unwrap();
        assert!(should_split_dispersive_boundary(None, &boundary, &lambdas).unwrap());
        for lane in 0..PACKET {
            assert!(
                !should_split_dispersive_boundary(Some(lane), &boundary, &lambdas).unwrap(),
                "rough monochromatic child lane {lane} was allowed to split again"
            );
            let continuation = split[lane].unwrap();
            assert_eq!(continuation.event, DielectricEvent::Transmission);
            let eta_i = medium_ior(boundary.incident, lambdas[lane]).unwrap();
            let eta_t = medium_ior(boundary.transmitted, lambdas[lane]).unwrap();
            let evaluation = evaluate_rough_dielectric(
                normal,
                wo,
                continuation.direction,
                eta_i,
                eta_t,
                DielectricSurface::POLISHED.roughness_alpha().unwrap(),
            )
            .unwrap();
            assert_relative_close(
                evaluation.pdf,
                continuation.pdf,
                2.0e-12,
                "lane-native proposal PDF",
            );
            assert_relative_close(
                continuation.weight,
                evaluation.value * normal.dot(continuation.direction).abs() / continuation.pdf,
                2.0e-12,
                "rough split sample/PDF replay",
            );
        }
    }

    #[test]
    fn dispersive_exit_split_preserves_companion_transmission_across_tir_threshold() {
        let glass = DielectricGlass::representative_crown();
        let boundary = test_exit_boundary(&glass);
        let lambdas = hero_wavelengths(411.25, PACKET, LAMBDA_MIN, LAMBDA_MAX);
        let mut high_ior_lane = 0;
        let mut low_ior_lane = 0;
        let mut high_ior = medium_ior(boundary.incident, lambdas[0]).unwrap();
        let mut low_ior = high_ior;
        for (lane, &lambda) in lambdas.iter().enumerate().skip(1) {
            let ior = medium_ior(boundary.incident, lambda).unwrap();
            if ior > high_ior {
                high_ior = ior;
                high_ior_lane = lane;
            }
            if ior < low_ior {
                low_ior = ior;
                low_ior_lane = lane;
            }
        }
        assert!(high_ior > low_ior);
        let incident_sine = 0.5 * (high_ior.recip() + low_ior.recip());
        let incident_cosine = (1.0 - incident_sine * incident_sine).sqrt();
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let wo = Vec3::new(incident_sine, 0.0, incident_cosine);
        assert!(should_split_dispersive_boundary(None, &boundary, &lambdas).unwrap());

        for surface in [DielectricSurface::SMOOTH, DielectricSurface::POLISHED] {
            // A nearly normal sampled microfacet keeps the rough case inside
            // the same interval between the two wavelength critical angles.
            let split = sample_dispersive_dielectric_lanes(
                normal,
                wo,
                surface,
                &boundary,
                &lambdas,
                1.0e-12,
                0.37,
                FORCED_TRANSMISSION_EVENT_SAMPLE,
            )
            .unwrap();
            let tir = split[high_ior_lane].unwrap();
            let transmitting = split[low_ior_lane].unwrap();
            assert_eq!(tir.event, DielectricEvent::Reflection);
            assert_eq!(transmitting.event, DielectricEvent::Transmission);
            assert!(tir.direction.z > 0.0);
            assert!(transmitting.direction.z < 0.0);
            assert!(transmitting.weight > 0.0);
        }
    }

    #[test]
    fn two_forced_splits_consume_budget_and_bound_spectral_work() {
        assert_eq!(SMOOTH_DIELECTRIC_SPLIT_BUDGET, 2);
        let remaining_after_first =
            consume_smooth_dielectric_split(SMOOTH_DIELECTRIC_SPLIT_BUDGET).unwrap();
        assert_eq!(remaining_after_first, 1);
        let remaining_after_second =
            consume_smooth_dielectric_split(remaining_after_first).unwrap();
        assert_eq!(remaining_after_second, 0);
        assert_eq!(
            consume_smooth_dielectric_split(remaining_after_second),
            None
        );

        assert_eq!(maximum_spectral_suffixes(false, 0), PACKET as u64);
        assert_eq!(maximum_spectral_suffixes(false, remaining_after_first), 8);
        assert_eq!(maximum_spectral_suffixes(true, remaining_after_first), 2);
        assert_eq!(maximum_spectral_suffixes(true, remaining_after_second), 1);
        assert_eq!(
            maximum_spectral_suffixes(true, SMOOTH_DIELECTRIC_SPLIT_BUDGET),
            4
        );
        assert_eq!(
            maximum_spectral_suffixes(false, SMOOTH_DIELECTRIC_SPLIT_BUDGET),
            16
        );
        for max_depth in 0..64_u32 {
            let bound = maximum_spectral_traversals(max_depth);
            assert_eq!(bound, u64::from(max_depth) * 16);
        }

        let glass = DielectricGlass::new(
            CauchyIor::try_constant(1.52).unwrap(),
            BeerLambertAbsorption::CLEAR,
            GlassProvenance::Custom,
        );
        let boundary = test_entry_boundary(&glass);
        let lambdas = hero_wavelengths(463.0, PACKET, LAMBDA_MIN, LAMBDA_MAX);
        assert!(!boundary_direction_is_wavelength_dependent(&boundary, &lambdas).unwrap());
        assert!(!should_split_dispersive_boundary(None, &boundary, &lambdas).unwrap());
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let wo = test_oblique_wo();
        let first = sample_dielectric_path(
            normal,
            wo,
            DielectricSurface::POLISHED,
            &boundary,
            &lambdas,
            0,
            0.23,
            0.71,
            FORCED_TRANSMISSION_EVENT_SAMPLE,
        )
        .unwrap()
        .unwrap();
        let last = sample_dielectric_path(
            normal,
            wo,
            DielectricSurface::POLISHED,
            &boundary,
            &lambdas,
            PACKET - 1,
            0.23,
            0.71,
            FORCED_TRANSMISSION_EVENT_SAMPLE,
        )
        .unwrap()
        .unwrap();
        assert_eq!(first.direction, last.direction);
        assert_eq!(first.pdf.to_bits(), last.pdf.to_bits());
        assert_eq!(
            first.weights.map(f64::to_bits),
            last.weights.map(f64::to_bits)
        );
    }

    #[test]
    fn four_lane_split_reduces_equal_sample_chroma_variance_without_mean_shift() {
        const SAMPLES: u32 = 4_096;
        let glass = DielectricGlass::representative_crown();
        let boundary = test_entry_boundary(&glass);
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let wo = test_oblique_wo();
        let mut collapsed = AdaptivePixelAccumulator::EMPTY;
        let mut split_accumulator = AdaptivePixelAccumulator::EMPTY;
        for sample_index in 0..SAMPLES {
            let hero = LAMBDA_MIN
                + (f64::from(sample_index) + 0.5) / f64::from(SAMPLES) * (LAMBDA_MAX - LAMBDA_MIN);
            let lambdas = hero_wavelengths(hero, PACKET, LAMBDA_MIN, LAMBDA_MAX);
            let draw = philox4x32_10(
                [sample_index, 0x7370_6c69, 0x745f_7633, 0],
                [0x4c41_4e45, 0x5350_4c49],
            );
            let sampled = sample_dielectric_path(
                normal,
                wo,
                DielectricSurface::SMOOTH,
                &boundary,
                &lambdas,
                0,
                0.2,
                0.7,
                u32_unit(draw[0]),
            )
            .unwrap()
            .unwrap();
            let mut old_xyz = [0.0; 3];
            let mut split_xyz = [0.0; 3];
            if sampled.event == DielectricEvent::Reflection {
                for lane in 0..PACKET {
                    let basis = [
                        cie_x(lambdas[lane]),
                        cie_y(lambdas[lane]),
                        cie_z(lambdas[lane]),
                    ];
                    for channel in 0..3 {
                        old_xyz[channel] += sampled.weights[lane] * basis[channel];
                    }
                }
            } else {
                old_xyz = [
                    PACKET as f64 * sampled.weights[0] * cie_x(lambdas[0]),
                    PACKET as f64 * sampled.weights[0] * cie_y(lambdas[0]),
                    PACKET as f64 * sampled.weights[0] * cie_z(lambdas[0]),
                ];
            }
            let continuations = sample_dispersive_dielectric_lanes(
                normal,
                wo,
                DielectricSurface::SMOOTH,
                &boundary,
                &lambdas,
                0.2,
                0.7,
                u32_unit(draw[0]),
            )
            .unwrap();
            for lane in 0..PACKET {
                let weight = continuations[lane].unwrap().weight;
                split_xyz[0] += weight * cie_x(lambdas[lane]);
                split_xyz[1] += weight * cie_y(lambdas[lane]);
                split_xyz[2] += weight * cie_z(lambdas[lane]);
            }
            collapsed.push(old_xyz).unwrap();
            split_accumulator.push(split_xyz).unwrap();
        }
        for channel in 0..3 {
            let mean_gap =
                (collapsed.mean_xyz()[channel] - split_accumulator.mean_xyz()[channel]).abs();
            let conservative_standard_error = ((collapsed.sample_variance_xyz()[channel]
                + split_accumulator.sample_variance_xyz()[channel])
                / f64::from(SAMPLES))
            .sqrt();
            assert!(mean_gap <= 5.0 * conservative_standard_error);
        }
        let old_chroma_variance =
            collapsed.sample_variance_xyz()[0] + collapsed.sample_variance_xyz()[2];
        let split_chroma_variance =
            split_accumulator.sample_variance_xyz()[0] + split_accumulator.sample_variance_xyz()[2];
        assert!(
            split_chroma_variance < 0.4 * old_chroma_variance,
            "split chroma variance was not materially lower: old={old_chroma_variance:.9e}, split={split_chroma_variance:.9e}"
        );
    }

    #[test]
    fn adaptive_policy_admission_canonicalizes_zero_and_fixes_checkpoints() {
        assert_eq!(
            AdaptiveSamplingConfig::try_new(1, 1, 0.0, 0.0, 0.0),
            Err(AdaptiveSamplingError::InvalidMinimumSamples)
        );
        assert_eq!(
            AdaptiveSamplingConfig::try_new(2, 0, 0.0, 0.0, 0.0),
            Err(AdaptiveSamplingError::InvalidBatchSamples)
        );
        for (field, value) in [
            ("absolute_error", -1.0),
            ("relative_error", f64::NAN),
            ("dark_floor", f64::INFINITY),
        ] {
            let values = match field {
                "absolute_error" => (value, 0.0, 0.0),
                "relative_error" => (0.0, value, 0.0),
                _ => (0.0, 0.0, value),
            };
            assert_eq!(
                AdaptiveSamplingConfig::try_new(2, 1, values.0, values.1, values.2),
                Err(AdaptiveSamplingError::InvalidThreshold { field })
            );
        }

        let policy = AdaptiveSamplingConfig::try_new(3, 4, -0.0, -0.0, -0.0)
            .expect("signed zero is a valid nonnegative threshold");
        assert_eq!(policy.absolute_error().to_bits(), 0.0_f64.to_bits());
        assert_eq!(policy.relative_error().to_bits(), 0.0_f64.to_bits());
        assert_eq!(policy.dark_floor().to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            (0..=12)
                .filter(|samples| policy.is_checkpoint(*samples, 12))
                .collect::<Vec<_>>(),
            vec![3, 7, 11, 12],
            "the hard ceiling is a final truncated checkpoint"
        );
        assert_eq!(
            policy.validate_maximum(2),
            Err(AdaptiveSamplingError::MaximumBelowMinimum)
        );
    }

    #[test]
    fn adaptive_welford_boundary_and_final_checkpoint_precedence_are_exact() {
        let mut pixel = AdaptivePixelAccumulator::EMPTY;
        pixel.push([1.0; 3]).unwrap();
        pixel.push([3.0; 3]).unwrap();
        assert_eq!(pixel.sum_xyz.map(f64::to_bits), [4.0; 3].map(f64::to_bits));
        assert_eq!(
            pixel.mean_xyz().map(f64::to_bits),
            [2.0; 3].map(f64::to_bits)
        );
        assert_eq!(
            pixel.sample_variance_xyz().map(f64::to_bits),
            [2.0; 3].map(f64::to_bits)
        );
        assert_eq!(
            pixel.dispersion_proxy_xyz().map(f64::to_bits),
            [1.0; 3].map(f64::to_bits)
        );

        let exact = AdaptiveSamplingConfig::try_new(2, 1, 1.0, 0.0, 0.0).unwrap();
        assert_eq!(
            pixel.decision(exact, 2),
            Some(AdaptiveDecision::ErrorThreshold),
            "threshold equality wins, including at the hard ceiling"
        );
        let next_down = f64::from_bits(1.0_f64.to_bits() - 1);
        let strict = AdaptiveSamplingConfig::try_new(2, 1, next_down, 0.0, 0.0).unwrap();
        assert_eq!(
            pixel.decision(strict, 2),
            Some(AdaptiveDecision::MaximumSamples)
        );
    }

    #[test]
    fn adaptive_accumulator_failures_are_transactional() {
        let mut pixel = AdaptivePixelAccumulator::EMPTY;
        pixel.push([1.0, 2.0, 3.0]).unwrap();
        let before_nan = pixel;
        assert_eq!(
            pixel.push([4.0, f64::NAN, 6.0]),
            Err(AdaptiveSamplingError::NonFiniteSample)
        );
        assert_eq!(pixel, before_nan);

        let mut later_channel_overflow = AdaptivePixelAccumulator {
            sum_xyz: [1.0, f64::MAX, 1.0],
            mean_xyz: [1.0, f64::MAX, 1.0],
            m2_xyz: [0.0; 3],
            samples: 1,
            decision: None,
        };
        let before_overflow = later_channel_overflow;
        assert_eq!(
            later_channel_overflow.push([2.0, f64::MAX, 2.0]),
            Err(AdaptiveSamplingError::InvalidMoment)
        );
        assert_eq!(later_channel_overflow, before_overflow);

        let mut count_overflow = AdaptivePixelAccumulator {
            samples: u32::MAX,
            ..AdaptivePixelAccumulator::EMPTY
        };
        let before_count = count_overflow;
        assert_eq!(
            count_overflow.push([0.0; 3]),
            Err(AdaptiveSamplingError::SampleCountOverflow)
        );
        assert_eq!(count_overflow, before_count);
    }

    #[test]
    fn adaptive_hdr_moments_and_power_of_two_scaling_remain_stable() {
        let mut hdr = AdaptivePixelAccumulator::EMPTY;
        for value in [1.0e12 + 1.0, 1.0e12 + 2.0, 1.0e12 + 3.0, 1.0e12 + 4.0] {
            hdr.push([value; 3]).unwrap();
        }
        let expected_variance = 5.0 / 3.0;
        for variance in hdr.sample_variance_xyz() {
            assert!(
                (variance - expected_variance).abs() <= 2.0 * f64::EPSILON,
                "centered HDR variance drifted: actual={variance:?} expected={expected_variance:?}"
            );
        }

        let mut base = AdaptivePixelAccumulator::EMPTY;
        let mut scaled = AdaptivePixelAccumulator::EMPTY;
        for sample in [[1.0, 2.0, 4.0], [3.0, 6.0, 8.0], [5.0, 10.0, 16.0]] {
            base.push(sample).unwrap();
            scaled.push(sample.map(|value| value * 8.0)).unwrap();
        }
        assert_eq!(
            scaled.sum_xyz.map(f64::to_bits),
            base.sum_xyz.map(|value| value * 8.0).map(f64::to_bits)
        );
        assert_eq!(
            scaled.mean_xyz.map(f64::to_bits),
            base.mean_xyz.map(|value| value * 8.0).map(f64::to_bits)
        );
        assert_eq!(
            scaled.m2_xyz.map(f64::to_bits),
            base.m2_xyz.map(|value| value * 64.0).map(f64::to_bits)
        );
        let base_policy = AdaptiveSamplingConfig::try_new(2, 1, 0.25, 0.1, 0.5).unwrap();
        let scaled_policy = AdaptiveSamplingConfig::try_new(2, 1, 2.0, 0.1, 4.0).unwrap();
        assert_eq!(base.meets(base_policy), scaled.meets(scaled_policy));
    }

    #[test]
    fn adaptive_dark_floor_is_per_channel_and_does_not_hide_a_noisy_channel() {
        let mut pixel = AdaptivePixelAccumulator::EMPTY;
        pixel.push([0.0, 0.0, 0.0]).unwrap();
        pixel.push([0.02, 0.0, 0.0]).unwrap();
        assert_eq!(
            pixel.dispersion_proxy_xyz().map(f64::to_bits),
            [0.01, 0.0, 0.0].map(f64::to_bits)
        );

        let without_floor = AdaptiveSamplingConfig::try_new(2, 1, 0.0, 0.01, 0.0).unwrap();
        assert!(
            !pixel.meets(without_floor),
            "one unresolved channel must keep the whole pixel active"
        );
        let with_floor = AdaptiveSamplingConfig::try_new(2, 1, 0.0, 0.01, 1.0).unwrap();
        assert!(
            pixel.meets(with_floor),
            "dark-floor equality should admit the declared channel threshold"
        );
    }
}

// ---- BSDF machinery --------------------------------------------------

/// Cosine-weighted hemisphere sample around `n` using `det` trig (this
/// path feeds the frozen goldens; the crate-root helper uses platform
/// trig and stays for the un-hashed v0 batteries). The shared all-sphere
/// frame preserves the cosine measure: snapping a nearly polar normal to
/// fixed tangents changes both ray length and the directional density.
fn cosine_sample(n: Vec3, u1: f64, u2: f64) -> (Vec3, f64) {
    let r = u1.sqrt();
    let phi = 2.0 * PI * u2;
    let (sp, cp) = (det::sin(phi), det::cos(phi));
    let z = (1.0 - u1).max(0.0).sqrt();
    (to_world_all_sphere(n, [r * cp, r * sp, z]), z / PI)
}

fn ggx_d(alpha: f64, cos_m: f64) -> f64 {
    if cos_m <= 0.0 {
        return 0.0;
    }
    let a2 = alpha * alpha;
    let c2 = cos_m * cos_m;
    let t = c2 * (a2 - 1.0) + 1.0;
    a2 / (PI * t * t)
}

fn smith_g1(alpha: f64, cos_v: f64) -> f64 {
    let a2 = alpha * alpha;
    2.0 * cos_v / (cos_v + (a2 + (1.0 - a2) * cos_v * cos_v).sqrt())
}

fn schlick(f0: f64, cos_i: f64) -> f64 {
    let m = (1.0 - cos_i).clamp(0.0, 1.0);
    let m2 = m * m;
    let m5 = m2 * m2 * m; // explicit powers — never powi (hazard class)
    f0 + (1.0 - f0) * m5
}

fn bsdf_eval(mat: &Material, n: Vec3, wo: Vec3, wi: Vec3, lambda: f64) -> f64 {
    let (cos_o, cos_i) = (n.dot(wo), n.dot(wi));
    if cos_o <= 0.0 || cos_i <= 0.0 {
        return 0.0;
    }
    match mat {
        Material::Lambertian { reflectance } => reflectance.eval(lambda) / PI,
        Material::GrayDiffuseThermal { surface } => surface.reflectance() / PI,
        Material::Ggx { reflectance, alpha } => {
            let hsum = Vec3::new(wo.x + wi.x, wo.y + wi.y, wo.z + wi.z);
            let hn = hsum.norm();
            if hn < 1e-12 {
                return 0.0;
            }
            let m = hsum.scale(1.0 / hn);
            let d = ggx_d(*alpha, n.dot(m));
            let g = crate::smith_correlated_geometry(
                smith_g1(*alpha, cos_o), smith_g1(*alpha, cos_i),
            );
            let f = schlick(reflectance.eval(lambda), wo.dot(m).max(0.0));
            d * g * f / (4.0 * cos_o * cos_i)
        }
        // These families use fallible wavelength admission in opaque_bsdf_eval.
        Material::SpectralDiffuse { .. }
        | Material::RoughDiffuse { .. }
        | Material::RoughDiffuseThermal { .. }
        | Material::SpectralDiffuseThermal { .. }
        | Material::CoatedDiffuse { .. }
        | Material::Conductor { .. }
        | Material::BrushedConductor { .. } => 0.0,
        Material::Dielectric { .. } => 0.0,
    }
}

/// World<->local mapping for the brushed tangent frame: the BSDF math runs
/// in the frame's local coordinates (tangent, bitangent, shading normal).
fn brushed_local(frame: &crate::surface_detail::ShadingFrame, v: Vec3) -> [f64; 3] {
    [
        frame.tangent.dot(v),
        frame.bitangent.dot(v),
        frame.shading_normal.dot(v),
    ]
}

fn brushed_world(frame: &crate::surface_detail::ShadingFrame, v: [f64; 3]) -> Vec3 {
    Vec3::new(
        v[0] * frame.tangent.x + v[1] * frame.bitangent.x + v[2] * frame.shading_normal.x,
        v[0] * frame.tangent.y + v[1] * frame.bitangent.y + v[2] * frame.shading_normal.y,
        v[0] * frame.tangent.z + v[1] * frame.bitangent.z + v[2] * frame.shading_normal.z,
    )
}

fn opaque_bsdf_eval(
    mat: &Material,
    n: Vec3,
    wo: Vec3,
    wi: Vec3,
    lambda: f64,
    incident_medium: Option<DielectricGlass>,
    brushed: Option<&crate::surface_detail::ShadingFrame>,
) -> Result<f64, TracerError> {
    let rough_diffuse = match mat {
        Material::RoughDiffuse {
            reflectance,
            surface,
        } => Some((reflectance, *surface)),
        Material::RoughDiffuseThermal { surface } => {
            Some((surface.facet_albedo(), surface.reflection()))
        }
        _ => None,
    };
    if let Some((reflectance, surface)) = rough_diffuse {
        let rho = reflectance.at(lambda).map_err(|_| TracerError::InvalidInput)?;
        let (cos_o, cos_i) = (n.dot(wo), n.dot(wi));
        if cos_o <= 0.0 || cos_i <= 0.0 { return Ok(0.0); }
        let projected = (-cos_o).mul_add(cos_i, wo.dot(wi));
        return Ok(surface.eval_admitted(cos_i.min(1.0), cos_o.min(1.0), projected, rho));
    }
    if let Material::CoatedDiffuse { coating, reflectance } = mat {
        coated_diffuse::admit_medium(*coating, incident_medium, lambda)?;
        let rho = reflectance.at(lambda).map_err(|_| TracerError::InvalidInput)?;
        let (cos_o, cos_i) = (n.dot(wo), n.dot(wi));
        return if cos_o <= 0.0 || cos_i <= 0.0 {
            Ok(0.0)
        } else {
            Ok(coating.diffuse_brdf(cos_o.clamp(0.0, 1.0), cos_i.clamp(0.0, 1.0), rho)?)
        };
    }
    if let Material::SpectralDiffuse { reflectance } = mat {
        let reflectance = reflectance
            .at(lambda)
            .map_err(|_| TracerError::InvalidInput)?;
        return Ok(if n.dot(wo) > 0.0 && n.dot(wi) > 0.0 {
            reflectance / PI
        } else {
            0.0
        });
    }
    if let Material::SpectralDiffuseThermal { surface } = mat {
        let reflectance = surface
            .reflectance(lambda)
            .map_err(|_| TracerError::InvalidInput)?;
        return Ok(if n.dot(wo) > 0.0 && n.dot(wi) > 0.0 {
            reflectance / PI
        } else {
            0.0
        });
    }
    if let Material::BrushedConductor { optics, detail } = mat {
        // Anisotropic evaluation in the brushed tangent frame. A pole
        // (no derivable radial tangent) falls back to the isotropic base
        // alpha: brushing has no direction on the spin axis by definition.
        let Some(frame) = brushed else {
            let fallback = Material::Conductor {
                optics: optics.clone(),
                surface: ConductorSurface::try_rough(detail.alpha_pair().0)
                    .map_err(|_| TracerError::InvalidInput)?,
            };
            return opaque_bsdf_eval(&fallback, n, wo, wi, lambda, incident_medium, None);
        };
        let (cos_o, cos_i) = (n.dot(wo), n.dot(wi));
        if cos_o <= 0.0 || cos_i <= 0.0 {
            return Ok(0.0);
        }
        let hsum = Vec3::new(wo.x + wi.x, wo.y + wi.y, wo.z + wi.z);
        let hn = hsum.norm();
        if hn < 1.0e-12 {
            return Ok(0.0);
        }
        let microfacet_normal = hsum.scale(1.0 / hn);
        let (alpha_x, alpha_y) = detail.alpha_pair_for_mark(frame.mark_covered);
        let m_local = brushed_local(frame, microfacet_normal);
        let wo_local = brushed_local(frame, wo);
        let wi_local = brushed_local(frame, wi);
        if wo_local[2] <= 0.0 || wi_local[2] <= 0.0 {
            return Ok(0.0);
        }
        let d = ggx_d_aniso(alpha_x, alpha_y, m_local);
        let g = crate::smith_correlated_geometry(
            smith_g1_aniso(alpha_x, alpha_y, wo_local),
            smith_g1_aniso(alpha_x, alpha_y, wi_local),
        );
        let incident_eta = medium_ior(incident_medium, lambda)?;
        let fresnel = optics.fresnel(
            lambda,
            incident_eta,
            wo.dot(microfacet_normal).clamp(0.0, 1.0),
        )?;
        // All radiance consumers multiply by the GEOMETRIC incoming cosine.
        // The local GGX law is measured in the shading frame, so its effective
        // BSDF includes (ns.wi)/(ng.wi). Cancelling ns.wi from the local GGX
        // denominator leaves ns.wo here, not ng.wo. The latter spuriously
        // amplifies every sample by (ns.wo)/(ng.wo) near the geometric horizon.
        // PBRT 3e, section 16.1.3, "Non-symmetry Due to Shading Normals".
        // This effective radiance BSDF is not symmetric. The bidirectional
        // owner exchanges wo/wi to evaluate its importance adjoint.
        return Ok(d * g * fresnel / (4.0 * wo_local[2] * cos_i));
    }
    let Material::Conductor { optics, surface } = mat else {
        // Keep the frozen Lambertian/GGX arithmetic in `bsdf_eval`; merely
        // adding the conductor family must not perturb legacy image bits.
        return Ok(bsdf_eval(mat, n, wo, wi, lambda));
    };
    if surface.is_delta() {
        // A finite-direction proposal cannot sample the mirror's delta peak.
        return Ok(0.0);
    }
    let (cos_o, cos_i) = (n.dot(wo), n.dot(wi));
    if cos_o <= 0.0 || cos_i <= 0.0 {
        return Ok(0.0);
    }
    let hsum = Vec3::new(wo.x + wi.x, wo.y + wi.y, wo.z + wi.z);
    let hn = hsum.norm();
    if hn < 1.0e-12 {
        return Ok(0.0);
    }
    let microfacet_normal = hsum.scale(1.0 / hn);
    let alpha = surface.roughness_alpha();
    let d = ggx_d(alpha, n.dot(microfacet_normal));
    let g = crate::smith_correlated_geometry(smith_g1(alpha, cos_o), smith_g1(alpha, cos_i));
    let incident_eta = medium_ior(incident_medium, lambda)?;
    let fresnel = optics.fresnel(
        lambda,
        incident_eta,
        wo.dot(microfacet_normal).clamp(0.0, 1.0),
    )?;
    Ok(d * g * fresnel / (4.0 * cos_o * cos_i))
}

fn bsdf_pdf(
    mat: &Material,
    n: Vec3,
    wo: Vec3,
    wi: Vec3,
    brushed: Option<&crate::surface_detail::ShadingFrame>,
) -> f64 {
    let cos_i = n.dot(wi);
    if cos_i <= 0.0 || n.dot(wo) <= 0.0 {
        return 0.0;
    }
    match mat {
        Material::Lambertian { .. }
        | Material::SpectralDiffuse { .. }
        | Material::GrayDiffuseThermal { .. }
        | Material::SpectralDiffuseThermal { .. } => cos_i / PI,
        Material::RoughDiffuse { surface, .. } => rough_diffuse_pdf(*surface, n, wo, wi),
        Material::RoughDiffuseThermal { surface } => rough_diffuse_pdf(surface.reflection(), n, wo, wi),
        Material::CoatedDiffuse { coating, .. } => coated_diffuse::pdf(*coating, n, wo, wi),
        Material::Ggx { alpha, .. } => {
            let hsum = Vec3::new(wo.x + wi.x, wo.y + wi.y, wo.z + wi.z);
            let hn = hsum.norm();
            if hn < 1e-12 {
                return 0.0;
            }
            let m = hsum.scale(1.0 / hn);
            ggx_vndf_reflection_pdf(*alpha, n, wo, m)
        }
        Material::Conductor { surface, .. } => {
            if surface.is_delta() {
                return 0.0;
            }
            let hsum = Vec3::new(wo.x + wi.x, wo.y + wi.y, wo.z + wi.z);
            let hn = hsum.norm();
            if hn < 1e-12 {
                return 0.0;
            }
            let m = hsum.scale(1.0 / hn);
            ggx_vndf_reflection_pdf(surface.roughness_alpha(), n, wo, m)
        }
        Material::BrushedConductor { detail, .. } => {
            let hsum = Vec3::new(wo.x + wi.x, wo.y + wi.y, wo.z + wi.z);
            let hn = hsum.norm();
            if hn < 1e-12 {
                return 0.0;
            }
            let m = hsum.scale(1.0 / hn);
            match brushed {
                Some(frame) => {
                    let wo_local = brushed_local(frame, wo);
                    let wi_local = brushed_local(frame, wi);
                    // The sampler rejects reflections below the shading
                    // horizon as well as the geometric horizon.
                    if wo_local[2] <= 0.0 || wi_local[2] <= 0.0 {
                        return 0.0;
                    }
                    let (alpha_x, alpha_y) = detail.alpha_pair_for_mark(frame.mark_covered);
                    ggx_vndf_reflection_pdf_aniso(
                        alpha_x,
                        alpha_y,
                        wo_local,
                        brushed_local(frame, m),
                    )
                }
                // Pole fallback: isotropic base alpha (see opaque_bsdf_eval).
                None => ggx_vndf_reflection_pdf(detail.alpha_pair().0, n, wo, m),
            }
        }
        Material::Dielectric { .. } => 0.0,
    }
}

// PBRT 4e §9.4: exact specular reflection has a unit discrete proposal and
// Fresnel throughput, with no continuous solid-angle BSDF/PDF.
// https://pbr-book.org/4ed/Reflection_Models/Conductor_BRDF
fn smooth_conductor_direction(normal: Vec3, wo: Vec3) -> Result<Vec3, TracerError> {
    let cosine = normal.dot(wo);
    let direction = vec_add(normal.scale(2.0 * cosine), wo.scale(-1.0));
    if cosine <= 0.0 || !finite_unit_direction(direction) {
        return Err(TracerError::InvalidInput);
    }
    Ok(direction)
}

fn bsdf_sample(
    mat: &Material,
    n: Vec3,
    wo: Vec3,
    u1: f64,
    u2: f64,
    brushed: Option<&crate::surface_detail::ShadingFrame>,
) -> Option<(Vec3, f64)> {
    match mat {
        Material::Lambertian { .. }
        | Material::SpectralDiffuse { .. }
        | Material::GrayDiffuseThermal { .. }
        | Material::SpectralDiffuseThermal { .. } => {
            let (wi, pdf) = cosine_sample(n, u1, u2);
            (pdf > 0.0).then_some((wi, pdf))
        }
        Material::RoughDiffuse { surface, .. } => {
            sample_rough_diffuse_reflection(*surface, n, wo, [u1, u2])
        }
        Material::RoughDiffuseThermal { surface } => {
            sample_rough_diffuse_reflection(surface.reflection(), n, wo, [u1, u2])
        }
        Material::Ggx { alpha, .. } => sample_ggx_vndf_reflection(n, wo, *alpha, u1, u2),
        Material::Conductor { surface, .. } => {
            if surface.is_delta() {
                // Delta conductors use the explicit throughput path rather
                // than this continuous BSDF-value/PDF interface.
                return None;
            }
            sample_ggx_vndf_reflection(n, wo, surface.roughness_alpha(), u1, u2)
        }
        Material::BrushedConductor { detail, .. } => {
            match brushed {
                Some(frame) => {
                    let (alpha_x, alpha_y) = detail.alpha_pair_for_mark(frame.mark_covered);
                    let (wi_local, pdf) = sample_ggx_vndf_reflection_aniso(
                        brushed_local(frame, wo),
                        alpha_x,
                        alpha_y,
                        u1,
                        u2,
                    )?;
                    let wi = brushed_world(frame, wi_local);
                    // The frame's shading normal may be tilted; the sampled
                    // direction must still leave the GEOMETRIC hemisphere.
                    (n.dot(wi) > 0.0 && pdf > 0.0).then_some((wi, pdf))
                }
                // Pole fallback: isotropic base alpha.
                None => sample_ggx_vndf_reflection(n, wo, detail.alpha_pair().0, u1, u2),
            }
        }
        // Mixed mirror/diffuse events use the explicit event-bearing adapter,
        // as smooth dielectric/conductor events do above their continuous path.
        Material::CoatedDiffuse { .. } | Material::Dielectric { .. } => None,
    }
}

pub(crate) fn rough_diffuse_pdf(
    surface: crate::rough_diffuse::RoughDiffuseSurface,
    normal: Vec3,
    wo: Vec3,
    wi: Vec3,
) -> f64 {
    if surface.roughness() == 0.0 {
        let mu_i = normal.dot(wi);
        return if mu_i > 0.0 && normal.dot(wo) > 0.0 { mu_i / PI } else { 0.0 };
    }
    let mu_o = normal.dot(wo).clamp(0.0, 1.0);
    let mu_i = normal.dot(wi).clamp(0.0, 1.0);
    surface.pdf_admitted(mu_o, mu_i, (-mu_o).mul_add(mu_i, wo.dot(wi)))
}

// Shared by scalar camera/light walks and native polarized reflection. The
// EON law stays unchanged; only its view-conditioned importance proposal and
// matching forward/reverse solid-angle densities change.
pub(crate) fn sample_rough_diffuse_reflection(
    surface: crate::rough_diffuse::RoughDiffuseSurface,
    normal: Vec3,
    wo: Vec3,
    samples: [f64; 2],
) -> Option<(Vec3, f64)> {
    let mu_o = normal.dot(wo).clamp(0.0, 1.0);
    if mu_o <= 0.0 || samples.iter().any(|u| !(0.0..1.0).contains(u)) {
        return None;
    }
    if surface.grazing_proposal_probability(mu_o) == 0.0 {
        let (wi, pdf) = cosine_sample(normal, samples[0], samples[1]);
        return (pdf > 0.0).then_some((wi, pdf));
    }
    let bitangent = normalized_cross(normal, wo)?;
    let tangent = cross(bitangent, normal);
    let local = surface.sample_local(mu_o, samples);
    let wi = vec_add(vec_add(tangent.scale(local[0]), bitangent.scale(local[1])),
        normal.scale(local[2]));
    let wi = wi.scale(1.0 / wi.norm());
    let pdf = rough_diffuse_pdf(surface, normal, wo, wi);
    (pdf.is_finite() && pdf > 0.0 && finite_unit_direction(wi)).then_some((wi, pdf))
}

/// Duff et al.'s cancellation-free all-sphere basis, shared by diffuse and
/// reflective GGX sampling. The denominator has magnitude at least one for
/// a unit normal, retaining the actual surface orientation at both poles.
/// https://jcgt.org/published/0006/01/01/
fn basis_all_sphere(normal: Vec3) -> (Vec3, Vec3) {
    let sign = if normal.z < 0.0 { -1.0 } else { 1.0 };
    let a = -1.0 / (sign + normal.z);
    let b = normal.x * normal.y * a;
    (
        Vec3::new(
            1.0 + sign * normal.x * normal.x * a,
            sign * b,
            -sign * normal.x,
        ),
        Vec3::new(b, sign + normal.y * normal.y * a, -normal.y),
    )
}

fn to_world_all_sphere(normal: Vec3, local: [f64; 3]) -> Vec3 {
    let (tangent, bitangent) = basis_all_sphere(normal);
    Vec3::new(
        tangent.x * local[0] + bitangent.x * local[1] + normal.x * local[2],
        tangent.y * local[0] + bitangent.y * local[1] + normal.y * local[2],
        tangent.z * local[0] + bitangent.z * local[1] + normal.z * local[2],
    )
}

/// Eto and Tokuyoshi's conservative spherical-cap bound (equations 5--6).
/// With admitted slopes at most one, `k` lies in [0,1]; the stretched reflected
/// cosine is sampled above `-k * stretched_wo.z`. The smaller anisotropic slope
/// supplies a conservative bound containing EVERY contributing reflection.
/// https://gpuopen.com/download/Bounded_VNDF_Sampling_for_Smith-GGX_Reflections.pdf
fn ggx_reflection_cap_scale(alpha_x: f64, alpha_y: f64, cos_o: f64) -> f64 {
    let alpha = alpha_x.min(alpha_y).min(1.0);
    let a2 = alpha * alpha;
    let c2 = cos_o.clamp(0.0, 1.0) * cos_o.clamp(0.0, 1.0);
    let s = 1.0 + (1.0 - c2).max(0.0).sqrt();
    let s2 = s * s;
    (1.0 - a2) * s2 / (s2 + a2 * c2)
}

/// Fraction of the ORIGINAL visible-normal proposal inside the bounding cap.
/// Bounded PDFs divide by this mass; analytically cancelled polarized weights
/// multiply by it. This is not the acceptance rate: residual below-surface
/// samples still contribute zero and are never resampled.
fn ggx_reflection_cap_mass(alpha_x: f64, alpha_y: f64, cos_o: f64, masking_o: f64) -> f64 {
    let k = ggx_reflection_cap_scale(alpha_x, alpha_y, cos_o);
    1.0 - 0.5 * (1.0 - k) * masking_o
}

/// Directional density induced by the bounded isotropic GGX proposal.
/// Equation 8 followed by the reflection Jacobian cancels `wo·m`, yielding
/// `D(m) / (2 * (k*cos_o + length(stretched_wo)))`. The cap still contains
/// noncontributing directions except at special limits, so its surviving
/// density is intentionally sub-normalized by residual rejection probability.
fn ggx_vndf_reflection_pdf(alpha: f64, n: Vec3, wo: Vec3, m: Vec3) -> f64 {
    let cos_o = n.dot(wo);
    if cos_o <= 0.0 || wo.dot(m) <= 0.0 {
        return 0.0;
    }
    let a2 = alpha * alpha;
    let length = (a2 + (1.0 - a2) * cos_o * cos_o).sqrt();
    let k = ggx_reflection_cap_scale(alpha, alpha, cos_o);
    ggx_d(alpha, n.dot(m)) / (2.0 * (k * cos_o + length))
}

/// Sample the bounded reflection-only visible-normal proposal. Transmitting
/// dielectrics retain their original full VNDF: its other hemisphere matters.
/// The two original random coordinates and the all-sphere surface frame remain
/// native; no extra random draws or rejection loop are introduced.
fn sample_ggx_vndf_reflection(
    n: Vec3,
    wo: Vec3,
    alpha: f64,
    u1: f64,
    u2: f64,
) -> Option<(Vec3, f64)> {
    let cos_o = n.dot(wo);
    let (tangent, bitangent) = basis_all_sphere(n);
    let local_wo = [tangent.dot(wo), bitangent.dot(wo), cos_o];
    let local_m = sample_ggx_bounded_normal(local_wo, alpha, alpha, u1, u2)?;
    let m = to_world_all_sphere(n, local_m);
    let wo_dot_m = wo.dot(m);
    if wo_dot_m <= 0.0 {
        return None;
    }
    let wi = Vec3::new(
        2.0 * wo_dot_m * m.x - wo.x,
        2.0 * wo_dot_m * m.y - wo.y,
        2.0 * wo_dot_m * m.z - wo.z,
    );
    if n.dot(wi) <= 0.0 {
        return None;
    }
    let pdf = ggx_vndf_reflection_pdf(alpha, n, wo, m);
    (pdf > 0.0 && pdf.is_finite()).then_some((wi, pdf))
}

/// Spherical-cap VNDF warp in the authored local frame. The stretched normal
/// need not be normalized before the inverse stretch, avoiding one square root
/// and reciprocal. All surviving directions use the exact bounded density.
fn sample_ggx_bounded_normal(
    wo: [f64; 3],
    alpha_x: f64,
    alpha_y: f64,
    u1: f64,
    u2: f64,
) -> Option<[f64; 3]> {
    if !alpha_x.is_finite() || !alpha_y.is_finite()
        || alpha_x <= 0.0 || alpha_y <= 0.0 || wo[2] <= 0.0
        || !(0.0..1.0).contains(&u1) || !(0.0..1.0).contains(&u2)
    {
        return None;
    }
    let stretched = [alpha_x * wo[0], alpha_y * wo[1], wo[2]];
    let length = (stretched[0] * stretched[0] + stretched[1] * stretched[1]
        + stretched[2] * stretched[2]).sqrt();
    let view = stretched.map(|v| v / length);
    let k = ggx_reflection_cap_scale(alpha_x, alpha_y, wo[2]);
    let cap_cosine = 1.0 - u1 * (1.0 + k * view[2]);
    let radial = ((1.0 - cap_cosine) * (1.0 + cap_cosine)).max(0.0).sqrt();
    let phi = 2.0 * PI * u2;
    let unstretched = [
        alpha_x * (view[0] + radial * det::cos(phi)),
        alpha_y * (view[1] + radial * det::sin(phi)),
        view[2] + cap_cosine,
    ];
    let length = (unstretched[0] * unstretched[0] + unstretched[1] * unstretched[1]
        + unstretched[2] * unstretched[2]).sqrt();
    if !length.is_finite() || length <= 0.0 { return None; }
    Some(unstretched.map(|v| v / length))
}

// ---- anisotropic GGX kernels (bead h7xu5.4.3) -------------------------
//
// Anisotropic distribution and bounded reflection sampling in a supplied
// tangent frame (the brushed-metal frame from `surface_detail::shading_frame`).
// The original Smith BRDF is unchanged; only its importance proposal differs.

/// Anisotropic GGX NDF in the local (tangent, bitangent, normal) frame.
/// `m_local` is the microfacet normal expressed in that frame.
fn ggx_d_aniso(alpha_x: f64, alpha_y: f64, m_local: [f64; 3]) -> f64 {
    if m_local[2] <= 0.0 {
        return 0.0;
    }
    let x = m_local[0] / alpha_x;
    let y = m_local[1] / alpha_y;
    let t = x * x + y * y + m_local[2] * m_local[2];
    1.0 / (PI * alpha_x * alpha_y * t * t)
}

/// Smith Lambda for the anisotropic distribution (view in local frame).
fn smith_lambda_aniso(alpha_x: f64, alpha_y: f64, v_local: [f64; 3]) -> f64 {
    let cos_v = v_local[2];
    if cos_v <= 0.0 {
        return f64::INFINITY;
    }
    let ax = alpha_x * v_local[0];
    let ay = alpha_y * v_local[1];
    let tan_theta_sq = (ax * ax + ay * ay) / (cos_v * cos_v);
    0.5 * ((1.0 + tan_theta_sq).sqrt() - 1.0)
}

/// Smith G1 masking for the anisotropic distribution.
fn smith_g1_aniso(alpha_x: f64, alpha_y: f64, v_local: [f64; 3]) -> f64 {
    1.0 / (1.0 + smith_lambda_aniso(alpha_x, alpha_y, v_local))
}

/// Anisotropic bounded visible-normal reflection PDF in the local frame.
fn ggx_vndf_reflection_pdf_aniso(
    alpha_x: f64,
    alpha_y: f64,
    wo_local: [f64; 3],
    m_local: [f64; 3],
) -> f64 {
    let cos_o = wo_local[2];
    let wo_dot_m = wo_local[0] * m_local[0] + wo_local[1] * m_local[1] + wo_local[2] * m_local[2];
    if cos_o <= 0.0 || wo_dot_m <= 0.0 {
        return 0.0;
    }
    let x = alpha_x * wo_local[0];
    let y = alpha_y * wo_local[1];
    let length = (x * x + y * y + cos_o * cos_o).sqrt();
    let k = ggx_reflection_cap_scale(alpha_x, alpha_y, cos_o);
    ggx_d_aniso(alpha_x, alpha_y, m_local) / (2.0 * (k * cos_o + length))
}

/// Sample the anisotropic bounded GGX visible-normal distribution in the local
/// frame and reflect `wo_local`. Same two uniform dimensions as the
/// isotropic sampler; returns `(wi_local, pdf)`.
fn sample_ggx_vndf_reflection_aniso(
    wo_local: [f64; 3],
    alpha_x: f64,
    alpha_y: f64,
    u1: f64,
    u2: f64,
) -> Option<([f64; 3], f64)> {
    let m_local = sample_ggx_bounded_normal(wo_local, alpha_x, alpha_y, u1, u2)?;
    let wo_dot_m = wo_local[0] * m_local[0] + wo_local[1] * m_local[1] + wo_local[2] * m_local[2];
    if wo_dot_m <= 0.0 {
        return None;
    }
    let wi_local = [
        2.0 * wo_dot_m * m_local[0] - wo_local[0],
        2.0 * wo_dot_m * m_local[1] - wo_local[1],
        2.0 * wo_dot_m * m_local[2] - wo_local[2],
    ];
    if wi_local[2] <= 0.0 {
        return None;
    }
    let pdf = ggx_vndf_reflection_pdf_aniso(alpha_x, alpha_y, wo_local, m_local);
    (pdf > 0.0 && pdf.is_finite()).then_some((wi_local, pdf))
}

// ---- vector helpers (fs-geom's Vec3 has no cross) ---------------------

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )
}

fn unit(v: Vec3) -> Vec3 {
    v.scale(1.0 / v.norm())
}

/// Encode a film as a linear-sRGB float EXR (channels R, G, B) —
/// byte-exact through fs-img's writer.
///
/// # Errors
/// Propagates [`fs_img::ImgError`] on shape defects.
pub fn film_to_exr(film: &Film) -> Result<Vec<u8>, fs_img::ImgError> {
    let [r, g, b] = film.to_linear_srgb();
    let ch = |name: &str, data: Vec<f32>| fs_img::Channel {
        name: name.to_string(),
        ty: fs_img::PixelType::Float,
        data,
    };
    fs_img::write_exr(
        film.width,
        film.height,
        &[ch("R", r), ch("G", g), ch("B", b)],
    )
}

/// Encode a fixed-plan production film as linear-sRGB float EXR.
///
/// Each pixel is divided by its own preselected production count before
/// encoding. Pilot samples remain absent from both the image and divisor.
///
/// # Errors
/// Propagates [`fs_img::ImgError`] on shape defects.
pub fn fixed_sample_film_to_exr(film: &FixedSampleFilm) -> Result<Vec<u8>, fs_img::ImgError> {
    let [r, g, b] = film.to_linear_srgb();
    let ch = |name: &str, data: Vec<f32>| fs_img::Channel {
        name: name.to_string(),
        ty: fs_img::PixelType::Float,
        data,
    };
    fs_img::write_exr(
        film.width,
        film.height,
        &[ch("R", r), ch("G", g), ch("B", b)],
    )
}
