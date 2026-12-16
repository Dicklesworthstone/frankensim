//! Bidirectional path-space transport for the spectral tracer.
//!
//! This module follows Veach's path-space construction: camera and finite-
//! emitter subpaths retain reciprocal area-measure densities, every admissible
//! `(s,t)` vertex-connection strategy is evaluated, and the strategies are
//! combined with power-heuristic multiple importance sampling. Infinite
//! environment illumination remains a disjoint camera-subpath/NEE estimator;
//! no finite launch surface is invented for it.

use super::transport::{TransportMode, refractive_transport_factor};
use super::*;

mod brushed;
#[cfg(test)]
mod anisotropic_tests;

/// Bit-affecting semantics of the opt-in bidirectional path integrator.
/// Version 2 corrected the global sample multiplicity and estimator
/// normalization of light-subpath strategies that splat into the raster.
/// Version 3 uses the squared-density power heuristic for the finite-light
/// strategy pyramid. Version 4 evaluates the same four-wavelength randomized
/// stratification as the camera-path integrator instead of spending an entire
/// path on one hero wavelength. Version 5 deterministically enumerates the
/// reflection and transmission terms at the first smooth camera-side
/// dielectric boundary, while leaving subsequent boundaries sampled. These
/// changes preserve estimator expectation and reduce chromatic and primary
/// Fresnel variance without clamping energy or growing an exponential tree.
/// Version 6 adds the existing exact parallel-slab finite-light proposal for
/// camera paths whose prefix contains no non-delta surface. In that restricted
/// path class the proposal's only admissible competitor is the camera random
/// walk, so both sides use an explicit complementary power-heuristic weight;
/// more general manifold-path MIS remains outside this estimator's claim.
/// Version 7 retains the direct-source technique in environment-only scenes,
/// where there is no finite emitter from which to launch a light subpath.
/// Version 8 retains admitted launch media at camera and light endpoints,
/// including endpoint connection absorption for paths wholly inside glass.
/// Version 9 uses triangle position error for dielectric mesh continuations
/// and connections, preserving material boundaries closer than one micrometre.
/// Version 10 retains emitting surfaces as scattering vertices on either
/// subpath. Their emission is evaluated independently at each camera prefix.
/// Version 11 bounds sampled mesh-emitter ray origins by their original native
/// surface witnesses, preserving nearby reflectors and endpoint media.
/// Version 12 shares native chart departures across both subpaths and their
/// connections, including the source departure replayed by dielectric NEE.
pub const BIDIRECTIONAL_TRACER_SEMANTICS_VERSION: u32 = 12;

/// Admitted finite-light BDPT technique set.
///
/// Omitting light-subpath camera splats does not clamp or alter any retained
/// contribution. It assigns that high-variance technique zero samples and
/// removes it from MIS normalization; camera-connected techniques retain full
/// path-space support for the current material set.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum BidirectionalStrategySet {
    /// Evaluate every finite-light `(s,t)` strategy, including `t=1` raster
    /// splats from independently launched light subpaths.
    #[default]
    Complete,
    /// Evaluate only strategies with at least one sampled camera edge
    /// (`t>=2`). This is useful when sparse spectral splats have much higher
    /// variance than their camera-connected alternatives.
    CameraConnected,
}

impl BidirectionalStrategySet {
    const fn includes_camera_splats(self) -> bool {
        matches!(self, Self::Complete)
    }
}

const CAMERA_WALK_DOMAIN: u32 = 0x4244_4341;
const LIGHT_WALK_DOMAIN: u32 = 0x4244_4c49;
const CONNECTION_DOMAIN: u32 = 0x4244_434e;

/// Counts of evaluated and nonzero path-space strategies.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BidirectionalStrategyStats {
    /// Candidate `(s,t)` strategies across spectral lanes within the depth bound.
    pub evaluated: u64,
    /// Spectral-lane candidates carrying a finite, positive contribution after MIS.
    pub nonzero: u64,
    /// Spectral-lane light-subpath contributions projected into a pixel (`t=1`).
    pub camera_splats: u64,
}

/// A complete fixed-SPP bidirectional render and direct strategy evidence.
#[derive(Debug, Clone, PartialEq)]
pub struct BidirectionalRenderOutput {
    /// Raw spectral CIE XYZ film. Values are summed over `spp_done`.
    pub film: Film,
    /// Strategy counters for diagnosing unsupported or zero-contribution paths.
    pub strategies: BidirectionalStrategyStats,
}

/// Execution evidence for sample-block-parallel bidirectional rendering.
///
/// Ordinary camera-path rendering owns disjoint image tiles. BDPT cannot use
/// that ownership rule because `t=1` light subpaths splat into arbitrary
/// pixels. Instead, each logical task owns a fixed sample-index block over the
/// complete raster and the completed blocks are reduced in ascending sample
/// order. The block shape is semantics, not a worker-count decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BidirectionalExecutionReport {
    /// Raster geometry associated with the film. This is not the executor's
    /// sample-block plan.
    pub image_layout: RenderTileLayout,
    /// Number of fixed logical sample blocks dispatched.
    pub sample_blocks: u64,
    /// Maximum samples in a logical block.
    pub samples_per_block: u32,
    /// Caller-requested worker ceiling.
    pub requested_workers: usize,
    /// Workers actually admitted by the executor.
    pub workers: usize,
    /// Bytes retained by all private sample-block films.
    pub staging_film_bytes: u64,
    /// Conservative concurrent per-source splat scratch admission.
    pub splat_scratch_envelope_bytes: u64,
    /// Shared Sobol direction-state payload charged for the run.
    pub sampler_state_bytes: u64,
    /// Setup and admission wall time.
    pub setup_ns: u64,
    /// Throughput-lane wall time, including drain on failure.
    pub traversal_ns: u64,
    /// Sum of sample-block compute time across workers.
    pub block_compute_ns: u64,
    /// Time spent publishing completed blocks in canonical order.
    pub publication_ns: u64,
    /// Conservative worker-capacity time not accounted for by block compute.
    pub idle_worker_ns: u64,
    /// Executor scheduling, completion, and cancellation diagnostics.
    pub executor: RunReport,
    /// Exact operation-memory admission trace after transient charges release.
    pub memory: LeaseReceipt,
}

/// A complete sample-block-parallel BDPT render and its execution evidence.
#[derive(Debug, Clone, PartialEq)]
pub struct BidirectionalRenderExecutionOutput {
    /// Fully published raw spectral CIE XYZ film.
    pub film: Film,
    /// Direct path-strategy counters.
    pub strategies: BidirectionalStrategyStats,
    /// Deterministic execution and memory evidence.
    pub report: BidirectionalExecutionReport,
}

const BIDIRECTIONAL_SAMPLE_BLOCK: u32 = 8;
const BIDIRECTIONAL_SAMPLE_KERNEL: &str = "fs-render/bidirectional-sample-block-v1";

// Camera-only surface emission has no corresponding light-subpath proposal in
// this integrator yet. Refuse before publishing a partial film, even when no
// sampled camera ray happened to see the unsupported emitter.
fn admit_thermal_sources(scene: &Scene, cx: &Cx<'_>) -> Result<(), TracerError> {
    for primitive in &scene.primitives {
        cx.checkpoint()?;
        if primitive.material.thermal_surface().is_some() {
            return Err(TracerError::ThermalSurfaceUnsupported);
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum VertexKind {
    Camera,
    Light {
        light_index: usize,
        primitive_index: usize,
        emission: (LiftedSpectrum, f64),
    },
    Surface {
        primitive_index: usize,
    },
}

#[derive(Clone, Copy)]
struct Vertex<'scene> {
    kind: VertexKind,
    point: Point3,
    geometric_normal: Option<Vec3>,
    boundary_origin: Option<BoundaryOrigin>,
    /// Body-locked frame at this path's shutter time, facing the sampled
    /// predecessor. Reversing a reflection exchanges directions on that same
    /// side; it must not reconstruct the grooves from world coordinates.
    brushed_frame: Option<crate::surface_detail::ShadingFrame>,
    /// Direction from this vertex to its predecessor.
    wo: Option<Vec3>,
    beta: f64,
    pdf_fwd: f64,
    pdf_rev: f64,
    delta: bool,
    positive_medium: Option<MediumEntry<'scene>>,
    negative_medium: Option<MediumEntry<'scene>>,
}

impl<'scene> Vertex<'scene> {
    fn camera(point: Point3) -> Self {
        Self {
            kind: VertexKind::Camera,
            point,
            geometric_normal: None,
            boundary_origin: None,
            brushed_frame: None,
            wo: None,
            beta: 1.0,
            pdf_fwd: 1.0,
            pdf_rev: 0.0,
            delta: false,
            positive_medium: None,
            negative_medium: None,
        }
    }

    fn light(sample: crate::lighting::RectEmissionSample, wavelength_nm: f64) -> Self {
        let (spectrum, scale) = sample.emission;
        Self {
            kind: VertexKind::Light {
                light_index: sample.light_index,
                primitive_index: sample.primitive_index,
                emission: sample.emission,
            },
            point: sample.point,
            geometric_normal: Some(sample.normal),
            boundary_origin: None,
            brushed_frame: None,
            wo: None,
            beta: spectrum.eval(wavelength_nm) * scale,
            pdf_fwd: sample.pdf_position_area,
            pdf_rev: 0.0,
            delta: false,
            positive_medium: None,
            negative_medium: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn surface(
        scene: &'scene Scene,
        intersection: SceneIntersection,
        ray: Ray,
        frame: SurfaceFrame,
        stack: &MediumStack<'scene>,
        beta: f64,
        pdf_fwd: f64,
        ray_time: Option<&PathTime>,
    ) -> Result<Self, TracerError> {
        let primitive_index = intersection.primitive_index;
        let primitive = &scene.primitives[primitive_index];
        let brushed_frame = brushed_shading_frame(
            scene,
            primitive_index,
            intersection.instance_hit.as_ref(),
            &intersection.hit,
            frame.oriented,
            ray_time,
        )?;
        let (positive_medium, negative_medium) = match &primitive.material {
            Material::Dielectric { glass, .. } => {
                let positive = if frame.entering {
                    stack.last().copied()
                } else {
                    stack
                        .len()
                        .checked_sub(2)
                        .and_then(|index| stack.get(index))
                        .copied()
                };
                (
                    positive,
                    Some(MediumEntry {
                        boundary_primitive: primitive_index,
                        glass,
                    }),
                )
            }
            Material::Lambertian { .. }
            | Material::SpectralDiffuse { .. }
            | Material::RoughDiffuse { .. }
            | Material::CoatedDiffuse { .. }
            | Material::GrayDiffuseThermal { .. }
            | Material::SpectralDiffuseThermal { .. }
            | Material::RoughDiffuseThermal { .. }
            | Material::Ggx { .. }
            | Material::Conductor { .. }
            | Material::BrushedConductor { .. } => {
                let medium = stack.last().copied();
                (medium, medium)
            }
        };
        Ok(Self {
            kind: VertexKind::Surface { primitive_index },
            point: intersection.hit.point,
            geometric_normal: Some(frame.geometric),
            boundary_origin: intersection.boundary_origin,
            brushed_frame,
            wo: Some(ray.dir.scale(-1.0)),
            beta,
            pdf_fwd,
            pdf_rev: 0.0,
            delta: false,
            positive_medium,
            negative_medium,
        })
    }

    fn is_surface(self) -> bool {
        matches!(self.kind, VertexKind::Surface { .. })
    }

    fn spawn_origin(self, direction: Vec3) -> Result<Point3, TracerError> {
        self.geometric_normal.map_or(Ok(self.point), |normal| {
            boundary_ray_origin(self.point, normal, direction, self.boundary_origin)
        })
    }

    fn is_connectible(self, scene: &Scene) -> bool {
        match self.kind {
            VertexKind::Camera | VertexKind::Light { .. } => true,
            VertexKind::Surface { primitive_index } => {
                match scene.primitives[primitive_index].material {
                    Material::Dielectric { surface, .. } => !surface.is_delta(),
                    Material::Conductor { surface, .. } => !surface.is_delta(),
                    Material::Lambertian { .. }
                    | Material::SpectralDiffuse { .. }
                    | Material::RoughDiffuse { .. }
                    | Material::CoatedDiffuse { .. }
                    | Material::GrayDiffuseThermal { .. }
                    | Material::SpectralDiffuseThermal { .. }
                    | Material::RoughDiffuseThermal { .. }
                    | Material::Ggx { .. }
                    | Material::BrushedConductor { .. } => true,
                }
            }
        }
    }

    fn medium_toward(self, direction: Vec3) -> Option<MediumEntry<'scene>> {
        let Some(normal) = self.geometric_normal else {
            return self.positive_medium;
        };
        if normal.dot(direction) >= 0.0 {
            self.positive_medium
        } else {
            self.negative_medium
        }
    }

    fn emitted_radiance(self, scene: &Scene, wavelength_nm: f64) -> f64 {
        let emission = match self.kind {
            VertexKind::Light { emission, .. } => Some(emission),
            VertexKind::Surface { primitive_index } => scene.primitives[primitive_index].emission,
            VertexKind::Camera => None,
        };
        emission.map_or(0.0, |(spectrum, scale)| {
            spectrum.eval(wavelength_nm) * scale
        })
    }
}

struct CameraEscape {
    beta: f64,
    origin: Point3,
    direction: Vec3,
    previous_pdf_solid_angle: f64,
    previous_delta: bool,
}

struct CameraSubpath<'scene> {
    vertices: Vec<Vertex<'scene>>,
    escape: Option<CameraEscape>,
}

struct WalkOutcome {
    escape: Option<CameraEscape>,
    forced_smooth_event_encountered: bool,
    forced_smooth_event_survived: bool,
}

/// One cross-pixel camera splat staged under logical, scheduling-independent
/// identity. A source pixel publishes these records only after every spectral
/// lane for the current sample finishes; source pixels publish in ascending
/// order.
#[derive(Clone, Copy)]
struct SplatRecord {
    target_pixel: u32,
    sample: u32,
    wavelength_lane: u8,
    strategy_s: usize,
    xyz: [f64; 3],
}

fn publish_source_splats(film: &mut Film, splats: &mut Vec<SplatRecord>) {
    // This is the renderer analogue of fs-sparse COO canonical assembly:
    // arrival order is irrelevant because logical sample identity owns the
    // reduction order. The current serial source-pixel loop bounds scratch;
    // a parallel tile implementation can retain the same per-source batches
    // and merge source ranges in ascending order.
    splats.sort_by_key(|record| {
        (
            record.target_pixel,
            record.sample,
            record.wavelength_lane,
            record.strategy_s,
        )
    });
    for splat in splats.drain(..) {
        add_scaled_xyz(&mut film.xyz[splat.target_pixel as usize], splat.xyz);
    }
}

#[derive(Clone, Copy)]
struct SubpathRng<'a> {
    pixel: u32,
    sample: u32,
    dimension: u32,
    domain: u32,
    key: [u32; 2],
    sobol: Option<&'a Sobol>,
}

impl<'a> SubpathRng<'a> {
    fn new(
        settings: &Settings,
        pixel: u32,
        sample: u32,
        domain: u32,
        sobol: Option<&'a Sobol>,
    ) -> Self {
        Self {
            pixel,
            sample,
            dimension: 0,
            domain,
            key: [
                (settings.seed & 0xffff_ffff) as u32,
                (settings.seed >> 32) as u32,
            ],
            sobol,
        }
    }

    fn next4(&mut self) -> [f64; 4] {
        if let Some(sobol) = self.sobol {
            // Each logical path block owns a separate nested Owen tree. This
            // avoids data-dependent dimension consumption while retaining the
            // sample index as the Sobol point index. Camera walk, light walk,
            // and every `(s,t)` connector use disjoint domains.
            let seed_words = philox4x32_10(
                [self.pixel, self.domain, self.dimension, 0x4244_514d],
                self.key,
            );
            let scramble_seed = u64::from(seed_words[0]) | (u64::from(seed_words[1]) << 32);
            let mut values = [0.0; PATH_QMC_DIMENSIONS];
            sobol.point_with_owen_scramble(self.sample, &mut values, scramble_seed);
            self.dimension = self.dimension.wrapping_add(1);
            return [values[0], values[1], values[2], values[3]];
        }
        let words = philox4x32_10(
            [self.pixel, self.sample, self.dimension, self.domain],
            self.key,
        );
        self.dimension = self.dimension.wrapping_add(1);
        words.map(u32_unit)
    }
}

#[derive(Clone, Copy)]
struct ScatterSample {
    direction: Vec3,
    weight: f64,
    pdf_fwd_solid_angle: f64,
    pdf_rev_solid_angle: f64,
    delta: bool,
    event: Option<DielectricEvent>,
}

fn same_medium(left: Option<MediumEntry>, right: Option<MediumEntry>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(left), Some(right)) => {
            left.boundary_primitive == right.boundary_primitive
                && (core::ptr::eq(left.glass, right.glass) || left.glass == right.glass)
        }
        (None, Some(_)) | (Some(_), None) => false,
    }
}

fn vector_between(from: Point3, to: Point3) -> Option<(Vec3, f64)> {
    let displacement = to.delta_from(from);
    let distance_squared = displacement.dot(displacement);
    if !distance_squared.is_finite() || distance_squared <= 0.0 {
        return None;
    }
    let distance = distance_squared.sqrt();
    Some((displacement.scale(1.0 / distance), distance_squared))
}

fn convert_density(source: &Vertex, pdf_solid_angle: f64, next: &Vertex) -> f64 {
    if !pdf_solid_angle.is_finite() || pdf_solid_angle <= 0.0 {
        return 0.0;
    }
    let Some((direction, distance_squared)) = vector_between(source.point, next.point) else {
        return 0.0;
    };
    let cosine = next
        .geometric_normal
        .map_or(1.0, |normal| normal.dot(direction.scale(-1.0)).abs());
    pdf_solid_angle * cosine / distance_squared
}

fn oriented_normal(vertex: &Vertex, outgoing: Vec3) -> Option<Vec3> {
    let normal = vertex.geometric_normal?;
    Some(if normal.dot(outgoing) >= 0.0 {
        normal
    } else {
        normal.scale(-1.0)
    })
}

fn coating_reversed(vertex: &Vertex, outgoing: Vec3) -> Result<bool, TracerError> {
    Ok(vertex.geometric_normal.ok_or(TracerError::MissingNormal)?.dot(outgoing) < 0.0)
}

fn surface_scattering(
    scene: &Scene,
    vertex: &Vertex,
    predecessor_direction: Vec3,
    next_direction: Vec3,
    wavelength_nm: f64,
    mode: TransportMode,
) -> Result<f64, TracerError> {
    let VertexKind::Surface { primitive_index } = vertex.kind else {
        return Ok(0.0);
    };
    let material = &scene.primitives[primitive_index].material;
    let normal =
        oriented_normal(vertex, predecessor_direction).ok_or(TracerError::MissingNormal)?;
    match material {
        Material::Lambertian { .. }
        | Material::SpectralDiffuse { .. }
        | Material::RoughDiffuse { .. }
        | Material::CoatedDiffuse { .. }
        | Material::Ggx { .. }
        | Material::Conductor { .. } => {
            let medium = vertex
                .medium_toward(predecessor_direction)
                .map(|entry| *entry.glass);
            opaque_bsdf_eval(
                material,
                normal,
                predecessor_direction,
                next_direction,
                wavelength_nm,
                medium,
                None,
            )
        }
        Material::BrushedConductor { .. } => brushed::scattering(
            material,
            vertex,
            normal,
            predecessor_direction,
            next_direction,
            wavelength_nm,
            mode,
        ),
        Material::GrayDiffuseThermal { .. }
        | Material::SpectralDiffuseThermal { .. }
        | Material::RoughDiffuseThermal { .. } => Err(TracerError::ThermalSurfaceUnsupported),
        Material::Dielectric { surface, .. } => {
            let surface = dielectric_surface_in_frame(*surface, vertex.brushed_frame.as_ref())?;
            let Some(alpha) = surface.roughness_alpha() else {
                return Ok(0.0);
            };
            let incident = vertex
                .medium_toward(predecessor_direction)
                .map(|entry| *entry.glass);
            let transmitted = vertex
                .medium_toward(predecessor_direction.scale(-1.0))
                .map(|entry| *entry.glass);
            let eta_i = medium_ior(incident, wavelength_nm)?;
            let eta_t = medium_ior(transmitted, wavelength_nm)?;
            let evaluation = surface.interface(wavelength_nm, coating_reversed(vertex, predecessor_direction)?)?.evaluate_rough(
                normal,
                predecessor_direction,
                next_direction,
                eta_i,
                eta_t,
                alpha,
            )?;
            let mut value = evaluation.value;
            if mode == TransportMode::Importance
                && evaluation.event == DielectricEvent::Transmission
            {
                let radiance_factor =
                    refractive_transport_factor(TransportMode::Radiance, eta_i, eta_t)
                        .ok_or(TracerError::InvalidInput)?;
                value /= radiance_factor;
            }
            Ok(value)
        }
    }
}

fn surface_pdf_solid_angle(
    scene: &Scene,
    vertex: &Vertex,
    predecessor_direction: Vec3,
    next_direction: Vec3,
    wavelength_nm: f64,
) -> Result<f64, TracerError> {
    let VertexKind::Surface { primitive_index } = vertex.kind else {
        return Ok(0.0);
    };
    let material = &scene.primitives[primitive_index].material;
    let normal =
        oriented_normal(vertex, predecessor_direction).ok_or(TracerError::MissingNormal)?;
    match material {
        Material::Lambertian { .. }
        | Material::SpectralDiffuse { .. }
        | Material::RoughDiffuse { .. }
        | Material::CoatedDiffuse { .. }
        | Material::Ggx { .. }
        | Material::Conductor { .. } => Ok(bsdf_pdf(
            material,
            normal,
            predecessor_direction,
            next_direction,
            None,
        )),
        Material::BrushedConductor { .. } => Ok(bsdf_pdf(
            material,
            normal,
            predecessor_direction,
            next_direction,
            vertex.brushed_frame.as_ref(),
        )),
        Material::GrayDiffuseThermal { .. }
        | Material::SpectralDiffuseThermal { .. }
        | Material::RoughDiffuseThermal { .. } => Err(TracerError::ThermalSurfaceUnsupported),
        Material::Dielectric { surface, .. } => {
            let surface = dielectric_surface_in_frame(*surface, vertex.brushed_frame.as_ref())?;
            let Some(alpha) = surface.roughness_alpha() else {
                return Ok(0.0);
            };
            let incident = vertex
                .medium_toward(predecessor_direction)
                .map(|entry| *entry.glass);
            let transmitted = vertex
                .medium_toward(predecessor_direction.scale(-1.0))
                .map(|entry| *entry.glass);
            let eta_i = medium_ior(incident, wavelength_nm)?;
            let eta_t = medium_ior(transmitted, wavelength_nm)?;
            Ok(surface.interface(wavelength_nm, coating_reversed(vertex, predecessor_direction)?)?.evaluate_rough(
                normal,
                predecessor_direction,
                next_direction,
                eta_i,
                eta_t,
                alpha,
            )?
            .pdf)
        }
    }
}

fn sample_surface(
    scene: &Scene,
    vertex: &Vertex,
    wavelength_nm: f64,
    mode: TransportMode,
    random: [f64; 4],
) -> Result<Option<ScatterSample>, TracerError> {
    let VertexKind::Surface { primitive_index } = vertex.kind else {
        return Ok(None);
    };
    let wo = vertex.wo.ok_or(TracerError::InvalidInput)?;
    let material = &scene.primitives[primitive_index].material;
    let normal = oriented_normal(vertex, wo).ok_or(TracerError::MissingNormal)?;
    match material {
        Material::BrushedConductor { .. } => {
            brushed::sample(material, vertex, normal, wo, wavelength_nm, mode, random)
        }
        Material::GrayDiffuseThermal { .. }
        | Material::SpectralDiffuseThermal { .. }
        | Material::RoughDiffuseThermal { .. } => Err(TracerError::ThermalSurfaceUnsupported),
        Material::CoatedDiffuse {
            coating,
            reflectance,
        } => {
            let incident = vertex.medium_toward(wo).map(|entry| *entry.glass);
            coated_diffuse::admit_medium(*coating, incident, wavelength_nm)?;
            let rho = reflectance.at(wavelength_nm).map_err(|_| TracerError::InvalidInput)?;
            let Some(sample) = coated_diffuse::sample(
                *coating, normal, wo, random[0], random[1],
            )? else {
                return Ok(None);
            };
            let weight = sample.weight(*coating, rho)?;
            // Both directions remain in one exterior medium. The reciprocal
            // diffuse law and mirror carry the same radiance/importance weight.
            Ok((weight.is_finite() && weight > 0.0).then_some(ScatterSample {
                direction: sample.direction,
                weight,
                pdf_fwd_solid_angle: sample.pdf_fwd,
                pdf_rev_solid_angle: sample.pdf_rev,
                delta: sample.delta,
                event: None,
            }))
        }
        Material::Conductor { optics, surface } if surface.is_delta() => {
            let direction = smooth_conductor_direction(normal, wo)?;
            let incident = vertex.medium_toward(wo).map(|entry| *entry.glass);
            let eta = medium_ior(incident, wavelength_nm)?;
            let weight = optics.fresnel(wavelength_nm, eta, normal.dot(wo).clamp(0.0, 1.0))?;
            Ok((weight > 0.0).then_some(ScatterSample {
                direction,
                weight,
                pdf_fwd_solid_angle: 0.0,
                pdf_rev_solid_angle: 0.0,
                delta: true,
                event: None,
            }))
        }
        Material::Lambertian { .. }
        | Material::SpectralDiffuse { .. }
        | Material::RoughDiffuse { .. }
        | Material::Ggx { .. }
        | Material::Conductor { .. } => {
            let Some((wi, pdf_fwd)) = bsdf_sample(material, normal, wo, random[0], random[1], None)
            else {
                return Ok(None);
            };
            let cosine = normal.dot(wi).max(0.0);
            let incident_medium = vertex.medium_toward(wo).map(|entry| *entry.glass);
            let value = opaque_bsdf_eval(
                material,
                normal,
                wo,
                wi,
                wavelength_nm,
                incident_medium,
                None,
            )?;
            let pdf_rev = bsdf_pdf(material, normal, wi, wo, None);
            let weight = value * cosine / pdf_fwd;
            Ok(
                (weight.is_finite() && weight > 0.0).then_some(ScatterSample {
                    direction: wi,
                    weight,
                    pdf_fwd_solid_angle: pdf_fwd,
                    pdf_rev_solid_angle: pdf_rev,
                    delta: false,
                    event: None,
                }),
            )
        }
        Material::Dielectric { surface, .. } => {
            let surface = dielectric_surface_in_frame(*surface, vertex.brushed_frame.as_ref())?;
            let incident = vertex.medium_toward(wo).map(|entry| *entry.glass);
            let transmitted = vertex
                .medium_toward(wo.scale(-1.0))
                .map(|entry| *entry.glass);
            let eta_i = medium_ior(incident, wavelength_nm)?;
            let eta_t = medium_ior(transmitted, wavelength_nm)?;
            if let Some(alpha) = surface.roughness_alpha() {
                let Some(sample) = surface.interface(wavelength_nm, coating_reversed(vertex, wo)?)?.sample_rough(
                    normal, wo, eta_i, eta_t, alpha, random[0], random[1], random[2],
                )?
                else {
                    return Ok(None);
                };
                let mut weight = sample.radiance_weight;
                if mode == TransportMode::Importance
                    && sample.event == DielectricEvent::Transmission
                {
                    let radiance_factor =
                        refractive_transport_factor(TransportMode::Radiance, eta_i, eta_t)
                            .ok_or(TracerError::InvalidInput)?;
                    weight /= radiance_factor;
                }
                let pdf_rev = if sample.delta {
                    0.0
                } else {
                    surface_pdf_solid_angle(scene, vertex, sample.direction, wo, wavelength_nm)?
                };
                Ok(Some(ScatterSample {
                    direction: sample.direction,
                    weight,
                    pdf_fwd_solid_angle: if sample.delta { 0.0 } else { sample.pdf },
                    pdf_rev_solid_angle: pdf_rev,
                    delta: sample.delta,
                    event: Some(sample.event),
                }))
            } else {
                let sample = surface.interface(wavelength_nm, coating_reversed(vertex, wo)?)?
                    .sample_smooth(normal, wo, eta_i, eta_t, random[2])?;
                let weight = match mode {
                    TransportMode::Radiance => sample.radiance_weight,
                    TransportMode::Importance => if sample.event == DielectricEvent::Transmission {
                        sample.radiance_weight / refractive_transport_factor(
                            TransportMode::Radiance, eta_i, eta_t).ok_or(TracerError::InvalidInput)?
                    } else { sample.radiance_weight },
                };
                Ok(Some(ScatterSample {
                    direction: sample.direction,
                    weight,
                    pdf_fwd_solid_angle: 0.0,
                    pdf_rev_solid_angle: 0.0,
                    delta: true,
                    event: Some(sample.event),
                }))
            }
        }
    }
}

fn split_smooth_dielectric_surface(
    scene: &Scene,
    vertex: &Vertex,
    wavelength_nm: f64,
    mode: TransportMode,
    event: DielectricEvent,
) -> Result<Option<ScatterSample>, TracerError> {
    let VertexKind::Surface { primitive_index } = vertex.kind else {
        return Ok(None);
    };
    let Material::Dielectric { surface, .. } = scene.primitives[primitive_index].material else {
        return Ok(None);
    };
    if !surface.is_delta() {
        return Ok(None);
    }
    let wo = vertex.wo.ok_or(TracerError::InvalidInput)?;
    let normal = oriented_normal(vertex, wo).ok_or(TracerError::MissingNormal)?;
    let incident = vertex.medium_toward(wo).map(|entry| *entry.glass);
    let transmitted = vertex
        .medium_toward(wo.scale(-1.0))
        .map(|entry| *entry.glass);
    let eta_i = medium_ior(incident, wavelength_nm)?;
    let eta_t = medium_ior(transmitted, wavelength_nm)?;
    let incident_cosine = admitted_unit_dot(normal, wo).clamp(0.0, 1.0);
    let fresnel = surface.interface(wavelength_nm, coating_reversed(vertex, wo)?)?
        .fresnel(incident_cosine, eta_i, eta_t)?;
    let (direction, weight) = match event {
        DielectricEvent::Reflection => {
            let weight = fresnel.reflectance;
            if weight == 0.0 {
                return Ok(None);
            }
            let direction = vec_add(normal.scale(2.0 * incident_cosine), wo.scale(-1.0));
            (direction, weight)
        }
        DielectricEvent::Transmission => {
            if fresnel.total_internal_reflection || fresnel.transmittance == 0.0 {
                return Ok(None);
            }
            let (direction, probability) =
                deterministic_transmission_direction(normal, wo.scale(-1.0), eta_i, eta_t,
                    incident_cosine, fresnel)?;
            let transport = match mode {
                TransportMode::Radiance => {
                    refractive_transport_factor(TransportMode::Radiance, eta_i, eta_t)
                        .ok_or(TracerError::InvalidInput)?
                }
                TransportMode::Importance => 1.0,
            };
            (direction, probability * transport)
        }
    };
    if !finite_unit_direction(direction) || !weight.is_finite() || weight <= 0.0 {
        return Err(TracerError::InvalidInput);
    }
    Ok(Some(ScatterSample {
        direction,
        weight,
        pdf_fwd_solid_angle: 0.0,
        pdf_rev_solid_angle: 0.0,
        delta: true,
        event: Some(event),
    }))
}

fn update_stack_after_sample<'scene>(
    scene: &'scene Scene,
    vertex: &Vertex,
    stack: &mut MediumStack<'scene>,
    sample: ScatterSample,
) -> Result<(), TracerError> {
    if sample.event != Some(DielectricEvent::Transmission) {
        return Ok(());
    }
    let VertexKind::Surface { primitive_index } = vertex.kind else {
        return Ok(());
    };
    let Material::Dielectric { glass, .. } = &scene.primitives[primitive_index].material else {
        return Ok(());
    };
    let geometric = vertex.geometric_normal.ok_or(TracerError::MissingNormal)?;
    let wo = vertex.wo.ok_or(TracerError::InvalidInput)?;
    let entering = geometric.dot(wo) > 0.0;
    let boundary = boundary_media(primitive_index, glass, entering, stack)?;
    apply_medium_transition(stack, boundary.transition)
}

#[allow(clippy::too_many_arguments)]
fn random_walk<'scene>(
    scene: &'scene Scene,
    chart_departure: Option<&chart_departure::Prepared<'_>>,
    broad_phase: Option<&broad_phase::SceneBroadPhase>,
    cx: &Cx<'_>,
    ray_time: Option<&PathTime>,
    wavelength_nm: f64,
    mode: TransportMode,
    mut ray: Ray,
    mut beta: f64,
    mut pdf_fwd_solid_angle: f64,
    max_vertices: usize,
    vertices: &mut Vec<Vertex<'scene>>,
    rng: &mut SubpathRng<'_>,
    forced_first_smooth_event: Option<DielectricEvent>,
    mut stack: MediumStack<'scene>,
    mut segment_origin: Point3,
) -> Result<WalkOutcome, TracerError> {
    let mut forced_smooth_event_encountered = false;
    while vertices.len() < max_vertices {
        cx.checkpoint()?;
        let Some(intersection) =
            intersect_with_broad_phase(scene, broad_phase, cx, &ray, ray_time, None)?
        else {
            if stack.last().is_some() {
                return Err(TracerError::InvalidInput);
            }
            return Ok(WalkOutcome {
                escape: (mode == TransportMode::Radiance).then_some(CameraEscape {
                    beta,
                    origin: segment_origin,
                    direction: ray.dir,
                    previous_pdf_solid_angle: pdf_fwd_solid_angle,
                    // A primary camera ray has no competing light-sampling
                    // strategy at a surface. Treat the sensor endpoint like a
                    // delta predecessor for the environment MIS decision.
                    previous_delta: vertices.len() == 1
                        || vertices.last().is_some_and(|vertex| vertex.delta),
                }),
                forced_smooth_event_encountered,
                forced_smooth_event_survived: true,
            });
        };

        if let Some(active) = stack.last() {
            let distance_m = intersection.hit.point.delta_from(segment_origin).norm();
            beta *= active
                .glass
                .absorption()
                .transmittance(wavelength_nm, distance_m)?;
        }
        if !beta.is_finite() || beta <= 0.0 {
            break;
        }
        let intersection = chart_departure::prepare(intersection, chart_departure, cx, ray_time)?;
        let frame = surface_frame(&intersection.hit, &ray)?;
        let placeholder = Vertex {
            kind: VertexKind::Surface {
                primitive_index: intersection.primitive_index,
            },
            point: intersection.hit.point,
            geometric_normal: Some(frame.geometric),
            boundary_origin: intersection.boundary_origin,
            brushed_frame: None,
            wo: Some(ray.dir.scale(-1.0)),
            beta,
            pdf_fwd: 0.0,
            pdf_rev: 0.0,
            delta: false,
            positive_medium: None,
            negative_medium: None,
        };
        let pdf_area = convert_density(
            vertices.last().ok_or(TracerError::InvalidInput)?,
            pdf_fwd_solid_angle,
            &placeholder,
        );
        let vertex = Vertex::surface(
            scene, intersection, ray, frame, &stack, beta, pdf_area, ray_time,
        )?;
        vertices.push(vertex);

        // An emissive hit remains a Surface vertex: its BSDF and reciprocal
        // densities govern continuation on either subpath. evaluate_strategies
        // separately accounts for its emission as an s=0 camera endpoint;
        // only a sampled source origin has VertexKind::Light.
        if vertices.len() >= max_vertices {
            break;
        }

        let random = rng.next4();
        let current = vertices.last().ok_or(TracerError::InvalidInput)?;
        let force_here = !forced_smooth_event_encountered
            && forced_first_smooth_event.is_some()
            && matches!(
                current.kind,
                VertexKind::Surface { primitive_index }
                    if matches!(
                        scene.primitives[primitive_index].material,
                        Material::Dielectric { surface, .. } if surface.is_delta()
                    )
            );
        let sampled = if force_here {
            forced_smooth_event_encountered = true;
            split_smooth_dielectric_surface(
                scene,
                current,
                wavelength_nm,
                mode,
                forced_first_smooth_event.expect("forced event exists when admitted"),
            )?
        } else {
            sample_surface(scene, current, wavelength_nm, mode, random)?
        };
        let Some(sample) = sampled else {
            return Ok(WalkOutcome {
                escape: None,
                forced_smooth_event_encountered,
                forced_smooth_event_survived: !force_here,
            });
        };
        let current_index = vertices.len() - 1;
        vertices[current_index].delta = sample.delta;
        if current_index > 0 {
            let reverse_area = convert_density(
                &vertices[current_index],
                sample.pdf_rev_solid_angle,
                &vertices[current_index - 1],
            );
            vertices[current_index - 1].pdf_rev = reverse_area;
        }
        update_stack_after_sample(scene, &vertices[current_index], &mut stack, sample)?;
        beta *= sample.weight;
        pdf_fwd_solid_angle = sample.pdf_fwd_solid_angle;
        segment_origin = vertices[current_index].point;
        ray = Ray {
            origin: vertices[current_index].spawn_origin(sample.direction)?,
            dir: sample.direction,
        };
    }
    Ok(WalkOutcome {
        escape: None,
        forced_smooth_event_encountered,
        forced_smooth_event_survived: true,
    })
}

#[allow(clippy::too_many_arguments)]
fn generate_camera_subpaths<'scene>(
    scene: &'scene Scene,
    chart_departure: Option<&chart_departure::Prepared<'_>>,
    broad_phase: Option<&broad_phase::SceneBroadPhase>,
    cx: &Cx<'_>,
    settings: &Settings,
    physical_camera: &PhysicalCamera,
    ray: Ray,
    ray_time: Option<&PathTime>,
    wavelength_nm: f64,
    pixel: u32,
    sample: u32,
    path_sobol: Option<&Sobol>,
    initial_stack: MediumStack<'scene>,
) -> Result<Vec<CameraSubpath<'scene>>, TracerError> {
    let raster = physical_camera
        .pinhole_raster_sample(ray.origin.offset(ray.dir), settings.width, settings.height)?
        .ok_or(TracerError::InvalidInput)?;
    if raster.pixel != pixel {
        return Err(TracerError::InvalidInput);
    }
    let walk = |event| {
        let mut vertices = Vec::with_capacity(settings.max_depth as usize + 2);
        vertices.push(Vertex {
            positive_medium: initial_stack.last().copied(),
            negative_medium: initial_stack.last().copied(),
            ..Vertex::camera(ray.origin)
        });
        let mut rng = SubpathRng::new(settings, pixel, sample, CAMERA_WALK_DOMAIN, path_sobol);
        let outcome = random_walk(
            scene,
            chart_departure,
            broad_phase,
            cx,
            ray_time,
            wavelength_nm,
            TransportMode::Radiance,
            ray,
            1.0,
            raster.pdf_solid_angle,
            settings.max_depth as usize + 2,
            &mut vertices,
            &mut rng,
            Some(event),
            initial_stack,
            ray.origin,
        )?;
        Ok::<_, TracerError>((vertices, outcome))
    };
    let (reflection_vertices, reflection) = walk(DielectricEvent::Reflection)?;
    if !reflection.forced_smooth_event_encountered {
        return Ok(vec![CameraSubpath {
            vertices: reflection_vertices,
            escape: reflection.escape,
        }]);
    }
    let mut paths = Vec::with_capacity(2);
    if reflection.forced_smooth_event_survived {
        paths.push(CameraSubpath {
            vertices: reflection_vertices,
            escape: reflection.escape,
        });
    }
    let (transmission_vertices, transmission) = walk(DielectricEvent::Transmission)?;
    if !transmission.forced_smooth_event_encountered {
        return Err(TracerError::InvalidInput);
    }
    if transmission.forced_smooth_event_survived {
        paths.push(CameraSubpath {
            vertices: transmission_vertices,
            escape: transmission.escape,
        });
    }
    if paths.is_empty() {
        return Err(TracerError::InvalidInput);
    }
    Ok(paths)
}

/// Preserve the sampled physical point and its PDFs while bounding departure
/// from the original emitter mesh. Rectangle admission fixes this native query
/// at four vertices and two triangles, for both direct and rigid emitters.
fn sampled_emitter_origin(
    scene: &Scene,
    cx: &Cx<'_>,
    primitive_index: usize,
    point: Point3,
    normal: Vec3,
) -> Result<MeshBoundaryOrigin, TracerError> {
    use crate::charts::proximity::{ProximityBudget, ProximityError};
    use fs_ivl::Interval;

    let primitive = scene
        .primitives
        .get(primitive_index)
        .ok_or(TracerError::InvalidInput)?;
    let mut budget = ProximityBudget::new(128);
    let map_error = |error| match error {
        ProximityError::Cancelled => TracerError::Cancelled,
        _ => TracerError::InvalidInput,
    };
    let (mesh, transform, local, world) = match &primitive.shape {
        Shape::Mesh(mesh) => {
            let witness = mesh
                .nearest_surface_with_cx(cx, point, &mut budget)
                .map_err(map_error)?
                .witness
                .ok_or(TracerError::InvalidInput)?;
            (mesh, RigidTransform::identity(), witness, witness)
        }
        Shape::Instance(instance) => {
            let SharedGeometry::Mesh(mesh) = instance.geometry() else {
                return Err(TracerError::InvalidInput);
            };
            let query = instance
                .nearest_surface_with_cx(cx, point, &mut budget)
                .map_err(map_error)?;
            (
                mesh.as_ref(),
                instance.transform(),
                query.local_witness.ok_or(TracerError::InvalidInput)?,
                query.proximity.witness.ok_or(TracerError::InvalidInput)?,
            )
        }
        Shape::Chart(_) | Shape::AnimatedInstance(_) => return Err(TracerError::InvalidInput),
    };
    let geometric = world.normal.ok_or(TracerError::MissingNormal)?;
    let (reconstructed, _) = MeshBoundaryOrigin::from_triangle(
        mesh,
        local.triangle_index.ok_or(TracerError::InvalidInput)?,
        local.barycentric.ok_or(TracerError::InvalidInput)?,
        transform,
        geometric,
    )
    .ok_or(TracerError::InvalidInput)?;
    // The sampled rectangle and native mesh may differ within admission's
    // roundoff allowance. Include that separation instead of moving the
    // physical endpoint, changing its density, or treating it as exact contact.
    let alignment = normal.dot(geometric).abs() - 64.0 * f64::EPSILON;
    if !alignment.is_finite() || alignment <= 0.5 {
        return Err(TracerError::InvalidInput);
    }
    // Project componentwise before summing: a large tangential translation
    // must not turn into artificial normal thickness. The interval subtraction
    // includes cancellation in the sampled/reconstructed point difference.
    let displacement = [
        (point.x, reconstructed.point.x, geometric.x),
        (point.y, reconstructed.point.y, geometric.y),
        (point.z, reconstructed.point.z, geometric.z),
    ]
    .into_iter()
    .fold(Interval::point(0.0), |sum, (sampled, native, axis)| {
        sum + (Interval::point(sampled) - Interval::point(native)).abs()
            * Interval::point(axis.abs())
    });
    let normal_error = ((Interval::point(reconstructed.normal_error) + displacement)
        / Interval::point(alignment))
    .hi();
    if !normal_error.is_finite() || normal_error < 0.0 {
        return Err(TracerError::InvalidInput);
    }
    Ok(MeshBoundaryOrigin {
        point,
        normal_error,
    })
}

fn generate_light_subpath<'scene>(
    scene: &'scene Scene,
    lighting: &SceneLighting<'_>,
    cx: &Cx<'_>,
    settings: &Settings,
    ray_time: Option<&PathTime>,
    wavelength_nm: f64,
    pixel: u32,
    sample: u32,
    path_sobol: Option<&Sobol>,
) -> Result<Vec<Vertex<'scene>>, TracerError> {
    let mut rng = SubpathRng::new(settings, pixel, sample, LIGHT_WALK_DOMAIN, path_sobol);
    let random = rng.next4();
    let Some(emission) =
        lighting.sample_rectangle_emission(random[0], random[1], random[2], random[3])
    else {
        return Ok(Vec::new());
    };
    let mut vertices = Vec::with_capacity(settings.max_depth as usize + 1);
    vertices.push(Vertex::light(emission, wavelength_nm));
    vertices[0].boundary_origin = Some(BoundaryOrigin::Mesh(sampled_emitter_origin(
        scene, cx, emission.primitive_index, emission.point, emission.normal,
    )?));
    let (spectrum, scale) = emission.emission;
    let emitted = spectrum.eval(wavelength_nm) * scale;
    let cosine = emission.normal.dot(emission.direction).abs();
    let beta = emitted * cosine / (emission.pdf_position_area * emission.pdf_direction_solid_angle);
    let ray = Ray {
        origin: vertices[0].spawn_origin(emission.direction)?,
        dir: emission.direction,
    };
    let initial_stack = lighting
        .initial_media
        .stack(scene, cx, ray.origin, ray_time)?;
    vertices[0].positive_medium = initial_stack.last().copied();
    vertices[0].negative_medium = initial_stack.last().copied();
    let _ = random_walk(
        scene,
        lighting.chart_departure.as_ref(),
        lighting.broad_phase.as_ref(),
        cx,
        ray_time,
        wavelength_nm,
        TransportMode::Importance,
        ray,
        beta,
        emission.pdf_direction_solid_angle,
        settings.max_depth as usize + 1,
        &mut vertices,
        &mut rng,
        None,
        initial_stack,
        emission.point,
    )?;
    Ok(vertices)
}

fn path_time_for_sample(
    scene: &Scene,
    cx: &Cx<'_>,
    settings: &Settings,
    shutter: ShutterInterval,
    pixel: u32,
    sample: u32,
) -> Result<PathTime, TracerError> {
    let normalized = shutter.sample_for_stream(settings.seed, u64::from(pixel), u64::from(sample));
    let absolute_time_s = shutter.time_at(normalized);
    let mut cached_animated = std::array::from_fn(|_| None);
    let mut cached_count = 0;
    for (primitive_index, primitive) in scene.primitives.iter().enumerate() {
        if let Shape::AnimatedInstance(instance) = &primitive.shape {
            let Some(slot) = cached_animated.get_mut(cached_count) else {
                break;
            };
            *slot = Some(CachedAnimatedInstance {
                primitive_index,
                instance: instance.instance_at(cx, absolute_time_s)?,
            });
            cached_count += 1;
        }
    }
    Ok(PathTime {
        interval: shutter,
        normalized,
        cached_animated,
    })
}

fn vertex_pdf(
    scene: &Scene,
    lighting: &AdmittedLighting<'_>,
    camera: &PhysicalCamera,
    current: &Vertex,
    previous: Option<&Vertex>,
    next: &Vertex,
    wavelength_nm: f64,
    width: u32,
    height: u32,
) -> Result<f64, TracerError> {
    let Some((direction, _)) = vector_between(current.point, next.point) else {
        return Ok(0.0);
    };
    let pdf_solid_angle = match current.kind {
        VertexKind::Camera => camera
            .pinhole_raster_sample(next.point, width, height)?
            .map_or(0.0, |sample| sample.pdf_solid_angle),
        VertexKind::Light { light_index, .. } => lighting
            .rectangle_emission_pdfs(light_index, direction)
            .map_or(0.0, |(_, direction_pdf)| direction_pdf),
        VertexKind::Surface { .. } => {
            let Some(previous) = previous else {
                return Ok(0.0);
            };
            let Some((predecessor_direction, _)) = vector_between(current.point, previous.point)
            else {
                return Ok(0.0);
            };
            surface_pdf_solid_angle(
                scene,
                current,
                predecessor_direction,
                direction,
                wavelength_nm,
            )?
        }
    };
    Ok(convert_density(current, pdf_solid_angle, next))
}

fn light_identity(lighting: &AdmittedLighting<'_>, vertex: &Vertex) -> Option<usize> {
    match vertex.kind {
        VertexKind::Light { light_index, .. } => Some(light_index),
        VertexKind::Surface { primitive_index } => {
            lighting.rect_index_for_primitive(primitive_index)
        }
        VertexKind::Camera => None,
    }
}

fn pdf_light_origin(lighting: &AdmittedLighting<'_>, light: &Vertex, next: &Vertex) -> f64 {
    let Some(light_index) = light_identity(lighting, light) else {
        return 0.0;
    };
    let Some((direction, _)) = vector_between(light.point, next.point) else {
        return 0.0;
    };
    lighting
        .rectangle_emission_pdfs(light_index, direction)
        .map_or(0.0, |(position_pdf, _)| position_pdf)
}

fn pdf_light_direction(lighting: &AdmittedLighting<'_>, light: &Vertex, next: &Vertex) -> f64 {
    let Some(light_index) = light_identity(lighting, light) else {
        return 0.0;
    };
    let Some((direction, _)) = vector_between(light.point, next.point) else {
        return 0.0;
    };
    let Some((_, direction_pdf)) = lighting.rectangle_emission_pdfs(light_index, direction) else {
        return 0.0;
    };
    convert_density(light, direction_pdf, next)
}

fn endpoint_primitive(vertex: &Vertex) -> Option<usize> {
    match vertex.kind {
        VertexKind::Light {
            primitive_index, ..
        }
        | VertexKind::Surface { primitive_index } => Some(primitive_index),
        VertexKind::Camera => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn segment_transmittance(
    scene: &Scene,
    broad_phase: Option<&broad_phase::SceneBroadPhase>,
    cx: &Cx<'_>,
    ray_time: Option<&PathTime>,
    from: &Vertex,
    to: &Vertex,
    wavelength_nm: f64,
) -> Result<f64, TracerError> {
    let Some((direction, distance_squared)) = vector_between(from.point, to.point) else {
        return Ok(0.0);
    };
    let reverse = direction.scale(-1.0);
    let from_medium = from.medium_toward(direction);
    let to_medium = to.medium_toward(reverse);
    if !same_medium(from_medium, to_medium) {
        return Ok(0.0);
    }
    let origin = from.spawn_origin(direction)?;
    let ray = Ray {
        origin,
        dir: direction,
    };
    let target_primitive = endpoint_primitive(to);
    let visible = if target_primitive.is_none() {
        // A camera is a finite endpoint. Its enclosing glass, or any other
        // geometry beyond it, cannot occlude this segment. Project from the
        // offset geometric origin while retaining the full physical length
        // below for Beer--Lambert attenuation.
        let camera_distance = to.point.delta_from(origin).dot(direction);
        camera_distance.is_finite()
            && camera_distance > 0.0
            && intersect_with_broad_phase(
                scene,
                broad_phase,
                cx,
                &ray,
                ray_time,
                Some(camera_distance),
            )?
            .is_none()
    } else {
        match intersect_with_broad_phase(scene, broad_phase, cx, &ray, ray_time, None)? {
            None => false,
            Some(hit) => {
                let distance = distance_squared.sqrt();
                target_primitive == Some(hit.primitive_index)
                    && hit.hit.point.delta_from(to.point).norm()
                        <= 8.0 * RAY_EPS + 2.0e-8 * distance
            }
        }
    };
    if !visible {
        return Ok(0.0);
    }
    let distance = distance_squared.sqrt();
    medium_transmittance(
        from_medium.map(|entry| *entry.glass),
        wavelength_nm,
        distance,
    )
}

fn environment_visible(
    scene: &Scene,
    broad_phase: Option<&broad_phase::SceneBroadPhase>,
    cx: &Cx<'_>,
    ray_time: Option<&PathTime>,
    from: &Vertex,
    direction: Vec3,
) -> Result<bool, TracerError> {
    if from.medium_toward(direction).is_some() {
        return Ok(false);
    }
    let origin = from.spawn_origin(direction)?;
    Ok(intersect_with_broad_phase(
        scene,
        broad_phase,
        cx,
        &Ray {
            origin,
            dir: direction,
        },
        ray_time,
        None,
    )?
    .is_none())
}

#[allow(clippy::too_many_arguments)]
fn geometry_term(
    scene: &Scene,
    broad_phase: Option<&broad_phase::SceneBroadPhase>,
    cx: &Cx<'_>,
    ray_time: Option<&PathTime>,
    left: &Vertex,
    right: &Vertex,
    wavelength_nm: f64,
) -> Result<f64, TracerError> {
    let Some((direction, distance_squared)) = vector_between(left.point, right.point) else {
        return Ok(0.0);
    };
    let left_cosine = left
        .geometric_normal
        .map_or(1.0, |normal| normal.dot(direction).abs());
    let right_cosine = right
        .geometric_normal
        .map_or(1.0, |normal| normal.dot(direction.scale(-1.0)).abs());
    if left_cosine <= 0.0 || right_cosine <= 0.0 {
        return Ok(0.0);
    }
    Ok(left_cosine * right_cosine / distance_squared
        * segment_transmittance(
            scene,
            broad_phase,
            cx,
            ray_time,
            left,
            right,
            wavelength_nm,
        )?)
}

#[allow(clippy::too_many_arguments)]
fn finite_mis_weight(
    scene: &Scene,
    lighting: &AdmittedLighting<'_>,
    camera: &PhysicalCamera,
    light_vertices: &[Vertex],
    camera_vertices: &[Vertex],
    sampled: Option<Vertex>,
    s: usize,
    t: usize,
    wavelength_nm: f64,
    width: u32,
    height: u32,
    strategy_set: BidirectionalStrategySet,
) -> Result<f64, TracerError> {
    if s + t == 2 {
        return Ok(1.0);
    }
    let mut light = light_vertices.to_vec();
    let mut camera_path = camera_vertices.to_vec();
    if s == 1 {
        light[0] = sampled.ok_or(TracerError::InvalidInput)?;
    } else if t == 1 {
        camera_path[0] = sampled.ok_or(TracerError::InvalidInput)?;
    }

    let qs_index = s.checked_sub(1);
    let pt_index = t.checked_sub(1);
    let qs_minus_index = s.checked_sub(2);
    let pt_minus_index = t.checked_sub(2);
    if let Some(index) = pt_index {
        camera_path[index].delta = false;
    }
    if let Some(index) = qs_index {
        light[index].delta = false;
    }

    if let Some(pt) = pt_index {
        camera_path[pt].pdf_rev = if let Some(qs) = qs_index {
            vertex_pdf(
                scene,
                lighting,
                camera,
                &light[qs],
                qs_minus_index.map(|index| &light[index]),
                &camera_path[pt],
                wavelength_nm,
                width,
                height,
            )?
        } else {
            let Some(pt_minus) = pt_minus_index else {
                return Ok(1.0);
            };
            pdf_light_origin(lighting, &camera_path[pt], &camera_path[pt_minus])
        };
    }
    if let Some(pt_minus) = pt_minus_index {
        camera_path[pt_minus].pdf_rev = if let Some(qs) = qs_index {
            vertex_pdf(
                scene,
                lighting,
                camera,
                &camera_path[pt_index.unwrap()],
                Some(&light[qs]),
                &camera_path[pt_minus],
                wavelength_nm,
                width,
                height,
            )?
        } else {
            pdf_light_direction(
                lighting,
                &camera_path[pt_index.unwrap()],
                &camera_path[pt_minus],
            )
        };
    }
    if let Some(qs) = qs_index {
        let pt = pt_index.ok_or(TracerError::InvalidInput)?;
        light[qs].pdf_rev = vertex_pdf(
            scene,
            lighting,
            camera,
            &camera_path[pt],
            pt_minus_index.map(|index| &camera_path[index]),
            &light[qs],
            wavelength_nm,
            width,
            height,
        )?;
    }
    if let Some(qs_minus) = qs_minus_index {
        light[qs_minus].pdf_rev = vertex_pdf(
            scene,
            lighting,
            camera,
            &light[qs_index.unwrap()],
            pt_index.map(|index| &camera_path[index]),
            &light[qs_minus],
            wavelength_nm,
            width,
            height,
        )?;
    }

    let remap_zero = |pdf: f64| if pdf == 0.0 { 1.0 } else { pdf };
    // A t=1 strategy is sampled once for every source pixel and splatted into
    // the pixel selected by the camera endpoint.  All other strategies are
    // sampled once for the target pixel.  Multi-sample MIS therefore uses the
    // global t=1 sample count in addition to the path-density ratio.  Omitting
    // this factor makes t=1 both misweighted and resolution dependent.
    let mut sum_ratio = 0.0;
    let mut ratio = 1.0;
    for index in (1..t).rev() {
        ratio *= remap_zero(camera_path[index].pdf_rev) / remap_zero(camera_path[index].pdf_fwd);
        if !camera_path[index].delta && !camera_path[index - 1].delta {
            let weighted_ratio =
                ratio_with_sample_multiplicity(ratio, index, t, width, height, strategy_set)?;
            sum_ratio += weighted_ratio * weighted_ratio;
        }
    }
    ratio = 1.0;
    for index in (0..s).rev() {
        ratio *= remap_zero(light[index].pdf_rev) / remap_zero(light[index].pdf_fwd);
        let preceding_delta = index > 0 && light[index - 1].delta;
        if !light[index].delta && !preceding_delta {
            let alternative_t = t + (s - index);
            let weighted_ratio = ratio_with_sample_multiplicity(
                ratio,
                alternative_t,
                t,
                width,
                height,
                strategy_set,
            )?;
            sum_ratio += weighted_ratio * weighted_ratio;
        }
    }
    let weight = 1.0 / (1.0 + sum_ratio);
    if weight.is_finite() && (0.0..=1.0).contains(&weight) {
        Ok(weight)
    } else {
        Err(TracerError::InvalidInput)
    }
}

fn ratio_with_sample_multiplicity(
    density_ratio: f64,
    alternative_t: usize,
    current_t: usize,
    width: u32,
    height: u32,
    strategy_set: BidirectionalStrategySet,
) -> Result<f64, TracerError> {
    let alternative_samples =
        strategy_sample_multiplicity(alternative_t, width, height, strategy_set)?;
    let current_samples = strategy_sample_multiplicity(current_t, width, height, strategy_set)?;
    if alternative_samples == 0.0 {
        return Ok(0.0);
    }
    if current_samples == 0.0 {
        return Err(TracerError::InvalidInput);
    }
    Ok(density_ratio * alternative_samples / current_samples)
}

fn strategy_sample_multiplicity(
    t: usize,
    width: u32,
    height: u32,
    strategy_set: BidirectionalStrategySet,
) -> Result<f64, TracerError> {
    if t != 1 {
        return Ok(1.0);
    }
    if !strategy_set.includes_camera_splats() {
        return Ok(0.0);
    }
    let pixels = width.checked_mul(height).ok_or(TracerError::InvalidInput)?;
    if pixels == 0 {
        return Err(TracerError::InvalidInput);
    }
    Ok(f64::from(pixels))
}

fn scalar_to_xyz(value: f64, wavelength_nm: f64) -> [f64; 3] {
    let weight = value * (LAMBDA_MAX - LAMBDA_MIN) / y_integral();
    [
        weight * cie_x(wavelength_nm),
        weight * cie_y(wavelength_nm),
        weight * cie_z(wavelength_nm),
    ]
}

fn add_scaled_xyz(target: &mut [f64; 3], value: [f64; 3]) {
    target[0] += value[0];
    target[1] += value[1];
    target[2] += value[2];
}

fn primary_slab_power_weights(
    nee_pdf_solid_angle: f64,
    source_bsdf_pdf_solid_angle: f64,
    transmission_probability: f64,
) -> Result<(f64, f64), TracerError> {
    if !nee_pdf_solid_angle.is_finite()
        || nee_pdf_solid_angle <= 0.0
        || !source_bsdf_pdf_solid_angle.is_finite()
        || source_bsdf_pdf_solid_angle < 0.0
        || !transmission_probability.is_finite()
        || !(0.0..=1.0).contains(&transmission_probability)
    {
        return Err(TracerError::InvalidInput);
    }
    let camera_pdf = source_bsdf_pdf_solid_angle * transmission_probability;
    let nee_weight = crate::power_heuristic(1, nee_pdf_solid_angle, 1, camera_pdf);
    let camera_weight = crate::power_heuristic(1, camera_pdf, 1, nee_pdf_solid_angle);
    if !nee_weight.is_finite()
        || !camera_weight.is_finite()
        || (nee_weight + camera_weight - 1.0).abs() > 8.0 * f64::EPSILON
    {
        return Err(TracerError::InvalidInput);
    }
    Ok((nee_weight, camera_weight))
}

fn camera_prefix_is_specular_only(camera_vertices: &[Vertex], t: usize) -> bool {
    t >= 2
        && t <= camera_vertices.len()
        && camera_vertices[1..t - 1].iter().all(|vertex| vertex.delta)
}

#[allow(clippy::too_many_arguments)]
fn primary_parallel_slab_lane(
    scene: &Scene,
    broad_phase: Option<&broad_phase::SceneBroadPhase>,
    cx: &Cx<'_>,
    ray_time: Option<&PathTime>,
    source: &Vertex,
    direct: PreparedDirectLight,
    wavelength_nm: f64,
) -> Result<Option<(ParallelSlab, SlabDirectLane)>, TracerError> {
    let Some(source_normal) = source.geometric_normal else {
        return Ok(None);
    };
    // The analytic connector currently proves one isolated dielectric solid
    // between two ambient half-spaces. Nested media retain ordinary random-
    // walk support rather than inheriting an invalid manifold proposal.
    if source.medium_toward(direct.direction).is_some() {
        return Ok(None);
    }
    let straight_shadow = Ray {
        origin: source.spawn_origin(direct.direction)?,
        dir: direct.direction,
    };
    let Some(first_blocker) =
        intersect_with_broad_phase(scene, broad_phase, cx, &straight_shadow, ray_time, None)?
    else {
        return Ok(None);
    };
    if !primitive_is_dielectric(scene, first_blocker.primitive_index) {
        return Ok(None);
    }
    let slab = match discover_parallel_slab(scene, cx, &straight_shadow, first_blocker, ray_time) {
        Ok(slab) => slab,
        Err(TracerError::UnsupportedSlabNee { .. }) => return Ok(None),
        Err(error) => return Err(error),
    };
    let connection = match trace_parallel_slab_direct_lane(
        scene,
        cx,
        ray_time,
        source.point,
        source_normal,
        chart_origin_only(source.boundary_origin),
        slab,
        direct,
        wavelength_nm,
    ) {
        Ok(connection) => connection,
        Err(TracerError::UnsupportedSlabNee { .. }) => return Ok(None),
        Err(error) => return Err(error),
    };
    Ok(connection.visible.then_some((slab, connection)))
}

#[allow(clippy::too_many_arguments)]
fn primary_slab_emitter_hit_mis_weight(
    scene: &Scene,
    lighting: &SceneLighting<'_>,
    cx: &Cx<'_>,
    ray_time: Option<&PathTime>,
    camera_vertices: &[Vertex],
    t: usize,
    wavelength_nm: f64,
) -> Result<Option<f64>, TracerError> {
    // camera ... source -> slab-entry -> slab-exit -> finite emitter
    if t < 5 || t > camera_vertices.len() {
        return Ok(None);
    }
    let source_index = t - 4;
    let entry_index = t - 3;
    let exit_index = t - 2;
    let emitter_index = t - 1;
    let source = &camera_vertices[source_index];
    let entry = &camera_vertices[entry_index];
    let exit = &camera_vertices[exit_index];
    let emitter = &camera_vertices[emitter_index];
    if !source.is_surface()
        || !source.is_connectible(scene)
        || !entry.delta
        || !exit.delta
        || !camera_vertices[1..source_index]
            .iter()
            .all(|vertex| vertex.delta)
    {
        return Ok(None);
    }
    let Some(boundary_primitive) = endpoint_primitive(entry) else {
        return Ok(None);
    };
    if endpoint_primitive(exit) != Some(boundary_primitive)
        || !primitive_is_dielectric(scene, boundary_primitive)
    {
        return Ok(None);
    }
    let Some(light_index) = light_identity(lighting, emitter) else {
        return Ok(None);
    };
    let Some(light) = scene.lights.get(light_index) else {
        return Err(TracerError::InvalidInput);
    };
    let Some(emitter_primitive) = endpoint_primitive(emitter) else {
        return Ok(None);
    };
    let Some((straight_direction, distance_squared)) = vector_between(source.point, emitter.point)
    else {
        return Ok(None);
    };
    let direct_pdf = lighting.rect_mixture_pdf(light_index, source.point, emitter.point);
    if direct_pdf <= 0.0 || !direct_pdf.is_finite() {
        return Ok(None);
    }
    let direct = PreparedDirectLight {
        direction: straight_direction,
        emission: light.emission,
        pdf_solid_angle: direct_pdf,
        target: DirectLightTarget::Rectangle {
            primitive_index: emitter_primitive,
            distance_m: distance_squared.sqrt(),
            point: emitter.point,
            normal: emitter.geometric_normal.ok_or(TracerError::MissingNormal)?,
        },
    };
    let Some((slab, connection)) = primary_parallel_slab_lane(
        scene,
        lighting.broad_phase.as_ref(),
        cx,
        ray_time,
        source,
        direct,
        wavelength_nm,
    )?
    else {
        return Ok(None);
    };
    if slab.boundary_primitive != boundary_primitive {
        return Ok(None);
    }
    let Some((sampled_source_direction, _)) = vector_between(source.point, entry.point) else {
        return Ok(None);
    };
    if !parallel_directions(connection.incident_direction, sampled_source_direction) {
        return Ok(None);
    }
    let predecessor = &camera_vertices[source_index - 1];
    let predecessor_direction = vector_between(source.point, predecessor.point)
        .map(|(direction, _)| direction)
        .ok_or(TracerError::InvalidInput)?;
    let source_pdf = surface_pdf_solid_angle(
        scene,
        source,
        predecessor_direction,
        connection.incident_direction,
        wavelength_nm,
    )?;
    let (_, camera_weight) = primary_slab_power_weights(
        connection.nee_pdf_solid_angle,
        source_pdf,
        connection.transmission_probability,
    )?;
    Ok(Some(camera_weight))
}

#[allow(clippy::too_many_arguments)]
fn connect_s1(
    scene: &Scene,
    lighting: &SceneLighting<'_>,
    camera: &PhysicalCamera,
    cx: &Cx<'_>,
    ray_time: Option<&PathTime>,
    settings: &Settings,
    strategy_set: BidirectionalStrategySet,
    light_vertices: &[Vertex],
    camera_vertices: &[Vertex],
    t: usize,
    wavelength_nm: f64,
    random: [f64; 4],
) -> Result<Option<f64>, TracerError> {
    let pt = &camera_vertices[t - 1];
    if !pt.is_connectible(scene) || !pt.is_surface() {
        return Ok(None);
    }
    let Some(light_sample) = lighting.sample(pt.point, random[0], random[1]) else {
        return Ok(None);
    };
    let predecessor = &camera_vertices[t - 2];
    let predecessor_direction = vector_between(pt.point, predecessor.point)
        .map(|(direction, _)| direction)
        .ok_or(TracerError::InvalidInput)?;
    match light_sample {
        // Admission already refuses thermal light subpaths. Keep this boundary
        // explicit if this shared sampler grows a new physical source family.
        LightSample::ThermalSurface(_) => Err(TracerError::ThermalSurfaceUnsupported),
        LightSample::Environment(sample) => {
            let f = surface_scattering(
                scene,
                pt,
                predecessor_direction,
                sample.direction,
                wavelength_nm,
                TransportMode::Radiance,
            )?;
            let cosine = pt
                .geometric_normal
                .map_or(1.0, |normal| normal.dot(sample.direction).abs());
            if f <= 0.0
                || cosine <= 0.0
                || !environment_visible(
                    scene,
                    lighting.broad_phase.as_ref(),
                    cx,
                    ray_time,
                    pt,
                    sample.direction,
                )?
            {
                return Ok(None);
            }
            let bsdf_pdf = surface_pdf_solid_angle(
                scene,
                pt,
                predecessor_direction,
                sample.direction,
                wavelength_nm,
            )?;
            let weight = balance_heuristic(1, sample.pdf_solid_angle, 1, bsdf_pdf);
            let (spectrum, scale) = sample.emission;
            let value = pt.beta * f * cosine * spectrum.eval(wavelength_nm) * scale
                / sample.pdf_solid_angle
                * weight;
            Ok((value.is_finite() && value > 0.0).then_some(value))
        }
        LightSample::Rectangle(sample) => {
            let direction = sample.point.delta_from(pt.point);
            let distance_squared = direction.dot(direction);
            if !distance_squared.is_finite() || distance_squared <= 0.0 {
                return Ok(None);
            }
            let direction = direction.scale(1.0 / distance_squared.sqrt());
            let f = surface_scattering(
                scene,
                pt,
                predecessor_direction,
                direction,
                wavelength_nm,
                TransportMode::Radiance,
            )?;
            let cosine = pt
                .geometric_normal
                .map_or(1.0, |normal| normal.dot(direction).abs());
            if f <= 0.0 || cosine <= 0.0 {
                return Ok(None);
            }
            let emitted = sample.emission.0.eval(wavelength_nm) * sample.emission.1;
            let position_pdf = lighting
                .rectangle_emission_pdfs(sample.light_index, direction.scale(-1.0))
                .map_or(0.0, |(pdf, _)| pdf);
            let emitter_origin = sampled_emitter_origin(
                scene, cx, sample.primitive_index, sample.point, sample.normal,
            )?;
            let source_medium = lighting
                .initial_media
                .stack(
                    scene,
                    cx,
                    emitter_origin.spawn(sample.normal, direction.scale(-1.0)),
                    ray_time,
                )?
                .last()
                .copied();
            let sampled = Vertex {
                kind: VertexKind::Light {
                    light_index: sample.light_index,
                    primitive_index: sample.primitive_index,
                    emission: sample.emission,
                },
                point: sample.point,
                geometric_normal: Some(sample.normal),
                boundary_origin: Some(BoundaryOrigin::Mesh(emitter_origin)),
                brushed_frame: None,
                wo: None,
                beta: emitted / sample.pdf_solid_angle,
                pdf_fwd: position_pdf,
                pdf_rev: 0.0,
                delta: false,
                positive_medium: source_medium,
                negative_medium: source_medium,
            };
            let transmittance = segment_transmittance(
                scene,
                lighting.broad_phase.as_ref(),
                cx,
                ray_time,
                pt,
                &sampled,
                wavelength_nm,
            )?;
            if transmittance > 0.0 {
                let mis = finite_mis_weight(
                    scene,
                    lighting,
                    camera,
                    light_vertices,
                    camera_vertices,
                    Some(sampled),
                    1,
                    t,
                    wavelength_nm,
                    settings.width,
                    settings.height,
                    strategy_set,
                )?;
                let value =
                    pt.beta * f * cosine * emitted / sample.pdf_solid_angle * transmittance * mis;
                return Ok((value.is_finite() && value > 0.0).then_some(value));
            }

            // A straight shadow ray cannot represent transmission through a
            // finite parallel slab: refraction shifts the ray laterally. For
            // the primary/specular-prefix class, reuse the exact two-interface
            // Snell connector and its finite-light Jacobian. Restricting the
            // proposal to an all-delta camera prefix is what makes the stated
            // two-strategy MIS complete rather than merely plausible.
            let actual_depth = t.checked_add(1).ok_or(TracerError::InvalidInput)?;
            if actual_depth > settings.max_depth as usize
                || !camera_prefix_is_specular_only(camera_vertices, t)
            {
                return Ok(None);
            }
            let direct = PreparedDirectLight {
                direction,
                emission: sample.emission,
                pdf_solid_angle: sample.pdf_solid_angle,
                target: DirectLightTarget::Rectangle {
                    primitive_index: sample.primitive_index,
                    distance_m: distance_squared.sqrt(),
                    point: sample.point,
                    normal: sample.normal,
                },
            };
            let Some((_, connection)) = primary_parallel_slab_lane(
                scene,
                lighting.broad_phase.as_ref(),
                cx,
                ray_time,
                pt,
                direct,
                wavelength_nm,
            )?
            else {
                return Ok(None);
            };
            let connected_f = surface_scattering(
                scene,
                pt,
                predecessor_direction,
                connection.incident_direction,
                wavelength_nm,
                TransportMode::Radiance,
            )?;
            let connected_cosine = pt.geometric_normal.map_or(1.0, |normal| {
                normal.dot(connection.incident_direction).abs()
            });
            if connected_f <= 0.0 || connected_cosine <= 0.0 || connection.radiance_transport <= 0.0
            {
                return Ok(None);
            }
            let source_pdf = surface_pdf_solid_angle(
                scene,
                pt,
                predecessor_direction,
                connection.incident_direction,
                wavelength_nm,
            )?;
            let (mis, _) = primary_slab_power_weights(
                connection.nee_pdf_solid_angle,
                source_pdf,
                connection.transmission_probability,
            )?;
            let value = pt.beta * connected_f * connected_cosine * emitted
                / connection.nee_pdf_solid_angle
                * connection.radiance_transport
                * mis;
            Ok((value.is_finite() && value > 0.0).then_some(value))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn connect_t1(
    scene: &Scene,
    lighting: &SceneLighting<'_>,
    camera: &PhysicalCamera,
    cx: &Cx<'_>,
    ray_time: Option<&PathTime>,
    settings: &Settings,
    strategy_set: BidirectionalStrategySet,
    light_vertices: &[Vertex],
    camera_vertices: &[Vertex],
    s: usize,
    wavelength_nm: f64,
) -> Result<Option<(u32, f64)>, TracerError> {
    if !strategy_set.includes_camera_splats() {
        return Ok(None);
    }
    let qs = &light_vertices[s - 1];
    if !qs.is_connectible(scene) || !qs.is_surface() {
        return Ok(None);
    }
    let Some(raster) = camera.pinhole_raster_sample(qs.point, settings.width, settings.height)?
    else {
        return Ok(None);
    };
    let camera_vertex = Vertex {
        pdf_fwd: 0.0,
        ..*camera_vertices.first().ok_or(TracerError::InvalidInput)?
    };
    let predecessor = &light_vertices[s - 2];
    let predecessor_direction = vector_between(qs.point, predecessor.point)
        .map(|(direction, _)| direction)
        .ok_or(TracerError::InvalidInput)?;
    let direction_to_camera = raster.direction_from_camera.scale(-1.0);
    let f = surface_scattering(
        scene,
        qs,
        predecessor_direction,
        direction_to_camera,
        wavelength_nm,
        TransportMode::Importance,
    )?;
    if f <= 0.0 {
        return Ok(None);
    }
    let camera_importance_area = convert_density(&camera_vertex, raster.pdf_solid_angle, qs);
    if camera_importance_area <= 0.0 {
        return Ok(None);
    }
    let transmittance = segment_transmittance(
        scene,
        lighting.broad_phase.as_ref(),
        cx,
        ray_time,
        qs,
        &camera_vertex,
        wavelength_nm,
    )?;
    if transmittance <= 0.0 {
        return Ok(None);
    }
    let mis = finite_mis_weight(
        scene,
        lighting,
        camera,
        light_vertices,
        camera_vertices,
        Some(camera_vertex),
        s,
        1,
        wavelength_nm,
        settings.width,
        settings.height,
        strategy_set,
    )?;
    // The complete raster launches width*height independent light subpaths
    // for every sample index.  A target pixel receives arbitrary splats from
    // that global pool, so each splat carries the ordinary 1/n estimator
    // normalization for the t=1 strategy.
    let light_path_samples =
        strategy_sample_multiplicity(1, settings.width, settings.height, strategy_set)?;
    let value = qs.beta * f * camera_importance_area * transmittance * mis / light_path_samples;
    Ok((value.is_finite() && value > 0.0).then_some((raster.pixel, value)))
}

#[allow(clippy::too_many_arguments)]
fn connect_general(
    scene: &Scene,
    lighting: &SceneLighting<'_>,
    camera: &PhysicalCamera,
    cx: &Cx<'_>,
    ray_time: Option<&PathTime>,
    settings: &Settings,
    strategy_set: BidirectionalStrategySet,
    light_vertices: &[Vertex],
    camera_vertices: &[Vertex],
    s: usize,
    t: usize,
    wavelength_nm: f64,
) -> Result<Option<f64>, TracerError> {
    let qs = &light_vertices[s - 1];
    let pt = &camera_vertices[t - 1];
    if !qs.is_connectible(scene)
        || !pt.is_connectible(scene)
        || !qs.is_surface()
        || !pt.is_surface()
    {
        return Ok(None);
    }
    let qs_predecessor = &light_vertices[s - 2];
    let pt_predecessor = &camera_vertices[t - 2];
    let qs_wo = vector_between(qs.point, qs_predecessor.point)
        .map(|(direction, _)| direction)
        .ok_or(TracerError::InvalidInput)?;
    let pt_wo = vector_between(pt.point, pt_predecessor.point)
        .map(|(direction, _)| direction)
        .ok_or(TracerError::InvalidInput)?;
    let Some((qs_to_pt, _)) = vector_between(qs.point, pt.point) else {
        return Ok(None);
    };
    let qs_f = surface_scattering(
        scene,
        qs,
        qs_wo,
        qs_to_pt,
        wavelength_nm,
        TransportMode::Importance,
    )?;
    let pt_f = surface_scattering(
        scene,
        pt,
        pt_wo,
        qs_to_pt.scale(-1.0),
        wavelength_nm,
        TransportMode::Radiance,
    )?;
    if qs_f <= 0.0 || pt_f <= 0.0 {
        return Ok(None);
    }
    let geometry = geometry_term(
        scene,
        lighting.broad_phase.as_ref(),
        cx,
        ray_time,
        qs,
        pt,
        wavelength_nm,
    )?;
    if geometry <= 0.0 {
        return Ok(None);
    }
    let mis = finite_mis_weight(
        scene,
        lighting,
        camera,
        light_vertices,
        camera_vertices,
        None,
        s,
        t,
        wavelength_nm,
        settings.width,
        settings.height,
        strategy_set,
    )?;
    let value = qs.beta * qs_f * pt_f * pt.beta * geometry * mis;
    Ok((value.is_finite() && value > 0.0).then_some(value))
}

#[allow(clippy::too_many_arguments)]
fn evaluate_strategies(
    scene: &Scene,
    lighting: &SceneLighting<'_>,
    camera: &PhysicalCamera,
    cx: &Cx<'_>,
    ray_time: Option<&PathTime>,
    settings: &Settings,
    strategy_set: BidirectionalStrategySet,
    source_pixel: u32,
    sample: u32,
    wavelength_lane: u8,
    wavelength_nm: f64,
    spectral_normalization: f64,
    path_sobol: Option<&Sobol>,
    light_vertices: &[Vertex],
    camera_subpath: &CameraSubpath,
    include_camera_splats: bool,
    film: &mut Film,
    splats: &mut Vec<SplatRecord>,
    stats: &mut BidirectionalStrategyStats,
) -> Result<(), TracerError> {
    let camera_vertices = &camera_subpath.vertices;
    if let Some(escape) = &camera_subpath.escape
        && let Some(environment) = lighting.environment_evaluation(escape.origin, escape.direction)
    {
        let weight = if escape.previous_delta {
            1.0
        } else {
            balance_heuristic(
                1,
                escape.previous_pdf_solid_angle,
                1,
                environment.pdf_solid_angle,
            )
        };
        let emitted = environment.emission.0.eval(wavelength_nm) * environment.emission.1;
        let value = escape.beta * emitted * weight;
        if value.is_finite() && value > 0.0 {
            add_scaled_xyz(
                &mut film.xyz[source_pixel as usize],
                scalar_to_xyz(value * spectral_normalization, wavelength_nm),
            );
            stats.nonzero = stats.nonzero.saturating_add(1);
        }
    }

    for t in 1..=camera_vertices.len() {
        // The s=1 endpoint is sampled directly by connect_s1, independently
        // of the launched light walk. Environment-only scenes have no finite
        // launch vertex, but still need this proposal to complement the MIS
        // weight on camera paths that escape after non-delta scattering.
        for s in 0..=light_vertices.len().max(1) {
            let Some(depth) = s.checked_add(t).and_then(|sum| sum.checked_sub(2)) else {
                continue;
            };
            if (s == 1 && t == 1)
                || (t == 1 && (!strategy_set.includes_camera_splats() || !include_camera_splats))
                || depth > settings.max_depth as usize
            {
                continue;
            }
            stats.evaluated = stats.evaluated.saturating_add(1);
            let mut connection_rng = SubpathRng::new(
                settings,
                source_pixel,
                sample,
                CONNECTION_DOMAIN,
                path_sobol,
            );
            connection_rng.dimension = ((s as u32) << 16) ^ t as u32;
            let contribution = if s == 0 {
                if t < 2 {
                    None
                } else {
                    let pt = camera_vertices[t - 1];
                    let emitted = pt.emitted_radiance(scene, wavelength_nm);
                    if emitted <= 0.0 {
                        None
                    } else {
                        let ordinary_mis = finite_mis_weight(
                            scene,
                            lighting,
                            camera,
                            light_vertices,
                            camera_vertices,
                            None,
                            0,
                            t,
                            wavelength_nm,
                            settings.width,
                            settings.height,
                            strategy_set,
                        )?;
                        let mis = primary_slab_emitter_hit_mis_weight(
                            scene,
                            lighting,
                            cx,
                            ray_time,
                            camera_vertices,
                            t,
                            wavelength_nm,
                        )?
                        .unwrap_or(ordinary_mis);
                        Some((source_pixel, pt.beta * emitted * mis, false))
                    }
                }
            } else if t == 1 {
                connect_t1(
                    scene,
                    lighting,
                    camera,
                    cx,
                    ray_time,
                    settings,
                    strategy_set,
                    light_vertices,
                    camera_vertices,
                    s,
                    wavelength_nm,
                )?
                .map(|(pixel, value)| (pixel, value, true))
            } else if s == 1 {
                connect_s1(
                    scene,
                    lighting,
                    camera,
                    cx,
                    ray_time,
                    settings,
                    strategy_set,
                    light_vertices,
                    camera_vertices,
                    t,
                    wavelength_nm,
                    connection_rng.next4(),
                )?
                .map(|value| (source_pixel, value, false))
            } else {
                connect_general(
                    scene,
                    lighting,
                    camera,
                    cx,
                    ray_time,
                    settings,
                    strategy_set,
                    light_vertices,
                    camera_vertices,
                    s,
                    t,
                    wavelength_nm,
                )?
                .map(|value| (source_pixel, value, false))
            };
            if let Some((pixel, value, splat)) = contribution
                && value.is_finite()
                && value > 0.0
            {
                let xyz = scalar_to_xyz(value * spectral_normalization, wavelength_nm);
                if splat {
                    splats.push(SplatRecord {
                        target_pixel: pixel,
                        sample,
                        wavelength_lane,
                        strategy_s: s,
                        xyz,
                    });
                } else {
                    add_scaled_xyz(&mut film.xyz[pixel as usize], xyz);
                }
                stats.nonzero = stats.nonzero.saturating_add(1);
                if splat {
                    stats.camera_splats = stats.camera_splats.saturating_add(1);
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn render_admitted_sample_range(
    scene: &Scene,
    lighting: &SceneLighting<'_>,
    camera: &AnimatedCamera,
    exposure: CameraExposure<'_>,
    cx: &Cx<'_>,
    settings: &Settings,
    shutter: ShutterInterval,
    strategy_set: BidirectionalStrategySet,
    from: u32,
    to: u32,
    sobol: Option<&Sobol>,
    path_sobol: Option<&Sobol>,
) -> Result<BidirectionalRenderOutput, TracerError> {
    if from > to || to > settings.spp {
        return Err(TracerError::InvalidInput);
    }
    let mut film = Film::try_new(settings.width, settings.height)?;
    let mut stats = BidirectionalStrategyStats::default();
    let key = [
        (settings.seed & 0xffff_ffff) as u32,
        (settings.seed >> 32) as u32,
    ];
    let render_cx = cx.with_stream_seed(settings.seed);
    let pixel_count = settings
        .width
        .checked_mul(settings.height)
        .ok_or(TracerError::InvalidInput)?;
    // Sample-major traversal is load-bearing. A complete light subpath is
    // launched for every `(sample, source_pixel)`, and all of its arbitrary
    // raster splats publish before the next source identity. Fixed sample
    // blocks can therefore execute in any worker order and still be merged in
    // one canonical arithmetic order.
    for sample in from..to {
        cx.checkpoint()?;
        for pixel in 0..pixel_count {
            cx.checkpoint()?;
            let mut source_splats = Vec::new();
            let (jx, jy, wavelength_sample) = pixel_dims(settings, sobol, key, pixel, sample)?;
            let hero_wavelength_nm = LAMBDA_MIN + wavelength_sample * (LAMBDA_MAX - LAMBDA_MIN);
            let wavelengths =
                hero_wavelength_packet::<PACKET>(hero_wavelength_nm, LAMBDA_MIN, LAMBDA_MAX);
            let ray_time =
                path_time_for_sample(scene, &render_cx, settings, shutter, pixel, sample)?;
            let absolute_time_s = shutter.time_at(ray_time.normalized);
            let physical = camera.evaluate_exposure(&render_cx, exposure, absolute_time_s)?;
            if !physical.aperture().is_pinhole() {
                return Err(TracerError::InvalidInput);
            }
            let px = pixel % settings.width;
            let py = pixel / settings.width;
            let width = f64::from(settings.width);
            let height = f64::from(settings.height);
            let half_tan = physical.projection().vertical_half_tan();
            let aspect = width / height;
            let x_tan = (2.0 * (f64::from(px) + jx) / width - 1.0) * aspect * half_tan;
            let y_tan = (1.0 - 2.0 * (f64::from(py) + jy) / height) * half_tan;
            let ray = physical.generate_ray_from_tangent_offsets(
                &render_cx,
                x_tan,
                y_tan,
                camera_lens_sample(key, pixel, sample)?,
            )?;
            let spectral_normalization = 1.0 / PACKET as f64;
            let initial_stack =
                lighting
                    .initial_media
                    .stack(scene, &render_cx, ray.origin, Some(&ray_time))?;
            for (wavelength_lane, &wavelength_nm) in wavelengths.iter().enumerate() {
                let camera_subpaths = generate_camera_subpaths(
                    scene,
                    lighting.chart_departure.as_ref(),
                    lighting.broad_phase.as_ref(),
                    &render_cx,
                    settings,
                    &physical,
                    ray,
                    Some(&ray_time),
                    wavelength_nm,
                    pixel,
                    sample,
                    path_sobol,
                    initial_stack,
                )?;
                let light_subpath = generate_light_subpath(
                    scene,
                    &lighting,
                    &render_cx,
                    settings,
                    Some(&ray_time),
                    wavelength_nm,
                    pixel,
                    sample,
                    path_sobol,
                )?;
                for (camera_branch, camera_subpath) in camera_subpaths.iter().enumerate() {
                    evaluate_strategies(
                        scene,
                        &lighting,
                        &physical,
                        &render_cx,
                        Some(&ray_time),
                        settings,
                        strategy_set,
                        pixel,
                        sample,
                        u8::try_from(wavelength_lane).map_err(|_| TracerError::InvalidInput)?,
                        wavelength_nm,
                        spectral_normalization,
                        path_sobol,
                        &light_subpath,
                        camera_subpath,
                        camera_branch == 0,
                        &mut film,
                        &mut source_splats,
                        &mut stats,
                    )?;
                }
            }
            publish_source_splats(&mut film, &mut source_splats);
        }
    }
    film.spp_done = to - from;
    Ok(BidirectionalRenderOutput {
        film,
        strategies: stats,
    })
}

fn merge_block(
    film: &mut Film,
    strategies: &mut BidirectionalStrategyStats,
    block: BidirectionalRenderOutput,
) -> Result<(), TracerError> {
    if film.width != block.film.width
        || film.height != block.film.height
        || film.xyz.len() != block.film.xyz.len()
    {
        return Err(TracerError::InvalidInput);
    }
    for (target, source) in film.xyz.iter_mut().zip(block.film.xyz) {
        add_scaled_xyz(target, source);
    }
    film.spp_done = film.spp_done.saturating_add(block.film.spp_done);
    strategies.evaluated = strategies
        .evaluated
        .saturating_add(block.strategies.evaluated);
    strategies.nonzero = strategies.nonzero.saturating_add(block.strategies.nonzero);
    strategies.camera_splats = strategies
        .camera_splats
        .saturating_add(block.strategies.camera_splats);
    Ok(())
}

/// Render a fixed-SPP cinematic frame with bidirectional path tracing.
///
/// The serial oracle and parallel executor share the same fixed eight-sample
/// reduction blocks. This keeps floating-point image bits invariant to worker
/// count while supporting `t=1` light-tracing strategies that splat into
/// arbitrary pixels. The estimator supports opaque materials (including
/// body-locked brushed conductors), smooth/rough dielectrics, rectangle
/// emitters, animated geometry at sampled shutter time, and a pinhole
/// cinematic camera. A finite
/// aperture refuses rather than pretending an optical-centre connection
/// represents the lens integral. Gray/diffuse thermal surfaces refuse until
/// their physical spectra have a matching light-subpath proposal.
#[allow(clippy::too_many_arguments)]
pub fn render_cinematic_bidirectional(
    scene: &Scene,
    camera: &AnimatedCamera,
    cut_side: CutSide,
    cx: &Cx<'_>,
    settings: &Settings,
    shutter: ShutterInterval,
) -> Result<BidirectionalRenderOutput, TracerError> {
    render_cinematic_bidirectional_with_strategy_set(
        scene,
        camera,
        cut_side,
        cx,
        settings,
        shutter,
        BidirectionalStrategySet::Complete,
    )
}

/// Render a fixed-SPP cinematic frame with an explicit admitted BDPT strategy set.
///
/// `CameraConnected` assigns zero samples to the global `t=1` light-splat
/// technique and removes it from the power-heuristic denominator. It does
/// not clamp retained contributions. Current camera-connected techniques cover
/// the complete finite-light path support of the renderer's present material
/// set; extending the material model requires re-establishing that support.
#[allow(clippy::too_many_arguments)]
pub fn render_cinematic_bidirectional_with_strategy_set(
    scene: &Scene,
    camera: &AnimatedCamera,
    cut_side: CutSide,
    cx: &Cx<'_>,
    settings: &Settings,
    shutter: ShutterInterval,
    strategy_set: BidirectionalStrategySet,
) -> Result<BidirectionalRenderOutput, TracerError> {
    cx.checkpoint()?;
    admit_thermal_sources(scene, cx)?;
    let exposure = camera.admit_shutter(cx, shutter, cut_side)?;
    let camera_path = CameraPath::Cinematic { camera, exposure };
    let (lighting, time_mode) = preflight_render(
        scene,
        cx,
        settings,
        None,
        0,
        settings.spp,
        Some(shutter),
        camera_path,
    )?;
    let sobol = pixel_sobol(settings.sampler, settings.seed);
    let path_sobol = path_sobol(settings.sampler);
    let mut film = Film::try_new(settings.width, settings.height)?;
    let mut strategies = BidirectionalStrategyStats::default();
    let mut from = 0;
    while from < settings.spp {
        let to = from
            .saturating_add(BIDIRECTIONAL_SAMPLE_BLOCK)
            .min(settings.spp);
        let block = render_admitted_sample_range(
            scene,
            &lighting,
            camera,
            exposure,
            cx,
            settings,
            shutter,
            strategy_set,
            from,
            to,
            sobol.as_ref(),
            path_sobol.as_ref(),
        )?;
        merge_block(&mut film, &mut strategies, block)?;
        from = to;
    }
    film.time_mode = time_mode;
    Ok(BidirectionalRenderOutput { film, strategies })
}

struct BidirectionalSampleKernel<'run, 'assets> {
    scene: &'assets Scene,
    lighting: &'run SceneLighting<'assets>,
    camera: &'assets AnimatedCamera,
    exposure: CameraExposure<'assets>,
    settings: &'run Settings,
    shutter: ShutterInterval,
    strategy_set: BidirectionalStrategySet,
    sobol: Option<&'run Sobol>,
    path_sobol: Option<&'run Sobol>,
    results: &'run Mutex<Vec<Option<BidirectionalRenderOutput>>>,
    failures: &'run Mutex<Option<(u64, RenderTileFailure)>>,
    sample_blocks: u64,
    compute_ns: &'run AtomicU64,
}

impl BidirectionalSampleKernel<'_, '_> {
    fn fail(&self, block: u64, failure: RenderTileFailure) -> ControlFlow<Cancelled, ()> {
        let mut recorded = self
            .failures
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if recorded
            .as_ref()
            .is_none_or(|(recorded_block, _)| block < *recorded_block)
        {
            *recorded = Some((block, failure));
        }
        ControlFlow::Break(Cancelled)
    }
}

impl TileKernel for BidirectionalSampleKernel<'_, '_> {
    type Out = ();

    fn tiles(&self) -> TilePlan {
        TilePlan::new(BIDIRECTIONAL_SAMPLE_KERNEL, self.sample_blocks)
    }

    fn run(&self, block: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, Self::Out> {
        if cx.checkpoint().is_err() {
            return ControlFlow::Break(Cancelled);
        }
        let Some(from) = u32::try_from(block)
            .ok()
            .and_then(|block| block.checked_mul(BIDIRECTIONAL_SAMPLE_BLOCK))
        else {
            return self.fail(
                block,
                RenderTileFailure::Internal("BDPT sample-block identity overflow"),
            );
        };
        let to = from
            .saturating_add(BIDIRECTIONAL_SAMPLE_BLOCK)
            .min(self.settings.spp);
        let started = Instant::now();
        let result = render_admitted_sample_range(
            self.scene,
            self.lighting,
            self.camera,
            self.exposure,
            cx,
            self.settings,
            self.shutter,
            self.strategy_set,
            from,
            to,
            self.sobol,
            self.path_sobol,
        );
        atomic_saturating_add(self.compute_ns, elapsed_ns(started));
        let result = match result {
            Ok(result) => result,
            Err(TracerError::Cancelled) => return ControlFlow::Break(Cancelled),
            Err(error) => return self.fail(block, RenderTileFailure::Tracer(error)),
        };
        let mut results = self
            .results
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(slot) = usize::try_from(block)
            .ok()
            .and_then(|index| results.get_mut(index))
        else {
            return self.fail(
                block,
                RenderTileFailure::Internal("BDPT sample block outside staging plan"),
            );
        };
        if slot.is_some() {
            return self.fail(
                block,
                RenderTileFailure::Internal("BDPT sample block executed more than once"),
            );
        }
        *slot = Some(result);
        ControlFlow::Continue(())
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn render_cinematic_bidirectional_execution_impl<R: RenderPoolRunner>(
    scene: &Scene,
    camera: &AnimatedCamera,
    cut_side: CutSide,
    cx: &Cx<'_>,
    settings: &Settings,
    shutter: ShutterInterval,
    strategy_set: BidirectionalStrategySet,
    execution: &RenderExecutionConfig,
    runner: &R,
) -> Result<BidirectionalRenderExecutionOutput, RenderExecutionError> {
    let setup_started = Instant::now();
    cx.checkpoint()?;
    admit_thermal_sources(scene, cx)?;
    let exposure = camera
        .admit_shutter(cx, shutter, cut_side)
        .map_err(TracerError::from)?;
    let camera_path = CameraPath::Cinematic { camera, exposure };
    let (lighting, time_mode) = preflight_render(
        scene,
        cx,
        settings,
        None,
        0,
        settings.spp,
        Some(shutter),
        camera_path,
    )?;
    let image_layout = RenderTileLayout::try_new(
        settings.width,
        settings.height,
        execution.tile_width,
        execution.tile_height,
    )
    .map_err(RenderExecutionError::Config)?;
    let sample_blocks = u64::from(settings.spp.div_ceil(BIDIRECTIONAL_SAMPLE_BLOCK));
    let active_worker_ceiling = u64::try_from(execution.workers)
        .unwrap_or(u64::MAX)
        .min(sample_blocks);
    let pixel_count = checked_pixel_len(settings.width, settings.height)?;
    let film_bytes = u64::try_from(pixel_count)
        .ok()
        .and_then(|count| count.checked_mul(size_of::<[f64; 3]>() as u64))
        .ok_or(RenderExecutionError::Config(
            RenderExecutionConfigError::InvalidImageDimensions,
        ))?;
    // Every completed block stays private until executor drain; publication
    // then owns one additional image-sized film while reducing those blocks.
    let staging_film_bytes = sample_blocks
        .checked_add(1)
        .and_then(|count| count.checked_mul(film_bytes))
        .ok_or(RenderExecutionError::Internal(
            "BDPT staging-film byte accounting overflow",
        ))?;
    let maximum_splats_per_source = u64::from(strategy_set.includes_camera_splats())
        .checked_mul(u64::from(BIDIRECTIONAL_SAMPLE_BLOCK))
        .and_then(|count| count.checked_mul(PACKET as u64))
        .and_then(|count| count.checked_mul(u64::from(settings.max_depth).saturating_add(1)))
        .ok_or(RenderExecutionError::Internal(
            "BDPT splat scratch count overflow",
        ))?;
    let splat_scratch_envelope_bytes = maximum_splats_per_source
        .checked_mul(size_of::<SplatRecord>() as u64)
        .and_then(|bytes| bytes.checked_mul(active_worker_ceiling))
        .ok_or(RenderExecutionError::Internal(
            "BDPT splat scratch byte accounting overflow",
        ))?;
    let sampler_state_bytes = sampler_direction_bytes(settings.sampler);
    let lease = OperationMemoryLease::bounded(execution.memory_limit_bytes);
    let staging_charge = lease
        .reserve("bdpt-sample-block-films", staging_film_bytes)
        .map_err(RenderExecutionError::Memory)?;
    let splat_charge = lease
        .reserve("bdpt-source-splat-scratch", splat_scratch_envelope_bytes)
        .map_err(RenderExecutionError::Memory)?;
    let sampler_charge = (sampler_state_bytes != 0)
        .then(|| lease.reserve("bdpt-sobol-directions", sampler_state_bytes))
        .transpose()
        .map_err(RenderExecutionError::Memory)?;
    let mut staged = Vec::new();
    let sample_block_len = usize::try_from(sample_blocks)
        .map_err(|_| RenderExecutionError::Internal("BDPT sample-block count exceeds usize"))?;
    staged.try_reserve_exact(sample_block_len).map_err(|_| {
        RenderExecutionError::Allocation(AllocError::OutOfMemory {
            site: "bdpt-sample-block-index",
            requested_bytes: sample_block_len
                .saturating_mul(size_of::<Option<BidirectionalRenderOutput>>()),
        })
    })?;
    staged.resize_with(sample_block_len, || None);
    let sobol = pixel_sobol(settings.sampler, settings.seed);
    let path_sobol = path_sobol(settings.sampler);
    let results = Mutex::new(staged);
    let failures = Mutex::new(None);
    let compute_ns = AtomicU64::new(0);
    let kernel = BidirectionalSampleKernel {
        scene,
        lighting: &lighting,
        camera,
        exposure,
        settings,
        shutter,
        strategy_set,
        sobol: sobol.as_ref(),
        path_sobol: path_sobol.as_ref(),
        results: &results,
        failures: &failures,
        sample_blocks,
        compute_ns: &compute_ns,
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
    let mut blocks = results.into_inner().map_err(|_| {
        RenderExecutionError::Internal("successful BDPT staging mutex was poisoned")
    })?;
    let publication_started = Instant::now();
    let mut film = Film::try_new(settings.width, settings.height)?;
    let mut strategies = BidirectionalStrategyStats::default();
    for block in &mut blocks {
        let block = block.take().ok_or(RenderExecutionError::Internal(
            "successful BDPT run omitted a sample block",
        ))?;
        merge_block(&mut film, &mut strategies, block)?;
    }
    film.time_mode = time_mode;
    let publication_ns = elapsed_ns(publication_started);
    let block_compute_ns = compute_ns.load(Ordering::Relaxed);
    let active_workers = executor.tiles_by_worker.len();
    let idle_worker_ns = traversal_ns
        .saturating_mul(active_workers as u64)
        .saturating_sub(block_compute_ns);
    drop(blocks);
    drop(sobol);
    drop(path_sobol);
    drop(sampler_charge);
    drop(splat_charge);
    drop(staging_charge);
    let memory = lease.receipt();
    Ok(BidirectionalRenderExecutionOutput {
        film,
        strategies,
        report: BidirectionalExecutionReport {
            image_layout,
            sample_blocks,
            samples_per_block: BIDIRECTIONAL_SAMPLE_BLOCK,
            requested_workers: execution.workers,
            workers: active_workers,
            staging_film_bytes,
            splat_scratch_envelope_bytes,
            sampler_state_bytes,
            setup_ns,
            traversal_ns,
            block_compute_ns,
            publication_ns,
            idle_worker_ns,
            executor,
            memory,
        },
    })
}

/// Render a complete cinematic BDPT frame with fixed sample-block parallelism.
#[allow(clippy::too_many_arguments)]
pub fn render_cinematic_bidirectional_with_execution(
    scene: &Scene,
    camera: &AnimatedCamera,
    cut_side: CutSide,
    cx: &Cx<'_>,
    settings: &Settings,
    shutter: ShutterInterval,
    execution: &RenderExecutionConfig,
) -> Result<BidirectionalRenderExecutionOutput, RenderExecutionError> {
    render_cinematic_bidirectional_with_execution_and_strategy_set(
        scene,
        camera,
        cut_side,
        cx,
        settings,
        shutter,
        BidirectionalStrategySet::Complete,
        execution,
    )
}

/// Render a cinematic BDPT frame using an explicit strategy set and fixed
/// sample-block parallelism.
#[allow(clippy::too_many_arguments)]
pub fn render_cinematic_bidirectional_with_execution_and_strategy_set(
    scene: &Scene,
    camera: &AnimatedCamera,
    cut_side: CutSide,
    cx: &Cx<'_>,
    settings: &Settings,
    shutter: ShutterInterval,
    strategy_set: BidirectionalStrategySet,
    execution: &RenderExecutionConfig,
) -> Result<BidirectionalRenderExecutionOutput, RenderExecutionError> {
    let pool = build_render_pool(execution, cx.mode(), settings.seed);
    render_cinematic_bidirectional_execution_impl(
        scene,
        camera,
        cut_side,
        cx,
        settings,
        shutter,
        strategy_set,
        execution,
        &pool,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Aperture;
    use crate::dielectric::{BeerLambertAbsorption, CauchyIor};
    use crate::motion::{ShotTimeBounds, ShutterConvention, ShutterDistribution};
    use crate::spectral::lift_rgb;
    use fs_blake3::hash_domain;
    use fs_exec::{CancelGate, StreamKey};

    fn with_test_cx<R>(operation: impl FnOnce(&Cx<'_>) -> R) -> R {
        let gate = CancelGate::new();
        let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
        pool.scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 0x4244_5054,
                    kernel_id: 1,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            operation(&cx)
        })
    }

    fn emitter_quad(z: f64) -> TriMesh {
        TriMesh::new(
            vec![
                [-1.0, -1.0, z],
                [1.0, -1.0, z],
                [1.0, 1.0, z],
                [-1.0, 1.0, z],
            ],
            vec![[0, 1, 2], [0, 2, 3]],
        )
    }

    fn direct_emitter_scene(camera_above: bool) -> (Scene, AnimatedCamera, ShutterInterval) {
        let white = lift_rgb([1.0, 1.0, 1.0]);
        let (eye_z, forward_z, up_y) = if camera_above {
            (2.0, -1.0, 1.0)
        } else {
            (-2.0, 1.0, 1.0)
        };
        let camera_spec = Camera {
            eye: Point3::new(0.0, 0.0, eye_z),
            forward: Vec3::new(0.0, 0.0, forward_z),
            up: Vec3::new(0.0, up_y, 0.0),
            half_tan: 0.2,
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
        let scene = Scene {
            primitives: vec![Primitive {
                shape: Shape::Mesh(emitter_quad(0.0)),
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
            camera: camera_spec,
        };
        let camera = AnimatedCamera::try_static(1, 0.0, 1.0, physical).unwrap();
        let shutter = ShutterInterval::resolve(
            0.5,
            0.0,
            ShutterConvention::Centered,
            ShutterDistribution::StratifiedCounterV1 { strata: 4 },
            ShotTimeBounds::try_new(0.0, 1.0).unwrap(),
        )
        .unwrap();
        (scene, camera, shutter)
    }

    #[test]
    fn chart_reflection_departure_is_shared_by_camera_and_light_walks() {
        with_test_cx(|cx| {
            let optics = ConductorOptics::representative_tungsten();
            let white = lift_rgb([1.0; 3]);
            let gap = 5.0e-7;
            let scene = Scene {
                primitives: vec![
                    Primitive {
                        shape: Shape::Chart(Box::new(fs_geom::fixtures::SphereChart {
                            center: Point3::new(0.0, 0.0, -1.0), radius: 1.0,
                        })),
                        material: Material::Conductor { optics, surface: ConductorSurface::SMOOTH },
                        emission: None,
                    },
                    Primitive {
                        shape: Shape::Mesh(emitter_quad(gap)),
                        material: Material::SpectralDiffuse {
                            reflectance: crate::spectral::SpectralReflectance::constant(0.0).unwrap(),
                        },
                        emission: Some((white, 3.0)),
                    },
                ],
                lights: vec![RectLight {
                    corner: Point3::new(-1.0, -1.0, gap),
                    edge_u: Vec3::new(2.0, 0.0, 0.0), edge_v: Vec3::new(0.0, 2.0, 0.0),
                    prim: 1, emission: (white, 3.0),
                }], environment: None,
                camera: Camera { eye: Point3::new(0.0, 0.0, gap * 0.9),
                    forward: Vec3::new(0.0, 0.0, -1.0), up: Vec3::new(0.0, 1.0, 0.0),
                    half_tan: 0.0 },
            };
            let lighting = validate_scene(&scene, cx, None).unwrap();
            let settings = Settings { width: 1, height: 1, spp: 1, max_depth: 2,
                sampler: Sampler::Iid, strategy: DirectStrategy::Mis, seed: 73 };
            for mode in [TransportMode::Radiance, TransportMode::Importance] {
                let source = if mode == TransportMode::Radiance {
                    Vertex::camera(scene.camera.eye)
                } else {
                    let emission = crate::lighting::RectEmissionSample {
                        light_index: 0, primitive_index: 1, point: Point3::new(0.0, 0.0, gap),
                        normal: Vec3::new(0.0, 0.0, 1.0), direction: scene.camera.forward,
                        emission: (white, 3.0), pdf_position_area: 0.25,
                        pdf_direction_solid_angle: 1.0 / (2.0 * PI),
                    };
                    let mut source = Vertex::light(emission, 550.0);
                    source.boundary_origin = Some(BoundaryOrigin::Mesh(sampled_emitter_origin(
                        &scene, cx, 1, emission.point, emission.normal,
                    ).unwrap()));
                    source
                };
                let ray = Ray { origin: source.spawn_origin(scene.camera.forward).unwrap(),
                    dir: scene.camera.forward };
                let mut vertices = vec![source];
                let mut rng = SubpathRng::new(&settings, 0, 0, CAMERA_WALK_DOMAIN, None);
                random_walk(&scene, lighting.chart_departure.as_ref(), lighting.broad_phase.as_ref(), cx, None, 550.0, mode,
                    ray, 1.0, 1.0, 3, &mut vertices, &mut rng, None,
                    MediumStack::new(), source.point).unwrap();
                assert_eq!(vertices.len(), 3, "the chart must not jump the nearby emitter");
                assert!(matches!(vertices[1].kind, VertexKind::Surface { primitive_index: 0 }));
                assert!(matches!(vertices[2].kind, VertexKind::Surface { primitive_index: 1 }));
                assert!((vertices[2].beta - optics.fresnel(550.0, 1.0, 1.0).unwrap()).abs() < 2.0e-13);
                assert!(vertices[1].spawn_origin(Vec3::new(0.0, 0.0, 1.0)).unwrap().z < gap);
            }
        });
    }


    #[test]
    fn g1_sampled_emitter_launches_preserve_nearby_reflections() {
        with_test_cx(|cx| {
            let optics = ConductorOptics::representative_tungsten();
            let settings = Settings {
                width: 1, height: 1, spp: 64, max_depth: 2,
                sampler: Sampler::Iid, strategy: DirectStrategy::Mis, seed: 73,
            };
            for instanced in [false, true] {
                for offset in [[0.0; 3], [1.0e8, -3.0, 0.0], [0.0, 0.0, 1.0e6]] {
                    let quad = |z: f64, half: f64| TriMesh::new(
                        vec![
                            [offset[0] - half, offset[1] - half, offset[2] + z],
                            [offset[0] + half, offset[1] - half, offset[2] + z],
                            [offset[0] + half, offset[1] + half, offset[2] + z],
                            [offset[0] - half, offset[1] + half, offset[2] + z],
                        ],
                        vec![[0, 1, 2], [0, 2, 3]],
                    );
                    let (mut scene, _, _) = direct_emitter_scene(true);
                    scene.primitives[0].shape = if instanced {
                        Shape::Instance(GeometryInstance::try_new(
                            91,
                            hash_domain("bdpt-emitter-origin-test", b"original-rectangle"),
                            SharedGeometry::mesh(emitter_quad(0.0)),
                            RigidTransform::try_new([0.0, 0.0, 0.0, 1.0], offset).unwrap(),
                        ).unwrap())
                    } else {
                        Shape::Mesh(quad(0.0, 1.0))
                    };
                    // Exercise both signs of the geometry/metadata roundoff
                    // allowance without moving the physically sampled point.
                    let source_shift = if instanced { -0.5e-10 } else { 0.5e-10 };
                    scene.lights[0].corner = Point3::new(
                        offset[0] - 1.0, offset[1] - 1.0, offset[2] + source_shift,
                    );
                    for side in [1.0, -1.0] {
                        scene.primitives.push(Primitive {
                            shape: Shape::Mesh(quad(side * 0.5e-6, 4.0)),
                            material: Material::Conductor {
                                optics, surface: ConductorSurface::SMOOTH,
                            },
                            emission: None,
                        });
                    }
                    let lighting = validate_scene(&scene, cx, None).unwrap();
                    let mut checked_sides = [0; 2];
                    for sample in 0..settings.spp {
                        let mut rng = SubpathRng::new(
                            &settings, 0, sample, LIGHT_WALK_DOMAIN, None,
                        );
                        let random = rng.next4();
                        let emission = lighting.sample_rectangle_emission(
                            random[0], random[1], random[2], random[3],
                        ).unwrap();
                        if (emission.point.x - offset[0]).abs() > 0.5
                            || (emission.point.y - offset[1]).abs() > 0.5
                            || emission.direction.z.abs() < 0.1
                        {
                            continue;
                        }
                        let vertices = generate_light_subpath(
                            &scene, &lighting, cx, &settings, None, 550.0, 0, sample, None,
                        ).unwrap();
                        assert_eq!(vertices.len(), 3,
                            "light launch must retain the nearby mirror and return to its emitter");
                        let side = usize::from(emission.direction.z < 0.0);
                        checked_sides[side] += 1;
                        assert!(matches!(vertices[1].kind,
                            VertexKind::Surface { primitive_index } if primitive_index == side + 1));
                        assert!(matches!(vertices[2].kind,
                            VertexKind::Surface { primitive_index: 0 }));
                        assert_eq!(vertices[0].point, emission.point);
                        assert_eq!(vertices[0].pdf_fwd.to_bits(), emission.pdf_position_area.to_bits());
                        assert_eq!(vertices[0].geometric_normal, Some(emission.normal));
                        let expected = vertices[1].beta
                            * optics.fresnel(550.0, 1.0, emission.direction.z.abs()).unwrap();
                        assert!((vertices[2].beta - expected).abs() < 3.0e-12 * expected);
                    }
                    assert!(checked_sides.into_iter().all(|count| count > 0),
                        "both emitting hemispheres must be exercised");
                }
            }
        });
    }

    #[test]
    fn g1_sampled_emitter_connections_keep_the_original_host_medium() {
        with_test_cx(|cx| {
            let settings = Settings {
                width: 1, height: 1, spp: 1, max_depth: 2,
                sampler: Sampler::Iid, strategy: DirectStrategy::Mis, seed: 73,
            };
            let mut expected = None;
            for bottom in [-5.0e-5, -0.5e-6] {
                let (mut scene, _, _) = direct_emitter_scene(true);
                scene.camera.eye = Point3::new(0.0, 0.0, -0.1e-6);
                scene.primitives.push(Primitive {
                    shape: Shape::Mesh(emitter_quad(-0.25e-6)),
                    material: Material::Lambertian { reflectance: lift_rgb([0.7; 3]) },
                    emission: None,
                });
                scene.primitives.push(Primitive {
                    shape: Shape::Mesh(closed_smooth_slab(bottom, 1.0)),
                    material: Material::Dielectric {
                        glass: DielectricGlass::representative_crown(),
                        surface: DielectricSurface::SMOOTH,
                    },
                    emission: None,
                });
                let lighting = validate_scene(&scene, cx, None).unwrap();
                let stack = lighting.initial_media.stack(&scene, cx, scene.camera.eye, None).unwrap();
                let physical = PhysicalCamera::try_legacy_compatible(
                    scene.camera.eye, scene.camera.forward, scene.camera.up,
                    scene.camera.half_tan, 2.0, Aperture::try_circular(0.0).unwrap(),
                ).unwrap();
                let ray = Ray { origin: scene.camera.eye, dir: scene.camera.forward };
                let intersection = intersect(&scene, cx, &ray, None).unwrap().unwrap();
                assert_eq!(intersection.primitive_index, 1);
                let frame = surface_frame(&intersection.hit, &ray).unwrap();
                let camera_vertices = [
                    Vertex {
                        positive_medium: stack.last().copied(),
                        negative_medium: stack.last().copied(),
                        ..Vertex::camera(scene.camera.eye)
                    },
                    Vertex::surface(
                        &scene, intersection, ray, frame, &stack, 1.0, 1.0, None,
                    ).unwrap(),
                ];
                let emission = lighting.sample_rectangle_emission(0.25, 0.75, 0.25, 0.5).unwrap();
                let light_vertices = [Vertex::light(emission, 550.0)];
                let connected = connect_s1(
                    &scene, &lighting, &physical, cx, None, &settings,
                    BidirectionalStrategySet::CameraConnected, &light_vertices,
                    &camera_vertices, 2, 550.0, [0.25, 0.5, 0.25, 0.75],
                ).unwrap().expect("the receiver and sampled emitter share their original glass");
                assert!(connected > 0.0);
                if let Some(previous) = expected {
                    assert_eq!(connected.to_bits(), previous,
                        "moving an unused host boundary cannot change the reflected connection");
                } else {
                    expected = Some(connected.to_bits());
                }
            }
        });
    }

    fn closed_smooth_slab(z_bottom: f64, z_top: f64) -> TriMesh {
        let lo = -2.0;
        let hi = 2.0;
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
    fn g1_embedded_camera_and_light_endpoints_retain_host_absorption() {
        with_test_cx(|cx| {
            let (mut scene, _, _) = direct_emitter_scene(true);
            scene.primitives.push(Primitive {
                shape: Shape::Mesh(closed_smooth_slab(-3.0, 3.0)),
                material: Material::Dielectric {
                    glass: DielectricGlass::new(
                        CauchyIor::try_constant(1.5).unwrap(),
                        BeerLambertAbsorption::try_constant(0.4).unwrap(),
                        GlassProvenance::Custom,
                    ),
                    surface: DielectricSurface::SMOOTH,
                },
                emission: None,
            });
            let lighting = validate_scene(&scene, cx, None).unwrap();
            let initial = lighting
                .initial_media
                .stack(&scene, cx, scene.camera.eye, None)
                .unwrap();
            let physical = PhysicalCamera::try_legacy_compatible(
                scene.camera.eye,
                scene.camera.forward,
                scene.camera.up,
                scene.camera.half_tan,
                2.0,
                Aperture::try_circular(0.0).unwrap(),
            )
            .unwrap();
            let settings = Settings {
                width: 1,
                height: 1,
                spp: 1,
                max_depth: 1,
                sampler: Sampler::Iid,
                strategy: DirectStrategy::Mis,
                seed: 0x484f_5354,
            };
            let paths = generate_camera_subpaths(
                &scene,
                None,
                None,
                cx,
                &settings,
                &physical,
                Ray {
                    origin: scene.camera.eye,
                    dir: scene.camera.forward,
                },
                None,
                550.0,
                0,
                0,
                None,
                initial,
            )
            .unwrap();
            assert_eq!(paths.len(), 1);
            let vertices = &paths[0].vertices;
            // Since e97bf69fb9 (bidirectional semantics 10) an emitting surface stays a
            // scattering vertex: the camera walk leaves the white Lambertian source through its
            // BSDF and stops at the closed slab's wall, at the walk's max_depth + 2 vertex cap.
            // Before, the walk ended at the source. Vertex 1 is still that source hit.
            assert_eq!(vertices.len(), settings.max_depth as usize + 2);
            assert_eq!(
                vertices[0]
                    .medium_toward(scene.camera.forward)
                    .unwrap()
                    .boundary_primitive,
                1
            );
            assert!((vertices[1].beta - det::exp(-0.8)).abs() < 2.0e-14);
            let connection =
                segment_transmittance(&scene, None, cx, None, &vertices[1], &vertices[0], 550.0)
                    .unwrap();
            assert!(
                (connection - det::exp(-0.8)).abs() < 2.0e-14,
                "enclosing wall beyond the camera is not an occluder"
            );
            let light =
                generate_light_subpath(&scene, &lighting, cx, &settings, None, 550.0, 0, 0, None)
                    .unwrap();
            assert_eq!(light[0].positive_medium.unwrap().boundary_primitive, 1);
            assert_eq!(light[0].negative_medium.unwrap().boundary_primitive, 1);
        });
    }

    #[test]
    fn g0_camera_connection_visibility_stops_at_its_finite_endpoint() {
        with_test_cx(|cx| {
            for (occluder_z, expected_visible) in [(2.5, true), (1.0, false)] {
                let (mut scene, _, _) = direct_emitter_scene(true);
                scene.primitives.push(Primitive {
                    shape: Shape::Mesh(emitter_quad(occluder_z)),
                    material: Material::Lambertian {
                        reflectance: lift_rgb([0.0; 3]),
                    },
                    emission: None,
                });
                let from = Vertex::camera(Point3::new(0.0, 0.0, 0.2));
                let to = Vertex::camera(scene.camera.eye);
                let transmission =
                    segment_transmittance(&scene, None, cx, None, &from, &to, 550.0).unwrap();
                assert_eq!(transmission, if expected_visible { 1.0 } else { 0.0 });
            }
        });
    }

    fn instanced_smooth_slab(z_bottom: f64, z_top: f64) -> Shape {
        let identity = hash_domain(
            "org.frankensim.fs-render.bdpt-test.parallel-slab",
            b"primary-specular-prefix",
        );
        Shape::Instance(
            GeometryInstance::try_new(
                1,
                identity,
                SharedGeometry::mesh(closed_smooth_slab(z_bottom, z_top)),
                RigidTransform::identity(),
            )
            .unwrap(),
        )
    }

    #[test]
    fn diffuse_reflection_bdpt_preserves_both_transport_weights_and_densities() {
        let normal = Vec3::new(3.162_277_7e-4, -2.0e-5, -1.0);
        let normal = normal.scale(1.0 / normal.norm());
        let wo = Vec3::new(0.6, 0.0, -0.8);
        let (mut scene, _, _) = direct_emitter_scene(true);
        scene.primitives[0].material = Material::SpectralDiffuse {
            reflectance: crate::spectral::SpectralReflectance::constant(0.65).unwrap(),
        };
        scene.primitives[0].emission = None;
        scene.lights.clear();
        let vertex = Vertex {
            kind: VertexKind::Surface { primitive_index: 0 },
            point: Point3::new(0.0, 0.0, 0.0),
            geometric_normal: Some(normal),
            boundary_origin: None,
            brushed_frame: None,
            wo: Some(wo),
            beta: 1.0,
            pdf_fwd: 1.0,
            pdf_rev: 0.0,
            delta: false,
            positive_medium: None,
            negative_medium: None,
        };
        for mode in [TransportMode::Radiance, TransportMode::Importance] {
            for random in [
                [0.5, 0.25, 0.23, 0.71],
                [1.0 - 1.0e-6, 0.25, 0.23, 0.71],
                [1.0 - 1.0e-6, 0.75, 0.23, 0.71],
            ] {
                let sample = sample_surface(&scene, &vertex, 550.0, mode, random)
                    .unwrap()
                    .unwrap();
                assert!((sample.direction.norm() - 1.0).abs() < 2.0e-13);
                assert!(normal.dot(sample.direction) > 0.0);
                assert!((sample.weight - 0.65).abs() < 5.0e-12);
                assert!(
                    (sample.pdf_fwd_solid_angle - normal.dot(sample.direction) / PI).abs()
                        < 2.0e-14
                );
                assert!((sample.pdf_rev_solid_angle - normal.dot(wo) / PI).abs() < 2.0e-14);
                let reverse =
                    surface_pdf_solid_angle(&scene, &vertex, sample.direction, wo, 550.0).unwrap();
                assert_eq!(sample.pdf_rev_solid_angle, reverse);
                assert!(!sample.delta);
            }
        }
    }

    #[test]
    fn coated_diffuse_bdpt_preserves_host_and_both_proposal_measures() {
        use crate::coated_diffuse::SmoothDiffuseCoating;
        use crate::dielectric::GlassProvenance;
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let wo = Vec3::new((1.0_f64 - 0.4 * 0.4).sqrt(), 0.0, 0.4);
        let reflectance = crate::spectral::SpectralReflectance::table(
            &[(380.0, 0.2), (780.0, 0.8)],
        ).unwrap();
        let (mut scene, _, _) = direct_emitter_scene(true);
        scene.primitives[0].emission = None;
        scene.lights.clear();
        for eta in [1.0, 1.4] {
            let coating = SmoothDiffuseCoating::try_new(eta, 1.5 * eta).unwrap();
            scene.primitives[0].material = Material::CoatedDiffuse { coating, reflectance };
            let glass = DielectricGlass::new(CauchyIor::try_constant(eta).unwrap(),
                BeerLambertAbsorption::CLEAR, GlassProvenance::Custom);
            let medium = Some(MediumEntry { boundary_primitive: 0, glass: &glass });
            let vertex = Vertex {
                kind: VertexKind::Surface { primitive_index: 0 },
                point: Point3::new(0.0, 0.0, 0.0),
                geometric_normal: Some(normal), boundary_origin: None, brushed_frame: None,
                wo: Some(wo), beta: 1.0, pdf_fwd: 1.0, pdf_rev: 0.0, delta: false,
                positive_medium: medium, negative_medium: medium,
            };
            assert!(vertex.is_connectible(&scene));
            let mass = coating.branch_probabilities(normal.dot(wo)).unwrap();
            let mirror_draw = if mass[0] <= mass[1] {
                0.5 * mass[0]
            } else { mass[1] + 0.5 * mass[0] };
            let diffuse_draw = if mass[0] <= mass[1] {
                mass[0] + 0.5 * mass[1]
            } else { 0.5 * mass[1] };
            for mode in [TransportMode::Radiance, TransportMode::Importance] {
                for (draw, delta) in [(mirror_draw, true), (diffuse_draw, false)] {
                    let sample = sample_surface(&scene, &vertex, 550.0, mode, [draw, 0.37, 0.1, 0.2])
                        .unwrap().unwrap();
                    assert_eq!(sample.delta, delta);
                    assert_eq!(sample.event, None);
                    assert!(normal.dot(sample.direction) > 0.0);
                    if delta {
                        let native = fresnel_dielectric(normal.dot(wo), eta, 1.5 * eta).unwrap();
                        assert!((sample.weight * mass[0] - native.reflectance).abs() < 2e-14);
                        assert_eq!(sample.pdf_fwd_solid_angle, 0.0);
                        assert_eq!(sample.pdf_rev_solid_angle, 0.0);
                    } else {
                        let value = surface_scattering(
                            &scene, &vertex, wo, sample.direction, 550.0, mode,
                        ).unwrap();
                        let expected = coating.diffuse_brdf(
                            normal.dot(wo), normal.dot(sample.direction), reflectance.at(550.0).unwrap(),
                        ).unwrap();
                        assert!((value - expected).abs() < 2e-13);
                        assert!((sample.weight * sample.pdf_fwd_solid_angle
                            - value * normal.dot(sample.direction)).abs() < 2e-13);
                        assert_eq!(sample.pdf_rev_solid_angle, surface_pdf_solid_angle(
                            &scene, &vertex, sample.direction, wo, 550.0,
                        ).unwrap());
                    }
                }
            }
            if eta != 1.0 {
                let wrong_medium = Vertex { positive_medium: None, negative_medium: None, ..vertex };
                assert!(sample_surface(
                    &scene, &wrong_medium, 550.0, TransportMode::Radiance, [diffuse_draw, 0.3, 0.1, 0.2],
                ).is_err());
            }
        }
    }

    #[test]
    fn smooth_conductor_bdpt_preserves_host_fresnel_and_discrete_measure() {
        use crate::conductor::{ConductorDataStatus, ConductorIorSample, ConductorSource};
        use crate::dielectric::GlassProvenance;
        let source = ConductorSource::try_new(
            hash_domain("org.frankensim.test.mirror-bdpt", b"synthetic-metal"),
            ConductorDataStatus::Representative,
        ).unwrap();
        let optics = ConductorOptics::try_new(core::array::from_fn(|i|
            ConductorIorSample::try_new(380.0 + 50.0 * i as f64, 2.0, 3.0).unwrap()), source).unwrap();
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let (mut scene, _, _) = direct_emitter_scene(true);
        scene.primitives[0].material = Material::Conductor { optics, surface: ConductorSurface::SMOOTH };
        scene.primitives[0].emission = None;
        for eta in [1.0_f64, 1.5] {
            let glass = DielectricGlass::new(CauchyIor::try_constant(eta).unwrap(),
                BeerLambertAbsorption::CLEAR, GlassProvenance::Custom);
            let medium = Some(MediumEntry { boundary_primitive: 0, glass: &glass });
            let vertex = Vertex {
                kind: VertexKind::Surface { primitive_index: 0 }, point: Point3::new(0.0, 0.0, 0.0),
                boundary_origin: None,
                brushed_frame: None,
                geometric_normal: Some(normal), wo: Some(normal), beta: 1.0, pdf_fwd: 1.0,
                pdf_rev: 0.0, delta: false, positive_medium: medium, negative_medium: medium,
            };
            // Independent normal-incidence conductor Fresnel, absolute n/k.
            let expected = ((eta - 2.0) * (eta - 2.0) + 9.0)
                / ((eta + 2.0) * (eta + 2.0) + 9.0);
            assert!(!vertex.is_connectible(&scene));
            for mode in [TransportMode::Radiance, TransportMode::Importance] {
                let sampled = sample_surface(&scene, &vertex, 550.0, mode, [0.3; 4]).unwrap().unwrap();
                assert_eq!(sampled.direction, normal);
                assert!((sampled.weight - expected).abs() < 2.0e-15);
                assert!(sampled.delta);
                assert_eq!(sampled.pdf_fwd_solid_angle, 0.0);
                assert_eq!(sampled.pdf_rev_solid_angle, 0.0);
                assert_eq!(sampled.event, None); // the incident host is retained
                assert_eq!(surface_scattering(&scene, &vertex, normal, normal, 550.0, mode).unwrap(), 0.0);
                assert_eq!(surface_pdf_solid_angle(&scene, &vertex, normal, normal, 550.0).unwrap(), 0.0);
            }
        }
    }

    #[test]
    fn g1_absorbing_bsdf_preserves_importance_and_forced_split_power() {
        use crate::conductor::{CauchyCoatingLayer, CoherentPeriodicCoating,
            ConductorDataStatus, ConductorSource};
        use crate::dielectric::{DielectricCoating, GlassProvenance};
        let source = ConductorSource::try_new(
            hash_domain("org.frankensim.test.absorbing-bdpt", b"synthetic-passive-film"),
            ConductorDataStatus::Representative,
        ).unwrap();
        let coating = DielectricCoating::try_new(CoherentPeriodicCoating::try_new(
            &[CauchyCoatingLayer::try_new(CauchyIor::try_constant(1.7).unwrap(),
                0.22, 73.0e-9).unwrap()], 1, source,
        ).unwrap()).unwrap();
        let glass = DielectricGlass::new(CauchyIor::try_constant(1.5).unwrap(),
            BeerLambertAbsorption::CLEAR, GlassProvenance::Custom);
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let mut vertex = Vertex {
            kind: VertexKind::Surface { primitive_index: 0 },
            boundary_origin: None,
            brushed_frame: None,
            point: Point3::new(0.0, 0.0, 0.0), geometric_normal: Some(normal), wo: Some(normal),
            beta: 1.0, pdf_fwd: 1.0, pdf_rev: 0.0, delta: true, positive_medium: None,
            negative_medium: Some(MediumEntry { boundary_primitive: 0, glass: &glass }),
        };
        let mut scene = Scene {
            primitives: vec![Primitive {
                shape: Shape::Mesh(closed_smooth_slab(-0.2, 0.0)),
                material: Material::Dielectric { glass, surface: DielectricSurface::SMOOTH },
                emission: None,
            }], lights: Vec::new(), environment: None,
            camera: Camera { eye: Point3::new(0.0, 0.0, 1.0), forward: normal.scale(-1.0),
                up: Vec3::new(0.0, 1.0, 0.0), half_tan: 0.0 },
        };
        // Independent single-film Airy powers at 550 nm and normal incidence.
        let (r, t) = (0.1083666104871264, 0.6299495843544911);
        for rough in [false, true] {
            let surface = (if rough { DielectricSurface::try_rough(0.2).unwrap() }
                else { DielectricSurface::SMOOTH }).with_coating(coating);
            vertex.delta = !rough;
            scene.primitives[0].material = Material::Dielectric { glass, surface };
            for (u, event, power) in [(0.0, DielectricEvent::Reflection, r),
                (0.999, DielectricEvent::Transmission, t)] {
                for (mode, transport) in [(TransportMode::Radiance,
                    if event == DielectricEvent::Transmission { 1.0 / 2.25 } else { 1.0 }),
                    (TransportMode::Importance, 1.0)] {
                    let actual = sample_surface(&scene, &vertex, 550.0, mode, [0.0, 0.0, u, 0.0])
                        .unwrap().unwrap();
                    assert_eq!(actual.event, Some(event));
                    assert!((actual.weight - (r + t) * transport).abs() < 2.0e-12);
                    assert_eq!(actual.delta, !rough);
                    if rough {
                        assert!(actual.pdf_fwd_solid_angle > 0.0 && actual.pdf_rev_solid_angle > 0.0);
                    } else {
                        let split = split_smooth_dielectric_surface(&scene, &vertex, 550.0, mode, event)
                            .unwrap().unwrap();
                        assert!((split.weight - power * transport).abs() < 2.0e-12);
                    }
                }
            }
        }
    }

    #[test]
    fn g0_first_smooth_camera_boundary_enumerates_both_fresnel_terms() {
        with_test_cx(|cx| {
            let glass = DielectricGlass::representative_borosilicate();
            let scene = Scene {
                primitives: vec![Primitive {
                    shape: Shape::Mesh(closed_smooth_slab(0.0, 0.2)),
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
                    half_tan: 0.2,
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
            let settings = Settings {
                width: 1,
                height: 1,
                spp: 1,
                max_depth: 1,
                sampler: Sampler::Iid,
                strategy: DirectStrategy::Mis,
                seed: 0x4652_4553,
            };
            let wavelength_nm = 550.0;
            let paths = generate_camera_subpaths(
                &scene,
                None,
                None,
                cx,
                &settings,
                &physical,
                Ray {
                    origin: scene.camera.eye,
                    dir: scene.camera.forward,
                },
                None,
                wavelength_nm,
                0,
                0,
                None,
                MediumStack::new(),
            )
            .unwrap();
            assert_eq!(paths.len(), 2);
            let reflected = paths
                .iter()
                .find_map(|path| path.escape.as_ref())
                .expect("reflection escapes back into ambient");
            let transmitted = paths
                .iter()
                .find(|path| path.vertices.len() == 3)
                .expect("transmission reaches the second slab face");

            let eta = glass.ior().eval(wavelength_nm).unwrap();
            let fresnel = fresnel_dielectric(1.0, 1.0, eta).unwrap();
            assert!((reflected.beta - fresnel.reflectance).abs() <= 8.0 * f64::EPSILON);
            let attenuation = glass
                .absorption()
                .transmittance(wavelength_nm, 0.2)
                .unwrap();
            let eta_ratio = 1.0 / eta;
            let expected_transmission =
                (1.0 - fresnel.reflectance) * eta_ratio * eta_ratio * attenuation;
            let transmitted_beta = transmitted.vertices[2].beta;
            assert!(
                (transmitted_beta - expected_transmission).abs()
                    <= 32.0 * f64::EPSILON * expected_transmission.abs().max(1.0)
            );
        });
    }

    #[test]
    fn g0_density_conversion_obeys_area_jacobian() {
        let source = Vertex::camera(Point3::new(0.0, 0.0, 0.0));
        let mut target = Vertex::camera(Point3::new(0.0, 0.0, 2.0));
        target.geometric_normal = Some(Vec3::new(0.0, 0.0, -1.0));
        assert_eq!(
            convert_density(&source, 4.0, &target).to_bits(),
            1.0_f64.to_bits()
        );
    }

    #[test]
    fn g0_all_strategy_power_weights_close_on_one_constructed_path() {
        let white = lift_rgb([1.0, 1.0, 1.0]);
        let emission = (white, 2.0);
        let camera_eye = Point3::new(2.0, 0.0, 1.0);
        let camera_forward = Vec3::new(
            -core::f64::consts::FRAC_1_SQRT_2,
            0.0,
            -core::f64::consts::FRAC_1_SQRT_2,
        );
        let scene = Scene {
            primitives: vec![
                Primitive {
                    shape: Shape::Mesh(emitter_quad(0.0)),
                    material: Material::Lambertian { reflectance: white },
                    emission: Some(emission),
                },
                Primitive {
                    shape: Shape::Mesh(emitter_quad(1.0)),
                    material: Material::Lambertian { reflectance: white },
                    emission: None,
                },
                Primitive {
                    shape: Shape::Mesh(emitter_quad(0.0)),
                    material: Material::Lambertian { reflectance: white },
                    emission: None,
                },
            ],
            lights: vec![RectLight {
                corner: Point3::new(-1.0, -1.0, 0.0),
                edge_u: Vec3::new(2.0, 0.0, 0.0),
                edge_v: Vec3::new(0.0, 2.0, 0.0),
                prim: 0,
                emission,
            }],
            environment: None,
            camera: Camera {
                eye: camera_eye,
                forward: camera_forward,
                up: Vec3::new(0.0, 1.0, 0.0),
                half_tan: 1.0,
            },
        };
        let lighting = AdmittedLighting::try_new(&scene.lights, None).unwrap();
        let camera = PhysicalCamera::try_legacy_compatible(
            camera_eye,
            camera_forward,
            Vec3::new(0.0, 1.0, 0.0),
            1.0,
            2.0,
            Aperture::try_circular(0.0).unwrap(),
        )
        .unwrap();
        let surface = |primitive_index, point, normal| Vertex {
            kind: VertexKind::Surface { primitive_index },
            boundary_origin: None,
            brushed_frame: None,
            point,
            geometric_normal: Some(normal),
            wo: Some(normal),
            beta: 1.0,
            pdf_fwd: 0.0,
            pdf_rev: 0.0,
            delta: false,
            positive_medium: None,
            negative_medium: None,
        };
        // Light x0 -> lower-facing diffuse x1 -> upper-facing diffuse x2 -> camera x3.
        // Both incident and outgoing directions occupy the same hemisphere at
        // each diffuse vertex, so every crossover strategy has nonzero support.
        let x0_surface = surface(0, Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
        let x1 = surface(1, Point3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 0.0, -1.0));
        let x2 = surface(2, Point3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
        let x3 = Vertex::camera(camera_eye);
        let light_sample = crate::lighting::RectEmissionSample {
            light_index: 0,
            primitive_index: 0,
            point: x0_surface.point,
            normal: x0_surface.geometric_normal.unwrap(),
            direction: Vec3::new(0.0, 0.0, 1.0),
            emission,
            pdf_position_area: 0.25,
            pdf_direction_solid_angle: 1.0 / (2.0 * PI),
        };
        let x0_light = Vertex::light(light_sample, 550.0);
        let mut light_vertices = vec![x0_light, x1, x2];
        let mut camera_vertices = vec![x3, x2, x1, x0_surface];
        let wavelength_nm = 550.0;

        light_vertices[0].pdf_fwd = pdf_light_origin(&lighting, &x0_light, &x1);
        light_vertices[1].pdf_fwd = vertex_pdf(
            &scene,
            &lighting,
            &camera,
            &x0_light,
            None,
            &x1,
            wavelength_nm,
            1,
            1,
        )
        .unwrap();
        light_vertices[2].pdf_fwd = vertex_pdf(
            &scene,
            &lighting,
            &camera,
            &x1,
            Some(&x0_light),
            &x2,
            wavelength_nm,
            1,
            1,
        )
        .unwrap();
        light_vertices[0].pdf_rev = vertex_pdf(
            &scene,
            &lighting,
            &camera,
            &x1,
            Some(&x2),
            &x0_light,
            wavelength_nm,
            1,
            1,
        )
        .unwrap();

        camera_vertices[1].pdf_fwd = vertex_pdf(
            &scene,
            &lighting,
            &camera,
            &x3,
            None,
            &x2,
            wavelength_nm,
            1,
            1,
        )
        .unwrap();
        camera_vertices[2].pdf_fwd = vertex_pdf(
            &scene,
            &lighting,
            &camera,
            &x2,
            Some(&x3),
            &x1,
            wavelength_nm,
            1,
            1,
        )
        .unwrap();
        camera_vertices[3].pdf_fwd = vertex_pdf(
            &scene,
            &lighting,
            &camera,
            &x1,
            Some(&x2),
            &x0_surface,
            wavelength_nm,
            1,
            1,
        )
        .unwrap();
        camera_vertices[0].pdf_rev = vertex_pdf(
            &scene,
            &lighting,
            &camera,
            &x2,
            Some(&x1),
            &x3,
            wavelength_nm,
            1,
            1,
        )
        .unwrap();
        camera_vertices[1].pdf_rev = vertex_pdf(
            &scene,
            &lighting,
            &camera,
            &x1,
            Some(&x0_surface),
            &x2,
            wavelength_nm,
            1,
            1,
        )
        .unwrap();
        for density in light_vertices
            .iter()
            .chain(&camera_vertices)
            .flat_map(|vertex| [vertex.pdf_fwd, vertex.pdf_rev])
            .filter(|density| *density != 0.0)
        {
            assert!(density.is_finite() && density > 0.0);
        }

        let weights = |corrupt_strategy: Option<usize>| {
            (0..=3)
                .map(|s| {
                    let t = 4 - s;
                    let light = light_vertices.clone();
                    let mut camera_path = camera_vertices.clone();
                    if corrupt_strategy == Some(s) {
                        camera_path[1].pdf_fwd *= 4.0;
                    }
                    let sampled = if s == 1 {
                        Some(x0_light)
                    } else if t == 1 {
                        Some(x3)
                    } else {
                        None
                    };
                    finite_mis_weight(
                        &scene,
                        &lighting,
                        &camera,
                        &light[..s],
                        &camera_path[..t],
                        sampled,
                        s,
                        t,
                        wavelength_nm,
                        1,
                        1,
                        BidirectionalStrategySet::Complete,
                    )
                    .unwrap()
                })
                .collect::<Vec<_>>()
        };
        let valid = weights(None);
        let densities = [
            camera_vertices[1].pdf_fwd * camera_vertices[2].pdf_fwd * camera_vertices[3].pdf_fwd,
            light_vertices[0].pdf_fwd * camera_vertices[1].pdf_fwd * camera_vertices[2].pdf_fwd,
            light_vertices[0].pdf_fwd * light_vertices[1].pdf_fwd * camera_vertices[1].pdf_fwd,
            light_vertices[0].pdf_fwd * light_vertices[1].pdf_fwd * light_vertices[2].pdf_fwd,
        ];
        let density_square_sum = densities
            .iter()
            .map(|density| density * density)
            .sum::<f64>();
        let expected = densities.map(|density| density * density / density_square_sum);
        assert!(
            valid
                .iter()
                .all(|weight| weight.is_finite() && *weight > 0.0)
        );
        let valid_sum = valid.iter().sum::<f64>();
        assert!(
            (valid_sum - 1.0).abs() <= 64.0 * f64::EPSILON,
            "strategy weights {valid:?} sum to {valid_sum:.17e}; densities={densities:?} expected={expected:?}"
        );

        // A sum-only test is useful only if inconsistent cached densities make
        // it fail. Corrupt one strategy's camera density without changing the
        // others and prove this oracle notices the disagreement.
        let corrupted = weights(Some(0));
        assert!((corrupted.iter().sum::<f64>() - 1.0).abs() > 1.0e-6);
    }

    #[test]
    fn g5_full_path_qmc_is_replayable_and_domain_separated() {
        let settings = Settings {
            width: 1,
            height: 1,
            spp: 16,
            max_depth: 1,
            sampler: Sampler::OwenSobolFullPath,
            strategy: DirectStrategy::Mis,
            seed: 0x514d_4342,
        };
        let sobol = path_sobol(settings.sampler).unwrap();
        let draw = |domain| SubpathRng::new(&settings, 7, 5, domain, Some(&sobol)).next4();
        assert_eq!(draw(CAMERA_WALK_DOMAIN), draw(CAMERA_WALK_DOMAIN));
        assert_ne!(draw(CAMERA_WALK_DOMAIN), draw(LIGHT_WALK_DOMAIN));
        assert_ne!(draw(LIGHT_WALK_DOMAIN), draw(CONNECTION_DOMAIN));
    }

    #[test]
    fn g0_medium_identity_is_not_only_an_ior_comparison() {
        let glass = DielectricGlass::representative_borosilicate();
        let left = MediumEntry {
            boundary_primitive: 3,
            glass: &glass,
        };
        let right = MediumEntry {
            boundary_primitive: 4,
            glass: &glass,
        };
        assert!(!same_medium(Some(left), Some(right)));
        assert!(same_medium(Some(left), Some(left)));
    }

    #[test]
    fn g0_two_sided_emitter_launches_share_the_emissive_hit_radiance() {
        let emission = (LiftedSpectrum { c: [0.7, 0.6, 0.5] }, 3.0);
        let light = RectLight {
            corner: Point3::new(-0.5, -0.5, 1.0),
            edge_u: Vec3::new(1.0, 0.0, 0.0),
            edge_v: Vec3::new(0.0, 1.0, 0.0),
            prim: 0,
            emission,
        };
        let lights = [light];
        let admitted = AdmittedLighting::try_new(&lights, None).unwrap();
        let front = admitted
            .sample_rectangle_emission(0.3, 0.4, 0.125, 0.7)
            .unwrap();
        let back = admitted
            .sample_rectangle_emission(0.3, 0.4, 0.625, 0.7)
            .unwrap();
        assert!(front.normal.dot(front.direction) > 0.0);
        assert!(back.normal.dot(back.direction) < 0.0);

        let scene = Scene {
            primitives: Vec::new(),
            lights: Vec::new(),
            environment: None,
            camera: Camera {
                eye: Point3::new(0.0, 0.0, 0.0),
                forward: Vec3::new(0.0, 0.0, 1.0),
                up: Vec3::new(0.0, 1.0, 0.0),
                half_tan: 1.0,
            },
        };
        let wavelength_nm = 550.0;
        let front_radiance =
            Vertex::light(front, wavelength_nm).emitted_radiance(&scene, wavelength_nm);
        let back_radiance =
            Vertex::light(back, wavelength_nm).emitted_radiance(&scene, wavelength_nm);
        let hit_radiance = emission.0.eval(wavelength_nm) * emission.1;
        assert_eq!(front_radiance.to_bits(), hit_radiance.to_bits());
        assert_eq!(back_radiance.to_bits(), hit_radiance.to_bits());
    }

    #[test]
    fn g5_splat_publication_is_independent_of_worker_arrival_order() {
        let records = [
            SplatRecord {
                target_pixel: 1,
                sample: 0,
                wavelength_lane: 2,
                strategy_s: 3,
                xyz: [1.0e16, 2.0, 3.0],
            },
            SplatRecord {
                target_pixel: 1,
                sample: 0,
                wavelength_lane: 0,
                strategy_s: 3,
                xyz: [-1.0e16, 5.0, 7.0],
            },
            SplatRecord {
                target_pixel: 1,
                sample: 0,
                wavelength_lane: 1,
                strategy_s: 3,
                xyz: [1.0, 11.0, 13.0],
            },
        ];
        let mut forward = Film::new(2, 1);
        let mut reverse = Film::new(2, 1);
        let mut forward_records = records.to_vec();
        let mut reverse_records = records.into_iter().rev().collect();
        publish_source_splats(&mut forward, &mut forward_records);
        publish_source_splats(&mut reverse, &mut reverse_records);
        assert_eq!(forward.xyz, reverse.xyz);
        assert_eq!(forward.xyz[1][0].to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn g0_t1_global_sample_count_closes_two_strategy_mis() {
        let width = 4;
        let height = 2;
        let light_tracing_samples =
            strategy_sample_multiplicity(1, width, height, BidirectionalStrategySet::Complete)
                .unwrap();
        assert_eq!(light_tracing_samples, 8.0);
        assert_eq!(
            strategy_sample_multiplicity(2, width, height, BidirectionalStrategySet::Complete,)
                .unwrap(),
            1.0
        );

        // For equal path densities, the power heuristic squares the complete
        // sample-count-weighted density ratio. This also proves the two
        // directional ratios close to one rather than merely checking a sum
        // that could hide a strategy permutation.
        let t2_over_t1 = ratio_with_sample_multiplicity(
            1.0,
            2,
            1,
            width,
            height,
            BidirectionalStrategySet::Complete,
        )
        .unwrap();
        let t1_over_t2 = ratio_with_sample_multiplicity(
            1.0,
            1,
            2,
            width,
            height,
            BidirectionalStrategySet::Complete,
        )
        .unwrap();
        assert_eq!(t2_over_t1, 1.0 / 8.0);
        assert_eq!(t1_over_t2, 8.0);
        let t1_weight = 1.0 / (1.0 + t2_over_t1 * t2_over_t1);
        let t2_weight = 1.0 / (1.0 + t1_over_t2 * t1_over_t2);
        assert!((t1_weight - 64.0 / 65.0).abs() <= f64::EPSILON);
        assert!((t2_weight - 1.0 / 65.0).abs() <= f64::EPSILON);
        assert!((t1_weight + t2_weight - 1.0).abs() <= f64::EPSILON);
        assert!(
            strategy_sample_multiplicity(1, 0, height, BidirectionalStrategySet::Complete).is_err()
        );
    }

    #[test]
    fn g0_primary_slab_power_weights_close_and_reject_invalid_density() {
        let (nee, camera) = primary_slab_power_weights(0.7, 0.4, 0.81).unwrap();
        let camera_pdf = 0.4 * 0.81;
        assert!((nee + camera - 1.0).abs() <= 8.0 * f64::EPSILON);
        assert_eq!(
            nee.to_bits(),
            crate::power_heuristic(1, 0.7, 1, camera_pdf).to_bits()
        );
        assert_eq!(
            camera.to_bits(),
            crate::power_heuristic(1, camera_pdf, 1, 0.7).to_bits()
        );
        assert!(primary_slab_power_weights(0.0, 0.4, 0.81).is_err());
        assert!(primary_slab_power_weights(0.7, 0.4, 1.01).is_err());
    }

    #[test]
    fn g2_primary_specular_prefix_connects_rectangle_through_parallel_slab() {
        with_test_cx(|cx| {
            let white = lift_rgb([1.0, 1.0, 1.0]);
            let glass = DielectricGlass::new(
                CauchyIor::try_constant(1.5).unwrap(),
                BeerLambertAbsorption::try_constant(0.0).unwrap(),
                GlassProvenance::Custom,
            );
            let light_emission = (white, 2.0);
            let scene = Scene {
                primitives: vec![
                    Primitive {
                        shape: Shape::Mesh(emitter_quad(-1.0)),
                        material: Material::Lambertian { reflectance: white },
                        emission: None,
                    },
                    Primitive {
                        shape: instanced_smooth_slab(0.0, 0.2),
                        material: Material::Dielectric {
                            glass,
                            surface: DielectricSurface::SMOOTH,
                        },
                        emission: None,
                    },
                    Primitive {
                        shape: Shape::Mesh(emitter_quad(2.0)),
                        material: Material::Lambertian { reflectance: white },
                        emission: Some(light_emission),
                    },
                ],
                lights: vec![RectLight {
                    corner: Point3::new(-1.0, -1.0, 2.0),
                    edge_u: Vec3::new(2.0, 0.0, 0.0),
                    edge_v: Vec3::new(0.0, 2.0, 0.0),
                    prim: 2,
                    emission: light_emission,
                }],
                environment: None,
                camera: Camera {
                    eye: Point3::new(0.0, 0.0, 3.0),
                    forward: Vec3::new(0.0, 0.0, -1.0),
                    up: Vec3::new(0.0, 1.0, 0.0),
                    half_tan: 0.2,
                },
            };
            let lighting =
                SceneLighting::from(AdmittedLighting::try_new(&scene.lights, None).unwrap());
            let camera = PhysicalCamera::try_legacy_compatible(
                scene.camera.eye,
                scene.camera.forward,
                scene.camera.up,
                scene.camera.half_tan,
                2.0,
                Aperture::try_circular(0.0).unwrap(),
            )
            .unwrap();
            let surface_vertex = |primitive_index, point, normal, delta| Vertex {
                kind: VertexKind::Surface { primitive_index },
                boundary_origin: None,
                brushed_frame: None,
                point,
                geometric_normal: Some(normal),
                wo: None,
                beta: 1.0,
                pdf_fwd: 1.0,
                pdf_rev: 0.0,
                delta,
                positive_medium: None,
                negative_medium: None,
            };
            let camera_vertices = vec![
                Vertex::camera(scene.camera.eye),
                surface_vertex(
                    1,
                    Point3::new(0.0, 0.0, 0.2),
                    Vec3::new(0.0, 0.0, 1.0),
                    true,
                ),
                surface_vertex(
                    1,
                    Point3::new(0.0, 0.0, 0.0),
                    Vec3::new(0.0, 0.0, -1.0),
                    true,
                ),
                surface_vertex(
                    0,
                    Point3::new(0.0, 0.0, -1.0),
                    Vec3::new(0.0, 0.0, 1.0),
                    false,
                ),
            ];
            let settings = Settings {
                width: 1,
                height: 1,
                spp: 1,
                max_depth: 5,
                sampler: Sampler::Iid,
                strategy: DirectStrategy::Mis,
                seed: 0x534c_4142,
            };
            let contribution = connect_s1(
                &scene,
                &lighting,
                &camera,
                cx,
                None,
                &settings,
                BidirectionalStrategySet::CameraConnected,
                &[],
                &camera_vertices,
                camera_vertices.len(),
                550.0,
                [0.5; 4],
            )
            .unwrap()
            .expect("the analytic slab proposal must carry finite energy");
            assert!(contribution.is_finite() && contribution > 0.0);
        });
    }

    #[test]
    fn g0_camera_connected_strategy_set_removes_t1_from_sampling_and_mis() {
        let width = 4;
        let height = 2;
        assert_eq!(
            strategy_sample_multiplicity(
                1,
                width,
                height,
                BidirectionalStrategySet::CameraConnected,
            )
            .unwrap(),
            0.0
        );
        assert_eq!(
            strategy_sample_multiplicity(
                2,
                width,
                height,
                BidirectionalStrategySet::CameraConnected,
            )
            .unwrap(),
            1.0
        );

        // The omitted alternative has zero multiplicity, so a retained t=2
        // technique carries the full two-technique balance weight for equal
        // path densities. Treating t=1 as the current technique is invalid
        // because the selected strategy set never samples it.
        assert_eq!(
            ratio_with_sample_multiplicity(
                1.0,
                1,
                2,
                width,
                height,
                BidirectionalStrategySet::CameraConnected,
            )
            .unwrap(),
            0.0
        );
        assert!(
            ratio_with_sample_multiplicity(
                1.0,
                2,
                1,
                width,
                height,
                BidirectionalStrategySet::CameraConnected,
            )
            .is_err()
        );
    }

    #[test]
    fn g0_thermal_surface_refuses_before_bidirectional_film_publication() {
        with_test_cx(|cx| {
            let (mut scene, camera, shutter) = direct_emitter_scene(true);
            scene.primitives[0].material = Material::GrayDiffuseThermal {
                surface: crate::thermal_surface::GrayDiffuseThermalSurface::try_new(
                    1800.0,
                    0.4,
                    fs_blake3::ContentHash([40; 32]),
                )
                .unwrap(),
            };
            scene.primitives[0].emission = None;
            scene.lights.clear();
            let settings = Settings {
                width: 1,
                height: 1,
                spp: 1,
                max_depth: 2,
                sampler: Sampler::Iid,
                strategy: DirectStrategy::Mis,
                seed: 40,
            };
            for strategy_set in [
                BidirectionalStrategySet::Complete,
                BidirectionalStrategySet::CameraConnected,
            ] {
                assert!(matches!(
                    render_cinematic_bidirectional_with_strategy_set(
                        &scene,
                        &camera,
                        CutSide::After,
                        cx,
                        &settings,
                        shutter,
                        strategy_set,
                    ),
                    Err(TracerError::ThermalSurfaceUnsupported)
                ));
            }
        });
    }

    #[test]
    fn g2_front_and_back_primary_emitter_hits_have_identical_energy() {
        let settings = Settings {
            width: 1,
            height: 1,
            spp: 4,
            max_depth: 0,
            sampler: Sampler::Iid,
            strategy: DirectStrategy::Mis,
            seed: 17,
        };
        with_test_cx(|cx| {
            let (front_scene, front_camera, front_shutter) = direct_emitter_scene(true);
            let front = render_cinematic_bidirectional(
                &front_scene,
                &front_camera,
                CutSide::After,
                cx,
                &settings,
                front_shutter,
            )
            .unwrap();
            let (back_scene, back_camera, back_shutter) = direct_emitter_scene(false);
            let back = render_cinematic_bidirectional(
                &back_scene,
                &back_camera,
                CutSide::After,
                cx,
                &settings,
                back_shutter,
            )
            .unwrap();
            assert_eq!(front.film.xyz, back.film.xyz);
            assert!(front.film.xyz[0].iter().all(|value| *value > 0.0));
            assert!(front.strategies.nonzero > 0);
        });
    }

    #[test]
    fn g0_primary_emitter_packet_is_the_normalized_four_lane_quadrature() {
        let settings = Settings {
            width: 1,
            height: 1,
            spp: 1,
            max_depth: 0,
            sampler: Sampler::Iid,
            strategy: DirectStrategy::Mis,
            seed: 0x5350_4543,
        };
        with_test_cx(|cx| {
            let (scene, camera, shutter) = direct_emitter_scene(true);
            let rendered = render_cinematic_bidirectional(
                &scene,
                &camera,
                CutSide::After,
                cx,
                &settings,
                shutter,
            )
            .unwrap();
            let key = [
                (settings.seed & 0xffff_ffff) as u32,
                (settings.seed >> 32) as u32,
            ];
            let (_, _, wavelength_sample) =
                pixel_dims(&settings, None, key, 0, 0).expect("one IID pixel sample");
            let hero = LAMBDA_MIN + wavelength_sample * (LAMBDA_MAX - LAMBDA_MIN);
            let wavelengths = hero_wavelength_packet::<PACKET>(hero, LAMBDA_MIN, LAMBDA_MAX);
            let heap_wavelengths = hero_wavelengths(hero, PACKET, LAMBDA_MIN, LAMBDA_MAX);
            assert_eq!(wavelengths.as_slice(), heap_wavelengths.as_slice());
            let (emission, scale) = scene.primitives[0].emission.unwrap();
            let mut expected = [0.0; 3];
            for wavelength_nm in wavelengths {
                add_scaled_xyz(
                    &mut expected,
                    scalar_to_xyz(
                        emission.eval(wavelength_nm) * scale / PACKET as f64,
                        wavelength_nm,
                    ),
                );
            }
            assert_eq!(rendered.film.xyz[0], expected);
            assert_eq!(rendered.strategies.evaluated, PACKET as u64);
            assert_eq!(rendered.strategies.nonzero, PACKET as u64);
        });
    }

    #[test]
    fn emitting_mirror_preserves_additive_source_power_in_camera_connected_bdpt() {
        let settings = Settings { width: 1, height: 1, spp: 4, max_depth: 2,
            sampler: Sampler::Iid, strategy: DirectStrategy::Mis, seed: 0x454d_4954 };
        with_test_cx(|cx| {
            let (mut scene, camera, shutter) = direct_emitter_scene(true);
            let white = lift_rgb([1.0; 3]);
            let optics = ConductorOptics::representative_tungsten();
            scene.primitives[0].material = Material::Conductor {
                optics, surface: ConductorSurface::SMOOTH,
            };
            scene.primitives.push(Primitive {
                shape: Shape::Mesh(emitter_quad(3.0)),
                material: Material::SpectralDiffuse {
                    reflectance: crate::spectral::SpectralReflectance::constant(0.0).unwrap(),
                },
                emission: Some((white, 3.0)),
            });
            scene.lights.push(RectLight {
                corner: Point3::new(-1.0, -1.0, 3.0), edge_u: Vec3::new(2.0, 0.0, 0.0),
                edge_v: Vec3::new(0.0, 2.0, 0.0), prim: 1, emission: (white, 3.0),
            });
            let rendered = render_cinematic_bidirectional_with_strategy_set(
                &scene, &camera, CutSide::After, cx, &settings, shutter,
                BidirectionalStrategySet::CameraConnected,
            ).unwrap();
            let camera_path = render(&scene, cx, &settings).unwrap();
            // The camera sees the first source directly and the second only
            // by ideal reflection. No continuous NEE proposal competes with
            // that mirror event. Both source terms must be counted once.
            let key = [(settings.seed & 0xffff_ffff) as u32, (settings.seed >> 32) as u32];
            let mut expected = [0.0; 3];
            for sample in 0..settings.spp {
                let (jx, jy, ul) = pixel_dims(&settings, None, key, 0, sample).unwrap();
                let ray = legacy_camera_ray(&scene.camera,
                    (2.0 * jx - 1.0) * scene.camera.half_tan,
                    (1.0 - 2.0 * jy) * scene.camera.half_tan);
                let wavelengths = hero_wavelength_packet::<PACKET>(
                    LAMBDA_MIN + ul * (LAMBDA_MAX - LAMBDA_MIN), LAMBDA_MIN, LAMBDA_MAX,
                );
                for wavelength in wavelengths {
                    let radiance = white.eval(wavelength)
                        * (2.0 + 3.0 * optics.fresnel(wavelength, 1.0, -ray.dir.z).unwrap());
                    add_scaled_xyz(&mut expected, scalar_to_xyz(radiance / PACKET as f64, wavelength));
                }
            }
            for channel in 0..3 {
                assert!((rendered.film.xyz[0][channel] - expected[channel]).abs()
                    < 2e-11 * expected[channel]);
                assert!((camera_path.xyz[0][channel] - expected[channel]).abs()
                    < 2e-11 * expected[channel]);
            }
            assert_eq!(rendered.strategies.camera_splats, 0);
        });
    }

    #[test]
    fn light_subpath_continues_through_an_emitting_reflector_with_reciprocal_density() {
        with_test_cx(|cx| {
            let (mut scene, _, _) = direct_emitter_scene(true);
            let optics = ConductorOptics::representative_tungsten();
            scene.primitives[0].material = Material::Conductor {
                optics, surface: ConductorSurface::SMOOTH,
            };
            scene.primitives.push(Primitive {
                shape: Shape::Mesh(emitter_quad(3.0)),
                material: Material::SpectralDiffuse {
                    reflectance: crate::spectral::SpectralReflectance::constant(0.0).unwrap(),
                },
                emission: Some((lift_rgb([1.0; 3]), 3.0)),
            });
            let launch = crate::lighting::RectEmissionSample {
                light_index: 1, primitive_index: 1, point: Point3::new(0.0, 0.0, 3.0),
                normal: Vec3::new(0.0, 0.0, 1.0), direction: Vec3::new(0.0, 0.0, -1.0),
                emission: scene.primitives[1].emission.unwrap(), pdf_position_area: 0.25,
                pdf_direction_solid_angle: 1.0 / (2.0 * PI),
            };
            let settings = Settings { width: 1, height: 1, spp: 1, max_depth: 2,
                sampler: Sampler::Iid, strategy: DirectStrategy::Mis, seed: 73 };
            let mut vertices = vec![Vertex::light(launch, 550.0)];
            let mut rng = SubpathRng::new(&settings, 0, 0, LIGHT_WALK_DOMAIN, None);
            random_walk(&scene, None, None, cx, None, 550.0, TransportMode::Importance,
                Ray { origin: Point3::new(0.0, 0.0, 3.0 - RAY_EPS), dir: launch.direction },
                1.0, launch.pdf_direction_solid_angle, 3, &mut vertices, &mut rng, None,
                MediumStack::new(), launch.point).unwrap();
            assert_eq!(vertices.len(), 3, "the emitting reflector must not truncate the light walk");
            assert!(matches!(vertices[1].kind, VertexKind::Surface { primitive_index: 0 }));
            assert!(matches!(vertices[2].kind, VertexKind::Surface { primitive_index: 1 }));
            assert!(vertices[1].delta);
            assert!((vertices[2].beta - optics.fresnel(550.0, 1.0, 1.0).unwrap()).abs() < 2e-14);
            assert_eq!(vertices[2].pdf_fwd, 0.0, "the mirror has no continuous forward density");
            assert_eq!(vertices[0].pdf_rev, 0.0, "the same mirror has no continuous reverse density");
        });
    }

    #[test]
    fn g0_environment_only_nee_retains_rough_reflection_and_transmission() {
        with_test_cx(|cx| {
            let glass = DielectricGlass::representative_borosilicate();
            let alpha = 0.25;
            let (mut scene, _, _) = direct_emitter_scene(true);
            scene.primitives[0].material = Material::Dielectric {
                glass,
                surface: DielectricSurface::try_rough(alpha).unwrap(),
            };
            scene.primitives[0].emission = None;
            scene.lights.clear();
            scene.environment = Some(
                crate::lighting::EnvironmentMap::try_from_linear_srgb(2, 2, vec![[1.0; 3]; 4], 0.0)
                    .unwrap(),
            );
            let lighting = SceneLighting::from(
                AdmittedLighting::try_new(&[], scene.environment.as_ref()).unwrap(),
            );
            let physical = PhysicalCamera::try_legacy_compatible(
                scene.camera.eye,
                scene.camera.forward,
                scene.camera.up,
                scene.camera.half_tan,
                2.0,
                Aperture::try_circular(0.0).unwrap(),
            )
            .unwrap();
            let settings = Settings {
                width: 1,
                height: 1,
                spp: 32,
                max_depth: 1,
                sampler: Sampler::Iid,
                strategy: DirectStrategy::Mis,
                seed: 0x454e_5649,
            };
            let wavelength = 550.0;
            let point = Point3::new(0.0, 0.0, 0.0);
            let eta = glass.ior().eval(wavelength).unwrap();
            // Isolate the last boundary vertex: reflection arrives from air,
            // transmission arrives from glass. Both connect to the exterior.
            for side in [1.0, -1.0] {
                let normal = Vec3::new(0.0, 0.0, side);
                let path = CameraSubpath {
                    vertices: vec![
                        Vertex::camera(point.offset(normal)),
                        Vertex {
                            kind: VertexKind::Surface { primitive_index: 0 },
                            boundary_origin: None,
                            brushed_frame: None,
                            point,
                            geometric_normal: Some(Vec3::new(0.0, 0.0, 1.0)),
                            wo: Some(normal),
                            beta: 1.0,
                            pdf_fwd: 1.0,
                            pdf_rev: 0.0,
                            delta: false,
                            positive_medium: None,
                            negative_medium: Some(MediumEntry {
                                boundary_primitive: 0,
                                glass: &glass,
                            }),
                        },
                    ],
                    escape: None,
                };
                let mut checked = 0;
                for sample in 0..settings.spp {
                    let mut rng = SubpathRng::new(&settings, 0, sample, CONNECTION_DOMAIN, None);
                    rng.dimension = (1 << 16) ^ 2;
                    let random = rng.next4();
                    let LightSample::Environment(light) =
                        lighting.sample(point, random[0], random[1]).unwrap()
                    else {
                        panic!("environment is the only source");
                    };
                    if light.direction.z <= 0.0 {
                        continue;
                    }
                    let (eta_i, eta_t) = if side > 0.0 { (1.0, eta) } else { (eta, 1.0) };
                    let response = evaluate_rough_dielectric(
                        normal,
                        normal,
                        light.direction,
                        eta_i,
                        eta_t,
                        alpha,
                    )
                    .unwrap();
                    if response.value == 0.0 {
                        continue;
                    }
                    let emitted = light.emission.0.eval(wavelength) * light.emission.1;
                    let expected = scalar_to_xyz(
                        response.value * light.direction.z * emitted
                            / (light.pdf_solid_angle + response.pdf),
                        wavelength,
                    );
                    for strategy_set in [
                        BidirectionalStrategySet::Complete,
                        BidirectionalStrategySet::CameraConnected,
                    ] {
                        let mut film = Film::try_new(1, 1).unwrap();
                        let mut stats = BidirectionalStrategyStats::default();
                        let mut splats = Vec::new();
                        evaluate_strategies(
                            &scene,
                            &lighting,
                            &physical,
                            cx,
                            None,
                            &settings,
                            strategy_set,
                            0,
                            sample,
                            0,
                            wavelength,
                            1.0,
                            None,
                            &[],
                            &path,
                            true,
                            &mut film,
                            &mut splats,
                            &mut stats,
                        )
                        .unwrap();
                        for (actual, expected) in film.xyz[0].into_iter().zip(expected) {
                            assert!(
                                (actual - expected).abs()
                                    <= 32.0 * f64::EPSILON * expected.abs().max(1.0),
                                "missing rough interface environment proposal: {actual} != {expected}"
                            );
                        }
                        assert_eq!(stats.nonzero, 1);
                        assert!(splats.is_empty());
                    }
                    checked += 1;
                }
                assert!(checked > 0, "must exercise both interface sides");
            }
        });
    }

    #[test]
    fn g2_environment_only_diffuse_furnace_conserves_energy() {
        with_test_cx(|cx| {
            let (mut scene, camera, shutter) = direct_emitter_scene(true);
            let reflectance = lift_rgb([0.6; 3]);
            scene.primitives[0].material = Material::Lambertian { reflectance };
            scene.primitives[0].emission = None;
            scene.lights.clear();
            scene.environment = Some(
                crate::lighting::EnvironmentMap::try_from_linear_srgb(2, 2, vec![[1.0; 3]; 4], 0.0)
                    .unwrap(),
            );
            let settings = Settings {
                width: 1,
                height: 1,
                spp: 1024,
                max_depth: 1,
                sampler: Sampler::Iid,
                strategy: DirectStrategy::Mis,
                seed: 0x4645_4e56,
            };
            let output = render_cinematic_bidirectional(
                &scene,
                &camera,
                CutSide::After,
                cx,
                &settings,
                shutter,
            )
            .unwrap();
            let environment = scene
                .environment
                .as_ref()
                .unwrap()
                .evaluate(Vec3::new(0.0, 0.0, 1.0))
                .unwrap();
            let key = [
                (settings.seed & 0xffff_ffff) as u32,
                (settings.seed >> 32) as u32,
            ];
            let mut expected = [0.0; 3];
            for sample in 0..settings.spp {
                let (_, _, draw) = pixel_dims(&settings, None, key, 0, sample).unwrap();
                let hero = LAMBDA_MIN + draw * (LAMBDA_MAX - LAMBDA_MIN);
                for wavelength in hero_wavelength_packet::<PACKET>(hero, LAMBDA_MIN, LAMBDA_MAX) {
                    // Analytic Lambertian furnace: integral f*cos(theta) dω = rho.
                    add_scaled_xyz(
                        &mut expected,
                        scalar_to_xyz(
                            reflectance.eval(wavelength)
                                * environment.emission.0.eval(wavelength)
                                * environment.emission.1
                                / PACKET as f64,
                            wavelength,
                        ),
                    );
                }
            }
            for (actual, expected) in output.film.xyz[0].into_iter().zip(expected) {
                assert!(
                    (actual / expected - 1.0).abs() < 0.04,
                    "environment furnace lost energy: {actual} != {expected}"
                );
            }
            assert_eq!(output.strategies.camera_splats, 0);
        });
    }

    #[test]
    fn g5_parallel_sample_blocks_match_serial_and_worker_counts_bitwise() {
        let settings = Settings {
            width: 1,
            height: 1,
            spp: BIDIRECTIONAL_SAMPLE_BLOCK + 1,
            max_depth: 0,
            sampler: Sampler::Iid,
            strategy: DirectStrategy::Mis,
            seed: 29,
        };
        with_test_cx(|cx| {
            let (scene, camera, shutter) = direct_emitter_scene(true);
            let serial = render_cinematic_bidirectional(
                &scene,
                &camera,
                CutSide::After,
                cx,
                &settings,
                shutter,
            )
            .unwrap();
            let one_worker =
                RenderExecutionConfig::try_new(1, 1, 1, 16 * 1024 * 1024, RunId(0x4244_5054))
                    .unwrap();
            let two_workers =
                RenderExecutionConfig::try_new(1, 1, 2, 16 * 1024 * 1024, RunId(0x4244_5055))
                    .unwrap();
            let one = render_cinematic_bidirectional_with_execution(
                &scene,
                &camera,
                CutSide::After,
                cx,
                &settings,
                shutter,
                &one_worker,
            )
            .unwrap();
            let two = render_cinematic_bidirectional_with_execution(
                &scene,
                &camera,
                CutSide::After,
                cx,
                &settings,
                shutter,
                &two_workers,
            )
            .unwrap();
            assert_eq!(serial.film, one.film);
            assert_eq!(one.film, two.film);
            assert_eq!(serial.strategies, one.strategies);
            assert_eq!(one.strategies, two.strategies);
            assert_eq!(one.report.sample_blocks, 2);
            assert_eq!(two.report.sample_blocks, 2);
            assert_eq!(one.report.workers, 1);
            assert_eq!(two.report.workers, 2);
        });
    }
}
