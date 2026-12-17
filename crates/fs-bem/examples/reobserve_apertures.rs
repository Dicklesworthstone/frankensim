//! Re-observe solved aperture flows through a closed exterior BEM body.
//!
//! `bake BODY RECEIVERS OUT [--threads N]` meshes a lathed body with named
//! aperture patches (`fs_bem::lathed_apertures`), binds every aperture's unit
//! volume flow and every receiver, and bakes the solved frequency samples.
//! It writes OUT.kernels (pressure kernels only) and OUT.json.
//! A tab-separated `wall_binding\tprojected` body row selects area-projected
//! cylindrical wall traces for both `bake` and `harmonics`.
//! `projected_with_end_rim` also fits the end-cap mesh to the declared mouth radius.
//! `projected_aligned` also places axial stations on the aperture-window boundaries.
//! The optional `wall_refinement` row supplies levels, neighbor layers and a
//! maximum panel count for those projected traces.
//! The optional `solver\titerative\tORDER\tLEAF_CAPACITY\tGMRES_TOL` row
//! selects the matrix-free exterior. Use `directional` in place of
//! `iterative` and supply a directional tolerance in place of ORDER.
//! The `iterative` row accepts optional sixth and seventh fields for the
//! M2L and near-pair cache budgets in bytes.
//! Each `obstacle_triangle` row supplies three outward-wound xyz vertices
//! (nine tab-separated coordinates in metres). Obstacles require a solver
//! row and must be closed, disjoint from each other and from the lathed body.
//! An optional `obstacle_clearance_m` row supplies the minimum surface gap
//! between these components, inclusive, in metres.
//! Both `bake` and `harmonics` solve them together with the apertures.
//! An optional `rigid_floor` row supplies a point on the plane, its inward
//! unit normal, and the positive scene clearance in metres, all tab-separated.
//! The image geometry and the real scene share one iterative pressure solve.
//! `harmonics --sh-order L` also observes the coherent far-field coefficients
//! of the same iterative solution. `--sh-kernel-evaluations N` declares the
//! far-field work budget per partial (default 20 million).
//! With `--contributions`, each pressure row is preceded by the complex
//! pressure from each aperture at this receiver, including scattering.
//!
//! `replay KERNELS FLOWS BIND OUTDIR` reads an aperture-flow file written by
//! `music_render wind --aperture-flows`, decimates its mechanical-rate flows to
//! the kernel clock with a declared Blackman-windowed sinc, binds each tapped
//! node to a body aperture through BIND, and writes one 32-bit float WAV of
//! pressure [Pa] per receiver plus OUTDIR/replay.json.
//! Both replay and harmonics accept v1, `--labium` v2 and `--mouth-work` v3
//! taps. Only signed aperture flows drive the exterior. A bind row
//! may use MOUTH in place of the node number of the declared mouth.
//!
//! No source is changed: the flows are replayed exactly as solved. The body,
//! receivers, band and DFT ladder are explicit inputs; nothing is defaulted.
use fs_bem::SpherePanels;
use fs_bem::helmholtz::bc::incident::RigidImagePlane;
use fs_bem::helmholtz::{
    DirectivityProjectionOptions, DirectivityTable, IterativeOptions, MAX_SH_DEGREE, Medium,
    aperture::ApertureRefinement, with_dense_workers,
};
use fs_bem::lathed_apertures::{
    LathedApertureBody, LathedApertureSpec, WallAperture, lathed_aperture_body,
    lathed_aperture_body_projected, lathed_aperture_body_projected_refined,
    lathed_aperture_body_with_aligned_stations, lathed_aperture_body_with_end_rim,
};
use fs_bem::observation_transfers::{
    BemObservation, IterativeBoundaryObservation, IterativeDirectivityOptions,
    IterativeObservationOptions, LocalBoundary, LocalWall, ProducerUncertainty, ReceiverSpec,
    SourceId, TransferDeclaration, bake_observation_transfers,
};
use fs_bem::panel3d::MAX_SURFACE_PANELS;
use fs_blake3::{ContentHash, DomainHasher};
use fs_exec::CancelGate;
use fs_fmm::DirectionalOptions;
use fs_math::c64::C64;
use fs_vfit::observation::{FirKernel, MAX_OBSERVATION_ENTRIES, ObservationFir};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::time::Instant;

type Res<T> = Result<T, String>;
const KERNELS_SCHEMA: &str = "frankensim-observation-kernels-v1";
const FLOWS_SCHEMA: &str = "frankensim-aperture-flows-v1";
const LABIUM_SCHEMA: &str = "frankensim-aperture-flows-v2";
const WORK_SCHEMA: &str = "frankensim-aperture-flows-v3";
const WORK_LAYOUT: &str = "work f64le after_labium_per_mechanical_frame inlet_positive_into_bore";
const WORK_VALUES: &str = "work values inlet_m3_s inlet_pa cut_m3_s volume_pa jet_pa noise_pa \
    contraction_pa inertia_pa load_pa mouth_storage_change_j radiation_j numerical_j \
    bore_inlet_work_j bore_storage_change_j interior_loss_j terminal_loss_j coupled_terminal_work_j driven_work_j";
const MAX_RECEIVER_KERNEL_EVALUATIONS: usize = 20_000_000;
const DEFAULT_SH_KERNEL_EVALUATIONS: usize = 20_000_000;
/// Decimation filter length at the mechanical clock; odd, so its delay is exact.
const DECIMATION_TAPS: usize = 289;

fn fields(line: &str) -> Vec<&str> {
    line.split('\t').map(str::trim).collect()
}
fn num(s: &str, what: &str) -> Res<f64> {
    s.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("{what}: not a finite number: {s:?}"))
}
fn read_text(path: &str) -> Res<String> {
    std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))
}
fn create(path: &str) -> Res<std::fs::File> {
    std::fs::File::create_new(path).map_err(|e| format!("{path}: {e}"))
}
fn json_str(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

struct Body {
    spec: LathedApertureSpec,
    medium: Medium,
    wall_binding: WallBinding,
    wall_refinement: Option<ApertureRefinement>,
    solver: Option<IterativeOptions>,
    obstacles: Vec<[[f64; 3]; 3]>,
    obstacle_clearance_m: f64,
    floor: Option<Floor>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WallBinding {
    Centroid,
    Projected,
    ProjectedWithEndRim,
    ProjectedAligned,
}

struct Floor {
    plane: RigidImagePlane,
    clearance_m: f64,
}

impl Body {
    fn mesh(&self) -> Res<LathedApertureBody> {
        let result = match (self.wall_binding, self.wall_refinement) {
            (WallBinding::Centroid, _) => lathed_aperture_body(&self.spec),
            (WallBinding::Projected, None) => lathed_aperture_body_projected(&self.spec),
            (WallBinding::Projected, Some(refinement)) => lathed_aperture_body_projected_refined(
                &self.spec,
                refinement,
                &CancelGate::new_clock_free(),
            ),
            (WallBinding::ProjectedWithEndRim, refinement) => lathed_aperture_body_with_end_rim(
                &self.spec,
                refinement,
                &CancelGate::new_clock_free(),
            ),
            (WallBinding::ProjectedAligned, refinement) => {
                lathed_aperture_body_with_aligned_stations(
                    &self.spec,
                    refinement,
                    &CancelGate::new_clock_free(),
                )
            }
        };
        let mut mesh = result.map_err(|e| format!("mesh: {e}"))?;
        if self.obstacles.is_empty() && self.floor.is_none() {
            return Ok(mesh);
        }
        let lathed_triangles = mesh.surface.triangles().ok_or("missing lathed triangles")?;
        let count = lathed_triangles.len() + self.obstacles.len();
        let total = if self.floor.is_some() {
            2 * count
        } else {
            count
        };
        if total > MAX_SURFACE_PANELS {
            return Err(format!("mesh: {total} panels exceed {MAX_SURFACE_PANELS}"));
        }
        let mut triangles = Vec::with_capacity(total);
        triangles.extend_from_slice(lathed_triangles);
        triangles.extend_from_slice(&self.obstacles);
        if !self.obstacles.is_empty() {
            fs_bem::near_field::validate_scene_components(&triangles, self.obstacle_clearance_m)
                .map_err(|e| format!("mesh: {e}"))?;
        }
        if let Some(floor) = &self.floor {
            for i in 0..count {
                let triangle = triangles[i];
                if triangle.iter().any(|&vertex| {
                    let distance = floor.plane.distance_m(vertex);
                    !distance.is_finite() || distance < floor.clearance_m
                }) {
                    return Err(format!(
                        "mesh: panel {i} breaches the declared rigid-floor clearance of {} m",
                        floor.clearance_m
                    ));
                }
                let image = floor.plane.image_triangle(triangle);
                if image.iter().any(|&vertex| {
                    let distance = floor.plane.distance_m(vertex);
                    !distance.is_finite() || distance >= 0.0
                }) {
                    return Err(format!(
                        "mesh: panel {i} has an unresolved rigid-floor image"
                    ));
                }
                triangles.push(image);
            }
        }
        mesh.surface = SpherePanels::from_triangles(triangles).map_err(|e| format!("mesh: {e}"))?;
        for trace in &mut mesh.traces {
            trace.resize(count, 0.0);
            if self.floor.is_some() {
                // One normalized source spans both bodies. The physical unit
                // flow drives each side, so the observer restores its gain.
                for velocity in &mut *trace {
                    *velocity *= 0.5;
                }
                trace.extend_from_within(..);
            }
        }
        Ok(mesh)
    }

    fn observe<'a>(
        &self,
        surface: &'a SpherePanels,
        sources: &[SourceId],
        traces: &[Vec<f64>],
        receivers: &[ReceiverSpec],
        options: ObservationRun,
    ) -> Res<Observer<'a>> {
        if let Some(floor) = &self.floor {
            for receiver in receivers {
                let distance = floor.plane.distance_m(receiver.position_m);
                if !distance.is_finite() || distance < 0.0 {
                    return Err(format!(
                        "observation: receiver {:?} is outside the rigid-floor half-space",
                        receiver.id
                    ));
                }
            }
        }
        let Some(mut solver) = self.solver.clone() else {
            return BemObservation::new(
                surface,
                self.medium,
                sources,
                traces,
                receivers,
                options.clearance,
            )
            .map(Observer::Dense)
            .map_err(|e| format!("observation: {e}"));
        };
        solver.workers = options.threads.max(1);
        if let Some(directional) = &mut solver.directional {
            directional.setup_workers = solver.workers;
        }
        let boundary = LocalBoundary::try_new_iterative(
            self.medium,
            vec![LocalWall::Rigid],
            vec![0; surface.areas().len()],
        )
        .map_err(|e| format!("observation: {e}"))?;
        IterativeBoundaryObservation::for_surface(
            surface,
            self.medium,
            sources,
            traces,
            receivers,
            boundary,
            IterativeObservationOptions {
                highest_omega: core::f64::consts::TAU * options.highest_hz,
                minimum_clearance_m: options.clearance,
                receiver_quadrature: fs_bem::near_field::Options {
                    maximum_kernel_evaluations: MAX_RECEIVER_KERNEL_EVALUATIONS,
                    ..Default::default()
                },
                solver,
                lower_window: None,
            },
            &CancelGate::new_clock_free(),
        )
        .map(|observation| Observer::Iterative {
            observation: Box::new(observation),
            has_image: self.floor.is_some(),
        })
        .map_err(|e| format!("observation: {e}"))
    }
}

struct ObservationRun {
    clearance: f64,
    highest_hz: f64,
    threads: usize,
}

enum Observer<'a> {
    Dense(BemObservation<'a>),
    Iterative {
        observation: Box<IterativeBoundaryObservation<'a>>,
        has_image: bool,
    },
}

fn restore_image_gain(values: &mut [C64]) -> Res<()> {
    for value in values {
        *value = value.scale(2.0);
        if !value.re.is_finite() || !value.im.is_finite() {
            return Err("observation: nonfinite rigid-floor field after unit-flow scaling".into());
        }
    }
    Ok(())
}

impl Observer<'_> {
    fn operator_hash(&self) -> ContentHash {
        match self {
            Self::Dense(observer) => observer.operator_hash(),
            Self::Iterative {
                observation,
                has_image,
            } => {
                let operator = observation.operator_hash();
                if *has_image {
                    let mut hash = DomainHasher::new("fs-bem:aperture-rigid-image:v1");
                    hash.update(operator.as_bytes());
                    hash.finalize()
                } else {
                    operator
                }
            }
        }
    }

    fn geometric_delays_s(&self) -> Vec<f64> {
        match self {
            Self::Dense(observer) => observer.geometric_delays_s(),
            Self::Iterative { observation, .. } => observation.geometric_delays_s(),
        }
    }

    fn frequency_workers(&self, threads: usize) -> usize {
        match self {
            Self::Dense(_) => threads,
            // The iterative owner spends the full budget inside each solve.
            Self::Iterative { .. } => 1,
        }
    }

    fn sample(&self, omega: f64) -> Res<Vec<C64>> {
        match self {
            Self::Dense(observer) => observer.frequency_sample(omega).map_err(|e| e.to_string()),
            Self::Iterative {
                observation,
                has_image,
            } => {
                let mut sample = observation
                    .physical_frequency_sample(omega, &CancelGate::new_clock_free())
                    .map_err(|e| e.to_string())?;
                if *has_image {
                    restore_image_gain(&mut sample.transfer)?;
                }
                Ok(sample.transfer)
            }
        }
    }

    fn harmonic(
        &self,
        omega: f64,
        directivity: Option<(IterativeDirectivityOptions, &[C64])>,
    ) -> Res<(Vec<C64>, Option<DirectivityTable>)> {
        let Some((options, drives)) = directivity else {
            return self.sample(omega).map(|row| (row, None));
        };
        let Self::Iterative {
            observation,
            has_image,
        } = self
        else {
            return Err("--sh-order requires a body solver row".into());
        };
        let gate = CancelGate::new_clock_free();
        let response = observation
            .solve_frequency(omega, MAX_OBSERVATION_ENTRIES, &gate)
            .map_err(|e| e.to_string())?;
        let mut row = response
            .observe_receivers(&gate)
            .map_err(|e| e.to_string())?;
        let mut directivity = response
            .coherent_directivity(drives, options, &gate)
            .map_err(|e| e.to_string())?;
        if *has_image {
            restore_image_gain(&mut row.transfer)?;
            restore_image_gain(&mut directivity.table.coefficients)?;
        }
        Ok((row.transfer, Some(directivity.table)))
    }
}

fn parse_solver(fields: &[&str]) -> Res<IterativeOptions> {
    let leaf_capacity = fields[3]
        .parse()
        .map_err(|_| "body: invalid leaf capacity")?;
    let mut options = IterativeOptions {
        leaf_capacity,
        tol: num(fields[4], "GMRES tolerance")?,
        ..Default::default()
    };
    match fields[1] {
        "iterative" => {
            options.fmm_order = fields[2].parse().map_err(|_| "body: invalid FMM order")?;
            if let Some(bytes) = fields.get(5) {
                options.m2l_cache_bytes = bytes
                    .parse()
                    .map_err(|_| "body: invalid M2L cache budget")?;
            }
            if let Some(bytes) = fields.get(6) {
                options.near_field_cache_bytes = bytes
                    .parse()
                    .map_err(|_| "body: invalid near-pair cache budget")?;
            }
        }
        "directional" => {
            if fields.len() > 5 {
                return Err(
                    "body: M2L and near-pair cache budgets require the iterative solver".into(),
                );
            }
            options.directional = Some(DirectionalOptions {
                leaf_capacity,
                ..DirectionalOptions::for_tolerance(num(fields[2], "directional tolerance")?)
                    .map_err(|e| format!("body: {e}"))?
            });
        }
        route => return Err(format!("body: unknown solver {route:?}")),
    }
    Ok(options)
}

fn parse_body(text: &str) -> Res<Body> {
    let mut lines = text
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'));
    if lines.next() != Some("frankensim-lathed-aperture-body-v1") {
        return Err("body: schema line frankensim-lathed-aperture-body-v1 required".into());
    }
    let (mut density, mut speed, mut around, mut step, mut fine) = (None, None, None, None, None);
    let (mut profile, mut wall, mut end) = (Vec::new(), Vec::new(), None);
    let mut wall_binding = None;
    let mut wall_refinement = None;
    let mut solver = None;
    let mut obstacles = Vec::new();
    let mut obstacle_clearance = None;
    let mut floor = None;
    for line in lines {
        let f = fields(line);
        match (f[0], f.len()) {
            ("medium", 3) => {
                density = Some(num(f[1], "density")?);
                speed = Some(num(f[2], "sound speed")?);
            }
            ("around", 2) => around = Some(f[1].parse::<usize>().map_err(|e| e.to_string())?),
            ("axial_step_m", 2) => step = Some(num(f[1], "axial step")?),
            ("aperture_step_m", 2) => fine = Some(num(f[1], "aperture step")?),
            ("wall_binding", 2) if wall_binding.is_none() => {
                wall_binding = Some(match f[1] {
                    "centroid" => WallBinding::Centroid,
                    "projected" => WallBinding::Projected,
                    "projected_with_end_rim" => WallBinding::ProjectedWithEndRim,
                    "projected_aligned" => WallBinding::ProjectedAligned,
                    _ => return Err(format!("body: unknown wall binding {:?}", f[1])),
                });
            }
            ("wall_refinement", 4) if wall_refinement.is_none() => {
                wall_refinement = Some(ApertureRefinement {
                    levels: f[1]
                        .parse()
                        .map_err(|_| "body: invalid wall refinement levels")?,
                    neighbor_layers: f[2]
                        .parse()
                        .map_err(|_| "body: invalid wall refinement neighbor layers")?,
                    maximum_panels: f[3]
                        .parse()
                        .map_err(|_| "body: invalid wall refinement panel cap")?,
                });
            }
            ("solver", 5..=7) if solver.is_none() => solver = Some(parse_solver(&f)?),
            ("obstacle_clearance_m", 2) if obstacle_clearance.is_none() => {
                let gap = num(f[1], "obstacle clearance")?;
                if gap <= 0.0 {
                    return Err("body: obstacle clearance must be positive".into());
                }
                obstacle_clearance = Some(gap);
            }
            ("rigid_floor", 8) if floor.is_none() => {
                let mut values = [0.0; 7];
                for (value, field) in values.iter_mut().zip(&f[1..]) {
                    *value = num(field, "rigid floor")?;
                }
                let [x, y, z, nx, ny, nz, clearance_m] = values;
                if clearance_m <= 0.0 {
                    return Err("body: rigid-floor clearance must be positive".into());
                }
                let plane = RigidImagePlane::new([x, y, z], [nx, ny, nz])
                    .map_err(|e| format!("body: {e}"))?;
                floor = Some(Floor { plane, clearance_m });
            }
            ("obstacle_triangle", 10) => {
                if obstacles.len() == MAX_SURFACE_PANELS {
                    return Err(format!(
                        "body: obstacle panel cap {MAX_SURFACE_PANELS} exceeded"
                    ));
                }
                let mut triangle = [[0.0; 3]; 3];
                for (coordinate, field) in triangle.iter_mut().flatten().zip(&f[1..]) {
                    *coordinate = num(field, "obstacle vertex")?;
                }
                obstacles.push(triangle);
            }
            ("profile", 3) => profile.push((num(f[1], "profile x")?, num(f[2], "profile r")?)),
            ("wall", 5) => wall.push(WallAperture {
                name: f[1].to_string(),
                axial_m: num(f[2], "wall x")?,
                azimuth_rad: num(f[3], "wall azimuth")?,
                radius_m: num(f[4], "wall radius")?,
            }),
            ("end", 3) => {
                if end
                    .replace((f[1].to_string(), num(f[2], "end radius")?))
                    .is_some()
                {
                    return Err("body: one end aperture at most".into());
                }
            }
            _ => return Err(format!("body: unknown or malformed row {line:?}")),
        }
    }
    let wall_binding = wall_binding.unwrap_or(WallBinding::Centroid);
    if wall_refinement.is_some() && wall_binding == WallBinding::Centroid {
        return Err("body: wall_refinement requires projected wall binding".into());
    }
    if !obstacles.is_empty() && solver.is_none() {
        return Err("body: obstacle triangles require a solver row".into());
    }
    if floor.is_some() && solver.is_none() {
        return Err("body: a rigid floor requires a solver row".into());
    }
    let missing = |what: &str| format!("body: {what} row required");
    Ok(Body {
        wall_binding,
        wall_refinement,
        solver,
        obstacles,
        obstacle_clearance_m: obstacle_clearance.unwrap_or(0.0),
        floor,
        spec: LathedApertureSpec {
            profile,
            around: around.ok_or_else(|| missing("around"))?,
            axial_step_m: step.ok_or_else(|| missing("axial_step_m"))?,
            aperture_step_m: fine.ok_or_else(|| missing("aperture_step_m"))?,
            wall,
            end,
        },
        medium: Medium {
            density: density.ok_or_else(|| missing("medium"))?,
            sound_speed: speed.ok_or_else(|| missing("medium"))?,
        },
    })
}

fn parse_receivers(text: &str) -> Res<Vec<ReceiverSpec>> {
    let mut lines = text
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'));
    if lines.next() != Some("frankensim-receivers-v1") {
        return Err("receivers: schema line frankensim-receivers-v1 required".into());
    }
    lines
        .map(|line| {
            let f = fields(line);
            if f.len() != 5 || f[0] != "receiver" || f[1].is_empty() {
                return Err(format!("receivers: malformed row {line:?}"));
            }
            Ok(ReceiverSpec {
                id: f[1].to_string(),
                position_m: [num(f[2], "x")?, num(f[3], "y")?, num(f[4], "z")?],
            })
        })
        .collect()
}

/// Flag value after `name`, required.
fn flag<'a>(args: &'a [String], name: &str) -> Res<&'a str> {
    let i = args
        .iter()
        .position(|a| a == name)
        .ok_or_else(|| format!("{name} is required"))?;
    args.get(i + 1)
        .map(String::as_str)
        .ok_or_else(|| format!("{name} needs a value"))
}

fn solve_frequencies<T: Send>(
    count: usize,
    threads: usize,
    solve: impl Fn(usize) -> (usize, Res<T>) + Sync,
) -> Vec<(usize, Res<T>)> {
    let frequency_workers = threads.max(1).min(count);
    if frequency_workers == 0 {
        return Vec::new();
    }
    // Use the remaining budget inside each dense solve when there are fewer
    // frequencies than workers. Every frequency retains its original solve.
    let dense_workers = threads.max(1) / frequency_workers;
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..frequency_workers)
            .map(|_| {
                scope.spawn(|| {
                    with_dense_workers(dense_workers, || {
                        let mut completed = Vec::new();
                        loop {
                            let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if index >= count {
                                return completed;
                            }
                            // Both callers supply ascending frequencies and assemble
                            // by index. Try the shortest wavelengths first, where
                            // an under-resolved mesh is most likely to be refused.
                            let row = solve(count - 1 - index);
                            if row.1.is_err() {
                                // Drain already claimed solves. A partial table
                                // cannot be used or written after any refusal.
                                next.store(count, std::sync::atomic::Ordering::Relaxed);
                            }
                            completed.push(row);
                        }
                    })
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|worker| worker.join().expect("solver thread"))
            .collect()
    })
}

const SAMPLES_SCHEMA: &str = "frankensim-observation-samples-v2";

fn sample_binding(operator: ContentHash, receivers: &[ReceiverSpec]) -> String {
    let mut hash = DomainHasher::new("fs-bem:aperture-sample-receivers:v2");
    hash.update(operator.as_bytes());
    hash.update(&(receivers.len() as u64).to_le_bytes());
    for receiver in receivers {
        for coordinate in receiver.position_m {
            hash.update(&coordinate.to_bits().to_le_bytes());
        }
    }
    hash.finalize().to_hex()
}

fn write_samples(
    path: &str,
    binding: &str,
    fs_hz: f64,
    finest: usize,
    cache: &BTreeMap<usize, Vec<C64>>,
) -> Res<()> {
    let channels = cache.values().next().map_or(0, Vec::len);
    let mut bytes = format!(
        "{SAMPLES_SCHEMA}\nbinding {binding}\nfs_hz {fs_hz:e}\nfinest {finest}\nchannels {channels}\nbins {}\ndata\n",
        cache.len()
    )
    .into_bytes();
    for (key, row) in cache {
        if row.len() != channels {
            return Err("samples: ragged rows".into());
        }
        bytes.extend_from_slice(&(*key as u64).to_le_bytes());
        for z in row {
            bytes.extend_from_slice(&z.re.to_le_bytes());
            bytes.extend_from_slice(&z.im.to_le_bytes());
        }
    }
    create(path)?
        .write_all(&bytes)
        .map_err(|e| format!("{path}: {e}"))
}

fn read_samples(
    path: &str,
    binding: &str,
    fs_hz: f64,
    finest: usize,
    expected_channels: usize,
) -> Res<BTreeMap<usize, Vec<C64>>> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .and_then(|mut f| f.read_to_end(&mut bytes))
        .map_err(|e| format!("{path}: {e}"))?;
    let (header, mut at) = split_header(&bytes, "samples")?;
    let mut lines = header.lines();
    if lines.next() != Some(SAMPLES_SCHEMA) {
        return Err("samples: receiver-bound v2 cache required".into());
    }
    let (mut stored_binding, mut fs, mut fin, mut channels, mut bins) = ("", 0.0, 0, 0, 0);
    for line in lines {
        let Some((field, value)) = line.split_once(' ') else {
            continue;
        };
        match field {
            "binding" => stored_binding = value,
            "fs_hz" => fs = num(value, "fs_hz")?,
            "finest" => fin = value.parse().map_err(|_| "samples: finest")?,
            "channels" => channels = value.parse().map_err(|_| "samples: channels")?,
            "bins" => bins = value.parse().map_err(|_| "samples: bins")?,
            _ => {}
        }
    }
    if stored_binding != binding || fs.to_bits() != fs_hz.to_bits() || fin != finest {
        return Err(format!(
            "samples {path}: bound to another operator, receiver layout or grid"
        ));
    }
    if channels != expected_channels || bins > finest / 2 {
        return Err("samples: invalid transfer shape".into());
    }
    let mut cache = BTreeMap::new();
    for _ in 0..bins {
        let key = usize::try_from(u64_at(&bytes, &mut at)?)
            .ok()
            .filter(|key| (1..=finest / 2).contains(key) && !cache.contains_key(key))
            .ok_or("samples: invalid or repeated frequency bin")?;
        let row = (0..channels)
            .map(|_| {
                let re = f64::from_bits(u64_at(&bytes, &mut at)?);
                let im = f64::from_bits(u64_at(&bytes, &mut at)?);
                Ok(C64::new(re, im))
            })
            .collect::<Res<Vec<C64>>>()?;
        cache.insert(key, row);
    }
    if at != bytes.len() {
        return Err("samples: trailing bytes".into());
    }
    Ok(cache)
}

fn bake(args: &[String]) -> Res<()> {
    let [body_path, receivers_path, out] = [&args[0], &args[1], &args[2]];
    let fs_hz = num(flag(args, "--fs")?, "--fs")?;
    let pass = num(flag(args, "--pass")?, "--pass")?;
    let stop = num(flag(args, "--stop")?, "--stop")?;
    let latency: usize = flag(args, "--latency")?.parse().map_err(|_| "--latency")?;
    let clearance = num(flag(args, "--clearance")?, "--clearance")?;
    let threads: usize = flag(args, "--threads")?.parse().map_err(|_| "--threads")?;
    let fft: Vec<usize> = flag(args, "--fft")?
        .split(',')
        .map(|v| v.parse().map_err(|_| format!("--fft: {v}")))
        .collect::<Res<_>>()?;
    let body_text = read_text(body_path)?;
    let body = parse_body(&body_text)?;
    let receivers = parse_receivers(&read_text(receivers_path)?)?;
    let t0 = Instant::now();
    let mut mesh = body.mesh()?;
    // --only keeps the named apertures as sources; every other aperture stays
    // meshed (and refined) but rigid, exactly like the rest of the wall.
    if let Some(i) = args.iter().position(|a| a == "--only") {
        let keep: Vec<&str> = args
            .get(i + 1)
            .ok_or("--only needs a comma-separated aperture list")?
            .split(',')
            .collect();
        for name in &keep {
            if !mesh.names.iter().any(|n| n == name) {
                return Err(format!("--only: no aperture {name:?} in the body"));
            }
        }
        let kept: Vec<usize> = (0..mesh.names.len())
            .filter(|&a| keep.contains(&mesh.names[a].as_str()))
            .collect();
        mesh.names = kept.iter().map(|&a| mesh.names[a].clone()).collect();
        mesh.traces = kept.iter().map(|&a| mesh.traces[a].clone()).collect();
        mesh.patch_areas_m2 = kept.iter().map(|&a| mesh.patch_areas_m2[a]).collect();
    }
    let sources: Vec<SourceId> = mesh
        .names
        .iter()
        .map(|n| SourceId::ApertureVolumeFlow(n.clone()))
        .collect();
    let obs = body.observe(
        &mesh.surface,
        &sources,
        &mesh.traces,
        &receivers,
        ObservationRun {
            clearance,
            highest_hz: stop,
            threads,
        },
    )?;
    let decl = TransferDeclaration {
        producer_hash: obs.operator_hash(),
        sources: sources.clone(),
        receivers: receivers.clone(),
        fs_hz,
        geometric_delays_s: obs.geometric_delays_s(),
        pass_band_upper_hz: pass,
        taper_stop_hz: stop,
        filter_latency_samples: latency,
        fft_lengths: fft.clone(),
        tail_energy_tolerance: 1e-10,
        dtft_relative_tolerance: 1e-4,
        producer_uncertainty: ProducerUncertainty::Unresolved {
            source_hash: obs.operator_hash(),
        },
        maximum_frequency_entries: MAX_OBSERVATION_ENTRIES,
    };
    let channels = decl.admit_work().map_err(|e| format!("declaration: {e}"))?;
    let finest = *fft.last().ok_or("--fft is empty")?;
    // Every finest-grid bin below the taper stop; coarser rungs reuse them.
    let keys: Vec<usize> = (1..=finest / 2)
        .filter(|&b| fs_hz * b as f64 / (finest as f64) < stop)
        .collect();
    eprintln!(
        "panels {} apertures {} receivers {} solves {} threads {threads}",
        mesh.surface.areas().len(),
        sources.len(),
        receivers.len(),
        keys.len()
    );
    // The cache stores receiver rows before applying the FIR window or latency.
    let samples_path = args
        .iter()
        .position(|a| a == "--samples")
        .and_then(|i| args.get(i + 1))
        .cloned();
    let binding = sample_binding(decl.producer_hash, &receivers);
    let mut cache = match &samples_path {
        Some(path) if std::path::Path::new(path).exists() => {
            read_samples(path, &binding, fs_hz, finest, channels)?
        }
        _ => BTreeMap::new(),
    };
    let loaded = cache.len();
    let todo: Vec<usize> = keys
        .iter()
        .copied()
        .filter(|k| !cache.contains_key(k))
        .collect();
    eprintln!("cached samples {loaded}, to solve {}", todo.len());
    let samples = solve_frequencies(todo.len(), obs.frequency_workers(threads), |index| {
        let key = todo[index];
        let omega = core::f64::consts::TAU * fs_hz * key as f64 / finest as f64;
        let row = obs.sample(omega).map_err(|e| format!("solve: {e}"));
        eprintln!("bin {key} done at {:.0} s", t0.elapsed().as_secs_f64());
        (key, row)
    });
    let solved = samples.len();
    for (key, row) in samples {
        cache.insert(key, row?);
    }
    if let Some(path) = &samples_path
        && solved > 0
    {
        let target = if loaded > 0 {
            format!("{path}.extended")
        } else {
            path.clone()
        };
        write_samples(&target, &binding, fs_hz, finest, &cache)?;
    }
    let baked = bake_observation_transfers(
        |omega| {
            let key = (omega / core::f64::consts::TAU * finest as f64 / fs_hz).round() as usize;
            cache
                .get(&key)
                .cloned()
                .ok_or(fs_bem::helmholtz::HelmholtzError::BadParameter {
                    what: "frequency outside the precomputed grid",
                })
        },
        &decl,
        || false,
    )
    .map_err(|e| format!("bake: {e}"))?;
    // Pressure kernels only; the gradient outputs are not replayed.
    let kernels: Vec<&FirKernel> = baked.kernels.iter().filter(|k| k.output % 4 == 0).collect();
    let mut file = std::io::BufWriter::new(create(&format!("{out}.kernels"))?);
    let mut header = format!(
        "{KERNELS_SCHEMA}\nfs_hz {fs_hz:e}\nlatency_samples {latency}\nsources {}\n",
        sources.len()
    );
    for n in &mesh.names {
        header += &format!("source {n}\n");
    }
    header += &format!("receivers {}\n", receivers.len());
    for r in &receivers {
        header += &format!(
            "receiver {} {:e} {:e} {:e}\n",
            r.id, r.position_m[0], r.position_m[1], r.position_m[2]
        );
    }
    header += &format!("kernels {}\ndata\n", kernels.len());
    let mut bytes = header.into_bytes();
    for k in &kernels {
        bytes.extend_from_slice(&(k.input as u64).to_le_bytes());
        bytes.extend_from_slice(&((k.output / 4) as u64).to_le_bytes());
        bytes.extend_from_slice(&(k.integer_delay_samples as u64).to_le_bytes());
        bytes.extend_from_slice(&(k.taps.len() as u64).to_le_bytes());
        for t in &k.taps {
            bytes.extend_from_slice(&t.to_le_bytes());
        }
    }
    file.write_all(&bytes)
        .and_then(|()| file.flush())
        .map_err(|e| format!("kernels write: {e}"))?;
    let ladder: Vec<String> = baked
        .ladder
        .iter()
        .map(|r| {
            format!(
                "{{\"n_fft\":{},\"tail_energy_fraction\":{:e},\"wrap_energy_fraction\":{:e},\"dtft_relative_change\":{}}}",
                r.n_fft,
                r.tail_energy_fraction,
                r.wrap_energy_fraction,
                r.dtft_relative_change.map_or("null".into(), |v| format!("{v:e}"))
            )
        })
        .collect();
    let apertures: Vec<String> = mesh
        .names
        .iter()
        .zip(&mesh.patch_areas_m2)
        .map(|(n, a)| format!("{{\"name\":{},\"patch_area_m2\":{a:e}}}", json_str(n)))
        .collect();
    let report = format!(
        "{{\"schema\":\"frankensim-aperture-reobservation-bake-v1\",\"body_blake3\":\"{}\",\"operator_blake3\":\"{}\",\"declaration_blake3\":\"{}\",\"panels\":{},\"density_kg_m3\":{:e},\"sound_speed_m_s\":{:e},\"fs_hz\":{fs_hz:e},\"pass_band_upper_hz\":{pass:e},\"taper_stop_hz\":{stop:e},\"filter_latency_samples\":{latency},\"solves\":{},\"seconds\":{:.1},\"producer_uncertainty\":\"unresolved: compare panel-ladder rungs\",\"apertures\":[{}],\"ladder\":[{}]}}\n",
        fs_blake3::hash_domain("frankensim-lathed-aperture-body-v1", body_text.as_bytes()).to_hex(),
        obs.operator_hash().to_hex(),
        baked.declaration_hash.to_hex(),
        mesh.surface.areas().len(),
        body.medium.density,
        body.medium.sound_speed,
        keys.len(),
        t0.elapsed().as_secs_f64(),
        apertures.join(","),
        ladder.join(",")
    );
    create(&format!("{out}.json"))?
        .write_all(report.as_bytes())
        .map_err(|e| format!("report write: {e}"))?;
    println!("{}", report.trim_end());
    Ok(())
}

/// Split a "...\ndata\n" text header from its binary payload.
fn split_header(bytes: &[u8], what: &str) -> Res<(String, usize)> {
    let end = bytes
        .windows(6)
        .position(|w| w == b"\ndata\n")
        .ok_or_else(|| format!("{what}: no data line"))?
        + 6;
    let header =
        std::str::from_utf8(&bytes[..end]).map_err(|_| format!("{what}: header is not text"))?;
    Ok((header.to_string(), end))
}
fn u64_at(bytes: &[u8], at: &mut usize) -> Res<u64> {
    let v = bytes
        .get(*at..*at + 8)
        .ok_or("kernels: truncated")?
        .try_into()
        .map_err(|_| "kernels: truncated")?;
    *at += 8;
    Ok(u64::from_le_bytes(v))
}

fn wav_f32(path: &str, rate: u32, samples: &[f64]) -> Res<()> {
    let data = (samples.len() * 4) as u32;
    let mut b = Vec::with_capacity(44 + samples.len() * 4);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&3u16.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&(rate * 4).to_le_bytes());
    b.extend_from_slice(&4u16.to_le_bytes());
    b.extend_from_slice(&32u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data.to_le_bytes());
    for &s in samples {
        b.extend_from_slice(&(s as f32).to_le_bytes());
    }
    create(path)?
        .write_all(&b)
        .map_err(|e| format!("{path}: {e}"))
}

fn replay(args: &[String]) -> Res<()> {
    let [kernels_path, flows_path, bind_path, out_dir] = [&args[0], &args[1], &args[2], &args[3]];
    let mut kbytes = Vec::new();
    std::fs::File::open(kernels_path)
        .and_then(|mut f| f.read_to_end(&mut kbytes))
        .map_err(|e| format!("{kernels_path}: {e}"))?;
    let (kheader, mut at) = split_header(&kbytes, "kernels")?;
    let mut lines = kheader.lines();
    if lines.next() != Some(KERNELS_SCHEMA) {
        return Err("kernels: wrong schema".into());
    }
    let (mut fs_hz, mut latency, mut sources, mut receivers, mut count) =
        (0.0, 0usize, Vec::new(), Vec::new(), 0usize);
    for line in lines {
        let f: Vec<&str> = line.split(' ').collect();
        match f[0] {
            "fs_hz" => fs_hz = num(f[1], "fs_hz")?,
            "latency_samples" => latency = f[1].parse().map_err(|_| "latency")?,
            "source" => sources.push(f[1].to_string()),
            "receiver" => receivers.push(f[1].to_string()),
            "kernels" => count = f[1].parse().map_err(|_| "kernels")?,
            _ => {}
        }
    }
    let mut kernels = Vec::with_capacity(count);
    for _ in 0..count {
        let input = u64_at(&kbytes, &mut at)? as usize;
        let output = u64_at(&kbytes, &mut at)? as usize;
        let integer_delay_samples = u64_at(&kbytes, &mut at)? as usize;
        let n = u64_at(&kbytes, &mut at)? as usize;
        let taps = (0..n)
            .map(|_| u64_at(&kbytes, &mut at).map(f64::from_bits))
            .collect::<Res<Vec<f64>>>()?;
        kernels.push(FirKernel {
            input,
            output,
            integer_delay_samples,
            taps,
        });
    }
    if at != kbytes.len() {
        return Err("kernels: trailing bytes".into());
    }
    let flows = read_flows(flows_path)?;
    let mech_hz = flows.rate;
    let ratio = mech_hz / fs_hz;
    if !(ratio >= 1.0 && ratio.fract() == 0.0) {
        return Err(format!(
            "flows at {mech_hz} Hz do not decimate to {fs_hz} Hz by an integer"
        ));
    }
    let ratio = ratio as usize;
    let frames = flows.frames();
    let mut column_of_source = vec![None; sources.len()];
    for (column, source) in flows.bind(&read_text(bind_path)?, &sources)? {
        column_of_source[source] = Some(column);
    }
    // Blackman-windowed sinc, cutoff at 0.42 of the output rate's band.
    let cutoff = 0.42 * fs_hz / mech_hz;
    let half = (DECIMATION_TAPS / 2) as f64;
    let mut lowpass: Vec<f64> = (0..DECIMATION_TAPS)
        .map(|i| {
            let t = i as f64 - half;
            let sinc = if t == 0.0 {
                2.0 * cutoff
            } else {
                (core::f64::consts::TAU * cutoff * t).sin() / (core::f64::consts::PI * t)
            };
            let w = core::f64::consts::TAU * i as f64 / (DECIMATION_TAPS - 1) as f64;
            sinc * (0.42 - 0.5 * w.cos() + 0.08 * (2.0 * w).cos())
        })
        .collect();
    let gain: f64 = lowpass.iter().sum();
    lowpass.iter_mut().for_each(|v| *v /= gain);
    let outputs = frames / ratio;
    let mut fir = ObservationFir::new(sources.len(), receivers.len(), kernels)
        .map_err(|e| format!("observer: {e}"))?;
    let mut pressure = vec![Vec::with_capacity(outputs); receivers.len()];
    let mut input = vec![0.0; sources.len()];
    for n in 0..outputs {
        let centre = n * ratio;
        for (s, column) in column_of_source.iter().enumerate() {
            input[s] = column.map_or(0.0, |c| {
                lowpass
                    .iter()
                    .enumerate()
                    .filter_map(|(i, h)| {
                        (centre + i)
                            .checked_sub(DECIMATION_TAPS / 2)
                            .filter(|&f| f < frames)
                            .map(|f| h * flows.sample(f, c))
                    })
                    .sum()
            });
        }
        let y = fir.step(&input).map_err(|e| format!("replay: {e}"))?;
        for (r, v) in y.into_iter().enumerate() {
            pressure[r].push(v);
        }
    }
    std::fs::create_dir(out_dir).map_err(|e| format!("{out_dir}: {e}"))?;
    let mut rows = Vec::new();
    for (id, p) in receivers.iter().zip(&pressure) {
        wav_f32(&format!("{out_dir}/{id}.wav"), fs_hz as u32, p)?;
        let rms = (p.iter().map(|v| v * v).sum::<f64>() / p.len().max(1) as f64).sqrt();
        rows.push(format!(
            "{{\"receiver\":{},\"rms_pa\":{rms:e}}}",
            json_str(id)
        ));
    }
    let report = format!(
        "{{\"schema\":\"frankensim-aperture-reobservation-replay-v1\",\"kernels\":{},\"flows\":{},\"mechanics_rate_hz\":{mech_hz:e},\"output_rate_hz\":{fs_hz:e},\"frames\":{frames},\"output_samples\":{outputs},\"decimation\":\"Blackman-windowed sinc, {DECIMATION_TAPS} taps at the mechanics clock, cutoff 0.42 fs_out, unit DC gain, centred (zero phase); first output sample is mechanical frame 0\",\"observation_latency_samples\":{latency},\"receivers\":[{}]}}\n",
        json_str(kernels_path),
        json_str(flows_path),
        rows.join(",")
    );
    create(&format!("{out_dir}/replay.json"))?
        .write_all(report.as_bytes())
        .map_err(|e| format!("report: {e}"))?;
    println!("{}", report.trim_end());
    Ok(())
}

struct Flows {
    rate: f64,
    nodes: Vec<String>,
    mouth: Option<usize>,
    data: Vec<f64>,
}

impl Flows {
    fn frames(&self) -> usize {
        self.data.len() / self.nodes.len()
    }

    fn sample(&self, frame: usize, column: usize) -> f64 {
        self.data[frame * self.nodes.len() + column]
    }

    // Every recorded flow drives exactly one aperture. Extra body apertures
    // can remain rigid. Preserve bind order for the harmonic reduction.
    fn bind(&self, text: &str, sources: &[String]) -> Res<Vec<(usize, usize)>> {
        let mut bound = Vec::new();
        for line in text
            .lines()
            .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        {
            let f = fields(line);
            let ["bind", node, name] = f.as_slice() else {
                return Err(format!("bind: malformed row {line:?}"));
            };
            let column = if *node == "MOUTH" {
                self.mouth
            } else {
                self.nodes.iter().position(|n| n == *node)
            }
            .ok_or_else(|| format!("bind: node {node} is not in the flow file"))?;
            let aperture = sources
                .iter()
                .position(|s| s == *name)
                .ok_or_else(|| format!("bind: aperture {name} is not in the body"))?;
            if bound.iter().any(|&(c, a)| c == column || a == aperture) {
                return Err(format!("bind: repeated node or aperture in {line:?}"));
            }
            bound.push((column, aperture));
        }
        if bound.len() != self.nodes.len() {
            return Err("bind: every tapped aperture must be bound exactly once".into());
        }
        Ok(bound)
    }
}

fn read_flows(path: &str) -> Res<Flows> {
    parse_flows(&std::fs::read(path).map_err(|e| format!("{path}: {e}"))?)
}

fn parse_flows(bytes: &[u8]) -> Res<Flows> {
    let (header, start) = split_header(bytes, "flows")?;
    let mut lines = header.lines();
    let (expect_labium, expect_work) = match lines.next() {
        Some(FLOWS_SCHEMA) => (false, false),
        Some(LABIUM_SCHEMA) => (true, false),
        Some(WORK_SCHEMA) => (true, true),
        _ => return Err("flows: wrong schema".into()),
    };
    let (mut rate, mut frames, mut nodes, mut mouth) = (0.0, 0usize, Vec::new(), None);
    let (mut labium, mut work) = (false, false);
    while let Some(line) = lines.next() {
        let f: Vec<_> = line.split_whitespace().collect();
        match f.as_slice() {
            ["mechanics_rate_hz", hz] => rate = num(hz, "mechanics rate")?,
            ["window_frames", n] => frames = n.parse().map_err(|_| "flows: window_frames")?,
            [
                "aperture",
                role @ ("mouth" | "outlet"),
                "node",
                node,
                "center_m",
                _,
                _,
            ] => {
                if nodes.iter().any(|n: &String| n == *node)
                    || (*role == "mouth" && mouth.replace(nodes.len()).is_some())
                {
                    return Err(format!("flows: duplicate aperture {line:?}"));
                }
                nodes.push((*node).to_owned());
            }
            [
                "labium",
                "values",
                "eta_m",
                "offset_m",
                "f64le",
                "after_apertures_per_mechanical_frame",
            ] if !labium => labium = true,
            ["work", ..] if expect_work && labium && !work && line == WORK_LAYOUT => {
                if lines.next() != Some(WORK_VALUES) {
                    return Err("flows: unexpected mouth work channels".into());
                }
                work = true;
            }
            ["aperture", ..] | ["labium", "values", ..] | ["work", ..] => {
                return Err(format!("flows: malformed row {line:?}"));
            }
            _ => {}
        }
    }
    let width = nodes.len();
    // v3 repeats the inlet flow with the opposite sign. Keep the entire
    // diagnostic suffix out of the source matrix, including this duplicate.
    let extra = 2 * usize::from(labium) + 18 * usize::from(work);
    let stride = (width + extra) * 8;
    let payload = &bytes[start..];
    if width == 0 || rate <= 0.0 || labium != expect_labium || work != expect_work {
        return Err("flows: missing apertures, invalid rate or inconsistent channel layout".into());
    }
    if frames == 0 || frames.checked_mul(stride) != Some(payload.len()) {
        return Err("flows: payload does not match the declared frame count".into());
    }
    let mut data = Vec::with_capacity(frames * width);
    for row in payload.chunks_exact(stride) {
        for bytes in row[..width * 8].chunks_exact(8) {
            let flow = f64::from_le_bytes(bytes.try_into().expect("8 bytes"));
            if !flow.is_finite() {
                return Err("flows: nonfinite volume flow".into());
            }
            data.push(flow);
        }
    }
    Ok(Flows {
        rate,
        nodes,
        mouth,
        data,
    })
}

/// Steady-state partials only: the complex amplitude of every bound aperture's
/// flow at each harmonic of the tone, and the exterior pressure those flows
/// radiate to every receiver through the same exterior as `bake` at the
/// partial frequencies alone.
fn harmonics(args: &[String]) -> Res<()> {
    let [body_path, receivers_path, flows_path, bind_path, out] =
        [&args[0], &args[1], &args[2], &args[3], &args[4]];
    let nominal = num(flag(args, "--f0-nominal")?, "--f0-nominal")?;
    let band = num(flag(args, "--band")?, "--band")?;
    if nominal <= 0.0 || band <= 0.0 {
        return Err("--f0-nominal and --band must be positive".into());
    }
    let window: Vec<f64> = flag(args, "--window")?
        .split(',')
        .map(|v| num(v, "--window"))
        .collect::<Res<_>>()?;
    let clearance = num(flag(args, "--clearance")?, "--clearance")?;
    let threads: usize = flag(args, "--threads")?.parse().map_err(|_| "--threads")?;
    let body_text = read_text(body_path)?;
    let body = parse_body(&body_text)?;
    let has_sh_budget = args.iter().any(|a| a == "--sh-kernel-evaluations");
    let directivity = if args.iter().any(|a| a == "--sh-order") {
        if body.solver.is_none() {
            return Err("--sh-order requires a body solver row".into());
        }
        let l_max = flag(args, "--sh-order")?
            .parse::<usize>()
            .ok()
            .filter(|&l| l <= MAX_SH_DEGREE)
            .ok_or_else(|| format!("--sh-order must be between 0 and {MAX_SH_DEGREE}"))?;
        let maximum_kernel_evaluations = if has_sh_budget {
            flag(args, "--sh-kernel-evaluations")?
                .parse::<usize>()
                .ok()
                .filter(|&n| n > 0)
                .ok_or("--sh-kernel-evaluations requires a positive integer")?
        } else {
            DEFAULT_SH_KERNEL_EVALUATIONS
        };
        Some(IterativeDirectivityOptions {
            l_max,
            angular: DirectivityProjectionOptions::default(),
            maximum_kernel_evaluations,
            maximum_combined_entries: MAX_OBSERVATION_ENTRIES,
        })
    } else {
        if has_sh_budget {
            return Err("--sh-kernel-evaluations requires --sh-order".into());
        }
        None
    };
    let receivers = parse_receivers(&read_text(receivers_path)?)?;
    let mesh = body.mesh()?;
    let flows = read_flows(flows_path)?;
    let rate = flows.rate;
    let width = flows.nodes.len();
    // Bound apertures are the sources, in BIND order; the rest stays rigid.
    let bound = flows.bind(&read_text(bind_path)?, &mesh.names)?;
    let sources: Vec<SourceId> = bound
        .iter()
        .map(|&(_, a)| SourceId::ApertureVolumeFlow(mesh.names[a].clone()))
        .collect();
    let traces: Vec<Vec<f64>> = bound.iter().map(|&(_, a)| mesh.traces[a].clone()).collect();
    // Hann-windowed DFT over the steady window, normalised to peak amplitude.
    let [start, end] = window.as_slice() else {
        return Err("--window requires a start and end time".into());
    };
    let (n0, n1) = ((start * rate) as usize, (end * rate) as usize);
    let frames = flows.frames();
    if !(n0 < n1 && n1 <= frames) {
        return Err("--window must be two increasing times inside the flow record".into());
    }
    let len = n1 - n0;
    let hann: Vec<f64> = (0..len)
        .map(|i| 0.5 - 0.5 * fs_math::det::cos(core::f64::consts::TAU * i as f64 / len as f64))
        .collect();
    let gain = 2.0 / hann.iter().sum::<f64>();
    // e^{-i w n} by rotation, re-synchronised exactly every 4096 samples.
    let dft = |column: usize, f: f64| {
        let w = core::f64::consts::TAU * f / rate;
        let step = C64::new(fs_math::det::cos(w), -fs_math::det::sin(w));
        let mut sum = C64::ZERO;
        let mut rot = C64::ZERO;
        for (i, h) in hann.iter().enumerate() {
            let n = n0 + i;
            if i % 4096 == 0 {
                let phase = w * n as f64;
                rot = C64::new(fs_math::det::cos(phase), -fs_math::det::sin(phase));
            }
            sum = sum + rot * C64::new(flows.sample(n, column) * h, 0.0);
            rot = rot * step;
        }
        C64::new(sum.re * gain, sum.im * gain)
    };
    let energy = |f: f64| (0..width).map(|c| dft(c, f).norm_sq()).sum::<f64>();
    let peak = |lo: f64, hi: f64, steps: usize| {
        (0..=steps)
            .map(|i| lo + (hi - lo) * i as f64 / steps as f64)
            .map(|f| (f, energy(f)))
            .fold((lo, -1.0), |best, x| if x.1 > best.1 { x } else { best })
            .0
    };
    let coarse = peak(0.8 * nominal, 1.25 * nominal, 450);
    let step = 0.45 * nominal / 450.0;
    let f0 = peak(coarse - step, coarse + step, 200);
    // Each partial at its own energy peak within +-0.3 % of k f0.
    let mut partials = Vec::new();
    for k in 1.. {
        let guess = k as f64 * f0;
        if guess > band {
            break;
        }
        let frequency = peak(0.997 * guess, 1.003 * guess, 60);
        // The exp(-i omega t) flow phasor is the conjugate of the DFT.
        let drives: Vec<C64> = bound
            .iter()
            .map(|&(column, _)| dft(column, frequency).conj())
            .collect();
        partials.push((k, frequency, drives));
    }
    let obs = body.observe(
        &mesh.surface,
        &sources,
        &traces,
        &receivers,
        ObservationRun {
            clearance,
            highest_hz: partials.last().map_or(band, |(_, f, _)| *f),
            threads,
        },
    )?;
    eprintln!(
        "panels {} sources {width} receivers {} f0 {f0:.4} Hz partials {}",
        mesh.surface.areas().len(),
        receivers.len(),
        partials.len()
    );
    let t0 = Instant::now();
    let solved = solve_frequencies(partials.len(), obs.frequency_workers(threads), |index| {
        let (k, frequency, drives) = &partials[index];
        let row = obs
            .harmonic(
                core::f64::consts::TAU * frequency,
                directivity.map(|options| (options, drives.as_slice())),
            )
            .map_err(|e| format!("solve: {e}"));
        eprintln!("partial {k} done at {:.0} s", t0.elapsed().as_secs_f64());
        (index, row)
    });
    let mut rows = vec![None; partials.len()];
    for (i, row) in solved {
        rows[i] = Some(row?);
    }
    // exp(-i w t) phasors: a real flow q(t) = Re(Q e^{-i w t}) has Q = conj(DFT).
    let mut text = format!(
        "frankensim-aperture-harmonics-v1\n# body {body_path} ({} panels), receivers {receivers_path}, flows {flows_path}, bind {bind_path}\n# operator_blake3 {}\n# window_s {} {}; partial amplitudes are peak values of exp(-i w t) phasors; p_rms_pa = |P| / sqrt(2)\nf0_hz\t{f0:?}\nkind\tpartial\tf_hz\tname\tmagnitude\tphase_rad\n",
        mesh.surface.areas().len(),
        obs.operator_hash().to_hex(),
        window[0],
        window[1]
    );
    let contributions = args.iter().any(|a| a == "--contributions");
    if contributions {
        text += "# contribution\tpartial\tf_hz\treceiver\taperture\trms_pa\tphase_rad\n";
    }
    if let Some(options) = directivity {
        text += &format!(
            "# sh magnitudes are peak Pa m in the complex orthonormal basis. captured_fraction is angular power retained. kernel_evaluations_per_partial={}\n",
            options.maximum_kernel_evaluations
        );
    }
    for (i, (k, f, q)) in partials.iter().enumerate() {
        let (row, directivity) = rows[i].as_ref().ok_or("missing solve")?;
        for (s, &(_, a)) in bound.iter().enumerate() {
            text += &format!(
                "flow\t{k}\t{f:?}\t{}\t{:?}\t{:?}\n",
                mesh.names[a],
                q[s].norm_sq().sqrt(),
                fs_math::det::atan2(q[s].im, q[s].re)
            );
        }
        for (r, receiver) in receivers.iter().enumerate() {
            let mut p = C64::ZERO;
            for (s, qs) in q.iter().enumerate() {
                let term = row[(s * receivers.len() + r) * 4] * *qs;
                p = p + term;
                if contributions {
                    text += &format!(
                        "contribution\t{k}\t{f:?}\t{}\t{}\t{:?}\t{:?}\n",
                        receiver.id,
                        mesh.names[bound[s].1],
                        term.norm_sq().sqrt() / core::f64::consts::SQRT_2,
                        fs_math::det::atan2(term.im, term.re)
                    );
                }
            }
            text += &format!(
                "pressure\t{k}\t{f:?}\t{}\t{:?}\t{:?}\n",
                receiver.id,
                p.norm_sq().sqrt() / core::f64::consts::SQRT_2,
                fs_math::det::atan2(p.im, p.re)
            );
        }
        if let Some(table) = directivity {
            text += &format!(
                "# sh_partial {k} captured_fraction {:?}\n",
                table.captured_fraction
            );
            for l in 0..=table.l_max {
                for m in -(l as i64)..=l as i64 {
                    let a = table.coefficient(l, m);
                    text += &format!(
                        "sh\t{k}\t{f:?}\tl={l} m={m}\t{:?}\t{:?}\n",
                        a.norm_sq().sqrt(),
                        fs_math::det::atan2(a.im, a.re)
                    );
                }
            }
        }
    }
    create(out)?
        .write_all(text.as_bytes())
        .map_err(|e| format!("{out}: {e}"))?;
    eprintln!("wrote {out} in {:.0} s", t0.elapsed().as_secs_f64());
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("bake") if args.len() >= 4 => bake(&args[1..]),
        Some("replay") if args.len() == 5 => replay(&args[1..]),
        Some("harmonics") if args.len() >= 6 => harmonics(&args[1..]),
        _ => Err("usage: reobserve_apertures bake BODY RECEIVERS OUT --fs HZ --pass HZ --stop HZ --latency N --fft N1,N2,N3,N4 --clearance M --threads N [--samples CACHE] [--only NAME,...]\n       reobserve_apertures replay KERNELS FLOWS BIND OUTDIR\n       reobserve_apertures harmonics BODY RECEIVERS FLOWS BIND OUT.tsv --f0-nominal HZ --band HZ --window S0,S1 --clearance M --threads N [--contributions] [--sh-order L [--sh-kernel-evaluations N]]".into()),
    };
    if let Err(e) = result {
        eprintln!("reobserve_apertures: {e}");
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g3_frequency_refusal_stops_work_without_reordering_the_table() {
        let failed = solve_frequencies(196, 1, |i| {
            assert_eq!(i, 195);
            (i, Err::<(), _>("under-resolved".into()))
        });
        assert_eq!(failed, [(195, Err("under-resolved".into()))]);

        let mut values = solve_frequencies(7, 3, |i| (i, Ok(i * i)));
        values.sort_by_key(|row| row.0);
        assert_eq!(values, (0..7).map(|i| (i, Ok(i * i))).collect::<Vec<_>>());
    }

    #[test]
    fn g3_labium_and_work_channels_never_enter_the_radiated_flows() {
        for schema in [FLOWS_SCHEMA, LABIUM_SCHEMA, WORK_SCHEMA] {
            let labium = schema != FLOWS_SCHEMA;
            let mut tap = format!(
                "{schema}\nmechanics_rate_hz 288000\noutput_rate_hz 48000\n\
                window_frames 2\naperture outlet node 41 center_m 0 0\n\
                aperture mouth node 0 center_m -0.6425 0\n\
                values outward_volume_flow_m3_s f64le aperture_order_per_mechanical_frame\n"
            )
            .into_bytes();
            if labium {
                tap.extend_from_slice(
                    b"labium values eta_m offset_m f64le after_apertures_per_mechanical_frame\n\
                    labium cut_half_width_m 8e-4\nlabium forced_jet_half_width_m none\n",
                );
            }
            if schema == WORK_SCHEMA {
                tap.extend_from_slice(format!("{WORK_LAYOUT}\n{WORK_VALUES}\n").as_bytes());
            }
            tap.extend_from_slice(b"data\n");
            let header_len = tap.len();
            for q in [1e-5f64, -2e-5] {
                tap.extend_from_slice(&q.to_le_bytes());
                tap.extend_from_slice(&(-q).to_le_bytes());
                if labium {
                    tap.extend_from_slice(&0.002f64.to_le_bytes());
                    tap.extend_from_slice(&0.00029f64.to_le_bytes());
                }
                if schema == WORK_SCHEMA {
                    for i in 0..18 {
                        tap.extend_from_slice(&(q + f64::from(i)).to_le_bytes());
                    }
                }
            }
            let flows = parse_flows(&tap).unwrap();
            assert_eq!(flows.frames(), 2);
            assert_eq!(flows.data, [1e-5, -1e-5, -2e-5, 2e-5]);
            let names = ["mouth".to_string(), "foot".to_string()];
            assert_eq!(
                flows
                    .bind("bind\tMOUTH\tmouth\nbind\t41\tfoot", &names)
                    .unwrap(),
                [(1, 0), (0, 1)]
            );
            assert!(
                flows
                    .bind("bind\tMOUTH\tmouth\nbind\t0\tfoot", &names)
                    .is_err()
            );
            assert!(flows.bind("bind\t0\tfoot\nbind\t41\tfoot", &names).is_err());
            assert!(parse_flows(&tap[..tap.len() - 1]).is_err());
            // Even a missing whole frame must fail before any WAV is written.
            assert!(parse_flows(&tap[..header_len + (tap.len() - header_len) / 2]).is_err());
            if schema == WORK_SCHEMA {
                let field = tap.windows(8).position(|w| w == b"inlet_pa").unwrap();
                tap[field] = b'x';
                assert!(parse_flows(&tap).is_err());
            }
        }
    }

    const BODY: &str = "frankensim-lathed-aperture-body-v1\n\
medium\t1.2\t343.0\n\
around\t12\n\
axial_step_m\t0.009\n\
aperture_step_m\t0.003\n\
profile\t0.0\t0.0073\n\
profile\t0.051\t0.0073\n\
wall\topening\t0.024\t0.0\t0.003\n\
end\tmouth\t0.0073\n\
solver\titerative\t4\t128\t1e-10\n";
    const FLOOR: &str = "rigid_floor\t-0.05\t0\t0\t1\t0\t0\t0.05\n";

    fn receiver(id: &str, position_m: [f64; 3]) -> ReceiverSpec {
        ReceiverSpec {
            id: id.into(),
            position_m,
        }
    }

    #[test]
    fn sample_binding_preserves_receiver_position_and_order() {
        let operator = ContentHash([1; 32]);
        let mut receivers = [
            receiver("left", [0.45, 0.12, 0.2]),
            receiver("right", [0.3, 0.04, 0.1]),
        ];
        let binding = sample_binding(operator, &receivers);
        receivers[0].id = "renamed".into();
        assert_eq!(binding, sample_binding(operator, &receivers));
        receivers[0].position_m[0] += 0.02;
        assert_ne!(binding, sample_binding(operator, &receivers));
        receivers[0].position_m[0] = 0.45;
        receivers.swap(0, 1);
        assert_ne!(binding, sample_binding(operator, &receivers));
    }

    #[test]
    fn rigid_floor_matches_independent_aperture_drives() {
        let body = parse_body(&format!("{BODY}{FLOOR}")).unwrap();
        let reference_body = parse_body(BODY).unwrap();
        let mesh = body.mesh().unwrap();
        let trace = &mesh.traces[0];
        let (real, image) = trace.split_at(trace.len() / 2);
        assert_eq!(real, image);
        let half_panels = real.len();
        let drives = [
            SourceId::ApertureVolumeFlow("opening".into()),
            SourceId::ApertureVolumeFlow("image".into()),
        ];
        let mut reference_traces = vec![vec![0.0; trace.len()]; 2];
        for (i, &velocity) in real.iter().enumerate() {
            reference_traces[0][i] = 2.0 * velocity;
            reference_traces[1][i + half_panels] = 2.0 * velocity;
        }
        let receivers = [
            receiver("plane", [-0.05, 0.046, 0.012]),
            receiver("air", [0.091, 0.025, 0.02]),
        ];
        let run = || ObservationRun {
            clearance: 0.01,
            highest_hz: 150.0,
            threads: 1,
        };
        let observer = body
            .observe(
                &mesh.surface,
                &drives[..1],
                &mesh.traces[..1],
                &receivers,
                run(),
            )
            .unwrap();
        let reference = reference_body
            .observe(&mesh.surface, &drives, &reference_traces, &receivers, run())
            .unwrap();
        let omega = core::f64::consts::TAU * 125.0;
        let options = IterativeDirectivityOptions {
            l_max: 2,
            angular: DirectivityProjectionOptions::default(),
            maximum_kernel_evaluations: DEFAULT_SH_KERNEL_EVALUATIONS,
            maximum_combined_entries: MAX_OBSERVATION_ENTRIES,
        };
        let (transfer, directivity) = observer
            .harmonic(omega, Some((options, &[C64::ONE])))
            .unwrap();
        let (reference_transfer, reference_directivity) = reference
            .harmonic(omega, Some((options, &[C64::ONE, C64::ONE])))
            .unwrap();
        let expected: Vec<_> = (0..transfer.len())
            .map(|i| reference_transfer[i] + reference_transfer[i + transfer.len()])
            .collect();
        let pressure_scale = expected[0].abs().max(expected[4].abs());
        let gradient_scale = expected[1..4]
            .iter()
            .chain(&expected[5..8])
            .map(|v| v.abs())
            .fold(0.0, f64::max);
        assert!(pressure_scale > 0.0 && gradient_scale > 0.0);
        for (i, (value, exact)) in transfer.into_iter().zip(expected).enumerate() {
            let scale = if i % 4 == 0 {
                pressure_scale
            } else {
                gradient_scale
            };
            let error = (value - exact).abs() / scale;
            assert!(error <= 1e-6, "receiver component {i}: error={error:e}");
            if i == 1 {
                assert!(value.abs() / gradient_scale <= 1e-6);
            }
        }
        let expected_coefficients = reference_directivity.unwrap().coefficients;
        let scale = expected_coefficients
            .iter()
            .map(|a| a.abs())
            .fold(0.0, f64::max);
        assert!(scale > 0.0);
        for (a, b) in directivity
            .unwrap()
            .coefficients
            .iter()
            .zip(&expected_coefficients)
        {
            assert!((*a - *b).abs() / scale <= 1e-6);
        }
    }

    #[test]
    fn rigid_floor_clearance_is_inclusive_and_receivers_stay_on_physical_side() {
        let body = parse_body(&format!("{BODY}{FLOOR}")).unwrap();
        let mesh = body.mesh().unwrap();
        let too_close = FLOOR.replace("\t0.05\n", "\t0.05000000005\n");
        assert!(
            parse_body(&format!("{BODY}{too_close}"))
                .unwrap()
                .mesh()
                .unwrap_err()
                .contains("breaches the declared rigid-floor clearance")
        );
        let result = body.observe(
            &mesh.surface,
            &[SourceId::ApertureVolumeFlow("opening".into())],
            &mesh.traces[..1],
            &[receiver("below", [-0.051, 0.046, 0.012])],
            ObservationRun {
                clearance: 0.01,
                highest_hz: 150.0,
                threads: 1,
            },
        );
        assert!(
            matches!(result, Err(error) if error.contains("outside the rigid-floor half-space"))
        );
    }
}
