//! The compliance descent loop — THE marquee coupling: physics by
//! fs-cutfem's canonical elasticity operator DIRECTLY on the evolving [`GridSdf`]
//! (zero meshing, ever), shape velocity `v_n = w − ℓ` from the energy
//! density (grow where strain energy exceeds the volume multiplier,
//! shrink where it doesn't), Sobolev-smoothed through fs-adjoint's
//! Riesz step, extended off the interface, advected by WENO5 normal
//! flow, redistanced with drift audits, and — on schedule — hole
//! nucleation by topological derivative. Volume rides an augmented
//! Lagrangian multiplier; every iteration ledgers compliance, volume,
//! multiplier, audits, events, and an FNV snapshot hash of φ.

use crate::fim::{RedistanceAudit, redistance};
use crate::gridsdf::GridSdf;
use crate::topder::{NucleationEvent, topological_derivative};
use crate::veloext::extend_velocity;
use crate::weno::{Velocity, advect, build_band};
use fs_cutfem::quad::cut_cell_rules;
use fs_cutfem::{
    BoundaryTraction, CutElasticity, CutElasticitySolution, CutFemError, CutSdf, DesignBoxEdge,
    EdgeBand, MAX_PLANE_STRAIN_STIFFNESS_RATIO, Quadtree,
};
use fs_material::IsotropicElastic;
use std::fmt::Write as _;

const MATERIAL_STRAIN_LIMIT: f64 = 1.0;
pub(crate) const SOLVER_TOL: f64 = 1e-12;
pub(crate) const SOLVER_MAX_ITERS: usize = 60_000;

/// A smallest member width and the step from which it is held. Before that step
/// the run is the one without a width, so the layout is found freely. At that
/// step every narrower member is widened or removed, whichever leaves the
/// stiffer plate. No hole opens from then on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeldWidth {
    /// Smallest member width [box units]: at least two cells, at most 0.5.
    pub width: f64,
    /// First step that holds it. A run that ends earlier does not.
    pub from_step: usize,
}

impl HeldWidth {
    /// Hold `width` over the last quarter of a run of `steps` steps.
    #[must_use]
    pub const fn over_last_quarter(width: f64, steps: usize) -> Self {
        Self { width, from_step: steps - steps.div_ceil(4) }
    }
}

/// Optimizer controls.
#[derive(Debug, Clone, Copy)]
pub struct OptimizeSettings {
    /// Grid level (cells per side = 2^level; GridSdf n must match).
    pub level: u32,
    /// Target volume fraction of the design box.
    pub volfrac: f64,
    /// Descent iterations.
    pub iterations: usize,
    /// Narrow band half-width in cells.
    pub band_cells: f64,
    /// Interface travel per iteration, in cells.
    pub move_cells: f64,
    /// Volume multiplier ℓ recorded before the first step. It steers nothing: the
    /// optimizers read their multiplier off the boundary and hold the area with a
    /// schedule.
    pub ell0: f64,
    /// Former multiplier gain. Checked, but no optimizer uses it.
    pub mu_al: f64,
    /// Sobolev smoothing α (≈ h²·scale).
    pub sobolev_alpha: f64,
    /// Nucleation period (0 disables).
    pub nucleation_period: usize,
    /// Nucleation hole radius (in cells).
    pub hole_radius_cells: f64,
    /// Young's modulus, in the unit of the load; must be finite and positive.
    /// The solve refuses a design whose strain exceeds the small-strain limit, so
    /// the modulus must be large against the load. The default, 1024, keeps the
    /// unit-load cantilevers of this crate below 1 % strain (a modulus of 1 gave
    /// 140 to 516 %). Scaling it by a power of two scales every compliance by the
    /// inverse and leaves the stresses and the design path unchanged.
    pub youngs: f64,
    /// Poisson ratio in the canonical certified plane-strain regime:
    /// `(lambda + 2*mu) / mu <= 4` (equivalently `nu <= 1/3`).
    pub poisson: f64,
    /// Smallest member width; `None` leaves it free. Only the single-load
    /// optimizer holds one. The multi-load and projected optimizers refuse it.
    pub member_width: Option<HeldWidth>,
}

impl Default for OptimizeSettings {
    fn default() -> Self {
        OptimizeSettings {
            level: 5,
            volfrac: 0.5,
            iterations: 25,
            band_cells: 6.0,
            move_cells: 0.5,
            ell0: 0.0,
            mu_al: 4.0,
            sobolev_alpha: 2.0,
            nucleation_period: 8,
            hole_radius_cells: 2.5,
            youngs: 1024.0,
            poisson: 0.3,
            member_width: None,
        }
    }
}

/// The ledgered trajectory.
#[derive(Debug, Clone, Default)]
pub struct OptimizeReport {
    /// Compliance of the successfully evaluated post-evolution geometry per iteration.
    pub compliance: Vec<f64>,
    /// Material volume per iteration.
    pub volume: Vec<f64>,
    /// Multiplier of the area constraint per iteration. In the single-load
    /// optimizer it is the median strain-energy density on the free boundary of
    /// the design the step started from.
    pub ell: Vec<f64>,
    /// Redistancing audits.
    pub audits: Vec<RedistanceAudit>,
    /// Nucleation events.
    pub events: Vec<NucleationEvent>,
    /// FNV-64 hashes of the φ bits per iteration (evolution snapshots).
    pub snapshots: Vec<u64>,
    /// Nodal assignments made to retain the non-design load pad each
    /// iteration. This is intervention evidence, not a convergence metric.
    pub load_pad_nodes: Vec<usize>,
    /// Ledger rows.
    pub rows: Vec<String>,
}

pub(crate) fn fnv(phi: &GridSdf) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for v in phi.nodes() {
        for b in v.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Material area of `{φ < 0}` by certified cut quadrature.
#[must_use]
pub fn material_volume(grid: &Quadtree, phi: &GridSdf) -> f64 {
    let mut vol = 0.0;
    for c in grid.leaves() {
        let (lo, hi) = grid.rect(c);
        let iv = phi.enclose(lo, hi);
        if iv.hi() < 0.0 {
            vol += (hi[0] - lo[0]) * (hi[1] - lo[1]);
        } else if iv.lo() <= 0.0 {
            vol += cut_cell_rules(phi, lo, hi, 2)
                .bulk
                .iter()
                .map(|&(_, w)| w)
                .sum::<f64>();
        }
    }
    vol
}

/// The cantilever fixture: clamp on the left box edge, downward
/// traction band on the right edge around mid-height.
#[derive(Debug, Clone, Copy)]
pub struct Cantilever {
    /// Finite strictly positive traction magnitude.
    pub load: f64,
    /// Finite load-band half-width in `[0, 0.5]`.
    pub band: f64,
}

pub(crate) fn invalid_input(what: impl Into<String>) -> CutFemError {
    CutFemError::InvalidElasticityInput { what: what.into() }
}

pub(crate) fn cantilever_support(fixture: Cantilever) -> Result<EdgeBand, CutFemError> {
    if !(fixture.load.is_finite() && fixture.load > 0.0) {
        return Err(invalid_input(format!(
            "cantilever load magnitude {} must be finite and strictly positive",
            fixture.load
        )));
    }
    EdgeBand::new(DesignBoxEdge::Right, 0.5 - fixture.band, 0.5 + fixture.band).map_err(|error| {
        invalid_input(format!(
            "cantilever load-band half-width {} must be finite and lie in [0, 0.5]: {error}",
            fixture.band
        ))
    })
}

/// Admit a fixed traction band against the complete declared material trace.
///
/// CutFEM may integrate traction on only the active part of a box edge. A
/// design study must retain the whole prescribed load: deleting its support
/// must not count as reducing compliance. The bilinear enclosure visits every
/// crossed lattice interval, including gaps between endpoint/midpoint probes.
/// This is a geometry/load check, not a solve or a structural-stability claim.
///
/// # Errors
/// Refuses nonfinite geometry and absent, cut or uncertain load support.
pub fn require_traction_support(phi: &GridSdf, support: EdgeBand) -> Result<(), CutFemError> {
    if phi.nodes().iter().any(|value| !value.is_finite()) {
        return Err(invalid_input("load support requires finite level-set nodes"));
    }
    let (a, b) = (support.start(), support.end());
    let (lo, hi) = match support.edge() {
        DesignBoxEdge::Bottom => ([a, 0.0], [b, 0.0]),
        DesignBoxEdge::Top => ([a, 1.0], [b, 1.0]),
        DesignBoxEdge::Left => ([0.0, a], [0.0, b]),
        DesignBoxEdge::Right => ([1.0, a], [1.0, b]),
    };
    let enclosure = phi.enclose(lo, hi);
    if !(enclosure.lo().is_finite() && enclosure.hi().is_finite() && enclosure.hi() < 0.0) {
        return Err(invalid_input(format!(
            "the complete {:?} traction band {a}..={b} must lie inside material; absent, cut or uncertain load support cannot be discarded",
            support.edge(),
        )));
    }
    Ok(())
}

/// Admit the cantilever declaration and its complete loaded material trace.
///
/// Returns the same checked band consumed by the canonical elasticity solver.
///
/// # Errors
/// Refuses an invalid load/band or [`require_traction_support`] failure.
pub fn require_cantilever_support(
    phi: &GridSdf,
    fixture: Cantilever,
) -> Result<EdgeBand, CutFemError> {
    let support = cantilever_support(fixture)?;
    require_traction_support(phi, support)?;
    Ok(support)
}

/// Retain a two-cell-deep non-design material pad around the checked load.
///
/// The pad extends one cell past each support endpoint and one cell beyond the
/// design box, so the supported right-edge segment is strictly inside material
/// rather than coincident with the pad boundary. Only the final three lattice
/// columns can change. The caller still receives a fail-closed refusal when its
/// initial geometry cuts the support; this policy repairs only geometry changes
/// made by the optimizer after a successful canonical solve.
pub(crate) fn retain_cantilever_load_pad(phi: &mut GridSdf, support: EdgeBand) -> usize {
    retain_load_pad(phi, support, 2.0 * phi.h())
}

/// [`retain_cantilever_load_pad`] with a pad of the given depth.
pub(crate) fn retain_load_pad(phi: &mut GridSdf, support: EdgeBand, depth: f64) -> usize {
    let n = phi.n();
    let h = phi.h();
    let x_min = 1.0 - depth;
    let x_max = 1.0 + h;
    let y_min = support.start() - h;
    let y_max = support.end() + h;
    let mut changed = 0usize;
    for j in 0..=n {
        for i in 0..=n {
            let [x, y] = phi.pos(i, j);
            let pad = (x_min - x).max(x - x_max).max(y_min - y).max(y - y_max);
            if pad <= 0.0 && pad < phi.node(i, j) {
                *phi.node_mut(i, j) = pad;
                changed += 1;
            }
        }
    }
    changed
}

pub(crate) fn validated_plane_strain_material(
    settings: OptimizeSettings,
) -> Result<(IsotropicElastic, f64, f64), CutFemError> {
    if !(settings.youngs.is_finite() && settings.youngs > 0.0) {
        return Err(invalid_input(format!(
            "optimizer Young's modulus {} must be finite and positive",
            settings.youngs
        )));
    }
    if !(settings.poisson.is_finite() && settings.poisson > -1.0 && settings.poisson < 0.5) {
        return Err(invalid_input(format!(
            "optimizer Poisson ratio {} must lie in (-1, 0.5)",
            settings.poisson
        )));
    }
    let material = IsotropicElastic::new(settings.youngs, settings.poisson, MATERIAL_STRAIN_LIMIT)
        .map_err(|error| invalid_input(format!("optimizer material card was refused: {error}")))?;
    let (lambda, mu) = material.lame();
    let bulk_2d = lambda + mu;
    let stiffness_ratio = (lambda + 2.0 * mu) / mu;
    if !(lambda.is_finite()
        && mu.is_finite()
        && mu > 0.0
        && bulk_2d.is_finite()
        && bulk_2d > 0.0
        && stiffness_ratio.is_finite())
    {
        return Err(invalid_input(
            "optimizer material does not define a finite coercive plane-strain law",
        ));
    }
    if stiffness_ratio > MAX_PLANE_STRAIN_STIFFNESS_RATIO {
        return Err(invalid_input(format!(
            "optimizer plane-strain stiffness ratio (lambda + 2*mu)/mu = {stiffness_ratio} exceeds the certified limit {MAX_PLANE_STRAIN_STIFFNESS_RATIO}"
        )));
    }
    Ok((material, lambda, mu))
}

/// Uniform Q1 mass/stiffness on the full node lattice (Sobolev step).
pub(crate) fn mass_stiffness(n: usize) -> (fs_sparse::Csr, fs_sparse::Csr) {
    #[allow(clippy::cast_precision_loss)]
    let h = 1.0 / n as f64;
    let stride = n + 1;
    let nn = stride * stride;
    let mut mc = fs_sparse::Coo::new(nn, nn);
    let mut kc = fs_sparse::Coo::new(nn, nn);
    // Q1 element matrices on a square of side h (standard closed
    // forms): lumped mass h²/4 per corner; stiffness pattern of the
    // Laplacian.
    let ke = [
        [2.0 / 3.0, -1.0 / 6.0, -1.0 / 3.0, -1.0 / 6.0],
        [-1.0 / 6.0, 2.0 / 3.0, -1.0 / 6.0, -1.0 / 3.0],
        [-1.0 / 3.0, -1.0 / 6.0, 2.0 / 3.0, -1.0 / 6.0],
        [-1.0 / 6.0, -1.0 / 3.0, -1.0 / 6.0, 2.0 / 3.0],
    ];
    for cj in 0..n {
        for ci in 0..n {
            let ids = [
                ci + cj * stride,
                ci + 1 + cj * stride,
                ci + 1 + (cj + 1) * stride,
                ci + (cj + 1) * stride,
            ];
            for (a, &ia) in ids.iter().enumerate() {
                mc.push(ia, ia, 0.25 * h * h);
                for (b, &ib) in ids.iter().enumerate() {
                    kc.push(ia, ib, ke[a][b]);
                }
            }
        }
    }
    (mc.assemble(), kc.assemble())
}

/// Largest material-area change one plain-mode update may target, in the
/// normalized unit square. About one fixed `move_cells` advection's worth of
/// area on the tracked bracket (measured about 0.04 per step, q61wp.16.1).
pub(crate) const AREA_SCHEDULE_STEP: f64 = 0.04;

/// Move a proposed geometry's material area one scheduled step toward the
/// target: `V_k + clamp(V* - V_k, -q, +q)`, via a common nodal offset
/// ([`crate::volume::project_material_volume`]; area quadrature only, no PDE).
///
/// The augmented-Lagrangian multiplier alone cannot converge the area: the
/// velocity is normalized by its maximum, so every update moves the boundary a
/// full `move_cells` step however close the area is, and the multiplier winds
/// up and overshoots in both directions. The schedule bounds each step, cannot
/// overshoot `V*`, and holds it once reached (within 1e-3, ten times inside the
/// study's feasibility band).
pub(crate) fn schedule_material_area(
    phi: &mut GridSdf,
    current_volume: f64,
    settings: OptimizeSettings,
) {
    let target = current_volume
        + (settings.volfrac - current_volume).clamp(-AREA_SCHEDULE_STEP, AREA_SCHEDULE_STEP);
    // A common offset beyond the largest nodal magnitude empties or fills the
    // whole square, so this range always brackets the target. Far-field
    // redistanced values can lie well outside a fixed guess such as 2.
    let reach = phi.nodes().iter().fold(0.0_f64, |m, v| m.max(v.abs())) + 1.0;
    // Best effort: on very coarse grids the cut-quadrature area can jump as a
    // node changes sign, so no offset may meet the tolerance. The projection
    // then publishes nothing (it never partially edits `phi`) and the plain
    // multiplier step stands. Every row still records its measured area, and
    // the study reports feasibility against its own 1%-of-box band.
    let _ = crate::volume::project_material_volume(phi, settings.level, &[], crate::volume::VolumeProjectionSettings {
        target: target.clamp(1e-6, 1.0 - 1e-6),
        tolerance: 1e-3,
        max_shift: reach,
        max_evaluations: 64,
    });
}

/// Interface exchange rate for hole nucleation: the median of `σ:ε = 2w`
/// over valid interface probes (`w` is the sampled strain-energy density).
/// The median resists the stress spikes at the clamp and the load pad.
pub(crate) fn interface_exchange_rate(energy: &[f64], seeded: &[bool]) -> f64 {
    let mut rates: Vec<f64> = energy
        .iter()
        .zip(seeded)
        .filter(|(w, s)| **s && w.is_finite() && **w > 0.0)
        .map(|(w, _)| 2.0 * w)
        .collect();
    if rates.is_empty() {
        return 0.0;
    }
    rates.sort_by(f64::total_cmp);
    rates[rates.len() / 2]
}

/// Speed of each lattice node for one boundary update, in `[-1, 1]`: outward
/// where the material works harder than the typical boundary, inward where it
/// works less.
///
/// At the best layout of a given area every free boundary carries the same
/// strain-energy density, so the driving quantity is the ratio of the local
/// density to the median boundary density, taken as a logarithm and cut off at
/// a factor of `e` either way. Dividing by the LARGEST density instead lets the
/// stress peaks at the clamp and the load pad, tens of times the median, set
/// the step for the whole boundary, which then hardly moves. A constant added
/// to every speed does not matter: [`schedule_material_area`] fixes the area
/// after each move.
///
/// Also returns the median density, which is the multiplier of the area
/// constraint: material moved from where the boundary carries less to where it
/// carries more pays off. All are zero when no boundary carries energy.
pub(crate) fn boundary_speeds(energy: &[f64], seeded: &[bool]) -> (Vec<f64>, f64) {
    let typical = 0.5 * interface_exchange_rate(energy, seeded);
    if !(typical.is_finite() && typical > 0.0) {
        return (vec![0.0; energy.len()], 0.0);
    }
    let speed = |w: &f64| if *w > 0.0 { (w / typical).ln().clamp(-1.0, 1.0) } else { -1.0 };
    (energy.iter().map(speed).collect(), typical)
}

/// Hole centers keep `ρ + h` from every box edge and stay clear of the
/// clamped left strip and the loaded right pad (each widened by `ρ + 2h`).
pub(crate) fn cantilever_nucleation_region(
    radius: f64,
    h: f64,
    support: EdgeBand,
) -> crate::topder::NucleationRegion {
    let guard = radius + 2.0 * h;
    crate::topder::NucleationRegion {
        containment: radius + h,
        keep_out: [
            [0.0, 0.0, guard, 1.0],
            [1.0 - 2.0 * h - guard, support.start() - guard, 1.0, support.end() + guard],
        ],
    }
}

mod engine;
pub use engine::optimize_compliance;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retained_load_pad_is_strict_material_and_replays_without_global_fill() {
        let support =
            EdgeBand::new(DesignBoxEdge::Right, 0.375, 0.625).expect("valid right-edge support");
        let initial = GridSdf::from_fn(8, &|_, y| y - 0.5);
        let mut first = initial.clone();
        let mut replay = initial.clone();

        let changed = retain_cantilever_load_pad(&mut first, support);
        let replay_changed = retain_cantilever_load_pad(&mut replay, support);
        assert!(changed > 0, "fixture must exercise load-pad retention");
        assert_eq!(changed, replay_changed);
        assert_eq!(first.nodes(), replay.nodes());
        assert!(first.value_at([1.0, support.start()]) < 0.0);
        assert!(first.value_at([1.0, support.end()]) < 0.0);
        assert!(
            first
                .enclose([1.0, support.start()], [1.0, support.end()])
                .hi()
                < 0.0,
            "the complete loaded edge band must be strictly inside material"
        );
        assert_eq!(
            first.node(0, 8).to_bits(),
            initial.node(0, 8).to_bits(),
            "load-pad retention must not fill unrelated lattice columns"
        );
    }

    fn beam(level: u32) -> GridSdf {
        GridSdf::from_fn(1usize << level, &|_, y| (y - 0.5).abs() - 0.35)
    }

    fn oracle_compliance(phi: &GridSdf, level: u32) -> f64 {
        let grid = Quadtree::uniform(level);
        let material = IsotropicElastic::new(OptimizeSettings::default().youngs, 0.3, 1.0).expect("fixture material");
        let clamp = |x: f64, _: f64| x < 1e-9;
        let traction = |_: f64, _: f64| [0.0, -1.0];
        CutElasticity {
            grid: &grid, sdf: phi, material: &material,
            nitsche_beta: 20.0, ghost_gamma: crate::GHOST_GAMMA,
            stabilization_scaling: fs_cutfem::CutStabilizationScaling::LongitudinalModulus,
            quad_depth: 2, clamp: Some(&clamp), boundary_traction: None,
            traction_free_interface: true, solver_tol: 1e-12, solver_max_iters: 60_000,
        }.solve_with_boundary_traction(
            &|_, _| [0.0, 0.0], &|_, _| [0.0, 0.0],
            BoundaryTraction::EdgeBand {
                support: EdgeBand::new(DesignBoxEdge::Right, 0.375, 0.625).expect("fixture support"),
                value: &traction,
            },
        ).expect("independent final-geometry solve").compliance()
    }

    #[test]
    fn reported_compliance_and_snapshot_belong_to_the_returned_geometry() {
        let settings = OptimizeSettings {
            level: 4, iterations: 2, move_cells: 0.1, nucleation_period: 0,
            ..OptimizeSettings::default()
        };
        let fixture = Cantilever { load: 1.0, band: 0.125 };
        let mut phi = beam(settings.level);
        let original_snapshot = fnv(&phi);
        let report = optimize_compliance(&mut phi, fixture, settings).expect("real two-step run");
        assert_eq!(report.compliance.len(), 2);
        assert_ne!(fnv(&phi), original_snapshot, "the fixture must actually evolve");
        assert_eq!(report.snapshots.last(), Some(&fnv(&phi)));
        assert_eq!(report.compliance[1].to_bits(), oracle_compliance(&phi, settings.level).to_bits());
        assert_eq!(report.volume[1].to_bits(), material_volume(&Quadtree::uniform(settings.level), &phi).to_bits());
    }

    #[test]
    fn nucleation_volume_and_compliance_are_measured_after_the_holes() {
        let settings = OptimizeSettings {
            level: 5, iterations: 2, move_cells: 0.0, ell0: 1e6,
            nucleation_period: 1, hole_radius_cells: 1.25,
            ..OptimizeSettings::default()
        };
        let mut phi = beam(settings.level);
        let report = optimize_compliance(&mut phi, Cantilever { load: 1.0, band: 0.125 }, settings)
            .expect("real nucleation run");
        assert!(!report.events.is_empty(), "the regression must punch actual holes");
        assert!(report.volume[1] < report.volume[0]);
        assert_eq!(report.volume[1].to_bits(), material_volume(&Quadtree::uniform(settings.level), &phi).to_bits());
        assert_eq!(report.compliance[1].to_bits(), oracle_compliance(&phi, settings.level).to_bits());
    }

    #[test]
    fn a_stress_peak_does_not_set_the_step_of_the_whole_boundary() {
        // Four boundary nodes and one inside; then the first carries a peak.
        let seeded = [true, true, true, true, false];
        let calm = boundary_speeds(&[2.0, 1.0, 4.0, 2.0, 0.0], &seeded);
        assert_eq!(calm.1, 2.0, "the median boundary density");
        assert_eq!(calm.0[1..], [-(2f64.ln()), 2f64.ln(), 0.0, -1.0]);
        let peak = boundary_speeds(&[2e6, 1.0, 4.0, 2.0, 0.0], &seeded);
        assert_eq!(peak.0[0], 1.0);
        assert!(peak.0[1] <= -(2f64.ln()), "{peak:?}");
        // Stiffness units cancel; without energy nothing moves.
        assert_eq!(boundary_speeds(&[8.0, 4.0, 16.0, 8.0, 0.0], &seeded).0, calm.0);
        assert_eq!(boundary_speeds(&[0.0; 5], &seeded), (vec![0.0; 5], 0.0));
    }

    #[test]
    fn bad_evolution_controls_refuse_without_mutating_the_design() {
        let original = beam(3);
        let settings = OptimizeSettings { level: 3, iterations: 0, ..OptimizeSettings::default() };
        for bad in [
            OptimizeSettings { level: u32::MAX, ..settings },
            OptimizeSettings { volfrac: 0.0, ..settings },
            OptimizeSettings { volfrac: f64::NAN, ..settings },
            OptimizeSettings { move_cells: f64::INFINITY, ..settings },
            OptimizeSettings { band_cells: 0.0, ..settings },
            OptimizeSettings { mu_al: 0.0, ..settings },
            OptimizeSettings { sobolev_alpha: -1.0, ..settings },
        ] {
            let mut phi = original.clone();
            assert!(optimize_compliance(&mut phi, Cantilever { load: 1.0, band: 0.125 }, bad).is_err());
            assert_eq!(phi.nodes(), original.nodes());
        }
    }

}
