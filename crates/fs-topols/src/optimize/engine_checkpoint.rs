/// Reusable discretization and material. The background grid is built once,
/// including when a guarded iteration backtracks over several geometries.
use super::*;
use crate::member_width::HeldStep;
use std::convert::Infallible;
use std::ops::ControlFlow;

struct ComplianceKernel {
    grid: Quadtree,
    material: IsotropicElastic,
    lambda: f64,
    mu: f64,
    support: EdgeBand,
    fixture: Cantilever,
    settings: OptimizeSettings,
    mass: fs_sparse::Csr,
    stiffness: fs_sparse::Csr,
}

struct EvaluatedDesign {
    phi: GridSdf,
    solution: ControlledElasticitySolution,
    compliance: f64,
    volume: f64,
}

struct ShapeDirection {
    /// Boundary speeds in [-1, 1]; see [`crate::optimize::boundary_speeds`].
    speeds: Vec<f64>,
    /// Multiplier of the area constraint: the density the speeds compare with.
    multiplier: f64,
    topological: Option<Vec<f64>>,
    /// Interface exchange rate: median `σ:ε = 2w` over interface probes.
    interface_exchange: f64,
}

struct GeometryTrial {
    phi: GridSdf,
    audit: RedistanceAudit,
    events: Vec<NucleationEvent>,
    load_pad_nodes: usize,
}

/// Validate evolution controls before allocating a background grid or moving φ.
fn validate_evolution(phi: &GridSdf, settings: OptimizeSettings) -> Result<(), CutFemError> {
    let n = 1u32.checked_shl(settings.level).ok_or_else(|| {
        invalid_input("optimizer grid level exceeds the u32 lattice address space")
    })?;
    if usize::try_from(n).ok() != Some(phi.n()) {
        return Err(invalid_input("SDF lattice must match the CutFEM grid"));
    }
    if phi.nodes().iter().any(|v| !v.is_finite()) {
        return Err(invalid_input("optimizer level set must contain only finite nodal values"));
    }
    if !(settings.volfrac.is_finite() && settings.volfrac > 0.0 && settings.volfrac <= 1.0) {
        return Err(invalid_input("optimizer volume fraction must lie in (0, 1]"));
    }
    if !(settings.band_cells.is_finite() && settings.band_cells > 0.0
        && settings.move_cells.is_finite() && settings.move_cells >= 0.0
        && settings.move_cells <= 0.5 * settings.band_cells)
    {
        return Err(invalid_input("optimizer move must be finite, nonnegative, and at most half the positive band width"));
    }
    if !(settings.ell0.is_finite() && settings.ell0 >= 0.0
        && settings.mu_al.is_finite() && settings.mu_al > 0.0
        && settings.sobolev_alpha.is_finite() && settings.sobolev_alpha >= 0.0)
    {
        return Err(invalid_input("optimizer multiplier, penalty, and smoothing controls are invalid"));
    }
    if settings.nucleation_period > 0
        && !(settings.hole_radius_cells.is_finite() && settings.hole_radius_cells > 0.0)
    {
        return Err(invalid_input("enabled nucleation requires a finite positive hole radius"));
    }
    if settings.member_width.is_some_and(|held| !(2.0 * phi.h()..=0.5).contains(&held.width)) {
        return Err(invalid_input("smallest member width must be at least two cells and at most half the box"));
    }
    Ok(())
}

impl ComplianceKernel {
    fn new(phi: &GridSdf, fixture: Cantilever, settings: OptimizeSettings) -> Result<Self, CutFemError> {
        let support = cantilever_support(fixture)?;
        let (material, lambda, mu) = validated_plane_strain_material(settings)?;
        validate_evolution(phi, settings)?;
        crate::optimize::require_traction_support(phi, support)?;
        let grid = Quadtree::uniform(settings.level);
        let (mass, stiffness) = mass_stiffness(phi.n());
        Ok(Self { grid, material, lambda, mu, support, fixture, settings, mass, stiffness })
    }

    fn evaluate<B>(
        &self,
        phi: GridSdf,
        poll_iters: usize,
        stage: fn(usize) -> CheckpointStage,
        control: &mut impl FnMut(CheckpointStage) -> ControlFlow<B>,
    ) -> Result<ControlFlow<B, EvaluatedDesign>, CutFemError> {
        if let ControlFlow::Break(reason) = control(stage(0)) {
            return Ok(ControlFlow::Break(reason));
        }
        crate::optimize::require_traction_support(&phi, self.support)?;
        let clamp = |x: f64, _y: f64| x < 1e-9;
        let traction = |_: f64, _: f64| [0.0, -self.fixture.load];
        let solver = CutElasticity {
            grid: &self.grid,
            sdf: &phi,
            material: &self.material,
            nitsche_beta: 20.0,
            ghost_gamma: crate::GHOST_GAMMA,
            stabilization_scaling: fs_cutfem::CutStabilizationScaling::LongitudinalModulus,
            quad_depth: 2,
            clamp: Some(&clamp),
            boundary_traction: None,
            traction_free_interface: true,
            solver_tol: SOLVER_TOL,
            solver_max_iters: SOLVER_MAX_ITERS,
        };
        let operator = solver.assemble_with_boundary_traction(
            &|_, _| [0.0, 0.0],
            &|_, _| [0.0, 0.0],
            BoundaryTraction::EdgeBand { support: self.support, value: &traction },
        )?;
        let solution = match operator.solve_controlled(
            SOLVER_TOL, SOLVER_MAX_ITERS, poll_iters,
            |iters| control(stage(iters)),
        )? {
            ControlFlow::Continue(solution) => solution,
            ControlFlow::Break(reason) => return Ok(ControlFlow::Break(reason)),
        };
        let compliance = solution.compliance();
        let volume = material_volume(&self.grid, &phi);
        if !(compliance.is_finite() && compliance >= 0.0 && volume.is_finite() && volume > 0.0) {
            return Err(invalid_input("cantilever solve produced invalid compliance or material area"));
        }
        Ok(ControlFlow::Continue(EvaluatedDesign { phi, solution, compliance, volume }))
    }

    fn direction(&self, state: &EvaluatedDesign, iteration: usize) -> Result<ShapeDirection, CutFemError> {
        let grid = &self.grid;
        let phi = &state.phi;
        let sol = &state.solution;
        let (lambda, mu) = (self.lambda, self.mu);
        let n = phi.n();
        let h = phi.h();
        let stride = n + 1;
        let mut energy = vec![0.0f64; stride * stride];
        let mut seeded = vec![false; stride * stride];
        for j in 0..=n {
            for i in 0..=n {
                let k = i + j * stride;
                let p = phi.pos(i, j);
                let g = phi.gradient_at(p);
                let norm = g[0].hypot(g[1]);
                if !norm.is_finite() {
                    return Err(invalid_input("level-set gradient overflowed at a sensitivity probe"));
                }
                let gn = norm.max(1e-12);
                let q = [
                    (p[0] - 0.75 * h * g[0] / gn).clamp(0.0, 1.0),
                    (p[1] - 0.75 * h * g[1] / gn).clamp(0.0, 1.0),
                ];
                if phi.value_at(q) > 0.0 {
                    continue;
                }
                let (eps, ok) = strain_at(grid, phi, sol, q);
                if !ok {
                    continue;
                }
                let sxx = (lambda + 2.0 * mu) * eps[0] + lambda * eps[1];
                let syy = lambda * eps[0] + (lambda + 2.0 * mu) * eps[1];
                let sxy = 2.0 * mu * eps[2];
                energy[k] = 0.5 * (sxx * eps[0] + syy * eps[1] + 2.0 * sxy * eps[2]);
                if !energy[k].is_finite() {
                    return Err(invalid_input("strain-energy sensitivity overflowed"));
                }
                seeded[k] = phi.node(i, j).abs() <= 2.0 * h;
            }
        }
        extend_velocity(phi, &mut energy, &seeded);
        if energy.iter().any(|value| !value.is_finite()) {
            return Err(invalid_input("normal velocity extension produced non-finite sensitivities"));
        }
        let (smooth, _iters) = fs_adjoint::sobolev::sobolev_smooth(
            &self.mass,
            &self.stiffness,
            self.settings.sobolev_alpha * h * h,
            &energy,
            1e-10,
        );
        if smooth.iter().any(|v| !v.is_finite()) {
            return Err(invalid_input("Sobolev smoothing produced non-finite shape sensitivities"));
        }
        let topological = if self.settings.nucleation_period > 0 && iteration > 0
            && iteration % self.settings.nucleation_period == 0
        {
            let mut dt_field = vec![f64::INFINITY; stride * stride];
            for j in 0..=n {
                for i in 0..=n {
                    let k = i + j * stride;
                    let p = phi.pos(i, j);
                    if phi.value_at(p) > -2.0 * h {
                        continue;
                    }
                    let (eps, ok) = strain_at(grid, phi, sol, p);
                    if !ok {
                        continue;
                    }
                    let sxx = (lambda + 2.0 * mu) * eps[0] + lambda * eps[1];
                    let syy = lambda * eps[0] + (lambda + 2.0 * mu) * eps[1];
                    let sxy = 2.0 * mu * eps[2];
                    let derivative = topological_derivative(lambda, mu, [sxx, syy, sxy], eps);
                    if !derivative.is_finite() {
                        return Err(invalid_input("hole sensitivity overflowed on an active material node"));
                    }
                    dt_field[k] = derivative;
                }
            }
            if dt_field.iter().any(|v| v.is_nan() || *v == f64::NEG_INFINITY) {
                return Err(invalid_input("non-finite hole sensitivity on an active material node"));
            }
            Some(dt_field)
        } else {
            None
        };
        let interface_exchange = crate::optimize::interface_exchange_rate(&energy, &seeded);
        let (speeds, multiplier) = crate::optimize::boundary_speeds(&smooth, &seeded);
        Ok(ShapeDirection { speeds, multiplier, topological, interface_exchange })
    }

    /// Move the outline along its speeds. The area is not yet scheduled.
    fn moved(
        &self,
        state: &EvaluatedDesign,
        direction: &ShapeDirection,
    ) -> Result<GeometryTrial, CutFemError> {
        let settings = self.settings;
        let h = state.phi.h();
        let mut phi = state.phi.clone();
        let band = build_band(&phi, settings.band_cells);
        let duration = settings.move_cells * h;
        if !duration.is_finite() {
            return Err(invalid_input("shape advection duration overflowed"));
        }
        advect(&mut phi, &band, &Velocity::Normal(&direction.speeds), duration, 0.45);
        let mut load_pad_nodes = retain_cantilever_load_pad(&mut phi, self.support);
        let audit = redistance(&mut phi, settings.band_cells);
        load_pad_nodes += retain_cantilever_load_pad(&mut phi, self.support);
        Ok(GeometryTrial { phi, audit, events: Vec::new(), load_pad_nodes })
    }

    fn propose(
        &self,
        state: &EvaluatedDesign,
        direction: &ShapeDirection,
    ) -> Result<GeometryTrial, CutFemError> {
        let settings = self.settings;
        let h = state.phi.h();
        let GeometryTrial { mut phi, mut audit, mut events, mut load_pad_nodes } = self.moved(state, direction)?;
        if let Some(dt_field) = &direction.topological {
            events = crate::topder::nucleate_by_exchange(
                &mut phi, dt_field, direction.interface_exchange,
                settings.hole_radius_cells * h,
                crate::optimize::cantilever_nucleation_region(settings.hole_radius_cells * h, h, self.support),
                2,
            );
            if !events.is_empty() {
                load_pad_nodes += retain_cantilever_load_pad(&mut phi, self.support);
                let first_drift = audit.interface_drift_h;
                audit = redistance(&mut phi, settings.band_cells);
                audit.interface_drift_h += first_drift;
                load_pad_nodes += retain_cantilever_load_pad(&mut phi, self.support);
            }
        }
        if phi.nodes().iter().any(|v| !v.is_finite()) || !audit.interface_drift_h.is_finite() {
            return Err(invalid_input("level-set evolution or redistancing audit is non-finite"));
        }
        crate::optimize::schedule_material_area(&mut phi, state.volume, settings);
        load_pad_nodes += retain_cantilever_load_pad(&mut phi, self.support);
        Ok(GeometryTrial { phi, audit, events, load_pad_nodes })
    }

    /// A step that opens no hole and leaves no member below the stated width.
    /// `control` is asked before and during every solve that chooses a member.
    fn propose_held<B>(
        &self,
        state: &EvaluatedDesign,
        direction: &ShapeDirection,
        width: f64,
        choose: bool,
        poll_iters: usize,
        control: &mut impl FnMut(CheckpointStage) -> ControlFlow<B>,
    ) -> Result<ControlFlow<B, GeometryTrial>, CutFemError> {
        let GeometryTrial { phi: moved, audit, events, load_pad_nodes } = self.moved(state, direction)?;
        if moved.nodes().iter().any(|v| !v.is_finite()) || !audit.interface_drift_h.is_finite() {
            return Err(invalid_input("level-set evolution or redistancing audit is non-finite"));
        }
        let step = HeldStep {
            grid: &self.grid, support: self.support, settings: self.settings, width,
            multiplier: direction.multiplier,
        };
        let solve = |phi| match self.evaluate(phi, poll_iters, CheckpointStage::CandidateSolve, control) {
            Ok(ControlFlow::Continue(s)) => ControlFlow::Continue(Some((s.compliance, s.volume))),
            Ok(ControlFlow::Break(reason)) => ControlFlow::Break(reason),
            Err(_) => ControlFlow::Continue(None),
        };
        Ok(match step.shape(&moved, state.volume, choose, solve) {
            ControlFlow::Continue(phi) => {
                ControlFlow::Continue(GeometryTrial { phi, audit, events, load_pad_nodes })
            }
            ControlFlow::Break(reason) => ControlFlow::Break(reason),
        })
    }
}

fn append_iteration(
    report: &mut OptimizeReport,
    state: &EvaluatedDesign,
    iteration: usize,
    ell: f64,
    audit: RedistanceAudit,
    events: Vec<NucleationEvent>,
    load_pad_nodes: usize,
) {
    let snap = fnv(&state.phi);
    let mut row = String::new();
    let compliance = state.compliance;
    let volume = state.volume;
    let _ = write!(
        row,
        "{{\"iter\":{iteration},\"compliance\":{compliance:.17e},\"volume\":{volume:.17e},\
         \"ell\":{ell:.17e},\"drift_h\":{:.17e},\"load_pad_nodes\":{load_pad_nodes},\
         \"snapshot\":\"{snap:#018x}\"}}",
        audit.interface_drift_h
    );
    report.rows.push(row);
    report.compliance.push(compliance);
    report.volume.push(volume);
    report.ell.push(ell);
    report.audits.push(audit);
    report.events.extend(events);
    report.snapshots.push(snap);
    report.load_pad_nodes.push(load_pad_nodes);
}

/// Run a contiguous optimizer segment beginning at an explicit global iteration.
/// This is the primitive used by exact checkpoint/resume; hole scheduling is
/// keyed to the global iteration rather than the segment-local loop counter.
pub(super) fn optimize_compliance_segment(
    phi: &mut GridSdf,
    fixture: Cantilever,
    settings: OptimizeSettings,
    start_iteration: usize,
) -> Result<OptimizeReport, CutFemError> {
    match optimize_compliance_segment_controlled(
        phi, fixture, settings, start_iteration, usize::MAX,
        &mut |_| ControlFlow::<Infallible>::Continue(()),
    )? {
        ControlFlow::Continue(report) => Ok(report),
        ControlFlow::Break(never) => match never {},
    }
}

/// Controlled sibling of the same numerical segment; no alternative evolution
/// or line-search path. The checkpoint caller supplies a private trial geometry.
pub(super) fn optimize_compliance_segment_controlled<B>(
    phi: &mut GridSdf,
    fixture: Cantilever,
    settings: OptimizeSettings,
    start_iteration: usize,
    poll_iters: usize,
    control: &mut impl FnMut(CheckpointStage) -> ControlFlow<B>,
) -> Result<ControlFlow<B, OptimizeReport>, CutFemError> {
    cantilever_support(fixture)?;
    validated_plane_strain_material(settings)?;
    validate_evolution(phi, settings)?;
    crate::optimize::require_cantilever_support(phi, fixture)?;
    if poll_iters == 0 {
        return Err(invalid_input("checkpoint CG poll interval must be positive"));
    }
    let mut report = OptimizeReport::default();
    if settings.iterations == 0 {
        return Ok(ControlFlow::Continue(report));
    }
    start_iteration.checked_add(settings.iterations)
        .ok_or_else(|| invalid_input("optimizer global iteration ordinal overflow"))?;
    if let ControlFlow::Break(reason) = control(CheckpointStage::Prepare) {
        return Ok(ControlFlow::Break(reason));
    }
    let kernel = ComplianceKernel::new(phi, fixture, settings)?;
    let mut current = match kernel.evaluate(
        phi.clone(), poll_iters, CheckpointStage::InitialSolve, control,
    )? {
        ControlFlow::Continue(state) => state,
        ControlFlow::Break(reason) => return Ok(ControlFlow::Break(reason)),
    };
    for local_iteration in 0..settings.iterations {
        let iteration = start_iteration + local_iteration;
        if let ControlFlow::Break(reason) = control(CheckpointStage::Direction) {
            return Ok(ControlFlow::Break(reason));
        }
        let direction = kernel.direction(&current, iteration)?;
        if let ControlFlow::Break(reason) = control(CheckpointStage::Evolution) {
            return Ok(ControlFlow::Break(reason));
        }
        let GeometryTrial { phi: trial_phi, audit, events, load_pad_nodes } = match settings.member_width {
            Some(held) if iteration >= held.from_step => match kernel.propose_held(
                &current, &direction, held.width, iteration == held.from_step, poll_iters, control,
            )? {
                ControlFlow::Continue(trial) => trial,
                ControlFlow::Break(reason) => return Ok(ControlFlow::Break(reason)),
            },
            _ => kernel.propose(&current, &direction)?,
        };
        let candidate = match kernel.evaluate(
            trial_phi, poll_iters, CheckpointStage::CandidateSolve, control,
        )? {
            ControlFlow::Continue(state) => state,
            ControlFlow::Break(reason) => return Ok(ControlFlow::Break(reason)),
        };
        if let ControlFlow::Break(reason) = control(CheckpointStage::Publish) {
            return Ok(ControlFlow::Break(reason));
        }
        append_iteration(&mut report, &candidate, iteration, direction.multiplier, audit, events, load_pad_nodes);
        *phi = candidate.phi.clone();
        current = candidate;
    }
    Ok(ControlFlow::Continue(report))
}

/// Run the level-set compliance descent. Every returned row describes the
/// evaluated geometry whose snapshot appears in that row, including the final
/// geometry after nucleation. Evolution occurs on a trial copy; a refused solve
/// leaves `phi` at the last successfully evaluated design.
///
/// # Errors
/// Invalid load/material/evolution settings refuse before mutation. Physics
/// failures propagate as [`CutFemError`]; no uncomputed candidate replaces `phi`.
pub fn optimize_compliance(
    phi: &mut GridSdf,
    fixture: Cantilever,
    settings: OptimizeSettings,
) -> Result<OptimizeReport, CutFemError> {
    optimize_compliance_segment(phi, fixture, settings, 0)
}

fn strain_at(
    grid: &Quadtree,
    phi: &GridSdf,
    sol: &ControlledElasticitySolution,
    p: [f64; 2],
) -> ([f64; 3], bool) {
    let level = grid.max_level();
    let nf = f64::from(1u32 << level);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let ci = ((p[0] * nf).floor().clamp(0.0, nf - 1.0)) as u32;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let cj = ((p[1] * nf).floor().clamp(0.0, nf - 1.0)) as u32;
    let cell = (level, ci, cj);
    let (lo, hi) = grid.rect(cell);
    let corners = grid.corner_nodes(cell);
    let nodal = sol.nodal();
    let mut vals = [[0.0f64; 2]; 4];
    for (a, c) in corners.iter().enumerate() {
        match nodal.get(c) {
            Some(u) => vals[a] = *u,
            None => return ([0.0; 3], false),
        }
    }
    let _ = phi;
    let hx = hi[0] - lo[0];
    let hy = hi[1] - lo[1];
    let xi = ((p[0] - lo[0]) / hx).clamp(0.0, 1.0);
    let et = ((p[1] - lo[1]) / hy).clamp(0.0, 1.0);
    let g = [
        [-(1.0 - et) / hx, -(1.0 - xi) / hy],
        [(1.0 - et) / hx, -xi / hy],
        [et / hx, xi / hy],
        [-et / hx, (1.0 - xi) / hy],
    ];
    let mut gu = [[0.0f64; 2]; 2];
    for a in 0..4 {
        for c in 0..2 {
            gu[c][0] += g[a][0] * vals[a][c];
            gu[c][1] += g[a][1] * vals[a][c];
        }
    }
    (
        [gu[0][0], gu[1][1], f64::midpoint(gu[0][1], gu[1][0])],
        true,
    )
}
