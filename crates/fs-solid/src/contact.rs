//! SDF-native barrier contact (bead tfz.16, plan §8.2 [F]): the
//! Incremental Potential Contact family — a log barrier on the obstacle
//! level-set value that diverges as a sampled node approaches zero gap.
//! This prescribed-obstacle lane first requires a finite,
//! strictly positive nodal gap, then accepts only trial iterates whose
//! sampled SDF queries remain positive (no penetrate-then-push-out cheats).
//! That is a conditional discrete-iterate guarantee, not an unconditional
//! continuous-trajectory nonintersection theorem. Distances are CutSdf
//! one-liner queries at deformed node positions — where generic IPC fights
//! mesh-distance computation, the chart hands us φ and ∇φ.
//!
//! Newton runs on E(u) = E_elastic(u) + Σ b(φ(x+u)) with a FILTERED
//! line search: the step is first capped by the SDF normal-closing
//! component, then every trial is audited with an actual φ > 0 query
//! before Armijo on the total energy. Rigorous interval CCD for curved
//! SDFs, continuous paths between iterates, and reusable contact-candidate
//! certification are recorded successor scope. Every accepted iterate keeps
//! the minimum sampled nodal gap seen as part of the solution record. Friction is
//! the lagged smoothed Coulomb of IPC: normal forces and tangent frames from
//! the previous outer round, a fixed body displacement reference and obstacle
//! material increment, and a Huber-smoothed tangential potential — stick/slip is
//! gated by the battery, not asserted here. The barrier Hessian keeps
//! the b''·∇φ∇φᵀ term and drops the b'·∇²φ curvature term (standard
//! IPC PSD practice; exact for planar obstacles).

use crate::SolidError;
use crate::hyper2d::HyperProblem;
use fs_contact::interface_binding::thermal_friction::{
    FrictionQueryAxisKind, SourceThermalCoulomb,
};
use fs_cutfem::CutSdf;
use fs_matdb::QueryPoint;
use fs_material::state_point::ResolvedInterfaceStatePoint;

/// IPC log-barrier: `b(d) = −κ(d−d̂)²·ln(d/d̂)` for `0 < d < d̂`,
/// zero for `d ≥ d̂`, divergent as `d → 0⁺`.
#[derive(Debug, Clone, Copy)]
pub struct Barrier {
    /// Stiffness κ.
    pub kappa: f64,
    /// Activation distance d̂.
    pub dhat: f64,
}

impl Barrier {
    /// Validate barrier parameters before entering a solver.
    ///
    /// # Errors
    /// [`SolidError::InvalidInput`] when κ or d̂ is non-finite or
    /// non-positive.
    pub fn validate(&self) -> Result<(), SolidError> {
        if !(self.kappa.is_finite() && self.kappa > 0.0) {
            return Err(SolidError::InvalidInput {
                what: format!(
                    "contact barrier kappa={} must be finite and positive",
                    self.kappa
                ),
            });
        }
        if !(self.dhat.is_finite() && self.dhat > 0.0) {
            return Err(SolidError::InvalidInput {
                what: format!(
                    "contact barrier dhat={} must be finite and positive",
                    self.dhat
                ),
            });
        }
        Ok(())
    }

    /// Barrier value.
    #[must_use]
    pub fn value(&self, d: f64) -> f64 {
        if d >= self.dhat {
            return 0.0;
        }
        if !d.is_finite() || d <= 0.0 {
            return f64::INFINITY;
        }
        let g = d - self.dhat;
        -self.kappa * g * g * (d / self.dhat).ln()
    }

    /// First derivative b′(d).
    #[must_use]
    pub fn d1(&self, d: f64) -> f64 {
        if d >= self.dhat {
            return 0.0;
        }
        if !d.is_finite() || d <= 0.0 {
            return f64::NAN;
        }
        let g = d - self.dhat;
        let l = (d / self.dhat).ln();
        -self.kappa * (2.0 * g).mul_add(l, g * g / d)
    }

    /// Second derivative b″(d).
    #[must_use]
    pub fn d2(&self, d: f64) -> f64 {
        if d >= self.dhat {
            return 0.0;
        }
        if !d.is_finite() || d <= 0.0 {
            return f64::NAN;
        }
        let g = d - self.dhat;
        let l = (d / self.dhat).ln();
        -self.kappa * ((2.0 * l + 4.0 * g / d) - g * g / (d * d))
    }
}

/// Lagged smoothed-Coulomb friction settings.
#[derive(Debug, Clone, Copy)]
pub struct Friction {
    /// Coulomb coefficient μ.
    pub mu: f64,
    /// Huber smoothing half-width in displacement units. Slip below this
    /// is quadratic; a velocity threshold must be multiplied by the step time.
    pub eps_v: f64,
    /// Maximum outer lag rounds; the refreshed friction residual must
    /// satisfy the problem tolerance before a solution is accepted.
    pub rounds: u32,
}

impl Friction {
    /// Validate lagged friction parameters.
    ///
    /// # Errors
    /// [`SolidError::InvalidInput`] when μ, eps_v, or the round count
    /// is outside the documented contact surface.
    pub fn validate(&self) -> Result<(), SolidError> {
        if !(self.mu.is_finite() && self.mu >= 0.0) {
            return Err(SolidError::InvalidInput {
                what: format!("friction mu={} must be finite and non-negative", self.mu),
            });
        }
        if !(self.eps_v.is_finite() && self.eps_v > 0.0) {
            return Err(SolidError::InvalidInput {
                what: format!("friction eps_v={} must be finite and positive", self.eps_v),
            });
        }
        if self.rounds == 0 {
            return Err(SolidError::InvalidInput {
                what: "friction rounds must be at least one".to_string(),
            });
        }
        Ok(())
    }
}

/// One original ordered interface sampled by the native contact lag.
///
/// The sourced entry uses SI coordinates, moduli and time. Its plane-strain
/// normal reaction is force per out-of-plane depth [N/m]. Temperatures and
/// other external conditions are held over the interval. Declared sliding-speed
/// coordinates are replaced by the actual relative tangential increment / dt.
/// Accumulated-distance coordinates require explicitly accepted sliding history,
/// supplied by [`ContactTrajectory`] or the history-aware timed solve. The Huber
/// model has no exact static constraint; unequal static/kinetic values refuse.
#[derive(Clone, Debug)]
pub struct ContactFrictionBinding<'a> {
    /// Immutable source selection; every lag retains these original claims.
    pub law: &'a SourceThermalCoulomb,
    /// Complete source query, with explicit held temperatures and conditions.
    pub conditions: QueryPoint,
    /// Explicit tributary contact width [m] for the primary pressure axis.
    /// The actual nodal reaction divided by this width is nominal pressure [Pa].
    /// Required exactly when that source owns a primary nominal-pressure axis;
    /// it is neither inferred from the barrier nor a resolved contact area.
    pub nominal_contact_width_m: Option<f64>,
}

/// Source and actual mechanical query from the final accepted friction lag.
#[derive(Clone, Debug, PartialEq)]
pub struct ContactFrictionSample {
    pub law_identity: fs_blake3::ContentHash,
    pub source: ResolvedInterfaceStatePoint,
    pub coefficient: f64,
    pub normal_reaction_n_per_m: f64,
    /// Relative secant speed in the final tangent frame, not Newton-step speed.
    pub relative_speed_m_s: f64,
    /// Accepted distance plus this interval's relative tangential increment [m].
    /// Present when the caller supplies sliding history, even for a law without
    /// a distance axis. This is endpoint quadrature, not exact curved arc length.
    pub accumulated_distance_m: Option<f64>,
}

struct FrictionSources<'a, 's> {
    bindings: &'a [Option<ContactFrictionBinding<'s>>],
    dt_s: f64,
    accepted_sliding_distance: Option<&'a [f64]>,
}

impl ContactFrictionBinding<'_> {
    fn sample(
        &self,
        node: usize,
        normal_reaction: f64,
        slip: f64,
        dt_s: f64,
        accepted_distance: Option<f64>,
    ) -> Result<ContactFrictionSample, SolidError> {
        let refused = |reason: &str| SolidError::InvalidInput {
            what: format!("contact friction source at node {node}: {reason}"),
        };
        let speed = slip.abs() / dt_s;
        if !speed.is_finite() {
            return Err(refused("relative secant speed is not finite"));
        }
        let accumulated_distance = accepted_distance
            .map(|distance| accumulated_sliding_distance(distance, slip.abs()))
            .transpose()?;
        let mut point = self.conditions.clone();
        match (
            &self.law.axes().nominal_pressure,
            self.nominal_contact_width_m,
        ) {
            (Some(axis), Some(width)) if width.is_finite() && width > 0.0 => {
                point = point
                    .with(axis, normal_reaction / width)
                    .map_err(|error| refused(&error.to_string()))?;
            }
            (None, None) => {}
            _ => {
                return Err(refused(
                    "one positive contact width is required for the pressure axis",
                ));
            }
        }
        for axis in self.law.query_axes() {
            match axis.kind {
                FrictionQueryAxisKind::SlidingSpeed => {
                    point = point
                        .with(&axis.name, speed)
                        .map_err(|error| refused(&error.to_string()))?;
                }
                FrictionQueryAxisKind::Temperature => {}
                FrictionQueryAxisKind::NominalPressure => {
                    return Err(refused(
                        "only the primary nominal-pressure axis has a mechanical owner",
                    ));
                }
                FrictionQueryAxisKind::AccumulatedDistance => {
                    let distance = accumulated_distance.ok_or_else(|| {
                        refused("an accumulated-distance source requires accepted sliding history")
                    })?;
                    point = point
                        .with(&axis.name, distance)
                        .map_err(|error| refused(&error.to_string()))?;
                }
            }
        }
        let (source, law) = self
            .law
            .coefficients_at_query(&point)
            .map_err(|error| refused(&error.to_string()))?;
        let mu = law
            .static_coefficient()
            .map_err(|error| refused(&error.to_string()))?;
        let kinetic = law
            .zero_speed_kinetic_coefficient()
            .map_err(|error| refused(&error.to_string()))?;
        if mu != kinetic {
            return Err(refused(
                "the Huber lane requires equal static and kinetic coefficients",
            ));
        }
        Ok(ContactFrictionSample {
            law_identity: self.law.identity(),
            source,
            coefficient: mu,
            normal_reaction_n_per_m: normal_reaction,
            relative_speed_m_s: speed,
            accumulated_distance_m: accumulated_distance,
        })
    }
}

fn validate_sliding_history(distance: &[f64], nodes: usize) -> Result<(), SolidError> {
    if distance.len() != nodes || distance.iter().any(|d| !d.is_finite() || *d < 0.0) {
        return Err(SolidError::InvalidInput {
            what: "contact sliding history needs one finite non-negative distance per node"
                .to_string(),
        });
    }
    Ok(())
}

fn accumulated_sliding_distance(distance: f64, increment: f64) -> Result<f64, SolidError> {
    let total = distance + increment;
    if !total.is_finite() || increment < 0.0 || (increment > 0.0 && total <= distance) {
        return Err(SolidError::InvalidInput {
            what: "contact accumulated sliding distance cannot represent the physical increment"
                .to_string(),
        });
    }
    Ok(total)
}

/// The contact-augmented static problem.
pub struct ContactProblem<'a> {
    /// The elastic core (materials, Dirichlet, tractions).
    pub hyper: &'a HyperProblem<'a>,
    /// The obstacle chart (φ > 0 = free space).
    pub sdf: &'a dyn CutSdf,
    /// Barrier parameters.
    pub barrier: Barrier,
    /// Optional lagged friction.
    pub friction: Option<Friction>,
    /// Pinned DOFs `(dof index, target displacement at load 1)` —
    /// the elastic probe is unconstrained, so rigid modes the contact
    /// does not ground (e.g. tangential float on a frictionless
    /// plane) are pinned here.
    pub pins: Vec<(usize, f64)>,
    /// Newton iteration cap.
    pub max_newton: u32,
    /// Residual tolerance (max-norm).
    pub tol: f64,
}

/// The converged record: displacements plus the auditable evidence.
#[derive(Clone)]
pub struct ContactSolution {
    /// Nodal displacements (flat, 2 per node).
    pub u: Vec<f64>,
    /// Newton iterations used (all rounds).
    pub iterations: u32,
    /// Minimum gap at the SOLUTION.
    pub min_gap: f64,
    /// Minimum sampled nodal gap over every accepted iterate — the
    /// positive-gap audit trail (must be > 0 always).
    pub min_gap_ever: f64,
    /// Barrier energy at the solution (the ledger row).
    pub barrier_energy: f64,
    /// Per-node normal barrier reactions −∇b (zero outside the active set).
    pub reactions: Vec<[f64; 2]>,
    /// Per-node tangential reactions opposing the incremental slip.
    pub friction_reactions: Vec<[f64; 2]>,
    /// Nonnegative endpoint relative friction work,
    /// −Σ f_t·(u−reference_u−surface_displacement).
    /// This incremental diagnostic is not trajectory-integrated heat.
    pub friction_work: f64,
    /// The same nonnegative relative work in original nodal order. Inactive
    /// nodes and disabled friction contribute zero. For an SI plane-strain
    /// problem these values are J/m of out-of-plane depth; a thermal consumer
    /// must supply the physical depth and its heat-conversion fraction.
    /// Their ordered sum is exactly `friction_work`.
    pub friction_work_per_node: Vec<f64>,
    /// Signed endpoint work supplied by prescribed obstacle material motion,
    /// Σ f_t·surface_displacement, where f_t is the force on the solid.
    /// The body's friction work plus `friction_work` equals this value.
    /// Zero for stationary obstacles; not trajectory-integrated actuator work.
    pub friction_support_work: f64,
    /// Per-node absolute relative tangential displacement in the final frame.
    /// Zero for inactive nodes or disabled friction. This endpoint quadrature
    /// counts physical sliding once per interval, including regularized creep;
    /// lag/Newton iterations never add distance. In the sourced lane units are m.
    pub sliding_distance_increment: Vec<f64>,
    /// Final source queries in original nodal order for the sourced entry.
    /// Inactive nodes have None. Empty for the constant-coefficient entry.
    pub friction_sources: Vec<Option<ContactFrictionSample>>,
    /// Final residual max-norm.
    pub residual: f64,
}

/// Accepted-time endpoint quadrature of the friction work ports.
/// Units are force times the problem's displacement unit. These are numerical
/// work integrals, not exact trajectory integrals or allocated thermal energy.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ContactWork {
    /// Signed friction work on the solid.
    pub body: f64,
    /// Nonnegative work against relative tangential motion.
    pub relative: f64,
    /// Signed work supplied by prescribed obstacle material motion.
    pub support: f64,
}

impl ContactWork {
    /// Independent port closure; roundoff may leave a small signed residual.
    #[must_use]
    pub fn balance_residual(&self) -> f64 {
        self.body + self.relative - self.support
    }
}

/// Quasistatic physical-time progression on one unchanged contact problem.
/// Each accepted interval uses velocity-regularized Coulomb friction with
/// displacement width `dt * regularization_speed`. The body displacement and
/// work integrals advance together only after the equilibrium solve succeeds.
/// There is no inertia, exact static-friction constraint, thermal allocation,
/// or inferred obstacle trajectory. The finite regularization permits creep.
/// Cloning retains the same immutable problem and copies all accepted state,
/// so a coupled physical trial can advance privately before joint acceptance.
#[derive(Clone)]
pub struct ContactTrajectory<'p, 'a> {
    problem: &'p ContactProblem<'a>,
    regularization_speed: f64,
    time_s: f64,
    u: Vec<f64>,
    sliding_distance: Vec<f64>,
    work: ContactWork,
}

impl<'p, 'a> ContactTrajectory<'p, 'a> {
    /// Start from a finite, feasible body state at a nonnegative physical time.
    /// `regularization_speed` is positive, in displacement units per second.
    /// The supplied initial state need not already equilibrate the next load;
    /// resolving such a load jump is a quasistatic approximation.
    ///
    /// # Errors
    /// Invalid problem, time, speed, or initial displacement/gap.
    pub fn new(
        problem: &'p ContactProblem<'a>,
        time_s: f64,
        reference_u: &[f64],
        regularization_speed: f64,
    ) -> Result<Self, SolidError> {
        problem.validate_inputs(0.0)?;
        if !time_s.is_finite() || time_s < 0.0 {
            return Err(SolidError::InvalidInput {
                what: "contact initial time must be finite and non-negative".to_string(),
            });
        }
        if !regularization_speed.is_finite() || regularization_speed <= 0.0 {
            return Err(SolidError::InvalidInput {
                what: "contact regularization speed must be finite and positive".to_string(),
            });
        }
        if problem.min_gap(reference_u)? <= 0.0 {
            return Err(SolidError::InvalidInput {
                what: "contact trajectory needs an intersection-free initial state".to_string(),
            });
        }
        Ok(Self {
            problem,
            regularization_speed,
            time_s,
            u: reference_u.to_vec(),
            sliding_distance: vec![0.0; problem.node_count()],
            work: ContactWork::default(),
        })
    }

    /// Start with explicitly owned nonnegative accumulated sliding distance at
    /// each node. Use this to resume a worn/running-in interface; [`Self::new`]
    /// starts virgin history at zero. Distance is in the mesh's length unit (m
    /// for sourced friction). It must refer to the same material correspondence
    /// as the supplied obstacle displacements; no correspondence is inferred.
    ///
    /// # Errors
    /// All constructor refusals, wrong history length or nonfinite/negative data.
    pub fn new_with_sliding_history(
        problem: &'p ContactProblem<'a>,
        time_s: f64,
        reference_u: &[f64],
        regularization_speed: f64,
        sliding_distance: &[f64],
    ) -> Result<Self, SolidError> {
        validate_sliding_history(sliding_distance, problem.node_count())?;
        let mut trajectory = Self::new(problem, time_s, reference_u, regularization_speed)?;
        trajectory
            .sliding_distance
            .clone_from_slice(sliding_distance);
        Ok(trajectory)
    }

    /// Last accepted physical time [s].
    #[must_use]
    pub const fn time_s(&self) -> f64 {
        self.time_s
    }

    /// Last accepted body displacement, flat with two entries per node.
    #[must_use]
    pub fn displacement(&self) -> &[f64] {
        &self.u
    }

    /// Accepted relative sliding distance per node, including regularized creep.
    /// Only active endpoints with friction enabled accumulate. Temporal
    /// refinement must resolve contact activation, curvature and reversals.
    #[must_use]
    pub fn sliding_distance(&self) -> &[f64] {
        &self.sliding_distance
    }

    /// Whether this accepted node lies inside the original barrier's activation
    /// distance. This queries the native obstacle and does not certify contact
    /// along an unresolved path or imply zero geometric separation.
    ///
    /// # Errors
    /// A node outside the original mesh or an invalid obstacle evaluation.
    pub fn is_contact_active(&self, node: usize) -> Result<bool, SolidError> {
        if node >= self.problem.node_count() {
            return Err(SolidError::InvalidInput {
                what: "contact activity query names a node outside the original mesh".to_string(),
            });
        }
        Ok(self.problem.sdf_value(&self.u, node)? < self.problem.barrier.dhat)
    }

    /// Sum of endpoint friction-force/displacement products since construction.
    #[must_use]
    pub const fn work(&self) -> ContactWork {
        self.work
    }

    /// Advance one physical interval with the prescribed surface displacement
    /// over that interval and the load factor evaluated at its endpoint.
    /// Work uses backward-Euler endpoint quadrature; temporal refinement is
    /// still required when loads, geometry or slip direction vary.
    ///
    /// # Errors
    /// All timed-solve refusals, unrepresentable time progression or work sums.
    /// Any refusal leaves the accepted time, displacement and work unchanged.
    pub fn advance(
        &mut self,
        dt_s: f64,
        load: f64,
        surface_displacement: &[[f64; 2]],
    ) -> Result<ContactSolution, SolidError> {
        self.advance_inner(dt_s, load, surface_displacement, None)
    }

    /// Advance with original per-node material/interface sources. Temperatures
    /// are held explicit inputs; the accepted normal load, relative secant speed
    /// and accumulated sliding distance drive every final source query. Source
    /// failure or unconverged lags leave all accepted state and work unchanged.
    ///
    /// The same source identities should be retained across physical intervals;
    /// changing a binding is an explicit model change, not history evolution.
    ///
    /// # Errors
    /// Source/timed-solve refusals and unrepresentable time or accumulated work.
    pub fn advance_with_sources(
        &mut self,
        dt_s: f64,
        load: f64,
        surface_displacement: &[[f64; 2]],
        bindings: &[Option<ContactFrictionBinding<'_>>],
    ) -> Result<ContactSolution, SolidError> {
        self.advance_inner(dt_s, load, surface_displacement, Some(bindings))
    }

    fn advance_inner(
        &mut self,
        dt_s: f64,
        load: f64,
        surface_displacement: &[[f64; 2]],
        bindings: Option<&[Option<ContactFrictionBinding<'_>>]>,
    ) -> Result<ContactSolution, SolidError> {
        let time_s = self.time_s + dt_s;
        if !dt_s.is_finite() || dt_s <= 0.0 || !time_s.is_finite() || time_s <= self.time_s {
            return Err(SolidError::InvalidInput {
                what: "contact time step must advance finite physical time".to_string(),
            });
        }
        let solution = match bindings {
            Some(bindings) => self.problem.solve_timed_from_with_source_history(
                load,
                &self.u,
                surface_displacement,
                dt_s,
                self.regularization_speed,
                bindings,
                &self.sliding_distance,
            )?,
            None => self.problem.solve_timed_from(
                load,
                &self.u,
                surface_displacement,
                dt_s,
                self.regularization_speed,
            )?,
        };
        let body: f64 = solution
            .friction_reactions
            .iter()
            .enumerate()
            .map(|(i, f)| {
                f[0] * (solution.u[2 * i] - self.u[2 * i])
                    + f[1] * (solution.u[2 * i + 1] - self.u[2 * i + 1])
            })
            .sum();
        let work = ContactWork {
            body: self.work.body + body,
            relative: self.work.relative + solution.friction_work,
            support: self.work.support + solution.friction_support_work,
        };
        if ![
            work.body,
            work.relative,
            work.support,
            work.balance_residual(),
        ]
        .iter()
        .all(|x| x.is_finite())
        {
            return Err(SolidError::InvalidInput {
                what: "contact cumulative friction work is not finite".to_string(),
            });
        }
        let sliding_distance = self
            .sliding_distance
            .iter()
            .zip(&solution.sliding_distance_increment)
            .map(|(&distance, &increment)| accumulated_sliding_distance(distance, increment))
            .collect::<Result<Vec<_>, _>>()?;
        self.u.clone_from(&solution.u);
        self.time_s = time_s;
        self.sliding_distance = sliding_distance;
        self.work = work;
        Ok(solution)
    }
}

impl ContactProblem<'_> {
    fn node_count(&self) -> usize {
        self.hyper.mesh.nodes.len()
    }

    fn ndof(&self) -> usize {
        2 * self.node_count()
    }

    fn validate_inputs(&self, load: f64) -> Result<(), SolidError> {
        if self.node_count() == 0 {
            return Err(SolidError::InvalidInput {
                what: "contact problem needs at least one node".to_string(),
            });
        }
        if !load.is_finite() {
            return Err(SolidError::InvalidInput {
                what: format!("load={load} must be finite"),
            });
        }
        if !(self.tol.is_finite() && self.tol > 0.0) {
            return Err(SolidError::InvalidInput {
                what: format!("contact tolerance={} must be finite and positive", self.tol),
            });
        }
        if self.max_newton == 0 {
            return Err(SolidError::InvalidInput {
                what: "contact max_newton must be at least one".to_string(),
            });
        }
        self.barrier.validate()?;
        if let Some(friction) = self.friction {
            friction.validate()?;
        }
        let ndof = self.ndof();
        if let Some(&(dof, _)) = self.pins.iter().find(|(dof, _)| *dof >= ndof) {
            return Err(SolidError::InvalidInput {
                what: format!("contact pin dof {dof} is outside 0..{ndof}"),
            });
        }
        if let Some(&(dof, _)) = self.pins.iter().find(|(_, target)| !target.is_finite()) {
            return Err(SolidError::InvalidInput {
                what: format!("contact pin target for dof {dof} is not finite"),
            });
        }
        Ok(())
    }

    fn validate_state_len(&self, u: &[f64]) -> Result<(), SolidError> {
        let ndof = self.ndof();
        if u.len() != ndof {
            return Err(SolidError::InvalidInput {
                what: format!("contact state has {} entries, expected {ndof}", u.len()),
            });
        }
        if let Some((i, v)) = u.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(SolidError::InvalidInput {
                what: format!("contact state entry {i} is not finite ({v})"),
            });
        }
        Ok(())
    }

    /// Deformed position of node i.
    fn deformed(&self, u: &[f64], i: usize) -> [f64; 2] {
        let p = self.hyper.mesh.nodes[i];
        [p[0] + u[2 * i], p[1] + u[2 * i + 1]]
    }

    fn sdf_value(&self, u: &[f64], i: usize) -> Result<f64, SolidError> {
        let x = self.deformed(u, i);
        let d = self.sdf.value(x);
        if d.is_finite() {
            Ok(d)
        } else {
            Err(SolidError::InvalidInput {
                what: format!("contact SDF returned non-finite value {d} at node {i}"),
            })
        }
    }

    fn sdf_gradient(&self, x: [f64; 2]) -> Result<[f64; 2], SolidError> {
        let g = self.sdf.gradient(x);
        if g[0].is_finite() && g[1].is_finite() {
            Ok(g)
        } else {
            Err(SolidError::InvalidInput {
                what: format!(
                    "contact SDF returned non-finite gradient [{}, {}]",
                    g[0], g[1]
                ),
            })
        }
    }

    /// Minimum gap over all nodes at state u.
    fn min_gap(&self, u: &[f64]) -> Result<f64, SolidError> {
        self.validate_state_len(u)?;
        let mut min_gap = f64::INFINITY;
        for i in 0..self.node_count() {
            min_gap = min_gap.min(self.sdf_value(u, i)?);
        }
        Ok(min_gap)
    }

    /// Barrier energy at state u, excluding friction.
    fn barrier_energy(&self, u: &[f64]) -> Result<f64, SolidError> {
        self.validate_state_len(u)?;
        let mut total = 0.0;
        for i in 0..self.node_count() {
            total += self.barrier.value(self.sdf_value(u, i)?);
        }
        Ok(total)
    }

    /// Total energy for the line search (elastic may refuse a state).
    fn total_energy(
        &self,
        u: &[f64],
        load: f64,
        lag: Option<&FrictionLag>,
    ) -> Result<f64, SolidError> {
        let e = self
            .hyper
            .potential_energy(u, load)
            .ok_or(SolidError::SolveFailed {
                iters: 0,
                rel_residual: f64::INFINITY,
            })?;
        let mut total = e + self.barrier_energy(u)?;
        if let Some(lag) = lag {
            total += lag.energy(u);
        }
        if total.is_finite() {
            Ok(total)
        } else {
            Err(SolidError::SolveFailed {
                iters: 0,
                rel_residual: f64::INFINITY,
            })
        }
    }

    fn residual_norm_at(
        &self,
        u: &[f64],
        load: f64,
        lag: Option<&FrictionLag>,
    ) -> Result<f64, SolidError> {
        self.validate_state_len(u)?;
        let n = self.node_count();
        let ndof = self.ndof();
        let mut r = self.hyper.unconstrained_residual(u, load)?;
        for i in 0..n {
            let x = self.deformed(u, i);
            let d = self.sdf_value(u, i)?;
            if d < self.barrier.dhat {
                let gphi = self.sdf_gradient(x)?;
                let b1 = self.barrier.d1(d);
                for a in 0..2 {
                    r[2 * i + a] += b1 * gphi[a];
                }
            }
        }
        if let Some(lag) = lag {
            lag.add_residual(u, &mut r);
        }
        for &(d, target) in &self.pins {
            r[d] = u[d] - load * target;
        }
        debug_assert_eq!(r.len(), ndof);
        Self::finite_max_norm(&r, "contact trial residual")
    }

    fn finite_max_norm(values: &[f64], label: &str) -> Result<f64, SolidError> {
        if let Some(i) = values.iter().position(|value| !value.is_finite()) {
            let value = values[i];
            return Err(SolidError::InvalidInput {
                what: format!("{label} entry {i} is not finite ({value})"),
            });
        }
        let mut norm = 0.0f64;
        for &value in values {
            norm = norm.max(value.abs());
        }
        Ok(norm)
    }

    /// Keep the exact Newton step when it descends. Sliding can remove
    /// tangential stiffness and expose an indefinite elastic tangent;
    /// then regularize the search matrix, never the physical residual.
    fn descent_direction(
        h: &[f64],
        r: &[f64],
        pins: &[(usize, f64)],
        friction: Option<(&FrictionLag<'_>, &[f64])>,
    ) -> Result<Vec<f64>, SolidError> {
        let ndof = r.len();
        Self::finite_max_norm(h, "contact tangent")?;
        let rhs_norm = Self::finite_max_norm(r, "contact direction residual")?;
        let solve = |matrix: &[f64]| -> Option<Vec<f64>> {
            let factor = fs_la::factor::lu(matrix, ndof).ok()?;
            let mut direction: Vec<f64> = r.iter().map(|v| -v).collect();
            factor.solve(&mut direction);
            let slope: f64 = r.iter().zip(&direction).map(|(a, b)| a * b).sum();
            if !direction.iter().all(|v| v.is_finite()) || !slope.is_finite() || slope >= 0.0 {
                return None;
            }
            // Sliding can leave an almost singular rigid mode whose rounded
            // LU step descends yet does not solve the Newton equation. Admit
            // the actual linear residual before spending line-search trials.
            let mut defect = 0.0_f64;
            for (row, &rhs) in matrix.chunks_exact(ndof).zip(r) {
                let value = row
                    .iter()
                    .zip(&direction)
                    .fold(rhs, |sum, (&a, &d)| a.mul_add(d, sum));
                if !value.is_finite() {
                    return None;
                }
                defect = defect.max(value.abs());
            }
            (defect <= f64::EPSILON.sqrt() * rhs_norm).then_some(direction)
        };
        if let Some(direction) = solve(h) {
            return Ok(direction);
        }

        // Retain convergent exact Newton steps. Only an unresolved/ascent
        // direction needs the law-derived sliding search metric.
        let majorizer = friction.map(|(lag, u)| {
            let mut matrix = h.to_vec();
            lag.add_sliding_search_curvature(u, &mut matrix);
            for &(d, _) in pins {
                for c in 0..ndof {
                    matrix[d * ndof + c] = if c == d { 1.0 } else { 0.0 };
                }
            }
            matrix
        });
        if let Some(matrix) = majorizer.as_deref()
            && let Some(direction) = solve(matrix)
        {
            return Ok(direction);
        }
        let h = majorizer.as_deref().unwrap_or(h);

        let mut fixed = vec![false; ndof];
        for &(d, _) in pins {
            fixed[d] = true;
        }
        let scale = (0..ndof)
            .filter(|&i| !fixed[i])
            .map(|i| h[i * ndof + i].abs())
            .fold(0.0_f64, f64::max);
        let diagonal: Vec<f64> = (0..ndof)
            .map(|i| h[i * ndof + i].abs().max(scale * 1e-12))
            .collect();
        // A dimensionless shift follows local stiffness units. Pins keep
        // their identity equations; no artificial support enters equilibrium.
        let mut shift = 1e-6;
        for _ in 0..16 {
            let mut regularized = h.to_vec();
            for i in 0..ndof {
                if !fixed[i] {
                    regularized[i * ndof + i] += shift * diagonal[i];
                }
            }
            if let Some(direction) = solve(&regularized) {
                return Ok(direction);
            }
            shift *= 10.0;
        }
        Err(SolidError::SolveFailed {
            iters: 0,
            rel_residual: f64::INFINITY,
        })
    }

    /// Solve the barrier-augmented equilibrium at `load`.
    ///
    /// # Errors
    /// [`SolidError::NewtonStalled`] when the filtered Newton cannot
    /// reach tolerance; [`SolidError::SolveFailed`] on a singular
    /// system; [`SolidError::InvalidInput`] for infeasible or
    /// non-finite contact data; material refusals propagate.
    pub fn solve(&self, load: f64) -> Result<ContactSolution, SolidError> {
        self.solve_from(load, &vec![0.0; self.ndof()])
    }

    /// Solve an incremental equilibrium from a previous displacement.
    /// The previous state is both the initial iterate and the physical
    /// friction reference, held fixed throughout every Newton/lag round.
    ///
    /// # Errors
    /// The same refusals as [`Self::solve`], including invalid, non-finite,
    /// or intersecting reference states and unconverged friction lags.
    pub fn solve_from(
        &self,
        load: f64,
        reference_u: &[f64],
    ) -> Result<ContactSolution, SolidError> {
        self.solve_increment(load, reference_u, None, self.friction, None)
    }

    /// Solve with prescribed obstacle material displacement at each solid node.
    /// Entries are `[dx, dy]` in world coordinates over this physical increment,
    /// in the same length units as `reference_u`. The displacement is not scaled
    /// by `load` and remains fixed through every Newton and normal-load lag round.
    /// Friction opposes the tangential part of
    /// `u - reference_u - surface_displacement`; normal material motion does not
    /// itself create tangential traction.
    ///
    /// The caller's `sdf` supplies the current obstacle geometry independently.
    /// For example, a conveyor's material can move while its planar SDF stays
    /// unchanged. This method does not advect the SDF or integrate its trajectory;
    /// the initial body state must remain feasible against the supplied chart.
    ///
    /// # Errors
    /// The same refusals as [`Self::solve_from`], plus [`SolidError::InvalidInput`]
    /// for a displacement count different from the node count or non-finite data.
    pub fn solve_from_with_surface_displacement(
        &self,
        load: f64,
        reference_u: &[f64],
        surface_displacement: &[[f64; 2]],
    ) -> Result<ContactSolution, SolidError> {
        self.solve_increment(
            load,
            reference_u,
            Some(surface_displacement),
            self.friction,
            None,
        )
    }

    /// Solve a quasistatic physical interval using relative-velocity friction.
    /// The positive `regularization_speed` is in displacement units per second;
    /// this interval uses Huber width `dt_s * regularization_speed` instead of
    /// the problem's displacement-based `Friction::eps_v`. All other friction
    /// settings, geometry and solver tolerances are unchanged. The surface input
    /// is displacement over this interval, not velocity. With friction disabled,
    /// the speed is admitted but does not affect equilibrium.
    ///
    /// The returned work is an endpoint quadrature over this interval, not an
    /// exact continuous-trajectory integral. [`ContactTrajectory`] accumulates
    /// these products and advances accepted state transactionally.
    ///
    /// # Errors
    /// The same refusals as [`Self::solve_from_with_surface_displacement`], plus
    /// nonpositive/nonfinite time or speed, or an unrepresentable smoothing width.
    pub fn solve_timed_from(
        &self,
        load: f64,
        reference_u: &[f64],
        surface_displacement: &[[f64; 2]],
        dt_s: f64,
        regularization_speed: f64,
    ) -> Result<ContactSolution, SolidError> {
        let friction = self.timed_friction(dt_s, regularization_speed)?;
        self.solve_increment(
            load,
            reference_u,
            Some(surface_displacement),
            friction,
            None,
        )
    }

    /// Solve the original velocity-regularized contact with one optional source
    /// binding per node. Every active node requires a binding; no global mu or
    /// material-name fallback supplies a missing source. `self.friction` must be
    /// enabled: its round budget is retained and its mu is replaced everywhere
    /// by each source coefficient. The timed smoothing width remains unchanged.
    ///
    /// Normal loads, tangent frames and source coefficients refresh together at
    /// each outer lag. Source evaluation stays outside inner Newton iterations.
    /// The final refreshed physical residual must meet the original tolerance;
    /// frozen-coefficient convergence alone cannot accept a candidate. Nonlinear
    /// source dependence can exhaust that budget; no global uniqueness is claimed.
    ///
    /// All source inputs use SI and the plane-strain unit-depth convention.
    /// Temperatures are prescribed over this interval, not updated from friction
    /// work. Secant speed and endpoint work share the original discretization;
    /// their continuous-time accuracy requires temporal refinement.
    ///
    /// # Errors
    /// Original timed-contact refusals, missing active bindings, invalid source
    /// domains, unsupported source coordinates or unequal static/kinetic values.
    /// Borrowed sources, conditions and reference displacements never mutate.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_timed_from_with_sources(
        &self,
        load: f64,
        reference_u: &[f64],
        surface_displacement: &[[f64; 2]],
        dt_s: f64,
        regularization_speed: f64,
        bindings: &[Option<ContactFrictionBinding<'_>>],
    ) -> Result<ContactSolution, SolidError> {
        self.solve_timed_sourced_increment(
            load,
            reference_u,
            surface_displacement,
            dt_s,
            regularization_speed,
            bindings,
            None,
        )
    }

    /// Solve sourced contact with explicitly accepted per-node sliding history.
    /// Each distance source is queried at `accepted_distance + abs(relative_slip)`
    /// in the current final tangent frame, consistently with its secant speed.
    /// Every lag starts from the same accepted distances, so numerical iterations
    /// never age the interface. Inactive nodes retain their previous distance.
    /// The borrowed history never mutates; advance it using the returned distance
    /// increments only after accepting the entire physical step. Alternatively,
    /// [`ContactTrajectory::advance_with_sources`] owns this transaction.
    ///
    /// This is backward-Euler sliding-distance quadrature. Time steps must resolve
    /// contact onset, tangent rotation and slip reversals; the endpoint increment
    /// cannot reconstruct unresolved within-step arc length or reversal history.
    ///
    /// # Errors
    /// All sourced timed-solve refusals plus invalid/unrepresentable history.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_timed_from_with_source_history(
        &self,
        load: f64,
        reference_u: &[f64],
        surface_displacement: &[[f64; 2]],
        dt_s: f64,
        regularization_speed: f64,
        bindings: &[Option<ContactFrictionBinding<'_>>],
        accepted_sliding_distance: &[f64],
    ) -> Result<ContactSolution, SolidError> {
        validate_sliding_history(accepted_sliding_distance, self.node_count())?;
        self.solve_timed_sourced_increment(
            load,
            reference_u,
            surface_displacement,
            dt_s,
            regularization_speed,
            bindings,
            Some(accepted_sliding_distance),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_timed_sourced_increment(
        &self,
        load: f64,
        reference_u: &[f64],
        surface_displacement: &[[f64; 2]],
        dt_s: f64,
        regularization_speed: f64,
        bindings: &[Option<ContactFrictionBinding<'_>>],
        accepted_sliding_distance: Option<&[f64]>,
    ) -> Result<ContactSolution, SolidError> {
        let friction = self.timed_friction(dt_s, regularization_speed)?;
        if friction.is_none() || bindings.len() != self.node_count() {
            return Err(SolidError::InvalidInput {
                what: "sourced friction requires enabled friction and one binding slot per node"
                    .to_string(),
            });
        }
        self.solve_increment(
            load,
            reference_u,
            Some(surface_displacement),
            friction,
            Some(&FrictionSources {
                bindings,
                dt_s,
                accepted_sliding_distance,
            }),
        )
    }

    fn timed_friction(
        &self,
        dt_s: f64,
        regularization_speed: f64,
    ) -> Result<Option<Friction>, SolidError> {
        let width = dt_s * regularization_speed;
        if !dt_s.is_finite()
            || dt_s <= 0.0
            || !regularization_speed.is_finite()
            || regularization_speed <= 0.0
            || !width.is_finite()
            || width <= 0.0
        {
            return Err(SolidError::InvalidInput {
                what: "contact time, regularization speed and their product must be finite and positive"
                    .to_string(),
            });
        }
        Ok(self.friction.map(|f| Friction { eps_v: width, ..f }))
    }

    #[allow(clippy::too_many_lines)] // contact Newton + audited line search is one proof path
    fn solve_increment(
        &self,
        load: f64,
        reference_u: &[f64],
        surface_displacement: Option<&[[f64; 2]]>,
        friction: Option<Friction>,
        sources: Option<&FrictionSources<'_, '_>>,
    ) -> Result<ContactSolution, SolidError> {
        self.validate_inputs(load)?;
        self.validate_state_len(reference_u)?;
        let n = self.node_count();
        let ndof = self.ndof();
        if let Some(displacements) = surface_displacement {
            if displacements.len() != n {
                return Err(SolidError::InvalidInput {
                    what: format!(
                        "contact surface displacement has {} nodes, expected {n}",
                        displacements.len()
                    ),
                });
            }
            if let Some(i) = displacements
                .iter()
                .position(|d| !d[0].is_finite() || !d[1].is_finite())
            {
                return Err(SolidError::InvalidInput {
                    what: format!("contact surface displacement at node {i} is not finite"),
                });
            }
        }
        let mut u = reference_u.to_vec();
        let initial_gap = self.min_gap(&u)?;
        if initial_gap <= 0.0 {
            return Err(SolidError::InvalidInput {
                what: format!(
                    "IPC requires an intersection-free initial state; min gap is {initial_gap:.3e}"
                ),
            });
        }
        let mut min_gap_ever = initial_gap;
        // A translation-independent reference length for admitting only a
        // converged, tiny Newton correction when potential differences are
        // unresolved numerically. This is not an energy-error certificate.
        let mut minimum_edge = f64::INFINITY;
        for element in &self.hyper.mesh.elems {
            for edge in 0..element.len() {
                let a = self.hyper.mesh.nodes[element[edge]];
                let b = self.hyper.mesh.nodes[element[(edge + 1) % element.len()]];
                let length = (a[0] - b[0]).abs().max((a[1] - b[1]).abs());
                if length.is_finite() && length > 0.0 {
                    minimum_edge = minimum_edge.min(length);
                }
            }
        }
        let terminal_step_limit = if minimum_edge.is_finite() {
            f64::EPSILON.sqrt() * minimum_edge
        } else {
            0.0
        };
        let mut iterations = 0u32;
        let rounds = friction.map_or(1, |f| f.rounds);
        // The lag starts from the INITIAL state: the barrier is
        // already active there in any sensible fixture, so friction
        // grounds tangential rigid modes from the first round (a
        // frictionless first round with no pins was measured singular).
        let mut lag: Option<FrictionLag> = match friction {
            Some(fr) => Some(FrictionLag::capture(
                self,
                reference_u,
                surface_displacement,
                &u,
                fr,
                sources,
            )?),
            None => None,
        };
        let mut residual = f64::INFINITY;
        let mut lag_history = Vec::new();
        let mut prev_lag_residual = f64::INFINITY;
        let mut lag_omega = 1.0_f64;
        let mut prev_strength_residual: Option<Vec<f64>> = None;
        let mut relaxing = false;
        for _round in 0..rounds {
            let mut stalled = true;
            let mut history = Vec::new();
            for _ in 0..self.max_newton {
                iterations += 1;
                let (mut r, k) = self.hyper.residual_and_tangent(&u, load)?;
                let mut h = k.to_dense();
                // Barrier terms (+ friction if lagged).
                for i in 0..n {
                    let x = self.deformed(&u, i);
                    let d = self.sdf_value(&u, i)?;
                    if d < self.barrier.dhat {
                        let gphi = self.sdf_gradient(x)?;
                        let b1 = self.barrier.d1(d);
                        let b2 = self.barrier.d2(d);
                        for a in 0..2 {
                            r[2 * i + a] += b1 * gphi[a];
                            for b in 0..2 {
                                h[(2 * i + a) * ndof + (2 * i + b)] += b2 * gphi[a] * gphi[b];
                            }
                        }
                    }
                }
                if let Some(l) = &lag {
                    l.add_terms(&u, &mut r, &mut h);
                }
                // Pins: identity rows driving u[d] to load·target.
                for &(d, target) in &self.pins {
                    r[d] = u[d] - load * target;
                    for c in 0..ndof {
                        h[d * ndof + c] = if c == d { 1.0 } else { 0.0 };
                    }
                }
                residual = Self::finite_max_norm(&r, "contact residual")?;
                history.push(residual);
                if residual < self.tol {
                    stalled = false;
                    break;
                }
                // A non-descent Newton direction must not consume forty
                // expensive trial residuals before the gradient fallback.
                let du = Self::descent_direction(
                    &h,
                    &r,
                    &self.pins,
                    lag.as_ref().map(|l| (l, u.as_slice())),
                )?;
                // Normal-closing filter: tangential slip should not be
                // throttled by the normal gap. The subsequent φ > 0
                // audit rejects any curved-SDF trial this first-order
                // cap does not already exclude.
                let mut alpha = 1.0f64;
                for i in 0..n {
                    let x = self.deformed(&u, i);
                    let d = self.sdf_value(&u, i)?;
                    let gphi = self.sdf_gradient(x)?;
                    let closing = -(gphi[0] * du[2 * i] + gphi[1] * du[2 * i + 1]);
                    if closing > 0.0 {
                        alpha = alpha.min(0.9 * d / closing);
                    }
                }
                alpha = alpha.min(1.0);
                // Armijo on the total energy with the φ > 0 audit.
                let e0 = self.total_energy(&u, load, lag.as_ref())?;
                let slope: f64 = r.iter().zip(&du).map(|(a, b)| a * b).sum();
                let pins_pending = self.pins.iter().any(|&(d, _)| r[d].abs() >= self.tol);
                let admits = |trial: &[f64], armijo_limit: f64, terminal_step: bool| {
                    let Ok(e1) = self.total_energy(trial, load, lag.as_ref()) else {
                        return false;
                    };
                    let energy_decreased = e1 <= armijo_limit;
                    // Switching freely between energy and residual decrease
                    // can cycle. At satisfied constraints, the residual route
                    // may increase energy only within scaled roundoff. Pending
                    // prescribed displacements can legitimately supply work.
                    let roundoff = 64.0 * f64::EPSILON * e0.abs().max(e1.abs());
                    let residual_route = pins_pending || e1 - e0 <= roundoff;
                    if !energy_decreased && !residual_route && !terminal_step {
                        return false;
                    }
                    // Forces also admit the material stretch domain, which
                    // the potential-energy probe alone does not check. Only
                    // an already converged tiny Newton correction may bypass
                    // unresolved energy differences; no unconverged cycle can.
                    self.residual_norm_at(trial, load, lag.as_ref())
                        .is_ok_and(|rr| {
                            energy_decreased
                                || (residual_route && rr <= 0.9 * residual)
                                || (terminal_step && rr < self.tol)
                        })
                };
                let mut accepted = false;
                for _ in 0..40 {
                    let trial: Vec<f64> = u
                        .iter()
                        .zip(&du)
                        .map(|(a, b)| alpha.mul_add(*b, *a))
                        .collect();
                    let gap = self.min_gap(&trial)?;
                    let terminal_step = trial
                        .iter()
                        .zip(&u)
                        .all(|(a, b)| (a - b).abs() <= terminal_step_limit);
                    if gap > 0.0 && admits(&trial, (1e-4 * alpha).mul_add(slope, e0), terminal_step)
                    {
                        u = trial;
                        min_gap_ever = min_gap_ever.min(gap);
                        accepted = true;
                        break;
                    }
                    alpha *= 0.5;
                }
                if !accepted {
                    // The contact Hessian is intentionally a PSD
                    // approximation (the SDF curvature term is
                    // dropped). If that
                    // Newton direction is not an energy descent, fall
                    // back to the true residual-gradient direction.
                    let du_sd: Vec<f64> = r.iter().map(|v| -v).collect();
                    let slope_sd: f64 = -r.iter().map(|v| v * v).sum::<f64>();
                    let mut alpha_sd = 1.0f64;
                    for i in 0..n {
                        let x = self.deformed(&u, i);
                        let d = self.sdf_value(&u, i)?;
                        let gphi = self.sdf_gradient(x)?;
                        let closing = -(gphi[0] * du_sd[2 * i] + gphi[1] * du_sd[2 * i + 1]);
                        if closing > 0.0 {
                            alpha_sd = alpha_sd.min(0.9 * d / closing);
                        }
                    }
                    alpha_sd = alpha_sd.min(1.0);
                    for _ in 0..40 {
                        let trial: Vec<f64> = u
                            .iter()
                            .zip(&du_sd)
                            .map(|(a, b)| alpha_sd.mul_add(*b, *a))
                            .collect();
                        let gap = self.min_gap(&trial)?;
                        if gap > 0.0
                            && admits(&trial, (1e-4 * alpha_sd).mul_add(slope_sd, e0), false)
                        {
                            u = trial;
                            min_gap_ever = min_gap_ever.min(gap);
                            accepted = true;
                            break;
                        }
                        alpha_sd *= 0.5;
                    }
                }
                if !accepted {
                    return Err(SolidError::NewtonStalled { history });
                }
            }
            if stalled {
                return Err(SolidError::NewtonStalled { history });
            }
            // Refresh normal load, tangent frame and any original source at
            // the actual candidate. Numerical iterations never advance the
            // physical slip reference, source history or temperature.
            if let Some(fr) = friction {
                let fresh =
                    FrictionLag::capture(self, reference_u, surface_displacement, &u, fr, sources)?;
                residual = self.residual_norm_at(&u, load, Some(&fresh))?;
                lag_history.push(residual);
                if residual < self.tol {
                    lag = Some(fresh);
                    break;
                }
                let next_lag = if let Some(prev_lag) = lag.as_ref() {
                    if !relaxing && residual >= 0.9 * prev_lag_residual {
                        relaxing = true;
                    }
                    let prev_s: Vec<f64> = (0..n).map(|i| prev_lag.strength(i)).collect();
                    let curr_r: Vec<f64> = (0..n).map(|i| fresh.strength(i) - prev_s[i]).collect();
                    if relaxing {
                        if let Some(prev_r) = prev_strength_residual.as_ref() {
                            let mut num = 0.0_f64;
                            let mut den = 0.0_f64;
                            for (&rp, &rc) in prev_r.iter().zip(&curr_r) {
                                let dr = rc - rp;
                                num = rp.mul_add(dr, num);
                                den = dr.mul_add(dr, den);
                            }
                            if den > 0.0 && num.is_finite() && den.is_finite() {
                                let aitken = -lag_omega * (num / den);
                                if aitken.is_finite() && aitken > 0.0 {
                                    lag_omega = aitken.clamp(1e-4, 1.0);
                                } else {
                                    lag_omega = (0.5 * lag_omega).max(1e-4);
                                }
                            } else {
                                lag_omega = (0.5 * lag_omega).max(1e-4);
                            }
                        } else {
                            lag_omega = 0.5;
                        }
                        prev_strength_residual = Some(curr_r);
                        let blended: Vec<f64> = (0..n)
                            .map(|i| {
                                if fresh.frames[i].0 == [0.0; 2] {
                                    0.0
                                } else {
                                    (prev_s[i] + lag_omega * (fresh.strength(i) - prev_s[i]))
                                        .max(0.0)
                                }
                            })
                            .collect();
                        let mut relaxed = fresh;
                        relaxed.relaxed_strength = Some(blended);
                        relaxed
                    } else {
                        prev_strength_residual = Some(curr_r);
                        fresh
                    }
                } else {
                    fresh
                };
                prev_lag_residual = residual;
                lag = Some(next_lag);
            } else {
                break;
            }
        }
        if residual >= self.tol {
            return Err(SolidError::NewtonStalled {
                history: lag_history,
            });
        }
        let mut reactions = vec![[0.0f64; 2]; n];
        for (i, reaction) in reactions.iter_mut().enumerate() {
            let x = self.deformed(&u, i);
            let d = self.sdf_value(&u, i)?;
            if d < self.barrier.dhat {
                let gphi = self.sdf_gradient(x)?;
                let b1 = self.barrier.d1(d);
                *reaction = [-b1 * gphi[0], -b1 * gphi[1]];
            }
        }
        let mut friction_residual = vec![0.0; ndof];
        let friction_work_per_node = if let Some(lag) = &lag {
            lag.add_residual(&u, &mut friction_residual);
            lag.work_per_node(&u)
        } else {
            vec![0.0; n]
        };
        let friction_work = friction_work_per_node.iter().sum::<f64>();
        // f_t is the negative residual. Its work on the solid and on the
        // prescribed surface closes W_body + D_relative = W_support.
        let friction_support_work = surface_displacement.map_or(0.0, |displacements| {
            friction_residual
                .chunks_exact(2)
                .zip(displacements)
                .map(|(r, d)| -r[0] * d[0] - r[1] * d[1])
                .sum::<f64>()
        });
        if !friction_work.is_finite() || !friction_support_work.is_finite() {
            return Err(SolidError::InvalidInput {
                what: "contact friction work is not finite".to_string(),
            });
        }
        let friction_reactions = friction_residual
            .chunks_exact(2)
            .map(|r| [-r[0], -r[1]])
            .collect();
        let sliding_distance_increment = (0..n)
            .map(|i| {
                lag.as_ref().map_or(0.0, |lag| {
                    if lag.frames[i].0 == [0.0; 2] {
                        0.0
                    } else {
                        lag.slip(&u, i).abs()
                    }
                })
            })
            .collect();
        Ok(ContactSolution {
            min_gap: self.min_gap(&u)?,
            min_gap_ever,
            barrier_energy: self.barrier_energy(&u)?,
            reactions,
            friction_reactions,
            friction_work,
            friction_work_per_node,
            friction_support_work,
            sliding_distance_increment,
            friction_sources: lag.and_then(|lag| lag.sources).unwrap_or_default(),
            iterations,
            residual,
            u,
        })
    }

    /// Equilibrium-constrained gradient of `J = j·u` with respect to a
    /// rigid TRANSLATION of the obstacle along unit direction `e`
    /// (differentiable contact): solve `Hᵀλ = j` at the solution and
    /// return `−λᵀ ∂r/∂h`, with `∂r/∂h = −b″(∇φ·e)∇φ` per active node
    /// (exact for planar obstacles; first-order in curvature
    /// otherwise — documented, gated against FD by the battery).
    ///
    /// # Errors
    /// [`SolidError::SolveFailed`] on a singular adjoint system;
    /// [`SolidError::InvalidInput`] for non-finite or unsupported
    /// contact-adjoint inputs.
    pub fn translation_gradient(
        &self,
        sol: &ContactSolution,
        load: f64,
        j: &[f64],
        e: [f64; 2],
    ) -> Result<f64, SolidError> {
        self.validate_inputs(load)?;
        self.validate_state_len(&sol.u)?;
        let n = self.node_count();
        let ndof = self.ndof();
        if j.len() != ndof {
            return Err(SolidError::InvalidInput {
                what: format!(
                    "contact adjoint seed has {} entries, expected {ndof}",
                    j.len()
                ),
            });
        }
        if !j.iter().all(|v| v.is_finite()) {
            return Err(SolidError::InvalidInput {
                what: "contact adjoint seed contains a non-finite entry".to_string(),
            });
        }
        if !(e[0].is_finite() && e[1].is_finite()) {
            return Err(SolidError::InvalidInput {
                what: format!(
                    "contact translation direction [{}, {}] is non-finite",
                    e[0], e[1]
                ),
            });
        }
        if self.friction.is_some() {
            return Err(SolidError::InvalidInput {
                what: "contact translation_gradient is currently frictionless-only".to_string(),
            });
        }
        let (_, k) = self.hyper.residual_and_tangent(&sol.u, load)?;
        let mut h = k.to_dense();
        for i in 0..n {
            let x = self.deformed(&sol.u, i);
            let d = self.sdf_value(&sol.u, i)?;
            if d < self.barrier.dhat {
                let gphi = self.sdf_gradient(x)?;
                let b2 = self.barrier.d2(d);
                for a in 0..2 {
                    for b in 0..2 {
                        h[(2 * i + a) * ndof + (2 * i + b)] += b2 * gphi[a] * gphi[b];
                    }
                }
            }
        }
        for &(d, _) in &self.pins {
            for c in 0..ndof {
                h[d * ndof + c] = if c == d { 1.0 } else { 0.0 };
            }
        }
        // Transpose for the adjoint (H is symmetric here, but keep the
        // transpose explicit against future nonsymmetric terms).
        let mut ht = vec![0.0f64; ndof * ndof];
        for r in 0..ndof {
            for c in 0..ndof {
                ht[c * ndof + r] = h[r * ndof + c];
            }
        }
        let f = fs_la::factor::lu(&ht, ndof).map_err(|_| SolidError::SolveFailed {
            iters: 0,
            rel_residual: f64::INFINITY,
        })?;
        let mut lam = j.to_vec();
        f.solve(&mut lam);
        let mut dj = 0.0f64;
        for i in 0..n {
            let x = self.deformed(&sol.u, i);
            let d = self.sdf_value(&sol.u, i)?;
            if d < self.barrier.dhat {
                let gphi = self.sdf_gradient(x)?;
                let b2 = self.barrier.d2(d);
                let de_dh = -(gphi[0] * e[0] + gphi[1] * e[1]);
                for a in 0..2 {
                    let dr_dh = b2 * de_dh * gphi[a];
                    dj -= lam[2 * i + a] * dr_dh;
                }
            }
        }
        Ok(dj)
    }
}

/// Normal force and tangent frame lagged at the previous outer iterate.
/// The physical displacement reference is fixed for the entire solve.
struct FrictionLag<'a> {
    settings: Friction,
    reference_u: &'a [f64],
    surface_displacement: Option<&'a [[f64; 2]]>,
    /// Per node: (unit tangent, lagged normal force magnitude).
    frames: Vec<([f64; 2], f64)>,
    /// Present only on the source-bound route; inactive nodes have no query.
    sources: Option<Vec<Option<ContactFrictionSample>>>,
    /// Optional Aitken-damped per-node frozen strength `mu * lambda` used only
    /// by inner Newton when raw Picard outer-lag updates oscillate (e.g. steep
    /// rate-strengthening friction). Convergence is always checked and accepted
    /// strictly against unrelaxed `FrictionLag::capture` (`relaxed_strength: None`).
    relaxed_strength: Option<Vec<f64>>,
}

impl<'a> FrictionLag<'a> {
    fn capture(
        cp: &ContactProblem<'_>,
        reference_u: &'a [f64],
        surface_displacement: Option<&'a [[f64; 2]]>,
        u: &[f64],
        settings: Friction,
        sources: Option<&FrictionSources<'_, '_>>,
    ) -> Result<Self, SolidError> {
        let mut frames = Vec::with_capacity(cp.node_count());
        for i in 0..cp.node_count() {
            let d = cp.sdf_value(u, i)?;
            if d >= cp.barrier.dhat {
                frames.push(([0.0; 2], 0.0));
                continue;
            }
            let g = cp.sdf_gradient(cp.deformed(u, i))?;
            let gn = g[0].hypot(g[1]);
            if !gn.is_finite() || gn <= 0.0 {
                return Err(SolidError::InvalidInput {
                    what: format!("active contact normal at node {i} has invalid norm {gn}"),
                });
            }
            // CutSdf permits level sets with non-unit gradients: the
            // physical barrier force magnitude includes the gradient norm.
            let lambda = -cp.barrier.d1(d) * gn;
            if !lambda.is_finite() || lambda < 0.0 {
                return Err(SolidError::InvalidInput {
                    what: format!("contact normal force at node {i} is invalid ({lambda})"),
                });
            }
            frames.push(([-g[1] / gn, g[0] / gn], lambda));
        }
        let mut lag = Self {
            settings,
            reference_u,
            surface_displacement,
            frames,
            sources: None,
            relaxed_strength: None,
        };
        if let Some(sources) = sources {
            let mut samples = Vec::with_capacity(cp.node_count());
            for (i, &(tangent, normal)) in lag.frames.iter().enumerate() {
                if tangent == [0.0; 2] {
                    samples.push(None);
                    continue;
                }
                let binding =
                    sources.bindings[i]
                        .as_ref()
                        .ok_or_else(|| SolidError::InvalidInput {
                            what: format!("active contact node {i} has no friction source binding"),
                        })?;
                samples.push(Some(
                    binding.sample(
                        i,
                        normal,
                        lag.slip(u, i),
                        sources.dt_s,
                        sources
                            .accepted_sliding_distance
                            .map(|distance| distance[i]),
                    )?,
                ));
            }
            lag.sources = Some(samples);
        }
        Ok(lag)
    }

    fn coefficient(&self, node: usize) -> f64 {
        self.sources.as_ref().map_or(self.settings.mu, |sources| {
            sources[node]
                .as_ref()
                .map_or(0.0, |sample| sample.coefficient)
        })
    }

    fn strength(&self, node: usize) -> f64 {
        if let Some(strengths) = &self.relaxed_strength {
            strengths[node]
        } else {
            self.coefficient(node) * self.frames[node].1
        }
    }

    /// Signed scalar slip in the frozen 2D tangent frame.
    fn slip(&self, u: &[f64], i: usize) -> f64 {
        let t = self.frames[i].0;
        let surface = self.surface_displacement.map_or([0.0; 2], |d| d[i]);
        t[0].mul_add(
            u[2 * i] - self.reference_u[2 * i] - surface[0],
            t[1] * (u[2 * i + 1] - self.reference_u[2 * i + 1] - surface[1]),
        )
    }

    /// Huber value: quadratic below eps_v, linear above (C¹, convex).
    fn huber(&self, s: f64) -> f64 {
        let e = self.settings.eps_v;
        let s = s.abs();
        if s <= e {
            s * s / (2.0 * e)
        } else {
            s - e / 2.0
        }
    }

    fn huber_d1(&self, s: f64) -> f64 {
        (s / self.settings.eps_v).clamp(-1.0, 1.0)
    }

    fn energy(&self, u: &[f64]) -> f64 {
        self.frames
            .iter()
            .enumerate()
            .map(|(i, _)| self.strength(i) * self.huber(self.slip(u, i)))
            .sum()
    }

    fn add_residual(&self, u: &[f64], r: &mut [f64]) {
        for (i, &(t, _)) in self.frames.iter().enumerate() {
            let g = self.strength(i) * self.huber_d1(self.slip(u, i));
            for a in 0..2 {
                r[2 * i + a] += g * t[a];
            }
        }
    }

    /// Exact gradient and Hessian of the frozen-frame Huber potential.
    /// In 2D its sliding branch is linear and has zero curvature.
    fn add_terms(&self, u: &[f64], r: &mut [f64], h: &mut [f64]) {
        let ndof = r.len();
        for (i, &(t, _)) in self.frames.iter().enumerate() {
            let slip = self.slip(u, i);
            let coef = self.strength(i);
            let g = coef * self.huber_d1(slip);
            let k = if slip.abs() < self.settings.eps_v {
                coef / self.settings.eps_v
            } else {
                0.0
            };
            for a in 0..2 {
                r[2 * i + a] += g * t[a];
                for b in 0..2 {
                    h[(2 * i + a) * ndof + 2 * i + b] += k * t[a] * t[b];
                }
            }
        }
    }

    /// The Huber potential is min_{w >= eps} s²/(2w) + w/2 - eps/2.
    /// Freezing w=max(eps,|s|) gives a quadratic upper bound with the same
    /// value and gradient. Its sliding curvature grounds rigid search modes
    /// at the current slip scale without changing forces or the true Hessian.
    fn add_sliding_search_curvature(&self, u: &[f64], h: &mut [f64]) {
        let ndof = u.len();
        for (i, &(t, _)) in self.frames.iter().enumerate() {
            let slip = self.slip(u, i).abs();
            if slip >= self.settings.eps_v {
                let k = self.strength(i) / slip;
                for a in 0..2 {
                    for b in 0..2 {
                        h[(2 * i + a) * ndof + 2 * i + b] += k * t[a] * t[b];
                    }
                }
            }
        }
    }

    fn work_per_node(&self, u: &[f64]) -> Vec<f64> {
        self.frames
            .iter()
            .enumerate()
            .map(|(i, _)| {
                let slip = self.slip(u, i);
                self.strength(i) * self.huber_d1(slip) * slip
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hyper2d::NewtonSettings;
    use crate::mesh2::Mesh2;
    use fs_cutfem::sdf::Circle;
    use fs_material::hyper::{Hyperelastic, HyperelasticModel};

    #[test]
    fn contact_direction_preserves_newton_and_regularizes_ascent() {
        let positive = [4.0, 1.0, 1.0, 3.0];
        let residual = [1.0, -2.0];
        let direction = ContactProblem::descent_direction(&positive, &residual, &[], None)
            .expect("exact Newton direction");
        for i in 0..2 {
            let defect =
                positive[2 * i] * direction[0] + positive[2 * i + 1] * direction[1] + residual[i];
            assert!(defect.abs() < 1e-14, "well-posed Newton must stay exact");
        }

        // The unregularized solve would ascend: [1, -0.1]·[1, 0.2] > 0.
        let indefinite = [-1.0, 0.0, 0.0, 2.0];
        let residual = [1.0, 0.2];
        let direction = ContactProblem::descent_direction(&indefinite, &residual, &[], None)
            .expect("regularized descent");
        assert!(direction[0] < 0.0 && direction[1] < 0.0);
        assert!(
            residual
                .iter()
                .zip(&direction)
                .map(|(r, d)| r * d)
                .sum::<f64>()
                < 0.0
        );
        assert_eq!(
            indefinite,
            [-1.0, 0.0, 0.0, 2.0],
            "physical tangent unchanged"
        );

        let pinned = [1.0, 0.0, 0.0, 3.0, -1.0, 0.0, 0.0, 0.0, 2.0];
        let residual = [0.25, 1.0, 0.2];
        let direction = ContactProblem::descent_direction(&pinned, &residual, &[(0, 0.0)], None)
            .expect("pin-preserving descent");
        assert!(
            (direction[0] + 0.25).abs() < 1e-14,
            "pin equation unchanged"
        );
        assert!(
            residual
                .iter()
                .zip(&direction)
                .map(|(r, d)| r * d)
                .sum::<f64>()
                < 0.0
        );
    }

    #[test]
    fn friction_curved_frame_derivatives() {
        let mesh = Mesh2::quads(1.0, 1.0, 1, 1);
        let material = Hyperelastic::new(
            HyperelasticModel::NeoHookean {
                mu: 1.0,
                lambda: 3.0,
            },
            3.0,
        )
        .expect("material");
        let hyper = HyperProblem {
            mesh: &mesh,
            material: &material,
            dirichlet: vec![],
            traction: vec![],
            settings: NewtonSettings::default(),
        };
        let circle = Circle {
            center: [-1.0, -1.0],
            radius: 0.5,
        };
        let cp = ContactProblem {
            hyper: &hyper,
            sdf: &circle,
            barrier: Barrier {
                kappa: 1.0,
                dhat: 3.0,
            },
            friction: None,
            pins: vec![],
            max_newton: 30,
            tol: 1e-9,
        };
        let reference = vec![0.0; cp.ndof()];
        let lag = FrictionLag::capture(
            &cp,
            &reference,
            None,
            &reference,
            Friction {
                mu: 0.5,
                eps_v: 0.01,
                rounds: 1,
            },
            None,
        )
        .expect("lag");
        for slip in [0.0, 0.001, 0.04, -0.04] {
            let mut u = reference.clone();
            for (i, &(t, _)) in lag.frames.iter().enumerate() {
                u[2 * i] = slip * t[0];
                u[2 * i + 1] = slip * t[1];
            }
            let n = u.len();
            let mut r = vec![0.0; n];
            let mut h = vec![0.0; n * n];
            lag.add_terms(&u, &mut r, &mut h);
            let delta = 1e-7;
            for j in 0..n {
                let mut plus = u.clone();
                let mut minus = u.clone();
                plus[j] += delta;
                minus[j] -= delta;
                let gradient = (lag.energy(&plus) - lag.energy(&minus)) / (2.0 * delta);
                assert!(
                    (gradient - r[j]).abs() < 1e-7 * r[j].abs().max(1.0),
                    "slip={slip}, dof={j}: energy derivative {gradient} != {}",
                    r[j]
                );
                let mut rp = vec![0.0; n];
                let mut rm = vec![0.0; n];
                lag.add_residual(&plus, &mut rp);
                lag.add_residual(&minus, &mut rm);
                for i in 0..n {
                    let derivative = (rp[i] - rm[i]) / (2.0 * delta);
                    let hij = h[i * n + j];
                    assert!(
                        (derivative - hij).abs() < 1e-7 * hij.abs().max(1.0),
                        "slip={slip}, ({i},{j}): residual derivative {derivative} != {hij}"
                    );
                }
            }
            assert!(lag.work_per_node(&u).iter().all(|&work| work >= 0.0));

            // Independently check the search model's global upper bound;
            // the derivative checks above continue to use the true Hessian.
            let mut search = h.clone();
            lag.add_sliding_search_curvature(&u, &mut search);
            for increment in [-0.08, -0.003, 0.0, 0.003, 0.08] {
                let mut trial = u.clone();
                for (i, &(t, _)) in lag.frames.iter().enumerate() {
                    trial[2 * i] += increment * t[0];
                    trial[2 * i + 1] += increment * t[1];
                }
                let du: Vec<f64> = trial.iter().zip(&u).map(|(a, b)| a - b).collect();
                let mut bound = lag.energy(&u);
                for i in 0..n {
                    bound += r[i] * du[i];
                    for j in 0..n {
                        bound += 0.5 * du[i] * search[i * n + j] * du[j];
                    }
                }
                assert!(lag.energy(&trial) <= bound + 1e-12);
            }
        }
    }
}
