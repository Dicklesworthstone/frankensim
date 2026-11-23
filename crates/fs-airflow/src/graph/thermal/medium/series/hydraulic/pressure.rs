//! Pressure-driven series flow from the existing material resistance law.
//!
//! At one frozen material state per section, the SAME conserved mass rate m
//! obeys the sum of its ORIGINAL pressure-loss laws. Constant linear/quadratic
//! laws use an analytic scalar inverse. An explicitly selected nonlinear pipe
//! uses bounded Newton/bisection inside the common Reynolds support instead.
//! Re-evaluate every original section for signed pressure, tangent and heat.
//! No temperature equation, pump curve, interpolation or fluid default is added.
//! Opt-in gravity uses the same local densities, not a thermal-expansion proxy:
//! `dp_loss = dp_imposed + sum(rho_i * gravity.dot(end_i - start_i))`.

use super::{FluidTransport, MaterialFlowResistance, ResistanceError, ResistanceEvaluation};
use fs_exec::CancelGate;
use fs_material::fluid_transport::FluidTransportState;
use fs_math::det;
use fs_qty::MassFlowRate;

/// The same solved flow and material snapshot in the existing heat-transfer owner.
pub mod convection;

mod nonlinear;

/// One physical series section and its ORIGINAL material owner. Geometry does
/// not absorb viscosity or density; distinct local states retain their receipts.
#[derive(Clone, Debug, PartialEq)]
pub struct PressureSection<F> {
    pub resistance: MaterialFlowResistance,
    pub medium: F,
}

/// Cold-work bounds and an independently checked pressure closure. Neither
/// tolerance measures material uncertainty or the constant-state approximation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeriesPressureBudget {
    pub maximum_sections: usize,
    pub absolute_pressure_tolerance_pa: f64,
    pub relative_pressure_tolerance: f64,
}

/// Explicit fixed-inventory density approximation. The reference density owns
/// volume/mass conversion and inertia; actual source density supplies gravity.
/// Material viscosity and thermal properties still follow their source state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoussinesqDensity {
    reference_kg_m3: f64,
    maximum_relative_departure: f64,
}

impl BoussinesqDensity {
    /// Require positive reference rho and a caller-selected departure in `[0,1)`.
    pub fn try_new(reference_kg_m3: f64, maximum_relative_departure: f64) -> Result<Self> {
        if !reference_kg_m3.is_finite()
            || reference_kg_m3 <= 0.0
            || !maximum_relative_departure.is_finite()
            || !(0.0..1.0).contains(&maximum_relative_departure)
        {
            return Err(invalid(
                "positive reference density and Boussinesq bound in [0,1) required",
            ));
        }
        Ok(Self {
            reference_kg_m3,
            maximum_relative_departure,
        })
    }
    /// Fixed density shared by all stored masses and control-volume geometries.
    pub const fn reference_kg_m3(self) -> f64 {
        self.reference_kg_m3
    }
    /// Admitted `abs(rho_source-rho_reference)/rho_reference` at every trial.
    pub const fn maximum_relative_departure(self) -> f64 {
        self.maximum_relative_departure
    }
}

/// Connected section geometry in a uniform gravitational acceleration field.
/// Vertices have SI metre coordinates and follow the declared positive-flow
/// direction. A closed loop repeats its first vertex. Absolute position does
/// not affect the result. Gravity points downward; no axis is privileged.
#[derive(Clone, Debug, PartialEq)]
pub struct SeriesGravity {
    gravity_m_s2: [f64; 3],
    vertices_m: Vec<[f64; 3]>,
    specific_work_j_kg: Vec<f64>,
    net_specific_work_j_kg: f64,
}

impl SeriesGravity {
    /// Compile the conservative gravitational potential once for a path.
    pub fn try_new(gravity_m_s2: [f64; 3], vertices_m: Vec<[f64; 3]>) -> Result<Self> {
        if vertices_m.len() < 2
            || !gravity_m_s2.iter().all(|v| v.is_finite())
            || !vertices_m.iter().flatten().all(|v| v.is_finite())
        {
            return Err(invalid(
                "finite gravity and at least two finite path vertices required",
            ));
        }
        let work = |from: [f64; 3], to: [f64; 3]| -> Result<f64> {
            let mut sum = Sum::default();
            for axis in 0..3 {
                sum.add(finite(gravity_m_s2[axis] * finite(to[axis] - from[axis])?)?)?;
            }
            sum.total()
        };
        let specific_work_j_kg = vertices_m
            .windows(2)
            .map(|pair| work(pair[0], pair[1]))
            .collect::<Result<Vec<_>>>()?;
        // Endpoint evaluation closes a constant-density loop exactly. Summing
        // rounded local rho*g*dz values can otherwise invent a circulation.
        let net_specific_work_j_kg = work(vertices_m[0], vertices_m[vertices_m.len() - 1])?;
        Ok(Self {
            gravity_m_s2,
            vertices_m,
            specific_work_j_kg,
            net_specific_work_j_kg,
        })
    }

    /// Original uniform gravitational acceleration, in SI coordinates.
    pub const fn gravity_m_s2(&self) -> [f64; 3] {
        self.gravity_m_s2
    }
    /// Original connected path vertices, including the final endpoint.
    pub fn vertices_m(&self) -> &[[f64; 3]] {
        &self.vertices_m
    }
    /// Number of adjacent vertex pairs, each requiring one material state.
    pub fn section_count(&self) -> usize {
        self.specific_work_j_kg.len()
    }
    /// Original per-section g·(end-start) [J/kg], in path order.
    /// Its negative is the corresponding change in specific potential energy.
    pub fn section_specific_work_j_kg(&self) -> &[f64] {
        &self.specific_work_j_kg
    }

    /// Evaluate source-sampled densities without querying a material again.
    /// The pressure gain can drive natural circulation even though net gravity
    /// work around a closed loop is zero: local volume rates differ with rho.
    /// Neither this work nor the pressure head is silently deposited as heat.
    pub fn evaluate(
        &self,
        states: &[FluidTransportState],
        mass_flow: MassFlowRate,
        gate: &CancelGate,
    ) -> Result<HydrostaticPressure> {
        self.evaluate_densities(
            states.iter().map(FluidTransportState::density_kg_m3),
            mass_flow.value(),
            || poll(gate),
        )
    }

    pub(crate) fn evaluate_densities(
        &self,
        densities: impl ExactSizeIterator<Item = f64>,
        mass_flow: f64,
        mut checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<HydrostaticPressure> {
        checkpoint()?;
        if densities.len() != self.section_count() || !mass_flow.is_finite() {
            return Err(invalid(
                "one source density per gravity section and finite mass flow required",
            ));
        }
        let mut reference = None;
        let mut total = Sum::default();
        let mut section_pressure_gains_pa = Vec::with_capacity(self.section_count());
        for (density, &work) in densities.zip(&self.specific_work_j_kg) {
            checkpoint()?;
            if !density.is_finite() || density <= 0.0 {
                return Err(invalid("positive source density required"));
            }
            let rho0 = *reference.get_or_insert(density);
            total.add(finite((density - rho0) * work)?)?;
            section_pressure_gains_pa.push(finite(density * work)?);
        }
        total.add(finite(
            reference.unwrap_or(0.0) * self.net_specific_work_j_kg,
        )?)?;
        Ok(HydrostaticPressure {
            section_pressure_gains_pa,
            pressure_gain_pa: total.total()?,
            gravitational_power_w: finite(mass_flow * self.net_specific_work_j_kg)?,
        })
    }
}

/// Signed hydrostatic pressure and work at the retained actual material state.
#[derive(Clone, Debug, PartialEq)]
pub struct HydrostaticPressure {
    section_pressure_gains_pa: Vec<f64>,
    pressure_gain_pa: f64,
    gravitational_power_w: f64,
}
impl HydrostaticPressure {
    /// Local rho*g.dot(dx), positive for a pressure gain in the forward direction.
    pub fn section_pressure_gains_pa(&self) -> &[f64] {
        &self.section_pressure_gains_pa
    }
    /// Stable sum of hydrostatic gains, using a density-reference decomposition.
    pub const fn pressure_gain_pa(&self) -> f64 {
        self.pressure_gain_pa
    }
    /// Signed mdot*g.dot(last-first), zero on a closed loop; never hydraulic heat.
    pub const fn gravitational_power_w(&self) -> f64 {
        self.gravitational_power_w
    }
}

#[derive(Debug)]
pub enum SeriesPressureError {
    Invalid(&'static str),
    Section {
        index: usize,
        source: ResistanceError,
    },
    Closure {
        residual_pa: f64,
        tolerance_pa: f64,
    },
    Cancelled,
}
impl core::fmt::Display for SeriesPressureError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "material series pressure: {self:?}")
    }
}
impl std::error::Error for SeriesPressureError {}
type Result<T> = core::result::Result<T, SeriesPressureError>;
fn invalid(s: &'static str) -> SeriesPressureError {
    SeriesPressureError::Invalid(s)
}
fn poll(gate: &CancelGate) -> Result<()> {
    if gate.is_requested() {
        Err(SeriesPressureError::Cancelled)
    } else {
        Ok(())
    }
}
fn finite(v: f64) -> Result<f64> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(invalid("unrepresentable series pressure arithmetic"))
    }
}

/// The original material objects, actual section responses and one conserved
/// signed mass flow. Private fields keep a stale pressure/heat tuple from being
/// mistaken for an evaluation. Stored objects are not re-queried by accessors.
#[derive(Debug)]
pub struct SeriesPressureFlow<F> {
    sections: Vec<PressureSection<F>>,
    evaluations: Vec<ResistanceEvaluation>,
    driving_pressure_pa: f64,
    mass_flow_kg_s: f64,
    pressure_residual_pa: f64,
    dissipated_power_w: f64,
    dpressure_dmass_flow: f64,
    gravity: Option<SeriesGravity>,
    hydrostatic: Option<HydrostaticPressure>,
    boussinesq: Option<BoussinesqDensity>,
}

impl<F: FluidTransport> SeriesPressureFlow<F> {
    /// Solve fixed-state series hydraulics, including reverse and zero drive.
    ///
    /// Samples each original material EXACTLY ONCE. Coefficients are assembled
    /// in mass-flow coordinates, so unequal local densities do not incorrectly
    /// enforce identical local volume flows. Every original Reynolds band is
    /// checked at the resulting mass rate; even zero flow may be unsupported.
    /// Source failure never falls back to another medium or loss mechanism.
    ///
    /// The rationalized inverse scales by single-term flow estimates. It does
    /// not square dimensional pressure/loss coefficients or subtract similar
    /// roots. Reynolds-dependent pipe laws use at most 96 scalar iterations,
    /// with the original exact tangents and Reynolds-derived mass bracket.
    /// No second material query or dense hydraulic matrix is needed.
    /// Storage is O(number of sections), under an explicit cap.
    ///
    /// This is a prescribed differential pressure, NOT a source pressure update
    /// or pump model. Local states/geometry stay frozen. Sum(dp_i*Q_i) is actual
    /// hydraulic dissipation and must be deposited or explicitly accounted for
    /// by a thermal consumer. It is not generally dp_total times a reference Q
    /// when densities differ. No pressure work, compressible acceleration,
    /// cavitation, buoyancy or transient momentum model is inferred.
    pub fn solve(
        sections: Vec<PressureSection<F>>,
        driving_pressure_pa: f64,
        budget: SeriesPressureBudget,
        gate: &CancelGate,
    ) -> Result<Self> {
        Self::solve_inner(sections, driving_pressure_pa, None, None, budget, gate)
    }

    /// Solve the original losses with hydrostatic head from the SAME source
    /// density in each section. Zero imposed pressure admits natural circulation;
    /// imposed pressure and gravity can assist, cancel or reverse each other.
    /// A closed isothermal constant-density loop has exactly zero gravity drive.
    ///
    /// Local states remain frozen; no compressible acceleration, pressure EOS,
    /// density evolution or thermal reservoir is inferred. The returned solution
    /// feeds `forced_convection` with its actual gravity-selected local flow.
    pub fn solve_with_gravity(
        sections: Vec<PressureSection<F>>,
        driving_pressure_pa: f64,
        gravity: SeriesGravity,
        budget: SeriesPressureBudget,
        gate: &CancelGate,
    ) -> Result<Self> {
        Self::solve_inner(
            sections,
            driving_pressure_pa,
            Some(gravity),
            None,
            budget,
            gate,
        )
    }

    /// Solve bounded buoyancy with ONE conserved reference volume and mass.
    /// Original source density remains in hydrostatic head; the original loss
    /// law uses reference rho and source viscosity. Each evaluation retains both
    /// the actual source tuple and its explicit momentum density. No source is
    /// replaced, re-queried or evolved by this fixed-state solve.
    ///
    /// This does not close pressure/expansion work or deposit viscous heat.
    /// A thermal consumer must account for those terms or bound their omission.
    pub fn solve_with_boussinesq_gravity(
        sections: Vec<PressureSection<F>>,
        driving_pressure_pa: f64,
        gravity: SeriesGravity,
        density: BoussinesqDensity,
        budget: SeriesPressureBudget,
        gate: &CancelGate,
    ) -> Result<Self> {
        Self::solve_inner(
            sections,
            driving_pressure_pa,
            Some(gravity),
            Some(density),
            budget,
            gate,
        )
    }

    fn solve_inner(
        sections: Vec<PressureSection<F>>,
        driving_pressure_pa: f64,
        gravity: Option<SeriesGravity>,
        boussinesq: Option<BoussinesqDensity>,
        budget: SeriesPressureBudget,
        gate: &CancelGate,
    ) -> Result<Self> {
        poll(gate)?;
        if sections.is_empty()
            || sections.len() > budget.maximum_sections
            || gravity
                .as_ref()
                .is_some_and(|path| path.section_count() != sections.len())
            || !driving_pressure_pa.is_finite()
            || !budget.absolute_pressure_tolerance_pa.is_finite()
            || budget.absolute_pressure_tolerance_pa < 0.0
            || !budget.relative_pressure_tolerance.is_finite()
            || !(0.0..1.0).contains(&budget.relative_pressure_tolerance)
        {
            return Err(invalid(
                "nonempty bounded sections, finite drive and pressure tolerances required",
            ));
        }
        let mut snapshots = Vec::with_capacity(sections.len());
        let nonlinear = sections
            .iter()
            .any(|section| section.resistance.pipe_friction.is_some());
        let (mut linear, mut quadratic) = (Sum::default(), Sum::default());
        for (index, section) in sections.iter().enumerate() {
            poll(gate)?;
            let state = section.medium.transport_state().map_err(|source| {
                SeriesPressureError::Section {
                    index,
                    source: ResistanceError::Material(source),
                }
            })?;
            let rho = if let Some(reference) = boussinesq {
                let departure = finite(
                    (state.density_kg_m3() - reference.reference_kg_m3) / reference.reference_kg_m3,
                )?;
                if departure.abs() > reference.maximum_relative_departure {
                    return Err(invalid(
                        "source density exceeds the declared Boussinesq bound",
                    ));
                }
                reference.reference_kg_m3
            } else {
                state.density_kg_m3()
            };
            if !nonlinear {
                let a = finite(
                    (section.resistance.viscous_geometry * state.dynamic_viscosity_pa_s()) / rho,
                )?;
                let b = finite(section.resistance.inertial_geometry / rho)?;
                if (section.resistance.viscous_geometry > 0.0 && a == 0.0)
                    || (section.resistance.inertial_geometry > 0.0 && b == 0.0)
                {
                    return Err(invalid("active series pressure mechanism underflows"));
                }
                linear.add(a)?;
                quadratic.add(b)?;
            }
            snapshots.push(state);
        }
        let mut hydrostatic = gravity
            .as_ref()
            .map(|path| path.evaluate(&snapshots, MassFlowRate::new(0.0), gate))
            .transpose()?;
        let effective_pressure = finite(
            driving_pressure_pa
                + hydrostatic
                    .as_ref()
                    .map_or(0.0, HydrostaticPressure::pressure_gain_pa),
        )?;
        let mass_flow_kg_s = if nonlinear {
            nonlinear::invert(
                &sections,
                &snapshots,
                boussinesq,
                effective_pressure,
                budget,
                gate,
            )?
        } else {
            invert(effective_pressure, linear.total()?, quadratic.total()?)?
        };
        if let (Some(head), Some(path)) = (&mut hydrostatic, &gravity) {
            head.gravitational_power_w = finite(mass_flow_kg_s * path.net_specific_work_j_kg)?;
        }
        let mut evaluations = Vec::with_capacity(sections.len());
        let (mut pressure, mut heat, mut tangent) =
            (Sum::default(), Sum::default(), Sum::default());
        for (index, (section, snapshot)) in sections.iter().zip(snapshots).enumerate() {
            poll(gate)?;
            // Evaluate the ORIGINAL law, not another copy of its pressure,
            // Reynolds or dissipation formula. No second material query.
            let rho =
                boussinesq.map_or(snapshot.density_kg_m3(), BoussinesqDensity::reference_kg_m3);
            let evaluation = section
                .resistance
                .evaluate_snapshot(snapshot, MassFlowRate::new(mass_flow_kg_s), rho)
                .map_err(|source| SeriesPressureError::Section { index, source })?;
            pressure.add(evaluation.pressure_drop_pa)?;
            heat.add(evaluation.dissipated_power_w)?;
            tangent.add(evaluation.dpressure_dmass_flow)?;
            evaluations.push(evaluation);
        }
        let actual = pressure.total()?;
        let pressure_residual_pa = finite(actual - effective_pressure)?;
        let tolerance = budget.absolute_pressure_tolerance_pa.max(finite(
            budget.relative_pressure_tolerance * actual.abs().max(effective_pressure.abs()),
        )?);
        if pressure_residual_pa.abs() > tolerance {
            return Err(SeriesPressureError::Closure {
                residual_pa: pressure_residual_pa,
                tolerance_pa: tolerance,
            });
        }
        let result = Self {
            sections,
            evaluations,
            driving_pressure_pa,
            mass_flow_kg_s,
            pressure_residual_pa,
            dissipated_power_w: heat.total()?,
            dpressure_dmass_flow: tangent.total()?,
            gravity,
            hydrostatic,
            boussinesq,
        };
        poll(gate)?;
        Ok(result)
    }
}
impl<F> SeriesPressureFlow<F> {
    pub fn sections(&self) -> &[PressureSection<F>] {
        &self.sections
    }
    pub fn evaluations(&self) -> &[ResistanceEvaluation] {
        &self.evaluations
    }
    pub const fn driving_pressure_pa(&self) -> f64 {
        self.driving_pressure_pa
    }
    pub const fn mass_flow_kg_s(&self) -> f64 {
        self.mass_flow_kg_s
    }
    pub const fn pressure_residual_pa(&self) -> f64 {
        self.pressure_residual_pa
    }
    pub const fn dissipated_power_w(&self) -> f64 {
        self.dissipated_power_w
    }
    /// Original gravity and connected section geometry, when explicitly supplied.
    pub const fn gravity(&self) -> Option<&SeriesGravity> {
        self.gravity.as_ref()
    }
    /// Source-density hydrostatic gain and signed conservative gravity work.
    pub const fn hydrostatic(&self) -> Option<&HydrostaticPressure> {
        self.hydrostatic.as_ref()
    }
    /// Explicit reference density, absent for ordinary source-density hydraulics.
    pub const fn boussinesq_density(&self) -> Option<BoussinesqDensity> {
        self.boussinesq
    }
    /// Partial derivative at the FROZEN materials, not a thermal-feedback tangent.
    pub const fn dpressure_dmass_flow(&self) -> f64 {
        self.dpressure_dmass_flow
    }
}

fn invert(pressure: f64, a: f64, b: f64) -> Result<f64> {
    if pressure == 0.0 {
        return Ok(0.0);
    }
    if a < 0.0 || b < 0.0 || (a == 0.0 && b == 0.0) {
        return Err(invalid("positive series resistance required"));
    }
    let p = pressure.abs();
    // Same scaled algebra as the native passive graph's mixed branch inverse.
    let magnitude = if a == 0.0 {
        det::sqrt(p) / det::sqrt(b)
    } else if b == 0.0 {
        p / a
    } else {
        let linear = p / a;
        let quadratic = det::sqrt(p) / det::sqrt(b);
        if linear <= quadratic {
            let ratio = linear / quadratic;
            linear / (0.5 + 0.5 * det::sqrt(1.0 + 4.0 * ratio * ratio))
        } else {
            let ratio = quadratic / linear;
            quadratic / (0.5 * ratio + det::sqrt(1.0 + 0.25 * ratio * ratio))
        }
    };
    if !magnitude.is_finite() || magnitude <= 0.0 {
        return Err(invalid("series mass flow is unrepresentable"));
    }
    Ok(magnitude.copysign(pressure))
}

#[derive(Default)]
struct Sum {
    value: f64,
    correction: f64,
}
impl Sum {
    fn add(&mut self, x: f64) -> Result<()> {
        let next = finite(self.value + x)?;
        let lost = if self.value.abs() >= x.abs() {
            (self.value - next) + x
        } else {
            (x - next) + self.value
        };
        self.correction = finite(self.correction + lost)?;
        self.value = next;
        Ok(())
    }
    fn total(self) -> Result<f64> {
        finite(self.value + self.correction)
    }
}

#[cfg(test)]
mod tests;

/// Original fixed-speed pump curves on the same material pressure solver.
pub mod pump;
