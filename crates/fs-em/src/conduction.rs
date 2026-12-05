//! Spatial steady Ohmic conduction from complete material source snapshots.
//!
//! The conductivity Hodge solves -div(sigma grad(V))=0 on the original planar
//! mesh. E=-grad(V), J=sigma E and the actual volume integral E.J determine
//! current and irreversible heating. The dielectric field shares only scalar
//! algebra and electrode geometry; its charge/storage law is not reused here.
//!
//! This is a stationary symmetric Ohmic model with fixed geometry and material
//! state. Source-backed matching contacts use the same field operator through
//! [`PlanarConduction::new_with_contacts`]. Induction, displacement current,
//! Hall response and nonlinear field-dependent conduction require their own
//! models. A changed temperature
//! or material must be resolved and prepared again, not substituted into an
//! already accepted field. No electrical storage or thermal evolution is added.
//! The separate [`crate::electrostatic::relaxation`] owner composes these same
//! cell currents/losses with retained dielectric charge and displacement current.
//! The [`motion`] owner uses the same source conductivity and charge operator
//! for prescribed in-plane velocity in an imposed normal magnetic field.

mod contact;
pub(crate) use contact::admit_contact_source;
pub use contact::{ConductionContact, ConductionContactResponse};
pub(crate) mod contact_quadrature;
pub use contact_quadrature::ConductionContactQuadraturePoint;
/// Meridional current and Joule heat with the exact radial volume measure.
pub mod axisymmetric;
/// Reusable multi-electrode resistance with voltage, current and floating controls.
pub mod matrix;
pub use matrix::{
    PlanarConductanceControls, PlanarConductanceMatrix, PlanarMixedConductance,
    PlanarMixedConductanceControls,
};
pub mod motion;
/// Executable `fs-ports::Component` adapter for 2-D FEEC motional eddy-current brakes.
#[cfg(feature = "component")]
pub mod eddy_brake_component;
/// Memoryless source response at the actual spatial electric/current fields.
pub mod response;
/// Direct simultaneous ideal-terminal controls on the original sparse operator.
pub mod terminals;

use fs_feec::{
    assembly::{incidence_to_csr, stiffness},
    weighted::{WeightedAssemblyLimits, WeightedError},
    weighted2::{CellWeight2, weighted_mass_matrix_2d},
};
use fs_material::conductor::planar::{
    PlanarConductivity, PlanarConductorMaterial, PlanarOhmicResponse,
};
use fs_material::conductor::{ELECTRICAL_CONDUCTIVITY_DIMS, ResolvedConductorState};
use fs_phs::circuit::Branch;
use fs_rep_mesh::{Metric2, TriComplex2};
use fs_solver::{CheckedCgConfig, SolveReport};
use fs_sparse::Csr;
use std::collections::{BTreeMap, BTreeSet};

use crate::planar::gradients;
use crate::scalar_potential::{self, PotentialError};

/// Independent algebraic, current-conservation and power acceptance limits.
#[derive(Clone, Copy, Debug)]
pub struct ConductionControls {
    pub linear: CheckedCgConfig,
    /// Absolute net/controlled terminal current and free-node current residual [A].
    pub current_tolerance_a: f64,
    /// Absolute terminal-work balance tolerance [W]. With prescribed motion,
    /// this includes signed mechanical power as well as irreversible heat.
    pub power_tolerance_w: f64,
}

/// Uniform inward current density on one original exterior edge. The edge's
/// extruded area and P1 trace basis supply its nodal current loads; this is not
/// a point electrode or an equipotential terminal. Vertex order is immaterial.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConductionCurrentTrace {
    pub vertices: [usize; 2],
    /// Positive INTO the conductor [A/m2], negative for extraction.
    pub inward_current_density_a_m2: f64,
}

/// Ideal held-power supply for a stationary conducting terminal pair.
///
/// Power is delivered INTO the conductor. The positive electrode has positive
/// voltage/current; swap electrodes to reverse polarity. Voltage and current
/// compliance are hard limits: an unattainable set point is refused, never
/// clipped while still reporting the requested power. Supply losses, storage,
/// control dynamics are not modeled. Linear snapshots use `solve_power`; the
/// source-response owners close nonlinear material laws at the actual drive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConductionPowerSource {
    pub power_w: f64,
    pub maximum_voltage_v: f64,
    pub maximum_current_a: f64,
}

impl ConductionPowerSource {
    pub(crate) fn validate(self) -> Result<(), &'static str> {
        if !self.power_w.is_finite()
            || self.power_w < 0.0
            || !positive(self.maximum_voltage_v)
            || !positive(self.maximum_current_a)
        {
            return Err("nonnegative finite power and positive finite compliance required");
        }
        Ok(())
    }

    pub(crate) fn operating_point(self, resistance_ohm: f64) -> Result<(f64, f64), &'static str> {
        self.validate()?;
        if !positive(resistance_ohm) {
            return Err("positive finite terminal resistance required");
        }
        // Separate square roots avoid overflowing P*R or P/R when both
        // required terminal amplitudes are themselves representable.
        let root_power = self.power_w.sqrt();
        let root_resistance = resistance_ohm.sqrt();
        let voltage_v = root_power * root_resistance;
        let current_a = root_power / root_resistance;
        if !voltage_v.is_finite()
            || !current_a.is_finite()
            || (self.power_w > 0.0 && (voltage_v == 0.0 || current_a == 0.0))
        {
            return Err("power-source operating point is not representable");
        }
        if voltage_v > self.maximum_voltage_v || current_a > self.maximum_current_a {
            return Err("requested conductor power exceeds voltage or current compliance");
        }
        Ok((voltage_v, current_a))
    }
}

/// Material-model, geometry, numerical or physical-balance refusal.
#[derive(Debug)]
pub enum ConductionError {
    Assembly(WeightedError),
    Invalid(&'static str),
    Cancelled,
    Nonconvergence(SolveReport),
    Balance {
        current_residual_a: f64,
        maximum_free_current_residual_a: f64,
        power_residual_w: f64,
    },
}
impl core::fmt::Display for ConductionError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "planar Ohmic conduction: {self:?}")
    }
}
impl std::error::Error for ConductionError {}
impl From<PotentialError> for ConductionError {
    fn from(error: PotentialError) -> Self {
        match error {
            PotentialError::Invalid(reason) => Self::Invalid(reason),
            PotentialError::Cancelled => Self::Cancelled,
            PotentialError::Nonconvergence(report) => Self::Nonconvergence(report),
        }
    }
}

fn poll(cancelled: &mut impl FnMut() -> bool) -> Result<(), ConductionError> {
    if cancelled() {
        Err(ConductionError::Cancelled)
    } else {
        Ok(())
    }
}
fn finite(value: f64) -> Result<f64, ConductionError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(ConductionError::Invalid(
            "conductor field arithmetic is not representable",
        ))
    }
}
fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

/// Immutable original mesh, source-bound conductors and conductivity
/// Hodge. One complete material snapshot is retained per original triangle.
/// The default scalar type preserves existing callers; oriented/mixed source
/// states use this SAME field operator, boundary solve, current and heat owner.
#[derive(Clone)]
pub struct PlanarConduction<C = ResolvedConductorState> {
    mesh: TriComplex2,
    conductors: Vec<C>,
    conductivity: Vec<PlanarConductivity>,
    conductivity_s_m: Vec<f64>,
    stiffness: Csr,
    contacts: Vec<ConductionContact>,
    contact_liquid_mass_fraction_axes: Vec<[Option<String>; 2]>,
    contact_conductance_s: Vec<contact::ContactConductance>,
    contact_edges: BTreeSet<[usize; 2]>,
}

// One original Ohmic cell law for steady balance and retained charge dynamics.
pub(crate) struct ConductionCellResponse {
    pub electric_field_v_m: Vec<[f64; 2]>,
    pub current_density_a_m2: Vec<[f64; 2]>,
    pub cell_power_w: Vec<f64>,
    pub power_w: f64,
}

struct ConductionBoundaryResponse {
    nodal_boundary_current_a: Vec<Option<f64>>,
    boundary_current_a: f64,
    maximum_free_current_residual_a: f64,
    terminal_power_w: f64,
    power_balance_residual_w: f64,
}
impl<C: PlanarOhmicResponse> PlanarConduction<C> {
    /// Assemble the same native weighted FEEC operator used by other scalar
    /// fields, with the conductivity's actual SI dimensions. The canonical
    /// conductor owner selects resistivity or conductivity explicitly; material
    /// names and an assumed unit wire play no role in the spatial law.
    pub fn new(
        mesh: TriComplex2,
        conductors: Vec<C>,
        limits: WeightedAssemblyLimits,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Self, ConductionError> {
        Self::assemble(mesh, conductors, limits, cancelled, |source| {
            source.has_admitted_ohmic_state()
        })
    }

    // The response child owns its additional source coordinates. Assembly,
    // constitutive recovery, boundary loads and numerical gates stay here.
    fn assemble(
        mesh: TriComplex2,
        conductors: Vec<C>,
        limits: WeightedAssemblyLimits,
        cancelled: &mut impl FnMut() -> bool,
        admit: impl Fn(&C) -> bool,
    ) -> Result<Self, ConductionError> {
        poll(cancelled)?;
        if !matches!(mesh.metric(), Metric2::Planar { .. }) {
            return Err(ConductionError::Invalid(
                "this conductor owner requires a planar metric",
            ));
        }
        Self::assemble_metric(mesh, conductors, limits, cancelled, admit)
    }

    // The axisymmetric facade shares the native scalar operator and recovery,
    // while keeping planar motion and contact APIs out of its public surface.
    fn assemble_metric(
        mesh: TriComplex2,
        conductors: Vec<C>,
        limits: WeightedAssemblyLimits,
        cancelled: &mut impl FnMut() -> bool,
        admit: impl Fn(&C) -> bool,
    ) -> Result<Self, ConductionError> {
        poll(cancelled)?;
        if conductors.len() != mesh.faces().len()
            || mesh.vertices().len() > limits.max_dofs
            || mesh.edges().len() > limits.max_dofs
            || mesh.faces().len() > limits.max_cells
            || mesh
                .faces()
                .len()
                .checked_mul(9)
                .is_none_or(|n| n > limits.max_triplets)
        {
            return Err(ConductionError::Invalid(
                "one conductor per triangle and bounded assembly extents required",
            ));
        }
        let mut conductivity_s_m = Vec::with_capacity(conductors.len());
        let mut conductivity = Vec::with_capacity(conductors.len());
        let mut weights = Vec::with_capacity(conductors.len());
        let mut geometry_frame = None;
        for conductor in &conductors {
            poll(cancelled)?;
            if !admit(conductor) {
                return Err(ConductionError::Invalid(
                    "spatial DC conduction requires static Ohmic coefficients at fixed external or explicitly owned phase conditions",
                ));
            }
            if let Some(frame) = conductor.ohmic_frame() {
                if geometry_frame.is_some_and(|id| id != frame.geometry_frame()) {
                    return Err(ConductionError::Invalid(
                        "all oriented conductors must use one mesh-coordinate frame",
                    ));
                }
                geometry_frame = Some(frame.geometry_frame());
            }
            let sigma = conductor.ohmic_conductivity();
            let weight = match sigma {
                PlanarConductivity::Scalar(value) => {
                    if !positive(value) {
                        return Err(ConductionError::Invalid(
                            "source conductivity must be positive and representable",
                        ));
                    }
                    conductivity_s_m.push(value);
                    CellWeight2::Scalar(value)
                }
                // Existing outward-interval SPD admission belongs to the
                // original weighted FEEC owner, not a second electrical gate.
                PlanarConductivity::Tensor(matrix) => CellWeight2::Tensor(matrix),
            };
            conductivity.push(sigma);
            weights.push(weight);
        }
        let mass = weighted_mass_matrix_2d(
            &mesh,
            1,
            &weights,
            ELECTRICAL_CONDUCTIVITY_DIMS,
            limits,
            cancelled,
        )
        .map_err(|error| match error {
            WeightedError::Cancelled => ConductionError::Cancelled,
            error => ConductionError::Assembly(error),
        })?;
        poll(cancelled)?;
        let stiffness = stiffness(&incidence_to_csr(&mesh.d0()), mass.matrix());
        for row in 0..stiffness.nrows() {
            poll(cancelled)?;
            if stiffness.row(row).1.iter().any(|v| !v.is_finite()) {
                return Err(ConductionError::Invalid(
                    "unrepresentable conductor stiffness",
                ));
            }
        }
        Ok(Self {
            mesh,
            conductors,
            conductivity,
            conductivity_s_m,
            stiffness,
            contacts: Vec::new(),
            contact_liquid_mass_fraction_axes: Vec::new(),
            contact_conductance_s: Vec::new(),
            contact_edges: BTreeSet::new(),
        })
    }

    pub fn mesh(&self) -> &TriComplex2 {
        &self.mesh
    }
    /// Complete original card, query, requirements and electrical source basis.
    pub fn conductors(&self) -> &[C] {
        &self.conductors
    }
    /// Actual scalar/tensor conductivity in the original mesh coordinates.
    pub fn conductivity_coefficients(&self) -> &[PlanarConductivity] {
        &self.conductivity
    }

    pub(crate) fn stiffness_operator(&self) -> &Csr {
        &self.stiffness
    }

    /// Solve at prescribed exterior voltage traces. Remaining exterior edges
    /// are electrically insulated; each connected component needs a complete
    /// anchored trace. No volume-current source or point electrode is inferred.
    pub fn solve(
        &self,
        boundary_voltage_v: &[(usize, f64)],
        controls: ConductionControls,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<ConductionField<'_, C>, ConductionError> {
        self.solve_with_current_traces(boundary_voltage_v, &[], controls, cancelled)
    }

    /// Solve mixed voltage and prescribed inward-current-density boundaries.
    /// Each current record covers an actual complete exterior edge; its weak
    /// load is J_in * edge_area / 2 at each endpoint. Remaining edges insulate.
    /// Each connected component still needs a voltage trace to fix its gauge
    /// and carry the return current. A current edge cannot also have both
    /// endpoint voltages prescribed. Adjacent voltage/current edges may meet
    /// at a vertex; the voltage-source reaction excludes the applied load there.
    ///
    /// Current density is prescribed, not voltage or equipotentiality on that
    /// trace. This supports distributed current injection without reducing a
    /// heterogeneous specimen to one resistance. The original FEEC solver and
    /// cell E.J recovery own the actual spatial response and power acceptance.
    pub fn solve_with_current_traces(
        &self,
        boundary_voltage_v: &[(usize, f64)],
        current_traces: &[ConductionCurrentTrace],
        controls: ConductionControls,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<ConductionField<'_, C>, ConductionError> {
        poll(cancelled)?;
        self.validate_controls(boundary_voltage_v.len(), controls)?;
        let prescribed = self.prescribed_boundary(boundary_voltage_v, cancelled)?;
        if self.mesh.metric().is_axisymmetric() {
            axisymmetric::admit_prescribed_traces(&self.mesh, &prescribed, cancelled)?;
        }
        let applied = self.current_loads(current_traces, &prescribed, cancelled)?;
        let rhs: Vec<_> = applied.iter().map(|load| load.unwrap_or(0.0)).collect();
        let solved = scalar_potential::solve_relative(
            &self.stiffness,
            &rhs,
            &prescribed,
            controls.linear,
            cancelled,
        )?;
        self.recover_field(
            solved.relative,
            solved.references,
            &prescribed,
            applied,
            controls.current_tolerance_a,
            controls.power_tolerance_w,
            solved.report,
            cancelled,
        )
    }

    /// Solve an ideal equipotential electrode at the authored total current.
    /// Positive current enters `positive_terminal`; `negative_terminal` is the
    /// zero-potential reference. The original field determines the distribution
    /// of electrode reaction, rather than an assumed uniform current density.
    ///
    /// Each frozen linear operator requires one unit-voltage FEEC solve, then
    /// actual-drive field recovery. Both terminal currents and authored I*V are
    /// checked again at the actual amplitude. The recovered field has no Krylov
    /// report: the unit solve's report is not an actual-amplitude solve report.
    /// Nonlinear callers must repeat this solve inside their source closure;
    /// scaling an already accepted nonlinear response is not valid.
    pub fn solve_current(
        &self,
        positive_terminal: &[usize],
        negative_terminal: &[usize],
        current_a: f64,
        controls: ConductionControls,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<ConductionField<'_, C>, ConductionError> {
        self.solve_current_with_reference_voltage(
            positive_terminal,
            negative_terminal,
            current_a,
            1.0,
            controls,
            cancelled,
        )
    }

    /// The same total-current solve with an explicit positive, physically
    /// admitted reference voltage for the linear basis solve. This permits
    /// weak-field transport whose domain does not include a one-volt drive.
    /// Both reference and actual fields must satisfy the material domain.
    pub fn solve_current_with_reference_voltage(
        &self,
        positive_terminal: &[usize],
        negative_terminal: &[usize],
        current_a: f64,
        reference_voltage_v: f64,
        controls: ConductionControls,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<ConductionField<'_, C>, ConductionError> {
        poll(cancelled)?;
        if !current_a.is_finite() {
            return Err(ConductionError::Invalid("finite total current required"));
        }
        // Zero current still requires a defined conducting terminal pair. A
        // zero-voltage solve alone would accept disconnected, floating pieces.
        self.resistance_at_reference_voltage(
            positive_terminal,
            negative_terminal,
            reference_voltage_v,
            controls,
            cancelled,
        )?
        .field_at_current(
            current_a,
            controls.current_tolerance_a,
            controls.power_tolerance_w,
            cancelled,
        )
    }

    /// Solve a regulated-power drive on the actual conducting geometry. One
    /// linear reference solve determines the resistance; actual amplitude,
    /// terminal reactions, material validity and local Joule heat are recovered
    /// and checked independently. Rebuild the response when material state changes.
    pub fn solve_power(
        &self,
        positive_terminal: &[usize],
        negative_terminal: &[usize],
        source: ConductionPowerSource,
        controls: ConductionControls,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<ConductionField<'_, C>, ConductionError> {
        self.solve_power_with_reference_voltage(
            positive_terminal,
            negative_terminal,
            source,
            1.0,
            controls,
            cancelled,
        )
    }

    /// Regulated power with an explicitly admitted reference voltage, for
    /// material domains that do not include the default one-volt basis field.
    pub fn solve_power_with_reference_voltage(
        &self,
        positive_terminal: &[usize],
        negative_terminal: &[usize],
        source: ConductionPowerSource,
        reference_voltage_v: f64,
        controls: ConductionControls,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<ConductionField<'_, C>, ConductionError> {
        poll(cancelled)?;
        self.resistance_at_reference_voltage(
            positive_terminal,
            negative_terminal,
            reference_voltage_v,
            controls,
            cancelled,
        )?
        .field_at_power(
            source,
            controls.current_tolerance_a,
            controls.power_tolerance_w,
            cancelled,
        )
    }

    fn validate_controls(
        &self,
        boundary_count: usize,
        controls: ConductionControls,
    ) -> Result<(), ConductionError> {
        if boundary_count > self.mesh.vertices().len()
            || !positive(controls.linear.tolerance)
            || controls.linear.tolerance >= 1.0
            || !positive(controls.current_tolerance_a)
            || !positive(controls.power_tolerance_w)
        {
            return Err(ConductionError::Invalid(
                "bounded boundary traces and positive solve/current/power tolerances required",
            ));
        }
        Ok(())
    }

    fn current_loads(
        &self,
        currents: &[ConductionCurrentTrace],
        prescribed: &[Option<f64>],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Vec<Option<f64>>, ConductionError> {
        let mut loads = vec![None; self.mesh.vertices().len()];
        if currents.is_empty() {
            return Ok(loads);
        }
        let trace = self
            .mesh
            .boundary_trace()
            .map_err(|_| ConductionError::Invalid("invalid current boundary trace"))?;
        if currents.len() > trace.edges.len() {
            return Err(ConductionError::Invalid(
                "current traces exceed exterior edge count",
            ));
        }
        let mut exterior = BTreeMap::new();
        for edge in &trace.edges {
            poll(cancelled)?;
            let mut vertices = edge.oriented_vertices.map(|v| v as usize);
            vertices.sort_unstable();
            exterior.insert(vertices, edge.global_edge);
        }
        let mut ordered = BTreeMap::new();
        for current in currents {
            poll(cancelled)?;
            let mut vertices = current.vertices;
            vertices.sort_unstable();
            if !current.inward_current_density_a_m2.is_finite()
                || !exterior.contains_key(&vertices)
                || self.is_contact_edge(vertices)
                || ordered
                    .insert(vertices, current.inward_current_density_a_m2)
                    .is_some()
                || (prescribed[vertices[0]].is_some() && prescribed[vertices[1]].is_some())
            {
                return Err(ConductionError::Invalid(
                    "current traces need distinct exterior edges without a contact or prescribed voltage trace",
                ));
            }
        }
        // Canonical edge order makes input permutation and orientation immaterial.
        for (vertices, density) in ordered {
            poll(cancelled)?;
            let area =
                self.mesh
                    .edge_measure(exterior[&vertices])
                    .ok_or(ConductionError::Invalid(
                        "current trace lacks physical area",
                    ))?;
            let total = finite(area * density)?;
            let nodal = match self.mesh.metric() {
                Metric2::Planar { .. } => [finite(total * 0.5)?; 2],
                Metric2::Axisymmetric { .. } => {
                    if !positive(area) {
                        return Err(ConductionError::Invalid(
                            "the symmetry axis cannot carry a physical current trace",
                        ));
                    }
                    axisymmetric::surface_current_loads(
                        vertices.map(|v| self.mesh.vertices()[v][0]),
                        total,
                    )
                }
            };
            for (vertex, current) in vertices.into_iter().zip(nodal) {
                let current = finite(current)?;
                if density != 0.0 && current == 0.0 {
                    return Err(ConductionError::Invalid(
                        "applied edge current is unrepresentable",
                    ));
                }
                let previous = loads[vertex].unwrap_or(0.0);
                let sum = finite(previous + current)?;
                if current != 0.0 && sum == previous {
                    return Err(ConductionError::Invalid(
                        "applied edge current disappeared in nodal sum",
                    ));
                }
                loads[vertex] = Some(sum);
            }
        }
        Ok(loads)
    }

    pub(crate) fn cell_response(
        &self,
        voltage: &[f64],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<ConductionCellResponse, ConductionError> {
        self.cell_response_with_motion(voltage, None, cancelled)
    }

    fn cell_response_with_motion(
        &self,
        voltage: &[f64],
        motional_field: Option<&[[f64; 2]]>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<ConductionCellResponse, ConductionError> {
        if voltage.len() != self.mesh.vertices().len() || voltage.iter().any(|v| !v.is_finite()) {
            return Err(ConductionError::Invalid(
                "complete finite native potentials required",
            ));
        }
        let mut electric_field_v_m = Vec::with_capacity(self.conductors.len());
        let mut current_density_a_m2 = Vec::with_capacity(self.conductors.len());
        let mut cell_power_w = Vec::with_capacity(self.conductors.len());
        let mut power_w = 0.0;
        for (cell, face) in self.mesh.faces().iter().enumerate() {
            poll(cancelled)?;
            let gradients = gradients(face.map(|v| self.mesh.vertices()[v as usize]))
                .map_err(|_| ConductionError::Invalid("invalid conductor cell gradient"))?;
            let mut e = [0.0; 2];
            for local in 1..3 {
                let delta = finite(voltage[face[local] as usize] - voltage[face[0] as usize])?;
                for axis in 0..2 {
                    e[axis] = finite((-delta).mul_add(gradients[local][axis], e[axis]))?;
                }
            }
            let conductor_e = if let Some(motion) = motional_field {
                [
                    finite(e[0] + motion[cell][0])?,
                    finite(e[1] + motion[cell][1])?,
                ]
            } else {
                e
            };
            if !self.conductors[cell].admits_ohmic_field(conductor_e) {
                return Err(ConductionError::Invalid(
                    "actual electric field exceeds the retained material response domain",
                ));
            }
            let current = self.conductivity[cell].current_density_a_m2(conductor_e);
            let j = [finite(current[0])?, finite(current[1])?];
            let volume = self
                .mesh
                .face_measure(cell)
                .ok_or(ConductionError::Invalid("missing conductor cell volume"))?;
            // This is irreversible POWER, with no dielectric-energy factor 1/2.
            let power = finite(volume * conductor_e[0].mul_add(j[0], conductor_e[1] * j[1]))?;
            if power < 0.0 || (conductor_e != [0.0; 2] && power == 0.0) {
                return Err(ConductionError::Invalid(
                    "conductor Joule power is not representably positive",
                ));
            }
            power_w = finite(power_w + power)?;
            electric_field_v_m.push(e);
            current_density_a_m2.push(j);
            cell_power_w.push(power);
        }
        Ok(ConductionCellResponse {
            electric_field_v_m,
            current_density_a_m2,
            cell_power_w,
            power_w,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn recover_field(
        &self,
        relative_voltage: Vec<f64>,
        reference_voltage: Vec<f64>,
        prescribed: &[Option<f64>],
        applied: Vec<Option<f64>>,
        current_tolerance_a: f64,
        power_tolerance_w: f64,
        report: Option<SolveReport>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<ConductionField<'_, C>, ConductionError> {
        let ConductionCellResponse {
            electric_field_v_m,
            current_density_a_m2,
            cell_power_w,
            mut power_w,
        } = self.cell_response(&relative_voltage, cancelled)?;
        let contact_response = self.contact_response(&relative_voltage, cancelled)?;
        for contact in &contact_response {
            power_w = finite(power_w + contact.power_w)?;
        }
        let boundary = self.boundary_response(
            &relative_voltage,
            prescribed,
            &applied,
            None,
            power_w,
            current_tolerance_a,
            power_tolerance_w,
            cancelled,
        )?;
        // Reconstruct absolute potentials only for observation. Current-driven
        // drops may be smaller than one ulp of the component's common voltage;
        // all fields, contact jumps and power above retain the solved differences.
        let mut voltage = Vec::with_capacity(relative_voltage.len());
        for v in 0..relative_voltage.len() {
            poll(cancelled)?;
            voltage.push(match prescribed[v] {
                Some(value) => value,
                None => finite(reference_voltage[v] + relative_voltage[v])?,
            });
        }
        poll(cancelled)?;
        Ok(ConductionField {
            problem: self,
            voltage_v: voltage,
            relative_voltage_v: relative_voltage,
            reference_voltage_v: reference_voltage,
            electric_field_v_m,
            current_density_a_m2,
            cell_power_w,
            contact_response,
            power_w,
            nodal_boundary_current_a: boundary.nodal_boundary_current_a,
            nodal_applied_current_a: applied,
            boundary_current_a: boundary.boundary_current_a,
            maximum_free_current_residual_a: boundary.maximum_free_current_residual_a,
            power_balance_residual_w: boundary.power_balance_residual_w,
            report,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn boundary_response(
        &self,
        relative_voltage: &[f64],
        prescribed: &[Option<f64>],
        applied: &[Option<f64>],
        motional_load: Option<&[f64]>,
        electrical_power_w: f64,
        current_tolerance_a: f64,
        power_tolerance_w: f64,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<ConductionBoundaryResponse, ConductionError> {
        let n = self.mesh.vertices().len();
        let mut nodal_boundary_current_a = vec![None; n];
        let mut boundary_current_a = 0.0;
        let mut maximum_free_current_residual_a: f64 = 0.0;
        let mut terminal_power_w = 0.0;
        // Each disconnected electrical component retains its own prescribed
        // gauge. Only the solved differences enter current and terminal work;
        // rounding the absolute reporting view must not change either quantity.
        for v in 0..n {
            poll(cancelled)?;
            let (cols, vals) = self.stiffness.row(v);
            let mut reaction = 0.0;
            for (&w, &value) in cols.iter().zip(vals) {
                let difference = finite(relative_voltage[w] - relative_voltage[v])?;
                reaction = finite(value.mul_add(difference, reaction))?;
            }
            if let Some(load) = motional_load {
                reaction = finite(reaction - load[v])?;
            }
            let injection = applied[v].unwrap_or(0.0);
            if prescribed[v].is_none() {
                maximum_free_current_residual_a =
                    maximum_free_current_residual_a.max(finite(reaction - injection)?.abs());
            }
            // On a voltage vertex the source supplies reaction - injection;
            // adding the authored injection gives the actual combined current.
            // On a current-only vertex use the AUTHORED load, independently of
            // the recovered field reaction, for conservation and source work.
            let terminal = if prescribed[v].is_some() {
                Some(reaction)
            } else {
                applied[v]
            };
            if let Some(current) = terminal {
                nodal_boundary_current_a[v] = Some(current);
                boundary_current_a = finite(boundary_current_a + current)?;
                terminal_power_w = finite(relative_voltage[v].mul_add(current, terminal_power_w))?;
            }
        }
        let power_balance_residual_w = finite(electrical_power_w - terminal_power_w)?;
        if boundary_current_a.abs() > current_tolerance_a
            || maximum_free_current_residual_a > current_tolerance_a
            || power_balance_residual_w.abs() > power_tolerance_w
        {
            return Err(ConductionError::Balance {
                current_residual_a: boundary_current_a,
                maximum_free_current_residual_a,
                power_residual_w: power_balance_residual_w,
            });
        }
        poll(cancelled)?;
        Ok(ConductionBoundaryResponse {
            nodal_boundary_current_a,
            boundary_current_a,
            maximum_free_current_residual_a,
            terminal_power_w,
            power_balance_residual_w,
        })
    }

    /// Extract the original geometry's two-terminal resistance. One volt drives
    /// disjoint complete electrode traces; other exterior edges are insulated.
    /// Integrated bulk E.J plus contact heat must agree with independently
    /// summed terminal current.
    pub fn resistance(
        &self,
        positive_terminal: &[usize],
        negative_terminal: &[usize],
        controls: ConductionControls,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<PlanarResistance<'_, C>, ConductionError> {
        self.resistance_at_reference_voltage(
            positive_terminal,
            negative_terminal,
            1.0,
            controls,
            cancelled,
        )
    }

    /// Extract the same resistance using a caller-selected positive reference
    /// voltage inside the material's field domain. The accepted reference
    /// field is retained at that actual amplitude; it is never relabeled as a
    /// physical unit-voltage field. Later circuit recovery scales by V/Vref and
    /// independently checks the actual material domain, current and power.
    pub fn resistance_at_reference_voltage(
        &self,
        positive_terminal: &[usize],
        negative_terminal: &[usize],
        reference_voltage_v: f64,
        controls: ConductionControls,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<PlanarResistance<'_, C>, ConductionError> {
        poll(cancelled)?;
        if !positive(reference_voltage_v) {
            return Err(ConductionError::Invalid(
                "positive finite reference voltage required",
            ));
        }
        let excitation_v = reference_voltage_v;
        let boundary = scalar_potential::terminal_boundary(
            &self.mesh,
            &[positive_terminal, negative_terminal],
            &[excitation_v, 0.0],
            cancelled,
        )?;
        let field = self.solve(&boundary, controls, cancelled)?;
        let mut terminal_current_a = 0.0;
        for &v in positive_terminal {
            poll(cancelled)?;
            terminal_current_a = finite(
                terminal_current_a
                    + field.nodal_boundary_current_a[v].ok_or(ConductionError::Invalid(
                        "lost original conductor terminal reaction",
                    ))?,
            )?;
        }
        // G=P/V^2=I/V at the admitted reference amplitude. Both derive from the
        // spatial field, not a fitted bulk length/area or a material preset.
        let conductance_s = finite((field.power_w / excitation_v) / excitation_v)?;
        let current_conductance_s = finite(terminal_current_a / excitation_v)?;
        let allowance_s = controls.current_tolerance_a / excitation_v
            + (controls.power_tolerance_w / excitation_v) / excitation_v;
        let resistance_ohm = conductance_s.recip();
        if !positive(conductance_s)
            || !positive(resistance_ohm)
            || terminal_current_a <= 0.0
            || (current_conductance_s - conductance_s).abs() > allowance_s
        {
            return Err(ConductionError::Invalid(
                "nonpositive or unbalanced two-terminal conductance",
            ));
        }
        poll(cancelled)?;
        Ok(PlanarResistance {
            field,
            resistance_ohm,
            reference_voltage_v,
            reference_current_a: terminal_current_a,
            terminals: [positive_terminal.to_vec(), negative_terminal.to_vec()],
        })
    }
}

impl PlanarConduction<ResolvedConductorState> {
    /// Original scalar conductivity view; anisotropic fields expose the full
    /// matrix through `conductivity_coefficients`, never a scalar surrogate.
    pub fn conductivity_s_m(&self) -> &[f64] {
        &self.conductivity_s_m
    }
}

/// Accepted voltage/current/heat tied to its original source and geometry.
pub struct ConductionField<'a, C = ResolvedConductorState> {
    problem: &'a PlanarConduction<C>,
    voltage_v: Vec<f64>,
    relative_voltage_v: Vec<f64>,
    reference_voltage_v: Vec<f64>,
    electric_field_v_m: Vec<[f64; 2]>,
    current_density_a_m2: Vec<[f64; 2]>,
    cell_power_w: Vec<f64>,
    contact_response: Vec<ConductionContactResponse>,
    power_w: f64,
    nodal_boundary_current_a: Vec<Option<f64>>,
    nodal_applied_current_a: Vec<Option<f64>>,
    boundary_current_a: f64,
    maximum_free_current_residual_a: f64,
    power_balance_residual_w: f64,
    report: Option<SolveReport>,
}
impl<C: PlanarOhmicResponse> ConductionField<'_, C> {
    pub fn problem(&self) -> &PlanarConduction<C> {
        self.problem
    }
    /// Absolute nodal voltage view. Authored voltage traces remain exact;
    /// small solved drops can round away under a large common reference.
    /// The fields, contact currents and heat use `relative_voltage_v` instead.
    pub fn voltage_v(&self) -> &[f64] {
        &self.voltage_v
    }
    /// Solved potentials relative to each electrical component's prescribed
    /// reference, retaining drops below the spacing of absolute voltages.
    pub fn relative_voltage_v(&self) -> &[f64] {
        &self.relative_voltage_v
    }
    /// The component reference at each original vertex [V]. Absolute voltage
    /// is reference plus relative voltage, subject to reporting roundoff.
    pub fn reference_voltage_v(&self) -> &[f64] {
        &self.reference_voltage_v
    }
    /// Original cell E=-grad(V) [V/m]; no interfacial smoothing.
    pub fn electric_field_v_m(&self) -> &[[f64; 2]] {
        &self.electric_field_v_m
    }
    /// Original cell J=sigma E [A/m2].
    pub fn current_density_a_m2(&self) -> &[[f64; 2]] {
        &self.current_density_a_m2
    }
    /// Bulk irreversible heat rate, integrated over each extruded cell [W].
    /// Surface contact heat is reported separately by `contact_response`.
    pub fn cell_power_w(&self) -> &[f64] {
        &self.cell_power_w
    }
    /// Source-ordered surface current and heat, in `problem().contacts()` order.
    pub fn contact_response(&self) -> &[ConductionContactResponse] {
        &self.contact_response
    }
    /// Total irreversible heat in bulk cells and electrical contacts [W].
    pub fn power_w(&self) -> f64 {
        self.power_w
    }
    /// Combined voltage-source reaction and prescribed trace current [A],
    /// positive INTO the conductor. Unloaded, unconstrained vertices have None.
    /// Current-only trace vertices retain the authored weak load; voltage
    /// vertices retain the field reaction. Both contribute to terminal work.
    pub fn nodal_boundary_current_a(&self) -> &[Option<f64>] {
        &self.nodal_boundary_current_a
    }
    /// Integrated prescribed trace loads [A], including any shared voltage
    /// corner. Subtract this from a voltage vertex's combined boundary current
    /// to obtain that voltage source's own reaction. None means no current trace.
    pub fn nodal_applied_current_a(&self) -> &[Option<f64>] {
        &self.nodal_applied_current_a
    }
    pub fn boundary_current_a(&self) -> f64 {
        self.boundary_current_a
    }
    pub fn maximum_free_current_residual_a(&self) -> f64 {
        self.maximum_free_current_residual_a
    }
    /// Integrated Joule power minus sum(terminal voltage * injected current).
    pub fn power_balance_residual_w(&self) -> f64 {
        self.power_balance_residual_w
    }
    pub fn report(&self) -> Option<&SolveReport> {
        self.report.as_ref()
    }
}

/// Retained admitted reference solution and its independently power/current-checked
/// resistance for the existing Kirchhoff/pHS circuit owner.
pub struct PlanarResistance<'a, C = ResolvedConductorState> {
    field: ConductionField<'a, C>,
    resistance_ohm: f64,
    reference_voltage_v: f64,
    reference_current_a: f64,
    terminals: [Vec<usize>; 2],
}
impl<'a, C: PlanarOhmicResponse> PlanarResistance<'a, C> {
    /// Physically admitted field at [`Self::reference_voltage_v`].
    pub fn reference_field(&self) -> &ConductionField<'a, C> {
        &self.field
    }
    /// Actual positive voltage used to construct this linear response basis.
    pub fn reference_voltage_v(&self) -> f64 {
        self.reference_voltage_v
    }
    pub fn resistance_ohm(&self) -> f64 {
        self.resistance_ohm
    }
    /// This is the conductor's own dissipative branch, not a second parallel
    /// copy. Retain this reduction to reconstruct its spatial heat afterwards.
    /// `Branch::Resistor` carries no field-domain metadata. For a bounded law,
    /// a coupled caller must admit every actual branch voltage through
    /// [`Self::field_at_voltage`] before accepting the corresponding circuit
    /// step. This extraction alone does not qualify a circuit trajectory.
    pub fn circuit_branch(&self) -> Branch {
        Branch::Resistor {
            ohms: self.resistance_ohm,
        }
    }

    /// Recover spatial current and heat at the native circuit's actual branch
    /// voltage without another field solve. For a midpoint circuit step use
    /// its midpoint voltage; dt times the bulk and separate contact powers
    /// accounts for that SAME resistor heat. Surface heat requires an explicit
    /// receiving thermal partition; do not also debit it as a circuit loss.
    ///
    /// Negative voltages reverse current but preserve nonnegative heating.
    /// Zero represents the negative terminal's reference. Actual-drive current
    /// and power acceptance are independent of reference-field extraction budgets.
    pub fn field_at_voltage(
        &self,
        voltage_v: f64,
        current_tolerance_a: f64,
        power_tolerance_w: f64,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<ConductionField<'a, C>, ConductionError> {
        poll(cancelled)?;
        if !voltage_v.is_finite() || !positive(current_tolerance_a) || !positive(power_tolerance_w)
        {
            return Err(ConductionError::Invalid(
                "finite branch voltage and positive actual-field tolerances required",
            ));
        }
        let mut relative_voltage = Vec::with_capacity(self.field.voltage_v.len());
        let mut reference_voltage = Vec::with_capacity(self.field.voltage_v.len());
        let mut prescribed = Vec::with_capacity(self.field.voltage_v.len());
        for v in 0..self.field.voltage_v.len() {
            poll(cancelled)?;
            relative_voltage.push(finite(
                (self.field.relative_voltage_v[v] / self.reference_voltage_v) * voltage_v,
            )?);
            reference_voltage.push(finite(
                (self.field.reference_voltage_v[v] / self.reference_voltage_v) * voltage_v,
            )?);
            prescribed.push(match self.field.nodal_boundary_current_a[v] {
                Some(_) => Some(finite(
                    (self.field.voltage_v[v] / self.reference_voltage_v) * voltage_v,
                )?),
                None => None,
            });
        }
        self.field.problem.recover_field(
            relative_voltage,
            reference_voltage,
            &prescribed,
            vec![None; self.field.voltage_v.len()],
            current_tolerance_a,
            power_tolerance_w,
            None,
            cancelled,
        )
    }

    /// Recover spatial current and bulk/contact Joule heat at an authored total
    /// current without repeating the reference FEEC solve. Positive current
    /// enters the original positive electrode; the negative electrode remains
    /// at zero potential. Local injection follows the solved field, rather
    /// than an assumed uniform current density.
    ///
    /// Both electrode reactions and source I*V are independently checked at
    /// the actual amplitude. Material field limits and local current/power
    /// residuals remain enforced by the original recovery. A successful zero
    /// drive has zero field and heat, with the conducting pair already admitted
    /// during preparation. The recovered field has no new Krylov report.
    ///
    /// This reuses one FIXED linear material/contact operator. A temperature,
    /// phase, geometry or nonlinear operating-point change requires preparing
    /// the response again on the corresponding new conductor owner.
    pub fn field_at_current(
        &self,
        current_a: f64,
        current_tolerance_a: f64,
        power_tolerance_w: f64,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<ConductionField<'a, C>, ConductionError> {
        poll(cancelled)?;
        if !current_a.is_finite() {
            return Err(ConductionError::Invalid("finite total current required"));
        }
        // Keep the original current-controlled solve's reaction-based scale.
        // The independent power-derived resistance remains a separate check.
        let voltage_v = finite(current_a * (self.reference_voltage_v / self.reference_current_a))?;
        let source_power_w = finite(current_a * voltage_v)?;
        if current_a != 0.0 && (voltage_v == 0.0 || !positive(source_power_w)) {
            return Err(ConductionError::Invalid(
                "total-current source is not representable",
            ));
        }
        let field =
            self.field_at_voltage(voltage_v, current_tolerance_a, power_tolerance_w, cancelled)?;
        let mut maximum_terminal_defect = 0.0_f64;
        for (terminal, expected) in self.terminals.iter().zip([current_a, -current_a]) {
            let mut reaction = 0.0;
            for &vertex in terminal {
                poll(cancelled)?;
                reaction = finite(
                    reaction
                        + field.nodal_boundary_current_a[vertex].ok_or(
                            ConductionError::Invalid("lost actual current-controlled electrode"),
                        )?,
                )?;
            }
            let defect = finite(reaction - expected)?;
            if defect.abs() > maximum_terminal_defect.abs() {
                maximum_terminal_defect = defect;
            }
        }
        let source_power_defect = finite(field.power_w - source_power_w)?;
        if maximum_terminal_defect.abs() > current_tolerance_a
            || source_power_defect.abs() > power_tolerance_w
        {
            return Err(ConductionError::Balance {
                current_residual_a: maximum_terminal_defect,
                maximum_free_current_residual_a: field.maximum_free_current_residual_a,
                power_residual_w: source_power_defect,
            });
        }
        poll(cancelled)?;
        Ok(field)
    }

    /// Recover a compliant constant-power operating point without another
    /// linear solve. The source set point is checked against independently
    /// integrated bulk/contact heat and both terminal current reactions.
    /// Zero power still uses the admitted conducting pair and gives zero heat.
    pub fn field_at_power(
        &self,
        source: ConductionPowerSource,
        current_tolerance_a: f64,
        power_tolerance_w: f64,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<ConductionField<'a, C>, ConductionError> {
        poll(cancelled)?;
        let (voltage_v, current_a) = source
            .operating_point(self.resistance_ohm)
            .map_err(ConductionError::Invalid)?;
        let field =
            self.field_at_voltage(voltage_v, current_tolerance_a, power_tolerance_w, cancelled)?;
        let mut maximum_terminal_defect = 0.0_f64;
        for (terminal, expected) in self.terminals.iter().zip([current_a, -current_a]) {
            let mut reaction = 0.0;
            for &vertex in terminal {
                poll(cancelled)?;
                reaction = finite(
                    reaction
                        + field.nodal_boundary_current_a[vertex].ok_or(
                            ConductionError::Invalid("lost actual power-controlled electrode"),
                        )?,
                )?;
            }
            let defect = finite(reaction - expected)?;
            if defect.abs() > maximum_terminal_defect.abs() {
                maximum_terminal_defect = defect;
            }
        }
        let power_defect = finite(field.power_w - source.power_w)?;
        if maximum_terminal_defect.abs() > current_tolerance_a
            || power_defect.abs() > power_tolerance_w
        {
            return Err(ConductionError::Balance {
                current_residual_a: maximum_terminal_defect,
                maximum_free_current_residual_a: field.maximum_free_current_residual_a,
                power_residual_w: power_defect,
            });
        }
        poll(cancelled)?;
        Ok(field)
    }
}
