//! Steady conservative finite-volume energy equation over fluid and solid
//! voxels.
//!
//! Every face contributes one outward total energy flux written as
//! `J = d T_P - a T_N - r` (Patankar, *Numerical Heat Transfer and Fluid
//! Flow*, 1980, §5.2–5.4): for an interior face with outward heat-capacity
//! flux `F = rho c_p Q` and diffusive conductance `D = A k_h / dx` (on a
//! graded grid `dx` is the centre distance and `k_h` weights the half widths),
//! `a = D A(|F|/D) + max(-F, 0)` and `d = D A(|F|/D) + max(F, 0)`;
//! both coefficients share the same fitted conductance without subtractive
//! cancellation on inflow. The two sides of one face therefore carry equal
//! and opposite `J` for ANY temperatures, so the global
//! energy balance telescopes exactly. `k_h = 2 k_P k_N / (k_P + k_N)` is the
//! series (harmonic) conductance of two half cells, exact for
//! piecewise-constant conductivity meeting at the face.
//! With authored k(T) tables, each bulk half cell integrates its own law in
//! temperature. One common flux satisfies both surface temperatures and the
//! declared contact jump. Positive secants preserve the conservative stencil;
//! a Robin surface solves the integrated half cell in series with its film.

use fs_exec::CancelGate;
use fs_sparse::Coo;

use super::conductance::{ConductivityCurve, interface_conductance};
use super::compact_storage::{CompactHeatStorage, CompactStorageControls, bindings};
use super::domain::{FluidProperties, SolidMaterial, Voxel, VoxelDomain};
use super::flow::{FlowField, scale_rows};
use super::krylov::{
    BiCgStabScratch, KrylovOutcome, bicgstab_ilu0, bicgstab_ilu0_with_factor_into, residual_norms,
};
use super::{ChtError, finite, finite_positive};
use crate::d3q19::Face3;

mod material_field;
mod enthalpy_field;
mod constant_cp;
mod nonlinear;
pub use enthalpy_field::{AdvectiveEnthalpyField, AffineSpecificEnthalpy};
pub(super) mod face_contact;
pub use face_contact::FaceContactResistance;
mod source_contact;
pub use source_contact::{SourceContactControls, SourceContactState, SourceFaceContact};
pub(crate) use source_contact::SourceContactTangent;
mod scheme;
pub use scheme::ConvectionScheme;

/// Thermal rule on one domain face.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ThermalFace {
    /// Zero heat flux. Refuses if flow crosses the face.
    Adiabatic,
    /// Prescribed temperature (K) on the face plane, half a cell from the
    /// boundary cell centre.
    Temperature(f64),
    /// Heat flux INTO the domain, W/m^2.
    HeatFlux(f64),
    /// Film coefficient `h` (W/(m^2 K)) to an ambient temperature (K), in
    /// series with the boundary half cell.
    Convective {
        /// Film coefficient, W/(m^2 K).
        h: f64,
        /// Ambient temperature, K.
        ambient: f64,
    },
    /// Open inflow face: incoming fluid carries `temperature`; the face is
    /// also a diffusive Dirichlet boundary at that temperature. Solid cells
    /// on this face are treated as adiabatic.
    Inflow {
        /// Inflow temperature, K.
        temperature: f64,
    },
    /// Open outflow face: outgoing fluid carries its cell temperature, with
    /// zero diffusive flux. Any backflow carries `backflow_temperature`.
    /// Solid cells on this face are treated as adiabatic.
    Outflow {
        /// Temperature carried by any reversed flow, K.
        backflow_temperature: f64,
    },
}

impl ThermalFace {
    const fn is_open(self) -> bool {
        matches!(self, Self::Inflow { .. } | Self::Outflow { .. })
    }
}

/// Treatment of modeled conductivity at an impermeable thermal boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EddyWallTreatment {
    /// Use the effective cell conductivity in the half-cell resistance. This
    /// preserves the equilibrium LVEL and explicitly authored wall-law paths.
    EffectiveConductivity,
    /// Resolve the wall with molecular conduction only. Eddy transport still
    /// acts between fluid cells and at open boundaries, but not through domain
    /// walls, solid interfaces, compact surfaces or explicit stationary joints.
    /// No thermal wall function is inferred from the cell's SGS coefficient.
    Molecular,
}

/// Thermal boundary conditions, heat sources, and fixed-temperature cells.
#[derive(Debug, Clone, PartialEq)]
pub struct ThermalSetup {
    /// One rule per domain face in [`Face3::ALL`] order.
    pub faces: [ThermalFace; 6],
    /// Heat generated in each cell, W. Empty means no sources; otherwise one
    /// entry per cell.
    pub power_w: Vec<f64>,
    /// Cells held at a prescribed temperature (cell index, K). Their implied
    /// heat injection is reported in [`EnergyBalance::fixed_cell_injection_w`].
    pub fixed_temperature: Vec<(usize, f64)>,
    /// Thermal contact (interface) resistances between pairs of solid
    /// materials, in series on every face the two materials share.
    pub contacts: Vec<ContactResistance>,
    /// Explicit face-local resistances, including joints between cells of the
    /// SAME material. A face cannot also have a material-pair contact rule.
    /// These interfaces have no storage and admit no through-flow; they do not
    /// change either cell's mechanical occupancy or material assignment.
    /// On compact case/board faces they add to the declared junction resistor.
    pub face_contacts: Vec<FaceContactResistance>,
    /// Ordered source laws evaluated at their solved half-cell surfaces.
    /// Every face has exactly one fixed or source-backed resistance owner.
    pub source_face_contacts: Vec<SourceFaceContact>,
    /// Shared endpoint controls for the source-backed face resistances.
    pub source_contact_controls: SourceContactControls,
    /// Linear exchanges `G (T_cell - T_sink)` leaving individual cells (a
    /// linearized radiation exchange, a compact thermal model's link).
    pub cell_sinks: Vec<CellSink>,
    /// Turbulent conductivity added to each FLUID cell, W/(m K) (empty: none;
    /// otherwise one entry per cell, for example `FvFlow::eddy_conductivity`).
    pub eddy_conductivity_w_m_k: Vec<f64>,
    /// How the modeled conductivity meets impermeable boundaries. Resolved SGS
    /// marches select `Molecular`; the default preserves equilibrium wall laws.
    pub eddy_wall_treatment: EddyWallTreatment,
    /// Two-resistor compact thermal models of components.
    pub compact_components: Vec<CompactComponent>,
    /// Optional total C(T) laws, each replacing one component's constant
    /// capacity. A compact junction has exactly one physical storage owner.
    pub compact_heat_storage: Vec<CompactHeatStorage>,
    /// Shared endpoint controls for temperature-dependent junction storage.
    pub compact_storage_controls: CompactStorageControls,
}

/// A JEDEC two-resistor compact thermal model (JESD15-3) of a packaged
/// component occupying the solid cells `lo..hi`: the dissipated power enters
/// one junction node, which reaches the case top through
/// `junction_to_case_k_w` and the board through `junction_to_board_k_w`,
/// each resistor spread over its face of the box in proportion to area; the
/// sides are adiabatic and the box interior is collapsed (its cells report
/// the junction temperature and carry no conduction of their own). The box
/// blocks flow like any solid. Both faces must border cells inside the
/// domain that belong to no other component. Physical transients require
/// an explicitly declared junction heat capacity; collapsed voxel material
/// capacities are not added to it.
/// Explicit case/board face contacts add their area resistance after the
/// package's own junction-to-surface resistor; its adiabatic sides stay closed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompactComponent {
    /// First cells of the box (inclusive).
    pub lo: [usize; 3],
    /// Last cells of the box (exclusive).
    pub hi: [usize; 3],
    /// The face of the box that sits on the board; its opposite is the case
    /// top.
    pub board_face: Face3,
    /// Dissipated power, W.
    pub power_w: f64,
    /// Junction-to-case (top) resistance, K/W.
    pub junction_to_case_k_w: f64,
    /// Junction-to-board resistance, K/W.
    pub junction_to_board_k_w: f64,
    /// Constant total junction heat capacity, J/K. A physical transient
    /// requires this positive value or one bound C(T) law in
    /// [`ThermalSetup::compact_heat_storage`], never both. Storage is not
    /// inferred from either resistor or the collapsed voxel material.
    pub heat_capacity_j_k: Option<f64>,
}

impl CompactComponent {
    /// Area of the case-top (= board) face, m^2.
    fn face_area(&self, domain: &VoxelDomain) -> f64 {
        let axis = self.board_face as usize / 2;
        (0..3)
            .filter(|&a| a != axis)
            .map(|a| {
                (self.lo[a]..self.hi[a])
                    .map(|i| domain.width(a, i))
                    .sum::<f64>()
            })
            .product()
    }
}

/// Resolved state of one compact component. During a transient, source power
/// minus the two branch heats supplies the junction's stored-energy rate.
#[derive(Debug, Clone, PartialEq)]
pub struct JunctionSolution {
    /// Junction temperature, K.
    pub temperature_k: f64,
    /// Heat leaving through the junction-to-case resistor, W.
    pub case_w: f64,
    /// Heat leaving through the junction-to-board resistor, W.
    pub board_w: f64,
    /// The component's cell box (`lo..hi`).
    pub cells: ([usize; 3], [usize; 3]),
    /// Outside cells the junction couples to, with their conductances, W/K
    /// (the resistor's area share in series with the cell's half width).
    pub links: Vec<(usize, f64)>,
}

/// A linear heat path from one cell to a fixed temperature: the heat
/// leaving the cell is `conductance_w_k * (T_cell - temperature_k)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellSink {
    /// Cell index.
    pub cell: usize,
    /// Conductance, W/K (non-negative).
    pub conductance_w_k: f64,
    /// Sink temperature, K.
    pub temperature_k: f64,
}

/// Per-area thermal resistance of the interface between two solid
/// materials (a thermal interface material, a bonded joint, a pressed
/// contact), `R'' = dT / q''` in m^2 K / W.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactResistance {
    /// The two material indices into the `solids` slice (distinct).
    pub materials: (u16, u16),
    /// Per-area resistance, m^2 K / W (non-negative).
    pub resistance_m2_k_w: f64,
}

impl ThermalSetup {
    /// Face rules only; no sources or fixed cells.
    #[must_use]
    pub fn new(faces: [ThermalFace; 6]) -> Self {
        Self {
            faces,
            power_w: Vec::new(),
            fixed_temperature: Vec::new(),
            contacts: Vec::new(),
            face_contacts: Vec::new(),
            source_face_contacts: Vec::new(),
            source_contact_controls: SourceContactControls::default(),
            cell_sinks: Vec::new(),
            eddy_conductivity_w_m_k: Vec::new(),
            eddy_wall_treatment: EddyWallTreatment::EffectiveConductivity,
            compact_components: Vec::new(),
            compact_heat_storage: Vec::new(),
            compact_storage_controls: CompactStorageControls::default(),
        }
    }

    /// Spread `total_w` uniformly (by volume) over the cells whose centre
    /// satisfies `inside`; returns the number of heated cells.
    ///
    /// # Panics
    /// If `power_w` is non-empty with the wrong length.
    pub fn add_uniform_power(
        &mut self,
        domain: &VoxelDomain,
        total_w: f64,
        mut inside: impl FnMut([f64; 3]) -> bool,
    ) -> usize {
        if self.power_w.is_empty() {
            self.power_w = vec![0.0; domain.cell_count()];
        }
        assert_eq!(
            self.power_w.len(),
            domain.cell_count(),
            "power_w length mismatch"
        );
        let cells: Vec<usize> = (0..domain.cell_count())
            .filter(|&c| {
                let [x, y, z] = domain.coords(c);
                inside(domain.center(x, y, z))
            })
            .collect();
        // By volume: uniform power density on a graded grid as well.
        let volume: f64 = cells.iter().map(|&c| domain.volume(c)).sum();
        if volume > 0.0 {
            for &c in &cells {
                self.power_w[c] += total_w * domain.volume(c) / volume;
            }
        }
        cells.len()
    }
}

/// Energy solve configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergyConfig {
    /// Convection scheme.
    pub scheme: ConvectionScheme,
    /// Relative residual of the Jacobi-row-scaled temperature-increment
    /// system; an absolute Kelvin datum does not dilute this tolerance.
    /// Endpoint probes allow only the propagated floating-point uncertainty
    /// of returning physical Kelvin and subtracting the reference again. Authored k(T) and
    /// native limited convection also check every free cell and compact
    /// junction's physical heat residual at
    /// the unchanged endpoint, relative to its own heat throughput, with an
    /// explicit floating-point roundoff allowance.
    pub tolerance: f64,
    /// Krylov iteration budget.
    pub max_iterations: usize,
}

impl Default for EnergyConfig {
    fn default() -> Self {
        Self {
            scheme: ConvectionScheme::PowerLaw,
            tolerance: 1e-12,
            max_iterations: 50_000,
        }
    }
}

/// Global energy accounting, W. Positive `boundary_outflow_w` leaves the
/// domain. `residual_w = source_w + fixed_cell_injection_w -
/// boundary_outflow_w` is computed from the boundary and fixed-cell fluxes
/// alone, independently of the solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergyBalance {
    /// Heat generated in free cells.
    pub source_w: f64,
    /// Heat the fixed-temperature cells inject to hold their temperature.
    pub fixed_cell_injection_w: f64,
    /// Net total energy flux (advective + diffusive) out of the domain.
    pub boundary_outflow_w: f64,
    /// Net upwind advective part of `boundary_outflow_w` (informational;
    /// constant-Cp mode references enthalpy to 0 K; an explicit caloric field
    /// subtracts the first fluid cell's supplied h0 as one common numerical
    /// reference. Local continuity is admitted separately. Net boundary mass
    /// flow must vanish for this flux to be independent of that reference).
    pub advective_outflow_w: f64,
    /// Heat leaving through cell sinks (`ThermalSetup::cell_sinks`).
    pub sink_outflow_w: f64,
    /// `source + fixed - outflow - sink`.
    pub residual_w: f64,
    /// `|residual| / (|source| + |fixed| + sum |boundary flux|)`.
    pub relative_residual: f64,
}

/// Solver and discretization evidence.
#[derive(Debug, Clone, PartialEq)]
pub struct EnergyReport {
    /// Unknowns (every cell).
    pub unknowns: usize,
    /// Stored nonzeros.
    pub nonzeros: usize,
    /// BiCGStab iterations, summed over all native conductivity passes.
    pub iterations: usize,
    /// Recomputed residual of the row-scaled temperature-increment system.
    /// Linear solves report its relative norm, which exceeds the tolerance
    /// only when the solve stopped inside its rounding floor
    /// (`conjugate::krylov`). Unchanged endpoint probes
    /// report the roundoff-adjusted residual: `max(norm - Kelvin_roundoff, 0)`
    /// divided by the load norm (absolute when the load is zero). Authored
    /// k(T) uses the original nonlinear operator. See [`EnergyConfig::tolerance`].
    pub relative_residual: f64,
    /// Largest interior-face cell Péclet number `|F| / D`.
    pub max_cell_peclet: f64,
    /// Convection scheme used.
    pub scheme: ConvectionScheme,
    /// Global energy accounting.
    pub balance: EnergyBalance,
}

/// Temperature field and its evidence.
#[derive(Debug, Clone, PartialEq)]
pub struct EnergySolution {
    /// Temperature per cell, K.
    pub temperature: Vec<f64>,
    /// Cell-centre conductivity along x, y, z, W/(m K), retained for local
    /// material reporting. Authored k(T) tables integrate the bulk half cells;
    /// these local values alone do not reconstruct nonlinear face coefficients.
    pub conductivity: Vec<[f64; 3]>,
    /// Molecular coefficients used for wall half cells under resolved SGS.
    /// Empty means walls used `conductivity`. Kept separately so source-contact
    /// surface recovery and material endpoint audits use the accepted wall law;
    /// subtracting an eddy coefficient could lose a small molecular contribution.
    pub molecular_wall_conductivity_w_m_k: Vec<[f64; 3]>,
    /// Canonical `(lower cell, upper cell)` face resistances actually used by
    /// this solve, m² K/W. Kept for consistent downstream heat-flow observers.
    pub face_contact_resistance_m2_k_w: std::collections::BTreeMap<(usize, usize), f64>,
    /// Final source queries and physical surface states, in declaration order.
    pub source_contact_states: Vec<SourceContactState>,
    /// Fixed-resistance thermal solves used by this source-contact endpoint.
    /// Zero when no source contacts were supplied.
    pub source_contact_iterations: usize,
    /// Ordinary solid/fluid faces as `(solid cell, fluid cell, conductance W/K)`.
    /// These are the actual accepted face coefficients, including nonlinear
    /// bulk response and contact. Compact junctions retain their own links.
    /// Storage grows with boundary faces, not with all grid faces.
    pub solid_fluid_links: Vec<(usize, usize, f64)>,
    /// Sparse per-cell heat evidence for the native tabulated storage owner.
    /// Empty on the original constant-capacity and steady paths.
    pub(super) solid_storage_heat: Vec<SolidStorageHeat>,
    /// One entry per `ThermalSetup::compact_components`, in order.
    pub junctions: Vec<JunctionSolution>,
    /// Solve evidence.
    pub report: EnergyReport,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct SolidStorageHeat {
    pub cell: usize,
    pub net_heat_w: f64,
    pub absolute_heat_w: f64,
    pub arithmetic_w: f64,
    pub applied_storage_w: f64,
}

impl EnergySolution {
    /// Validate a physical endpoint, not an intermediate linear proposal.
    /// A signed increment or Picard trial is not an absolute temperature;
    /// admitted results and compact junctions must remain positive Kelvin.
    pub(super) fn admit_kelvin(&self, gate: &CancelGate) -> Result<(), ChtError> {
        for (cell, &temperature) in self.temperature.iter().enumerate() {
            if cell.is_multiple_of(4096) {
                super::poll(gate)?;
            }
            finite_positive("thermal.temperature_k", temperature)?;
        }
        for junction in &self.junctions {
            super::poll(gate)?;
            finite_positive("thermal.junction_temperature_k", junction.temperature_k)?;
        }
        super::poll(gate)
    }

    /// The native table owner may refresh its secant inside a source-fluid
    /// solve. Outer caloric audits must use that applied rate, not their
    /// initial reference capacity. Rows stay sorted by cell index.
    pub(crate) fn native_solid_storage_rate_w(&self, cell: usize) -> Option<f64> {
        self.solid_storage_heat.binary_search_by_key(&cell, |heat| heat.cell).ok()
            .map(|index| self.solid_storage_heat[index].applied_storage_w)
    }

    /// Accepted conductivity for an impermeable half cell, including compact
    /// interfaces. Interior fluid mixing continues to use `conductivity`.
    #[must_use]
    pub fn wall_conductivity(&self) -> &[[f64; 3]] {
        if self.molecular_wall_conductivity_w_m_k.is_empty() {
            &self.conductivity
        } else {
            &self.molecular_wall_conductivity_w_m_k
        }
    }

    /// Largest temperature over cells satisfying `select`, with its cell.
    #[must_use]
    pub fn max_where(&self, mut select: impl FnMut(usize) -> bool) -> Option<(usize, f64)> {
        let mut best: Option<(usize, f64)> = None;
        for (c, &t) in self.temperature.iter().enumerate() {
            if select(c) && best.is_none_or(|(_, b)| t > b) {
                best = Some((c, t));
            }
        }
        best
    }

    /// Flux-weighted (mixed-mean) fluid temperature of the cell layer `x`,
    /// using the mean of the layer's two `x`-face fluxes as the weight.
    /// `None` when the layer carries no net streamwise flow.
    #[must_use]
    pub fn bulk_temperature_x(
        &self,
        domain: &VoxelDomain,
        flow: &FlowField,
        x: usize,
    ) -> Option<f64> {
        let [_, ny, nz] = domain.dims();
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for z in 0..nz {
            for y in 0..ny {
                let c = domain.index(x, y, z);
                if !domain.is_fluid(c) {
                    continue;
                }
                let w = 0.5 * (flow.flux_x(x, y, z) + flow.flux_x(x + 1, y, z));
                num = w.mul_add(self.temperature[c], num);
                den += w;
            }
        }
        (den != 0.0).then(|| num / den)
    }

    /// Heat conducted from solid cells into fluid cells across every
    /// fluid/solid face, W, including any explicitly resolved face resistance.
    #[must_use]
    pub fn solid_to_fluid_heat_w(&self, domain: &VoxelDomain) -> f64 {
        let mut total = self.solid_fluid_links.iter().map(|&(solid, fluid, g)| {
            g * (self.temperature[solid] - self.temperature[fluid])
        }).sum();
        for junction in &self.junctions {
            for &(n, g) in &junction.links {
                if domain.is_fluid(n) {
                    total += g * (junction.temperature_k - self.temperature[n]);
                }
            }
        }
        total
    }
}

/// One face's contribution in temperatures relative to a common reference.
/// Native constant-Cp advection omits its common `rho Cp Q T_ref` here;
/// assembly adds the actual row divergence once, without assuming it is zero.
#[derive(Debug, Clone, Copy)]
struct FaceTerm {
    diag: f64,
    off: Option<(usize, f64)>,
    rhs: f64,
    /// Upwind advective part for the balance report (boundary faces only).
    advective: Advective,
}

#[derive(Debug, Clone, Copy)]
enum Advective {
    None,
    OwnCell(f64),
    Affine { mass_flow_kg_s: f64, enthalpy: AffineSpecificEnthalpy },
    Fixed(f64),
}

struct Context<'a> {
    domain: &'a VoxelDomain,
    flow: &'a FlowField,
    solids: &'a [SolidMaterial],
    /// Coefficient state, only for the authored k(T) table path. A Picard
    /// solve uses its previous iterate; endpoint evaluation uses the candidate.
    conductivity_temperature: Option<&'a [f64]>,
    faces: [ThermalFace; 6],
    /// Conductivity along x, y, z per cell.
    k: Vec<[f64; 3]>,
    /// Optional molecular wall field, separate from effective fluid mixing.
    wall_k: Vec<[f64; 3]>,
    /// Contact resistances keyed by the ordered material pair.
    contacts: Vec<((u16, u16), f64)>,
    face_contacts: std::collections::BTreeMap<(usize, usize), f64>,
    rho_c: f64,
    density: f64,
    enthalpy: Option<AdvectiveEnthalpyField<'a>>,
    /// One common datum drops out of each locally mass-conservative equation.
    /// Remove it before affine assembly and heat audits, not after multiplying
    /// and summing potentially much larger formation-energy fluxes.
    enthalpy_reference_j_kg: f64,
    /// Frozen donor half-cell offsets: h for an explicit caloric field,
    /// otherwise T for native constant-Cp transport.
    convection_offsets: Option<Vec<[f64; 3]>>,
    scheme: ConvectionScheme,
}

impl Context<'_> {
    fn wall_conductivity(&self) -> &[[f64; 3]] {
        if self.wall_k.is_empty() { &self.k } else { &self.wall_k }
    }

    fn centered_enthalpy(&self, mut value: AffineSpecificEnthalpy) -> AffineSpecificEnthalpy {
        value.enthalpy_j_kg -= self.enthalpy_reference_j_kg;
        value
    }

    fn checked_term(&self, c: usize, f: usize) -> Result<FaceTerm, ChtError> {
        self.checked_centered_term(c, f, 0.0)
    }

    fn checked_centered_term(
        &self, c: usize, f: usize, reference: f64,
    ) -> Result<FaceTerm, ChtError> {
        let term = self.term(c, f, reference);
        if !term.diag.is_finite()
            || !term.rhs.is_finite()
            || term
                .off
                .is_some_and(|(_, coefficient)| !coefficient.is_finite())
        {
            return Err(ChtError::InvalidInput {
                field: "thermal.face_coefficients",
                reason: "face energy coefficients or nonlinear interface are unrepresentable".into(),
            });
        }
        Ok(term)
    }

    /// Evaluate a face term centered at its actual cell temperature. This makes
    /// conduction a product with a temperature DIFFERENCE, including baths;
    /// uniform temperature cannot create heat by cancellation of Kelvin terms.
    fn outward_heat(
        &self, term: &FaceTerm, c: usize, f: usize, temperature: &[f64],
    ) -> Result<f64, ChtError> {
        let reference = temperature[c];
        let heat = term.off.map_or(0.0, |(n, a)| a * (reference - temperature[n]))
            - term.rhs;
        let heat = if self.enthalpy.is_none() {
            // Preserve the native zero-K enthalpy convention even for a
            // caller-supplied field with nonzero local volume divergence.
            (self.rho_c * self.flow.outward(self.domain, c, f)).mul_add(reference, heat)
        } else { heat };
        finite("thermal.face_heat_w", heat)?;
        Ok(heat)
    }

    fn contact(&self, c: usize, n: usize) -> f64 {
        if let Some(&resistance) = self.face_contacts.get(&(c.min(n), c.max(n))) {
            return resistance;
        }
        if self.contacts.is_empty() {
            return 0.0;
        }
        match (self.domain.voxel_at(c), self.domain.voxel_at(n)) {
            (Voxel::Solid(a), Voxel::Solid(b)) if a != b => {
                let key = (a.min(b), a.max(b));
                self.contacts
                    .iter()
                    .find(|(pair, _)| *pair == key)
                    .map_or(0.0, |(_, r)| *r)
            }
            _ => 0.0,
        }
    }

    fn conductivity_curve(&self, c: usize, axis: usize, wall: bool) -> ConductivityCurve<'_> {
        if self.conductivity_temperature.is_some()
            && let Voxel::Solid(m) = self.domain.voxel_at(c)
        {
            let material = &self.solids[usize::from(m)];
            if material.has_temperature_dependent_conductivity() {
                return material.conductivity_curve(axis);
            }
        }
        // Resolved molecular fields and fluid eddy conductivity are already
        // frozen by their owners. No temperature curve is inferred from them.
        let k = if wall { self.wall_conductivity() } else { &self.k };
        ConductivityCurve::constant(k[c][axis])
    }

    fn diffusive_conductance(&self, c: usize, n: usize, axis: usize) -> f64 {
        let area = self.domain.face_area(c, axis);
        let half_c = 0.5 * self.domain.widths(c)[axis];
        let half_n = 0.5 * self.domain.widths(n)[axis];
        let contact = self.contact(c, n);
        let wall = !self.domain.is_fluid(c) || !self.domain.is_fluid(n)
            || self.face_contacts.contains_key(&(c.min(n), c.max(n)));
        let k = if wall { self.wall_conductivity() } else { &self.k };
        let has_curve = |cell| match self.domain.voxel_at(cell) {
            Voxel::Solid(m) => self.solids[usize::from(m)].has_temperature_dependent_conductivity(),
            Voxel::Fluid => false,
        };
        let d = if let Some(t) = self.conductivity_temperature
            && (has_curve(c) || has_curve(n))
        {
            if let (Voxel::Solid(a), Voxel::Solid(b)) =
                (self.domain.voxel_at(c), self.domain.voxel_at(n))
                && a == b && contact == 0.0
            {
                // One continuous curve has a direct Kirchhoff secant.
                let solid = &self.solids[usize::from(a)];
                area * solid.conductivity_curve(axis).mean(t[c], t[n])
                    / (half_c + half_n)
            } else {
                // Both rows use exactly the same ordering and positive
                // conductance. Each bulk has its own integrated curve; the
                // two surface temperatures retain the declared contact jump.
                let (a, b) = (c.min(n), c.max(n));
                area * interface_conductance(
                    self.conductivity_curve(a, axis, wall), t[a],
                    0.5 * self.domain.widths(a)[axis],
                    self.conductivity_curve(b, axis, wall), t[b],
                    0.5 * self.domain.widths(b)[axis], contact,
                ).unwrap_or(f64::NAN)
            }
        } else {
            area / (half_c / k[c][axis] + contact + half_n / k[n][axis])
        };
        // A failed or unrepresentable face must not silently become an
        // insulator. checked_term gives it the existing typed refusal.
        if d.is_finite() && d > 0.0 { d } else { f64::NAN }
    }

    fn enthalpy_boundary(&self, c: usize, f: usize, reference: f64) -> FaceTerm {
        let field = self.enthalpy.expect("enthalpy path");
        let mass = self.density * self.flow.outward(self.domain, c, f);
        if mass >= 0.0 {
            let enthalpy = self.centered_enthalpy(field.cells[c].expect("admitted fluid boundary"));
            FaceTerm {
                diag: mass * enthalpy.heat_capacity_j_kg_k, off: None,
                rhs: -mass * enthalpy.at_temperature(reference),
                advective: Advective::Affine { mass_flow_kg_s: mass, enthalpy },
            }
        } else {
            let j = mass * (field.boundary_j_kg[f].expect("admitted boundary enthalpy")
                - self.enthalpy_reference_j_kg);
            FaceTerm { diag: 0.0, off: None, rhs: -j, advective: Advective::Fixed(j) }
        }
    }

    fn term(&self, c: usize, f: usize, reference: f64) -> FaceTerm {
        let axis = f / 2;
        let area = self.domain.face_area(c, axis);
        let half_c = 0.5 * self.domain.widths(c)[axis];
        let flux = self.rho_c * self.flow.outward(self.domain, c, f);
        if let Some(n) = self.domain.neighbor(c, f) {
            let d = self.diffusive_conductance(c, n, axis);
            if let Some(field) = self.enthalpy {
                let mass = self.density * self.flow.outward(self.domain, c, f);
                // Solid faces are impermeable. At a fluid face both rows use
                // exactly the same donor tangent, including its affine offset.
                if mass != 0.0 {
                    let upstream = if mass > 0.0 { c } else { n };
                    let mut h = self.centered_enthalpy(
                        field.cells[upstream].expect("admitted fluid donor"),
                    );
                    if let Some(offsets) = &self.convection_offsets {
                        let donor_face = if mass > 0.0 { f } else { f ^ 1 };
                        let sign = if donor_face % 2 == 0 { -1.0 } else { 1.0 };
                        h.enthalpy_j_kg += sign * offsets[upstream][axis];
                    }
                    let rate = mass * h.heat_capacity_j_kg_k;
                    return FaceTerm {
                        diag: d + rate.max(0.0),
                        off: Some((n, d + (-rate).max(0.0))),
                        rhs: -mass * h.at_temperature(reference),
                        advective: Advective::None,
                    };
                }
            }
            let (diagonal, a) = self.scheme.face_coefficients(d, flux);
            // The native constant-Cp path transports the same donor trace in
            // both rows. Only the explicit correction changes; its implicit
            // upwind matrix and molecular diffusion remain nonnegative.
            let correction = self.convection_offsets.as_ref().map_or(0.0, |offsets| {
                let upstream = if flux >= 0.0 { c } else { n };
                let donor_face = if flux >= 0.0 { f } else { f ^ 1 };
                let sign = if donor_face % 2 == 0 { -1.0 } else { 1.0 };
                -flux * sign * offsets[upstream][axis]
            });
            return FaceTerm {
                diag: diagonal,
                off: Some((n, a)),
                rhs: correction,
                advective: Advective::None,
            };
        }
        let solid = !self.domain.is_fluid(c);
        let kc = if self.faces[f].is_open() { self.k[c][axis] }
            else { self.wall_conductivity()[c][axis] };
        let half = area * kc / half_c; // A k / (w/2)
        match self.faces[f] {
            ThermalFace::Adiabatic => FaceTerm {
                diag: 0.0,
                off: None,
                rhs: 0.0,
                advective: Advective::None,
            },
            ThermalFace::Temperature(t) => {
                let half = if let Some(previous) = self.conductivity_temperature
                    && let Voxel::Solid(m) = self.domain.voxel_at(c)
                {
                    let material = &self.solids[usize::from(m)];
                    area * material.conductivity_curve(axis).mean(previous[c], t) / half_c
                } else {
                    half
                };
                FaceTerm {
                    diag: half,
                    off: None,
                    rhs: half * (t - reference),
                    advective: Advective::None,
                }
            }
            ThermalFace::HeatFlux(q) => FaceTerm {
                diag: 0.0,
                off: None,
                rhs: q * area,
                advective: Advective::None,
            },
            ThermalFace::Convective { h, ambient } => {
                let kc = if let Some(previous) = self.conductivity_temperature
                    && let Voxel::Solid(m) = self.domain.voxel_at(c)
                {
                    let material = &self.solids[usize::from(m)];
                    material.conductivity_curve(axis).film_mean(previous[c], ambient, half_c, h)
                } else {
                    kc
                };
                let u = area / (1.0 / h + half_c / kc);
                FaceTerm {
                    diag: u,
                    off: None,
                    rhs: u * (ambient - reference),
                    advective: Advective::None,
                }
            }
            ThermalFace::Inflow { .. } | ThermalFace::Outflow { .. } if solid => FaceTerm {
                diag: 0.0,
                off: None,
                rhs: 0.0,
                advective: Advective::None,
            },
            ThermalFace::Inflow { temperature } => {
                if self.enthalpy.is_some() {
                    let mut term = self.enthalpy_boundary(c, f, reference);
                    term.diag += half;
                    term.rhs += half * (temperature - reference);
                    return term;
                }
                let (diagonal, a) = self.scheme.face_coefficients(half, flux);
                let advective = if flux >= 0.0 {
                    Advective::OwnCell(flux)
                } else {
                    Advective::Fixed(flux * temperature)
                };
                FaceTerm {
                    diag: diagonal,
                    off: None,
                    rhs: a * (temperature - reference),
                    advective,
                }
            }
            ThermalFace::Outflow {
                backflow_temperature,
            } => {
                if self.enthalpy.is_some() {
                    return self.enthalpy_boundary(c, f, reference);
                }
                if flux >= 0.0 {
                    FaceTerm {
                        diag: flux,
                        off: None,
                        rhs: 0.0,
                        advective: Advective::OwnCell(flux),
                    }
                } else {
                    let j = flux * backflow_temperature;
                    FaceTerm {
                        diag: 0.0,
                        off: None,
                        rhs: -flux * (backflow_temperature - reference),
                        advective: Advective::Fixed(j),
                    }
                }
            }
        }
    }
}

/// Solve the steady conjugate energy equation on `domain` with the given
/// fluid, solid material table, flux field, and thermal setup.
///
/// # Errors
/// [`ChtError::InvalidInput`] / [`ChtError::UnknownMaterial`] /
/// [`ChtError::InvalidDomain`] for inadmissible inputs,
/// [`ChtError::FlowThroughClosedFace`] when flow crosses a non-open face,
/// solver refusals, or [`ChtError::Cancelled`].
pub fn solve_energy(
    domain: &VoxelDomain,
    fluid: &FluidProperties,
    solids: &[SolidMaterial],
    flow: &FlowField,
    setup: &ThermalSetup,
    config: &EnergyConfig,
    gate: &CancelGate,
) -> Result<EnergySolution, ChtError> {
    let solution = solve_energy_inner(domain, fluid, solids, flow, setup, config, None, gate)?;
    solution.admit_kelvin(gate)?;
    Ok(solution)
}

/// Implicit pseudo-time storage `coefficient_c (T_c - previous_c)` (W) added
/// to every free cell's balance, and the warm start for the Krylov solve.
/// A steady fixed point of the stepped problem is the steady problem; the
/// returned balance excludes the storage term, so it is exact only at that
/// fixed point.
pub(crate) struct PseudoStep<'a> {
    pub coefficient_w_k: &'a [f64],
    pub previous: &'a [f64],
    /// Physical junction storage in component order. Empty for a steady
    /// pseudo-time solve: artificial cell storage must not invent package C.
    pub junction_coefficient_w_k: &'a [f64],
}

/// The energy solve, iterated to a consistent temperature field when a solid
/// declares a temperature-dependent conductivity. Each Picard solve proposes
/// an update; a bounded line search evaluates the original bulk, boundary and
/// contact laws at the trial temperatures and requires residual decrease.
/// Acceptance requires both the original operator and independent local heat
/// balances at the unchanged candidate, never just a small update.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)] // one nonlinear physics solve
pub(crate) fn solve_energy_inner(
    domain: &VoxelDomain,
    fluid: &FluidProperties,
    solids: &[SolidMaterial],
    flow: &FlowField,
    setup: &ThermalSetup,
    config: &EnergyConfig,
    step: Option<&PseudoStep<'_>>,
    gate: &CancelGate,
) -> Result<EnergySolution, ChtError> {
    if !setup.source_face_contacts.is_empty() {
        return source_contact::solve(domain, solids, setup, true, gate, |fixed| {
            solve_energy_inner(domain, fluid, solids, flow, fixed, config, step, gate)
        });
    }
    if solids.iter().all(|s| !s.has_temperature_dependent_conductivity()) {
        return solve_energy_once(domain, fluid, solids, flow, setup, config, step, None, gate);
    }
    for solid in solids {
        solid.validate_conductivity_tables()?;
    }
    domain.check_materials(solids.len())?;
    // Reuse the physical temperature epoch instead of allocating a second
    // per-cell conductivity field. The existing assembly buffer evaluates
    // each axis directly from its own law; absolute axis tables are never
    // divided by an arbitrary reference conductivity.
    let uniform_start = if step.is_none() {
        setup.faces.iter().find_map(|rule| match *rule {
            ThermalFace::Temperature(t) | ThermalFace::Inflow { temperature: t } => Some(t),
            ThermalFace::Convective { ambient, .. } => Some(ambient),
            _ => None,
        }).map(|t| vec![t; domain.cell_count()])
    } else { None };
    let start = step.map(|step| step.previous).or(uniform_start.as_deref());
    // Authored k(T) and limited convection share ONE nonlinear owner. Seed
    // without a reconstruction using upwind, then freeze both laws once per
    // outer proposal. A nested limited-convection solve would refresh k(T)
    // without this line search and could cycle before a proposal is returned.
    let seed_config = EnergyConfig {
        scheme: if config.scheme == ConvectionScheme::EnthalpyMinmod {
            ConvectionScheme::Upwind
        } else {
            config.scheme
        },
        ..*config
    };
    let seed = solve_energy_field_once(
        domain,
        fluid,
        solids,
        flow,
        setup,
        &seed_config,
        step,
        start.map(|temperature| (temperature, None)),
        None,
        None,
        false,
        gate,
    )?;
    drop(uniform_start);
    let mut iterations = seed.report.iterations;
    // A probe uses the same admitted assembly, reconstructed convection and
    // local heat accounting as an endpoint check, but returns BOTH residuals
    // even when the candidate is not converged. No Krylov work, source query
    // commit or physical time advance occurs inside a probe.
    let evaluate = |temperature: &[f64]| -> Result<(EnergySolution, f64), ChtError> {
        let mut residual = 0.0;
        let evaluated = solve_energy_field_kernel(
            domain, fluid, solids, flow, setup, config, step,
            Some((temperature, Some(temperature))),
            None, None, true, Some(&mut residual), gate,
        )?;
        Ok((evaluated, residual))
    };
    let (mut solution, mut endpoint_residual) = evaluate(&seed.temperature)?;
    drop(seed);
    // Keep a bounded Grippo-Lampariello-Lucidi window of recent residuals.
    // Strict monotone decrease is always tried first (preserving two-cycle
    // damping on steep conductivity jumps). When a contractive Picard update
    // is not a strict descent direction of the row-scaled algebraic norm
    // (e.g., where dk/dT < 0 across table knots), monotone backtracking either
    // fails outright or accepts a floating-point-noise micro-step (fraction <
    // 1e-4). A non-monotone fallback against the window maximum breaks that
    // false stall without ever relaxing the physical endpoint tolerance.
    const NONMONOTONE_WINDOW: usize = 10;
    let mut recent_residuals = [0.0_f64; NONMONOTONE_WINDOW];
    recent_residuals[0] = endpoint_residual;
    let mut recent_count = 1usize;
    let mut recent_cursor = 1usize;
    let mut linear_config = *config;
    let mut trial = Vec::new();
    for _ in 0..200 {
        super::poll(gate)?;
        if endpoint_residual <= config.tolerance {
            solution.report.iterations = iterations;
            return Ok(solution);
        }
        let next = solve_energy_field_once(
            domain,
            fluid,
            solids,
            flow,
            setup,
            &linear_config,
            step,
            Some((&solution.temperature, Some(&solution.temperature))),
            None,
            None,
            false,
            gate,
        )?;
        iterations = iterations.saturating_add(next.report.iterations);
        if next.temperature != solution.temperature {
            trial.resize(solution.temperature.len(), 0.0);
            let mut evaluate_fraction =
                |fraction: f64| -> Result<((EnergySolution, f64), f64), ChtError> {
                    super::poll(gate)?;
                    for (c, ((value, old), proposed)) in trial.iter_mut()
                        .zip(&solution.temperature).zip(&next.temperature).enumerate()
                    {
                        if c.is_multiple_of(4096) { super::poll(gate)?; }
                        // Keep the full proposal's bits. Subsequent trials remain
                        // on its segment from the original accepted iterate.
                        *value = if fraction == 1.0 { *proposed } else {
                            fraction.mul_add(proposed - old, *old)
                        };
                    }
                    let (candidate, residual) = evaluate(&trial)?;
                    Ok(((candidate, fraction), residual))
                };
            let mono = nonlinear::backtrack(
                endpoint_residual, config.tolerance, &mut evaluate_fraction,
            )?;
            let mono_stalled = match &mono {
                None => true,
                Some(((_, fraction), residual)) => *residual > config.tolerance && *fraction < 1e-4,
            };
            let accepted = if mono_stalled {
                let reference = recent_residuals[..recent_count]
                    .iter()
                    .copied()
                    .fold(endpoint_residual, f64::max);
                if reference > endpoint_residual {
                    let mono_fraction = mono.as_ref().map_or(0.0, |((_, f), _)| *f);
                    match nonlinear::backtrack(
                        reference, config.tolerance, &mut evaluate_fraction,
                    )? {
                        Some(gll) if mono.is_none() || gll.0.1 > mono_fraction => Some(gll),
                        _ => mono,
                    }
                } else {
                    mono
                }
            } else {
                mono
            };
            if let Some(((accepted, _), residual)) = accepted {
                solution = accepted;
                endpoint_residual = residual;
                recent_residuals[recent_cursor % NONMONOTONE_WINDOW] = residual;
                recent_cursor += 1;
                recent_count = recent_count.max(recent_cursor.min(NONMONOTONE_WINDOW));
                continue;
            }
        }
        // A loose inner solve can return the unchanged warm start while a
        // local heat defect remains. Tighten only its algebraic tolerance;
        // the original physical gate and Krylov budget are never widened.
        // An inner solve above its tolerance was accepted at its rounding
        // floor (`krylov`). Stop as a Krylov
        // refusal would: the next round re-solves this same system from the
        // same start. The iterate is unchanged, so the refusal below reports
        // its endpoint residual.
        if next.report.relative_residual > linear_config.tolerance {
            break;
        }
        let tighter = 0.1 * linear_config.tolerance;
        if tighter == 0.0 { break; }
        linear_config.tolerance = tighter;
    }
    // The final funded update may have reached the physical endpoint.
    if endpoint_residual <= config.tolerance {
        super::poll(gate)?;
        solution.report.iterations = iterations;
        return Ok(solution);
    }
    Err(ChtError::SolverNotConverged {
        system: "energy conductivity",
        iterations: 200,
        relative_residual: endpoint_residual,
        tolerance: config.tolerance,
    })
}

/// One linear energy solve; `nonlinear` carries the point-conductivity
/// temperature epoch and optional warm/interface/reconstruction temperature.
/// The initial seed freezes its point values; later passes borrow one field
/// for both epochs without a separate per-cell conductivity-factor buffer.
#[allow(clippy::too_many_arguments)]
fn solve_energy_once(
    domain: &VoxelDomain,
    fluid: &FluidProperties,
    solids: &[SolidMaterial],
    flow: &FlowField,
    setup: &ThermalSetup,
    config: &EnergyConfig,
    step: Option<&PseudoStep<'_>>,
    nonlinear: Option<(&[f64], Option<&[f64]>)>,
    gate: &CancelGate,
) -> Result<EnergySolution, ChtError> {
    solve_energy_field(domain, fluid, solids, flow, setup, config, step, nonlinear, None, None, false, gate)
}

/// Shared assembly/solve/accounting kernel. An explicit field replaces only
/// molecular conductivity, never material indices, contacts, or heat sources.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn solve_energy_field(
    domain: &VoxelDomain,
    fluid: &FluidProperties,
    solids: &[SolidMaterial],
    flow: &FlowField,
    setup: &ThermalSetup,
    config: &EnergyConfig,
    step: Option<&PseudoStep<'_>>,
    nonlinear: Option<(&[f64], Option<&[f64]>)>,
    molecular_conductivity: Option<&[[f64; 3]]>,
    enthalpy: Option<AdvectiveEnthalpyField<'_>>,
    evaluate_only: bool,
    gate: &CancelGate,
) -> Result<EnergySolution, ChtError> {
    if config.scheme == ConvectionScheme::EnthalpyMinmod && enthalpy.is_none() {
        return constant_cp::solve(
            domain, fluid, solids, flow, setup, config, step, nonlinear,
            molecular_conductivity, evaluate_only, gate,
        );
    }
    solve_energy_field_once(
        domain, fluid, solids, flow, setup, config, step, nonlinear,
        molecular_conductivity, enthalpy, evaluate_only, gate,
    )
}

/// One frozen reconstruction, with the original assembly and heat accounting.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn solve_energy_field_once(
    domain: &VoxelDomain,
    fluid: &FluidProperties,
    solids: &[SolidMaterial],
    flow: &FlowField,
    setup: &ThermalSetup,
    config: &EnergyConfig,
    step: Option<&PseudoStep<'_>>,
    nonlinear: Option<(&[f64], Option<&[f64]>)>,
    molecular_conductivity: Option<&[[f64; 3]]>,
    enthalpy: Option<AdvectiveEnthalpyField<'_>>,
    evaluate_only: bool,
    gate: &CancelGate,
) -> Result<EnergySolution, ChtError> {
    solve_energy_field_kernel(
        domain, fluid, solids, flow, setup, config, step, nonlinear,
        molecular_conductivity, enthalpy, evaluate_only, None, gate,
    )
}

/// The original assembly and accounting, optionally retaining the maximum of
/// algebraic and local physical residuals for a nonlinear line-search probe.
/// Probe mode changes no input validation, flux law, source or storage epoch.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn solve_energy_field_kernel(
    domain: &VoxelDomain,
    fluid: &FluidProperties,
    solids: &[SolidMaterial],
    flow: &FlowField,
    setup: &ThermalSetup,
    config: &EnergyConfig,
    step: Option<&PseudoStep<'_>>,
    nonlinear: Option<(&[f64], Option<&[f64]>)>,
    molecular_conductivity: Option<&[[f64; 3]]>,
    enthalpy: Option<AdvectiveEnthalpyField<'_>>,
    evaluate_only: bool,
    residual_probe: Option<&mut f64>,
    gate: &CancelGate,
) -> Result<EnergySolution, ChtError> {
    debug_assert!(residual_probe.is_none() || evaluate_only);
    fluid.validate()?;
    if let Some(field) = enthalpy { field.validate(domain, flow, setup, config, gate)?; }
    for solid in solids {
        solid.validate_heat_capacity_ownership()?;
        finite_positive("solid.conductivity_w_m_k", solid.conductivity_w_m_k)?;
        for k in solid.axis_conductivity() {
            finite_positive("solid.orthotropic_w_m_k", k)?;
        }
    }
    let compact_owner = compact_owners(domain, &setup.compact_components, gate)?;
    // Steady temperatures need not lie in a transient storage span, but
    // competing or unknown storage owners are always invalid.
    let _ = bindings(setup, gate)?;
    if molecular_conductivity.is_some() {
        // Collapsed aliases have no bulk law. Their material slots need not
        // appear in the source table; every ordinary solid still must.
        check_ordinary_materials(domain, solids.len(), &compact_owner, gate)?;
    } else {
        domain.check_materials(solids.len())?;
    }
    if flow.dims() != domain.dims() {
        return Err(ChtError::InvalidDomain {
            reason: format!(
                "flow field {:?} does not match domain {:?}",
                flow.dims(),
                domain.dims()
            ),
        });
    }
    // This owner has conducting solids, not material-bearing internal gas
    // reservoirs. A pressure projection may explicitly open such an inactive
    // face, but ordinary thermal assembly must never advect through it.
    for c in 0..domain.cell_count() {
        if c.is_multiple_of(256) {
            super::poll(gate)?;
        }
        for f in [1usize, 3, 5] {
            if let Some(n) = domain.neighbor(c, f)
                && (!domain.is_fluid(c) || !domain.is_fluid(n))
                && flow.outward(domain, c, f) != 0.0
            {
                return Err(ChtError::InvalidInput {
                    field: "thermal.blocked_face_flux",
                    reason: "ordinary conjugate heat transport cannot cross an internal solid face"
                        .into(),
                });
            }
        }
    }
    finite_positive("energy.tolerance", config.tolerance)?;
    let cells = domain.cell_count();
    if !(setup.power_w.is_empty() || setup.power_w.len() == cells) {
        return Err(ChtError::InvalidInput {
            field: "thermal.power_w",
            reason: format!("expected 0 or {cells} entries, got {}", setup.power_w.len()),
        });
    }
    for &p in &setup.power_w {
        finite("thermal.power_w", p)?;
    }
    let mut fixed = vec![None; cells];
    for &(c, t) in &setup.fixed_temperature {
        finite_positive("thermal.fixed_temperature", t)?;
        if c >= cells {
            return Err(ChtError::InvalidInput {
                field: "thermal.fixed_temperature",
                reason: format!("cell {c} outside the {cells}-cell domain"),
            });
        }
        fixed[c] = Some(t);
    }
    for (face, rule) in Face3::ALL.into_iter().zip(setup.faces) {
        match rule {
            ThermalFace::Adiabatic => {}
            ThermalFace::Temperature(t) => finite_positive("thermal.face.temperature", t)?,
            ThermalFace::HeatFlux(q) => finite("thermal.face.heat_flux", q)?,
            ThermalFace::Convective { h, ambient } => {
                finite_positive("thermal.face.h", h)?;
                finite_positive("thermal.face.ambient", ambient)?;
            }
            ThermalFace::Inflow { temperature } => finite_positive("thermal.face.inflow", temperature)?,
            ThermalFace::Outflow {
                backflow_temperature,
            } => {
                finite_positive("thermal.face.backflow", backflow_temperature)?;
            }
        }
        if !rule.is_open() {
            let f = face as usize;
            let mut net = 0.0;
            let mut crossed = false;
            for c in 0..cells {
                if domain.neighbor(c, f).is_none() {
                    let q = flow.outward(domain, c, f);
                    crossed |= q != 0.0;
                    net += q;
                }
            }
            if crossed {
                return Err(ChtError::FlowThroughClosedFace {
                    face,
                    net_flux_m3_s: net,
                });
            }
        }
    }
    if !setup.eddy_conductivity_w_m_k.is_empty() {
        if setup.eddy_conductivity_w_m_k.len() != cells {
            return Err(ChtError::InvalidInput {
                field: "thermal.eddy_conductivity_w_m_k",
                reason: format!(
                    "expected {cells} entries, got {}",
                    setup.eddy_conductivity_w_m_k.len()
                ),
            });
        }
        for &k in &setup.eddy_conductivity_w_m_k {
            finite("thermal.eddy_conductivity_w_m_k", k)?;
            if k < 0.0 {
                return Err(ChtError::InvalidInput {
                    field: "thermal.eddy_conductivity_w_m_k",
                    reason: "must be non-negative".into(),
                });
            }
        }
    }
    let eddy = |c: usize| setup.eddy_conductivity_w_m_k.get(c).copied().unwrap_or(0.0);
    let k: Vec<[f64; 3]> = if let Some(field) = molecular_conductivity {
        // Admission is performed by the public field entry point. Keep the
        // existing fluid eddy contribution separate and add it exactly once.
        let mut resolved = field.to_vec();
        for (c, axes) in resolved.iter_mut().enumerate() {
            if domain.is_fluid(c) {
                for axis in axes {
                    *axis += eddy(c);
                    finite_positive("thermal.total_conductivity", *axis)?;
                }
            }
        }
        resolved
    } else {
        (0..cells)
            .map(|c| match domain.voxel_at(c) {
                Voxel::Fluid => [fluid.conductivity_w_m_k + eddy(c); 3],
                Voxel::Solid(m) => {
                    let solid = &solids[usize::from(m)];
                    nonlinear.map_or_else(
                        || solid.axis_conductivity(),
                        |(temperature, _)| solid.axis_conductivity_at(temperature[c]),
                    )
                }
            })
            .collect()
    };
    let wall_k = if setup.eddy_wall_treatment == EddyWallTreatment::Molecular
        && !setup.eddy_conductivity_w_m_k.is_empty()
    {
        let mut molecular = k.clone();
        for (cell, axes) in molecular.iter_mut().enumerate() {
            if cell.is_multiple_of(256) { super::poll(gate)?; }
            if domain.is_fluid(cell) {
                *axes = molecular_conductivity.map_or(
                    [fluid.conductivity_w_m_k; 3], |field| field[cell],
                );
            }
        }
        molecular
    } else {
        Vec::new()
    };
    let mut contacts = Vec::with_capacity(setup.contacts.len());
    for contact in &setup.contacts {
        let (a, b) = contact.materials;
        if a == b || usize::from(a.max(b)) >= solids.len() {
            return Err(ChtError::InvalidInput {
                field: "thermal.contacts",
                reason: format!(
                    "contact between materials {a} and {b} needs two distinct declared solids"
                ),
            });
        }
        finite(
            "thermal.contacts.resistance_m2_k_w",
            contact.resistance_m2_k_w,
        )?;
        if contact.resistance_m2_k_w < 0.0 {
            return Err(ChtError::InvalidInput {
                field: "thermal.contacts.resistance_m2_k_w",
                reason: "must be non-negative".into(),
            });
        }
        contacts.push(((a.min(b), a.max(b)), contact.resistance_m2_k_w));
    }
    let warm_temperature = nonlinear.and_then(|(_, temperature)| temperature);
    // A reconstruction/Krylov iterate must not replace an explicitly resolved
    // molecular field by the solid table's reference conductivity at walls.
    let conductivity_temperature = if molecular_conductivity.is_some() {
        None
    } else {
        warm_temperature
    };
    let face_contacts = face_contact::prepare(domain, flow, setup, &compact_owner, gate)?;
    let compact_k = if wall_k.is_empty() { &k } else { &wall_k };
    let compact = Compact::new(domain, solids, compact_k, setup, conductivity_temperature,
        compact_owner, &face_contacts, gate)?;
    let convection_offsets = if config.scheme == ConvectionScheme::EnthalpyMinmod {
        Some(match enthalpy {
            Some(field) => field.limited_offsets(domain, gate)?,
            None => {
                let temperature = warm_temperature.ok_or_else(|| {
                    ChtError::InvalidInput {
                        field: "energy.convection_reconstruction",
                        reason: "native limited transport needs a complete temperature iterate".into(),
                    }
                })?;
                if temperature.len() != domain.cell_count() {
                    return Err(ChtError::InvalidInput {
                        field: "energy.convection_reconstruction",
                        reason: "temperature iterate must match the domain".into(),
                    });
                }
                enthalpy_field::limited_offsets_from(domain, gate, |cell| {
                    domain.is_fluid(cell).then_some(temperature[cell])
                })?
            }
        })
    } else {
        None
    };
    // The reference follows any shift of the caller's arbitrary enthalpy zero.
    // The same constant is used on every donor and inlet/backflow reservoir,
    // including disconnected fluid components. No flow or material is changed.
    let enthalpy_reference_j_kg = enthalpy.map_or(0.0, |field| {
        field
            .cells
            .iter()
            .flatten()
            .next()
            .map_or(0.0, |h| h.enthalpy_j_kg)
    });
    let ctx = Context {
        domain,
        flow,
        solids,
        conductivity_temperature,
        faces: setup.faces,
        k,
        wall_k,
        contacts,
        face_contacts,
        rho_c: fluid.volumetric_heat_capacity(),
        density: fluid.density_kg_m3,
        enthalpy,
        enthalpy_reference_j_kg,
        convection_offsets,
        scheme: config.scheme,
    };
    // Validate the actual native or frozen face law, not a different
    // centre-conductivity approximation during nonlinear Picard passes.
    for (index, &(a, b)) in ctx.face_contacts.keys().enumerate() {
        if index.is_multiple_of(256) { super::poll(gate)?; }
        // Compact::new already admitted the actual package/outside law.
        // Its collapsed alias has no ordinary material half cell to query.
        if compact.owner(a).is_some() || compact.owner(b).is_some() { continue; }
        let face = (0..6).find(|&f| domain.neighbor(a, f) == Some(b))
            .expect("admitted contact face");
        if !ctx.diffusive_conductance(a, b, face / 2).is_finite() {
            return Err(ChtError::InvalidInput {
                field: "thermal.face_contacts",
                reason: format!("contact {index}: total face conductance is unrepresentable"),
            });
        }
    }
    let source = |c: usize| {
        if setup.power_w.is_empty() {
            0.0
        } else {
            setup.power_w[c]
        }
    };
    // Keep every constitutive/material evaluation in physical Kelvin. Only
    // the linear unknown is shifted, and its reference is selected from held
    // problem/history data so nonlinear line-search residuals share a scale.
    let temperature_reference = setup.faces.iter().find_map(|rule| match *rule {
        ThermalFace::Inflow { temperature } => Some(temperature),
        ThermalFace::Temperature(t) => Some(t),
        ThermalFace::Convective { ambient, .. } => Some(ambient),
        _ => None,
    })
        .or_else(|| setup.fixed_temperature.first().map(|&(_, t)| t))
        .or_else(|| setup.cell_sinks.iter().find(|sink| sink.conductance_w_k > 0.0)
            .map(|sink| sink.temperature_k))
        .or_else(|| step.and_then(|step| step.previous.first().copied()))
        .or_else(|| setup.faces.iter().find_map(|rule| match *rule {
            ThermalFace::Outflow { backflow_temperature } => Some(backflow_temperature),
            _ => None,
        }))
        .unwrap_or(0.0);
    finite("thermal.temperature_reference_k", temperature_reference)?;
    let parts = setup.compact_components.len();
    let unknowns = cells + parts;
    if let Some(step) = step
        && !step.junction_coefficient_w_k.is_empty()
        && step.junction_coefficient_w_k.len() != parts
    {
        return Err(ChtError::InvalidInput {
            field: "thermal.storage.junction_coefficient_w_k",
            reason: "needs one physical storage coefficient per compact junction".into(),
        });
    }

    let mut coo = Coo::new(unknowns, unknowns);
    let mut b = vec![0.0f64; unknowns];
    let mut max_cell_peclet = 0.0f64;
    // The box grid is face-connected, so one anchor anywhere makes the
    // operator nonsingular; without one the problem is pure Neumann.
    let mut anchored = !setup.fixed_temperature.is_empty();
    // Sinks per cell, validated once.
    let mut sinks: Vec<(f64, f64)> = vec![(0.0, 0.0); cells];
    for sink in &setup.cell_sinks {
        if sink.cell >= cells {
            return Err(ChtError::InvalidInput {
                field: "thermal.cell_sinks",
                reason: format!("cell {} is outside the domain", sink.cell),
            });
        }
        finite("thermal.cell_sinks.conductance_w_k", sink.conductance_w_k)?;
        finite_positive("thermal.cell_sinks.temperature_k", sink.temperature_k)?;
        if sink.conductance_w_k < 0.0 {
            return Err(ChtError::InvalidInput {
                field: "thermal.cell_sinks.conductance_w_k",
                reason: "must be non-negative".into(),
            });
        }
        let slot = &mut sinks[sink.cell];
        slot.0 += sink.conductance_w_k;
        slot.1 = sink.conductance_w_k.mul_add(
            sink.temperature_k - temperature_reference, slot.1,
        );
        anchored |= sink.conductance_w_k > 0.0;
    }
    for c in 0..cells {
        if c.is_multiple_of(4096) {
            super::poll(gate)?;
        }
        if let Some(j) = compact.owner(c) {
            // Collapsed component cell: it reports its junction temperature.
            coo.push(c, c, 1.0);
            coo.push(c, cells + j, -1.0);
            continue;
        }
        if let Some(t) = fixed[c] {
            coo.push(c, c, 1.0);
            b[c] = t - temperature_reference;
            continue;
        }
        let (mut diag, mut rhs) = match step {
            Some(step) => {
                let coefficient = step.coefficient_w_k[c];
                finite_positive("thermal.storage.coefficient_w_k", coefficient)?;
                finite("thermal.storage.previous_k", step.previous[c])?;
                // Physical storage fixes the absolute temperature even when
                // every boundary is insulated or supplies only a heat flux.
                anchored = true;
                (coefficient, coefficient.mul_add(
                    step.previous[c] - temperature_reference, source(c),
                ))
            }
            None => (0.0, source(c)),
        };
        // Cell sinks: G (T - T_sink) leaves the cell.
        diag += sinks[c].0;
        rhs += sinks[c].1;
        // Junction resistors reaching this cell.
        for &(j, g) in compact.links_of(c) {
            diag += g;
            coo.push(c, cells + j, -g);
        }
        for f in 0..6 {
            if compact.toward_component(c, f) {
                continue;
            }
            let term = ctx.checked_centered_term(c, f, temperature_reference)?;
            diag += term.diag;
            rhs += term.rhs;
            anchored |= term.off.is_none() && term.diag > 0.0;
            if let Some((n, a)) = term.off {
                coo.push(c, n, -a);
                if domain.is_fluid(c) && domain.is_fluid(n) {
                    // Use the same two half-cell resistances as the flux,
                    // including graded widths and heterogeneous fluid k.
                    let axis = f / 2;
                    let d = ctx.diffusive_conductance(c, n, axis);
                    let q = flow.outward(domain, c, f);
                    let rho_c = ctx.enthalpy.map_or(ctx.rho_c, |field| {
                        ctx.density * field.cells[if q >= 0.0 { c } else { n }]
                            .expect("admitted fluid donor").heat_capacity_j_kg_k
                    });
                    let flux = rho_c * q;
                    max_cell_peclet = max_cell_peclet.max(flux.abs() / d);
                }
            }
        }
        if ctx.enthalpy.is_none() {
            // Centering native Cp*T advection removes the same datum on all
            // faces. Retain its divergence explicitly; only a conservative
            // flow makes it vanish. Summing facewise Kelvin products here
            // would erase small heat sources before their cancellation.
            rhs = (-(ctx.rho_c * flow.net_outflow(domain, c)))
                .mul_add(temperature_reference, rhs);
        }
        if diag <= 0.0 {
            return Err(ChtError::InvalidInput {
                field: "thermal.faces",
                reason: format!(
                    "cell {c} has no temperature anchor (isolated adiabatic region or inflow-only stencil)"
                ),
            });
        }
        coo.push(c, c, diag);
        b[c] = rhs;
    }
    for (j, part) in setup.compact_components.iter().enumerate() {
        let row = cells + j;
        let (mut diag, rhs) = match step {
            Some(step) if !step.junction_coefficient_w_k.is_empty() => {
                let coefficient = step.junction_coefficient_w_k[j];
                finite_positive("thermal.storage.junction_coefficient_w_k", coefficient)?;
                let previous = step.previous[domain.index(part.lo[0], part.lo[1], part.lo[2])];
                let rhs = coefficient.mul_add(previous - temperature_reference, part.power_w);
                finite("thermal.storage.junction_rhs_w", rhs)?;
                anchored = true;
                (coefficient, rhs)
            }
            _ => (0.0, part.power_w),
        };
        for &(n, g, _) in &compact.links[j] {
            diag += g;
            coo.push(row, n, -g);
        }
        coo.push(row, row, diag);
        b[row] = rhs;
    }
    if !anchored {
        return Err(ChtError::InvalidInput {
            field: "thermal.faces",
            reason: "no temperature anchor: declare a Temperature, Convective, Inflow or flowing Outflow face, or a fixed cell".into(),
        });
    }
    let a = scale_rows(&coo, &mut b);
    let nonzeros = a.nnz();
    let warm = nonlinear.and_then(|(_, warm)| warm);
    let mut temperature = match (warm, step) {
        (Some(previous), _) => {
            let mut start: Vec<_> = previous.iter().map(|t| t - temperature_reference).collect();
            start.extend(
                setup
                    .compact_components
                    .iter()
                    .map(|part| previous[domain.index(part.lo[0], part.lo[1], part.lo[2])]
                        - temperature_reference),
            );
            start
        }
        (None, Some(step)) => {
            let mut warm: Vec<_> = step.previous.iter().map(|t| t - temperature_reference).collect();
            warm.extend(
                setup
                    .compact_components
                    .iter()
                    .map(|part| step.previous[domain.index(part.lo[0], part.lo[1], part.lo[2])]
                        - temperature_reference),
            );
            warm
        }
        (None, None) => vec![0.0; unknowns],
    };
    let outcome = if evaluate_only {
        let (residual, scale) = residual_norms(&a, &b, &temperature);
        finite("thermal.endpoint_residual_k", residual)?;
        finite("thermal.endpoint_load_k", scale)?;
        // A representable Kelvin endpoint has already rounded theta+T_ref;
        // subtraction into this coordinate can round once more. Propagate
        // those componentwise uncertainties through the ACTUAL scaled rows.
        // This is an absolute arithmetic floor, not a Kelvin-sized residual
        // denominator that can conceal a physically representable heat load.
        let mut roundoff = 0.0_f64;
        for row in 0..unknowns {
            if row.is_multiple_of(4096) { super::poll(gate)?; }
            let (columns, values) = a.row(row);
            let bound: f64 = columns.iter().zip(values).map(|(&column, coefficient)| {
                let kelvin = warm.map_or(temperature[column] + temperature_reference, |candidate| {
                    if column < cells { candidate[column] } else {
                        let part = &setup.compact_components[column - cells];
                        candidate[domain.index(part.lo[0], part.lo[1], part.lo[2])]
                    }
                });
                coefficient.abs() * (f64::EPSILON * kelvin.abs()
                    + f64::EPSILON * temperature[column].abs())
            }).sum();
            roundoff = roundoff.hypot(bound);
        }
        finite("thermal.endpoint_roundoff_k", roundoff)?;
        let residual = (residual - roundoff).max(0.0);
        let relative_residual = if scale > 0.0 { residual / scale } else { residual };
        if !relative_residual.is_finite()
            || (residual_probe.is_none() && relative_residual > config.tolerance)
        {
            return Err(ChtError::SolverNotConverged {
                system: "energy conductivity endpoint", iterations: 0,
                relative_residual, tolerance: config.tolerance,
            });
        }
        KrylovOutcome { iterations: 0, relative_residual }
    } else {
        bicgstab_ilu0(
            "energy", &a, &b, &mut temperature, config.tolerance,
            config.max_iterations, gate,
        )?
    };

    // Publish only physical temperatures. An unchanged endpoint probe keeps
    // the caller's exact bits rather than subtracting and readding the datum.
    if evaluate_only && let Some(previous) = warm {
        temperature[..cells].copy_from_slice(previous);
        for (j, part) in setup.compact_components.iter().enumerate() {
            temperature[cells + j] = previous[domain.index(part.lo[0], part.lo[1], part.lo[2])];
        }
    } else {
        for value in &mut temperature {
            *value += temperature_reference;
            finite("thermal.temperature_k", *value)?;
        }
    }

    // Independent accounting from boundary and fixed-cell fluxes.
    let (mut source_w, mut fixed_w, mut out_w, mut adv_w, mut scale) = (0.0, 0.0, 0.0, 0.0, 0.0f64);
    let mut sink_w = 0.0f64;
    let mut solid_fluid_links = Vec::new();
    let mut solid_storage_heat = Vec::new();
    let audit_solid_storage = step.is_some() && solids.iter().any(|material|
        material.volumetric_heat_capacity_table_j_m3_k.is_some());
    let mut local_heat_residual = 0.0f64;
    for c in 0..cells {
        if c.is_multiple_of(4096) { super::poll(gate)?; }
        // Collapsed cells have no ordinary face, source or sink equations.
        // Their junction power and stored links own all component exchange.
        if compact.owner(c).is_some() {
            continue;
        }
        if !domain.is_fluid(c) {
            for f in 0..6 {
                if let Some(n) = domain.neighbor(c, f) && domain.is_fluid(n) {
                    let term = ctx.checked_centered_term(c, f, temperature[c])?;
                    let (_, g) = term.off.expect("interior solid/fluid face");
                    solid_fluid_links.push((c, n, g));
                }
            }
        }
        let sink = sinks[c].0.mul_add(temperature[c] - temperature_reference, -sinks[c].1);
        let tabulated_storage = audit_solid_storage && match domain.voxel_at(c) {
            Voxel::Solid(material) => solids[usize::from(material)]
                .volumetric_heat_capacity_table_j_m3_k.is_some(),
            Voxel::Fluid => false,
        };
        if (evaluate_only || tabulated_storage) && fixed[c].is_none() {
            let mut residual = sink - source(c);
            let mut throughput = sink.abs() + source(c).abs();
            let mut arithmetic = (sinks[c].0 * temperature[c]).abs()
                + sinks[c].1.abs() + source(c).abs();
            for f in 0..6 {
                if compact.toward_component(c, f) { continue; }
                let term = ctx.checked_centered_term(c, f, temperature[c])?;
                let heat = ctx.outward_heat(&term, c, f, &temperature)?;
                residual += heat;
                throughput += heat.abs();
                arithmetic += (term.diag * temperature[c]).abs() + term.rhs.abs()
                    + term.off.map_or(0.0, |(n, g)| (g * temperature[n]).abs());
            }
            for &(j, g) in compact.links_of(c) {
                let heat = g * (temperature[c] - temperature[cells + j]);
                residual += heat;
                throughput += heat.abs();
                arithmetic += g * (temperature[c].abs() + temperature[cells + j].abs());
            }
            if tabulated_storage {
                solid_storage_heat.push(SolidStorageHeat {
                    cell: c, net_heat_w: -residual,
                    absolute_heat_w: throughput, arithmetic_w: arithmetic,
                    applied_storage_w: step.map_or(0.0, |step|
                        step.coefficient_w_k[c] * (temperature[c] - step.previous[c])),
                });
            }
            if evaluate_only {
                if let Some(step) = step {
                    let coefficient = step.coefficient_w_k[c];
                    let storage = coefficient * (temperature[c] - step.previous[c]);
                    residual += storage;
                    throughput += storage.abs();
                    arithmetic += coefficient * (temperature[c].abs() + step.previous[c].abs());
                }
                local_heat_residual = local_heat_residual.max(
                    heat_residual_ratio(residual, throughput, arithmetic, compact.links_of(c).len())?,
                );
            }
        } else if tabulated_storage {
            solid_storage_heat.push(SolidStorageHeat {
                cell: c, net_heat_w: 0.0, absolute_heat_w: 0.0, arithmetic_w: 0.0,
                applied_storage_w: step.map_or(0.0, |step|
                    step.coefficient_w_k[c] * (temperature[c] - step.previous[c])),
            });
        }
        sink_w += sink;
        scale += sink.abs();
        if fixed[c].is_some() {
            // A fixed cell also feeds its own sinks and junction links.
            fixed_w += sink;
            for f in 0..6 {
                if compact.toward_component(c, f) {
                    continue;
                }
                let term = ctx.checked_centered_term(c, f, temperature[c])?;
                fixed_w += ctx.outward_heat(&term, c, f, &temperature)?;
            }
            for &(j, g) in compact.links_of(c) {
                fixed_w += g * (temperature[c] - temperature[cells + j]);
            }
        } else {
            source_w += source(c);
            scale += source(c).abs();
        }
        for f in 0..6 {
            if domain.neighbor(c, f).is_some() {
                continue;
            }
            let term = ctx.checked_centered_term(c, f, temperature[c])?;
            let advective = match term.advective {
                Advective::None => 0.0,
                Advective::OwnCell(q) => q * temperature[c],
                Advective::Affine { mass_flow_kg_s, enthalpy } =>
                    mass_flow_kg_s * enthalpy.at_temperature(temperature[c]),
                Advective::Fixed(j) => j,
            };
            let j = ctx.outward_heat(&term, c, f, &temperature)?;
            if fixed[c].is_none() {
                out_w += j;
            } else {
                // The fixed cell's boundary flux is part of its own
                // injection; only its interior share entered the domain.
                fixed_w -= j;
            }
            scale += j.abs();
            adv_w += advective;
        }
    }
    for part in &setup.compact_components {
        source_w += part.power_w;
        scale += part.power_w.abs();
    }
    if evaluate_only {
        for (j, part) in setup.compact_components.iter().enumerate() {
            super::poll(gate)?;
            let t = temperature[cells + j];
            let mut residual = -part.power_w;
            let mut throughput = part.power_w.abs();
            let mut arithmetic = throughput;
            for &(n, g, _) in &compact.links[j] {
                let heat = g * (t - temperature[n]);
                residual += heat;
                throughput += heat.abs();
                arithmetic += g * (t.abs() + temperature[n].abs());
            }
            if let Some(step) = step && !step.junction_coefficient_w_k.is_empty() {
                let coefficient = step.junction_coefficient_w_k[j];
                let old = step.previous[domain.index(part.lo[0], part.lo[1], part.lo[2])];
                let storage = coefficient * (t - old);
                residual += storage;
                throughput += storage.abs();
                arithmetic += coefficient * (t.abs() + old.abs());
            }
            local_heat_residual = local_heat_residual.max(
                heat_residual_ratio(residual, throughput, arithmetic, compact.links[j].len())?,
            );
        }
        if let Some(probe) = residual_probe {
            *probe = outcome.relative_residual.max(local_heat_residual);
        } else if local_heat_residual > config.tolerance {
            return Err(ChtError::SolverNotConverged {
                system: "energy conductivity heat", iterations: 0,
                relative_residual: local_heat_residual, tolerance: config.tolerance,
            });
        }
    }
    scale += fixed_w.abs();
    let residual_w = source_w + fixed_w - out_w - sink_w;
    let balance = EnergyBalance {
        source_w,
        fixed_cell_injection_w: fixed_w,
        boundary_outflow_w: out_w,
        advective_outflow_w: adv_w,
        sink_outflow_w: sink_w,
        residual_w,
        relative_residual: if scale > 0.0 {
            residual_w.abs() / scale
        } else {
            0.0
        },
    };
    let junctions = setup
        .compact_components
        .iter()
        .enumerate()
        .map(|(j, part)| {
            let t = temperature[cells + j];
            let (mut case_w, mut board_w) = (0.0, 0.0);
            for &(n, g, board) in &compact.links[j] {
                let q = g * (t - temperature[n]);
                if board {
                    board_w += q;
                } else {
                    case_w += q;
                }
            }
            JunctionSolution {
                temperature_k: t,
                case_w,
                board_w,
                cells: (part.lo, part.hi),
                links: compact.links[j].iter().map(|&(n, g, _)| (n, g)).collect(),
            }
        })
        .collect();
    // Aliases are a representation of the same state, not extra thermal
    // degrees of freedom. Copy exactly so a returned state can restart a
    // physical march without accumulating identity-row solver roundoff.
    let mut copied = 0usize;
    for (j, part) in setup.compact_components.iter().enumerate() {
        let junction = temperature[cells + j];
        for z in part.lo[2]..part.hi[2] {
            for y in part.lo[1]..part.hi[1] {
                for x in part.lo[0]..part.hi[0] {
                    if copied.is_multiple_of(4096) { super::poll(gate)?; }
                    copied += 1;
                    temperature[domain.index(x, y, z)] = junction;
                }
            }
        }
    }
    temperature.truncate(cells);
    let report = EnergyReport {
        unknowns,
        nonzeros,
        iterations: outcome.iterations,
        relative_residual: outcome.relative_residual,
        max_cell_peclet,
        scheme: config.scheme,
        balance,
    };
    Ok(EnergySolution {
        temperature,
        conductivity: ctx.k,
        molecular_wall_conductivity_w_m_k: ctx.wall_k,
        face_contact_resistance_m2_k_w: ctx.face_contacts,
        source_contact_states: Vec::new(),
        source_contact_iterations: 0,
        solid_fluid_links,
        solid_storage_heat,
        junctions,
        report,
    })
}

/// Cached row-scaled linear operator, ILU(0) preconditioner, and reusable
/// BiCGStab buffers for repeated constant-capacity backward-Euler steps of a
/// [`super::component::VoxelChtDomain`] at a fixed `dt_s`.
pub(super) struct CachedTransientEnergy {
    dt_s: f64,
    a_scaled: fs_sparse::Csr,
    inv_diag: Vec<f64>,
    ilu: fs_sparse::precond::Ilu0,
    storage: Vec<f64>,
    k: Vec<[f64; 3]>,
    wall_k: Vec<[f64; 3]>,
    sinks_buf: Vec<(f64, f64)>,
    b: Vec<f64>,
    x: Vec<f64>,
    krylov: BiCgStabScratch,
}

/// Scalar accounting outputs of one cached transient energy step.
pub(super) struct CachedTransientStepOut {
    pub stored_energy_change_j: f64,
    pub boundary_outflow_j: f64,
    pub closure_j: f64,
    pub advective_outflow_w: f64,
    pub max_temperature_k: f64,
    pub max_solid_temperature_k: f64,
    pub relative_residual: f64,
}

impl CachedTransientEnergy {
    pub(super) fn matches_dt(&self, dt_s: f64) -> bool {
        self.dt_s.to_bits() == dt_s.to_bits()
    }

    /// Build the cached operator and ILU(0) factor for `dt_s`, returning
    /// `Ok(None)` if the configuration requires the general `energy_step` path
    /// (e.g. `EnthalpyMinmod`).
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn build(
        domain: &VoxelDomain,
        fluid: &FluidProperties,
        solids: &[SolidMaterial],
        flow: &FlowField,
        base_setup: &ThermalSetup,
        config: &EnergyConfig,
        capacity_j_k: &[f64],
        base_face: Face3,
        inflow_face: Face3,
        outflow_face: Face3,
        dt_s: f64,
        gate: &CancelGate,
    ) -> Result<Option<Self>, ChtError> {
        if config.scheme == ConvectionScheme::EnthalpyMinmod
            || !base_setup.compact_components.is_empty()
            || !base_setup.fixed_temperature.is_empty()
            || !base_setup.source_face_contacts.is_empty()
            || !base_setup.compact_heat_storage.is_empty()
            || solids.iter().any(|s| {
                s.volumetric_heat_capacity_table_j_m3_k.is_some()
                    || s.has_temperature_dependent_conductivity()
            })
        {
            return Ok(None);
        }
        fluid.validate()?;
        for solid in solids {
            solid.validate_heat_capacity_ownership()?;
            finite_positive("solid.conductivity_w_m_k", solid.conductivity_w_m_k)?;
            for k in solid.axis_conductivity() {
                finite_positive("solid.orthotropic_w_m_k", k)?;
            }
        }
        domain.check_materials(solids.len())?;
        if flow.dims() != domain.dims() {
            return Err(ChtError::InvalidDomain {
                reason: format!(
                    "flow field {:?} does not match domain {:?}",
                    flow.dims(),
                    domain.dims()
                ),
            });
        }
        let cells = domain.cell_count();
        for c in 0..cells {
            if c.is_multiple_of(256) {
                super::poll(gate)?;
            }
            for f in [1usize, 3, 5] {
                if let Some(n) = domain.neighbor(c, f)
                    && (!domain.is_fluid(c) || !domain.is_fluid(n))
                    && flow.outward(domain, c, f) != 0.0
                {
                    return Err(ChtError::InvalidInput {
                        field: "thermal.blocked_face_flux",
                        reason: "ordinary conjugate heat transport cannot cross an internal solid face"
                            .into(),
                    });
                }
            }
        }
        finite_positive("energy.tolerance", config.tolerance)?;
        let mut faces = base_setup.faces;
        faces[base_face as usize] = ThermalFace::Temperature(300.0);
        faces[inflow_face as usize] = ThermalFace::Inflow { temperature: 300.0 };
        faces[outflow_face as usize] = ThermalFace::Outflow {
            backflow_temperature: 300.0,
        };
        for (face, rule) in Face3::ALL.into_iter().zip(faces) {
            match rule {
                ThermalFace::Adiabatic => {}
                ThermalFace::Temperature(t) => finite_positive("thermal.face.temperature", t)?,
                ThermalFace::HeatFlux(q) => finite("thermal.face.heat_flux", q)?,
                ThermalFace::Convective { h, ambient } => {
                    finite_positive("thermal.face.h", h)?;
                    finite_positive("thermal.face.ambient", ambient)?;
                }
                ThermalFace::Inflow { temperature } => {
                    finite_positive("thermal.face.inflow", temperature)?;
                }
                ThermalFace::Outflow {
                    backflow_temperature,
                } => {
                    finite_positive("thermal.face.backflow", backflow_temperature)?;
                }
            }
            if !rule.is_open() {
                let f = face as usize;
                let mut net = 0.0;
                let mut crossed = false;
                for c in 0..cells {
                    if domain.neighbor(c, f).is_none() {
                        let q = flow.outward(domain, c, f);
                        crossed |= q != 0.0;
                        net += q;
                    }
                }
                if crossed {
                    return Err(ChtError::FlowThroughClosedFace {
                        face,
                        net_flux_m3_s: net,
                    });
                }
            }
        }
        if !base_setup.eddy_conductivity_w_m_k.is_empty() {
            if base_setup.eddy_conductivity_w_m_k.len() != cells {
                return Err(ChtError::InvalidInput {
                    field: "thermal.eddy_conductivity_w_m_k",
                    reason: format!(
                        "expected {cells} entries, got {}",
                        base_setup.eddy_conductivity_w_m_k.len()
                    ),
                });
            }
            for &k in &base_setup.eddy_conductivity_w_m_k {
                finite("thermal.eddy_conductivity_w_m_k", k)?;
                if k < 0.0 {
                    return Err(ChtError::InvalidInput {
                        field: "thermal.eddy_conductivity_w_m_k",
                        reason: "must be non-negative".into(),
                    });
                }
            }
        }
        let eddy = |c: usize| {
            base_setup
                .eddy_conductivity_w_m_k
                .get(c)
                .copied()
                .unwrap_or(0.0)
        };
        let k: Vec<[f64; 3]> = (0..cells)
            .map(|c| match domain.voxel_at(c) {
                Voxel::Fluid => [fluid.conductivity_w_m_k + eddy(c); 3],
                Voxel::Solid(m) => solids[usize::from(m)].axis_conductivity(),
            })
            .collect();
        let wall_k = if base_setup.eddy_wall_treatment == EddyWallTreatment::Molecular
            && !base_setup.eddy_conductivity_w_m_k.is_empty()
        {
            let mut molecular = k.clone();
            for (cell, axes) in molecular.iter_mut().enumerate() {
                if cell.is_multiple_of(256) {
                    super::poll(gate)?;
                }
                if domain.is_fluid(cell) {
                    *axes = [fluid.conductivity_w_m_k; 3];
                }
            }
            molecular
        } else {
            Vec::new()
        };
        let mut contacts = Vec::with_capacity(base_setup.contacts.len());
        for contact in &base_setup.contacts {
            let (a, b) = contact.materials;
            if a == b || usize::from(a.max(b)) >= solids.len() {
                return Err(ChtError::InvalidInput {
                    field: "thermal.contacts",
                    reason: format!(
                        "contact between materials {a} and {b} needs two distinct declared solids"
                    ),
                });
            }
            finite(
                "thermal.contacts.resistance_m2_k_w",
                contact.resistance_m2_k_w,
            )?;
            if contact.resistance_m2_k_w < 0.0 {
                return Err(ChtError::InvalidInput {
                    field: "thermal.contacts.resistance_m2_k_w",
                    reason: "must be non-negative".into(),
                });
            }
            contacts.push(((a.min(b), a.max(b)), contact.resistance_m2_k_w));
        }
        let compact_owner = compact_owners(domain, &base_setup.compact_components, gate)?;
        let face_contacts = face_contact::prepare(domain, flow, base_setup, &compact_owner, gate)?;
        let ctx = Context {
            domain,
            flow,
            solids,
            conductivity_temperature: None,
            faces,
            k,
            wall_k,
            contacts,
            face_contacts,
            rho_c: fluid.volumetric_heat_capacity(),
            density: fluid.density_kg_m3,
            enthalpy: None,
            enthalpy_reference_j_kg: 0.0,
            convection_offsets: None,
            scheme: config.scheme,
        };
        for (index, &(a, b)) in ctx.face_contacts.keys().enumerate() {
            if index.is_multiple_of(256) {
                super::poll(gate)?;
            }
            let face = (0..6)
                .find(|&f| domain.neighbor(a, f) == Some(b))
                .expect("admitted contact face");
            if !ctx.diffusive_conductance(a, b, face / 2).is_finite() {
                return Err(ChtError::InvalidInput {
                    field: "thermal.face_contacts",
                    reason: format!("contact {index}: total face conductance is unrepresentable"),
                });
            }
        }
        let storage: Vec<f64> = capacity_j_k.iter().map(|c| c / dt_s).collect();
        let mut sink_g = vec![0.0_f64; cells];
        for sink in &base_setup.cell_sinks {
            if sink.cell >= cells {
                return Err(ChtError::InvalidInput {
                    field: "thermal.cell_sinks",
                    reason: format!("cell {} is outside the domain", sink.cell),
                });
            }
            finite("thermal.cell_sinks.conductance_w_k", sink.conductance_w_k)?;
            finite_positive("thermal.cell_sinks.temperature_k", sink.temperature_k)?;
            if sink.conductance_w_k < 0.0 {
                return Err(ChtError::InvalidInput {
                    field: "thermal.cell_sinks.conductance_w_k",
                    reason: "must be non-negative".into(),
                });
            }
            sink_g[sink.cell] += sink.conductance_w_k;
        }
        let mut coo = Coo::new(cells, cells);
        for c in 0..cells {
            if c.is_multiple_of(4096) {
                super::poll(gate)?;
            }
            let coefficient = storage[c];
            finite_positive("thermal.storage.coefficient_w_k", coefficient)?;
            let mut diag = coefficient + sink_g[c];
            for f in 0..6 {
                let term = ctx.checked_centered_term(c, f, 0.0)?;
                diag += term.diag;
                if let Some((n, a)) = term.off {
                    coo.push(c, n, -a);
                }
            }
            if diag <= 0.0 {
                return Err(ChtError::InvalidInput {
                    field: "thermal.faces",
                    reason: format!(
                        "cell {c} has no temperature anchor (isolated adiabatic region or inflow-only stencil)"
                    ),
                });
            }
            coo.push(c, c, diag);
        }
        let raw_csr = coo.assemble();
        let mut row_ptr = Vec::with_capacity(cells + 1);
        let mut cols = Vec::with_capacity(raw_csr.nnz());
        let mut vals = Vec::with_capacity(raw_csr.nnz());
        let mut inv_diag = Vec::with_capacity(cells);
        row_ptr.push(0);
        for r in 0..cells {
            let (c_row, v_row) = raw_csr.row(r);
            let d = raw_csr.get(r, r);
            let s = if d == 0.0 { 1.0 } else { 1.0 / d };
            inv_diag.push(s);
            cols.extend_from_slice(c_row);
            vals.extend(v_row.iter().map(|x| x * s));
            row_ptr.push(cols.len());
        }
        let a_scaled = fs_sparse::Csr::from_parts(cells, cells, row_ptr, cols, vals);
        let ilu = fs_sparse::precond::ilu0(&a_scaled).map_err(|e| {
            ChtError::PreconditionerBreakdown {
                system: "energy",
                row: e.row,
            }
        })?;
        Ok(Some(Self {
            dt_s,
            a_scaled,
            inv_diag,
            ilu,
            storage,
            k: ctx.k,
            wall_k: ctx.wall_k,
            sinks_buf: vec![(0.0, 0.0); cells],
            b: vec![0.0; cells],
            x: vec![0.0; cells],
            krylov: BiCgStabScratch::with_len(cells),
        }))
    }

    /// Execute one backward-Euler step reusing the cached operator, ILU(0)
    /// factor, and Krylov workspace with zero heap allocations.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn solve_into(
        &mut self,
        domain: &VoxelDomain,
        fluid: &FluidProperties,
        flow: &FlowField,
        base_setup: &ThermalSetup,
        config: &EnergyConfig,
        capacity_j_k: &[f64],
        source_weights: &[f64],
        solids_present: bool,
        base_face: Face3,
        inflow_face: Face3,
        outflow_face: Face3,
        previous: &[f64],
        t_base_k: f64,
        t_inlet_k: f64,
        q_source_w: f64,
        out_temperature: Option<&mut Vec<f64>>,
        gate: &CancelGate,
    ) -> Result<CachedTransientStepOut, ChtError> {
        let cells = domain.cell_count();
        let mut faces = base_setup.faces;
        faces[base_face as usize] = ThermalFace::Temperature(t_base_k);
        faces[inflow_face as usize] = ThermalFace::Inflow {
            temperature: t_inlet_k,
        };
        faces[outflow_face as usize] = ThermalFace::Outflow {
            backflow_temperature: t_inlet_k,
        };
        let temperature_reference = faces
            .iter()
            .find_map(|rule| match *rule {
                ThermalFace::Inflow { temperature } => Some(temperature),
                ThermalFace::Temperature(t) => Some(t),
                ThermalFace::Convective { ambient, .. } => Some(ambient),
                _ => None,
            })
            .or_else(|| {
                base_setup
                    .cell_sinks
                    .iter()
                    .find(|sink| sink.conductance_w_k > 0.0)
                    .map(|sink| sink.temperature_k)
            })
            .or_else(|| previous.first().copied())
            .or_else(|| {
                faces.iter().find_map(|rule| match *rule {
                    ThermalFace::Outflow {
                        backflow_temperature,
                    } => Some(backflow_temperature),
                    _ => None,
                })
            })
            .unwrap_or(0.0);
        finite("thermal.temperature_reference_k", temperature_reference)?;

        let has_sinks = !base_setup.cell_sinks.is_empty();
        if has_sinks {
            self.sinks_buf.fill((0.0, 0.0));
            for sink in &base_setup.cell_sinks {
                let slot = &mut self.sinks_buf[sink.cell];
                slot.0 += sink.conductance_w_k;
                slot.1 = sink
                    .conductance_w_k
                    .mul_add(sink.temperature_k - temperature_reference, slot.1);
            }
        }

        let rho_c = fluid.volumetric_heat_capacity();
        let has_base_power = !base_setup.power_w.is_empty();
        if has_base_power && base_setup.power_w.len() != cells {
            return Err(ChtError::InvalidInput {
                field: "thermal.power_w",
                reason: format!(
                    "expected {cells} entries in base_setup.power_w, got {}",
                    base_setup.power_w.len()
                ),
            });
        }
        let wall_k: &[[f64; 3]] = if self.wall_k.is_empty() {
            &self.k
        } else {
            &self.wall_k
        };
        let scheme = config.scheme;

        let boundary_term = |c: usize, f: usize, reference: f64| -> FaceTerm {
            let axis = f / 2;
            let area = domain.face_area(c, axis);
            let half_c = 0.5 * domain.widths(c)[axis];
            let flux = rho_c * flow.outward(domain, c, f);
            let solid = !domain.is_fluid(c);
            let kc = if faces[f].is_open() {
                self.k[c][axis]
            } else {
                wall_k[c][axis]
            };
            let half = area * kc / half_c;
            match faces[f] {
                ThermalFace::Adiabatic => FaceTerm {
                    diag: 0.0,
                    off: None,
                    rhs: 0.0,
                    advective: Advective::None,
                },
                ThermalFace::Temperature(t) => FaceTerm {
                    diag: half,
                    off: None,
                    rhs: half * (t - reference),
                    advective: Advective::None,
                },
                ThermalFace::HeatFlux(q) => FaceTerm {
                    diag: 0.0,
                    off: None,
                    rhs: q * area,
                    advective: Advective::None,
                },
                ThermalFace::Convective { h, ambient } => {
                    let u = area / (1.0 / h + half_c / kc);
                    FaceTerm {
                        diag: u,
                        off: None,
                        rhs: u * (ambient - reference),
                        advective: Advective::None,
                    }
                }
                ThermalFace::Inflow { .. } | ThermalFace::Outflow { .. } if solid => FaceTerm {
                    diag: 0.0,
                    off: None,
                    rhs: 0.0,
                    advective: Advective::None,
                },
                ThermalFace::Inflow { temperature } => {
                    let (diagonal, a) = scheme.face_coefficients(half, flux);
                    let advective = if flux >= 0.0 {
                        Advective::OwnCell(flux)
                    } else {
                        Advective::Fixed(flux * temperature)
                    };
                    FaceTerm {
                        diag: diagonal,
                        off: None,
                        rhs: a * (temperature - reference),
                        advective,
                    }
                }
                ThermalFace::Outflow {
                    backflow_temperature,
                } => {
                    if flux >= 0.0 {
                        FaceTerm {
                            diag: flux,
                            off: None,
                            rhs: 0.0,
                            advective: Advective::OwnCell(flux),
                        }
                    } else {
                        let j = flux * backflow_temperature;
                        FaceTerm {
                            diag: 0.0,
                            off: None,
                            rhs: -flux * (backflow_temperature - reference),
                            advective: Advective::Fixed(j),
                        }
                    }
                }
            }
        };

        for c in 0..cells {
            if c.is_multiple_of(4096) {
                super::poll(gate)?;
            }
            let src_c = if has_base_power {
                base_setup.power_w[c] + source_weights[c] * q_source_w
            } else if q_source_w != 0.0 {
                source_weights[c] * q_source_w
            } else {
                0.0
            };
            finite("thermal.power_w", src_c)?;
            let prev_c = previous[c];
            finite("thermal.storage.previous_k", prev_c)?;
            let mut rhs = self.storage[c].mul_add(prev_c - temperature_reference, src_c);
            if has_sinks {
                rhs += self.sinks_buf[c].1;
            }
            for f in 0..6 {
                if domain.neighbor(c, f).is_none() {
                    let term = boundary_term(c, f, temperature_reference);
                    if !term.diag.is_finite() || !term.rhs.is_finite() {
                        return Err(ChtError::InvalidInput {
                            field: "thermal.face_coefficients",
                            reason: "face energy coefficients or nonlinear interface are unrepresentable"
                                .into(),
                        });
                    }
                    rhs += term.rhs;
                }
            }
            rhs = (-(rho_c * flow.net_outflow(domain, c))).mul_add(temperature_reference, rhs);
            self.b[c] = rhs * self.inv_diag[c];
            self.x[c] = prev_c - temperature_reference;
        }

        let outcome = bicgstab_ilu0_with_factor_into(
            "energy",
            &self.a_scaled,
            &self.b,
            &mut self.x,
            config.tolerance,
            config.max_iterations,
            gate,
            &self.ilu,
            &mut self.krylov,
        )?;

        for (c, value) in self.x.iter_mut().enumerate() {
            if c.is_multiple_of(4096) {
                super::poll(gate)?;
            }
            *value += temperature_reference;
            finite_positive("thermal.temperature_k", *value)?;
        }

        let (mut source_w, mut out_w, mut adv_w, mut sink_w) = (0.0, 0.0, 0.0, 0.0_f64);
        let mut stored = 0.0_f64;
        let mut max_temperature_k = f64::NEG_INFINITY;
        let mut max_solid_temperature_k = if solids_present {
            f64::NEG_INFINITY
        } else {
            f64::NAN
        };
        for c in 0..cells {
            if c.is_multiple_of(4096) {
                super::poll(gate)?;
            }
            let t_c = self.x[c];
            if t_c > max_temperature_k {
                max_temperature_k = t_c;
            }
            if solids_present && !domain.is_fluid(c) && t_c > max_solid_temperature_k {
                max_solid_temperature_k = t_c;
            }
            stored += capacity_j_k[c] * (t_c - previous[c]);
            if has_sinks {
                sink_w += self.sinks_buf[c]
                    .0
                    .mul_add(t_c - temperature_reference, -self.sinks_buf[c].1);
            }
            let src_c = if has_base_power {
                base_setup.power_w[c] + source_weights[c] * q_source_w
            } else if q_source_w != 0.0 {
                source_weights[c] * q_source_w
            } else {
                0.0
            };
            source_w += src_c;
            for f in 0..6 {
                if domain.neighbor(c, f).is_some() {
                    continue;
                }
                let term = boundary_term(c, f, t_c);
                if !term.diag.is_finite() || !term.rhs.is_finite() {
                    return Err(ChtError::InvalidInput {
                        field: "thermal.face_coefficients",
                        reason: "face energy coefficients or nonlinear interface are unrepresentable"
                            .into(),
                    });
                }
                let advective = match term.advective {
                    Advective::None => 0.0,
                    Advective::OwnCell(q) => q * t_c,
                    Advective::Affine {
                        mass_flow_kg_s,
                        enthalpy,
                    } => mass_flow_kg_s * enthalpy.at_temperature(t_c),
                    Advective::Fixed(j) => j,
                };
                let heat = (rho_c * flow.outward(domain, c, f)).mul_add(t_c, -term.rhs);
                finite("thermal.face_heat_w", heat)?;
                out_w += heat;
                adv_w += advective;
            }
        }
        let dt = self.dt_s;
        let source_j = source_w * dt;
        let boundary_outflow_j = (out_w + sink_w) * dt;
        let closure_j = stored - (source_j - boundary_outflow_j);
        for value in [stored, source_j, boundary_outflow_j, closure_j] {
            finite("transient.energy_record", value)?;
        }
        if let Some(dst) = out_temperature {
            if dst.len() == cells {
                dst.copy_from_slice(&self.x);
            } else {
                dst.clear();
                dst.extend_from_slice(&self.x);
            }
        }
        Ok(CachedTransientStepOut {
            stored_energy_change_j: stored,
            boundary_outflow_j,
            closure_j,
            advective_outflow_w: adv_w,
            max_temperature_k,
            max_solid_temperature_k,
            relative_residual: outcome.relative_residual,
        })
    }

    pub(super) fn temperature(&self) -> &[f64] {
        &self.x
    }
}

/// Local physical heat closure, after allowing only the rounding of the
/// explicitly accumulated products. An unrelated hot cell or opposing residual
/// elsewhere supplies no local allowance. The allowance grows with this row's
/// compact links, in addition to the fixed six-face stencil, sinks and storage.
pub(super) fn heat_residual_ratio(
    residual: f64, throughput: f64, arithmetic: f64, compact_links: usize,
) -> Result<f64, ChtError> {
    if !residual.is_finite() || !throughput.is_finite() || !arithmetic.is_finite() {
        return Err(ChtError::InvalidInput {
            field: "thermal.conductivity_heat_residual",
            reason: "actual endpoint heat or its roundoff scale is unrepresentable".into(),
        });
    }
    let rounding = (64.0 + 8.0 * compact_links as f64) * f64::EPSILON * arithmetic;
    if !rounding.is_finite() {
        return Err(ChtError::InvalidInput {
            field: "thermal.conductivity_heat_residual",
            reason: "actual endpoint roundoff allowance is unrepresentable".into(),
        });
    }
    let excess = (residual.abs() - rounding).max(0.0);
    Ok(if excess == 0.0 { 0.0 } else if throughput > 0.0 {
        excess / throughput
    } else { f64::INFINITY })
}

/// Validate bulk material references only where a spatial bulk equation exists.
/// Compact aliases are governed by their authored junction and never query a
/// numerical placeholder material or manufacture a second heat-storage law.
pub(super) fn check_ordinary_materials(
    domain: &VoxelDomain,
    materials: usize,
    owner: &[usize],
    gate: &CancelGate,
) -> Result<(), ChtError> {
    for cell in 0..domain.cell_count() {
        if cell.is_multiple_of(4096) { super::poll(gate)?; }
        if owner.get(cell).is_some_and(|&j| j != usize::MAX) {
            continue;
        }
        if let Voxel::Solid(material) = domain.voxel_at(cell)
            && usize::from(material) >= materials
        {
            return Err(ChtError::UnknownMaterial { cell, material });
        }
    }
    Ok(())
}

/// Shared compact geometry admission for conduction and physical storage.
/// `usize::MAX` denotes an ordinary cell; an empty result means no components.
pub(crate) fn compact_owners(
    domain: &VoxelDomain,
    parts: &[CompactComponent],
    gate: &CancelGate,
) -> Result<Vec<usize>, ChtError> {
    if parts.is_empty() {
        return Ok(Vec::new());
    }
    let n = domain.dims();
    let refuse = |reason: String| ChtError::InvalidInput {
        field: "thermal.compact_components",
        reason,
    };
    let mut owner = vec![usize::MAX; domain.cell_count()];
    let mut visited = 0usize;
    for (i, part) in parts.iter().enumerate() {
        super::poll(gate)?;
        if (0..3).any(|a| part.lo[a] >= part.hi[a] || part.hi[a] > n[a]) {
            return Err(refuse(format!(
                "component {i}: cells {:?}..{:?} must be non-empty within {n:?}",
                part.lo, part.hi
            )));
        }
        finite("thermal.compact_components.power_w", part.power_w)?;
        finite_positive(
            "thermal.compact_components.junction_to_case_k_w",
            part.junction_to_case_k_w,
        )?;
        finite_positive(
            "thermal.compact_components.junction_to_board_k_w",
            part.junction_to_board_k_w,
        )?;
        if let Some(capacity) = part.heat_capacity_j_k {
            finite_positive("thermal.compact_components.heat_capacity_j_k", capacity)?;
        }
        for z in part.lo[2]..part.hi[2] {
            for y in part.lo[1]..part.hi[1] {
                for x in part.lo[0]..part.hi[0] {
                    if visited.is_multiple_of(4096) { super::poll(gate)?; }
                    visited += 1;
                    let c = domain.index(x, y, z);
                    if domain.is_fluid(c) {
                        return Err(refuse(format!(
                            "component {i}: cell ({x}, {y}, {z}) is fluid; the box must be solid"
                        )));
                    }
                    if owner[c] != usize::MAX {
                        return Err(refuse(format!("components {} and {i} overlap", owner[c])));
                    }
                    owner[c] = i;
                }
            }
        }
    }
    Ok(owner)
}

/// Compact components prepared for assembly: the owning component of each
/// cell, each junction's links `(outside cell, conductance, board side)`,
/// and the same links indexed by outside cell.
struct Compact {
    owner: Vec<usize>,
    links: Vec<Vec<(usize, f64, bool)>>,
    by_cell: std::collections::BTreeMap<usize, Vec<(usize, f64)>>,
    dims: [usize; 3],
}

impl Compact {
    #[allow(clippy::too_many_arguments)]
    fn new(
        domain: &VoxelDomain,
        solids: &[SolidMaterial],
        k: &[[f64; 3]],
        setup: &ThermalSetup,
        conductivity_temperature: Option<&[f64]>,
        owner: Vec<usize>,
        face_contacts: &std::collections::BTreeMap<(usize, usize), f64>,
        gate: &CancelGate,
    ) -> Result<Self, ChtError> {
        let parts = &setup.compact_components;
        let n = domain.dims();
        let refuse = |reason: String| ChtError::InvalidInput {
            field: "thermal.compact_components",
            reason,
        };
        let mut links = Vec::with_capacity(parts.len());
        let mut by_cell: std::collections::BTreeMap<usize, Vec<(usize, f64)>> =
            std::collections::BTreeMap::new();
        for (i, part) in parts.iter().enumerate() {
            super::poll(gate)?;
            let board = part.board_face as usize;
            let axis = board / 2;
            let area = part.face_area(domain);
            let mut list = Vec::new();
            for z in part.lo[2]..part.hi[2] {
                for y in part.lo[1]..part.hi[1] {
                    for x in part.lo[0]..part.hi[0] {
                        let c = domain.index(x, y, z);
                        for f in [2 * axis, 2 * axis + 1] {
                            let resistance = if f == board {
                                part.junction_to_board_k_w
                            } else {
                                part.junction_to_case_k_w
                            };
                            match domain.neighbor(c, f) {
                                Some(m) if owner[m] == i => {}
                                Some(m) if owner[m] != usize::MAX => {
                                    return Err(refuse(format!(
                                        "component {i} sits directly on component {}",
                                        owner[m]
                                    )));
                                }
                                None => {
                                    return Err(refuse(format!(
                                        "component {i}: its case or board face lies on the domain boundary"
                                    )));
                                }
                                Some(m) => {
                                    // Package and contact resistances are
                                    // separate physical series legs. The
                                    // collapsed package adds no bulk path.
                                    let contact = face_contacts.get(&(c.min(m), c.max(m)))
                                        .copied().unwrap_or(0.0);
                                    let junction = domain.index(part.lo[0], part.lo[1], part.lo[2]);
                                    let g = compact_link_conductance(domain, solids, k,
                                        conductivity_temperature, m, junction, axis,
                                        resistance * area + contact)
                                        .ok_or_else(|| refuse(format!(
                                            "component {i}: link to cell {m} has unrepresentable conductance"
                                        )))?;
                                    list.push((m, g, f == board));
                                    by_cell.entry(m).or_default().push((i, g));
                                }
                            }
                        }
                    }
                }
            }
            links.push(list);
        }
        if !owner.is_empty() {
            for &(c, _) in &setup.fixed_temperature {
                if owner.get(c).is_some_and(|&o| o != usize::MAX) {
                    return Err(refuse(format!("cell {c} is fixed inside a component")));
                }
            }
            for sink in &setup.cell_sinks {
                if owner.get(sink.cell).is_some_and(|&o| o != usize::MAX) {
                    return Err(refuse(format!(
                        "cell {} carries a sink inside a component",
                        sink.cell
                    )));
                }
            }
            for (c, &p) in setup.power_w.iter().enumerate() {
                if p != 0.0 && owner[c] != usize::MAX {
                    return Err(refuse(format!(
                        "cell {c} carries power inside a component; declare it as the component's power_w"
                    )));
                }
            }
        }
        Ok(Self {
            owner,
            links,
            by_cell,
            dims: n,
        })
    }

    fn owner(&self, c: usize) -> Option<usize> {
        self.owner.get(c).copied().filter(|&o| o != usize::MAX)
    }

    /// Whether face `f` of cell `c` leads into a component cell (those faces
    /// carry no ordinary conduction; the junction links replace them).
    fn toward_component(&self, c: usize, f: usize) -> bool {
        if self.owner.is_empty() {
            return false;
        }
        let mut at = [
            c % self.dims[0],
            (c / self.dims[0]) % self.dims[1],
            c / (self.dims[0] * self.dims[1]),
        ];
        let axis = f / 2;
        if f % 2 == 1 {
            if at[axis] + 1 >= self.dims[axis] {
                return false;
            }
            at[axis] += 1;
        } else {
            if at[axis] == 0 {
                return false;
            }
            at[axis] -= 1;
        }
        let n = (at[2] * self.dims[1] + at[1]) * self.dims[0] + at[0];
        self.owner[n] != usize::MAX
    }

    fn links_of(&self, c: usize) -> &[(usize, f64)] {
        self.by_cell.get(&c).map_or(&[], Vec::as_slice)
    }
}

/// Same analytic bulk/film law for compact assembly and physical source-contact
/// surface recovery. R'' contains the package branch and external contact in
/// series. Its stored junction state is separate from both surface temperatures.
#[allow(clippy::too_many_arguments)]
fn compact_link_conductance(
    domain: &VoxelDomain, solids: &[SolidMaterial], k: &[[f64; 3]],
    temperature: Option<&[f64]>, outside: usize, junction: usize, axis: usize,
    resistance_m2_k_w: f64,
) -> Option<f64> {
    if !resistance_m2_k_w.is_finite() || resistance_m2_k_w <= 0.0 { return None; }
    let area = domain.face_area(outside, axis);
    let half = 0.5 * domain.widths(outside)[axis];
    let mut conductivity = k[outside][axis];
    if let Some(previous) = temperature
        && let Voxel::Solid(material) = domain.voxel_at(outside)
    {
        let solid = &solids[usize::from(material)];
        if solid.has_temperature_dependent_conductivity() {
            conductivity = solid.conductivity_curve(axis).film_mean(
                previous[outside], previous[junction], half, 1.0 / resistance_m2_k_w,
            );
        }
    }
    let g = 1.0 / (resistance_m2_k_w / area + half / (conductivity * area));
    (g.is_finite() && g > 0.0).then_some(g)
}
