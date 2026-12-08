//! Growing-domain thermal transport for resolved material-extrusion schedules.
//!
//! Cells are caller-resolved control volumes, not a slicer or bead-forming law.
//! Each has one uniform specific thermal-storage coordinate and temperature.
//! Internal links exchange the SAME signed joules on their two sides. Birth
//! adds exactly `mass * e_in` in the original law's declared storage basis;
//! previously deposited cells retain their history. Contact and bed areas are
//! removed from the free surface, including for zero-conductance contacts.
//! Geometry is fixed between explicit events; no deformation or remeshing is
//! inferred. Cell, segment, body and material identities survive thermal steps.
//!
//! Forward Euler is subcycled with a declared maximum step and a monotonicity
//! bound `dt <= 0.8 m / (max(dT/de) * sum(outgoing conductance))`. All event
//! times are hit exactly. No future cell conducts heat. A failed/cancelled
//! advance publishes no candidate. Cost is sparse, O(cells + links + events) storage,
//! O((cells + links) log(cells)) per substep; no dense global solve or full
//! history retention. Time and spatial resolution are independent caller
//! choices. This reduced model needs a uniform-cell/Biot justification and
//! independently supplied conductances; it is not a validated print predictor.

use std::collections::BTreeMap;
use std::rc::Rc;

// Keep the std-only kernel testable as a standalone crate as well as a module.
#[path = "deposition/observe.rs"]
mod observe;
pub use observe::{ContactUpdate, DepositionObserver, PowerBalance, collect_source_rates};
pub(crate) use observe::SourcePowers;
#[path = "deposition/coverage.rs"]
mod coverage;
pub use coverage::{ContactPatch, ContactPatchUpdate};

/// Endpoint residuals sharing the existing storage, flux and boundary owner.
#[path = "enthalpy/backward_euler.rs"]
pub mod backward_euler;

/// Conservative enthalpy transport driven by a balanced, prescribed mass flow.
#[path = "enthalpy/advection.rs"]
pub mod advection;

/// Opt-in entropy accounting on the original enthalpy and heat-transfer laws.
#[path = "enthalpy/entropy.rs"]
pub mod entropy;

/// State-dependent spatial link and resolved surface-reservoir conductances.
#[path = "enthalpy/conduction.rs"]
pub mod conduction;

/// Conservative sublimation and deposition on this same thermal timeline.
#[path = "enthalpy/sublimation.rs"]
pub mod sublimation;

/// Conservative liquid evaporation/condensation on this same thermal timeline.
#[path = "enthalpy/evaporation.rs"]
pub mod evaporation;

/// Conservative well-mixed material removal with explicitly replaced geometry.
#[path = "enthalpy/removal.rs"]
pub mod removal;

/// Heat-driven virgin/char decomposition on these same cells and heat links.
#[path = "enthalpy/pyrolysis.rs"]
pub mod pyrolysis;

/// History-dependent crystallization on these same cells and heat links.
#[path = "enthalpy/crystallization.rs"]
pub mod crystallization;

/// Persistent physical cell identity; distinct from its source segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct CellId(pub u64);

/// Persistent material identity, never an index into a reordered table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct MaterialId(pub u64);

/// Physical thermodynamic coordinate stored by the original thermal law.
/// Heat-only exchange can couple every basis. Mass transport requires enthalpy;
/// neither internal energy nor a measured capacity alone supplies flow work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThermalStorageBasis {
    /// Specific enthalpy h [J/kg], with pressure work owned by the material model.
    Enthalpy,
    /// Specific internal energy u [J/kg] for an explicitly fixed-volume model.
    InternalEnergy,
    /// Integral of a declared sensible heat capacity, normalized by fixed mass.
    /// The measurement or assembly does not establish thermodynamic Cp or Cv.
    /// This coordinate supports heat-only exchange under its original boundary
    /// constraints, but cannot supply stream enthalpy or phase-transfer energy.
    DeclaredSensibleStorage,
}

/// Replaceable thermal-storage/temperature law. All materials must use a consistent
/// specific-energy datum for an energy audit to have physical meaning. `T(e)`
/// must be continuous and nondecreasing over the admitted domain, and the law
/// must remain immutable throughout an advance and checkpoint/restart.
pub trait ThermalLaw {
    /// Coordinate selected by this immutable law. The default declares enthalpy;
    /// capacity-based laws without that physical interpretation must override it.
    fn storage_basis(&self) -> ThermalStorageBasis { ThermalStorageBasis::Enthalpy }
    /// Optional identity of this original caloric law, including its energy
    /// datum, state domain and constitutive data. State-dependent consumers
    /// must not substitute a material name or the current temperature for it.
    /// `None` means that identity-bound energy-coordinate laws are unavailable.
    fn caloric_identity(&self) -> Option<[u8; 32]> { None }
    /// Admit law-specific mass, geometry and storage constraints before birth
    /// or a phase exchange changes timeline inventory. Generic geometry and
    /// phase-domain admission run first; a refusal publishes no endpoint.
    fn validate_cell(&self, _cell: &DepositedCell) -> Result<(), DepositionError> { Ok(()) }
    /// Temperature in kelvin at the selected specific energy [J/kg]. The
    /// historical h-labelled argument is u for an explicit internal-energy law.
    /// Refuse extrapolation.
    fn temperature_k(&self, specific_h_j_kg: f64) -> Result<f64, DepositionError>;
    /// Optional original bulk mass density [kg/m³] at this SAME specific energy.
    /// This is the material's current density, including its declared phase
    /// mixture and pressure constraint, not the reference mesh's mass/volume.
    /// It never changes stored mass or geometry by itself. An explicitly chosen
    /// geometric consumer may use it to derive volume from the conserved mass.
    /// `None` means unavailable; no density is inferred from heat capacity.
    fn bulk_density_kg_m3(
        &self, _specific_h_j_kg: f64,
    ) -> Result<Option<f64>, DepositionError> { Ok(None) }
    /// Global upper bound on dT/de [kg K/J] over the admitted storage domain.
    /// Must be finite and nonnegative; an underestimated bound invalidates CFL.
    /// Admitted once at timeline construction and reused across advances and
    /// checkpoints; the bound must remain valid for the immutable law.
    fn maximum_temperature_slope(&self) -> f64;
    /// Relative thermal integral `integral de / T(e)` [J/(kg K)]
    /// on this same admitted caloric law: dh/T at fixed pressure/composition,
    /// or du/T for explicitly fixed volume/composition. A declared sensible
    /// storage law may opt into its original reversible heat convention; this
    /// integral alone does not identify Cp, Cv or a thermodynamic potential.
    /// `None` explicitly means unavailable; the transport owner never invents
    /// a heat capacity, entropy datum, mixing law or extrapolated chart.
    /// Implementations must retain latent heat in this integral exactly once.
    fn specific_entropy_change_j_kg_k(
        &self, _initial_h_j_kg: f64, _final_h_j_kg: f64,
    ) -> Result<Option<f64>, DepositionError> { Ok(None) }
    /// Optional frozen mixture/reference binding for stationary species advection.
    /// The original single-material path does not require or infer this data.
    fn advected_composition(&self) -> Option<advection::species::CaloricComposition<'_>> { None }
    /// Optional original-source entropy anchor for stationary mixture transport.
    /// Together with this law's `specific_entropy_change_j_kg_k`, it supplies
    /// actual mixing/pressure/phase entropy in a shared, species-reduced
    /// convention. The stationary owner checks that every cell and inlet uses
    /// that same convention; no chemical entropy is inferred from calorics.
    fn advected_entropy_anchor(&self) -> Option<advection::species::CaloricEntropyAnchor<'_>> { None }
}

/// Declared reservoir contact, independent of mechanical adhesion or strength.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reservoir {
    /// Covered surface area, m².
    pub area_m2: f64,
    /// Total contact conductance, W/K (zero means thermally insulating).
    pub conductance_w_k: f64,
    /// Reservoir temperature, K.
    pub temperature_k: f64,
}

/// Endpoint environment held constant until an explicit boundary event.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Boundary {
    /// Free-surface ambient temperature, K.
    pub ambient_k: f64,
    /// Free-surface convection coefficient, W/(m² K), including zero.
    pub htc_w_m2_k: f64,
    /// Optional bed/support reservoir. Its area is excluded from ambient loss.
    pub reservoir: Option<Reservoir>,
    /// Applied total cell heat source, W, positive inward.
    pub source_w: f64,
}

/// Located deposition geometry in one caller-declared world frame, SI metres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellGeometry {
    /// Centreline start, m.
    pub start_m: [f64; 3],
    /// Centreline end, m. Direction supplies a later constitutive material frame.
    pub end_m: [f64; 3],
    /// Deposited control-volume volume, m³. Mass is independently supplied.
    pub volume_m3: f64,
    /// Total surface area before subtracting contacts, m².
    pub surface_area_m2: f64,
}

/// Incoming cell, activated once at its event time. A segment can contain many
/// cells. Volume and delivered mass imply a reference density; equilibrium
/// density never silently changes stored mass.
#[derive(Debug, Clone, PartialEq)]
pub struct DepositedCell {
    /// Stable cell identifier.
    pub id: CellId,
    /// Application's source segment identifier.
    pub segment_id: u64,
    /// Application's body/part/support identifier.
    pub body_id: u64,
    /// Explicit material-law identity.
    pub material_id: MaterialId,
    /// Delivered mass, kg, strictly positive.
    pub mass_kg: f64,
    /// Incoming specific thermal energy, J/kg, using the selected law's datum.
    /// This historical h-labelled field stores h for `Enthalpy` and u for an
    /// explicitly selected `InternalEnergy` law.
    pub specific_h_j_kg: f64,
    /// Located geometry.
    pub geometry: CellGeometry,
    /// Birth-time environment.
    pub boundary: Boundary,
}

/// Thermal contact between two active cells. Conductance, geometric contact
/// and future healing/damage are deliberately separate physical quantities.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalLink {
    /// Stable interface identifier for later bond/contact histories.
    pub id: u64,
    /// First incident cell.
    pub a: CellId,
    /// Second incident cell.
    pub b: CellId,
    /// Default covered area on EACH side, m². A `ContactPatch` can instead
    /// supply separate covered areas; then this is its nominal interface area.
    pub area_m2: f64,
    /// Total thermal conductance, W/K.
    pub conductance_w_k: f64,
}

/// Bulk conductance [W/K] of two homogeneous isotropic layers in series.
///
/// Distances are positive layer thicknesses [m], conductivity is [W/(m K)],
/// and area is the shared transfer area [m2]. Geometry and material/source
/// admission belong to the caller; this adds no contact resistance. Explicit
/// zero area or conductivity insulates, but does not excuse invalid inputs.
/// Unrepresentable positive resistances or conductance refuse.
pub fn series_conductance_w_k(
    area_m2: f64,
    distances_m: [f64; 2],
    conductivity_w_m_k: [f64; 2],
) -> Result<f64, DepositionError> {
    series_contact_conductance_w_k(area_m2, distances_m, conductivity_w_m_k, 0.0)
}

/// Conductance of the same two bulk layers plus one interface in series.
///
/// `area_resistance_m2_k_w` is the source-resolved area-specific contact
/// resistance [m² K/W]. Zero explicitly omits that interface resistance and
/// retains the original two-layer arithmetic. The caller owns the ordered
/// materials, source support and physical contact geometry. Invalid resistance
/// refuses even for an explicitly insulated face.
pub fn series_contact_conductance_w_k(
    area_m2: f64,
    distances_m: [f64; 2],
    conductivity_w_m_k: [f64; 2],
    area_resistance_m2_k_w: f64,
) -> Result<f64, DepositionError> {
    if !nonnegative(area_m2)
        || !distances_m.into_iter().all(positive)
        || !conductivity_w_m_k.into_iter().all(nonnegative)
        || !nonnegative(area_resistance_m2_k_w)
    {
        return Err(DepositionError::InvalidInput(
            "series conduction needs finite area/conductivity and positive distances",
        ));
    }
    if area_m2 == 0.0 || conductivity_w_m_k.contains(&0.0) {
        return Ok(0.0);
    }
    let ra = finite(distances_m[0] / conductivity_w_m_k[0])?;
    let rb = finite(distances_m[1] / conductivity_w_m_k[1])?;
    let bulk = finite(ra + rb)?;
    let total = if area_resistance_m2_k_w == 0.0 {
        bulk
    } else {
        finite(bulk + area_resistance_m2_k_w)?
    };
    let conductance = finite(area_m2 / total)?;
    if ra <= 0.0 || rb <= 0.0 || total <= 0.0 || conductance <= 0.0 {
        return Err(DepositionError::InvalidInput(
            "unrepresentable material conduction",
        ));
    }
    Ok(conductance)
}

/// A signed INTERNAL energy transfer, independent of contact area/coverage.
/// The identical watts are subtracted from `a` and added to `b`; they never
/// enter the external-heat account. Both endpoints must be distinct active cells.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeatTransfer {
    /// First receiving control volume.
    pub a: CellId,
    /// Second receiving control volume.
    pub b: CellId,
    /// Signed power [W], positive from a to b.
    pub power_w: f64,
}

/// Resolved physical event. Equal-time events execute in supplied order; put
/// births before their contacts. No printer command interpretation is done.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// Add a new control volume, including incoming mass and energy.
    Birth(DepositedCell),
    /// Add a thermal interface and cover its ambient-facing surface areas.
    Contact(ThermalLink),
    /// Remove a thermal interface and expose its two surfaces again.
    Separation(u64),
    /// Replace endpoint environment, including reservoir removal or fan change.
    Boundary(CellId, Boundary),
}

/// One absolute physical time in seconds, nonnegative and finite.
#[derive(Debug, Clone, PartialEq)]
pub struct TimedEvent {
    /// Activation/change time, s.
    pub time_s: f64,
    /// Resolved change.
    pub event: Event,
}

/// Explicit work/memory ceilings for the schedule and each advance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepositionBudget {
    /// Maximum active cells.
    pub max_cells: usize,
    /// Maximum active interfaces.
    pub max_links: usize,
    /// Maximum retained resolved schedule events.
    pub max_events: usize,
    /// Maximum thermal substeps in one advance (events do not consume steps).
    pub max_substeps: usize,
}

/// Timestep and absolute conservation admission, separate from model accuracy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepConfig {
    /// Maximum thermal step, s. CFL may reduce it further.
    pub max_dt_s: f64,
    /// Maximum stored-minus-incoming-minus-external defect, J.
    /// Also bounds cumulative absolute roundoff in final cell power and the
    /// interval-source external ledger, and work too small to change a cell's enthalpy
    /// coordinate during an explicit advance. Opposing losses count separately,
    /// so a zero global residual cannot conceal them.
    pub energy_tolerance_j: f64,
}

/// A refusal leaves the original timeline and all material history unchanged.
#[derive(Debug, Clone, PartialEq)]
pub enum DepositionError {
    /// Bad units, topology, duplicate IDs, range, or timeline.
    InvalidInput(&'static str),
    /// Declared allocation/work ceiling exhausted.
    Budget(&'static str),
    /// Caller cancellation gate refused work.
    Cancelled,
    /// Constitutive chart refused an enthalpy query.
    MaterialDomain,
    /// Finite inputs produced nonfinite arithmetic or stalled time.
    Arithmetic,
    /// Absolute conservation gate failed, with signed residual in joules.
    EnergyBalance(f64),
}

impl std::fmt::Display for DepositionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "deposition thermal refusal: {self:?}")
    }
}
impl std::error::Error for DepositionError {}

/// Per-advance conservation and cost observations (not physical error bounds).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergyAudit {
    /// Mass added by activated births, kg.
    pub incoming_mass_kg: f64,
    /// Energy carried by activated births, J.
    pub incoming_energy_j: f64,
    /// Integrated ambient/reservoir/source input, including endpoint heat
    /// impulses, J, positive inward.
    pub external_heat_j: f64,
    /// Actual change in the declared thermal storage `sum(m*e)`, J. This is not
    /// automatically the total system internal energy when a law stores h.
    pub stored_energy_change_j: f64,
    /// Stored change minus incoming storage energy minus external input, J.
    /// Evaluated from compensated per-cell initial/birth-relative changes.
    /// Recomputing it from the rounded aggregate report fields can lose small
    /// heat increments against large formation-enthalpy reference energies.
    pub residual_j: f64,
    /// Number of accepted thermal steps (explicit substeps or implicit intervals).
    pub substeps: usize,
    /// Number of accepted physical events.
    pub events: usize,
}

/// Immutable-candidate timeline. Clone is an in-memory checkpoint of the
/// schedule cursor, active geometry, interfaces and enthalpy, not a history log.
#[derive(Clone)]
pub struct DepositionSimulation<'a> {
    time_s: f64,
    cursor: usize,
    // Every nonlinear/stage candidate shares the immutable authored inputs.
    // Only active cells, interfaces, physical time and this cursor are copied:
    // future deposition events must not be recopied on every residual query.
    // ThermalLaw has no Sync bound, so this timeline already stays on its
    // calling thread. Rc avoids atomic reference-count work on every trial.
    schedule: Rc<Vec<TimedEvent>>,
    materials: Rc<BTreeMap<MaterialId, ThermalLawRef<'a>>>,
    // Immutable global CFL bounds, admitted once rather than rescanning a
    // material chart for every active cell at every thermal substep.
    material_temperature_slopes: Rc<BTreeMap<MaterialId, f64>>,
    cells: BTreeMap<CellId, DepositedCell>,
    links: BTreeMap<u64, ThermalLink>,
    // Overrides only; symmetric links retain their existing area semantics.
    covered_areas: BTreeMap<u64, [f64; 2]>,
    budget: DepositionBudget,
}

/// How a [`DepositionSimulation`] holds one material's [`ThermalLaw`]:
/// borrowed for the simulation's lifetime ([`DepositionSimulation::new`]) or
/// shared, so the simulation keeps the law alive itself
/// ([`DepositionSimulation::new_shared`]). Every use goes through [`Deref`],
/// so both forms step through the same code.
///
/// [`Deref`]: core::ops::Deref
#[derive(Clone)]
pub(crate) enum ThermalLawRef<'a> {
    /// A law that outlives the simulation.
    Borrowed(&'a dyn ThermalLaw),
    /// A law the simulation and every state derived from it keep alive.
    Shared(Rc<dyn ThermalLaw>),
}

impl<'a> core::ops::Deref for ThermalLawRef<'a> {
    type Target = dyn ThermalLaw + 'a;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Borrowed(law) => *law,
            Self::Shared(law) => &**law,
        }
    }
}

/// A conduction law, borrowed or kept alive by its holder, as
/// [`ThermalLawRef`] holds a caloric one.
pub(crate) enum LawRef<'a, T: ?Sized> {
    Borrowed(&'a T),
    Shared(Rc<T>),
}

impl<T: ?Sized> Clone for LawRef<'_, T> {
    fn clone(&self) -> Self {
        match self {
            Self::Borrowed(law) => Self::Borrowed(law),
            Self::Shared(law) => Self::Shared(Rc::clone(law)),
        }
    }
}

impl<T: ?Sized> core::ops::Deref for LawRef<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        match self {
            Self::Borrowed(law) => law,
            Self::Shared(law) => law,
        }
    }
}

fn finite(value: f64) -> Result<f64, DepositionError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(DepositionError::Arithmetic)
    }
}
fn nonnegative(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}
fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

impl DepositionSimulation<'static> {
    /// [`DepositionSimulation::new`] for laws the timeline keeps alive
    /// itself: the simulation and every state derived from it share them, so
    /// it borrows nothing. It steps through the same code as a timeline built
    /// by `new` on the same laws, to the bit.
    ///
    /// # Errors
    /// As [`DepositionSimulation::new`].
    pub fn new_shared(
        schedule: Vec<TimedEvent>,
        materials: &[(MaterialId, Rc<dyn ThermalLaw>)],
        budget: DepositionBudget,
    ) -> Result<Self, DepositionError> {
        let laws = materials
            .iter()
            .map(|(id, law)| (*id, ThermalLawRef::Shared(Rc::clone(law))));
        Self::from_laws(schedule, laws.collect(), budget)
    }
}

impl<'a> DepositionSimulation<'a> {
    /// Start an empty physical timeline at t=0. Initial bed/support/existing
    /// material can be declared as births at t=0 with their known enthalpy.
    /// `advance_to(0)` activates those events without thermal aging.
    pub fn new(
        schedule: Vec<TimedEvent>,
        materials: &[(MaterialId, &'a dyn ThermalLaw)],
        budget: DepositionBudget,
    ) -> Result<Self, DepositionError> {
        let laws = materials
            .iter()
            .map(|&(id, law)| (id, ThermalLawRef::Borrowed(law)));
        Self::from_laws(schedule, laws.collect(), budget)
    }

    /// [`Self::new`] on laws the simulation holds itself.
    fn from_laws(
        schedule: Vec<TimedEvent>,
        materials: Vec<(MaterialId, ThermalLawRef<'a>)>,
        budget: DepositionBudget,
    ) -> Result<Self, DepositionError> {
        if schedule.len() > budget.max_events || materials.len() > budget.max_cells {
            return Err(DepositionError::Budget("schedule/materials"));
        }
        let mut previous = 0.0;
        for event in &schedule {
            if !nonnegative(event.time_s) || event.time_s < previous {
                return Err(DepositionError::InvalidInput(
                    "events must be ordered in absolute seconds",
                ));
            }
            previous = event.time_s;
        }
        let mut laws = BTreeMap::new();
        let mut material_temperature_slopes = BTreeMap::new();
        for (id, law) in materials {
            let slope = law.maximum_temperature_slope();
            if !nonnegative(slope) || laws.insert(id, law).is_some() {
                return Err(DepositionError::InvalidInput(
                    "duplicate material or invalid temperature slope",
                ));
            }
            material_temperature_slopes.insert(id, slope);
        }
        Ok(Self {
            time_s: 0.0,
            cursor: 0,
            schedule: Rc::new(schedule),
            materials: Rc::new(laws),
            material_temperature_slopes: Rc::new(material_temperature_slopes),
            cells: BTreeMap::new(),
            links: BTreeMap::new(),
            covered_areas: BTreeMap::new(),
            budget,
        })
    }

    /// Current accepted physical time, s.
    #[must_use]
    pub fn time_s(&self) -> f64 {
        self.time_s
    }
    /// Next unprocessed native event time, including an event pending at the
    /// current time. Reading this does not advance the timeline or consume an
    /// event. An implicit caller can stop at the event's left limit, then use
    /// advance_to(current_time, ...) for the original same-time event handoff.
    #[must_use]
    pub fn next_event_time_s(&self) -> Option<f64> {
        self.schedule.get(self.cursor).map(|event| event.time_s)
    }
    /// Original allocation and per-advance work ceilings. Coupled drivers use
    /// these same limits across their accepted refinements.
    #[must_use]
    pub fn budget(&self) -> DepositionBudget {
        self.budget
    }
    /// Current material state, located geometry and source correspondence.
    #[must_use]
    pub fn cells(&self) -> &BTreeMap<CellId, DepositedCell> {
        &self.cells
    }
    /// Current exchange links. Use `contact_patch` for authoritative per-side
    /// coverage: a link alone does not encode an asymmetric material footprint.
    #[must_use]
    pub fn links(&self) -> &BTreeMap<u64, ThermalLink> {
        &self.links
    }
    /// Stored reference mass, kg.
    #[must_use]
    pub fn mass_kg(&self) -> f64 {
        self.cells.values().map(|c| c.mass_kg).sum()
    }
    /// Thermodynamic storage basis of the original registered caloric law.
    pub fn material_storage_basis(&self, id: MaterialId) -> Result<ThermalStorageBasis, DepositionError> {
        self.materials.get(&id).map(|law| law.storage_basis())
            .ok_or(DepositionError::InvalidInput("unregistered caloric material"))
    }
    /// Identity supplied by the original registered caloric law. Its absence
    /// is preserved; a consumer cannot manufacture a datum binding from T.
    pub fn material_caloric_identity(&self, id: MaterialId) -> Result<Option<[u8; 32]>, DepositionError> {
        self.materials.get(&id).map(|law| law.caloric_identity())
            .ok_or(DepositionError::InvalidInput("unregistered caloric material"))
    }
    /// Stored thermal energy relative to declared material data, J.
    #[must_use]
    pub fn energy_j(&self) -> f64 {
        self.cells
            .values()
            .map(|c| c.mass_kg * c.specific_h_j_kg)
            .sum()
    }
    /// Query temperature without retaining every timestep's full field.
    pub fn temperature_k(&self, id: CellId) -> Result<f64, DepositionError> {
        let cell = self
            .cells
            .get(&id)
            .ok_or(DepositionError::InvalidInput("inactive cell"))?;
        let t = self.materials[&cell.material_id].temperature_k(cell.specific_h_j_kg)?;
        if !positive(t) {
            return Err(DepositionError::MaterialDomain);
        }
        Ok(t)
    }

    /// Thermal entropy change of one fixed-mass cell under its original law.
    /// `None` preserves the law's explicit lack of an entropy integral.
    pub(crate) fn cell_entropy_change_j_k(
        &self,
        id: CellId,
        final_h_j_kg: f64,
    ) -> Result<Option<f64>, DepositionError> {
        let cell = self
            .cells
            .get(&id)
            .ok_or(DepositionError::InvalidInput("inactive entropy cell"))?;
        self.materials[&cell.material_id]
            .specific_entropy_change_j_kg_k(cell.specific_h_j_kg, final_h_j_kg)?
            .map(|specific| finite(cell.mass_kg * specific))
            .transpose()
    }

    /// Exposed ambient surface, m², after subtracting current contacts.
    pub fn exposed_area_m2(&self, id: CellId) -> Result<f64, DepositionError> {
        let cell = self
            .cells
            .get(&id)
            .ok_or(DepositionError::InvalidInput("inactive cell"))?;
        let mut area =
            cell.geometry.surface_area_m2 - cell.boundary.reservoir.map_or(0.0, |r| r.area_m2);
        for link in self.links.values() {
            if link.a == id || link.b == id {
                let covered = self.contact_areas(link);
                area -= if link.a == id { covered[0] } else { covered[1] };
            }
        }
        if !nonnegative(area) {
            return Err(DepositionError::InvalidInput(
                "contacts exceed surface area",
            ));
        }
        Ok(area)
    }

    /// Advance to an absolute time, hitting every birth/boundary event exactly.
    /// `checkpoint` is polled every 256 cells/links in thermal loops and between events/steps;
    /// use the Cx adapter in `enthalpy::deposition` for executor integration.
    /// Only the returned candidate commits aging, births and schedule progress.
    pub fn advance_to(
        &self,
        target_s: f64,
        config: StepConfig,
        checkpoint: impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<(Self, EnergyAudit), DepositionError> {
        self.advance_observed(&(), target_s, config, checkpoint)
            .map(|(state, (), audit)| (state, audit))
    }

    fn apply(&mut self, event: Event, audit: &mut EnergyAudit) -> Result<(), DepositionError> {
        self.apply_with_birth_calorics(event, audit, |cell, law| {
            law.temperature_k(cell.specific_h_j_kg)
        })
    }

    // Stateful caloric owners retain every original birth admission rule and
    // supply only the temperature of their validated incoming physical state.
    // Interpreting a crystal mixture's h with its all-amorphous parent chart
    // would give the wrong temperature or reject an otherwise valid cold feed.
    fn apply_with_birth_calorics(
        &mut self,
        event: Event,
        audit: &mut EnergyAudit,
        temperature: impl FnOnce(&DepositedCell, &dyn ThermalLaw) -> Result<f64, DepositionError>,
    ) -> Result<(), DepositionError> {
        match event {
            Event::Birth(cell) => {
                if self.cells.len() >= self.budget.max_cells {
                    return Err(DepositionError::Budget("active cells"));
                }
                if self.cells.contains_key(&cell.id)
                    || !self.materials.contains_key(&cell.material_id)
                    || !positive(cell.mass_kg)
                    || !positive(cell.geometry.volume_m3)
                    || !positive(cell.geometry.surface_area_m2)
                    || !cell
                        .geometry
                        .start_m
                        .iter()
                        .chain(&cell.geometry.end_m)
                        .all(|x| x.is_finite())
                    || cell.geometry.start_m == cell.geometry.end_m
                    || !cell.specific_h_j_kg.is_finite()
                {
                    return Err(DepositionError::InvalidInput(
                        "invalid birth geometry/mass/material or reused cell ID",
                    ));
                }
                validate_boundary(cell.boundary)?;
                self.materials[&cell.material_id].validate_cell(&cell)?;
                if !positive(temperature(&cell, &*self.materials[&cell.material_id])?) {
                    return Err(DepositionError::MaterialDomain);
                }
                audit.incoming_mass_kg = finite(audit.incoming_mass_kg + cell.mass_kg)?;
                audit.incoming_energy_j =
                    finite(audit.incoming_energy_j + finite(cell.mass_kg * cell.specific_h_j_kg)?)?;
                let id = cell.id;
                self.cells.insert(id, cell);
                self.exposed_area_m2(id)?;
            }
            Event::Contact(link) => {
                self.insert_contact_patch(ContactPatch::symmetric(link))?;
            }
            Event::Separation(id) => {
                if self.links.remove(&id).is_none() {
                    return Err(DepositionError::InvalidInput("inactive interface"));
                }
                self.covered_areas.remove(&id);
            }
            Event::Boundary(id, boundary) => {
                validate_boundary(boundary)?;
                self.cells
                    .get_mut(&id)
                    .ok_or(DepositionError::InvalidInput("inactive boundary cell"))?
                    .boundary = boundary;
                self.exposed_area_m2(id)?;
            }
        }
        Ok(())
    }

    // A single owner for physical watts and the explicit stability bound.
    // Endpoint residuals consume these watts directly, not differences between
    // two advanced states or a second implementation of boundary/contact heat.
    fn heat_rates(
        &self,
        maximum_explicit_dt: f64,
        checkpoint: &mut impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<HeatRates, DepositionError> {
        self.heat_rates_with_boundaries(maximum_explicit_dt,
            &backward_euler::BoundaryConductances::default(), checkpoint)
    }

    // Prescribed reservoirs retain their temperatures and reference coverage.
    // Only total conductance may follow a source-owned current surface geometry.
    fn heat_rates_with_boundaries(
        &self,
        maximum_explicit_dt: f64,
        boundaries: &backward_euler::BoundaryConductances,
        checkpoint: &mut impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<HeatRates, DepositionError> {
        self.heat_rates_with_boundary_exchanges(maximum_explicit_dt, boundaries,
            &backward_euler::BoundaryExchanges::default(), checkpoint)
    }

    fn heat_rates_with_boundary_exchanges(
        &self,
        maximum_explicit_dt: f64,
        boundaries: &backward_euler::BoundaryConductances,
        exchanges: &backward_euler::BoundaryExchanges,
        checkpoint: &mut impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<HeatRates, DepositionError> {
        self.heat_rates_with_calorics_and_boundary_exchanges(
            maximum_explicit_dt,
            |id, cell| {
                Ok((
                    self.temperature_k(id)?,
                    self.material_temperature_slopes[&cell.material_id],
                ))
            },
            boundaries,
            exchanges,
            checkpoint,
        )
    }

    // Reactive mixtures retain this exact boundary/link owner and actual
    // extensive storage. Only their composition-dependent caloric query differs.
    fn heat_rates_with_calorics(
        &self,
        maximum_explicit_dt: f64,
        calorics: impl FnMut(CellId, &DepositedCell) -> Result<(f64, f64), DepositionError>,
        checkpoint: &mut impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<HeatRates, DepositionError> {
        self.heat_rates_with_calorics_and_boundaries(maximum_explicit_dt, calorics,
            &backward_euler::BoundaryConductances::default(), checkpoint)
    }

    fn heat_rates_with_calorics_and_boundaries(
        &self,
        maximum_explicit_dt: f64,
        calorics: impl FnMut(CellId, &DepositedCell) -> Result<(f64, f64), DepositionError>,
        boundaries: &backward_euler::BoundaryConductances,
        checkpoint: &mut impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<HeatRates, DepositionError> {
        self.heat_rates_with_calorics_and_boundary_exchanges(maximum_explicit_dt, calorics,
            boundaries, &backward_euler::BoundaryExchanges::default(), checkpoint)
    }

    // Resolved bath exchanges are implicit endpoint data. Their two signed
    // powers replace one occupied channel; a net-zero sum does not erase the
    // underlying transfers or their actual reservoir temperatures.
    fn heat_rates_with_calorics_and_boundary_exchanges(
        &self,
        maximum_explicit_dt: f64,
        calorics: impl FnMut(CellId, &DepositedCell) -> Result<(f64, f64), DepositionError>,
        boundaries: &backward_euler::BoundaryConductances,
        exchanges: &backward_euler::BoundaryExchanges,
        checkpoint: &mut impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<HeatRates, DepositionError> {
        self.heat_rates_with_coefficients(
            maximum_explicit_dt, calorics, boundaries, exchanges, None, checkpoint,
        )
    }

    // A read-only constitutive snapshot can replace link conductances without
    // cloning the accepted timeline and its complete future event schedule.
    fn heat_rates_with_coefficients(
        &self,
        maximum_explicit_dt: f64,
        mut calorics: impl FnMut(CellId, &DepositedCell) -> Result<(f64, f64), DepositionError>,
        boundaries: &backward_euler::BoundaryConductances,
        exchanges: &backward_euler::BoundaryExchanges,
        link_values: Option<&BTreeMap<u64, f64>>,
        checkpoint: &mut impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<HeatRates, DepositionError> {
        boundaries.admit(self, checkpoint)?;
        exchanges.admit(self, boundaries, checkpoint)?;
        if !exchanges.is_empty() && maximum_explicit_dt != f64::MAX {
            return Err(DepositionError::InvalidInput(
                "resolved bath heat requires the implicit endpoint owner",
            ));
        }
        // Per-cell rates and outgoing conductances; no quadratic cell searches.
        let mut temperatures = BTreeMap::new();
        let mut rates = BTreeMap::new();
        let mut outgoing = BTreeMap::new();
        let mut covered = BTreeMap::new();
        for (i, (&id, cell)) in self.cells.iter().enumerate() {
            if i % 256 == 0 {
                checkpoint()?;
            }
            let (temperature, slope) = calorics(id, cell)?;
            if !positive(temperature) || !nonnegative(slope) {
                return Err(DepositionError::MaterialDomain);
            }
            temperatures.insert(id, temperature);
            covered.insert(id, cell.boundary.reservoir.map_or(0.0, |r| r.area_m2));
            rates.insert(id, observe::EnergySum::default());
            outgoing.insert(id, (0.0, slope));
        }
        for (i, link) in self.links.values().enumerate() {
            if i % 256 == 0 {
                checkpoint()?;
            }
            let conductance = link_values
                .and_then(|values| values.get(&link.id).copied())
                .unwrap_or(link.conductance_w_k);
            if !nonnegative(conductance) {
                return Err(DepositionError::MaterialDomain);
            }
            let power = finite(conductance * (temperatures[&link.b] - temperatures[&link.a]))?;
            let coverage = self.contact_areas(link);
            for (id, sign, side_area) in [(link.a, 1.0, coverage[0]), (link.b, -1.0, coverage[1])] {
                let rate = rates.get_mut(&id).ok_or(DepositionError::Arithmetic)?;
                rate.add(sign * power)?;
                let g = outgoing.get_mut(&id).ok_or(DepositionError::Arithmetic)?;
                g.0 = finite(g.0 + conductance)?;
                let area = covered.get_mut(&id).ok_or(DepositionError::Arithmetic)?;
                *area = finite(*area + side_area)?;
            }
        }
        let mut external_w = observe::EnergySum::default();
        let mut dt = maximum_explicit_dt;
        for (i, (&id, cell)) in self.cells.iter().enumerate() {
            if i % 256 == 0 {
                checkpoint()?;
            }
            let area = cell.geometry.surface_area_m2 - covered[&id];
            if !nonnegative(area) {
                return Err(DepositionError::InvalidInput(
                    "contacts exceed surface area",
                ));
            }
            let mut g = outgoing[&id].0;
            let rate = rates.get_mut(&id).ok_or(DepositionError::Arithmetic)?;
            // Retain each signed channel until all link, bath, source and
            // directed-transfer powers have entered the same cell balance.
            // Rounding a boundary subtotal here can erase heat that becomes
            // representable after a larger internal transfer cancels it.
            let mut add_external = |power: f64| -> Result<(), DepositionError> {
                rate.add(power)?;
                external_w.add(power)
            };
            add_external(cell.boundary.source_w)?;
            if let Some(baths) = exchanges.ambient.get(&id) {
                if area == 0.0 && baths.iter().any(|bath| bath.outward_power_w != 0.0) {
                    return Err(DepositionError::InvalidInput(
                        "nonzero bath heat needs an exposed reference patch",
                    ));
                }
                for bath in baths {
                    add_external(-bath.outward_power_w)?;
                }
            } else {
                let ambient_g = boundaries.ambient(id, area, cell.boundary.htc_w_m2_k)?;
                g = finite(g + ambient_g)?;
                add_external(ambient_g * (cell.boundary.ambient_k - temperatures[&id]))?;
            }
            if let Some(r) = cell.boundary.reservoir {
                if let Some(baths) = exchanges.reservoir.get(&id) {
                    for bath in baths {
                        add_external(-bath.outward_power_w)?;
                    }
                } else {
                    let reservoir_g = boundaries.reservoir_w_k.get(&id).copied().unwrap_or(r.conductance_w_k);
                    g = finite(g + reservoir_g)?;
                    add_external(reservoir_g * (r.temperature_k - temperatures[&id]))?;
                }
            }
            let slope = outgoing[&id].1;
            let decay = finite(g * slope / cell.mass_kg)?;
            if decay > 0.0 {
                dt = dt.min(0.8 / decay);
            }
        }
        if !positive(dt) {
            return Err(DepositionError::Arithmetic);
        }
        Ok(HeatRates { temperatures, watts: rates, external_w, explicit_dt_s: dt })
    }

    fn thermal_step(
        &mut self,
        rates: HeatRates,
        audit: &mut EnergyAudit,
        unrepresented_heat_j: &mut f64,
        checkpoint: &mut impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<(f64, BTreeMap<CellId, f64>), DepositionError> {
        self.thermal_step_except_cell(rates, audit, unrepresented_heat_j, None, checkpoint)
    }

    // A coupled open-mass owner advances its one liquid cell with these SAME
    // heat rates. All other cells retain the original explicit update and
    // representability checks; internal link heat is never evaluated twice.
    fn thermal_step_except_cell(
        &mut self,
        rates: HeatRates,
        audit: &mut EnergyAudit,
        unrepresented_heat_j: &mut f64,
        excluded: Option<CellId>,
        checkpoint: &mut impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<(f64, BTreeMap<CellId, f64>), DepositionError> {
        self.thermal_step_with_rates(&rates, audit, unrepresented_heat_j, excluded, checkpoint)?;
        Ok((rates.explicit_dt_s, rates.temperatures))
    }

    // Stage integrators retain the same rates for positive-weight quadrature.
    // This is the original enthalpy update and representability gate, borrowed
    // rather than consumed; no second caloric or source equation is introduced.
    fn thermal_step_with_rates(
        &mut self,
        rates: &HeatRates,
        audit: &mut EnergyAudit,
        unrepresented_heat_j: &mut f64,
        excluded: Option<CellId>,
        checkpoint: &mut impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<(), DepositionError> {
        let dt = rates.explicit_dt_s;
        let external_w = &rates.external_w;
        let rates = &rates.watts;
        for (i, (&id, cell)) in self.cells.iter_mut().enumerate() {
            if i % 256 == 0 {
                checkpoint()?;
            }
            // A final power too large to represent its retained low component
            // loses real cell work even if the opposite defect occurs elsewhere.
            // Interval sources use this same final local gate, after transfers.
            let power_roundoff = rates[&id].roundoff()?;
            if power_roundoff != 0.0 {
                let lost = finite((dt * power_roundoff.abs()).next_up())?;
                *unrepresented_heat_j = finite((*unrepresented_heat_j + lost).next_up())?;
            }
            if excluded == Some(id) {
                continue;
            }
            let old_h = cell.specific_h_j_kg;
            let power_w = rates[&id].value()?;
            let next_h = finite(old_h + finite(dt * power_w / cell.mass_kg)?)?;
            // Bound local work that disappears on the enthalpy coordinate.
            // Both sides of an internal exchange count; cancellation cannot
            // conceal loss. The caller applies its absolute joule tolerance.
            if power_w != 0.0 && next_h == old_h {
                let lost = finite(dt * power_w)?.abs();
                *unrepresented_heat_j = finite((*unrepresented_heat_j + lost).next_up())?;
            }
            cell.specific_h_j_kg = next_h;
            let t = self.materials[&cell.material_id].temperature_k(cell.specific_h_j_kg)?;
            if !positive(t) {
                return Err(DepositionError::MaterialDomain);
            }
        }
        audit.external_heat_j = finite(audit.external_heat_j + finite(dt * external_w.value()?)?)?;
        Ok(())
    }

    /// Allocation-free explicit timestep bound when no links, due events, or
    /// exchanging boundaries are active. Returns `None` when the general
    /// `advance_observed_limited` probe is needed.
    pub(crate) fn explicit_adiabatic_dt_bound(
        &self,
        target_s: f64,
        config: StepConfig,
    ) -> Option<Result<f64, DepositionError>> {
        if !self.links.is_empty()
            || self.cells.is_empty()
            || self
                .schedule
                .get(self.cursor)
                .is_some_and(|event| event.time_s <= self.time_s)
            || self.cells.values().any(|cell| {
                cell.boundary.htc_w_m2_k != 0.0
                    || cell.boundary.reservoir.is_some()
                    || cell.boundary.source_w != 0.0
            })
        {
            return None;
        }
        if !target_s.is_finite()
            || target_s < self.time_s
            || !positive(config.max_dt_s)
            || !nonnegative(config.energy_tolerance_j)
        {
            return Some(Err(DepositionError::InvalidInput(
                "invalid target, timestep or joule tolerance",
            )));
        }
        if let Err(err) = finite(self.energy_j()) {
            return Some(Err(err));
        }
        if target_s == self.time_s {
            return Some(Ok(0.0));
        }
        if self.budget.max_substeps == 0 {
            return Some(Err(DepositionError::Budget("thermal substeps")));
        }
        for (&id, cell) in &self.cells {
            let temperature = match self.temperature_k(id) {
                Ok(t) => t,
                Err(err) => return Some(Err(err)),
            };
            let slope = self.material_temperature_slopes[&cell.material_id];
            if !positive(temperature) || !nonnegative(slope) {
                return Some(Err(DepositionError::MaterialDomain));
            }
            if !nonnegative(cell.geometry.surface_area_m2) {
                return Some(Err(DepositionError::InvalidInput(
                    "contacts exceed surface area",
                )));
            }
            if let Err(err) = finite(0.0 * slope / cell.mass_kg) {
                return Some(Err(err));
            }
        }
        Some(Ok(config.max_dt_s))
    }

    /// Allocation-free explicit advance directly into `dst` when no links,
    /// scheduled events in `[time_s, target_s]`, or exchanging boundaries are
    /// present and `dst` already holds matching cell slots. Returns `None` to
    /// fall back verbatim to `advance_observed`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn advance_explicit_adiabatic_into(
        &self,
        dst: &mut Self,
        target_s: f64,
        dt_s: f64,
        port_cells: &[CellId],
        inputs: &[f64],
        remaining_j: &mut Vec<f64>,
        config: StepConfig,
        mut checkpoint: impl FnMut() -> Result<(), DepositionError>,
    ) -> Option<Result<(EnergyAudit, f64, f64), DepositionError>> {
        if !self.links.is_empty()
            || !self.covered_areas.is_empty()
            || self.cells.is_empty()
            || self
                .schedule
                .get(self.cursor)
                .is_some_and(|event| event.time_s <= target_s)
            || self.cells.values().any(|cell| {
                cell.boundary.htc_w_m2_k != 0.0
                    || cell.boundary.reservoir.is_some()
                    || cell.boundary.source_w != 0.0
            })
            || port_cells.iter().any(|id| !self.cells.contains_key(id))
            || dst.cells.len() != self.cells.len()
            || !dst.links.is_empty()
            || !dst.covered_areas.is_empty()
            || !dst.cells.keys().eq(self.cells.keys())
        {
            return None;
        }
        let result: Result<(EnergyAudit, f64, f64), DepositionError> = (|| {
            checkpoint()?;
            if !target_s.is_finite()
                || target_s < self.time_s
                || !positive(config.max_dt_s)
                || !nonnegative(config.energy_tolerance_j)
            {
                return Err(DepositionError::InvalidInput(
                    "invalid target, timestep or joule tolerance",
                ));
            }
            finite(self.energy_j())?;
            dst.time_s = self.time_s;
            dst.cursor = self.cursor;
            dst.schedule = Rc::clone(&self.schedule);
            dst.materials = Rc::clone(&self.materials);
            dst.material_temperature_slopes = Rc::clone(&self.material_temperature_slopes);
            dst.budget = self.budget;
            for ((_, target_cell), (_, source_cell)) in dst.cells.iter_mut().zip(self.cells.iter()) {
                *target_cell = source_cell.clone();
            }
            remaining_j.clear();
            for &rate_w in inputs {
                remaining_j.push(dt_s * rate_w);
            }
            let mut unrepresented_heat_j = 0.0_f64;
            let mut external_heat = observe::EnergySum::default();
            let mut took_j = 0.0_f64;
            let mut took_terms_j = 0.0_f64;
            let mut audit = EnergyAudit {
                incoming_mass_kg: 0.0,
                incoming_energy_j: 0.0,
                external_heat_j: 0.0,
                stored_energy_change_j: 0.0,
                residual_j: 0.0,
                substeps: 0,
                events: 0,
            };
            while dst.time_s != target_s {
                checkpoint()?;
                if audit.substeps >= dst.budget.max_substeps {
                    return Err(DepositionError::Budget("thermal substeps"));
                }
                let start_s = dst.time_s;
                for (index, (&id, cell)) in dst.cells.iter().enumerate() {
                    if index % 256 == 0 {
                        checkpoint()?;
                    }
                    let temperature = dst.temperature_k(id)?;
                    let slope = dst.material_temperature_slopes[&cell.material_id];
                    if !positive(temperature) || !nonnegative(slope) {
                        return Err(DepositionError::MaterialDomain);
                    }
                    if !nonnegative(cell.geometry.surface_area_m2) {
                        return Err(DepositionError::InvalidInput(
                            "contacts exceed surface area",
                        ));
                    }
                    finite(0.0 * slope / cell.mass_kg)?;
                }
                let sub_dt = config.max_dt_s.min(target_s - start_s);
                if !positive(sub_dt) {
                    return Err(DepositionError::Arithmetic);
                }
                let time = finite(start_s + sub_dt)?;
                if time <= start_s {
                    return Err(DepositionError::Arithmetic);
                }
                let end_s = if sub_dt == target_s - start_s {
                    target_s
                } else {
                    time
                };
                let last = end_s.to_bits() == target_s.to_bits();
                let fraction = sub_dt / (target_s - start_s);
                let mut external_w = observe::EnergySum::default();
                let materials = &dst.materials;
                for (index, (&id, cell)) in dst.cells.iter_mut().enumerate() {
                    if index % 256 == 0 {
                        checkpoint()?;
                    }
                    let mut cell_rate = observe::EnergySum::default();
                    if let Some(port_idx) = port_cells.iter().position(|&cell_id| cell_id == id) {
                        let share_j = if last {
                            remaining_j[port_idx]
                        } else {
                            remaining_j[port_idx] * fraction
                        };
                        let watts = finite(share_j / sub_dt)?;
                        cell_rate.add(watts)?;
                        external_w.add(watts)?;
                        remaining_j[port_idx] -= share_j;
                        took_j += share_j;
                        took_terms_j += share_j.abs();
                    }
                    let power_roundoff = cell_rate.roundoff()?;
                    if power_roundoff != 0.0 {
                        let lost = finite((sub_dt * power_roundoff.abs()).next_up())?;
                        unrepresented_heat_j = finite((unrepresented_heat_j + lost).next_up())?;
                    }
                    let old_h = cell.specific_h_j_kg;
                    let power_w = cell_rate.value()?;
                    let next_h = finite(old_h + finite(sub_dt * power_w / cell.mass_kg)?)?;
                    if power_w != 0.0 && next_h == old_h {
                        let lost = finite(sub_dt * power_w)?.abs();
                        unrepresented_heat_j = finite((unrepresented_heat_j + lost).next_up())?;
                    }
                    cell.specific_h_j_kg = next_h;
                    let temp = materials[&cell.material_id].temperature_k(cell.specific_h_j_kg)?;
                    if !positive(temp) {
                        return Err(DepositionError::MaterialDomain);
                    }
                }
                external_heat.add_scaled(&external_w, sub_dt)?;
                audit.external_heat_j = external_heat.value()?;
                if unrepresented_heat_j > config.energy_tolerance_j {
                    return Err(DepositionError::Arithmetic);
                }
                dst.time_s = end_s;
                audit.substeps += 1;
                checkpoint()?;
            }
            let mut thermal_change = observe::EnergySum::default();
            let mut stored_change = observe::EnergySum::default();
            for (index, ((_, old_cell), (_, new_cell))) in
                self.cells.iter().zip(dst.cells.iter()).enumerate()
            {
                if index % 256 == 0 {
                    checkpoint()?;
                }
                let change = finite(
                    new_cell.mass_kg * finite(new_cell.specific_h_j_kg - old_cell.specific_h_j_kg)?,
                )?;
                thermal_change.add(change)?;
                stored_change.add(change)?;
            }
            finite(dst.energy_j())?;
            audit.stored_energy_change_j = stored_change.value()?;
            finite(dst.mass_kg())?;
            audit.external_heat_j = external_heat.value()?;
            thermal_change.add_scaled(&external_heat, -1.0)?;
            audit.residual_j = thermal_change.value()?;
            if audit.residual_j.abs() > config.energy_tolerance_j {
                return Err(DepositionError::EnergyBalance(audit.residual_j));
            }
            checkpoint()?;
            Ok((audit, took_j, took_terms_j))
        })();
        Some(result)
    }
}

/// Words one cell, one link, and one link with the pair of areas it covers
/// take in [`DepositionSimulation::state_words`].
const CELL_WORDS: usize = 21;
const LINK_WORDS: usize = 5;
const PATCH_WORDS: usize = LINK_WORDS + 2;

/// A boundary as seven words: the reservoir behind a tag, zeros where there
/// is none.
fn boundary_words(boundary: &Boundary, words: &mut Vec<u64>) {
    let Boundary {
        ambient_k,
        htc_w_m2_k,
        reservoir,
        source_w,
    } = boundary;
    words.extend([ambient_k.to_bits(), htc_w_m2_k.to_bits()]);
    match reservoir {
        None => words.extend([0; 4]),
        Some(Reservoir {
            area_m2,
            conductance_w_k,
            temperature_k,
        }) => words.extend([
            1,
            area_m2.to_bits(),
            conductance_w_k.to_bits(),
            temperature_k.to_bits(),
        ]),
    }
    words.push(source_w.to_bits());
}

/// Every field of a cell, as [`CELL_WORDS`] words.
fn cell_words(cell: &DepositedCell, words: &mut Vec<u64>) {
    let DepositedCell {
        id,
        segment_id,
        body_id,
        material_id,
        mass_kg,
        specific_h_j_kg,
        geometry,
        boundary,
    } = cell;
    let CellGeometry {
        start_m,
        end_m,
        volume_m3,
        surface_area_m2,
    } = geometry;
    words.extend([id.0, *segment_id, *body_id, material_id.0]);
    words.extend([mass_kg.to_bits(), specific_h_j_kg.to_bits()]);
    words.extend(start_m.iter().chain(end_m).map(|x| x.to_bits()));
    words.extend([volume_m3.to_bits(), surface_area_m2.to_bits()]);
    boundary_words(boundary, words);
}

/// Every field of a link, as [`LINK_WORDS`] words.
fn link_words(link: &ThermalLink, words: &mut Vec<u64>) {
    let ThermalLink {
        id,
        a,
        b,
        area_m2,
        conductance_w_k,
    } = link;
    words.extend([*id, a.0, b.0]);
    words.extend([area_m2.to_bits(), conductance_w_k.to_bits()]);
}

/// The cell [`cell_words`] wrote, or `None` for words it never writes.
fn cell_from(words: &[u64; CELL_WORDS]) -> Option<DepositedCell> {
    let real = |index: usize| f64::from_bits(words[index]);
    let reservoir = match words[16..20] {
        [0, 0, 0, 0] => None,
        [1, ..] => Some(Reservoir {
            area_m2: real(17),
            conductance_w_k: real(18),
            temperature_k: real(19),
        }),
        _ => return None,
    };
    Some(DepositedCell {
        id: CellId(words[0]),
        segment_id: words[1],
        body_id: words[2],
        material_id: MaterialId(words[3]),
        mass_kg: real(4),
        specific_h_j_kg: real(5),
        geometry: CellGeometry {
            start_m: [real(6), real(7), real(8)],
            end_m: [real(9), real(10), real(11)],
            volume_m3: real(12),
            surface_area_m2: real(13),
        },
        boundary: Boundary {
            ambient_k: real(14),
            htc_w_m2_k: real(15),
            reservoir,
            source_w: real(20),
        },
    })
}

impl DepositionSimulation<'_> {
    /// Append the words that name the timeline this simulation is on: its
    /// budget, each law by its [`ThermalLaw::caloric_identity`] with its
    /// storage basis and its admitted slope bound, and every scheduled event
    /// with every field. Returns false, appending nothing, when a law has no
    /// caloric identity: words for part of a timeline would name two alike.
    ///
    /// The name of a law is its author's: two laws with one caloric identity
    /// are taken to give one temperature at every energy and to admit the
    /// same cells. Where the simulation stands on the timeline (its time,
    /// cells and links) is not part of the name; `state_words` writes that.
    #[must_use]
    pub fn identity_words(&self, words: &mut Vec<u64>) -> bool {
        let Self {
            // State, written by `state_words`.
            time_s: _,
            cursor: _,
            cells: _,
            links: _,
            covered_areas: _,
            schedule,
            materials,
            material_temperature_slopes,
            budget,
        } = self;
        let DepositionBudget {
            max_cells,
            max_links,
            max_events,
            max_substeps,
        } = budget;
        let kept = words.len();
        words.push(u64::from_le_bytes(*b"timeline"));
        words.extend([max_cells, max_links, max_events, max_substeps].map(|limit| *limit as u64));
        words.push(materials.len() as u64);
        for (id, law) in materials.iter() {
            let Some(name) = law.caloric_identity() else {
                words.truncate(kept);
                return false;
            };
            let basis = match law.storage_basis() {
                ThermalStorageBasis::Enthalpy => 0,
                ThermalStorageBasis::InternalEnergy => 1,
                ThermalStorageBasis::DeclaredSensibleStorage => 2,
            };
            words.extend([id.0, basis]);
            let (chunks, _) = name.as_chunks::<8>();
            words.extend(chunks.iter().map(|chunk| u64::from_le_bytes(*chunk)));
            words.push(material_temperature_slopes[id].to_bits());
        }
        words.push(schedule.len() as u64);
        for TimedEvent { time_s, event } in schedule.iter() {
            words.push(time_s.to_bits());
            match event {
                Event::Birth(cell) => {
                    words.push(0);
                    cell_words(cell, words);
                }
                Event::Contact(link) => {
                    words.push(1);
                    link_words(link, words);
                }
                Event::Separation(id) => words.extend([2, *id]),
                Event::Boundary(cell, boundary) => {
                    words.extend([3, cell.0]);
                    boundary_words(boundary, words);
                }
            }
        }
        true
    }

    /// Whether `other` is on this simulation's timeline: the same schedule,
    /// laws and slope bounds (the shared values themselves, as every state
    /// the owner derives from a simulation keeps them) under an equal budget.
    #[must_use]
    pub fn shares_timeline(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.schedule, &other.schedule)
            && Rc::ptr_eq(&self.materials, &other.materials)
            && Rc::ptr_eq(
                &self.material_temperature_slopes,
                &other.material_temperature_slopes,
            )
            && self.budget == other.budget
    }

    /// Append where this simulation stands on its timeline: its time, its
    /// schedule cursor, every active cell with every field, and every link
    /// with every field and the area it covers on each side.
    pub fn state_words(&self, words: &mut Vec<u64>) {
        let Self {
            time_s,
            cursor,
            cells,
            links,
            // Read through `contact_areas`, the owner's own reader: the pair
            // stored for a link, or the link's area on both sides.
            covered_areas: _,
            // The timeline, named by `identity_words`.
            schedule: _,
            materials: _,
            material_temperature_slopes: _,
            budget: _,
        } = self;
        words.extend([time_s.to_bits(), *cursor as u64, cells.len() as u64]);
        for cell in cells.values() {
            cell_words(cell, words);
        }
        words.push(links.len() as u64);
        for link in links.values() {
            link_words(link, words);
            words.extend(self.contact_areas(link).map(f64::to_bits));
        }
    }

    /// The simulation on this one's timeline that stands where
    /// [`Self::state_words`] wrote `words`, or `None`.
    ///
    /// Only the schedule, the laws, the slope bounds and the budget come
    /// from `self`; the time, the cursor, the cells, the links and their
    /// covered areas all come from `words`. Each cell is admitted as a birth
    /// is and each link as a contact is, by the owner's own admission, so
    /// what that refuses is refused here: an unknown material, a cell its
    /// law's `validate_cell` or temperature refuses, a link to a missing
    /// cell, more than the budget, contacts beyond a cell's surface. Also
    /// refused: words too few or too many, a time that is not a time, and a
    /// cursor past the schedule or past an event later than the time.
    ///
    /// Admission is the owner's code and may do more than insert. So the
    /// state built is written again at the end, and it is returned only if
    /// that gives `words` back, every one: a cell or a link out of the order
    /// the owner keeps them in, a covered pair the owner would not store,
    /// and anything admission changed are all refused there.
    #[must_use]
    pub fn restored(&self, words: &[u64]) -> Option<Self> {
        let (&[time, cursor, cell_count], rest) = words.split_first_chunk()?;
        let time_s = f64::from_bits(time);
        let cursor = usize::try_from(cursor).ok()?;
        let behind = self.schedule.get(..cursor)?;
        if !nonnegative(time_s) || behind.last().is_some_and(|event| event.time_s > time_s) {
            return None;
        }
        let cell_count = usize::try_from(cell_count).ok()?;
        let (cells, rest) = rest.split_at_checked(cell_count.checked_mul(CELL_WORDS)?)?;
        let (&link_count, links) = rest.split_first()?;
        let link_count = usize::try_from(link_count).ok()?;
        let (links, []) = links.as_chunks::<PATCH_WORDS>() else {
            return None;
        };
        if links.len() != link_count {
            return None;
        }
        let mut next = Self {
            time_s,
            cursor,
            schedule: Rc::clone(&self.schedule),
            materials: Rc::clone(&self.materials),
            material_temperature_slopes: Rc::clone(&self.material_temperature_slopes),
            cells: BTreeMap::new(),
            links: BTreeMap::new(),
            covered_areas: BTreeMap::new(),
            budget: self.budget,
        };
        // The admissions below book incoming mass and energy; a restored
        // state receives none, so this audit is dropped.
        let mut audit = EnergyAudit {
            incoming_mass_kg: 0.0,
            incoming_energy_j: 0.0,
            external_heat_j: 0.0,
            stored_energy_change_j: 0.0,
            residual_j: 0.0,
            substeps: 0,
            events: 0,
        };
        for chunk in cells.as_chunks::<CELL_WORDS>().0 {
            let cell = cell_from(chunk)?;
            next.apply(Event::Birth(cell), &mut audit).ok()?;
        }
        for &[id, a, b, area, conductance, on_a, on_b] in links {
            let link = ThermalLink {
                id,
                a: CellId(a),
                b: CellId(b),
                area_m2: f64::from_bits(area),
                conductance_w_k: f64::from_bits(conductance),
            };
            let covered_area_m2 = [on_a, on_b].map(f64::from_bits);
            next.insert_contact_patch(ContactPatch {
                link,
                covered_area_m2,
            })
            .ok()?;
        }
        let mut rebuilt = Vec::with_capacity(words.len());
        next.state_words(&mut rebuilt);
        (rebuilt == words).then_some(next)
    }
}

struct HeatRates {
    temperatures: BTreeMap<CellId, f64>,
    // Compensation survives observer sources and conservative transfers;
    // only the final consumer rounds a physical net power to f64.
    watts: BTreeMap<CellId, observe::EnergySum>,
    external_w: observe::EnergySum,
    explicit_dt_s: f64,
}

fn validate_boundary(b: Boundary) -> Result<(), DepositionError> {
    if !positive(b.ambient_k)
        || !nonnegative(b.htc_w_m2_k)
        || !b.source_w.is_finite()
        || b.reservoir.is_some_and(|r| {
            !nonnegative(r.area_m2) || !nonnegative(r.conductance_w_k) || !positive(r.temperature_k)
        })
    {
        return Err(DepositionError::InvalidInput(
            "invalid thermal boundary in SI units",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;


    #[test]
    fn series_conduction_retains_both_layers_and_explicit_insulation() {
        let g = series_conductance_w_k(6.0, [0.25, 0.5], [12.0, 10.0]).unwrap();
        close(g, 6.0 / (0.25 / 12.0 + 0.5 / 10.0), 1e-12);
        assert_eq!(series_conductance_w_k(0.0, [1.0; 2], [1.0; 2]), Ok(0.0));
        assert_eq!(series_conductance_w_k(1.0, [1.0; 2], [0.0, 1.0]), Ok(0.0));
        assert!(series_conductance_w_k(0.0, [f64::NAN, 1.0], [0.0, 1.0]).is_err());
        assert!(series_conductance_w_k(1.0, [1.0; 2], [-1.0, 1.0]).is_err());
        assert!(series_conductance_w_k(1.0, [f64::MIN_POSITIVE; 2], [f64::MAX; 2],).is_err());
    }

    #[test]
    fn contact_resistance_composes_once_with_bulk_and_checks_insulated_inputs() {
        let bulk = series_conductance_w_k(6.0, [0.25, 0.5], [12.0, 10.0]).unwrap();
        let zero = series_contact_conductance_w_k(6.0, [0.25, 0.5], [12.0, 10.0], 0.0).unwrap();
        assert_eq!(bulk.to_bits(), zero.to_bits());
        let contact = series_contact_conductance_w_k(6.0, [0.25, 0.5], [12.0, 10.0], 0.1).unwrap();
        close(
            1.0 / contact,
            0.25 / (6.0 * 12.0) + 0.5 / (6.0 * 10.0) + 0.1 / 6.0,
            1e-14,
        );
        assert!(contact < bulk);
        assert_eq!(
            series_contact_conductance_w_k(0.0, [1.0; 2], [1.0; 2], 0.1),
            Ok(0.0)
        );
        for invalid in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(series_contact_conductance_w_k(0.0, [1.0; 2], [1.0; 2], invalid).is_err());
        }
    }

    struct Sensible;
    impl ThermalLaw for Sensible {
        fn temperature_k(&self, h: f64) -> Result<f64, DepositionError> {
            if !(0.0..=1_000_000.0).contains(&h) {
                return Err(DepositionError::MaterialDomain);
            }
            Ok(300.0 + h / 2000.0)
        }
        fn maximum_temperature_slope(&self) -> f64 {
            1.0 / 2000.0
        }
    }
    static LAW: Sensible = Sensible;
    fn budget() -> DepositionBudget {
        DepositionBudget {
            max_cells: 10_000,
            max_links: 10_000,
            max_events: 30_000,
            max_substeps: 100_000,
        }
    }
    fn config(dt: f64) -> StepConfig {
        StepConfig {
            max_dt_s: dt,
            energy_tolerance_j: 1e-8,
        }
    }
    fn boundary(htc: f64) -> Boundary {
        Boundary {
            ambient_k: 300.0,
            htc_w_m2_k: htc,
            reservoir: None,
            source_w: 0.0,
        }
    }
    fn cell(id: u64, h: f64) -> DepositedCell {
        DepositedCell {
            id: CellId(id),
            segment_id: id,
            body_id: 1,
            material_id: MaterialId(7),
            mass_kg: 0.001,
            specific_h_j_kg: h,
            geometry: CellGeometry {
                start_m: [0.0, 0.0, id as f64 * 0.0002],
                end_m: [0.01, 0.0, id as f64 * 0.0002],
                volume_m3: 1e-6,
                surface_area_m2: 0.001,
            },
            boundary: boundary(0.0),
        }
    }
    fn event(t: f64, event: Event) -> TimedEvent {
        TimedEvent { time_s: t, event }
    }
    fn birth(t: f64, id: u64, h: f64) -> TimedEvent {
        event(t, Event::Birth(cell(id, h)))
    }
    fn link(a: u64, b: u64) -> ThermalLink {
        ThermalLink {
            id: a,
            a: CellId(a),
            b: CellId(b),
            area_m2: 0.0002,
            conductance_w_k: 0.2,
        }
    }
    fn simulation(events: Vec<TimedEvent>) -> DepositionSimulation<'static> {
        DepositionSimulation::new(events, &[(MaterialId(7), &LAW)], budget()).unwrap()
    }
    fn run(
        sim: &DepositionSimulation<'static>,
        t: f64,
        dt: f64,
    ) -> (DepositionSimulation<'static>, EnergyAudit) {
        sim.advance_to(t, config(dt), || Ok(())).unwrap()
    }
    fn close(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() <= tol, "{a} != {b}");
    }


    #[test]
    fn shared_authored_inputs_preserve_independent_enthalpy_branches_and_events() {
        use super::backward_euler::{BackwardEulerStep, StepCoefficients};

        let mut heated = cell(1, 200_000.0);
        heated.boundary.source_w = 2.0;
        let initial = run(&simulation(vec![
            event(0.0, Event::Birth(heated)),
            birth(1.0, 2, 100_000.0),
            event(1.0, Event::Contact(link(1, 2))),
            event(2.0, Event::Boundary(CellId(1), boundary(0.0))),
        ]), 0.0, 0.25).0;
        let clone = initial.clone();
        let (middle, first_audit) = run(&initial, 1.0, 0.25);
        let (split, second_audit) = run(&middle, 2.0, 0.25);
        let (whole, whole_audit) = run(&initial, 2.0, 0.25);
        for candidate in [&clone, &middle, &split, &whole] {
            assert!(Rc::ptr_eq(&initial.schedule, &candidate.schedule));
            assert!(Rc::ptr_eq(&initial.materials, &candidate.materials));
            assert!(Rc::ptr_eq(&initial.material_temperature_slopes,
                &candidate.material_temperature_slopes));
        }
        // The birth at the split point is activated without being aged.
        assert_eq!(middle.cells()[&CellId(2)].specific_h_j_kg, 100_000.0);
        assert_eq!(split.cells(), whole.cells());
        assert_eq!(split.links(), whole.links());
        assert_eq!(split.cursor, whole.cursor);
        close(first_audit.external_heat_j + second_audit.external_heat_j,
            whole_audit.external_heat_j, 1e-12);
        assert_eq!(initial.time_s(), 0.0);
        assert_eq!(initial.cursor, 1);
        assert_eq!(initial.cells().len(), 1);
        assert!(initial.links().is_empty());
        assert_eq!(initial.cells()[&CellId(1)].specific_h_j_kg, 200_000.0);
        assert_eq!(initial.cells()[&CellId(1)].boundary.source_w, 2.0);

        // Refuse at the final cancellation gate, after all candidate work.
        let mut polls = 0usize;
        let (counted, counted_audit) = initial.advance_to(2.0, config(0.25), || {
            polls += 1;
            Ok(())
        }).unwrap();
        let mut cancelled_polls = 0usize;
        assert!(matches!(initial.advance_to(2.0, config(0.25), || {
            cancelled_polls += 1;
            if cancelled_polls == polls { Err(DepositionError::Cancelled) } else { Ok(()) }
        }), Err(DepositionError::Cancelled)));
        let (retry, retry_audit) = run(&initial, 2.0, 0.25);
        assert_eq!(retry.cells(), counted.cells());
        assert_eq!(retry_audit, counted_audit);
        assert_eq!(initial.cursor, 1);
        assert_eq!(initial.time_s(), 0.0);

        // Implicit endpoint candidates share the same inputs while accepting
        // an independent enthalpy and clock, through the original heat owner.
        let step = BackwardEulerStep::new(&initial, 0.25, || Ok(())).unwrap();
        let trial = step.evaluate(&[0.5], |candidate| {
            assert!(Rc::ptr_eq(&initial.schedule, &candidate.schedule));
            assert!(Rc::ptr_eq(&initial.materials, &candidate.materials));
            assert!(Rc::ptr_eq(&initial.material_temperature_slopes,
                &candidate.material_temperature_slopes));
            Ok::<_, DepositionError>(StepCoefficients {
                sources_w: BTreeMap::new(),
                conductances_w_k: BTreeMap::new(),
                payload: (),
            })
        }, || Ok(())).unwrap();
        let (accepted, (), audit) = trial.accept(0.0, 0.0, || Ok(())).unwrap();
        assert_eq!(accepted.time_s(), 0.25);
        assert_eq!(accepted.cells()[&CellId(1)].specific_h_j_kg, 200_500.0);
        assert_eq!(audit.external_heat_j, 0.5);
        assert_eq!(audit.residual_j, 0.0);
        assert_eq!(initial.time_s(), 0.0);
        assert_eq!(initial.cells()[&CellId(1)].specific_h_j_kg, 200_000.0);
    }

    #[test]
    fn compensated_heat_opposing_baths_preserve_latent_storage() {
        // A manufactured sharp phase interval: h/L is liquid fraction and
        // temperature stays at 310 K throughout the admitted chart. The large
        // exactly representable bath powers expose loss of the 1 W source.
        struct Plateau;
        impl ThermalLaw for Plateau {
            fn temperature_k(&self, h: f64) -> Result<f64, DepositionError> {
                if (0.0..=100.0).contains(&h) {
                    Ok(310.0)
                } else {
                    Err(DepositionError::MaterialDomain)
                }
            }
            fn maximum_temperature_slope(&self) -> f64 { 0.0 }
        }
        let large = 9_007_199_254_740_992.0;
        let mut body = cell(1, 40.0);
        body.mass_kg = 1.0;
        body.geometry.surface_area_m2 = 2.0;
        body.boundary = Boundary {
            ambient_k: 311.0,
            htc_w_m2_k: large,
            reservoir: Some(Reservoir {
                area_m2: 1.0,
                conductance_w_k: large,
                temperature_k: 309.0,
            }),
            source_w: 1.0,
        };
        let sim = DepositionSimulation::new(
            vec![event(0.0, Event::Birth(body))],
            &[(MaterialId(7), &Plateau)],
            budget(),
        ).unwrap();
        let old = sim.advance_to(0.0, config(1.0), || Ok(())).unwrap().0;
        let balance = old.power_balance_observed(&(), || Ok(())).unwrap();
        assert_eq!(balance.net_power_w[&CellId(1)], 1.0);
        assert_eq!(balance.external_power_w, 1.0);
        let (next, audit) = old.advance_to(1.0, config(1.0), || Ok(())).unwrap();
        assert_eq!(next.temperature_k(CellId(1)).unwrap(), 310.0);
        assert_eq!(next.cells()[&CellId(1)].specific_h_j_kg, 41.0);
        close(next.cells()[&CellId(1)].specific_h_j_kg / 100.0, 0.41, 1e-15);
        assert_eq!(audit.external_heat_j, 1.0);
        assert_eq!(audit.stored_energy_change_j, 1.0);
        assert_eq!(audit.residual_j, 0.0);
        assert_eq!(audit.substeps, 1);
        assert_eq!(old.cells()[&CellId(1)].specific_h_j_kg, 40.0);
    }

    #[test]
    fn compensated_heat_link_id_order_retains_small_internal_flux() {
        let large = 9_007_199_254_740_992.0;
        for ids in [[10, 11, 12], [10, 12, 11], [11, 10, 12],
            [11, 12, 10], [12, 10, 11], [12, 11, 10]] {
            let mut events = vec![
                birth(0.0, 1, 200_000.0), // 400 K
                birth(0.0, 2, 202_000.0), // 401 K
                birth(0.0, 3, 202_000.0), // 401 K
                birth(0.0, 4, 198_000.0), // 399 K
            ];
            for (index, (neighbor, conductance)) in [(2, large), (3, 1.0), (4, large)]
                .into_iter().enumerate() {
                events.push(event(0.0, Event::Contact(ThermalLink {
                    id: ids[index],
                    a: CellId(1),
                    b: CellId(neighbor),
                    area_m2: 0.0002,
                    conductance_w_k: conductance,
                })));
            }
            let old = run(&simulation(events), 0.0, 1.0).0;
            let balance = old.power_balance_observed(&(), || Ok(())).unwrap();
            assert_eq!(balance.net_power_w[&CellId(1)], 1.0, "link IDs: {ids:?}");
            assert_eq!(balance.net_power_w[&CellId(2)], -large);
            assert_eq!(balance.net_power_w[&CellId(3)], -1.0);
            assert_eq!(balance.net_power_w[&CellId(4)], large);
            assert_eq!(balance.external_power_w, 0.0);
        }
    }

    #[test]
    fn compensated_heat_generated_source_survives_later_directed_transfer() {
        #[derive(Clone)]
        struct Channels;
        impl DepositionObserver for Channels {
            type Error = DepositionError;
            fn sources(&mut self, _: &DepositionSimulation<'_>,
                _: &mut dyn FnMut() -> Result<(), DepositionError>)
                -> Result<BTreeMap<CellId, f64>, DepositionError> {
                Ok([(CellId(1), 1.0)].into())
            }
            fn heat_transfers(&mut self, _: &DepositionSimulation<'_>,
                _: &mut dyn FnMut() -> Result<(), DepositionError>)
                -> Result<Vec<HeatTransfer>, DepositionError> {
                Ok(vec![HeatTransfer {
                    a: CellId(1), b: CellId(2), power_w: 9_007_199_254_740_992.0,
                }])
            }
            fn event(&mut self, _: &Event, _: &DepositionSimulation<'_>)
                -> Result<(), DepositionError> { Ok(()) }
            fn step(&mut self, _: f64, _: f64, _: &BTreeMap<CellId, f64>,
                _: &DepositionSimulation<'_>,
                _: &mut dyn FnMut() -> Result<(), DepositionError>)
                -> Result<(), DepositionError> { Ok(()) }
        }
        let mut a = cell(1, 200_000.0);
        let mut b = cell(2, 200_000.0);
        a.mass_kg = 1.0;
        b.mass_kg = 1.0;
        a.boundary.source_w = 9_007_199_254_740_992.0;
        b.boundary.source_w = -a.boundary.source_w;
        let old = run(&simulation(vec![event(0.0, Event::Birth(a)),
            event(0.0, Event::Birth(b))]), 0.0, 1.0).0;
        let balance = old.power_balance_observed(&Channels, || Ok(())).unwrap();
        assert_eq!(balance.net_power_w[&CellId(1)], 1.0);
        assert_eq!(balance.net_power_w[&CellId(2)], 0.0);
        assert_eq!(balance.external_power_w, 1.0);
        let (next, _, audit) = old.advance_observed(&Channels, 1.0, config(1.0), || Ok(())).unwrap();
        assert_eq!(next.cells()[&CellId(1)].specific_h_j_kg, 200_001.0);
        assert_eq!(next.cells()[&CellId(2)].specific_h_j_kg, 200_000.0);
        assert_eq!(audit.external_heat_j, 1.0);
        assert_eq!(audit.stored_energy_change_j, 1.0);
        assert_eq!(audit.residual_j, 0.0);
        assert_eq!(next.cells()[&CellId(1)].boundary, old.cells()[&CellId(1)].boundary);
    }

    #[test]
    fn compensated_heat_external_ledger_retains_input_across_opposing_substeps() {
        let large = 9_007_199_254_740_992.0;
        let mut a = cell(1, 200_000.0);
        let mut b = cell(2, 200_000.0);
        a.mass_kg = large;
        b.mass_kg = 1.0;
        a.boundary.source_w = large;
        let mut weak = boundary(0.0);
        weak.source_w = 1.0;
        let mut cooling = boundary(0.0);
        cooling.source_w = -large;
        let sim = simulation(vec![
            event(0.0, Event::Birth(a)), event(0.0, Event::Birth(b)),
            event(1.0, Event::Boundary(CellId(1), boundary(0.0))),
            event(1.0, Event::Boundary(CellId(2), weak)),
            event(2.0, Event::Boundary(CellId(1), cooling)),
            event(2.0, Event::Boundary(CellId(2), boundary(0.0))),
        ]);
        let strict = StepConfig { max_dt_s: 1.0, energy_tolerance_j: 0.0 };
        let old = sim.advance_to(0.0, strict, || Ok(())).unwrap().0;
        let (next, audit) = old.advance_to(3.0, strict, || Ok(())).unwrap();
        // The large body returns to its original state. The small body's
        // one joule must survive both the spatial and temporal reductions.
        assert_eq!(next.cells()[&CellId(1)].specific_h_j_kg, 200_000.0);
        assert_eq!(next.cells()[&CellId(2)].specific_h_j_kg, 200_001.0);
        assert_eq!(audit.external_heat_j, 1.0);
        assert_eq!(audit.stored_energy_change_j, 1.0);
        assert_eq!(audit.residual_j, 0.0);
        assert_eq!(audit.substeps, 3);
    }

    #[test]
    fn compensated_heat_explicit_local_power_losses_cannot_cancel() {
        let large = 9_007_199_254_740_992.0;
        let mut a = cell(1, 200_000.0);
        let mut b = cell(2, 200_000.0);
        for c in [&mut a, &mut b] {
            c.mass_kg = large;
            c.geometry.surface_area_m2 = 1.0;
            c.boundary.htc_w_m2_k = 1.0;
        }
        a.boundary.source_w = large;
        a.boundary.ambient_k = 401.0;
        b.boundary.source_w = -large;
        b.boundary.ambient_k = 399.0;
        let old = run(&simulation(vec![event(0.0, Event::Birth(a)),
            event(0.0, Event::Birth(b))]), 0.0, 1.0).0;
        assert!(matches!(old.advance_to(1.0, config(1.0), || Ok(())),
            Err(DepositionError::Arithmetic)));
        assert_eq!(old.time_s(), 0.0);
        assert_eq!(old.cells()[&CellId(1)].specific_h_j_kg, 200_000.0);
        let (_, audit) = old.advance_to(1.0,
            StepConfig { max_dt_s: 1.0, energy_tolerance_j: 4.0 }, || Ok(()),
        ).unwrap();
        assert_eq!(audit.external_heat_j, 0.0);
        assert_eq!(audit.residual_j, 0.0);
    }

    #[test]
    fn immutable_material_slopes_are_reused_across_cells_steps_and_checkpoints() {
        struct CountedLaw(std::cell::Cell<usize>);
        impl ThermalLaw for CountedLaw {
            fn temperature_k(&self, h: f64) -> Result<f64, DepositionError> {
                LAW.temperature_k(h)
            }
            fn maximum_temperature_slope(&self) -> f64 {
                self.0.set(self.0.get() + 1);
                LAW.maximum_temperature_slope()
            }
        }
        let laws = [
            CountedLaw(std::cell::Cell::new(0)),
            CountedLaw(std::cell::Cell::new(0)),
        ];
        let mut other = cell(2, 400_000.0);
        other.material_id = MaterialId(8);
        let schedule = vec![
            birth(0.0, 1, 0.0),
            event(0.0, Event::Birth(other)),
            event(0.0, Event::Contact(link(1, 2))),
            event(0.5, Event::Boundary(CellId(2), boundary(100.0))),
        ];
        let mut counted = DepositionSimulation::new(
            schedule.clone(),
            &[(MaterialId(7), &laws[0]), (MaterialId(8), &laws[1])],
            budget(),
        )
        .unwrap();
        let mut reference = DepositionSimulation::new(
            schedule,
            &[(MaterialId(7), &LAW), (MaterialId(8), &LAW)],
            budget(),
        )
        .unwrap();
        assert!(laws.iter().all(|law| law.0.get() == 1));
        for target in [0.5, 1.0] {
            let (next, audit) = counted.advance_to(target, config(0.01), || Ok(())).unwrap();
            let (expected, expected_audit) =
                reference.advance_to(target, config(0.01), || Ok(())).unwrap();
            assert!(audit.substeps > 1);
            assert_eq!(next.cells(), expected.cells());
            assert_eq!(next.links(), expected.links());
            assert_eq!(audit, expected_audit);
            counted = next.clone();
            reference = expected;
        }
        assert!(laws.iter().all(|law| law.0.get() == 1));
    }

    // G0: birth energy is exactly once, incoming reference mass never inferred
    // from a material's changing equilibrium density, and no cell ages at birth.
    #[test]
    fn single_bead_mass_energy_and_no_preactivation() {
        let sim = simulation(vec![birth(0.75, 1, 400_000.0)]);
        let (before, a) = run(&sim, 0.5, 9.0);
        assert!(before.cells().is_empty());
        assert_eq!(a.incoming_energy_j, 0.0);
        let (born, a) = run(&before, 0.75, 9.0);
        close(born.mass_kg(), 0.001, 1e-15);
        close(born.energy_j(), 400.0, 1e-12);
        close(born.temperature_k(CellId(1)).unwrap(), 500.0, 1e-12);
        assert_eq!(a.events, 1);
        let (same, a) = run(&born, 0.75, 9.0);
        assert_eq!(a.events, 0);
        assert_eq!(same.cells(), born.cells());
    }

    // G1: independent lumped cooling solution; timestep refinement is distinct
    // from spatial resolution. tau=m cp/(h A)=20 seconds here.
    #[test]
    fn single_bead_cooling_matches_exponential_with_first_order_refinement() {
        let mut c = cell(1, 400_000.0);
        c.boundary = boundary(100.0);
        let sim = simulation(vec![event(0.0, Event::Birth(c))]);
        let exact = 300.0 + 200.0 * (-1.0_f64).exp();
        let mut errors = Vec::new();
        for dt in [1.0, 0.5, 0.25] {
            let (s, a) = run(&sim, 20.0, dt);
            errors.push((s.temperature_k(CellId(1)).unwrap() - exact).abs());
            close(
                a.stored_energy_change_j,
                a.incoming_energy_j + a.external_heat_j,
                1e-9,
            );
        }
        assert!((1.9..2.1).contains(&(errors[0] / errors[1])));
        assert!((1.9..2.1).contains(&(errors[1] / errors[2])));
    }

    #[test]
    fn successive_layer_reheats_old_material_and_changes_exposure() {
        let sim = simulation(vec![
            birth(0.0, 1, 40_000.0),
            birth(1.0, 2, 400_000.0),
            event(1.0, Event::Contact(link(1, 2))),
            event(3.0, Event::Separation(1)),
        ]);
        let (first, _) = run(&sim, 0.9, 0.01);
        assert_eq!(first.cells().len(), 1);
        let (second, a) = run(&first, 2.0, 0.01);
        assert!(second.temperature_k(CellId(1)).unwrap() > first.temperature_k(CellId(1)).unwrap());
        close(second.exposed_area_m2(CellId(1)).unwrap(), 0.0008, 1e-15);
        close(second.energy_j(), 440.0, 1e-9);
        close(a.incoming_energy_j, 400_000.0 * 0.001, 1e-12);
        close(a.residual_j, 0.0, 1e-9);
        assert_eq!(second.cells()[&CellId(1)].segment_id, 1);
        let (separated, a) = run(&second, 3.0, 0.01);
        close(separated.exposed_area_m2(CellId(1)).unwrap(), 0.001, 1e-15);
        close(a.incoming_energy_j, 0.0, 0.0);
    }

    // G1: independent two-body fixed-domain exchange. Equal capacities C=2 J/K
    // give a temperature difference decaying as exp(-2 G t/C).
    #[test]
    fn fixed_domain_contact_limit_matches_two_body_reference() {
        let sim = simulation(vec![
            birth(0.0, 1, 0.0),
            birth(0.0, 2, 400_000.0),
            event(0.0, Event::Contact(link(1, 2))),
        ]);
        let (s, a) = run(&sim, 10.0, 0.001);
        let exact = 400.0 - 100.0 * (-2.0_f64).exp();
        close(s.temperature_k(CellId(1)).unwrap(), exact, 0.004);
        close(s.energy_j(), 400.0, 1e-8);
        close(a.external_heat_j, 0.0, 0.0);
        close(a.residual_j, 0.0, 1e-8);
    }

    #[test]
    fn cfl_subcycling_prevents_contact_temperature_overshoot() {
        let sim = simulation(vec![
            birth(0.0, 1, 0.0),
            birth(0.0, 2, 400_000.0),
            event(0.0, Event::Contact(link(1, 2))),
        ]);
        let (s, a) = run(&sim, 100.0, 1000.0);
        assert!(a.substeps > 1);
        for id in [CellId(1), CellId(2)] {
            assert!((300.0..=500.0).contains(&s.temperature_k(id).unwrap()));
        }
        close(s.energy_j(), 400.0, 1e-9);
    }

    #[test]
    fn bed_release_and_fan_change_hit_exact_timeline() {
        let mut c = cell(1, 0.0);
        c.boundary.reservoir = Some(Reservoir {
            area_m2: 0.0004,
            conductance_w_k: 0.1,
            temperature_k: 400.0,
        });
        let sim = simulation(vec![
            event(0.0, Event::Birth(c)),
            event(0.35, Event::Boundary(CellId(1), boundary(100.0))),
        ]);
        let (released, _) = run(&sim, 0.35, 0.2);
        assert!(released.temperature_k(CellId(1)).unwrap() > 300.0);
        assert_eq!(released.time_s(), 0.35);
        close(released.exposed_area_m2(CellId(1)).unwrap(), 0.001, 1e-15);
        let (cooled, a) = run(&released, 1.0, 0.2);
        assert!(
            cooled.temperature_k(CellId(1)).unwrap() < released.temperature_k(CellId(1)).unwrap()
        );
        assert!(a.external_heat_j < 0.0);
    }

    // G3: partitioning a uniform bead changes spatial cell count but not its
    // mass, energy or temperature. This proves this uniform limit only.
    #[test]
    fn uniform_bead_spatial_partition_preserves_solution() {
        let mut final_t = Vec::new();
        for count in [1, 2, 8] {
            let events = (0..count)
                .map(|id| {
                    let mut c = cell(id, 400_000.0);
                    c.mass_kg /= count as f64;
                    c.geometry.volume_m3 /= count as f64;
                    c.geometry.surface_area_m2 /= count as f64;
                    c.boundary = boundary(100.0);
                    event(0.0, Event::Birth(c))
                })
                .collect();
            let (s, a) = run(&simulation(events), 10.0, 0.05);
            close(s.mass_kg(), 0.001, 1e-15);
            close(a.incoming_energy_j, 400.0, 1e-10);
            final_t.push(s.temperature_k(CellId(0)).unwrap());
        }
        close(final_t[0], final_t[1], 1e-10);
        close(final_t[0], final_t[2], 1e-10);
    }

    // G1: insulated 1-D strip, cell-centred cosine mode. Unlike the uniform
    // partition test this exercises a spatial temperature gradient. Conductance
    // is k*A/dx, mass is rho*A*dx; continuum alpha=k/(rho*cp).
    #[test]
    fn nonuniform_strip_spatial_refinement_matches_diffusion_mode() {
        let length_m = 0.01;
        let cross_section_m2 = 1e-6;
        let density_kg_m3 = 1000.0;
        let conductivity_w_m_k = 0.2;
        let cp_j_kg_k = 2000.0;
        let end_s = 10.0;
        let alpha = conductivity_w_m_k / (density_kg_m3 * cp_j_kg_k);
        let mut errors = Vec::new();
        for count in [4, 8, 16] {
            let dx = length_m / f64::from(count);
            let mut events = Vec::new();
            for i in 0..count {
                let x = (f64::from(i) + 0.5) * dx;
                let initial_t = 400.0 + 50.0 * (std::f64::consts::PI * x / length_m).cos();
                let mut c = cell(i as u64, cp_j_kg_k * (initial_t - 300.0));
                c.mass_kg = density_kg_m3 * cross_section_m2 * dx;
                c.geometry.start_m = [f64::from(i) * dx, 0.0, 0.0];
                c.geometry.end_m = [(f64::from(i) + 1.0) * dx, 0.0, 0.0];
                c.geometry.volume_m3 = cross_section_m2 * dx;
                c.geometry.surface_area_m2 = 2.0 * cross_section_m2 + 0.004 * dx;
                events.push(event(0.0, Event::Birth(c)));
            }
            for i in 1..count {
                let mut l = link((i - 1) as u64, i as u64);
                l.area_m2 = cross_section_m2;
                l.conductance_w_k = conductivity_w_m_k * cross_section_m2 / dx;
                events.push(event(0.0, Event::Contact(l)));
            }
            let (s, a) = run(&simulation(events.clone()), end_s, 0.001);
            let (finer_time, _) = run(&simulation(events), end_s, 0.0005);
            let amplitude =
                50.0 * (-alpha * (std::f64::consts::PI / length_m).powi(2) * end_s).exp();
            let mut error: f64 = 0.0;
            let mut time_change: f64 = 0.0;
            for i in 0..count {
                let x = (f64::from(i) + 0.5) * dx;
                let exact = 400.0 + amplitude * (std::f64::consts::PI * x / length_m).cos();
                let t = s.temperature_k(CellId(i as u64)).unwrap();
                error = error.max((t - exact).abs());
                time_change = time_change
                    .max((t - finer_time.temperature_k(CellId(i as u64)).unwrap()).abs());
            }
            assert!(
                time_change < error * 0.01,
                "time error must not mask spatial error"
            );
            close(a.residual_j, 0.0, 1e-10);
            errors.push(error);
        }
        for pair in errors.windows(2) {
            assert!(
                (3.5..4.5).contains(&(pair[0] / pair[1])),
                "errors={errors:?}"
            );
        }
    }

    // An independently specified piecewise enthalpy plateau checks that the
    // network carries h, rather than replacing it by temperature/cp storage.
    #[test]
    fn latent_plateau_stores_energy_before_temperature_rises() {
        struct Plateau;
        impl ThermalLaw for Plateau {
            fn temperature_k(&self, h: f64) -> Result<f64, DepositionError> {
                if !(0.0..=400_000.0).contains(&h) {
                    return Err(DepositionError::MaterialDomain);
                }
                Ok(if h < 100_000.0 {
                    300.0 + h / 2000.0
                } else if h <= 200_000.0 {
                    350.0
                } else {
                    350.0 + (h - 200_000.0) / 2000.0
                })
            }
            fn maximum_temperature_slope(&self) -> f64 {
                0.0005
            }
        }
        let law = Plateau;
        let mut c = cell(1, 100_000.0);
        c.boundary.source_w = 10.0;
        let s = DepositionSimulation::new(
            vec![event(0.0, Event::Birth(c))],
            &[(MaterialId(7), &law)],
            budget(),
        )
        .unwrap();
        let (middle, a) = s.advance_to(5.0, config(0.125), || Ok(())).unwrap();
        close(middle.temperature_k(CellId(1)).unwrap(), 350.0, 1e-12);
        close(middle.cells()[&CellId(1)].specific_h_j_kg, 150_000.0, 1e-8);
        close(a.external_heat_j, 50.0, 1e-10);
        let (after, a) = middle.advance_to(15.0, config(0.125), || Ok(())).unwrap();
        close(after.temperature_k(CellId(1)).unwrap(), 375.0, 1e-10);
        close(a.residual_j, 0.0, 1e-10);
    }

    #[test]
    fn cancelled_trial_and_exhausted_work_do_not_commit_births() {
        let sim = simulation(vec![birth(0.0, 1, 0.0), birth(0.5, 2, 400_000.0)]);
        let mut calls = 0;
        let err = sim.advance_to(1.0, config(0.1), || {
            calls += 1;
            if calls > 15 {
                Err(DepositionError::Cancelled)
            } else {
                Ok(())
            }
        });
        assert!(matches!(err, Err(DepositionError::Cancelled)));
        assert_eq!(sim.time_s(), 0.0);
        assert!(sim.cells().is_empty());
        let (restarted, a) = run(&sim, 1.0, 0.1);
        assert_eq!(a.events, 2);
        close(restarted.mass_kg(), 0.002, 1e-15);
        let mut limited = sim.clone();
        limited.budget.max_substeps = 1;
        assert!(matches!(
            limited.advance_to(1.0, config(0.1), || Ok(())),
            Err(DepositionError::Budget("thermal substeps"))
        ));
        assert!(limited.cells().is_empty());
    }

    #[test]
    fn checkpoint_restart_replays_identical_step_grid() {
        let sim = simulation(vec![
            birth(0.0, 1, 40_000.0),
            birth(1.0, 2, 400_000.0),
            event(1.0, Event::Contact(link(1, 2))),
        ]);
        let (whole, _) = run(&sim, 2.0, 0.125);
        let (mid, _) = run(&sim, 1.0, 0.125);
        let checkpoint = mid.clone();
        let (resumed, _) = run(&checkpoint, 2.0, 0.125);
        assert_eq!(whole.cells(), resumed.cells());
        assert_eq!(whole.links(), resumed.links());
    }

    #[test]
    fn invalid_topology_mass_units_material_and_history_are_refused() {
        for events in [
            vec![birth(1.0, 1, 0.0), birth(0.0, 2, 0.0)],
            vec![birth(0.0, 1, 0.0), birth(0.0, 1, 0.0)],
            vec![birth(0.0, 1, 0.0), event(0.0, Event::Contact(link(1, 2)))],
            vec![birth(0.0, 1, 2_000_000.0)],
        ] {
            match DepositionSimulation::new(events, &[(MaterialId(7), &LAW)], budget()) {
                Err(_) => {}
                Ok(s) => {
                    assert!(s.advance_to(2.0, config(0.1), || Ok(())).is_err());
                    assert!(s.cells().is_empty());
                }
            }
        }
        for mut c in [cell(1, 0.0), cell(2, 0.0), cell(3, 0.0)] {
            match c.id.0 {
                1 => c.mass_kg = 0.0,
                2 => c.material_id = MaterialId(999),
                _ => c.geometry.volume_m3 = f64::NAN,
            }
            assert!(
                simulation(vec![event(0.0, Event::Birth(c))])
                    .advance_to(0.0, config(1.0), || Ok(()))
                    .is_err()
            );
        }
        let s = simulation(vec![birth(0.0, 1, 0.0)]);
        assert!(s.advance_to(-1.0, config(1.0), || Ok(())).is_err());
        assert!(s.advance_to(1.0, config(0.0), || Ok(())).is_err());
    }

    #[test]
    fn overlapping_contact_area_is_refused_even_when_insulating() {
        let mut l = link(1, 2);
        l.area_m2 = 0.002;
        l.conductance_w_k = 0.0;
        let sim = simulation(vec![
            birth(0.0, 1, 0.0),
            birth(0.0, 2, 0.0),
            event(0.0, Event::Contact(l)),
        ]);
        assert!(matches!(
            sim.advance_to(0.0, config(1.0), || Ok(())),
            Err(DepositionError::InvalidInput(
                "contacts exceed surface area"
            ))
        ));
    }

    #[test]
    fn heterogeneous_material_identity_and_source_energy_are_retained() {
        struct Different;
        impl ThermalLaw for Different {
            fn temperature_k(&self, h: f64) -> Result<f64, DepositionError> {
                Ok(300.0 + h / 1000.0)
            }
            fn maximum_temperature_slope(&self) -> f64 {
                0.001
            }
        }
        let law = Different;
        let mut c = cell(2, 200_000.0);
        c.material_id = MaterialId(9);
        c.boundary.source_w = 2.0;
        let s = DepositionSimulation::new(
            vec![birth(0.0, 1, 400_000.0), event(0.0, Event::Birth(c))],
            &[(MaterialId(7), &LAW), (MaterialId(9), &law)],
            budget(),
        )
        .unwrap();
        let (s, a) = s.advance_to(2.0, config(0.1), || Ok(())).unwrap();
        close(a.external_heat_j, 4.0, 1e-12);
        close(s.energy_j(), 604.0, 1e-9);
        assert_eq!(s.cells()[&CellId(2)].material_id, MaterialId(9));
    }

    /// Cost observation, not a hardware-independent performance acceptance.
    #[test]
    #[ignore = "run optimized with --ignored --nocapture for schedule cost"]
    fn representative_layered_strip_cost() {
        let mut events = Vec::new();
        for id in 0..1000 {
            events.push(birth(id as f64 * 0.001, id, 400_000.0));
            if id > 0 {
                events.push(event(id as f64 * 0.001, Event::Contact(link(id - 1, id))));
            }
        }
        let start = std::time::Instant::now();
        let (s, a) = run(&simulation(events), 2.0, 0.001);
        close(s.mass_kg(), 1.0, 1e-12);
        close(s.energy_j(), 400_000.0, 1e-8);
        println!(
            "1000 cells, {} links, {} steps, {} events: {:?}; residual={} J",
            s.links().len(),
            a.substeps,
            a.events,
            start.elapsed(),
            a.residual_j
        );
    }
}
