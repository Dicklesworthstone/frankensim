//! Executable Component contract, version 1 (frozen).
//!
//! A Component is one physics owner seen from outside: ports, an accepted
//! state the system owns, and a pure step from an accepted state to a
//! candidate. Coupled behaviour comes from connecting components, never from
//! code written for one pairing.
//!
//! The contract is tiered because most owners offer "accepted state in,
//! candidate and receipt out" and only some offer derivatives or set-valued
//! load-line solves:
//!
//! - [`Component`] is mandatory: `propose`, `admit`, inventories, sparsity
//!   masks, snapshot charters, and optional hybrid event guards/resets.
//! - [`PortTangent`] adds the derivative of the port map (`jvp`/`vjp`), for
//!   interface Newton, cached linear cores, and adjoints.
//! - [`LoadLine`] adds set-valued complementarity solves on the neighbour load
//!   line (`flow = released - compliance * effort`), for stick-slip friction
//!   and unilateral contact.
//! - [`StageResidual`] adds a residual in the component's own unknowns, for
//!   monolithic Newton-Krylov and condensed-unknown solves.
//!
//! # Port values during one step
//!
//! Each port carries one representative pair per step. The side the component
//! receives is held constant over the step. The side it returns is the step
//! average of the conjugate variable. With that definition the energy that
//! entered the owner through a port is computed by the kernel from the two
//! values on the wire ([`PortSpec::energy_in_j`]), so both ends of a lossless
//! connection book the same number and interface energy cancels by
//! construction. A component whose integrator returns something other than
//! the step average must book the difference as numerical loss in its
//! [`Receipt`]; the kernel checks that the receipt explains the defect.
//!
//! Sign: flow, heat rate and a stream's rates are positive into the owner.
//!
//! # Stability rule (v1)
//!
//! Frozen after kernel Slices A–E (`frankensim-rc-1109-root-3gc12.6.7`; see
//! `docs/COMPONENT_CONTRACT_V1.md`). Any breaking or semantic change requires
//! a written decision record, a migration note, a bump of
//! [`COMPONENT_CONTRACT_VERSION`], and matching conformance-kit tests.

pub mod conformance;
mod observed;
pub use observed::{ObservationError, StateSignals};

use core::fmt;
use core::num::NonZeroUsize;
use core::ops::Range;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
pub use fs_qty::MolarMass;
pub use fs_qty::chemistry::{ElementalMatrix, SpeciesId};
use fs_qty::{Dims, Mass, Power, Temperature};

use crate::{PortKind, StableId};

/// Canonical enthalpy reference for all coupled kitchen mass+enthalpy streams
/// (`kitchen_gas_v1` and `kitchen_liquid_v1`), matching JANAF 298.15 K
/// formation enthalpy.
pub const ENTHALPY_REF_JANAF_298K_FORMATION: &str = "janaf-298.15K-formation";

/// Canonical enthalpy reference for closed heat-only refrigerant loops
/// (`refrigerant_v1`), matching IIR 273.15 K saturated liquid convention.
pub const ENTHALPY_REF_IIR_273K: &str = "iir-273.15K";

/// Canonical refrigerant species identifiers supported by [`refrigerant_v1`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RefrigerantSpecies {
    /// Propane (R-290).
    R290,
    /// Zeotropic HFC blend R-404A.
    R404A,
    /// Low-GWP HFO/HFC blend R-448A.
    R448A,
    /// Tetrafluoroethane (R-134a).
    R134a,
    /// Carbon dioxide (R-744, transcritical capable).
    R744,
}

impl RefrigerantSpecies {
    /// Canonical species identifier string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::R290 => "R290",
            Self::R404A => "R404A",
            Self::R448A => "R448A",
            Self::R134a => "R134a",
            Self::R744 => "R744",
        }
    }
}

impl AsRef<str> for RefrigerantSpecies {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

/// Version of the executable Component contract (frozen at v1; see
/// `docs/COMPONENT_CONTRACT_V1.md`).
pub const COMPONENT_CONTRACT_VERSION: u16 = 1;

/// What a port carries during one step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Carrier {
    /// A power-conjugate pair of the given kind; power into the owner is the
    /// component-wise product of effort and flow, summed, or `e^T M f` when
    /// the port declares a [`DualityMetric`].
    Power(PortKind),
    /// Heat. Effort is absolute temperature [K]; flow is heat rate [W] into
    /// the owner. Power into the owner is the flow itself, and entropy flow is
    /// flow divided by effort. This is the wire form of the thermal port kind:
    /// owners report heat and temperature, the kernel derives entropy. A field
    /// heat port ([`PortSpec::heat_field`]) carries one temperature and one
    /// integrated heat load per trace point, summed point by point.
    Heat,
    /// A one-way signal. It carries no power and no conserved quantity.
    Signal,
    /// A material stream between a storage and a transport element.
    ///
    /// The side that receives flow (a storage: a vessel, a cavity) returns
    /// what its contents are like: pressure [Pa] at [`STREAM_PRESSURE`],
    /// specific enthalpy [J/kg] at [`STREAM_SPECIFIC_ENTHALPY`], then one
    /// value per unit mass for each carried quantity (a species' mass
    /// fraction). The side that receives those (a transport element: a
    /// restriction, a valve, a pump) returns what crosses the port, positive
    /// into itself: mass rate [kg/s] at [`STREAM_MASS_RATE`], enthalpy rate
    /// [W] at [`STREAM_ENTHALPY_RATE`], then the rate of each carried
    /// quantity.
    ///
    /// Power into the owner is the enthalpy rate itself, as the heat rate is
    /// for [`Carrier::Heat`]; it is not a product of the two sides. What a
    /// stream delivers is set by where it comes from, so a transport element
    /// multiplies its mass rate by the values of the side the mass leaves
    /// (the donor rule). Both directions and zero flow are then one law, and
    /// what leaves one storage is what enters the other.
    ///
    /// Entropy carried by a stream is not on the wire in v0, so entropy
    /// accounts do not include it.
    Stream,
}

/// Index of the pressure [Pa] on the storage side of a stream port.
pub const STREAM_PRESSURE: usize = 0;
/// Index of the specific enthalpy [J/kg] on the storage side of a stream port.
pub const STREAM_SPECIFIC_ENTHALPY: usize = 1;
/// Index of the mass rate [kg/s] on the transport side of a stream port.
pub const STREAM_MASS_RATE: usize = 0;
/// Index of the enthalpy rate [W] on the transport side of a stream port.
pub const STREAM_ENTHALPY_RATE: usize = 1;
/// Index of the first carried quantity on either side of a stream port.
pub const STREAM_CARRIED: usize = 2;

/// Identity and SI dimensions of a conserved stream coordinate.
///
/// Dimensions describe the inventory, not its rate or its value per unit
/// mass. Coordinate order is significant: a connection does not permute it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamQuantity {
    /// Mass [kg] of the named chemical species, including its phase/charge
    /// whenever those are part of the owner's species identifier.
    SpeciesMass(SpeciesId),
    /// Another conserved inventory, such as a tracer mass or a component of
    /// momentum in a declared frame. The identity includes its physical
    /// meaning; dimensions alone do not identify a quantity.
    Named {
        /// Shared semantic identity, including any coordinate convention.
        id: StableId,
        /// SI dimensions of the conserved inventory.
        dimensions: Dims,
    },
}

impl StreamQuantity {
    /// SI dimensions of the conserved inventory.
    #[must_use]
    pub fn dimensions(&self) -> Dims {
        match self {
            Self::SpeciesMass(_) => Mass::DIMS,
            Self::Named { dimensions, .. } => *dimensions,
        }
    }

    fn same_identity(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::SpeciesMass(a), Self::SpeciesMass(b)) => a == b,
            (Self::Named { id: a, .. }, Self::Named { id: b, .. }) => a == b,
            _ => false,
        }
    }
}

/// The physical meaning of a material stream's coefficients.
///
/// `medium` identifies the compatible material/source laws, independently of
/// composition and live state. `enthalpy_reference` identifies the energy
/// datum and convention. The ordered quantities identify every coordinate
/// after mass and enthalpy. A connection requires exact equality of all three;
/// changing basis or energy datum requires an explicit physical adapter.
/// These are owner declarations, not authentication of the underlying laws.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamBasis {
    medium: StableId,
    enthalpy_reference: StableId,
    quantities: Vec<StreamQuantity>,
}

impl StreamBasis {
    /// Declare a stream basis, preserving the supplied coordinate order.
    /// An empty coordinate list is valid for a stream carrying only mass
    /// and enthalpy; its medium and enthalpy reference still matter.
    ///
    /// # Errors
    /// Refuses a repeated quantity identity, including the same named
    /// identity declared twice with different dimensions.
    pub fn new(
        medium: StableId,
        enthalpy_reference: StableId,
        quantities: Vec<StreamQuantity>,
    ) -> Result<Self, ContractViolation> {
        for (index, quantity) in quantities.iter().enumerate() {
            if let Some(first) = quantities[..index]
                .iter()
                .position(|earlier| earlier.same_identity(quantity))
            {
                return Err(ContractViolation::DuplicateStreamQuantity { first, index });
            }
        }
        Ok(Self {
            medium,
            enthalpy_reference,
            quantities,
        })
    }

    /// Identity of the compatible material/source laws.
    #[must_use]
    pub fn medium(&self) -> &StableId {
        &self.medium
    }

    /// Identity of the enthalpy datum and convention.
    #[must_use]
    pub fn enthalpy_reference(&self) -> &StableId {
        &self.enthalpy_reference
    }

    /// Conserved coordinates in their wire order, after mass and enthalpy.
    #[must_use]
    pub fn quantities(&self) -> &[StreamQuantity] {
        &self.quantities
    }
}

fn stable_id_for_basis(kind: &'static str, value: &str) -> Result<StableId, ContractViolation> {
    StableId::new(value).map_err(|_| ContractViolation::InvalidStreamBasis {
        reason: kind,
        detail: value.to_owned(),
    })
}

fn species_quantity(name: &str) -> Result<StreamQuantity, ContractViolation> {
    SpeciesId::new(name)
        .map(StreamQuantity::SpeciesMass)
        .map_err(|_| ContractViolation::InvalidStreamBasis {
            reason: "invalid canonical species identifier",
            detail: name.to_owned(),
        })
}

/// Canonical gas-phase stream basis for coupled kitchen air, combustion,
/// exhaust, and vapor streams on the [`ENTHALPY_REF_JANAF_298K_FORMATION`]
/// absolute enthalpy datum.
///
/// Carried coordinates in wire order:
/// `[H2O, C2H5OH, CO2, O2, N2, CH4, C3H8, CO, grease_vapor]`.
///
/// # Errors
/// Returns [`ContractViolation`] only if identifier or basis validation fails.
pub fn kitchen_gas_v1() -> Result<StreamBasis, ContractViolation> {
    const SPECIES: [&str; 9] = [
        "H2O",
        "C2H5OH",
        "CO2",
        "O2",
        "N2",
        "CH4",
        "C3H8",
        "CO",
        "grease_vapor",
    ];
    let mut quantities = Vec::with_capacity(SPECIES.len());
    for name in SPECIES {
        quantities.push(species_quantity(name)?);
    }
    StreamBasis::new(
        stable_id_for_basis("invalid medium identifier", "kitchen-gas-v1")?,
        stable_id_for_basis(
            "invalid enthalpy reference",
            ENTHALPY_REF_JANAF_298K_FORMATION,
        )?,
        quantities,
    )
}

/// Canonical liquid-phase stream basis for coupled kitchen aqueous, ethanol,
/// oil, and dissolved-solute streams on the
/// [`ENTHALPY_REF_JANAF_298K_FORMATION`] absolute enthalpy datum.
///
/// Includes `glycerol` alongside `triglyceride`, `H2O`, and `ffa` so oil
/// hydrolysis closes atom-for-atom against [`ElementalMatrix`].
///
/// Carried coordinates in wire order:
/// `[H2O, C2H5OH, triglyceride, ffa, glycerol, solute_salt, solute_sugar, solute_fond]`.
///
/// # Errors
/// Returns [`ContractViolation`] only if identifier or basis validation fails.
pub fn kitchen_liquid_v1() -> Result<StreamBasis, ContractViolation> {
    const SPECIES: [&str; 8] = [
        "H2O",
        "C2H5OH",
        "triglyceride",
        "ffa",
        "glycerol",
        "solute_salt",
        "solute_sugar",
        "solute_fond",
    ];
    let mut quantities = Vec::with_capacity(SPECIES.len());
    for name in SPECIES {
        quantities.push(species_quantity(name)?);
    }
    StreamBasis::new(
        stable_id_for_basis("invalid medium identifier", "kitchen-liquid-v1")?,
        stable_id_for_basis(
            "invalid enthalpy reference",
            ENTHALPY_REF_JANAF_298K_FORMATION,
        )?,
        quantities,
    )
}

/// Canonical closed-loop refrigerant stream basis on the
/// [`ENTHALPY_REF_IIR_273K`] enthalpy datum.
///
/// Refrigerant streams must remain on closed loops that couple to kitchen air
/// or food only through `Carrier::Heat` ports. Each refrigerant species gets
/// its own medium identifier (`refrigerant-v1/<species>`) so distinct working
/// fluids cannot be bonded.
///
/// # Errors
/// Returns [`ContractViolation::InvalidStreamBasis`] if `species` is not a
/// valid canonical species/medium identifier.
pub fn refrigerant_v1(species: impl AsRef<str>) -> Result<StreamBasis, ContractViolation> {
    let name = species.as_ref();
    let quantity = species_quantity(name)?;
    let medium = stable_id_for_basis(
        "invalid refrigerant medium identifier",
        &format!("refrigerant-v1/{name}"),
    )?;
    StreamBasis::new(
        medium,
        stable_id_for_basis("invalid enthalpy reference", ENTHALPY_REF_IIR_273K)?,
        vec![quantity],
    )
}

/// Which side of a port the component receives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PortRole {
    /// Receives effort, returns flow.
    EffortIn,
    /// Receives flow, returns effort.
    FlowIn,
    /// Receives a signal.
    SignalIn,
    /// Emits a signal.
    SignalOut,
}

/// A symmetric positive-definite duality matrix for field coefficients.
///
/// A field port uses the same number of effort and flow coefficients, with
/// power `e^T M f`. Entries are row-major. Construction validates a finite,
/// exactly symmetric matrix and retains its Cholesky factor for connection
/// admission; multiplication and solves allocate nothing. This covers trace
/// mass matrices in one basis, not rectangular or indefinite dual pairings.
#[derive(Debug, Clone)]
pub struct DualityMetric {
    width: NonZeroUsize,
    entries: Vec<f64>,
    lower: Vec<f64>,
}

impl PartialEq for DualityMetric {
    fn eq(&self, other: &Self) -> bool {
        self.width == other.width && self.entries == other.entries
    }
}

// Construction excludes NaN. Equality concerns the metric, not its cached
// factor, and ordinary floating-point equality equates signed zeros.
impl Eq for DualityMetric {}

impl DualityMetric {
    /// Admit a square field metric and retain its Cholesky factor.
    ///
    /// Positive finite pivots and finite factors are required. This is a
    /// floating-point Cholesky admission, not an interval proof of positive
    /// definiteness or a bound on conditioning.
    ///
    /// # Errors
    /// Refuses the wrong shape, nonfinite coefficients, unequal mirrored
    /// entries, nonpositive pivots, or an unrepresentable factorization.
    #[allow(clippy::float_cmp)] // Symmetry is an exact admission rule.
    pub fn new(width: NonZeroUsize, entries: Vec<f64>) -> Result<Self, ContractViolation> {
        let n = width.get();
        if n.checked_mul(n) != Some(entries.len()) {
            return Err(ContractViolation::MetricShape {
                width: n,
                entries: entries.len(),
            });
        }
        for (index, &value) in entries.iter().enumerate() {
            if !value.is_finite() {
                return Err(ContractViolation::MetricCoefficient { index, value });
            }
        }
        for row in 0..n {
            for column in 0..row {
                if entries[row * n + column] != entries[column * n + row] {
                    return Err(ContractViolation::MetricAsymmetric { row, column });
                }
            }
        }
        let mut lower = vec![0.0; entries.len()];
        for row in 0..n {
            for column in 0..=row {
                let mut value = entries[row * n + column];
                for k in 0..column {
                    value -= lower[row * n + k] * lower[column * n + k];
                }
                if !value.is_finite() {
                    return Err(ContractViolation::MetricFactorization { row, column, value });
                }
                let factor = if row == column {
                    if value <= 0.0 {
                        return Err(ContractViolation::MetricPivot { index: row, value });
                    }
                    value.sqrt()
                } else {
                    value / lower[column * n + column]
                };
                if !factor.is_finite() {
                    return Err(ContractViolation::MetricFactorization {
                        row,
                        column,
                        value: factor,
                    });
                }
                lower[row * n + column] = factor;
            }
        }
        Ok(Self {
            width,
            entries,
            lower,
        })
    }

    /// Number of effort and flow coefficients.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width.get()
    }

    /// Matrix coefficients in row-major order.
    #[must_use]
    pub fn entries(&self) -> &[f64] {
        &self.entries
    }

    fn check_vectors(&self, input: &[f64], output: &[f64]) -> Result<(), ContractViolation> {
        for (vector, actual) in [
            ("metric input", input.len()),
            ("metric output", output.len()),
        ] {
            if actual != self.width() {
                return Err(ContractViolation::VectorLength {
                    vector,
                    expected: self.width(),
                    actual,
                });
            }
        }
        if !input.iter().all(|value| value.is_finite()) {
            return Err(ContractViolation::NonFinite {
                quantity: "metric input",
            });
        }
        Ok(())
    }

    /// Write `M * input` into a caller-owned buffer without allocation.
    ///
    /// # Errors
    /// Refuses wrong vector lengths, nonfinite input, or a nonfinite result.
    /// The output buffer is unspecified after an arithmetic refusal.
    pub fn multiply(&self, input: &[f64], output: &mut [f64]) -> Result<(), ContractViolation> {
        self.check_vectors(input, output)?;
        let n = self.width();
        for (row, slot) in output.iter_mut().enumerate() {
            let mut value = 0.0;
            for (column, &coefficient) in input.iter().enumerate() {
                value += self.entries[row * n + column] * coefficient;
            }
            if !value.is_finite() {
                return Err(ContractViolation::NonFinite {
                    quantity: "metric product",
                });
            }
            *slot = value;
        }
        Ok(())
    }

    /// Solve `M * solution = rhs` using the retained factor without allocation.
    ///
    /// # Errors
    /// Refuses wrong vector lengths, nonfinite input, or a nonfinite solve.
    /// The solution buffer is unspecified after an arithmetic refusal.
    pub fn solve(&self, rhs: &[f64], solution: &mut [f64]) -> Result<(), ContractViolation> {
        self.check_vectors(rhs, solution)?;
        let n = self.width();
        for (row, &right) in rhs.iter().enumerate() {
            let mut value = right;
            for (column, &solved) in solution[..row].iter().enumerate() {
                value -= self.lower[row * n + column] * solved;
            }
            solution[row] = value / self.lower[row * n + row];
            if !solution[row].is_finite() {
                return Err(ContractViolation::NonFinite {
                    quantity: "metric forward solve",
                });
            }
        }
        for row in (0..n).rev() {
            let mut value = solution[row];
            for (column, &solved) in solution.iter().enumerate().skip(row + 1) {
                value -= self.lower[column * n + row] * solved;
            }
            solution[row] = value / self.lower[row * n + row];
            if !solution[row].is_finite() {
                return Err(ContractViolation::NonFinite {
                    quantity: "metric backward solve",
                });
            }
        }
        Ok(())
    }

    fn pairing(&self, effort: &[f64], flow: &[f64]) -> f64 {
        let n = self.width();
        let mut power = 0.0;
        for (row, &e) in effort.iter().enumerate() {
            let mut dual_flow = 0.0;
            for (column, &f) in flow.iter().enumerate() {
                dual_flow += self.entries[row * n + column] * f;
            }
            power += e * dual_flow;
        }
        power
    }
}

/// SI dimensions of effort, flow, and duality metric on a power port.
///
/// Construction checks `effort * metric * flow == Power` using `fs-qty`
/// exponent arithmetic so a port cannot declare a pairing whose product is
/// not watts. Runtime values remain plain `f64` slices in hot paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PowerDimensions {
    effort: Dims,
    flow: Dims,
    metric: Dims,
}

impl PowerDimensions {
    /// Admit effort, flow, and duality-metric dimensions whose product is power [W].
    ///
    /// # Errors
    /// [`ContractViolation::PortDimensions`] when `effort * metric * flow != Power`
    /// or exponent addition overflows.
    pub fn new(effort: Dims, flow: Dims, metric: Dims) -> Result<Self, ContractViolation> {
        let product = effort
            .checked_plus(metric)
            .and_then(|partial| partial.checked_plus(flow));
        if product != Some(Power::DIMS) {
            return Err(ContractViolation::PortDimensions {
                effort,
                flow,
                metric,
            });
        }
        Ok(Self {
            effort,
            flow,
            metric,
        })
    }

    /// Canonical effort and flow dimensions for `kind` with a dimensionless metric.
    #[must_use]
    pub const fn from_kind(kind: PortKind) -> Self {
        Self {
            effort: kind.canonical_effort_dimensions(),
            flow: kind.canonical_flow_dimensions(),
            metric: Dims::NONE,
        }
    }

    /// Effort coefficient dimensions.
    #[must_use]
    pub const fn effort(self) -> Dims {
        self.effort
    }

    /// Flow coefficient dimensions.
    #[must_use]
    pub const fn flow(self) -> Dims {
        self.flow
    }

    /// Duality-metric entry dimensions.
    #[must_use]
    pub const fn metric(self) -> Dims {
        self.metric
    }
}

/// Executable description of one port of a component.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortSpec {
    id: StableId,
    carrier: Carrier,
    role: PortRole,
    width: NonZeroUsize,
    field_metric: Option<DualityMetric>,
    stream_basis: Option<StreamBasis>,
    power_dimensions: Option<PowerDimensions>,
    signal_dimensions: Option<Dims>,
}

impl PortSpec {
    /// A power port of `width` scalar coefficients.
    ///
    /// # Errors
    /// [`ContractViolation::PortRole`] if `role` is a signal role.
    pub fn power(
        id: StableId,
        kind: PortKind,
        role: PortRole,
        width: NonZeroUsize,
    ) -> Result<Self, ContractViolation> {
        if !matches!(role, PortRole::EffortIn | PortRole::FlowIn) {
            return Err(ContractViolation::PortRole {
                port: id.as_str().to_owned(),
            });
        }
        Ok(Self {
            id,
            carrier: Carrier::Power(kind),
            role,
            width,
            field_metric: None,
            stream_basis: None,
            power_dimensions: None,
            signal_dimensions: None,
        })
    }

    /// A field power port with energy `dt * effort^T * metric * flow`.
    ///
    /// Effort and flow have the same width, given by the admitted metric.
    ///
    /// # Errors
    /// [`ContractViolation::PortRole`] if `role` is a signal role.
    pub fn field_power(
        id: StableId,
        kind: PortKind,
        role: PortRole,
        metric: DualityMetric,
    ) -> Result<Self, ContractViolation> {
        let mut port = Self::power(id, kind, role, metric.width)?;
        port.field_metric = Some(metric);
        Ok(port)
    }

    /// A field power port with explicit SI dimensions for its effort, flow,
    /// and duality-metric entries (e.g. traction `[Pa]`, velocity `[m/s]`,
    /// surface trace mass matrix `[m^2]`).
    ///
    /// # Errors
    /// [`ContractViolation::PortRole`] if `role` is a signal role.
    pub fn field_power_with_dims(
        id: StableId,
        kind: PortKind,
        role: PortRole,
        metric: DualityMetric,
        dimensions: PowerDimensions,
    ) -> Result<Self, ContractViolation> {
        let mut port = Self::field_power(id, kind, role, metric)?;
        if dimensions != PowerDimensions::from_kind(kind) {
            port.power_dimensions = Some(dimensions);
        }
        Ok(port)
    }

    /// A scalar heat port: temperature [K] and heat rate [W] into the owner.
    ///
    /// # Errors
    /// [`ContractViolation::PortRole`] if `role` is a signal role.
    pub fn heat(id: StableId, role: PortRole) -> Result<Self, ContractViolation> {
        if !matches!(role, PortRole::EffortIn | PortRole::FlowIn) {
            return Err(ContractViolation::PortRole {
                port: id.as_str().to_owned(),
            });
        }
        Ok(Self {
            id,
            carrier: Carrier::Heat,
            role,
            width: NonZeroUsize::MIN,
            field_metric: None,
            stream_basis: None,
            power_dimensions: None,
            signal_dimensions: None,
        })
    }

    /// A field heat port on a trace of `width` points: one temperature [K]
    /// and one heat load [W] into the owner per point.
    ///
    /// The loads are already integrated against the trace's basis, so their
    /// sum is the heat and the port's energy is `dt * sum Q_i` with no
    /// metric. The entropy that enters is `dt * sum Q_i / T_i`, the nodal
    /// rule. A width of one is the scalar [`Self::heat`] port.
    ///
    /// # Errors
    /// [`ContractViolation::PortRole`] if `role` is a signal role.
    pub fn heat_field(
        id: StableId,
        role: PortRole,
        width: NonZeroUsize,
    ) -> Result<Self, ContractViolation> {
        let mut port = Self::heat(id, role)?;
        port.width = width;
        Ok(port)
    }

    /// A stream port that carries `carried` quantities besides mass and
    /// enthalpy (see [`Carrier::Stream`]). A storage has `PortRole::FlowIn`,
    /// a transport element `PortRole::EffortIn`.
    ///
    /// This constructor declares no identities or energy datum. Such ports
    /// can connect only to other unidentified streams. Prefer
    /// [`Self::identified_stream`] for material exchange between owners.
    ///
    /// # Errors
    /// [`ContractViolation::PortRole`] if `role` is a signal role, or
    /// [`ContractViolation::StreamWidth`] if the width cannot be represented.
    pub fn stream(id: StableId, role: PortRole, carried: usize) -> Result<Self, ContractViolation> {
        if !matches!(role, PortRole::EffortIn | PortRole::FlowIn) {
            return Err(ContractViolation::PortRole {
                port: id.as_str().to_owned(),
            });
        }
        let width = carried
            .checked_add(STREAM_CARRIED)
            .and_then(NonZeroUsize::new)
            .ok_or(ContractViolation::StreamWidth { carried })?;
        Ok(Self {
            id,
            carrier: Carrier::Stream,
            role,
            width,
            field_metric: None,
            stream_basis: None,
            power_dimensions: None,
            signal_dimensions: None,
        })
    }

    /// A material stream with explicit medium, energy datum and conserved
    /// coordinate identities. Width is derived from the basis.
    ///
    /// # Errors
    /// The same role and width refusals as [`Self::stream`].
    pub fn identified_stream(
        id: StableId,
        role: PortRole,
        basis: StreamBasis,
    ) -> Result<Self, ContractViolation> {
        let mut port = Self::stream(id, role, basis.quantities.len())?;
        port.stream_basis = Some(basis);
        Ok(port)
    }

    /// A signal input of `width` coefficients.
    #[must_use]
    pub fn signal_in(id: StableId, width: NonZeroUsize) -> Self {
        Self {
            id,
            carrier: Carrier::Signal,
            role: PortRole::SignalIn,
            width,
            field_metric: None,
            stream_basis: None,
            power_dimensions: None,
            signal_dimensions: None,
        }
    }

    /// A signal input of `width` coefficients with checked SI dimensions.
    #[must_use]
    pub fn signal_in_with_dims(id: StableId, width: NonZeroUsize, dimensions: Dims) -> Self {
        let mut port = Self::signal_in(id, width);
        port.signal_dimensions = Some(dimensions);
        port
    }

    /// A signal output of `width` coefficients.
    #[must_use]
    pub fn signal_out(id: StableId, width: NonZeroUsize) -> Self {
        Self {
            id,
            carrier: Carrier::Signal,
            role: PortRole::SignalOut,
            width,
            field_metric: None,
            stream_basis: None,
            power_dimensions: None,
            signal_dimensions: None,
        }
    }

    /// A signal output of `width` coefficients with checked SI dimensions.
    #[must_use]
    pub fn signal_out_with_dims(id: StableId, width: NonZeroUsize, dimensions: Dims) -> Self {
        let mut port = Self::signal_out(id, width);
        port.signal_dimensions = Some(dimensions);
        port
    }

    /// Identifier, unique within the component.
    #[must_use]
    pub fn id(&self) -> &StableId {
        &self.id
    }

    /// What the port carries.
    #[inline]
    #[must_use]
    pub fn carrier(&self) -> Carrier {
        self.carrier
    }

    /// Which side the component receives.
    #[inline]
    #[must_use]
    pub fn role(&self) -> PortRole {
        self.role
    }

    /// Number of scalar coefficients on each side.
    #[inline]
    #[must_use]
    pub fn width(&self) -> usize {
        self.width.get()
    }

    /// The explicit field pairing, or `None` for an ordinary port.
    #[inline]
    #[must_use]
    pub fn field_metric(&self) -> Option<&DualityMetric> {
        self.field_metric.as_ref()
    }

    /// Declared stream meaning, or `None` for an unidentified stream or a
    /// non-stream port. `None` is not a wildcard for an identified stream.
    #[must_use]
    pub fn stream_basis(&self) -> Option<&StreamBasis> {
        self.stream_basis.as_ref()
    }

    /// SI dimensions of effort coefficients on a power or heat port.
    #[must_use]
    pub fn effort_dims(&self) -> Option<Dims> {
        match self.carrier {
            Carrier::Power(kind) => Some(self.power_dimensions.map_or_else(
                || kind.canonical_effort_dimensions(),
                PowerDimensions::effort,
            )),
            Carrier::Heat => Some(Temperature::DIMS),
            Carrier::Signal | Carrier::Stream => None,
        }
    }

    /// SI dimensions of flow coefficients on a power or heat port.
    #[must_use]
    pub fn flow_dims(&self) -> Option<Dims> {
        match self.carrier {
            Carrier::Power(kind) => Some(
                self.power_dimensions
                    .map_or_else(|| kind.canonical_flow_dimensions(), PowerDimensions::flow),
            ),
            Carrier::Heat => Some(Power::DIMS),
            Carrier::Signal | Carrier::Stream => None,
        }
    }

    /// SI dimensions of the duality-metric entries on a power port.
    #[must_use]
    pub fn metric_dims(&self) -> Option<Dims> {
        match self.carrier {
            Carrier::Power(_) => Some(
                self.power_dimensions
                    .map_or(Dims::NONE, PowerDimensions::metric),
            ),
            Carrier::Heat | Carrier::Signal | Carrier::Stream => None,
        }
    }

    /// Declared SI dimensions on a signal port, or `None` for an untyped signal
    /// or non-signal port. `None` is not a wildcard for a typed signal.
    #[must_use]
    pub const fn signal_dims(&self) -> Option<Dims> {
        self.signal_dimensions
    }

    /// Whether two ports of the same carrier agree on all declared `fs-qty`
    /// SI dimensions (effort, flow, duality metric, and signal).
    #[must_use]
    pub fn dimensions_compatible(&self, other: &Self) -> bool {
        self.effort_dims() == other.effort_dims()
            && self.flow_dims() == other.flow_dims()
            && self.metric_dims() == other.metric_dims()
            && self.signal_dims() == other.signal_dims()
    }

    /// Required SI dimensions of the scalar transformer ratio `r` in
    /// `e_self = r * e_target` and `f_target = -r * f_self`, where `self` is
    /// the effort-receiving port and `target` is the flow-receiving port.
    ///
    /// Returns `None` if either port is not a power port, their duality-metric
    /// dimensions disagree, or exponent arithmetic overflows.
    #[must_use]
    pub fn transformer_ratio_dims(&self, target: &Self) -> Option<Dims> {
        if self.metric_dims()? != target.metric_dims()? {
            return None;
        }
        let by_effort = self.effort_dims()?.checked_minus(target.effort_dims()?)?;
        let by_flow = target.flow_dims()?.checked_minus(self.flow_dims()?)?;
        (by_effort == by_flow).then_some(by_effort)
    }

    /// Required SI dimensions of every entry of the flow map `P` in
    /// `f_target = -P * f_self` and `e_self = M_self^-1 P^T M_target e_target`,
    /// where `self` is the effort-receiving port and `target` is the
    /// flow-receiving port.
    #[must_use]
    pub fn power_map_dims(&self, target: &Self) -> Option<Dims> {
        let by_flow = target.flow_dims()?.checked_minus(self.flow_dims()?)?;
        let lhs = self.effort_dims()?.checked_plus(self.metric_dims()?)?;
        let rhs = target.effort_dims()?.checked_plus(target.metric_dims()?)?;
        let by_effort = lhs.checked_minus(rhs)?;
        (by_flow == by_effort).then_some(by_flow)
    }

    /// Coefficients this port contributes to the input vector.
    #[must_use]
    pub fn input_width(&self) -> usize {
        match self.role {
            PortRole::EffortIn | PortRole::FlowIn | PortRole::SignalIn => self.width.get(),
            PortRole::SignalOut => 0,
        }
    }

    /// Coefficients this port contributes to the output vector.
    #[must_use]
    pub fn output_width(&self) -> usize {
        match self.role {
            PortRole::EffortIn | PortRole::FlowIn | PortRole::SignalOut => self.width.get(),
            PortRole::SignalIn => 0,
        }
    }

    /// SI dimensions of this port's input wire, when the carrier defines one.
    #[must_use]
    pub const fn input_dimensions(&self) -> Option<Dims> {
        match (self.carrier, self.role) {
            (Carrier::Power(k), PortRole::EffortIn) => Some(k.canonical_effort_dimensions()),
            (Carrier::Power(k), PortRole::FlowIn) => Some(k.canonical_flow_dimensions()),
            (Carrier::Heat, PortRole::EffortIn) => Some(Dims([0, 0, 0, 1, 0, 0])),
            (Carrier::Heat, PortRole::FlowIn) => Some(Dims([2, 1, -3, 0, 0, 0])),
            _ => None,
        }
    }

    /// Energy [J] that entered the owner through this port during a step of
    /// `dt_s`, from the port's own input and output coefficients.
    ///
    /// Signals return zero. The slices must have this port's widths; a length
    /// mismatch is a caller bug and yields NaN, which every audit refuses.
    #[inline]
    #[must_use]
    pub fn energy_in_j(&self, dt_s: f64, input: &[f64], output: &[f64]) -> f64 {
        let width = self.width.get();
        match (self.carrier, self.role) {
            (Carrier::Signal, _) | (_, PortRole::SignalIn | PortRole::SignalOut) => 0.0,
            (Carrier::Power(_), _) => {
                if input.len() != width || output.len() != width {
                    return f64::NAN;
                }
                if let Some(metric) = &self.field_metric {
                    let (effort, flow) = if self.role == PortRole::EffortIn {
                        (input, output)
                    } else {
                        (output, input)
                    };
                    return dt_s * metric.pairing(effort, flow);
                }
                let mut sum = 0.0;
                for (a, b) in input.iter().zip(output) {
                    sum += a * b;
                }
                dt_s * sum
            }
            (Carrier::Heat, role) => {
                let flow = if role == PortRole::FlowIn {
                    input
                } else {
                    output
                };
                if flow.len() != width {
                    return f64::NAN;
                }
                dt_s * flow.iter().sum::<f64>()
            }
            (Carrier::Stream, _) => match self.stream_flow(input, output) {
                Some(flow) => dt_s * flow[STREAM_ENTHALPY_RATE],
                None => f64::NAN,
            },
        }
    }

    /// The side of a stream port that holds what crosses it, positive into
    /// the owner; `None` for another carrier or slices of the wrong length.
    fn stream_flow<'a>(&self, input: &'a [f64], output: &'a [f64]) -> Option<&'a [f64]> {
        let flow = match (self.carrier, self.role) {
            (Carrier::Stream, PortRole::FlowIn) => input,
            (Carrier::Stream, PortRole::EffortIn) => output,
            _ => return None,
        };
        (flow.len() == self.width.get()).then_some(flow)
    }

    /// Mass [kg] that entered the owner through this port during a step.
    ///
    /// Only streams carry mass; every other carrier returns zero. A stream
    /// port given slices of the wrong length yields NaN.
    #[inline]
    #[must_use]
    pub fn mass_in_kg(&self, dt_s: f64, input: &[f64], output: &[f64]) -> f64 {
        if self.carrier != Carrier::Stream {
            return 0.0;
        }
        self.stream_flow(input, output)
            .map_or(f64::NAN, |flow| dt_s * flow[STREAM_MASS_RATE])
    }

    /// Number of transported coordinates after mass and enthalpy.
    #[inline]
    #[must_use]
    pub fn carried_quantities(&self) -> usize {
        if self.carrier == Carrier::Stream {
            self.width.get() - STREAM_CARRIED
        } else {
            0
        }
    }

    /// Signed amount of carried coordinate `carried` entering the owner.
    ///
    /// Other carriers and absent coordinates contribute zero. Coordinate
    /// identity and units belong to the owner; this does not infer a species.
    #[must_use]
    pub fn carried_quantity_in(
        &self,
        dt_s: f64,
        input: &[f64],
        output: &[f64],
        carried: usize,
    ) -> f64 {
        if carried >= self.carried_quantities() {
            return 0.0;
        }
        self.stream_flow(input, output)
            .map_or(f64::NAN, |flow| dt_s * flow[STREAM_CARRIED + carried])
    }

    /// Entropy [J/K] that entered the owner through this port during a step.
    ///
    /// Only heat ports carry entropy on the wire; every other carrier returns
    /// zero. A non-positive temperature yields NaN. A field heat port sums
    /// `dt Q_i / T_i` over its points.
    #[inline]
    #[must_use]
    pub fn entropy_in_j_per_k(&self, dt_s: f64, input: &[f64], output: &[f64]) -> f64 {
        if self.carrier != Carrier::Heat {
            return 0.0;
        }
        if self.width.get() > 1 {
            return self.field_entropy_in_j_per_k(dt_s, input, output);
        }
        let (temperature, flow) = match self.role {
            PortRole::EffortIn => (input, output),
            PortRole::FlowIn => (output, input),
            PortRole::SignalIn | PortRole::SignalOut => return 0.0,
        };
        match (temperature.first(), flow.first()) {
            (Some(&t), Some(&q)) if t > 0.0 => dt_s * q / t,
            _ => f64::NAN,
        }
    }

    /// `dt sum Q_i / T_i` over a field heat port's points; NaN for a
    /// non-positive temperature or a vector of the wrong width.
    fn field_entropy_in_j_per_k(&self, dt_s: f64, input: &[f64], output: &[f64]) -> f64 {
        let (temperature, flow) = match self.role {
            PortRole::EffortIn => (input, output),
            PortRole::FlowIn => (output, input),
            PortRole::SignalIn | PortRole::SignalOut => return 0.0,
        };
        let width = self.width.get();
        if temperature.len() != width || flow.len() != width {
            return f64::NAN;
        }
        let mut sum = 0.0;
        for (&t, &q) in temperature.iter().zip(flow) {
            if !(t > 0.0) {
                return f64::NAN;
            }
            sum += dt_s * q / t;
        }
        sum
    }
}

/// Offsets of each port inside a component's input and output vectors,
/// together with the semantic carried-coordinate layout across stream ports.
///
/// Ports are laid out in declaration order. Building the layout admits the
/// port list: identifiers are unique, carriers agree with roles, and stream
/// ports admit either a consistent semantic union of identified
/// [`StreamBasis`] coordinates or positional unidentified streams.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortLayout {
    input_offsets: Vec<usize>,
    output_offsets: Vec<usize>,
    /// Deterministic ordered union of identified carried quantities across all
    /// stream ports of this component (empty for non-stream or unidentified
    /// stream components).
    carried_quantities: Vec<StreamQuantity>,
    /// Total component-level carried inventory slots (`carried_quantities.len()`
    /// for identified streams, or max port `carried_quantities()` for
    /// unidentified streams).
    carried_count: usize,
    /// Whether this component declares identified stream ports.
    identified_streams: bool,
    /// CSR offsets into `port_carried_slots`, one range per port.
    port_carried_offsets: Vec<usize>,
    /// For each port's local carried coordinate `c`, the component-level
    /// carried slot index `0..carried_count`.
    port_carried_slots: Vec<usize>,
}

impl PortLayout {
    /// Lay out `ports` in order.
    ///
    /// Multiple identified stream ports on one component may carry different
    /// [`StreamBasis`]es (for example [`kitchen_gas_v1`] and
    /// [`kitchen_liquid_v1`], or a subset and superset basis). Their carried
    /// coordinates are unified deterministically in declaration order by
    /// semantic [`StreamQuantity`] identity, and each port's local coordinates
    /// map to component-level inventory slots.
    ///
    /// # Errors
    /// - [`ContractViolation::DuplicatePort`] for a repeated identifier.
    /// - [`ContractViolation::PortRole`] for a carrier that disagrees with its
    ///   role.
    /// - [`ContractViolation::StreamCoordinate`] when a component mixes
    ///   identified and unidentified stream ports, declares conflicting SI
    ///   dimensions for the same semantic quantity identity, or declares two
    ///   ports of the same medium with permuted identical coordinate sets.
    /// - [`ContractViolation::StreamDatumMismatch`] when two identified stream
    ///   ports share a medium or any carried quantity identity while declaring
    ///   different enthalpy references.
    #[allow(clippy::too_many_lines)]
    pub fn new(ports: &[PortSpec]) -> Result<Self, ContractViolation> {
        let mut input_offsets = Vec::with_capacity(ports.len() + 1);
        let mut output_offsets = Vec::with_capacity(ports.len() + 1);
        let mut port_carried_offsets = Vec::with_capacity(ports.len() + 1);
        let mut port_carried_slots = Vec::new();
        let mut carried_quantities: Vec<StreamQuantity> = Vec::new();
        let (mut input, mut output) = (0_usize, 0_usize);
        let mut any_identified = false;
        let mut any_unidentified = false;
        let mut max_unidentified_carried = 0_usize;

        for (index, port) in ports.iter().enumerate() {
            if ports[..index].iter().any(|earlier| earlier.id == port.id) {
                return Err(ContractViolation::DuplicatePort {
                    port: port.id.as_str().to_owned(),
                });
            }
            let signal_role = matches!(port.role, PortRole::SignalIn | PortRole::SignalOut);
            if signal_role != (port.carrier == Carrier::Signal) {
                return Err(ContractViolation::PortRole {
                    port: port.id.as_str().to_owned(),
                });
            }
            if port.carrier == Carrier::Stream {
                if let Some(basis) = port.stream_basis() {
                    any_identified = true;
                    for earlier in &ports[..index] {
                        if earlier.carrier != Carrier::Stream {
                            continue;
                        }
                        let Some(other) = earlier.stream_basis() else {
                            return Err(ContractViolation::StreamCoordinate {
                                a: earlier.id.as_str().to_owned(),
                                b: port.id.as_str().to_owned(),
                                carried: 0,
                            });
                        };
                        let mut shares_quantity = false;
                        for (local, qty) in basis.quantities().iter().enumerate() {
                            if let Some(matched) = other
                                .quantities()
                                .iter()
                                .find(|earlier_qty| earlier_qty.same_identity(qty))
                            {
                                shares_quantity = true;
                                if matched != qty {
                                    return Err(ContractViolation::StreamCoordinate {
                                        a: earlier.id.as_str().to_owned(),
                                        b: port.id.as_str().to_owned(),
                                        carried: local,
                                    });
                                }
                            }
                        }
                        let same_medium = other.medium() == basis.medium();
                        if (same_medium || shares_quantity)
                            && other.enthalpy_reference() != basis.enthalpy_reference()
                        {
                            return Err(ContractViolation::StreamDatumMismatch {
                                a: earlier.id.as_str().to_owned(),
                                b: port.id.as_str().to_owned(),
                                reference_a: other.enthalpy_reference().as_str().to_owned(),
                                reference_b: basis.enthalpy_reference().as_str().to_owned(),
                            });
                        }
                        if same_medium && other.quantities() != basis.quantities() {
                            let other_subset = other
                                .quantities()
                                .iter()
                                .all(|q| basis.quantities().contains(q));
                            let basis_subset = basis
                                .quantities()
                                .iter()
                                .all(|q| other.quantities().contains(q));
                            if other_subset && basis_subset {
                                let carried = basis
                                    .quantities()
                                    .iter()
                                    .zip(other.quantities())
                                    .position(|(a, b)| a != b)
                                    .unwrap_or(0);
                                return Err(ContractViolation::StreamCoordinate {
                                    a: earlier.id.as_str().to_owned(),
                                    b: port.id.as_str().to_owned(),
                                    carried,
                                });
                            }
                        }
                    }
                    port_carried_offsets.push(port_carried_slots.len());
                    for qty in basis.quantities() {
                        let slot = if let Some(existing) =
                            carried_quantities.iter().position(|known| known == qty)
                        {
                            existing
                        } else {
                            let next = carried_quantities.len();
                            carried_quantities.push(qty.clone());
                            next
                        };
                        port_carried_slots.push(slot);
                    }
                } else {
                    any_unidentified = true;
                    if any_identified {
                        if let Some(earlier) = ports[..index]
                            .iter()
                            .find(|p| p.carrier == Carrier::Stream && p.stream_basis().is_some())
                        {
                            return Err(ContractViolation::StreamCoordinate {
                                a: earlier.id.as_str().to_owned(),
                                b: port.id.as_str().to_owned(),
                                carried: 0,
                            });
                        }
                    }
                    let count = port.carried_quantities();
                    max_unidentified_carried = max_unidentified_carried.max(count);
                    port_carried_offsets.push(port_carried_slots.len());
                    port_carried_slots.extend(0..count);
                }
            } else {
                port_carried_offsets.push(port_carried_slots.len());
            }
            input_offsets.push(input);
            output_offsets.push(output);
            input += port.input_width();
            output += port.output_width();
        }
        if any_identified && any_unidentified {
            // Unreachable because both directions are checked above, kept defensive.
            return Err(ContractViolation::StreamCoordinate {
                a: String::new(),
                b: String::new(),
                carried: 0,
            });
        }
        input_offsets.push(input);
        output_offsets.push(output);
        port_carried_offsets.push(port_carried_slots.len());
        let carried_count = if any_identified {
            carried_quantities.len()
        } else {
            max_unidentified_carried
        };
        Ok(Self {
            input_offsets,
            output_offsets,
            carried_quantities,
            carried_count,
            identified_streams: any_identified,
            port_carried_offsets,
            port_carried_slots,
        })
    }

    /// Number of ports.
    #[inline]
    #[must_use]
    pub fn ports(&self) -> usize {
        self.input_offsets.len() - 1
    }

    /// Length of the input vector.
    #[inline]
    #[must_use]
    pub fn input_len(&self) -> usize {
        self.input_offsets[self.input_offsets.len() - 1]
    }

    /// Length of the output vector.
    #[inline]
    #[must_use]
    pub fn output_len(&self) -> usize {
        self.output_offsets[self.output_offsets.len() - 1]
    }

    /// Range of `port` inside the input vector (empty for a signal output).
    #[inline]
    #[must_use]
    pub fn input_range(&self, port: usize) -> Range<usize> {
        self.input_offsets[port]..self.input_offsets[port + 1]
    }

    /// Range of `port` inside the output vector (empty for a signal input).
    #[inline]
    #[must_use]
    pub fn output_range(&self, port: usize) -> Range<usize> {
        self.output_offsets[port]..self.output_offsets[port + 1]
    }

    /// Total number of distinct carried inventory slots across all stream ports
    /// of this component.
    #[must_use]
    pub fn carried_len(&self) -> usize {
        self.carried_count
    }

    /// Canonical ordered union of identified carried quantities across all
    /// stream ports of this component (empty for non-stream or unidentified
    /// stream components).
    #[must_use]
    pub fn carried_quantities(&self) -> &[StreamQuantity] {
        &self.carried_quantities
    }

    /// Whether this component has at least one identified stream port.
    #[must_use]
    pub fn has_identified_streams(&self) -> bool {
        self.identified_streams
    }

    /// Component-level carried slots corresponding to each local carried
    /// coordinate of `port` (empty for non-stream ports or out-of-range port).
    #[must_use]
    pub fn port_carried_slots(&self, port: usize) -> &[usize] {
        let Some(&start) = self.port_carried_offsets.get(port) else {
            return &[];
        };
        let Some(&end) = self.port_carried_offsets.get(port + 1) else {
            return &[];
        };
        &self.port_carried_slots[start..end]
    }

    /// Component-level carried slot for local coordinate `local` on `port`.
    #[must_use]
    pub fn port_carried_slot(&self, port: usize, local: usize) -> Option<usize> {
        self.port_carried_slots(port).get(local).copied()
    }

    /// Local carried coordinate index on `port` mapped to component-level
    /// carried slot `carried`, or `None` if `port` does not carry it.
    #[must_use]
    pub fn port_local_for_carried(&self, port: usize, carried: usize) -> Option<usize> {
        self.port_carried_slots(port)
            .iter()
            .position(|&slot| slot == carried)
    }

    /// Component-level carried slot for semantic `quantity`, if present.
    #[must_use]
    pub fn carried_slot_of(&self, quantity: &StreamQuantity) -> Option<usize> {
        self.carried_quantities
            .iter()
            .position(|known| known == quantity)
    }
}

/// How a component's port map behaves, which decides how a block is solved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    /// Outputs are an affine function of inputs at a fixed state and step,
    /// and the slopes of that function depend on the step length alone,
    /// not on the state or the inputs. A component whose slopes move with
    /// its state declares [`Class::Smooth`].
    ExactLinear,
    /// Outputs are a differentiable function of inputs.
    Smooth,
    /// A scalar monotone relation; safeguarded bracketing converges.
    Monotone1d,
    /// Set-valued or switching (contact, stick-slip, phase change).
    NonSmooth,
}

/// A component's own account of one proposed step.
///
/// Port energies are not here: the kernel computes them from the wire values.
/// The first law for the step is
/// `sum(port energy in) = stored_change_j + numerical_loss_j`
/// within `energy_tolerance_j`. Physical dissipation is energy turned into
/// heat; it either stays in the component as stored thermal energy or leaves
/// through a heat port, so it is not a separate term of that balance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Receipt {
    /// Change of stored energy [J] as the owner computes it, without
    /// cancellation where the owner can avoid it.
    pub stored_change_j: f64,
    /// Physical dissipation [J] during the step. Never negative.
    pub dissipated_j: f64,
    /// Energy [J] the integrator lost (positive) or created (negative) that
    /// no physical law accounts for.
    pub numerical_loss_j: f64,
    /// Entropy generated inside the component [J/K]. Never negative.
    pub entropy_generated_j_per_k: f64,
    /// Absolute tolerance [J] the owner claims for its energy balance and
    /// for the re-measurement of its endpoints.
    ///
    /// It must cover the roundoff of [`Component::stored_energy_j`] at both
    /// ends of the step. When the stored energy is a sum of terms that cancel
    /// (kinetic plus a negative potential), that roundoff scales with the
    /// size of the terms, not of the total, and only the owner knows it. The
    /// audit trusts this number: a tolerance claimed too wide hides a leak
    /// from the audit, though not from the ledger's accepted-defect account.
    pub energy_tolerance_j: f64,
    /// Norm of the owner's solver residual; zero for a closed-form step.
    pub residual: f64,
    /// Tolerance the residual was required to meet.
    pub tolerance: f64,
}

impl Receipt {
    /// A receipt for a closed-form step with no dissipation and no loss.
    #[must_use]
    pub fn lossless(stored_change_j: f64, energy_tolerance_j: f64) -> Self {
        Self {
            stored_change_j,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: 0.0,
            energy_tolerance_j,
            residual: 0.0,
            tolerance: 0.0,
        }
    }
}

/// What a component answers to a proposed step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Proposal {
    /// The candidate state and outputs are filled for the whole step.
    Step(Receipt),
    /// The component will not take this step; retry every component with a
    /// step no longer than `dt_s` (an event was located, or accuracy failed).
    /// The candidate and the outputs are unspecified.
    Shorten {
        /// Longest step the component will take from this state [s].
        dt_s: f64,
    },
}

/// How the flow a power port returns ends its step.
///
/// A port that returns a flow returns the MEAN of it over the step: that is
/// what a held effort does its work on. What the flow is at the END of the
/// step the mean does not say, and a relation that depends on it has to be
/// told: dry friction holds a pair that ends its step with no slip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndOfStep {
    /// The midpoint relation: the flow ends the step at twice the mean the
    /// port returns less the flow it began the step with. The default
    /// promise, and exact for a component stepped by the midpoint rule.
    Midpoint,
    /// The flow at the step's end is returned on the signal output with
    /// this index into [`Component::ports`], coefficient for coefficient.
    Told(usize),
    /// Neither: the flow does not end its step by the midpoint relation and
    /// its end is not returned. A system does not join such a port to a
    /// load line.
    Untold,
}

/// Which sign change of a component's state-dependent guard triggers an event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardDirection {
    /// Either negative-to-nonnegative or positive-to-nonpositive.
    Either,
    /// Negative-to-nonnegative.
    Rising,
    /// Positive-to-nonpositive.
    Falling,
}

impl GuardDirection {
    /// Whether the endpoint values bracket a crossing in this direction.
    #[must_use]
    pub fn crosses(self, before: f64, after: f64) -> bool {
        match self {
            Self::Either => (before < 0.0 && after >= 0.0) || (before > 0.0 && after <= 0.0),
            Self::Rising => before < 0.0 && after >= 0.0,
            Self::Falling => before > 0.0 && after <= 0.0,
        }
    }

    /// Whether a guard sitting exactly on zero on entry is moving into the
    /// crossing side over a trial step.
    #[must_use]
    pub fn enters_from_zero(self, after: f64) -> bool {
        match self {
            Self::Either => after != 0.0,
            Self::Rising => after > 0.0,
            Self::Falling => after < 0.0,
        }
    }
}

/// A component's own account of one instantaneous (`dt = 0`) mode-change or
/// impact reset at a located event.
///
/// The first law for an instantaneous reset is
/// `stored_change_j + emitted_heat_j = 0` within `energy_tolerance_j`, where
/// `emitted_heat_j` is `dissipated_j` when `heat_port` is `Some` and `0.0`
/// otherwise. Passivity requires `stored_change_j <= energy_tolerance_j`
/// (stored energy never increases across an impact or mode reset),
/// `dissipated_j >= 0.0`, and `entropy_generated_j_per_k >= 0.0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResetReceipt {
    /// Change of stored energy across the reset [J]: `E_after - E_before`.
    pub stored_change_j: f64,
    /// Physical energy dissipated into heat during the reset [J]. Never negative.
    pub dissipated_j: f64,
    /// Optional index into [`Component::ports`] of a scalar [`Carrier::Heat`]
    /// port with [`PortRole::EffortIn`] through which `dissipated_j` leaves
    /// the component as an instantaneous heat impulse.
    pub heat_port: Option<usize>,
    /// Entropy generated inside the component across the reset [J/K]. Never negative.
    pub entropy_generated_j_per_k: f64,
    /// Absolute tolerance [J] for endpoint re-measurement and first-law audit.
    pub energy_tolerance_j: f64,
}

impl ResetReceipt {
    /// A lossless discrete mode transition with no energy jump and no emitted heat.
    #[must_use]
    pub fn mode_switch(energy_tolerance_j: f64) -> Self {
        Self {
            stored_change_j: 0.0,
            dissipated_j: 0.0,
            heat_port: None,
            entropy_generated_j_per_k: 0.0,
            energy_tolerance_j,
        }
    }

    /// An impact or dissipative reset converting `dissipated_j >= 0` of stored
    /// energy into an instantaneous heat impulse emitted through `heat_port`
    /// at positive route temperature `temperature_k` [K].
    #[must_use]
    pub fn impact(
        dissipated_j: f64,
        heat_port: usize,
        temperature_k: f64,
        energy_tolerance_j: f64,
    ) -> Self {
        Self {
            stored_change_j: -dissipated_j,
            dissipated_j,
            heat_port: Some(heat_port),
            entropy_generated_j_per_k: if dissipated_j == 0.0 {
                0.0
            } else {
                dissipated_j / temperature_k
            },
            energy_tolerance_j,
        }
    }
}

/// A thermal receiver's account of absorbing an instantaneous heat impulse [J]
/// routed from a partner's impact or dissipative reset.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeatImpulseReceipt {
    /// Energy and entropy receipt for the instantaneous heat absorption.
    pub receipt: Receipt,
    /// Representative positive delivery temperature [K] at the receiving heat
    /// port for entropy accounting (`port_entropy_in = heat_j / temperature_k`).
    pub temperature_k: f64,
}

/// The mandatory tier: a pure step from an accepted state to a candidate.
///
/// The system owns every state. `propose` reads the accepted state and writes
/// a candidate slot; nothing is published until every component of the system
/// has proposed and admitted.
pub trait Component {
    /// Accepted state. Owned by the system, never by the component.
    type State: Clone;
    /// The owner's typed refusal. It is carried to the caller unchanged.
    type Error: fmt::Debug + 'static;

    /// Ports in a stable order; index `i` is the same port in every call.
    fn ports(&self) -> &[PortSpec];

    /// SI dimensions of this component's dynamic scalar state coordinate, when declared.
    fn state_dimensions(&self) -> Option<Dims> {
        None
    }

    /// How the port map behaves.
    fn class(&self) -> Class;

    /// Stored energy [J] of a state, measured from the state alone.
    ///
    /// The kernel uses it to re-measure endpoints independently of receipts.
    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error>;

    /// Stored mass [kg], measured from the state when this owner exposes it.
    ///
    /// `None` means unavailable, not zero. A stateless stream transport may
    /// return `Some(0.0)`. Available inventories must be finite and nonnegative.
    fn stored_mass_kg(&self, _state: &Self::State) -> Result<Option<f64>, Self::Error> {
        Ok(None)
    }

    /// Stored entropy [J/K], measured from the state when this owner exposes
    /// it.
    ///
    /// `None` means unavailable, not zero, and is the default. Entropy has a
    /// free reference: an owner that declares it states its reference, and
    /// available values must be finite but may be negative. Declaring opts
    /// into [`audit_entropy_step`]: the entropy the ports carry in plus the
    /// receipt's `entropy_generated_j_per_k` must equal the measured change
    /// to roundoff relative to the inventories reported here, so a reference
    /// far from the states loosens that check in proportion.
    fn stored_entropy_j_per_k(&self, _state: &Self::State) -> Result<Option<f64>, Self::Error> {
        Ok(None)
    }

    /// Independently measured inventory of one carried stream coordinate.
    ///
    /// `carried` indexes the component's canonical carried-coordinate layout
    /// (`0..PortLayout::carried_len()`, which matches the local ordinal for
    /// single-basis and unidentified streams). `None` is unavailable; stateless
    /// transport can declare `Some(0.0)`. Finite signed inventories are allowed
    /// (for example a momentum coordinate). Declaring one opts into
    /// conservation: reactions must be declared through
    /// [`Self::carried_production`] and [`Self::reaction_basis`], never
    /// masqueraded as transport.
    fn stored_carried_quantity(
        &self,
        _state: &Self::State,
        _carried: usize,
    ) -> Result<Option<f64>, Self::Error> {
        Ok(None)
    }

    /// Step-averaged net internal reactive production rate
    /// `[inventory unit / s]` of component carried slot `carried` over the step
    /// `dt_s` from `old` to `new`.
    ///
    /// Positive values denote production; negative values denote consumption.
    /// `Ok(None)` (the default) declares no reactive production. Any nonzero
    /// production requires [`Self::reaction_basis`] to supply an
    /// [`ElementalMatrix`] and species [`MolarMass`] table so
    /// [`audit_carried_reactions`] can prove `A * (m_dot / M) == 0` and
    /// `sum(m_dot) == 0`.
    fn carried_production(
        &self,
        _old: &Self::State,
        _new: &Self::State,
        _dt_s: f64,
        _carried: usize,
    ) -> Result<Option<f64>, Self::Error> {
        Ok(None)
    }

    /// Elemental stoichiometry matrix and species molar masses `[kg/mol]`
    /// governing reactive [`Self::carried_production`].
    ///
    /// `None` (the default) declares a non-reacting component.
    fn reaction_basis(&self) -> Option<(&ElementalMatrix, &[(SpeciesId, MolarMass)])> {
        None
    }

    /// Largest step not above `proposed_s` the component accepts from `state`.
    fn limit_dt_s(&self, _state: &Self::State, proposed_s: f64) -> Result<f64, Self::Error> {
        Ok(proposed_s)
    }

    /// Time [s] from `state` to the component's next scheduled event, if it
    /// has one. The driver never steps past it.
    fn next_event_s(&self, _state: &Self::State) -> Option<f64> {
        None
    }

    /// How the flow that power port `port` returns ends its step. Asked
    /// only of a port that returns a flow.
    ///
    /// The default is the midpoint relation. A component whose step is not
    /// the midpoint rule's (one that is exact for a held effort, say) must
    /// not keep the default: it returns the end of the flow on a signal
    /// output and names it, or answers [`EndOfStep::Untold`].
    fn end_of_step(&self, _port: usize) -> EndOfStep {
        EndOfStep::Midpoint
    }

    /// Structural bitmask of input ports (bit `p` = port index `p`) whose
    /// values may affect the output values of `output_port`.
    ///
    /// Defaults to `u64::MAX` (conservative: every input port may affect every
    /// output port). A component with at most 64 ports whose output port is
    /// structurally independent of an input port (for example, a
    /// constant-damping [`Damper`] whose mechanical forces and heat rate do not
    /// depend on its thermal port's temperature, even though its receipt reads
    /// temperature for entropy) may clear that bit so the driver skips no-op
    /// Jacobian columns. Conformance checks verify that perturbing any cleared
    /// input port leaves `output_port` bitwise unchanged.
    fn output_input_mask(&self, _output_port: usize) -> u64 {
        u64::MAX
    }

    /// Structural bitmask of input ports (bit `p` = port index `p`) on which
    /// the output values of `output_port` depend *nonlinearly* (i.e. whose
    /// partial derivative may vary with the operating point within a step of
    /// fixed `dt_s`).
    ///
    /// Clearing bit `p` promises that, for fixed step length `dt_s`, every
    /// coefficient of `output_port` has a constant partial derivative with
    /// respect to every coefficient of input port `p` (independent of both the
    /// operating point `inputs` and the accepted state `old`, matching
    /// [`Class::ExactLinear`]). The driver uses this together with [`Self::output_input_mask`]
    /// to cache linear Schur-complement LU factors and linear Jacobian entries
    /// across Newton iterations and constant-`dt_s` steps even inside blocks
    /// that also carry nonlinear outputs (for example, a constant-damping
    /// mechanical damper paired with quadratic viscous heat).
    ///
    /// Defaults to `0` when [`Self::class`] is [`Class::ExactLinear`], and
    /// [`Self::output_input_mask`] otherwise (conservative). Conformance
    /// checks verify that cleared bits have constant directional slopes across
    /// perturbed operating points.
    fn output_nonlinear_mask(&self, output_port: usize) -> u64 {
        if self.class() == Class::ExactLinear {
            0
        } else {
            self.output_input_mask(output_port)
        }
    }

    /// Propose one step of `dt_s` from `old` under held `inputs`.
    ///
    /// `inputs` and `outputs` follow [`PortLayout`]. `new` is a candidate slot
    /// whose content on entry is unspecified: write all of it, read none of
    /// it. The call must be pure: equal arguments give bitwise-equal results,
    /// and nothing observable changes outside `new` and `outputs`. Poll `cx`
    /// at bounded intervals and return the owner's cancellation error.
    fn propose(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error>;

    /// Last chance to refuse, called after every partner proposed with the
    /// final interface values and before anything is published.
    fn admit(
        &self,
        _old: &Self::State,
        _new: &Self::State,
        _receipt: &Receipt,
    ) -> Result<(), Self::Error> {
        Ok(())
    }

    /// The charter of the codec of this component's state, if it has one.
    ///
    /// A system can be written to a durable snapshot only when every member
    /// declares one. The identities derived from it name the state's type,
    /// its schema and its codec in the snapshot's identity. `None`, the
    /// default, has no codec: [`Self::encode_state`] and
    /// [`Self::decode_state`] then refuse.
    const STATE_CHARTER: Option<StateIdentityCharterV2> = None;

    /// Append `state` to `words` as plain 64-bit words, an `f64` as its
    /// bits, in the grammar [`Self::STATE_CHARTER`] declares. Returns false,
    /// the default, for a component without a codec; it then appends
    /// nothing.
    fn encode_state(&self, _state: &Self::State, _words: &mut Vec<u64>) -> bool {
        false
    }

    /// The state that [`Self::encode_state`] wrote as exactly `words`, or
    /// `None` to refuse them: a count this component does not write, or
    /// values its states never hold. The default refuses everything.
    fn decode_state(&self, _words: &[u64]) -> Option<Self::State> {
        None
    }

    /// Append the bits of what fixes this component's physics, its
    /// parameters, to `words`. A durable snapshot is refused by a system
    /// whose member appends other words than the system that wrote it, so a
    /// state is not resumed into other physics under the same graph. The
    /// default appends nothing.
    fn identity_words(&self, _words: &mut Vec<u64>) {}

    /// Number of continuous state-dependent event guards this component
    /// exposes. The default is `0` (no state-triggered guards).
    fn guard_count(&self) -> usize {
        0
    }

    /// Crossing direction of guard `index` (`0..self.guard_count()`).
    fn guard_direction(&self, _index: usize) -> GuardDirection {
        GuardDirection::Either
    }

    /// Evaluate all declared state guards of `state` into `out` (length
    /// `self.guard_count()`).
    ///
    /// Must be a pure, continuous function of accepted `state` alone, never
    /// depending on last-step port means or solver diagnostics.
    fn eval_guards(&self, _state: &Self::State, _out: &mut [f64]) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Apply an instantaneous (`dt = 0`) mode change or impact reset at a
    /// located event.
    ///
    /// `inputs` holds the component's port inputs at the event instant in
    /// [`PortLayout`] order (heat-source ports carry their route temperature
    /// [K]). `triggered` lists the local guard indices (`0..self.guard_count()`)
    /// that triggered on this component. Write the complete post-reset state
    /// to `new` (read nothing from `new`). The call must be pure and poll
    /// `cx`.
    ///
    /// The default is a lossless identity reset (`*new = old.clone()`).
    fn apply_reset(
        &self,
        old: &Self::State,
        _inputs: &[f64],
        _triggered: &[usize],
        new: &mut Self::State,
        _cx: &Cx<'_>,
    ) -> Result<ResetReceipt, Self::Error> {
        *new = old.clone();
        Ok(ResetReceipt::mode_switch(0.0))
    }

    /// Absorb an instantaneous heat impulse `heat_j >= 0` [J] arriving on
    /// scalar [`Carrier::Heat`] ([`PortRole::FlowIn`]) port `port` from a
    /// partner's impact or dissipative reset.
    ///
    /// Returns `Ok(None)` by default (this component does not accept
    /// instantaneous heat impulses; the driver refuses routing one to it).
    fn receive_heat_impulse(
        &self,
        _old: &Self::State,
        _port: usize,
        _heat_j: f64,
        _new: &mut Self::State,
        _cx: &Cx<'_>,
    ) -> Result<Option<HeatImpulseReceipt>, Self::Error> {
        Ok(None)
    }
}

/// Optional tier: derivative of the port map of [`Component::propose`].
///
/// The map is `outputs = f(inputs)` at fixed `old` and `dt_s`. A type cannot
/// offer a tangent without the mandatory tier:
///
/// ```compile_fail
/// use fs_exec::Cx;
/// use fs_ports::component::PortTangent;
/// struct NotAComponent;
/// impl PortTangent for NotAComponent {
///     fn jvp(&self, _: &(), _: f64, _: &[f64], _: &[f64], _: &mut [f64], _: &Cx<'_>)
///         -> Result<(), ()> { Ok(()) }
///     fn vjp(&self, _: &(), _: f64, _: &[f64], _: &[f64], _: &mut [f64], _: &Cx<'_>)
///         -> Result<(), ()> { Ok(()) }
/// }
/// ```
pub trait PortTangent: Component {
    /// `d_outputs = (df/d inputs) d_inputs`.
    fn jvp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error>;

    /// `bar_inputs = (df/d inputs)^T bar_outputs`.
    fn vjp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error>;
}

/// Optional tier: a relation at power ports that is not a function of the
/// flow, solved on the load line its neighbours present.
///
/// Dry friction holds any force up to its limit at zero slip, and a closed
/// contact pushes with whatever keeps its gap closed: the effort such a
/// component returns is not a function of the flow it receives, so a solver
/// cannot iterate on that flow. What its neighbours do with an effort is a
/// function, and frozen at an iterate it is affine:
///
/// ```text
/// flow = released - compliance * effort
/// ```
///
/// `released` is the flow the ports would have if the component returned no
/// effort, and `compliance` says how much of it each unit of effort takes
/// away. The component finds the point of that line its own relation
/// allows, and steps there.
///
/// A type cannot offer this tier without the mandatory one:
///
/// ```compile_fail
/// use fs_exec::Cx;
/// use fs_ports::component::{LoadLine, Proposal};
/// struct NotAComponent;
/// impl LoadLine for NotAComponent {
///     fn line_ports(&self) -> &[usize] { &[] }
///     fn propose_on_line(&self, _: &(), _: f64, _: &[f64], _: &[f64], _: &mut (),
///         _: &mut [f64], _: &Cx<'_>) -> Result<Proposal, ()> { unimplemented!() }
/// }
/// ```
pub trait LoadLine: Component {
    /// The ports the line spans, as indices into [`Component::ports`], in
    /// increasing order and at least one. Each is a power port of role
    /// [`PortRole::FlowIn`]: it receives a flow and returns an effort. Their
    /// coefficients, in port order, are the line's flows and efforts.
    fn line_ports(&self) -> &[usize];

    /// Per port of [`Self::line_ports`], in that order: the signal input
    /// that receives the flow of that port at the END of the step, as an
    /// index into [`Component::ports`], or `None`. Where the list is
    /// shorter than the line (the default is empty) the other ports have
    /// none.
    ///
    /// A port with none takes the flow it is given to end the step by the
    /// midpoint relation ([`EndOfStep::Midpoint`]), and a system joins it
    /// only to neighbours that promise that, unless the line reads mean
    /// flows only ([`Self::reads_mean_flows_only`]). A port with an end
    /// input is joined only to neighbours that tell the end of their flow
    /// ([`EndOfStep::Told`]); the system makes the wire, with the signs and
    /// ratios of the port's own junction, and nothing else is connected to
    /// the input. It has the width of its port.
    fn line_ends(&self) -> &[Option<usize>] {
        &[]
    }

    /// Whether the line reads its ports' flows only through their means:
    /// its proposal and its new state are functions of its own state and of
    /// its ports' mean flows over the step, and its state stores no flow. A
    /// contact's closure moves by `dt` times the mean closure rate; a
    /// dry-friction pair's stick depends on how the flow ends the step.
    ///
    /// A system joins a port of such a line that names no end input to
    /// neighbours of every [`EndOfStep`]. A wrong `true` admits a neighbour
    /// whose end the line would then misread, so only a line whose law has
    /// been read for it answers `true`, per instance, and a line that names
    /// any end input ([`Self::line_ends`]) answers `false`. The default is
    /// `false`.
    fn reads_mean_flows_only(&self) -> bool {
        false
    }

    /// [`Component::propose`] on the load line.
    ///
    /// `inputs` is as for `propose`, except that at the line's ports it
    /// holds the released flows. `compliance` is the square matrix of the
    /// line, row-major over the line's coefficients, so that
    /// `flow[i] = released[i] - sum(compliance[i][j] * effort[j])`. It need
    /// not be symmetric; its symmetric part is not negative. A coefficient
    /// whose flow is prescribed has a zero row and column.
    ///
    /// For a component that names end inputs ([`Self::line_ends`]) the
    /// square matrix is followed by one more row per coefficient of those
    /// inputs, in port order, and `inputs` holds the released END flows
    /// there: with `n` the line's coefficients,
    /// `end[k] = released_end[k] - sum(compliance[n + k][j] * effort[j])`.
    /// A component that names none is handed the square matrix alone.
    ///
    /// The efforts the component settles on are its outputs at the line's
    /// ports. The candidate, the other outputs and the receipt are those of
    /// the step at the flows on the line, not at the released ones. With
    /// `compliance` all zero the call is `propose`, to the bit. The purity
    /// rules of `propose` hold.
    #[allow(clippy::too_many_arguments)]
    fn propose_on_line(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        compliance: &[f64],
        new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error>;
}

/// Optional tier: the step as a residual in the component's own unknowns.
///
/// `residual(z) = 0` defines the step for held `inputs`. A monolithic solve
/// assembles these residuals with the connection equations.
///
/// ```compile_fail
/// use fs_exec::Cx;
/// use fs_ports::component::{Receipt, StageResidual};
/// struct NotAComponent;
/// impl StageResidual for NotAComponent {
///     fn unknowns(&self) -> usize { 0 }
///     fn initial_guess(&self, _: &(), _: f64, _: &[f64], _: &mut [f64]) -> Result<(), ()> { Ok(()) }
///     fn residual(&self, _: &(), _: f64, _: &[f64], _: &[f64], _: &mut [f64], _: &mut [f64], _: &Cx<'_>)
///         -> Result<(), ()> { Ok(()) }
///     fn jvp_z(&self, _: &(), _: f64, _: &[f64], _: &[f64], _: &[f64], _: &mut [f64], _: &mut [f64], _: &Cx<'_>)
///         -> Result<(), ()> { Ok(()) }
///     fn vjp_z(&self, _: &(), _: f64, _: &[f64], _: &[f64], _: &[f64], _: &[f64], _: &mut [f64], _: &Cx<'_>)
///         -> Result<(), ()> { Ok(()) }
///     fn accept(&self, _: &(), _: f64, _: &[f64], _: &[f64], _: &mut (), _: &Cx<'_>)
///         -> Result<Receipt, ()> {
///         Ok(Receipt::lossless(0.0, 0.0))
///     }
/// }
/// ```
pub trait StageResidual: Component {
    /// Number of unknowns `z`.
    fn unknowns(&self) -> usize;

    /// A starting `z` for the step from `old`.
    fn initial_guess(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        z: &mut [f64],
    ) -> Result<(), Self::Error>;

    /// Residual `r(z)` and the port outputs implied by `z`.
    #[allow(clippy::too_many_arguments)]
    fn residual(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        r: &mut [f64],
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error>;

    /// Directional derivative of residual and outputs along `dz` at `z`.
    #[allow(clippy::too_many_arguments)]
    fn jvp_z(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        dz: &[f64],
        dr: &mut [f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error>;

    /// Transposed action: `bar_z = (dr/dz)^T bar_r + (d outputs/dz)^T bar_outputs`.
    #[allow(clippy::too_many_arguments)]
    fn vjp_z(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        bar_r: &[f64],
        bar_outputs: &[f64],
        bar_z: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error>;

    /// Build the candidate state and receipt from converged unknowns. `cx`
    /// serves any work the receipt needs, as it serves `propose`'s.
    fn accept(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        new: &mut Self::State,
        cx: &Cx<'_>,
    ) -> Result<Receipt, Self::Error>;
}

/// A step that broke the contract, named by the law it broke.
#[derive(Debug, Clone, PartialEq)]
pub enum ContractViolation {
    /// An owner's identified stream ports disagree on a conserved coordinate
    /// used by the same ordinal inventory measurement, declare conflicting SI
    /// dimensions for the same semantic quantity, or mix identified and
    /// unidentified streams.
    StreamCoordinate {
        /// Earlier port.
        a: String,
        /// Conflicting port.
        b: String,
        /// Zero-based carried coordinate.
        carried: usize,
    },
    /// Two identified stream ports on the same component share a medium or
    /// carried quantity identity while declaring different enthalpy references.
    StreamDatumMismatch {
        /// Earlier port.
        a: String,
        /// Conflicting port.
        b: String,
        /// Enthalpy reference of port `a`.
        reference_a: String,
        /// Enthalpy reference of port `b`.
        reference_b: String,
    },
    /// A canonical stream basis could not be built from the supplied identifier.
    InvalidStreamBasis {
        /// Why the basis declaration was refused.
        reason: &'static str,
        /// Rejected identifier text.
        detail: String,
    },
    /// Reactive `carried_production` lacks a valid elemental/molar-mass basis.
    ReactionBasis {
        /// Why the reaction basis was refused.
        reason: &'static str,
    },
    /// Reactive mass production rates fail `sum(m_dot) == 0`.
    ReactionMassImbalance {
        /// Net mass production rate sum [kg/s].
        mass_rate_sum_kg_s: f64,
        /// Applied tolerance [kg/s].
        tolerance_kg_s: f64,
    },
    /// Reactive molar production rates `n_dot_i = m_dot_i / M_i` fail
    /// `A * n_dot == 0` for `element`.
    ElementalImbalance {
        /// Canonical element symbol whose balance failed.
        element: String,
        /// Net molar production rate of `element` [mol/s].
        residual_mol_s: f64,
        /// Applied tolerance [mol/s].
        tolerance_mol_s: f64,
    },
    /// Two conserved stream coordinates use the same semantic identity.
    DuplicateStreamQuantity {
        /// Earlier coordinate, zero-based after mass and enthalpy.
        first: usize,
        /// Repeated coordinate.
        index: usize,
    },
    /// Adding mass and enthalpy to the carried coordinates overflows a width.
    StreamWidth {
        /// Number of carried coordinates requested.
        carried: usize,
    },
    /// A carried inventory is available at only one endpoint.
    CarriedAvailability {
        /// Zero-based carried coordinate.
        carried: usize,
        /// Inventory availability before the step.
        old_available: bool,
        /// Inventory availability after the step.
        new_available: bool,
    },
    /// A declared carried inventory is not finite.
    StoredCarried {
        /// Zero-based carried coordinate.
        carried: usize,
        /// Accepted or candidate endpoint.
        endpoint: &'static str,
        /// Rejected inventory, in its declared unit.
        value: f64,
    },
    /// Transport does not close an independently measured carried inventory.
    CarriedBalance {
        /// Zero-based carried coordinate.
        carried: usize,
        /// Signed transported amount into the owner.
        port_in: f64,
        /// Change in the measured inventory.
        stored_change: f64,
        /// Roundoff allowance in the inventory's unit.
        tolerance: f64,
    },
    /// Two ports of one component share an identifier.
    DuplicatePort {
        /// The repeated identifier.
        port: String,
    },
    /// A port's carrier disagrees with its role.
    PortRole {
        /// The offending port.
        port: String,
    },
    /// A field metric does not have one entry per row and column.
    MetricShape {
        /// Number of rows and columns.
        width: usize,
        /// Number of supplied coefficients.
        entries: usize,
    },
    /// A field metric coefficient is not finite.
    MetricCoefficient {
        /// Row-major coefficient index.
        index: usize,
        /// Rejected coefficient.
        value: f64,
    },
    /// Mirrored coefficients of a field metric differ.
    MetricAsymmetric {
        /// Row of the lower-triangular entry.
        row: usize,
        /// Column of the lower-triangular entry.
        column: usize,
    },
    /// A field metric has a nonpositive Cholesky pivot.
    MetricPivot {
        /// Diagonal index.
        index: usize,
        /// Rejected pivot before taking its square root.
        value: f64,
    },
    /// A field metric's Cholesky factorization is not representable.
    MetricFactorization {
        /// Factor row.
        row: usize,
        /// Factor column.
        column: usize,
        /// Nonfinite residual or factor.
        value: f64,
    },
    /// The port list or an input or output vector has the wrong length for
    /// the layout or field metric.
    VectorLength {
        /// Which list or vector has the wrong length.
        vector: &'static str,
        /// Required length.
        expected: usize,
        /// Length supplied.
        actual: usize,
    },
    /// A value that must be finite is not.
    NonFinite {
        /// The quantity.
        quantity: &'static str,
    },
    /// The step is not positive and finite.
    Step {
        /// The rejected step [s].
        dt_s: f64,
    },
    /// Physical dissipation or entropy generation is negative.
    NegativeProduction {
        /// "dissipated_j" or "entropy_generated_j_per_k".
        quantity: &'static str,
        /// The reported value.
        value: f64,
    },
    /// Stored mass is available at only one endpoint of a step.
    MassAvailability {
        /// Whether the accepted endpoint exposes its inventory.
        old_available: bool,
        /// Whether the candidate endpoint exposes its inventory.
        new_available: bool,
    },
    /// An available mass inventory is negative or nonfinite.
    StoredMass {
        /// The accepted or candidate endpoint.
        endpoint: &'static str,
        /// Rejected mass [kg].
        value_kg: f64,
    },
    /// Net port mass does not equal the measured inventory change.
    MassBalance {
        /// Net mass into the component through its ports [kg].
        port_mass_in_kg: f64,
        /// Measured inventory change [kg].
        stored_change_kg: f64,
        /// Roundoff allowance [kg].
        tolerance_kg: f64,
    },
    /// Stored entropy is available at only one endpoint of a step.
    EntropyAvailability {
        /// Whether the accepted endpoint exposes its inventory.
        old_available: bool,
        /// Whether the candidate endpoint exposes its inventory.
        new_available: bool,
    },
    /// An available entropy inventory is not finite.
    StoredEntropy {
        /// The accepted or candidate endpoint.
        endpoint: &'static str,
        /// Rejected entropy [J/K].
        value_j_per_k: f64,
    },
    /// Port entropy plus generated entropy does not equal the measured
    /// inventory change.
    EntropyBalance {
        /// Net entropy into the component through its ports [J/K].
        port_entropy_in_j_per_k: f64,
        /// Entropy generated, from the receipt [J/K].
        entropy_generated_j_per_k: f64,
        /// Measured inventory change [J/K].
        stored_change_j_per_k: f64,
        /// Roundoff allowance [J/K].
        tolerance_j_per_k: f64,
    },
    /// Port energy does not equal stored change plus numerical loss.
    EnergyBalance {
        /// Net energy into the component through its ports [J].
        port_energy_in_j: f64,
        /// Stored change from the receipt [J].
        stored_change_j: f64,
        /// Numerical loss from the receipt [J].
        numerical_loss_j: f64,
        /// Tolerance the receipt claimed [J]; the audit also allowed
        /// `f64::MIN_POSITIVE`, the f64 underflow allowance.
        tolerance_j: f64,
    },
    /// The receipt's stored change disagrees with the re-measured endpoints.
    EndpointEnergy {
        /// Stored energy of the candidate minus that of the accepted state [J].
        measured_change_j: f64,
        /// Stored change from the receipt [J].
        stored_change_j: f64,
        /// Tolerance applied [J].
        tolerance_j: f64,
    },
    /// Declared power-port dimensions fail `effort * metric * flow == Power`.
    PortDimensions {
        /// Effort dimensions.
        effort: Dims,
        /// Flow dimensions.
        flow: Dims,
        /// Duality-metric dimensions.
        metric: Dims,
    },
    /// The owner's residual exceeds its own tolerance.
    Residual {
        /// Reported residual.
        residual: f64,
        /// Reported tolerance.
        tolerance: f64,
    },
    /// An instantaneous mode or impact reset increased stored energy.
    ResetEnergyIncrease {
        /// Stored energy before the reset [J].
        before_j: f64,
        /// Stored energy after the reset [J].
        after_j: f64,
        /// Tolerance applied [J].
        tolerance_j: f64,
    },
    /// A reset or heat-impulse named a port index that is not a compatible
    /// scalar heat port.
    ResetHeatPort {
        /// The offending port index.
        port: usize,
    },
    /// A heat-impulse receipt reported a non-positive or non-finite delivery
    /// temperature.
    HeatImpulseTemperature {
        /// Rejected delivery temperature [K].
        temperature_k: f64,
    },
}

impl fmt::Display for ContractViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StreamCoordinate { a, b, carried } => write!(
                f,
                "stream ports `{a}` and `{b}` disagree on conserved coordinate {carried}"
            ),
            Self::StreamDatumMismatch {
                a,
                b,
                reference_a,
                reference_b,
            } => write!(
                f,
                "stream ports `{a}` ({reference_a}) and `{b}` ({reference_b}) share a medium or \
                 carried quantity across incompatible enthalpy datums"
            ),
            Self::InvalidStreamBasis { reason, detail } => {
                write!(f, "invalid stream basis ({reason}): `{detail}`")
            }
            Self::ReactionBasis { reason } => write!(f, "invalid reaction basis: {reason}"),
            Self::ReactionMassImbalance {
                mass_rate_sum_kg_s,
                tolerance_kg_s,
            } => write!(
                f,
                "reactive carried mass production sum {mass_rate_sum_kg_s} kg/s exceeds tolerance \
                 {tolerance_kg_s} kg/s"
            ),
            Self::ElementalImbalance {
                element,
                residual_mol_s,
                tolerance_mol_s,
            } => write!(
                f,
                "reactive elemental balance for `{element}`: residual {residual_mol_s} mol/s \
                 exceeds tolerance {tolerance_mol_s} mol/s"
            ),
            Self::DuplicateStreamQuantity { first, index } => write!(
                f,
                "stream coordinates {first} and {index} repeat a quantity identity"
            ),
            Self::StreamWidth { carried } => write!(
                f,
                "stream with {carried} carried coordinates has an unrepresentable width"
            ),
            Self::CarriedAvailability {
                carried,
                old_available,
                new_available,
            } => write!(
                f,
                "carried inventory {carried} availability changed: accepted {old_available}, candidate {new_available}"
            ),
            Self::StoredCarried {
                carried,
                endpoint,
                value,
            } => write!(
                f,
                "carried inventory {carried} at {endpoint} is not finite: {value}"
            ),
            Self::CarriedBalance {
                carried,
                port_in,
                stored_change,
                tolerance,
            } => write!(
                f,
                "carried inventory {carried}: port input {port_in} != stored change {stored_change} within {tolerance}"
            ),
            Self::DuplicatePort { port } => write!(f, "port identifier `{port}` is used twice"),
            Self::PortRole { port } => {
                write!(
                    f,
                    "port `{port}` has a carrier that disagrees with its role"
                )
            }
            Self::MetricShape { width, entries } => write!(
                f,
                "field metric of width {width} has {entries} entries, expected a square matrix"
            ),
            Self::MetricCoefficient { index, value } => {
                write!(
                    f,
                    "field metric coefficient {index} = {value} is not finite"
                )
            }
            Self::MetricAsymmetric { row, column } => write!(
                f,
                "field metric entries ({row}, {column}) and ({column}, {row}) differ"
            ),
            Self::MetricPivot { index, value } => write!(
                f,
                "field metric Cholesky pivot {index} = {value} is not positive"
            ),
            Self::MetricFactorization { row, column, value } => write!(
                f,
                "field metric Cholesky factor ({row}, {column}) = {value} is not finite"
            ),
            Self::VectorLength {
                vector,
                expected,
                actual,
            } => write!(
                f,
                "{vector} has length {actual}, the port layout needs {expected}"
            ),
            Self::NonFinite { quantity } => write!(f, "{quantity} is not finite"),
            Self::Step { dt_s } => write!(f, "step {dt_s} s is not positive and finite"),
            Self::NegativeProduction { quantity, value } => {
                write!(f, "{quantity} = {value} is negative")
            }
            Self::MassAvailability {
                old_available,
                new_available,
            } => write!(
                f,
                "stored mass availability changed: accepted={old_available}, candidate={new_available}"
            ),
            Self::StoredMass { endpoint, value_kg } => {
                write!(
                    f,
                    "{endpoint} stored mass {value_kg} kg is not finite and nonnegative"
                )
            }
            Self::MassBalance {
                port_mass_in_kg,
                stored_change_kg,
                tolerance_kg,
            } => write!(
                f,
                "mass balance: port mass in {port_mass_in_kg} kg != stored change \
                 {stored_change_kg} kg within {tolerance_kg} kg"
            ),
            Self::EntropyAvailability {
                old_available,
                new_available,
            } => write!(
                f,
                "stored entropy availability changed: accepted={old_available}, \
                 candidate={new_available}"
            ),
            Self::StoredEntropy {
                endpoint,
                value_j_per_k,
            } => write!(
                f,
                "{endpoint} stored entropy {value_j_per_k} J/K is not finite"
            ),
            Self::EntropyBalance {
                port_entropy_in_j_per_k,
                entropy_generated_j_per_k,
                stored_change_j_per_k,
                tolerance_j_per_k,
            } => write!(
                f,
                "entropy balance: port entropy in {port_entropy_in_j_per_k} J/K + generated \
                 {entropy_generated_j_per_k} J/K != stored change {stored_change_j_per_k} J/K \
                 within {tolerance_j_per_k} J/K"
            ),
            Self::EnergyBalance {
                port_energy_in_j,
                stored_change_j,
                numerical_loss_j,
                tolerance_j,
            } => write!(
                f,
                "first law: port energy in {port_energy_in_j} J != stored change \
                 {stored_change_j} J + numerical loss {numerical_loss_j} J within {tolerance_j} J"
            ),
            Self::EndpointEnergy {
                measured_change_j,
                stored_change_j,
                tolerance_j,
            } => write!(
                f,
                "endpoint energy: measured change {measured_change_j} J != receipt \
                 {stored_change_j} J within {tolerance_j} J"
            ),
            Self::PortDimensions {
                effort,
                flow,
                metric,
            } => write!(
                f,
                "power port dimensions effort {effort:?} * metric {metric:?} * flow {flow:?} do not equal power [W]"
            ),
            Self::Residual {
                residual,
                tolerance,
            } => write!(
                f,
                "residual {residual} exceeds the owner's tolerance {tolerance}"
            ),
            Self::ResetEnergyIncrease {
                before_j,
                after_j,
                tolerance_j,
            } => write!(
                f,
                "reset increased stored energy from {before_j} J to {after_j} J \
                 (exceeding tolerance {tolerance_j} J)"
            ),
            Self::ResetHeatPort { port } => {
                write!(
                    f,
                    "reset heat port index {port} is not a valid scalar heat port"
                )
            }
            Self::HeatImpulseTemperature { temperature_k } => write!(
                f,
                "heat-impulse delivery temperature {temperature_k} K is not positive and finite"
            ),
        }
    }
}

impl std::error::Error for ContractViolation {}

/// Measured inventory closure for an owner that exposes its stored mass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MassStepAudit {
    /// Net mass into the component through all stream ports [kg].
    pub port_mass_in_kg: f64,
    /// Candidate inventory minus accepted inventory [kg].
    pub stored_change_kg: f64,
    /// `port_mass_in_kg - stored_change_kg`, using compensated reduction [kg].
    pub balance_defect_kg: f64,
    /// Roundoff allowance applied to the balance [kg].
    pub tolerance_kg: f64,
}

/// Audit stream mass against independently measured endpoint inventories.
///
/// No allocation. `None` at both endpoints means unavailable, not a passing
/// mass balance. Even then, the step, vectors and individual transfers must
/// be valid. Available inventories use a fixed-order compensated reduction
/// scaled before summation, with tolerance `128 * EPSILON` times the largest
/// of the two inventories and the sum of absolute port transfers.
///
/// # Errors
/// Refuses invalid step/vector data, nonfinite transfers, negative or nonfinite
/// inventories, changing inventory availability, and a mass balance defect.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn audit_mass_step(
    ports: &[PortSpec],
    layout: &PortLayout,
    dt_s: f64,
    inputs: &[f64],
    outputs: &[f64],
    stored_old_kg: Option<f64>,
    stored_new_kg: Option<f64>,
) -> Result<Option<MassStepAudit>, ContractViolation> {
    if !(dt_s.is_finite() && dt_s > 0.0) {
        return Err(ContractViolation::Step { dt_s });
    }
    for (vector, expected, actual) in [
        ("ports", layout.ports(), ports.len()),
        ("inputs", layout.input_len(), inputs.len()),
        ("outputs", layout.output_len(), outputs.len()),
    ] {
        if expected != actual {
            return Err(ContractViolation::VectorLength {
                vector,
                expected,
                actual,
            });
        }
    }
    if !inputs.iter().chain(outputs).all(|value| value.is_finite()) {
        return Err(ContractViolation::NonFinite {
            quantity: "mass port values",
        });
    }
    let mut scale = 0.0_f64;
    for (index, port) in ports.iter().enumerate() {
        let transfer = port.mass_in_kg(
            dt_s,
            &inputs[layout.input_range(index)],
            &outputs[layout.output_range(index)],
        );
        if !transfer.is_finite() {
            return Err(ContractViolation::NonFinite {
                quantity: "port mass transfer",
            });
        }
        scale = scale.max(transfer.abs());
    }
    for (endpoint, inventory) in [("accepted", stored_old_kg), ("candidate", stored_new_kg)] {
        if let Some(value_kg) = inventory {
            if !(value_kg.is_finite() && value_kg >= 0.0) {
                return Err(ContractViolation::StoredMass { endpoint, value_kg });
            }
            scale = scale.max(value_kg);
        }
    }
    let (old, new) = match (stored_old_kg, stored_new_kg) {
        (Some(old), Some(new)) => (old, new),
        (None, None) => return Ok(None),
        _ => {
            return Err(ContractViolation::MassAvailability {
                old_available: stored_old_kg.is_some(),
                new_available: stored_new_kg.is_some(),
            });
        }
    };
    // All-zero accounts need no special arithmetic and have zero tolerance.
    let scale = if scale == 0.0 { 1.0 } else { scale };
    let transfers = ports.iter().enumerate().map(|(index, port)| {
        port.mass_in_kg(
            dt_s,
            &inputs[layout.input_range(index)],
            &outputs[layout.output_range(index)],
        ) / scale
    });
    let net = mass_sum(transfers.clone())?;
    let absolute = mass_sum(transfers.clone().map(f64::abs))?;
    let defect = mass_sum(transfers.chain([old / scale, -new / scale]))?;
    let tolerance = 128.0 * f64::EPSILON * absolute.max(old / scale).max(new / scale);
    let audit = MassStepAudit {
        port_mass_in_kg: net * scale,
        stored_change_kg: new - old,
        balance_defect_kg: defect * scale,
        tolerance_kg: tolerance * scale,
    };
    if ![
        audit.port_mass_in_kg,
        audit.balance_defect_kg,
        audit.tolerance_kg,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(ContractViolation::NonFinite {
            quantity: "mass account",
        });
    }
    if !(defect.abs() <= tolerance) {
        return Err(ContractViolation::MassBalance {
            port_mass_in_kg: audit.port_mass_in_kg,
            stored_change_kg: audit.stored_change_kg,
            tolerance_kg: audit.tolerance_kg,
        });
    }
    Ok(Some(audit))
}

fn mass_sum(values: impl IntoIterator<Item = f64>) -> Result<f64, ContractViolation> {
    crate::fixed_order_window_sum("mass account", values).map_err(|_| {
        ContractViolation::NonFinite {
            quantity: "mass account",
        }
    })
}

/// Measured entropy closure for an owner that exposes its stored entropy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EntropyStepAudit {
    /// Net entropy into the component through all its ports [J/K].
    pub port_entropy_in_j_per_k: f64,
    /// Entropy generated inside the component, from the receipt [J/K].
    pub entropy_generated_j_per_k: f64,
    /// Candidate inventory minus accepted inventory [J/K].
    pub stored_change_j_per_k: f64,
    /// Port input plus generation minus inventory change, using compensated
    /// reduction [J/K].
    pub balance_defect_j_per_k: f64,
    /// Roundoff allowance applied to the balance [J/K].
    pub tolerance_j_per_k: f64,
}

/// Audit port and generated entropy against independently measured endpoint
/// inventories.
///
/// The entropy account of an owner that declares
/// [`Component::stored_entropy_j_per_k`]: the entropy its ports carry in plus
/// `entropy_generated_j_per_k` must equal the measured change. No allocation.
/// `None` at both endpoints means unavailable, not a passing balance; even
/// then the step, vectors, generation and individual port transfers must be
/// valid. Available inventories may be negative, since entropy has a free
/// reference. The terms are reduced in a fixed, compensated order, scaled
/// before summation, with tolerance `128 * EPSILON` times the largest of the
/// two inventories' sizes and the sum of the absolute port transfers and the
/// generation. The tolerance is relative to the inventories the owner
/// reports, so a reference far from the states loosens it in proportion.
///
/// # Errors
/// Refuses invalid step/vector data, nonfinite port values or transfers,
/// negative or nonfinite generation, nonfinite inventories, changing
/// inventory availability, an unrepresentable account and an entropy balance
/// defect.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn audit_entropy_step(
    ports: &[PortSpec],
    layout: &PortLayout,
    dt_s: f64,
    inputs: &[f64],
    outputs: &[f64],
    entropy_generated_j_per_k: f64,
    stored_old_j_per_k: Option<f64>,
    stored_new_j_per_k: Option<f64>,
) -> Result<Option<EntropyStepAudit>, ContractViolation> {
    if !(dt_s.is_finite() && dt_s > 0.0) {
        return Err(ContractViolation::Step { dt_s });
    }
    for (vector, expected, actual) in [
        ("ports", layout.ports(), ports.len()),
        ("inputs", layout.input_len(), inputs.len()),
        ("outputs", layout.output_len(), outputs.len()),
    ] {
        if expected != actual {
            return Err(ContractViolation::VectorLength {
                vector,
                expected,
                actual,
            });
        }
    }
    if !inputs.iter().chain(outputs).all(|value| value.is_finite()) {
        return Err(ContractViolation::NonFinite {
            quantity: "entropy port values",
        });
    }
    if !entropy_generated_j_per_k.is_finite() {
        return Err(ContractViolation::NonFinite {
            quantity: "entropy_generated_j_per_k",
        });
    }
    if entropy_generated_j_per_k < 0.0 {
        return Err(ContractViolation::NegativeProduction {
            quantity: "entropy_generated_j_per_k",
            value: entropy_generated_j_per_k,
        });
    }
    let transfer = |(index, port): (usize, &PortSpec)| {
        port.entropy_in_j_per_k(
            dt_s,
            &inputs[layout.input_range(index)],
            &outputs[layout.output_range(index)],
        )
    };
    let mut scale = entropy_generated_j_per_k;
    for value in ports.iter().enumerate().map(transfer) {
        if !value.is_finite() {
            return Err(ContractViolation::NonFinite {
                quantity: "port entropy transfer",
            });
        }
        scale = scale.max(value.abs());
    }
    for (endpoint, inventory) in [
        ("accepted", stored_old_j_per_k),
        ("candidate", stored_new_j_per_k),
    ] {
        if let Some(value_j_per_k) = inventory {
            if !value_j_per_k.is_finite() {
                return Err(ContractViolation::StoredEntropy {
                    endpoint,
                    value_j_per_k,
                });
            }
            scale = scale.max(value_j_per_k.abs());
        }
    }
    let (old, new) = match (stored_old_j_per_k, stored_new_j_per_k) {
        (Some(old), Some(new)) => (old, new),
        (None, None) => return Ok(None),
        _ => {
            return Err(ContractViolation::EntropyAvailability {
                old_available: stored_old_j_per_k.is_some(),
                new_available: stored_new_j_per_k.is_some(),
            });
        }
    };
    // All-zero accounts need no special arithmetic and have zero tolerance.
    let scale = if scale == 0.0 { 1.0 } else { scale };
    let transfers = ports
        .iter()
        .enumerate()
        .map(transfer)
        .map(|value| value / scale);
    let generated = entropy_generated_j_per_k / scale;
    let net = entropy_sum(transfers.clone())?;
    let absolute = entropy_sum(transfers.clone().map(f64::abs).chain([generated]))?;
    let defect = entropy_sum(transfers.chain([generated, old / scale, -new / scale]))?;
    let tolerance = 128.0 * f64::EPSILON * absolute.max(old.abs() / scale).max(new.abs() / scale);
    let audit = EntropyStepAudit {
        port_entropy_in_j_per_k: net * scale,
        entropy_generated_j_per_k,
        stored_change_j_per_k: new - old,
        balance_defect_j_per_k: defect * scale,
        tolerance_j_per_k: tolerance * scale,
    };
    if ![
        audit.port_entropy_in_j_per_k,
        audit.stored_change_j_per_k,
        audit.balance_defect_j_per_k,
        audit.tolerance_j_per_k,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(ContractViolation::NonFinite {
            quantity: "entropy account",
        });
    }
    if !(defect.abs() <= tolerance) {
        return Err(ContractViolation::EntropyBalance {
            port_entropy_in_j_per_k: audit.port_entropy_in_j_per_k,
            entropy_generated_j_per_k,
            stored_change_j_per_k: audit.stored_change_j_per_k,
            tolerance_j_per_k: audit.tolerance_j_per_k,
        });
    }
    Ok(Some(audit))
}

fn entropy_sum(values: impl IntoIterator<Item = f64>) -> Result<f64, ContractViolation> {
    crate::fixed_order_window_sum("entropy account", values).map_err(|_| {
        ContractViolation::NonFinite {
            quantity: "entropy account",
        }
    })
}

/// Independent closure of one conserved carried stream coordinate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarriedStepAudit {
    /// Net transported amount entering the owner, in the coordinate's unit.
    pub port_in: f64,
    /// Net internal reactive production over the step (`dt_s * rate`), in the
    /// coordinate's unit. Zero for non-reacting coordinates.
    pub production: f64,
    /// Candidate inventory minus accepted inventory.
    pub stored_change: f64,
    /// Port input plus production minus inventory change, retaining
    /// compensated small terms.
    pub balance_defect: f64,
    /// Applied floating-point rounding allowance.
    pub tolerance: f64,
}

/// Audit one carried coordinate against independent endpoint measurements,
/// with zero internal reactive production.
///
/// Coordinates index the component's canonical carried layout
/// (`0..layout.carried_len()`). Transfers across multi-basis stream ports are
/// routed semantically through [`PortLayout::port_local_for_carried`]; ports
/// that do not carry `carried` contribute zero. Signed inventories are
/// allowed, and both `None` means unknown. No allocation; the scaled
/// compensated sum uses the same 128-epsilon rounding model as the mass audit,
/// independently for every coordinate.
///
/// # Errors
/// Refuses malformed/nonfinite wires, a missing endpoint, nonfinite inventory
/// or account, and a conservation defect beyond floating-point rounding.
#[allow(clippy::too_many_arguments)]
pub fn audit_carried_step(
    ports: &[PortSpec],
    layout: &PortLayout,
    dt_s: f64,
    inputs: &[f64],
    outputs: &[f64],
    carried: usize,
    stored_old: Option<f64>,
    stored_new: Option<f64>,
) -> Result<Option<CarriedStepAudit>, ContractViolation> {
    audit_carried_step_with_production(
        ports, layout, dt_s, inputs, outputs, carried, stored_old, stored_new, None,
    )
}

/// Audit one carried coordinate against independent endpoint measurements and
/// an optional step-averaged internal reactive production rate
/// (`production_rate` in inventory units per second).
///
/// Callers with nonzero reactive production must also invoke
/// [`audit_carried_reactions`] over the component's full production slice to
/// prove `A * (m_dot / M) == 0` and `sum(m_dot) == 0`.
///
/// No allocation.
///
/// # Errors
/// Refuses malformed/nonfinite wires, nonfinite production rate or amount, a
/// missing endpoint, nonfinite inventory or account, and a conservation defect
/// beyond floating-point rounding.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn audit_carried_step_with_production(
    ports: &[PortSpec],
    layout: &PortLayout,
    dt_s: f64,
    inputs: &[f64],
    outputs: &[f64],
    carried: usize,
    stored_old: Option<f64>,
    stored_new: Option<f64>,
    production_rate: Option<f64>,
) -> Result<Option<CarriedStepAudit>, ContractViolation> {
    if !(dt_s.is_finite() && dt_s > 0.0) {
        return Err(ContractViolation::Step { dt_s });
    }
    for (vector, expected, actual) in [
        ("ports", layout.ports(), ports.len()),
        ("inputs", layout.input_len(), inputs.len()),
        ("outputs", layout.output_len(), outputs.len()),
    ] {
        if expected != actual {
            return Err(ContractViolation::VectorLength {
                vector,
                expected,
                actual,
            });
        }
    }
    for (index, port) in ports.iter().enumerate() {
        let expected = layout.port_carried_slots(index).len();
        let actual = port.carried_quantities();
        if expected != actual {
            return Err(ContractViolation::VectorLength {
                vector: "port carried layout",
                expected,
                actual,
            });
        }
    }
    if !inputs.iter().chain(outputs).all(|value| value.is_finite()) {
        return Err(ContractViolation::NonFinite {
            quantity: "carried port values",
        });
    }
    let prod_amount = match production_rate {
        None => None,
        Some(rate) => {
            if !rate.is_finite() {
                return Err(ContractViolation::NonFinite {
                    quantity: "carried production rate",
                });
            }
            let amount = dt_s * rate;
            if !amount.is_finite() {
                return Err(ContractViolation::NonFinite {
                    quantity: "carried production amount",
                });
            }
            Some(amount)
        }
    };
    let transfers = ports.iter().enumerate().map(|(index, port)| {
        match layout.port_local_for_carried(index, carried) {
            Some(local) => port.carried_quantity_in(
                dt_s,
                &inputs[layout.input_range(index)],
                &outputs[layout.output_range(index)],
                local,
            ),
            None => 0.0,
        }
    });
    let mut scale = 0.0_f64;
    for transfer in transfers.clone() {
        if !transfer.is_finite() {
            return Err(ContractViolation::NonFinite {
                quantity: "carried port transfer",
            });
        }
        scale = scale.max(transfer.abs());
    }
    if let Some(amount) = prod_amount {
        scale = scale.max(amount.abs());
    }
    for (endpoint, inventory) in [("accepted", stored_old), ("candidate", stored_new)] {
        if let Some(value) = inventory {
            if !value.is_finite() {
                return Err(ContractViolation::StoredCarried {
                    carried,
                    endpoint,
                    value,
                });
            }
            scale = scale.max(value.abs());
        }
    }
    let (old, new) = match (stored_old, stored_new) {
        (Some(old), Some(new)) => (old, new),
        (None, None) => return Ok(None),
        _ => {
            return Err(ContractViolation::CarriedAvailability {
                carried,
                old_available: stored_old.is_some(),
                new_available: stored_new.is_some(),
            });
        }
    };
    let scale = if scale == 0.0 { 1.0 } else { scale };
    let transfers = transfers.map(|value| value / scale);
    let net = carried_sum(transfers.clone())?;
    let (absolute, defect, production_val) = match prod_amount {
        None => {
            let absolute = carried_sum(transfers.clone().map(f64::abs))?;
            let defect = carried_sum(transfers.chain([old / scale, -new / scale]))?;
            (absolute, defect, 0.0)
        }
        Some(amount) => {
            let scaled_prod = amount / scale;
            let absolute = carried_sum(transfers.clone().map(f64::abs).chain([scaled_prod.abs()]))?;
            let defect = carried_sum(transfers.chain([scaled_prod, old / scale, -new / scale]))?;
            (absolute, defect, amount)
        }
    };
    let tolerance = 128.0 * f64::EPSILON * absolute.max(old.abs() / scale).max(new.abs() / scale);
    let audit = CarriedStepAudit {
        port_in: net * scale,
        production: production_val,
        stored_change: carried_sum([new / scale, -old / scale])? * scale,
        balance_defect: defect * scale,
        tolerance: tolerance * scale,
    };
    if ![
        audit.port_in,
        audit.production,
        audit.stored_change,
        audit.balance_defect,
        audit.tolerance,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(ContractViolation::NonFinite {
            quantity: "carried inventory account",
        });
    }
    if !(defect.abs() <= tolerance) {
        return Err(ContractViolation::CarriedBalance {
            carried,
            port_in: audit.port_in + audit.production,
            stored_change: audit.stored_change,
            tolerance: audit.tolerance,
        });
    }
    Ok(Some(audit))
}

/// Audit elemental stoichiometry (`A * (m_dot / M) == 0`) and total mass rate
/// closure (`sum(m_dot) == 0`) across a component's carried production rates.
///
/// `productions` must have length `layout.carried_len()`, indexed by canonical
/// component carried slot (`0..layout.carried_len()`). `None` and `Some(0.0)`
/// both denote zero production. No allocation on passing calls.
///
/// # Errors
/// - [`ContractViolation::VectorLength`] if `productions.len() != layout.carried_len()`.
/// - [`ContractViolation::NonFinite`] if any rate or converted molar rate is nonfinite.
/// - [`ContractViolation::ReactionBasis`] if nonzero production lacks a valid
///   `reaction_basis`, if `molar_masses` contains non-positive or duplicate
///   entries, if an elemental-matrix species lacks a molar mass, or if a
///   reacting coordinate is not a species present in `ElementalMatrix`.
/// - [`ContractViolation::ElementalImbalance`] if `|A_e * n_dot| > 1e-12 * sum_s |A_{e,s} * n_dot_s|`
///   for any element `e` (checked in canonical element order).
/// - [`ContractViolation::ReactionMassImbalance`] if `|sum(m_dot)| > 1e-12 * sum(|m_dot|)`.
#[allow(clippy::too_many_lines)]
pub fn audit_carried_reactions(
    layout: &PortLayout,
    productions: &[Option<f64>],
    reaction_basis: Option<(&ElementalMatrix, &[(SpeciesId, MolarMass)])>,
) -> Result<(), ContractViolation> {
    const STOICH_REL_TOL: f64 = 1.0e-12;

    if productions.len() != layout.carried_len() {
        return Err(ContractViolation::VectorLength {
            vector: "carried_productions",
            expected: layout.carried_len(),
            actual: productions.len(),
        });
    }
    let mut any_nonzero = false;
    let mut max_abs_mass_rate = 0.0_f64;
    for prod in productions {
        if let Some(rate) = *prod {
            if !rate.is_finite() {
                return Err(ContractViolation::NonFinite {
                    quantity: "carried production rate",
                });
            }
            if rate != 0.0 {
                any_nonzero = true;
                max_abs_mass_rate = max_abs_mass_rate.max(rate.abs());
            }
        }
    }
    let Some((elemental, molar_masses)) = reaction_basis else {
        if any_nonzero {
            return Err(ContractViolation::ReactionBasis {
                reason: "nonzero carried_production requires Component::reaction_basis",
            });
        }
        return Ok(());
    };
    if molar_masses.is_empty() {
        return Err(ContractViolation::ReactionBasis {
            reason: "reaction_basis molar-mass table must not be empty",
        });
    }
    for (index, (species, molar_mass)) in molar_masses.iter().enumerate() {
        let value = molar_mass.value();
        if !(value.is_finite() && value > 0.0) {
            return Err(ContractViolation::ReactionBasis {
                reason: "species molar mass must be finite and strictly positive",
            });
        }
        if molar_masses[..index]
            .iter()
            .any(|(earlier, _)| earlier == species)
        {
            return Err(ContractViolation::ReactionBasis {
                reason: "duplicate species in reaction_basis molar-mass table",
            });
        }
    }
    for species in elemental.species() {
        if !molar_masses.iter().any(|(known, _)| known == species) {
            return Err(ContractViolation::ReactionBasis {
                reason: "elemental matrix species missing from molar-mass table",
            });
        }
    }
    if !any_nonzero {
        return Ok(());
    }
    if !layout.has_identified_streams() {
        return Err(ContractViolation::ReactionBasis {
            reason: "reactive carried_production requires identified stream ports",
        });
    }
    let quantities = layout.carried_quantities();
    // Validate every reacting slot maps to a species in the elemental matrix
    // with a representable molar rate `m_dot / M`.
    for (slot, prod) in productions.iter().enumerate() {
        let Some(rate) = *prod else {
            continue;
        };
        if rate == 0.0 {
            continue;
        }
        let Some(StreamQuantity::SpeciesMass(species)) = quantities.get(slot) else {
            return Err(ContractViolation::ReactionBasis {
                reason: "reactive carried_production slot must be a SpeciesMass coordinate",
            });
        };
        if elemental.species().binary_search(species).is_err() {
            return Err(ContractViolation::ReactionBasis {
                reason: "reacting species is absent from ElementalMatrix",
            });
        }
        let Some((_, molar_mass)) = molar_masses.iter().find(|(known, _)| known == species) else {
            return Err(ContractViolation::ReactionBasis {
                reason: "reacting species is absent from molar-mass table",
            });
        };
        let molar_rate = rate / molar_mass.value();
        if !molar_rate.is_finite() {
            return Err(ContractViolation::NonFinite {
                quantity: "carried molar production rate",
            });
        }
    }

    // 1. Check elemental balance A * n_dot == 0 in canonical element order.
    for (elem_row, element) in elemental.elements().iter().enumerate() {
        let mut elem_scale = 0.0_f64;
        for (slot, prod) in productions.iter().enumerate() {
            let Some(rate) = *prod else {
                continue;
            };
            if rate == 0.0 {
                continue;
            }
            let Some(StreamQuantity::SpeciesMass(species)) = quantities.get(slot) else {
                continue;
            };
            let Ok(sp_col) = elemental.species().binary_search(species) else {
                continue;
            };
            let Some(count) = elemental.get(elem_row, sp_col) else {
                continue;
            };
            if count == 0 {
                continue;
            }
            let Some((_, molar_mass)) = molar_masses.iter().find(|(known, _)| known == species)
            else {
                continue;
            };
            let term = (count as f64) * (rate / molar_mass.value());
            if !term.is_finite() {
                return Err(ContractViolation::NonFinite {
                    quantity: "elemental production term",
                });
            }
            elem_scale = elem_scale.max(term.abs());
        }
        if elem_scale == 0.0 {
            continue;
        }
        let terms = productions.iter().enumerate().filter_map(|(slot, prod)| {
            let rate = (*prod)?;
            if rate == 0.0 {
                return None;
            }
            let StreamQuantity::SpeciesMass(species) = quantities.get(slot)? else {
                return None;
            };
            let sp_col = elemental.species().binary_search(species).ok()?;
            let count = elemental.get(elem_row, sp_col)?;
            if count == 0 {
                return None;
            }
            let (_, molar_mass) = molar_masses.iter().find(|(known, _)| known == species)?;
            Some(((count as f64) * (rate / molar_mass.value())) / elem_scale)
        });
        let net = carried_sum(terms.clone())?;
        let abs_sum = carried_sum(terms.map(f64::abs))?;
        let residual_mol_s = net * elem_scale;
        let tolerance_mol_s = STOICH_REL_TOL * abs_sum * elem_scale;
        if !(residual_mol_s.is_finite() && tolerance_mol_s.is_finite()) {
            return Err(ContractViolation::NonFinite {
                quantity: "elemental production balance",
            });
        }
        if !(net.abs() <= STOICH_REL_TOL * abs_sum) {
            return Err(ContractViolation::ElementalImbalance {
                element: element.as_str().to_owned(),
                residual_mol_s,
                tolerance_mol_s,
            });
        }
    }

    // 2. Check strict total mass rate closure sum(m_dot) == 0.
    let mass_terms = productions
        .iter()
        .flatten()
        .filter(|&&rate| rate != 0.0)
        .map(|&rate| rate / max_abs_mass_rate);
    let mass_net = carried_sum(mass_terms.clone())?;
    let mass_abs = carried_sum(mass_terms.map(f64::abs))?;
    let mass_rate_sum_kg_s = mass_net * max_abs_mass_rate;
    let tolerance_kg_s = STOICH_REL_TOL * mass_abs * max_abs_mass_rate;
    if !(mass_rate_sum_kg_s.is_finite() && tolerance_kg_s.is_finite()) {
        return Err(ContractViolation::NonFinite {
            quantity: "reactive mass production balance",
        });
    }
    if !(mass_net.abs() <= STOICH_REL_TOL * mass_abs) {
        return Err(ContractViolation::ReactionMassImbalance {
            mass_rate_sum_kg_s,
            tolerance_kg_s,
        });
    }
    Ok(())
}

fn carried_sum(values: impl IntoIterator<Item = f64>) -> Result<f64, ContractViolation> {
    crate::fixed_order_window_sum("carried inventory account", values).map_err(|_| {
        ContractViolation::NonFinite {
            quantity: "carried inventory account",
        }
    })
}

/// Energy and entropy that crossed a component's ports in one step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepAudit {
    /// Net energy into the component through all ports [J].
    pub port_energy_in_j: f64,
    /// Net entropy into the component through its heat ports [J/K].
    pub port_entropy_in_j_per_k: f64,
    /// `port_energy_in_j - stored_change_j - numerical_loss_j` [J].
    pub balance_defect_j: f64,
    /// Measured endpoint change minus the receipt's stored change [J].
    pub endpoint_defect_j: f64,
}

/// Check one proposed step against the contract.
///
/// This is the single place where the first law of a step is tested: the
/// kernel calls it for every component, and so does the conformance kit, so
/// components carry no audit code of their own. `stored_old_j` and
/// `stored_new_j` are [`Component::stored_energy_j`] of the accepted and the
/// candidate state. Both energy checks allow `f64::MIN_POSITIVE` on top of
/// the receipt's `energy_tolerance_j`, the f64 underflow allowance, so a
/// receipt claims only the roundoff relative to its own energies.
///
/// # Errors
/// The first [`ContractViolation`] found, in this order: step, vector
/// lengths, non-finite values, residual, negative production, energy balance,
/// endpoint energy.
#[inline]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn audit_step(
    ports: &[PortSpec],
    layout: &PortLayout,
    dt_s: f64,
    inputs: &[f64],
    outputs: &[f64],
    receipt: &Receipt,
    stored_old_j: f64,
    stored_new_j: f64,
) -> Result<StepAudit, ContractViolation> {
    if !(dt_s.is_finite() && dt_s > 0.0) {
        return Err(ContractViolation::Step { dt_s });
    }
    if ports.len() != layout.ports() {
        return Err(ContractViolation::VectorLength {
            vector: "ports",
            expected: layout.ports(),
            actual: ports.len(),
        });
    }
    if inputs.len() != layout.input_len() {
        return Err(ContractViolation::VectorLength {
            vector: "inputs",
            expected: layout.input_len(),
            actual: inputs.len(),
        });
    }
    if outputs.len() != layout.output_len() {
        return Err(ContractViolation::VectorLength {
            vector: "outputs",
            expected: layout.output_len(),
            actual: outputs.len(),
        });
    }
    let finite = [
        ("inputs", inputs.iter().all(|v| v.is_finite())),
        ("outputs", outputs.iter().all(|v| v.is_finite())),
        ("stored_change_j", receipt.stored_change_j.is_finite()),
        ("dissipated_j", receipt.dissipated_j.is_finite()),
        ("numerical_loss_j", receipt.numerical_loss_j.is_finite()),
        (
            "entropy_generated_j_per_k",
            receipt.entropy_generated_j_per_k.is_finite(),
        ),
        (
            "energy_tolerance_j",
            receipt.energy_tolerance_j.is_finite() && receipt.energy_tolerance_j >= 0.0,
        ),
        ("residual", receipt.residual.is_finite()),
        ("tolerance", receipt.tolerance.is_finite()),
        (
            "stored energy",
            stored_old_j.is_finite() && stored_new_j.is_finite(),
        ),
    ];
    for (quantity, ok) in finite {
        if !ok {
            return Err(ContractViolation::NonFinite { quantity });
        }
    }
    if receipt.residual > receipt.tolerance {
        return Err(ContractViolation::Residual {
            residual: receipt.residual,
            tolerance: receipt.tolerance,
        });
    }
    if receipt.dissipated_j < 0.0 {
        return Err(ContractViolation::NegativeProduction {
            quantity: "dissipated_j",
            value: receipt.dissipated_j,
        });
    }
    if receipt.entropy_generated_j_per_k < 0.0 {
        return Err(ContractViolation::NegativeProduction {
            quantity: "entropy_generated_j_per_k",
            value: receipt.entropy_generated_j_per_k,
        });
    }
    let (mut energy, mut entropy) = (0.0_f64, 0.0_f64);
    for (index, port) in ports.iter().enumerate() {
        let input = &inputs[layout.input_range(index)];
        let output = &outputs[layout.output_range(index)];
        energy += port.energy_in_j(dt_s, input, output);
        entropy += port.entropy_in_j_per_k(dt_s, input, output);
    }
    if !energy.is_finite() {
        return Err(ContractViolation::NonFinite {
            quantity: "port energy",
        });
    }
    if !entropy.is_finite() {
        return Err(ContractViolation::NonFinite {
            quantity: "port entropy",
        });
    }
    // The f64 underflow allowance. Below the normal range an f64 rounds by an
    // absolute step, one subnormal (5e-324 J), which no tolerance relative
    // to the step's energies covers, so both checks allow `MIN_POSITIVE` on
    // top of the owner's tolerance. A sum at or above 2^-968 J (about
    // 4.0e-292 J) absorbs it, and no decision there changes.
    let balance_defect_j = energy - receipt.stored_change_j - receipt.numerical_loss_j;
    if !(balance_defect_j.abs() <= receipt.energy_tolerance_j + f64::MIN_POSITIVE) {
        return Err(ContractViolation::EnergyBalance {
            port_energy_in_j: energy,
            stored_change_j: receipt.stored_change_j,
            numerical_loss_j: receipt.numerical_loss_j,
            tolerance_j: receipt.energy_tolerance_j,
        });
    }
    // The endpoint difference cancels, so it is allowed the roundoff of the
    // two stored energies on top of the owner's tolerance.
    let measured_change_j = stored_new_j - stored_old_j;
    let endpoint_tolerance_j = receipt.energy_tolerance_j
        + 4.0 * f64::EPSILON * (stored_old_j.abs() + stored_new_j.abs())
        + f64::MIN_POSITIVE;
    let endpoint_defect_j = measured_change_j - receipt.stored_change_j;
    if !(endpoint_defect_j.abs() <= endpoint_tolerance_j) {
        return Err(ContractViolation::EndpointEnergy {
            measured_change_j,
            stored_change_j: receipt.stored_change_j,
            tolerance_j: endpoint_tolerance_j,
        });
    }
    Ok(StepAudit {
        port_energy_in_j: energy,
        port_entropy_in_j_per_k: entropy,
        balance_defect_j,
        endpoint_defect_j,
    })
}

/// First-law and passivity summary of one instantaneous (`dt = 0`) reset.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResetAudit {
    /// Stored energy change reported by the reset receipt [J].
    pub stored_change_j: f64,
    /// Heat emitted through the reset's declared heat port [J] (`0.0` if none).
    pub emitted_heat_j: f64,
    /// `(-emitted_heat_j) - stored_change_j` [J].
    pub balance_defect_j: f64,
    /// Measured endpoint change minus the receipt's stored change [J].
    pub endpoint_defect_j: f64,
}

/// Check one instantaneous mode-change or impact reset against the contract.
///
/// Enforces finiteness, non-negative dissipation and entropy production,
/// scalar `Carrier::Heat` (`PortRole::EffortIn`) validity when `heat_port` is
/// declared, passivity (stored energy never increases beyond roundoff),
/// first-law closure (`stored_change_j + emitted_heat_j == 0`), and agreement
/// with independently measured endpoint energies. Allocates nothing.
///
/// # Errors
/// Returns the first [`ContractViolation`] found.
pub fn audit_reset(
    ports: &[PortSpec],
    receipt: &ResetReceipt,
    stored_old_j: f64,
    stored_new_j: f64,
) -> Result<ResetAudit, ContractViolation> {
    let finite = [
        ("stored_change_j", receipt.stored_change_j.is_finite()),
        ("dissipated_j", receipt.dissipated_j.is_finite()),
        (
            "entropy_generated_j_per_k",
            receipt.entropy_generated_j_per_k.is_finite(),
        ),
        (
            "energy_tolerance_j",
            receipt.energy_tolerance_j.is_finite() && receipt.energy_tolerance_j >= 0.0,
        ),
        (
            "stored energy",
            stored_old_j.is_finite() && stored_new_j.is_finite(),
        ),
    ];
    for (quantity, ok) in finite {
        if !ok {
            return Err(ContractViolation::NonFinite { quantity });
        }
    }
    if receipt.dissipated_j < 0.0 {
        return Err(ContractViolation::NegativeProduction {
            quantity: "dissipated_j",
            value: receipt.dissipated_j,
        });
    }
    if receipt.entropy_generated_j_per_k < 0.0 {
        return Err(ContractViolation::NegativeProduction {
            quantity: "entropy_generated_j_per_k",
            value: receipt.entropy_generated_j_per_k,
        });
    }
    let emitted_heat_j = match receipt.heat_port {
        Some(port) => {
            let valid = ports.get(port).is_some_and(|spec| {
                spec.carrier() == Carrier::Heat
                    && spec.role() == PortRole::EffortIn
                    && spec.width() == 1
            });
            if !valid {
                return Err(ContractViolation::ResetHeatPort { port });
            }
            receipt.dissipated_j
        }
        None => 0.0,
    };
    let measured_change_j = stored_new_j - stored_old_j;
    let endpoint_tolerance_j = receipt.energy_tolerance_j
        + 4.0 * f64::EPSILON * (stored_old_j.abs() + stored_new_j.abs())
        + f64::MIN_POSITIVE;
    // Passivity: stored energy must never increase across an impact or mode reset.
    if !(measured_change_j <= endpoint_tolerance_j)
        || !(receipt.stored_change_j <= receipt.energy_tolerance_j + f64::MIN_POSITIVE)
    {
        return Err(ContractViolation::ResetEnergyIncrease {
            before_j: stored_old_j,
            after_j: stored_new_j,
            tolerance_j: endpoint_tolerance_j,
        });
    }
    let endpoint_defect_j = measured_change_j - receipt.stored_change_j;
    if !(endpoint_defect_j.abs() <= endpoint_tolerance_j) {
        return Err(ContractViolation::EndpointEnergy {
            measured_change_j,
            stored_change_j: receipt.stored_change_j,
            tolerance_j: endpoint_tolerance_j,
        });
    }
    let balance_defect_j = -emitted_heat_j - receipt.stored_change_j;
    if !(balance_defect_j.abs() <= receipt.energy_tolerance_j + f64::MIN_POSITIVE) {
        return Err(ContractViolation::EnergyBalance {
            port_energy_in_j: -emitted_heat_j,
            stored_change_j: receipt.stored_change_j,
            numerical_loss_j: 0.0,
            tolerance_j: receipt.energy_tolerance_j,
        });
    }
    Ok(ResetAudit {
        stored_change_j: receipt.stored_change_j,
        emitted_heat_j,
        balance_defect_j,
        endpoint_defect_j,
    })
}

/// Check a thermal receiver's absorption of an instantaneous heat impulse
/// `heat_j >= 0` [J] on scalar heat port `port`.
///
/// Returns the accepted first-law balance defect [J]. Allocates nothing.
///
/// # Errors
/// Returns the first [`ContractViolation`] found.
pub fn audit_heat_impulse(
    ports: &[PortSpec],
    port: usize,
    heat_j: f64,
    impulse: &HeatImpulseReceipt,
    stored_old_j: f64,
    stored_new_j: f64,
) -> Result<f64, ContractViolation> {
    let valid_port = ports.get(port).is_some_and(|spec| {
        spec.carrier() == Carrier::Heat && spec.role() == PortRole::FlowIn && spec.width() == 1
    });
    if !valid_port {
        return Err(ContractViolation::ResetHeatPort { port });
    }
    if !heat_j.is_finite() {
        return Err(ContractViolation::NonFinite { quantity: "heat_j" });
    }
    if heat_j < 0.0 {
        return Err(ContractViolation::NegativeProduction {
            quantity: "heat_j",
            value: heat_j,
        });
    }
    if !(impulse.temperature_k.is_finite() && impulse.temperature_k > 0.0) {
        return Err(ContractViolation::HeatImpulseTemperature {
            temperature_k: impulse.temperature_k,
        });
    }
    let receipt = &impulse.receipt;
    let finite = [
        ("stored_change_j", receipt.stored_change_j.is_finite()),
        ("dissipated_j", receipt.dissipated_j.is_finite()),
        ("numerical_loss_j", receipt.numerical_loss_j.is_finite()),
        (
            "entropy_generated_j_per_k",
            receipt.entropy_generated_j_per_k.is_finite(),
        ),
        (
            "energy_tolerance_j",
            receipt.energy_tolerance_j.is_finite() && receipt.energy_tolerance_j >= 0.0,
        ),
        ("residual", receipt.residual.is_finite()),
        ("tolerance", receipt.tolerance.is_finite()),
        (
            "stored energy",
            stored_old_j.is_finite() && stored_new_j.is_finite(),
        ),
    ];
    for (quantity, ok) in finite {
        if !ok {
            return Err(ContractViolation::NonFinite { quantity });
        }
    }
    if receipt.residual > receipt.tolerance {
        return Err(ContractViolation::Residual {
            residual: receipt.residual,
            tolerance: receipt.tolerance,
        });
    }
    if receipt.dissipated_j < 0.0 {
        return Err(ContractViolation::NegativeProduction {
            quantity: "dissipated_j",
            value: receipt.dissipated_j,
        });
    }
    if receipt.entropy_generated_j_per_k < 0.0 {
        return Err(ContractViolation::NegativeProduction {
            quantity: "entropy_generated_j_per_k",
            value: receipt.entropy_generated_j_per_k,
        });
    }
    let balance_defect_j = heat_j - receipt.stored_change_j - receipt.numerical_loss_j;
    if !(balance_defect_j.abs() <= receipt.energy_tolerance_j + f64::MIN_POSITIVE) {
        return Err(ContractViolation::EnergyBalance {
            port_energy_in_j: heat_j,
            stored_change_j: receipt.stored_change_j,
            numerical_loss_j: receipt.numerical_loss_j,
            tolerance_j: receipt.energy_tolerance_j,
        });
    }
    let measured_change_j = stored_new_j - stored_old_j;
    let endpoint_tolerance_j = receipt.energy_tolerance_j
        + 4.0 * f64::EPSILON * (stored_old_j.abs() + stored_new_j.abs())
        + f64::MIN_POSITIVE;
    let endpoint_defect_j = measured_change_j - receipt.stored_change_j;
    if !(endpoint_defect_j.abs() <= endpoint_tolerance_j) {
        return Err(ContractViolation::EndpointEnergy {
            measured_change_j,
            stored_change_j: receipt.stored_change_j,
            tolerance_j: endpoint_tolerance_j,
        });
    }
    Ok(balance_defect_j)
}
