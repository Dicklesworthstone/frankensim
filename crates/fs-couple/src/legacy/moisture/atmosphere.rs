//! Isothermal moisture exchange with a finite, well-mixed atmosphere.
//!
//! One scalar implicit balance couples the ORIGINAL slab, Cartesian or layered
//! solves to one atmosphere's actual water inventory. Sorption is a pinned material
//! property in kg water/kg dry solid as a function of relative humidity; RH,
//! dry-basis moisture and gas composition are never interchangeable inputs.
//! The existing gas owner resolves the accepted composition, pressure,
//! transport and acoustic medium. Carrier species and dry skeleton are fixed.
//!
//! Arbitrarily many admitted specimens may share this same inventory; every
//! trial starts from all their accepted fields and uses one common endpoint RH.
//! Each face may contact this atmosphere or be sealed. Temperature and volume
//! are prescribed; a thermostat maintains the isothermal condition. As in the
//! original moisture owner, bound-water caloric storage/sorption heat are NOT
//! represented, so the gas energy change below is not a total heat balance.
//! There is no condensation, hysteresis, gas momentum or moving interface.

pub mod pair;
mod sdirk;
pub use sdirk::{
    CartesianAtmosphereSdirk2Candidate, CartesianAtmosphereSdirk2Step,
    SharedCartesianAtmosphereSdirk2Candidate, SharedSlabAtmosphereSdirk2Candidate,
    SlabAtmosphereSdirk2Candidate, SlabAtmosphereSdirk2Step,
};

use super::cartesian::{MoistureCartesian, MoistureCartesianReport};
use super::reservoir::{ReservoirField, ReservoirParticipant, water_sum};
use super::surface::{DryBasisSurfaceTransfer, ResolvedMoistureFace, admit_environment};
use super::{
    MaterialCard, MaterialPropertySelection, MoistureError, MoistureNonlinearConfig, MoistureSlab,
    MoistureStepConfig, MoistureStepReport, QueryPoint, ResolvedMaterialStatePoint,
    ScalarAdmissibility, ScalarPropertyRequirement, poll, positive, quantity,
    resolve_material_state_point,
};
use fs_exec::Cx;
use fs_material::thermochemical_gas::{
    ThermochemicalGasModel,
    energy::{GasEnergyError, parcel::ClosedGasParcel},
};
use fs_qty::semantic::{MoistureBasis, QuantityKind};
use fs_thermochem::{Composition, CompositionBasis, UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K as R};

/// Source-backed equilibrium surface content on an explicit dry-mass basis.
/// This is an isotherm, not instantaneous equilibration of the slab interior.
#[derive(Clone, Debug, PartialEq)]
pub struct DryBasisSorption {
    card: MaterialCard,
    source: ResolvedMaterialStatePoint,
    property: String,
    surface_transfer: Option<DryBasisSurfaceTransfer>,
}
impl DryBasisSorption {
    /// Pin one property with semantic kg-water/kg-dry-solid output. The query
    /// must carry typed absolute temperature and relative humidity. Total gas
    /// pressure dependence and additional condition coordinates are excluded
    /// from this two-coordinate dilute-vapor activity model.
    pub fn new(
        card: MaterialCard,
        point: QueryPoint,
        property: &str,
        selection: MaterialPropertySelection,
    ) -> Result<Self, MoistureError> {
        let rh = quantity(QuantityKind::Moisture(MoistureBasis::RelativeHumidity));
        admit_environment(&point)?;
        let requirement = ScalarPropertyRequirement::try_with_quantity(
            property,
            quantity(QuantityKind::Moisture(MoistureBasis::DryMass)),
            ScalarAdmissibility::NonNegative,
        )?;
        let source = resolve_material_state_point(&card, &point, &[requirement], selection)?;
        if !source
            .property(property)
            .expect("required sorption property")
            .has_only_owned_and_fixed_external_conditions("relative_humidity", rh)
        {
            return Err(MoistureError::Invalid(
                "sorption needs static source support for the owned RH coordinate",
            ));
        }
        Ok(Self {
            card,
            source,
            property: property.into(),
            surface_transfer: None,
        })
    }

    /// Limit exchange by the original source-backed surface emission law.
    /// Both laws are re-evaluated at the actual environment RH on each trial.
    /// This does not change the equilibrium isotherm or create a surface store.
    pub fn with_surface_transfer(
        mut self,
        transfer: DryBasisSurfaceTransfer,
    ) -> Result<Self, MoistureError> {
        let point = self.source.query();
        transfer.at(
            point.axes()["temperature"],
            point.axes()["relative_humidity"],
        )?;
        self.surface_transfer = Some(transfer);
        Ok(self)
    }

    pub(super) fn resolve(
        &self,
        temperature: f64,
        rh: f64,
    ) -> Result<ResolvedMoistureFace, MoistureError> {
        let (equilibrium, sorption) = self.at(temperature, rh)?;
        let (coefficient_m_s, transfer) = self
            .surface_transfer
            .as_ref()
            .map(|law| law.at(temperature, rh))
            .transpose()?
            .unzip();
        Ok(ResolvedMoistureFace {
            equilibrium: Some(equilibrium),
            coefficient_m_s,
            sorption: Some(sorption),
            transfer,
        })
    }

    fn at(
        &self,
        temperature: f64,
        rh: f64,
    ) -> Result<(f64, ResolvedMaterialStatePoint), MoistureError> {
        if self.source.query().axes()["temperature"].to_bits() != temperature.to_bits()
            || !rh.is_finite()
            || !(0.0..=1.0).contains(&rh)
        {
            return Err(MoistureError::Invalid(
                "gas, sorption and slab need the same fixed temperature and RH in [0,1]",
            ));
        }
        let point = self
            .source
            .query()
            .with("relative_humidity", rh)
            .map_err(|_| MoistureError::Invalid("invalid relative humidity"))?;
        let resolved = self.source.at_query_point(&self.card, &point)?;
        let value = resolved
            .property(&self.property)
            .expect("pinned sorption property")
            .value_si();
        Ok((value, resolved))
    }
}

/// Original material, gas or diffusion refusal; no partial endpoint is published.
#[derive(Debug)]
pub enum AtmosphereMoistureError {
    Moisture(MoistureError),
    Gas(GasEnergyError),
    Invalid(&'static str),
    Unbracketed { residual_kg: [f64; 2] },
    NotConverged { residual_kg: f64, iterations: usize },
    MassBalance { residual_kg: f64, tolerance_kg: f64 },
    EvaluationBudget { evaluations: usize, maximum: usize },
}
impl core::fmt::Display for AtmosphereMoistureError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "finite moisture atmosphere: {self:?}")
    }
}
impl std::error::Error for AtmosphereMoistureError {}
impl From<MoistureError> for AtmosphereMoistureError {
    fn from(value: MoistureError) -> Self {
        Self::Moisture(value)
    }
}
impl From<GasEnergyError> for AtmosphereMoistureError {
    fn from(value: GasEnergyError) -> Self {
        Self::Gas(value)
    }
}
impl From<fs_material::MaterialError> for AtmosphereMoistureError {
    fn from(value: fs_material::MaterialError) -> Self {
        Self::Moisture(MoistureError::Constitutive(value))
    }
}
fn invalid(what: &'static str) -> AtmosphereMoistureError {
    AtmosphereMoistureError::Invalid(what)
}
pub(super) fn admit_participants(
    count: usize,
    maximum_total_cells: usize,
) -> Result<(), AtmosphereMoistureError> {
    if count == 0
        || maximum_total_cells == 0
        || maximum_total_cells > super::MAX_MOISTURE_CELLS
        || count > maximum_total_cells
    {
        return Err(invalid(
            "a nonempty bounded collection of moisture specimens is required",
        ));
    }
    Ok(())
}

/// Bounded scalar solve of endpoint vapor + endpoint bound water = initial water.
#[derive(Clone, Copy, Debug)]
pub struct AtmosphereMoistureSolve {
    /// Source-supported closed RH interval in [0,1], containing the initial RH.
    /// All proposed diffusion/source states in this bracket must be admissible.
    pub relative_humidity_bracket: [f64; 2],
    /// Maximum bracket iterations, in 1..=256; initial and two endpoint trials
    /// are extra. An already balanced initial RH needs only one native solve.
    pub maximum_iterations: usize,
    /// Absolute total-water, total-mass AND per-carrier mass tolerance [kg].
    pub mass_tolerance_kg: f64,
}

/// One native gas inventory and its retained complete source catalog. The catalog
/// retains vapor data even after exact depletion; it is not another species store.
#[derive(Clone, Debug, PartialEq)]
pub struct FiniteMoistureAtmosphere {
    gas: ClosedGasParcel,
    catalog: ThermochemicalGasModel,
    water: usize,
    saturation_mass_kg: f64,
}

/// Accepted finite-reservoir exchange; positive transfer enters the solid.
#[derive(Clone, Debug)]
pub struct AtmosphereMoistureStep<Report = MoistureStepReport, const FACES: usize = 2> {
    pub transport: Report,
    pub sorption: [Option<ResolvedMaterialStatePoint>; FACES],
    pub relative_humidity: [f64; 2],
    pub vapor_mass_kg: [f64; 2],
    pub water_to_solid_kg: f64,
    pub water_balance_residual_kg: f64,
    pub maximum_carrier_mass_residual_kg: f64,
    /// Actual change of gas m*u at prescribed T. This excludes bound-water
    /// storage and sorption heat, and is NOT the thermostat's total heat duty.
    pub gas_internal_energy_change_j: f64,
    pub iterations: usize,
}

/// Gas and solid endpoints accepted together after source and mass checks.
#[derive(Clone, Debug)]
pub struct AtmosphereMoistureCandidate<
    Field = MoistureSlab,
    Report = MoistureStepReport,
    const FACES: usize = 2,
> {
    atmosphere: FiniteMoistureAtmosphere,
    moisture: Field,
    step: AtmosphereMoistureStep<Report, FACES>,
}
impl<Field, Report, const FACES: usize> AtmosphereMoistureCandidate<Field, Report, FACES> {
    pub(super) fn from_accepted(
        atmosphere: FiniteMoistureAtmosphere,
        moisture: Field,
        step: AtmosphereMoistureStep<Report, FACES>,
    ) -> Self {
        Self {
            atmosphere,
            moisture,
            step,
        }
    }
    pub const fn atmosphere(&self) -> &FiniteMoistureAtmosphere {
        &self.atmosphere
    }
    pub const fn moisture(&self) -> &Field {
        &self.moisture
    }
    pub const fn step(&self) -> &AtmosphereMoistureStep<Report, FACES> {
        &self.step
    }
    pub fn into_parts(
        self,
    ) -> (
        FiniteMoistureAtmosphere,
        Field,
        AtmosphereMoistureStep<Report, FACES>,
    ) {
        (self.atmosphere, self.moisture, self.step)
    }
}

/// One physical specimen exposed to a shared atmosphere. Stable, distinct IDs
/// name separate physical inventories, including geometrically identical ones.
/// Each specimen retains its own original material, diffusion and surface laws.
pub struct MoistureParticipant<'a> {
    pub id: u64,
    pub slab: &'a MoistureSlab,
    pub faces: &'a [Option<DryBasisSorption>; 2],
    pub transport: MoistureStepConfig,
}

/// One actual 3D specimen sharing a finite vapor inventory through any of its
/// six original faces. Every trial retains its complete endpoint diffusion solve.
pub struct CartesianMoistureParticipant<'a> {
    pub id: u64,
    pub moisture: &'a MoistureCartesian,
    /// -x,+x,-y,+y,-z,+z; None is sealed.
    pub faces: &'a [Option<DryBasisSorption>; 6],
    pub transport: MoistureStepConfig,
    pub nonlinear: MoistureNonlinearConfig,
}

/// Six-face transport and the original finite-gas water/carrier/energy account.
pub type CartesianAtmosphereMoistureStep = AtmosphereMoistureStep<MoistureCartesianReport, 6>;
/// One native gas inventory and one real 3D moisture field accepted together.
pub type CartesianAtmosphereMoistureCandidate =
    AtmosphereMoistureCandidate<MoistureCartesian, MoistureCartesianReport, 6>;

/// One accepted specimen and its native local transfer/source report.
#[derive(Clone, Debug)]
pub struct SharedMoistureSolid<Field = MoistureSlab, Report = MoistureStepReport> {
    pub id: u64,
    pub moisture: Field,
    pub transport: Report,
}

/// One common gas inventory debit, with all internal vapor/solid transfers
/// canceled. The gas energy account excludes sorption heat as in `advance`.
#[derive(Clone, Debug)]
pub struct SharedAtmosphereMoistureStep {
    pub interval_s: [f64; 2],
    pub relative_humidity: [f64; 2],
    pub vapor_mass_kg: [f64; 2],
    pub water_to_solids_kg: f64,
    pub water_balance_residual_kg: f64,
    pub total_mass_residual_kg: f64,
    pub maximum_carrier_mass_residual_kg: f64,
    /// Gas m*u change at prescribed T; not the thermostat's total heat duty.
    pub gas_internal_energy_change_j: f64,
    pub iterations: usize,
}

/// Original gas and every moisture field accepted together. Solids are in
/// increasing stable-ID order, independent of caller enumeration order.
#[derive(Clone, Debug)]
pub struct SharedAtmosphereMoistureCandidate<Field = MoistureSlab, Report = MoistureStepReport> {
    atmosphere: FiniteMoistureAtmosphere,
    solids: Vec<SharedMoistureSolid<Field, Report>>,
    step: SharedAtmosphereMoistureStep,
}
impl<Field, Report> SharedAtmosphereMoistureCandidate<Field, Report> {
    pub(super) fn from_accepted(
        atmosphere: FiniteMoistureAtmosphere,
        solids: Vec<SharedMoistureSolid<Field, Report>>,
        step: SharedAtmosphereMoistureStep,
    ) -> Self {
        Self {
            atmosphere,
            solids,
            step,
        }
    }
    pub const fn atmosphere(&self) -> &FiniteMoistureAtmosphere {
        &self.atmosphere
    }
    pub fn solids(&self) -> &[SharedMoistureSolid<Field, Report>] {
        &self.solids
    }
    pub const fn step(&self) -> &SharedAtmosphereMoistureStep {
        &self.step
    }
    pub fn into_parts(
        self,
    ) -> (
        FiniteMoistureAtmosphere,
        Vec<SharedMoistureSolid<Field, Report>>,
        SharedAtmosphereMoistureStep,
    ) {
        (self.atmosphere, self.solids, self.step)
    }
}

/// One native gas inventory and sorted, independently sourced 3D specimens.
pub type SharedCartesianAtmosphereMoistureCandidate =
    SharedAtmosphereMoistureCandidate<MoistureCartesian, MoistureCartesianReport>;

impl FiniteMoistureAtmosphere {
    /// Bind the original gas and explicitly identified water species. At least
    /// one noncondensing carrier is required so exact drying leaves a gas state.
    /// The existing Buck liquid-water saturation law supplies its stated domain.
    pub fn new(gas: ClosedGasParcel) -> Result<Self, AtmosphereMoistureError> {
        let catalog = gas.model().clone();
        let id = catalog.water_species().ok_or_else(|| {
            invalid("finite humidity needs explicitly identified vapor source data")
        })?;
        let water = catalog
            .thermodynamics()
            .components()
            .iter()
            .position(|s| s.species() == id)
            .expect("water in catalog");
        if catalog.thermodynamics().components().len() < 2 {
            return Err(invalid(
                "finite atmosphere requires a noncondensing carrier",
            ));
        }
        let temperature = gas.state().state().temperature;
        let saturation_mass_kg = fs_material::gas::saturation_pressure_water_pa(temperature)?
            * gas.volume_m3()
            * catalog.thermodynamics().components()[water]
                .molar_mass()
                .value()
            / (R * temperature);
        if !positive(saturation_mass_kg) {
            return Err(invalid("finite saturation inventory is unrepresentable"));
        }
        let result = Self {
            gas,
            catalog,
            water,
            saturation_mass_kg,
        };
        let rh = result.relative_humidity()?;
        if !(0.0..=1.0).contains(&rh) {
            return Err(invalid("supersaturation requires condensation physics"));
        }
        Ok(result)
    }
    pub const fn gas(&self) -> &ClosedGasParcel {
        &self.gas
    }
    /// Original complete species catalog, retained even after exact vapor
    /// depletion. This contains constitutive sources, not a second inventory.
    pub const fn source_catalog(&self) -> &ThermochemicalGasModel {
        &self.catalog
    }
    pub fn relative_humidity(&self) -> Result<f64, AtmosphereMoistureError> {
        Ok(self.vapor_mass_kg()? / self.saturation_mass_kg)
    }
    /// Actual water-vapor inventory in the original gas owner's catalog [kg].
    pub fn vapor_mass_kg(&self) -> Result<f64, AtmosphereMoistureError> {
        Ok(self.inventory()?[self.water])
    }

    pub(super) fn exchange_residuals(
        &self,
        next: &Self,
        water_change: f64,
    ) -> Result<[f64; 3], AtmosphereMoistureError> {
        self.exchange_residuals_from(next, &self.inventory()?, &next.inventory()?, water_change)
    }
    fn exchange_residuals_from(
        &self,
        next: &Self,
        old: &[f64],
        new: &[f64],
        water_change: f64,
    ) -> Result<[f64; 3], AtmosphereMoistureError> {
        let water = new[self.water] - old[self.water] + water_change;
        let carrier = new
            .iter()
            .zip(old)
            .enumerate()
            .filter(|(i, _)| *i != self.water)
            .map(|(_, (a, b))| (a - b).abs())
            .fold(0.0, f64::max);
        let total = next.gas.mass_kg() - self.gas.mass_kg() + water_change;
        if new
            .iter()
            .zip(old)
            .enumerate()
            .any(|(i, (a, b))| i != self.water && *b > 0.0 && !positive(*a))
        {
            return Err(invalid("accepted exchange lost a noncondensing species"));
        }
        Ok([water, carrier, total])
    }
    /// Actual component masses in the retained catalog's canonical order.
    fn inventory(&self) -> Result<Vec<f64>, AtmosphereMoistureError> {
        let active = self.gas.model().thermodynamics();
        let molar_mass = self
            .gas
            .state()
            .thermodynamics()
            .properties()
            .molar_mass()
            .value();
        let amount = self.gas.mass_kg() / molar_mass;
        if !positive(amount) {
            return Err(invalid("gas amount is unrepresentable"));
        }
        let mut result = vec![0.0; self.catalog.thermodynamics().components().len()];
        for (component, fraction) in active
            .components()
            .iter()
            .zip(active.mole_composition().fractions())
        {
            let index = self
                .catalog
                .thermodynamics()
                .components()
                .iter()
                .position(|s| s.species() == component.species())
                .ok_or_else(|| invalid("gas species is outside the retained source catalog"))?;
            let mass = amount * fraction * component.molar_mass().value();
            if !positive(mass) {
                return Err(invalid("positive species inventory was lost"));
            }
            result[index] = mass;
        }
        Ok(result)
    }

    fn endpoint(&self, water_mass: f64, old: &[f64]) -> Result<Self, AtmosphereMoistureError> {
        let mut inventory = old.to_vec();
        inventory[self.water] = water_mass;
        let amounts: Vec<f64> = inventory
            .iter()
            .zip(self.catalog.thermodynamics().components())
            .map(|(mass, source)| mass / source.molar_mass().value())
            .collect();
        let total: f64 = amounts.iter().sum();
        if !positive(total)
            || amounts
                .iter()
                .zip(&inventory)
                .any(|(n, m)| *m > 0.0 && !positive(*n))
        {
            return Err(invalid(
                "accepted vapor/carrier amounts are unrepresentable",
            ));
        }
        let mut fractions: Vec<f64> = amounts.iter().map(|n| n / total).collect();
        let sum: f64 = fractions.iter().sum();
        if !sum.is_finite() || (sum - 1.0).abs() > 256.0 * f64::EPSILON {
            return Err(invalid("composition normalization exceeds roundoff"));
        }
        if sum != 1.0 {
            // Only reconcile roundoff; never create a trace species or floor one.
            let last = amounts
                .iter()
                .rposition(|n| *n > 0.0)
                .expect("positive total");
            fractions[last] = 1.0 - fractions[..last].iter().sum::<f64>();
        }
        if fractions
            .iter()
            .zip(&amounts)
            .any(|(x, n)| *n > 0.0 && !positive(*x))
        {
            return Err(invalid("a positive atmospheric species fraction was lost"));
        }
        let composition = Composition::new(CompositionBasis::MoleFraction, fractions)
            .map_err(|_| invalid("invalid accepted atmosphere composition"))?;
        let model = self.catalog.with_composition(composition)?;
        let pressure = total * R * self.gas.state().state().temperature / self.gas.volume_m3();
        if !positive(pressure) {
            return Err(invalid("accepted gas pressure is unrepresentable"));
        }
        let point = self
            .gas
            .point()
            .clone()
            .with("pressure", pressure)
            .map_err(|_| invalid("invalid accepted pressure coordinate"))?;
        let gas = ClosedGasParcel::new(model, point, self.gas.volume_m3())?;
        Ok(Self {
            gas,
            ..self.clone()
        })
    }

    /// Solve one interval using endpoint RH in the existing backward-Euler slab
    /// boundary. Optional finite surface exchange is resolved at the same trial
    /// RH; interior diffusivity follows the slab's configured accepted-start
    /// lagging or implicit endpoint scheme. No accepted state is changed during
    /// trials or endpoint checks.
    pub fn advance(
        &self,
        slab: &MoistureSlab,
        dt_s: f64,
        faces: &[Option<DryBasisSorption>; 2],
        transport: MoistureStepConfig,
        controls: AtmosphereMoistureSolve,
        cx: &Cx<'_>,
    ) -> Result<AtmosphereMoistureCandidate, AtmosphereMoistureError> {
        let participant = MoistureParticipant {
            id: 0,
            slab,
            faces,
            transport,
        };
        let candidate =
            self.advance_shared(&[participant], dt_s, slab.moisture().len(), controls, cx)?;
        let (atmosphere, mut solids, shared) = candidate.into_parts();
        let solid = solids.pop().expect("one admitted participant");
        let step = AtmosphereMoistureStep {
            sorption: solid.transport.surface_sorption.clone(),
            transport: solid.transport,
            relative_humidity: shared.relative_humidity,
            vapor_mass_kg: shared.vapor_mass_kg,
            water_to_solid_kg: shared.water_to_solids_kg,
            water_balance_residual_kg: shared.water_balance_residual_kg,
            maximum_carrier_mass_residual_kg: shared.maximum_carrier_mass_residual_kg,
            gas_internal_energy_change_j: shared.gas_internal_energy_change_j,
            iterations: shared.iterations,
        };
        Ok(AtmosphereMoistureCandidate {
            atmosphere,
            moisture: solid.moisture,
            step,
        })
    }

    /// Advance heterogeneous specimens against ONE finite vapor inventory.
    ///
    /// Every scalar trial uses the same endpoint RH for all exposed faces and
    /// restarts each native diffusion owner from its accepted field. Source
    /// sorption and surface-transfer laws remain specimen-local; the atmosphere
    /// is debited only once, after all fields and the gas endpoint pass. This
    /// permits simultaneous adsorption and desorption without ordering bias or
    /// treating the same vapor as a separate reservoir for every specimen.
    ///
    /// Stable IDs must be unique and accepted clocks and temperatures must agree.
    /// The total cell budget includes sealed specimens, whose internal diffusion
    /// still advances. Native iteration budgets apply to each scalar trial.
    /// The existing isothermal, fixed-volume, dilute bound-water assumptions
    /// remain: this does not add sorption heat, gas flow, or condensation.
    pub fn advance_shared(
        &self,
        participants: &[MoistureParticipant<'_>],
        dt_s: f64,
        maximum_total_cells: usize,
        controls: AtmosphereMoistureSolve,
        cx: &Cx<'_>,
    ) -> Result<SharedAtmosphereMoistureCandidate, AtmosphereMoistureError> {
        poll(cx)?;
        admit_participants(participants.len(), maximum_total_cells)?;
        let fields: Vec<_> = participants
            .iter()
            .map(|body| ReservoirParticipant {
                id: body.id,
                field: body.slab,
                faces: body.faces,
                transport: body.transport,
            })
            .collect();
        self.advance_fields(&fields, dt_s, maximum_total_cells, controls, cx)
    }

    /// Couple all six faces of one actual Cartesian field to this single finite
    /// vapor inventory. Sorption, finite surface exchange and nonlinear diffusion
    /// are resolved at the common endpoint RH; no accepted trial is reused as a
    /// new initial field. Gas, water and source failures discard both endpoints.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_cartesian(
        &self,
        moisture: &MoistureCartesian,
        dt_s: f64,
        faces: &[Option<DryBasisSorption>; 6],
        transport: MoistureStepConfig,
        nonlinear: MoistureNonlinearConfig,
        controls: AtmosphereMoistureSolve,
        cx: &Cx<'_>,
    ) -> Result<CartesianAtmosphereMoistureCandidate, AtmosphereMoistureError> {
        let participant = CartesianMoistureParticipant {
            id: 0,
            moisture,
            faces,
            transport,
            nonlinear,
        };
        let candidate = self.advance_shared_cartesian(
            &[participant],
            dt_s,
            moisture.moisture().len(),
            controls,
            cx,
        )?;
        let (atmosphere, mut solids, shared) = candidate.into_parts();
        let solid = solids.pop().expect("one admitted Cartesian participant");
        let step = AtmosphereMoistureStep {
            sorption: solid.transport.surface_sorption.clone(),
            transport: solid.transport,
            relative_humidity: shared.relative_humidity,
            vapor_mass_kg: shared.vapor_mass_kg,
            water_to_solid_kg: shared.water_to_solids_kg,
            water_balance_residual_kg: shared.water_balance_residual_kg,
            maximum_carrier_mass_residual_kg: shared.maximum_carrier_mass_residual_kg,
            gas_internal_energy_change_j: shared.gas_internal_energy_change_j,
            iterations: shared.iterations,
        };
        Ok(AtmosphereMoistureCandidate {
            atmosphere,
            moisture: solid.moisture,
            step,
        })
    }

    /// Multiple real 3D fields share one endpoint RH and one vapor debit. Stable
    /// IDs, accepted clocks, temperatures and the aggregate cell budget retain
    /// the original shared-atmosphere rules, independent of enumeration order.
    pub fn advance_shared_cartesian(
        &self,
        participants: &[CartesianMoistureParticipant<'_>],
        dt_s: f64,
        maximum_total_cells: usize,
        controls: AtmosphereMoistureSolve,
        cx: &Cx<'_>,
    ) -> Result<SharedCartesianAtmosphereMoistureCandidate, AtmosphereMoistureError> {
        poll(cx)?;
        admit_participants(participants.len(), maximum_total_cells)?;
        let fields: Vec<_> = participants
            .iter()
            .map(|body| ReservoirParticipant {
                id: body.id,
                field: body.moisture,
                faces: body.faces,
                transport: (body.transport, body.nonlinear),
            })
            .collect();
        self.advance_fields(&fields, dt_s, maximum_total_cells, controls, cx)
    }

    pub(super) fn advance_fields<F: ReservoirField<N>, const N: usize>(
        &self,
        participants: &[ReservoirParticipant<'_, F, N>],
        dt_s: f64,
        maximum_total_cells: usize,
        controls: AtmosphereMoistureSolve,
        cx: &Cx<'_>,
    ) -> Result<SharedAtmosphereMoistureCandidate<F, F::Report>, AtmosphereMoistureError> {
        poll(cx)?;
        admit_participants(participants.len(), maximum_total_cells)?;
        let mut ordered: Vec<_> = participants.iter().collect();
        ordered.sort_unstable_by_key(|body| body.id);
        if ordered.windows(2).any(|pair| pair[0].id == pair[1].id) {
            return Err(invalid("shared-atmosphere specimen IDs must be unique"));
        }
        let time_s = ordered[0].field.inventory().time_s;
        let temperature = self.gas.state().state().temperature;
        let mut cells = 0usize;
        for body in &ordered {
            poll(cx)?;
            cells = cells
                .checked_add(body.field.inventory().moisture.len())
                .filter(|count| *count <= maximum_total_cells)
                .ok_or_else(|| invalid("shared-atmosphere total cell budget exhausted"))?;
            if body.field.inventory().time_s.to_bits() != time_s.to_bits()
                || body.field.inventory().temperature_kelvin().to_bits()
                    != temperature.to_bits()
            {
                return Err(invalid(
                    "shared moisture specimens need the same accepted clock and gas temperature",
                ));
            }
        }
        let evaluate = |rh| -> Result<_, AtmosphereMoistureError> {
            let mut solids = Vec::with_capacity(ordered.len());
            for body in &ordered {
                poll(cx)?;
                let (moisture, transport) = body.field.advance_activity(
                    dt_s,
                    body.faces,
                    temperature,
                    rh,
                    body.transport,
                    cx,
                )?;
                solids.push(SharedMoistureSolid {
                    id: body.id,
                    moisture,
                    transport,
                });
            }
            // Compensated local increments retain small net exchange between
            // specimens that simultaneously absorb and release water.
            let water_change = water_sum(ordered.iter().zip(&solids).map(|(body, solid)| {
                body.field.water_change_to(&solid.moisture)
            }));
            let end_time = solids[0].moisture.inventory().time_s;
            Ok((solids, water_change, end_time))
        };
        let all_sealed = ordered.iter().all(|body| body.faces.iter().all(Option::is_none));
        let (atmosphere, solids, step) =
            self.advance_exchange(time_s, all_sealed, controls, cx, evaluate)?;
        Ok(SharedAtmosphereMoistureCandidate {
            atmosphere,
            solids,
            step,
        })
    }

    /// The original finite gas balance for a native transport proposal. The
    /// callback returns its candidate, represented solid-water change and time;
    /// heterogeneous layers therefore need no fictitious uniform dry inventory.
    pub(super) fn advance_exchange<Endpoint>(
        &self,
        time_s: f64,
        all_sealed: bool,
        controls: AtmosphereMoistureSolve,
        cx: &Cx<'_>,
        mut transport: impl FnMut(f64) -> Result<(Endpoint, f64, f64), AtmosphereMoistureError>,
    ) -> Result<(Self, Endpoint, SharedAtmosphereMoistureStep), AtmosphereMoistureError> {
        let old_inventory = self.inventory()?;
        let initial_rh = old_inventory[self.water] / self.saturation_mass_kg;
        let [mut lower, mut upper] = controls.relative_humidity_bracket;
        if !lower.is_finite()
            || !upper.is_finite()
            || lower < 0.0
            || upper > 1.0
            || lower >= upper
            || initial_rh < lower
            || initial_rh > upper
            || !positive(controls.mass_tolerance_kg)
            || controls.maximum_iterations == 0
            || controls.maximum_iterations > 256
        {
            return Err(invalid(
                "finite mass tolerance, bounded iterations and a supported RH bracket containing the start are required",
            ));
        }
        let mut evaluate = |rh| -> Result<_, AtmosphereMoistureError> {
            poll(cx)?;
            let (endpoint, water_change, end_time) = transport(rh)?;
            let residual = self.saturation_mass_kg * (rh - initial_rh) + water_change;
            if !residual.is_finite() {
                return Err(invalid("coupled water residual is unrepresentable"));
            }
            Ok((residual, endpoint, water_change, end_time))
        };
        // The continuous RH equation determines the bracket direction. Near
        // its root the represented gas may still miss the mass budget after
        // composition and pressure are reconstructed. Check that inventory
        // before ending the search, without repeating the field proposal.
        let admit = |rh: f64, residual: f64, water_change: f64| {
            if residual.abs() > controls.mass_tolerance_kg {
                return Ok(None);
            }
            let atmosphere = if rh.to_bits() == initial_rh.to_bits() {
                self.clone()
            } else {
                self.endpoint(self.saturation_mass_kg * rh, &old_inventory)?
            };
            let inventory = atmosphere.inventory()?;
            let errors = self.exchange_residuals_from(
                &atmosphere,
                &old_inventory,
                &inventory,
                water_change,
            )?;
            for error in errors {
                if !error.is_finite() {
                    return Err(AtmosphereMoistureError::MassBalance {
                        residual_kg: error,
                        tolerance_kg: controls.mass_tolerance_kg,
                    });
                }
                if error.abs() > controls.mass_tolerance_kg {
                    return Ok(None);
                }
            }
            Ok(Some((atmosphere, inventory[self.water], errors)))
        };
        let mut iterations = 0;
        let start = evaluate(initial_rh)?;
        let start_residual = start.0;
        let (gas, accepted) = if let Some(gas) = admit(initial_rh, start.0, start.2)? {
            (gas, start)
        } else {
            // Failed trials retain no full spatial fields during the bracket
            // solve. Only scalar residuals are needed to refine the interval.
            drop(start);
            if all_sealed {
                return Err(AtmosphereMoistureError::MassBalance {
                    residual_kg: start_residual,
                    tolerance_kg: controls.mass_tolerance_kg,
                });
            }
            let low = evaluate(lower)?;
            let high = evaluate(upper)?;
            if let Some(gas) = admit(lower, low.0, low.2)? {
                (gas, low)
            } else if let Some(gas) = admit(upper, high.0, high.2)? {
                (gas, high)
            } else {
                if low.0.is_sign_positive() == high.0.is_sign_positive() {
                    return Err(AtmosphereMoistureError::Unbracketed {
                        residual_kg: [low.0, high.0],
                    });
                }
                let mut low_residual = low.0;
                let mut high_residual = high.0;
                drop(low);
                drop(high);
                loop {
                    poll(cx)?;
                    // For affine transport a single secant can replace dozens
                    // of nested field solves per chamber. Bisect first, then
                    // spend at most one trial on interpolation. Stick to
                    // bisection if the chord rounds to either endpoint.
                    let mut middle = lower + 0.5 * (upper - lower);
                    if iterations == 1 {
                        let weight =
                            low_residual.abs() / (low_residual.abs() + high_residual.abs());
                        let chord = lower + weight * (upper - lower);
                        if lower < chord && chord < upper {
                            middle = chord;
                        }
                    }
                    let trial = evaluate(middle)?;
                    iterations += 1;
                    if let Some(gas) = admit(middle, trial.0, trial.2)? {
                        break (gas, trial);
                    }
                    if iterations == controls.maximum_iterations
                        || middle == lower
                        || middle == upper
                    {
                        return Err(AtmosphereMoistureError::NotConverged {
                            residual_kg: trial.0,
                            iterations,
                        });
                    }
                    if trial.0.is_sign_positive() == low_residual.is_sign_positive() {
                        lower = middle;
                        low_residual = trial.0;
                    } else {
                        upper = middle;
                        high_residual = trial.0;
                    }
                }
            }
        };
        let (_, endpoint, water_to_solids_kg, end_time) = accepted;
        let (atmosphere, vapor_mass_kg, [residual, carrier_residual, mass_residual]) = gas;
        let gas_internal_energy_change_j = atmosphere.gas.mass_kg()
            * atmosphere.gas.state().specific_internal_energy_j_kg()
            - self.gas.mass_kg() * self.gas.state().specific_internal_energy_j_kg();
        if !gas_internal_energy_change_j.is_finite() {
            return Err(invalid("gas storage change is unrepresentable"));
        }
        let step = SharedAtmosphereMoistureStep {
            interval_s: [time_s, end_time],
            relative_humidity: [initial_rh, atmosphere.relative_humidity()?],
            vapor_mass_kg: [old_inventory[self.water], vapor_mass_kg],
            water_to_solids_kg,
            water_balance_residual_kg: residual,
            total_mass_residual_kg: mass_residual,
            maximum_carrier_mass_residual_kg: carrier_residual,
            gas_internal_energy_change_j,
            iterations,
        };
        poll(cx)?;
        Ok((atmosphere, endpoint, step))
    }
}
