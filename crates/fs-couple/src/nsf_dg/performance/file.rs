//! Data-only assembly of the original NSF volume, DG bore and pressure observer.
//!
//! Geometry is an explicit Cartesian grid and stationary solid-cell mask,
//! optionally sampled from bounded SI boxes, clipped wedges, spheres and
//! capped oriented cylinders. Independent source and bore apertures retain
//! their own surrounding boundary laws. Gas evolution retains the original
//! dry-air, named-mixture or complete thermochemical source law. Named species
//! and composition remain available to the original local material evaluator.
//! Initial physical states and finite pressure/characteristic controls are data. No jet
//! card, noise generator, desired pitch or instrument name enters this path.
//! See `docs/RESOLVED_NSF_DG_COUPLING.md` for the grammar and physical limits.

use super::{NsfDgPerformance, ReservoirObservation, source_intervals_for};
use crate::bernoulli_aperture::performance::ApertureObservation;
use crate::dg_port::input::{DgSourceError, DgSourceInput};
use crate::dg_port::input::wall::regions::{DgMaterialWallLayout, DgMaterialWallLayoutInput};
use crate::nsf_dg::{NsfDg, NsfDgDrive, NsfDgError, NsfDgLimits, NsfDgRadiationSolve, NsfDgReservoirRadiation, NsfFiniteReservoirLimits, same_clock};
use crate::pcm_wav::baffled::CircularOutletReceiver;
use crate::pcm_wav::baffled::gas::GasPropagation;
use crate::pcm_wav::observation::resample::BandlimitedObservationPolicy;
use crate::render::RenderError;
use fs_blake3::{ContentHash, hash_domain};
use fs_exec::CancelGate;
use fs_lbm::d3q27::D3q27;
use fs_lbm::nsf3::{
    NsfBoundaryDrive, NsfCharacteristicAxis, NsfCharacteristicBoundary, NsfCharacteristicPatch,
    NamedMixtureNsfGas, NsfCharacteristicThermalPolicy, NsfError, NsfGasMedium, NsfGrid3,
    NsfOpenState, NsfReservoirAperture, NsfSgsConfig, NsfSpec,
    ThermochemicalNsfGas, WallThermal, MAX_NSF_RESERVOIR_APERTURES,
};
use fs_lbm::sgs3::{SgsConfig, SgsModel, SgsUse};
use fs_matdb::NormalizedMaterialCardPack;
use fs_material::gas::{GasSpec, GasState};
use fs_material::gas_species::input::{
    GasInputError, GasRecord, ThermochemicalSources, read_frozen_thermochemical_model, read_gas_record,
};
use fs_material::thermochemical_gas::energy::GasEnergySolve;
use fs_qty::semantic::{Composition, CompositionBasis};
use std::str::{FromStr, Lines, SplitAsciiWhitespace};
use std::sync::Arc;

mod geometry;
mod observation_filter;

pub const RESOLVED_DG_PERFORMANCE_SCHEMA: &str = "frankensim-resolved-dg-performance-v1";
pub const MAX_RESOLVED_PERFORMANCE_BYTES: usize = 1024 * 1024;
/// Includes stationary solid cells and all cells retained by each trial.
pub const MAX_RESOLVED_CELLS: usize = 262_144;
pub const MAX_RESOLVED_SAMPLES: usize = 2_880_000;

/// Refusals retain the original physical owner; parsing does not repair inputs.
#[derive(Debug)]
pub enum ResolvedDgInputError {
    Input { line: usize, what: &'static str },
    Gas(GasInputError),
    Flow(NsfError),
    Duct(DgSourceError),
    Coupling(NsfDgError),
    Render(RenderError),
    Material { line: usize, source: String },
}
impl core::fmt::Display for ResolvedDgInputError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "resolved flow input: {self:?}")
    }
}
impl std::error::Error for ResolvedDgInputError {}
impl From<DgSourceError> for ResolvedDgInputError {
    fn from(value: DgSourceError) -> Self { Self::Duct(value) }
}
fn bad(line: usize, what: &'static str) -> ResolvedDgInputError {
    ResolvedDgInputError::Input { line, what }
}
fn poll(gate: &CancelGate) -> Result<(), ResolvedDgInputError> {
    if gate.is_requested() { Err(bad(0, "resolved source construction cancelled")) } else { Ok(()) }
}

struct Rows<'a> { lines: Lines<'a>, line: usize }
struct Row<'a> { fields: SplitAsciiWhitespace<'a>, line: usize }
impl<'a> Rows<'a> {
    fn next_is(&self, key: &str) -> bool {
        self.lines.clone().next().is_some_and(|s| s.split_ascii_whitespace().next() == Some(key))
    }
    fn next(&mut self) -> Result<(usize, SplitAsciiWhitespace<'a>), ResolvedDgInputError> {
        self.line += 1;
        let text = self.lines.next().ok_or_else(|| bad(self.line, "missing source record"))?;
        Ok((self.line, text.split_ascii_whitespace()))
    }
    fn row(&mut self, key: &'static str) -> Result<Row<'a>, ResolvedDgInputError> {
        let (line, mut fields) = self.next()?;
        if fields.next() != Some(key) { return Err(bad(line, key)); }
        Ok(Row { fields, line })
    }
}
impl<'a> Row<'a> {
    fn word(&mut self) -> Result<&'a str, ResolvedDgInputError> {
        self.fields.next().ok_or_else(|| bad(self.line, "missing source field"))
    }
    fn number<T: FromStr>(&mut self) -> Result<T, ResolvedDgInputError> {
        self.word()?.parse().map_err(|_| bad(self.line, "invalid numeric field"))
    }
    fn scalar(&mut self) -> Result<f64, ResolvedDgInputError> {
        let value: f64 = self.number()?;
        if !value.is_finite() { return Err(bad(self.line, "source scalars must be finite")); }
        Ok(value)
    }
    fn flag(&mut self) -> Result<bool, ResolvedDgInputError> {
        match self.word()? { "0" => Ok(false), "1" => Ok(true),
            _ => Err(bad(self.line, "periodicity is explicitly 0 or 1")) }
    }
    fn end(mut self) -> Result<(), ResolvedDgInputError> {
        if self.fields.next().is_some() { Err(bad(self.line, "unexpected trailing fields")) } else { Ok(()) }
    }
    fn index(&mut self, dims: [usize; 3]) -> Result<usize, ResolvedDgInputError> {
        let x: [usize; 3] = [self.number()?, self.number()?, self.number()?];
        if x.iter().zip(dims).any(|(&i, n)| i >= n) {
            return Err(bad(self.line, "cell coordinate outside the physical grid"));
        }
        Ok((x[2] * dims[1] + x[1]) * dims[0] + x[0])
    }
    fn state(&mut self) -> Result<[f64; 5], ResolvedDgInputError> {
        let value = [self.scalar()?, self.scalar()?, self.scalar()?, self.scalar()?, self.scalar()?];
        if value[0] <= 0.0 || value[4] <= 0.0 {
            return Err(bad(self.line, "physical density and absolute temperature must be positive"));
        }
        Ok(value)
    }
    fn reservoir_state(&mut self, reference: &GasState) -> Result<NsfOpenState, ResolvedDgInputError> {
        if self.fields.clone().next() == Some("reference") {
            self.word()?;
            // Bind the original resolved material state, including a complete
            // thermochemical mixture. Do not infer density from a gas name or
            // retain an independently authored air density after substitution.
            return Ok(NsfOpenState { density_kg_m3: reference.density,
                velocity_m_s: [0.0; 3], temperature_k: reference.temperature });
        }
        let [density_kg_m3, x, y, z, temperature_k] = self.state()?;
        Ok(NsfOpenState { density_kg_m3, velocity_m_s: [x, y, z], temperature_k })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ResolvedDgPerformanceInfo {
    pub input_hash: ContentHash,
    pub sample_rate_hz: u32,
    pub samples: u64,
    pub full_scale_pa: f64,
    pub dimensions: [usize; 3],
    pub solid_cells: usize,
    pub initial_state_cells: usize,
    pub boundary_segments: usize,
    /// Linear physical control segments, sampled on the original source clock.
    pub boundary_ramps: usize,
    /// Original physical NSF/DG intervals required for the observation window.
    pub physical_intervals: u64,
    /// Explicit exploratory transport declaration; zero coefficients retain
    /// the molecular trajectory but remain visible as a declared control.
    pub sgs: Option<NsfSgsConfig>,
}

/// The retained owners, not a baked recording or separate synthesis engine.
pub struct ResolvedDgFilePerformance {
    info: ResolvedDgPerformanceInfo,
    renderer: NsfDgPerformance<D3q27>,
    gas_records: Vec<GasRecord>,
    wall: DgMaterialWallLayout,
    upstream_wall: Option<DgMaterialWallLayout>,
}
impl ResolvedDgFilePerformance {
    pub fn from_bytes(bytes: &[u8], maximum_block: usize, gate: Arc<CancelGate>)
        -> Result<Self, ResolvedDgInputError>
    {
        Self::from_bytes_with_sources(bytes, maximum_block, gate, None,
            |_| Err("solid duct walls require an explicit material source loader".into()))
    }

    /// Source callbacks are supplied by the caller's existing attachment/store
    /// boundary. This L3 reader opens no files and retains the same cancellation
    /// gate around bounded construction kernels, every physical interval and
    /// observation. The original NSF cold constructor itself has no internal
    /// cancellation callback; its finite cell/transport budgets still apply.
    pub fn from_bytes_with_sources(
        bytes: &[u8],
        maximum_block: usize,
        gate: Arc<CancelGate>,
        sources: Option<&ThermochemicalSources<'_>>,
        mut load_material: impl FnMut(&str) -> Result<NormalizedMaterialCardPack, String>,
    ) -> Result<Self, ResolvedDgInputError> {
        poll(&gate)?;
        if bytes.len() > MAX_RESOLVED_PERFORMANCE_BYTES || !(1..=65_536).contains(&maximum_block) {
            return Err(bad(0, "resolved source exceeds its byte or callback budget"));
        }
        let text = core::str::from_utf8(bytes).map_err(|_| bad(0, "resolved source must be UTF-8"))?;
        let (schema, body) = text.split_once('\n').ok_or_else(|| bad(1, "missing source schema"))?;
        if schema != RESOLVED_DG_PERFORMANCE_SCHEMA { return Err(bad(1, "unsupported resolved source schema")); }
        let mut rows = Rows { lines: body.lines(), line: 1 };
        let mut row = rows.row("clock")?;
        let sample_rate_hz: u32 = row.number()?;
        let substeps: usize = row.number()?;
        row.end()?;
        if !(8_000..=3_072_000).contains(&sample_rate_hz) || !(1..=65_536).contains(&substeps) {
            return Err(bad(rows.line, "clock needs 8..3072 kHz and 1..65536 original NSF substeps"));
        }
        let mut row = rows.row("output")?;
        let samples: usize = row.number()?;
        let full_scale_pa = row.scalar()?;
        row.end()?;
        if !(1..=MAX_RESOLVED_SAMPLES).contains(&samples) || full_scale_pa <= 0.0 {
            return Err(bad(rows.line, "finite source window or physical PCM scale is out of bounds"));
        }
        let observation_filter = observation_filter::read(&mut rows)?;

        let mut row = rows.row("gas")?;
        let (gas, model, named, mut gas_records) = match row.fields.clone().next() {
            Some("dry-air") => {
                row.word()?;
                let temperature = row.scalar()?;
                let pressure = row.scalar()?;
                let gas = GasState::try_new(&GasSpec::dry_air_ussa1976(), temperature, pressure)
                    .map_err(|e| ResolvedDgInputError::Flow(NsfError::Gas(e.to_string())))?;
                (gas, None, None, vec![GasRecord::Legacy(gas)])
            }
            Some("mixture") | Some("pack") => {
                let record = read_gas_record(&mut row.fields, None, sources)
                    .map_err(ResolvedDgInputError::Gas)?;
                let GasRecord::Mixture(state, parts) = record else {
                    return Err(bad(row.line, "resolved named gas requires its retained species composition"));
                };
                let composition = Composition::new(CompositionBasis::MoleFraction,
                    parts.iter().map(|(_, fraction)| *fraction).collect())
                    .map_err(|error| ResolvedDgInputError::Flow(NsfError::Gas(error.to_string())))?;
                let named = NamedMixtureNsfGas::new(
                    parts.iter().map(|(species, _)| *species).collect(), composition,
                    state.temperature, state.pressure,
                ).map_err(ResolvedDgInputError::Flow)?;
                // The shared reader retains mole fractions even for mass
                // input. Resolve that exact frozen source once for every
                // physical participant; do not mix preconversion roundoff
                // with the grid's continuing per-temperature material law.
                let gas = *named.reference_state();
                (gas, None, Some(named), vec![GasRecord::Mixture(gas, parts)])
            }
            Some("thermochemical") => {
                let registry = sources.ok_or_else(|| bad(row.line, "resolved mixture needs original thermochemical source packs"))?;
                let (model, point) = read_frozen_thermochemical_model(&mut row.fields, registry)
                    .map_err(ResolvedDgInputError::Gas)?;
                let resolved = model.evaluate(&point).map_err(|e|
                    ResolvedDgInputError::Gas(GasInputError::Material(e)))?;
                (*resolved.state(), Some((model, point)), None, vec![GasRecord::Thermochemical(resolved)])
            }
            _ => return Err(bad(row.line, "resolved gas requires dry-air T P, a named mixture/pack, or a complete thermochemical source; snapshots cannot evolve")),
        };
        row.end()?;
        let mut row = rows.row("grid")?;
        let dims: [usize; 3] = [row.number()?, row.number()?, row.number()?];
        let dx_m = row.scalar()?;
        let periodic = [row.flag()?, row.flag()?, row.flag()?];
        row.end()?;
        let cells = dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d))
            .ok_or_else(|| bad(rows.line, "grid cell count overflow"))?;
        if dims.contains(&0) || cells > MAX_RESOLVED_CELLS || dx_m <= 0.0 {
            return Err(bad(rows.line, "positive physical grid exceeds the resolved cell budget"));
        }
        let mut row = rows.row("fluid_limits")?;
        let maximum_cells: usize = row.number()?;
        let temperature_window_k = [row.scalar()?, row.scalar()?];
        let maximum_mach = row.scalar()?;
        let maximum_temperature_ratio = row.scalar()?;
        let transport_points: usize = row.number()?;
        let workers: usize = row.number()?;
        row.end()?;
        if cells > maximum_cells || maximum_cells > MAX_RESOLVED_CELLS
            || !(2..=16_384).contains(&transport_points) || !(1..=256).contains(&workers)
        {
            return Err(bad(rows.line, "fluid dimensions, transport quadrature or workers exceed their explicit budget"));
        }
        let medium: NsfGasMedium = if let Some((model, point)) = model {
            let mut row = rows.row("energy_solve")?;
            let energy_tolerance_j_kg = row.scalar()?;
            let maximum_iterations = row.number()?;
            row.end()?;
            ThermochemicalNsfGas::new(model, point, GasEnergySolve {
                minimum_temperature_k: temperature_window_k[0],
                maximum_temperature_k: temperature_window_k[1],
                energy_tolerance_j_kg, maximum_iterations,
            }).map_err(ResolvedDgInputError::Flow)?.into()
        } else if let Some(named) = named { named.into() }
        else { GasSpec::dry_air_ussa1976().into() };
        let mut row = rows.row("bulk_viscosity")?;
        let bulk_to_shear_ratio = row.scalar()?;
        let bulk_ratio_source = row.word()?.to_string();
        row.end()?;
        let mut row = rows.row("wall")?;
        let wall_thermal = match row.word()? {
            "adiabatic" => WallThermal::Adiabatic,
            "isothermal" => WallThermal::Isothermal(row.scalar()?),
            _ => return Err(bad(row.line, "wall requires adiabatic or isothermal T")),
        };
        row.end()?;
        let sgs = if rows.next_is("sgs") {
            let mut row = rows.row("sgs")?;
            if row.word()? != "exploration" {
                return Err(bad(row.line, "SGS is an explicit exploration closure, not an acceptance render"));
            }
            let kind = row.word()?;
            let coefficient = row.scalar()?;
            let model = match kind {
                "smagorinsky" => SgsModel::Smagorinsky { cs: coefficient },
                "wale" => SgsModel::Wale { cw: coefficient },
                "vreman" => SgsModel::Vreman { cv: coefficient },
                _ => return Err(bad(row.line, "SGS requires smagorinsky, wale or vreman")),
            };
            let config = NsfSgsConfig {
                closure: SgsConfig {
                    model, filter_width_lu: row.scalar()?,
                    maximum_eddy_to_molecular: row.scalar()?, usage: SgsUse::Exploration,
                },
                turbulent_prandtl: row.scalar()?,
            };
            row.end()?;
            config.validate().map_err(ResolvedDgInputError::Flow)?;
            Some(config)
        } else { None };
        let mut row = rows.row("characteristic")?;
        let axis: usize = row.number()?;
        let high = match row.word()? { "low" => false, "high" => true,
            _ => return Err(bad(row.line, "coupled face requires low or high")) };
        let maximum_relative_perturbation = row.scalar()?;
        row.end()?;
        if axis >= 3 || periodic[axis] { return Err(bad(rows.line, "characteristic axis must be a nonperiodic physical axis")); }
        let characteristic_thermal = if rows.next_is("characteristic_thermal") {
            let mut row = rows.row("characteristic_thermal")?;
            let mut policies = [NsfCharacteristicThermalPolicy::UpwindEntropy; 2];
            for policy in &mut policies {
                *policy = match row.word()? {
                    "upwind-entropy" => NsfCharacteristicThermalPolicy::UpwindEntropy,
                    "enthalpy-flux" => NsfCharacteristicThermalPolicy::EnthalpyFlux,
                    _ => return Err(bad(row.line,
                        "characteristic thermal policy requires upwind-entropy or enthalpy-flux")),
                };
            }
            row.end()?;
            Some(policies)
        } else { None };
        let mut characteristic_patches = [None; 2];
        loop {
            let (record, patch_high, physical) = if rows.next_is("coupled_patch") { ("coupled_patch", high, false) }
                else if rows.next_is("source_patch") { ("source_patch", !high, false) }
                else if rows.next_is("coupled_patch_m") { ("coupled_patch_m", high, true) }
                else if rows.next_is("source_patch_m") { ("source_patch_m", !high, true) }
                else { break; };
            if characteristic_patches[usize::from(patch_high)].is_some() {
                return Err(bad(rows.line + 1, "each original face accepts only one source or coupled patch"));
            }
            let mut row = rows.row(record)?;
            let (start, end) = if physical {
                let bounds = [row.scalar()?, row.scalar()?, row.scalar()?, row.scalar()?];
                geometry::face_rectangle(dims, axis, dx_m, bounds, &gate)
                    .map_err(|what| bad(row.line, what))?
            } else {
                let start0 = row.number()?; let end0 = row.number()?;
                let start1 = row.number()?; let end1 = row.number()?;
                ([start0, start1], [end0, end1])
            };
            let background = match row.word()? {
                "pressure" => NsfBoundaryDrive::PressureOffset(row.scalar()?),
                "pressure-temperature" => NsfBoundaryDrive::PressureTemperature {
                    pressure_offset_pa: row.scalar()?,
                    inflow_temperature_k: row.scalar()?,
                },
                "impedance" => NsfBoundaryDrive::ResistiveImpedance {
                    specific_impedance_pa_s_m: row.scalar()?,
                    pressure_offset_pa: row.scalar()?,
                },
                "characteristic" => NsfBoundaryDrive::IncomingCharacteristic(row.scalar()?),
                _ => return Err(bad(row.line, "patch remainder requires pressure PA, pressure-temperature PA K, impedance PA_S_M PA, or characteristic M_S")),
            };
            if !background.is_finite() {
                return Err(bad(row.line, "patch controls require finite pressure and positive inflow temperature"));
            }
            row.end()?;
            characteristic_patches[usize::from(patch_high)] =
                Some((NsfCharacteristicPatch { start, end }, background));
        }
        let aperture_count = if rows.next_is("reservoir_apertures") {
            let mut row = rows.row("reservoir_apertures")?;
            let count: usize = row.number()?;
            row.end()?;
            if !(1..=MAX_NSF_RESERVOIR_APERTURES).contains(&count) {
                return Err(bad(rows.line, "reservoir aperture count exceeds the original owner budget"));
            }
            count
        } else {
            usize::from(rows.next_is("reservoir_aperture_m") || rows.next_is("reservoir_aperture"))
        };
        let mut reservoir_apertures = Vec::with_capacity(aperture_count);
        let mut reservoir_tiles = 0usize;
        for _ in 0..aperture_count {
            let physical_reservoir = rows.next_is("reservoir_aperture_m");
            let mut row = rows.row(if physical_reservoir { "reservoir_aperture_m" } else { "reservoir_aperture" })?;
            let axis: usize = row.number()?;
            let high = match row.word()? {
                "low" => false, "high" => true,
                _ => return Err(bad(row.line, "reservoir face requires low or high")),
            };
            let state = row.reservoir_state(&gas)?;
            let selected = if physical_reservoir {
                let bounds = [row.scalar()?, row.scalar()?, row.scalar()?, row.scalar()?];
                let (start, end) = geometry::face_rectangle(dims, axis, dx_m, bounds, &gate)
                    .map_err(|what| bad(row.line, what))?;
                row.end()?;
                let count = (end[0] - start[0]).checked_mul(end[1] - start[1])
                    .filter(|&n| n <= cells).ok_or_else(|| bad(rows.line, "physical reservoir exceeds the original cell budget"))?;
                let axes: Vec<_> = (0..3).filter(|&a| a != axis).collect();
                let mut selected = Vec::with_capacity(count);
                for b in start[1]..end[1] {
                    for a in start[0]..end[0] {
                        if selected.len() % 256 == 0 { poll(&gate)?; }
                        let mut cell = [0; 3];
                        cell[axis] = if high { dims[axis] - 1 } else { 0 };
                        cell[axes[0]] = a; cell[axes[1]] = b;
                        selected.push(cell);
                    }
                }
                selected
            } else {
                let count: usize = row.number()?;
                row.end()?;
                if axis >= 3 || count == 0 || count > cells {
                    return Err(bad(rows.line, "reservoir aperture requires a physical axis and bounded nonempty cell list"));
                }
                let mut selected = Vec::with_capacity(count);
                for n in 0..count {
                    if n % 256 == 0 { poll(&gate)?; }
                    let mut row = rows.row("reservoir_cell")?;
                    let index = row.index(dims)?;
                    row.end()?;
                    selected.push([index % dims[0], (index / dims[0]) % dims[1], index / (dims[0] * dims[1])]);
                }
                selected
            };
            reservoir_tiles = reservoir_tiles.checked_add(selected.len())
                .filter(|&n| n <= cells).ok_or_else(|| bad(rows.line,
                    "combined reservoir tiles exceed the original cell budget"))?;
            reservoir_apertures.push(NsfReservoirAperture { axis, high, cells: selected, state });
        }
        // The initial inventory uses the selected aperture's original material
        // and state. It owns that aperture's future pressure/temperature.
        let finite_reservoir = if rows.next_is("finite_reservoir") {
            let mut row = rows.row("finite_reservoir")?;
            let aperture: usize = row.number()?;
            let volume_m3 = row.scalar()?;
            let limits = NsfFiniteReservoirLimits {
                maximum_relative_mass_exchange: row.scalar()?,
                maximum_relative_energy_exchange: row.scalar()?,
                mass_absolute_tolerance_kg: row.scalar()?,
                energy_absolute_tolerance_j: row.scalar()?,
                relative_tolerance: row.scalar()?,
            };
            row.end()?;
            if aperture >= reservoir_apertures.len() || volume_m3 <= 0.0 {
                return Err(bad(rows.line, "finite_reservoir needs a declared aperture and positive volume in m3"));
            }
            limits.validate().map_err(ResolvedDgInputError::Coupling)?;
            Some((aperture, volume_m3, limits))
        } else { None };
        let mut row = rows.row("initial")?;
        let initial = match row.word()? {
            "rest" => [gas.density, 0.0, 0.0, 0.0, gas.temperature],
            "uniform" => row.state()?,
            _ => return Err(bad(row.line, "initial requires rest or uniform RHO VX VY VZ T")),
        };
        row.end()?;
        let solid = read_solids(&mut rows, dims, dx_m, cells, &gate)?;
        let solid_cells = solid.iter().filter(|&&value| value).count();
        let mut row = rows.row("states")?;
        let initial_state_cells: usize = row.number()?;
        row.end()?;
        if initial_state_cells > cells - solid_cells { return Err(bad(rows.line, "state count exceeds actual fluid cells")); }
        let mut states = vec![None; cells];
        for n in 0..initial_state_cells {
            if n % 256 == 0 { poll(&gate)?; }
            let mut row = rows.row("state")?;
            let index = row.index(dims)?;
            if solid[index] || states[index].is_some() {
                return Err(bad(row.line, "initial state must name one unique fluid cell"));
            }
            states[index] = Some(row.state()?);
            row.end()?;
        }
        let mut row = rows.row("coupling")?;
        let velocity_unit = (3.0 * gas.specific_gas_constant * gas.temperature).sqrt();
        let physical_dt = dx_m / velocity_unit * substeps as f64;
        let physical_intervals = source_intervals_for(physical_dt, sample_rate_hz, samples as u64)
            .map_err(ResolvedDgInputError::Render)?;
        if physical_intervals > MAX_RESOLVED_SAMPLES {
            return Err(bad(rows.line, "resolved observation exceeds the original physical-interval budget"));
        }
        let limits = NsfDgLimits {
            substeps, maximum_cells, maximum_steps: physical_intervals as u64,
            maximum_evaluations: row.number()?, maximum_cell_steps: row.number()?,
            incoming_bracket_m_s: [row.scalar()?, row.scalar()?],
            pressure_absolute_tolerance_pa: row.scalar()?, pressure_relative_tolerance: row.scalar()?,
            projection_absolute_tolerance_j: row.scalar()?, projection_relative_tolerance: row.scalar()?,
        };
        row.end()?;
        limits.validate_for_cells(cells).map_err(ResolvedDgInputError::Coupling)?;
        let (source, wall) = read_load(&mut rows, false, &gas, sources,
            &mut gas_records, &gate, &mut load_material)?;
        let upstream = if rows.next_is("upstream_dg") {
            Some(read_load(&mut rows, true, &gas, sources,
                &mut gas_records, &gate, &mut load_material)?)
        } else { None };
        let mut row = rows.row("observation")?;
        let observation = match row.word()? {
            "inlet-pressure" => ApertureObservation::Inlet,
            "baffled" => ApertureObservation::TubeBaffled(CircularOutletReceiver {
                position_m: [row.scalar()?, row.scalar()?, row.scalar()?],
                radial_rings: row.number()?, angular_points: row.number()?,
                maximum_frequency_hz: row.scalar()?,
            }),
            _ => return Err(bad(row.line, "observation requires inlet-pressure or baffled X Y Z RINGS ANGLES FMAX")),
        };
        row.end()?;
        let mut reservoir_observations = Vec::new();
        while rows.next_is("reservoir_observation") {
            poll(&gate)?;
            let mut row = rows.row("reservoir_observation")?;
            if reservoir_observations.len() == MAX_NSF_RESERVOIR_APERTURES {
                return Err(bad(row.line, "reservoir observations exceed the original aperture budget"));
            }
            let kind = row.word()?;
            let (aperture, kind) = if kind == "aperture" {
                (row.number::<usize>()?, row.word()?)
            } else {
                if reservoir_apertures.len() != 1 {
                    return Err(bad(row.line, "singular reservoir observation requires exactly one aperture"));
                }
                (0, kind)
            };
            if kind != "baffled" || aperture >= reservoir_apertures.len() {
                return Err(bad(row.line,
                    "reservoir_observation requires a declared aperture and baffled OX OY ANGLE_RAD"));
            }
            if reservoir_observations.iter().any(|(selected, _)| *selected == aperture) {
                return Err(bad(row.line, "each original reservoir can reach the microphone only once"));
            }
            let input = ReservoirObservation { origin_m: [row.scalar()?, row.scalar()?], angle_rad: row.scalar()? };
            row.end()?;
            reservoir_observations.push((aperture, input));
        }
        let mut reservoir_feedback = Vec::new();
        while rows.next_is("reservoir_feedback") {
            let mut row = rows.row("reservoir_feedback")?;
            let (aperture, placement) = if row.fields.clone().next() == Some("aperture") {
                row.word()?;
                let aperture = row.number::<usize>()?;
                reservoir_observations.iter().find(|(selected, _)| *selected == aperture)
                    .copied().ok_or_else(|| bad(row.line,
                        "reservoir_feedback must select an observed original aperture"))?
            } else {
                let [(aperture, placement)] = reservoir_observations.as_slice() else {
                    return Err(bad(row.line,
                        "reservoir_feedback with multiple observations requires aperture INDEX"));
                };
                (*aperture, *placement)
            };
            if reservoir_feedback.len() >= MAX_NSF_RESERVOIR_APERTURES
                || reservoir_feedback.iter().any(|(selected, _)| *selected == aperture)
            {
                return Err(bad(row.line,
                    "each original reservoir may enter the shared exterior reaction only once"));
            }
            let ApertureObservation::TubeBaffled(receiver) = observation else {
                return Err(bad(row.line, "reservoir_feedback requires the common baffled exterior"));
            };
            if placement.angle_rad != 0.0 {
                return Err(bad(row.line, "the original rectangular radiation source requires zero placement rotation"));
            }
            let input = NsfDgReservoirRadiation {
                origin_m: placement.origin_m,
                pressure_bracket_pa: [row.scalar()?, row.scalar()?],
                cells: [row.number()?, row.number()?],
                terminal_radial_rings: receiver.radial_rings,
                terminal_angular_points: receiver.angular_points,
            };
            row.end()?;
            reservoir_feedback.push((aperture, input));
        }
        let reservoir_feedback_solve = if reservoir_feedback.len() > 1 {
            let mut row = rows.row("reservoir_feedback_solve")?;
            let solve = NsfDgRadiationSolve {
                maximum_iterations: row.number()?,
                difference_step: row.scalar()?,
                newton: fs_solver::NewtonKrylovConfig {
                    absolute_tolerance: row.scalar()?,
                    relative_tolerance: row.scalar()?,
                    linear_restart: row.number()?,
                    max_linear_cycles: row.number()?,
                    forcing_minimum: row.scalar()?,
                    forcing_maximum: row.scalar()?,
                    forcing_gamma: row.scalar()?,
                    forcing_exponent: row.scalar()?,
                    globalization: fs_solver::Globalization::LineSearch(
                        fs_solver::LineSearchConfig {
                            armijo: row.scalar()?,
                            contraction: row.scalar()?,
                            minimum_step: row.scalar()?,
                        }),
                },
            };
            row.end()?;
            solve.validate().map_err(ResolvedDgInputError::Coupling)?;
            Some(solve)
        } else {
            if rows.next_is("reservoir_feedback_solve") {
                return Err(bad(rows.line + 1,
                    "reservoir_feedback_solve requires at least two distinct passive apertures"));
            }
            None
        };
        let observer_gas = if rows.next_is("observer_gas") {
            let mut row = rows.row("observer_gas")?;
            let exterior = source.exterior_gas_record()
                .ok_or_else(|| bad(row.line, "observer_gas requires the original DG exterior gas record"))?;
            let value = GasPropagation::read_record_for_gas(&mut row.fields, exterior)
                .map_err(|error| ResolvedDgInputError::Gas(GasInputError::Material(error)))?;
            row.end()?;
            Some(value)
        } else { None };
        let mut row = rows.row("boundary")?;
        // The legacy bare count denotes m/s, exactly as before. Explicit
        // pressure data is in Pa relative to the source face's gas reference.
        let boundary_kind = match row.fields.clone().next() {
            Some("pressure") => { row.word()?; 1 }
            Some("upstream-pressure") => { row.word()?; 2 }
            Some("reservoir") => { row.word()?; 3 }
            Some("aperture") => { row.word()?; 5 }
            Some("finite-reservoir") => { row.word()?; 6 }
            Some("finite-reservoir-actuation") => { row.word()?; 7 }
            Some("pressure-temperature") => { row.word()?; 4 }
            Some("characteristic") => { row.word()?; 0 }
            _ => 0,
        };
        let driven_aperture = match boundary_kind {
            3 => {
                if reservoir_apertures.len() != 1 {
                    return Err(bad(row.line, "singular reservoir controls require exactly one aperture"));
                }
                Some(0)
            }
            5 | 6 | 7 => {
                let aperture: usize = row.number()?;
                if aperture >= reservoir_apertures.len() {
                    return Err(bad(row.line, "reservoir controls require a declared aperture index"));
                }
                Some(aperture)
            }
            _ => None,
        };
        match (finite_reservoir.as_ref(), boundary_kind, driven_aperture) {
            (Some((aperture, _, _)), 6 | 7, Some(driven)) if *aperture == driven => {},
            (None, kind, _) if kind != 6 && kind != 7 => {},
            _ => return Err(bad(row.line,
                "finite-reservoir controls must exclusively name the declared finite chamber aperture")),
        }
        if driven_aperture.is_some_and(|source|
            reservoir_feedback.iter().any(|(escape, _)| *escape == source))
        {
            return Err(bad(row.line,
                "the same opening cannot prescribe breath pressure and passive radiation pressure"));
        }
        if driven_aperture.is_none() && upstream.is_some() != (boundary_kind == 2) {
            return Err(bad(row.line, "upstream-pressure requires its declared upstream DG load; face controls require an unloaded source face"));
        }
        let maximum_relative_volume_change = if boundary_kind == 7 {
            let limit = row.scalar()?;
            if limit <= 0.0 || limit >= 1.0 {
                return Err(bad(row.line,
                    "finite-reservoir-actuation requires a relative volume change limit strictly between zero and one"));
            }
            Some(limit)
        } else { None };
        let boundary_segments: usize = row.number()?;
        row.end()?;
        if boundary_segments == 0 || boundary_segments > 16_384 || boundary_segments > samples {
            return Err(bad(rows.line, "finite boundary history needs 1..16384 nonempty segments"));
        }
        let mut boundaries = Vec::with_capacity(boundary_segments);
        let mut previous_end = 0;
        let mut boundary_ramps = 0;
        for n in 0..boundary_segments {
            if n % 256 == 0 { poll(&gate)?; }
            let ramp = rows.next_is("ramp");
            if ramp && boundary_kind == 6 {
                return Err(bad(rows.line + 1,
                    "finite reservoir pressure and temperature evolve from inventory, not authored ramps"));
            }
            let mut row = rows.row(if ramp { "ramp" } else { "hold" })?;
            let end: usize = row.number()?;
            let first = read_drive(&mut row, boundary_kind, driven_aperture,
                temperature_window_k, maximum_relative_volume_change)?;
            let last = if ramp {
                // Read and admit both endpoints, including an exclusive final
                // temperature that the physical intervals may never sample.
                let last = read_drive(&mut row, boundary_kind, driven_aperture,
                    temperature_window_k, maximum_relative_volume_change)?;
                boundary_ramps += 1;
                Some(last)
            } else { None };
            row.end()?;
            if end <= previous_end || end > samples {
                return Err(bad(rows.line, "boundary endpoints must increase inside the declared sample window"));
            }
            boundaries.push(BoundarySegment { start: previous_end, end, first, last });
            previous_end = end;
        }
        if previous_end != samples { return Err(bad(rows.line, "boundary history must cover the complete declared window")); }
        rows.row("end")?.end()?;
        if rows.lines.next().is_some() { return Err(bad(rows.line + 1, "unexpected records after end")); }
        poll(&gate)?;

        // Control endpoints remain on the caller's physical observation clock
        // when the atmosphere changes the lattice clock. Each original source
        // interval holds the value at its start. Event timing error is bounded
        // by that interval and refines with the same physical discretization.
        let matching_clock = same_clock(physical_dt, 1.0 / f64::from(sample_rate_hz));
        let mut boundary = Vec::with_capacity(physical_intervals);
        let mut segment = 0;
        for index in 0..physical_intervals {
            if index % 256 == 0 { poll(&gate)?; }
            let start = if matching_clock { index as f64 }
                else { index as f64 * (physical_dt * f64::from(sample_rate_hz)) };
            while segment < boundaries.len() && start >= boundaries[segment].end as f64 {
                segment += 1;
            }
            let value = boundaries.get(segment).ok_or_else(|| bad(0,
                "physical source interval starts beyond the declared boundary window"))?.at(start)?;
            boundary.push(value);
        }
        let coordinate = |x: [usize; 3]| (x[2] * dims[1] + x[1]) * dims[0] + x[0];
        let zone = NsfGrid3::<D3q27>::new(NsfSpec {
            dims, periodic, gas: medium, temperature_k: gas.temperature,
            pressure_pa: gas.pressure, dx_m, temperature_window_k,
            maximum_mach, maximum_temperature_ratio, bulk_to_shear_ratio, bulk_ratio_source,
            maximum_cells, wall: wall_thermal, workers, transport_points,
        }, |x| solid[coordinate(x)], |x| {
            let state = states[coordinate(x)].unwrap_or(initial);
            (state[0] / gas.density,
                [state[1] / velocity_unit, state[2] / velocity_unit, state[3] / velocity_unit], state[4])
        }).map_err(ResolvedDgInputError::Flow)?;
        let dt = zone.law().dt_s * substeps as f64;
        if !same_clock(dt, physical_dt) {
            return Err(bad(0, "original NSF clock disagrees with its source-derived physical units"));
        }
        let face = NsfCharacteristicBoundary {
            reference_pressure_pa: gas.pressure, reference_temperature_k: gas.temperature,
            reference_velocity_m_s: [0.0; 3], incoming_characteristic_m_s: 0.0,
        };
        let mut zone = zone.with_characteristic_axis(NsfCharacteristicAxis {
            axis, faces: [face; 2], maximum_relative_perturbation,
        }).map_err(ResolvedDgInputError::Flow)?;
        if let Some(policies) = characteristic_thermal {
            zone = zone.with_characteristic_thermal_policy(policies)
                .map_err(ResolvedDgInputError::Flow)?;
        }
        for (side, patch) in characteristic_patches.iter().enumerate() {
            if let Some((patch, background)) = patch {
                let mut drives = zone.boundary_drives().expect("constructed characteristic axis");
                drives[side] = *background;
                zone.set_boundary_drives(drives).map_err(ResolvedDgInputError::Flow)?;
                zone = zone.with_characteristic_patch(side != 0, *patch,
                    NsfBoundaryDrive::IncomingCharacteristic(0.0)).map_err(ResolvedDgInputError::Flow)?;
            }
        }
        if !reservoir_apertures.is_empty() {
            zone = zone.with_reservoir_apertures(reservoir_apertures).map_err(ResolvedDgInputError::Flow)?;
        }
        if let Some(config) = sgs {
            zone = zone.with_sgs(config).map_err(ResolvedDgInputError::Flow)?;
        }
        poll(&gate)?;
        let load = source.prepare_with_material_wall_layout(&gas, dt, &gate, &wall)?;
        let mut system = match (characteristic_patches[usize::from(high)].is_some(),
            characteristic_patches[usize::from(!high)].is_some())
        {
            (true, true) => NsfDg::new_on_patches(zone, load, high, limits, &gate),
            (true, false) => NsfDg::new_on_patch(zone, load, high, limits, &gate),
            (false, true) => NsfDg::new_with_source_patch(zone, load, high, limits, &gate),
            (false, false) => NsfDg::new(zone, load, high, limits, &gate),
        }.map_err(ResolvedDgInputError::Coupling)?;
        let upstream_wall = if let Some((source, wall)) = upstream {
            let load = source.prepare_with_material_wall_layout(&gas, dt, &gate, &wall)?;
            system = system.with_upstream_load(load, &gate).map_err(ResolvedDgInputError::Coupling)?;
            Some(wall)
        } else { None };
        let system = attach_reservoirs(
            system, reservoir_feedback, reservoir_feedback_solve, finite_reservoir, &gate,
        ).map_err(ResolvedDgInputError::Coupling)?;
        let renderer = NsfDgPerformance::new_resampled_with_drives(system, observation, sample_rate_hz,
            boundary, samples as u64, maximum_block, Arc::clone(&gate)).map_err(ResolvedDgInputError::Render)?;
        let renderer = attach_observers(
            renderer, reservoir_observations, observer_gas, observation_filter,
        ).map_err(ResolvedDgInputError::Render)?;
        poll(&gate)?;
        Ok(Self {
            info: ResolvedDgPerformanceInfo {
                input_hash: hash_domain("org.frankensim.fs-couple.resolved-dg-performance.v1", bytes),
                sample_rate_hz, samples: samples as u64, full_scale_pa, dimensions: dims,
                solid_cells, initial_state_cells, boundary_segments, boundary_ramps,
                physical_intervals: physical_intervals as u64,
                sgs,
            }, renderer, gas_records, wall, upstream_wall,
        })
    }
    pub const fn info(&self) -> ResolvedDgPerformanceInfo { self.info }
    pub const fn renderer(&self) -> &NsfDgPerformance<D3q27> { &self.renderer }
    pub fn gas_records(&self) -> &[GasRecord] { &self.gas_records }
    pub const fn wall_layout(&self) -> &DgMaterialWallLayout { &self.wall }
    pub fn upstream_wall_layout(&self) -> Option<&DgMaterialWallLayout> { self.upstream_wall.as_ref() }
    pub fn into_renderer(self) -> NsfDgPerformance<D3q27> { self.renderer }
    /// Transfer a completely cold parsed source into another physical coupler.
    /// Its finite material inventory and unchanged exterior observers transfer
    /// as original owners; unsupported acoustic topology still refuses.
    pub(crate) fn into_cold_performance(self)
        -> Result<super::NsfDgColdPerformance<D3q27>, RenderError>
    {
        self.renderer.into_cold_parts()
    }
}

// Each cold builder moves the whole physical owner. Keep the two sequences of
// by-value temporaries off the parser's stack while it reads the embedded duct
// and out of each other's frames on default-stack debug threads (rbewe).
#[inline(never)]
fn attach_reservoirs(
    mut system: NsfDg<D3q27>,
    mut feedback: Vec<(usize, NsfDgReservoirRadiation)>,
    solve: Option<NsfDgRadiationSolve>,
    inventory: Option<(usize, f64, NsfFiniteReservoirLimits)>,
    gate: &CancelGate,
) -> Result<NsfDg<D3q27>, NsfDgError> {
    if let Some(solve) = solve {
        system = system.with_reservoir_radiations(feedback, solve, gate)?;
    } else if let Some((aperture, input)) = feedback.pop() {
        system = system.with_reservoir_radiation_at(aperture, input, gate)?;
    }
    if let Some((aperture, volume_m3, limits)) = inventory {
        system = system.with_finite_reservoir(aperture, volume_m3, limits, gate)?;
    }
    Ok(system)
}

#[inline(never)]
fn attach_observers(
    mut renderer: NsfDgPerformance<D3q27>,
    observations: Vec<(usize, ReservoirObservation)>,
    observer_gas: Option<GasPropagation>,
    filter: Option<BandlimitedObservationPolicy>,
) -> Result<NsfDgPerformance<D3q27>, RenderError> {
    for (aperture, input) in observations {
        renderer = renderer.with_reservoir_observation_at(aperture, input)?;
    }
    if let Some(propagation) = observer_gas {
        renderer = renderer.with_observer_gas(&propagation)?;
    }
    // The shared filter needs the final pressure, terminal and tile channels.
    if let Some(policy) = filter {
        renderer = renderer.with_bandlimited_observation(policy)?;
    }
    Ok(renderer)
}

// A segment lives on the declared observation clock; its value is held across
// each original NSF/DG interval. The renderer's pressure projection is unchanged.
struct BoundarySegment {
    start: usize,
    end: usize,
    first: NsfDgDrive,
    last: Option<NsfDgDrive>,
}
impl BoundarySegment {
    fn at(&self, sample: f64) -> Result<NsfDgDrive, ResolvedDgInputError> {
        // Keep legacy held controls bit-for-bit, including signed zero.
        let Some(last) = self.last else { return Ok(self.first); };
        let fraction = (sample - self.start as f64) / (self.end - self.start) as f64;
        let interpolate = |a: f64, b: f64| {
            if fraction == 0.0 || a == b { a }
            else { (1.0 - fraction) * a + fraction * b }
        };
        let value = match (self.first, last) {
            (NsfDgDrive::Boundary(NsfBoundaryDrive::IncomingCharacteristic(a)),
             NsfDgDrive::Boundary(NsfBoundaryDrive::IncomingCharacteristic(b))) =>
                NsfDgDrive::Boundary(NsfBoundaryDrive::IncomingCharacteristic(interpolate(a, b))),
            (NsfDgDrive::Boundary(NsfBoundaryDrive::PressureOffset(a)),
             NsfDgDrive::Boundary(NsfBoundaryDrive::PressureOffset(b))) =>
                NsfDgDrive::Boundary(NsfBoundaryDrive::PressureOffset(interpolate(a, b))),
            (NsfDgDrive::Boundary(NsfBoundaryDrive::PressureTemperature {
                pressure_offset_pa: a, inflow_temperature_k: ta }),
             NsfDgDrive::Boundary(NsfBoundaryDrive::PressureTemperature {
                pressure_offset_pa: b, inflow_temperature_k: tb })) =>
                NsfDgDrive::Boundary(NsfBoundaryDrive::PressureTemperature {
                    pressure_offset_pa: interpolate(a, b),
                    inflow_temperature_k: interpolate(ta, tb),
                }),
            (NsfDgDrive::UpstreamPressureRise(a), NsfDgDrive::UpstreamPressureRise(b)) =>
                NsfDgDrive::UpstreamPressureRise(interpolate(a, b)),
            (NsfDgDrive::Reservoir { pressure_pa: a, temperature_k: ta },
             NsfDgDrive::Reservoir { pressure_pa: b, temperature_k: tb }) =>
                NsfDgDrive::Reservoir {
                    pressure_pa: interpolate(a, b), temperature_k: interpolate(ta, tb),
                },
            (NsfDgDrive::ReservoirAperture { aperture: ia, pressure_pa: a, temperature_k: ta },
             NsfDgDrive::ReservoirAperture { aperture: ib, pressure_pa: b, temperature_k: tb })
                if ia == ib => NsfDgDrive::ReservoirAperture {
                    aperture: ia, pressure_pa: interpolate(a, b), temperature_k: interpolate(ta, tb),
                },
            (NsfDgDrive::FiniteReservoirActuation {
                aperture: ia, volume_rate_m3_s: va, heat_power_w: qa,
                maximum_relative_volume_change: la,
             },
             NsfDgDrive::FiniteReservoirActuation {
                aperture: ib, volume_rate_m3_s: vb, heat_power_w: qb,
                maximum_relative_volume_change: lb,
             }) if ia == ib && la == lb => NsfDgDrive::FiniteReservoirActuation {
                aperture: ia, volume_rate_m3_s: interpolate(va, vb),
                heat_power_w: interpolate(qa, qb), maximum_relative_volume_change: la,
             },
            _ => return Err(bad(0, "ramp endpoints must retain the same physical drive and opening")),
        };
        if !value.is_finite() { return Err(bad(0, "interpolated boundary control is not finite")); }
        Ok(value)
    }
}

fn read_drive(row: &mut Row<'_>, kind: u8, aperture: Option<usize>, window: [f64; 2],
    maximum_relative_volume_change: Option<f64>)
    -> Result<NsfDgDrive, ResolvedDgInputError>
{
    // Finite-source holds carry no externally authored pressure or temperature.
    if kind == 6 {
        return Ok(NsfDgDrive::FiniteReservoir {
            aperture: aperture.expect("validated finite reservoir index"),
        });
    }
    let value = row.scalar()?;
    Ok(match kind {
        7 => NsfDgDrive::FiniteReservoirActuation {
            aperture: aperture.expect("validated finite reservoir index"),
            // These are physical rates. The original coupled interval, not
            // the output sample clock, determines heat and volume increments.
            volume_rate_m3_s: value, heat_power_w: row.scalar()?,
            maximum_relative_volume_change: maximum_relative_volume_change
                .expect("validated finite chamber volume limit"),
        },
        4 => {
            let temperature = row.scalar()?;
            if !(window[0]..=window[1]).contains(&temperature) {
                return Err(bad(row.line, "source inflow temperature lies outside the declared fluid window"));
            }
            NsfDgDrive::Boundary(NsfBoundaryDrive::PressureTemperature {
                pressure_offset_pa: value, inflow_temperature_k: temperature,
            })
        },
        3 | 5 => {
            let temperature_k = row.scalar()?;
            if value <= 0.0 || !(window[0]..=window[1]).contains(&temperature_k) {
                return Err(bad(row.line,
                    "reservoir controls require positive absolute pressure and temperature inside the fluid window"));
            }
            if kind == 3 {
                NsfDgDrive::Reservoir { pressure_pa: value, temperature_k }
            } else {
                NsfDgDrive::ReservoirAperture {
                    aperture: aperture.expect("validated reservoir index"),
                    pressure_pa: value, temperature_k,
                }
            }
        },
        2 => NsfDgDrive::UpstreamPressureRise(value),
        1 => NsfDgDrive::Boundary(NsfBoundaryDrive::PressureOffset(value)),
        _ => NsfDgDrive::Boundary(NsfBoundaryDrive::IncomingCharacteristic(value)),
    })
}

fn read_solids(rows: &mut Rows<'_>, dims: [usize; 3], dx_m: f64, cells: usize,
    gate: &CancelGate) -> Result<Vec<bool>, ResolvedDgInputError>
{
    if !rows.next_is("solid_geometry") {
        let mut row = rows.row("solids")?;
        let count: usize = row.number()?;
        row.end()?;
        if count >= cells { return Err(bad(rows.line, "solid mask must leave actual fluid cells")); }
        let mut solid = vec![false; cells];
        for n in 0..count {
            if n % 256 == 0 { poll(gate)?; }
            let mut row = rows.row("solid")?;
            let index = row.index(dims)?;
            if solid[index] { return Err(bad(row.line, "duplicate solid cell")); }
            solid[index] = true;
            row.end()?;
        }
        return Ok(solid);
    }
    let mut row = rows.row("solid_geometry")?;
    let count: usize = row.number()?;
    let maximum_cell_evaluations: usize = row.number()?;
    row.end()?;
    geometry::admit_work(dims, dx_m, count, maximum_cell_evaluations)
        .map_err(|what| bad(rows.line, what))?;
    let mut shapes = Vec::with_capacity(count);
    for _ in 0..count {
        poll(gate)?;
        let kind = if rows.next_is("solid_wedge") { "solid_wedge" }
            else if rows.next_is("solid_cylinder") { "solid_cylinder" }
            else if rows.next_is("solid_sphere") { "solid_sphere" }
            else { "solid_box" };
        let mut row = rows.row(kind)?;
        let add = match row.word()? {
            "add" => true, "subtract" => false,
            _ => return Err(bad(row.line, "solid operation requires add or subtract")),
        };
        let min = fs_geom::Point3::new(row.scalar()?, row.scalar()?, row.scalar()?);
        let shape = if kind == "solid_sphere" {
            geometry::Shape::Sphere { center: min, radius_m: row.scalar()? }
        } else {
            let max = fs_geom::Point3::new(row.scalar()?, row.scalar()?, row.scalar()?);
            if kind == "solid_cylinder" {
                geometry::Shape::Cylinder { start: min, end: max, radius_m: row.scalar()? }
            } else {
                let clip = if kind == "solid_wedge" {
                    Some((fs_geom::Vec3::new(row.scalar()?, row.scalar()?, row.scalar()?), row.scalar()?))
                } else { None };
                geometry::Shape::Box { bounds: fs_geom::Aabb { min, max }, clip }
            }
        };
        row.end()?;
        shapes.push(geometry::Primitive { add, shape });
    }
    geometry::rasterize(dims, dx_m, &shapes, maximum_cell_evaluations, gate)
        .map_err(|what| bad(rows.line, what))
}

// Both sides consume exactly the same geometry, gas, wall and molecular source
// readers. Prefixes only identify the physical participant; they add no law.
#[allow(clippy::too_many_arguments)]
fn read_load(
    rows: &mut Rows<'_>,
    upstream: bool,
    gas: &GasState,
    sources: Option<&ThermochemicalSources<'_>>,
    records: &mut Vec<GasRecord>,
    gate: &CancelGate,
    load_material: &mut impl FnMut(&str) -> Result<NormalizedMaterialCardPack, String>,
) -> Result<(DgSourceInput, DgMaterialWallLayout), ResolvedDgInputError> {
    let (kind, mut row) = if upstream {
        let mut row = rows.row("upstream_dg")?;
        let kind = match row.word()? {
            "dg_tube" => "dg_tube", "dg_bore" => "dg_bore",
            _ => return Err(bad(row.line, "upstream_dg requires the original dg_tube or dg_bore grammar")),
        };
        (kind, row)
    } else {
        let kind = if rows.next_is("dg_tube") { "dg_tube" } else { "dg_bore" };
        (kind, rows.row(kind)?)
    };
    let source = DgSourceInput::read_with_material_sources(
        kind,
        row.line,
        &mut row.fields,
        &mut || rows.next(),
        gas,
        sources,
        records,
        gate,
        load_material,
    )?;
    row.end()?;
    let molecular_key = if upstream { "upstream_molecular" } else { "dg_molecular" };
    let source = if rows.next_is(molecular_key) {
        let mut row = rows.row(molecular_key)?;
        let law = fs_material::relaxation::input::read_relaxation(&mut row.fields)
            .map_err(|error| ResolvedDgInputError::Gas(GasInputError::Material(error)))?;
        row.end()?;
        source.with_molecular_relaxation(law, &records[0])?
    } else { source };
    let wall_key = if upstream { "upstream_wall" } else { "dg_wall" };
    let wall = if rows.next_is(wall_key) {
        let mut row = rows.row(wall_key)?;
        let declaration = DgMaterialWallLayoutInput::read(row.line, &mut row.fields,
            &mut || rows.next())?;
        row.end()?;
        declaration.resolve(gate, &mut |path, line| {
            let pack = load_material(path).map_err(|source|
                ResolvedDgInputError::Material { line, source })?;
            Ok::<_, ResolvedDgInputError>(Arc::new(pack))
        })?
    } else { DgMaterialWallLayout::default() };
    Ok((source, wall))
}

#[cfg(test)]
mod tests;
