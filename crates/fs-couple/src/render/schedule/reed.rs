//! Authored reed/duct performances over the existing physical and gesture owners.
//!
//! The file supplies primitive SI parameters, a static segmented duct, an explicit
//! dry/humid-air or named-mixture default, optional segment gases, and one canonical
//! blowing-pressure track. An optional gas_field block supplies primitive axial
//! temperatures and mole fractions through explicitly loaded source packs.
//! An alternative gas_steady block generates that same field from the existing
//! conservative thermal/species owner, using the authored bore geometry.
//! Optional `bore_wall rigid|isotropic ...|orthotropic ...` after those gas
//! records uses the existing source-bound duct-wall grammar. One original
//! material, thickness, restraint and loss spectrum reaches reed feedback,
//! tone-hole shunts and every observed mouth. Its held material temperature
//! remains independent of the gas. This locally reacting membrane image does
//! not add shell propagation or radiation from the wall. A molecular bore
//! retains its own `molecular_wall` owner and refuses a second material wall.
//! Open-hole shunts also require the source law at their original near-DC
//! probe, 1e-3 rad/s, in addition to the positive audio-frequency bins.
//! An explicit-species source can declare `molecular`, `molecular_resolution`
//! and `molecular_wall` records before `compile_limits`, with either its
//! homogeneous ambient or the same continuous authored/injected/steady field.
//! A molecular field requires the explicit continuous spatial-resolution axis.
//! The shared molecular reservoirs then reach both pressure feedback and the
//! physical terminal and side mouths, independently of the listener's exterior
//! absorption law. Molecular side mouths apply that law at their own ranges.
//! It does not infer material identity
//! or turn a pitch into a medium property. Pressure commands replace the fixture
//! attack envelope; all retained reed and bore state survives release and resume.
//! Optional `slit_length LENGTH_M` after the reed record selects the reed channel's separated-jet slit law (van Zon, Hirschberg,
//! Gilbert and Wijnands 1990, eqs. 1-8; `bernoulli_aperture::viscous::ViscousSlit::separated_jet_from_gas`) from the exact inlet
//! gas, including axial fields. `LENGTH_M` is the reed channel's streamwise length (the printed mouthpiece's, not the lay
//! length of the reed): below `L / h = 3` the jet never reattaches (`phi / phi_B = 0.45`), above it a separated entrance
//! reattaches at `S = 2 h`, boundary layers grow, then the flow is Poiseuille. Quasisteady, laminar, 2-D. Before this law the row
//! selected the fully developed parallel-plate law (no entrance region).
//! Optional `staple_recovery C_P S_C_M2` right after `slit_length`, or right after the reed row on a card without one (it
//! needs a massive reed), selects the double reed's staple pressure recovery of Almeida, Vergez and Caussé (J. Acoust.
//! Soc. Am. 121(1) 536-546, 2007, eqs. 14-17): the flow follows the slit law on the constriction drop (the viscous one
//! with `slit_length`, the inviscid Bernoulli law without it), the blade is driven by that drop and not by the total
//! mouth-to-bore drop, and the bore input is raised by `C_P (1/2) rho (q/S_c)^2`. The only printed numbers are one
//! oboe reed's (`C_P` 0.8, `S_c` 4e-6 m^2), borrowed for any other reed; the law refuses where `C_P (S/S_c)^2` reaches 1.
//! `C_P` 0 is the original law and changes nothing. See `ReedBoreVoice::set_staple_recovery`.
//! Optional `contraction C_C` right after `staple_recovery` (or after `slit_length`, or the reed row), on a card without
//! `slit_length` and with a massive reed, gives the reed jet a vena contracta: the flow area is `C_c w h`, as `fs_phs::GapFlowLaw`
//! writes it, and the staple law (if any) takes `C_P (S/S_c)^2` on that jet area. There is no default, and no printed value
//! for a double reed: a caller names `C_c` and the page says where it came from (the clarinet's 0.6 or the 2-D free-streamline
//! bound pi/(pi+2) = 0.611 are not double-reed values). `C_c` 1 is the original law and changes nothing. The channel's
//! unsteady inertance is not part of this row. See `ReedBoreVoice::set_jet_contraction`.
//! Optional `closure_stop on|off` right after `contraction` (or after `staple_recovery`, `slit_length`, or the reed row; before
//! `tongue_contact`), with a massive reed, switches the reed step's rigid closure stop at zero opening (commit a857c6f17,
//! unconditional until this row). `on` is the default and a card without the row renders as before, bit for bit; `off` takes the
//! same implicit midpoint step without the stop, so the lay contact alone closes the reed. It is an A/B selection with no value:
//! no restitution is printed for a reed on its lay. See `ReedBoreVoice::set_closure_stop`.
//! Optional `residual_flow AREA_M2` right after `closure_stop` (or after `contraction`, `staple_recovery`, `slit_length`, or the reed
//! row; before `tongue_contact`), on a card without `slit_length` or `staple_recovery` and with a massive reed, gives the reed a
//! residual flow: the effective JET area, in m^2 (discharge coefficient 1: a shut reed passes `AREA sqrt(2 dp / rho)`), of the narrow channels between the blades that stay open when the reed lies on its
//! lay (Almeida, Vergez and Causse 2007, Sec. III.1 and Fig. 9: the flow of a natural cane oboe reed "first stabilises at a
//! certain minimum value" instead of vanishing). The jet area becomes `C_c w max(h, 0) + AREA` (`C_c` the `contraction` value, else
//! 1); the junction sees the opening `max(h, 0) + AREA / (C_c w)`, a 27.3 um floor for 9.33e-8 m^2 on a 5.6 mm reed with `C_c` 0.611 (not the 16.7 um of
//! `AREA / w`). The blade's mechanics, lay contact and closure stop keep the blade opening and only the flow sees the floor. No default:
//! the caller names the area and where it was read (that one reed's Fig. 9 gives 0.094 to 0.100 mm^2, about 0.097e-6 m^2, read
//! off the figure, one reed). A card without the row renders as before, bit for bit. A shut reed with no row takes the junction's exact closed-valve branch and any positive AREA the general one,
//! so a vanishing AREA agrees with no row to rounding (about 1e-16 relative), not bit for bit. On the Bb4 oboe card (rest jet area 1.22 mm^2, blow 7.4 kPa) 9.33e-8 m^2 is 7.6 % of the
//! rest jet area, 11 to 12 % of the mean flow and cancels 30 % of the reed's quasi-static negative slope: it raises the oscillation threshold (the CONTRACT section lists the sweeps).
//! See `ReedBoreVoice::set_residual_flow_area`.
//! Optional `open_hole_interaction tmmi EPSILON` before `compile_limits`, on a
//! `gas_field continuous` binding, couples the radiation of the open holes and the
//! bell through the TMMI mutual impedance (EPSILON 2 as the paper prints it).
//! The distances are axial, an upper bound; it is off unless declared. A trailing word `piston` (`open_hole_interaction tmmi 2 piston`, EPSILON must
//! be 2) replaces the point-monopole mutual impedance by its baffled-piston form: each pair's term times the piston directivity `2 J1(ka)/(ka)` of both mouths
//! (the bell's own radius), the large-distance limit of the exact uniform-piston pair; the monopole omits those factors and its radiation load is then not passive
//! once the mouths are not small. A card without the word is unchanged to the bit, provenance included. See `OpenHoleInteraction::with_piston`.
//! Optional `tonehole_lengths lefebvre-scavone-2012` after it, on the same binding, gives every
//! tone hole the printed thick-wall lengths of Lefebvre and Scavone (J. Acoust. Soc. Am. 131(4),
//! 2012) instead of the engine's inner length: `fs_duct`'s `hole_lengths` lists each equation.
//! Optional `constriction_noise SEED DUCT_RADIUS_M` after those rows, before `compile_limits`, adds the brass lip
//! row's duct-constriction noise (Oldham and Ukpoho's printed K(St) law, as a seeded third-octave series pressure
//! source on the mouth side, rms K times the held blowing pressure, silent while the mouthpiece flow is not forward;
//! see `ReedBoreVoice::set_constriction_noise`). It is an extrapolation in size, speed and shape, from dampers and
//! plates in a 300 mm duct to a reed slit; the printed law fixes neither the jet speed nor the pressure drop to use
//! for a viscous slit (they span 40 dB here), and the row takes the Bernoulli speed of the total drop as the brass row does.
//! Measured on a held passive reed in an 8 m cylinder: over the twelve third octaves from 630 to 8000 Hz the wave the row launches is 9.3 dB below the one-sided print law K dp / 2
//! (bands 6.0 to 13.5 dB below; 6.3 dB if the printed power is the total over both sides, not settled), most likely because a series pressure source drives a slit whose small-signal
//! impedance is a few times the bore's (not measured separately); see the CONTRACT section.
//! Optional `line_ladder TAIL_TOL MAX_TAPS` after those rows, before `compile_limits`, declares the convergence ladder of the characteristic line (the reed's
//! reflectance as a finite impulse response): `TAIL_TOL` the relative tail energy in the last quarter of the window, positive and below 1 (default 1e-10), `MAX_TAPS` the ceiling,
//! a power of two in [256, 131072] (default 65536). A bore that rings longer than the ceiling refuses by name with the measured tail energy and peak shift of
//! the last rung; the row raises the ceiling or declares the tolerance, it is never chosen by the count. A card without the row is unchanged to the bit. A molecular bore refuses it.
//! Optional `open_hole_orifice N` (N = 1..=16; N above the open-hole count uses all of them) after those rows, before `compile_limits`, solves the quasi-steady
//! sharp-edged orifice law of the first N open tone holes TOGETHER, coupled through the bore, instead of the first hole
//! alone. N = 1, or no row, is the unchanged first-hole shunt. N above 1 needs a constant-medium bore or a
//! `gas_field continuous` binding; a molecular bore and a midpoint (segment-gas) `gas_field` refuse. On a field each
//! hole's orifice reads its own local gas; under `open_hole_interaction` the orifice ports sit on the COUPLED network (the one the
//! flows and the reed's reflectance come from: `fs_duct::interaction::port_admittance`), not on independent chimneys.
//! Optional `player_tract mouth TAU_S` or `player_tract lung` after `line_ladder`, before `compile_limits`, puts a player's
//! tract upstream of the reed (`crate::render::player_tract`). One or more `player_tract_section LENGTH_M AREA_M2` rows follow,
//! valve side first, each a cylinder of that area, the glottis a section of its own. Then come an optional
//! `player_tract_wall SURFACE_DENSITY STIFFNESS RESISTANCE`, every tube's locally reacting wall (rigid without it), and an
//! optional `player_airway weibel-1963 saab-2021-table-1-B GENERATIONS`, the first generations of Weibel's tree beyond the
//! last section. The card says where its blowing pressure was measured. With `lung`, the pressure is the source at the far
//! end and the reed sees the whole airway. With `mouth`, the airway's DC resistance comes out at DC only, through a one-pole
//! of time constant `TAU_S` on the flow into the tract; `TAU_S` has no default, being a numerical regulation constant and not
//! a measurement. The steady mouth pressure is then the card's, and the voice refuses a tract whose mouth-pressure load is
//! active on any bin. The airway takes the voice's inlet gas and the default convergence ladder under the airway's own
//! ceiling of 131,072 taps (`upstream_airway::airway_ladder`), not `line_ladder`'s.
//! A card without the rows is unchanged to the bit.
//! Legacy `listener_m` selects bore pressure plus the compact-jet proxy.
//! `baffled_outlet` selects Rayleigh observation of the admitted openings.
//! Neither is measured calibration; the underlying reed mechanics are shared.
//!
//! Both observers then apply one observer absorption law over their range,
//! chosen as in `acoustic_realize`: a legacy (T, p, RH) medium gets ISO
//! 9613-1, and a supplied mixture or thermochemical medium gets
//! Stokes-Kirchhoff with its omission receipted. An optional
//! `observer_law none|iso9613|stokes-kirchhoff|relaxation
//! iso9613-terrestrial-air` record after the observation declares the law
//! instead. `relaxation declared ...` supplies the original material owner's
//! bounded species/reservoir/rate grammar for arbitrary explicit mixtures.
//! `none` is a receipted lossless choice for analytic oracles.
//! The law acts on radiated pressure only. The proxy's bore pressure is an
//! internal observation that travels no distance, so it passes unfiltered.

use crate::acoustic_realize::AcousticRealizeError;
use crate::air_path::{
    GasAbsorptionModel, ObserverFilter, ObserverFilterReceipt, ObserverOmission,
    observer_band_top_hz, omitted_observer_absorption,
};
use crate::air_path::input::ObserverLawInput as DeclaredObserverLaw;
use crate::dg_port::input::wall::{DgMaterialWallInput, DgMaterialWallRecord};
use crate::driving_point::regional::outlet::{OutletError, OutletReceiverInfo};
use fs_blake3::{ContentHash, hash_domain};
use fs_duct::{Duct, HoleState, Segment, Termination};
use fs_material::gas::GasState;
use fs_material::gas_species::input::{
    GasInputError, GasRecord, ThermochemicalSources, read_gas_record,
};
use fs_scenario::{BeatingReed, gesture::GestureSchedule};
use std::str::{FromStr, Lines, SplitAsciiWhitespace};
mod field_input;
mod molecular_input;
mod named;
mod outlet;
pub mod source;
use super::{
    GestureCompileError, PressureGestureBinding, ScheduledControl, ScheduledRenderer,
    compile_pressure_gestures,
};
use crate::pcm_wav::observation::{ObservationError, ObservationPolicy, PressureRenderer};
use crate::render::{ControlDelta, ReedBoreVoice, ReedLay, RenderContext, RenderError, RenderVoice};
use crate::thin_plate::PlateBank;
pub use field_input::steady::SteadyGasPerformance;

/// Versioned header; the schedule retains the shared canonical wire format.
pub const REED_PERFORMANCE_SCHEMA: &str = "frankensim-reed-performance-v1";
/// Named, dimensioned reed performance header (bead rc-1109 .12.1).
pub const REED_PERFORMANCE_SCHEMA_V2: &str = "frankensim-reed-performance-v2";

/// Translate a `frankensim-reed-performance-v2` header (lines before `\nschedule\n`)
/// into the canonical v1 header without decimal re-rounding on SI inputs.
pub fn lower_v2_header_to_v1(header: &str) -> Result<String, ReedPerformanceError> {
    named::lower_v2_header(header)
}
/// Bound input bytes before reading or invoking count-driven decoders.
pub const MAX_REED_PERFORMANCE_BYTES: usize = 1024 * 1024;
/// Authored axial and tone-hole records. A measured wind lattice needs one
/// record per bore station pair plus one per chimney and per split bore, so the
/// cap must admit a complete published bore table without decimating it.
const MAX_SEGMENTS: usize = 256;
const MAX_EVENTS: usize = 16_384;
const MAX_CONTROLS: usize = 262_144;
const MAX_WORK: u64 = 16_777_216;
/// `player_tract_section` rows: a measured area function, its glottis among them, with room to spare.
const MAX_PLAYER_TRACT_SECTIONS: usize = 256;

/// Syntax, model and scheduling refusals retain their owning diagnostics.
#[derive(Debug)]
pub enum ReedPerformanceError {
    /// An observation is diagnostic-only or has inconsistent physical media.
    Observation(ObservationError),
    /// Invalid source record, with a one-based header line (zero for the file).
    Input {
        /// Header line, or zero for whole-file/schedule admission.
        line: usize,
        /// Failed condition.
        what: &'static str,
    },
    /// Material admission retains its original cause and source line.
    Gas {
        /// One-based ambient, segment, field or exterior record line.
        line: usize,
        /// Original species, composition or state refusal.
        source: fs_material::MaterialError,
    },
    /// The source-bound stationary heat/species owner refused publication.
    SteadyGas {
        /// One-based gas_steady header line.
        line: usize,
        /// Original thermal, caloric, phase, balance, work or mean-flow refusal.
        source: fs_material::gas_field::steady::SteadyGasError,
    },
    /// An explicitly named wall pack or its material source refused.
    MaterialSource { line: usize, source: String },
    /// The shared source-bound duct-wall parser or constitutive owner refused.
    MaterialWall(crate::dg_port::input::DgSourceError),
    /// The original terminal transfer or physical receiver refused.
    Outlet(OutletError),
    /// The existing reed, TMM or gas realization refused.
    Model(AcousticRealizeError),
    /// The existing pressure compiler refused.
    Schedule(GestureCompileError),
    /// The existing common renderer refused.
    Render(RenderError),
}
impl core::fmt::Display for ReedPerformanceError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Observation(e) => write!(f, "reed observation: {e}"),
            Self::Input { line, what } => write!(f, "reed input line {line}: {what}"),
            Self::Gas { line, source } => write!(f, "reed gas line {line}: {source}"),
            Self::SteadyGas { line, source } => write!(f, "reed steady gas line {line}: {source}"),
            Self::MaterialSource { line, source } => write!(f, "reed wall material line {line}: {source}"),
            Self::MaterialWall(source) => write!(f, "reed bore wall: {source}"),
            Self::Model(e) => write!(f, "reed model: {e}"),
            Self::Outlet(e) => write!(f, "reed outlet: {e}"),
            Self::Schedule(e) => write!(f, "reed input: {e}"),
            Self::Render(e) => write!(f, "reed render: {e}"),
        }
    }
}
impl std::error::Error for ReedPerformanceError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Observation(source) => Some(source),
            Self::Gas { source, .. } => Some(source),
            Self::SteadyGas { source, .. } => Some(source),
            Self::MaterialWall(source) => Some(source),
            Self::Model(source) => Some(source),
            Self::Outlet(source) => Some(source),
            _ => None,
        }
    }
}
fn bad(line: usize, what: &'static str) -> ReedPerformanceError {
    ReedPerformanceError::Input { line, what }
}
const _: () = assert!(fs_duct::exterior::MAX_ORIFICE_PORTS == 16, "the `open_hole_orifice takes 1..=16 holes` text names the cap: update it with the cap");

/// The observer law applied to a performance's emitted pressure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReedObserverReceipt {
    /// The law, its causal realization and its certificates. The baffled
    /// receiver's propagation delays use `filter.delay_speed_m_s`, so its
    /// delay plus the filter's low-frequency delay is `r / c_0` once. The
    /// legacy proxy applies no propagation delay.
    pub filter: ObserverFilterReceipt,
    /// The law is applied at the receiver's distance from the outlet centre.
    /// This is the largest difference from it over the outlet's Rayleigh
    /// elements [m]. `None` for the legacy proxy.
    pub range_spread_m: Option<f64>,
    /// The legacy proxy applies no propagation delay, so its filter's
    /// low-frequency delay (dispersion plus `filter.latency_s`) is
    /// uncompensated. A consumer placing the proxy's radiated part at its
    /// range must delay it by this much [s]: `filter.receiver_delay_s`, exactly
    /// what the baffled receiver applies, so both total `r / c_0`. Negative
    /// when the filter's delay exceeds the propagation delay at this range.
    /// `None` for the baffled receiver, which applies it itself.
    pub consumer_delay_s: Option<f64>,
    /// The proxy's sample is bore pressure plus radiation (plates and jet at
    /// `listener_m`). The law and its latency act on the radiation only; the
    /// bore pressure has no range and passes unfiltered and undelayed, so no
    /// single delay of the summed stream places both parts. `true` for the
    /// proxy, `false` for the baffled receiver, whose output is all radiated.
    pub internal_part_unpropagated: bool,
}

/// The medium between instrument and listener: the baffled receiver's
/// exterior gas (by default the outlet's own gas), or the ambient for the
/// legacy proxy.
fn observer_medium(
    baffled: Option<([f64; 3], Option<GasState>)>,
    ambient: &GasState,
    outlet: &GasState,
) -> GasState {
    match baffled {
        None => *ambient,
        Some((_, Some(exterior))) => exterior,
        Some((_, None)) => *outlet,
    }
}

/// Nearest and farthest element ranges of a baffled circular outlet of
/// `radius_m`, seen from `position_m`.
fn element_ranges(position_m: [f64; 3], radius_m: f64) -> (f64, f64) {
    let rho = position_m[0].hypot(position_m[1]);
    let z = position_m[2];
    ((rho - radius_m).max(0.0).hypot(z), (rho + radius_m).hypot(z))
}

/// Largest `|element range - centre range|` over a baffled circular outlet of
/// `radius_m`, seen from `position_m`.
fn range_spread(position_m: [f64; 3], radius_m: f64) -> f64 {
    let centre = position_m[0].hypot(position_m[1]).hypot(position_m[2]);
    let (near, far) = element_ranges(position_m, radius_m);
    (far - centre).max(centre - near)
}

/// A baffled receiver delays each element by its range over the receipt's
/// delay speed. At the nearest element that delay must keep the receiver's
/// one-sample minimum after the filter's low-frequency delay is absorbed.
fn admit_receiver_delay(
    observer: &ObserverFilter,
    baffled: Option<([f64; 3], Option<GasState>)>,
    radius_m: f64,
    c0: f64,
) -> Result<(), ReedPerformanceError> {
    let Some((position, _)) = baffled else { return Ok(()) };
    let receipt = observer.receipt();
    let rate = f64::from(receipt.sample_rate_hz);
    let (near, _) = element_ranges(position, radius_m);
    let available_samples = near / c0 * rate;
    let needed_samples = near * receipt.low_frequency_delay_s / receipt.range_m * rate + 1.0;
    check_receiver_delay(receipt.range_m, available_samples, needed_samples, receipt.budget_energy)
        .map_err(ReedPerformanceError::Model)
}

/// The receiver-delay admission itself, on explicit numbers. A 5 cm receiver
/// at 48 kHz under a dispersive law refuses here; the budget sets where the
/// law's dispersion can be certified for each law, gas, clock and range.
fn check_receiver_delay(
    range_m: f64,
    available_samples: f64,
    needed_samples: f64,
    budget_energy: f64,
) -> Result<(), AcousticRealizeError> {
    if available_samples < needed_samples {
        return Err(AcousticRealizeError::ObserverLatency {
            range_m,
            available_samples,
            needed_samples,
            budget_energy,
        });
    }
    Ok(())
}

/// The observer filter for the medium `gas`, as `acoustic_realize` chooses:
/// declared, or by default ISO 9613-1 for a legacy air record inside ISO's
/// window, otherwise Stokes-Kirchhoff.
fn observer_filter(
    declared: Option<&DeclaredObserverLaw>,
    gas: &GasState,
    records: &[GasRecord],
    range_m: f64,
    rate: u32,
) -> Result<ObserverFilter, ReedPerformanceError> {
    crate::air_path::input::observer_filter(declared, gas, records, range_m, rate)
        .map_err(ReedPerformanceError::Model)
}

/// The absorption the listener gas applies over the observer's range up to
/// its band top, read from that gas's own record. A gas without one (a
/// resolved field cell) is unrecorded.
fn observer_omission(
    medium: &GasState,
    records: &[GasRecord],
    range_m: f64,
    band_top_hz: f64,
) -> Result<ObserverOmission, AcousticRealizeError> {
    match records.iter().find(|record| record.state() == medium) {
        Some(record) => omitted_observer_absorption(record, range_m, band_top_hz),
        None => Ok(ObserverOmission::unrecorded(medium, range_m, band_top_hz)),
    }
}

/// Source facts; neither a sourced-material receipt nor a fidelity certificate.
#[derive(Clone, Copy, Debug)]
pub struct ReedPerformanceInfo {
    /// Domain-separated hash of the complete exact input bytes.
    pub input_hash: ContentHash,
    /// Actual solver clock [Hz], independent of the observer's output clock.
    pub sample_rate_hz: u32,
    /// Finite half-open physical window [0, samples).
    pub samples: u64,
    /// Declared PCM scale [Pa]; never a per-part ensemble gain.
    pub full_scale_pa: f64,
    /// Static axial and side-branch records in their authored order.
    pub segments: usize,
    /// Side branches included in the same TMM reflectance.
    pub tone_holes: usize,
    /// Whether the source has nonzero reed mass and invokes massive mechanics.
    pub massive_reed: bool,
    /// Authored pressure commands, excluding the initial held value.
    pub gesture_events: usize,
    /// Compiled sample-addressed controls, including the initial value.
    pub compiled_controls: usize,
}

/// Explicit spatial image of a prescribed material field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GasFieldResolution {
    /// Existing piecewise-constant midpoint cells per authored segment.
    Midpoint(usize),
    /// Shared fourth-order Magnus steps per smooth material/geometry span.
    Continuous(fs_duct::RiccatiSteps),
}

/// Whether the output keeps a baffled outlet observer's common grid latency.
///
/// Every observer on an `n`-point outlet grid emits its pressure
/// [`outlet_pre_arrival_latency`](crate::driving_point::regional::outlet::outlet_pre_arrival_latency)
/// `= n / 4` samples late ([`OutletReceiverInfo::pre_arrival_latency_samples`]).
/// Physical axial and exterior travel delays are source geometry; neither
/// choice removes them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutletLatency {
    /// The original output, sample for sample: the latency stays in it.
    #[default]
    Retain,
    /// Run the same source and controls `latency` samples past the card's
    /// `audio` horizon and drop the first `latency` output samples. The output
    /// keeps the card's length and equals the retained output of a card
    /// `latency` samples longer, from its sample `latency` on.
    Compensate,
}

/// Finite pressure producer retaining the physical solver and schedule together.
///
/// It implements the common pressure interface directly, so decimation and
/// heterogeneous ensembles retain its horizon without extracting an unbounded
/// raw renderer. Admission never advances a sample. A late physics failure
/// inherits the existing renderer's poison-on-failure contract.
pub struct ReedPerformance {
    info: ReedPerformanceInfo,
    renderer: ScheduledRenderer,
    ambient_gas: GasState,
    segment_gases: Vec<GasState>,
    terminal: Option<outlet::TerminalObservation>,
    observation_policy: ObservationPolicy,
    gas_records: Vec<GasRecord>,
    gas_field: Option<(fs_material::gas_field::AxialGasField, GasFieldResolution)>,
    steady_gas: Option<SteadyGasPerformance>,
    bore_wall: Option<DgMaterialWallRecord>,
    observer: ObserverFilter,
    observer_range_spread_m: Option<f64>,
    observer_omission: Result<ObserverOmission, AcousticRealizeError>,
    observer_law_declared: bool,
    /// Leading source samples the output drops ([`OutletLatency::Compensate`]);
    /// zero when the latency is retained.
    outlet_latency_discard: u64,
    /// The card declared `open_hole_interaction tmmi 2 piston` (the baffled-piston mutual impedance).
    open_hole_piston: bool,
}
impl ReedPerformance {
    /// Decode and admit all records before building or advancing the runtime.
    ///
    /// The schedule owns the entire pressure history, so the fixture's extra
    /// attack envelope is disabled. The six reed fields are opening, width,
    /// closing pressure, mass, stiffness and damping ratio. Zero mass/stiffness
    /// retain the owner's quasistatic/derived-stiffness limits. Four optional
    /// trailing fields give a measured lay of a massive reed: stiffness
    /// [N/m^alpha], exponent, onset opening [m] and Hunt-Crossley loss [s/m]; a
    /// six-field row keeps the default slit lay byte for byte. Static tone-hole
    /// openings are explicit fractions; they are never silently clamped here.
    ///
    /// # Errors
    /// Malformed/oversized input, unsupported or unobserved gestures, exhausted
    /// compilation budgets, or the existing physical owner's domain refusal.
    pub fn from_bytes(bytes: &[u8], max_block: usize) -> Result<Self, ReedPerformanceError> {
        Self::from_bytes_with_policy(bytes, max_block, ObservationPolicy::Diagnostic)
    }

    /// Select acceptance explicitly. Legacy listener_m is diagnostic-only;
    /// a baffled receiver retains the SAME flanged feedback and exterior gas.
    pub fn from_bytes_with_policy(
        bytes: &[u8],
        max_block: usize,
        policy: ObservationPolicy,
    ) -> Result<Self, ReedPerformanceError> {
        Self::from_bytes_with_gas_sources(bytes, max_block, policy, None)
    }

    /// Resolve ambient, segment, exterior and optional gas_field declarations
    /// against explicit caller-loaded sources. Original records, including the
    /// field knots, remain available for sidecars. A file-defined field uses
    /// ambient static pressure and conflicts with explicit segment gas records.
    pub fn from_bytes_with_gas_sources(
        bytes: &[u8],
        max_block: usize,
        policy: ObservationPolicy,
        sources: Option<&ThermochemicalSources<'_>>,
    ) -> Result<Self, ReedPerformanceError> {
        Self::from_bytes_with_environment(bytes, max_block, policy, sources, None)
    }

    /// Resolve stationary thermal and acoustic wall cards through the caller's immutable
    /// source loader. The library opens no files; numeric wall conductances
    /// keep their existing grammar and execution path.
    pub fn from_bytes_with_sources(
        bytes: &[u8],
        max_block: usize,
        policy: ObservationPolicy,
        sources: Option<&ThermochemicalSources<'_>>,
        mut load_material: impl FnMut(&str) -> Result<fs_matdb::NormalizedMaterialCardPack, String>,
    ) -> Result<Self, ReedPerformanceError> {
        Self::from_bytes_with_material_environment(
            bytes,
            max_block,
            policy,
            sources,
            None,
            None,
            &mut load_material,
        )
    }

    /// [`Self::from_bytes_with_sources`] with an explicit [`OutletLatency`].
    /// `Retain` is that constructor, sample for sample.
    ///
    /// # Errors
    /// As [`Self::from_bytes_with_sources`]. `Compensate` also refuses without
    /// a baffled outlet, when the mouths do not share one latency, or when the
    /// extended source horizon exceeds the `audio` record's bounds.
    pub fn from_bytes_with_sources_and_outlet_latency(
        bytes: &[u8],
        max_block: usize,
        policy: ObservationPolicy,
        sources: Option<&ThermochemicalSources<'_>>,
        mut load_material: impl FnMut(&str) -> Result<fs_matdb::NormalizedMaterialCardPack, String>,
        outlet_latency: OutletLatency,
    ) -> Result<Self, ReedPerformanceError> {
        Self::from_bytes_with_outlet_latency(
            bytes,
            max_block,
            policy,
            sources,
            None,
            None,
            &mut load_material,
            outlet_latency,
        )
    }

    /// Bind a source-retaining axial temperature/composition field to the same
    /// authored reed, geometry, gestures and physical terminal observation.
    /// This accepts both prescribed fields and converged steady breath fields.
    /// The exact inlet state drives the reed; the same regional duct drives
    /// feedback and the optional baffled microphone, including an explicitly
    /// authored exterior gas. No proxy gain or second acoustic line is added.
    ///
    /// The field must cover the complete authored length at the ambient static
    /// pressure. Explicit per-segment gas records conflict and refuse. The
    /// field remains frozen during this finite performance; mean-flow
    /// acoustics and time-dependent thermal transport are not implied.
    #[allow(clippy::too_many_arguments)]
    pub fn from_bytes_with_gas_field(
        bytes: &[u8],
        max_block: usize,
        policy: ObservationPolicy,
        sources: Option<&ThermochemicalSources<'_>>,
        field: fs_material::gas_field::AxialGasField,
        cells_per_segment: usize,
    ) -> Result<Self, ReedPerformanceError> {
        Self::from_bytes_with_field_resolution(
            bytes,
            max_block,
            policy,
            sources,
            field,
            GasFieldResolution::Midpoint(cells_per_segment),
        )
    }

    /// Select continuous Magnus or midpoint field propagation while retaining
    /// the SAME authored mechanics, pressure schedule, terminal load, and
    /// physical microphone. No observer or acoustic source is rebuilt through
    /// a separate material path. The field remains frozen during the render.
    #[allow(clippy::too_many_arguments)]
    pub fn from_bytes_with_field_resolution(
        bytes: &[u8],
        max_block: usize,
        policy: ObservationPolicy,
        sources: Option<&ThermochemicalSources<'_>>,
        field: fs_material::gas_field::AxialGasField,
        resolution: GasFieldResolution,
    ) -> Result<Self, ReedPerformanceError> {
        Self::from_bytes_with_environment(
            bytes,
            max_block,
            policy,
            sources,
            Some((field, resolution)),
        )
    }

    fn from_bytes_with_environment(
        bytes: &[u8],
        max_block: usize,
        policy: ObservationPolicy,
        sources: Option<&ThermochemicalSources<'_>>,
        gas_field: Option<(fs_material::gas_field::AxialGasField, GasFieldResolution)>,
    ) -> Result<Self, ReedPerformanceError> {
        Self::from_bytes_with_environment_and_reed(
            bytes, max_block, policy, sources, gas_field, None,
        )
    }

    fn from_bytes_with_environment_and_reed(
        bytes: &[u8],
        max_block: usize,
        policy: ObservationPolicy,
        sources: Option<&ThermochemicalSources<'_>>,
        gas_field: Option<(fs_material::gas_field::AxialGasField, GasFieldResolution)>,
        source_reed: Option<BeatingReed>,
    ) -> Result<Self, ReedPerformanceError> {
        Self::from_bytes_with_material_environment(
            bytes,
            max_block,
            policy,
            sources,
            gas_field,
            source_reed,
            &mut |_| {
                Err("material walls require an explicit material-card loader".into())
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_bytes_with_material_environment(
        bytes: &[u8],
        max_block: usize,
        policy: ObservationPolicy,
        sources: Option<&ThermochemicalSources<'_>>,
        gas_field: Option<(fs_material::gas_field::AxialGasField, GasFieldResolution)>,
        source_reed: Option<BeatingReed>,
        load_material: &mut dyn FnMut(&str) -> Result<fs_matdb::NormalizedMaterialCardPack, String>,
    ) -> Result<Self, ReedPerformanceError> {
        Self::from_bytes_with_outlet_latency(
            bytes,
            max_block,
            policy,
            sources,
            gas_field,
            source_reed,
            load_material,
            OutletLatency::Retain,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_bytes_with_outlet_latency(
        bytes: &[u8],
        max_block: usize,
        policy: ObservationPolicy,
        sources: Option<&ThermochemicalSources<'_>>,
        mut gas_field: Option<(fs_material::gas_field::AxialGasField, GasFieldResolution)>,
        source_reed: Option<BeatingReed>,
        load_material: &mut dyn FnMut(&str) -> Result<fs_matdb::NormalizedMaterialCardPack, String>,
        outlet_latency: OutletLatency,
    ) -> Result<Self, ReedPerformanceError> {
        if bytes.len() > MAX_REED_PERFORMANCE_BYTES || !(1..=65_536).contains(&max_block) {
            return Err(bad(
                0,
                "source exceeds 1 MiB or callback capacity is outside 1..=65536",
            ));
        }
        let text = std::str::from_utf8(bytes).map_err(|_| bad(0, "source must be UTF-8"))?;
        let (header, schedule_text) = text.split_once("\nschedule\n").ok_or_else(|| {
            bad(
                0,
                "expected an LF-delimited schedule record and canonical gesture bytes",
            )
        })?;
        let is_v2 = header.lines().next() == Some(REED_PERFORMANCE_SCHEMA_V2);
        let lowered_header = if is_v2 {
            Some(named::lower_v2_header(header)?)
        } else {
            None
        };
        let active_header = lowered_header.as_deref().unwrap_or(header);
        let mut r = Reader {
            lines: active_header.lines(),
            line: 0,
        };
        r.row(REED_PERFORMANCE_SCHEMA)?.finish()?;
        let mut row = r.row("audio")?;
        let rate: u32 = row.parse()?;
        let samples: u64 = row.parse()?;
        let full_scale_pa = row.positive()?;
        row.finish()?;
        if !(1..=192_000).contains(&rate)
            || samples == 0
            || samples > 28_800_000
            || samples > u64::from(rate) * 600
        {
            return Err(bad(
                r.line,
                "audio requires a rate in 1..=192000 and at most 600 seconds/28800000 positive samples",
            ));
        }
        let mut row = r.row("ambient")?;
        let mut gas_records = Vec::new();
        let air = row.gas_with_sources(None, sources, &mut gas_records)?;
        row.finish()?;
        if gas_field
            .as_ref()
            .is_some_and(|(field, _)| field.static_pressure_pa() != air.pressure)
        {
            return Err(bad(
                r.line,
                "axial gas field must have the authored ambient static pressure",
            ));
        }
        let mut row = r.row("reed")?;
        let reed = if row.words.clone().next() == Some("source") {
            row.word()?;
            let reed = source_reed.ok_or_else(|| {
                bad(row.line, "reed source requires an admitted BeatingReedSource")
            })?;
            if reed.mass_kg <= 0.0 || reed.stiffness_n_m <= 0.0
                || reed.blowing_pressure_pa != 0.0 || reed.attack_s != 0.0
            {
                return Err(bad(row.line,
                    "source reed requires positive mass/stiffness and schedule-owned pressure/attack"));
            }
            reed
        } else {
            if source_reed.is_some() {
                return Err(bad(row.line,
                    "an admitted reed source requires reed source instead of numeric mechanics"));
            }
            BeatingReed {
                rest_opening_m: row.positive()?,
                width_m: row.positive()?,
                closing_pressure_pa: row.positive()?,
                mass_kg: row.scalar()?,
                stiffness_n_m: row.scalar()?,
                damping_ratio: row.scalar()?,
                blowing_pressure_pa: 0.0,
                attack_s: 0.0,
            }
        };
        // Optional measured lay: stiffness [N/m^alpha], exponent, onset opening [m]
        // and Hunt-Crossley loss [s/m]; absent, the default slit lay applies.
        let lay = if row.more() {
            Some(ReedLay {
                stiffness: row.positive()?,
                alpha: row.scalar()?,
                onset_m: row.scalar()?,
                loss_s_per_m: row.scalar()?,
            })
        } else {
            None
        };
        row.finish()?;
        if !crate::reed_bore::reed_parameters_valid(reed) {
            return Err(bad(
                r.line,
                "reed mass, stiffness and damping must be finite and nonnegative",
            ));
        }
        if let Some(lay) = lay {
            if reed.mass_kg <= 0.0 {
                return Err(bad(r.line, "a measured lay needs a massive reed"));
            }
            if lay.alpha < 1.0 || lay.loss_s_per_m < 0.0 {
                return Err(bad(
                    r.line,
                    "lay exponent must be at least 1 and its loss nonnegative",
                ));
            }
            if lay.onset_m < 0.0 || lay.onset_m >= reed.rest_opening_m {
                return Err(bad(
                    r.line,
                    "lay onset must lie between zero and the reed's rest opening",
                ));
            }
        }
        let slit_length_m = if r.lines.clone().next()
            .and_then(|line| line.split_ascii_whitespace().next()) == Some("slit_length") {
            let mut row = r.row("slit_length")?;
            let length = row.positive()?;
            row.finish()?;
            Some(length)
        } else { None };
        // `staple_recovery C_P S_C_M2`, right after `slit_length` (or right after the reed row on a card without one): the
        // double reed's staple pressure recovery (Almeida, Vergez and Caussé 2007 eqs. 14-17). It acts on the slit law
        // if the card has `slit_length`, and on the inviscid Bernoulli law otherwise.
        let staple_recovery = if r.lines.clone().next()
            .and_then(|line| line.split_ascii_whitespace().next()) == Some("staple_recovery") {
            let mut row = r.row("staple_recovery")?;
            let line = row.line;
            let c_p = row.scalar()?;
            let constriction_area_m2 = row.positive()?;
            row.finish()?;
            if reed.mass_kg <= 0.0 {
                return Err(bad(line, "staple_recovery requires a massive reed"));
            }
            Some(crate::bernoulli_aperture::viscous::StapleRecovery::new(c_p, constriction_area_m2)
                .map_err(|_| bad(line, "staple_recovery needs C_P in [0, 1] and a positive constriction area in m^2"))?)
        } else { None };
        // `contraction C_C`, right after `staple_recovery` (or `slit_length`, or the reed row): the reed jet's vena contracta,
        // on the inviscid law only. No default; the caller names the value and its source.
        let jet_contraction = if r.lines.clone().next()
            .and_then(|line| line.split_ascii_whitespace().next()) == Some("contraction") {
            let mut row = r.row("contraction")?;
            let line = row.line;
            let contraction = row.scalar()?;
            row.finish()?;
            if reed.mass_kg <= 0.0 {
                return Err(bad(line, "contraction requires a massive reed"));
            }
            if slit_length_m.is_some() {
                return Err(bad(line, "contraction is defined on the inviscid reed law only, not with slit_length"));
            }
            if !(contraction > 0.0 && contraction <= 1.0) {
                return Err(bad(line, "contraction needs a coefficient C_c in (0, 1]"));
            }
            Some(contraction)
        } else { None };
        // `closure_stop on|off`, right after `contraction` (or `staple_recovery`, `slit_length`, the reed row): the reed step's
        // rigid closure stop at zero opening. `on` is the default; `off` is an A/B selection and carries no value.
        let closure_stop = if r.lines.clone().next()
            .and_then(|line| line.split_ascii_whitespace().next()) == Some("closure_stop") {
            let mut row = r.row("closure_stop")?;
            let line = row.line;
            let word = row.word()?;
            row.finish()?;
            if reed.mass_kg <= 0.0 {
                return Err(bad(line, "closure_stop requires a massive reed"));
            }
            match word {
                "on" => true,
                "off" => false,
                _ => return Err(bad(line, "closure_stop takes on or off")),
            }
        } else { true };
        // `residual_flow AREA_M2`, right after `closure_stop` (or `contraction`, `staple_recovery`, `slit_length`, the reed row):
        // the effective area of the channels between the blades that stay open on the lay, on the inviscid law without a staple
        // recovery. No default; the caller names the area and its source.
        let residual_flow_area_m2 = if r.lines.clone().next()
            .and_then(|line| line.split_ascii_whitespace().next()) == Some("residual_flow") {
            let mut row = r.row("residual_flow")?;
            let line = row.line;
            let area = row.scalar()?;
            row.finish()?;
            if reed.mass_kg <= 0.0 {
                return Err(bad(line, "residual_flow requires a massive reed"));
            }
            if slit_length_m.is_some() {
                return Err(bad(line, "residual_flow is defined on the inviscid reed law only, not with slit_length"));
            }
            if staple_recovery.is_some() {
                return Err(bad(line, "residual_flow is not defined with staple_recovery"));
            }
            if !(area.is_finite() && area > 0.0) {
                return Err(bad(line, "residual_flow needs a finite positive area in m^2"));
            }
            Some(area)
        } else { None };
        let tongue_contact = if r.lines.clone().next()
            .and_then(|line| line.split_ascii_whitespace().next()) == Some("tongue_contact") {
            let mut row = r.row("tongue_contact")?;
            if source_reed.is_some() {
                return Err(bad(row.line,
                    "source reed tongue_contact requires a source-projected contact map"));
            }
            let area_m2 = row.positive()?;
            let effective_area_m2 = row.positive()?;
            let force_n = row.positive()?;
            let release_start_s = row.scalar()?;
            let release_s = row.positive()?;
            row.finish()?;
            if reed.mass_kg <= 0.0 {
                return Err(bad(r.line, "tongue_contact requires a massive reed"));
            }
            Some(TongueContactInput::new(area_m2, effective_area_m2, force_n, release_start_s, release_s)
                .map_err(|what| bad(r.line, what))?)
        } else {
            None
        };
        let observation =
            outlet::ObservationInput::read_with_gas_sources(&mut r, sources, &mut gas_records)?;
        observation.validate_policy(policy)?;
        let declared_law = if r.lines.clone().next()
            .and_then(|line| line.split_ascii_whitespace().next()) == Some("observer_law") {
            let mut row = r.row("observer_law")?;
            let law = DeclaredObserverLaw::parse(&row.words.by_ref().collect::<Vec<_>>())
                .map_err(|what| bad(row.line, what))?;
            row.finish()?;
            Some(law)
        } else {
            None
        };
        let observer_range_m = observation.range_m();
        let baffled = observation.baffled();
        let mut row = r.row("termination")?;
        let termination = match row.word()? {
            "closed" => Termination::Closed,
            "ideal-open" => Termination::IdealOpen,
            "unflanged" => Termination::UnflangedOpen,
            "flanged" => Termination::FlangedOpen,
            _ => return Err(bad(r.line, "unsupported static duct termination")),
        };
        row.finish()?;
        observation.validate_termination(termination, r.line)?;
        let mut row = r.row("segments")?;
        let count = row.count(MAX_SEGMENTS)?;
        row.finish()?;
        if count == 0 {
            return Err(bad(r.line, "at least one axial segment is required"));
        }
        let mut segments = Vec::with_capacity(count);
        let mut segment_gases = Vec::with_capacity(count);
        let mut explicit_segment_gas = false;
        let mut holes = 0;
        for _ in 0..count {
            let mut row = r.next()?;
            let segment = match row.word()? {
                "cylinder" => Segment::Cylinder {
                    radius: row.positive()?,
                    length: row.positive()?,
                },
                "cone" => Segment::Cone {
                    inlet_radius: row.positive()?,
                    outlet_radius: row.positive()?,
                    length: row.positive()?,
                },
                "profile" => row.profile_segment()?,
                "hole" => {
                    let hole_radius = row.positive()?;
                    let chimney_height = row.positive()?;
                    let bore_radius = row.positive()?;
                    let sigma = row.scalar()?;
                    if hole_radius >= bore_radius || !(0.0..=1.0).contains(&sigma) {
                        return Err(bad(
                            r.line,
                            "hole radius must be below bore radius and opening must be in [0,1]",
                        ));
                    }
                    holes += 1;
                    let state = if sigma == 0.0 {
                        HoleState::Closed
                    } else if sigma == 1.0 {
                        HoleState::Open
                    } else {
                        HoleState::Vent(sigma)
                    };
                    Segment::ToneHole {
                        hole_radius,
                        chimney_height,
                        bore_radius,
                        state,
                    }
                }
                _ => return Err(bad(r.line, "expected cylinder, cone, profile or hole geometry")),
            };
            let gas = match row.words.next() {
                None => air,
                Some("gas") => {
                    if gas_field.is_some() {
                        return Err(bad(
                            row.line,
                            "explicit segment gas conflicts with the complete axial gas field",
                        ));
                    }
                    explicit_segment_gas = true;
                    row.gas_with_sources(Some(air.pressure), sources, &mut gas_records)?
                }
                Some(_) => {
                    return Err(bad(
                        row.line,
                        "expected an optional gas record after geometry",
                    ));
                }
            };
            if gas.pressure != air.pressure {
                return Err(bad(
                    row.line,
                    "regional duct gas must have the ambient static pressure; mean flow is not modeled",
                ));
            }
            row.finish()?;
            segments.push(segment);
            segment_gases.push(gas);
        }
        if matches!(segments.first(), Some(Segment::ToneHole { .. }))
            || matches!(segments.last(), Some(Segment::ToneHole { .. }))
        {
            return Err(bad(
                r.line,
                "the inlet and termination must have explicit axial segments",
            ));
        }
        let mut steady_gas = None;
        let field_kind = r
            .lines
            .clone()
            .next()
            .and_then(|line| line.split_ascii_whitespace().next());
        if matches!(field_kind, Some("gas_field" | "gas_steady")) {
            if gas_field.is_some() {
                return Err(bad(
                    r.line + 1,
                    "file gas field conflicts with the injected axial gas field",
                ));
            }
            if explicit_segment_gas {
                return Err(bad(
                    r.line + 1,
                    "file gas field conflicts with explicit segment gas records",
                ));
            }
            if field_kind == Some("gas_steady") {
                let (generated, resolution) = field_input::steady::read(
                    &mut r,
                    sources,
                    air.pressure,
                    &segments,
                    &mut gas_records,
                    load_material,
                )?;
                gas_field = Some((generated.solution().field().clone(), resolution));
                steady_gas = Some(generated);
            } else {
                gas_field = Some(field_input::read(
                    &mut r,
                    sources,
                    air.pressure,
                    &mut gas_records,
                )?);
            }
        }
        let bore_wall = if r.lines.clone().next()
            .and_then(|line| line.split_ascii_whitespace().next()) == Some("bore_wall") {
            let mut row = r.row("bore_wall")?;
            let input = DgMaterialWallInput::read(row.line, &mut row.words)
                .map_err(ReedPerformanceError::MaterialWall)?;
            row.finish()?;
            match input {
                Some(input) => {
                    let pack = load_material(input.path()).map_err(|source|
                        ReedPerformanceError::MaterialSource { line: input.line(), source })?;
                    Some(input.resolve(std::sync::Arc::new(pack), &fs_exec::CancelGate::new_clock_free())
                        .map_err(ReedPerformanceError::MaterialWall)?)
                }
                None => None,
            }
        } else { None };
        let molecular = if r.lines.clone().next()
            .and_then(|line| line.split_ascii_whitespace().next()) == Some("molecular") {
            if bore_wall.is_some() {
                return Err(bad(r.line + 1,
                    "a molecular bore retains its molecular_wall law and cannot also select bore_wall"));
            }
            if explicit_segment_gas {
                return Err(bad(r.line + 1,
                    "molecular bore propagation requires homogeneous ambient species or a continuous field, no segment gas"));
            }
            if matches!(&gas_field, Some((_, GasFieldResolution::Midpoint(_)))) {
                return Err(bad(r.line + 1,
                    "molecular gas fields require explicit continuous spatial resolution, not midpoint cells"));
            }
            Some(molecular_input::read(
                &mut r, &gas_records[0], gas_field.as_ref().map(|(field, _)| field),
            )?)
        } else { None };
        let open_hole_interaction = if r.lines.clone().next()
            .and_then(|line| line.split_ascii_whitespace().next()) == Some("open_hole_interaction") {
            let mut row = r.row("open_hole_interaction")?;
            let line = row.line;
            if row.word()? != "tmmi" {
                return Err(bad(line, "open_hole_interaction names its law: `open_hole_interaction tmmi EPSILON`"));
            }
            let epsilon = row.positive()?;
            let piston = if row.more() {
                if row.word()? != "piston" {
                    return Err(bad(line, "open_hole_interaction names its mutual form: `open_hole_interaction tmmi 2 piston`"));
                }
                true
            } else { false };
            row.finish()?;
            if !matches!(&gas_field, Some((_, GasFieldResolution::Continuous(_)))) || molecular.is_some() {
                return Err(bad(line,
                    "open_hole_interaction needs a continuous gas_field binding and no molecular bore"));
            }
            let interaction = fs_duct::OpenHoleInteraction::new(epsilon).map_err(|_| bad(line,
                "open_hole_interaction needs a positive finite radiation-space factor"))?;
            Some(if piston {
                interaction.with_piston().map_err(|_| bad(line,
                    "open_hole_interaction piston is the half-space form: it needs EPSILON 2"))?
            } else { interaction })
        } else { None };
        let printed_hole_lengths = if r.lines.clone().next()
            .and_then(|line| line.split_ascii_whitespace().next()) == Some("tonehole_lengths") {
            let mut row = r.row("tonehole_lengths")?;
            let line = row.line;
            if row.word()? != "lefebvre-scavone-2012" {
                return Err(bad(line, "tonehole_lengths names its set: `tonehole_lengths lefebvre-scavone-2012`"));
            }
            row.finish()?;
            if !matches!(&gas_field, Some((_, GasFieldResolution::Continuous(_)))) || molecular.is_some() {
                return Err(bad(line,
                    "tonehole_lengths needs a continuous gas_field binding and no molecular bore"));
            }
            true
        } else { false };
        // `constriction_noise SEED DUCT_RADIUS_M`: the brass lip row's duct-constriction noise (Oldham and Ukpoho's printed law)
        // on the reed channel; both fields required, no default, once only, after the hole rows.
        let constriction_noise = if r.lines.clone().next()
            .and_then(|line| line.split_ascii_whitespace().next()) == Some("constriction_noise") {
            let mut row = r.row("constriction_noise")?;
            let line = row.line;
            let seed: u64 = row.parse()?;
            let duct_radius_m = row.positive()?;
            row.finish()?;
            let card = crate::turbulence_noise::ConstrictionNoiseCard { seed, duct_radius_m };
            card.validate().map_err(|what| bad(line, what))?;
            Some(card)
        } else { None };
        // `open_hole_orifice N`: the coupled orifice law on the first N open holes (1 = the first-hole shunt alone).
        let open_hole_orifice = if r.lines.clone().next()
            .and_then(|line| line.split_ascii_whitespace().next()) == Some("open_hole_orifice") {
            let mut row = r.row("open_hole_orifice")?;
            let line = row.line;
            let ports = row.count(fs_duct::exterior::MAX_ORIFICE_PORTS)?;
            row.finish()?;
            if ports == 0 {
                return Err(bad(line, "open_hole_orifice takes 1..=16 holes"));
            }
            if ports > 1 && (molecular.is_some()
                || matches!(&gas_field, Some((_, GasFieldResolution::Midpoint(_))))) {
                return Err(bad(line,
                    "open_hole_orifice above 1 needs a constant-medium bore or `gas_field continuous`: a molecular bore and a midpoint gas_field refuse"));
            }
            ports
        } else { 1 };
        // `line_ladder TAIL_TOL MAX_TAPS`: the convergence ladder of the characteristic line (default: tail energy 1e-10, ceiling 65536 taps; the peak-shift tolerance stays at its default). Both fields required, no default,
        // once only, after the hole rows and before `compile_limits`; the ceiling a power of two in [256, 131072] (this row's own bound, checked at the parse below).
        let line_ladder = if r.lines.clone().next()
            .and_then(|line| line.split_ascii_whitespace().next()) == Some("line_ladder") {
            let mut row = r.row("line_ladder")?;
            let line = row.line;
            let tail_tol = row.positive()?;
            let max_taps: usize = row.parse()?;
            row.finish()?;
            if molecular.is_some() {
                return Err(bad(line, "line_ladder applies to a regional bore, not a molecular one"));
            }
            if !(tail_tol.is_finite() && tail_tol < 1.0) {
                return Err(bad(line, "line_ladder needs a finite tail-energy tolerance below 1"));
            }
            if !(256..=131_072).contains(&max_taps) || !max_taps.is_power_of_two() {
                return Err(bad(line, "line_ladder needs a tap ceiling that is a power of two in [256, 131072]"));
            }
            Some(crate::driving_point::LineLadder { tail_tol, max_taps, ..crate::driving_point::LineLadder::default() })
        } else { None };
        // `player_tract mouth TAU_S` or `player_tract lung`, its `player_tract_section` rows, an optional `player_tract_wall`
        // and an optional `player_airway`: the player's tract upstream of the reed (module doc). Once only, after `line_ladder`
        // and before `compile_limits`; the chain is built here, so a malformed tract refuses at the parse.
        let player_tract = if r.lines.clone().next()
            .and_then(|line| line.split_ascii_whitespace().next()) == Some("player_tract") {
            use crate::render::player_tract::TractPressure;
            use crate::upstream_airway::WEIBEL_SAAB_2021_TABLE_1_B_MM;
            let mut row = r.row("player_tract")?;
            let line = row.line;
            let pressure = match row.word()? {
                "mouth" => TractPressure::Mouth { tau_s: row.positive()? },
                "lung" => TractPressure::Lung,
                _ => return Err(bad(line, "player_tract takes `mouth TAU_S` or `lung`")),
            };
            row.finish()?;
            // The numbers are admitted by `PlayerTractInput`, once for every route that carries the block.
            let mut input = PlayerTractInput::new(pressure);
            while r.lines.clone().next()
                .and_then(|line| line.split_ascii_whitespace().next()) == Some("player_tract_section") {
                let mut row = r.row("player_tract_section")?;
                let section_line = row.line;
                let length_m = row.positive()?;
                let area_m2 = row.positive()?;
                row.finish()?;
                input.push_section(length_m, area_m2).map_err(|what| bad(section_line, what))?;
            }
            input.require_sections().map_err(|what| bad(line, what))?;
            if r.lines.clone().next()
                .and_then(|line| line.split_ascii_whitespace().next()) == Some("player_tract_wall") {
                let mut row = r.row("player_tract_wall")?;
                let wall_line = row.line;
                let pin = fs_phs::WallPin {
                    surface_density: row.positive()?,
                    stiffness_per_area: row.scalar()?,
                    resistance: row.scalar()?,
                };
                row.finish()?;
                input.set_wall(pin).map_err(|what| bad(wall_line, what))?;
            }
            if r.lines.clone().next()
                .and_then(|line| line.split_ascii_whitespace().next()) == Some("player_airway") {
                let mut row = r.row("player_airway")?;
                let airway_line = row.line;
                if row.word()? != "weibel-1963" || row.word()? != "saab-2021-table-1-B" {
                    return Err(bad(airway_line, "player_airway takes `weibel-1963 saab-2021-table-1-B GENERATIONS`"));
                }
                let generations = row.count(WEIBEL_SAAB_2021_TABLE_1_B_MM.len())?;
                row.finish()?;
                input.set_generations(generations).map_err(|what| bad(airway_line, what))?;
            }
            Some(input.chain().map_err(|what| bad(line, what))?)
        } else { None };
        let mut row = r.row("compile_limits")?;
        let max_work: u64 = row.parse()?;
        let max_controls = row.count(MAX_CONTROLS)?;
        row.finish()?;
        if max_work > MAX_WORK {
            return Err(bad(r.line, "compilation exceeds 16777216 source visits"));
        }
        if r.lines.next().is_some() {
            return Err(bad(r.line + 1, "unexpected trailing header record"));
        }
        let schedule = decode_schedule(schedule_text)?;
        let [track] = schedule.tracks() else {
            return Err(bad(0, "exactly one pressure track is required"));
        };
        if fs_scenario::gesture::path::legacy_member(&track.target, "blowing_pressure") != Some(0)
            || schedule.control_rate_hz == 0
            || schedule.control_rate_hz > rate
        {
            return Err(bad(
                0,
                "only blowing pressure is supported, at a control rate no greater than mechanics",
            ));
        }
        // Controls for a source horizon: the card's `audio` samples, or those
        // plus the outlet latency (`OutletLatency::Compensate`), exactly as a
        // card that much longer compiles them.
        let compile_controls = |horizon: u64| -> Result<_, ReedPerformanceError> {
            let last_tick = (horizon - 1) * u64::from(schedule.control_rate_hz) / u64::from(rate);
            // One track emits at most one control per tick. Bound the compiler
            // before it can allocate, including long constant-valued schedules.
            if last_tick >= MAX_CONTROLS as u64 {
                return Err(bad(
                    0,
                    "pressure compilation exceeds the 262144 control-tick budget",
                ));
            }
            let last_time = last_tick as f64 / f64::from(schedule.control_rate_hz);
            if track.events.iter().any(|event| event.time_s > last_time) {
                return Err(bad(
                    0,
                    "an authored pressure command starts after the last observed control tick",
                ));
            }
            let mut controls = compile_pressure_gestures(
                &schedule,
                &[PressureGestureBinding {
                    track: track.id.clone(),
                    voice: 0,
                }],
                rate,
                horizon,
                max_work,
            )
            .map_err(ReedPerformanceError::Schedule)?;
            if let Some(tongue) = tongue_contact {
                if tongue.release_start_s > last_time {
                    return Err(bad(
                        0,
                        "tongue_contact release starts after the last observed control tick",
                    ));
                }
                tongue.append_controls(
                    &mut controls,
                    &schedule,
                    &track.id,
                    reed,
                    rate,
                    last_tick,
                )?;
            }
            if controls.len() > max_controls {
                return Err(bad(
                    0,
                    "compiled pressure controls exceed the declared storage budget",
                ));
            }
            Ok(controls)
        };
        // The card's own horizon always compiles first, so a compensated
        // render refuses every gesture the card itself does not observe.
        let mut controls = compile_controls(samples)?;
        let hash_domain_tag = if is_v2 {
            "org.frankensim.fs-couple.reed-performance.v2"
        } else {
            "org.frankensim.fs-couple.reed-performance.v1"
        };
        let mut info = ReedPerformanceInfo {
            input_hash: hash_domain(hash_domain_tag, bytes),
            sample_rate_hz: rate,
            samples,
            full_scale_pa,
            segments: count,
            tone_holes: holes,
            massive_reed: reed.mass_kg > 0.0,
            gesture_events: track.events.len(),
            compiled_controls: controls.len(),
        };
        let duct = Duct { segments };
        let outlet_radius_m = duct.segments.last().map_or(0.0, Segment::outlet_radius);
        let band_top_hz = observer_band_top_hz(observation.declared_band_hz(), rate);
        let wall = bore_wall.as_ref().map_or(fs_duct::WallModel::Rigid,
            |record| fs_duct::WallModel::Law(record.wall()));
        let (voice, terminal, observer, observer_omission) = if let Some(molecular) = molecular {
            let outlet_gas = match &gas_field {
                Some((field, _)) => *field.state_at(field.length_m())
                    .map_err(|source| ReedPerformanceError::Gas { line: 0, source })?.state(),
                None => air,
            };
            let medium = observer_medium(baffled, &air, &outlet_gas);
            let exterior_gas = baffled.and_then(|(_, exterior)| exterior).unwrap_or(outlet_gas);
            let observer =
                observer_filter(declared_law.as_ref(), &medium, &gas_records, observer_range_m, rate)?;
            admit_receiver_delay(&observer, baffled, outlet_radius_m, medium.sound_speed)?;
            let omission = observer_omission(&medium, &gas_records, observer_range_m, band_top_hz);
            let point = match &gas_field {
                Some((field, GasFieldResolution::Continuous(steps))) => {
                    let point = molecular.bind_field(&duct, field, *steps, exterior_gas)?;
                    // Read-only metadata uses the same authored-segment inlet
                    // samples as the continuous equilibrium field route. The
                    // actual molecular operator keeps its local quadrature.
                    let mut position = 0.0;
                    segment_gases = duct.segments.iter().map(|segment| {
                        let sample = field.state_at(position)
                            .map_err(|source| ReedPerformanceError::Gas { line: 0, source })?;
                        position += segment.axial_length();
                        Ok(*sample.state())
                    }).collect::<Result<_, ReedPerformanceError>>()?;
                    point
                }
                None => molecular.bind(&duct, exterior_gas)?,
                Some((_, GasFieldResolution::Midpoint(_))) => {
                    unreachable!("molecular field resolution admitted before compilation")
                }
            };
            let (voice, terminal) = observation.build_molecular(
                point, reed, termination, rate, samples as usize,
                observer.receipt().delay_speed_m_s.unwrap_or(medium.sound_speed),
                declared_law.as_ref(), &gas_records,
            )?;
            (voice, terminal, observer, omission)
        } else if let Some((field, resolution)) = &gas_field {
            use crate::driving_point::regional::{RegionalDuct, field::GasFieldDuctError};
            let regional = match resolution {
                GasFieldResolution::Midpoint(cells) => {
                    RegionalDuct::from_gas_field(&duct, field, *cells)
                }
                GasFieldResolution::Continuous(steps) => {
                    RegionalDuct::from_continuous_gas_field(&duct, field, *steps)
                }
            }
            .map_err(|error| match error {
                GasFieldDuctError::Material(source) => {
                    ReedPerformanceError::Gas { line: 0, source }
                }
                GasFieldDuctError::Duct(source) => {
                    ReedPerformanceError::Model(AcousticRealizeError::Duct(source))
                }
            })?;
            let regional = match open_hole_interaction {
                Some(interaction) => regional.with_open_hole_interaction(interaction)
                    .map_err(|source| ReedPerformanceError::Model(AcousticRealizeError::Duct(source)))?,
                None => regional,
            };
            let regional = match line_ladder {
                Some(ladder) => regional.with_line_ladder(ladder),
                None => regional,
            };
            let regional = if printed_hole_lengths {
                regional.with_printed_hole_lengths()
                    .map_err(|source| ReedPerformanceError::Model(AcousticRealizeError::Duct(source)))?
            } else {
                regional
            };
            let regional = regional.with_open_hole_orifice_ports(open_hole_orifice)
                .map_err(|source| ReedPerformanceError::Model(AcousticRealizeError::Duct(source)))?;
            segment_gases = regional.segment_gases().to_vec();
            let medium = observer_medium(baffled, &air, regional.outlet_gas());
            let observer =
                observer_filter(declared_law.as_ref(), &medium, &gas_records, observer_range_m, rate)?;
            admit_receiver_delay(&observer, baffled, outlet_radius_m, medium.sound_speed)?;
            let omission = observer_omission(&medium, &gas_records, observer_range_m, band_top_hz);
            let (voice, terminal) = observation.build_regional(
                &duct,
                regional,
                reed,
                termination,
                rate,
                samples as usize,
                observer.receipt().delay_speed_m_s.unwrap_or(medium.sound_speed),
                declared_law.as_ref(), &gas_records, wall,
            )?;
            (voice, terminal, observer, omission)
        } else {
            let outlet_gas = *segment_gases.last().expect("at least one admitted segment");
            let medium = observer_medium(baffled, &air, &outlet_gas);
            let observer =
                observer_filter(declared_law.as_ref(), &medium, &gas_records, observer_range_m, rate)?;
            admit_receiver_delay(&observer, baffled, outlet_radius_m, medium.sound_speed)?;
            let omission = observer_omission(&medium, &gas_records, observer_range_m, band_top_hz);
            let (voice, terminal) = observation.build(
                &duct,
                &segment_gases,
                reed,
                termination,
                rate,
                samples as usize,
                observer.receipt().delay_speed_m_s.unwrap_or(medium.sound_speed),
                declared_law.as_ref(), &gas_records, open_hole_orifice, wall,
            )?;
            (voice, terminal, observer, omission)
        };
        let observer_range_spread_m =
            baffled.map(|(position, _)| range_spread(position, outlet_radius_m));
        let mut voice = voice;
        if let Some(lay) = lay {
            voice.set_lay(lay).map_err(ReedPerformanceError::Model)?;
        }
        if let Some(length_m) = slit_length_m {
            voice.set_viscous_slit_length(length_m).map_err(ReedPerformanceError::Model)?;
        }
        // The contraction first: the staple law's domain is taken on the jet area.
        if let Some(contraction) = jet_contraction {
            voice.set_jet_contraction(contraction).map_err(ReedPerformanceError::Model)?;
        }
        if let Some(recovery) = staple_recovery {
            voice.set_staple_recovery(recovery).map_err(ReedPerformanceError::Model)?;
        }
        if !closure_stop {
            voice.set_closure_stop(false).map_err(ReedPerformanceError::Model)?;
        }
        // After the contraction: the residual area is checked against the rest jet area `C_c w h0`.
        if let Some(area_m2) = residual_flow_area_m2 {
            voice.set_residual_flow_area(area_m2).map_err(ReedPerformanceError::Model)?;
        }
        if let Some(card) = constriction_noise {
            voice.set_constriction_noise(card).map_err(ReedPerformanceError::Model)?;
        }
        if let Some((chain, pressure)) = &player_tract {
            voice
                .set_player_tract(chain, *pressure, rate, &crate::upstream_airway::airway_ladder())
                .map_err(ReedPerformanceError::Model)?;
        }
        // The outlet builds use `samples` only to bound the round-trip delay,
        // so a card `latency` samples longer builds the same voice and grid.
        let outlet_latency_discard = match (outlet_latency, &terminal) {
            (OutletLatency::Retain, _) => 0,
            (OutletLatency::Compensate, None) => {
                return Err(bad(
                    0,
                    "outlet latency compensation requires a baffled_outlet observer",
                ));
            }
            (OutletLatency::Compensate, Some(terminal)) => {
                terminal.pre_arrival_latency_samples().ok_or_else(|| {
                    bad(0, "outlet latency compensation requires one latency on every mouth's grid")
                })? as u64
            }
        };
        let horizon = samples + outlet_latency_discard;
        if outlet_latency_discard > 0 {
            if horizon > 28_800_000 || horizon > u64::from(rate) * 600 {
                return Err(bad(
                    0,
                    "the latency-compensated source horizon exceeds the audio record's 600 seconds/28800000 samples",
                ));
            }
            controls = compile_controls(horizon)?;
            info.compiled_controls = controls.len();
        }
        let context = RenderContext::new(vec![RenderVoice::ReedBore(voice)], max_block);
        let renderer = ScheduledRenderer::new(context, controls, max_controls)
            .map_err(ReedPerformanceError::Render)?;
        renderer
            .validate_sample_rate(rate)
            .map_err(ReedPerformanceError::Render)?;
        renderer
            .validate_sample_count(horizon)
            .map_err(ReedPerformanceError::Render)?;
        Ok(Self {
            info,
            renderer,
            ambient_gas: air,
            segment_gases,
            terminal,
            observation_policy: policy,
            gas_records,
            gas_field,
            steady_gas,
            bore_wall,
            observer,
            observer_range_spread_m,
            observer_omission,
            observer_law_declared: declared_law.is_some(),
            outlet_latency_discard,
            open_hole_piston: open_hole_interaction.is_some_and(|interaction| interaction.is_piston()),
        })
    }

    /// Original source facts, unchanged by output-clock conversion.
    #[must_use]
    pub const fn info(&self) -> ReedPerformanceInfo {
        self.info
    }
    /// Admission scope; diagnostic output must not be used as acceptance audio.
    pub const fn observation_policy(&self) -> ObservationPolicy {
        self.observation_policy
    }
    /// The observer absorption law applied to the emitted pressure.
    #[must_use]
    pub const fn observer(&self) -> ReedObserverReceipt {
        let filter = *self.observer.receipt();
        ReedObserverReceipt {
            filter,
            range_spread_m: self.observer_range_spread_m,
            consumer_delay_s: match self.observer_range_spread_m {
                None => Some(filter.receiver_delay_s),
                Some(_) => None,
            },
            internal_part_unpropagated: self.observer_range_spread_m.is_none(),
        }
    }
    /// The absorption the listener gas applies over the observer's range up to
    /// its band top, and what the applied law leaves of it (rulings 6510,
    /// 6532). ISO 9613-1 and the relaxation law leave nothing out;
    /// Stokes-Kirchhoff, the default for a mixture, a thermochemical gas or a
    /// field, leaves out the gas's relaxation; `none` leaves out everything.
    /// The library only reports it: a sidecar writer refuses through
    /// [`ObserverOmission::admit`], which this applies for an undeclared
    /// Stokes-Kirchhoff law. A declared law always passes.
    ///
    /// # Errors
    /// The figure's own refusal (a state outside its law's window), or
    /// [`AcousticRealizeError::ObserverOmission`].
    pub fn observer_admission(&self) -> Result<&ObserverOmission, AcousticRealizeError> {
        let omission = self.observer_omission.as_ref().map_err(Clone::clone)?;
        if matches!(self.observer.receipt().absorption.law, GasAbsorptionModel::StokesKirchhoff) {
            omission.admit(true, self.observer_law_declared)?;
        }
        if let Some(terminal) = &self.terminal {
            terminal.admit_hole_observers(self.observer_law_declared)?;
        }
        Ok(omission)
    }
    /// Whether the file declares its observer law (`observer_law ...`).
    #[must_use]
    pub const fn observer_law_declared(&self) -> bool {
        self.observer_law_declared
    }
    /// Read-only access to sample-addressed controls and retained state clocks.
    #[must_use]
    pub const fn renderer(&self) -> &ScheduledRenderer {
        &self.renderer
    }
    /// Tap the reed blade's opening and velocity per solver sample (see `ReedBoreVoice::record_reed_opening`): the CLI's `--aperture-flows FILE` on a reed file.
    /// No audio changes. Call before the first block.
    ///
    /// # Errors
    /// A massless reed, an advanced voice, or a performance with no reed voice.
    pub fn record_reed_opening(&mut self, tap: Box<dyn std::io::Write + Send>) -> Result<(), ReedPerformanceError> {
        let Some(voice) = self.renderer.context.voice_downcast_mut::<ReedBoreVoice>(0) else {
            return Err(bad(0, "the performance has no reed voice to tap"));
        };
        voice.record_reed_opening(tap).map_err(ReedPerformanceError::Model)
    }
    /// Actual selected channel, retaining source-gas viscosity and density.
    /// The field inlet can differ from the first propagation cell's midpoint.
    pub fn viscous_slit(&self) -> Option<&crate::bernoulli_aperture::viscous::ViscousSlit> {
        self.renderer.context().reed_voice(0).and_then(ReedBoreVoice::viscous_slit)
    }
    /// The selected staple pressure recovery, if the card has a `staple_recovery` row with `C_P` above zero.
    pub fn staple_recovery(&self) -> Option<&crate::bernoulli_aperture::viscous::StapleRecovery> {
        self.renderer.context().reed_voice(0).and_then(ReedBoreVoice::staple_recovery)
    }
    /// The selected reed jet contraction coefficient, if the card has a `contraction` row with `C_c` below one.
    pub fn jet_contraction(&self) -> Option<f64> {
        self.renderer.context().reed_voice(0).and_then(ReedBoreVoice::jet_contraction)
    }
    /// The player's tract upstream of the reed, if the card has a `player_tract` block.
    pub fn player_tract(&self) -> Option<&crate::render::player_tract::PlayerTract> {
        self.renderer.context().reed_voice(0).and_then(ReedBoreVoice::player_tract)
    }
    /// Original molecular gas, wall and geometry owner used for both bore
    /// feedback and physical outlet pressure. None preserves the existing
    /// equilibrium regional or axial-field path.
    #[must_use]
    pub fn molecular_driving_point(
        &self,
    ) -> Option<&crate::driving_point::molecular::MolecularDrivingPoint> {
        self.renderer.context().reed_voice(0)
            .and_then(ReedBoreVoice::molecular_driving_point)
    }
    /// The immutable default medium. Segments without `gas` inherit this state;
    /// explicit segment records may override it. No air-only absorption is added.
    #[must_use]
    pub const fn ambient_gas(&self) -> &GasState {
        &self.ambient_gas
    }
    /// Actual propagation gases, in authored segment order for regional input
    /// or resolved midpoint-cell order for a midpoint axial field. Continuous
    /// fields expose authored-segment inlet samples; their operator evaluates
    /// propagation at its exact local quadrature points. The field's exact
    /// inlet state drives reed density/impedance; it can differ from the first
    /// cell's midpoint. An explicit exterior separately supplies radiation
    /// loading and observation. All are stationary.
    #[must_use]
    pub fn segment_gases(&self) -> &[GasState] {
        &self.segment_gases
    }
    /// Source-retaining axial field and its explicit resolution count.
    /// See gas_field_resolution for the selected midpoint/continuous meaning.
    /// None selects the unchanged uniform/piecewise-regional input route.
    #[must_use]
    pub fn gas_field(&self) -> Option<(&fs_material::gas_field::AxialGasField, usize)> {
        self.gas_field.as_ref().map(|(field, resolution)| {
            (
                field,
                match resolution {
                    GasFieldResolution::Midpoint(cells) => *cells,
                    GasFieldResolution::Continuous(steps) => steps.0,
                },
            )
        })
    }
    /// The selected field integration image, independent of output block size.
    pub fn gas_field_resolution(&self) -> Option<GasFieldResolution> {
        self.gas_field.as_ref().map(|(_, resolution)| *resolution)
    }
    /// The admitted stationary heat/species problem and its actual convergence
    /// evidence, when gas_steady generated the field used by this renderer.
    /// Prescribed fields and legacy regional input return None.
    pub fn steady_gas(&self) -> Option<&SteadyGasPerformance> {
        self.steady_gas.as_ref()
    }
    /// The original source pack and resolved local membrane shared by feedback,
    /// shunts and mouth observations. `None` retains the rigid-wall path.
    /// The wall's held material state is not replaced by the gas temperature.
    pub fn bore_wall(&self) -> Option<&DgMaterialWallRecord> {
        self.bore_wall.as_ref()
    }
    /// All authored gas records, including field knots and source receipts, in
    /// read order. The field model separately retains every declared source ID.
    #[must_use]
    pub fn gas_records(&self) -> &[GasRecord] {
        &self.gas_records
    }
    /// Remaining output samples on the mechanical clock.
    #[must_use]
    pub fn remaining_samples(&self) -> u64 {
        self.info.samples - self.output_samples_rendered()
    }
    /// Leading source samples this output drops: the outlet grid latency under
    /// [`OutletLatency::Compensate`], zero when the latency is retained.
    #[must_use]
    pub const fn outlet_latency_discarded_samples(&self) -> u64 {
        self.outlet_latency_discard
    }

    /// Whether the card declared the baffled-piston mutual impedance (`open_hole_interaction tmmi 2 piston`); the receipt names it.
    #[must_use]
    pub const fn open_hole_interaction_is_piston(&self) -> bool {
        self.open_hole_piston
    }
    /// Output samples emitted, after any dropped leading source samples.
    fn output_samples_rendered(&self) -> u64 {
        self.renderer.samples_rendered().saturating_sub(self.outlet_latency_discard)
    }
    /// Leading source samples still to be stepped and dropped before output.
    fn outlet_latency_pending(&self) -> u64 {
        self.outlet_latency_discard.saturating_sub(self.renderer.samples_rendered())
    }
}
impl PressureRenderer for ReedPerformance {
    fn samples_rendered(&self) -> u64 {
        self.output_samples_rendered()
    }
    fn max_block_len(&self) -> usize {
        self.renderer.context().max_block_len()
    }
    fn validate_sample_rate(&self, rate: u32) -> Result<(), RenderError> {
        self.renderer.validate_sample_rate(rate)
    }
    fn validate_sample_count(&self, samples: u64) -> Result<(), RenderError> {
        if self.last_outlet_error().is_some() {
            return Err(RenderError::Poisoned);
        }
        self.renderer.validate_sample_count(samples.saturating_add(self.outlet_latency_pending()))?;
        if samples > self.remaining_samples() {
            return Err(RenderError::Sizing {
                what: "requested pressure window exceeds the reed performance horizon",
            });
        }
        Ok(())
    }
    fn block(&mut self, output: &mut [f64]) -> Result<(), RenderError> {
        // The older shared renderer's error envelope predates terminal observers.
        // The typed owner error remains available through pressure_block and
        // last_outlet_error; this compatibility path retains its full diagnostic.
        self.pressure_block(output).map_err(|error| match error {
            ReedPerformanceError::Render(error) => error,
            error => RenderError::Voice(AcousticRealizeError::Nonlinear(error.to_string())),
        })
    }
    fn validate_generic_controls(
        &self,
        controls: &[crate::render::Control],
    ) -> Result<(), RenderError> {
        if self.last_outlet_error().is_some() {
            return Err(RenderError::Poisoned);
        }
        self.renderer.validate_generic_controls(controls)
    }
    fn apply_generic_controls(
        &mut self,
        controls: &[crate::render::Control],
    ) -> Result<(), RenderError> {
        if self.last_outlet_error().is_some() {
            return Err(RenderError::Poisoned);
        }
        self.renderer.apply_generic_controls(controls)
    }
}

fn decode_schedule(text: &str) -> Result<GestureSchedule, ReedPerformanceError> {
    // The shared decoder reserves from declared counts, including trailing ones.
    let lines = text.lines().count();
    for line in text.lines() {
        if let Some(value) = line.strip_prefix("tracks\t") {
            if value.parse::<usize>().ok() != Some(1) {
                return Err(bad(0, "exactly one canonical pressure track is required"));
            }
        }
        if let Some(value) = line.strip_prefix("events\t") {
            let count = value
                .parse::<usize>()
                .map_err(|_| bad(0, "invalid gesture event count"))?;
            if count > MAX_EVENTS || count > lines {
                return Err(bad(0, "gesture count exceeds source/16384-event budget"));
            }
        }
    }
    let schedule = GestureSchedule::from_canonical_bytes(text.as_bytes())
        .map_err(|e| ReedPerformanceError::Schedule(GestureCompileError::Gesture(e)))?;
    if schedule.to_canonical_bytes() != text.as_bytes() {
        return Err(bad(
            0,
            "gesture bytes must be canonical without ignored fields or trailing records",
        ));
    }
    Ok(schedule)
}
struct Reader<'a> {
    lines: Lines<'a>,
    line: usize,
}
struct Row<'a> {
    words: SplitAsciiWhitespace<'a>,
    line: usize,
}
impl<'a> Reader<'a> {
    fn next(&mut self) -> Result<Row<'a>, ReedPerformanceError> {
        self.line += 1;
        let words = self
            .lines
            .next()
            .ok_or_else(|| bad(self.line, "missing header record"))?
            .split_ascii_whitespace();
        Ok(Row {
            words,
            line: self.line,
        })
    }
    fn row(&mut self, key: &str) -> Result<Row<'a>, ReedPerformanceError> {
        let mut row = self.next()?;
        if row.word()? != key {
            return Err(bad(self.line, "unexpected header record"));
        }
        Ok(row)
    }
}
impl<'a> Row<'a> {
    fn gas(&mut self, pressure: Option<f64>) -> Result<GasState, ReedPerformanceError> {
        self.gas_with_sources(pressure, None, &mut Vec::new())
    }
    fn gas_with_sources(
        &mut self,
        pressure: Option<f64>,
        sources: Option<&ThermochemicalSources<'_>>,
        records: &mut Vec<GasRecord>,
    ) -> Result<GasState, ReedPerformanceError> {
        let record =
            read_gas_record(&mut self.words, pressure, sources).map_err(|error| match error {
                GasInputError::Input(what) => bad(self.line, what),
                GasInputError::Material(source) => ReedPerformanceError::Gas {
                    line: self.line,
                    source,
                },
            })?;
        let gas = *record.state();
        records.push(record);
        Ok(gas)
    }
    fn more(&self) -> bool {
        self.words.clone().next().is_some()
    }
    fn word(&mut self) -> Result<&'a str, ReedPerformanceError> {
        self.words
            .next()
            .ok_or_else(|| bad(self.line, "missing field"))
    }
    fn parse<T: FromStr>(&mut self) -> Result<T, ReedPerformanceError> {
        self.word()?
            .parse()
            .map_err(|_| bad(self.line, "malformed field"))
    }
    fn scalar(&mut self) -> Result<f64, ReedPerformanceError> {
        let x: f64 = self.parse()?;
        if !x.is_finite() {
            return Err(bad(self.line, "physical scalars must be finite"));
        }
        Ok(x)
    }
    fn positive(&mut self) -> Result<f64, ReedPerformanceError> {
        let x = self.scalar()?;
        if x <= 0.0 {
            return Err(bad(self.line, "physical dimension/scale must be positive"));
        }
        Ok(x)
    }
    /// Shared radius data and an explicit per-smooth-span integration axis.
    /// Constructor refusals preserve the original duct error and never fall back
    /// to a cylinder or an endpoint cone.
    fn profile_segment(&mut self) -> Result<Segment, ReedPerformanceError> {
        use fs_duct::profile::{MAX_PROFILE_STATIONS, MAX_RICCATI_STEPS, RadiusProfile, RiccatiSteps};
        let kind = self.word()?;
        let steps = RiccatiSteps(self.count(MAX_RICCATI_STEPS)?);
        let owner_error = |source| ReedPerformanceError::Model(AcousticRealizeError::Duct(source));
        steps.validate().map_err(owner_error)?;
        let profile = match kind {
            "exponential" => RadiusProfile::exponential(
                self.positive()?, self.scalar()?, self.positive()?,
            ),
            "power" => RadiusProfile::power(
                self.positive()?, self.positive()?, self.scalar()?, self.positive()?,
            ),
            "spline" => {
                let slopes = match self.word()? {
                    "natural" => None,
                    "clamped" => Some([self.scalar()?, self.scalar()?]),
                    _ => return Err(bad(self.line, "profile spline needs natural or clamped end slopes")),
                };
                let count = self.count(MAX_PROFILE_STATIONS)?;
                let mut stations = Vec::with_capacity(count);
                for _ in 0..count {
                    stations.push((self.scalar()?, self.positive()?));
                }
                RadiusProfile::spline(stations, slopes)
            }
            _ => return Err(bad(self.line, "profile must be exponential, power or spline")),
        }.map_err(owner_error)?;
        Ok(Segment::Profile { profile: std::sync::Arc::new(profile), steps })
    }
    fn count(&mut self, cap: usize) -> Result<usize, ReedPerformanceError> {
        let n = self.parse()?;
        if n > cap {
            return Err(bad(self.line, "count exceeds the input budget"));
        }
        Ok(n)
    }
    fn finish(mut self) -> Result<(), ReedPerformanceError> {
        if self.words.next().is_some() {
            return Err(bad(self.line, "unexpected extra field"));
        }
        Ok(())
    }
}

/// A `player_tract` block's numbers, admitted once for every route that carries the block (the reed-performance file
/// here and the DG-valve file's upstream owner): where the card's pressure acts, the tract's sections valve side
/// first, an optional locally reacting wall and an optional Weibel airway tree. Each file reads its own rows with its
/// own row type and errors and hands the numbers here; the refusals and the chain are one.
#[derive(Clone)]
pub(crate) struct PlayerTractInput {
    pressure: crate::render::player_tract::TractPressure,
    sections: Vec<(f64, f64)>,
    wall: Option<fs_phs::WallPin>,
    generations: Option<usize>,
}

impl PlayerTractInput {
    /// A block with no section yet, the card's pressure acting as `pressure`.
    pub(crate) const fn new(pressure: crate::render::player_tract::TractPressure) -> Self {
        Self { pressure, sections: Vec::new(), wall: None, generations: None }
    }

    /// Admit one `player_tract_section LENGTH_M AREA_M2` row (the caller has checked both positive and finite).
    pub(crate) fn push_section(&mut self, length_m: f64, area_m2: f64) -> Result<(), &'static str> {
        if self.sections.len() == MAX_PLAYER_TRACT_SECTIONS {
            return Err("player_tract takes at most 256 sections");
        }
        self.sections.push((length_m, area_m2));
        Ok(())
    }

    /// The block needs a section: called when the section rows end, before any later row is read.
    pub(crate) fn require_sections(&self) -> Result<(), &'static str> {
        if self.sections.is_empty() {
            return Err("player_tract needs at least one player_tract_section row");
        }
        Ok(())
    }

    /// Admit the `player_tract_wall` row (the caller has checked the surface density positive and the others finite).
    pub(crate) fn set_wall(&mut self, pin: fs_phs::WallPin) -> Result<(), &'static str> {
        if pin.stiffness_per_area < 0.0 || pin.resistance < 0.0 {
            return Err("player_tract_wall needs a nonnegative stiffness and resistance");
        }
        self.wall = Some(pin);
        Ok(())
    }

    /// Admit the `player_airway` row's generation count (the caller has checked it against the table).
    pub(crate) fn set_generations(&mut self, generations: usize) -> Result<(), &'static str> {
        if generations == 0 {
            return Err("player_airway takes 1 to 24 generations");
        }
        self.generations = Some(generations);
        Ok(())
    }

    /// The airway chain, valve side first, and where the card's pressure acts.
    pub(crate) fn chain(
        self,
    ) -> Result<(crate::upstream_airway::AirwayChain, crate::render::player_tract::TractPressure), &'static str> {
        use crate::upstream_airway::{AirwayChain, AirwaySection};
        let wall = self.wall;
        let tubes = self
            .sections
            .iter()
            .map(|&(length_m, area_m2)| AirwaySection::from_area(length_m, area_m2, 1, wall))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| "player_tract sections need positive finite lengths and areas")?;
        let chain = AirwayChain::new(tubes, fs_duct::LossModel::Bessel)
            .map_err(|_| "player_tract sections did not form an airway")?;
        let chain = match self.generations {
            Some(generations) => AirwayChain::weibel_saab_2021_b(generations, wall)
                .and_then(|tree| chain.ahead_of(&tree))
                .map_err(|_| "player_airway did not join the tract")?,
            None => chain,
        };
        Ok((chain, self.pressure))
    }
}

/// The five numbers of a `tongue_contact` row, admitted once for every route that carries the row (the
/// reed-performance file here and the typed reed of the DG-valve file).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TongueContactInput {
    modal_factor: f64,
    force_n: f64,
    release_start_s: f64,
    release_s: f64,
}

impl TongueContactInput {
    /// Admit `AREA EFFECTIVE_AREA FORCE RELEASE_START RELEASE`: the caller has already checked that each of the
    /// area, effective area, force and release is finite and positive.
    pub(crate) fn new(
        area_m2: f64,
        effective_area_m2: f64,
        force_n: f64,
        release_start_s: f64,
        release_s: f64,
    ) -> Result<Self, &'static str> {
        if release_start_s < 0.0 {
            return Err("tongue_contact requires a nonnegative release_start_s");
        }
        let modal_factor = cantilever_tip_modal_factor(area_m2, effective_area_m2)
            .ok_or("tongue_contact area exceeds the vibrating reed blade area")?;
        Ok(Self { modal_factor, force_n, release_start_s, release_s })
    }

    /// Time [s] at which the tongue starts to let go.
    pub(crate) const fn release_start_s(&self) -> f64 { self.release_start_s }

    /// The tongue's closing force [N] on the reed's one coordinate at every control tick `0..=last_tick` where it
    /// changes, as `(tick, force_n)`: the tongue holds the reed against the blowing pressure's push (its net closing
    /// load is constant) until the release starts, then lets go linearly over the release time. `face` is the reed's
    /// pressure face k H / P_c [m^2]; the blowing pressure is the schedule's own track.
    pub(crate) fn force_series(
        &self,
        schedule: &GestureSchedule,
        track_id: &str,
        face: f64,
        last_tick: u64,
    ) -> Result<Vec<(u64, f64)>, fs_scenario::gesture::GestureError> {
        let control_rate_hz = schedule.control_rate_hz;
        let release_tick = ((self.release_start_s * f64::from(control_rate_hz)).round() as u64)
            .min(last_tick);
        let release_pressure_pa = schedule.sample(track_id, release_tick)?;
        let pre_release_close_n = self.modal_factor * self.force_n;
        let held_downward_n = pre_release_close_n + face * release_pressure_pa;
        let mut previous = None;
        let mut series = Vec::new();
        for tick in 0..=last_tick {
            let t = tick as f64 / f64::from(control_rate_hz);
            let force_n = if t <= self.release_start_s {
                let p_m = schedule.sample(track_id, tick)?;
                (held_downward_n - face * p_m).max(0.0)
            } else {
                let elapsed = t - self.release_start_s;
                if elapsed < self.release_s {
                    (pre_release_close_n * (1.0 - elapsed / self.release_s)).max(0.0)
                } else {
                    0.0
                }
            };
            let bits = force_n.to_bits();
            if previous != Some(bits) {
                series.push((tick, force_n));
                previous = Some(bits);
            }
        }
        Ok(series)
    }

    /// The net closing load [N] on the reed at the first control tick: the tongue's force at tick 0 plus the blowing
    /// pressure's push `face p(0)`. While the tongue holds, this load is constant (see `force_series`); the DG route starts
    /// its reed at the static equilibrium under it, so a held tongue is already holding when the card starts.
    pub(crate) fn start_load_n(
        &self,
        schedule: &GestureSchedule,
        track_id: &str,
        face: f64,
        last_tick: u64,
    ) -> Result<f64, fs_scenario::gesture::GestureError> {
        let series = self.force_series(schedule, track_id, face, last_tick)?;
        let p0 = schedule.sample(track_id, 0)?;
        // The series always carries tick 0 (nothing precedes it), so its first element is the force there.
        Ok(series[0].1 + face * p0)
    }

    fn append_controls(
        &self,
        controls: &mut Vec<ScheduledControl>,
        schedule: &GestureSchedule,
        track_id: &str,
        reed: BeatingReed,
        audio_rate_hz: u32,
        last_tick: u64,
    ) -> Result<(), ReedPerformanceError> {
        let control_rate_hz = schedule.control_rate_hz;
        let face = crate::reed_bore::reed_pressure_face(reed);
        let series = self
            .force_series(schedule, track_id, face, last_tick)
            .map_err(|e| ReedPerformanceError::Schedule(GestureCompileError::Gesture(e)))?;
        for (tick, force_n) in series {
            let sample = (u128::from(tick) * u128::from(audio_rate_hz))
                .div_ceil(u128::from(control_rate_hz)) as u64;
            controls
                .try_reserve(1)
                .map_err(|_| bad(0, "cannot allocate tongue_contact controls"))?;
            controls.push(ScheduledControl {
                sample,
                delta: ControlDelta::SetReedClosingForce { voice: 0, force_n },
            });
        }
        Ok(())
    }
}

/// Fundamental clamped-free Euler-Bernoulli cantilever mode projection factor
/// $\Phi_{\text{tongue}}(\eta) = \frac{1}{\eta} \int_{1-\eta}^1 \psi_1(\xi)\,d\xi$
/// for a uniform tongue contact strip of area $A_{\text{tongue}}$ at the reed tip,
/// where $S_r = c_1 A_{\text{reed}}$ is the effective pressure area of the reed
/// (`Chatziioannou & van Walstijn 2009` Eq. 6; `Ducasse 2003` p. 62).
fn cantilever_tip_modal_factor(area_m2: f64, effective_area_m2: f64) -> Option<f64> {
    const BETA1: f64 = 1.875_104_068_711_961_2;
    const SIGMA1: f64 = 0.734_095_513_758_888_6;
    const C1: f64 = 2.0 * SIGMA1 / BETA1;
    let eta = C1 * area_m2 / effective_area_m2;
    if !eta.is_finite() || eta <= 0.0 || eta > 1.0 {
        return None;
    }
    let psi_integral = |xi: f64| -> f64 {
        let bxi = BETA1 * xi;
        ((bxi.sinh() - bxi.sin()) - SIGMA1 * (bxi.cosh() + bxi.cos() - 2.0)) / (2.0 * BETA1)
    };
    let factor = (psi_integral(1.0) - psi_integral(1.0 - eta)) / eta;
    (factor.is_finite() && factor > 0.0).then_some(factor)
}

#[cfg(test)]
impl ReedPerformance {
    /// A fresh filter for this performance's observer law, rebuilt from its
    /// receipt alone, to apply the same law to an unabsorbed reference.
    pub(super) fn reference_observer(&self, medium: &GasState) -> ObserverFilter {
        let filter = self.observer().filter;
        ObserverFilter::for_law(filter.absorption.law, medium, None, filter.range_m, filter.sample_rate_hz)
            .expect("the receipt's law rebuilds")
    }
}

#[cfg(test)]
mod gas_tests;

#[cfg(test)]
mod regional_tests;

#[cfg(test)]
mod field_tests;

#[cfg(test)]
mod segment_cap_tests;

#[cfg(test)]
mod lay_tests;

#[cfg(test)]
mod closure_stop_tests;

#[cfg(test)]
mod residual_flow_tests;

#[cfg(test)]
mod reed_trace_tests;

#[cfg(test)]
mod viscous_tests;

#[cfg(test)]
mod orifice_tests;

#[cfg(test)]
mod material_wall_tests;
