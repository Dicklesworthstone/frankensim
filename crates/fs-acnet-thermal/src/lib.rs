//! Conductor temperatures and network currents that agree with each other.
//!
//! A conductor's resistance rises with its temperature, its heat with its
//! resistance and current, and the currents depend on every resistance in the
//! network. This crate iterates between the two solvers that already exist:
//! fs-acnet's network at the current temperatures, and fs-convection's cable
//! temperatures at the heat those currents make: its layered cylinders for
//! cables in air, in a raceway or on a roof, and its cross-section for cables in
//! a layer of insulation.
//!
//! It belongs to neither of them. fs-acnet does not depend on material models,
//! and fs-convection knows nothing of networks.
//!
//! **The iteration is a numerical device.** It can fail to settle at a state
//! that is perfectly ordinary, and damping changes whether it settles without
//! changing the state. So a failure is reported as a failure of the iteration,
//! and [`IterationGain`] describes the iteration, never the installation.

pub mod stability;

use core::fmt;

use fs_acnet::{
    AcNetError, ElementCurrents, ElementKind, NetworkReport, NetworkSpec, NonlinearControls, solve,
    solve_nonlinear,
};
use fs_convection::cable::{
    CableControls, CableError, CableProblem, CableTemperatures, CableUncertainty, ConductorHeat,
    FilmState, FilmUncertainty, cable_temperatures, solve_cables,
};
use fs_convection::cable_section::{
    Section, SectionControls, SectionError, SectionProblem, SectionReport, SectionUncertainty,
};
use fs_exec::Cx;

/// The most installations in one request.
pub const MAX_INSTALLATIONS: usize = 256;
/// The most iterations of the temperature map.
pub const MAX_ITERATIONS: usize = 1_000;
/// The most steps of the power iteration for the gain.
pub const MAX_GAIN_ITERATIONS: usize = 200;
/// What an [`ElectrothermalReport`] does not say.
pub const ELECTROTHERMAL_NO_CLAIM: &str = "steady state only; the gain describes this iteration and is no \
statement about physical stability or runaway; the upper temperatures take the currents of their own network \
solution and hold no allowance for uncertain loads or sources, or for what an uncertain resistance does to \
the currents";

/// The part of one network conductor that lies in one installation.
#[derive(Debug, Clone, PartialEq)]
pub struct ConductorRun {
    /// The element: an `Impedance`, or a `Series` branch.
    pub element: String,
    /// Its conductor, from 0. An `Impedance` has conductor 0 only.
    pub conductor: usize,
    /// Length in this installation, m.
    pub length_m: f64,
}

/// Cables in one place, and the network conductors they are.
#[derive(Debug, Clone, PartialEq)]
pub struct Installation {
    /// Its name.
    pub id: String,
    /// The cables and what surrounds them. Every `current_a` is zero here: the
    /// network gives the currents. `added_w_per_m` stays.
    pub cables: Cables,
    /// The network conductor of each cable in air, or of each conductor in
    /// insulation, in the same order.
    pub runs: Vec<ConductorRun>,
}

/// Cables with their surroundings, by the model that gives their temperatures.
#[derive(Debug, Clone, PartialEq)]
pub enum Cables {
    /// Round cables of one conductor each in free air, in one raceway in air, or
    /// on a roof.
    Air {
        /// The cables, their raceway and surroundings.
        problem: CableProblem,
        /// How far its inputs may be from their values.
        uncertainty: CableUncertainty,
    },
    /// Cables of any section in one layer of insulation.
    Insulation {
        /// The layer with every part of every cable.
        problem: SectionProblem,
        /// How finely it is meshed.
        controls: SectionControls,
        /// The parts that carry current.
        conductors: Vec<PartConductor>,
        /// How far its inputs may be from their values.
        uncertainty: SectionUncertainty,
    },
}

/// A part of a cross-section that is a conductor of the network.
#[derive(Debug, Clone, PartialEq)]
pub struct PartConductor {
    /// The part's name.
    pub part: String,
    /// Its resistance, and heat beside `I^2 R`.
    pub heat: ConductorHeat,
}

/// The temperatures in one installation, in the form its model reports them.
#[derive(Debug, Clone, PartialEq)]
pub enum Temperatures {
    /// Cables in air.
    Air(CableTemperatures),
    /// Cables in insulation. One section at the stated values. For the upper
    /// state one for each combination of uncertain inputs that was tried
    /// ([`Section::ends`]); a conductor has the highest of their temperatures.
    Insulation(Vec<SectionReport>),
}

/// Limits of the iteration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElectrothermalControls {
    /// The largest accepted difference between the temperatures the network
    /// was solved at and the ones its currents give, K. At least ten times the
    /// cable solver's own tolerance.
    pub temperature_tolerance_k: f64,
    /// The most iterations.
    pub max_iterations: usize,
    /// Share of each update that is applied, above 0 and at most 1.
    pub damping: f64,
    /// Limits of each cable solution.
    pub cable: CableControls,
    /// Limits of the nonlinear network solution. None solves a linear network.
    pub loads: Option<NonlinearControls>,
}

/// One conductor in one installation.
#[derive(Debug, Clone, PartialEq)]
pub struct ConductorState {
    /// The installation.
    pub installation: String,
    /// The cable, or the part of a cross-section.
    pub cable: String,
    /// The network element and its conductor.
    pub element: String,
    /// The conductor's index in the element.
    pub conductor: usize,
    /// RMS current, the larger of its two ends, A.
    pub current_a: f64,
    /// Resistance of this part of it, ohm.
    pub resistance_ohm: f64,
    /// Temperature its resistance was taken at, K.
    pub temperature_k: f64,
}

/// One settled state.
#[derive(Debug, Clone, PartialEq)]
pub struct ElectrothermalState {
    /// Every conductor, by installation and cable in the request's order.
    pub conductors: Vec<ConductorState>,
    /// The cables' temperatures at the conductors' heat, by installation.
    pub installations: Vec<Temperatures>,
    /// The network with the conductors' resistances at their temperatures.
    pub spec: NetworkSpec,
    /// Its solution.
    pub network: NetworkReport,
    /// Iterations.
    pub iterations: usize,
    /// The largest difference that was left, K.
    pub remaining_change_k: f64,
}

/// How strongly the undamped iteration passes a disturbance on, at the
/// estimate. An iteration diagnostic: above 1 the undamped iteration drifts
/// away from the state, and says nothing else about it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IterationGain {
    /// Spectral radius of the temperature map's Jacobian.
    pub spectral_radius: f64,
    /// Steps of the power iteration.
    pub power_iterations: usize,
    /// Whether the last two steps agreed to what the cable solver resolves.
    /// They need not where two eigenvalues have one size.
    pub settled: bool,
}

/// What an installation's temperatures rest on beside its own statement.
#[derive(Debug, Clone, PartialEq)]
pub struct InstallationBasis {
    /// The installation.
    pub id: String,
    /// By model.
    pub model: ModelBasis,
}

/// The outer film and the uncertainty behind one model's temperatures.
#[derive(Debug, Clone, PartialEq)]
pub enum ModelBasis {
    /// Cables in air.
    Air {
        /// The estimate's outer film.
        film: Option<FilmState>,
        /// The film correlations' rows.
        film_uncertainty: Vec<FilmUncertainty>,
        /// The stated rows.
        uncertainty: CableUncertainty,
    },
    /// Cables in insulation, whose films the request states.
    Insulation {
        /// The stated rows.
        uncertainty: SectionUncertainty,
    },
}

/// Temperatures and currents that agree.
#[derive(Debug, Clone, PartialEq)]
pub struct ElectrothermalReport {
    /// At the stated values.
    pub estimate: ElectrothermalState,
    /// With every cable's uncertain inputs at the end that leaves it warmer
    /// for its current, and the network solved again at those temperatures.
    /// The network itself keeps the stated resistances.
    pub upper: ElectrothermalState,
    /// What the cable temperatures rest on, by installation.
    pub bases: Vec<InstallationBasis>,
    /// The iteration at the estimate. None where the map cannot be tried a
    /// tenth of a kelvin or less to both sides, as where a table ends there.
    pub gain: Option<IterationGain>,
    /// [`ELECTROTHERMAL_NO_CLAIM`].
    pub no_claim: &'static str,
}

/// Why there is no result.
#[derive(Debug, Clone, PartialEq)]
pub enum ElectrothermalError {
    /// A request this model cannot use.
    Invalid {
        /// The rule that was broken.
        what: &'static str,
        /// Where.
        id: String,
    },
    /// The network solver refused.
    Network(Box<AcNetError>),
    /// The network does not determine a conductor's current.
    CurrentNotComputed {
        /// The element.
        element: String,
    },
    /// An iterate left a conductor's resistance table. An iterate is not a
    /// state, so this says nothing about one.
    OutsideResistance {
        /// The installation.
        installation: String,
        /// The cable.
        cable: String,
        /// The iterate, K.
        temperature_k: f64,
    },
    /// The cable solver refused an iterate.
    Cable {
        /// The installation.
        installation: String,
        /// Its refusal.
        source: CableError,
    },
    /// The cross-section solver refused an installation or an iterate.
    Section {
        /// The installation.
        installation: String,
        /// Its refusal.
        source: Box<SectionError>,
    },
    /// The iteration did not settle. A numerical outcome only: neither
    /// runaway nor the absence of a steady state.
    NumericalNonconvergence {
        /// Iterations made.
        iterations: usize,
        /// The last change, K.
        last_change_k: f64,
    },
    /// Cancelled between two iterations.
    Cancelled,
}

impl fmt::Display for ElectrothermalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid { what, id } => write!(f, "{id}: {what}"),
            Self::Network(source) => write!(f, "network: {source}"),
            Self::CurrentNotComputed { element } => {
                write!(f, "the network does not determine the current of {element}")
            }
            Self::OutsideResistance {
                installation,
                cable,
                temperature_k,
            } => write!(
                f,
                "{installation}: an iterate of {cable} at {temperature_k} K is outside its resistance table"
            ),
            Self::Cable {
                installation,
                source,
            } => write!(f, "{installation}: {source}"),
            Self::Section {
                installation,
                source,
            } => write!(f, "{installation}: {source}"),
            Self::NumericalNonconvergence {
                iterations,
                last_change_k,
            } => write!(
                f,
                "conductor temperatures still changed by {last_change_k} K after {iterations} iterations"
            ),
            Self::Cancelled => f.write_str("cancelled"),
        }
    }
}

impl core::error::Error for ElectrothermalError {}

/// Settle the conductor temperatures of `installations` and the currents of
/// `spec` together, starting from the surrounding air.
///
/// Each bound conductor's resistance is the sum over its runs of the cable's
/// resistance per metre times the length. It is added to the element, whose
/// own impedance must then state none for that conductor.
///
/// # Errors
/// Everything in [`ElectrothermalError`]; no partial result.
pub fn solve_electrothermal(
    spec: &NetworkSpec,
    installations: &[Installation],
    controls: &ElectrothermalControls,
    cx: &Cx<'_>,
) -> Result<ElectrothermalReport, ElectrothermalError> {
    let mut map = Map::new(spec, installations, controls, cx)?;
    let (temperatures, step, iterations, change) = map.settle(false, cx)?;
    let gain = match map.gain(&temperatures, cx) {
        Ok(gain) => Some(gain),
        Err(ElectrothermalError::Cancelled) => return Err(ElectrothermalError::Cancelled),
        Err(_) => None,
    };
    let bases = installations
        .iter()
        .zip(&step.bases)
        .map(|(installation, model)| InstallationBasis {
            id: installation.id.clone(),
            model: model.clone(),
        })
        .collect();
    let estimate = map.state(&temperatures, step, iterations, change);
    map.raise(cx)?;
    let (temperatures, step, iterations, change) = map.settle(true, cx)?;
    Ok(ElectrothermalReport {
        estimate,
        upper: map.state(&temperatures, step, iterations, change),
        bases,
        gain,
        no_claim: ELECTROTHERMAL_NO_CLAIM,
    })
}

fn invalid(what: &'static str, id: &str) -> ElectrothermalError {
    ElectrothermalError::Invalid {
        what,
        id: id.to_string(),
    }
}

/// Check the request, and find each run's element.
fn admit(
    spec: &NetworkSpec,
    installations: &[Installation],
    controls: &ElectrothermalControls,
) -> Result<Vec<usize>, ElectrothermalError> {
    if installations.is_empty() || installations.len() > MAX_INSTALLATIONS {
        return Err(invalid("a request takes 1 to 256 installations", "request"));
    }
    let tolerance = controls.temperature_tolerance_k;
    if !(tolerance.is_finite() && tolerance >= 10.0 * controls.cable.temperature_tolerance_k) {
        return Err(invalid(
            "the temperature tolerance must be at least ten times the cables' own",
            "controls",
        ));
    }
    if !(1..=MAX_ITERATIONS).contains(&controls.max_iterations) {
        return Err(invalid("the iteration limit must be 1 to 1000", "controls"));
    }
    if !(controls.damping > 0.0 && controls.damping <= 1.0) {
        return Err(invalid(
            "the damping must be above 0 and at most 1",
            "controls",
        ));
    }
    let mut elements = Vec::new();
    for (index, installation) in installations.iter().enumerate() {
        let id = &installation.id;
        if id.trim().is_empty() || installations[..index].iter().any(|other| other.id == *id) {
            return Err(invalid("installation names must be stated and differ", id));
        }
        let conductors = installation.cables.conductors();
        if installation.runs.len() != conductors.len() {
            return Err(invalid("each cable needs exactly one conductor run", id));
        }
        for ((_, heat), run) in conductors.into_iter().zip(&installation.runs) {
            if heat.current_a != 0.0 {
                return Err(invalid(
                    "a cable's current comes from the network and must be zero in the request",
                    id,
                ));
            }
            if !(run.length_m.is_finite() && run.length_m > 0.0) {
                return Err(invalid("a run's length must be finite and positive", id));
            }
            let position = spec
                .elements
                .iter()
                .position(|element| element.id == run.element)
                .ok_or_else(|| invalid("a run names no element of the network", &run.element))?;
            let own = match &spec.elements[position].kind {
                ElementKind::Impedance { z, .. } if run.conductor == 0 => *z,
                ElementKind::Series { from, z, .. }
                    if run.conductor < from.len() && z.len() == from.len() * from.len() =>
                {
                    z[run.conductor * (from.len() + 1)]
                }
                _ => {
                    return Err(invalid(
                        "a run needs a conductor of an impedance or a series branch",
                        &run.element,
                    ));
                }
            };
            if own.re != 0.0 {
                return Err(invalid(
                    "the resistance of a conductor with runs comes from them and must be zero in its element",
                    &run.element,
                ));
            }
            elements.push(position);
        }
    }
    Ok(elements)
}

impl Cables {
    /// The name and the heat of everything that carries current, in the order of
    /// the installation's runs.
    #[must_use]
    pub fn conductors(&self) -> Vec<(&str, &ConductorHeat)> {
        match self {
            Self::Air { problem, .. } => problem
                .cables
                .iter()
                .map(|cable| (cable.id.as_str(), &cable.heat))
                .collect(),
            Self::Insulation { conductors, .. } => conductors
                .iter()
                .map(|conductor| (conductor.part.as_str(), &conductor.heat))
                .collect(),
        }
    }

    /// The surroundings' temperature, where the iteration starts.
    fn start_k(&self) -> f64 {
        match self {
            Self::Air { problem, .. } => problem.surroundings.air_k,
            Self::Insulation { problem, .. } => problem.warmest_ambient_k(),
        }
    }
}

/// A refusal of the cross-section solver, with its installation.
fn section_refused(installation: &Installation, source: SectionError) -> ElectrothermalError {
    if source.is_cancelled() {
        return ElectrothermalError::Cancelled;
    }
    ElectrothermalError::Section {
        installation: installation.id.clone(),
        source: Box::new(source),
    }
}

/// A refusal of the cable solver, with its installation.
fn refused(installation: &Installation, source: CableError) -> ElectrothermalError {
    match source {
        CableError::Cancelled => ElectrothermalError::Cancelled,
        source => ElectrothermalError::Cable {
            installation: installation.id.clone(),
            source,
        },
    }
}

/// The network with its conductors at given temperatures.
struct Circuit {
    spec: NetworkSpec,
    network: NetworkReport,
    currents: Vec<f64>,
    per_metre: Vec<f64>,
}

/// One evaluation of the temperature map.
struct Step {
    spec: NetworkSpec,
    network: NetworkReport,
    installations: Vec<Temperatures>,
    bases: Vec<ModelBasis>,
    currents: Vec<f64>,
    resistances: Vec<f64>,
    next: Vec<f64>,
}

struct Map<'a> {
    spec: &'a NetworkSpec,
    installations: &'a [Installation],
    controls: &'a ElectrothermalControls,
    /// The element of each run, all installations in order.
    elements: Vec<usize>,
    /// The meshed section of each installation in insulation, and none for the
    /// others.
    sections: Vec<Option<Section>>,
    /// The same at the ends of their uncertain inputs, once `raise` made them.
    ends: Vec<Vec<Section>>,
}

impl<'a> Map<'a> {
    fn new(
        spec: &'a NetworkSpec,
        installations: &'a [Installation],
        controls: &'a ElectrothermalControls,
        cx: &Cx<'_>,
    ) -> Result<Self, ElectrothermalError> {
        let elements = admit(spec, installations, controls)?;
        let sections = installations
            .iter()
            .map(|installation| {
                let Cables::Insulation {
                    problem,
                    controls,
                    conductors,
                    uncertainty,
                } = &installation.cables
                else {
                    return Ok(None);
                };
                for conductor in conductors {
                    conductor
                        .heat
                        .check()
                        .map_err(|source| refused(installation, source))?;
                }
                let built = uncertainty
                    .rows()
                    .and_then(|_| Section::new(cx, problem, controls))
                    .and_then(|mut section| {
                        section.prepare(cx, &names(conductors))?;
                        Ok(section)
                    });
                built
                    .map(Some)
                    .map_err(|source| section_refused(installation, source))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            spec,
            installations,
            controls,
            elements,
            sections,
            ends: Vec::new(),
        })
    }

    /// Make the sections of the upper state.
    fn raise(&mut self, cx: &Cx<'_>) -> Result<(), ElectrothermalError> {
        self.ends = self
            .installations
            .iter()
            .zip(&self.sections)
            .map(|(installation, section)| {
                let (
                    Some(section),
                    Cables::Insulation {
                        conductors,
                        uncertainty,
                        ..
                    },
                ) = (section, &installation.cables)
                else {
                    return Ok(Vec::new());
                };
                let made = section.ends(cx, uncertainty).and_then(|mut ends| {
                    for end in &mut ends {
                        end.prepare(cx, &names(conductors))?;
                    }
                    Ok(ends)
                });
                made.map_err(|source| section_refused(installation, source))
            })
            .collect::<Result<_, _>>()?;
        Ok(())
    }

    /// Solve the network with its conductors at `temperatures`.
    fn circuit(&self, temperatures: &[f64], cx: &Cx<'_>) -> Result<Circuit, ElectrothermalError> {
        cx.checkpoint()
            .map_err(|_| ElectrothermalError::Cancelled)?;
        let mut spec = self.spec.clone();
        let mut per_metre = Vec::with_capacity(temperatures.len());
        for ((installation, cable, heat, run), &t) in self.runs().zip(temperatures) {
            let r =
                heat.resistance_at(t)
                    .ok_or_else(|| ElectrothermalError::OutsideResistance {
                        installation: installation.id.clone(),
                        cable: cable.to_string(),
                        temperature_k: t,
                    })?;
            let element = self.elements[per_metre.len()];
            match &mut spec.elements[element].kind {
                ElementKind::Impedance { z, .. } => z.re += r * run.length_m,
                ElementKind::Series { from, z, .. } => {
                    z[run.conductor * (from.len() + 1)].re += r * run.length_m;
                }
                // `admit` lets no other kind through.
                _ => {}
            }
            per_metre.push(r);
        }
        let network = match &self.controls.loads {
            Some(loads) => solve_nonlinear(&spec, loads, cx).map(|report| report.network),
            None => solve(&spec, cx),
        }
        .map_err(|source| match source {
            AcNetError::Cancelled => ElectrothermalError::Cancelled,
            source => ElectrothermalError::Network(Box::new(source)),
        })?;
        let currents = self
            .runs()
            .map(|(_, _, _, run)| current(&network, run))
            .collect::<Result<Vec<f64>, _>>()?;
        Ok(Circuit {
            spec,
            network,
            currents,
            per_metre,
        })
    }

    /// Solve the network at `temperatures`, then the cables at its currents.
    fn step(
        &self,
        temperatures: &[f64],
        upper: bool,
        cx: &Cx<'_>,
    ) -> Result<Step, ElectrothermalError> {
        let Circuit {
            spec,
            network,
            currents,
            per_metre,
        } = self.circuit(temperatures, cx)?;
        let resistances = self
            .runs()
            .zip(&per_metre)
            .map(|((_, _, _, run), r)| r * run.length_m)
            .collect();
        let mut next = Vec::with_capacity(temperatures.len());
        let mut installations = Vec::with_capacity(self.installations.len());
        let mut bases = Vec::with_capacity(self.installations.len());
        for installation in self.installations {
            // The heat is fixed for this step, so the cable solver cannot apply
            // the allowance for the resistance; it still refuses a missing row.
            let resistance_rel = match &installation.cables {
                Cables::Air { uncertainty, .. } => uncertainty.resistance_rel,
                Cables::Insulation { uncertainty, .. } => uncertainty.resistance_rel,
            };
            let allowance = 1.0 + resistance_rel.filter(|_| upper).unwrap_or(0.0);
            let heats: Vec<f64> = (next.len()..)
                .zip(installation.cables.conductors())
                .map(|(i, (_, heat))| {
                    let mut watts = heat.added_w_per_m;
                    watts += allowance * currents[i] * currents[i] * per_metre[i];
                    watts
                })
                .collect();
            let (state, basis) = match &installation.cables {
                Cables::Air {
                    problem,
                    uncertainty,
                } => {
                    let mut problem = problem.clone();
                    for (cable, heat) in problem.cables.iter_mut().zip(&heats) {
                        cable.heat.added_w_per_m = *heat;
                    }
                    let report = solve_cables(cx, &problem, uncertainty, &self.controls.cable)
                        .map_err(|source| refused(installation, source))?;
                    let state = if upper { report.upper } else { report.estimate };
                    next.extend(state.cables.iter().map(|cable| cable.conductor_k));
                    let basis = ModelBasis::Air {
                        film: report.film,
                        film_uncertainty: report.film_uncertainty,
                        uncertainty: *uncertainty,
                    };
                    (Temperatures::Air(state), basis)
                }
                Cables::Insulation {
                    conductors,
                    uncertainty,
                    ..
                } => {
                    let at = installations.len();
                    let sections = if upper {
                        self.ends[at].as_slice()
                    } else {
                        self.sections[at].as_slice()
                    };
                    let reports = sections
                        .iter()
                        .map(|section| in_section(section, conductors, &heats, cx))
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|source| section_refused(installation, source))?;
                    next.extend(conductors.iter().map(|conductor| {
                        reports
                            .iter()
                            .filter_map(|report| hottest(report, &conductor.part, upper))
                            .fold(f64::NEG_INFINITY, f64::max)
                    }));
                    let basis = ModelBasis::Insulation {
                        uncertainty: *uncertainty,
                    };
                    (Temperatures::Insulation(reports), basis)
                }
            };
            installations.push(state);
            bases.push(basis);
        }
        Ok(Step {
            spec,
            network,
            installations,
            bases,
            currents,
            resistances,
            next,
        })
    }

    /// Every conductor's name and heat with its installation and run, all
    /// installations in order.
    fn runs(&self) -> impl Iterator<Item = (&Installation, &str, &ConductorHeat, &ConductorRun)> {
        self.installations.iter().flat_map(|installation| {
            installation
                .cables
                .conductors()
                .into_iter()
                .zip(&installation.runs)
                .map(move |((name, heat), run)| (installation, name, heat, run))
        })
    }

    /// Every conductor's temperature at its heat, at the stated values.
    fn temperatures(
        &self,
        heat_w_per_m: &[f64],
        cx: &Cx<'_>,
    ) -> Result<Vec<f64>, ElectrothermalError> {
        let mut all = Vec::with_capacity(heat_w_per_m.len());
        for (installation, section) in self.installations.iter().zip(&self.sections) {
            let heats: Vec<f64> = installation
                .cables
                .conductors()
                .iter()
                .zip(&heat_w_per_m[all.len()..])
                .map(|((_, heat), q)| q + heat.added_w_per_m)
                .collect();
            match (&installation.cables, section) {
                (Cables::Air { problem, .. }, _) => {
                    let state = cable_temperatures(cx, problem, &self.controls.cable, &heats)
                        .map_err(|source| refused(installation, source))?;
                    all.extend(state.cables.iter().map(|cable| cable.conductor_k));
                }
                (Cables::Insulation { conductors, .. }, Some(section)) => {
                    let report = in_section(section, conductors, &heats, cx)
                        .map_err(|source| section_refused(installation, source))?;
                    all.extend(
                        (conductors.iter())
                            .filter_map(|conductor| hottest(&report, &conductor.part, false)),
                    );
                }
                (Cables::Insulation { .. }, None) => {
                    return Err(invalid(
                        "a section in insulation was not built",
                        &installation.id,
                    ));
                }
            }
        }
        Ok(all)
    }

    /// Iterate from the surrounding air. Returns the temperatures the last
    /// network was solved at, that step, the count and the change it left.
    fn settle(
        &self,
        upper: bool,
        cx: &Cx<'_>,
    ) -> Result<(Vec<f64>, Step, usize, f64), ElectrothermalError> {
        let mut temperatures: Vec<f64> = self
            .runs()
            .map(|(installation, _, _, _)| installation.cables.start_k())
            .collect();
        let mut last_change_k = f64::INFINITY;
        for iteration in 1..=self.controls.max_iterations {
            let step = self.step(&temperatures, upper, cx)?;
            last_change_k = distance(&step.next, &temperatures);
            if last_change_k <= self.controls.temperature_tolerance_k {
                return Ok((temperatures, step, iteration, last_change_k));
            }
            for (t, next) in temperatures.iter_mut().zip(&step.next) {
                *t += self.controls.damping * (next - *t);
            }
        }
        Err(ElectrothermalError::NumericalNonconvergence {
            iterations: self.controls.max_iterations,
            last_change_k,
        })
    }

    /// Power iteration on the undamped map's Jacobian at `temperatures`, each
    /// product by a central difference along the current direction.
    fn gain(
        &self,
        temperatures: &[f64],
        cx: &Cx<'_>,
    ) -> Result<IterationGain, ElectrothermalError> {
        // Far above the cable solver's tolerance, small against the
        // curvature of the laws.
        let tolerance = self.controls.cable.temperature_tolerance_k;
        let reach = (1e5 * tolerance).clamp(1e-3, 0.1);
        let mut direction = vec![1.0; temperatures.len()];
        let mut spectral_radius = f64::INFINITY;
        let mut power_iterations = 0;
        loop {
            power_iterations += 1;
            let moved = |sign: f64| {
                let at: Vec<f64> = temperatures
                    .iter()
                    .zip(&direction)
                    .map(|(t, d)| (sign * reach).mul_add(*d, *t))
                    .collect();
                self.step(&at, false, cx).map(|step| step.next)
            };
            let (ahead, behind) = (moved(1.0)?, moved(-1.0)?);
            let product: Vec<f64> = ahead
                .iter()
                .zip(&behind)
                .map(|(a, b)| (a - b) / (2.0 * reach))
                .collect();
            // `direction` has a largest entry of 1, so this is the growth.
            let growth = product.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
            let settled = (growth - spectral_radius).abs() <= 1e-6 * growth + tolerance / reach;
            spectral_radius = growth;
            if settled || growth == 0.0 || power_iterations == MAX_GAIN_ITERATIONS {
                return Ok(IterationGain {
                    spectral_radius,
                    power_iterations,
                    settled: settled || growth == 0.0,
                });
            }
            direction = product.iter().map(|v| v / growth).collect();
        }
    }

    fn state(
        &self,
        temperatures: &[f64],
        step: Step,
        iterations: usize,
        remaining_change_k: f64,
    ) -> ElectrothermalState {
        let conductors = self
            .runs()
            .zip(temperatures)
            .zip(step.currents.iter().zip(&step.resistances))
            .map(
                |(
                    ((installation, cable, _, run), &temperature_k),
                    (&current_a, &resistance_ohm),
                )| {
                    ConductorState {
                        installation: installation.id.clone(),
                        cable: cable.to_string(),
                        element: run.element.clone(),
                        conductor: run.conductor,
                        current_a,
                        resistance_ohm,
                        temperature_k,
                    }
                },
            )
            .collect();
        ElectrothermalState {
            conductors,
            installations: step.installations,
            spec: step.spec,
            network: step.network,
            iterations,
            remaining_change_k,
        }
    }
}

fn names(conductors: &[PartConductor]) -> Vec<&str> {
    conductors.iter().map(|c| c.part.as_str()).collect()
}

/// A section with this heat in its conductors, W/m in their order.
fn in_section(
    section: &Section,
    conductors: &[PartConductor],
    heats: &[f64],
    cx: &Cx<'_>,
) -> Result<SectionReport, SectionError> {
    let heat: Vec<(&str, f64)> = names(conductors)
        .into_iter()
        .zip(heats.iter().copied())
        .collect();
    section.solve_signed(cx, &heat)
}

/// The hottest point of a part. The upper state adds the last change between
/// two meshes, whichever way it went.
fn hottest(report: &SectionReport, part: &str, upper: bool) -> Option<f64> {
    let found = report.parts.iter().find(|found| found.name == part)?;
    let mesh = if upper {
        found.mesh_change_k.abs()
    } else {
        0.0
    };
    Some(found.hottest_k + mesh)
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// A conductor's current: the larger of its two ends, which differ where a
/// branch has shunt admittance.
fn current(network: &NetworkReport, run: &ConductorRun) -> Result<f64, ElectrothermalError> {
    let undetermined = || ElectrothermalError::CurrentNotComputed {
        element: run.element.clone(),
    };
    let result = network
        .elements
        .iter()
        .find(|result| result.id == run.element)
        .ok_or_else(undetermined)?;
    let ElementCurrents::Computed(currents) = &result.currents else {
        return Err(undetermined());
    };
    let ends = currents.len() / 2;
    let largest = [run.conductor, ends + run.conductor]
        .into_iter()
        .filter_map(|terminal| currents.get(terminal))
        .map(|i| i.abs())
        .fold(f64::NAN, f64::max);
    if largest.is_finite() {
        Ok(largest)
    } else {
        Err(undetermined())
    }
}
