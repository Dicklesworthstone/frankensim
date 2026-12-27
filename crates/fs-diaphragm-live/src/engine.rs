//! The live voice: fs-couple's prepared exact-ZOH linear impact image, the
//! player's stick lifecycle, the energy ledger and Rayleigh radiation.
//!
//! Mechanics per step are EXACTLY `LinearImpactSystem::step` (the offline
//! `drum-modal` image). This module adds no integrator of its own. What it
//! owns is the honest bookkeeping around that owner in a never-ending live
//! session:
//!
//! - **One striker.** A strike launches the tip at the declared gap above the current
//!   membrane surface with the declared downward speed (kinetic energy, not a
//!   force pulse). After the tip has rebounded and separated by `catch_gap_m`
//!   the player catches it: the stick leaves the mechanical system and its
//!   remaining kinetic energy is booked as recovered by the player.
//! - **Re-strikes.** A strike requested while the tip is in contact waits
//!   until the tip separates (no stored contact energy is ever deleted); a
//!   strike requested while the stick is in free flight replaces it at once.
//! - **Recompilation.** Launch and catch recompile the linear image with the
//!   accepted head states carried over bit-for-bit. The sealed-air spring and
//!   the elastic contact have no hidden history, so nothing is reset.
//!
//! **The kernel mechanics** (`DiaphragmParams::mechanics = Kernel`, cargo feature
//! `kernel`). The same description ([`describe`]) is declared on fs-system's
//! composition kernel by fs-couple's `ImpactGraph` ([`compile_graph`]): the
//! stick a modal structure, both heads and the sealed air one exact
//! port-Hamiltonian owner, the tip fs-dcontact's contact interface on the
//! kernel's load line, the heat to a sink at the atmosphere's temperature.
//! The voice steps it, reads its state and its ledger, and rebuilds it on
//! launch and catch from the accepted head states, as above. The
//! microphones are one-way observers of the modal velocities under either
//! owner: neither couples radiation back into the heads. The kernel's
//! contact has no heat port, so these mechanics refuse a contact loss.

use crate::instrument::{HERTZ_ALPHA, Instrument};
use crate::params::{Mechanics, OUTPUT_RATE_HZ, Refusal};
use crate::surface::{Trace, radiation_samples, sphere_contact};
use fs_couple::modal_acoustic_time::{ModalAcousticState, ModalAcousticTimeBudget};
use fs_couple::pcm_wav::baffled::{BaffledPressure, RayleighMedium};
#[cfg(feature = "kernel")]
use fs_couple::render::plate::impact::graph::ImpactGraph;
use fs_couple::render::plate::impact::linear::{
    LinearImpactConfig, LinearImpactSystem, VolumeConnection,
};
use fs_couple::render::plate::impact::{BodyPotential, ImpactBody, VolumeSpring};
use fs_couple::render::schedule::force::coupled::{ModalCouplingConfig, PreparedModalBudget};
use fs_couple::render::schedule::force::coupled::contact::ModalContactConfig;
use fs_couple::render::schedule::force::coupled::contact::multiple::MultiContactConfig;
use fs_dcontact::Obstacle;
use fs_exec::CancelGate;
use fs_modal::time::ports::{ModalPort, interleaved_displacement};

/// A requested stroke: physical station and launch speed only.
#[derive(Debug, Clone, PartialEq)]
pub struct Strike {
    /// Station on the batter head [m], head-centred.
    pub position_m: [f64; 2],
    /// Downward launch speed of the tip [m/s].
    pub speed_m_s: f64,
    /// Batter modal participation at the station [1/sqrt(kg)].
    row: Vec<f64>,
}

/// The stick while it is part of the mechanical system (coordinate 0).
#[derive(Debug, Clone)]
struct Stick {
    position_m: [f64; 2],
    row: Vec<f64>,
    /// Projection of the last accepted state at the contact station.
    surface_m: f64,
}

/// Whole-session energy accounting [J]. Nothing here is corrected or clamped.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Ledger {
    /// Energy stored now: head strain/tension + kinetic, air spring, contact
    /// potential and the stick's kinetic energy while it is in the system.
    pub stored_j: f64,
    /// Cumulative modal-damping plus contact dissipation.
    pub dissipated_j: f64,
    /// Cumulative stick kinetic energy supplied by the player at launches.
    pub supplied_j: f64,
    /// Cumulative stick kinetic energy taken back by the player at catches.
    pub recovered_j: f64,
    /// stored - (supplied - recovered - dissipated): the uncorrected residual.
    pub balance_residual_j: f64,
    /// Largest single-step residual reported by the mechanics owner.
    pub max_step_residual_j: f64,
}

/// What `strike` did with the request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrikeOutcome {
    /// Launches at the next mechanical step.
    Queued,
    /// The tip is in contact; launches the moment it separates.
    DeferredUntilSeparation,
}

/// Read-only view for drawing. All values are accepted physical state.
#[derive(Debug, Clone, Default)]
pub struct Snapshot {
    /// Audio time rendered since the last (re)build [s].
    pub time_s: f64,
    /// Accepted mechanical steps since the last (re)build.
    pub mechanical_steps: u64,
    /// Energy ledger.
    pub ledger: Ledger,
    /// Stick is currently a body of the mechanical system.
    pub stick_present: bool,
    /// Tip is compressing the head (closure > 0).
    pub stick_in_contact: bool,
    /// A strike is waiting for launch.
    pub strike_pending: bool,
    /// Tip station [m] of the current (or last) strike.
    pub stick_xy_m: [f64; 2],
    /// Tip displacement, positive downward, 0 = undeformed head plane [m].
    pub stick_position_m: f64,
    /// Tip velocity, positive downward [m/s].
    pub stick_velocity_m_s: f64,
    /// Tip-into-membrane penetration [m] (0 when separated).
    pub penetration_m: f64,
    /// Elastic Hertz force K p^1.5 at the accepted endpoint [N].
    pub contact_force_n: f64,
    /// Sealed-air overpressure (K/V) * sum(area_i q_i) [Pa].
    pub cavity_pressure_pa: f64,
    /// Strikes launched since the last (re)build.
    pub strikes_launched: u64,
    /// Largest |pressure| at each microphone since the previous snapshot [Pa].
    pub peak_pa: [f64; 2],
    /// Output frames whose |pressure| exceeded full scale since the (re)build.
    pub clipped_frames: u64,
    /// Modal displacements, batter then resonant [m sqrt(kg)].
    pub q: Vec<f64>,
    /// Modal velocities, batter then resonant [m sqrt(kg)/s].
    pub v: Vec<f64>,
}

/// Counters from a benchmark render; wall time is measured by the caller.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BenchReport {
    /// Audio frames rendered.
    pub frames: usize,
    /// Mechanical steps taken.
    pub mechanical_steps: u64,
    /// Steps during which the stick was a body of the system.
    pub steps_with_stick: u64,
    /// Steps during which the tip was in contact.
    pub steps_in_contact: u64,
    /// Strikes launched.
    pub strikes: u64,
    /// Peak |pressure| at the batter microphone [Pa].
    pub peak_pa: f64,
    /// Final ledger.
    pub ledger: Ledger,
}

/// The reference's prepared work envelope (examples/percussion/mechanics.rs
/// `prepared_config` over main.rs `config`), at an explicit integer-Hz clock.
/// Only `max_modes`, `max_setup_terms` and the lifetime step budget differ:
/// they are admission ceilings for a wider optional window and an open-ended
/// session, not physical or numerical parameters.
#[must_use]
pub fn mechanics_config(rate_hz: u32, total_modes: usize) -> LinearImpactConfig {
    let maximum_energy_j = 20.0;
    LinearImpactConfig {
        sample_rate_hz: rate_hz,
        max_steps: 1u64 << 53,
        maximum_generalized_force: 1e6,
        component: ModalAcousticTimeBudget {
            maximum_total_energy_j: maximum_energy_j,
            ..ModalAcousticTimeBudget::audible_reference()
        },
        coupling: ModalCouplingConfig {
            max_modes: total_modes.max(64),
            max_connections: 8,
            max_setup_terms: 100_000,
            nyquist_guard_fraction: 0.9,
            maximum_total_energy_j: maximum_energy_j,
            maximum_abs_pressure_pa: 1e6,
            maximum_abs_connection_force_n: 1e5,
            solve_relative_tolerance: 1e-10,
            energy_absolute_tolerance_j: 1e-9,
            energy_relative_tolerance: 1e-6,
        },
        contact: ModalContactConfig {
            max_iterations: 100,
            maximum_force_n: 1e4,
            maximum_penetration_m: 0.01,
            force_absolute_tolerance_n: 1e-9,
            force_relative_tolerance: 1e-9,
        },
        multiple: MultiContactConfig { max_contacts: 32, max_sweeps: 100, max_setup_terms: 100_000 },
    }
}

fn mechanics_refusal(error: impl core::fmt::Display) -> Refusal {
    Refusal::new("mechanics_refused", error.to_string())
}

/// The instrument as the linear impact description both mechanics owners
/// take: its bodies, the stick's contact (if the stick is present), the
/// sealed air's volume spring, and the coordinate count.
pub struct Description {
    /// `[stick?, batter, resonant]`.
    pub bodies: Vec<ImpactBody>,
    /// The tip's Hertz obstacle, when the stick is present.
    pub contacts: Vec<Obstacle>,
    /// The sealed air between the heads.
    pub volumes: Vec<VolumeConnection>,
    /// Mechanical coordinates over all bodies.
    pub total: usize,
}

/// Describe the instrument with the given head and stick states.
///
/// Coordinate order matches the reference: `[stick?, batter modes, resonant
/// modes]`. `head_states` carries the batter then resonant coordinates.
/// `stick` supplies the tip's mass-normalized state and its batter row; the
/// contact row is `+1/sqrt(m)` on the stick and `-shape` on the batter modes,
/// so closure = tip displacement - membrane displacement, both positive down.
///
/// # Errors
/// A state or row that does not match the retained modes; the contact
/// owner's refusal.
pub fn describe(
    inst: &Instrument,
    head_states: &[ModalAcousticState],
    stick: Option<(ModalAcousticState, &[f64])>,
) -> Result<Description, Refusal> {
    let n0 = inst.heads[0].mode_count();
    let n1 = inst.heads[1].mode_count();
    if head_states.len() != n0 + n1 {
        return Err(Refusal::new("mechanics_refused", "head state does not match the retained modes"));
    }
    let lead = usize::from(stick.is_some());
    let total = lead + n0 + n1;
    let mut bodies = Vec::with_capacity(3);
    let mut contacts = Vec::new();
    if let Some((state, row)) = stick {
        if row.len() != n0 {
            return Err(Refusal::new("mechanics_refused", "strike row does not match the batter modes"));
        }
        let weight = 1.0 / inst.stick.effective_mass_kg.sqrt();
        bodies.push(ImpactBody {
            potential: BodyPotential::Linear(vec![0.0]),
            initial: vec![state],
            damping_per_s: vec![0.0],
        });
        contacts.push(sphere_contact(
            total,
            Trace { offset: 0, coefficients: &[weight] },
            Trace { offset: 1, coefficients: row },
            inst.params.striker.effective_modulus_pa,
            inst.params.striker.tip_radius_m,
            inst.params.contact_loss_s_m,
        )?);
    }
    let mut offset = 0;
    for head in &inst.heads {
        let count = head.mode_count();
        bodies.push(ImpactBody {
            potential: BodyPotential::Linear(head.omegas.clone()),
            initial: head_states[offset..offset + count].to_vec(),
            damping_per_s: head.damping_per_s.clone(),
        });
        offset += count;
    }
    let mut areas = vec![0.0; lead];
    areas.extend(inst.compression_areas());
    let volume = VolumeSpring {
        bulk_modulus_pa: inst.params.bulk_modulus_pa(),
        volume_m3: inst.params.volume_m3(),
        areas,
    };
    let reference_area_m2 = core::f64::consts::PI * inst.params.radius_m * inst.params.radius_m;
    Ok(Description {
        bodies,
        contacts,
        volumes: vec![VolumeConnection { spring: volume, reference_area_m2 }],
        total,
    })
}

/// Conservative prepared-network budget covering the drum's retained mode
/// window (up to 128 modes). Preparation uses one input-independent exact-ZOH
/// transition and upper-triangle blocked loss Gramians instead of rebuilding
/// per-force matrix exponentials during contact.
fn prepared_modal_budget(total_modes: usize) -> PreparedModalBudget {
    let max_modes = total_modes.max(64);
    let d = (3 * max_modes) as u64;
    let max_dense_bytes = ((d * d) as usize).saturating_mul(256).saturating_mul(8);
    let max_multiply_terms = d.saturating_pow(3).saturating_mul(1_500);
    PreparedModalBudget {
        max_modes,
        max_dense_bytes,
        max_multiply_terms,
    }
}

/// Compile the instrument into fs-couple's prepared linear impact image
/// ([`describe`] for the arguments), using the prepared exact-ZOH modal bank
/// (`PreparedModalBudget` + `sums_by_rows`) and safeguarded-secant contact
/// probing.
///
/// # Errors
/// Any refusal of the modal, coupling or contact owners.
pub fn compile_system(
    inst: &Instrument,
    rate_hz: u32,
    head_states: &[ModalAcousticState],
    stick: Option<(ModalAcousticState, &[f64])>,
    gate: &CancelGate,
) -> Result<LinearImpactSystem, Refusal> {
    let d = describe(inst, head_states, stick)?;
    LinearImpactSystem::new_prepared(
        d.bodies,
        d.contacts,
        d.volumes,
        Vec::new(),
        mechanics_config(rate_hz, d.total),
        prepared_modal_budget(d.total),
        true,
        gate,
    )
    .map_err(mechanics_refusal)
}

/// Declare the same description on the composition kernel: fs-couple's
/// `ImpactGraph`, the heat to a sink at the atmosphere's temperature
/// ([`describe`] for the arguments).
///
/// # Errors
/// Any refusal of the graph's parts or the kernel, a contact loss among
/// them.
#[cfg(feature = "kernel")]
pub fn compile_graph(
    inst: &Instrument,
    rate_hz: u32,
    head_states: &[ModalAcousticState],
    stick: Option<(ModalAcousticState, &[f64])>,
    gate: &CancelGate,
) -> Result<ImpactGraph, Refusal> {
    let d = describe(inst, head_states, stick)?;
    ImpactGraph::new(
        d.bodies,
        d.contacts,
        d.volumes,
        mechanics_config(rate_hz, d.total),
        inst.params.atmosphere.state().temperature,
        gate,
    )
    .map_err(mechanics_refusal)
}

/// What one mechanical step did to the ledger [J].
struct StepEnergy {
    stored_j: f64,
    dissipated_j: f64,
    supplied_j: f64,
    residual_j: f64,
}

/// The owner that steps a voice's mechanics (`DiaphragmParams::mechanics`).
// One owner per voice, moved only when a launch or catch rebuilds it, so the
// module's larger image stays inline rather than behind a box on every step.
#[allow(clippy::large_enum_variant)]
enum Owner {
    Module(LinearImpactSystem),
    #[cfg(feature = "kernel")]
    Kernel(ImpactGraph),
}

impl Owner {
    fn compile(
        inst: &Instrument,
        rate_hz: u32,
        head_states: &[ModalAcousticState],
        stick: Option<(ModalAcousticState, &[f64])>,
        gate: &CancelGate,
    ) -> Result<Self, Refusal> {
        match inst.params.mechanics {
            Mechanics::Module => {
                compile_system(inst, rate_hz, head_states, stick, gate).map(Self::Module)
            }
            #[cfg(feature = "kernel")]
            Mechanics::Kernel => {
                compile_graph(inst, rate_hz, head_states, stick, gate).map(Self::Kernel)
            }
            #[cfg(not(feature = "kernel"))]
            Mechanics::Kernel => Err(crate::params::kernel_unavailable()),
        }
    }

    /// Accepted interleaved q/v in the description's coordinate order.
    fn state(&self) -> &[f64] {
        match self {
            Self::Module(system) => system.state(),
            #[cfg(feature = "kernel")]
            Self::Kernel(graph) => graph.state(),
        }
    }

    fn mode_count(&self) -> usize {
        match self {
            Self::Module(system) => system.mode_count(),
            #[cfg(feature = "kernel")]
            Self::Kernel(graph) => graph.mode_count(),
        }
    }

    /// Energy stored now: the last step's, or the build's before a step.
    fn stored_energy_j(&self) -> f64 {
        match self {
            Self::Module(system) => system.frame().stored_energy_j,
            #[cfg(feature = "kernel")]
            Self::Kernel(graph) => graph.frame().stored_energy_j,
        }
    }

    /// One step; `force` is the module's external generalized force (always
    /// zero here; the kernel's graph declares none).
    fn step(&mut self, force: &[f64], gate: &CancelGate) -> Result<StepEnergy, Refusal> {
        match self {
            Self::Module(system) => {
                let f = system.step(force, gate).map_err(mechanics_refusal)?;
                Ok(StepEnergy {
                    stored_j: f.stored_energy_j,
                    dissipated_j: f.dissipated_energy_j,
                    supplied_j: f.supplied_work_j,
                    residual_j: f.balance_residual_j,
                })
            }
            #[cfg(feature = "kernel")]
            Self::Kernel(graph) => {
                let f = graph.step(gate).map_err(mechanics_refusal)?;
                Ok(StepEnergy {
                    stored_j: f.stored_energy_j,
                    dissipated_j: f.dissipated_energy_j,
                    supplied_j: 0.0,
                    residual_j: f.balance_residual_j,
                })
            }
        }
    }
}

fn microphone(inst: &Instrument, head: usize, rate_hz: u32) -> Result<BaffledPressure, Refusal> {
    let h = &inst.heads[head];
    let count = h.mode_count();
    // Outward normal velocity: the batter radiates upward (coordinates are
    // positive DOWNWARD, hence -phi); the resonant head radiates downward (+phi).
    let sign = if head == 0 { -1.0 } else { 1.0 };
    let surface = radiation_samples(&inst.nodes, &inst.nodal_area_m2, &h.node_shapes, count, sign)?;
    let position = if head == 0 { inst.params.mic_batter_m } else { inst.params.mic_resonant_m };
    BaffledPressure::new_multirate(
        &surface,
        count,
        rate_hz,
        OUTPUT_RATE_HZ,
        position,
        RayleighMedium { density: inst.params.atmosphere.state().density,
            sound_speed: inst.params.atmosphere.state().sound_speed },
    )
    .map_err(|e| Refusal::new("radiation_refused", e))
}

/// One running instrument state at one mechanical rate.
pub struct Voice {
    substeps: usize,
    rate_hz: u32,
    n0: usize,
    n1: usize,
    system: Owner,
    stick: Option<Stick>,
    pending: Option<Strike>,
    last_xy_m: [f64; 2],
    mics: [BaffledPressure; 2],
    traces: [Vec<f64>; 2],
    force: Vec<f64>,
    gate: CancelGate,
    ledger: Ledger,
    frames: u64,
    steps: u64,
    steps_with_stick: u64,
    steps_in_contact: u64,
    strikes: u64,
    peak_pa: [f64; 2],
    clipped: u64,
    halted: Option<Refusal>,
    sqrt_mass: f64,
    areas: Vec<f64>,
    pressure_per_volume: f64,
}

impl Voice {
    /// A silent instrument at rest, compiled at `48 kHz * substeps`.
    ///
    /// # Errors
    /// Clock admission or any owner refusal.
    pub fn new(inst: &Instrument, substeps: usize) -> Result<Self, Refusal> {
        if !matches!(substeps, 1 | 2 | 4 | 8 | 16) {
            return Err(Refusal::new("bad_parameter", "substeps must be 1, 2, 4, 8 or 16"));
        }
        let rate_hz = OUTPUT_RATE_HZ * substeps as u32;
        if inst.params.band_high_hz / f64::from(rate_hz) >= 0.45 {
            return Err(Refusal::new("nyquist_guard", "declared head window crosses the mechanical Nyquist guard"));
        }
        let n0 = inst.heads[0].mode_count();
        let n1 = inst.heads[1].mode_count();
        let gate = CancelGate::new_clock_free();
        let rest = vec![ModalAcousticState::default(); n0 + n1];
        let system = Owner::compile(inst, rate_hz, &rest, None, &gate)?;
        let mics = [microphone(inst, 0, rate_hz)?, microphone(inst, 1, rate_hz)?];
        Ok(Self {
            substeps,
            rate_hz,
            n0,
            n1,
            force: vec![0.0; system.mode_count()],
            system,
            stick: None,
            pending: None,
            last_xy_m: [0.0; 2],
            mics,
            traces: [vec![0.0; substeps * n0], vec![0.0; substeps * n1]],
            gate,
            ledger: Ledger::default(),
            frames: 0,
            steps: 0,
            steps_with_stick: 0,
            steps_in_contact: 0,
            strikes: 0,
            peak_pa: [0.0; 2],
            clipped: 0,
            halted: None,
            sqrt_mass: inst.stick.effective_mass_kg.sqrt(),
            areas: inst.compression_areas(),
            pressure_per_volume: inst.params.bulk_modulus_pa() / inst.params.volume_m3(),
        })
    }

    /// Mechanical steps per audio frame.
    #[must_use]
    pub const fn substeps(&self) -> usize {
        self.substeps
    }
    /// Mechanical rate [Hz].
    #[must_use]
    pub const fn mechanical_rate_hz(&self) -> u32 {
        self.rate_hz
    }
    /// The refusal that stopped this voice, if any. A halted voice is silent.
    #[must_use]
    pub const fn halted(&self) -> Option<&Refusal> {
        self.halted.as_ref()
    }
    /// Anti-alias (decimator) latency of each microphone, in 48 kHz frames.
    #[must_use]
    pub fn filter_delay_frames(&self) -> [f64; 2] {
        [self.mics[0].filter_delay_samples(), self.mics[1].filter_delay_samples()]
    }
    /// Acoustic travel-time support (nearest, farthest surface point) of each
    /// microphone, in 48 kHz frames. Physical propagation, not processing lag.
    #[must_use]
    pub fn travel_delay_frames(&self) -> [(usize, usize); 2] {
        [self.mics[0].delay_samples, self.mics[1].delay_samples]
    }
    /// Multiply-adds per audio frame spent in both microphones.
    #[must_use]
    pub fn radiation_multiply_adds(&self) -> usize {
        self.mics[0].multiply_adds_per_sample() + self.mics[1].multiply_adds_per_sample()
    }

    /// Request a stroke. Admission (station on the head, speed in range)
    /// happens here; the launch happens inside the mechanical clock.
    ///
    /// # Errors
    /// `strike_outside_head`, `strike_speed`, `mechanics_refused` for a
    /// mismatched surface basis, or `halted`.
    pub fn strike(
        &mut self,
        inst: &Instrument,
        position_m: [f64; 2],
        speed_m_s: f64,
    ) -> Result<StrikeOutcome, Refusal> {
        if let Some(refusal) = &self.halted {
            return Err(Refusal::new("halted", format!("the voice stopped on a refusal ({refusal}); reset or rebuild first")));
        }
        // The reference admits 0..=20 m/s; zero launches no stroke, so the
        // live engine asks for a strictly positive speed.
        if !speed_m_s.is_finite() || speed_m_s <= 0.0 || speed_m_s > 20.0 {
            return Err(Refusal::new("strike_speed", "strike speed must be finite in (0, 20] m/s"));
        }
        let row = inst.batter_shapes_at(position_m)?;
        if row.len() != self.n0 {
            return Err(mechanics_refusal(
                "strike row does not match the active surface",
            ));
        }
        let outcome = if self.stick.is_some() && self.closure().0 > 0.0 {
            StrikeOutcome::DeferredUntilSeparation
        } else {
            StrikeOutcome::Queued
        };
        self.pending = Some(Strike { position_m, speed_m_s, row });
        Ok(outcome)
    }

    /// (closure [m], tip velocity [m/s]) of the present stick; closure > 0 is
    /// penetration, closure < 0 is the open gap. (0, 0) without a stick.
    fn closure(&self) -> (f64, f64) {
        let Some(stick) = &self.stick else { return (0.0, 0.0) };
        let state = self.system.state();
        let tip = state[0] / self.sqrt_mass;
        (tip - stick.surface_m, state[1] / self.sqrt_mass)
    }

    fn head_states(&self) -> Vec<ModalAcousticState> {
        let lead = usize::from(self.stick.is_some());
        let state = self.system.state();
        (0..self.n0 + self.n1)
            .map(|i| ModalAcousticState {
                displacement_m_sqrt_kg: state[2 * (lead + i)],
                velocity_m_sqrt_kg_per_s: state[2 * (lead + i) + 1],
            })
            .collect()
    }

    /// The player takes the departing stick out of the system.
    fn catch(&mut self, inst: &Instrument) -> Result<(), Refusal> {
        if self.stick.is_none() {
            return Ok(());
        }
        let velocity = self.system.state()[1];
        let heads = self.head_states();
        let system = Owner::compile(inst, self.rate_hz, &heads, None, &self.gate)?;
        // Mass-normalized coordinate: kinetic energy is v^2 / 2 exactly.
        self.ledger.recovered_j += 0.5 * velocity * velocity;
        self.system = system;
        self.stick = None;
        self.force = vec![0.0; self.system.mode_count()];
        self.ledger.stored_j = self.system.stored_energy_j();
        Ok(())
    }

    /// Release at the declared clearance above the current membrane surface.
    fn launch(&mut self, inst: &Instrument, strike: Strike) -> Result<(), Refusal> {
        let heads = self.head_states();
        let surface_m = ModalPort::new(&strike.row)
            .and_then(|port| port.displacement(&heads[..self.n0]))
            .map_err(mechanics_refusal)?;
        let tip = ModalAcousticState {
            displacement_m_sqrt_kg: (surface_m - inst.params.striker.launch_gap_m) * self.sqrt_mass,
            velocity_m_sqrt_kg_per_s: strike.speed_m_s * self.sqrt_mass,
        };
        let system = Owner::compile(inst, self.rate_hz, &heads, Some((tip, &strike.row)), &self.gate)?;
        self.ledger.supplied_j += 0.5 * tip.velocity_m_sqrt_kg_per_s * tip.velocity_m_sqrt_kg_per_s;
        self.system = system;
        self.force = vec![0.0; self.system.mode_count()];
        self.last_xy_m = strike.position_m;
        self.stick = Some(Stick {
            position_m: strike.position_m,
            row: strike.row,
            surface_m,
        });
        self.strikes += 1;
        self.ledger.stored_j = self.system.stored_energy_j();
        Ok(())
    }

    fn mechanical_step(&mut self, inst: &Instrument) -> Result<(), Refusal> {
        if self.stick.is_some() {
            let (closure, tip_velocity) = self.closure();
            if closure <= 0.0 {
                if let Some(strike) = self.pending.take() {
                    self.catch(inst)?;
                    self.launch(inst, strike)?;
                } else if -closure >= inst.params.catch_gap_m && tip_velocity < 0.0 {
                    self.catch(inst)?;
                }
            } else {
                self.steps_in_contact += 1;
            }
        } else if let Some(strike) = self.pending.take() {
            self.launch(inst, strike)?;
        }
        let step = self.system.step(&self.force, &self.gate)?;
        self.steps += 1;
        if self.stick.is_some() {
            self.steps_with_stick += 1;
        }
        self.ledger.stored_j = step.stored_j;
        self.ledger.dissipated_j += step.dissipated_j;
        // No external generalized force is ever applied; kept for closure.
        self.ledger.supplied_j += step.supplied_j;
        self.ledger.max_step_residual_j =
            self.ledger.max_step_residual_j.max(step.residual_j.abs());
        if let Some(stick) = &mut self.stick {
            // Skip the tip pair and stop at the end of the struck surface.
            let surface = &self.system.state()[2..2 * (1 + self.n0)];
            stick.surface_m =
                interleaved_displacement(&stick.row, surface).map_err(mechanics_refusal)?;
        }
        Ok(())
    }

    fn render_frame(&mut self, inst: &Instrument) -> Result<[f64; 2], Refusal> {
        for step in 0..self.substeps {
            self.mechanical_step(inst)?;
            let lead = usize::from(self.stick.is_some());
            let state = self.system.state();
            let (n0, n1) = (self.n0, self.n1);
            for i in 0..n0 {
                self.traces[0][step * n0 + i] = state[2 * (lead + i) + 1];
            }
            for i in 0..n1 {
                self.traces[1][step * n1 + i] = state[2 * (lead + n0 + i) + 1];
            }
        }
        let [a, b] = &mut self.mics;
        let pressure = BaffledPressure::step_group([(a, &self.traces[0]), (b, &self.traces[1])])
            .map_err(|e| Refusal::new("radiation_refused", e))?;
        self.frames += 1;
        Ok(pressure)
    }

    /// Render microphone pressure [Pa] for both microphones (batter side,
    /// resonant side). On a refusal the voice halts and the remaining frames
    /// are exact zeros: silence, never a held or faded sample.
    ///
    /// # Errors
    /// Unequal lengths return silence without stepping. A solver refusal
    /// halts the voice and is also retained in `halted()`.
    pub fn render_pa(
        &mut self,
        inst: &Instrument,
        batter: &mut [f64],
        resonant: &mut [f64],
    ) -> Result<(), Refusal> {
        batter.fill(0.0);
        resonant.fill(0.0);
        if batter.len() != resonant.len() {
            return Err(Refusal::new(
                "channel_length",
                "microphone buffers must have equal lengths",
            ));
        }
        self.render_block(inst, batter.len(), |i, [a, b]| {
            batter[i] = a;
            resonant[i] = b;
            Ok(())
        })
    }

    /// Both sinks start silent. Meter each accepted pressure pair before
    /// converting it, and publish both channels together or neither.
    pub(crate) fn render_block(
        &mut self,
        inst: &Instrument,
        frames: usize,
        mut write: impl FnMut(usize, [f64; 2]) -> Result<(), Refusal>,
    ) -> Result<(), Refusal> {
        if self.halted.is_some() {
            return Ok(());
        }
        let full_scale = inst.params.full_scale_pa;
        for frame in 0..frames {
            let result = self.render_frame(inst).and_then(|[a, b]| {
                self.peak_pa[0] = self.peak_pa[0].max(a.abs());
                self.peak_pa[1] = self.peak_pa[1].max(b.abs());
                if a.abs() > full_scale || b.abs() > full_scale {
                    self.clipped += 1;
                }
                write(frame, [a, b])
            });
            if let Err(refusal) = result {
                self.halted = Some(refusal.clone());
                return Err(refusal);
            }
        }
        Ok(())
    }

    /// Current ledger with the uncorrected whole-session residual.
    #[must_use]
    pub fn ledger(&self) -> Ledger {
        let mut ledger = self.ledger;
        ledger.balance_residual_j =
            ledger.stored_j - (ledger.supplied_j - ledger.recovered_j - ledger.dissipated_j);
        ledger
    }

    /// Accepted modal (displacement, velocity) of batter then resonant modes.
    #[must_use]
    pub fn modal_state(&self) -> (Vec<f64>, Vec<f64>) {
        let lead = usize::from(self.stick.is_some());
        let state = self.system.state();
        let count = self.n0 + self.n1;
        let mut q = Vec::with_capacity(count);
        let mut v = Vec::with_capacity(count);
        for i in 0..count {
            q.push(state[2 * (lead + i)]);
            v.push(state[2 * (lead + i) + 1]);
        }
        (q, v)
    }

    /// Accepted state for drawing. Resets the per-snapshot pressure peaks.
    pub fn snapshot(&mut self, inst: &Instrument) -> Snapshot {
        let (q, v) = self.modal_state();
        let state = self.system.state();
        let volume: f64 = self.areas.iter().zip(&q).map(|(a, q)| a * q).sum();
        let (closure, tip_velocity) = self.closure();
        let penetration = if self.stick.is_some() { closure.max(0.0) } else { 0.0 };
        let snapshot = Snapshot {
            time_s: self.frames as f64 / f64::from(OUTPUT_RATE_HZ),
            mechanical_steps: self.steps,
            ledger: self.ledger(),
            stick_present: self.stick.is_some(),
            stick_in_contact: penetration > 0.0,
            strike_pending: self.pending.is_some(),
            stick_xy_m: self.stick.as_ref().map_or(self.last_xy_m, |s| s.position_m),
            stick_position_m: if self.stick.is_some() { state[0] / self.sqrt_mass } else { 0.0 },
            stick_velocity_m_s: tip_velocity,
            penetration_m: penetration,
            contact_force_n: inst.stick.hertz_stiffness * penetration.powf(HERTZ_ALPHA),
            cavity_pressure_pa: self.pressure_per_volume * volume,
            strikes_launched: self.strikes,
            peak_pa: self.peak_pa,
            clipped_frames: self.clipped,
            q,
            v,
        };
        self.peak_pa = [0.0; 2];
        snapshot
    }

    /// Render `frames` audio frames with a stroke every `strike_interval`
    /// frames (0 = a single stroke at the start). The caller times this call.
    ///
    /// # Errors
    /// Any refusal while building or rendering.
    pub fn bench(
        inst: &Instrument, substeps: usize, frames: usize, strike_interval: usize,
        position_m: [f64; 2], speed_m_s: f64,
    ) -> Result<BenchReport, Refusal> {
        let mut voice = Self::new(inst, substeps)?;
        let mut peak = 0.0_f64;
        for frame in 0..frames {
            if frame == 0 || (strike_interval > 0 && frame % strike_interval == 0) {
                voice.strike(inst, position_m, speed_m_s)?;
            }
            let [batter, _] = voice.render_frame(inst)?;
            peak = peak.max(batter.abs());
        }
        Ok(BenchReport {
            frames,
            mechanical_steps: voice.steps,
            steps_with_stick: voice.steps_with_stick,
            steps_in_contact: voice.steps_in_contact,
            strikes: voice.strikes,
            peak_pa: peak,
            ledger: voice.ledger(),
        })
    }
}
