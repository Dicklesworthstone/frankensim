//! Single and symmetric double reeds on a variable-section air column.
//! The normal chart is a set of open branches. No oscillator follows a score.
#![deny(unsafe_code)]
mod air;
// The direct-contact binary is a player for a separate acoustic solver.
// Do not pull the other instrument exports and their static data into it.
#[cfg(all(target_arch = "wasm32", not(feature = "direct-contact")))]
mod audition;
#[cfg(all(
    target_arch = "wasm32",
    feature = "fine-grid",
    not(any(
        feature = "direct-contact",
        feature = "valve-player",
        feature = "folded-player"
    ))
))]
mod axial_packet;
mod bell;
mod bending;
mod blade;
#[cfg(any(all(target_arch = "wasm32", not(feature = "fine-grid")), test))]
mod field;
#[cfg(all(target_arch = "wasm32", not(feature = "fine-grid")))]
mod instance;
#[cfg(any(target_arch = "wasm32", feature = "fine-grid", test))]
mod intake;
mod jet;
#[cfg(all(
    feature = "fine-grid",
    any(test, not(target_arch = "wasm32"), not(feature = "direct-contact"))
))]
mod keybank;
mod mutual;
pub mod profile;
mod receiver;
mod reed;
#[cfg(all(
    feature = "fine-grid",
    any(test, not(target_arch = "wasm32"), not(feature = "direct-contact"))
))]
mod respiratory;
mod slot;
#[cfg(all(
    feature = "valve-player",
    any(test, all(target_arch = "wasm32", not(feature = "direct-contact")))
))]
mod valve_packet;
#[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
mod widening;
#[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
pub use respiratory::Performer;
#[cfg(all(target_arch = "wasm32", not(feature = "fine-grid")))]
mod wasm;
// Share the audition observer without linking the native instrument engine.
#[cfg(any(target_arch = "wasm32", feature = "fine-grid"))]
#[path = "../../fs-aeroac/src/room.rs"]
pub mod room;

pub use air::Airway;
use air::{Airways, Column};
pub use blade::Blade;
use profile::{Gas, HOLES, Profile};
use receiver::Receiver;
pub use reed::Reading;
use reed::Reed;

pub const SAMPLE_RATE: usize = 48_000;
pub const BLOCK: usize = 128;
// Ordinarily refine space and time together. The optional browser clock
// spends the remaining Courant margin on the same fine mesh. Exercise it
// in native unit tests too. Keep the native 288 kHz recording format fixed.
const RESOLUTION: usize = if cfg!(feature = "fine-grid")
    && !cfg!(all(
        target_arch = "wasm32",
        any(
            feature = "valve-interactive",
            feature = "folded-interactive"
        ),
        not(any(feature = "five-substeps", feature = "direct-contact"))
    )) {
    2
} else {
    1
};
pub const CELLS: usize = 152 * RESOLUTION;
const STEPS: usize = if cfg!(all(
    feature = "five-substeps",
    any(target_arch = "wasm32", test)
)) {
    5
} else {
    3 * RESOLUTION
};
const DT: f64 = 1.0 / (SAMPLE_RATE * STEPS) as f64;

/// A measured control interval, independent of the audio packet size.
/// Use the original knots and an absolute sample offset even on a split.
#[derive(Clone, Copy)]
struct Drive {
    period: u32,
    pressure: [f64; 2],
    opening: [f64; 2],
}

impl Drive {
    fn at(self, frame: u32, step: usize) -> (f64, f64) {
        let t =
            (frame as f64 * STEPS as f64 + step as f64 + 0.5) / (self.period as f64 * STEPS as f64);
        let interpolate = |[a, b]: [f64; 2]| a + t * (b - a);
        (interpolate(self.pressure), interpolate(self.opening))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Voicing {
    Reservoir,
    // Kaburagi et al., participant A, long measurement tube.
    Open,
    Mid,
    High,
    Aw,
    Ee,
    AShortLow,
    AShortMid,
    AShortHigh,
    BShortLow,
    BShortMid,
    BShortHigh,
    BLongLow,
    BLongMid,
    BLongHigh,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ReedModel {
    /// Chatziioannou and van Walstijn (2009), Table 1.
    Reference,
    /// Worman mechanical coefficients in Gaillard et al. (2024), Table A7.
    Firm,
    /// Experimental 34-section beam, wet cane on the V12 geometry.
    Bending,
    /// Effective rectangular sections of a Rico Plasticover No. 2.
    Plasticover,
    /// Forestone synthetic clarinet reed, 1D model in Yoshinaga et al. (2024).
    Forestone,
}

impl ReedModel {
    fn distributed(self) -> bool {
        matches!(self, Self::Bending | Self::Plasticover | Self::Forestone)
    }
}

#[derive(Clone, Copy)]
pub enum PadModel {
    /// Comparison without the acoustic load of an overhead disk.
    Unloaded,
    /// Full curtain area equals the chimney area, at least 1 mm clearance.
    EqualArea,
    /// Raise the pad by one chimney radius.
    High,
}

#[derive(Clone, Copy)]
pub struct Setup {
    pub description: profile::Description,
    pub barrel_pull: bool,
    pub tapered_chamber: bool,
    pub reed_model: ReedModel,
    /// Distance behind the tip to the centre of the lip patch, in metres.
    /// None retains the reed model's original placement. Beams only.
    pub lip_center_m: Option<f64>,
    pub tapered_reed: bool,
    pub moving_reed: bool,
    pub tongue_load: bool,
    pub corrected_holes: bool,
    /// Retarded free-space pressure exchange between tone holes.
    pub interaction: bool,
    pub broadband_bell: bool,
    pub directional: bool,
    pub pads: PadModel,
    pub side_loss: bool,
    pub room_air: bool,
    pub microphone_m: f64,
    pub voicing: Voicing,
    /// Extend MRI profiles through a symmetric bronchial tree with
    /// yielding walls and a compliant lung termination.
    pub mri_airway: bool,
    pub unsteady: bool,
    pub separated_jet: bool,
    /// Include the two lateral gaps upstream of lower-lip contact.
    pub side_rails: bool,
    pub turbulence: bool,
}

impl Default for Setup {
    fn default() -> Self {
        Self {
            description: profile::ORIGINAL,
            barrel_pull: false,
            tapered_chamber: false,
            reed_model: ReedModel::Reference,
            lip_center_m: None,
            tapered_reed: true,
            moving_reed: true,
            tongue_load: true,
            corrected_holes: true,
            interaction: false,
            broadband_bell: true,
            directional: true,
            pads: PadModel::Unloaded,
            side_loss: false,
            room_air: false,
            microphone_m: 0.5,
            voicing: Voicing::Open,
            mri_airway: false,
            unsteady: true,
            separated_jet: false,
            side_rails: false,
            turbulence: true,
        }
    }
}

#[derive(Copy, Clone, Default, Debug)]
pub struct Sample {
    pub microphone: f64,
    /// Second simultaneous observer 45 cm from the bell, broadside, Pa.
    pub broadside: f64,
    /// Movable microphone (coherent sum, bell contribution), Pa.
    pub spot: (f64, f64),
    /// Stationary stand relative to the moving instrument. Mirrors the
    /// side receiver when no camera motion has been supplied.
    pub stand: (f64, f64),
    /// Bell contributions at the two receivers in the same order, Pa.
    pub bell_pressure: [f64; 2],
    pub inlet: f64,
    pub breath: f64,
    pub mouth: f64,
    pub fluctuation: f64,
    /// Mean W over this output frame from products at the integration
    /// clock. Pressure work on the blades, pressure work entering the
    /// column, and blade damping dissipation.
    pub power: [f64; 3],
    pub reed: Reading,
    pub bell_flow: f64,
}

pub struct Voice {
    pub geometry: Profile,
    column: Column,
    reed: Reed,
    tract: Airways,
    jet: Option<jet::Jet>,
    /// Pressure of the jet's turbulence at each place where it acts, Pa.
    eddies: Vec<f64>,
    receiver: receiver::Spot,
    sources: Option<receiver::Outlets>,
    broadside: Receiver,
    spot: receiver::Spot,
    stand: Option<receiver::Stand>,
    lifts: [f64; HOLES],
    travel: [f64; HOLES],
    shade: Option<(usize, f64)>,
    failed: bool,
    pads: u32,
    pressure: f64,
    pressure_step: f64,
    /// Pa, where the fall that is under way began.
    falls_from: f64,
    target: f64,
    opening: f64,
    target_opening: f64,
    support: f64,
    target_support: f64,
    support_limit: f64,
    tongue: f64,
    tongue_target: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    Distance,
    Reed,
    Pads,
    Pressure,
    Opening,
    Tongue,
    NonConvergent,
}

impl Voice {
    /// Loaded interval on a distributed blade, in metres from the tip.
    pub fn lip_patch(&self) -> Option<[f64; 2]> {
        self.reed.beam.as_ref().map(|b| [b.lip_start, b.lip_end])
    }

    pub fn new(setup: Setup) -> Result<Self, Refusal> {
        Self::build::<true>(setup)
    }

    fn build<const FULL: bool>(setup: Setup) -> Result<Self, Refusal> {
        // These options describe a facing, a pullable barrel, or an
        // exterior kernel whose time grid cannot admit sub-mm outlets.
        // Retain the fine grid requirement of the straight, short
        // double-reed columns. The longer folded duct admits a synchronous
        // step even in its shortest vent on the interactive mesh.
        let coarse_pair = setup.description.paired()
            && RESOLUTION < 2
            && !(cfg!(feature = "folded-interactive") && setup.description.folded());
        if (setup.description.paired() || setup.description.single_flap())
            && (coarse_pair
                || setup.barrel_pull
                || setup.tapered_chamber
                || setup.tapered_reed
                || setup.side_rails
                || setup.interaction
                || setup.reed_model != ReedModel::Reference
                || !setup.moving_reed)
        {
            return Err(Refusal::Reed);
        }
        if !(0.2..=3.0).contains(&setup.microphone_m) {
            return Err(Refusal::Distance);
        }
        if setup.reed_model.distributed() && (!setup.tapered_reed || !setup.moving_reed) {
            return Err(Refusal::Reed);
        }
        if setup.lip_center_m.is_some() && !setup.reed_model.distributed() {
            return Err(Refusal::Reed);
        }
        let mut geometry = setup.description.lower(setup.barrel_pull);
        match setup.reed_model {
            ReedModel::Plasticover => geometry.blade.select_cut(blade::Cut::Plasticover),
            ReedModel::Forestone => geometry.blade.select_cut(blade::Cut::Forestone),
            _ => {}
        }
        if setup.tapered_chamber {
            geometry.resolve_chamber();
        }
        geometry.set_rise(setup.pads);
        let mut column = Column::new(&geometry, CELLS, DT, setup);
        let gas = if setup.room_air {
            Gas::room()
        } else {
            geometry.medium(0.0)
        };
        let reed = Reed::new(&geometry, gas, DT, setup).ok_or(Refusal::Reed)?;
        let tract = Airways::new::<FULL>(gas, DT, setup.voicing, setup.mri_airway);
        // Eddies form where the jet mixes and push on the air there. Where
        // that pocket is resolved the force belongs to its cells, in equal
        // independent parts, and the entering stream meets the part it
        // crosses. Otherwise all of it stands in the slit, whose high
        // impedance lets little of it out.
        let pocket = column.pocket();
        let eddies = vec![0.; pocket.max(1)];
        let crossing = pocket as f64 * geometry.length / CELLS as f64 / gas.c();
        let jet = setup.turbulence.then(|| {
            column.expose(pocket);
            jet::Jet::new(&geometry, gas.density, eddies.len(), crossing)
        });
        let receiver = receiver::Spot::at(&geometry, [setup.microphone_m, 0.], setup.directional);
        // MIPCAT reports a stand 45 cm away at bell height. A perpendicular
        // axis is an approximation because the instrument's inclination varies.
        let broadside = Receiver::new(&geometry, 0., 0.45, FULL && setup.directional);
        let spot = receiver::Spot::new(&geometry, FULL && setup.directional);
        let shaped = geometry.edge[0] > 0. || geometry.arch.is_some();
        Ok(Self {
            support_limit: if shaped {
                1. + setup.description.clamp_travel_mm()
            } else {
                1.
            },
            geometry,
            column,
            receiver,
            sources: None,
            broadside,
            spot,
            stand: None,
            tract,
            jet,
            eddies,
            pads: 0,
            lifts: [0.0; HOLES],
            pressure: 0.0,
            target: 0.0,
            pressure_step: 0.0,
            falls_from: 0.0,
            travel: [0.0; HOLES],
            shade: None,
            failed: false,
            opening: reed.rest,
            target_opening: reed.rest,
            support: 0.,
            target_support: 0.,
            reed,
            tongue: 0.0,
            tongue_target: 0.0,
        })
    }

    /// Load between the card's two embouchure measurements or estimates.
    /// This changes the vibrating part of the blade. Opening and tongue
    /// force remain independent gestures. Zero keeps the reference load.
    /// On a finite edge the part above one is extra clamp travel in mm,
    /// limited by the description.
    pub fn lip_support(&mut self, fraction: f64) -> Result<(), Refusal> {
        if self.failed {
            return Err(Refusal::NonConvergent);
        }
        if self.geometry.pinched.is_none() || !(0.0..=self.support_limit).contains(&fraction) {
            return Err(Refusal::Reed);
        }
        self.target_support = fraction;
        Ok(())
    }

    /// A player gesture, all in SI units. A rejected gesture changes no state.
    pub fn gesture(
        &mut self,
        pads: u32,
        pressure: f64,
        opening: f64,
        tongue_n: f64,
    ) -> Result<(), Refusal> {
        if pads >= 1 << self.geometry.ports {
            return Err(Refusal::Pads);
        }
        // Includes the 4.4 kPa sforzando from Li et al. (2016), Fig. 5.
        let max_pressure = if self.geometry.recovery.is_some() {
            12_000.
        } else {
            5000.
        };
        if !(0.0..=max_pressure).contains(&pressure) {
            return Err(Refusal::Pressure);
        }
        if !(self.reed.minimum_rest()..=0.00065).contains(&opening) {
            return Err(Refusal::Opening);
        }
        if !(0.0..=self.geometry.tongue_force).contains(&tongue_n) {
            return Err(Refusal::Tongue);
        }
        if self.failed {
            return Err(Refusal::NonConvergent);
        }
        self.pads = pads;
        self.shade = None;
        if self.target != pressure {
            // Interpolate even small breath changes over one audio quantum.
            // A full 1800 Pa attack takes 20 ms, release takes 60 ms (both
            // assumed). From more than 4.2 kPa the muscles let go faster.
            let rate = if pressure > self.pressure {
                self.falls_from = 0.0;
                90_000.0
            } else {
                self.falls_from = self.falls_from.max(self.pressure);
                fs_biomech::airway::Thorax::fastest_fall(self.falls_from).max(30_000.0)
            };
            self.pressure_step =
                ((pressure - self.pressure).abs() / (BLOCK * STEPS) as f64).min(rate * DT);
        }
        self.target = pressure;
        self.target_opening = opening;
        self.tongue_target = tongue_n;
        Ok(())
    }

    /// Aperture-equivalent height (m), open width fraction, edge half
    /// spread (m), unloaded opening (m), support and face area (m²).
    /// Call on the sampled gap before advancing the voice again.
    pub fn section(&self, gap: f64) -> [f64; 6] {
        let [h, u, a] = self.reed.section(gap);
        [h, u, a, self.opening, self.support, self.reed.face]
    }

    /// Limit one open key to a fraction of its actuator stroke. Index
    /// starts at zero. A new gesture releases the limit. Like any change
    /// of fingering, this takes effect through the finite key travel.
    pub fn shade(&mut self, hole: usize, fraction: f64) -> Result<(), Refusal> {
        if self.failed {
            return Err(Refusal::NonConvergent);
        }
        if hole >= self.geometry.ports
            || self.pads & (1 << hole) == 0
            || !(0.0..=1.0).contains(&fraction)
        {
            return Err(Refusal::Pads);
        }
        self.shade = Some((hole, fraction));
        Ok(())
    }

    /// Set the movable microphone on the sound map, in metres from the
    /// bell centre, positive forward along the bore and out over the keys.
    pub fn place_microphone(&mut self, axial: f64, radial: f64) -> bool {
        self.spot.place(&self.geometry, axial, radial)
    }

    /// Stand coordinates from the side camera, in the same axes as the
    /// movable microphone. Supply previous, current, next and following
    /// knots every 25 ms, repeating the end points. The first call prepares
    /// the directional filters. Later calls do not allocate.
    pub fn stand_segment(&mut self, points: [[f64; 2]; 4]) -> bool {
        // Leave flight time for the leading half of the bell kernel and
        // keep the stand well clear of the tone holes and behind-axis cone.
        if !points.iter().all(|&[x, z]| {
            let r = x.hypot(z);
            (0.36..=0.75).contains(&r) && z >= 0.15 && x >= -0.25 * r
        }) || points
            .windows(2)
            .any(|p| (p[1][0] - p[0][0]).hypot(p[1][1] - p[0][1]) > 0.06)
        {
            return false;
        }
        self.stand
            .get_or_insert_with(|| receiver::Stand::new(&self.geometry, &self.broadside))
            .segment(&self.geometry, points);
        true
    }

    /// Key lift as fraction of available aperture. Actuator travel is an input
    /// trajectory, since the specimen's spring and linkage constants are unknown.
    pub fn lifts(&self) -> &[f64; HOLES] {
        &self.lifts
    }
    pub fn outlet(&self, hole: usize) -> f64 {
        self.column.flow(hole)
    }
    pub fn chimney_pressure(&self, hole: usize) -> f64 {
        self.column.chimney_pressure(hole)
    }
    pub fn pressure(&self, i: usize) -> f64 {
        self.column.pressure(i)
    }
    /// Volume flow [m³/s] towards the bell at the face between nodes
    /// i and i+1. Staggered half an internal step behind node pressures.
    pub fn axial_flow(&self, i: usize) -> f64 {
        self.column.axial_flow(i)
    }

    /// Change the player's acoustic load while preserving all instrument state.
    pub fn voice_to(&mut self, target: Voicing) {
        self.tract.change(target);
    }

    /// Geometry, impedance weight and pressure of the dominant vocal load.
    pub fn airway(&self) -> Airway<'_> {
        self.tract.probe()
    }

    /// On numerical failure discard this voice. A partial step must never be
    /// played or resumed as though the pressure balance had converged.
    pub fn sample(&mut self) -> Result<Sample, Refusal> {
        self.advance(None)
    }

    /// Start observing each volume source separately. Call before the first
    /// sample so every source has the same filter history as the direct field.
    pub fn observe_outlets(&mut self) {
        self.sources
            .get_or_insert_with(|| receiver::Outlets::new(self.geometry.ports));
    }

    /// Bandlimited outlet fluxes in m³/s, bell last, for one-way observers.
    pub fn sources(&self, dest: &mut [f64]) {
        self.sources
            .as_ref()
            .expect("call observe_outlets before sampling")
            .read(&self.receiver.active, dest);
    }

    fn advance(&mut self, line: Option<(Drive, u32)>) -> Result<Sample, Refusal> {
        self.integrate::<true>(line, |_, _, _| {})
    }

    /// Advance one audio frame, observing the reed at each native substep
    /// after the common pressure solve. The last reading is the one in
    /// the returned sample. Discard the observations if the frame fails.
    #[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
    pub fn sample_observed(
        &mut self,
        observe: impl FnMut(&Self, Reading, f64),
    ) -> Result<Sample, Refusal> {
        self.integrate::<true>(None, observe)
    }

    // A live voice can move its primary receiver. Avoid updating unused microphones
    // at every substep. These are passive receivers outside the pressure solve.
    fn integrate<const EXTRA_MICS: bool>(
        &mut self,
        line: Option<(Drive, u32)>,
        observe: impl FnMut(&Self, Reading, f64),
    ) -> Result<Sample, Refusal> {
        if self.failed {
            return Err(Refusal::NonConvergent);
        }
        self.slew_pads(0);
        self.propagate::<EXTRA_MICS>(line, observe)
    }

    // Only move the keys that have no explicit contact model.
    fn slew_pads(&mut self, driven: u32) {
        for (i, phase) in self.travel.iter_mut().enumerate() {
            if driven & (1 << i) != 0 {
                continue;
            }
            let target = match self.shade {
                Some((j, u)) if i == j => u,
                _ => ((self.pads >> i) & 1) as f64,
            };
            if *phase == target {
                continue;
            }
            // 10 ms finger travel proxy (Almeida et al. 2009, flute).
            // Zero velocity at the pad seat and at full lift.
            slew(phase, target, 1.0 / (0.010 * SAMPLE_RATE as f64));
            let u = *phase;
            self.lifts[i] = (u * u * (3.0 - 2.0 * u)).clamp(0.0, 1.0);
        }
    }

    // The articulated player supplies clearances directly. Both kinds
    // of actuator enter the *same* pressure and moving reed solve.
    fn propagate<const EXTRA_MICS: bool>(
        &mut self,
        line: Option<(Drive, u32)>,
        observe: impl FnMut(&Self, Reading, f64),
    ) -> Result<Sample, Refusal> {
        self.acoustic_step::<EXTRA_MICS>(
            line,
            #[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
            None,
            observe,
        )
    }

    fn acoustic_step<const EXTRA_MICS: bool>(
        &mut self,
        line: Option<(Drive, u32)>,
        #[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))] mut branch: Option<
            &mut intake::Neck,
        >,
        mut observe: impl FnMut(&Self, Reading, f64),
    ) -> Result<Sample, Refusal> {
        let mut reed = Reading::default();
        let mut inlet = 0.0;
        let mut power = [0.; 3];
        let mut mouth = 0.0;
        let (speed, area) = self.reed.jet();
        if let Some(jet) = &mut self.jet {
            jet.pressures(speed, area, &mut self.eddies);
        }
        let fluctuation = self.eddies.iter().sum::<f64>();
        for (cell, &push) in self.column.thrust.iter_mut().zip(&self.eddies) {
            *cell = push;
        }
        let in_slit = if self.column.thrust.is_empty() {
            fluctuation
        } else {
            self.column.crossed()
        };
        for step in 0..STEPS {
            if let Some((drive, frame)) = line {
                // The measured pressure is already bandwidth limited.
                // Apply the lip limits *after* interpolating its gesture.
                let (pressure, opening) = drive.at(frame, step);
                self.pressure = pressure;
                self.target = pressure;
                self.target_opening = opening.clamp(self.reed.minimum_rest(), 0.00065);
            } else {
                slew(&mut self.pressure, self.target, self.pressure_step);
            }
            slew(&mut self.opening, self.target_opening, 0.01 * DT);
            if self.support != self.target_support {
                let span = self.geometry.reed[0] - self.geometry.pinched.unwrap()[0];
                slew(&mut self.support, self.target_support, 0.01 * DT / span);
                self.reed.support(&self.geometry, self.support);
            }
            slew(
                &mut self.tongue,
                self.tongue_target,
                self.geometry.tongue_slew * DT,
            );
            let (p_up, z_up) = self.tract.prepare(DT);
            #[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
            let (p_up, z_up) = branch
                .as_ref()
                .map_or((p_up, z_up), |side| side.load(p_up, z_up));
            let solved = self.column.step(&self.lifts, |p, z| {
                reed = self.reed.step(
                    self.pressure + p_up - p,
                    z + z_up,
                    self.opening,
                    self.tongue,
                    in_slit,
                )?;
                Some(reed.jet + reed.swept)
            });
            let Some(p) = solved else {
                self.failed = true;
                return Err(Refusal::NonConvergent);
            };
            inlet = p;
            let flow = reed.jet + reed.swept;
            mouth = self.pressure + p_up - z_up * flow;
            #[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
            let flow = branch
                .as_mut()
                .map_or(flow, |side| flow - side.accept(mouth));
            self.tract.accept(flow);
            self.receiver.step(&self.column);
            if let Some(sources) = &mut self.sources {
                sources.step(&self.column);
            }
            power[0] += reed.pressure_force * reed.velocity;
            power[1] += inlet * flow;
            power[2] -= reed.damping * reed.velocity;
            if EXTRA_MICS {
                self.broadside.step(&self.column);
                self.spot.step(&self.column);
            }
            if let Some(stand) = &mut self.stand {
                stand.step(&self.column);
            }
            observe(self, reed, inlet);
        }
        let (microphone, axial_bell) = self.receiver.pressure();
        let (broadside, lateral_bell) = if EXTRA_MICS {
            self.broadside.pressure()
        } else {
            (0., 0.)
        };
        Ok(Sample {
            microphone,
            broadside,
            spot: if EXTRA_MICS {
                self.spot.pressure()
            } else {
                (0., 0.)
            },
            stand: self
                .stand
                .as_mut()
                .map_or((broadside, lateral_bell), receiver::Stand::pressure),
            bell_pressure: [axial_bell, lateral_bell],
            inlet,
            breath: self.pressure,
            mouth,
            fluctuation,
            reed,
            bell_flow: self.column.bell_flow,
            power: power.map(|p| p / STEPS as f64),
        })
    }
}

#[inline]
fn slew(current: &mut f64, target: f64, step: f64) {
    *current += (target - *current).clamp(-step, step);
}

#[cfg(test)]
mod tests;
