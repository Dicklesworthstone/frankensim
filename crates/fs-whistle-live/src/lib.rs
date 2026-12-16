//! Real-time first-principles Clare D Tin Whistle aeroacoustic engine
//! (Davies, Pinho & English 2006 measured geometry).
//!
//! No oscillator, no pitch target, no wavetable, and no note-selected losses:
//! every note, register jump, attack chiff, harmonic ratio, and breath timbre
//! emerges directly from the coupled tapered windway, spatial Bickley jet,
//! 25° labium edge, 6-hole brass bore, and multi-aperture exterior radiation.
#![deny(unsafe_code)]

mod bore;
pub mod csg;
pub mod flue;
pub mod geometry;
mod receiver;
#[cfg(target_arch = "wasm32")]
mod wasm;

use bore::BoreColumn;
use flue::{FlueMouth, FlueReading, JET_NODES};
use geometry::{WhistleGeometry, HOLES};
use receiver::Receiver;

pub const SAMPLE_RATE: usize = 48_000;
/// Number of staggered bore cells along the 267.3 mm acoustic bore (dx = 2.43 mm, CFL = 0.75).
pub const CELLS: usize = 110;
/// Internal oversampling factor (`192 kHz` solver clock).
const STEPS: usize = 4;
pub const DT: f64 = 1.0 / (SAMPLE_RATE * STEPS) as f64;

/// Feature-flag bitmask matching the Brenner A/B toggles in `tin-whistle.html`.
pub const FLAG_LEGACY_CHIMNEYS: u32 = 1 << 0; // 1 = legacy 1.5 mm uncorrected chimneys (H1 ablation)
pub const FLAG_NO_VORTEX: u32 = 1 << 1;       // 1 = disable Howe sharp-edge vortex shedding (H2b)
pub const FLAG_NO_TURBULENCE: u32 = 1 << 2;   // 1 = disable Strouhal jet-edge turbulence (H2c)
pub const FLAG_NO_INERTIA: u32 = 1 << 3;      // 1 = disable unsteady windway inertia ODE (H3)
pub const FLAG_ROOM_AIR: u32 = 1 << 4;        // 1 = dry 20 C room air instead of warm breath
pub const FLAG_SINGLE_APERTURE: u32 = 1 << 5; // 1 = window-only radiation instead of 8-aperture sum
pub const FLAG_ROOM_REVERB: u32 = 1 << 6;     // 1 = enable labeled small-room early reflections
pub const FLAG_NO_EXACT_HEAD: u32 = 1 << 7;   // 1 = omit 8 mm pocket & chordal wedge bore reduction

#[derive(Clone, Copy, Debug)]
pub struct Setup {
    pub corrected_holes: bool,
    pub vortex_shedding: bool,
    pub turbulence: bool,
    pub windway_inertia: bool,
    pub room_air: bool,
    pub multi_aperture: bool,
    pub room_reverb: bool,
    pub exact_head_geometry: bool,
    pub labium_offset_m: f64,
    pub breath_noise_gain: f64,
    pub microphone_m: f64,
}

impl Default for Setup {
    fn default() -> Self {
        Self {
            corrected_holes: true,
            vortex_shedding: true,
            turbulence: true,
            windway_inertia: true,
            room_air: false,
            multi_aperture: true,
            room_reverb: false,
            exact_head_geometry: true,
            labium_offset_m: 0.000_055,
            breath_noise_gain: 1.0,
            microphone_m: 0.50,
        }
    }
}

impl Setup {
    #[must_use]
    pub fn from_flags(flags: u32, microphone_m: f64, labium_offset_m: f64, breath_noise_gain: f64) -> Self {
        Self {
            corrected_holes: flags & FLAG_LEGACY_CHIMNEYS == 0,
            vortex_shedding: flags & FLAG_NO_VORTEX == 0,
            turbulence: flags & FLAG_NO_TURBULENCE == 0,
            windway_inertia: flags & FLAG_NO_INERTIA == 0,
            room_air: flags & FLAG_ROOM_AIR != 0,
            multi_aperture: flags & FLAG_SINGLE_APERTURE == 0,
            room_reverb: flags & FLAG_ROOM_REVERB != 0,
            exact_head_geometry: flags & FLAG_NO_EXACT_HEAD == 0,
            labium_offset_m,
            breath_noise_gain,
            microphone_m,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    Distance,
    Holes,
    Pressure,
    LabiumOffset,
    BreathGain,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Sample {
    /// Radiated acoustic pressure at exterior microphone `[Pa]`.
    pub microphone: f64,
    /// Instantaneous player blowing pressure upstream of windway `[Pa]`.
    pub breath_pressure: f64,
    /// Bore pressure directly under the rectangular window `[Pa]`.
    pub mouth_bore_pressure: f64,
    /// Flue, jet, and live physical force decomposition.
    pub flue: FlueReading,
    /// Volume flow out of the open brass foot end `[m^3/s]`.
    pub foot_flow: f64,
}

/// Live physical tin whistle voice.
pub struct WhistleVoice {
    pub geometry: WhistleGeometry,
    bore: BoreColumn,
    flue: FlueMouth,
    receiver: Receiver,
    lifts: [f64; HOLES],
    open_mask: u32,
    pressure: f64,
    target_pressure: f64,
    tongue: f64,
    target_tongue: f64,
    vibrato_phase: f64,
    vibrato_depth: f64,
    vibrato_rate_hz: f64,
}

impl WhistleVoice {
    pub fn clare_d(setup: Setup) -> Result<Self, Refusal> {
        if !(0.2..=3.0).contains(&setup.microphone_m) {
            return Err(Refusal::Distance);
        }
        if !(-0.0005..=0.0005).contains(&setup.labium_offset_m) {
            return Err(Refusal::LabiumOffset);
        }
        if !(0.0..=3.0).contains(&setup.breath_noise_gain) {
            return Err(Refusal::BreathGain);
        }
        let geometry = WhistleGeometry::clare_d(setup.corrected_holes, setup.labium_offset_m);
        let bore = BoreColumn::new(
            &geometry,
            CELLS,
            DT,
            setup.corrected_holes,
            setup.room_air,
            setup.exact_head_geometry,
        );
        let gas = geometry.medium(0.0, setup.room_air);
        let flue = FlueMouth::new(
            &geometry,
            gas,
            DT,
            setup.windway_inertia,
            setup.vortex_shedding,
            setup.turbulence,
            setup.breath_noise_gain,
        );
        let receiver = Receiver::new(
            &geometry,
            setup.microphone_m,
            setup.multi_aperture,
            setup.room_reverb,
        );
        Ok(Self {
            geometry,
            bore,
            flue,
            receiver,
            lifts: [0.0; HOLES],
            open_mask: 0,
            pressure: 0.0,
            target_pressure: 0.0,
            tongue: 0.0,
            target_tongue: 0.0,
            vibrato_phase: 0.0,
            vibrato_depth: 0.0,
            vibrato_rate_hz: 5.4,
        })
    }

    /// Apply a player gesture in SI units. Invalid inputs leave state untouched.
    ///
    /// - `open_mask`: 6-bit hole mask (`bit i = 1` means `hole-(i+1)` open).
    /// - `pressure_pa`: target blowing pressure `[0, 1800 Pa]`.
    /// - `labium_offset_m`: interactive labium alignment offset `[-0.5 mm, +0.5 mm]`.
    /// - `tongue`: tongue blockage fraction `[0.0, 1.0]` (1.0 = brief tongued articulation stop).
    /// - `vibrato_depth`: fractional breath pressure vibrato depth `[0.0, 0.25]`.
    pub fn gesture(
        &mut self,
        open_mask: u32,
        pressure_pa: f64,
        labium_offset_m: f64,
        tongue: f64,
        vibrato_depth: f64,
    ) -> Result<(), Refusal> {
        if open_mask >= (1 << HOLES) {
            return Err(Refusal::Holes);
        }
        if !(0.0..=1800.0).contains(&pressure_pa) {
            return Err(Refusal::Pressure);
        }
        if !(-0.0005..=0.0005).contains(&labium_offset_m) {
            return Err(Refusal::LabiumOffset);
        }
        self.open_mask = open_mask;
        self.target_pressure = pressure_pa;
        self.target_tongue = tongue.clamp(0.0, 1.0);
        self.vibrato_depth = vibrato_depth.clamp(0.0, 0.25);
        self.geometry.labium_offset = labium_offset_m;
        self.flue.set_labium_offset(labium_offset_m);
        Ok(())
    }

    pub fn set_breath_noise_gain(&mut self, gain: f64) -> Result<(), Refusal> {
        if !(0.0..=3.0).contains(&gain) {
            return Err(Refusal::BreathGain);
        }
        self.flue.set_breath_gain(gain);
        Ok(())
    }

    /// Set exact continuous finger lift fraction (`0.0` sealed .. `1.0` open) for half-holing.
    pub fn set_hole_lift(&mut self, hole: usize, lift: f64) {
        if hole < HOLES {
            self.lifts[hole] = lift.clamp(0.0, 1.0);
        }
    }

    pub fn lifts(&self) -> &[f64; HOLES] {
        &self.lifts
    }

    pub fn hole_flow(&self, hole: usize) -> f64 {
        self.bore.hole_flow(hole)
    }

    pub fn bore_pressure(&self, index: usize) -> f64 {
        self.bore.pressure(index)
    }

    pub fn bore_velocity(&self, index: usize) -> f64 {
        self.bore.velocity(index)
    }

    pub fn jet_profile(&self) -> &[f64; JET_NODES + 1] {
        self.flue.jet_profile()
    }

    /// Advance one `48 kHz` audio frame (`4` internal `192 kHz` physical sub-steps).
    pub fn sample(&mut self) -> Sample {
        // Continuous finger travel (~7.5 ms lift/seal ramp — realistic Irish ornament motion).
        let finger_step = 1.0 / (0.0075 * SAMPLE_RATE as f64);
        for (i, lift) in self.lifts.iter_mut().enumerate() {
            let target = ((self.open_mask >> i) & 1) as f64;
            slew(lift, target, finger_step);
        }

        // Gentle breath vibrato oscillator (modulates physical blowing pressure, never pitch!).
        self.vibrato_phase += std::f64::consts::TAU * self.vibrato_rate_hz / SAMPLE_RATE as f64;
        if self.vibrato_phase > std::f64::consts::TAU {
            self.vibrato_phase -= std::f64::consts::TAU;
        }
        let vib = 1.0 + self.vibrato_depth * self.vibrato_phase.sin();

        let mut flue_reading = FlueReading::default();
        let mut p_mouth_bore = 0.0;
        let mut effective_breath = 0.0;

        for _ in 0..STEPS {
            // Smooth player breath envelope (~18 ms attack, ~45 ms release) — NO 1 kHz staircase!
            let rate = if self.target_pressure > self.pressure {
                22_000.0
            } else {
                9_500.0
            };
            slew(&mut self.pressure, self.target_pressure, rate * DT);
            slew(&mut self.tongue, self.target_tongue, 180.0 * DT);

            effective_breath = (self.pressure * vib * (1.0 - 0.85 * self.tongue)).max(0.0);

            p_mouth_bore = self.bore.step(&self.lifts, |p_free, z0| {
                flue_reading = self.flue.step(effective_breath, p_free, z0);
                flue_reading.window_flow
            });
            self.receiver.step(
                &self.bore,
                flue_reading.window_flow,
                flue_reading.direct_noise_source,
            );
        }

        let microphone = self.receiver.sample_48k();
        Sample {
            microphone,
            breath_pressure: effective_breath,
            mouth_bore_pressure: p_mouth_bore,
            flue: flue_reading,
            foot_flow: self.bore.foot_flow,
        }
    }
}

#[inline]
fn slew(current: &mut f64, target: f64, step: f64) {
    *current += (target - *current).clamp(-step, step);
}

#[cfg(test)]
mod tests;
