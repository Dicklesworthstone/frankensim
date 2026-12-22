//! Binding for fixed-support score playback on the composition kernel.

use crate::RuntimeRefusal;
use fs_pluck_live::kernel::Performance;

/// Two-register bank of plucked strings with a one-way soundboard receiver.
pub struct PluckedBank(Performance);

impl PluckedBank {
    /// Admit 112 rows of SI wire and leaf geometry and the matching bridge table.
    pub fn load(geometry: &[f64], ports: &[f32], seed: u64) -> Result<Self, RuntimeRefusal> {
        Performance::load(geometry, ports, seed)
            .map(Self)
            .map_err(|e| RuntimeRefusal::new("bank-construction", "load", e))
    }

    /// Latch the next stroke. Velocity zero releases the key, MIDI zero releases all.
    pub fn key(&self, midi: usize, velocity: f64, ranks: u32) -> Result<(), RuntimeRefusal> {
        self.0
            .key(midi, velocity, ranks)
            .map_err(|e| RuntimeRefusal::new("bank-key", "input", e))
    }

    /// Fill equally sized channels of up to 128 frames at 48 kHz, 3 Pa full scale.
    pub fn render(&mut self, left: &mut [f32], right: &mut [f32]) -> Result<(), RuntimeRefusal> {
        self.0
            .render(left, right)
            .map_err(|e| RuntimeRefusal::new("bank-render", "step", e))
    }

    /// Accepted sample count.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.0.system().steps()
    }

    /// Span and board energy, their respective drive work, heat, tail loss and defect (J).
    #[must_use]
    pub fn energies_j(&self) -> [f64; 7] {
        self.0.energies_j()
    }
}
