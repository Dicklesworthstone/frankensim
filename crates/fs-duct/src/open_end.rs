//! Radiation load of an unflanged circular opening in the time domain, for
//! any duct that ends in free air: a stack, a vent, a horn.
//!
//! The network is the rational fit of R. M. Aarts
//! (<https://arxiv.org/abs/2612.01816>, section V A and ancillary
//! `network_check.py`) to the Levine-Schwinger impedance. It is fitted to
//! that integral, not to a device. Every element is positive, so the load
//! can only take work from the duct. `fs-wind-live/src/bell.rs` holds the
//! same five arms for its own column.

use super::GasMedium;
use std::f64::consts::PI;

const SHUNT: f64 = 0.592_188_816_093_140_9;
// Normalized (L, R, 1/C): time in a/c, flow in S/(rho c).
const ARMS: [(f64, f64, f64); 5] = [
    (0.612_701_035_929_8, 0.0, 0.0),
    (23.704_96, 14.373_82, 0.0),
    (0.473_34, 2.947_71, 1.0 / 0.111_37),
    (0.114_65, 0.0, 1.0 / 0.029_24),
    (4.557_98, 5.525_36, 1.0 / 0.011_60),
];

#[derive(Clone, Copy)]
struct Arm {
    inertia: f64,
    gain: f64,
    stiffness: f64,
    flow: f64,
    pressure: f64,
}

/// Implicit midpoint form of the load.
pub(super) struct OpenEnd {
    arms: [Arm; 5],
    /// Flow of a plane wave per unit pressure in the opening `[m^3/(Pa s)]`.
    pub characteristic: f64,
    /// Flow per unit midpoint pressure `[m^3/(Pa s)]`.
    pub conductance: f64,
    /// Flow at zero midpoint pressure `[m^3/s]`.
    pub history: f64,
}

impl OpenEnd {
    pub fn new(radius: f64, gas: GasMedium, dt: f64) -> Self {
        let h = dt * gas.sound_speed() / radius;
        let characteristic = PI * radius * radius / (gas.density * gas.sound_speed());
        let arms = ARMS.map(|(l, r, k)| {
            let inertia = 2.0 * l / h;
            let stiffness = h * k;
            Arm {
                inertia,
                gain: 1.0 / (inertia + r + 0.5 * stiffness),
                stiffness,
                flow: 0.0,
                pressure: 0.0,
            }
        });
        Self {
            conductance: characteristic * (SHUNT + arms.iter().map(|b| b.gain).sum::<f64>()),
            characteristic,
            arms,
            history: 0.0,
        }
    }

    // Each arm absorbs h p u = change of (L u^2 + C pc^2) / 2 + h R u^2.
    pub fn accept(&mut self, midpoint_pa: f64) -> f64 {
        let flow = self.history + self.conductance * midpoint_pa;
        let mut next = 0.0;
        for b in &mut self.arms {
            let mean = b.gain * (midpoint_pa + b.inertia * b.flow - b.pressure);
            b.flow = 2.0 * mean - b.flow;
            b.pressure += b.stiffness * mean;
            next += b.gain * (b.inertia * b.flow - b.pressure);
        }
        self.history = self.characteristic * next;
        flow
    }

    pub fn rest(&mut self) {
        for b in &mut self.arms {
            b.flow = 0.0;
            b.pressure = 0.0;
        }
        self.history = 0.0;
    }
}
