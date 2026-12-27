//! Typed, browser-neutral bindings for the landfill scene.
//!
//! The app supplies geometry, commands and elapsed time and reads the resulting
//! probes. The ground and actuator inputs remain estimates, without field validation.

pub use fs_system::landfill::compactor;
pub mod flare;
pub mod gulls;
pub mod trees;
pub mod unload;

use compactor::{Compactor, Job, MAX_STEP_S};
use std::ops::Deref;

/// Wall-time adapter for the compactor. Retains fractions of a simulation
/// tick and admits at most 100 ms of catch-up per display frame.
pub struct Machine {
    simulation: Compactor,
    owed_s: f64,
}

impl Machine {
    /// Lower the job and start at the first lane.
    pub fn new(job: Job) -> Result<Self, String> {
        Ok(Self {
            simulation: Compactor::new(job)?,
            owed_s: 0.0,
        })
    }

    /// Advance complete ticks, leaving a refused tick uncommitted.
    pub fn step(&mut self, dt: f64) -> Result<(), String> {
        check_elapsed(dt)?;
        if dt == 0.0 {
            return Ok(());
        }
        self.owed_s = (self.owed_s + dt).min(0.1);
        while self.owed_s >= MAX_STEP_S {
            self.simulation.step(MAX_STEP_S)?;
            self.owed_s -= MAX_STEP_S;
        }
        Ok(())
    }
}

impl Deref for Machine {
    type Target = Compactor;
    fn deref(&self) -> &Self::Target {
        &self.simulation
    }
}

use fs_machine::MachineFrameSpec;
use fs_machine::gears::InvoluteGearSpec;

fn check_elapsed(dt: f64) -> Result<(), String> {
    if !dt.is_finite() || dt < 0.0 {
        return Err("elapsed seconds must be finite and nonnegative".into());
    }
    Ok(())
}

/// Points along the working flank of a gear tooth as `x, y` pairs [m], from
/// `fs-machine`'s involute, for the page to hold its drawn teeth against. The
/// involute starts on the base circle at angle zero.
///
/// # Errors
/// FrankenSim's own refusal, in words.
pub fn flank(
    teeth: usize,
    module_m: f64,
    pressure_rad: f64,
    internal: bool,
    steps: usize,
) -> Result<Vec<f64>, String> {
    let gear = InvoluteGearSpec {
        id: format!("z{teeth}"),
        frame: MachineFrameSpec::default(),
        teeth,
        module_m,
        pressure_angle_rad: pressure_rad,
        profile_shift: 0.0,
        addendum_coeff: 1.0,
        dedendum_coeff: 1.25,
        face_width_m: 0.12,
        is_internal: internal,
    };
    gear.validate().map_err(|e| e.to_string())?;
    let base = gear.base_radius_m();
    let roll = |r: f64| ((r / base).powi(2) - 1.0).max(0.0).sqrt();
    let (a, b) = (roll(gear.tip_radius_m()), roll(gear.root_radius_m()));
    let (from, to) = (a.min(b), a.max(b));
    let mut out = Vec::with_capacity(2 * steps + 2);
    for k in 0..=steps.max(1) {
        let t = from + (to - from) * k as f64 / steps.max(1) as f64;
        let (p, _) = gear.involute_flank_point(t).map_err(|e| e.to_string())?;
        out.extend(p);
    }
    Ok(out)
}
