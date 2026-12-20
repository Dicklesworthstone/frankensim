//! SI boundary data for a slot discharging past an aperture in a straight tube.
use super::duct::{BranchedDuct, BranchedDuctSpec, GasMedium, TerminationKind};
use super::edge::{JetEdgeExciter, JetEdgeMedium, JetEdgeReading, JetEdgeSpec};
use std::f64::consts::PI;

/// Dry atmosphere at 101325 Pa, with Sutherland viscosity.
pub fn air(kelvin: f64) -> GasMedium {
    let rho = 101325. / (287.05 * kelvin);
    GasMedium {
        density: rho,
        bulk_modulus: 1.4 * 101325.,
        kinematic_viscosity: 1.716e-5 * (kelvin / 273.15).powf(1.5) * 383.55
            / (kelvin + 110.4)
            / rho,
        prandtl: 0.71,
        gamma: 1.4,
    }
}

/// Independent feed, geometry and discretization. No voice, pitch or key.
#[derive(Clone, Copy)]
pub struct SlotTube {
    pub length_m: f64,
    pub radius_m: f64,
    pub width_m: f64,
    pub height_m: f64,
    pub reach_m: f64,
    pub offset_m: f64,
    pub channel_m: f64,
    pub wall_m: f64,
    pub feed_pa: f64,
    pub kelvin: f64,
    pub span_rms: f64,
    pub cells: usize,
    pub substeps: usize,
}

impl SlotTube {
    /// Lower a compact input packet once. Nonintegral grids cannot be truncated.
    pub fn read(values: [f64; 13]) -> Result<Self, &'static str> {
        let [
            length_m,
            radius_m,
            width_m,
            height_m,
            reach_m,
            offset_m,
            channel_m,
            wall_m,
            feed_pa,
            kelvin,
            span_rms,
            cells,
            substeps,
        ] = values;
        if !values.iter().all(|x| x.is_finite()) || cells.fract() != 0. || substeps.fract() != 0. {
            return Err("nonfinite slot dimensions or nonintegral grid");
        }
        Ok(Self {
            length_m,
            radius_m,
            width_m,
            height_m,
            reach_m,
            offset_m,
            channel_m,
            wall_m,
            feed_pa,
            kelvin,
            span_rms,
            cells: cells as usize,
            substeps: substeps as usize,
        })
    }

    pub fn assemble(
        self,
        rate_hz: usize,
        termination: TerminationKind,
        seed: u64,
        spreading: bool,
    ) -> Result<(BranchedDuctSpec, JetEdgeExciter, f64), &'static str> {
        if !(8..=512).contains(&self.cells)
            || !(1..=16).contains(&self.substeps)
            || !self.offset_m.is_finite()
            || !(0.0..=1.).contains(&self.span_rms)
            || ![
                self.length_m,
                self.radius_m,
                self.width_m,
                self.height_m,
                self.reach_m,
                self.channel_m,
                self.wall_m,
                self.feed_pa,
                self.kelvin,
            ]
            .iter()
            .all(|v| v.is_finite() && *v > 0.)
        {
            return Err("invalid slot geometry, supply or grid");
        }
        let dt = 1. / rate_hz.checked_mul(self.substeps).ok_or("clock overflow")? as f64;
        let gas = air(self.kelvin);
        if !dt.is_finite() || gas.sound_speed() * dt * self.cells as f64 >= 0.9 * self.length_m {
            return Err("unstable column grid");
        }
        let medium = JetEdgeMedium {
            density: gas.density,
            sound_speed: gas.sound_speed(),
            kinematic_viscosity: gas.kinematic_viscosity,
        };
        let mut jet = JetEdgeExciter::new(
            &JetEdgeSpec {
                channel_length_m: self.channel_m,
                channel_width_m: self.width_m,
                channel_height_in_m: self.height_m,
                channel_height_out_m: self.height_m,
                cutup_length_m: self.reach_m,
                aperture_width_m: self.width_m,
                aperture_wall_m: self.wall_m,
                edge_offset_m: self.offset_m,
                vena_contracta_alpha: 0.6,
                turbulence_gain: self.span_rms,
                enable_channel_inertia: true,
                enable_vortex_shedding: true,
                enable_turbulence: true,
                seed,
            },
            medium,
            medium,
            dt,
        );
        if spreading {
            jet.apply_linear_spreading();
        }
        let duct = BranchedDuctSpec {
            length_m: self.length_m,
            cells: self.cells,
            node_areas_m2: vec![PI * self.radius_m * self.radius_m; self.cells + 1],
            gas_inlet: gas,
            gas_outlet: gas,
            gas_exterior: gas,
            side_ports: vec![],
            corrected_branches: true,
            upstream_stub: None,
            termination,
        };
        Ok((duct, jet, dt))
    }
}

/// Implicit aperture exchange, one mechanical step. Both participants
/// see the same signed midpoint flow.
pub fn discharge(
    duct: &mut BranchedDuct,
    jet: &mut JetEdgeExciter,
    supply_pa: f64,
) -> JetEdgeReading {
    let mut reading = JetEdgeReading::default();
    duct.step(&[], |p, z| {
        reading = jet.step(supply_pa, p, z);
        reading.aperture_flow
    });
    reading
}

/// Input trajectory of a staged pneumatic regulator. Pressure between
/// command reversals starts where the previous trajectory left off.
#[derive(Clone, Copy)]
pub struct ValveStroke {
    pub first_s: f64,
    pub first_fraction: f64,
    pub second_s: f64,
    pub release_s: f64,
}

impl ValveStroke {
    pub fn pressure_pa(self, t: f64, start: f64, supply: f64, open: bool) -> f64 {
        if open {
            let lift = self.first_fraction * (t / self.first_s).min(1.)
                + (1. - self.first_fraction) * ((t - self.first_s) / self.second_s).clamp(0., 1.);
            start + (supply - start) * lift
        } else {
            start * (1. - t / self.release_s).max(0.)
        }
    }
}

/// Castellengo short opening and the corresponding commanded closure.
pub const SHORT_STROKE: ValveStroke = ValveStroke {
    first_s: 0.009,
    first_fraction: 125. / 360.,
    second_s: 0.036,
    release_s: 0.0105,
};
