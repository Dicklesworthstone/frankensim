//! Observe the filling port separately from the pressure outlet. A bellows,
//! ventilator or aspirator can draw through a hose and discharge elsewhere.
//! Reservoir volume has already been debited or credited by the owner.
//! This radiation path neither draws a second time nor feeds back pressure.
use crate::{SAMPLE_RATE, body::STRIDE};
use fs_jet_column_live::{
    SuctionLine,
    duct::{GasMedium, MatchedRestriction},
};

/// A flanged passage from a restriction to open air.
#[derive(Clone, Debug)]
pub struct Profile {
    /// Noise stream of the restriction.
    pub seed: u64,
    /// Distance from throat to flange in metres.
    pub length_m: f64,
    /// Contracted throat area in square metres.
    pub throat_m2: f64,
    /// Equally spaced area samples in square metres, throat side first.
    pub areas_m2: Vec<f64>,
}

pub(crate) struct Inlet {
    duct: SuctionLine,
    throat: MatchedRestriction,
    last_pa: f64,
    flows: [f64; STRIDE],
    index: usize,
}

impl Inlet {
    pub(crate) fn new(gas: crate::duct::GasMedium, p: &Profile) -> Result<Self, &'static str> {
        let air = GasMedium {
            density: gas.density,
            bulk_modulus: gas.bulk_modulus,
            kinematic_viscosity: gas.kinematic_viscosity,
            prandtl: gas.prandtl,
            gamma: gas.gamma,
        };
        let throat = MatchedRestriction::new(air, p.throat_m2)?;
        let dt = 1. / (4 * SAMPLE_RATE) as f64;
        let duct = SuctionLine::new(air, p.length_m, p.throat_m2, &p.areas_m2, dt, p.seed)?;
        Ok(Self {
            duct,
            throat,
            last_pa: 0.,
            flows: [0.; STRIDE],
            index: 0,
        })
    }

    // One pressure knot per reservoir step, even when a host splits
    // an order halfway through it. The inlet and the chest start together.
    pub(crate) fn frame(&mut self, demand_m3_s: f64) -> Result<f64, &'static str> {
        if self.index == 0 {
            let pa = self.throat.pressure_drop_pa(demand_m3_s);
            self.duct.interval([self.last_pa, pa], &mut self.flows)?;
            self.last_pa = pa;
        }
        let q = self.flows[self.index];
        self.index = (self.index + 1) % STRIDE;
        Ok(q)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_pump_intake_delays_and_conserves_a_pulse() {
        let air = crate::duct::GasMedium {
            density: 1.2,
            bulk_modulus: 141000.,
            kinematic_viscosity: 1.5e-5,
            prandtl: 0.71,
            gamma: 1.4,
        };
        let line = Profile {
            length_m: 0.18,
            throat_m2: 1.4e-4,
            areas_m2: vec![3e-4; 45],
            seed: 37,
        };
        let mut inlet = Inlet::new(air, &line).unwrap();
        let mut drawn = 0.0;
        for i in 0..9600 {
            let demand = if (240..5040).contains(&i) { 0.001 } else { 0. };
            let q = inlet.frame(demand).unwrap();
            if i < 250 {
                assert_eq!(q, 0.);
            }
            drawn -= q / SAMPLE_RATE as f64;
        }
        assert!((drawn - 1e-4).abs() < 1e-6, "{drawn}");
    }
}
