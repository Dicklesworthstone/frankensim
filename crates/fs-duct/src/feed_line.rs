//! A reservoir line feeding simultaneous pneumatic consumers.
//! The staged pressure command can also drive an independent inlet.
use super::{BranchedDuct, BranchedDuctSpec, GasMedium, StubCavitySpec, TerminationKind};

/// A feed pipe opening into a constant-pressure reservoir. Independent
/// consumers share one junction. Pressure is relative to the undisturbed
/// supply, and a positive demand draws air out of the junction.
pub struct SupplyLine(BranchedDuct);

impl SupplyLine {
    pub fn new(
        length_m: f64,
        area_m2: f64,
        gas: GasMedium,
        pocket: Option<StubCavitySpec>,
        cells: usize,
        dt_s: f64,
    ) -> Result<Self, &'static str> {
        let positive = |x: f64| x.is_finite() && x > 0.;
        if !(8..=512).contains(&cells)
            || ![
                length_m,
                area_m2,
                dt_s,
                gas.density,
                gas.bulk_modulus,
                gas.kinematic_viscosity,
                gas.prandtl,
                gas.gamma,
            ]
            .into_iter()
            .all(positive)
            || gas.sound_speed() * dt_s * cells as f64 >= 0.9 * length_m
            || pocket.is_some_and(|s| {
                ![s.length_m, s.area_near_m2, s.area_far_m2]
                    .into_iter()
                    .all(positive)
            })
        {
            return Err("invalid feed line or unstable time step");
        }
        let spec = BranchedDuctSpec {
            length_m,
            cells,
            node_areas_m2: vec![area_m2; cells + 1],
            gas_inlet: gas,
            gas_outlet: gas,
            gas_exterior: gas,
            side_ports: vec![],
            corrected_branches: true,
            upstream_stub: pocket,
            termination: TerminationKind::Unflanged,
        };
        Ok(Self(BranchedDuct::new(&spec, dt_s)))
    }

    pub fn pressure_pa(&self) -> f64 {
        self.0.pressure(0)
    }

    /// Apply each load's mean volume flow over the same elapsed interval.
    pub fn step(&mut self, demands_m3_s: &[f64]) -> Result<f64, &'static str> {
        self.step_shunted(demands_m3_s, 0.)
    }

    /// Include a passive shunt to the reference pressure, e.g. a porous
    /// bleed or a matched return line. The signed demands are prescribed
    /// over the interval. All shunts see the *same* midpoint pressure.
    /// Returns the total flow out of the junction, including the shunt.
    pub fn step_shunted(
        &mut self,
        demands_m3_s: &[f64],
        admittance_m3_s_pa: f64,
    ) -> Result<f64, &'static str> {
        let draw = demands_m3_s.iter().sum::<f64>();
        if !draw.is_finite() {
            return Err("nonfinite demand");
        }
        if !admittance_m3_s_pa.is_finite() || admittance_m3_s_pa < 0. {
            return Err("invalid shunt admittance");
        }
        let mut flow = draw;
        let pressure = self.0.step(&[], |free, impedance| {
            // q = draw + Y p, p = free - Z q. Do not lag the shunt.
            if admittance_m3_s_pa >= 1. {
                flow =
                    (draw / admittance_m3_s_pa + free) / (admittance_m3_s_pa.recip() + impedance);
            } else if admittance_m3_s_pa > 0. {
                flow = (draw + admittance_m3_s_pa * free) / (1. + admittance_m3_s_pa * impedance);
            }
            flow
        });
        if !pressure.is_finite() {
            return Err("nonfinite supply pressure");
        }
        Ok(flow)
    }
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

/// A commanded two-stage pressure regulator, sampled at a fixed step.
/// The opening fraction gates fluctuations from an external supply.
/// Commands change the target without resetting the current pressure.
pub struct StagedValve {
    stroke: ValveStroke,
    supply_pa: f64,
    dt_s: f64,
    open: bool,
    elapsed: usize,
    start_pa: f64,
    drive_pa: f64,
}

impl StagedValve {
    /// Begin closed and unpressurised.
    pub fn new(stroke: ValveStroke, supply_pa: f64, dt_s: f64) -> Result<Self, &'static str> {
        if ![
            stroke.first_s,
            stroke.second_s,
            stroke.release_s,
            supply_pa,
            dt_s,
        ]
        .iter()
        .all(|t| t.is_finite() && *t > 0.)
            || !(0.0..=1.).contains(&stroke.first_fraction)
        {
            return Err("invalid valve stroke");
        }
        Ok(Self {
            stroke,
            supply_pa,
            dt_s,
            open: false,
            elapsed: 0,
            start_pa: 0.,
            drive_pa: 0.,
        })
    }

    /// Repeating the current command leaves the clock running.
    pub fn command(&mut self, open: bool) {
        if self.open != open {
            self.start_pa = self.drive_pa;
            self.open = open;
            self.elapsed = 0;
        }
    }

    /// Apply a supply fluctuation in Pa relative to the nominal supply.
    /// Never feed that fluctuation back into the command trajectory.
    pub fn advance(&mut self, delta_pa: f64) -> f64 {
        let t = self.elapsed as f64 * self.dt_s;
        self.elapsed = self.elapsed.saturating_add(1);
        self.drive_pa = self
            .stroke
            .pressure_pa(t, self.start_pa, self.supply_pa, self.open);
        self.drive_pa + (self.drive_pa / self.supply_pa) * delta_pa
    }

    /// Requested state, independent of the remaining opening or closing time.
    pub fn commanded_open(&self) -> bool {
        self.open
    }

    /// Number of samples computed since the last command reversal.
    pub fn elapsed_steps(&self) -> usize {
        self.elapsed
    }

    /// Nominal pressure at the last command reversal, in Pa.
    pub fn start_pa(&self) -> f64 {
        self.start_pa
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_pneumatic_bleed_shares_midpoint_pressure_even_on_flow_reversal() {
        let gas = GasMedium {
            density: 1.25,
            bulk_modulus: 140000.,
            kinematic_viscosity: 1.5e-5,
            prandtl: 0.71,
            gamma: 1.4,
        };
        let mut line = SupplyLine::new(1.8, 0.002, gas, None, 24, 1. / 48000.).unwrap();
        let y = 0.002 / (gas.density * gas.sound_speed());
        assert!(line.step_shunted(&[1.0e-4], -y).is_err());
        assert_eq!(line.pressure_pa(), 0.);
        let mut signs = [false; 2];
        for step in 0..1200 {
            let demand = if step < 130 { 2.0e-4 } else { 0. };
            let recovery = if (70..320).contains(&step) {
                -1.5e-4
            } else {
                0.
            };
            let before = line.pressure_pa();
            let flow = line.step_shunted(&[demand, recovery], y).unwrap();
            let mid = 0.5 * (before + line.pressure_pa());
            let bleed = flow - (demand + recovery);
            assert!((bleed - mid * y).abs() < 1e-18);
            assert!(mid * bleed >= 0.);
            signs[0] |= bleed < 0.;
            signs[1] |= bleed > 0.;
        }
        assert_eq!(signs, [true; 2]);
    }

    #[test]
    fn g3_regulator_reverses_at_its_commanded_pressure_and_isolates_closed_line() {
        let stroke = ValveStroke {
            first_s: 0.004,
            first_fraction: 0.25,
            second_s: 0.008,
            release_s: 0.002,
        };
        let mut valve = StagedValve::new(stroke, 1600., 0.001).unwrap();
        assert_eq!(valve.advance(200.), 0.);
        valve.command(true);
        for i in 0..=6 {
            valve.command(true);
            let expected = [0., 100., 200., 300., 400., 550., 700.][i];
            assert!((valve.advance(400.) - 1.25 * expected).abs() < 1e-10);
        }
        valve.command(false);
        for expected in [700., 350., 0.] {
            assert!((valve.advance(0.) - expected).abs() < 1e-10);
        }
        assert_eq!(valve.advance(-400.), 0.);
    }
}
