//! Pneumatic lines, pressure commands and restrictions.
use super::{
    BranchedDuct, BranchedDuctSpec, GasMedium, StubCavitySpec, TerminationKind,
    solve_quadratic_flow,
};

impl BranchedDuct {
    // Uniform gas, no lateral branches. The staggered lossless chain needs
    // 4 C/dt - dt B L^-1 Bᵀ positive definite (compliance C, inertance L,
    // incidence B). Eliminate pressure nodes from the blind end toward the
    // outlet. Each edge contributes k = dt/L to both adjoining diagonals
    // and +k off diagonal, so just one Schur correction crosses each cut.
    fn resolved_line(spec: &BranchedDuctSpec, dt: f64) -> Result<Self, &'static str> {
        let gas = spec.gas_inlet;
        let mut pending = 0.;
        let mut eliminate = |volume: f64, k: f64| {
            let pivot = 4. * (volume / gas.bulk_modulus) / dt - pending - k;
            if !pivot.is_finite() || pivot <= 0. {
                return Err("unresolved axial pressure mode");
            }
            pending = k + k * (k / pivot);
            Ok(())
        };
        if let Some(stub) = spec.upstream_stub {
            let (dx, [near, far]) = stub.mesh();
            let gain = |a| dt / (gas.density * dx / a);
            eliminate(far * dx, gain(0.5 * (near + far)))?;
            eliminate(near * dx, gain(near))?;
        }
        let n = spec.cells.max(8);
        let dx = spec.length_m / n as f64;
        for i in 0..n {
            let area = spec.node_area(i);
            let face = 0.5 * (area + spec.node_area(i + 1));
            let span = if i == 0 { 0.5 * dx } else { dx };
            eliminate(area * span, dt / (gas.density * dx / face))?;
        }
        eliminate(spec.node_area(n) * (0.5 * dx), 0.)?;
        Ok(Self::new(spec, dt))
    }

    /// Unbranched line in one gas, specified by nodal cross-sections from
    /// inlet to termination. As in `new`, short profiles extend their last
    /// area to eight cells. Check the wave speed and axial modes on that grid.
    pub fn from_profile(
        gas: GasMedium,
        length_m: f64,
        areas_m2: &[f64],
        termination: TerminationKind,
        dt_s: f64,
    ) -> Result<Self, &'static str> {
        let positive = |a: &f64| a.is_finite() && *a > 0.;
        if areas_m2.len() < 3
            || !areas_m2.iter().all(positive)
            || ![
                length_m,
                gas.density,
                gas.bulk_modulus,
                gas.kinematic_viscosity,
                gas.prandtl,
                gas.gamma,
                dt_s,
            ]
            .iter()
            .all(positive)
            || gas.gamma <= 1.
        {
            return Err("invalid duct profile, gas or timestep");
        }
        let cells = (areas_m2.len() - 1).max(8);
        if gas.sound_speed() * dt_s * cells as f64 >= length_m {
            return Err("unresolved duct profile");
        }
        Self::resolved_line(
            &BranchedDuctSpec {
                length_m,
                cells,
                node_areas_m2: areas_m2.to_vec(),
                gas_inlet: gas,
                gas_outlet: gas,
                gas_exterior: gas,
                side_ports: vec![],
                corrected_branches: false,
                upstream_stub: None,
                termination,
            },
            dt_s,
        )
    }
}

/// A bidirectional Bernoulli restriction followed by a matched continuation
/// of the throat. Positive flow leaves the duct at its inlet. The imposed
/// drop sets the mean flow. Departures from it see the line impedance.
#[derive(Clone, Copy, Debug)]
pub struct MatchedRestriction {
    resistance: f64,
    impedance: f64,
}

impl MatchedRestriction {
    /// The effective flow area includes any contraction at the orifice.
    pub fn new(gas: GasMedium, throat_m2: f64) -> Result<Self, &'static str> {
        let resistance = 0.5 * gas.density / throat_m2.powi(2);
        let impedance = gas.density * gas.sound_speed() / throat_m2;
        if ![
            gas.density,
            gas.bulk_modulus,
            throat_m2,
            resistance,
            impedance,
        ]
        .iter()
        .all(|x| x.is_finite() && *x > 0.)
        {
            return Err("invalid restriction or gas");
        }
        Ok(Self {
            resistance,
            impedance,
        })
    }

    /// Signed steady loss in Pa, excluding the acoustic perturbation.
    #[must_use]
    pub fn pressure_drop_pa(self, flow_m3_s: f64) -> f64 {
        self.resistance * flow_m3_s.powi(2).copysign(flow_m3_s)
    }

    /// Resolve the inlet and restriction at the same midpoint. The source
    /// receives the steady flow in m³/s once per step and returns extra
    /// pressure in Pa (zero for a quiet load). Return the inlet draw in m³/s.
    pub fn step(
        self,
        duct: &mut BranchedDuct,
        openings: &[f64],
        drop_pa: f64,
        source: impl FnOnce(f64) -> f64,
    ) -> Result<f64, &'static str> {
        let mean = (drop_pa.abs() / self.resistance).sqrt().copysign(drop_pa);
        if !mean.is_finite() || openings.iter().any(|x| !(0.0..=1.).contains(x)) {
            return Err("invalid pressure drop or opening");
        }
        let drive = source(mean);
        let wave = self.impedance * mean;
        if !drive.is_finite() || !wave.is_finite() {
            return Err("invalid restriction drive");
        }
        let mut draw = 0.;
        let pressure = duct.step(openings, |free, z| {
            draw = solve_quadratic_flow(
                free + drop_pa + wave + drive,
                z + self.impedance,
                self.resistance,
            );
            draw
        });
        if !pressure.is_finite() || !duct.end_flow().is_finite() || !draw.is_finite() {
            return Err("nonfinite restriction response");
        }
        Ok(draw)
    }

    /// Linearly interpolate a pressure command on the half-open interval.
    /// Average outward flow at the far end over each group of substeps.
    pub fn interval(
        self,
        duct: &mut BranchedDuct,
        openings: &[f64],
        drop_pa: [f64; 2],
        substeps: usize,
        end_flow_m3_s: &mut [f64],
        mut source: impl FnMut(f64) -> f64,
    ) -> Result<(), &'static str> {
        let steps = substeps
            .checked_mul(end_flow_m3_s.len())
            .ok_or("pressure interval overflow")?;
        let delta = drop_pa[1] - drop_pa[0];
        if steps == 0 || !delta.is_finite() {
            return Err("invalid pressure interval");
        }
        for (i, q) in end_flow_m3_s.iter_mut().enumerate() {
            let mut flux = 0.;
            for j in 0..substeps {
                let p = drop_pa[0] + delta * (substeps * i + j) as f64 / steps as f64;
                self.step(duct, openings, p, &mut source)?;
                flux += duct.end_flow();
            }
            *q = flux / substeps as f64;
        }
        Ok(())
    }
}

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
        BranchedDuct::resolved_line(&spec, dt_s).map(Self)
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
    fn g3_axial_resolution_includes_constrictions_and_blind_pockets() {
        let gas = GasMedium {
            density: 1.25,
            bulk_modulus: 140000.,
            kinematic_viscosity: 1.5e-5,
            prandtl: 0.71,
            gamma: 1.4,
        };
        let dt = 1. / 48000.;
        let tube = |areas: &[f64], step| {
            BranchedDuct::from_profile(gas, 0.16, areas, TerminationKind::Closed, step)
        };
        let mut areas = [4e-4; 9];
        assert!(tube(&areas, dt).is_ok());
        // Even a pressure supported at the throat alone gives a Rayleigh
        // quotient dt² ω² = 41 (c dt/dx)² > 4, despite c dt/dx < 0.35.
        areas[4] /= 40.;
        assert!(tube(&areas, dt).is_err());
        let mut resolved = tube(&areas, dt / 2.).unwrap();
        for i in 0..256 {
            resolved.step(&[], |_, _| if i == 0 { 2e-8 } else { 0. });
            assert!((0..9).all(|j| resolved.pressure(j).abs() < 0.1));
        }
        let line = |step| {
            let pocket = StubCavitySpec {
                length_m: 0.004,
                area_near_m2: 2e-4,
                area_far_m2: 2e-4,
            };
            SupplyLine::new(0.16, 4e-4, gas, Some(pocket), 8, step)
        };
        assert!(line(dt).is_err());
        assert!(line(dt / 4.).is_ok());
    }

    #[test]
    fn g1_g3_reversing_a_pneumatic_pulse_preserves_loss_and_reverses_flow() {
        let gas = GasMedium {
            density: 1.25,
            bulk_modulus: 140000.,
            kinematic_viscosity: 1.5e-5,
            prandtl: 0.71,
            gamma: 1.4,
        };
        let tube = |n, length| {
            BranchedDuct::from_profile(
                gas,
                length,
                &vec![4e-4; n],
                TerminationKind::Unflanged,
                1. / 48000.,
            )
        };
        // Two nominal cells would pass. Eight cells violate the CFL limit.
        assert!(tube(3, 0.03).is_err());
        let mut extraction = tube(25, 0.21).unwrap();
        let mut injection = tube(25, 0.21).unwrap();
        let area = 6e-5;
        let port = MatchedRestriction::new(gas, area).unwrap();
        assert!(port.step(&mut extraction, &[], 90., |_| f64::NAN).is_err());
        assert_eq!(extraction.pressure(0), 0.);
        let mut volume = 0.;
        for i in 0..600 {
            let drop: f64 = if i < 300 { 90. } else { 0. };
            let mean = area * (2. * drop / gas.density).sqrt();
            let before = extraction.pressure(0);
            let draw = port.step(&mut extraction, &[], drop, |_| 0.).unwrap();
            let mid = 0.5 * (before + extraction.pressure(0));
            let loss = 0.5 * gas.density * (draw / area).abs() * (draw / area);
            let wave = gas.density * gas.sound_speed() / area * (draw - mean);
            assert!((mid + drop - loss - wave).abs() < 1e-10);
            assert!((port.pressure_drop_pa(draw) - loss).abs() < 1e-11);
            assert!(loss * draw >= 0.);
            let reverse = port.step(&mut injection, &[], -drop, |_| 0.).unwrap();
            assert_eq!(reverse, -draw);
            assert_eq!(injection.end_flow(), -extraction.end_flow());
            volume -= extraction.end_flow() / 48000.;
        }
        assert!(volume > 0.);
    }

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
