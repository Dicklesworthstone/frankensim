//! Passive series R-L-C impedance at a characteristic-wave port.
//!
//! This is the bilinear (implicit-midpoint) realization of
//! `p = R U + L dU/dt + p_c`, `C dp_c/dt = U`, not a new integrator.
//! Eliminate the wave port `p = 2 a - Z U` in the SAME solve. The two
//! retained physical states give H = (L U^2 + C p_c^2)/2; only R dissipates.
//! See J. O. Smith, Physical Audio Signal Processing, "Digitizing Elementary
//! Reflectances by Bilinear Transform". A passive circuit is not evidence that
//! these caller-declared coefficients describe a particular physical outlet.

use crate::waveguide::WaveguideError;

/// Positive-real series impedance `R + s L + 1/(s C)` in acoustic SI units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeriesImpedanceSpec {
    /// Resistance [Pa s/m^3], nonnegative. Zero is lossless, not a default fit.
    pub resistance_pa_s_m3: f64,
    /// Inertance [Pa s^2/m^3], nonnegative. Zero omits inertial storage.
    pub inertance_pa_s2_m3: f64,
    /// Compliance [m^3/Pa], strictly positive when present. None omits the
    /// spring term; it does NOT mean a rigid or closed termination.
    pub compliance_m3_pa: Option<f64>,
}

impl SeriesImpedanceSpec {
    /// Check physical coefficients without choosing a timestep or load.
    ///
    /// # Errors
    /// Negative/nonfinite resistance or inertance, invalid compliance.
    pub fn validate(&self) -> Result<(), WaveguideError> {
        if !self.resistance_pa_s_m3.is_finite() || self.resistance_pa_s_m3 < 0.0
            || !self.inertance_pa_s2_m3.is_finite() || self.inertance_pa_s2_m3 < 0.0
            || self.compliance_m3_pa.is_some_and(|c| !c.is_finite() || c <= 0.0)
        {
            return Err(WaveguideError("series load requires passive finite R/L and positive optional C"));
        }
        Ok(())
    }
}

/// End-of-step physical storage coordinates, not midpoint port observations.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ImpedanceState {
    /// Inertive branch flow [m^3/s]; zero when the inertance is absent.
    pub inertive_flow_m3_s: f64,
    /// Compliance pressure [Pa]; zero when the compliance is absent.
    pub compliance_pressure_pa: f64,
}

/// Immutable candidate. A preview never advances storage or the load clock.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ImpedanceFrame {
    /// End state, accepted only after every coupled participant succeeds.
    pub state: ImpedanceState,
    /// Reflected characteristic pressure wave [Pa].
    pub reflected_pressure_pa: f64,
    /// Power-conjugate step pressure across the complete load [Pa]. The series
    /// owner uses midpoint pressure; exact relaxation arms add their continuous
    /// interval-mean pressure under the solved held flow.
    pub pressure_pa: f64,
    /// Solved volume flow INTO the load [m^3/s], used at the midpoint of the
    /// base dynamics and held over any exact relaxation interval.
    pub flow_m3_s: f64,
    /// Actual inertance/compliance storage after the step [J].
    pub stored_energy_j: f64,
    /// Difference in actual storage [J].
    pub storage_change_j: f64,
    /// Physical resistor heat [J]: R U_mid^2 dt for the series owner, plus
    /// independently integrated branch heat in a relaxation load.
    pub dissipated_energy_j: f64,
    /// Power-conjugate step pressure times flow times dt [J]; may be negative on release.
    pub supplied_work_j: f64,
}

impl ImpedanceFrame {
    /// Uncorrected local energy-balance residual [J].
    #[must_use]
    pub fn balance_residual_j(&self) -> f64 {
        self.storage_change_j + self.dissipated_energy_j - self.supplied_work_j
    }
}

/// Constant-coefficient impedance with explicit physical history; no per-step allocation.
/// Bilinear frequency warping is explicit: s = (2/dt) (z-1)/(z+1).
#[derive(Debug, Clone, Copy)]
pub struct SeriesImpedance {
    spec: SeriesImpedanceSpec,
    state: ImpedanceState,
    port_impedance: f64,
    dt: f64,
    inverse_sum: f64,
    inertia_weight: f64,
    inertia_coefficient: f64,
    compliance_coefficient: f64,
    sqrt_inertance: f64,
    sqrt_compliance: f64,
}

impl SeriesImpedance {
    /// Bind an explicit load to a wave impedance and timestep at zero energy.
    ///
    /// # Errors
    /// Invalid coefficients/port/time or unrepresentable discrete coefficients.
    pub fn new(spec: SeriesImpedanceSpec, port_impedance: f64, dt: f64)
        -> Result<Self, WaveguideError>
    {
        Self::bind(spec, port_impedance, dt, 2.0 * (spec.inertance_pa_s2_m3 / dt))
    }

    // Keep the timebase supplied by the caller. Multiplying a mass by
    // a clock rate can round differently from dividing by its reciprocal.
    fn bind(spec: SeriesImpedanceSpec, port_impedance: f64, dt: f64, zm: f64)
        -> Result<Self, WaveguideError>
    {
        spec.validate()?;
        if !port_impedance.is_finite() || port_impedance <= 0.0 || !dt.is_finite() || dt <= 0.0 {
            return Err(WaveguideError("series load requires positive finite port impedance and timestep"));
        }
        let zc = spec.compliance_m3_pa.map_or(0.0, |c| 0.5 * (dt / c));
        // Scale the positive coefficient sum, avoiding overflow of otherwise
        // representable admittance weights. No negative impedance is repaired.
        let scale = port_impedance.max(spec.resistance_pa_s_m3).max(zm).max(zc);
        let sum = port_impedance / scale + spec.resistance_pa_s_m3 / scale + zm / scale + zc / scale;
        let inverse_sum = (1.0 / scale) / sum;
        let inertia_weight = (zm / scale) / sum;
        if ![zm, zc, scale, sum, inverse_sum, inertia_weight].iter().all(|x| x.is_finite())
            || inverse_sum <= 0.0
            || (spec.inertance_pa_s2_m3 > 0.0 && (zm == 0.0 || inertia_weight == 0.0))
            || (spec.compliance_m3_pa.is_some() && zc == 0.0)
        {
            return Err(WaveguideError("series load discrete coefficients are not representable"));
        }
        Ok(Self {
            spec, state: ImpedanceState::default(), port_impedance, dt,
            inverse_sum, inertia_weight, inertia_coefficient: zm, compliance_coefficient: zc,
            sqrt_inertance: fs_math::det::sqrt(spec.inertance_pa_s2_m3),
            sqrt_compliance: fs_math::det::sqrt(spec.compliance_m3_pa.unwrap_or(0.0)),
        })
    }

    /// Bind admitted initial physical storage without disguising it as an input impulse.
    /// Omitted inertance/compliance coordinates must be exactly zero. Initial
    /// energy belongs to this load; it is not credited as source work.
    ///
    /// # Errors
    /// As `new`, nonfinite state, a nonzero omitted coordinate, or unrepresentable energy.
    pub fn new_with_state(
        spec: SeriesImpedanceSpec,
        port_impedance: f64,
        dt: f64,
        state: ImpedanceState,
    ) -> Result<Self, WaveguideError> {
        let mut load = Self::new(spec, port_impedance, dt)?;
        if !state.inertive_flow_m3_s.is_finite()
            || !state.compliance_pressure_pa.is_finite()
            || (spec.inertance_pa_s2_m3 == 0.0 && state.inertive_flow_m3_s != 0.0)
            || (spec.compliance_m3_pa.is_none() && state.compliance_pressure_pa != 0.0)
            || !load.energy_at(state).is_finite()
        {
            return Err(WaveguideError(
                "series load initial state or storage is not representable",
            ));
        }
        load.state = state;
        Ok(load)
    }

    /// Physical sample interval [s], shared with a coupled boundary.
    #[must_use]
    pub const fn time_step_s(&self) -> f64 {
        self.dt
    }

    /// Pressure/volume-flow wave reference [Pa s/m^3], not a physical series loss.
    #[must_use]
    pub const fn port_impedance(&self) -> f64 {
        self.port_impedance
    }

    /// Step-mean affine pressure `p = history + coefficient * U`, where U
    /// enters this load. The existing midpoint R-L-C equation supplies both
    /// values; no delay, filter fit or additional dissipation is introduced.
    ///
    /// # Errors
    /// The affine pressure or positive coefficient sum is not representable.
    pub fn affine_pressure(&self) -> Result<(f64, f64), WaveguideError> {
        let zm = self.inertia_coefficient;
        let coefficient = self.spec.resistance_pa_s_m3 + zm + self.compliance_coefficient;
        let history = self.state.compliance_pressure_pa - zm * self.state.inertive_flow_m3_s;
        if !history.is_finite() || !coefficient.is_finite() {
            return Err(WaveguideError(
                "series load flow-driven port is not representable",
            ));
        }
        Ok((history, coefficient))
    }

    /// Immutable coefficient declaration; changing it would require material work.
    #[must_use]
    pub const fn spec(&self) -> &SeriesImpedanceSpec { &self.spec }

    /// Accepted storage coordinates, unchanged by previews and refusals.
    #[must_use]
    pub const fn state(&self) -> ImpedanceState { self.state }

    fn energy_at(&self, state: ImpedanceState) -> f64 {
        let u = self.sqrt_inertance * state.inertive_flow_m3_s;
        let p = self.sqrt_compliance * state.compliance_pressure_pa;
        0.5 * u * u + 0.5 * p * p
    }

    /// Independently evaluated quadratic storage [J], not accumulated port work.
    #[must_use]
    pub fn stored_energy_j(&self) -> f64 { self.energy_at(self.state) }

    /// Solve the reactive boundary and characteristic port simultaneously.
    ///
    /// # Errors
    /// A nonfinite incident wave, state, reflected wave, energy or work.
    pub fn preview_step(&self, incident: f64) -> Result<ImpedanceFrame, WaveguideError> {
        self.preview_with_loss(incident, None)
    }

    pub(crate) fn preview_with_loss(
        &self,
        incident: f64,
        loss: Option<crate::quadratic_loss::QuadraticLossSpec>,
    ) -> Result<ImpedanceFrame, WaveguideError> {
        let old = self.state;
        // (Z + R + 2L/dt + dt/(2C)) U_mid = 2a + 2L/dt U_0 - p_c0.
        let mut flow = 2.0 * (incident * self.inverse_sum)
            + self.inertia_weight * old.inertive_flow_m3_s
            - old.compliance_pressure_pa * self.inverse_sum;
        let quadratic_power = if let Some(loss) = loss {
            flow = loss.solve(flow, self.inverse_sum)?;
            loss.at_flow(flow)?.1
        } else {
            0.0
        };
        let reflected = incident - self.port_impedance * flow;
        let pressure = incident + reflected;
        self.frame_at_flow(flow, pressure, reflected, quadratic_power)
    }

    fn next_storage(&self, flow: f64, effort: f64) -> ImpedanceState {
        ImpedanceState {
            inertive_flow_m3_s: if self.spec.inertance_pa_s2_m3 > 0.0 {
                2.0 * flow - self.state.inertive_flow_m3_s
            } else {
                0.0
            },
            compliance_pressure_pa: effort,
        }
    }

    fn frame_at_flow(
        &self,
        flow: f64,
        pressure: f64,
        reflected: f64,
        quadratic_power: f64,
    ) -> Result<ImpedanceFrame, WaveguideError> {
        let effort = if self.spec.compliance_m3_pa.is_some() {
            self.state.compliance_pressure_pa + 2.0 * (self.compliance_coefficient * flow)
        } else {
            0.0
        };
        let state = self.next_storage(flow, effort);
        let stored_energy_j = self.energy_at(state);
        let frame = ImpedanceFrame {
            state,
            reflected_pressure_pa: reflected,
            pressure_pa: pressure,
            flow_m3_s: flow,
            stored_energy_j,
            storage_change_j: stored_energy_j - self.stored_energy_j(),
            dissipated_energy_j: (self.spec.resistance_pa_s_m3 * flow) * (flow * self.dt)
                + quadratic_power * self.dt,
            supplied_work_j: pressure * (flow * self.dt),
        };
        if ![
            flow,
            reflected,
            pressure,
            state.inertive_flow_m3_s,
            state.compliance_pressure_pa,
            stored_energy_j,
            frame.storage_change_j,
            frame.dissipated_energy_j,
            frame.supplied_work_j,
            frame.balance_residual_j(),
        ]
        .iter()
        .all(|x| x.is_finite())
        {
            return Err(WaveguideError("series load step left the finite set"));
        }
        Ok(frame)
    }

    /// Original storage update after a caller has solved the SAME step flow
    /// using `affine_pressure`. Positive flow enters the passive load.
    /// The returned wave uses this owner's declared reference only for observation.
    ///
    /// # Errors
    /// Nonfinite flow, pressure, state, wave, storage or work.
    pub fn preview_at_flow(&self, flow: f64) -> Result<ImpedanceFrame, WaveguideError> {
        let (history, coefficient) = self.affine_pressure()?;
        let pressure = history + coefficient * flow;
        let reflected = 0.5 * pressure - (0.5 * self.port_impedance) * flow;
        self.frame_at_flow(flow, pressure, reflected, 0.0)
    }

    /// Accept one externally solved flow after the immutable preview succeeds.
    /// Refusal preserves all original storage.
    pub fn step_at_flow(&mut self, flow: f64) -> Result<ImpedanceFrame, WaveguideError> {
        let frame = self.preview_at_flow(flow)?;
        self.accept_frame(frame);
        Ok(frame)
    }

    // Private to this module and its network owner: never accept a caller-forged
    // or stale preview through the public API.
    pub(crate) fn accept_frame(&mut self, frame: ImpedanceFrame) { self.state = frame.state; }

    /// Advance after an immutable preview succeeds. No allocation or partial state.
    ///
    /// # Errors
    /// Same numerical admission as `preview_step`.
    pub fn step(&mut self, incident: f64) -> Result<ImpedanceFrame, WaveguideError> {
        let frame = self.preview_step(incident)?;
        self.accept_frame(frame);
        Ok(frame)
    }
}

/// One translating mount shared by any number of incident lines. The
/// effort/flow pair here is force and linear velocity. A unit-area piston
/// maps this to the series owner without changing power or stored energy.
/// The sum of the line impedances is a boundary load, never material drag.
#[derive(Clone, Copy, Debug)]
pub struct TranslatingMount {
    load: SeriesImpedance,
    stiffness: f64,
    displacement: f64,
    rate: f64,
    resistance: f64,
    mobility: f64,
}

impl TranslatingMount {
    /// Bind a point mass, viscous restraint and elastic support to a port.
    /// For a pivoted bar use its inertia divided by the lever arm squared.
    ///
    /// # Errors
    /// Refuses negative, nonfinite or unrepresentable coefficients.
    pub fn new(
        mass_kg: f64,
        drag_n_s_m: f64,
        stiffness_n_m: f64,
        line_impedance_n_s_m: f64,
        dt_s: f64,
    ) -> Result<Self, WaveguideError> {
        let spec = SeriesImpedanceSpec {
            resistance_pa_s_m3: drag_n_s_m,
            inertance_pa_s2_m3: mass_kg,
            compliance_m3_pa: (stiffness_n_m != 0.).then(|| stiffness_n_m.recip()),
        };
        let load = SeriesImpedance::new(spec, line_impedance_n_s_m, dt_s)?;
        Self::bind(load, stiffness_n_m, dt_s.recip())
    }

    /// A freely translating point attachment driven by lines of summed
    /// characteristic impedance in N s/m. Accept the native step rate in Hz.
    ///
    /// # Errors
    /// Refuses nonpositive, nonfinite or unrepresentable parameters.
    pub fn free_mass(mass_kg: f64, line_impedance_n_s_m: f64, rate_hz: f64)
        -> Result<Self, WaveguideError>
    {
        if mass_kg <= 0.0 {
            return Err(WaveguideError("a free attachment needs positive mass"));
        }
        let spec = SeriesImpedanceSpec {
            resistance_pa_s_m3: 0.0,
            inertance_pa_s2_m3: mass_kg,
            compliance_m3_pa: None,
        };
        let load = SeriesImpedance::bind(
            spec, line_impedance_n_s_m, rate_hz.recip(), 2.0 * (mass_kg * rate_hz),
        )?;
        Self::bind(load, 0.0, rate_hz)
    }

    fn bind(load: SeriesImpedance, stiffness_n_m: f64, rate: f64) -> Result<Self, WaveguideError> {
        let resistance = load.affine_pressure()?.1 + load.port_impedance;
        let mobility = resistance.recip();
        if !rate.is_finite() || !mobility.is_finite() || mobility <= 0. {
            return Err(WaveguideError("unrepresentable mechanical mobility"));
        }
        Ok(Self {
            load, stiffness: stiffness_n_m, displacement: 0., rate, resistance, mobility,
        })
    }

    /// Solve for common midpoint velocity in m/s. Supply the sum of
    /// blocked forces (2 Z a for each incident velocity wave a). Each
    /// reflected velocity is v - a, so sum Z(a² - (v-a)²) equals F v.
    ///
    /// # Errors
    /// No state changes when the underlying energy or port solve refuses.
    #[inline]
    pub fn advance(&mut self, blocked_force_n: f64) -> Result<f64, WaveguideError> {
        // Stay in displacement coordinates. Updating force by integrating
        // k*v instead changes rounding and the time a dry contact releases.
        let history = self.load.affine_pressure()?.0;
        let net = blocked_force_n - history;
        let v = if self.stiffness == 0. {
            net / self.resistance
        } else {
            self.mobility * net
        };
        let x = self.displacement + v / self.rate;
        let state = self.load.next_storage(v, self.stiffness * x);
        if !v.is_finite() || !x.is_finite() || !self.load.energy_at(state).is_finite() {
            return Err(WaveguideError("unrepresentable mechanical storage"));
        }
        self.load.state = state;
        self.displacement = x;
        Ok(v)
    }

    /// Scatter the two incident velocity waves on lines of equal
    /// impedance. Their sum of impedances was bound at construction.
    ///
    /// # Errors
    /// Same admission and storage checks as [Self::advance].
    #[inline]
    pub fn scatter_pair(&mut self, [a, b]: [f64; 2]) -> Result<[f64; 2], WaveguideError> {
        let v = self.advance(self.load.port_impedance * (a + b))?;
        Ok([v - a, v - b])
    }

    /// Translation from the rest position, in metres.
    #[must_use]
    pub fn displacement_m(&self) -> f64 { self.displacement }

    /// End-of-step velocity of the moving mass in m/s. A massless
    /// restraint stores no inertial coordinate.
    #[must_use]
    pub fn mass_velocity_m_s(&self) -> Option<f64> {
        (self.load.spec.inertance_pa_s2_m3 > 0.0).then_some(self.load.state.inertive_flow_m3_s)
    }

    /// Kinetic plus elastic energy of this mount.
    #[must_use]
    pub fn stored_energy_j(&self) -> f64 { self.load.stored_energy_j() }
}

#[cfg(test)]
mod mount_tests {
    use super::TranslatingMount;

    #[test]
    fn g1_free_carriage_on_unequal_haul_lines() {
        let (mass, rate, z, incident) = (2.4, 500., [8., 12.], [0.4, -0.1]);
        let drag = z[0] + z[1];
        let drive = 2. * (z[0] * incident[0] + z[1] * incident[1]);
        let mut carriage = TranslatingMount::free_mass(mass, drag, rate).unwrap();
        for _ in 0..500 {
            carriage.advance(drive).unwrap();
        }
        let exact = drive / drag * (1. - (-drag / mass).exp());
        assert!((carriage.mass_velocity_m_s().unwrap() - exact).abs() < 2e-8);
        for value in [0., -1., f64::NAN, f64::INFINITY] {
            assert!(TranslatingMount::free_mass(value, drag, rate).is_err());
            assert!(TranslatingMount::free_mass(mass, drag, value).is_err());
        }
    }

    #[test]
    fn g0_unequal_cables_exchange_work_at_a_suspended_payload() {
        let dt = 0.0002;
        let z = [7., 3., 12.];
        let mut load = TranslatingMount::new(2., 0., 400., z.iter().sum(), dt).unwrap();
        let mut work = 0.;
        for n in 0..3000 {
            let a = [if n < 100 { 0.2 } else { 0. }, 0., if n < 40 { -0.1 } else { 0. }];
            let f = (0..3).map(|i| 2. * z[i] * a[i]).sum();
            let v = load.advance(f).unwrap();
            for (incident, impedance) in a.into_iter().zip(z) {
                work += dt * impedance * (incident * incident - (v - incident).powi(2));
            }
            assert!((work - load.stored_energy_j()).abs() < 1e-14);
        }
        let before = load.stored_energy_j();
        assert!(before > 0.);
        assert!(load.advance(f64::NAN).is_err());
        assert_eq!(before.to_bits(), load.stored_energy_j().to_bits());
    }
}
