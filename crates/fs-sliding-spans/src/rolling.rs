//! No-slip contact of a round cable with a moving guide. Examples
//! include a hoist rope, a cable-towed carriage and winding wire
//! running through a traverse guide. All velocities are in m/s.
//! Spin is the tangential speed at the top of the section. At the
//! bottom, v_guide = v_axis - spin. The guide has no rotational DOF.

#[derive(Clone)]
pub(super) struct RollingContact {
    z: f64,
    rate: f64,
    mobility: f64,
    pub(super) stiffness: f64,
    pub(super) displacement: f64,
    incoming: [f64; 2],
    free_spin: f64,
}

impl RollingContact {
    /// Surface impedance in N s/m, groove stiffness in N/m, sample rate in Hz.
    pub(super) fn new(z: f64, stiffness: f64, rate: f64) -> Option<Self> {
        let mobility = (2. * z + 0.5 * stiffness / rate).recip();
        if !stiffness.is_finite()
            || stiffness < 0.
            || !(z > 0. && rate > 0.)
            || !rate.is_finite()
            || !mobility.is_normal()
        {
            return None;
        }
        Some(Self {
            z,
            rate,
            mobility,
            stiffness,
            displacement: 0.,
            incoming: [0.; 2],
            free_spin: 0.,
        })
    }

    pub(super) fn impedance(&self, lateral_z: f64) -> f64 {
        (0.5 / lateral_z + self.mobility).recip()
    }

    /// Sum of the two incident lateral waves, and both twist waves.
    /// With offset x in the groove, restoring force k*x acts through
    /// the axis. Evaluate it at x + spin*dt/2 to balance stored energy.
    pub(super) fn incident(&mut self, lateral: f64, twist: [f64; 2]) -> f64 {
        self.incoming = twist;
        self.free_spin = self.mobility
            * (2. * self.z * (twist[0] + twist[1]) - self.stiffness * self.displacement);
        lateral - self.free_spin
    }

    /// Guide velocity and force on the guide -> axis velocity and
    /// both outgoing twist waves, ordered as on entry.
    pub(super) fn scatter(&mut self, guide: f64, force: f64) -> (f64, [f64; 2]) {
        let spin = self.free_spin + self.mobility * force;
        self.displacement += spin / self.rate;
        (guide + spin, self.incoming.map(|b| spin - b))
    }
}
