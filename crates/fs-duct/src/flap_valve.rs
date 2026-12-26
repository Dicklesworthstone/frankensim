//! Two facing flaps that swing with the flow and stretch away from each
//! other: a valve that opens and shuts itself on the pressure across it.
//!
//! Lips, vocal folds, a soft palate, a collapsing rubber outlet and the
//! leaves of a duckbill check valve are this one mechanism. Each flap is a
//! mass on an isotropic spring that can move along the stream and across
//! it. The two motions share one mass, so the valve can work on either side
//! of the resonance of the duct it feeds: swinging alone would hold it
//! above, stretching alone below.
//!
//! Structure and contact follow S. Adachi and M. Sato, "Trumpet sound
//! simulation using a two-dimensional lip vibration model", J. Acoust. Soc.
//! Am. 99, 1200 (1996), doi:10.1121/1.414601. Two things are stated here
//! rather than taken over: the pressure force on a flap is the one whose
//! work equals pressure drop times the volume the flap sweeps, and the slit
//! has viscous drag, so a nearly shut valve passes little.
//!
//! The edges may be curved, so that they meet at the ends of the slit first
//! and in the middle last. Then the open area goes as a power of the opening
//! above one, as it does for the lips of brass players filmed by S. Bromage,
//! M. Campbell and J. Gilbert, "Open areas of vibrating lips in trombone
//! playing" (2010), HAL hal-00474644. Straight edges shut along their whole
//! length at one instant, and the jet then stops with a click whose harmonics
//! do not fall off.

use super::solve_quadratic_flow;

/// Geometry and contact of the pair. All lengths in metres.
#[derive(Clone, Copy, Debug)]
pub struct FlapSpec {
    /// Width of the slit, across the stream.
    pub width_m: f64,
    /// Thickness of a flap edge, along the stream.
    pub thickness_m: f64,
    /// Where a flap is hinged: along the stream, and out from the middle.
    pub hinge_m: [f64; 2],
    /// Quality factor of a free flap.
    pub quality_open: f64,
    /// Quality factor while the edges press on each other.
    pub quality_shut: f64,
    /// Extra stiffness across the stream in contact, over the free one.
    pub contact_stiffness: f64,
    /// Section the jet mixes out over `[m^2]`.
    pub downstream_area_m2: f64,
    /// How much nearer to each other the edges stand at the ends of the slit
    /// than in the middle. Zero is a pair of straight edges.
    pub edge_sag_m: f64,
    /// Power of the distance from the middle with which they close in: 2 for
    /// arcs, 1 for a diamond. While the slit is shorter than the flaps, its
    /// area goes as the opening to the power `1 + 1 / edge_power`.
    pub edge_power: f64,
}

impl FlapSpec {
    /// Area of the slit and the integral of its height cubed over its width
    /// (what laminar drag asks for), with the edges `gap` apart in the
    /// middle.
    fn slit(&self, gap: f64) -> (f64, f64) {
        if self.edge_sag_m <= 0.0 || gap <= 0.0 {
            return (self.width_m * gap, self.width_m * gap * gap * gap);
        }
        // At s of the half width the edges stand gap - sag s^p apart.
        let p = self.edge_power;
        let open = (gap / self.edge_sag_m).powf(1.0 / p).min(1.0);
        let end = self.edge_sag_m * open.powf(p);
        let area = open * (gap - end / (p + 1.0));
        let cube = open
            * (gap * gap * gap - 3.0 * gap * gap * end / (p + 1.0)
                + 3.0 * gap * end * end / (2.0 * p + 1.0)
                - end * end * end / (3.0 * p + 1.0));
        (self.width_m * area, self.width_m * cube)
    }
}

/// What muscles or a setting screw decide, free to change at any step.
#[derive(Clone, Copy, Debug)]
pub struct FlapSetting {
    /// Moving mass of both flaps `[kg]`.
    pub mass_kg: f64,
    /// Stiffness of both flaps `[N/m]`.
    pub stiffness_n_m: f64,
    /// Rest position of an edge: along the stream, and out from the middle.
    pub rest_m: [f64; 2],
}

/// Pressure of one side at mid step with the valve shut `[Pa]`, and its
/// change per unit of flow pushed into that side `[Pa s/m^3]`.
pub type SideLoad = (f64, f64);

/// Flows and forces of one step.
#[derive(Clone, Copy, Debug, Default)]
pub struct FlapReading {
    /// Flow through the slit `[m^3/s]`.
    pub jet_m3_s: f64,
    /// Volume the flaps sweep from the upstream to the downstream side
    /// `[m^3/s]`.
    pub swept_m3_s: f64,
    /// Pressure in the slit `[Pa]`.
    pub slit_pa: f64,
    /// Force pressing the edges together `[N]`.
    pub contact_n: f64,
    /// Power taken from the pressure difference by the moving flaps `[W]`.
    pub swept_w: f64,
}

/// State of the pair. Both flaps move alike.
#[derive(Clone, Copy, Debug)]
pub struct FlapValve {
    spec: FlapSpec,
    /// Edge position `[m]`: along the stream, and out from the middle.
    pub position_m: [f64; 2],
    /// Edge velocity `[m/s]`.
    pub velocity_m_s: [f64; 2],
    jet: f64,
    jet_area: f64,
}

impl FlapValve {
    /// A pair at rest in its setting.
    ///
    /// # Errors
    /// Refuses dimensions or quality factors that are not positive.
    pub fn new(spec: FlapSpec, at: FlapSetting) -> Result<Self, &'static str> {
        let good = |x: f64| x.is_finite() && x > 0.0;
        if ![
            spec.width_m,
            spec.thickness_m,
            spec.quality_open,
            spec.quality_shut,
            spec.downstream_area_m2,
        ]
        .into_iter()
        .all(good)
            || !(spec.contact_stiffness >= 0.0)
            || !(spec.edge_sag_m >= 0.0 && spec.edge_sag_m.is_finite())
            || (spec.edge_sag_m > 0.0 && !good(spec.edge_power))
            || !spec.hinge_m.iter().chain(&at.rest_m).all(|x| x.is_finite())
            || !good(at.mass_kg)
            || !good(at.stiffness_n_m)
        {
            return Err("invalid flap valve");
        }
        Ok(Self {
            spec,
            position_m: at.rest_m,
            velocity_m_s: [0.0; 2],
            jet: 0.0,
            jet_area: 0.0,
        })
    }

    /// Distance between the edges in the middle of the slit `[m]`, zero in
    /// contact.
    #[must_use]
    pub fn gap_m(&self) -> f64 {
        (2.0 * self.position_m[1]).max(0.0)
    }

    /// Open area `[m^2]`.
    #[must_use]
    pub fn area_m2(&self) -> f64 {
        self.spec.slit(self.gap_m()).0
    }

    /// Area the last jet went through `[m^2]`. A law that needs the speed of
    /// the jet takes this one: [`Self::area_m2`] is already that of the next
    /// instant, and in a slit that is shutting the quotient would run away.
    #[must_use]
    pub fn jet_area_m2(&self) -> f64 {
        self.jet_area
    }

    /// Flow through the slit after the last step `[m^3/s]`.
    #[must_use]
    pub fn jet_m3_s(&self) -> f64 {
        self.jet
    }

    /// Advance flow and flaps together by `dt`. The caller passes the jet
    /// and the swept flow from its upstream to its downstream node.
    ///
    /// `unsteady_pa` is a pressure in series with the jet where it breaks
    /// up, zero for a quiet one. It drives the flow and does not press on
    /// the flaps.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        dt: f64,
        at: &FlapSetting,
        density: f64,
        kinematic_viscosity: f64,
        up: SideLoad,
        down: SideLoad,
        unsteady_pa: f64,
    ) -> FlapReading {
        let s = &self.spec;
        let arm = [
            self.position_m[0] - s.hinge_m[0],
            self.position_m[1] - s.hinge_m[1],
        ];
        let [vx, vy] = self.velocity_m_s;
        // Two triangles, one behind each flap.
        let swept = s.width_m * (arm[0] * vy - arm[1] * vx);
        let gap = self.gap_m();
        let (area, cube) = s.slit(gap);
        let z = up.1 + down.1;
        let drop = up.0 - down.0 - z * swept;
        let mut slit = 0.5 * (up.0 + down.0);
        if gap > 1.0e-7 {
            let (a, b) = (1.0 / area, 1.0 / s.downstream_area_m2);
            // Entry to the slit without loss, then mixing out over the
            // section behind it, which recovers part of the kinetic head.
            let head = 0.5 * a * a;
            let recovery = (b * (a - b)).max(0.0);
            let quad = density * (head - recovery).max(0.0);
            let inertia = density * s.thickness_m * a / dt;
            let viscous = 12.0 * density * kinematic_viscosity * s.thickness_m / cube;
            self.jet = solve_quadratic_flow(
                drop + unsteady_pa + inertia * self.jet,
                z + inertia + viscous,
                quad,
            );
            self.jet_area = area;
            let p_down = down.0 + down.1 * (self.jet + swept);
            slit = p_down - density * recovery * self.jet * self.jet.abs();
        } else {
            self.jet = 0.0;
        }
        // Work of the pressure drop on the two flaps equals drop times swept
        // volume. Each flap takes half. The loads already hold everything
        // swept up to where the flaps are now, so what this step sweeps is
        // left out of the force: the pair and the gas it squeezes then take
        // turns, and neither gains from the other.
        let across = up.0 - down.0 - z * self.jet;
        let push = 0.5 * s.width_m * across;
        let force = [
            -push * arm[1],
            push * arm[0] + s.width_m * s.thickness_m * slit,
        ];
        let shut = self.position_m[1] < 0.0;
        let m = 0.5 * at.mass_kg;
        let k = 0.5 * at.stiffness_n_m;
        let quality = if shut { s.quality_shut } else { s.quality_open };
        let c = (m * k).sqrt() / quality;
        let contact = if shut {
            -s.contact_stiffness * k * self.position_m[1]
        } else {
            0.0
        };
        let total = [
            force[0] - k * (self.position_m[0] - at.rest_m[0]),
            force[1] - k * (self.position_m[1] - at.rest_m[1]) + contact,
        ];
        for (axis, f) in total.into_iter().enumerate() {
            let v = (m * self.velocity_m_s[axis] + dt * (f - 0.5 * c * self.velocity_m_s[axis]))
                / (m + 0.5 * dt * c);
            self.velocity_m_s[axis] = v;
            self.position_m[axis] += dt * v;
        }
        // The volume moved is that of the new speed, which this force made.
        let [vx, vy] = self.velocity_m_s;
        let swept = s.width_m * (arm[0] * vy - arm[1] * vx);
        FlapReading {
            jet_m3_s: self.jet,
            swept_m3_s: swept,
            slit_pa: slit,
            contact_n: contact,
            swept_w: across * swept,
        }
    }
}

#[cfg(test)]
#[path = "flap_valve/tests.rs"]
mod tests;
