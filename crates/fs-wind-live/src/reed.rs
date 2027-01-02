//! Single- or double-reed pressure/volume-flow boundary. Positive motion opens the slit.
//! The jet feeds the duct, while the moving reed removes A * velocity from it.
use crate::bending::Beam;
use crate::profile::{Gas, Profile};
use crate::slot::{Opening, Rim};
#[path = "../../fs-couple/src/bernoulli_aperture/viscous/separated_jet.rs"]
mod separated;

#[derive(Default, Copy, Clone, Debug)]
pub struct Reading {
    /// Effective moving mass, including the tongue during contact, in kg.
    pub mass: f64,
    pub gap: f64,
    pub velocity: f64,
    /// Total flow through the reed channel, excluding swept volume.
    pub jet: f64,
    /// Both side openings together, already included in jet.
    pub rail_flow: f64,
    pub rail_gap: f64,
    pub swept: f64,
    pub pressure_force: f64,
    pub spring: f64,
    pub damping: f64,
    pub contact: f64,
    pub tongue: f64,
    /// Total lip force in N, positive towards the facing. Only resolved
    /// for beams. Its incremental effect is already included in spring.
    pub lip_force: f64,
}

impl Reading {
    pub fn resultant(self) -> f64 {
        self.pressure_force + self.spring + self.damping + self.contact + self.tongue
    }
}

pub(crate) struct Reed {
    pub gap: f64,
    speed: f64,
    pub rest: f64,
    pub face: f64,
    pub tongue_projection: f64,
    pub beam: Option<Box<Beam>>,
    slit: Slit,
    k: f64,
    load: Option<TongueLoad>,
    resistance: f64,
    inertia: f64,
    lay: f64,
    seat: f64,
    half_dt: f64,
}

pub(crate) struct Slit {
    bevel: f64,
    /// Set when the leaves are arched across the slot. Their corners then
    /// meet first. None keeps the straight edge and its exact arithmetic.
    arched: Option<Rim>,
    /// Share of a closing driven by pressure that stays as arch.
    arch: f64,
    // Protrusion of a compliant pad beyond the rim and its transverse
    // sag at the ends of the slot, both in metres.
    cover: [f64; 2],
    loss: f64,
    recovery: f64,
    tip: Channel,
    rails: Option<Channel>,
    rail_mode: f64,
    pub(super) span_mm: f64,
}

// Straight sides begin 3 mm behind the tip. Integrate linear clearances on
// the 1 mm beam grid up to the lower lip, including a partial last cell.
fn rail_weights(span_mm: f64) -> impl Iterator<Item = (usize, f64)> {
    let n = span_mm.floor() as usize;
    let u = span_mm - n as f64;
    (0..=n + 1).map(move |i| {
        let mut w = if i == 0 { 0. } else { 0.5 };
        if i < n {
            w += 0.5;
        } else if i == n {
            w += u - 0.5 * u * u;
        } else {
            w = 0.5 * u * u;
        }
        (i + 3, w)
    })
}

struct Channel {
    width: f64,
    rho: f64,
    channel: f64,
    length: f64,
    viscosity: f64,
    entrance: Option<&'static Entrance>,
    mixing: Option<Mixing>,
    air_mass: f64,
    jet_speed: f64,
    jet_area: f64,
}

/// A contracted stream returns to the throat area before the duct
/// broadens. Divide pressures by rho/2 and write v = Q/A. Borda–Carnot
/// loses (v/Cc-v)^2 in the expansion, the duct loses zeta v², and the
/// outlet carries (Q/S)^2. Thus Cc and the net discharge coefficient
/// can be quite different. See also fs-duct::valve_port and Grothe
/// (TU Dresden, §4.1, eqs. 4.13–17). As in the short-channel model,
/// use a signed passive continuation through flow reversal.
#[derive(Clone, Copy)]
struct Mixing {
    loss: f64,
    width_over_area: f64,
}

impl crate::Voice {
    /// Choose a single-slot inlet feeding an expansion. The three
    /// parameters are vena contracta area / throat area, downstream
    /// dissipation in throat velocity heads and outlet area, m².
    /// Examples include a tapered intake, an unloading check valve
    /// and a reed feeding a diffuser. This replaces the free jet and
    /// any separately specified pressure recovery. It keeps longitudinal
    /// fluid momentum and viscous drag within the narrow slot.
    pub fn mixed_intake(
        mut self,
        contraction: f64,
        loss: f64,
        outlet_m2: f64,
    ) -> Result<Self, crate::Refusal> {
        let slit = &mut self.reed.slit;
        let expansion = (contraction.recip() - 1.).powi(2);
        let ratio = slit.tip.width / outlet_m2;
        if slit.rails.is_some()
            || !(0. < contraction && contraction <= 1.)
            || !(0. <= loss && (expansion + loss).is_finite())
            || !(outlet_m2 > 0. && outlet_m2.is_finite() && (ratio * ratio).is_finite())
        {
            return Err(crate::Refusal::Reed);
        }
        slit.recovery = 0.;
        slit.tip.mixing = Some(Mixing {
            loss: expansion + loss,
            width_over_area: ratio,
        });
        Ok(self)
    }
}

/// Chatziioannou & Hofmann (2015), doi:10.3813/AAA.918827, Eq. 1, Table I
/// and Fig. 9. Approximate peak increments read from their fitted curves
/// (synthetic reed). The independent variable here is applied force relative
/// to the card's full touch. Keep the existing projected force instead of
/// additionally imposing the paper's reduction in rest gap.
struct TongueLoad {
    mass: f64,
    damping_rate: f64,
    full_force: f64,
    applied: f64,
}

/// Mechanical load of the tongue before projection onto the blade.
pub(crate) struct Touch {
    pub force: f64,
    pub mass: f64,
    pub drag: f64,
}

impl TongueLoad {
    fn coefficients(&self, area: f64) -> (f64, f64) {
        let u = self.applied / self.full_force;
        let mass = self.mass + area * (0.166 - 0.033) * u;
        let rate = self.damping_rate + (600_000. - 3_000.) * u;
        (mass, mass * rate)
    }
}

/// Positive root of b*x + a*x*|x| = drive, also well conditioned at a = 0.
#[inline]
pub(crate) fn quadratic(drive: f64, b: f64, a: f64) -> f64 {
    if drive == 0. {
        return 0.;
    }
    2.0 * drive / (b + (b * b + 4.0 * a * drive.abs()).sqrt())
}

impl Reed {
    pub fn new(profile: &Profile, air: Gas, dt: f64, setup: crate::Setup) -> Option<Self> {
        let [
            rest,
            width,
            closing,
            mass,
            k,
            zeta,
            lay,
            exponent,
            seat,
            loss,
        ] = profile.reed;
        assert!(closing > 0.0 && k > 0.0 && mass > 0.0 && exponent == 2.0 && loss == 0.0);
        // Card values were multiplied by the equivalent area during lowering.
        // Retain the pressure-domain coefficients, including the lay reaction.
        // Pressure work and swept volume must use exactly the same area.
        let original = k * rest / closing;
        let beam = if setup.reed_model.distributed() {
            Some(Box::new(Beam::new(profile, dt, setup.lip_center_m)?))
        } else {
            None
        };
        let rest = beam.as_ref().map_or(rest, |b| rest.max(b.minimum_rest));
        let span_mm = beam.as_ref().map_or(4.5, |b| 1000. * b.lip_start - 3.);
        if span_mm <= 0. {
            return None;
        }
        let (face, tongue_projection) = if let Some(b) = beam.as_ref() {
            (b.area, b.tongue)
        } else if profile.recovery.is_some() {
            (original, 1.)
        } else if setup.tapered_reed {
            (profile.blade.area, profile.blade.tongue)
        } else {
            (original, 0.908037)
        };
        let a = face / original;
        let (mass, k, lay) = (a * mass, a * k, a * lay);
        // Worman measured a stiffer, lighter loaded reed. Substitute
        // only the mechanical coefficients. Keep the same lay and area.
        let (mass, k, zeta) = if setup.reed_model == crate::ReedModel::Firm {
            (
                face * 0.0231,
                face * 12.4e6,
                67.0 / (2. * (0.0231_f64 * 12.4e6).sqrt()),
            )
        } else {
            (mass, k, zeta)
        };
        let moving = setup.moving_reed;
        let load = (moving && setup.tongue_load).then_some(TongueLoad {
            mass,
            damping_rate: 2.0 * zeta * (k / mass).sqrt(),
            full_force: profile.tongue_force,
            applied: 0.,
        });
        let channel = |width, length| Channel {
            width,
            rho: air.density,
            channel: 12.0 * air.nu * air.density * length,
            length,
            viscosity: air.nu * air.density,
            entrance: setup.separated_jet.then(Entrance::shared),
            mixing: None,
            air_mass: if setup.unsteady {
                air.density * length / dt
            } else {
                0.
            },
            jet_speed: 0.,
            jet_area: 0.,
        };
        Some(Self {
            gap: rest,
            speed: 0.0,
            rest,
            face,
            tongue_projection,
            beam,
            k,
            lay,
            seat,
            load,
            resistance: if moving {
                2.0 * zeta * (mass * k).sqrt()
            } else {
                0.0
            },
            inertia: if moving { 2.0 * mass / dt } else { 0.0 },
            half_dt: 0.5 * dt,
            slit: Slit {
                bevel: profile.edge[0],
                // At rest the corners just touch: bow = 3/2 of the mean.
                arched: profile.arch.map(|kept| Rim {
                    tilt: profile.edge[0],
                    bow: kept * rest,
                    yielding: 1.5 - kept,
                }),
                arch: profile.arch.unwrap_or_default(),
                cover: [0.; 2],
                loss: profile.edge[1],
                recovery: profile
                    .recovery
                    .map_or(0., |(cp, area)| 0.5 * air.density * cp / (area * area)),
                tip: channel(width, profile.slit),
                // Dalmont et al. (2003), §4.4. Model the side gaps as two
                // symmetric slots in parallel. The rail width is a 1 mm
                // estimate (Gibson, The Clarinet 10:4), not an M30 survey.
                rails: setup.side_rails.then(|| channel(2e-3 * span_mm, 0.001)),
                span_mm,
                rail_mode: rail_weights(span_mm)
                    .map(|(j, w)| w * profile.blade.displacement(j as f64 * 0.001))
                    .sum::<f64>()
                    / span_mm,
            },
        })
    }

    /// Beam preload is tabulated. A lumped spring can close to the
    /// beginning of its lay without applying any contact preload.
    pub fn minimum_rest(&self) -> f64 {
        self.beam.as_ref().map_or(self.seat, |b| b.minimum_rest)
    }

    /// Interpolate modal properties, without exchanging the oscillator
    /// or its displacement. The same face projects force and swept flux.
    pub(crate) fn support(&mut self, p: &Profile, u: f64) {
        let [h, _, pm, m, k, z, ..] = p.reed;
        let [h1, pm1, m1, k1, z1] = p.pinched.unwrap();
        // Beyond the second load, advance the effective clamp in mm.
        // Same rectangular cantilever projection on the shortened scrape:
        // stiffness scales as L^-3, mass and pressure area as L. This is
        // an estimate, including the participating tissue, not a shell solve.
        let length = 1. - (u - 1.).max(0.) / 11.;
        let u = u.min(1.);
        let mix = |a: f64, b: f64| a + u * (b - a);
        self.face = mix(k * h / pm, k1 * h1 / pm1);
        self.k = mix(k, k1);
        self.face *= length;
        self.k /= length.powi(3);
        let mass = mix(m, m1) * length;
        let damping_rate = 2. * mix(z, z1) * (self.k / mass).sqrt();
        let (mass, resistance) = if let Some(load) = &mut self.load {
            load.mass = mass;
            load.damping_rate = damping_rate;
            load.coefficients(self.face)
        } else {
            (mass, mass * damping_rate)
        };
        self.mass_change(mass, resistance);
    }

    fn touch(&mut self, force: f64) {
        let Some(load) = &mut self.load else { return };
        if load.applied == force {
            return;
        }
        load.applied = force;
        let (mass, resistance) = load.coefficients(self.face);
        self.mass_change(mass, resistance);
    }

    fn mass_change(&mut self, mass: f64, resistance: f64) {
        let next = mass / self.half_dt;
        // Newly attached mass arrives at rest. Conserve momentum at capture.
        // Departing mass takes its own momentum away. Neither transition
        // injects energy just by changing the coefficient.
        if next > self.inertia {
            self.speed *= self.inertia / next;
        }
        self.inertia = next;
        self.resistance = resistance;
    }

    // Midpoint force balance solves the quadratic lay penetration analytically.
    // The returned derivative is for the simultaneous pressure solve below.
    fn opening(&self, dp: f64, rest: f64, tongue: f64) -> (Reading, f64, f64, f64) {
        let pressure_force = -self.face * dp;
        let moving = self.inertia > 0.0;
        let stiff = if moving {
            self.k + (self.inertia + self.resistance) / self.half_dt
        } else {
            self.k
        };
        let free = self.gap
            + (self.k * (rest - self.gap) + self.inertia * self.speed + pressure_force - tongue)
                / stiff;
        let (gap, contact, slope) =
            if self.slit.bevel > 0. || self.slit.arched.is_some() || self.slit.loss > 0. {
                self.seating(free, stiff)
            } else {
                let penetration = quadratic((self.seat - free).max(0.0), 1.0, self.lay / stiff);
                let contact = self.lay * penetration * penetration;
                (
                    free + contact / stiff,
                    contact,
                    2.0 * self.lay * penetration,
                )
            };
        let dh = -self.face / (stiff + slope);
        let (velocity, dv) = if moving {
            ((gap - self.gap) / self.half_dt, dh / self.half_dt)
        } else {
            (0.0, 0.0)
        };
        let reading = Reading {
            mass: self.inertia * self.half_dt,
            gap,
            velocity,
            rail_gap: (self.slit.rail_mode * gap).max(0.),
            swept: -self.face * velocity,
            pressure_force,
            spring: self.k * (rest - gap),
            damping: -self.resistance * velocity,
            contact,
            tongue: -tongue,
            ..Reading::default()
        };
        (reading, dh, -self.face * dv, self.slit.rail_mode * dh)
    }

    // Integrate the quadratic lay over a straight but skew closing edge.
    // With local gap h+a*u, -1<=u<=1, average positive opening and
    // squared indentation analytically over their respective subdomains.
    // fs-dcontact's Hunt–Crossley unilateral loss uses ONE relative speed
    // and caps the dissipative force at separation. The derivative includes
    // velocity and the moving contact line. The residual is increasing and
    // concave up to a sign convention: from free, Newton steps stay below
    // the root since the nonnegative reaction is convex and nonincreasing.
    fn seating(&self, free: f64, stiff: f64) -> (f64, f64, f64) {
        let a = self.slit.bevel;
        let chi = self.slit.loss / self.half_dt;
        let mut h = free;
        for _ in 0..12 {
            let d = self.seat - h;
            let w = 1. - chi * (h - self.gap);
            if w <= 0. {
                return (free, 0., 0.);
            }
            let (elastic, tangent) = if let Some(rim) = &self.slit.arched {
                let [force, growth] = rim.overlap(-d);
                if growth <= 0. {
                    return (free, 0., 0.);
                }
                (self.lay * force, self.lay * growth)
            } else if d <= -a {
                return (free, 0., 0.);
            } else if d >= a {
                (self.lay * (d * d + a * a / 3.), 2. * self.lay * d)
            } else {
                let k = self.lay * (d + a) * (d + a) / (2. * a);
                (k * (d + a) / 3., k)
            };
            let reaction = elastic * w;
            let slope = tangent * w + chi * elastic;
            let r = stiff * (h - free) - reaction;
            if r.abs() < 1e-10 {
                return (h, reaction, slope);
            }
            h -= r / (stiff + slope);
        }
        // The enclosing simultaneous pressure solve rejects a nonfinite
        // response and does not advance the blade.
        (f64::NAN, 0., 0.)
    }

    /// A rounded pad meeting the edge from below. The rim must sink
    /// through its own gauge before tissue can project into the slot.
    #[cfg(all(
        feature = "fine-grid",
        any(test, not(target_arch = "wasm32"), not(feature = "direct-contact"))
    ))]
    pub(crate) fn cover(&mut self, indentation: f64, radius: f64) {
        let channel = &self.slit.tip;
        self.slit.cover = [
            (indentation - channel.length).max(0.),
            channel.width.powi(2) / (8. * radius),
        ];
    }

    pub(crate) fn section(&self, h: f64) -> [f64; 3] {
        let open = self.slit.aperture(h);
        [open.mean, open.share, self.slit.bevel]
    }

    pub fn step(
        &mut self,
        drive: f64,
        z: f64,
        rest: f64,
        tongue: f64,
        fluctuation: f64,
    ) -> Option<Reading> {
        self.touch(tongue);
        if let Some(rim) = &mut self.slit.arched {
            // The lips press the arch flat while they set the rest opening.
            rim.bow = self.slit.arch * rest;
        }
        let result = if let Some(beam) = &mut self.beam {
            let (mass, drag) = self
                .load
                .as_ref()
                .map(|l| {
                    let (m, c) = l.coefficients(self.face);
                    (m - l.mass, c - l.damping_rate * l.mass)
                })
                .unwrap_or_default();
            beam.step(
                &self.slit,
                drive,
                z,
                rest,
                Touch {
                    force: tongue,
                    mass,
                    drag,
                },
                fluctuation,
            )?
        } else {
            let (state, _) = self.slit.solve(drive, z, fluctuation, |dp| {
                self.opening(dp, rest, tongue * self.tongue_projection)
            })?;
            if self.inertia > 0.0 {
                self.gap += 2.0 * self.half_dt * state.velocity;
                self.speed = 2.0 * state.velocity - self.speed;
            } else {
                self.gap = state.gap;
            }
            state
        };
        let hydraulic = self.slit.aperture(result.gap).mean;
        self.slit
            .tip
            .accept(hydraulic, result.jet - result.rail_flow);
        if let Some(rails) = &mut self.slit.rails {
            rails.accept(result.rail_gap, result.rail_flow);
        }
        Some(result)
    }

    pub fn jet(&self) -> (f64, f64) {
        let tip = &self.slit.tip;
        if let Some(r) = &self.slit.rails {
            // Equivalent mixing speed for the one downstream noise source.
            let area = tip.jet_area + r.jet_area;
            if area > 0. {
                return (
                    (tip.jet_speed * tip.jet_area + r.jet_speed * r.jet_area) / area,
                    area,
                );
            }
        }
        (tip.jet_speed, tip.jet_area)
    }
}

// Van Zon's entrance branch has only one dimensionless coordinate.
// With u² = v_boundary / |v| the pressure drop is rho v² K(u).
// Interpolate K AND its consistent tangent. No instrument or audio data
// occur in this table. The square root removes the singular slope at 0.
const DIVISIONS: usize = 128;
struct Entrance([[f64; 2]; DIVISIONS + 1]);
impl Entrance {
    fn shared() -> &'static Self {
        static TABLE: std::sync::OnceLock<Entrance> = std::sync::OnceLock::new();
        TABLE.get_or_init(|| {
            Self(std::array::from_fn(|i| {
                let u = i as f64 / DIVISIONS as f64;
                let d = separated::thickness(separated::F_C * u * u);
                let k = 0.5 / (1. - d).powi(2);
                let slope = if i == 0 {
                    (2. * separated::F_C).sqrt()
                } else {
                    2. * separated::F_C * u / (d * (1. + 4. * d) * (1. - d))
                };
                [k, slope / DIVISIONS as f64]
            }))
        })
    }
    #[inline]
    fn coefficient(&self, u: f64) -> (f64, f64) {
        let x = u * DIVISIONS as f64;
        let i = (x as usize).min(DIVISIONS - 1);
        let t = x - i as f64;
        let [a, b] = self.0[i];
        let [y, m] = self.0[i + 1];
        let c = 3. * (y - a) - 2. * b - m;
        let d = b + m - 2. * (y - a);
        (
            a + t * (b + t * (c + t * d)),
            DIVISIONS as f64 * (b + t * (2. * c + 3. * d * t)),
        )
    }
}

impl Channel {
    fn accept(&mut self, gap: f64, flow: f64) {
        self.jet_area = self.width * gap.max(0.);
        self.jet_speed = if self.jet_area > 0. {
            flow / self.jet_area
        } else {
            0.
        };
    }
    fn attached(&self, table: &Entrance, gap: f64, drive: f64) -> Option<(f64, separated::Drop)> {
        let boundary = separated::boundary_speed(gap, self.length, self.rho, self.viscosity);
        let k = separated::TAIL + 12. * separated::C;
        if drive <= (self.rho * k * boundary + self.air_mass) * boundary {
            let speed = separated::speed_for_drive(
                gap,
                self.length,
                self.rho,
                self.viscosity,
                self.air_mass,
                0.,
                drive,
            )?;
            return Some((
                speed,
                separated::drop_at(speed, gap, self.length, self.rho, self.viscosity),
            ));
        }
        // Invert only the developing region, using the Bernoulli upper
        // bound as the starting point. The other branches are quadratics.
        let mut v = quadratic(drive, self.air_mass, 0.5 * self.rho);
        for _ in 0..8 {
            let u = (boundary / v).sqrt();
            let (k, dk) = table.coefficient(u);
            let dp = self.rho * v * v * k;
            let residual = dp + self.air_mass * v - drive;
            let d_dv = self.rho * v * (2. * k - 0.5 * u * dk);
            if residual.abs() <= 1e-12 * drive {
                let d_dh = -self.rho * v * v * u * dk * (self.length - gap)
                    / (gap * (self.length - 2. * gap));
                return Some((v, separated::Drop { dp, d_dv, d_dh }));
            }
            v = (v - residual / (d_dv + self.air_mass)).max(boundary);
        }
        None
    }

    // van Zon et al. (1990). The two stationary data sets bracket an
    // unmeasured interval, 3 < L/h < 4. Interpolate the fraction of the
    // width carrying reattached flow, at common effective pressure. This
    // preserves dissipation and avoids a step as the moving tip crosses it.
    fn separated_speed(
        &self,
        table: &Entrance,
        drive: f64,
        gap: f64,
        dh: f64,
    ) -> Option<(f64, f64)> {
        let k = 0.5 * self.rho / separated::CONTRACTION.powi(2);
        let short = quadratic(drive, self.air_mass, k);
        let ds = 1.0 / (self.air_mass + 2. * k * short.abs()).max(f64::EPSILON);
        if self.length <= separated::NO_REATTACHMENT * gap {
            return Some((short, ds));
        }
        let (v, law) = self.attached(table, gap, drive.abs())?;
        let long = drive.signum() * v;
        let dl = (1. - drive.signum() * law.d_dh * dh) / (self.air_mass + law.d_dv);
        let u = self.length / gap - separated::NO_REATTACHMENT;
        if u >= 1. {
            return Some((long, dl));
        }
        let w = u * u * (3. - 2. * u);
        let dw = -6. * u * (1. - u) * self.length / (gap * gap);
        Some((
            short + w * (long - short),
            ds + w * (dl - ds) + dw * dh * (long - short),
        ))
    }

    /// `gap` carries the open height averaged over the width, which passes
    /// the flow, and the height that sets the friction. In an arched slot
    /// about to shut the air still crosses the tall middle.
    fn flow(
        &self,
        dp: f64,
        fluctuation: f64,
        [gap, height]: [f64; 2],
        [dgap, dheight]: [f64; 2],
    ) -> Option<(f64, f64)> {
        // The same dissipative law handles reverse pressure and a sealed slit.
        if gap > 0.0 {
            let viscous = self.channel / (height * height);
            // A short channel has fluid momentum too. Backward Euler for the
            // plug acceleration rho*L*dv/dt keeps a closing gap dissipative.
            // The fluctuating drop acts at the jet. Only the coupled
            // mouth and bore pressures act across the entire reed face.
            let drive = dp + fluctuation + self.air_mass * self.jet_speed;
            let (speed, ds) = if let Some(mix) = self.mixing {
                let m = mix.width_over_area * gap;
                let k = 0.5 * self.rho * (mix.loss + m * m);
                let dk = self.rho * m * mix.width_over_area * dgap;
                let speed = quadratic(drive, viscous + self.air_mass, k);
                let ds = (1. + 2. * viscous * speed * dheight / height - dk * speed * speed.abs())
                    / (viscous + self.air_mass + 2. * k * speed.abs());
                (speed, ds)
            } else if let Some(table) = self.entrance {
                self.separated_speed(table, drive, height, dheight)?
            } else {
                let speed = quadratic(drive, viscous + self.air_mass, 0.5 * self.rho);
                let ds = (1.0 + 2.0 * viscous * speed * dheight / height)
                    / (viscous + self.air_mass + self.rho * speed.abs());
                (speed, ds)
            };
            Some((
                self.width * gap * speed,
                self.width * (speed * dgap + gap * ds),
            ))
        } else {
            Some((0., 0.))
        }
    }
}

impl Slit {
    fn aperture(&self, h: f64) -> Opening {
        if let Some(rim) = &self.arched {
            return rim.aperture(h, self.cover);
        }
        let (mean, share) = self.straight(h);
        Opening {
            mean,
            share,
            slope: share,
            height: mean,
            growth: share,
        }
    }

    fn straight(&self, h: f64) -> (f64, f64) {
        let a = self.bevel;
        if h <= -a {
            return (0., 0.);
        }
        let (area, width) = if h >= a {
            (h, 1.)
        } else {
            ((h + a) * (h + a) / (4. * a), (h + a) / (2. * a))
        };
        let [d, b] = self.cover;
        if d <= 0. {
            return (area, width);
        }
        // Average [h + a u - (d - b u²)₊]₊ over -1..1. Subtract the
        // parabolic cap only where the original slit was open. Then
        // restore any excess where the cap reached the opposite rim.
        // Only that last interval affects the derivative w.r.t. h.
        if d >= b + h + a {
            return (0., 0.);
        }
        let cap = (d / b).sqrt().min(1.);
        let lo = (1. - 2. * width).max(-cap);
        if lo >= cap {
            return (area, width);
        }
        let integral =
            |l: f64, r: f64, top: f64| 0.5 * (r - l) * (top - b / 3. * (r * r + r * l + l * l));
        let open = area - integral(lo, cap, d);
        let centre = -a / (2. * b);
        let excess = d - h - centre * a * 0.5;
        let reach = (excess.max(0.) / b).sqrt();
        let left = (lo - centre).max(-reach);
        let right = (cap - centre).min(reach);
        if left < right {
            (
                (open + integral(left, right, excess)).max(0.),
                (width - 0.5 * (right - left)).max(0.),
            )
        } else {
            (open.max(0.), width)
        }
    }
    pub(super) fn side_weights(&self) -> impl Iterator<Item = (usize, f64)> {
        rail_weights(self.span_mm)
    }

    pub fn has_rails(&self) -> bool {
        self.rails.is_some()
    }
    /// Solve deltaP = mouth - P_free - Z*(jet + swept) simultaneously
    /// with reed motion, including the derivatives of gap and swept flow.
    pub(crate) fn solve(
        &self,
        drive: f64,
        z: f64,
        fluctuation: f64,
        response: impl Fn(f64) -> (Reading, f64, f64, f64),
    ) -> Option<(Reading, f64)> {
        let mut dp = drive;
        let mut hi = 100_000.0_f64.max(2.0 * drive.abs());
        let mut lo = -hi;
        // The quasistatic diagnostic can have a negative differential
        // impedance. Force bracket contraction after the Newton iterations.
        for iteration in 0..72 {
            let (mut state, dh, mut slope, dr) = response(dp);
            if !state.gap.is_finite() {
                return None;
            }
            let open = self.aperture(state.gap);
            let (tip, dq) = self.tip.flow(
                dp,
                fluctuation,
                [open.mean, open.height],
                [dh * open.slope, dh * open.growth],
            )?;
            state.jet = tip;
            slope += dq;
            if let Some(rails) = &self.rails {
                let (q, dq) = rails.flow(dp, fluctuation, [state.rail_gap; 2], [dr; 2])?;
                state.rail_flow = q;
                state.jet += q;
                slope += dq;
            }
            // dp acts on the blades upstream of the diffuser. Only a
            // forward jet recovers C_p rho (Q/S_c)^2 / 2 downstream.
            let gain = self.recovery * state.jet.max(0.);
            let residual = dp - drive + z * (state.jet + state.swept) - gain * state.jet;
            if residual.abs() < 1e-7 {
                return Some((state, dp));
            }
            if residual > 0.0 {
                hi = dp;
            } else {
                lo = dp;
            }
            let trial = dp - residual / (1.0 + z * slope - 2. * gain * dq);
            dp = if iteration < 20 && trial > lo && trial < hi {
                trial
            } else {
                0.5 * (lo + hi)
            };
        }
        None
    }
}

#[cfg(feature = "fine-grid")]
#[test]
fn g1_rounded_plunger_on_a_skew_valve_slot() {
    // A compliant dispenser seal, 6 mm wide, 0.1 mm rim, 10 mm
    // transverse radius. Independent midpoint strips resolve the two
    // unblocked corners and count the ones exposed to a change of lift.
    let mut v = crate::Voice::new(crate::Setup::default()).unwrap();
    let r = &mut v.reed;
    r.slit.tip.width = 0.006;
    r.slit.tip.length = 0.0001;
    let n = 16384;
    for slope in [0., 0.00008] {
        r.slit.bevel = slope;
        for compression in [0., 0.0001, 0.0002, 0.00047, 0.00063, 0.001] {
            r.cover(compression, 0.010);
            for h in [-0.000035, 0.00004, 0.00018, 0.0004] {
                let (mut sum, mut count) = (0., 0.);
                for i in 0..n {
                    let x = 0.006 * ((i as f64 + 0.5) / n as f64 - 0.5);
                    let mask = (compression - 0.0001 - x * x / 0.020).max(0.);
                    let gap = h + slope * x / 0.003 - mask;
                    sum += gap.max(0.);
                    count += f64::from(gap > 0.);
                }
                let Opening {
                    mean,
                    slope: tangent,
                    ..
                } = r.slit.aperture(h);
                assert!((mean - sum / n as f64).abs() < 1e-11);
                assert!((tangent - count / n as f64).abs() < 2. / n as f64);
            }
        }
    }
}

#[cfg(feature = "fine-grid")]
#[test]
fn g1_opposed_valve_gaskets_share_the_approach() {
    use crate::{Setup, Voice, profile};
    // Two identical quadratic gaskets squeezed between parallel platens.
    // A single gasket balancing F0 at compression d must balance the same
    // load in a stack at total compression 2d. Each gasket sees v/2.
    let mut v = Voice::new(Setup {
        description: profile::CONSERVATOIRE_WET.yielding_pair(),
        tapered_reed: false,
        ..Setup::default()
    })
    .unwrap();
    let r = &mut v.reed;
    r.slit.bevel = 0.;
    let d = 60e-6;
    let f0 = r.k * r.rest;
    for speed in [-1., 0., 1., 2.5] {
        let h = -2. * d;
        r.gap = h - r.half_dt * speed;
        let force = f0 * (1. - speed / 2.).max(0.);
        let spring = 50_000.;
        let (gap, load, _) = r.seating(h - force / spring, spring);
        assert!((gap - h).abs() < 1e-12);
        assert!((load - force).abs() < 1e-9);
        assert!((load - f0) * speed <= 1e-9);
    }
}

#[cfg(feature = "fine-grid")]
#[test]
fn g0_partial_contact_and_virtual_work() {
    use crate::{Setup, Voice, profile};
    let mut v = Voice::new(Setup {
        description: profile::CONSERVATOIRE_WET,
        tapered_reed: false,
        separated_jet: true,
        side_loss: true,
        ..Setup::default()
    })
    .unwrap();
    let r = &mut v.reed;
    let a = r.slit.bevel;
    let [midpoint, width, spread] = r.section(0.);
    assert!((midpoint / a - 0.25).abs() <= f64::EPSILON);
    assert_eq!([width, spread], [0.5, a]);
    // Independent strip quadrature. Cross both ends of the moving contact
    // line, including re-opening quickly enough to saturate the loss law.
    let n = 4096;
    for u in [-1.2, -1., -0.75, 0., 0.5, 1., 1.25] {
        let h = u * a;
        let (mut height, mut reaction) = (0., 0.);
        for j in 0..n {
            let local = h + a * ((2 * j + 1) as f64 / n as f64 - 1.);
            height += local.max(0.) / n as f64;
            reaction += r.lay * local.min(0.).powi(2) / n as f64;
        }
        let [opening, fraction, _] = r.section(h);
        assert!((height - opening).abs() < 1e-12);
        let eps = 1e-10;
        let diff = (r.section(h + eps)[0] - r.section(h - eps)[0]) / (2. * eps);
        assert!((diff - fraction).abs() < 1e-6);
        for speed in [-1.2, 0., 0.4, 1.3] {
            r.gap = h - r.half_dt * speed;
            let expected = reaction * (1. - r.slit.loss * speed).max(0.);
            let stiffness = 2e6;
            let free = h - expected / stiffness;
            let (gap, force, slope) = r.seating(free, stiffness);
            assert!((gap - h).abs() < 1e-12 && (force - expected).abs() < 2e-7);
            assert!(force >= 0. && (force - reaction) * speed <= 1e-7);
            let d = (r.seating(free + eps, stiffness).0 - r.seating(free - eps, stiffness).0)
                / (2. * eps);
            assert!((d - stiffness / (stiffness + slope)).abs() < 2e-5);
        }
    }
}

#[test]
fn g2_steady_aperture() {
    use crate::{ReedModel, Setup, Voice};
    // Dalmont, Gilbert & Ollivier (2003), §4.5, different artificial
    // embouchures. Compare scales at fixed rest gap without a resonator.
    let v = Voice::new(Setup {
        side_rails: true,
        reed_model: ReedModel::Firm,
        separated_jet: true,
        moving_reed: false,
        unsteady: false,
        ..Setup::default()
    })
    .unwrap();
    let r = &v.reed;
    let s = &r.slit;
    let (mut peak, mut width) = (0., 0.);
    for i in 1..=200 {
        let p = i as f64 * 25.;
        let (x, _) = s.solve(p, 0., 0., |dp| r.opening(dp, 0.0004, 0.)).unwrap();
        assert!(x.rail_flow > 0. && x.rail_flow < x.jet);
        if x.jet > peak {
            peak = x.jet;
            width = peak / (x.gap * (2. * p / s.tip.rho).sqrt());
        }
    }
    eprintln!(
        "peak {:.1} cm³/s, effective width {:.2} mm",
        peak * 1e6,
        width * 1e3
    );
    assert!((200e-6..600e-6).contains(&peak));
    assert!((0.012..0.018).contains(&width));
}

#[test]
fn g1_duct_expansion_work_and_moving_gate() {
    use crate::{Setup, Voice};
    // A small ventilation damper. Prescribe velocity and calculate
    // the required fan head by summing individual losses in Pa.
    let area = 48e-6;
    let c = 0.64;
    let v = Voice::new(Setup {
        unsteady: false,
        ..Setup::default()
    })
    .unwrap()
    .mixed_intake(c, 0.21, area)
    .unwrap();
    let s = &v.reed.slit.tip;
    let h: f64 = 0.00062;
    for speed in [-3.0_f64, 1.7, 22.] {
        let q = speed * h * s.width;
        let mixing = (speed / c - speed).powi(2);
        let duct = 0.21 * speed.powi(2) + (q / area).powi(2);
        let shear = 12. * s.viscosity * s.length * speed / (h * h);
        let dp = 0.5 * s.rho * speed.signum() * (mixing + duct) + shear;
        let flow = |x: f64| {
            let a = h - 1.3e-7 * x;
            s.flow(dp + x, 0., [a, a], [-1.3e-7; 2]).unwrap()
        };
        let (found, tangent) = flow(0.);
        assert!(dp * found > 0.);
        assert!((found / q - 1.).abs() < 1e-12);
        let d = dp.abs() * 1e-5;
        let numerical = (flow(d).0 - flow(-d).0) / (2. * d);
        assert!((tangent / numerical - 1.).abs() < 1e-7);
    }
}

#[test]
fn g0_entrance_matches_stationary_law_and_gap_tangent() {
    use crate::{Setup, Voice};
    for unsteady in [false, true] {
        let voice = Voice::new(Setup {
            separated_jet: true,
            unsteady,
            ..Setup::default()
        })
        .unwrap();
        let s = &voice.reed.slit.tip;
        let table = s.entrance.unwrap();
        for h in [0.00003, 0.00013, 0.00028, 0.00036, 0.00043, 0.0005] {
            for p in [0.02, 1., 30., 300., 2000., 5200., 12000.] {
                let exact =
                    separated::speed_for_drive(h, s.length, s.rho, s.viscosity, s.air_mass, 0., p)
                        .unwrap();
                let (v, _) = s.separated_speed(table, p, h, 0.).unwrap();
                if !(3.0..4.0).contains(&(s.length / h)) {
                    assert!((v / exact - 1.).abs() < 1e-8);
                    let dp =
                        separated::drop_at(v, h, s.length, s.rho, s.viscosity).dp + s.air_mass * v;
                    assert!((dp / p - 1.).abs() < 1e-8);
                }
                for sign in [-1., 1.] {
                    let dh = -1. / 12.4e6;
                    let (speed, tangent) = s.separated_speed(table, sign * p, h, dh).unwrap();
                    assert_eq!(speed, sign * v);
                    let delta = p * 1e-6;
                    let at = |d: f64| {
                        s.separated_speed(table, sign * p + d, h + d * dh, 0.)
                            .unwrap()
                            .0
                    };
                    let difference = (at(delta) - at(-delta)) / (2. * delta);
                    assert!((tangent - difference).abs() < 1e-6 * (1e-4 + difference.abs()));
                }
            }
        }
    }
}
