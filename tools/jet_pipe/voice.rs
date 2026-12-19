// Shared by the offline Cargo script and the browser binding.
// Only the caller supplies files, a player clock and a receiver.
#[allow(dead_code)]
#[path = "../../crates/fs-duct/src/live_duct.rs"]
mod duct;
#[allow(dead_code)]
#[path = "../../crates/fs-couple/src/turbulence_noise.rs"]
mod noise;
#[allow(dead_code)]
#[path = "../../crates/fs-couple/src/flue_loop/auvray_jet.rs"]
mod transfer;
use duct::*;
use noise::{ButterworthBandGaussian, FLUE_JET_NOISE_KERNEL};
use std::f64::consts::PI;
use transfer::{AuvrayJet, AuvraySpec};

const RATE: usize = 48000;
const HISTORY: usize = 4096;

// Characteristics on a moving span. In the coordinate s = x / W assume
// the mean stretch of the jet follows the lips. Then ds/dt = gamma U/W.
// Retard by travelled distance, never (current length / current speed)
// ticks into the past. In particular a slowing jet cannot replay a tongue
// attack backwards. Keep the clock independent of the observation windows.
struct Flight {
    path: [f64; HISTORY],
    now: f64,
    count: usize,
}

impl Flight {
    fn stream(&self, pos: usize, history: &[f64; HISTORY], s: f64) -> f64 {
        if self.count == 0 {
            return 0.;
        }
        // Walk the retained path just once from shortest to longest
        // delay. Each ray sees the same midpoint quadrature as the
        // fixed-speed control. Values newer than one tick are held.
        let mut age = 1;
        let mut right = (pos + HISTORY - 1) % HISTORY;
        let mut total = 0.;
        for i in (0..12).rev() {
            let target = self.now - s / (0.3 + 0.2 * (i as f64 + 0.5) / 12.);
            while self.path[right] > target {
                if age == self.count {
                    // No incident wave has arrived on this or slower rays.
                    return total / 12.;
                }
                age += 1;
                right = (right + HISTORY - 1) % HISTORY;
            }
            let mut v = history[right];
            if age > 1 {
                let next = (right + 1) % HISTORY;
                let frac = (target - self.path[right]) / (self.path[next] - self.path[right]);
                v += frac * (history[next] - v);
            }
            total += v;
        }
        total / 12.
    }

    fn advance(&mut self, pos: usize, distance: f64) {
        if distance == 0. {
            // A closed tongue breaks the jet, but not the sounding bore.
            self.count = 0;
            self.now = 0.;
            return;
        }
        self.path[pos] = self.now;
        self.count = (self.count + 1).min(HISTORY);
        self.now += distance;
    }
}

struct Mouth {
    flow: f64,
    cut: f64,
    rim: RadiationRim,
    noise: ButterworthBandGaussian,
    obstacle: Option<noise::ConstrictionNoise>,
    impact: Option<f64>,
    footprint: bool,
    past: [f64; HISTORY],
    flight: Option<Box<Flight>>,
    pos: usize,
    spread: bool,
    strip: bool,
    exposed_source: bool,
    finite_angle: bool,
    vena: bool,
    momentum_area: Option<f64>,
    image: Option<GasMedium>,
    baffle: bool,
    work: [f64; 5],
    centres: [f64; 13],
}

impl Mouth {
    // Aperture velocity, positive outwards. Auvray's delayed dipole drives
    // the aperture mass. Use the *same* midpoint flux for the duct, radiation
    // load and delayed velocity. No state changes ownership at a key change.
    fn step(
        &mut self,
        free: f64,
        z: f64,
        gas: GasMedium,
        dt: f64,
        jet: &AuvrayJet,
        drive: [f64; 5],
        throat: f64,
        depth: f64,
        observe: bool,
    ) -> [f64; 4] {
        let [p, w, h, span, offset] = drive;
        let rho = gas.density;
        let speed = (2.0 * p / rho).sqrt();
        let travel = jet.transit_s(speed) / dt;
        let sample = |delay: f64| {
            // pos is the next write slot. For a flight shorter than a
            // substep, hold the last completed sample instead of blending
            // it with the velocity from one entire ring ago.
            if delay < 1.0 {
                self.past[(self.pos + HISTORY - 1) % HISTORY]
            } else if delay < (HISTORY - 1) as f64 {
                let i = (self.pos + HISTORY - delay.floor() as usize) % HISTORY;
                let prev = self.past[(i + HISTORY - 1) % HISTORY];
                self.past[i] + delay.fract() * (prev - self.past[i])
            } else {
                0.0
            }
        };
        // Sensitivity to a finite spread of convection speeds. Midpoint
        // quadrature over de la Cuadra's two limiting channel classes.
        // The distribution inside these bounds is an assumption.
        let transverse = |s: f64| {
            if let Some(flight) = &self.flight {
                return flight.stream(self.pos, &self.past, s);
            }
            let travel = s * travel;
            if self.spread {
                (0..12)
                    .map(|i| sample(travel * 0.4 / (0.3 + 0.2 * (i as f64 + 0.5) / 12.0)))
                    .sum::<f64>()
                    / 12.0
            } else {
                sample(travel)
            }
        };
        let velocity = transverse(1.);
        // The linear receptivity uses the small-angle slope v/U. A finite
        // parcel heading has transverse direction cosine v/|(U,v)| instead.
        // Keep the measured small-signal coefficient and zero at rest.
        let incident = if self.finite_angle && speed > 0. {
            speed.hypot(velocity)
        } else {
            speed
        };
        let eta = jet.receptivity_s(incident) * velocity;
        if observe {
            // Sample along the jet with the same history, transport and
            // growth law, before inserting the latest mouth velocity.
            // At the exit use the last known velocity, never ring slot pos.
            for (j, centre) in self.centres[..12].iter_mut().enumerate() {
                let s = j as f64 / 12.;
                *centre = if speed == 0. {
                    0.
                } else {
                    let v = if j == 0 { sample(1.) } else { transverse(s) };
                    let incident = if self.finite_angle {
                        speed.hypot(v)
                    } else {
                        speed
                    };
                    h * jet.growth().powf(s) * v / incident
                };
            }
            self.centres[12] = eta;
        }
        let b = jet.half_width_m();
        let v = ((eta - offset) / b).tanh();
        let cut = b * span * speed * (1.0 + v);
        let strip_area = throat.min(0.0118488 * w);
        let source_area = if self.exposed_source {
            strip_area
        } else {
            w * span
        };
        let volume = rho * jet.source_length_m() * (cut - self.cut) / (source_area * dt);
        // Thwaites & Fletcher (1983) eq. 1. Use the Bickley momentum
        // integral, subtracting the quiescent flux at the *current* aim.
        // Integral of sech^4(u) du = tanh(u) - tanh(u)^3/3.
        let momentum = self.momentum_area.map_or(0., |area| {
            let integral = |y: f64| {
                let v = ((y - offset) / b).tanh();
                v - v.powi(3) / 3.
            };
            rho * speed.powi(2) * b * span * (integral(eta) - integral(0.)) / area
        });
        let dipole = volume + momentum;
        self.cut = cut;
        // The obstacle sees a strip of the Bickley jet centred on the
        // knife. Integrating sech² between d−1 and d+1 and dividing by
        // two gives tanh(1) (1−v²)/(1−tanh²(1) v²), v = tanh(d).
        // The smaller experiments use the point speed or the full jet.
        let turbulence = if let Some(bank) = &mut self.obstacle {
            let area = 2. * b * span;
            let speed = if self.footprint {
                let a = 1_f64.tanh();
                speed * a * (1. - v * v) / (1. - a * a * v * v)
            } else if self.impact.is_some() {
                speed * (1. - v.powi(2))
            } else {
                speed
            };
            let flux = speed * area;
            let source = bank.pressure_pa_stevens_scaled(flux, area, self.impact.unwrap_or(throat));
            bank.record(flux);
            source
        } else if speed * h / gas.kinematic_viscosity >= 700.0 {
            1.3e-3 * p * self.noise.step(0.045 * speed / h, 0.115 * speed / h, dt)
        } else {
            self.noise.skip();
            0.0
        };
        let mass = 2.0 * rho * depth / (throat * dt);
        if let Some(ext) = self.image {
            // Quasi-static, baffled equal-area piston (8r/3pi), plus
            // its low-ka image across the plane 1.8 mm behind the lip.
            // Carry the inertive flow through the change of coverage.
            let r = (strip_area / PI).sqrt();
            let (end, coeff) = if self.baffle {
                (
                    8. * r / (3. * PI) + strip_area / (2. * PI * (w + 0.0036)),
                    1.,
                )
            } else {
                (0.42 * strip_area.sqrt(), 0.45)
            };
            let old_flow = self.rim.flow;
            self.rim = RadiationRim::new(r, end, coeff, ext, dt);
            self.rim.flow = old_flow;
        }
        let rim = self.rim.step_impedance();
        // Lip coverage does not shrink the riser, but it constricts the
        // vena contracta. Charge the loss on the same area the jet senses.
        let opening = if self.vena { strip_area } else { throat };
        let separation = 0.5 * rho / (0.6 * opening).powi(2);
        let q = solve_quadratic_flow(
            free + dipole + turbulence + mass * self.flow + rim * self.rim.flow,
            mass + z + rim,
            separation,
        );
        // Multiply the midpoint port balance by displaced volume. Positive
        // duct work leaves the pipe. This local balance excludes jet supply
        // formation and the duct interior, and is not a whole-system audit.
        for (total, pressure) in self.work.iter_mut().zip([
            free - z * q,
            dipole + turbulence,
            mass * (q - self.flow),
            rim * (q - self.rim.flow),
            separation * q.abs() * q,
        ]) {
            *total += pressure * q * dt;
        }
        self.flow = 2.0 * q - self.flow;
        self.rim.flow += self.rim.mass_step * rim * (q - self.rim.flow);
        // Flow at the jet exits through the uncovered part of the window.
        // Approximate that strip by the projected front width times reach.
        self.past[self.pos] = q / if self.strip { strip_area } else { throat };
        if let Some(flight) = &mut self.flight {
            flight.advance(self.pos, dt * speed / w);
        }
        self.pos = (self.pos + 1) % HISTORY;
        [q, eta, dipole, turbulence]
    }
}

struct Instrument {
    geometry: BranchedDuctSpec,
    bore: BranchedDuct,
    mouth: Mouth,
    law: AuvraySpec,
    sub: usize,
    dt: f64,
    throat: f64,
    depth: f64,
}

fn instrument(spec: &[f64], sheet: Option<&[f64]>, mode: &str) -> Result<Instrument, &'static str> {
    let transport = mode == "transport";
    let footprint = mode == "footprint" || transport;
    let impact = mode == "impact" || footprint;
    let obstacle = mode == "obstacle" || impact;
    let mode = if obstacle { "lip" } else { mode };
    if !matches!(
        mode,
        "single" | "spread" | "strip" | "source" | "angle" | "vena" | "momentum" | "face" | "lip"
    ) {
        return Err("unknown jet experiment");
    }
    if spec.len() < 10
        || spec.iter().any(|v| !v.is_finite() || *v <= 0.)
        || spec[..3].iter().any(|v| v.fract() != 0.)
    {
        return Err("invalid device geometry");
    }
    let mut fields = spec.iter().copied();
    let mut get = || fields.next().expect("validated device dimensions");
    let cells = get() as usize;
    let sub = get() as usize;
    let count = get() as usize;
    let length = get();
    let stub = get();
    let throat = get();
    let depth = get();
    let gas = GasMedium {
        density: get(),
        bulk_modulus: get(),
        kinematic_viscosity: get(),
        prandtl: 0.71,
        gamma: 1.4,
    };
    let ext = GasMedium {
        density: 1.20410543,
        bulk_modulus: 1.20410543 * 343.233814_f64.powi(2),
        kinematic_viscosity: 1.51e-5,
        prandtl: 0.71,
        gamma: 1.4,
    };
    if !(8..=512).contains(&cells)
        || !(2..=12).contains(&sub)
        || count > 32
        || spec.len() != 11 + cells + 4 * count
    {
        return Err("invalid grid, substep count or branch dimensions");
    }
    let dt = 1.0 / (RATE * sub) as f64;
    if gas.sound_speed() * dt >= 0.8 * length / cells as f64 {
        return Err("unstable grid, increase substeps");
    }
    let areas: Vec<_> = (0..=cells).map(|_| PI * get().powi(2)).collect();
    let ports: Vec<_> = (0..count)
        .map(|_| SideBranchPortSpec {
            x_m: get(),
            radius_m: get(),
            chimney_m: get(),
            main_radius_m: get(),
            radiation_coeff: 0.38,
        })
        .collect();
    let inlet = areas[0];
    let geometry = BranchedDuctSpec {
        length_m: length,
        cells,
        gas_inlet: gas,
        gas_outlet: gas,
        gas_exterior: ext,
        upstream_stub: Some(StubCavitySpec {
            length_m: stub,
            area_near_m2: areas[0],
            area_far_m2: areas[0],
        }),
        node_areas_m2: areas,
        side_ports: ports,
        corrected_branches: true,
        termination: TerminationKind::Unflanged,
    };
    let bore = if let Some(values) = sheet {
        let &[density, young, poisson, loss, thickness] = values else {
            return Err("expected density, modulus, Poisson ratio, loss and thickness");
        };
        BranchedDuct::elastic(
            &geometry,
            dt,
            ElasticSheet {
                density,
                young,
                poisson,
                loss,
                thickness,
            },
        )?
    } else {
        BranchedDuct::new(&geometry, dt)
    };
    let mouth = Mouth {
        flow: 0.,
        cut: 0.,
        rim: RadiationRim::new((throat / PI).sqrt(), 0.42 * throat.sqrt(), 0.45, ext, dt),
        noise: ButterworthBandGaussian::new(14, FLUE_JET_NOISE_KERNEL),
        impact: impact.then_some(inlet),
        footprint,
        obstacle: if obstacle {
            Some(noise::ConstrictionNoise::new(
                noise::ConstrictionNoiseCard {
                    seed: 14,
                    duct_radius_m: (throat / PI).sqrt(),
                },
                dt,
            )?)
        } else {
            None
        },
        past: [0.; HISTORY],
        flight: transport.then(|| {
            Box::new(Flight {
                path: [0.; HISTORY],
                count: 0,
                now: 0.,
            })
        }),
        pos: 0,
        spread: mode != "single",
        strip: !matches!(mode, "single" | "spread"),
        finite_angle: matches!(mode, "angle" | "vena" | "momentum" | "face" | "lip"),
        vena: matches!(mode, "vena" | "momentum" | "face" | "lip"),
        image: matches!(mode, "face" | "lip").then_some(ext),
        baffle: mode == "face",
        momentum_area: (mode == "momentum").then_some(inlet),
        exposed_source: mode == "source",
        work: [0.; 5],
        centres: [0.; 13],
    };
    let law = AuvraySpec::new(0.3, 0.4, "Auvray2014-TableI")?;
    Ok(Instrument {
        geometry,
        bore,
        mouth,
        law,
        sub,
        dt,
        throat,
        depth,
    })
}
