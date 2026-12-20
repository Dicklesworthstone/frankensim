//! Free-field compact volume sources in a homogeneous medium.
//! Positive flux is out of the source. The receiver cannot drive a source.
use std::f64::consts::PI;

/// Axis-aligned enclosure. Each face reflects a pressure wave once.
#[derive(Clone, Copy, Debug)]
pub struct ReflectionBox {
    /// Lower corner, metres.
    pub low_m: [f64; 3],
    /// Upper corner, metres.
    pub high_m: [f64; 3],
    /// Pressure reflection coefficients, low and high face of each axis.
    pub reflection: [[f64; 2]; 3],
}

/// Pressure capsule. A missing look direction gives an omnidirectional pickup.
#[derive(Clone, Copy, Debug)]
pub struct Capsule {
    /// Position, metres.
    pub position_m: [f64; 3],
    /// Direction of maximum sensitivity for a cardioid, any nonzero length.
    pub look: Option<[f64; 3]>,
}

struct Path {
    lag: usize,
    first: f64,
    second: f64,
}

impl Path {
    fn ray(r: f64, weight: f64, density: f64, delay: f64) -> Result<Self, &'static str> {
        let gain = density * weight / (4. * PI * r);
        if !gain.is_finite() || !(0.0..1_048_575.).contains(&delay) {
            return Err("coincident source or unsupported propagation delay");
        }
        Ok(Self {
            lag: delay as usize,
            first: gain * (1. - delay.fract()),
            second: gain * delay.fract(),
        })
    }
}

struct Source {
    previous_m3_s: f64,
    paths: Vec<Path>,
}

// At fixed locations propagation and differentiation commute. A Cartesian
// receiver accumulates arrivals before differentiation, so adding walls
// costs no extra history. A radial scan uses fixed source order and
// interpolates each time derivative separately for coherent comparisons.
enum History {
    Arrivals { samples: Vec<f64>, previous: f64 },
    Derivatives(Vec<f64>),
}

/// Retarded pressure from any collection of compact sources. For example,
/// each exhaust can supply its own flow history under a common ventilation
/// controller. Positions and observations are independent of the flow solver.
pub struct FlowReceiver {
    sources: Vec<Source>,
    history: History,
    stride: usize,
    cursor: usize,
    rate_hz: f64,
}

impl FlowReceiver {
    fn from_sources(
        sources: Vec<Source>,
        rate_hz: f64,
        radial: bool,
    ) -> Result<Self, &'static str> {
        let lag = sources
            .iter()
            .flat_map(|s| s.paths.iter().map(|p| p.lag))
            .max()
            .ok_or("missing source")?;
        let stride = (lag + 2).next_power_of_two();
        let history = if radial {
            let samples = sources
                .len()
                .checked_mul(stride)
                .filter(|n| *n <= 4_194_304)
                .ok_or("receiver exceeds 32 MiB of flow history")?;
            History::Derivatives(vec![0.; samples])
        } else {
            History::Arrivals {
                samples: vec![0.; stride],
                previous: 0.,
            }
        };
        Ok(Self {
            sources,
            history,
            stride,
            cursor: 0,
            rate_hz,
        })
    }

    /// Axial source array, observed on a circle by a cardioid aimed at
    /// the array origin. The direction cosine specifies the component of
    /// the receiver's radial vector along the array. This form avoids
    /// constructing and renormalizing Cartesian axes for radial scans.
    pub fn radial(
        axial_m: &[f64],
        radius_m: f64,
        direction_cosine: f64,
        density_kg_m3: f64,
        speed_m_s: f64,
        rate_hz: f64,
    ) -> Result<Self, &'static str> {
        if !(-1.0..=1.0).contains(&direction_cosine)
            || ![radius_m, density_kg_m3, speed_m_s, rate_hz]
                .iter()
                .all(|v| v.is_finite() && *v > 0.)
        {
            return Err("invalid receiver radius, direction, medium or clock");
        }
        let mut sources = Vec::with_capacity(axial_m.len());
        for &x in axial_m {
            let sum = radius_m.powi(2) + x * x;
            let r2 = sum - 2. * radius_m * x * direction_cosine;
            let r = if r2 < 1e-8 * sum {
                // Avoid cancellation close to an end-on array.
                (radius_m - x * direction_cosine).hypot(x * (1. - direction_cosine.powi(2)).sqrt())
            } else {
                r2.sqrt()
            };
            let polar = 0.5 * (1. + ((radius_m - x * direction_cosine) / r).clamp(-1., 1.));
            sources.push(Source {
                previous_m3_s: 0.,
                paths: vec![Path::ray(r, polar, density_kg_m3, r * rate_hz / speed_m_s)?],
            });
        }
        Self::from_sources(sources, rate_hz, true)
    }

    /// Precompute direct and optional first-order mirror paths at a fixed clock.
    /// The source and receiver must be strictly inside any supplied enclosure.
    /// An excessive flight time is refused rather than shortened.
    pub fn new(
        positions_m: &[[f64; 3]],
        capsule: Capsule,
        enclosure: Option<ReflectionBox>,
        density_kg_m3: f64,
        speed_m_s: f64,
        rate_hz: f64,
    ) -> Result<Self, &'static str> {
        if positions_m.is_empty()
            || [density_kg_m3, speed_m_s, rate_hz]
                .iter()
                .any(|v| !v.is_finite() || *v <= 0.)
        {
            return Err("invalid source count, medium or receiver clock");
        }
        let norm = |v: [f64; 3]| v[0].hypot(v[1]).hypot(v[2]);
        let axis = if let Some(look) = capsule.look {
            let length = norm(look);
            if !length.is_finite() || length == 0. {
                return Err("invalid receiver direction");
            }
            Some(look.map(|v| v / length))
        } else {
            None
        };
        if let Some(room) = enclosure {
            let inside =
                |p: &[f64; 3]| (0..3).all(|j| room.low_m[j] < p[j] && p[j] < room.high_m[j]);
            if !inside(&capsule.position_m)
                || !positions_m.iter().all(inside)
                || room
                    .reflection
                    .iter()
                    .flatten()
                    .any(|r| !(-1.0..=1.0).contains(r))
            {
                return Err("source or receiver outside enclosure, or nonpassive wall");
            }
        }
        let mut sources = Vec::with_capacity(positions_m.len());
        for &site in positions_m {
            let mut paths = Vec::with_capacity(if enclosure.is_some() { 7 } else { 1 });
            let mut add = |image: [f64; 3], reflection: f64| {
                let ray: [f64; 3] = std::array::from_fn(|j| image[j] - capsule.position_m[j]);
                let r = (ray[0] * ray[0] + ray[1] * ray[1] + ray[2] * ray[2]).sqrt();
                let polar = axis.map_or(1., |a| {
                    let dot = a[0] * ray[0] + a[1] * ray[1] + a[2] * ray[2];
                    0.5 * (1. + (dot / r).clamp(-1., 1.))
                });
                paths.push(Path::ray(
                    r,
                    polar * reflection,
                    density_kg_m3,
                    r / (speed_m_s * rate_hz.recip()),
                )?);
                Ok::<(), &'static str>(())
            };
            add(site, 1.)?;
            if let Some(room) = enclosure {
                for (side, corner) in [room.low_m, room.high_m].iter().enumerate() {
                    for j in 0..3 {
                        let reflection = room.reflection[j][side];
                        if reflection != 0. {
                            let mut image = site;
                            image[j] = 2. * corner[j] - site[j];
                            add(image, reflection)?;
                        }
                    }
                }
            }
            sources.push(Source {
                previous_m3_s: 0.,
                paths,
            });
        }
        Self::from_sources(sources, rate_hz, false)
    }

    /// One pressure sample in Pa from simultaneous signed volume flows in
    /// m³/s. Missing or nonfinite data cannot advance the receiver clock.
    pub fn pressure(&mut self, flows_m3_s: &[f64]) -> Result<f64, &'static str> {
        if flows_m3_s.len() != self.sources.len() || !flows_m3_s.iter().all(|v| v.is_finite()) {
            return Err("expected one finite volume flow per source");
        }
        Ok(self.advance(|i| flows_m3_s[i]))
    }

    pub(super) fn advance(&mut self, flow: impl Fn(usize) -> f64) -> f64 {
        let mask = self.stride - 1;
        let derivatives = match &mut self.history {
            History::Arrivals { samples, previous } => {
                for (i, source) in self.sources.iter().enumerate() {
                    let q = flow(i);
                    if q != 0. {
                        for path in &source.paths {
                            let at = self.cursor + path.lag;
                            samples[at & mask] += q * path.first;
                            samples[(at + 1) & mask] += q * path.second;
                        }
                    }
                }
                let current = std::mem::take(&mut samples[self.cursor]);
                let result = (current - *previous) / self.rate_hz.recip();
                *previous = current;
                self.cursor = (self.cursor + 1) & mask;
                return result;
            }
            History::Derivatives(samples) => samples,
        };
        let mut result = 0.;
        for (i, source) in self.sources.iter_mut().enumerate() {
            let q = flow(i);
            let base = i * self.stride;
            derivatives[base + self.cursor] = (q - source.previous_m3_s) * self.rate_hz;
            source.previous_m3_s = q;
            // Interpolate each delayed flux before summing in input order.
            // Time of arrival must never reorder a coherent cancellation.
            for path in &source.paths {
                let now = self.cursor + self.stride - path.lag;
                result += path.first * derivatives[base + (now & mask)]
                    + path.second * derivatives[base + ((now - 1) & mask)];
            }
        }
        self.cursor = (self.cursor + 1) & mask;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g3_radial_and_cartesian_scans_of_a_vent_row_agree() {
        let x = [-0.7, 0., 0.45];
        let gauge = Capsule {
            position_m: [1.2, 1.6, 0.],
            look: Some([-3., -4., 0.]),
        };
        let mut cartesian =
            FlowReceiver::new(&x.map(|s| [s, 0., 0.]), gauge, None, 1.2, 340., 3400.).unwrap();
        let mut radial = FlowReceiver::radial(&x, 2., 0.6, 1.2, 340., 3400.).unwrap();
        assert!(FlowReceiver::radial(&[2.], 2., 1., 1.2, 340., 3400.).is_err());
        for i in 0..70 {
            let flow = if i < 10 { [0.01, -0.02, 0.01] } else { [0.; 3] };
            assert!(
                (cartesian.pressure(&flow).unwrap() - radial.pressure(&flow).unwrap()).abs()
                    < 1e-12
            );
        }
    }

    #[test]
    fn g1_pneumatic_exhaust_step_and_mirror_pressure() {
        // Exhaust outlet one metre above a plane, gauge two metres
        // above it. The 1 and 3 m paths take 10 and 30 samples.
        let room = ReflectionBox {
            low_m: [-1., -1., 0.],
            high_m: [1., 1., 4.],
            reflection: [[0.; 2], [0.; 2], [0.6, 0.]],
        };
        let gauge = Capsule {
            position_m: [0., 0., 2.],
            look: None,
        };
        let mut receiver =
            FlowReceiver::new(&[[0., 0., 1.]], gauge, Some(room), 1.2, 340., 3400.).unwrap();
        let pressure = 1.2 * 0.001 * 3400. / (4. * PI);
        for i in 0..100 {
            let measured = receiver.pressure(&[0.001]).unwrap();
            let expected = match i {
                10 => pressure,
                30 => pressure * 0.6 / 3.,
                _ => 0.,
            };
            assert!((measured - expected).abs() < 1e-14);
        }
    }

    #[test]
    fn g3_ventilation_supply_return_and_direction() {
        let sites = [[0., 1.05, 0.], [0., -1.05, 0.]];
        let gauge = |look| Capsule {
            position_m: [0.; 3],
            look,
        };
        let make = |axis| FlowReceiver::new(&sites, gauge(axis), None, 1.2, 340., 3400.);
        let mut omni = make(None).unwrap();
        let mut forward = make(Some([0., 2., 0.])).unwrap();
        assert!(make(Some([0.; 3])).is_err());
        for i in 0..24 {
            assert!(forward.pressure(&[f64::NAN, 0.]).is_err());
            assert!(forward.pressure(&[0.]).is_err());
            assert_eq!(omni.pressure(&[0.001, -0.001]).unwrap(), 0.);
            let p = forward.pressure(&[0.001, -0.001]).unwrap();
            let expected = if matches!(i, 10 | 11) {
                0.5 * 1.2 * 0.001 * 3400. / (4. * PI * 1.05)
            } else {
                0.
            };
            assert!((p - expected).abs() < 1e-14);
        }
    }
}
