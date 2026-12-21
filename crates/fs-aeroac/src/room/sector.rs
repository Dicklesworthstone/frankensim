//! Rectangular enclosure above a vibrating baffle. The five first
//! reflections each observe the full aperture. Higher images transport
//! the nearest of those outgoing sectors by differential time of flight
//! and spherical spreading. This reduces the number of surface integrals
//! but only resolves coarse directivity for the later arrivals.
//!
//! The range used for transport starts at the projection of the receiver
//! on the baffle. Do not use this approximation for a distant off-axis
//! source or a strongly beamed field. There is no feedback into the source.

use super::aperture::{BaffledArray, Medium, Patch, Receiver, Tap};
use super::lattice::{cell_hits, coordinate};

/// The baffle is the box floor at z=0. Positions are absolute in its frame.
pub struct Enclosure {
    pub lower_xy_m: [f64; 2],
    pub size_m: [f64; 3],
    pub receiver_m: [f64; 3],
}

/// A direct pressure observation and the sum of all reflected pressures.
pub struct SectorField {
    probes: BaffledArray<6>,
    first: [f64; 5],
    later: [Vec<Tap>; 5],
    scatter: Vec<f64>,
    at: usize,
}

impl Enclosure {
    /// The signed reflection ratio is a function of near and far wall
    /// encounter counts for x, y and z, in that order. The two storage
    /// bounds are in samples for the first flight and extra flight.
    /// Refuse noncausal or over-budget image transport during preparation.
    pub fn prepare(
        &self,
        medium: Medium,
        patches: &[Patch],
        order: u8,
        history: [usize; 2],
        reflection: impl Fn([[u32; 2]; 3]) -> f64,
    ) -> Result<SectorField, &'static str> {
        let [xmin, ymin] = self.lower_xy_m;
        let [w, l, h] = self.size_m;
        let [a, b, z] = self.receiver_m;
        let (u, v) = (a - xmin, b - ymin);
        let [initial, extra] = history;
        if !(1..=16).contains(&order)
            || extra < 2
            || !extra.is_power_of_two()
            || !(w > u && u > 0. && l > v && v > 0. && h > z && z > 0.)
            || !self.size_m.iter().all(|d| d.is_finite())
            || patches.iter().any(|p| {
                let [x, y] = p.xy_m;
                !(0.0..=w).contains(&(x - xmin)) || !(0.0..=l).contains(&(y - ymin))
            })
        {
            return Err("invalid enclosure, receiver, aperture or reflection budget");
        }
        let points = [
            [a, b, z],
            [2. * xmin - a, b, z],
            [2. * (xmin + w) - a, b, z],
            [a, 2. * ymin - b, z],
            [a, 2. * (ymin + l) - b, z],
            [a, b, 2. * h - z],
        ];
        let probes =
            BaffledArray::prepare(medium, patches, points.map(Receiver::Point), None, initial)?;
        let mut first = [0.; 5];
        let mut later: [Vec<_>; 5] = std::array::from_fn(|_| Vec::new());
        let n = i32::from(order);
        for i in -n..=n {
            for j in -n..=n {
                for k in 0..=n {
                    let degree = i.abs() + j.abs() + k;
                    if !(1..=n).contains(&degree) {
                        continue;
                    }
                    let ratio = reflection([i, j, k].map(cell_hits));
                    if !(-1.0..=1.0).contains(&ratio) {
                        return Err("invalid wall pressure ratio");
                    }
                    if degree == 1 {
                        // The nearest axial wall is known exactly here,
                        // even when the receiver is close to the ceiling.
                        let face = match (i, j) {
                            (-1, 0) => 0,
                            (1, 0) => 1,
                            (0, -1) => 2,
                            (0, 1) => 3,
                            _ => 4,
                        };
                        first[face] = ratio;
                        continue;
                    }
                    if ratio == 0. {
                        continue;
                    }
                    let x = coordinate(i, w, u) - u;
                    let y = coordinate(j, l, v) - v;
                    let height = coordinate(k, h, z);
                    let r = x.hypot(y).hypot(height);
                    let projection = [-x, x, -y, y, height];
                    let mut face = 0;
                    for d in 1..5 {
                        if projection[d] > projection[face] {
                            face = d;
                        }
                    }
                    let [px, py, pz] = points[face + 1];
                    let reference = (px - a).hypot(py - b).hypot(pz);
                    let delay = (r - reference) / (medium.speed_m_s * medium.dt_s);
                    later[face].push(Tap::new(delay, ratio * reference / r, extra)?);
                }
            }
        }
        let mut scatter = Vec::new();
        scatter
            .try_reserve_exact(extra)
            .map_err(|_| "reflection buffer too large")?;
        scatter.resize(extra, 0.);
        Ok(SectorField {
            probes,
            first,
            later,
            scatter,
            at: 0,
        })
    }
}

impl SectorField {
    /// Advance by one sample of normal acceleration [m/s²]. Returns
    /// [direct pressure, reflected pressure] in Pa, without summing them.
    pub fn step(&mut self, acceleration: &[f64]) -> Result<[f64; 2], &'static str> {
        let (p, _) = self.probes.step(acceleration)?;
        for (i, &pressure) in p[1..].iter().enumerate() {
            self.scatter[self.at] += self.first[i] * pressure;
            for path in &self.later[i] {
                path.send(&mut self.scatter, self.at, pressure);
            }
        }
        let reflected = std::mem::take(&mut self.scatter[self.at]);
        self.at = (self.at + 1) & (self.scatter.len() - 1);
        Ok([p[0], reflected])
    }
}

#[test]
fn g1_ceiling_and_floor_echoes_from_a_flush_transducer() {
    // A receiver 1 m high inside a 4 m tank. Absorbing vertical walls,
    // ceiling coefficient -1/2 and rigid floor. Images at 7 and 9 m.
    let tank = Enclosure {
        lower_xy_m: [-3., -3.],
        size_m: [6., 6., 4.],
        receiver_m: [0., 0., 1.],
    };
    let fluid = Medium {
        density_kg_m3: 1000.,
        speed_m_s: 1500.,
        dt_s: 1. / 1500.,
    };
    let emitter = Patch {
        index: 0,
        xy_m: [0., 0.],
        area_m2: 0.01,
    };
    let mut field = tank
        .prepare(fluid, &[emitter], 2, [16, 4], |[x, y, z]| {
            if x == [0, 0] && y == [0, 0] {
                (-0.5_f64).powi(z[1] as i32)
            } else {
                0.
            }
        })
        .unwrap();
    let strength = fluid.density_kg_m3 * emitter.area_m2 / core::f64::consts::TAU;
    for i in 0..35 {
        let [direct, echo] = field.step(&[f64::from(i == 0)]).unwrap();
        assert_eq!(direct, if i == 1 { strength } else { 0. });
        let expected = match i {
            7 | 9 => -0.5 * strength / i as f64,
            _ => 0.,
        };
        assert!((echo - expected).abs() < 1e-15);
    }
}
