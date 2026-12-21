//! One-way radiation from a compact volume source or a planar distribution of normal
//! acceleration. The same surface can feed point receivers and outgoing
//! wavefronts, with optional shadowing and one specular image per path.
//! Positions are in a local frame with the baffle at z = 0, radiating
//! toward +z. Choose y parallel to the intersection of the two planes.
//! There is no edge diffraction, second bounce or radiation reaction.

use core::f64::consts::TAU;

/// A quadrature point on the baffle. Multiple patches can follow the same
/// acceleration (for example, a rigid piston moving as one body).
#[derive(Clone, Copy, Debug)]
pub struct Patch {
    pub index: usize,
    pub xy_m: [f64; 2],
    pub area_m2: f64,
}

/// A sensor above the baffle, or an outgoing wave in a unit direction.
/// The far pressure is referenced to a plane normal to the ray, a distance
/// `range_m` from `origin_m` on the baffle. This is the leading 1/r term,
/// even when the reference range is too close for a physical far microphone.
#[derive(Clone, Copy, Debug)]
pub enum Receiver {
    Point([f64; 3]),
    FarField {
        direction: [f64; 3],
        origin_m: [f64; 2],
        range_m: f64,
    },
}

/// A rigid screen spanning x = u cos(tilt), z = height + u sin(tilt).
/// Each section gives [u, lower y, upper y] in metres. Both edges are
/// piecewise linear. The ends may come to points.
pub struct Screen {
    height_m: f64,
    sin: f64,
    cos: f64,
    sections: Vec<[f64; 3]>,
}

impl Screen {
    pub fn new(
        height_m: f64,
        tilt_rad: f64,
        sections: Vec<[f64; 3]>,
    ) -> Result<Self, &'static str> {
        let (sin, cos) = tilt_rad.sin_cos();
        if !height_m.is_finite()
            || !tilt_rad.is_finite()
            || sections.len() < 2
            || sections.iter().any(|&[u, low, high]| {
                let z = height_m + u * sin;
                !(u.is_finite()
                    && low.is_finite()
                    && high.is_finite()
                    && high >= low
                    && z.is_finite()
                    && z >= 0.)
            })
            || sections
                .windows(2)
                .any(|s| s[0][0] >= s[1][0] || !(s[1][0] - s[0][0]).is_finite())
            || sections.iter().all(|s| s[1] == s[2])
        {
            return Err("invalid screen outline or screen below baffle");
        }
        Ok(Self {
            height_m,
            sin,
            cos,
            sections,
        })
    }

    fn covers(&self, x: f64, y: f64, z: f64) -> bool {
        // Project onto the better resolved axis, including a vertical screen.
        let u = if self.cos.abs() >= self.sin.abs() {
            x / self.cos
        } else {
            (z - self.height_m) / self.sin
        };
        self.sections.windows(2).any(|s| {
            let [a, lo, hi] = s[0];
            let [b, end_lo, end_hi] = s[1];
            a <= u
                && u <= b
                && y >= lo + (end_lo - lo) * (u - a) / (b - a)
                && y <= hi + (end_hi - hi) * (u - a) / (b - a)
        })
    }

    // Signed plane distances. For a ray at infinity g is the directional
    // derivative instead. A ray crossing the screen loses its direct path.
    // On the same side, intersect the ray from the reflected source.
    fn paths(
        &self,
        [x, y]: [f64; 2],
        [a, b, z]: [f64; 3],
        far: bool,
        direct: f64,
    ) -> Result<(bool, Option<f64>), &'static str> {
        let f = x * self.sin + self.height_m * self.cos;
        let g = a * self.sin - z * self.cos + if far { 0. } else { self.height_m * self.cos };
        if !(f.is_finite() && g.is_finite()) {
            return Err("unrepresentable screen projection");
        }
        if f == 0. || (far && g == 0.) {
            if f == 0. && self.covers(x, y, 0.) {
                return Err("aperture patch lies on screen");
            }
            return Ok((true, None));
        }
        if g == 0. || g.is_sign_positive() != f.is_sign_positive() {
            let (dx, dy, t) = if far {
                (a, b, -f / g)
            } else {
                (a - x, b - y, f / (f - g))
            };
            return Ok((!self.covers(x + dx * t, y + dy * t, z * t), None));
        }
        let ix = x - 2. * f * self.sin;
        let iz = 2. * f * self.cos;
        let (dx, dy, dz, t, r) = if far {
            (a, b, z, f / g, direct + 2. * f * g)
        } else {
            (
                a - ix,
                b - y,
                z - iz,
                f / (f + g),
                (a - ix).hypot(b - y).hypot(z - iz),
            )
        };
        let hit = self.covers(ix + dx * t, y + dy * t, iz + dz * t);
        Ok((true, hit.then_some(r)))
    }
}

/// Homogeneous fluid and time step in SI units.
#[derive(Clone, Copy, Debug)]
pub struct Medium {
    pub density_kg_m3: f64,
    pub speed_m_s: f64,
    pub dt_s: f64,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Tap {
    delay: usize,
    early: f64,
    late: f64,
}

impl Tap {
    pub(super) fn new(delay: f64, gain: f64, history: usize) -> Result<Self, &'static str> {
        if !gain.is_finite() || !(0.0..(history - 1) as f64).contains(&delay) {
            return Err("unrepresentable pressure gain or flight outside delay budget");
        }
        Ok(Self {
            delay: delay as usize,
            early: gain * (1. - delay.fract()),
            late: gain * delay.fract(),
        })
    }

    #[inline]
    pub(super) fn send(self, ring: &mut [f64], at: usize, value: f64) {
        let mask = ring.len() - 1;
        ring[(at + self.delay) & mask] += value * self.early;
        ring[(at + self.delay + 1) & mask] += value * self.late;
    }
}

/// Solid angle into which a compact volume source radiates.
#[derive(Clone, Copy, Debug)]
pub enum RadiationSpace {
    /// Unbounded fluid, 4π steradians.
    Free,
    /// Source flush with an infinite rigid plane, receiver on the fluid side.
    Baffled,
}

/// Pressure from prescribed volume acceleration in a homogeneous fluid.
/// Suitable for a tank projector, a pulsating bubble or a ventilation outlet.
/// The caller justifies compactness and linear propagation. This ideal point
/// source models neither the load on the source nor finite-aperture directivity.
pub struct VolumeReceiver {
    gain: f64,
    tap: Tap,
    history: Vec<f64>,
    oldest: usize,
}

impl VolumeReceiver {
    /// Prepare p(t) = ρ V''(t − r/c) / (Ω r) on the receiver clock.
    /// The offset is receiver minus source in metres. The delay budget
    /// bounds the oldest contributing sample, including fractional flight.
    pub fn prepare(
        space: RadiationSpace,
        density_kg_m3: f64,
        speed_m_s: f64,
        rate_hz: u32,
        offset_m: [f64; 3],
        max_delay_samples: usize,
    ) -> Result<Self, &'static str> {
        let r = offset_m.iter().map(|x| x.powi(2)).sum::<f64>().sqrt();
        let solid_angle = match space {
            RadiationSpace::Free => 2.0 * TAU,
            RadiationSpace::Baffled => TAU,
        };
        let gain = density_kg_m3 / (solid_angle * r);
        let delay = r / speed_m_s * f64::from(rate_hz);
        if ![gain, delay].iter().all(|x| x.is_finite() && *x > 0.)
            || delay > max_delay_samples as f64
        {
            return Err("invalid volume source, medium, clock, range or flight budget");
        }
        // Interpolate the source before spreading. Relative to the oldest
        // input, the two samples are adjacent even when the ring wraps.
        let extent = (delay as usize)
            .checked_add(2)
            .ok_or("volume source history too long")?;
        let tap = Tap::new(delay, 1., extent)?;
        let len = extent - 1;
        let mut history = Vec::new();
        history
            .try_reserve_exact(len)
            .map_err(|_| "volume source history too long")?;
        history.resize(len, 0.);
        Ok(Self {
            gain,
            tap,
            history,
            oldest: 0,
        })
    }

    /// Advance one receiver sample from rest, returning pressure in Pa.
    /// Linear interpolation preserves pulse area and arrival centroid but
    /// attenuates high frequencies. A refused sample leaves the clock intact.
    pub fn step(&mut self, volume_acceleration_m3_s2: f64) -> Result<f64, &'static str> {
        let next = (self.oldest + 1) % self.history.len();
        let early = if self.tap.delay == 0 {
            volume_acceleration_m3_s2
        } else {
            self.history[next]
        };
        let late = self.history[self.oldest];
        let p = self.gain * (self.tap.early * early + self.tap.late * late);
        // Reject overflow at the source. Once an unrepresentable pulse is
        // in flight, returning an error at arrival would strand the clock.
        if !(self.gain * volume_acceleration_m3_s2).is_finite() || !p.is_finite() {
            return Err("nonfinite volume acceleration or pressure");
        }
        self.history[self.oldest] = volume_acceleration_m3_s2;
        self.oldest = next;
        Ok(p)
    }
}

/// Precomputed linear fractional delays. Preparation and evaluation
/// preserve patch order. A hidden direct path contributes exactly zero.
/// The image pressures are also available separately for inspection.
pub struct BaffledArray<const N: usize> {
    paths: Vec<(usize, [Tap; N])>,
    images: [Vec<(usize, Tap)>; N],
    direct: [Vec<f64>; N],
    echo: [Vec<f64>; N],
    at: usize,
    width: usize,
}

impl<const N: usize> BaffledArray<N> {
    /// `history` is the power-of-two sample storage per path family and
    /// receiver. Allocate only at construction, and refuse paths that would
    /// wrap into the present. A fractional delay preserves the zeroth and
    /// first time moments of an impulse but attenuates high frequencies.
    pub fn prepare(
        medium: Medium,
        patches: &[Patch],
        receivers: [Receiver; N],
        screen: Option<&Screen>,
        history: usize,
    ) -> Result<Self, &'static str> {
        let Medium {
            density_kg_m3: rho,
            speed_m_s,
            dt_s,
        } = medium;
        let travel = speed_m_s * dt_s;
        if N == 0
            || patches.is_empty()
            || history < 2
            || !history.is_power_of_two()
            || ![rho, speed_m_s, dt_s, travel]
                .iter()
                .all(|x| x.is_finite() && *x > 0.)
            || history
                .checked_mul(N)
                .and_then(|n| n.checked_mul(16))
                .is_none_or(|n| n > isize::MAX as usize)
        {
            return Err("invalid radiation medium, geometry or history");
        }
        for receiver in &receivers {
            match *receiver {
                Receiver::Point(x) if x.iter().all(|v| v.is_finite()) && x[2] > 0. => (),
                Receiver::FarField {
                    direction: [a, b, c],
                    origin_m,
                    range_m,
                } if (a * a + b * b + c * c - 1.).abs() <= 64. * f64::EPSILON
                    && c >= 0.
                    && origin_m.iter().all(|v| v.is_finite())
                    && range_m.is_finite()
                    && range_m > 0. =>
                {
                    ()
                }
                _ => return Err("invalid position or outgoing direction"),
            }
        }
        let mut images: [Vec<_>; N] = std::array::from_fn(|_| Vec::new());
        let mut paths = Vec::with_capacity(patches.len());
        let mut width = 0;
        for &Patch {
            index,
            xy_m: [x, y],
            area_m2,
        } in patches
        {
            if !x.is_finite() || !y.is_finite() || !area_m2.is_finite() || area_m2 <= 0. {
                return Err("invalid radiation patch");
            }
            width = width.max(index.checked_add(1).ok_or("invalid field index")?);
            let mut row = [Tap::default(); N];
            for (i, &receiver) in receivers.iter().enumerate() {
                let (to, far, distance, reference) = match receiver {
                    Receiver::Point(point @ [a, b, z]) => {
                        (point, false, (a - x).hypot(b - y).hypot(z), 0.)
                    }
                    Receiver::FarField {
                        direction,
                        origin_m: [u, v],
                        range_m,
                    } => (
                        direction,
                        true,
                        range_m - (direction[0] * (x - u) + direction[1] * (y - v)),
                        range_m,
                    ),
                };
                let kernel = |r: f64| {
                    let gain = area_m2 * rho / (TAU * if far { reference } else { r });
                    Tap::new(r / travel, gain, history)
                };
                if let Some(screen) = screen {
                    let (open, image) = screen.paths([x, y], to, far, distance)?;
                    if !open {
                        continue;
                    }
                    if let Some(r) = image {
                        images[i].push((index, kernel(r)?));
                    }
                }
                row[i] = kernel(distance)?;
            }
            paths.push((index, row));
        }
        Ok(Self {
            paths,
            images,
            direct: std::array::from_fn(|_| vec![0.; history]),
            echo: std::array::from_fn(|_| vec![0.; history]),
            at: 0,
            width,
        })
    }

    /// Advance one sample. Inputs are normal accelerations [m/s²].
    /// Returns [total pressure, reflected part] in Pa. The caller bounds
    /// the excitation to avoid overflow and handles cancellation by tile.
    /// A missing or nonfinite active input leaves both histories untouched.
    pub fn step(&mut self, acceleration: &[f64]) -> Result<([f64; N], [f64; N]), &'static str> {
        if acceleration.len() < self.width
            || self
                .paths
                .iter()
                .any(|(i, _)| !acceleration[*i].is_finite())
        {
            return Err("invalid normal acceleration");
        }
        let t = self.at;
        for (i, row) in &self.paths {
            let a = acceleration[*i];
            for (buf, tap) in self.direct.iter_mut().zip(row) {
                tap.send(buf, t, a);
            }
        }
        for (buf, paths) in self.echo.iter_mut().zip(&self.images) {
            for &(i, tap) in paths {
                tap.send(buf, t, acceleration[i]);
            }
        }
        let echo = std::array::from_fn(|i| std::mem::take(&mut self.echo[i][t]));
        let total = std::array::from_fn(|i| std::mem::take(&mut self.direct[i][t]) + echo[i]);
        self.at = (t + 1) & (self.direct[0].len() - 1);
        Ok((total, echo))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_projector_pulse_arrives_in_water_on_the_receiver_clock() {
        // 1500 m/s at 3 kHz. A 3-4-5 offset gives 1.25 m and 2.5 samples.
        // The baffled source sends the same flow into half the solid angle.
        let pulse =
            |space, offset, cap| VolumeReceiver::prepare(space, 1000., 1500., 3000, offset, cap);
        let offset = [0.75, -1., 0.];
        assert!(pulse(RadiationSpace::Free, offset, 2).is_err());
        assert!(pulse(RadiationSpace::Free, [0.; 3], 3).is_err());
        for (space, factor) in [(RadiationSpace::Free, 1.), (RadiationSpace::Baffled, 2.)] {
            let mut receiver = pulse(space, offset, 3).unwrap();
            for i in 0..24 {
                let strength = match i {
                    0 => 0.01,
                    17 => -0.02,
                    _ => 0.,
                };
                if i == 2 {
                    assert!(receiver.step(f64::NAN).is_err());
                    assert!(receiver.step(f64::MAX).is_err());
                }
                let expected = match i {
                    2 | 3 => 1.,
                    19 | 20 => -2.,
                    _ => 0.,
                };
                let pressure = receiver.step(strength).unwrap();
                assert!((pressure - expected * factor / core::f64::consts::PI).abs() < 1e-15);
            }
            assert_eq!(receiver.history.len(), 3);
        }
    }

    #[test]
    fn g3_short_flights_and_integer_delays_retain_signed_samples() {
        // Unit gain and one metre per frame. Check a stream through
        // multiple wraps against direct indexing of the full source.
        let source = [2., -1., -0., -0., 1., 0., -3., 5., 0., 0.];
        for r in [0.25_f64, 1., 1.75, 3.] {
            let mut receiver = VolumeReceiver::prepare(
                RadiationSpace::Baffled,
                TAU * r,
                340.,
                340,
                [r, 0., 0.],
                3,
            )
            .unwrap();
            for (i, &input) in source.iter().enumerate() {
                let at = |lag| i.checked_sub(lag).map_or(0., |j| source[j]);
                let n = r as usize;
                let exact = (1. - r.fract()) * at(n) + r.fract() * at(n + 1);
                assert_eq!(receiver.step(input).unwrap().to_bits(), exact.to_bits());
            }
        }
    }

    const FLUID: Medium = Medium {
        density_kg_m3: TAU,
        speed_m_s: 2.,
        dt_s: 0.5,
    };
    const CAP: Patch = Patch {
        index: 1,
        xy_m: [0., 0.],
        area_m2: 0.5,
    };
    const NEAR: Receiver = Receiver::Point([0., 0., 0.5]);
    const FAR: Receiver = Receiver::FarField {
        direction: [0., 0., 1.],
        origin_m: [0., 0.],
        range_m: 2.,
    };

    #[test]
    fn g1_piston_under_a_partial_canopy() {
        // Plane at z=2. The mirror is 3.5 m from the lower probe.
        // The higher probe and the outgoing plane wave are in shadow.
        let cover = Screen::new(2., 0., vec![[-1., -1., 1.], [1., -1., 1.]]).unwrap();
        let mut array = BaffledArray::prepare(
            FLUID,
            &[CAP],
            [NEAR, Receiver::Point([0., 0., 3.]), FAR],
            Some(&cover),
            8,
        )
        .unwrap();
        for i in 0..18 {
            let (p, reflected) = array.step(&[0., f64::from(i == 0)]).unwrap();
            let echo = if i == 3 || i == 4 { 0.25 / 3.5 } else { 0. };
            assert_eq!(reflected, [echo, 0., 0.]);
            assert_eq!(p, [if i < 2 { 0.5 } else { echo }, 0., 0.]);
        }
    }

    #[test]
    fn g1_finite_panel_image_time_and_shadow() {
        let panel = Screen::new(0., TAU / 8., vec![[0., 0., 2.], [2., 0., 1.]]).unwrap();
        // Mirror of (1,0.5,0) in z=x is (0,0.5,1).
        let (open, image) = panel
            .paths([1., 0.5], [2., 0.5, 1.], false, 2_f64.sqrt())
            .unwrap();
        assert!(open && (image.unwrap() - 2.).abs() < 1e-12);
        let ray = |y, direction| panel.paths([1., y], direction, true, 1.).unwrap();
        assert_eq!(ray(0.5, [0., 0., 1.]), (false, None));
        assert_eq!(ray(1.9, [0., 0., 1.]), (true, None));
        assert_eq!(ray(-0.5, [1., 0., 0.]), (true, None));
        assert!((ray(0.5, [1., 0., 0.]).1.unwrap() - 2.).abs() < 1e-12);
    }

    #[test]
    fn g3_two_opposing_pumps_cancel_broadside_but_arrive_apart_along_the_axis() {
        let patches = [
            Patch {
                index: 0,
                xy_m: [-1., 0.],
                ..CAP
            },
            Patch {
                xy_m: [1., 0.],
                ..CAP
            },
        ];
        let end = Receiver::FarField {
            direction: [1., 0., 0.],
            origin_m: [0., 0.],
            range_m: 2.,
        };
        let mut array = BaffledArray::prepare(FLUID, &patches, [FAR, end], None, 8).unwrap();
        for (i, expected) in [0., -0.25, 0., 0.25, 0.].into_iter().enumerate() {
            if i == 1 {
                assert!(array.step(&[0.]).is_err());
                assert!(array.step(&[1., f64::NAN]).is_err());
            }
            let input = if i == 0 { [1., -1.] } else { [0., 0.] };
            let (p, echo) = array.step(&input).unwrap();
            assert_eq!(echo, [0., 0.]);
            assert_eq!(p, [0., expected]);
        }
    }

    #[test]
    fn g0_refuse_ambiguous_or_out_of_budget_paths() {
        assert!(Screen::new(0., 0., vec![[1., 0., 2.], [0., 0., 1.]]).is_err());
        let cover = Screen::new(2., 0., vec![[-1., -1., 1.], [1., -1., 1.]]).unwrap();
        assert!(BaffledArray::prepare(FLUID, &[CAP], [NEAR], Some(&cover), 4).is_err());
        let invalid = Receiver::FarField {
            direction: [0., 0., 0.9],
            origin_m: [0., 0.],
            range_m: 2.,
        };
        assert!(BaffledArray::prepare(FLUID, &[CAP], [invalid], None, 8).is_err());
        assert!(BaffledArray::prepare(FLUID, &[CAP], [NEAR], None, 3).is_err());
    }
}
