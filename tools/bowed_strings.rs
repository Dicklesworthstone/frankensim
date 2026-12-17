---
[package]
edition = "2024"
---
#![forbid(unsafe_code)]
//! Offline force probes for the travelling-wave bow junction. No audio input.
//! Cargo script, std only. Input is SI material rows, passive bridge modes,
//! then millisecond controls. See data/instruments/phrases/bwv1010.md.
use std::{
    env,
    f64::consts::PI,
    fs::File,
    io::{self, BufWriter, Read, Write},
};

const RATE: f64 = 48_000.;
const BLOCK: usize = 48;

// Woodhouse & Galluzzo (2025), eq. 13, with set-valued static friction.
// F = 2 Z (v - v_free). Continue the high-speed sliding root until its
// turning point, otherwise use stick whenever the static cone admits it.
fn contact(delta: f64, load: f64, z: f64, sliding: &mut bool) -> (f64, f64) {
    if load == 0. {
        *sliding = false;
        return (0., delta);
    }
    let v = delta.abs();
    let a = 0.2 * load / (2. * z);
    let b: f64 = 0.011;
    let limit = a * b.powf(-0.4);
    if v <= limit {
        let turn = (0.4 * a).powf(1. / 1.4) - b;
        if !*sliding || turn <= 0. || v < turn + (turn + b) / 0.4 {
            *sliding = false;
            return (2. * z * delta, 0.);
        }
    }
    // On the stable branch this convex function has a nonnegative
    // derivative. Starting from v bounds the decreasing Newton iterates.
    let mut u = v;
    for _ in 0..16 {
        let drag = a * (u + b).powf(-0.4);
        let change = (u + drag - v) / (1. - 0.4 * drag / (u + b)).max(1e-12);
        u = (u - change).clamp(0., v);
        if change.abs() < 1e-12 {
            break;
        }
    }
    *sliding = true;
    let slip = u.copysign(delta);
    (2. * z * (delta - slip), slip)
}

#[derive(Clone)]
struct Path {
    line: [f64; 1024],
    head: usize,
    // A first order allpass approximates the bending-wave phase.
    // For phase delay d at DC, d(d²−1)/12 is the quadratic term in
    // its phase-delay deficit. Match k(ω) for μω² = Tk² + EI k⁴.
    d: f64,
    a: f64,
    history: f64,
    attenuation: f64,
    spread: f64,
}

impl Path {
    fn new(time: f64, speed: f64, ei_t: f64, eta: f64, eta_b: f64, share: f64) -> Self {
        let rhs = 6. * time * ei_t * (RATE / speed).powi(2);
        let mut d = 1. + rhs.cbrt();
        for _ in 0..10 {
            d -= (d * d * d - d - rhs) / (3. * d * d - 1.);
        }
        // Three-tap symmetric reflection kernel matched at the upper
        // edge of the shell band.
        let w = 2. * PI * 5000.;
        let k2 = 2. * (w / speed).powi(2) / (1. + (1. + 4. * ei_t * (w / speed).powi(2)).sqrt());
        let bend = ei_t * k2 / (1. + ei_t * k2);
        let extra = 0.5 * w * time / RATE * (eta_b - eta).max(0.) * bend;
        let spread = ((1. - (-extra).exp()) / (1. - (w / RATE).cos())).min(0.5);
        Self {
            line: [0.; 1024],
            head: 0,
            d,
            a: (1. - d) / (1. + d),
            history: 0.,
            attenuation: (-PI * eta * share).exp(),
            spread,
        }
    }

    fn read(&self, samples: f64) -> f64 {
        let delay = samples - self.d;
        assert!((3.0..1021.0).contains(&delay), "path outside delay budget");
        let n = delay as usize;
        let k = self.head + 1024 - n;
        let val = |i: usize| self.line[i & 1023];
        let smooth = |i| val(i) + self.spread * (0.5 * (val(i - 1) + val(i + 1)) - val(i));
        // Interpolate around the two bracketing wave samples. Linear
        // interpolation adds a second-order artificial loss on every
        // transit, including the short journeys between bow and bridge.
        // Centred cubic Lagrange is exact through the third time moment.
        let t = delay - n as f64;
        let (y, z) = (smooth(k), smooth(k - 1));
        let left = smooth(k + 1) - 2. * y + z;
        let right = y - 2. * z + smooth(k - 2);
        let curve = t * (t - 1.) / 6. * ((2. - t) * left + (1. + t) * right);
        self.attenuation * (y + t * (z - y) + curve)
    }
    fn push(&mut self, x: f64) {
        let y = self.a * x + self.history;
        self.history = x - self.a * y;
        self.line[self.head] = y;
        self.head = (self.head + 1) & 1023;
    }
}

// Surface velocity from twist. Pinned ends reflect with a sign change.
// The stop follows the finger, with constant torsional wave speed. Loss
// matches open-string Q at the fundamental only.
struct Twist {
    z: f64,
    full: f64,
    short: f64,
    bridge: Path,
    finger: Path,
}

// Brass wolf suppressor. A point mass separates the short span returning
// to the bridge from the one terminating at the tailpiece. Midpoint
// velocity makes the work at both wave ports equal to the mass's ΔKE.
struct Weight {
    mass: f64,
    speed: f64,
    outward: Path,
    far: Path,
    far_time: f64,
}

impl Weight {
    fn scatter(&mut self, z: f64, a: f64, b: f64) -> (f64, f64) {
        let inertia = self.mass * RATE;
        let v = (inertia * self.speed + z * (a + b)) / (inertia + z);
        self.speed = 2. * v - self.speed;
        (v - a, v - b)
    }
}

struct Wire {
    hair_extension: f64,
    hair_ea: f64,
    hair_damping: f64,
    hair_length: f64,
    z: f64,
    short: f64,
    full: f64,
    to_bridge: Path,
    from_bridge: Path,
    stop: Path,
    tail: Path,
    tail_time: f64,
    weight: Option<Weight>,
    twist: Option<Twist>,
    sliding: bool,
}

impl Wire {
    fn new(
        [length, tension, density, ei, eta, eta_b, bow_m, hz, z, q]: [f64; 10],
        [hair_ea, hair_damping, hair_length]: [f64; 3],
        afterlength: f64,
    ) -> Self {
        assert!(
            length > bow_m
                && bow_m > 0.
                && tension > 0.
                && density > 0.
                && ei >= 0.
                && eta >= 0.
                && eta_b >= 0.
        );
        let speed = (tension / density).sqrt();
        let full = length * RATE / speed;
        let short = bow_m * RATE / speed;
        let path = |time| Path::new(time, speed, ei / tension, eta, eta_b, time / (2. * full));
        let to_bridge = path(short);
        let tail_time = 2. * afterlength * RATE / speed;
        let twist = (hz > 0.).then(|| {
            assert!(q > 0. && z > 0.);
            let full = RATE / hz;
            let short = full * bow_m / length;
            let round_trip = |t| Path::new(t, 2. * length * hz, 0., 1. / q, 0., t / full);
            Twist {
                z,
                full,
                short,
                bridge: round_trip(short),
                finger: round_trip(full - short),
            }
        });
        Self {
            hair_extension: 0.,
            hair_ea,
            hair_damping,
            hair_length,
            z: tension / speed,
            short,
            full,
            from_bridge: to_bridge.clone(),
            to_bridge,
            stop: path(2. * (full - short)),
            // One round trip to a fixed tailpiece. The shorter segment's
            // fundamental sees a full cycle of material loss per return.
            tail: Path::new(tail_time, speed, ei / tension, eta, eta_b, 1.),
            tail_time,
            weight: None,
            twist,
            sliding: false,
        }
    }

    fn attach(&mut self, row: [f64; 10], length: f64, distance: f64, mass: f64) {
        let [_, tension, density, ei, eta, eta_b, ..] = row;
        assert!(mass > 0. && distance > 0. && distance < length);
        let speed = (tension / density).sqrt();
        let segment = |d: f64| {
            Path::new(
                d * RATE / speed,
                speed,
                ei / tension,
                eta,
                eta_b,
                d / (2. * length),
            )
        };
        self.tail_time = distance * RATE / speed;
        self.tail = segment(distance);
        let far = 2. * (length - distance);
        self.weight = Some(Weight {
            mass,
            speed: 0.,
            outward: self.tail.clone(),
            far: segment(far),
            far_time: far * RATE / speed,
        });
    }

    fn send(&mut self, wave: f64) {
        if let Some(w) = &mut self.weight {
            let a = w.outward.read(self.tail_time);
            let b = -w.far.read(w.far_time);
            let (near, far) = w.scatter(self.z, a, b);
            self.tail.push(near);
            w.far.push(far);
            w.outward.push(wave);
        } else {
            self.tail.push(wave);
        }
    }

    fn bow(&mut self, [ratio, reflection, speed, normal]: [f64; 4], position: f64) -> [f64; 3] {
        assert!((0.0..=1.).contains(&reflection) && (0.0..=20.).contains(&normal));
        let left = -reflection * self.stop.read(2. * (self.full * ratio - self.short));
        let right = self.from_bridge.read(self.short);
        // Both halves of the ribbon stretch against the contact. Backward
        // Euler for the Kelvin-Voigt law gives a known recoil velocity plus
        // a positive mobility in series with the string surface.
        assert!(position > 0. && position < self.hair_length);
        let k = self.hair_ea * (1. / position + 1. / (self.hair_length - position));
        let mobility = 1. / (self.hair_damping + k / RATE);
        let recoil = mobility * k * self.hair_extension;
        let free = speed + recoil - left - right;
        let compliance = 1. / self.z + 2. * mobility;
        let (traction, slip) = if let Some(t) = &mut self.twist {
            let l = -reflection * t.finger.read(t.full * ratio - t.short);
            let r = -t.bridge.read(t.short);
            let combined = 1. / (compliance + 1. / t.z);
            let pair = contact(free - l - r, normal, combined, &mut self.sliding);
            t.bridge.push(l + pair.0 / (2. * t.z));
            t.finger.push(r + pair.0 / (2. * t.z));
            pair
        } else {
            contact(free, normal, 1. / compliance, &mut self.sliding)
        };
        self.hair_extension += (traction * mobility - recoil) / RATE;
        let wave = traction / (2. * self.z);
        self.to_bridge.push(left + wave);
        self.stop.push(right + wave);
        [traction, slip, normal]
    }
}

type Ports = [f64; 4];

fn dot(a: Ports, b: Ports) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

// Unit-mass shell + air coordinates. The same signed notch shapes map
// forces into this coordinate and its velocity back to all four strings.
struct Mode {
    shape: Ports,
    loss: f64,
    sum_square: f64,
    b: f64,
    a1: f64,
    a2: f64,
    s1: f64,
    s2: f64,
}
impl Mode {
    fn new(omega: f64, loss: f64, shape: Ports) -> Self {
        assert!((0.0..PI * RATE).contains(&omega) && omega > 0. && loss > 0.);
        assert!(shape.iter().all(|v| v.is_finite()) && loss.is_finite());
        // Prewarped bilinear discretization of s/(s² + loss s + omega²).
        let w = omega / RATE;
        let alpha = w.sin() * loss / (2. * omega);
        Self {
            shape,
            loss,
            sum_square: 0.,
            b: alpha / (loss * (1. + alpha)),
            a1: 2. * w.cos() / (1. + alpha),
            a2: (alpha - 1.) / (1. + alpha),
            s1: 0.,
            s2: 0.,
        }
    }
    fn accept(&mut self, force: f64) -> f64 {
        let x = self.b * force;
        let velocity = x + self.s1;
        self.sum_square += velocity * velocity;
        self.s1 = self.a1 * velocity + self.s2;
        self.s2 = self.a2 * velocity - x;
        velocity
    }
}

struct Body {
    modes: Vec<Mode>,
    history: Ports,
    lower: [Ports; 4],
}

impl Body {
    fn new(modes: Vec<Mode>, impedance: Ports) -> Self {
        // F = Z (incoming - v), v = history + B F. Both spans end
        // at the same notch. Factor Z^-1 + B once, positive definite
        // even when the retained modes span fewer than four ports.
        let mut lower = [[0.; 4]; 4];
        for i in 0..4 {
            for j in 0..=i {
                let mut a = if i == j { 1. / impedance[i] } else { 0. };
                for m in &modes {
                    a += m.b * m.shape[i] * m.shape[j];
                }
                a -= dot(lower[i], lower[j]);
                lower[i][j] = if i == j { a.sqrt() } else { a / lower[j][j] };
            }
            assert!(lower[i][i].is_finite() && lower[i][i] > 0.);
        }
        Self {
            modes,
            history: [0.; 4],
            lower,
        }
    }

    fn step(&mut self, incoming: Ports) -> (Ports, Ports) {
        let mut force = [0.; 4];
        for i in 0..4 {
            force[i] =
                (incoming[i] - self.history[i] - dot(self.lower[i], force)) / self.lower[i][i];
        }
        for i in (0..4).rev() {
            for j in i + 1..4 {
                force[i] -= self.lower[j][i] * force[j];
            }
            force[i] /= self.lower[i][i];
        }
        let mut velocity = [0.; 4];
        self.history = [0.; 4];
        for m in &mut self.modes {
            let speed = m.accept(dot(m.shape, force));
            for (i, &c) in m.shape.iter().enumerate() {
                velocity[i] += c * speed;
                self.history[i] += c * m.s1;
            }
        }
        (force, velocity)
    }

    fn dissipated(&self) -> f64 {
        self.modes
            .iter()
            .map(|m| m.loss * m.sum_square / RATE)
            .sum()
    }
}

fn main() -> io::Result<()> {
    let mut args = env::args().skip(1);
    let input = File::open(args.next().expect("control file"))?;
    let mut out = BufWriter::new(File::create_new(args.next().expect("probe file"))?);
    let mut bytes = Vec::new();
    input.take(40 << 20).read_to_end(&mut bytes)?;
    let mut values = bytes
        .chunks_exact(8)
        .map(|b| f64::from_le_bytes(b.try_into().unwrap()));
    let mut read = || values.next().expect("truncated controls");
    let count = read() as usize;
    let n = read() as usize;
    assert!((1..=300_000).contains(&count) && (1..=1025).contains(&n));
    assert_eq!(bytes.len(), 8 * (6 + 40 + 6 * n + (count + 1) * 17));
    let hair = [read(), read(), read()];
    assert!(hair.iter().all(|&v| v > 0.));
    let afterlength = read();
    assert!(afterlength > 0.);
    let rows: [[f64; 10]; 4] = std::array::from_fn(|_| std::array::from_fn(|_| read()));
    let mut strings = rows.map(|row| Wire::new(row, hair, afterlength));
    if let Some(index) = args.next() {
        let i = index.parse::<usize>().expect("string index");
        let distance = args.next().unwrap().parse().expect("bridge distance (m)");
        let mass = args.next().unwrap().parse().expect("mass (kg)");
        strings[i].attach(rows[i], afterlength, distance, mass);
    }
    let modes = (0..n)
        .map(|_| Mode::new(read(), read(), std::array::from_fn(|_| read())))
        .collect();
    let mut body = Body::new(modes, strings.each_ref().map(|s| 2. * s.z));
    let mut controls = || {
        (
            read(),
            std::array::from_fn::<_, 4, _>(|_| std::array::from_fn::<_, 4, _>(|_| read())),
        )
    };
    let (mut x, mut start) = controls();
    let mut work = 0.;
    for _ in 0..count {
        let (next, end) = controls();
        for step in 0..BLOCK {
            let t = step as f64 / BLOCK as f64;
            let mut row = [0.0_f64; 11];
            let incoming = strings.each_ref().map(|s| s.to_bridge.read(s.short));
            let tail = strings.each_ref().map(|s| {
                let wave = s.tail.read(s.tail_time);
                if s.weight.is_some() { wave } else { -wave }
            });
            let (loads, bridge) = body.step(std::array::from_fn(|i| incoming[i] + tail[i]));
            work += dot(loads, bridge) / RATE;
            let mut largest = 0.;
            for (i, s) in strings.iter_mut().enumerate() {
                let control = std::array::from_fn(|j| start[i][j] + t * (end[i][j] - start[i][j]));
                let [force, slip, load] = s.bow(control, x + t * (next - x));
                row[0] += force;
                row[1] += load;
                if load > largest {
                    row[2] = slip;
                    largest = load;
                }
                row[3 + i] = -loads[i];
                row[7 + i] = bridge[i];
                s.from_bridge.push(bridge[i] - incoming[i]);
                s.send(bridge[i] - tail[i]);
            }
            for x in row {
                assert!(x.is_finite() && x.abs() < 1000.);
                out.write_all(&(x as f32).to_le_bytes())?;
            }
        }
        start = end;
        x = next;
    }
    // For each prewarped midpoint mode the excess of input work over
    // dissipation is nonnegative stored energy (scaled by its time warp).
    let loss = body.dissipated();
    assert!(loss <= work + 1e-9 * work.abs().max(1.));
    eprintln!("shell work {work:.9} J, solid + diagonal radiation loss {loss:.9} J");
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g0_weight_takes_exactly_the_lost_wave_energy() {
        let row = [0.7, 116.7, 0.0062, 0., 0., 0., 0.105, 0., 0., 0.];
        let mut wire = Wire::new(row, [10000., 10., 0.61], 0.116);
        wire.attach(row, 0.116, 0.045, 0.0026);
        let w = wire.weight.as_mut().unwrap();
        for i in 0..1000 {
            let (a, b) = ((i as f64).sin(), (i as f64 / 3.).cos());
            let before = w.speed;
            let (x, y) = w.scatter(wire.z, a, b);
            let balance = wire.z * (a * a + b * b - x * x - y * y) / RATE;
            let kinetic = 0.5 * w.mass * (w.speed * w.speed - before * before);
            assert!((balance - kinetic).abs() < 1e-18);
        }
    }

    #[test]
    fn g1_lossless_fractional_transit() {
        for offset in 0..=16 {
            let transit = 15. + f64::from(offset) / 16.;
            let mut path = Path::new(transit, 200., 0., 0., 0., 1.);
            let mut moments = [0.; 4];
            let mut gain = [0.; 2];
            for i in 0..40 {
                let v = path.read(transit);
                let t = f64::from(i) - transit;
                for (m, factor) in moments.iter_mut().zip([1., t, t * t, t * t * t]) {
                    *m += v * factor;
                }
                let phase = t * 2. * PI * 5000. / RATE;
                gain[0] += v * phase.cos();
                gain[1] += v * phase.sin();
                path.push(if i == 0 { 1. } else { 0. });
            }
            moments[0] -= 1.;
            assert!(moments.iter().all(|m| m.abs() < 1e-12));
            assert!((0.995..=1.000000000001).contains(&gain[0].hypot(gain[1])));
        }
    }

    #[test]
    fn g1_tailpiece_returns_an_inverted_wave_after_two_transits() {
        let mut wire = Wire::new(
            [0.69, 135.9, 0.00331, 0., 0., 0., 0.07, 0., 0., 0.],
            [10000., 10., 0.61],
            0.116,
        );
        let mut amplitude = 0.;
        let mut moment = 0.;
        for i in 0..128 {
            let returned = -wire.tail.read(wire.tail_time);
            amplitude += returned;
            moment += i as f64 * returned;
            wire.tail.push(if i == 0 { 1. } else { 0. });
        }
        let expected = 2. * 0.116 * RATE * (0.00331_f64 / 135.9).sqrt();
        assert!((amplitude + 1.).abs() < 1e-12);
        assert!((moment / amplitude - expected).abs() < 1e-10);
    }

    #[test]
    fn g0_contact_power_balance() {
        let mut sliding = false;
        for i in (-500..500).chain((-500..500).rev()) {
            let (z, normal) = (0.67, 1.4);
            let delta = i as f64 * 0.01;
            let (f, slip) = contact(delta, normal, z, &mut sliding);
            assert!(slip * f >= 0.);
            assert!((f - 2. * z * (delta - slip)).abs() < 1e-10);
            if slip != 0. {
                assert!((f.abs() - normal * 0.2 * (slip.abs() + 0.011).powf(-0.4)).abs() < 1e-8);
            }
        }
    }
    #[test]
    fn g3_opposite_notch_loads_rock_the_body_and_conserve_port_work() {
        let shape = [1., 0.25, -0.25, -1.];
        let z = [3., 2., 2., 3.];
        let mut body = Body::new(vec![Mode::new(1200., 31., shape)], z);
        let mut total = 0.;
        for i in 0..2000 {
            let input = if i < 48 { [1., 0., 0., -1.] } else { [0.; 4] };
            let (f, v) = body.step(input);
            assert!(f.iter().sum::<f64>().abs() < 1e-13);
            for j in 0..4 {
                assert!((z[j] * (input[j] - v[j]) - f[j]).abs() < 1e-13);
            }
            assert!((dot(f, v) - dot(shape, f) * v[0]).abs() < 1e-14);
            total += dot(f, v);
            assert!(total > 0. && total / RATE >= body.dissipated());
        }
    }
    #[test]
    fn g1_reciprocal_cross_mobility() {
        let pulse = |port: usize| {
            let mut body = Body::new(
                vec![
                    Mode::new(900., 25., [2., 1., 0., -1.]),
                    Mode::new(1260., 40., [1., 1., 1., 1.]),
                ],
                [1.; 4],
            );
            let mut input = [0.; 4];
            input[port] = 1.;
            body.step(input).1
        };
        for i in 0..4 {
            for j in 0..4 {
                assert!((pulse(i)[j] - pulse(j)[i]).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn g1_mode_at_resonance() {
        let loss = 400. * PI / 20.;
        let shape = (0.07 * loss).sqrt();
        let mut mode = Mode::new(400. * PI, loss, [shape; 4]);
        let mut error = 0.;
        for i in 0..24000 {
            let f = (2. * PI * i as f64 / 240.).sin();
            let v = shape * mode.accept(shape * f);
            if i > 20000 {
                error += (v - 0.07 * f).powi(2);
            }
        }
        assert!(error < 1e-9);
    }
}
