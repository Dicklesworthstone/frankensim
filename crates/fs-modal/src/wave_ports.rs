//! Wave ports on a flexible structure. For each mode apply the prewarped
//! bilinear map to s/(s² + c s + ω²). Use the *same signed* shape for force
//! and velocity. With F = Z (u - v), solve (Z⁻¹ + B) F = u - history.
//! Only the small constant inverse is dense. The hot step is O(N² + N modes).
//! Use the exact held-load time owner for externally prescribed force.

fn dot<const N: usize>(a: [f64; N], b: [f64; N]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[derive(Clone)]
struct Mode<const N: usize> {
    shape: [f64; N],
    b: f64,
    a1: f64,
    a2: f64,
    s: f64,
    t: f64,
}

impl<const N: usize> Mode<N> {
    fn new(
        omega: f64,
        loss: f64,
        shape: [f64; N],
        rate: f64,
        phase: impl FnOnce(f64) -> (f64, f64),
    ) -> Result<Self, &'static str> {
        let w = omega / rate;
        if N == 0
            || !rate.is_finite()
            || rate <= 0.
            || !loss.is_finite()
            || loss < 0.
            || !(w > 0. && w < std::f64::consts::PI)
            || !shape.iter().all(|x| x.is_finite())
        {
            return Err("mode outside the passive resolved band");
        }
        let (sin, cos) = phase(w);
        let alpha = sin * loss / (2. * omega);
        let mode = Self {
            shape,
            b: if loss == 0. {
                sin / (2. * omega)
            } else {
                alpha / (loss * (1. + alpha))
            },
            a1: 2. * cos / (1. + alpha),
            a2: (alpha - 1.) / (alpha + 1.),
            s: 0.,
            t: 0.,
        };
        if !(mode.b > 0. && mode.b.is_finite() && mode.a2.is_finite()) {
            return Err("unrepresentable modal admittance");
        }
        Ok(mode)
    }

    #[inline]
    fn advance(&mut self, force: f64) -> f64 {
        let drive = self.b * force;
        let speed = drive + self.s;
        self.s = self.a1 * speed + self.t;
        self.t = self.a2 * speed - drive;
        speed
    }
}

/// A mass-normalized mode retaining the time integral of dissipated power.
/// Its collocated shape is shared by the velocity and force projections.
#[derive(Clone)]
pub struct DampedMode<const N: usize> {
    pole: Mode<N>,
    loss: f64,
    rate: f64,
    sum_square: f64,
}

// Keep the paired evaluation at preparation. A separate sine and cosine
// can move an ulp on some ISAs and change a later contact branch.
#[inline(never)]
fn paired_phase(w: f64) -> (f64, f64) {
    w.sin_cos()
}

impl<const N: usize> DampedMode<N> {
    /// Angular frequency in rad/s, viscous rate in 1/s, clock in Hz.
    /// # Errors
    /// Rejects nonpassive, unresolved or nonfinite source data.
    pub fn new(omega: f64, loss: f64, shape: [f64; N], rate: f64) -> Result<Self, &'static str> {
        let pole = Mode::new(omega, loss, shape, rate, paired_phase)?;
        Ok(Self {
            pole,
            loss,
            rate,
            sum_square: 0.,
        })
    }

    /// Advance one sample under the projected generalized force.
    #[inline]
    pub fn accept(&mut self, force: f64) -> f64 {
        let velocity = self.pole.advance(force);
        self.sum_square += velocity * velocity;
        velocity
    }
}

/// Solve the port mobility with a Cholesky factor. This keeps the actual
/// per-mode velocities and cumulative loss observable. Unlike precomputing
/// the inverse, it preserves triangular-solve rounding at nonlinear ports.
#[derive(Clone)]
pub struct FactoredJunction<const N: usize> {
    modes: Vec<DampedMode<N>>,
    history: [f64; N],
    lower: [[f64; N]; N],
}

impl<const N: usize> FactoredJunction<N> {
    /// Sum incident characteristic impedances at each port in N s/m.
    /// An empty modal bank gives a fixed support.
    ///
    /// # Errors
    /// Rejects inconsistent clocks, nonpositive impedances and bad pivots.
    pub fn new(modes: Vec<DampedMode<N>>, impedance: [f64; N]) -> Result<Self, &'static str> {
        if N == 0
            || impedance.iter().any(|&z| z <= 0. || !z.is_finite())
            || modes.windows(2).any(|pair| pair[0].rate != pair[1].rate)
        {
            return Err("invalid modal impedances or inconsistent clock");
        }
        let mut lower = [[0.; N]; N];
        for i in 0..N {
            for j in 0..=i {
                let mut a = if i == j { 1. / impedance[i] } else { 0. };
                for m in &modes {
                    a += m.pole.b * m.pole.shape[i] * m.pole.shape[j];
                }
                a -= dot(lower[i], lower[j]);
                lower[i][j] = if i == j { a.sqrt() } else { a / lower[j][j] };
            }
            if !lower[i][i].is_finite() || lower[i][i] <= 0. {
                return Err("unresolved modal port pivot");
            }
        }
        Ok(Self {
            modes,
            history: [0.; N],
            lower,
        })
    }

    // Forces that give these velocities across lines and structure in series.
    fn solve(&self, gap: [f64; N]) -> [f64; N] {
        let mut force = [0.; N];
        for i in 0..N {
            force[i] = (gap[i] - dot(self.lower[i], force)) / self.lower[i][i];
        }
        for i in (0..N).rev() {
            for j in i + 1..N {
                force[i] -= self.lower[j][i] * force[j];
            }
            force[i] /= self.lower[i][i];
        }
        force
    }

    /// Map free velocities [m/s] to port forces [N] and velocities [m/s].
    pub fn step(&mut self, incoming: [f64; N]) -> ([f64; N], [f64; N]) {
        let force = self.solve(std::array::from_fn(|i| incoming[i] - self.history[i]));
        let mut velocity = [0.; N];
        self.history = [0.; N];
        for m in &mut self.modes {
            let speed = m.accept(dot(m.pole.shape, force));
            for (i, &c) in m.pole.shape.iter().enumerate() {
                velocity[i] += c * speed;
                self.history[i] += c * m.pole.s;
            }
        }
        (force, velocity)
    }

    /// Add one port to the structure at rest, closed by a law instead of a
    /// line. `shape` holds its participation in every mode, in mode order.
    /// Its velocity and force are conjugate: m/s and N, or m³/s and Pa.
    ///
    /// # Errors
    /// Rejects a wrong mode count, a nonfinite or an immobile port.
    pub fn close(&self, shape: Vec<f64>) -> Result<ClosedPort<N>, &'static str> {
        if shape.len() != self.modes.len() || !shape.iter().all(|c| c.is_finite()) {
            return Err("a closed port needs one finite participation per mode");
        }
        let mut coupling = [0.; N];
        let mut own = 0.;
        for (m, c) in self.modes.iter().zip(&shape) {
            own += m.pole.b * c * c;
            for (x, s) in coupling.iter_mut().zip(m.pole.shape) {
                *x += m.pole.b * c * s;
            }
        }
        let answer = self.solve(coupling);
        let mobility = own - dot(coupling, answer);
        if !(mobility > 0. && mobility.is_finite()) {
            return Err("the closed port does not move");
        }
        Ok(ClosedPort {
            shape,
            coupling,
            answer,
            mobility,
            history: 0.,
        })
    }

    /// Advance one sample with one closed port. `law` gets the velocity that
    /// port would have this step without any load, and what one unit of force
    /// adds to it while the lines stay attached. It returns the force on the
    /// structure. Lines and law are solved for the same instant.
    /// Returns port forces, port velocities and the closed port's velocity.
    pub fn step_closed(
        &mut self,
        incoming: [f64; N],
        port: &mut ClosedPort<N>,
        law: impl FnOnce(f64, f64) -> f64,
    ) -> ([f64; N], [f64; N], f64) {
        let mut force = self.solve(std::array::from_fn(|i| incoming[i] - self.history[i]));
        let open = port.history + dot(port.coupling, force);
        let load = law(open, port.mobility);
        for (f, a) in force.iter_mut().zip(port.answer) {
            *f -= a * load;
        }
        let mut velocity = [0.; N];
        let mut own = 0.;
        self.history = [0.; N];
        port.history = 0.;
        for (m, &c) in self.modes.iter_mut().zip(&port.shape) {
            let speed = m.accept(dot(m.pole.shape, force) + c * load);
            for (i, &s) in m.pole.shape.iter().enumerate() {
                velocity[i] += s * speed;
                self.history[i] += s * m.pole.s;
            }
            own += c * speed;
            port.history += c * m.pole.s;
        }
        (force, velocity, own)
    }

    /// Integrated viscous dissipation [J] over all active modes.
    #[must_use]
    pub fn dissipated(&self) -> f64 {
        self.modes
            .iter()
            .map(|m| m.loss * m.sum_square / m.rate)
            .sum()
    }
}

/// A port of a [`FactoredJunction`] that ends in a law of its own: the flow
/// through an opening of an enclosure, a stop, a slipping joint. Its load is
/// reduced to one scalar equation with every line attached.
#[derive(Clone)]
pub struct ClosedPort<const N: usize> {
    shape: Vec<f64>,
    // Velocity of each line port per unit of this port's force, lines off.
    coupling: [f64; N],
    // Line force taken off per unit of this port's force.
    answer: [f64; N],
    mobility: f64,
    history: f64,
}

/// Prepared structure connected to N positive characteristic impedances.
#[derive(Clone)]
pub struct ModalJunction<const N: usize> {
    modes: Vec<bank::Batch<N>>,
    inverse: [[f64; N]; N],
    history: [f64; N],
    mobility: [f64; N],
}

impl<const N: usize> ModalJunction<N> {
    /// Each row is angular frequency (rad/s), viscous rate (1/s), then N
    /// mass-normalized port participations. Pass summed impedances per port
    /// in N s/m and the integration rate in Hz.
    ///
    /// # Errors
    /// Rejects unresolved, unstable, nonfinite or incomplete inputs and
    /// nonrepresentable port pivots before exposing state.
    pub fn new(rows: &[f64], z: [f64; N], rate: f64) -> Result<Self, String> {
        if N == 0
            || rows.is_empty()
            || !rows.len().is_multiple_of(N + 2)
            || !rate.is_finite()
            || rate <= 0.
            || z.iter().any(|&x| !x.is_finite() || x <= 0.)
            || !rows.iter().all(|x| x.is_finite())
        {
            return Err("invalid modal port rows, rate or impedance".into());
        }
        let stride = N + 2;
        let modes: Vec<_> = rows
            .chunks_exact(stride)
            .map(|row| {
                let shape = std::array::from_fn(|i| row[2 + i]);
                Mode::new(row[0], row[1], shape, rate, |w| (w.sin(), w.cos()))
            })
            .collect::<Result<_, _>>()?;
        let mobility = z.map(f64::recip);
        let mut a = [[0.; N]; N];
        for i in 0..N {
            a[i][i] = mobility[i];
            for (j, value) in a[i].iter_mut().enumerate() {
                for m in &modes {
                    *value += m.b * m.shape[i] * m.shape[j];
                }
            }
        }
        // Eliminate one physical port at a time in declared order. Each
        // reduced system is a Schur complement of positive diagonal plus
        // nonnegative rank-one updates. Preserve both triangles and divide
        // before subtracting. Triangular solves have a different rounding
        // path which changes switching instants at friction contacts.
        let mut inverse = [[0.; N]; N];
        for (i, r) in inverse.iter_mut().enumerate() {
            r[i] = 1.;
        }
        for i in 0..N {
            let pivot = a[i][i];
            if !pivot.is_finite() || pivot <= 0. {
                return Err("unresolved modal port pivot".into());
            }
            for k in 0..N {
                a[i][k] /= pivot;
                inverse[i][k] /= pivot;
            }
            for j in 0..N {
                if j == i {
                    continue;
                }
                let w = a[j][i];
                for k in 0..N {
                    a[j][k] -= w * a[i][k];
                    inverse[j][k] -= w * inverse[i][k];
                }
            }
        }
        if !inverse.as_flattened().iter().all(|v| v.is_finite()) {
            return Err("unrepresentable condensed modal mobility".into());
        }
        Ok(Self {
            modes: bank::pack(modes),
            inverse,
            history: [0.; N],
            mobility,
        })
    }

    /// Supply the unloaded terminal velocities (twice each incident wave
    /// for a single line). Returns conjugate forces in N and velocities in m/s.
    #[inline]
    pub fn step(&mut self, incoming: [f64; N]) -> ([f64; N], [f64; N]) {
        let rhs = std::array::from_fn(|i| incoming[i] - self.history[i]);
        let force = self.inverse.map(|r| dot(r, rhs));
        let history = bank::step(&mut self.modes, force);
        self.history = history;
        let velocity = std::array::from_fn(|i| incoming[i] - self.mobility[i] * force[i]);
        (force, velocity)
    }
    /// Return to the quiescent state without refactorization.
    pub fn clear(&mut self) {
        self.history = [0.; N];
        bank::clear(&mut self.modes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_machine_foundation_balance_from_independent_port_work() {
        let rate = 4800.;
        let z = [300., 80.];
        let rows = [740., 60., 0.4, -0.2, 930., 75., 0.1, 0.6];
        let modes = rows
            .chunks_exact(4)
            .map(|r| DampedMode::new(r[0], r[1], [r[2], r[3]], rate).unwrap())
            .collect();
        let mut factored = FactoredJunction::new(modes, z).unwrap();
        let mut inverse = ModalJunction::new(&rows, z, rate).unwrap();
        let mut work = 0.;
        for i in 0..4800 {
            let free = if i < 6 { [0.01, -0.02] } else { [0.; 2] };
            let (force, vel) = factored.step(free);
            let (f, v) = inverse.step(free);
            for j in 0..2 {
                assert!((force[j] - f[j]).abs() < 1e-12);
                assert!((vel[j] - v[j]).abs() < 1e-14);
            }
            work += dot(force, vel) / rate;
            assert!(factored.dissipated() <= work + 1e-18);
        }
        assert!(work > 0. && (factored.dissipated() / work - 1.).abs() < 1e-12);
        let mut clamp = FactoredJunction::new(vec![], [4.]).unwrap();
        assert_eq!(clamp.step([0.5]), ([2.], [0.]));
        assert!(FactoredJunction::new(vec![], [0.]).is_err());
    }

    #[test]
    fn g1_closed_port_is_a_line_when_its_law_is_a_dashpot() {
        // A pump frame on two pipes with a dashpot at a third point. A dashpot
        // is the resistance of an infinite line with nothing coming in.
        let rate = 4800.;
        let shapes = [[0.4, -0.2, 0.7], [0.1, 0.6, -0.3], [0.5, 0.3, 0.2]];
        let poles = [[740., 60.], [930., 75.], [2100., 40.]];
        let lines = [300., 80., 45.];
        let mut whole = Vec::new();
        let mut part = Vec::new();
        for ([omega, loss], [a, b, c]) in poles.into_iter().zip(shapes) {
            whole.push(DampedMode::new(omega, loss, [a, b, c], rate).unwrap());
            part.push(DampedMode::new(omega, loss, [a, b], rate).unwrap());
        }
        let mut whole = FactoredJunction::new(whole, lines).unwrap();
        let mut part = FactoredJunction::new(part, [lines[0], lines[1]]).unwrap();
        let mut free = part.clone();
        let mut port = part.close(shapes.map(|s| s[2]).to_vec()).unwrap();
        let mut idle = port.clone();
        let mut open = part.clone();
        let (mut heat, mut work) = (0., 0.);
        for i in 0..4800 {
            let u = if i < 6 { [0.01, -0.02] } else { [0.; 2] };
            let (f, v) = whole.step([u[0], u[1], 0.]);
            let mut load = 0.;
            let (g, w, own) = part.step_closed(u, &mut port, |open, mobility| {
                load = -open / (1. / lines[2] + mobility);
                load
            });
            for j in 0..2 {
                assert!((f[j] - g[j]).abs() < 1e-12 && (v[j] - w[j]).abs() < 1e-14);
            }
            assert!((load - f[2]).abs() < 1e-12 && (own - v[2]).abs() < 1e-14);
            heat -= load * own / rate;
            work += dot(g, w) / rate;
            // Without a load the extra port changes nothing at all.
            let (a, b) = free.step(u);
            assert_eq!((a, b), {
                let (a, b, _) = open.step_closed(u, &mut idle, |_, _| 0.);
                (a, b)
            });
        }
        assert!(heat > 0.1 * work);
        assert!(((heat + part.dissipated()) / work - 1.).abs() < 1e-12);
        assert!(part.close(vec![0.; 3]).is_err() && part.close(vec![1.]).is_err());
    }

    #[test]
    fn g1_single_mount_matches_a_flexible_foundation() {
        let omega = 750.;
        let rate = 4000.;
        let z = 150.;
        let mut joint = ModalJunction::new(&[omega, 0., 0.5], [z], rate).unwrap();
        // Mass 4 kg. At the first step the history is zero, so the
        // prewarped free mobility is sin(ω dt)/(2 m ω).
        let y = (omega / rate).sin() / (8. * omega);
        let ([force], [speed]) = joint.step([0.3]);
        assert!((force - 0.3 / (z.recip() + y)).abs() < 1e-12);
        assert!((speed - y * force).abs() < 1e-15);
    }

    #[test]
    fn g3_three_machine_feet_exchange_power_reciprocally() {
        let rows = [314., 4., 1., -0.2, 0.5, 520., 9., 0.6, 0., -0.3];
        let mut a = ModalJunction::new(&rows, [25.; 3], 4000.).unwrap();
        let mut b = ModalJunction::new(&rows, [25.; 3], 4000.).unwrap();
        let mut transfer = 0.;
        for i in 0..1000 {
            let x = f64::from(i == 0);
            let (_, v) = a.step([x, 0., 0.]);
            let (_, w) = b.step([0., x, 0.]);
            assert!((v[1] - w[0]).abs() < 1e-14);
            transfer += v[1].abs();
        }
        assert!(transfer > 0.01);
        a.clear();
        assert_eq!(a.step([0.; 3]), ([0.; 3], [0.; 3]));
        assert!(ModalJunction::new(&rows, [25., 0., 25.], 4000.).is_err());
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
mod bank {
    use super::{Mode, dot};
    pub(super) type Batch<const N: usize> = Mode<N>;
    pub(super) fn pack<const N: usize>(modes: Vec<Mode<N>>) -> Vec<Batch<N>> {
        modes
    }
    #[inline]
    pub(super) fn step<const N: usize>(modes: &mut [Batch<N>], force: [f64; N]) -> [f64; N] {
        let mut history = [0.; N];
        for m in modes {
            m.advance(dot(force, m.shape));
            for (h, c) in history.iter_mut().zip(m.shape) {
                *h += c * m.s;
            }
        }
        history
    }
    pub(super) fn clear<const N: usize>(modes: &mut [Batch<N>]) {
        for m in modes {
            m.s = 0.;
            m.t = 0.;
        }
    }
}

// Each lane carries a neighbouring mode. Keep the eight terms in each
// dot product in order. Transpose pairs of ports before summing history
// so that both ports also see every mode in the original scalar order.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod bank {
    use super::Mode;
    use core::arch::wasm32::{
        f64x2, f64x2_add as add, f64x2_mul as mul, f64x2_splat as splat, f64x2_sub as sub,
        i64x2_shuffle, v128,
    };
    #[derive(Clone)]
    pub(super) struct Batch<const N: usize> {
        shape: [v128; N],
        b: v128,
        a1: v128,
        a2: v128,
        s: v128,
        t: v128,
    }

    pub(super) fn pack<const N: usize>(mut modes: Vec<Mode<N>>) -> Vec<Batch<N>> {
        if modes.len() % 2 != 0 {
            modes.push(Mode {
                shape: [0.; N],
                b: 0.,
                a1: 0.,
                a2: 0.,
                s: 0.,
                t: 0.,
            });
        }
        let (pairs, _) = modes.as_chunks::<2>();
        pairs
            .iter()
            .map(|p| Batch {
                shape: std::array::from_fn(|i| f64x2(p[0].shape[i], p[1].shape[i])),
                b: f64x2(p[0].b, p[1].b),
                a1: f64x2(p[0].a1, p[1].a1),
                a2: f64x2(p[0].a2, p[1].a2),
                t: f64x2(p[0].t, p[1].t),
                s: f64x2(p[0].s, p[1].s),
            })
            .collect()
    }
    #[inline]
    pub(super) fn step<const N: usize>(modes: &mut [Batch<N>], force: [f64; N]) -> [f64; N] {
        let mut sum = [splat(0.); N];
        let mut last = 0.;
        let f = force.map(|x| splat(x));
        for m in modes {
            let mut d = mul(m.shape[0], f[0]);
            for (&shape, &force) in m.shape.iter().zip(&f).skip(1) {
                d = add(d, mul(shape, force));
            }
            let drive = mul(m.b, d);
            let speed = add(drive, m.s);
            m.s = add(mul(m.a1, speed), m.t);
            m.t = sub(mul(m.a2, speed), drive);
            let (pairs, rest) = m.shape.as_chunks::<2>();
            for (h, p) in sum.iter_mut().zip(pairs) {
                let a = mul(p[0], m.s);
                let b = mul(p[1], m.s);
                *h = add(
                    add(*h, i64x2_shuffle::<0, 2>(a, b)),
                    i64x2_shuffle::<1, 3>(a, b),
                );
            }
            if let Some(&p) = rest.first() {
                let v = mul(p, m.s);
                last += core::arch::wasm32::f64x2_extract_lane::<0>(v);
                last += core::arch::wasm32::f64x2_extract_lane::<1>(v);
            }
        }
        std::array::from_fn(|i| {
            if N % 2 != 0 && i == N - 1 {
                last
            } else if i % 2 == 0 {
                core::arch::wasm32::f64x2_extract_lane::<0>(sum[i / 2])
            } else {
                core::arch::wasm32::f64x2_extract_lane::<1>(sum[i / 2])
            }
        })
    }
    pub(super) fn clear<const N: usize>(modes: &mut [Batch<N>]) {
        for m in modes {
            m.s = splat(0.);
            m.t = splat(0.);
        }
    }
}
