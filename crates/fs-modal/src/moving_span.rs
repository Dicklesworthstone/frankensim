//! Travelling load on a uniform, simply supported or inertially balanced span. SI units.
//!
//! Mass-normalized sine modes matching `fs_couple::fiber_ribbon::multi_support`.
//! For transverse motion the two restoring coefficients are prestress `T` and
//! flexural rigidity `EI` (`fs_nlmodal::prestressed_beam_omega`). For extension
//! use `EA` and zero.
//! The same representation serves cableways, belt conveyors and
//! tensioned webs carried by translating or pivoting roller supports.
//!
//! When a `BalancedCarrier` is attached, all contacts across `k >= 1` supports
//! draw linear and angular momentum from ONE shared moving body:
//! `W(x, t) = Y(t) + (x - L/2) * theta(t) + sum_n phi_n(x) * q_n(t)`.
//! Odd modes couple to rigid translation `Y` via `Gamma_n`; even modes couple to
//! rigid rotation `theta` via `Lambda_n`. The resulting arrowhead system inverts
//! in `O(N_modes)`, yielding an exact symmetric positive-definite `k x k` joint
//! mobility matrix solved with an active-set SPD LCP for unilateral separation.
use std::f64::consts::PI;

/// Rigid carrier inertia and optional mounting for translational and rotational balance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BalancedCarrier {
    pub extra_mass: f64,
    pub extra_inertia: f64,
    pub k_y: f64,
    pub c_y: f64,
    pub k_theta: f64,
    pub c_theta: f64,
}

#[allow(dead_code)]
impl BalancedCarrier {
    pub const fn free_strip() -> Self {
        Self {
            extra_mass: 0.,
            extra_inertia: 0.,
            k_y: 0.,
            c_y: 0.,
            k_theta: 0.,
            c_theta: 0.,
        }
    }

    pub const fn free_body(extra_mass: f64, extra_inertia: f64) -> Self {
        Self {
            extra_mass,
            extra_inertia,
            k_y: 0.,
            c_y: 0.,
            k_theta: 0.,
            c_theta: 0.,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct CarrierState {
    spec: BalancedCarrier,
    total_mass: f64,
    total_inertia: f64,
    s_y: f64,
    s_theta: f64,
    y: f64,
    v: f64,
    theta: f64,
    omega: f64,
}

#[allow(dead_code)]
#[derive(Clone)]
pub struct MovingSpan {
    modes: Vec<Mode>,
    rate: f64,
    length: f64,
    mass: f64,
    tension: f64,
    ei: f64,
    scale: f64,
    carrier: Option<CarrierState>,
    seats: Vec<Seat>,
}

#[derive(Clone, Copy, Default)]
struct Seat {
    gap: f64,
    displacement: Option<f64>,
}

#[derive(Clone, Copy)]
pub struct Contact {
    pub fraction: f64,
    pub drive: f64,
    pub free: f64,
    pub mobility: f64,
}

impl Seat {
    fn closing(self, port: Contact, [speed, y, displacement]: [f64; 3], rate: f64) -> f64 {
        // Sweeping the old deflection changes clearance even at rest.
        let sweep = displacement - self.displacement.unwrap_or(displacement);
        speed + y * port.drive - port.free + (sweep - self.gap) * rate
    }
}

#[allow(dead_code)]
#[derive(Clone)]
struct Mode {
    k_rad_m: f64,
    omega2: f64,
    loss: f64,
    participation: f64,
    rotation: f64,
    mobility: f64,
    q: f64,
    v: f64,
    shape: f64,
    other: f64,
    free: f64,
}

impl MovingSpan {
    /// Test the first and last natural frequencies before reserving modes.
    /// With nonnegative tension and bending rigidity the spectrum increases
    /// monotonically. This lets a host refuse an unresolved material card.
    pub fn resolved(
        rate: f64,
        length: f64,
        mass: f64,
        tension: f64,
        ei: f64,
        quality: f64,
        count: usize,
    ) -> bool {
        count > 0 && tension >= 0. && ei >= 0.
            && [rate, length, mass, quality].iter().all(|x| x.is_normal() && *x > 0.)
            && [1, count].iter().all(|&n| {
                let k = PI * n as f64 / length;
                let omega = Self::omega2(k, tension, ei, length, mass).sqrt();
                omega > 0. && omega < PI * rate && (omega / quality).is_finite()
            })
    }

    fn omega2(k: f64, tension: f64, ei: f64, length: f64, mass: f64) -> f64 {
        let k2 = k * k;
        (tension + ei * k2) * k2 * length / mass
    }

    /// `mass` is the mass of the entire span. `rate` is steps per second.
    /// Quality factor Q sets the viscous decay coefficient ω/Q in each mode.
    pub fn new(
        rate: f64,
        length: f64,
        mass: f64,
        tension: f64,
        ei: f64,
        quality: f64,
        count: usize,
    ) -> Self {
        Self::build(rate, length, mass, tension, ei, quality, count, None, 4)
    }

    /// Single tensioned span coupled to a translating and rotating carrier body
    /// across `supports` seats. Every contact draws momentum from this same body.
    #[allow(clippy::too_many_arguments)]
    pub fn new_balanced(
        rate: f64,
        length: f64,
        mass: f64,
        tension: f64,
        ei: f64,
        quality: f64,
        count: usize,
        carrier: BalancedCarrier,
        supports: usize,
    ) -> Self {
        Self::build(
            rate,
            length,
            mass,
            tension,
            ei,
            quality,
            count,
            Some(carrier),
            supports.max(1),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        rate: f64,
        length: f64,
        mass: f64,
        tension: f64,
        ei: f64,
        quality: f64,
        count: usize,
        carrier_spec: Option<BalancedCarrier>,
        supports: usize,
    ) -> Self {
        assert!(
            [rate, length, mass, quality]
                .iter()
                .all(|x| x.is_finite() && *x > 0.)
        );
        assert!(tension >= 0. && ei >= 0. && count > 0);
        let sqrt_2m = (2. * mass).sqrt();
        let mut sum_gamma2_m = 0.;
        let mut sum_lambda2_m = 0.;
        let modes: Vec<Mode> = (1..=count)
            .map(|n| {
                let k = PI * n as f64 / length;
                let omega2 = Self::omega2(k, tension, ei, length, mass);
                let loss = omega2.sqrt() / quality;
                assert!(omega2 > 0. && omega2.sqrt() < PI * rate && loss.is_finite());
                let mobility = 1. / (2. * rate + loss + omega2 / (2. * rate));
                let participation = if n % 2 == 1 {
                    2. * sqrt_2m / (n as f64 * PI)
                } else {
                    0.
                };
                let rotation = if n % 2 == 0 {
                    -length * sqrt_2m / (n as f64 * PI)
                } else {
                    0.
                };
                sum_gamma2_m += participation * participation * mobility;
                sum_lambda2_m += rotation * rotation * mobility;
                Mode {
                    k_rad_m: k,
                    omega2,
                    loss,
                    participation,
                    rotation,
                    mobility,
                    q: 0.,
                    v: 0.,
                    shape: 0.,
                    other: 0.,
                    free: 0.,
                }
            })
            .collect();
        let carrier = carrier_spec.map(|spec| {
            assert!(
                [
                    spec.extra_mass,
                    spec.extra_inertia,
                    spec.k_y,
                    spec.c_y,
                    spec.k_theta,
                    spec.c_theta,
                ]
                .iter()
                .all(|x| x.is_finite() && *x >= 0.)
            );
            let total_mass = mass + spec.extra_mass;
            let total_inertia = mass * length * length / 12. + spec.extra_inertia;
            let a_y = 2. * rate * total_mass + spec.c_y + spec.k_y / (2. * rate);
            let a_theta = 2. * rate * total_inertia + spec.c_theta + spec.k_theta / (2. * rate);
            let s_y = a_y - 4. * rate * rate * sum_gamma2_m;
            let s_theta = a_theta - 4. * rate * rate * sum_lambda2_m;
            assert!(s_y > 0. && s_theta > 0.);
            CarrierState {
                spec,
                total_mass,
                total_inertia,
                s_y,
                s_theta,
                y: 0.,
                v: 0.,
                theta: 0.,
                omega: 0.,
            }
        });
        Self {
            modes,
            rate,
            length,
            mass,
            tension,
            ei,
            scale: (2. / mass).sqrt(),
            carrier,
            seats: vec![Seat::default(); supports],
        }
    }

    /// Return to rest without reallocating modes or contact storage.
    pub fn clear(&mut self) {
        self.seats.fill(Seat::default());
        for m in &mut self.modes {
            m.q = 0.;
            m.v = 0.;
            m.free = 0.;
            m.shape = 0.;
            m.other = 0.;
        }
        if let Some(c) = &mut self.carrier {
            c.y = 0.;
            c.v = 0.;
            c.theta = 0.;
            c.omega = 0.;
        }
    }

    /// Whether the ends ride on a body of their own instead of fixed points.
    pub fn is_carried(&self) -> bool {
        self.carrier.is_some()
    }

    pub fn lever_arm(&self, fraction: f64) -> f64 {
        (fraction - 0.5) * self.length
    }

    /// Internal Euler-Bernoulli bending moment M_b(x) = -EI w''(x) [N m].
    pub fn bending_moment(&self, fraction: f64) -> f64 {
        assert!((0.0..=1.).contains(&fraction));
        let (sin, cos) = (PI * fraction).sin_cos();
        let (mut prev, mut shape) = (0., self.scale * sin);
        let mut moment = 0.;
        for m in &self.modes {
            moment += self.ei * m.k_rad_m * m.k_rad_m * shape * m.q;
            (prev, shape) = (shape, 2. * cos * shape - prev);
        }
        moment
    }

    /// Exact total coupled kinetic + potential energy [J].
    pub fn total_energy(&self) -> f64 {
        let mut modal = 0.;
        let mut gamma_v = 0.;
        let mut lambda_v = 0.;
        for m in &self.modes {
            modal += 0.5 * (m.v * m.v + m.omega2 * m.q * m.q);
            gamma_v += m.participation * m.v;
            lambda_v += m.rotation * m.v;
        }
        if let Some(c) = self.carrier {
            modal
                + 0.5 * c.total_mass * c.v * c.v
                + 0.5 * c.total_inertia * c.omega * c.omega
                + c.v * gamma_v
                + c.omega * lambda_v
                + 0.5 * c.spec.k_y * c.y * c.y
                + 0.5 * c.spec.k_theta * c.theta * c.theta
        } else {
            modal
        }
    }

    /// Exact `k x k` row-major velocity mobility matrix at `fractions`, combining
    /// prestressed elastic modes with translational and rotational carrier balance.
    pub fn joint_compliance(&self, fractions: &[f64]) -> Vec<f64> {
        let k = fractions.len();
        let n = self.modes.len();
        let two_rate = 2. * self.rate;
        let mut shapes = vec![0.; k * n];
        let mut alpha = vec![0.; k];
        let mut beta = vec![0.; k];
        for (i, &frac) in fractions.iter().enumerate() {
            assert!((0.0..=1.).contains(&frac));
            let r = self.lever_arm(frac);
            let (sin, cos) = (PI * frac).sin_cos();
            let (mut prev, mut shape) = (0., self.scale * sin);
            let (mut sum_odd, mut sum_even) = (0., 0.);
            for (m_idx, m) in self.modes.iter().enumerate() {
                shapes[i * n + m_idx] = shape;
                sum_odd += m.participation * m.mobility * shape;
                sum_even += m.rotation * m.mobility * shape;
                (prev, shape) = (shape, 2. * cos * shape - prev);
            }
            if self.carrier.is_some() {
                alpha[i] = 1. - two_rate * sum_odd;
                beta[i] = r - two_rate * sum_even;
            }
        }
        let (inv_sy, inv_st) = self
            .carrier
            .map_or((0., 0.), |c| (1. / c.s_y, 1. / c.s_theta));
        let mut out = vec![0.; k * k];
        for i in 0..k {
            for j in i..k {
                let mut val = alpha[i] * alpha[j] * inv_sy + beta[i] * beta[j] * inv_st;
                for (m_idx, m) in self.modes.iter().enumerate() {
                    val += shapes[i * n + m_idx] * shapes[j * n + m_idx] * m.mobility;
                }
                out[i * k + j] = val;
                out[j * k + i] = val;
            }
        }
        out
    }

    /// Lag relative to the supports. Predict at x/L, returning free midpoint
    /// velocity, driving-point mobility and initial displacement. Pass the
    /// external point force to accept() once the coupled forces are known.
    pub fn predict(&mut self, fraction: f64, acceleration: f64) -> [f64; 3] {
        assert!((0.0..=1.).contains(&fraction));
        let (sin, cos) = (PI * fraction).sin_cos();
        let (mut prev, mut shape) = (0., self.scale * sin);
        let (mut y, mut displacement, mut velocity) = (0., 0., 0.);
        for m in &mut self.modes {
            m.shape = shape;
            m.free = m.mobility
                * (2. * self.rate * m.v - m.omega2 * m.q + m.participation * acceleration);
            displacement += shape * m.q;
            velocity += shape * m.free;
            y += shape * shape * m.mobility;
            (prev, shape) = (shape, 2. * cos * shape - prev);
        }
        [velocity, y, displacement]
    }

    /// After predict(), project the same free field at a second station.
    /// The off-diagonal mobility is reciprocal.
    pub fn second(&mut self, fraction: f64) -> ([f64; 3], f64) {
        assert!((0.0..=1.).contains(&fraction));
        let (sin, cos) = (PI * fraction).sin_cos();
        let (mut prev, mut shape) = (0., self.scale * sin);
        let (mut other, mut cross) = ([0.; 3], 0.);
        for m in &mut self.modes {
            m.other = shape;
            other[0] += shape * m.free;
            other[1] += shape * shape * m.mobility;
            other[2] += shape * m.q;
            cross += m.shape * shape * m.mobility;
            (prev, shape) = (shape, 2. * cos * shape - prev);
        }
        (other, cross)
    }

    pub fn accept_pair(&mut self, first: f64, second: f64) -> [f64; 2] {
        let (mut x, mut y) = (0., 0.);
        for m in &mut self.modes {
            let force = m.shape * first + m.other * second;
            let mid = m.free + m.mobility * force;
            m.q += mid / self.rate;
            m.v = 2. * mid - m.v;
            x += m.shape * m.q;
            y += m.other * m.q;
        }
        [x, y]
    }

    pub fn accept(&mut self, force: f64) -> f64 {
        let mut next = 0.;
        for m in &mut self.modes {
            let mid = m.free + m.mobility * m.shape * force;
            m.q += mid / self.rate;
            m.v = 2. * mid - m.v;
            next += m.shape * m.q;
        }
        next
    }

    /// One-sided contact against another port of speed free + mobility*N.
    /// The imposed load acts at the contact station. A zero drive commands
    /// lift. The span then rings freely until reseated at zero clearance.
    pub fn press(&mut self, fraction: f64, drive: f64, free: f64, mobility: f64) -> f64 {
        self.press_contacts([Contact {
            fraction,
            drive,
            free,
            mobility,
        }])[0]
    }

    /// One ribbon bridging `N` supports simultaneously.
    /// Each support keeps its own clearance; the field advances exactly once.
    pub fn press_contacts<const N: usize>(&mut self, ports: [Contact; N]) -> [f64; N] {
        self.press_unloading(ports, None)
    }

    /// A departing support can still bear elastic reaction even after its share
    /// of the hand force reaches zero. Handles arbitrary `N >= 1` active supports.
    pub fn press_unloading<const N: usize>(
        &mut self,
        ports: [Contact; N],
        departing: Option<usize>,
    ) -> [f64; N] {
        self.try_press(ports, departing).expect("unresolved span contact")
    }

    /// Fallible path for streaming hosts. On refusal discard the interrupted
    /// step and clear the span before continuing. No partial contact vector
    /// is available to drive the connected bodies.
    pub fn try_press<const N: usize>(
        &mut self,
        ports: [Contact; N],
        departing: Option<usize>,
    ) -> Option<[f64; N]> {
        if departing.is_some_and(|i| i >= N) || ports.iter().any(|p| {
            !(0. ..=1.).contains(&p.fraction) || !p.free.is_finite()
                || !p.drive.is_finite() || p.drive < 0. || !p.mobility.is_finite()
                || p.mobility < 0.
        }) { return None; }
        if self.seats.len() < N {
            self.seats.resize(N, Seat::default());
        }
        if self.carrier.is_some() {
            return self.press_balanced_subset(ports, departing, 0., 0., &[]);
        }
        let mut reactions = [0.; N];
        // The one- and two-contact paths also run in audio callbacks.
        let mut slots = [0; N];
        let mut count = 0;
        for (i, p) in ports.iter().enumerate() {
            if p.drive == 0. && departing != Some(i) {
                self.seats[i] = Seat::default();
            } else {
                slots[count] = i;
                count += 1;
            }
        }
        let active = &slots[..count];
        if active.is_empty() {
            for m in &mut self.modes {
                let mid = m.mobility * (2. * self.rate * m.v - m.omega2 * m.q);
                m.q += mid / self.rate;
                m.v = 2. * mid - m.v;
            }
            return Some(reactions);
        }
        if active.len() == 1 {
            let i = active[0];
            let p = ports[i];
            let first = self.predict(p.fraction, 0.);
            let closing = self.seats[i].closing(p, first, self.rate);
            let a = first[1] + p.mobility;
            if !closing.is_finite() || !a.is_normal() || a <= 0. { return None; }
            reactions[i] = closing.max(0.) / a;
            if !reactions[i].is_finite() { return None; }
            self.seats[i] = Seat {
                gap: (-closing / self.rate).max(0.),
                displacement: Some(self.accept(p.drive - reactions[i])),
            };
            return Some(reactions);
        }
        if active.len() == 2 {
            let (i, j) = (active[0], active[1]);
            let (p, q) = (ports[i], ports[j]);
            let first = self.predict(p.fraction, 0.);
            let closing = self.seats[i].closing(p, first, self.rate);
            let a = first[1] + p.mobility;
            let (other, cross) = self.second(q.fraction);
            let b = other[1] + q.mobility;
            let u = closing + cross * q.drive;
            let v = self.seats[j].closing(q, other, self.rate) + cross * p.drive;
            let (left, right) = two_reactions(a, b, cross, u, v)?;
            let [x, y] = self.accept_pair(p.drive - left, q.drive - right);
            for (k, load, displacement, residual) in [
                (i, left, x, cross * right - u),
                (j, right, y, cross * left - v),
            ] {
                reactions[k] = load;
                self.seats[k] = Seat {
                    gap: if load > 0. {
                        0.
                    } else {
                        residual.max(0.) / self.rate
                    },
                    displacement: Some(displacement),
                };
            }
            return Some(reactions);
        }
        // General k >= 3 active pinned-span contacts via exact SPD active-set LCP.
        let k = active.len();
        let n = self.modes.len();
        let mut shapes = vec![0.; k * n];
        for (a_idx, &i) in active.iter().enumerate() {
            let (sin, cos) = (PI * ports[i].fraction).sin_cos();
            let (mut prev, mut shape) = (0., self.scale * sin);
            for m_idx in 0..n {
                shapes[a_idx * n + m_idx] = shape;
                (prev, shape) = (shape, 2. * cos * shape - prev);
            }
        }
        let mut free_modal = vec![0.; n];
        for (m_idx, m) in self.modes.iter().enumerate() {
            let mut drive_proj = 0.;
            for (a_idx, &i) in active.iter().enumerate() {
                drive_proj += shapes[a_idx * n + m_idx] * ports[i].drive;
            }
            free_modal[m_idx] = m.mobility * (2. * self.rate * m.v - m.omega2 * m.q + drive_proj);
        }
        let mut mat = vec![0.; k * k];
        let mut rhs = vec![0.; k];
        for (a_idx, &i) in active.iter().enumerate() {
            let (mut disp, mut speed) = (0., 0.);
            for (m_idx, m) in self.modes.iter().enumerate() {
                let s = shapes[a_idx * n + m_idx];
                disp += s * m.q;
                speed += s * free_modal[m_idx];
            }
            let sweep = disp - self.seats[i].displacement.unwrap_or(disp);
            rhs[a_idx] = speed - ports[i].free + (sweep - self.seats[i].gap) * self.rate;
            for b_idx in a_idx..k {
                let mut val = 0.;
                for (m_idx, m) in self.modes.iter().enumerate() {
                    val += shapes[a_idx * n + m_idx] * shapes[b_idx * n + m_idx] * m.mobility;
                }
                if a_idx == b_idx {
                    val += ports[i].mobility;
                }
                mat[a_idx * k + b_idx] = val;
                mat[b_idx * k + a_idx] = val;
            }
        }
        let (sol, opening) = solve_spd_lcp(&mat, &rhs, k)?;
        for (m_idx, m) in self.modes.iter_mut().enumerate() {
            let mut r_proj = 0.;
            for (a_idx, &r) in sol.iter().enumerate() {
                r_proj += shapes[a_idx * n + m_idx] * r;
            }
            let mid = free_modal[m_idx] - m.mobility * r_proj;
            m.q += mid / self.rate;
            m.v = 2. * mid - m.v;
        }
        for (a_idx, &i) in active.iter().enumerate() {
            let mut disp = 0.;
            for (m_idx, m) in self.modes.iter().enumerate() {
                disp += shapes[a_idx * n + m_idx] * m.q;
            }
            reactions[i] = sol[a_idx];
            self.seats[i] = Seat {
                gap: if sol[a_idx] > 0. {
                    0.
                } else {
                    (opening[a_idx] / self.rate).max(0.)
                },
                displacement: Some(disp),
            };
        }
        Some(reactions)
    }

    /// Advance a translationally & rotationally balanced strip with carrier force/torque
    /// and optional external point loads `(fraction, force)` across all `N` contacts.
    pub fn press_balanced<const N: usize>(
        &mut self,
        ports: [Contact; N],
        carrier_force: f64,
        carrier_torque: f64,
        point_loads: &[(f64, f64)],
    ) -> [f64; N] {
        self.press_balanced_subset(ports, None, carrier_force, carrier_torque, point_loads)
            .expect("unresolved balanced span contact")
    }

    fn press_balanced_subset<const N: usize>(
        &mut self,
        ports: [Contact; N],
        departing: Option<usize>,
        carrier_force: f64,
        carrier_torque: f64,
        point_loads: &[(f64, f64)],
    ) -> Option<[f64; N]> {
        let mut c = self.carrier?;
        if ports.iter().any(|p| !p.mobility.is_finite() || p.mobility < 0.) {
            return None;
        }
        if self.seats.len() < N {
            self.seats.resize(N, Seat::default());
        }
        let mut reactions = [0.; N];
        let active: Vec<usize> = (0..N)
            .filter(|&i| {
                let keep = ports[i].drive != 0.
                    || carrier_force != 0.
                    || carrier_torque != 0.
                    || !point_loads.is_empty()
                    || departing == Some(i)
                    || self.seats[i].displacement.is_some();
                if !keep {
                    self.seats[i] = Seat::default();
                }
                keep
            })
            .collect();
        let k = active.len();
        let n = self.modes.len();
        let two_rate = 2. * self.rate;
        let mut arms = Vec::with_capacity(k);
        let mut shapes = vec![0.; k * n];
        for (a_idx, &i) in active.iter().enumerate() {
            arms.push(self.lever_arm(ports[i].fraction));
            let (sin, cos) = (PI * ports[i].fraction).sin_cos();
            let (mut prev, mut shape) = (0., self.scale * sin);
            for m_idx in 0..n {
                shapes[a_idx * n + m_idx] = shape;
                (prev, shape) = (shape, 2. * cos * shape - prev);
            }
        }
        let mut f_y = carrier_force;
        let mut f_theta = carrier_torque;
        let mut f_modal = vec![0.; n];
        for &(frac, p) in point_loads {
            f_y += p;
            f_theta += self.lever_arm(frac) * p;
            let (sin, cos) = (PI * frac).sin_cos();
            let (mut prev, mut shape) = (0., self.scale * sin);
            for fm in &mut f_modal {
                *fm += shape * p;
                (prev, shape) = (shape, 2. * cos * shape - prev);
            }
        }
        for (a_idx, &i) in active.iter().enumerate() {
            let d = ports[i].drive;
            if d != 0. {
                f_y += d;
                f_theta += arms[a_idx] * d;
                for (m_idx, fm) in f_modal.iter_mut().enumerate() {
                    *fm += shapes[a_idx * n + m_idx] * d;
                }
            }
        }
        let mut b_modal = vec![0.; n];
        let (mut gv, mut lv, mut gmb, mut lmb) = (0., 0., 0., 0.);
        for (m_idx, m) in self.modes.iter().enumerate() {
            let bn = two_rate * (m.v + m.participation * c.v + m.rotation * c.omega)
                - m.omega2 * m.q
                + f_modal[m_idx];
            b_modal[m_idx] = bn;
            gv += m.participation * m.v;
            lv += m.rotation * m.v;
            gmb += m.participation * m.mobility * bn;
            lmb += m.rotation * m.mobility * bn;
        }
        let b_y = two_rate * (c.total_mass * c.v + gv) - c.spec.k_y * c.y + f_y;
        let b_theta = two_rate * (c.total_inertia * c.omega + lv) - c.spec.k_theta * c.theta + f_theta;
        let v_free_y = (b_y - two_rate * gmb) / c.s_y;
        let v_free_theta = (b_theta - two_rate * lmb) / c.s_theta;
        let mut v_free_modal = vec![0.; n];
        for (m_idx, m) in self.modes.iter().enumerate() {
            v_free_modal[m_idx] = m.mobility
                * (b_modal[m_idx]
                    - two_rate * m.participation * v_free_y
                    - two_rate * m.rotation * v_free_theta);
        }
        let mut alpha = vec![0.; k];
        let mut beta = vec![0.; k];
        let mut rhs = vec![0.; k];
        for (a_idx, &i) in active.iter().enumerate() {
            let (mut sum_odd, mut sum_even) = (0., 0.);
            let mut w_old = c.y + arms[a_idx] * c.theta;
            let mut w_free = v_free_y + arms[a_idx] * v_free_theta;
            for (m_idx, m) in self.modes.iter().enumerate() {
                let s = shapes[a_idx * n + m_idx];
                sum_odd += m.participation * m.mobility * s;
                sum_even += m.rotation * m.mobility * s;
                w_old += s * m.q;
                w_free += s * v_free_modal[m_idx];
            }
            alpha[a_idx] = 1. - two_rate * sum_odd;
            beta[a_idx] = arms[a_idx] - two_rate * sum_even;
            let sweep = w_old - self.seats[i].displacement.unwrap_or(w_old);
            rhs[a_idx] = w_free - ports[i].free + (sweep - self.seats[i].gap) * self.rate;
        }
        let mut mat = vec![0.; k * k];
        for a_idx in 0..k {
            for b_idx in a_idx..k {
                let mut val = alpha[a_idx] * alpha[b_idx] / c.s_y
                    + beta[a_idx] * beta[b_idx] / c.s_theta;
                for (m_idx, m) in self.modes.iter().enumerate() {
                    val += shapes[a_idx * n + m_idx] * shapes[b_idx * n + m_idx] * m.mobility;
                }
                if a_idx == b_idx {
                    val += ports[active[a_idx]].mobility;
                }
                mat[a_idx * k + b_idx] = val;
                mat[b_idx * k + a_idx] = val;
            }
        }
        let (sol, opening) = if k > 0 {
            solve_spd_lcp(&mat, &rhs, k)?
        } else {
            (Vec::new(), Vec::new())
        };
        let dv_y = -alpha.iter().zip(&sol).map(|(a, r)| a * r).sum::<f64>() / c.s_y;
        let dv_theta = -beta.iter().zip(&sol).map(|(b, r)| b * r).sum::<f64>() / c.s_theta;
        let v_mid_y = v_free_y + dv_y;
        let v_mid_theta = v_free_theta + dv_theta;
        c.y += v_mid_y / self.rate;
        c.v = 2. * v_mid_y - c.v;
        c.theta += v_mid_theta / self.rate;
        c.omega = 2. * v_mid_theta - c.omega;
        self.carrier = Some(c);
        for (m_idx, m) in self.modes.iter_mut().enumerate() {
            let mut r_proj = 0.;
            for (a_idx, &r) in sol.iter().enumerate() {
                r_proj += shapes[a_idx * n + m_idx] * r;
            }
            let mid = v_free_modal[m_idx]
                - m.mobility
                    * (r_proj
                        + two_rate * m.participation * dv_y
                        + two_rate * m.rotation * dv_theta);
            m.q += mid / self.rate;
            m.v = 2. * mid - m.v;
        }
        for (a_idx, &i) in active.iter().enumerate() {
            let mut w_new = c.y + arms[a_idx] * c.theta;
            for (m_idx, m) in self.modes.iter().enumerate() {
                w_new += shapes[a_idx * n + m_idx] * m.q;
            }
            reactions[i] = sol[a_idx];
            self.seats[i] = Seat {
                gap: if sol[a_idx] > 0. {
                    0.
                } else {
                    (opening[a_idx] / self.rate).max(0.)
                },
                displacement: Some(w_new),
            };
        }
        Some(reactions)
    }
}

/// Single translational + rotational rigid inertial follower bridging up to `N`
/// supports simultaneously, eliminating duplicated followers during overlap.
#[derive(Clone, Debug)]
pub struct SharedFollower<const N: usize> {
    mass: f64,
    inertia: f64,
    arms: [f64; N],
    speed: f64,
    omega: f64,
    gaps: [f64; N],
}

impl<const N: usize> SharedFollower<N> {
    pub fn new(mass: f64, inertia: f64, arms: [f64; N]) -> Self {
        assert!(mass.is_finite() && mass > 0. && inertia.is_finite() && inertia > 0.);
        assert!(arms.iter().all(|r| r.is_finite()));
        Self {
            mass,
            inertia,
            arms,
            speed: 0.,
            omega: 0.,
            gaps: [0.; N],
        }
    }

    pub fn kinetic_energy(&self) -> f64 {
        0.5 * self.mass * self.speed * self.speed + 0.5 * self.inertia * self.omega * self.omega
    }

    /// Joint velocity mobility matrix `Y_ij = dt/2 * (1/M + r_i r_j / I)`.
    pub fn joint_mobility(&self, dt: f64) -> [[f64; N]; N] {
        let y_m = dt / (2. * self.mass);
        let y_i = dt / (2. * self.inertia);
        std::array::from_fn(|i| std::array::from_fn(|j| y_m + self.arms[i] * self.arms[j] * y_i))
    }

    /// Advance the single shared body against all driven supports simultaneously.
    /// When only one support is active at zero eccentricity, matches the scalar follower.
    /// During overlap, all active contacts draw linear and angular momentum from this
    /// one body with exact unilateral separation and closed mechanical work.
    pub fn advance(
        &mut self,
        dt: f64,
        drives: [f64; N],
        frees: [f64; N],
        mobilities: [f64; N],
    ) -> [f64; N] {
        let mut active: Vec<usize> = Vec::with_capacity(N);
        for (i, &drive) in drives.iter().enumerate() {
            if drive > 0. {
                active.push(i);
            } else {
                self.gaps[i] = 0.;
            }
        }
        if active.is_empty() {
            self.speed = 0.;
            self.omega = 0.;
            return [0.; N];
        }
        // Center lever arms around the single active contact when non-overlapping
        // so a single loaded support imparts no artificial offset torque.
        let pivot = if active.len() == 1 {
            self.arms[active[0]]
        } else {
            0.
        };
        let y_m = dt / (2. * self.mass);
        let y_i = dt / (2. * self.inertia);
        let k = active.len();
        let mut f_tot = 0.;
        let mut tau_tot = 0.;
        for &i in &active {
            f_tot += drives[i];
            tau_tot += (self.arms[i] - pivot) * drives[i];
        }
        let v_free = self.speed + y_m * f_tot;
        let w_free = self.omega + y_i * tau_tot;
        let mut mat = vec![0.; k * k];
        let mut rhs = vec![0.; k];
        for (a, &i) in active.iter().enumerate() {
            let ri = self.arms[i] - pivot;
            rhs[a] = v_free + ri * w_free - frees[i] - self.gaps[i] / dt;
            for b in a..k {
                let rj = self.arms[active[b]] - pivot;
                let mut val = y_m + ri * rj * y_i;
                if a == b {
                    val += mobilities[i];
                }
                mat[a * k + b] = val;
                mat[b * k + a] = val;
            }
        }
        let (sol, opening) = solve_spd_lcp(&mat, &rhs, k)
            .expect("unresolved follower contact");
        let mut reactions = [0.; N];
        let mut r_tot = 0.;
        let mut r_tau = 0.;
        for (a, &i) in active.iter().enumerate() {
            let ri = self.arms[i] - pivot;
            reactions[i] = sol[a];
            r_tot += sol[a];
            r_tau += ri * sol[a];
            self.gaps[i] = if sol[a] > 0. {
                0.
            } else {
                (dt * opening[a]).max(0.)
            };
        }
        self.speed += 2. * y_m * (f_tot - r_tot);
        self.omega += 2. * y_i * (tau_tot - r_tau);
        reactions
    }
}

// The two-port case also runs inside real-time contact loops. The four
// active sets use the same inequalities here and in the general solver.
fn two_reactions(a: f64, b: f64, cross: f64, u: f64, v: f64) -> Option<(f64, f64)> {
    let det = a * b - cross * cross;
    if !det.is_finite() || det <= 0. || a <= 0. || b <= 0. || !u.is_finite() || !v.is_finite() {
        return None;
    }
    let reactions = if u <= 0. && v <= 0. {
        (0., 0.)
    } else if u > 0. && v <= cross * (u / a) {
        (u / a, 0.)
    } else if v > 0. && u <= cross * (v / b) {
        (0., v / b)
    } else {
        let left = (b * u - cross * v) / det;
        let right = (a * v - cross * u) / det;
        if !left.is_finite() || !right.is_finite() { return None; }
        (left.max(0.), right.max(0.))
    };
    (reactions.0.is_finite() && reactions.1.is_finite()).then_some(reactions)
}

/// Active-set Cholesky QP solver for SPD LCP `M r - c = w >= 0, r >= 0, r^T w = 0`.
/// Refuse invalid dimensions, unresolved active pivots or a spent iteration budget.
pub fn solve_spd_lcp(matrix: &[f64], rhs: &[f64], n: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    if n != rhs.len() || matrix.len() != n.checked_mul(n)?
        || !matrix.iter().chain(rhs).all(|x| x.is_finite()) { return None; }
    if n == 1 {
        if matrix[0] <= 0. { return None; }
        let r0 = (rhs[0] / matrix[0]).max(0.);
        let w0 = if r0 > 0. { 0. } else { (-rhs[0]).max(0.) };
        return r0.is_finite().then(|| (vec![r0], vec![w0]));
    }
    if n == 2 {
        let (a, cross, b) = (matrix[0], 0.5 * (matrix[1] + matrix[2]), matrix[3]);
        let (u, v) = (rhs[0], rhs[1]);
        let (r0, r1) = two_reactions(a, b, cross, u, v)?;
        let w0 = if r0 > 0. { 0. } else { (a * r0 + cross * r1 - u).max(0.) };
        let w1 = if r1 > 0. { 0. } else { (cross * r0 + b * r1 - v).max(0.) };
        return (w0.is_finite() && w1.is_finite()).then(|| (vec![r0, r1], vec![w0, w1]));
    }
    let mut r = vec![0.; n];
    let mut active = vec![false; n];
    let scale = rhs.iter().fold(1.0_f64, |acc, v| acc.max(v.abs()));
    let tol = 1e-13 * scale;
    let mut w = vec![0.; n];
    let budget = matrix.len().checked_mul(8)?.max(32);
    for _ in 0..budget {
        let mut enter = None;
        let mut best = -tol;
        for i in 0..n {
            let mut sum = -rhs[i];
            for j in 0..n {
                sum += matrix[i * n + j] * r[j];
            }
            if !sum.is_finite() { return None; }
            w[i] = sum;
            if !active[i] && sum < best {
                best = sum;
                enter = Some(i);
            }
        }
        let Some(p) = enter else {
            for i in 0..n {
                if active[i] && r[i] > 0. {
                    w[i] = 0.;
                } else {
                    r[i] = 0.;
                    w[i] = w[i].max(0.);
                }
            }
            return Some((r, w));
        };
        active[p] = true;
        for _ in 0..budget {
            let idx: Vec<usize> = (0..n).filter(|&i| active[i]).collect();
            let s = cholesky_subset(matrix, rhs, n, &idx)?;
            if s.iter().all(|&v| v > 0.) {
                r.fill(0.);
                for (&i, &v) in idx.iter().zip(&s) {
                    r[i] = v;
                }
                break;
            }
            let mut alpha = 1.0_f64;
            for (&i, &si) in idx.iter().zip(&s) {
                if si <= 0. {
                    let denom = r[i] - si;
                    alpha = if denom > 0. { alpha.min(r[i] / denom) } else { 0. };
                }
            }
            let mut dropped = false;
            for (&i, &si) in idx.iter().zip(&s) {
                let prev = r[i];
                let next = prev + alpha * (si - prev);
                if next <= 0. || (si <= 0. && (alpha == 0. || next <= 1e-13 * prev.abs().max(si.abs()))) {
                    r[i] = 0.;
                    active[i] = false;
                    dropped = true;
                } else {
                    r[i] = next;
                }
            }
            if !dropped {
                let drop = idx
                    .iter()
                    .zip(&s)
                    .min_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(&i, _)| i)?;
                r[drop] = 0.;
                active[drop] = false;
            }
        }
    }
    None
}

fn cholesky_subset(matrix: &[f64], rhs: &[f64], n: usize, idx: &[usize]) -> Option<Vec<f64>> {
    let m = idx.len();
    let mut lower = vec![0.; m * m];
    for i in 0..m {
        for j in 0..=i {
            let mut sum = 0.5 * (matrix[idx[i] * n + idx[j]] + matrix[idx[j] * n + idx[i]]);
            for p in 0..j {
                sum -= lower[i * m + p] * lower[j * m + p];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0. { return None; }
                lower[i * m + i] = sum.sqrt();
            } else {
                lower[i * m + j] = sum / lower[j * m + j];
            }
        }
    }
    let mut y = vec![0.; m];
    for i in 0..m {
        let mut sum = rhs[idx[i]];
        for j in 0..i {
            sum -= lower[i * m + j] * y[j];
        }
        y[i] = sum / lower[i * m + i];
    }
    let mut x = vec![0.; m];
    for i in (0..m).rev() {
        let mut sum = y[i];
        for j in (i + 1)..m {
            sum -= lower[j * m + i] * x[j];
        }
        x[i] = sum / lower[i * m + i];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn energy(span: &MovingSpan) -> f64 {
        span.total_energy()
    }

    #[test]
    fn g0_three_rollers_resolve_only_compressive_loads() {
        // Manufactured solution for a coupled guide, with the middle roller lifted.
        let mobility = [2., 0.5, 0.25, 0.5, 1., 0.5, 0.25, 0.5, 2.];
        let speed = [2.5, 1., 4.25];
        let (force, opening) = solve_spd_lcp(&mobility, &speed, 3).unwrap();
        for (i, expected) in [1., 0., 2.].into_iter().enumerate() {
            let relative = (0..3).map(|j| mobility[3 * i + j] * force[j]).sum::<f64>() - speed[i];
            assert!((force[i] - expected).abs() < 1e-14);
            assert!((relative - opening[i]).abs() < 1e-14);
            assert!(opening[i] >= 0. && force[i] * opening[i] == 0.);
        }
    }

    #[test]
    fn g4_unresolvable_contacts_are_refused() {
        let mut span = MovingSpan::new(48000., 2., 1., 125., 0., 12., 4);
        let pinned = Contact { fraction: 0., drive: 1., free: 0., mobility: 0. };
        assert!(span.try_press([pinned], None).is_none());
        assert_eq!(span.total_energy(), 0.);
        assert!(solve_spd_lcp(&[1.; 4], &[1., 1.], 2).is_none());
        assert!(solve_spd_lcp(&[0.; 9], &[1.; 3], 3).is_none());
        assert!(solve_spd_lcp(&[1.; 9], &[1.; 2], 3).is_none());
    }

    #[test]
    fn g1_static_deflection_converges_to_taut_cable_and_pinned_beam() {
        // At midspan under unit load the exact compliances are
        // L/(4T) for a cable and L³/(48EI) for an unloaded beam.
        for (t, ei, exact) in [(125., 0., 2. / 500.), (0., 0.2, 8. / 9.6)] {
            let mut previous = 1.;
            for count in [4, 16, 64] {
                let mut span = MovingSpan::new(48000., 2., 1., t, ei, 12., count);
                span.predict(0.5, 0.);
                let compliance: f64 = span.modes.iter().map(|m| m.shape.powi(2) / m.omega2).sum();
                let error = (compliance / exact - 1.).abs();
                assert!(error < previous);
                previous = error;
            }
            assert!(previous < if ei == 0. { 0.007 } else { 1e-6 });
        }
    }

    #[test]
    fn g0_accelerating_support_and_moving_force_balance_work() {
        let mut span = MovingSpan::new(12000., 1.2, 0.07, 30., 0.001, 8., 18);
        for i in 0..600 {
            let x = 0.2 + i as f64 / 1000.;
            let acceleration = (0.05 * i as f64).sin();
            let force = (0.02 * i as f64).cos();
            let old = span.clone();
            let [free, y, q] = span.predict(x, acceleration);
            let next = span.accept(force);
            assert!(((next - q) * span.rate - free - y * force).abs() < 1e-12);
            let mut work = force * (next - q);
            for (j, (a, b)) in old.modes.iter().zip(&span.modes).enumerate() {
                let speed = (a.v + b.v) / 2.;
                let k = PI * (j + 1) as f64;
                let base = (2. * 0.07_f64).sqrt() * (1. - k.cos()) / k;
                work += (acceleration * base - b.omega2.sqrt() * speed / 8.) * speed / span.rate;
            }
            assert!((energy(&span) - energy(&old) - work).abs() < 1e-15);
        }
    }

    #[test]
    fn g0_two_strings_share_work_and_separate_independently() {
        let mut span = MovingSpan::new(48000., 0.61, 0.0062, 70., 2.108e-4, 20., 64);
        let mut sets = [false; 4];
        for t in 0..600 {
            let x = 0.44 + t as f64 / 100000.;
            let ports = [0., 0.016].map(|offset| Contact {
                fraction: x + offset / 0.61,
                drive: 0.8,
                free: if (50..90).contains(&t) && offset == 0.
                    || (80..140).contains(&t) && offset > 0.
                {
                    0.8
                } else {
                    -0.02
                },
                mobility: 0.25,
            });
            let old = span.clone();
            let loads = span.press_contacts(ports);
            sets[usize::from(loads[0] > 0.) + 2 * usize::from(loads[1] > 0.)] = true;
            let mut work = 0.;
            for (i, port) in ports.iter().enumerate() {
                let mut delta = 0.;
                let mut next = 0.;
                for (n, (a, b)) in old.modes.iter().zip(&span.modes).enumerate() {
                    let shape = span.scale * (PI * (n + 1) as f64 * port.fraction).sin();
                    delta += shape * (b.q - a.q);
                    next += shape * b.q;
                }
                let gap = old.seats[i].gap + (port.free + port.mobility * loads[i]) / span.rate
                    - (next - old.seats[i].displacement.unwrap_or(0.));
                assert!((span.seats[i].gap - gap).abs() < 1e-14);
                assert!(loads[i] >= 0. && span.seats[i].gap >= 0.);
                assert_eq!(loads[i] * span.seats[i].gap, 0.);
                work += (port.drive - loads[i]) * delta;
            }
            for (a, b) in old.modes.iter().zip(&span.modes) {
                work -= b.omega2.sqrt() / 20. * ((a.v + b.v) / 2.).powi(2) / span.rate;
            }
            assert!((energy(&span) - energy(&old) - work).abs() < 1e-15);
        }
        assert_eq!(sets, [true; 4]);
    }

    #[test]
    fn g3_a_crossing_transmits_load_in_either_direction_and_remembers_the_old_string() {
        let span = MovingSpan::new(48000., 0.61, 0.0062, 70., 2.108e-4, 20., 64);
        let a = Contact {
            fraction: 0.4,
            drive: 1.,
            free: 0.,
            mobility: 0.2,
        };
        let b = Contact {
            fraction: 0.426,
            drive: 0.5,
            ..a
        };
        let mut bow = span.clone();
        let [left, right] = bow.press_contacts([a, b]);
        let [r, l] = span.clone().press_contacts([b, a]);
        assert!((r - right).abs() + (l - left).abs() < 1e-14);
        let lift = Contact { drive: 0., ..a };
        let isolated = span.clone().press_contacts([lift, b])[1];
        assert_eq!(
            isolated,
            span.clone().press(b.fraction, b.drive, b.free, b.mobility)
        );
        assert!((right - isolated).abs() > 1e-6);
        let mut solo = span;
        solo.press_contacts([lift, b]);
        let [off, next] = bow.press_contacts([lift, b]);
        assert_eq!(off, 0.);
        assert!((next - solo.press_contacts([lift, b])[1]).abs() > 1e-6);
    }

    #[test]
    fn g0_moving_contact_separates_returns_and_rings_during_lift() {
        let mut span = MovingSpan::new(24000., 1., 0.05, 60., 0., 16., 12);
        let mut returned = false;
        for i in 0..300 {
            let (x, drive, mobility) = (0.4 + i as f64 / 2000., 1., 0.15);
            let free = if (50..70).contains(&i) { 1. } else { -0.03 };
            let old_gap = span.seats[0].gap;
            let old_q = span.seats[0].displacement.unwrap_or(0.);
            let reaction = span.press(x, drive, free, mobility);
            let gap = old_gap + (free + mobility * reaction) / span.rate
                - (span.seats[0].displacement.unwrap() - old_q);
            let seat = span.seats[0];
            assert!((seat.gap - gap).abs() < 1e-16);
            assert!(seat.gap >= 0. && reaction >= 0. && seat.gap * reaction == 0.);
            returned |= old_gap > 0. && reaction > 0.;
        }
        assert!(returned);
        let stored = energy(&span);
        assert_eq!(span.press(0.6, 0., -1., 0.15), 0.);
        assert!(energy(&span) > 0. && energy(&span) < stored);
        assert!(span.seats[0].displacement.is_none());
    }

    #[test]
    fn g0_balanced_three_sheave_cable_transfers_load_and_releases_without_tension() {
        let carrier = BalancedCarrier {
            extra_mass: 0.05,
            extra_inertia: 0.005,
            k_y: 200.,
            c_y: 4.,
            k_theta: 20.,
            c_theta: 0.5,
        };
        let mut cable = MovingSpan::new_balanced(4000., 1.2, 0.08, 80., 0.04, 15., 16, carrier, 3);
        let y_mat = cable.joint_compliance(&[0.25, 0.5, 0.75]);
        assert!((y_mat[1] - y_mat[3]).abs() < 1e-15 && y_mat[0] > 0. && y_mat[1] != 0.);
        let mut lifted_mid = false;
        for step in 0..240 {
            let shift = step as f64 * 1e-4;
            let ports = [
                Contact {
                    fraction: 0.25 + shift,
                    drive: 0.,
                    free: 0.,
                    mobility: 0.02,
                },
                Contact {
                    fraction: 0.50 + shift,
                    drive: 0.,
                    free: if (60..140).contains(&step) { 0.4 } else { -0.02 },
                    mobility: 0.02,
                },
                Contact {
                    fraction: 0.75 + shift,
                    drive: 0.,
                    free: 0.,
                    mobility: 0.02,
                },
            ];
            let r = cable.press_balanced(ports, 10., 0.5, &[]);
            assert!(r.iter().all(|&v| v >= 0.));
            if step == 100 {
                assert_eq!(r[1], 0.);
                assert!(r[0] > 0. && r[2] > 0.);
                lifted_mid = true;
            }
        }
        assert!(lifted_mid);
    }

    /// A cable held down on a soft roller by a constant force. Between fixed
    /// anchors the cable keeps the share k_cable / (k_cable + k_roller) of
    /// the force for itself. Carried by a free frame it can keep none.
    #[test]
    fn g2_a_free_carrier_passes_the_whole_load_to_a_yielding_support() {
        let (rate, length, mass, tension) = (48_000., 0.8, 0.02, 60.);
        let (at, stiffness, damping, drive) = (0.35, 900., 6., 4.);
        let cable = tension / (length * at * (1. - at));
        let settle = |mut span: MovingSpan| {
            // The roller is a spring and a damper, stepped at the midpoint.
            let mut sunk = 0.;
            let mobility = 1. / (damping + stiffness / (2. * rate));
            let mut last = 0.;
            for _ in 0..96_000 {
                let free = -stiffness * sunk * mobility;
                last = span.press(at, drive, free, mobility);
                sunk += (free + mobility * last) / rate;
            }
            (last, sunk)
        };
        let (held, _) = settle(MovingSpan::new(rate, length, mass, tension, 0., 12., 48));
        let share = stiffness / (stiffness + cable);
        assert!((held / drive - share).abs() < 0.01, "{held} {share}");
        let frame = BalancedCarrier::free_body(0.08, 0.004);
        let (carried, sunk) = settle(MovingSpan::new_balanced(
            rate, length, mass, tension, 0., 12., 48, frame, 1,
        ));
        // The frame still swings on the lightly damped cable after two
        // seconds, by a few parts in ten thousand of the load.
        assert!((carried / drive - 1.).abs() < 1e-3, "{carried}");
        assert!((sunk * stiffness / drive - 1.).abs() < 1e-3, "{sunk}");
    }

    #[test]
    fn g0_shared_follower_balances_rotational_work_during_overlap_without_duplication() {
        let dt = 1. / 48_000.;
        let mass = 0.0004;
        let inertia = mass * 0.61 * 0.61 / 12.;
        let arms = [0.024, 0.008, -0.008, -0.024];
        let mut shared = SharedFollower::new(mass, inertia, arms);
        let y_mat = shared.joint_mobility(dt);
        assert!((y_mat[1][2] - y_mat[2][1]).abs() < 1e-18 && y_mat[1][2] > 0.);
        // Also verify bending_moment on a prestressed balanced strip over two rollers.
        let mut belt = MovingSpan::new_balanced(
            4000.,
            1.0,
            0.12,
            40.,
            0.35,
            2.,
            16,
            BalancedCarrier::free_body(0.05, 0.005),
            2,
        );
        let r = belt.press_balanced(
            [
                Contact {
                    fraction: 0.30,
                    drive: 0.,
                    free: -0.05,
                    mobility: 0.01,
                },
                Contact {
                    fraction: 0.70,
                    drive: 0.,
                    free: -0.05,
                    mobility: 0.01,
                },
            ],
            5.,
            0.,
            &[],
        );
        assert!(r[0] > 0. && r[1] > 0.);
        assert!(belt.bending_moment(0.5).is_finite());
        let mob = [0.25; 4];
        let mut lifted = false;
        for step in 0..160 {
            let drives = [0., 0.7, 0.9, 0.];
            let frees = [
                0.,
                if (60..90).contains(&step) { 1.5 } else { -0.05 },
                -0.02,
                0.,
            ];
            let k_old = shared.kinetic_energy();
            let v_old = shared.speed;
            let w_old = shared.omega;
            let g_old = shared.gaps;
            let r = shared.advance(dt, drives, frees, mob);
            let v_mid = 0.5 * (v_old + shared.speed);
            let w_mid = 0.5 * (w_old + shared.omega);
            let mut ext_work = 0.;
            let mut sup_work = 0.;
            let mut impact = 0.;
            for i in 1..=2 {
                assert!(r[i] >= 0. && shared.gaps[i] >= 0. && r[i] * shared.gaps[i] == 0.);
                ext_work += dt * drives[i] * (v_mid + arms[i] * w_mid);
                sup_work += dt * r[i] * (frees[i] + mob[i] * r[i]);
                impact += r[i] * g_old[i];
            }
            if step == 75 {
                assert_eq!(r[1], 0.);
                assert!(r[2] > 0.);
                lifted = true;
            }
            let dk = shared.kinetic_energy() - k_old;
            assert!((dk + sup_work + impact - ext_work).abs() < 1e-15);
        }
        assert!(lifted);
    }
}
