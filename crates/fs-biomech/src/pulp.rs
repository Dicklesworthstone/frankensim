//! Soft tissue pressed against a rigid surface: the pulp of a fingertip on a
//! key, a string or a tool handle, a lip on a mouthpiece, any layered pad of
//! tissue over bone. All quantities SI; depth is positive into the tissue and
//! the result is the compressive force. Tissue never pulls on the surface.
//!
//! The spatially resolved [`layered`] model retains eight independent
//! perimeter observations. Two reduced laws follow for uniform loads.
//!
//! `Layered` stacks finite-strain layers in series on a rigid backing. Each
//! layer of thickness h and modulus E shortens by h p / (p + E) under the
//! contact pressure p: linear for p much smaller than E, and never past the
//! layer's own thickness. The contact area grows as pi R d (Hertzian contact
//! radius squared R d) up to a cap, and a rate factor (1 + c v)+ adds loss
//! while the pad is being compressed. `FINGERTIP` is the canonical stack: the
//! moduli of stratum corneum, viable epidermis, dermis and fat pad from
//! doi:10.1371/journal.pone.0269722, table 2; the thicknesses are estimates.
//!
//! `Relaxing` is the lumped form,
//! F = [a d + b (d - m) + c d^3 / max(1 - d/h, floor)]+ (1 + k v)+,
//! with a memory m that relaxes towards the depth with time constant tau. A
//! fingertip pad of each of four instruments was written as exactly this law
//! with its own numbers; the tests below reproduce each of them.
#![deny(unsafe_code)]

#[path = "layered.rs"]
pub mod layered;

/// One tissue layer, from the surface inwards.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layer {
    pub thickness_m: f64,
    pub modulus_pa: f64,
}

/// Stratum corneum, viable epidermis, dermis, fat pad. Moduli: nominal values
/// of doi:10.1371/journal.pone.0269722, table 2. Thicknesses: estimates.
pub const FINGERTIP: [Layer; 4] = [
    Layer {
        thickness_m: 0.0002,
        modulus_pa: 1e6,
    },
    Layer {
        thickness_m: 0.00032,
        modulus_pa: 140e3,
    },
    Layer {
        thickness_m: 0.00085,
        modulus_pa: 80e3,
    },
    Layer {
        thickness_m: 0.0051,
        modulus_pa: 34e3,
    },
];

/// Finite-strain layers in series on a rigid backing.
#[derive(Clone, Copy, Debug)]
pub struct Layered<const N: usize> {
    pub layers: [Layer; N],
    /// Radius of the undeformed pad in the plane of contact.
    pub radius_m: f64,
    /// The largest area the pad can present.
    pub max_area_m2: f64,
    /// Loss per unit compression speed, in s/m.
    pub rate_s_m: f64,
}

impl<const N: usize> Layered<N> {
    pub fn thickness(&self) -> f64 {
        self.layers.iter().map(|l| l.thickness_m).sum()
    }

    /// Series compliance at small strain, m/Pa.
    pub fn compliance(&self) -> f64 {
        self.layers
            .iter()
            .map(|l| l.thickness_m / l.modulus_pa)
            .sum()
    }

    /// Total shortening of the stack under a pressure, and its derivative.
    pub fn shortening(&self, pressure_pa: f64) -> (f64, f64) {
        let mut s = 0.;
        let mut ds = 0.;
        for l in &self.layers {
            let q = pressure_pa + l.modulus_pa;
            s += l.thickness_m * pressure_pa / q;
            ds += l.thickness_m * l.modulus_pa / (q * q);
        }
        (s, ds)
    }

    /// The contact pressure at a depth: the inverse of `shortening`, which
    /// rises monotonically from zero towards the whole thickness. None at or
    /// past the thickness, where no finite pressure is enough, and for a
    /// depth that is not finite.
    pub fn pressure(&self, depth_m: f64) -> Option<f64> {
        if !depth_m.is_finite() {
            return None;
        }
        if depth_m <= 0. {
            return Some(0.);
        }
        if depth_m >= self.thickness() {
            return None;
        }
        // Bracket, then Newton steps kept inside the bracket.
        let (mut lo, mut hi) = (0., depth_m / self.compliance());
        while self.shortening(hi).0 < depth_m {
            lo = hi;
            hi *= 2.;
            if !hi.is_finite() {
                return None;
            }
        }
        let mut p = 0.5 * (lo + hi);
        for _ in 0..100 {
            let (s, ds) = self.shortening(p);
            let r = s - depth_m;
            if r > 0. {
                hi = p;
            } else {
                lo = p;
            }
            let mut next = p - r / ds;
            if !(next > lo && next < hi) {
                next = 0.5 * (lo + hi);
            }
            if (next - p).abs() <= 1e-15 * p.max(1.) {
                return Some(next);
            }
            p = next;
        }
        Some(p)
    }

    pub fn area(&self, depth_m: f64) -> f64 {
        (std::f64::consts::PI * self.radius_m * depth_m.max(0.)).min(self.max_area_m2)
    }

    /// Compressive force at a depth and compression speed. None past the
    /// thickness.
    pub fn force(&self, depth_m: f64, speed_m_s: f64) -> Option<f64> {
        let p = self.pressure(depth_m)?;
        Some(self.area(depth_m) * p * (1. + self.rate_s_m * speed_m_s).max(0.))
    }
}

/// Skin spring in series with a finite-depth pulp compartment. This
/// reduction assumes fixed contact area and reports load per contact.
#[derive(Clone, Copy, Debug)]
pub struct SeriesPad {
    pub skin_n_m: f64,
    pub pulp_n_m: f64,
    pub depth_m: f64,
}

impl SeriesPad {
    /// Skin and pulp compression in metres at a nonnegative force in N.
    pub fn layers(self, force: f64) -> [f64; 2] {
        [
            force / self.skin_n_m,
            self.depth_m * force / (self.pulp_n_m * self.depth_m + force),
        ]
    }

    /// Invert the combined travel including a compliant support (m/N).
    /// The positive quadratic root in this form resolves first touch.
    pub fn force(self, travel: f64, support: f64) -> f64 {
        if travel <= 0. {
            return 0.;
        }
        let compliance = 1. / self.skin_n_m + support;
        let k = self.pulp_n_m * self.depth_m;
        let b = self.depth_m + k * compliance - travel;
        2. * travel * k / (b + (b * b + 4. * compliance * travel * k).sqrt())
    }

    /// Derivative of total indentation with respect to normal force.
    pub fn compliance(self, force: f64) -> f64 {
        1. / self.skin_n_m
            + self.pulp_n_m * self.depth_m * self.depth_m
                / (force + self.pulp_n_m * self.depth_m).powi(2)
    }
}

/// The lumped pad with a relaxing memory.
#[derive(Clone, Copy, Debug)]
pub struct Relaxing {
    /// Stiffness that remains after relaxation, N/m.
    pub relaxed: f64,
    /// Stiffness of the part that relaxes, N/m.
    pub transient: f64,
    /// Coefficient of the cubic stiffening, N/m^3.
    pub cubic: f64,
    /// Depth at which the cubic term grows without bound; infinite for none.
    pub limit_m: f64,
    /// Smallest value of 1 - d/limit used near the limit.
    pub floor: f64,
    /// Relaxation time of the memory, s.
    pub relax_s: f64,
    /// Loss per unit compression speed, s/m.
    pub rate_s_m: f64,
}

impl Relaxing {
    /// Compressive force at a depth, with the memory and compression speed.
    pub fn force(&self, depth_m: f64, memory_m: f64, speed_m_s: f64) -> f64 {
        if depth_m <= 0. {
            return 0.;
        }
        let stiffening = (1. - depth_m / self.limit_m).max(self.floor);
        let elastic = self.relaxed * depth_m
            + self.transient * (depth_m - memory_m)
            + self.cubic * depth_m.powi(3) / stiffening;
        elastic.max(0.) * (1. + self.rate_s_m * speed_m_s).max(0.)
    }

    /// Advance the memory over a step at a depth held constant. Exact for that
    /// depth and stable for any step: the memory moves towards the depth by
    /// the fraction 1 - exp(-dt/tau).
    pub fn relax(&self, memory_m: f64, depth_m: f64, dt_s: f64) -> f64 {
        memory_m + (depth_m - memory_m) * -(-dt_s / self.relax_s).exp_m1()
    }

    /// The depth at which the fully relaxed pad (memory equal to depth)
    /// carries a force, without the rate term.
    pub fn relaxed_depth(&self, force_n: f64) -> f64 {
        let mut hi = force_n / self.relaxed.max(f64::MIN_POSITIVE);
        if self.limit_m.is_finite() {
            hi = hi.min(self.limit_m);
        }
        self.indentation(force_n, None, hi, 200)
    }

    /// Invert the monotone contact law at zero speed within a known
    /// depth budget. Use a fixed memory for fast loading and the fully
    /// relaxed branch when none is supplied. Saturate at the depth limit.
    pub(crate) fn indentation(
        &self,
        force_n: f64,
        memory_m: Option<f64>,
        mut hi: f64,
        steps: usize,
    ) -> f64 {
        if force_n <= 0. {
            return 0.;
        }
        let mut lo = 0.;
        for _ in 0..steps {
            let mid = 0.5 * (lo + hi);
            if self.force(mid, memory_m.unwrap_or(mid), 0.) < force_n {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sweep() -> impl Iterator<Item = (f64, f64, f64)> {
        (1..=40).flat_map(|i| {
            (0..=4).flat_map(move |j| {
                (0..=2).map(move |k| {
                    let d = 0.0055 * i as f64 / 40.;
                    (d, d * j as f64 / 4., [0., 0.02, -0.01][k])
                })
            })
        })
    }

    fn close(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * a.abs().max(b.abs()).max(1e-300)
    }

    #[test]
    fn g1_series_pad_against_a_spring_loaded_plate() {
        let pad = SeriesPad {
            skin_n_m: 6100.,
            pulp_n_m: 1450.,
            depth_m: 0.004,
        };
        assert_eq!(pad.force(-0.001, 0.), 0.);
        for force in [1e-7, 0.02, 0.2, 2., 10.] {
            let [skin, fat] = pad.layers(force);
            let depth = skin + fat;
            assert!(close(skin * 6100., force, 1e-12));
            assert!(close(1450. * fat / (1. - fat / 0.004), force, 1e-12));
            let dx = 0.001 * depth;
            let slope = (pad.force(depth + dx, 0.) - pad.force(depth - dx, 0.)) / (2. * dx);
            assert!(close(slope * pad.compliance(force), 1., 1e-6));
            for support in [0., 0.0001, 0.001] {
                let total = depth + support * force;
                assert!(close(pad.force(total, support), force, 1e-12));
            }
            // G3. An extra compliance at fixed travel must unload the pad.
            assert!(pad.force(depth, 0.0001) < pad.force(depth, 0.));
        }
    }

    // G0: the two-layer stack reproduces the closed-form root used for the
    // piano's key pad (crates/fs-mbd/examples/concert_action/contact.rs).
    #[test]
    fn g0_two_layers_match_the_closed_form_root() {
        let (hs, hp, es, ep) = (0.0011, 0.0054, 125e3, 33e3);
        let pad = Layered {
            layers: [
                Layer {
                    thickness_m: hs,
                    modulus_pa: es,
                },
                Layer {
                    thickness_m: hp,
                    modulus_pa: ep,
                },
            ],
            radius_m: 0.0145,
            max_area_m2: 1.5e-4,
            rate_s_m: 0.75,
        };
        for i in 1..200 {
            let d = (hs + hp) * 0.985 * i as f64 / 200.;
            let a = hs + hp - d;
            let b = hs * ep + hp * es - d * (es + ep);
            let c = d * es * ep;
            let root = (b * b + 4. * a * c).sqrt();
            let closed = if b >= 0. {
                2. * c / (b + root)
            } else {
                (root - b) / (2. * a)
            };
            let p = pad.pressure(d).unwrap();
            assert!(close(p, closed, 1e-11), "d={d} p={p} closed={closed}");
            let f = pad.force(d, 0.01).unwrap();
            let area = (std::f64::consts::PI * 0.0145 * d).min(1.5e-4);
            assert!(close(f, area * closed * 1.0075, 1e-11));
        }
    }

    // G0: at small strain the stack is its series compliance, the linear term
    // of the four-layer fingertip law of the duduk and whistle players.
    #[test]
    fn g0_small_strain_is_the_series_compliance() {
        let pad = Layered {
            layers: FINGERTIP,
            radius_m: 0.008,
            max_area_m2: 1e-4,
            rate_s_m: 0.,
        };
        for d in [1e-9, 1e-8, 1e-7] {
            let p = pad.pressure(d).unwrap();
            assert!(close(p, d / pad.compliance(), 1e-4), "d={d}");
        }
    }

    // G0: pressure rises monotonically with depth, and no finite pressure
    // reaches the whole thickness.
    #[test]
    fn g0_pressure_is_monotone_and_refuses_the_whole_thickness() {
        let pad = Layered {
            layers: FINGERTIP,
            radius_m: 0.008,
            max_area_m2: 1e-4,
            rate_s_m: 3.,
        };
        let h = pad.thickness();
        let mut last = 0.;
        for i in 1..1000 {
            let p = pad.pressure(h * i as f64 / 1000.).unwrap();
            assert!(p > last);
            last = p;
        }
        assert_eq!(pad.pressure(h), None);
        assert_eq!(pad.pressure(f64::NAN), None);
        assert_eq!(pad.force(0., 1.), Some(0.));
        // A pad that recoils faster than it can follow carries no force.
        assert_eq!(pad.force(h / 2., -1.), Some(0.));
    }

    // G1: the four lumped pads written for one instrument each are this law
    // with their own numbers. Each reference below is that file's formula.
    #[test]
    fn g1_relaxing_reproduces_each_lumped_pad() {
        // press::Finger, radius 8.5 mm (scale 1).
        let s = 1.0;
        let cello = Relaxing {
            relaxed: 260. * s,
            transient: 260. * s * 1.8,
            cubic: 7.2e7 / s,
            limit_m: 0.006 * s,
            floor: 0.04,
            relax_s: 0.012,
            rate_s_m: 0.,
        };
        let cello_ref = |d: f64, m: f64| {
            if d <= 0. {
                return 0.;
            }
            let fat = 260. * s * (d + 1.8 * (d - m));
            let skin = 7.2e7 / s * d.powi(3) / (1. - d / (0.006 * s)).max(0.04);
            (fat + skin).max(0.)
        };
        // The flute's padded lever (crates/fs-jet-column-live/src/actuation.rs).
        let flute = Relaxing {
            relaxed: 220.,
            transient: 420.,
            cubic: 1.2e8,
            limit_m: f64::INFINITY,
            floor: 0.,
            relax_s: 0.006,
            rate_s_m: 0.,
        };
        let flute_ref = |d: f64, m: f64| {
            let d = d.max(0.);
            (220. * d + 420. * (d - m) + 1.2e8 * d.powi(3)).max(0.)
        };
        // fs_biomech::digit (the guitar's), k for an index pad, h its depth.
        let (k, h) = (900., 0.0042);
        let guitar = Relaxing {
            relaxed: k,
            transient: 0.85 * k,
            cubic: 10. * k / (h * h),
            limit_m: f64::INFINITY,
            floor: 0.,
            relax_s: 0.009,
            rate_s_m: 0.,
        };
        let guitar_ref =
            |x: f64, m: f64| (k * (x * (1. + 10. * (x / h).powi(2)) + 0.85 * (x - m))).max(0.);
        // The duduk and whistle fingertip (crates/fs-wind-live/src/profile/player.rs),
        // a pressure: per unit area.
        let compliance: f64 = FINGERTIP.iter().map(|l| l.thickness_m / l.modulus_pa).sum();
        let fat = FINGERTIP[3].thickness_m;
        let duduk = Relaxing {
            relaxed: 1. / compliance,
            transient: 0.,
            cubic: 2. / (compliance * fat * fat),
            limit_m: f64::INFINITY,
            floor: 0.,
            relax_s: 1.,
            rate_s_m: 3.,
        };
        let duduk_ref =
            |d: f64, v: f64| d / compliance * (1. + 2. * (d / fat).powi(2)) * (1. + 3. * v).max(0.);
        for (d, m, v) in sweep() {
            assert!(
                close(cello.force(d, m, 0.), cello_ref(d, m), 1e-13),
                "cello d={d} m={m}"
            );
            assert!(
                close(flute.force(d, m, 0.), flute_ref(d, m), 1e-13),
                "flute d={d} m={m}"
            );
            if d < h {
                assert!(
                    close(guitar.force(d, m, 0.), guitar_ref(d, m), 1e-13),
                    "guitar d={d} m={m}"
                );
            }
            assert!(
                close(duduk.force(d, d, v), duduk_ref(d, v), 1e-13),
                "duduk d={d} v={v}"
            );
        }
    }

    // G1: the copies advanced the memory with three different discretizations
    // of dm/dt = (d - m)/tau: trapezoidal (cello), backward Euler (guitar),
    // forward Euler (flute). The exact update is their common limit: the
    // trapezoid converges at second order, the two Euler forms at first.
    #[test]
    fn g1_exact_relaxation_is_the_limit_of_the_discrete_updates() {
        let pad = Relaxing {
            relaxed: 260.,
            transient: 468.,
            cubic: 0.,
            limit_m: f64::INFINITY,
            floor: 0.,
            relax_s: 0.012,
            rate_s_m: 0.,
        };
        let (tau, d, t): (f64, f64, f64) = (0.012, 0.002, 0.03);
        let exact = d * (1. - (-t / tau).exp());
        let err = |n: usize, kind: u8| {
            let dt = t / n as f64;
            let mut m = 0.;
            for _ in 0..n {
                m += match kind {
                    0 => (d - m) * dt / (tau + dt / 2.),
                    1 => (d - m) * dt / (tau + dt),
                    _ => dt * (d - m) / tau,
                };
            }
            (m - exact).abs()
        };
        let mut m = 0.;
        for _ in 0..7 {
            m = pad.relax(m, d, t / 7.);
        }
        assert!(close(m, exact, 1e-14));
        for (kind, order) in [(0u8, 2.), (1, 1.), (2, 1.)] {
            let ratio = err(200, kind) / err(400, kind);
            assert!(
                (ratio.log2() - order).abs() < 0.1,
                "kind {kind} ratio {ratio}"
            );
        }
    }

    // G3, not musical: a pad squeezed in a cycle on a flat plate dissipates
    // energy through its relaxing part, and only through it.
    #[test]
    fn g3_a_load_cycle_on_a_plate_dissipates_only_through_relaxation() {
        let work = |transient: f64| {
            let pad = Relaxing {
                relaxed: 260.,
                transient,
                cubic: 7.2e7,
                limit_m: 0.006,
                floor: 0.04,
                relax_s: 0.012,
                rate_s_m: 0.,
            };
            let (n, period) = (20000, 0.05);
            let dt = period / n as f64;
            let depth =
                |i: usize| 0.001 + 0.0008 * (2. * std::f64::consts::PI * i as f64 / n as f64).sin();
            let mut m = depth(0);
            // Settle, then integrate F dd over one more cycle.
            for i in 0..n {
                m = pad.relax(m, depth(i), dt);
            }
            let mut w = 0.;
            for i in 0..n {
                let (a, b) = (depth(i), depth(i + 1));
                let f0 = pad.force(a, m, 0.);
                m = pad.relax(m, 0.5 * (a + b), dt);
                let f1 = pad.force(b, m, 0.);
                w += 0.5 * (f0 + f1) * (b - a);
            }
            w
        };
        assert!(work(468.) > 1e-6, "a relaxing pad must dissipate");
        assert!(work(0.).abs() < 1e-9, "an elastic pad returns what it took");
    }

    // G3, not musical: under a constant load the pad creeps monotonically
    // towards the depth at which the relaxed pad carries that load.
    #[test]
    fn g3_constant_load_creeps_to_the_relaxed_depth() {
        let pad = Relaxing {
            relaxed: 260.,
            transient: 468.,
            cubic: 7.2e7,
            limit_m: 0.006,
            floor: 0.04,
            relax_s: 0.012,
            rate_s_m: 0.,
        };
        let load = 2.0;
        let solve = |m: f64| {
            let (mut lo, mut hi) = (0., 0.006);
            for _ in 0..200 {
                let x = 0.5 * (lo + hi);
                if pad.force(x, m, 0.) < load {
                    lo = x;
                } else {
                    hi = x;
                }
            }
            0.5 * (lo + hi)
        };
        let mut m = 0.;
        let mut last = 0.;
        for _ in 0..2000 {
            let d = solve(m);
            assert!(d >= last - 1e-15);
            last = d;
            m = pad.relax(m, d, 1e-4);
        }
        assert!(close(last, pad.relaxed_depth(load), 1e-6));
    }
}
