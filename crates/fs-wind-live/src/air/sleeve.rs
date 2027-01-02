//! Breathing of an open-ended pressure vessel. A tube, a pressure
//! transducer housing and an acoustic horn all exchange p dV work
//! through the same boundary. Like fs-duct's nonlinear bore shell,
//! hold the *coupled midpoint* pressure over the oscillator step.
//! Here the gas is the staggered line including its thermal histories.
use super::TAU;
use crate::profile::RingStock;
use crate::{DT, Setup, Voice};
use fs_math::spring_damper::spring_damper_step;

impl RingStock {
    // In plane stress, equilibrium gives u = A t^n + B t^-n with
    // t = radius / r and n² = E_hoop/E_radial. Unit internal pressure,
    // traction-free outside. Return inner compliance (m/Pa) and Rayleigh
    // mass per inner area (kg/m²), integrating the squared shape through
    // the wall. For n=1 the last term is logarithmic (Lamé cylinder).
    fn radial_mode(self, r: f64, outer: f64) -> Option<(f64, f64)> {
        let n = (self.hoop / self.radial).sqrt();
        let h = n / self.hoop;
        if !(outer > r && r > 0. && h > self.cross.abs() && self.loss >= 0.) {
            return None;
        }
        let l = (outer / r).ln();
        let span = (2. * n * l).exp_m1();
        let a = h + self.cross;
        let b = (h - self.cross) * (1. + span);
        let compliance = r * (a + b) / span;
        let integral = |p: f64| if p == 0. { l } else { (p * l).exp_m1() / p };
        let mass = self.density
            * r
            * (a * a * integral(2. + 2. * n)
                + 2. * a * b * integral(2.)
                + b * b * integral(2. - 2. * n))
            / (a + b).powi(2);
        (mass > 0. && mass.is_finite() && compliance > 0. && compliance.is_finite())
            .then_some((compliance, mass))
    }
}

pub(super) struct Ring {
    x: f64,
    v: f64,
    k: f64,
    gas: f64,
    xp: f64,
    xv: f64,
    vp: f64,
    vv: f64,
}

impl Ring {
    fn new(stock: RingStock, r: f64, outer: f64, gas: f64, dt: f64) -> Option<Self> {
        let (compliance, mass) = stock.radial_mode(r, outer)?;
        let k = 1. / compliance;
        let w2 = k / mass;
        let advance = |x, v| spring_damper_step(x, v, w2, stock.loss * w2.sqrt(), dt).ok();
        let a = advance(1., 0.)?;
        let b = advance(0., 1.)?;
        // Eliminate the pressure reaction -gas * dx/2 from the exact
        // held-force map. No explicit lag, including above Nyquist.
        let step = compliance * (1. - a.pos);
        let divisor = 1. + 0.5 * gas * step;
        let vp = -compliance * a.vel / divisor;
        Some(Self {
            x: 0.,
            v: 0.,
            k,
            gas,
            xp: step / divisor,
            xv: b.pos / divisor,
            vp,
            vv: b.vel - 0.5 * gas * vp * b.pos,
        })
    }

    #[inline]
    pub(super) fn load(&mut self, p: f64, dp: f64) -> f64 {
        let drive = p + 0.5 * dp - self.k * self.x;
        let dx = self.xp * drive + self.xv * self.v;
        self.v = self.vp * drive + self.vv * self.v;
        self.x += dx;
        dp - self.gas * dx
    }
}

impl Voice {
    /// Bind a jacket from `start` through the last interior station.
    /// The unlined inlet and terminal radiation plane remain unchanged.
    /// Outside contour is [distance, radius] in metres, strictly ordered.
    pub fn sleeved(
        setup: Setup,
        stock: RingStock,
        start: f64,
        outside: &[[f64; 2]],
    ) -> Option<Self> {
        Self::sectioned(setup, |_| stock, start, outside)
    }

    /// The same pressure vessel assembled from sections of different
    /// materials. Select the stock at each pressure station, in metres.
    pub fn sectioned(
        setup: Setup,
        stock: impl Fn(f64) -> RingStock,
        start: f64,
        outside: &[[f64; 2]],
    ) -> Option<Self> {
        let mut voice = Self::new(setup).ok()?;
        let profile = &voice.geometry;
        let column = &mut voice.column;
        let cells = column.edges.len();
        let dx = profile.length / cells as f64;
        let first = (start / dx).ceil() as usize;
        if !(first >= column.drive.len()
            && first < cells
            && outside.first()?[0] <= start
            && outside.last()?[0] >= profile.length)
            || outside
                .iter()
                .any(|&[x, y]| !x.is_finite() || !y.is_finite() || y <= 0.)
            || outside.windows(2).any(|w| w[0][0] >= w[1][0])
        {
            return None;
        }
        for i in first..cells {
            let x = i as f64 * dx;
            let j = outside.partition_point(|p| p[0] <= x);
            let [[x0, a], [x1, b]] = [outside[j - 1], outside[j]];
            let outer = a + (b - a) * ((x - x0) / (x1 - x0));
            let volume = profile.integrals(x - 0.5 * dx, x + 0.5 * dx).0;
            let r = (volume / (super::PI * dx)).sqrt();
            let gas = column.nodes[i].gain * (TAU * r * dx) / DT;
            column.rings.push(Ring::new(stock(x), r, outer, gas, DT)?);
        }
        Some(voice)
    }

    /// Inner surface displacement and speed (m, m/s), positive outwards.
    pub fn wall_motion(&self, i: usize) -> Option<[f64; 2]> {
        let column = &self.column;
        let start = column.edges.len() - column.rings.len();
        column.rings.get(i.checked_sub(start)?).map(|r| [r.x, r.v])
    }
}

#[test]
fn g1_sealed_pressure_cell() {
    // Isotropic unlined cylinder under a pressure step. Compare static
    // expansion with Lamé, then seal an inviscid charge inside. The
    // lossless vessel and gas cannot gain or lose mechanical energy.
    let mut stock = RingStock::yellow_gold().unwrap();
    stock.loss = 0.;
    let (r, outer) = (0.01, 0.015);
    let (u, mass) = stock.radial_mode(r, outer).unwrap();
    assert!((u / (r * (2.6 + 0.35) / 80e9) - 1.).abs() < 1e-13);
    let gas = 2. * 1.4e5 / r;
    let mut ring = Ring::new(stock, r, outer, gas, DT).unwrap();
    let mut p = 3000.;
    let start = p * p / gas;
    for _ in 0..10000 {
        p += ring.load(p, 0.);
        let total = p * p / gas + mass * ring.v * ring.v + ring.x * ring.x / u;
        assert!((total / start - 1.).abs() < 1e-11);
        assert!((p + gas * ring.x - 3000.).abs() < 1e-8);
    }
    assert!(ring.x.abs() > 1e-14);
}

#[cfg(feature = "fine-grid")]
#[test]
fn g3_material_changes_the_pressure_seen_by_the_same_valve() {
    let setup = Setup {
        description: crate::profile::CONSERVATOIRE_WET,
        tapered_reed: false,
        separated_jet: true,
        side_loss: true,
        ..Setup::default()
    };
    let run = |stock| {
        let mut tube = Voice::sleeved(setup, stock, 0.072, &[[0., 0.012], [0.648, 0.024]]).unwrap();
        assert_eq!(tube.wall_motion(0), None);
        assert_eq!(tube.wall_motion(crate::CELLS), None);
        tube.gesture(7696384, 7900., 0.00036, 0.).unwrap();
        let mut excursion = 0_f64;
        let mut samples = Vec::new();
        for _ in 0..1200 {
            let s = tube.sample().unwrap();
            excursion = excursion.max(tube.wall_motion(crate::CELLS / 2).unwrap()[0].abs());
            samples.push([s.inlet, s.microphone]);
        }
        (excursion, samples)
    };
    let (soft, wood) = run(RingStock::GRENADILLA);
    let (hard, gold) = run(RingStock::yellow_gold().unwrap());
    assert!(soft > hard && hard > 0.);
    for port in 0..2 {
        assert!(wood.iter().zip(&gold).any(|(a, b)| a[port] != b[port]));
    }
}
