//! Finite vital capacity and inverse dynamics of a pressure-controlled
//! respiratory pump. SI units. Pressure is the requested mean oral pressure,
//! not the acoustic fluctuation (the tract already solves that).
const H: f64 = 1. / super::SAMPLE_RATE as f64;
const CAPACITY: f64 = 0.005;
const COMPLIANCE: f64 = 0.0001 / 98.0665;
const RESISTANCE: f64 = 150_000.;

pub(super) struct Pump {
    reserve: f64,
    flow: f64,
    quiet: f64,
    recoil: f64,
    muscle: f64,
}

impl Pump {
    pub fn full() -> Self {
        Self {
            reserve: CAPACITY,
            flow: 0.,
            quiet: 0.,
            recoil: 0.,
            muscle: 0.,
        }
    }

    // Recoil crosses zero at functional residual capacity (assumed
    // 1.4 L above residual volume). At low lung volume the available
    // expiratory pressure falls. Inverse control supplies the difference
    // between requested pressure and recoil up to this effort limit.
    pub fn ceiling(&self) -> f64 {
        (self.recoil + 8000. * (self.reserve / 0.001).min(1.) - RESISTANCE * self.flow).max(0.)
    }

    pub fn advance(
        &mut self,
        outflow: f64,
        inflow: f64,
        pressure: f64,
        rest: bool,
        row: &mut [f32],
    ) {
        // Once the scored breath and expiratory drive are both absent,
        // relax the inlet for quiet recovery. No nasal radiation model.
        self.quiet = if rest && pressure == 0. && inflow == 0. {
            (self.quiet + H).min(0.5)
        } else {
            0.
        };
        let recovery =
            ((self.quiet - 0.15) / 0.35).max(0.) * ((CAPACITY - self.reserve) / 0.24).min(0.0018);
        let net = outflow - inflow - recovery;
        self.reserve = (self.reserve - H * net).clamp(0., CAPACITY);
        self.flow += H / 0.01 * (net - self.flow);
        self.recoil = (self.reserve - 0.0014) / COMPLIANCE;
        // Signed muscle pressure. During inspiration the inlet loss
        // loads the inspiratory muscles in addition to elastic recoil.
        let suction = 0.5 * super::profile::Gas::room().density * (inflow / 0.000065).powi(2);
        self.muscle = pressure - suction + RESISTANCE * self.flow - self.recoil;
        // 60% of volume change through a 300 cm² effective piston,
        // the balance by expansion of the rib cage.
        row.copy_from_slice(&[
            self.reserve as f32,
            self.flow as f32,
            self.recoil as f32,
            self.muscle as f32,
            (0.60 * self.reserve / 0.03) as f32,
        ]);
    }
}

/// Short tongue blade backed by muscle, opposed by the reed. The
/// actuator moves to a preload determined by the requested contact
/// force. A finite free approach and a pull-only return after release.
#[derive(Default)]
pub(super) struct Articulator {
    x: f64,
    v: f64,
}

impl Articulator {
    pub fn advance(&mut self, demand: f64, limit: f64, row: &mut [f32]) -> f64 {
        const FREE: f64 = 0.002;
        const K: f64 = 450.;
        const CONTACT: f64 = 800.;
        const M: f64 = 0.0015;
        let goal = if demand > 0. {
            FREE + demand * (1. / K + 1. / CONTACT)
        } else {
            0.
        };
        let compression = (self.x - FREE).max(0.);
        let k = if compression > 0. { K + CONTACT } else { K };
        let damping = 2. * (M * k).sqrt();
        let f = K * (goal - self.x) - CONTACT * compression - damping * self.v;
        self.v += H * f / M;
        self.x += H * self.v;
        let force = (CONTACT * (self.x - FREE)).clamp(0., limit);
        row.copy_from_slice(&[self.x as f32, self.v as f32, force as f32]);
        force
    }
}
