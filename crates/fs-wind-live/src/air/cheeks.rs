//! Couple a posterior tongue seal to one edge of the acoustic duct.
use super::quadratic;
#[cfg(any(feature = "fine-grid", test))]
use fs_biomech::airway::{BuccalReservoir, buccal};

#[derive(Clone, Copy)]
pub(super) struct Seal {
    pub index: usize,
    loss: f64,
    shut: bool,
}

impl Seal {
    pub const OPEN: Self = Self {
        index: usize::MAX,
        loss: 0.,
        shut: false,
    };

    pub fn new(index: usize, area: f64, half_density: f64, closure: f64) -> Self {
        if closure == 0. {
            return Self::OPEN;
        }
        let shut = closure >= 1.;
        let loss = if shut {
            0.
        } else {
            let contraction = closure / (1. - closure);
            half_density * (contraction / area).powi(2)
        };
        Self { index, loss, shut }
    }

    // Implicit loss at the new flux so an occluded port goes to rest,
    // without trapezoidal sign alternation at infinite resistance.
    pub fn change(self, flow: f64, gain: f64, free: f64) -> f64 {
        if self.shut {
            return -flow;
        }
        quadratic(flow + free, 1., gain * self.loss) - flow
    }
}

/// The player trace uses mL and mL/s. A squeeze is positive here.
#[cfg(feature = "fine-grid")]
pub(super) fn probe(wall: &BuccalReservoir, through: f64) -> [f64; 6] {
    [
        buccal::AREA * wall.position * 1e6,
        -buccal::AREA * wall.speed * 1e6,
        wall.closure,
        through * 1e6,
        wall.intake * 1e6,
        wall.used * 1e6,
    ]
}

#[cfg(feature = "fine-grid")]
impl super::Airways {
    /// A paused, quiet airway has no through flow. Integrate just the
    /// reservoir's resting half-rate nasal intake, up to a full breath.
    pub(crate) fn quiet_intake(&mut self, dt: f64) {
        if let Some(tract) = &mut self.models[super::Voicing::Open as usize]
            && let Some(c) = &mut tract.pocket
        {
            let volume = (0.5 * buccal::INSPIRATION * dt).min(c.used);
            c.intake = volume / dt;
            c.used -= volume;
        }
    }
}

#[test]
fn g3_inflated_cheeks_add_air_compliance_at_the_reed_port() {
    use super::{Gas, Tract, Voicing};
    let gas = Gas::room();
    let dt = crate::DT;
    // Start at force balance, then drive the wall both ways. The reed
    // draw and the change in volume share one pressure increment.
    for (position, force) in [
        (0., 0.),
        (0.010, 0.),
        (0.014, 0.),
        (0.010, 1.),
        (0.010, -1.),
    ] {
        let mut tract = Tract::new(gas, dt, Voicing::Open, true).unwrap();
        let cell = tract.cells[tract.outlet].gain;
        tract.pocket = Some(BuccalReservoir {
            position,
            reference: (buccal::STIFFNESS * position + force) / buccal::AREA,
            inflation: 1.,
            ..BuccalReservoir::default()
        });
        let (free, z) = tract.prepare(dt);
        let dx = dt * dt * force / buccal::MASS;
        let compliance = dt / cell + (position + 0.5 * dx) * buccal::AREA / gas.bulk;
        let draw = 40e-6;
        let dp = -(dt * draw + dx * buccal::AREA) / compliance;
        assert!((free - z * draw - 0.5 * dp).abs() < 1e-10);
        tract.accept(draw);
        assert!((tract.cells[tract.outlet].y - dp).abs() < 1e-10);
    }
}
