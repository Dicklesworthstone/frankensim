//! One handle shared by up to four crossings. Geometry and recruitment
//! come from the host. The fingers continue moving when the handle lifts.
use crate::assembly::Assembly;
use fs_biomech::press::grasp::Handle;
use fs_biomech::press::{Finger, HAND_MM, Mechanics, Motion};

pub const VALUES: usize = 38;

#[derive(Clone, Copy)]
struct Site {
    digit: Finger,
    system: Mechanics,
    across: f64,
    down: f64,
}

impl Site {
    fn read(index: usize, row: &[f64]) -> Option<Self> {
        let across = row[0];
        let down = row[1];
        if !(0.0..0.1).contains(&across) || !(0.0..0.1).contains(&down) {
            return None;
        }
        let card = std::array::from_fn(|j| HAND_MM[index][j] * 0.001);
        // A zero site and zero eccentricity select the terminal pad.
        // A partial site still goes through the middle-link checks.
        let middle = (index != 4 && (row[2] != 0. || row[3] != 0.)).then(|| [row[2], row[3]]);
        let digit = Finger::from_card(card, middle, index == 4)?;
        let system = digit.mechanics(across, down)?;
        Some(Self {
            digit,
            system,
            across,
            down,
        })
    }

    fn readout(self, state: &Motion, force: f64) -> Option<[f32; 9]> {
        let q = self.digit.pose(self.across, self.down + state.y)?;
        let mut target = [0.; 9];
        target[..3].copy_from_slice(&q.map(|x| x as f32));
        target[3] = state.y.max(0.) as f32;
        target[4] = force as f32;
        target[5..9].copy_from_slice(&state.tension.map(|x| x as f32));
        target.iter().all(|x| x.is_finite()).then_some(target)
    }
}

#[derive(Clone, Default)]
struct Hold {
    digits: [Motion; 4],
    thumbs: [Motion; 2],
    channels: [[f32; 9]; 6],
    requested: f64,
    applied: f64,
}

pub struct Grip {
    handle: Handle,
    sites: [Site; 6],
    preload: [f64; 4],
    weight: f64,
    balance: f64,
    arm: [f64; 4],
    pub from_handle: bool,
    pub anticipate: bool,
    // Wrist speed divided by the largest plane interval, and the
    // additional reach beyond the opposing thumb (m).
    sweep: Option<(f64, f64)>,
    limit: f64,
    opposition: [f64; 2],
    angle: [f64; 4],
    budget: f64,
    initial: Hold,
    hold: Hold,
}

impl Grip {
    pub fn read(card: &[f64], assembly: &Assembly, from_handle: bool) -> Option<Self> {
        if card.len() != VALUES || card.iter().any(|x| !x.is_finite()) {
            return None;
        }
        let [weight, balance, thumb, limit, rest, share] = card[..6].try_into().ok()?;
        let length = assembly.strip.length;
        if !(0.0..=5.).contains(&weight)
            || !(0.0..length).contains(&balance)
            || !(0.0..=0.04).contains(&thumb)
            || !(0.01..=2.).contains(&limit)
            || !(0.0..=2.).contains(&rest)
            || !(0.0..=1.).contains(&share)
            || card[6..10].iter().any(|a| a.abs() > 1.57)
        {
            return None;
        }
        let row = |i: usize| &card[10 + 6 * i..16 + 6 * i];
        let sites = [
            Site::read(4, &card[34..36])?,
            Site::read(0, row(0))?,
            Site::read(1, row(1))?,
            Site::read(2, row(2))?,
            Site::read(3, row(3))?,
            Site::read(4, &card[36..38])?,
        ];
        let handle = Handle(std::array::from_fn(|i| (sites[i + 1].system, row(i)[4])));
        let preload = std::array::from_fn(|i| row(i)[5]);
        if preload.iter().any(|x| !(0.0..=4.).contains(x))
            || handle.0.iter().any(|(_, d)| d.abs() > 0.12)
            || handle.0[0].1 < 0.02
            || handle.0[3].1 > -0.01
        {
            return None;
        }
        let mut grip = Self {
            handle,
            sites,
            preload,
            weight,
            balance,
            arm: assembly.wires.map(|w| {
                if from_handle {
                    w.offset - thumb
                } else {
                    length - w.offset - thumb
                }
            }),
            from_handle,
            anticipate: false,
            sweep: None,
            limit,
            opposition: [rest, share],
            angle: card[6..10].try_into().ok()?,
            budget: assembly.supports.load,
            initial: Hold::default(),
            hold: Hold::default(),
        };
        // Pick up and balance the handle before the first attack.
        for _ in 0..160 {
            grip.advance([0.; 4], [0.; 4], [0.; 2], 0., 0.)?;
        }
        grip.initial = grip.hold.clone();
        Some(grip)
    }

    pub fn reset(&mut self) {
        self.hold.clone_from(&self.initial);
    }

    fn bearing(&self, i: usize, position: f64) -> f64 {
        let travel = if self.from_handle {
            position
        } else {
            -position
        };
        self.arm[i] + travel
    }

    pub fn limit_crossing(&mut self, speed: f64, reach: f64) -> bool {
        let step = self
            .angle
            .windows(2)
            .map(|p| (p[1] - p[0]).abs())
            .fold(0., f64::max);
        let scaled = speed / step;
        if !scaled.is_finite() || scaled <= 0. || !(0.0..=0.2).contains(&reach) {
            return false;
        }
        self.sweep = Some((scaled, reach));
        true
    }

    /// Limit the tangential component of wrist velocity. Use the
    /// longest lever during a change, including a reversal of mounting.
    pub fn crossing_rate(&self, position: f64) -> f64 {
        let Some((scaled, reach)) = self.sweep else {
            return f64::INFINITY;
        };
        let radius = (0..4)
            .map(|i| self.bearing(i, position).abs())
            .fold(0., f64::max);
        scaled / (radius + reach)
    }

    /// Steady draw supported by the available moment. The player plans
    /// around the impedance of each speaking span, before attack accents
    /// or pressure controls. A heavy load nearer the free end slows the arm.
    pub fn cruise(&self, position: f64, drag: [f64; 4]) -> f64 {
        let slope = (0..4)
            .map(|i| drag[i] * self.bearing(i, position))
            .sum::<f64>();
        if slope > 0. {
            self.limit / slope
        } else {
            f64::INFINITY
        }
    }

    /// Track the moving bearing at the same 1 kHz as the muscle commands.
    /// The wrist holds the handle in flight. It cannot pull on a crossing.
    pub fn advance(
        &mut self,
        goals: [f64; 4],
        preparation: [f64; 4],
        [position, future]: [f64; 2],
        roll: f64,
        opposite: f64,
    ) -> Option<()> {
        let k = (roll as usize).min(2);
        let angle = self.angle[k] + (self.angle[k + 1] - self.angle[k]) * (roll - k as f64);
        let weight = self.weight * angle.cos();
        let moment = weight * self.balance;
        // Anticipatory muscle action has no bearing reaction in flight.
        let requested = goals.iter().sum();
        let demand = if self.anticipate && requested == 0. {
            preparation
        } else {
            goals
        };
        // The recruited muscles act at the forecast lever arm. The
        // reaction must balance torque at the actual contact point.
        let torque = |at| (0..4).map(|i| demand[i] * self.bearing(i, at)).sum::<f64>();
        let current = torque(position);
        let wanted = if self.anticipate {
            torque(future)
        } else {
            current
        };
        let h = &mut self.hold;
        h.requested = requested;
        let drive = self
            .handle
            .recruit(wanted - moment, self.preload, self.limit);
        let grip = self.handle.advance(&mut h.digits, drive);
        let total = grip.pads.iter().map(|p| p.force).sum::<f64>() + weight;
        h.applied = if h.requested > 0. {
            let arm = current / h.requested;
            if arm <= 0. {
                return None;
            }
            grip.load(moment, arm).min(self.budget).min(total)
        } else {
            0.
        };
        let [rest, share] = self.opposition;
        for (i, pad) in grip.pads.iter().enumerate() {
            h.channels[1 + i] = self.sites[1 + i].readout(&h.digits[i], pad.force)?;
        }
        for (j, (i, load)) in [(0, rest + share * opposite), (5, total - h.applied)]
            .into_iter()
            .enumerate()
        {
            h.thumbs[j].support(self.sites[i].system, load, 0.001);
            h.channels[i] = self.sites[i].readout(&h.thumbs[j], load)?;
        }
        Some(())
    }

    pub fn load(&self) -> f64 {
        self.hold.applied
    }

    pub fn readout(&self, out: &mut [f32; 68]) {
        let h = &self.hold;
        out[8..62].copy_from_slice(h.channels.as_flattened());
        out[62] = h.requested as f32;
        out[63] = h.applied as f32;
    }
}
