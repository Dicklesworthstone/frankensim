//! Respiratory pump and soft contact at a mouthpiece, e.g. a spirometer.
//! SI. The caller supplies pressure effort and returns the *actual* flow
//! leaving the mouth. There is no prescribed air use or sound envelope.

/// Volumes above residual. Resistances in Pa s/m³, compliance in m³/Pa.
#[derive(Clone, Copy)]
pub struct Chest {
    pub capacity: f64,
    pub initial: f64,
    pub resting: f64,
    pub compliance: f64,
    pub left_fraction: f64,
    pub resistance: [f64; 2],
    pub diaphragm_fraction: f64,
    pub diaphragm_area: f64,
}

/// Shared adult values for a breathing exercise, spirometer or bite valve.
/// Callers choose the initial inspiration and oral posture for their task.
pub struct AdultAirway {
    pub chest: Chest,
    pub mandible_lever_m: f64,
    pub tongue_rest_gap_m: f64,
    /// Transverse span of the mobile tongue in metres.
    pub tongue_width_m: f64,
    pub corner_width_m: f64,
    /// Time constant (s) of the chest when the muscles that hold a breath
    /// let go. Then the narrowest sections (m²) of a throat opened for a
    /// quick breath and of the vocal folds while air is let out.
    pub release_s: f64,
    pub open_throat_m2: f64,
    pub open_folds_m2: f64,
}

impl AdultAirway {
    /// Read the numeric leaves of the embedded anatomy card once at setup.
    pub fn load() -> Option<Self> {
        let card = include_str!("../../../data/anatomy/human/airway.json");
        let scalar = |key: &str| -> Option<f64> {
            card.lines().find_map(|line| {
                let (name, value) = line.split_once(':')?;
                if name.trim().trim_matches('"') != key {
                    return None;
                }
                value.trim().trim_end_matches(',').parse().ok()
            })
        };
        let chest = Chest {
            capacity: scalar("vital_capacity_m3")?,
            initial: scalar("initial_m3")?,
            resting: scalar("resting_m3")?,
            compliance: scalar("compliance_m3_per_cmH2O")? / 98.0665,
            left_fraction: scalar("left_fraction")?,
            resistance: [
                scalar("left_resistance_Pa_s_m3")?,
                scalar("right_resistance_Pa_s_m3")?,
            ],
            diaphragm_fraction: scalar("diaphragm_fraction")?,
            diaphragm_area: scalar("diaphragm_area_m2")?,
        };
        Some(Self {
            chest,
            mandible_lever_m: scalar("mandible_lever_m")?,
            tongue_rest_gap_m: scalar("tongue_rest_gap_m")?,
            tongue_width_m: scalar("tongue_width_m")?,
            corner_width_m: scalar("corner_width_m")?,
            release_s: scalar("release_s")?,
            open_throat_m2: scalar("open_throat_m2")?,
            open_folds_m2: scalar("open_folds_m2")?,
        })
    }
}

#[derive(Clone)]
pub struct Thorax {
    card: Chest,
    resistance: f64,
    expiratory_effort: f64,
    compensation_pa: f64,
    pub left: f64,
    pub right: f64,
    pub recoil: f64,
    pub muscle: f64,
    pub net: f64,
}

impl Thorax {
    pub fn new(card: Chest) -> Option<Self> {
        let [rl, rr] = card.resistance;
        if !(0.002..=0.01).contains(&card.capacity)
            || !(0.0004..card.capacity).contains(&card.resting)
            || !(0.0..=card.capacity).contains(&card.initial)
            || !(2e-7..=5e-6).contains(&card.compliance)
            || !(0.25..=0.75).contains(&card.left_fraction)
            || !(20_000.0..=2e6).contains(&rl)
            || !(20_000.0..=2e6).contains(&rr)
            || !(0.0..=1.).contains(&card.diaphragm_fraction)
            || !(0.01..=0.08).contains(&card.diaphragm_area)
        {
            return None;
        }
        Some(Self {
            card,
            resistance: rl * rr / (rl + rr),
            expiratory_effort: 8000.,
            // Begin in balance against the inflated chest.
            compensation_pa: (card.resting - card.initial) / card.compliance,
            left: card.left_fraction * card.initial,
            right: (1. - card.left_fraction) * card.initial,
            recoil: (card.initial - card.resting) / card.compliance,
            muscle: 0.,
            net: 0.,
        })
    }

    /// Initialise from static maximal expiratory mouth pressure (Pa)
    /// at total lung capacity. Recoil already contributes to this
    /// measurement. Use only the remaining muscle pressure as effort.
    pub fn from_mep(card: Chest, pressure: f64) -> Option<Self> {
        let mut thorax = Self::new(card)?;
        let effort = pressure - (card.capacity - card.resting) / card.compliance;
        if !effort.is_finite() || effort <= 0. {
            return None;
        }
        thorax.expiratory_effort = effort;
        Some(thorax)
    }

    pub fn descent(&self) -> f64 {
        self.card.diaphragm_fraction * (self.left + self.right - self.card.resting)
            / self.card.diaphragm_area
    }

    /// Approaching residual volume limits available expiratory pressure.
    pub fn limit(&self) -> f64 {
        let support = ((self.left + self.right) / 0.001).clamp(0., 1.);
        (self.recoil + self.expiratory_effort * support - self.resistance * self.net).max(0.)
    }

    /// How fast (Pa/s) the pressure in the mouth can fall when the muscles
    /// that breathe out let go of `from_pa`. Fresh abdominal muscles lose
    /// 7.1 % of their peak pressure in 10 ms at the fastest (SD 0.8, five
    /// subjects, sharp efforts against a 3 mm orifice; Kyroussis and others,
    /// Thorax 51, 510, 1996). A share of the peak, not a fixed rate. It does
    /// not include a brake by the muscles that breathe in.
    pub fn fastest_fall(from_pa: f64) -> f64 {
        7.1 * from_pa
    }

    /// Pressure error (Pa) on the next expiratory stroke. The reference
    /// effort is a pressure *in addition* to holding the volume at rest.
    /// The opposing muscle group adapts to elastic and resistive load:
    /// tau dc/dt = (R Q - recoil) - c. Backward Euler, once per completed
    /// flow interval, including while filling. Use seconds, dt > 0 and
    /// tau >= 0. A zero time constant is ideal pressure control.
    ///
    /// Add this signed error to the effort and apply `limit` to the sum.
    /// The acute pressure loss across any external port belongs to that
    /// port, not to the two parallel lung resistances here.
    pub fn compensate(&mut self, dt: f64, tau: f64) -> f64 {
        let load = self.resistance * self.net - self.recoil;
        if tau == 0. {
            self.compensation_pa = load;
        } else {
            self.compensation_pa += dt / (tau + dt) * (load - self.compensation_pa);
        }
        self.compensation_pa - load
    }

    /// Positive root of s = R Q + rho/2 (Q/CdA)^2 for an inspiratory effort
    /// in Pa. The two corners of the mouth have total area in m².
    pub fn inspiration(&self, effort: f64, area: f64) -> f64 {
        if effort <= 0. || area <= 0. {
            return 0.;
        }
        let available = ((self.card.capacity - self.left - self.right) / 0.00055).clamp(0., 1.);
        self.through(effort.min(available * 5000.), area)
    }

    /// Flow (m³/s) out of a chest that lets go through an opening (m²).
    /// Above its resting volume it falls back by itself, with the time
    /// constant `tau` (s) of a passive expiration, in which the muscles
    /// that held it still give way. A narrow opening lets out only what
    /// the recoil drives through it. At rest nothing leaves.
    pub fn relaxation(&self, tau: f64, area: f64) -> f64 {
        let over = self.left + self.right - self.card.resting;
        if over <= 0. || area <= 0. {
            return 0.;
        }
        self.through(over / self.card.compliance, area)
            .min(over / tau)
    }

    /// Positive root of s = R Q + rho/2 (Q/CdA)^2, for s and area above 0.
    fn through(&self, s: f64, area: f64) -> f64 {
        let r = self.resistance;
        2. * s / (r + (r * r + 2. * 1.204 * s / (0.65 * area).powi(2)).sqrt())
    }

    /// Two compliant compartments with a common pleural pressure, which
    /// cancels in the flow split. Outflow and inspired flow are in m³/s.
    /// Inspired flow below zero is air let out past the opening of `area`.
    pub fn advance(&mut self, dt: f64, out: f64, incoming: f64, head: f64, area: f64) {
        let a = self.card;
        let [rl, rr] = a.resistance;
        let q = out - incoming;
        let l = (self.left / a.left_fraction - a.resting) / a.compliance;
        let r = (self.right / (1. - a.left_fraction) - a.resting) / a.compliance;
        let ql = (l - r + rr * q) / (rl + rr);
        self.left -= dt * ql;
        self.right -= dt * (q - ql);
        self.recoil = (l * rr + r * rl) / (rl + rr);
        self.net += dt / 0.010 * (q - self.net);
        let speed = incoming / (0.65 * area.max(1e-6));
        let suction = 0.5 * 1.204 * (speed * speed.abs());
        self.muscle = head - suction + self.resistance * self.net - self.recoil;
    }
}

/// Bound a positive draw into a reservoir of remaining volume `missing`
/// (m³) with acceleration `rate` (m³/s²). A linear ramp from Q to zero
/// draws Q²/(2a). Use its mean over this step or the remaining volume on
/// the last step. A narrower passage may always reduce the flow sooner.
pub fn bounded_draw(request: f64, previous: f64, missing: f64, rate: f64, dt: f64) -> f64 {
    let q = request.min(previous + rate * dt);
    if q <= 0. || missing <= 0. {
        return 0.;
    }
    let stop = (2. * rate * missing).sqrt();
    let limit = if stop > rate * dt {
        stop - 0.5 * rate * dt
    } else {
        missing / dt
    };
    q.min(limit)
}

/// Normal motion against a hard surface. Initial modulus from the
/// lower-lip aspiration study PMID 25186433. The upper lip is a proxy.
#[derive(Default)]
pub struct Lip {
    pub inward: f64,
    speed: f64,
    pub compression: f64,
    pub force: f64,
}

impl Lip {
    pub(crate) const AREA_M2: f64 = 0.018 * 0.005;
    pub(crate) const K: f64 = 33_700. * Self::AREA_M2 / 0.006;

    fn contact(&mut self, surface: f64) {
        self.compression = (self.inward - surface).max(0.);
        self.force = Self::K * self.compression;
    }

    pub fn step(&mut self, dt: f64, muscle: f64, surface: f64, mass: f64) {
        self.contact(surface);
        self.advance(dt, muscle - self.force, mass);
    }

    fn advance(&mut self, dt: f64, force: f64, mass: f64) {
        self.speed += dt * (force - 2.9 * self.speed) / mass;
        self.inward += dt * self.speed;
    }
}

#[derive(Default)]
pub struct Joint {
    pub x: f64,
    pub v: f64,
}

impl Joint {
    fn move_to(&mut self, dt: f64, goal: f64, mass: f64, spring: f64, force: f64) {
        let drag = 2. * (mass * spring).sqrt();
        self.v += dt * (spring * (goal - self.x) - drag * self.v + force) / mass;
        self.x += dt * self.v;
    }
}

/// The anterior tongue blade moves against the upper alveolar ridge.
/// The jaw opens about its hinge. Both lips bear on a rigid rim while
/// the corners can open for inspiration.
#[derive(Default)]
pub struct OralSeal {
    lever: f64,
    gap: f64,
    width: f64,
    corner: f64,
    preload: f64,
    pub jaw: Joint,
    pub tongue: Joint,
    pub upper: Lip,
    pub lower: Lip,
    /// Requested signed upward reaction on the supported rim (N).
    pub support: f64,
    pub contact: f64,
    pub airway: f64,
    pub corners: f64,
}

impl OralSeal {
    pub fn new(lever: f64, gap: f64, width: f64, corner: f64) -> Option<Self> {
        if !(0.07..=0.125).contains(&lever)
            || !(0.001..=0.012).contains(&gap)
            || !(0.008..=0.035).contains(&width)
            || !(0.004..=0.017).contains(&corner)
        {
            return None;
        }
        Some(Self {
            lever,
            gap,
            width,
            corner,
            ..Self::default()
        })
    }

    /// Positive effort exhales. Closure runs from zero to one.
    pub fn step(&mut self, dt: f64, effort: f64, closure: f64) {
        self.articulate(dt, effort, closure);
        let blowing = effort.max(0.);
        let drop = self.lever * self.jaw.x.sin();
        self.preload += dt * (0.47 + 0.00016 * blowing - self.preload) / 0.018;
        let force = self.preload - 0.000063 * blowing;
        // Include the attachment spring in the static force balance.
        // Increase the loaded side without releasing the central seal.
        let lift = self.support * (1. + 65. / Lip::K);
        self.upper.step(
            dt,
            force + (-lift).max(0.) - 65. * self.upper.inward,
            0.,
            0.002,
        );
        let root = 0.17 * drop;
        self.lower.step(
            dt,
            force + lift.max(0.) + 65. * (root - self.lower.inward),
            root,
            0.0025,
        );
        self.upper.contact(0.);
        self.lower.contact(root);
    }

    // Only the rim-supported case above uses a hard backing at each lip.
    fn articulate(&mut self, dt: f64, effort: f64, closure: f64) {
        let blowing = effort.max(0.);
        let inhaling = (-effort).max(0.);
        let open = (inhaling / 800.).min(1.);
        self.jaw.move_to(dt, 0.105 * open, 0.00048, 4.8, 0.);
        let drop = self.lever * self.jaw.x.sin();
        let part = (inhaling / 600.).min(1.);
        self.corners = 2. * self.corner * drop * part * part * (3. - 2. * part);
        // During inspiration relax the elevated blade toward the lower
        // dental arch. The moving floor already accounts for 28% of
        // incisor travel. The blade itself can follow the other 72%.
        let clearance = self.gap + 0.28 * drop;
        let reaction = |x: f64| 850. * (x - clearance).max(0.);
        let goal = self.gap * closure + 0.00055 * ((closure - 0.985) / 0.015).max(0.)
            - 0.72 * drop * open * (1. - closure);
        self.tongue.move_to(
            dt,
            goal,
            0.0015,
            540.,
            -reaction(self.tongue.x) - 0.000035 * blowing * closure,
        );
        // Report the reaction at the same instant as the reported gap.
        self.contact = reaction(self.tongue.x);
        self.airway = self.width * (clearance - self.tongue.x).max(0.);
    }

    // Equal volume rates through the blade and the downstream outlet
    // divide the available head in proportion to 1 / (Cd A)².
    fn downstream(&self, drive_pa: f64, outlet_m2: f64) -> f64 {
        let blade = 0.68 * self.airway;
        if blade <= 0. || drive_pa <= 0. {
            return 0.;
        }
        drive_pa * (blade / blade.hypot(outlet_m2)).powi(2)
    }

    /// One 4 kHz increment at a free slot. The caller supplies the lip
    /// separation braced against the blowing head. When the tongue takes
    /// part of that head, tissue recoil narrows the slot. Estimate a
    /// linear pressure fall over the 5 mm labial surface used in Lip::K.
    /// The central slot is separate from the inspiratory mouth corners.
    pub(crate) fn free_step(
        &mut self,
        drive_pa: f64,
        closure: f64,
        gap_m: f64,
        width_m: f64,
        cd: f64,
    ) -> (f64, f64) {
        let dt = 0.00025;
        self.articulate(dt, drive_pa, closure);
        let gap = gap_m - self.upper.inward - self.lower.inward;
        let p = self.downstream(drive_pa, cd * width_m * gap.max(0.));
        let load = 0.5 * 0.005 * width_m * (drive_pa.max(0.) - p);
        for (lip, mass) in [(&mut self.upper, 0.002), (&mut self.lower, 0.0025)] {
            lip.advance(dt, load - Lip::K * lip.inward, mass);
        }
        let gap = gap_m - self.upper.inward - self.lower.inward;
        (self.downstream(drive_pa, cd * width_m * gap.max(0.)), gap)
    }

    /// Equivalent area at the mouth-corner discharge coefficient (0.65).
    /// Inhaled air also has to pass the tongue (0.68). Quadratic pressure
    /// losses add in series. A closed blade or a closed lip stops the flow.
    pub fn intake_area(&self, corners: f64) -> f64 {
        if corners <= 0. || self.airway <= 0. {
            return 0.;
        }
        corners * self.airway / (self.airway.powi(2) + (0.65 / 0.68 * corners).powi(2)).sqrt()
    }

    pub fn seal(&self) -> f64 {
        (self.upper.force.min(self.lower.force) / 0.12).clamp(0., 1.)
    }
}

/// Estimated wall and muscle properties for the two cheeks together.
pub mod buccal {
    include!("../../../data/anatomy/human/buccal.rs");
}

/// Air stored behind the lips during a posterior tongue seal. Start at
/// rest with `default()`. Positive displacement expands the oral cavity.
/// The caller solves the pressure and the flow across the constriction.
#[derive(Default)]
pub struct BuccalReservoir {
    pub position: f64,  // m
    pub speed: f64,     // m/s
    pub reference: f64, // static pressure effort, Pa
    pub inflation: f64, // voluntary release of the brace, 0 to 1
    pub closure: f64,   // posterior seal, 0 to 1
    pub nostrils: f64,  // nasal effort, 0 to 1
    pub intake: f64,    // m³/s
    pub used: f64,      // m³ still to replenish
    pub muscle: f64,    // N, inward
}

impl BuccalReservoir {
    /// Apply a nonnegative pressure effort in Pa and three intentions
    /// (inflate, close, inhale) in [0, 1]. Both clocks use seconds.
    pub fn activate(&mut self, pressure: f64, controls: [f64; 3], dt: f64) {
        use buccal::*;
        let [inflate, close, sniff] = controls;
        self.reference = pressure;
        self.inflation += (inflate - self.inflation) * (dt / RELAXATION);
        self.closure += (close - self.closure).clamp(-SEAL_RATE * dt, SEAL_RATE * dt);
        self.nostrils += (sniff - self.nostrils).clamp(-NOSTRIL_RATE * dt, NOSTRIL_RATE * dt);
    }

    /// Supply the acoustic pressure relative to the effort (Pa) and the
    /// signed flow leaving the glottis (m³/s). Return wall flow into the
    /// cheeks (m³/s) and mid-step volume (m³) for the gas compliance.
    pub fn step(&mut self, p: f64, glottal: f64, dt: f64) -> (f64, f64) {
        use buccal::*;
        let preload = self.reference * AREA;
        // The buccinators can draw the wall in but cannot push it out.
        // A weak breath may fail to charge the reservoir.
        let brace = (1. - self.inflation) * BRACE * preload
            + self.inflation * (preload - STIFFNESS * CHARGE).max(0.);
        let elastic = STIFFNESS * self.position;
        let squeeze = (preload - elastic + SQUEEZE).max(0.);
        self.muscle = brace + (squeeze - brace) * self.closure;
        let damping = DAMPING[0] + DAMPING[1] * self.inflation * (1. - self.closure)
            - DAMPING[2] * self.closure;
        let port = self.wall(preload + AREA * p - elastic - self.muscle, damping, dt);

        // The nasal path opens during a complete seal or at rest.
        let inspiration = if self.closure >= 1. {
            self.nostrils
        } else if self.reference == 0. {
            0.5
        } else {
            0.
        };
        self.exchange(inspiration, glottal, dt);
        port
    }

    /// Open throat, closed nasal path. The two vestibular walls receive
    /// the local gauge pressure (Pa) and a common inward effort (N).
    /// The caller owns pulmonary exchange. Returns the same displaced
    /// flow (m³/s) and mid-step volume (m³) as the sealed-mouth path.
    pub fn distend(&mut self, gauge_pa: f64, tension_n: f64, dt: f64) -> (f64, f64) {
        use buccal::*;
        self.muscle = tension_n.max(0.);
        let drive = AREA * gauge_pa - STIFFNESS * self.position - self.muscle;
        self.wall(drive, DAMPING[0], dt)
    }

    fn wall(&mut self, drive: f64, damping: f64, dt: f64) -> (f64, f64) {
        use buccal::*;
        self.speed += dt * (drive - damping * self.speed) / MASS;
        let dx = (dt * self.speed).clamp(-self.position, STROKE - self.position);
        self.position += dx;
        self.speed = dx / dt;
        (AREA * self.speed, AREA * (self.position - 0.5 * dx))
    }

    /// Advance breathing during a silent pause with no outgoing flow.
    pub fn quiet_intake(&mut self, dt: f64) {
        self.exchange(0.5, 0., dt);
    }

    fn exchange(&mut self, inspiration: f64, glottal: f64, dt: f64) {
        let rate = buccal::INSPIRATION * buccal::NOSTRIL_RATE;
        let q = bounded_draw(
            buccal::INSPIRATION * inspiration,
            self.intake,
            self.used,
            rate,
            dt,
        );
        self.intake = q;
        self.used = (self.used + dt * (glottal - q)).max(0.);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_spirometer_volume_and_diaphragm_travel_match_the_draw() {
        let anatomy = AdultAirway::load().unwrap();
        let chest = anatomy.chest;
        let mut lungs = Thorax::new(chest).unwrap();
        let start = lungs.descent();
        for _ in 0..4800 {
            lungs.advance(1. / 4800., 0.0005, 0., 0., 0.);
        }
        assert!((lungs.left + lungs.right - (chest.initial - 0.0005)).abs() < 1e-14);
        assert!((start - lungs.descent() - 0.010).abs() < 1e-12);
        // The initial left fraction is 250/550, slightly above 0.45.
        // Recoil progressively shifts the flow back toward 0.45.
        let deficit = chest.left_fraction * (chest.initial - 0.0005) - lungs.left;
        let tau = chest.compliance * 0.45 * 0.55 * 550_000.;
        let expected = (250. / 550. - 0.45) * 0.0005 * tau * (1. - (-1. / tau).exp());
        assert!((deficit - expected).abs() < 5e-12);
    }

    #[test]
    fn g1_braced_volume_of_an_oral_pressure_trainer() {
        use buccal::*;
        let mut wall = BuccalReservoir::default();
        let dt = 1. / 48_000.;
        let mut v = 0.;
        for _ in 0..48_000 {
            let (q, mid) = wall.distend(1500., 3., dt);
            assert!((mid - (v + q * dt / 2.)).abs() < 1e-15);
            v += q * dt;
        }
        let expected = AREA * (1500. * AREA - 3.) / STIFFNESS;
        assert!((v - expected).abs() < 1e-14);
        assert_eq!((wall.intake, wall.used), (0., 0.));
    }

    #[test]
    fn g1_buccal_volume_and_nasal_refill_balance() {
        let dt = 1. / 48_000.;
        let mut wall = BuccalReservoir::default();
        let mut displaced = 0.;
        let mut deficit = 0.;
        for (close, flow) in [(0., 50e-6), (1., 0.)] {
            for _ in 0..24_000 {
                wall.activate(2200., [1., close, 1.], dt);
                let (into, mid) = wall.step(0., flow, dt);
                assert!((mid - (displaced + 0.5 * dt * into)).abs() < 1e-15);
                displaced += dt * into;
                deficit += dt * (flow - wall.intake);
                if wall.closure < 1. {
                    assert_eq!(wall.intake, 0.);
                }
                assert!(wall.muscle >= 0.);
            }
            assert!((wall.position * buccal::AREA - displaced).abs() < 1e-15);
            assert!((wall.used - deficit).abs() < 1e-15);
            if close == 0. {
                assert!(wall.position > 0.9 * buccal::CHARGE);
            }
        }
        assert!(wall.position < 0.5 * buccal::CHARGE);
        assert!(deficit.abs() < 1e-15);
    }

    #[test]
    fn g1_nasal_flow_brakes_before_the_end_of_the_refill() {
        // Triangular volume at the two rate-limited ends, with a
        // constant-flow interval in between. A sealed upper duct
        // admits a deeper draw than quiet rest.
        let dt = 1. / 48_000.;
        let rate = buccal::INSPIRATION * buccal::NOSTRIL_RATE;
        for seal in [false, true] {
            let mut wall = BuccalReservoir {
                used: 80e-6,
                nostrils: 1.,
                closure: f64::from(seal),
                reference: if seal { 1800. } else { 0. },
                ..BuccalReservoir::default()
            };
            let peak = buccal::INSPIRATION * if seal { 1. } else { 0.5 };
            let finish = wall.used / peak + peak / rate;
            let mut remaining = wall.used;
            for i in 0..9000 {
                let before = wall.intake;
                wall.step(0., 0., dt);
                let t = (i + 1) as f64 * dt;
                let expected = peak.min(rate * t).min(rate * (finish - t).max(0.));
                assert!((wall.intake - expected).abs() < 2. * rate * dt);
                assert!((wall.intake - before).abs() <= rate * dt + 1e-14);
                remaining -= wall.intake * dt;
                assert!((remaining - wall.used).abs() < 1e-15);
            }
            assert!(remaining.abs() < 1e-15);
            assert_eq!(wall.intake, 0.);
        }
    }

    #[test]
    fn g1_two_compartments_relax_at_constant_total_volume() {
        let card = Chest {
            capacity: 0.005,
            initial: 0.003,
            resting: 0.0014,
            compliance: 1e-6,
            left_fraction: 0.45,
            resistance: [300_000., 250_000.],
            diaphragm_fraction: 0.6,
            diaphragm_area: 0.03,
        };
        assert!(
            Thorax::new(Chest {
                initial: 0.009,
                ..card
            })
            .is_none()
        );
        let mut chest = Thorax::new(card).unwrap();
        chest.left += 0.0002;
        chest.right -= 0.0002;
        let tau = card.compliance * 0.45 * 0.55 * 550_000.;
        for _ in 0..9600 {
            chest.advance(1. / 48000., 0., 0., 0., 0.);
        }
        let expected = 0.45 * 0.003 + 0.0002 * (-0.2 / tau).exp();
        assert!((chest.left - expected).abs() < 6e-9);
        assert!((chest.left + chest.right - 0.003).abs() < 1e-15);
        assert!((chest.descent() - 0.032).abs() < 1e-12);
        assert_eq!(chest.inspiration(500., 0.), 0.);
    }

    #[test]
    fn g1_pressure_trainer_after_a_change_of_resistance() {
        // Pressure trainer, spirometer or demand valve. Impose a step
        // of mean flow at fixed volume and compare the discrete response
        // with the geometric decay of the uncompensated pressure loss.
        let card = AdultAirway::load().unwrap().chest;
        let [l, r] = card.resistance;
        let mut chest = Thorax::new(card).unwrap();
        let (dt, tau) = (0.001, 0.020);
        let q = 0.0005;
        assert!(chest.compensate(dt, tau).abs() < 1e-10);
        chest.net = q;
        for i in 1..=100 {
            let error = chest.compensate(dt, tau);
            let loss = q / (1. / l + 1. / r);
            assert!((error + loss * (tau / (tau + dt)).powi(i)).abs() < 1e-10);
        }
        chest.net = 0.;
        assert!(chest.compensate(dt, tau) > 0.);
        assert_eq!(chest.compensate(dt, 0.), 0.);
        chest.recoil -= 100.;
        assert!((chest.compensate(dt, tau) + 100. * tau / (tau + dt)).abs() < 1e-10);
    }

    #[test]
    fn g1_static_mouth_pressure_includes_recoil_once() {
        let mut card = AdultAirway::load().unwrap().chest;
        card.initial = card.capacity;
        let mep = 14_000.;
        let mut chest = Thorax::from_mep(card, mep).unwrap();
        assert!((chest.limit() - mep).abs() < 1e-10);
        // Expel 0.3 L through a resistance trainer, then close the port.
        for _ in 0..1000 {
            chest.advance(0.001, 0.0003, 0., 0., 0.);
        }
        let sealed = mep - 0.0003 / card.compliance;
        assert!(chest.limit() < sealed);
        // Allow the two unequal compartments and mean flow to settle.
        for _ in 0..4000 {
            chest.advance(0.001, 0., 0., 0., 0.);
        }
        assert!((chest.limit() - sealed).abs() < 1e-7);
        for bad in [0., 1., f64::INFINITY, f64::NAN] {
            assert!(Thorax::from_mep(card, bad).is_none());
        }
    }

    #[test]
    fn g2_letting_go_of_a_pressure_gauge() {
        // A person blows into a gauge and lets go. In the first 10 ms the
        // needle loses the measured share, 7.1 (0.8) %, however hard they
        // blew. A fixed 30 kPa/s would lose 2 % of 15 kPa.
        for peak in [5_000., 10_000., 15_000.] {
            let lost = 100. * 0.010 * Thorax::fastest_fall(peak) / peak;
            assert!((lost - 7.1).abs() < 0.8, "{lost} % of {peak} Pa");
        }
        assert_eq!(Thorax::fastest_fall(0.), 0.);
    }

    #[test]
    fn g1_a_sigh_into_a_spirometer_falls_to_the_resting_volume() {
        let card = AdultAirway::load().unwrap();
        let (chest, tau) = (card.chest, card.release_s);
        let mut lungs = Thorax::new(chest).unwrap();
        // Through a wide mouthpiece the volume above rest decays with the
        // measured time constant.
        let (dt, wide) = (1. / 48_000., 0.001);
        for _ in 0..(tau / dt) as usize {
            let out = lungs.relaxation(tau, wide);
            lungs.advance(dt, 0., -out, 0., wide);
        }
        let left = lungs.left + lungs.right - chest.resting;
        let expected = (chest.initial - chest.resting) * (-1_f64).exp();
        assert!(
            (left / expected - 1.).abs() < 2e-5,
            "{left} m3 of {expected}"
        );
        // Breath let out lowers the pressure the muscles still have to hold.
        assert!(lungs.muscle > -lungs.recoil);
        // A 3 mm orifice resists more than the muscles. The recoil is then
        // spent in the two lungs and in the jet, which are counted apart.
        let narrow = std::f64::consts::PI * 0.0015_f64.powi(2);
        let out = lungs.relaxation(tau, narrow);
        assert!(out < 0.2 * lungs.relaxation(tau, wide));
        let [l, r] = chest.resistance;
        let spent = out / (1. / l + 1. / r) + 0.602 * (out / (0.65 * narrow)).powi(2);
        assert!((spent * chest.compliance / left - 1.).abs() < 1e-12);
        // No breath leaves a closed mouth or a chest at rest.
        assert_eq!(lungs.relaxation(tau, 0.), 0.);
        lungs.left = 0.45 * chest.resting;
        lungs.right = 0.5 * chest.resting;
        assert_eq!(lungs.relaxation(tau, wide), 0.);
    }

    #[test]
    fn g1_blow_through_a_resistive_trainer() {
        let mut mouth = OralSeal::new(0.095, 0.0055, 0.020, 0.012).unwrap();
        let mut opened = 0.;
        // Recover the same flow independently from either pressure drop.
        for i in 0..1200 {
            let (p, gap) =
                mouth.free_step(900., f64::from((400..800).contains(&i)), 0.001, 0.01, 0.8);
            let area = gap * 0.01 * 0.8;
            let out = area * (2. * p / 1.18).sqrt();
            let throat = 0.68 * mouth.airway * (2. * (900. - p) / 1.18).sqrt();
            assert!((out - throat).abs() < 1e-15);
            if i == 399 {
                opened = gap;
                assert!(out > 0.0003 && mouth.contact == 0.);
            }
            if i == 799 {
                assert!(mouth.contact > 0. && p == 0.);
                assert!(gap < opened);
            }
            if i == 1199 {
                assert!(out > 0.0003 && mouth.contact == 0.);
                assert!((gap - opened).abs() < 1e-7);
            }
        }
        assert_eq!(mouth.free_step(-700., 0., 0.001, 0.01, 0.8).0, 0.);
    }

    #[test]
    fn g0_tongue_opposes_air_and_contact_releases() {
        let mut mouth = OralSeal::new(0.095, 0.0055, 0.020, 0.012).unwrap();
        for _ in 0..400 {
            mouth.step(0.00025, 600., 1.);
        }
        assert!(mouth.contact > 0. && mouth.airway == 0. && mouth.seal() == 1.);
        assert_eq!(mouth.intake_area(0.0002), 0.);
        for _ in 0..400 {
            mouth.step(0.00025, -900., 0.);
            assert_eq!(mouth.contact > 0., mouth.airway == 0.);
        }
        assert!(mouth.contact == 0. && mouth.airway > 1.1e-4 && mouth.corners > 2e-4);
        let area = mouth.intake_area(mouth.corners);
        let loss = |cd: f64, a: f64| 0.5 * 1.204 * (0.004 / (cd * a)).powi(2);
        assert!(area > 0. && area < mouth.corners);
        assert!(
            (loss(0.65, area) - loss(0.65, mouth.corners) - loss(0.68, mouth.airway)).abs() < 1e-9
        );
        assert!(mouth.upper.force > 0. && mouth.lower.force > 0.);
        for load in [-0.22, 0.63] {
            mouth.support = load;
            // Allow the depressed jaw to settle as well as the two lips.
            for _ in 0..1600 {
                mouth.step(0.00025, 450., 0.);
            }
            let actual = mouth.lower.force - mouth.upper.force;
            assert!(
                (actual - load).abs() < 1e-8,
                "{actual} N instead of {load} N"
            );
        }
    }
}
