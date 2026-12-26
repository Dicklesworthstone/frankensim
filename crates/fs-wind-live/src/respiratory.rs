//! Respiratory pump and opposed, mobile valve. The muscle commands carry
//! no timing, fingering or pitch. A bite-activated hydration valve,
//! respiratory resistance trainer or pressure-operated speaking aid can
//! use the same recoil, contact and swept volume coupling.
use super::{Drive, Refusal, SAMPLE_RATE, STEPS, Sample, Voice};
use fs_biomech::{
    airway::{AdultAirway, Thorax, buccal},
    pinch::Pinch,
};

pub(super) const SENSORS: usize = 16;
// A sleeping audio stream can still show the recovery between gestures.
// Twenty milliseconds per display row, sampled from the same 1 ms steps.
#[cfg(any(test, target_arch = "wasm32"))]
pub(super) type Recovery = [[f32; 7]; 200];
const DT: f64 = 1. / SAMPLE_RATE as f64;

pub(super) struct Grip {
    pub mep_pa: f64,
    pub seal_fraction: f64,
    pub upper: f64,
    pub lower: f64,
    pub arm: f64,
    pub backing: f64,
    pub travel: f64,
}

pub(super) struct Boundary {
    #[cfg(not(target_arch = "wasm32"))]
    inlet: Option<super::intake::Neck>,
    grip: Grip,
    mouth: Pinch,
    tip_radius: f64,
    lungs: Thorax,
    inhalation_area: f64,
    suction: f64,
    corners: f64,
    aperture: f64,
    inward: f64,
    reserve: f64,
    lever: f64,
    free: f64,
    rest: f64,
    k: f64,
    touch: f64,
    mean: f64,
    opening: f64,
    gauge_pa: f64,
    brace_fraction: Option<f64>,
    response_s: Option<f64>,
    error_pa: f64,
}

impl Boundary {
    pub fn new(v: &Voice, grip: Grip) -> Option<Self> {
        let adult = AdultAirway::load()?;
        if !(adult.tongue_width_m.is_finite() && adult.tongue_width_m > 0.) {
            return None;
        }
        let reserve = adult.chest.initial;
        let lungs = Thorax::from_mep(adult.chest, grip.mep_pa)?;
        let lever = adult.mandible_lever_m;
        let mouth = Pinch::new(lever, adult.tongue_rest_gap_m, grip.backing)?;
        let [rest, _, _, _, k, ..] = v.geometry.reed;
        let free = rest + 0.5 * grip.arm * (grip.upper + grip.lower) / k;
        let mut b = Self {
            #[cfg(not(target_arch = "wasm32"))]
            inlet: None,
            grip,
            mouth,
            // Approximate the transverse crown by a circular arc.
            tip_radius: adult.tongue_width_m / 2.,
            lungs,
            reserve,
            lever,
            free,
            rest,
            k,
            // Two 3 mm corner openings while drawing breath at rest.
            inhalation_area: 2. * adult.corner_width_m * 0.003,
            suction: 800.,
            corners: 1.,
            aperture: 0.,
            inward: 0.,
            touch: 0.,
            mean: rest,
            opening: rest,
            gauge_pa: 0.,
            brace_fraction: None,
            response_s: None,
            error_pa: 0.,
        };
        // Take up the grip against a static surface. No acoustic pre-roll.
        for _ in 0..800 {
            b.seat(0.00025, rest, rest);
        }
        Some(b)
    }

    pub fn command(&mut self, tongue_n: f64) {
        self.touch = tongue_n;
    }

    pub(super) fn ready(
        &mut self,
        clearance_m: f64,
        brace: Option<f64>,
        response_s: Option<f64>,
    ) -> bool {
        if brace.is_some_and(|b| !(0.0..=1.).contains(&b))
            || response_s.is_some_and(|s| !s.is_finite() || s < 0.)
            || !self.mouth.poise(clearance_m)
        {
            return false;
        }
        self.brace_fraction = brace;
        self.response_s = response_s;
        true
    }

    // Keep the rapid inertia and damping of the tissue on the acoustic
    // card. Here the lips respond to slow deflection and return only the
    // preload. Half of the relative motion occurs on either blade.
    fn seat(&mut self, dt: f64, opening: f64, gap: f64) {
        let grip = &self.grip;
        self.mean += dt / 0.005 * (gap - self.mean);
        let tip = 0.5 * (self.free - self.mean);
        let surface = tip * grip.arm;
        let demand = self.k * (self.free - opening).max(0.) / grip.arm;
        let share = 2. * demand / (grip.upper + grip.lower);
        let angle = grip.travel * (self.rest - opening) / self.lever;
        // The exposed lip seal takes the pressure of the last completed
        // interval. Tissue unloads first. The slower muscular brace catches
        // up with a sustained pressure. Blade pressure work stays in Reed.
        let brace = self.grip.seal_fraction * self.mouth.brace(dt, self.gauge_pa);
        self.mouth.advance(
            dt,
            angle,
            [share * grip.upper + brace, share * grip.lower + brace],
            self.touch,
            [surface, surface, tip],
        );
        let force = 0.5 * (self.mouth.upper.force + self.mouth.lower.force);
        self.opening = self.free - grip.arm * force / self.k;
    }

    // The audio thread can sleep between gestures. Charge the elapsed
    // interval once on waking. Inspiration slows as the resting supply
    // returns. There is no instantaneous reset, even after exhaustion.
    #[cfg(any(test, target_arch = "wasm32"))]
    pub fn inhale(&mut self, frames: u32) {
        let mut left = frames.min(4 * SAMPLE_RATE as u32);
        while left > 0 {
            let n = left.min(48);
            let dt = n as f64 * DT;
            self.gauge_pa = 0.;
            self.mouth.brace(dt, 0.);
            self.draw(dt, true);
            self.exchange(dt, 0., 0.);
            left -= n;
        }
    }

    fn supply(&self, l: &Thorax, dt: f64, area: f64) -> f64 {
        let missing = self.reserve - (l.left + l.right);
        let q = l.inspiration(self.suction, area);
        #[cfg(not(target_arch = "wasm32"))]
        if self.inlet.is_some() {
            // The signed-effort player can anticipate the end of a draw.
            // Assume one full air stroke in the 45 ms opening gesture.
            let rate = l.inspiration(1500., self.inhalation_area) / 0.045;
            return fs_biomech::airway::bounded_draw(q, self.inward, missing, rate, dt);
        }
        q.min(missing.max(0.) / dt)
    }

    // Project only the chest. No voice, oral contact, or event time is
    // advanced by the observer. A new note can interrupt at any sample.
    #[cfg(any(test, target_arch = "wasm32"))]
    pub fn recovery(&self, rows: &mut Recovery) {
        let mut l = self.lungs.clone();
        let dt = 48. * DT;
        let area = self.corners * self.inhalation_area;
        for row in rows {
            let mut flow = 0.;
            for _ in 0..20 {
                let incoming = self.supply(&l, dt, area);
                l.advance(dt, 0., incoming, 0., area);
                flow += incoming;
            }
            let gap = if flow > 1e-10 {
                0.003 * self.corners
            } else {
                0.
            };
            *row = [
                l.left,
                l.right,
                l.descent(),
                l.muscle,
                l.limit(),
                flow / 20.,
                gap,
            ]
            .map(|x| x as f32);
        }
    }

    fn draw(&mut self, dt: f64, inhale: bool) {
        self.aperture = if inhale { self.corners } else { 0. };
        let area = self.aperture * self.inhalation_area;
        self.inward = self.supply(&self.lungs, dt, area);
    }

    fn exchange(&mut self, dt: f64, out: f64, head: f64) {
        self.lungs.advance(
            dt,
            out,
            self.inward,
            head,
            self.aperture * self.inhalation_area,
        );
        if let Some(tau) = self.response_s {
            self.error_pa = self.lungs.compensate(dt, tau);
        }
    }

    /// Advance one audio sample, including gas exchange on each substep.
    #[cfg(any(test, target_arch = "wasm32"))]
    pub fn sample(&mut self, v: &mut Voice, drive: Drive, frame: u32) -> Result<Sample, Refusal> {
        self.couple::<false>(v, Some((drive, frame)), |_, _, _| {})
    }

    // A continuous score uses force and pressure targets. A streaming
    // host supplies a piecewise linear command on its own sample clock.
    fn couple<const EXTRA_MICS: bool>(
        &mut self,
        v: &mut Voice,
        line: Option<(Drive, u32)>,
        mut observe: impl FnMut(&Voice, super::Reading, f64),
    ) -> Result<Sample, Refusal> {
        let target = v.target;
        let requested = v.target_opening;
        let tongue = v.tongue_target;
        let opening = line.map_or(requested, |(d, f)| d.at(f, STEPS / 2).1);
        self.seat(DT, opening, v.reed.gap);
        v.reed.cover(self.mouth.indentation(), self.tip_radius);
        // The speed of the actual moving tip replaces a prescribed
        // force ramp. Do not delay it by a second 5 ms slew.
        v.tongue = self.mouth.load;
        v.tongue_target = v.tongue;
        let limit = self.lungs.limit();
        // Recoil and the pressure spent moving air act before the muscles
        // have balanced the load. Zero commands hold the airway at rest.
        let head = |p: f64| {
            if p > 0. {
                (p + self.error_pa).clamp(0., limit)
            } else {
                0.
            }
        };
        let drive = line.map(|(d, frame)| {
            (
                Drive {
                    period: d.period,
                    pressure: d.pressure.map(head),
                    opening: [self.opening; 2],
                },
                frame,
            )
        });
        if line.is_none() {
            v.target = head(target);
            v.pressure = v.pressure.min(limit);
            v.target_opening = self.opening.clamp(v.reed.minimum_rest(), 0.00065);
        }
        // Brace for the actual supply. The oscillating pressure acts
        // locally on the wall at every substep of the acoustic solve.
        let start = self.brace_fraction.map(|fraction| {
            let head = drive.map_or(v.pressure, |(d, f)| d.at(f, STEPS / 2).0);
            v.tract.brace(head, fraction)
        });
        // At a resolved glottis the actual flow already includes gas
        // compressed in the tract and taken up by the yielding cheeks.
        // Use the distal port for the ideal reservoir and legacy player.
        let glottal = self.response_s.is_some() && v.airway().glottis_area_m2 > 0.;
        let mut flow = 0.;
        let result = v.acoustic_step::<EXTRA_MICS>(
            drive,
            #[cfg(not(target_arch = "wasm32"))]
            self.inlet.as_mut().filter(|side| side.open()),
            |voice, r, p| {
                flow += if glottal {
                    voice.airway().glottis_flow_m3_s
                } else {
                    r.jet + r.swept
                };
                observe(voice, r, p);
            },
        );
        if line.is_none() {
            v.target = target;
            v.target_opening = requested;
            v.tongue_target = tongue;
        }
        let s = result?;
        self.gauge_pa = s.mouth;
        // The coupled inlet has already used this frame's draw. Reuse
        // it even if the blowing head just reached zero on a substep.
        #[cfg(not(target_arch = "wasm32"))]
        if self.inlet.is_none() {
            self.draw(DT, line.is_none() && target == 0. && s.breath == 0.);
        }
        // A streaming host accounts for sleep via inhale().
        #[cfg(target_arch = "wasm32")]
        self.draw(DT, false);
        // With a distal flow measurement also spend the air that stayed
        // behind the lips, returning it on recoil.
        let stored = start
            .filter(|_| !glottal)
            .map_or(0., |initial| (v.tract.vestibule() - initial) / DT);
        self.exchange(DT, flow / STEPS as f64 + stored, s.breath);
        Ok(s)
    }

    pub fn observe(&self, v: &Voice, out: &mut [f32]) {
        let m = &self.mouth;
        let l = &self.lungs;
        out.copy_from_slice(
            &[
                v.tongue,
                m.clearance,
                m.tongue.x,
                m.jaw.x,
                m.upper.force,
                m.lower.force,
                m.upper.compression,
                m.lower.compression,
                m.teeth[0],
                m.teeth[1],
                l.left,
                l.right,
                l.descent(),
                l.muscle,
                l.limit(),
                v.opening,
            ]
            .map(|x| x as f32),
        );
    }

    pub(super) fn respiration(&self, v: &Voice) -> [f32; 4] {
        [
            v.tract.vestibule() / buccal::AREA,
            self.lungs.net,
            self.lungs.recoil,
            self.error_pa,
        ]
        .map(|x| x as f32)
    }
}

/// Hand and oral contacts for uninterrupted fine-grid performances.
/// Commands are sampled after the voice has accepted the whole gesture,
/// including a possible partial stroke. Only the actual loads and travel
/// reach the pressure solve.
#[cfg(not(target_arch = "wasm32"))]
pub struct Performer {
    hands: super::keybank::KeyBank<9>,
    airway: Boundary,
    intake: super::intake::Intake,
}

#[cfg(not(target_arch = "wasm32"))]
impl Performer {
    /// Set tongue clearance (m), optional fraction of the mean pressure
    /// force opposed by the cheeks, and optional recruitment time (s)
    /// for breathing through the glottal port. Set before playing.
    pub fn posture(
        &mut self,
        clearance_m: f64,
        brace: Option<f64>,
        response_s: Option<f64>,
    ) -> bool {
        self.airway.ready(clearance_m, brace, response_s)
    }

    /// Cheek excursion (m), mean expired flow (m³/s), elastic recoil (Pa)
    /// and pressure error after respiratory load compensation (Pa).
    pub fn respiration(&self, v: &Voice) -> [f32; 4] {
        self.airway.respiration(v)
    }

    /// The same nine linkages and opposed grip as the interactive host.
    pub fn conservatoire(v: &Voice) -> Option<Self> {
        use super::respiratory;
        if v.geometry.ports != 23 || v.geometry.recovery.is_none() {
            return None;
        }
        let keys = include!("../../../data/instruments/descriptions/oboe/touch.rs");
        let grip = include!("../../../data/instruments/descriptions/oboe/embouchure.rs");
        Some(Self {
            hands: super::keybank::KeyBank::new(v, keys),
            airway: Boundary::new(v, grip)?,
            intake: super::intake::Intake::new(),
        })
    }

    /// Read the requested key stops and tongue effort. Repeating this
    /// call during the approach must not replace effort by contact load.
    pub fn command(&mut self, v: &Voice) {
        self.hands.command(v.pads, v.shade, 0.5);
        self.airway.command(v.tongue_target);
    }

    /// Which digits, in the order of the touch card, these pads leave with
    /// nothing to press.
    pub fn free(&self, pads: u32, shade: Option<(usize, f64)>) -> [bool; 9] {
        self.hands.free(pads, shade)
    }

    /// Carry the free digits this far (m) clear of their keys. The caller
    /// knows the score and brings each back before its next key.
    pub fn raise(&mut self, clearance_m: [f64; 9]) {
        self.hands.raise(clearance_m);
    }

    /// Net inspiratory effort (Pa) and fraction of the available lip
    /// opening. Neither takes effect until the outward head is zero.
    pub fn inhale(&mut self, suction: f64, corners: f64) -> Result<(), Refusal> {
        if !(0.0..=5000.).contains(&suction) {
            return Err(Refusal::Pressure);
        }
        if !(0.0..=1.).contains(&corners) {
            return Err(Refusal::Opening);
        }
        self.airway.suction = suction;
        self.airway.corners = corners;
        self.airway.inlet.get_or_insert_default();
        Ok(())
    }

    /// Advance the contacts, acoustic state and reservoir by one frame.
    pub fn sample(
        &mut self,
        v: &mut Voice,
        observe: impl FnMut(&Voice, super::Reading, f64),
    ) -> Result<Sample, Refusal> {
        if v.failed {
            return Err(Refusal::NonConvergent);
        }
        self.hands.advance(v);
        let b = &mut self.airway;
        if b.inlet.is_some() {
            b.draw(DT, v.target == 0. && v.pressure == 0.);
        }
        if let Some(port) = &mut b.inlet {
            self.intake
                .connect(port, b.inward, b.aperture * b.inhalation_area);
        }
        let sample = b.couple::<true>(v, None, observe)?;
        // Use the actual air returned to the reservoir, including the
        // last partial draw. Advance the oral compliance through closure.
        if b.inlet.is_none() {
            self.intake
                .radiate(b.inward, b.aperture * b.inhalation_area, true);
        }
        Ok(sample)
    }

    /// Mean inward flow (m³/s) and height of each open corner (m).
    pub fn corners(&self) -> [f64; 2] {
        [self.airway.inward, 0.003 * self.airway.aperture]
    }

    /// Outward equivalent free-field flow at the lip corners (m³/s).
    /// The chest expands by the mean volume drawn in. Only fluctuations
    /// radiate, into a half-space in front of the face.
    pub fn corner_source(&self) -> f64 {
        2. * self.airway.inlet.as_ref().map_or_else(
            || self.intake.acoustic_flow(),
            |port| -port.sum / STEPS as f64,
        )
    }

    /// Same 45 finger channels and 16 oral and respiratory channels
    /// as the live packet. All measurements are in SI units.
    pub fn observe(&self, v: &Voice) -> [f32; 45 + SENSORS] {
        let mut row = [0.; 45 + SENSORS];
        self.hands.observe(&mut row[..45]);
        self.airway.observe(v, &mut row[45..]);
        row
    }
}

// G3/G5. The tip starts clear of the blades. Resending a held command
// before contact must still seat it and leave the whole trajectory intact.
#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn continuous_grip_survives_command_boundaries() {
    use super::{Setup, profile};
    let play = |repeat, poised, response: Option<f64>| {
        let mut setup = Setup {
            description: profile::CONSERVATOIRE_SOAKED,
            tapered_reed: false,
            separated_jet: true,
            ..Setup::default()
        };
        if poised {
            setup.voicing = profile::CONSERVATOIRE_TRACT;
        }
        let mut v = Voice::build::<false>(setup).unwrap();
        let mut p = Performer::conservatoire(&v).unwrap();
        if poised {
            assert!(p.posture(0.00095, Some(0.985), response));
            assert!(!p.posture(0., Some(-1.), response));
            assert!(!p.posture(0., Some(0.), Some(f64::NAN)));
            assert!(!p.posture(-0.001, None, None));
        }
        v.gesture(1 << 10, 6000., 0.00034, 0.5).unwrap();
        v.shade(10, 0.7).unwrap();
        p.command(&v);
        let volume = |p: &Performer| p.airway.lungs.left + p.airway.lungs.right;
        let start = volume(&p);
        let mut spent = 0.;
        let mut frames = Vec::new();
        let mut variation = 0_f64;
        for i in 0..4800 {
            if i == 960 {
                v.gesture(1 << 10, 6000., 0.00034, 0.).unwrap();
                v.shade(10, 0.7).unwrap();
                p.command(&v);
            } else if repeat && i % 97 == 1 {
                p.command(&v);
            }
            let s = p
                .sample(&mut v, |voice, r, _| {
                    let q = if response.is_some() {
                        voice.airway().glottis_flow_m3_s
                    } else {
                        r.jet + r.swept
                    };
                    spent += q * super::DT;
                })
                .unwrap();
            variation = variation.max(p.airway.error_pa.abs());
            let sensors = p.observe(&v);
            if i == 0 {
                assert_eq!(sensors[45], 0.);
            } else if i == 959 {
                assert!(sensors[45] > 0.1);
            }
            frames.push((s.inlet.to_bits(), s.stand.0.to_bits(), sensors));
        }
        assert_eq!(p.observe(&v)[45], 0.);
        assert!((v.lifts()[10] - 0.7).abs() < 0.05);
        assert_eq!(variation > 0., response.is_some_and(|tau| tau > 0.));
        if poised {
            let extra = v.tract.vestibule();
            assert_ne!(extra, 0.);
            if response.is_none() {
                spent += extra;
            }
        }
        assert!(spent > 0. && (start - volume(&p) - spent).abs() < 1e-12);
        assert_eq!(p.corners(), [0.; 2]);
        assert_eq!(p.corner_source(), 0.);
        frames
    };
    for (poised, response) in [(false, None), (true, None), (true, Some(0.020))] {
        let left = play(false, poised, response);
        let right = play(true, poised, response);
        for (a, b) in left.iter().zip(&right) {
            assert_eq!(a, b);
        }
    }
}

// G3. Hold the same valve at rest. A pause can be silent, even with
// a partly depleted reservoir. Only the explicit draw replaces gas.
#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn inspiration_requires_an_open_path_and_a_pressure_drop() {
    let mut v = Voice::build::<false>(super::Setup {
        description: super::profile::CONSERVATOIRE_SOAKED,
        tapered_reed: false,
        ..super::Setup::default()
    })
    .unwrap();
    let mut p = Performer::conservatoire(&v).unwrap();
    p.airway.lungs.left -= 0.0001;
    let initial = p.airway.lungs.left + p.airway.lungs.right;
    let mut returned = 0.;
    let mut through_valve = 0.;
    // An outgoing head that dies within this sample still seals the
    // corners for the whole acoustic frame and its volume balance.
    v.pressure = 0.1;
    v.pressure_step = 30_000. * super::DT;
    p.inhale(1500., 1.).unwrap();
    p.sample(&mut v, |_, r, _| {
        through_valve += super::DT * (r.jet + r.swept)
    })
    .unwrap();
    assert_eq!(v.pressure, 0.);
    assert_eq!(p.corners(), [0., 0.]);
    assert_eq!(p.corner_source(), 0.);
    for (pressure, lift) in [(0., 1.), (1500., 0.), (1500., 0.5), (0., 0.)] {
        p.inhale(pressure, lift).unwrap();
        assert!(p.inhale(f64::NAN, 1.).is_err());
        assert!(p.inhale(800., 2.).is_err());
        let mut radiated = false;
        let mut excited = false;
        for _ in 0..480 {
            p.sample(&mut v, |_, r, _| {
                through_valve += super::DT * (r.jet + r.swept)
            })
            .unwrap();
            let [flow, height] = p.corners();
            assert_eq!(height, 0.003 * lift);
            assert_eq!(flow > 0., pressure * lift > 0.);
            returned += flow * DT;
            radiated |= p.corner_source() != 0.;
            excited |= p.airway.inlet.as_ref().unwrap().excited();
        }
        // An open port now also transmits the swept flow of the valve
        // settling on its grip, even with zero mean draw. Only positive
        // suction through an open port supplies turbulent pressure.
        assert_eq!(excited, pressure * lift > 0.);
        assert_eq!(radiated, lift > 0.);
    }
    // The pressure now acts back on the blades. Account for both ports
    // independently at their native time steps, even at zero blowing head.
    assert_ne!(through_valve, 0.);
    let change = p.airway.lungs.left + p.airway.lungs.right - initial;
    assert!((change + through_valve - returned).abs() < 1e-12);
}

// G1/G3. A respiratory trainer held on a fixed bite plate. Start with
// the adult card, displace 250 mL and inhale through the two corners.
#[cfg(test)]
#[test]
fn fixed_surface_and_reservoir_recovery() {
    use super::{Setup, profile, respiratory};
    let mut v = Voice::build::<false>(Setup {
        description: profile::CONSERVATOIRE_SOAKED,
        tapered_reed: false,
        ..Setup::default()
    })
    .unwrap();
    let mut b = Boundary::new(
        &v,
        include!("../../../data/instruments/descriptions/oboe/embouchure.rs"),
    )
    .unwrap();
    // The working rest includes active support. Only the passive
    // reaction at the teeth should close the tips any further.
    let backing = b.mouth.teeth.iter().sum::<f64>() / 2.;
    assert!((b.k * (b.rest - b.opening) - b.grip.arm * backing).abs() < 1e-8);
    assert!(b.mouth.clearance > 0. && b.mouth.load == 0.);
    // G3. Keep the bite plate and motor command fixed. A pressure
    // step unloads both lips, then sustained bracing restores the gap.
    let neutral = b.opening;
    let contact = [b.mouth.upper.force, b.mouth.lower.force];
    b.gauge_pa = 2_000.;
    for _ in 0..960 {
        b.seat(DT, b.rest, b.rest);
    }
    assert!(b.mouth.upper.force < contact[0] && b.mouth.lower.force < contact[1]);
    assert!(b.opening > neutral + 1e-6);
    for _ in 0..12_000 {
        b.seat(DT, b.rest, b.rest);
    }
    assert!((b.opening - neutral).abs() < 1e-7);
    b.gauge_pa = 0.;
    for force in [0.5, 0.] {
        b.command(force);
        for _ in 0..2400 {
            b.seat(DT, b.rest, b.rest);
        }
        assert_eq!(b.mouth.load > 0., force > 0.);
        assert_eq!(b.mouth.clearance > 0., force == 0.);
    }
    let volume = |b: &Boundary| b.lungs.left + b.lungs.right;
    for _ in 0..1000 {
        b.lungs.advance(0.001, 0.00025, 0., 0., 0.);
    }
    let low = volume(&b);
    assert!((b.reserve - low - 0.00025).abs() < 1e-12);
    let mut rows = [[0.; 7]; 200];
    b.recovery(&mut rows);
    assert_eq!(low, volume(&b));
    b.inhale(SAMPLE_RATE as u32 / 50);
    assert_eq!(rows[0][0], b.lungs.left as f32);
    assert_eq!(rows[0][1], b.lungs.right as f32);
    assert_eq!(rows[0][4], b.lungs.limit() as f32);
    assert_eq!(rows[0][6], 0.003);
    assert_eq!(rows[199][6], 0.);
    assert!((rows.iter().map(|r| r[5] as f64 * 0.02).sum::<f64>() - 0.00025).abs() < 1e-10);
    b.inhale(SAMPLE_RATE as u32 / 200);
    let q = (volume(&b) - low) / 0.025;
    let pressure_drop =
        q / (1. / 300000. + 1. / 250000.) + 0.5 * 1.204 * (q / (0.65 * 2. * 0.012 * 0.003)).powi(2);
    assert!((pressure_drop - 800.).abs() < 1e-6);
    b.inhale(4 * SAMPLE_RATE as u32);
    assert!((volume(&b) - b.reserve).abs() < 1e-12);
    let ramp = Drive {
        period: 960,
        pressure: [0., 3000.],
        opening: [b.rest; 2],
    };
    for frame in 0..ramp.period {
        let s = b.sample(&mut v, ramp, frame).unwrap();
        assert_eq!(b.gauge_pa, s.mouth);
    }
    let mut probes = [0.; SENSORS];
    b.observe(&v, &mut probes);
    assert!(probes.iter().all(|p| p.is_finite()));
    assert!(probes[10] + probes[11] < b.reserve as f32);
    assert!(probes[14] >= v.pressure as f32);
}
