//! Respiratory pump and opposed, mobile valve. The muscle commands carry
//! no timing, fingering or pitch. A bite-activated hydration valve,
//! respiratory resistance trainer or pressure-operated speaking aid can
//! use the same recoil, contact and swept volume coupling.
use super::{Drive, Refusal, SAMPLE_RATE, STEPS, Sample, Voice};
#[cfg(not(target_arch = "wasm32"))]
use super::{Voicing, widening::Stream};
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
    fixed_upper: bool,
    mouth: Pinch,
    tip_radius: f64,
    lungs: Thorax,
    inhalation_area: f64,
    suction: f64,
    corners: f64,
    /// Share of the chest's own fall that is let go, and the volume (m³)
    /// at which it is held again.
    #[cfg(not(target_arch = "wasm32"))]
    ease: [f64; 2],
    #[cfg(not(target_arch = "wasm32"))]
    release_s: f64,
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
        let fixed_upper = v.geometry.recovery.is_none();
        let free = if fixed_upper {
            rest + grip.arm * grip.lower / k
        } else {
            rest + 0.5 * grip.arm * (grip.upper + grip.lower) / k
        };
        let mut b = Self {
            #[cfg(not(target_arch = "wasm32"))]
            inlet: None,
            grip,
            fixed_upper,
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
            #[cfg(not(target_arch = "wasm32"))]
            ease: [0.; 2],
            #[cfg(not(target_arch = "wasm32"))]
            release_s: adult.release_s,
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
        if self.fixed_upper {
            // A single compliant flap against a hard stop. The upper
            // reaction is borne by the housing. Lower lip travel follows
            // the mode at its contact patch. Measure tongue retreat from
            // the closed seat, where the requested static effort applies.
            self.mouth.advance(
                dt,
                angle,
                [grip.upper, demand + brace],
                self.touch,
                [0., 2. * surface, -self.mean],
            );
            self.opening = self.free - grip.arm * self.mouth.lower.force / self.k;
            return;
        }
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
            // Assume one full air stroke in the 45 ms opening gesture,
            // through the corners or through a mouth opened wider.
            let rate = l.inspiration(1500., area.max(self.inhalation_area)) / 0.045;
            let [share, floor] = self.ease;
            if self.suction == 0. && share > 0. {
                // The chest wall lets go and takes hold again more gently
                // than it draws, with a sixth of that acceleration (assumed).
                let q = share * l.relaxation(self.release_s, area);
                let above = l.left + l.right - floor;
                let out = fs_biomech::airway::bounded_draw(q, -self.inward, above, rate / 6., dt);
                return if out > 0. { -out } else { 0. };
            }
            // What still flows out is stopped first, as fast as a draw starts.
            let still = self.inward + rate * dt;
            if area > 0. && still < 0. {
                return still;
            }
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

    /// Inflow (m³/s) and height (m) at the corners of the mouth.
    #[cfg(any(
        not(target_arch = "wasm32"),
        feature = "valve-player",
        feature = "folded-player"
    ))]
    pub(super) fn corner_probes(&self) -> [f64; 2] {
        [self.inward, 0.003 * self.aperture]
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
    pub(super) fn couple<const EXTRA_MICS: bool>(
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
        // A held gesture spends time at rest inside the callback too.
        // Measured, line-driven hosts account for recovery via inhale().
        #[cfg(target_arch = "wasm32")]
        self.draw(DT, line.is_none() && target == 0. && s.breath == 0.);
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
pub struct Performer<const N: usize = 9> {
    hands: super::keybank::KeyBank<N>,
    airway: Boundary,
    intake: super::intake::Intake,
    passage: Option<Passage>,
}

/// The throat and mouth as a breath passes through them. The folds and the
/// entrance of the larynx stand open for it, whatever they do while playing.
/// Only the stream sees that: the air of the tract keeps the shape the
/// player holds (opening it moves the breath's third octaves by up to 3 dB
/// and the whole by 0.5 dB, in an independent model of this airway).
#[cfg(not(target_arch = "wasm32"))]
struct Passage {
    shape: Voicing,
    inward: Stream,
    outward: Stream,
    folds: f64,
    /// The pushes of a stream inward, from the lips on.
    turned: Vec<f64>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Passage {
    /// None for a player without a resolved airway.
    fn new(v: &Voice) -> Option<Self> {
        let adult = AdultAirway::load()?;
        let airway = v.airway();
        let mut areas: Vec<_> = airway.oral().map(|(area, _)| area).collect();
        let dx = airway.length_m / areas.len() as f64;
        // The epiglottis and the folds lie in the first 20 mm.
        for (i, area) in areas.iter_mut().enumerate() {
            if i as f64 * dx < 0.020 {
                *area = area.max(adult.open_throat_m2);
            }
        }
        if areas.is_empty() {
            return None;
        }
        // Warm and moist, like the air the player blows.
        let density = v.geometry.medium(0.).density;
        let outward = Stream::new(&areas, dx, 0x6f7574, density);
        areas.reverse();
        Some(Self {
            shape: airway.shape,
            inward: Stream::new(&areas, dx, 0x696e, density),
            outward,
            folds: adult.open_folds_m2,
            turned: areas,
        })
    }

    /// Set the push on the air of each section for a mean flow (m³/s,
    /// inward) through a mouth of this area (m²).
    fn drive(&mut self, v: &mut Voice, flow: f64, mouth: f64) {
        let Some(thrust) = v.tract.thrust() else {
            return;
        };
        if flow == 0. {
            thrust.clear();
        } else if flow < 0. {
            thrust.resize(self.turned.len(), 0.);
            self.outward.pushes(-flow, self.folds, thrust);
        } else {
            // The stream meets the sections from the lips on. It leaves
            // the edge of the lips contracted, as in the neck there.
            self.inward.pushes(flow, 0.65 * mouth, &mut self.turned);
            thrust.clear();
            thrust.extend(self.turned.iter().rev());
        }
    }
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
            passage: Passage::new(v),
        })
    }

    /// Upper teeth against the beak, lower lip on the moving flap.
    /// The same contacts and floating key linkage as the streaming host.
    pub fn keyed(v: &Voice, card: crate::profile::Description) -> Option<Self> {
        let (hands, airway) = crate::profile::lever_player(v, card)?;
        Some(Self {
            hands,
            airway,
            intake: super::intake::Intake::new(),
            passage: Passage::new(v),
        })
    }

    /// Same 45 finger channels and 16 oral and respiratory channels
    /// as the live packet. All measurements are in SI units.
    pub fn observe(&self, v: &Voice) -> [f32; 45 + SENSORS] {
        let mut row = [0.; 45 + SENSORS];
        self.read(v, &mut row);
        row
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<const N: usize> Performer<N> {
    pub(super) fn from_parts(
        v: &Voice,
        hands: super::keybank::KeyBank<N>,
        airway: Boundary,
    ) -> Self {
        Self {
            hands,
            airway,
            intake: super::intake::Intake::new(),
            passage: Passage::new(v),
        }
    }

    /// Read the requested key stops and tongue effort. Repeating this
    /// call during the approach must not replace effort by contact load.
    pub fn command(&mut self, v: &Voice) {
        self.hands.command(v.pads, v.shade, 0.5);
        self.airway.command(v.tongue_target);
    }

    /// Which digits, in the order of the touch card, these pads leave with
    /// nothing to press.
    pub fn free(&self, pads: u32, shade: Option<(usize, f64)>) -> [bool; N] {
        self.hands.free(pads, shade)
    }

    /// Carry the free digits this far (m) clear of their keys. The caller
    /// knows the score and brings each back before its next key.
    pub fn raise(&mut self, clearance_m: [f64; N]) {
        self.hands.raise(clearance_m);
    }

    /// Let go of the air above `floor_m3` (over the residual volume): the
    /// chest falls back by itself through the opening that `inhale` sets,
    /// with a `share` of its passive pace. Zero holds the breath. Acts when
    /// both the outward head and the inspiratory effort are zero.
    pub fn release(&mut self, share: f64, floor_m3: f64) -> Result<(), Refusal> {
        if !(0.0..=1.).contains(&share) || !(0.0..=self.airway.reserve).contains(&floor_m3) {
            return Err(Refusal::Pressure);
        }
        self.airway.ease = [share, floor_m3];
        Ok(())
    }

    /// Area (m²) of the two corners of the mouth opened by 3 mm.
    pub fn corner_area(&self) -> f64 {
        self.airway.inhalation_area
    }

    /// Include the load of the exterior air on the two openings during
    /// a draw. Set before playing. The default retains inertive ends.
    pub fn radiating_intake(&mut self) {
        self.intake.baffled = true;
    }

    /// Net inspiratory effort (Pa) and opening of the lips, as a multiple of
    /// the two 3 mm corners of a quick breath. Five of them, 3.6 cm², is
    /// near the opening of a cough. Neither takes effect until the outward
    /// head is zero.
    pub fn inhale(&mut self, suction: f64, corners: f64) -> Result<(), Refusal> {
        if !(0.0..=5000.).contains(&suction) {
            return Err(Refusal::Pressure);
        }
        if !(0.0..=5.).contains(&corners) {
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
            let area = b.aperture * b.inhalation_area;
            if self
                .passage
                .as_ref()
                .is_some_and(|p| p.shape != v.airway().shape)
            {
                self.passage = Passage::new(v);
            }
            self.intake
                .connect(port, b.inward, area, self.passage.is_none());
            if let Some(passage) = &mut self.passage {
                passage.drive(v, b.inward, area);
            }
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

    /// Mean flow through the lips (m³/s, inward) and height of each open
    /// corner (m).
    pub fn corners(&self) -> [f64; 2] {
        self.airway.corner_probes()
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

    /// Five mechanical channels per digit followed by 16 airway channels.
    pub fn read(&self, v: &Voice, row: &mut [f32]) {
        assert_eq!(row.len(), N * 5 + SENSORS);
        self.hands.observe(&mut row[..N * 5]);
        self.airway.observe(v, &mut row[N * 5..]);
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
        assert!(p.inhale(800., 5.5).is_err());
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
            excited |= v.tract.thrust().unwrap().iter().any(|&push| push != 0.);
        }
        // An open port now also transmits the swept flow of the valve
        // settling on its grip, even with zero mean draw. Only positive
        // suction through an open port drives eddies in the throat.
        assert_eq!(excited, pressure * lift > 0.);
        assert_eq!(radiated, lift > 0.);
    }
    // The pressure now acts back on the blades. Account for both ports
    // independently at their native time steps, even at zero blowing head.
    assert_ne!(through_valve, 0.);
    let change = p.airway.lungs.left + p.airway.lungs.right - initial;
    assert!((change + through_valve - returned).abs() < 1e-12);
}

// G1/G3. A sigh and a deep breath through the same open lips. The chest's
// recoil alone empties it to the volume asked for, the draw fills it again,
// and every cubic metre passes the lips or the folds.
#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn old_air_leaves_before_a_deep_breath() {
    use super::{Setup, profile};
    let mut v = Voice::build::<false>(Setup {
        description: profile::CONSERVATOIRE_SOAKED,
        voicing: profile::CONSERVATOIRE_TRACT,
        tapered_reed: false,
        separated_jet: true,
        ..Setup::default()
    })
    .unwrap();
    let mut p = Performer::conservatoire(&v).unwrap();
    assert!(p.posture(0.00095, Some(0.985), Some(0.020)));
    assert!(p.release(1.1, 0.003).is_err());
    assert!(p.release(1., 0.0041).is_err());
    let volume = |p: &Performer| p.airway.lungs.left + p.airway.lungs.right;
    let full = volume(&p);
    let floor = full - 0.0003;
    let mut folds = 0.;
    let mut lips = 0.;
    // Held with the lips apart, let go, held again, drawn in. A chest that
    // is let go against closed lips keeps its air.
    for (suction, corners, share, frames) in [
        (0., 2.8, 0., 480),
        (0., 0., 1., 480),
        (0., 2.8, 1., 14_400),
        (1500., 2.8, 1., 9_600),
    ] {
        p.release(share, floor).unwrap();
        p.inhale(suction, corners).unwrap();
        let way = if suction > 0. { 1. } else { -share * corners };
        let mut peak = 0_f64;
        let mut heard = 0_f64;
        for _ in 0..frames {
            p.sample(&mut v, |voice, _, _| {
                folds += super::DT * voice.airway().glottis_flow_m3_s;
            })
            .unwrap();
            let [flow, _] = p.corners();
            assert!(flow == 0. || flow * way > 0.);
            lips += DT * flow;
            peak = peak.max(flow.abs());
            let thrust = v.tract.thrust().unwrap();
            assert_eq!(thrust.is_empty(), flow == 0.);
            if flow != 0. {
                heard = heard.max(p.corner_source().abs());
            }
        }
        assert_eq!(peak > 0., way != 0.);
        assert_eq!(heard > 0., way != 0.);
        // No faster than the passive chest. The end is met, not passed.
        if way < 0. {
            assert!(peak < (full - 0.0014) / 0.65);
            assert!((volume(&p) - floor).abs() < 2e-7);
        }
    }
    assert!((volume(&p) - full).abs() < 2e-7);
    assert!((volume(&p) - full - lips + folds).abs() < 1e-12);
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
