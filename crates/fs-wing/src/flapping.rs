//! A bird's wings in cruising flight, as quasi-steady strips on a body that is
//! free to bob.
//!
//! Each wing is a row of strips hinged at the shoulder. It beats as a sine at a
//! given rate. A strip meets air that moves with the flight, the beat, the
//! body's own rise and fall, and the wake's downwash. Lift is linear in the
//! angle of attack up to a largest coefficient. The wing twists by a share of
//! the angle at which the beat meets the air, and draws in on the upstroke.
//!
//! [`Bird::cruise`] finds the stroke angle and incidence at which the bird holds
//! its speed and climb, and of all twists takes the one that asks least power of
//! the muscles. Stroke angle, incidence, twist, body bob and power are therefore
//! results. The rate of beating is an input, best taken from field counts, and
//! so is how far the wing draws in: folding costs nothing here, so least power
//! alone would always fold it as far as it goes.
//!
//! The downwash is uniform along the span and follows the lift at once, so the
//! law suits cruising, where a wing goes several chords forward in a beat, and
//! not hovering. In a turn "up" is the bird's own up, and the load factor says
//! how many weights the wings carry.

use fs_math::det;

use crate::{Refusal, refuse};

const GRAVITY_M_S2: f64 = 9.806_65;
/// Moments at which one beat is resolved.
pub const BEAT_STEPS: usize = 48;
/// Widest half stroke the hinge admits [rad].
const MAX_HALF_STROKE_RAD: f64 = 1.3;
/// The largest share of the beat's inflow angle that twist may take out.
const MOST_TWIST: f64 = 0.95;
const TAU: f64 = core::f64::consts::TAU;
const MOST_STRIPS: usize = 64;
/// Beats allowed for the bob to repeat. A gull's takes two to five.
const MOST_BEATS: usize = 20;
/// Newton steps allowed for the trim. A gull's takes four to six.
const MOST_TRIES: usize = 15;

/// A bird with its wings spread.
#[derive(Debug, Clone, PartialEq)]
pub struct Bird {
    /// All-up mass [kg].
    pub mass_kg: f64,
    /// Mass of both wings [kg], spread as their area is.
    pub wings_kg: f64,
    /// Wing tip to wing tip [m].
    pub span_m: f64,
    /// Share of its span the wing keeps in the middle of the upstroke.
    pub upstroke_span: f64,
    /// Mean chord of each strip of one wing, shoulder to tip [m]. The strips
    /// are of equal width.
    pub chords_m: Vec<f64>,
    /// Body drag coefficient times frontal area [m^2].
    pub body_drag_area_m2: f64,
    /// Section lift slope [1/rad].
    pub lift_slope_per_rad: f64,
    /// Largest section lift coefficient.
    pub max_lift: f64,
    /// Section drag coefficient at no lift.
    pub drag_at_no_lift: f64,
    /// Growth of the section drag coefficient with lift coefficient squared.
    pub drag_with_lift: f64,
    /// Span efficiency of the wake.
    pub span_efficiency: f64,
}

/// What the bird is asked to do.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cruise {
    /// Speed through the air [m/s].
    pub airspeed_m_s: f64,
    /// Air density [kg/m^3].
    pub air_kg_m3: f64,
    /// Weights carried: one over the cosine of the bank in a level turn.
    pub load_factor: f64,
    /// Climb along the bird's own up [m/s]. In a turn the height gained is this
    /// times the load factor.
    pub climb_m_s: f64,
    /// Beats a second [Hz].
    pub beat_hz: f64,
}

/// Where the power of a beat goes, averaged over it [W].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BeatPower {
    /// Taken from the muscles at the shoulders.
    pub muscle_w: f64,
    /// Lost to drag of the body.
    pub body_w: f64,
    /// Lost to drag of the wing sections.
    pub profile_w: f64,
    /// Left in the wake.
    pub wake_w: f64,
    /// Put into height.
    pub climb_w: f64,
}

/// One beat that repeats. It starts level on the way up.
#[derive(Debug, Clone, PartialEq)]
pub struct Beat {
    /// Half the angle the wing sweeps through [rad].
    pub half_stroke_rad: f64,
    /// Angle of the wing's chord to the flight at the shoulder [rad].
    pub incidence_rad: f64,
    /// Share of the beat's inflow angle that twist takes out.
    pub twist: f64,
    /// Height of the body about its mean at [`BEAT_STEPS`] equal moments [m].
    pub bob_m: Vec<f64>,
    /// Largest section lift coefficient met in the beat.
    pub peak_lift: f64,
    /// The power balance.
    pub power: BeatPower,
}

/// A steady glide.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Glide {
    /// Height lost [m/s].
    pub sink_m_s: f64,
    /// Whole-wing lift coefficient.
    pub lift_coefficient: f64,
}

/// Where a solve starts from: the last one's answer.
#[derive(Debug, Clone, Copy)]
struct Guess {
    half_stroke: f64,
    incidence: f64,
    /// Rise of the body as the beat starts [m/s].
    rise: f64,
}

/// A middling stroke, for when nothing better is known.
const FRESH: Guess = Guess {
    half_stroke: 0.5,
    incidence: 0.1,
    rise: 0.0,
};

/// What a beat does with a given stroke and incidence.
struct Run {
    /// Whether the body ends the beat rising as it began.
    repeats: bool,
    /// Mean forward force of the wings [N].
    thrust_n: f64,
    /// Mean rise [m/s].
    rise_m_s: f64,
    peak_lift: f64,
    muscle_w: f64,
    profile_w: f64,
    wake_w: f64,
    /// Height of the centre of mass about its mean [m].
    height_m: Vec<f64>,
}

/// Forces of both wings at one moment.
#[derive(Default, Clone, Copy)]
struct Forces {
    forward_n: f64,
    normal_n: f64,
    /// Moment of one wing pair about the shoulders, up positive [N m].
    hinge_n_m: f64,
    profile_w: f64,
    wake_w: f64,
    peak_lift: f64,
}

impl Bird {
    /// Check every property against its physical range.
    pub fn validate(&self) -> Result<(), Refusal> {
        let positive = |value: f64| value.is_finite() && value > 0.0;
        for (value, what) in [
            (self.mass_kg, "mass"),
            (self.wings_kg, "wing mass"),
            (self.span_m, "span"),
            (self.body_drag_area_m2, "body drag area"),
            (self.lift_slope_per_rad, "lift slope"),
            (self.max_lift, "largest lift coefficient"),
            (self.drag_at_no_lift, "section drag"),
            (self.span_efficiency, "span efficiency"),
        ] {
            if !positive(value) {
                return Err(refuse(
                    "flapping-bird-invalid",
                    format!("{what} must be positive, not {value}"),
                    "supply measured properties in SI units",
                ));
            }
        }
        if self.wings_kg >= self.mass_kg
            || !(self.drag_with_lift.is_finite() && self.drag_with_lift >= 0.0)
            || !(0.2..=1.0).contains(&self.upstroke_span)
            || !(4..=MOST_STRIPS).contains(&self.chords_m.len())
            || !self.chords_m.iter().copied().all(positive)
        {
            return Err(refuse(
                "flapping-bird-invalid",
                "a bird needs 4 to 64 positive chords, wings lighter than itself that keep 0.2 to 1 of their span, and section drag that does not fall with lift".into(),
                "supply the chord of each strip from shoulder to tip",
            ));
        }
        Ok(())
    }

    fn strip_m(&self) -> f64 {
        0.5 * self.span_m / self.chords_m.len() as f64
    }

    /// Area of both wings [m^2].
    #[must_use]
    pub fn area_m2(&self) -> f64 {
        2.0 * self.strip_m() * self.chords_m.iter().sum::<f64>()
    }

    /// Distance of the spread wing's mass from the shoulder [m].
    fn wing_centre_m(&self) -> f64 {
        let (mut moment, mut area) = (0.0, 0.0);
        for (k, chord) in self.chords_m.iter().enumerate() {
            moment += chord * (k as f64 + 0.5) * self.strip_m();
            area += chord;
        }
        moment / area
    }

    /// Forces at one moment. `turn` is the hinge rate [rad/s], `rise` the
    /// velocity of the body along the wing's normal [m/s] and `span` the share
    /// of the span in use. `downwash` comes in as a guess and leaves solved.
    fn forces(
        &self,
        cruise: &Cruise,
        (incidence, twist, span): (f64, f64, f64),
        (turn, rise): (f64, f64),
        downwash: &mut f64,
    ) -> Result<Forces, Refusal> {
        let forward = cruise.airspeed_m_s;
        let half = 0.5 * self.span_m * span;
        let wake = 2.0
            * cruise.air_kg_m3
            * core::f64::consts::PI
            * self.span_efficiency
            * half
            * half
            * forward;
        let slope =
            0.5 * cruise.air_kg_m3 * forward * self.area_m2() * span * self.lift_slope_per_rad
                / wake;
        let mut twisted = [0.0; MOST_STRIPS];
        for (k, angle) in twisted.iter_mut().enumerate().take(self.chords_m.len()) {
            let radius = (k as f64 + 0.5) * self.strip_m() * span;
            *angle = incidence - twist * det::atan2(-radius * turn, forward);
        }
        // The lift falls as the downwash grows, so each correction is a
        // contraction, and exact once no strip is at its largest lift.
        for _ in 0..60 {
            let mut out = Forces::default();
            for (k, chord) in self.chords_m.iter().enumerate() {
                let radius = (k as f64 + 0.5) * self.strip_m() * span;
                let up = -(radius * turn + rise) - *downwash;
                let attack = twisted[k] + det::atan2(up, forward);
                let lift = (self.lift_slope_per_rad * attack).clamp(-self.max_lift, self.max_lift);
                let drag = self.drag_at_no_lift + self.drag_with_lift * lift * lift;
                let speed = (forward * forward + up * up).sqrt();
                let press = cruise.air_kg_m3 * speed * speed * chord * self.strip_m() * span;
                let (sin, cos) = (up / speed, forward / speed);
                let normal = press * (lift * cos + drag * sin);
                out.forward_n += press * (lift * sin - drag * cos);
                out.normal_n += normal;
                out.hinge_n_m += normal * radius;
                out.profile_w += press * drag * speed;
                out.peak_lift = out.peak_lift.max(lift.abs());
            }
            out.wake_w = out.normal_n * *downwash;
            let miss = out.normal_n / wake - *downwash;
            if miss.abs() < 1.0e-11 {
                return Ok(out);
            }
            *downwash += miss / (1.0 + slope);
        }
        Err(refuse(
            "flapping-wake-unsettled",
            "lift and downwash did not agree".into(),
            "ask for a faster cruise",
        ))
    }

    /// Beat the wings until the bob repeats, then once more to measure.
    fn run(
        &self,
        cruise: &Cruise,
        twist: f64,
        half_stroke: f64,
        incidence: f64,
        start: &mut f64,
    ) -> Result<Run, Refusal> {
        let omega = TAU * cruise.beat_hz;
        let dt = 1.0 / (cruise.beat_hz * BEAT_STEPS as f64);
        let load = cruise.load_factor * self.mass_kg * GRAVITY_M_S2;
        let mut downwash = 0.0;
        // Vertical force and the rest at a moment `phase` into the beat.
        let mut at = |phase: f64, rise: f64| -> Result<(f64, f64, Forces), Refusal> {
            let angle = half_stroke * det::sin(phase);
            let turn = half_stroke * omega * det::cos(phase);
            let span = 1.0 - (1.0 - self.upstroke_span) * 0.5 * (1.0 + det::cos(phase));
            let cos = det::cos(angle);
            let forces = self.forces(
                cruise,
                (incidence, twist, span),
                (turn, rise * cos),
                &mut downwash,
            )?;
            Ok((forces.normal_n * cos, turn, forces))
        };
        let mut rise = *start;
        let mut measured = None;
        for _ in 0..MOST_BEATS {
            let from = rise;
            let mut out = Run {
                repeats: false,
                thrust_n: 0.0,
                rise_m_s: 0.0,
                peak_lift: 0.0,
                muscle_w: 0.0,
                profile_w: 0.0,
                wake_w: 0.0,
                height_m: Vec::with_capacity(BEAT_STEPS),
            };
            let mut height = 0.0;
            for step in 0..BEAT_STEPS {
                out.height_m.push(height);
                let phase = TAU * step as f64 / BEAT_STEPS as f64;
                // The midpoint rule: a trial half step, then the whole one.
                let (up, _, _) = at(phase, rise)?;
                let mid = rise + 0.5 * dt * (up - load) / self.mass_kg;
                let (up, turn, forces) = at(phase + 0.5 * omega * dt, mid)?;
                rise += dt * (up - load) / self.mass_kg;
                height += dt * mid;
                let share = 1.0 / BEAT_STEPS as f64;
                out.thrust_n += share * forces.forward_n;
                out.rise_m_s += share * mid;
                out.muscle_w -= share * forces.hinge_n_m * turn;
                out.profile_w += share * forces.profile_w;
                out.wake_w += share * forces.wake_w;
                out.peak_lift = out.peak_lift.max(forces.peak_lift);
            }
            out.repeats = (rise - from).abs() < 1.0e-9;
            let repeats = out.repeats;
            measured = Some(out);
            if repeats {
                break;
            }
        }
        *start = rise;
        let mut out = measured.expect("at least one beat was run");
        // Take out the climb, then the mean.
        let mean = |h: &[f64]| h.iter().sum::<f64>() / h.len() as f64;
        for (step, h) in out.height_m.iter_mut().enumerate() {
            *h -= out.rise_m_s * dt * step as f64;
        }
        let middle = mean(&out.height_m);
        for h in &mut out.height_m {
            *h -= middle;
        }
        Ok(out)
    }

    /// Stroke and incidence at which the bird holds its speed and climb.
    fn trim(&self, cruise: &Cruise, twist: f64, guess: Guess) -> Result<(Guess, Run), Refusal> {
        let drag = self.body_drag_n(cruise);
        let weight = self.mass_kg * GRAVITY_M_S2;
        // Both misses as slopes, so that one tolerance suits both.
        let miss = |run: &Run| {
            [
                (run.thrust_n - drag) / weight,
                (run.rise_m_s - cruise.climb_m_s) / cruise.airspeed_m_s,
            ]
        };
        let Guess {
            half_stroke: mut stroke,
            mut incidence,
            mut rise,
        } = guess;
        let mut run = self.run(cruise, twist, stroke, incidence, &mut rise)?;
        for _ in 0..MOST_TRIES {
            let m = miss(&run);
            if run.repeats && m[0].abs().max(m[1].abs()) < 1.0e-8 {
                if run.peak_lift >= self.max_lift {
                    return Err(refuse(
                        "flapping-stalls",
                        format!(
                            "the beat needs more than a lift coefficient of {}",
                            self.max_lift
                        ),
                        "fly faster, bank less or climb more gently",
                    ));
                }
                let found = Guess {
                    half_stroke: stroke,
                    incidence,
                    rise,
                };
                return Ok((found, run));
            }
            let step = 1.0e-5;
            let mut near = rise;
            let a = miss(&self.run(cruise, twist, stroke + step, incidence, &mut near)?);
            let mut near = rise;
            let b = miss(&self.run(cruise, twist, stroke, incidence + step, &mut near)?);
            let j = [
                [(a[0] - m[0]) / step, (b[0] - m[0]) / step],
                [(a[1] - m[1]) / step, (b[1] - m[1]) / step],
            ];
            let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
            if det.abs() < 1.0e-12 {
                break;
            }
            let by = [
                (m[0] * j[1][1] - m[1] * j[0][1]) / det,
                (m[1] * j[0][0] - m[0] * j[1][0]) / det,
            ];
            let size = (by[0].abs() / 0.2).max(by[1].abs() / 0.1).max(1.0);
            stroke -= by[0] / size;
            incidence -= by[1] / size;
            if !(0.01..=MAX_HALF_STROKE_RAD).contains(&stroke) || incidence.abs() > 0.8 {
                break;
            }
            run = self.run(cruise, twist, stroke, incidence, &mut rise)?;
        }
        Err(refuse(
            "flapping-no-trim",
            format!(
                "no stroke holds {} m/s with {} weights on the wings and a climb of {} m/s",
                cruise.airspeed_m_s, cruise.load_factor, cruise.climb_m_s
            ),
            "ask for a gentler climb, a gentler turn or a speed nearer the bird's cruise",
        ))
    }

    fn body_drag_n(&self, cruise: &Cruise) -> f64 {
        0.5 * cruise.air_kg_m3 * cruise.airspeed_m_s * cruise.airspeed_m_s * self.body_drag_area_m2
    }

    fn check(&self, cruise: &Cruise) -> Result<(), Refusal> {
        self.validate()?;
        let fine = |value: f64, low: f64, high: f64| (low..=high).contains(&value);
        if !fine(cruise.airspeed_m_s, 1.0, 60.0)
            || !fine(cruise.air_kg_m3, 0.1, 2.0)
            || !fine(cruise.load_factor, 0.1, 5.0)
            || !fine(cruise.climb_m_s, -5.0, 5.0)
            || !fine(cruise.beat_hz, 0.5, 60.0)
        {
            return Err(refuse(
                "flapping-cruise-invalid",
                "speed, air density, load factor, climb or beat rate is outside the range of birds"
                    .into(),
                "check the units: m/s, kg/m^3, weights, m/s and beats a second",
            ));
        }
        let lift = self.steady_lift(cruise);
        if lift > self.max_lift {
            return Err(refuse(
                "flapping-stalls",
                format!("the wings need a lift coefficient of {lift:.2} at this speed"),
                "fly faster or bank less",
            ));
        }
        Ok(())
    }

    /// Lift coefficient of the spread, still wings at this speed and load.
    fn steady_lift(&self, cruise: &Cruise) -> f64 {
        let press = 0.5 * cruise.air_kg_m3 * cruise.airspeed_m_s * cruise.airspeed_m_s;
        cruise.load_factor * self.mass_kg * GRAVITY_M_S2 / (press * self.area_m2())
    }

    /// The beat that holds this cruise with a given share of the inflow angle
    /// twisted out.
    pub fn beat(&self, cruise: &Cruise, twist: f64) -> Result<Beat, Refusal> {
        self.check(cruise)?;
        if !(0.0..=MOST_TWIST).contains(&twist) {
            return Err(refuse(
                "flapping-twist-invalid",
                format!("twist {twist} is outside the wing's range"),
                "use a twist of 0 to 0.95",
            ));
        }
        let (found, run) = self.trim(cruise, twist, FRESH)?;
        Ok(self.describe(cruise, twist, found, &run))
    }

    fn describe(&self, cruise: &Cruise, twist: f64, found: Guess, run: &Run) -> Beat {
        let stroke = found.half_stroke;
        // The body and the wings share one centre of mass, so the body sits low
        // while the wings are high.
        let lag = self.wings_kg / self.mass_kg * self.wing_centre_m();
        let bob_m = (run.height_m.iter().enumerate())
            .map(|(step, h)| {
                let phase = TAU * step as f64 / BEAT_STEPS as f64;
                h - lag * det::sin(stroke * det::sin(phase))
            })
            .collect();
        Beat {
            half_stroke_rad: stroke,
            incidence_rad: found.incidence,
            twist,
            bob_m,
            peak_lift: run.peak_lift,
            power: BeatPower {
                muscle_w: run.muscle_w,
                body_w: self.body_drag_n(cruise) * cruise.airspeed_m_s,
                profile_w: run.profile_w,
                wake_w: run.wake_w,
                climb_w: cruise.load_factor * self.mass_kg * GRAVITY_M_S2 * run.rise_m_s,
            },
        }
    }

    /// The beat that holds this cruise for the least muscle power.
    pub fn cruise(&self, cruise: &Cruise) -> Result<Beat, Refusal> {
        self.check(cruise)?;
        let mut best: Option<(f64, Guess, Run)> = None;
        let mut refusal = None;
        let mut ask = |twist: f64, best: &mut Option<(f64, Guess, Run)>| {
            // From the best so far, and afresh if that leads nowhere.
            let mut found = match best.as_ref() {
                Some((_, near, _)) => self.trim(cruise, twist, *near),
                None => self.trim(cruise, twist, FRESH),
            };
            if found.is_err() && best.is_some() {
                found = self.trim(cruise, twist, FRESH);
            }
            match found {
                Ok((found, run)) => {
                    let better = |(_, _, least): &(f64, Guess, Run)| run.muscle_w < least.muscle_w;
                    let better = best.as_ref().is_none_or(better);
                    if better {
                        *best = Some((twist, found, run));
                    }
                    better
                }
                Err(why) => {
                    refusal = Some(why);
                    false
                }
            }
        };
        // A coarse look at every twist, then steps either way from the best
        // that halve whenever neither helps.
        let mut net = 0.1;
        for step in 0..10 {
            ask(net * f64::from(step), &mut best);
        }
        while let Some(centre) = best.as_ref().map(|(twist, _, _)| *twist)
            && net > 0.001
        {
            let up = ask((centre + net).min(MOST_TWIST), &mut best);
            let down = ask((centre - net).max(0.0), &mut best);
            if !up && !down {
                net *= 0.5;
            }
        }
        match best {
            Some((twist, found, run)) => Ok(self.describe(cruise, twist, found, &run)),
            None => Err(refusal.expect("a search without a result was refused at least once")),
        }
    }

    /// A steady glide at this speed and load on spread, still wings.
    pub fn glide(&self, cruise: &Cruise) -> Result<Glide, Refusal> {
        self.check(cruise)?;
        let load = cruise.load_factor * self.mass_kg * GRAVITY_M_S2;
        let press = 0.5 * cruise.air_kg_m3 * cruise.airspeed_m_s * cruise.airspeed_m_s;
        let lift = self.steady_lift(cruise);
        let ratio = self.span_m * self.span_m / self.area_m2();
        let wake = lift * lift / (core::f64::consts::PI * self.span_efficiency * ratio);
        let section = self.drag_at_no_lift + self.drag_with_lift * lift * lift;
        let drag = press * (self.area_m2() * (section + wake) + self.body_drag_area_m2);
        Ok(Glide {
            sink_m_s: cruise.airspeed_m_s * drag / load * cruise.load_factor,
            lift_coefficient: lift,
        })
    }
}
