//! Cold lowering of a normal press to a lever trajectory, shared by
//! offline and interactive drivers. The actuator lengths are commanded.
//! Pin travel, speed and contact come from fs-biomech. fs-time locates
//! the rising threshold and supplies dense output. Applicable to a
//! mechanical typewriter escapement, a treadle or a snap-action switch.
use fs_biomech::normal_press::{Command, Forces, Mechanism, State};
use fs_time::adaptive::{
    AdaptiveState, AdaptiveStatus, PiController,
    events::{
        EventDirection, InitialEvent,
        multiple::{
            EventOrder, EventSetAdvance, EventSetOptions, EventSpec, rk45_until_any_event_observed,
        },
    },
};

/// Smooth transfer between stationary motor positions.
pub fn ease(a: f64, b: f64, t: f64, duration: f64) -> Command {
    let s = (t / duration).clamp(0., 1.);
    (
        a + (b - a) * s * s * (3. - 2. * s),
        (b - a) * 6. * s * (1. - s) / duration,
    )
}

pub trait Motion {
    fn advance(
        &self,
        state: &mut AdaptiveState,
        end: f64,
        event: Option<f64>,
        drive: impl Fn(f64) -> Command,
        samples: Option<&mut Samples>,
    ) -> Result<bool, String>;
}

impl Motion for Mechanism {
    fn advance(
        &self,
        state: &mut AdaptiveState,
        end: f64,
        event: Option<f64>,
        drive: impl Fn(f64) -> Command,
        mut samples: Option<&mut Samples>,
    ) -> Result<bool, String> {
        let spec = [EventSpec {
            id: 0,
            direction: EventDirection::Rising,
            initial: InitialEvent::Ignore,
        }];
        let options = EventSetOptions {
            max_step: if event.is_some() { 0.0006 } else { 0.001 },
            scan_substeps: 1,
            time_tolerance: 1.0e-9,
            max_iterations: 40,
            order: EventOrder::RequireSeparated,
        };
        let result = rk45_until_any_event_observed(
            state,
            &|t, u, du| self.derivative(u, drive(t), du),
            &|_, _, u| u[2] - event.unwrap_or_default(),
            if event.is_some() { &spec } else { &[] },
            end,
            2e-5,
            1e-8,
            &PiController::default(),
            100_000,
            &options,
            &mut || false,
            &mut |step, cut| {
                if let Some(output) = samples.as_deref_mut() {
                    while output.next() <= cut {
                        let time = output.next();
                        let mut u = [0.; 4];
                        step.evaluate_into(time, &mut u)?;
                        let f = self.forces(&u, drive(time));
                        output.data.push((u, f));
                    }
                }
                Ok(())
            },
        )
        .map_err(|e| e.to_string())?;
        match result {
            EventSetAdvance::Event(_) => Ok(true),
            EventSetAdvance::Stopped(progress) if progress.status == AdaptiveStatus::ReachedEnd => {
                Ok(false)
            }
            EventSetAdvance::Stopped(progress) => Err(format!(
                "contact step stopped at {} s: {progress:?}",
                state.t
            )),
        }
    }
}

/// Observations include the initial sample. A single instance may straddle
/// an event and a change in inertia, without a duplicated boundary sample.
#[derive(Clone)]
pub struct Samples {
    pub rate: f64,
    pub data: Vec<(State, Forces)>,
}

impl Samples {
    pub fn next(&self) -> f64 {
        self.data.len() as f64 / self.rate
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_biomech::normal_press::{FOREFOOT, Lever, Stop};

    #[test]
    fn g1_falling_treadle_reaches_switch_on_ballistic_path() {
        let m = Mechanism {
            limb: FOREFOOT,
            lever: Lever {
                arm: 0.65, mass_kg: 0.5, travel_m: 0.018,
                spring_n_m: 0., resistance_n: 0., bearing_ns_m: 0.,
                upper: Stop::linear(150_000., 4., 1.), lower: Stop::linear(150_000., 4., 0.),
            },
            cable: |_, _, _, _| 0.,
        };
        // Starting clear of both stops, u(t) = .002 + .2 t - t².
        let mut state = AdaptiveState::new(0., &[0., 0., 0.002, 0.2], 0.00005);
        let mut samples = Samples { rate: 2000., data: Vec::new() };
        assert!(m.advance(&mut state, 0.06, Some(0.0095), |_| (-0.1, 0.), Some(&mut samples)).unwrap());
        assert!((state.t - 0.05).abs() < 5e-9);
        assert!((state.u[3] - 0.1).abs() < 2e-8);
        assert!((100..=101).contains(&samples.data.len()));
        for (i, (u, f)) in samples.data.iter().enumerate() {
            let t = i as f64 / samples.rate;
            assert!((u[2] - (0.002 + 0.2 * t - t*t)).abs() < 1e-9);
            assert_eq!(f.patch.force, 0.);
        }
    }
}
