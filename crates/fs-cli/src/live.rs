//! What a long kitchen command says while it works, and when it stops.
//!
//! Such a command's time goes into appliance days. [`Live`] is told which are coming, times each
//! as it runs, and from the seconds a step of each kind of appliance has taken on this machine
//! says how long the whole will take and how long is left. No machine's speed is written down
//! anywhere. It writes to stderr alone, and nothing at all about a command that is over within
//! [`SAY_S`]; on a terminal its line moves, elsewhere it writes one every [`SAY_S`] at most, and
//! about twenty in all.
//!
//! With a time limit it stops the command before an appliance day that would end past it, so a
//! limit is kept to within the error of that one prediction.

#![forbid(unsafe_code)]

use std::ffi::OsString;
use std::io::{IsTerminal as _, Write};
use std::mem::{Discriminant, discriminant};
use std::time::Instant;

use crate::kitchen_appliance::{DayAppliance, OperatingDay};
use crate::kitchen_ops::Watch;

/// A command longer than this is worth a word, and the least pause between two on a plain stream
/// [s].
const SAY_S: f64 = 10.0;
/// How long to wait for a first day of every kind before estimating without one [s].
const LEARN_S: f64 = 5.0;

type Kind = Discriminant<DayAppliance>;

/// Progress on stderr, and the time limit.
pub(crate) struct Live {
    out: Box<dyn Write>,
    /// Whether `out` is a terminal, whose line can be rewritten.
    moving: bool,
    /// Seconds since the command started.
    clock: Box<dyn Fn() -> f64>,
    limit_s: Option<f64>,
    /// The days still to run: the kind of appliance and the steps.
    ahead: Vec<(Kind, f64)>,
    /// Seconds and steps each kind has taken so far.
    taken: Vec<(Kind, f64, f64)>,
    /// The day running now, and when it started.
    running: Option<(Kind, f64, f64)>,
    done: usize,
    /// The first estimate of the whole command [s], once it was worth saying.
    estimate_s: Option<f64>,
    said_at: f64,
    /// A moving line is on the screen.
    line: bool,
    /// What the command would have needed when it was stopped [s].
    needed_s: Option<f64>,
}

impl Live {
    /// Progress on this process's stderr, stopping at `limit_s` seconds from now.
    pub(crate) fn on_stderr(limit_s: Option<f64>) -> Self {
        let started = Instant::now();
        let err = std::io::stderr();
        let moving = err.is_terminal();
        Self::new(
            Box::new(err),
            moving,
            Box::new(move || started.elapsed().as_secs_f64()),
            limit_s,
        )
    }

    pub(crate) fn new(
        out: Box<dyn Write>,
        moving: bool,
        clock: Box<dyn Fn() -> f64>,
        limit_s: Option<f64>,
    ) -> Self {
        Self {
            out,
            moving,
            clock,
            limit_s,
            ahead: Vec::new(),
            taken: Vec::new(),
            running: None,
            done: 0,
            estimate_s: None,
            said_at: 0.0,
            line: false,
            needed_s: None,
        }
    }

    /// Seconds `steps` steps of `kind` take: at its own pace so far, else at the pace of every
    /// day so far. `None` before the first.
    fn seconds(&self, kind: Kind, steps: f64) -> Option<f64> {
        let pace = |own: bool| {
            let (s, n) = self
                .taken
                .iter()
                .filter(|(k, _, _)| !own || *k == kind)
                .fold((0.0, 0.0), |(s, n), (_, a, b)| (s + a, n + b));
            (n > 0.0).then(|| s / n)
        };
        pace(true).or_else(|| pace(false)).map(|p| p * steps)
    }

    /// Clear the moving line: the command is over, or has something to say.
    pub(crate) fn finish(&mut self) {
        if self.line {
            let _ = write!(self.out, "\r\x1b[K");
            let _ = self.out.flush();
            self.line = false;
        }
    }

    fn tell(&mut self, now: f64, whole_s: f64, what: &str) {
        let known = self
            .ahead
            .iter()
            .all(|(k, _)| self.taken.iter().any(|(t, _, _)| t == k));
        if self.done == 0 || whole_s < SAY_S || !(known || now >= LEARN_S) {
            return;
        }
        if self.estimate_s.is_none() {
            self.estimate_s = Some(whole_s);
            self.said_at = now;
            let _ = writeln!(self.out, "About {} in all.", span(whole_s));
        } else if !self.moving && now - self.said_at < SAY_S.max(whole_s / 20.0) {
            return;
        }
        let line = format!(
            "{} of {} appliance days run, about {} left: {what}",
            self.done,
            self.done + 1 + self.ahead.len(),
            span(whole_s - now)
        );
        if self.moving {
            let _ = write!(self.out, "\r{line}\x1b[K");
            self.line = true;
        } else {
            let _ = writeln!(self.out, "{line}");
        }
        self.said_at = now;
        let _ = self.out.flush();
    }

    /// Why nothing came of a command stopped before `what` was computed.
    pub(crate) fn too_short(&self, what: &str) -> String {
        let run = match self.done {
            1 => "1 appliance day was run".to_owned(),
            n => format!("{n} appliance days were run"),
        };
        let needs = self.needed_s.map_or_else(String::new, |s| {
            format!("; the whole command needs about {} here", span(s))
        });
        format!("the time limit was reached before {what} was computed: {run}{needs}")
    }
}

impl Watch for Live {
    fn expect(&mut self, days: &[(DayAppliance, OperatingDay)]) {
        self.ahead
            .extend(days.iter().map(|(a, d)| (discriminant(a), steps(d))));
    }

    fn before(&mut self, appliance: &DayAppliance, day: &OperatingDay, what: &str) -> bool {
        let (kind, n) = (discriminant(appliance), steps(day));
        let same = |exact: bool| {
            self.ahead
                .iter()
                .position(|&(k, m)| k == kind && (!exact || (m - n).abs() < 0.5))
        };
        if let Some(i) = same(true).or_else(|| same(false)) {
            self.ahead.swap_remove(i);
        }
        let now = (self.clock)();
        let this_s = self.seconds(kind, n);
        let whole_s = this_s.map(|s| {
            let later: f64 = self
                .ahead
                .iter()
                .filter_map(|&(k, m)| self.seconds(k, m))
                .sum();
            now + s + later
        });
        if let Some(limit) = self.limit_s
            && (now >= limit || now + this_s.unwrap_or(0.0) > limit)
        {
            self.finish();
            self.needed_s = whole_s;
            return false;
        }
        if let Some(whole_s) = whole_s {
            self.tell(now, whole_s, what);
        }
        self.running = Some((kind, n, (self.clock)()));
        true
    }

    fn after(&mut self) {
        let Some((kind, n, from)) = self.running.take() else {
            return;
        };
        let s = (self.clock)() - from;
        self.done += 1;
        match self.taken.iter_mut().find(|(k, _, _)| *k == kind) {
            Some((_, seconds, steps)) => {
                *seconds += s;
                *steps += n;
            }
            None => self.taken.push((kind, s, n)),
        }
    }
}

fn steps(day: &OperatingDay) -> f64 {
    (day.horizon_s / day.step_s).ceil()
}

/// A length of time to the precision an estimate has: `45 s`, `100 s`, `12 min`, `2 h 10 min`.
fn span(s: f64) -> String {
    let round = |to: f64| ((s / to).round() * to).max(to);
    if s < 57.5 {
        format!("{:.0} s", round(5.0))
    } else if s < 175.0 {
        format!("{:.0} s", round(10.0))
    } else if s < 7_170.0 {
        format!("{:.0} min", round(60.0) / 60.0)
    } else {
        let minutes = round(600.0) / 60.0;
        let hours = (minutes / 60.0).floor();
        format!("{hours:.0} h {:.0} min", minutes - 60.0 * hours)
    }
}

/// The `--time-limit <seconds>` of `args`, and the other arguments in order.
///
/// # Errors
/// A limit stated twice, without a value, or not a positive number of seconds.
pub(crate) fn time_limit(args: &[OsString]) -> Result<(Option<f64>, Vec<OsString>), String> {
    let mut limit = None;
    let mut rest = Vec::with_capacity(args.len());
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        if arg != "--time-limit" {
            rest.push(arg.clone());
            continue;
        }
        let seconds = args
            .next()
            .and_then(|v| v.to_str())
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|s| s.is_finite() && *s > 0.0)
            .ok_or("`--time-limit` needs a positive number of seconds")?;
        if limit.replace(seconds).is_some() {
            return Err("`--time-limit` may be stated at most once".to_owned());
        }
    }
    Ok((limit, rest))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kitchen_appliance::{HobBurner, PotSpec};
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    #[derive(Clone, Default)]
    struct Screen(Rc<RefCell<Vec<u8>>>);

    impl Write for Screen {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.borrow_mut().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl Screen {
        fn text(&self) -> String {
            String::from_utf8(self.0.borrow().clone()).expect("utf-8")
        }
    }

    fn pot() -> PotSpec {
        PotSpec {
            water_kg: 10.0,
            vessel_kg: 3.0,
            vessel_cp: 900.0,
            diameter_m: 0.33,
            height_m: 0.23,
            emissivity: 0.1,
        }
    }

    fn gas() -> DayAppliance {
        DayAppliance::GasHob {
            input_hhv_w: 10_000.0,
            pilot_hhv_w: 0.0,
            pot: pot(),
            burner: HobBurner::default(),
        }
    }

    fn induction() -> DayAppliance {
        DayAppliance::InductionHob {
            input_w: 3_500.0,
            supply_v: 208.0,
            band_k: 2.0,
            pot: pot(),
            pan: crate::kitchen_appliance::PanBase::default(),
        }
    }

    fn day(step_s: f64) -> OperatingDay {
        OperatingDay {
            horizon_s: 86_400.0,
            step_s,
            room_k: 295.0,
            p_pa: 101_325.0,
            on: Vec::new(),
            setpoints: Vec::new(),
            settings: Vec::new(),
            loads: Vec::new(),
            door_openings: Vec::new(),
            steam: Vec::new(),
            water: Vec::new(),
        }
    }

    /// Run `days`, each taking the seconds beside it on a clock that only they move. Returns what
    /// was written, how many ran, and the first estimate.
    fn run(
        days: &[(DayAppliance, OperatingDay, f64)],
        moving: bool,
        limit_s: Option<f64>,
    ) -> (String, usize, Option<f64>, String) {
        let screen = Screen::default();
        let now = Rc::new(Cell::new(0.0));
        let clock = Rc::clone(&now);
        let mut live = Live::new(
            Box::new(screen.clone()),
            moving,
            Box::new(move || clock.get()),
            limit_s,
        );
        let ahead: Vec<_> = days
            .iter()
            .map(|(a, d, _)| (a.clone(), d.clone()))
            .collect();
        live.expect(&ahead);
        let mut ran = 0;
        for (appliance, day, takes) in days {
            if live.before(appliance, day, "range-1 on weekday") {
                now.set(now.get() + takes);
                live.after();
                ran += 1;
            }
        }
        live.finish();
        (screen.text(), ran, live.estimate_s, live.too_short("it"))
    }

    #[test]
    fn a_short_command_says_nothing() {
        let days: Vec<_> = (0..20).map(|_| (gas(), day(10.0), 0.4)).collect();
        let (said, ran, estimate, _) = run(&days, true, None);
        assert_eq!((said.as_str(), ran, estimate), ("", 20, None));
    }

    #[test]
    fn the_first_estimate_is_within_a_factor_of_two_on_three_sizes() {
        // Induction days cost a sixth of gas days, a finer step costs in proportion, and each day
        // strays from its kind's pace by up to a third.
        for (size, step_s) in [(12, 10.0), (60, 5.0), (240, 2.0)] {
            let days: Vec<_> = (0..size)
                .map(|i| {
                    let stray = 1.0 + (f64::from(i * 7 % 11) - 5.0) / 15.0;
                    let (appliance, pace) = if i % 3 == 0 {
                        (induction(), 0.4)
                    } else {
                        (gas(), 2.4)
                    };
                    (appliance, day(step_s), pace * stray * 10.0 / step_s)
                })
                .collect();
            let took: f64 = days.iter().map(|(_, _, s)| s).sum();
            let (said, ran, estimate, _) = run(&days, false, None);
            let estimate = estimate.expect("worth an estimate");
            eprintln!("size {size}: took {took:.1} s, first estimate {estimate:.1} s\n{said}");
            assert_eq!(ran, days.len());
            assert!((0.5..=2.0).contains(&(estimate / took)));
            assert!(said.starts_with("About "), "{said}");
            let lines = said.lines().count();
            assert!((2..=25).contains(&lines), "{lines} lines");
        }
    }

    #[test]
    fn a_terminal_gets_one_moving_line_and_a_clean_end() {
        let days: Vec<_> = (0..10).map(|_| (gas(), day(10.0), 4.0)).collect();
        let (said, _, _, _) = run(&days, true, None);
        assert_eq!(said.matches('\n').count(), 1, "{said:?}");
        assert!(
            said.contains(
                "\r3 of 10 appliance days run, about 30 s left: range-1 on weekday\x1b[K"
            ),
            "{said:?}"
        );
        assert!(said.ends_with("\r\x1b[K"), "{said:?}");
    }

    #[test]
    fn a_limit_stops_before_a_day_that_would_overrun_it_and_lets_a_shorter_one_through() {
        let mut days: Vec<_> = (0..10).map(|_| (gas(), day(10.0), 4.0)).collect();
        days.insert(0, (induction(), day(10.0), 0.5));
        days.push((induction(), day(10.0), 0.5));
        // 0.5 + 7 x 4 = 28.5 s: an eighth gas day would end at 32.5 s, an induction day at 29.
        let (_, ran, _, why) = run(&days, false, Some(30.0));
        assert_eq!(ran, 1 + 7 + 1);
        assert!(
            why.contains("9 appliance days were run; the whole command needs about 35 s here"),
            "{why}"
        );
        let (_, ran, _, _) = run(&days, false, Some(1.0e-9));
        assert_eq!(ran, 1, "nothing is known of the first day's length");
    }

    #[test]
    fn the_limit_is_read_from_anywhere_among_the_arguments() {
        let args = |a: &[&str]| a.iter().map(OsString::from).collect::<Vec<_>>();
        let (limit, rest) =
            time_limit(&args(&["a.json", "--time-limit", "30", "out"])).expect("reads");
        assert_eq!((limit, rest), (Some(30.0), args(&["a.json", "out"])));
        assert_eq!(
            time_limit(&args(&["a.json"])).expect("reads"),
            (None, args(&["a.json"]))
        );
        for bad in [
            &["--time-limit"][..],
            &["--time-limit", "0"],
            &["--time-limit", "soon"],
            &["--time-limit", "1", "--time-limit", "2"],
        ] {
            assert!(time_limit(&args(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_span_is_said_as_a_person_would() {
        for (s, said) in [
            (1.0, "5 s"),
            (43.0, "45 s"),
            (100.0, "100 s"),
            (700.0, "12 min"),
            (7_800.0, "2 h 10 min"),
        ] {
            assert_eq!(span(s), said);
        }
    }
}
