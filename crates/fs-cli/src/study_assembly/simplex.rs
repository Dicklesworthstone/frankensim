//! The derivative-free search of design studies and of the coarse stage of multifidelity ones.
//!
//! The simplex moves in fractions of each variable's bounds, and what it compares is measured in how much the
//! objective and each limited quantity vary over the first simplex. The same study written in other units
//! therefore takes the same path (`frankensim-cb5jc`).

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_dfo::neldermead::state::{NelderMeadConfig, NelderMeadRunError, NelderMeadState};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};

use super::engine::DfoReplayEntry;
use super::spec::{Failure, Result};

/// The first simplex reaches this fraction of each variable's bounds.
const FIRST: f64 = 0.15;
/// A repeated search starts this large, and half as large each time after.
const AGAIN: f64 = 0.02;
/// Breaking a limit by as much as it varies over the first simplex costs this many variations of the objective.
const PENALTY: f64 = 10.0;
/// Two designs closer than this fraction of the bounds are one design with different rounding.
const SAME: f64 = 1.0e-12;

/// A search over the continuous variables of one discrete combination.
///
/// It asks for one design at a time and is told nothing but the trials solved so far, so a paused study goes on
/// exactly where it stopped. When its simplex has become small, it starts again around the best design. It is
/// finished when that no longer moves the design. A small simplex shows that the search has stopped moving, not
/// that the design is the best one.
pub(super) struct SimplexSearch {
    frame: Frame,
    first: Vec<Vec<f64>>,
    simplex: NelderMeadState,
    around: Vec<f64>,
    repeats: i32,
    tol: f64,
    key: StreamKey,
}

/// What turns a position in the simplex into a design, and a trial into the number the simplex compares.
struct Frame {
    bounds: Vec<[f64; 2]>,
    start: Vec<f64>,
    start_at: Vec<f64>,
    /// Where each trial met so far lies, in fractions of the bounds.
    tried: Vec<Vec<f64>>,
    /// How much the objective and each limited quantity vary over the first simplex.
    sizes: Option<(f64, Vec<f64>)>,
}

enum Found {
    Solved(usize),
    New(Vec<f64>),
}

enum Ask {
    Solve(Vec<f64>),
    Refuse(Failure),
}

fn refused(why: impl std::fmt::Display) -> Failure {
    Failure::refused("cli-assembly-study-dfo", why.to_string())
}

/// Steps that stay inside the bounds, around `at`.
fn steps(at: &[f64], share: f64) -> Vec<f64> {
    at.iter()
        .map(|&u| if u + share > 1.0 { -share } else { share })
        .collect()
}

fn simplex_around(at: &[f64], share: f64, tol: f64) -> Result<NelderMeadState> {
    let n = at.len();
    let config = NelderMeadConfig {
        max_evaluations: usize::MAX,
        max_simplex_entries: (n + 1) * n,
        target: None,
        x_tolerance: tol,
        // The size of the simplex decides. A spread of the objective has no size of its own.
        f_tolerance: f64::MAX,
        bounds: Some(vec![[0.0, 1.0]; n]),
    };
    NelderMeadState::new(at, &steps(at, share), config).map_err(refused)
}

impl SimplexSearch {
    /// `tol` is a fraction of the bounds; `key` names the run, for the execution context.
    pub(super) fn new(
        lo: &[f64],
        hi: &[f64],
        start: Vec<f64>,
        tol: f64,
        key: StreamKey,
    ) -> Result<Self> {
        let bounds: Vec<[f64; 2]> = lo.iter().zip(hi).map(|(&a, &b)| [a, b]).collect();
        let start_at: Vec<f64> = start
            .iter()
            .zip(&bounds)
            .map(|(&x, [lo, hi])| (x - lo) / (hi - lo))
            .collect();
        let tol = tol.max(1.0e-9);
        let simplex = simplex_around(&start_at, FIRST, tol)?;
        let mut first = vec![start_at.clone()];
        for (j, step) in steps(&start_at, FIRST).into_iter().enumerate() {
            let mut at = start_at.clone();
            at[j] = (at[j] + step).clamp(0.0, 1.0);
            first.push(at);
        }
        Ok(Self {
            around: start_at.clone(),
            frame: Frame {
                bounds,
                start,
                start_at,
                tried: Vec::new(),
                sizes: None,
            },
            first,
            simplex,
            repeats: 0,
            tol,
            key,
        })
    }

    /// The next design to solve, given every trial solved so far in the order this search asked for them, or
    /// `None` when it is finished. It never asks for a design twice.
    pub(super) fn next(&mut self, trials: &[DfoReplayEntry]) -> Result<Option<Vec<f64>>> {
        if self.frame.sizes.is_none() {
            // Nothing can be compared before the first simplex is solved: it gives the sizes.
            for at in &self.first {
                if let Found::New(x) = self.frame.find(at, trials)? {
                    return Ok(Some(x));
                }
            }
            self.frame.measure(trials);
        }
        loop {
            let frame = &mut self.frame;
            let simplex = &mut self.simplex;
            let key = self.key;
            let gate = CancelGate::new_clock_free();
            let step = ArenaPool::new(ArenaConfig::default()).scope(|arena| {
                let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
                simplex.advance(
                    &cx,
                    usize::MAX,
                    &mut |at: &[f64]| match frame.find(at, trials) {
                        Ok(Found::Solved(i)) => Ok(frame.merit(&trials[i])),
                        Ok(Found::New(x)) => Err(Ask::Solve(x)),
                        Err(e) => Err(Ask::Refuse(e)),
                    },
                )
            });
            match step {
                Ok(_) => {}
                Err(NelderMeadRunError::Evaluation(Ask::Solve(x))) => return Ok(Some(x)),
                Err(NelderMeadRunError::Evaluation(Ask::Refuse(e))) => return Err(e),
                Err(NelderMeadRunError::Solver(e)) => return Err(refused(e)),
            }

            let at = self.frame.tried[self.frame.best(trials)].clone();
            let still = at
                .iter()
                .zip(&self.around)
                .all(|(a, b)| (a - b).abs() <= 10.0 * self.tol);
            if self.repeats > 0 && still {
                if self.frame.tried.len() < trials.len() {
                    return Err(Failure::refused(
                        "cli-assembly-study-resume",
                        format!(
                            "the derivative-free search is finished after {} trials, but the checkpoint holds {}",
                            self.frame.tried.len(),
                            trials.len()
                        ),
                    ));
                }
                return Ok(None);
            }
            let share = (AGAIN * 0.5_f64.powi(self.repeats))
                .max(10.0 * self.tol)
                .min(FIRST);
            self.simplex = simplex_around(&at, share, self.tol)?;
            self.around = at;
            self.repeats += 1;
        }
    }
}

impl Frame {
    fn design(&self, at: &[f64]) -> Vec<f64> {
        at.iter()
            .enumerate()
            .map(|(j, &u)| {
                let [lo, hi] = self.bounds[j];
                if u.to_bits() == self.start_at[j].to_bits() {
                    self.start[j]
                } else if u >= 1.0 {
                    hi
                } else {
                    (lo + u * (hi - lo)).clamp(lo, hi)
                }
            })
            .collect()
    }

    fn find(&mut self, at: &[f64], trials: &[DfoReplayEntry]) -> Result<Found> {
        let met = self.tried.len();
        let same = |t: &Vec<f64>| t.iter().zip(at).all(|(a, b)| (a - b).abs() <= SAME);
        if let Some(i) = self.tried.iter().position(same) {
            return Ok(Found::Solved(i));
        }
        let x = self.design(at);
        let Some(trial) = trials.get(met) else {
            return Ok(Found::New(x));
        };
        let bits = |v: &f64| v.to_bits();
        if !trial.coords.iter().map(bits).eq(x.iter().map(bits)) {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                format!(
                    "stored trial {} of the derivative-free search is {:?}, and this search asks for {x:?}; \
                     start the study again",
                    met + 1,
                    trial.coords
                ),
            ));
        }
        self.tried.push(at.to_vec());
        Ok(Found::Solved(met))
    }

    fn measure(&mut self, trials: &[DfoReplayEntry]) {
        let first = &trials[..self.tried.len()];
        let size = |value: &dyn Fn(&DfoReplayEntry) -> f64| {
            let (low, high) = first
                .iter()
                .map(value)
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| {
                    (a.min(v), b.max(v))
                });
            [high - low, high.abs().max(low.abs())]
                .into_iter()
                .find(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(1.0)
        };
        let limits = first.first().map_or(0, |t| t.residuals.len());
        self.sizes = Some((
            size(&|t| t.objective),
            (0..limits).map(|i| size(&|t| t.residuals[i])).collect(),
        ));
    }

    /// How far a trial breaks its limits, in their own sizes.
    fn excess(&self, trial: &DfoReplayEntry) -> f64 {
        self.sizes.as_ref().map_or(0.0, |(_, limits)| {
            trial
                .residuals
                .iter()
                .zip(limits)
                .map(|(r, size)| r.max(0.0) / size)
                .sum()
        })
    }

    fn merit(&self, trial: &DfoReplayEntry) -> f64 {
        let size = self.sizes.as_ref().map_or(1.0, |(objective, _)| *objective);
        trial.objective / size + PENALTY * self.excess(trial)
    }

    /// The trial a study would report: inside the limits first, then the best objective, then the earliest.
    fn best(&self, trials: &[DfoReplayEntry]) -> usize {
        (0..self.tried.len())
            .min_by(|&a, &b| {
                let (a, b) = (&trials[a], &trials[b]);
                self.excess(a)
                    .total_cmp(&self.excess(b))
                    .then(a.objective.total_cmp(&b.objective))
            })
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: StreamKey = StreamKey {
        seed: 7,
        kernel_id: 1112,
        tile: 0,
        iteration: 0,
    };

    /// Least `(a - 2)² + (b - 1)²` with `a + b <= 2`: the answer is `a = 1.5`, `b = 0.5`. `unit` and `length`
    /// are the units of the objective and of the variables.
    fn solve(x: Vec<f64>, unit: f64, length: f64) -> DfoReplayEntry {
        let (a, b) = (x[0] / length, x[1] / length);
        DfoReplayEntry {
            coords: x,
            objective: unit * ((a - 2.0) * (a - 2.0) + (b - 1.0) * (b - 1.0)),
            residuals: vec![unit * (a + b - 2.0)],
        }
    }

    fn search(length: f64) -> SimplexSearch {
        SimplexSearch::new(
            &[0.0; 2],
            &[3.0 * length; 2],
            vec![0.5 * length, 2.0 * length],
            1.0e-6,
            KEY,
        )
        .unwrap()
    }

    fn run(unit: f64, length: f64) -> Vec<DfoReplayEntry> {
        let mut search = search(length);
        let mut trials = Vec::new();
        while let Some(x) = search.next(&trials).unwrap() {
            assert!(trials.len() < 1000, "the search does not finish");
            trials.push(solve(x, unit, length));
        }
        trials
    }

    /// G3: units change the numbers and not the path, and the search ends on the limit beside the exact answer.
    #[test]
    fn units_do_not_change_the_path() {
        let plain = run(1.0, 1.0);
        let best = plain
            .iter()
            .filter(|t| t.residuals[0] <= 0.0)
            .min_by(|a, b| a.objective.total_cmp(&b.objective))
            .unwrap();
        assert!(
            (best.objective - 0.5).abs() < 1.0e-9 && (best.coords[0] - 1.5).abs() < 1.0e-5,
            "{best:?}"
        );
        // Powers of two scale without rounding, so every design is the same to the last bit.
        let length = 1048576.0;
        let scaled = run(1.0 / 1073741824.0, length);
        assert_eq!(scaled.len(), plain.len());
        for (s, p) in scaled.iter().zip(&plain) {
            let back: Vec<f64> = s.coords.iter().map(|x| x / length).collect();
            assert_eq!(back, p.coords);
        }
    }

    /// G5: a search rebuilt from the stored trials asks for the same design at every point where a study can
    /// pause, no design is solved twice, and trials of another search are refused.
    #[test]
    fn a_rebuilt_search_goes_on_where_it_stopped() {
        let trials = run(1.0, 1.0);
        for n in 0..trials.len() {
            let asked = search(1.0).next(&trials[..n]).unwrap().unwrap();
            assert_eq!(asked, trials[n].coords, "after {n} trials");
            assert!(trials[..n].iter().all(|t| t.coords != asked));
        }
        assert!(search(1.0).next(&trials).unwrap().is_none());

        let mut other = trials[..6].to_vec();
        other[1].coords[0] += 0.123;
        let err = search(1.0).next(&other).unwrap_err();
        assert_eq!(err.code, "cli-assembly-study-resume");
        assert!(err.message.contains("stored trial 2"), "{}", err.message);

        let mut longer = trials;
        longer.push(solve(vec![1.0, 1.0], 1.0, 1.0));
        let err = search(1.0).next(&longer).unwrap_err();
        assert_eq!(err.code, "cli-assembly-study-resume");
    }

    /// An objective that improves all the way to a bound ends exactly on it, in few solves.
    #[test]
    fn an_answer_on_a_bound_is_reached_exactly() {
        let start = vec![0.000_93];
        let mut search =
            SimplexSearch::new(&[0.000_7], &[0.001_1], start.clone(), 1.0e-5, KEY).unwrap();
        let mut trials: Vec<DfoReplayEntry> = Vec::new();
        while let Some(x) = search.next(&trials).unwrap() {
            trials.push(DfoReplayEntry {
                objective: 313.0 - 1.0e3 * x[0],
                coords: x,
                residuals: Vec::new(),
            });
        }
        assert_eq!(trials[0].coords, start);
        assert!(trials.iter().any(|t| t.coords == [0.001_1]));
        assert_eq!(trials.len(), 5, "{trials:?}");
    }
}
