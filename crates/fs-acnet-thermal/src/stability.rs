//! Whether conductors stay at a temperature, decided from their energy balance
//!
//! ```text
//! C dT/dt = P(T) - Q(T)
//! ```
//!
//! and never from an iteration. `P` is the heat the conductors make, with the
//! network's answer to their temperatures in it, and `Q` the heat that leaves
//! them. The insulation, raceway and air have no heat capacity here, so `Q`
//! follows the conductors at once.
//!
//! The equilibrium reported is the one that the unloaded state becomes as the
//! current rises from zero. Where that branch ends before the full current, a
//! transient decides.

use core::fmt;

use fs_acnet::NetworkSpec;
use fs_convection::cable::CableError;
use fs_exec::Cx;
use fs_la::eigen_complex::eig;
use fs_la::factor::{cholesky, lu};
use fs_math::c64::C64;

use crate::{ElectrothermalControls, ElectrothermalError, Installation, Map, invalid};

/// The most conductors in one stability question.
pub const MAX_STABILITY_CONDUCTORS: usize = 64;
/// The most accepted steps of a transient.
pub const MAX_TIME_STEPS: usize = 100_000;
/// Half the distance between two temperatures of a difference quotient, K.
const PROBE_K: f64 = 1e-2;
/// The first and largest step of the continuation, as a share of the current.
const LARGEST_STEP: f64 = 0.25;
/// `D - G` counts as symmetric when its halves agree to this share of its
/// largest entry.
const SYMMETRIC: f64 = 1e-6;

/// The two sides of an energy balance, per metre of conductor.
pub trait EnergyBalance {
    /// The heat the current makes in each conductor at these temperatures, W/m.
    ///
    /// # Errors
    /// Where it is not known.
    fn heat(&self, temperatures_k: &[f64], cx: &Cx<'_>) -> Result<Vec<f64>, ElectrothermalError>;

    /// The temperatures at which these heats leave the conductors, K, besides
    /// any heat that no current makes. One of them may be negative, for a
    /// conductor that its neighbours warm.
    ///
    /// # Errors
    /// Where they are not known.
    fn temperatures(
        &self,
        heat_w_per_m: &[f64],
        cx: &Cx<'_>,
    ) -> Result<Vec<f64>, ElectrothermalError>;

    /// Heat capacity of each conductor, J/(m K).
    fn capacity(&self) -> &[f64];
}

/// Limits of the search. Every field is required.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StabilityControls {
    /// Newton's last step, K.
    pub temperature_tolerance_k: f64,
    /// Newton steps at one current or one time.
    pub newton_max_iterations: usize,
    /// The smallest step of the current, as a share of it.
    pub least_current_step: f64,
    /// The largest temperature change in one step of the current, K. A larger
    /// one may have left the branch.
    pub largest_jump_k: f64,
    /// The largest error of one time step, K.
    pub transient_tolerance_k: f64,
    /// Where a transient ends undecided, s.
    pub end_time_s: f64,
    /// The most time steps.
    pub max_time_steps: usize,
}

/// The linearized balance at an equilibrium.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stability {
    /// The largest real part among the eigenvalues of `C^-1 (D - G)`, 1/s,
    /// with `D = dP/dT` and `G = dQ/dT` between the conductors.
    pub largest_real_part_per_s: f64,
    /// Where `D - G` is symmetric: whether it is negative definite, by
    /// Cholesky and without `C`.
    pub negative_definite: Option<bool>,
    /// Whether a small disturbance dies out.
    pub stable: bool,
}

/// Temperatures at which every conductor sheds what it makes.
#[derive(Debug, Clone, PartialEq)]
pub struct Equilibrium {
    /// K.
    pub temperatures_k: Vec<f64>,
    /// W/m.
    pub heat_w_per_m: Vec<f64>,
    /// The linearization there.
    pub stability: Stability,
}

/// One time of a transient.
#[derive(Debug, Clone, PartialEq)]
pub struct TrajectoryPoint {
    /// s.
    pub time_s: f64,
    /// K.
    pub temperatures_k: Vec<f64>,
}

/// How a transient ended.
#[derive(Debug, Clone, PartialEq)]
pub enum TransientEnd {
    /// At a stable equilibrium.
    Settled(Equilibrium),
    /// A conductor passed its limit.
    Crossed {
        /// Which one.
        conductor: usize,
        /// Since when it has only warmed, s.
        rising_since_s: f64,
        /// Its smallest rate over the steps since then, K/s; positive.
        least_rate_k_per_s: f64,
    },
    /// The temperatures reached the end of a stated table.
    OutsideTables(ElectrothermalError),
}

/// A transient at constant sources.
#[derive(Debug, Clone, PartialEq)]
pub struct Transient {
    /// The start and every accepted step.
    pub trajectory: Vec<TrajectoryPoint>,
    /// How it ended.
    pub end: TransientEnd,
}

/// What the conductors do.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    /// A stable equilibrium with every conductor at or below its limit.
    EquilibriumWithinLimit(Equilibrium),
    /// A stable equilibrium with a conductor above its limit.
    EquilibriumAboveLimit {
        /// The equilibrium.
        equilibrium: Equilibrium,
        /// The conductors above their limits.
        conductors: Vec<usize>,
    },
    /// An equilibrium at the full current that a disturbance grows from. It is
    /// no operating point; the transient tells what happens instead.
    UnstableEquilibrium {
        /// The equilibrium.
        equilibrium: Equilibrium,
        /// From the declared start.
        transient: Transient,
    },
    /// The search and then the transient reached the end of a stated table,
    /// with no stable equilibrium and no limit passed before it. It shows
    /// neither runaway nor that no equilibrium lies beyond.
    CardDomainExhausted {
        /// The table that ended.
        end: ElectrothermalError,
        /// The transient up to there.
        trajectory: Vec<TrajectoryPoint>,
    },
    /// The transient carried a conductor past its limit while it kept warming.
    RunawayDemonstrated {
        /// The conductor.
        conductor: usize,
        /// Since when it has only warmed, s.
        rising_since_s: f64,
        /// Its smallest rate since then, K/s; positive.
        least_rate_k_per_s: f64,
        /// The transient.
        trajectory: Vec<TrajectoryPoint>,
    },
}

/// Why a stability question has no answer.
#[derive(Debug, Clone, PartialEq)]
pub enum StabilityError {
    /// A question this module cannot use.
    Invalid {
        /// The rule that was broken.
        what: &'static str,
    },
    /// The balance refused.
    Balance(ElectrothermalError),
    /// A numerical outcome only: neither runaway nor the absence of an
    /// equilibrium.
    NumericalNonconvergence {
        /// What did not finish.
        stage: &'static str,
    },
    /// The transient neither settled nor passed a limit in the stated time.
    Undecided {
        /// The time reached, s.
        time_s: f64,
        /// The temperatures then, K.
        temperatures_k: Vec<f64>,
    },
    /// Cancelled between two evaluations.
    Cancelled,
}

impl fmt::Display for StabilityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid { what } => f.write_str(what),
            Self::Balance(source) => write!(f, "{source}"),
            Self::NumericalNonconvergence { stage } => write!(f, "{stage} did not converge"),
            Self::Undecided { time_s, .. } => {
                write!(f, "the transient was still moving after {time_s} s")
            }
            Self::Cancelled => f.write_str("cancelled"),
        }
    }
}

impl core::error::Error for StabilityError {}

impl From<ElectrothermalError> for StabilityError {
    fn from(source: ElectrothermalError) -> Self {
        match source {
            ElectrothermalError::Cancelled => Self::Cancelled,
            source => Self::Balance(source),
        }
    }
}

/// Whether a refusal means that the temperatures left a stated table.
fn leaves_tables(e: &ElectrothermalError) -> bool {
    match e {
        ElectrothermalError::OutsideResistance { .. }
        | ElectrothermalError::Cable {
            source: CableError::OutsideRange { .. },
            ..
        } => true,
        ElectrothermalError::Section { source, .. } => source.leaves_table(),
        _ => false,
    }
}

const NEWTON: StabilityError = StabilityError::NumericalNonconvergence {
    stage: "Newton's method",
};

/// What is asked about the conductors at the full current.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Question<'a> {
    /// The permitted temperature of each, K.
    pub limits_k: &'a [f64],
    /// Where a transient starts, K. None starts it at the unloaded state.
    pub start_k: Option<&'a [f64]>,
    /// Ask about the equilibrium that Newton's method reaches from here, K,
    /// instead of the one the unloaded state becomes.
    pub near_k: Option<&'a [f64]>,
}

/// Classify what the conductors do at the full current.
///
/// # Errors
/// Everything in [`StabilityError`].
pub fn classify<B: EnergyBalance>(
    balance: &B,
    question: &Question<'_>,
    controls: &StabilityControls,
    cx: &Cx<'_>,
) -> Result<Outcome, StabilityError> {
    let search = Search::new(balance, controls, cx)?;
    let (limits_k, start) = (question.limits_k, question.start_k);
    search.fits(limits_k)?;
    let reached = match question.near_k {
        Some(near) => {
            search.fits(near)?;
            Some(search.equilibrium(near, 1.0)?)
        }
        None => search.connected()?,
    };
    match reached {
        Some(equilibrium) if equilibrium.stability.stable => Ok(judged(equilibrium, limits_k)),
        reached => {
            let transient = search.march(start, limits_k)?;
            if let Some(equilibrium) = reached {
                return Ok(Outcome::UnstableEquilibrium {
                    equilibrium,
                    transient,
                });
            }
            let trajectory = transient.trajectory;
            Ok(match transient.end {
                TransientEnd::Settled(equilibrium) => judged(equilibrium, limits_k),
                TransientEnd::OutsideTables(end) => {
                    Outcome::CardDomainExhausted { end, trajectory }
                }
                TransientEnd::Crossed {
                    conductor,
                    rising_since_s,
                    least_rate_k_per_s,
                } => Outcome::RunawayDemonstrated {
                    conductor,
                    rising_since_s,
                    least_rate_k_per_s,
                    trajectory,
                },
            })
        }
    }
}

fn judged(equilibrium: Equilibrium, limits_k: &[f64]) -> Outcome {
    let conductors: Vec<usize> = (0..limits_k.len())
        .filter(|&i| equilibrium.temperatures_k[i] > limits_k[i])
        .collect();
    if conductors.is_empty() {
        Outcome::EquilibriumWithinLimit(equilibrium)
    } else {
        Outcome::EquilibriumAboveLimit {
            equilibrium,
            conductors,
        }
    }
}

/// The conductors' temperatures over time at constant sources, until they
/// settle, one passes its limit, or a stated table ends.
///
/// # Errors
/// Everything in [`StabilityError`].
pub fn march<B: EnergyBalance>(
    balance: &B,
    limits_k: &[f64],
    start: Option<&[f64]>,
    controls: &StabilityControls,
    cx: &Cx<'_>,
) -> Result<Transient, StabilityError> {
    let search = Search::new(balance, controls, cx)?;
    search.fits(limits_k)?;
    search.march(start, limits_k)
}

struct Search<'a, 'cx, B> {
    balance: &'a B,
    controls: &'a StabilityControls,
    cx: &'a Cx<'cx>,
    size: usize,
}

impl<'a, 'cx, B: EnergyBalance> Search<'a, 'cx, B> {
    fn new(
        balance: &'a B,
        controls: &'a StabilityControls,
        cx: &'a Cx<'cx>,
    ) -> Result<Self, StabilityError> {
        let invalid = |what| Err(StabilityError::Invalid { what });
        let positive = |v: f64| v.is_finite() && v > 0.0;
        let capacity = balance.capacity();
        if capacity.is_empty() || capacity.len() > MAX_STABILITY_CONDUCTORS {
            return invalid("a stability question takes 1 to 64 conductors");
        }
        if !capacity.iter().copied().all(positive) {
            return invalid("every heat capacity must be finite and positive");
        }
        let c = controls;
        if ![
            c.temperature_tolerance_k,
            c.largest_jump_k,
            c.transient_tolerance_k,
            c.end_time_s,
        ]
        .into_iter()
        .all(positive)
        {
            return invalid("tolerances, the largest jump and the end time must be positive");
        }
        if !(1e-6..=LARGEST_STEP).contains(&c.least_current_step) {
            return invalid("the least current step must be 1e-6 to 0.25");
        }
        if c.newton_max_iterations == 0 || !(1..=MAX_TIME_STEPS).contains(&c.max_time_steps) {
            return invalid("the step limits must be at least 1, and at most 100000 in time");
        }
        Ok(Self {
            balance,
            controls,
            cx,
            size: capacity.len(),
        })
    }

    fn fits(&self, values: &[f64]) -> Result<(), StabilityError> {
        if values.len() == self.size && values.iter().all(|v| v.is_finite()) {
            Ok(())
        } else {
            Err(StabilityError::Invalid {
                what: "a temperature is needed for each conductor",
            })
        }
    }

    /// The heat at a share of the current. Heat goes with its square.
    fn heat(&self, temperatures: &[f64], share: f64) -> Result<Vec<f64>, StabilityError> {
        self.cx
            .checkpoint()
            .map_err(|_| StabilityError::Cancelled)?;
        let mut heat = self.balance.heat(temperatures, self.cx)?;
        for q in &mut heat {
            *q *= share * share;
        }
        Ok(heat)
    }

    fn temperatures(&self, heat: &[f64]) -> Result<Vec<f64>, StabilityError> {
        Ok(self.balance.temperatures(heat, self.cx)?)
    }

    /// Columns of a central difference quotient in the temperatures, stored by
    /// rows.
    fn by_temperature(
        &self,
        at: &[f64],
        f: impl Fn(&[f64]) -> Result<Vec<f64>, StabilityError>,
    ) -> Result<Vec<f64>, StabilityError> {
        let n = self.size;
        let mut matrix = vec![0.0; n * n];
        for j in 0..n {
            let mut moved = at.to_vec();
            moved[j] = at[j] + PROBE_K;
            let ahead = f(&moved)?;
            moved[j] = at[j] - PROBE_K;
            let behind = f(&moved)?;
            for i in 0..n {
                matrix[i * n + j] = (ahead[i] - behind[i]) / (2.0 * PROBE_K);
            }
        }
        Ok(matrix)
    }

    /// The same in the heats, one-sided and of second order: with less than no
    /// heat in all, the surroundings' side of the balance has another shape.
    fn by_heat(
        &self,
        at: &[f64],
        value: &[f64],
        f: impl Fn(&[f64]) -> Result<Vec<f64>, StabilityError>,
    ) -> Result<Vec<f64>, StabilityError> {
        let n = self.size;
        let total: f64 = at.iter().sum();
        let reach = 1e-4 * total.abs().max(1e-2);
        let mut matrix = vec![0.0; n * n];
        for j in 0..n {
            let mut moved = at.to_vec();
            moved[j] = at[j] + reach;
            let near = f(&moved)?;
            moved[j] = 2.0f64.mul_add(reach, at[j]);
            let far = f(&moved)?;
            for i in 0..n {
                matrix[i * n + j] =
                    (4.0f64.mul_add(near[i], -far[i]) - 3.0 * value[i]) / (2.0 * reach);
            }
        }
        Ok(matrix)
    }

    /// Newton's method on `T = temperatures(heat(T))`.
    fn equilibrium(&self, start: &[f64], share: f64) -> Result<Equilibrium, StabilityError> {
        let n = self.size;
        let map = |t: &[f64]| self.temperatures(&self.heat(t, share)?);
        let mut now = start.to_vec();
        for _ in 0..self.controls.newton_max_iterations {
            let mut step: Vec<f64> = map(&now)?.iter().zip(&now).map(|(a, t)| a - t).collect();
            let mut matrix = self.by_temperature(&now, map)?;
            for (index, entry) in matrix.iter_mut().enumerate() {
                *entry = f64::from(u8::from(index % (n + 1) == 0)) - *entry;
            }
            lu(&matrix, n).map_err(|_| NEWTON)?.solve(&mut step);
            if !step.iter().all(|d| d.is_finite()) {
                return Err(NEWTON);
            }
            for (t, d) in now.iter_mut().zip(&step) {
                *t += d;
            }
            if largest(&step) <= self.controls.temperature_tolerance_k {
                let heat = self.heat(&now, share)?;
                let stability = self.stability(&now, &heat, share)?;
                return Ok(Equilibrium {
                    temperatures_k: now,
                    heat_w_per_m: heat,
                    stability,
                });
            }
        }
        Err(NEWTON)
    }

    fn stability(&self, at: &[f64], heat: &[f64], share: f64) -> Result<Stability, StabilityError> {
        let n = self.size;
        let stage = "the linearization";
        let failed = || StabilityError::NumericalNonconvergence { stage };
        let gained = self.by_temperature(at, |t| self.heat(t, share))?;
        let resistance = self.by_heat(heat, &self.temperatures(heat)?, |q| self.temperatures(q))?;
        // G is the inverse of what the heats do to the temperatures.
        let factor = lu(&resistance, n).map_err(|_| failed())?;
        let mut net = gained;
        for j in 0..n {
            let mut column = vec![0.0; n];
            column[j] = 1.0;
            factor.solve(&mut column);
            for i in 0..n {
                net[i * n + j] -= column[i];
            }
        }
        let size = net.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        let skew = (0..n)
            .flat_map(|i| (0..i).map(move |j| (i, j)))
            .fold(0.0, |m: f64, (i, j)| {
                m.max((net[i * n + j] - net[j * n + i]).abs())
            });
        let capacity = self.balance.capacity();
        let rates: Vec<C64> = net
            .iter()
            .enumerate()
            .map(|(index, v)| C64::new(v / capacity[index / n], 0.0))
            .collect();
        let largest_real_part_per_s = eig(&rates, n)
            .map_err(|_| failed())?
            .iter()
            .fold(f64::NEG_INFINITY, |m, value| m.max(value.re));
        let stable = largest_real_part_per_s < 0.0;
        let negative_definite = (skew <= SYMMETRIC * size).then(|| {
            let held: Vec<f64> = (0..n * n)
                .map(|index| -0.5 * (net[index] + net[index % n * n + index / n]))
                .collect();
            cholesky(&held, n).is_ok()
        });
        // The two tests ask one question. Where rounding answers it, neither
        // is taken.
        if !largest_real_part_per_s.is_finite() || negative_definite.is_some_and(|d| d != stable) {
            return Err(failed());
        }
        Ok(Stability {
            largest_real_part_per_s,
            negative_definite,
            stable,
        })
    }

    /// Follow the unloaded state as the current rises. None where the branch
    /// ends first, at a fold or where a table does.
    fn connected(&self) -> Result<Option<Equilibrium>, StabilityError> {
        let least = self.controls.least_current_step;
        let mut now = self.temperatures(&vec![0.0; self.size])?;
        let (mut share, mut step) = (0.0, LARGEST_STEP);
        let mut stable = true;
        loop {
            let next = if share + step >= 1.0 {
                1.0
            } else {
                share + step
            };
            let found = self.equilibrium(&now, next);
            let smallest = step <= least;
            match found {
                // A branch mostly loses its stability at a fold, where a large
                // step can land beyond it. So the first unstable state counts
                // only after the smallest step.
                Ok(reached)
                    if distance(&reached.temperatures_k, &now) <= self.controls.largest_jump_k
                        && (reached.stability.stable || smallest || !stable) =>
                {
                    if next >= 1.0 {
                        return Ok(Some(reached));
                    }
                    stable = reached.stability.stable;
                    now = reached.temperatures_k;
                    share = next;
                    step = (2.0 * step).min(LARGEST_STEP);
                    continue;
                }
                Err(StabilityError::Cancelled) => return Err(StabilityError::Cancelled),
                Err(StabilityError::Balance(e)) if smallest && !leaves_tables(&e) => {
                    return Err(e.into());
                }
                _ if smallest => return Ok(None),
                _ => {}
            }
            step = (0.5 * step).max(least);
        }
    }

    /// One implicit Euler step. Returns the heats that leave and the
    /// temperatures at its end.
    fn step(
        &self,
        from: &[f64],
        guess: &[f64],
        seconds: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), StabilityError> {
        let n = self.size;
        let capacity = self.balance.capacity();
        let left = |heat: &[f64]| -> Result<Vec<f64>, StabilityError> {
            let at = self.temperatures(heat)?;
            let made = self.heat(&at, 1.0)?;
            Ok((0..n)
                .map(|i| (capacity[i] / seconds).mul_add(at[i] - from[i], heat[i] - made[i]))
                .collect())
        };
        let mut heat = guess.to_vec();
        let mut before = self.temperatures(&heat)?;
        for _ in 0..self.controls.newton_max_iterations {
            let value = left(&heat)?;
            let matrix = self.by_heat(&heat, &value, left)?;
            let mut change = value;
            lu(&matrix, n).map_err(|_| NEWTON)?.solve(&mut change);
            if !change.iter().all(|d| d.is_finite()) {
                return Err(NEWTON);
            }
            for (q, d) in heat.iter_mut().zip(&change) {
                *q -= d;
            }
            let after = self.temperatures(&heat)?;
            let moved = distance(&after, &before);
            before = after;
            if moved <= self.controls.temperature_tolerance_k {
                return Ok((heat, before));
            }
        }
        Err(NEWTON)
    }

    /// One step against two halves of it. Their difference is the error of the
    /// first order, and what is left of it is of the second. Returns both ends
    /// and the heats at the second.
    fn halved(
        &self,
        from: &[f64],
        guess: &[f64],
        seconds: f64,
    ) -> Result<[Vec<f64>; 3], StabilityError> {
        let (_, one) = self.step(from, guess, seconds)?;
        let (heat, middle) = self.step(from, guess, 0.5 * seconds)?;
        let (heat, two) = self.step(&middle, &heat, 0.5 * seconds)?;
        Ok([one, two, heat])
    }

    /// The stable equilibrium at the full current that these temperatures have
    /// all but reached.
    fn settled(&self, now: &[f64]) -> Result<Option<Equilibrium>, StabilityError> {
        let reach = 100.0 * self.controls.transient_tolerance_k;
        match self.equilibrium(now, 1.0) {
            Err(StabilityError::Cancelled) => Err(StabilityError::Cancelled),
            Ok(state)
                if state.stability.stable && distance(&state.temperatures_k, now) <= reach =>
            {
                Ok(Some(state))
            }
            _ => Ok(None),
        }
    }

    fn march(&self, start: Option<&[f64]>, limits: &[f64]) -> Result<Transient, StabilityError> {
        let tolerance = self.controls.transient_tolerance_k;
        let mut now = match start {
            Some(start) => {
                self.fits(start)?;
                start.to_vec()
            }
            None => self.temperatures(&vec![0.0; self.size])?,
        };
        let mut leaving = vec![0.0; self.size];
        let mut trajectory = vec![TrajectoryPoint {
            time_s: 0.0,
            temperatures_k: now.clone(),
        }];
        let finish = |trajectory, end| Ok(Transient { trajectory, end });
        // Each conductor's last cooling, and its smallest rate since.
        let mut rising: Vec<(f64, f64)> = vec![(0.0, f64::INFINITY); self.size];
        let made = self.heat(&now, 1.0)?;
        // About one kelvin without any cooling.
        let mut seconds = made
            .iter()
            .zip(self.balance.capacity())
            .map(|(q, c)| c / q.abs().max(1e-6))
            .fold(self.controls.end_time_s, f64::min);
        let shortest = 1e-9 * seconds;
        // Kelvin per second: at first the one of the first step, then the last.
        let first = 1.0 / seconds;
        let mut pace = first;
        let mut time_s = 0.0;
        while trajectory.len() <= self.controls.max_time_steps {
            if time_s >= self.controls.end_time_s {
                return Err(StabilityError::Undecided {
                    time_s,
                    temperatures_k: now,
                });
            }
            let tried = self.halved(&now, &leaving, seconds);
            let [one, two, heat] = match tried {
                Ok(tried) => tried,
                Err(StabilityError::Cancelled) => return Err(StabilityError::Cancelled),
                Err(e) => {
                    // The end of a table is met once a step that would warm by
                    // less than the transient's own error still leaves it.
                    let least = match &e {
                        StabilityError::Balance(end) if leaves_tables(end) => {
                            (0.1 * tolerance / pace.max(first)).max(shortest)
                        }
                        _ => shortest,
                    };
                    if seconds > least {
                        seconds *= 0.25;
                        continue;
                    }
                    return match e {
                        StabilityError::Balance(end) if leaves_tables(&end) => {
                            finish(trajectory, TransientEnd::OutsideTables(end))
                        }
                        e => Err(e),
                    };
                }
            };
            let error = distance(&one, &two);
            if error > tolerance {
                if seconds <= shortest {
                    return Err(StabilityError::NumericalNonconvergence {
                        stage: "the transient's step control",
                    });
                }
                seconds *= (0.9 * (tolerance / error).sqrt()).clamp(0.1, 0.9);
                continue;
            }
            let next: Vec<f64> = two
                .iter()
                .zip(&one)
                .map(|(b, a)| 2.0f64.mul_add(*b, -a))
                .collect();
            for (i, since) in rising.iter_mut().enumerate() {
                let rate = (next[i] - now[i]) / seconds;
                *since = if rate > 0.0 {
                    (since.0, since.1.min(rate))
                } else {
                    (time_s + seconds, f64::INFINITY)
                };
            }
            let change = distance(&next, &now);
            time_s += seconds;
            pace = change / seconds;
            (now, leaving) = (next, heat);
            trajectory.push(TrajectoryPoint {
                time_s,
                temperatures_k: now.clone(),
            });
            if let Some(end) = crossed(&now, limits, &rising) {
                return finish(trajectory, end);
            }
            if change <= tolerance
                && let Some(reached) = self.settled(&now)?
            {
                return finish(trajectory, TransientEnd::Settled(reached));
            }
            let grown = 0.9 * (tolerance / error.max(1e-3 * tolerance)).sqrt();
            seconds = (seconds * grown.clamp(0.2, 2.0)).min(self.controls.end_time_s - time_s);
        }
        Err(StabilityError::NumericalNonconvergence {
            stage: "the transient within its step limit",
        })
    }
}

/// The first conductor above its limit that warmed to get there. `rising`
/// holds each one's last cooling and its smallest rate since. Cooling from a
/// start above the limit is no rise past it.
fn crossed(now: &[f64], limits: &[f64], rising: &[(f64, f64)]) -> Option<TransientEnd> {
    (0..now.len())
        .find(|&i| now[i] > limits[i] && rising[i].1.is_finite())
        .map(|conductor| TransientEnd::Crossed {
            conductor,
            rising_since_s: rising[conductor].0,
            least_rate_k_per_s: rising[conductor].1,
        })
}

fn largest(values: &[f64]) -> f64 {
    values.iter().fold(0.0, |m: f64, v| m.max(v.abs()))
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// The energy balance of a network's conductors in their installations, at the
/// cables' stated values. Each run of a conductor is one entry, by
/// installation and cable in the request's order.
pub struct ConductorBalance<'a> {
    map: Map<'a>,
    capacity: Vec<f64>,
}

impl<'a> ConductorBalance<'a> {
    /// The balance of the same request [`crate::solve_electrothermal`] takes,
    /// with each run's heat capacity, J/(m K).
    ///
    /// # Errors
    /// `Invalid`, and for cables in insulation `Cable`, `Section` and `Cancelled`.
    pub fn new(
        spec: &'a NetworkSpec,
        installations: &'a [Installation],
        controls: &'a ElectrothermalControls,
        capacity_j_per_m_k: Vec<f64>,
        cx: &Cx<'_>,
    ) -> Result<Self, ElectrothermalError> {
        let map = Map::new(spec, installations, controls, cx)?;
        if capacity_j_per_m_k.len() != map.elements.len() {
            return Err(invalid(
                "a heat capacity is needed for each conductor run",
                "request",
            ));
        }
        Ok(Self {
            map,
            capacity: capacity_j_per_m_k,
        })
    }
}

impl EnergyBalance for ConductorBalance<'_> {
    fn heat(&self, temperatures_k: &[f64], cx: &Cx<'_>) -> Result<Vec<f64>, ElectrothermalError> {
        let circuit = self.map.circuit(temperatures_k, cx)?;
        Ok(circuit
            .currents
            .iter()
            .zip(&circuit.per_metre)
            .map(|(current, r)| current * current * r)
            .collect())
    }

    fn temperatures(
        &self,
        heat_w_per_m: &[f64],
        cx: &Cx<'_>,
    ) -> Result<Vec<f64>, ElectrothermalError> {
        self.map.temperatures(heat_w_per_m, cx)
    }

    fn capacity(&self) -> &[f64] {
        &self.capacity
    }
}
