//! Identify modes across a sequence of model orders in a measured frequency response.
//!
//! [`crate::identify_multichannel`] starts each order from an evenly spaced set of poles
//! and uses the last order to select modes. On a hammered aluminium plate
//! (`examples/modes/`), a reference implementation found none of the ten modes
//! at order 16 and all ten at order 24 when using 24 measurement points.
//!
//! [`survey`] starts each order from the previous fit and adds a pair of poles
//! near the largest remaining response error. It stops when higher orders cease
//! to improve the fit appreciably. It tracks stable poles across the full sequence.
//! Removing each candidate and refitting the residues measures its contribution.
//! The result includes rejected candidates and the reasons for rejection.
//!
//! The stopping and selection constants are fitted to twelve choices of channels
//! and frequency band from that plate. Removing a physical mode cost at least
//! seven of its bandwidths of frequency lines, while no spurious pole cost more
//! than four. Tests also cover synthetic measurements with up to 10% noise.
//! This calibration has only one measured specimen.

use crate::{
    FrfData, ModalIdError, Mode, StabilizationRule, estimate_snr, exponential_window_rate,
    unwindow_parameters,
};
use fs_la::factor::qr;
use fs_math::c64::C64;
use fs_math::det;
use fs_vfit::mimo::common_pole_vector_fit_from;
use fs_vfit::vf::FitOptions;
use fs_vfit::{PoleTerm, RationalModel};

const TAU: f64 = core::f64::consts::TAU;
/// Relocations at each order.
const RELOCATIONS: usize = 10;
/// The climb ends when this many further orders have lowered the misfit by less than a tenth...
const FURTHER_ORDERS: usize = 4;
const LOWERED_TO: f64 = 0.9;
/// ...and it is below this part of the response.
const EXPLAINED: f64 = 0.5;
/// A pole is kept when taking it out costs as much as leaving this many of its own widths of lines unexplained...
const WORTH_WIDTHS: f64 = 5.0;
/// ...or as this many lines of the misfit that is there anyway, provided it carries at least a thousandth of the
/// response over its own width.
const WORTH_LINES: f64 = 200.0;
const WORTH_RESPONSE: f64 = 1.0e-3;

/// What [`survey`] may be told. The defaults suit an ordinary hammer test.
#[derive(Debug, Clone, Copy)]
pub struct SurveyOptions {
    /// The climb ends at this order (a mode takes two) if not before.
    pub max_order: usize,
    /// Signal-to-noise power ratio below which no mode is looked for.
    pub snr_floor: f64,
    /// When a pole of one order is the same as one of the next, and for how many orders it has to stay.
    pub rule: StabilizationRule,
    /// Time constant [s] of an exponential window that was applied to the measured time records.
    pub window_tau: Option<f64>,
}

impl Default for SurveyOptions {
    fn default() -> Self {
        SurveyOptions {
            max_order: 64,
            snr_floor: 10.0,
            rule: StabilizationRule::default(),
            window_tau: None,
        }
    }
}

/// What the fit loses when a pole is taken out of it and all residues are fitted again.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Worth {
    /// The squared misfit it adds, as a share of the response, summed over the lines and divided by the number of lines
    /// within the half-power width of the pole.
    pub widths: f64,
    /// The same sum over the mean squared misfit of one line.
    pub lines: f64,
}

/// One order of the climb.
#[derive(Debug, Clone)]
pub struct SurveyOrder {
    /// Number of poles, a pair counting two.
    pub order: usize,
    /// Root mean square over the lines of the misfit of all channels together, as a share of their response.
    pub misfit: f64,
    /// Natural angular frequency [rad/s] and damping ratio of every pair.
    pub poles: Vec<(f64, f64)>,
}

/// Why the climb ended.
#[derive(Debug, Clone, PartialEq)]
pub enum ClimbEnd {
    /// Further orders explained no more.
    Settled,
    /// At the highest order that was allowed or that the number of lines admits. Modes may be missing.
    HighestOrder,
    /// The fit of the next order failed. Modes may be missing.
    FitFailed(String),
}

/// A mode and why it is believed.
#[derive(Debug, Clone)]
pub struct SurveyedMode {
    /// Frequency, damping, shape, and half the difference between the two half-grids (NaN when one of them lost it).
    pub mode: Mode,
    /// Orders over which it stayed.
    pub stable_orders: usize,
    /// What the fit loses without it.
    pub worth: Worth,
    /// Half-power width over the distance of two lines. Below one, the damping rests on very few lines.
    pub width_in_lines: f64,
}

/// A pole that stayed over the orders, but that the fit hardly misses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DoubtfulPole {
    /// Natural frequency [Hz].
    pub frequency_hz: f64,
    /// Damping ratio.
    pub damping_ratio: f64,
    /// What the fit lost when it was taken out.
    pub worth: Worth,
}

/// What [`survey`] found.
#[derive(Debug, Clone)]
pub struct Survey {
    /// Ascending in frequency. May be empty.
    pub modes: Vec<SurveyedMode>,
    /// In the order in which they were taken out, the least first.
    pub doubtful: Vec<DoubtfulPole>,
    /// Signal-to-noise power ratio, as [`estimate_snr`] sees it.
    pub snr: f64,
    /// The whole climb.
    pub orders: Vec<SurveyOrder>,
    /// Why it ended.
    pub end: ClimbEnd,
    /// What the modes alone, with a constant for each channel, leave unexplained: a share of the response, root mean
    /// square over the lines.
    pub misfit: f64,
}

/// Natural angular frequency [rad/s] and damping ratio.
type Pole = (f64, f64);

/// Find the modes that all channels share, between the first and the last line.
///
/// Channels carry one response each to the same input in compatible units, on the Laplace axis. A mode absent at one
/// channel is found from the others. Two modes at one frequency come out as one, with a combined shape.
///
/// The spread of the half-grids is no confidence interval: both share every systematic error of the measurement.
///
/// # Errors
/// [`ModalIdError::Shape`] for malformed data, fewer than twelve lines or a bad window; [`ModalIdError::SnrTooLow`];
/// [`ModalIdError::Fit`] when the first orders cannot be fitted.
pub fn survey(data: &FrfData, opts: &SurveyOptions) -> Result<Survey, ModalIdError> {
    data.validate()?;
    if data.omega.len() < 12 {
        return Err(ModalIdError::Shape {
            what: "a survey needs at least twelve lines",
        });
    }
    let rule = opts.rule;
    if !opts.snr_floor.is_finite()
        || opts.snr_floor < 0.0
        || !rule.freq_tol.is_finite()
        || rule.freq_tol < 0.0
        || !rule.damp_tol.is_finite()
        || rule.damp_tol < 0.0
        || rule.required_runs == 0
    {
        return Err(ModalIdError::Shape {
            what: "a survey needs finite nonnegative tolerances and SNR floor and at least one stable order",
        });
    }
    let highest = opts.max_order.min(data.omega.len() - 2);
    if highest / 2 < rule.required_runs {
        return Err(ModalIdError::Shape {
            what: "the maximum order cannot supply the required consecutive pole pairs",
        });
    }
    // Each common-denominator fit can stack two rows per frequency and
    // channel. Bound its dense matrix before allocating any fitted arrays.
    if data
        .omega
        .len()
        .saturating_mul(data.channels.len())
        .saturating_mul(highest + 1)
        > 8_388_608
    {
        return Err(ModalIdError::Shape {
            what: "survey exceeds the 128 MiB shared fitting matrix budget, choose a narrower frequency band",
        });
    }
    if let Some(tau) = opts.window_tau {
        exponential_window_rate(tau)?;
    }
    let snr = estimate_snr(data);
    if snr.is_nan() || snr < opts.snr_floor {
        return Err(ModalIdError::SnrTooLow {
            snr,
            floor: opts.snr_floor,
        });
    }
    let omega = &data.omega;
    // Use one common power of two so opposite signs, calibrated channel
    // ratios and frequency selection survive extreme response units.
    let scale = data.survey_scale();
    let normalized = data
        .channels
        .iter()
        .map(|channel| {
            channel
                .h
                .iter()
                .map(|h| C64::new(h.re / scale, h.im / scale))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let responses: Vec<&[C64]> = normalized.iter().map(Vec::as_slice).collect();
    let climb = climb(omega, &responses, opts)?;
    let mut kept = stable(omega, &climb.orders, &opts.rule);
    let mut doubtful = Vec::new();
    let weighed = loop {
        let poles: Vec<Pole> = kept.iter().map(|track| track.at).collect();
        let weighed = weigh(omega, &responses, &poles);
        if !weighed.misfit.is_finite()
            || weighed
                .worth
                .iter()
                .any(|worth| !worth.widths.is_finite() || worth.lines.is_nan())
        {
            return Err(ModalIdError::Fit(
                "the residue fit is singular or non-finite".to_owned(),
            ));
        }
        let least = (0..kept.len())
            .filter(|&k| !weighed.worth[k].enough())
            .min_by(|&a, &b| weighed.worth[a].lines.total_cmp(&weighed.worth[b].lines));
        let Some(k) = least else {
            break weighed;
        };
        let (wn, zeta) = kept.remove(k).at;
        doubtful.push(DoubtfulPole {
            frequency_hz: wn / TAU,
            damping_ratio: zeta,
            worth: weighed.worth[k],
        });
    };
    let halves = [0, 1].map(|parity| half_grid(omega, &responses, parity, &climb.poles));
    let mut modes = Vec::with_capacity(kept.len());
    for (k, track) in kept.iter().enumerate() {
        let (wn, zeta) = track.at;
        let mut ends = Vec::with_capacity(2);
        for half in &halves {
            let nearest = half
                .iter()
                .min_by(|a, b| (a.0 - wn).abs().total_cmp(&(b.0 - wn).abs()))
                .filter(|pole| (pole.0 - wn).abs() <= opts.rule.freq_tol * wn);
            if let Some(&(w, z)) = nearest {
                ends.push(unwindow_parameters(w, z, opts.window_tau)?);
            }
        }
        let (frequency_ci_hz, damping_ci) = match ends.as_slice() {
            [a, b] => (0.5 * (a.0 - b.0).abs() / TAU, 0.5 * (a.1 - b.1).abs()),
            _ => (f64::NAN, f64::NAN),
        };
        let (true_wn, true_zeta) = unwindow_parameters(wn, zeta, opts.window_tau)?;
        let shape: Vec<C64> = weighed.residues[k].iter().map(|r| r.scale(scale)).collect();
        if shape.iter().any(|h| !h.re.is_finite() || !h.im.is_finite()) {
            return Err(ModalIdError::Fit(
                "the fitted mode shape is outside the range of its response units".to_owned(),
            ));
        }
        modes.push(SurveyedMode {
            mode: Mode {
                frequency_hz: true_wn / TAU,
                damping_ratio: true_zeta,
                shape,
                frequency_ci_hz,
                damping_ci,
            },
            stable_orders: track.last - track.first + 1,
            worth: weighed.worth[k],
            width_in_lines: 2.0 * zeta * wn / spacing(omega, wn),
        });
    }
    modes.sort_by(|a, b| a.mode.frequency_hz.total_cmp(&b.mode.frequency_hz));
    Ok(Survey {
        modes,
        doubtful,
        snr,
        orders: climb.orders,
        end: climb.end,
        misfit: weighed.misfit,
    })
}

impl FrfData {
    fn survey_scale(&self) -> f64 {
        let peak = self
            .channels
            .iter()
            .map(|c| crate::shape_scale(&c.h))
            .fold(0.0_f64, f64::max);
        // Retain the exponent and clear the significand. Clamp subnormals
        // to the smallest normal divisor to keep zero input well defined.
        f64::from_bits(peak.max(f64::MIN_POSITIVE).to_bits() & (0x7ff_u64 << 52))
    }

    /// How long after its input the energy of the responses comes, on average over channels and lines [s].
    ///
    /// The answer of a real part comes after the blow, so this is positive on the Laplace axis, where the phase falls
    /// through every resonance. A clearly negative delay says that the responses are conjugated.
    #[must_use]
    pub fn mean_delay(&self) -> f64 {
        let scale = self.survey_scale();
        let (mut turned, mut path) = (0.0, 0.0);
        for channel in &self.channels {
            for (h, w) in channel.h.windows(2).zip(self.omega.windows(2)) {
                let [a, b] = [h[0], h[1]].map(|z| C64::new(z.re / scale, z.im / scale));
                turned -= (a.conj() * b).im;
                path += a.abs() * b.abs() * (w[1] - w[0]);
            }
        }
        if path > 0.0 { turned / path } else { 0.0 }
    }
}

impl Worth {
    fn enough(self) -> bool {
        self.widths >= WORTH_WIDTHS
            || (self.lines >= WORTH_LINES && self.widths >= WORTH_RESPONSE * WORTH_RESPONSE)
    }
}

struct Climb {
    orders: Vec<SurveyOrder>,
    /// Of the last order.
    poles: Vec<PoleTerm>,
    end: ClimbEnd,
}

fn climb(omega: &[f64], responses: &[&[C64]], opts: &SurveyOptions) -> Result<Climb, ModalIdError> {
    let pair = |w: f64, zeta: f64| PoleTerm::Pair {
        pole: C64::new(-zeta * w, w),
        residue: C64::ZERO,
    };
    let fit = FitOptions {
        fit_e: false,
        iterations: RELOCATIONS,
        ..FitOptions::new(2)
    };
    let highest = opts.max_order.min(omega.len() - 2);
    let mut climb = Climb {
        orders: Vec::new(),
        poles: Vec::new(),
        end: ClimbEnd::HighestOrder,
    };
    let mut next = pair(0.5 * (omega[0] + omega[omega.len() - 1]), 0.01);
    loop {
        let mut start = climb.poles.clone();
        start.push(next);
        let order = start.iter().map(PoleTerm::state_dim).sum();
        if order > highest {
            return Ok(climb);
        }
        let (models, report) = match common_pole_vector_fit_from(omega, responses, &start, &fit) {
            Ok(fitted) => fitted,
            Err(why) if climb.orders.len() < opts.rule.required_runs => {
                return Err(ModalIdError::Fit(why.to_string()));
            }
            Err(why) => {
                climb.end = ClimbEnd::FitFailed(why.to_string());
                return Ok(climb);
            }
        };
        climb.poles.clone_from(&models[0].terms);
        climb.orders.push(SurveyOrder {
            order,
            misfit: report.weighted_rms,
            poles: pairs(&climb.poles),
        });
        if settled(&climb.orders) {
            climb.end = ClimbEnd::Settled;
            return Ok(climb);
        }
        next = pair(omega[worst_line(omega, responses, &models)], 0.005);
    }
}

fn settled(orders: &[SurveyOrder]) -> bool {
    let Some((now, before)) = orders.split_last() else {
        return false;
    };
    now.misfit < EXPLAINED
        && before
            .iter()
            .nth_back(FURTHER_ORDERS - 1)
            .is_some_and(|earlier| now.misfit > LOWERED_TO * earlier.misfit)
}

/// Pairs only: a real pole is no vibration.
fn pairs(terms: &[PoleTerm]) -> Vec<Pole> {
    let mut poles: Vec<Pole> = terms
        .iter()
        .filter_map(|term| match term {
            PoleTerm::Pair { pole, .. } => Some((pole.abs(), -pole.re / pole.abs())),
            PoleTerm::Real { .. } => None,
        })
        .collect();
    poles.sort_by(|a, b| a.0.total_cmp(&b.0));
    poles
}

/// The line in the middle of the three neighbours that are explained worst.
fn worst_line(omega: &[f64], responses: &[&[C64]], models: &[RationalModel]) -> usize {
    let missed: Vec<f64> = omega
        .iter()
        .enumerate()
        .map(|(i, &w)| {
            let (mut off, mut size) = (0.0, 0.0);
            for (h, model) in responses.iter().zip(models) {
                off += (model.eval_iw(w) - h[i]).norm_sq();
                size += h[i].norm_sq();
            }
            if size > 0.0 { off / size } else { 0.0 }
        })
        .collect();
    let around = |i: usize| -> f64 {
        missed[i.saturating_sub(1)..(i + 2).min(missed.len())]
            .iter()
            .sum()
    };
    let mut worst = (0, 0.0);
    for i in 0..missed.len() {
        let here = around(i);
        if here > worst.1 {
            worst = (i, here);
        }
    }
    worst.0
}

/// One pole through the orders that hold it.
struct Track {
    /// In the last of them.
    at: Pole,
    first: usize,
    last: usize,
}

/// Distance of the lines around `w` [rad/s].
fn spacing(omega: &[f64], w: f64) -> f64 {
    let next = omega
        .partition_point(|&line| line < w)
        .clamp(1, omega.len() - 1);
    omega[next] - omega[next - 1]
}

/// The poles between the first and the last line that stay for as many orders as the rule wants, each once.
fn stable(omega: &[f64], orders: &[SurveyOrder], rule: &StabilizationRule) -> Vec<Track> {
    // Two dampings are the same when the widths they give differ by less than half the distance of two lines, whatever
    // the rule says: the lines cannot tell them apart.
    let same = |a: Pole, b: Pole| {
        let damping = (rule.damp_tol * a.1).max(0.25 * spacing(omega, a.0) / a.0);
        (a.0 - b.0).abs() <= rule.freq_tol * a.0 && (a.1 - b.1).abs() <= damping
    };
    let mut tracks: Vec<Track> = Vec::new();
    for (at, order) in orders.iter().enumerate() {
        // The nearest frequencies first; a pole continues one track and a track takes one pole.
        let mut near: Vec<(f64, usize, usize)> = Vec::new();
        for (t, track) in tracks.iter().enumerate() {
            if track.last + 1 != at {
                continue;
            }
            for (p, &pole) in order.poles.iter().enumerate() {
                if same(pole, track.at) {
                    near.push(((pole.0 - track.at.0).abs(), t, p));
                }
            }
        }
        near.sort_by(|a, b| a.0.total_cmp(&b.0).then((a.1, a.2).cmp(&(b.1, b.2))));
        let mut taken = vec![false; order.poles.len()];
        for (_, t, p) in near {
            if tracks[t].last != at && !taken[p] {
                taken[p] = true;
                tracks[t].at = order.poles[p];
                tracks[t].last = at;
            }
        }
        for (p, &pole) in order.poles.iter().enumerate() {
            if !taken[p] {
                tracks.push(Track {
                    at: pole,
                    first: at,
                    last: at,
                });
            }
        }
    }
    let band = omega[0]..=omega[omega.len() - 1];
    tracks.retain(|t| t.last - t.first + 1 >= rule.required_runs.max(1) && band.contains(&t.at.0));
    // The longest first, then the one that reaches the higher order.
    tracks.sort_by(|a, b| {
        (b.last - b.first)
            .cmp(&(a.last - a.first))
            .then(b.last.cmp(&a.last))
            .then(a.at.0.total_cmp(&b.at.0))
    });
    let mut kept: Vec<Track> = Vec::new();
    for track in tracks {
        // A pole that moved comes back as another track, but never beside the first one. Two that stand beside each other
        // are two, unless they are five times closer than one may move.
        let again = kept.iter().any(|other| {
            let apart = (track.at.0 - other.at.0).abs() / track.at.0;
            let together = track.first <= other.last && other.first <= track.last;
            apart <= rule.freq_tol / 5.0 || (apart <= rule.freq_tol && !together)
        });
        if !again {
            kept.push(track);
        }
    }
    // Every pole takes two unknowns of each channel; four lines give eight equations.
    kept.truncate(omega.len() / 4);
    kept.sort_by(|a, b| a.at.0.total_cmp(&b.at.0));
    kept
}

struct Weighed {
    worth: Vec<Worth>,
    /// For each pole one for each channel.
    residues: Vec<Vec<C64>>,
    misfit: f64,
}

/// Fit residues at `poles` and a constant to every channel, each line divided by the size of the response there, and say
/// what each pole is worth.
///
/// Leaving columns `J` out of a least-squares problem with matrix `A` and solution `x` raises the sum of squares by
/// `x_J' [((A'A)^-1)_JJ]^-1 x_J`, so one factorization serves all poles.
fn weigh(omega: &[f64], responses: &[&[C64]], poles: &[Pole]) -> Weighed {
    let (rows, columns) = (2 * omega.len(), 2 * poles.len() + 1);
    let weights: Vec<f64> = (0..omega.len())
        .map(|i| {
            let size = responses
                .iter()
                .fold(0.0, |size, h| det::hypot(size, h[i].abs()));
            if size > 0.0 { 1.0 / size } else { 1.0 }
        })
        .collect();
    let mut a = vec![0.0; rows * columns];
    for (i, (&w, &weight)) in omega.iter().zip(&weights).enumerate() {
        for (k, &(wn, zeta)) in poles.iter().enumerate() {
            let s = C64::new(0.0, w);
            let pole = C64::new(-zeta * wn, wn * det::sqrt((1.0 - zeta) * (1.0 + zeta)));
            let (up, down) = ((s - pole).recip(), (s - pole.conj()).recip());
            // For the real and the imaginary part of the residue: 1/(s-p) + 1/(s-p*) and i/(s-p) - i/(s-p*).
            let (sum, difference) = (up + down, up - down);
            a[2 * i * columns + 2 * k] = weight * sum.re;
            a[(2 * i + 1) * columns + 2 * k] = weight * sum.im;
            a[2 * i * columns + 2 * k + 1] = -weight * difference.im;
            a[(2 * i + 1) * columns + 2 * k + 1] = weight * difference.re;
        }
        a[2 * i * columns + columns - 1] = weight;
    }
    let sizes: Vec<f64> = (0..columns)
        .map(|j| det::sqrt((0..rows).map(|i| a[i * columns + j].powi(2)).sum::<f64>()))
        .collect();
    for row in a.chunks_exact_mut(columns) {
        for (value, size) in row.iter_mut().zip(&sizes) {
            *value /= size;
        }
    }
    let factor = qr(&a, rows, columns);
    let mut inverse = vec![0.0; columns * columns];
    for j in 0..columns {
        for i in (0..=j).rev() {
            let known: f64 = (i + 1..=j)
                .map(|l| factor.r(i, l) * inverse[l * columns + j])
                .sum();
            inverse[i * columns + j] = (f64::from(u8::from(i == j)) - known) / factor.r(i, i);
        }
    }
    // The inverse of the 2x2 block of (A'A)^-1 that belongs to a pole.
    let blocks: Vec<[f64; 3]> = (0..poles.len())
        .map(|k| {
            let row = |r: usize| &inverse[r * columns..(r + 1) * columns];
            let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
            let (x, y) = (row(2 * k), row(2 * k + 1));
            let (xx, xy, yy) = (dot(x, x), dot(x, y), dot(y, y));
            let volume = xx * yy - xy * xy;
            [yy / volume, -xy / volume, xx / volume]
        })
        .collect();
    let mut residues = vec![Vec::with_capacity(responses.len()); poles.len()];
    let mut costs = vec![0.0; poles.len()];
    let mut missed = 0.0;
    for h in responses {
        let mut y: Vec<f64> = h
            .iter()
            .zip(&weights)
            .flat_map(|(h, weight)| [weight * h.re, weight * h.im])
            .collect();
        factor.apply_qt(&mut y);
        let (seen, left) = y.split_at(columns);
        missed += left.iter().map(|value| value * value).sum::<f64>();
        let x: Vec<f64> = (0..columns)
            .map(|i| {
                (i..columns)
                    .map(|j| inverse[i * columns + j] * seen[j])
                    .sum()
            })
            .collect();
        for (k, [xx, xy, yy]) in blocks.iter().enumerate() {
            let (re, im) = (x[2 * k], x[2 * k + 1]);
            costs[k] += xx * re * re + 2.0 * xy * re * im + yy * im * im;
            residues[k].push(C64::new(re / sizes[2 * k], im / sizes[2 * k + 1]));
        }
    }
    let line = missed / omega.len() as f64;
    let worth = poles
        .iter()
        .zip(&costs)
        .map(|(&(wn, zeta), cost)| {
            let own = omega.iter().filter(|&&w| (w - wn).abs() <= zeta * wn);
            Worth {
                widths: cost / own.count().max(1) as f64,
                lines: cost / line,
            }
        })
        .collect();
    Weighed {
        worth,
        residues,
        misfit: det::sqrt(line),
    }
}

/// The poles of every second line, started from those of all lines. None when that fit fails.
fn half_grid(omega: &[f64], responses: &[&[C64]], parity: usize, start: &[PoleTerm]) -> Vec<Pole> {
    let every_second =
        |values: &[C64]| -> Vec<C64> { values.iter().skip(parity).step_by(2).copied().collect() };
    let omega: Vec<f64> = omega.iter().skip(parity).step_by(2).copied().collect();
    let halves: Vec<Vec<C64>> = responses.iter().map(|h| every_second(h)).collect();
    let halves: Vec<&[C64]> = halves.iter().map(Vec::as_slice).collect();
    let fit = FitOptions {
        fit_e: false,
        iterations: RELOCATIONS,
        ..FitOptions::new(2)
    };
    common_pole_vector_fit_from(&omega, &halves, start, &fit)
        .map_or_else(|_| Vec::new(), |(models, _)| pairs(&models[0].terms))
}

#[cfg(test)]
mod tests;
