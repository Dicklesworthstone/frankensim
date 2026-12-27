//! The flat ends of a rigid body that stands free, as they are heard round
//! its rims. A loudspeaker in the end of its can, a fan's housing with two
//! covers, a hatch on a tank and a film stretched over a tube are such ends.
//!
//! A sum over an end's motion gives its sound as if the end lay in an infinite
//! rigid wall ([`crate::Mic`]). Without the wall long waves pass round the
//! body: each end is heard on every side at half that pressure, and the two
//! ends add or cancel. Short waves leave along the end's normal as the wall
//! would have them, are half as strong level with the end, and only a little
//! of them bends round the rim to the side behind.
//!
//! What lies between is the surface equation of the closed cylinder itself,
//! solved once for all sizes by `fs_bem::revolved_radiation`
//! (`crates/fs-bem/examples/revolved_end_shadow.rs`) and kept in
//! `data/end-shadow-closed-cylinders.tsv`: the free body's far pressure over
//! the wall's, as the mean over the end. Behind an end's plane the wall's
//! pressure is that at the mirror image of the place. No number is adjusted.
//! Above the table's highest wavenumber the wave from the rim goes on with the
//! phase it has there and falls as one over the root of the wavenumber.
//!
//! No claim: where on the end the sound leaves (the table is the end's mean),
//! a place within two radii of an end, ends that are not parallel, the load of
//! the air on the ends, which belongs to their own solver, and scattering by
//! anything but the body.

use crate::kit::OUT_RATE;
use crate::suspended::Carry;
use crate::{Floor, Instrument, Mic};
use fs_math::c64::C64;
use fs_math::det;
use std::f64::consts::{FRAC_PI_2, PI};
use std::sync::LazyLock;

const TABLE_FORMAT: &str = "frankensim.vkplate-end-shadow.v1";
static TABLE: LazyLock<Result<Table, String>> =
    LazyLock::new(|| Table::parse(include_str!("../data/end-shadow-closed-cylinders.tsv")));
/// Samples by which a path's filter begins before the straight sound. The way
/// round a rim is never the shorter one, but a filter that ends at the Nyquist
/// frequency spreads over a few samples to both sides.
pub const LEAD: usize = 8;
const TAPS: usize = LEAD + 128;
/// Length of the period over which the response is sampled in frequency.
const PERIOD: usize = 1024;
/// A receiver level with an end is taken this far in front of it [m].
const LEVEL_M: f64 = 1e-3;

/// A rigid cylinder along z that is closed by two flat ends and stands free.
/// Its upper end faces +z at `top`, the lower one faces -z.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FreeCylinder {
    /// Middle of the upper end [m].
    pub top: [f64; 3],
    pub radius: f64,
    pub depth: f64,
}

/// One end on its way to one place: where the end is heard as in a wall, and
/// what makes of that sound the one that comes round the free body's rim.
#[derive(Clone, Debug)]
pub struct EndPath {
    pub place: [f64; 3],
    /// Impulse response at the output's rate, [`LEAD`] samples early.
    pub taps: Vec<f64>,
}

struct Table {
    ka: Vec<f64>,
    /// Above the end's plane [rad].
    elevations: Vec<f64>,
    depths: Vec<f64>,
    /// `[depth][wavenumber][elevation]`, time factor exp(+i w t).
    values: Vec<C64>,
}

impl Table {
    fn parse(text: &str) -> Result<Table, String> {
        let bad = |what: &str| format!("end shadow table: {what}");
        let mut lines = text.lines();
        if lines.next() != Some(TABLE_FORMAT) {
            return Err(bad("another format"));
        }
        let mut table = Table { ka: vec![], elevations: vec![], depths: vec![], values: vec![] };
        for line in lines {
            let (key, rest) = line.split_once('\t').ok_or_else(|| bad("a row without cells"))?;
            let number = |cell: &str| cell.parse::<f64>().ok().filter(|v| v.is_finite()).ok_or_else(|| bad(cell));
            match key {
                "declaration" => {}
                "ka" => table.ka = rest.split('\t').map(number).collect::<Result<_, _>>()?,
                "elevation" => {
                    table.elevations = rest.split('\t').map(|c| number(c).map(f64::to_radians)).collect::<Result<_, _>>()?;
                }
                "depth" => table.depths.push(number(rest.split('\t').next().unwrap_or(""))?),
                "v" => {
                    for cell in rest.split('\t') {
                        let (re, im) = cell.split_once(' ').ok_or_else(|| bad(cell))?;
                        table.values.push(C64::new(1e-4 * number(re)?, -1e-4 * number(im)?));
                    }
                }
                other => return Err(bad(other)),
            }
        }
        let rises = |v: &[f64]| v.len() > 1 && v.windows(2).all(|w| w[0] < w[1]);
        if !rises(&table.ka)
            || !rises(&table.elevations)
            || !rises(&table.depths)
            || table.ka[0] <= 0.0
            || (table.elevations[0] + FRAC_PI_2).abs() > 1e-9
            || (table.elevations[table.elevations.len() - 1] - FRAC_PI_2).abs() > 1e-9
            || table.values.len() != table.ka.len() * table.elevations.len() * table.depths.len()
        {
            return Err(bad("its rows do not fit together"));
        }
        Ok(table)
    }

    /// The free body's pressure over the wall's at every wavenumber of the
    /// table, for this depth in radii and this elevation.
    fn row(&self, depth: f64, elevation: f64) -> Result<Vec<C64>, String> {
        let (first, last) = (self.depths[0], self.depths[self.depths.len() - 1]);
        // A depth given as two lengths comes back from their quotient a rounding away from an end of the table.
        if !(first * (1.0 - 1e-12)..=last * (1.0 + 1e-12)).contains(&depth) {
            return Err(format!("end shadow table: a body {depth:.2} radii deep, it holds {first} to {last}"));
        }
        let (d, s) = between(&self.depths, depth);
        let (e, t) = between(&self.elevations, elevation);
        let (rows, columns) = (self.ka.len(), self.elevations.len());
        let at = |d: usize, k: usize, e: usize| self.values[(d * rows + k) * columns + e];
        let along = |d: usize, k: usize| at(d, k, e).scale(1.0 - t) + at(d, k, e + 1).scale(t);
        Ok((0..rows).map(|k| along(d, k).scale(1.0 - s) + along(d + 1, k).scale(s)).collect())
    }
}

/// The step of a rising list that `x` lies on, and how far along it.
fn between(list: &[f64], x: f64) -> (usize, f64) {
    let i = list.partition_point(|&v| v <= x).clamp(1, list.len() - 1) - 1;
    (i, ((x - list[i]) / (list[i + 1] - list[i])).clamp(0.0, 1.0))
}

impl FreeCylinder {
    /// How `place` hears the two ends, the upper one first, in gas of this
    /// speed of sound [m/s] and at this output rate [Hz].
    ///
    /// # Errors
    /// Refuses a body that is not a cylinder of the table's depths, a place
    /// within two radii of an end's middle and a rate or speed that is not
    /// positive.
    pub fn paths(&self, place: [f64; 3], speed: f64, rate: f64) -> Result<[EndPath; 2], String> {
        let sizes = [self.radius, self.depth, speed, rate];
        if !sizes.iter().all(|v| v.is_finite() && *v > 0.0) || !self.top.iter().chain(&place).all(|v| v.is_finite()) {
            return Err("free cylinder: need a finite place and positive radius, depth, speed of sound and rate".into());
        }
        let table = TABLE.as_ref().map_err(Clone::clone)?;
        let end = |facing: f64, plane: f64| -> Result<EndPath, String> {
            let height = facing * (place[2] - plane);
            let away = (place[0] - self.top[0]).hypot(place[1] - self.top[1]);
            let distance = away.hypot(height);
            if distance < 2.0 * self.radius {
                return Err(format!("free cylinder: {place:?} lies within two radii of an end's middle"));
            }
            let elevation = det::asin((height / distance).clamp(-1.0, 1.0));
            Ok(EndPath {
                place: [place[0], place[1], plane + facing * height.abs().max(LEVEL_M)],
                taps: taps(&table.ka, &table.row(self.depth / self.radius, elevation)?, elevation, self.radius / speed, rate),
            })
        };
        Ok([end(1.0, self.top[2])?, end(-1.0, self.top[2] - self.depth)?])
    }
}

/// Impulse response of `row`, given at the wavenumbers `ka`, for an end that
/// sound crosses by one radius in `crossing_s`.
fn taps(ka: &[f64], row: &[C64], elevation: f64, crossing_s: f64, rate: f64) -> Vec<f64> {
    let last = ka.len() - 1;
    // What short waves tend to: the wall's own in front, half of it level with the end, nothing behind.
    let limit = if elevation.abs() < 1e-3 { 0.5 } else if elevation > 0.0 { 1.0 } else { 0.0 };
    let rim = |i: usize| row[i] - C64::from_re(limit);
    // How the rim's wave turns with the wavenumber over the table's last fifth.
    let from = ka.partition_point(|&x| x < 0.8 * ka[last]).min(last - 1);
    let turned: f64 = (from..last)
        .map(|i| {
            let step = rim(i + 1) * C64::new(rim(i).re, -rim(i).im);
            det::atan2(step.im, step.re)
        })
        .sum();
    let turn = turned / (ka[last] - ka[from]);
    let response = |x: f64| {
        if x > ka[last] {
            let (s, c) = det::sin_cos(turn * (x - ka[last]));
            return C64::from_re(limit) + (rim(last) * C64::new(c, s)).scale((ka[last] / x).sqrt());
        }
        // The longest waves pass every side of the body alike.
        if x < ka[0] {
            return C64::from_re(0.5) + (row[0] - C64::from_re(0.5)).scale(x / ka[0]);
        }
        let (i, t) = between(ka, x);
        row[i].scale(1.0 - t) + row[i + 1].scale(t)
    };
    let half = PERIOD / 2;
    let bins: Vec<C64> = (0..=half).map(|b| response(2.0 * PI * rate * b as f64 / PERIOD as f64 * crossing_s)).collect();
    (0..TAPS)
        .map(|i| {
            let t = i as f64 - LEAD as f64;
            let ends = bins[0].re + if (i + LEAD).is_multiple_of(2) { bins[half].re } else { -bins[half].re };
            let middle: f64 = (1..half)
                .map(|b| {
                    let (s, c) = det::sin_cos(2.0 * PI * t * b as f64 / PERIOD as f64);
                    bins[b].re * c - bins[b].im * s
                })
                .sum();
            (ends + 2.0 * middle) / PERIOD as f64
        })
        .collect()
}

/// Put the one listener of an assembly that has not begun where it can hear both ends of `body`: its place and its
/// floor become a receiver before each end, and one before each end for the listener's image in the floor.
pub(crate) fn stand_free(ins: &mut Instrument, body: FreeCylinder) -> Result<RoundTheRims, String> {
    if ins.step_index != 0 || ins.prepared {
        return Err("a body is stood free before its first step".into());
    }
    let [listener] = ins.mics.as_slice() else { return Err("a body that stands free has one listener".into()) };
    if listener.unbaffled.is_some() || listener.closed.is_some() || listener.pressure_fraction != 1.0 {
        return Err("only a pressure receiver that hears its source as in a wall can lose that wall".into());
    }
    let (places, round) = RoundTheRims::new(body, listener.pos, listener.floor, ins.gas.sound_speed, OUT_RATE)?;
    ins.mics = places.into_iter().map(Mic::new).collect();
    Ok(round)
}

/// One listener's paths from both ends, and from their images in a floor,
/// filtered and summed sample by sample.
#[derive(Clone)]
pub(crate) struct RoundTheRims {
    taps: Vec<Vec<f64>>,
    /// The last samples of every path, the oldest at `next`.
    past: Vec<[f64; TAPS]>,
    next: usize,
}

impl RoundTheRims {
    /// The places at which a receiver in a wall has to listen, and the sum.
    pub(crate) fn new(body: FreeCylinder, listener: [f64; 3], floor: Option<Floor>, speed: f64, rate: f64)
        -> Result<(Vec<[f64; 3]>, RoundTheRims), String> {
        let mut paths = body.paths(listener, speed, rate)?.to_vec();
        if let Some(floor) = floor {
            paths.extend(body.paths(floor.image(listener), speed, rate)?);
        }
        let places = paths.iter().map(|p| p.place).collect();
        let past = vec![[0.0; TAPS]; paths.len()];
        Ok((places, RoundTheRims { taps: paths.into_iter().map(|p| p.taps).collect(), past, next: 0 }))
    }

    /// The listener's next sample, [`LEAD`] samples late, from the receivers'.
    pub(crate) fn sum(&mut self, heard: impl Iterator<Item = f64>) -> f64 {
        let now = self.next;
        self.next = (now + 1) % TAPS;
        let mut sum = 0.0;
        for ((past, taps), sample) in self.past.iter_mut().zip(&self.taps).zip(heard) {
            past[now] = sample;
            let (newer, older) = past.split_at(now + 1);
            let samples = newer.iter().rev().chain(older.iter().rev());
            sum += taps.iter().zip(samples).map(|(h, x)| h * x).sum::<f64>();
        }
        sum
    }

    pub(crate) fn clear(&mut self) {
        for past in &mut self.past {
            past.fill(0.0);
        }
    }

    pub(crate) fn pass_on(&mut self, c: &mut Carry) -> Result<(), String> {
        for past in &mut self.past {
            c.reals("a path round a free body", past)?;
        }
        c.count(&mut self.next)?;
        if self.next < TAPS { Ok(()) } else { Err("a path round a free body stands outside its own window".into()) }
    }
}

#[cfg(test)]
#[path = "end_shadow_tests.rs"]
mod tests;
