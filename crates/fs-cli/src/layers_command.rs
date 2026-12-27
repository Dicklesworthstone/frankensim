//! Steady heat through a flat wall or a pipe of several layers, as [`fs_conduction::layered`] solves it.
//!
//! `frankensim layers <request.json>` reads the shape, the layers from the inside to the outside, what is on both sides
//! and one limit. The answer holds the heat, the temperatures of both faces of every layer, and what every stated error
//! is worth.
//!
//! For each stated error we solve at both extremes, first alone and then together by kind.
//! The sums also cover a separate resistance enclosure for radial walls, heat reversal
//! and stud paths, where independent changes can miss the largest combined effect.
//!
//! Heat can flow sideways around a stud. Two one-dimensional calculations bracket the
//! flow for constant conductivities. The parallel path calculation allows no
//! heat between strips. The isothermal planes calculation instead gives each interface a
//! uniform temperature. We report their midpoint and half their separation. For varying
//! conductivity these are estimates. We also bound the conductivities over their tables.

use std::ffi::OsString;
use std::fmt::Write as _;
use std::path::Path;

use fs_conduction::layered::{
    LayeredWall, NonlinearGenerationOptions, NonlinearWallOptions, PlanarThermalLayer,
    RadialLayeredWall,
};
use fs_conduction::{ConductionError, ConductivityTable};

use crate::json_read::JsonValue;
use crate::kitchen_opt_command::{only, only_in_list};
use crate::short_form::celsius;
use crate::{CommandOutput, Diagnostic, OutputMode, exit, push_json_string, refusal};

pub(crate) const SCHEMA: &str = "frankensim.layers.v1";
pub(crate) const USAGE: &str = "frankensim layers <request.json> [--ledger <ledger.db>]";
const NO_CLAIM: &str = "One-dimensional steady heat flow through the layers. The model omits studs, ties, corners, \
                        air gaps, moisture and warm-up time.";
const NO_CLAIM_STUDS: &str = "Steady heat flow through the layers and straight studs spanning the full layer depth. \
                              The model omits flanges, plates and lintels outside the stated fraction, ties, corners, \
                              air gaps, moisture and warm-up time.";
/// What the studs are called beside the names of the layers.
pub(crate) const STUDS: &str = "the studs";
/// The kinds of error, in the order in which the budget moves them.
const KINDS: [&str; 3] = ["parameters", "geometry", "boundary-conditions"];
pub(crate) const HEAT: &str = "heat";
pub(crate) const INNER: &str = "inner-face";
pub(crate) const OUTER: &str = "outer-face";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shape {
    /// Inputs: area.
    Flat,
    /// Inputs: length and bore, the inner diameter.
    Pipe,
}

/// One number of the request.
struct Input {
    what: String,
    kind: &'static str,
    value: f64,
    /// How far it may be off, in its own unit. `None` when nobody says.
    error: Option<f64>,
}

struct Limit {
    quantity: &'static str,
    value: f64,
    /// The quantity has to stay above it.
    floor: bool,
}

/// Temperatures [K] and conductivities [W/(m K)], or one value for all of them.
type Curve = Vec<(f64, f64)>;

/// Bars from one face of a layer to the other.
struct Studs {
    layer: usize,
    curve: Curve,
}

struct Case {
    shape: Shape,
    /// Name and conductivity of each layer.
    layers: Vec<(String, Curve)>,
    studs: Option<Studs>,
    contacts: Vec<f64>,
    /// For each layer the factor on its conductivity and its thickness; for each side its temperature and its
    /// resistance; then those of the shape; then of the studs their share of the area and the factor on their conductivity.
    inputs: Vec<Input>,
    keep: Option<Limit>,
}

/// What the solver found for one set of inputs.
struct Found {
    /// From the inside to the outside [W].
    heat: f64,
    /// How far the heat may lie to either side of it, whatever way it takes around the studs [W].
    half: f64,
    /// Beside studs the mean over the wall.
    faces: Vec<[f64; 2]>,
    /// The outside temperature for which this is the exact solution, less the one that was asked for [K].
    off: f64,
}

impl Found {
    /// `heat` counts in the direction `way`, so that an error can carry it through zero.
    fn value(&self, quantity: &str, way: f64) -> f64 {
        match quantity {
            INNER => self.faces.first().map_or(f64::NAN, |face| face[0]),
            OUTER => self.faces.last().map_or(f64::NAN, |face| face[1]),
            _ => self.heat * way,
        }
    }
}

/// A number of `object`, which the request may leave out.
fn number(object: &JsonValue, name: &str, place: &str) -> Result<Option<f64>, String> {
    object.get(name).map_or(Ok(None), |value| {
        value
            .as_f64()
            .filter(|value| value.is_finite())
            .map(Some)
            .ok_or_else(|| format!("`{name}` in {place} must be a number"))
    })
}

/// A number that has to be there and above `least`, or at it where `least` is zero and `zero` allows it.
fn need(object: &JsonValue, name: &str, place: &str, zero: bool) -> Result<f64, String> {
    let value =
        number(object, name, place)?.ok_or_else(|| format!("{place} does not say `{name}`"))?;
    if value > 0.0 || (zero && value == 0.0) {
        return Ok(value);
    }
    let least = if zero {
        "zero or more"
    } else {
        "more than zero"
    };
    Err(format!("`{name}` in {place} must be {least}, not {value}"))
}

/// How far off a value may be, given as a share of it.
fn share(object: &JsonValue, name: &str, place: &str) -> Result<Option<f64>, String> {
    match number(object, name, place)? {
        Some(share) if !(0.0..1.0).contains(&share) => Err(format!(
            "`{name}` in {place} is a share: 0.1 is ten percent, and it stays below 1"
        )),
        share => Ok(share),
    }
}

fn scaled(curve: &[(f64, f64)], factor: f64) -> Curve {
    curve.iter().map(|(t, k)| (*t, k * factor)).collect()
}

/// The mean conductivity of a layer of which `share` conducts as `through` and the rest as `beside`, at every temperature
/// that both have. Two lines with corners add up to one with the corners of both.
fn mean_of(beside: &[(f64, f64)], through: &[(f64, f64)], share: f64) -> Result<Curve, String> {
    let mean = |a: f64, b: f64| (1.0 - share) * a + share * b;
    let along = |curve: &[(f64, f64)], at: f64| match curve {
        [(_, k)] => *k,
        several => {
            let next = several
                .partition_point(|(t, _)| *t < at)
                .clamp(1, several.len() - 1);
            let ([t0, t1], [k0, k1]) = (
                [several[next - 1].0, several[next].0],
                [several[next - 1].1, several[next].1],
            );
            k0 + (k1 - k0) * ((at - t0) / (t1 - t0))
        }
    };
    let ends = |curve: &[(f64, f64)]| match curve {
        [(first, _), .., (last, _)] => [*first, *last],
        _ => [0.0, f64::INFINITY],
    };
    let ([a, b], [c, d]) = (ends(beside), ends(through));
    let (low, high) = (a.max(c), b.min(d));
    if beside.len() == 1 && through.len() == 1 {
        return Ok(vec![(0.0, mean(beside[0].1, through[0].1))]);
    }
    if low >= high {
        return Err(format!(
            "the conductivities of {STUDS} and of the layer they cross are given for no temperature in common"
        ));
    }
    let mut at: Vec<f64> = [beside, through]
        .into_iter()
        .filter(|curve| curve.len() > 1)
        .flatten()
        .map(|(t, _)| *t)
        .filter(|t| (low..=high).contains(t))
        .collect();
    at.sort_by(f64::total_cmp);
    at.dedup();
    Ok(at
        .into_iter()
        .map(|t| (t, mean(along(beside, t), along(through, t))))
        .collect())
}

impl Case {
    fn read(root: &JsonValue) -> Result<Self, String> {
        let part = |name: &str| {
            root.get(name)
                .ok_or_else(|| format!("the request does not say `{name}`"))
        };
        only(
            root,
            &[
                "schema",
                "shape",
                "inside",
                "layers",
                "contacts_m2_k_w",
                "outside",
                "keep",
            ],
            "the request",
        )?;
        if root.str_field("schema") != Some(SCHEMA) {
            return Err(format!("`schema` must be \"{SCHEMA}\""));
        }
        let mut inputs = Vec::new();
        let mut add = |what: String, kind, value: f64, error: Option<f64>| {
            inputs.push(Input {
                what,
                kind,
                value,
                error,
            });
        };
        only_in_list(
            root,
            "layers",
            &[
                "name",
                "thickness_m",
                "thickness_error",
                "conductivity_w_m_k",
                "conductivity_error",
                "source",
                "studs",
            ],
        )?;
        let mut layers: Vec<(String, Curve)> = Vec::new();
        let mut crossed = None;
        for (at, layer) in part("layers")?
            .as_array()
            .unwrap_or_default()
            .iter()
            .enumerate()
        {
            let place = format!("`layers[{at}]`");
            let name = layer
                .str_field("name")
                .filter(|name| !name.trim().is_empty())
                .ok_or_else(|| format!("{place} does not say its `name`"))?;
            if at >= fs_conduction::layered::MAX_LAYERED_WALL_LAYERS {
                return Err(format!("{place} exceeds the solver's layer limit"));
            }
            if layers.iter().any(|(seen, _)| seen == name) {
                return Err(format!(
                    "{place} repeats `{name}`. Each layer needs a unique name"
                ));
            }
            let error = share(layer, "conductivity_error", &place)?;
            add(format!("conductivity of {name}"), KINDS[0], 1.0, error);
            let thick = need(layer, "thickness_m", &place, false)?;
            let error = share(layer, "thickness_error", &place)?.map(|share| share * thick);
            add(format!("thickness of {name}"), KINDS[1], thick, error);
            layers.push((name.to_owned(), curve(layer, &place)?));
            if let Some(given) = layer.get("studs") {
                let place = format!("`studs` in {place}");
                let names = [
                    "share",
                    "share_error",
                    "conductivity_w_m_k",
                    "conductivity_error",
                    "source",
                ];
                only(given, &names, &place)?;
                let part = need(given, "share", &place, false)?;
                let error = share(given, "share_error", &place)?.map(|error| error * part);
                if part + error.unwrap_or(0.0) >= 1.0 {
                    return Err(format!(
                        "`share` in {place} is a share of the wall: 0.1 is ten percent, and it stays below 1 with its error"
                    ));
                }
                let studs = Studs {
                    layer: at,
                    curve: curve(given, &place)?,
                };
                let worth = share(given, "conductivity_error", &place)?;
                if crossed.replace((studs, part, error, worth)).is_some() {
                    return Err("only one of the `layers` can have `studs`".to_owned());
                }
            }
        }
        if layers.is_empty() {
            return Err("`layers` must list at least one layer, the innermost first".to_owned());
        }
        for name in ["inside", "outside"] {
            let side = part(name)?;
            let place = format!("`{name}`");
            only(
                side,
                &[
                    "temperature_k",
                    "temperature_error_k",
                    "resistance_m2_k_w",
                    "resistance_error",
                ],
                &place,
            )?;
            let error = number(side, "temperature_error_k", &place)?;
            if error.is_some_and(|error| error < 0.0) {
                return Err(format!(
                    "`temperature_error_k` in {place} must be zero or more"
                ));
            }
            let kelvin = need(side, "temperature_k", &place, false)?;
            if error.is_some_and(|off| off >= kelvin || !(kelvin + off).is_finite()) {
                return Err(format!(
                    "`temperature_error_k` in {place} must leave a finite, positive temperature in kelvin"
                ));
            }
            add(format!("temperature {name}"), KINDS[2], kelvin, error);
            let film = need(side, "resistance_m2_k_w", &place, true)?;
            // A face that is held at its temperature has no film, and nothing about it to be wrong.
            let error = match share(side, "resistance_error", &place)? {
                None if film == 0.0 => Some(0.0),
                error => error.map(|share| share * film),
            };
            add(format!("film {name}"), KINDS[2], film, error);
        }
        let contacts = match root.get("contacts_m2_k_w") {
            None => vec![0.0; layers.len() - 1],
            Some(list) => list
                .as_array()
                .and_then(|list| {
                    list.iter()
                        .map(JsonValue::as_f64)
                        .collect::<Option<Vec<_>>>()
                })
                .filter(|list| list.len() == layers.len() - 1)
                .ok_or("`contacts_m2_k_w` must hold one number for every two layers that touch")?,
        };
        let shape = part("shape")?;
        if contacts.iter().any(|r| !r.is_finite() || *r < 0.0) {
            return Err("`contacts_m2_k_w` needs finite, nonnegative resistances".to_owned());
        }
        let (shape, sizes): (_, &[&str]) = match shape.str_field("kind") {
            Some("flat") => {
                only(shape, &["kind", "area_m2", "area_error"], "`shape`")?;
                (Shape::Flat, &["area"])
            }
            Some("pipe") => {
                let names = ["kind", "length_m", "length_error", "bore_m", "bore_error"];
                only(shape, &names, "`shape`")?;
                (Shape::Pipe, &["length", "bore"])
            }
            _ => return Err("`kind` in `shape` must be \"flat\" or \"pipe\"".to_owned()),
        };
        for size in sizes {
            let unit = if *size == "area" { "m2" } else { "m" };
            let given = part("shape")?;
            let value = need(given, &format!("{size}_{unit}"), "`shape`", false)?;
            let error = share(given, &format!("{size}_error"), "`shape`")?;
            add(
                (*size).to_owned(),
                KINDS[1],
                value,
                error.map(|e| e * value),
            );
        }
        let keep = root.get("keep").map(limit).transpose()?;
        let studs = match crossed {
            None => None,
            Some(_) if shape == Shape::Pipe => {
                return Err("only a flat wall can have `studs`".to_owned());
            }
            Some(_) if keep.as_ref().is_some_and(|keep| keep.quantity != HEAT) => {
                return Err(format!(
                    "beside studs a face has other temperatures than between them, and only their mean is known here: \
                     `keep` can ask for \"{HEAT}\""
                ));
            }
            Some((studs, part, error, worth)) => {
                add(format!("share of {STUDS}"), KINDS[1], part, error);
                add(format!("conductivity of {STUDS}"), KINDS[0], 1.0, worth);
                Some(studs)
            }
        };
        Ok(Self {
            shape,
            layers,
            studs,
            contacts,
            inputs,
            keep,
        })
    }

    fn values(&self) -> Vec<f64> {
        self.inputs.iter().map(|input| input.value).collect()
    }

    fn solve(&self, values: &[f64]) -> Result<Found, String> {
        let curves: Vec<Curve> = self
            .layers
            .iter()
            .zip(values.chunks_exact(2))
            .map(|((_, curve), value)| scaled(curve, value[0]))
            .collect();
        let beside = self.straight(values, &curves)?;
        let (Some(studs), [.., share, factor]) = (&self.studs, values) else {
            return Ok(beside);
        };
        let instead = |curve: Curve| {
            let mut curves = curves.clone();
            curves[studs.layer] = curve;
            self.straight(values, &curves)
        };
        let through = scaled(&studs.curve, *factor);
        let level = instead(mean_of(&curves[studs.layer], &through, *share)?)?;
        let through = instead(through)?;
        let strips = |beside: f64, through: f64| (1.0 - share) * beside + share * through;
        let least = strips(beside.heat, through.heat);
        // The mean temperature of a level outside the crossed layer goes with the heat, so it lies in the middle too.
        let faces = beside
            .faces
            .iter()
            .zip(&through.faces)
            .zip(&level.faces)
            .map(|((beside, through), level)| {
                [0, 1].map(|at| f64::midpoint(strips(beside[at], through[at]), level[at]))
            })
            .collect();
        Ok(Found {
            heat: f64::midpoint(least, level.heat),
            half: 0.5 * (level.heat - least).abs(),
            faces,
            off: beside.off.abs().max(through.off.abs()).max(level.off.abs()),
        })
    }

    /// The wall or the pipe with these conductivities, and heat that goes straight through it.
    fn straight(&self, values: &[f64], curves: &[Curve]) -> Result<Found, String> {
        let said = |error: ConductionError| error.to_string();
        let (layers, rest) = values.split_at(2 * self.layers.len());
        let [inside, inner, outside, outer, sizes @ ..] = rest else {
            return Err("a side is missing".to_owned());
        };
        let layers = self
            .layers
            .iter()
            .zip(curves)
            .zip(layers.chunks_exact(2))
            .map(|(((name, _), curve), value)| {
                let table = match curve.as_slice() {
                    [(_, k)] => ConductivityTable::declared(*k),
                    several => ConductivityTable::declared_curve(several.to_vec()),
                };
                PlanarThermalLayer::new(name.clone(), value[1], table?)
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(said)?;
        let wall =
            LayeredWall::new(layers, self.contacts.clone(), [*inner, *outer]).map_err(said)?;
        let sides = [*inside, *outside];
        let (cold, hot) = (inside.min(*outside), inside.max(*outside));
        let options = NonlinearGenerationOptions {
            // Nothing makes heat inside, so every layer lies between the two sides. The search needs room around them.
            temperature_interval_k: [0.5 * cold, 2.0 * hot],
            solver: NonlinearWallOptions {
                max_iterations: 256,
                temperature_tolerance_k: 1e-8,
                // A thin metal layer has a drop of microkelvins, and its flux is only as exact as that.
                flux_absolute_tolerance_w_per_m2: 1e-4,
                flux_relative_tolerance: 1e-6,
            },
        };
        let none = vec![0.0; self.layers.len()];
        crate::kitchen_appliance::with_cx(0, |cx| -> Result<Found, ConductionError> {
            Ok(match (self.shape, sizes) {
                (Shape::Pipe, [length, bore]) => {
                    let found = RadialLayeredWall::cylindrical(wall, 0.5 * bore, *length)?
                        .solve_temperature_dependent_with_generation(cx, sides, &none, options)?;
                    let layers = found.layer_temperatures.iter();
                    Found {
                        heat: found.reservoir_heat_rates_w[1],
                        half: 0.0,
                        faces: layers.map(|layer| layer.face_temperatures_k).collect(),
                        off: found.right_boundary_residual_k,
                    }
                }
                (_, sizes) => {
                    let area = sizes.first().copied().unwrap_or(0.0);
                    let found = wall.solve_temperature_dependent_with_generation(
                        cx, sides, area, &none, options,
                    )?;
                    let layers = found.layer_temperatures.iter();
                    Found {
                        heat: found.reservoir_heat_rates_w[1],
                        half: 0.0,
                        faces: layers.map(|layer| layer.face_temperatures_k).collect(),
                        off: found.right_boundary_residual_k,
                    }
                }
            })
        })
        .map_err(|error| {
            let ends = |curve: &[(f64, f64)]| match curve {
                [(first, _), .., (last, _)] if *first > cold || *last < hot => Some([*first, *last]),
                _ => None,
            };
            let studs = self.studs.iter().map(|studs| (STUDS, &studs.curve));
            let mut all = self
                .layers
                .iter()
                .map(|(name, curve)| (name.as_str(), curve))
                .chain(studs);
            match all.find_map(|(name, curve)| Some((name, ends(curve)?))) {
                Some((name, [first, last])) => format!(
                    "a layer gets warmer or colder than its conductivity is given for: that of `{name}` is given from {} \
                     to {}, and the two sides are at {} and {}",
                    celsius(first),
                    celsius(last),
                    celsius(*inside),
                    celsius(*outside)
                ),
                None => said(error),
            }
        })
    }

    /// An independent enclosure when the sign or the effect of a dimension can change.
    /// The two radii of each shell are correlated. Bounding its logarithm as
    /// ln(1 + thickness / inner_radius) keeps both ends safe even at the critical radius.
    /// A pipe's resistances here omit a common divisor of 2 pi times length.
    fn joint_width(&self, quantity: &str, nominal: f64) -> Result<f64, String> {
        let n = 2 * self.layers.len();
        let end = |at: usize, high: bool| {
            let input = &self.inputs[at];
            let error = input.error.unwrap_or(0.0);
            if high {
                input.value + error
            } else {
                input.value - error
            }
        };
        let low_drop = end(n, false) - end(n + 2, true);
        let high_drop = end(n, true) - end(n + 2, false);
        let reversal = low_drop <= 0.0 && high_drop >= 0.0;
        let pipe = self.shape == Shape::Pipe;
        if !pipe && !reversal && self.studs.is_none() {
            return Ok(0.0);
        }
        if self.studs.is_none()
            && !self
                .inputs
                .iter()
                .any(|input| input.error.unwrap_or(0.0) > 0.0)
        {
            return Ok(0.0);
        }

        let mut width = 0.0_f64;
        let mut cover = |value: f64| -> Result<(), String> {
            let delta = (value - nominal).abs();
            if !delta.is_finite() {
                return Err("the stated ranges give a non-finite heat or temperature".to_owned());
            }
            width = width.max(delta);
            Ok(())
        };
        for high in [false, true] {
            let k = |curve: &Curve, factor| {
                let values = curve.iter().map(|(_, value)| *value);
                let extreme = if high {
                    values.fold(f64::INFINITY, f64::min)
                } else {
                    values.fold(0.0, f64::max)
                };
                extreme * end(factor, !high)
            };
            let mut radius = if pipe { 0.5 * end(n + 5, !high) } else { 1.0 };
            let mut other_radius = if pipe { 0.5 * end(n + 5, high) } else { 1.0 };
            let inside = end(n + 1, high) / radius;
            let other_inside = end(n + 1, !high) / other_radius;
            let mut stack = 0.0;
            let mut crossing = None;
            for (at, (_, curve)) in self.layers.iter().enumerate() {
                let thick = end(2 * at + 1, high);
                let beside = k(curve, 2 * at);
                if let Some(studs) = self.studs.as_ref().filter(|s| s.layer == at) {
                    let through = k(&studs.curve, n + 6);
                    let share = end(n + 5, (through > beside) != high);
                    crossing = Some((thick, beside, through, share));
                } else if pipe {
                    stack += (thick / radius).ln_1p() / beside;
                    radius += end(2 * at + 1, !high);
                    other_radius += thick;
                } else {
                    stack += thick / beside;
                }
                if let Some(joint) = self.contacts.get(at) {
                    stack += joint / radius;
                }
            }
            let outside = end(n + 3, high) / radius;
            if quantity == HEAT {
                let rest = stack + inside + outside;
                let conductance = match crossing {
                    Some((d, a, b, f)) if high => (1.0 - f) / (rest + d / a) + f / (rest + d / b),
                    Some((d, a, b, f)) => 1.0 / (rest + d / ((1.0 - f) * a + f * b)),
                    None => 1.0 / rest,
                };
                let drop = if high && reversal {
                    0.0
                } else if high {
                    low_drop.abs().min(high_drop.abs())
                } else {
                    low_drop.abs().max(high_drop.abs())
                };
                let size = end(n + 4, !high);
                let area = if pipe {
                    std::f64::consts::TAU * size
                } else {
                    size
                };
                cover(area * drop * conductance)?;
            } else {
                // Faces are weighted means of the reservoir temperatures. Bound the face's
                // own film against the opposite extreme of the rest of the wall.
                let (film, rest) = if quantity == INNER {
                    (other_inside, stack + outside)
                } else {
                    (end(n + 3, !high) / other_radius, stack + inside)
                };
                for upper in [false, true] {
                    let (a, b) = (end(n, upper), end(n + 2, upper));
                    let (here, there) = if quantity == INNER { (a, b) } else { (b, a) };
                    cover(here + (there - here) * (film / (film + rest)))?;
                }
            }
        }
        Ok(width)
    }

    /// The heat for each kelvin between the two sides, as people quote it, with its unit.
    fn transmittance(&self, heat: f64) -> (f64, &'static str) {
        let values = self.values();
        let n = 2 * self.layers.len();
        let each = heat.abs() / (values[n] - values[n + 2]).abs() / values[n + 4];
        match self.shape {
            Shape::Flat => (each, "W/(m2 K)"),
            Shape::Pipe => (each, "W/(m K)"),
        }
    }
}

/// A conductivity: one number, or `[temperature_k, value]` pairs with rising temperatures.
fn curve(layer: &JsonValue, place: &str) -> Result<Vec<(f64, f64)>, String> {
    if layer.get("source").is_some() && layer.str_field("source").is_none() {
        return Err(format!("{place} needs text for `source`"));
    }
    const NAME: &str = "conductivity_w_m_k";
    let wrong = || {
        format!(
            "`{NAME}` in {place} must be a number above zero, or pairs [temperature_k, value] with rising temperatures"
        )
    };
    let given = layer
        .get(NAME)
        .ok_or_else(|| format!("{place} does not say `{NAME}`"))?;
    let knots = match (given.as_f64(), given.as_array()) {
        (Some(value), _) => vec![(0.0, value)],
        (None, Some(pairs)) if pairs.len() > 1 => pairs
            .iter()
            .map(|pair| match pair.as_array() {
                Some([t, k]) => Some((t.as_f64()?, k.as_f64()?)),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()
            .ok_or_else(wrong)?,
        _ => return Err(wrong()),
    };
    let fits = knots
        .iter()
        .all(|(t, k)| *t >= 0.0 && *k > 0.0 && k.is_finite())
        && knots.windows(2).all(|pair| pair[0].0 < pair[1].0);
    if fits { Ok(knots) } else { Err(wrong()) }
}

fn limit(keep: &JsonValue) -> Result<Limit, String> {
    only(keep, &["quantity", "at_most", "at_least"], "`keep`")?;
    let quantity = keep
        .str_field("quantity")
        .and_then(|name| {
            [HEAT, INNER, OUTER]
                .into_iter()
                .find(|known| *known == name)
        })
        .ok_or_else(|| {
            format!("`quantity` in `keep` must be \"{HEAT}\" [W], \"{INNER}\" or \"{OUTER}\" [K]")
        })?;
    let (most, least) = (
        number(keep, "at_most", "`keep`")?,
        number(keep, "at_least", "`keep`")?,
    );
    let (value, floor) = match (most, least) {
        (Some(value), None) => (value, false),
        (None, Some(value)) => (value, true),
        _ => return Err("`keep` needs either `at_most` or `at_least`".to_owned()),
    };
    if value <= 0.0 {
        return Err("the limit in `keep` must be more than zero".to_owned());
    }
    Ok(Limit {
        quantity,
        value,
        floor,
    })
}

/// One kind of error of the asked number.
struct Term {
    /// What the errors that somebody stated are worth together.
    stated: f64,
    /// The inputs of which nobody says how far off they are.
    unstated: Vec<String>,
}

/// Every input's own worth, the kinds of error together, and what the way around the studs is worth on top of them.
fn budget(
    case: &Case,
    quantity: &str,
    way: f64,
    nominal: f64,
) -> Result<(Vec<Option<f64>>, [Term; 3], f64), String> {
    let values = case.values();
    let ask = |values: &[f64]| Ok::<_, String>(case.solve(values)?.value(quantity, way));
    let mut alone = Vec::with_capacity(values.len());
    // The shifts that raise the asked number, and those that lower it.
    let mut shifts = [vec![0.0; values.len()], vec![0.0; values.len()]];
    for (at, input) in case.inputs.iter().enumerate() {
        // How far it raises and how far it lowers the number.
        let mut most = [0.0_f64; 2];
        let Some(error) = input.error.filter(|error| *error > 0.0) else {
            alone.push(input.error);
            continue;
        };
        for shift in [error, -error] {
            let mut moved = values.clone();
            moved[at] += shift;
            let change = ask(&moved)? - nominal;
            let way = usize::from(change < 0.0);
            if change.abs() > most[way] {
                most[way] = change.abs();
                shifts[way][at] = shift;
            }
        }
        alone.push(input.error.map(|_| most[0].max(most[1])));
    }
    let mut stated = [0.0_f64; 3];
    // Keep the larger spread over the two joint perturbations.
    let mut model = 0.0_f64;
    for (shifts, sign) in shifts.iter().zip([1.0, -1.0]) {
        let (mut moved, mut last, mut half) = (values.clone(), nominal, 0.0);
        for (kind, most) in KINDS.iter().zip(&mut stated) {
            for (at, input) in case.inputs.iter().enumerate() {
                if input.kind == *kind {
                    moved[at] += shifts[at];
                }
            }
            let there = case.solve(&moved)?;
            let now = there.value(quantity, way);
            *most = most.max(sign * (now - last));
            (last, half) = (now, there.half);
        }
        model = model.max(half);
    }
    let terms = std::array::from_fn(|at| {
        let open = |input: &&Input| input.kind == KINDS[at] && input.error.is_none();
        let unstated = case.inputs.iter().filter(open);
        Term {
            stated: stated[at],
            unstated: unstated.map(|input| input.what.clone()).collect(),
        }
    });
    Ok((alone, terms, model))
}

fn quoted(text: &str) -> String {
    let mut out = String::new();
    push_json_string(&mut out, text);
    out
}

/// Solve the request in `text`; the result is one JSON object.
///
/// # Errors
/// What cannot be read or solved, in words.
pub(crate) fn report(text: &str) -> Result<String, String> {
    let root = JsonValue::parse(text).map_err(|error| error.to_string())?;
    let case = Case::read(&root)?;
    let values = case.values();
    let side = 2 * case.layers.len();
    let between = (values[side] - values[side + 2]).abs();
    if between == 0.0 {
        return Err("both sides are equally warm, so no heat passes".to_owned());
    }
    let found = case.solve(&values)?;
    let way = found.heat.signum();
    let quantity = case.keep.as_ref().map_or(HEAT, |limit| limit.quantity);
    let value = found.value(quantity, way);
    let (alone, terms, model) = budget(&case, quantity, way, value)?;
    // The solution is exact for an outside temperature that is off by this much. The heat follows it in proportion where
    // the conductivity is one number, and by at most the largest ratio between two of its values where it is a curve.
    let spread = |curve: &[(f64, f64)]| {
        let all = || curve.iter().map(|(_, k)| *k);
        all().fold(0.0, f64::max) / all().fold(f64::INFINITY, f64::min)
    };
    let solver = found.off.abs()
        * match quantity {
            HEAT => {
                let layers = case.layers.iter().map(|(_, curve)| spread(curve));
                let most = layers.chain(case.studs.iter().map(|studs| spread(&studs.curve)));
                value.abs() / between * most.fold(1.0, f64::max)
            }
            _ => 1.0,
        };
    let stated = model + terms.iter().map(|term| term.stated).sum::<f64>();
    let joint = (case.joint_width(quantity, value)? - stated).max(0.0);
    let known = solver + stated + joint;
    if !known.is_finite() {
        return Err("the stated ranges give a non-finite error".to_owned());
    }
    let unit = if quantity == HEAT { "W" } else { "K" };

    let (each, per) = case.transmittance(found.heat);
    if !each.is_finite() {
        return Err("heat per kelvin is outside the finite range".to_owned());
    }
    let range = case.studs.as_ref().map_or_else(String::new, |_| {
        let (half, _) = case.transmittance(found.half);
        format!(",\"least\":{:?},\"most\":{:?}", each - half, each + half)
    });
    let mut out = format!(
        "{{\"schema\":\"frankensim.layers-result.v1\",\"command\":\"layers\",\"status\":\"ok\",\"direction\":\"{}\",\
         \"transmittance\":{{\"value\":{each:?},\"unit\":\"{per}\"{range}}},\"qois\":[",
        if way > 0.0 { "outward" } else { "inward" }
    );
    for (at, (name, unit)) in [(HEAT, "W"), (INNER, "K"), (OUTER, "K")].iter().enumerate() {
        let _ = write!(
            out,
            "{}{{\"name\":\"{name}\",\"value\":{:?},\"unit\":\"{unit}\"}}",
            if at == 0 { "" } else { "," },
            found.value(name, way)
        );
    }
    out.push_str("],\"layers\":[");
    for (at, ((name, _), [inner, outer])) in case.layers.iter().zip(&found.faces).enumerate() {
        let _ = write!(
            out,
            "{}{{\"name\":{},\"inner_face\":{{\"value\":{inner:?},\"unit\":\"K\"}},\
             \"outer_face\":{{\"value\":{outer:?},\"unit\":\"K\"}}}}",
            if at == 0 { "" } else { "," },
            quoted(name)
        );
    }
    out.push_str("],\"requirements\":[");
    if let Some(limit) = &case.keep {
        let left = if limit.floor {
            value - limit.value
        } else {
            limit.value - value
        };
        let open = terms.iter().any(|term| !term.unstated.is_empty());
        let outcome = match left {
            _ if open || left.abs() <= known => "indeterminate",
            0.0.. => "satisfied",
            _ => "violated",
        };
        let _ = write!(
            out,
            "{{\"name\":\"{quantity}\",\"qoi\":\"{quantity}\",\"relation\":\"{}\",\"effective_limit\":{:?},\
             \"required_margin\":0,\"left\":{left:?},\"known_error\":{known:?},\"outcome\":\"{outcome}\"}}",
            if limit.floor { "at-least" } else { "at-most" },
            limit.value
        );
    }
    let _ = write!(
        out,
        "],\"budget_terms\":[{{\"name\":\"solver-algebraic\",\"qoi\":\"{quantity}\",\"kind\":\"solver-algebraic\",\
         \"unit\":\"{unit}\",\"value\":{solver:?}}}"
    );
    if case.studs.is_some() {
        let _ = write!(
            out,
            ",{{\"name\":\"model-form\",\"qoi\":\"{quantity}\",\"kind\":\"model-form\",\"unit\":\"{unit}\",\"value\":{model:?}}}"
        );
    }
    if joint > 0.0 {
        let _ = write!(
            out,
            ",{{\"name\":\"joint-variation\",\"qoi\":\"{quantity}\",\"kind\":\"joint-variation\",\"unit\":\"{unit}\",\"value\":{joint:?}}}"
        );
    }
    for (kind, term) in KINDS.iter().zip(&terms) {
        // A kind is unknown as long as one of its inputs is.
        let value = if term.unstated.is_empty() {
            format!("{:?}", term.stated)
        } else {
            "null".to_owned()
        };
        let unstated: Vec<String> = term.unstated.iter().map(|what| quoted(what)).collect();
        let _ = write!(
            out,
            ",{{\"name\":\"{kind}\",\"qoi\":\"{quantity}\",\"kind\":\"{kind}\",\"unit\":\"{unit}\",\"value\":{value},\
             \"stated_part\":{:?},\"unstated\":[{}]}}",
            term.stated,
            unstated.join(",")
        );
    }
    out.push_str("],\"effects\":[");
    let rows = case.inputs.iter().zip(&alone);
    for (at, (input, worth)) in rows.filter_map(|(i, w)| w.map(|w| (i, w))).enumerate() {
        let _ = write!(
            out,
            "{}{{\"name\":{},\"value\":{worth:?},\"unit\":\"{unit}\"}}",
            if at == 0 { "" } else { "," },
            quoted(&input.what)
        );
    }
    let no_claim = if case.studs.is_some() {
        NO_CLAIM_STUDS
    } else {
        NO_CLAIM
    };
    let _ = write!(out, "],\"no_claim\":{}}}", quoted(no_claim));
    Ok(out)
}

/// Structural admission of a full request. No temperature or error sweep is run.
pub(crate) fn validate(file: &Path, mode: OutputMode) -> CommandOutput {
    let name = file.to_string_lossy();
    let checked = crate::kitchen_run::read_bounded_utf8(file).and_then(|text| {
        let root = JsonValue::parse(&text).map_err(|error| error.to_string())?;
        Case::read(&root)
    });
    match checked {
        Ok(_) => CommandOutput {
            exit_code: exit::SUCCESS,
            stdout: crate::format_result(mode, "validate", "ok", &name, None, 0),
            stderr: String::new(),
        },
        Err(why) => {
            let diagnostic = Diagnostic::new(
                "validate",
                "cli-layers",
                why,
                "compare the request with examples/layers/brick-wall.json",
            );
            refusal(
                mode,
                exit::INPUT,
                &diagnostic.with_subject(name.as_ref()),
                Some(("validate", "refused", &name, None, 1)),
            )
        }
    }
}

pub(crate) fn run(args: &[OsString], mode: OutputMode) -> CommandOutput {
    let refused = |class, what: String, fix: &str| {
        let diagnostic = Diagnostic::new("layers", "cli-layers", what, fix);
        refusal(mode, class, &diagnostic, None)
    };
    let [file] = args else {
        return refused(exit::USAGE, "it takes one request file".to_owned(), USAGE);
    };
    let text = match crate::kitchen_run::read_bounded_utf8(Path::new(file)) {
        Ok(text) => text,
        Err(why) => return refused(exit::INPUT, why, USAGE),
    };
    match report(&text) {
        Ok(stdout) => CommandOutput {
            exit_code: exit::SUCCESS,
            stdout: stdout + "\n",
            stderr: String::new(),
        },
        Err(why) => refused(
            exit::INPUT,
            format!("`{}`: {why}", Path::new(file).display()),
            "compare it with examples/layers/brick-wall.json; `frankensim new wall <file>` writes a shorter one",
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Plaster, foam and brick, 10 m2, between a room at 20 C and winter air at -5 C.
    const WALL: &str = r#"{"schema":"frankensim.layers.v1","shape":{"kind":"flat","area_m2":10,"area_error":0},
        "inside":{"temperature_k":293.15,"temperature_error_k":0.1,"resistance_m2_k_w":0.13,"resistance_error":0.25},
        "layers":[
          {"name":"plaster","thickness_m":0.0125,"thickness_error":0.03,"conductivity_w_m_k":0.25,"conductivity_error":0.1},
          {"name":"foam","thickness_m":0.08,"thickness_error":0.03,"conductivity_w_m_k":0.035,"conductivity_error":0.1},
          {"name":"brick","thickness_m":0.1,"thickness_error":0.03,"conductivity_w_m_k":0.72,"conductivity_error":0.1}],
        "outside":{"temperature_k":268.15,"temperature_error_k":0.1,"resistance_m2_k_w":0.04,"resistance_error":0.5},
        "keep":{"quantity":"heat","at_most":120}}"#;

    fn solved(text: &str) -> JsonValue {
        JsonValue::parse(&report(text).unwrap()).unwrap()
    }

    fn row<'a>(result: &'a JsonValue, list: &str, name: &str) -> &'a JsonValue {
        let rows = result.get(list).and_then(JsonValue::as_array).unwrap();
        rows.iter()
            .find(|row| row.str_field("name") == Some(name))
            .unwrap()
    }

    fn number_of(result: &JsonValue, list: &str, name: &str) -> f64 {
        row(result, list, name).f64_field("value").unwrap()
    }

    fn outcome(result: &JsonValue) -> &str {
        let kept = result.get("requirements").and_then(JsonValue::as_array);
        kept.unwrap()[0].str_field("outcome").unwrap()
    }

    fn close(found: f64, exact: f64) {
        assert!(
            (found - exact).abs() <= 2e-7 * exact.abs(),
            "{found:?} is not {exact:?}"
        );
    }

    #[test]
    fn limit_includes_reversed_heat_at_the_largest_conductivity() {
        let text = r#"{"schema":"frankensim.layers.v1","shape":{"kind":"flat","area_m2":1,"area_error":0},
          "inside":{"temperature_k":300.1,"temperature_error_k":3,"resistance_m2_k_w":0},
          "layers":[{"name":"board","thickness_m":1,"thickness_error":0,
             "conductivity_w_m_k":[[297,20],[300,1],[304,1]],"conductivity_error":0.5}],
          "outside":{"temperature_k":300,"temperature_error_k":0,"resistance_m2_k_w":0},
          "keep":{"quantity":"heat","at_most":30}}"#;
        let result = solved(text);
        close(number_of(&result, "qois", HEAT), 0.1);
        // At 297.1 K inside, the integral of the linear piece grows further at +50%.
        let inward = 1.5 * 2.9 * (1.0 + 0.5 * 19.0 * 2.9 / 3.0);
        let req = row(&result, "requirements", HEAT);
        assert!(req.f64_field("known_error").unwrap() >= inward - 0.1);
        assert_eq!(outcome(&result), "indeterminate");
    }

    #[test]
    fn a_pipe_can_lose_the_most_heat_between_the_stated_thicknesses() {
        let text = r#"{"schema":"frankensim.layers.v1",
          "shape":{"kind":"pipe","length_m":1,"length_error":0,"bore_m":0.02,"bore_error":0},
          "inside":{"temperature_k":310,"temperature_error_k":0,"resistance_m2_k_w":0},
          "layers":[{"name":"shell","thickness_m":0.008,"thickness_error":0.5,
             "conductivity_w_m_k":0.2,"conductivity_error":0}],
          "outside":{"temperature_k":300,"temperature_error_k":0,"resistance_m2_k_w":0.1,"resistance_error":0},
          "keep":{"quantity":"heat","at_most":7.41}}"#;
        let result = solved(text);
        let flux = |radius: f64| {
            std::f64::consts::TAU * 10.0 / ((radius / 0.01).ln() / 0.2 + 0.1 / radius)
        };
        close(number_of(&result, "qois", HEAT), flux(0.018));
        assert!(flux(0.014).max(flux(0.022)) < 7.41 && flux(0.020) > 7.41);
        assert_eq!(outcome(&result), "indeterminate");
    }

    /// G1: resistances in a row, worked out by hand.
    #[test]
    fn a_flat_wall_passes_what_its_resistances_let_pass() {
        let result = solved(WALL);
        let resistance = 0.13 + 0.0125 / 0.25 + 0.08 / 0.035 + 0.1 / 0.72 + 0.04;
        let flux = 25.0 / resistance;
        close(number_of(&result, "qois", HEAT), 10.0 * flux);
        close(number_of(&result, "qois", INNER), 293.15 - 0.13 * flux);
        close(number_of(&result, "qois", OUTER), 268.15 + 0.04 * flux);
        let foam = row(&result, "layers", "foam").path(&["inner_face", "value"]);
        let foam = foam.and_then(JsonValue::as_f64).unwrap();
        close(foam, 293.15 - (0.13 + 0.0125 / 0.25) * flux);
        assert_eq!(result.str_field("direction"), Some("outward"));
        assert_eq!(outcome(&result), "satisfied");
    }

    /// G1: the logarithm of the radii, worked out by hand; the inner face is held at the water's temperature.
    #[test]
    fn a_pipe_passes_what_its_rings_let_pass() {
        let result = solved(
            r#"{"schema":"frankensim.layers.v1","shape":{"kind":"pipe","length_m":10,"bore_m":0.028},
            "inside":{"temperature_k":333.15,"resistance_m2_k_w":0},
            "layers":[{"name":"copper","thickness_m":0.002,"conductivity_w_m_k":385},
                      {"name":"foam","thickness_m":0.02,"conductivity_w_m_k":0.04}],
            "outside":{"temperature_k":293.15,"resistance_m2_k_w":0.1}}"#,
        );
        close(number_of(&result, "qois", HEAT), 109.029_226_055_548_83);
        close(number_of(&result, "qois", INNER), 333.15);
        close(number_of(&result, "qois", OUTER), 297.970_150_074_506_7);
        // Nobody said how far off anything is, and that is not the same as exact.
        for kind in KINDS {
            let term = row(&result, "budget_terms", kind);
            assert_eq!(term.get("value"), Some(&JsonValue::Null), "{kind}");
        }
    }

    /// G1: the mean of the curve between the two faces decides, and that of a straight line is its middle.
    #[test]
    fn a_conductivity_that_varies_is_integrated() {
        let text = r#"{"schema":"frankensim.layers.v1","shape":{"kind":"flat","area_m2":2},
            "inside":{"temperature_k":280,"resistance_m2_k_w":0},
            "layers":[{"name":"wool","thickness_m":0.1,"conductivity_w_m_k":[[270,0.028],[330,0.04]]}],
            "outside":{"temperature_k":320,"resistance_m2_k_w":0}}"#;
        let result = solved(text);
        close(number_of(&result, "qois", HEAT), 27.2);
        assert_eq!(result.str_field("direction"), Some("inward"));
        let why = report(&text.replace("[330,", "[310,")).unwrap_err();
        assert!(why.contains("`wool`") && why.contains("36.9 C"), "{why}");
    }

    /// G0: no combination of the ends of all inputs moves the answer further than the terms add up to.
    #[test]
    fn the_terms_cover_every_corner_of_a_flat_wall() {
        for (keep, quantity) in [
            (r#""heat","at_most":120"#, HEAT),
            (r#""inner-face","at_least":290"#, INNER),
            (r#""outer-face","at_most":270"#, OUTER),
        ] {
            let text = WALL.replace(r#""heat","at_most":120"#, keep);
            let case = Case::read(&JsonValue::parse(&text).unwrap()).unwrap();
            let values = case.values();
            let nominal = case.solve(&values).unwrap().value(quantity, 1.0);
            let (alone, terms, model) = budget(&case, quantity, 1.0, nominal).unwrap();
            assert_eq!(model, 0.0);
            assert!(alone.iter().all(Option::is_some));
            let sum: f64 = terms.iter().map(|term| term.stated).sum();
            // The area is exact here, which leaves ten inputs.
            let mut worst = 0.0_f64;
            for corner in 0..1_u32 << 10 {
                let mut moved = values.clone();
                for (at, value) in moved.iter_mut().take(10).enumerate() {
                    let error = case.inputs[at].error.unwrap();
                    *value += if corner >> at & 1 == 0 { error } else { -error };
                }
                let there = case.solve(&moved).unwrap().value(quantity, 1.0);
                worst = worst.max((there - nominal).abs());
            }
            assert!(sum >= worst - 1e-6, "{quantity}: {sum} against {worst}");
            assert!(sum <= 1.05 * worst, "{quantity}: {sum} against {worst}");
        }
    }

    /// `WALL` with studs in its foam.
    fn with_studs(studs: &str) -> String {
        let foam = r#""conductivity_w_m_k":0.035,"conductivity_error":0.1"#;
        assert_eq!(WALL.matches(foam).count(), 1);
        WALL.replace(foam, &format!(r#"{foam},"studs":{{{studs}}}"#))
    }

    const WOOD: &str =
        r#""share":0.23,"share_error":0.05,"conductivity_w_m_k":0.12,"conductivity_error":0.1"#;

    /// Heat for each kelvin and m2 of a layer with studs between other resistances: as strips, and with every level
    /// equally warm.
    fn limits(rest: f64, thick: f64, [beside, through]: [f64; 2], share: f64) -> [f64; 2] {
        let strips = (1.0 - share) / (rest + thick / beside) + share / (rest + thick / through);
        let mean = (1.0 - share) * beside + share * through;
        [strips, 1.0 / (rest + thick / mean)]
    }

    /// G1: both limits worked out by hand, their middle as the answer, and half their distance as the error of the model.
    #[test]
    fn studs_leave_the_heat_between_two_walls_of_one_dimension() {
        let result = solved(&with_studs(WOOD));
        let rest = 0.13 + 0.0125 / 0.25 + 0.1 / 0.72 + 0.04;
        let [least, most] = limits(rest, 0.08, [0.035, 0.12], 0.23);
        let each = |name: &str| result.path(&["transmittance", name]).unwrap().as_f64();
        close(each("least").unwrap(), least);
        close(each("most").unwrap(), most);
        let heat = 250.0 * f64::midpoint(least, most);
        close(number_of(&result, "qois", HEAT), heat);
        close(number_of(&result, "qois", INNER), 293.15 - 0.013 * heat);
        close(number_of(&result, "qois", OUTER), 268.15 + 0.004 * heat);
        // The mean of each level follows from the heat, on both sides of the crossed layer.
        let foam = |face: &str| {
            let at = row(&result, "layers", "foam").path(&[face, "value"]);
            at.and_then(JsonValue::as_f64).unwrap()
        };
        close(foam("inner_face"), 293.15 - 0.018 * heat);
        close(foam("outer_face"), 268.15 + (0.004 + 0.01 / 0.72) * heat);
        // The row is taken where all stated errors have moved the limits outwards, and they move them further apart.
        let model = number_of(&result, "budget_terms", "model-form");
        let half = 125.0 * (most - least);
        assert!(half < model && model < 1.3 * half, "{model} {half}");
        // Bars of the same stuff as the layer change nothing.
        let same = with_studs(r#""share":0.3,"conductivity_w_m_k":0.035"#);
        close(
            number_of(&solved(&same), "qois", HEAT),
            number_of(&solved(WALL), "qois", HEAT),
        );
    }

    /// G2: the hot-box results of McGowan and Desjarlais (Thermal Envelopes VI, 1995, table 1), from surface to surface:
    /// steel studs of 1.2 mm every 610 mm in glass wool between two gypsum boards, with foam outside or without.
    /// G1: a solution in two dimensions, by finite volumes, of wood 38 mm wide every 610 mm.
    #[test]
    fn measured_walls_and_a_plane_solution_lie_between_the_limits() {
        const BOARDS: f64 = 2.0 * 0.0159 / 0.16;
        const INCH: f64 = 3.75 * 0.176_110_2;
        const MORE: f64 = 5.4 * 0.176_110_2;
        let wall = |rest: f64, thick: f64, resistance: f64, share: f64, stud: f64| {
            let text = format!(
                r#"{{"schema":"frankensim.layers.v1","shape":{{"kind":"flat","area_m2":1}},
                "inside":{{"temperature_k":311,"resistance_m2_k_w":0}},
                "layers":[{{"name":"boards","thickness_m":0.1,"conductivity_w_m_k":{:?}}},
                  {{"name":"wool","thickness_m":{thick},"conductivity_w_m_k":{:?},
                    "studs":{{"share":{share:?},"conductivity_w_m_k":{stud}}}}}],
                "outside":{{"temperature_k":283,"resistance_m2_k_w":0}}}}"#,
                0.1 / rest,
                thick / resistance
            );
            let result = solved(&text);
            ["least", "most"].map(|name| {
                let each = result.path(&["transmittance", name]).unwrap();
                each.as_f64().unwrap()
            })
        };
        for (thick, wool, foam, measured) in [
            (0.092, 1.94, 0.0, 1.38),
            (0.092, 1.94, INCH, 2.21),
            (0.092, 1.94, MORE, 2.44),
            (0.152, 3.35, 0.0, 1.68),
            (0.152, 3.35, INCH, 2.49),
            (0.152, 3.35, MORE, 2.77),
        ] {
            let [least, most] = wall(BOARDS + foam, thick, wool, 0.0012 / 0.61, 70.4);
            let each = 1.0 / measured;
            assert!(least < each && each < most, "{least} {each} {most}");
        }
        let rest = 0.0127 / 0.13 + 0.0127 / 0.16;
        let [least, most] = wall(rest, 0.089, 2.29, 0.038 / 0.61, 0.12);
        assert!(least < 0.449_2 && 0.449_2 < most, "{least} {most}");
        assert!(most - least < 0.014 * most, "{least} {most}");
    }

    /// G0: at no combination of the ends of all inputs does either limit leave what the answer and its errors allow.
    #[test]
    fn the_terms_cover_both_limits_at_every_corner() {
        let case = Case::read(&JsonValue::parse(&with_studs(WOOD)).unwrap()).unwrap();
        let values = case.values();
        let nominal = case.solve(&values).unwrap().heat;
        let (_, terms, model) = budget(&case, HEAT, 1.0, nominal).unwrap();
        let known: f64 = model + terms.iter().map(|term| term.stated).sum::<f64>();
        // Conductivity and thickness of the foam, both films, and share and conductivity of the studs.
        let moving = [2, 3, 7, 9, 11, 12];
        let mut worst = 0.0_f64;
        for corner in 0..1_u32 << moving.len() {
            let mut moved = values.clone();
            for (bit, at) in moving.into_iter().enumerate() {
                let error = case.inputs[at].error.unwrap();
                moved[at] += if corner >> bit & 1 == 0 {
                    error
                } else {
                    -error
                };
            }
            let there = case.solve(&moved).unwrap();
            worst = worst.max((there.heat - nominal).abs() + there.half);
        }
        assert!(known >= worst - 1e-6, "{known} against {worst}");
        assert!(known <= 1.5 * worst, "{known} against {worst}");
    }

    #[test]
    fn two_curves_are_averaged_at_every_temperature_that_both_have() {
        let (wool, wood) = (
            [(270.0, 0.03), (330.0, 0.042)],
            [(260.0, 0.1), (290.0, 0.13), (310.0, 0.11)],
        );
        let mean = mean_of(&wool, &wood, 0.25).unwrap();
        let expected = [
            (270.0, 0.75 * 0.03 + 0.25 * 0.11),
            (290.0, 0.75 * 0.034 + 0.25 * 0.13),
            (310.0, 0.75 * 0.038 + 0.25 * 0.11),
        ];
        assert_eq!(mean.len(), expected.len());
        for ((t, k), (at, exact)) in mean.into_iter().zip(expected) {
            assert!(t == at && (k - exact).abs() < 1e-15, "{t} {k} {exact}");
        }
        let one = mean_of(&[(0.0, 0.04)], &wood, 0.5).unwrap();
        assert!((one[1].0, one.len()) == (290.0, 3) && (one[1].1 - 0.085).abs() < 1e-15);
        let why = mean_of(&wool, &[(340.0, 0.1), (350.0, 0.1)], 0.25).unwrap_err();
        assert!(why.contains("no temperature in common"), "{why}");
        // A stud whose curve ends too early is named.
        let why = report(&with_studs(
            r#""share":0.1,"conductivity_w_m_k":[[280,0.1],[300,0.12]]"#,
        ));
        let why = why.unwrap_err();
        assert!(why.contains(STUDS) && why.contains("6.9 C"), "{why}");
    }

    #[test]
    fn studs_that_cannot_be_are_refused() {
        for (from, to, says) in [
            (r#""share":0.23"#, r#""share":1.2"#, "stays below 1"),
            (r#""share":0.23"#, r#""share":0.97"#, "stays below 1"),
            (r#""share":0.23"#, r#""share":0"#, "more than zero"),
            (r#""share":0.23,"#, "", "`share`"),
            ("share_error", "share_eror", "share_eror"),
            (
                r#""kind":"flat","area_m2":10,"area_error":0"#,
                r#""kind":"pipe","length_m":1,"bore_m":1"#,
                "flat wall",
            ),
            (
                r#""heat","at_most":120"#,
                r#""inner-face","at_least":285"#,
                "only their mean",
            ),
            (
                r#""conductivity_w_m_k":0.25,"#,
                r#""conductivity_w_m_k":0.25,"studs":{"share":0.1,"conductivity_w_m_k":0.12},"#,
                "only one",
            ),
        ] {
            let text = with_studs(WOOD);
            assert!(text.contains(from), "{from}");
            let why = report(&text.replacen(from, to, 1)).unwrap_err();
            assert!(why.contains(says), "{to}: {why}");
        }
    }

    #[test]
    fn a_limit_is_judged_with_all_known_errors_and_only_when_all_are_known() {
        // 94.5 W, and the errors add up to 15.2 W.
        for (limit, says) in [
            ("120", "satisfied"),
            ("100", "indeterminate"),
            ("90", "indeterminate"),
            ("70", "violated"),
        ] {
            let text = WALL.replace(r#""at_most":120"#, &format!(r#""at_most":{limit}"#));
            assert_eq!(outcome(&solved(&text)), says, "{limit}");
        }
        let floor = WALL.replace(
            r#""heat","at_most":120"#,
            r#""inner-face","at_least":285.75"#,
        );
        assert_eq!(outcome(&solved(&floor)), "satisfied");
        let open = WALL.replacen(
            r#""conductivity_w_m_k":0.72,"conductivity_error":0.1"#,
            r#""conductivity_w_m_k":0.72"#,
            1,
        );
        let result = solved(&open);
        assert_eq!(outcome(&result), "indeterminate");
        let term = row(&result, "budget_terms", "parameters");
        assert_eq!(term.get("value"), Some(&JsonValue::Null));
        assert!(term.f64_field("stated_part").unwrap() > 0.0);
    }

    #[test]
    fn what_nobody_reads_and_what_cannot_be_is_refused() {
        assert!(report(WALL).is_ok());
        for (from, to, says) in [
            (
                r#""thickness_error":0.03"#,
                r#""thickness_eror":0.03"#,
                "thickness_eror",
            ),
            (
                r#""resistance_error":0.25"#,
                r#""resistance_err":0.25"#,
                "resistance_err",
            ),
            (
                r#""area_error":0"#,
                r#""area_tolerance":0"#,
                "area_tolerance",
            ),
            (
                r#""thickness_m":0.08"#,
                r#""thickness_m":-0.08"#,
                "thickness_m",
            ),
            (
                r#""conductivity_w_m_k":0.035"#,
                r#""conductivity_w_m_k":0"#,
                "conductivity_w_m_k",
            ),
            (
                r#""conductivity_w_m_k":0.035"#,
                r#""conductivity_w_m_k":"0.035""#,
                "conductivity_w_m_k",
            ),
            (
                r#""conductivity_error":0.1"#,
                r#""conductivity_error":10"#,
                "share",
            ),
            (
                r#""temperature_k":268.15"#,
                r#""temperature_k":293.15"#,
                "equally warm",
            ),
            (
                r#""temperature_k":268.15"#,
                r#""temperature_k":-5"#,
                "temperature_k",
            ),
            (r#""name":"foam""#, r#""name":"brick""#, "unique"),
            (r#""quantity":"heat""#, r#""quantity":"cold""#, "quantity"),
            (
                r#""at_most":120"#,
                r#""at_most":120,"at_least":3"#,
                "at_least",
            ),
            (r#""kind":"flat""#, r#""kind":"round""#, "flat"),
            ("frankensim.layers.v1", "frankensim.layers.v2", "schema"),
        ] {
            assert!(WALL.contains(from), "{from}");
            let why = report(&WALL.replacen(from, to, 1)).unwrap_err();
            assert!(why.contains(says), "{to}: {why}");
        }
    }
}
