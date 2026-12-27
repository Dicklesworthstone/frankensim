//! One tensioned film closing a gas-filled circular vessel whose far end is a
//! rigid wall or open air.
//!
//! The situation recurs far from music: the diaphragm of a pressure gauge or a
//! condenser microphone over its sealed chamber, a burst disc on a pipe, a
//! speaking tube closed by a membrane. A kettledrum is the sealed case and a
//! hand drum is the open one. Nothing here knows which it is given.
//!
//! This assembles existing owners and adds no law of its own: the film is a
//! clamped [Body] with bending and mean-stretch nonlinearity, the enclosed gas
//! is a [Cavity] with the pressure modes of [Cylinder], an open end is a
//! [Port] across the whole section through which the kept waves also sway
//! sideways ([`crate::opening_waves`]), and the outside gas loads the film through
//! the baked modal radiation table. The caller adds probes, supports and
//! receivers to the returned [Instrument], or reads a whole [Rig] with one
//! striking probe, an optional resting pad and its receivers from a description.

use crate::blunt_entry::BluntEntry;
use crate::cylinder::Cylinder;
use crate::film::FilmLaw;
use crate::live::{ImpactInterface, Live, SurfaceImpact};
use crate::radiation::RadiationTable;
use crate::revolved_air::RevolvedWall;
use crate::{
    Body, Cavity, Contact, Edge, GasState, Instrument, Law, Link, Mic, Nonlinear, PlateSpec, Port,
    RadDamp,
};
use std::collections::BTreeMap;
use std::f64::consts::PI;

/// End correction of an unflanged circular opening in units of its radius
/// (Levine and Schwinger 1948, low-frequency limit).
pub const UNFLANGED_END_CORRECTION: f64 = 0.6133;

/// How much farther apart than the end faces themselves the two ends of a
/// cylinder radiate, in units of its radius. The power-equivalent spacing of
/// opposite volume flows through the ends of four closed cylinders, 0.9 to 2.1
/// radii long, exceeds their length by 1.28 to 1.30 radii in the axisymmetric
/// boundary-integral solve that `closed_body_tests.rs` records.
pub const END_FACE_DISPLACEMENT: f64 = 1.29;

/// The film, clamped at the vessel's rim. SI units.
#[derive(Clone, Copy, Debug)]
pub struct Film {
    pub thickness: f64,
    pub young: f64,
    pub poisson: f64,
    pub density: f64,
    /// Installed tension per unit length [N/m].
    pub tension: f64,
}

/// What closes the vessel opposite the film.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FarEnd {
    /// A rigid wall seals the gas in.
    Rigid,
    /// The vessel ends in open air over its whole section, without a flange.
    Open,
}

/// Sound on its way to a receiver is kept step by step, so there is a farthest one [m].
const FARTHEST_RECEIVER_M: f64 = 1000.0;

/// Geometry in metres, the film, and the declared numerical resolution.
#[derive(Clone, Debug)]
pub struct Vessel {
    pub radius: f64,
    pub depth: f64,
    /// The inside of a wall that tapers or curves, from the film's plane down
    /// to `depth`; an open far end is as wide as its last station. None is the
    /// straight wall of the film's own radius.
    pub wall: Option<RevolvedWall>,
    pub film: Film,
    pub far_end: FarEnd,
    /// Film grid spacing [m].
    pub grid: f64,
    /// Highest standing wave of the enclosed gas that is kept [Hz]. None keeps
    /// the uniform pressure alone.
    pub cavity_cutoff_hz: Option<f64>,
    /// Whether the vessel stands free, so that outside gas passes round the
    /// film's rim. Otherwise a wide rigid wall lies in the film's plane.
    /// This is the load on the film alone. The receivers hear each end as if
    /// it lay in such a wall either way, and nothing of it behind its plane:
    /// what passes round the body to them is left to whoever reads them, or
    /// to [`crate::live::Live::heard_round`] with [`Vessel::outside`].
    pub free_standing: bool,
}

/// The assembled structure and gas. The film is body 0 with its outward normal
/// along +z at z = 0; the far end lies at z = -depth.
pub struct Assembly {
    pub instrument: Instrument,
    /// Solver steps per output sample.
    pub substeps: usize,
    pub notes: Vec<String>,
}

impl Vessel {
    /// The vessel as sound passes round it: a cylinder of the film's radius
    /// with the film as its upper end. No claim: an outside that tapers.
    #[must_use]
    pub fn outside(&self) -> crate::end_shadow::FreeCylinder {
        crate::end_shadow::FreeCylinder { top: [0.0; 3], radius: self.radius, depth: self.depth }
    }

    /// The film's in-vacuo (0,1) frequency [Hz], without bending.
    #[must_use]
    pub fn film_hz(&self) -> f64 {
        let areal = self.film.density * self.film.thickness;
        2.404_825_557_695_773 * (self.film.tension / areal).sqrt() / (2.0 * PI * self.radius)
    }

    /// Assemble at the smallest admitted whole multiple of `output_hz`.
    ///
    /// `loss` is the film material's own law on its bending; None leaves the
    /// film lossless. With `outside_gas` the film also carries the exterior
    /// gas's mass, radiation and viscous layer on every shape it resolves. Its
    /// net volume then radiates as a compact source, together with the opening
    /// if the far end is open. Without it only the enclosed gas acts.
    ///
    /// # Errors
    /// Refuses nonphysical geometry, an unresolved film, an unstable clock, or
    /// outside gas on an open vessel too long for its ends to be one compact
    /// pair.
    pub fn assemble(
        &self,
        gas: GasState,
        loss: Option<FilmLaw>,
        outside_gas: bool,
        output_hz: f64,
    ) -> Result<Assembly, String> {
        let f = self.film;
        if [self.radius, self.depth, self.grid, f.thickness, f.young, f.density, f.tension]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.0)
            || !(0.0..0.5).contains(&f.poisson)
            || self.grid > self.radius / 6.0
        {
            return Err("vessel: need positive finite geometry and film, and at least six cells across the radius".into());
        }
        if let Some(wall) = &self.wall {
            if (wall.depth() - self.depth).abs() > 1e-9 * self.depth || wall.near_radius() > self.radius {
                return Err("vessel: the wall must end at the vessel's depth and begin under the film".into());
            }
            if self.far_end == FarEnd::Open && wall.far_radius() == 0.0 {
                return Err("vessel: a wall that closes at its pole has no open end".into());
            }
        }
        let mut ins = Instrument::with_gas(output_hz, gas)?;
        let mut film = Body::plate_impl(
            "film",
            &PlateSpec {
                radius: self.radius,
                hole: 0.0,
                grid: self.grid,
                edge: Edge::Clamped,
                thickness: &|_| f.thickness,
                rest_height: &|_| 0.0,
                young: f.young,
                poisson: f.poisson,
                density: f.density,
                tension: f.tension,
                bending: true,
                nonlinear: Nonlinear::Berger,
                // Unused: the lossless plate takes no T60.
                t60: [(100.0, 1.0), (1000.0, 1.0)],
                support: None,
                muffle: None,
            },
            None,
            false,
            None,
            &[],
        )?;
        let mut notes = vec![];
        if let Some(law) = loss {
            notes.extend(film.attach_film_maxwell(law)?);
        }
        if outside_gas {
            // A baffled piston's mass on the net volume; the table's shapes
            // then carry only what that compact model leaves out.
            film.air_mass = 8.0 * gas.density * self.radius.powi(3) / 3.0;
            let compact = RadDamp::monopole(vec![], self.film_hz(), &gas).resistance;
            let coincidence = gas.sound_speed.powi(2) / (2.0 * PI * f.thickness)
                * (12.0 * f.density * (1.0 - f.poisson * f.poisson) / f.young).sqrt();
            notes.extend(film.attach_head_radiation_with_viscous(
                &RadiationTable::around(self.free_standing)?,
                self.radius,
                &gas,
                Some(compact),
                coincidence,
            )?);
        }
        let nodes = film.nodes();
        let body = ins.add(film);
        // Film and opening push the same outside gas, so neither is a source
        // on its own. Without outside gas on the film the opening is alone.
        let paired = outside_gas && self.far_end == FarEnd::Open;
        if outside_gas && !paired {
            ins.rads.push(RadDamp::monopole(vec![body], self.film_hz(), &gas));
        }
        let port = match self.far_end {
            FarEnd::Rigid => None,
            FarEnd::Open => {
                let mut port = self.open_end(&gas);
                if paired {
                    port.resistance = 0.0;
                }
                Some(port)
            }
        };
        ins.cavities.push(Cavity {
            heads: vec![body],
            volume: self.wall.as_ref().map_or(PI * self.radius * self.radius * self.depth, RevolvedWall::volume),
            port,
        });
        if paired {
            // Each end face takes its half of the displacement.
            let separation = match &self.wall {
                None => self.depth + END_FACE_DISPLACEMENT * self.radius,
                Some(wall) => self.depth + 0.5 * END_FACE_DISPLACEMENT * (self.radius + wall.far_radius()),
            };
            ins.attach_paired_radiation(body, 0, separation)?;
            notes.push(format!(
                "vessel: film and opening radiate as one pair {:.0} mm apart in free field",
                separation * 1e3
            ));
        }
        // The film alone names the slowest clock worth trying. The gas column stiffens it by an amount that only the
        // attached column tells, and the pressure basis freezes the clock it is attached on. So a clock that the two
        // together do not hold is given up, and the column is attached afresh on the next one.
        let ladder = crate::kit::clock_ladder(output_hz);
        let bare = ins;
        let slowest = bare.select_substeps(output_hz, &ladder, 0.6)?;
        let mut refused = String::new();
        let mut held = None;
        for substeps in ladder.into_iter().filter(|&n| n >= slowest) {
            let mut ins = bare.clone();
            ins.rate = output_hz * substeps as f64;
            ins.validate_bending_loss_clock()?;
            ins.validate_head_radiation()?;
            let attached = match (self.cavity_cutoff_hz, &self.wall) {
                (None, _) => Ok(0),
                (Some(cutoff), None) => {
                    let shape = Cylinder { radius: self.radius, depth: self.depth };
                    shape.attach(&mut ins, 0, cutoff, true).map(|a| a.1.len())
                }
                (Some(cutoff), Some(wall)) => wall.attach(&mut ins, 0, cutoff, true).map(|a| a.1.len()),
            };
            let modes = match attached {
                Ok(modes) => modes,
                // The fit of the wall layers ends at a fifth of the clock, so a faster one may hold them.
                Err(why) => {
                    refused = why;
                    continue;
                }
            };
            let (ratio, who) = ins.stability();
            if ratio < 0.95 {
                held = Some((ins, substeps, modes));
                break;
            }
            refused = format!("vessel: the coupled clock is unstable ({ratio:.3}, {who})");
            // A faster clock cures a stiff column, not a broken estimate.
            if !ratio.is_finite() {
                break;
            }
        }
        let Some((ins, substeps, modes)) = held else {
            return Err(refused);
        };
        notes.push(format!(
            "vessel: film of {nodes} nodes at {:.1} mm, in-vacuo (0,1) {:.1} Hz; {} gas column {:.0} x {:.0} mm with {modes} standing waves; {substeps} steps per sample",
            self.grid * 1e3,
            self.film_hz(),
            match self.far_end { FarEnd::Rigid => "sealed", FarEnd::Open => "open" },
            self.radius * 2e3,
            self.depth * 1e3,
        ));
        if ins.opening_shapes() > 0 {
            notes.push(format!("vessel: the gas also sways through the open end, in {} sideways shapes", ins.opening_shapes()));
        }
        if let Some(wall) = &self.wall {
            notes.push(format!(
                "vessel: the wall's inside runs from {:.1} to {:.1} mm of radius and holds {:.3} litres",
                wall.near_radius() * 1e3,
                wall.far_radius() * 1e3,
                wall.volume() * 1e3,
            ));
        }
        Ok(Assembly { instrument: ins, substeps, notes })
    }

    /// The opening as an air plug: interior inertance (the standing waves
    /// replace it when they are kept), the unflanged exterior correction, and
    /// a compact source's radiation resistance at the quarter-wave resonance.
    fn open_end(&self, gas: &GasState) -> Port {
        // The rounding of area back to a radius must not exceed the wall's.
        let radius = match &self.wall {
            None => self.radius * (1.0 - 1e-12),
            Some(wall) => wall.far_radius(),
        };
        let mut port = Port::new(radius, 0.0, [0.0, 0.0, -self.depth], -1.0);
        port.exterior_end_correction = UNFLANGED_END_CORRECTION * radius;
        port.length = port.interior_end_correction + port.exterior_end_correction;
        let hz = gas.sound_speed / (4.0 * (self.depth + port.exterior_end_correction));
        port.resistance = RadDamp::monopole(vec![], hz, gas).resistance;
        port
    }
}

/// A sprung soft mass above the film. A force on it presses it down until it
/// touches and rests there: a finger laid on a skin, a damper pad, a probe
/// foot. Unloaded, it hangs `clearance` above the film.
#[derive(Clone, Copy, Debug)]
pub struct Pad {
    pub mass: f64,
    /// The suspension that lifts it again [N/m, N s/m].
    pub suspension: (f64, f64),
    /// Where it lands and the radius it covers [m].
    pub place: (f64, f64),
    pub radius: f64,
    /// Its length, if it lies on the film; `radius` is then half its width.
    pub strip: Option<Strip>,
    pub clearance: f64,
    /// The law of the whole pad.
    pub contact: Law,
}

/// A pad with a length. A round face feels only the film's mean under it and leaves every shape
/// alone that turns about its middle. A finger, a rubber foot or a seal that lies on a surface is
/// soft all along: each of its cells is pressed by what moves under that cell.
#[derive(Clone, Copy, Debug)]
pub struct Strip {
    /// From the pad's middle to one of its ends [m]; the other end is as far the other way.
    pub reach: (f64, f64),
    /// Equal cells along it, each with its share of the pad's law.
    pub cells: usize,
}

impl Pad {
    /// What every cell feels of the film: nodes and their shares, one in all. A round pad is one cell.
    fn footprints(&self, film: &Body) -> Vec<Vec<(usize, f64)>> {
        let Some(Strip { reach: (rx, ry), cells }) = self.strip else {
            return vec![film.footprint(self.place.0, self.place.1, self.radius)];
        };
        let length = fs_math::det::sqrt(rx * rx + ry * ry);
        let across = (-ry / length * self.radius, rx / length * self.radius);
        // Two Gauss points along a cell and two across it average the film's shape, whatever its grid.
        let (gauss, half) = (1.0 / fs_math::det::sqrt(3.0), 1.0 / cells as f64);
        (0..cells)
            .map(|i| {
                let middle = (2 * i + 1) as f64 * half - 1.0;
                let mut shares = BTreeMap::new();
                for (s, t) in [(-gauss, -gauss), (gauss, -gauss), (-gauss, gauss), (gauss, gauss)] {
                    let along = middle + s * half;
                    let x = self.place.0 + along * rx + t * across.0;
                    let y = self.place.1 + along * ry + t * across.1;
                    for (node, share) in film.footprint(x, y, 0.0) {
                        *shares.entry(node).or_insert(0.0) += 0.25 * share;
                    }
                }
                shares.into_iter().collect()
            })
            .collect()
    }
}

/// A vessel with the free mass that strikes its film and the points where the
/// outside gas is observed, read from one description.
#[derive(Clone, Debug)]
pub struct Rig {
    pub vessel: Vessel,
    /// The film's loss tangent as ascending (frequency [Hz], value) points.
    pub loss_tangent: Vec<(f64, f64)>,
    /// What the film's edge keeps of its pull, as a loss compliance [m^2/N]
    /// ([`crate::edge_loss`]); None is an edge that keeps nothing.
    pub edge_loss: Option<f64>,
    /// The film held by equally spaced pulls of unequal strength ([`crate::uneven_stretch`]): where the
    /// first stands from the x axis [degrees], and each one against the others. None is an even pull.
    pub pulls: Option<(f64, Vec<f64>)>,
    /// Whether the film stretches where it slopes ([`Body::attach_held_stretch`]), or by one mean over all of it.
    pub local_stretch: bool,
    pub probe_mass: f64,
    pub probe_contact: Law,
    /// The load of the probe's own soft matter as it lands side on, if it has any
    /// ([`crate::blunt_entry`]): a finger, a water-filled bag.
    pub probe_entry: Option<BluntEntry>,
    /// Radius of the probe's face [m]; zero is a point.
    pub probe_face: f64,
    /// Whether the film sinks under the probe as deep as under its real face, also where that is smaller than a cell
    /// of the grid ([`Live::giving_under_patch`]). False is what the grid gives by itself.
    pub probe_dents: bool,
    pub pad: Option<Pad>,
    /// Receivers in the film's frame: origin at its centre, z outwards [m].
    pub receivers: Vec<[f64; 3]>,
    /// A rigid floor in the same frame, if there is one. A description gives
    /// its height [m]; a tilted vessel stands over `crate::plane`.
    pub floor: Option<crate::Floor>,
    /// The slowest clock the solver may choose [Hz] ([`crate::kit::clock_ladder`]). A description
    /// leaves it at the output's own rate; a player on a coarse grid may ask for less.
    pub slowest_clock_hz: f64,
}

impl Rig {
    pub const SCHEMA: &'static str = "frankensim.struck-vessel.v1";

    /// The unit a row's value is read in; `None` for a row this schema does not have.
    fn unit(key: &str) -> Option<&'static str> {
        Some(match key {
            "vessel.radius" | "vessel.depth" | "vessel.wall" | "film.thickness" | "probe.face" | "pad.place" | "pad.radius" | "pad.clearance"
            | "receiver" | "floor" | "numerics.grid" => "m",
            "vessel.far_end" | "vessel.stands" | "film.stretch" | "numerics.dent" => "-",
            "film.young" => "Pa",
            "film.poisson" => "1",
            "film.density" => "kg/m^3",
            "film.tension" => "N/m",
            "film.loss_tangent" => "Hz:1",
            "film.edge_loss" => "m^2/N",
            "film.pulls" => "deg,1",
            "probe.mass" | "pad.mass" => "kg",
            "probe.contact" | "pad.contact" => "N/m^a,1,s/m",
            "probe.entry" => "kg/m^3,m,m",
            "pad.suspension" => "N/m,N s/m",
            "pad.strip" => "m,m,1",
            "numerics.cavity_cutoff" => "Hz",
            _ => return None,
        })
    }

    /// Read a description: the schema on the first line, then one row per
    /// quantity with tab-separated key, value, unit, provenance and source.
    /// Lists are comma-separated; several receivers are separated by
    /// semicolons, the one to be rendered first. `#` begins a comment line.
    ///
    /// # Errors
    /// Refuses a missing, repeated, unknown or malformed row and one in another
    /// unit, so that nothing is silently defaulted.
    pub fn parse(text: &str) -> Result<Rig, String> {
        let mut lines = text
            .lines()
            .filter(|l| !l.trim().is_empty() && !l.starts_with('#'));
        if lines.next().map(str::trim) != Some(Self::SCHEMA) {
            return Err(format!("rig: the first line must be {}", Self::SCHEMA));
        }
        let mut rows = BTreeMap::new();
        for line in lines {
            let mut cells = line.split('\t').map(str::trim);
            let (Some(key), Some(value)) = (cells.next(), cells.next()) else {
                return Err(format!("rig: no value in {line:?}"));
            };
            let unit = cells.next().unwrap_or_default();
            if unit.is_empty() || cells.all(str::is_empty) {
                return Err(format!("rig: {key} needs its unit and provenance"));
            }
            if let Some(own) = Self::unit(key).filter(|own| *own != unit) {
                return Err(format!("rig: {key} is given in {own}, not in {unit}"));
            }
            if rows.insert(key, value).is_some() {
                return Err(format!("rig: {key} is given twice"));
            }
        }
        let number = |key: &str, text: &str| {
            text.trim()
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| format!("rig: {key} is not a finite number: {text:?}"))
        };
        let has_pad = rows.keys().any(|k| k.starts_with("pad."));
        let has_strip = rows.contains_key("pad.strip");
        let (has_wall, has_edge_loss) = (rows.contains_key("vessel.wall"), rows.contains_key("film.edge_loss"));
        // Without the row a wall surrounds the film, as in every description written before there was a choice.
        let free_standing = match rows.remove("vessel.stands") {
            None | Some("in-wall") => false,
            Some("free") => true,
            Some(other) => return Err(format!("rig: vessel.stands is free or in-wall, not {other:?}")),
        };
        let has_entry = rows.contains_key("probe.entry");
        let dent = rows.remove("numerics.dent");
        let local_stretch = match rows.remove("film.stretch") {
            None | Some("mean") => false,
            Some("local") => true,
            Some(other) => return Err(format!("rig: film.stretch is local or mean, not {other:?}")),
        };
        let pulls_given = rows.get("film.pulls").map_or(0, |v| v.split(',').count());
        let mut word = |key: &str| rows.remove(key).ok_or_else(|| format!("rig: {key} is missing"));
        let far_end = match word("vessel.far_end")? {
            "rigid" => FarEnd::Rigid,
            "open" => FarEnd::Open,
            other => return Err(format!("rig: vessel.far_end is rigid or open, not {other:?}")),
        };
        let floor = match word("floor")? {
            "none" => None,
            height => Some(crate::floor_z(number("floor", height)?)),
        };
        let mut pairs = |key: &str| {
            word(key)?
                .split(',')
                .map(|pair| {
                    let (at, value) = pair.split_once(':').ok_or_else(|| format!("rig: {key} holds pairs joined by a colon"))?;
                    Ok((number(key, at)?, number(key, value)?))
                })
                .collect::<Result<Vec<_>, String>>()
        };
        let loss_tangent = pairs("film.loss_tangent")?;
        let wall = if has_wall { Some(RevolvedWall::new(pairs("vessel.wall")?)?) } else { None };
        let receivers = word("receiver")?
            .split(';')
            .map(|point| {
                let place = point
                    .split(',')
                    .map(|v| number("receiver", v))
                    .collect::<Result<Vec<_>, _>>()?;
                <[f64; 3]>::try_from(place)
                    .map_err(|_| "rig: receiver takes three comma-separated values".to_string())
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut list = |key: &str, count: usize| -> Result<Vec<f64>, String> {
            let values = word(key)?
                .split(',')
                .map(|v| number(key, v))
                .collect::<Result<Vec<_>, _>>()?;
            if values.len() == count {
                Ok(values)
            } else {
                Err(format!("rig: {key} takes {count} comma-separated values"))
            }
        };
        let power = |v: Vec<f64>| Law::Power { k: v[0], alpha: v[1], mu: v[2] };
        let vessel = Vessel {
            radius: list("vessel.radius", 1)?[0],
            depth: list("vessel.depth", 1)?[0],
            wall,
            film: Film {
                thickness: list("film.thickness", 1)?[0],
                young: list("film.young", 1)?[0],
                poisson: list("film.poisson", 1)?[0],
                density: list("film.density", 1)?[0],
                tension: list("film.tension", 1)?[0],
            },
            far_end,
            grid: list("numerics.grid", 1)?[0],
            cavity_cutoff_hz: Some(list("numerics.cavity_cutoff", 1)?[0]),
            free_standing,
        };
        let pad = if has_pad {
            let suspension = list("pad.suspension", 2)?;
            let place = list("pad.place", 2)?;
            Some(Pad {
                mass: list("pad.mass", 1)?[0],
                suspension: (suspension[0], suspension[1]),
                place: (place[0], place[1]),
                radius: list("pad.radius", 1)?[0],
                strip: if has_strip {
                    let v = list("pad.strip", 3)?;
                    if !(v[0] * v[0] + v[1] * v[1] > 0.0 && v[2].fract() == 0.0 && (1.0..=64.0).contains(&v[2])) {
                        return Err("rig: pad.strip takes the way from the pad's middle to one end and 1 to 64 cells".into());
                    }
                    Some(Strip { reach: (v[0], v[1]), cells: v[2] as usize })
                } else {
                    None
                },
                clearance: list("pad.clearance", 1)?[0],
                contact: power(list("pad.contact", 3)?),
            })
        } else {
            None
        };
        let probe_dents = match dent {
            None | Some("grid") => false,
            Some("face") => true,
            Some(other) => return Err(format!("rig: numerics.dent is face or grid, not {other:?}")),
        };
        let rig = Rig {
            vessel,
            loss_tangent,
            edge_loss: if has_edge_loss { Some(list("film.edge_loss", 1)?[0]) } else { None },
            pulls: if pulls_given > 0 {
                let mut v = list("film.pulls", pulls_given)?;
                Some((v.remove(0), v))
            } else {
                None
            },
            local_stretch,
            probe_mass: list("probe.mass", 1)?[0],
            probe_contact: power(list("probe.contact", 3)?),
            probe_entry: if has_entry {
                let entry = list("probe.entry", 3)?;
                Some(BluntEntry::new(entry[0], entry[1], entry[2]).map_err(|e| format!("rig: probe.entry: {e}"))?)
            } else {
                None
            },
            probe_face: list("probe.face", 1)?[0],
            probe_dents,
            pad,
            receivers,
            floor,
            slowest_clock_hz: crate::kit::OUT_RATE,
        };
        match rows.keys().next() {
            Some(key) => Err(format!("rig: {key} is not a quantity of this description")),
            None => Ok(rig),
        }
    }

    /// The film's relaxation law through the loss points, linear between them,
    /// with the storage modulus equal to the film's own at their log-centre.
    fn film_law(&self) -> Result<FilmLaw, String> {
        let points = &self.loss_tangent;
        if points.len() < 2 || points.windows(2).any(|p| p[1].0 <= p[0].0) {
            return Err("rig: the loss tangent needs two or more points of ascending frequency".into());
        }
        let band = (points[0].0, points[points.len() - 1].0);
        crate::film::fit(
            &|hz| {
                let i = points.partition_point(|p| p.0 < hz).clamp(1, points.len() - 1);
                let (a, b) = (points[i - 1], points[i]);
                let value = a.1 + (b.1 - a.1) * (hz - a.0) / (b.0 - a.0);
                Ok((band.0..=band.1).contains(&hz).then_some(value))
            },
            band,
            fs_math::det::sqrt(band.0 * band.1),
        )
    }

    /// The rig at rest in `gas`, ready to be struck. With a pad, the scheduled
    /// force of the returned [Live] acts upwards on it, so a negative force
    /// lays it on the film.
    ///
    /// # Errors
    /// Refuses what [Vessel::assemble] and [Live::from_assembly] refuse.
    pub fn live(&self, gas: GasState) -> Result<Live, String> {
        let law = self.film_law()?;
        // A clock slower than the output still has to follow the fastest air wave: the fit of its wall layers ends
        // at a fifth of the clock.
        let air_needs_hz = 5.0 * self.vessel.cavity_cutoff_hz.unwrap_or(0.0);
        let clock = if self.slowest_clock_hz < crate::kit::OUT_RATE {
            crate::kit::clock_from(self.slowest_clock_hz, air_needs_hz).min(crate::kit::OUT_RATE)
        } else {
            self.slowest_clock_hz
        };
        let mut ins = self
            .vessel
            .assemble(gas, Some(law), true, clock)?
            .instrument;
        if self.local_stretch {
            let film = &self.vessel.film;
            ins.bodies[0].attach_held_stretch(film.young * film.thickness, film.poisson)?;
        }
        if let Some(compliance) = self.edge_loss {
            ins.bodies[0].attach_edge_loss(self.vessel.radius, compliance)?;
        }
        if let Some((first, pulls)) = &self.pulls {
            ins.bodies[0].attach_uneven_stretch(self.vessel.radius, first.to_radians(), pulls)?;
        }
        let mut force_node = None;
        if let Some(p) = self.pad {
            if !(p.mass > 0.0
                && p.suspension.0 >= 0.0
                && p.suspension.1 >= 0.0
                && p.radius >= 0.0
                && p.clearance >= 0.0)
            {
                return Err("rig: the pad needs a positive mass and nonnegative suspension, radius and clearance".into());
            }
            let (rx, ry) = p.strip.map_or((0.0, 0.0), |strip| strip.reach);
            if [1.0, -1.0].iter().any(|end| !((p.place.0 + end * rx).hypot(p.place.1 + end * ry) <= self.vessel.radius)) {
                return Err(format!("rig: the pad's middle or one of its ends lies off the film, whose radius is {} m", self.vessel.radius));
            }
            let body = ins.add(Body::point("pad", p.mass));
            ins.links.push(Link {
                a: (body, 0),
                b: None,
                k: p.suspension.0,
                c: p.suspension.1,
            });
            let cells = p.footprints(&ins.bodies[0]);
            let Law::Power { k, alpha, mu } = p.contact;
            let law = Law::Power { k: k / cells.len() as f64, alpha, mu };
            for face in cells {
                ins.contacts.push(Contact::new(
                    face.into_iter().map(|(node, share)| (0, node, share)).collect(),
                    vec![(body, 0, 1.0)],
                    p.clearance,
                    law,
                ));
            }
            force_node = Some((body, 0));
        }
        let probe = ins.add(Body::point("probe", self.probe_mass));
        for &place in &self.receivers {
            let mut mic = Mic::new(place);
            mic.floor = self.floor;
            let image = mic.floor.map(|floor| floor.image(place));
            let far = |p: [f64; 3]| !((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() <= FARTHEST_RECEIVER_M);
            if far(place) || image.is_some_and(far) {
                return Err(format!("rig: a receiver at {place:?}, or its image in the floor, lies over {FARTHEST_RECEIVER_M} m away"));
            }
            ins.mics.push(mic);
        }
        let mut touch = Contact::new(vec![(0, 0, 1.0)], vec![(probe, 0, 1.0)], 0.0, self.probe_contact);
        touch.entry = self.probe_entry;
        touch.active = false;
        ins.contacts.push(touch);
        let impact = SurfaceImpact {
            surface: 0,
            probe,
            interface: ImpactInterface::Existing(ins.contacts.len() - 1),
            radius_m: self.vessel.radius,
            footprint_m: self.probe_face,
            clearance_m: 2e-4,
        };
        let live = Live::from_assembly(ins, impact, force_node, 0.0)?;
        if self.probe_dents { live.giving_under_patch(self.probe_face) } else { Ok(live) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::live::Striker;
    use crate::radiation::bessel_j;
    use crate::standard_gas;

    /// Strongest line of `signal` between `lo` and `hi` [Hz], Hann window.
    fn strongest_hz(signal: &[f64], rate: f64, lo: f64, hi: f64) -> f64 {
        let n = signal.len() as f64;
        let power = |hz: f64| {
            let (mut re, mut im) = (0.0, 0.0);
            for (i, x) in signal.iter().enumerate() {
                let window = 1.0 - (2.0 * PI * i as f64 / n).cos();
                let phase = 2.0 * PI * hz * i as f64 / rate;
                re += window * x * phase.cos();
                im += window * x * phase.sin();
            }
            re * re + im * im
        };
        let step = 0.25 * rate / n;
        let count = ((hi - lo) / step) as usize;
        let best = (0..=count)
            .map(|i| lo + i as f64 * step)
            .max_by(|a, b| power(*a).total_cmp(&power(*b)))
            .unwrap();
        let (a, b, c) = (power(best - step), power(best), power(best + step));
        best + 0.5 * step * (a - c) / (a - 2.0 * b + c)
    }

    /// A 40 mm polyester gauge diaphragm at 300 N/m.
    fn gauge(depth: f64) -> Vessel {
        Vessel {
            radius: 0.02,
            depth,
            wall: None,
            film: Film {
                thickness: 1e-4,
                young: 4.9e9,
                poisson: 0.38,
                density: 1390.0,
                tension: 300.0,
            },
            far_end: FarEnd::Rigid,
            grid: 0.02 / 24.0,
            cavity_cutoff_hz: None,
            free_standing: false,
        }
    }

    /// Release the film from a small dished shape, times its x if `rocking`,
    /// and read the line of its motion in that shape. `outside` is the gas
    /// around it, if any.
    fn line_hz(vessel: &Vessel, outside: Option<GasState>, rocking: bool, lo: f64, hi: f64) -> f64 {
        let gas = outside.unwrap_or_else(standard_gas);
        let mut ins = vessel.assemble(gas, None, outside.is_some(), 48_000.0).unwrap().instrument;
        let film = &mut ins.bodies[0];
        let side: Vec<f64> = (0..film.n)
            .map(|i| if rocking { film.xy[i][0] / vessel.radius } else { 1.0 })
            .collect();
        for i in 0..film.n {
            let r2 = (film.xy[i][0].powi(2) + film.xy[i][1].powi(2)) / vessel.radius.powi(2);
            film.w[i] = 1e-8 * (1.0 - r2) * side[i];
            film.wp[i] = film.w[i];
        }
        let steps = (0.1 * ins.rate) as usize;
        let mut motion = Vec::with_capacity(steps);
        for _ in 0..steps {
            ins.step(&mut []);
            motion.push(ins.bodies[0].w.iter().zip(&side).map(|(w, s)| w * s).sum::<f64>());
        }
        strongest_hz(&motion, ins.rate, lo, hi)
    }

    /// The same for the breathing shape with nothing outside.
    fn free_line_hz(vessel: &Vessel, lo: f64, hi: f64) -> f64 {
        line_hz(vessel, None, false, lo, hi)
    }

    /// Oracle: gas that a small film pushes to and fro without compressing it
    /// is a mass proportional to its density. So for the rocking shape, which
    /// moves no net volume, `(bare / loaded)^2 - 1` halves when the pressure
    /// does, and a thin gas leaves the bare film's line.
    #[test]
    fn the_gas_a_rocking_film_carries_is_proportional_to_its_density() {
        let mut vessel = gauge(0.01);
        vessel.film.thickness = 2.5e-5;
        let bare = line_hz(&vessel, None, true, 1_500.0, 4_000.0);
        let carried = |pressure: f64| {
            let gas = GasState::try_new_moist_air(293.15, pressure, 0.0).unwrap();
            (bare / line_hz(&vessel, Some(gas), true, 1_500.0, 4_000.0)).powi(2) - 1.0
        };
        let (full, half, thin) = (carried(101_325.0), carried(50_662.5), carried(1_013.25));
        assert!(full > 0.1, "the case must be ruled by its gas: {full}");
        assert!((full / half - 2.0).abs() < 0.06, "{full} against {half}");
        assert!(thin.abs() < 0.03 * full, "{thin} against {full}");
    }

    /// Oracle: a clamped membrane over a sealed small chamber satisfies
    /// x^2 J0(x) = -(rho c^2 pi a^4 / (V T)) J2(x), x = omega a / c_film
    /// (uniform chamber pressure, no exterior load). A 10 mm chamber raises
    /// this diaphragm from 2.405 to about 4.07.
    #[test]
    fn a_sealed_gauge_diaphragm_rings_on_its_gas_spring() {
        let gas = standard_gas();
        let sealed = gauge(0.01);
        let stiffness = gas.density * gas.sound_speed.powi(2) * sealed.radius.powi(2)
            / (sealed.depth * sealed.film.tension);
        let residual = |x: f64| x * x * bessel_j(0, x) + stiffness * bessel_j(2, x);
        let (mut lo, mut hi) = (2.404_825_557_695_773, 5.0);
        assert!(residual(lo) > 0.0 && residual(hi) < 0.0);
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if residual(mid) > 0.0 { lo = mid } else { hi = mid }
        }
        let expected = lo / 2.404_825_557_695_773;
        assert!(expected > 1.6, "the case must be ruled by its gas: {expected}");
        // A chamber a hundred thousand times deeper leaves the bare film on
        // the same grid, so the grid's own frequency error cancels.
        let bare = free_line_hz(&gauge(1e3), 300.0, 3000.0);
        let measured = free_line_hz(&sealed, 300.0, 3000.0) / bare;
        assert!((measured / expected - 1.0).abs() < 0.01, "{measured} against {expected}");
    }

    /// Oracle: a 1 m pipe closed by a nearly immovable film and open at the
    /// far end resonates at c / 4(L + 0.6133 a). A sealed pipe has no such line
    /// because it has no opening to move.
    #[test]
    fn an_open_pipe_behind_a_stiff_film_is_a_quarter_wave() {
        let gas = standard_gas();
        let mut pipe = Vessel { depth: 1.0, cavity_cutoff_hz: Some(9_000.0), ..gauge(1.0) };
        pipe.film = Film { thickness: 3e-4, tension: 3e4, ..pipe.film };
        pipe.grid = pipe.radius / 8.0;
        let sealed = pipe.assemble(gas, None, false, 48_000.0).unwrap();
        assert!(sealed.instrument.cavities[0].port.is_none());
        pipe.far_end = FarEnd::Open;
        let mut ins = pipe.assemble(gas, None, false, 48_000.0).unwrap().instrument;
        ins.cavities[0].port.as_mut().unwrap().u = 1e-9;
        let steps = (0.25 * ins.rate) as usize;
        let mut flow = Vec::with_capacity(steps);
        for _ in 0..steps {
            ins.step(&mut []);
            flow.push(ins.cavities[0].port.as_ref().unwrap().u);
        }
        let expected = gas.sound_speed / (4.0 * (pipe.depth + UNFLANGED_END_CORRECTION * pipe.radius));
        let measured = strongest_hz(&flow, ins.rate, 40.0, 160.0);
        assert!((measured / expected - 1.0).abs() < 0.01, "{measured} against {expected}");
    }

    /// A membrane over a short open tube: its breathing shape pushes gas out of
    /// one end while the other draws it in, so it rings longer than a film
    /// whose ends each radiate as if the other were not there. By how much
    /// follows from the exact power of two sources a distance d apart,
    /// proportional to f^2 (a^2 + b^2 - 2 a b sin(kd) / kd), with the two
    /// flows a and b read from the solve.
    #[test]
    fn an_open_tube_cancels_part_of_its_films_sound() {
        let gas = standard_gas();
        let tube = Vessel {
            radius: 0.08,
            depth: 0.15,
            wall: None,
            film: Film {
                thickness: 5e-4,
                young: 3e9,
                poisson: 0.35,
                density: 1200.0,
                tension: 3000.0,
            },
            far_end: FarEnd::Open,
            grid: 0.01,
            cavity_cutoff_hz: None,
            free_standing: false,
        };
        let ring_down = |mut ins: Instrument| {
            let film = &mut ins.bodies[0];
            for i in 0..film.n {
                let r2 = (film.xy[i][0].powi(2) + film.xy[i][1].powi(2)) / tube.radius.powi(2);
                film.w[i] = 1e-7 * (1.0 - r2);
                film.wp[i] = film.w[i];
            }
            let window = (0.02 * ins.rate) as usize;
            let (mut film_side, mut mouth) = (Vec::new(), Vec::new());
            for _ in 0..4 * window {
                ins.step(&mut []);
                let film = &ins.bodies[0];
                film_side.push(film.w.iter().sum::<f64>() * film.h * film.h);
                mouth.push(ins.cavities[0].port.as_ref().unwrap().x);
            }
            let square = |x: &[f64]| x.iter().map(|v| v * v).sum::<f64>();
            let late = |x: &[f64], n: usize| square(&x[n * window..(n + 1) * window]);
            let decrement = (late(&film_side, 1) / late(&film_side, 3)).ln();
            let hz = strongest_hz(&film_side[window..], ins.rate, 60.0, 600.0);
            (decrement, hz, (square(&mouth[window..]) / square(&film_side[window..])).sqrt())
        };
        let paired = tube.assemble(gas, None, true, 48_000.0).unwrap().instrument;
        assert!(paired.rads.is_empty() && paired.cavities[0].port.as_ref().unwrap().resistance == 0.0);
        let mut apart = tube.assemble(gas, None, false, 48_000.0).unwrap().instrument;
        apart.bodies[0].air_mass = 8.0 * gas.density * tube.radius.powi(3) / 3.0;
        apart.rads.push(RadDamp::monopole(vec![0], tube.film_hz(), &gas));
        let ((together, hz, ratio), (separate, _, _)) = (ring_down(paired), ring_down(apart));
        let kd = 2.0 * PI * hz / gas.sound_speed * (tube.depth + END_FACE_DISPLACEMENT * tube.radius);
        // The separate openings hold the resistance of the film's bare pitch.
        let expected = (tube.film_hz() / hz).powi(2) * (1.0 + ratio * ratio)
            / (1.0 + ratio * ratio - 2.0 * ratio * kd.sin() / kd);
        let measured = separate / together;
        assert!(expected > 2.0, "{expected}: the ends must cancel for this to test anything");
        assert!(
            (measured / expected - 1.0).abs() < 0.15,
            "decays {measured:.3} times slower against {expected:.3} at {hz:.1} Hz, flows 1 to {ratio:.3}"
        );
        let long = Vessel { depth: 2.0, ..tube };
        assert!(long.assemble(gas, None, true, 48_000.0).is_err());
    }

    /// A burst-disc film over a sealed chamber, with a drop probe and a foot.
    fn chamber_rig() -> String {
        [
            Rig::SCHEMA,
            "# key, value, unit, provenance, source",
            "vessel.radius\t0.05\tm\tchoice\ttest",
            "vessel.depth\t0.05\tm\tchoice\ttest",
            "vessel.far_end\trigid\t-\tchoice\ttest",
            "film.thickness\t2e-4\tm\tchoice\ttest",
            "film.young\t4.9e9\tPa\tchoice\ttest",
            "film.poisson\t0.38\t1\tchoice\ttest",
            "film.density\t1390\tkg/m^3\tchoice\ttest",
            "film.tension\t2000\tN/m\tchoice\ttest",
            "film.loss_tangent\t20:0.02,20000:0.02\tHz:1\tchoice\ttest",
            "probe.mass\t0.005\tkg\tchoice\ttest",
            "probe.contact\t1e7,1.5,0.1\tN/m^a,1,s/m\tchoice\ttest",
            "probe.face\t0\tm\tchoice\ttest",
            "pad.mass\t0.02\tkg\tchoice\ttest",
            "pad.suspension\t200,4\tN/m,N s/m\tchoice\ttest",
            "pad.place\t0.01,0\tm\tchoice\ttest",
            "pad.radius\t0.012\tm\tchoice\ttest",
            "pad.clearance\t0.001\tm\tchoice\ttest",
            "pad.contact\t5e6,2,0.2\tN/m^a,1,s/m\tchoice\ttest",
            "receiver\t0.2,0,0.5\tm\tchoice\ttest",
            "floor\tnone\tm\tchoice\ttest",
            "numerics.grid\t0.005\tm\tnumerical\ttest",
            "numerics.cavity_cutoff\t4000\tHz\tnumerical\ttest",
        ]
        .join("\n")
    }

    /// Oracle: at rest the pressed pad is in static balance, so the film
    /// carries the applied force less the suspension's share.
    #[test]
    fn a_pressed_pad_rests_on_the_film_in_static_balance() {
        let mut live = Rig::parse(&chamber_rig()).unwrap().live(standard_gas()).unwrap();
        let mut out = vec![0.0f32; 24_000];
        live.read_pressure(&mut out[..480]).unwrap();
        assert!(out[..480].iter().all(|p| *p == 0.0), "a rig at rest is silent");
        // Force the film carries and force the suspension carries.
        let shares = |live: &Live| {
            let ins = live.instrument();
            let pad = ins.bodies.iter().position(|b| b.name == "pad").unwrap();
            let film = ins.contacts.iter().find(|c| c.b[0].0 == pad).unwrap().force;
            (film, -200.0 * ins.bodies[pad].w[0])
        };
        live.schedule_force(-2.0, 0.02).unwrap();
        live.read_pressure(&mut out).unwrap();
        let (film, suspension) = shares(&live);
        assert!(suspension > 0.2, "the pad first travels its clearance: {suspension}");
        assert!((film + suspension - 2.0).abs() < 0.01, "{film} + {suspension}");
        live.schedule_force(0.0, 0.02).unwrap();
        live.read_pressure(&mut out).unwrap();
        assert_eq!(shares(&live).0, 0.0, "a released pad leaves the film");
    }

    /// Oracle: a soft foot lies across the still line of a film's first tilting shape J1(k r) cos(angle).
    /// Each of its cells is moved by that shape, and for a light foot theory gives the rate at which it
    /// drains it: the sum of c phi^2 over the cells, over twice the shape's mass, with c = the law's loss
    /// times the force the cell carries. A round foot with the same law at the same place feels the
    /// shape's mean, which is nothing, and drains nothing.
    #[test]
    fn a_foot_across_a_still_line_drains_the_shape_cell_by_cell() {
        let thin = GasState::try_new_moist_air(293.15, 2_000.0, 0.0).unwrap();
        let round = chamber_rig()
            .replace("20:0.02,20000:0.02", "20:0.0002,20000:0.0002")
            .replace("pad.place\t0.01,0", "pad.place\t0,-0.025")
            .replace("pad.radius\t0.012", "pad.radius\t0.004")
            .replace("pad.contact\t5e6,2,0.2", "pad.contact\t600,1,0.2");
        let strip = format!("{round}\npad.strip\t0.02,0,4\tm,m,1\tchoice\ttest");
        let (a, k) = (0.05, 3.831_705_970_207_512 / 0.05);
        let shape = |x: f64, y: f64| {
            let r = (x * x + y * y).sqrt();
            if r > 0.0 { bessel_j(1, k * r) * x / r } else { 0.0 }
        };
        // Rate at which the tilting shape fades [1/s], and the force each cell of the foot carries [N]. The foot's
        // suspension carries the rest of the load: more of it over one cell, where the film gives more.
        let fades = |rig: &str| {
            let mut live = Rig::parse(rig).unwrap().live(thin).unwrap();
            live.schedule_force(-0.5, 0.01).unwrap();
            live.read_pressure(&mut vec![0.0f32; 24_000]).unwrap();
            let foot = live.instrument().bodies.iter().position(|b| b.name == "pad").unwrap();
            let carried: Vec<f64> =
                live.instrument().contacts.iter().filter(|c| c.b[0].0 == foot).map(|c| c.force).collect();
            let suspension = -200.0 * live.instrument().bodies[foot].w[0];
            assert!((carried.iter().sum::<f64>() + suspension - 0.5).abs() < 0.005, "{carried:?} and {suspension} N");
            live.strike(0.02, 0.0, 0.02);
            let mut level = |from: usize, to: usize, seen: &mut usize| {
                let mut sum = 0.0;
                while *seen < to {
                    live.read_pressure(&mut [0.0f32]).unwrap();
                    let film = &live.instrument().bodies[0];
                    let q: f64 = film.w.iter().zip(&film.xy).map(|(w, p)| w * shape(p[0], p[1])).sum();
                    if *seen >= from { sum += q * q; }
                    *seen += 1;
                }
                sum
            };
            let mut seen = 0;
            let (early, late) = (level(480, 1440, &mut seen), level(2880, 3840, &mut seen));
            (0.5 * (early / late).ln() * 48_000.0 / 2400.0, carried)
        };
        let ((plain, one), (celled, four)) = (fades(&round), fades(&strip));
        assert_eq!((one.len(), four.len()), (1, 4));
        let mass = 2e-4 * 1390.0 * PI * a * a / 2.0 * bessel_j(0, k * a).powi(2);
        let expected: f64 = four.iter().zip([-0.015, -0.005, 0.005, 0.015])
            .map(|(force, x)| 0.2 * force * shape(x, -0.025).powi(2)).sum::<f64>() / (2.0 * mass);
        assert!(expected > 3.0, "the foot must matter: {expected}");
        assert!(((celled - plain) / expected - 1.0).abs() < 0.1, "{celled} - {plain} against {expected}");
    }

    /// Oracle: observers do not disturb what they observe. Two receivers in one
    /// solve read, bit for bit, what each reads in a solve of its own.
    #[test]
    fn receivers_of_one_solve_read_what_each_reads_alone() {
        let near = chamber_rig();
        let far = near.replace("receiver\t0.2,0,0.5", "receiver\t-1,0.4,0.9");
        let both = near.replace("receiver\t0.2,0,0.5", "receiver\t0.2,0,0.5; -1,0.4,0.9");
        assert!(near != far && near != both);
        let hear = |rig: &str| {
            let mut live = Rig::parse(rig).unwrap().live(standard_gas()).unwrap();
            live.strike(0.02, 0.01, 1.0);
            let mut heard = vec![vec![]; live.instrument().mics.len()];
            for _ in 0..2400 {
                let mut frame = [0.0f32];
                live.read_pressure(&mut frame).unwrap();
                heard[0].push(frame[0]);
                for (channel, p) in heard[1..].iter_mut().zip(live.other_pressures()) {
                    channel.push(p as f32);
                }
            }
            heard
        };
        let (near, far, both) = (hear(&near), hear(&far), hear(&both));
        assert!(near[0].iter().any(|p| p.abs() > 1e-3) && near[0] != far[0]);
        assert!(both == vec![near[0].clone(), far[0].clone()]);
    }

    /// An open chamber that stands free is heard as the sum of what receivers in the walls of its two ends hear, each
    /// on its way round the rims.
    #[test]
    fn a_free_chamber_is_heard_round_its_rims() {
        let open = chamber_rig().replace("vessel.far_end\trigid", "vessel.far_end\topen");
        // The lower end hears the listener's mirror image in its own plane, z = -0.05.
        let ends = open.replace("receiver\t0.2,0,0.5", "receiver\t0.2,0,0.5; 0.2,0,-0.6");
        assert!(open != chamber_rig() && ends != open);
        let body = Rig::parse(&open).unwrap().vessel.outside();
        let mut whole = Rig::parse(&open).unwrap().live(standard_gas()).unwrap().heard_round(body).unwrap();
        let mut ends = Rig::parse(&ends).unwrap().live(standard_gas()).unwrap();
        whole.strike(0.02, 0.01, 1.0);
        ends.strike(0.02, 0.01, 1.0);
        let (mut got, mut upper, mut lower) = (vec![], vec![], vec![]);
        for _ in 0..2400 {
            let mut frame = [0.0f32];
            whole.read_pressure(&mut frame).unwrap();
            got.push(f64::from(frame[0]));
            ends.read_pressure(&mut frame).unwrap();
            upper.push(f64::from(frame[0]));
            lower.extend(ends.other_pressures());
        }
        let paths = body.paths([0.2, 0.0, 0.5], standard_gas().sound_speed, 48_000.0).unwrap();
        let through = |taps: &[f64], x: &[f64], i: usize| -> f64 { taps.iter().zip(x[..=i].iter().rev()).map(|(h, x)| h * x).sum() };
        let peak = got.iter().fold(0.0_f64, |most, p| most.max(p.abs()));
        assert!(peak > 1e-3 && lower.iter().any(|p| p.abs() > 0.01 * peak), "both ends sound");
        for (i, p) in got.iter().enumerate() {
            let expected = through(&paths[0].taps, &upper, i) + through(&paths[1].taps, &lower, i);
            assert!((p - expected).abs() < 1e-5 * peak, "frame {i}: {p} against {expected}");
        }
        assert!(whole.other_pressures().next().is_none());
        assert_eq!(whole.filter_latency_frames(), ends.filter_latency_frames() + crate::end_shadow::LEAD);
        assert!(whole.heard_round(body).is_err(), "it has begun");
    }

    /// A gauge's film and the probe that knocks on it, each read by its place: the film as the struck surface
    /// is read, the probe where Newton's second law for a free mass has it, still flying before it lands.
    #[test]
    fn every_body_is_read_by_its_place() {
        let mut live = Rig::parse(&chamber_rig()).unwrap().live(standard_gas()).unwrap();
        live.strike(0.02, 0.01, 1.0);
        let (film, probe) = {
            let at = |name: &str| live.instrument().bodies.iter().position(|b| b.name.contains(name)).unwrap();
            (at("film"), at("probe"))
        };
        assert_eq!(live.body_displacement(probe).len(), 1);
        live.read_pressure(&mut [0.0f32; 2]).unwrap();
        let (from, speed) = (live.body_displacement(probe)[0], live.body_velocity(probe)[0]);
        assert!((speed.abs() - 1.0).abs() < 1e-2, "{speed}");
        live.read_pressure(&mut [0.0f32; 1]).unwrap();
        let flown = f64::from(live.body_displacement(probe)[0] - from);
        assert!((flown - f64::from(speed) / 48_000.0).abs() < 1e-7, "{flown}");
        live.read_pressure(&mut [0.0f32; 400]).unwrap();
        assert_eq!(live.body_displacement(film), live.surface_displacement());
        assert_eq!(live.body_velocity(film), live.surface_velocity());
        assert_eq!(live.body_xy(film), live.surface_xy());
        assert!(live.body_velocity(film).iter().any(|v| v.abs() > 1e-3));
    }

    #[test]
    fn a_description_defaults_nothing() {
        let rig = chamber_rig();
        assert!(Rig::parse(&rig).is_ok());
        for key in ["film.density", "floor", "pad.mass", "receiver", "film.loss_tangent", "vessel.far_end"] {
            let without: Vec<&str> = rig.lines().filter(|l| !l.starts_with(key)).collect();
            assert!(Rig::parse(&without.join("\n")).is_err(), "{key}");
        }
        for extra in [
            "film.density\t1000\tkg/m^3\tchoice\ttwice",
            "film.colour\t1\t-\tchoice\tunknown",
            "pad.strip\t0,0,3\tm,m,1\tchoice\tno length",
            "pad.strip\t0.01,0,2.5\tm,m,1\tchoice\tbroken cells",
            "vessel.vent\t1",
        ] {
            assert!(Rig::parse(&format!("{rig}\n{extra}")).is_err(), "{extra}");
        }
        let away = rig.replace("receiver\t0.2,0,0.5", "receiver\t0.2,0,20000");
        assert!(Rig::parse(&away).unwrap().live(standard_gas()).err().unwrap().contains("over 1000 m away"));
        assert!(Rig::parse(&rig.replace("0.005\tkg", "nan\tkg")).is_err());
        let millimetres = rig.replace("vessel.radius\t0.05\tm", "vessel.radius\t50\tmm");
        assert!(Rig::parse(&millimetres).unwrap_err().contains("vessel.radius is given in m, not in mm"));
    }

    #[test]
    fn a_pad_beside_the_film_is_refused() {
        let placed = |place: &str, strip: &str| {
            let rig = format!("{}{strip}", chamber_rig().replace("pad.place\t0.01,0", &format!("pad.place\t{place}")));
            Rig::parse(&rig).unwrap().live(standard_gas()).err()
        };
        assert!(placed("0.03,0.03", "").is_none());
        assert!(placed("0.04,0.04", "").unwrap().contains("off the film"));
        assert!(placed("0.03,0.03", "\npad.strip\t0.02,0,4\tm,m,1\tchoice\ttest").unwrap().contains("off the film"));
    }

    /// The straight wall given station by station is the vessel without one:
    /// the same line of a film ruled by its gas, and an open end of the same
    /// width. A tapering wall holds less gas, so its spring is stiffer.
    #[test]
    fn a_wall_given_by_stations_is_the_vessel_it_describes() {
        let straight = gauge(0.01);
        let wall = |far: f64| Some(RevolvedWall::new(vec![(0.0, 0.02), (0.01, far)]).unwrap());
        let line = |v: &Vessel| free_line_hz(v, 300.0, 3000.0);
        let plain = line(&Vessel { cavity_cutoff_hz: Some(15_000.0), ..straight.clone() });
        let given = line(&Vessel { cavity_cutoff_hz: Some(15_000.0), wall: wall(0.02), ..straight.clone() });
        assert!((given / plain - 1.0).abs() < 1e-6, "{given} against {plain}");
        let tapered = line(&Vessel { cavity_cutoff_hz: Some(15_000.0), wall: wall(0.012), ..straight.clone() });
        assert!(tapered > 1.05 * plain, "{tapered} against {plain}");
        let gas = standard_gas();
        let mouth = |far: f64| {
            let vessel = Vessel { wall: wall(far), far_end: FarEnd::Open, cavity_cutoff_hz: Some(15_000.0), ..straight.clone() };
            vessel.assemble(gas, None, false, 48_000.0).unwrap().instrument.cavities[0].port.as_ref().unwrap().area
        };
        assert!((mouth(0.012) / (PI * 0.012 * 0.012) - 1.0).abs() < 1e-12);
        for (depth, near) in [(0.02, 0.02), (0.01, 0.03)] {
            let bad = Vessel {
                wall: Some(RevolvedWall::new(vec![(0.0, near), (depth, 0.01)]).unwrap()),
                ..straight.clone()
            };
            assert!(bad.assemble(gas, None, false, 48_000.0).is_err());
        }
    }

    /// The two optional rows reach the solve: a lossy edge takes heat out of a
    /// struck film, and the wall's stations set the gas it holds.
    #[test]
    fn a_description_may_give_the_wall_and_the_edge() {
        let plain = chamber_rig();
        let rig = format!("{plain}\nvessel.wall\t0:0.045,0.05:0.03\tm\tchoice\ttest\nfilm.edge_loss\t2e-8\tm^2/N\tchoice\ttest");
        let mut live = Rig::parse(&rig).unwrap().live(standard_gas()).unwrap();
        live.strike(0.02, 0.01, 1.0);
        let mut out = vec![0.0f32; 2400];
        live.read_pressure(&mut out).unwrap();
        let ins = live.instrument();
        assert!(ins.bodies[0].edge_heat_j() > 0.0);
        let volume = PI * 0.05 / 3.0 * (0.045f64.powi(2) + 0.045 * 0.03 + 0.03f64.powi(2));
        assert!((ins.cavities[0].volume / volume - 1.0).abs() < 1e-12);
        assert!(Rig::parse(&rig.replace("0.05:0.03", "0.04:0.03")).unwrap().live(standard_gas()).is_err());
        assert!(Rig::parse(&rig.replace("0:0.045,", "")).is_err());
        // On a free body the rocking film loses less to the gas than in a wall: 0.55 to 0.85 of it for a film
        // smaller than the wave. With next to no loss of its own, that is most of what it loses.
        let quiet = plain.replace("20:0.02,20000:0.02", "20:0.00002,20000:0.00002");
        let rocks = |stands: &str| {
            let mut live = Rig::parse(&format!("{quiet}\nvessel.stands\t{stands}\t-\tchoice\ttest")).unwrap().live(standard_gas()).unwrap();
            live.strike(0.03, 0.0, 0.05);
            let mut tilt = |samples: usize| {
                let mut sum = 0.0;
                for _ in 0..samples {
                    live.read_pressure(&mut [0.0f32]).unwrap();
                    let film = &live.instrument().bodies[0];
                    let q: f64 = film.w.iter().zip(&film.xy).map(|(w, p)| w * p[0]).sum();
                    sum += q * q;
                }
                sum
            };
            let (_, early, _, late) = (tilt(2400), tilt(2400), tilt(7200), tilt(2400));
            (early / late).ln()
        };
        let (free, wall) = (rocks("free"), rocks("in-wall"));
        assert!(wall > 0.0 && (0.5..0.95).contains(&(free / wall)), "{free} against {wall}");
        assert!(Rig::parse(&format!("{plain}\nvessel.stands\tsomewhere\t-\tchoice\ttest")).is_err());
        // Four lugs of unequal pull, the first at 30 degrees, turn a blow on the x axis partly aside.
        let lugs = format!("{rig}\nfilm.pulls\t30,1.04,0.95,1.05,0.96\tdeg,1\tchoice\ttest");
        let aside = |rig: &str| {
            let mut live = Rig::parse(rig).unwrap().live(standard_gas()).unwrap();
            live.strike(0.02, 0.0, 1.0);
            live.read_pressure(&mut vec![0.0f32; 1200]).unwrap();
            let film = &live.instrument().bodies[0];
            let (across, all) = film.xy.iter().zip(&film.w).fold((0.0, 0.0), |s, (p, w)| (s.0 + p[1] * w, s.1 + (p[1] * w).abs()));
            (across / all).abs()
        };
        assert!(aside(&rig) < 1e-9 && aside(&lugs) > 1e-3, "{} {}", aside(&rig), aside(&lugs));
        assert!(Rig::parse(&lugs.replace("30,1.04,0.95,1.05,0.96", "30,1.04")).unwrap().live(standard_gas()).is_err());
        // Whether the film stretches where it slopes is heard after a hard blow and not after a gentle one.
        let local = format!("{rig}\nfilm.stretch\tlocal\t-\tchoice\ttest");
        let heard = |rig: &str, speed: f64| {
            let mut live = Rig::parse(rig).unwrap().live(standard_gas()).unwrap();
            live.strike(0.02, 0.01, speed);
            let mut out = vec![0.0f32; 1200];
            live.read_pressure(&mut out).unwrap();
            out
        };
        let apart = |speed: f64| {
            let (a, b) = (heard(&rig, speed), heard(&local, speed));
            let square = |x: &mut dyn Iterator<Item = f32>| x.map(|v| f64::from(v).powi(2)).sum::<f64>();
            (square(&mut a.iter().zip(&b).map(|(a, b)| a - b)) / square(&mut a.iter().copied())).sqrt()
        };
        let (gentle, hard) = (apart(0.01), apart(3.0));
        assert!(gentle < 0.02 && hard > 5.0 * gentle, "{gentle} and {hard}");
        assert!(Rig::parse(&local.replace("\tlocal", "\tsometimes")).unwrap_err().contains("local or mean"));
    }

    /// A soft probe that lands side on pushes at once, where the same probe
    /// without its own inertia first has to be squeezed; both leave the film
    /// ringing, and the row takes three positive numbers.
    #[test]
    fn a_soft_probe_lands_with_the_weight_of_what_it_sets_moving() {
        let plain = chamber_rig().replace("1e7,1.5,0.1", "1e4,1.5,0");
        let soft = format!("{plain}\nprobe.entry\t1100,0.004,0.01\tkg/m^3,m,m\tchoice\ttest");
        let early = |rig: &str| {
            let mut live = Rig::parse(rig).unwrap().live(standard_gas()).unwrap();
            live.strike(0.02, 0.01, 4.0);
            let contact = live.instrument().contacts.len() - 1;
            let mut pushed = 0.0f64;
            // 0.2 mm of free flight and the first 0.8 mm of contact
            for _ in 0..12 {
                live.read_pressure(&mut [0.0f32]).unwrap();
                pushed = pushed.max(live.instrument().contacts[contact].force);
            }
            pushed
        };
        assert!(early(&soft) > 5.0 * early(&plain));
        assert!(Rig::parse(&soft.replace("0.004,", "")).is_err());
        assert!(Rig::parse(&soft.replace("0.004", "-0.004")).is_err());
    }

    /// A hard bead on a burst disc, whose face is a third of the grid's cell. What it gives the film in the first
    /// millisecond, before the rim answers, cannot depend on where the grid's nodes happen to lie, nor on how many
    /// there are. Without the dent it depends on how many: such a face lands on the nearest node alone, alike on each.
    #[test]
    fn a_hard_bead_pushes_a_film_alike_between_and_on_the_nodes() {
        let plain = chamber_rig().lines().filter(|l| !l.starts_with("pad.")).collect::<Vec<_>>().join("\n")
            .replace("probe.face\t0\t", "probe.face\t0.0015\t");
        let dented = format!("{plain}\nnumerics.dent\tface\t-\tnumerical\ttest");
        let impulse = |rig: &str, x: f64, y: f64| {
            let mut live = Rig::parse(rig).unwrap().live(standard_gas()).unwrap();
            live.strike(x, y, 1.0);
            let contact = live.instrument().contacts.len() - 1;
            let mut pushed = 0.0;
            // 0.2 mm of free flight and one millisecond of contact
            for _ in 0..58 {
                live.read_pressure(&mut [0.0f32]).unwrap();
                pushed += live.instrument().contacts[contact].force / 48_000.0;
            }
            pushed
        };
        let places = [(0.0, 0.0), (0.0025, 0.0025), (0.0025, 0.0), (0.00135, 0.00065)];
        let spread = |rig: &str| {
            let all = places.map(|(x, y)| impulse(rig, x, y));
            let (low, high) = all.iter().fold((f64::MAX, 0.0f64), |(a, b), &v| (a.min(v), b.max(v)));
            println!("impulses {all:?} N s, spread {:.4}", high / low - 1.0);
            (high / low - 1.0, all)
        };
        let ((_, bare), (even, dent)) = (spread(&plain), spread(&dented));
        assert!(even < 0.015, "{even}");
        let here = dent[0];
        let finer = |rig: &str| rig.replace("numerics.grid\t0.005", "numerics.grid\t0.0025");
        let there = impulse(&finer(&dented), 0.0, 0.0);
        println!("on half the grid: {here} to {there} N s with the dent");
        assert!((there / here - 1.0).abs() < 0.04, "{here} N s on 5 mm, {there} N s on 2.5 mm");
        // Without the dent a landing this small is rounded to the nearest node: four places, one blow, and a softer one than any of them.
        assert!(bare.iter().all(|v| v.to_bits() == bare[0].to_bits()) && dent.iter().all(|v| *v > 1.05 * bare[0]), "{bare:?} against {dent:?}");
        assert!(Rig::parse(&dented.replace("\tface\t-", "\tdeep\t-")).is_err());
        assert!(Rig::parse(&dented.replace("0.0015", "0")).unwrap().live(standard_gas()).is_err());
    }

    /// A heavy soft weight that falls on a gauge described with a light hard one moves it exactly as it would a gauge
    /// described with the heavy one: same film, chamber and sound, bit for bit. The light one's blow is another.
    #[test]
    fn a_second_kind_of_striker_lands_as_if_the_description_named_it() {
        let light = chamber_rig();
        let own = Rig::parse(&light).unwrap();
        let heavy = Rig {
            probe_mass: 3.0 * own.probe_mass,
            probe_contact: Law::Power { k: 2e5, alpha: 1.5, mu: 0.4 },
            probe_entry: Some(BluntEntry::new(1100.0, 0.004, 0.01).unwrap()),
            probe_face: 0.006,
            ..own.clone()
        };
        let heard = |live: &mut Live| {
            let mut out = vec![0.0f32; 2400];
            live.read_pressure(&mut out).unwrap();
            out.iter().map(|p| p.to_bits()).collect::<Vec<_>>()
        };
        let mut named = heavy.live(standard_gas()).unwrap();
        named.strike(0.02, 0.01, 1.0);
        let named = heard(&mut named);
        let mut given = own.live(standard_gas()).unwrap();
        let other = given.add_striker(Striker::from_numbers(&[heavy.probe_mass, 2e5, 1.5, 0.4, 0.006, 1100.0, 0.004, 0.01]).unwrap()).unwrap();
        assert!(Striker::from_numbers(&[0.01, 2e5, 1.5, 0.4, 0.006, 1100.0]).is_err() && Striker::from_numbers(&[0.01, 2e5, 1.5, f64::NAN, 0.006]).is_err());
        let aslant = |pitch: f64| Striker::from_numbers(&[0.01, 2e5, 1.5, 0.4, 0.006, 1100.0, 0.004, 0.01, pitch]);
        assert_eq!(aslant(0.2).unwrap().entry, Some(BluntEntry::new(1100.0, 0.004, 0.01).unwrap().pitched(0.2).unwrap()));
        assert!(aslant(1.0).is_err());
        let round = |along: f64| Striker::from_numbers(&[0.01, 2e5, 1.5, 0.4, 0.006, 1100.0, 0.004, 0.01, 0.2, along]);
        assert_eq!(round(0.03).unwrap().entry, Some(BluntEntry::new(1100.0, 0.004, 0.01).unwrap().curved(0.03, 0.2).unwrap()));
        assert!(round(0.0).is_err());
        given.strike_by(other, 0.02, 0.01, 1.0).unwrap();
        assert_eq!(heard(&mut given), named);
        let mut usual = own.live(standard_gas()).unwrap();
        usual.strike(0.02, 0.01, 1.0);
        assert_ne!(heard(&mut usual), named);
        // Both kinds may be on the film at once, and each keeps to its own slots.
        given.strike(0.02, 0.01, 1.0);
        given.strike_by(other, -0.02, 0.01, 1.0).unwrap();
        let mass = |k: usize| { let ins = given.instrument(); ins.bodies[ins.strikes[ins.strikes.len() - k].striker].mass[0] };
        assert_eq!((mass(2), mass(1)), (own.probe_mass, heavy.probe_mass));
        assert!(heard(&mut given).iter().all(|&b| f32::from_bits(b).is_finite()));
        assert!(given.strike_by(other + 1, 0.0, 0.0, 1.0).is_err());
        assert!(given.strike_by(other, 0.0, 0.0, 0.0).is_err());
        assert!(given.add_striker(Striker { mass: 0.0, contact: heavy.probe_contact, entry: None, patch_m: 0.0 }).is_err());
    }

    /// A film over the mouth of a short open duct. What sways and stands in the duct stiffens the film past what its own
    /// clock holds on some grids: there the vessel steps faster, and never slower than the film alone would.
    #[test]
    fn a_gas_column_too_stiff_for_the_films_clock_gets_a_faster_one() {
        let gas = standard_gas();
        let mut faster = 0;
        for tenths in (80..=112).step_by(4) {
            let duct = Vessel {
                radius: 0.105,
                depth: 0.15,
                far_end: FarEnd::Open,
                wall: Some(RevolvedWall::new(vec![(0.0, 0.0934), (0.15, 0.0765)]).unwrap()),
                film: Film { thickness: 6.1e-4, young: 4.9e9, poisson: 0.38, density: 1390.0, tension: 10_700.0 },
                grid: f64::from(tenths) * 1e-4,
                cavity_cutoff_hz: Some(5000.0),
                free_standing: true,
            };
            let mut coupled = duct.assemble(gas, None, true, 48_000.0).unwrap();
            let bare = Vessel { cavity_cutoff_hz: None, ..duct }.assemble(gas, None, true, 48_000.0).unwrap();
            assert!(coupled.instrument.stability().0 < 0.95, "grid {tenths}");
            assert_eq!(coupled.instrument.rate, 48_000.0 * coupled.substeps as f64);
            assert!(coupled.substeps >= bare.substeps, "grid {tenths}");
            faster += usize::from(coupled.substeps > bare.substeps);
        }
        assert!(faster > 0, "no grid of these needs the faster clock");
    }

    /// The wall layers' fit ends at a fifth of the clock. A slack film over a shallow tray holds 48 kHz; the tray's third
    /// standing wave, at 10.3 kHz, does not.
    #[test]
    fn a_wave_too_fast_for_the_fit_of_its_layers_gets_a_faster_clock() {
        let tray = Vessel { radius: 0.05, depth: 0.05, grid: 0.05 / 6.0, cavity_cutoff_hz: Some(12_000.0),
            film: Film { tension: 100.0, ..gauge(0.01).film }, ..gauge(0.01) };
        let bare = Vessel { cavity_cutoff_hz: None, ..tray.clone() }.assemble(standard_gas(), None, false, 48_000.0).unwrap();
        let whole = tray.assemble(standard_gas(), None, false, 48_000.0).unwrap();
        assert_eq!((bare.substeps, whole.substeps), (1, 2));
    }

    #[test]
    fn refuses_an_unresolved_or_nonphysical_vessel() {
        let gas = standard_gas();
        for bad in [
            Vessel { depth: 0.0, ..gauge(0.01) },
            Vessel { grid: 0.02 / 3.0, ..gauge(0.01) },
            Vessel { film: Film { tension: f64::NAN, ..gauge(0.01).film }, ..gauge(0.01) },
        ] {
            assert!(bad.assemble(gas, None, false, 48_000.0).is_err());
        }
    }
}
