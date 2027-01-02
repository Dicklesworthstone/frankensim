//! Plain-text description of a device, one record per line, SI units.
//!
//! ```text
//! substeps 4
//! headroom 1.10
//! gas breath 1.146 141855 1.65e-5 0.71 1.4      density bulk nu Pr gamma
//! duct lead breath breath                       name, gas at both ends
//! at 0 0.0084                                   position, radius
//! at 0.01 0.002
//! supply tract 0.012 2.0e-5 6e-7 1.2e-4 0.01    duct, inlet length and area,
//!                                               pocket, gate area and length
//! flaps width thickness hinge_x hinge_y q_open q_shut contact downstream_area
//!                                               and, for curved edges, their
//!                                               sag and its power
//! turbulence 1                                 seed; leave out for a silent jet
//! chain lead bell
//! divert loop 0.00583 0.0165 0.00236 0.0165     between the ducts of the chain:
//!                                               hole radius, stroke, lump at a
//!                                               face, bore through the piston
//! button 2.2 0.4 0.045 0.5                      on every piston: spring at rest,
//!                                               its rise, moving mass, drag
//! slide from to ratio travel mass drag           telescoping duct instead
//! grip x y projection angle hand a b c force tau wrist datum, reach per travel,
//!                                               angle, mass, rates, strength, lag
//! pinch gap force u v u v u v                  optional gap, preload and the
//!                                               three knuckle-to-pad reaches
//! outside room                                  gas around the open end
//! intake seed length throat a0 a1 ...            length in m, throat and
//!                                               nodal areas in m²
//! wall frequency loss mass a0 a1 a2 ...         swept area at even stations
//!                                               along the last duct
//! ```

use crate::duct::GasMedium;
use crate::duct::finite_line::{LineSpec, WallMode};
use crate::duct::flap_valve::FlapSpec;
use crate::{Button, Device, Diverter, Grip, Slide, Supply, body::Pinch};

/// A parsed description.
pub struct Description;

impl Description {
    /// Read a device.
    ///
    /// # Errors
    /// Names the first line that cannot be read.
    pub fn parse(text: &str) -> Result<Device, String> {
        let mut gases: Vec<(String, GasMedium)> = Vec::new();
        let mut ducts: Vec<(String, LineSpec)> = Vec::new();
        let (mut substeps, mut headroom) = (4usize, 1.1);
        let mut turbulence_seed = None;
        let mut supply = None;
        let mut flaps = None;
        let mut chain: Vec<String> = Vec::new();
        let mut diverters: Vec<Diverter> = Vec::new();
        let mut button = None;
        let mut slide = None;
        let mut grip = None;
        #[cfg(feature = "intake")]
        let mut intake = None;
        let mut exterior = None;
        let mut walls = Vec::new();
        for (row, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("");
            let words: Vec<&str> = line.split_whitespace().collect();
            let Some((&kind, rest)) = words.split_first() else {
                continue;
            };
            let bad = |why: &str| format!("line {}: {why}", row + 1);
            let numbers = |from: usize| -> Result<Vec<f64>, String> {
                rest.get(from..)
                    .unwrap_or(&[])
                    .iter()
                    .map(|w| {
                        w.parse::<f64>()
                            .ok()
                            .filter(|x| x.is_finite())
                            .ok_or_else(|| bad("not a number"))
                    })
                    .collect()
            };
            let gas = |name: Option<&&str>, gases: &[(String, GasMedium)]| {
                name.and_then(|n| gases.iter().find(|g| g.0 == **n))
                    .map(|g| g.1)
                    .ok_or_else(|| bad("unknown gas"))
            };
            let duct = |name: Option<&&str>, ducts: &[(String, LineSpec)]| {
                name.and_then(|n| ducts.iter().find(|d| d.0 == **n))
                    .map(|d| d.1.clone())
                    .ok_or_else(|| bad("unknown duct"))
            };
            match kind {
                "substeps" => substeps = numbers(0)?.first().map_or(4, |&x| x as usize),
                "headroom" => {
                    headroom = *numbers(0)?.first().ok_or_else(|| bad("missing number"))?
                }
                "turbulence" => {
                    let seed = rest.first().and_then(|w| w.parse::<u64>().ok());
                    turbulence_seed = Some(seed.ok_or_else(|| bad("a seed is a whole number"))?);
                }
                "gas" => {
                    let v = numbers(1)?;
                    let [density, bulk_modulus, kinematic_viscosity, prandtl, gamma] = v[..] else {
                        return Err(bad("a gas has five numbers"));
                    };
                    gases.push((
                        rest[0].into(),
                        GasMedium {
                            density,
                            bulk_modulus,
                            kinematic_viscosity,
                            prandtl,
                            gamma,
                        },
                    ));
                }
                "duct" => {
                    let name = *rest.first().ok_or_else(|| bad("missing name"))?;
                    let ends = [gas(rest.get(1), &gases)?, gas(rest.get(2), &gases)?];
                    ducts.push((
                        name.into(),
                        LineSpec {
                            stations_m: Vec::new(),
                            gas: ends,
                        },
                    ));
                }
                "at" => {
                    let v = numbers(0)?;
                    let ([x, r], Some(d)) = (&v[..], ducts.last_mut()) else {
                        return Err(bad("a station needs a duct, a position and a radius"));
                    };
                    d.1.stations_m.push([*x, *r]);
                }
                "supply" => {
                    let v = numbers(1)?;
                    let [
                        inlet_length_m,
                        inlet_area_m2,
                        pocket_m3,
                        gate_area_m2,
                        gate_length_m,
                    ] = v[..]
                    else {
                        return Err(bad("a supply has five numbers"));
                    };
                    supply = Some(Supply {
                        passage: duct(rest.first(), &ducts)?,
                        inlet_length_m,
                        inlet_area_m2,
                        pocket_m3,
                        gate_area_m2,
                        gate_length_m,
                    });
                }
                "flaps" => {
                    let mut v = numbers(0)?;
                    if v.len() == 8 {
                        v.extend([0.0, 2.0]);
                    }
                    let [
                        width_m,
                        thickness_m,
                        hx,
                        hy,
                        quality_open,
                        quality_shut,
                        contact_stiffness,
                        downstream_area_m2,
                        edge_sag_m,
                        edge_power,
                    ] = v[..]
                    else {
                        return Err(bad("flaps have eight numbers, or ten with curved edges"));
                    };
                    flaps = Some(FlapSpec {
                        width_m,
                        thickness_m,
                        hinge_m: [hx, hy],
                        quality_open,
                        quality_shut,
                        contact_stiffness,
                        downstream_area_m2,
                        edge_sag_m,
                        edge_power,
                    });
                }
                "chain" => chain = rest.iter().map(|w| (*w).into()).collect(),
                "divert" => {
                    let v = numbers(1)?;
                    let [hole_radius_m, stroke_m, passage_m, bore_m] = v[..] else {
                        return Err(bad("a diverter has four numbers"));
                    };
                    diverters.push(Diverter {
                        name: rest[0].into(),
                        loop_line: duct(rest.first(), &ducts)?,
                        hole_radius_m,
                        stroke_m,
                        passage_m,
                        bore_m,
                    });
                }
                "button" => {
                    let v = numbers(0)?;
                    let [preload_n, rise_fraction, mass_kg, drag_n_s_m] = v[..] else {
                        return Err(bad("a button has four numbers"));
                    };
                    button = Some(Button {
                        preload_n,
                        rise_fraction,
                        mass_kg,
                        drag_n_s_m,
                    });
                }
                "slide" => {
                    if slide.is_some() {
                        return Err(bad("only one slide can lengthen the duct"));
                    }
                    let v = numbers(0)?;
                    let [a, b, ratio, stroke_m, mass_kg, drag_n_s_m] = v[..] else {
                        return Err(bad("a slide has six numbers"));
                    };
                    slide = Some(Slide {
                        span_m: [a, b],
                        ratio,
                        stroke_m,
                        mass_kg,
                        drag_n_s_m,
                    });
                }
                "grip" => {
                    if grip.is_some() {
                        return Err(bad("only one grip can drive the slide"));
                    }
                    let v = numbers(0)?;
                    let [
                        x,
                        y,
                        projection,
                        angle,
                        hand_kg,
                        a,
                        b,
                        c,
                        force_n,
                        response_s,
                    ] = v[..]
                    else {
                        return Err(bad("a grip has ten numbers"));
                    };
                    grip = Some(Grip {
                        pinch: None,
                        wrist_m: [x, y],
                        projection,
                        angle,
                        hand_kg,
                        rates: [a, b, c],
                        force_n,
                        response_s,
                    });
                }
                "pinch" => {
                    let g = grip.as_mut().ok_or_else(|| bad("expected a grip first"))?;
                    let v = numbers(0)?;
                    let [gap_m, squeeze_n, a, b, c, d, e, f] = v[..] else {
                        return Err(bad("a pinch has eight numbers"));
                    };
                    if g.pinch.is_some() || v.iter().any(|&x| x <= 0.) {
                        return Err(bad("expected one pinch with positive dimensions and load"));
                    }
                    g.pinch = Some(Pinch {
                        gap_m,
                        squeeze_n,
                        reaches_m: [[a, b], [c, d], [e, f]],
                    });
                }
                "outside" => exterior = Some(gas(rest.first(), &gases)?),
                #[cfg(feature = "intake")]
                "intake" => {
                    let seed = rest
                        .first()
                        .and_then(|s| s.parse::<u64>().ok())
                        .ok_or_else(|| bad("expected an intake seed"))?;
                    let data = numbers(1)?;
                    if intake.is_some() || data.len() < 4 || data.iter().any(|&x| x <= 0.) {
                        return Err(bad(
                            "expected one intake with length, throat and nodal areas",
                        ));
                    }
                    intake = Some(crate::intake::Profile {
                        seed,
                        length_m: data[0],
                        throat_m2: data[1],
                        areas_m2: data[2..].to_vec(),
                    });
                }
                "wall" => {
                    let v = numbers(0)?;
                    if v.len() < 5 {
                        return Err(bad("a wall mode needs a shape"));
                    }
                    walls.push(WallMode {
                        frequency_hz: v[0],
                        loss: v[1],
                        mass_kg: v[2],
                        swept_m2: v[3..].iter().copied().enumerate().collect(),
                    });
                }
                _ => return Err(bad("unknown record")),
            }
        }
        let chain = chain
            .iter()
            .map(|n| {
                ducts
                    .iter()
                    .find(|d| &d.0 == n)
                    .map(|d| d.1.clone())
                    .ok_or_else(|| format!("unknown duct {n} in the chain"))
            })
            .collect::<Result<_, _>>()?;
        if grip.is_some() && slide.is_none() {
            return Err("a grip needs a slide".to_owned());
        }
        Ok(Device {
            #[cfg(feature = "intake")]
            intake,
            substeps,
            headroom,
            supply: supply.ok_or("no supply")?,
            flaps: flaps.ok_or("no flaps")?,
            turbulence_seed,
            chain,
            diverters,
            button,
            slide,
            grip,
            exterior: exterior.ok_or("no outside gas")?,
            walls,
        })
    }
}
