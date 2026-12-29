//! A flat slab between two temperatures: how much heat passes through it.

use std::path::Path;

use super::heatsink::{BELOW, known, odd, positive, split};
use super::material::{self, Choice};
use super::measure::Kind;
use super::picture::{self, Does, Triangle};
use super::{Assumed, By, Effect, Expanded, Face, Line, Lines, Refused, Unit, celsius};

const TAKES: &str = "material, with, size, warm, cold and keep";
/// How far a face may be from the temperature the file gives it [K].
const FACE_K: f64 = 0.1;
/// The smallest error of the slab's model that is claimed, as a share of the heat.
const LEAST_MODEL_ERROR: f64 = 1e-3;
/// Into how many equal steps the span between the two temperatures is split to follow the card's curve.
const STEPS: u32 = 128;
/// Resistance of the air at both sides of an upright wall, inside and outside together [m2 K/W].
const AIR_M2_K_W: f64 = 0.13 + 0.04;

/// What the full file states, in SI units.
struct Slab {
    /// Width, length and thickness.
    size: [f64; 3],
    warm: f64,
    cold: f64,
    limit: f64,
    card: Choice,
    middle: Middle,
}

/// A representative conductivity used to size the short file's assumptions.
/// The assembly integrates the actual card between the two face temperatures.
struct Middle {
    /// The temperature at which the card has it [K].
    kelvin: f64,
    /// [W/(m K)].
    conductivity: f64,
    /// How far it is from that mean, as a share of it. `None` when the card does not reach the two faces.
    error: Option<f64>,
}

impl Middle {
    /// Of a card chosen at the mean of the two temperatures. That one is kept where the curve is straight enough.
    fn of(card: &Choice, cold: f64, warm: f64) -> Self {
        let kelvin = f64::midpoint(warm, cold);
        let kept = |error| Self {
            kelvin,
            conductivity: card.conductivity.0,
            error,
        };
        // The sheet already reports a mean over its measurement span.
        // Never average those means as if they were local conductivity.
        if matches!(card.axis.as_str(), "mean-temperature" | "mean_temperature") {
            let inside = cold >= card.covers.0 && warm <= card.covers.1;
            return kept(inside.then_some(0.0));
        }
        let at: Vec<f64> = (0..=STEPS)
            .map(|step| {
                let share = f64::from(step) / f64::from(STEPS);
                cold * (1.0 - share) + warm * share
            })
            .collect();
        let Some(along) = card.along(&at) else {
            return kept(None);
        };
        let mean = along
            .windows(2)
            .map(|pair| f64::midpoint(pair[0], pair[1]))
            .sum::<f64>()
            / f64::from(STEPS);
        let off = |conductivity: f64| (conductivity / mean - 1.0).abs();
        if off(card.conductivity.0) <= LEAST_MODEL_ERROR {
            return kept(Some(off(card.conductivity.0)));
        }
        // Where the curve passes through its own mean; of several places the one nearest to the middle.
        at.windows(2)
            .zip(along.windows(2))
            .filter(|(_, k)| (k[0] - mean) * (k[1] - mean) <= 0.0)
            .map(|(t, k)| {
                let rise = k[1] - k[0];
                if rise.abs() > 0.0 {
                    t[0] + (mean - k[0]) / rise * (t[1] - t[0])
                } else {
                    t[0]
                }
            })
            .min_by(|a, b| (a - kelvin).abs().total_cmp(&(b - kelvin).abs()))
            .and_then(|kelvin| {
                let conductivity = card.along(&[kelvin])?.pop()?;
                Some(Self {
                    kelvin,
                    conductivity,
                    error: Some(off(conductivity)),
                })
            })
            .unwrap_or_else(|| kept(Some(off(card.conductivity.0))))
    }
}

impl Slab {
    fn mean(&self) -> f64 {
        f64::midpoint(self.warm, self.cold)
    }

    fn face_area(&self) -> f64 {
        self.size[0] * self.size[1]
    }

    /// Heat [W] when the slab conducts `k` everywhere. The solver computes the answer; this sizes what is assumed.
    fn heat(&self, k: f64) -> f64 {
        k * self.face_area() / self.size[2] * (self.warm - self.cold)
    }
}

/// Read the lines of a slab and write the full file.
pub(super) fn expand(file: &Path, text: &str, mut lines: Lines) -> Result<Expanded, Refused> {
    const SIZE: &str = "600 x 400 x 20 mm";
    let line = lines.need("size", "how large it is", SIZE)?;
    let sizes = split(&line)?;
    known(&line, &sizes, &[], SIZE)?;
    let [size] = sizes.as_slice() else {
        return Err(line.refused(
            "a slab takes three sizes",
            format!("write `size {SIZE}`: width x length x thickness"),
        ));
    };
    let size = size
        .dimensions::<3>()
        .ok_or_else(|| odd(&line, size, SIZE))?;
    for value in size {
        positive(&line, value, "every size of the slab")?;
    }
    if size[2] > size[0].min(size[1]) {
        return Err(line.refused(
            "it is thicker than it is wide, and heat through its edges is not counted",
            format!("write `size {SIZE}`: the thickness, along which the heat flows, comes last"),
        ));
    }
    let warm_line = lines.need("warm", "how warm its warm side is", "34 C")?;
    let warm = temperature(&warm_line)?;
    let cold_line = lines.need("cold", "how cold its cold side is", "14 C")?;
    let cold = temperature(&cold_line)?;
    if warm <= cold {
        return Err(cold_line.refused(
            format!(
                "the cold side is at {}, and the warm side, on line {}, at {}",
                celsius(cold),
                warm_line.number,
                celsius(warm)
            ),
            "give the warm side the higher temperature",
        ));
    }
    let limit = limit_of(&lines.need("keep", "how much heat may pass", "heat below 3.35 W")?)?;
    let named = lines.need("material", "what it is made of", "expanded polystyrene")?;
    let stated = material::conditions(&mut lines)?;
    let mean = f64::midpoint(warm, cold);
    // A supplied constant applies throughout the stated uncertainty.
    // A published curve must cover the nominal faces. The usual corner
    // sweeps record missing data when a tolerance reaches beyond it.
    let span = ((cold - FACE_K).max(f64::MIN_POSITIVE), warm + FACE_K);
    let card = match material::own(&named, span, &stated)? {
        Some(own) => own,
        None => {
            let card = material::find(&named, &named.rest, file, (mean, mean), &stated)?;
            if matches!(card.axis.as_str(), "temperature" | "T") && card.covers.0 < card.covers.1 {
                material::find(&named, &named.rest, file, (cold, warm), &stated)?;
            }
            card
        }
    };
    lines.end(TAKES)?;

    let slab = Slab {
        size,
        warm,
        cold,
        limit,
        middle: Middle::of(&card, cold, warm),
        card,
    };
    let title = file
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let faces = faces_of(&slab);
    let list: Vec<(Does, String)> = faces
        .iter()
        .map(|(does, face)| (*does, super::face_line(face)))
        .collect();
    Ok(Expanded {
        kind: "slab",
        by: By::Assembly {
            thick: size[2],
            width: size[0].min(size[1]),
        },
        files: vec![
            (format!("{title}.fsim"), full_text(&slab, text).into_bytes()),
            (slab.card.file.clone(), slab.card.bytes.clone()),
            (
                "faces.svg".to_owned(),
                picture::draw(&title, &triangles(slab.size), &list).into_bytes(),
            ),
        ],
        faces: faces.into_iter().map(|(_, face)| face).collect(),
        assumed: assumptions(&slab, &stated),
        quick: None,
        most: None,
    })
}

/// `warm side 34 C`
fn temperature(line: &Line) -> Result<f64, Refused> {
    let parts = split(line)?;
    let [phrase] = parts.as_slice() else {
        return Err(line.refused(
            "one temperature is wanted here",
            format!("write for example `{} 20 C`", line.key),
        ));
    };
    if phrase.says("air") {
        return Err(line.refused(
            "this is the temperature of the board itself, not of the air beside it",
            format!(
                "write the temperature of the surface, for example `{} side 20 C`",
                line.key
            ),
        ));
    }
    known(line, &parts, &["side", "surface", "face"], "side 20 C")?;
    let kelvin = phrase
        .one(Kind::Temperature)
        .ok_or_else(|| odd(line, phrase, "20 C"))?
        .si();
    positive(line, kelvin, "a temperature in kelvin")
}

/// `keep heat below 3.35 W`
fn limit_of(line: &Line) -> Result<f64, Refused> {
    const WRITE: &str = "heat below 3.35 W";
    let parts = split(line)?;
    match parts.as_slice() {
        [phrase] if !phrase.says("above") => {
            let words = [BELOW, &["heat", "loss", "flow"]].concat();
            known(line, &parts, &words, WRITE)?;
            let watts = phrase
                .one(Kind::Power)
                .ok_or_else(|| odd(line, phrase, WRITE))?;
            positive(line, watts.si(), "the heat that may pass")
        }
        _ => Err(line.refused(
            format!(
                "cannot use `{}`: only a limit from above on heat can be kept",
                line.rest
            ),
            format!("write for example `keep {WRITE}`"),
        )),
    }
}

/// Permitted deviation of a length by ISO 2768-1, class m, and 0.1 % beyond the last size it lists [m].
fn tolerance(metres: f64) -> f64 {
    const ROWS: [(f64, f64); 7] = [
        (6.0, 0.1),
        (30.0, 0.2),
        (120.0, 0.3),
        (400.0, 0.5),
        (1000.0, 0.8),
        (2000.0, 1.2),
        (4000.0, 2.0),
    ];
    let mm = metres * 1e3;
    let listed = ROWS.iter().find(|(up_to, _)| mm <= *up_to);
    // A slab thinner than a millimetre is not machined to 0.1 mm: a tenth of it at most.
    listed
        .map_or(mm * 1e-3, |(_, off)| off.min(mm * 0.1))
        .max(1e-6)
        * 1e-3
}

/// The assembly: one slab, a temperature on each side, and the heat through it.
fn full_text(slab: &Slab, text: &str) -> String {
    let quote = |text: &str| format!("\"{}\"", text.replace('\\', "\\\\").replace('"', "\\\""));
    let [width, length, thick] = slab.size;
    let axis = &slab.card.axis;
    let conditions = fs_project::conditions_row(&slab.card.conditions);
    let conditions = conditions.trim_start_matches('(').trim_end_matches(')');
    let heat = slab.heat(slab.middle.conductivity);
    // Left out where the card does not reach both sides: nobody knows the error then, and the run says so.
    let model = slab.middle.error.map_or_else(String::new, |share| {
        format!(
            "  (envelope model-form :probe \"heat\" :half-width {:?}W \
             :source \"assumed allowance for the one-dimensional model of the slab\")\n",
            heat * share.max(LEAST_MODEL_ERROR)
        )
    });
    let sizes: String = [("lx", thick), ("ly", width), ("lz", length)]
        .iter()
        .map(|(axis, size)| {
            format!(
                "  (envelope geometry :part \"slab\" :axis {axis} :half-width {:?}m :source \"ISO 2768-m; no drawing was read\")\n",
                tolerance(*size)
            )
        })
        .collect();
    let sides: String = ["warm_side", "cold_side"]
        .iter()
        .map(|side| {
            format!(
                "  (envelope boundary-conditions :target \"{side}\" :half-width {FACE_K:?}K :source \"assumed by the short form\")\n"
            )
        })
        .collect();
    let (mean, at) = (slab.mean(), slab.middle.kelvin);
    let (warm, cold, limit) = (slab.warm, slab.cold, slab.limit);
    let card = &slab.card.card;
    let state = quote(&format!(
        "short file with BLAKE3 hash {}, card {}",
        fs_blake3::hash_bytes(text.as_bytes()).to_hex(),
        slab.card.state
    ));
    format!(
        "; {state}\n(assembly \"slab\"\n  (version 1) (units \"SI\") (seed 0x7)\n  \
         (versions (constellation \"not pinned\") (workspace \"short-form\"))\n  \
         (budget (wall 60s) (mem 64MiB))\n  \
         (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))\n  (reference-state assembled)\n  \
         (environment :ambient-temp {mean:?}K :ambient-pressure 101325Pa)\n  \
         (time-plan :horizon 1s :dt 0.01s :sample-rate 100Hz)\n  \
         (part \"slab\" :kind solid :geometry (box {thick:?}m {width:?}m {length:?}m) :material \"{card}\"\n    \
         :query-at ({axis} {at:?}K {conditions})\n    :physics (thermal) :fidelity (one-d-field 1))\n  \
         (source \"warm_side\" :part \"slab\" :port \"a\" :history (constant {warm:?}K))\n  \
         (source \"cold_side\" :part \"slab\" :port \"b\" :history (constant {cold:?}K))\n  \
         (probe \"heat\" :kind field-quantity :target \"slab\" :quantity \"heat_rate\" :dims (2 1 -3 0 0 0) :sample-rate 1Hz)\n\
         {sizes}{sides}  \
         (envelope measurement :probe \"heat\" :half-width 0W :source \"computed; no instrument reads it\")\n\
         {model}  \
         (requirement \"heat_limit\" :probe \"heat\" :stat final :relation at-most :limit {limit:?}W)\n)\n"
    )
}

/// The slab's faces; the heat enters at the bottom of the picture and leaves at the top.
fn faces_of(slab: &Slab) -> [(Does, Face); 3] {
    let [width, length, thick] = slab.size;
    let face = |name: &str, area_m2: f64, says: String| Face {
        name: name.to_owned(),
        area_m2,
        says,
    };
    let area = slab.face_area();
    [
        (
            Does::Heated,
            face("warm side", area, format!("held at {}", celsius(slab.warm))),
        ),
        (
            Does::Cooled,
            face("cold side", area, format!("held at {}", celsius(slab.cold))),
        ),
        (
            Does::Insulated,
            face(
                "edges",
                2.0 * thick * (width + length),
                "no heat passes".to_owned(),
            ),
        ),
    ]
}

/// The twelve triangles of the slab, lying on its warm side, corners counterclockwise from outside.
pub(super) fn triangles([x, y, z]: [f64; 3]) -> Vec<(Triangle, Does)> {
    let corner = |at: usize| {
        [
            if at & 1 == 0 { 0.0 } else { x },
            if at & 2 == 0 { 0.0 } else { y },
            if at & 4 == 0 { 0.0 } else { z },
        ]
    };
    let sides = [
        ([0, 2, 3, 1], Does::Heated),
        ([4, 5, 7, 6], Does::Cooled),
        ([0, 1, 5, 4], Does::Insulated),
        ([1, 3, 7, 5], Does::Insulated),
        ([3, 2, 6, 7], Does::Insulated),
        ([2, 0, 4, 6], Does::Insulated),
    ];
    sides
        .iter()
        .flat_map(|([a, b, c, d], does)| {
            [[a, b, c], [a, c, d]].map(|at| (at.map(|at| corner(*at)), *does))
        })
        .collect()
}

fn assumptions(slab: &Slab, stated: &material::Stated) -> Vec<Assumed> {
    let card = &slab.card;
    let Middle {
        kelvin,
        conductivity: k,
        error,
    } = slab.middle;
    let [width, length, thick] = slab.size;
    let at_the_mean = (kelvin - slab.mean()).abs() <= 0.0;
    let tolerance_of_card = card.may_be_off().map_or_else(String::new, |(share, why)| {
        format!(
            "; {why}; {:.1} % of the heat is {}",
            share * 100.0,
            Unit::Watt.value(share * slab.heat(k))
        )
    });
    let mut assumed = vec![Assumed {
        what: "conductivity of the slab",
        value: format!("{} at {k:.4} W/(m K), at {}", card.state, celsius(kelvin)),
        source: format!(
            "{}, {}{tolerance_of_card}",
            card.file,
            if at_the_mean {
                "at the mean of the two sides"
            } else {
                "where it has its mean between the two sides"
            }
        ),
        write: if card.given {
            "another number or share: `material brick, 0.72 W/(m K), 5 %`"
        } else {
            "another name on the `material` line, or another card in this folder"
        },
        effect: card
            .may_be_off()
            .map_or(Effect::Budget("parameters"), |(share, _)| {
                Effect::Taken("parameters", share * slab.heat(k))
            }),
    }];
    assumed.extend(material::taken_conditions(card, stated));
    assumed.push(Assumed {
        what: "how the conductivity changes along the slab",
        value: if card.given {
            "not at all: your one number holds at every temperature, and its share has to cover the rest"
        } else if matches!(card.axis.as_str(), "mean-temperature" | "mean_temperature") {
            "the card gives the effective conductivity at the mean of the two face temperatures"
        } else if error.is_some() {
            "the solver integrates the card's conductivity between the two faces"
        } else {
            "not followed; its value at the mean temperature is used"
        }
        .to_owned(),
        source: error.filter(|_| !card.given).map_or_else(
            || {
                if card.given {
                    return "the short file".to_owned();
                }
                format!(
                    "{} does not reach both sides ({} to {} only)",
                    card.file,
                    celsius(card.covers.0),
                    celsius(card.covers.1)
                )
            },
            |share| {
                format!(
                    "the card's own values between the two sides, met within {:.2} %",
                    share.max(LEAST_MODEL_ERROR) * 100.0
                )
            },
        ),
        write: "nothing in the short form",
        effect: Effect::Budget("model-form"),
    });
    let measured = card
        .conditions
        .iter()
        .find(|(name, _)| name == "temperature-difference");
    let own = slab.warm - slab.cold;
    if let Some((_, across)) =
        measured.filter(|(_, across)| (across.value - own).abs() > 0.05 * own)
    {
        assumed.push(Assumed {
            what: "the card's own temperature difference",
            value: format!("its conductivity holds for your {own:.1} C as well"),
            source: format!(
                "{} was measured with {:.1} C between the two faces",
                card.file, across.value
            ),
            write: "a card measured with your difference",
            effect: Effect::Said("nothing here can say what it is worth".to_owned()),
        });
    }
    assumed.push(Assumed {
        what: "the size of the slab",
        value: format!(
            "within {:.2} mm in thickness, {:.1} and {:.1} mm in width and length",
            tolerance(thick) * 1e3,
            tolerance(width) * 1e3,
            tolerance(length) * 1e3
        ),
        source: "ISO 2768-m; no drawing was read".to_owned(),
        write: "the `envelope geometry` lines of the full file",
        effect: Effect::Budget("geometry"),
    });
    assumed.push(Assumed {
        what: "the temperatures of the two sides",
        value: format!("within {FACE_K} C of what the file says"),
        source: "an assumption of the short form".to_owned(),
        write: "the `envelope boundary-conditions` lines of the full file",
        effect: Effect::Budget("boundary-conditions"),
    });
    let bare = slab.heat(k);
    let films = bare / (1.0 + AIR_M2_K_W * k / thick);
    assumed.push(Assumed {
        what: "the air at the two sides",
        value: "none: the temperatures are those of the slab's own faces".to_owned(),
        source: "the file names the sides and not the rooms".to_owned(),
        write: "the temperatures of the faces, if yours are those of the air",
        effect: Effect::Said(format!(
            "if they are air temperatures, at an upright wall, about {} pass and not {}",
            Unit::Watt.value(films),
            Unit::Watt.value(bare)
        )),
    });
    assumed.push(Assumed {
        what: "the edges",
        value: "no heat passes there".to_owned(),
        source: "the simplest reading; no line says otherwise".to_owned(),
        write: "nothing in the short form",
        effect: Effect::Said(format!(
            "the edges are {:.0} % of the area of one side",
            200.0 * thick * (width + length) / slab.face_area()
        )),
    });
    assumed.push(Assumed {
        what: "time",
        value: "both sides have been at their temperatures until nothing changes any more"
            .to_owned(),
        source: "the lines give no times".to_owned(),
        write: "nothing in the short form",
        effect: Effect::Said(
            "while the slab still warms up, more heat enters it than leaves".to_owned(),
        ),
    });
    assumed
}

#[cfg(test)]
mod tests {
    use super::super::read;
    use super::*;

    /// `examples/assemblies/srm1453_slab.fsim` as a person would write it.
    const SHIPPED: &str = "slab
  material  eps nist srm1453
  with      bulk-density 41 kg/m3
  size      250 x 250 x 13.43 mm
  warm side 34 C
  cold side 14 C
  keep      heat below 3.35 W
";

    fn text_of(full: &Expanded) -> &str {
        std::str::from_utf8(&full.files[0].1).unwrap()
    }

    fn slab(text: &str) -> Result<Expanded, Refused> {
        read(Path::new("/nowhere/slab.txt"), text)
    }

    #[test]
    fn the_shipped_slab_is_written_with_its_own_numbers() {
        let full = slab(SHIPPED).unwrap();
        let text = text_of(&full);
        for says in [
            "(box 0.01343m 0.25m 0.25m)",
            "mean-temperature 297.15K",
            "bulk-density 41.0kg",
            "temperature-difference 20.0K",
            "(constant 307.15K)",
            "(constant 287.15K)",
            ":limit 3.35W",
        ] {
            assert!(text.contains(says), "no `{says}` in {text}");
        }
        // The heat of the shipped example, from the card's own conductivity.
        let card = material::find(
            &Line {
                number: 1,
                key: "material".to_owned(),
                rest: String::new(),
            },
            "eps srm1453",
            Path::new("/nowhere/slab.txt"),
            (297.15, 297.15),
            &vec![(
                "bulk-density".to_owned(),
                fs_qty::parse::parse_qty("41 kg/m^3").unwrap(),
            )],
        )
        .unwrap();
        let slab = Slab {
            size: [0.25, 0.25, 0.013_43],
            warm: 307.15,
            cold: 287.15,
            limit: 3.35,
            middle: Middle::of(&card, 287.15, 307.15),
            card,
        };
        let heat = slab.heat(slab.middle.conductivity);
        assert!((heat - 3.122_100_707_371_556).abs() < 1e-12, "{heat:?}");
        // The card is linear in the mean temperature, so the mean over the slab is the value at the mean.
        assert!(slab.middle.error.unwrap() < 1e-12);
    }

    #[test]
    fn what_the_file_leaves_open_is_listed_and_what_it_says_is_not() {
        let full = slab(SHIPPED).unwrap();
        let of = |what: &str| full.assumed.iter().find(|a| a.what == what).unwrap();
        let card = of("what the card holds for");
        assert!(
            card.value.contains("temperature-difference = 20.0K"),
            "{}",
            card.value
        );
        assert!(!card.value.contains("bulk-density"), "{}", card.value);
        assert!(
            of("the size of the slab")
                .value
                .starts_with("within 0.20 mm in thickness")
        );
        assert_eq!(
            of("the size of the slab").effect,
            Effect::Budget("geometry")
        );
        let Effect::Said(air) = &of("the air at the two sides").effect else {
            panic!("the air is worth something that can be said")
        };
        // 0.0335 W/(m K) over 13.43 mm resist 0.40 m2 K/W; the air adds 0.17, so 30 % less heat passes.
        assert!(air.contains("about 2.19 W pass and not 3.12 W"), "{air}");
    }

    #[test]
    fn a_conductivity_of_the_reader_s_own_is_taken_at_every_temperature() {
        let wall = |material: &str| {
            slab(&format!(
                "slab\n material {material}\n size 1000 x 1000 x 100 mm\n warm side 20 C\n \
                 cold side 0 C\n keep heat below 200 W\n"
            ))
            .unwrap()
        };
        let full = wall("brick, 0.72 W/(m K), 5 %");
        let of = |what: &str| full.assumed.iter().find(|a| a.what == what).unwrap();
        // 0.72 W/(m K) over 100 mm, 1 m2 and 20 K are 144 W; 5 % of them are 7.2 W.
        let brick = of("conductivity of the slab");
        let Effect::Taken("parameters", worth) = brick.effect else {
            panic!("{:?}", brick.effect)
        };
        assert!((worth - 7.2).abs() < 1e-9, "{worth}");
        assert!(
            brick.source.contains("stated in the short file"),
            "{}",
            brick.source
        );
        let curve = of("how the conductivity changes along the slab");
        assert!(curve.value.starts_with("not at all"), "{}", curve.value);
        assert_eq!(curve.source, "the short file");
        let text = text_of(&full);
        assert!(text.contains(":query-at (T 283.15K )"), "{text}");
        // Every case used to measure the face uncertainty must stay on the emitted card.
        let pack = fs_matdb::NormalizedMaterialCardPack::from_bytes(&full.files[1].1).unwrap();
        let claims = pack.card().claims();
        let conductivity = claims.claims_for(fs_project::THERMAL_CONDUCTIVITY_PROPERTY)[0].1;
        assert_eq!(
            conductivity.validity.bound("T"),
            Some((273.15 - FACE_K, 293.15 + FACE_K))
        );
        assert!(text.contains("(envelope model-form"), "{text}");
        assert_eq!(full.files[1].0, "stated-brick.fsmcdpk");
        // Without a share the short form assumes one, and says whose it is.
        let bare = wall("0.72 W/(m K)");
        let bare = &bare.assumed[0];
        assert!(
            bare.source.contains("assumption of the short form"),
            "{}",
            bare.source
        );
    }

    #[test]
    fn a_card_that_does_not_reach_both_sides_leaves_the_model_error_open() {
        let wide = SHIPPED
            .replace("34 C", "50 C")
            .replace("cold side 14 C", "cold side 0 C");
        let full = slab(&wide).unwrap();
        assert!(!text_of(&full).contains("model-form"), "{}", text_of(&full));
        assert!(text_of(&slab(SHIPPED).unwrap()).contains("(envelope model-form"));
        let of =
            |full: &Expanded, what: &str| full.assumed.iter().find(|a| a.what == what).cloned();
        let curve = of(&full, "how the conductivity changes along the slab").unwrap();
        assert!(
            curve
                .source
                .contains("does not reach both sides (7.9 C to 39.9 C only)"),
            "{}",
            curve.source
        );
        // 20 C between the faces when it was measured, 50 C here.
        let difference = of(&full, "the card's own temperature difference").unwrap();
        assert!(
            difference.source.contains("measured with 20.0 C"),
            "{}",
            difference.source
        );
        assert!(
            of(
                &slab(SHIPPED).unwrap(),
                "the card's own temperature difference"
            )
            .is_none()
        );
    }

    #[test]
    fn a_choice_the_card_leaves_open_is_asked_for_with_its_range() {
        let silent = SHIPPED.replace("  with      bulk-density 41 kg/m3\n", "");
        let asked = slab(&silent).unwrap_err();
        assert!(
            asked.what.contains("bulk-density from 37"),
            "{}",
            asked.what
        );
        assert!(asked.fix.contains("with bulk-density"), "{}", asked.fix);
        let far = slab(&SHIPPED.replace("41 kg/m3", "90 kg/m3")).unwrap_err();
        assert!(far.what.contains("bulk-density from 37"), "{}", far.what);
        let unknown =
            slab(&SHIPPED.replace("bulk-density 41 kg/m3", "bulk-density 41 kg/m3, colour 1"))
                .unwrap_err();
        assert!(unknown.what.contains("colour"), "{}", unknown.what);
        let unread = slab(&SHIPPED.replace("41 kg/m3", "41 stone")).unwrap_err();
        assert_eq!(unread.line, Some(3), "{}", unread.what);
    }

    #[test]
    fn a_slab_the_wrong_way_round_is_refused_at_its_line() {
        for (from, to, line, says) in [
            ("34 C", "10 C", 6, "the warm side, on line 5, at 10.0 C"),
            ("13.43 mm", "400 mm", 4, "thicker than it is wide"),
            (
                "heat below 3.35 W",
                "heat above 3 W",
                7,
                "only a limit from above",
            ),
            ("250 x 250 x 13.43 mm", "250 x 13.43 mm", 4, "cannot read"),
            ("34 C", "34 C air", 5, "not of the air"),
            ("250 x 250", "two of 250 x 250", 4, "`two`"),
            ("heat below", "temperature below", 7, "`temperature`"),
            ("34 C", "80 C", 2, "covers 7.9 C to 39.9 C"),
        ] {
            let refused = slab(&SHIPPED.replacen(from, to, 1)).unwrap_err();
            assert!(refused.what.contains(says), "{}", refused.what);
            assert_eq!(refused.line, Some(line), "{}", refused.what);
        }
        for (key, line) in [
            ("size", "size "),
            ("warm", "warm "),
            ("cold", "cold "),
            ("keep", "keep "),
        ] {
            let less: String = SHIPPED
                .lines()
                .filter(|text| !text.trim_start().starts_with(line))
                .map(|text| format!("{text}\n"))
                .collect();
            let refused = slab(&less).unwrap_err();
            assert!(refused.fix.contains(&format!("`{key} ")), "{}", refused.fix);
        }
    }

    #[test]
    fn a_metal_card_that_reaches_both_sides_says_what_its_curve_is_worth() {
        let plate = "slab\n material stainless 316\n size 600 x 400 x 20 mm\n warm 100 C\n cold 20 C\n keep heat below 20 kW\n";
        let full = slab(plate).unwrap();
        let curve = full
            .assumed
            .iter()
            .find(|a| a.what == "how the conductivity changes along the slab")
            .unwrap();
        assert!(
            curve
                .source
                .contains("between the two sides, met within 0.10 %"),
            "{}",
            curve.source
        );
        assert!(text_of(&full).contains(":query-at (temperature 333.15K "));
    }

    #[test]
    fn a_curved_conductivity_counts_with_its_mean_through_the_slab() {
        // The points of Ho, Powell and Liley's table for tungsten that lie between the two faces, and the faces.
        let table = [
            (293.15, 174.822),
            (300.0, 174.0),
            (350.0, 167.0),
            (400.0, 159.0),
            (500.0, 146.0),
            (600.0, 137.0),
            (700.0, 130.0),
            (800.0, 125.0),
            (900.0, 121.0),
            (1_000.0, 118.0),
            (1_100.0, 115.0),
            (1_200.0, 112.0),
            (1_300.0, 110.0),
            (1_400.0, 108.0),
            (1_473.15, 106.537),
        ];
        let mean = table
            .windows(2)
            .map(|pair| (pair[1].0 - pair[0].0) * f64::midpoint(pair[0].1, pair[1].1))
            .sum::<f64>()
            / (table[table.len() - 1].0 - table[0].0);
        let full = slab(
            "slab\n material tungsten\n size 100 x 100 x 10 mm\n warm 1200 C\n cold 20 C\n keep heat below 200 kW\n",
        )
        .unwrap();
        let of = |what: &str| full.assumed.iter().find(|a| a.what == what).unwrap();
        let card = of("conductivity of the slab");
        let used: f64 = card
            .value
            .rsplit_once(" at ")
            .and_then(|(before, _)| before.rsplit_once(" at "))
            .and_then(|(_, number)| number.strip_suffix(" W/(m K),"))
            .unwrap()
            .parse()
            .unwrap();
        // Half a unit of the four decimals that are printed, and the steps along the curve.
        assert!(
            (used / mean - 1.0).abs() < 2e-5,
            "{used} is used and the mean is {mean}"
        );
        assert!(
            card.source
                .contains("where it has its mean between the two sides"),
            "{}",
            card.source
        );
        // The curve has its mean at 749.7 K. At the mean temperature, 883.15 K, it conducts 4.6 % less.
        let text = text_of(&full);
        let asked: f64 = text
            .split_once(":query-at (temperature ")
            .and_then(|(_, rest)| rest.split_once("K "))
            .unwrap()
            .0
            .parse()
            .unwrap();
        assert!((asked - 749.7).abs() < 0.1, "{asked}");
    }

    #[test]
    fn the_picture_shows_a_closed_slab() {
        let shown = triangles([0.6, 0.4, 0.02]);
        let volume: f64 = shown
            .iter()
            .map(|([a, b, c], _)| {
                (a[0] * (b[1] * c[2] - b[2] * c[1])
                    + a[1] * (b[2] * c[0] - b[0] * c[2])
                    + a[2] * (b[0] * c[1] - b[1] * c[0]))
                    / 6.0
            })
            .sum();
        assert!((volume - 0.6 * 0.4 * 0.02).abs() < 1e-15, "{volume}");
    }
}
