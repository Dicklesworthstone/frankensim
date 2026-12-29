//! A bracket cut from a square plate: where its material belongs, and how far the load bends it.
//!
//! The design study solves a square of one metre in plane strain. In two dimensions a real plate is that square on
//! another scale. With `p = F / (b L t)` the pressure of the load `F` on a band of `b` sides of length `L`, the study's
//! compliance `C` per metre of thickness gives the mean displacement under the load, `u = C L / (p b)`. A thin plate is
//! in plane stress, which is plane strain with `E (1 + 2 v) / (1 + v)^2` and `v / (1 + v)` in place of `E` and `v`.

use std::path::Path;

use super::heatsink::{BELOW, known, odd, positive, split};
use super::material::{self, Stiffness};
use super::measure::Kind;
use super::picture::escape;
use super::{Assumed, Bend, By, Effect, Expanded, Face, Line, Lines, Refused, Unit};

const TAKES: &str = "material, plate, load, use and keep";
const PLATE: &str = "100 x 100 x 6 mm";
/// The part of the right side that carries the load when the file does not say it.
const BAND: f64 = 0.25;
const STEPS: usize = 32;
const LEVEL: u32 = 5;

struct Bracket {
    side: f64,
    thick: f64,
    force: f64,
    /// Length of the right side that carries the load [m], and whether the file gives it.
    over: (f64, bool),
    share: f64,
    limit: f64,
    made_of: Stiffness,
}

impl Bracket {
    fn band(&self) -> f64 {
        self.over.0 / self.side
    }

    /// Pressure of the load on the edge [Pa].
    fn pressure(&self) -> f64 {
        self.force / (self.over.0 * self.thick)
    }

    /// Young's modulus [Pa] and Poisson's ratio of the plane-strain square that moves as this thin plate does.
    fn plane_strain(&self) -> (f64, f64) {
        let (e, v) = (self.made_of.modulus, self.made_of.poisson);
        (e * (1.0 + 2.0 * v) / ((1.0 + v) * (1.0 + v)), v / (1.0 + v))
    }

    /// How much further this shape may bend than the run says, as shares of its bend: with the softest modulus the card
    /// allows, and with the worst Poisson ratio.
    ///
    /// The bend goes with one over the modulus. The energy at a point of a thin plate goes with
    /// `s1^2 + s2^2 - 2 v s1 s2`, which a change `d` of `v` alters by a share of `d / (1 - v)` at most. The stresses in the
    /// plate are those with the least energy that carry the load, so the bend changes by no larger share.
    fn further(&self) -> (Option<f64>, Option<f64>) {
        let made_of = &self.made_of;
        let modulus = made_of
            .modulus_off
            .map(|(off, _)| off)
            .filter(|off| *off < 1.0);
        let poisson = made_of.poisson_off.map(|(off, _)| off * made_of.poisson);
        (
            modulus.map(|off| off / (1.0 - off)),
            poisson.map(|off| off / (1.0 - made_of.poisson)),
        )
    }
}

/// Read the lines of a bracket and write the full file.
pub(super) fn expand(file: &Path, text: &str, mut lines: Lines) -> Result<Expanded, Refused> {
    let line = lines.need("plate", "the plate it is cut from", PLATE)?;
    let sizes = split(&line)?;
    known(&line, &sizes, &[], PLATE)?;
    let [size] = sizes.as_slice() else {
        return Err(line.refused(
            "a plate takes three sizes",
            format!("write `plate {PLATE}`: width x height x thickness"),
        ));
    };
    let [width, height, thick] = size
        .dimensions::<3>()
        .ok_or_else(|| odd(&line, size, PLATE))?;
    for value in [width, height, thick] {
        positive(&line, value, "every size of the plate")?;
    }
    if (width - height).abs() > 1e-9 * width {
        return Err(line.refused(
            "this study takes square plates only",
            format!("write `plate {PLATE}`, width and height alike"),
        ));
    }
    if thick > 0.2 * width {
        return Err(line.refused(
            "it is too thick for a plate: the study is of a flat one",
            "a thickness of at most a fifth of the width",
        ));
    }
    let load = lines.need("load", "what it carries", "2 kN over 25 mm")?;
    let (force, over) = load_of(&load, width)?;
    let share = lines.need("use", "how much of the plate may stay", "45 % of the plate")?;
    let share = share_of(&share)?;
    let keep = lines.need("keep", "how far it may bend", "bend below 0.1 mm")?;
    let limit = limit_of(&keep)?;
    let named = lines.need("material", "what it is made of", "aluminum 2024-T3")?;
    let made_of = material::stiffness(&named, file)?;
    lines.end(TAKES)?;

    let bracket = Bracket {
        side: width,
        thick,
        force,
        over,
        share,
        limit,
        made_of,
    };
    let title = file
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let faces = faces_of(&bracket);
    Ok(Expanded {
        kind: "bracket",
        by: By::Study(Bend {
            per_joule: bracket.side / (bracket.pressure() * bracket.band()),
            limit: bracket.limit,
            further: bracket.further(),
        }),
        files: vec![
            (
                format!("{title}.fsim"),
                full_text(&bracket, text).into_bytes(),
            ),
            (
                "faces.svg".to_owned(),
                picture(&title, &bracket, &faces).into_bytes(),
            ),
        ],
        faces,
        assumed: assumptions(&bracket),
        quick: None,
        most: None,
    })
}

/// `load 2 kN over 25 mm`: the force, and the length it acts on with whether it is given.
fn load_of(line: &Line, side: f64) -> Result<(f64, (f64, bool)), Refused> {
    const WRITE: &str = "2 kN over 25 mm";
    const WORDS: &[&str] = &["over", "straight", "down", "downward", "downwards"];
    const ELSEWHERE: &[&str] = &["up", "upward", "upwards", "left", "right", "sideways"];
    let parts = split(line)?;
    let phrase = match parts.as_slice() {
        [phrase] if !ELSEWHERE.iter().any(|word| phrase.says(word)) => phrase,
        _ => {
            return Err(line.refused(
                format!("cannot use `{}`: the study knows one load, straight down around the middle of the right side", line.rest),
                format!("write for example `load {WRITE}`"),
            ));
        }
    };
    known(line, &parts, WORDS, WRITE)?;
    let of = |kind: Kind| phrase.numbers.iter().filter(move |n| n.kind == kind);
    let (forces, lengths) = (of(Kind::Force).count(), of(Kind::Length).count());
    if forces != 1
        || lengths > 1
        || phrase.numbers.len() != forces + lengths
        // A bare length could locate the load instead of giving its width.
        || (lengths == 1) != (phrase.says("over") || phrase.says("on"))
    {
        return Err(odd(line, phrase, WRITE));
    }
    let force = of(Kind::Force).map(|n| n.si()).sum();
    let force = positive(line, force, "the load")?;
    let over = match of(Kind::Length).next() {
        Some(length) => (positive(line, length.si(), "the loaded length")?, true),
        None => (BAND * side, false),
    };
    if over.0 > side {
        return Err(line.refused(
            format!(
                "the load acts on {} and the plate is only {} high",
                Unit::Metre.value(over.0),
                Unit::Metre.value(side)
            ),
            format!("write for example `load {WRITE}`"),
        ));
    }
    Ok((force, over))
}

/// `use 45 % of the plate`
fn share_of(line: &Line) -> Result<f64, Refused> {
    const WRITE: &str = "45 % of the plate";
    let parts = split(line)?;
    known(
        line,
        &parts,
        &[BELOW, &["plate", "material"]].concat(),
        WRITE,
    )?;
    let share = match parts.as_slice() {
        [phrase] => phrase
            .one(Kind::Percent)
            .ok_or_else(|| odd(line, phrase, WRITE))?
            .si(),
        _ => {
            return Err(line.refused(
                format!("give only one share in `{}`", line.rest),
                format!("write `use {WRITE}`"),
            ));
        }
    };
    if (0.05..=0.95).contains(&share) {
        Ok(share)
    } else {
        Err(line.refused(
            "the study looks for shapes that keep 5 to 95 % of the plate",
            format!("write for example `use {WRITE}`"),
        ))
    }
}

/// `keep bend below 0.1 mm`
fn limit_of(line: &Line) -> Result<f64, Refused> {
    const WRITE: &str = "bend below 0.1 mm";
    let parts = split(line)?;
    match parts.as_slice() {
        [phrase] if !phrase.says("above") => {
            let words = [BELOW, &["bend", "deflection", "load"]].concat();
            known(line, &parts, &words, WRITE)?;
            let bend = phrase
                .one(Kind::Length)
                .ok_or_else(|| odd(line, phrase, WRITE))?;
            positive(line, bend.si(), "the bend that is allowed")
        }
        _ => Err(line.refused(
            format!(
                "cannot use `{}`: only a limit from above on bend can be kept",
                line.rest
            ),
            format!("write for example `keep {WRITE}`"),
        )),
    }
}

/// The design study, on the square that stands for this plate.
fn full_text(bracket: &Bracket, text: &str) -> String {
    let (modulus, poisson) = bracket.plane_strain();
    let half = bracket.band() / 2.0;
    let context = format!(
        "short file with BLAKE3 hash {}: a plate of {} x {} x {} of {}, in plane stress",
        fs_blake3::hash_bytes(text.as_bytes()).to_hex(),
        Unit::Metre.value(bracket.side),
        Unit::Metre.value(bracket.side),
        Unit::Metre.value(bracket.thick),
        bracket.made_of.named
    );
    let context = context.replace('\\', "\\\\").replace('"', "\\\"");
    let (pressure, share) = (bracket.pressure(), bracket.share);
    format!(
        "(fsim-study :version 1\n  (metadata\n    :name \"bracket\"\n    :created \"not stated\"\n    \
         :context-of-use \"{context}\"\n    \
         :intended-decision \"where the material of a bracket belongs, and how far it bends\"\n    \
         :decision-gate scoping-estimate\n    :consequence advisory)\n  (versions :schema 1)\n  (seeds :root 1337)\n  \
         (budgets\n    :wall-time 1800.0 s\n    :memory 536870912 B\n    :max-iterations {STEPS})\n  (capabilities\n    \
         \"optimization.marquee-topopt\"\n    \"geometry.sdf\"\n    \"physics.cutfem\"\n  )\n  (units :storage \"SI\")\n  \
         (domain\n    :type sdf-plate-with-holes\n    :bounds ((0.0 0.0) (1.0 1.0))\n    :initial-holes (\n      \
         (hole :center (0.35 0.5) :radius 0.12)\n      (hole :center (0.65 0.5) :radius 0.12)\n    ))\n  \
         (physics\n    :type elasticity-2d\n    :mesh-level {LEVEL}\n    :youngs-modulus-pa {modulus:?}\n    \
         :poissons-ratio {poisson:?})\n  (scenario\n    :fixed-boundary left\n    :load-region right\n    \
         :load-traction-pa {pressure:?}\n    :load-direction (0.0 -1.0)\n    :load-band ({:?} {:?}))\n  \
         (objective :type compliance :sense minimize :unit \"J\")\n  (constraints :volume-fraction {share:?})\n  \
         (optimizer\n    :type level-set-compliance\n    :move-cells 0.5\n    :band-cells 6.0\n    :ell0 0.0\n    \
         :mu-al 4.0\n    :sobolev-alpha 2.0\n    :nucleation-period 4\n    :hole-radius-cells 2.0\n    :steps {STEPS})\n)\n",
        0.5 - half,
        0.5 + half,
    )
}

fn faces_of(bracket: &Bracket) -> Vec<Face> {
    let face = |name: &str, length: f64, says: String| Face {
        name: name.to_owned(),
        area_m2: length * bracket.thick,
        says,
    };
    vec![
        face("left side", bracket.side, "held".to_owned()),
        face(
            "middle of the right side",
            bracket.over.0,
            format!("{} N straight down", bracket.force),
        ),
    ]
}

/// The plate from the front, with the held side and the load.
fn picture(title: &str, bracket: &Bracket, faces: &[Face]) -> String {
    const HELD: &str = "#257de0";
    const LOADED: &str = "#f47230";
    let band = 300.0 * bracket.band();
    let top = 200.0 - band / 2.0;
    let title = escape(title);
    let rows: String = faces
        .iter()
        .zip([HELD, LOADED])
        .enumerate()
        .map(|(at, (face, colour))| {
            let y = 390 + 24 * at;
            format!(
                "<rect x=\"24\" y=\"{}\" width=\"14\" height=\"14\" rx=\"3\" fill=\"{colour}\"/>\
                 <text x=\"46\" y=\"{y}\">{}</text>",
                y - 12,
                escape(&super::face_line(face))
            )
        })
        .collect();
    format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 460 430\" font-family=\"system-ui, sans-serif\" \
         font-size=\"14\" fill=\"#191919\"><rect width=\"460\" height=\"430\" fill=\"#ffffff\"/><title>{title}</title>\
         <text x=\"24\" y=\"30\" font-size=\"16\" font-weight=\"600\">{title}</text>\
         <rect x=\"70\" y=\"50\" width=\"300\" height=\"300\" fill=\"#e6e6e3\" stroke=\"#8a8a86\"/>\
         <rect x=\"60\" y=\"50\" width=\"10\" height=\"300\" fill=\"{HELD}\"/>\
         <rect x=\"370\" y=\"{top:.1}\" width=\"10\" height=\"{band:.1}\" fill=\"{LOADED}\"/>\
         <path d=\"M400 160v70m-8 -12l8 14l8 -14\" fill=\"none\" stroke=\"{LOADED}\" stroke-width=\"3\"/>\
         {rows}</svg>\n"
    )
}

fn assumptions(bracket: &Bracket) -> Vec<Assumed> {
    let made_of = &bracket.made_of;
    let off = |number: &str, stated: Option<(f64, &str)>| {
        stated.map_or_else(String::new, |(share, why)| {
            format!("; the {number} may be {:.1} % off: {why}", share * 100.0)
        })
    };
    let mut assumed = Vec::new();
    if !made_of.given {
        assumed.push(Assumed {
            what: "how stiff the material is",
            value: format!(
                "{} with {:.1} GPa and a Poisson ratio of {:.2}{}",
                made_of.named,
                made_of.modulus * 1e-9,
                made_of.poisson,
                made_of
                    .at
                    .map_or_else(String::new, |at| format!(", at {}", super::celsius(at)))
            ),
            source: format!(
                "{}{}{}",
                made_of.source,
                off("modulus", made_of.modulus_off),
                off("Poisson ratio", made_of.poisson_off)
            ),
            write: "your own numbers: `material 200 GPa, poisson 0.26`",
            effect: Effect::Said("a material 5 % softer bends 5 % further".to_owned()),
        });
    }
    assumed.push(Assumed {
        what: "how it is held",
        value: "the whole left side can neither move nor turn".to_owned(),
        source: "the only support this study has".to_owned(),
        write: "nothing in the short form",
        effect: Effect::Said(
            "bolts and walls give way, so a real bracket bends further".to_owned(),
        ),
    });
    if !bracket.over.1 {
        assumed.push(Assumed {
            what: "where the load acts",
            value: format!(
                "spread evenly over the middle {} of the right side",
                Unit::Metre.value(bracket.over.0)
            ),
            source: "a quarter of the side".to_owned(),
            write: "`load 2 kN over 25 mm`",
            effect: Effect::Said("a load on less of the side bends it further".to_owned()),
        });
    }
    assumed.push(Assumed {
        what: "how the plate moves",
        value: "in its own plane; it does not twist or buckle".to_owned(),
        source: "the study is two-dimensional".to_owned(),
        write: "nothing in the short form",
        effect: Effect::Said(
            "a thin plate can buckle at a load this answer calls harmless".to_owned(),
        ),
    });
    assumed.push(Assumed {
        what: "whether it breaks",
        value: "not looked at".to_owned(),
        source: "the study makes the bracket stiff and does not compare stresses with a strength"
            .to_owned(),
        write: "one of the studies with a stress limit in examples/marquee",
        effect: Effect::Said(format!(
            "the held side carries {} N of shear and {:.3} N m of bending",
            bracket.force,
            bracket.force * bracket.side
        )),
    });
    assumed.push(Assumed {
        what: "where the search starts",
        value: format!(
            "a plate with two round holes, {STEPS} steps on {0} x {0} cells",
            1_u32 << LEVEL
        ),
        source: "the settings of examples/marquee/bracket-2d.fsim".to_owned(),
        write: "the `domain` and `optimizer` clauses of the full file",
        effect: Effect::Said("another start may end in another shape".to_owned()),
    });
    assumed
}

#[cfg(test)]
mod tests {
    use super::super::{Answer, in_words, read};
    use super::*;
    use crate::json_read::JsonValue;

    /// The plate of `examples/marquee/bracket-2d.fsim`: 1 MPa on a quarter of a side of one metre.
    const MARQUEE: &str = "bracket
  material  70 GPa, poisson 0.3
  plate     1 x 1 x 0.1 m
  load      25 kN over 25 cm
  use       45 % of the plate
  keep      bend below 0.1 mm
";

    fn bracket(text: &str) -> Result<Expanded, Refused> {
        read(Path::new("/nowhere/arm.txt"), text)
    }

    fn text_of(full: &Expanded) -> &str {
        std::str::from_utf8(&full.files[0].1).unwrap()
    }

    #[test]
    fn the_study_is_the_shipped_one_but_for_the_plate_being_thin() {
        let full = bracket(MARQUEE).unwrap();
        let shipped = include_str!("../../../../examples/marquee/bracket-2d.fsim");
        let after = |text: &str| text[text.find("  (versions").unwrap()..].to_owned();
        let (own, theirs) = (after(text_of(&full)), after(shipped));
        let differ: Vec<(&str, &str)> = own
            .lines()
            .zip(theirs.lines())
            .filter(|(own, theirs)| own != theirs)
            .collect();
        assert_eq!(own.lines().count(), theirs.lines().count());
        assert_eq!(differ.len(), 3, "{differ:?}");
        // A plate of one's own may need longer than the shipped one.
        assert!(differ[0].0.contains(":wall-time 1800.0 s"), "{differ:?}");
        // Plane stress with 0.3 is plane strain with 0.3/1.3 and 70 GPa 1.6/1.69.
        assert!(
            differ[1].0.contains(":youngs-modulus-pa 66272189349."),
            "{differ:?}"
        );
        assert!(
            differ[2].0.contains(":poissons-ratio 0.2307692307692"),
            "{differ:?}"
        );
        fs_project::parse_study_sexpr(text_of(&full)).unwrap();
    }

    #[test]
    fn a_plate_ten_times_smaller_bends_as_the_scale_says() {
        // The same load and shape: pressure goes as 1 / (L t), compliance as its square, so the bend as F / (E t).
        let bend = |text: &str, joules: f64| {
            let By::Study(bend) = bracket(text).unwrap().by else {
                panic!("a bracket is a study")
            };
            bend.per_joule * joules
        };
        let large = bend(MARQUEE, 13.2);
        // The mean displacement is the work of the load over the load: 13.2 J/m x 0.1 m / 25 kN.
        assert!((large - 13.2 * 0.1 / 25e3).abs() < 1e-15, "{large}");
        let small = MARQUEE
            .replace("1 x 1 x 0.1 m", "100 x 100 x 6 mm")
            .replace("25 kN over 25 cm", "2 kN over 25 mm");
        let ratio: f64 = 2e3 / (0.025 * 0.006) / 1e6;
        let small = bend(&small, 13.2 * ratio * ratio);
        assert!(
            (small / large - (2e3 / 0.006) / (25e3 / 0.1)).abs() < 1e-12,
            "{small}"
        );
    }

    #[test]
    fn the_answer_names_what_no_shape_can_beat() {
        let By::Study(bend) = bracket(MARQUEE).unwrap().by else {
            panic!("a bracket is a study")
        };
        let receipt = |estimate: &str, margin: &str| {
            JsonValue::parse(&format!(
                "{{\"compliance_limit\":{{\"lower_limit_j\":10.48}},\"design_compliance\":{{\"estimate_j\":{estimate},\
                 \"error_terms\":{{\"discretization_cut_cells_and_quadrature_j\":{margin}}},\
                 \"grids\":[{{\"cells_per_side\":32,\"compliance_j\":11.95}},{{\"cells_per_side\":64,\"compliance_j\":12.39}}]}}}}"
            ))
            .unwrap()
        };
        let words =
            |receipt: &JsonValue| in_words(&Answer::read(receipt, By::Study(bend)).unwrap(), &[]);
        let whole = words(&receipt("13.2", "0.54"));
        for says in [
            "the loaded side gives way by 0.053 mm, and it has to stay below 0.100 mm: not decided, 0.047 mm are left",
            "the known errors add up to 0.002 mm",
            "nobody measured the error of the material's numbers and the model",
            "no other shape of this much material gives way by less than 0.041 mm",
        ] {
            assert!(whole.contains(says), "no `{says}` in {whole}");
        }
        // A study that looked at no finer grid has only its own number, and knows no best shape.
        let own = words(&JsonValue::parse("{\"final_compliance_j\":11.95}").unwrap());
        assert!(own.contains("gives way by 0.048 mm"), "{own}");
        assert!(
            own.contains("nobody measured the error of the mesh"),
            "{own}"
        );
        assert!(!own.contains("no other shape"), "{own}");
        assert!(
            own.contains("a coarse grid makes a shape too stiff"),
            "{own}"
        );
        assert!(!whole.contains("too stiff"), "{whole}");
        // Two grids show no trend: the finer one stands, and the mesh is among the unknown.
        let cut = words(&receipt("null", "\"NO-DATA\""));
        assert!(cut.contains("gives way by 0.050 mm"), "{cut}");
        assert!(cut.contains("the error of the mesh"), "{cut}");
        assert!(!cut.contains("known errors add up to"), "{cut}");
    }

    #[test]
    fn the_error_a_card_states_counts_and_only_the_rest_stays_open() {
        let folder =
            std::env::temp_dir().join(format!("frankensim-bracket-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        // 13.2 J/m and 0.54 J/m of error on the grids, on the plate of the example: 0.1 m / 25 kN metres per joule.
        let receipt = JsonValue::parse(
            "{\"design_compliance\":{\"estimate_j\":13.2,\
             \"error_terms\":{\"discretization_cut_cells_and_quadrature_j\":0.54}}}",
        )
        .unwrap();
        let (mesh, most) = (0.54 * 0.1 / 25e3, (13.2 + 0.54) * 0.1 / 25e3);
        let five = "relative\t0.05\t1\tnot-given\t-";
        // 0.026 of a Poisson ratio of 0.35 is worth 0.026 / 0.65 of the bend.
        let ratio = "absolute\t0.026\t1\tnot-given\t-";
        let silent = "unstated\t-\t-\t-\t-";
        let soft = 1.0 / 0.95;
        for (name, modulus, poisson, share, open) in [
            ("lensplast", five, ratio, soft * 1.04 - 1.0, "the model"),
            (
                "castplast",
                five,
                silent,
                soft - 1.0,
                "the Poisson ratio and the model",
            ),
            (
                "sheetplast",
                silent,
                ratio,
                0.0,
                "the material's numbers and the model",
            ),
        ] {
            let source = folder.join(name);
            std::fs::create_dir_all(&source).unwrap();
            let manifest = format!(
                "frankensim.matdb-manifest.v1\npack_id\t{name}\nmaterial\t{name}\tsolid\tas supplied\n\
                 redistribution\tprivate\town use\ncitation\tinvented for this test\nlicense\tprivate\n\
                 source\tprimary\tproperties.tsv\tmaterial-tsv-v1\n"
            );
            let properties = format!(
                "frankensim.matdb-source.v1\nobservation\tsheet\t{name}\tinvented\troom temperature\n\
                 scalar\te\tsheet\tyoung_modulus\t2\tGPa\tconstant\nuncertainty\te\t{modulus}\n\
                 validity\te\ttemperature\t290\t310\tK\n\
                 scalar\tnu\tsheet\tpoisson_ratio\t0.35\t1\tconstant\nuncertainty\tnu\t{poisson}\n\
                 validity\tnu\ttemperature\t290\t310\tK\n"
            );
            std::fs::write(source.join("manifest.tsv"), manifest).unwrap();
            std::fs::write(source.join("properties.tsv"), properties).unwrap();
            let card = folder.join(format!("{name}.fsmcdpk"));
            if let Err(why) = fs_matdb::compiler::own::compile_folder(&source, Some(&card)) {
                panic!("{name}: {why}");
            }
            let text = MARQUEE.replace("70 GPa, poisson 0.3", name);
            let full = read(&folder.join("arm.txt"), &text).unwrap();
            let answer = Answer::read(&receipt, full.by).unwrap();
            let known = mesh + share * most;
            assert!(
                (answer.known() - known).abs() < 1e-15,
                "{name}: {}",
                answer.known()
            );
            let words = in_words(&answer, &full.assumed);
            assert!(words.contains("not decided"), "{name}: {words}");
            let says = format!("nobody measured the error of {open};");
            assert!(words.contains(&says), "{name}: no `{says}` in {words}");
            let stiff = &full.assumed[0];
            assert_eq!(
                stiff
                    .source
                    .contains("the modulus may be 5.0 % off: the card states it"),
                share > 0.0,
                "{name}: {}",
                stiff.source
            );
        }
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_built_in_name_gives_the_numbers_of_its_card() {
        let explicit = MARQUEE.replace(
            "70 GPa, poisson 0.3",
            "Young's modulus 70 GPa, Poisson ratio 0.3",
        );
        let plate = bracket(&explicit).unwrap();
        assert!(text_of(&plate).contains("70.0 GPa, Poisson ratio 0.300"));
        let named = MARQUEE.replace("70 GPa, poisson 0.3", "aluminum 2024-T3");
        let full = bracket(&named).unwrap();
        let stiff = full
            .assumed
            .iter()
            .find(|a| a.what == "how stiff the material is")
            .unwrap();
        assert!(
            stiff
                .value
                .contains("72.4 GPa and a Poisson ratio of 0.33, at 26.9 C"),
            "{}",
            stiff.value
        );
        assert!(
            bracket(MARQUEE)
                .unwrap()
                .assumed
                .iter()
                .all(|a| a.what != "how stiff the material is")
        );
        let unknown = bracket(&MARQUEE.replace("70 GPa, poisson 0.3", "cheese")).unwrap_err();
        assert!(
            unknown.fix.contains("aluminum 2024-T3") && unknown.fix.contains("poisson"),
            "{}",
            unknown.fix
        );
    }

    #[test]
    fn what_the_study_cannot_do_is_refused_at_its_line() {
        for (from, to, line, says) in [
            ("1 x 1 x 0.1 m", "2 x 1 x 0.1 m", 3, "square plates only"),
            ("1 x 1 x 0.1 m", "1 x 1 x 0.5 m", 3, "too thick for a plate"),
            ("25 kN over", "25 kN up over", 4, "straight down"),
            ("over 25 cm", "over 2 m", 4, "only 1000 mm high"),
            ("45 %", "99 %", 5, "5 to 95 %"),
            ("below 0.1 mm", "above 0.1 mm", 6, "only a limit from above"),
            ("25 kN over", "25 kN sideways over", 4, "straight down"),
            ("25 kN over", "25 kN right over", 4, "straight down"),
            ("25 kN over", "25 kN gently over", 4, "`gently`"),
            ("45 %", "at least 45 %", 5, "`least`"),
            ("bend below", "twist below", 6, "`twist`"),
            (
                "70 GPa, poisson 0.3",
                "70 GPa, poisson 0.3, 5 %",
                2,
                "takes no percentage",
            ),
            ("70 GPa, poisson 0.3", "70 GPa", 2, "two numbers"),
            (
                "70 GPa, poisson 0.3",
                "70 GPa, poisson 0.7",
                2,
                "between 0 and 0.5",
            ),
        ] {
            let refused = bracket(&MARQUEE.replace(from, to)).unwrap_err();
            assert!(refused.what.contains(says), "{}", refused.what);
            assert_eq!(refused.line, Some(line), "{}", refused.what);
        }
        // The same load in more words.
        let same = MARQUEE.replace("25 kN over", "25 kN straight down over");
        let (same, plain) = (bracket(&same).unwrap(), bracket(MARQUEE).unwrap());
        assert_eq!(same.faces, plain.faces);
        let bare = bracket(&MARQUEE.replace(" over 25 cm", "")).unwrap();
        assert!(
            bare.assumed
                .iter()
                .any(|a| a.what == "where the load acts" && a.value.contains("middle 250 mm"))
        );
    }
}
