//! Reads the kitchen file that a command is given, and completes one that holds only appliances in a room.
//!
//! The shipped appliance files (`data/kitchens/**/*.fsim.json`) hold a room, its hoods and circuits, and where each
//! appliance stands. They are not requests: they name no request schema, and they do not say which way an appliance
//! faces, because no data sheet does. [`read`] puts such a file in a request and turns each front to the side with
//! more open floor. Its `(x_mm, y_mm)` is then the lowest corner of the footprint, with the width along x; in these
//! files that is the reading that puts the appliances under their hoods. What was filled in is listed, and nothing
//! that a file states is changed.
//!
//! [`missing`] names what a kitchen file leaves out in the words of someone who reads the nameplate and measures the
//! appliance, and [`validate`] is `frankensim validate` for such a file.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use fs_scenario::kitchen::{JsonValue, parse_canonical_json, write_canonical_json};

use crate::cli_output::{
    CommandOutput, Diagnostic, OutputMode, RESULT_SCHEMA, escape_text, exit, format_diagnostic,
    format_result, push_json_string, refusal,
};
use crate::kitchen_run::{KITCHEN_RUN_REQUEST_SCHEMA, admit, read_bounded_utf8};

/// A kitchen request, and what was filled in to complete it, one line each.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct KitchenFile {
    pub(crate) text: String,
    pub(crate) assumed: Vec<String>,
}

/// Read a kitchen request, or a file of appliances as a request.
///
/// # Errors
/// A file that cannot be read as bounded UTF-8.
pub(crate) fn read(path: &Path) -> Result<KitchenFile, String> {
    read_bounded_utf8(path).map(complete)
}

/// Anything but a file of appliances comes back as it is, for the command to accept or refuse.
fn complete(text: String) -> KitchenFile {
    let appliances = match parse_canonical_json(&text) {
        Ok(JsonValue::Object(file))
            if !file.contains_key("schema")
                && file.contains_key("assembly_id")
                && file.contains_key("fixtures") =>
        {
            file
        }
        _ => {
            return KitchenFile {
                text,
                assumed: Vec::new(),
            };
        }
    };
    let (assembly, assumed) = face_the_room(appliances);
    let request = JsonValue::Object(BTreeMap::from([
        (
            "schema".to_owned(),
            JsonValue::String(KITCHEN_RUN_REQUEST_SCHEMA.to_owned()),
        ),
        ("assembly".to_owned(), JsonValue::Object(assembly)),
    ]));
    match write_canonical_json(&request) {
        Ok(text) => KitchenFile { text, assumed },
        Err(_) => KitchenFile {
            text,
            assumed: Vec::new(),
        },
    }
}

/// What a kitchen has to say, as `(field, in plain words)`: the room, its air, and each appliance.
const ROOM: &[(&str, &str)] = &[
    ("width_mm", "the room's width in mm"),
    ("depth_mm", "the room's depth in mm"),
    ("ceiling_height_mm", "the height of the ceiling in mm"),
    (
        "wall_u_value_w_m2_k",
        "the heat the walls let through, in W/(m2 K)",
    ),
    ("slab_temp_k", "the temperature of the floor in kelvin"),
];
const AIR: &[(&str, &str)] = &[
    ("t_amb_k", "the temperature of the room's air in kelvin"),
    ("rh_amb", "the humidity of the room's air, from 0 to 1"),
    ("elevation_m", "the site's height above the sea in m"),
    ("barometric_pressure_pa", "the air pressure in Pa"),
    (
        "barometric_provenance",
        "where the air pressure comes from, such as \"standard atmosphere\"",
    ),
];
const APPLIANCE: &[(&str, &str)] = &[
    (
        "archetype_id",
        "the kind of appliance, such as \"ARCH-FRYER-GAS-50LB\"",
    ),
    (
        "heating_source",
        "what heats or cools it: GasBurner, ElectricResistance, InductionCoil, SteamInjection, \
         CompressorRefrigeration or PassiveInsulated",
    ),
    (
        "rated_power_w",
        "its rated power in watts, from the nameplate",
    ),
    (
        "x_mm",
        "where it stands along the room's width, in mm from the left wall",
    ),
    (
        "y_mm",
        "where it stands along the room's depth, in mm from the near wall",
    ),
    ("width_mm", "its width in mm"),
    ("depth_mm", "its depth in mm, front to back"),
    ("height_mm", "its height in mm"),
    (
        "front_facing",
        "which way its front looks: +x, -x, +y or -y",
    ),
    (
        "matdb_card_digests",
        "the material cards it uses, or {} for none",
    ),
    (
        "si_parameters",
        "its settings, such as the oil it holds in kg, or {} for none",
    ),
];
/// Lists that may be empty but have to be there.
const LISTS: &[(&str, &str)] = &[
    ("hoods", "hoods"),
    ("circuits", "electrical circuits"),
    ("gas_headers", "gas supplies"),
    ("walk_ins", "walk-in rooms"),
    ("carriers", "delivery bags and boxes"),
    ("vessels", "pots and pans"),
    ("batches", "batches of food"),
    ("gestures", "steps of work"),
];

/// Name the fields that `object` leaves out: "a (`x`), b (`y`) and c (`z`)".
fn left_out(object: &BTreeMap<String, JsonValue>, fields: &[(&str, &str)]) -> Option<String> {
    let absent: Vec<String> = fields
        .iter()
        .filter(|(field, _)| matches!(object.get(*field), None | Some(JsonValue::Null)))
        .map(|(field, words)| format!("{words} (`{field}`)"))
        .collect();
    let (last, others) = absent.split_last()?;
    Some(if others.is_empty() {
        last.clone()
    } else {
        format!("{} and {last}", others.join(", "))
    })
}

/// What the kitchen of a request leaves out, one line for each appliance and one for each part of the room. Empty for
/// a text that is no request, and for a request whose fields are all there, right or wrong: reading it says the rest.
pub(crate) fn missing(request: &str) -> Vec<String> {
    let Ok(JsonValue::Object(request)) = parse_canonical_json(request) else {
        return Vec::new();
    };
    if !matches!(request.get("schema"), Some(JsonValue::String(s)) if s == KITCHEN_RUN_REQUEST_SCHEMA)
    {
        return Vec::new();
    }
    let Some(JsonValue::Object(kitchen)) = request.get("assembly") else {
        return vec![
            "the file has no kitchen (`assembly`): its room and its appliances".to_owned(),
        ];
    };
    let mut lines = Vec::new();
    for (part, words, fields) in [("shell", "room", ROOM), ("ambient", "room's air", AIR)] {
        match kitchen.get(part) {
            Some(JsonValue::Object(object)) => lines.extend(
                left_out(object, fields)
                    .map(|fields| format!("the {words} (`{part}`) does not say {fields}")),
            ),
            None => lines.push(format!("the file does not describe the {words} (`{part}`)")),
            Some(_) => {}
        }
    }
    match kitchen.get("fixtures") {
        Some(JsonValue::Array(appliances)) => {
            for (at, appliance) in appliances.iter().enumerate() {
                let JsonValue::Object(appliance) = appliance else {
                    continue;
                };
                let name = match appliance.get("fixture_id") {
                    Some(JsonValue::String(name)) => format!("`{name}`"),
                    _ => {
                        let name = format!("appliance {}", at + 1);
                        lines.push(format!("{name} has no name (`fixture_id`)"));
                        name
                    }
                };
                lines.extend(
                    left_out(appliance, APPLIANCE)
                        .map(|fields| format!("{name} does not say {fields}")),
                );
            }
        }
        None => lines.push("the file lists no appliances (`fixtures`)".to_owned()),
        Some(_) => {}
    }
    lines.extend(
        LISTS
            .iter()
            .filter(|(field, _)| !kitchen.contains_key(*field))
            .map(|(field, words)| {
                format!(
                    "the file does not list the {words} (`{field}`); write [] if there are none"
                )
            }),
    );
    lines
}

/// The hint that goes with [`missing`].
pub(crate) const FILL_IN: &str =
    "add what is missing; the files in data/kitchens/appliances show every field filled in";

/// `frankensim validate` for a kitchen: whether `kitchen-run` accepts the file, without running it.
pub(crate) fn validate(path: &Path, mode: OutputMode) -> CommandOutput {
    let file = path.to_string_lossy();
    let refused = |code: &str, lines: Vec<String>, fix: &str| {
        let stderr = lines
            .iter()
            .map(|line| {
                let diagnostic = Diagnostic::new("validate", code, line.clone(), fix);
                format_diagnostic(mode, &diagnostic.with_subject(file.as_ref()))
            })
            .collect();
        CommandOutput {
            exit_code: exit::REFUSED,
            stdout: format_result(mode, "validate", "refused", &file, None, lines.len()),
            stderr,
        }
    };
    let KitchenFile { mut text, assumed } = match read(path) {
        Ok(read) => read,
        Err(why) => {
            let fix = "provide a readable UTF-8 kitchen file";
            let diagnostic = Diagnostic::new("validate", "cli-input-read", why, fix);
            return refusal(
                mode,
                exit::INPUT,
                &diagnostic.with_subject(file.as_ref()),
                Some(("validate", "refused", &file, None, 0)),
            );
        }
    };
    if text.trim_start().starts_with('(') {
        match crate::workflow_fsim_lowering::lift_fsim_to_json(&text) {
            Ok((_, lifted)) => text = lifted,
            Err(why) => {
                let fix = "pass the `.fsim` file as `kitchen-run --emit-fsim` wrote it";
                return refused(why.code, vec![why.message], fix);
            }
        }
    }
    let absent = missing(&text);
    if !absent.is_empty() {
        return refused("kitchen-field-missing", absent, FILL_IN);
    }
    let over_limit = match admit(&text) {
        Ok(over_limit) => over_limit,
        Err(why) => {
            return refused(
                "kitchen-refused",
                vec![why],
                "correct what the message names",
            );
        }
    };
    let stdout = match mode {
        OutputMode::Text => {
            let mut out = format!(
                "status=ok\ncommand=validate\nkitchen={}\nfinding_count=0\nauthority={AUTHORITY}\nno_claim={NO_CLAIM}\n",
                escape_text(&file)
            );
            for line in &assumed {
                let _ = writeln!(out, "assumed={}", escape_text(line));
            }
            for line in &over_limit {
                let _ = writeln!(out, "over_limit={}", escape_text(line));
            }
            out
        }
        OutputMode::Json => {
            let mut out = String::from("{\"schema\":");
            push_json_string(&mut out, RESULT_SCHEMA);
            out.push_str(",\"command\":\"validate\",\"status\":\"ok\",\"kitchen\":");
            push_json_string(&mut out, &file);
            out.push_str(",\"finding_count\":0,\"authority\":");
            push_json_string(&mut out, AUTHORITY);
            out.push_str(",\"no_claim\":");
            push_json_string(&mut out, NO_CLAIM);
            for (name, lines) in [("assumed", &assumed), ("over_limit", &over_limit)] {
                let _ = write!(out, ",\"{name}\":[");
                for (at, line) in lines.iter().enumerate() {
                    if at > 0 {
                        out.push(',');
                    }
                    push_json_string(&mut out, line);
                }
                out.push(']');
            }
            out.push_str("}\n");
            out
        }
    };
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}

const AUTHORITY: &str = "structural-kitchen-admission";
const NO_CLAIM: &str = "`kitchen-run` accepts the kitchen as described; nothing was computed, and an operating \
                        schedule is checked only when it runs";

fn number(object: &BTreeMap<String, JsonValue>, name: &str) -> Option<f64> {
    match object.get(name) {
        Some(JsonValue::Number(value)) => Some(*value),
        _ => None,
    }
}

/// `[x_min, y_min, x_max, y_max]` in mm of an appliance whose corner, width and depth are given.
fn footprint(fixture: &JsonValue) -> Option<[f64; 4]> {
    let JsonValue::Object(fixture) = fixture else {
        return None;
    };
    let (x, y) = (number(fixture, "x_mm")?, number(fixture, "y_mm")?);
    let (width, depth) = (number(fixture, "width_mm")?, number(fixture, "depth_mm")?);
    Some([x, y, x + width, y + depth])
}

/// Give each appliance without a front the side, +y or -y, with more open floor.
fn face_the_room(
    mut assembly: BTreeMap<String, JsonValue>,
) -> (BTreeMap<String, JsonValue>, Vec<String>) {
    let room_depth = match assembly.get("shell") {
        Some(JsonValue::Object(shell)) => number(shell, "depth_mm"),
        _ => None,
    };
    let (Some(room_depth), Some(JsonValue::Array(fixtures))) =
        (room_depth, assembly.get_mut("fixtures"))
    else {
        return (assembly, Vec::new());
    };
    let footprints: Vec<Option<[f64; 4]>> = fixtures.iter().map(footprint).collect();
    let mut faced = Vec::new();
    for (at, fixture) in fixtures.iter_mut().enumerate() {
        let (Some([x0, y0, x1, y1]), JsonValue::Object(fixture)) = (footprints[at], fixture) else {
            continue;
        };
        if fixture.contains_key("front_facing") {
            continue;
        }
        // Clear floor on each side, up to the wall or the next appliance.
        let (mut above, mut below) = (room_depth - y1, y0);
        for other in footprints
            .iter()
            .enumerate()
            .filter(|(other, _)| *other != at)
            .filter_map(|(_, other)| *other)
            .filter(|other| other[0] < x1 && other[2] > x0)
        {
            if other[1] >= y1 {
                above = above.min(other[1] - y1);
            } else if other[3] <= y0 {
                below = below.min(y0 - other[3]);
            }
        }
        // The anchor is the front corner on the appliance's own left, so facing +y it is the opposite corner of
        // the same footprint.
        let front = if above >= below {
            fixture.insert("x_mm".to_owned(), JsonValue::Number(x1));
            fixture.insert("y_mm".to_owned(), JsonValue::Number(y1));
            "+y"
        } else {
            "-y"
        };
        fixture.insert(
            "front_facing".to_owned(),
            JsonValue::String(front.to_owned()),
        );
        if let Some(JsonValue::String(id)) = fixture.get("fixture_id") {
            faced.push(format!("{id} {front}"));
        }
    }
    if faced.is_empty() {
        return (assembly, Vec::new());
    }
    let assumed = vec![format!(
        "the file does not say which way its appliances face, so each front looks to the side with more open floor: {}",
        faced.join(", ")
    )];
    (assembly, assumed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_scenario::kitchen::{FixtureFacing, KitchenAssembly};

    const FRYERS: &str = include_str!(
        "../../../data/kitchens/appliances/wave2a/kx_fryer_01_commercial_fryers.fsim.json"
    );

    fn assembly(text: &str) -> KitchenAssembly {
        let JsonValue::Object(request) = parse_canonical_json(text).expect("a request") else {
            panic!("not an object");
        };
        KitchenAssembly::from_json_value(&request["assembly"]).expect("an assembly")
    }

    #[test]
    fn appliances_keep_their_place_and_face_the_open_floor() {
        let file = complete(FRYERS.to_owned());
        assert_eq!(file.assumed.len(), 1, "{:?}", file.assumed);
        for fixture in &assembly(&file.text).fixtures {
            assert_eq!(fixture.front_facing, Some(FixtureFacing::PosY));
            // The file puts all three 600 mm from the near wall, 864 mm deep and under one hood.
            let [x0, y0, x1, y1] = fixture.footprint_mm().expect("a footprint");
            assert_eq!([y0, y1], [600.0, 1464.0], "{}", fixture.fixture_id);
            assert!(x0 >= 1200.0 && x1 <= 3200.0, "{}", fixture.fixture_id);
        }
    }

    #[test]
    fn a_front_turns_away_from_the_nearer_appliance() {
        let file = r#"{"assembly_id":"a","shell":{"depth_mm":4000},"fixtures":[
            {"fixture_id":"oven","x_mm":0,"y_mm":2000,"width_mm":500,"depth_mm":500},
            {"fixture_id":"rack","x_mm":100,"y_mm":2800,"width_mm":500,"depth_mm":500},
            {"fixture_id":"sink","x_mm":3000,"y_mm":0,"width_mm":500,"depth_mm":500,"front_facing":"+x"}]}"#;
        let file = complete(file.to_owned());
        // 300 mm lie between the oven and the rack, and 2,000 behind the oven; the sink says its own.
        assert!(
            file.assumed[0].ends_with(": oven -y, rack +y"),
            "{:?}",
            file.assumed
        );
        assert!(
            file.text.contains(r#""front_facing":"+x""#),
            "{}",
            file.text
        );
    }

    #[test]
    fn what_is_missing_is_named_in_plain_words() {
        let whole = complete(FRYERS.to_owned()).text;
        assert_eq!(missing(&whole), Vec::<String>::new());
        let Ok(JsonValue::Object(mut request)) = parse_canonical_json(&whole) else {
            panic!("not an object");
        };
        let Some(JsonValue::Object(kitchen)) = request.get_mut("assembly") else {
            panic!("no kitchen");
        };
        kitchen.remove("vessels");
        let Some(JsonValue::Object(shell)) = kitchen.get_mut("shell") else {
            panic!("no room");
        };
        shell.remove("ceiling_height_mm");
        let Some(JsonValue::Array(fixtures)) = kitchen.get_mut("fixtures") else {
            panic!("no appliances");
        };
        for (at, fields) in [
            (0, vec!["rated_power_w", "height_mm"]),
            (1, vec!["fixture_id"]),
        ] {
            let JsonValue::Object(fixture) = &mut fixtures[at] else {
                panic!("not an appliance");
            };
            for field in fields {
                fixture.remove(field);
            }
        }
        let text = write_canonical_json(&JsonValue::Object(request)).expect("a request");
        assert_eq!(
            missing(&text),
            [
                "the room (`shell`) does not say the height of the ceiling in mm (`ceiling_height_mm`)",
                "`fryer-gas-50lb` does not say its rated power in watts, from the nameplate (`rated_power_w`) \
                 and its height in mm (`height_mm`)",
                "appliance 2 has no name (`fixture_id`)",
                "the file does not list the pots and pans (`vessels`); write [] if there are none",
            ]
        );
    }

    #[test]
    fn a_request_and_a_broken_file_are_left_alone() {
        for text in [
            r#"{"schema":"frankensim.kitchen_run_request.v1","assembly":{"fixtures":[{}]}}"#,
            r#"{"assembly_id":"a","fixtures":"#,
            "(assembly kitchen)",
        ] {
            let file = complete(text.to_owned());
            assert_eq!((file.text.as_str(), file.assumed.len()), (text, 0));
        }
    }
}
