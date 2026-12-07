//! The grade-envelope declaration (frankensim-jm0o9.1.6).
//!
//! `data/kitchens/references/grade_envelopes.json` names, for every committed grade (each `GRADED`
//! row), the axes along which that grade may be lent to an appliance other than the unit tested,
//! before the grade-envelope label (frankensim-jm0o9.2.5) changes any label. ASTM methods test one
//! unit and publish no transfer range, so every width is an engineering choice written down before
//! any evaluation. This test holds the file to that: one entry per grade and none besides; each
//! axis centred on the tested unit's own value, read from its reference record; each box the
//! declared rule applied to that centre; each width named as an engineering choice. Planted
//! negatives show each check firing.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

use fs_cli::kitchen_appliance::GRADED;
use fs_scenario::kitchen::{JsonValue, parse_canonical_json};

const SCHEMA: &str = "frankensim.kitchen_grade_envelopes.v1";

fn references_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/kitchens/references")
}

fn load(rel: &str) -> Result<JsonValue, String> {
    let path = references_dir().join(rel);
    let text = fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
    parse_canonical_json(&text).map_err(|e| format!("{}: {e:?}", path.display()))
}

fn key<'a>(v: &'a JsonValue, k: &str) -> Option<&'a JsonValue> {
    match v {
        JsonValue::Object(m) => m.get(k),
        _ => None,
    }
}

fn text<'a>(v: &'a JsonValue, k: &str, at: &str) -> Result<&'a str, String> {
    match key(v, k) {
        Some(JsonValue::String(s)) if !s.is_empty() => Ok(s),
        other => Err(format!("{at}.{k} is not a non-empty string: {other:?}")),
    }
}

fn number(v: &JsonValue, k: &str, at: &str) -> Result<f64, String> {
    match key(v, k) {
        Some(JsonValue::Number(x)) => Ok(*x),
        other => Err(format!("{at}.{k} is not a number: {other:?}")),
    }
}

fn array<'a>(v: &'a JsonValue, k: &str, at: &str) -> Result<&'a [JsonValue], String> {
    match key(v, k) {
        Some(JsonValue::Array(a)) => Ok(a),
        other => Err(format!("{at}.{k} is not an array: {other:?}")),
    }
}

/// The record's number at a dotted path (`hood.w_in`, `cases[4].depth_cm`); a flag reads as 0 or 1.
fn field(record: &JsonValue, path: &str) -> Result<f64, String> {
    let mut v = record;
    for part in path.split('.') {
        let (name, index) = match part.split_once('[') {
            Some((name, rest)) => {
                let i = rest
                    .strip_suffix(']')
                    .and_then(|i| i.parse::<usize>().ok())
                    .ok_or_else(|| format!("{path}: bad index in {part:?}"))?;
                (name, Some(i))
            }
            None => (part, None),
        };
        v = key(v, name).ok_or_else(|| format!("the record has no {path}"))?;
        if let Some(i) = index {
            v = match v {
                JsonValue::Array(a) => a.get(i),
                _ => None,
            }
            .ok_or_else(|| format!("the record has no {path}"))?;
        }
    }
    match v {
        JsonValue::Number(x) => Ok(*x),
        JsonValue::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
        other => Err(format!("the record's {path} is not a number: {other:?}")),
    }
}

fn same(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

/// One axis: a unit, a width named as an engineering choice, a box that is its rule applied to its
/// centre and holds that centre, and a centre that is the tested unit's own value in `record`. On
/// success, `name=[lo,hi]`.
fn check_axis(a: &JsonValue, record: &JsonValue, at: &str) -> Result<String, String> {
    text(a, "unit", at)?;
    if !text(a, "why", at)?.starts_with("engineering choice: ") {
        return Err(format!(
            "{at}: its width is not named as an engineering choice"
        ));
    }
    let (r, lo, hi, w) = (
        number(a, "reference", at)?,
        number(a, "lo", at)?,
        number(a, "hi", at)?,
        number(a, "width", at)?,
    );
    let rule = text(a, "rule", at)?;
    let (want_lo, want_hi) = match rule {
        "factor" if w > 1.0 => (r / w, r * w),
        "delta" if w > 0.0 => (r - w, r + w),
        "upto" if w > 0.0 => (0.0, w),
        "exact" => (r, r),
        rule => return Err(format!("{at}: rule {rule} with width {w} is not a rule")),
    };
    // The widths frankensim-jm0o9.1.6 declared, fixed before any evaluation: a box widened
    // consistently (its width, bounds and text together) must change this table too.
    let declared = match rule {
        "factor" => same(w, 1.5),
        "delta" => same(w, 15.0) || same(w, 5.0),
        "upto" => same(w, 0.1),
        "exact" => same(w, 0.0),
        _ => false,
    };
    if !declared {
        return Err(format!("{at}: width {w} is not a declared {rule} width"));
    }
    if !(same(lo, want_lo) && same(hi, want_hi)) {
        return Err(format!(
            "{at}: [{lo}, {hi}] is not its rule's [{want_lo}, {want_hi}]"
        ));
    }
    if !(lo <= r && r <= hi) {
        return Err(format!(
            "{at}: the tested unit's {r} is outside [{lo}, {hi}]"
        ));
    }
    let rec = key(a, "record").ok_or_else(|| format!("{at}: no record"))?;
    let paths = |k: &str| -> Result<Vec<String>, String> {
        array(rec, k, at)?
            .iter()
            .map(|p| match p {
                JsonValue::String(s) => Ok(s.clone()),
                other => Err(format!("{at}: record.{k} holds {other:?}")),
            })
            .collect()
    };
    let (num, den) = (paths("num")?, paths("den")?);
    if num.is_empty() {
        return Err(format!("{at}: record.num names no field"));
    }
    let mut x = 1.0;
    for p in &num {
        x *= field(record, p)?;
    }
    for p in &den {
        x /= field(record, p)?;
    }
    let from_record = x * number(rec, "scale", at)? + number(rec, "offset", at)?;
    if !same(from_record, r) {
        return Err(format!(
            "{at}: reference {r} is not the record's {from_record}"
        ));
    }
    let name = text(a, "axis", at)?;
    Ok(format!("{name}=[{lo:.4},{hi:.4}]"))
}

/// Whether the record `record_id` holds the scenario `reference`: the record's own id, one of its
/// scenarios named `<record id>-<test>` (the ASTM records), or the id of one of its `cases` (a
/// study that tested several pans and rooms in one record).
fn record_holds(record: &JsonValue, record_id: &str, reference: &str) -> bool {
    if reference == record_id
        || reference
            .strip_prefix(record_id)
            .is_some_and(|rest| rest.starts_with('-'))
    {
        return true;
    }
    let Some(JsonValue::Array(cases)) = key(record, "cases") else {
        return false;
    };
    cases
        .iter()
        .any(|c| matches!(key(c, "id"), Some(JsonValue::String(id)) if id == reference))
}

/// Check the declaration against `GRADED` and the reference records; on success, one log line
/// per envelope.
fn validate(doc: &JsonValue) -> Result<Vec<String>, String> {
    if text(doc, "schema", "$")? != SCHEMA {
        return Err(format!("schema is not {SCHEMA}"));
    }
    text(doc, "union_rule", "$")?;
    let mut declared = BTreeSet::new();
    let mut lines = Vec::new();
    for (i, e) in array(doc, "envelopes", "$")?.iter().enumerate() {
        let at = format!("envelopes[{i}]");
        let reference = text(e, "reference", &at)?;
        let family = text(e, "family", &at)?;
        let metric = text(e, "metric", &at)?;
        let at = format!("{at} ({reference})");
        if !declared.insert((family.to_owned(), metric.to_owned(), reference.to_owned())) {
            return Err(format!("{at}: declared twice"));
        }
        let record = load(text(e, "record", &at)?)?;
        let record_id = text(&record, "id", "record")?;
        if text(&record, "family", "record")? != family
            || !record_holds(&record, record_id, reference)
        {
            return Err(format!(
                "{at}: its record is {record_id} of {:?}",
                key(&record, "family")
            ));
        }
        let Some(JsonValue::Object(categories)) = key(e, "categories") else {
            return Err(format!("{at}: categories is not an object"));
        };
        // A category covers the tested unit's own value and nothing else: one test is one
        // value, so a second value lends the grade to what no test measured.
        for (name, values) in categories {
            let ok = matches!(values, JsonValue::Array(v) if v.len() == 1
                && v.iter().all(|x| matches!(x, JsonValue::String(s) if !s.is_empty())));
            if !ok {
                return Err(format!(
                    "{at}: category {name} is not the tested unit's one value"
                ));
            }
        }
        let axes = array(e, "axes", &at)?;
        if axes.is_empty() {
            return Err(format!("{at}: no axes"));
        }
        let mut names = BTreeSet::new();
        let mut summary = Vec::new();
        for a in axes {
            let name = text(a, "axis", &at)?;
            let at = format!("{at} axis {name}");
            if !names.insert(name) {
                return Err(format!("{at}: declared twice"));
            }
            summary.push(check_axis(a, &record, &at)?);
        }
        lines.push(format!(
            "case=grade-envelope reference={reference} metric={metric} axes={} categories={}",
            summary.join(","),
            categories.keys().cloned().collect::<Vec<_>>().join(",")
        ));
    }
    let graded: BTreeSet<(String, String, String)> = GRADED
        .iter()
        .map(|g| {
            (
                g.family.to_owned(),
                g.metric.to_owned(),
                g.reference.to_owned(),
            )
        })
        .collect();
    if let Some((_, _, r)) = graded.difference(&declared).next() {
        return Err(format!("no envelope for the grade {r}"));
    }
    if let Some((_, _, r)) = declared.difference(&graded).next() {
        return Err(format!("an envelope for {r}, which no committed grade has"));
    }
    Ok(lines)
}

fn declaration() -> JsonValue {
    load("grade_envelopes.json").expect("the grade-envelope declaration")
}

fn envelopes_mut(doc: &mut JsonValue) -> &mut Vec<JsonValue> {
    match doc {
        JsonValue::Object(m) => match m.get_mut("envelopes") {
            Some(JsonValue::Array(a)) => a,
            _ => panic!("envelopes"),
        },
        _ => panic!("the declaration is an object"),
    }
}

fn first_axis_mut(doc: &mut JsonValue) -> &mut BTreeMap<String, JsonValue> {
    match &mut envelopes_mut(doc)[0] {
        JsonValue::Object(e) => match e.get_mut("axes") {
            Some(JsonValue::Array(axes)) => match &mut axes[0] {
                JsonValue::Object(a) => a,
                _ => panic!("axis"),
            },
            _ => panic!("axes"),
        },
        _ => panic!("envelope"),
    }
}

#[test]
fn every_grade_has_a_declared_envelope_centred_on_its_tested_unit() {
    let lines = validate(&declaration()).unwrap_or_else(|e| panic!("{e}"));
    for line in &lines {
        println!("{line}");
    }
    assert_eq!(lines.len(), GRADED.len());
}

#[test]
fn a_missing_shifted_unsourced_or_widened_envelope_is_refused() {
    let base = declaration();
    let refused = |doc: &JsonValue, case: &str| -> String {
        let err = validate(doc).expect_err(case);
        println!("case=grade-envelope-negative mutation={case} error={err}");
        err
    };

    let mut missing = base.clone();
    let gone = envelopes_mut(&mut missing).remove(0);
    let gone = match key(&gone, "reference") {
        Some(JsonValue::String(r)) => r.clone(),
        other => panic!("{other:?}"),
    };
    assert_eq!(
        refused(&missing, "drop-first-envelope"),
        format!("no envelope for the grade {gone}")
    );

    let mut shifted = base.clone();
    let a = first_axis_mut(&mut shifted);
    let JsonValue::Number(r) = a["reference"] else {
        panic!("reference")
    };
    a.insert("reference".to_owned(), JsonValue::Number(r * 1.1));
    assert!(refused(&shifted, "move-centre").contains("is not its rule's"));

    let mut recentred = base.clone();
    let a = first_axis_mut(&mut recentred);
    let (JsonValue::Number(r), JsonValue::Number(w)) = (&a["reference"], &a["width"]) else {
        panic!("reference and width")
    };
    let (r, w) = (*r * 1.1, *w);
    a.insert("reference".to_owned(), JsonValue::Number(r));
    a.insert("lo".to_owned(), JsonValue::Number(r / w));
    a.insert("hi".to_owned(), JsonValue::Number(r * w));
    assert!(refused(&recentred, "centre-off-the-record").contains("is not the record's"));

    let mut widened = base.clone();
    let a = first_axis_mut(&mut widened);
    let JsonValue::Number(hi) = a["hi"] else {
        panic!("hi")
    };
    a.insert("hi".to_owned(), JsonValue::Number(hi * 2.0));
    assert!(refused(&widened, "widen-beyond-rule").contains("is not its rule's"));

    // Widened consistently: the width, both bounds and the rule's arithmetic agree, so only the
    // declared-width table can refuse it.
    let mut consistent = base.clone();
    let a = first_axis_mut(&mut consistent);
    let (JsonValue::Number(r), JsonValue::Number(w), JsonValue::String(rule)) =
        (&a["reference"], &a["width"], &a["rule"])
    else {
        panic!("reference, width and rule")
    };
    let (r, w2, rule) = (*r, *w * 2.0, rule.clone());
    let (lo, hi) = match rule.as_str() {
        "factor" => (r / w2, r * w2),
        "delta" => (r - w2, r + w2),
        "upto" => (0.0, w2),
        other => panic!("the first axis's rule {other} has no width to widen"),
    };
    a.insert("width".to_owned(), JsonValue::Number(w2));
    a.insert("lo".to_owned(), JsonValue::Number(lo));
    a.insert("hi".to_owned(), JsonValue::Number(hi));
    assert!(refused(&consistent, "widen-consistently").contains("is not a declared"));

    // A category given a second value lends the grade to what no test measured.
    let mut broadened = base.clone();
    let mut added = false;
    for e in envelopes_mut(&mut broadened) {
        if let JsonValue::Object(m) = e
            && let Some(JsonValue::Object(categories)) = m.get_mut("categories")
            && let Some(JsonValue::Array(values)) = categories.values_mut().next()
        {
            values.push(JsonValue::String("anything else".to_owned()));
            added = true;
            break;
        }
    }
    assert!(added, "no envelope has a category");
    assert!(refused(&broadened, "broaden-category").contains("is not the tested unit's one value"));

    let mut unsourced = base.clone();
    first_axis_mut(&mut unsourced).insert(
        "why".to_owned(),
        JsonValue::String("looks about right".to_owned()),
    );
    assert!(refused(&unsourced, "unsourced-width").contains("engineering choice"));

    // An envelope read against another unit's record of its own family.
    let mut misfiled = base.clone();
    let cabinet = "f2140-electric-cabinet-1650w-22ft3";
    for e in envelopes_mut(&mut misfiled) {
        if let JsonValue::Object(m) = e
            && matches!(m.get("reference"), Some(JsonValue::String(r)) if r == cabinet)
        {
            m.insert(
                "record".to_owned(),
                JsonValue::String("astm-f2140/f2140-electric-cabinet-2192w-12ft3.json".to_owned()),
            );
        }
    }
    assert!(
        refused(&misfiled, "another-units-record")
            .contains("its record is f2140-electric-cabinet-2192w-12ft3")
    );

    let mut extra = base.clone();
    let mut copy = envelopes_mut(&mut extra)[0].clone();
    if let JsonValue::Object(e) = &mut copy {
        e.insert(
            "reference".to_owned(),
            JsonValue::String("f1361-electric-fryer-17kw-50lb-not-graded".to_owned()),
        );
    }
    envelopes_mut(&mut extra).push(copy);
    assert!(refused(&extra, "envelope-without-a-grade").contains("which no committed grade has"));
}
