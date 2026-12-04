//! How the kitchen grade tests pin their committed requests.
//!
//! Each grade test renders the request its model gives now and compares it, number for number at
//! a relative 1e-9, with the committed `<reference>/requests/<id>.request.json`. A scenario that
//! the reference's holdout manifests (`<reference>/manifests/*.json`) mark `holdout` must have its
//! request committed: a missing file fails, naming the scenario and the file. Before this rule a
//! missing or renamed holdout request was skipped, so a model change could move a holdout without
//! any test failing. A calibration scenario may still have no request.
//!
//! Every compared request logs one line: `request=<id> pinned=yes rel_max=<x>` when it matches
//! (`rel_max` is the largest relative difference of any number), `pinned=stale` when it does not,
//! `pinned=no` for a calibration scenario with no committed request.

use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use fs_scenario::kitchen::{JsonValue, parse_canonical_json};

/// The partition (`calibration` or `holdout`) the reference's manifests give scenario `id`.
fn partition(reference: &Path, id: &str) -> Result<Option<String>, String> {
    let dir = reference.join("manifests");
    let entries = match fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("read {}: {e}", dir.display())),
    };
    let mut paths: Vec<_> = entries
        .map(|e| e.map(|e| e.path()))
        .collect::<Result<_, _>>()
        .map_err(|e| format!("read {}: {e}", dir.display()))?;
    paths.sort();
    for path in paths
        .iter()
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
    {
        let raw = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let manifest =
            parse_canonical_json(&raw).map_err(|e| format!("{}: {e:?}", path.display()))?;
        let JsonValue::Object(m) = &manifest else {
            return Err(format!("{}: a manifest is an object", path.display()));
        };
        let Some(JsonValue::Array(scenarios)) = m.get("scenarios") else {
            return Err(format!(
                "{}: a manifest lists its scenarios",
                path.display()
            ));
        };
        for s in scenarios {
            let JsonValue::Object(s) = s else {
                return Err(format!("{}: a scenario is an object", path.display()));
            };
            if let (Some(JsonValue::String(sid)), Some(JsonValue::String(part))) =
                (s.get("id"), s.get("partition"))
                && sid == id
            {
                return Ok(Some(part.clone()));
            }
        }
    }
    Ok(None)
}

/// The largest relative difference between the numbers of two requests, over the paths both have.
fn rel_max(a: &JsonValue, b: &JsonValue) -> f64 {
    match (a, b) {
        (JsonValue::Number(x), JsonValue::Number(y)) if (x - y).abs() > 0.0 => {
            (x - y).abs() / x.abs().max(y.abs())
        }
        (JsonValue::Array(xs), JsonValue::Array(ys)) => xs
            .iter()
            .zip(ys)
            .map(|(x, y)| rel_max(x, y))
            .fold(0.0, f64::max),
        (JsonValue::Object(xs), JsonValue::Object(ys)) => xs
            .iter()
            .filter_map(|(k, x)| ys.get(k).map(|y| rel_max(x, y)))
            .fold(0.0, f64::max),
        _ => 0.0,
    }
}

/// Compare the model's request for scenario `id` (`rendered`, its text) with the one committed
/// under `reference/requests/`. `diff` is the test's own comparison: it lists how the model's
/// request differs from a committed one.
///
/// `Ok(Some(diffs))` when a request is committed (empty when it still matches), `Ok(None)` when
/// none is and the scenario is not a holdout, `Err` when a holdout's request is missing or a file
/// cannot be read.
pub fn pin(
    reference: &Path,
    id: &str,
    rendered: &str,
    diff: impl FnOnce(&JsonValue) -> Vec<String>,
) -> Result<Option<Vec<String>>, String> {
    let path = reference
        .join("requests")
        .join(format!("{id}.request.json"));
    let raw = match fs::read_to_string(&path) {
        Ok(raw) => raw,
        Err(e) if e.kind() == ErrorKind::NotFound => {
            let part = partition(reference, id)?;
            if part.as_deref() == Some("holdout") {
                return Err(format!(
                    "{}: the holdout {id} has no committed request, so nothing pins it; commit \
                     the request printed above",
                    path.display()
                ));
            }
            println!(
                "request={id} pinned=no partition={}",
                part.as_deref().unwrap_or("none")
            );
            return Ok(None);
        }
        Err(e) => return Err(format!("read {}: {e}", path.display())),
    };
    let committed = parse_canonical_json(&raw).map_err(|e| format!("{}: {e:?}", path.display()))?;
    let diffs = diff(&committed);
    if diffs.is_empty() {
        let model = parse_canonical_json(rendered)
            .map_err(|e| format!("the model's request for {id}: {e:?}"))?;
        println!(
            "request={id} pinned=yes rel_max={:.3e}",
            rel_max(&model, &committed)
        );
    } else {
        println!("request={id} pinned=stale differences={}", diffs.len());
    }
    Ok(Some(diffs))
}
