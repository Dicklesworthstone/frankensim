//! Shared ingestion for numerical queries on ASHRAE 205 JSON examples.

use crate::cli_output::MAX_PROJECT_BYTES;
use crate::json_read::JsonValue as Json;
use std::ffi::OsStr;
use std::fs::File;
use std::io::Read;

pub(crate) fn read(file: &OsStr) -> Result<(Json, fs_blake3::ContentHash), String> {
    let mut text = String::new();
    File::open(file)
        .and_then(|f| f.take(MAX_PROJECT_BYTES + 1).read_to_string(&mut text))
        .map_err(|e| e.to_string())?;
    if text.len() as u64 > MAX_PROJECT_BYTES {
        return Err("ASHRAE 205 document exceeds the CLI byte limit".into());
    }
    let root = Json::parse(&text).map_err(|e| e.to_string())?;
    Ok((root, fs_blake3::hash_bytes(text.as_bytes())))
}

pub(crate) fn check_schema(root: &Json, schema: &str) -> Result<(), String> {
    let metadata = |key| root.path(&["metadata", key]).and_then(Json::as_str);
    if metadata("data_model") != Some("ASHRAE_205")
        || metadata("schema") != Some(schema)
        || metadata("schema_version") != Some("2.0.0")
    {
        return Err(format!("expected ASHRAE_205 {schema} schema version 2.0.0"));
    }
    Ok(())
}

pub(crate) fn disclaimer(root: &Json) -> Result<&str, String> {
    match root.path(&["metadata", "disclaimer"]) {
        None => Ok(""),
        Some(Json::Str(s)) => Ok(s),
        Some(_) => Err("expected a text metadata.disclaimer".into()),
    }
}

fn column<'a>(object: &'a Json, key: &str) -> Result<&'a [Json], String> {
    object
        .get(key)
        .and_then(Json::as_array)
        .filter(|v| !v.is_empty() && v.len() <= 4096)
        .ok_or_else(|| format!("expected 1 to 4096 entries in {key}"))
}

// Parse stage identifiers before conversion to f64 can round a fraction to a valid stage.
pub(crate) fn stages(grid: &Json, key: &str) -> Result<Vec<u32>, String> {
    column(grid, key)?
        .iter()
        .map(|v| {
            v.number_raw()
                .and_then(|s| s.parse::<u32>().ok())
                .ok_or_else(|| format!("expected integer {key} entries"))
        })
        .collect()
}

pub(crate) fn numbers(object: &Json, key: &str) -> Result<Vec<f64>, String> {
    column(object, key)?
        .iter()
        .map(|v| {
            v.as_f64()
                .ok_or_else(|| format!("expected numbers in {key}"))
        })
        .collect()
}

pub(crate) fn states(lookup: &Json) -> Result<Vec<&str>, String> {
    column(lookup, "operation_state")?
        .iter()
        .map(|s| {
            s.as_str()
                .ok_or_else(|| "expected operation_state strings".into())
        })
        .collect()
}
