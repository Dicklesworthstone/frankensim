//! Shared build-time compact table generator for `fs-cli` and `apps/kitchen-lab/engine-run`
//! (bead `frankensim-hzfis.17`).
//!
//! Emits two small static Rust tables into `OUT_DIR` directly from the canonical repository data
//! files so neither native nor WASM builds have to embed the full 35.8 KiB equipment TSV or the
//! 49.5 KiB annotated `grade_envelopes.json` prose:
//! - `kitchen_type1_table.rs`: sorted `&[(&str, bool)]` mapping archetype id -> Type I hood flag.
//! - `kitchen_grade_envelopes.rs`: static `&[GradeEnvelope]` with bit-exact `f64` axis bounds.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::json_read::JsonValue;

pub(crate) fn generate_kitchen_tables(repo_root: &Path, out_dir: &Path) {
    generate_type1_table(repo_root, out_dir);
    generate_grade_envelopes(repo_root, out_dir);
}

fn push_rust_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{{{:x}}}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_if_changed(path: &Path, content: &str) {
    if fs::read_to_string(path).ok().as_deref() == Some(content) {
        return;
    }
    fs::write(path, content).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
}

fn generate_type1_table(repo_root: &Path, out_dir: &Path) {
    let tsv_path = repo_root.join("assets/kitchens/specs/equipment_dimensions.tsv");
    println!("cargo:rerun-if-changed={}", tsv_path.display());
    let text = fs::read_to_string(&tsv_path)
        .unwrap_or_else(|e| panic!("read {}: {e}", tsv_path.display()));
    let mut entries: BTreeMap<&str, bool> = BTreeMap::new();
    for line in text.lines().skip(1) {
        let cols: Vec<&str> = line.split('\t').collect();
        let Some(&ports) = cols.get(10) else {
            continue;
        };
        let type1 = ports
            .split(';')
            .any(|p| p == "exhaust:TypeI" || p.starts_with("exhaust:TypeI:"));
        entries.insert(cols[0], type1);
    }
    let mut out = String::from("const KITCHEN_TYPE1_TABLE: &[(&str, bool)] = &[\n");
    for (id, type1) in entries {
        out.push_str("    (");
        push_rust_str(&mut out, id);
        let _ = writeln!(out, ", {type1}),");
    }
    out.push_str("];\n");
    write_if_changed(&out_dir.join("kitchen_type1_table.rs"), &out);
}

fn generate_grade_envelopes(repo_root: &Path, out_dir: &Path) {
    let json_path = repo_root.join("data/kitchens/references/grade_envelopes.json");
    println!("cargo:rerun-if-changed={}", json_path.display());
    let text = fs::read_to_string(&json_path)
        .unwrap_or_else(|e| panic!("read {}: {e}", json_path.display()));
    let doc = JsonValue::parse(&text)
        .unwrap_or_else(|e| panic!("parse {}: {e}", json_path.display()));
    let list = doc
        .get("envelopes")
        .and_then(JsonValue::as_array)
        .expect("grade_envelopes.json: missing envelopes array");

    let mut out = String::from("const KITCHEN_GRADE_ENVELOPES: &[GradeEnvelope] = &[\n");
    for env in list {
        let reference = env
            .str_field("reference")
            .expect("grade_envelopes.json: envelope missing reference");
        let family = env
            .str_field("family")
            .expect("grade_envelopes.json: envelope missing family");
        let metric = env
            .str_field("metric")
            .expect("grade_envelopes.json: envelope missing metric");
        let axes = env
            .get("axes")
            .and_then(JsonValue::as_array)
            .unwrap_or_else(|| panic!("{reference}: missing axes"));
        let cats = env
            .get("categories")
            .and_then(JsonValue::as_object)
            .unwrap_or_else(|| panic!("{reference}: missing categories"));
        // Canonical key order matching `BTreeMap<String, JsonValue>` iteration.
        let mut sorted_cats: Vec<(&str, &JsonValue)> =
            cats.iter().map(|(k, v)| (k.as_str(), v)).collect();
        sorted_cats.sort_by(|a, b| a.0.cmp(b.0));

        let _ = writeln!(out, "    GradeEnvelope {{");
        out.push_str("        reference: ");
        push_rust_str(&mut out, reference);
        out.push_str(",\n        family: ");
        push_rust_str(&mut out, family);
        out.push_str(",\n        metric: ");
        push_rust_str(&mut out, metric);
        out.push_str(",\n        bounds: &[\n");
        for axis in axes {
            let name = axis
                .str_field("axis")
                .unwrap_or_else(|| panic!("{reference}: axis missing name"));
            let lo = axis
                .f64_field("lo")
                .unwrap_or_else(|| panic!("{reference}: axis {name} missing lo"));
            let hi = axis
                .f64_field("hi")
                .unwrap_or_else(|| panic!("{reference}: axis {name} missing hi"));
            out.push_str("            (");
            push_rust_str(&mut out, name);
            let _ = writeln!(
                out,
                ", f64::from_bits({:#018x}), f64::from_bits({:#018x})),",
                lo.to_bits(),
                hi.to_bits(),
            );
        }
        out.push_str("        ],\n");
        out.push_str("        categories: &[\n");
        for (cat_name, values_val) in sorted_cats {
            let values = values_val
                .as_array()
                .unwrap_or_else(|| panic!("{reference}: category {cat_name} not array"));
            out.push_str("            (");
            push_rust_str(&mut out, cat_name);
            out.push_str(", &[");
            for (idx, v) in values.iter().enumerate() {
                let s = v
                    .as_str()
                    .unwrap_or_else(|| panic!("{reference}: category {cat_name} non-string"));
                if idx > 0 {
                    out.push_str(", ");
                }
                push_rust_str(&mut out, s);
            }
            out.push_str("]),\n");
        }
        out.push_str("        ],\n");
        out.push_str("    },\n");
    }
    out.push_str("];\n");
    write_if_changed(&out_dir.join("kitchen_grade_envelopes.rs"), &out);
}
