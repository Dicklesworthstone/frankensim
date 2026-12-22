//! Committed instrument grade ledger and held-out split verification
//! (bead `frankensim-rc-1109-root-3gc12.12.4`).

use std::fs;
use std::path::{Path, PathBuf};

use fs_vvreg::grade_ledger::{
    FamilyBadge, GRADE_LEDGER_LOCATOR, HELD_OUT_SPLITS_LOCATOR, MIN_HELD_OUT_FRACTION, NoteSplit,
    VariantStatus, parse_grade_ledger, parse_held_out_splits, summarize_families,
};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_owned()
}

#[test]
fn committed_grade_ledger_and_held_out_splits_validate_and_compute_badges() {
    let root = repo_root();
    let splits_text =
        fs::read_to_string(root.join(HELD_OUT_SPLITS_LOCATOR)).expect("read held-out-notes.json");
    let ledger_text =
        fs::read_to_string(root.join(GRADE_LEDGER_LOCATOR)).expect("read grade-ledger.jsonl");

    let splits = parse_held_out_splits(&splits_text).expect("held-out splits must parse cleanly");
    assert!(
        splits.families.len() >= 25,
        "expected >= 25 families in held-out splits, got {}",
        splits.families.len()
    );
    for (fam, spec) in &splits.families {
        if spec.graded_note_count >= 2 {
            let frac = spec.held_out.len() as f64 / spec.graded_note_count as f64;
            assert!(
                frac >= MIN_HELD_OUT_FRACTION,
                "family `{fam}` held-out share {frac:.3} < {MIN_HELD_OUT_FRACTION}"
            );
        }
    }

    let rows = parse_grade_ledger(&ledger_text, &splits)
        .expect("committed grade-ledger.jsonl must validate with zero errors");
    assert!(
        rows.len() >= 2000,
        "expected full kept + superseded variant history (>= 2000 rows), got {}",
        rows.len()
    );

    let kept_count = rows
        .iter()
        .filter(|r| r.variant_status == VariantStatus::Kept)
        .count();
    let superseded_count = rows
        .iter()
        .filter(|r| r.variant_status == VariantStatus::Superseded)
        .count();
    let held_out_kept = rows
        .iter()
        .filter(|r| r.variant_status == VariantStatus::Kept && r.split == NoteSplit::HeldOut)
        .count();
    assert!(kept_count >= 150, "expected >= 150 kept rows, got {kept_count}");
    assert!(
        superseded_count >= 1800,
        "expected >= 1800 superseded variant rows, got {superseded_count}"
    );
    assert!(
        held_out_kept >= 40,
        "expected >= 40 held-out graded notes across families, got {held_out_kept}"
    );

    let summaries = summarize_families(&rows);
    // A family with nothing graded yet has set-aside notes only.
    let graded = splits.families.values().filter(|spec| spec.graded_note_count > 0);
    assert_eq!(summaries.len(), graded.count());
    for (fam, summary) in &summaries {
        assert_eq!(
            summary.all.notes,
            summary.tuned.notes + summary.held_out.notes,
            "family `{fam}` tuned + held_out note counts must sum to total"
        );
        assert_eq!(
            summary.all.inside,
            summary.tuned.inside + summary.held_out.inside,
            "family `{fam}` inside measures must partition cleanly between tuned and held_out"
        );
        assert_eq!(
            summary.all.outside,
            summary.tuned.outside + summary.held_out.outside,
            "family `{fam}` outside measures must partition cleanly between tuned and held_out"
        );
        assert_ne!(
            summary.badge,
            FamilyBadge::Ungraded,
            "graded family `{fam}` should compute a concrete badge"
        );
    }
}

#[test]
fn grade_ledger_validator_refuses_tampered_verdicts_and_insufficient_held_out() {
    let valid_splits = r#"{
        "schema": "frankensim.instrument-held-out-splits.v1",
        "min_held_out_fraction": 0.25,
        "families": {
            "testfam": {
                "graded_note_count": 2,
                "tuned": ["A3"],
                "held_out": ["G4"],
                "predeclared_future_held_out": []
            }
        }
    }"#;
    let splits = parse_held_out_splits(valid_splits).expect("valid splits");

    let tuned_row = r#"{"schema":"frankensim.instrument-grade-ledger.v1","row_id":"testfam/A3/current","family":"testfam","note_id":"A3","note":"A3","dynamic":"mf","split":"tuned","variant_status":"kept","variant_id":"current","graded_utc":"2026-11-25T00:00:00Z","rendered_utc":"2026-11-25T00:00:00Z","commit":"abc1234","description_hash":"deadbeef","card_hashes":{"card.tsv":"cafebabe"},"binary_id":"music_render@abc1234","grader_version":"decompose-4/instrgrade-7","reference_id":"ref-0","measures":[{"id":"spec_db","unit":"dB","gap":3.0,"ruler_values":[4.0,6.0],"ruler_strict_values":[4.0],"ruler_max":6.0,"ruler_strict_max":4.0,"inside_loose":true,"inside_strict":true}],"tally":{"measures":1,"loose":{"inside":1,"outside":0,"no_ruler":0},"strict":{"inside":1,"outside":0,"no_ruler":0}}}"#;
    let held_row = r#"{"schema":"frankensim.instrument-grade-ledger.v1","row_id":"testfam/G4/current","family":"testfam","note_id":"G4","note":"G4","dynamic":"mf","split":"held_out","variant_status":"kept","variant_id":"current","graded_utc":"2026-11-25T00:00:00Z","rendered_utc":"2026-11-25T00:00:00Z","commit":"abc1234","description_hash":"deadbeef","card_hashes":{"card.tsv":"cafebabe"},"binary_id":"music_render@abc1234","grader_version":"decompose-4/instrgrade-7","reference_id":"ref-1","measures":[{"id":"spec_db","unit":"dB","gap":5.0,"ruler_values":[4.0,6.0],"ruler_strict_values":[4.0],"ruler_max":6.0,"ruler_strict_max":4.0,"inside_loose":true,"inside_strict":false}],"tally":{"measures":1,"loose":{"inside":1,"outside":0,"no_ruler":0},"strict":{"inside":0,"outside":1,"no_ruler":0}}}"#;
    let complete = format!("{tuned_row}\n{held_row}");
    let parsed = parse_grade_ledger(&complete, &splits).expect("valid rows");
    assert_eq!(parsed.len(), 2);
    let summary = summarize_families(&parsed);
    // Loose is Close (2/2), strict is Mixed (1/2), so combined badge is Mixed.
    assert_eq!(summary["testfam"].badge, FamilyBadge::Mixed);
    assert_eq!(summary["testfam"].tuned.notes, 1);
    assert_eq!(summary["testfam"].held_out.notes, 1);
    assert_eq!(summary["testfam"].held_out.badge, FamilyBadge::Off);

    // 1. Omitting a declared held-out note from the ledger must be refused.
    assert!(parse_grade_ledger(tuned_row, &splits).is_err());

    // 2. Tampered inside_loose verdict must be refused.
    let tampered = format!(
        "{tuned_row}\n{}",
        held_row.replace("\"inside_loose\":true", "\"inside_loose\":false")
    );
    assert!(parse_grade_ledger(&tampered, &splits).is_err());

    // 3. Wrong split label relative to held-out-notes.json must be refused.
    let wrong_split = format!(
        "{tuned_row}\n{}",
        held_row.replace("\"split\":\"held_out\"", "\"split\":\"tuned\"")
    );
    assert!(parse_grade_ledger(&wrong_split, &splits).is_err());

    // 4. Duplicate row_id must be refused.
    let dup = format!("{complete}\n{held_row}");
    assert!(parse_grade_ledger(&dup, &splits).is_err());

    // 5. Duplicate measure id inside a row must be refused.
    let dup_measure = format!(
        "{tuned_row}\n{}",
        held_row
            .replace(
                "\"measures\":[{\"id\":\"spec_db\",\"unit\":\"dB\",\"gap\":5.0,\"ruler_values\":[4.0,6.0],\"ruler_strict_values\":[4.0],\"ruler_max\":6.0,\"ruler_strict_max\":4.0,\"inside_loose\":true,\"inside_strict\":false}]",
                "\"measures\":[{\"id\":\"spec_db\",\"unit\":\"dB\",\"gap\":5.0,\"ruler_values\":[4.0,6.0],\"ruler_strict_values\":[4.0],\"ruler_max\":6.0,\"ruler_strict_max\":4.0,\"inside_loose\":true,\"inside_strict\":false},{\"id\":\"spec_db\",\"unit\":\"dB\",\"gap\":5.0,\"ruler_values\":[4.0,6.0],\"ruler_strict_values\":[4.0],\"ruler_max\":6.0,\"ruler_strict_max\":4.0,\"inside_loose\":true,\"inside_strict\":false}]"
            )
            .replace("\"measures\":1", "\"measures\":2")
            .replace("\"inside\":1", "\"inside\":2")
            .replace("\"outside\":1", "\"outside\":2")
    );
    assert!(parse_grade_ledger(&dup_measure, &splits).is_err());

    // 6. Negative gap must be refused.
    let neg_gap = format!(
        "{tuned_row}\n{}",
        held_row.replace("\"gap\":5.0", "\"gap\":-1.0")
    );
    assert!(parse_grade_ledger(&neg_gap, &splits).is_err());

    // 7. Duplicate JSON object key must be refused.
    let dup_key = format!(
        "{tuned_row}\n{}",
        held_row.replace("\"inside_loose\":true", "\"inside_loose\":false,\"inside_loose\":true")
    );
    assert!(parse_grade_ledger(&dup_key, &splits).is_err());

    // 8. Held-out fraction below 25% (1 of 5 = 20%) must be refused.
    let bad_splits = r#"{
        "schema": "frankensim.instrument-held-out-splits.v1",
        "min_held_out_fraction": 0.25,
        "families": {
            "testfam": {
                "graded_note_count": 5,
                "tuned": ["A3", "B3", "C4", "E4"],
                "held_out": ["G4"],
                "predeclared_future_held_out": []
            }
        }
    }"#;
    assert!(parse_held_out_splits(bad_splits).is_err());
}
