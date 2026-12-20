//! Bitwise-exact control, provenance-class, ledger-registration, and source-audit
//! tests for instrument preset cards (bead `frankensim-rc-1109-root-3gc12.12.3`).

use std::collections::BTreeSet;
use std::f64::consts::PI;
use std::path::Path;

use fs_couple::glottis;
use fs_couple::tract::TractChart;
use fs_couple::turbulence_noise;
use fs_math::det;

const CANONICAL_CLASSES: [&str; 6] = [
    "measured-with-source",
    "derived-from-physics",
    "empirical-whole-instrument-law",
    "borrowed-from-specimen",
    "hand-set",
    "fitted-to-recording",
];

fn assert_bits(actual: f64, expected: f64, label: &str) {
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "{label}: expected {expected:?} (0x{:016x}), got {actual:?} (0x{:016x})",
        expected.to_bits(),
        actual.to_bits()
    );
}

#[test]
fn voice_preset_cards_reproduce_original_constants_bit_for_bit() {
    // Glottis Shadle K3 table (ishizaka-flanagan-1972.preset.tsv)
    let expected_k3 = [
        (0.020e-4_f64, 175.7e5_f64),
        (0.079e-4_f64, 8.7e5_f64),
        (0.318e-4_f64, 0.88e5_f64),
    ];
    for (i, (&(a, k), &(ea, ek))) in glottis::SHADLE_K3_CIRCLE_LC_1CM
        .iter()
        .zip(expected_k3.iter())
        .enumerate()
    {
        assert_bits(a, ea, &format!("shadle_k3[{i}].area"));
        assert_bits(k, ek, &format!("shadle_k3[{i}].k3"));
        assert_bits(
            glottis::shadle_constriction_k3(ea).expect("exact row hit"),
            ek,
            &format!("shadle_constriction_k3({ea})"),
        );
    }

    // Turbulence noise scalars and curves (stevens-shadle-1985.preset.tsv)
    assert_bits(
        *turbulence_noise::RE_CRIT_SONDHI_SCHROETER,
        1700.0,
        "RE_CRIT_SONDHI_SCHROETER",
    );
    assert_bits(
        *turbulence_noise::SHADLE_TUBE_AREA_M2,
        PI * 0.0127_f64 * 0.0127_f64,
        "SHADLE_TUBE_AREA_M2",
    );
    for (st, db) in [(0.1_f64, 62.0_f64), (0.4, 62.5), (3.0, 57.5), (73.0, 14.0)] {
        let expected_k = det::exp((db - 120.0) * (core::f64::consts::LN_10 / 20.0));
        let actual_k = turbulence_noise::constriction_k(st).expect("in-range St");
        assert!(
            (actual_k - expected_k).abs() <= 1e-15 * expected_k.abs().max(1.0),
            "constriction_k({st}): expected {expected_k:?}, got {actual_k:?}"
        );
    }
    assert!(turbulence_noise::constriction_k(0.099).is_none());
    assert!(turbulence_noise::constriction_k(73.1).is_none());

    // Stevens/Shadle upper curve check at printed anchor & endpoints
    let u = 1.0e-4_f64;
    let a = 1.0e-5_f64;
    let (u_cgs, a_cgs) = (u * 1.0e6, a * 1.0e4);
    let scale =
        20.0 * (3.0 * det::ln(u_cgs) - 2.5 * det::ln(a_cgs)) / core::f64::consts::LN_10 - 212.0;
    for (f_hz, db) in [
        (550.0_f64, 32.98_f64),
        (1000.0, 33.19),
        (4000.0, 22.66),
        (10000.0, 7.96),
    ] {
        let level = turbulence_noise::stevens_shadle_level_db(f_hz, u, a).expect("in-range f");
        assert!(
            (level - (db + scale)).abs() < 1e-12,
            "stevens_shadle_level_db({f_hz}): expected {}, got {level}",
            db + scale
        );
    }

    // Assaneo 2011 10-tube vowel charts (assaneo-2011-vowels.preset.tsv)
    let expected_a_d: [f64; 10] = [1.00, 0.72, 0.62, 1.58, 2.03, 2.48, 2.46, 2.49, 2.84, 2.89];
    let expected_u_d: [f64; 10] = [1.23, 2.74, 0.40, 1.64, 1.70, 2.09, 1.79, 1.70, 1.85, 2.04];
    for (chart, total_cm, diameters) in [
        (TractChart::assaneo_a(), 16.4_f64, expected_a_d),
        (TractChart::assaneo_u(), 17.4_f64, expected_u_d),
    ] {
        let sections = chart.sections();
        assert_eq!(sections.len(), 10);
        let expected_len = total_cm / 100.0 / 10.0;
        for (idx, (sec, d_cm)) in sections.iter().zip(diameters.iter()).enumerate() {
            let r_m = d_cm / 200.0;
            let expected_area = PI * r_m * r_m;
            assert_bits(sec.area_m2, expected_area, &format!("vowel[{idx}].area"));
            assert_bits(sec.length_m, expected_len, &format!("vowel[{idx}].length"));
        }
    }
}

#[test]
fn all_five_instrument_preset_cards_have_valid_schema_and_canonical_provenance() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root");

    let cards = [
        "data/instruments/descriptions/piano/steinway-d-rt0425.preset.tsv",
        "data/instruments/descriptions/kit/salamander-kit.preset.tsv",
        "data/instruments/descriptions/voice/ishizaka-flanagan-1972.preset.tsv",
        "data/instruments/descriptions/voice/stevens-shadle-1985.preset.tsv",
        "data/instruments/descriptions/voice/assaneo-2011-vowels.preset.tsv",
    ];

    let mut piano_wrapped_midis = BTreeSet::new();

    for rel in cards {
        let text = std::fs::read_to_string(repo_root.join(rel))
            .unwrap_or_else(|e| panic!("failed to read {rel}: {e}"));
        let mut lines = text.lines();
        assert_eq!(
            lines.next(),
            Some("frankensim.instrument-preset.v1"),
            "{rel}: bad magic line"
        );
        assert_eq!(
            lines.next(),
            Some("section\tkey\tvalue\tunit\tprovenance_class\tsource\tnotes"),
            "{rel}: bad column header"
        );
        let mut row_count = 0usize;
        for (line_no, line) in lines.enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            assert_eq!(
                cols.len(),
                7,
                "{rel}:{}: expected 7 tab columns, got {}",
                line_no + 3,
                cols.len()
            );
            assert!(
                CANONICAL_CLASSES.contains(&cols[4]),
                "{rel}:{}: non-canonical provenance class `{}`",
                line_no + 3,
                cols[4]
            );
            assert!(
                !cols[5].trim().is_empty(),
                "{rel}:{}: empty source column",
                line_no + 3
            );
            assert!(
                !cols[6].trim().is_empty(),
                "{rel}:{}: empty notes column",
                line_no + 3
            );
            if rel.ends_with("steinway-d-rt0425.preset.tsv") && cols[0] == "wrapped_string" {
                let midi: u8 = cols[1].parse().expect("valid MIDI key");
                piano_wrapped_midis.insert(midi);
            }
            row_count += 1;
        }
        assert!(row_count >= 3, "{rel}: suspiciously few rows ({row_count})");
    }

    assert_eq!(
        piano_wrapped_midis.len(),
        84,
        "piano preset card must cover all 84 RT-0425 wrapped strings (MIDI 24..=107)"
    );
    assert_eq!(*piano_wrapped_midis.first().unwrap(), 24);
    assert_eq!(*piano_wrapped_midis.last().unwrap(), 107);
}

#[test]
fn provenance_table_discloses_specimen_mismatches_and_links_replacement_beads() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root");
    let table_path = repo_root.join("data/instruments/provenance-table.json");
    let table_text = std::fs::read_to_string(&table_path).expect("read provenance-table.json");

    // Verify all 6 canonical provenance classes and all 6 required specimen mismatches.
    for class in CANONICAL_CLASSES {
        assert!(
            table_text.contains(&format!("\"{class}\"")),
            "provenance-table.json must declare canonical class `{class}`"
        );
    }
    for family in ["piano", "guitar", "horn", "drum-kit", "timpani", "voice"] {
        assert!(
            table_text.contains(&format!("\"family\": \"{family}\"")),
            "provenance-table.json must disclose specimen mismatch for `{family}`"
        );
    }
    assert!(
        table_text.contains("Steinway Model B") && table_text.contains("Steinway Model D"),
        "piano Model D vs Iowa MIS Model B specimen mismatch must be explicitly stated"
    );

    // Every referenced unknowns_path and card_path must exist on disk.
    for line in table_text.lines() {
        let trimmed = line.trim();
        for key in ["\"unknowns_path\": \"", "\"card_path\": \""] {
            if let Some(rest) = trimmed.strip_prefix(key) {
                let path = rest.trim_end_matches(',').trim_end_matches('"');
                assert!(
                    repo_root.join(path).is_file(),
                    "provenance-table.json references missing file `{path}`"
                );
            }
        }
    }

    // Every hand-set, borrowed-from-specimen, or fitted-to-recording entry must link a replacement bead.
    let entries_section = table_text
        .split("\"entries\": [")
        .nth(1)
        .expect("missing entries array");
    let mut entry_count = 0usize;
    let mut linked_count = 0usize;
    for block in entries_section.split('{').skip(1) {
        let prov = block
            .lines()
            .find_map(|l| l.trim().strip_prefix("\"provenance_class\": \""))
            .map(|s| s.trim_end_matches(',').trim_end_matches('"'))
            .expect("entry missing provenance_class");
        assert!(
            CANONICAL_CLASSES.contains(&prov),
            "entry has non-canonical class `{prov}`"
        );
        let repl_line = block
            .lines()
            .find(|l| l.trim().starts_with("\"replacement_bead\":"))
            .expect("entry missing replacement_bead");
        if matches!(
            prov,
            "hand-set" | "borrowed-from-specimen" | "fitted-to-recording"
        ) {
            assert!(
                repl_line.contains("\"frankensim-"),
                "entry with class `{prov}` must link a real replacement bead, got: {repl_line}"
            );
            linked_count += 1;
        }
        entry_count += 1;
    }
    assert!(
        entry_count >= 20,
        "expected >= 20 provenance entries, got {entry_count}"
    );
    assert!(
        linked_count >= 10,
        "expected >= 10 bead-linked rows, got {linked_count}"
    );

    // Every new card and provenance-table.json must be registered in data/instruments/ledger.tsv.
    let ledger = std::fs::read_to_string(repo_root.join("data/instruments/ledger.tsv"))
        .expect("read data/instruments/ledger.tsv");
    for artifact in [
        "table:data/instruments/provenance-table.json",
        "table:data/instruments/descriptions/piano/steinway-d-rt0425.preset.tsv",
        "table:data/instruments/descriptions/kit/salamander-kit.preset.tsv",
        "table:data/instruments/descriptions/voice/ishizaka-flanagan-1972.preset.tsv",
        "table:data/instruments/descriptions/voice/stevens-shadle-1985.preset.tsv",
        "table:data/instruments/descriptions/voice/assaneo-2011-vowels.preset.tsv",
    ] {
        assert!(
            ledger.contains(artifact),
            "data/instruments/ledger.tsv missing registration for `{artifact}`"
        );
    }
}

#[test]
fn engine_sources_contain_no_hardcoded_piano_voice_or_kit_preset_tables() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root");

    let audits: [(&str, &[&str]); 6] = [
        (
            "crates/fs-couple/blocks/impact_strings/course_cards.rs",
            &["const WRAPPED:", "const E: f64", "2.02e11", "0.015"],
        ),
        (
            "crates/fs-couple/blocks/impact_strings/ribbed_panel.rs",
            &["\"damping,0.015\\n\""],
        ),
        (
            "crates/fs-couple/src/tract.rs",
            &[
                "const ASSANEO_A_DIAMETERS_CM",
                "const ASSANEO_U_DIAMETERS_CM",
                "const ASSANEO_A_LENGTH_CM",
                "const ASSANEO_U_LENGTH_CM",
            ],
        ),
        (
            "crates/fs-couple/src/glottis.rs",
            &[
                "const ETA_K_PER_M2",
                "const ETA_H_PER_M2",
                "const CONTACT_STIFFNESS_RATIO",
                "175.7e5",
            ],
        ),
        (
            "crates/fs-couple/src/turbulence_noise.rs",
            &[
                "const OLDHAM_UKPOHO_TREND",
                "const STEVENS_SHADLE_UPPER",
                "const STEVENS_SHADLE_ANCHOR_DB",
                "const STEVENS_SHADLE_BAND_HZ",
            ],
        ),
        (
            "crates/fs-vkplate/src/kit.rs",
            &[
                "const MYLAR:",
                "const CARD_DRUMS:",
                "const PRESET_HICKORY:",
                "const FITTED_STICK_LOSS_S_M:",
                "0.0507",
            ],
        ),
    ];

    for (rel, forbidden_list) in audits {
        let src = std::fs::read_to_string(repo_root.join(rel))
            .unwrap_or_else(|e| panic!("read {rel}: {e}"));
        for &forbidden in forbidden_list {
            assert!(
                !src.contains(forbidden),
                "{rel} must not contain hardcoded preset literal `{forbidden}`"
            );
        }
    }
}
