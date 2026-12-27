//! CLI tests that no output calls something safe or blind without a measured source:
//! 1. `frankensim system barrier-check` refuses every rule and says why.
//! 2. `frankensim vv-harvest --closed-form-check` compares solvers with formulas, and its
//!    card is neither compliant nor verified.
//! 3. `vv-scorecard` still counts no Level-D case.

#![forbid(unsafe_code)]

use std::path::PathBuf;

use fs_cli::exit;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "frankensim-sos-blind-cli-{tag}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

/// Run the command in process, print what it said, and return the exit code and text.
fn cli(args: &[&str]) -> (u8, String) {
    let out = fs_cli::run(args.iter().map(ToString::to_string));
    let said = format!("{}{}", out.stdout, out.stderr);
    println!(
        "{} -> exit {}: {}",
        args.join(" "),
        out.exit_code,
        said.trim_end()
    );
    (out.exit_code, said)
}

fn assert_lacks(text: &str, words: &[&str]) {
    let lower = text.to_ascii_lowercase();
    for word in words {
        assert!(!lower.contains(word), "output says `{word}`: {text}");
    }
}

#[test]
fn every_barrier_rule_is_refused_with_its_reasons() {
    for (rule, input, reason) in [
        (
            "kitchen-ptfe-260c",
            ["--temp-c", "20"],
            "rejects a pan at 20 C (h = -8.20",
        ),
        (
            "kitchen-ptfe-260c",
            ["--temp-c", "215"],
            "no source is recorded",
        ),
        (
            "kitchen-ptfe-260c",
            ["--temp-c", "270"],
            "no source is recorded",
        ),
        (
            "piano-gold-string-uts",
            ["--stress-mpa", "0"],
            "rejects a slack string",
        ),
        (
            "piano-gold-string-uts",
            ["--stress-mpa", "1500"],
            "rejects a slack string",
        ),
        (
            "wright-flyer-stall-ground",
            ["--state", "0.1,0.1"],
            "no physical scale",
        ),
        (
            "steam-turbine-overspeed",
            ["--state", "0.1,0.1"],
            "no physical scale",
        ),
    ] {
        for json in [false, true] {
            let mut args = vec!["system", "barrier-check", rule, input[0], input[1]];
            if json {
                args.insert(0, "--json");
            }
            let (code, said) = cli(&args);
            assert_eq!(code, exit::REFUSED, "{said}");
            assert!(said.contains("system-barrier-withheld"), "{said}");
            assert!(said.contains(reason), "{said}");
            assert_lacks(&said, &["safe", "verdict"]);
        }
    }

    // A card made from a refused rule gives no verdict on the pan.
    let (code, card) = cli(&[
        "--json",
        "--explain-level",
        "2",
        "system",
        "barrier-check",
        "kitchen-ptfe-260c",
        "--temp-c",
        "20",
    ]);
    assert_eq!(code, exit::REFUSED);
    assert_lacks(&card, &["violated", "compliant", "satisfied"]);

    let (code, help) = cli(&["system", "--help"]);
    assert_eq!(code, exit::SUCCESS);
    assert!(!help.contains("barrier"), "{help}");
    for args in [
        &["system", "barrier-check", "--help"][..],
        &["system", "barrier-check", "--list"],
        &["--json", "system", "barrier-check", "--list"],
    ] {
        let (code, said) = cli(args);
        assert_eq!(code, exit::SUCCESS);
        assert!(said.to_ascii_lowercase().contains("withheld"), "{said}");
        assert_lacks(&said, &["safe"]);
    }
}

#[test]
fn scorecard_counts_no_blind_dataset() {
    let scorecard = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../vv-scorecard.json"),
    )
    .expect("read vv-scorecard.json");
    let levels = scorecard
        .split_once("\"datasets_by_level\"")
        .and_then(|(_, rest)| rest.split_once('}'))
        .map(|(levels, _)| levels.split_whitespace().collect::<String>())
        .expect("datasets_by_level");
    println!("datasets_by_level{levels}");
    assert!(levels.contains("\"D\":0"), "{levels}");
}

#[test]
fn closed_form_check_is_level_a_and_its_card_claims_nothing_more() {
    let dir = temp_dir("closed_form");
    let ledger = dir.join("check.db").to_string_lossy().into_owned();
    let out_json = dir.join("check.json").to_string_lossy().into_owned();
    let run = |prefix: &[&str]| {
        let mut args = prefix.to_vec();
        args.extend([
            "vv-harvest",
            "--closed-form-check",
            "--ledger",
            &ledger,
            "--out",
            &out_json,
        ]);
        cli(&args)
    };

    let (code, said) = run(&["--json"]);
    assert_eq!(code, exit::SUCCESS, "{said}");
    for expected in [
        "\"evidence_level\":\"A\"",
        "\"compared_with\":\"exact formulas, not measurements\"",
        "\"rows_within\":5,\"rows_total\":5",
        "\"checker\":\"pass\"",
    ] {
        assert!(said.contains(expected), "missing {expected}: {said}");
    }
    let saved = std::fs::read_to_string(&out_json).expect("report written");
    assert!(saved.contains("\"frankensim.cli.cooling-code-check.v1\""));
    assert!(saved.contains("Nu = 48/11"));
    // The temp folder's name holds the word blind, so look at the report, not its path.
    assert_lacks(&saved, &["blind", "verified", "compliant"]);

    for level in ["0", "1", "2"] {
        let (code, card) = run(&["--explain-level", level]);
        assert_eq!(code, exit::SUCCESS, "{card}");
        assert_lacks(&card, &["compliant", "verified", "satisfied"]);
        assert!(card.to_ascii_lowercase().contains("not assessed"), "{card}");
    }

    // The former name says where the check went.
    let (code, said) = cli(&["vv-harvest", "--blind-exam"]);
    assert_eq!(code, exit::REFUSED);
    assert!(said.contains("--closed-form-check"), "{said}");
    assert!(said.contains("not measurements"), "{said}");
}
