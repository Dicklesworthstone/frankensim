//! Every committed kitchen grade receipt must be reproducible from the files it names.
//!
//! A receipt line in `data/kitchens/grades/<family>/receipt.jsonl` records the `kitchengrade grade`
//! command and host that produced it. This test runs that command again in-process, from the
//! repository root, on the committed request, holdout manifest and reference files, and requires
//! the identical sealed line. A receipt that no committed request reproduces (hand-written, or left
//! behind after a model or reference change) fails here.

use kitchengrade::grade_scenario;
use kitchengrade::json::{JsonValue, parse_json};
use kitchengrade::ledger::verify_ledger_jsonl;
use kitchengrade::request::parse_grade_request;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn ledgers(root: &Path) -> Vec<PathBuf> {
    let dir = root.join("data/kitchens/grades");
    let mut out: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("read {}: {e}", dir.display()))
        .map(|e| e.expect("dir entry").path().join("receipt.jsonl"))
        .filter(|p| p.is_file())
        .collect();
    out.sort();
    out
}

#[test]
fn committed_receipts_regrade_byte_for_byte() {
    let root = repo_root();
    let mut regraded = 0usize;
    for ledger in ledgers(&root) {
        let content = std::fs::read_to_string(&ledger).expect("ledger is UTF-8");
        verify_ledger_jsonl(&content).unwrap_or_else(|e| panic!("{}: {e}", ledger.display()));
        for (i, line) in content
            .lines()
            .enumerate()
            .filter(|(_, l)| !l.trim().is_empty())
        {
            let at = format!("{} line {}", ledger.display(), i + 1);
            let parsed = parse_json(line).unwrap_or_else(|e| panic!("{at}: {e}"));
            let receipt = parsed.as_object().expect("receipt object");
            let text = |key: &str| -> String {
                receipt
                    .get(key)
                    .and_then(JsonValue::as_str)
                    .unwrap_or_else(|| panic!("{at}: no string {key:?}"))
                    .to_string()
            };
            let command: Vec<String> = receipt
                .get("command")
                .and_then(JsonValue::as_array)
                .unwrap_or_else(|| panic!("{at}: no command array"))
                .iter()
                .map(|x| x.as_str().expect("command strings").to_string())
                .collect();
            assert!(
                command.len() >= 3 && command[0] == "kitchengrade" && command[1] == "grade",
                "{at}: receipt was not made by `kitchengrade grade`: {command:?}"
            );
            let request_rel = Path::new(&command[2]);
            assert!(
                request_rel.is_relative(),
                "{at}: the request path must be relative to the repository root"
            );
            let request_path = root.join(request_rel);
            let raw = std::fs::read_to_string(&request_path)
                .unwrap_or_else(|e| panic!("{at}: read {}: {e}", request_path.display()));
            let base = request_path.parent().expect("request directory");
            let request = parse_grade_request(&raw, base, command.clone(), text("host"))
                .unwrap_or_else(|e| panic!("{at}: request refused: {e}"));
            let again = grade_scenario(&request)
                .to_jsonl_line()
                .expect("sealed line");
            assert_eq!(
                again, line,
                "{at}: re-grading {} gives a different receipt",
                command[2]
            );
            regraded += 1;
        }
    }
    println!("re-graded {regraded} committed receipts");
}
