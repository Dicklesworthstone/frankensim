//! Native side of the browser build's parity (bead `frankensim-hzfis.17`).
//!
//! `frankensim kitchen-run` and `frankensim kitchen-whatif` run on the five exemplar kitchens'
//! fixtures in `tests/kitchen_wasm_parity/` (each a request with a production month, a tariff,
//! emission factors and a service, and a change set of two tariff and calendar options). The
//! SHA-256 of every file they write must equal `parity.json`, which
//! `apps/kitchen-lab/tests/run_parity.test.mjs` checks the WASM build's output against: equal
//! digests on both sides mean byte-identical reports. One log line per exemplar (digests, bytes,
//! wall ms); on a mismatch the test prints the digests it computed as `parity.json`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use fs_cli::frustum_parity::sha256_hex;
use fs_cli::kitchen_run::KITCHEN_RUN_REPORT_FILE;
use fs_cli::kitchen_whatif::{KITCHEN_WHATIF_FILE, KITCHEN_WHATIF_HTML};
use fs_scenario::kitchen::{JsonValue, write_canonical_json};

const EXEMPLARS: [&str; 5] = [
    "mall_qsr_400",
    "freestanding_qsr_1450",
    "fast_casual_1100",
    "fine_dining_950",
    "commissary_catering_3200",
];

/// Schema of `parity.json`.
const PARITY_SCHEMA: &str = "frankensim.kitchen_wasm_parity.v1";

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/kitchen_wasm_parity")
}

fn frankensim(args: &[&Path]) {
    let out = Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .args(args)
        .output()
        .expect("run frankensim");
    assert!(
        out.status.success(),
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn file(dir: &Path, name: &str) -> Vec<u8> {
    fs::read(dir.join(name)).unwrap_or_else(|e| panic!("read {name}: {e}"))
}

fn digest(bytes: &[u8]) -> JsonValue {
    JsonValue::String(sha256_hex(bytes))
}

fn size(bytes: &[u8]) -> JsonValue {
    JsonValue::Number(bytes.len() as f64)
}

#[test]
fn native_reports_match_the_digests_the_wasm_build_is_checked_against() {
    let dir = fixtures();
    let out_root = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("kitchen_wasm_parity");
    let mut cases = BTreeMap::new();
    for name in EXEMPLARS {
        let request = dir.join(format!("{name}.request.json"));
        let changes = dir.join(format!("{name}.changes.json"));
        let (run_dir, whatif_dir) = (out_root.join(name).join("run"), out_root.join(name).join("whatif"));
        let started = Instant::now();
        frankensim(&[Path::new("kitchen-run"), &request, &run_dir]);
        let run_ms = started.elapsed().as_millis();
        let started = Instant::now();
        frankensim(&[Path::new("kitchen-whatif"), &request, &changes, &whatif_dir]);
        let whatif_ms = started.elapsed().as_millis();
        let run_json = file(&run_dir, KITCHEN_RUN_REPORT_FILE);
        let whatif_json = file(&whatif_dir, KITCHEN_WHATIF_FILE);
        let html = file(&whatif_dir, KITCHEN_WHATIF_HTML);
        let (req_bytes, changes_bytes) = (fs::read(&request).expect("request"), fs::read(&changes).expect("changes"));
        println!(
            "case=kitchen-wasm-parity side=native exemplar={name} request_sha256={} \
             kitchen_run_sha256={} whatif_sha256={} report_html_sha256={} kitchen_run_bytes={} \
             whatif_bytes={} report_html_bytes={} run_ms={run_ms} whatif_ms={whatif_ms}",
            sha256_hex(&req_bytes),
            sha256_hex(&run_json),
            sha256_hex(&whatif_json),
            sha256_hex(&html),
            run_json.len(),
            whatif_json.len(),
            html.len(),
        );
        let case: BTreeMap<String, JsonValue> = [
            ("request_sha256", digest(&req_bytes)),
            ("changes_sha256", digest(&changes_bytes)),
            ("kitchen_run_sha256", digest(&run_json)),
            ("kitchen_run_bytes", size(&run_json)),
            ("kitchen_whatif_sha256", digest(&whatif_json)),
            ("kitchen_whatif_bytes", size(&whatif_json)),
            ("report_html_sha256", digest(&html)),
            ("report_html_bytes", size(&html)),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
        cases.insert(name.to_owned(), JsonValue::Object(case));
    }
    let parity = JsonValue::Object(
        [
            ("schema".to_owned(), JsonValue::String(PARITY_SCHEMA.to_owned())),
            ("cases".to_owned(), JsonValue::Object(cases)),
        ]
        .into_iter()
        .collect(),
    );
    let computed = write_canonical_json(&parity).expect("encode parity");
    let committed = fs::read_to_string(dir.join("parity.json")).unwrap_or_default();
    if committed.trim_end() != computed {
        println!("BEGIN parity.json\n{computed}\nEND parity.json");
    }
    assert_eq!(
        committed.trim_end(),
        computed,
        "the native reports' digests differ from tests/kitchen_wasm_parity/parity.json"
    );
}
