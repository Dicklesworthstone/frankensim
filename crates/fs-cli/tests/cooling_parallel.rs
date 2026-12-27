//! Actual cooling child processes, not a substitute numerical callback.
#[path = "../src/json_read.rs"]
mod json;
#[path = "cooling_parallel/qmc.rs"]
mod qmc;
use json::JsonValue as J;
use std::{fs, path::{Path, PathBuf}, process::{Command, Output}, time::{SystemTime, UNIX_EPOCH}};

fn example(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/cooling-network").join(name)
}
fn scratch(name: &str) -> PathBuf {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let path = std::env::temp_dir().join(format!("fs-cooling-parallel-{name}-{}-{nonce}", std::process::id()));
    fs::create_dir(&path).unwrap(); path
}
fn command(base: &Path, request: &Path, workers: Option<&str>) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_frankensim"));
    c.env_remove("FRANKENSIM_LEDGER_DIR");
    c.args(["--json", "cooling-network-uq"]).arg(base).arg(request);
    if let Some(n) = workers { c.args(["--workers", n]); }
    c
}
fn parsed(output: &Output) -> J {
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    J::parse(std::str::from_utf8(&output.stdout).unwrap()).unwrap()
}
fn progress(output: &Output) -> J {
    assert_eq!(output.status.code(), Some(i32::from(fs_cli::exit::BUDGET)), "{}", String::from_utf8_lossy(&output.stderr));
    let j = J::parse(std::str::from_utf8(&output.stdout).unwrap()).unwrap();
    assert_eq!(j.str_field("schema"), Some("frankensim.cooling-network-uq.parallel.progress.v1"));
    for name in ["mean_k", "sampling_standard_error_k", "empirical_probability_of_compliance", "percentiles_p05_p50_p95_k"] {
        assert!(j.get(name).is_none());
    }
    j
}
fn number(j: &J, name: &str) -> f64 { j.get(name).unwrap().as_f64().unwrap() }

#[test]
fn only_the_enclosing_study_publishes_and_both_cooling_workflows_reopen() {
    let base = example("fan-correlated-hotspot.json");
    let request = example("uq-fan-hotspot.json");
    let bin = env!("CARGO_BIN_EXE_frankensim");
    let target = "FRANKENSIM_LEDGER_DIR";
    let mut reference = None;
    let mut observations = None;
    for workers in ["1", "2"] {
        for mode in ["none", "ambient", "explicit"] {
            let dir = scratch(mode);
            let db = dir.join("cooling-network-uq.ledger.db");
            let checkpoint = dir.join("ordered.batch");
            let mut study = command(&base, &request, Some(workers));
            study.arg("--checkpoint").arg(&checkpoint);
            if mode == "ambient" {
                study.env(target, &dir);
            } else if mode == "explicit" {
                // An explicit choice overrides the parent default. Neither
                // target should receive a child run for /dev/stdin.
                study.env(target, dir.join("unused")).arg("--ledger").arg(&db);
            }
            let output = study.output().unwrap();
            let result = parsed(&output);
            assert_eq!(result.str_field("status"), Some("complete"));
            assert_eq!(number(&result, "samples_evaluated"), 8.0);
            assert_eq!(number(&result, "empirical_probability_of_compliance"), 3.0 / 8.0);
            let bytes = fs::read(&checkpoint).unwrap();
            assert_eq!(&bytes, observations.get_or_insert_with(|| bytes.clone()));
            if mode != "explicit" {
                assert_eq!(&output.stdout, reference.get_or_insert_with(|| output.stdout.clone()));
                assert!(result.get("ledger").is_none());
            }
            let entries = fs::read_dir(&dir).unwrap().map(|entry| entry.unwrap().path()).collect::<Vec<_>>();
            if mode == "none" {
                assert_eq!(entries, [checkpoint]);
                continue;
            }
            assert!(db.is_file() && !dir.join("unused").exists());
            assert!(!dir.join("cooling-network.ledger.db").exists());
            let packages: Vec<_> = entries.iter().filter(|path| path.extension().is_some_and(|x| x == "fspkg")).collect();
            assert_eq!(packages.len(), 1);
            let id = packages[0].file_stem().unwrap().to_str().unwrap();
            assert!(id.starts_with("verb-cooling-network-uq-"));
            let read = |verb: &str, run: &str| {
                Command::new(bin)
                    .env_remove(target)
                    .args(["--json", verb, run])
                    .arg(&db)
                    .output()
                    .unwrap()
            };
            let report = parsed(&read("report", id));
            assert_eq!(report.str_field("run"), Some(id));
            let json = fs::read_to_string(report.str_field("report_json").unwrap()).unwrap();
            let retained = J::parse(&json).unwrap();
            assert_eq!(number(&retained, "mean_k"), number(&result, "mean_k"));
            assert_eq!(json.as_bytes(), reference.as_deref().unwrap());
            let hash = fs_blake3::hash_bytes(json.as_bytes()).to_hex();
            assert_eq!(report.str_field("content_hash"), Some(hash.as_str()));
            let producer = report.get("producer").unwrap();
            let image = producer.str_field("executable_blake3").unwrap();
            assert!(fs_blake3::ContentHash::from_hex(image).is_some());
            let version = producer.str_field("version").unwrap();
            assert_eq!(version, env!("CARGO_PKG_VERSION"));
            let package = J::parse(&fs::read_to_string(packages[0]).unwrap()).unwrap();
            let label = format!("fs-cli/{version}+cli.cooling-network-uq@blake3:{image}");
            assert_eq!(
                package.get("provenance").unwrap().str_field("code_version"),
                Some(label.as_str())
            );
            if mode == "explicit" {
                let ledger = result.get("ledger").unwrap();
                assert_eq!(ledger.str_field("run_id"), Some(id));
                assert_eq!(ledger.get("producer"), Some(producer));
                assert_eq!(ledger.str_field("result_blake3"), Some(hash.as_str()));
                assert_eq!(ledger.str_field("package_root"), package.str_field("merkle_root"));
            }
            if workers == "2" && mode == "explicit" {
                let single = parsed(&Command::new(bin).env_remove(target)
                    .args(["--json", "cooling-network"]).arg(&base).arg("--ledger").arg(&db).output().unwrap());
                let single_id = single.get("ledger").unwrap().str_field("run_id").unwrap();
                for run in [id, single_id] {
                    for verb in ["report", "package", "explain"] {
                        let reopened = read(verb, run);
                        parsed(&reopened);
                        assert!(std::str::from_utf8(&reopened.stdout).unwrap().contains(run));
                    }
                }
                let wrong = id.replacen("network-uq-", "network-", 1);
                let refused = read("report", &wrong);
                assert!(!refused.status.success());
                assert!(String::from_utf8_lossy(&refused.stderr).contains("cli-workflow-receipt-binding"));
                let malformed = read("package", &format!("{id}0"));
                assert!(!malformed.status.success());
                assert!(String::from_utf8_lossy(&malformed.stderr).contains("cli-workflow-run-id"));
            }
        }
    }
}

#[test]
fn actual_steady_and_transient_cooling_are_identical_across_worker_counts() {
    for (base, request) in [("fan-correlated-hotspot.json", "uq-fan-hotspot.json"),
        ("nonlinear-contact-pulse.json", "uq-nonlinear-contact-pulse.json")]
    {
        let base = example(base); let request = example(request);
        let serial = command(&base, &request, None).output().unwrap(); parsed(&serial);
        for workers in ["1", "2", "3"] {
            let parallel = command(&base, &request, Some(workers)).output().unwrap(); parsed(&parallel);
            assert_eq!(parallel.stdout, serial.stdout, "workers={workers}");
        }
    }
}

#[test]
fn changed_worker_count_resumes_without_refunding_or_repeating_physics() {
    let dir = scratch("resume");
    let base = example("fan-correlated-hotspot.json"); let request = example("uq-fan-hotspot.json");
    let full_path = dir.join("full.batch");
    let full = command(&base, &request, Some("4")).arg("--checkpoint").arg(&full_path).output().unwrap();
    parsed(&full);
    let first_path = dir.join("first.batch");
    let first = command(&base, &request, Some("3")).arg("--checkpoint").arg(&first_path)
        .args(["--max-new-samples", "3"]).output().unwrap();
    assert_eq!(number(&progress(&first), "samples_evaluated"), 3.0);
    let original = fs::read(&first_path).unwrap(); assert_eq!(&original[..8], b"FSUQBT01");
    let second_path = dir.join("second.batch");
    let second = command(&base, &request, Some("2")).arg("--resume").arg(&first_path)
        .arg("--checkpoint").arg(&second_path).args(["--max-new-samples", "2"]).output().unwrap();
    let p = progress(&second);
    assert_eq!(number(&p, "samples_evaluated"), 5.0);
    assert_eq!(number(&p, "samples_evaluated_this_run"), 2.0);
    assert_eq!(fs::read(&first_path).unwrap(), original);
    let final_path = dir.join("final.batch");
    let final_run = command(&base, &request, Some("1")).arg("--resume").arg(&second_path)
        .arg("--checkpoint").arg(&final_path).output().unwrap();
    parsed(&final_run);
    assert_eq!(final_run.stdout, full.stdout);
    assert_eq!(fs::read(&final_path).unwrap(), fs::read(&full_path).unwrap());
    let short = dir.join("short.json");
    fs::write(&short, fs::read_to_string(&request).unwrap().replace("\"wall_seconds\": 300", "\"wall_seconds\": 0.000000001")).unwrap();
    let complete = command(&base, &short, Some("2")).arg("--resume").arg(&final_path).output().unwrap();
    parsed(&complete); assert_eq!(complete.stdout, full.stdout);
}

#[test]
fn invalid_workers_changed_models_and_existing_files_refuse_before_output() {
    let dir = scratch("admission"); let missing = dir.join("missing.json");
    for n in ["0", "65", "-1", "NaN"] {
        let out = command(&missing, &missing, Some(n)).output().unwrap();
        assert_eq!(out.status.code(), Some(i32::from(fs_cli::exit::USAGE)));
    }
    let base = example("fan-correlated-hotspot.json"); let request = example("uq-fan-hotspot.json");
    let saved = dir.join("empty.batch");
    let out = command(&base, &request, Some("2")).arg("--checkpoint").arg(&saved)
        .args(["--max-new-samples", "0"]).output().unwrap();
    assert_eq!(number(&progress(&out), "samples_evaluated"), 0.0);
    let bytes = fs::read(&saved).unwrap();
    let changed = dir.join("changed.json"); fs::write(&changed, format!("{}\n", fs::read_to_string(&base).unwrap())).unwrap();
    let unused = dir.join("must-not-exist.batch");
    let out = command(&changed, &request, Some("2")).arg("--resume").arg(&saved)
        .arg("--checkpoint").arg(&unused).output().unwrap();
    assert!(!out.status.success()); assert!(out.stdout.is_empty()); assert!(!unused.exists());
    let out = command(&base, &request, Some("2")).arg("--resume").arg(&saved)
        .arg("--checkpoint").arg(&saved).output().unwrap();
    assert!(!out.status.success()); assert_eq!(fs::read(&saved).unwrap(), bytes);
    // Workers admit Sobol and Shapley sensitivity since eb7d394f28 and
    // b022aa5c41; adjoint mean control is still refused with --workers.
    let out = command(&missing, &missing, Some("2")).args(["--mean-control", "adjoint"])
        .arg("--checkpoint").arg(&unused).output().unwrap();
    assert_eq!(out.status.code(), Some(i32::from(fs_cli::exit::USAGE))); assert!(!unused.exists());
    let help = Command::new(env!("CARGO_BIN_EXE_frankensim")).args(["--json", "cooling-network-uq", "--help"]).output().unwrap();
    assert!(parsed(&help).str_field("help").unwrap().contains("--workers"));
}

#[test]
fn deadlines_retain_progress_but_physical_failures_cannot_resume_past_the_error() {
    let dir = scratch("failures"); let base = example("fan-correlated-hotspot.json");
    let ambient = dir.join("must-not-publish");
    let request = example("uq-fan-hotspot.json"); let short = dir.join("short.json");
    fs::write(&short, fs::read_to_string(&request).unwrap().replace("\"wall_seconds\": 300", "\"wall_seconds\": 0.000000001")).unwrap();
    let saved = dir.join("timeout.batch");
    let out = command(&base, &short, Some("2"))
        .env("FRANKENSIM_LEDGER_DIR", &ambient)
        .arg("--checkpoint").arg(&saved).output().unwrap();
    let p = progress(&out); assert_eq!(p.str_field("termination"), Some("wall-time-budget"));
    let resumed = command(&base, &request, Some("3")).arg("--resume").arg(&saved).output().unwrap();
    assert_eq!(number(&parsed(&resumed), "samples_evaluated"), 8.0);
    let broken = dir.join("broken.json");
    fs::write(&broken, fs::read_to_string(&base).unwrap().replace("\"linear_iterations\": 20000", "\"linear_iterations\": 0")).unwrap();
    let failed = dir.join("failed.batch");
    let out = command(&broken, &request, Some("3"))
        .env("FRANKENSIM_LEDGER_DIR", &ambient)
        .arg("--checkpoint").arg(&failed).output().unwrap();
    assert_eq!(out.status.code(), Some(i32::from(fs_cli::exit::REFUSED))); assert!(out.stdout.is_empty());
    assert!(fs::read(&failed).unwrap().starts_with(b"FRANKENSIM-UQ-FAILED\n"));
    let next = dir.join("never.batch");
    let out = command(&broken, &request, Some("1")).arg("--resume").arg(&failed)
        .arg("--checkpoint").arg(&next).output().unwrap();
    assert!(!out.status.success()); assert!(!next.exists());
    assert!(!ambient.exists() || fs::read_dir(ambient).unwrap().next().is_none());
}
