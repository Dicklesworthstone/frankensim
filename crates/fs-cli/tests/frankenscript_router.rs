//! Consumer-visible FrankenScript Rep Router admission and `geometry.convert`
//! transport execution tests (`frankensim-epic-foundations-huq.10.1`).

use std::path::PathBuf;
use std::process::Command;

fn frankensim_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_frankensim"))
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "frankensim-fs-router-{name}-{}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

#[test]
fn frankenscript_geometry_convert_routes_executes_replays_and_refuses_infeasible() {
    let dir = scratch("convert");
    let prog_a = dir.join("convert_a.fs");
    let prog_b = dir.join("convert_b.fs");
    let prog_bad = dir.join("convert_bad.fs");
    let ledger_a1 = dir.join("ledger_a1.db");
    let ledger_a2 = dir.join("ledger_a2.db");
    let ledger_b = dir.join("ledger_b.db");
    let ledger_bad = dir.join("ledger_bad.db");

    std::fs::write(
        &prog_a,
        "(study \"sphere-to-sdf-a\"\n  (seed 0x7)\n  (versions (constellation :lock \"2026-07\"))\n  (budget (wall 60s) (mem 128MiB))\n  (capability :cores 1 :mem 128MiB :wall 60s :ops (geometry.*))\n  (geometry.convert :from \"frep\" :to \"sdf\" :radius 0.5m :budget 0.1m :max-cost 10s))\n",
    )
    .unwrap();
    std::fs::write(
        &prog_b,
        "(study \"sphere-to-sdf-b\"\n  (seed 0x7)\n  (versions (constellation :lock \"2026-07\"))\n  (budget (wall 60s) (mem 128MiB))\n  (capability :cores 1 :mem 128MiB :wall 60s :ops (geometry.*))\n  (geometry.convert :from \"frep\" :to \"sdf\" :radius 0.75m :budget 0.1m :max-cost 10s))\n",
    )
    .unwrap();
    // Unregistered destination "brep" must be refused at admission via the attached Router.
    std::fs::write(
        &prog_bad,
        "(study \"sphere-to-brep-refused\"\n  (seed 0x7)\n  (versions (constellation :lock \"2026-07\"))\n  (budget (wall 60s) (mem 128MiB))\n  (capability :cores 1 :mem 128MiB :wall 60s :ops (geometry.*))\n  (geometry.convert :from \"frep\" :to \"brep\" :radius 0.5m :budget 0.1m :max-cost 10s))\n",
    )
    .unwrap();

    // 1. Plan-only mode never reports executed geometry artifacts.
    let plan_out = Command::new(frankensim_bin())
        .args(["--json", "plan", prog_a.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(plan_out.status.success(), "stderr={}", String::from_utf8_lossy(&plan_out.stderr));
    let plan_stdout = String::from_utf8_lossy(&plan_out.stdout);
    assert!(plan_stdout.contains("\"status\":\"planned\""), "{plan_stdout}");
    assert!(
        !plan_stdout.contains("destination_digest"),
        "planner-only output must not claim executed geometry: {plan_stdout}"
    );

    // 2. Real execution runs Router::execute_transport and publishes verified digests.
    let run_a1 = Command::new(frankensim_bin())
        .args(["--json", "run", prog_a.to_str().unwrap(), ledger_a1.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(run_a1.status.success(), "stderr={}", String::from_utf8_lossy(&run_a1.stderr));
    let stdout_a1 = String::from_utf8_lossy(&run_a1.stdout);
    assert!(stdout_a1.contains("\"status\":\"completed\""), "{stdout_a1}");
    assert!(stdout_a1.contains("destination_digest"), "{stdout_a1}");
    assert!(stdout_a1.contains("witness_root"), "{stdout_a1}");

    // 3. Independent replay produces identical destination_digest and witness_root.
    let run_a2 = Command::new(frankensim_bin())
        .args(["--json", "run", prog_a.to_str().unwrap(), ledger_a2.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(run_a2.status.success(), "stderr={}", String::from_utf8_lossy(&run_a2.stderr));
    let stdout_a2 = String::from_utf8_lossy(&run_a2.stdout);

    let extract = |text: &str, key: &str| -> String {
        let needle = format!("\"{key}\":\"");
        let start = text
            .find(&needle)
            .unwrap_or_else(|| panic!("missing {key} in {text}"))
            + needle.len();
        let end = text[start..].find('"').unwrap();
        text[start..start + end].to_string()
    };
    let dst_a1 = extract(&stdout_a1, "destination_digest");
    let dst_a2 = extract(&stdout_a2, "destination_digest");
    let root_a1 = extract(&stdout_a1, "witness_root");
    let root_a2 = extract(&stdout_a2, "witness_root");
    assert_eq!(dst_a1, dst_a2);
    assert_eq!(root_a1, root_a2);

    // 4. Different geometry (:radius 0.75m) produces distinct destination_digest and witness_root.
    let run_b = Command::new(frankensim_bin())
        .args(["--json", "run", prog_b.to_str().unwrap(), ledger_b.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(run_b.status.success(), "stderr={}", String::from_utf8_lossy(&run_b.stderr));
    let stdout_b = String::from_utf8_lossy(&run_b.stdout);
    assert_ne!(dst_a1, extract(&stdout_b, "destination_digest"));
    assert_ne!(root_a1, extract(&stdout_b, "witness_root"));

    // 5. Unregistered route is refused at admission by the attached Rep Router.
    let run_bad = Command::new(frankensim_bin())
        .args(["--json", "run", prog_bad.to_str().unwrap(), ledger_bad.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!run_bad.status.success());
    let stderr_bad = String::from_utf8_lossy(&run_bad.stderr);
    assert!(
        stderr_bad.contains("admission-charts"),
        "expected admission-charts refusal from attached Rep Router, got: {stderr_bad}"
    );
}
