//! Execute the real binary dispatch, not only the library producers.
use std::process::Command;

#[test]
fn binary_admits_a_file_driven_mixed_solid_network() {
    let request = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/cooling-network/mixed-slab.json");
    let output = Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .args(["--json", "cooling-network", request]).output().expect("start binary");
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let result = String::from_utf8(output.stdout).unwrap();
    assert!(result.contains("\"schema\":\"frankensim.cooling-network.result.v1\""));
    assert!(result.contains("\"solid_temperatures_k\":["));
    assert!(result.contains("\"dmean_dinlet_k\":["));
    assert!(output.stderr.is_empty());
}

#[test]
fn library_and_binary_execute_the_same_coupled_thermal_model() {
    let request = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/cooling-network/mixed-slab.json");
    let library = fs_cli::run(["cooling-network", request, "--json"].map(str::to_owned));
    assert_eq!(library.exit_code, fs_cli::exit::SUCCESS, "{}", library.stderr);
    let binary = Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .args(["cooling-network", request, "--json"]).output().unwrap();
    assert_eq!(binary.status.code(), Some(i32::from(library.exit_code)));
    assert_eq!(binary.stdout, library.stdout.as_bytes());
    assert_eq!(binary.stderr, library.stderr.as_bytes());
    assert!(library.stdout.contains("\"solid_temperatures_k\":["));
    assert!(library.stdout.contains("\"dmean_dinlet_k\":["));
}

/// What a person sees who leaves `--json` out, against the numbers that `--json` prints.
#[test]
fn text_mode_says_the_answer_and_the_ledger_keeps_the_numbers() {
    let example = |name: &str| format!("{}/../../examples/cooling-network/{name}", env!("CARGO_MANIFEST_DIR"));
    let program = |arguments: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_frankensim"))
            .args(arguments).env_remove("FRANKENSIM_LEDGER_DIR").output().unwrap();
        assert!(output.status.success(), "{arguments:?}: {}", String::from_utf8_lossy(&output.stderr));
        String::from_utf8(output.stdout).unwrap()
    };
    let steady = example("fan-hotspot.json");
    let words = program(&["cooling-network", &steady]);
    assert!(words.starts_with("result\n  the hottest point is 301.69 K (28.5 °C) at x, y, z = 0.025, 0.1, 0 m;"), "{words}");
    assert!(words.contains("the file gives no limit"), "{words}");
    let numbers = program(&["--json", "cooling-network", &steady]);
    assert!(numbers.starts_with("{\"schema\":\"frankensim.cooling-network.result.v1\""), "{numbers}");
    let pulse = program(&["cooling-network", &example("transient-contact-pulse.json")]);
    assert!(pulse.contains("it has to stay at or below 303.25 K: no, it is first seen above that at 24 s"), "{pulse}");

    let folder = std::env::temp_dir().join(format!("fs-cli-network-words-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let ledger = folder.join("kept.db");
    let ledger = ledger.to_str().unwrap();
    assert_eq!(program(&["cooling-network", &steady, "--ledger", ledger]), words);
    let kept = program(&["--json", "cooling-network", &steady, "--ledger", ledger]);
    let run = kept.split("\"run_id\":\"").nth(1).unwrap().split('"').next().unwrap();
    let explained = program(&["explain", run, ledger]);
    assert!(explained.contains("solved_by=cooling-network") && explained.contains("no_claim="), "{explained}");
}

#[cfg(unix)]
fn is_non_utf8_filename_refusal(err: &std::io::Error) -> bool {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const EILSEQ: i32 = 92;
    #[cfg(target_os = "linux")]
    const EILSEQ: i32 = 84;
    #[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "linux")))]
    const EILSEQ: i32 = 86;
    err.raw_os_error() == Some(EILSEQ)
}

#[cfg(unix)]
#[test]
fn native_cooling_paths_survive_shared_dispatch_without_utf8_conversion() {
    use std::os::unix::ffi::OsStringExt;
    let directory = std::env::temp_dir().join(format!("fs-cli-native-path-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join(std::ffi::OsString::from_vec(b"model-\xff.json".to_vec()));
    let write_result = std::fs::write(&path, include_str!(concat!(env!("CARGO_MANIFEST_DIR"),
        "/../../examples/cooling-network/mixed-slab.json")));
    let arguments = ["--json".into(), "cooling-network".into(), path.into_os_string()];
    let library = fs_cli::run_os(arguments.clone());
    let binary = Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .args(arguments).output().unwrap();
    match write_result {
        Ok(()) => {
            assert_eq!(library.exit_code, fs_cli::exit::SUCCESS, "{}", library.stderr);
            assert!(binary.status.success(), "{}", String::from_utf8_lossy(&binary.stderr));
        }
        Err(err) if is_non_utf8_filename_refusal(&err) => {
            // Filesystems such as macOS APFS reject non-UTF-8 byte filenames with EILSEQ.
            // Dispatch must still pass the raw OsString through to File::open (exit::INPUT)
            // rather than failing UTF-8 argument decoding, with library/binary parity.
            assert_eq!(library.exit_code, fs_cli::exit::INPUT, "{}", library.stderr);
            assert_eq!(binary.status.code(), Some(i32::from(fs_cli::exit::INPUT)));
            assert!(library.stdout.is_empty());
            assert!(
                library.stderr.contains("\"code\":\"cooling-network-input\""),
                "{}",
                library.stderr
            );
        }
        Err(err) => panic!("unexpected error creating non-UTF-8 test fixture: {err}"),
    }
    assert_eq!(binary.stdout, library.stdout.as_bytes());
    assert_eq!(binary.stderr, library.stderr.as_bytes());
}

#[test]
fn binary_help_and_missing_request_have_stable_exit_classes() {
    let help = Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .args(["cooling-network", "--help"]).output().unwrap();
    assert!(help.status.success());
    assert!(String::from_utf8(help.stdout).unwrap().contains("cooling-network <request.json>"));
    let bad = Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .args(["--json", "cooling-network"]).output().unwrap();
    assert_eq!(bad.status.code(), Some(2));
    assert!(bad.stdout.is_empty());
}
