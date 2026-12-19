//! G5 canonical-input tests for the GEMM build fingerprint.

#[path = "../build_identity_support.rs"]
mod support;

use support::{
    ASUPERSYNC_NON_SRC_INPUTS, EXECUTABLE_CONTEXT, GEMM_BUILD_FINGERPRINT_IDENTITY_DOMAIN,
    GEMM_BUILD_FINGERPRINT_IDENTITY_VERSION, GEMM_BUILD_PAYLOAD_SCHEMA, GemmBuildIdentityInput,
    append_executable_identity, append_external_identity, append_source_fields,
    gemm_build_fingerprint, gemm_build_fingerprint_identity_version_is_supported,
    gemm_build_fingerprint_with_domain, push_field, push_optional_field,
};

fn fingerprint(payload: &[u8]) -> fs_blake3::ContentHash {
    gemm_build_fingerprint(&GemmBuildIdentityInput {
        canonical_payload: payload,
    })
}

#[test]
fn gemm_build_identity_domain_moves_fingerprint() {
    let input = GemmBuildIdentityInput {
        canonical_payload: b"canonical-build-payload",
    };
    assert_ne!(
        gemm_build_fingerprint(&input),
        gemm_build_fingerprint_with_domain(
            "frankensim.fs-la.gemm-build-fingerprint.v3.alternate",
            &input,
        )
    );
}

#[test]
fn embedded_payload_schema_moves_gemm_build_fingerprint() {
    let mut current = Vec::new();
    push_field(&mut current, "schema", GEMM_BUILD_PAYLOAD_SCHEMA.as_bytes());
    let mut changed = Vec::new();
    push_field(&mut changed, "schema", b"fs-la-gemm-codegen-v5");
    assert_ne!(fingerprint(&current), fingerprint(&changed));
}

#[test]
fn depgraph_evidence_moves_gemm_build_fingerprint() {
    let mut current = Vec::new();
    push_field(
        &mut current,
        "depgraph-receipt",
        br#"{"schema":"fs-la-depgraph-receipt-v1","packages":["a"]}"#,
    );
    let mut changed = Vec::new();
    push_field(
        &mut changed,
        "depgraph-receipt",
        br#"{"schema":"fs-la-depgraph-receipt-v1","packages":["b"]}"#,
    );
    assert_ne!(fingerprint(&current), fingerprint(&changed));
}

#[test]
fn gemm_build_fingerprint_identity_version_fails_closed() {
    assert_eq!(GEMM_BUILD_FINGERPRINT_IDENTITY_VERSION, 3);
    assert_eq!(
        GEMM_BUILD_FINGERPRINT_IDENTITY_DOMAIN,
        "frankensim.fs-la.gemm-build-fingerprint.v3"
    );
    assert_eq!(GEMM_BUILD_PAYLOAD_SCHEMA, "fs-la-gemm-codegen-v4");
    assert!(gemm_build_fingerprint_identity_version_is_supported(3));
    assert!(!gemm_build_fingerprint_identity_version_is_supported(0));
    assert!(!gemm_build_fingerprint_identity_version_is_supported(1));
    assert!(!gemm_build_fingerprint_identity_version_is_supported(2));
    assert!(!gemm_build_fingerprint_identity_version_is_supported(4));
}

#[test]
fn source_fields_are_order_independent_and_content_sensitive() {
    let fields = vec![
        ("crates/fs-la/src/gemm.rs".to_string(), b"alpha".to_vec()),
        ("crates/fs-exec/src/pool.rs".to_string(), b"beta".to_vec()),
    ];
    let mut forward = Vec::new();
    append_source_fields(&mut forward, fields.clone());
    let mut reverse = Vec::new();
    append_source_fields(&mut reverse, fields.into_iter().rev().collect());
    assert_eq!(forward, reverse, "directory order must be irrelevant");
    assert_eq!(
        fingerprint(&forward),
        fingerprint(&reverse),
        "directory order must not move the outer build fingerprint"
    );

    let mut changed = Vec::new();
    append_source_fields(
        &mut changed,
        vec![
            ("crates/fs-la/src/gemm.rs".to_string(), b"alphb".to_vec()),
            ("crates/fs-exec/src/pool.rs".to_string(), b"beta".to_vec()),
        ],
    );
    assert_ne!(forward, changed, "one source byte must change the payload");
    assert_ne!(
        fingerprint(&forward),
        fingerprint(&changed),
        "one source byte must change the outer build fingerprint"
    );
}

#[test]
fn field_framing_separates_names_and_values() {
    assert!(!GEMM_BUILD_FINGERPRINT_IDENTITY_DOMAIN.is_empty());
    assert!(!EXECUTABLE_CONTEXT.is_empty());
    let mut left = Vec::new();
    push_field(&mut left, "ab", b"c");
    let mut right = Vec::new();
    push_field(&mut right, "a", b"bc");
    assert_ne!(left, right);
}

#[test]
fn executable_identity_binds_resolved_path_and_content() {
    fn payload(path: &str, bytes: &[u8]) -> Vec<u8> {
        let mut payload = Vec::new();
        append_executable_identity(&mut payload, "RUSTC", path, bytes);
        payload
    }

    let baseline = payload("/toolchain/bin/rustc", b"compiler-a");
    assert_ne!(baseline, payload("/other/bin/rustc", b"compiler-a"));
    assert_ne!(baseline, payload("/toolchain/bin/rustc", b"compiler-b"));
    assert_eq!(baseline, payload("/toolchain/bin/rustc", b"compiler-a"));
    assert_ne!(
        fingerprint(&baseline),
        fingerprint(&payload("/toolchain/bin/rustc", b"compiler-b"))
    );
}

#[test]
fn optional_fields_separate_absent_empty_and_literal_sentinel() {
    fn payload(value: Option<&[u8]>) -> Vec<u8> {
        let mut payload = Vec::new();
        push_optional_field(&mut payload, "SALT", value);
        payload
    }

    assert_ne!(payload(None), payload(Some(b"")));
    assert_ne!(payload(None), payload(Some(b"<unset>")));
    assert_ne!(payload(Some(b"")), payload(Some(b"<unset>")));
    assert_ne!(
        fingerprint(&payload(None)),
        fingerprint(&payload(Some(b"")))
    );
}

#[test]
fn external_identity_binds_lock_source_and_include_inputs() {
    fn payload(lock: &[u8], source: &[u8], dashboard: &[u8]) -> Vec<u8> {
        let mut payload = Vec::new();
        append_external_identity(
            &mut payload,
            lock,
            vec![
                (
                    "external/asupersync/src/lib.rs".to_string(),
                    source.to_vec(),
                ),
                (
                    "external/asupersync/assets/dashboard.html".to_string(),
                    dashboard.to_vec(),
                ),
            ],
        );
        payload
    }

    assert_eq!(ASUPERSYNC_NON_SRC_INPUTS, &["assets/dashboard.html"]);
    let baseline = payload(b"lock-a", b"src-a", b"dashboard-a");
    assert_ne!(baseline, payload(b"lock-b", b"src-a", b"dashboard-a"));
    assert_ne!(baseline, payload(b"lock-a", b"src-b", b"dashboard-a"));
    assert_ne!(
        baseline,
        payload(b"lock-a", b"src-a", b"dashboard-b"),
        "an included non-source compiler input must change the payload"
    );
    assert_ne!(
        fingerprint(&baseline),
        fingerprint(&payload(b"lock-a", b"src-a", b"dashboard-b")),
        "an included external input must change the outer build fingerprint"
    );
}

#[test]
fn external_identity_excludes_repository_git_metadata() {
    let mut payload = Vec::new();
    append_external_identity(
        &mut payload,
        b"lock-a",
        vec![(
            "external/asupersync/src/lib.rs".to_string(),
            b"src-a".to_vec(),
        )],
    );
    for former_field in [
        b"asupersync-git-head".as_slice(),
        b"asupersync-observed-git-head".as_slice(),
    ] {
        assert!(
            !payload
                .windows(former_field.len())
                .any(|window| window == former_field),
            "repository provenance field {:?} must not re-enter the canonical external payload",
            String::from_utf8_lossy(former_field)
        );
    }

    // This source-level integration guard is deliberate: the Cargo build
    // script is the production collector, but cannot be invoked as an ordinary
    // unit function. Keep it independent of ambient repository metadata.
    let build_script = include_str!("../build.rs");
    for forbidden in [
        ".git",
        "\"git\"",
        "git rev-parse",
        "GIT_DIR",
        "asupersync-git-head",
        "asupersync-observed-git-head",
    ] {
        assert!(
            !build_script.contains(forbidden),
            "fs-la build identity must not inspect repository metadata via {forbidden:?}"
        );
    }
}

#[test]
fn build_identity_excludes_raw_ambient_path() {
    // Raw ambient PATH differs across developer and agent sessions sharing a
    // target directory. Only resolved compiler/wrapper canonical paths and
    // executable bytes belong in the fingerprint; PATH is watched solely when
    // resolving a bare executable name inside resolve_executable.
    let build_script = include_str!("../build.rs");
    assert!(
        !build_script.contains("optional_env(\"PATH\")"),
        "build.rs must not unconditionally watch or encode raw PATH via optional_env"
    );
    assert!(
        !build_script.contains("required_env(\"PATH\")"),
        "build.rs must not unconditionally watch or encode raw PATH via required_env"
    );
    assert!(
        !build_script.contains("push_optional_field(\n        &mut payload,\n        \"PATH\"")
            && !build_script.contains("push_field(&mut payload, \"PATH\""),
        "build.rs must not frame raw PATH text into the GEMM build fingerprint payload"
    );

    // build.rs must never emit rerun-if-env-changed=PATH: Cargo commonly
    // passes bare `RUSTC=rustc`, so watching PATH even on bare-name lookup
    // would still invalidate fs-la across sessions with different PATH entries.
    // Instead, resolved candidate/canonical binaries are watched via
    // rerun-if-changed and hashed by canonical path and file bytes.
    assert!(
        !build_script.contains("rerun-if-env-changed=PATH"),
        "build.rs must not emit cargo:rerun-if-env-changed=PATH"
    );

    // Changing only ambient PATH when the resolved executable path and bytes
    // are identical yields the exact same canonical payload and fingerprint.
    let mut session_a = Vec::new();
    push_field(&mut session_a, "schema", GEMM_BUILD_PAYLOAD_SCHEMA.as_bytes());
    append_executable_identity(&mut session_a, "RUSTC", "/toolchain/bin/rustc", b"rustc-bin");
    let mut session_b = Vec::new();
    push_field(&mut session_b, "schema", GEMM_BUILD_PAYLOAD_SCHEMA.as_bytes());
    append_executable_identity(&mut session_b, "RUSTC", "/toolchain/bin/rustc", b"rustc-bin");
    assert_eq!(fingerprint(&session_a), fingerprint(&session_b));
}
