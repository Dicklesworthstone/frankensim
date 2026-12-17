//! G0/G3/G4/mutation contract tests for zero-dependency descriptor-bound
//! constellation path and repository admission (bead `frankensim-sj31i.50.3`).

#[allow(dead_code)]
#[path = "../src/constellation_admission.rs"]
mod admission;
#[allow(dead_code)]
#[path = "../src/constellation_path_admission.rs"]
mod path_admission;

use admission::{AuthorityId, PathCapability, PathSlot};
use path_admission::{
    AdmissionLogState, BoundedAdmissionLog, CheckMask, CheckUseBoundary, ExpectedKind,
    LocationRole, OwnershipPolicy, PATH_ADMISSION_SCHEMA, PathAdmissionPolicy,
    PathAdmissionRequest, PathAdmissionRule, PlatformDescriptorGuarantee, admit_path,
    admit_path_with_hooks, execute_under_stability_guard, sha256, verify_disjoint_slots,
};

use std::fs::{self, File};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempFixture {
    root: PathBuf,
}

impl TempFixture {
    fn new(tag: &str) -> Self {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let base = fs::canonicalize(std::env::temp_dir()).expect("canonical temp dir");
        let root = base.join(format!("fs_path_adm_{tag}_{pid}_{seq}"));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create fixture root");
        Self { root }
    }

    fn path(&self) -> &Path {
        &self.root
    }

    fn join(&self, rel: &str) -> PathBuf {
        self.root.join(rel)
    }
}

impl Drop for TempFixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn create_clean_repo(dir: &Path, head_contents: &str) {
    fs::create_dir_all(dir.join(".git").join("objects")).expect("create .git/objects");
    let mut head = File::create(dir.join(".git").join("HEAD")).expect("create .git/HEAD");
    head.write_all(head_contents.as_bytes()).expect("write HEAD");
    head.sync_all().expect("sync HEAD");
}

fn create_file(path: &Path, contents: &[u8]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent");
    }
    let mut f = File::create(path).expect("create file");
    f.write_all(contents).expect("write file");
    f.sync_all().expect("sync file");
}

fn never_cancel() -> bool {
    false
}

fn admit_root_dir(path: &Path, role: LocationRole, log: &mut BoundedAdmissionLog) -> path_admission::AdmittedPathCapability {
    let mut cancel = never_cancel;
    admit_path(
        &PathAdmissionRequest {
            role,
            expected_kind: ExpectedKind::Directory,
            path,
            logical_name: "fixture-root",
            containment_root: None,
            policy: PathAdmissionPolicy::default(),
        },
        log,
        &mut cancel,
    )
    .expect("admit root dir")
}

#[test]
fn sha256_matches_nist_vectors_and_receipt_binds_authority_id() {
    let empty_hex: String = sha256(b"").iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(
        empty_hex,
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    let abc_hex: String = sha256(b"abc").iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(
        abc_hex,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );

    let fx = TempFixture::new("receipt_bind");
    let repo_dir = fx.join("workspace");
    create_clean_repo(&repo_dir, "ref: refs/heads/main\n");
    let mut log = BoundedAdmissionLog::default();
    let mut cancel = never_cancel;
    let cap = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Workspace,
            expected_kind: ExpectedKind::Directory,
            path: &repo_dir,
            logical_name: "frankensim",
            containment_root: None,
            policy: PathAdmissionPolicy::default(),
        },
        &mut log,
        &mut cancel,
    )
    .expect("admit workspace repo");

    let receipt = cap.to_receipt();
    assert_eq!(receipt.schema, PATH_ADMISSION_SCHEMA);
    assert!(receipt.generation >= 1);
    assert!(receipt.repository_identity.is_some());
    assert_ne!(receipt.capability_id, receipt.semantic_source_id);

    // Downstream binding into sj31i.50.1 AuthorityId / PathCapability:
    let auth_id = AuthorityId::try_from_bytes(receipt.capability_id)
        .expect("nonzero capability_id binds cleanly to AuthorityId");
    let path_cap = PathCapability::new(PathSlot::WorkspaceRoot, auth_id);
    assert_eq!(path_cap.slot(), PathSlot::WorkspaceRoot);
    assert_eq!(path_cap.identity().as_bytes(), &receipt.capability_id);
}

#[test]
fn lexical_relative_unicode_and_control_character_paths() {
    let fx = TempFixture::new("lexical");
    let mut log = BoundedAdmissionLog::default();
    let root_cap = admit_root_dir(fx.path(), LocationRole::Destination, &mut log);

    // 1. Empty path refused
    let mut cancel = never_cancel;
    let err = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Source,
            expected_kind: ExpectedKind::RegularFile,
            path: Path::new(""),
            logical_name: "empty",
            containment_root: None,
            policy: PathAdmissionPolicy::default(),
        },
        &mut log,
        &mut cancel,
    )
    .expect_err("empty path must refuse");
    assert_eq!(err.rule, PathAdmissionRule::EmptyPath);

    // 2. Relative path refused without explicit allow_relative_under_root
    let rel_file = fx.join("sub/file.txt");
    create_file(&rel_file, b"ok");
    let err = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Source,
            expected_kind: ExpectedKind::RegularFile,
            path: Path::new("sub/file.txt"),
            logical_name: "rel",
            containment_root: Some(&root_cap),
            policy: PathAdmissionPolicy::default(),
        },
        &mut log,
        &mut cancel,
    )
    .expect_err("relative path must refuse by default");
    assert_eq!(err.rule, PathAdmissionRule::RelativePathForbidden);

    // 3. Relative path admitted ONLY when explicitly permitted under admitted root
    let mut rel_policy = PathAdmissionPolicy::default();
    rel_policy.allow_relative_under_root = true;
    let admitted_rel = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Source,
            expected_kind: ExpectedKind::RegularFile,
            path: Path::new("sub/file.txt"),
            logical_name: "rel",
            containment_root: Some(&root_cap),
            policy: rel_policy.clone(),
        },
        &mut log,
        &mut cancel,
    )
    .expect("explicit relative under admitted root succeeds");
    assert_eq!(admitted_rel.logical_name(), "rel");

    // 4. Parent traversal `..` refused even with allow_relative_under_root
    let err = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Source,
            expected_kind: ExpectedKind::RegularFile,
            path: Path::new("sub/../sub/file.txt"),
            logical_name: "dotdot",
            containment_root: Some(&root_cap),
            policy: rel_policy,
        },
        &mut log,
        &mut cancel,
    )
    .expect_err(".. traversal must refuse");
    assert_eq!(err.rule, PathAdmissionRule::ParentTraversalForbidden);

    // 5. ASCII control characters and C1 control refused
    for bad in ["/tmp/bad\nname", "/tmp/bad\x07bell", "/tmp/bad\x7fdel", "/tmp/bad\u{0085}nel"] {
        let err = admit_path(
            &PathAdmissionRequest {
                role: LocationRole::Source,
                expected_kind: ExpectedKind::RegularFile,
                path: Path::new(bad),
                logical_name: "ctrl",
                containment_root: None,
                policy: PathAdmissionPolicy::default(),
            },
            &mut log,
            &mut cancel,
        )
        .expect_err("control char must refuse");
        assert_eq!(err.rule, PathAdmissionRule::ControlCharacterInPath);
    }

    // 6. Unicode bidi override control refused (Trojan-Source defense)
    let err = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Source,
            expected_kind: ExpectedKind::RegularFile,
            path: Path::new("/tmp/safe\u{202E}evil.rs"),
            logical_name: "bidi",
            containment_root: None,
            policy: PathAdmissionPolicy::default(),
        },
        &mut log,
        &mut cancel,
    )
    .expect_err("bidi override must refuse");
    assert_eq!(err.rule, PathAdmissionRule::BidiControlInPath);

    // 7. Benign Unicode pathname admitted cleanly
    let unicode_file = fx.join("café-δ-日本語/データ.lock");
    create_file(&unicode_file, b"unicode-ok");
    let uni_cap = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Source,
            expected_kind: ExpectedKind::RegularFile,
            path: &unicode_file,
            logical_name: "unicode-lock",
            containment_root: Some(&root_cap),
            policy: PathAdmissionPolicy::default(),
        },
        &mut log,
        &mut cancel,
    )
    .expect("benign unicode path admitted");
    assert_eq!(uni_cap.identity().size, 10);
}

#[cfg(unix)]
#[test]
fn symlink_and_hardlink_aliases_refused() {
    use std::os::unix::fs::symlink;

    let fx = TempFixture::new("links");
    let mut log = BoundedAdmissionLog::default();
    let root_cap = admit_root_dir(fx.path(), LocationRole::Destination, &mut log);
    let mut cancel = never_cancel;

    let real_dir = fx.join("real");
    let real_file = real_dir.join("target.txt");
    create_file(&real_file, b"secret");

    // 1. Direct target symlink refused
    let sym_file = fx.join("sym_target.txt");
    symlink(&real_file, &sym_file).expect("create target symlink");
    let err = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Source,
            expected_kind: ExpectedKind::RegularFile,
            path: &sym_file,
            logical_name: "sym",
            containment_root: Some(&root_cap),
            policy: PathAdmissionPolicy::default(),
        },
        &mut log,
        &mut cancel,
    )
    .expect_err("target symlink refused");
    assert_eq!(err.rule, PathAdmissionRule::SymlinkNotAdmitted);

    // 2. Intermediate directory symlink refused
    let sym_dir = fx.join("sym_dir");
    symlink(&real_dir, &sym_dir).expect("create dir symlink");
    let err = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Source,
            expected_kind: ExpectedKind::RegularFile,
            path: &sym_dir.join("target.txt"),
            logical_name: "sym_anc",
            containment_root: Some(&root_cap),
            policy: PathAdmissionPolicy::default(),
        },
        &mut log,
        &mut cancel,
    )
    .expect_err("intermediate symlink refused");
    assert_eq!(err.rule, PathAdmissionRule::SymlinkNotAdmitted);

    // 3. Hardlinked file (nlink == 2) refused
    let hard_alias = fx.join("hard_alias.txt");
    fs::hard_link(&real_file, &hard_alias).expect("create hard link");
    let err = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Source,
            expected_kind: ExpectedKind::RegularFile,
            path: &real_file,
            logical_name: "hard",
            containment_root: Some(&root_cap),
            policy: PathAdmissionPolicy::default(),
        },
        &mut log,
        &mut cancel,
    )
    .expect_err("hardlinked file refused");
    assert_eq!(err.rule, PathAdmissionRule::HardlinkAliasForbidden);
}

#[cfg(unix)]
#[test]
fn hostile_ownership_mode_mount_and_platform_refused() {
    use std::os::unix::fs::PermissionsExt as _;

    let fx = TempFixture::new("hostile_meta");
    let mut log = BoundedAdmissionLog::default();
    let root_cap = admit_root_dir(fx.path(), LocationRole::Destination, &mut log);
    let mut cancel = never_cancel;

    let f = fx.join("data.bin");
    create_file(&f, b"payload");

    // 1. World-writable file refused
    fs::set_permissions(&f, fs::Permissions::from_mode(0o666)).expect("chmod 666");
    let err = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Source,
            expected_kind: ExpectedKind::RegularFile,
            path: &f,
            logical_name: "ww",
            containment_root: Some(&root_cap),
            policy: PathAdmissionPolicy::default(),
        },
        &mut log,
        &mut cancel,
    )
    .expect_err("world-writable must refuse");
    assert_eq!(err.rule, PathAdmissionRule::HostileMode);

    // Restore safe permissions, then test group-writable under strict policy
    fs::set_permissions(&f, fs::Permissions::from_mode(0o660)).expect("chmod 660");
    let mut strict_group = PathAdmissionPolicy::default();
    strict_group.ownership.forbid_group_writable = true;
    let err = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Source,
            expected_kind: ExpectedKind::RegularFile,
            path: &f,
            logical_name: "gw",
            containment_root: Some(&root_cap),
            policy: strict_group,
        },
        &mut log,
        &mut cancel,
    )
    .expect_err("group-writable must refuse under strict policy");
    assert_eq!(err.rule, PathAdmissionRule::HostileMode);

    // 2. Hostile ownership (UID not in allowlist) refused
    fs::set_permissions(&f, fs::Permissions::from_mode(0o600)).expect("chmod 600");
    let mut uid_policy = PathAdmissionPolicy::default();
    uid_policy.ownership = OwnershipPolicy {
        allowed_uids: vec![u32::MAX - 99],
        ..OwnershipPolicy::default()
    };
    let err = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Source,
            expected_kind: ExpectedKind::RegularFile,
            path: &f,
            logical_name: "uid",
            containment_root: Some(&root_cap),
            policy: uid_policy,
        },
        &mut log,
        &mut cancel,
    )
    .expect_err("hostile uid must refuse");
    assert_eq!(err.rule, PathAdmissionRule::HostileOwnership);

    // 3. Mount boundary crossing refused via mismatched expected_device
    let mut mount_policy = PathAdmissionPolicy::default();
    mount_policy.expected_device = Some(root_cap.identity().device.wrapping_add(1));
    let err = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Source,
            expected_kind: ExpectedKind::RegularFile,
            path: &f,
            logical_name: "mount",
            containment_root: Some(&root_cap),
            policy: mount_policy,
        },
        &mut log,
        &mut cancel,
    )
    .expect_err("mount boundary crossing must refuse");
    assert_eq!(err.rule, PathAdmissionRule::MountBoundaryCrossed);

    // 4. Unsupported platform guarantee refuses authority
    for plat in [
        PlatformDescriptorGuarantee::Unsupported,
        PlatformDescriptorGuarantee::UnixDescriptorNoFollow {
            kernel_nofollow: false,
            kernel_nonblock: false,
            kernel_directory: false,
        },
    ] {
        let mut p = PathAdmissionPolicy::default();
        p.platform_override = Some(plat);
        let err = admit_path(
            &PathAdmissionRequest {
                role: LocationRole::Source,
                expected_kind: ExpectedKind::RegularFile,
                path: &f,
                logical_name: "plat",
                containment_root: Some(&root_cap),
                policy: p,
            },
            &mut log,
            &mut cancel,
        )
        .expect_err("unsupported platform must refuse");
        assert_eq!(err.rule, PathAdmissionRule::UnsupportedPlatformSemantics);
    }
}

#[cfg(unix)]
#[test]
fn repository_boundaries_archive_submodules_nested_and_replacement_aba() {
    use std::os::unix::fs::symlink;

    let fx = TempFixture::new("repos");
    let mut log = BoundedAdmissionLog::default();
    let root_cap = admit_root_dir(fx.path(), LocationRole::Destination, &mut log);
    let mut cancel = never_cancel;

    // 1. Archive root (no .git) refused unless explicitly admitted
    let archive = fx.join("tarball_extract");
    fs::create_dir_all(&archive).expect("mkdir archive");
    create_file(&archive.join("Cargo.toml"), b"[package]\nname = \"x\"\n");
    let err = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Repository,
            expected_kind: ExpectedKind::Directory,
            path: &archive,
            logical_name: "arch",
            containment_root: Some(&root_cap),
            policy: PathAdmissionPolicy::default(),
        },
        &mut log,
        &mut cancel,
    )
    .expect_err("archive root refused by default");
    assert_eq!(err.rule, PathAdmissionRule::ArchiveRootUnadmitted);

    let mut allow_arch = PathAdmissionPolicy::default();
    allow_arch.allow_archive_root = true;
    let arch_cap = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::ArchiveRoot,
            expected_kind: ExpectedKind::Directory,
            path: &archive,
            logical_name: "arch",
            containment_root: Some(&root_cap),
            policy: allow_arch,
        },
        &mut log,
        &mut cancel,
    )
    .expect("explicitly admitted archive root succeeds");
    assert!(
        arch_cap
            .repository_identity()
            .expect("repo id")
            .is_archive_root
    );

    // 2. `.git` file pointer (submodule / linked worktree) refused by default
    let submod = fx.join("submod_repo");
    fs::create_dir_all(&submod).expect("mkdir submod");
    create_file(&submod.join(".git"), b"gitdir: ../.git/modules/submod\n");
    let err = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Sibling,
            expected_kind: ExpectedKind::Directory,
            path: &submod,
            logical_name: "submod",
            containment_root: Some(&root_cap),
            policy: PathAdmissionPolicy::default(),
        },
        &mut log,
        &mut cancel,
    )
    .expect_err(".git file pointer refused");
    assert_eq!(err.rule, PathAdmissionRule::SubmoduleOrLinkedWorktreeBoundary);

    // 3. `.git` symlink refused
    let real_git_target = fx.join("real_git_store");
    fs::create_dir_all(real_git_target.join("objects")).expect("mkdir git store");
    let sym_repo = fx.join("sym_repo");
    fs::create_dir_all(&sym_repo).expect("mkdir sym_repo");
    symlink(&real_git_target, sym_repo.join(".git")).expect("symlink .git");
    let err = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Repository,
            expected_kind: ExpectedKind::Directory,
            path: &sym_repo,
            logical_name: "symrepo",
            containment_root: Some(&root_cap),
            policy: PathAdmissionPolicy::default(),
        },
        &mut log,
        &mut cancel,
    )
    .expect_err(".git symlink refused");
    assert_eq!(err.rule, PathAdmissionRule::RepositoryGitBoundarySymlink);

    // 4. Nested repository boundary along intermediate directory refused
    let outer_repo = fx.join("outer_repo");
    create_clean_repo(&outer_repo, "ref: refs/heads/main\n");
    let inner_file = outer_repo.join("inner.txt");
    create_file(&inner_file, b"nested");
    let err = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Source,
            expected_kind: ExpectedKind::RegularFile,
            path: &inner_file,
            logical_name: "nested-child",
            containment_root: Some(&root_cap),
            policy: PathAdmissionPolicy::default(),
        },
        &mut log,
        &mut cancel,
    )
    .expect_err("intermediate nested .git boundary refused");
    assert_eq!(err.rule, PathAdmissionRule::NestedRepositoryBoundary);

    // 5. Repository replacement & ABA detection (identical pathname + identical HEAD text!)
    let live_repo = fx.join("live_sibling");
    create_clean_repo(&live_repo, "ref: refs/heads/main\n");
    let mut repo_cap = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Sibling,
            expected_kind: ExpectedKind::Directory,
            path: &live_repo,
            logical_name: "asupersync",
            containment_root: Some(&root_cap),
            policy: PathAdmissionPolicy::default(),
        },
        &mut log,
        &mut cancel,
    )
    .expect("admit live sibling");

    // Clean recheck passes
    repo_cap
        .verify_stability(&mut log, &mut cancel)
        .expect("stable repo passes");

    // Replace `.git` with a brand-new `.git` having IDENTICAL HEAD spelling!
    let moved_git = fx.join("moved_git_old");
    fs::rename(live_repo.join(".git"), &moved_git).expect("rename old .git");
    create_clean_repo(&live_repo, "ref: refs/heads/main\n");
    let err = repo_cap
        .verify_stability(&mut log, &mut cancel)
        .expect_err("replaced .git with identical HEAD spelling must be caught!");
    assert_eq!(err.rule, PathAdmissionRule::RepositoryReplacementDetected);
}

#[test]
fn overlapping_destinations_and_aliases_refused() {
    let fx = TempFixture::new("overlap");
    let mut log = BoundedAdmissionLog::default();
    let root_cap = admit_root_dir(fx.path(), LocationRole::Destination, &mut log);
    let mut cancel = never_cancel;

    let src_dir = fx.join("src");
    let dst_inside_src = src_dir.join("dst");
    let separate_dst = fx.join("separate_dst");
    fs::create_dir_all(&dst_inside_src).expect("mkdir nested");
    fs::create_dir_all(&separate_dst).expect("mkdir separate");

    let src_cap = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Source,
            expected_kind: ExpectedKind::Directory,
            path: &src_dir,
            logical_name: "src",
            containment_root: Some(&root_cap),
            policy: PathAdmissionPolicy::default(),
        },
        &mut log,
        &mut cancel,
    )
    .expect("admit src");
    let dst_nested_cap = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Destination,
            expected_kind: ExpectedKind::Directory,
            path: &dst_inside_src,
            logical_name: "dst-nested",
            containment_root: Some(&root_cap),
            policy: PathAdmissionPolicy::default(),
        },
        &mut log,
        &mut cancel,
    )
    .expect("admit nested dst");
    let dst_sep_cap = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Destination,
            expected_kind: ExpectedKind::Directory,
            path: &separate_dst,
            logical_name: "dst-sep",
            containment_root: Some(&root_cap),
            policy: PathAdmissionPolicy::default(),
        },
        &mut log,
        &mut cancel,
    )
    .expect("admit separate dst");

    // Disjoint src & separate_dst pass
    verify_disjoint_slots(&[&src_cap, &dst_sep_cap], CheckMask::ALL, &mut log)
        .expect("disjoint slots pass");

    // Overlapping src & dst_inside_src refused
    let err = verify_disjoint_slots(&[&src_cap, &dst_nested_cap], CheckMask::ALL, &mut log)
        .expect_err("overlapping destination refused");
    assert_eq!(err.rule, PathAdmissionRule::DestinationOverlap);

    // Same-inode alias refused
    let src_alias = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Destination,
            expected_kind: ExpectedKind::Directory,
            path: &src_dir,
            logical_name: "alias",
            containment_root: Some(&root_cap),
            policy: PathAdmissionPolicy::default(),
        },
        &mut log,
        &mut cancel,
    )
    .expect("admit alias");
    let err = verify_disjoint_slots(&[&src_cap, &src_alias], CheckMask::ALL, &mut log)
        .expect_err("same-inode alias refused");
    assert_eq!(err.rule, PathAdmissionRule::DescriptorAliasOverlap);
}

#[test]
fn g3_relocation_and_equivalent_path_metamorphics_preserve_semantic_identity() {
    let fx = TempFixture::new("g3_meta");
    let mut log = BoundedAdmissionLog::default();
    let mut cancel = never_cancel;

    // 1. Relocated identical repository: same semantic_source_id, distinct capability_id!
    let loc_a = fx.join("mount_alpha/asupersync");
    let loc_b = fx.join("mount_beta/nested/asupersync");
    create_clean_repo(&loc_a, "4a12520dedb342dc2810cbe8af877efaa77e858e\n");
    create_clean_repo(&loc_b, "4a12520dedb342dc2810cbe8af877efaa77e858e\n");

    let cap_a = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Sibling,
            expected_kind: ExpectedKind::Directory,
            path: &loc_a,
            logical_name: "asupersync",
            containment_root: None,
            policy: PathAdmissionPolicy::default(),
        },
        &mut log,
        &mut cancel,
    )
    .expect("admit loc_a");
    let cap_b = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Sibling,
            expected_kind: ExpectedKind::Directory,
            path: &loc_b,
            logical_name: "asupersync",
            containment_root: None,
            policy: PathAdmissionPolicy::default(),
        },
        &mut log,
        &mut cancel,
    )
    .expect("admit loc_b");

    assert_eq!(
        cap_a.semantic_source_id(),
        cap_b.semantic_source_id(),
        "G3 relocation must preserve semantic source identity"
    );
    assert_ne!(
        cap_a.capability_id(),
        cap_b.capability_id(),
        "G3 relocation must NOT conflate distinct descriptor capabilities"
    );
    assert_ne!(cap_a.generation(), cap_b.generation());

    // 2. Equivalent path spelling with `.` segments preserves semantic_source_id
    let f = fx.join("docs/lock.json");
    create_file(&f, b"{\"schema\":\"v2\"}");
    let equiv_path = fx.path().join(".").join("docs").join(".").join("lock.json");
    let file_a = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Source,
            expected_kind: ExpectedKind::RegularFile,
            path: &f,
            logical_name: "lock",
            containment_root: None,
            policy: PathAdmissionPolicy::default(),
        },
        &mut log,
        &mut cancel,
    )
    .expect("admit clean path");
    let file_b = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Source,
            expected_kind: ExpectedKind::RegularFile,
            path: &equiv_path,
            logical_name: "lock",
            containment_root: None,
            policy: PathAdmissionPolicy::default(),
        },
        &mut log,
        &mut cancel,
    )
    .expect("admit equivalent path");

    assert_eq!(file_a.semantic_source_id(), file_b.semantic_source_id());
    assert_ne!(file_a.capability_id(), file_b.capability_id());
    assert!(file_a.identity().same_object(&file_b.identity()));
}

#[cfg(unix)]
#[test]
fn g4_swap_and_cancellation_injection_at_every_check_use_boundary() {
    use std::os::unix::fs::symlink;

    let fx = TempFixture::new("g4_swaps");
    let mut log = BoundedAdmissionLog::default();
    let root_cap = admit_root_dir(fx.path(), LocationRole::Destination, &mut log);
    let decoy = fx.join("decoy.txt");
    create_file(&decoy, b"decoy");

    // Boundary 1: swap target to symlink right after ancestor walk, before open!
    let target1 = fx.join("t1.txt");
    create_file(&target1, b"orig");
    let mut cancel = never_cancel;
    let err = admit_path_with_hooks(
        &PathAdmissionRequest {
            role: LocationRole::Source,
            expected_kind: ExpectedKind::RegularFile,
            path: &target1,
            logical_name: "t1",
            containment_root: Some(&root_cap),
            policy: PathAdmissionPolicy::default(),
        },
        CheckMask::ALL,
        &mut log,
        &mut cancel,
        &mut |b| {
            if b == CheckUseBoundary::AfterAncestorWalkBeforeOpen {
                fs::remove_file(&target1).expect("unlink t1");
                symlink(&decoy, &target1).expect("swap symlink");
            }
            Ok(())
        },
    )
    .expect_err("swap before open caught");
    assert_eq!(err.rule, PathAdmissionRule::SymlinkNotAdmitted);

    // Boundary 2: unlink + recreate ABA right after open(), before identity verify!
    let target2 = fx.join("t2.txt");
    create_file(&target2, b"identical-aba-bytes");
    let err = admit_path_with_hooks(
        &PathAdmissionRequest {
            role: LocationRole::Source,
            expected_kind: ExpectedKind::RegularFile,
            path: &target2,
            logical_name: "t2",
            containment_root: Some(&root_cap),
            policy: PathAdmissionPolicy::default(),
        },
        CheckMask::ALL,
        &mut log,
        &mut cancel,
        &mut |b| {
            if b == CheckUseBoundary::AfterOpenBeforeIdentityVerify {
                let moved = fx.join("t2_moved.txt");
                fs::rename(&target2, &moved).expect("move t2");
                create_file(&target2, b"identical-aba-bytes");
            }
            Ok(())
        },
    )
    .expect_err("ABA swap after open caught");
    assert_eq!(err.rule, PathAdmissionRule::CheckUseSwapDetected);

    // Boundary 3: swap at BeforeMutation prevents mutate closure from ever running!
    let target3 = fx.join("t3.txt");
    create_file(&target3, b"clean");
    let mut cap3 = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Publication,
            expected_kind: ExpectedKind::RegularFile,
            path: &target3,
            logical_name: "t3",
            containment_root: Some(&root_cap),
            policy: PathAdmissionPolicy::default(),
        },
        &mut log,
        &mut cancel,
    )
    .expect("admit t3");

    let mut mutated = false;
    let err = execute_under_stability_guard(
        &mut cap3,
        &mut log,
        &mut cancel,
        |b| {
            if b == CheckUseBoundary::BeforeMutation {
                let moved = fx.join("t3_moved.txt");
                fs::rename(&target3, &moved).expect("move t3");
                create_file(&target3, b"clean");
            }
            Ok(())
        },
        |_| {
            mutated = true;
            Ok(())
        },
    )
    .expect_err("swap before mutation must refuse before calling mutate");
    assert_eq!(err.rule, PathAdmissionRule::AbaReplacementDetected);
    assert!(!mutated, "mutate closure MUST NOT execute after swap");

    // Cancellation at every boundary fails closed before authority
    let target4 = fx.join("t4.txt");
    create_file(&target4, b"cancel-me");
    for cancel_at in [
        CheckUseBoundary::BeforePreflight,
        CheckUseBoundary::AfterAncestorWalkBeforeOpen,
        CheckUseBoundary::AfterOpenBeforeIdentityVerify,
        CheckUseBoundary::AfterIdentityBeforeRepositoryCheck,
    ] {
        let armed = AtomicBool::new(false);
        let mut hooked_cancel = || armed.load(Ordering::Relaxed);
        let err = admit_path_with_hooks(
            &PathAdmissionRequest {
                role: LocationRole::Source,
                expected_kind: ExpectedKind::RegularFile,
                path: &target4,
                logical_name: "t4",
                containment_root: Some(&root_cap),
                policy: PathAdmissionPolicy::default(),
            },
            CheckMask::ALL,
            &mut log,
            &mut hooked_cancel,
            &mut |b| {
                if b == cancel_at {
                    armed.store(true, Ordering::Relaxed);
                }
                Ok(())
            },
        )
        .expect_err("cancellation at boundary must refuse");
        assert_eq!(err.rule, PathAdmissionRule::CancelledBeforeAuthority);
    }
}

#[test]
fn concurrent_replacement_never_silently_admits_swapped_object() {
    let fx = TempFixture::new("concurrent_race");
    let target = fx.join("race.txt");
    let staging = fx.join("race.tmp");
    create_file(&target, b"version-0");

    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let target_bg = target.clone();
    let staging_bg = staging.clone();

    let racer = thread::spawn(move || {
        let mut iter = 1u64;
        while !stop_bg.load(Ordering::Relaxed) {
            if let Ok(mut f) = File::create(&staging_bg) {
                let _ = write!(f, "version-{iter}");
                let _ = fs::rename(&staging_bg, &target_bg);
            }
            iter = iter.wrapping_add(1);
        }
    });

    let mut log = BoundedAdmissionLog::default();
    let mut cancel = never_cancel;
    let mut observed_swap_or_io = 0usize;
    let mut verified_clean = 0usize;

    for _ in 0..80 {
        match admit_path(
            &PathAdmissionRequest {
                role: LocationRole::Source,
                expected_kind: ExpectedKind::RegularFile,
                path: &target,
                logical_name: "race",
                containment_root: None,
                policy: PathAdmissionPolicy::default(),
            },
            &mut log,
            &mut cancel,
        ) {
            Ok(mut cap) => {
                // If admitted, the pinned descriptor MUST remain valid even
                // while background thread renames over the pathname.
                match cap.verify_stability(&mut log, &mut cancel) {
                    Ok(()) => verified_clean += 1,
                    Err(e) => {
                        assert!(
                            matches!(
                                e.rule,
                                PathAdmissionRule::AbaReplacementDetected
                                    | PathAdmissionRule::CheckUseSwapDetected
                                    | PathAdmissionRule::IoFailure
                            ),
                            "unexpected verify_stability error during concurrent rename race: {e:?}"
                        );
                        observed_swap_or_io += 1;
                    }
                }
            }
            Err(e) => {
                assert!(
                    matches!(
                        e.rule,
                        PathAdmissionRule::CheckUseSwapDetected
                            | PathAdmissionRule::IoFailure
                            | PathAdmissionRule::AbaReplacementDetected
                            | PathAdmissionRule::HardlinkAliasForbidden
                    ),
                    "unexpected admit_path error during concurrent rename race: {e:?}"
                );
                observed_swap_or_io += 1;
            }
        }
    }

    stop.store(true, Ordering::Relaxed);
    racer.join().expect("join racer thread");
    assert_eq!(verified_clean + observed_swap_or_io, 80);
}

#[cfg(unix)]
#[test]
fn mutation_tests_kill_every_removed_guard() {
    use std::os::unix::fs::{PermissionsExt as _, symlink};

    let fx = TempFixture::new("mutations");
    let mut log = BoundedAdmissionLog::default();
    let root_cap = admit_root_dir(fx.path(), LocationRole::Destination, &mut log);
    let mut cancel = never_cancel;

    // Helper verifying that with CheckMask::ALL it refuses, and with one guard
    // mutated off it admits — proving every guard is independently necessary.
    let real_file = fx.join("m.txt");
    create_file(&real_file, b"guard");

    // 1. Lexical hygiene guard (relative path)
    let rel_req = PathAdmissionRequest {
        role: LocationRole::Source,
        expected_kind: ExpectedKind::RegularFile,
        path: Path::new("m.txt"),
        logical_name: "m",
        containment_root: Some(&root_cap),
        policy: PathAdmissionPolicy::default(),
    };
    assert!(admit_path(&rel_req, &mut log, &mut cancel).is_err());
    let mut mask = CheckMask::ALL;
    mask.check_lexical_hygiene = false;
    assert!(admit_path_with_hooks(&rel_req, mask, &mut log, &mut cancel, &mut |_| Ok(())).is_ok());

    // 2. Platform guarantee guard
    let mut plat_policy = PathAdmissionPolicy::default();
    plat_policy.platform_override = Some(PlatformDescriptorGuarantee::Unsupported);
    let plat_req = PathAdmissionRequest {
        role: LocationRole::Source,
        expected_kind: ExpectedKind::RegularFile,
        path: &real_file,
        logical_name: "m",
        containment_root: Some(&root_cap),
        policy: plat_policy,
    };
    assert!(admit_path(&plat_req, &mut log, &mut cancel).is_err());
    let mut mask = CheckMask::ALL;
    mask.check_platform_guarantee = false;
    assert!(admit_path_with_hooks(&plat_req, mask, &mut log, &mut cancel, &mut |_| Ok(())).is_ok());

    // 3. Symlink ancestor guard
    let sub = fx.join("real_sub");
    create_file(&sub.join("f.txt"), b"x");
    let sym_sub = fx.join("sym_sub");
    symlink(&sub, &sym_sub).expect("symlink sub");
    let sym_req = PathAdmissionRequest {
        role: LocationRole::Source,
        expected_kind: ExpectedKind::RegularFile,
        path: &sym_sub.join("f.txt"),
        logical_name: "m",
        containment_root: Some(&root_cap),
        policy: PathAdmissionPolicy::default(),
    };
    assert!(admit_path(&sym_req, &mut log, &mut cancel).is_err());
    let mut mask = CheckMask::ALL;
    mask.check_symlink_ancestors = false;
    assert!(admit_path_with_hooks(&sym_req, mask, &mut log, &mut cancel, &mut |_| Ok(())).is_ok());

    // 4. Mount boundary guard
    let mut dev_policy = PathAdmissionPolicy::default();
    dev_policy.expected_device = Some(root_cap.identity().device.wrapping_add(5));
    let dev_req = PathAdmissionRequest {
        role: LocationRole::Source,
        expected_kind: ExpectedKind::RegularFile,
        path: &real_file,
        logical_name: "m",
        containment_root: Some(&root_cap),
        policy: dev_policy,
    };
    assert!(admit_path(&dev_req, &mut log, &mut cancel).is_err());
    let mut mask = CheckMask::ALL;
    mask.check_mount_boundary = false;
    assert!(admit_path_with_hooks(&dev_req, mask, &mut log, &mut cancel, &mut |_| Ok(())).is_ok());

    // 5. Ownership guard
    let mut uid_policy = PathAdmissionPolicy::default();
    uid_policy.ownership.allowed_uids = vec![u32::MAX - 5];
    let uid_req = PathAdmissionRequest {
        role: LocationRole::Source,
        expected_kind: ExpectedKind::RegularFile,
        path: &real_file,
        logical_name: "m",
        containment_root: Some(&root_cap),
        policy: uid_policy,
    };
    assert!(admit_path(&uid_req, &mut log, &mut cancel).is_err());
    let mut mask = CheckMask::ALL;
    mask.check_ownership = false;
    assert!(admit_path_with_hooks(&uid_req, mask, &mut log, &mut cancel, &mut |_| Ok(())).is_ok());

    // 6. Mode guard
    let ww = fx.join("ww.txt");
    create_file(&ww, b"ww");
    fs::set_permissions(&ww, fs::Permissions::from_mode(0o666)).expect("chmod 666");
    let ww_req = PathAdmissionRequest {
        role: LocationRole::Source,
        expected_kind: ExpectedKind::RegularFile,
        path: &ww,
        logical_name: "ww",
        containment_root: Some(&root_cap),
        policy: PathAdmissionPolicy::default(),
    };
    assert!(admit_path(&ww_req, &mut log, &mut cancel).is_err());
    let mut mask = CheckMask::ALL;
    mask.check_mode = false;
    assert!(admit_path_with_hooks(&ww_req, mask, &mut log, &mut cancel, &mut |_| Ok(())).is_ok());

    // 7. Hardlink guard
    let hl_a = fx.join("hl_a.txt");
    let hl_b = fx.join("hl_b.txt");
    create_file(&hl_a, b"hl");
    fs::hard_link(&hl_a, &hl_b).expect("hard link");
    let hl_req = PathAdmissionRequest {
        role: LocationRole::Source,
        expected_kind: ExpectedKind::RegularFile,
        path: &hl_a,
        logical_name: "hl",
        containment_root: Some(&root_cap),
        policy: PathAdmissionPolicy::default(),
    };
    assert!(admit_path(&hl_req, &mut log, &mut cancel).is_err());
    let mut mask = CheckMask::ALL;
    mask.check_hardlinks = false;
    assert!(admit_path_with_hooks(&hl_req, mask, &mut log, &mut cancel, &mut |_| Ok(())).is_ok());

    // 8. Repository boundary guard (archive root)
    let arch = fx.join("no_git_dir");
    fs::create_dir_all(&arch).expect("mkdir arch");
    let arch_req = PathAdmissionRequest {
        role: LocationRole::Repository,
        expected_kind: ExpectedKind::Directory,
        path: &arch,
        logical_name: "arch",
        containment_root: Some(&root_cap),
        policy: PathAdmissionPolicy::default(),
    };
    assert!(admit_path(&arch_req, &mut log, &mut cancel).is_err());
    let mut mask = CheckMask::ALL;
    mask.check_repository_boundary = false;
    assert!(admit_path_with_hooks(&arch_req, mask, &mut log, &mut cancel, &mut |_| Ok(())).is_ok());

    // 9. Before/after stability guard (ABA replacement)
    let aba = fx.join("aba.txt");
    create_file(&aba, b"same");
    let mut aba_cap = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Source,
            expected_kind: ExpectedKind::RegularFile,
            path: &aba,
            logical_name: "aba",
            containment_root: Some(&root_cap),
            policy: PathAdmissionPolicy::default(),
        },
        &mut log,
        &mut cancel,
    )
    .expect("admit aba");
    fs::rename(&aba, fx.join("aba_old.txt")).expect("move aba");
    create_file(&aba, b"same");
    assert!(aba_cap.verify_stability(&mut log, &mut cancel).is_err());
    let mut mask = CheckMask::ALL;
    mask.check_before_after_stability = false;
    assert!(aba_cap
        .verify_stability_with_mask(mask, &mut log, &mut cancel)
        .is_ok());

    // 10. Overlap guard
    let cap1 = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Source,
            expected_kind: ExpectedKind::RegularFile,
            path: &real_file,
            logical_name: "c1",
            containment_root: Some(&root_cap),
            policy: PathAdmissionPolicy::default(),
        },
        &mut log,
        &mut cancel,
    )
    .expect("admit c1");
    let cap2 = admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Destination,
            expected_kind: ExpectedKind::RegularFile,
            path: &real_file,
            logical_name: "c2",
            containment_root: Some(&root_cap),
            policy: PathAdmissionPolicy::default(),
        },
        &mut log,
        &mut cancel,
    )
    .expect("admit c2");
    assert!(verify_disjoint_slots(&[&cap1, &cap2], CheckMask::ALL, &mut log).is_err());
    let mut mask = CheckMask::ALL;
    mask.check_overlap = false;
    assert!(verify_disjoint_slots(&[&cap1, &cap2], mask, &mut log).is_ok());

    // 11. Containment guard (target outside containment root)
    let inner_root_dir = fx.join("inner_root");
    let outside_file = fx.join("outside.txt");
    fs::create_dir_all(&inner_root_dir).expect("mkdir inner_root");
    create_file(&outside_file, b"outside");
    let inner_root_cap = admit_root_dir(&inner_root_dir, LocationRole::Destination, &mut log);
    let escape_req = PathAdmissionRequest {
        role: LocationRole::Source,
        expected_kind: ExpectedKind::RegularFile,
        path: &outside_file,
        logical_name: "escape",
        containment_root: Some(&inner_root_cap),
        policy: PathAdmissionPolicy::default(),
    };
    assert_eq!(
        admit_path(&escape_req, &mut log, &mut cancel)
            .expect_err("escaped path refused")
            .rule,
        PathAdmissionRule::ContainmentBroken
    );
    let mut mask = CheckMask::ALL;
    mask.check_containment = false;
    assert!(
        admit_path_with_hooks(&escape_req, mask, &mut log, &mut cancel, &mut |_| Ok(())).is_ok(),
        "removing check_containment allows outside path to slip through"
    );
}

#[test]
fn bounded_logs_retain_descriptor_identities_and_enforce_caps() {
    let fx = TempFixture::new("bounded_log");
    let f = fx.join("item.txt");
    create_file(&f, b"logged");

    let mut log = BoundedAdmissionLog::with_caps(2, 512);
    let mut cancel = never_cancel;
    for _ in 0..5 {
        let mut cap = admit_path(
            &PathAdmissionRequest {
                role: LocationRole::Source,
                expected_kind: ExpectedKind::RegularFile,
                path: &f,
                logical_name: "item",
                containment_root: None,
                policy: PathAdmissionPolicy::default(),
            },
            &mut log,
            &mut cancel,
        )
        .expect("admit item");
        cap.verify_stability(&mut log, &mut cancel)
            .expect("verify stability");
    }

    assert_eq!(log.entries().len(), 2, "entry cap strictly enforced");
    assert!(log.estimated_bytes() <= 512, "byte cap strictly enforced");
    assert_eq!(
        log.dropped_entries(),
        8,
        "10 total events - 2 retained = 8 dropped"
    );

    let first = &log.entries()[0];
    assert_eq!(first.state, AdmissionLogState::Admitted);
    assert!(first.device.is_some());
    assert!(first.inode.is_some());
    assert!(first.mode.is_some());
    assert_eq!(first.nlink, Some(1));
    assert!(first.generation >= 1);
    assert_ne!(first.capability_prefix, [0u8; 8]);
}
