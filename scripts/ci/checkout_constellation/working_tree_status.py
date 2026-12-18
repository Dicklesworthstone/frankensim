# Helper of scripts/ci/checkout_constellation.sh (run as python3 -I working_tree_status.py ...).
import hashlib
import json
import os
import stat
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

VERIFY_BATCH_MODE = len(sys.argv) >= 2 and sys.argv[1] == "--verify-batch"
expected_head_arg = None
root = b""
if not VERIFY_BATCH_MODE:
    positional_args = []
    _argi = 1
    while _argi < len(sys.argv):
        if sys.argv[_argi] == "--expected-head":
            if _argi + 1 >= len(sys.argv):
                print("FATAL: --expected-head requires a commit SHA argument", file=sys.stderr)
                raise SystemExit(2)
            expected_head_arg = sys.argv[_argi + 1].encode("ascii")
            _argi += 2
        else:
            positional_args.append(sys.argv[_argi])
            _argi += 1
    if len(positional_args) != 1:
        print(
            "FATAL: usage: working_tree_status.py [--expected-head <sha>] <repo>",
            file=sys.stderr,
        )
        raise SystemExit(2)
    root = os.fsencode(positional_args[0])
FILE_MODE_OBSERVABLE = os.name != "nt"

git_environment = os.environ.copy()
git_environment["GIT_OPTIONAL_LOCKS"] = "0"
git_environment["GIT_NO_REPLACE_OBJECTS"] = "1"
for inherited in (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_NAMESPACE",
    "GIT_PREFIX",
    "GIT_REPLACE_REF_BASE",
    "GIT_SHALLOW_FILE",
    "GIT_CEILING_DIRECTORIES",
    "GIT_DISCOVERY_ACROSS_FILESYSTEM",
    "GIT_CONFIG",
    "GIT_CONFIG_COUNT",
    "GIT_CONFIG_PARAMETERS",
    "GIT_CONFIG_GLOBAL",
    "GIT_CONFIG_SYSTEM",
    "GIT_CONFIG_NOSYSTEM",
    "GIT_ATTR_NOSYSTEM",
    "GIT_ATTR_SOURCE",
    "GIT_TEMPLATE_DIR",
    "GIT_DEFAULT_HASH",
    "GIT_DEFAULT_REF_FORMAT",
    "GIT_REFERENCE_BACKEND",
    "GIT_EXEC_PATH",
    "GIT_EXTERNAL_DIFF",
    "GIT_ASKPASS",
    "SSH_ASKPASS",
    "GIT_SSH",
    "GIT_SSH_COMMAND",
    "GIT_PROXY_COMMAND",
    "GIT_ALLOW_PROTOCOL",
    "GIT_PROTOCOL_FROM_USER",
    "GIT_TERMINAL_PROMPT",
    "GIT_QUARANTINE_PATH",
    "GIT_REDIRECT_STDIN",
    "GIT_REDIRECT_STDOUT",
    "GIT_REDIRECT_STDERR",
    "GIT_LITERAL_PATHSPECS",
    "GIT_GLOB_PATHSPECS",
    "GIT_NOGLOB_PATHSPECS",
    "GIT_ICASE_PATHSPECS",
    "GIT_TRACE",
    "GIT_TRACE_CURL",
    "GIT_TRACE_CURL_NO_DATA",
    "GIT_TRACE_FSMONITOR",
    "GIT_TRACE_PACK_ACCESS",
    "GIT_TRACE_PACKET",
    "GIT_TRACE_PACKFILE",
    "GIT_TRACE_PERFORMANCE",
    "GIT_TRACE_REFS",
    "GIT_TRACE_SETUP",
    "GIT_TRACE_SHALLOW",
    "GIT_TRACE2",
    "GIT_TRACE2_EVENT",
    "GIT_TRACE2_PERF",
    "GIT_NO_LAZY_FETCH",
):
    git_environment.pop(inherited, None)
git_environment["GIT_CONFIG_NOSYSTEM"] = "1"
git_environment["GIT_ATTR_NOSYSTEM"] = "1"
git_environment["GIT_CONFIG_GLOBAL"] = os.devnull
git_environment["GIT_TERMINAL_PROMPT"] = "0"
git_environment["GIT_NO_LAZY_FETCH"] = "1"

def git_argv(repo, *args):
    return [
        "git",
        "-c", f"core.hooksPath={os.devnull}",
        "-c", f"core.attributesFile={os.devnull}",
        "-c", "credential.helper=",
        "-c", "protocol.allow=never",
        "-c", "protocol.file.allow=always",
        "-c", "protocol.https.allow=always",
        "-c", "protocol.ssh.allow=always",
        "-C", repo,
        *args,
    ]

def run_git(repo, *args):
    return subprocess.run(
        git_argv(repo, *args),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        env=git_environment,
    )

def git(repo, *args):
    completed = run_git(repo, *args)
    if completed.returncode != 0:
        detail = completed.stderr.decode(errors="backslashreplace").strip()
        raise RuntimeError(f"git {args!r} in {repo!r} failed: {detail}")
    return completed.stdout

def git_stdin(repo, data, *args):
    completed = subprocess.run(
        git_argv(repo, *args),
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        env=git_environment,
    )
    if completed.returncode != 0:
        detail = completed.stderr.decode(errors="backslashreplace").strip()
        raise RuntimeError(f"git {args!r} in {repo!r} failed: {detail}")
    return completed.stdout

def git_line(repo, *args):
    output = git(repo, *args)
    if not output.endswith(b"\n"):
        raise RuntimeError(f"git {args!r} in {repo!r} returned no terminal newline")
    return output[:-1]

def optional_head(repo):
    completed = run_git(repo, "rev-parse", "--verify", "-q", "HEAD")
    if completed.returncode == 1 and not completed.stdout:
        return None
    if completed.returncode != 0:
        detail = completed.stderr.decode(errors="backslashreplace").strip()
        raise RuntimeError(f"cannot read HEAD in {repo!r}: {detail}")
    if not completed.stdout.endswith(b"\n"):
        raise RuntimeError(f"git rev-parse HEAD in {repo!r} returned no terminal newline")
    return completed.stdout[:-1]

def executable_config_key(key):
    key = key.lower()
    return (
        key.startswith((b"include.", b"includeif.", b"filter."))
        or key in {
            b"core.fsmonitor",
            b"core.hookspath",
            b"core.sshcommand",
            b"core.gitproxy",
            b"core.alternaterefscommand",
            b"core.askpass",
            b"credential.helper",
            b"extensions.refstorage",
            b"fetch.bundleuri",
            b"fetch.uriprotocols",
            b"gc.recentobjectshook",
            b"protocol.allow",
        }
        or (key.startswith(b"protocol.") and key.endswith(b".allow"))
        or (key.startswith(b"credential.") and key.endswith(b".helper"))
        or (
            key.startswith(b"remote.")
            and key.endswith((b".uploadpack", b".receivepack", b".vcs"))
        )
        or (key.startswith(b"submodule.") and key.endswith(b".update"))
        or (
            key.startswith(b"url.")
            and key.endswith((b".insteadof", b".pushinsteadof"))
        )
    )

def require_no_executable_config(repo):
    worktree_config = run_git(
        repo,
        "config",
        "--local",
        "--no-includes",
        "--type=bool",
        "--get-all",
        "extensions.worktreeConfig",
    )
    if (
        worktree_config.returncode == 1
        and not worktree_config.stdout
        and not worktree_config.stderr
    ):
        worktree_config_enabled = False
    elif worktree_config.returncode != 0:
        detail = worktree_config.stderr.decode(errors="backslashreplace").strip()
        raise RuntimeError(
            "cannot inspect extensions.worktreeConfig in "
            f"{repo!r}: {detail}"
        )
    elif worktree_config.stderr:
        detail = worktree_config.stderr.decode(errors="backslashreplace").strip()
        raise RuntimeError(
            "extensions.worktreeConfig inspection emitted an unexpected "
            f"diagnostic in {repo!r}: {detail}"
        )
    elif worktree_config.stdout == b"true\n":
        worktree_config_enabled = True
    elif worktree_config.stdout == b"false\n":
        worktree_config_enabled = False
    else:
        raise RuntimeError(
            "extensions.worktreeConfig must have exactly one canonical "
            "boolean value"
        )
    for config_scope in ("--local", "--worktree"):
        if config_scope == "--worktree" and not worktree_config_enabled:
            continue
        inventory = git(
            repo,
            "config",
            config_scope,
            "--null",
            "--name-only",
            "--no-includes",
            "--list",
        )
        if inventory and not inventory.endswith(b"\0"):
            raise RuntimeError(
                f"{config_scope} Git configuration inventory is not NUL-terminated"
            )
        for key in filter(None, inventory.split(b"\0")):
            if executable_config_key(key):
                raise RuntimeError(
                    f"{config_scope} Git configuration authority {key!r} may "
                    "execute code or redirect history; remove it before bootstrap "
                    "verification"
                )

def windows_reparse_point(metadata):
    if os.name != "nt":
        return False
    attributes = getattr(metadata, "st_file_attributes", None)
    if attributes is None:
        raise RuntimeError("Windows file metadata lacks reparse-point attributes")
    return bool(attributes & 0x400)

def git_marker(repo):
    marker = os.path.join(repo, b".git")
    try:
        metadata = os.lstat(marker)
    except FileNotFoundError:
        return None
    if windows_reparse_point(metadata):
        raise RuntimeError(f"unsupported reparse-point .git marker at {marker!r}")
    if stat.S_ISREG(metadata.st_mode):
        return b"file"
    if stat.S_ISDIR(metadata.st_mode):
        return b"directory"
    raise RuntimeError(f"unsupported .git marker type at {marker!r}")

def safe_repository_path(repo, require_marker=True):
    repo = os.fsencode(repo)
    try:
        metadata = os.lstat(repo)
    except FileNotFoundError as error:
        raise RuntimeError(f"repository root is absent at {repo!r}") from error
    if stat.S_ISLNK(metadata.st_mode) or windows_reparse_point(metadata):
        raise RuntimeError(f"repository root must not be a link or reparse point: {repo!r}")
    if not stat.S_ISDIR(metadata.st_mode):
        raise RuntimeError(f"repository root is not a directory: {repo!r}")
    repo = os.path.realpath(repo)
    if require_marker and git_marker(repo) is None:
        raise RuntimeError(f"repository has no .git marker at {repo!r}")
    return repo

def repository_boundary(repo, require_marker=True):
    repo = safe_repository_path(repo, require_marker)
    if git_line(repo, "rev-parse", "--is-inside-work-tree") != b"true":
        raise RuntimeError(f"repository is not a worktree at {repo!r}")
    prefix = git_line(repo, "rev-parse", "--show-prefix")
    if prefix:
        raise RuntimeError(
            f"repository path is not its exact worktree root: path={repo!r}, prefix={prefix!r}"
        )
    return repo

HFS_IGNORED_UTF8 = (
    b"\xe2\x80\x8c", b"\xe2\x80\x8d", b"\xe2\x80\x8e", b"\xe2\x80\x8f",
    b"\xe2\x80\xaa", b"\xe2\x80\xab", b"\xe2\x80\xac", b"\xe2\x80\xad",
    b"\xe2\x80\xae", b"\xe2\x81\xaa", b"\xe2\x81\xab", b"\xe2\x81\xac",
    b"\xe2\x81\xad", b"\xe2\x81\xae", b"\xe2\x81\xaf", b"\xef\xbb\xbf",
)

def windows_ntfs_fallback_alias(component, prefix):
    candidate = component.rstrip(b" .").lower()
    if len(candidate) != 8:
        return False
    saw_tilde = False
    for index, byte in enumerate(candidate):
        if saw_tilde:
            if not 0x30 <= byte <= 0x39:
                return False
        elif byte == 0x7E:
            if index + 1 >= len(candidate) or not 0x31 <= candidate[index + 1] <= 0x39:
                return False
            saw_tilde = True
        elif index >= 6 or byte != prefix[index]:
            return False
    return saw_tilde

def windows_gitmodules_alias(component):
    candidate = component.rstrip(b" .").lower()
    return (
        candidate == b".gitmodules"
        or (
            len(candidate) == 8
            and candidate[:7] == b"gitmod~"
            and candidate[7:8] in {b"1", b"2", b"3", b"4"}
        )
        or windows_ntfs_fallback_alias(candidate, b"gi7eba")
    )

_VALIDATED_WORKTREE_PATHS = set()


def validate_git_worktree_path(relative, symlink=False):
    cache_key = (relative, symlink)
    if cache_key in _VALIDATED_WORKTREE_PATHS:
        return relative
    if not relative or b"\0" in relative:
        raise RuntimeError(f"git emitted an empty or NUL-bearing path: {relative!r}")
    components = relative.split(b"/")
    if relative.startswith(b"/") or relative.endswith(b"/") or any(
        component in {b"", b".", b".."} for component in components
    ):
        raise RuntimeError(f"git emitted an unsafe working-tree path: {relative!r}")
    check_hfs_utf8 = not relative.isascii()
    for component in components:
        if component.lower() == b".git":
            raise RuntimeError(
                f"git emitted a path through repository metadata: {relative!r}"
            )
        if symlink and component.lower() == b".gitmodules":
            raise RuntimeError(
                f"git emitted a forbidden .gitmodules symlink: {relative!r}"
            )
        if check_hfs_utf8 and any(sequence in component for sequence in HFS_IGNORED_UTF8):
            raise RuntimeError(
                f"git emitted an HFS-ambiguous Unicode path: {relative!r}"
            )
        if os.name == "nt":
            windows_alias = component.rstrip(b" .").lower()
            short_name = windows_alias[4:] if windows_alias.startswith(b"git~") else b""
            if windows_alias == b".git" or (
                1 <= len(short_name) <= 6 and short_name.isdigit()
            ):
                raise RuntimeError(
                    f"git emitted a Windows .git alias: {relative!r}"
                )
            if symlink and windows_gitmodules_alias(component):
                raise RuntimeError(
                    f"git emitted a Windows .gitmodules symlink alias: {relative!r}"
                )
    if os.name == "nt" and (b"\\" in relative or b":" in relative):
        raise RuntimeError(
            "git emitted a rooted, drive-qualified, backslash, or "
            f"alternate-stream path: {relative!r}"
        )
    _VALIDATED_WORKTREE_PATHS.add(cache_key)
    return relative

def parse_index(index):
    parsed = {}
    for record in filter(None, index.split(b"\0")):
        if b"\t" not in record:
            raise RuntimeError("git ls-files --stage emitted a malformed record")
        metadata, relative = record.split(b"\t", 1)
        fields = metadata.split()
        if len(fields) != 3 or fields[2] not in {b"0", b"1", b"2", b"3"}:
            raise RuntimeError("git ls-files --stage emitted malformed metadata")
        mode, object_id, stage = fields
        validate_git_worktree_path(relative, symlink=mode == b"120000")
        parsed.setdefault(relative, []).append((stage, mode, object_id))
    return parsed

def parse_tagged_paths(output, command):
    parsed = {}
    for record in filter(None, output.split(b"\0")):
        if len(record) < 3 or record[1:2] != b" ":
            raise RuntimeError(f"{command} emitted a malformed tagged path")
        parsed[record[2:]] = record[:1]
    return parsed

def parse_status(output):
    records = []
    for record in filter(None, output.split(b"\0")):
        if len(record) < 4 or record[2:3] != b" ":
            raise RuntimeError("git status --porcelain=v1 emitted a malformed record")
        records.append((record[3:], record[:2]))
    return records

def parse_paths(output, command):
    paths = list(filter(None, output.split(b"\0")))
    if len(paths) != len(set(paths)):
        raise RuntimeError(f"{command} emitted duplicate paths")
    return paths

def safe_worktree_path(repo, relative):
    validated = validate_git_worktree_path(relative)
    if os.name != "nt":
        return repo + b"/" + validated
    return os.path.join(repo, validated)

MAX_HASH_BATCH_PATHS = 128
MAX_HASH_BATCH_BYTES = 65_536
MAX_GRAFT_BYTES = 1_048_576
MAX_REPOSITORY_DEPTH = 32

def metadata_identity(metadata):
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_mode,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )

primary_index_git_line = git_line
MAX_RAW_PRIMARY_INDEX_BYTES = 1_073_741_824

def primary_index_git_dir(repo):
    reported = primary_index_git_line(
        repo,
        "rev-parse",
        "--absolute-git-dir",
    )
    if not os.path.isabs(reported):
        raise RuntimeError(f"reported primary git dir is not absolute: {reported!r}")
    metadata = os.lstat(reported)
    if windows_reparse_point(metadata) or not stat.S_ISDIR(metadata.st_mode):
        raise RuntimeError(f"primary git dir is not an ordinary directory: {reported!r}")
    canonical = os.path.realpath(reported)
    if os.name != "nt":
        if reported != canonical:
            raise RuntimeError(
                f"reported primary git dir redirects from {reported!r} to {canonical!r}"
            )
        return reported, metadata_identity(metadata)
    canonical_metadata = os.lstat(canonical)
    if windows_reparse_point(canonical_metadata) \
            or not stat.S_ISDIR(canonical_metadata.st_mode) \
            or metadata_identity(canonical_metadata) != metadata_identity(metadata):
        raise RuntimeError(
            f"resolved primary git dir is not the reported ordinary directory: {canonical!r}"
        )
    return canonical, metadata_identity(canonical_metadata)

def primary_index_path(repo, git_dir):
    reported = primary_index_git_line(
        repo,
        "rev-parse",
        "--path-format=absolute",
        "--git-path",
        "index",
    )
    if not os.path.isabs(reported):
        raise RuntimeError(f"reported primary index path is not absolute: {reported!r}")
    if os.path.basename(reported) != b"index":
        raise RuntimeError(f"reported primary index basename is not 'index': {reported!r}")
    parent_authority = os.path.realpath(os.path.dirname(reported))
    if parent_authority != git_dir:
        raise RuntimeError(
            f"reported primary index parent {parent_authority!r} is not {git_dir!r}"
        )
    if os.name != "nt" and reported != os.path.join(git_dir, b"index"):
        raise RuntimeError(
            f"reported primary index is not a direct canonical child: {reported!r}"
        )
    return os.path.join(git_dir, b"index")

def primary_index_authority(repo):
    output = git(
        repo,
        "rev-parse",
        "--show-object-format=storage",
        "--absolute-git-dir",
        "--path-format=absolute",
        "--git-path",
        "index",
    )
    if not output.endswith(b"\n"):
        raise RuntimeError("git rev-parse primary-index authority returned no terminal newline")
    lines = output.splitlines()
    if len(lines) != 3:
        raise RuntimeError(
            f"git rev-parse primary-index authority returned {len(lines)} lines"
        )
    object_format, reported_git_dir, reported_index = lines

    if not os.path.isabs(reported_git_dir):
        raise RuntimeError(
            f"reported primary git dir is not absolute: {reported_git_dir!r}"
        )
    metadata = os.lstat(reported_git_dir)
    if windows_reparse_point(metadata) or not stat.S_ISDIR(metadata.st_mode):
        raise RuntimeError(
            f"primary git dir is not an ordinary directory: {reported_git_dir!r}"
        )
    canonical = os.path.realpath(reported_git_dir)
    if os.name != "nt":
        if reported_git_dir != canonical:
            raise RuntimeError(
                f"reported primary git dir redirects from {reported_git_dir!r} to {canonical!r}"
            )
        git_dir, git_dir_identity = reported_git_dir, metadata_identity(metadata)
    else:
        canonical_metadata = os.lstat(canonical)
        if windows_reparse_point(canonical_metadata) \
                or not stat.S_ISDIR(canonical_metadata.st_mode) \
                or metadata_identity(canonical_metadata) != metadata_identity(metadata):
            raise RuntimeError(
                f"resolved primary git dir is not the reported ordinary directory: {canonical!r}"
            )
        git_dir, git_dir_identity = canonical, metadata_identity(canonical_metadata)

    if not os.path.isabs(reported_index):
        raise RuntimeError(
            f"reported primary index path is not absolute: {reported_index!r}"
        )
    if os.path.basename(reported_index) != b"index":
        raise RuntimeError(
            f"reported primary index basename is not 'index': {reported_index!r}"
        )
    parent_authority = os.path.realpath(os.path.dirname(reported_index))
    if parent_authority != git_dir:
        raise RuntimeError(
            f"reported primary index parent {parent_authority!r} is not {git_dir!r}"
        )
    if os.name != "nt" and reported_index != os.path.join(git_dir, b"index"):
        raise RuntimeError(
            f"reported primary index is not a direct canonical child: {reported_index!r}"
        )
    return object_format, git_dir, git_dir_identity, os.path.join(git_dir, b"index")


def raw_primary_index_state(repo):
    object_format, git_dir, git_dir_identity, index_path = primary_index_authority(repo)
    if object_format == b"sha1":
        object_id_width = 20
        checksum = hashlib.sha1
    elif object_format == b"sha256":
        object_id_width = 32
        checksum = hashlib.sha256
    else:
        raise RuntimeError(
            f"unsupported primary-index object format: {object_format!r}"
        )
    try:
        metadata = os.lstat(index_path)
    except FileNotFoundError:
        confirmed_object_format, confirmed_git_dir, confirmed_git_dir_identity, confirmed_index_path = (
            primary_index_authority(repo)
        )
        try:
            os.lstat(index_path)
        except FileNotFoundError:
            pass
        else:
            raise RuntimeError("primary index appeared while inspecting its absence")
        if confirmed_object_format != object_format \
                or confirmed_git_dir != git_dir \
                or confirmed_git_dir_identity != git_dir_identity \
                or confirmed_index_path != index_path:
            raise RuntimeError("primary-index authority moved while inspecting its absence")
        return b"absent\0" + object_format, None
    if windows_reparse_point(metadata) or not stat.S_ISREG(metadata.st_mode):
        raise RuntimeError(f"primary index is not an ordinary file: {index_path!r}")
    if metadata.st_size > MAX_RAW_PRIMARY_INDEX_BYTES:
        raise RuntimeError("primary index exceeds the 1 GiB raw inspection bound")
    identity = metadata_identity(metadata)
    with open(index_path, "rb") as source:
        opened_metadata = os.fstat(source.fileno())
        if metadata_identity(opened_metadata) != identity:
            raise RuntimeError("primary index moved before raw inspection")
        raw_index = source.read(metadata.st_size)
        grew_during_read = source.read(1)
        confirmed_opened_metadata = os.fstat(source.fileno())
    confirmed_metadata = os.lstat(index_path)
    if windows_reparse_point(confirmed_metadata) \
            or metadata_identity(confirmed_opened_metadata) != identity \
            or metadata_identity(confirmed_metadata) != identity:
        raise RuntimeError("primary index moved during raw inspection")
    if len(raw_index) != metadata.st_size or grew_during_read:
        raise RuntimeError("primary index changed length during raw inspection")
    confirmed_object_format, confirmed_git_dir, confirmed_git_dir_identity, confirmed_index_path = (
        primary_index_authority(repo)
    )
    if confirmed_object_format != object_format \
            or confirmed_git_dir != git_dir \
            or confirmed_git_dir_identity != git_dir_identity \
            or confirmed_index_path != index_path:
        raise RuntimeError("primary-index authority moved during raw inspection")

    if len(raw_index) < 12 + object_id_width:
        raise RuntimeError("primary index is truncated before its checksum")
    if raw_index[:4] != b"DIRC":
        raise RuntimeError("primary index has an invalid DIRC signature")
    version = int.from_bytes(raw_index[4:8], "big")
    if version == 4:
        raise RuntimeError("primary index version 4 path compression is unsupported")
    if version not in {2, 3}:
        raise RuntimeError(f"unsupported primary index version: {version}")
    entry_count = int.from_bytes(raw_index[8:12], "big")
    checksum_offset = len(raw_index) - object_id_width
    expected_checksum = raw_index[checksum_offset:]
    actual_checksum = checksum(raw_index[:checksum_offset]).digest()
    if actual_checksum != expected_checksum:
        raise RuntimeError(
            f"primary index {object_format.decode('ascii')} checksum is invalid"
        )

    cursor = 12
    entry_order = []
    fixed_entry_size = 40 + object_id_width + 2
    for entry_number in range(entry_count):
        entry_start = cursor
        fixed_entry_end = entry_start + fixed_entry_size
        if fixed_entry_end > checksum_offset:
            raise RuntimeError(
                f"primary index entry {entry_number} is truncated before its flags"
            )
        entry_mode = int.from_bytes(raw_index[entry_start + 24:entry_start + 28], "big")
        flags = int.from_bytes(raw_index[fixed_entry_end - 2:fixed_entry_end], "big")
        cursor = fixed_entry_end
        if flags & 0x4000:
            if version != 3:
                raise RuntimeError("primary index v2 entry has unsupported extended flags")
            if cursor + 2 > checksum_offset:
                raise RuntimeError(
                    f"primary index entry {entry_number} has truncated extended flags"
                )
            extended_flags = int.from_bytes(raw_index[cursor:cursor + 2], "big")
            if extended_flags & 0x9FFF:
                raise RuntimeError(
                    f"primary index entry {entry_number} has unsupported extended flags"
                )
            cursor += 2
        path_start = cursor
        encoded_name_length = flags & 0x0FFF
        if encoded_name_length < 0x0FFF:
            path_end = path_start + encoded_name_length
            if path_end >= checksum_offset:
                raise RuntimeError(
                    f"primary index entry {entry_number} is truncated in its path"
                )
            if b"\0" in raw_index[path_start:path_end]:
                raise RuntimeError(
                    f"primary index entry {entry_number} path contains an early NUL"
                )
        else:
            path_end = raw_index.find(b"\0", path_start, checksum_offset)
            if path_end < 0:
                raise RuntimeError(
                    f"primary index entry {entry_number} has no path terminator"
                )
            if path_end - path_start < 0x0FFF:
                raise RuntimeError(
                    f"primary index entry {entry_number} has an ambiguous long-path length"
                )
        stage = (flags >> 12) & 0x3
        path = raw_index[path_start:path_end]
        validate_git_worktree_path(
            path,
            symlink=entry_mode & 0o170000 == 0o120000,
        )
        entry_order.append((path, stage))
        padding_size = 8 - ((path_end - entry_start) % 8)
        entry_end = path_end + padding_size
        if entry_end > checksum_offset:
            raise RuntimeError(
                f"primary index entry {entry_number} has truncated path padding"
            )
        if raw_index[path_end:entry_end] != b"\0" * padding_size:
            raise RuntimeError(
                f"primary index entry {entry_number} has malformed path padding"
            )
        cursor = entry_end

    extensions = []
    while cursor < checksum_offset:
        if checksum_offset - cursor < 8:
            raise RuntimeError("primary index has a truncated extension header")
        signature = raw_index[cursor:cursor + 4]
        extension_size = int.from_bytes(raw_index[cursor + 4:cursor + 8], "big")
        extension_end = cursor + 8 + extension_size
        if extension_end > checksum_offset:
            raise RuntimeError(
                f"primary index extension {signature!r} is truncated"
            )
        if signature == b"FSMN":
            raise RuntimeError(
                "primary index contains forbidden FSMonitor FSMN extension"
            )
        if signature == b"link":
            raise RuntimeError("split-index link extension is unsupported")
        if signature == b"sdir":
            raise RuntimeError("sparse-index sdir extension is unsupported")
        if not 0x41 <= signature[0] <= 0x5A:
            raise RuntimeError(
                f"unsupported required primary-index extension: {signature!r}"
            )
        extensions.append(signature + extension_size.to_bytes(4, "big"))
        cursor = extension_end
    if cursor != checksum_offset:
        raise RuntimeError("primary index extension layout is ambiguous")
    previous_entry = None
    for path, stage in entry_order:
        current_entry = (path, stage)
        if not path:
            raise RuntimeError("primary index contains an empty entry path")
        if previous_entry is not None and current_entry == previous_entry:
            raise RuntimeError(
                f"primary index contains duplicate entry order: {current_entry!r}"
            )
        if previous_entry is not None and current_entry < previous_entry:
            raise RuntimeError(
                "primary index entries are not strictly sorted: "
                f"previous={previous_entry!r} current={current_entry!r}"
            )
        previous_entry = current_entry

    state = b"present\0" + object_format + b"\0" \
        + version.to_bytes(4, "big") \
        + entry_count.to_bytes(4, "big") \
        + b"".join(extensions)
    return state, entry_count

def bind_raw_primary_index(raw_state, index_inventory):
    state, raw_entry_count = raw_state
    if index_inventory:
        if not index_inventory.endswith(b"\0"):
            raise RuntimeError("git ls-files --stage inventory is not NUL-terminated")
        inventory_records = index_inventory[:-1].split(b"\0")
        if any(not record for record in inventory_records):
            raise RuntimeError("git ls-files --stage inventory contains an empty record")
        inventory_entry_count = len(inventory_records)
    else:
        inventory_entry_count = 0
    if raw_entry_count is None:
        if inventory_entry_count:
            raise RuntimeError(
                "primary index is absent but git ls-files reported index entries"
            )
    elif raw_entry_count != inventory_entry_count:
        raise RuntimeError(
            "primary-index entry count disagrees with git ls-files: "
            f"raw={raw_entry_count} inventory={inventory_entry_count}"
        )
    return state

def worktree_kind(metadata):
    if stat.S_ISREG(metadata.st_mode):
        return b"regular"
    if stat.S_ISLNK(metadata.st_mode):
        return b"symlink"
    if stat.S_ISDIR(metadata.st_mode):
        return b"directory"
    return b"special"

def index_materialization_snapshot(repo, paths):
    states = {}
    identity_owners = {}
    verified_dirs = set()
    leaf_metadata = {}
    for path in paths:
        safe_worktree_path(repo, path)
        logical = b""
        materialized = repo
        components = path.split(b"/")
        last_index = len(components) - 1
        for component_index, component in enumerate(components):
            parent = materialized
            logical = component if not logical else logical + b"/" + component
            if os.name != "nt":
                materialized = materialized + b"/" + component
            else:
                materialized = os.path.join(materialized, component)
            is_final = component_index == last_index
            if not is_final and logical in verified_dirs:
                continue
            try:
                metadata = os.lstat(materialized)
            except FileNotFoundError:
                break

            if os.name == "nt":
                try:
                    with os.scandir(parent) as entries:
                        exact_matches = sum(
                            os.fsencode(entry.name) == component for entry in entries
                        )
                except OSError as error:
                    raise RuntimeError(
                        f"cannot enumerate tracked index prefix parent {parent!r}: {error}"
                    ) from error
                if exact_matches != 1:
                    raise RuntimeError(
                        f"tracked index prefix {logical!r} is not materialized with "
                        "one exact directory-entry spelling"
                    )

            is_reparse_point = windows_reparse_point(metadata)
            if (is_reparse_point and not stat.S_ISLNK(metadata.st_mode)) or (
                not is_final
                and (
                    stat.S_ISLNK(metadata.st_mode)
                    or not stat.S_ISDIR(metadata.st_mode)
                )
            ):
                raise RuntimeError(
                    f"tracked index prefix {logical!r} is an ancestor link, directory "
                    "reparse point, or non-directory"
                )

            state = (worktree_kind(metadata), metadata_identity(metadata))
            if logical in states and states[logical] != state:
                raise RuntimeError(
                    f"tracked index prefix {logical!r} moved during materialization inspection"
                )
            states[logical] = state
            if os.name != "nt":
                identity = (metadata.st_dev, metadata.st_ino)
                owner = identity_owners.get(identity)
                if owner is not None and owner != logical:
                    raise RuntimeError(
                        f"tracked index prefixes {owner!r} and {logical!r} resolve to one "
                        "filesystem identity; case-folding, normalization, and hard-link "
                        "aliases are not admissible"
                    )
                identity_owners[identity] = logical
            if is_final:
                leaf_metadata[path] = metadata
            else:
                verified_dirs.add(logical)
    snapshot = tuple(
        (logical, kind, identity)
        for logical, (kind, identity) in sorted(states.items())
    )
    return snapshot, leaf_metadata

def replace_ref_inventory(repo):
    output = git(
        repo,
        "for-each-ref",
        "--format=%(refname)%00%(objectname)",
        "refs/replace/",
    )
    if output and not output.endswith(b"\n"):
        raise RuntimeError("git for-each-ref returned no terminal newline")
    records = []
    for record in output.splitlines():
        fields = record.split(b"\0")
        if len(fields) != 2 or not fields[0].startswith(b"refs/replace/"):
            raise RuntimeError("git for-each-ref emitted malformed replace authority")
        object_id = fields[1]
        if len(object_id) not in {40, 64} or any(
            byte not in b"0123456789abcdef" for byte in object_id
        ):
            raise RuntimeError("git for-each-ref emitted malformed replace object id")
        records.append((fields[0], object_id))
    if len(records) != len(set(records)):
        raise RuntimeError("git for-each-ref emitted duplicate replace authority")
    return tuple(sorted(records))

def graft_authority_inventory(repo):
    grafts = git_line(repo, "rev-parse", "--git-path", "info/grafts")
    if not os.path.isabs(grafts):
        grafts = os.path.abspath(os.path.join(repo, grafts))
    try:
        metadata = os.lstat(grafts)
    except FileNotFoundError:
        return (b"absent",)
    if not stat.S_ISREG(metadata.st_mode):
        return (b"unsupported", worktree_kind(metadata))
    identity = metadata_identity(metadata)
    with open(grafts, "rb") as source:
        opened = os.fstat(source.fileno())
        if metadata_identity(opened) != identity:
            raise RuntimeError(f"graft authority moved before reading: {grafts!r}")
        content = source.read(MAX_GRAFT_BYTES + 1)
    confirmed = os.lstat(grafts)
    if metadata_identity(confirmed) != identity:
        raise RuntimeError(f"graft authority moved while reading: {grafts!r}")
    if len(content) > MAX_GRAFT_BYTES:
        raise RuntimeError("graft authority exceeds the 1 MiB inspection bound")
    return (b"regular", len(content), hashlib.sha256(content).digest())

def parse_hash_lines(output, expected_count, command):
    if expected_count and not output.endswith(b"\n"):
        raise RuntimeError(f"{command} returned no terminal newline")
    hashes = output.splitlines()
    if len(hashes) != expected_count:
        raise RuntimeError(
            f"{command} returned {len(hashes)} hashes for {expected_count} paths"
        )
    for object_id in hashes:
        if not object_id or any(byte not in b"0123456789abcdef" for byte in object_id):
            raise RuntimeError(f"{command} returned a malformed object id")
    return hashes

def bounded_path_batches(paths):
    batch = []
    batch_bytes = 0
    for path in paths:
        path_bytes = len(path) + 1
        if path_bytes > MAX_HASH_BATCH_BYTES:
            raise RuntimeError(f"tracked path exceeds hash batch bound: {path!r}")
        if batch and (
            len(batch) >= MAX_HASH_BATCH_PATHS
            or batch_bytes + path_bytes > MAX_HASH_BATCH_BYTES
        ):
            yield batch
            batch = []
            batch_bytes = 0
        batch.append(path)
        batch_bytes += path_bytes
    if batch:
        yield batch

def hash_ctor_for_primary_index(primary_index_state):
    fields = primary_index_state.split(b"\0")
    object_format = fields[1] if len(fields) >= 2 else b""
    if object_format == b"sha1":
        return hashlib.sha1
    if object_format == b"sha256":
        return hashlib.sha256
    raise RuntimeError(
        f"unsupported object format in primary-index state: {object_format!r}"
    )


_OPEN_NOFOLLOW_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_BINARY", 0)
)


_REGULAR_BLOB_HASH_CACHE = {}
_HASH_CHUNK_BYTES = 1_048_576
_HASH_WORKERS = 4


def _hash_one_regular(path, identity, absolute, hash_ctor):
    fd = os.open(absolute, _OPEN_NOFOLLOW_FLAGS)
    try:
        opened = os.fstat(fd)
        if metadata_identity(opened) != identity:
            raise RuntimeError(f"tracked file moved before hashing: {path!r}")
        expected_size = opened.st_size
        header = b"blob " + str(expected_size).encode("ascii") + b"\0"
        digest = hash_ctor(header)
        read_bytes = 0
        while True:
            chunk = os.read(fd, _HASH_CHUNK_BYTES)
            if not chunk:
                break
            read_bytes += len(chunk)
            digest.update(chunk)
        if read_bytes != expected_size:
            raise RuntimeError(
                f"tracked file changed length while hashing: {path!r}"
            )
        confirmed_fd = os.fstat(fd)
        if metadata_identity(confirmed_fd) != identity:
            raise RuntimeError(f"tracked file moved while hashing: {path!r}")
    finally:
        os.close(fd)
    return digest.hexdigest().encode("ascii")


def hash_regular_paths(repo, paths, regular_metadata, hash_ctor):
    # Compute Git raw blob object IDs (`blob <size>\0<raw-bytes>`) directly in
    # C-backed hashlib with O_NOFOLLOW + fstat identity verification instead of
    # spawning hundreds of `git hash-object --no-filters` subprocesses.
    # Within a single invocation, reuse the computed blob hash when a
    # confirmation pass observes the exact same (path, 6-tuple lstat identity,
    # hash_ctor); any change in dev/ino/mode/size/mtime_ns/ctime_ns misses and
    # re-hashes from disk.
    hashed = {}
    uncached = []
    for path in paths:
        _expected_mode, _expected_object_id, identity, absolute = regular_metadata[path]
        cache_key = (absolute, identity, hash_ctor)
        cached = _REGULAR_BLOB_HASH_CACHE.get(cache_key)
        if cached is not None:
            hashed[path] = cached
        else:
            uncached.append((path, identity, absolute, cache_key))
    if not uncached:
        return hashed
    if len(uncached) < 64:
        for path, identity, absolute, cache_key in uncached:
            blob_id = _hash_one_regular(path, identity, absolute, hash_ctor)
            _REGULAR_BLOB_HASH_CACHE[cache_key] = blob_id
            hashed[path] = blob_id
    else:
        def _worker(item):
            path, identity, absolute, cache_key = item
            return path, cache_key, _hash_one_regular(path, identity, absolute, hash_ctor)

        with ThreadPoolExecutor(max_workers=_HASH_WORKERS) as pool:
            for path, cache_key, blob_id in pool.map(_worker, uncached, chunksize=32):
                _REGULAR_BLOB_HASH_CACHE[cache_key] = blob_id
                hashed[path] = blob_id
    return hashed


def hash_symlink_target(target, hash_ctor):
    digest = hash_ctor(b"blob " + str(len(target)).encode("ascii") + b"\0" + target)
    return digest.hexdigest().encode("ascii")


def raw_tracked_sources(repo, index, hash_ctor):
    parsed_index = parse_index(index)
    sorted_paths = sorted(parsed_index)
    materialization_before, leaf_meta_before = index_materialization_snapshot(
        repo, sorted_paths
    )
    observations = []
    pending_regular = []
    regular_metadata = {}
    for path in sorted_paths:
        records = parsed_index[path]
        if len(records) != 1 or records[0][0] != b"0":
            observations.append((b"conflicted", path, tuple(sorted(records))))
            continue
        _stage, expected_mode, expected_object_id = records[0]
        if expected_mode == b"160000":
            observations.append(
                (b"gitlink", path, expected_mode, expected_object_id)
            )
            continue
        if expected_mode not in {b"100644", b"100755", b"120000"}:
            observations.append(
                (b"unsupported-index-mode", path, expected_mode, expected_object_id)
            )
            continue
        absolute = safe_worktree_path(repo, path)
        metadata = leaf_meta_before.get(path)
        if metadata is None:
            observations.append((b"missing", path, expected_mode, expected_object_id))
            continue
        identity = metadata_identity(metadata)
        if expected_mode in {b"100644", b"100755"}:
            if not stat.S_ISREG(metadata.st_mode):
                observations.append(
                    (
                        b"wrong-type",
                        path,
                        expected_mode,
                        expected_object_id,
                        worktree_kind(metadata),
                        identity,
                    )
                )
                continue
            pending_regular.append(path)
            regular_metadata[path] = (expected_mode, expected_object_id, identity, absolute)
            continue
        if not stat.S_ISLNK(metadata.st_mode):
            observations.append(
                (
                    b"wrong-type",
                    path,
                    expected_mode,
                    expected_object_id,
                    worktree_kind(metadata),
                    identity,
                )
            )
            continue
        target_before = os.fsencode(os.readlink(absolute))
        actual_object_id = hash_symlink_target(target_before, hash_ctor)
        confirmed_metadata = os.lstat(absolute)
        target_after = os.fsencode(os.readlink(absolute))
        if metadata_identity(confirmed_metadata) != identity or target_after != target_before:
            raise RuntimeError(f"tracked symlink moved while hashing: {path!r}")
        observations.append(
            (
                b"symlink",
                path,
                expected_mode,
                expected_object_id,
                b"120000",
                actual_object_id,
                identity,
            )
        )

    regular_hashes = hash_regular_paths(repo, pending_regular, regular_metadata, hash_ctor)
    materialization_after, leaf_meta_after = index_materialization_snapshot(
        repo, sorted_paths
    )
    if materialization_after != materialization_before:
        raise RuntimeError("tracked index path materialization moved while hashing")
    for path in pending_regular:
        expected_mode, expected_object_id, identity, _absolute = regular_metadata[path]
        confirmed_metadata = leaf_meta_after.get(path)
        if confirmed_metadata is None or metadata_identity(confirmed_metadata) != identity:
            raise RuntimeError(f"tracked file moved while hashing: {path!r}")
        actual_mode = (
            b"100755" if confirmed_metadata.st_mode & stat.S_IXUSR else b"100644"
        ) if FILE_MODE_OBSERVABLE else b"<unavailable>"
        observations.append(
            (
                b"regular",
                path,
                expected_mode,
                expected_object_id,
                actual_mode,
                regular_hashes[path],
                identity,
            )
        )
    observations.append((b"index-materialization", b"", materialization_before))
    return tuple(sorted(observations, key=lambda observation: (observation[1], observation[0])))

def forced_visible_status(repo):
    return git(
        repo,
        "-c",
        "core.fileMode=true" if FILE_MODE_OBSERVABLE else "core.fileMode=false",
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.untrackedCache=false",
        "status",
        "--porcelain=v1",
        "-z",
        "--untracked-files=no",
        "--ignore-submodules=none",
        "--no-renames",
    )

def observe_repository(repo):
    repo = safe_repository_path(repo)
    require_no_executable_config(repo)
    boundary = repository_boundary(repo)
    require_no_executable_config(boundary)
    primary_index = raw_primary_index_state(boundary)
    replace_refs = replace_ref_inventory(boundary)
    graft_authority = graft_authority_inventory(boundary)
    index = git(
        boundary,
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.untrackedCache=false",
        "ls-files",
        "--stage",
        "-z",
        "--",
    )
    primary_index = bind_raw_primary_index(primary_index, index)
    raw_sources = raw_tracked_sources(
        boundary,
        index,
        hash_ctor_for_primary_index(primary_index),
    )
    staged = git(
        boundary,
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.untrackedCache=false",
        "diff",
        "--cached",
        "--name-only",
        "-z",
        "--no-renames",
        "--no-ext-diff",
        "--ignore-submodules=none",
        "--",
    )
    # Intentionally name only .gitignore as an exclusion source. This keeps
    # committed project ignore policy while bypassing .git/info/exclude and
    # core.excludesFile, including a caller's global ignore file.
    untracked = git(
        boundary,
        "-c",
        "core.excludesFile=/dev/null",
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.untrackedCache=false",
        "ls-files",
        "-z",
        "--others",
        "--exclude-per-directory=.gitignore",
        "--",
    )
    untracked_gitignores = git(
        boundary,
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.untrackedCache=false",
        "ls-files",
        "-z",
        "--others",
        "--",
        ".gitignore",
        ":(glob)**/.gitignore",
    )
    flags_t = git(
        boundary,
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.untrackedCache=false",
        "ls-files",
        "-t",
        "-z",
        "--",
    )
    flags_v = git(
        boundary,
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.untrackedCache=false",
        "ls-files",
        "-v",
        "-z",
        "--",
    )
    return (
        boundary,
        optional_head(boundary),
        replace_refs,
        graft_authority,
        index,
        raw_sources,
        staged,
        untracked,
        untracked_gitignores,
        flags_t,
        flags_v,
        primary_index,
    )

def finding(scope, kind, path, detail, action):
    return (scope, kind, path, detail, action)

def raw_source_findings(scope, raw_sources):
    findings = []
    for observation in raw_sources:
        state = observation[0]
        path = observation[1]
        if state in {b"gitlink", b"index-materialization"}:
            continue
        if state in {b"regular", b"symlink"}:
            (
                _state,
                _path,
                expected_mode,
                expected_object_id,
                actual_mode,
                actual_object_id,
                _identity,
            ) = observation
            mode_matches = (
                state == b"regular" and not FILE_MODE_OBSERVABLE
            ) or actual_mode == expected_mode
            if mode_matches and actual_object_id == expected_object_id:
                continue
            findings.append(
                finding(
                    scope,
                    b"raw-tracked-source-mismatch",
                    path,
                    b"expected="
                    + expected_mode
                    + b":"
                    + expected_object_id
                    + b" actual="
                    + actual_mode
                    + b":"
                    + actual_object_id,
                    b"restore the exact raw indexed bytes and mode deliberately",
                )
            )
            continue
        if state == b"conflicted":
            findings.append(
                finding(
                    scope,
                    b"conflicted-index-entry",
                    path,
                    b"no unique stage-0 tracked source exists",
                    b"resolve the index conflict before verification",
                )
            )
            continue
        if state == b"missing":
            findings.append(
                finding(
                    scope,
                    b"missing-tracked-source",
                    path,
                    b"stage-0 source is absent from the worktree",
                    b"restore the indexed source before verification",
                )
            )
            continue
        if state == b"wrong-type":
            findings.append(
                finding(
                    scope,
                    b"tracked-source-type-mismatch",
                    path,
                    b"expected=" + observation[2] + b" actual=" + observation[4],
                    b"restore the indexed file type before verification",
                )
            )
            continue
        if state == b"unsupported-index-mode":
            findings.append(
                finding(
                    scope,
                    b"unsupported-index-mode",
                    path,
                    b"mode=" + observation[2],
                    b"use a canonical regular, symlink, or gitlink index mode",
                )
            )
            continue
        raise RuntimeError(f"unknown raw tracked-source state: {state!r}")
    return findings

def authority_findings(scope, replace_refs, graft_authority):
    findings = []
    for refname, object_id in replace_refs:
        findings.append(
            finding(
                scope,
                b"replace-ref-authority",
                refname,
                b"replacement-object=" + object_id,
                b"remove the replace ref deliberately before verification",
            )
        )
    if graft_authority[0] == b"regular" and graft_authority[1] > 0:
        findings.append(
            finding(
                scope,
                b"graft-authority",
                b".git/info/grafts",
                b"nonempty-byte-length=" + str(graft_authority[1]).encode("ascii"),
                b"empty or remove the graft authority deliberately before verification",
            )
        )
    elif graft_authority[0] == b"unsupported":
        findings.append(
            finding(
                scope,
                b"graft-authority-type",
                b".git/info/grafts",
                b"unsupported-kind=" + graft_authority[1],
                b"replace it with an empty regular file or no file before verification",
            )
        )
    return findings

def findings_for_observation(scope, observation, expected_head, status):
    (
        _boundary,
        head,
        replace_refs,
        graft_authority,
        index,
        raw_sources,
        staged,
        untracked,
        untracked_gitignores,
        flags_t,
        flags_v,
        _primary_index,
    ) = observation
    findings = authority_findings(scope, replace_refs, graft_authority)
    findings.extend(raw_source_findings(scope, raw_sources))
    if expected_head is not None and head != expected_head:
        findings.append(
            finding(
                scope,
                b"gitlink-head-mismatch",
                b".",
                b"expected=" + expected_head + b" actual=" + (head or b"<unborn>"),
                b"check out the parent-recorded gitlink deliberately",
            )
        )
    for path in parse_paths(staged, "git diff --cached --name-only"):
        findings.append(
            finding(
                scope,
                b"staged-index-change",
                path,
                b"index differs from repository HEAD",
                b"inspect and restore or commit the staged change deliberately",
            )
        )
    for path, code in parse_status(status):
        findings.append(
            finding(
                scope,
                b"tracked-or-index-change",
                path,
                b"porcelain=" + code,
                b"inspect and restore or commit the tracked change deliberately",
            )
        )
    visible_untracked = parse_paths(untracked, "git ls-files --others")
    for path in visible_untracked:
        findings.append(
            finding(
                scope,
                b"untracked-not-project-ignored",
                path,
                b"local and global excludes do not exempt constellation source",
                b"remove, relocate, project-ignore, or commit the path deliberately",
            )
        )
    visible_untracked_set = set(visible_untracked)
    for path in parse_paths(untracked_gitignores, "untracked .gitignore inventory"):
        if path in visible_untracked_set:
            continue
        findings.append(
            finding(
                scope,
                b"untracked-ignore-policy",
                path,
                b"only tracked .gitignore files may define project ignore semantics",
                b"remove or commit the .gitignore deliberately",
            )
        )
    tagged_t = parse_tagged_paths(flags_t, "git ls-files -t")
    tagged_v = parse_tagged_paths(flags_v, "git ls-files -v")
    if tagged_t.keys() != tagged_v.keys():
        raise RuntimeError(f"index flag inventories disagree in repository {scope!r}")
    for path in sorted(tagged_t):
        if tagged_t[path] == b"S":
            findings.append(
                finding(
                    scope,
                    b"skip-worktree",
                    path,
                    b"index flag can conceal worktree state",
                    b"clear with update-index --no-skip-worktree before verification",
                )
            )
        if tagged_v[path].islower():
            findings.append(
                finding(
                    scope,
                    b"assume-unchanged",
                    path,
                    b"index flag can conceal worktree state",
                    b"clear with update-index --no-assume-unchanged before verification",
                )
            )
    return findings, parse_index(index)

def inspect_repository(
    repo,
    scope,
    expected_head,
    active_roots,
    constellation_root,
    depth,
):
    if depth > MAX_REPOSITORY_DEPTH:
        raise RuntimeError(
            f"recursive repository depth exceeds {MAX_REPOSITORY_DEPTH}: {scope!r}"
        )
    before = observe_repository(repo)
    repo_root = before[0]
    try:
        common = os.path.commonpath((constellation_root, repo_root))
    except ValueError as error:
        raise RuntimeError(f"repository escaped the constellation root: {error}") from error
    if common != constellation_root:
        raise RuntimeError(
            f"repository escaped the constellation root: root={constellation_root!r}, repo={repo_root!r}"
        )
    if repo_root in active_roots:
        raise RuntimeError(f"recursive repository cycle at {repo_root!r}")
    active_roots.add(repo_root)
    try:
        parsed_index = parse_index(before[4])
        findings = []
        child_snapshots = []
        for relative in sorted(parsed_index):
            stage_zero = [
                (mode, object_id)
                for stage, mode, object_id in parsed_index[relative]
                if stage == b"0"
            ]
            if len(stage_zero) > 1:
                raise RuntimeError(f"multiple stage-0 index records for {relative!r}")
            if not stage_zero or stage_zero[0][0] != b"160000":
                continue
            expected_child_head = stage_zero[0][1]
            child = safe_worktree_path(repo_root, relative)
            child_scope = scope + b"/" + relative
            try:
                metadata = os.lstat(child)
            except FileNotFoundError:
                child_snapshots.append((child_scope, b"uninitialized-missing"))
                continue
            if not stat.S_ISDIR(metadata.st_mode):
                kind = b"symlink" if stat.S_ISLNK(metadata.st_mode) else b"non-directory"
                findings.append(
                    finding(
                        scope,
                        b"gitlink-worktree-obstruction",
                        relative,
                        b"kind=" + kind,
                        b"restore an empty uninitialized path or the exact initialized submodule",
                    )
                )
                child_snapshots.append((child_scope, b"obstructed-" + kind))
                continue
            marker = git_marker(child)
            if marker is None:
                with os.scandir(child) as entries:
                    is_empty = next(entries, None) is None
                if is_empty:
                    child_snapshots.append((child_scope, b"uninitialized-empty"))
                    continue
                findings.append(
                    finding(
                        scope,
                        b"gitlink-worktree-obstruction",
                        relative,
                        b"uninitialized gitlink directory is not empty",
                        b"relocate its bytes or initialize the exact recorded submodule deliberately",
                    )
                )
                child_snapshots.append((child_scope, b"uninitialized-nonempty"))
                continue
            require_no_executable_config(child)
            child_root = repository_boundary(child)
            try:
                child_common = os.path.commonpath((constellation_root, child_root))
            except ValueError as error:
                raise RuntimeError(f"submodule escaped the constellation root: {error}") from error
            if child_common != constellation_root:
                raise RuntimeError(
                    f"submodule escaped the constellation root: path={child!r}, root={child_root!r}"
                )
            child_snapshot, child_findings = inspect_repository(
                child_root,
                child_scope,
                expected_child_head,
                active_roots,
                constellation_root,
                depth + 1,
            )
            child_snapshots.append(child_snapshot)
            findings.extend(child_findings)
        # A forced-visible status may enter initialized submodules. Every
        # descendant has now passed executable-config admission, so it is safe
        # to override ignore policy at this parent boundary.
        status = forced_visible_status(repo_root)
        after = observe_repository(repo_root)
        confirmed_status = forced_visible_status(repo_root)
        if after != before or confirmed_status != status:
            raise RuntimeError(f"repository moved during cleanliness inspection: {repo_root!r}")
        repository_findings, _ = findings_for_observation(
            scope,
            before,
            expected_head,
            status,
        )
        findings.extend(repository_findings)
        snapshot = (scope, before, status, tuple(child_snapshots))
        return snapshot, sorted(findings)
    finally:
        active_roots.remove(repo_root)

def inspect_tree(path):
    path = safe_repository_path(path)
    require_no_executable_config(path)
    constellation_root = repository_boundary(path)
    return inspect_repository(
        constellation_root,
        b".",
        None,
        set(),
        constellation_root,
        0,
    )

def preflight_authority_tree(repo, scope, active_roots, constellation_root, depth):
    """Fail-closed authority, redirection, primary-index, and submodule preflight.

    Checks every repository and initialized submodule for executable git config,
    symlink/reparse boundaries, constellation-root escape, and raw primary-index
    integrity without hashing regular files when HEAD already mismatches
    `--expected-head`.
    """
    if depth > MAX_REPOSITORY_DEPTH:
        raise RuntimeError(
            f"recursive repository depth exceeds {MAX_REPOSITORY_DEPTH}: {scope!r}"
        )
    repo_path = safe_repository_path(repo)
    require_no_executable_config(repo_path)
    repo_root = repository_boundary(repo_path)
    require_no_executable_config(repo_root)
    try:
        common = os.path.commonpath((constellation_root, repo_root))
    except ValueError as error:
        raise RuntimeError(f"repository escaped the constellation root: {error}") from error
    if common != constellation_root:
        raise RuntimeError(
            f"repository escaped the constellation root: root={constellation_root!r}, repo={repo_root!r}"
        )
    if repo_root in active_roots:
        raise RuntimeError(f"recursive repository cycle at {repo_root!r}")
    active_roots.add(repo_root)
    try:
        primary_index = raw_primary_index_state(repo_root)
        replace_ref_inventory(repo_root)
        graft_authority_inventory(repo_root)
        index = git(
            repo_root,
            "-c",
            "core.fsmonitor=false",
            "-c",
            "core.untrackedCache=false",
            "ls-files",
            "--stage",
            "-z",
            "--",
        )
        bind_raw_primary_index(primary_index, index)
        parsed_index = parse_index(index)
        for relative in sorted(parsed_index):
            stage_zero = [
                (mode, object_id)
                for stage, mode, object_id in parsed_index[relative]
                if stage == b"0"
            ]
            if len(stage_zero) > 1:
                raise RuntimeError(f"multiple stage-0 index records for {relative!r}")
            if not stage_zero or stage_zero[0][0] != b"160000":
                continue
            child = safe_worktree_path(repo_root, relative)
            child_scope = scope + b"/" + relative
            try:
                metadata = os.lstat(child)
            except FileNotFoundError:
                continue
            if not stat.S_ISDIR(metadata.st_mode):
                continue
            if git_marker(child) is None:
                continue
            require_no_executable_config(child)
            child_root = repository_boundary(child)
            try:
                child_common = os.path.commonpath((constellation_root, child_root))
            except ValueError as error:
                raise RuntimeError(f"submodule escaped the constellation root: {error}") from error
            if child_common != constellation_root:
                raise RuntimeError(
                    f"submodule escaped the constellation root: path={child!r}, root={child_root!r}"
                )
            preflight_authority_tree(
                child_root,
                child_scope,
                active_roots,
                constellation_root,
                depth + 1,
            )
        return optional_head(repo_root)
    finally:
        active_roots.remove(repo_root)


BOOTSTRAP_MARKER_KEY = "frankensim.bootstrapIncomplete"
DEFAULT_VERIFY_WORKERS = 4
MAX_VERIFY_WORKERS = 7
DEFAULT_SIBLING_TIMEOUT_SECS = 10.0


def _batch_git_at(repository, *args, timeout=10.0):
    return subprocess.run(
        [
            "git",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "core.attributesFile=/dev/null",
            "-c",
            "credential.helper=",
            "-c",
            "protocol.allow=never",
            "-c",
            "protocol.file.allow=always",
            "-c",
            "protocol.https.allow=always",
            "-c",
            "protocol.ssh.allow=always",
            "-C",
            repository,
            *args,
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=git_environment,
        timeout=timeout,
        check=False,
    )


def _format_json_row(library, verdict, expected, actual, detail):
    return json.dumps(
        {
            "check": "constellation-checkout",
            "constellation": library,
            "verdict": verdict,
            "expected_head": expected,
            "actual_head": actual,
            "detail": detail,
        },
        separators=(",", ":"),
    )


def _destination_check(directory):
    path_bytes = os.fsencode(directory)
    try:
        metadata = os.lstat(path_bytes)
    except FileNotFoundError:
        return "absent", ""
    is_reparse_point = False
    if os.name == "nt":
        attributes = getattr(metadata, "st_file_attributes", None)
        if attributes is None:
            return (
                "invalid",
                f"FATAL: Windows metadata lacks reparse attributes for {path_bytes!r}\n",
            )
        is_reparse_point = bool(attributes & 0x400)
    if stat.S_ISLNK(metadata.st_mode) or is_reparse_point or not stat.S_ISDIR(metadata.st_mode):
        return (
            "invalid",
            f"FATAL: bootstrap destination is not an ordinary directory: {path_bytes!r}\n",
        )
    return "dir", ""


def _verify_one_sibling(helper_dir, parent, lib, expected_head, sibling_timeout_s):
    directory = os.path.join(parent, lib)
    kind, err_msg = _destination_check(directory)
    if kind == "invalid":
        row = _format_json_row(
            lib,
            "refused",
            expected_head,
            "<non-git>",
            "destination is a link, reparse point, or non-directory",
        )
        return 1, row + "\n", err_msg

    if kind == "absent" or not os.path.lexists(os.path.join(directory, ".git")):
        row = _format_json_row(
            lib,
            "refused",
            expected_head,
            "<missing>",
            "required sibling checkout is missing",
        )
        return 1, row + "\n", f"FATAL: required constellation sibling {directory} is missing\n"

    wts_script = os.path.join(helper_dir, "working_tree_status.py")
    try:
        completed = subprocess.run(
            [
                sys.executable,
                "-I",
                wts_script,
                "--expected-head",
                expected_head,
                directory,
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=sibling_timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        row = _format_json_row(
            lib,
            "refused",
            expected_head,
            "<timeout>",
            "sibling cleanliness verification exceeded per-sibling wall-clock timeout",
        )
        return (
            1,
            row + "\n",
            f"FATAL: constellation sibling {directory} exceeded {sibling_timeout_s:g}s verification timeout\n",
        )

    if completed.returncode != 0:
        combined = (completed.stdout + completed.stderr).rstrip("\n")
        row = _format_json_row(
            lib,
            "refused",
            expected_head,
            "<unreadable>",
            "repository preflight refused local authority or redirection",
        )
        return (
            1,
            row + "\n",
            f"FATAL: repository preflight refused {directory}:\n{combined}\n",
        )

    stdout = completed.stdout
    if stdout.startswith("@head-mismatch\t"):
        first_line = stdout.splitlines()[0]
        actual_head = first_line.split("\t", 1)[1] or "<unborn>"
        row = _format_json_row(
            lib,
            "refused",
            expected_head,
            actual_head,
            "existing checkout is incomplete, drifted, dirty, or unreadable",
        )
        return (
            1,
            row + "\n",
            f"FATAL: required constellation sibling {directory} is not a complete clean pin\n",
        )

    findings = stdout.rstrip("\n")
    if findings:
        row = _format_json_row(
            lib,
            "refused",
            expected_head,
            expected_head,
            "checkout is at the pinned head but is dirty or unreadable",
        )
        err = (
            f"FATAL: {directory} is dirty at pinned head {expected_head}:\n{findings}\n"
            f"FATAL: required constellation sibling {directory} is pinned but not clean\n"
        )
        return 1, row + "\n", err

    confirmed = _batch_git_at(directory, "rev-parse", "HEAD", timeout=sibling_timeout_s)
    confirmed_head = confirmed.stdout.strip() if confirmed.returncode == 0 else ""
    if confirmed_head != expected_head:
        row = _format_json_row(
            lib,
            "refused",
            expected_head,
            expected_head,
            "checkout is at the pinned head but is dirty or unreadable",
        )
        err = (
            f"FATAL: {directory} moved while its pinned state was being verified\n"
            f"FATAL: required constellation sibling {directory} is pinned but not clean\n"
        )
        return 1, row + "\n", err

    marker = _batch_git_at(
        directory,
        "config",
        "--local",
        "--get",
        BOOTSTRAP_MARKER_KEY,
        timeout=sibling_timeout_s,
    )
    if marker.returncode == 0 and marker.stdout.strip() == "true":
        unset = _batch_git_at(
            directory,
            "config",
            "--local",
            "--unset-all",
            BOOTSTRAP_MARKER_KEY,
            timeout=sibling_timeout_s,
        )
        if unset.returncode != 0:
            row = _format_json_row(
                lib,
                "refused",
                expected_head,
                expected_head,
                "verified checkout retained incomplete marker",
            )
            return (
                1,
                row + "\n",
                f"FATAL: verified checkout {directory} retained its incomplete marker\n",
            )

    row = _format_json_row(
        lib,
        "verified",
        expected_head,
        expected_head,
        "pinned head and clean tree",
    )
    return 0, row + "\n", ""


def run_verify_batch(argv):
    if len(argv) != 4:
        print(
            "FATAL: usage: working_tree_status.py --verify-batch <helper-dir> <parent-dir>",
            file=sys.stderr,
        )
        raise SystemExit(2)
    helper_dir, parent = argv[2], argv[3]
    entries = []
    for raw_line in sys.stdin.read().splitlines():
        if not raw_line:
            continue
        fields = raw_line.split("\t")
        if len(fields) < 4:
            print(f"FATAL: malformed constellation lock row: {raw_line!r}", file=sys.stderr)
            raise SystemExit(1)
        lib, _version, expected_head, _remote = fields[:4]
        if lib:
            entries.append((lib, expected_head))

    raw_workers = os.environ.get("FRANKENSIM_CONSTELLATION_WORKERS", "").strip()
    if raw_workers:
        try:
            max_workers = max(1, min(MAX_VERIFY_WORKERS, int(raw_workers)))
        except ValueError:
            print(
                f"FATAL: invalid FRANKENSIM_CONSTELLATION_WORKERS={raw_workers!r}",
                file=sys.stderr,
            )
            raise SystemExit(2)
    else:
        max_workers = DEFAULT_VERIFY_WORKERS

    raw_timeout = os.environ.get(
        "FRANKENSIM_CONSTELLATION_SIBLING_TIMEOUT_SECS", ""
    ).strip()
    if raw_timeout:
        try:
            sibling_timeout_s = float(raw_timeout)
            if sibling_timeout_s <= 0.0:
                raise ValueError("non-positive timeout")
        except ValueError:
            print(
                f"FATAL: invalid FRANKENSIM_CONSTELLATION_SIBLING_TIMEOUT_SECS={raw_timeout!r}",
                file=sys.stderr,
            )
            raise SystemExit(2)
    else:
        sibling_timeout_s = DEFAULT_SIBLING_TIMEOUT_SECS

    if not entries:
        raise SystemExit(0)

    worker_count = min(max_workers, len(entries))
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        futures = [
            pool.submit(
                _verify_one_sibling,
                helper_dir,
                parent,
                lib,
                expected_head,
                sibling_timeout_s,
            )
            for lib, expected_head in entries
        ]
        exit_status = 0
        for future in futures:
            rc, out, err = future.result()
            if out:
                sys.stdout.write(out)
            if err:
                sys.stderr.write(err)
            if rc != 0:
                exit_status = 1

    sys.stdout.flush()
    sys.stderr.flush()
    raise SystemExit(exit_status)


def quoted(value):
    return repr(value)


if VERIFY_BATCH_MODE:
    run_verify_batch(sys.argv)

try:
    if expected_head_arg is not None:
        safe_root = safe_repository_path(root)
        require_no_executable_config(safe_root)
        constellation_root = repository_boundary(safe_root)
        actual_head = preflight_authority_tree(
            constellation_root,
            b".",
            set(),
            constellation_root,
            0,
        )
        if actual_head != expected_head_arg:
            confirmed_head = optional_head(constellation_root)
            if confirmed_head != actual_head:
                raise RuntimeError("repository HEAD moved during preflight inspection")
            head_text = (actual_head or b"<unborn>").decode("ascii", errors="replace")
            print(f"@head-mismatch\t{head_text}")
            raise SystemExit(0)
    first_snapshot, first_findings = inspect_tree(root)
    # `inspect_repository` already confirms `before == after` and
    # `confirmed_status == status` for every single repository. A second whole-
    # tree confirmation pass is only needed when initialized child submodules
    # exist (to detect cross-submodule concurrent movement between child visits).
    has_initialized_submodules = any(
        len(child) == 4 for child in first_snapshot[3]
    )
    if has_initialized_submodules:
        confirmed_snapshot, confirmed_findings = inspect_tree(root)
        if confirmed_snapshot != first_snapshot or confirmed_findings != first_findings:
            raise RuntimeError("repository tree moved between complete cleanliness observations")
    for scope, kind, path, detail, action in first_findings:
        print(
            "  repository={} kind={} path={} detail={} action={}".format(
                quoted(scope),
                kind.decode("ascii"),
                quoted(path),
                quoted(detail),
                quoted(action),
            )
        )
except (OSError, RuntimeError) as error:
    print(
        f"FATAL: recursive cleanliness inspection failed for {root!r}: {error}",
        file=sys.stderr,
    )
    raise SystemExit(1)
