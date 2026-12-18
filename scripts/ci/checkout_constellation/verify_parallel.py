# Helper of scripts/ci/checkout_constellation.sh (run as python3 -I verify_parallel.py ...).
# Bounded-parallel single-pass constellation verification for `--verify-only` mode
# (bead frankensim-rc-1109-root-3gc12.28.1, Artifact M7).
from concurrent.futures import ThreadPoolExecutor
import json
import os
import stat
import subprocess
import sys

BOOTSTRAP_MARKER_KEY = "frankensim.bootstrapIncomplete"
DEFAULT_MAX_WORKERS = 4
MAX_ALLOWED_WORKERS = 7
DEFAULT_SIBLING_TIMEOUT_SECS = 10.0

STRIPPED_GIT_ENV_VARS = (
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
    "GIT_OPTIONAL_LOCKS",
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
)


def sanitized_git_env():
    env = os.environ.copy()
    for name in STRIPPED_GIT_ENV_VARS:
        env.pop(name, None)
    env["GIT_NO_REPLACE_OBJECTS"] = "1"
    env["GIT_NO_LAZY_FETCH"] = "1"
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_ATTR_NOSYSTEM"] = "1"
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def git_at(repository, *args, timeout=10.0):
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
        env=sanitized_git_env(),
        timeout=timeout,
        check=False,
    )


def format_json_row(library, verdict, expected, actual, detail):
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


def destination_check(directory):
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


def verify_one(helper_dir, parent, lib, expected_head, sibling_timeout_s):
    directory = os.path.join(parent, lib)
    kind, err_msg = destination_check(directory)
    if kind == "invalid":
        row = format_json_row(
            lib,
            "refused",
            expected_head,
            "<non-git>",
            "destination is a link, reparse point, or non-directory",
        )
        return 1, row + "\n", err_msg

    if kind == "absent":
        row = format_json_row(
            lib,
            "refused",
            expected_head,
            "<missing>",
            "required sibling checkout is missing",
        )
        return 1, row + "\n", f"FATAL: required constellation sibling {directory} is missing\n"

    git_marker = os.path.join(directory, ".git")
    if not os.path.lexists(git_marker):
        row = format_json_row(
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
        row = format_json_row(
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
        row = format_json_row(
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
        row = format_json_row(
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
        row = format_json_row(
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

    confirmed = git_at(directory, "rev-parse", "HEAD", timeout=sibling_timeout_s)
    confirmed_head = confirmed.stdout.strip() if confirmed.returncode == 0 else ""
    if confirmed_head != expected_head:
        row = format_json_row(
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

    marker = git_at(
        directory,
        "config",
        "--local",
        "--get",
        BOOTSTRAP_MARKER_KEY,
        timeout=sibling_timeout_s,
    )
    if marker.returncode == 0 and marker.stdout.strip() == "true":
        unset = git_at(
            directory,
            "config",
            "--local",
            "--unset-all",
            BOOTSTRAP_MARKER_KEY,
            timeout=sibling_timeout_s,
        )
        if unset.returncode != 0:
            row = format_json_row(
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

    row = format_json_row(
        lib,
        "verified",
        expected_head,
        expected_head,
        "pinned head and clean tree",
    )
    return 0, row + "\n", ""


def main():
    if len(sys.argv) != 3:
        print(
            "FATAL: usage: verify_parallel.py <helper-dir> <parent-dir>",
            file=sys.stderr,
        )
        raise SystemExit(2)
    helper_dir, parent = sys.argv[1], sys.argv[2]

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
            max_workers = max(1, min(MAX_ALLOWED_WORKERS, int(raw_workers)))
        except ValueError:
            print(
                f"FATAL: invalid FRANKENSIM_CONSTELLATION_WORKERS={raw_workers!r}",
                file=sys.stderr,
            )
            raise SystemExit(2)
    else:
        max_workers = DEFAULT_MAX_WORKERS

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
                verify_one, helper_dir, parent, lib, expected_head, sibling_timeout_s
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


if __name__ == "__main__":
    main()
