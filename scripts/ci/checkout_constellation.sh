#!/usr/bin/env bash
# Check out the Franken constellation siblings at the exact pins recorded in
# constellation.lock, laid out adjacent to the frankensim checkout — the same
# relative layout the workspace's path dependencies and `xtask
# check-constellation` expect:
#
#   <parent>/frankensim        (this repo)
#   <parent>/asupersync        @ pinned git_head
#   <parent>/frankensqlite     @ pinned git_head
#   ...
#
# Usage:
#   scripts/ci/checkout_constellation.sh [parent-dir]
#   scripts/ci/checkout_constellation.sh --verify-only [parent-dir]
#   scripts/ci/checkout_constellation.sh --snapshot [parent-dir]
#
# parent-dir defaults to the parent of this repository's root. Snapshot mode
# prints one SHA-256 identity covering this checkout's HEAD + tracked/untracked
# changes, constellation.lock, and every clean pinned sibling tree.
#
# Each sibling is fetched shallowly at its pinned SHA (depth 1), so CI cost
# stays proportional to tree size, not history. Existing checkouts are reused
# when already at the pin; a mismatched existing checkout is a hard error
# (never silently rebuilt against drifted sources — Decalogue P9).
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
mode="checkout"
case "${1:-}" in
    --verify-only|--snapshot)
        mode="${1#--}"
        shift
        ;;
esac
if [[ $# -gt 1 ]]; then
    echo "FATAL: usage: ${BASH_SOURCE[0]} [--verify-only|--snapshot] [parent-dir]" >&2
    exit 2
fi
parent="${1:-$(dirname "$repo_root")}"
lock="$repo_root/constellation.lock"
# Python helpers live in files: a here-document under 64 KiB goes through a pipe
# that bash fills before python starts, and on macOS that write can block forever.
helper_dir="$repo_root/scripts/ci/checkout_constellation"

git_at() { # repository git-arguments...
    local repository="$1"
    shift
    env \
        -u GIT_DIR \
        -u GIT_WORK_TREE \
        -u GIT_INDEX_FILE \
        -u GIT_COMMON_DIR \
        -u GIT_OBJECT_DIRECTORY \
        -u GIT_ALTERNATE_OBJECT_DIRECTORIES \
        -u GIT_NAMESPACE \
        -u GIT_PREFIX \
        -u GIT_REPLACE_REF_BASE \
        -u GIT_SHALLOW_FILE \
        -u GIT_CEILING_DIRECTORIES \
        -u GIT_DISCOVERY_ACROSS_FILESYSTEM \
        -u GIT_CONFIG \
        -u GIT_CONFIG_COUNT \
        -u GIT_CONFIG_PARAMETERS \
        -u GIT_CONFIG_GLOBAL \
        -u GIT_CONFIG_SYSTEM \
        -u GIT_CONFIG_NOSYSTEM \
        -u GIT_ATTR_NOSYSTEM \
        -u GIT_ATTR_SOURCE \
        -u GIT_TEMPLATE_DIR \
        -u GIT_DEFAULT_HASH \
        -u GIT_DEFAULT_REF_FORMAT \
        -u GIT_REFERENCE_BACKEND \
        -u GIT_EXEC_PATH \
        -u GIT_EXTERNAL_DIFF \
        -u GIT_ASKPASS \
        -u SSH_ASKPASS \
        -u GIT_SSH \
        -u GIT_SSH_COMMAND \
        -u GIT_PROXY_COMMAND \
        -u GIT_ALLOW_PROTOCOL \
        -u GIT_PROTOCOL_FROM_USER \
        -u GIT_TERMINAL_PROMPT \
        -u GIT_QUARANTINE_PATH \
        -u GIT_OPTIONAL_LOCKS \
        -u GIT_REDIRECT_STDIN \
        -u GIT_REDIRECT_STDOUT \
        -u GIT_REDIRECT_STDERR \
        -u GIT_LITERAL_PATHSPECS \
        -u GIT_GLOB_PATHSPECS \
        -u GIT_NOGLOB_PATHSPECS \
        -u GIT_ICASE_PATHSPECS \
        -u GIT_TRACE \
        -u GIT_TRACE_CURL \
        -u GIT_TRACE_CURL_NO_DATA \
        -u GIT_TRACE_FSMONITOR \
        -u GIT_TRACE_PACK_ACCESS \
        -u GIT_TRACE_PACKET \
        -u GIT_TRACE_PACKFILE \
        -u GIT_TRACE_PERFORMANCE \
        -u GIT_TRACE_REFS \
        -u GIT_TRACE_SETUP \
        -u GIT_TRACE_SHALLOW \
        -u GIT_TRACE2 \
        -u GIT_TRACE2_EVENT \
        -u GIT_TRACE2_PERF \
        -u GIT_NO_LAZY_FETCH \
        GIT_NO_REPLACE_OBJECTS=1 \
        GIT_NO_LAZY_FETCH=1 \
        GIT_CONFIG_NOSYSTEM=1 \
        GIT_ATTR_NOSYSTEM=1 \
        GIT_CONFIG_GLOBAL=/dev/null \
        GIT_TERMINAL_PROMPT=0 \
        git \
            -c core.hooksPath=/dev/null \
            -c core.attributesFile=/dev/null \
            -c credential.helper= \
            -c protocol.allow=never \
            -c protocol.file.allow=always \
            -c protocol.https.allow=always \
            -c protocol.ssh.allow=always \
            -C "$repository" "$@"
}

if [[ ! -f "$lock" ]]; then
    echo "FATAL: constellation.lock not found at $lock" >&2
    exit 1
fi

# Lock JSON -> validated tab-separated rows. Tabs/newlines are forbidden so the
# shell loop cannot reinterpret a repository identity.
if ! validated_lock="$(python3 -I "$helper_dir/validate_lock.py" "$lock" < /dev/null)"; then
    echo "FATAL: could not parse $lock" >&2
    exit 1
fi
lock_header="${validated_lock%%$'\n'*}"
entries="${validated_lock#*$'\n'}"
validated_lock_sha256="${lock_header#@lock-sha256$'\t'}"
if [[ "$lock_header" == "$validated_lock" ]] \
    || [[ "$lock_header" != @lock-sha256$'\t'* ]] \
    || [[ ! "$validated_lock_sha256" =~ ^[0-9a-f]{64}$ ]]; then
    echo "FATAL: constellation lock validator produced no canonical identity" >&2
    exit 1
fi
if [[ -z "$entries" ]]; then
    echo "FATAL: constellation lock produced no entries" >&2
    exit 1
fi

json_row() { # library verdict expected actual detail
    python3 -I "$helper_dir/json_row.py" "$1" "$2" "$3" "$4" "$5" < /dev/null
}

working_tree_status() {
    python3 -I "$helper_dir/working_tree_status.py" "$1" < /dev/null
}

verify_clean() { # directory expected-head
    local dir="$1" expected="$2" actual status confirmed
    if ! actual="$(git_at "$dir" rev-parse HEAD 2>/dev/null)"; then
        echo "FATAL: $dir is not a readable git checkout" >&2
        return 1
    fi
    if [[ "$actual" != "$expected" ]]; then
        echo "FATAL: $dir exists at $actual but the lock pins $expected" >&2
        return 1
    fi
    if ! status="$(working_tree_status "$dir")"; then
        echo "FATAL: could not inspect working-tree status for $dir" >&2
        return 1
    fi
    if [[ -n "$status" ]]; then
        printf 'FATAL: %s is dirty at pinned head %s:\n%s\n' \
            "$dir" "$expected" "$status" >&2
        return 1
    fi
    if ! confirmed="$(git_at "$dir" rev-parse HEAD 2>/dev/null)" \
        || [[ "$confirmed" != "$expected" ]]; then
        echo "FATAL: $dir moved while its pinned state was being verified" >&2
        return 1
    fi
}

snapshot_identity() {
    python3 -I "$helper_dir/snapshot_identity.py" "$repo_root" "$parent" "$lock" "$validated_lock_sha256" < /dev/null
}

if [[ "$mode" == "snapshot" ]]; then
    if snapshot_identity; then
        exit 0
    fi
    exit 1
fi

if [[ "$mode" == "verify-only" ]]; then
    if python3 -I "$helper_dir/working_tree_status.py" --verify-batch "$helper_dir" "$parent" <<<"$entries"; then
        exit 0
    fi
    exit 1
fi

bootstrap_marker_key="frankensim.bootstrapIncomplete"

destination_is_ordinary_or_absent() {
    python3 -I -c '
import os
import stat
import sys

path = os.fsencode(sys.argv[1])
try:
    metadata = os.lstat(path)
except FileNotFoundError:
    raise SystemExit(0)
is_reparse_point = False
if os.name == "nt":
    attributes = getattr(metadata, "st_file_attributes", None)
    if attributes is None:
        print(f"FATAL: Windows metadata lacks reparse attributes for {path!r}", file=sys.stderr)
        raise SystemExit(1)
    is_reparse_point = bool(attributes & 0x400)
if stat.S_ISLNK(metadata.st_mode) or is_reparse_point or not stat.S_ISDIR(metadata.st_mode):
    print(f"FATAL: bootstrap destination is not an ordinary directory: {path!r}", file=sys.stderr)
    raise SystemExit(1)
' "$1"
}

has_bootstrap_marker() {
    [[ "$(git_at "$1" config --local --get "$bootstrap_marker_key" 2>/dev/null || true)" == "true" ]]
}

directory_is_empty() {
    local directory="$1" first_entry
    if ! first_entry="$(find "$directory" -mindepth 1 -maxdepth 1 -print -quit)"; then
        echo "FATAL: cannot enumerate bootstrap destination $directory" >&2
        return 1
    fi
    [[ -z "$first_entry" ]]
}

materialize_checkout() { # directory expected-head remote
    local dir="$1" expected="$2" remote="$3" status origin empty_tree
    if [[ "$remote" == "no-remote" ]]; then
        echo "FATAL: lock declares no remote for $dir" >&2
        return 1
    fi
    if ! status="$(working_tree_status "$dir")"; then
        echo "FATAL: could not inspect incomplete checkout $dir" >&2
        return 1
    fi
    if [[ -n "$status" ]]; then
        printf 'FATAL: incomplete checkout %s has worktree changes; refusing to overwrite it:\n%s\n' \
            "$dir" "$status" >&2
        return 1
    fi
    git_at "$dir" config --local "$bootstrap_marker_key" true || return 1
    if origin="$(git_at "$dir" remote get-url origin 2>/dev/null)"; then
        if [[ "$origin" != "$remote" ]]; then
            echo "FATAL: incomplete checkout $dir origin is $origin, expected $remote" >&2
            return 1
        fi
    else
        git_at "$dir" remote add origin "$remote" || return 1
    fi
    git_at "$dir" fetch --no-auto-maintenance --no-recurse-submodules --quiet --depth 1 origin "$expected" || return 1
    # verify_clean compares raw files with their committed blobs. Explicit
    # attributes such as `*.bat text eol=crlf` transform even a fresh checkout
    # despite core.autocrlf=false, so this one materialization reads no source
    # attributes (as tools/bootstrap does); the tracked attributes stay intact
    # and every later check still sees raw bytes.
    empty_tree="$(git_at "$dir" hash-object -w -t tree --stdin </dev/null)" || return 1
    git_at "$dir" -c core.autocrlf=false --attr-source="$empty_tree" \
        checkout --no-recurse-submodules --quiet --no-overwrite-ignore --detach "$expected" || return 1
    verify_clean "$dir" "$expected" || return 1
    if ! git_at "$dir" config --local --unset-all "$bootstrap_marker_key" >/dev/null 2>&1; then
        echo "FATAL: verified checkout $dir retained its incomplete marker" >&2
        return 1
    fi
}

status=0
while IFS=$'\t' read -r lib _version head remote; do
    [[ -n "$lib" ]] || continue
    dir="$parent/$lib"
    if ! destination_is_ordinary_or_absent "$dir"; then
        json_row "$lib" "refused" "$head" "<non-git>" "destination is a link, reparse point, or non-directory"
        status=1
        continue
    fi
    if [[ -e "$dir/.git" || -L "$dir/.git" ]]; then
        if ! preflight="$(python3 -I "$helper_dir/working_tree_status.py" --expected-head "$head" "$dir" < /dev/null 2>&1)"; then
            json_row "$lib" "refused" "$head" "<unreadable>" "repository preflight refused local authority or redirection"
            printf 'FATAL: repository preflight refused %s:\n%s\n' "$dir" "$preflight" >&2
            status=1
            continue
        fi
        if [[ "$preflight" != @head-mismatch$'\t'* ]]; then
            # HEAD matched $head during preflight and full cleanliness already ran.
            if [[ -n "$preflight" ]]; then
                printf 'FATAL: %s is dirty at pinned head %s:\n%s\n' \
                    "$dir" "$head" "$preflight" >&2
                json_row "$lib" "refused" "$head" "$head" \
                    "checkout is at the pinned head but is dirty or unreadable"
                echo "FATAL: required constellation sibling $dir is pinned but not clean" >&2
                status=1
                continue
            fi
            if ! confirmed="$(git_at "$dir" rev-parse HEAD 2>/dev/null)" \
                || [[ "$confirmed" != "$head" ]]; then
                echo "FATAL: $dir moved while its pinned state was being verified" >&2
                json_row "$lib" "refused" "$head" "$head" \
                    "checkout is at the pinned head but is dirty or unreadable"
                echo "FATAL: required constellation sibling $dir is pinned but not clean" >&2
                status=1
                continue
            fi
            if has_bootstrap_marker "$dir" \
                && ! git_at "$dir" config --local --unset-all "$bootstrap_marker_key" >/dev/null 2>&1; then
                json_row "$lib" "refused" "$head" "$head" "verified checkout retained incomplete marker"
                echo "FATAL: verified checkout $dir retained its incomplete marker" >&2
                status=1
                continue
            fi
            json_row "$lib" "verified" "$head" "$head" "pinned head and clean tree"
            continue
        fi
        have="${preflight#@head-mismatch$'\t'}"
        have="${have%%$'\n'*}"
        if [[ "$have" == "<unborn>" ]]; then
            have=""
        fi
        if [[ -n "$have" ]] && ! has_bootstrap_marker "$dir"; then
            json_row "$lib" "refused" "$head" "$have" "ordinary existing checkout is at the wrong head"
            echo "FATAL: $dir exists at $have but the lock pins $head" >&2
            status=1
            continue
        fi
        if [[ -z "$have" ]] && ! has_bootstrap_marker "$dir"; then
            origin="$(git_at "$dir" remote get-url origin 2>/dev/null || true)"
            if [[ "$origin" != "$remote" ]]; then
                json_row "$lib" "refused" "$head" "<unborn>" \
                    "unmarked unborn checkout does not have the exact locked origin"
                echo "FATAL: refusing to adopt unmarked unborn checkout $dir without locked origin $remote" >&2
                status=1
                continue
            fi
        fi
        if materialize_checkout "$dir" "$head" "$remote"; then
            json_row "$lib" "resumed" "$head" "$head" "resumed incomplete checkout and verified clean pin"
        else
            json_row "$lib" "refused" "$head" "${have:-<unborn>}" "incomplete checkout could not be resumed safely"
            status=1
        fi
        continue
    fi
    if [[ "$mode" == "verify-only" ]]; then
        json_row "$lib" "refused" "$head" "<missing>" "required sibling checkout is missing"
        echo "FATAL: required constellation sibling $dir is missing" >&2
        status=1
        continue
    fi
    if [[ -L "$dir" ]] \
        || [[ -e "$dir" && ! -d "$dir" ]] \
        || { [[ -d "$dir" ]] && ! directory_is_empty "$dir"; }; then
        json_row "$lib" "refused" "$head" "<non-git>" "non-empty or unreadable path is not a git checkout"
        echo "FATAL: refusing to initialize non-empty or unreadable non-git directory $dir" >&2
        status=1
        continue
    fi
    mkdir -p "$dir"
    if ! git_at "$dir" init --quiet --template= \
        || ! git_at "$dir" config --local "$bootstrap_marker_key" true \
        || ! materialize_checkout "$dir" "$head" "$remote"; then
        json_row "$lib" "refused" "$head" "<fetch-failed>" "clone/fetch/checkout verification failed"
        echo "FATAL: could not materialize $lib at $head from $remote" >&2
        status=1
        continue
    fi
    json_row "$lib" "cloned" "$head" "$head" "fetched pinned head and verified clean tree"
done <<<"$entries"

if [[ "$status" -ne 0 ]]; then
    exit 1
fi
exit 0
