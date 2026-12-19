#!/usr/bin/env python3
"""Compile one commit of local main, then push exactly that commit to origin (bead frankensim-rc-1109-root-3gc12.1.3).

Agents keep committing to local main while a commit is being compiled. Pushing a named, verified commit instead of the
moving tip means later commits simply wait for the next run. A run checks everything since the last commit that passed in
DIR, including what somebody pushed to origin directly.

    scripts/land_main.py --lane DIR [--rev REV] [--check ARGS]... [--test ARGS]... [--allow-shrink PATH]...
                         [--manifest NAME [--trailer LINE]] [--dry-run]

DIR is a private folder outside the repository. It holds the pinned sibling projects (scripts/ci/checkout_constellation.sh
puts them there) and gets a `frankensim` checkout of the commit: a separate repository without branches that borrows this
one's objects. Never point two runs at one DIR.

Steps, stopping at the first failure:
  1. REV (default: local main) must be on local main and not have split from origin main or its legacy mirror.
  2. No tracked text file may lose more than 20 % of its bytes, and none may be removed, unless --allow-shrink names it.
  3. With --manifest NAME, REV is the tip of local main, and a commit signed NAME is put on top of it first. It refreshes
     the files derived from the rest of the tree, which any new commit makes stale: the source manifest, the test-file
     inventory and the README's test counts. --trailer adds a last line to its message. Then the xtask policy checks run on
     the clean checkout.
  4. cargo check --locked: touched crates with --all-targets, everything in the workspace that depends on them with
     --lib --bins, touched packages and cargo scripts outside the workspace (library and binaries when only their
     Cargo.lock changed), then each --check. Feature-gated targets need a --check, e.g. "-p fs-render --features tracer
     --all-targets". So do standalone packages that only use a touched crate.
  5. Each --test, e.g. "-p fs-airflow --test reversing_opening_port". A test command that runs no test fails.
  6. Push REV to origin main and its legacy mirror, fast-forward only, leaving out a branch that already contains it.
     --dry-run stops before this.

One JSON line per run goes to DIR/landings.jsonl. Jobs are capped at 2 and each command at 55 minutes (AGENTS.md RULE 1.1).
On a machine where cargo is the rch shim, set RCH_SHIM_LOCAL_IDE=1 to build locally.
"""

import argparse
import contextlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
STEP_SECONDS = 55 * 60
MANIFEST_ATTEMPTS = 5  # the first reads every file from a cold disk; the others take about a minute
POLICY = "docs claims layers deps contracts unsafe maturity schemas state-charters apps enumeration standalone-locks".split()
MANIFEST = ("frankensim-source-manifest.json", "frankensim-source-manifest.spdx.json")
DERIVED = (*MANIFEST, "doc-facts-inventory.json", "README.md")
README_TEST_COUNTS = (
    r"(badge/tests-)\d+(%20tracked)",
    r"(\| Tracked crate integration-test files \| )\d+( \|)",
    r"(\| Tests \| )\d+( Rust files)",
)
MODULE_FILE = re.compile(r'(?:#\[path\s*=\s*"([^"]+)"\]\s*(?:#\[[^\n]*\]\s*)*)?^\s*(?:pub\S*\s+)?mod\s+(\w+);', re.M)
WHOLE_WORKSPACE = {"Cargo.toml", "rust-toolchain.toml", ".cargo/config.toml"}


class Refused(Exception):
    pass


class Moved(Refused):
    """Somebody committed on local main while the derived files were being refreshed."""


def git(*args, cwd=REPO, check=True, env=None):
    done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, env=env)
    if check and done.returncode:
        raise Refused(f"git {' '.join(args)}: {done.stderr.strip()}")
    return done.stdout if check else done.returncode


def contains(newer, older):
    return git("merge-base", "--is-ancestor", older, newer, check=False) == 0


def behind(rev):
    """The origin branches that do not contain REV yet. Refuses if one has split from it."""
    git("fetch", "-q", "origin", "main", "master")
    branches = [b for b in ("main", "master") if not contains(f"refs/remotes/origin/{b}", rev)]
    for branch in branches:
        if not contains(rev, f"refs/remotes/origin/{branch}"):
            raise Refused(f"origin {branch} and {rev} have split; this script only fast-forwards")
    return branches


def last_landed(lane, rev):
    """The last ancestor of REV that passed in this lane, or origin main in a new lane."""
    log = lane / "landings.jsonl"
    for line in reversed(log.read_text().splitlines() if log.exists() else []):
        row = json.loads(line)
        if row["verdict"] == "pushed" and contains(rev, row["rev"]):
            return row["rev"]
    return "refs/remotes/origin/main"


def resolve(rev, base, lane):
    rev = git("rev-parse", "--verify", f"{rev}^{{commit}}").strip()
    if base is None:
        behind(rev)
        base = last_landed(lane, rev)
        if not contains("refs/heads/main", rev):
            raise Refused(f"{rev} is not on local main")
    base = git("rev-parse", "--verify", f"{base}^{{commit}}").strip()
    if base == rev:
        raise Refused(f"nothing to land since {rev}")
    if not contains(rev, base):
        raise Refused(f"{base} is not an ancestor of {rev}; this script only fast-forwards")
    return base, rev


def changes(base, rev):
    """(status, path) for every changed path, renames shown as a removal and an addition."""
    fields = git("diff", "--name-status", "--no-renames", "-z", base, rev).split("\0")[:-1]
    return list(zip(fields[::2], fields[1::2]))


def refuse_shrinks(base, rev, changed, allowed):
    binary = {
        line.split("\t", 2)[2]
        for line in git("diff", "--numstat", "--no-renames", base, rev).splitlines()
        if line.startswith("-\t-\t")
    }
    bad = []
    for status, path in changed:
        if status == "A" or path in allowed or path in binary:
            continue
        before = int(git("cat-file", "-s", f"{base}:{path}"))
        after = 0 if status == "D" else int(git("cat-file", "-s", f"{rev}:{path}"))
        if status == "D" or after < 0.8 * before:
            bad.append(f"{path}: {before} -> {after} bytes" + (" (removed)" if status == "D" else ""))
    if bad:
        raise Refused("files shrank by more than 20 % or were removed (--allow-shrink PATH if intended):\n  " + "\n  ".join(bad))


def checkout(lane, rev):
    tree = lane / "frankensim"
    objects = git("rev-parse", "--path-format=absolute", "--git-path", "objects").strip() + "\n"
    borrowed = tree / ".git/objects/info/alternates"
    if not tree.exists():
        tree.mkdir(parents=True)
        git("init", "-q", cwd=tree)
        borrowed.write_text(objects)
    if not borrowed.is_file() or borrowed.read_text() != objects or git("for-each-ref", cwd=tree):
        raise Refused(f"{tree} is not a checkout made by this script; use another --lane")
    git("checkout", "-q", "--detach", rev, cwd=tree)
    dirt = git("status", "--porcelain", "--untracked-files=all", cwd=tree)
    if dirt:
        raise Refused(f"the lane checkout is not clean:\n{dirt[:2000]}")
    return tree


def count_tests(tree):
    """Bring the test-file inventory and the README's three counts up to date. A new crate still needs a person."""
    inventory = tree / "doc-facts-inventory.json"
    facts = json.loads(inventory.read_text())
    tests = sorted(p for p in git("ls-files", "crates", cwd=tree).splitlines() if re.fullmatch(r"crates/fs-[^/]+/tests/.+\.rs", p))
    if facts["integration_tests"] == tests:
        return
    facts["integration_tests"] = tests
    inventory.write_text(json.dumps(facts, indent=2, ensure_ascii=False) + "\n")
    readme = (tree / "README.md").read_text()
    for pattern in README_TEST_COUNTS:
        readme, hits = re.subn(pattern, rf"\g<1>{len(tests)}\g<2>", readme)
        if hits != 1:
            raise Refused(f"README.md: {hits} matches for {pattern}, expected 1")
    (tree / "README.md").write_text(readme)


def commit_derived(lane, base, tip, name, trailer):
    """Commit TIP's refreshed derived files on top of it on local main. Returns the new commit, or TIP if nothing was
    stale."""
    tree = checkout(lane, tip)
    logs = new_logs(lane, tip)
    try:
        count_tests(tree)
        if git("status", "--porcelain", cwd=tree):
            # The manifest pins the files of the checkout's HEAD commit, so the new counts must be committed there first.
            git("add", *DERIVED, cwd=tree)
            author = ("-c", "user.name=land_main", "-c", "user.email=land_main@localhost")
            counted = git(*author, "commit-tree", git("write-tree", cwd=tree).strip(), "-p", tip, "-m", "test counts", cwd=tree)
            git("checkout", "-q", "--detach", counted.strip(), cwd=tree)
        xtask(tree, logs, "generate-source-manifest")
        changed = git("diff", "--name-only", tip, cwd=tree).split()
        if not set(changed) <= set(DERIVED):
            raise Refused(f"generate-source-manifest changed other files: {changed}")
        contents = {path: (tree / path).read_bytes() for path in changed}
        blobs = {path: git("hash-object", "-w", "--no-filters", str(tree / path)).strip() for path in changed}
    finally:
        git("checkout", "-q", "HEAD", "--", *DERIVED, cwd=tree)  # leave the lane clean for the next run
    if not changed:
        return tip
    private = {**os.environ, "GIT_INDEX_FILE": str(lane / "commit.index")}
    git("read-tree", tip, env=private)
    for path, blob in blobs.items():
        git("update-index", "--cacheinfo", f"100644,{blob},{path}", env=private)
    count = git("rev-list", "--count", f"{base}..{tip}").strip()
    message = f"Refresh the derived files for {count} commits\n\nUp to {tip[:10]}: {', '.join(changed)}.\n\nWork by {name}.\n"
    if trailer:
        message += f"\n{trailer}\n"
    new = git("commit-tree", git("write-tree", env=private).strip(), "-p", tip, "-m", message).strip()
    if git("update-ref", "refs/heads/main", new, tip, check=False):
        raise Moved("somebody committed on local main meanwhile; run this again")
    for path, blob in blobs.items():
        # The commit bypassed the shared index and working tree. Refresh both, unless somebody changed the file there.
        old = git("rev-parse", f"{tip}:{path}").strip()
        if git("hash-object", "--no-filters", "--", path).strip() == old:
            (REPO / path).write_bytes(contents[path])
        if git("ls-files", "-s", "--", path).split()[1:2] == [old]:
            if git("update-index", "--cacheinfo", f"100644,{blob},{path}", check=False):
                print(f"WARNING: the shared index is busy; run `git reset -q -- {path}` or the next commit reverts it")
    print(f"committed the derived files on local main: {new[:10]}")
    return new


def new_logs(lane, rev):
    logs = lane / "logs" / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{rev[:10]}"
    logs.mkdir(parents=True, exist_ok=True)
    return logs


def cargo(tree, logs, name, *args):
    log = logs / f"{len(list(logs.iterdir())):02d}-{name}.log"
    print(f"== {name}: cargo {shlex.join(args)}", flush=True)
    began = time.monotonic()
    with log.open("w") as out:
        step = subprocess.Popen(
            ["cargo", *args], cwd=tree, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            code = step.wait(timeout=STEP_SECONDS)
        except BaseException as why:
            # The whole group: a test program is cargo's child and would go on running without it.
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(step.pid, signal.SIGKILL)
            step.wait()
            if isinstance(why, subprocess.TimeoutExpired):
                raise Refused(f"{name} ran over {STEP_SECONDS // 60} minutes, see {log}") from None
            raise
    text = log.read_text(errors="replace")
    if code:
        shown = [line for line in text.splitlines() if re.match(r"error|VIOLATION|test .* FAILED$|test result: FAILED", line)]
        raise Refused(f"{name} failed ({code}), see {log}\n  " + "\n  ".join(shown[:20]))
    print(f"   ok, {time.monotonic() - began:.0f} s", flush=True)
    return text


def xtask(tree, logs, command):
    cargo(tree, logs, command, "run", "-q", "--locked", "--offline", "-j", "2", "-p", "xtask", "--", command)


def lock_changes(base, rev):
    """Names of the packages whose Cargo.lock entry differs between the two commits."""
    old, new = (
        {(p["name"], p["version"]): p for p in tomllib.loads(git("show", f"{commit}:Cargo.lock"))["package"]} for commit in (base, rev)
    )
    return {key[0] for key in old.keys() | new.keys() if old.get(key) != new.get(key)}


def is_script(path):
    """A cargo script starts with its manifest between `---` lines, after an optional `#!` line."""
    lines = path.read_text(errors="replace").splitlines()[:2]
    return lines[:1] == ["---"] or (lines[:1] != [] and lines[0].startswith("#!") and lines[1:] == ["---"])


def loaded_files(path):
    """PATH and the files it loads with `mod name;`, with or without #[path], and so on down."""
    found, queue = set(), [path]
    while queue:
        path = queue.pop()
        if path in found or not path.is_file():
            continue
        found.add(path)
        for named, name in MODULE_FILE.findall(path.read_text(errors="replace")):
            queue.append((path.parent / (named or f"{name}.rs")).resolve())
    return found


def touched_crates(tree, changed, base, rev):
    """Workspace packages that own a changed file, the workspace packages that depend on them (from the resolved graph), and
    the touched packages and cargo scripts outside the workspace, each with whether more than its Cargo.lock changed. A
    changed Cargo.lock entry counts as a change to its package, and a changed root manifest, toolchain or cargo configuration
    as a change to everything."""
    done = subprocess.run(
        ["cargo", "metadata", "--locked", "--offline", "--format-version", "1"], cwd=tree, capture_output=True, text=True
    )
    if done.returncode:
        raise Refused(f"cargo metadata --locked: {done.stderr.strip()[-1500:]}")
    meta = json.loads(done.stdout)
    members = set(meta["workspace_members"])
    root = tree.resolve()
    folders, names = {}, {}
    for package in meta["packages"]:
        if package["id"] in members:
            names[package["id"]] = package["name"]
            folders[Path(package["manifest_path"]).resolve().parent.relative_to(root)] = package["id"]
    touched, standalone = set(), {}
    for _, path in changed:
        # The nearest manifest owns the file: a standalone package may sit inside a workspace crate's folder.
        owner = next((p for p in Path(path).parents if (tree / p / "Cargo.toml").is_file()), Path("."))
        if owner in folders:
            touched.add(folders[owner])
        elif owner != Path("."):
            manifest = str(owner / "Cargo.toml")
            standalone[manifest] = standalone.get(manifest, False) or not path.endswith("Cargo.lock")
    changed_files = {(root / path) for _, path in changed}
    for path in git("ls-files", "*.rs", cwd=tree).splitlines():
        in_package = any((tree / p / "Cargo.toml").is_file() for p in Path(path).parents if p != Path("."))
        if not in_package and is_script(root / path) and loaded_files(root / path) & changed_files:
            standalone[path] = True
    users = {}
    for node in meta["resolve"]["nodes"]:
        for dependency in node["dependencies"]:
            users.setdefault(dependency, set()).add(node["id"])
    paths = {path for _, path in changed}
    relocked = lock_changes(base, rev) if "Cargo.lock" in paths else set()
    moved = {p["id"] for p in meta["packages"] if p["name"] in relocked}
    if paths & WHOLE_WORKSPACE:
        moved |= members
    reached = touched | moved
    queue = list(reached)
    while queue:
        fresh = users.get(queue.pop(), set()) - reached
        reached |= fresh
        queue.extend(fresh)
    return sorted(names[i] for i in touched), sorted(names[i] for i in (reached & members) - touched), dict(sorted(standalone.items()))


def packages(names):
    return [word for name in names for word in ("-p", name)]


def land(args, row):
    for attempts_left in reversed(range(MANIFEST_ATTEMPTS)):
        base, rev = resolve(args.rev, args.base, args.lane)
        row.update(base=base, rev=rev)
        refuse_shrinks(base, rev, changes(base, rev), set(args.allow_shrink))
        if not args.manifest:
            break
        try:
            rev = commit_derived(args.lane, base, rev, args.manifest, args.trailer)
            row.update(rev=rev)
            break
        except Moved:
            if not attempts_left:
                raise
            print("local main moved meanwhile; starting again from its new tip", flush=True)
    changed = changes(base, rev)
    print(f"{base[:10]} -> {rev[:10]}: {git('rev-list', '--count', f'{base}..{rev}').strip()} commits, {len(changed)} files")
    tree = checkout(args.lane, rev)
    logs = new_logs(args.lane, rev)

    for check in (*POLICY, "source-manifest"):
        xtask(tree, logs, f"check-{check}")
    touched, dependents, standalone = touched_crates(tree, changed, base, rev)
    row.update(touched=touched, dependents=len(dependents), standalone=standalone)
    check = ("check", "--locked", "--offline", "-j", "2", "--keep-going")
    if touched:
        cargo(tree, logs, "touched", *check, "--all-targets", *packages(touched))
    if dependents:
        cargo(tree, logs, "dependents", *check, "--lib", "--bins", *packages(dependents))
    for manifest, more_than_lock in standalone.items():
        # Cargo scripts (a .rs file with its own manifest block) have no lock file.
        targets = ("--all-targets",) if more_than_lock else ()  # the default is the library and the binaries
        flags = ("-Zscript",) if manifest.endswith(".rs") else ("--locked", *targets)
        cargo(tree, logs, "standalone", "check", *flags, "--offline", "-j", "2", "--manifest-path", manifest)
    for extra in args.check:
        cargo(tree, logs, "extra-check", *check, *shlex.split(extra))
    for test in args.test:
        text = cargo(tree, logs, "test", "test", "--locked", "--offline", "-j", "2", "--no-fail-fast", *shlex.split(test))
        passed = sum(int(n) for n in re.findall(r"^test result: ok\. (\d+) passed", text, re.M))
        if not passed:
            raise Refused(f"no test ran: cargo test {test}")
        print(f"   {passed} passed")
        row["passed"] = row.get("passed", 0) + passed

    if args.dry_run:
        print("verified, not pushed (--dry-run)")
        return "verified"
    branches = behind(rev)
    if branches:
        git("push", "origin", *(f"{rev}:refs/heads/{branch}" for branch in branches))
    if not contains("refs/heads/master", rev):
        git("fetch", "-q", ".", f"{rev}:refs/heads/master")  # the local mirror, fast-forward only
    waiting = git("rev-list", "--count", f"{rev}..refs/heads/main").strip()
    print(f"{rev} passed; pushed to: {', '.join(branches) or 'none, origin had it'}; {waiting} newer local commits")
    return "pushed"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lane", type=Path, required=True, metavar="DIR")
    parser.add_argument("--rev", default="refs/heads/main")
    parser.add_argument("--base", help="compare with this commit instead of the last landed one (needs --dry-run)")
    parser.add_argument("--check", action="append", default=[], metavar="ARGS")
    parser.add_argument("--test", action="append", default=[], metavar="ARGS")
    parser.add_argument("--allow-shrink", action="append", default=[], metavar="PATH")
    parser.add_argument("--manifest", metavar="NAME", help="commit the refreshed derived files first, signed NAME")
    parser.add_argument("--trailer", metavar="LINE", help="last line of that commit's message, e.g. Co-Authored-By: ...")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.base and not args.dry_run:
        parser.error("--base needs --dry-run")
    if args.manifest and (args.dry_run or args.rev != parser.get_default("rev")):
        parser.error("--manifest commits on local main, so it takes neither --rev nor --dry-run")
    args.lane = args.lane.resolve()
    if args.lane.is_relative_to(REPO):
        parser.error("--lane must be outside the repository")
    os.environ.setdefault("RUST_TEST_THREADS", "4")
    row = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    began = time.monotonic()
    try:
        row["verdict"] = land(args, row)
    except Refused as why:
        row.update(verdict="refused", reason=str(why)[:2000])
        print(f"REFUSED: {why}", file=sys.stderr)
    row["seconds"] = round(time.monotonic() - began)
    args.lane.mkdir(parents=True, exist_ok=True)
    with (args.lane / "landings.jsonl").open("a") as out:
        out.write(json.dumps(row) + "\n")
    return 0 if row["verdict"] != "refused" else 1


if __name__ == "__main__":
    sys.exit(main())
