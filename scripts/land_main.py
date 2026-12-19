#!/usr/bin/env python3
"""Compile one commit of local main, then push exactly that commit to origin (bead frankensim-rc-1109-root-3gc12.1.3).

Agents keep committing to local main while a commit is being compiled. Pushing a named, verified commit instead of the
moving tip means later commits simply wait for the next run, and nothing unverified reaches the remote.

    scripts/land_main.py --lane DIR [--rev REV] [--check ARGS]... [--test ARGS]... [--allow-shrink PATH]...
                         [--manifest NAME] [--dry-run]

DIR is a private folder outside the repository. It holds the pinned sibling projects (scripts/ci/checkout_constellation.sh
puts them there) and gets a `frankensim` checkout of the commit: a separate repository without branches that borrows this
one's objects. Never point two runs at one DIR.

Steps, stopping at the first failure:
  0. With --manifest NAME: the source manifest pins every tracked file, so any commit makes it stale. Regenerate it for the
     tip of local main, commit that locally as NAME's work, and land that commit. Takes the place of --rev.
  1. REV (default: local main) must descend from origin main and be on local main.
  2. No tracked text file may lose more than 20 % of its bytes, and none may be removed, unless --allow-shrink names it.
  3. xtask policy checks on the clean checkout.
  4. cargo check --locked: touched crates with --all-targets, everything in the workspace that depends on them with
     --lib --bins, touched packages and cargo scripts outside the workspace, then each --check. Feature-gated targets need a
     --check, e.g. "-p fs-render --features tracer --all-targets". So do standalone packages that only use a touched crate.
  5. Each --test, e.g. "-p fs-airflow --test reversing_opening_port". A test command that runs no test fails.
  6. Push REV to origin main and its legacy mirror, fast-forward only. --dry-run stops before this.

One JSON line per run goes to DIR/landings.jsonl. Jobs are capped at 2 and each command at 55 minutes (AGENTS.md RULE 1.1).
On a machine where cargo is the rch shim, set RCH_SHIM_LOCAL_IDE=1 to build locally.
"""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
STEP_SECONDS = 55 * 60
POLICY = (
    "source-manifest docs claims layers deps contracts unsafe maturity schemas state-charters apps enumeration standalone-locks"
).split()
MANIFEST = ("frankensim-source-manifest.json", "frankensim-source-manifest.spdx.json")
WHOLE_WORKSPACE = {"Cargo.toml", "rust-toolchain.toml", ".cargo/config.toml"}


class Refused(Exception):
    pass


def git(*args, cwd=REPO, check=True, env=None):
    done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, env=env)
    if check and done.returncode:
        raise Refused(f"git {' '.join(args)}: {done.stderr.strip()}")
    return done.stdout if check else done.returncode


def resolve(rev, base):
    rev = git("rev-parse", "--verify", f"{rev}^{{commit}}").strip()
    if base is None:
        git("fetch", "-q", "origin", "main")
        base = "refs/remotes/origin/main"
        if git("merge-base", "--is-ancestor", rev, "refs/heads/main", check=False):
            raise Refused(f"{rev} is not on local main")
    base = git("rev-parse", "--verify", f"{base}^{{commit}}").strip()
    if base == rev:
        raise Refused(f"nothing to land: origin main is already {rev}")
    if git("merge-base", "--is-ancestor", base, rev, check=False):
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


def commit_manifest(lane, name):
    """Commit a regenerated source manifest on top of local main. Returns the new commit, or the tip if it was current."""
    git("fetch", "-q", "origin", "main")
    tip = git("rev-parse", "refs/heads/main").strip()
    tree = checkout(lane, tip)
    cargo(tree, new_logs(lane, tip), "manifest", "run", "-q", "--locked", "--offline", "-j", "2", "-p", "xtask", "--", "generate-source-manifest")
    changed = git("diff", "--name-only", cwd=tree).split()
    if not changed:
        return tip
    if not set(changed) <= set(MANIFEST):
        raise Refused(f"generate-source-manifest changed other files: {changed}")
    private = {**os.environ, "GIT_INDEX_FILE": str(lane / "commit.index")}
    git("read-tree", tip, env=private)
    blobs = {path: git("hash-object", "-w", "--no-filters", str(tree / path)).strip() for path in changed}
    contents = {path: (tree / path).read_bytes() for path in changed}
    git("checkout", "-q", "--", *changed, cwd=tree)  # leave the lane clean even if the commit below loses a race
    for path, blob in blobs.items():
        git("update-index", "--cacheinfo", f"100644,{blob},{path}", env=private)
    count = git("rev-list", "--count", f"refs/remotes/origin/main..{tip}").strip()
    message = f"Regenerate the source manifest for {count} local commits\n\nUp to {tip[:10]}. No other file changes.\n\nWork by {name}.\n"
    new = git("commit-tree", git("write-tree", env=private).strip(), "-p", tip, "-m", message).strip()
    git("update-ref", "refs/heads/main", new, tip)  # fails if somebody committed meanwhile
    for path, blob in blobs.items():
        # The commit bypassed the shared index and working tree. Refresh both, unless somebody changed the file there.
        old = git("rev-parse", f"{tip}:{path}").strip()
        if git("hash-object", "--no-filters", "--", path).strip() == old:
            (REPO / path).write_bytes(contents[path])
        if git("ls-files", "-s", "--", path).split()[1:2] == [old]:
            if git("update-index", "--cacheinfo", f"100644,{blob},{path}", check=False):
                print(f"WARNING: the shared index is busy; run `git reset -q -- {path}` or the next commit reverts it")
    print(f"committed the source manifest on local main: {new[:10]}")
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
        try:
            code = subprocess.run(
                ["cargo", *args], cwd=tree, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, timeout=STEP_SECONDS
            ).returncode
        except subprocess.TimeoutExpired:
            raise Refused(f"{name} ran over {STEP_SECONDS // 60} minutes, see {log}")
    text = log.read_text(errors="replace")
    if code:
        shown = [line for line in text.splitlines() if re.match(r"error|VIOLATION|test .* FAILED$|test result: FAILED", line)]
        raise Refused(f"{name} failed ({code}), see {log}\n  " + "\n  ".join(shown[:20]))
    print(f"   ok, {time.monotonic() - began:.0f} s", flush=True)
    return text


def lock_changes(base, rev):
    """Names of the packages whose Cargo.lock entry differs between the two commits."""
    old, new = (
        {(p["name"], p["version"]): p for p in tomllib.loads(git("show", f"{commit}:Cargo.lock"))["package"]} for commit in (base, rev)
    )
    return {key[0] for key in old.keys() | new.keys() if old.get(key) != new.get(key)}


def touched_crates(tree, changed, base, rev):
    """Workspace packages that own a changed file, the workspace packages that depend on them (from the resolved graph), and
    the changed manifests and cargo scripts outside the workspace. A changed Cargo.lock entry counts as a change to its
    package, and a changed root manifest, toolchain or cargo configuration as a change to everything."""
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
    touched, standalone = set(), set()
    for _, path in changed:
        # The nearest manifest owns the file: a standalone package may sit inside a workspace crate's folder.
        owner = next((p for p in Path(path).parents if (tree / p / "Cargo.toml").is_file()), Path("."))
        if owner in folders:
            touched.add(folders[owner])
        elif owner != Path("."):
            standalone.add(str(owner / "Cargo.toml"))
        elif path.endswith(".rs") and (tree / path).is_file():
            standalone.add(path)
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
    return sorted(names[i] for i in touched), sorted(names[i] for i in (reached & members) - touched), sorted(standalone)


def packages(names):
    return [word for name in names for word in ("-p", name)]


def land(args, row):
    base, rev = resolve(commit_manifest(args.lane, args.manifest) if args.manifest else args.rev, args.base)
    row.update(base=base, rev=rev)
    changed = changes(base, rev)
    print(f"{base[:10]} -> {rev[:10]}: {git('rev-list', '--count', f'{base}..{rev}').strip()} commits, {len(changed)} files")
    refuse_shrinks(base, rev, changed, set(args.allow_shrink))
    tree = checkout(args.lane, rev)
    logs = new_logs(args.lane, rev)

    for check in POLICY:
        cargo(tree, logs, f"check-{check}", "run", "-q", "--locked", "--offline", "-j", "2", "-p", "xtask", "--", f"check-{check}")
    touched, dependents, standalone = touched_crates(tree, changed, base, rev)
    row.update(touched=touched, dependents=len(dependents), standalone=standalone)
    check = ("check", "--locked", "--offline", "-j", "2", "--keep-going")
    if touched:
        cargo(tree, logs, "touched", *check, "--all-targets", *packages(touched))
    if dependents:
        cargo(tree, logs, "dependents", *check, "--lib", "--bins", *packages(dependents))
    for manifest in standalone:
        # Cargo scripts (a .rs file with its own manifest block) have no lock file.
        flags = ("-Zscript",) if manifest.endswith(".rs") else ("--locked", "--all-targets")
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
    git("push", "origin", f"{rev}:refs/heads/main", f"{rev}:refs/heads/master")
    git("fetch", "-q", ".", f"{rev}:refs/heads/master")  # the local mirror, fast-forward only
    waiting = git("rev-list", "--count", f"{rev}..refs/heads/main").strip()
    print(f"pushed {rev}; {waiting} newer local commits wait for the next run")
    return "pushed"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lane", type=Path, required=True, metavar="DIR")
    parser.add_argument("--rev", default="refs/heads/main")
    parser.add_argument("--base", help="compare with this commit instead of origin main (needs --dry-run)")
    parser.add_argument("--check", action="append", default=[], metavar="ARGS")
    parser.add_argument("--test", action="append", default=[], metavar="ARGS")
    parser.add_argument("--allow-shrink", action="append", default=[], metavar="PATH")
    parser.add_argument("--manifest", metavar="NAME", help="commit a regenerated source manifest first, signed NAME")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.base and not args.dry_run:
        parser.error("--base needs --dry-run")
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
