import assert from "node:assert/strict";
import test from "node:test";
import { changed, crateDigests, digestOf, kernelCrates, kernelRecord, manifestPathDeps } from "../scripts/deploy-gate.mjs";

test("a manifest's path dependencies are read from every dependencies section and nothing else", () => {
  const toml = [
    "[package]",
    'name = "fs-flyer-wasm"',
    "",
    "[lib]",
    'path = "src/lib.rs"',
    "",
    "[dependencies]",
    'fs-alloc = { path = "../fs-alloc" }',
    'serde = { version = "1", features = ["derive"] }',
    "fs-math = {",
    '  path = "../fs-math",',
    "}",
    "",
    "[target.'cfg(target_arch = \"wasm32\")'.dependencies]",
    'asupersync = { path = "../../../asupersync" }',
    "",
    "[dev-dependencies]",
    'fs-testkit = { path = "../fs-testkit" }',
    "",
    "[[example]]",
    'name = "probe"',
    'path = "examples/probe.rs"',
    "",
    "[workspace.metadata]",
    'x = { path = "../elsewhere" }',
  ].join("\n");
  assert.deepEqual(manifestPathDeps(toml), ["../fs-alloc", "../fs-math", "../../../asupersync", "../fs-testkit"]);
});

test("the kernel is the flyer and every crate it reaches through path dependencies, once each", () => {
  const manifests = new Map([
    [
      "crates/fs-flyer-wasm",
      '[package]\nname = "fs-flyer-wasm"\n[dependencies]\nfs-flyer = { path = "../fs-flyer" }\nfs-system = { path = "../fs-system" }\n',
    ],
    [
      "crates/fs-flyer",
      '[package]\nname = "fs-flyer"\n[dependencies]\nfs-wing = { path = "../fs-wing" }\nfs-system = { path = "../fs-system" }\n',
    ],
    ["crates/fs-wing", '[package]\nname = "fs-wing"\n[dependencies]\nfs-math = { path = "../fs-math" }\n'],
    ["crates/fs-system", '[package]\nname = "fs-system"\n[dependencies]\nfs-math = { path = "../fs-math" }\n'],
    ["crates/fs-math", '[package]\nname = "fs-math"\n'],
    // Reached by nothing: not part of the kernel.
    ["crates/fs-unrelated", '[package]\nname = "fs-unrelated"\n'],
  ]);
  const read = (dir: string): string => {
    const manifest = manifests.get(dir);
    assert.ok(manifest, `unexpected crate ${dir}`);
    return manifest;
  };
  assert.deepEqual(
    kernelCrates(read).map((crate) => crate.name),
    ["fs-flyer", "fs-flyer-wasm", "fs-math", "fs-system", "fs-wing"],
  );
});

test("a record covers each crate's files and the lock, and its digest follows content, not key order", () => {
  const crates = [
    { dir: "crates/fs-system", name: "fs-system" },
    { dir: "crates/fs-flyer-wasm", name: "fs-flyer-wasm" },
  ];
  const listed = new Map([
    ["crates/fs-system", ["Cargo.toml", "src/lib.rs"]],
    ["crates/fs-flyer-wasm", ["Cargo.toml", "src/lib.rs", "src/system.rs"]],
  ]);
  const content = new Map([
    ["crates/fs-system/Cargo.toml", "a"],
    ["crates/fs-system/src/lib.rs", "b"],
    ["crates/fs-flyer-wasm/Cargo.toml", "c"],
    ["crates/fs-flyer-wasm/src/lib.rs", "d"],
    ["crates/fs-flyer-wasm/src/system.rs", "e"],
    ["crates/fs-flyer-wasm/Cargo.lock", "f"],
  ]);
  const io = {
    list: (dir: string): string[] => {
      const files = listed.get(dir);
      assert.ok(files, `unexpected crate ${dir}`);
      return files;
    },
    hash: (path: string): string => {
      const sha = content.get(path);
      assert.ok(sha, `unexpected file ${path}`);
      return sha;
    },
  };
  const files = kernelRecord(crates, io);
  assert.equal(Object.keys(files).length, 6);
  assert.equal(files["crates/fs-flyer-wasm/Cargo.lock"], "f");
  assert.equal(digestOf(Object.fromEntries(Object.entries(files).reverse())), digestOf(files));
  content.set("crates/fs-system/src/lib.rs", "B");
  const moved = kernelRecord(crates, io);
  assert.notEqual(digestOf(moved), digestOf(files));
  const digests = crateDigests(crates, moved);
  assert.equal(digests["fs-system"], digestOf({ "crates/fs-system/Cargo.toml": "a", "crates/fs-system/src/lib.rs": "B" }));
  assert.equal(digests["fs-flyer-wasm"], crateDigests(crates, files)["fs-flyer-wasm"]);
});

test("the gate names every file that was added, removed or changed under a build", () => {
  const before = { "a/Cargo.toml": "1", "a/src/lib.rs": "2", "gone/Cargo.toml": "3" };
  const after = { "a/Cargo.toml": "1", "a/src/lib.rs": "9", "new/src/lib.rs": "4" };
  assert.deepEqual(changed(before, after), ["added new/src/lib.rs", "changed a/src/lib.rs", "removed gone/Cargo.toml"]);
  assert.deepEqual(changed(before, before), []);
});
