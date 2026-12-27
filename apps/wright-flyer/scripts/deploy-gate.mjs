#!/usr/bin/env node
// Deploy gate for the First Flight page.
//
// The wasm engine is built from sibling crates that other agents edit in this
// shared tree. A deploy therefore has to say which kernel sources its engine
// came from, and must not ship an engine whose sources moved while it was being
// built and tested. `begin` remembers the kernel's digest; `check` refuses when
// it has changed and otherwise writes dist-cf/wright-flyer/build.json, which
// ships with the page and names the kernel, the wasm and the entry bundle.
//
//   node scripts/deploy-gate.mjs begin    before the wasm build
//   node scripts/deploy-gate.mjs check    after the kernel tests and the bundle
//
// The kernel is crates/fs-flyer-wasm and every crate it reaches through path
// dependencies: a change in any of them changes the wasm (the audit correction
// to claim C049 of the 2026-11-26 modes-of-reasoning run). Each crate
// contributes its Cargo.toml, its build script and everything under src/; the
// flyer's Cargo.lock is added.

import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, join, normalize, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const APP = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const REPO = resolve(APP, "../..");
const FLYER = "crates/fs-flyer-wasm";
const SITE = join(APP, "dist-cf/wright-flyer");
const REMEMBERED = join(APP, "node_modules/.cache/wright-flyer-deploy-kernel.json");

/** @param {string | Buffer} bytes */
const sha256 = (bytes) => createHash("sha256").update(bytes).digest("hex");

/**
 * Path dependencies a manifest names: every `path = "..."` key under a section
 * whose name ends in `dependencies`.
 * @param {string} toml
 * @returns {string[]}
 */
export function manifestPathDeps(toml) {
  const deps = [];
  let underDependencies = false;
  for (const line of toml.split("\n")) {
    const text = line.trim();
    const header = /^\[+([^\]]+)\]+/.exec(text);
    if (header) {
      underDependencies = /dependencies$/.test(header[1].trim());
      continue;
    }
    const path = underDependencies && /\bpath\s*=\s*"([^"]+)"/.exec(text);
    if (path) {
      deps.push(path[1]);
    }
  }
  return deps;
}

/**
 * The flyer crate and every crate it reaches, as repo-relative directories.
 * `readManifest(dir)` returns the Cargo.toml text of one such directory.
 * @param {(dir: string) => string} readManifest
 * @param {string} [root]
 * @returns {{ dir: string, name: string }[]}
 */
export function kernelCrates(readManifest, root = FLYER) {
  const reached = new Map();
  const pending = [root];
  while (pending.length > 0) {
    const dir = pending.pop();
    if (reached.has(dir)) {
      continue;
    }
    const manifest = readManifest(dir);
    const name = /^name\s*=\s*"([^"]+)"/m.exec(manifest);
    reached.set(dir, name ? name[1] : dir);
    for (const dep of manifestPathDeps(manifest)) {
      pending.push(normalize(join(dir, dep)));
    }
  }
  return [...reached].map(([dir, name]) => ({ dir, name })).sort((a, b) => a.name.localeCompare(b.name));
}

/**
 * The files one crate contributes, relative to its directory, in a fixed order.
 * @param {string} dir
 * @returns {string[]}
 */
function crateFiles(dir) {
  const files = ["Cargo.toml"];
  if (existsSync(join(REPO, dir, "build.rs"))) {
    files.push("build.rs");
  }
  const walk = (/** @type {string} */ sub) => {
    for (const entry of readdirSync(join(REPO, dir, sub), { withFileTypes: true })) {
      const rel = `${sub}/${entry.name}`;
      if (entry.isDirectory()) {
        walk(rel);
      } else if (entry.isFile()) {
        files.push(rel);
      }
    }
  };
  if (existsSync(join(REPO, dir, "src"))) {
    walk("src");
  }
  return files.sort();
}

/** @param {string} path */
const readFileHash = (path) => sha256(readFileSync(join(REPO, path)));

/**
 * `{ path: sha256 }` for every file the kernel's crates contribute, plus the
 * flyer's lock file.
 * @param {{ dir: string, name: string }[]} crates
 * @param {{ list: (dir: string) => string[], hash: (path: string) => string }} [io]
 * @returns {Record<string, string>}
 */
export function kernelRecord(crates, io = { list: crateFiles, hash: readFileHash }) {
  /** @type {Record<string, string>} */
  const files = {};
  for (const crate of crates) {
    for (const file of io.list(crate.dir)) {
      const path = `${crate.dir}/${file}`;
      files[path] = io.hash(path);
    }
  }
  files[`${FLYER}/Cargo.lock`] = io.hash(`${FLYER}/Cargo.lock`);
  return files;
}

/**
 * One digest over a `{ path: sha256 }` record; the order of keys does not matter.
 * @param {Record<string, string>} files
 */
export function digestOf(files) {
  return sha256(
    Object.keys(files)
      .sort()
      .map((path) => `${path}\0${files[path]}\n`)
      .join(""),
  );
}

/**
 * Per-crate digests of a record: each crate's own files, selected by directory.
 * @param {{ dir: string, name: string }[]} crates
 * @param {Record<string, string>} files
 * @returns {Record<string, string>}
 */
export function crateDigests(crates, files) {
  /** @type {Record<string, string>} */
  const out = {};
  for (const crate of crates) {
    const prefix = `${crate.dir}/`;
    out[crate.name] = digestOf(Object.fromEntries(Object.entries(files).filter(([path]) => path.startsWith(prefix))));
  }
  return out;
}

/**
 * How two records differ: `added`, `removed` or `changed`, one line per path.
 * @param {Record<string, string>} before
 * @param {Record<string, string>} after
 */
export function changed(before, after) {
  const lines = [];
  for (const [path, sha] of Object.entries(before)) {
    if (after[path] === undefined) {
      lines.push(`removed ${path}`);
    } else if (after[path] !== sha) {
      lines.push(`changed ${path}`);
    }
  }
  for (const path of Object.keys(after)) {
    if (!(path in before)) {
      lines.push(`added ${path}`);
    }
  }
  return lines.sort();
}

/** @param {string} dir */
const readManifest = (dir) => readFileSync(join(REPO, dir, "Cargo.toml"), "utf8");

/** The wasm the bundle loads: the newest engine file matching `pattern`, which some script chunk must name. */
function shippedWasm(pattern = /^fs_flyer_wasm_bg-.*\.wasm$/) {
  const assetsDir = join(SITE, "assets");
  const assets = readdirSync(assetsDir);
  const engines = assets
    .filter((name) => pattern.test(name))
    .map((name) => ({ name, at: statSync(join(assetsDir, name)).mtimeMs }))
    .sort((a, b) => b.at - a.at);
  const engine = engines[0];
  if (!engine) {
    return null;
  }
  const named = assets
    .filter((name) => name.endsWith(".js"))
    .some((name) => readFileSync(join(assetsDir, name), "utf8").includes(engine.name));
  return named ? engine.name : null;
}

function main() {
  const mode = process.argv[2];
  const crates = kernelCrates(readManifest);
  if (mode === "begin") {
    const files = kernelRecord(crates);
    mkdirSync(dirname(REMEMBERED), { recursive: true });
    writeFileSync(REMEMBERED, JSON.stringify(files));
    console.log(
      `deploy gate: kernel ${digestOf(files).slice(0, 16)} over ${Object.keys(files).length} files in ${crates.length} crates`,
    );
    return 0;
  }
  if (mode !== "check") {
    console.error("usage: node scripts/deploy-gate.mjs begin | check");
    return 2;
  }
  let before;
  try {
    before = JSON.parse(readFileSync(REMEMBERED, "utf8"));
  } catch {
    console.error("deploy gate: no kernel record to check against; run `node scripts/deploy-gate.mjs begin` before the wasm build");
    return 2;
  }
  const after = kernelRecord(crates);
  const moved = changed(before, after);
  if (moved.length > 0) {
    console.error(
      `deploy gate: the kernel moved under this build (${moved.length} file${moved.length === 1 ? "" : "s"}); run deploy:cf again`,
    );
    for (const line of moved.slice(0, 40)) {
      console.error(`  ${line}`);
    }
    return 1;
  }
  const wasm = shippedWasm();
  if (wasm === null) {
    console.error("deploy gate: no engine wasm in dist-cf/wright-flyer/assets is named by a script chunk");
    return 1;
  }
  const wasmSimd = shippedWasm(/^fs_flyer_wasm_simd_bg-.*\.wasm$/);
  const entry = [
    ...new Set(
      [...readFileSync(join(SITE, "index.html"), "utf8").matchAll(/assets\/(index-[A-Za-z0-9_-]+\.(?:js|css))/g)].map(
        (m) => `assets/${m[1]}`,
      ),
    ),
  ];
  const info = {
    builtAt: new Date().toISOString(),
    kernelDigest: digestOf(after),
    kernelCrates: crateDigests(crates, after),
    kernelFiles: Object.keys(after).length,
    lockSha256: after[`${FLYER}/Cargo.lock`],
    wasm: { path: `assets/${wasm}`, sha256: sha256(readFileSync(join(SITE, "assets", wasm))) },
    ...(wasmSimd === null
      ? {}
      : { wasmSimd: { path: `assets/${wasmSimd}`, sha256: sha256(readFileSync(join(SITE, "assets", wasmSimd))) } }),
    entry,
  };
  writeFileSync(join(SITE, "build.json"), `${JSON.stringify(info, null, 2)}\n`);
  console.log(
    `deploy gate: kernel ${info.kernelDigest.slice(0, 16)} unchanged; wrote ${relative(process.cwd(), join(SITE, "build.json"))}`,
  );
  return 0;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  process.exitCode = main();
}
