// Build a new, self-contained studio from the compiled geometry, the
// score clock and three packet directories. Never clean a destination.
// FOLDED_WASM=path FOLDED_PATHS=dir node tools/bassoon-build.mjs FOLDED SITE MAPLE GOLD VENT [SHARES]
import { build } from "vite";
import { createHash } from "node:crypto";
import { execFileSync, spawnSync } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";
import { shareTags } from "../cloudflare/studios.mjs";

const [, , binary, output, maple, gold, vent, images] = process.argv;
assert(vent, "expected geometry executable, destination and three performances");
const root = fileURLToPath(new URL("../", import.meta.url));
const site = resolve(output), outDir = resolve(site, "bassoon");
const clock = JSON.parse(execFileSync("python3", [resolve(root, "tools/bassoon.py"), "--score"]));
const geometry = JSON.parse(execFileSync(binary, ["--geometry"]));
geometry.names = readFileSync(resolve(root, "../../data/instruments/geometry/bassoon-folded-v1/ports.tsv"), "utf8")
  .trim().split("\n").filter(x => !x.startsWith("#")).map(x => x.split("\t").at(-1));
assert.equal(geometry.names.length, geometry.holes.length);
const sources = new Map();
const takes = [maple, gold, vent].map(dir => {
  const info = JSON.parse(readFileSync(resolve(dir, "take.json")));
  assert.equal(info.seconds * 1000, clock.duration);
  assert.equal(info.body.length, info.seconds / info.page);
  assert.equal(info.tip.length, info.seconds * 2);
  assert.equal(info.onset.length, 20);
  for (const name of ["seat", "near", "loft"]) assert.equal(info.listen[name].blocks.length, info.body.length);
  for (const digest of [info.body, info.tip, info.onset, ...Object.values(info.listen).map(m => m.blocks)].flat()) {
    assert(/^[0-9a-f]{24}$/.test(digest));
    sources.set(digest, dir);
  }
  return info;
});
assert(takes.every(t => t.pascals === takes[0].pascals && t.page === takes[0].page));
const digestOf = bytes => createHash("sha256").update(bytes).digest("hex").slice(0, 24);
assert(process.env.FOLDED_WASM, "set FOLDED_WASM to the folded-interactive module");
const wasm = readFileSync(process.env.FOLDED_WASM);
const solver = digestOf(wasm);
assert(process.env.FOLDED_PATHS, "supply the two seat impulse banks from room_audition --paths");
const responses = Buffer.concat(["l", "r"].map(k => {
  const response = readFileSync(resolve(process.env.FOLDED_PATHS, "rec-seat-" + k + ".f32"));
  assert.equal(response.length, 25 * 62400 * 4);
  return response;
}));
const hall = digestOf(responses);
const trial = new WebAssembly.Instance(new WebAssembly.Module(wasm)).exports;
const ptr = trial.folded_init(0);
assert(ptr && trial.folded_pose && trial.folded_span && trial.folded_rest);
assert.deepEqual([...new Float32Array(trial.memory.buffer, ptr, 6)], [48000, 128, 152, 3, 259, 16]);
const ir = trial.folded_paths(62400);
assert(ir);
new Uint8Array(trial.memory.buffer, ir, responses.length).set(responses);
assert(trial.folded_listen());
const card = images && JSON.parse(readFileSync(resolve(images, "cards.json"))).bassoon;
const bundle = await build({
  root, configFile: false, publicDir: false, base: "./", logLevel: "warn",
  define: { __K292__: JSON.stringify({ clock, geometry, takes, solver, hall }) },
  plugins: [{
    name: "committed-renderer", enforce: "pre",
    load(id) {
      const [, repo, file] = id.match(/^(.*\/franken_threed)\/([^?]+\.m?js)$/) ?? [];
      if (!repo) return null;
      const r = spawnSync("git", ["-C", repo, "show", "HEAD:" + file], { encoding: "utf8", maxBuffer: 2 ** 26 });
      assert.equal(r.status, 0, r.stderr);
      return r.stdout;
    },
  }, {
    name: "bassoon-card",
    transformIndexHtml(html) {
      return html.replace("</head>", shareTags("bassoon", card) + "\n</head>");
    },
  }],
  build: { outDir, emptyOutDir: false, write: false, rollupOptions: { input: resolve(root, "bassoon.html") } },
});
assert(bundle.output.some(item => item.type === "chunk" && Object.keys(item.modules)
  .some(p => p.endsWith("/franken_threed/tools/ingest/three_renderer.mjs"))), "FrankenThreeD sibling missing");
mkdirSync(site);
function emit(name, bytes, path = outDir) {
  const file = resolve(path, name);
  assert(file.startsWith(path + "/"));
  mkdirSync(dirname(file), { recursive: true });
  writeFileSync(file, bytes, { flag: "wx" });
}
for (const item of bundle.output) {
  emit(item.fileName === "bassoon.html" ? "index.html" : item.fileName, item.type === "chunk" ? item.code : item.source);
}
for (const [digest, dir] of sources) {
  const buf = readFileSync(resolve(dir, digest + ".bin"));
  assert.equal(digestOf(buf), digest);
  emit(digest + ".bin", buf);
}
emit(solver + ".bin", wasm);
emit(hall + ".bin", responses);
if (card) for (const name of new Set([card.opengraph, card.twitter])) emit(name, readFileSync(resolve(images, name)));
emit("favicon.svg", readFileSync(resolve(root, "public/favicon.svg")));
emit("franken_threed-LICENSE.txt", readFileSync(resolve(root, "../../../franken_threed/LICENSE")));
for (const pkg of ["@fontsource-variable/inter", "@fontsource-variable/fraunces", "@fontsource/jetbrains-mono"])
  emit(pkg.split("/")[1] + "-LICENSE.txt", readFileSync(resolve(root, "node_modules", pkg, "LICENSE")));
emit(".assetsignore", "**/._*\n**/.DS_Store\n", site);
// The worklet's companion worker must inherit the same embedder
// policy as the page, including on an uncached first load.
emit("_headers", `/bassoon/*
  Cross-Origin-Opener-Policy: same-origin
  Cross-Origin-Embedder-Policy: require-corp
/bassoon/*.bin
  Cache-Control: public, max-age=31536000, immutable
/bassoon/assets/*
  Cache-Control: public, max-age=31536000, immutable
`, site);
console.log(outDir, sources.size, "data blocks");
