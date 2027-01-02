// node tools/trumpet-build.mjs OUT TAKES
// Build the trumpet page into OUT (new, named "trumpet") with the takes that tools/trumpet-pack.py wrote into TAKES. Every file is
// checked against the digest its index names, and the page is built with the digests of the indexes, so a page and a take that do
// not belong together never load.
import { build } from "vite";
import { execFileSync } from "node:child_process";
import { constants, copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), ".."), notes = resolve(root, "../../data/instruments/phrases");
const [target, takes] = process.argv.slice(2), out = resolve(target ?? "");
if (!takes || basename(out) !== "trumpet" || existsSync(out)) throw Error("Expected a new output directory named trumpet, and the packed takes");
const hash = path => createHash("sha256").update(readFileSync(path)).digest("hex");
// On a disk that can share blocks between files, a build adds nothing for the takes' 130 MB. Node 26 cannot ask macOS for that
// (COPYFILE_FICLONE writes a full copy); `cp -c` can. OUT is new, so nothing is written over.
const put = (from, to) => process.platform === "darwin" ? execFileSync("/bin/cp", ["-c", from, to])
  : copyFileSync(from, to, constants.COPYFILE_EXCL | constants.COPYFILE_FICLONE);

const score = hash(join(notes, "trumpet-voluntary.tsv")), shared = ["device.txt", "slots.json", "lobes.json"], models = ["silver", "gold", "linear"];
// What playing it yourself needs, when the packed takes come with FrankenSim's engine for the browser: the engine, the gold
// trumpet's description and the church's answer at each seat. Without the engine the page does not offer it.
const playable = existsSync(join(takes, "engine.wasm")) ? ["engine.wasm", "gold.txt", "room-front.f32", "room-beside.f32", "room-first.f32", "room-third.f32"] : [];
const files = Object.fromEntries([...shared, ...models.map(id => id + "/index.json"), ...playable].map(name => [name, hash(join(takes, name))]));
const parts = models.flatMap(id => {
  const take = JSON.parse(readFileSync(join(takes, id, "index.json")));
  if (take.id !== id || take.scoreHash !== score) throw Error(`${id} does not play the score in the repository`);
  const pages = [...take.moving.pages.map((sha, i) => [`m${i}.gz`, sha]), ...take.sample.pages.map((sha, i) => [`s${i}.gz`, sha]),
    ["body.gz", take.body.page], ...Object.entries(take.audio).map(([seat, sha]) => [seat + ".mp4", sha])];
  for (const [name, sha] of pages) if (hash(join(takes, id, name)) !== sha) throw Error(`${id}/${name} does not belong to its index`);
  return pages.map(([name]) => `${id}/${name}`);
});

const card = join(root, "share/trumpet/trumpet.jpg"), pictured = existsSync(card);
await build({ root, configFile: false, base: "./", publicDir: false,
  define: { "import.meta.env.TRUMPET_FILES": JSON.stringify(files) },
  // Without a picture for link previews the page names none.
  plugins: [{ name: "share-card", transformIndexHtml: html => pictured ? html : html.replace(/^<meta (?:property="og|name="twitter):image.*\n/gm, "") }],
  build: { outDir: out, target: "es2022", rollupOptions: { input: join(root, "trumpet.html") } } });
// The scripts carry their digests in their names, so a browser may keep them.
// With the other two the page may share memory between its threads (src/live/ring.ts).
writeFileSync(join(out, "../_headers"), "/trumpet/*\n  Cross-Origin-Opener-Policy: same-origin\n  Cross-Origin-Embedder-Policy: require-corp\n/trumpet/assets/*\n  Cache-Control: public, max-age=31536000, immutable\n", { flag: "wx" });
put(join(out, "trumpet.html"), join(out, "index.html"));
for (const id of models) mkdirSync(join(out, id));
for (const name of [...Object.keys(files), ...parts]) put(join(takes, name), join(out, name));
if (playable.length) { mkdirSync(join(out, "live")); put(join(root, "public/live/sink-worklet.js"), join(out, "live/sink-worklet.js")); }
put(join(notes, "trumpet-voluntary.md"), join(out, "method.md"));
if (pictured) put(card, join(out, "trumpet.jpg"));
