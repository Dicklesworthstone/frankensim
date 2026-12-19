// A standalone embed. The output directory must be new.
import { build } from "vite";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import { constants, copyFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";
import assert from "node:assert/strict";
const root = fileURLToPath(new URL("../", import.meta.url));
const pages = resolve(process.argv[2], "pages"),
  outDir = resolve(process.argv[3]);
const data = JSON.parse(readFileSync(resolve(pages, "index.json"), "utf8"));
assert(data.rate === 48000 && data.step === 4 && data.fs === 20 && data.takes.length === 2);
assert.deepEqual(data.rooms, ["stand", "recital", "club", "direct", "left", "right"]);
assert(data.format === 2 && data.studies.length === 2);
const copied = new Set();
for (const take of [...data.takes, ...data.studies]) {
  assert.equal(take.pitches.length, data.rooms.length);
  for (const series of take.pitches)
    assert.equal(series.length, data.studies.includes(take) ? 200 : data.notes.length);
}
const bundle = await build({
  root,
  configFile: false,
  publicDir: false,
  base: "./",
  logLevel: "warn",
  define: { __OBOE__: JSON.stringify(data) },
  build: { outDir, emptyOutDir: false, write: false, rollupOptions: { input: resolve(root, "oboe.html") } },
});
const rendered = bundle.output.some(
  (o) =>
    o.type === "chunk" &&
    Object.keys(o.modules).some((path) => path.endsWith("/franken_threed/tools/ingest/three_renderer.mjs")),
);
assert(rendered, "FrankenThreeD sibling was not bundled");
mkdirSync(outDir);
for (const item of bundle.output) {
  const dest = resolve(outDir, item.fileName === "oboe.html" ? "index.html" : item.fileName);
  mkdirSync(dirname(dest), { recursive: true });
  writeFileSync(dest, item.type === "chunk" ? item.code : item.source, { flag: "wx" });
}
for (const take of [...data.takes, ...data.studies]) {
  assert.equal(take.pages.length, data.studies.includes(take) ? 1 : Math.ceil(data.seconds / data.step));
  for (const hash of [...take.pages, take.commands]) {
    if (copied.has(hash)) continue;
    copied.add(hash);
    const name = hash + ".bin";
    const dest = resolve(outDir, name);
    copyFileSync(resolve(pages, name), dest, constants.COPYFILE_EXCL | constants.COPYFILE_FICLONE);
    const page = readFileSync(dest);
    assert.equal(createHash("sha256").update(page).digest("hex"), hash);
  }
}
copyFileSync(resolve(root, "public/favicon.svg"), resolve(outDir, "favicon.svg"));
copyFileSync(resolve(root, "../../../franken_threed/LICENSE"), resolve(outDir, "franken_threed-LICENSE.txt"));
for (const pkg of ["@fontsource-variable/inter", "@fontsource-variable/fraunces", "@fontsource/jetbrains-mono"])
  copyFileSync(
    resolve(root, "node_modules", pkg, "LICENSE"),
    resolve(outDir, pkg.split("/")[1] + "-LICENSE.txt"),
  );
console.log(
  outDir,
  data.seconds + " s",
  data.takes.map((t) => t.key),
);
