/** Build just the harpsichord into a fresh directory. The self-contained
 * copy also opens offline under file:// without a local server. */
import { build } from "vite";
import { readdir, readFile, writeFile, mkdir, copyFile } from "node:fs/promises";
import { join, resolve, basename } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const [source, destination] = process.argv.slice(2).map((p) => resolve(p));
if (!source || !destination) throw Error("Expected exported data directory and a fresh output directory");
await mkdir(destination);
const product = await build({
  root,
  configFile: false,
  base: "./",
  publicDir: false,
  build: {
    outDir: destination,
    emptyOutDir: false,
    assetsInlineLimit: 2000000,
    cssCodeSplit: false,
    modulePreload: false,
    rollupOptions: { input: join(root, "harpsichord.html"), output: { codeSplitting: false } },
  },
});
const files = product.output;
const js = files.filter((f) => f.type === "chunk");
if (js.length !== 1 || !Object.keys(js[0].modules).some((m) => m.endsWith("/three_renderer.mjs")))
  throw Error("Expected one bundle including FrankenThreeD");
let html = await readFile(join(destination, "harpsichord.html"), "utf8");
html = html
  .replace(/<script [^>]*src="[^"]+"[^>]*><\/script>/, "")
  .replace(
    /<link [^>]*href="[^"]+\.css"[^>]*>/,
    () => "<style>" + files.find((f) => f.fileName.endsWith(".css")).source + "</style>",
  );
await mkdir(join(destination, "data", "k208"), { recursive: true });
const takes = JSON.parse(await readFile(join(source, "index.json"), "utf8"));
const assets = new Set(["index.json", ...takes.flatMap((t) => Object.values(t.assets).map((a) => a.file))]);
const out = join(destination, "Scarlatti K208.html");
await writeFile(out, html.split("</body>")[0], { flag: "wx" });
for (const name of await readdir(source)) {
  if (!assets.has(name) || basename(name) !== name) throw Error("Unexpected asset " + name);
  const path = join(source, name);
  await copyFile(path, join(destination, "data", "k208", name));
  const b64 = (await readFile(path)).toString("base64");
  await writeFile(
    out,
    '<script type="application/octet-stream" id="k208-' + name + '">' + b64 + "</script>\n",
    { flag: "a" },
  );
  assets.delete(name);
}
if (assets.size) throw Error("Missing data " + [...assets]);
const code = js[0].code.replace(/<\/script/gi, "<\\/script");
await writeFile(out, '<script type="module">' + code + "</script></body></html>", { flag: "a" });
