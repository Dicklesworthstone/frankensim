// node tools/trombone-build.mjs NEW_OUTPUT/trombone PACKED_TAKES
// PACKED_TAKES is the output of trombone-pack.py. Only immutable objects
// named by this performance go to the page. Keep local audio and the
// reference outside the build tree.
import { build } from "vite";
import { execFileSync } from "node:child_process";
import { constants, copyFileSync, existsSync, linkSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { createHash } from "node:crypto";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const [dest, takes] = process.argv.slice(2), out = resolve(dest ?? "");
if (!takes || basename(out) !== "trombone" || existsSync(out)) throw Error("Choose a fresh output ending in /trombone and supply the packed takes");
const sha = file => createHash("sha256").update(readFileSync(file)).digest("hex");
const put = (from, to) => copyFileSync(from, to, constants.COPYFILE_EXCL | constants.COPYFILE_FICLONE);
const book = join(takes, "book.json");
const index = sha(book) + ".json", data = JSON.parse(readFileSync(book, "utf8"));
const sink = join(root, "public/live/sink-worklet.js");
const sinkKey = sha(sink).slice(0, 16);
const names = new Set([data.horn, data.score, data.beam, data.engine, ...Object.values(data.responses)]);
for (const m of ["brass", "gold"]) {
  const take = data.takes[m];
  names.add(take.card);
  for (const name of [...take.detail, ...take.motion]) names.add(name);
  for (const s of Object.values(take.audio)) {
    names.add(s.envelope);
    for (const part of s.files) names.add(part);
  }
}
const cards = ["trombone.jpg", "twitter.jpg"].map(name => {
  const file = join(root, "share/trombone", name);
  return { name, file, version: sha(file).slice(0, 12) };
});
await build({
  root, configFile: false, base: "./", publicDir: false,
  define: { "import.meta.env.TROMBONE_BOOK": JSON.stringify(index),
    "import.meta.env.VITE_LIVE_VERSION": JSON.stringify(sinkKey) },
  plugins: [{ name: "share", transformIndexHtml: html =>
    cards.reduce((s, c) => s.replace("/" + c.name, "/" + c.name + "?v=" + c.version), html) }],
  build: { target: "es2022", outDir: out, emptyOutDir: false,
    rollupOptions: { input: join(root, "trombone.html") } },
});
put(join(out, "trombone.html"), join(out, "index.html"));
put(join(root, "public/favicon.svg"), join(out, "favicon.svg"));
mkdirSync(join(out, "live", sinkKey), { recursive: true });
put(sink, join(out, "live", sinkKey, "sink-worklet.js"));
for (const { file, name } of cards) put(file, join(out, name));
const method = join(root, "../../data/instruments/phrases/marcello-sonata.md");
put(method, join(out, "method.md"));
// Turn the same reading into a page for the visitor. Only the static
// build needs Pandoc. Keep the portable Markdown alongside the page.
const reading = execFileSync("pandoc", ["-f", "gfm", "-t", "html5", "--wrap=none",
  "--syntax-highlighting=none", method], { encoding: "utf8", timeout: 20000 })
  .replaceAll('href="https://frankensim.org/trombone/', 'href="../')
  .replaceAll("<table>", '<div class="data"><table>').replaceAll("</table>", "</table></div>");
const contents = Array.from(reading.matchAll(/<h2 id="([^"]+)">([^<]+)<\/h2>/g),
  ([, id, heading]) => `<li><a href="#${id}">${heading}</a></li>`).join("");
const css = readFileSync(join(out, "index.html"), "utf8").match(/href="\.\/(assets\/trombone-[^"]+\.css)"/)?.[1];
if (!css || !contents) throw Error("Missing typography or sections for the listening score");
mkdirSync(join(out, "method"));
writeFileSync(join(out, "method/index.html"), `<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>The two Ds in Marcello’s sonata · Inside the FrankenSim trombone</title>
<meta name="description" content="Follow a note from lip contact to the listening seats, try short and long positions for the same D, and see what changes in gold.">
<link rel="icon" href="../favicon.svg">
<link rel="stylesheet" href="../${css}">
<style>
main.reading{width:min(92%,1120px);padding:0 0 3rem}
.reading header{display:flex;justify-content:space-between;align-items:center;min-height:68px;border-bottom:1px solid var(--thin)}
.reading header a:first-child{color:var(--amber);font-weight:640}
.reading header a[href="#contents"]{display:none}
.layout{display:grid;grid-template-columns:minmax(0,1fr) 22%;gap:7%;padding:52px 0}
.reading aside{grid-column:2;grid-row:1;position:sticky;top:32px;align-self:start}
.reading aside img{width:100%;border-radius:10px;border:1px solid var(--thin);margin:0 0 1.6rem}
.reading ol{padding:0 0 0 24px;line-height:1.45;color:var(--faded)}
.reading li{padding:5px 0 5px 4px}
.reading li::marker{font:12px var(--mono);color:var(--amber)}
.reading article{font-size:16px;overflow-wrap:anywhere}
.reading h1{font-size:clamp(42px,5vw,74px);letter-spacing:-.056em;line-height:1.035;text-wrap:balance}
.reading h2{border-top:1px solid var(--thin);padding-top:1em;margin:1.45em 0 .65em;text-wrap:balance;color:var(--amber)}
.reading h3{font-size:1.4em;margin:1.55em 0 .5em}
.reading p{color:#c1d2d5;font-size:1em;line-height:1.69;margin:1em 0}
.reading strong{color:var(--ink);font-weight:650}
.reading article a,.reading article a strong{color:var(--teal);text-decoration:underline;text-underline-offset:.2em}
.reading article a:hover,.reading article a:hover strong{color:var(--ink)}
.reading code{font: .88em/1.6 var(--mono);color:var(--amber)}
.reading pre,.data{overflow:auto;margin:1.6em 0;border-radius:9px;border:1px solid var(--thin);background:#101e22}
.reading pre{padding:18px}
.reading table{border-collapse:collapse;font-size:.91em;width:100%;line-height:1.52;color:#c1d2d5}
.reading th,.reading td{vertical-align:top;text-align:left;padding:.7em .9em}
.reading th{background:#203438;font-weight:600;color:var(--ink)}
.reading td{border-top:1px solid var(--thin)}
.reading td:first-child{min-width:8em;color:var(--ink);font-weight:540}
@media(max-height:680px){.reading aside{position:static}}
@media(max-width:840px){
  .reading header a[href="#contents"]{display:block;color:var(--teal)}
  .reading header{min-height:58px;font-size:13px;gap:.75em}
  .reading header span{display:none}
  .layout{display:flex;flex-direction:column;gap:28px;padding:30px 0}
  .reading aside{position:static;order:2}.reading aside img{display:none}
  .reading article{width:100%}.reading table{font-size:.84em}
  .reading td:first-child{min-width:5em}.reading td,.reading th{padding:.6em}
}
</style></head>
<body><main class="reading">
<header><a href="../">← Trombone<span> studio</span></a><a href="#contents">Contents ↓</a><a href="../method.md">Markdown<span> source</span> ↗</a></header>
<div class="layout"><aside id="contents"><a href="../?view=bore&amp;t=2.7#studio"><img src="../trombone.jpg" alt="Inspect the pressure wave on the opening A"></a>
<div class="kicker">In this guide</div><ol>${contents}</ol></aside>
<article>${reading}</article></div>
<footer><a href="../">← Return to the score</a><a href="../?play=1">Play the instrument ↗</a></footer>
</main></body></html>`, { flag: "wx" });
mkdirSync(join(out, "data"));
put(book, join(out, "data", index));
for (const name of names) {
  const from = join(takes, name), to = join(out, "data", name);
  if (!/^[a-f0-9]{64}\.(bin|json|flac|wasm|txt)$/.test(name) || sha(from) !== name.slice(0, 64)) {
    throw Error("Bad recital file " + name);
  }
  try { linkSync(from, to); } catch (e) {
    if (!["EXDEV", "ENOTSUP", "EPERM"].includes(e.code)) throw e;
    put(from, to);
  }
}
writeFileSync(join(out, "../_headers"), `/trombone/*
  Cross-Origin-Opener-Policy: same-origin
  Cross-Origin-Embedder-Policy: require-corp
/trombone/assets/*
  Cache-Control: public, max-age=31536000, immutable
/trombone/data/*
  Cache-Control: public, max-age=31536000, immutable
`, { flag: "wx" });
console.log(names.size + " media objects, book " + index);
