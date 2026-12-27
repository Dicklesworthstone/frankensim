/** Build one static studio. The local shortcut serves only the built
 * app and the data it uses, on loopback. No embedded performances. */
import { build, preview } from "vite";
import { readFile, writeFile, mkdir, symlink } from "node:fs/promises";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { gunzipSync, gzipSync } from "node:zlib";
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";

const root = fileURLToPath(new URL("../", import.meta.url));
const script = fileURLToPath(import.meta.url);
const [input, folder] = process.argv.slice(2);
if (!input || !folder) throw Error("Expected exported data directory and a fresh output directory");
const site = process.argv.includes("--site");
// --kernel <wasm-bindgen web directory> adds opt-in offline rendering.
// Default editions still ship only the specialized live instrument.
const kernel = process.argv.indexOf("--kernel");
if (kernel >= 0 && (!process.argv[kernel + 1] || process.argv[kernel + 1].startsWith("--")))
  throw Error("Pass a web binding built with fs-runtime-wasm's performance feature.");
const pair = process.argv.indexOf("--finger-study");
if (pair >= 0 && (!site || !process.argv[pair + 1]))
  throw Error("Use --site --finger-study <packed spruce pair>");
if (site && (input === "--play" || process.argv.includes("--concert")))
  throw Error("Build the public site separately from the local player and portable concert");
const destination = site ? resolve(folder, "harpsichord") : resolve(folder);
if (input === "--play") {
  const server = await preview({
    configFile: false,
    root,
    build: { outDir: destination },
    preview: { host: "127.0.0.1", port: 0, open: "/harpsichord.html" },
  });
  server.printUrls();
  console.log("Press Ctrl-C to close the local studio.");
  setTimeout(() => server.close(), 55 * 60_000).unref();
} else {
  const source = resolve(input);
  if (site) {
    await mkdir(resolve(folder));
    await writeFile(join(folder, ".assetsignore"), "**/._*\n**/.DS_Store\n", { flag: "wx" });
  }
  await mkdir(destination);
  if (kernel >= 0) {
    const binding = resolve(process.argv[kernel + 1]);
    const js = await readFile(join(binding, "fs_runtime_wasm.js"));
    const binary = await readFile(join(binding, "fs_runtime_wasm_bg.wasm"));
    if (!js.includes("export class WasmPluckedBank") || !WebAssembly.validate(binary))
      throw Error("Expected the performance WebAssembly web binding.");
    const dir = join(destination, "kernel");
    await mkdir(dir);
    const write = (name, bytes) => writeFile(join(dir, name), bytes, { flag: "wx" });
    await write("fs_runtime_wasm.js", js);
    await write("fs_runtime_wasm_bg.wasm", binary);
    await write("render.mjs", await readFile(join(root, "src/harpsichordRender.mjs")));
  }
  const product = await build({
    root,
    define: { "import.meta.env.VITE_K208_KERNEL": JSON.stringify(kernel >= 0 ? "1" : "") },
    configFile: false,
    base: "./",
    publicDir: false,
    build: {
      write: !site,
      outDir: destination,
      emptyOutDir: false,
      assetsInlineLimit: 2000000,
      cssCodeSplit: false,
      modulePreload: false,
      rollupOptions: { input: join(root, "harpsichord.html"), output: { codeSplitting: site } },
    },
  });
  const files = product.output;
  const js = files.filter((f) => f.type === "chunk");
  if (!site && js.length !== 1) throw Error("The local player needs a single script");
  if (!js.some((chunk) => Object.keys(chunk.modules).some((m) => m.endsWith("/three_renderer.mjs"))))
    throw Error("Missing FrankenThreeD renderer");
  const manifest = await readFile(join(source, "catalog.json"));
  const catalog = JSON.parse(manifest);
  if (site) {
    await publishStudio(source, manifest, catalog, files, destination, false);
    if (pair >= 0) {
      const extra = resolve(process.argv[pair + 1]);
      const duo = await readFile(join(extra, "catalog.json"));
      const study = JSON.parse(duo);
      if (study.length !== 2 || study.some((t, i) => t.wood !== "spruce-sitka" || t.stagger !== i * 0.00066))
        throw Error("Expected a matched spruce pair");
      const room = join(destination, "hands");
      await mkdir(room);
      await publishStudio(extra, duo, study, files, room, true);
    }
  } else {
    await localPlayer(source, catalog, files, js[0].code);
  }
}

// A crawler must get the complete preview without running the player. Both
// card URLs change with their PNGs, independently of the JS and audio.
async function publishStudio(source, manifest, catalog, files, destination, study) {
  const url = "https://frankensim.org/harpsichord/" + (study ? "hands/" : "");
  const sha = (bytes) => createHash("sha256").update(bytes).digest("hex");
  const write = (path, bytes) => writeFile(join(destination, path), bytes, { flag: "wx" });
  const card = async (name, height) => {
    const png = await readFile(join(root, "share/harpsichord", name + ".png"));
    if (png.toString("ascii", 1, 4) !== "PNG" || png.readUInt32BE(16) !== 1200 || png.readUInt32BE(20) !== height)
      throw Error("Invalid share card " + name);
    const file = name + "-" + sha(png).slice(0, 12) + ".png";
    await write(file, png);
    return url + file;
  };
  const og = await card("opengraph-image", 630);
  const twitter = await card("twitter-image", 600);
  const title = (study ? "At the keyboard" : "Harpsichord") + " · Scarlatti K. 208 — FrankenSim";
  const description = study ?
    "Follow the player's fingers through Scarlatti's Sonata in A major. See the tendons pull, the keys tip and two quills slip past the strings." :
    "Hear Scarlatti’s Sonata in A major on a simulated harpsichord. Follow one note from the pluck through the soundboard to the listener in 3D.";
  const alt =
    "Scarlatti K. 208 on a green and gold harpsichord with a painted lid, beside the stereo waveforms of the opening A.";
  const head = `<link rel="canonical" href="${url}" />
    <meta property="og:type" content="website" />
    <meta property="og:site_name" content="FrankenSim" />
    <meta property="og:url" content="${url}" />
    <meta property="og:title" content="${title}" />
    <meta property="og:description" content="${description}" />
    <meta property="og:image" content="${og}" />
    <meta property="og:image:type" content="image/png" />
    <meta property="og:image:width" content="1200" />
    <meta property="og:image:height" content="630" />
    <meta property="og:image:alt" content="${alt}" />
    <meta name="twitter:card" content="summary_large_image" />
    <meta name="twitter:title" content="${title}" />
    <meta name="twitter:description" content="${description}" />
    <meta name="twitter:image" content="${twitter}" />
    <meta name="twitter:image:alt" content="${alt}" />`;

  // An export folder can also contain previous performances. Publish only
  // the score and hash-checked assets referenced by this exact catalog.
  const data = "data/k208-cantabile/";
  await mkdir(join(destination, data), { recursive: true });
  const copy = async (file, hash) => {
    if (!/^[a-z0-9-]+\.(?:json\.gz|gz|flac)$/.test(file)) throw Error("Unexpected K.208 filename " + file);
    const bytes = await readFile(join(source, file));
    if (sha(bytes) !== hash) throw Error("Damaged K.208 file " + file);
    await write(data + file, bytes);
    return bytes;
  };
  if (!catalog.length) throw Error("Empty K.208 catalog");
  let joins = false;
  for (const entry of catalog) {
    const score = JSON.parse(gunzipSync(await copy(entry.file, entry.sha)));
    joins ||= !!score.articulation;
    if (score.id !== entry.id) throw Error("Different score");
    if (study && (!score.levers || !score.assets.pivot || !score.assets["finger-0"]))
      throw Error("Missing player");
    // Bound simultaneous buffers even for the full-length FLACs. A failed
    // page prevents the catalog from being published.
    const assets = Object.values(score.assets);
    for (let i = 0; i < assets.length; i += 4) {
      const batch = assets.slice(i, i + 4);
      if (batch.some((asset) => asset.take !== entry.id)) throw Error("Different take");
      await Promise.all(batch.map((asset) => copy(asset.file, asset.sha)));
    }
  }
  await write(data + "catalog.json", manifest);
  await mkdir(join(destination, "assets"));
  for (const file of files) {
    if (file.fileName === "harpsichord.html") {
      const page = file.source.replace("</head>", head + "\n  </head>");
      const link = study ? '<a id="edition" href="../">← Compare spruce, cedar and gold</a>'
        : joins ? '<a id="edition" href="hands/">Fixed-wrist study →</a>'
        : '<a id="edition" href="hands/">Follow the player’s hands →</a>';
      await write("index.html", pair < 0 ? page : page
        .replace(/<title>.*?<\/title>/, () => "<title>" + title + "</title>")
        .replace("<!-- K208 companion -->", link));
    } else await write(file.fileName, file.type === "chunk" ? file.code : file.source);
  }
}

async function localPlayer(source, catalog, files, code) {
  const takes = [];
  for (const entry of catalog) {
    if (entry.stagger || entry.wood === "cedar-western-red") continue;
    const data = await readFile(join(source, entry.file));
    const t = JSON.parse(gunzipSync(data));
    if (
      t.id !== entry.id ||
      createHash("sha256").update(data).digest("hex") !== entry.sha ||
      !t.assets.keys ||
      !t.assets["cycle-0"] ||
      !t.assets["board-0"]
    )
      throw Error("Expected paged K.208 data");
    takes.push({ t, entry });
  }
  if (!takes.length) throw Error("Missing level quills");
  // The local preview references the existing, immutable library. Neither the
  // other takes nor inactive views go into the page or its startup path.
  await mkdir(join(destination, "data"));
  await symlink(source, join(destination, "data", "k208-cantabile"), "dir");
  if (process.argv.includes("--concert")) await makeConcert(takes, source, destination, files, code);
  if (process.platform === "darwin") {
    const quote = (s) => "'" + s.replaceAll("'", "'\\''") + "'";
    await writeFile(
      join(destination, "Play K208.command"),
      '#!/bin/zsh\ncd -- "$0:h" || exit 1\nexec ' +
        quote(process.execPath) +
        " " +
        quote(script) +
        " --play .\n",
      { flag: "wx", mode: 0o755 },
    );
  }
}

// Each jack rises smoothly, and its sideways movement differs in scale
// from its force. Store adjacent differences in five separate channels,
// low bytes first. Modulo 65536 makes even a sudden slip reversible.
function packJacks(raw, take) {
  const rows = (take.attackRows ?? 321) + (take.returnRows ?? 384);
  if (raw.length % (rows * 5 * 2)) throw Error("Short jack strip");
  const samples = raw.length / 2;
  const out = Buffer.alloc(raw.length);
  let i = 0;
  for (let c = 0; c < 5; c++) {
    let previous = 0;
    for (let b = c * 2; b < raw.length; b += 10) {
      const x = raw.readUInt16LE(b);
      out[i] = (x - previous) & 255;
      out[i + samples] = ((x - previous) >>> 8) & 255;
      previous = x;
      i++;
    }
  }
  return out;
}

// One portable concert. Keep the complete force strips, both moving
// jacks, chamber stereo and projections of each level instrument.
async function makeConcert(takes, source, destination, files, code) {
  const sha = (b) => createHash("sha256").update(b).digest("hex");
  const pack = (x) => gzipSync(x, { level: 9, mtime: 0 });
  const parts = [];
  const append = (name, data) => {
    const b = data.toString("base64");
    parts.push('<div hidden id="music-' + name + '">');
    for (let i = 0; i < b.length; i += 16384) parts.push("<span>" + b.slice(i, i + 16384) + "</span>");
    parts.push("</div>");
  };
  const catalog = [];
  for (const { t, entry } of takes) {
    const assets = {};
    for (const [key, a] of Object.entries(t.assets)) {
      if (!["room", "breath", "force", "keys", "modes", "pivot", "backing"].includes(key) &&
          !key.startsWith("jack-") && !key.startsWith("finger-")) continue;
      const path = join(source, a.file);
      const original = await readFile(path);
      if (sha(original) !== a.sha || a.take !== t.id) throw Error("Different take");
      if (key === "room") {
        const file = t.id.slice(0, 12) + "-room.mp3";
        const pathOut = join(destination, file);
        execFileSync("ffmpeg", [
          "-v",
          "error",
          "-n",
          "-threads",
          "1",
          "-i",
          path,
          "-c:a",
          "libmp3lame",
          "-b:a",
          "160k",
          "-threads",
          "1",
          pathOut,
        ]);
        const mp3 = await readFile(pathOut);
        const pcm = execFileSync(
          "ffmpeg",
          ["-v", "error", "-threads", "1", "-i", pathOut, "-f", "s16le", "-"],
          { maxBuffer: 80 * 1024 * 1024 },
        );
        if (pcm.length !== 4 * Math.round(t.seconds * t.rate)) throw Error("Concert sample count");
        assets.room = { file, take: t.id, sha: sha(mp3), channels: 2, outline: a.outline };
        append(file, mp3);
      } else if (key.startsWith("jack-")) {
        const raw = gunzipSync(original);
        if (sha(raw) !== a.decoded) throw Error("Damaged jack strip");
        const data = pack(packJacks(raw, t));
        const hash = sha(data);
        const file = t.id.slice(0, 12) + "-" + key + "-" + hash.slice(0, 12) + ".gz";
        assets[key] = { ...a, file, sha: hash, delta: true };
        append(file, data);
      } else {
        assets[key] = a;
        append(a.file, original);
      }
    }
    const raw = Buffer.from(JSON.stringify({ ...t, assets }));
    const data = pack(raw);
    append(entry.file, data);
    catalog.push({ ...entry, sha: sha(data), decoded: sha(raw) });
  }
  append("catalog.json", Buffer.from(JSON.stringify(catalog)));
  append("app", pack(code));
  const html = (await readFile(join(destination, "harpsichord.html"), "utf8"))
    .replace(/<script [^>]*src="[^"]+"[^>]*><\/script>/, "")
    .replace(
      /<link [^>]*href="[^"]+\.css"[^>]*>/,
      () => "<style>" + files.find((f) => f.fileName.endsWith(".css")).source + "</style>",
    )
    .replace("<body>", "<body data-concert>");
  const start = `<script id="concert" type="module">
    const z=atob(document.getElementById("music-app").textContent);
    const a=new Uint8Array(z.length);
    for(let i=0;i<a.length;i++)a[i]=z.charCodeAt(i);
    // Give import.meta.url a file base. A blob URL cannot resolve the
    // studio's relative asset names, even though concert mode never fetches them.
    const app=document.createElement("script");
    app.type="module";
    app.textContent=await new Response(new Blob([a]).stream().pipeThrough(new DecompressionStream("gzip"))).text();
    document.body.append(app);
    </script>`;
  await writeFile(
    join(destination, "Scarlatti K208.html"),
    html.split("</body>")[0] + parts.join("") + start + "</body></html>",
    { flag: "wx" },
  );
}
