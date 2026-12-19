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
const destination = resolve(folder);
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
  const catalog = JSON.parse(await readFile(join(source, "catalog.json"), "utf8"));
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
  if (process.argv.includes("--concert")) await makeConcert(takes, source, destination, files, js[0].code);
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
function packJacks(raw) {
  if (raw.length % (705 * 5 * 2)) throw Error("Short jack strip");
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
      if (!["room", "breath", "force", "keys", "modes"].includes(key) && !key.startsWith("jack-")) continue;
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
        const data = pack(packJacks(raw));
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
    const code=await new Response(new Blob([a]).stream().pipeThrough(new DecompressionStream("gzip"))).blob();
    const url=URL.createObjectURL(new Blob([code],{type:"text/javascript"}));
    try{await import(url)} finally{URL.revokeObjectURL(url)}
    </script>`;
  await writeFile(
    join(destination, "Scarlatti K208.html"),
    html.split("</body>")[0] + parts.join("") + start + "</body></html>",
    { flag: "wx" },
  );
}
