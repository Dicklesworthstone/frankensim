// From instrument-lab, with the same folded executable and maple pack
// used for the performance. No network, recording or stock photography.
// PLAYWRIGHT_PATH=… node share/bassoon/render.mjs FOLDED PACK NEW_DIRECTORY
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFileSync, mkdirSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { resolve } from "node:path";
import { gunzipSync } from "node:zlib";
import { build } from "vite";

const [binary, pack, out] = process.argv.slice(2);
assert(out, "Expected folded, maple pack and a new output directory");
const root = resolve(import.meta.dirname, "../..");
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_PATH || "playwright");
const geometry = JSON.parse(execFileSync(binary, ["--geometry"]));
const clock = JSON.parse(execFileSync("python3", [resolve(root, "tools/bassoon.py"), "--score"]));
const take = JSON.parse(readFileSync(resolve(pack, "take.json")));
const hash = take.body[0], bytes = readFileSync(resolve(pack, hash + ".bin"));
assert.equal(createHash("sha256").update(bytes).digest("hex").slice(0, 24), hash);
const data = gunzipSync(bytes), stride = 259, count = 240 * take.page;
assert.equal(data.length, stride * (4 + 2 * count));
function sample(f, j) {
  const i = j * count + f, offset = 4 * stride;
  const value = take.planes ? data[offset + i] + 256 * data.readInt8(offset + stride * count + i)
    : data.readInt16LE(offset + 2 * i);
  return data.readFloatLE(4 * j) * value;
}
// Twenty-five consecutive pressure profiles across the bore on the
// opening B flat. Freeze the mechanism on the central one.
const t = 0.75, frame = Math.floor(t * 240);
const pressure = Array.from({ length: 25 }, (_, i) =>
  Array.from({ length: 38 }, (_, j) => sample(frame - 12 + i, 138 + j)));
const pose = Array.from({ length: stride }, (_, j) => sample(frame, j));
assert(clock.notes[0][0] < t * 1000 && clock.notes[0][1] > t * 1000);
const input = resolve(root, "src/bassoon/share-entry.js");
const bundle = await build({
  root, configFile: false, publicDir: false, logLevel: "error",
  define: { __K292__: JSON.stringify({ clock, geometry, takes: [take] }) },
  build: { write: false, lib: { entry: input, formats: ["iife"], name: "art" } },
  plugins: [{
    name: "bassoon-photograph",
    resolveId(id) { if (id === input) return id; },
    load(id) {
      if (id === input) return `
        export * as T from "three";
        export { Finishes, station } from "./craft";
        export { Bassoon } from "./bassoon";
        export { Reed } from "./reed";
        export { system } from "./part";
        export { punchyAgx } from "../recitalRenderer";
      `;
    },
  }],
});
const fonts = [
  ["Fraunces", "normal", "fraunces"], ["Fraunces", "italic", "fraunces"], ["Inter", "normal", "inter"],
].map(([name, style, slug]) => [name, style, readFileSync(resolve(root, "node_modules/@fontsource-variable",
  slug, "files", slug + "-latin-wght-" + style + ".woff2")).toString("base64")]);
const { output } = Array.isArray(bundle) ? bundle[0] : bundle;
const source = output.find(x => x.type === "chunk" && x.isEntry);
assert(source);
const browser = await chromium.launch({ executablePath: process.env.CHROME_BIN,
  args: ["--mute-audio", "--renderer-process-limit=1", "--num-raster-threads=2",
    ...(process.platform === "darwin" ? ["--use-angle=metal"] : [])] });
try {
  const page = await browser.newPage();
  await page.addScriptTag({ content: source.code });
  await page.evaluate(async resources => {
    for (const [family, style, data] of resources) {
      const font = new FontFace(family, "url(data:font/woff2;base64," + data + ")", { style, weight: "100 900" });
      document.fonts.add(await font.load());
    }
  }, fonts);
  mkdirSync(out);
  for (const [name, height] of [["opengraph", 630], ["twitter", 600]]) {
    const b64 = await page.evaluate(draw, { height, pose, pressure, t });
    const png = Buffer.from(b64, "base64");
    assert(png.length > 50000 && png.readUInt32BE(16) === 1200 && png.readUInt32BE(20) === height);
    writeFileSync(resolve(out, name + "-image.png"), png, { flag: "wx" });
    console.log(name, png.length, "bytes", hash, "frame", frame);
  }
} finally { await browser.close(); }

function draw({ height, pose, pressure, t }) {
  const { T, Bassoon, Reed, Finishes, punchyAgx, system } = window.art;
  punchyAgx();
  const matte = new T.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  matte.setSize(3600, height * 3);
  matte.toneMapping = T.AgXToneMapping;
  matte.toneMappingExposure = 1.26;
  matte.shadowMap.enabled = true;
  matte.shadowMap.type = T.PCFShadowMap;
  const scene = new T.Scene(), studio = new T.Scene();
  studio.background = new T.Color(0x070b12);
  function softbox(x, y, z, w, h, color, strength) {
    const box = new T.Mesh(new T.PlaneGeometry(w, h),
      new T.MeshBasicMaterial({ color: new T.Color(color).multiplyScalar(strength), side: T.DoubleSide }));
    box.position.set(x, y, z); box.lookAt(0, 0, 0);
    studio.add(box);
  }
  softbox(-6, 1, 4.7, 2.4, 16, 0xfff1dc, 6.7);
  softbox(7, 0, -2, 2.6, 15, 0x8af6ff, 5);
  softbox(3, 0, 6, 1.4, 12, 0xffd598, 4.4);
  softbox(-4, 0, -3.8, 1, 16, 0xffb151, 8);
  softbox(0, 7.3, 0, 8, 6, 0xfff7da, 4.2);
  softbox(0, -7, 0, 9, 8, 0x4f4e63, 0.95);
  const pm = new T.PMREMGenerator(matte), sky = pm.fromScene(studio);
  scene.environment = sky.texture;
  const finish = new Finishes(), horn = new Bassoon(finish), reed = new Reed(finish);
  const body = new Float32Array(pose);
  horn.update(body); reed.update({ body, version: "maple" });
  const model = new T.Group();
  model.add(horn.group, reed.group);
  model.position.set(-37, -1048, 0);
  scene.add(model);
  const lamp = (color, power, x, y, z) => {
    const source = new T.DirectionalLight(color, power);
    source.position.set(x, y, z); scene.add(source);
    return source;
  };
  const key = lamp(0xffead0, 2.93, -800, 900, 1100);
  key.castShadow = true;
  Object.assign(key.shadow.camera, { top: 570, left: -570, right: 570, bottom: -570, near: 10, far: 2800 });
  key.shadow.camera.updateProjectionMatrix();
  key.shadow.normalBias = 0.22;
  key.shadow.mapSize.set(2048, 2048);
  lamp(0xffb155, 4.2, -620, 260, -915);
  lamp(0x7af2f9, 2.5, 920, -50, 155);
  const camera = new T.PerspectiveCamera(22, 1200 / height, 10, 5200);
  camera.position.set(126, 980, 755);
  camera.lookAt(0, 0, 0);
  camera.rotateZ(0.726);
  camera.setViewOffset(1200, height, -295, 0, 1200, height);
  matte.render(scene, camera);

  const paper = document.createElement("canvas");
  paper.width = 2400; paper.height = height * 2;
  const c = paper.getContext("2d");
  c.imageSmoothingQuality = "high";
  c.scale(2, 2);
  const ivory = "#fff3d8", honey = "#ffca79";
  c.fillStyle = "#08101c"; c.fillRect(0, 0, 1200, height);
  function glow(x, y, r, color) {
    const g = c.createRadialGradient(x, y, 0, x, y, r);
    g.addColorStop(0, color); g.addColorStop(1, color.slice(0, 7) + "00");
    c.fillStyle = g; c.fillRect(x - r, y - r, r * 2, r * 2);
  }
  glow(751, 156, 429, "#b34820");
  glow(985, 143, 284, "#ffb54a");
  glow(1014, height - 134, 458, "#029c9e");
  glow(355, height + 15, 395, "#06404b");
  const peak = Math.max(...pressure.flat().map(Math.abs));
  pressure.forEach((samples, i) => {
    const g = c.createLinearGradient(430, 0, 1200, 0);
    g.addColorStop(0, "#fff6c700"); g.addColorStop(0.23, "#ffd578dd");
    g.addColorStop(0.63, "#ffc86e"); g.addColorStop(0.85, "#77f9eedd"); g.addColorStop(1, "#37e9d9ad");
    c.lineWidth = i === 12 ? 2.1 : 1.09; c.strokeStyle = g; c.beginPath();
    const y = j => height * 0.52 + (i - 12) * 17 + 245 * samples[37 - j] / peak;
    const x = j => 419 + j * 21.9;
    c.moveTo(x(0), y(0));
    for (let j = 1; j + 1 < samples.length; j++) {
      c.quadraticCurveTo(x(j), y(j), x(j + 0.5), (y(j) + y(j + 1)) * 0.5);
    }
    c.stroke();
  });
  let seed = 292;
  const random = () => (seed = Math.imul(seed, 1664525) + 1013904223 >>> 0) / 4294967296;
  for (let i = 0; i < 510; i++) {
    c.fillStyle = "rgba(255,221,143," + random() ** 2 * 0.9 + ")";
    c.beginPath(); c.arc(470 + random() * 730, random() * height, 0.3 + random() ** 4 * 1.45, 0, Math.PI * 2); c.fill();
  }
  const veil = c.createLinearGradient(90, 190, 653, 240);
  veil.addColorStop(0, "#0a0b1a"); veil.addColorStop(0.66, "#0a111be2"); veil.addColorStop(1, "#0a141a00");
  c.fillStyle = veil; c.fillRect(0, 0, 1200, height);
  glow(140, height + 15, 462, "#07525585");
  c.save();
  c.shadowColor = "#160409cd"; c.shadowBlur = 48; c.shadowOffsetY = 30;
  c.drawImage(matte.domElement, 0, 0, 1200, height);
  c.restore();
  // A glint on the bocal and one on the silver bell ferrule.
  for (const [s, size] of [[274, 24], [2283, 13]]) {
    const { center, r } = window.art.station(s);
    const p = model.localToWorld(center.add(new T.Vector3(-0.7, 0, 0.7).multiplyScalar(r))).project(camera);
    const x = (1 + p.x) * 600, y = (1 - p.y) * height / 2;
    glow(x, y, size * 1.95, "#ffd57a76");
    c.save();
    c.translate(x, y);
    c.rotate(0.15);
    c.fillStyle = "#fffad9";
    for (let i = 0; i < 4; i++) {
      c.beginPath(); c.moveTo(-1.7, 0); c.lineTo(0, -size); c.lineTo(1.7, 0); c.fill();
      c.rotate(Math.PI / 2);
    }
    c.restore();
  }
  c.save();
  c.translate(62, (height - 600) / 2);
  c.lineWidth = 2.7; c.strokeStyle = honey;
  c.stroke(new Path2D("M0 64H46 M1 65C8 41 16 41 23 64S39 86 45 63 M1 63C8 86 16 86 23 64S39 41 45 65"));
  c.fillStyle = ivory; c.font = "560 29px Inter"; c.letterSpacing = "-1px"; c.fillText("FrankenSim", 58, 74);
  c.fillStyle = "#7ce3d8"; c.font = "610 23px Inter"; c.letterSpacing = "3.1px"; c.fillText("W. A. MOZART  ·  K. 292", 0, 163);
  c.font = "605 128px Fraunces"; c.letterSpacing = "-7px"; c.fillStyle = ivory;
  c.fillText("Bassoon", -9, 289);
  c.fillStyle = honey; c.fillText(".", c.measureText("Bassoon").width - 8, 289);
  c.font = "italic 510 59px Fraunces"; c.letterSpacing = "-1.9px"; c.fillText("Sonata in B-flat", -2, 370);
  c.translate(0, 388); c.scale(1.43, 1.43); c.letterSpacing = "0px";
  system(c, 317, 0, t * 1000, true);
  c.restore();
  const card = document.createElement("canvas");
  card.width = 1200; card.height = height;
  const ink = card.getContext("2d");
  ink.imageSmoothingQuality = "high"; ink.drawImage(paper, 0, 0, 1200, height);
  const raster = ink.getImageData(0, 0, 1200, height);
  for (let i = 0; i < raster.data.length; i += 4) {
    const v = (random() - 0.5) * 7;
    for (let j = 0; j < 3; j++) raster.data[i + j] += v;
  }
  ink.putImageData(raster, 0, 0);
  sky.dispose(); pm.dispose(); matte.dispose();
  return card.toDataURL().split(",")[1];
}
