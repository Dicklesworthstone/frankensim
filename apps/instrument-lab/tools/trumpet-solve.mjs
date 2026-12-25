// node tools/trumpet-solve.mjs ENGINE.wasm DEVICE.txt ORDERS.f64 FILM.json OUT [linear] [seconds=S]
//
// A whole piece from FrankenSim's compiled engine (crates/fs-valve-column-live): the body follows the orders of
// tools/trumpet_player.py, the lips and the tube follow the body. OUT must be new or empty. It receives what
// tools/trumpet-pack.py reads:
//   frames.f32  the engine's nine probes at every frame
//   film.f32    the pressure at the places FILM.json lists ([duct, mm along it]), every `every` frames
//   bell.f32    how far each shape of the wall moves the rim, um, at every frame
//   rows.f64    the controls as the body delivered them, one row a millisecond
//   body.f32    lungs, mouth and the fingers from the index on, one row every four milliseconds, named in body.json
// `linear` solves the same piece in air whose pressures all travel at one speed.
import { mkdirSync, openSync, readdirSync, readFileSync, closeSync, writeFileSync, writeSync } from "node:fs";

const RATE = 48000, MS = RATE / 1000, ORDER = 13, PROBES = 9, DRIVES = 11, STORED = 4;
const TRUNK = [["left lung", "mL"], ["right lung", "mL"], ["recoil", "Pa"], ["muscle", "Pa"], ["diaphragm", "mm"], ["out", "mL/s"], ["in", "mL/s"],
  ["jaw", "rad"], ["blade gap", "mm"], ["blade", "N"], ["corners", "mm2"]];
const DIGIT = [["pad", "mm"], ["piston", "mm"], ["press", "N"], ["flexor", "N"], ["extensor", "N"], ["curl", "rad"]];
const COLUMNS = [...TRUNK, ...[1, 2, 3].flatMap(k => DIGIT.map(([name, unit]) => [`${name} ${k}`, unit]))];

const [wasm, card, orders, film, out, ...more] = process.argv.slice(2);
if (!out) throw Error("trumpet-solve.mjs ENGINE.wasm DEVICE.txt ORDERS.f64 FILM.json OUT [linear] [seconds=S]");
mkdirSync(out, { recursive: true });
if (readdirSync(out).length) throw Error(`${out} is not empty`);

const { instance: { exports: x } } = await WebAssembly.instantiate(readFileSync(wasm), {});
/** `n` numbers of the engine from an address, which is asked for first: asking may move the engine's memory. */
const held = (Kind, at, n) => new Kind(x.memory.buffer, at, n);
// Two records of a card choose between ways of stepping that only the study's solver has. The engine refuses them, so they stay out.
const text = readFileSync(card, "utf8").replace(/^(?:boundary|flapstep) .*\n/gm, ""), bytes = new TextEncoder().encode(text);
held(Uint8Array, x.text(bytes.length), bytes.length).set(bytes);
const wrong = x.build(more.includes("linear") ? 1 : 0);
if (wrong) throw Error(new TextDecoder().decode(held(Uint8Array, x.text(wrong), wrong)));

const raw = readFileSync(orders), all = new Float64Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
if (all.length % ORDER) throw Error("the orders are not rows of 13 numbers");
const limit = +(more.find(w => w.startsWith("seconds="))?.slice(8) ?? Infinity) * RATE;
function run(rows) {
  held(Float64Array, x.rows(rows.length), rows.length).set(rows);
  const frames = x.run(1);
  if (!frames) throw Error("the engine refused an order");
  return frames;
}

// The body takes up its posture, and the network is there to be asked for its places.
run(all.subarray(0, ORDER));
const list = JSON.parse(readFileSync(film, "utf8")), ducts = {}, loops = [];
let chain = [], open;
for (const line of text.split("\n")) {
  const w = line.split("#")[0].trim().split(/\s+/);
  if (w[0] === "duct") open = ducts[w[1]] = [];
  else if (w[0] === "at") open.push(1000 * w[1]);
  else if (w[0] === "chain") chain = w.slice(1);
  else if (w[0] === "divert") loops.push(w[1]);
}
const count = held(Float64Array, x.places(), 1)[0], span = held(Float64Array, x.places(), 1 + 2 * count).slice(1);
// The engine builds the lungs, the airway, the pocket behind the flaps, the chain, then each loop with its piston's passages behind it.
const first = 3 + chain.length, each = (count - first) / loops.length;
if (!Number.isInteger(each)) throw Error(`${count} ducts for ${chain.length} in the chain and ${loops.length} loops`);
let off = 0;
const nodes = Uint32Array.from(list.places, ([part, mm]) => {
  const where = part === "chain" ? chain.map((name, i) => [3 + i, name]) : [part === "tract" ? [1, part] : [first + each * loops.indexOf(part), part]];
  let best = [0, Infinity];
  for (const [i, name] of where) {
    const a = ducts[name][0], b = ducts[name].at(-1), cells = span[2 * i + 1] - span[2 * i] - 1;
    const k = Math.max(0, Math.min(cells, Math.round(cells * (mm - a) / (b - a)))), miss = Math.abs(a + (b - a) * k / cells - mm);
    if (miss < best[1]) best = [span[2 * i] + k, miss];
  }
  off = Math.max(off, best[1]);
  return best[0];
});
x.reset();
held(Uint32Array, x.watch(nodes.length, 1), nodes.length).set(nodes);

const walls = (text.match(/^wall /gm) ?? []).length, wide = nodes.length + walls;
const file = Object.fromEntries(["frames.f32", "film.f32", "bell.f32", "rows.f64", "body.f32"].map(name => [name, openSync(`${out}/${name}`, "wx")]));
const store = (name, a) => writeSync(file[name], Buffer.from(a.buffer, a.byteOffset, a.byteLength));
const began = performance.now();
let frame = 0;
for (let at = 0; at < all.length && frame < limit; at += ORDER) {
  const n = run(all.subarray(at, at + ORDER));
  store("frames.f32", held(Float32Array, x.frames(), n * PROBES).slice());
  const seen = held(Float32Array, x.seen(), n * wide).slice(), bell = new Float32Array(n * walls);
  for (let i = 0; i < n; i++) {
    bell.set(seen.subarray(i * wide + nodes.length, (i + 1) * wide), i * walls);
    if ((frame + i) % list.every === 0) store("film.f32", seen.subarray(i * wide, i * wide + nodes.length));
  }
  store("bell.f32", bell);
  frame += n;
  if (frame % MS) continue;
  store("rows.f64", Float64Array.of(MS, ...held(Float32Array, x.drive(), DRIVES)));
  if ((frame / MS - 1) % STORED) continue;
  // The engine counts the pistons as the air meets them, from the third valve.
  const now = [...held(Float32Array, x.body(), COLUMNS.length)], finger = k => now.slice(TRUNK.length + k * DIGIT.length, TRUNK.length + (k + 1) * DIGIT.length);
  store("body.f32", Float32Array.from([...now.slice(0, TRUNK.length), ...[2, 1, 0].flatMap(finger)]));
}
for (const f of Object.values(file)) closeSync(f);
writeFileSync(`${out}/film.json`, JSON.stringify(list), { flag: "wx" });
writeFileSync(`${out}/body.json`, JSON.stringify({ step: STORED / 1000, columns: COLUMNS }), { flag: "wx" });
console.log(`${(frame / RATE).toFixed(2)} s in ${((performance.now() - began) / 1000).toFixed(1)} s, ${nodes.length} places within ${off.toFixed(2)} mm, ${walls} shapes of the wall`);
