// A standalone embed. The output directory must be new. With --site it is the
// whole of frankensim.org/oboe/ instead, with share cards and headers, for
// cloudflare/oboe.jsonc.
import { build } from "vite";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import { copyFileSync, existsSync, linkSync, mkdirSync, readdirSync, readFileSync, symlinkSync, writeFileSync } from "node:fs";
import { gunzipSync, gzipSync } from "node:zlib";
import { createHash } from "node:crypto";
import assert from "node:assert/strict";
import { shareTags } from "../cloudflare/studios.mjs";
import { build as buildCards } from "./studios-build.mjs";
import { flac16 } from "./flac.mjs";
const site = process.argv.includes("--site"), args = process.argv.slice(2).filter((x) => x !== "--site");
const root = fileURLToPath(new URL("../", import.meta.url));
const pages = resolve(args[0], "pages"),
  outDir = resolve(args[1], site ? "oboe" : "");
const data = JSON.parse(readFileSync(resolve(pages, "index.json"), "utf8"));
assert(data.rate === 48000 && data.step === 4 && data.fs.join() === "20,20,20,20,1.5,1.5" && data.takes.length === 2);
assert.deepEqual(data.rooms, ["stand", "recital", "club", "direct", "left", "right"]);
assert(data.format === 2 && data.studies.length === 2);
assert.deepEqual(data.takes.map((t) => t.gas), ["breath", "dry"]);
const sources = new Map();
const extra = args.slice(2);
assert([0, 2, 3, 4].includes(extra.length), "Supply both metal cuts or neither, then optionally Cantabile and Soaked reed");
for (const [i, path] of extra.slice(0, 2).entries()) {
  const dir = resolve(path, "pages");
  const metal = JSON.parse(readFileSync(resolve(dir, "index.json")));
  assert.equal(metal.takes.length, 1);
  const take = metal.takes[0];
  assert.equal(take.gas, ["gold", "foil"][i]);
  assert.equal(take.commands, data.takes[0].commands);
  for (const field of ["format", "seconds", "rate", "fs", "rooms", "step", "geometry", "notes", "dances", "controls", "score"]) {
    assert.deepEqual(metal[field], data[field], "Mismatched " + field);
  }
  data.takes.push(take);
  sources.set(take, dir);
}
if (extra[2]) {
  // The alternate player uses the same warm instrument and score clock.
  // Its gestures must never enter the identical-input metal comparison.
  const dir = resolve(extra[2], "pages");
  const line = JSON.parse(readFileSync(resolve(dir, "index.json")));
  for (const field of ["format", "seconds", "rate", "fs", "rooms", "step", "geometry", "notes", "dances", "score"])
    assert.deepEqual(line[field], data[field], "Mismatched player " + field);
  assert.equal(line.takes.length, 1);
  const take = line.takes[0];
  assert.equal(take.gas, "breath");
  assert.notEqual(take.commands, data.takes[0].commands);
  assert.notEqual(line.controls, data.controls);
  take.player = "cantabile";
  data.takes.push(take);
  sources.set(take, dir);
}
let phrasedNotes;
if (extra[3]) {
  const dir = resolve(extra[3], "pages");
  const trial = JSON.parse(readFileSync(resolve(dir, "index.json")));
  // The original soaked player redistributes one breath. The phrased
  // player may take the four dances at a pace of its own.
  const phrased = trial.reading === "phrased";
  for (const field of ["format", "rate", "fs", "rooms", "step", "score", ...(phrased ? [] : ["seconds", "dances"])])
    assert.deepEqual(trial[field], data[field], "Mismatched reed study " + field);
  assert.deepEqual(trial.dances.map(d => d[0]), data.dances.map(d => d[0]));
  assert(Number.isSafeInteger(trial.seconds) && trial.dances[0][1] === 0);
  assert.equal(trial.notes.length, data.notes.length);
  const timing = [];
  const substitutions = [];
  trial.notes.forEach((n, i) => {
    const original = data.notes[i];
    assert.deepEqual(n.slice(3, 5), original.slice(3, 5));
    if (phrased && n[2] !== original[2]) substitutions.push([i, n[2]]);
    else assert.equal(n[2], original[2], "Unexpected pitch change at " + i);
    assert.equal(typeof n[5], "boolean");
    if (phrased) {
      const previous = trial.notes[i - 1];
      assert(Number.isSafeInteger(n[0]) && Number.isSafeInteger(n[1]) && n[1] > 0);
      // A dance starts after the one before it has ended and before its first note.
      const opening = trial.dances[n[4] - 1][1];
      if (previous?.[4] !== n[4]) assert(opening <= n[0] && opening >= (previous ? previous[0] + previous[1] : 0));
      assert(n[0] + n[1] <= trial.seconds * data.rate);
      const gap = n[0] - (previous ? previous[0] + previous[1] : 0);
      assert(gap === 0 || (gap >= 6000 && !n[5]), "Overlap or incomplete breath at note " + i);
      if (n[0] !== original[0] || n[1] !== original[1]) timing.push([i, n[0], n[1]]);
      return;
    }
    if (n[0] !== original[0] || n[1] !== original[1]) {
      assert(n[4] === 2 && n[3] === 53, "Unexpected change to the performance clock");
      assert.equal(n[0], original[0] + timing.length * 960);
      assert.equal(n[1], original[1] + 960);
      assert.equal(n[0] + n[1], trial.notes[i + 1][0]);
      timing.push([i, n[0], n[1]]);
    }
  });
  if (!phrased) assert(timing.length === 0 || timing.length === 12);
  assert.deepEqual(trial.geometry.holes, data.geometry.holes);
  // The reeds differ above the socket. From there down it is the same oboe.
  const below = (bore) => bore.slice(bore.findIndex(([x]) => x > 0.0719));
  assert(trial.geometry.bore.length > data.geometry.bore.length);
  assert.deepEqual(below(trial.geometry.bore), below(data.geometry.bore));
  assert.equal(trial.takes.length, 1);
  const [take] = trial.takes;
  assert(["soaked", "scraped"].includes(take.gas));
  take.reed = take.gas;
  take.gas = "soaked"; // both are wet cane, and the page has one place for it
  if (phrased) {
    take.player = trial.reading;
    phrasedNotes = trial.notes;
    // Three bass answers, the high G sharp and the F/G exchange in the echo.
    const at = (dance, bar, ordinal) =>
      data.notes.findIndex(n => n[4] === dance && n[3] === bar) + ordinal - 1;
    const bass = [[at(2, 14, 12), 64], [at(2, 15, 8), 62], [at(4, 50, 4), 60]];
    const upper = at(2, 15, 5);
    const echo = [[at(4, 10, 2), 79], [at(4, 10, 8), 77]];
    assert.deepEqual(bass.map(([i]) => data.notes[i][2]), [76, 74, 72]);
    assert.deepEqual(echo.map(([i]) => data.notes[i][2]), [77, 79]);
    assert.equal(data.notes[upper][2], 68);
    assert.deepEqual(substitutions, [bass[0], [upper, 80], bass[1], ...echo, bass[2]]);
    take.substitutions = substitutions;
  }
  take.bore = trial.geometry.bore;
  take.joined = trial.notes.map((n) => n[5]);
  if (timing.length) take.timing = timing;
  if (trial.seconds !== data.seconds || JSON.stringify(trial.dances) !== JSON.stringify(data.dances)) {
    take.seconds = trial.seconds;
    take.dances = trial.dances;
  }
  data.takes.push(take);
  sources.set(take, dir);
}
mkdirSync(resolve(args[1]));
const card = site ? buildCards(resolve(args[1]), ["oboe"]).oboe : undefined;
assert(!site || card?.live, "Missing the oboe's share images or words");
const digest = (bytes) => createHash("sha256").update(bytes).digest("hex");
const stored = new Set();
// Rebuilding the studio around the same performances should not duplicate
// gigabytes of immutable pages. Only link byte-identical content. An
// explicitly linked cross-volume studio depends on its immutable source.
const reuse = process.env.OBOE_REUSE;
function save(bytes) {
  const hash = digest(bytes);
  if (!stored.has(hash)) {
    const dest = resolve(outDir, hash + ".bin");
    const prev = reuse && resolve(reuse, hash + ".bin");
    if (prev && existsSync(prev)) {
      assert(readFileSync(prev).equals(bytes), "Damaged prior page " + hash);
      if (process.env.OBOE_REUSE_LINKS === "1") symlinkSync(prev, dest);
      else linkSync(prev, dest);
    } else writeFileSync(dest, bytes, { flag: "wx" });
    stored.add(hash);
  }
  return hash;
}
// Deliver the measurements plus just the selected seat. The native take keeps
// every float the solver wrote. What a visitor downloads is a third of that.
const mic = 48000 * 4;
const stride = mic * 6 + (4 * 253 * 132 + 3000 + 4 * 289) * 4;
// The receiver's pressure as 16-bit FLAC, full scale at the seat's data.fs.
function recording(raw, seconds, row, seat, channels) {
  const pcm = new Int16Array(seconds * data.rate * channels);
  for (let s = 0; s < seconds; s++) for (let ch = 0; ch < channels; ch++) {
    const from = s * row + (seat + ch) * mic, to = s * data.rate * channels + ch;
    for (let i = 0; i < data.rate; i++) {
      const x = Math.round(raw.readFloatLE(from + 4 * i) / data.fs[seat + ch] * 32768);
      pcm[to + channels * i] = Math.max(-32768, Math.min(32767, x));
    }
  }
  return save(flac16(pcm, channels, data.rate));
}
// Everything the page draws. Each column of a page is stored in 16-bit steps
// of its own largest value. A reading that is not zero never becomes zero, and
// none but the largest gets the last step, so "no force" and "fully open" stay
// exact. The steps are differences in time, those of the 64 taps along the bore
// also against their neighbour, low bytes before high bytes. The power ledger
// and the jet spectra keep their floats, in byte planes.
function measurements(raw, seconds, row, contacts) {
  const values = new Float32Array(raw.buffer, raw.byteOffset, raw.length / 4);
  const rows = seconds * 4 * 253, columns = 132 + contacts, count = rows * columns;
  const largest = new Float32Array(columns), steps = Buffer.allocUnsafe(2 * count);
  let near = new Int16Array(rows), here = new Int16Array(rows), j = 0;
  for (let c = 0; c < columns; c++) {
    const at = (r) => (Math.floor(r / 1012) * row + (c < 132 ? mic * 6 : stride)) / 4 +
      (r % 1012) * (c < 132 ? 132 : contacts) + (c < 132 ? c : c - 132);
    for (let r = 0; r < rows; r++) {
      const x = values[at(r)];
      assert(Number.isFinite(x), "Reading " + c + " is not finite");
      largest[c] = Math.max(largest[c], Math.abs(x));
    }
    let before = 0;
    for (let r = 0; r < rows; r++) {
      const x = values[at(r)], size = Math.abs(x);
      const k = size === largest[c] ? 32767 : Math.min(32766, Math.max(1, Math.round(size / largest[c] * 32767)));
      here[r] = size ? Math.sign(x) * k : 0;
      const step = c > 51 && c < 115 ? here[r] - near[r] : here[r];
      const change = (step - before) << 16 >> 16, folded = (change << 1) ^ (change >> 31);
      before = step;
      steps[j] = folded;
      steps[count + j++] = folded >> 8;
    }
    [near, here] = [here, near];
  }
  const start = mic * 6 + 4 * 4 * 253 * 132;
  for (let s = 0; s < seconds; s++)
    assert(values.subarray((s * row + start) / 4, (s * row + stride) / 4).every(Number.isFinite), "A ledger entry is not finite");
  return save(gzipSync(Buffer.concat([Buffer.from(largest.buffer), steps,
    planes(raw, seconds, start, stride - start, row)])));
}
// Preserve all three warm cuts together in a small, optional comparison
// for each page. Each record holds the 240 signed gaps, mean jet flow,
// and six receiver RMS levels over the same 20 ms.
const cuts = [data.takes[0], data.takes[2], data.takes[3]];
data.movingWall = !!data.takes[0].wall;
for (const take of data.takes.slice(0,4))
  assert.equal(!!take.wall, data.movingWall, "Material studies must use the same wall law");
const microscope = existsSync(resolve(pages, "../breath.dbr.tip"));
function tip(dir, gas, raw) {
  const trace = readFileSync(resolve(dir, "..", gas + ".dbr.tip"));
  const columns = [2, 116, 117, 119, 3, 123, 120, 121, 1];
  assert.equal(trace.length, 5760 * columns.length * 4);
  // Verify all 240 overlapping instants, including force and pressure,
  // before offering the denser observations alongside the full take.
  for (let i = 0; i < 240; i++) {
    const offset = mic * 6 + 4 * 132 * (2 * 253 + 6 + i);
    columns.forEach((field, j) => assert.equal(
      trace.readFloatLE(4 * (i * 24 * columns.length + j)),
      raw.readFloatLE(offset + 4 * field),
      "Mismatched native step in " + gas + " at row " + i + ", field " + field,
    ));
  }
  return save(gzipSync(trace));
}
const comparisons = [];
function compare(raw, seconds, index, cut, motion) {
  const record = motion ? 311 : 247;
  const result = comparisons[index] ??= new Float32Array(3 * seconds * 4 * record);
  for (let q = 0; q < seconds * 4; q++) {
    const dest = (3 * q + cut) * record;
    const offset = Math.floor(q / 4) * stride;
    const first = offset + 6 * mic + (253 * (q % 4) + 6) * 132 * 4;
    let sum = 0;
    for (let i = 0; i < 240; i++) {
      const row = first + 4 * 132 * i;
      result[dest + i] = raw.readFloatLE(row + 8);
      sum += raw.readFloatLE(row + 12);
    }
    result[dest + 240] = sum / 240;
    if (motion) {
      const firstTap = (index * data.step * 4 + q) * 64;
      result.set(motion.subarray(firstTap, firstTap + 64), dest + 247);
    }
    for (let channel = 0; channel < 6; channel++) {
      let square = 0;
      const at = offset + channel * mic + 4 * (4800 + 12000 * (q % 4));
      for (let i = 0; i < 960; i++) square += raw.readFloatLE(at + i * 4) ** 2;
      result[dest + 241 + channel] = Math.sqrt(square / 960);
    }
  }
}
// Byte planes put like exponents together without changing any number.
function planes(raw, seconds, start, size, row) {
  const count = seconds * size / 4;
  const out = Buffer.allocUnsafe(count * 4);
  let j = 0;
  for (let s = 0; s < seconds; s++) {
    const offset = s * row + start;
    for (let k = offset; k < offset + size; k += 4, j++) {
      out[j] = raw[k];
      out[count + j] = raw[k + 1];
      out[2 * count + j] = raw[k + 2];
      out[3 * count + j] = raw[k + 3];
    }
  }
  assert.equal(j, count);
  return out;
}
// A longer tongue contact can straddle either edge of the 20 ms
// microscope. Keep the observed part of that stroke. A null endpoint
// means the corresponding transition was outside this window.
function contactWindows(raw, seconds, start, row, words, strokes) {
  for (let q = 0; q < 4 * seconds; q++) {
    const pose = Math.floor(q / 4) * row + stride + 4 * ((253 * (q % 4) + 6) * words + 45);
    const load = i => raw.readFloatLE(pose + 4 * i * words);
    const quarter = start * 4 + q;
    if (strokes.has(quarter)) continue;
    let touch = null, peak = -1;
    for (let i = 0; i < 240; i++) {
      const force = load(i);
      if (force > 0) {
        if (peak < 0 && i > 0) touch = i;
        if (peak < 0 || force > load(peak)) peak = i;
      } else if (peak >= 0) {
        strokes.set(quarter, [quarter, touch, peak, i]);
        break;
      }
    }
    if (touch !== null && !strokes.has(quarter))
      strokes.set(quarter, [quarter, touch, peak, null]);
  }
}
// A bookmark on the page follows one key through a 20 ms window. Which change
// of note falls inside a window depends on the player's pace, so look for it in
// the take: the window of that dance in which the pad travels farthest.
function keyMoments(raw, seconds, start, row, take, notes, found) {
  for (const [name, hole, dance, sign] of [["opening", 6, 2, 1], ["closing", 3, 4, -1]]) {
    for (let q = 0; q < 4 * seconds; q++) {
      const first = Math.floor(q / 4) * row + 6 * mic + 4 * (132 * (253 * (q % 4) + 6) + 4 + hole);
      const lift = j => raw.readFloatLE(first + 4 * 132 * j);
      const travel = sign * (lift(239) - lift(0));
      if (travel < 0.5 || travel <= (found[name] ?? 0)) continue;
      let half = 0;
      while (sign * (lift(half) - 0.5) < 0) half++;
      const at = (start + q / 4 + 0.1) * data.rate, when = at + 4 * half;
      // The change of note that this key belongs to starts within 30 ms.
      const i = notes.findIndex((n, k) => k && n[4] === dance && notes[k - 1][4] === dance &&
        Math.abs(n[0] - when) < 1440);
      if (i < 0) continue;
      found[name] = travel;
      (take.cues ??= {})[name] = { at, from: notes[i - 1][2], to: notes[i][2] };
    }
  }
}
// Two performances can share a score and still use different venting
// and articulation. Only teach gestures present in this command archive.
function lessonCues(notes, take) {
  const note = (dance, bar, pitch) =>
    notes.find(n => n[4] === dance && n[3] === bar && n[2] === pitch);
  const high = note(1, 47, 93), sharp = note(3, 1, 68)?.[0], low = note(2, 35, 64)?.[0];
  const tick = data.rate / 60, ms = data.rate / 1000;
  const cues = {};
  take.cues = cues;
  const turn = note(3, 36, 76), strokes = [], key = 1 << 15;
  // Two G sharps an octave apart in the Corrente, fingered alike but for one
  // vent. Stop each halfway to the next stroke, before a finger moves again.
  const pair = [note(2, 15, 80), note(2, 15, 68)].map(n => ({ n, pads: 0, end: 0 }));
  let onset, release, vents, interrupted = false;
  return (at, mask, tongue, shaded) => {
    for (const g of pair) {
      if (!g.n || g.end || at < g.n[0]) continue;
      if (tongue > 0 || at >= g.n[0] + g.n[1]) g.end = at;
      else g.pads ||= mask;
    }
    if (!cues.sharps && pair.every(g => g.end)) {
      const [high, low] = pair, vent = high.pads ^ low.pads;
      if (vent > 0 && !(vent & (vent - 1)) && !(low.pads & vent)) {
        cues.sharps = pair.map(g => Math.round((g.n[0] + g.end) / 2));
        cues.sharpVent = Math.log2(vent);
      }
    }
    // Stop halfway through each of the first three fingerings. Only
    // offer the comparison if just hole 16 opens and closes again.
    if (turn && at >= turn[0] && at < turn[0] + turn[1] && !interrupted && strokes.length < 4) {
      interrupted = tongue > 0 || shaded === 15;
      if (!interrupted && mask !== strokes.at(-1)?.mask) strokes.push({ at, mask });
      if (strokes.length === 4) {
        const [a, b, c] = strokes;
        const settled = strokes.slice(1).every((x, i) => x.at - strokes[i].at >= 6 * tick);
        if (settled && !(a.mask & key) && (a.mask ^ b.mask) === key && a.mask === c.mask)
          cues.trill = [a, b, c].map((x, i) => Math.round((x.at + strokes[i + 1].at) / (2 * tick)) * tick);
      }
    }
    const open = mask & 6; // Bits 1 and 2 are holes 2 and 3.
    if (tongue > 0) onset ??= at;
    else if (onset !== undefined) {
      // The reed needs a moment to speak, so the tongue leaves it before the
      // note begins: by up to 65 ms on the slowest key (slow_ms in the card). The octave
      // of a low key speaks first, and there it may leave up to 11 ms after the beat (lead_ms).
      const stroke = at - onset, starts = (time) => at - time <= 12 * ms && time - at <= 70 * ms;
      // The last high A speaks slowest of all and is tongued up to 161 ms before its beat.
      if (high && open === 6 && onset <= high[0] && high[0] - at <= 170 * ms) release = at;
      // The muscular player starts moving the tongue before contact. Its
      // command can straddle a field sample even if the contact misses it.
      if (starts(sharp) && stroke <= 80 * ms && (take.contacts || at < Math.ceil(onset / tick) * tick)) {
        cues.sharpTouch = Math.round((onset + at) / 2);
        cues.sharpMs = Math.round(stroke / ms);
      }
      // The page shows 200 ms: the approach, the seal and the release.
      if (starts(low) && stroke >= 100 * ms && stroke <= 140 * ms) cues.windReturn = at - 55 * ms;
      onset = undefined;
    }
    // Last field tick strictly before the closing command, including
    // the case where a command lands exactly on a field sample.
    const before = (Math.ceil(at / tick) - 1) * tick;
    if (high && release !== undefined && vents === 6 && open === 4 && !tongue &&
        before >= release && before + 7 * tick < high[0] + high[1])
      cues.ventBefore ??= before;
    vents = open;
  };
}

// Keep the native text archive authoritative. Send Player exact columns
// instead of making it split and parse 100,000 rows on the audio clock.
const players = new Map();
function player(dir, take, seconds) {
  const hash = take.commands;
  const archive = readFileSync(resolve(dir, hash + ".bin"));
  assert.equal(digest(archive), hash);
  const prior = players.get(hash);
  if (prior) {
    assert.equal(seconds, prior.seconds);
    if (take.player !== "phrased") return prior.packed;
  }
  const cue = take.player === "phrased" ? lessonCues(phrasedNotes, take) : undefined;
  const rows = gunzipSync(archive).toString().trimEnd().split("\n");
  const scale = [1, 1, 1, 1e9, 1e5, 1e5, 1, 1e5];
  const words = Buffer.alloc(rows.length * 32);
  let frames = 0;
  rows.forEach((line, i) => {
    // What follows "mouth" is an open mouth. The page shows it on the solved body.
    const row = line.split(" mouth")[0].split(" ").map(Number);
    assert(row.length === 6 || row.length === 8);
    assert(row[0] > 0 && (row.length === 6 || (row[6] >= 0 && row[6] < 23)));
    cue?.(frames, row[1], row[4], row[6]);
    frames += row[0];
    // Encode an absent shaded hole as zero. The solver numbers from zero.
    if (row.length === 8) row[6]++;
    row.forEach((x, j) => {
      const word = Math.round(x * scale[j]);
      assert(Number.isFinite(x) && word / scale[j] === x, "Gesture cannot be stored exactly");
      const at = 4 * (j * rows.length + i);
      if (j === 2) words.writeInt32LE(word, at);
      else words.writeUInt32LE(word, at);
    });
  });
  assert.equal(frames, seconds * data.rate);
  const packed = save(gzipSync(planes(words, 1, 0, words.length, words.length)));
  players.set(hash, { seconds, packed });
  return packed;
}
for (const take of [...data.takes, ...data.studies]) {
  assert.equal(take.pitches.length, data.rooms.length);
  for (const series of take.pitches)
    assert.equal(series.length, data.studies.includes(take) ? 200 : data.notes.length);
  const dir = sources.get(take) ?? pages;
  const duration = data.studies.includes(take) ? 4 : take.seconds ?? data.seconds;
  if (take.contacts !== undefined) {
    assert(take.contacts === 67 || take.contacts === (take.breaths ? 63 : 61));
    assert.equal(take.player, "phrased");
  }
  const row = stride + (take.contacts ?? 0) * 4 * 253 * 4;
  const strokes = new Map(take.strokes?.map(s => [s[0], s])), travels = {};
  assert.equal(take.pages.length, Math.ceil(duration / data.step));
  take.commands = player(dir, take, duration);
  let motion;
  if (take.wall) {
    const bytes = readFileSync(resolve(dir, take.wall + ".bin"));
    assert.equal(digest(bytes), take.wall);
    const values = gunzipSync(bytes);
    assert.equal(values.length, duration * 4 * 64 * 4);
    motion = new Float32Array(values.buffer, values.byteOffset, values.length / 4);
    assert(motion.every(Number.isFinite) && motion.some(x => x !== 0));
  }
  take.pages = take.pages.map((hash, index) => {
    const bytes = readFileSync(resolve(dir, hash + ".bin"));
    assert.equal(digest(bytes), hash);
    const raw = gunzipSync(bytes);
    const seconds = Math.min(data.step, duration - index * data.step);
    assert.equal(raw.length, seconds * row);
    if (take.contacts) contactWindows(raw, seconds, index * data.step, row, take.contacts, strokes);
    if (take.player === "phrased") keyMoments(raw, seconds, index * data.step, row, take, phrasedNotes, travels);
    if (!index && microscope && data.takes.includes(take)) take.tip = tip(dir, take.reed ?? take.gas, raw);
    if (extra.length && cuts.includes(take)) compare(raw, seconds, index, cuts.indexOf(take), motion);
    return [measurements(raw, seconds, row, take.contacts ?? 0),
      ...[0, 1, 2, 3, 4].map((i) => recording(raw, seconds, row, i, i === 4 ? 2 : 1))];
  });
  if (strokes.size) take.strokes = Array.from(strokes.values()).sort((a, b) => a[0] - b[0]);
}
data.format = 5;
data.comparisons = comparisons.map((v) => save(gzipSync(Buffer.from(v.buffer))));
if (extra.length) {
  // Serve exactly the density, elastic proxy and dimensions used by
  // the native material experiment, including the foil's flatter crown.
  const rows = (file) => readFileSync(resolve(root, "../../data", file), "utf8")
    .split("\n").map((line) => line.split("\t"));
  const alloy = rows("matdb/seed-v1/gold-14k-px0314/properties.tsv");
  const cane = rows("instruments/geometry/oboe-conservatoire-loree-authored-v1/reed-blade-derivation.tsv");
  const get = (id) => Number(alloy.find((r) => r[0] === "scalar" && r[1] === id)[4]);
  const ref = (id) => Number(cane.find((r) => r[0] === id)[1]);
  const thickness = ref("rho_wet") / get("density");
  const bend = ref("k_bend_single"), arch = ref("k_shell_single");
  const curvature = Math.sqrt(((bend + arch) / get("young") - bend * thickness ** 3 / ref("E_L_wet"))
    * ref("E_T_wet") / (arch * thickness));
  assert(thickness > 0 && curvature > 0 && curvature < 1);
  data.alloy = { thickness, radius: ref("arch_radius_R") * 1000 / curvature,
    young: get("young"), poisson: get("nu"), density: get("density") };
}
// Several people edit the renderer next door. Bundle its last commit, not what one of them is in the middle of.
// Its built files are not in Git, and are read from the disk.
const committed = {
  name: "committed-renderer",
  enforce: "pre",
  load(id) {
    const [, repo, file] = id.match(/^(.*\/franken_threed)\/([^?]+\.m?js)$/) ?? [];
    if (!repo) return null;
    const { status, stdout } = spawnSync("git", ["-C", repo, "show", "HEAD:" + file], { encoding: "utf8", maxBuffer: 2 ** 26 });
    return status === 0 ? stdout : null;
  },
};
const bundle = await build({
  root,
  configFile: false,
  publicDir: false,
  base: "./",
  logLevel: "warn",
  define: { __OBOE__: JSON.stringify(data) },
  plugins: [committed, { name: "oboe-card", transformIndexHtml(html, { filename }) {
    const live = filename.endsWith("oboe-live.html");
    return card && html.replace("</head>",
      shareTags("oboe", live ? { ...card, ...card.live } : card, live ? "oboe-live" : "") + "\n</head>");
  } }],
  build: { outDir, emptyOutDir: false, write: false, rollupOptions: {
    input: [resolve(root, "oboe.html"), resolve(root, "oboe-live.html")],
  } },
});
const rendered = bundle.output.some(
  (o) =>
    o.type === "chunk" &&
    Object.keys(o.modules).some((path) => path.endsWith("/franken_threed/tools/ingest/three_renderer.mjs")),
);
assert(rendered, "FrankenThreeD sibling was not bundled");
for (const item of bundle.output) {
  const dest = resolve(outDir, item.fileName === "oboe.html" ? "index.html" : item.fileName);
  mkdirSync(dirname(dest), { recursive: true });
  writeFileSync(dest, item.type === "chunk" ? item.code : item.source, { flag: "wx" });
}
copyFileSync(resolve(root, "public/favicon.svg"), resolve(outDir, "favicon.svg"));
copyFileSync(resolve(root, "../../../franken_threed/LICENSE"), resolve(outDir, "franken_threed-LICENSE.txt"));
for (const pkg of ["@fontsource-variable/inter", "@fontsource-variable/fraunces", "@fontsource/jetbrains-mono"])
  copyFileSync(
    resolve(root, "node_modules", pkg, "LICENSE"),
    resolve(outDir, pkg.split("/")[1] + "-LICENSE.txt"),
  );
if (site) {
  // Pages and scripts are named by their content. The live page's audio
  // thread shares memory with its solver, which needs an isolated document.
  writeFileSync(resolve(args[1], ".assetsignore"), "**/._*\n**/.DS_Store\n/cards.json\n", { flag: "wx" });
  writeFileSync(resolve(args[1], "_headers"), `/oboe/*.bin
  Cache-Control: public, max-age=31536000, immutable
/oboe/assets/*
  Cache-Control: public, max-age=31536000, immutable
/oboe/oboe-live
  Cross-Origin-Opener-Policy: same-origin
  Cross-Origin-Embedder-Policy: require-corp
`, { flag: "wx" });
}
console.error(
  outDir,
  data.seconds + " s",
  data.takes.map((t) => t.key),
);
console.log(JSON.stringify(readdirSync(outDir, { recursive: true, withFileTypes: true })
  .filter((f) => f.isFile()).map((f) => resolve(f.parentPath, f.name).slice(outDir.length + 1)).sort()));
