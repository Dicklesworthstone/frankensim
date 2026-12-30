// Keep the signed SI probes and the pressure samples together when seeking.
// Input files live in a private take directory. Only the pages go on the web.
import { createHash } from "node:crypto";
import { execFile, execFileSync } from "node:child_process";
import { promisify } from "node:util";
import { openSync, closeSync, existsSync, readSync, readFileSync, writeFileSync, statSync, mkdirSync } from "node:fs";
import { resolve } from "node:path";
import { gzipSync } from "node:zlib";
import assert from "node:assert/strict";
import { concertPitches, frequency } from "./oboe-pitch.mjs";

const [folder, receiver] = process.argv.slice(2, 4).map((path) => resolve(path));
const variant = process.argv[4];
assert(!variant || ["gold", "foil", "cantabile", "cast", "soaked", "scraped"].includes(variant));
const rate = 48000,
  step = 4,
  width = 132,
  fields = 4 * 253 * width + 3000;
const rooms = ["stand", "recital", "club", "direct", "left", "right"];
// Pressure at digital full scale, Pa, one fixed number per seat. The pair in
// the hall hears the instrument from 1.7 m, not from 20 cm above the keys.
const fs = [20, 20, 20, 20, 1.5, 1.5];
const secondBytes = 4 * (rate * 6 + fields);
const sha = (bytes) => createHash("sha256").update(bytes).digest("hex");
const read = (fd, length) => {
  const b = Buffer.alloc(length);
  let offset = 0;
  while (offset < length) {
    const n = readSync(fd, b, offset, length - offset);
    assert(n, "Short take");
    offset += n;
  }
  return b;
};
const dir = resolve(folder, "pages");
const score = JSON.parse(readFileSync(resolve(folder, "score.json"), "utf8"));
const controls = readFileSync(resolve(folder, "gestures"));
assert.equal(score.controls, sha(controls));
assert.equal(
  score.score,
  sha(readFileSync(new URL("../../../data/instruments/phrases/bwv1013.tsv", import.meta.url))),
);
const times = Array.from({ length: rate }, (_, i) => i).filter(
  (i) => i % 800 === 0 || (i % 12000 >= 4800 && i % 12000 < 5760 && i % 4 === 0),
);
assert.equal(times.length, 4 * 253);
// Same order as touch.rs. A spring opens the eight finger plates. The
// thumb opens the register vent by pressing the opposite way.
const fingers = [5, 7, 10, 12, 14, 16, 21, 20, 2];

// Complex volume velocity (m³/s) in a 20 ms Hann aperture. These coefficients
// are solely for the direct-field picture. Keep phase between outlets and
// compensate for the symmetric aperture delay. The field shows the
// vibrating air column only. The player is a separate source at rest.
function aperture(a, b, channels) {
  const inlet = new Float32Array(rate);
  for (let i = 0; i < rate; i++) inlet[i] = a.readFloatLE(4 * (i * 6 + 2));
  const sources = new Float32Array(b.buffer, b.byteOffset, rate * channels);
  const result = [];
  for (let start = 4800; start < rate; start += 12000) {
    const f = frequency(inlet.subarray(start - 720, start + 1680)) ?? 0;
    result.push(f);
    for (let h = 1; h <= 6; h++) {
      const q = new Float64Array(48);
      for (let i = 0; f && i < 960; i++) {
        const angle = (2 * Math.PI * h * f * i) / rate;
        const weight = (2 * (1 - Math.cos((2 * Math.PI * i) / 960))) / 960;
        const re = weight * Math.cos(angle),
          im = -weight * Math.sin(angle);
        for (let k = 0; k < 24; k++) {
          const v = sources[(start + i + 10) * channels + k];
          q[2 * k] += v * re;
          q[2 * k + 1] += v * im;
        }
      }
      result.push(...q);
    }
  }
  return Buffer.from(Float32Array.from(result).buffer);
}

mkdirSync(dir);
let geometry;
const commandFiles = new Map();
async function pack(gas, commands, seconds, study = false) {
  const file = resolve(folder, gas + ".dbr"),
    flux = file + ".flux";
  if (study) execFileSync(resolve(folder, "partita"), ["breath", file], { input: commands, timeout: 90000 });
  // One copy of the actual input stream for both gases. The player can
  // zoom below a display interval, e.g. to see a 12 ms tongue gesture.
  if (!commandFiles.has(commands)) {
    const archive = gzipSync(commands),
      digest = sha(archive);
    writeFileSync(resolve(dir, digest + ".bin"), archive, { flag: "wx" });
    commandFiles.set(commands, digest);
  }
  let t = 0;
  const changes = [];
  for (const row of commands.toString().trim().split("\n")) {
    // A row for an open mouth ends in "mouth" and three more numbers.
    const [frames, mask, , , , , shade, stroke] = row.split(" mouth")[0].split(" ").map(Number);
    const prev = changes.at(-1);
    if (prev?.mask !== mask || prev.shade !== shade || prev.stroke !== stroke)
      changes.push({ t, mask, shade, stroke });
    t += frames;
  }
  assert.equal(t, seconds * rate);
  const kind = study ? 0 : ["breath", "dry", "gold", "foil", "cast", "soaked", "split", "scraped"].indexOf(gas);
  const stations = kind === 7 ? 26 : kind >= 4 ? 31 : 17;
  const headerBytes = 8 + 4 * (stations * 2 + 23 * 3);
  assert.equal(statSync(file).size, headerBytes + seconds * secondBytes);
  const channels = statSync(flux).size / (seconds * rate * 4);
  const body = existsSync(file + ".body") ? openSync(file + ".body", "r") : undefined;
  assert(channels === 24 || (channels === 25 && body !== undefined), "Unexpected volume sources");
  const intake = channels === 25;
  // Preserve the contact-only and corner-intake takes. A player with
  // a poised tongue writes the corners and four respiratory readings.
  const bodyWords = body === undefined ? 0 : statSync(file + ".body").size / (seconds * times.length * 4);
  if (body !== undefined)
    assert(bodyWords === (intake ? 63 : 61) || bodyWords === 67, "Unexpected player layout");
  const raw = openSync(file, "r"),
    sources = openSync(flux, "r");
  const header = read(raw, headerBytes);
  assert.equal(header.subarray(0, 4).toString(), "DBR2");
  assert.deepEqual([...header.subarray(4, 8)], [kind, stations, 23, 64]);
  let offset = 8;
  const rows = (n, m) =>
    Array.from({ length: n }, () => Array.from({ length: m }, () => header.readFloatLE((offset += 4) - 4)));
  const card = { bore: rows(stations, 2), holes: rows(23, 3) };
  geometry ??= card;
  assert.deepEqual(geometry, card);
  // Recompute from the actual volume histories, never import a separate track.
  const microphones = [];
  for (let j = 0; j < rooms.length; j += 3)
    microphones.push(
      ...(await Promise.all(
        rooms.slice(j, j + 3).map(async (name) => {
          const path = file + "." + name + ".f32";
          const args = [name, flux, path];
          if (intake) args.push("--intake");
          const result = await promisify(execFile)(receiver, args, { timeout: 600000 });
          process.stderr.write(name + " · " + result.stderr);
          assert.equal(statSync(path).size, seconds * rate * 4);
          return path;
        }),
      )),
    );
  const audio = microphones.map((path) => openSync(path, "r"));
  const take = createHash("sha256")
    .update(header)
    .update(commands)
    .update(JSON.stringify(study ? rooms : { rooms, ...score }));
  let wall;
  if (existsSync(file + ".wall")) {
    const motion = readFileSync(file + ".wall");
    assert.equal(motion.length, 4 + seconds * 60 * 64 * 4);
    assert.equal(motion.toString("ascii", 0, 4), kind === 2 || kind === 3 ? "gold" : "wood");
    take.update(motion);
    // The first pressure sample in each microscope window coincides
    // with a 60 Hz wall row. Keep that same instant at all 64 taps.
    const snapshots = Buffer.alloc(seconds * 4 * 64 * 4);
    for (let q = 0; q < seconds * 4; q++) {
      const at = 4 + (15 * q + 6) * 256;
      motion.copy(snapshots, q * 256, at, at + 256);
    }
    const bytes = gzipSync(snapshots);
    wall = sha(bytes);
    writeFileSync(resolve(dir, wall + ".bin"), bytes, { flag: "wx" });
  }
  const pages = [];
  const strokes = [];
  const breaths = [];
  let peakInflow = 0;
  let change = 0;
  for (let start = 0; start < seconds; start += step) {
    const content = [];
    for (let s = start; s < Math.min(seconds, start + step); s++) {
      const a = read(raw, secondBytes),
        b = read(sources, rate * channels * 4);
      take.update(a).update(b);
      const probe = a.subarray(6 * rate * 4);
      const pose = body === undefined ? null : read(body, 4 * bodyWords * times.length);
      if (pose) {
        take.update(pose);
        assert(new Float32Array(pose.buffer, pose.byteOffset, pose.length / 4).every(Number.isFinite));
        // Only offer a stroke if first contact and lift are both
        // observed within one uninterrupted 12 kHz window.
        for (let q = 0; q < 4; q++) {
          const load = i => pose.readFloatLE(4 * ((253 * q + 6 + i) * bodyWords + 45));
          let first = -1, peak = -1;
          for (let i = 1; i < 240; i++) {
            if (load(i) > 0 && load(i - 1) === 0) first = peak = i;
            if (first < 0) continue;
            if (load(i) > load(peak)) peak = i;
            if (load(i) === 0) {
              strokes.push([4 * s + q, first, peak, i]);
              break;
            }
          }
        }
      }
      // The display taps precede the 121-tap symmetric sampling aperture by
      // 60 internal steps (10 frames). Reject unrelated source streams.
      let energy = 0,
        error = 0;
      for (const [j, i] of times.entries()) {
        const field = (k) => probe.readFloatLE(4 * (j * width + k));
        const frame = s * rate + i;
        while (changes[change + 1]?.t <= frame) change++;
        const { t, mask, shade, stroke } = changes[change];
        // A plate need not reach the command in 10 ms. Its measured
        // displacement, the tongue force and the moving rest opening
        // must agree with the pressure solve at this very same sample.
        if (pose) {
          const sensor = (k) => pose.readFloatLE(4 * (j * bodyWords + k));
          assert(sensor(45) === -field(124) && sensor(60) === field(128), "Mismatched mouth at " + frame);
          if (bodyWords === 67) {
            for (let k = 61; k < 67; k++)
              assert(Number.isFinite(sensor(k)), "Invalid respiratory reading at " + frame);
          }
          if (intake) {
            // Stop at an actual incoming flow on the ordinary 60 Hz
            // animation clock. A rest alone need not refill the lungs.
            // Old air that leaves through an open mouth counts as negative.
            // The solver opens five times the two corners at the most.
            const q = sensor(61), gap = sensor(62);
            assert(gap >= 0 && gap <= Math.fround(0.015), "Impossible mouth at " + frame);
            assert(q === 0 || (gap > 0 && field(118) === 0), "Intake against breath at " + frame);
            if (i % 800 === 0) {
              if (q <= 0) peakInflow = 0;
              else if (q > peakInflow) {
                if (!peakInflow) breaths.push(frame);
                else breaths[breaths.length - 1] = frame;
                peakInflow = q;
              }
            }
          }
          for (const [digit, k] of fingers.entries()) {
            // The cup rises half a hole radius, at least 1 mm (profile.rs).
            const strokeM = Math.max(0.001, 0.25 * card.holes[k][1]);
            const travel = sensor(5 * digit + 1) / strokeM;
            const lift = Math.max(0, Math.min(1, k === 2 ? travel : 1 - travel));
            assert(Math.abs(lift - field(5 + k)) < 2e-6, "Mismatched fingertip at " + frame);
          }
        }
        for (let k = 0; k < 24; k++) {
          if (k < 23 && frame - t >= 480 && !(pose && fingers.includes(k))) {
            const lift = k === shade ? stroke ** 2 * (3 - 2 * stroke) : (mask >> k) & 1;
            assert.equal(field(5 + k), Math.fround(lift), "Score / pad mismatch");
          }
          const q = field(k === 23 ? 4 : 28 + k);
          const sampled = b.readFloatLE(4 * ((i + 10) * channels + k));
          energy += q * q;
          error += (q - sampled) ** 2;
        }
      }
      assert(error < 0.04 * energy + 1e-16, "Source / field mismatch at second " + s);
      for (const [room, fd] of audio.entries()) {
        const p = read(fd, rate * 4);
        assert(
          new Float32Array(p.buffer, p.byteOffset, rate).every((x) => Math.abs(x) < fs[room]),
          "Pressure outside fixed playback range",
        );
        take.update(p);
        content.push(p);
      }
      content.push(probe, aperture(a, b, channels));
      if (pose) content.push(pose);
    }
    const bytes = gzipSync(Buffer.concat(content), { level: 3 });
    const hash = sha(bytes);
    writeFileSync(resolve(dir, hash + ".bin"), bytes, { flag: "wx" });
    pages.push(hash);
  }
  [raw, sources, ...audio].forEach((fd) => closeSync(fd));
  if (body !== undefined) closeSync(body);
  const pitches = microphones.map((path) => {
    const pcm = readFileSync(path);
    const samples = new Float32Array(pcm.buffer, pcm.byteOffset, rate * seconds);
    if (!study) return concertPitches(samples, score.notes);
    return Array.from({ length: seconds * 50 }, (_, i) => {
      const centre = 960 * i;
      return frequency(samples.subarray(Math.max(0, centre - 1200), centre + 1200));
    });
  });
  console.log(gas, seconds + " seconds", pages.length + " pages");
  return { gas, key: take.digest("hex"), commands: commandFiles.get(commands), pages, pitches, wall,
    breaths: intake ? breaths : undefined,
    contacts: body === undefined ? undefined : bodyWords, strokes: strokes.length ? strokes : undefined };
}

// G3. The only intervention is the third vent. No note target, retonguing,
// support change, reset of the column or modification to the microphone.
async function ventStudies() {
  const studies = [];
  for (const [i, name] of ["vent", "plug"].entries())
    studies.push(
      await pack(
        name,
        Buffer.from(
          "6720 7696384 7900 0.00036 .69 .1\n46080 7696384 7900 0.00036 0 .1\n" +
            "48000 " +
            (i ? 7696384 : 7696388) +
            " 7900 0.00036 0 .1\n" +
            "52800 7696384 7900 0.00036 0 .1\n38400 7696384 0 0.00036 .69 .1\n",
        ),
        4,
        true,
      ),
    );
  const [vent, plug] = studies.map((t) => t.pitches[0]);
  for (const i of [40, 80, 107, 135]) {
    assert(Math.abs(plug[i] - 395) < 15);
    assert(Math.abs(vent[i] / plug[i] - (i === 80 || i === 107 ? 2 : 1)) < 0.06);
  }
  return studies;
}
const studies = variant ? [] : await ventStudies();
const takes = [];
const gases = variant === "cantabile" ? ["breath"] : variant ? [variant] : ["breath", "dry"];
for (const name of gases) takes.push(await pack(name, controls, score.seconds));
writeFileSync(
  resolve(dir, "index.json"),
  JSON.stringify({
    format: 2,
    rate,
    step,
    fs,
    rooms,
    geometry,
    takes,
    studies,
    ...score,
  }),
  { flag: "wx" },
);
