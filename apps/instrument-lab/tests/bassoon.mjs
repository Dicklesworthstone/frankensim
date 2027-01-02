// FOLDED_WASM=... node --test tests/bassoon.mjs
import { test } from "node:test";
import { readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";
import { Performer, quantum, size, detail, stride } from "../src/bassoon/controls.ts";

const module = new WebAssembly.Module(readFileSync(process.env.FOLDED_WASM));
const { keys } = JSON.parse(execFileSync("python3", [
  fileURLToPath(new URL("../tools/bassoon.py", import.meta.url)), "--score",
]));
const voice = (body = "maple") => new Performer(new WebAssembly.Instance(module).exports, keys, body);
const hold = (note, override = {}) => ({
  note, effort: 1, jaw: 0, vibrato: 0.16, velocity: 0.62, pressure: 0, soft: 0,
  bend: 0, modulation: 0, expression: 1, timbre: 0, ...override,
});

test("Direct pressure and reed motion survive uneven packets, single frames and empty calls", () => {
  function play(spans) {
    const p = voice(), out = new Float32Array(size);
    const result = new Float32Array(30000 * 2);
    // Request the events before their deadlines, even when a contact
    // edge lands on the sample immediately before or after a split.
    for (const [sample, key, strike] of [
      [0, hold(65), true], [5217, hold(65, { pressure: 0.68, bend: -0.24 })],
      [8191, hold(46), true], [15361, hold(58), true], [20818, hold(58), true],
      [25347, undefined],
    ]) {
      p.input({ time: sample / 48, key, strike });
      const end = ({0:5000,5217:8000,8191:15100,15361:20670,20818:25270,25347:30000})[sample];
      let i = 0;
      while (p.elapsed < end) {
        const t = p.elapsed, n = Math.min(end - t, spans[i++ % spans.length]);
        p.render(out, n);
        assert.equal(p.elapsed, t + n);
        for (let j = 0; j < n; j++) {
          result[2*(t+j)] = out[j];
          result[2*(t+j)+1] = out[detail+j*stride+3];
        }
      }
    }
    return result;
  }
  const normal = play([quantum]);
  assert(normal.some((x,i) => !(i%2) && Math.abs(x)>0.01));
  assert.deepEqual(play([0,1,83,127,7,128]), normal);
});

test("A brief tap speaks, panic cancels pending contacts, and rest permits another attack", () => {
  const p = voice("gold"), out = new Float32Array(size);
  p.input({ time: 1, key: hold(58), strike: true });
  p.input({ time: 4 });
  let peak = 0;
  while (p.active && p.elapsed < 48000) {
    p.render(out);
    for (const x of out.subarray(0, quantum)) peak = Math.max(peak, Math.abs(x));
  }
  assert(peak > 0.001 && !p.active);
  p.input({ time: 1100, key: hold(45), strike: true });
  p.input({ time: 1110, key: hold(57), strike: true });
  p.input({ time: 1111, cancel: true });
  assert(!p.active);
  p.input({ time: 3200, key: hold(59), strike: true });
  p.render(out);
  assert.equal(p.note, 59);
  assert.throws(() => p.render(out, 129), RangeError);
});

test("A wide drop to the boot register does not stay in the second mode", () => {
  const p = voice(), out = new Float32Array(size);
  for (const note of [65,41,67,45]) {
    p.input({ time: p.elapsed / 48, key: hold(note, {vibrato: 0}), strike: true });
    const pressure = [];
    for (let n = 0; n < 136; n++) {
      p.render(out);
      if (n >= 80) for (let i = 0; i < quantum; i++) pressure.push(out[detail + stride*i]);
    }
    if (note > 45) continue;
    const period = Math.round(48000 / (440 * 2 ** ((note - 69) / 12)));
    const difference = lag => pressure.slice(period).reduce((sum, x, i) =>
      sum + (x - pressure[i + period - lag]) ** 2, 0);
    assert(difference(period) < difference(Math.round(period / 2)), "mode for " + note);
  }
});
