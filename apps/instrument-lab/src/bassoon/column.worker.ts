import { detail, Performer, quantum, size, type Chart, type Column, type Gesture } from "./controls";
import type { Body } from "./data";

type Setup = { bytes: ArrayBuffer; body: Body; chart: Chart; link: MessagePort; paths?: ArrayBuffer };
let link: MessagePort, player: Performer, credit = 0, failed = false;
const recycled: Float32Array<ArrayBuffer>[] = [];

function problem(error: unknown) {
  failed = true;
  self.postMessage({ error: error instanceof Error && error.message || "Could not initialise the air column." });
}

// If the solver has little room to spare, keep a short queue on a
// separate thread. Audio consumption, never a timer or a paint, advances it.
function fill() {
  if (failed || !player) return;
  try {
    while (credit && player.active) {
      credit--;
      const data = recycled.pop() ?? new Float32Array(size);
      player.render(data);
      link.postMessage({ data, note: player.note, final: !player.active }, [data.buffer]);
    }
  } catch (e) { problem(e); }
}

async function start({ bytes, body, chart, link: port, paths }: Setup) {
  link = port;
  link.onmessage = ({ data }) => {
    credit += data.credit;
    if (data.back && recycled.length < 22) recycled.push(data.back);
    fill();
  };
  const { instance, module } = await WebAssembly.instantiate(bytes);
  const wind = instance.exports as unknown as Column;
  // Show the actual resting contacts and airway before the first key.
  new Performer(wind, chart, body);
  if (!wind.folded_pose(0, 0, 0.0006, 0, 0, 1)) throw Error("Could not rest the reed.");
  const ptr = wind.folded_span(quantum);
  if (!ptr) throw Error("Could not read the resting reed.");
  const idle = new Float32Array(wind.memory.buffer, ptr, detail).slice(quantum);
  const warmup = new Performer(wind, chart, body, paths), scratch = new Float32Array(size);
  warmup.input({ time: 0, strike: true, key: { note: 58, effort: 1, jaw: 0, vibrato: 0,
    velocity: 0.62, pressure: 0, soft: 0, bend: 0, modulation: 0, expression: 1, timbre: 0 } });
  // Compile the busy paths before timing them. The real player gets a
  // fresh Rust state including a fresh microphone and respiratory system.
  for (let j = 0; j < 64; j++) warmup.render(scratch);
  const start = performance.now();
  for (let j = 0; j < 128; j++) warmup.render(scratch);
  const ms = (performance.now() - start) / 128;
  // Allow slack inside the 2.67 ms deadline. Keep the same vents,
  // flight times and calibration if the reflections are too expensive.
  if (ms > 2.14) paths = undefined;
  const ready = { ready: true, ms, idle, stereo: !!paths };
  if (ms < 1.77) {
    try { self.postMessage({ ...ready, module, paths }); return; }
    catch { /* WebAssembly.Module is not cloneable in this browser. */ }
  }
  player = new Performer(wind, chart, body, paths);
  self.postMessage(ready);
}
self.onmessage = ({ data }: MessageEvent<Setup | Gesture>) => {
  if ("bytes" in data) void start(data).catch(problem);
  else if (!failed && player) {
    try { player.input(data); fill(); } catch (e) { problem(e); }
  }
};
