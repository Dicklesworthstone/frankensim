// Produce only as much sound as the audio thread needs. In particular,
// opening another 3D view cannot stall the audio queue. No timer on the
// page is responsible for keeping a note alive.
import { RingWriter } from "../live/ring.ts";
import type { LiveSinkLevel } from "../live/liveAudio.ts";
import { BATCH, Performance, type Packet } from "./perform.ts";
import { RATE } from "./solver.ts";
import type { Command } from "./improvise.ts";
import type { Layout } from "./take.ts";

type Setup = { module: WebAssembly.Module; card: string; scale: number; load: number; sink: SharedArrayBuffer | MessagePort };
export type Input = { setup: Setup } | { command: Command; time: number };
export type Clock = { sample: number; frame: number; load: number; delay: number; p99: number; gaps: number };
export type Reply = { ready: Layout } | { packet: Packet } | { clock: Clock } | { rest: number } | { error: string };

const scope = self as unknown as { postMessage(message: Reply, transfer?: Transferable[]): void };
let out: MessagePort | undefined, ring: RingWriter | undefined, run: Performance;
let playing = false, start = 0, epoch = 0, heard = 0, frame = 0, report = 0;
let gaps = 0, initial = 0, received = 0, queued = 0;
const BLOCK = 128, MAX_QUEUE = 24 * BLOCK;
let queue = 7 * BLOCK;
const times: number[] = [];
function fail(e: unknown) {
  playing = false;
  scope.postMessage({ error: e instanceof Error ? e.message : String(e) });
}

function clock() {
  const sorted = [...times].sort((a, b) => a - b);
  const total = times.reduce((a, b) => a + b, 0);
  scope.postMessage({ clock: { sample: heard, frame, gaps, delay: queue / RATE,
    p99: sorted[Math.floor(.99 * times.length)] ?? 0, load: total * RATE / (Math.max(1, times.length) * BLOCK * 1000) } });
  report = run.sent;
}

function produce(waiting: number, played: number, at: number, late: number) {
  if (!playing) return;
  if (played) {
    heard = start + played;
    // Shared reader counters are signed 32-bit words.
    frame += ((at - frame) | 0);
  }
  if (late > initial) {
    gaps += late - initial;
    initial = late;
    queue = Math.min(MAX_QUEUE, queue + BLOCK);
  }
  // Stop doing work between phrases once the valve and the room have
  // decayed. Wake up at precisely this state, including the lung volume.
  if (run.idle && run.sent - queued > 2.1 * RATE && run.sent % BATCH === 0) {
    playing = false;
    ring?.drain();
    clock();
    scope.postMessage({ rest: run.sent });
    return;
  }
  while (waiting < queue) {
    const sound = new Float32Array(BLOCK), breath = new Float32Array(BLOCK);
    const t = performance.now();
    run.pull(sound, breath);
    times.push(performance.now() - t);
    if (times.length > 750) times.shift();
    if (ring) ring.write(sound, breath);
    else out!.postMessage({ type: "audio", channels: [sound, breath] }, [sound.buffer, breath.buffer]);
    waiting += BLOCK;
    if (!run.idle) queued = run.sent;
  }
  if (run.sent - report >= 24 * BLOCK) clock();
}

async function turn(id: number) {
  try {
    while (playing && id === epoch && ring) {
      const { waiting, played, at, late } = ring.look();
      produce(waiting, played, at, late);
      if (!playing) break;
      ring.play();
      await ring.next(4);
    }
  } catch (e) { fail(e); }
}

function level({ data }: MessageEvent<LiveSinkLevel>) {
  if (!playing || data.type !== "level" || data.epoch !== epoch) return;
  try {
    if (run.sent === start) received = data.receivedFrames;
    const inFlight = run.sent - start - (data.receivedFrames - received);
    produce(data.queuedFrames + inFlight, data.playedFrames, data.currentFrame + BLOCK, data.underruns);
  } catch (e) { fail(e); }
}

function wake(time: number) {
  playing = true; epoch++; initial = 0;
  heard = start = queued = run.sent;
  frame = Math.round(time * RATE) + queue + BLOCK;
  if (ring) {
    ring.hold();
    const id = epoch;
    setTimeout(() => void turn(id), 0);
  } else out!.postMessage({ type: "flush", epoch, primeFrames: queue });
  clock();
}

function setup({ module, card, scale, load, sink }: Setup) {
  if (sink instanceof MessagePort) {
    out = sink; out.onmessage = level;
    // Reports arrive every two quanta, across a message queue in both
    // directions. Keep an extra browser frame in reserve on that path.
    queue = 14 * BLOCK;
  } else ring = new RingWriter(sink);
  let send = false;
  run = new Performance(module, card, scale, load, p => {
    if (send) scope.postMessage({ packet: p }, [p.tip.buffer, p.body.buffer, p.field.buffer]);
  });
  // Warm up the Wasm off the audio thread. Publish one resting picture
  // before accepting a first gesture.
  run.pull(new Float32Array(32 * BATCH));
  send = true;
  scope.postMessage({ ready: run.layout });
  run.pull(new Float32Array(BATCH));
  scope.postMessage({ rest: run.sent });
}

self.onmessage = ({ data }: MessageEvent<Input>) => {
  try {
    if ("setup" in data) { setup(data.setup); return; }
    if (!playing && ("press" in data.command || "controls" in data.command && data.command.controls.slide != null)) {
      wake(data.time);
    }
    const target = playing ? heard + Math.round(data.time * RATE) - frame + queue + BLOCK : run.sent;
    run.order(target, data.command);
  } catch (e) { fail(e); }
};
