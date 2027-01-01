// The live piano's engine is assembled in a Worker and may finish its life in an audio thread
// (public/live/piano/host.js). The real worker.js runs here in two threads that share nothing. The
// sound must be the same bits as from the Worker alone. Needs the built engine: PIANO_LIVE names its
// folder (default public/live/piano; engine.js and engine_bg.wasm are not in the repository).
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { test } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { MessageChannel, Worker } from 'node:worker_threads';

const live = process.env.PIANO_LIVE ?? fileURLToPath(new URL('../public/live/piano', import.meta.url));
const skip = existsSync(`${live}/engine_bg.wasm`) ? false : `no engine in ${live}`;
// A thread with the few globals of a Worker, or of an audio worklet: no clock but Date, no text coders.
const scope = `
const { parentPort, workerData } = require('node:worker_threads');
const { readFileSync } = require('node:fs');
globalThis.fetch = async (url) => new Response(readFileSync(new URL(url)), { headers: { 'content-type': 'application/wasm' } });
(async () => {
  if (workerData.worklet) {
    for (const name of ['performance', 'TextDecoder', 'TextEncoder', 'setInterval']) Object.defineProperty(globalThis, name, { value: undefined, writable: true, configurable: true });
    globalThis.registerProcessor = () => {};
    await import(workerData.live + '/worklet-scope.js');
  } else globalThis.self = globalThis;
  self.postMessage = (message, transfer) => parentPort.postMessage(message, transfer);
  await import(workerData.live + '/worker.js');
  parentPort.on('message', (data) => self.onmessage({ data }));
  parentPort.postMessage({ type: 'open' });
})();`;

async function thread(worklet) {
  const worker = new Worker(scope, { eval: true, workerData: { worklet, live: pathToFileURL(live).href } });
  const heard = [], waiting = [];
  const give = (message) => { const i = waiting.findIndex(([type]) => type === message.type); if (i < 0) heard.push(message); else waiting.splice(i, 1)[0][1](message); };
  worker.on('message', (message) => { if (message.type === 'error') for (const [, , no] of waiting.splice(0)) no(new Error(message.message)); else give(message); });
  worker.on('error', (error) => { for (const [, , no] of waiting.splice(0)) no(error); });
  const next = (type) => new Promise((yes, no) => { const i = heard.findIndex((m) => m.type === type); if (i < 0) waiting.push([type, yes, no]); else yes(heard.splice(i, 1)[0]); });
  await next('open');
  return { worker, next };
}

/** The first `frames` frames of both channels after the strikes below, and what the engine reported. */
async function play(handedOver, options, frames) {
  const maker = await thread(false), { port1, port2 } = new MessageChannel();
  const left = [], right = [];
  let sent = 0, enough;
  const done = new Promise((yes) => { enough = yes; });
  port1.on('message', ({ type, channels }) => {
    if (type !== 'audio') return;
    left.push(...channels[0]); right.push(...(channels[1] ?? channels[0]));
    sent += channels[0].length;
    if (sent >= frames) enough();
  });
  maker.worker.postMessage({ type: 'init', sampleRate: 48000, port: port2, options: { snapshotHz: 0, ...options }, handOver: handedOver }, [port2]);
  let player = maker;
  if (handedOver) {
    const engine = await maker.next('adopt');
    await maker.worker.terminate();
    player = await thread(true);
    player.worker.postMessage(engine, [engine.bytes, engine.port]);
  }
  const ready = await player.next('ready');
  // The sink has said nothing yet, so only the silence that opens the stream has been made.
  for (const [name, ...args] of [['sustain', 1], ['noteOn', 36, 3.5], ['noteOn', 60, 2], ['noteOn', 76, 5]]) player.worker.postMessage({ type: 'cmd', name, args });
  player.worker.postMessage({ type: 'cmd', name: 'partials', args: [60], id: 1 });
  await player.next('reply');
  const level = setInterval(() => port1.postMessage({ type: 'level', queuedFrames: 0, receivedFrames: sent, playedFrames: sent, underruns: 0, underrunFrames: 0 }), 2);
  await done;
  clearInterval(level);
  await player.worker.terminate();
  port1.close();
  return { left: left.slice(0, frames), right: right.slice(0, frames), ready };
}

test('an engine handed to an audio thread sounds bit for bit as in the Worker that made it', { skip, timeout: 110000 }, async () => {
  const options = { maxDynamicModes: 1344, courseModeBudget: 96 };
  const [here, there] = await Promise.all([play(false, options, 24000), play(true, options, 24000)]);
  assert.ok(here.left.slice(4800).some((x) => Math.abs(x) > 1e-4), 'the strikes sound');
  assert.deepEqual(there.left, here.left);
  assert.deepEqual(there.right, here.right);
  assert.deepEqual(there.ready.info, here.ready.info);
  assert.deepEqual([...there.ready.keyGeometry], [...here.ready.keyGeometry]);
});

test('the audio thread measures its own note limit with a clock of whole milliseconds', { skip, timeout: 110000 }, async () => {
  const { ready } = await play(true, { courseModeBudget: 96, reserveVoices: 10 }, 2560);
  assert.ok(ready.limit.modes >= 960 && Number.isFinite(ready.limit.perNote) && ready.limit.idle >= 0, JSON.stringify(ready.limit));
  assert.equal(ready.info.maxDynamicModes, ready.limit.modes);
});
