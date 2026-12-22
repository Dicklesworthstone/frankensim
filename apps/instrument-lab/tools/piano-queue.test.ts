import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

// Exercise the production scheduler, with controlled clock/render boundaries.
// Sound and real Worker behavior are checked separately in the browser.
const source = readFileSync(new URL('../public/live/piano/worker.js', import.meta.url), 'utf8');
const body = source.slice(source.indexOf('function estimateQueue(now) {'), source.indexOf('function renderChunk() {'));
type Level = { at: number; queuedFrames: number; receivedFrames: number };
const estimate = new Function('now', 'level', 'sentTotal', 'sampleRate', `const CHUNK = 128; ${body}; return estimateQueue(now);`) as
  (now: number, level: Level, sent: number, rate: number) => number;

test('queue prediction retains normal latency and in-flight accounting', () => {
  assert.equal(estimate(102, { at: 100, queuedFrames: 896, receivedFrames: 1024 }, 1152, 48000), 928);
});

test('refill accounts for consumption while rendering without enlarging the queue target', () => {
  const pump = source.slice(source.indexOf('function pump() {'), source.indexOf('function onSinkMessage(event) {'));
  const run = new Function(`
    const CHUNK = 128, sampleRate = 48000, targetFrames = 864;
    let now = 100, sentTotal = 512, chunks = 0;
    const level = { at: 100, queuedFrames: 512, receivedFrames: 512 };
    const performance = { now: () => now };
    const engine = { lastError: () => null }, sinkPort = {};
    const snapshotIntervalMs = Infinity, lastSnapshotAt = 0, lastStatsAt = Infinity;
    function renderChunk() { now += 3; sentTotal += CHUNK; chunks++; }
    ${body}
    ${pump}
    pump();
    return { chunks, queued: estimateQueue(now) };
  `) as () => { chunks: number; queued: number };
  // The former loop stopped after three chunks, leaving the queue short.
  assert.deepEqual(run(), { chunks: 5, queued: 896 });
});

test('a stalled sink cannot accumulate seconds of stale audio; acknowledgement resumes it', () => {
  for (const rate of [44100, 48000, 96000, 192000]) {
    const target = Math.ceil(rate * .018 / 128) * 128;
    let sent = target;
    const level = { at: 1, queuedFrames: target, receivedFrames: target };
    for (let now = 9; now < 30000; now += 8) {
      while (estimate(now, level, sent, rate) < target) sent += 128;
    }
    assert.equal(sent, target + 256);
    const resumed = { at: 30001, queuedFrames: 0, receivedFrames: sent };
    assert.equal(estimate(30001, resumed, sent, rate), 0);
    assert.ok(estimate(30002, resumed, sent + target, rate) > 0);
  }
});

test('drawing yields under audio load, stays bounded, and resumes without changing audio', () => {
  const pump = source.slice(source.indexOf('function pump() {'), source.indexOf('function onSinkMessage(event) {'));
  const run = new Function(`
    const CHUNK = 128, sampleRate = 48000, targetFrames = 864;
    let now = 100, sentTotal = 2048, loadAverage = 0.9;
    let lastSnapshotAt = 0, snapshotIntervalMs = 1000 / 30;
    const lastStatsAt = Infinity, rendered = 2048;
    const level = { at: 1, queuedFrames: 2048, receivedFrames: 2048 };
    const performance = { now: () => now }, sinkPort = {};
    const updates = [];
    const info = {}, touch = { midi: 60 };
    const post = (message, transfer) => {
      if (message.touch !== touch || transfer[0] !== message.data.buffer ||
          (info.damperGuide
            ? transfer.length !== 3 || transfer[1] !== message.guides.buffer || transfer[2] !== message.dips.buffer
            : transfer.length !== 1 || message.guides || message.dips)) {
        throw new Error('inconsistent motion snapshot');
      }
      updates.push(message.type);
    };
    const engine = { lastError: () => null, snapshot: () => new Float32Array(1),
      damperHeights: () => new Float32Array(88), keyDips: () => new Float32Array(88) };
    const renderChunk = () => { throw new Error('already full; must not render more audio'); };
    ${body}
    ${pump}
    pump(); const deferred = updates.length;
    now = 250; pump(); const bounded = updates.length;
    info.damperGuide = { strokeM: 0.01 };
    now = 300; loadAverage = 0.2; pump(); const resumed = updates.length;
    now = 1000; snapshotIntervalMs = 0; pump();
    return { deferred, bounded, resumed, final: updates.length, sentTotal, rendered };
  `);
  assert.deepEqual(run(), { deferred: 0, bounded: 1, resumed: 2, final: 2, sentTotal: 2048, rendered: 2048 });
});

test('an overloaded keyboard thins no note: the load changes no limit', () => {
  const pump = source.slice(source.indexOf('function pump() {'), source.indexOf('function onSinkMessage(event) {'));
  const run = new Function(`
    const CHUNK = 128, sampleRate = 48000, targetFrames = 864, snapshotIntervalMs = 0, lastSnapshotAt = 0;
    let now = 0, sentTotal = 0, rendered = 0, loadAverage = 5, lastStatsAt = -1000, windowWallMs = 0, windowAudioMs = 0, worstChunkMs = 0;
    const level = { at: 1, queuedFrames: 0, receivedFrames: 0, underruns: 0, underrunFrames: 0, playedFrames: 0 };
    const quality = { courseModeBudget: 200, partialBandHz: 21600, maxDynamicModes: 1500 };
    const performance = { now: () => now }, sinkPort = {}, seen = [];
    const post = (m) => seen.push(m.quality);
    const engine = { lastError: () => null, stats: () => new Float64Array(13),
      setQuality: () => { throw new Error('the load must never set a limit'); } };
    const renderChunk = () => { now += 15; sentTotal += CHUNK; rendered += CHUNK; };
    ${body}
    ${pump}
    for (let i = 0; i < 200; i++) { now += 8; level.at = now; level.receivedFrames = sentTotal; pump(); }
    return seen;
  `) as () => object[];
  const seen = run();
  assert.ok(seen.length > 20);
  for (const q of seen) assert.deepEqual(q, { courseModeBudget: 200, partialBandHz: 21600, maxDynamicModes: 1500 });
});
