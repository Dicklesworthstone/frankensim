// Transport regression tests for the real generic worker and session adapter.
// The native boundary is a deterministic test double: these tests make no
// claims about new physics or native/Wasm parity (drum-assembly-runtime.test.mjs
// owns that compiled-kernel check).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { AssemblyRuntimeSession, DRUM_STRIKE_ASSETS } from '../src/live/assemblyRuntime.mjs';

const workerSource = readFileSync(
  new URL('../public/live/assembly/worker.js', import.meta.url), 'utf8',
);
const bootWorker = new Function(
  'AssemblyRuntimeSession', 'DRUM_STRIKE_ASSETS', 'self', 'fetch', 'performance',
  'setInterval', 'clearInterval', 'loadWasm',
  workerSource
    .replace(/^import .*;\n/m, '')
    .replace("import('./fs_runtime_wasm.js')", 'loadWasm()'),
);

function harness(options = {}) {
  const messages = [];
  const packets = [];
  const requested = [];
  const instances = [];
  const loads = [];
  const timers = new Map();
  let clock = 0;
  let nextTimer = 1;
  let closed = false;
  let portClosed = false;
  let receivedFrames = 0;
  const descriptor = {
    schema: 'frankensim.runtime.snapshot_descriptor.v1',
    assembly: 'worker-transport-fixture', total_len: 5,
    probes: [
      { name: 'other', index: 0, kind: 'state', offset: 2, len: 2, unit: 'm' },
      { name: 'mr', index: 1, kind: 'microphone', offset: 1, len: 1, unit: 'Pa' },
      { name: 'mb', index: 2, kind: options.kind ?? 'microphone', offset: 4, len: 1, unit: options.unit ?? 'Pa' },
    ],
  };
  class Runtime {
    constructor(precision = 'f64') {
      this.count = 0;
      this.input = 3;
      this.halted = false;
      this.pendingRefusal = null;
      this.format = precision;
      this.freed = 0;
      this.checkpointsFreed = 0;
      this.restores = 0;
      instances.push(this);
    }
    static load(bytes, packs, lengths, seed) {
      loads.push({ bytes: [...bytes], packs: [...packs], lengths: [...lengths], seed });
      return new Runtime();
    }
    static loadWithConfig(bytes, packs, lengths, seed, precision, rungIndex) {
      loads.push({ bytes: [...bytes], packs: [...packs], lengths: [...lengths], seed, precision, rungIndex });
      return new Runtime(precision);
    }
    probes() { return JSON.stringify(descriptor); }
    microphone_clock(i) {
      return i > 0 && options.strides
        ? JSON.stringify({ dtS: 1 / options.mechanicsHz, substeps: options.strides[i - 1] })
        : undefined;
    }
    inputs() { return JSON.stringify([{ name: 'drive', unit: 'Pa', default_value: 3 }]); }
    snapshot_len() { return 5; }
    precision() { return this.format; }
    chosenRungs() { return JSON.stringify([{ part: 'head', rung: 'modal' }]); }
    time_s() { return this.count / (options.mechanicsHz ?? 48000); }
    steps() { return BigInt(this.count); }
    is_halted() { return this.halted; }
    take_refusal() {
      const value = this.pendingRefusal;
      this.pendingRefusal = null;
      return value;
    }
    step(dt) {
      assert.equal(dt, 1 / (options.mechanicsHz ?? 48000));
      if (options.failAfter !== undefined && this.count >= options.failAfter) {
        this.halted = true;
        this.pendingRefusal = JSON.stringify({ code: 'test-refusal', stage: 'step', message: 'native step refused' });
        throw this.pendingRefusal;
      }
      this.count += 1;
      return BigInt(this.count);
    }
    read_probes(out) {
      out.set([99, -this.count, this.count + 10, this.count + 20,
        options.overflow ? Number.MAX_VALUE : this.input + this.count / 2]);
    }
    set_input_by_name(name, value) {
      if (name !== 'drive') {
        throw JSON.stringify({ code: 'unknown-input', stage: 'input', message: 'unknown native input' });
      }
      this.input = value;
    }
    ledger() {
      return JSON.stringify({
        schema: 'frankensim.window_ledger.v1',
        totals: { energy_residual_j: 0, boundary_energy_in_j: this.count },
        overall_color: { color: 'green' },
      });
    }
    checkpoint() {
      const runtime = this;
      return {
        owner: runtime, count: this.count, input: this.input,
        halted: this.halted, refusal: this.pendingRefusal,
        free() { runtime.checkpointsFreed += 1; },
      };
    }
    restore(cp) {
      assert.equal(cp.owner, this);
      this.count = cp.count;
      this.input = cp.input;
      this.halted = cp.halted;
      this.pendingRefusal = cp.refusal;
      this.restores += 1;
    }
    free() { this.freed += 1; }
  }
  const port = {
    onmessage: null,
    postMessage(message, transfer = []) {
      if (message.type === 'audio') {
        assert.deepEqual(transfer, message.channels.map((channel) => channel.buffer));
        packets.push({ type: 'audio', channels: message.channels.map((channel) => [...channel]) });
        receivedFrames += message.channels[0].length;
      } else packets.push({ ...message });
    },
    close() { portClosed = true; },
  };
  const self = {
    onmessage: null,
    postMessage(message) { messages.push(message); },
    close() { closed = true; },
  };
  const fetchAsset = options.fetchAsset ?? (async (url) => ({
    ok: true, status: 200, arrayBuffer: async () => new Uint8Array([url.length & 255]).buffer,
  }));
  bootWorker(
    AssemblyRuntimeSession, DRUM_STRIKE_ASSETS, self,
    (url) => { requested.push(url); return fetchAsset(url); },
    { now: () => clock },
    (fn) => { const id = nextTimer++; timers.set(id, fn); return id; },
    (id) => timers.delete(id),
    options.loadWasm ?? (async () => ({ default: async () => {}, WasmRuntime: Runtime })),
  );
  const flush = () => packets.filter((packet) => packet.type === 'flush').at(-1);
  return {
    messages, packets, requested, instances, loads, timers,
    get closed() { return closed; },
    get portClosed() { return portClosed; },
    audio() { return packets.filter((packet) => packet.type === 'audio'); },
    errors() { return messages.filter((message) => message.type === 'error'); },
    init(args = {}) {
      return self.onmessage({ data: { type: 'init', sampleRate: 48000, port, targetMs: 3, ...args } });
    },
    command(name, args = {}, id = 7) {
      return self.onmessage({ data: { type: 'cmd', name, args, id } });
    },
    tick(ms = 4) {
      clock += ms;
      for (const fn of [...timers.values()]) fn();
    },
    level(extra = {}) {
      port.onmessage?.({ data: {
        type: 'level', epoch: flush()?.epoch ?? 0, queuedFrames: 0,
        receivedFrames, playedFrames: 0, underruns: 0, underrunFrames: 0, ...extra,
      } });
    },
    flush,
  };
}

test('generic worker loads declared assets, descriptors and configured native precision', async () => {
  const h = harness();
  await h.init({ autoStrike: false, precision: 'mixed', rungIndex: 2, seedOverride: 42 });
  assert.equal(h.errors().length, 0);
  assert.deepEqual(h.requested, [
    './drum_strike.fsim',
    './head-film-pet-mylar-dupont-matsuzawa1959.fsmatpk',
    './stick-hickory-shagbark-fpl-gtr282.fsmatpk',
    './nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk',
  ]);
  assert.equal(h.loads[0].precision, 'mixed');
  assert.equal(h.loads[0].rungIndex, 2);
  assert.equal(h.loads[0].seed, 42n);
  assert.deepEqual(h.loads[0].lengths, [1, 1, 1]);
  const ready = h.messages.find((message) => message.type === 'ready');
  assert.equal(ready.precision, 'mixed');
  assert.equal(ready.sampleRateHz, 48000);
  assert.equal(ready.substeps, 1);
  assert.equal(ready.descriptor.probes[2].offset, 4);
  assert.equal(ready.inputs[0].name, 'drive');
  assert.deepEqual(ready.chosenRungs, [{ part: 'head', rung: 'modal' }]);
  assert.equal(h.audio().length, 0);
  assert.equal(h.instances[0].count, 0);
  const snapshot = h.messages.find((message) => message.type === 'snapshot');
  assert.deepEqual(snapshot.probes.other, [10, 20]);
  assert.equal(snapshot.ledger.totals.boundary_energy_in_j, 0);
});

test('strike renders native pressure through dynamic offsets and the selected monitor', async () => {
  for (const mode of ['batter', 'resonant', 'split', 'sum']) {
    const h = harness();
    await h.init({ autoStrike: false, monitor: mode });
    h.command('strike');
    assert.equal(h.errors().length, 0);
    assert.equal(h.instances[0].count, 256);
    assert.deepEqual(h.messages.find((message) => message.type === 'strike'), {
      type: 'strike', id: 7, outcome: 'retriggered',
    });
    const channels = h.audio()[0].channels;
    const first = Math.fround(3.5 / 50);
    const second = Math.fround(-1 / 50);
    assert.equal(channels.length, mode === 'split' ? 2 : 1);
    assert.equal(channels[0][0], mode === 'resonant' ? second : mode === 'sum' ? Math.fround(first + second) : first);
    if (mode === 'split') assert.equal(channels[1][0], second);
    const snapshot = h.messages.filter((message) => message.type === 'snapshot').at(-1);
    assert.equal(snapshot.steps, 256);
    assert.equal(snapshot.probes.mb, 131);
    assert.equal(snapshot.probes.mr, -256);
    assert.deepEqual(snapshot.peakPa, [131, 256]);
    h.command('dispose');
  }
});

test('input selection survives retrigger; reset restores the original state and stays silent', async () => {
  const h = harness();
  await h.init({ autoStrike: false });
  h.command('setInput', { name: 'drive', value: 10 });
  h.command('strike');
  const first = h.audio()[0].channels[0];
  assert.equal(first[0], Math.fround(10.5 / 50));
  const packetsBeforeReplay = h.audio().length;
  h.command('strike');
  assert.deepEqual(h.audio()[packetsBeforeReplay].channels[0], first);
  h.command('reset');
  const packetsAfterReset = h.audio().length;
  assert.equal(h.instances[0].count, 0);
  assert.equal(h.instances[0].input, 3);
  for (let i = 0; i < 100; i += 1) { h.tick(50); h.level(); }
  assert.equal(h.audio().length, packetsAfterReset);
  assert.equal(h.instances[0].count, 0);
  h.command('strike');
  assert.equal(h.audio()[packetsAfterReset].channels[0][0], Math.fround(3.5 / 50));
});

test('sink pacing is bounded on suspension and ignores stale pre-reset epochs', async () => {
  const h = harness();
  await h.init();
  const firstCount = h.instances[0].count;
  for (let i = 0; i < 100; i += 1) h.tick(1000);
  assert.equal(h.instances[0].count, firstCount);
  h.level({ queuedFrames: firstCount });
  for (let i = 0; i < 100; i += 1) h.tick(1000);
  assert.ok(h.instances[0].count <= firstCount + 512);
  const stoppedCount = h.instances[0].count;
  h.tick(1_000_000);
  assert.equal(h.instances[0].count, stoppedCount);
  const oldEpoch = h.flush().epoch;
  h.command('strike');
  const strikeCount = h.instances[0].count;
  h.level({ epoch: oldEpoch, queuedFrames: 0 });
  assert.equal(h.instances[0].count, strikeCount);
  h.level();
  assert.ok(h.instances[0].count > strikeCount);
  const stats = h.messages.filter((message) => message.type === 'stats').at(-1);
  assert.equal(typeof stats.queuedMs, 'number');
  assert.equal(stats.monitor, 'batter');
});

test('the two receivers supply the sink clock and conflicting requests refuse before playback', async () => {
  const good = harness({ mechanicsHz: 192000, strides: [4, 4] });
  await good.init({ monitor: 'split' });
  assert.equal(good.messages.find(message => message.type === 'ready').substeps, 4);
  assert.equal(good.audio()[0].channels[1][0], Math.fround(-4 / 50));
  good.command('dispose');
  for (const [strides, substeps] of [[[4, 4], 1], [[2, 4]], [[4, 8]]]) {
    const bad = harness({ mechanicsHz: 192000, strides });
    await bad.init({ substeps });
    assert.equal(bad.errors()[0].code, 'microphone-clock-mismatch');
    assert.equal(bad.instances[0].count, 0);
    assert.equal(bad.audio().length, 0);
    assert.equal(bad.instances[0].freed, 1);
  }
});

test('a partial microphone frame emits neither channel when the third substep refuses', async () => {
  const h = harness({ mechanicsHz: 192000, failAfter: 6 });
  await h.init({ substeps: 4, monitor: 'split' });
  assert.equal(h.messages.find(m => m.type === 'ready').substeps, 4);
  assert.equal(h.errors().length, 1);
  assert.equal(h.errors()[0].code, 'test-refusal');
  assert.equal(h.instances[0].count, 6);
  const [first, second] = h.audio()[0].channels;
  assert.equal(first[0], Math.fround(5 / 50));
  assert.equal(second[0], Math.fround(-4 / 50));
  assert.ok(first.slice(1).every(v => v === 0) && second.slice(1).every(v => v === 0));
  h.command('dispose');
});

test('native partial-block refusal is delivered once, silences the tail and can be reset', async () => {
  const h = harness({ failAfter: 3 });
  await h.init();
  assert.equal(h.errors().length, 1);
  assert.equal(h.errors()[0].code, 'test-refusal');
  const block = h.audio()[0].channels[0];
  assert.ok(block.slice(0, 3).every((value) => value !== 0));
  assert.ok(block.slice(3).every((value) => value === 0));
  assert.equal(h.instances[0].count, 3);
  const count = h.audio().length;
  for (let i = 0; i < 10; i += 1) { h.tick(500); h.level(); }
  assert.equal(h.errors().length, 1);
  assert.equal(h.audio().length, count);
  assert.equal(h.messages.filter((message) => message.type === 'stats').at(-1).halted.code, 'test-refusal');
  h.command('reset');
  assert.equal(h.instances[0].halted, false);
  assert.equal(h.instances[0].count, 0);
  h.command('strike');
  assert.equal(h.errors().length, 2);
  assert.equal(h.errors()[1].code, 'test-refusal');
});

test('invalid commands refuse without replacing the current runtime or its input', async () => {
  const h = harness();
  h.command('strike');
  assert.equal(h.errors()[0].code, 'not_ready');
  await h.init({ autoStrike: false });
  h.command('setInput', { name: 'missing', value: 1 });
  h.command('setInput', { name: 'drive', value: NaN });
  h.command('setMonitor', { mode: 'invented' });
  h.command('unknown');
  assert.deepEqual(h.errors().slice(1).map((error) => error.code), [
    'unknown-input', 'invalid-input-value', 'bad_parameter', 'unknown_command',
  ]);
  assert.ok(h.errors().every((error) => error.id === 7));
  assert.equal(h.instances.length, 1);
  assert.equal(h.instances[0].input, 3);
  h.command('setMonitor', { mode: 'resonant' });
  h.command('strike');
  assert.equal(h.audio()[0].channels[0][0], Math.fround(-1 / 50));
});

test('invalid rate/options and non-pressure probes refuse before audio starts', async () => {
  for (const args of [
    { sampleRate: 44100 }, { fullScalePa: 0 }, { fullScalePa: Number.MIN_VALUE }, { targetMs: Infinity },
    { substeps: 0 }, { substeps: 1.5 }, { substeps: 17 },
    { snapshotHz: 0 }, { monitor: 'invented' }, { packUrls: 'bad' },
  ]) {
    const h = harness();
    await h.init(args);
    assert.equal(h.errors().length, 1);
    assert.equal(h.audio().length, 0);
    assert.equal(h.instances.length, 0);
    assert.equal(h.timers.size, 0);
  }
  // A sealed chamber also reports Pa. Its absolute pressure is not a microphone.
  for (const probe of [{ unit: 'm' }, { kind: 'field-quantity', unit: 'Pa' }]) {
    const h = harness(probe);
    await h.init();
    assert.equal(h.errors()[0].code, 'invalid-audio-probe');
    assert.equal(h.audio().length, 0);
    assert.equal(h.instances[0].freed, 1);
    assert.equal(h.instances[0].checkpointsFreed, 1);
  }
});

test('asset and Wasm loading failures expose stable typed errors', async () => {
  const missing = harness({ fetchAsset: async () => ({ ok: false, status: 404 }) });
  await missing.init();
  assert.equal(missing.errors()[0].code, 'asset_load');
  assert.ok(missing.errors()[0].message.includes('HTTP 404'));
  assert.equal(missing.instances.length, 0);
  const broken = harness({ loadWasm: async () => { throw new Error('module unavailable'); } });
  await broken.init();
  assert.equal(broken.errors()[0].code, 'wasm_load');
  assert.equal(broken.audio().length, 0);
});

test('disposal releases runtime/checkpoint and cannot be undone by a late async init', async () => {
  const ready = harness();
  await ready.init();
  ready.command('dispose');
  assert.equal(ready.instances[0].freed, 1);
  assert.equal(ready.instances[0].checkpointsFreed, 1);
  assert.equal(ready.timers.size, 0);
  assert.equal(ready.closed, true);
  assert.equal(ready.portClosed, true);
  const count = ready.messages.length;
  ready.command('strike');
  ready.level();
  ready.tick();
  assert.equal(ready.messages.length, count);

  let release;
  const delayed = harness({
    fetchAsset: () => new Promise((resolve) => {
      release = () => resolve({ ok: true, status: 200, arrayBuffer: async () => new ArrayBuffer(1) });
    }),
  });
  const loading = delayed.init({ packUrls: [] });
  delayed.command('dispose');
  release();
  await loading;
  assert.equal(delayed.instances.length, 0);
  assert.equal(delayed.messages.some((message) => message.type === 'ready'), false);
  assert.equal(delayed.errors().length, 0);
  assert.equal(delayed.closed, true);
});

test('non-finite Float32 output is refused before reaching the audio sink', async () => {
  const h = harness({ overflow: true });
  await h.init();
  assert.equal(h.errors()[0].code, 'non-finite-audio');
  assert.equal(h.audio().length, 1);
  assert.ok(h.audio()[0].channels[0].every((value) => value === 0));
});
