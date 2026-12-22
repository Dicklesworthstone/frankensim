// Real explorer worker and runtime adapter; only the Wasm boundary is doubled.
// These exercise transport, accepted-state handling and lifecycle, not physics.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { AssemblyRuntimeSession, parseRuntimeRefusal } from '../src/live/assemblyRuntime.mjs';

const source = readFileSync(
  new URL('../public/live/assembly/explorer-worker.js', import.meta.url), 'utf8',
);
const bootWorker = new Function(
  'AssemblyRuntimeSession', 'parseRuntimeRefusal', 'self', 'loadWasm',
  'setTimeout', 'setInterval',
  source.replace(/^import .*;\n/m, '')
    .replace("import('./fs_runtime_wasm.js')", 'loadWasm()'),
);

function deferred() {
  let resolve;
  const promise = new Promise(yes => { resolve = yes; });
  return { promise, resolve };
}

function harness(options = {}) {
  const messages = [], instances = [], loads = [], inputCalls = [];
  let nativeSteps = 0, closed = false, nextId = 1, wasmInitializations = 0;
  const descriptor = {
    schema: 'frankensim.runtime.snapshot_descriptor.v1', total_len: 4,
    probes: [
      { name: 'temperature', index: 0, offset: 2, len: 1, shape: [], unit: 'K', kind: 'thermocouple' },
      { name: 'position_pair', index: 1, offset: 0, len: 2, shape: [2], unit: 'm', kind: 'field-quantity' },
      { name: 'energy', index: 2, offset: 3, len: 1, shape: [], unit: 'J', kind: 'field-quantity' },
    ],
  };
  const refusal = (code, stage, message) => JSON.stringify({ code, stage, message });
  class Runtime {
    constructor(assembly, precision) {
      this.assembly = 'model-' + assembly[0]; this.format = precision;
      this.count = 0; this.time = 0; this.energy = 0;
      this.pending = 10; this.live = 10; this.halted = false; this.refusal = null;
      this.freed = 0; this.checkpointsFreed = 0;
      instances.push(this);
    }
    static load(assembly, packs, lengths, seed) {
      return Runtime.loadWithConfig(assembly, packs, lengths, seed, 'f64');
    }
    static loadWithConfig(assembly, packs, lengths, seed, precision, rungIndex) {
      loads.push({ assembly: [...assembly], packs: [...packs], lengths: [...lengths], seed, precision, rungIndex });
      if (assembly[0] === 255) throw refusal('material-refused', 'load', 'pack does not match the assembly');
      return new Runtime(assembly, precision);
    }
    probes() { return JSON.stringify({ ...descriptor, assembly: this.assembly }); }
    inputs() {
      return JSON.stringify([{
        index: 0, name: 'heater', target: 'body', port: 'thermal', unit: 'W',
        dims: [2, 1, -3, 0, 0, 0], width: 1, default_value: 10,
      }]);
    }
    snapshot_len() { return descriptor.total_len; }
    precision() { return this.format; }
    chosenRungs() { return JSON.stringify([{ part: 'body', rung: 'lumped' }]); }
    time_s() { return this.time; }
    steps() { return BigInt(this.count) + (options.stepBase ?? 0n); }
    is_halted() { return this.halted; }
    take_refusal() { const found = this.refusal; this.refusal = null; return found; }
    set_input_by_name(name, value) {
      inputCalls.push([name, value]);
      if (name !== 'heater') throw refusal('unknown-input', 'input', 'input is not declared');
      this.pending = value;
    }
    step(dt) {
      nativeSteps += 1;
      if (this.halted) throw refusal('runtime-halted', 'step', 'runtime is halted');
      if (options.failAfter !== undefined && this.count >= options.failAfter) {
        this.halted = true;
        this.refusal = refusal('kernel-step-refused', 'step', 'native step refused');
        throw this.refusal;
      }
      this.live = this.pending;
      this.energy += dt * this.live;
      this.time += dt; this.count += 1;
      return this.steps();
    }
    read_probes(out) { out.set([this.count, this.count === 0 ? 0 : -this.count, 300 + this.energy / 10, this.energy]); }
    ledger() {
      return JSON.stringify({
        schema: 'frankensim.window_ledger.v1', steps: this.count,
        totals: { energy_residual_j: 0, boundary_energy_in_j: this.energy },
        overall_color: { color: 'green' },
      });
    }
    checkpoint() {
      const runtime = this;
      return {
        owner: runtime, count: this.count, time: this.time, energy: this.energy,
        pending: this.pending, live: this.live, halted: this.halted, refusal: this.refusal,
        free() { runtime.checkpointsFreed += 1; },
      };
    }
    restore(saved) {
      assert.equal(saved.owner, this);
      for (const key of ['count', 'time', 'energy', 'pending', 'live', 'halted', 'refusal']) {
        this[key] = saved[key];
      }
    }
    free() { this.freed += 1; }
  }
  const self = {
    onmessage: null,
    postMessage(message, transfer = []) {
      messages.push(structuredClone(message, { transfer }));
    },
    close() { closed = true; },
  };
  const background = () => { throw new Error('explorer must not schedule background stepping'); };
  bootWorker(AssemblyRuntimeSession, parseRuntimeRefusal, self, async () => {
    await options.beforeWasm;
    if (options.wasmFailure) throw new Error('Wasm module unavailable');
    return { default: async () => { wasmInitializations += 1; }, WasmRuntime: Runtime };
  }, background, background);
  const send = async (type, fields = {}, id = nextId++) => {
    await self.onmessage({ data: { id, type, ...fields } });
    return messages.findLast(message => message.id === id);
  };
  return {
    send, messages, instances, loads, inputCalls,
    init(fields = {}, id) {
      return send('init', {
        assembly: new Uint8Array([1, 2]), packs: [new Uint8Array([3, 4]), new Uint8Array([5])],
        ...fields,
      }, id);
    },
    get nativeSteps() { return nativeSteps; },
    get closed() { return closed; },
    get wasmInitializations() { return wasmInitializations; },
  };
}

test('loads a non-audio assembly and exposes dynamic descriptors and exact native options', async () => {
  const h = harness();
  const ready = await h.init({ options: { precision: 'mixed', rungIndex: 2, seedOverride: 42 } });
  assert.equal(ready.ok, true);
  assert.equal(ready.result.inputs[0].name, 'heater');
  assert.equal(ready.result.descriptor.probes[0].offset, 2);
  assert.equal(ready.result.descriptor.probes[1].len, 2);
  assert.equal(ready.result.precision, 'mixed');
  assert.deepEqual(ready.result.chosenRungs, [{ part: 'body', rung: 'lumped' }]);
  assert.deepEqual(h.loads[0], {
    assembly: [1, 2], packs: [3, 4, 5], lengths: [2, 1], seed: 42n,
    precision: 'mixed', rungIndex: 2,
  });
  assert.equal(ready.result.state.timeS, 0);
  assert.equal(ready.result.state.steps, '0');
  assert.equal(ready.result.state.halted, false);
  assert.ok(ready.result.state.probes instanceof Float64Array);
  assert.deepEqual([...ready.result.state.probes], [0, 0, 300, 0]);
  assert.equal(h.nativeSteps, 0);
  await Promise.resolve();
  assert.equal(h.nativeSteps, 0);
});

test('only an explicit bounded step advances the clock; returned probes remain reusable', async () => {
  const h = harness({ stepBase: 9007199254740993n });
  const ready = await h.init();
  assert.equal(ready.result.state.steps, '9007199254740993');
  const first = await h.send('step', { dtS: 0.125, count: 2, traceOffsets: [2, 1, 0, 3] });
  assert.equal(first.ok, true);
  assert.deepEqual(first.result.trace, [[0.125, 300.125, -1, 1, 1.25], [0.25, 300.25, -2, 2, 2.5]]);
  assert.equal(first.result.timeS, 0.25);
  assert.equal(first.result.steps, '9007199254740995');
  assert.deepEqual([...first.result.probes], [2, -2, 300.25, 2.5]);
  assert.equal(first.result.ledger.totals.boundary_energy_in_j, 2.5);
  const second = await h.send('step', { dtS: 0.125, count: 1 });
  assert.equal(second.ok, true);
  assert.equal(second.result.trace, undefined);
  assert.equal(second.result.timeS, 0.375);
  assert.deepEqual([...first.result.probes], [2, -2, 300.25, 2.5]);
  assert.deepEqual([...ready.result.state.probes], [0, 0, 300, 0]);
  assert.equal(h.nativeSteps, 3);
});

test('invalid step duration or count is refused before any native step', async () => {
  const h = harness();
  await h.init();
  for (const dtS of [0, -0.1, NaN, Infinity, '0.1']) {
    const reply = await h.send('step', { dtS, count: 1 });
    assert.equal(reply.ok, false);
    assert.equal(reply.error.code, 'invalid-dt');
  }
  for (const count of [0, -1, 129, 1.5, NaN, Infinity, '2']) {
    const reply = await h.send('step', { dtS: 0.1, count });
    assert.equal(reply.ok, false);
    assert.equal(reply.error.code, 'invalid-step-count');
  }
  for (const traceOffsets of [[-1], [4], [0.5], Array(9).fill(0), '0']) {
    const reply = await h.send('step', { dtS: 0.1, traceOffsets });
    assert.equal(reply.error.code, 'invalid-trace');
  }
  assert.equal(h.nativeSteps, 0);
  assert.equal(h.instances[0].time, 0);
  const maximum = await h.send('step', { dtS: 0.125, count: 128 });
  assert.equal(maximum.ok, true);
  assert.equal(maximum.result.steps, '128');
});

test('live input is staged until stepping and reset restores the native defaults without advancing', async () => {
  const h = harness();
  await h.init();
  const staged = await h.send('setInput', { name: 'heater', value: 20 });
  assert.equal(staged.ok, true);
  assert.equal(staged.result.timeS, 0);
  assert.deepEqual([...staged.result.probes], [0, 0, 300, 0]);
  assert.equal(h.instances[0].pending, 20);
  assert.equal(h.instances[0].live, 10);
  const stepped = await h.send('step', { dtS: 0.25, count: 1 });
  assert.equal(stepped.result.ledger.totals.boundary_energy_in_j, 5);
  assert.equal(h.instances[0].live, 20);
  const invalid = await h.send('setInput', { name: 'heater', value: Infinity });
  assert.equal(invalid.ok, false);
  assert.deepEqual(h.inputCalls, [['heater', 20]]);
  const unknown = await h.send('setInput', { name: 'missing', value: 1 });
  assert.equal(unknown.error.code, 'unknown-input');
  assert.equal(h.instances[0].pending, 20);
  const reset = await h.send('reset');
  assert.equal(reset.ok, true);
  assert.equal(reset.result.timeS, 0);
  assert.equal(reset.result.steps, '0');
  assert.deepEqual([...reset.result.probes], [0, 0, 300, 0]);
  assert.equal(h.instances[0].pending, 10);
  assert.equal(h.instances[0].live, 10);
  assert.equal(h.nativeSteps, 1);
  const defaultStep = await h.send('step', { dtS: 0.25, count: 1 });
  assert.equal(defaultStep.result.ledger.totals.boundary_energy_in_j, 2.5);
});

test('a refused batch returns its accepted prefix and reset recovers the halted runtime', async () => {
  const h = harness({ failAfter: 3 });
  await h.init();
  const reply = await h.send('step', { dtS: 0.125, count: 8, traceOffsets: [3] });
  assert.equal(reply.ok, false);
  assert.deepEqual(reply.state.trace, [[0.125, 1.25], [0.25, 2.5], [0.375, 3.75]]);
  assert.deepEqual(reply.error, { code: 'kernel-step-refused', stage: 'step', message: 'native step refused' });
  assert.equal(reply.state.timeS, 0.375);
  assert.equal(reply.state.steps, '3');
  assert.equal(reply.state.halted, true);
  assert.deepEqual([...reply.state.probes], [3, -3, 300.375, 3.75]);
  assert.equal(reply.state.ledger.totals.boundary_energy_in_j, 3.75);
  assert.equal(h.nativeSteps, 4);
  const reset = await h.send('reset');
  assert.equal(reset.ok, true);
  assert.equal(reset.result.halted, false);
  assert.equal(reset.result.trace, undefined);
  assert.equal(reset.result.timeS, 0);
  const next = await h.send('step', { dtS: 0.125, count: 1 });
  assert.equal(next.ok, true);
  assert.equal(next.result.steps, '1');
});

test('invalid replacement and native load refusal preserve the current accepted run', async () => {
  const h = harness();
  const early = await h.send('step', { dtS: 0.1, count: 1 });
  assert.equal(early.error.code, 'not-ready');
  await h.init();
  const prior = await h.send('step', { dtS: 0.125, count: 2 });
  const invalid = await h.init({ assembly: [1, 2] });
  assert.equal(invalid.error.code, 'invalid-assembly');
  const badPacks = await h.init({ packs: [new Uint8Array([3]), [4]] });
  assert.equal(badPacks.error.code, 'invalid-packs');
  const failed = await h.init({ assembly: new Uint8Array([255]) });
  assert.equal(failed.error.code, 'material-refused');
  assert.equal(h.instances[0].freed, 0);
  assert.equal(h.instances[0].time, prior.result.timeS);
  const next = await h.send('step', { dtS: 0.125, count: 1 });
  assert.equal(next.ok, true);
  assert.equal(next.result.timeS, 0.375);
});

test('unsafe native option coercions and oversized pack lists are refused before load', async () => {
  const h = harness();
  for (const [options, code] of [
    [null, 'invalid-options'],
    [[], 'invalid-options'],
    [{ precision: 'fast' }, 'invalid-precision'],
    [{ rungIndex: -1 }, 'invalid-rung'],
    [{ rungIndex: 2 ** 32 }, 'invalid-rung'],
    [{ rungIndex: 1.5 }, 'invalid-rung'],
    [{ seedOverride: 9007199254740992 }, 'invalid-seed'],
    [{ seedOverride: -1n }, 'invalid-seed'],
    [{ seedOverride: 1n << 64n }, 'invalid-seed'],
    [{ seedOverride: '42' }, 'invalid-seed'],
  ]) {
    const reply = await h.init({ options });
    assert.equal(reply.ok, false);
    assert.equal(reply.error.code, code);
  }
  const excessive = await h.init({ packs: Array.from({ length: 129 }, () => new Uint8Array([1])) });
  assert.equal(excessive.error.code, 'invalid-packs');
  assert.equal(h.loads.length, 0);
  assert.equal(h.nativeSteps, 0);
  const maximumSeed = await h.init({ options: { seedOverride: 0xffffffffffffffffn } });
  assert.equal(maximumSeed.ok, true);
  assert.equal(h.loads[0].seed, 0xffffffffffffffffn);
});

test('later init wins a shared asynchronous load and replacement frees the previous runtime', async () => {
  const gate = deferred(), h = harness({ beforeWasm: gate.promise });
  const oldInit = h.init({ assembly: new Uint8Array([1]) });
  const newInit = h.init({ assembly: new Uint8Array([2]) });
  gate.resolve();
  const [oldReply, newReply] = await Promise.all([oldInit, newInit]);
  assert.equal(oldReply.ok, false);
  assert.equal(oldReply.error.code, 'superseded');
  assert.equal(newReply.ok, true);
  assert.equal(newReply.result.descriptor.assembly, 'model-2');
  assert.equal(h.wasmInitializations, 1);
  const previous = h.instances.findLast(runtime => runtime.freed === 0);
  const replaced = await h.init({ assembly: new Uint8Array([3]) });
  assert.equal(replaced.ok, true);
  assert.equal(previous.freed, 1);
  assert.equal(previous.checkpointsFreed, 1);
  assert.equal(h.wasmInitializations, 1);
  assert.equal(h.nativeSteps, 0);
});

test('dispose frees the runtime once and a late init cannot revive it', async () => {
  const loaded = harness();
  await loaded.init();
  const disposed = await loaded.send('dispose');
  assert.equal(disposed.ok, true);
  assert.equal(loaded.instances[0].freed, 1);
  assert.equal(loaded.instances[0].checkpointsFreed, 1);
  assert.equal(loaded.nativeSteps, 0);
  assert.equal(loaded.closed, true);

  const gate = deferred(), h = harness({ beforeWasm: gate.promise });
  const pending = h.init();
  const disposal = await h.send('dispose');
  assert.equal(disposal.ok, true);
  const messageCount = h.messages.length;
  gate.resolve();
  await pending;
  assert.equal(h.messages.length, messageCount);
  assert.ok(h.instances.every(runtime => runtime.freed === 1));
  assert.equal(h.nativeSteps, 0);
  assert.equal(h.closed, true);
});

test('Wasm load errors and unknown commands retain correlated typed refusals', async () => {
  const h = harness({ wasmFailure: true });
  const failed = await h.init({}, 41);
  assert.equal(failed.id, 41);
  assert.equal(failed.ok, false);
  assert.equal(failed.error.code, 'wasm_load');
  assert.match(failed.error.message, /Wasm module unavailable/);
  assert.equal(h.instances.length, 0);
  const ready = harness();
  await ready.init();
  const unknown = await ready.send('run-forever', {}, 67);
  assert.equal(unknown.id, 67);
  assert.equal(unknown.ok, false);
  assert.equal(unknown.error.code, 'unknown-command');
  assert.equal(ready.nativeSteps, 0);
});
