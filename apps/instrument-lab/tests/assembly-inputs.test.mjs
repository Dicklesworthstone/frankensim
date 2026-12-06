import test from 'node:test';
import assert from 'node:assert/strict';
import { mountAssemblyInputs } from '../src/live/assemblyInputs.mjs';

class Element {
  constructor(tag, document) {
    this.tagName = tag; this.ownerDocument = document; this.children = [];
    this.attributes = new Map(); this.listeners = new Map();
    this.value = ''; this.disabled = false; this.min = ''; this.max = '';
    this._text = '';
  }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text + this.children.map(child => child.textContent).join(' '); }
  set innerHTML(_value) { throw new Error('HTML parsing is forbidden for input descriptors'); }
  append(...children) { for (const child of children) { child.parent = this; this.children.push(child); } }
  remove() { this.parent.children = this.parent.children.filter(child => child !== this); }
  setAttribute(name, value) { this.attributes.set(name, value); }
  getAttribute(name) { return this.attributes.get(name); }
  removeAttribute(name) { this.attributes.delete(name); }
  addEventListener(type, handler) {
    if (!this.listeners.has(type)) this.listeners.set(type, new Set());
    this.listeners.get(type).add(handler);
  }
  removeEventListener(type, handler) { this.listeners.get(type)?.delete(handler); }
  async fire(type, event = {}) {
    await Promise.all([...this.listeners.get(type) ?? []].map(handler => handler(event)));
  }
}

function descendants(node, tag) {
  return node.children.flatMap(child => [
    ...(child.tagName === tag ? [child] : []), ...descendants(child, tag),
  ]);
}

function mount(setInput = async () => {}, inputs = [descriptor()], callbacks) {
  const document = { createElement: tag => new Element(tag, document) };
  const host = document.createElement('main');
  const controls = mountAssemblyInputs(host, { ready: { inputs }, setInput }, callbacks);
  return { host, controls, fields: descendants(host, 'input') };
}

function descriptor(patch = {}) {
  return {
    index: 0, name: 'load', target: 'body', port: 'mechanics',
    unit: 'N', dims: [1, 1, -2, 0, 0, 0], width: 1, default_value: 10, ...patch,
  };
}

function deferred() {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

test('declared names, units and targets are text; numeric controls have no invented ranges', () => {
  const { host, fields: [input] } = mount(undefined, [descriptor({
    name: '<img src=x onerror=alert(1)>', target: '<body>', unit: 'N',
  })]);
  assert.match(host.textContent, /<img src=x onerror=alert\(1\)> \(N\)/);
  assert.match(host.textContent, /<body>\.mechanics/);
  assert.match(host.textContent, /next simulation step/);
  assert.equal(input.type, 'number');
  assert.equal(input.step, 'any');
  assert.equal(input.min, '');
  assert.equal(input.max, '');
  assert.equal(input.value, '10');
  const label = descendants(host, 'label')[0];
  assert.equal(label.htmlFor, input.id);
  assert.match(input.getAttribute('aria-describedby'), /details.*status/);
});

test('a change sends the finite signed value and waits for acceptance before another edit', async () => {
  const request = deferred();
  const sent = [], applied = [];
  const { host, fields: [input] } = mount(
    (name, value) => { sent.push([name, value]); return request.promise; },
    undefined,
    { onApplied: (...values) => applied.push(values) },
  );
  input.value = '-4.5';
  const pending = input.fire('change');
  assert.deepEqual(sent, [['load', -4.5]]);
  assert.equal(input.disabled, true);
  assert.match(host.textContent, /Applying/);
  await input.fire('change');
  assert.equal(sent.length, 1);
  request.resolve();
  await pending;
  assert.equal(input.disabled, false);
  assert.equal(input.value, '-4.5');
  assert.deepEqual(applied, [['load', -4.5]]);
  assert.match(host.textContent, /Accepted/);
});

test('native refusal restores the last accepted value and reports the reason', async () => {
  const refused = [];
  const { host, fields: [input] } = mount(
    async (_name, value) => { if (value === 9) throw new Error('outside the material chart'); },
    undefined,
    { onRefusal: (...values) => refused.push(values) },
  );
  input.value = '6';
  await input.fire('change');
  input.value = '9';
  await input.fire('change');
  assert.equal(input.value, '6');
  assert.equal(input.disabled, false);
  assert.equal(input.getAttribute('aria-invalid'), 'true');
  assert.match(host.textContent, /Not applied: outside the material chart/);
  assert.deepEqual(refused, [['load', 'outside the material chart']]);
});

test('blank and nonfinite edits never reach the runtime; Enter applies a valid zero', async () => {
  const sent = [];
  const { host, fields: [input] } = mount(async (name, value) => { sent.push([name, value]); });
  for (const invalid of ['', '   ', 'NaN', 'Infinity', '-Infinity', '1e999']) {
    input.value = invalid;
    await input.fire('change');
    assert.equal(input.value, '10');
    assert.match(host.textContent, /Enter a finite number/);
  }
  assert.deepEqual(sent, []);
  input.value = '0';
  let prevented = false;
  await input.fire('keydown', { key: 'Enter', preventDefault() { prevented = true; } });
  assert.equal(prevented, true);
  assert.deepEqual(sent, [['load', 0]]);
  assert.equal(input.getAttribute('aria-invalid'), undefined);
});

test('unsupported widths and absent finite defaults show disabled reasons', async () => {
  const sent = [];
  const { host, fields } = mount(async (...values) => { sent.push(values); }, [
    descriptor({ width: 3 }), descriptor({ name: 'unavailable', default_value: null }),
  ]);
  for (const input of fields) {
    assert.equal(input.disabled, true);
    await input.fire('change');
  }
  assert.match(host.textContent, /width 3; only scalar/);
  assert.match(host.textContent, /no finite default value/);
  assert.equal(fields[1].value, '');
  assert.deepEqual(sent, []);
  assert.match(mount(undefined, []).host.textContent, /no interactive inputs/);
});

test('reset returns to defaults without native writes and ignores older pending acknowledgements', async () => {
  const request = deferred(), sent = [], applied = [];
  const { host, controls, fields: [input] } = mount(
    (name, value) => { sent.push([name, value]); return request.promise; },
    undefined, { onApplied: (...values) => applied.push(values) },
  );
  input.value = '42';
  const pending = input.fire('change');
  controls.resetToDefaults();
  assert.equal(input.value, '10');
  assert.equal(input.disabled, false);
  request.resolve();
  await pending;
  assert.equal(input.value, '10');
  assert.match(host.textContent, /Default value/);
  assert.deepEqual(sent, [['load', 42]]);
  assert.deepEqual(applied, []);
});

test('disposal removes controls and listeners and ignores a pending refusal', async () => {
  const request = deferred(), refused = [];
  const { host, controls, fields: [input] } = mount(
    () => request.promise, undefined, { onRefusal: (...values) => refused.push(values) },
  );
  input.value = '20';
  const pending = input.fire('change');
  controls.dispose();
  controls.dispose();
  controls.resetToDefaults();
  assert.equal(host.children.length, 0);
  assert.equal(input.listeners.get('change').size, 0);
  assert.equal(input.listeners.get('keydown').size, 0);
  request.reject(new Error('disposed'));
  await pending;
  assert.deepEqual(refused, []);
});
