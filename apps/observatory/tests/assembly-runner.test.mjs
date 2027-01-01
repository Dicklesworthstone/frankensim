import {test} from 'node:test';
import assert from 'node:assert/strict';
import {access, mkdtemp, readdir, readFile, rm, stat, writeFile} from 'node:fs/promises';
import {constants, existsSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {basename, dirname, isAbsolute, join, resolve} from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {parseVTK, parseVTU} from '../import-vtu.mjs';
import {createObservatory} from '../server.mjs';
import {
  ASSEMBLY_GALLERY,
  ASSEMBLY_LIMITS,
  GEOMETRY_STUDIES,
  UNCERTAINTY_STUDIES,
  balanceFrequency,
  conditionInsulation,
  elevatorVariant,
  fixedFaceSlab,
  galleryCatalog,
  galleryEntry,
  plateSensitivityStudy,
  readAssemblyFile,
  readAssemblyRequest,
  readGalleryUncertainty,
  readSourceDesign,
  selectedGeometry,
  springTrial,
  sourceInputs,
  staticTubes,
  trialValues,
  changeInput,
  changePrecision,
} from '../assembly-gallery.mjs';
import {readAnalysisReport, readProbabilityStudy, readStartupPair} from '../analysis-data.mjs';
import {readFinBundle, readFinGrid, readImport} from '../import-files.mjs';
import {readFanStudy, fanCSV, fixedFan} from '../fan-network.mjs';
import {compareMeshField, matchesCoolingSample, matchesSizingObservation, validateMeshSnapshot} from '../mesh-data.mjs';
import {recordTransient, refinedSources, transientPlan} from '../assembly-runtime.mjs';
import {audioRate, finalTrials, parseCSV, peakDifferences, stepDifferences, toCSV, validateSnapshot} from '../protocol.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(here, '../../..');
const nativeOnly = {skip: process.platform === 'win32'};
const exeExt = process.platform === 'win32' ? '.exe' : '';

function resolveRealCli() {
  if (process.env.OBSERVATORY_CLI) return resolve(process.env.OBSERVATORY_CLI);
  const candidates = [
    join(repoRoot, 'target/release/frankensim' + exeExt),
    join(repoRoot, 'target/debug/frankensim' + exeExt),
  ];
  for (const candidate of candidates) {
    if (existsSync(candidate)) return resolve(candidate);
  }
  return null;
}

const realCli = resolveRealCli();

async function start(t, options = {}) {
  const app = createObservatory({
    engine: '/nonexistent/observatory-heater',
    cli: '/nonexistent/frankensim',
    repoRoot,
    ...options,
  });
  await new Promise(r => app.server.listen(0, '127.0.0.1', r));
  t.after(() => app.shutdown());
  const url = 'http://127.0.0.1:' + app.server.address().port;
  const status = await (await fetch(url + '/api/status')).json();
  const post = (path, data, opts = {}) => fetch(url + path, {
    method: 'POST',
    ...opts,
    headers: {
      'Content-Type': 'application/json',
      'x-observatory-token': status.token,
      ...opts.headers,
    },
    body: JSON.stringify(data),
  });
  return {
    ...app,
    url,
    status,
    post,
    runAssembly: (payload, opts = {}) => post('/api/assembly/run', payload, opts),
    statusNow: async () => (await fetch(url + '/api/status')).json(),
  };
}

async function until(predicate, message) {
  const end = Date.now() + 3000;
  do {
    if (await predicate()) return;
    await new Promise(r => setTimeout(r, 10));
  } while (Date.now() < end);
  assert.fail(message);
}

const syntheticExplain = JSON.stringify({
  schema: 'frankensim.cli.result.v1',
  command: 'explain',
  status: 'ok',
  run: 'a'.repeat(64),
  plan_hash: 'b'.repeat(64),
  stages_completed: 6,
  probe_series: {
    schema: 'frankensim.cli.assembly-probe-series.v1',
    analysis: 'transient',
    probes: [
      {name: 'disp', kind: 'displacement', unit: 'm', count: 2, final: 0.05, peak: 0.05, values: [0, 0.05]},
    ],
  },
}) + '\n';

async function testDirectory(t) {
  const dir = await mkdtemp(join(tmpdir(), 'observatory-assembly-test-'));
  // Network scratch can briefly report ENOTEMPTY after the child exits.
  // Let the existing cleanup retry before it fails ahead of server shutdown.
  t.after(() => rm(dir, {recursive: true, force: true, maxRetries: 3}));
  return dir;
}

async function cliFixture(t, body) {
  const dir = await testDirectory(t);
  const path = join(dir, 'fixture.mjs');
  const receipt = join(dir, 'received.json');
  const source = [
    '#!/usr/bin/env node',
    "import {readFileSync, renameSync, writeFileSync} from 'node:fs';",
    'const args = process.argv.slice(2);',
    'const receipt = ' + JSON.stringify(receipt) + ';',
    'const explainOut = ' + JSON.stringify(syntheticExplain) + ';',
    body,
  ].join('\n');
  await writeFile(path, source, {mode: 0o700});
  return {path, receipt};
}

test('tracked assembly gallery covers every examples/assemblies/*.fsim file, kitchen description and pinned pack', async () => {
  const ids = new Set();
  for (const entry of ASSEMBLY_GALLERY) {
    assert.ok(!ids.has(entry.id), `duplicate gallery id: ${entry.id}`);
    ids.add(entry.id);
    assert.ok(entry.analyses.includes(entry.defaultAnalysis), `${entry.id} defaultAnalysis not in analyses`);
    assert.equal(galleryEntry(entry.id), entry);
    const file = new File([await readFile(resolve(repoRoot, entry.file))], 'renamed.fsim');
    const draft = await readAssemblyFile(file);
    assert.equal(draft.entry, entry);
    assert.equal(draft.source, await file.text());
    assert.equal(draft.analysis, entry.defaultAnalysis);
    for (const rel of [entry.file, ...entry.materials, ...entry.interfaces]) {
      const abs = resolve(repoRoot, rel);
      await access(abs, constants.R_OK);
      assert.ok((await stat(abs)).isFile(), `expected file: ${rel}`);
    }
  }
  const kitchens = 'data/kitchens/descriptions';
  const files = (await readdir(join(repoRoot, 'examples/assemblies'))).map(name => 'examples/assemblies/' + name);
  for (const family of await readdir(join(repoRoot, kitchens), {withFileTypes:true})) {
    if (!family.isDirectory()) continue;
    const dir = kitchens + '/' + family.name;
    for (const name of await readdir(join(repoRoot, dir))) files.push(dir + '/' + name);
  }
  assert.deepEqual(ASSEMBLY_GALLERY.map(e => e.file).sort(), files.filter(f => f.endsWith('.fsim')).sort());
  const catalog = galleryCatalog();
  assert.equal(catalog.length, ASSEMBLY_GALLERY.length);
  for (const item of catalog) {
    assert.equal(Object.hasOwn(item, 'materials'), false);
    assert.equal(Object.hasOwn(item, 'interfaces'), false);
  }
});

test('G0 fixed-face control changes only the two slab boundary tolerances', async () => {
  const source = await readFile(resolve(repoRoot, galleryEntry('srm1453_slab').file), 'utf8');
  const fixed = fixedFaceSlab(source);
  const withoutBounds = text => text.split('\n').filter(line => !line.includes('(envelope boundary-conditions'));
  assert.deepEqual(withoutBounds(fixed), withoutBounds(source));
  assert.deepEqual(fixed.split('\n').filter(line => line.includes('(envelope boundary-conditions')), [
    '  (envelope boundary-conditions :target "environment.ambient-temp" :half-width 0.05K :source "fixed faces, varying ambient")',
  ]);
  for (const changed of [fixed, source.replace('srm1453_slab', 'other'), source.replace('0.05K', '0.06K')]) {
    assert.throws(() => fixedFaceSlab(changed), /layout changed/);
  }
});

test('Otis edits isolate the leaf or pawl and preserve the cut, fall limit and initial rope tie', async () => {
  const entry = galleryEntry('elevator');
  const source = await readFile(resolve(repoRoot, entry.file), 'utf8');
  const noLeaf = elevatorVariant(source, 'no-leaf');
  assert.equal(noLeaf, source.replace(' :stiffness 0.05N*m/rad :rest 0rad', ''));
  const noPawl = elevatorVariant(source, 'no-pawl');
  assert.ok(noPawl.startsWith(source.slice(0, source.indexOf('  (part "pawl"'))));
  assert.doesNotMatch(noPawl, /"pawl"|"turn"|hertz-contact/);
  assert.match(noPawl, /:kind rope :a "platform" :b "fitting"/);
  const [, y, z] = noPawl.match(/:point \(0m (\S+)m (\S+)m\)/);
  assert.ok(Math.abs(Math.hypot(Number(y), Number(z)) - 0.005) < 1e-16 && Number(y) > 0);
  assert.ok(Math.abs(Number(z) - 2.5655532281433635e-7) < 1e-16); // Initial retract closure.
  assert.equal(readAssemblyRequest({id: entry.id, source: noPawl}).source, noPawl);
  assert.throws(() => elevatorVariant(noLeaf, 'no-pawl'), /layout changed/);
  assert.throws(() => elevatorVariant(source.replace(':orientation (1 0 0 0)', ':orientation (0 1 0 0)'), 'no-pawl'), /layout changed/);
});

test('assembly request admission enforces allow-list, analysis modes, bounds and forbids path/flag injection', () => {
  const ok = readAssemblyRequest({id: 'forced_oscillator', analysis: 'modal'});
  assert.equal(ok.entry.id, 'forced_oscillator');
  assert.equal(ok.analysis, 'modal');
  assert.equal(ok.source, null);

  const def = readAssemblyRequest({id: 'srm1453_slab'});
  assert.equal(def.analysis, 'stationary');

  const edited = readAssemblyRequest({id: 'forced_oscillator', source: '(assembly "forced_oscillator")'});
  assert.equal(edited.source, '(assembly "forced_oscillator")');

  for (const bad of [
    null,
    [],
    {id: '../../etc/passwd'},
    {id: 'nonexistent_assembly'},
    {id: 'srm1453_slab', analysis: 'transient'},
    {id: 'forced_oscillator', analysis: 'bogus'},
    {id: 'forced_oscillator', cli: '/bin/sh'},
    {id: 'forced_oscillator', materials: ['/tmp/evil.fsmcdpk']},
    {id: 'forced_oscillator', interfaces: ['/tmp/evil.fsintpk']},
    {id: 'forced_oscillator', path: '/etc/passwd'},
    {id: 'forced_oscillator', source: '   '},
    {id: 'forced_oscillator', source: '(assembly "x"\0)'},
    {id: 'forced_oscillator', source: 'a'.repeat(ASSEMBLY_LIMITS.bytes + 1)},
  ]) {
    assert.throws(() => readAssemblyRequest(bad), JSON.stringify(bad));
  }
});

test('assembly files use only the declared gallery ID and reject invalid source bytes', async () => {
  const source = '; (assembly "elevator")\r\n(assembly "servo_mass"\n)';
  const file = data => new File([data], 'forced_oscillator.fsim');
  const draft = await readAssemblyFile(file(source));
  assert.equal(draft.entry.id, 'servo_mass');
  assert.equal(draft.source, source);
  for (const invalid of ['', '; (assembly "servo_mass")', '(assembly "../../servo_mass")', '(assembly "no_such_model")'])
    await assert.rejects(readAssemblyFile(file(invalid)), /gallery/);
  await assert.rejects(readAssemblyFile(file(source + '\0')), /NUL/);
  await assert.rejects(readAssemblyFile(file(Uint8Array.of(255))), /UTF-8/);
  await assert.rejects(readAssemblyFile({size:ASSEMBLY_LIMITS.bytes + 1}), /KiB/);
});

test('browser G0 fixed schedules respect probe rates, comments, controller rates and sample limits', async () => {
  const load = id => readFile(resolve(repoRoot, galleryEntry(id).file), 'utf8');
  const arm = await load('articulated_arm_7dof');
  assert.deepEqual(transientPlan('; (time-plan :dt 3s)\n' + arm), {dt:0.001, steps:500, stride:5, hz:200});
  assert.equal(transientPlan(await load('servo_mass')).stride, 1);
  assert.equal(transientPlan(await load('drum_strike')).steps, 240);
  const film = await load('diaphragm_pressure_step');
  assert.equal(transientPlan(film).micStride, 4);
  assert.equal(transientPlan(film.replaceAll('48000Hz','48kHz')).micStride, 4);
  assert.throws(() => transientPlan(film.replace('48000Hz', '24000Hz')), /common microphone/);
  assert.throws(() => transientPlan(film.replace('0.032s', '0.0000625s').replaceAll('48000Hz', '24000Hz')), /frame boundary/);
  assert.throws(() => transientPlan(arm.replace('0.5s', '0.5001s')), /whole number/);
  assert.throws(() => transientPlan(arm.replace('0.5s', '60s')), /50,000/);
  assert.throws(() => transientPlan(arm.replaceAll('200Hz', '800Hz')), /whole number/);
  assert.throws(() => transientPlan(arm.replace('200Hz', '100Hz')), /all probes/);
  assert.throws(() => transientPlan(arm.replace(':dt ', ':dt-initial ')), /fixed/);
});

test('browser G0 fixed schedules normalize SI prefixes and keyword order without weakening limits', async () => {
  const source = await readFile(resolve(repoRoot, galleryEntry('forced_oscillator').file), 'utf8');
  const plan = spec => transientPlan(source.replace(/\(time-plan [^)]+\)/, '(time-plan ' + spec + ')'));
  const fixed = ':sample-rate 1kHz :dt 1000us :horizon 50ms';
  assert.deepEqual(plan(fixed), transientPlan(source));
  assert.deepEqual(plan(fixed.replace('1000us', '1000µs')), plan(fixed));
  assert.deepEqual(plan(':dt 1000000ns :scheme explicit :sample-rate 0.001MHz :horizon 5e-2s'), plan(fixed));
  for (const extra of [' :dt 0.001s', ' :dt-min 1us', ' :order 2', ' :other 1']) {
    assert.throws(() => plan(fixed + extra), /fixed/);
  }
  for (const bad of ['1Hz', '1MS', '0ms', 'NaNs', '1e500ms', '1']) {
    assert.throws(() => plan(fixed.replace('1000us', bad)), /positive/);
  }
  assert.throws(() => plan(fixed.replace('1kHz', '1mHz')), /whole number|sample boundary/);
  assert.throws(() => plan(fixed.replace('50ms', '60000ms')), /50,000/);
  assert.throws(() => transientPlan(source.replace('1000Hz)', '0.5kHz)')), /all probes/);
});

test('browser G0 precision edits retain comments, strings, nested expressions and line endings', () => {
  const head = '; (precision mixed)\r\n(assembly "a" (version 1)';
  const tail = ' (note "a ; (precision f32)" (precision mixed)))';
  const original = head + tail;
  assert.equal(changePrecision(original, 'f32'), head + ' (precision f32)' + tail);
  const edited = head + ' (precision ; keep this\r\n f32)' + tail;
  assert.equal(changePrecision(edited, 'mixed'), edited.replace(' f32)', ' mixed)'));
  assert.throws(() => changePrecision(original, 'f16'), /precision/);
  assert.throws(() => changePrecision(head + ' (precision f32) (precision f64))', 'mixed'), /precision/);
  assert.throws(() => changePrecision(head + ' (precision f32 mixed))', 'f64'), /precision/);
});

test('browser G0 largest differences need identical clocks and unique named units, retaining the first tie', () => {
  const series = (label, unit, values = [2, 1, 0]) => ({label, unit, values});
  const a = {time_s:[0, 1, 2], series:[series('x','m'), series('v','m/s'), series('x','mm'), series('y','m')]};
  const b = {time_s:[0, 1, 2], series:[series('v','m/s'), series('x','m',[1, 3, -2]),
    series('y','m'), series('y','m'), series('x','cm')]};
  assert.deepEqual(peakDifferences(a, b), [
    {currentIndex:0, index:1, magnitude:2}, {currentIndex:1, index:0, magnitude:0},
  ]);
  assert.equal(peakDifferences(a, {...b, time_s:[0, 1 + Number.EPSILON, 2]}), null);
  assert.equal(peakDifferences(a, {...b, time_s:[0, 1]}), null);
  // Both inputs can reach the snapshot magnitude limit with opposite signs.
  const limit = value => ({time_s:[0, 1], series:[series('x','m',[0, value])]});
  assert.equal(peakDifferences(limit(1e100), limit(-1e100))[0].magnitude, 2e100);
});

test('browser G0 input edits preserve unrelated sources and require a unique matching SI declaration', () => {
  const decl = '(source "push" :part "mass" :port "mechanics" :history (constant 10N))';
  const prefix = '; ' + decl + '\n' + decl.replace('push', 'other') + '\n';
  const source = prefix + decl;
  const inputs = [{name:'push', target:'mass', port:'mechanics', width:1, unit:'N', default_value:10}];
  const [input] = sourceInputs(source, inputs);
  assert.equal(changeInput(source, input, 0, 0), prefix + decl.replace('10N', '0N'));
  assert.equal(changeInput(source, input, 0.25, -3),
    prefix + decl.replace('constant 10N', 'step :t 0.25s :before 10N :after -3N'));
  assert.throws(() => changeInput(source, input, 0, NaN), /finite/);
  assert.throws(() => changeInput(source, input, 0, 10), /different/);
  for (const other of [source + decl, prefix, decl.replace('10N', '10kN'), decl.replace('10N', '5N'),
    decl.replace('mass', 'other'), decl.replace('mechanics', 'other')])
    assert.deepEqual(sourceInputs(other, inputs), []);
});

const bundleOverride = process.env.OBSERVATORY_WASM_DIR;
const webBundle = bundleOverride ? resolve(bundleOverride) : resolve(repoRoot, 'crates/fs-runtime-wasm/target/observatory-web');
const webGlue = join(webBundle, 'fs_runtime_wasm.js');
let binding;
async function webRuntime() {
  if (binding) return binding;
  const {initSync, WasmRuntime} = await import(pathToFileURL(webGlue).href);
  initSync({module:await readFile(join(webBundle, 'fs_runtime_wasm_bg.wasm'))});
  binding = WasmRuntime;
  return binding;
}

const wasmOnly = {skip: !bundleOverride && !existsSync(webGlue) && 'Build the Observatory WASM bundle first'};
test('browser G5 saved input step reproduces a live load reversal from a Rust checkpoint', wasmOnly, async () => {
    const Runtime = await webRuntime(), entry = galleryEntry('forced_oscillator');
    const pack = await readFile(resolve(repoRoot, entry.materials[0]));
    const source = '; (source "load" :part "mass" :port "mechanics" :history (constant 10N))\n' +
      await readFile(resolve(repoRoot, entry.file), 'utf8');
    const load = source => Runtime.load(Buffer.from(source), pack, Uint32Array.of(pack.length), undefined);
    const rt = load(source), plan = transientPlan(source);
    let checkpoint, replay;
    try {
      const inputs = JSON.parse(rt.inputs());
      const controls = sourceInputs(source, inputs);
      assert.equal(controls.length, 1);
      const [loadInput] = controls;
      for (let i = 0; i < 25; i++) rt.step(plan.dt);
      checkpoint = rt.checkpoint();
      for (let i = 25; i < plan.steps; i++) rt.step(plan.dt);
      const baseline = new Float64Array(rt.snapshot_len());
      rt.read_probes(baseline);
      rt.restore(checkpoint);
      rt.set_input_by_name('load', -5);
      const edit = changeInput(source, loadInput, rt.time_s(), -5);
      assert.ok(edit.startsWith(source.split('\n')[0]));
      replay = load(edit);
      const result = recordTransient(replay, plan, entry, edit, entry.title, () => {});
      const sample = new Float64Array(rt.snapshot_len());
      for (let i = 25; i <= plan.steps; i++) {
        if (i > 25) rt.step(plan.dt);
        rt.read_probes(sample);
        assert.equal(result.traces.time_s[i], rt.time_s());
        assert.deepEqual(result.traces.series.map(ch => ch.values[i]), [...sample]);
      }
      assert.notDeepEqual(sample, baseline);
      assert.deepEqual(JSON.parse(result.assembly.ledger_json).totals, JSON.parse(rt.ledger()).totals);
    } finally { checkpoint?.free(); replay?.free(); rt.free(); }
  });

test('browser G0 step checks edit only the scheduled dt and admit both grids before running', async () => {
  const original = await readFile(resolve(repoRoot, galleryEntry('forced_oscillator').file), 'utf8');
  const tricky = '; (time-plan :dt 3s)\r\n' + original.replace('"mass_pos"', '"🔎 :dt 3s"')
    .replace(':dt 0.001s', ':dt ; :dt 3s\r\n   1000µs');
  const variants = (source, start = 0) => refinedSources({assembly:{source}, traces:{time_s:[start]}});
  assert.deepEqual(variants(tricky).map(v => v.source),
    ['0.0005s', '0.00025s'].map(token => tricky.replace('1000µs', token)));
  assert.equal(transientPlan(variants(original.replace('0.05s', '12.5s'))[1].source).steps, 50000);
  assert.throws(() => variants(original.replace('0.05s', '12.501s')), /12,500/);
  assert.throws(() => variants(original.replace(':dt', ':dt 0.002s :dt')), /fixed time plan/);
  assert.throws(() => variants(original, 0.001), /instantaneous/);
});

test('browser G0 final trials reject ambiguous input, mismatched probes and incomplete comparisons', () => {
  assert.deepEqual(trialValues(' 1e-2, -2, +.3, 0, 5 ', 10), [0.01, -2, 0.3, 0, 5]);
  for (const text of ['', '3,,5', '1, 1.0', '10', '1,2,3,4,5,6', '0xff', '1e400', '1N'])
    assert.throws(() => trialValues(text, 10), /finite|distinct/);
  const sample = v => ({assembly:{id:'a'}, traces:{time_s:[0,1], series:[
    {label:'x', unit:'m', values:[20,v]}, {label:'v', unit:'m/s', values:[8,3]},
  ]}});
  const a = sample(1), b = sample(3);
  const goal = {probe:0, target:2};
  assert.equal(finalTrials([a,b], goal).closest, 0);
  assert.throws(() => finalTrials([a,b], {...goal, capProbe:1, cap:NaN}), /limit/);
  b.traces.series.reverse();
  assert.equal(finalTrials([a,b], {probe:0, target:3, capProbe:1, cap:3}).closest, 1);
  b.traces.time_s[1] += Number.EPSILON;
  assert.throws(() => finalTrials([a,b], goal), /final time/);
  b.traces.time_s[1] = 1;
  b.traces.series[0].unit = 'km/s';
  assert.throws(() => finalTrials([a,b], goal), /names and units/);
});

async function oscillatorFixture() {
  const WasmRuntime = await webRuntime();
  const e = galleryEntry('forced_oscillator'), pack = await readFile(resolve(repoRoot, e.materials[0]));
  const original = await readFile(resolve(repoRoot, e.file), 'utf8');
  const solve = (source, inspect) => {
    const rt = WasmRuntime.load(Buffer.from(source), pack, Uint32Array.of(pack.length), undefined);
    try {
      inspect?.(sourceInputs(source, JSON.parse(rt.inputs())));
      const snapshot = validateSnapshot(recordTransient(rt, transientPlan(source), e, source, e.title, () => {}));
      assert.equal(snapshot.assembly.ledger_json, rt.ledger(), 'retain the exact Rust window ledger');
      return snapshot;
    } finally { rt.free(); }
  };
  return {original, solve};
}

test('browser G1 nearest oscillator trial misses the velocity cap in the gallery design study', wasmOnly, async () => {
  const {original, solve} = await oscillatorFixture();
  let load;
  const base = solve(original, controls => { [load] = controls; });
  assert.equal(load.value, 10);
  const values = [load.value, ...trialValues('13, 14, 15', load.value)];
  const snapshots = [base, ...values.slice(1).map(v => solve(changeInput(original, load, 0, v)))];
  const goal = {probe:0, target:0.009};
  assert.equal(finalTrials(snapshots, goal).closest, 3);
  const {rows, closest} = finalTrials(snapshots, {...goal, capProbe:1, cap:0.32});
  assert.equal(values[closest], 13);
  assert.deepEqual(rows.map(r => r.within), [true, true, false, false]);
  assert.equal(finalTrials(snapshots, {...goal, capProbe:1, cap:0.2}).closest, null);
  const t = 0.05, m = 1.95, a = 2 / m, w = Math.sqrt(200 / m - a * a), e = Math.exp(-a * t);
  rows.forEach(({value, reading}, i) => {
    const x = values[i] / 200 * (1 - e * (Math.cos(w * t) + a / w * Math.sin(w * t)));
    const v = values[i] * e * Math.sin(w * t) / (m * w);
    assert.ok(Math.abs(value - x) < 2.1e-7);
    assert.ok(Math.abs(reading - v) < 2.2e-6);
  });
});

test('browser G1 forced oscillator step halvings reduce both closed-form errors at second order', wasmOnly, async () => {
  const {original, solve} = await oscillatorFixture();
  const coarse = solve(original);
  const [half, fine] = refinedSources(coarse).map(v => solve(v.source));
  const runs = [coarse, half, fine];
  assert.deepEqual(runs.map(r => r.assembly.steps), [50, 100, 200]);
  // Underdamped response to a 10 N force from rest. Density from the LIGO steel card.
  const mass = 7800 * 0.1 * 0.05 * 0.05, decay = 4 / (2 * mass), omega = Math.sqrt(200 / mass - decay ** 2);
  const exact = coarse.traces.time_s.map(t => {
    const e = Math.exp(-decay * t), sin = Math.sin(omega * t);
    return [10 / 200 * (1 - e * (Math.cos(omega * t) + decay / omega * sin)), 10 * e * sin / (mass * omega)];
  });
  assert.equal(exact.length, 51);
  const rows = stepDifferences(coarse, half, fine);
  assert.deepEqual(rows.map(r => [r.label, r.unit]), [['mass_pos', 'm'], ['mass_vel', 'm/s']]);
  rows.forEach(({first, second}, j) => {
    const [a, b, c] = runs.map(r => r.traces.series[j].values);
    const maxDelta = (x, y) => Math.max(...x.map((v, i) => Math.abs(v - y[i])));
    assert.equal(first, maxDelta(a, b));
    assert.equal(second, maxDelta(b, c));
    const errors = [a, b, c].map(x => maxDelta(x, exact.map(point => point[j])));
    assert.ok(errors[2] < (j === 0 ? 1e-8 : 1e-7));
    for (const ratio of [errors[0] / errors[1], errors[1] / errors[2]]) assert.ok(Math.abs(ratio - 4) < 0.01);
  });
  assert.deepEqual(solve(fine.assembly.source), fine);
  fine.traces.series.reverse();
  assert.deepEqual(stepDifferences(coarse, half, fine), rows);
  fine.traces.time_s[1] += Number.EPSILON;
  assert.throws(() => stepDifferences(coarse, half, fine), /sample times/);
  fine.traces.time_s[1] = coarse.traces.time_s[1];
  fine.traces.series[0].unit = 'km/s';
  assert.throws(() => stepDifferences(coarse, half, fine), /names and units/);
  coarse.assembly.solver.precision = 'mixed';
  assert.throws(() => stepDifferences(coarse, half, fine), /precision/);
});

test('browser G5 saved block precision reproduces WASM probes, model rungs and peak differences', wasmOnly, async () => {
    const {original, solve} = await oscillatorFixture();
    const base = solve(original);
    assert.deepEqual(base.assembly.solver, {precision:'f64', rungs:[{part:'mass', rung:'lumped'}]});
    for (const mode of ['f32', 'mixed']) {
      const changed = solve(changePrecision(original, mode));
      const restored = validateSnapshot(JSON.parse(JSON.stringify(changed)));
      assert.equal(restored.assembly.solver.precision, mode);
      assert.deepEqual(solve(restored.assembly.source), changed);
      const peaks = peakDifferences(restored.traces, base.traces);
      assert.equal(peaks.length, 2);
      for (const {currentIndex:j, index, magnitude} of peaks) {
        const diffs = changed.traces.series[j].values.map((x, i) => Math.abs(x - base.traces.series[j].values[i]));
        assert.ok(magnitude > 0);
        assert.equal(magnitude, Math.max(...diffs));
        assert.equal(index, diffs.indexOf(magnitude));
      }
    }
    for (const solver of [null, {precision:'f16', rungs:[]}, {precision:'mixed', rungs:[{part:'mass'}]}])
      assert.throws(() => validateSnapshot({...base, assembly:{...base.assembly, solver}}), /precision|rung/);
  });

test('browser G3 edited force scales the actual WASM trace, preserving the draft across snapshot restore', wasmOnly, async () => {
    const {original, solve} = await oscillatorFixture();
    const base = solve(original);
    const prefixed = original.replace(':horizon 0.05s :dt 0.001s :sample-rate 1000Hz',
      ':dt 1000us :sample-rate 1kHz :horizon 50ms').replace('1000Hz', '1kHz');
    const same = solve(prefixed);
    assert.equal(same.assembly.source, prefixed);
    assert.deepEqual(same.traces, base.traces);
    assert.equal(same.assembly.ledger_json, base.assembly.ledger_json);
    const edited = original.replace('constant 10N', 'constant 20N').replaceAll('1000Hz', '200Hz');
    const result = solve(edited);
    assert.equal(base.traces.time_s.length, 51);
    assert.deepEqual(result.traces.time_s, base.traces.time_s.filter((_, i) => i % 5 === 0));
    assert.deepEqual(result.traces.series.map(p => p.unit), ['m', 'm/s']);
    const csv = parseCSV(toCSV(result));
    assert.deepEqual(csv.traces.time_s, result.traces.time_s);
    assert.deepEqual(csv.traces.series.map(p => p.unit), ['m', 'm/s']);
    assert.deepEqual(csv.traces.series.map(p => p.values), result.traces.series.map(p => p.values));
    assert.ok(base.traces.series[0].values.at(-1) > 0);
    result.traces.series.forEach((p, j) => p.values.forEach((v, i) =>
      assert.ok(Math.abs(v - 2 * base.traces.series[j].values[5 * i]) < 1e-12)));
    assert.equal(result.assembly.steps, 50);
    assert.equal(result.assembly.source, edited);
    const {ledger_json, solver, ...legacy} = result.assembly;
    assert.equal(solver.precision, 'f64');
    assert.deepEqual(validateSnapshot({...result, assembly:{...legacy, ledger_json}}).assembly, {...legacy, ledger_json});
    assert.deepEqual(validateSnapshot({...result, assembly:legacy}).assembly, legacy);
    const ledger = JSON.parse(ledger_json);
    const check = patch => validateSnapshot({...result, assembly:{...legacy, ledger_json:JSON.stringify({...ledger, ...patch})}});
    assert.throws(() => check({steps:49}), /ledger/i);
    assert.throws(() => check({duration_s:0.01}), /ledger/i);
    assert.throws(() => check({totals:{...ledger.totals, energy_residual_j:1}}), /ledger/i);
    assert.deepEqual(validateSnapshot(JSON.parse(JSON.stringify(result))), result);
    assert.throws(() => validateSnapshot({...result, assembly:{...result.assembly, id:'../other'}}), /tracked/);
  });

// The minimal binding intentionally omits the optional physics owners.
const galleryCases = process.env.FS_RUNTIME_WASM_GALLERY === '1'
  ? ASSEMBLY_GALLERY.filter(entry => entry.analyses.includes('transient') && !entry.nativeReason) : [];
for (const entry of galleryCases) {
  test('gallery G0 browser completes the tracked ' + entry.id + ' transient', async () => {
    const WasmRuntime = await webRuntime();
    const source = await readFile(resolve(repoRoot, entry.file), 'utf8');
    const packs = await Promise.all([...entry.materials, ...entry.interfaces].map(file => readFile(resolve(repoRoot, file))));
    const rt = WasmRuntime.load(Buffer.from(source), Buffer.concat(packs), Uint32Array.from(packs, p => p.length), undefined);
    try {
      const plan = transientPlan(source);
      const {companion, ...main} = recordTransient(rt, plan, entry, source, entry.title, () => {});
      const s = validateSnapshot(main);
      assert.equal(s.assembly.ledger_json, rt.ledger());
      assert.equal(s.assembly.steps, Number(rt.steps()));
      if (s.assembly.steps !== plan.steps)
        console.log('assembly=%s requested_intervals=%d accepted_steps=%d', entry.id, plan.steps, s.assembly.steps);
      const {time_s, series} = s.traces;
      const inputs = JSON.parse(rt.inputs());
      const controls = sourceInputs(source, inputs);
      assert.deepEqual(controls.map(c => c.name), inputs.map(i => i.name));
      for (const input of controls) {
        // The second drive on the paired diaphragms starts at zero.
        const edit = changeInput(source, input, time_s[1], input.value === 0 ? 0.001 : input.value * 0.95);
        const changed = WasmRuntime.load(Buffer.from(edit), Buffer.concat(packs), Uint32Array.from(packs, p => p.length), undefined);
        try {
          assert.deepEqual(JSON.parse(changed.inputs()).map(i => i.name), controls.filter(c => c !== input).map(c => c.name));
          for (let i = 0; i < 3 * (plan.micStride ?? plan.stride); i++) changed.step(plan.dt);
          assert.ok(!changed.is_halted() && changed.time_s() > time_s[1]);
        } finally { changed.free(); }
      }
      assert.equal(time_s.length, plan.micStride ? plan.steps / plan.micStride : plan.steps / plan.stride + 1);
      if (plan.micStride) {
        assert.equal(audioRate(s), 48000);
        assert.ok(Math.abs(time_s[0] - 1/48000) < 1e-12);
        assert.ok(series.every(p => p.unit === 'Pa'));
        if (entry.id !== 'drum_strike') {
          const first = series[0].values.findIndex(x => x !== 0);
          assert.ok(first > 0);
          if (series[1].label === 'far') assert.ok(series[1].values.findIndex(x => x !== 0) > first);
          // Read the same assembly through the Rust audio API, bypassing the chart recorder.
          const direct = WasmRuntime.load(Buffer.from(source), Buffer.concat(packs), Uint32Array.from(packs, p => p.length), undefined);
          try {
            const out = new Float32Array(1536);
            assert.equal(direct.render_f32(0, plan.dt, 4, out), out.length);
            assert.deepEqual(Float32Array.from(series[0].values), out);
          } finally { direct.free(); }
        }
      }
      if (['diaphragm_gas_spring', 'pneumatic_coupling'].includes(entry.id)) {
        const fields = validateSnapshot(JSON.parse(JSON.stringify(companion)));
        assert.equal(fields.assembly.ledger_json, s.assembly.ledger_json);
        assert.equal(fields.assembly.source, source);
        assert.equal(fields.traces.time_s.length, 6145);
        assert.equal(fields.traces.time_s[0], 0);
        assert.deepEqual(fields.traces.time_s.filter((_,i) => i > 0 && i%4 === 0), time_s);
        assert.equal(audioRate(fields), null);
        const reopened = parseCSV(toCSV(fields));
        assert.equal(audioRate(reopened), null);
        assert.deepEqual(reopened.traces.series.map(p => p.unit), ['Pa', 'm^3']);
        assert.deepEqual(reopened.traces.series[0].values, fields.traces.series[0].values);
        assert.ok(fields.traces.series.every(p => p.values.some(x => x !== p.values[0])));
      }
      assert.ok(Math.abs(time_s.at(-1) - plan.dt * plan.steps) < 1e-10);
      assert.deepEqual(parseCSV(toCSV(s)).traces.series.map(p => p.unit), series.map(p => p.unit));
      if (entry.file.startsWith('data/kitchens/') || entry.id === 'fryer_charge') {
        assert.equal(series.length, 2);
        assert.ok(series.every(probe => probe.unit === 'K' && probe.values.at(-1) !== probe.values[0]));
        if (entry.id === 'f1361_electric_fryer_17kw_50lb' || entry.id === 'fryer_charge') {
          const reduced = source.replace('(constant 17400W)', '(constant 8700W)');
          const half = WasmRuntime.load(Buffer.from(reduced), Buffer.concat(packs), Uint32Array.from(packs, p => p.length), undefined);
          try {
            const temp = traces => traces.series.find(p => p.label === 'oil_temp').values;
            const lower = recordTransient(half, plan, entry, reduced, entry.title, () => {});
            const oil = temp(lower.traces);
            assert.equal(oil[0], temp(s.traces)[0]);
            assert.ok(oil[0] < oil.at(-1) && oil.at(-1) < temp(s.traces).at(-1));
            if (entry.id === 'fryer_charge') {
              // The two physical stores exclude the heater's energy supply.
              // Check mass, unfolded liner and the time-integrated room loss.
              const floor = .3556 * .4572, sheet = floor + 2*(.3556+.4572)*.1905;
              const fluidC = 50 * .45359237 * 2088.5025, shellC = sheet * .002 * 7960.74 * 467.69;
              for (const [run, watts] of [[s,17400],[lower,8700]]) {
                const t = run.traces.time_s, fluid = temp(run.traces);
                const liner = run.traces.series.find(p => p.label === 'shell_temp').values;
                assert.equal(t.at(-1),400);
                assert.ok(fluid.at(-1) > liner.at(-1) && liner.at(-1) > liner[0]);
                let loss = 0;
                for (let i = 1; i < t.length; i++)
                  loss += (t[i]-t[i-1]) * floor/.1 * ((fluid[i]+fluid[i-1])/2 - 295.65);
                const stored = fluidC*(fluid.at(-1)-fluid[0]) + shellC*(liner.at(-1)-liner[0]);
                const ledger = JSON.parse(run.assembly.ledger_json).totals;
                assert.ok(Math.abs(loss - ledger.sink_heat_j) < 1e-5);
                assert.ok(Math.abs(stored + loss - watts*t.at(-1)) < 1e-5);
              }
            }
          } finally { half.free(); }
        }
      }
      if (['turek_hron_fsi', 'pires_fonseca_laminar_fin_cht', 'steel316_heated_bar', 'glider_phugoid', 'fuel_pin_fe_centreline'].includes(entry.id))
        assert.ok(series.some(p => p.values.some(x => x !== p.values[0])));
    } finally { rt.free(); }
  });
}

test('assembly catalog and source endpoints enforce loopback/origin rules and allow-list lookup', async t => {
  const app = await start(t);
  const listRes = await fetch(app.url + '/api/assemblies');
  assert.equal(listRes.status, 200);
  const list = await listRes.json();
  assert.equal(list.ready, false);
  assert.equal(list.assemblies.length, ASSEMBLY_GALLERY.length);

  for (const entry of ASSEMBLY_GALLERY) {
    const packs = [...entry.materials, ...entry.interfaces];
    const url = app.url + '/runtime/pack/' + entry.id + '/';
    for (const [i, file] of packs.entries()) {
      const response = await fetch(url + i);
      assert.equal(response.status, 200);
      assert.deepEqual(Buffer.from(await response.arrayBuffer()), await readFile(resolve(repoRoot, file)));
    }
    assert.equal((await fetch(url + packs.length)).status, 404);
  }
  assert.equal((await fetch(app.url + '/runtime/pack/unknown/0')).status, 404);
  assert.equal((await fetch(app.url + '/runtime/pack/elevator/0', {headers: {Origin: 'https://example.com'}})).status, 403);
  for (const name of ['otis', 'assembly']) {
    const worker = await fetch(app.url + '/' + name + '-worker.mjs');
    assert.equal(worker.status, 200);
    assert.match(worker.headers.get('content-security-policy'), /'wasm-unsafe-eval'/);
  }
  assert.doesNotMatch((await fetch(app.url + '/')).headers.get('content-security-policy'), /wasm-unsafe-eval/);

  const srcRes = await fetch(app.url + '/api/assemblies/forced_oscillator');
  assert.equal(srcRes.status, 200);
  const src = await srcRes.json();
  assert.equal(src.id, 'forced_oscillator');
  assert.match(src.source, /\(assembly "forced_oscillator"/);

  assert.equal((await fetch(app.url + '/api/assemblies/../../etc/passwd')).status, 404);
  assert.equal((await fetch(app.url + '/api/assemblies/not-real')).status, 404);
  assert.equal((await fetch(app.url + '/api/assemblies', {headers: {Origin: 'https://example.com'}})).status, 403);

  assert.equal((await app.runAssembly({id: 'forced_oscillator'}, {headers: {'x-observatory-token': ''}})).status, 403);
  assert.equal((await app.runAssembly({id: 'forced_oscillator'}, {headers: {'Content-Type': 'text/plain'}})).status, 415);
  const missing = await app.runAssembly({id: 'forced_oscillator'});
  assert.equal(missing.status, 503);
  assert.match((await missing.json()).error, /fs-cli|frankensim/i);
});

async function resultsDirectory(t) {
  const parent = process.env.OBSERVATORY_TEST_RESULTS;
  return parent ? mkdtemp(join(parent, 'replay-')) : testDirectory(t);
}

test('native truss separates the grid floor, tube weights and independent frame replay', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run truss design',
}, async t => {
  const app = await start(t,{cli:realCli,results:await resultsDirectory(t)});
  for (const body of [{loadKn:-1},{loadKn:201},{loadKn:'100'},{loadKn:50,source:'anything'},
    {loadKn:50,pullKn:-1},{loadKn:50,pullKn:null},{loadKn:100,pullKn:201}])
    assert.equal((await app.post('/api/truss',body)).status,400);
  let previous;
  for (const loadKn of [50,100]) {
    const response = await app.post('/api/truss',{loadKn});
    const data = await response.json();
    assert.equal(response.status,200,data.error);
    const {weights:w,members,cut_list:cuts,elastic_check:elastic} = JSON.parse(data.report);
    assert.ok(data.source.includes(':fy -'+loadKn*1000));
    assert.ok(data.drawing.includes('<svg') && data.cuts.startsWith('section,'));
    assert.ok(data.assembly.includes(':mode static') && data.assembly.includes('peak-axial-stress'));
    // A tip load of two units has an optimum of 30 force-cells on this grid.
    const exact = 15*0.5*loadKn*1000/250e6*7805.73312827728;
    assert.ok(w.proven_floor_kg>0 && w.proven_floor_kg<=exact);
    assert.ok(Math.abs(w.ideal_plastic_mass_kg-exact)<1e-4);
    if ('proven_ceiling_kg' in w) assert.ok(w.proven_ceiling_kg>=exact && w.optimality_gap_pct>0);
    assert.ok(w.elastic_sized_mass_kg>=w.plastic_sized_mass_kg && elastic.all_pass);
    assert.equal(members.length,cuts.reduce((s,c)=>s+c.quantity,0));
    assert.ok(Math.abs(cuts.reduce((s,c)=>s+c.subtotal_mass_kg,0)-w.elastic_sized_mass_kg)<1e-8);
    if (previous) assert.ok(Math.abs(w.ideal_plastic_mass_kg/previous-2)<1e-4);
    previous = w.ideal_plastic_mass_kg;
    if (data.replay) {
      const {probes} = JSON.parse(data.replay).probe_series;
      const stress = probes.find(p=>p.name==='peak-axial-stress').values.at(-1);
      assert.ok(stress>0 && stress<=250e6 && !data.frameError);
    } else assert.ok(data.frameError?.length,'Missing frame replay must have a diagnostic');
  }
  const pair = await (await app.post('/api/truss',{loadKn:50,pullKn:200})).json();
  assert.ok(pair.report,pair.error);
  const {members,weights} = JSON.parse(pair.report);
  assert.ok(members.every(m=>m.elastic_stresses_pa.length===2));
  const peaks = [0,1].map(i=>Math.max(...members.map(m=>Math.abs(m.elastic_stresses_pa[i]))));
  assert.equal(pair.governing,peaks[0]>peaks[1]?'tip-down':'tip-pull');
  assert.ok(pair.assembly.includes('Governing load case: `'+pair.governing+'`'));
  assert.ok(weights.ideal_plastic_mass_kg>=200e3*2/250e6*7805.73312827728);
  if ('proven_ceiling_kg' in weights) {
    assert.equal(weights.proven_ceiling_kg,null);
    assert.equal(weights.optimality_gap_pct,null);
  }
});

test('insulation exposures change only the three conditioned panels', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run native assembly analysis',
}, async t => {
  const app = await start(t, {cli:realCli, results:await resultsDirectory(t)});
  const id = 'insulation_panels', analysis = 'stationary';
  const source = await readFile(join(repoRoot, galleryEntry(id).file), 'utf8');
  const exposed = conditionInsulation(source);
  assert.throws(() => conditionInsulation(exposed), /layout changed/);
  const unpaired = exposed.replace('freeze-thaw-cycles 300', 'freeze-thaw-cycles 0');
  const refused = await app.runAssembly({id, analysis, source:unpaired});
  assert.equal(refused.status, 400);
  assert.match((await refused.json()).error, /part `xps`: its card gives no /);
  for (const [model, pur, xps, cellulose] of [[source, .0203, .033, .0398], [exposed, .0259, .041, .0374]]) {
    const response = await app.runAssembly({id, analysis, source:model});
    assert.equal(response.status, 200, await response.clone().text());
    const {report} = await response.json();
    const {probes} = readAnalysisReport(report, id).analysis;
    const heat = Object.fromEntries(probes.map(p => [p.name,p.final]));
    const check = (name, k, edge, dT, thickness) =>
      assert.ok(Math.abs(heat[name+'_heat_rate'] - k * edge**2 * dT / thickness) < 1e-12, name);
    check('pur', pur, .3, 20, .05);
    check('xps', xps, .3, 20, .09899);
    check('cellulose', cellulose, .15, 1, .05);
    check('glass', -.00197313 + .0000199227*132 + .000107923*300, .3, 25, .025);
    check('eps', .00111 - .0000424*41 + .000115*297.15, .25, 20, .01343);
    check('wool', (.03671 + .03913)/2, .3, 10, .05);
  }
});

test('Firepanel density tolerance can exhaust a nominal speed margin while source uncertainty stays unknown', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run the native product tolerance comparison',
}, async t => {
  const app = await start(t, {cli:realCli,results:await resultsDirectory(t)});
  const id = 'firepanel_motion';
  const response = await app.runAssembly({id,analysis:'transient'});
  assert.equal(response.status,200,await response.clone().text());
  const snap = readAnalysisReport((await response.json()).report,id);
  const speed = density=>12*.5/(.0125*density);
  const [req] = snap.budget.requirements;
  assert.equal(req.outcome,'indeterminate');
  assert.equal(req.probe,'speed');
  assert.ok(Math.abs(req.nominal-speed(1200))<1e-11 && req.nominal_margin>0);
  const parameters = req.terms.find(term=>term.kind==='parameters');
  assert.equal(parameters.source_uncertainty.state,'no-data');
  assert.equal(parameters.product_tolerance.state,'measured');
  const shift = Math.max(speed(1150)-speed(1200),speed(1200)-speed(1250));
  assert.ok(Math.abs(parameters.product_tolerance.value-shift)<1e-11);
  assert.ok(shift>req.nominal_margin);
});

test('masonry panels distinguish paste, mortar, fired bricks and both CFAST wallboards', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run native assembly analysis',
}, async t => {
  const app = await start(t, {cli:realCli, results:await resultsDirectory(t)});
  const id = 'masonry_panels', analysis = 'stationary';
  const source = await readFile(join(repoRoot, galleryEntry(id).file), 'utf8');
  const wet = source.replace('oven-dried-to-constant-mass 1', 'oven-dried-to-constant-mass 0');
  const denied = await app.runAssembly({id, analysis, source:wet});
  assert.equal(denied.status, 400);
  assert.match((await denied.json()).error, /part `paste_a0`: its card gives no /);
  for (const length of [.1, .2]) {
    const model = source.replace('box 0.1m', `box ${length}m`);
    const response = await app.runAssembly({id, analysis, source:model});
    assert.equal(response.status, 200, await response.clone().text());
    const {report} = await response.json();
    const {probes} = readAnalysisReport(report, id).analysis;
    const expected = {paste_a0:.347/.04, mortar:1.67/.04, brick:.72/length,
      brick_ppw10:.29/.1, ordinary:.16/.016, type_x:.14/.016};
    for (const [part, watts] of Object.entries(expected)) {
      const p = probes.find(p => p.name === part+'_heat_rate');
      assert.equal(p.unit, 'W');
      assert.ok(Math.abs(p.final - watts) < 1e-12, part);
    }
  }
});

test('silicon cantilevers resolve two P4.1 crystal cuts and reject unmatched states', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run native assembly analysis',
}, async t => {
  const app = await start(t, {cli:realCli, results:await resultsDirectory(t)});
  const id = 'silicon_cantilevers', analysis = 'transient';
  const source = await readFile(join(repoRoot, galleryEntry(id).file), 'utf8');
  for (const [from,to] of [
    ['beam-angle-deg-from-010 0','beam-angle-deg-from-010 10'],
    ['carriers-per-1e19-cm3 4.1','carriers-per-1e19-cm3 7.47'],
  ]) {
    const denied = await app.runAssembly({id,analysis,source:source.replace(from,to)});
    assert.equal(denied.status, 400);
    assert.match((await denied.json()).error, /part `along_010`: its card gives no /);
  }
  const response = await app.runAssembly({id,analysis});
  assert.equal(response.status, 200, await response.clone().text());
  const {probes} = JSON.parse((await response.json()).report).probe_series;
  // Free transverse compliance from the three cubic constants in Table III.
  const c11 = 163e9, c12 = 65.4e9, c44 = 79.2e9;
  const d = (c11-c12)*(c11+2*c12), s11 = (c11+c12)/d, s12 = -c12/d;
  const mass = 2329 * 50e-6 * 14.6e-6 * .001 / 2;
  for (const [arm,E] of [['along_010',1/s11],['along_011',2/(s11+s12+1/(2*c44))]]) {
    // Eliminate the massless tip rotation. Newmark average acceleration
    // advances the remaining oscillator by a fixed phase on each 1 µs step.
    const k = 3*E*(50e-6*(14.6e-6)**3/12) / .001**3;
    const phase = 2*Math.atan(5e-7*Math.sqrt(k/mass));
    const tip = probes.find(p => p.name === arm+'_tip').values;
    const stress = probes.find(p => p.name === arm+'_stress').values;
    assert.equal(tip.length, 129);
    assert.equal(stress.length, tip.length);
    for (let i=0; i<tip.length; i++) {
      const x = 5e-6/k*(1-Math.cos(i*phase));
      assert.ok(Math.abs(tip[i]-x) < 1e-9, arm+' displacement at '+i);
      assert.ok(Math.abs(stress[i]-3*E*7.3e-6*x/.001**2) < 12000, arm+' stress at '+i);
    }
  }
});

// One translating mass after eliminating the free end rotations. Newmark
// average acceleration gives an exact discrete phase for this oscillator.
function checkBendingStep(probe, force, k, mass, dt, stride, samples) {
  const phase = stride * 2 * Math.atan(.5*dt*Math.sqrt(k/mass));
  assert.equal(probe.values.length, samples);
  for (const [i,value] of probe.values.entries()) {
    const expected = force/k * (1-Math.cos(i*phase));
    assert.ok(Math.abs(value-expected) < 1e-9, probe.name+' at '+i+' got '+value+' expected '+expected);
  }
}

test('A500 round tubes keep measured wall pairs and resolve bending, stress and stored energy', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run native assembly analysis',
}, async t => {
  const app = await start(t, {cli:realCli, results:await resultsDirectory(t)});
  const id = 'a500_tubes', analysis = 'transient';
  const source = await readFile(join(repoRoot,galleryEntry(id).file),'utf8');
  for (const [from,to] of [['wall-thickness 0.0089m','wall-thickness 0.0093m'],['source-specimens-matched 0','source-specimens-matched 1']]) {
    const denied = await app.runAssembly({id,analysis,source:source.replace(from,to)});
    assert.equal(denied.status,400);
    assert.match((await denied.json()).error,/part `branch`: its card gives no /);
  }
  const response = await app.runAssembly({id,analysis,source});
  const {report,error} = await response.json();
  assert.ok(report,error);
  const {probes} = JSON.parse(report).probe_series;
  for (const [name,d,t,E,proof] of [['branch',.1276,.0089,196e9,382e6],['chord',.325,.0093,170e9,417e6]]) {
    const area = Math.PI*t*(d-t), I = Math.PI/64*(d**4-(d-2*t)**4), L = 6;
    const k = 3*E*I/L**3, tipMass = 7850*area*L/2;
    const get = kind => probes.find(p=>p.name===name+'_'+kind);
    checkBendingStep(get('tip'),250,k,tipMass,.001,1,257);
    const stress = get('stress').values, energy = get('energy').values;
    for (const [i,x] of get('tip').values.entries()) {
      assert.ok(Math.abs(stress[i]-3*E*d*x/(2*L**2))<5 && stress[i]<proof,name+' stress at '+i);
      assert.ok(Math.abs(energy[i]-.5*k*x*x)<1e-7,name+' energy at '+i);
    }
  }
});

test('static A500 tubes hold the cantilever displacement, stress and strain energy under the same load', {
  skip: !realCli && 'Set OBSERVATORY_CLI to check static frame work and energy',
}, async t => {
  const app = await start(t, {cli:realCli, results:await resultsDirectory(t)});
  const id = 'a500_tubes', analysis = 'transient';
  const source = staticTubes(await readFile(join(repoRoot,galleryEntry(id).file),'utf8'));
  assert.throws(()=>staticTubes(source),/dynamic cantilevers/);
  const {report,error} = await (await app.runAssembly({id,analysis,source})).json();
  assert.ok(report,error);
  const {probes} = readAnalysisReport(report,id).analysis;
  for (const [name,d,t,E] of [['branch',.1276,.0089,196e9],['chord',.325,.0093,170e9]]) {
    const I = Math.PI/64*(d**4-(d-2*t)**4), F = 250, L = 6;
    const tip = F*L**3/(3*E*I);
    for (const [kind,expected] of [['tip',tip],['stress',F*L*d/(2*I)],['energy',F*tip/2]]) {
      const {values} = probes.find(p=>p.name===name+'_'+kind);
      assert.equal(values.length,257);
      for (const v of values.slice(1)) assert.ok(Math.abs(v/expected-1)<1e-9,name+' '+kind);
    }
  }
});

test('CLT strips retain their layups and follow the directional bending stiffness', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run native assembly analysis',
}, async t => {
  const app = await start(t, {cli:realCli, results:await resultsDirectory(t)});
  const id = 'timber_strips', analysis = 'transient';
  const source = await readFile(join(repoRoot, galleryEntry(id).file), 'utf8');
  for (const [from,to] of [
    ['cross-ply-thickness 0.04m','cross-ply-thickness 0.02m'],
    ['strip-angle-deg-from-face-grain 0','strip-angle-deg-from-face-grain 45'],
    ['cross-layers-rex 0','cross-layers-rex 1'],
  ]) {
    const denied = await app.runAssembly({id,analysis,source:source.replace(from,to)});
    assert.equal(denied.status, 400);
    assert.match((await denied.json()).error, /part `l3s_along`: its card gives no /);
  }
  const response = await app.runAssembly({id,analysis});
  assert.equal(response.status, 200, await response.clone().text());
  const {probes} = JSON.parse((await response.json()).report).probe_series;
  // Sum EI using each lamella's centroid and parallel-axis term. For the
  // single frame element, tip translation carries half the reference mass.
  const mass = 470 * .2 * .1 * 5 / 2;
  for (const plies of [[.03,.04,.03],[.02,.02,.02,.02,.02]]) {
    for (const direction of ['along','across']) {
      const name = 'l'+plies.length+'s_'+direction+'_tip';
      let bottom = -.05, rigidity = 0;
      for (const [i,h] of plies.entries()) {
        const E = (i%2 === 0) === (direction === 'along') ? 12e9 : 370e6;
        rigidity += E * .2 * (h**3/12 + h*(bottom+h/2)**2);
        bottom += h;
      }
      const k = 3*rigidity / 5**3;
      checkBendingStep(probes.find(p=>p.name===name),10,k,mass,.005,2,151);
    }
  }
});

test('red pine bending resolves matching controls, pressure groups and reference inertia', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run native assembly analysis',
}, async t => {
  const app = await start(t, {cli:realCli, results:await resultsDirectory(t)});
  const id = 'red_pine_bending', analysis = 'transient';
  const source = await readFile(join(repoRoot, galleryEntry(id).file), 'utf8');
  for (const [from,to,part] of [
    ['ethanolamine-copper 0','ethanolamine-copper 1','control'],
    ['group-cuo-retention 3.51','group-cuo-retention 3.98','p1207'],
    ['sg-test-volume-assumed 1','sg-test-volume-assumed 0','control'],
  ]) {
    const denied = await app.runAssembly({id,analysis,source:source.replace(from,to)});
    assert.equal(denied.status, 400);
    assert.ok((await denied.json()).error.includes('part `'+part+'`: its card gives no '));
  }
  const response = await app.runAssembly({id,analysis});
  assert.equal(response.status, 200, await response.clone().text());
  const {probes} = JSON.parse((await response.json()).report).probe_series;
  // Lebow et al. Table 2 arithmetic means. Only the midspan node
  // translates vertically. Its mass is half the supported span mass.
  const span = .356, side = .025;
  for (const [name,E,moisture] of [
    ['control',8940,13.2], ['p1207',9179,14.5], ['p1379',9000,14.5], ['p1551',9084,14.3],
  ]) {
    const k = 48*(E*1e6)*(side**4/12)/span**3;
    const mass = 390*(1+moisture/100)*side**2*span/2;
    checkBendingStep(probes.find(p=>p.name===name+'_midspan'),100,k,mass,25e-6,1,201);
  }
});

test('oak heat compares three unfinished populations and refuses finish and retention swaps', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run native assembly analysis',
}, async t => {
  const app = await start(t, {cli:realCli, results:await resultsDirectory(t)});
  const id = 'oak_heat', analysis = 'stationary';
  const source = await readFile(join(repoRoot, galleryEntry(id).file), 'utf8');
  for (const [from,to,part] of [
    ['surface-finished 0','surface-finished 1','untreated'],
    ['oven-dry-mass-gain-percent 1.06','oven-dry-mass-gain-percent 3.65','borax'],
  ]) {
    const denied = await app.runAssembly({id,analysis,source:source.replace(from,to)});
    assert.equal(denied.status, 400);
    assert.ok((await denied.json()).error.includes('part `'+part+'`: its card gives no '));
  }
  const response = await app.runAssembly({id,analysis});
  assert.equal(response.status, 200, await response.clone().text());
  const {probes} = readAnalysisReport((await response.json()).report,id).analysis;
  // Table 5, no finish. Assume the International Table calorie, ΔT = 1 K.
  for (const [sample,k] of Object.entries({untreated:.1465,borax:.1495,boric_acid:.1570})) {
    const watts = (k*4186.8/3600)*.05*.1/.02;
    const p = probes.find(p=>p.name===sample+'_heat_rate');
    assert.ok(Math.abs(p.final-watts)<1e-12,sample);
  }
});

test('adhesive layers resolve separate cure histories and conduct through their thickness', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run native assembly analysis',
}, async t => {
  const app = await start(t, {cli:realCli, results:await resultsDirectory(t)});
  const id = 'adhesive_heat', analysis = 'stationary';
  const source = await readFile(join(repoRoot, galleryEntry(id).file), 'utf8');
  for (const [from,to,part] of [
    ['base-to-accelerator-volume-ratio 0.6666666666666666','base-to-accelerator-volume-ratio 1','epoxy'],
    ['cure-relative-humidity 0.5','cure-relative-humidity 0.3','rtv167'],
    ['cure-time 86400s','cure-time 14400s','tcf'],
    ['temperature 298.15K)','temperature 323.15K)','tcf'],
  ]) {
    const denied = await app.runAssembly({id,analysis,source:source.replace(from,to)});
    assert.equal(denied.status, 400);
    assert.ok((await denied.json()).error.includes('part `'+part+'`: its card gives no '));
  }
  const response = await app.runAssembly({id,analysis});
  assert.equal(response.status, 200, await response.clone().text());
  const {probes} = readAnalysisReport((await response.json()).report,id).analysis;
  // 1 K across 0.5 mm over 400 mm². Use the thermochemical calorie for RTV167.
  for (const [part,k] of Object.entries({epoxy:.3943,rtv167:.0005*4.184*100,tcf:1})) {
    const p = probes.find(p=>p.name===part+'_heat_rate');
    assert.ok(Math.abs(p.final-k*.02*.02/.0005)<1e-12,part);
  }
});

test('five metals conduct through equal faces and only the longer path loses half its heat flow', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run native assembly analysis',
}, async t => {
  const app = await start(t, {cli:realCli, results:await resultsDirectory(t)});
  const id = 'metal_heat', analysis = 'stationary';
  const source = await readFile(join(repoRoot, galleryEntry(id).file), 'utf8');
  const outside = source.replace('temperature 300K', 'temperature 270K');
  const denied = await app.runAssembly({id,analysis,source:outside});
  assert.equal(denied.status,400);
  assert.match((await denied.json()).error,/part `titanium`: its card gives no /);
  for (const length of [.01,.02]) {
    const edited = source.replace('box 0.01m', 'box '+length+'m');
    const response = await app.runAssembly({id,analysis,source:edited});
    assert.equal(response.status,200,await response.clone().text());
    const {probes} = readAnalysisReport((await response.json()).report,id).analysis;
    // MIL-HDBK-5J, Figures 5.4.1.0 and 4.2.1.0, and Ho et al.: the card's point at 300 K and its two neighbours.
    for (const [part,[below,k300,above]] of Object.entries({
      titanium:[[280,7.12],7.3,[325,7.43]], magnesium:[[275,72.4],76,[325,79.6]], tungsten:[[250,180],174,[350,167]],
      silver:[[250,429],429,[350,427]], gold:[[250,321],317,[350,314]],
    })) {
      // The mean of k(T) between the faces at 299.5 and 300.5 K, two straight lines that meet at 300 K.
      const slope = ([T,k]) => (k-k300)/(T-300);
      const k = k300 + (slope(above)-slope(below))/8;
      const rate = probes.find(p=>p.name===part+'_heat_rate');
      assert.equal(rate.unit,'W');
      const watts = k*.01*.01/(part==='titanium' ? length : .01);
      assert.ok(Math.abs(rate.final-watts)<1e-12,part);
    }
  }
});

test('limestone uses vertical conductivity at the measured core depths and porosities', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run native assembly analysis',
}, async t => {
  const app = await start(t, {cli:realCli, results:await resultsDirectory(t)});
  const id = 'limestone_heat', analysis = 'stationary';
  const result = await app.runAssembly({id,analysis});
  assert.equal(result.status,200,await result.clone().text());
  const {probes} = readAnalysisReport((await result.json()).report,id).analysis;
  // USGS OFR 87-184 Table 1, divided-bar disks only.
  for (const [depth,k] of [['704_0',3.27],['732_8',3.57],['749_4',3.07],['777_8',4.31]]) {
    const probe = probes.find(p=>p.name==='core_'+depth+'_heat_rate');
    assert.equal(probe.unit,'W');
    assert.ok(Math.abs(probe.final-k*.01*8/.05)<1e-12,depth);
  }
  const source = await readFile(join(repoRoot, galleryEntry(id).file), 'utf8');
  for (const [from,to] of [['source-porosity-fraction 0.067','source-porosity-fraction 0.012'],
    ['vertical-heat-flow 1','vertical-heat-flow 0'],['saturation-known 0','saturation-known 1']]) {
    const denied = await app.runAssembly({id,analysis,source:source.replace(from,to)});
    assert.equal(denied.status,400);
    assert.match((await denied.json()).error,/part `core_704_0`: its card gives no /);
  }
});

test('soil heat rates use each preparation and reject unsupported soil conditions', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run native assembly analysis',
}, async t => {
  const app = await start(t, {cli:realCli, results:await resultsDirectory(t)});
  const id = 'soil_heat', analysis = 'stationary';
  const result = await app.runAssembly({id,analysis});
  assert.equal(result.status,200,await result.clone().text());
  const {probes} = readAnalysisReport((await result.json()).report,id).analysis;
  // Łukawska et al., Tables 1–2. Use the mean of each specimen's three readings.
  const readings = {
    sand_dry:[.324,.324,.325], sand_saturated:[2.732,2.739,2.715],
    gravel_dry:[.229,.232,.234], gravel_saturated:[2.831,2.866,2.878],
    clay_dry:[.744,.749,.746], clay_natural:[1.861,1.875,1.880],
  };
  for (const [part,[a,b,c]] of Object.entries(readings)) {
    const probe = probes.find(p=>p.name===part+'_heat_rate');
    assert.equal(probe.unit,'W');
    assert.ok(Math.abs(probe.final-(a+b+c)/3/.1)<1e-11,part);
  }
  const source = await readFile(join(repoRoot, galleryEntry(id).file), 'utf8');
  for (const [part,from,to] of [
    ['sand_dry','effective-stress-known 0','effective-stress-known 1'],
    ['sand_saturated','source-fully-saturated 1','source-fully-saturated 0.5'],
    ['clay_dry','water-upper-bound-exclusive 1','water-upper-bound-exclusive 0'],
  ]) {
    const denied = await app.runAssembly({id,analysis,source:source.replace(from,to)});
    assert.equal(denied.status,400);
    assert.ok((await denied.json()).error.includes('part `'+part+'`: its card gives no '),part);
  }
});

test('pavement distinguishes compacted hot mix from its pure bitumen comparison', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run native assembly analysis',
}, async t => {
  const app = await start(t, {cli:realCli, results:await resultsDirectory(t)});
  const id = 'pavement_heat', analysis = 'stationary';
  const source = await readFile(join(repoRoot, galleryEntry(id).file), 'utf8');
  for (const [from,to] of [['air-void-fraction 0.0444','air-void-fraction 0.04'],
    ['pavement-mixture-with-aggregate 1','pavement-mixture-with-aggregate 0']]) {
    const denied = await app.runAssembly({id,analysis,source:source.replace(from,to)});
    assert.equal(denied.status,400);
    assert.match((await denied.json()).error,/part `hot_mix`: its card gives no /);
  }
  const result = await app.runAssembly({id,analysis});
  assert.equal(result.status,200,await result.clone().text());
  const {probes} = readAnalysisReport((await result.json()).report,id).analysis;
  // Each k is the mean of the card's k(T) between the faces at 25 and 35 °C. Jacob's bitumen is linear between
  // 20 and 80 °C. The mix reports 25, 30 and 35 °C.
  const binder = .167320 + (.171921-.167320)/6;
  for (const [name,k] of [['binder_heat_rate',binder],['mixture_heat_rate',(1.789+2*1.772+1.772)/4]]) {
    const probe = probes.find(p=>p.name===name);
    assert.equal(probe.unit,'W');
    assert.ok(Math.abs(probe.final-k*.01*10/.05)<1e-12,name);
  }
});

test('A572 gauge sections drive the slider at the frequency set by each measured modulus', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run native assembly analysis',
}, async t => {
  const app = await start(t, {cli:realCli, results:await resultsDirectory(t)});
  const id = 'a572_stiffness', analysis = 'transient';
  const source = await readFile(join(repoRoot, galleryEntry(id).file), 'utf8');
  for (const edit of [source.replace('a572-grade 50','a572-grade 60'), source.replace('873.15K','823.15K')]) {
    const denied = await app.runAssembly({id,analysis,source:edit});
    assert.equal(denied.status,400);
    assert.match((await denied.json()).error,/part(?: `|:)(room|hot)_coupon/);
  }
  const response = await app.runAssembly({id,analysis,source});
  assert.equal(response.status,200,await response.clone().text());
  const {probes} = readAnalysisReport((await response.json()).report,id).analysis;
  // Lee and Choi Table 5 moduli. A separate A36 reference sets the slider mass.
  const mass = 7805.73312827728*.2*.25*.25;
  for (const [key,e] of [['room_extension',206666e6],['hot_extension',81666e6]]) {
    const omega = Math.sqrt(e*.02*.006/(.05*mass));
    const x = probes.find(p=>p.name===key).values;
    assert.equal(x.length,161);
    for (const [i,value] of x.entries()) {
      const exact = Math.sin(omega*i/10000);
      assert.ok(Math.abs(omega*value/.005-exact)<.006, key+' sample '+i);
    }
  }
});

test('A615 bar areas and measured slopes determine extension without changing the mass', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run native assembly analysis',
}, async t => {
  const app = await start(t, {cli:realCli, results:await resultsDirectory(t)});
  const id = 'a615_tension', analysis = 'transient';
  const source = await readFile(join(repoRoot, galleryEntry(id).file), 'utf8');
  for (const edit of [source.replace('a615-grade 60','a615-grade 80'),
    source.replace('bar-number 3','bar-number 4')]) {
    const denied = await app.runAssembly({id,analysis,source:edit});
    assert.equal(denied.status,400);
    assert.match((await denied.json()).error,/part(?: `|:)bar_3/);
  }
  const response = await app.runAssembly({id,analysis,source});
  assert.equal(response.status,200,await response.clone().text());
  const {probes} = readAnalysisReport((await response.json()).report,id).analysis;
  const mass = 7805.73312827728*.2*.25*.25;
  const ksi = 1000*.45359237*9.80665/.0254**2;
  for (const [size,areaIn2,modulusKsi,proofKsi] of [[3,.11,28400,72.9],[5,.31,28300,83.7]]) {
    const omega = Math.sqrt(modulusKsi*ksi*areaIn2*.0254**2/(.5*mass));
    const x = probes.find(p=>p.name==='extension_'+size).values;
    assert.equal(x.length,301);
    for (const [i,value] of x.entries()) {
      assert.ok(Math.abs(omega*value/.24-Math.sin(omega*i/100000))<.001, 'bar '+size+' sample '+i);
      assert.ok(value >= 0 && modulusKsi*value/.5 < proofKsi);
    }
  }
});

test('tungsten beam oscillates at the cantilever frequency and converts bending energy to heat', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run native assembly analysis',
}, async t => {
  const app = await start(t, {cli:realCli, results:await resultsDirectory(t)});
  const id = 'tungsten_beam', analysis = 'transient';
  const source = await readFile(join(repoRoot, galleryEntry(id).file), 'utf8');
  for (const edit of [source.replaceAll('300K','400K'),source.replace('density-fraction 1','density-fraction 0.95')]) {
    const denied = await app.runAssembly({id,analysis,source:edit});
    assert.equal(denied.status,400);
    assert.match((await denied.json()).error,/part `beam`: its card gives no /);
  }
  for (const [temp,rho,e,cp] of [[300,19248,399.54e9,133],[500,19193,394.66e9,139]]) {
    const response = await app.runAssembly({id,analysis,source:source.replaceAll('300K',temp+'K')});
    assert.equal(response.status,200,await response.clone().text());
    const {probes} = readAnalysisReport((await response.json()).report,id).analysis;
    const tip = probes.find(p=>p.name==='tip_position').values;
    const heat = probes.find(p=>p.name==='beam_temperature').values;
    assert.equal(tip.length,401);
    // Positive-going zero crossings vs the Euler–Bernoulli fundamental.
    const crossings = [];
    for (let i=1; i<tip.length; i++) if (tip[i-1]<0 && tip[i]>=0)
      crossings.push((i-tip[i]/(tip[i]-tip[i-1]))/4000);
    const hz = (crossings.length-1)/(crossings.at(-1)-crossings[0]);
    const fundamental = 1.875104069**2 * .001 / (2*Math.PI*.1**2) * Math.sqrt(e/(12*rho));
    assert.ok(Math.abs(hz/fundamental-1)<.002, String(hz));
    // Initial modal mass is one quarter of the beam. At 1 m/s the available
    // energy per kg is 1/8 J, so even complete relaxation has a finite bound.
    assert.equal(heat[0],temp);
    assert.ok(heat.every((v,i)=>!i || v>=heat[i-1]));
    const fraction = 8*cp*(heat.at(-1)-temp);
    assert.ok(fraction>0 && fraction<1);
  }
});

test('wood panels use the declared layups, stock thicknesses and two distinct NIST fits', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run native assembly analysis',
}, async t => {
  const app = await start(t, {cli:realCli, results:await resultsDirectory(t)});
  const id = 'wood_panels', analysis = 'stationary';
  const source = await readFile(join(repoRoot, galleryEntry(id).file), 'utf8');
  for (const [from,to,part] of [
    ['ply-count 13','ply-count 7','birch'],
    ['nominal-thickness 0.022m','nominal-thickness 0.018m','p5_22'],
  ]) {
    const denied = await app.runAssembly({id,analysis,source:source.replace(from,to)});
    assert.equal(denied.status, 400);
    assert.ok((await denied.json()).error.includes('part `'+part+'`: its card gives no '));
  }
  const response = await app.runAssembly({id,analysis});
  assert.equal(response.status, 200, await response.clone().text());
  const {probes} = readAnalysisReport((await response.json()).report, id).analysis;
  // A = 1 m², ΔT = 1 K. Evaluate the two SRD 81 fits at 293.15 K.
  for (const [panel,watts] of Object.entries({
    birch:.17/.018, spruce:.13/.018, osb4:.13/.030, p5_18:.12/.018, p5_22:.12/.022,
    dry:(.10613+(.11298-.10613)*15.15/42)/.032,
    conditioned:(.12651+(.13110-.12651)*15.15/16)/.032,
  })) {
    const p = probes.find(p => p.name === panel+'_heat_rate');
    assert.ok(Math.abs(p.final - watts) < 1e-10, panel);
  }
});

test('silicon and alumina carry resistor heat at two currents', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run native system analysis',
}, async t => {
  const app = await start(t, {cli:realCli, results:await resultsDirectory(t)});
  const {source} = await (await fetch(app.url+'/api/system/examples/silicon_alumina')).json();
  const scene = JSON.parse(source);
  for (const [side, card] of [['a','silicon-high-purity-thermal-reference'], ['b','alumina-sintered-995-nist-munro-1997']]) {
    const rows = await readFile(join(repoRoot, 'data/matdb/seed-v1', card, 'properties.tsv'), 'utf8');
    const curve = rows.split('\n').find(row => row.startsWith('curve\tconductivity\t'));
    const knots = curve.split('\t')[7].split(',').map(pair => pair.split(':').map(Number));
    assert.deepEqual(scene.elements.stack['conductivity_'+side], knots.filter(([k]) => k >= 300 && k <= 700));
  }
  for (const [current, temperature] of [[4,513.2],[2,360.1]]) {
    scene.connections.find(c => c.prescribe === 'load.a').current_a = current;
    const response = await app.post('/api/system/run', {scene:JSON.stringify(scene)});
    assert.equal(response.status, 200, await response.clone().text());
    const {samples, totals, elements} = JSON.parse((await response.json()).report);
    const watts = current ** 2 * 5, final = samples.at(-1).values;
    assert.equal(elements.find(e => e.name === 'load').ledger.dissipated_j, watts * 30);
    assert.ok(Math.abs(totals.stored_change_j - (final['case.temperature_k'] - 320)) < 1e-8);
    assert.ok(Math.abs(totals.energy_residual_j) < 1e-8);
    assert.ok(Math.abs(final['stack.heat_rate_w'] - watts) < 0.01);
    // The 4 A limit is also solved independently in the A04 layered wall test.
    assert.ok(Math.abs(final['case.temperature_k'] - temperature) < 0.1);
  }
});

test('masonry wall balances both layers using the typed FSRI board ranges', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run native system analysis',
}, async t => {
  const app = await start(t, {cli:realCli, results:await resultsDirectory(t)});
  const {source} = await (await fetch(app.url+'/api/system/examples/masonry_wall')).json();
  const {elements} = JSON.parse(source);
  for (const [board, state] of [['stock','unconditioned'], ['dry','dried']]) {
    const {stdout} = await promisify(execFile)(realCli, ['--json','discover',
      `examples/material-discovery/fsri-wallboard-${board}.json`,
      `examples/assemblies/packs/fsri-gypsum-wallboard-${state}-2021.fsmcdpk`],
      {cwd:repoRoot, timeout:30000});
    const [k] = JSON.parse(stdout).candidates[0].properties;
    assert.equal(k.status, 'supported');
    assert.deepEqual(k.undeclared_axes, []);
    assert.deepEqual(elements['fsri_'+board].conductivity_b, [[288.15,k.lower_si],[318.15,k.upper_si]]);
  }
  const response = await app.post('/api/system/run', {scene:source});
  assert.equal(response.status, 200, await response.clone().text());
  const {samples,totals} = JSON.parse((await response.json()).report);
  assert.ok(Math.abs(totals.energy_residual_j) < 1e-9);
  const values = samples.at(-1).values;
  assert.equal(Object.keys(values).length, 5);
  // The first layer fixes the contact temperature. Integrate the second
  // layer's affine law exactly by evaluating it at its mean temperature.
  for (const [name, [ka, length, kb, slope]] of Object.entries({
    ordinary:[.72,.016,.16,0], type_x:[.72,.016,.14,0], ppw10_ordinary:[.29,.016,.16,0],
    fsri_stock:[.72,.0128,.152,.001/30], fsri_dry:[.72,.0128,.087,.003/30],
  })) {
    const q = values[name+'.heat_rate_w'];
    const contact = 293.65 - q * .1 / ka;
    assert.ok(contact > 292.65 && contact < 293.65, name);
    const meanK = kb + slope * ((contact + 292.65)/2 - 288.15);
    assert.ok(Math.abs(q - meanK * (contact - 292.65) / length) < 1e-8, name);
  }
});

test('dry concrete panels solve k A ΔT/L and refuse wet conductivity', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run native assembly analysis',
}, async t => {
  const app = await start(t, {cli:realCli, results:await resultsDirectory(t)});
  const id = 'concrete_panels', analysis = 'stationary';
  const source = await readFile(join(repoRoot, galleryEntry(id).file), 'utf8');
  const wet = source.replace('source-moisture-protocol 0', 'source-moisture-protocol 1');
  const rejected = await app.runAssembly({id, analysis, source:wet});
  assert.equal(rejected.status, 400);
  assert.match((await rejected.json()).error, /part `nac`: its card gives no /);
  const response = await app.runAssembly({id, analysis});
  assert.equal(response.status, 200, await response.clone().text());
  const {report} = await response.json();
  const {probes} = readAnalysisReport(report, id).analysis;
  // Moreno-Maroto et al., Table 2, w/c 0.45. Each face is 1 m², ΔT is 1 K.
  for (const [mix,k] of Object.entries({nac:1.88, ca25:1.39, argex:1.02})) {
    const probe = probes.find(p => p.name === mix+'_heat_rate');
    assert.equal(probe.unit, 'W');
    assert.ok(Math.abs(probe.final - k / 0.2) < 1e-12);
  }
});

test('retained native analyses keep distinct source, card, ledger and report bytes after edits', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run native assembly analysis',
}, async t => {
  const results = await resultsDirectory(t);
  const app = await start(t, {cli:realCli, results});
  const id = 'forced_oscillator', entry = galleryEntry(id);
  const source = await readFile(join(repoRoot, entry.file), 'utf8');
  const [card] = entry.materials;
  const expected = new Map();
  assert.equal((await app.runAssembly({id, analysis:'modal', results:'other'})).status, 400);
  assert.equal((await app.runAssembly({id, includeReport:'yes'})).status, 400);
  for (const text of [source, source.replace('200N/m', '800N/m')]) {
    const includeReport = text !== source;
    const res = await app.runAssembly({id, analysis:'modal', source:text, includeReport});
    assert.equal(res.status, 200, await res.clone().text());
    const {run, report, engineering, exportError} = await res.json();
    assert.equal(exportError, undefined);
    assert.equal(Boolean(engineering), includeReport);
    expected.set(run, {text, report, engineering});
  }
  assert.equal(expected.size, 2);
  const folders = await readdir(results);
  assert.equal(folders.length, 2);
  for (const folder of folders) {
    const dir = join(results, folder);
    const {run, report_content_hash} = JSON.parse(await readFile(join(dir, 'run.json'), 'utf8'));
    const {text, report, engineering} = expected.get(run);
    expected.delete(run);
    assert.equal(await readFile(join(dir, id+'.fsim'), 'utf8'), text);
    assert.deepEqual(await readFile(join(dir, basename(card))), await readFile(join(repoRoot, card)));
    assert.ok((await stat(join(dir, 'ledger.db'))).size > 0);
    assert.equal(await readFile(join(dir, 'observatory-report.json'), 'utf8'), report);
    if (engineering) {
      assert.equal(engineering.run, run);
      assert.equal(engineering.hash, report_content_hash);
      for (const ext of ['html','json'])
        assert.equal(await readFile(join(dir, run+'.report.'+ext), 'utf8'), engineering[ext]);
      assert.equal(JSON.parse(engineering.json).run_id, run);
    } else assert.equal(existsSync(join(dir, run+'.report.html')), false);
  }
});

test('assembly transport runs --json run then explain in private temp dir and cleans up (fixture)', nativeOnly, async t => {
  const child = await cliFixture(t, `
    if (args[1] === 'run') {
      const fsimPath = args[2];
      const source = readFileSync(fsimPath, 'utf8');
      writeFileSync(receipt + '.tmp', JSON.stringify({runArgs: args, source, cwd: process.cwd()}));
      renameSync(receipt + '.tmp', receipt);
      process.stdout.write(JSON.stringify({
        schema: 'frankensim.cli.result.v1',
        command: 'run',
        status: 'completed',
        run: 'a'.repeat(64),
      }) + '\\n');
    } else if (args[1] === 'explain') {
      const prior = JSON.parse(readFileSync(receipt, 'utf8'));
      writeFileSync(receipt + '.tmp', JSON.stringify({...prior, explainArgs: args}));
      renameSync(receipt + '.tmp', receipt);
      process.stdout.write(explainOut);
    } else {
      process.exitCode = 2;
    }
  `);
  const app = await start(t, {cli: child.path});
  const customSource = '(assembly "forced_oscillator" ; edited counterfactual)\n';
  const res = await app.runAssembly({id: 'forced_oscillator', analysis: 'transient', source: customSource});
  assert.equal(res.status, 200, await res.clone().text());
  const data = await res.json();
  assert.equal(data.id, 'forced_oscillator');
  assert.equal(data.analysis, 'transient');
  assert.equal(data.modified, true);
  assert.equal(data.run, 'a'.repeat(64));
  assert.equal(data.report, syntheticExplain);

  const rec = JSON.parse(await readFile(child.receipt, 'utf8'));
  assert.equal(rec.source, customSource);
  assert.deepEqual(rec.runArgs.slice(0, 2), ['--json', 'run']);
  assert.ok(isAbsolute(rec.runArgs[2]) && dirname(rec.runArgs[2]) === rec.cwd);
  assert.ok(rec.runArgs.includes('--materials'));
  assert.ok(rec.runArgs.includes('--analysis'));
  assert.equal(rec.runArgs.at(-1), 'transient');
  assert.deepEqual(rec.explainArgs.slice(0, 3), ['--json', 'explain', 'a'.repeat(64)]);
  await assert.rejects(access(rec.cwd), {code: 'ENOENT'});
  assert.equal((await app.statusNow()).busy, false);
});

const grayPlates = ['cooling-radiation-only','cooling-radiation','cooling-natural-radiation',
  'cooling-radiative-pulse','cooling-passive-pulse'];
test('G0 cooling project imports recover only reproducible picker settings, independent of filename', async t => {
  const app = await start(t);
  const open = source => readAssemblyFile(new File([source],'renamed.fsim'),app.url);
  for (const id of ['cooling-reference','cooling-pulsed','cooling-transient',...grayPlates,'heatsink-natural',
    'heatsink-fan','heatsink-fan-chip','heatsink-fan-pulse','heatsink-fan-enthalpy']) {
    const folder = id.startsWith('cooling-') ? 'data/reference-project' : 'examples/heatsink-fan';
    const source = await readFile(join(repoRoot,folder,id+'.fsim'),'utf8');
    const controls = {id};
    if (grayPlates.includes(id)) controls.reservoirK = 293.15;
    if (id.startsWith('heatsink-fan')) controls.speedPercent = 70;
    if (id === 'heatsink-fan') Object.assign(controls,{heatW:3,inletK:293.15,projectVersion:9});
    if (['heatsink-fan','heatsink-natural'].includes(id)) controls.fidelity = 'auto';
    if (id === 'heatsink-fan-chip') controls.placement = 'center';
    assert.deepEqual(await open(source),{coolingProject:controls});
    await assert.rejects(open(source + '\n(solver :fidelity "adaptive")'), /cooling controls/);
    await assert.rejects(open(source.replace(':card "',':card "other-')), /cooling controls/);
    if (id === 'heatsink-fan') {
      const edited = source.replace(':watts 3.0kg',':watts 2.75kg')
        .replace(':inlet-temperature 293.15K',':inlet-temperature 313.15K')
        .replace(':fidelity "auto"',':fidelity "adaptive"');
      assert.deepEqual(await open(edited),{coolingProject:{...controls,heatW:2.75,inletK:313.15,fidelity:'adaptive'}});
      for (const change of [edited.replace('2.75kg','3.51kg'),edited.replace('313.15K','293.14K'),
        edited.replace('2.75kg','2.750kg'),edited.replace(':duty 1.0',':duty 0.5'),
        edited.replace(':version 9 ',':version 18 '),edited.replace(':schema 9 ',':schema 18 ')])
        await assert.rejects(open(change),/cooling controls|inlet temperature/);
      // The native sizing export writes this same model at its own schema (18, then 19 with tube banks).
      for (const projectVersion of [18, 19]) {
        const exported = source.replace('(fsim-project :version 9 ',`(fsim-project :version ${projectVersion} `)
          .replace('(versions :schema 9 ',`(versions :schema ${projectVersion} `);
        assert.deepEqual(await open(exported),{coolingProject:{...controls,projectVersion}});
      }
    }
    if (grayPlates.includes(id)) {
      const at = k => open(source.replace(':reservoir-temperature 293.15K',':reservoir-temperature '+k+'K'));
      for (const k of ['270.0','315.23','350.0'])
        assert.deepEqual(await at(k),{coolingProject:{id,reservoirK:Number(k)}});
      for (const k of ['269.99','293.155','350.01','315.230']) await assert.rejects(at(k),/reservoir|controls/i);
    }
    if (controls.fidelity) {
      const adaptive = source.replace(':fidelity "auto"',':fidelity "adaptive"');
      assert.deepEqual(await open(adaptive),{coolingProject:{...controls,fidelity:'adaptive'}});
    }
    if (controls.speedPercent) {
      const at = ratio => open(source.replace(':speed-ratio 0.7',':speed-ratio '+ratio));
      for (const [ratio,speedPercent] of [['0.5',50],['0.57',57],['1.0',100],['2.0',200]])
        assert.deepEqual(await at(ratio),{coolingProject:{...controls,speedPercent}});
      for (const ratio of ['0.49','0.705','2.01']) await assert.rejects(at(ratio), /cooling/);
    }
  }
  await assert.rejects(open('(fsim-project :version 4 (metadata :name "../other"))'),/tracked cooling/);
  assert.equal((await fetch(app.url+'/runtime/project/other')).status,404);
  assert.equal((await app.statusNow()).busy,false);
});

test('G0 native cooling presets reopen by complete source without trusting filenames or edits', async t => {
  const app = await start(t);
  const open = text => readAssemblyFile(new File([text], 'unrelated.fsim'), app.url);
  for (const id of ['pulse-amplitude','pulse-peak','pulse-design','fan-case-design','power-design']) {
    const source = await readFile(join(repoRoot, 'examples/native-uncertainty', id + '.fsim'), 'utf8');
    const served = await fetch(app.url + '/runtime/study/' + id);
    assert.equal(await served.text(), source);
    assert.deepEqual(await open(source), {coolingPreset:id});
    if (id==='pulse-peak' || id==='pulse-amplitude') {
      const original = await readFile(join(repoRoot,'examples/native-uncertainty',id+'-adjoint.fsim'),'utf8');
      assert.deepEqual(await open(original),{coolingPreset:id,adjoint:true});
      await assert.rejects(open(original.replace(':max-solves 1',':max-solves 2')),/original cooling study/);
    }
    for (const altered of [source.replace(':seed 29',':seed 30'),source.replace('.stl','-other.stl'),
      source.replace(/:wall-time \d+s/, ':wall-time 1s')])
      await assert.rejects(open(altered), /original cooling study/);
  }
  assert.equal((await fetch(app.url + '/runtime/study/unrelated')).status, 404);
  assert.equal((await app.statusNow()).busy, false);
});

test('G0 heatsink import matches the full study and both quick downloads, independent of filename', async t => {
  const app = await start(t);
  const open = text => readAssemblyFile(new File([text], 'renamed.fsim'), app.url);
  const original = await readFile(join(repoRoot, 'examples/heatsink-fan/heatsink-compliance.fsim'), 'utf8');
  const quick = original.replace(':samples 32', ':samples 8').replace('600s', '50s');
  assert.deepEqual(await open(original), {coolingTarget:80,limit:32});
  assert.deepEqual(await open(quick), {coolingTarget:80});
  assert.deepEqual(await open(quick.replace('0.8 :alpha', '0.5 :alpha')), {coolingTarget:50});
  for (const text of [original.replace(':samples 32',':samples 31'),original.replace('0.8 :alpha','0.5 :alpha'),
    quick.replace('0.8 :alpha','0.9 :alpha'), quick.replace(':seed 31', ':seed 32'),
    quick.replace('50s','60s'), quick.replace(':samples 8', ':samples 9'), quick.replace('heatsink.stl','other.stl'),
    quick.replace('aa6061','other'), quick.replace('heatsink-fan.fsim','other.fsim')])
    await assert.rejects(open(text), /heatsink/);
});

test('cooling accepts only a tracked example and requires the native CLI', async t => {
  const app = await start(t);
  const post = data => app.post('/api/cooling/run', data);
  for (const input of [null, {}, {id:'other'}, {id:['cooling-reference']}, {id:'cooling-reference', file:'plate.stl'}])
    assert.equal((await post(input)).status, 400);
  for (const speedPercent of [undefined, null, '70', [70], 49, 70.5, 201])
    assert.equal((await post({id:'heatsink-fan', speedPercent})).status, 400);
  assert.equal((await post({id:'cooling-reference', speedPercent:70})).status, 400);
  assert.equal((await post({id:'heatsink-natural', speedPercent:0})).status, 400);
  assert.equal((await post({id:'heatsink-fan', speedPercent:70, source:'custom'})).status, 400);
  assert.equal((await post({id:'heatsink-fan', speedPercent:70})).status, 503);
  const point = {id:'heatsink-fan',speedPercent:70,heatW:2,inletK:313.15};
  assert.equal((await post(point)).status,503);
  // Both native sizing export schemas are admitted; only the missing CLI refuses them.
  for (const projectVersion of [18, 19])
    assert.equal((await post({...point,projectVersion})).status,503);
  for (const edit of [{heatW:null},{heatW:1.99},{heatW:3.51},{heatW:'3'},{inletK:[300]},
    {inletK:null},{inletK:293},{inletK:313.16},{projectVersion:10},{projectVersion:'18'},{projectVersion:20},
    {id:'heatsink-fan-pulse'},{id:'heatsink-fan-chip',placement:'edge'}])
    assert.equal((await post({...point,...edit})).status,400);
  assert.equal((await post({id:'heatsink-natural',heatW:3})).status,400);
  const chip = {id:'heatsink-fan-chip', speedPercent:70, placement:'center'};
  for (const edit of [{placement:undefined},{placement:'custom'},{placement:['edge']},{speedPercent:0},
    {fidelity:'adaptive'},{project:'other.fsim'},{watts:4},{id:'heatsink-fan'}])
    assert.equal((await post({...chip,...edit})).status, 400);
  assert.equal((await post(chip)).status, 503);
  for (const id of ['heatsink-fan-enthalpy','heatsink-fan-pulse']) {
    assert.equal((await post({id, speedPercent:70})).status,503);
    for (const edit of [{speedPercent:201},{speedPercent:'70'},{storage:'custom'},{fidelity:'adaptive'},{placement:'edge'}])
      assert.equal((await post({id,speedPercent:70,...edit})).status,400);
  }
  for (const fidelity of ['ladder', null, ['adaptive'], 1])
    assert.equal((await post({id:'heatsink-fan', speedPercent:70, fidelity})).status, 400);
  assert.equal((await post({id:'heatsink-natural', fidelity:'adaptive', speedPercent:70})).status, 400);
  assert.equal((await post({id:'cooling-transient', fidelity:'adaptive'})).status, 400);
  assert.equal((await post({id:'heatsink-natural', fidelity:'adaptive'})).status, 503);
  for (const target of [undefined, '80', 0.8, [50], 99])
    assert.equal((await post({id:'heatsink-compliance', target})).status, 400);
  assert.equal((await post({id:'heatsink-compliance', target:80, samples:32})).status, 400);
  assert.equal((await post({id:'heatsink-compliance', target:80})).status, 503);
  const full = {id:'heatsink-compliance',target:80,limit:32};
  assert.equal((await post(full)).status,503);
  for (const edit of [{target:50},{limit:64},{resume:'other.db'},{resume:null},{budget:32},{ledger:'other.db'}])
    assert.equal((await post({...full,...edit})).status,400);
  for (const id of ['fan-case-design','power-design','pulse-design','pulse-amplitude','pulse-peak']) {
    assert.equal((await post({id,project:'custom.fsim'})).status, 400);
    assert.equal((await post({id,speedPercent:70})).status, 400);
    assert.equal((await post({id})).status, 503);
  }
  assert.equal((await post({id:'cooling-reference'})).status, 503);
  for (const id of ['pulse-peak','pulse-amplitude']) {
    assert.equal((await post({id,adjoint:true})).status,503);
    for (const edit of [{adjoint:'true'},{adjoint:true,inputs:[]},{adjoint:1}])
      assert.equal((await post({id,...edit})).status,400);
  }
  assert.equal((await post({id:'cooling-reference',reservoirK:300})).status,400);
  for (const id of grayPlates) {
    assert.equal((await post({id})).status,503);
    assert.equal((await post({id,surface:'other.fsmcdpk'})).status,400);
    assert.equal((await post({id,reservoirK:'350'})).status,400);
  }
  assert.equal((await app.statusNow()).busy, false);
  const expired = await start(t, {cli:process.execPath, deadline:0});
  const res = await expired.post('/api/cooling/run', {id:'cooling-transient'});
  assert.equal(res.status, 400);
  assert.match((await res.json()).error, /budget/);
  const stopped = await expired.post('/api/cooling/run', {id:'heatsink-compliance', target:50});
  assert.match((await stopped.json()).error, /budget/);
  const interrupted = await expired.post('/api/cooling/run', {id:'power-design'});
  assert.match((await interrupted.json()).error, /budget/);
  const startup = await expired.post('/api/cooling/run', {id:'pulse-amplitude'});
  assert.match((await startup.json()).error, /budget/);
  assert.equal((await expired.statusNow()).busy, false);
});

test('G0 imported probability upper bound must be strictly below the target to decide against it', () => {
  // One failure, Beta(1/2,1/2) upper endpoint 1 - alpha / 2. Parser fixture only.
  const study = {schema:'frankensim.cli.native-uncertainty-result.v1', driver:'native-cooling-uncertainty-v1',
    authority:'Estimated', method:'monte-carlo', correlation:'independent', qoi:'temperature-max',
    temperature_observation:'native-final-state', unit:'K', temperature_limit_k:300, study_id:'a'.repeat(64),
    seed:'7', failure:null, samples_evaluated:1, samples_planned:1, evaluations_attempted:1,
    observations:[{ordinal:0, parameters:[1], value_k:301}], status:'decision-reached', termination:'probability-target',
    compliance:{method:'bernoulli-beta-half-mixture', alpha:0.05, required_probability:0.99,
      min_decision_samples:1, samples_evaluated:1, empirical_probability_of_compliance:0,
      probability_confidence_sequence:[0,0.975], decision:'below-probability-target'}};
  assert.equal(readProbabilityStudy(study).passes, 0);
  study.compliance.required_probability = 0.975;
  assert.throws(() => readProbabilityStudy(study), /decision/);
  study.compliance.decision = 'indeterminate';
  study.status = 'budget-exhausted';
  study.termination = 'lifetime-sample-budget';
  assert.equal(readProbabilityStudy(study).passes, 0);
  study.termination = 'wall-time';
  assert.throws(() => readProbabilityStudy(study), /probability study/);
  study.termination = 'invocation-sample-budget';
  assert.throws(() => readProbabilityStudy(study), /probability study/);
  study.samples_planned = 2;
  assert.equal(readProbabilityStudy(study).paused,true);
  for (const termination of ['lifetime-sample-budget','wall-budget','cancelled','child-budget'])
    assert.throws(() => readProbabilityStudy({...study,termination}), /probability study/);
});

test('a heatsink deadline reports progress without publishing a partial decision (transport fixture)', nativeOnly, async t => {
  const child = await cliFixture(t, `
    console.log(JSON.stringify({command:'study', status:'budget-exhausted',
      receipt:{termination:'wall-budget', samples_completed:6, samples_planned:8}}));
    process.exitCode = 6;
  `);
  const app = await start(t, {cli:child.path});
  const response = await app.post('/api/cooling/run', {id:'heatsink-compliance', target:80});
  assert.equal(response.status, 400);
  const body = await response.json();
  assert.deepEqual(Object.keys(body), ['error']);
  assert.match(body.error, /50-second limit.*6 of 8 samples.*No probability decision/);
});

test('G0 startup comparisons allow equal temperatures but never double count one solve', () => {
  // Parser fixture. Every trial reaches its maximum at the endpoint.
  const peak = {schema:'frankensim.cli.native-uncertainty-result.v1', driver:'native-cooling-uncertainty-v1',
    status:'completed', termination:'fixed-sample-count', failure:null, authority:'Estimated', unit:'K',
    seed:'29', method:'monte-carlo', correlation:'independent', temperature_limit_k:348.15,
    evaluations_attempted:8, samples_planned:8, samples_evaluated:8, study_id:'a'.repeat(64),
    qoi:'temperature-peak', temperature_observation:'fine-grid-sampled-peak-including-initial',
    observations:Array.from({length:8}, (_,i) => ({ordinal:i, parameters:[0.7,294+i], value_k:294+i,
      run:String(i).repeat(64), project_hash:'b'.repeat(64), qoi_receipt:'c'.repeat(64)}))};
  const final = {...peak, study_id:'d'.repeat(64), qoi:'temperature-max', temperature_observation:'native-final-state'};
  assert.equal(readStartupPair(peak,final).largest.gap, 0);
  peak.observations[7].run = peak.observations[0].run;
  assert.throws(() => readStartupPair(peak,final), /sample 8/);
});

test('G0 field replay needs a live study and never accepts sample coordinates from the client', async t => {
  const app = await start(t,{cli:process.execPath});
  for (const id of ['pulse-peak','pulse-amplitude','heatsink-compliance']) {
    const input = {id,studyId:'a'.repeat(64),trialRun:'b'.repeat(64)};
    const missing = await app.post('/api/cooling/run',input);
    assert.equal(missing.status,400);
    assert.match((await missing.json()).error,/Run this study again/);
    for (const extra of [{parameters:[1,298.15]}, {studyId:'bad'}, {trialRun:'bad'}, {adjoint:true}, {target:50}])
      assert.equal((await app.post('/api/cooling/run',{...input,...extra})).status,400);
  }
});

async function checkSampleFields(app,id,study,final=study) {
  const input = {id,studyId:study.study_id,trialRun:study.observations[0].run};
  for (const extra of [{studyId:'0'.repeat(64)}, {trialRun:'0'.repeat(64)}, {speedPercent:70}])
    assert.equal((await app.post('/api/cooling/run',{...input,...extra})).status,400);
  for (const s of study.observations) {
    const response = await app.post('/api/cooling/run',{...input,trialRun:s.run});
    const {snapshot,error,files} = await response.json();
    assert.equal(response.status,200,error);
    const field = validateMeshSnapshot(snapshot), c = field.cooling;
    const endpoint = final.observations[s.ordinal].value_k;
    assert.equal(c.run,s.run);
    assert.equal(c.endpoint?.time,study === final ? undefined : 2);
    assert.equal(Math.max(...field.mesh.fields[c.field].values[0]),endpoint);
    assert.ok(files.project.includes(':inlet-temperature '+s.parameters[1]+'K'));
    if (id === 'heatsink-compliance') {
      const {coolingProject} = await readAssemblyFile(new File([files.project],'draw.fsim'),app.url);
      assert.deepEqual([coolingProject.heatW,coolingProject.inletK],s.parameters);
    }
    const report = JSON.parse(field.cooling_report);
    assert.equal(report.stages.find(row => row.stage==='qoi').receipt_hash,s.qoi_receipt);
    assert.equal(report.lineage.find(row => row.label==='project canonical source').hash,s.project_hash);
    for (const k of ['qoi_receipt','project_hash','run'])
      assert.equal(matchesCoolingSample(report,c,{...s,[k]:'0'.repeat(64)},endpoint),false);
    if (s.value_k > endpoint)
      assert.equal(matchesCoolingSample(report,c,s,s.value_k),false);
  }
}

test('G1/G3 sampled peak adjoints agree with six independent forward perturbations', {
  skip: !realCli && 'Set OBSERVATORY_CLI for native sampled peak adjoints',
}, async t => {
  const app = await start(t,{cli:realCli});
  const controls = [];
  for (const id of ['pulse-peak','pulse-amplitude']) {
    const response = await app.post('/api/cooling/run',{id,adjoint:true});
    const {peak,final,error} = await response.json();
    assert.equal(response.status,200,error);
    const p = JSON.parse(peak), f = JSON.parse(final);
    const {control} = readStartupPair(p,f,id);
    controls.push(control);
    assert.equal(control.branch.time_s,2);
    assert.equal(control.branch.active_ties,1);
    assert.ok(control.estimate.controlled_standard_error_k < control.estimate.raw_standard_error_k);
    for (const mutate of [c => c.gradient.reverse(),c => c.calibration.probes[0].parameters[0]=0,
      c => c.sampled_peak_branch.time_s=0,c => c.calibration.sampled_peak_branch.active_vertex++,
      c => c.estimate.controlled_mean_k+=1,c => c.estimate.raw_standard_error_k=0,
      c => c.sampled_peak_branch.unique_maximum_derivative_claim=true]) {
      const bad = structuredClone(p);
      mutate(bad.mean_control);
      assert.throws(() => readStartupPair(bad,f,id),/startup/i);
    }
    const tied = structuredClone(p);
    const c = tied.mean_control;
    for (const b of [c.sampled_peak_branch,c.calibration.sampled_peak_branch]) {
      b.active_ties=2;
      b.unique_sampled_maximum=false;
    }
    assert.equal(readStartupPair(tied,f).control.branch.active_ties,2);
  }
  // Narrow, symmetric intervals about the same nominal inputs. Every probe
  // observes the whole sampled trajectory, independent of reverse mode.
  const cwd = await testDirectory(t);
  for (const path of ['examples/heatsink-fan/heatsink.stl','examples/heatsink-fan/heatsink-fan-pulse.fsim',
      'data/reference-project/aa6061.fsmcdpk'])
    await writeFile(join(cwd,path.split('/').at(-1)),await readFile(join(repoRoot,path)),{flag:'wx'});
  const source = `(fsim-uncertainty-study
    :version 3 :project "heatsink-fan-pulse.fsim"
    :samples 2 :seed 29 :wall-time 60s :method monte-carlo :correlation independent
    :mean-control (coordinate-secant :max-solves 6) :qoi "temperature-peak"
    :geometry ((mesh :role "heatsink" :path "heatsink.stl" :unit "m" :max-hole-edges 0))
    :materials ("aa6061.fsmcdpk") :interfaces ()
    :parameters (
      (uniform :name "fan" :target fan-speed-ratio :entity "heatsink-bank" :low 0.699 :high 0.701)
      (uniform :name "power" :target power-schedule-scale :entity "metal" :low 0.999 :high 1.001)
      (uniform :name "air" :target air-inlet-temperature :entity "metal" :low 298.14K :high 298.16K)))`;
  await writeFile(join(cwd,'secant.fsim'),source,{flag:'wx'});
  const cli = async (cmd,arg) => JSON.parse((await promisify(execFile)(realCli,
    ['--json',cmd,arg,'secant.db'],{cwd,timeout:60000})).stdout);
  const {run} = await cli('study','secant.fsim');
  await cli('report',run);
  const report = JSON.parse(await readFile(join(cwd,run+'.json'),'utf8'));
  const probes = report.mean_control.calibration.probes;
  assert.equal(probes.length,6);
  const [fan,power] = controls;
  assert.deepEqual(fan.branch,power.branch);
  assert.equal(fan.gradient[1],power.gradient[1]);
  for (const [i,g] of [fan.gradient[0],power.gradient[0],fan.gradient[1]].entries()) {
    const lo = probes[2*i], hi = probes[2*i+1];
    const slope = (hi.value_k-lo.value_k)/(hi.parameters[i]-lo.parameters[i]);
    console.log('Peak sensitivity',i,'adjoint',g,'central difference',slope);
    assert.ok(Math.abs(g-slope)<1e-5,'peak coordinate '+i);
  }
});

test('G3 startup peak and endpoint compare only on identical native trajectories', {
  skip: !realCli && 'Set OBSERVATORY_CLI to exercise both native startup studies',
}, async t => {
  const app = await start(t, {cli:realCli});
  let prior;
  for (const id of ['pulse-amplitude','pulse-peak']) {
    const response = await app.post('/api/cooling/run', {id});
    const {peak, final, error, snapshot} = await response.json();
    assert.equal(response.status, 200, error);
    assert.equal(snapshot, undefined);
    const p = JSON.parse(peak), f = JSON.parse(final);
    assert.equal(p.qoi, 'temperature-peak');
    assert.equal(f.qoi, 'temperature-max');
    const gaps = p.observations.map(({value_k, ...identity}, i) => {
      const {value_k:end, ...other} = f.observations[i];
      assert.deepEqual(identity, other);
      return value_k - end;
    });
    assert.equal(gaps.length, 8);
    assert.ok(gaps.every(v => v >= 0));
    if (id === 'pulse-amplitude') assert.ok(gaps.includes(0) && Math.max(...gaps) > 0);
    await checkSampleFields(app,id,p,f);
    const open = (text, onStartup) => readImport([new File([text],'final.json'), new File([peak],'peak.json')], {onStartup});
    let result;
    assert.equal(await open(final, (files, study) => {
      assert.deepEqual(files, {peak,final});
      result = study;
    }), null);
    assert.deepEqual(result.rows.map(row => row.gap), gaps);
    assert.equal(result.largest.sample, gaps.indexOf(Math.max(...gaps)) + 1);
    for (const bad of [prior, peak, JSON.stringify({...f, samples_evaluated:7}),
      JSON.stringify({...f, status:'budget-exhausted'}), ...['run','project_hash','qoi_receipt','parameters','value_k'].map(key => {
        const changed = structuredClone(f);
        changed.observations[7][key] = key === 'value_k' ? p.observations[7].value_k + 1 : f.observations[0][key];
        return JSON.stringify(changed);
      })].filter(Boolean)) await assert.rejects(open(bad, assert.fail), /startup/i);
    prior = final;
  }
});

test('G3 changing only the target changes the decision, keeping all eight native solves', {
  skip: !realCli && 'Set OBSERVATORY_CLI to exercise native probability decisions',
}, async t => {
  const app = await start(t, {cli:realCli});
  let previous;
  for (const target of [80, 50]) {
    const response = await app.post('/api/cooling/run', {id:'heatsink-compliance', target});
    const {error, report, source, snapshot} = await response.json();
    assert.equal(response.status, 200, error);
    assert.equal(snapshot, undefined);
    assert.match(source, /:samples 8\s/);
    assert.deepEqual(await readAssemblyFile(new File([source], 'quick.fsim'), app.url), {coolingTarget:target});
    assert.ok(source.includes(':required-probability ' + target / 100));
    const result = JSON.parse(report);
    const {observations, compliance} = result;
    assert.equal(observations.length, 8);
    assert.ok(observations.every(row => row.value_k <= result.temperature_limit_k));
    // For n successes without a failure the Beta(1/2,1/2) mixture has a closed-form lower bound.
    const moment = observations.reduce((v, _, i) => v * (i + 0.5) / (i + 1), 1);
    const [lo, hi] = compliance.probability_confidence_sequence;
    assert.ok(Math.abs(lo - (0.05 * moment) ** (1 / 8)) < 1e-10);
    assert.equal(hi, 1);
    assert.equal(compliance.decision, target === 80 ? 'indeterminate' : 'meets-probability-target');
    if (previous) {
      assert.deepEqual(observations, previous.observations);
      const stale = await app.post('/api/cooling/run',{id:'heatsink-compliance',
        studyId:previous.study_id,trialRun:observations[0].run});
      assert.equal(stale.status,400);
    } else await checkSampleFields(app,'heatsink-compliance',result);
    previous = result;
    const open = text => readImport([{name:'study.json', size:text.length, text:async () => text}],
      {onProbability:original => assert.equal(original, report)});
    assert.equal(await open(report), null);
    for (const altered of [{failure:'interrupted'}, {observations:observations.slice(1)},
      {compliance:{...compliance, decision:'below-probability-target'}}, {temperature_limit_k:250}])
      await assert.rejects(open(JSON.stringify({...result,...altered})), /probability study/i);
  }
});

test('G3 the 80% heatsink policy resumes its original draws and stops at the first all-pass crossing', {
  skip: !realCli && 'Set OBSERVATORY_CLI to exercise native probability checkpoints',
}, async t => {
  const app = await start(t,{cli:realCli});
  const source = await readFile(join(repoRoot,'examples/heatsink-fan/heatsink-compliance.fsim'),'utf8');
  const post = resume => app.post('/api/cooling/run',{id:'heatsink-compliance',target:80,limit:32,resume});
  let resume, previous;
  // For all passes, Beta(1/2,1/2) mixture mass has this closed form.
  // Find the first crossing independently of both the solver and batch sizes.
  let mass = 1, first;
  const lower = [0];
  for (let n=1; n<=32; n++) {
    mass *= (n-0.5)/n;
    lower.push((0.05*mass)**(1/n));
    if (n>=8 && lower[n]>=0.8) first ??= n;
  }
  assert.ok(first>16);
  do {
    const before = previous?.samples_evaluated ?? 0;
    const response = await post(resume);
    const data = await response.json();
    assert.equal(response.status,200,`after ${before} draws: ${data.error}`);
    assert.equal(data.source,source);
    const {report:r,passes,paused} = readProbabilityStudy(JSON.parse(data.report));
    const n = r.samples_evaluated;
    assert.equal(n,Math.min(first,before+(before===0 ? 8 : before<16 ? 4 : 2)));
    assert.equal(passes,n);
    assert.ok(Math.abs(r.compliance.probability_confidence_sequence[0]-lower[n])<1e-10);
    assert.equal(paused,n<first);
    assert.equal(r.compliance.decision,paused ? 'indeterminate' : 'meets-probability-target');
    if (previous) {
      assert.equal(r.study_id,previous.study_id);
      assert.deepEqual(r.observations.slice(0,before),previous.observations);
      assert.equal((await post(resume)).status,400);
    }
    if (paused) assert.match(data.resume,/^study-[a-f0-9]{64}$/);
    else assert.equal(data.resume,undefined);
    previous=r;
    resume=data.resume;
  } while (resume);
});

for (const id of ['fan-case-design','power-design','pulse-design']) {
  test('G3 native sizing replays the exact selected project and checks its evidence · ' + id, {
    skip: !realCli && 'Set OBSERVATORY_CLI to run native cooling design studies',
  }, async t => {
    const app = await start(t, {cli:realCli});
    const response = await app.post('/api/cooling/run', {id});
    const {snapshot, files, error} = await response.json();
    assert.equal(response.status, 200, error);
    assert.equal((await app.statusNow()).busy, false);
    const snap = validateMeshSnapshot(snapshot);
    const design = JSON.parse(snap.cooling_design);
    const {selected, history, temperature_limit_k:limit} = design;
    assert.equal(snap.cooling.run, selected.run);
    assert.equal(snap.cooling.outcome, 'indeterminate');
    assert.equal(limit, snap.cooling.limit - snap.cooling.required);
    assert.ok(selected.temperature_k <= limit);
    const fieldPeak = id === 'pulse-design' ? selected.final_temperature_k : selected.temperature_k;
    assert.ok(Math.abs(snap.cooling.peak-fieldPeak) <= 0.5e-6);
    const replay = JSON.parse(snap.cooling_report);
    for (const stage of ['qoi','conduction'])
      assert.equal(replay.stages.find(s => s.stage===stage).receipt_hash,selected[stage+'_receipt']);
    assert.equal(snap.cooling.design.rows.length, design.evaluations_completed);
    const inspect = (trialRun,extra) => app.post('/api/cooling/run',{id,studyId:design.study_id,trialRun,...extra});
    const trials = design.case_evaluations?.map(c => c.observation) ?? history;
    const other = trials.find(t => t.run !== selected.run).run;
    for (const response of [await inspect(selected.run),await inspect('0'.repeat(64)),
        await inspect(other,{studyId:'0'.repeat(64)}),await inspect(other,{source:'(project)'})])
      assert.equal(response.status,400);
    const trialFields = new Map();
    for (const [i,trial] of trials.entries()) {
      assert.equal(snap.cooling.design.rows[i].run,trial.run);
      if (trial.run === selected.run) continue;
      const res = await inspect(trial.run);
      const data = await res.json();
      assert.equal(res.status,200,id+' trial '+i+' '+data.error);
      const field = validateMeshSnapshot(data.snapshot);
      assert.equal(field.cooling.run,trial.run);
      assert.equal(field.cooling.design,undefined);
      const report = JSON.parse(field.cooling_report);
      for (const k of ['qoi_receipt','conduction_receipt','project_hash'])
        assert.equal(matchesSizingObservation(report,field.cooling,{...trial,[k]:'0'.repeat(64)}),false);
      const values = field.mesh.fields[field.cooling.field].values[0];
      assert.equal(Math.max(...values),trial.final_temperature_k ?? trial.temperature_k);
      trialFields.set(trial.run,values);
    }
    const studyFile = new File([snap.cooling_design],design.study_id+'.json');
    const fieldFile = new File([files.field],selected.run+'.field.vtu');
    const reportFile = new File([snap.cooling_report],selected.run+'.report.json');
    const reopen = study => readImport([study,fieldFile,reportFile],{lengthUnit:'m'});
    assert.deepEqual((await reopen(studyFile)).cooling.design,snap.cooling.design);
    await assert.rejects(readImport([studyFile]),/sizing JSON together/i);
    await assert.rejects(reopen({name:'study.json',text:async()=>'',size:8388609}),/8 MiB/);
    await assert.rejects(reopen(new File([snap.cooling_design.replaceAll(selected.run,'b'.repeat(64))],'other.json')),/sizing/i);
    const reject = change => {
      const copy = structuredClone(design);
      change(copy);
      assert.throws(() => validateMeshSnapshot({...snap,cooling_design:JSON.stringify(copy)}), /sizing/i);
    };
    reject(r => r.selected.run='a'.repeat(64));
    reject(r => r.selected.temperature_k-=1);
    reject(r => r.status='budget-exhausted');
    reject(r => r.temperature_limit_k+=1);
    reject(r => r.selected.qoi_receipt=r.selected.conduction_receipt);
    const changed = structuredClone(replay);
    changed.lineage.find(x => x.label==='project canonical source').hash = selected.run;
    assert.throws(() => validateMeshSnapshot({...snap,cooling_report:JSON.stringify(changed)}), /sizing/i);
    if (id==='pulse-design') {
      assert.equal(snap.cooling.endpoint.time,2);
      assert.equal(design.selected_operating_case,'warm-intake');
      assert.equal(selected.power_schedule_scale,3);
      assert.ok(files.project.includes(':inlet-temperature 303.15K'));
      assert.ok(files.project.includes(':until 0.25s :watts 60.0kg'));
      assert.ok(files.project.includes(':until 2.0s :watts 0.0kg'));
      const [off, warm, coolPulse, warmPulse] = snap.cooling.design.rows;
      assert.equal(off.time,0);
      assert.ok(Math.abs(off.temperature-293.15)<1e-6);
      assert.ok(warm.final > off.final && warm.final < warmPulse.final);
      assert.equal(coolPulse.time,0.25);
      assert.ok(coolPulse.temperature > coolPulse.final);
      assert.equal(warmPulse.time,2);
      assert.equal(warmPulse.temperature,warmPulse.final);
      // Reproduce the other cases through the public CLI. Subtract at
      // matching vertices because the hottest point can move with the inlet.
      const fields = [];
      for (const {operating_case,observation} of design.case_evaluations) {
        if (observation.run === selected.run) {
          fields.push(snap.mesh.fields[snap.cooling.field].values[0]);
          continue;
        }
        const cwd = await testDirectory(t), project = join(cwd,'pulse.fsim'), ledger = join(cwd,'run.db');
        const source = files.project.replace(':inlet-temperature 303.15K',
          ':inlet-temperature '+(operating_case==='cool-intake'?'293.15':'303.15')+'K')
          .replace('0.25s :watts 60.0kg', '0.25s :watts '+(20*observation.power_schedule_scale).toFixed(1)+'kg');
        await writeFile(project,source,{flag:'wx'});
        const invoke = async (cmd,...args) => JSON.parse((await promisify(execFile)(realCli,
          ['--json',cmd,project,...args],{cwd,timeout:15000})).stdout);
        await invoke('import',join(repoRoot,'examples/heatsink-fan/heatsink.stl'),ledger,'--unit','m','--max-hole-edges','0');
        const {run} = await invoke('run',ledger,'--materials',join(repoRoot,'data/reference-project/aa6061.fsmcdpk'));
        assert.equal(run,observation.run);
        const {mesh} = parseVTU(await readFile(join(cwd,run+'.field.vtu'),'utf8'),{lengthUnit:'m',time:2});
        assert.deepEqual(mesh.positions_m,snap.mesh.positions_m);
        const values = mesh.fields[snap.cooling.field].values[0];
        assert.equal(Math.max(...values),observation.final_temperature_k);
        assert.deepEqual(trialFields.get(run),values);
        fields.push(values);
      }
      const [a,b,c,d] = fields;
      const residual = Math.max(...a.map((v,i) => Math.abs((d[i]-b[i])-(c[i]-v))));
      console.log('pulse vertices='+a.length+' max superposition error (K)='+residual);
      assert.ok(residual < 1e-6);
      reject(r => r.case_evaluations.pop());
      reject(r => r.operating_cases[1].inputs[0].value = 293.15);
      reject(r => r.selected_operating_case = 'cool-intake');
      reject(r => r.selected.final_temperature_k -= 1);
      reject(r => r.case_evaluations[2].observation.time_s = 2);
      reject(r => r.case_evaluations[2].observation.temperature_k = 290);
      reject(r => r.case_evaluations[2].observation.power_schedule_scale = 2);
      reject(r => r.temperature_observation = 'steady');
      reject(r => r.termination = 'target-bracketed');
      reject(r => r.history[1].time_s = 0.25);
    } else if (id==='fan-case-design') {
      assert.equal(selected.fan_speed_ratio,0.6);
      assert.equal(design.selected_operating_case,'warm-rated-load');
      const {coolingProject} = await readAssemblyFile(new File([files.project],'chosen.fsim'),app.url);
      assert.deepEqual(coolingProject,
        {id:'heatsink-fan',speedPercent:60,heatW:3,inletK:303.15,projectVersion:19,fidelity:'auto'});
      const rerun = await app.post('/api/cooling/run',coolingProject);
      const fresh = await rerun.json();
      assert.equal(rerun.status,200,fresh.error);
      assert.equal(fresh.files.project,files.project);
      assert.equal(fresh.files.field,files.field);
      assert.equal(fresh.snapshot.cooling.run,selected.run);
      assert.equal(fresh.snapshot.cooling.design,undefined);
      assert.ok(files.project.includes(':speed-ratio 0.6 '));
      assert.ok(files.project.includes(':inlet-temperature 303.15K'));
      // At each fixed speed the two loads must give the same rise per watt
      // above their own inlet temperatures in this linear fixture.
      for (const [i, row] of history.entries()) {
        const cases=design.case_evaluations.filter(c => c.candidate===i);
        assert.equal(cases.length,2);
        assert.equal(row.temperature_k,Math.max(...cases.map(c => c.observation.temperature_k)));
        const [cool,warm] = cases.map(c => c.observation.temperature_k);
        assert.ok(Math.abs((cool-293.15)/2 - (warm-303.15)/3) < 1e-6, 'rise per W at '+row.fan_speed_ratio);
      }
      for (const {name} of design.operating_cases) {
        const samples = design.case_evaluations.filter(c => c.operating_case===name).map(c => c.observation);
        const at = speed => samples.find(x => x.fan_speed_ratio===speed).temperature_k;
        assert.ok(at(0.8) < at(0.6),name+' should cool as fan speed increases');
      }
      reject(r => r.case_evaluations.pop());
      reject(r => r.operating_cases[1].inputs[1].value=4);
      reject(r => r.selected_operating_case='cool-light-load');
      reject(r => r.case_evaluations[2].observation.temperature_k=400);
    } else {
      assert.ok(files.project.includes(':watts '+selected.power_w+'kg·m^2·s^-3'));
      const higher=history.filter(row => row.temperature_k>limit).map(row => row.power_w);
      assert.ok(Math.min(...higher)>selected.power_w);
      assert.ok(Math.min(...higher)-selected.power_w<=0.5);
      assert.ok(limit-selected.temperature_k<=0.1);
      // Steady constant properties and a fixed convection boundary. Predict
      // the crossing from the two endpoint solves alone, without bisection.
      const ambient=history.find(x => x.power_w===0).temperature_k;
      const slope=(history.find(x => x.power_w===1500).temperature_k-ambient)/1500;
      assert.ok(Math.abs(ambient-293.15)<1e-6);
      const crossing=(limit-ambient)/slope;
      assert.ok(selected.power_w <= crossing && crossing < Math.min(...higher));
      for (const x of history)
        assert.ok(Math.abs(x.temperature_k-(ambient+slope*x.power_w)) < 1e-6, 'steady plate at '+x.power_w+' W');
      reject(r => r.bracket_width_w=0);
      reject(r => r.history.pop());
    }
  });
}

test('G0 plate sensitivity admits only the fixed design and recognizes the exact saved study',async t=>{
  const app=await start(t);
  const request=edit=>app.post('/api/cooling/run',{id:'cooling-sensitivity',...edit});
  for(const edit of [{resume:7},{resume:'study-x'},{seed:0},{project:'other.fsim'},{samples:8},{limit:64}])
    assert.equal((await request(edit)).status,400);
  assert.equal((await request({})).status,503);
  const original=await readFile(join(repoRoot,'data/reference-project/cooling-sensitivity.fsim'),'utf8');
  const quick=plateSensitivityStudy(original);
  assert.equal(quick.slice(quick.indexOf('(fsim-')).replace(':samples 16',':samples 64'),
    original.slice(original.indexOf('(fsim-')));
  const open=source=>readAssemblyFile(new File([source],'saved.fsim'),app.url);
  assert.deepEqual(await open(quick),{coolingPreset:'cooling-sensitivity'});
  await assert.rejects(open(original),/16-solve/);
  await assert.rejects(open(quick.replace('4W','3W')),/16-solve/);
});

test('G1/G3 native plate sensitivity retains the first eight solves and replays a hybrid field',{
  skip: !realCli && 'Set OBSERVATORY_CLI for the thermal sensitivity study',
},async t=>{
  const app=await start(t,{cli:realCli});
  const request=edit=>app.post('/api/cooling/run',{id:'cooling-sensitivity',...edit});
  async function solve(edit){
    const response=await request(edit),data=await response.json();
    assert.equal(response.status,200,data.error);
    return data;
  }
  const first=await solve({});
  const half=JSON.parse(first.report);
  assert.equal(half.samples_evaluated,8);
  assert.equal(half.sensitivity.estimate,null);
  assert.match(first.resume,/^study-[a-f0-9]{64}$/);
  assert.equal((await request({resume:'study-'+'0'.repeat(64)})).status,400);
  const final=await solve({resume:first.resume});
  assert.equal(final.resume,undefined);
  assert.equal(final.source,first.source);
  const r=JSON.parse(final.report),obs=r.observations;
  assert.equal(r.termination,'fixed-sensitivity-design');
  assert.equal(obs.length,16);
  assert.deepEqual(obs.slice(0,8),half.observations);
  assert.equal((await request({resume:first.resume})).status,400);
  // The steady plate has a fixed linear cooling operator. The temperature
  // rise per watt must survive both coordinate swaps and the checkpoint.
  const slope=(obs[0].value_k-obs[0].parameters[1])/obs[0].parameters[0];
  assert.ok(slope>0);
  for(const {value_k,parameters:[w,k]} of obs)assert.ok(Math.abs(value_k-(k+slope*w))<1e-6);
  const [power,ambient]=r.sensitivity.estimate.effects;
  assert.ok(ambient.total_order>power.total_order);
  const sample=obs[10], trial=await solve({studyId:r.study_id,trialRun:sample.run});
  const s=validateMeshSnapshot(trial.snapshot);
  assert.ok(matchesCoolingSample(JSON.parse(s.cooling_report),s.cooling,sample,sample.value_k));
  assert.equal((await app.statusNow()).busy,false);
});

test('G0 compact board only admits the tracked power placements and schedules',async t=>{
  const app=await start(t);
  const run=edit=>app.post('/api/cooling/run',{id:'compact-board',load:'shared',drive:'pulse',...edit});
  for(const edit of [{drive:null},{drive:'ramp'},{load:['shared']},{load:'both'},{steps:5},{scene:{}},{power_w:.5}])
    assert.equal((await run(edit)).status,400);
  assert.equal((await run({})).status,503);
});

test('G0/G3 native compact board transfers heat to an idle junction even after switch-off',{
  skip: !realCli && 'Set OBSERVATORY_CLI to solve the compact board',
},async t=>{
  const app=await start(t,{cli:realCli});
  const solve=async (load,drive)=>{
    const res=await app.post('/api/cooling/run',{id:'compact-board',load,drive});
    const {snapshot,files,error}=await res.json();
    assert.equal(res.status,200,error);
    const s=validateMeshSnapshot(snapshot), scene=JSON.parse(files.scene);
    const powers={upstream:[.02,0],downstream:[0,.02],shared:[.01,.01]}[load];
    assert.deepEqual(scene.components.map(c=>c.power_w),powers);
    assert.deepEqual(s.cht.junctions.map(c=>c.power),drive==='pulse'?[0,0]:powers);
    const [first,second]=s.cht.junctions;
    for(const c of [first,second]){
      assert.equal(s.mesh.fields.find(f=>f.label==='temperature_k').values[0][c.point],c.temperature);
      assert.ok(c.temperature>300);
    }
    assert.notEqual(first.point,second.point);
    if(drive==='steady'){
      assert.equal(s.cht.endpoint,undefined);
      for(const c of [first,second])assert.ok(Math.abs(c.power-c.board-c.casing)<1e-10);
    }else{
      assert.equal(s.cht.endpoint.time,25);
      assert.equal(s.cht.history.time_s.length,100);
      const {records}=JSON.parse(s.cht_report).transient;
      for(const step of records){
        const expected=drive==='pulse' && step.time_s>10 ? 0 : .02*.25;
        assert.ok(Math.abs(step.source_energy_j-expected)<1e-12,'applied energy at '+step.time_s+' s');
      }
    }
    return {s,scene,files,first,second};
  };
  const steady=await solve('upstream','steady');
  assert.ok(steady.first.temperature>steady.second.temperature);
  assert.ok(steady.second.board<0 && steady.second.casing>0);
  const reverse=await solve('downstream','steady');
  assert.ok(reverse.second.temperature>reverse.first.temperature && reverse.first.board<0);
  const shared=await solve('shared','steady');
  assert.ok(shared.s.cht.peak<steady.s.cht.peak);
  const startUp=await solve('upstream','startup');
  assert.ok(startUp.first.storage>0 && startUp.second.storage>0);
  for(const load of ['shared','downstream']){
    const on=await solve(load,'startup'),off=await solve(load,'pulse');
    assert.ok(off.first.temperature<on.first.temperature && off.second.temperature<on.second.temperature);
  }
  const {s,scene,files,first,second}=await solve('upstream','pulse');
  assert.ok(s.cht.endpoint.storage<0 && first.storage<0);
  assert.ok(second.board<0 && second.casing>0 && second.storage>0);
  const opened=await readImport([new File([files.field],scene.output.vtk),
    new File([s.cht_report],'board-report.json')],{lengthUnit:'m'});
  assert.deepEqual(opened.cht,s.cht);

  // The global history does not contain each junction temperature. Solve to
  // the preceding step and check C ΔT/Δt independently of both reported paths.
  const cwd=await testDirectory(t);
  scene.transient.steps--;
  delete scene.output;
  await writeFile(join(cwd,'before.json'),JSON.stringify(scene),{flag:'wx'});
  const {stdout}=await promisify(execFile)(realCli,['--json','cooling-cht','before.json'],{cwd,timeout:15000});
  const previous=JSON.parse(stdout).components;
  for(const [i,c] of s.cht.junctions.entries()){
    const delta=c.temperature-previous[i].junction_temperature_k;
    const rate=scene.components[i].heat_capacity_j_k*delta/scene.transient.time_step_s;
    assert.ok(Math.abs(c.storage-rate)<1e-10,c.name+' heat balance disagrees with the last temperature change');
  }
});

test('native chip fan search replays both sides of a local bracket and retains missed endpoints', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run cooling-network',
},async t=>{
  const app=await start(t,{cli:realCli,results:await resultsDirectory(t)});
  const request={id:'fan-network',heatW:1,inletK:300,speedRatio:1,limitK:302.2};
  const solve=edit=>app.post('/api/cooling/run',{...request,...edit});
  for (const edit of [{speedRatio:'1'},{heatW:0},{limitK:400},{inletK:null},{speedRatio:2.01},{scene:'other.json'}])
    assert.equal((await solve(edit)).status,400);
  const run=async edit=>{
    const response=await solve(edit), data=await response.json();
    assert.equal(response.status,200,data.error);
    return [data,readFanStudy(data,{...request,...edit})];
  };
  const [bundle,study]=await run({});
  const {current,checked,lower,history,scene}=study;
  assert.ok(Math.abs(current.temperature_k-302.45759308)<1e-6 && checked.temperature_k<=302.2 && lower.temperature_k>302.2);
  assert.ok(Math.abs(checked.speed_ratio-1.56281)<.0001 && checked.speed_ratio>lower.speed_ratio);
  assert.ok(Math.abs(checked.airPower/current.airPower-checked.speed_ratio**3)<1e-6);
  assert.equal(fixedFan(scene,checked.speed_ratio).fan_speed_design,undefined);
  assert.equal(fanCSV(study).trim().split('\n').length,history.length+1);
  let imported;
  await readImport([new File([JSON.stringify(bundle)],'review.json')],{onFanStudy:(_,s)=>{imported=s;}});
  assert.deepEqual(imported,study);
  assert.throws(()=>readFanStudy({...bundle,checked:bundle.current}),/disagree/);
  const [,again]=await run({speedRatio:checked.speed_ratio});
  assert.deepEqual(again.current,checked);
  const [,minimum]=await run({limitK:303});
  assert.equal(minimum.checked.speed_ratio,.5);
  assert.equal(minimum.lower,null);
  const [,missed]=await run({limitK:302});
  assert.ok(missed.missed && missed.checked.temperature_k>302 && missed.lower.temperature_k>302);
  const [,warm]=await run({inletK:309,heatW:2,speedRatio:1.7,limitK:314});
  assert.ok(warm.checked.temperature_k<=314 && warm.checked.airPower<warm.current.airPower);
});

test('native chip fan sampling keeps a qualifying speed separate from a resolved choice', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run cooling-network-uq',
},async t=>{
  const app=await start(t,{cli:realCli,results:await resultsDirectory(t)});
  const request={id:'fan-network',heatW:1,inletK:300,speedRatio:1,limitK:302.2};
  const variation={samples:96,inletHalfK:.1,powerPct:4,requiredPct:65};
  const run=(edit,v)=>app.post('/api/cooling/run',{...request,...edit,variation:{...variation,...v}});
  for (const bad of [{samples:257},{inletHalfK:0},{powerPct:26},{requiredPct:'80'},{base:'input.json'}])
    assert.equal((await run({},bad)).status,400);
  const solve=async(edit,v)=>{
    const response=await run(edit,v), data=await response.json();
    assert.equal(response.status,200,data.error);
    return [data,readFanStudy(data,{...request,...edit,variation:{...variation,...v}}).sampling];
  };
  const [bundle,{report:r}]=await solve({},{});
  assert.equal(r.status,'inconclusive');
  assert.equal(r.selected_multiplier,null);
  assert.equal(r.qualified_multiplier,2);
  assert.deepEqual(r.candidates.map(c=>c.decision),['below-probability-target','indeterminate','meets-probability-target']);
  let reopened;
  await readImport([new File([JSON.stringify(bundle)],'review.json')],{onFanStudy:(_,s)=>{reopened=s;}});
  assert.deepEqual(reopened.sampling.report,r);
  assert.throws(()=>readFanStudy({...bundle,sampling:JSON.stringify({...r,selected_multiplier:2})}),/disagree/);
  assert.throws(()=>readFanStudy({...bundle,variation:{...variation,inletHalfK:1}}),/disagree/);
  const [,{base,report}]=await solve({speedRatio:1.7,limitK:304},{requiredPct:80});
  assert.equal(base.hydraulics.fan.speed_ratio,1);
  assert.equal(report.selected_multiplier,.5);
  assert.equal(report.candidates[1].multiplier,1.7);
  assert.equal(report.candidates[1].decision,'not-evaluated');
  const [,miss]=await solve({speedRatio:2,limitK:295},{samples:16});
  assert.deepEqual(miss.speeds,[.5,2]);
  assert.equal(miss.report.status,'no-qualified-candidate');
});

test('G0 fin airflow limits the request to chip power and temperature on the tracked scene',async t=>{
  const app=await start(t);
  const solve=edit=>app.post('/api/cooling/run',{id:'fin-airflow',heatW:.2,limitK:330,...edit});
  for(const edit of [{heatW:'0.2'},{heatW:1},{limitK:299},{limitK:401},{limitK:'330'},
    {limitK:null},{scene:'other.json'},{study:{}},{parameters:[]},{parallelism:8},{output:{}}])
    assert.equal((await solve(edit)).status,400);
  for(const heatW of [.1,.2,.3])assert.equal((await solve({heatW})).status,503);
  const recheck=edit=>app.post('/api/cooling/run',{id:'fin-recheck',heatW:.2,index:0,...edit});
  for(const edit of [{index:-1},{index:12},{index:'4'},{index:1.5},{heatW:1},{voxel_m:.0001},{source:{}}])
    assert.equal((await recheck(edit)).status,400);
  assert.equal((await recheck({index:11})).status,503);
  for (const edit of [{threeGrids:1},{threeGrids:true,index:9},{threeGrids:true,splits:[2,4,8]}])
    assert.equal((await recheck(edit)).status,400);
  assert.equal((await recheck({index:4,threeGrids:true})).status,503);
});

test('G0/G3 native fin airflow preserves the discrete optimum, over-limit fields and unresolved gaps', {
  skip: !realCli && 'Set OBSERVATORY_CLI to compare fin designs',
},async t=>{
  const app=await start(t,{cli:realCli});
  const solve=async (heatW,limitK)=>{
    const res=await app.post('/api/cooling/run',{id:'fin-airflow',heatW,limitK});
    const data=await res.json();
    assert.equal(res.status,200,data.error);
    return data;
  };
  const data=await solve(.2,330);
  const expected=JSON.parse(await readFile(join(repoRoot,'examples/cooling-cht/fin-study.json'),'utf8'));
  assert.deepEqual(JSON.parse(data.source),expected);
  let study;
  const open=bundle=>readImport([new File([JSON.stringify(bundle)],'designs.json')],
    {onFinStudy:(_,s)=>{study=s;}});
  assert.equal(await open(data),null);
  assert.equal(study.best,4);
  assert.equal(study.rows.filter(r=>r.feasible).length,4);
  assert.equal(study.rows.filter(r=>r.snapshot).length,9);
  const input=new File([data.source],'input.json'), result=new File([data.report],'result.json');
  for (const pair of [[input,result],[result,input]]) {
    let offline;
    assert.equal(await readImport(pair,{onFinStudy:(_,s)=>{offline=s;}}),null);
    assert.equal(offline.best,study.best);
    assert.ok(offline.rows.every(r=>!r.snapshot));
    assert.deepEqual(offline.rows.map(r=>r.peak),study.rows.map(r=>r.peak));
  }
  await assert.rejects(readImport([result]),/input scene/);
  await assert.rejects(readImport([result,new File([data.report],'other.json')],{onFinStudy:()=>assert.fail()}),/original fin study/);
  assert.ok(study.rows.slice(9).every(r=>r.reason.includes('fins merge') && !r.snapshot));
  assert.equal(study.rows[study.best].flow,Math.min(...study.rows.filter(r=>r.peak<=330).map(r=>r.flow)));
  for(const row of study.rows.slice(0,9)){
    const {mesh,cht}=row.snapshot;
    assert.equal(mesh.cell_count,16*8*6);
    assert.equal(cht.peak,row.peak);
    // On the top of the fins, count separate aluminium strips across Y.
    const ids=mesh.fields.find(f=>f.label==='material').values[0];
    const top=Array.from({length:8},(_,y)=>ids[8+16*(y+8*3)]);
    assert.equal(top.filter((id,i)=>id===1 && top[i-1]!==1).length,row.count);
    assert.ok(Math.abs(cht.out-.2)<1e-8);
    assert.ok(cht.flow>=row.inlet*.008*.006-1e-12);
    assert.equal(JSON.parse(row.scene).solids[0].heatsink.fin_count,row.count);
  }
  const impossible=readFinBundle(await solve(.1,300));
  assert.equal(impossible.best,null);
  assert.equal(impossible.rows.filter(r=>r.snapshot).length,9);
  for(const row of impossible.rows.slice(0,9)){
    const full=study.rows[row.index];
    assert.equal(row.flow,full.flow);
    assert.ok(Math.abs(2*(row.peak-300)-(full.peak-300))<1e-7);
  }
  const altered=edit=>{
    const r=JSON.parse(data.report);edit(r);
    return {...data,report:JSON.stringify(r)};
  };
  await assert.rejects(open(altered(r=>r.best=null)),/selection/);
  await assert.rejects(open(altered(r=>r.evaluations[0].feasible=true)),/limit/);
  await assert.rejects(open(altered(r=>r.evaluations[0].constraints[0]++)),/disagrees/);
  await assert.rejects(open(altered(r=>r.evaluations.reverse())),/index/);
  const swap=data.grids.slice();
  swap[0]=swap[1];
  await assert.rejects(open({...data,grids:swap}),/VTR|disagrees/);
  const refused=data.grids.slice();
  refused[9]=refused[0];
  await assert.rejects(open({...data,grids:refused}),/refused design/);
  assert.equal((await app.statusNow()).busy,false);
});

test('G3 native fin airflow resolves all five fins at half spacing without changing chip power', {
  skip: !realCli && 'Set OBSERVATORY_CLI to recheck the fin geometry',
},async t=>{
  const app=await start(t,{cli:realCli});
  const scene=JSON.parse(await readFile(join(repoRoot,'examples/cooling-cht/fin-study.json'),'utf8'));
  const res=await app.post('/api/cooling/run',{id:'fin-recheck',heatW:.2,index:10});
  const grid=await res.json();
  assert.equal(res.status,200,grid.error);
  const row={index:10,count:5,inlet:.5};
  const {snapshot:{mesh,cht}}=readFinGrid(grid,scene,row,'fine');
  assert.equal(mesh.cell_count,32*16*12);
  const ids=mesh.fields.find(f=>f.label==='material').values[0];
  const top=Array.from({length:16},(_,y)=>ids[16+32*(y+16*7)]);
  assert.equal(top.filter(id=>id===1).length,10);
  assert.equal(top.filter((id,i)=>id===1 && top[i-1]!==1).length,5);
  assert.ok(Math.abs(cht.out-.2)<1e-8);
  assert.ok(cht.flow>=row.inlet*.008*.006-1e-12);
  assert.throws(()=>readFinGrid(grid,scene,{...row,count:4},'fine'),/changed the requested scene/);
});

test('G3 three-grid CHT reproduces the fin study and identifies a resolution-sensitive chip limit', {
  skip: !realCli && 'Set OBSERVATORY_CLI for the native grid study',
},async t=>{
  const app=await start(t,{cli:realCli});
  const run=async input=>{
    const res=await app.post('/api/cooling/run',{heatW:.2,...input});
    const body=await res.json();
    assert.equal(res.status,200,body.error);
    return body;
  };
  const bundle=await run({id:'fin-airflow',limitK:325});
  const row=readFinBundle(bundle).rows[4], scene=JSON.parse(bundle.source);
  const grid=await run({id:'fin-recheck',index:4,threeGrids:true});
  const {snapshot}=readFinGrid(grid,scene,row,'study');
  const {levels,quantities}=snapshot.cht.study;
  assert.deepEqual(levels.map(l=>l.cells),[768,2592,6144]);
  const chip=quantities.find(q=>q.name==='source:chip');
  assert.equal(chip.values[0],row.peak);
  assert.equal(chip.values[2],snapshot.cht.peak);
  assert.ok(chip.values[0]>325 && chip.values[1]<chip.values[2] && chip.values[2]<325);
  assert.equal(chip.convergence,'oscillatory');
  assert.equal(chip.gci,null);
  assert.ok(Math.abs(snapshot.cht.out-.2)<1e-8);
  const pair=[new File([grid.field],snapshot.title),new File([grid.report],'grid-study.json')];
  const reopened=await readImport(pair,{lengthUnit:'m'});
  assert.equal(reopened.cht_report,grid.report);
  assert.deepEqual(validateMeshSnapshot(reopened).cht.study,snapshot.cht.study);
  assert.throws(()=>readFinGrid(grid,scene,{...row,peak:300},'study'),/original fin study/);
  await assert.rejects(readImport([pair[1],new File([bundle.grids[4].field],snapshot.title)],{lengthUnit:'m'}),/grid|cells/i);
});

test('G0 heated wake accepts just the two example meshes and power choices', async t => {
  const app = await start(t);
  const solve = edit => app.post('/api/cooling/run',{id:'heated-wake',model:'wale',heatW:0.5,...edit});
  for (const edit of [{model:'sst'},{model:['wale']},{heatW:'0.5'},{heatW:0},{heatW:1},
    {playback:40},{playback:'true'},{playback:true,steps:4000},{playback:true,model:'other'},
    {scene:'other.json'},{output:'else.vtr'},{steps:200},{solver:{}}])
    assert.equal((await solve(edit)).status,400);
  for (const model of ['wale','vreman']) for (const heatW of [.25,.5])
    assert.equal((await solve({model,heatW})).status,503);
  assert.equal((await solve({playback:true})).status,503);
});

test('G0/G3 native heated wake retains the step balance, staggered kinetic energy and final grid', {
  skip: !realCli && 'Set OBSERVATORY_CLI to solve the two unsteady wakes',
}, async t => {
  const app = await start(t,{cli:realCli});
  for (const [model,cells] of [['wale',288],['vreman',256]]) {
    let low;
    for (const heatW of [.25,.5]) {
      const res = await app.post('/api/cooling/run',{id:'heated-wake',model,heatW});
      const {snapshot,files,error} = await res.json();
      assert.equal(res.status,200,error);
      const s=validateMeshSnapshot(snapshot), report=JSON.parse(s.cht_report), scene=JSON.parse(files.scene);
      const {history}=s.cht, {records}=report.transient;
      assert.equal(scene.sources[0].power_w,heatW);
      assert.equal(scene.output.vtk,s.title);
      assert.equal(s.cht.model,model);
      assert.equal(report.flow.sgs.usage,'exploration');
      assert.equal(s.mesh.cell_count,cells);
      assert.deepEqual(s.mesh.time_s,[.02]);
      assert.deepEqual(s.mesh.fields.map(f=>f.unit),['K','m/s','Pa','m²/s','W/(m·K)','1']);
      assert.equal(records.length,40);
      const csv=parseCSV(toCSV({traces:history})).traces;
      assert.deepEqual(csv.time_s,records.map(r=>r.time_s));
      assert.deepEqual(csv.series.map(c=>c.unit),['K','J','J','J','J','W','J']);
      const keys=['max_solid_temperature_k','source_energy_j','stored_energy_change_j',
        'boundary_outflow_j','closure_j','radiated_w','kinetic_energy_j'];
      assert.deepEqual(csv.series.map(c=>c.values),keys.map(k=>records.map(r=>r[k])));
      for (const [i,row] of records.entries()) {
        assert.ok(Math.abs(row.time_s-(i+1)*.0005)<1e-12);
        assert.ok(Math.abs(row.source_energy_j-heatW*.0005)<1e-14);
        assert.ok(Math.abs(row.stored_energy_change_j+row.boundary_outflow_j-row.source_energy_j)<1e-10);
        assert.ok(row.kinetic_energy_j>0);
        // Constant properties, prescribed inlet and no buoyancy. The flow
        // is independent of the load and the thermal rise is linear in it.
        if (low) assert.ok(Math.abs(row.max_solid_temperature_k-300-2*(low.cht.history.series[0].values[i]-300))<1e-8);
      }
      const pair=await readImport([new File([files.field],s.title),new File([s.cht_report],'wake.json')],{lengthUnit:'m'});
      assert.deepEqual(pair.mesh,s.mesh);
      assert.deepEqual(pair.cht,s.cht);
      const sparse=structuredClone(report);
      sparse.transient.records=records.filter((_,i)=>i%2===1);
      sparse.transient.peak_solid_temperature_k=301;
      const {cht}=validateMeshSnapshot({...s,cht_report:JSON.stringify(sparse)});
      assert.equal(cht.endpoint.unsampledPeak,301);
      assert.equal(cht.endpoint.high,s.cht.peak);
      assert.deepEqual(cht.history.time_s,history.time_s.filter((_,i)=>i%2===1));
      if (low) {
        assert.ok(low.cht.peak>300);
        assert.deepEqual(s.mesh.fields[1],low.mesh.fields[1]);
        assert.throws(()=>validateMeshSnapshot({...s,mesh:low.mesh}),/temperature/);
      } else low=s;
      for (const [edit,reason] of [
        [r=>r.flow.final_kinetic_energy_j=0,/kinetic energy/],
        [r=>r.transient.records[3].kinetic_energy_j=-1,/kinetic energy/],
        [r=>r.transient.records=[],/records/],
        [r=>r.transient.time_step_s=.001,/clock/],
        [r=>r.transient.peak_solid_temperature_k=301,/run peak/],
        [r=>r.flow.sgs.final_max_eddy_viscosity_m2_s=0,/eddy fields/],
        [r=>r.flow.sgs.final_max_turbulent_conductivity_w_m_k=0,/eddy fields/],
      ]) {
        const bad=structuredClone(report);
        edit(bad);
        assert.throws(()=>validateMeshSnapshot({...s,cht_report:JSON.stringify(bad)}),reason);
      }
    }
  }
});

test('G3/G4 native wake playback survives cancellation and matches all 40 solver endpoints', {
  skip: !realCli && 'Set OBSERVATORY_CLI to replay the two heated wakes',
}, async t => {
  const app=await start(t,{cli:realCli});
  const solve=(model,opts)=>app.post('/api/cooling/run',{id:'heated-wake',model,heatW:.5,playback:true},opts);
  const controller=new AbortController();
  const pending=solve('wale',{signal:controller.signal});
  await until(async()=> (await app.statusNow()).busy,'Wake solver did not start.');
  assert.equal((await solve('vreman')).status,409);
  controller.abort();
  await assert.rejects(pending,{name:'AbortError'});
  await until(async()=> !(await app.statusNow()).busy,'Aborted wake held the next solve.');

  for (const model of ['wale','vreman']) {
    const response=await solve(model);
    const {snapshot,files,error}=await response.json();
    assert.equal(response.status,200,error);
    assert.equal((await app.statusNow()).busy,false);
    const {mesh,cht}=validateMeshSnapshot(snapshot);
    const records=JSON.parse(snapshot.cht_report).transient.records;
    assert.equal(cht.frames.length,40);
    assert.deepEqual(mesh.time_s,records.map(r=>r.time_s));
    const end=parseVTK(files.field,{lengthUnit:'m'}).mesh;
    assert.deepEqual(mesh.fields.map(f=>f.values.at(-1)),end.fields.map(f=>f.values[0]));
    const [temperature,velocity]=mesh.fields, material=mesh.fields.at(-1);
    for(const [i,frame] of cht.frames.entries()){
      assert.equal(frame.peak,records[i].max_solid_temperature_k);
      assert.equal(temperature.values[i][frame.point],frame.peak);
      assert.equal(material.values[i][frame.speedPoint],0);
      const speed=Math.hypot(...velocity.values[i].slice(3*frame.speedPoint,3*frame.speedPoint+3));
      assert.equal(speed,frame.peakSpeed);
      // Prescribed inlet spans 12 × 8 mm. Its ramp stops at 5 ms.
      const inflow=.012*.008*2*Math.min(1,records[i].time_s/.005);
      assert.ok(Math.abs(inflow-frame.flow)<1e-14);
    }
    assert.ok(cht.frames[9].peakSpeed>5*cht.frames[0].peakSpeed);
    assert.throws(()=>validateMeshSnapshot({...snapshot,cht_frame_reports:undefined}),/recorded time/);
    assert.throws(()=>validateMeshSnapshot({...snapshot,cht_frame_reports:snapshot.cht_frame_reports.slice(1)}),/each frame/);
    const moved=structuredClone(snapshot);
    moved.mesh.fields[0].values.reverse();
    assert.throws(()=>validateMeshSnapshot(moved),/temperature/);
    const changed=structuredClone(snapshot);
    changed.mesh.fields[5].values[1][cht.frames[1].point]=9;
    assert.throws(()=>validateMeshSnapshot(changed),/material grid/);
    const reports=[...snapshot.cht_frame_reports];
    const early=JSON.parse(reports[15]);
    early.transient.records[0].kinetic_energy_j*=2;
    reports[15]=JSON.stringify(early);
    assert.throws(()=>validateMeshSnapshot({...snapshot,cht_frame_reports:reports}),/frame 16 disagrees/);
  }
});

test('G0 duct controls accept only bounded chip and inlet settings on the tracked scene', async t => {
  const app = await start(t);
  const solve = edit => app.post('/api/cooling/run',{id:'heatsink-duct',heatW:2,inletSpeed:0.25,...edit});
  for (const edit of [{heatW:0},{heatW:'2'},{inletSpeed:0.6},{inletSpeed:null},{inletSpeed:[0.25]},
    {output:'other.vtr'},{scene:'other.json'},{solver:{}},{fidelity:'adaptive'}])
    assert.equal((await solve(edit)).status,400);
  for (const inletSpeed of [0.25,0.375,0.5]) assert.equal((await solve({heatW:1,inletSpeed})).status,503);
  assert.equal((await app.statusNow()).busy,false);
});

test('G1/G3 native duct conserves heat, carries all four cell fields and responds to chip power and airflow', {
  skip: !realCli && 'Set OBSERVATORY_CLI to solve the 3D conjugate duct',
}, async t => {
  const app = await start(t,{cli:realCli});
  const tracked = JSON.parse(await readFile(join(repoRoot,'examples/cooling-cht/heatsink-duct.json'),'utf8'));
  const solve = async (heatW,inletSpeed) => {
    const res = await app.post('/api/cooling/run',{id:'heatsink-duct',heatW,inletSpeed});
    const {snapshot,files,error} = await res.json();
    assert.equal(res.status,200,error);
    const s = validateMeshSnapshot(snapshot), r = JSON.parse(s.duct_report);
    assert.equal(s.cooling,undefined);
    const expected = structuredClone(tracked);
    expected.sources[0].power_w=heatW;
    expected.faces['x-'].velocity_m_s[0]=inletSpeed;
    expected.limits.wall_seconds=50;
    expected.output={vtk:'duct.vtr'};
    assert.deepEqual(JSON.parse(files.scene),expected);
    const {mesh} = parseVTK(files.field,{lengthUnit:'m'});
    const reopened = await readImport([new File([files.field],'duct.vtr'),
      new File([s.duct_report],'report.json')],{lengthUnit:'m'});
    assert.equal(reopened.cht_report,s.duct_report);
    assert.equal(reopened.cht.point,s.duct.point);
    assert.equal(reopened.cht.speedPoint,s.duct.speedPoint);
    assert.deepEqual(reopened.mesh,s.mesh);
    assert.equal(reopened.duct,undefined);
    assert.deepEqual(s.mesh.fields.map(f=>f.unit),['K','m/s','Pa','1']);
    assert.deepEqual(s.mesh.fields.map(f=>f.values),mesh.fields.map(f=>f.values));
    assert.equal(mesh.cell_count,60*20*14);
    assert.equal(mesh.fields[3].values[0][s.duct.point],1);
    assert.equal(mesh.fields[3].values[0][s.duct.speedPoint],0);
    assert.ok(Math.abs(r.energy.advective_outflow_w-heatW)<1e-7);
    assert.ok(Math.abs(r.flow.inflow_m3_s-r.flow.outflow_m3_s)<1e-12);
    if (inletSpeed===0.25) assert.ok(Math.abs(s.duct.flow-inletSpeed*0.020*0.014)<1e-12);
    return s;
  };
  const nominal=await solve(2,0.25), half=await solve(1,0.25), faster=await solve(2,0.5);
  // Without buoyancy or temperature-dependent properties, steady temperature
  // rise scales with heat input and the velocity field is unchanged.
  assert.deepEqual(nominal.mesh.fields[1],half.mesh.fields[1]);
  const cold=half.mesh.fields[0].values[0];
  for (const [i,v] of nominal.mesh.fields[0].values[0].entries())
    assert.ok(Math.abs(v-300-2*(cold[i]-300))<1e-6,'temperature scaling at cell '+i);
  assert.ok(faster.duct.peak < nominal.duct.peak && faster.duct.peakSpeed > nominal.duct.peakSpeed);
  assert.ok(compareMeshField(faster.mesh,nominal.mesh,0).peak.delta<0);
  const different = {...nominal,duct_report:faster.duct_report,duct_inlet_m_s:0.5};
  assert.throws(()=>validateMeshSnapshot(different),/Duct grid/);
  assert.throws(()=>validateMeshSnapshot({...nominal,title:'duct.vtr',duct_report:undefined,
    cht_report:faster.duct_report}),/grid/);
  const movingSolid = structuredClone(nominal);
  movingSolid.mesh.fields[1].values[0][3*nominal.duct.point]=0.01;
  assert.throws(()=>validateMeshSnapshot(movingSolid),/stationary duct/);
  for (const edit of [r=>r.energy.boundary_outflow_w=0,r=>r.max_solid_at_m[0]+=0.001,
    r=>r.status='interrupted',r=>r.evidence='Verified',r=>r.flow.mass_residual=1]) {
    const r=JSON.parse(nominal.duct_report);
    edit(r);
    assert.throws(()=>validateMeshSnapshot({...nominal,duct_report:JSON.stringify(r)}),/duct/i);
  }
});

test('G3 native cooling runs retain the final field and the reported decision', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run the three cooling projects',
}, async t => {
  const app = await start(t, {cli:realCli});
  const results = [];
  for (const id of ['cooling-reference', 'cooling-transient', 'cooling-pulsed']) {
    const res = await app.post('/api/cooling/run', {id});
    const data = await res.json();
    assert.equal(res.status, 200, data.error);
    const {mesh, cooling, cooling_report, title} = validateMeshSnapshot(data.snapshot);
    const report = JSON.parse(cooling_report);
    assert.equal(title, report.run_id + '.field.vtu');
    assert.ok(data.files.html.includes(report.run_id));
    assert.match(data.files.field, /<UnstructuredGrid>/);
    const pkg = JSON.parse(data.files.evidence);
    assert.equal(pkg.format_version, 9);
    assert.equal(pkg.merkle_root, data.files.root);
    assert.match(pkg.merkle_root, /^[0-9a-f]{64}$/);
    assert.equal(cooling.outcome, 'indeterminate');
    assert.deepEqual(mesh.time_s, [id === 'cooling-reference' ? 0 : 2]);
    const temperatures = mesh.fields[cooling.field].values[0];
    assert.ok(Math.abs(Math.max(...temperatures) - cooling.peak) <= 0.5e-6);
    results.push(cooling);
    assert.equal((await app.statusNow()).busy, false);
  }
  const [steady, constant, pulse] = results;
  assert.equal(steady.endpoint, null);
  assert.equal(new Set(results.map(r => r.run)).size, 3);
  // The 5 J startup pulse ends early. The sustained 5 W case receives 10 J.
  assert.ok(constant.peak > pulse.peak && pulse.peak > 293.15);
});

test('G1/G3 gray plate fields reproduce the radiation law and balance steady and final heat rates', {
  skip: !realCli && 'Set OBSERVATORY_CLI for native radiation projects',
}, async t => {
  const app = await start(t,{cli:realCli});
  const peaks = [];
  const cases = grayPlates.map(id => ({id}));
  for (const reservoirK of [270,350]) cases.push({id:'cooling-radiation',reservoirK});
  for (const input of cases) {
    const {id,reservoirK=293.15} = input;
    const res = await app.post('/api/cooling/run',input);
    const {snapshot,files,error} = await res.json();
    assert.equal(res.status,200,error);
    const original = await readFile(join(repoRoot,'data/reference-project',id+'.fsim'),'utf8');
    assert.equal(files.project,original.replace(':reservoir-temperature 293.15K',
      ':reservoir-temperature '+(reservoirK===293.15 ? '293.15' : reservoirK.toFixed(1))+'K'));
    const {mesh,cooling:c} = validateMeshSnapshot(snapshot);
    assert.equal(c.outcome,'indeterminate');
    peaks.push(c.peak);
    const {out,convection,storage} = c.radiation;
    // plate.stl is the unit coordinate tetrahedron. Three right triangles
    // meet the origin, the opposite face has area sqrt(3)/2. Integrate
    // linear face temperatures first, then take the fourth power.
    assert.equal(mesh.cell_count,1);
    const slant = Math.sqrt(3)/2, area = 1.5+slant;
    const temperatures = mesh.fields[c.field].values[0];
    const mean = temperatures.reduce((sum,k,i) => sum+k*(mesh.positions_m[i].every(x => x===0)
      ? 1.5 : 1+slant),0)/(3*area);
    const expected = 0.85*5.670374419e-8*area*(mean**4-reservoirK**4);
    assert.ok(Math.abs(expected-out)<1e-7,id+' gray surface loss');
    if (reservoirK===350) assert.ok(out<0 && convection>5);
    if (reservoirK===270) assert.ok(out>5 && convection<0);
    if (id==='cooling-radiation-only') assert.equal(convection,0);
    if (id==='cooling-radiation' || id==='cooling-radiative-pulse')
      assert.ok(Math.abs(10*area*(mean-293.15)-convection)<1e-7,id+' fixed convection');
    if (id.endsWith('-pulse')) {
      assert.equal(c.endpoint.time,2);
      assert.ok(storage<0 && Math.abs(out+convection+storage)<1e-7,id+' heater off');
    } else {
      assert.equal(storage,null);
      assert.ok(Math.abs(out+convection-5)<1e-7,id+' 5 W heater');
    }
  }
  const [alone,fixed,natural,fixedPulse,naturalPulse] = peaks;
  assert.ok(alone>natural && natural>fixed && naturalPulse>fixedPulse);
  for (const reservoirK of [269.99,293.151,350.01]) {
    const res = await app.post('/api/cooling/run',{id:'cooling-radiation',reservoirK});
    assert.equal(res.status,400);
    assert.match((await res.json()).error,/radiation reservoir/);
  }
});

test('G3 identical 5 J pulses with different heat storage produce distinct matched final fields', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run both fan-cooled storage models',
}, async t => {
  const app = await start(t, {cli:realCli});
  const solve = async id => {
    const res = await app.post('/api/cooling/run',{id,speedPercent:70});
    const {snapshot,files,error} = await res.json();
    assert.equal(res.status,200,error);
    assert.equal(files.project,await readFile(join(repoRoot,'examples/heatsink-fan',id+'.fsim'),'utf8'));
    assert.match(files.project, /:until 0\.25s :watts 20\.0kg.*:until 2\.0s :watts 0\.0kg/);
    const result = validateMeshSnapshot(snapshot);
    assert.equal(result.cooling.endpoint.time,2);
    assert.equal(result.cooling.outcome,'indeterminate');
    const summary = JSON.parse(result.cooling_report).stages.find(s=>s.stage==='conduction').summary;
    assert.ok(Math.abs(Number(summary.transient_window_energy_residual_j)) < 1e-6);
    return result;
  };
  const sensible = await solve('heatsink-fan-pulse'), latent = await solve('heatsink-fan-enthalpy');
  assert.deepEqual(sensible.cooling.fan,latent.cooling.fan);
  assert.ok(sensible.cooling.endpoint.halfWidth > 0);
  assert.equal(latent.cooling.endpoint.halfWidth,null);
  assert.ok(sensible.cooling.peak > latent.cooling.peak);
  assert.equal(latent.cooling.peak,293.4);
  assert.equal(latent.cooling.peakCount,latent.mesh.positions_m.length);
  assert.ok(compareMeshField(latent.mesh,sensible.mesh,latent.cooling.field).peak.delta < 0);
});

test('G3 moving 3 W to the edge moves the hottest vertex on the same footprint mesh', {
  skip: !realCli && 'Set OBSERVATORY_CLI to solve the three heat placements',
}, async t => {
  const app = await start(t, {cli:realCli});
  const original = await readFile(join(repoRoot,'examples/heatsink-fan/heatsink-fan-chip.fsim'),'utf8');
  const solve = async placement => {
    const res = await app.post('/api/cooling/run',{id:'heatsink-fan-chip', speedPercent:70, placement});
    const {snapshot,files,error} = await res.json();
    assert.equal(res.status, 200, error);
    const snap = validateMeshSnapshot(snapshot);
    assert.equal(snap.source.model, 'heatsink-fan-chip-' + placement + '-70pct.fsim');
    assert.equal(snap.cooling.fan, undefined);
    assert.equal(snap.cooling.outcome, 'indeterminate');
    const conduction = JSON.parse(snap.cooling_report).stages.find(s => s.stage === 'conduction');
    assert.ok(Math.abs(Number(conduction.summary.energy_relative_closure)) < 1e-6);
    const expected = placement === 'distributed' ? original.replace('dissipation :region "chip"','dissipation :region "metal"')
      : placement === 'edge' ? original.replace('0.03 0.02 -1e-6','0.03 0.0 -1e-6').replace('0.05 0.04 1e-6','0.05 0.02 1e-6')
      : original;
    assert.equal(files.project, expected);
    assert.deepEqual(await readAssemblyFile(new File([files.project],'chip.fsim'),app.url),
      {coolingProject:{id:'heatsink-fan-chip',speedPercent:70,placement}});
    return snap;
  };
  const center = await solve('center'), edge = await solve('edge'), volume = await solve('distributed');
  const hottest = s => s.mesh.positions_m[s.cooling.point].map(v => 1000*v);
  assert.deepEqual(hottest(center), [38,30,0]);
  assert.deepEqual(hottest(edge), [44,0,0]);
  assert.ok(edge.cooling.peak > center.cooling.peak && center.cooling.peak > volume.cooling.peak);
  assert.ok(compareMeshField(volume.mesh,center.mesh,volume.cooling.field).peak.delta < 0);
  const delta = compareMeshField(edge.mesh,center.mesh,edge.cooling.field).peak;
  assert.equal(delta.entity,edge.cooling.point);
  assert.ok(delta.delta > edge.cooling.peak - center.cooling.peak);
});

test('G3 steady fan fields scale with heat and translate with inlet temperature at fixed speed', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run the heatsink',
}, async t => {
  const app = await start(t,{cli:realCli});
  const runs = [];
  for (const [heatW,inletK] of [[2,293.15],[3.5,293.15],[3.5,313.15]]) {
    const request = {id:'heatsink-fan',speedPercent:70,heatW,inletK};
    const response = await app.post('/api/cooling/run',request);
    const {snapshot,files,error} = await response.json();
    assert.equal(response.status,200,error);
    const snap = validateMeshSnapshot(snapshot);
    assert.equal(snap.cooling.outcome,'indeterminate');
    assert.equal(snap.source.model,'heatsink-fan-70pct-'+heatW+'W-'+inletK+'K.fsim');
    assert.deepEqual(await readAssemblyFile(new File([files.project],'point.fsim'),app.url),
      {coolingProject:{...request,fidelity:'auto',projectVersion:9}});
    if (runs.length) {
      assert.deepEqual(snap.cooling.fan,runs[0].cooling.fan);
      assert.deepEqual(snap.mesh.positions_m,runs[0].mesh.positions_m);
    }
    runs.push(snap);
  }
  const [light,rated,warm] = runs.map(s => s.mesh.fields[s.cooling.field].values[0]);
  assert.ok(Math.max(...rated)>Math.max(...light));
  // Constant conductivity, fixed film coefficient and a uniform source.
  for (const [i,value] of rated.entries()) {
    assert.ok(Math.abs(value-293.15-(light[i]-293.15)*3.5/2)<2e-5,'load scaling at vertex '+i);
    assert.ok(Math.abs(warm[i]-value-20)<2e-5,'inlet shift at vertex '+i);
  }
});

test('G3 native heatsink cooling obeys pressure and fan power affinity laws at report precision', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run the heatsink',
}, async t => {
  const app = await start(t, {cli:realCli});
  const source = await readFile(join(repoRoot, 'examples/heatsink-fan/heatsink-fan.fsim'), 'utf8');
  const solve = speedPercent => app.post('/api/cooling/run', {id:'heatsink-fan', speedPercent});
  const runs = [];
  for (const speed of [70, 90]) {
    const res = await solve(speed);
    const data = await res.json();
    assert.equal(res.status, 200, data.error);
    assert.equal(data.files.project, source.replace(':speed-ratio 0.7', ':speed-ratio ' + speed / 100));
    const snap = validateMeshSnapshot(data.snapshot);
    assert.equal(snap.cooling.outcome, 'indeterminate');
    assert.ok(snap.cooling.missing.includes('discretization'));
    const qois = JSON.parse(snap.cooling_report).qois;
    for (const [name, key] of [['fan-power','power'], ['pressure-drop','pressure']])
      assert.equal(snap.cooling.fan[key], qois.find(q => q.name === name).value);
    runs.push(snap);
  }
  const [slow, fast] = runs;
  assert.notEqual(slow.cooling.run, fast.cooling.run);
  assert.ok(fast.cooling.peak < slow.cooling.peak);
  assert.ok(compareMeshField(fast.mesh, slow.mesh, fast.cooling.field).peak.delta < 0);
  for (const [key, exponent] of [['pressure', 2], ['power', 3]]) {
    const ratio = (90 / 70) ** exponent;
    // Both displayed values have independent half-unit rounding at six decimals.
    const {fan} = slow.cooling;
    assert.ok(fan[key] > 0 && Math.abs(fast.cooling.fan[key] - fan[key] * ratio) <= 0.5e-6 * (1 + ratio));
  }
  const refused = await solve(200);
  assert.equal(refused.status, 400);
  assert.match((await refused.json()).error, /cli-solve-conduction-airflow-card-domain/);
  const passive = await app.post('/api/cooling/run', {id:'heatsink-natural'});
  const result = await passive.json();
  assert.equal(passive.status, 200, result.error);
  const natural = validateMeshSnapshot(result.snapshot);
  assert.ok(natural.cooling.peak > slow.cooling.peak);
  assert.ok(compareMeshField(natural.mesh, slow.mesh, natural.cooling.field).peak.delta > 0);
  assert.equal(natural.cooling.fan, undefined);
  // G3: enrichment measures one missing term. The passive model still lacks
  // roundoff, so a mesh tolerance alone must never imply a complete budget.
  for (const [before, request] of [[slow,{id:'heatsink-fan',speedPercent:70}],[natural,{id:'heatsink-natural'}]]) {
    const response = await app.post('/api/cooling/run', {...request, fidelity:'adaptive'});
    const data = await response.json();
    assert.equal(response.status, 200, data.error);
    const refined = validateMeshSnapshot(data.snapshot);
    const {cooling:c} = refined;
    const tracked = await readFile(join(repoRoot,'examples/heatsink-fan',request.id+'.fsim'),'utf8');
    assert.equal(data.files.project, tracked.replace(':fidelity "auto"', ':fidelity "adaptive"'));
    const defaults = request.speedPercent ? {heatW:3,inletK:293.15,projectVersion:9} : {};
    assert.deepEqual(await readAssemblyFile(new File([data.files.project],'saved.fsim'),app.url),
      {coolingProject:{...request,...defaults,fidelity:'adaptive'}});
    assert.match(refined.source.model, /-adaptive\.fsim$/);
    assert.notEqual(c.run, before.cooling.run);
    assert.ok(c.adaptive.meshes >= 2);
    assert.ok(c.adaptive.change <= c.adaptive.tolerance);
    assert.ok(c.adaptive.halfWidth > 0 && c.adaptive.halfWidth <= 2 * c.adaptive.tolerance + 0.5e-6);
    assert.ok(Math.abs(c.peak - before.cooling.peak) <= c.adaptive.halfWidth);
    assert.deepEqual(c.missing, before.cooling.missing.filter(kind => kind !== 'discretization'));
    if (request.speedPercent) {
      assert.equal(c.outcome, 'satisfied');
      assert.ok(Math.abs(c.terms.reduce((sum,t) => sum + t.value,0) - c.total) < 5e-6);
      assert.ok(c.margin - c.required - c.total > 0);
    } else {
      assert.equal(c.outcome, 'indeterminate');
      assert.equal(c.total, null);
      assert.ok(c.missing.includes('roundoff'));
    }
  }
  assert.equal((await app.statusNow()).busy, false);
});

test('assembly route shares the single busy slot, enforces timeouts and cancels cleanly (fixture)', nativeOnly, async t => {
  const slow = await cliFixture(t, `
    // Keep the process alive briefly after disconnect to exercise the drain.
    process.on('SIGTERM', () => setTimeout(() => process.exit(0), 150));
    writeFileSync(receipt + '.tmp', JSON.stringify({pid: process.pid, dir: process.cwd()}));
    renameSync(receipt + '.tmp', receipt);
    setInterval(() => {}, 1000);
  `);
  const app = await start(t, {cli: slow.path, deadline: 5000});
  const controller = new AbortController();
  const disconnected = new Promise(resolve => app.server.once('request', (_, res) => res.once('close', resolve)));
  const pending = app.runAssembly({id: 'forced_oscillator'}, {signal: controller.signal});
  let received;
  await until(async () => {
    try { received = JSON.parse(await readFile(slow.receipt, 'utf8')); return true; }
    catch (err) { if (err.code !== 'ENOENT') throw err; return false; }
  }, 'Assembly child did not start.');
  assert.equal((await app.runAssembly({id: 'forced_oscillator'})).status, 409);
  assert.equal((await app.post('/api/assembly/study', {})).status, 409);
  assert.equal((await app.post('/api/cooling/run', {id:'cooling-pulsed'})).status, 409);
  controller.abort();
  await assert.rejects(pending, err => err.name === 'AbortError');
  await disconnected;
  // A new request gets its own validation failure, never the old child's 409.
  assert.equal((await app.post('/api/assembly/study', {})).status, 400);
  assert.equal((await app.statusNow()).busy, false);
  assert.equal(existsSync(received.dir), false);
  assert.throws(() => process.kill(received.pid, 0), err => err.code === 'ESRCH');

  const tight = await start(t, {cli: slow.path, deadline: 50});
  const timedOut = await tight.runAssembly({id: 'forced_oscillator'});
  assert.equal(timedOut.status, 400);
  assert.match((await timedOut.json()).error, /budget|timeout|time limit/i);
  await until(async () => !(await tight.statusNow()).busy, 'Timed-out assembly child held busy slot.');
});

test('G0 geometry design only admits a positive target for the tracked assembly and analysis', async t => {
  const app = await start(t);
  const model = {id:'gas_piston', analysis:'modal'}, target = {value:12, unit:'Hz'};
  const post = body => app.post('/api/assembly/study', {model, target, ...body});
  for (const body of [
    {model:{id:'forced_oscillator', analysis:'modal'}}, {model:{id:'gas_piston'}},
    {model:{...model, source:'(assembly "gas_piston")'}}, {target:{...target, unit:'W'}},
    {target:{...target, value:0}}, {target:{...target, value:'12'}}, {target:null},
    {target:{...target, upper:1}}, {limit:target}, {design:{}},
  ]) assert.equal((await post(body)).status, 400, JSON.stringify(body));
  assert.equal((await post({})).status, 503);
  assert.equal((await app.statusNow()).busy, false);
});

test('G0 fin sizing accepts only the two final objectives on the tracked channel', async t => {
  const app = await start(t);
  const model = {id:'pires_fonseca_laminar_fin_cht', analysis:'transient'};
  const study = extra => app.post('/api/assembly/study', {model, objective:'base_power', ...extra});
  for (const patch of [{objective:'peak'}, {objective:null}, {upper:1}, {target:{value:3,unit:'W'}},
    {model:{id:'balance_hairspring'}}, {model:{...model,source:'(assembly "pires_fonseca_laminar_fin_cht")'}}])
    assert.equal((await study(patch)).status, 400);
  for (const objective of ['base_power','fin_peak_temp']) assert.equal((await study({objective})).status, 503);
});

test('G3 fin sizing compares final readings on a fixed half-pitch and replays the selected channel', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run the native studies',
}, async t => {
  const app = await start(t, {cli:realCli});
  const model = {id:'pires_fonseca_laminar_fin_cht', analysis:'transient'};
  const original = await readFile(resolve(repoRoot, galleryEntry(model.id).file), 'utf8');
  async function solve(source) {
    const res = await app.runAssembly({...model,source});
    assert.equal(res.status, 200, await res.clone().text());
    return JSON.parse((await res.json()).report).probe_series;
  }
  const baseline = await solve(original);
  for (const [objective,sense] of [['fin_peak_temp','minimize'],['base_power','maximize']]) {
    const res = await app.post('/api/assembly/study', {model, objective});
    assert.equal(res.status, 200, await res.clone().text());
    const {source,report,replay,study} = await res.json();
    const saved = await readAssemblyFile(new File([study], 'spacing.fsim'), app.url);
    assert.equal(saved.studyObjective, objective);
    const r = JSON.parse(report).receipt, x = r.best_design.x[0];
    assert.equal(r.objective_sense, sense);
    assert.equal(r.objective_target, null);
    assert.equal(source, original.replace('0.00093m', x + 'm'));
    const {probe_series, qoi_budget} = JSON.parse(replay);
    assert.deepEqual(await solve(source), probe_series);
    const value = series => series.probes.find(p => p.name === objective).final;
    assert.equal(value(probe_series), r.best_design.raw_objective_qoi);
    assert.ok(sense === 'minimize' ? value(probe_series) <= value(baseline) : value(probe_series) >= value(baseline));
    const power = probe_series.probes.find(p => p.name === 'base_power');
    assert.ok(power.peak > power.final && power.final > 0);
    assert.equal(qoi_budget.requirements[0].nominal, probe_series.probes.find(p => p.name === 'fin_peak_temp').peak);
    console.log('goal=%s half_width_mm=%d final=%d startup_W=%d',objective,x*1000,value(probe_series),power.values[0]);
  }
});

test('G0 hairspring rate counts bracketed half cycles and refuses an incomplete or mistimed replay', () => {
  const clock = {steps:8, dt:0.125, stride:1}, ledger = {steps:8, duration_s:1};
  const angle = {unit:'rad', kind:'field-quantity', values:[0, 1, 0, 0, -1, 0, -1, 1, 0]};
  // Crossings at 2.5 and 6.5 samples. The touch at 5 and endpoint zeros do not count.
  assert.equal(balanceFrequency(angle, clock, ledger), 1);
  for (const patch of [{unit:'Hz'}, {values:angle.values.slice(1)}, {values:[0,1,0,1,0,0,-1,-1,0]}])
    assert.throws(() => balanceFrequency({...angle,...patch}, clock, ledger), /balance/);
  assert.throws(() => balanceFrequency(angle, clock, {...ledger, duration_s:2}), /balance/);
});

test('G1/G3 hairspring sizing replays the blade angle and respects the thickness bounds', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run the native studies',
}, async t => {
  const app = await start(t, {cli:realCli});
  const model = {id:'balance_hairspring', analysis:'transient'};
  const original = await readFile(resolve(repoRoot, galleryEntry(model.id).file), 'utf8');
  for (const value of [4, 3, 8]) {
    const res = await app.post('/api/assembly/study', {model, target:{value, unit:'Hz'}});
    assert.equal(res.status, 200, await res.clone().text());
    const {source, report, replay, achieved, study} = await res.json();
    const saved = await readAssemblyFile(new File([study], 'rate.fsim'), app.url);
    assert.equal(saved.studyTarget, value);
    const r = JSON.parse(report).receipt, thickness = r.best_design.x[0];
    assert.equal(r.objective_target, value);
    assert.equal(source, original.replace(':blade-thickness 0.00005m', ':blade-thickness ' + thickness + 'm'));
    if (value === 8) assert.equal(thickness, 0.000065);
    else assert.ok(Math.abs(achieved - value) < 0.01);
    // k = EI/L for the 12-turn blade. The square balance turns about its centre.
    const stiffness = 2.12e11 * 0.0003 * thickness ** 3 / (12 * 2 * Math.PI * 0.0015 * 12);
    const inertia = 7800 * 0.01 ** 2 * 0.001 * (2 * 0.01 ** 2) / 12;
    const omega = Math.sqrt(stiffness / inertia);
    const phase = 2 * Math.atan(omega * 0.001 / 2); // implicit midpoint
    const snap = readAnalysisReport(replay, 'Selected hairspring');
    const angle = snap.analysis.probes.find(p => p.name === 'turn');
    assert.equal(angle.unit, 'rad');
    assert.equal(angle.count, 1001);
    assert.ok(Math.abs(achieved - r.best_design.raw_objective_qoi) < 1e-10);
    assert.ok(Math.abs(achieved - phase * 1000 / (2 * Math.PI)) < 1e-5);
    for (const [i, theta] of angle.values.entries())
      assert.ok(Math.abs(theta - 80 / omega * Math.sin(i * phase)) < 1e-10, 'angle at step ' + i);
    assert.equal(snap.budget.requirements[0].outcome, 'indeterminate');
  }
});

test('native spring study ranks both loads and replays whichever misses the target more', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run the native studies',
}, async t => {
  const app = await start(t, {cli:realCli, results:await resultsDirectory(t)});
  const id = 'forced_oscillator', model = {id, analysis:'transient'};
  const original = await readFile(resolve(repoRoot, galleryEntry(id).file), 'utf8');
  const preset = GEOMETRY_STUDIES.get(id);
  for (const [value, binding] of [[0.005, 'light'], [0.001, 'heavy']]) {
    const res = await app.post('/api/assembly/study', {model, target:{value, unit:'m'}});
    assert.equal(res.status, 200, await res.clone().text());
    const {report, study, replay, source, achieved} = await res.json();
    const saved = await readAssemblyFile(new File([study], 'spring.fsim'), app.url);
    assert.equal(saved.studyTarget, value);
    const {receipt:r} = JSON.parse(report), best = r.best_design;
    assert.equal(best.worst_scenario, binding);
    assert.equal(achieved, best.raw_objective_qoi);
    assert.equal(r.evaluations_used, 16);
    assert.equal(r.solver_work.steps, 800);
    assert.equal(r.constraints[0].robust_status, 'indeterminate');
    assert.equal(source, springTrial(original, best.x[0], binding));
    assert.equal(readAnalysisReport(replay, id).analysis.probes.find(p => p.name === 'mass_pos').final, achieved);
    // Damped step response of the 1.95 kg block with a 4 N s/m dashpot.
    const scored = r.doe_ranking.map(({x:[k], worst_scenario, raw_objective_qoi, feasible}) => {
      const a = 2 / 1.95, w = Math.sqrt(k / 1.95 - a*a);
      const displacement = force => force / k * (1 - Math.exp(-a*0.05) *
        (Math.cos(w*0.05) + a/w * Math.sin(w*0.05)));
      const vMax = Math.max(...Array.from({length:51}, (_, i) =>
        25 / (1.95*w) * Math.exp(-a*i/1000) * Math.sin(w*i/1000)));
      const error = force => Math.abs(displacement(force) - value);
      const heavy = error(25) > error(10);
      assert.equal(worst_scenario, !feasible || heavy ? 'heavy' : 'light');
      assert.equal(feasible, vMax <= 0.4);
      // Rank against the continuous solution, but test the actual samples
      // against the exact midpoint propagator ((1 + hλ/2)/(1 - hλ/2))^50.
      const u = -a * 0.0005, v = w * 0.0005, denom = (1-u)**2 + v*v;
      const re = (1-u*u-v*v)/denom, im = 2*v/denom, phase = 50*Math.atan2(im, re);
      const sampled = (heavy ? 25 : 10) / k * (1 - Math.hypot(re, im)**50 *
        (Math.cos(phase) + a/w * Math.sin(phase)));
      assert.ok(Math.abs(raw_objective_qoi - sampled) < 1e-13);
      return {k, violation:Math.max(0, vMax - 0.4), gap:Math.max(error(25), error(10))};
    });
    assert.equal(scored.length, 8);
    assert.ok(scored.at(-1).violation > 0);
    assert.deepEqual(scored, [...scored].sort((a,b) => a.violation - b.violation || a.gap - b.gap));
    assert.equal(best.x[0], scored[0].k);
    assert.throws(() => selectedGeometry(original, report.replace('"rank":2', '"rank":8'), preset, value), /ranking/);
  }
});

test('G1/G3 native geometry design replays Fourier conduction and Rüchardt frequency at the selected length', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run the native studies',
}, async t => {
  const app = await start(t, {cli:realCli});
  async function tune(id, analysis, value, unit, probe, stat) {
    const res = await app.post('/api/assembly/study', {model:{id, analysis}, target:{value, unit}});
    assert.equal(res.status, 200, await res.clone().text());
    const {report, replay, source, study} = await res.json();
    const saved = await readAssemblyFile(new File([study], 'design.fsim'), app.url);
    assert.deepEqual([saved.entry.id, saved.analysis, saved.studyTarget], [id, analysis, value]);
    const r = JSON.parse(report).receipt, length = r.best_design.x[0];
    assert.equal(r.objective_target, value);
    assert.equal(r.variables[0].selected, length);
    const original = await readFile(resolve(repoRoot, galleryEntry(id).file), 'utf8');
    assert.equal(source, original.replace(unit === 'W' ? '0.01343m' : '0.20m', length+'m'));
    const rebuild = (receipt, text = original) => selectedGeometry(text,
      JSON.stringify({...JSON.parse(report), receipt}), GEOMETRY_STUDIES.get(id), value);
    assert.throws(() => rebuild({...r, optimum_budget_design_x:[length + 0.01]}), /geometry/);
    assert.throws(() => rebuild(r, original + original), /geometry/);
    if (unit === 'W') assert.throws(() => rebuild({...r, probe_gradient_verifications:[]}), /gradient/);
    const snap = readAnalysisReport(replay, 'Geometry replay');
    assert.equal(snap.analysis.kind, analysis);
    const p = snap.analysis.probes.find(p => p.name === probe);
    assert.equal(p.unit, unit);
    assert.equal(p[stat], r.best_design.raw_objective_qoi);
    assert.equal(snap.budget.requirements[0].outcome, 'indeterminate');
    return {q:p[stat], length, r};
  }
  const slab = await tune('srm1453_slab', 'stationary', 3.2, 'W', 'slab_heat_rate', 'final');
  const k = 0.00111 - 0.0000424 * 41 + 0.000115 * 297.15;
  assert.ok(Math.abs(slab.q - k * 0.25 ** 2 * 20 / slab.length) < 1e-11);
  assert.ok(Math.abs(slab.q - 3.2) < 1e-5);
  assert.equal(slab.r.gradient_verification.pass, true);
  const piston = value => tune('gas_piston', 'modal', value, 'Hz', 'modal.frequency_hz', 'peak');
  const near = await piston(12), beyond = await piston(30);
  assert.ok(Math.abs(near.q - 12) < 0.01);
  assert.equal(near.r.stop_reason, 'dfo-evaluation-limit');
  assert.equal(beyond.length, 0.12);
  assert.ok(beyond.q < 30);
  // Each finite-difference mode has 1e-6 relative tolerance in fs-system/tests/gas_cavity_slice.rs.
  const ratio = near.q * Math.sqrt(near.length) / (beyond.q * Math.sqrt(beyond.length));
  assert.ok(Math.abs(ratio - 1) <= 2e-6 / (1 - 1e-6), `Rüchardt f√h ratio ${ratio}`);
});

test('G0 sizing downloads restore only a tracked target or one of the two fin objectives', async t => {
  const app = await start(t);
  const open = text => readAssemblyFile(new File([text], 'renamed.fsim'), app.url);
  const template = name => readFile(join(repoRoot, 'examples/studies', name+'.fsim'), 'utf8');
  for (const [id, study] of GEOMETRY_STUDIES) {
    const original = await template(study.name);
    const change = text => original.replace(':target '+study.target+study.unit, ':target '+text);
    for (const target of [Number(study.target), 1e-7, 5.125]) {
      const draft = await open(change(target+study.unit));
      assert.deepEqual([draft.entry.id, draft.analysis, draft.source, draft.studyTarget],
        [id, study.analysis, null, target]);
    }
    for (const text of [change('1J'), change('0'+study.unit), change('-1'+study.unit), change('1e309'+study.unit),
      original.replace('packs/', 'other/'), original.replace('(seed 0x','(seed 0x9'), original.replace('60s','1s')])
      await assert.rejects(open(text), /study/);
  }
  const fin = await template('heatsink_fin_spacing_study');
  const power = fin.replace('"fin_peak_temp"', '"base_power"').replace('minimize', 'maximize');
  for (const [text, goal] of [[fin,'fin_peak_temp'], [power,'base_power']]) {
    const draft = await open(text);
    assert.deepEqual([draft.entry.id, draft.analysis, draft.source, draft.studyObjective],
      ['pires_fonseca_laminar_fin_cht', 'transient', null, goal]);
  }
  for (const text of [fin.replace('minimize','maximize'), power.replace('base_power','other'),
    power.replace('0.00110m','0.00120m'), fin.replace('assemblies/', 'other/')])
    await assert.rejects(open(text), /study/);
});

test('G0 gallery uncertainty reopens only the two tracked study templates with a positive limit', async t => {
  const app = await start(t);
  const open = text => readAssemblyFile(new File([text], 'renamed.fsim'), app.url);
  for (const [id, study] of UNCERTAINTY_STUDIES) {
    const original = await readFile(join(repoRoot, 'examples/studies', study.name+'.fsim'), 'utf8');
    const change = value => original.replace(':limit '+study.limit+study.unit, ':limit '+value);
    for (const limit of [study.limit, 1e-7, 300.25]) {
      const draft = await open(change(limit + study.unit));
      assert.equal(draft.entry.id, id);
      assert.equal(draft.analysis, study.analysis);
      assert.equal(draft.source, null);
      assert.equal(draft.studyLimit, limit);
    }
    for (const text of [change('300J'), change('0'+study.unit), change('Infinity'+study.unit),
      change('-1'+study.unit), change('1e309'+study.unit), change('1'+study.unit+' :limit 2'+study.unit),
      original.replace('packs/', 'elsewhere/'), original.replace(id+'.fsim', 'other.fsim'),
      original.replace('0x1112', '0x1113'), original.replace('60s', '1s'), original.replace(study.name, 'unknown')])
      await assert.rejects(open(text), /study/);
  }
  assert.equal((await app.statusNow()).busy, false);
});

test('G0 gallery uncertainty accepts only the tracked model and its final limit', async t => {
  const app = await start(t);
  const model = {id:'gas_piston'}, limit = {value:300, unit:'K'};
  const post = body => app.post('/api/assembly/study', {model, limit, ...body});
  for (const body of [
    {model:{id:'forced_oscillator'}}, {model:{...model, analysis:'modal'}},
    {model:{...model, source:'(assembly "edit")'}}, {limit:{...limit, unit:'W'}},
    {limit:{...limit, value:'300'}}, {limit:{...limit, value:-1}},
    {limit:{...limit, samples:1}}, {design:{}}, {study:'other.fsim'}, {thickness_m:0.0133},
  ]) assert.equal((await post(body)).status, 400, JSON.stringify(body));
  const board = {model:{id:'srm1453_slab'}, limit:{value:3.13, unit:'W'}};
  for (const thickness_m of [0.0131, 0.01364, 13.3, '0.0133', null])
    assert.equal((await post({...board, thickness_m})).status, 400);
  assert.equal((await post({...board, thickness_m:0.0133})).status, 503);
  assert.equal((await post({})).status, 503);
  assert.equal((await app.statusNow()).busy, false);
});

test('G3 native gallery uncertainty at selected thickness changes the heat distribution under one common limit', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run the native studies',
}, async t => {
  const app = await start(t, {cli:realCli});
  const model = {id:'srm1453_slab'}, limit = {value:3.13, unit:'W'};
  for (const thickness_m of [0.01318, 0.0136]) {
    const res = await app.post('/api/assembly/study', {model, limit, thickness_m});
    assert.equal(res.status, 200, await res.clone().text());
    const {report, comparison} = await res.json();
    const base = JSON.parse(report).receipt, selected = JSON.parse(comparison.report).receipt;
    assert.equal(comparison.thickness_m, thickness_m);
    assert.notEqual(selected.assembly_source, base.assembly_source);
    assert.deepEqual(selected.card_packs, base.card_packs);
    assert.equal(selected.requirement_limit, base.requirement_limit);
    const sign = Math.sign(thickness_m - 0.01343);
    assert.ok(sign * (selected.mean - base.mean) < 0);
    assert.ok(sign * (selected.compliance_prob - base.compliance_prob) > 0);
    assert.ok(Math.abs(selected.mean * thickness_m / (base.mean * 0.01343) - 1) < 0.01);
  }
});

test('G3 native gallery uncertainty separates piston linearization from slab sampling', {
  skip: !realCli && 'Set OBSERVATORY_CLI to run the native studies',
}, async t => {
  const app = await start(t, {cli:realCli});
  async function run(id, value, unit) {
    const res = await app.post('/api/assembly/study', {model:{id}, limit:{value, unit}});
    assert.equal(res.status, 200, await res.clone().text());
    const {report, study} = await res.json();
    const r = JSON.parse(report).receipt;
    const path = id === 'gas_piston' ? 'gas_piston_temperature_uq' : 'srm1453_slab_uq';
    const original = await readFile(resolve(repoRoot, 'examples/studies', path+'.fsim'), 'utf8');
    assert.equal(study, original.replace(id === 'gas_piston' ? '310K' : '3.35W', value+unit));
    assert.equal(r.requirement_limit, value);
    assert.equal(r.requirement_unit, unit);
    const preset = UNCERTAINTY_STUDIES.get(id);
    assert.throws(() => readGalleryUncertainty(report, preset, value + 1), /limit/);
    let saved;
    const open = text => readImport([new File([text], 'receipt.json')], {
      onGalleryStudy:(original, study, receipt) => { saved = {original, study, receipt}; },
    });
    assert.equal(await open(report), null);
    assert.deepEqual(saved, {original:report, study:preset, receipt:r});
    saved = null;
    const invalid = JSON.parse(report);
    invalid.receipt.requirement_limit = null;
    await assert.rejects(open(JSON.stringify(invalid)), /limit/);
    if (unit === 'W') {
      const impossible = JSON.parse(report);
      const cs = impossible.receipt.anytime_cs;
      cs.mean = impossible.receipt.compliance_prob = cs.mean - 0.5 / cs.n;
      await assert.rejects(open(JSON.stringify(impossible)), /confidence sequence/);
      cs.mean = impossible.receipt.compliance_prob = r.compliance_prob;
      cs.lo = 0;
      cs.hi = 1;
      await assert.rejects(open(JSON.stringify(impossible)), /confidence sequence/);
    }
    const incomplete = JSON.parse(report);
    if (unit === 'W') incomplete.receipt.anytime_cs.n--;
    else incomplete.receipt.tangent_verification.pass = false;
    assert.throws(() => readGalleryUncertainty(JSON.stringify(incomplete), preset, value), /confidence sequence|tangent/);
    await assert.rejects(open(JSON.stringify(incomplete)), /confidence sequence|tangent/);
    assert.equal(saved, null);
    return r;
  }
  const piston = await run('gas_piston', 300.25, 'K');
  const span = Math.abs(piston.tangent_verification.gradient[0]) * 60;
  assert.ok(Math.abs(piston.nominal_value - 300) < 1e-8);
  assert.ok(Math.abs(piston.std_dev - span/Math.sqrt(3)) < 1e-9);
  assert.ok(Math.abs(piston.compliance_prob - (0.5 + 0.25/(2*span))) < 1e-9);
  assert.equal(piston.anytime_cs, null);
  const slab = await run('srm1453_slab', 3.35, 'W');
  const tight = await run('srm1453_slab', 3.13, 'W');
  assert.equal(slab.compliance_prob, 1);
  assert.ok(slab.anytime_cs.lo < 1 && slab.anytime_cs.lo > 0);
  assert.ok(tight.compliance_prob > 0 && tight.compliance_prob < slab.compliance_prob);
  assert.equal(tight.anytime_cs.n, tight.samples_completed);
  assert.equal(tight.mean, slab.mean);
  assert.equal(tight.assembly_source, slab.assembly_source);
  assert.notEqual(tight.source, slab.source);
});

const oscillatorDesign = {input:'load', inputUnit:'N', initial:10, lower:2, upper:25,
  probe:'mass_pos', unit:'m', target:0.009, capProbe:'mass_vel', capUnit:'m/s', cap:0.32};

test('G0 source design validates one transient and bounded quantities before dispatch', async t => {
  const app = await start(t);
  const source = await readFile(resolve(repoRoot, galleryEntry('forced_oscillator').file), 'utf8');
  const model = {id:'forced_oscillator', analysis:'transient', source};
  const post = data => app.post('/api/assembly/study', {model, design:oscillatorDesign, ...data});
  for (const data of [
    {model:{...model, analysis:'modal'}}, {model:{...model, source:null}},
    {model:{...model, source:source.replace('0.001s', '0.0000001s')}},
    {materials:[]}, {design:{...oscillatorDesign, lower:11}}, {design:{...oscillatorDesign, cap:null}},
    {design:{...oscillatorDesign, capUnit:undefined}}, {design:{...oscillatorDesign, probe:'"'}},
    {design:{...oscillatorDesign, unit:'unspecified'}}, {design:{...oscillatorDesign, method:'auto'}},
  ]) assert.equal((await post(data)).status, 400, JSON.stringify(data));
  assert.equal((await post({})).status, 503);
  assert.equal((await app.statusNow()).busy, false);
});

test('G1 native source study replays the selected design in the browser runtime', {
  skip: !realCli ? 'Set OBSERVATORY_CLI to run the native study' : wasmOnly.skip,
}, async t => {
  const app = await start(t, {cli:realCli});
  const {original, solve} = await oscillatorFixture();
  const study = async (design, stiffness = 200) => {
    const source = original.replace('200N/m', stiffness + 'N/m');
    const model = {id:'forced_oscillator', analysis:'transient', source};
    let input;
    solve(source, controls => { [input] = controls; });
    const response = await app.post('/api/assembly/study', {model, design});
    assert.equal(response.status, 200, await response.clone().text());
    const data = await response.json();
    const receipt = readSourceDesign(data.report, design);
    assert.equal(receipt.gradient_verification.pass, true);
    const best = receipt.best_design;
    const [load] = best.x;
    const replay = solve(load === input.value ? source : changeInput(source, input, 0, load));
    const [x, v] = replay.traces.series.map(channel => channel.values.at(-1));
    assert.ok(Math.abs(best.raw_objective_qoi - x) < 1e-12);
    // Independent response to a constant load from rest at 50 ms.
    const t = 0.05, m = 1.95, a = 2 / m, w = Math.sqrt(stiffness / m - a * a);
    const exact = load / stiffness * (1 - Math.exp(-a * t) * (Math.cos(w * t) + a / w * Math.sin(w * t)));
    if (stiffness === 200) assert.ok(Math.abs(x - exact) < 3e-7);
    else {
      // A stiffer spring increases the 1 ms integration error. Keep that
      // sample and verify the second-order error against two finer grids.
      const [half, fine] = refinedSources(replay).map(s => solve(s.source).traces.series[0].values.at(-1));
      const errors = [x, half, fine].map(y => Math.abs(y - exact));
      assert.ok(errors[2] < 3e-8);
      assert.ok(Math.abs(errors[0] / errors[1] - 4) < 0.01 && Math.abs(errors[1] / errors[2] - 4) < 0.01);
      assert.ok(Math.abs((4 * half - x) / 3 - exact) < 1e-10);
    }
    assert.equal((await app.statusNow()).busy, false);
    return {load, x, v, receipt, report:data.report};
  };
  const capped = await study(oscillatorDesign);
  assert.ok(capped.load > 13 && capped.load < 14);
  assert.ok(capped.v <= 0.32 && Math.abs(capped.receipt.constraints[0].value - capped.v) < 1e-12);
  assert.equal(capped.receipt.constraints[0].robust_status, 'indeterminate');
  for (const change of [
    r => { r.status = 'paused'; },
    r => { r.probe_gradient_verifications.find(p => p.role === 'objective').probe = 'other'; },
    r => { r.variables[0].owner = 'other'; },
    r => { r.best_design.x[0] = 30; },
    r => { r.constraints[0].limit = 3.2; },
    r => { r.constraints[0].nominal_compliant = false; },
  ]) {
    const changed = JSON.parse(capped.report);
    change(changed.receipt);
    assert.throws(() => readSourceDesign(JSON.stringify(changed), oscillatorDesign));
  }
  const {capProbe, capUnit, cap, ...free} = oscillatorDesign;
  const changed = await study({...free, target:0.012});
  assert.ok(changed.load > 19 && changed.load < 21 && changed.v > 0.32);
  assert.ok(Math.abs(changed.x - 0.012) < 1e-5);
  assert.deepEqual(changed.receipt.constraints, []);
  const stiffer = await study({...free, target:0.012}, 400);
  assert.ok(stiffer.load > changed.load && Math.abs(stiffer.x - 0.012) < 1e-5);
  // A strictly positive load cannot meet a zero velocity cap in this interval.
  // The CLI emits a partial best point on exhaustion. It cannot be replayed
  // or announced as the result of a completed design.
  const stopped = await app.post('/api/assembly/study', {
    model:{id:'forced_oscillator', analysis:'transient', source:original},
    design:{...oscillatorDesign, cap:0},
  });
  assert.equal(stopped.status, 400);
  const body = await stopped.json();
  assert.match(body.error, /Study budget exhausted \(max-evals\)/);
  assert.equal(Object.hasOwn(body, 'report'), false);
  assert.equal((await app.statusNow()).busy, false);
});

test(
  'live zero-mock E2E: Observatory runs real frankensim on forced_oscillator modal, srm1453_slab 8-term verdict, and counterfactual edit',
  {skip: !realCli && 'frankensim CLI binary not built; set OBSERVATORY_CLI or build target/release/frankensim'},
  async t => {
    const app = await start(t, {cli: realCli});
    assert.equal(app.status.system_ready, true);

    // 1. Real forced_oscillator.fsim modal analysis against closed-form damped oscillator oracle.
    const modalRes = await app.runAssembly({id: 'forced_oscillator', analysis: 'modal'});
    assert.equal(modalRes.status, 200, await modalRes.clone().text());
    const modalData = await modalRes.json();
    assert.equal(modalData.modified, false);
    const modalSnap = readAnalysisReport(modalData.report, 'Forced damped oscillator · modal');
    assert.equal(modalSnap.analysis.kind, 'modal');
    const byName = Object.fromEntries(modalSnap.analysis.probes.map(p => [p.name, p]));
    const m = 7800.0 * 0.1 * 0.05 * 0.05; // 1.95 kg from Heptonstall LIGO P1400229 pack
    const omegaExpected = Math.sqrt(200.0 / m);
    const zetaExpected = 4.0 / (2.0 * Math.sqrt(200.0 * m));
    const fdExpected = (omegaExpected * Math.sqrt(1 - zetaExpected * zetaExpected)) / (2 * Math.PI);
    assert.ok(Math.abs(byName['modal.natural_rad_s'].values[0] - omegaExpected) < 1e-6);
    assert.ok(Math.abs(byName['modal.damping_ratio'].values[0] - zetaExpected) < 1e-6);
    assert.ok(Math.abs(byName['modal.frequency_hz'].values[0] - fdExpected) < 1e-6);

    // 2. Real srm1453_slab.fsim stationary analysis with live 8-term NIST SRM 1453 QoI verdict table.
    const srmRes = await app.runAssembly({id: 'srm1453_slab', analysis: 'stationary'});
    assert.equal(srmRes.status, 200, await srmRes.clone().text());
    const srmData = await srmRes.json();
    const srmSnap = readAnalysisReport(srmData.report, 'NIST SRM 1453 insulation slab · stationary');
    assert.equal(srmSnap.analysis.kind, 'stationary');
    const qProbe = srmSnap.analysis.probes.find(p => p.name === 'slab_heat_rate');
    const resProbe = srmSnap.analysis.probes.find(p => p.name === 'stationary.residual_norm');
    assert.ok(qProbe && resProbe);
    // G1 Fourier conduction, using the tabulated density and mean temperature.
    const k = 0.00111 - 0.0000424 * 41 + 0.000115 * 297.15;
    const q = k * 0.25 ** 2 * 20 / 0.01343;
    assert.ok(Math.abs(qProbe.final - q) < 1e-11, `unexpected Q=${qProbe.final}`);
    assert.equal(resProbe.final, 0);
    assert.ok(srmSnap.budget && srmSnap.budget.requirements.length === 1);
    const req0 = srmSnap.budget.requirements[0];
    assert.equal(req0.outcome, 'pass');
    assert.equal(req0.terms.length, 8);
    assert.deepEqual(req0.unmeasured_terms, []);
    const term = (req, kind) => req.terms.find(t => t.kind === kind);
    const model = term(req0, 'model-form');
    assert.equal(model.state, 'measured');
    assert.ok(Math.abs(model.value - 0.0017873) < 1e-6, `unexpected model-form=${model.value}`);
    assert.match(model.reason, /Independent face inputs span 19\.9 to 20\.1 K/);
    assert.ok(Math.abs(req0.nominal_margin - (3.35 - q)) < 1e-11);
    const known = ['parameters', 'geometry', 'boundary-conditions', 'measurement'].reduce((sum, kind) => {
      const {state, value} = term(req0, kind);
      assert.equal(state, 'measured', kind);
      assert.ok(value > 0, kind);
      return sum + value;
    }, 0);
    const hi = 1.015 * k * 0.2505 ** 2 * 20.1 / 0.01318 + 0.005;
    assert.ok(Math.abs(q + known - hi) < 1e-11, `unexpected upper endpoint=${q + known}`);
    assert.ok(known > 0.13 && known + model.value < req0.nominal_margin);

    // G3 Same heat rate, but the source covers fixed faces. Vary only the design limit.
    const srmSrc = (await (await fetch(app.url + '/api/assemblies/srm1453_slab')).json()).source;
    const fixed = fixedFaceSlab(srmSrc);
    for (const [limit, outcome] of [['3.35W', 'pass'], ['2.95W', 'fail'], ['3.20W', 'indeterminate']]) {
      const response = await app.runAssembly({id: 'srm1453_slab', analysis: 'stationary', source: fixed.replace('3.35W', limit)});
      assert.equal(response.status, 200, await response.clone().text());
      const result = await response.json();
      assert.equal(result.modified, true);
      const snap = readAnalysisReport(result.report, 'Fixed faces');
      assert.equal(snap.analysis.probes.find(p => p.name === 'slab_heat_rate').final, qProbe.final);
      const req = snap.budget.requirements[0];
      assert.equal(req.outcome, outcome, limit);
      assert.equal(req.terms.length, 8);
      assert.deepEqual(req.unmeasured_terms, []);
      assert.equal(term(req, 'model-form').state, 'negligible');
      assert.equal(term(req, 'boundary-conditions').value, 0);
    }

    // 3. Live counterfactual edit: 4x stiffness doubles modal omega_n without touching disk.
    const trackedDiskBefore = await readFile(join(repoRoot, 'examples/assemblies/forced_oscillator.fsim'), 'utf8');
    const srcPayload = await (await fetch(app.url + '/api/assemblies/forced_oscillator')).json();
    assert.equal(srcPayload.source, trackedDiskBefore);
    const stiffSource = srcPayload.source.replace(':stiffness 200N/m', ':stiffness 800N/m');
    assert.notEqual(stiffSource, srcPayload.source);
    const cfRes = await app.runAssembly({id: 'forced_oscillator', analysis: 'modal', source: stiffSource});
    assert.equal(cfRes.status, 200, await cfRes.clone().text());
    const cfData = await cfRes.json();
    assert.equal(cfData.modified, true);
    const cfSnap = readAnalysisReport(cfData.report, 'Forced damped oscillator · modal (edited)');
    const cfOmega = cfSnap.analysis.probes.find(p => p.name === 'modal.natural_rad_s').values[0];
    assert.ok(Math.abs(cfOmega / omegaExpected - 2.0) < 1e-6, `4x k must double omega_n, ratio=${cfOmega / omegaExpected}`);
    assert.equal(await readFile(join(repoRoot, 'examples/assemblies/forced_oscillator.fsim'), 'utf8'), trackedDiskBefore);

    // 4. Real drum_strike.fsim coupled transient (Mylar heads + N2 cavity + hickory strike + baffled mics).
    const drumRes = await app.runAssembly({id: 'drum_strike', analysis: 'transient'});
    assert.equal(drumRes.status, 200, await drumRes.clone().text());
    const drumData = await drumRes.json();
    const drumSnap = readAnalysisReport(drumData.report, 'Two-head Mylar drum strike · transient');
    assert.equal(drumSnap.analysis.kind, 'transient');
    const mb = drumSnap.analysis.probes.find(p => p.name === 'mb');
    const mr = drumSnap.analysis.probes.find(p => p.name === 'mr');
    assert.ok(mb && mr && mb.count === 240 && mr.count === 240);
    assert.equal(mb.values[0], 0, 'causal silence before acoustic arrival at batter mic');
    assert.equal(mr.values[0], 0, 'causal silence before acoustic arrival at resonant mic');
    assert.ok(mb.values.some(v => v < -1.0) && mr.values.some(v => v > 1.0), 'opposite arrival polarity expected');

    // 5. Real solver refusal on out-of-certificate counterfactual returns 400 with diagnostic and releases busy slot.
    const badSrm = srmSrc.replace('307.15K', '309.15K');
    assert.notEqual(badSrm, srmSrc);
    const refRes = await app.runAssembly({id: 'srm1453_slab', analysis: 'stationary', source: badSrm});
    assert.equal(refRes.status, 400);
    const refBody = await refRes.json();
    assert.match(refBody.error, /20 K|refused/i);
    assert.equal(Object.hasOwn(refBody, 'report'), false);
    assert.equal((await app.statusNow()).busy, false);
  },
);
