import {test} from 'node:test';
import assert from 'node:assert/strict';
import {access, mkdtemp, readdir, readFile, rm, stat, writeFile} from 'node:fs/promises';
import {constants, existsSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {dirname, isAbsolute, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {createObservatory} from '../server.mjs';
import {
  ASSEMBLY_GALLERY,
  ASSEMBLY_LIMITS,
  galleryCatalog,
  galleryEntry,
  readAssemblyRequest,
} from '../assembly-gallery.mjs';
import {readAnalysisReport} from '../analysis-data.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(here, '../../..');
const nativeOnly = {skip: process.platform === 'win32'};
const exeExt = process.platform === 'win32' ? '.exe' : '';

function resolveRealCli() {
  const candidates = [
    process.env.OBSERVATORY_CLI,
    join(repoRoot, 'target/release/frankensim' + exeExt),
    join(repoRoot, 'target/debug/frankensim' + exeExt),
  ].filter(Boolean);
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

async function cliFixture(t, body) {
  const dir = await mkdtemp(join(tmpdir(), 'observatory-assembly-test-'));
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
  t.after(() => rm(dir, {recursive: true, force: true}));
  return {path, receipt};
}

test('tracked assembly gallery covers every examples/assemblies/*.fsim file and every pinned pack exists on disk', async () => {
  const ids = new Set();
  for (const entry of ASSEMBLY_GALLERY) {
    assert.ok(!ids.has(entry.id), `duplicate gallery id: ${entry.id}`);
    ids.add(entry.id);
    assert.ok(entry.analyses.includes(entry.defaultAnalysis), `${entry.id} defaultAnalysis not in analyses`);
    assert.equal(galleryEntry(entry.id), entry);
    for (const rel of [entry.file, ...entry.materials, ...entry.interfaces]) {
      const abs = resolve(repoRoot, rel);
      await access(abs, constants.R_OK);
      assert.ok((await stat(abs)).isFile(), `expected file: ${rel}`);
    }
  }
  const onDisk = (await readdir(join(repoRoot, 'examples/assemblies')))
    .filter(name => name.endsWith('.fsim'))
    .map(name => name.slice(0, -5))
    .sort();
  assert.deepEqual([...ids].sort(), onDisk);
  const catalog = galleryCatalog();
  assert.equal(catalog.length, ASSEMBLY_GALLERY.length);
  for (const item of catalog) {
    assert.equal(Object.hasOwn(item, 'materials'), false);
    assert.equal(Object.hasOwn(item, 'interfaces'), false);
  }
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

test('assembly catalog and source endpoints enforce loopback/origin rules and allow-list lookup', async t => {
  const app = await start(t);
  const listRes = await fetch(app.url + '/api/assemblies');
  assert.equal(listRes.status, 200);
  const list = await listRes.json();
  assert.equal(list.ready, false);
  assert.equal(list.assemblies.length, ASSEMBLY_GALLERY.length);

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

test('assembly route shares the single busy slot, enforces timeouts and cancels cleanly (fixture)', nativeOnly, async t => {
  const slow = await cliFixture(t, `
    writeFileSync(receipt + '.tmp', JSON.stringify({pid: process.pid}));
    renameSync(receipt + '.tmp', receipt);
    setInterval(() => {}, 1000);
  `);
  const app = await start(t, {cli: slow.path, deadline: 5000});
  const controller = new AbortController();
  const pending = app.runAssembly({id: 'forced_oscillator'}, {signal: controller.signal});
  let received;
  await until(async () => {
    try { received = JSON.parse(await readFile(slow.receipt, 'utf8')); return true; }
    catch (err) { if (err.code !== 'ENOENT') throw err; return false; }
  }, 'Assembly child did not start.');
  assert.equal((await app.runAssembly({id: 'forced_oscillator'})).status, 409);
  controller.abort();
  await assert.rejects(pending, err => err.name === 'AbortError');
  await until(async () => !(await app.statusNow()).busy, 'Cancelled assembly child held busy slot.');
  assert.throws(() => process.kill(received.pid, 0), err => err.code === 'ESRCH');

  const tight = await start(t, {cli: slow.path, deadline: 50});
  const timedOut = await tight.runAssembly({id: 'forced_oscillator'});
  assert.equal(timedOut.status, 400);
  assert.match((await timedOut.json()).error, /budget|timeout|time limit/i);
  await until(async () => !(await tight.statusNow()).busy, 'Timed-out assembly child held busy slot.');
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
    assert.ok(Math.abs(qProbe.final - 3.122100707371556) < 1e-5, `unexpected Q=${qProbe.final}`);
    assert.equal(resProbe.final, 0);
    assert.ok(srmSnap.budget && srmSnap.budget.requirements.length === 1);
    const req0 = srmSnap.budget.requirements[0];
    assert.equal(req0.outcome, 'pass');
    assert.equal(req0.terms.length, 8);
    assert.equal(req0.unmeasured_terms.length, 0);
    assert.ok(Math.abs(req0.nominal_margin - 0.22789929) < 1e-4, `unexpected margin=${req0.nominal_margin}`);
    const totalHalfWidth = req0.terms.reduce((sum, term) => sum + (term.value ?? 0), 0);
    assert.ok(totalHalfWidth > 0.13 && totalHalfWidth < req0.nominal_margin, `unexpected totalHalfWidth=${totalHalfWidth}`);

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
    const srmSrc = (await (await fetch(app.url + '/api/assemblies/srm1453_slab')).json()).source;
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
