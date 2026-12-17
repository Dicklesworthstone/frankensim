import {test} from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp, readFile, writeFile, rm, access} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {isAbsolute, join, dirname} from 'node:path';
import {existsSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {createObservatory} from '../server.mjs';
import {readImport} from '../import-files.mjs';
import {SYSTEM_BUILD, SYSTEM_EXAMPLES, SYSTEM_LIMITS, readSystemScene, readSystemReport} from '../system-scene.mjs';

const scene = {
  schema:'frankensim.system.v0', duration_s:0.1, step_s:0.01, sample_every_s:0.05,
  elements:{
    body:{kind:'heat_capacity', capacity_j_k:50, temperature_k:293.15},
    heater:{kind:'heater', power_w:30},
  },
  connections:[{join:['body.heat', 'heater.heat']}],
};
const report = {
  schema:'frankensim.system.result.v0', scene:'transport-fixture.json',
  time_s:0.1, steps:10, iterations:10, shortenings:0, ledger_steps:10,
  plan:{blocks:1, loops:0}, elements:[],
  totals:{energy_residual_j:0},
  samples:[
    {time_s:0, values:{'body.temperature_k':293.15, 'heater.energy_in_j':0}},
    {time_s:0.05, values:{'body.temperature_k':293.18, 'heater.energy_in_j':1.5}},
    {time_s:0.1, values:{'body.temperature_k':293.21, 'heater.energy_in_j':3}},
  ],
  no_claim:'Synthetic transport fixture; this test does not execute or validate Rust physics.',
};
const output = JSON.stringify(report) + '\n';
const heaterInputs = {voltage:0.2, duration:0.1, resistivity:2, support:'tension', strain:0.0001, limit:0.01};
const nativeOnly = {skip:process.platform === 'win32'};

async function start(t, options={}) {
  const app = createObservatory({engine:'/nonexistent/observatory-heater', cli:'/nonexistent/frankensim', ...options});
  await new Promise(resolve => app.server.listen(0, '127.0.0.1', resolve));
  t.after(() => app.shutdown());
  const url = 'http://127.0.0.1:' + app.server.address().port;
  const status = await (await fetch(url + '/api/status')).json();
  const post = (path, data, options={}) => fetch(url + path, {
    method:'POST', ...options,
    headers:{'Content-Type':'application/json', 'x-observatory-token':status.token, ...options.headers},
    body:JSON.stringify(data),
  });
  return {...app, url, status, post,
    run:(source=JSON.stringify(scene), options={}) => post('/api/system/run', {scene:source}, options),
    statusNow:async () => (await fetch(url + '/api/status')).json(),
  };
}

async function until(predicate, message) {
  const end = Date.now() + 3000;
  do {
    if (await predicate()) return;
    await new Promise(resolve => setTimeout(resolve, 10));
  } while (Date.now() < end);
  assert.fail(message);
}

async function fixture(t, body) {
  const dir = await mkdtemp(join(tmpdir(), 'observatory-system-test-'));
  const path = join(dir, 'fixture.mjs');
  const receipt = join(dir, 'received.json');
  const source = [
    '#!/usr/bin/env node',
    "import assert from 'node:assert/strict';",
    "import {readFileSync, renameSync, writeFileSync} from 'node:fs';",
    "import {isAbsolute, dirname} from 'node:path';",
    'const args = process.argv.slice(2);',
    'const output = ' + JSON.stringify(output) + ';',
    'const receipt = ' + JSON.stringify(receipt) + ';',
    "if (args[0] === '--json') {",
    "  assert.equal(args.length, 3); assert.equal(args[1], 'system');",
    '  assert.ok(isAbsolute(args[2])); assert.equal(dirname(args[2]), process.cwd());',
    "  const source = readFileSync(args[2], 'utf8');",
    '  const scene = JSON.parse(source);',
    "  if (scene.schema === 'frankensim.system.v0') assert.equal(source.trim(), JSON.stringify(scene));",
    "  writeFileSync(receipt + '.tmp', JSON.stringify({args, source, pid:process.pid})); renameSync(receipt + '.tmp', receipt);",
    body,
    '} else {',
    "  assert.equal(args[0], '--demo');",
    "  const csv = 'time_s,cold_pressure_pa,heated_pressure_pa\\n' + Array.from({length:800}, (_,i) => i / 16000 + ',0.01,0.02').join('\\n');",
    '  setTimeout(() => {',
    "    writeFileSync(args[5] + '.csv', csv);",
    "    console.error('support=None; tension_cold_N=10; tension_heated_N=10; heated_layer_stresses_Pa=None');",
    "    console.error('T_layers_K=[301, 302]; EA_cold_N=150000; EA_heated_N=149000; electrical_J=1; stored_heat_J=1; thermal_residual_J=0');",
    '  }, 150);',
    '}',
  ].join('\n');
  await writeFile(path, source, {mode:0o700});
  t.after(() => rm(dir, {recursive:true, force:true}));
  return {path, receipt};
}

test('system scene admission retains authored inputs and rejects external or unsupported models', () => {
  const admitted = readSystemScene(JSON.stringify(scene));
  assert.deepEqual(admitted.scene, scene);
  assert.ok(admitted.summary);
  assert.match(SYSTEM_BUILD, /fs-cli/);
  const reject = value => assert.throws(() => readSystemScene(JSON.stringify(value)));
  reject({...scene, schema:'frankensim.observatory/v1'});
  reject({...scene, checkpoint:'/tmp/browser-chosen-output'});
  reject({...scene, materials:{steel:{pack:'/tmp/browser-chosen-pack'}}});
  reject({...scene, elements:{body:{...scene.elements.body, material:'steel'}}});
  reject({...scene, elements:{body:{...scene.elements.body, solid:{pack:'../private.pack'}}}});
  reject({...scene, elements:{body:{kind:'rigid_network', bodies:[]}}});
  reject({...scene, elements:{body:{kind:'rotary_spring'}}});
  reject({...scene, elements:{body:{kind:'transformer'}}});
});

test('scene bounds reject invalid clocks, oversized shape and excessive retained samples before launch', () => {
  for (const key of ['duration_s', 'step_s', 'sample_every_s']) {
    for (const value of [0, -1, null, '0.1'])
      assert.throws(() => readSystemScene(JSON.stringify({...scene, [key]:value})), key + '=' + value);
  }
  assert.throws(() => readSystemScene(JSON.stringify({...scene, step_s:scene.duration_s / (SYSTEM_LIMITS.steps + 2)})));
  assert.throws(() => readSystemScene(JSON.stringify({...scene, sample_every_s:scene.duration_s / (SYSTEM_LIMITS.samples + 2)})));
  assert.throws(() => readSystemScene(JSON.stringify({...scene,
    elements:Object.fromEntries(Array.from({length:SYSTEM_LIMITS.elements + 1}, (_,i) => ['body' + i, scene.elements.body])),
  })));
  assert.throws(() => readSystemScene(JSON.stringify({...scene,
    connections:Array.from({length:SYSTEM_LIMITS.connections + 1}, () => scene.connections[0]),
  })));
  assert.throws(() => readSystemScene(' '.repeat(SYSTEM_LIMITS.bytes + 1)));
  assert.throws(() => readSystemScene(JSON.stringify({...scene, duration_s:1000, step_s:1, sample_every_s:1,
    elements:Object.fromEntries(Array.from({length:32}, (_,i) => ['body' + i, scene.elements.body])),
  })), 'The sample-by-channel budget must bound native memory before stdout exists.');
});

test('native report admission preserves exact recorded times and refuses another schema', () => {
  assert.deepEqual(readSystemReport(output), report);
  assert.throws(() => readSystemReport(JSON.stringify({...report, schema:'frankensim.cli.result.v1'})));
  assert.throws(() => readSystemReport('not JSON'));
});

test('system examples open as authored without a CLI and stay inside the local limits', async t => {
  const app = await start(t);
  const route = app.url + '/api/system/examples/';
  const source = await readFile(new URL('../../../examples/system/phase_change_store.json', import.meta.url), 'utf8');
  assert.equal(readSystemScene(source).summary.duration_s, 24);
  const response = await fetch(route + 'phase_change_store');
  assert.equal(response.status, 200);
  assert.equal((await response.json()).source, source);
  for (const other of ['README.md', 'spun_puck', 'steel316_heated_bar', 'phase_change_store.json'])
    assert.equal((await fetch(route + other)).status, 404);
  const speed = JSON.parse(await readFile(new URL('../../../examples/system/closed_loop_speed.json', import.meta.url)));
  assert.equal(readSystemScene(JSON.stringify(speed)).summary.step_s, 0.5);
  speed.elements.control.sample_period_s = 0.00001;
  assert.throws(() => readSystemScene(JSON.stringify(speed)), /planned-step budget/);
});


const sceneV1 = {
  schema:'frankensim.system.v1', units:{system:'SI'},
  duration:'100 ms', step:{value:10,unit:'ms'}, sample_every:'0.05 s',
  elements:[{id:'body',kind:'heat_capacity',capacity:'50 J/K',temperature:'293.15 K'},
    {id:'heater',kind:'heater',power:'30 W'}],
  connections:scene.connections,
};

const executable = process.platform === 'win32' ? 'frankensim.exe' : 'frankensim';
const nativeCli = process.env.OBSERVATORY_CLI || ['release','debug'].map(profile =>
  fileURLToPath(new URL('../../../target/' + profile + '/' + executable, import.meta.url))).find(existsSync);

test('G0 system gallery runs tracked inputs through the real CLI and preserves channel data',
  {skip:!nativeCli && 'Set OBSERVATORY_CLI to run the native system examples'}, async t => {
    const app = await start(t, {cli:nativeCli});
    assert.equal(app.status.system_ready, true);
    for (const id of Object.keys(SYSTEM_EXAMPLES)) await t.test(id, async () => {
      const {source} = await (await fetch(app.url + '/api/system/examples/' + id)).json();
      assert.equal(source, await readFile(new URL('../../../examples/system/' + id + '.json', import.meta.url), 'utf8'));
      const {scene,summary} = readSystemScene(source);
      const response = await app.run(source);
      const {report,error} = await response.json();
      assert.equal(response.status, 200, error);
      const {samples,totals} = readSystemReport(report, scene);
      assert.equal(samples[0].time_s, 0);
      assert.ok(Math.abs(samples.at(-1).time_s - summary.duration_s) < 1e-9);
      assert.ok(Math.abs(totals.energy_residual_j) < 1e-9);
      const snapshot = await readImport([new File([report], id + '.json')], {
        chooseChannels: channels => channels.filter(c => !c.issue && c.start_s === 0).slice(0,12).map(c => c.name),
      });
      assert.deepEqual(snapshot.traces.time_s, samples.map(s => s.time_s));
      for (const {label,values} of snapshot.traces.series)
        assert.deepEqual(values, samples.map(s => s.values[label]));

      // Independent G1 anchors. Use energy, not temperature, through the melt plateau.
      const unit = label => snapshot.traces.series.find(s => s.label === label)?.unit;
      if (id === 'phase_change_store' || id === 'phase_change_conduction') {
        assert.equal(unit('store.liquid_mass_fraction'), '1');
        assert.equal(unit('store.specific_enthalpy_j_kg'), 'J/kg');
        assert.equal(unit('store.bulk_density_kg_m3'), 'kg/m³');
        for (const {time_s,values:v} of samples) {
          const h = id === 'phase_change_store' ? 10000 * time_s : 2000 * (400 - v['hot.temperature_k']);
          assert.ok(Math.abs(v['store.specific_enthalpy_j_kg'] - h) < 1e-6);
          const fraction = Math.max(0, Math.min(1, (h - 20000) / 200000));
          assert.ok(Math.abs(v['store.liquid_mass_fraction'] - fraction) < 1e-10);
          if (fraction > 0 && fraction < 1) assert.equal(v['store.temperature_k'], 300);
        }
      } else if (id === 'radiative_exchange') {
        for (const {values:v} of samples.slice(1)) {
          const loss = 1000 * (600 - v['hot.temperature_k']);
          assert.ok(loss > 0 && Math.abs(loss - 2000 * (v['cold.temperature_k'] - 300)) < 1e-7);
        }
      } else if (id === 'closed_loop_speed') {
        assert.equal(unit('control.held_torque_nm'), 'N·m');
        assert.equal(samples[1].values['rotor.angular_velocity_rad_s'], (3 - 0.25) * 0.125);
        assert.equal(samples.at(-1).values['control.sample_count'], 120);
        assert.ok(samples.at(-1).values['rotor.angular_velocity_rad_s'] < 0);
      } else if (id === 'nonlinear_rlc') {
        assert.equal(samples[0].values['capacitor.voltage_v'], 4.4);
        assert.equal(samples[0].values['coil.current_a'], -0.8);
      }
    });
  });
const reportV1 = {...report, schema:'frankensim.system.result.v1',
  scene_schema:sceneV1.schema, scene_digest:'a'.repeat(64), element_ids:['body','heater']};

test('v1 retains authored quantities and budgets both supported element representations in SI', () => {
  const byId = Object.fromEntries(sceneV1.elements.map(e => [e.id, e]));
  for (const elements of [sceneV1.elements, byId]) {
    const authored = {...sceneV1, elements};
    const result = readSystemScene(JSON.stringify(authored));
    assert.deepEqual(result.scene, authored);
    assert.deepEqual(result.summary, readSystemScene(JSON.stringify(scene)).summary);
  }
  for (const [duration, seconds] of [['1 min',60], ['1 h',3600], ['1e6 us',1], ['1e6 µs',1], ['1e9 ns',1]]) {
    const clock = readSystemScene(JSON.stringify({...sceneV1, duration, step:duration, sample_every:duration}));
    assert.equal(clock.summary.duration_s, seconds);
  }
  for (const unit of ['K', '', 'm/s']) {
    assert.throws(() => readSystemScene(JSON.stringify({...sceneV1, step:{value:1, unit}})));
  }
  for (const step of [0.01, '0.01', '-1 ms', '1e999 s', '1e-9 ms']) {
    assert.throws(() => readSystemScene(JSON.stringify({...sceneV1, step})));
  }
  assert.throws(() => readSystemScene(JSON.stringify({...sceneV1, sample_every:'0.0001 ms'})));
  for (const catalog of [{packs:['example.fsmcdpk']}, {stores:['catalog.db']}]) {
    assert.throws(() => readSystemScene(JSON.stringify({...sceneV1, card_catalog:catalog})));
  }
  assert.throws(() => readSystemScene(JSON.stringify({...sceneV1, elements:[sceneV1.elements[0], sceneV1.elements[0]]})));
  assert.throws(() => readSystemScene(JSON.stringify({...sceneV1, elements:{wheel:sceneV1.elements[0]}})));
  const duplicate = JSON.stringify(sceneV1).replace('"power":', '"power":"10 W","power":');
  assert.throws(() => readSystemScene(duplicate), /Repeated JSON member/);
  const escaped = JSON.stringify(sceneV1).replace('"power":', '"po\\u0077er":"10 W","power":');
  assert.throws(() => readSystemScene(escaped), /Repeated JSON member/);
});

test('v1 report identity and native channels survive admission and import', async () => {
  const original = JSON.stringify(reportV1);
  assert.deepEqual(readSystemReport(original,sceneV1), reportV1);
  assert.throws(() => readSystemReport(original,scene));
  assert.throws(() => readSystemReport(output,sceneV1));
  for (const wrong of [{scene_digest:'unknown'}, {scene_schema:scene.schema}, {element_ids:[]}, {element_ids:['','heater']}, {element_ids:['body','body']}, {element_ids:['body','other']}]) {
    assert.throws(() => readSystemReport(JSON.stringify({...reportV1,...wrong}),sceneV1));
  }
  const file = {name:'v1-report.json',size:new TextEncoder().encode(original).length,text:async () => original};
  let retained;
  const snapshot = await readImport([file], {chooseChannels:rows => rows.map(r => r.name), onSystemReport:text => {retained=text;}});
  assert.equal(retained, original);
  assert.deepEqual(snapshot.traces.time_s, [0,0.05,0.1]);
  assert.deepEqual(snapshot.traces.series.map(s => [s.label,s.unit,s.values]),
    [['body.temperature_k','K',[293.15,293.18,293.21]], ['heater.energy_in_j','J',[0,1.5,3]]]);
});

test('v1 native transport retains the exact submitted scene and report bytes', nativeOnly, async t => {
  const nativeOutput = JSON.stringify(reportV1, null, 2) + '\n';
  const child = await fixture(t, '  process.stdout.write(' + JSON.stringify(nativeOutput) + ');');
  const app = await start(t, {cli:child.path});
  const source = '\n' + JSON.stringify(sceneV1,null,2) + '\n';
  const response = await app.run(source);
  assert.equal(response.status, 200, await response.clone().text());
  assert.deepEqual(await response.json(), {report:nativeOutput});
  assert.equal(JSON.parse(await readFile(child.receipt,'utf8')).source, source);
});

test('system endpoint requires local authorization and reports a missing binary without launching', async t => {
  const app = await start(t);
  assert.equal(app.status.system_ready, false);
  assert.equal(app.status.system_build, SYSTEM_BUILD);
  assert.equal((await app.run(undefined, {headers:{'x-observatory-token':''}})).status, 403);
  assert.equal((await app.run(undefined, {headers:{Origin:'https://example.com'}})).status, 403);
  assert.equal((await app.run(undefined, {headers:{'Content-Type':'text/plain'}})).status, 415);
  const missing = await app.run();
  assert.equal(missing.status, 503);
  assert.match((await missing.json()).error, /fs-cli|frankensim/i);
  assert.equal((await app.statusNow()).busy, false);
});

test('system launch uses fixed arguments, a private canonical scene and exact stdout (transport fixture)', nativeOnly, async t => {
  const child = await fixture(t, `
    for(let i=0;i<64;i++) writeFileSync('temporary-output-'+i, 'synthetic transport data');
    process.stdout.write(output);
  `);
  const app = await start(t, {cli:child.path});
  assert.equal(app.status.system_ready, true);
  assert.equal(app.status.ready, false);
  // The first duplicate would attempt an external pack if a different parser won.
  // Only the already-validated parsed object may reach the native executable.
  const duplicated = JSON.stringify(scene).replace('"elements":',
    '"materials":{"steel":{"pack":"/private/card.fsmcdpk"}},"materials":{},"elements":');
  const response = await app.run(duplicated);
  assert.equal(response.status, 200, await response.clone().text());
  const returned = await response.json();
  assert.deepEqual(returned, {report:output});
  await t.test('successful native stdout imports all compatible channels with exact values and SI units', async () => {
    const file = {name:'native-system.json', size:Buffer.byteLength(returned.report),
      text:async () => returned.report};
    const snapshot = await readImport([file], {chooseChannels:channels => {
      assert.deepEqual(channels, [
        {name:'body.temperature_k', unit:'K', start_s:0, end_s:0.1, sample_count:3, issue:null},
        {name:'heater.energy_in_j', unit:'J', start_s:0, end_s:0.1, sample_count:3, issue:null},
      ]);
      return channels.map(channel => channel.name);
    }});
    assert.deepEqual(snapshot.traces.time_s, report.samples.map(sample => sample.time_s));
    assert.deepEqual(snapshot.traces.series, [
      {id:'s0', label:'body.temperature_k', unit:'K', values:[293.15, 293.18, 293.21]},
      {id:'s1', label:'heater.energy_in_j', unit:'J', values:[0, 1.5, 3]},
    ]);
    assert.ok(snapshot.source.notes.includes(report.no_claim));
  });
  const received = JSON.parse(await readFile(child.receipt, 'utf8'));
  assert.deepEqual(received.args.slice(0, 2), ['--json', 'system']);
  assert.equal(received.args.length, 3);
  assert.ok(isAbsolute(received.args[2]));
  assert.deepEqual(JSON.parse(received.source), {...scene, materials:{}});
  assert.equal((received.source.match(/"materials":/g) || []).length, 1);
  assert.doesNotMatch(received.source, /private\/card/);
  await assert.rejects(access(dirname(received.args[2])), {code:'ENOENT'});
  assert.equal((await app.statusNow()).busy, false);
  const followUp = await app.run();
  assert.equal(followUp.status, 200, await followUp.clone().text());
  assert.deepEqual(await followUp.json(), {report:output});
});

test('invalid and oversized scene requests never start the configured executable', nativeOnly, async t => {
  const child = await fixture(t, '  process.stdout.write(output);');
  const app = await start(t, {cli:child.path});
  const unsupported = await app.run(JSON.stringify({...scene, elements:{body:{kind:'gas_cavity'}}}));
  assert.equal(unsupported.status, 400);
  const oversize = await app.run(' '.repeat(SYSTEM_LIMITS.bytes + 1));
  assert.ok([400, 413].includes(oversize.status));
  assert.match((await oversize.json()).error, /size|large|limit|byte|MiB|exceed/i);
  const pathRequest = await app.post('/api/system/run', {path:'/tmp/scene.json', cli:process.execPath});
  assert.equal(pathRequest.status, 400);
  await assert.rejects(readFile(child.receipt), error => error.code === 'ENOENT');
  assert.equal((await app.statusNow()).busy, false);
});

test('heater and system routes share one active child in both directions', nativeOnly, async t => {
  const child = await fixture(t, '  setTimeout(() => process.stdout.write(output), 150);');
  const app = await start(t, {cli:child.path, engine:child.path});
  const systemRun = app.run();
  await until(async () => (await app.statusNow()).busy, 'System job was never admitted.');
  assert.equal((await app.post('/api/run', heaterInputs)).status, 409);
  assert.equal((await systemRun).status, 200);
  await until(async () => !(await app.statusNow()).busy, 'Completed system job held the busy slot.');
  const heaterRun = app.post('/api/run', heaterInputs);
  await until(async () => (await app.statusNow()).busy, 'Heater job was never admitted.');
  assert.equal((await app.run()).status, 409);
  const response = await heaterRun;
  assert.equal(response.status, 200);
  assert.equal((await response.json()).snapshot.metrics.hot_tension_n, 10);
});

test('native refusals, wrong output schema and excessive output return errors without a partial report', nativeOnly, async t => {
  const cases = [
    ['structured refusal',
      '  console.error(JSON.stringify({schema:"frankensim.system.diagnostic.v0",code:"system-admission",message:"Incompatible power ports"})); process.exitCode = 5;',
      /system-admission|Incompatible power ports/],
    ['wrong schema', '  process.stdout.write(JSON.stringify({schema:"frankensim.cli.result.v1"}));', /schema|system.*result/i],
    ['output limit', '  process.stdout.write("x".repeat(8 * 1024 * 1024 + 1));', /output|8 MiB|exceed|large/i],
  ];
  for (const [name, body, errorPattern] of cases) {
    await t.test(name, async t => {
      const child = await fixture(t, body);
      const app = await start(t, {cli:child.path});
      const response = await app.run();
      assert.equal(response.status, 400);
      const result = await response.json();
      assert.match(result.error, errorPattern);
      assert.equal(Object.hasOwn(result, 'report'), false);
      await until(async () => !(await app.statusNow()).busy, name + ' held the busy slot.');
    });
  }
});

test('execution timeout releases the shared job slot', nativeOnly, async t => {
  const child = await fixture(t, '  setInterval(() => {}, 1000);');
  const app = await start(t, {cli:child.path, deadline:50});
  const response = await app.run();
  assert.equal(response.status, 400);
  assert.match((await response.json()).error, /budget|timeout|time limit/i);
  await until(async () => !(await app.statusNow()).busy, 'Timed-out child held the busy slot.');
});

test('browser cancellation terminates the child and releases the shared job slot', nativeOnly, async t => {
  const child = await fixture(t, '  setInterval(() => {}, 1000);');
  const app = await start(t, {cli:child.path, deadline:5000});
  const controller = new AbortController();
  const pending = app.run(undefined, {signal:controller.signal});
  // Observe the child itself before aborting; admission alone can precede spawn.
  let received;
  await until(async () => {
    try { received = JSON.parse(await readFile(child.receipt, 'utf8')); return true; }
    catch (error) { if (error.code !== 'ENOENT') throw error; return false; }
  }, 'System child did not start.');
  controller.abort();
  await assert.rejects(pending, error => error.name === 'AbortError');
  await until(async () => !(await app.statusNow()).busy, 'Cancelled child held the busy slot.');
  assert.throws(() => process.kill(received.pid, 0), error => error.code === 'ESRCH');
});
