import {test} from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp, readFile, writeFile, rm, access} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {isAbsolute, join, dirname} from 'node:path';
import {existsSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {createObservatory} from '../server.mjs';
import {readImport} from '../import-files.mjs';
import {SYSTEM_BUILD, SYSTEM_EXAMPLES, SYSTEM_LIMITS, readSystemScene, readSystemReport, readWallStudy, wallStudyPlan, wallTrial, wallExtremes, wallReplayDifferences, sourcePoint, magnetBranches, slidingPoint, setSlidingPoint, sampleCoreLoss, setSamplePower, couponRequest, couponProperties, setCouponProperties, sectionConductivity, setSectionConductivity, systemInputs, changeSystemInput} from '../system-scene.mjs';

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
  for(const kind of ['rigid_network','viscoelastic_network'])
    reject({...scene, elements:{mount:{kind, bodies:[{solid:{pack:'../external.pack'}}], connectors:[]}}});
  reject({...scene, elements:{body:{kind:'rotary_spring'}}});
  reject({...scene, elements:{body:{kind:'transformer'}}});
});

test('bundled system inputs are complete and restricted to their physical role', async () => {
  const example = id => readFile(new URL('../../../examples/system/'+id+'.json',import.meta.url),'utf8');
  const gas = await example('n2_stream_exchange');
  assert.deepEqual(readSystemScene(gas).packs, ['n2/species.pack','n2/nasa9.pack','n2/transport.fsmcdpk']);
  assert.throws(() => readSystemScene(gas.replace('n2/species.pack','n2/nasa9.pack')), /nitrogen/);
  const steel = await example('steel_flywheel');
  assert.deepEqual(systemInputs(steel).map(f=>f.unit), ['m','m']);
  assert.throws(() => readSystemScene(steel.replace('steel1018/', '../steel1018/')), /bundled/);
  const wall = await example('two_blocks_atkins');
  assert.throws(() => readSystemScene(wall.replace('atkins1964/', '../'), {draft:true}), /bundled/);
  assert.throws(() => readSystemScene(wall.replace('[4, 2, 2]', '[64, 64, 64]'), {draft:true}), /grid/);
  const wire = await example('nickel_wire_heater');
  assert.throws(() => readSystemScene(wire.replace('nickel200/', '/nickel200/'), {draft:true}), /bundled/);
  assert.throws(() => readSystemScene(wire.replace('"material": "nickel200"', '"material": "other"'), {draft:true}), /declared/);
  const gears = await example('synchronous_drive_gears');
  const draft = readSystemScene(gears,{draft:true});
  assert.ok(draft.startup);
  assert.equal(draft.scene.duration,'3 s');
  assert.equal(draft.recording,gears.replace('"3 s"','"100 ms"'));
  assert.equal(readSystemScene(draft.recording).summary.duration_s,.1);
  assert.throws(() => readSystemScene(gears), /2,000 synchronous/);
  assert.throws(() => readSystemScene(draft.recording.replace('../assemblies/', '../../assemblies/')), /pack/);
  assert.throws(() => readSystemScene(draft.recording.replace('"gear_pair"', '"trace_contact"')), /pack/);
  const pulses = await example('electric_fingertip');
  const current = systemInputs(pulses).filter(f=>f.label.startsWith('film.field · current'));
  assert.equal(current.length,8);
  assert.equal(current[4].label,'film.field · current [5] at 100 ms');
  assert.equal(current[4].unit,'mA');
  assert.equal(pulses.slice(0,current[4].start)+'-4'+pulses.slice(current[4].end),pulses.replace('"-5 mA"','"-4 mA"'));
  const pressure = systemInputs(await example('controlled_hydraulics')).filter(f=>f.unit==='Pa');
  assert.ok(pressure.some(f=>f.label.endsWith('pressure_pa [2] at 0.9 s') && +f.token===50000));
  const inductors = systemInputs(await example('transformer_coupled_loops')).filter(f=>f.unit==='H');
  assert.deepEqual(inductors.map(f=>f.token),['2','3']);
  const motor = systemInputs(await example('motor_drive_buck'));
  assert.equal(motor.find(f=>f.label==='d.motor · rotor_inertia_kg_m2').token,'0.4');
});

test('fingertip current multiplier scales both polarities and keeps hold times and units',async()=>{
  for (const id of ['electric_fingertip','dielectric_fingertip']) {
    const source = await readFile(new URL('../../../examples/system/'+id+'.json',import.meta.url),'utf8');
    const scale = systemInputs(source).find(f=>f.multiply);
    assert.equal(scale.targets.length,4);
    const result = changeSystemInput(source,scale,Math.SQRT1_2);
    assert.equal(result,source.replace(/-?(?:3\.75|5)(?= mA)/g,n=>String(Number(n)*Math.SQRT1_2)));
    assert.equal(readSystemScene(result).summary.duration_s,.2);
    assert.throws(()=>changeSystemInput(result,scale,2),/changed/);
    assert.throws(()=>changeSystemInput(source,scale,Number.MAX_VALUE),/smaller/);
  }
});

test('refrigerated pan air edits preserve the initial water state and the exact sibling pack path', async () => {
  const source = await readFile(new URL('../../../examples/system/refrigerated_pan.json',import.meta.url),'utf8');
  const pack = '../assemblies/packs/water-liquid-iapws-sr6-08.fsmcdpk';
  assert.deepEqual(readSystemScene(source).packs,[pack]);
  for (const invalid of ['../'+pack,pack.replace('water-liquid','other')])
    assert.throws(()=>readSystemScene(source.replace(pack,invalid)),/bundled/);
  const [all,one] = systemInputs(source);
  assert.equal(all.targets.length,3);
  const freezer = await readFile(new URL('../../../examples/system/freezer_pan.json',import.meta.url),'utf8');
  assert.deepEqual(readSystemScene(freezer).scene,{
    ...JSON.parse(changeSystemInput(source,all,255.35)),duration_s:1600,
  });
  const room = changeSystemInput(source,all,293);
  assert.equal(room,source.replaceAll('277.05','293'));
  assert.equal(JSON.parse(room).elements.pan.temperature_k,330.35);
  const split = changeSystemInput(source,one,293);
  assert.equal(split,source.replace('277.05','293'));
  assert.ok(!systemInputs(split).some(f=>f.targets));
  assert.throws(()=>changeSystemInput(split,all,290),/changed/);
});

test('circuit board edits preserve all other inputs and require bundled cards', async t => {
  const app = await start(t);
  const {source} = await (await fetch(app.url+'/api/system/examples/circuit_board')).json();
  assert.equal(source,await readFile(new URL('../../../examples/electrothermal/circuit_board.json',import.meta.url),'utf8'));
  const {packs} = readSystemScene(source);
  assert.equal(packs.length,4);
  for (const name of ['/tmp/local.fsmcdpk','../../outside',packs[1]+'/../local.fsmcdpk'])
    assert.throws(()=>readSystemScene(source.replace(packs[0],name)),/bundled/);
  assert.throws(()=>readSystemScene(source.replace('"pack":','"pack":"outside","pack":')),/Repeated/);
  const edited = changeSystemInput(source,systemInputs(source)[0],1.75);
  const board = text=>systemInputs(text).find(f=>f.unit==='planes');
  assert.throws(()=>changeSystemInput(edited,board(edited),3),/PC1/);
  const pc2 = changeSystemInput(edited,board(edited),4);
  const s = JSON.parse(pc2), part = s.parts.at(-1);
  assert.equal(s.current_a,1.75);
  assert.deepEqual(part.state.slice(1,4).map(a=>a.value),['4','264um','1.68mm']);
  assert.equal(part.layer.thickness_m,.00168);
  assert.equal(changeSystemInput(pc2,board(pc2),2),edited);
  const solder = text=>systemInputs(text).find(f=>f.label==='Solder alloy');
  const lead = changeSystemInput(pc2,solder(pc2),'sn63pb37');
  const check = readSystemScene(lead);
  assert.equal(check.scene.parts[1].name,'sn63pb37');
  assert.equal(check.scene.parts[1].state.at(-1).name,'source-alloy-sn63pb37');
  assert.ok(check.packs.includes('../assemblies/packs/solder-sn63pb37-array-2023.fsmcdpk'));
  assert.ok(!check.packs.includes(packs[1]));
  assert.equal(changeSystemInput(lead,solder(lead),'sac305'),pc2);
  assert.throws(()=>changeSystemInput(lead,solder(pc2),'sac305'),/changed/);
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
  // 10,002 samples fit eight scalar outputs, but cannot fit these ports or modes.
  const wide = element => readSystemScene(JSON.stringify({...scene, duration_s:100, step_s:0.01,
    sample_every_s:0.01, elements:{part:element}, connections:[]}));
  assert.throws(() => wide({kind:'gas_volume',carried:Array(16).fill(0)}), /recorded-value/);
  assert.throws(() => wide({kind:'resistance_matrix',matrix:Array(20).fill([])}), /recorded-value/);
  assert.throws(() => wide({kind:'kirchhoff_circuit',node_count:3,branches:Array(20).fill({})}), /recorded-value/);
  assert.throws(() => wide({kind:'thermal_timeline',cells:Array(10).fill({}),max_step_s:1}), /recorded-value/);
  assert.throws(() => wide({kind:'thermal_timeline',cells:[{}],max_step_s:1e-6}), /planned-step/);
  assert.throws(() => wide({kind:'port_hamiltonian',energy:Array(17).fill([]),ports:[{},{},{}]}), /recorded-value/);
  assert.throws(() => wide({kind:'motor_drive',program:{intervals:[{},{}],substeps:500}}), /work budget/);
  assert.throws(() => readSystemScene(JSON.stringify({...scene,duration_s:140,step_s:0.01,
    sample_every_s:0.01,elements:{cell:{kind:'battery'}}})), /recorded-value/);
  assert.throws(() => readSystemScene(JSON.stringify({...sceneV1, duration:'11 s',step:'1 ms',
    sample_every:'1 ms',elements:{engine:{kind:'engine_cylinder'}}})), /recorded-value/);
  assert.throws(() => wide({kind:'rigid_network', bodies:[{},{}], connectors:[]}), /recorded-value/);
  assert.throws(() => wide({kind:'viscoelastic_network', bodies:[{}],
    connectors:[{branches:Array(6).fill({})}]}), /recorded-value/);
  assert.throws(() => wide({kind:'dirac_junction', ports:Array.from({length:10}, (_,i) => 'p'+i)}), /recorded-value/);
  const attachments = {strike:{weights:[[1],[2],[3]]}};
  for (const basis of [{modes:Array(8).fill({})}, {network:{stiffness:Array(8).fill([])}}])
    assert.throws(() => wide({kind:'modal_structure', ...basis, attachments}), /recorded-value/);
  const roof = {kind:'runoff', shape:[8,8], cells:Array(64).fill([0,0,0,0])};
  assert.throws(() => wide({...roof, shape:[8,9]}), /one runoff cell/);
  assert.throws(() => wide({...roof, probes:Object.fromEntries(Array.from({length:7},(_,i)=>['p'+i,i]))}),
    /recorded-value/);
  assert.throws(() => readSystemScene(JSON.stringify({...scene, duration_s:900, step_s:0.01,
    sample_every_s:1, elements:{east:roof, west:roof}, connections:[]})), /grid work budget/);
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
  for (const other of ['README.md', 'unknown_example', 'steel316_heated_bar.json', 'phase_change_store.json'])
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

test('engine controls vary compression, spark and mixture without editing the heat input',async()=>{
  const source = await readFile(new URL('../../../examples/system/engine_methane_nox.json',import.meta.url),'utf8');
  const inputs = systemInputs(source);
  for (const [field,next,old,changed] of [
    ['compression_ratio',10,'"compression_ratio": 12','"compression_ratio": 10'],
    ['burn_start',-5,'-20 deg','-5 deg'],
    ['equivalence_ratio',.8,'0.68','0.8'],
    ['egr_mass_fraction',.03,'0.08','0.03'],
    ['pt_rh_temperature',350,'750 K','350 K'],
  ]) {
    const f = inputs.find(i=>i.label.endsWith(' · '+field));
    assert.ok(f,field);
    assert.equal(changeSystemInput(source,f,next),source.replace(old,changed));
  }
  const fuel = text=>systemInputs(text).find(i=>i.label.endsWith(' · fuel'));
  const gas = changeSystemInput(source,fuel(source),'natural_gas');
  const block = JSON.parse(gas).elements.cylinder.closed_cycle.emissions;
  assert.equal(block.fuel,'natural_gas');
  assert.equal(block.composition.methane,.935);
  assert.equal(Object.values(block.composition).reduce((s,x)=>s+x,0),1);
  assert.equal(changeSystemInput(gas,fuel(gas),'methane'),source);
  assert.equal(fuel(gas.replace('0.935','0.934').replace('0.035','0.036')),undefined);
});

test('physical inputs retain their exact ranges, including explicit units and repeated numbers', () => {
  const source = JSON.stringify(scene).replace('"body":', '"body\\"80":').replace('"power_w":30', '"power_w":-5.00e1');
  const inputs = systemInputs(source);
  assert.deepEqual(inputs.map(f => [f.label, f.unit, f.token]), [
    ['body"80 · capacity_j_k','J/K','50'], ['body"80 · temperature_k','K','293.15'], ['heater · power_w','W','-5.00e1'],
  ]);
  const {start,end} = inputs.at(-1);
  assert.equal(source.slice(0,start)+'22'+source.slice(end),source.replace('-5.00e1','22'));
  assert.throws(() => systemInputs(source.replace('"power_w":','"power_w":4,"power_w":')), /Repeated/);
  const v1 = JSON.stringify(sceneV1).replace('"30 W"', '{"value":50,"unit":"W"}');
  const fields = systemInputs(v1);
  assert.deepEqual(fields.map(f => f.unit), ['J/K','K','W']);
  for (const f of fields) assert.equal(v1.slice(f.start,f.end), f.token);
  const field = fields.at(-1);
  assert.equal(v1.slice(0,field.start)+'20'+v1.slice(field.end),v1.replace('"value":50','"value":20'));
});

test('recording is a bounded draft edit, never an execution default', async t => {
  const app = await start(t);
  const {source} = await (await fetch(app.url+'/api/system/examples/rlc_loop')).json();
  assert.equal(source, await readFile(new URL('../../../examples/system/rlc_loop.json', import.meta.url),'utf8'));
  assert.equal((await app.run(source)).status,400);
  assert.throws(() => readSystemScene(source), /sample_every_s/);
  const {scene:original,recording} = readSystemScene(source,{draft:true});
  assert.deepEqual(readSystemScene(recording).scene,{...original,sample_every_s:original.step_s});
  assert.equal(readSystemScene(recording,{draft:true}).recording,undefined);
  const {sample_every, ...bare} = sceneV1;
  const v1 = readSystemScene(JSON.stringify(bare),{draft:true});
  assert.deepEqual(readSystemScene(v1.recording).scene,{...bare,sample_every:bare.step});
  assert.throws(() => readSystemScene(JSON.stringify({...bare, sample_every:null}),{draft:true}),/sample_every/);
  assert.throws(() => readSystemScene(JSON.stringify({...bare, step:'1 us'}),{draft:true}),/sample budget/);
});

const executable = process.platform === 'win32' ? 'frankensim.exe' : 'frankensim';
const nativeCli = process.env.OBSERVATORY_CLI || ['release','debug'].map(profile =>
  fileURLToPath(new URL('../../../target/' + profile + '/' + executable, import.meta.url))).find(existsSync);

test('pipe waves keep the pressure grid, valve timing, warning and actual gas probe positions',
  {skip:!nativeCli && 'Set OBSERVATORY_CLI for pipe waves'}, async t => {
    const app=await start(t,{cli:nativeCli,results:process.env.OBSERVATORY_TEST_RESULTS});
    const get=async id=>(await (await fetch(app.url+'/api/system/examples/'+id)).json()).source;
    const run=async source=>{
      const response=await app.run(source);
      const {report,error}=await response.json();
      assert.equal(response.status,200,error);
      const r=readSystemReport(report,JSON.parse(source));
      let original;
      const view=await readImport([new File([report],'pipe.json')],{
        chooseChannels:rows=>rows.map(c=>c.name), onSystemReport:text=>{original=text;},
      });
      assert.equal(original,report);
      assert.deepEqual(view.traces.time_s,r.probes[0].samples.map(p=>p[0]));
      assert.equal(view.traces.series.length,3);
      for (const [i,series] of view.traces.series.entries()) {
        assert.equal(series.unit,'Pa');
        assert.equal(series.fieldPressure,true);
        assert.ok(series.label.includes(r.probes[i].actual_x_m+' m'));
        assert.deepEqual(series.values,r.probes[i].samples.map(p=>p[1]));
      }
      return JSON.parse(report);
    };
    const water=await get('water_hammer_pipe');
    const [valve]=systemInputs(water);
    assert.equal(valve.unit,'s');
    const fast=await run(water), slow=await run(changeSystemInput(water,valve,1.5));
    assert.ok(fast.peak_pressure_pa>fast.pressure_limit_pa && fast.cavitation_detected);
    assert.ok(slow.peak_pressure_pa<slow.pressure_limit_pa && !slow.cavitation_detected);
    const middle=await run(changeSystemInput(water,valve,1.35));
    assert.ok(middle.within_pressure_limit && middle.cavitation_detected);
    const shock=await get('gas_shock_tube');
    const gas=await run(shock);
    assert.equal(gas.phase,'gas');
    assert.equal(gas.probes[0].requested_x_m,0.25);
    assert.equal(gas.probes[0].actual_x_m,0.2525);
    assert.equal(gas.final_profile[50].pressure_pa,gas.probes[0].final_pressure_pa);
    assert.throws(()=>readSystemReport(JSON.stringify({...gas,final_profile:gas.final_profile.slice(1)}),
      JSON.parse(shock)),/final gas profile/);
    const changed=JSON.parse(changeSystemInput(shock,systemInputs(shock)[0],120000));
    assert.equal(changed.initial.left.pressure_pa,120000);
    assert.equal(changed.initial.right.pressure_pa,10000);
    const longer=JSON.parse(water);
    longer.duration_s=10;
    const sparse=await run(JSON.stringify(longer));
    assert.ok(sparse.probes[0].samples.length<sparse.steps);
    sparse.probes.forEach(p=>p.samples.pop());
    assert.throws(()=>readSystemReport(JSON.stringify(sparse)),/final solver time/);
    slow.within_pressure_limit=false;
    assert.throws(()=>readSystemReport(JSON.stringify(slow)),/pressure limit disagree/);
    assert.throws(()=>readSystemReport(JSON.stringify(gas),JSON.parse(water)),/does not match/);
    gas.probes[1].samples[2][0]+=1e-8;
    assert.throws(()=>readSystemReport(JSON.stringify(gas)),/sample times/);
    assert.throws(()=>readSystemScene(JSON.stringify({...JSON.parse(water),probes_m:[601]})),/probe position/);
  });

test('material lookup accepts catalog sources only and requires the session token', async t => {
  const app = await start(t);
  const route = '/api/materials', id = 'jinshan-n42-pristine-temperature';
  assert.equal((await app.post(route,{id},{headers:{'x-observatory-token':'wrong'}})).status,403);
  for (const bad of [{id:'../'+id},{id:'/tmp/unknown'},{id:'__proto__'},{id,cli:'elsewhere'},
    {id,observer:'reflectance'},{id,observer:'cycle'},{id,observer:'other',request:'{"schema":"frankensim.discovery.v1","target":"properties"}'},
    {id,observer:'creep',request:'{"schema":"frankensim.discovery.v1","target":"properties"}',height_mm:.2,area_mm2:1,duration_s:0},
    {id,observer:'creep',request:'{"schema":"frankensim.discovery.v1","target":"properties"}',height_mm:.2,area_mm2:'1',duration_s:100},
    {id,request:'{"target":"materials"}'},{id,request:'{"schema":"frankensim.discovery.v1","target":"files"}'}])
    assert.equal((await app.post(route,bad)).status,400);
  assert.equal((await app.post(route,{id})).status,503);
});

test('material lookup resolves source conditions and preserves the native distinction between missing and partial', {
  skip:!nativeCli && 'Set OBSERVATORY_CLI to run native material lookups',
}, async t => {
  const app = await start(t,{cli:nativeCli,results:process.env.OBSERVATORY_TEST_RESULTS});
  const route = '/api/materials', id = 'jinshan-n42-pristine-temperature';
  const {sources,examples} = await (await fetch(app.url+route)).json();
  const read = async input => {
    const res = await app.post(route,input);
    const data = await res.json();
    assert.equal(res.status,200,data.error);
    return JSON.parse(data.report);
  };
  const sheet = await read({id});
  assert.ok(sheet.properties.some(p=>p.source && p.uncertainty && p.conditions.includes('temperature')));
  for (const [key,request] of Object.entries(examples)) {
    assert.ok(sources.includes(key));
    const r = await read({id:key,request});
    assert.equal(r.candidates[0].status,'complete',key);
    if (key==='tungsten-fully-dense-nasa-snp-2024') {
      // Local slope of NASA SNP-HDBK-0008 p. 143, distinct from p. 156 mean CTE.
      const length = x => 1+(-.14+.4869*x-.03056*x*x+.02234*x*x*x)/100;
      const q = JSON.parse(request);
      for (const t of [300,500]) {
        q.domain.axes.find(a=>a.name==='temperature').value = t+'K';
        const row = t===300 ? r : await read({id:key,request:JSON.stringify(q)});
        const expansion = row.candidates[0].properties.find(p=>p.name==='linear-thermal-expansion-coefficient');
        const slope = (length((t+.1)/1000)-length((t-.1)/1000))/(.2*length(t/1000));
        assert.ok(Math.abs(expansion.lower_si-slope)<1e-13);
      }
    }
    if (key.includes('-creep-') && key.startsWith('solder-') && sheet.observers?.includes('creep')) {
      const args = {id:key,request,observer:'creep',height_mm:.2,area_mm2:1,duration_s:100};
      const hold = await read(args);
      assert.equal(hold.pack_hash,r.candidates[0].hash);
      assert.equal(hold.rate_per_s,r.candidates[0].properties[0].lower_si);
      assert.ok(Math.abs(hold.displacement_m-.0002*100*hold.rate_per_s)<1e-18);
      const larger = await read({...args,area_mm2:2});
      assert.equal(larger.displacement_m,hold.displacement_m);
      assert.equal(larger.dissipation_j,2*hold.dissipation_j);
      assert.equal(larger.receipt,hold.receipt);
      assert.notEqual(larger.history,hold.history);
    }
    if (key.endsWith('-template-stripped-mcpeak-2015')) {
      const values = new Map(r.candidates[0].properties.map(p=>[p.name,p.lower_si]));
      assert.equal(values.size,18);
      assert.equal(values.get('optical_k_530nm'),key.startsWith('gold-') ? 2.294990195 : 3.433188197);
      const aged = JSON.parse(request);
      aged.domain.axes.find(a=>a.name==='source-fresh-surface').value = '0';
      const refused = await read({id:key,request:JSON.stringify(aged)});
      assert.equal(refused.candidates[0].status,'unavailable');
      if (sheet.observers?.includes('reflectance')) {
        const spectrum = await read({id:key,request,observer:'reflectance'});
        assert.equal(spectrum.pack_hash,r.candidates[0].hash);
        assert.equal(spectrum.samples.length,9);
        for (const {wavelength_nm:wave,n,k,reflectance} of spectrum.samples) {
          assert.equal(n,values.get('optical_eta_'+wave+'nm'));
          assert.equal(k,values.get('optical_k_'+wave+'nm'));
          assert.ok(Math.abs(reflectance[0]-((n-1)**2+k*k)/((n+1)**2+k*k))<1e-12);
          assert.equal(reflectance.at(-1),1);
        }
      }
    }
  }
  const q = JSON.parse(examples[id]);
  const resolve = async () => (await read({id,request:JSON.stringify(q)})).candidates[0];
  const temperature = q.domain.axes.find(a=>a.name==='temperature');
  temperature.value = '120degC';
  assert.equal((await resolve()).properties.find(p=>p.name==='remanent_flux_density').lower_si,1.118);
  temperature.value = '150degC';
  assert.equal((await resolve()).status,'unavailable');
  temperature.value = '25degC';
  q.properties.push({name:'density',kind:'dimensional',unit:'kg/m3'});
  assert.equal((await resolve()).status,'partial');
});

test('ordered interface queries preserve both surfaces, load and test history',
  {skip:!nativeCli && 'Set OBSERVATORY_CLI for interface discovery'}, async t => {
    const app = await start(t,{cli:nativeCli,results:process.env.OBSERVATORY_TEST_RESULTS});
    const route = '/api/materials';
    const {examples} = await (await fetch(app.url+route)).json();
    const {source:draft} = await (await fetch(app.url+'/api/system/examples/sliding_work')).json();
    for (const [finish,mu] of [['dry',.186],['gl5-oil',.06433333333333334]]) {
      const id = 'kowalski-2025-engjl250-gbz12-bronze-'+finish+'-interface';
      const q = JSON.parse(examples[id]);
      const read = async request => {
        const response = await app.post(route,{id,request:JSON.stringify(request)});
        const {report,source,error} = await response.json();
        assert.equal(response.status,200,error);
        return {source,report:JSON.parse(report)};
      };
      const {source,report} = await read(q);
      const [pair] = report.candidates;
      assert.equal(pair.kind,'interface');
      assert.equal(pair.status,'complete');
      assert.equal(pair.properties[0].lower_si,mu);
      assert.equal(pair.hash,source.pack_hash);
      const point = slidingPoint(report,q,source);
      assert.deepEqual([point.load,point.speed,point.mu],[120,.5,mu]);
      const generated = sourcePoint(source,source.properties[0]);
      assert.deepEqual(generated.target,q.target);
      const resolved = slidingPoint((await read(generated)).report,generated,source);
      assert.deepEqual([resolved.load,resolved.speed,resolved.mu,resolved.claim],[120,.5,mu,point.claim]);
      assert.equal(slidingPoint(report,q,{...source,pack_hash:'other'}),null);
      const scene = setSlidingPoint(draft,point);
      if (finish==='dry') assert.equal(scene,draft);
      const {report:raw,error} = await (await app.run(scene)).json();
      assert.ok(raw,error);
      const run = JSON.parse(raw);
      const power = 120*.5*mu;
      for (const {time_s:t,values:v} of run.samples) {
        assert.ok(Math.abs(v['slide.work_j']-power*t)<1e-10);
        assert.ok(Math.abs(v['receiver.temperature_k']-293.15-power*t/20)<1e-10);
        if (t>0) assert.ok(Math.abs(v['slide.heat_w']-power)<1e-10);
      }
      assert.ok(run.samples.length>1 && Math.abs(run.totals.energy_residual_j)<1e-10);
      const {surface_a,surface_b} = q.target;
      assert.deepEqual((await read({...q,target:{surface_a:surface_b,surface_b:surface_a}})).report.candidates,[]);
      for (const target of [{surface_a},{surface_a,surface_b,pack:id},
        {surface_a,surface_b:{...surface_b,revision:-1}},{surface_a,surface_b:{...surface_b,phase:''}}])
        assert.equal((await app.post(route,{id,request:JSON.stringify({...q,target})})).status,400);
      assert.equal((await app.post(route,{id,request:examples[id],observer:'reflectance'})).status,400);
      q.domain.axes.find(a=>a.name==='normal_force').value='121 N';
      const {report:unavailable} = await read(q);
      const [gap] = unavailable.candidates;
      assert.equal(gap.status,'unavailable');
      assert.equal(slidingPoint(unavailable,q,source),null);
      assert.equal(gap.properties[0].status,'gap');
      assert.ok(gap.properties[0].lower_si==null);
    }
  });

test('source points round-trip through native discovery without a handwritten request',
  {skip:!nativeCli && 'Set OBSERVATORY_CLI for source point discovery'}, async t => {
    const app = await start(t,{cli:nativeCli,results:process.env.OBSERVATORY_TEST_RESULTS});
    const read = async (id,q) => {
      const res = await app.post('/api/materials',{id,request:JSON.stringify(q)});
      const data = await res.json();
      assert.equal(res.status,200,data.error);
      return JSON.parse(data.report);
    };
    const id = 'aluminum-1100-nist-cryogenic';
    const al = await read(id);
    const q = sourcePoint(al,al.properties.find(p=>p.conditions.includes('temperature = 77')));
    assert.equal(q.properties[0].kind,'thermal-conductivity');
    assert.deepEqual(q.domain.axes[0],{name:'temperature',kind:'absolute-temperature',value:'77 K'});
    const r = await read(id,q);
    assert.equal(sectionConductivity(r,q,al).value,290.174350838512);
    const adhesive = 'loctite-aa-h4500-thermtest-23c', card = await read(adhesive);
    const k = card.properties.find(p=>p.property==='thermal-conductivity');
    const pair = couponRequest(card,k);
    const point = couponProperties(await read(adhesive,pair),pair,card);
    assert.deepEqual([point.kelvin,point.conductivity,point.capacity],[296.15,.2,1717000]);
    assert.equal(couponRequest({...card,properties:[k]},k),null);
    q.domain.axes[0].value = '100 K';
    assert.equal((await read(id,q)).candidates[0].status,'unavailable');
    const m19 = 'nasa-tn-d-8184-m19-material-deck', sheet = await read(m19);
    const curve = sheet.properties.find(p=>p.curve);
    const request = sourcePoint(sheet,curve,9);
    assert.equal(request.domain.axes[0].kind,'legacy');
    assert.equal(sourcePoint(sheet,curve,14),null);
    assert.equal((await read(m19,request)).candidates[0].properties[0].lower_si,curve.curve.points_si[9][1]);
    const magnet = 'ferrite-y30-kim-baek-2026-bh', y30 = await read(magnet);
    for (const [kelvin,flux] of [[293.15,.259],[233.15,.300]]) {
      const row = y30.properties.find(p=>p.conditions.includes('temperature = '+kelvin));
      const j = row.curve.points_si.findIndex(([h])=>h===-100000);
      const fieldPoint = sourcePoint(y30,row,j);
      assert.equal((await read(magnet,fieldPoint)).candidates[0].properties[0].lower_si,flux);
      fieldPoint.domain.axes[0].value = '-155000 A/m';
      assert.equal((await read(magnet,fieldPoint)).candidates[0].status,'unavailable');
    }
    const n42 = 'jinshan-n42-pristine-temperature-curves', sample = await read(n42);
    const at80 = sample.properties.filter(p=>p.conditions.includes('temperature = 353.15'));
    const polarization = at80.find(p=>p.property==='demagnetization-polarization');
    const flux = at80.find(p=>p.property==='derived-demagnetization-flux-density');
    assert.deepEqual(magnetBranches(sample,polarization),[]);
    const branches = magnetBranches(sample,flux);
    assert.deepEqual(branches.map(({kelvin,peak})=>[kelvin,peak.h,peak.kj]),[
      [298.15,-500000,317],[353.15,-450000,268.65],[393.15,-380000,233.32],
    ]);
    const {row,peak} = branches.at(-1);
    const answer = await read(n42,sourcePoint(sample,row,peak.index));
    assert.equal(answer.candidates[0].properties[0].lower_si,.614);
    assert.deepEqual(at80.map(p=>p.property).sort(),['demagnetization-polarization','derived-demagnetization-flux-density']);
    for (const row of at80) {
      const j = row.curve.points_si.findIndex(([h])=>h===-350000);
      const accepted = (await read(n42,sourcePoint(sample,row,j))).candidates[0];
      assert.equal(accepted.properties[0].lower_si,row.property==='demagnetization-polarization' ? 1.167 : .727);
    }
    const eps = 'eps-nist-srm1453-2013', foam = await read(eps);
    const first = sourcePoint(foam,foam.properties[0]);
    const result = await read(eps,first);
    assert.equal(result.candidates[0].status,'complete');
    assert.ok(sectionConductivity(result,first,foam).value>0.03);
    const board = 'fermacell-firepanel-a1-125', panel = await read(board);
    const query = sourcePoint(panel,panel.properties.find(p=>p.property==='density'));
    assert.equal(query.target,'materials');
    const density = (await read(board,query)).candidates[0].properties[0];
    assert.equal(density.lower_si,1200);
    assert.equal(density.uncertainty,'not stated');
    assert.equal(density.product_variation.tolerance_si,50);
    query.domain.axes.find(a=>a.name==='nominal-thickness').value = '15mm';
    assert.equal((await read(board,query)).candidates[0].status,'unavailable');
  });

test('private conductivity compiles, refuses unsupported temperatures and drives a section',
  {skip:!nativeCli && 'Set OBSERVATORY_CLI for supplier cards'}, async t => {
    const app = await start(t,{cli:nativeCli,results:process.env.OBSERVATORY_TEST_RESULTS});
    const post = conductivity => app.post('/api/materials',{conductivity});
    const base = {id:'test-board',state:'dry plate',citation:'Lab reading 7',
      lower:280,upper:320,temperature:300,value:.04,uncertainty:.002};
    for (const bad of [{id:'../elsewhere'},{file:'alternate.tsv'},{state:'a\tb'},{citation:'x\nsource'},
      {value:0},{lower:321},{upper:0},{temperature:-1},{uncertainty:-1},{tolerance:-1}])
      assert.equal((await post({...base,...bad})).status,400);
    const {source:slab} = await (await fetch(app.url+'/api/system/examples/insulation_slab')).json();
    for (const row of [base,{...base,temperature:321},{...base,value:.06,uncertainty:null,tolerance:.005}]) {
      const response = await post(row);
      const data = await response.json();
      assert.equal(response.status,200,data.error);
      const {card,source} = data;
      assert.ok(Buffer.from(card.pack,'base64').length>0);
      assert.match(card.manifest,/redistribution\tprivate/);
      assert.ok(card.properties.includes(row.uncertainty==null ? 'unstated' : 'absolute\t0.002'));
      const reportData = JSON.parse(data.report);
      const choice = sectionConductivity(reportData,JSON.parse(card.request),source);
      if (row.temperature>row.upper) {assert.equal(choice,null); continue;}
      const [property] = reportData.candidates[0].properties;
      assert.equal(property.product_variation?.tolerance_si ?? null,row.tolerance ?? null);
      if (row.tolerance!=null) {
        assert.match(card.manifest,/^frankensim\.matdb-manifest\.v10\n/);
        assert.equal(property.uncertainty,'not stated');
      }
      assert.equal(choice.value,row.value);
      assert.match(choice.source,/Lab reading 7/);
      assert.match(choice.source,/dry plate/);
      assert.ok(choice.source.includes(source.pack_hash));
      const text = setSectionConductivity(slab,'board',choice.value,choice.source);
      const {report,error} = await (await app.run(text)).json();
      assert.ok(report,error);
      const result = readSystemReport(report,JSON.parse(text));
      assert.ok(Math.abs(result.outward_w_m.cold-row.value*20*.25/.01343)<1e-10);
    }
  });

test('a native material point supplies a constant to the selected section and retains its conditions',
  {skip:!nativeCli && 'Set OBSERVATORY_CLI for material discovery and the section solve'}, async t => {
    const app = await start(t,{cli:nativeCli,results:process.env.OBSERVATORY_TEST_RESULTS});
    const id = 'eps-nist-srm1453-2013';
    const {examples} = await (await fetch(app.url+'/api/materials')).json();
    const request = JSON.parse(examples[id]);
    const {source:slab} = await (await fetch(app.url+'/api/system/examples/insulation_slab')).json();
    const lookup = async () => {
      const data = await (await app.post('/api/materials',{id,request:JSON.stringify(request)})).json();
      const report = JSON.parse(data.report);
      return sectionConductivity(report,request,data.source);
    };
    const density = request.domain.axes.find(a=>a.name==='bulk-density');
    for (const rho of [41,46]) {
      density.value = rho+'kg/m3';
      const choice = await lookup();
      const k = .00111 - .0000424*rho + .000115*297.15;
      assert.ok(Math.abs(choice.value-k)<1e-15);
      const text = setSectionConductivity(slab,'board',choice.value,choice.source);
      const {materials,regions} = JSON.parse(text);
      assert.equal(materials.board.conductivity_w_m_k,choice.value);
      assert.ok(materials.board.source.includes('bulk-density='+density.value));
      assert.match(materials.board.source,/claim [0-9a-f]{64}/);
      assert.deepEqual(regions,JSON.parse(slab).regions);
      const {report,error} = await (await app.run(text)).json();
      assert.ok(report,error);
      const solved = readSystemReport(report,JSON.parse(text));
      assert.ok(Math.abs(solved.outward_w_m.cold*.25-k*20*.25*.25/.01343)<1e-10);
      assert.match(JSON.parse(setSectionConductivity(text,'board',.03)).materials.board.source,/^Manual/);
    }
    density.value='47kg/m3';
    assert.equal(await lookup(),null);
    assert.throws(()=>setSectionConductivity(slab,'__proto__',1),/Choose a section material/);
  });

test('steady sections preserve authored input, bound native work and reject ambiguous scenes', async t => {
  const app = await start(t);
  for (const [id,file] of [['layered_wall','system-study/wall'],['thermal_bridge','system/steady/plane_section']]) {
    const {source} = await (await fetch(app.url+'/api/system/examples/'+id)).json();
    assert.equal(source,await readFile(new URL('../../../examples/'+file+'.json', import.meta.url),'utf8'));
    const {scene,summary,packs} = readSystemScene(source);
    assert.equal(summary.probes,id==='layered_wall'?2:9);
    assert.deepEqual(packs,[]);
    assert.throws(()=>readSystemReport(output,scene),/plane-section/);
    assert.throws(()=>readSystemScene(source.replace('"budget":','"budget":{}, "budget":')),/Repeated/);
    for (const over of [{max_cells:32769},{max_iterations:5001}])
      assert.throws(()=>readSystemScene(JSON.stringify({...scene,budget:{...scene.budget,...over}})),/local sections/);
    assert.throws(()=>readSystemScene(JSON.stringify({...scene,card_catalog:{packs:['other']}})),/self-contained/);
  }
});

test('wall study accepts only the bounded preset and replays sampled values without rounding other inputs', async t => {
  const app = await start(t);
  const {source,plan} = await (await fetch(app.url+'/api/system/examples/layered_wall')).json();
  assert.equal(plan.wall_s,50);
  const wall = {scene:source,study:'layered_wall'};
  const ranges = [[.039,.041],[.08,.4],[.06,.14]];
  const narrow = wallStudyPlan(plan,ranges);
  assert.deepEqual(narrow.inputs.map(x=>x.uniform),ranges);
  assert.deepEqual(narrow.inputs.map(x=>x.path),plan.inputs.map(x=>x.path));
  assert.deepEqual(plan.inputs[0].uniform,[.03,.05]);
  for (const bad of [null,[],[0,.04],[.04,.04],[.05,.03],['.03',.05],{path:['wall']}]) {
    const res = await app.post('/api/system/run',{...wall,ranges:[bad,...ranges.slice(1)]});
    assert.equal(res.status,400);
  }
  assert.equal((await app.post('/api/system/run',{scene:source,ranges})).status,400);
  for (const edit of [{study:'unknown'},{scene:JSON.stringify(scene)},{samples:2},{scene:source.replace('64,','1024,')}])
    assert.equal((await app.post('/api/system/run',{...wall,...edit})).status,400);
  const text = source.replace('303.15','303.150000000000009');
  const replay = wallTrial(text,{...plan,samples:[{inputs:[.031,.23,.123]}]},0);
  assert.ok(replay.includes('303.150000000000009'));
  const {materials,segments,probes} = JSON.parse(replay);
  assert.deepEqual([materials.foam.conductivity_w_m_k,segments.cold.resistance_m2_k_w,probes.sensor.point_m[0]],[.031,.23,.123]);
  assert.match(materials.foam.source,/seed 731, trial 1/);
  assert.throws(()=>readWallStudy('{"status":"budget-exhausted"}',plan),/complete sensitivity/);
});

test('wall trials keep the first tied extremes and find an unrounded difference on replay',()=>{
  const probes = ['outward_w_m.cold','temperatures_k.sensor'];
  const study = {probes,samples:[[14,300],[10,301],[14,299]].map(values=>({values}))};
  assert.deepEqual(wallExtremes(study,0),[1,0]);
  assert.deepEqual(wallExtremes(study,1),[2,1]);
  const section = {outward_w_m:{cold:10},temperatures_k:{sensor:301}};
  assert.deepEqual(wallReplayDifferences(study,1,section),[]);
  section.outward_w_m.cold+=1e-12;
  assert.deepEqual(wallReplayDifferences(study,1,section),['outward_w_m.cold']);
});

test('native wall study ranks insulation first and one saved trial reproduces every probe',
  {skip:!nativeCli && 'Set OBSERVATORY_CLI for the native sensitivity study'}, async t => {
    const app = await start(t, {cli:nativeCli,results:process.env.OBSERVATORY_TEST_RESULTS});
    const {source,plan} = await (await fetch(app.url+'/api/system/examples/layered_wall')).json();
    const request = await app.post('/api/system/run',{scene:source,study:'layered_wall'});
    const {report,error} = await request.json();
    assert.ok(report,error);
    const result = readWallStudy(report,plan);
    const [insulation,film,sensor] = result.statistics[0].effects;
    assert.ok(insulation.total_order>film.total_order && film.total_order>0 && sensor.total_order<1e-10);
    const [,i] = wallExtremes(result,0);
    assert.equal(result.samples[i].values[0],Math.max(...result.samples.map(s=>s.values[0])));
    const trial = wallTrial(source,result,i);
    const data = await (await app.run(trial)).json();
    assert.ok(data.report,data.error);
    const replay = readSystemReport(data.report,JSON.parse(trial));
    assert.deepEqual(result.probes.map(name=>name.split('.').reduce((o,k)=>o[k],replay)),result.samples[i].values);
    assert.deepEqual(wallReplayDifferences(result,i,replay),[]);
    const ranges = [[.039,.041],...plan.inputs.slice(1).map(x=>x.uniform)];
    const changed = await (await app.post('/api/system/run',{scene:source,study:'layered_wall',ranges})).json();
    assert.ok(changed.report,changed.error);
    const narrow = readWallStudy(changed.report,wallStudyPlan(plan,ranges));
    assert.ok(narrow.samples.every(s=>s.inputs[0]>=.039 && s.inputs[0]<=.041));
    const [foam,air] = narrow.statistics[0].effects;
    assert.ok(air.total_order>foam.total_order && foam.total_order<.1);
    assert.throws(()=>readWallStudy(changed.report,plan),/complete sensitivity/);
  });

test('steady sections resolve signed native wall flows, films and contact temperatures without a clock',
  {skip:!nativeCli && 'Set OBSERVATORY_CLI for the native steady section'}, async t => {
    const app = await start(t, {cli:nativeCli, results:process.env.OBSERVATORY_TEST_RESULTS});
    const {source} = await (await fetch(app.url+'/api/system/examples/layered_wall')).json();
    const field = systemInputs(source).find(f=>f.label==='foam · conductivity_w_m_k');
    assert.equal(field.unit,'W/(m K)');
    const edited = source.slice(0,field.start)+'0.08'+source.slice(field.end);
    const contact = JSON.parse(edited);
    contact.segments.joint = {from_m:[.05,0],to_m:[.05,1],kind:'contact',resistance_m2_k_w:.2};
    contact.probes.interface.region = 'insulation';
    contact.probes.block_face = {point_m:[.05,.5],region:'block'};
    const refused = await app.run(source.slice(0,field.start)+'-1'+source.slice(field.end));
    assert.equal(refused.status,400);
    assert.match((await refused.json()).error,/foam.*positive.*\(system-section-input\)/);
    for (const [text,k,r] of [[source,.04,0],[edited,.08,0],[JSON.stringify(contact),.08,.2]]) {
      const {report,error} = await (await app.run(text)).json();
      assert.ok(report,error);
      const scene = JSON.parse(text), result = readSystemReport(report,scene);
      const flux = 20 / (.05/k + .1/.8 + .12 + r);
      const near=(a,b)=>assert.ok(Math.abs(a-b)<1e-8,`${a} vs ${b}`);
      near(result.outward_w_m.cold,flux);
      near(result.outward_w_m.warm,-flux);
      near(result.balance_w_m,0);
      near(result.temperatures_k.interface,303.15-flux*.05/k);
      if (r) {
        near(result.contact_w_m.joint,flux);
        near(result.temperatures_k.interface-result.temperatures_k.block_face,flux*r);
      }
      assert.throws(()=>readSystemReport(JSON.stringify({...result,temperatures_k:{}}),scene),/readings/);
    }
  });

test('copper trace reaches the PC1 heat balance and cools with no further input',
  {skip:!nativeCli && 'Set OBSERVATORY_CLI for copper trace heating'}, async t => {
    const app = await start(t,{cli:nativeCli,results:process.env.OBSERVATORY_TEST_RESULTS});
    const {source} = await (await fetch(app.url+'/api/system/examples/copper_trace')).json();
    const drive = systemInputs(source).find(f=>f.label==='drive · current_a [1] at 0 s');
    for (const amps of [1.75,3.5,4.5]) {
      const text = changeSystemInput(source,drive,amps);
      const {report,error} = await (await app.run(text)).json();
      assert.ok(report,error);
      const {samples,totals} = readSystemReport(report,JSON.parse(text));
      const trace = samples.map(s=>s.values['trace.temperature_k']);
      const peak = samples.findIndex(s=>s.time_s===2.5);
      // Eliminate the trace temperature from I² R(T) = G (T − T_sink).
      const g = .0004/(.00015/61+.00025+.00166/.64);
      const r = .12*1.7241e-8/3.5e-8+.003*1.32e-7/1e-6;
      const slope = .12*(1.7922e-8-1.7241e-8)/3.5e-8/10;
      const rise = amps**2*r/(g-amps**2*slope);
      assert.ok(Math.abs(trace[peak]-293.15-rise)<1e-8);
      assert.ok(trace.every((v,i)=>!i || (i<=peak ? v>=trace[i-1] : v<trace[i-1])));
      assert.ok(Math.abs(trace.at(-1)-293.15)<4e-6);
      assert.equal(samples.at(-1).values['drive.energy_in_j'],samples[peak].values['drive.energy_in_j']);
      assert.ok(Math.abs(totals.energy_residual_j)<1e-11);
    }
    const refused = await app.run(changeSystemInput(source,drive,5.5));
    assert.equal(refused.status,400);
    assert.match((await refused.json()).error,/OutsideEnthalpyDomain/);
  });

test('native circuit board heats from the trace through solder, adhesive and the selected board',
  {skip:!nativeCli && 'Set OBSERVATORY_CLI for native electrothermal layers'}, async t => {
    const app = await start(t,{cli:nativeCli,results:process.env.OBSERVATORY_TEST_RESULTS});
    const {source} = await (await fetch(app.url+'/api/system/examples/circuit_board')).json();
    const planes = systemInputs(source).find(f=>f.unit==='planes');
    for (const [count,k,t] of [[2,.64,298.444782256],[4,.71,298.013389683]]) {
      const input = changeSystemInput(source,planes,count);
      const {report,error} = await (await app.run(input)).json();
      assert.ok(report,error);
      const s = JSON.parse(input), r = readSystemReport(report,s);
      assert.ok(Math.abs(r.trace_temperature_k-t)<1e-7);
      assert.ok(Math.abs(r.layers.at(-1).conductivity_w_m_k-k)<1e-10);
      let face = r.trace_temperature_k;
      for (const l of r.layers) {
        assert.ok(Math.abs(face-l.hot_face_k)<1e-8 && l.cold_face_k<face);
        face = l.cold_face_k;
      }
      assert.ok(Math.abs(face-s.sink_temperature_k)<1e-8);
      assert.throws(()=>readSystemReport(report,{...s,current_a:0}),/readings/);
    }
    const lead = changeSystemInput(source,systemInputs(source).find(f=>f.label==='Solder alloy'),'sn63pb37');
    const {report,error} = await (await app.run(lead)).json();
    assert.ok(report,error);
    const r = readSystemReport(report,JSON.parse(lead));
    const joint = r.segments[1];
    assert.ok(Math.abs(joint.power_w - 3.5**2*.003/(9.6e6*1e-6))<1e-11);
    assert.ok(Math.abs(joint.solidus_margin_k+r.trace_temperature_k-456.15)<1e-10);
    assert.ok(Math.abs(r.layers[0].conductivity_w_m_k-47)<1e-10);
    assert.ok(Math.abs(r.trace_temperature_k-298.43874173973)<1e-8);
    assert.equal((await app.run(lead.replace('source-alloy-sn63pb37','source-alloy-sac305'))).status,400);
    const refused = await app.run(changeSystemInput(source,systemInputs(source)[0],5.5));
    assert.equal(refused.status,400);
    assert.match((await refused.json()).error,/electrothermal-layers/);
  });

test('refrigerated pan sheds stored heat through the three exposed faces of the octant',
  {skip:!nativeCli && 'Set OBSERVATORY_CLI for the water pan'}, async t => {
    const app = await start(t,{cli:nativeCli,results:process.env.OBSERVATORY_TEST_RESULTS});
    const {source} = await (await fetch(app.url+'/api/system/examples/refrigerated_pan')).json();
    const {report,error} = await (await app.run(source)).json();
    assert.ok(report,error);
    const {samples,totals} = readSystemReport(report,JSON.parse(source));
    assert.equal(samples.length,16);
    const initial = samples[0].values, density = initial['pan.reference_density_kg_m3'];
    assert.ok(density>996 && density<997);
    assert.equal(initial['pan.max_temperature_k'],330.35);
    let previous = 330.35, removed = 0;
    for (const {time_s,values:v} of samples.slice(1)) {
      const high = v['pan.max_temperature_k'], low = v['pan.min_temperature_k'];
      assert.ok(high<previous && low>277.05 && low<high, 'cooling at '+time_s);
      previous = high;
      assert.equal(v['pan.reference_density_kg_m3'],density);
      for (const [face,area] of [['x',.254*.038],['y',.1525*.038],['z',.1525*.254]]) {
        const mean = v['pan.'+face+'_max.temperature_k'];
        const watts = v[face+'_max_air.heat_rate_w'];
        assert.ok(mean>=low && mean<=high);
        assert.ok(Math.abs(watts-10*area*(mean-277.05))<1e-8);
        removed += 200*watts;
      }
    }
    assert.ok(previous>326 && previous<327);
    for (const change of [totals.boundary_energy_in_j,totals.stored_change_j])
      assert.ok(Math.abs(removed+change)<1e-5);
  });

test('solder coupon resolves both properties at one temperature and heats the insulated face by diffusion',
  {skip:!nativeCli && 'Set OBSERVATORY_CLI for the heat-flow coupon'}, async t => {
    const app = await start(t,{cli:nativeCli,results:process.env.OBSERVATORY_TEST_RESULTS});
    const id = 'solder-sn63pb37-lloyd-1995';
    const {examples} = await (await fetch(app.url+'/api/materials')).json();
    const {source} = await (await fetch(app.url+'/api/system/examples/thermal_coupon')).json();
    for (const [T,phase,k,c] of [[306.95,0,54.7,1850000],[467.85,1,26.4,2300000],[476.55,1,25.8,2320000],[467.85,0],[470,1]]) {
      const q = JSON.parse(examples[id]);
      q.domain.axes.find(a=>a.name==='temperature').value = T+'K';
      q.domain.axes.find(a=>a.name==='source-molten').value = String(phase);
      const data = await (await app.post('/api/materials',{id,request:JSON.stringify(q)})).json();
      assert.ok(data.report,data.error);
      const report = JSON.parse(data.report), point = couponProperties(report,q,data.source);
      if (!k) {assert.equal(point,null); continue;}
      assert.deepEqual([point.kelvin,point.conductivity,point.capacity],[T,k,c]);
      assert.equal(couponProperties(report,{...q,properties:q.properties.slice(0,1)},data.source),null);
      const draft = setCouponProperties(source,point);
      if (!phase) assert.equal(draft,source);
      const {report:raw,error} = await (await app.run(draft)).json();
      assert.ok(raw,error);
      const {samples,totals} = readSystemReport(raw,JSON.parse(draft));
      assert.equal(samples.length,61);
      assert.ok(Math.abs(totals.stored_change_j-.09)<1e-10);
      // Insulated slab with imposed flux at x=0. The cosine modes decay
      // with diffusivity k/c. At x=L their signs alternate.
      for (const {time_s:t,values} of samples.slice(1)) {
        for (const [face,x] of [['x_min',0],['x_max',1]]) {
          const beta = Math.PI**2*k*t/(c*.002**2);
          let profile = x ? -1/6 : 1/3;
          for (let n=1;n<=40;n++) profile -= 2*Math.cos(n*Math.PI*x)*Math.exp(-beta*n*n)/(Math.PI*n)**2;
          const exact = T + .03*t/(c*2e-7) + .03*.002/(k*1e-4)*profile;
          assert.ok(Math.abs(values['coupon.'+face+'.temperature_k']-exact)<.0002,face+' at '+t);
        }
      }
    }
  });

test('solder solidification releases the measured heat of freezing into a shared block',
  {skip:!nativeCli && 'Set OBSERVATORY_CLI for the solder cooling scene'}, async t => {
    const app = await start(t,{cli:nativeCli,results:process.env.OBSERVATORY_TEST_RESULTS});
    const {examples} = await (await fetch(app.url+'/api/materials')).json();
    const {source} = await (await fetch(app.url+'/api/system/examples/solder_solidification')).json();
    const {report,error} = await (await app.run(source)).json();
    assert.ok(report,error);
    const {samples,totals} = readSystemReport(report,JSON.parse(source));
    assert.equal(samples.length,161);
    assert.ok(totals.entropy_generated_j_per_k>0 && Math.abs(totals.energy_residual_j)<1e-11);
    const latent = {};
    for (const [alloy,heat] of [['sac305',62600],['sn63pb37',37900]]) {
      const id = 'solder-'+alloy+'-fros-dsc-2022';
      const data = await (await app.post('/api/materials',{id,request:examples[id]})).json();
      const [answer] = JSON.parse(data.report).candidates;
      assert.equal(answer.status,'complete');
      assert.equal(answer.properties[0].name,'latent-heat-solidification');
      assert.equal(answer.properties[0].lower_si,heat);
      latent[alloy]=heat;
    }
    const gained = samples.map(()=>0);
    for (const [name,cs,cl,solidus,width] of [
      ['sac305',232,260,490.15,3], ['sn63pb37',176,200,456.15,0], ['sn63_coining',150,200,456.15,0],
    ]) {
      const released = latent[name==='sac305' ? 'sac305' : 'sn63pb37'];
      let q=0, freezing=0;
      for (const [i,{values:v}] of samples.entries()) {
        if (i) q += .025*v[name+'_link.heat_rate_w'];
        gained[i] += q;
        const pastLiquidus = q/14e-6 - cl*(500-solidus-width);
        const span = released + width*(cs+cl)/2;
        const fraction = Math.min(1,Math.max(0,1-pastLiquidus/span));
        const temp = solidus + width*fraction - Math.min(0,pastLiquidus)/cl - Math.max(0,pastLiquidus-span)/cs;
        if (fraction>0 && fraction<1) freezing++;
        assert.ok(Math.abs(v[name+'.temperature_k']-temp)<1e-8);
        assert.ok(Math.abs(v[name+'.liquid_mass_fraction']-fraction)<1e-10);
      }
      assert.ok(freezing>0);
      assert.equal(samples.at(-1).values[name+'.liquid_mass_fraction'],0);
    }
    samples.forEach(({values:v},i)=>assert.ok(Math.abs(.1*(v['block.temperature_k']-293.15)-gained[i])<1e-10));
  });

test('measured steel losses drive the calorimeter at both recorded frequencies',
  {skip:!nativeCli && 'Set OBSERVATORY_CLI for the measured heat inputs'}, async t => {
    const app = await start(t,{cli:nativeCli,results:process.env.OBSERVATORY_TEST_RESULTS});
    const id = 'steel-50pn470-kang-ahn-2026';
    const {examples} = await (await fetch(app.url+'/api/materials')).json();
    const {source} = await (await fetch(app.url+'/api/system/examples/steel_loss_calorimeter')).json();
    for (const [hz,watts] of [[60,.0009876],[400,.014603],[150,null]]) {
      const request = examples[id].replace('60Hz',hz+'Hz');
      const data = await (await app.post('/api/materials',{id,request})).json();
      const report = JSON.parse(data.report), q = JSON.parse(request);
      const loss = sampleCoreLoss(report,q,data.source);
      if (!watts) {assert.equal(loss,null); continue;}
      assert.equal(loss.watts,watts);
      if (hz===60 && data.source.observers?.includes('cycle')) {
        const cycle = await (await app.post('/api/materials',{id,request,observer:'cycle'})).json();
        assert.ok(cycle.report,cycle.error);
        const fit = JSON.parse(cycle.report);
        assert.equal(fit.pack_hash,loss.hash);
        assert.equal(fit.samples.length,257);
        assert.equal(fit.measured_w_m3,9925.6);
        assert.ok(Math.abs(fit.fitted_w_m3-9895.4134)<.001);
      }
      assert.equal(sampleCoreLoss(report,q,{...data.source,pack_hash:'other'}),null);
      const draft = setSamplePower(source,watts);
      if (hz===60) assert.equal(draft,source);
      const {report:raw,error} = await (await app.run(draft)).json();
      assert.ok(raw,error);
      const {samples,totals} = readSystemReport(raw,JSON.parse(draft));
      assert.equal(samples.length,301);
      for (const {time_s:t,values} of samples) {
        const rise = watts/.002 * -Math.expm1(-.002*t/.5);
        assert.ok(Math.abs(values['fixture.temperature_k']-293.15-rise)<2e-6);
        assert.ok(Math.abs(values['sample.energy_in_j']+watts*t)<1e-10);
      }
      assert.ok(Math.abs(totals.energy_residual_j)<1e-9);
    }
  });

test('M19 coil maps the NASA knots to a reversible discharge and transfers the stored energy to the case',
  {skip:!nativeCli && 'Set OBSERVATORY_CLI for the native inductor'}, async t => {
    const app = await start(t,{cli:nativeCli,results:process.env.OBSERVATORY_TEST_RESULTS});
    const {source} = await (await fetch(app.url+'/api/system/examples/m19_discharge')).json();
    const field = systemInputs(source).find(f=>f.label==='coil · flux_wb');
    assert.equal(field.unit,'Wb');
    const sheet = await readFile(new URL('../../../data/matdb/seed-v1/nasa-tn-d-8184-m19-material-deck/properties.tsv',import.meta.url),'utf8');
    const pairs = sheet.split('\n').find(s=>s.startsWith('curve\tm19-magnetization-curve\t')).split('\t')[7].split(',');
    const curve = JSON.parse(source).elements.coil.flux_current_curve;
    assert.equal(curve.length,29);
    assert.deepEqual(curve[14],[0,0]);
    for (const [i,pair] of pairs.entries()) {
      const [h,b] = pair.split(':').map(Number);
      const [flux,current] = curve[15+i];
      assert.ok(Math.abs(flux-100*1e-4*b)<1e-15 && Math.abs(current-.2*h/100)<1e-12);
      assert.deepEqual(curve[13-i],[-flux,-current]);
    }
    const drive = value=>app.run(source.slice(0,field.start)+value+source.slice(field.end));
    for (const start of [.016,-.008]) {
      const {report,error} = await (await drive(start)).json();
      assert.ok(report,error);
      const {samples,totals} = readSystemReport(report);
      assert.equal(samples.length,801);
      assert.ok(Math.abs(totals.energy_residual_j)<1e-10);
      // Integral of i dλ and elapsed time integral dλ/(R i) on each straight segment.
      for (const {time_s,values:v} of samples) {
        const x = Math.abs(v['coil.flux_wb']);
        assert.ok(v['coil.current_a']*start>0 && x>0 && x<=Math.abs(start));
        let released = 0, elapsed = 0;
        for (let j=14;j<curve.length-1;j++) {
          const [a,b] = curve[j], [c,d] = curve[j+1];
          const lo = Math.max(x,a), hi = Math.min(Math.abs(start),c);
          if (lo>=hi) continue;
          const slope = (d-b)/(c-a), u = b+slope*(lo-a), w = b+slope*(hi-a);
          released += (u+w)*(hi-lo)/2;
          elapsed += Math.log(w/u)/(2*slope);
        }
        assert.ok(Math.abs(released-.1*(v['case.temperature_k']-300))<1e-10);
        assert.ok(Math.abs(elapsed-time_s)<1e-6);
      }
    }
    const outside = await drive(.018);
    assert.equal(outside.status,400);
    assert.match((await outside.json()).error,/outside the supplied curve/);
  });

test('G0 system gallery runs tracked inputs through the real CLI and preserves channel data',
  {skip:!nativeCli && 'Set OBSERVATORY_CLI to run the native system examples'}, async t => {
    const app = await start(t, {cli:nativeCli, results:process.env.OBSERVATORY_TEST_RESULTS});
    assert.equal(app.status.system_ready, true);
    for (const id of Object.keys(SYSTEM_EXAMPLES)) await t.test(id, async () => {
      const {source} = await (await fetch(app.url + '/api/system/examples/' + id)).json();
      assert.equal(source, await readFile(new URL('../../../examples/system/' + id + '.json', import.meta.url), 'utf8'));
      const {recording} = readSystemScene(source,{draft:true});
      const submitted = recording ?? source;
      const {scene,summary} = readSystemScene(submitted);
      const response = await app.run(submitted);
      const {report,error} = await response.json();
      assert.equal(response.status, 200, error);
      const {samples,totals,no_claim,solids,elements} = readSystemReport(report, scene);
      assert.equal(samples[0].time_s, 0);
      assert.ok(Math.abs(samples.at(-1).time_s - summary.duration_s) < 1e-9);
      assert.ok(Math.abs(totals.energy_residual_j) < 1e-9);
      // The steady walls report port flows and junction temperatures only
      // after the first step. No initial sample exists for these channels.
      const steady = id === 'masonry_wall' || id === 'building_wall';
      if (steady) assert.ok(Object.values(samples[0].values).every(value => value === null));
      const rows = steady ? samples.slice(1) : samples;
      const snapshot = await readImport([new File([report], id + '.json')], {
        chooseChannels: channels => channels.filter(c => !c.issue && c.start_s === rows[0].time_s
          && (id !== 'solder_reflow' || !c.name.endsWith('_heater.energy_in_j'))).slice(0,12).map(c => c.name),
      });
      assert.deepEqual(snapshot.traces.time_s, rows.map(s => s.time_s));
      if (no_claim) assert.equal(snapshot.source.notes.slice(2).join(''), no_claim);
      for (const {label,values} of snapshot.traces.series)
        assert.deepEqual(values, rows.map(s => s.values[label]));

      // Independent G1 anchors. Use energy, not temperature, through the melt plateau.
      const unit = label => snapshot.traces.series.find(s => s.label === label)?.unit;
      if (id === 'adaptive_suspension' || id === 'anisotropic_damping') {
        for (const {values:v} of samples) {
          // The 2 kg carriage trades kinetic energy for spring energy or case heat.
          const kinetic = ['x','y','z'].reduce((sum,k)=>sum+v['carriage.body0.velocity_'+k+'_m_s']**2,0);
          if (id === 'adaptive_suspension') {
            assert.ok(Math.abs(kinetic+9*v['spring.extension_m']**2-.5125)<1e-10);
            assert.equal(v['carriage.body0.velocity_z_m_s'],-.15);
          } else {
            assert.ok(Math.abs(kinetic+10*(v['case.temperature_k']-300)-1.25)<1e-10);
          }
        }
        if (id === 'anisotropic_damping') assert.ok(samples.at(-1).values['carriage.body0.velocity_y_m_s'] < 0);
      } else if (id === 'adaptive_viscoelastic_mount' || id === 'damped_pair_lining') {
        const mount = id === 'adaptive_viscoelastic_mount';
        const name = mount ? 'mount' : 'pair';
        for (const {values:v} of samples) {
          const a = v[name+'.body0.velocity_x_m_s'], b = v[name+'.body1.velocity_x_m_s'];
          assert.ok(Math.abs(a+b)<1e-10);
          // Each lining cell stores 0.01 kg × 500 J/(kg K) × ΔT.
          const other = mount ? v['mount.connector0.branch0.energy_j']+5*(v['casing.temperature_k']-300)
            : [0,1,2].reduce((sum,i)=>sum+5*(v['lining.cell'+i+'.temperature_k']-300),0);
          assert.ok(Math.abs(a*a+b*b+other-(mount ? .21125 : 2))<1e-10);
        }
        const end=samples.at(-1).values;
        if (!mount) assert.ok(end['lining.cell0.temperature_k']>end['lining.cell2.temperature_k']
          && end['lining.cell2.temperature_k']>300);
      } else if (id === 'dragged_lining') {
        for (const {values:v,time_s} of samples.slice(1)) {
          const power=.3*v['lining.traction_x_n']+.4*v['lining.traction_y_n'];
          assert.ok(power>0 && Math.abs(power-v['lining.heat_w'])<1e-10);
          assert.ok(Math.abs(power*time_s-v['lining.work_j'])<1e-9);
        }
      } else if (id === 'spun_puck') {
        for (const {values:v} of samples) {
          const linear=.25*v['puck.body0.velocity_x_m_s']**2;
          const spin=.000125*v['puck.body0.angular_velocity_z_rad_s']**2;
          assert.ok(Math.abs(linear+spin+(v['ice.temperature_k']-268.15)-2.25)<1e-10);
        }
        assert.ok(samples.at(-1).values['patch.spin_moment_nm']<0);
      } else if (id === 'electric_fingertip' || id === 'dielectric_fingertip') {
        // Current integrated over the two 20 ms pulses, and release between them.
        const at=t=>samples.find(row=>Math.abs(row.time_s-t)<1e-9).values;
        assert.ok(Math.abs(at(.020)['film.charge_c']-75e-6)<1e-14);
        assert.ok(Math.abs(at(.120)['film.charge_c']-100e-6)<1e-14);
        assert.equal(at(.080)['tip.reaction_n'],0);
        assert.ok(samples.some(row=>row.values['tip.reaction_n']>1));
        if (id==='dielectric_fingertip') {
          assert.equal(samples[0].values['film.net_force_n'],null);
          assert.ok(samples.some(({values:v})=>v['film.net_force_n']<0 && v['tip.reaction_n']===0));
        }
      } else if (id === 'port_hamiltonian_oscillator') {
        for (const {values:v} of samples) {
          const energy=2*v['oscillator.x0']**2+200*v['oscillator.x1']**2;
          assert.ok(Math.abs(energy+v['shaker.energy_in_j']+10*(v['case.temperature_k']-300))<1e-10);
        }
      } else if (id === 'transformer_coupled_loops') {
        assert.equal(unit('k.flux2_wb'),'Wb');
        let work=0;
        for (const {values:v} of samples.slice(1)) {
          work+=10*scene.step_s*v['k.source0.current_a'];
          // Stored energy is ½ Φᵀ L⁻¹ Φ, with self-inductances 2 and 3 H and mutual 1 H.
          const a=v['k.flux2_wb'], b=v['k.flux3_wb'];
          const field=(3*a*a-2*a*b+2*b*b)/10;
          const heat=40*(v['series.temperature_k']+v['loop.temperature_k']-600);
          assert.ok(Math.abs(field+heat-work)<1e-9);
        }
        assert.ok(work>0 && samples.at(-1).values['loop.temperature_k']>300);
      } else if (id === 'motor_drive_buck') {
        assert.equal(unit('d.rotor_momentum_n_m_s'),'N·m·s');
        for (const {values:v} of samples) {
          assert.ok(Math.abs(v['d.remaining_charge_c']-3600*v['d.soc'])<1e-9);
          assert.ok(Math.abs(v['d.motor_flux_wb']-.05*v['d.motor_current_a'])<1e-12);
          // Opposite torques, free rotor and stator.
          assert.ok(Math.abs(.4*v['d.rotor_rad_s']+.8*v['d.stator_rad_s']-13.6)<1e-9);
        }
        assert.ok(samples.at(-1).values['d.soc']<.8);
      } else if (id === 'synchronous_drive_gears') {
        assert.equal(unit('drive.relative_rad_s'),'rad/s');
        assert.equal(samples.at(-1).values['drive.samples'],500);
        for (const {values:v} of samples.slice(1)) {
          const amps = v['drive.phase_a_current_a']+v['drive.phase_b_current_a']+v['drive.phase_c_current_a'];
          assert.ok(Math.abs(amps)<1e-11);
          // Power-invariant d/q coordinates, three pole pairs, 80 mWb magnet.
          const torque=3*(.08+(.010-.014)*v['drive.d_current_a'])*v['drive.q_current_a'];
          assert.ok(Math.abs(torque-v['drive.motor_torque_n_m'])<1e-11);
          assert.equal(v['gears.ratio'],2);
          assert.ok(Math.abs(v['gears.driven_torque_n_m']-2*v['gears.driver_torque_n_m'])<1e-11);
          const work=v['drive.rotor_work_out_j']+v['drive.stator_work_out_j'];
          assert.ok(Math.abs(v['drive.drawn_from_storage_j']-v['drive.heat_j']-work)<1e-11);
        }
        assert.ok(samples.at(-1).values['output_shaft.angular_velocity_rad_s']<0);
      } else if (id === 'lumber_heating') {
        // A ~10 mm diffusion length is short compared with the ~38 mm thickness.
        // Compare to constant-flux half-space heating using properties at 23 °C.
        const v = samples.at(-1).values;
        for (const [name,rho,k,cp] of [
          ['fir_rh15',481.081,.11575,1394], ['fir_rh65',490.252,.12430,1628],
          ['pine_rh15',661.352,.15229,1398], ['pine_rh65',668.562,.16195,1608],
        ]) {
          const {box_m:[,width,length],temperature_k} = scene.elements[name];
          const q = 50, t = summary.duration_s;
          const heat = elements.find(e => e.name === name).ledger.stored_change_j;
          assert.ok(Math.abs(heat - q*width*length*t) < 1e-6);
          assert.ok(Math.abs(v[name+'.reference_density_kg_m3'] - rho) < .001);
          const rise = 2*q*Math.sqrt(t/(Math.PI*k*rho*cp));
          assert.ok(Math.abs((v[name+'.x_min.temperature_k']-temperature_k)/rise - 1) < .02);
          assert.ok(v[name+'.x_max.temperature_k'] - temperature_k < .1);
        }
        const wrong = structuredClone(scene);
        wrong.materials.fir_rh15.state.find(a => a.name === 'moisture-percent-dry-basis').value = '12';
        const rejected = await app.run(JSON.stringify(wrong));
        assert.equal(rejected.status, 400);
        assert.match((await rejected.json()).error, /fir_rh15|specific-heat-capacity/);
      } else if (id === 'building_wall') {
        // Cross-check each port against the two films and the series
        // resistance of 150 mm concrete, the joint and 20 mm mortar.
        const outside = .15/1.88 + .01 + .020/1.67 + 1/25;
        for (const {values:v} of rows) {
          for (const [board,flux] of [['stock',6.18942],['dry',6.05954]]) {
            const q = v[board+'_lining.heat_rate_w']/10;
            assert.ok(Math.abs(q-flux) < 1e-5);
            assert.ok(Math.abs(q - 8*(308.15-v[board+'_inside.temperature_k'])) < 1e-10);
            assert.ok(Math.abs(q - (v[board+'_shell.temperature_k']-290.15)/outside) < 1e-10);
          }
        }
      } else if (id === 'nickel_wire_heater' || id === 'shell_s2_oil_line') {
        const wire = id === 'nickel_wire_heater';
        const body = wire ? 'body' : 'oil';
        let energy = 0;
        for (const {values:v} of samples.slice(1)) {
          // V I at 1 V, or Δp Q at 100 kPa plus the 200 W heater.
          energy += (wire ? v['wire.current_a'] : 1e5*v['line.flow_m3_s'] + 200) * scene.step_s;
          assert.ok(Math.abs(scene.elements[body].mass_kg*v[body+'.specific_enthalpy_j_kg']-energy) < 1e-8);
        }
        assert.ok(energy > 0);
      } else if (id === 'steel_flywheel' || id === 'glass_flywheel_hot') {
        const {radius_m:r,length_m:l} = scene.elements.flywheel.bodies[0].solid;
        // The hot SRM 1826b disc expands freely from 20 to 100 °C at
        // constant mass. Only the lever arm uses the expanded radius.
        const stretch = id === 'glass_flywheel_hot' ? 1 + 80*9.6e-6 : 1;
        const mass = Math.PI*solids.flywheel[0].density_kg_m3*l*r*r;
        const inertia = mass*(r*stretch)**2/2;
        for (const row of samples)
          assert.ok(Math.abs(inertia*row.values['flywheel.body0.angular_velocity_z_rad_s']-row.time_s) < 1e-12);
      } else if (id.endsWith('n2_stream_exchange') || id === 'pressure_regulated_n2') {
        const [a,b,watts] = id === 'pressure_regulated_n2' ? ['supply','receiver',0] : ['left','right',40];
        const sum = (v,key) => v[a+'.'+key]+v[b+'.'+key];
        const start = samples[0].values;
        for (const {values:v,time_s} of samples) {
          assert.ok(Math.abs(sum(v,'mass_kg')-sum(start,'mass_kg')) < 1e-14);
          assert.ok(Math.abs(sum(v,'energy_j')-sum(start,'energy_j')-watts*time_s) < 1e-8);
        }
        assert.ok(samples.at(-1).values[b+'.pressure_pa'] > start[b+'.pressure_pa']);
      } else if (id === 'n2_gas_spring') {
        assert.equal(unit('spring.density_kg_m3'), 'kg/m³');
        for (const {values:v} of samples)
          assert.ok(Math.abs(v['spring.volume_m3']-1e-4-1e-3*v['piston.position_m']) < 1e-16);
      } else if (id.startsWith('steel316_') || id.startsWith('two_blocks_atkins')) {
        const one = Object.hasOwn(scene.elements,'bar');
        const key = one ? 'bar.max_temperature_k' : 'b.max_temperature_k';
        assert.equal(unit(key), 'K');
        assert.ok(samples.at(-1).values[key] > samples[0].values[key]);
      } else if (id === 'pvc_films') {
        // Matos et al., Table 2 in MPa. Each grip supplies the strip's strain energy.
        const moduli = [8.96,8.20,7.58,7.72,8.69];
        assert.equal(samples.length,121);
        for (const {time_s,values:v} of samples) {
          const extension = Math.min(time_s,1.2-time_s) * .010 / 60;
          for (const [i,mpa] of moduli.entries()) {
            const id = 'pvc'+(i+1);
            const stored = .5 * mpa * 1e6 * (.010*.002) * extension**2 / .050;
            assert.ok(Math.abs(v[id+'.extension_m']-extension)<1e-13);
            assert.ok(Math.abs(v[id+'_grip.energy_in_j']+stored)<1e-14);
          }
        }
      } else if (id === 'solder_reflow') {
        // Equal input energy. Only the solid heat capacity shifts the two
        // Sn63Pb37 curves in time under mass-controlled heating.
        assert.equal(samples.length, 41);
        for (const [name,cp,solidus,latent,width,mushCp] of [
          ['sac305',232,490.15,65100,3,246], ['sn63pb37',176,456.15,42600,0,0],
          ['sn63_coining',150,456.15,42600,0,0],
        ]) {
          assert.equal(unit(name+'.liquid_mass_fraction'), '1');
          for (const {time_s,values:v} of samples) {
            const heat = 0.25 * time_s / 14e-6;
            const excess = heat - cp * (solidus - 440);
            const fraction = Math.max(0, excess / (latent + width * mushCp));
            const temp = excess < 0 ? 440 + heat / cp : solidus + width * fraction;
            const h = v[name+'.specific_enthalpy_j_kg'];
            assert.ok(Math.abs(h - cp*(440-293.15) - heat) < 1e-7);
            assert.ok(Math.abs(v[name+'.liquid_mass_fraction'] - fraction) < 1e-10);
            assert.ok(Math.abs(v[name+'.temperature_k'] - temp) < 1e-9);
          }
        }
      } else if (id === 'phase_change_store' || id === 'phase_change_conduction') {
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
      } else if (id === 'heated_plane') {
        assert.equal(samples[0].values['plane.temperature_k'], null);
        for (const {time_s,values:v} of samples) {
          const stored=50*(v['pad.temperature_k']-400)+120*(v['disc.temperature_k']-300);
          assert.ok(Math.abs(stored-30*time_s)<1e-8);
        }
      } else if (id === 'pneumatic_cylinder') {
        assert.equal(unit('chamber.mass_kg'),'kg');
        const mass=(6e5*0.002+1e5*0.00004)/(287*293.15);
        for (const {values:v} of samples) {
          assert.ok(Math.abs(v['tank.mass_kg']+v['chamber.mass_kg']-mass)<1e-12);
          assert.ok(Math.abs(v['chamber.volume_m3']-0.002*v['piston.position_m'])<1e-12);
        }
        assert.ok(samples.at(-1).values['piston.position_m']>0.12);
      } else if (id === 'engine_methane_nox' || id === 'engine_methane_emissions') {
        const {emissions:e,state:s} = elements.find(el=>el.name==='cylinder');
        const last = e.trace.at(-1);
        assert.equal(e.mixture_source,id==='engine_methane_nox' ? 'declared' : 'fuel_heat');
        assert.equal(e.grade,'ungraded');
        assert.equal(last.angle_deg,140);
        assert.equal(last.zone_temps_k.length,4);
        assert.equal(last.no_ppm_wet,s['emissions.no_ppm']);
        assert.equal(last.no_ppm_wet+last.no2_ppm_wet,s['emissions.nox_ppm']);
        assert.ok(s['emissions.nitrogen_residual']<1e-12);
        if (e.mixture_source==='fuel_heat')
          assert.ok(Math.abs(s['emissions.fuel_heat_j']-s.last_cycle_fuel_heat_j)<1e-6);
      } else if (id === 'engine_one_cylinder') {
        assert.equal(unit('cylinder.crank_angle_rad'),'rad');
        const r=0.043, rod=0.143, area=Math.PI*r*r;
        for (const {values:v} of samples) {
          const angle=v['cylinder.crank_angle_rad']%(4*Math.PI);
          // The open-valve model holds the manifold at full volume.
          const travel=angle>=Math.PI && angle<3*Math.PI
            ? r*(1-Math.cos(angle))+rod-Math.sqrt(rod**2-(r*Math.sin(angle))**2) : 2*r;
          assert.ok(Math.abs(v['cylinder.volume_m3']-area*(2*r/9+travel))<1e-12);
          assert.ok(Math.abs(v['cylinder.ideal_efficiency']-(1-10**(-0.3)))<1e-12);
          assert.equal(v['cylinder.last_cycle_work_j']===null,v['cylinder.cycles']===0);
        }
        const work='cylinder.last_cycle_work_j';
        const cycles=await readImport([new File([report],id+'.json')],{chooseChannels:()=>[work]});
        const whole=samples.filter(s=>s.values['cylinder.cycles']>0);
        assert.ok(whole.length>0 && whole.length<samples.length);
        assert.equal(cycles.traces.series[0].unit,'J');
        assert.deepEqual(cycles.traces.time_s,whole.map(s=>s.time_s));
        assert.deepEqual(cycles.traces.series[0].values,whole.map(s=>s.values[work]));
      } else if (id === 'battery_discharge') {
        assert.equal(unit('cell.remaining_charge_c'),'C');
        for (const {time_s,values:v} of samples) {
          const heat=50*(v['series_body.temperature_k']-300)+25*(v['polarization_body.temperature_k']-300)
            +1000*(v['load_body.temperature_k']-300);
          const drawn=3240-v['cell.remaining_charge_c'];
          assert.ok(Math.abs(drawn-6*time_s)<1e-9 && Math.abs(heat-12*drawn)<1e-8);
        }
      } else if (id === 'gap_inductor' || id === 'gap_capacitor') {
        const field=id==='gap_inductor'?'field.flux_linkage_wb':'field.charge_c';
        assert.equal(unit(field),id==='gap_inductor'?'Wb':'C');
        for (const {values:v} of samples) {
          const stored=v[field]**2*v['field.gap_m']/(2*1.5)+v['body.velocity_m_s']**2;
          const heat=1000*(v['case.temperature_k']-300);
          assert.ok(Math.abs(stored+heat+v['push.energy_in_j']-0.48)<1e-9);
        }
        assert.ok(samples.at(-1).values['field.gap_m']<1);
      } else if (id === 'stribeck_block' || id === 'bowed_mode') {
        const contact=id==='bowed_mode'?'rubbing':'friction';
        assert.equal(samples[0].values[contact+'.stuck'],0);
        assert.equal(samples.at(-1).values[contact+'.stuck'],1);
        if (id==='bowed_mode') assert.equal(samples.at(-1).values['string.contact.velocity_m_s'],0.1);
        else assert.ok(Math.abs(50*(samples.at(-1).values['lining.temperature_k']-300)-9)<1e-9);
      } else if (id === 'carreau_pipe') {
        assert.ok(samples.at(-1).values['pipe.flow_m3_s']>samples[1].values['pipe.flow_m3_s']);
        for (const {values:v} of samples)
          assert.ok(Math.abs(0.2*(v['oil.temperature_k']-300)+v['supply.energy_in_j'])<1e-9);
      } else if (id === 'rlc_loop') {
        for (const {values:v} of samples) {
          const stored=0.005*v['coil.current_a']**2 + v['cap.charge_c']**2/(2*1e-4);
          assert.ok(Math.abs(stored+(v['air.temperature_k']-300)-0.005)<1e-10);
        }
        assert.ok(samples.at(-1).values['air.temperature_k']>300.004);
      } else if (id === 'torsion_pendulum') {
        for (const {values:v} of samples) {
          const mechanical=0.001*v['wheel.angular_velocity_rad_s']**2+2.5*v['wire.twist_rad']**2;
          assert.ok(Math.abs(mechanical-0.4*v['wheel.angle_rad'])<1e-10);
        }
        assert.ok(samples.some(s=>s.values['wheel.angle_rad']>0.159));
      } else if (id === 'hydraulic_accumulator') {
        for (const {values:v} of samples) {
          const stored=v['store.volume_m3']**2/(2e-9)+50*(v['oil.temperature_k']-300);
          assert.ok(Math.abs(stored+v['supply.energy_in_j']-20)<1e-8);
        }
        assert.ok(samples.at(-1).values['store.pressure_pa']<120000);
      } else if (id === 'closed_loop_speed') {
        assert.equal(unit('control.held_torque_nm'), 'N·m');
        assert.equal(samples[1].values['rotor.angular_velocity_rad_s'], (3 - 0.25) * 0.125);
        assert.equal(samples.at(-1).values['control.sample_count'], 120);
        assert.ok(samples.at(-1).values['rotor.angular_velocity_rad_s'] < 0);
      } else if (id === 'nonlinear_rlc') {
        assert.equal(samples[0].values['capacitor.voltage_v'], 4.4);
        assert.equal(samples[0].values['coil.current_a'], -0.8);
      } else if (id === 'electrical_switching') {
        // Port diagnostics belong to a completed step. Import their own
        // interval without inventing a switch state at time zero.
        const ports = ['switch.closed', 'switch.current_a', 'diode.current_a'];
        const {traces} = await readImport([new File([report], id + '.json')], {chooseChannels: () => ports});
        assert.deepEqual(traces.time_s, samples.slice(1).map(s => s.time_s));
        assert.deepEqual(traces.series.map(s => s.unit), ['1', 'A', 'A']);
        for (const {label, values} of traces.series) {
          assert.equal(samples[0].values[label], null);
          assert.deepEqual(values, samples.slice(1).map(s => s.values[label]));
        }
        for (const [branch, start, end] of [['switch', 0.2, 0.35], ['diode', 0.7, 1]]) {
          const charge = branch + '_capacitor.charge_c';
          const held = samples.filter(s => s.time_s >= start && s.time_s <= end);
          assert.ok(held.length >= 3 && held[0].values[charge] > 0);
          for (const {values:v} of held.slice(1)) {
            assert.equal(v[branch + '.current_a'], 0);
            assert.equal(v[charge], held[0].values[charge]);
            if (branch === 'switch') assert.equal(v['switch.closed'], 0);
          }
          const resumed = samples.find(s => s.time_s > end).values;
          assert.ok(resumed[charge] > held[0].values[charge]);
          if (branch === 'switch') assert.equal(resumed['switch.closed'], 1);
        }
      } else if (id === 'lossy_impact') {
        assert.equal(unit('tip.closure_m'), 'm');
        assert.equal(unit('tip.reaction_n'), 'N');
        assert.ok(samples.some(s => s.values['tip.reaction_n'] > 0));
        const end = samples.at(-1).values, speed = end['ball.velocity_m_s'];
        assert.ok(speed > 0 && speed < 1 && end['tip.closure_m'] < 0);
        assert.equal(end['tip.reaction_n'], 0);
        // A separated 1 kg ball has given the rest of its initial 0.5 J
        // to the 2 J/K body. No elastic energy remains in the contact.
        assert.ok(Math.abs(0.5 * speed ** 2 + 2 * (end['body.temperature_k'] - 300) - 0.5) < 1e-9);
      } else if (id === 'friction_belt') {
        assert.equal(unit('friction.stuck'), '1');
        assert.equal(unit('friction.slip_m_s'), 'm/s');
        const end = samples.at(-1).values;
        assert.equal(samples[1].values['friction.stuck'], 1);
        assert.equal(samples[2].values['friction.stuck'], 0);
        assert.equal(end['friction.stuck'], 1);
        // The 2 kg block catches the belt at 3 m/s after 0.75 m of slip at 4 N.
        assert.ok(Math.abs(end['block.velocity_m_s'] - 3) < 1e-10);
        assert.ok(Math.abs(50 * (end['lining.temperature_k'] - 300) - 3) < 1e-9);
        assert.ok(Math.abs(end['belt.energy_in_j'] + 9 + 3) < 1e-9);
      } else if (id === 'string_bridge_contact') {
        const end = samples.at(-1).values;
        assert.ok(end['bridge.position_m'] > 0 && end['body_mode.position_m'] > 0);
        assert.ok(end['slider.slip_m_s'] < 0 && end['bath.temperature_k'] > 300);
      } else if (id === 'struck_mode') {
        const end = samples.at(-1).values;
        assert.equal(unit('head.mode0.displacement'), 'm·√kg');
        assert.equal(unit('head.mode0.velocity'), 'm·√kg/s');
        const q = end['head.mode0.displacement'], v = end['head.mode0.velocity'];
        assert.ok(Math.abs(end['head.strike.velocity_m_s'] - Math.sqrt(20) * v) < 1e-10);
        // Once separated, stick and undamped mode retain the initial 0.02 J.
        const energy = (0.01 * end['stick.velocity_m_s'] ** 2 + v ** 2 + (400 * Math.PI * q) ** 2) / 2;
        assert.ok(end['tip.closure_m'] < 0 && end['stick.velocity_m_s'] > 0 && Math.abs(energy - 0.02) < 1e-9);
      } else if (id === 'projected_suspension') {
        assert.equal(unit('carriage.body0.position_z_m'), 'm');
        assert.equal(unit('carriage.body0.angular_velocity_x_rad_s'), 'rad/s');
        assert.equal(unit('carriage.body0.orientation_w'), '1');
        for (const {time_s,values:v} of samples) {
          // The oblique spring acts only in the xy plane.
          assert.ok(Math.abs(v['carriage.body0.position_z_m']-(0.4-0.15*time_s))<1e-12);
          assert.ok(Math.abs(0.8*v['carriage.body0.velocity_x_m_s']+0.6*v['carriage.body0.velocity_y_m_s']-0.36)<1e-12);
        }
      } else if (['damped_pair','self_heating_damper','viscoelastic_mount'].includes(id)) {
        const mount=id==='viscoelastic_mount';
        const part=mount?'mount':'pair';
        const selected=await readImport([new File([report],id+'.json')], {chooseChannels: channels => {
          const moving=channels.filter(c=>!c.issue && c.start_s===0 && !c.constant);
          assert.equal(moving.length,id==='self_heating_damper'?5:6);
          assert.equal(moving.find(c=>c.name===part+'.body1.velocity_x_m_s').unit,'m/s');
          return moving.map(c=>c.name);
        }});
        assert.deepEqual(selected.traces.time_s,samples.map(s=>s.time_s));
        for (const {time_s,values:v} of samples) {
          const speed=v[part+'.body0.velocity_x_m_s'];
          assert.ok(Math.abs(speed+v[part+'.body1.velocity_x_m_s'])<1e-12);
          if(mount){
            const energy=2*speed**2+v['mount.connector0.branch0.energy_j']+5*(v['casing.temperature_k']-300);
            assert.ok(Math.abs(energy-0.5*1.69*0.5**2)<1e-9);
          }else if(id==='self_heating_damper'){
            assert.ok(Math.abs(2*speed**2+v['fluid.temperature_k']-302)<1e-9);
          }else{
            assert.ok(Math.abs(speed-Math.exp(-0.7*time_s))<1e-10);
          }
        }
      } else if (id === 'runoff') {
        assert.equal(unit('roof.volume_defect_m3'), 'm³');
        assert.equal(unit('roof.drain.depth_m'), 'm');
        assert.equal(unit('roof.corner.speed_m_s'), 'm/s');
        assert.equal(unit('roof.outlet_m3_s'), 'm³/s');
        // Each sample reports discharge over the step just completed. The
        // rain and inlet deliver 0.45 and 0.50 kg/s for 5 and 3 s respectively.
        let discharged = 0;
        for (const [i,{time_s,values:v}] of samples.entries()) {
          if (i) discharged += (time_s-samples[i-1].time_s)*(v['roof.outlet_m3_s']+v['roof.outfall_m3_s']);
          const supplied = (0.45*Math.min(5,time_s)+0.50*Math.min(3,time_s))/1000;
          assert.ok(Math.abs(v['roof.volume_m3']+discharged-supplied)<1e-12);
        }
        assert.ok(discharged>0 && samples.at(-1).values['roof.drain.depth_m']>0.001);
      } else if (id === 'dirac_capacitors') {
        assert.ok(samples.at(-1).values['capacitor_a.charge_c'] > 2);
        for (const {values:v} of samples.slice(1)) {
          const q = ['a','b','c'].map(p => v[`capacitor_${p}.charge_c`]);
          assert.ok(Math.abs(q.reduce((sum,x) => sum + x, 0) - 2.5) < 1e-10);
          assert.ok(Math.abs(q.reduce((sum,x) => sum + x*x/2, 0) - 2.625) < 1e-10);
        }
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
