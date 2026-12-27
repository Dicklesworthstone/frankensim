import {test} from 'node:test';
import assert from 'node:assert/strict';
import {
  ANALYSIS_SCHEMA, PROBE_SCHEMA, readAnalysisReport, validateAnalysisSnapshot,
  analysisCSV, analysisSignals, assemblyInputs, matchAnalysisProbes, timedReadings, readPlateSensitivity, PROBABILITY_SCHEMA,
} from '../analysis-data.mjs';
import {readImport} from '../import-files.mjs';
import {audioRate} from '../protocol.mjs';

// Synthetic transport fixtures exercise data fidelity, not native physics.
test('G0 plate sensitivity uses only base variance and preserves unclipped effects on import',async()=>{
  // T = air + 2*power. With two reversed pairs the four base values
  // are 306,308,308,306 (sample variance 4/3). Hybrids are 302 and 312.
  const observations=[[6,294],[4,300],[4,294],[6,300],[4,300],[6,294],[6,300],[4,294]]
    .map((parameters,ordinal)=>({ordinal,parameters,value_k:parameters[1]+2*parameters[0],
      run:String(ordinal).repeat(64),project_hash:'a'.repeat(64),qoi_receipt:'b'.repeat(64)}));
  const r={schema:PROBABILITY_SCHEMA,driver:'native-cooling-uncertainty-v1',study_id:'c'.repeat(64),
    authority:'Estimated',method:'sobol-sensitivity',correlation:'independent',seed:'29',unit:'K',
    qoi:'temperature-max',temperature_observation:'native-final-state',statistics:null,failure:null,
    status:'completed',termination:'fixed-sensitivity-design',samples_planned:8,samples_evaluated:8,
    evaluations_attempted:8,observations,sensitivity:{estimator:'jansen-pick-freeze',sampler:'philox',
      parameter_order:['power','ambient'],row_order:'A,B,A_with_B_i_in_parameter_order',
      base_rows_planned:2,completed_rows:2,evaluations_per_row:4,evaluations_planned:8,
      evaluations_accepted:8,partial_row_evaluations:0,unavailable_reason:null,
      estimate:{base_output_std_dev_k:Math.sqrt(4/3),effects:[
        {parameter:'power',parameter_unit:'W',index_unit:'1',first_order:-12.5,total_order:6},
        {parameter:'ambient',parameter_unit:'K',index_unit:'1',first_order:-5,total_order:13.5},
      ]}}};
  const text=JSON.stringify(r,null,2)+'\n';
  let opened;
  assert.equal(await readImport([new File([text],'study.json')],{
    onSensitivity:(raw,result)=>{opened={raw,result};},
    onProbability:()=>assert.fail('A dependent design cannot provide a pass probability'),
  }),null);
  assert.equal(opened.raw,text);
  assert.deepEqual(opened.result,{report:r,complete:true,paused:false});
  for(const edit of [x=>x.observations[6].parameters[1]++,x=>x.observations[3].value_k++,
    x=>x.observations[2].ordinal=1,x=>x.sensitivity.estimate.effects[0].first_order=0,
    x=>x.sensitivity.estimate.effects[1].parameter_unit='W',x=>x.sensitivity.estimate.base_output_std_dev_k=1,
    x=>x.compliance={},x=>x.sensitivity.completed_rows=1]){
    const altered=structuredClone(r);edit(altered);
    assert.throws(()=>readPlateSensitivity(altered),/hybrid|sensitivity/i);
  }
  const flat=structuredClone(r);
  flat.observations.forEach(o=>{o.value_k=300;});
  assert.throws(()=>readPlateSensitivity(flat),/undefined/);
  flat.sensitivity.estimate=null;
  flat.sensitivity.unavailable_reason='zero variance';
  assert.equal(readPlateSensitivity(flat).complete,true);
  r.samples_evaluated=r.evaluations_attempted=r.sensitivity.evaluations_accepted=3;
  r.observations.length=3;
  Object.assign(r.sensitivity,{completed_rows:0,partial_row_evaluations:3});
  r.status='budget-exhausted';r.termination='invocation-sample-budget';
  assert.throws(()=>readPlateSensitivity(r),/unfinished/);
  r.sensitivity.estimate=null;
  assert.equal(readPlateSensitivity(r).paused,true);
  r.termination='wall-budget';
  assert.deepEqual(readPlateSensitivity(r),{report:r,complete:false,paused:false});
});

const probe = (name, values, unit = 'K', kind = 'temperature') => ({
  name, kind, unit, count:values.length, final:values.at(-1) ?? 0,
  peak:values.length ? Math.max(...values) : 0, values,
});
const series = (probes = [probe('body.temperature', [300, 305, 302])], analysis = 'transient') =>
  ({schema:PROBE_SCHEMA, analysis, probes});
const explain = probe_series => ({
  schema:'frankensim.cli.result.v1', command:'explain', status:'ok',
  run:'synthetic-run', plan_hash:'synthetic-unverified-hash', stages_completed:4,
  probe_series,
});
const read = raw => readAnalysisReport(JSON.stringify(raw), 'Synthetic analysis');
const file = (name, contents) => ({name, size:new TextEncoder().encode(contents).length,
  text:async () => contents});

test('assembly inputs explain changed geometry and material conditions from the retained report', () => {
  function panel(area, aging) {
    const component = {part_name:'panel', part_kind:'solid', parameter_sources:[
      {parameter:'thermal_conductivity', value:.0203, dims:[1,1,-3,-1,0,0],
        source:{kind:'matdb_claim',property:'k', receipt_hash:'r', selected_claim:'c',card_hash:'board'}},
      {parameter:'area_over_length',value:area,dims:[1,0,0,0,0,0],source:{kind:'geometry_derived',formula:'A/L'}},
    ], property_receipts:[{receipt_hash:'r',selected_claim:'c',property:'k',query_point:{aging}}]};
    return read({...explain(series()),lowering_receipt:{schema:'frankensim.lowering_receipt.v1',
      body:{assembly_name:'wall', components:[component]}}});
  }
  const current = panel(5,21), before = panel(10,0);
  const [area,k] = assemblyInputs(current, before);
  assert.deepEqual([area.value,area.previous.value,area.unit,area.changed], [5,10,'m',true]);
  assert.match(area.origin, /A\/L/);
  assert.deepEqual([k.unit,k.card,k.changed,k.conditions.aging,k.previous.conditions.aging],
    ['W/(m·K)','board',false,21,0]);
  const restored = validateAnalysisSnapshot({...current,inputs:[{value:200}]});
  assert.deepEqual(assemblyInputs(restored,before), [area,k]);
  const mismatched = read(JSON.parse(current.report.replace('"selected_claim":"c"', '"selected_claim":"other"')));
  assert.equal(assemblyInputs(mismatched)[0].conditions, undefined);
});

test('assembly input comparisons require unambiguous parameters and matching dimensions and assembly', () => {
  const power = {parameter:'value', value:17400, dims:[2,1,-3,0,0,0],
    source:{kind:'declared_assembly_field',field:'history.constant'}};
  const device = (parameters, assembly_name = 'fryer', stages = []) => read({
    ...explain(series()), stages, lowering_receipt:{schema:'frankensim.lowering_receipt.v1',
      body:{assembly_name,sources:[{source_name:'heater',parameter_sources:parameters}]}},
  });
  const normal = device([power]), reduced = device([{...power, value:8700}]);
  const [row] = assemblyInputs(reduced, normal);
  assert.equal(row.unit,'W');
  assert.equal(row.previous.value,17400);
  for (const other of [device([power,power]), device([power],'oven'),
    device([power],'fryer',[{stage:'probe'}]), device([{...power,dims:[0,0,0,1,0,0]}])]) {
    assert.ok(assemblyInputs(reduced,other).every(r => !r.previous));
    assert.ok(assemblyInputs(other,reduced).every(r => !r.previous));
  }
  assert.deepEqual(assemblyInputs(device([null,{...power,dims:['m']},{...power,value:'0'}])), []);
  assert.deepEqual(assemblyInputs(read(series())), []);
});

test('direct assembly reports retain exact source bytes, labels and algebraic summaries', () => {
  const original = series([probe('left.force', [-8, -2, -4], 'N', 'force')]);
  const report = '\n  ' + JSON.stringify(original, null, 2) + '\n';
  const result = readAnalysisReport(report, 'Left support');
  assert.equal(result.schema, ANALYSIS_SCHEMA);
  assert.equal(result.title, 'Left support');
  assert.equal(result.report, report);
  assert.deepEqual(result.analysis, {kind:'transient', probes:original.probes});
  assert.equal(Object.hasOwn(result, 'traces'), false);
  assert.equal(Object.hasOwn(result, 'metadata'), false);
  assert.ok(result.source.notes.some(note => /no recorded clock/i.test(note)));
  assert.ok(result.source.notes.some(note => /Estimate/.test(note) && /not.*verified/.test(note)));
});

test('all four native analyses retain their own scalar data without a fabricated axis', () => {
  const fixtures = [
    series([probe('body.temperature', [300, 301])], 'transient'),
    series([probe('modal.frequency_hz', [2, 7], 'Hz', 'modal-spectrum')], 'modal'),
    series([probe('harmonic.transfer_magnitude', [1, 4, 2], '1', 'harmonic-response')], 'harmonic'),
    series([probe('stationary.residual_norm', [.0001], 'SI', 'stationary-equilibrium')], 'stationary'),
  ];
  for (const input of fixtures) {
    const result = read(input);
    assert.deepEqual(result.analysis, {kind:input.analysis, probes:input.probes});
    assert.equal(Object.hasOwn(result.analysis, 'time_s'), false);
    assert.equal(Object.hasOwn(result.analysis, 'frequency_hz'), false);
  }
  assert.ok(read(fixtures[1]).source.notes.some(note => /mode identity/.test(note)));
  assert.ok(read(fixtures[2]).source.notes.some(note => /no frequency/.test(note)));
});

test('independent transient clocks keep shortened steps and microphone endpoints across reopen and CSV', () => {
  const field = {...probe('x', [0, 4, 5], 'm', 'field-quantity'), time_s:[0, .001, .00125]};
  const mic = {...probe('mic', [-3, 2], 'Pa', 'microphone'), time_s:[1/24000, 2/24000]};
  const event = probe('crossing', [.0005], 's', 'timing');
  const original = series([field, mic, event]), result = read(explain(original));
  assert.deepEqual(validateAnalysisSnapshot(result).analysis.probes, original.probes);
  const csv = analysisCSV(result).trim().split('\n');
  assert.ok(csv[0].endsWith('sample_index,value,time_s'));
  assert.ok(csv[3].endsWith(',3,5,0.00125'));
  assert.ok(csv[4].endsWith(',1,-3,' + 1/24000));
  assert.ok(csv[6].endsWith(',1,0.0005,'));
  for (const time_s of [null, [0], [0, 0, 1], [0, 2, 1], [0, null, 1], [0, 1, 1e101]])
    assert.throws(() => read(series([{...field, time_s}])), /time/);
  assert.throws(() => read(series([{...event, time_s:[0]}])), /Timing events/);
});

test('time report retains the first high and low, including narrow excursions and independent clocks', () => {
  const values=Array(4097).fill(300);
  values[2901]=357; values[2902]=259; values[3800]=357; values[3900]=259;
  const p={...probe('skin',values,'K','thermocouple'),time_s:values.map((_,i)=>i*.25)};
  p.time_s[4096]=1023.8;
  const fixed={...probe('base',[12,12],'Pa','field-quantity'),time_s:[3,4]};
  const old={...probe('skin',[351,302,293],'K','thermocouple'),time_s:[0,7,8.5]};
  const sound={...probe('speaker',[1,2],'Pa','microphone'),time_s:[0,.01]};
  const current=read(series([sound,p,fixed,probe('untimed',[2,3],'K','thermocouple')]));
  const rows=timedReadings(current,read(series([old])));
  assert.equal(rows.length,2);
  assert.deepEqual(rows[0].maximum,{index:2901,time_s:725.25,value:357});
  assert.deepEqual(rows[0].minimum,{index:2902,time_s:725.5,value:259});
  assert.equal(rows[0].last.time_s,1023.8);
  assert.equal(rows[0].pinned.maximum.time_s,0);
  assert.equal(rows[0].pinned.minimum.time_s,8.5);
  assert.deepEqual(rows[1].maximum,rows[1].minimum);
  assert.equal(timedReadings(current,read(series([old,old])))[0].pinned,undefined);
  assert.deepEqual(timedReadings(read(series([sound]))),[]);
  assert.deepEqual(timedReadings(read(series([old],'stationary'))),[]);
});

test('signal view keeps exact interior times, selected channel first, and microphone-only audio', async () => {
  const time_s = [0, 1/48000, 2/48000];
  const mic = {...probe('near', [0, -.1, .05], 'Pa', 'microphone'), time_s};
  const field = {...probe('cell', [90000, 89999, 89998], 'Pa', 'field-quantity'), time_s};
  const other = {...mic, name:'different', time_s:[0, 1/50000, 2/48000]};
  const result = read(explain(series([field, other, mic, probe('old', [1, 2, 3])])));
  const original = result.report;
  const signals = await analysisSignals(result, 2);
  assert.deepEqual(signals.traces.time_s, time_s);
  assert.deepEqual(signals.traces.series.map(s => s.label), ['near', 'cell']);
  assert.deepEqual(signals.traces.series[1].values, field.values);
  assert.equal(audioRate(signals), 48000);
  assert.equal(audioRate(signals, signals.traces.series[1]), null);
  await assert.rejects(analysisSignals(result, 3), /clock/);
  assert.equal(result.report, original);
  const many = read(series(Array.from({length:13}, (_,i) => ({...mic, name:'mic' + i}))));
  assert.equal(await analysisSignals(many, 0, () => null), null);
  const picked = await analysisSignals(many, 0, channels => [channels[12].name]);
  assert.deepEqual(picked.traces.series.map(s => s.label), ['mic12']);
});

test('harmonic coordinates keep repeated, nonuniform frequencies and signed phase through reopen and CSV', () => {
  const p = {...probe('harmonic.transfer_magnitude', [4, 2, 4], 's', 'harmonic-response'),
    frequency_hz:[2, 0.25, 2], phase_rad:[-3, 3.1, -3]};
  const result = read(explain(series([p], 'harmonic')));
  assert.deepEqual(result.analysis.probes[0], p);
  result.analysis.probes[0].frequency_hz[1] = 99;
  assert.deepEqual(validateAnalysisSnapshot(result).analysis.probes[0], p);
  const csv = analysisCSV(result).trim().split('\n');
  assert.match(csv[0], /sample_index,value,frequency_hz,phase_rad$/);
  assert.deepEqual(csv.slice(1).map(line => line.split(',').slice(-4).map(Number)),
    [[1,4,2,-3],[2,2,0.25,3.1],[3,4,2,-3]]);
  for (const invalid of [{frequency_hz:[]}, {phase_rad:null}, {frequency_hz:[0,1,2]},
    {phase_rad:[1,2,4]}, {phase_rad:['1',2,3]}]) {
    assert.throws(() => read(series([{...p, ...invalid}], 'harmonic')), /frequency|frequencies|phase/i);
  }
});

test('successful native explain envelopes preserve provenance without promoting source claims', () => {
  const envelope = {...explain(series()), claim:'untrusted synthetic claim', receipt:{authority:'Certified'}};
  const report = JSON.stringify(envelope, null, 2) + '\n';
  const result = readAnalysisReport(report, 'Explain output');
  assert.equal(result.report, report);
  assert.deepEqual(result.metadata, {
    run:'synthetic-run', plan_hash:'synthetic-unverified-hash', stages_completed:4,
  });
  assert.deepEqual(result.analysis.probes, envelope.probe_series.probes);
  assert.equal(Object.hasOwn(result, 'claim'), false);
  assert.equal(Object.hasOwn(result.metadata, 'receipt'), false);
  assert.ok(result.source.notes.some(note => /not.*authenticated/.test(note)));
});

test('an explanation can retain all probe readings without a final report stage', () => {
  const stages = ['admit', 'lower', 'plan', 'run', 'probe'].map(stage => ({stage}));
  const envelope = {...explain(series()), stages, stages_completed:stages.length};
  const retained = read(envelope);
  assert.equal(retained.metadata.missingReport, true);
  assert.match(retained.source.model, /Partial run/);
  assert.deepEqual(retained.analysis.probes, envelope.probe_series.probes);
  const restored = validateAnalysisSnapshot({...retained, metadata:{}});
  assert.deepEqual(restored, retained);
  const complete = read({...envelope, stages:[...stages, {stage:'report'}], stages_completed:6});
  assert.equal(complete.metadata.missingReport, undefined);
  assert.doesNotMatch(complete.source.model, /Partial run/);
});

test('empty native probes keep zero fallbacks without inventing measured samples', () => {
  const empty = read(series([probe('not.sampled', [], 'W', 'heat-rate')]));
  assert.deepEqual(empty.analysis.probes[0], {
    name:'not.sampled', kind:'heat-rate', unit:'W', count:0, final:0, peak:0, values:[],
  });
  assert.equal(analysisCSV(empty), 'analysis,probe,kind,unit,sample_index,value\n');
  assert.ok(empty.source.notes.some(note => /no reported values/i.test(note)));
  assert.deepEqual(read(series([])).analysis.probes, []);
});

test('counts, finite values and exact final/maximum summaries must agree', () => {
  const input = series([probe('force', [-8, -2, -4], 'N', 'force')]);
  const changed = patch => read({...input, probes:[{...input.probes[0], ...patch}]});
  assert.throws(() => changed({count:2}), /count.*match/);
  assert.throws(() => changed({count:3.5}), /count.*integer/);
  for (const value of [null, '1', 1e101]) {
    assert.throws(() => changed({values:[-8, value, -4]}), /finite.*1e100/);
  }
  const overflow = JSON.stringify(series([probe('overflow', [0])])).replace('"values":[0]', '"values":[1e309]');
  assert.throws(() => readAnalysisReport(overflow), /finite/);
  assert.throws(() => changed({final:-2}), /final.*last reported/);
  assert.throws(() => changed({peak:8}), /algebraic maximum/);
  assert.throws(() => changed({peak:-2 + Number.EPSILON}), /algebraic maximum/);
  assert.throws(() => changed({final:null}), /final.*finite/);
  assert.deepEqual(read(series([probe('bounded', [-1e100, 1e100])])).analysis.probes[0].values, [-1e100, 1e100]);
});

test('unrecognized or unsuccessful reports and malformed explain metadata are refused', () => {
  assert.throws(() => read({...series(), schema:'unrecognized'}), /schema/);
  assert.throws(() => read({...series(), analysis:'imaginary-analysis'}), /Unsupported assembly analysis/);
  assert.throws(() => read({...explain(series()), status:'error'}), /successful native explain/);
  assert.throws(() => read({...explain(series()), command:'inspect'}), /successful native explain/);
  assert.throws(() => read({...explain(series()), probe_series:null}), /no probe series/);
  assert.throws(() => read({...explain(series()), stages_completed:-1}), /nonnegative safe integer/);
  assert.throws(() => read({...explain(series()), run:''}), /Run identifier/);
  assert.throws(() => read({...explain(series()), plan_hash:'x'.repeat(201)}), /Plan hash/);
});

test('report bytes, probe count, per-probe count and aggregate values have admission bounds', () => {
  const tooManyBytes = JSON.stringify({...series([]), note:'é'.repeat(4 * 1024 * 1024)});
  assert.ok(tooManyBytes.length < 8 * 1024 * 1024);
  assert.throws(() => readAnalysisReport(tooManyBytes), /8 MiB/);
  assert.throws(() => read(series(Array.from({length:257}, (_, i) => probe('empty.' + i, [])))), /256 probes/);
  assert.throws(() => read(series([probe('long', Array(32769).fill(0))])), /32768/);
  const overBudget = Array.from({length:7}, (_, i) => probe('dense.' + i, Array(30000).fill(0)));
  assert.throws(() => read(series(overBudget)), /200,000-value/);
});

test('saved snapshots derive all data and metadata again from the retained report', () => {
  const accepted = read(explain(series()));
  const forged = {...accepted, title:'My comparison',
    source:{model:'forged', material:'forged', notes:['Certified']},
    analysis:{kind:'modal', probes:[probe('invented', [999], 'Hz', 'modal-spectrum')]},
    metadata:{run:'forged-run', plan_hash:'forged-hash', stages_completed:999},
  };
  const clean = validateAnalysisSnapshot(forged);
  assert.deepEqual(clean, readAnalysisReport(accepted.report, 'My comparison'));
  assert.equal(clean.report, accepted.report);
  assert.equal(forged.analysis.kind, 'modal');
  assert.throws(() => validateAnalysisSnapshot({...accepted, report:'{}'}), /schema/);
  assert.throws(() => validateAnalysisSnapshot({...accepted, report:undefined}), /8 MiB/);
});

test('CSV includes every reported scalar with native ordinals and safe text quoting', () => {
  const result = read(series([
    probe('load, "left"', [-4, 2], 'N', 'force'),
    probe('=SUM(1,2)', [9], '@unit', '+kind'),
    probe(' -probe', [7], '1', 'dimensionless'),
    probe('empty', [], 'W', 'heat-rate'),
  ], 'stationary'));
  assert.equal(analysisCSV(result), [
    'analysis,probe,kind,unit,sample_index,value',
    '"stationary","load, ""left""","force","N",1,-4',
    '"stationary","load, ""left""","force","N",2,2',
    '"stationary","\'=SUM(1,2)","\'+kind","\'@unit",1,9',
    '"stationary","\' -probe","dimensionless","1",1,7',
    '',
  ].join('\n'));
  const forged = {...result, analysis:{kind:'transient', probes:[probe('fake', [999])]}};
  assert.equal(analysisCSV(forged), analysisCSV(result));
});

test('comparison matches exact probe identities in current order without requiring equal counts', () => {
  const current = read(series([
    probe('hot', [300, 301]), probe('cold', [280]),
    probe('transfer', [1, 2], '1', 'harmonic-response'), probe(' hot', [304]),
  ]));
  const baseline = read(series([
    probe('cold', [279, 278, 277]), probe('hot', [302]),
    probe('transfer', [3], '1', 'modal-spectrum'), probe('hot', [4], 'Pa'),
    probe('hot', [5], 'k'),
  ]));
  const before = structuredClone([current, baseline]);
  assert.deepEqual(matchAnalysisProbes(current, baseline), [
    {currentIndex:0, baselineIndex:1}, {currentIndex:1, baselineIndex:0},
  ]);
  assert.deepEqual([current, baseline], before);
});

test('ambiguous, unspecified and cross-analysis probes never acquire an inferred correspondence', () => {
  const common = [probe('safe', [1], '1'), probe('duplicate-current', [2]),
    probe('duplicate-baseline', [3]), ...['SI', 'unknown', 'unspecified', ' si '].map(unit => probe(unit, [4], unit))];
  const current = read(series([...common, probe('duplicate-current', [5])]));
  const baseline = read(series([...common, probe('duplicate-baseline', [6])]));
  assert.equal(current.analysis.probes.length, 8);
  assert.deepEqual(matchAnalysisProbes(current, baseline), [{currentIndex:0, baselineIndex:0}]);
  assert.deepEqual(matchAnalysisProbes(current, read(series(common, 'modal'))), []);
  const blank = {analysis:{kind:'transient', probes:[probe('blank', [1], ' ')]}};
  assert.deepEqual(matchAnalysisProbes(blank, blank), []);
  assert.deepEqual(matchAnalysisProbes(read(series([])), current), []);
  assert.deepEqual(matchAnalysisProbes(current, null), []);
});

test('browser file import accepts direct, explain and saved analysis reports without changing the source', async () => {
  const directText = JSON.stringify(series(), null, 2) + '\n';
  const direct = await readImport([file('assembly-probes.json', directText)]);
  assert.deepEqual(direct, readAnalysisReport(directText, 'assembly-probes.json'));
  const explainText = '\n' + JSON.stringify(explain(series([], 'modal')), null, 2);
  const explained = await readImport([file('native-explain.json', explainText)]);
  assert.deepEqual(explained, readAnalysisReport(explainText, 'native-explain.json'));
  const saved = {...direct, title:'Saved analysis title'};
  assert.deepEqual(await readImport([file('renamed-export.json', JSON.stringify(saved))]), saved);
});

test('browser file import rejects run metadata and explanations without measured probe payloads', async () => {
  const metadataOnly = {schema:'frankensim.cli.result.v1', command:'run', status:'ok',
    run:'synthetic-run', plan_hash:'synthetic-hash', stages_completed:4};
  await assert.rejects(readImport([file('run.json', JSON.stringify(metadataOnly))]), /explain.*ledger\.db/);
  await assert.rejects(readImport([file('explain.json', JSON.stringify({...metadataOnly, command:'explain'}))]), /no probe series/);
});
