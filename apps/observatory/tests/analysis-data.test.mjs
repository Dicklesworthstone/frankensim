import {test} from 'node:test';
import assert from 'node:assert/strict';
import {
  ANALYSIS_SCHEMA, PROBE_SCHEMA, readAnalysisReport, validateAnalysisSnapshot,
  analysisCSV, matchAnalysisProbes,
} from '../analysis-data.mjs';
import {readImport} from '../import-files.mjs';

// Synthetic transport fixtures exercise data fidelity, not native physics.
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
