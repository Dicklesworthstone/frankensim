import {test} from 'node:test';
import assert from 'node:assert/strict';
import {QOI_SCHEMA, readRequirementBudget, requirementCSV, compareRequirementBudgets} from '../requirement-data.mjs';
import {RequirementResults} from '../requirement-ui.mjs';
import {PROBE_SCHEMA, readAnalysisReport, validateAnalysisSnapshot} from '../analysis-data.mjs';

// Synthetic wire-format fixtures follow assembly_run/budget.rs. They are not
// native simulations or evidence that any physical requirement has been met.
const termKinds = ['roundoff', 'solver-algebraic', 'discretization', 'geometry',
  'parameters', 'boundary-conditions', 'model-form', 'measurement'];
function requirement(id, outcome = 'pass', unknown = false) {
  const terms = termKinds.map((kind, i) => ({kind,
    state:i === 0 ? 'negligible' : unknown && i === 4 ? 'no-data' : 'measured',
    value:i === 0 ? 0 : unknown && i === 4 ? null : .5,
    reason:'Synthetic term description for ' + kind, owner:'synthetic-owner',
  }));
  return {id, probe:'hot.temperature', stat:'max', qoi:'hot.temperature.max', unit:'K',
    relation:'at-most', limit:310, nominal:300, nominal_margin:10, outcome,
    budget_hash:'synthetic-unverified-budget-hash', decision_headroom:unknown ? 6.5 : null,
    unmeasured_terms:unknown ? ['parameters'] : [], terms};
}
const budget = (requirements = [requirement('temperature.limit')], extra_runs = []) =>
  ({schema:QOI_SCHEMA, wall_budget_s:5, requirements, extra_runs});
const rerun = (label, status) => ({kind:label, label, dt_s:.005, rel_tol:1e-10,
  mono_tol:1e-10, steps:status === 'ok' ? 20 : 0, status,
  detail:'Synthetic rerun ' + status, wall_s_metric:'driver.budget.' + label + '.wall_s',
  ...(status === 'budget_exceeded' ? {} : {wall_s:.125}),
});
const probes = {schema:PROBE_SCHEMA, analysis:'transient', probes:[{
  name:'hot.temperature', kind:'temperature', unit:'K', count:3,
  final:300, peak:300, values:[298, 299, 300],
}]};
const envelope = qoi_budget => ({schema:'frankensim.cli.result.v1', command:'explain',
  status:'ok', run:'synthetic-run', probe_series:probes,
  ...(qoi_budget === undefined ? {} : {qoi_budget}),
});

test('requirement outcomes remain reported pass, fail or indeterminate despite nominal margin', () => {
  // Deliberately keep the same favorable nominal margin for all outcomes: this
  // reader must not replace the source verdict with a nominal-only decision.
  const source = budget([requirement('passed', 'pass'), requirement('failed', 'fail'),
    requirement('uncertain', 'indeterminate', true)]);
  const before = structuredClone(source);
  const parsed = readRequirementBudget(source);
  assert.deepEqual(parsed.requirements.map(r => [r.outcome, r.nominal_margin]),
    [['pass', 10], ['fail', 10], ['indeterminate', 10]]);
  assert.deepEqual(parsed, source);
  assert.deepEqual(source, before);
});

test('all eight uncertainty terms retain units, owners, reasons and explicit unknown values', () => {
  const source = budget([requirement('unknown.material', 'indeterminate', true)]);
  const req = readRequirementBudget(source).requirements[0];
  assert.deepEqual(req.terms.map(term => term.kind), termKinds);
  assert.equal(req.unit, 'K');
  assert.deepEqual(req.terms, source.requirements[0].terms);
  assert.deepEqual(req.unmeasured_terms, ['parameters']);
  assert.equal(req.terms[0].state, 'negligible');
  assert.equal(req.terms[0].value, 0);
  assert.equal(req.terms[1].state, 'measured');
  assert.equal(req.terms[1].value, .5);
  assert.equal(req.terms[4].state, 'no-data');
  assert.equal(req.terms[4].value, null);
  assert.equal(req.decision_headroom, 6.5);
});

test('G0 pass and fail cannot coexist with missing uncertainty, even when the missing list matches', () => {
  for (const outcome of ['pass', 'fail']) {
    const partial = budget([{...requirement('temperature.limit', outcome, true), decision_headroom:null}]);
    assert.throws(() => readRequirementBudget(partial), /unmeasured.*indeterminate/);
    assert.throws(() => requirementCSV(partial), /unmeasured.*indeterminate/);
  }
});

test('absent or empty requirement budgets never fabricate a passing requirement', () => {
  assert.equal(readRequirementBudget(undefined), null);
  assert.equal(readRequirementBudget(null), null);
  assert.deepEqual(readRequirementBudget(budget([])).requirements, []);
  const direct = readAnalysisReport(JSON.stringify(probes), 'Synthetic probes');
  const explained = readAnalysisReport(JSON.stringify(envelope()), 'Synthetic explanation');
  assert.equal(direct.budget ?? null, null);
  assert.equal(explained.budget ?? null, null);
  assert.equal(direct.budgetIssue ?? null, null);
  assert.equal(explained.budgetIssue ?? null, null);
});

test('a known product tolerance survives missing measurement uncertainty and CSV export', () => {
  const source = budget([requirement('board','indeterminate',true)]);
  const term = source.requirements[0].terms.find(t=>t.kind==='parameters');
  term.source_uncertainty = {state:'no-data',value:null,reason:'Unstated'};
  term.product_tolerance = {state:'measured',value:0.125,reason:'Supplier tolerance'};
  const parsed = readAnalysisReport(JSON.stringify(envelope(source)),'Board').budget;
  assert.deepEqual(parsed,source);
  assert.ok(requirementCSV(parsed).includes('"no-data",,"Unstated","measured",0.125,"Supplier tolerance"'));
  term.product_tolerance.value = -2;
  assert.throws(()=>readRequirementBudget(source),/nonnegative/);
  delete term.product_tolerance;
  assert.throws(()=>readRequirementBudget(source),/product_tolerance/);
});

test('successful, refused and budget-exceeded reruns preserve their original diagnostics', () => {
  const extra = [rerun('step_halving', 'ok'), rerun('solver_tight', 'refused'),
    rerun('parameter_corner', 'budget_exceeded')];
  const parsed = readRequirementBudget(budget([], extra));
  assert.deepEqual(parsed.extra_runs, extra);
  assert.equal(parsed.extra_runs[1].detail, 'Synthetic rerun refused');
  assert.equal(parsed.extra_runs[2].steps, 0);
  assert.equal(Object.hasOwn(parsed.extra_runs[2], 'wall_s'), false);
  assert.equal(parsed.wall_budget_s, 5);
});

test('malformed term states, duplicate kinds, unknown lists and numeric fields are refused', () => {
  const changed = mutate => {
    const source = budget([requirement('unknown.material', 'indeterminate', true)]);
    mutate(source);
    return () => readRequirementBudget(source);
  };
  assert.throws(changed(source => { source.schema = 'unrecognized'; }));
  assert.throws(changed(source => { source.requirements[0].terms.pop(); }));
  assert.throws(changed(source => { source.requirements[0].terms[1].kind = 'roundoff'; }));
  assert.throws(changed(source => { source.requirements[0].terms[0].value = .1; }));
  assert.throws(changed(source => { source.requirements[0].terms[4].value = 0; }));
  assert.throws(changed(source => { source.requirements[0].terms[1].value = -1; }));
  assert.throws(changed(source => { source.requirements[0].unmeasured_terms = []; }));
  assert.throws(changed(source => { source.requirements[0].nominal = Infinity; }));
  assert.throws(changed(source => { source.requirements[0].limit = 1e101; }));
  assert.throws(changed(source => { source.requirements[0].decision_headroom = -1; }));
});

test('requirement and rerun collections are admitted only within their working-set limits', () => {
  const requirements = Array.from({length:256}, (_, i) => requirement('limit.' + i));
  const extra = Array.from({length:1024}, (_, i) => rerun('corner.' + i, 'budget_exceeded'));
  assert.equal(readRequirementBudget(budget(requirements)).requirements.length, 256);
  assert.equal(readRequirementBudget(budget([], extra)).extra_runs.length, 1024);
  assert.throws(() => readRequirementBudget(budget([...requirements, requirement('too.many')])));
  assert.throws(() => readRequirementBudget(budget([], [...extra, rerun('extra', 'budget_exceeded')])));
});

test('native explain import retains the budget and exact report without authenticating claims', () => {
  const qoi = budget([requirement('uncertain', 'indeterminate', true)], [rerun('solver_tight', 'refused')]);
  const report = '\n' + JSON.stringify({...envelope(qoi), claim:'Certified'}, null, 2) + '\n';
  const snapshot = readAnalysisReport(report, 'Requirements');
  assert.equal(snapshot.report, report);
  assert.deepEqual(snapshot.budget, qoi);
  assert.deepEqual(snapshot.analysis.probes, probes.probes);
  assert.equal(snapshot.budgetIssue ?? null, null);
  assert.ok(snapshot.source.notes.some(note => /not.*authenticated/.test(note)));
  assert.equal(Object.hasOwn(snapshot, 'claim'), false);
});

test('malformed optional budgets report a problem while preserving usable nominal probes', () => {
  const malformed = [
    {...budget(), schema:'unknown-budget-schema'},
    {...budget(), requirements:null},
    budget([{...requirement('incomplete'), terms:[]}]),
  ];
  for (const qoi of malformed) {
    const report = JSON.stringify(envelope(qoi), null, 2);
    const snapshot = readAnalysisReport(report, 'Partial native report');
    assert.equal(snapshot.report, report);
    assert.deepEqual(snapshot.analysis.probes, probes.probes);
    assert.equal(snapshot.budget ?? null, null);
    assert.equal(typeof snapshot.budgetIssue, 'string');
    assert.ok(snapshot.budgetIssue.length > 0);
  }
});

test('snapshot validation rederives requirement outcomes and CSV from the original report', () => {
  const report = JSON.stringify(envelope(budget([requirement('uncertain', 'indeterminate', true)])));
  const original = readAnalysisReport(report, 'Original');
  const forged = {...original, title:'Saved title', budgetIssue:'forged warning',
    budget:budget([requirement('forged.pass', 'pass')])};
  const restored = validateAnalysisSnapshot(forged);
  assert.deepEqual(restored, readAnalysisReport(report, 'Saved title'));
  assert.equal(restored.budget.requirements[0].outcome, 'indeterminate');
  assert.equal(requirementCSV(restored.budget), requirementCSV(original.budget));
  const withoutSourceBudget = {...original, report:JSON.stringify(envelope())};
  assert.equal(validateAnalysisSnapshot(withoutSourceBudget).budget ?? null, null);
});

test('requirement CSV quotes formulas and preserves precise scalars, unknown blanks and zero bounds', () => {
  const req = {...requirement('=SUM(1,2)', 'indeterminate', true),
    probe:'+probe', stat:'final', unit:'N', relation:'at-least',
    limit:.12345678901234566, nominal:1.0000000000000002,
    nominal_margin:.8765432109876545, decision_headroom:1.234567890123456e-19};
  req.terms[0].reason = 'quoted, "reason"';
  req.terms[0].owner = '@claimed-owner';
  req.terms[4].reason = ' -unknown';
  const rows = requirementCSV(readRequirementBudget(budget([req]))).trimEnd().split('\n');
  assert.equal(rows.length, 9);
  assert.equal(rows[0], 'requirement,probe,stat,unit,relation,limit,nominal,nominal_margin,outcome,decision_headroom,term,state,term_value,reason,owner');
  assert.equal(rows[1], '"\'=SUM(1,2)","\'+probe","final","N","at-least",0.12345678901234566,1.0000000000000002,0.8765432109876545,"indeterminate",1.234567890123456e-19,"roundoff","negligible",0,"quoted, ""reason""","\'@claimed-owner"');
  assert.ok(rows[5].includes('"parameters","no-data",,"\' -unknown"'));
  assert.ok(requirementCSV(budget()).includes('"pass",,"roundoff","negligible",0,'));
});

const assessment = (...requirements) =>
  readAnalysisReport(JSON.stringify(envelope(budget(requirements))), 'Assembly');

test('pinned requirement comparison retains verdicts and signed margin change under an identical limit', () => {
  const previous = requirement('hot', 'pass');
  const current = {...requirement('hot', 'indeterminate', true), nominal:304, nominal_margin:6};
  const {rows, reason} = compareRequirementBudgets(assessment(current), assessment(previous));
  assert.equal(reason, null);
  assert.deepEqual(rows.map(r => [r.id, r.status, r.before.outcome, r.after.outcome, r.marginChange]),
    [['hot', 'matched', 'pass', 'indeterminate', -4]]);
  assert.equal(rows[0].after.terms.find(t => t.kind === 'parameters').value, null);
  assert.equal(rows[0].before.terms.find(t => t.kind === 'parameters').value, .5);
});

test('changed definitions, one-sided requirements and repeated identifiers cannot contribute numerical differences', () => {
  const previous = requirement('hot');
  for (const [field, value] of Object.entries({probe:'cold', stat:'min', qoi:'other', unit:'degC', relation:'at-least', limit:305})) {
    const {rows} = compareRequirementBudgets(assessment({...previous, [field]:value}, requirement('new')), assessment(requirement('old'), previous));
    assert.deepEqual(rows.map(r => [r.id, r.status, r.marginChange]), [
      ['hot', 'definition-changed', null], ['new', 'current-only', null], ['old', 'baseline-only', null]]);
    assert.deepEqual(rows[0].changedFields, [field]);
  }
  for (const [a, b] of [[assessment(previous, previous), assessment(previous)], [assessment(previous), assessment(previous, previous)]]) {
    const {rows} = compareRequirementBudgets(a, b);
    assert.equal(rows[0].status, 'ambiguous');
    assert.equal(rows[0].marginChange, null);
  }
  const unspecified = assessment({...previous, unit:'SI'});
  assert.equal(compareRequirementBudgets(unspecified, unspecified).rows[0].status, 'unspecified-unit');
});

test('missing assessments and different analyses stay distinct from two empty assessments', () => {
  const full = assessment(requirement('hot'));
  for (const [a, b] of [[full, {...full, budget:null}], [{...full, budget:null}, full],
    [full, {...full, analysis:{kind:'stationary'}}]]) {
    const {reason, rows} = compareRequirementBudgets(a, b);
    assert.ok(reason);
    assert.deepEqual(rows, []);
  }
  assert.deepEqual(compareRequirementBudgets(assessment(), assessment()), {reason:null, rows:[]});
});

test('comparison table pages all requirements and clears previous results when the pin changes', () => {
  const panel = Object.create(RequirementResults.prototype);
  const parts = ['comparison', 'compare-summary', 'compare-table', 'compare-navigation',
    'compare-page', 'compare-prev', 'compare-next'];
  panel.parts = Object.fromEntries(parts.map(name => [name, {}]));
  panel.makeTable = (table, headers, rows) => { table.rows = rows; };
  panel.outcome = value => value;
  const previous = Array.from({length:26}, (_, i) => requirement('limit.' + i, 'pass'));
  const current = previous.map((r, i) => ({...r, nominal_margin:8,
    outcome:'indeterminate', limit:i === 1 ? 307 : r.limit}));
  panel.baseline = {snapshot:assessment(...previous)};
  panel.comparison = compareRequirementBudgets(assessment(...current), panel.baseline.snapshot);
  panel.comparePage = 0;
  panel.renderComparison();
  const table = panel.parts['compare-table'];
  assert.equal(table.rows.length, 24);
  assert.deepEqual(table.rows[0], ['limit.0', 'Same definition', 'pass', 'indeterminate', '-2 K']);
  assert.deepEqual(table.rows[1], ['limit.1', 'limit: 310 → 307', 'pass', 'indeterminate', '—']);
  panel.comparePage = 1;
  panel.renderComparison();
  assert.equal(table.rows.length, 2);
  assert.equal(panel.parts['compare-next'].disabled, true);
  panel.comparison = compareRequirementBudgets(assessment(), {budget:null});
  panel.renderComparison();
  assert.equal(table.hidden, true);
  panel.comparison = null;
  panel.renderComparison();
  assert.equal(panel.parts.comparison.hidden, true);
});
