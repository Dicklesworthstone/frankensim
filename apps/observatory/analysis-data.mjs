// Native assembly probe exports have their own axes and scalar quantities.
// They never acquire a synthetic clock by entering the Observatory.
import {MAX_BYTES, MAX_POINTS} from './protocol.mjs';
import {readRequirementBudget} from './requirement-data.mjs';

export const ANALYSIS_SCHEMA = 'frankensim.observatory/analysis-v1';
export const PROBE_SCHEMA = 'frankensim.cli.assembly-probe-series.v1';
const kinds = new Set(['transient', 'modal', 'harmonic', 'stationary']);
const MAX_PROBES = 256, MAX_VALUES = 200000;
const object = value => value !== null && typeof value === 'object' && !Array.isArray(value);
const fail = message => { throw new Error(message); };

function text(value, label, maximum) {
  if (typeof value !== 'string' || !value.trim() || value.length > maximum)
    fail(label + ' must contain 1–' + maximum + ' characters.');
  return value;
}

function number(value, label) {
  if (typeof value !== 'number' || !Number.isFinite(value) || Math.abs(value) > 1e100)
    fail(label + ' must be finite with magnitude at most 1e100.');
  return value;
}

function metadataFrom(envelope) {
  const metadata = {};
  if (Object.hasOwn(envelope, 'run')) metadata.run = text(envelope.run, 'Run identifier', 200);
  if (envelope.plan_hash != null) metadata.plan_hash = text(envelope.plan_hash, 'Plan hash', 200);
  if (Object.hasOwn(envelope, 'stages_completed')) {
    if (!Number.isSafeInteger(envelope.stages_completed) || envelope.stages_completed < 0)
      fail('Completed stage count must be a nonnegative safe integer.');
    metadata.stages_completed = envelope.stages_completed;
  }
  return metadata;
}

function notesFor(kind, probes) {
  const axes = {
    transient:'The native export contains no recorded clock. Sample indices preserve source order; elapsed times and probe sampling rates are unavailable.',
    harmonic:'The native export contains no frequency coordinates or phase. Sample indices preserve source order; no frequency or phase is inferred.',
    modal:'Rows preserve the reported mode order. Row numbers do not establish physical mode identity across runs. Eigenvectors and mode shapes are not exported.',
    stationary:'Equilibrium quantities retain their reported labels and units. The residual norm unit SI does not specify a physical dimension.',
  };
  const notes = [
    'Imported numeric probes are Estimate values. Source claims, run identities and ledger hashes have not been authenticated or verified by this viewer.',
    axes[kind],
    'Reported peak is the algebraic maximum of the values. Final is the last reported value.',
  ];
  if (probes.some(probe => !probe.count)) notes.push('Empty probes contain no reported values. No samples have been filled.');
  return notes;
}

export function readAnalysisReport(report, title = 'Imported assembly analysis') {
  if (typeof report !== 'string' || report.length > MAX_BYTES || new TextEncoder().encode(report).length > MAX_BYTES)
    fail('Assembly analysis reports must be UTF-8 JSON of at most 8 MiB.');
  title = text(title, 'Analysis title', 200);
  let raw;
  try { raw = JSON.parse(report); }
  catch { fail('The assembly analysis report is not valid JSON.'); }
  if (!object(raw)) fail('Expected an assembly probe-series or successful native explain report.');

  let series = raw, metadata;
  if (raw.schema === 'frankensim.cli.result.v1') {
    if (raw.command === 'run')
      fail('A native run result contains completion metadata. Export frankensim --json explain <run-id> <ledger.db> to inspect its probe series.');
    if (raw.command !== 'explain' || raw.status !== 'ok')
      fail('Expected a successful native explain report with command explain and status ok.');
    series = raw.probe_series;
    if (!object(series))
      fail('The native explanation contains no probe series. Complete the probe stage and export frankensim --json explain <run-id> <ledger.db>.');
    metadata = metadataFrom(raw);
  }
  if (!object(series) || series.schema !== PROBE_SCHEMA)
    fail('Expected schema ' + PROBE_SCHEMA + ' or a native explain report containing it.');
  if (!kinds.has(series.analysis))
    fail('Unsupported assembly analysis. Choose transient, modal, harmonic or stationary.');
  if (!Array.isArray(series.probes) || series.probes.length > MAX_PROBES)
    fail('An assembly analysis may contain at most 256 probes.');

  let total = 0;
  const probes = series.probes.map((probe, index) => {
    const label = 'Probe ' + (index + 1);
    if (!object(probe)) fail(label + ' must be an object.');
    const name = text(probe.name, label + ' name', 200);
    const kind = text(probe.kind, label + ' kind', 100);
    const unit = text(probe.unit, label + ' unit', 64);
    if (!Number.isSafeInteger(probe.count) || probe.count < 0 || probe.count > MAX_POINTS)
      fail(label + ' count must be an integer from 0 to ' + MAX_POINTS + '.');
    if (!Array.isArray(probe.values) || probe.values.length !== probe.count)
      fail(label + ' count does not match its reported values.');
    total += probe.count;
    if (total > MAX_VALUES) fail('Assembly analysis exceeds the 200,000-value working-set budget.');
    const values = probe.values.map(value => number(value, label + ' value'));
    const final = number(probe.final, label + ' final');
    const peak = number(probe.peak, label + ' peak');
    if (values.length) {
      let maximum = values[0];
      for (const value of values) maximum = Math.max(maximum, value);
      // Native values and summaries use the same round-trip f64 formatting.
      if (final !== values.at(-1)) fail(label + ' final does not match its last reported value.');
      if (peak !== maximum) fail(label + ' peak does not match the algebraic maximum of its reported values.');
    }
    return {name, kind, unit, count:probe.count, final, peak, values};
  });
  const snapshot = {
    schema:ANALYSIS_SCHEMA, title, report,
    source:{
      model:'FrankenSim assembly analysis',
      material:'See the original assembly and its material cards.',
      notes:notesFor(series.analysis, probes),
    },
    analysis:{kind:series.analysis, probes},
    ...(metadata && Object.keys(metadata).length ? {metadata} : {}),
  };
  // The optional assessment cannot make otherwise valid recorded probes
  // disappear. Unsupported or malformed budgets remain in the original report
  // and have a visible reason instead of a manufactured pass/fail assessment.
  try {
    snapshot.budget = readRequirementBudget(raw.schema === 'frankensim.cli.result.v1' ? raw.qoi_budget : null);
    if (snapshot.budget?.requirements.length) snapshot.source.notes.push(
      'Requirement outcomes are imported native assessments with Estimate authority. A reported pass is not independent verification or experimental validation.');
  } catch (error) {
    snapshot.budget = null; snapshot.budgetIssue = error.message;
    snapshot.source.notes.push('Requirement assessment unavailable: ' + error.message);
  }
  return snapshot;
}

export function validateAnalysisSnapshot(raw) {
  if (!object(raw) || raw.schema !== ANALYSIS_SCHEMA) fail('Expected schema ' + ANALYSIS_SCHEMA + '.');
  // A stored projection cannot override its retained source values or metadata.
  return readAnalysisReport(raw.report, text(raw.title, 'Analysis title', 200));
}

export function analysisCSV(snapshot) {
  const {analysis} = validateAnalysisSnapshot(snapshot);
  const quoted = value => '"' + (/^[\u0000-\u0020]*[=+@-]/.test(value) ? "'" + value : value).replaceAll('"', '""') + '"';
  const rows = ['analysis,probe,kind,unit,sample_index,value'];
  for (const probe of analysis.probes) {
    const prefix = [analysis.kind, probe.name, probe.kind, probe.unit].map(quoted).join(',');
    probe.values.forEach((value, index) => {
      rows.push(prefix + ',' + (index + 1) + ',' + (Object.is(value, -0) ? '-0' : String(value)));
    });
  }
  return rows.join('\n') + '\n';
}

export function matchAnalysisProbes(snapshot, baseline) {
  const current = snapshot?.analysis, prior = baseline?.analysis;
  if (!current || !prior || !kinds.has(current.kind) || current.kind !== prior.kind
    || !Array.isArray(current.probes) || !Array.isArray(prior.probes)) return [];
  const index = probes => {
    const found = new Map();
    probes.forEach((probe, position) => {
      if (!object(probe) || [probe.name, probe.kind, probe.unit].some(value => typeof value !== 'string' || !value.trim())
        || /^(SI|unknown|unspecified)$/i.test(probe.unit.trim())) return;
      const key = JSON.stringify([probe.name, probe.kind, probe.unit]);
      found.set(key, found.has(key) ? null : position);
    });
    return found;
  };
  const currentIndex = index(current.probes), baselineIndex = index(prior.probes);
  const matches = [];
  for (const [key, currentIndexValue] of currentIndex) {
    const baselineIndexValue = baselineIndex.get(key);
    if (currentIndexValue != null && baselineIndexValue != null)
      matches.push({currentIndex:currentIndexValue, baselineIndex:baselineIndexValue});
  }
  return matches;
}
