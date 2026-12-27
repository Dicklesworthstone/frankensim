// Native assembly probe exports have their own axes and scalar quantities.
// They never acquire a synthetic clock by entering the Observatory.
import {MAX_BYTES, MAX_POINTS, SCHEMA, validateSnapshot} from './protocol.mjs';
import {readRequirementBudget} from './requirement-data.mjs';

export const ANALYSIS_SCHEMA = 'frankensim.observatory/analysis-v1';
export const PROBE_SCHEMA = 'frankensim.cli.assembly-probe-series.v1';
export const PROBABILITY_SCHEMA = 'frankensim.cli.native-uncertainty-result.v1';
const kinds = new Set(['transient', 'modal', 'harmonic', 'stationary']);
const MAX_PROBES = 256, MAX_VALUES = 200000;
const object = value => value !== null && typeof value === 'object' && !Array.isArray(value);
const fail = message => { throw new Error(message); };

// Only the two independently drawn base values per row estimate variance.
// The two hybrids change one physical coordinate apiece.
export function readPlateSensitivity(r) {
  const hash=x=>typeof x==='string' && /^[a-f0-9]{64}$/.test(x);
  const s=r?.sensitivity,n=r?.samples_evaluated,planned=r?.samples_planned;
  const complete=r?.status==='completed' && r.termination==='fixed-sensitivity-design';
  const paused=r?.status==='budget-exhausted' && r.termination==='invocation-sample-budget';
  const expired=r?.status==='budget-exhausted' && r.termination==='wall-budget';
  if(r?.schema!==PROBABILITY_SCHEMA || r.driver!=='native-cooling-uncertainty-v1' ||
      r.method!=='sobol-sensitivity' || r.correlation!=='independent' || r.authority!=='Estimated' ||
      r.qoi!=='temperature-max' || r.temperature_observation!=='native-final-state' || r.unit!=='K' ||
      !hash(r.study_id) || r.statistics!==null || r.failure!==null || r.compliance || r.mean_control || r.qmc ||
      !(complete || paused || expired) || !Number.isInteger(planned) || planned<8 || planned>256 || planned%4 ||
      !Number.isInteger(n) || n<0 || n>planned || complete!==(n===planned) || r.evaluations_attempted!==n ||
      !Array.isArray(r.observations) || r.observations.length!==n ||
      s?.estimator!=='jansen-pick-freeze' || s.sampler!=='philox' ||
      JSON.stringify(s.parameter_order)!=='["power","ambient"]' || s.row_order!=='A,B,A_with_B_i_in_parameter_order' ||
      s.evaluations_per_row!==4 || s.base_rows_planned!==planned/4 || s.evaluations_planned!==planned ||
      s.evaluations_accepted!==n || s.completed_rows!==Math.floor(n/4) || s.partial_row_evaluations!==n%4)
    fail('Expected a matching native power and ambient temperature sensitivity design.');
  const rows=r.observations,bases=[];
  for(const [i,o] of rows.entries()){
    if(o?.ordinal!==i || ![o.run,o.project_hash,o.qoi_receipt].every(hash) || !Number.isFinite(o.value_k) ||
        !Array.isArray(o.parameters) || o.parameters.length!==2 || !o.parameters.every(Number.isFinite))
      fail('Invalid native sensitivity observation.');
    const slot=i%4;
    if(slot<2)bases.push(o.value_k);
    else {
      const a=rows[i-slot].parameters,b=rows[i-slot+1].parameters;
      if(o.parameters.some((x,k)=>x!==(k===slot-2?b[k]:a[k])))
        fail('A hybrid must replace only its declared input.');
    }
  }
  const result={report:r,complete,paused};
  if(!complete){
    if(s.estimate!==null || s.unavailable_reason!==null)fail('An unfinished study cannot report effects.');
    return result;
  }
  if(bases.every(x=>x===bases[0])){
    if(s.estimate!==null || typeof s.unavailable_reason!=='string' || !s.unavailable_reason.includes('variance'))
      fail('Constant base temperatures have undefined effects.');
    return result;
  }
  const mean=bases.reduce((a,b)=>a+b,0)/bases.length;
  const variance=bases.reduce((a,x)=>a+(x-mean)**2,0)/(bases.length-1);
  const near=(v,w)=>Number.isFinite(v) && Number.isFinite(w) && Math.abs(v-w)<=1e-9*Math.max(1,Math.abs(w));
  const e=s.estimate;
  if(!(variance>0) || !near(e?.base_output_std_dev_k,Math.sqrt(variance)) ||
      !Array.isArray(e.effects) || e.effects.length!==2 || s.unavailable_reason!==null)
    fail('Sensitivity spread disagrees with the independent base temperatures.');
  for(const [j,term] of e.effects.entries()){
    let total=0,complement=0;
    for(let i=0;i<n;i+=4){
      const hybrid=rows[i+2+j].value_k;
      total+=(rows[i].value_k-hybrid)**2;
      complement+=(rows[i+1].value_k-hybrid)**2;
    }
    const scale=bases.length*variance;
    if(term?.parameter!==s.parameter_order[j] || term.parameter_unit!==['W','K'][j] || term.index_unit!=='1' ||
        !near(term.first_order,1-complement/scale) || !near(term.total_order,total/scale))
      fail('Sensitivity effects disagree with the native inputs or temperatures.');
  }
  return result;
}

// These are two observations of the same solves. A shared seed or a
// matching sample number alone doesn't identify a thermal trajectory.
export function readStartupPair(peak, final, id) {
  const hash = v => typeof v === 'string' && /^[0-9a-f]{64}$/.test(v);
  for (const [r, qoi, observation] of [
    [peak, 'temperature-peak', 'fine-grid-sampled-peak-including-initial'],
    [final, 'temperature-max', 'native-final-state'],
  ]) {
    if (r?.schema !== PROBABILITY_SCHEMA || r.driver !== 'native-cooling-uncertainty-v1' ||
        r.qoi !== qoi || r.temperature_observation !== observation || r.unit !== 'K' ||
        r.status !== 'completed' || r.termination !== 'fixed-sample-count' || r.failure !== null ||
        r.method !== 'monte-carlo' || r.correlation !== 'independent' || r.authority !== 'Estimated' ||
        r.seed !== '29' || !hash(r.study_id) || r.evaluations_attempted !== 8 || r.samples_evaluated !== 8 ||
        r.samples_planned !== 8 || !Array.isArray(r.observations) || r.observations.length !== 8)
      fail('Select both complete startup study reports for the sampled peak and final state.');
  }
  if (peak.study_id === final.study_id || !Number.isFinite(peak.temperature_limit_k) ||
      peak.temperature_limit_k !== final.temperature_limit_k)
    fail('The startup studies need distinct identities and the same temperature limit.');
  const seen = new Set();
  const rows = peak.observations.map((a, i) => {
    const b = final.observations[i];
    if (a?.ordinal !== i || b?.ordinal !== i || seen.has(a.run) ||
        !['run','project_hash','qoi_receipt'].every(k => hash(a[k]) && a[k] === b[k]) ||
        ![a,b].every(r => Number.isFinite(r.value_k) && r.value_k > 0 &&
          Array.isArray(r.parameters) && r.parameters.length === 2 && r.parameters.every(Number.isFinite)) ||
        !a.parameters.every((v,j) => v === b.parameters[j]) || a.value_k < b.value_k)
      fail('Mismatched startup observations at sample ' + (i + 1) + '.');
    seen.add(a.run);
    const [x,y] = a.parameters;
    if (x < 0.5 || x > 1.5 || y < 293.15 || y > 303.15 || (id === 'pulse-peak' && (x < 0.6 || x > 0.8)))
      fail('The inputs are outside the startup study ranges.');
    return {sample:i+1, x, y, peak:a.value_k, final:b.value_k, gap:a.value_k-b.value_k};
  });
  const control = peak.mean_control == null ? null : startupControl(peak,rows,id,hash);
  return {rows, largest:rows.reduce((a,b) => b.gap > a.gap ? b : a),control};
}

// The gradient is frozen at one nominal probe, never fitted to the eight
// draws. Imported numbers describe the report and cannot authenticate it.
function startupControl(peak,rows,id,hash) {
  const c = peak.mean_control, a = c.calibration, e = c.estimate, branch = c.sampled_peak_branch;
  const probe = a?.probes?.[0], gradient = c.gradient;
  const samePair = (v,p) => Array.isArray(v) && v.length === 2 && v.every((x,i) => x === p[i]);
  const power = samePair(c.parameter_order,['pulse-amplitude','inlet']);
  const means = [power ? 1 : 0.7,298.15];
  if ((!power && !samePair(c.parameter_order,['fan-speed','inlet-temperature'])) ||
      (id && power !== (id === 'pulse-amplitude')) || !samePair(c.parameter_units,['1','K']) ||
      !samePair(c.parameter_means,means) || (!power && rows.some(r => r.x<0.6 || r.x>0.8)) ||
      c.method !== 'nominal-adjoint' || c.status !== 'frozen' ||
      !['allowed','planned','attempted','completed'].every(k => c['probe_solves_'+k] === 1) ||
      a?.schema !== 'frankensim.cli.native-mean-control.v1' || !hash(a.model) || a.failure !== null ||
      a.attempted !== 1 || !Array.isArray(a.probes) || a.probes.length !== 1 || probe?.ordinal !== 0 ||
      !samePair(probe.parameters,means) || !['run','project_hash','qoi_receipt'].every(k => hash(probe[k])) ||
      !Number.isFinite(probe.value_k) || probe.value_k <= 0 ||
      !Array.isArray(gradient) || gradient.length !== 2 || !gradient.every(Number.isFinite) || !samePair(a.gradient,gradient))
    fail('Inconsistent startup adjoint calibration.');
  const state = branch?.state_index;
  const time = state <= 2 ? state*0.125 : 0.25+(state-2)*1.75/8;
  if (branch?.objective !== 'temperature-peak' || branch.value_k !== probe.value_k ||
      !Number.isInteger(state) || state<0 || state>10 || branch.fine_steps !== 10 ||
      branch.control_prefix_steps !== state || branch.time_s !== time ||
      !Number.isSafeInteger(branch.active_vertex) || branch.active_vertex < 0 ||
      !Number.isSafeInteger(branch.active_ties) || branch.active_ties < 1 ||
      branch.unique_sampled_maximum !== (branch.active_ties === 1) ||
      branch.coefficient_semantics !== 'frozen-selected-branch' || branch.unique_maximum_derivative_claim !== false ||
      !Object.keys(branch).every(k => branch[k] === a.sampled_peak_branch?.[k]))
    fail('Inconsistent startup peak branch.');
  const corrected = rows.map(r => r.peak-gradient[0]*(r.x-means[0])-gradient[1]*(r.y-means[1]));
  const check = (values,mean,error) => {
    const m = values.reduce((s,v) => s+v,0)/values.length;
    const se = Math.sqrt(values.reduce((s,v) => s+(v-m)**2,0)/(values.length*(values.length-1)));
    return Number.isFinite(mean) && Math.abs(m-mean)<1e-10 && Number.isFinite(error) &&
      error>=0 && Math.abs(se-error)<1e-10;
  };
  if (e?.samples_in_estimate !== rows.length || e.statistical_unit !== 'independent-monte-carlo-vectors' ||
      !check(rows.map(r => r.peak),e.raw_mean_k,e.raw_standard_error_k) ||
      !check(corrected,e.controlled_mean_k,e.controlled_standard_error_k))
    fail('Startup mean or sampling standard error disagrees with the eight observations.');
  return {power,branch,gradient,estimate:e};
}

// Only a predeclared invocation cap can pause a live study. Interruption,
// failed solves and wall-clock deadlines cannot publish an accepted prefix.
export function readProbabilityStudy(raw) {
  const c = raw?.compliance, n = raw?.samples_evaluated;
  const interval = c?.probability_confidence_sequence;
  const probability = p => Number.isFinite(p) && p > 0 && p < 1;
  if (raw?.schema !== PROBABILITY_SCHEMA || raw.driver !== 'native-cooling-uncertainty-v1' ||
      raw.authority !== 'Estimated' || raw.method !== 'monte-carlo' || raw.correlation !== 'independent' ||
      raw.qoi !== 'temperature-max' || raw.temperature_observation !== 'native-final-state' || raw.unit !== 'K' ||
      !Number.isFinite(raw.temperature_limit_k) || raw.temperature_limit_k <= 0 || raw.failure !== null ||
      typeof raw.study_id !== 'string' || !/^[a-f0-9]{64}$/.test(raw.study_id) ||
      typeof raw.seed !== 'string' || !/^\d{1,20}$/.test(raw.seed) ||
      c?.method !== 'bernoulli-beta-half-mixture' || !probability(c.alpha) || !probability(c.required_probability) ||
      !Number.isInteger(c.min_decision_samples) || c.min_decision_samples < 1 || c.min_decision_samples > n ||
      !Number.isInteger(n) || n > 256 || !Number.isSafeInteger(raw.samples_planned) || n > raw.samples_planned ||
      n !== c.samples_evaluated || n !== raw.evaluations_attempted || !Array.isArray(raw.observations) ||
      raw.observations.length !== n || !Array.isArray(interval) || interval.length !== 2 || !interval.every(Number.isFinite))
    fail('Expected a terminal native temperature probability study with at most 256 observations.');
  const [lo, hi] = interval;
  let passes = 0;
  for (const [i, row] of raw.observations.entries()) {
    if (row?.ordinal !== i || !Number.isFinite(row.value_k) || row.value_k <= 0 ||
        !Array.isArray(row.parameters) || !row.parameters.length || row.parameters.length > 32 ||
        row.parameters.length !== raw.observations[0].parameters.length || !row.parameters.every(Number.isFinite))
      fail('Invalid probability study observation at sample ' + (i + 1) + '.');
    if (row.value_k <= raw.temperature_limit_k) passes++;
  }
  const decision = lo >= c.required_probability ? 'meets-probability-target'
    : hi < c.required_probability ? 'below-probability-target' : 'indeterminate';
  const paused = raw.termination === 'invocation-sample-budget' && n < raw.samples_planned;
  const atLimit = raw.termination === 'lifetime-sample-budget' && n === raw.samples_planned;
  if (lo < 0 || hi > 1 || lo > passes / n || hi < passes / n || c.decision !== decision ||
      !Number.isFinite(c.empirical_probability_of_compliance) ||
      Math.abs(c.empirical_probability_of_compliance - passes / n) > 1e-12 ||
      (decision === 'indeterminate' ? raw.status !== 'budget-exhausted' || !(paused || atLimit)
        : raw.status !== 'decision-reached' || raw.termination !== 'probability-target'))
    fail('The probability study decision, bounds or sample counts disagree.');
  return {report:raw, passes, paused};
}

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
  // "ok" describes the explain command. A run can stop after writing probes.
  // Use the recorded stage names, since older files only supply a count.
  if (Array.isArray(envelope.stages) && envelope.stages.some(s => s?.stage === 'probe')
      && !envelope.stages.some(s => s?.stage === 'report')) metadata.missingReport = true;
  return metadata;
}

function notesFor(kind, probes) {
  const axes = {
    transient:probes.some(p => p.time_s)
      ? 'Each sampled probe has its own clock in seconds. Timing events and probes without a clock keep their recorded order.'
      : 'This report has no recorded clock. Sample indices preserve source order.',
    harmonic:probes.some(p => p.frequency_hz)
      ? 'The transfer response uses the recorded excitation frequencies in Hz and wrapped phase in radians. Each point keeps its source row.'
      : 'This report has no frequency coordinates or phase. Sample indices preserve source order.',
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
    const result = {name, kind, unit, count:probe.count, final, peak, values};
    if (series.analysis === 'transient' && Object.hasOwn(probe, 'time_s')) {
      const times = probe.time_s;
      if (kind === 'timing' || !Array.isArray(times) || times.length !== probe.count)
        fail(label + ' needs one sample time per reading. Timing events already report their times as values.');
      total += times.length;
      if (total > MAX_VALUES) fail('Assembly analysis exceeds the 200,000-value working-set budget.');
      if (times.some((t, i) => number(t, label + ' sample time') <= (times[i - 1] ?? -Infinity)))
        fail(label + ' sample times must strictly increase.');
      result.time_s = times;
    }
    if (series.analysis === 'harmonic' && name === 'harmonic.transfer_magnitude' && kind === 'harmonic-response'
      && (Object.hasOwn(probe, 'frequency_hz') || Object.hasOwn(probe, 'phase_rad'))) {
      const {frequency_hz, phase_rad} = probe;
      if (![frequency_hz, phase_rad].every(a => Array.isArray(a) && a.length === probe.count))
        fail('Each transfer magnitude needs one recorded frequency and phase.');
      total += 2 * probe.count;
      if (total > MAX_VALUES) fail('Assembly analysis exceeds the 200,000-value working-set budget.');
      if (frequency_hz.some(f => number(f, 'Frequency') <= 0) || values.some(v => v < 0)
        || phase_rad.some(v => Math.abs(number(v, 'Phase')) > Math.PI))
        fail('Harmonic frequencies must be positive, magnitudes nonnegative and phase within ±π radians.');
      Object.assign(result, {frequency_hz, phase_rad});
    }
    return result;
  });
  const snapshot = {
    schema:ANALYSIS_SCHEMA, title, report,
    source:{
      model:metadata?.missingReport ? 'FrankenSim assembly analysis · Partial run' : 'FrankenSim assembly analysis',
      material:'See the original assembly and its material cards.',
      notes:notesFor(series.analysis, probes),
    },
    analysis:{kind:series.analysis, probes},
    ...(metadata && Object.keys(metadata).length ? {metadata} : {}),
  };
  if (metadata?.missingReport) snapshot.source.notes.unshift(
    'The ledger contains probes but no final report stage. The recorded values are available for inspection.');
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

// Signals have one common clock. Matching just the endpoints and count
// would pair different interior samples on adaptive or knot-split grids.
export async function analysisSignals(snapshot, index, chooseChannels) {
  const {analysis, source, title} = validateAnalysisSnapshot(snapshot);
  const selected = analysis.probes[index], t = selected?.time_s;
  if (!t || t.length < 2 || t[0] < 0) fail('Select at least two readings on a recorded nonnegative clock.');
  let group = [selected, ...analysis.probes.filter(p => p !== selected && p.time_s?.length === t.length
    && p.time_s.every((time, i) => time === t[i]))];
  if (group.length > 12) {
    const channels = group.map((p, i) => ({name:`${i + 1} · ${p.name}`, unit:p.unit,
      start_s:t[0], end_s:t.at(-1), sample_count:t.length, constant:p.values.every(v => v === p.values[0])}));
    const chosen = await chooseChannels(channels);
    if (!chosen?.length) return null;
    group = group.filter((_, i) => chosen.includes(channels[i].name));
  }
  const series = group.map(p => ({label:p.name, values:p.values,
    unit:/^(SI|unknown|unspecified)$/i.test(p.unit) ? 'unspecified' : p.unit,
    ...(p.unit === 'Pa' && p.kind !== 'microphone' && {fieldPressure:true})}));
  return validateSnapshot({schema:SCHEMA, title:('Signals · ' + title).slice(0, 200),
    traces:{time_s:t, series}, source:{...source, notes:[
      `${group.length} of ${analysis.probes.length} probes from ${title} share this exact sample grid. The source report retains all probes and assessments.`,
      ...source.notes]}});
}

export function analysisCSV(snapshot) {
  const {analysis} = validateAnalysisSnapshot(snapshot);
  const quoted = value => '"' + (/^[\u0000-\u0020]*[=+@-]/.test(value) ? "'" + value : value).replaceAll('"', '""') + '"';
  const harmonic = analysis.probes.some(p => p.frequency_hz);
  const timed = analysis.probes.some(p => p.time_s);
  const rows = ['analysis,probe,kind,unit,sample_index,value' + (harmonic ? ',frequency_hz,phase_rad' : timed ? ',time_s' : '')];
  const exact = value => Object.is(value, -0) ? '-0' : String(value);
  for (const probe of analysis.probes) {
    const prefix = [analysis.kind, probe.name, probe.kind, probe.unit].map(quoted).join(',');
    probe.values.forEach((value, index) => {
      const extra = probe.frequency_hz ? ',' + probe.frequency_hz[index] + ',' + exact(probe.phase_rad[index]) : harmonic ? ',,' : '';
      const time = timed ? ',' + (probe.time_s ? exact(probe.time_s[index]) : '') : '';
      rows.push(prefix + ',' + (index + 1) + ',' + exact(value) + extra + time);
    });
  }
  return rows.join('\n') + '\n';
}

// fs-qty stores exponents in m, kg, s, K, A, mol order. Only shorten
// familiar combinations. Dimensions alone cannot identify a quantity kind.
const inputUnits = new Map([
  ['2,1,-3,0,0,0','W'], ['1,1,-3,-1,0,0','W/(m·K)'], ['2,1,-3,-1,0,0','W/K'],
  ['2,1,-2,-1,0,0','J/K'], ['2,0,-2,-1,0,0','J/(kg·K)'], ['-3,1,0,0,0,0','kg/m³'],
  ['2,1,-3,0,-1,0','V'], ['0,-1,3,1,0,0','m²·K/W'],
]);
function inputUnit(dims) {
  return inputUnits.get(dims.join()) ?? (['m','kg','s','K','A','mol']
    .flatMap((u,i) => !dims[i] ? [] : [dims[i] === 1 ? u : u+'^'+dims[i]]).join('·') || '1');
}

// This optional view reads the retained report, never a saved projection.
// Missing or unrecognised provenance must not hide otherwise readable probes.
function recordedInputs(snapshot) {
  if (!snapshot?.analysis || typeof snapshot.report !== 'string') return null;
  const receipt = JSON.parse(snapshot.report)?.lowering_receipt;
  const body = receipt?.body;
  const named = s => typeof s === 'string' && !!s.trim() && s.length <= 256;
  if (receipt?.schema !== 'frankensim.lowering_receipt.v1' || !named(body?.assembly_name)) return null;
  const rows = [], unique = new Map();
  const groups = [['components','part_name','Part'], ['sources','source_name','Source'],
    ['interfaces','interface_name','Interface']];
  for (const [group, key, label] of groups) {
    if (!Array.isArray(body[group])) continue;
    for (const owner of body[group]) {
      if (!named(owner?.[key]) || !Array.isArray(owner.parameter_sources)) continue;
      const claims = new Map();
      if (Array.isArray(owner.property_receipts)) for (const claim of owner.property_receipts) {
        const hash = claim?.receipt_hash;
        if (named(hash)) claims.set(hash, claims.has(hash) ? null : claim);
      }
      for (const item of owner.parameter_sources) {
        if (!object(item)) continue;
        const {parameter, value, dims, source} = item;
        if (!named(parameter) || !Number.isFinite(value) || !named(source?.kind)
            || !Array.isArray(dims) || dims.length !== 6
            || !dims.every(d => Number.isInteger(d) && Math.abs(d) <= 127)) continue;
        const origin = [source.kind === 'matdb_claim' ? 'Material property'
          : source.kind === 'geometry_derived' ? 'From geometry'
          : source.kind === 'declared_assembly_field' ? 'Assembly field' : source.kind.replaceAll('_',' ')];
        let conditions;
        if (source.kind === 'matdb_claim') {
          if (named(source.property)) origin.push(source.property);
          const claim = claims.get(source.receipt_hash);
          if (claim && named(source.selected_claim) && claim.selected_claim === source.selected_claim
              && claim.property === source.property && object(claim.query_point)) {
            conditions = claim.query_point;
          }
        } else {
          const hint = source.formula ?? source.field;
          if (named(hint)) origin.push(hint);
        }
        const family = group === 'components' ? owner.part_kind : owner.kind;
        const id = JSON.stringify([group,owner[key],named(family) ? family : '',parameter,dims,source.kind]);
        const row = {id, label:label+' · '+owner[key]+' · '+parameter, value, unit:inputUnit(dims),
          origin:origin.join(' · '), conditions,
          card:named(source.card_hash) ? source.card_hash : null,
          claim:named(source.selected_claim) ? source.selected_claim : null};
        rows.push(row);
        unique.set(id,unique.has(id) ? null : row);
      }
    }
  }
  return {assembly:body.assembly_name, rows, unique};
}

export function assemblyInputs(snapshot, baseline) {
  const current = recordedInputs(snapshot);
  if (!current) return [];
  if (baseline && baseline !== snapshot && baseline.analysis?.kind === snapshot.analysis.kind &&
      !snapshot.metadata?.missingReport && !baseline.metadata?.missingReport) {
    const pinned = recordedInputs(baseline);
    if (pinned?.assembly === current.assembly) for (const row of current.rows) {
      const previous = pinned.unique.get(row.id);
      if (previous && current.unique.get(row.id)) row.previous = previous;
    }
  }
  for (const row of current.rows) row.changed = !!row.previous && row.value !== row.previous.value;
  return current.rows.sort((a,b) => Number(b.changed) - Number(a.changed));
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

// The observation clocks may differ even when both runs shared a time plan.
// Keep the first occurrence of an extremum, including an initial peak.
export function timedReadings(snapshot, baseline) {
  if (snapshot?.analysis?.kind !== 'transient') return [];
  const matching = new Map(matchAnalysisProbes(snapshot, baseline).map(p=>[p.currentIndex,p.baselineIndex]));
  const describe = p => {
    if (!p?.time_s?.length || !['thermocouple','field-quantity'].includes(p.kind)) return null;
    let low=0, high=0;
    for (let i=1;i<p.count;i++) {
      if (p.values[i] < p.values[low]) low=i;
      if (p.values[i] > p.values[high]) high=i;
    }
    const at=index=>({index,time_s:p.time_s[index],value:p.values[index]});
    return {count:p.count,first:at(0),minimum:at(low),maximum:at(high),last:at(p.count-1)};
  };
  return snapshot.analysis.probes.flatMap((p,index)=>{
    const current=describe(p);
    if (!current) return [];
    const baselineIndex=matching.get(index), pinned=describe(baseline?.analysis?.probes[baselineIndex]);
    return [{name:p.name,kind:p.kind,unit:p.unit,index,...current,...(pinned?{baselineIndex,pinned}:{})}];
  });
}
