// Shared, dependency-free boundary for the local process adapter and browser.
// A visualization snapshot is not an authenticated Design Ledger certificate.
import {BLOCK_PRECISIONS, readAssemblyRequest} from './assembly-gallery.mjs';
export const SCHEMA = 'frankensim.observatory/v1';
export const MAX_BYTES = 8 * 1024 * 1024;
export const MAX_POINTS = 32768;
export const ENERGY_TERMS = Object.freeze({
  boundary_energy_in_j: 'Boundary energy in',
  stored_change_j: 'Stored energy change',
  sink_heat_j: 'Heat to sinks',
  numerical_loss_j: 'Numerical loss',
  connection_defect_j: 'Connection defect',
  largest_absolute_energy_defect_j: 'Largest accumulated defect',
});
const finite = (x, label) => {
  if (typeof x !== 'number' || !Number.isFinite(x) || Math.abs(x) > 1e100)
    throw new Error(`${label} must be a finite number (magnitude <= 1e100).`);
  return x;
};
const text = (x, label, max = 200) => {
  if (typeof x !== 'string' || !x.trim() || x.length > max) throw new Error(`Invalid ${label}.`);
  return x;
};
const vector = (x, label, length) => {
  if (!Array.isArray(x) || x.length !== length) throw new Error(`${label}: inconsistent array length.`);
  return x.map((v) => finite(v, label));
};
export function validateInputs(raw) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) throw new Error('Expected experiment parameters.');
  const allowed = ['voltage', 'duration', 'resistivity', 'support', 'strain', 'limit'];
  if (Object.keys(raw).some(k => !allowed.includes(k))) throw new Error('Unknown experiment parameter.');
  const result = {};
  for (const [key, lo, hi] of [['voltage', 0, 1], ['duration', 0.001, 10],
    ['resistivity', 0.1, 10], ['strain', 1e-9, 0.01], ['limit', 1e-9, 0.1]]) {
    const v = finite(raw[key], key);
    if (v < lo || v > hi) throw new Error(`${key} must be between ${lo} and ${hi}.`);
    result[key] = v;
  }
  if (!['tension', 'strain'].includes(raw.support)) throw new Error('Unknown support prescription.');
  if (result.strain > result.limit) throw new Error('Strain exceeds the declared strain limit.');
  result.support = raw.support;
  return result;
}
export function validateSnapshot(raw) {
  if (!raw || raw.schema !== SCHEMA) throw new Error(`Expected schema ${SCHEMA}.`);
  const t = raw.traces?.time_s;
  if (!Array.isArray(t) || t.length < 2 || t.length > MAX_POINTS) throw new Error(`Expected 2–${MAX_POINTS} time samples.`);
  const time = t.map(v => finite(v, 'time_s'));
  if (time[0] < 0 || time.some((v, i) => i > 0 && v <= time[i - 1])) throw new Error('Times must be nonnegative and strictly increasing.');
  const list = raw.traces.series;
  if (!Array.isArray(list) || !list.length || list.length > 12) throw new Error('Expected 1–12 signal channels.');
  const series = list.map((s, i) => ({id: `s${i}`, label: text(s.label, 'channel label', 100),
    unit: text(s.unit, 'channel unit', 24), values: vector(s.values, 'channel', time.length),
    ...(s.unit === 'Pa' && s.fieldPressure === true && {fieldPressure:true})}));
  const source = raw.source;
  if (!source || !Array.isArray(source.notes) || source.notes.length > 12) throw new Error('Source notes are required.');
  const result = {schema: SCHEMA, title: text(raw.title, 'title'), source: {
    model: text(source.model, 'model'), material: text(source.material, 'material basis'),
    notes: source.notes.map(n => text(n, 'source note', 1500))}, traces: {time_s: time, series}};
  if (raw.assembly != null) {
    const {id, source, steps, residual_j} = raw.assembly;
    if (raw.section || raw.inputs || raw.metrics || source == null || !Number.isSafeInteger(steps) || steps < 1)
      throw new Error('Invalid transient assembly snapshot.');
    readAssemblyRequest({id, source, analysis:'transient'});
    result.assembly = {id, source, steps, residual_j:finite(residual_j, 'energy residual')};
    if (Object.hasOwn(raw.assembly, 'solver')) {
      const solver = raw.assembly.solver;
      if (!BLOCK_PRECISIONS.includes(solver?.precision) || !Array.isArray(solver.rungs))
        throw new Error('Invalid block precision or model rungs.');
      result.assembly.solver = {precision:solver.precision, rungs:solver.rungs.map(row => ({
        part:text(row?.part, 'rung part'), rung:text(row?.rung, 'model rung'),
      }))};
    }
    // Older snapshots retain just the residual. Preserve the solver's original
    // representation when present, without granting an import any authority.
    if (Object.hasOwn(raw.assembly, 'ledger_json')) {
      const ledgerText = text(raw.assembly.ledger_json, 'window ledger', MAX_BYTES);
      const ledger = JSON.parse(ledgerText);
      // The solver sums intervals with compensation. The probe clock can
      // accumulate one rounding error per step, including unsampled steps.
      const end = time.at(-1);
      if (ledger?.schema !== 'frankensim.window_ledger.v1' || ledger.steps !== steps ||
          ledger.totals?.energy_residual_j !== residual_j || !(ledger.duration_s > 0) ||
          Math.abs(finite(ledger.duration_s, 'ledger duration') - end) > (steps + 2) * Number.EPSILON * end)
        throw new Error('Window ledger disagrees with the recorded assembly run.');
      for (const key of Object.keys(ENERGY_TERMS)) finite(ledger.totals[key], 'ledger ' + key);
      result.assembly.ledger_json = ledgerText;
    }
  }
  if (raw.inputs) result.inputs = validateInputs(raw.inputs);
  if (raw.section) {
    const s = raw.section;
    if (s.kind !== 'concentric-section') throw new Error('Unsupported geometry.');
    const length = finite(s.length_m, 'length_m');
    const radii = vector(s.radii_m, 'radii_m', 2);
    if (length <= 0 || radii[0] <= 0 || radii[1] <= radii[0]) throw new Error('Invalid section geometry.');
    const cold = vector(s.cold_temperature_k, 'cold temperature', 2);
    const hot = vector(s.hot_temperature_k, 'hot temperature', 2);
    if ([...cold, ...hot].some(x => x <= 0)) throw new Error('Absolute temperatures must be positive.');
    result.section = {kind: s.kind, length_m: length, radii_m: radii,
      cold_temperature_k: cold, hot_temperature_k: hot};
    if (s.hot_stress_pa != null) result.section.hot_stress_pa = vector(s.hot_stress_pa, 'layer stress', 2);
  }
  if (raw.metrics) {
    result.metrics = {};
    for (const key of ['cold_tension_n', 'hot_tension_n', 'cold_axial_n', 'hot_axial_n',
      'electrical_energy_j', 'stored_heat_j', 'thermal_residual_j']) {
      if (raw.metrics[key] !== undefined) result.metrics[key] = finite(raw.metrics[key], key);
    }
  }
  return result;
}
// Channel IDs and positions are local to each import. Only an exact, unambiguous
// label and declared unit establish correspondence between two runs.
export function matchChannels(currentSeries, baselineSeries) {
  const index = series => {
    const found = new Map();
    series.forEach(({label, unit}, position) => {
      if (typeof label !== 'string' || !label.trim() || typeof unit !== 'string'
        || !unit.trim() || /^(unknown|unspecified)$/i.test(unit.trim())) return;
      const key = JSON.stringify([label, unit]);
      found.set(key, found.has(key) ? null : position);
    });
    return found;
  };
  const current = index(currentSeries), baseline = index(baselineSeries);
  const pairs = [];
  for (const [key, currentIndex] of current) {
    const baselineIndex = baseline.get(key);
    if (currentIndex != null && baselineIndex != null) pairs.push({currentIndex, baselineIndex});
  }
  return pairs;
}

// Compare validated samples only. A dashed overlay may span different grids,
// but nearest-neighbor subtraction would mix time offsets into the difference.
export function peakDifferences(current, baseline) {
  const t = current.time_s, other = baseline.time_s;
  if (t.length !== other.length || t.some((time, i) => time !== other[i])) return null;
  return matchChannels(current.series, baseline.series).map(({currentIndex, baselineIndex}) => {
    const a = current.series[currentIndex].values, b = baseline.series[baselineIndex].values;
    let magnitude = 0, index = 0;
    for (let i = 0; i < t.length; i++) {
      const difference = Math.abs(a[i] - b[i]);
      if (difference > magnitude) { magnitude = difference; index = i; }
    }
    return {currentIndex, index, magnitude};
  });
}

// Anchor both comparisons on the middle run, so an ordering change in
// either neighbor cannot associate a difference with the wrong probe.
export function stepDifferences(coarse, half, fine) {
  const solver = JSON.stringify(half.assembly.solver);
  const compare = other => {
    if (other.assembly.id !== half.assembly.id || JSON.stringify(other.assembly.solver) !== solver)
      throw new Error('The assembly, block precision or model rungs changed.');
    const peaks = peakDifferences(half.traces, other.traces);
    if (!peaks) throw new Error('Recorded sample times differ across step sizes.');
    if (peaks.length !== half.traces.series.length || peaks.length !== other.traces.series.length)
      throw new Error('Step checks need the same unique probe names and units at every resolution.');
    if (peaks.some(p => !Number.isFinite(p.magnitude))) throw new Error('A probe difference overflowed.');
    return new Map(peaks.map(p => [p.currentIndex, p.magnitude]));
  };
  const first = compare(coarse), second = compare(fine);
  return half.traces.series.map(({label, unit}, i) => ({label, unit, first:first.get(i), second:second.get(i)}));
}

// Compare the final recorded values only. Never infer a continuous optimum
// or treat a nominal endpoint limit as a bound over the trajectory.
export function finalTrials(snapshots, {probe, target, capProbe, cap}) {
  const original = snapshots[0], {series, time_s} = original.traces;
  if (!series[probe] || !Number.isFinite(target) ||
      (capProbe != null && (!series[capProbe] || !Number.isFinite(cap))))
    throw new Error('Choose a target and enter every selected limit in the displayed units.');
  const rows = snapshots.map(({assembly, traces}) => {
    if (assembly.id !== original.assembly.id || JSON.stringify(assembly.solver) !== JSON.stringify(original.assembly.solver)
        || traces.time_s.at(-1) !== time_s.at(-1)) throw new Error('Trials must share the model, precision and final time.');
    const pairs = matchChannels(series, traces.series);
    if (pairs.length !== series.length || traces.series.length !== series.length)
      throw new Error('Trials require identical, unique probe names and units.');
    const last = index => traces.series[pairs.find(p => p.currentIndex === index).baselineIndex].values.at(-1);
    const value = last(probe), distance = Math.abs(value - target);
    if (!Number.isFinite(distance)) throw new Error('The difference from the target overflowed.');
    const reading = capProbe == null ? null : last(capProbe);
    return {value, distance, reading, within:capProbe == null || reading <= cap};
  });
  // Preserve the original or the first entered value on exact ties.
  let closest = null;
  rows.forEach(({within, distance}, i) => {
    if (within && (closest == null || distance < rows[closest].distance)) closest = i;
  });
  return {rows, closest};
}

// Numeric CSV, including quoted headers/CRLF/BOM. No guessing of missing samples.
function rows(csv) {
  const out = []; let row = [], cell = '', quoted = false, closed = false;
  for (let i = 0; i <= csv.length; i++) {
    const c = i === csv.length ? '\n' : csv[i];
    if (quoted) {
      if (c === '"' && csv[i + 1] === '"') { cell += '"'; i++; }
      else if (c === '"') { quoted = false; closed = true; }
      else if (i === csv.length) throw new Error('Unclosed CSV quote.');
      else cell += c;
    } else if (c === '"' && !cell && !closed) quoted = true;
    else if (c === ',' || c === '\n' || c === '\r') {
      row.push(cell); cell = ''; closed = false;
      if (row.length > 13) throw new Error('At most 12 signal channels are supported.');
      if (c !== ',') {
        if (row.some(x => x !== '')) out.push(row);
        row = [];
        if (c === '\r' && csv[i + 1] === '\n') i++;
        if (out.length > MAX_POINTS + 1) throw new Error('CSV exceeds the sample budget.');
      }
    } else {
      if (closed || c === '"') throw new Error('Malformed CSV quoting.');
      cell += c;
    }
  }
  return out;
}
export function parseCSV(csv, title = 'Imported signal') {
  if (typeof csv !== 'string' || new TextEncoder().encode(csv).length > MAX_BYTES) throw new Error('CSV exceeds 8 MiB.');
  const data = rows(csv.replace(/^\uFEFF/, ''));
  const header = data.shift()?.map(x => x.trim());
  if (!header || header[0] !== 'time_s' || header.length < 2 || new Set(header).size !== header.length)
    throw new Error('CSV needs a unique header: time_s,channel_name,...');
  const numbers = data.map((row, i) => {
    if (row.length !== header.length) throw new Error(`CSV row ${i + 2}: missing or extra columns.`);
    return row.map(v => {
      if (!/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(v.trim())) throw new Error(`CSV row ${i + 2}: expected a number.`);
      return finite(Number(v), 'CSV value');
    });
  });
  const units = {pa: 'Pa', 'field-pa': 'Pa', k: 'K', n: 'N', j: 'J', m: 'm', w: 'W', hz: 'Hz',
    'm/s': 'm/s', 'm^3': 'm^3', rad: 'rad', 'rad/s': 'rad/s', 'n*m': 'N*m'};
  return validateSnapshot({schema: SCHEMA, title, source: {model: 'Imported time series',
    material: 'Not provided by CSV', notes: ['Imported data; provenance and solver validity are not authenticated.',
      'Units are read from column suffixes; unspecified units remain unspecified. No section geometry is inferred.']},
    traces: {time_s: numbers.map(r => r[0]), series: header.slice(1).map((name, i) => ({
      label: name.replace(/_/g, ' '), unit: units[name.split('_').at(-1).toLowerCase()] || 'unspecified',
      ...(/_field-pa$/i.test(name) && {fieldPressure:true}),
      values: numbers.map(r => r[i + 1])}))}});
}
export function toCSV(snapshot) {
  const escape = s => `"${(/^[=+@-]/.test(s) ? "'" + s : s).replaceAll('"', '""')}"`;
  return ['time_s,' + snapshot.traces.series.map((s, i) => escape(`channel${i + 1}_${s.label.replace(/ /g, '_').slice(0, 64)}_${s.fieldPressure ? 'field-pa' : s.unit.toLowerCase()}`)).join(','),
    ...snapshot.traces.time_s.map((t, i) => [t, ...snapshot.traces.series.map(s => s.values[i])].join(','))].join('\n') + '\n';
}
export function audioRate(snapshot, series = snapshot.traces.series[0]) {
  const t = snapshot.traces.time_s, dt = t[1] - t[0], rate = Math.round(1 / dt);
  if (series.fieldPressure || series.unit !== 'Pa' || rate < 3000 || rate > 192000 || Math.abs(rate * dt - 1) > 1e-6) return null;
  return t.every((x, i) => Math.abs(x - t[0] - i / rate) <= Math.max(1e-9, dt * 1e-5)) ? rate : null;
}
export function parseNative(csv, log, inputs, packs = false) {
  const snapshot = parseCSV(csv, 'Heated concentric section');
  if (snapshot.traces.series.length !== 2 || snapshot.traces.series[0].label !== 'cold pressure pa'
    || snapshot.traces.series[1].label !== 'heated pressure pa' || snapshot.traces.time_s.length !== 800
    || audioRate(snapshot) !== 16000 || snapshot.traces.time_s[0] !== 0)
    throw new Error('Native output layout changed; update the heated_section_sound adapter.');
  const number = key => {
    const match = log.match(new RegExp(`(?:^|[;\\s])${key}=([^;\\s]+)`, 'm'));
    if (!match) throw new Error(`Native output is missing ${key}; rebuild the current example.`);
    return finite(Number(match[1]), key);
  };
  const temps = log.match(/T_layers_K=\[([^\]]+)\]/);
  if (!temps) throw new Error('Native output is missing layer temperatures.');
  const stresses = log.match(/heated_layer_stresses_Pa=Some\(\[([^\]]+)\]\)/);
  if (inputs.support === 'strain' && !stresses) throw new Error('Native output is missing fixed-support stresses.');
  snapshot.source = {model: 'fs-couple / heated_section_sound',
    material: packs ? 'User-supplied canonical material packs' : 'Synthetic demonstration cards · not measured materials',
    notes: ['Two frozen-state acoustic observations of the same specimen and pluck, not sound during heating.',
      'Reduced two-layer thermal network with uniform temperature per layer, not a resolved radial temperature field.',
      'One-way thermal-to-quasistatic mechanics on fixed geometry. No mechanical-work feedback, melting or buckling.',
      'Reported residual is thermal accounting, not a discretization-error bound or authenticated certificate.']};
  snapshot.inputs = inputs;
  snapshot.section = {kind: 'concentric-section', length_m: 0.65, radii_m: [0.00025, 0.0005],
    cold_temperature_k: [300, 300], hot_temperature_k: temps[1].split(',').map(Number),
    hot_stress_pa: stresses ? stresses[1].split(',').map(Number) : null};
  snapshot.metrics = Object.fromEntries(Object.entries({cold_tension_n: 'tension_cold_N', hot_tension_n: 'tension_heated_N',
    cold_axial_n: 'EA_cold_N', hot_axial_n: 'EA_heated_N', electrical_energy_j: 'electrical_J',
    stored_heat_j: 'stored_heat_J', thermal_residual_j: 'thermal_residual_J'}).map(([k, v]) => [k, number(v)]));
  snapshot.traces.series[0].label = 'Cold pressure'; snapshot.traces.series[1].label = 'Heated pressure';
  return validateSnapshot(snapshot);
}
