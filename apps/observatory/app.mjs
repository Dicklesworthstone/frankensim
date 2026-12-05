import {validateSnapshot as validateSignalSnapshot, validateInputs, toCSV, audioRate, matchChannels} from './protocol.mjs';
import {SectionView, drawPlot, format, palette, nearest, spectrum} from './visuals.mjs';
import {MESH_SCHEMA, validateMeshSnapshot} from './mesh-data.mjs';
import {importKind, readImport} from './import-files.mjs';
import {MeshWorkspace} from './mesh-ui.mjs';
import {SYSTEM_BUILD, SYSTEM_LIMITS, SYSTEM_KINDS, readSystemScene, readSystemReport} from './system-scene.mjs';
import {ASSEMBLY_GALLERY, ASSEMBLY_LIMITS, galleryEntry} from './assembly-gallery.mjs';
import {ANALYSIS_SCHEMA, readAnalysisReport, validateAnalysisSnapshot} from './analysis-data.mjs';
import {AnalysisWorkspace} from './analysis-ui.mjs';
const validateSnapshot = raw => raw?.schema === MESH_SCHEMA ? validateMeshSnapshot(raw)
  : raw?.schema === ANALYSIS_SCHEMA ? validateAnalysisSnapshot(raw) : validateSignalSnapshot(raw);
const $ = id => document.getElementById(id);
const element = (tag, text, className) => {const n = document.createElement(tag); if (text != null) n.textContent = text; if (className) n.className = className; return n;};
const BUILD = 'cargo build --release -p fs-couple --example heated_section_sound';
const STORE = 'frankensim.observatory.runs.v1';
let engine = {ready: false, material: 'synthetic'}, job = null, runs = [], current = null, baseline = null;
let importing = false;
let systemLoading = false;
const systemDraft = {text: '', name: 'Native system scene', completed: null, notice: '', error: false};
const assemblyDraft = {
  id: ASSEMBLY_GALLERY[0].id, analysis: ASSEMBLY_GALLERY[0].defaultAnalysis,
  baseSource: '', source: '', loadedId: null, loading: false, notice: '', error: false, seq: 0,
};
let state = 'hot', layer = 0, group = 'Pa', hidden = new Set(), cursorIndex = 0, plotLayout = null;
let audio = null, audioSource = null, audioGeneration = 0, noticeTimer, rendering = false;
const fftCache = new WeakMap();
const scene = new SectionView($('scene'), selected => {layer = selected; updateView();});
const meshWorkspace = new MeshWorkspace({notify, onBack: () => {current = null; updateView();}});
const analysisWorkspace = new AnalysisWorkspace({notify, download, onBack: () => {current = null; updateView();}});
const activeView = () => meshWorkspace.active ? meshWorkspace.view : scene;
$('drop-zone').querySelector('span').textContent = 'VTU/VTR, mesh JSON, or PVD + frames · 32 MiB / signal or assembly analysis JSON · 8 MiB';
function notify(message, error = false) {
  clearTimeout(noticeTimer); $('notification').textContent = message; $('notification').hidden = false;
  $('notification').classList.toggle('error', error); $('activity').textContent = message;
  noticeTimer = setTimeout(() => {$('notification').hidden = true;}, error ? 14000 : 5000);
}
function download(data, type, name) {
  const url = URL.createObjectURL(data instanceof Blob ? data : new Blob([data], {type}));
  const a = element('a'); a.href = url; a.download = name; document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}
function nameFor(extension) {return (current?.snapshot.title || 'frankensim').replace(/[^a-z0-9_-]+/gi, '-').slice(0, 70) + '.' + extension;}
function values() {
  return validateInputs(Object.fromEntries(['voltage', 'duration', 'resistivity', 'support', 'strain', 'limit']
    .map(k => [k, k === 'support' ? $(k).value : Number($(k).value)])));
}
function draft() {
  $('strain-fields').hidden = $('support').value !== 'strain';
  let changed = false;
  try {changed = !current?.snapshot.inputs || JSON.stringify(values()) !== JSON.stringify(validateInputs(current.snapshot.inputs));} catch {changed = true;}
  $('draft-label').textContent = changed && current ? 'Edited parameters · not yet simulated' : current?.snapshot.inputs ? 'Controls match this run' : 'Ready to define an experiment';
  $('draft-label').classList.toggle('changed', changed && !!current);
}
function setInputs(v) {
  if (!v) return;
  for (const k of ['voltage', 'duration', 'resistivity', 'support', 'strain', 'limit']) {
    $(k).value = v[k]; if ($(k + '-range')) $(k + '-range').value = v[k];
  }
  if (engine.material === 'packs') {$('resistivity').value = '1'; $('resistivity-range').value = '1';}
  draft();
}
async function status(announce = false) {
  try {
    const res = await fetch('/api/status'); if (!res.ok) throw new Error('Local companion is unavailable.');
    engine = await res.json();
    $('engine-status').classList.toggle('ready', engine.ready || engine.system_ready);
    $('engine-label').textContent = engine.ready ? 'Native engine ready' : engine.system_ready ? 'System engine ready' : 'Local viewer mode';
    $('setup').hidden = engine.ready;
    const packs = engine.material === 'packs';
    $('material-source').textContent = packs ? 'Your canonical material packs' : 'Synthetic demonstration cards';
    $('resistivity').disabled = packs; $('resistivity-range').disabled = packs;
    if (packs) {$('resistivity').value = '1'; $('resistivity-range').value = '1';}
    if (announce) notify(engine.ready || engine.system_ready ? 'Native engine found. Available experiments are ready to run.' : 'Viewer is ready. Build a native engine to enable local experiments.');
  } catch (e) {
    engine.ready = false; engine.system_ready = false; $('engine-label').textContent = 'Companion disconnected'; $('engine-status').classList.remove('ready');
    $('setup').hidden = false; if (announce) notify(e.message, true);
  }
  syncRunControls(); draft();
}
function syncRunControls() {
  const blocked = !!job || importing || systemLoading;
  $('run').disabled = !engine.ready || blocked;
  // The scene dialog remains reachable while a native job runs, including its cancel action.
  $('run-system').disabled = importing || systemLoading;
  $('run-assembly').disabled = importing || systemLoading;
  for (const id of ['import', 'import-folder', 'import-nav', 'file-input', 'folder-input']) $(id).disabled = blocked;
  refreshSystemDialog();
  refreshAssemblyDialog();
}
// Analysis data is derived from its retained report at every import/restore.
// Store that source once instead of duplicating every probe value in JSON.
const retainedSnapshot = s => s.analysis ? {schema: s.schema, title: s.title, report: s.report} : s;
function persist() {
  try {
    const saved = []; let bytes = 2;
    for (const r of runs) {
      const json = JSON.stringify({snapshot: retainedSnapshot(r.snapshot), added: r.added, ...(r.systemReport ? {systemReport: r.systemReport} : {})});
      if (bytes + json.length + 1 > 3 * 1024 * 1024) continue;
      saved.push(json); bytes += json.length + 1;
    }
    localStorage.setItem(STORE, '[' + saved.join(',') + ']');
    if (saved.length < runs.length) notify('Browser storage is bounded. Export large or older runs for durable retention.');
  } catch {notify('Browser storage is unavailable or full. Your run is still open; export it to keep a copy.');}
}
function restore() {
  try {
    const raw = localStorage.getItem(STORE); if (!raw || raw.length > 4 * 1024 * 1024) return;
    const saved = JSON.parse(raw); if (!Array.isArray(saved)) return;
    for (const r of saved.slice(0, 8)) {
      try {
        if (r.systemReport != null) readSystemReport(r.systemReport);
        runs.push({id: crypto.randomUUID(), snapshot: validateSnapshot(r.snapshot), origin: 'Restored',
          ...(r.systemReport != null ? {systemReport: r.systemReport} : {}),
          added: typeof r.added === 'string' ? r.added.slice(0, 50) : ''});
      } catch { /* A bad entry cannot poison valid runs. */ }
    }
    if (runs.length) selectRun(runs[0]);
  } catch { /* Storage is optional; native runs and imports remain available. */ }
}
function addRun(snapshot, origin, systemReport) {
  if (systemReport != null) readSystemReport(systemReport);
  const r = {id: crypto.randomUUID(), snapshot: validateSnapshot(snapshot), origin,
    ...(systemReport != null ? {systemReport} : {}), added: new Date().toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'})};
  runs.unshift(r); runs = runs.slice(0, 8); selectRun(r); persist();
}
function selectRun(run) {
  if (job) return notify('Cancel the running experiment before switching runs.');
  stopAudio(); current = run; hidden = new Set(); cursorIndex = 0; $('cursor').value = 0; $('zoom').value = '1';
  group = run.snapshot.traces ? keyFor(run.snapshot.traces.series[0]) : run.snapshot.analysis ? 'analysis' : 'mesh'; setInputs(run.snapshot.inputs); updateView();
}
function library() {
  const list = $('run-list'); if (!runs.length) return;
  list.replaceChildren();
  for (const r of runs) {
    const b = element('button', null, 'run-card' + (r === current ? ' active' : ''));
    b.setAttribute('aria-pressed', String(r === current)); b.disabled = !!job;
    b.append(element('strong', r.snapshot.title), element('span', `${r.origin.toUpperCase()} · ${r.added}`),
      element('span', r.snapshot.inputs ? `${r.snapshot.inputs.voltage} V · ${r.snapshot.inputs.duration} s · ${r.snapshot.inputs.support === 'strain' ? 'fixed ends' : '10 N'}` : r.snapshot.mesh ? `${r.snapshot.mesh.cell_count} cells · ${r.snapshot.mesh.time_s.length} recorded frames` : r.snapshot.analysis ? `${r.snapshot.analysis.kind} · ${r.snapshot.analysis.probes.length} assembly probes` : `${r.snapshot.traces.series.length} channels · ${r.origin === 'Local engine' ? 'native signals' : 'recorded values'}`, 'run-kind'));
    b.addEventListener('click', () => selectRun(r)); list.append(b);
  }
  $('baseline-label').textContent = baseline ? baseline.snapshot.title : 'No baseline selected';
  $('pin-baseline').disabled = !current || current === baseline; $('clear-baseline').hidden = !baseline;
}
function metric(id, value, unit) {
  const n = $(id); n.replaceChildren(document.createTextNode(format(value, 5))); if (value != null) n.append(element('em', unit));
}
function updateView() {
  const s = current?.snapshot, sec = s?.section, m = s?.metrics;
  $('export-native-report').disabled = !current?.systemReport && !s?.analysis;
  $('export-native-report').textContent = s?.analysis ? '↧ Export source report' : '↧ Export native report';
  if (s?.analysis) {
    meshWorkspace.exit(); analysisWorkspace.enter(current, baseline);
    $('export-json').disabled = false; $('export-csv').disabled = false;
    $('listen-cold').disabled = true; $('listen-hot').disabled = true;
    library(); return;
  }
  analysisWorkspace.exit();
  if (s?.mesh) {meshWorkspace.enter(current, baseline); library(); return;}
  meshWorkspace.exit();
  $('cold').classList.toggle('selected', state === 'cold'); $('cold').setAttribute('aria-pressed', String(state === 'cold'));
  $('hot').classList.toggle('selected', state === 'hot'); $('hot').setAttribute('aria-pressed', String(state === 'hot'));
  $('core').setAttribute('aria-pressed', String(layer === 0)); $('sleeve').setAttribute('aria-pressed', String(layer === 1));
  const temperatures = sec?.[state + '_temperature_k'], stresses = state === 'hot' ? sec?.hot_stress_pa : null;
  const fieldValues = $('field').value === 'stress' ? stresses : temperatures, unit = $('field').value === 'stress' ? 'Pa' : 'K';
  $('core-value').textContent = fieldValues ? `${format(fieldValues[0], 5)} ${unit}` : '—';
  $('sleeve-value').textContent = fieldValues ? `${format(fieldValues[1], 5)} ${unit}` : '—';
  $('scene-state').textContent = sec ? `${current.origin.toUpperCase()} · ${state.toUpperCase()} PHYSICAL STATE` : s ? `${current.origin.toUpperCase()} · SIGNALS ONLY · NO GEOMETRY` : 'GEOMETRY PREVIEW · NO RUN DATA';
  $('scene-heading').textContent = sec || !s ? 'Concentric section' : 'No section geometry supplied';
  $('scene-caption').textContent = sec ? 'UNIFORM FIELD PER LAYER · LIGHTING IS VISUAL ONLY' : s ? 'SIGNALS ONLY · NO SPATIAL SOLUTION SUPPLIED' : 'ONE SPECIMEN. TWO MATERIAL LAYERS.';
  $('scene-subtitle').textContent = sec ? ($('field').value === 'stress' && !stresses ? 'Stress was not reported for this state. No values are inferred.' : 'Drag to orbit · click a layer to inspect · scroll to zoom')
    : s ? 'This reference diagram does not describe the geometry of these signals.' : 'Run a native experiment or import a snapshot to reveal its state.';
  scene.update({snapshot: s, state: s && !sec ? 'recorded' : state, field: $('field').value, selected: layer, origin: current?.origin, baseline: baseline?.snapshot});
  metric('metric-temperature', temperatures?.[0], 'K');
  metric('metric-tension', m?.[state + '_tension_n'], 'N');
  metric('metric-heat', m?.stored_heat_j, 'J'); metric('metric-residual', m?.thermal_residual_j, 'J');
  $('metric-temperature-note').textContent = temperatures ? `${format(temperatures[0] - sec.cold_temperature_k[0], 4)} K relative to cold state` : 'Not supplied by this data';
  $('metric-heat-note').textContent = current?.origin === 'Local engine' ? 'Reported by the local native process' : 'Source-reported · not authenticated';
  $('metric-tension-note').textContent = m?.hot_tension_n != null && m?.cold_tension_n != null ? `${format(m.hot_tension_n - m.cold_tension_n, 4)} N cold → heated change` : 'Actual support resultant';
  $('selected-layer').textContent = layer ? 'Sleeve' : 'Core';
  const dl = $('layer-details'); dl.replaceChildren();
  const rows = sec ? [['Outer radius', `${format(sec.radii_m[layer] * 1000, 5)} mm`], ['Temperature', `${format(temperatures?.[layer], 5)} K`],
    ['Layer stress', stresses ? `${format(stresses[layer], 5)} Pa` : 'Not reported for this state'],
    ['Section stiffness (EA)', m?.[state + '_axial_n'] != null ? `${format(m[state + '_axial_n'], 5)} N` : 'Not reported'], ['Material basis', s.source.material]]
    : [['Outer radius', s ? 'Not provided' : `${layer ? '0.500' : '0.250'} mm`], ['Material basis', 'Reference diagram only']];
  for (const [key, value] of rows) dl.append(element('dt', key), element('dd', value));
  for (const id of ['export-json', 'export-csv', 'pin-baseline']) $(id).disabled = !s;
  $('empty-chart').hidden = !!s; $('sample-count').textContent = `${s ? s.traces.time_s.length.toLocaleString() : 0} samples`;
  const rate = s && audioRate(s);
  $('listen-cold').disabled = !rate; $('listen-hot').disabled = !s || !s.traces.series[1] || !audioRate(s, s.traces.series[1]);
  $('listen-cold').textContent = '▷ ' + (s?.traces.series[0]?.label || 'Cold').replace(/ pressure$/i, '');
  $('listen-hot').textContent = '▷ ' + (s?.traces.series[1]?.label || 'Heated').replace(/ pressure$/i, '');
  $('audio-note').textContent = rate ? `${format(s.traces.time_s.length / rate * 1000, 4)} ms of original samples at ${rate.toLocaleString()} Hz. Played once, at the original rate.`
    : 'Audio requires a Pa channel sampled uniformly at an audio rate. No resampling or inferred sound.';
  tabs(); library(); draft(); scheduleCharts();
}
const keyFor = s => s.unit === 'unspecified' ? `unknown:${s.id}` : `unit:${s.unit}`;
function tabs() {
  const box = $('plot-tabs'); box.replaceChildren(); if (!current) return;
  const groups = new Map(current.snapshot.traces.series.map(s => [keyFor(s), s.unit === 'unspecified' ? s.label + ' · unspecified units' : s.unit]));
  if (!groups.has(group)) group = groups.keys().next().value;
  for (const [key, label] of groups) {
    const b = element('button', label, key === group ? 'selected' : ''); b.setAttribute('aria-pressed', String(key === group));
    b.addEventListener('click', () => {group = key; tabs(); scheduleCharts();}); box.append(b);
  }
}
function scheduleCharts() {
  if (rendering || document.hidden) return;
  rendering = true; requestAnimationFrame(() => {rendering = false; charts();});
}
function spectra(s) {
  if (!fftCache.has(s)) fftCache.set(s, s.traces.series.map(channel => {
    const rate = audioRate(s, channel); return rate ? spectrum(channel.values, rate) : null;
  }));
  return fftCache.get(s);
}
function charts() {
  if (analysisWorkspace.active) {analysisWorkspace.invalidate(); return;}
  if (meshWorkspace.active) {meshWorkspace.drawProbe(); return;}
  const s = current?.snapshot, colors = palette(), box = $('channels'); box.replaceChildren();
  if (!s) {drawPlot($('trace'), []); drawPlot($('spectrum'), [], {xunit:'Hz', positive:true}); return;}
  cursorIndex = Math.min(cursorIndex, s.traces.time_s.length - 1);
  const t = s.traces.time_s, span = (t.at(-1) - t[0]) / Number($('zoom').value), at = t[cursorIndex];
  const begin = Math.max(t[0], Math.min(at - span / 2, t.at(-1) - span)), range = [begin, begin + span];
  const lines = [], frequencyLines = [];
  let yunit = '';
  s.traces.series.forEach((channel, i) => {
    if (keyFor(channel) !== group) return;
    yunit = channel.unit;
    const b = element('button'); b.setAttribute('aria-pressed', String(!hidden.has(i)));
    const dot = element('i', null, 'dot channel-' + i % 6);
    b.append(dot, document.createTextNode(channel.label + ' '), element('output', `${format(channel.values[cursorIndex], 5)} ${channel.unit}`));
    b.addEventListener('click', () => {if (hidden.has(i)) hidden.delete(i); else hidden.add(i); scheduleCharts();}); box.append(b);
    if (hidden.has(i)) return;
    lines.push({x: t, y: channel.values, color: colors[i % colors.length]});
    const sp = spectra(s)[i]; if (sp) frequencyLines.push({...sp, color: colors[i % colors.length]});
  });
  if (baseline?.snapshot.traces && baseline !== current) {
    const bs = baseline.snapshot;
    const matches = matchChannels(s.traces.series, bs.traces.series)
      .filter(({currentIndex}) => keyFor(s.traces.series[currentIndex]) === group && !hidden.has(currentIndex));
    for (const {currentIndex, baselineIndex} of matches) {
      const ch = bs.traces.series[baselineIndex], color = colors[currentIndex % colors.length];
      lines.push({x: bs.traces.time_s, y: ch.values, color, dashed:true});
      const sp = spectra(bs)[baselineIndex]; if (sp) frequencyLines.push({...sp, color, dashed:true});
      const covered = at >= bs.traces.time_s[0] && at <= bs.traces.time_s.at(-1);
      const index = nearest(bs.traces.time_s, at);
      box.append(element('span', `┄ Baseline: ${ch.label} · ${covered ? `${format(ch.values[index], 5)} ${ch.unit} at ${format(bs.traces.time_s[index], 6)} s` : 'outside recorded time range'}`, 'small muted'));
    }
    if (!matches.length && s.traces.series.some((ch,i) => keyFor(ch) === group && !hidden.has(i)))
      box.append(element('span', 'No unique baseline channel has the same name and declared unit.', 'small muted'));
  }
  plotLayout = drawPlot($('trace'), lines, {range, cursor: at, xunit: t.at(-1) < 1 ? 'ms' : 's', yunit});
  $('cursor-value').textContent = `${format(at, 5)} s`;
  const maxFrequency = frequencyLines.length ? Math.max(...frequencyLines.map(sp => sp.x.at(-1))) : 1;
  drawPlot($('spectrum'), frequencyLines, {range:[0, maxFrequency], xunit:'Hz', yunit:frequencyLines.length ? yunit : '', positive:true});
  $('spectrum-note').textContent = frequencyLines.length ? 'Full-record, single-sided amplitude · Hann coherent-gain correction · no normalization or inferred fundamental.'
    : 'Spectrum unavailable: this selection is not uniformly sampled audio-rate pressure data.';
}
async function runExperiment(e) {
  e?.preventDefault(); if (job) return;
  if (importing || systemLoading) return notify('Finish reading or selecting the current file before starting an experiment.');
  if (meshWorkspace.active || analysisWorkspace.active) return notify('Choose “New native experiment” to return to the solver controls.');
  if (!$('experiment-form').reportValidity()) return;
  let input; try {input = values();} catch (error) {return notify(error.message, true);}
  await status(); if (!engine.ready) return notify('Build the native example, then click the engine indicator to refresh.', true);
  if (job || importing || systemLoading) return;
  stopAudio(); const controller = new AbortController(); job = controller;
  syncRunControls(); $('cancel').hidden = false; $('parameters').disabled = true; document.body.classList.add('busy'); library();
  const start = performance.now(); const ticker = setInterval(() => {$('activity').textContent = `Native solver running · ${((performance.now() - start) / 1000).toFixed(1)} s elapsed · no partial result published`;}, 250);
  const timeout = setTimeout(() => controller.abort('client-timeout'), 65000);
  try {
    const res = await fetch('/api/run', {method:'POST', headers:{'Content-Type':'application/json', 'x-observatory-token':engine.token}, body:JSON.stringify(input), signal:controller.signal});
    const data = await res.json(); if (!res.ok) throw new Error(data.error || 'Native execution failed.');
    const snapshot = validateSnapshot(data.snapshot); job = null; addRun(snapshot, 'Local engine');
    notify(`Accepted native result · ${((performance.now() - start) / 1000).toFixed(2)} s wall time. Previous runs are retained.`);
  } catch (error) {
    notify(controller.signal.aborted ? (controller.signal.reason === 'client-timeout' ? 'Execution timed out. Previous result retained.' : 'Experiment cancelled. Previous result retained.') : error.message, true);
  } finally {
    clearTimeout(timeout); clearInterval(ticker); job = null; $('cancel').hidden = true; $('parameters').disabled = false;
    document.body.classList.remove('busy'); await status(); library();
  }
}
function describeSystemDraft() {
  try {
    const {summary} = readSystemScene(systemDraft.text);
    systemDraft.notice = `${summary.elements} elements · ${summary.connections} connections · duration ${summary.duration_s} s · step ${summary.step_s} s · sample interval ${summary.sample_every_s} s. Parameters are submitted as authored.`;
    systemDraft.error = false; return true;
  } catch (error) {
    systemDraft.notice = error.message; systemDraft.error = true; return false;
  }
}
function refreshSystemDialog() {
  const editor = $('system-scene-text'); if (!editor) return;
  const blocked = !!job || importing || systemLoading, completed = systemDraft.completed;
  if (editor.value !== systemDraft.text) editor.value = systemDraft.text;
  editor.disabled = blocked;
  $('system-scene-name').textContent = systemDraft.name;
  $('system-file-button').disabled = blocked; $('system-file-input').disabled = blocked;
  $('system-run').disabled = blocked || !engine.system_ready || !systemDraft.text.trim();
  $('system-cancel').hidden = !job;
  $('system-engine-state').textContent = job ? 'A native experiment is running. You can close this dialog and return while it completes.'
    : engine.system_ready ? 'Local system engine ready.' : 'Build the system engine to run scenes. You can prepare a draft now.';
  $('system-setup').hidden = !!engine.system_ready;
  $('system-notice').textContent = systemDraft.notice || 'Choose a scene file or paste its JSON. Your draft stays here when you close this dialog.';
  $('system-notice').classList.toggle('error-text', systemDraft.error);
  $('system-completed').hidden = !completed;
  $('system-completed-name').textContent = completed ? `${completed.name} · ${completed.scene === systemDraft.text ? 'matches the current draft' : 'current draft differs from this result'}` : '';
  $('system-select-channels').disabled = blocked || !completed;
  $('system-export-report').disabled = !completed;
}
function systemSceneDialog() {
  if (importing || systemLoading) return notify('Finish reading or selecting the current file first.');
  const box = modal('Run system scene');
  box.append(element('p', 'Run a self-contained system scene with the native kernel. Version 1 accepts quantities with explicit units. Version 0 accepts SI numbers.'));
  const controls = element('div', null, 'system-file-row');
  const pick = element('button', 'Choose scene file…', 'button secondary'); pick.id = 'system-file-button';
  const file = element('input'); file.id = 'system-file-input'; file.type = 'file'; file.accept = '.json,application/json'; file.hidden = true;
  const name = element('span', null, 'small'); name.id = 'system-scene-name';
  pick.addEventListener('click', () => file.click());
  file.addEventListener('change', async () => {
    const selected = file.files[0]; file.value = ''; if (!selected || job || importing || systemLoading) return;
    systemLoading = true; syncRunControls();
    try {
      if (selected.size > SYSTEM_LIMITS.bytes) throw new Error('System scenes must be UTF-8 JSON of at most 1 MiB.');
      const text = await selected.text();
      if (new TextEncoder().encode(text).length > SYSTEM_LIMITS.bytes) throw new Error('System scenes must be UTF-8 JSON of at most 1 MiB.');
      systemDraft.text = text; systemDraft.name = selected.name.slice(0, 190) || 'Native system scene';
      describeSystemDraft();
    } catch (error) {systemDraft.notice = error.message; systemDraft.error = true; notify(error.message, true);}
    finally {systemLoading = false; syncRunControls();}
  });
  controls.append(pick, name, file);
  const label = element('label', 'Scene JSON'); label.htmlFor = 'system-scene-text';
  const editor = element('textarea'); editor.id = 'system-scene-text'; editor.rows = 12; editor.spellcheck = false;
  editor.setAttribute('aria-describedby', 'system-notice');
  editor.placeholder = 'Choose a scene file or paste frankensim.system.v1 or v0 JSON here.';
  editor.addEventListener('input', () => {
    systemDraft.text = editor.value; systemDraft.notice = 'Draft edited. Running validates the complete scene before execution.';
    systemDraft.error = false; refreshSystemDialog();
  });
  editor.addEventListener('change', () => {if (systemDraft.text.trim()) describeSystemDraft(); refreshSystemDialog();});
  const notice = element('p'); notice.id = 'system-notice'; notice.setAttribute('role', 'status');
  const engineState = element('p'); engineState.id = 'system-engine-state'; engineState.setAttribute('role', 'status');
  const setup = element('div', null, 'setup'); setup.id = 'system-setup';
  const refresh = element('button', 'Refresh engine status', 'text-button'); refresh.addEventListener('click', () => status(true));
  setup.append(element('strong', 'Enable native system scenes'), element('code', SYSTEM_BUILD), refresh);
  const run = element('button', 'Run scene locally', 'button primary'); run.id = 'system-run'; run.addEventListener('click', runSystemScene);
  const cancel = element('button', 'Cancel experiment', 'button danger'); cancel.id = 'system-cancel'; cancel.addEventListener('click', () => job?.abort());
  const completed = element('section', null, 'system-completed'); completed.id = 'system-completed';
  const completedName = element('p'); completedName.id = 'system-completed-name';
  const select = element('button', 'Choose recorded channels', 'button secondary'); select.id = 'system-select-channels'; select.addEventListener('click', selectSystemChannels);
  const exportReport = element('button', 'Export full native report', 'button secondary'); exportReport.id = 'system-export-report';
  exportReport.addEventListener('click', () => {const result = systemDraft.completed; if (result) downloadSystemReport(result.report, result.name);});
  const reportActions = element('div', null, 'system-file-row'); reportActions.append(select, exportReport);
  completed.append(element('h3', 'Completed native report'), completedName,
    element('p', 'The full report includes the native ledger, final states and every reported channel. It stays available here if you dismiss channel selection. Export it to keep a durable copy.'), reportActions);
  const details = element('details', null, 'system-support'); details.append(element('summary', 'Supported scenes and local limits'),
    element('p', 'Use self-contained mechanical, electrical, thermal, control or scalar hydraulic elements. Tracked canonical .fsim gallery assemblies run directly via Run assembly; arbitrary external material packs and custom CLI workflows use the native CLI separately.'),
    element('p', 'Repository examples: examples/system/dc_motor.json, parallel_rlc.json, heated_body.json, feedback_position.json and driven_oscillator.json.'),
    element('p', `Limits: 1 MiB scene, ${SYSTEM_LIMITS.elements} elements, ${SYSTEM_LIMITS.connections} connections, ${SYSTEM_LIMITS.steps.toLocaleString()} planned steps, ${SYSTEM_LIMITS.samples.toLocaleString()} samples and ${SYSTEM_LIMITS.sampledValues.toLocaleString()} recorded values. Execution is limited to 60 seconds. Set sample_every in v1 or sample_every_s in v0 to control recorded output.`),
    element('p', 'Supported element kinds:'), element('code', SYSTEM_KINDS.join(', ')),
    element('p', 'The native kernel checks the physical model. Scene parameters and recorded times are never adjusted by the viewer. Drafts and unselected reports remain available for this page session.'));
  box.append(controls, label, editor, notice, engineState, setup, run, cancel, completed, details);
  refreshSystemDialog(); void status();
}
function refreshAssemblyDialog() {
  const select = $('assembly-select'); if (!select) return;
  const entry = galleryEntry(assemblyDraft.id) ?? ASSEMBLY_GALLERY[0];
  const blocked = !!job || importing || systemLoading;
  const modified = assemblyDraft.loadedId === entry.id && assemblyDraft.source !== assemblyDraft.baseSource;
  if (select.value !== entry.id) select.value = entry.id;
  select.disabled = blocked;
  const analysisSelect = $('assembly-analysis');
  const existingModes = Array.from(analysisSelect.options).map(o => o.value).join(',');
  if (existingModes !== entry.analyses.join(',')) {
    analysisSelect.replaceChildren(...entry.analyses.map(mode => new Option(mode, mode)));
  }
  if (!entry.analyses.includes(assemblyDraft.analysis)) assemblyDraft.analysis = entry.defaultAnalysis;
  analysisSelect.value = assemblyDraft.analysis;
  analysisSelect.disabled = blocked || entry.analyses.length <= 1;
  $('assembly-summary').textContent = `${entry.summary} (${entry.file} · ${entry.materials.length + entry.interfaces.length} pinned card ${entry.materials.length + entry.interfaces.length === 1 ? 'pack' : 'packs'})`;
  const editor = $('assembly-source');
  if (editor.value !== assemblyDraft.source) editor.value = assemblyDraft.source;
  editor.disabled = blocked || assemblyDraft.loading || assemblyDraft.loadedId !== entry.id;
  $('assembly-reset').disabled = blocked || assemblyDraft.loading || !modified;
  $('assembly-edit-state').textContent = assemblyDraft.loading ? 'Loading tracked .fsim source…'
    : modified ? 'Edited local copy · runs with this entry’s pinned tracked card packs'
      : assemblyDraft.loadedId === entry.id ? 'Matches tracked gallery file'
        : 'Ready to run tracked gallery file';
  $('assembly-run').disabled = blocked || assemblyDraft.loading || !engine.system_ready;
  $('assembly-cancel').hidden = !job;
  $('assembly-engine-state').textContent = job ? 'A native experiment is running. You can close this dialog and return while it completes.'
    : engine.system_ready ? 'Local frankensim CLI ready.' : 'Build frankensim (fs-cli) to run canonical .fsim assemblies locally.';
  $('assembly-setup').hidden = !!engine.system_ready;
  $('assembly-notice').textContent = assemblyDraft.notice || 'Choose any tracked gallery assembly and analysis mode. Edit the .fsim text to test counterfactuals without changing files on disk.';
  $('assembly-notice').classList.toggle('error-text', assemblyDraft.error);
}
async function loadAssemblySource(id) {
  const entry = galleryEntry(id); if (!entry) return;
  const seq = ++assemblyDraft.seq;
  assemblyDraft.loading = true; assemblyDraft.notice = ''; assemblyDraft.error = false;
  refreshAssemblyDialog();
  try {
    const res = await fetch('/api/assemblies/' + encodeURIComponent(entry.id));
    const data = await res.json();
    if (seq !== assemblyDraft.seq) return;
    if (!res.ok) throw new Error(data.error || 'Could not load tracked gallery source.');
    assemblyDraft.baseSource = data.source;
    assemblyDraft.source = data.source;
    assemblyDraft.loadedId = entry.id;
  } catch (error) {
    if (seq !== assemblyDraft.seq) return;
    assemblyDraft.baseSource = ''; assemblyDraft.source = ''; assemblyDraft.loadedId = null;
    assemblyDraft.notice = error.message; assemblyDraft.error = true;
  } finally {
    if (seq === assemblyDraft.seq) {assemblyDraft.loading = false; refreshAssemblyDialog();}
  }
}
function assemblyDialog() {
  if (importing || systemLoading) return notify('Finish reading or selecting the current file first.');
  const box = modal('Run canonical .fsim assembly');
  box.append(element('p', 'Execute a tracked gallery assembly directly through frankensim run + explain with its pinned measured material packs, then inspect probes and 8-term verdicts in the Analysis Workspace.'));
  const grid = element('div', null, 'assembly-pick-grid');
  const pickWrap = element('div');
  const pickLabel = element('label', 'Tracked gallery assembly'); pickLabel.htmlFor = 'assembly-select';
  const select = element('select'); select.id = 'assembly-select';
  for (const entry of ASSEMBLY_GALLERY) select.append(new Option(`${entry.title} (${entry.id}.fsim)`, entry.id));
  pickWrap.append(pickLabel, select);
  const modeWrap = element('div');
  const modeLabel = element('label', 'Analysis mode'); modeLabel.htmlFor = 'assembly-analysis';
  const analysisSelect = element('select'); analysisSelect.id = 'assembly-analysis';
  modeWrap.append(modeLabel, analysisSelect);
  grid.append(pickWrap, modeWrap);
  const summary = element('p', '', 'small muted'); summary.id = 'assembly-summary';
  const row = element('div', null, 'system-file-row');
  const reset = element('button', 'Reset to tracked file', 'small-button'); reset.id = 'assembly-reset';
  const editState = element('span', '', 'small muted'); editState.id = 'assembly-edit-state';
  row.append(reset, editState);
  const srcLabel = element('label', 'Assembly source (.fsim)'); srcLabel.htmlFor = 'assembly-source';
  const editor = element('textarea'); editor.id = 'assembly-source'; editor.rows = 12; editor.spellcheck = false;
  editor.setAttribute('aria-describedby', 'assembly-notice');
  const notice = element('p'); notice.id = 'assembly-notice'; notice.setAttribute('role', 'status');
  const engineState = element('p'); engineState.id = 'assembly-engine-state'; engineState.setAttribute('role', 'status');
  const setup = element('div', null, 'setup'); setup.id = 'assembly-setup';
  const refresh = element('button', 'Refresh engine status', 'text-button'); refresh.addEventListener('click', () => status(true));
  setup.append(element('strong', 'Enable canonical .fsim execution'), element('code', SYSTEM_BUILD), refresh);
  const run = element('button', 'Run assembly locally', 'button primary'); run.id = 'assembly-run'; run.addEventListener('click', runAssemblyGallery);
  const cancel = element('button', 'Cancel experiment', 'button danger'); cancel.id = 'assembly-cancel'; cancel.addEventListener('click', () => job?.abort());
  const details = element('details', null, 'system-support');
  details.append(element('summary', 'Execution contract & security boundary'),
    element('p', `Each gallery entry uses a server-pinned list of tracked material/interface packs from examples/assemblies/ and crates/fs-vkplate/packs/. Local edits stay in an isolated temporary directory and never modify files in the repository. Source limit: ${ASSEMBLY_LIMITS.bytes / 1024} KiB; report limit: 8 MiB; wall budget: 60 seconds.`),
    element('p', 'Arbitrary external pack paths and custom CLI flags remain native-CLI only.'));
  select.addEventListener('change', () => {
    const entry = galleryEntry(select.value); if (!entry) return;
    assemblyDraft.id = entry.id; assemblyDraft.analysis = entry.defaultAnalysis;
    void loadAssemblySource(entry.id);
  });
  analysisSelect.addEventListener('change', () => {
    assemblyDraft.analysis = analysisSelect.value; refreshAssemblyDialog();
  });
  editor.addEventListener('input', () => {
    assemblyDraft.source = editor.value; assemblyDraft.notice = ''; assemblyDraft.error = false;
    refreshAssemblyDialog();
  });
  reset.addEventListener('click', () => {
    assemblyDraft.source = assemblyDraft.baseSource; assemblyDraft.notice = 'Restored tracked gallery file.'; assemblyDraft.error = false;
    refreshAssemblyDialog();
  });
  box.append(grid, summary, row, srcLabel, editor, notice, engineState, setup, run, cancel, details);
  refreshAssemblyDialog(); void status();
  if (assemblyDraft.loadedId !== assemblyDraft.id && !assemblyDraft.loading) void loadAssemblySource(assemblyDraft.id);
}
async function runAssemblyGallery() {
  if (job || importing || systemLoading || assemblyDraft.loading) return;
  const readDraft = () => {
    const entry = galleryEntry(assemblyDraft.id);
    if (!entry) return null;
    const analysis = entry.analyses.includes(assemblyDraft.analysis) ? assemblyDraft.analysis : entry.defaultAnalysis;
    const modified = assemblyDraft.loadedId === entry.id && assemblyDraft.source !== assemblyDraft.baseSource;
    return {entry, analysis, modified, source: modified ? assemblyDraft.source : null};
  };
  const initial = readDraft(); if (!initial) return;
  if (initial.modified) {
    if (!initial.source.trim()) {assemblyDraft.notice = 'Assembly source must be non-empty UTF-8 text.'; assemblyDraft.error = true; refreshAssemblyDialog(); return;}
    if (new TextEncoder().encode(initial.source).length > ASSEMBLY_LIMITS.bytes) {
      assemblyDraft.notice = `Assembly source exceeds the ${ASSEMBLY_LIMITS.bytes / 1024} KiB limit.`; assemblyDraft.error = true; refreshAssemblyDialog(); return;
    }
  }
  await status(); if (job || importing || systemLoading || assemblyDraft.loading) return;
  if (!engine.system_ready) {assemblyDraft.notice = 'Build frankensim (fs-cli), then refresh its status.'; assemblyDraft.error = true; refreshAssemblyDialog(); return;}
  const draftNow = readDraft(); if (!draftNow) return;
  if (draftNow.modified) {
    if (!draftNow.source.trim()) {assemblyDraft.notice = 'Assembly source must be non-empty UTF-8 text.'; assemblyDraft.error = true; refreshAssemblyDialog(); return;}
    if (new TextEncoder().encode(draftNow.source).length > ASSEMBLY_LIMITS.bytes) {
      assemblyDraft.notice = `Assembly source exceeds the ${ASSEMBLY_LIMITS.bytes / 1024} KiB limit.`; assemblyDraft.error = true; refreshAssemblyDialog(); return;
    }
  }
  const {entry, analysis, modified, source} = draftNow;
  stopAudio(); const controller = new AbortController(); job = controller;
  $('cancel').hidden = false; $('parameters').disabled = true; document.body.classList.add('busy'); syncRunControls(); library();
  const start = performance.now();
  const ticker = setInterval(() => {$('activity').textContent = `Native assembly (${entry.id} · ${analysis}) running · ${((performance.now() - start) / 1000).toFixed(1)} s elapsed · no partial result published`;}, 250);
  const timeout = setTimeout(() => controller.abort('client-timeout'), 65000);
  try {
    const payload = modified ? {id: entry.id, analysis, source} : {id: entry.id, analysis};
    const res = await fetch('/api/assembly/run', {method: 'POST', headers: {'Content-Type': 'application/json', 'x-observatory-token': engine.token},
      body: JSON.stringify(payload), signal: controller.signal});
    const data = await res.json(); if (!res.ok) throw new Error(data.error || 'Native assembly execution failed.');
    const title = `${entry.title} · ${analysis}${data.modified ? ' (edited)' : ''}`;
    const snapshot = readAnalysisReport(data.report, title);
    job = null;
    addRun(snapshot, 'Local engine');
    assemblyDraft.notice = `Completed ${entry.id} (${analysis}) in ${((performance.now() - start) / 1000).toFixed(2)} s wall time.`;
    assemblyDraft.error = false;
    if ($('assembly-select')) $('dialog').close();
    notify(`Accepted native assembly result (${entry.id} · ${analysis}) in ${((performance.now() - start) / 1000).toFixed(2)} s.`);
  } catch (error) {
    assemblyDraft.notice = controller.signal.aborted ? (controller.signal.reason === 'client-timeout' ? 'Execution timed out. Previous results and draft retained.' : 'Experiment cancelled. Previous results and draft retained.')
      : `${error.message} Previous results and draft retained.`;
    assemblyDraft.error = true; notify(assemblyDraft.notice, true);
  } finally {
    clearTimeout(timeout); clearInterval(ticker); job = null; $('cancel').hidden = true; $('parameters').disabled = false;
    document.body.classList.remove('busy'); await status(); library();
  }
}
async function runSystemScene() {
  if (job || importing || systemLoading) return;
  if (!describeSystemDraft()) {refreshSystemDialog(); return notify(systemDraft.notice, true);}
  await status(); if (job || importing || systemLoading) return;
  if (!engine.system_ready) {systemDraft.notice = 'Build the native system engine, then refresh its status.'; systemDraft.error = true; refreshSystemDialog(); return;}
  // Keep the authored text intact; the companion validates and serializes its own input copy.
  if (!describeSystemDraft()) {refreshSystemDialog(); return notify(systemDraft.notice, true);}
  const sourceText = systemDraft.text, sourceName = systemDraft.name;
  stopAudio(); const controller = new AbortController(); job = controller;
  $('cancel').hidden = false; $('parameters').disabled = true; document.body.classList.add('busy'); syncRunControls(); library();
  const start = performance.now(); let completed = false;
  const ticker = setInterval(() => {$('activity').textContent = `Native system running · ${((performance.now() - start) / 1000).toFixed(1)} s elapsed · no partial result published`;}, 250);
  const timeout = setTimeout(() => controller.abort('client-timeout'), 65000);
  try {
    const res = await fetch('/api/system/run', {method: 'POST', headers: {'Content-Type': 'application/json', 'x-observatory-token': engine.token},
      body: JSON.stringify({scene: sourceText}), signal: controller.signal});
    const data = await res.json(); if (!res.ok) throw new Error(data.error || 'Native system execution failed.');
    readSystemReport(data.report);
    systemDraft.completed = {report: data.report, name: sourceName, scene: sourceText}; completed = true;
    systemDraft.notice = `Native report completed in ${((performance.now() - start) / 1000).toFixed(2)} s wall time. Choose channels to inspect, or export the full report.`;
    systemDraft.error = false;
  } catch (error) {
    systemDraft.notice = controller.signal.aborted ? (controller.signal.reason === 'client-timeout' ? 'Execution timed out. Previous results and draft retained.' : 'Experiment cancelled. Previous results and draft retained.')
      : `${error.message} Previous results and draft retained.`;
    systemDraft.error = true; notify(systemDraft.notice, true);
  } finally {
    clearTimeout(timeout); clearInterval(ticker); job = null; $('cancel').hidden = true; $('parameters').disabled = false;
    document.body.classList.remove('busy'); await status(); library();
  }
  if (completed) await selectSystemChannels();
}
async function selectSystemChannels() {
  const result = systemDraft.completed; if (!result || job || importing || systemLoading) return;
  importing = true; syncRunControls();
  try {
    readSystemReport(result.report);
    const file = {name: 'native-system-report.json', size: new TextEncoder().encode(result.report).length, text: async () => result.report};
    const snapshot = await readImport([file], {chooseChannels: channels => chooseChannels(channels, {native: true})});
    if (snapshot == null) {
      systemDraft.notice = 'Completed report retained. Reopen Run system scene to choose channels or export the full native report.';
      systemDraft.error = false; notify(systemDraft.notice); return;
    }
    snapshot.title = result.name;
    snapshot.source.material = 'Authored parameters from the submitted system scene.';
    addRun(snapshot, 'Local engine', result.report);
    systemDraft.notice = 'Native channels accepted. The complete native report remains available for export or another channel selection.';
    systemDraft.error = false; $('dialog').close(); notify(systemDraft.notice);
  } catch (error) {
    systemDraft.notice = `Signal view unavailable: ${error.message} The completed native report is retained; reopen Run system scene to export it.`;
    systemDraft.error = true; notify(systemDraft.notice, true);
  } finally {importing = false; syncRunControls();}
}
function downloadSystemReport(report, title) {
  const name = (title || 'native-system').replace(/\.json$/i, '').replace(/[^a-z0-9_-]+/gi, '-').slice(0, 70);
  download(report, 'application/json', name + '.native-report.json');
}
function exportNativeReport() {
  if (current?.snapshot.analysis) return download(current.snapshot.report, 'application/json', nameFor('source-report.json'));
  if (!current?.systemReport) return notify('Select a run with a retained native system report first.');
  downloadSystemReport(current.systemReport, current.snapshot.title);
}
function stopAudio() {
  audioGeneration++;
  if (audioSource) {try {audioSource.stop();} catch {} audioSource.disconnect(); audioSource = null;}
  $('stop-audio').disabled = true;
}
async function listen(index) {
  const s = current?.snapshot, channel = s?.traces?.series[index], rate = s && channel && audioRate(s, channel);
  if (!rate) return;
  const scale = Number($('full-scale').value);
  if (!Number.isFinite(scale) || scale < 1e-12 || scale > 1e12) return notify('Shared full scale must be between 1e-12 and 1e12 Pa.', true);
  try {
    stopAudio(); const generation = audioGeneration; audio ||= new AudioContext(); await audio.resume();
    if (generation !== audioGeneration || current?.snapshot !== s) return;
    const buffer = audio.createBuffer(1, channel.values.length, rate), out = buffer.getChannelData(0); let clipped = 0;
    for (let i = 0; i < out.length; i++) {const x = channel.values[i] / scale; if (Math.abs(x) > 1) clipped++; out[i] = Math.max(-1, Math.min(1, x));}
    const source = audio.createBufferSource(); source.buffer = buffer; source.connect(audio.destination); audioSource = source;
    source.onended = () => {source.disconnect(); if (audioSource === source) {audioSource = null; $('stop-audio').disabled = true;}};
    $('stop-audio').disabled = false; source.start();
    $('audio-level').textContent = `Shared full scale ${format(scale)} Pa · ${clipped} clipped samples · no normalization`;
    if (clipped) notify(`${clipped} samples clipped at the selected listening gain. Increase shared full scale to avoid clipping.`, true);
  } catch (error) {stopAudio(); notify(`Audio unavailable: ${error.message}`, true);}
}
function modal(title) {
  $('dialog-title').textContent = title; $('dialog-content').replaceChildren();
  if (!$('dialog').open) $('dialog').showModal(); return $('dialog-content');
}
function help() {
  const box = modal('Your local physics workspace');
  box.append(element('p', 'Run the real heated-section example, execute tracked canonical .fsim gallery assemblies or system scenes, or import existing results. Everything runs on this machine; no account, remote service or dependency download is needed to open the viewer.'));
  box.append(element('h3', 'Enable the native experiment'), element('code', BUILD), element('p', 'Use the normal repository setup with pinned sibling crates. Then refresh the engine indicator. Parameters marked as edited are drafts, not new simulation results.'));
  box.append(element('h3', 'Run a canonical .fsim assembly'), element('code', SYSTEM_BUILD), element('p', 'Choose Run assembly to execute any of the 20 tracked gallery assemblies in examples/assemblies/*.fsim with server-pinned measured material packs (or test local counterfactual edits), opening straight into the Analysis Workspace with probes and 8-term requirement verdicts.'));
  box.append(element('h3', 'Run a system scene'), element('code', SYSTEM_BUILD), element('p', 'Choose Run system scene to open or edit self-contained system JSON. A completed native report can supply up to twelve plotted channels and remains downloadable in full, including its ledger and final states. Closing channel selection keeps the report available in that dialog.'));
  box.append(element('h3', 'Bring your own data'), element('p', 'Drop a snapshot JSON or numeric CSV up to 8 MiB. CSV starts with time_s followed by 1–12 unique channel names; suffixes such as _pa, _k and _n declare units. Times must strictly increase. Missing values and non-finite data are rejected, never filled in.'));
  box.append(element('h3', 'Inspect generic assembly results'), element('p', 'Run a gallery assembly directly or import the JSON from frankensim --json explain <run-id> <ledger>, or an assembly-probe-series report. The analysis workspace shows modal frequencies and damping, stationary quantities, and exact probe values. Plots use recorded indices: transient reports omit timestamps, and harmonic reports omit frequencies and phase. Index comparisons do not establish time, frequency or physical mode alignment. Export source report preserves the complete original input.'));
  box.append(element('h3', 'Explore mesh fields'), element('p', 'Import ASCII VTU from fs-viz, VTR from cooling runs, or recorded mesh JSON. Select a PVD collection with its frame files, or use Import folder for nested paths. The total input limit is 32 MiB. VTK requires coordinate units; PVD also requires recorded time units. Pick points or cells, inspect vector components, and replay recorded frames. Color limits span the whole record; no intermediate physics is synthesized. Use Shift-drag to pan the mesh and the frame controls to inspect time.'));
  box.append(element('h3', 'Move quickly'));
  const table = element('table', null, 'evidence-table');
  for (const [key, action] of [['R', 'Run experiment'], ['I', 'Import a run'], ['⌘ / Ctrl K', 'Command palette'], ['?', 'Open this guide'], ['Esc', 'Close a dialog or cancel a running experiment'], ['Arrow keys on model', 'Rotate camera; + / − zoom; 0 reset'], ['Arrow keys on trace', 'Inspect adjacent samples']]) {
    const row = element('tr'); row.append(element('th', key), element('td', action)); table.append(row);
  }
  box.append(table, element('p', 'The viewport shows two uniform-temperature layers, not a continuous spatial solution. Cold and heated audio are separate, short frozen-state recordings. All lighting, the ground grid and the exaggerated transverse scale are visual aids.'));
}
function appendOriginTable(box) {
  box.append(element('h3', 'Where each part comes from'));
  const t = element('table', null, 'evidence-table');
  for (const [part, origin] of [
    ['Temperatures, stress & receiver pressure', 'Core solve — fs-couple heated_section_sound run as a local native process (server.mjs, protocol.mjs)'],
    ['Native system channels & full report', 'Core solve — fs-cli system scene executed locally. The viewer selects recorded channels; the complete native report is retained unchanged (server.mjs, system-scene.mjs, import-files.mjs)'],
    ['Canonical .fsim gallery runs', 'Core solve — fs-cli run + explain executed locally with server-pinned tracked card packs, opening directly in the Analysis Workspace (server.mjs, assembly-gallery.mjs, analysis-data.mjs)'],
    ['Assembly analysis probes', 'Local or imported fs-cli assembly-probe-series or explain output. Values, units and row order are preserved; missing coordinates and mode shapes are not inferred (analysis-data.mjs, analysis-ui.mjs)'],
    ['Imported mesh fields', 'Data from fs-viz VTU writer, displayed verbatim without inventing values (import-vtu.mjs)'],
    ['Cutaway, traces, spectrum & listening', 'Display and signal analysis only; cutaway transverse scale is exaggerated and each layer is uniform (app.mjs, visuals.mjs)'],
    ['Test fixtures', 'Test doubles, not physics evidence (tests/)'],
  ]) {
    const r = element('tr'); r.append(element('th', part), element('td', origin)); t.append(r);
  }
  box.append(t);
}
function evidence() {
  const box = modal('Evidence, not decoration'), s = current?.snapshot;
  if (!s) {
    box.append(element('p', 'No accepted result is loaded. The model is a geometry preview; the dashboard deliberately leaves numerical readouts empty.'));
    appendOriginTable(box);
    return;
  }
  box.append(element('p', `${current.origin}: ${s.source.model}`), element('p', s.source.material));
  if (current.origin !== 'Local engine') box.append(element('p', 'This data was imported or restored. Its stated source is not authenticated, even when it names a native solver.'));
  if (s.inputs) {
    box.append(element('h3', 'Inputs attached to this result')); const t = element('table', null, 'evidence-table');
    for (const [k, v] of Object.entries(s.inputs)) {const r = element('tr'); r.append(element('th', k), element('td', String(v))); t.append(r);} box.append(t);
  }
  box.append(element('h3', 'Model boundaries'));
  s.source.notes.forEach(note => box.append(element('p', note)));
  if (current.systemReport) box.append(element('p', 'Export native report retains the complete original system report, including channels outside this plot, ledger and final states. Snapshot and CSV exports contain only the selected channels.'));
  box.append(element('p', s.mesh ? `${s.mesh.positions_m.length} source points, ${s.mesh.cell_count} source cells, ${s.mesh.time_s.length} recorded frames. Mesh exports retain all source values. Probe CSV contains the selected entity and component. Display interpolation never changes source samples.` : s.analysis ? `${s.analysis.probes.length} reported probes. CSV retains every value and its one-based source index. Snapshot JSON retains the original report for validated restoration; Export source report reproduces that report unchanged, including any ledger, stage and budget details. Those fields are source claims, not independently verified evidence.` : `${s.traces.time_s.length} original samples per channel. Chart envelopes retain pixel-bin extrema; CSV/JSON exports retain every sample. Spectra use the complete record, not the zoomed view.`));
  appendOriginTable(box);
}
function commands() {
  const box = modal('Jump to an action'), input = element('input'), list = element('div');
  input.placeholder = 'Search actions…'; input.setAttribute('aria-label', 'Search workspace actions'); box.append(input, list);
  const actions = [['Run experiment', 'R', () => $('experiment-form').requestSubmit()], ['Run canonical .fsim assembly', '', assemblyDialog], ['Run system scene', '', systemSceneDialog], ['Import a run or PVD collection', 'I', () => $('file-input').click()], ['Import a results folder', '', () => $('folder-input').click()],
    ['Inspect evidence', '', evidence], ['Export current snapshot', '', exportJSON], [current?.snapshot.analysis ? 'Export original assembly report' : 'Export native report', '', exportNativeReport], ['Pin current run as baseline', '', pin],
    [analysisWorkspace.active ? 'Reset analysis view' : 'Reset camera', '0', () => analysisWorkspace.active ? analysisWorkspace.reset() : activeView().reset()], ['Switch color theme', '', theme], ['Help and shortcuts', '?', help]];
  function populate() {
    list.replaceChildren();
    for (const [label, key, action] of actions.filter(a => a[0].toLowerCase().includes(input.value.toLowerCase()))) {
      const b = element('button', null, 'command-item'); b.append(element('span', label), element('kbd', key || '↵'));
      b.addEventListener('click', () => {$('dialog').close(); action();}); list.append(b);
    }
    if (!list.children.length) list.append(element('p', 'No matching actions.'));
  }
  input.addEventListener('input', populate); input.addEventListener('keydown', e => {
    if (e.key === 'Enter') {e.preventDefault(); list.querySelector('button')?.click();}
    if (e.key === 'ArrowDown') {e.preventDefault(); list.querySelector('button')?.focus();}
  }); populate(); input.focus();
}
function theme() {
  const value = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'; document.documentElement.dataset.theme = value;
  try {localStorage.setItem('frankensim.observatory.theme', value);} catch {}
  if (analysisWorkspace.active) analysisWorkspace.invalidate(); else activeView().invalidate();
  scheduleCharts();
}
function exportJSON() {
  if (!current) return notify('Load a run before exporting.');
  download(JSON.stringify(retainedSnapshot(current.snapshot), null, 2) + '\n', 'application/json', nameFor('json'));
}
function pin() {if (!current) return notify('Load a run before pinning a baseline.'); baseline = current; updateView(); notify(current.snapshot.analysis ? 'Baseline pinned. Matching assembly probes compare by recorded index; time, frequency and physical mode alignment are not established.' : 'Baseline pinned. Matching channel names and declared units compare with dashed lines; mesh probes require matching source geometry.');}
async function importSelected(files) {
  const selected = Array.from(files); if (!selected.length) return;
  if (job) return notify('Cancel the experiment before importing another run.');
  if (importing || systemLoading) return notify('Finish reading or selecting the current file before selecting another run.');
  importing = true; syncRunControls();
  try {
    const kind = importKind(selected);
    const units = kind === 'signal' ? {} : await coordinateUnits(kind === 'collection');
    if (units == null) return;
    notify(kind === 'collection' ? 'Reading the recorded collection…' : 'Reading the selected result…');
    let systemReport;
    const snapshot = await readImport(selected, {...units, chooseChannels, onSystemReport:text => {systemReport = text;}});
    if (snapshot == null) return;
    if (job) throw new Error('An experiment started during import. Cancel it before importing.');
    addRun(snapshot, 'Imported', systemReport); notify(`Imported ${snapshot.title}. Source claims remain unverified.`);
  } catch (e) {notify(`Import refused: ${e.message} Previous result retained.`, true);}
  finally {importing = false; syncRunControls();}
}
function chooseChannels(channels, {native = false} = {}) {
  return new Promise(resolve => {
    const box = modal(native ? 'Choose native recorded channels' : 'Choose recorded channels');
    box.append(element('p', 'Compare up to 12 channels from the same recorded interval. Different intervals are viewed separately, so no samples are trimmed, filled or interpolated. Units keep separate plot tabs.'));
    if (native) box.append(element('p', 'The full native report is kept separately. Close this dialog and reopen Run system scene whenever you want to select again or export every reported channel, ledger and final state.'));
    const intervals = new Map();
    for (const channel of channels.filter(c => !c.issue)) {
      const key = JSON.stringify([channel.start_s, channel.end_s, channel.sample_count]);
      if (!intervals.has(key)) intervals.set(key, []);
      intervals.get(key).push(channel);
    }
    const label = element('label', 'Recorded interval'); label.htmlFor = 'import-interval';
    const select = element('select'); select.id = 'import-interval';
    for (const [key, group] of intervals) {
      const {start_s, end_s, sample_count} = group[0];
      select.append(new Option(`${start_s}–${end_s} s · ${sample_count} samples · ${group.length} channels`, key));
    }
    const list = element('div'); list.id = 'import-channels';
    const count = element('p'); count.setAttribute('role', 'status');
    const button = element('button', native ? 'View native channels' : 'Import channels', 'button primary'); button.id = 'confirm-signal-import';
    let chosen = new Set(), toggles = [];
    const refresh = () => {
      for (const {name, toggle, mark} of toggles) {
        const selected = chosen.has(name);
        toggle.setAttribute('aria-pressed', String(selected));
        toggle.disabled = !selected && chosen.size >= 12;
        mark.textContent = selected ? 'Selected ✓' : 'Select';
      }
      count.textContent = `${chosen.size} of ${toggles.length} channels selected in this interval (maximum 12).`;
      button.disabled = chosen.size === 0;
    };
    const showInterval = () => {
      const group = intervals.get(select.value) ?? [];
      chosen = new Set(group.length <= 12 ? group.map(c => c.name) : []);
      list.replaceChildren(); toggles = [];
      for (const {name, unit} of group) {
        const toggle = element('button', null, 'command-item');
        const mark = element('span');
        toggle.append(element('span', `${name} (${unit})`), mark);
        toggle.addEventListener('click', () => {
          if (chosen.has(name)) chosen.delete(name); else chosen.add(name);
          refresh();
        });
        toggles.push({name, toggle, mark}); list.append(toggle);
      }
      refresh();
    };
    select.addEventListener('change', showInterval);
    const close = () => resolve(null);
    $('dialog').addEventListener('close', close, {once:true});
    button.addEventListener('click', () => {
      $('dialog').removeEventListener('close', close);
      resolve((intervals.get(select.value) ?? []).filter(c => chosen.has(c.name)).map(c => c.name));
      $('dialog').close();
    });
    box.append(label, select, list, count, button);
    const unavailable = channels.filter(c => c.issue);
    if (unavailable.length) {
      const details = element('details'); details.append(element('summary', `${unavailable.length} unavailable ${unavailable.length === 1 ? 'channel' : 'channels'}`));
      for (const channel of unavailable) details.append(element('p', `${channel.name}: ${channel.issue}`));
      box.append(details);
    }
    if (!intervals.size) {
      select.disabled = true;
      box.append(element('p', 'No channel has two or more continuous finite samples. See the unavailable channels for the recorded problems.'));
    }
    showInterval(); select.focus();
  });
}
function coordinateUnits(collection = false) {
  return new Promise(resolve => {
    const box = modal(collection ? 'Declare the recorded collection units' : 'Declare the mesh coordinate unit');
    box.append(element('p', 'VTK coordinates do not necessarily declare units. Choose the unit used by the exporter. Field Unit attributes are retained unchanged.'));
    const label = element('label', 'Coordinate unit'); label.htmlFor = 'import-length-unit';
    const select = element('select'); select.id = 'import-length-unit';
    for (const [value, text] of [['', 'Choose explicitly…'], ['m', 'Metres (m)'], ['mm', 'Millimetres (mm)'], ['cm', 'Centimetres (cm)']]) {
      const option = element('option', text); option.value = value; select.append(option);
    }
    box.append(label, select);
    let clock;
    if (collection) {
      box.append(element('p', 'PVD timesteps must be recorded physical times. Choose their unit; frame numbers alone do not establish elapsed time.'));
      const clockLabel = element('label', 'Recorded time unit'); clockLabel.htmlFor = 'import-time-unit';
      clock = element('select'); clock.id = 'import-time-unit';
      for (const [value, text] of [['', 'Choose explicitly…'], ['s', 'Seconds (s)'], ['ms', 'Milliseconds (ms)'], ['us', 'Microseconds (µs)']]) {
        const option = element('option', text); option.value = value; clock.append(option);
      }
      box.append(clockLabel, clock);
    }
    const button = element('button', collection ? 'Import recorded sequence' : 'Import mesh', 'button primary');
    button.id = 'confirm-mesh-import'; button.disabled = true;
    const ready = () => {button.disabled = !select.value || (collection && !clock.value);};
    select.addEventListener('change', ready); clock?.addEventListener('change', ready);
    const close = () => {resolve(null);}; $('dialog').addEventListener('close', close, {once: true});
    button.addEventListener('click', () => {
      $('dialog').removeEventListener('close', close);
      resolve({lengthUnit: select.value, timeUnit: clock?.value}); $('dialog').close();
    });
    box.append(button); select.focus();
  });
}
for (const id of ['voltage', 'duration', 'resistivity']) {
  $(id + '-range').addEventListener('input', () => {$(id).value = $(id + '-range').value; draft();});
  $(id).addEventListener('input', () => {$(id + '-range').value = $(id).value; draft();});
}
for (const id of ['support', 'strain', 'limit']) $(id).addEventListener('input', draft);
$('experiment-form').addEventListener('submit', runExperiment);
$('run-assembly').addEventListener('click', assemblyDialog);
$('run-system').addEventListener('click', systemSceneDialog);
$('cancel').addEventListener('click', () => job?.abort());
$('engine-status').addEventListener('click', () => status(true));
for (const id of ['import', 'import-nav']) $(id).addEventListener('click', () => $('file-input').click());
$('import-folder').addEventListener('click', () => $('folder-input').click());
for (const id of ['file-input', 'folder-input']) $(id).addEventListener('change', e => {importSelected(e.target.files); e.target.value = '';});
for (const id of ['help', 'footer-help']) $(id).addEventListener('click', help);
for (const id of ['show-evidence', 'evidence-nav']) $(id).addEventListener('click', evidence);
$('command').addEventListener('click', commands); $('theme').addEventListener('click', theme);
$('close-dialog').addEventListener('click', () => $('dialog').close());
$('dialog').addEventListener('click', e => {if (e.target === $('dialog')) {const r = $('dialog').getBoundingClientRect(); if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) $('dialog').close();}});
$('copy-build').addEventListener('click', async () => {try {await navigator.clipboard.writeText(BUILD); notify('Build command copied.');} catch {help();}});
$('library-nav').addEventListener('click', () => {$('runs-heading').scrollIntoView({block:'center', behavior:matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth'}); $('run-list').querySelector('button')?.focus({preventScroll:true});});
$('studio-nav').addEventListener('click', () => {$('workspace').scrollIntoView({block:'start'}); $('workspace').focus({preventScroll:true});});
$('field').addEventListener('change', updateView);
for (const id of ['cold', 'hot']) $(id).addEventListener('click', () => {state = id; updateView();});
for (const [id, index] of [['core', 0], ['sleeve', 1]]) $(id).addEventListener('click', () => {layer = index; updateView();});
$('zoom-in').addEventListener('click', () => activeView().zoomBy(1.15)); $('zoom-out').addEventListener('click', () => activeView().zoomBy(1 / 1.15));
$('reset-view').addEventListener('click', () => activeView().reset());
$('snapshot-image').addEventListener('click', () => {if (analysisWorkspace.active) return analysisWorkspace.screenshot(download, nameFor('png')); if (meshWorkspace.active) return meshWorkspace.screenshot(download, nameFor('png')); scene.draw(); $('scene').toBlob(blob => {if (blob) download(blob, 'image/png', nameFor('png'));});});
$('export-json').addEventListener('click', exportJSON); $('export-native-report').addEventListener('click', exportNativeReport);
$('export-csv').addEventListener('click', () => {if (current) download(analysisWorkspace.active ? analysisWorkspace.csv() : toCSV(meshWorkspace.active ? {traces: meshWorkspace.trace()} : current.snapshot), 'text/csv', nameFor('csv'));});
$('pin-baseline').addEventListener('click', pin); $('clear-baseline').addEventListener('click', () => {baseline = null; updateView();});
$('listen-cold').addEventListener('click', () => listen(0)); $('listen-hot').addEventListener('click', () => listen(1)); $('stop-audio').addEventListener('click', stopAudio);
$('zoom').addEventListener('change', scheduleCharts);
function cursorTo(time) {
  if (!current || analysisWorkspace.active) return;
  if (meshWorkspace.active) return meshWorkspace.cursor(time);
  const t = current.snapshot.traces.time_s; cursorIndex = nearest(t, time);
  $('cursor').value = String((t[cursorIndex] - t[0]) / (t.at(-1) - t[0]) * 1000); scheduleCharts();
}
$('cursor').addEventListener('input', () => {if (current?.snapshot.traces && !meshWorkspace.active) {const t = current.snapshot.traces.time_s; cursorTo(t[0] + Number($('cursor').value) / 1000 * (t.at(-1) - t[0]));}});
$('trace').addEventListener('pointerdown', e => {const plot = meshWorkspace.active ? meshWorkspace.plot : plotLayout; if (plot) {const x = e.clientX - $('trace').getBoundingClientRect().left; cursorTo(plot.range[0] + (x - plot.start) / plot.width * (plot.range[1] - plot.range[0]));}});
$('trace').addEventListener('keydown', e => {if (current && !analysisWorkspace.active && ['ArrowLeft', 'ArrowRight'].includes(e.key)) {e.preventDefault(); if (meshWorkspace.active) return meshWorkspace.step(e.key === 'ArrowLeft' ? -1 : 1); cursorIndex = Math.max(0, Math.min(current.snapshot.traces.time_s.length - 1, cursorIndex + (e.key === 'ArrowLeft' ? -1 : 1))); cursorTo(current.snapshot.traces.time_s[cursorIndex]);}});
new ResizeObserver(scheduleCharts).observe($('trace')); new ResizeObserver(scheduleCharts).observe($('spectrum'));
document.addEventListener('visibilitychange', () => {if (!document.hidden) {activeView().invalidate(); scheduleCharts();}});
document.addEventListener('keydown', e => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {e.preventDefault(); if ($('dialog').open) $('dialog').close(); else commands(); return;}
  if (!$('dialog').open && e.key === 'Escape' && job) {job.abort(); return;}
  if ($('dialog').open || e.metaKey || e.ctrlKey || e.altKey || ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
  if (e.key === 'Escape' && job) {job.abort(); return;}
  if (e.key.toLowerCase() === 'r') {e.preventDefault(); $('experiment-form').requestSubmit();}
  if (e.key.toLowerCase() === 'i') {e.preventDefault(); $('file-input').click();}
  if (e.key === '?') {e.preventDefault(); help();}
});
let dragDepth = 0;
document.addEventListener('dragenter', e => {if (e.dataTransfer.types.includes('Files')) {dragDepth++; $('drop-zone').hidden = false;}});
document.addEventListener('dragleave', () => {if (--dragDepth <= 0) {dragDepth = 0; $('drop-zone').hidden = true;}});
document.addEventListener('dragover', e => {if (e.dataTransfer.types.includes('Files')) {e.preventDefault(); e.dataTransfer.dropEffect = 'copy';}});
document.addEventListener('drop', e => {e.preventDefault(); dragDepth = 0; $('drop-zone').hidden = true; importSelected(e.dataTransfer.files);});
window.addEventListener('pagehide', () => {job?.abort(); meshWorkspace.pause(); stopAudio(); audio?.close();});
try {const saved = localStorage.getItem('frankensim.observatory.theme'); if (['dark', 'light'].includes(saved)) document.documentElement.dataset.theme = saved;} catch {}
restore(); updateView(); status();
