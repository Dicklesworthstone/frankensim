import {ENERGY_TERMS, MAX_BYTES, validateSnapshot as validateSignalSnapshot, validateInputs, toCSV, audioRate, matchChannels, peakDifferences, stepDifferences, finalTrials} from './protocol.mjs';
import {refinedSources} from './assembly-runtime.mjs';
import {SectionView, drawPlot, format, palette, nearest, spectrum} from './visuals.mjs';
import {MESH_SCHEMA, validateMeshSnapshot} from './mesh-data.mjs';
import {importKind, readFinBundle, readFinGrid, readImport} from './import-files.mjs';
import {MeshWorkspace} from './mesh-ui.mjs';
import {SYSTEM_BUILD, SYSTEM_EXAMPLES, SYSTEM_LIMITS, SYSTEM_KINDS, readSystemScene, readSystemReport} from './system-scene.mjs';
import {ASSEMBLY_GALLERY, ASSEMBLY_LIMITS, BLOCK_PRECISIONS, COOLING_STUDIES, FIN_STUDIES, GEOMETRY_STUDIES, RADIATING_PLATES, SELECTED_SLAB_UQ, UNCERTAINTY_STUDIES, changeInput, changePrecision, coolingProjectName, coveredSlab, elevatorVariant, fixedFaceSlab, galleryEntry, readAssemblyFile, readAssemblyRequest, readGalleryUncertainty, readSourceDesign, trialValues} from './assembly-gallery.mjs';
import {otisReplay} from './otis-view.mjs';
import {ANALYSIS_SCHEMA, readAnalysisReport, readPlateSensitivity, readProbabilityStudy, readStartupPair, validateAnalysisSnapshot} from './analysis-data.mjs';
import {AnalysisWorkspace} from './analysis-ui.mjs';
const validateSnapshot = raw => raw?.schema === MESH_SCHEMA ? validateMeshSnapshot(raw)
  : raw?.schema === ANALYSIS_SCHEMA ? validateAnalysisSnapshot(raw) : validateSignalSnapshot(raw);
const $ = id => document.getElementById(id);
const element = (tag, text, className) => {const n = document.createElement(tag); if (text != null) n.textContent = text; if (className) n.className = className; return n;};
const BUILD = 'cargo build --release -p fs-couple --example heated_section_sound';
const STORE = 'frankensim.observatory.runs.v1';
let engine = {ready: false, material: 'synthetic'}, job = null, runs = [], current = null, baseline = null;
let importing = false;
let reopenLiveProbability = null;
let reopenLiveSensitivity = null;
let steadyProjectVersion = 9;
let systemLoading = false;
const systemDraft = {id:'', text:'', name:'Native system scene', completed:null, notice:'', error:false};
const sceneDrafts = new Map();
const assemblyDraft = {
  id: ASSEMBLY_GALLERY[0].id, analysis: ASSEMBLY_GALLERY[0].defaultAnalysis,
  studyLimit: null, studyTarget: null,
  baseSource: '', source: '', editLabel: '', loadedId: null, loading: false, notice: '', error: false, seq: 0,
};
let state = 'hot', layer = 0, group = 'Pa', hidden = new Set(), cursorIndex = 0, plotLayout = null;
let audio = null, audioSource = null, audioGeneration = 0, noticeTimer, rendering = false;
const fftCache = new WeakMap();
const scene = new SectionView($('scene'), selected => {layer = selected; updateView();});
const meshWorkspace = new MeshWorkspace({notify, showGridStudy, onBack: () => {current = null; updateView();},
  exportHistory: traces => download(toCSV({traces}), 'text/csv', nameFor('history.csv')),
  exportComparison: traces => download(toCSV({traces}), 'text/csv', nameFor('comparison.csv'))});
const analysisWorkspace = new AnalysisWorkspace({notify, download, onBack: () => {current = null; updateView();}});
const activeView = () => meshWorkspace.active ? meshWorkspace.view : scene;
$('drop-zone').querySelector('span').textContent = 'Gallery or cooling .fsim · 256 KiB / VTU/VTR, cooling report + field + optional sizing JSON, mesh JSON or PVD + frames · 32 MiB / signal or analysis JSON · 8 MiB';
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
    $('engine-status').classList.toggle('ready', !!(engine.ready || engine.system_ready || engine.wasm_ready));
    $('engine-label').textContent = engine.ready ? 'Native engine ready' : engine.system_ready ? 'System engine ready'
      : engine.wasm_ready ? 'Browser solver ready' : 'Local viewer mode';
    $('setup').hidden = engine.ready;
    const packs = engine.material === 'packs';
    $('material-source').textContent = packs ? 'Your canonical material packs' : 'Synthetic demonstration cards';
    $('resistivity').disabled = packs; $('resistivity-range').disabled = packs;
    if (packs) {$('resistivity').value = '1'; $('resistivity-range').value = '1';}
    if (announce) notify(engine.ready || engine.system_ready ? 'Native engine found. Available experiments are ready to run.'
      : engine.wasm_ready ? 'Browser solver available. Choose Run assembly for transient probes.' : 'Viewer is ready. Build a native engine to enable local experiments.');
  } catch (e) {
    engine.ready = false; engine.system_ready = false; engine.wasm_ready = false; $('engine-label').textContent = 'Companion disconnected'; $('engine-status').classList.remove('ready');
    $('setup').hidden = false; if (announce) notify(e.message, true);
  }
  syncRunControls(); draft();
}
const fanPulse = id => id === 'heatsink-fan-pulse' || id === 'heatsink-fan-enthalpy';
function syncRunControls() {
  const blocked = !!job || importing || systemLoading;
  $('run').disabled = !engine.ready || blocked;
  const fan = $('cooling-case').value === 'heatsink-fan';
  const duct = $('cooling-case').value === 'heatsink-duct';
  const board = $('cooling-case').value === 'compact-board';
  $('board-input').hidden = !board;
  $('board-load').disabled = $('board-drive').disabled = blocked || !board;
  const fins = $('cooling-case').value === 'fin-airflow';
  $('fin-airflow-input').hidden = !fins;
  $('fin-airflow-power').disabled = $('fin-airflow-limit').disabled = blocked || !fins;
  $('cooling-last-fins').disabled = blocked;
  const wake = $('cooling-case').value === 'heated-wake';
  $('wake-input').hidden = !wake;
  const playback = wake && $('wake-output').value === 'playback';
  $('wake-model').disabled = $('wake-heat').disabled = $('wake-output').disabled = blocked || !wake;
  $('duct-input').hidden = !duct;
  $('duct-heat').disabled = $('duct-speed').disabled = blocked || !duct;
  const chip = $('cooling-case').value === 'heatsink-fan-chip';
  const storage = fanPulse($('cooling-case').value);
  const heatsink = fan || $('cooling-case').value === 'heatsink-natural';
  $('cooling-mesh-input').hidden = !heatsink;
  $('cooling-fidelity').disabled = blocked;
  const probability = $('cooling-case').value === 'heatsink-compliance';
  const sensitivity = $('cooling-case').value === 'cooling-sensitivity';
  $('cooling-last-sensitivity').disabled=blocked;
  const full = probability && $('cooling-target').value === 'full';
  const startup = ['pulse-amplitude','pulse-peak'].includes($('cooling-case').value);
  const sizeFan = $('cooling-case').value === 'fan-case-design';
  const sizePulse = $('cooling-case').value === 'pulse-design';
  const sizePower = $('cooling-case').value === 'power-design';
  const studyLink = $('cooling-study-source'), preset = $('cooling-case').value;
  $('cooling-adjoint-input').hidden = !startup;
  $('cooling-adjoint').disabled = blocked || !startup;
  const adjoint = startup && $('cooling-adjoint').value === 'adjoint';
  $('cooling-reservoir-input').hidden = !Object.hasOwn(RADIATING_PLATES,preset);
  $('cooling-reservoir').disabled = blocked || $('cooling-reservoir-input').hidden;
  studyLink.hidden = blocked || !Object.hasOwn(COOLING_STUDIES,preset);
  if (!studyLink.hidden) {
    const study = adjoint ? preset+'-adjoint' : preset;
    studyLink.href = '/runtime/study/' + study;
    studyLink.download = study + '.fsim';
  }
  $('cooling-study-input').hidden = !probability;
  $('cooling-target').disabled = $('cooling-last-study').disabled = blocked;
  $('cooling-last-startup').disabled = blocked;
  $('run-cooling').textContent = sensitivity ? 'Start 16-solve study' : board ? 'Solve chip temperatures' : fins ? 'Compare 12 fin designs' :
    playback ? 'Solve 40 wake grids' : wake ? 'Solve heated wake' : duct ? 'Solve airflow and heat' : startup ? 'Compare 8 peaks' : full ? 'Start with 8 samples' : probability ? 'Run 8 samples' : sizeFan ? 'Find lowest speed' :
    sizePulse ? 'Size startup pulse' : sizePower ? 'Find maximum power' : 'Run cooling example';
  $('cooling-chip-input').hidden = !chip;
  $('cooling-placement').disabled = blocked;
  $('cooling-fan-input').hidden = !fan && !chip && !storage;
  $('cooling-load-input').hidden = !fan;
  $('cooling-heat').disabled = $('cooling-inlet').disabled = blocked || !fan;
  $('cooling-case').disabled = $('cooling-speed').disabled = blocked;
  $('run-cooling').disabled = blocked || !engine.system_ready;
  $('cooling-hint').textContent = !engine.system_ready ? 'Start the companion with the frankensim CLI to run cooling examples.'
    : fins ? ($('cancel-cooling').hidden ? 'Find the lowest total airflow that meets the chip limit. Try 2–5 fins at three inlet speeds on a 1 mm grid.' : 'Solving the 12 designs and collecting their 3D fields…')
    : playback ? ($('cancel-cooling').hidden ? 'Run to each step in turn to play 20 ms of startup. For exploration only. Switching models also changes the mesh.' : 'Solving 40 grids in sequence and checking each against the full run…')
    : !$('cancel-cooling').hidden ? (sizeFan || sizePower || sizePulse ? 'Searching and solving the selected project locally…' : 'Solving the cooling project locally…')
    : sensitivity ? 'Which input changes the maximum temperature more? Vary power from 4 to 6 W and ambient air from 294 to 300 K in two batches of eight solves.'
    : board ? 'Air flows from U1 to U2 at 0.1 m/s. Power one chip, then inspect its idle neighbor. Each package has one junction, a case path and a board path.'
    : duct ? 'Solve air and aluminium together on a 1 mm grid. Pin 0.25 m/s, then try 0.5 m/s at the same power. Experimental estimate.'
    : wake ? 'Air ramps to 2 m/s in 5 ms. Inspect 40 steps and the final grid at 20 ms. For exploration only. Switching models also changes the mesh.'
    : startup ? ($('cooling-case').value === 'pulse-amplitude' ? '10–30 W at 70% fan.' : '60–80% fan at 20 W.') +
      ' Vary inlet air from 293.15 to 303.15 K.'+
      (adjoint ? ' One extra solve at the mean inputs estimates the local response.' : ' Compare the sampled peak with the temperature at 2 s.')+
      ' Allow up to a minute.'
    : sizePulse ? 'Search 0–60 W for the first 0.25 s, then switch off until 2 s. Check sampled peaks at both 293.15 K and 303.15 K inlet temperatures. Synthetic heat capacity.'
    : sizeFan ? 'Search 60–80% at 2 W with 293.15 K inlet air and 3 W with 303.15 K inlet air. Inspect the hotter case at the selected speed.'
    : sizePower ? 'Search 0–1500 W for the highest delivered power within the nominal temperature limit. Allow up to a minute.'
    : full ? 'At 70% fan, test the 80% target in batches. Continue from each pause until a decision or 32 samples. Allow up to a minute per batch.'
    : probability ? '70% fan, independent uniform inputs of 2.5–3.5 W and 293.15–313.15 K. Eight solves cannot establish 80% at this confidence. Choose up to 32 samples to check that target.'
    : heatsink && $('cooling-fidelity').value === 'adaptive' ? 'Compare the peak against a finer mesh. The solver may retain the original field. Missing uncertainty terms still leave the decision open.'
    : storage ? '20 W for 0.25 s, then off. Pin heat capacity and compare latent heat at the same fan speed. Synthetic storage. The 2 s temperature cannot tell you how much melted.'
    : chip ? 'Pin the center run, then move the chip to the edge at the same speed. All three sources share a mesh. This example reports temperature only.'
    : fan ? 'Pin 70%, then try 90% at the same heat and inlet. The fan accepts 50–200%. The flow model may reject high speeds.'
    : $('cooling-case').value === 'heatsink-natural' ? 'Fixed 3 W under natural convection. Compare with a 3 W fan run at 293.15 K.'
    : RADIATING_PLATES[preset] ? RADIATING_PLATES[preset]+' Emissivity 0.85. Try 270–350 K. Only the radiative surroundings change.'
    : 'Illustrative plate with synthetic inputs. Pin the constant run to compare it with the pulse at 2 s.';
  // The scene dialog remains reachable while a native job runs, including its cancel action.
  $('run-system').disabled = importing || systemLoading;
  $('system-reselect').disabled = $('system-back').disabled = blocked;
  $('run-assembly').disabled = importing || systemLoading;
  $('assembly-reopen').disabled = $('precision-review').disabled = blocked || assemblyDraft.loading;
  $('check-step').disabled = $('trial-fields').disabled = blocked || !engine.wasm_ready;
  $('run-study').disabled = !engine.system_ready;
  $('run-study').title = engine.system_ready ? '' : 'Start the companion with a native frankensim CLI to optimize.';
  $('assembly-back').disabled = blocked;
  refreshSourceTime();
  for (const id of ['import', 'import-folder', 'import-nav', 'file-input', 'folder-input']) $(id).disabled = blocked;
  refreshSystemDialog();
  refreshAssemblyDialog();
}
// Analysis data is derived from its retained report at every import/restore.
// Store that source once instead of duplicating every probe value in JSON.
function retainedSnapshot(s) {
  if (s.cht) return {schema:s.schema,title:s.title,source:s.source,mesh:s.mesh,cht_report:s.cht_report,
    cht_frame_reports:s.cht_frame_reports};
  if (s.duct) return {schema:s.schema,title:s.title,source:s.source,mesh:s.mesh,
    duct_report:s.duct_report,duct_inlet_m_s:s.duct_inlet_m_s};
  if (s.analysis) return {schema:s.schema, title:s.title, report:s.report};
  if (s.cooling) return {schema:s.schema, title:s.title, source:s.source, mesh:s.mesh,
    cooling_report:s.cooling_report, cooling_design:s.cooling_design};
  return s;
}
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
        if (r.systemReport != null) {
          if (!r.snapshot?.traces || r.snapshot.assembly || r.snapshot.section) continue;
          readSystemReport(r.systemReport);
        }
        runs.push({id: crypto.randomUUID(), snapshot: validateSnapshot(r.snapshot), origin: 'Restored',
          ...(r.systemReport != null ? {systemReport: r.systemReport} : {}),
          added: typeof r.added === 'string' ? r.added.slice(0, 50) : ''});
      } catch { /* A bad entry cannot poison valid runs. */ }
    }
    if (runs.length) selectRun(runs[0]);
  } catch { /* Storage is optional; native runs and imports remain available. */ }
}
function prepareRun(snapshot, origin, {systemReport, systemScene, controls, coolingFiles} = {}) {
  if (systemReport != null) readSystemReport(systemReport);
  // Only a local solve supplies edit locations. Never accept them from a file.
  const r = {id: crypto.randomUUID(), snapshot: validateSnapshot(snapshot), origin, controls, systemScene, coolingFiles,
    ...(systemReport != null ? {systemReport} : {}), added: new Date().toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'})};
  if (r.snapshot.assembly && new TextEncoder().encode(JSON.stringify(r.snapshot) + '\n').length > MAX_BYTES)
    throw new Error('The browser trace exceeds 8 MiB. Reduce the sample rate or number of probes.');
  return r;
}
function addRun(snapshot, origin, options) {
  showRun(prepareRun(snapshot, origin, options));
}
function showRun(r) {
  runs.unshift(r); runs = runs.slice(0, 8); selectRun(r); persist();
}
function selectRun(run) {
  if (job) return notify('Cancel the running experiment before switching runs.');
  stopAudio(); current = run; hidden = new Set(); cursorIndex = 0; $('cursor').value = 0; $('zoom').value = '1';
  const solver = run.snapshot.assembly?.solver;
  if (run.systemReport) showSystemReport(run);
  $('step-check').hidden = run.origin !== 'Local WASM';
  $('step-results').replaceChildren();
  if (run.refinement) {
    const {steps, rows} = run.refinement;
    $('step-check').open = true;
    $('step-results').append(element('p', 'Step sizes in seconds · ' + steps.join(' → ')),
      element('p', 'Largest absolute change per probe, first halving → second halving'));
    for (const {label, unit, first, second} of rows) {
      $('step-results').append(element('p', label + ' · ' + format(first, 5) + ' → ' + format(second, 5) + ' ' + unit));
    }
  }
  $('assembly-solver').hidden = !solver;
  if (solver) {
    $('assembly-precision').textContent = solver.precision;
    $('assembly-rungs').textContent = solver.rungs.map(r => r.part + ' · ' + r.rung).join(', ');
    $('precision-edit').hidden = run.origin !== 'Local WASM';
    $('precision-mode').replaceChildren(...BLOCK_PRECISIONS.filter(p => p !== solver.precision).map(p => new Option(p)));
  }
  $('assembly-inputs').hidden = !run.controls?.length;
  showTrials(run);
  if (run.controls?.length) {
    $('source-input').replaceChildren(...run.controls.map(c => new Option(c.name + ' · ' + c.target + ' (' + c.unit + ')')));
    selectSource();
    refreshSourceTime();
  }
  group = run.snapshot.traces ? keyFor(run.snapshot.traces.series[0]) : run.snapshot.analysis ? 'analysis' : 'mesh'; setInputs(run.snapshot.inputs); updateView();
}
function libraryTitle({snapshot}) {
  return snapshot.cooling && snapshot.source.model.endsWith('.fsim')
    ? snapshot.source.model + ' · ' + snapshot.cooling.run.slice(0, 8) : snapshot.title;
}
function runSummary({snapshot:s, origin}) {
  const count = (n, unit) => n + ' ' + unit + (n === 1 ? '' : 's');
  const cht=s.cht??s.duct;
  if (cht) return (cht.frames?cht.frames.length+' grids · final solid peak ':'Solid peak ')+cht.peak.toFixed(3)+' K · '+cht.peakSpeed.toFixed(3)+' m/s peak fluid speed';
  if (s.inputs) return `${s.inputs.voltage} V · ${s.inputs.duration} s · ${s.inputs.support === 'strain' ? 'fixed ends' : '10 N'}`;
  if (s.cooling) return `${s.cooling.endpoint ? 'At ' + s.cooling.endpoint.time + ' s' : 'Steady'} · peak ${s.cooling.peak} K`;
  if (s.mesh) return count(s.mesh.cell_count, 'cell') + ' · ' + count(s.mesh.time_s.length, 'recorded frame');
  if (s.analysis) return s.analysis.kind + ' · ' + count(s.analysis.probes.length, 'assembly probe');
  return count(s.traces.series.length, 'channel') + ' · ' + (origin === 'Local engine' ? 'native signals' : 'recorded values');
}
function library() {
  const list = $('run-list'); if (!runs.length) return;
  list.replaceChildren();
  for (const r of runs) {
    const b = element('button', null, 'run-card' + (r === current ? ' active' : ''));
    b.setAttribute('aria-pressed', String(r === current)); b.disabled = !!job;
    b.append(element('strong', libraryTitle(r)), element('span', `${r.origin.toUpperCase()} · ${r.added}`),
      element('span', runSummary(r), 'run-kind'));
    b.addEventListener('click', () => selectRun(r)); list.append(b);
  }
  $('baseline-label').textContent = baseline ? libraryTitle(baseline) : 'No baseline selected';
  $('pin-baseline').disabled = !current || current === baseline; $('clear-baseline').hidden = !baseline;
}
function metric(id, value, unit) {
  const n = $(id); n.replaceChildren(document.createTextNode(format(value, 5))); if (value != null) n.append(element('em', unit));
}
function showSystemReport(run) {
  const {steps, totals, samples} = readSystemReport(run.systemReport);
  const native = run.origin === 'Local engine';
  $('system-origin').textContent = run.origin + ' · system' + (native ? '' : ' · unverified');
  $('system-title').textContent = run.snapshot.title;
  $('system-steps').textContent = (Number.isSafeInteger(steps) && steps >= 0 ? steps.toLocaleString() + ' steps · ' : '')
    + samples.length.toLocaleString() + ' recorded times';
  $('system-residual').textContent = Number.isFinite(totals?.energy_residual_j)
    ? format(totals.energy_residual_j, 5) + ' J' : 'Not reported';
  const terms = $('system-energy');
  terms.replaceChildren();
  for (const [key,label] of Object.entries(ENERGY_TERMS)) {
    if (Number.isFinite(totals?.[key])) terms.append(element('dt', label), element('dd', format(totals[key], 5) + ' J'));
  }
  $('system-ledger').hidden = !terms.childElementCount;
  $('system-download').hidden = !run.systemScene;
}
function updateView() {
  const s = current?.snapshot, sec = s?.section, m = s?.metrics;
  document.body.classList.toggle('assembly-signals', !!s?.assembly);
  document.body.classList.toggle('system-signals', !!current?.systemReport);
  document.body.classList.toggle('assembly-no-audio', !!(s?.assembly || current?.systemReport) && !s.traces.series.some(ch => audioRate(s, ch)));
  document.querySelector('.inspector').setAttribute('aria-labelledby', s?.assembly ? 'assembly-title' : current?.systemReport ? 'system-title' : 'experiment-heading');
  $('system-inspector').hidden = !current?.systemReport;
  $('assembly-inspector').hidden = !s?.assembly;
  if (s?.assembly) {
    $('assembly-title').textContent = s.title;
    $('assembly-origin').textContent = current.origin + ' · probe signals';
    $('assembly-steps').textContent = s.assembly.steps.toLocaleString() + ' accepted steps';
    $('assembly-residual').textContent = format(s.assembly.residual_j, 5) + ' J';
    const ledger = s.assembly.ledger_json;
    $('assembly-ledger').hidden = !ledger;
    const terms = $('assembly-energy');
    terms.replaceChildren();
    if (ledger) {
      const {totals} = JSON.parse(ledger);
      for (const [key, label] of Object.entries(ENERGY_TERMS)) {
        terms.append(element('dt', label), element('dd', format(totals[key], 5) + ' J'));
      }
    }
    showProbeDifferences(s);
  }
  const sourceReport = s?.analysis || s?.cooling || s?.duct || s?.cht;
  $('export-native-report').disabled = !current?.systemReport && !sourceReport;
  $('export-native-report').textContent = sourceReport ? '↧ Export source report' : '↧ Export native report';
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
function showProbeDifferences(s) {
  const ref = baseline?.snapshot, box = $('probe-peaks');
  box.replaceChildren();
  const comparable = current !== baseline && ref?.assembly?.id === s.assembly.id;
  $('assembly-differences').hidden = !comparable;
  if (!comparable) return;
  const peaks = peakDifferences(s.traces, ref.traces);
  if (!peaks?.length) {
    box.textContent = peaks ? 'No unique probe names and units in common.'
      : 'Sample times differ. Only the overlay is available.';
    return;
  }
  box.append(element('p', 'Against ' + ref.title + ' · select a probe to jump to the sample.'));
  for (const {currentIndex, index, magnitude} of peaks) {
    const channel = s.traces.series[currentIndex], t = s.traces.time_s[index];
    const label = channel.label + ' · ' + format(magnitude, 5) + ' ' + channel.unit;
    if (!magnitude) {
      box.append(element('p', label + ' at every sample'));
      continue;
    }
    const jump = element('button', '↗ ' + label + ' at ' + format(t, 6) + ' s', 'text-button');
    jump.addEventListener('click', () => {
      group = keyFor(channel); hidden.delete(currentIndex); tabs(); cursorTo(t);
      $('trace').focus();
    });
    box.append(jump);
  }
}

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
  refreshSourceTime();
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
  if (meshWorkspace.active || analysisWorkspace.active || current?.snapshot.assembly) return notify('Choose “New native experiment” to return to the solver controls.');
  if (!$('experiment-form').reportValidity()) return;
  let input; try {input = values();} catch (error) {return notify(error.message, true);}
  await status(); if (!engine.ready) return notify('Build the native example, then click the engine indicator to refresh.', true);
  return runNative('/api/run', input);
}
function sampleHeading(number, id, study) {
  if (!id) return element('th',number);
  const cell = element('th'), inspect = element('button','#'+number,'small-button');
  inspect.setAttribute('aria-label','Inspect '+(id === 'heatsink-compliance' || id === 'cooling-sensitivity' ? 'steady' : 'final')+' field for sample '+number);
  inspect.onclick = () => {
    $('dialog').close();
    void runNative('/api/cooling/run',{id,studyId:study.study_id,trialRun:study.observations[number-1].run});
  };
  cell.append(inspect);
  return cell;
}
function showSensitivity(text,{report:r,complete,paused},source,resume){
  const s=r.sensitivity,n=r.samples_evaluated,estimate=s.estimate;
  let selected=0;
  function open(){
    const box=modal('Power and ambient temperature');
    const label=complete?'Complete':paused?'Paused':'Time limit reached';
    const progress=element('h3',label+' · '+n+' of '+r.samples_planned+' solves');
    progress.id='sensitivity-progress';
    box.append(progress,element('p',(source?'Local CLI · Estimated. Independent uniform inputs of 4–6 W and 294–300 K.':
      'Unverified import · Estimated. Input ranges and file origin are unconfirmed.')+
      ' '+s.completed_rows+' of '+s.base_rows_planned+' complete rows.'+
      (s.partial_row_evaluations?' The last row has '+s.partial_row_evaluations+' of 4 solves.':'')));
    if(estimate){
      const changes=[[],[]];
      for(let i=0;i<n;i+=4){
        const a=r.observations[i].value_k;
        changes.forEach((values,j)=>values.push(Math.abs(r.observations[i+2+j].value_k-a)));
      }
      const range=values=>format(Math.min(...values),4)+'–'+format(Math.max(...values),4)+' K';
      const summary=element('p','Changing only power moved the maximum by '+range(changes[0])+
        '. Changing only ambient temperature moved it by '+range(changes[1])+'.');
      summary.id='sensitivity-changes';
      box.append(element('h3','Temperature changes in these pairs'),summary);
      const table=element('table',null,'evidence-table'),head=element('tr');
      table.id='sensitivity-effects';
      for(const name of ['Input','Main','Total'])head.append(element('th',name));
      table.append(head);
      estimate.effects.forEach(({first_order,total_order},i)=>{
        const row=element('tr');
        row.append(element('th',i?'Ambient (K)':'Power (W)'),element('td',format(first_order,6)),element('td',format(total_order,6)));
        table.append(row);
      });
      const details=element('details');
      details.append(element('summary','How to read the indices'),
        element('p','The independent base solves have a standard deviation of '+format(estimate.base_output_std_dev_k,6)+
          ' K. Main estimates the share of variance due to one input alone. Total includes its interactions. Both indices are dimensionless.'));
      box.append(table,details,element('p','With few rows, estimates can fall outside 0–1 or reverse order. They give no confidence interval or compliance decision.'));
    }else if(complete){
      box.append(element('p','All base temperatures agree. A zero variance leaves both effects undefined.'));
    }else{
      box.append(element('p','Effects are unavailable until every row is complete.'));
      if(resume){
        const more=element('button','Finish remaining 8 solves','button primary');
        more.id='sensitivity-continue';
        more.onclick=()=>{
          $('dialog').close();
          void runNative('/api/cooling/run',{id:'cooling-sensitivity',resume});
        };
        box.append(more,element('p','Review temperature sensitivity returns here. Reloading or starting a new plate study ends this session.'));
      }
    }
    if(n){
      const rowLabel=element('label','Inspect a row'),menu=element('select');
      rowLabel.htmlFor=menu.id='sensitivity-row';
      for(let i=0;i<Math.ceil(n/4);i++){
        const first=4*i+1,last=Math.min(n,first+3);
        menu.add(new Option('Row '+(i+1)+' · '+(first===last?'solve '+first:'solves '+first+'–'+last),String(i)));
      }
      menu.selectedIndex=selected;
      const scroll=element('div',null,'evidence-scroll'),table=element('table',null,'evidence-table');
      const delta=element('p');
      delta.id='sensitivity-delta';
      delta.setAttribute('aria-live','polite');
      table.id='sensitivity-solves';
      function draw(){
        selected=menu.selectedIndex;
        const head=element('tr');
        for(const name of ['Solve','Inputs','W','Air (K)','Max (K)'])head.append(element('th',name));
        table.replaceChildren(head);
        const group=r.observations.slice(selected*4,selected*4+4);
        group.forEach((o,i)=>{
          const tr=element('tr');
          tr.append(sampleHeading(o.ordinal+1,source?'cooling-sensitivity':null,r),
            element('td',['A','B','Swap power','Swap air'][i]));
          for(const v of [...o.parameters,o.value_k])tr.append(element('td',format(v,7)));
          table.append(tr);
        });
        delta.hidden=group.length<3;
        delta.textContent='Change from A · '+group.slice(2).map((o,i)=>{
          const diff=o.value_k-group[0].value_k;
          return (i?'Air ':'Power ')+(diff>0?'+':'')+format(diff,5)+' K';
        }).join(' · ');
      }
      menu.onchange=draw;draw();scroll.append(table);
      box.append(rowLabel,menu,element('p','A and B are independent draws. Each remaining solve swaps just one input from B into A.'+
        (source?' Choose a solve number to open its steady field.':'')),delta,scroll);
    }
    const save=element('button','Download study report','small-button');
    save.id='sensitivity-report';
    save.onclick=()=>download(text,'application/json',r.study_id+'-'+n+'-solves.json');
    box.append(save);
    if(source){
      const spec=element('button','Download .fsim','small-button');
      spec.id='sensitivity-source';
      spec.onclick=()=>download(source,'text/plain','plate-sensitivity.fsim');
      box.append(' ',spec);
    }
  }
  if(source)reopenLiveSensitivity=open;
  $('cooling-last-sensitivity').hidden=false;
  $('cooling-last-sensitivity').onclick=reopenLiveSensitivity??open;
  open();
}
function showProbability(text, {report:r, passes, paused}, source, resume) {
  const c = r.compliance, n = r.samples_evaluated;
  const percent = value => Number((100 * value).toFixed(4)) + '%';
  const decision = {'meets-probability-target':'Target met', 'below-probability-target':'Below target',
    indeterminate:'Indeterminate'}[c.decision];
  const open = () => {
    const box = modal(source ? 'Heatsink probability study' : 'Imported probability study');
    const [lo,hi] = c.probability_confidence_sequence;
    box.append(element('strong', source ? 'Local CLI · Estimated · 70% fan' : 'Unverified import · Reported estimate'),
      element('h3', (paused ? 'Paused · '+n+' of '+r.samples_planned : decision) + ' · ' + percent(c.required_probability) + ' target'),
      element('p', passes + ' of ' + n + ' final-state peaks were at or below ' + r.temperature_limit_k + ' K. ' +
        percent(1-c.alpha) + ' confidence sequence for that probability spans ' + percent(lo) + ' to ' + percent(hi) + '.'),
      element('p', paused ? 'The interval still includes the target. No decision yet.'
        : c.decision === 'indeterminate' ? 'The sample limit was reached with the target still inside the interval. The observed fraction alone cannot settle the target.'
        : 'The interval cleared the decision boundary after ' + n + ' of up to ' + r.samples_planned + ' solves.'),
      element('p', 'This estimate covers sampling under the declared model. It excludes engineering uncertainty and does not certify physical compliance.'));
    if (paused && resume) {
      const more = element('button','Continue study','small-button');
      more.id = 'probability-continue';
      more.onclick = () => {
        $('dialog').close();
        void runNative('/api/cooling/run',{id:'heatsink-compliance',target:80,limit:32,resume});
      };
      box.append(more,element('p','Continue here or use Review last probability study. Reloading or starting another probability study ends this session.'));
    } else if (paused) {
      box.append(element('p','This report records a pause. Only the original live study can continue.'));
    }
    if (source) box.append(element('p', 'Illustrative independent uniform inputs · 2.5–3.5 W heat and 293.15–313.15 K inlet air. Choose a sample number to solve it again and view its steady temperature field.'));
    const save = element('button','Download study report','small-button');
    save.id = 'probability-report';
    save.onclick = () => download(text,'application/json', r.study_id + (paused ? '-'+n+'-samples' : '') + '.json');
    box.append(save);
    if (source) {
      const spec = element('button','Download .fsim','small-button');
      spec.onclick = () => download(source,'text/plain',r.samples_planned === 32 ? 'heatsink-compliance.fsim'
        : 'heatsink-quick-' + (100 * c.required_probability) + '.fsim');
      box.append(' ',spec);
    }
    const scroll = element('div',null,'evidence-scroll'), table = element('table',null,'evidence-table');
    table.id = 'probability-samples';
    const header = element('tr');
    for (const label of [source ? 'View' : '#', ...(source ? ['Heat (W)','Inlet (K)'] : ['Inputs in source order']), 'Peak (K)', '≤ limit'])
      header.append(element('th',label));
    table.append(header);
    for (const {ordinal, parameters, value_k} of r.observations) {
      const row = element('tr');
      row.append(sampleHeading(ordinal+1,source && 'heatsink-compliance',r));
      for (const values of [...(source ? parameters.map(p => [p]) : [parameters]), [value_k]]) {
        const cell = element('td', values.map(v => Number(v.toPrecision(6))).join(', '));
        cell.title = values.join(', ');
        row.append(cell);
      }
      row.append(element('td',value_k <= r.temperature_limit_k ? 'Yes' : 'No'));
      table.append(row);
    }
    scroll.append(table);
    box.append(element('h3','Monte Carlo · seed ' + r.seed), scroll,
      element('p','Values are rounded for display. Download the report for full precision.'), element('code',r.study_id));
  };
  open();
  // Prefer a live study for continuation and field replay. In an import-only
  // session, Review should follow the most recently opened report.
  if (source) reopenLiveProbability = open;
  $('cooling-last-study').hidden = false;
  $('cooling-last-study').onclick = reopenLiveProbability ?? open;
}
function showStartup(files, {rows, largest, control}, id, study) {
  const power = id === 'pulse-amplitude';
  const open = () => {
    const box = modal('Sampled peak vs. final temperature');
    const missed = rows.filter(r => r.gap > 0).length;
    box.append(element('strong', id ? 'Local CLI · Estimated · Synthetic heat capacity' : 'Unverified import · Reported estimates'),
      element('h3', missed ? 'Largest gap · ' + Number(largest.gap.toPrecision(6)) + ' K at sample ' + largest.sample
        : 'All sampled peaks match the final temperatures'),
      element('p', 'The final temperature was lower in ' + missed + ' of 8 trials. The peak includes the initial state and fine-grid samples. Temperatures between samples may be higher.'),
      element('p', id ? 'Power switches off at 0.25 s. Choose a sample number to solve it again and view the final field at 2 s. ' + (power ? 'Fan speed stays at 70%.' : 'Pulse power stays at 20 W.')
        : 'The files give inputs in source order. Check their units and timing in the original study.'));
    if (control) {
      const {branch:b,gradient,estimate:e} = control;
      const panel = element('section');
      panel.id = 'startup-control';
      const signed = v => (v>0 ? '+' : '') + Number(v.toPrecision(5));
      const first = id ? (power ? signed(gradient[0]/20)+' K per watt of pulse power'
        : signed(gradient[0]/100)+' K per percentage point of fan speed')
        : signed(gradient[0])+' K per unit of '+(control.power ? 'pulse scale' : 'fan speed ratio');
      panel.append(element('h3','Peak sensitivity at the mean inputs'),
        element('p',(id ? '20 W pulse, 70% fan' : control.power ? 'Pulse scale 1' : 'Fan ratio 0.7')+
          ', 298.15 K inlet. Peak '+b.value_k.toFixed(6)+' K at '+b.time_s+' s on vertex '+b.active_vertex+'.'),
        element('strong',first+' · '+signed(gradient[1])+' K per kelvin of inlet temperature'),
        element('p',(b.active_ties>1 ? b.active_ties+' tied maxima. ' : '')+
          'The adjoint follows the selected peak. A different time or vertex can become hottest.'),
        element('h3','Mean peak and sampling error'),
        element('p','Raw '+e.raw_mean_k.toFixed(6)+' K (standard error '+e.raw_standard_error_k.toFixed(6)+' K). '+
          'Adjusted '+e.controlled_mean_k.toFixed(6)+' K (standard error '+e.controlled_standard_error_k.toFixed(6)+' K).'),
        element('p','The adjustment subtracts the estimated effect of each input’s deviation from its mean. The eight observed peaks below are unchanged.'));
      box.append(panel);
    }
    const scroll = element('div',null,'evidence-scroll'), table = element('table',null,'evidence-table');
    table.id = 'startup-samples';
    const header = element('tr');
    const inputs = id ? [power ? 'Pulse (W)' : 'Fan (%)','Inlet (K)'] : ['Input 1','Input 2'];
    for (const label of [id ? 'View' : '#',...inputs,'Peak (K)','Final (K)','Gap (K)']) header.append(element('th',label));
    table.append(header);
    for (const {sample,x,y,peak,final,gap} of rows) {
      const row = element('tr');
      row.append(sampleHeading(sample,id,study));
      for (const [value,digits] of [[id ? x*(power ? 20 : 100) : x,4],[y,5],[peak,6],[final,6],[gap,4]]) {
        const cell = element('td',Number(value.toPrecision(digits)));
        cell.title = String(value);
        row.append(cell);
      }
      table.append(row);
    }
    scroll.append(table);
    box.append(element('h3','Monte Carlo · seed 29'),scroll,
      element('p','Values are rounded. Select both original JSON files together to reopen the comparison.'));
    for (const key of ['peak','final']) {
      const save = element('button','Download ' + key + ' JSON','small-button');
      save.onclick = () => download(files[key],'application/json',(id || 'startup') + '-' + key + '.json');
      box.append(save,' ');
    }
  };
  open();
  $('cooling-last-startup').hidden = false;
  $('cooling-last-startup').onclick = open;
}
function showGridStudy(text,{quantities,levels,minWidths,graded},local=false,limit) {
  const box=modal('Three-grid comparison');
  const label=element('label','Reported quantity'), pick=element('select');
  label.htmlFor=pick.id='grid-quantity';
  for (const [i,q] of quantities.entries())
    pick.append(new Option((q.name==='max_solid_temperature_k'?'Hottest solid':q.name.replace(/^source:/,'Source · '))+' · '+q.unit,i));
  const chip=quantities.findIndex(q=>q.name==='source:chip');
  if (chip>=0) pick.selectedIndex=chip;
  const details=element('div'), csv=element('button','Selected values CSV','small-button');
  const original=element('button','Original report','small-button');
  original.onclick=()=>download(text,'application/json','grid-study.json');
  const draw=()=>{
    const q=quantities[pick.selectedIndex], fmt=v=>String(Number(v.toPrecision(9)));
    const table=element('table',null,'evidence-table');
    const line=(tag,values)=>{
      const row=element('tr');
      for(const value of values) row.append(element(tag,value));
      table.append(row);
    };
    line('th',[graded?'Min mm':'mm','Cells',q.unit,'Change']);
    const data=['split,min_width_m,cells,'+(q.unit==='K'?'temperature_k':'flow_m3_s')];
    levels.forEach(({split,cells},i)=>{
      const v=q.values[i], d=i?v-q.values[i-1]:0;
      line('td',[Number((1000*minWidths[i]).toPrecision(5)),cells,fmt(v),i?(d>0?'+':'')+fmt(d):'—']);
      data.push([split,minWidths[i],cells,v].join(','));
    });
    const scroll=element('div',null,'evidence-scroll');
    scroll.append(table);
    const measurement=q.convergence==='monotone'
      ? 'Observed order '+fmt(q.observed_order)+' · used '+fmt(q.order_used)+'. Richardson estimate '+
        fmt(q.extrapolated)+' '+q.unit+'. Fine-grid GCI ±'+fmt(q.gci)+' '+q.unit+'.'
      : q.convergence==='converged'?'The three values agree to roundoff. This does not establish zero error.'
      : 'No GCI or extrapolation reported for this quantity.';
    details.replaceChildren(element('h3',q.convergence+' · spread '+fmt(q.spread)+' '+q.unit),scroll,element('p',measurement));
    if (limit!=null && q.name==='source:chip')
      details.append(element('p','At '+limit+' K, from coarse to fine · '+q.values.map(x=>x<=limit?'meets':'over').join(' → ')));
    csv.onclick=()=>download(data.join('\n')+'\n','text/csv','grid-'+(pick.selectedIndex+1)+'.csv');
  };
  pick.onchange=draw;
  draw();
  const actions=element('div',null,'fin-actions');
  actions.append(csv,original);
  box.append(element('strong',local?'Local CLI · Estimated':'Unverified import'),label,pick,details,
    element('p','Each split subdivides the parent cells along all three axes. Only the finest grid can supply a field. Geometry can change as cells cross boundaries. The grid convergence index (GCI) estimates discretization uncertainty. It gives no guaranteed error bound.','small'),actions);
}
function showFinStudy(bundle,{heat,limit,rows,best},local) {
  const winner=rows[best], solved=rows.filter(r=>!r.reason), eligible=solved.filter(r=>r.feasible);
  const outcome=r=>r.reason?'Refused':r.index===best?'Selected':r.feasible?'Meets limit':'Over limit';
  const describe=r=>r.count+' fins · '+r.inlet+' m/s · '+r.peak.toFixed(2)+' K · '+(r.flow*1e6).toFixed(2)+' mL/s';
  const open=()=>{
    const box=modal('Minimum inflow · plate fins');
    const heading=element('h3',winner?describe(winner):solved.length?'No feasible design among the tested points':'All designs refused');
    heading.id='fin-airflow-result';
    box.append(element('strong',(local?'Local CLI · Estimated':'Unverified import')+' · '+heat+' W chip · '+limit+' K limit'),
      heading,element('p',eligible.length+' meet the limit, '+(solved.length-eligible.length)+' exceed it, '+(rows.length-solved.length)+' refused.'+
        (!bundle.grids?' The CLI report contains no 3D fields.':solved.length?' Select a solved point to open its 3D field.':'')));
    const table=element('table',null,'fin-map'), header=element('tr');
    table.append(element('caption','Peak chip temperature (K) and total inflow (mL/s)'),header);
    header.append(element('th','Fins'));
    for (const inlet of new Set(rows.map(r=>r.inlet))) header.append(element('th',inlet+' m/s'));
    for (const count of new Set(rows.map(r=>r.count))) {
      const line=element('tr'); line.append(element('th',count));
      for (const row of rows.filter(r=>r.count===count)) {
        const cell=element('td');
        if (row.reason) cell.textContent='Refused';
        else {
          const button=element(row.snapshot?'button':'div',null,row.index===best?'chosen':row.feasible?'meets':'exceeds');
          button.id='fin-design-'+row.index;
          if(row.snapshot)button.setAttribute('aria-label',describe(row)+' · '+outcome(row)+' · Inspect field');
          button.append(element('strong',row.peak.toFixed(2)),element('span',(row.flow*1e6).toFixed(2)),element('span',outcome(row)));
          if(row.snapshot) button.onclick=()=>{
            if (job || importing || systemLoading) return notify('Finish the current operation before switching designs.');
            const caption=describe(row)+' · '+outcome(row)+' at '+limit+' K';
            $('dialog').close();
            addRun(row.snapshot,local?'Local engine':'Imported',{coolingFiles:{
              scene:row.scene,field:bundle.grids[row.index].field,fins:{caption,open}}});
          };
          cell.append(button);
        }
        line.append(cell);
      }
      table.append(line);
    }
    box.append(table);
    for (const reason of new Set(rows.map(r=>r.reason).filter(Boolean))) box.append(element('p',reason,'small'));
    box.append(element('p','The solver minimizes total inflow, including any air entering through the outlet. Rankings use full precision. Only the tested points on this 1 mm grid are compared.'));
    if (local) {
      const label=element('label','Check one design on a finer grid'), pick=element('select');
      label.htmlFor=pick.id='fin-recheck-index';
      for (const r of rows) pick.append(new Option(r.count+' fins · '+r.inlet+' m/s · '+outcome(r),r.index));
      pick.value=String(best??0);
      const recheck=element('button','Solve at 0.5 mm','button primary');
      recheck.id='fin-recheck';
      const compare=element('button','Compare three grids','button');
      compare.id='fin-three';
      pick.onchange=()=>{compare.disabled=!!rows[Number(pick.value)].reason;};
      pick.onchange();
      const solve=three=>{
        if (job || importing || systemLoading) return;
        const row=rows[Number(pick.value)];
        $('dialog').close();
        const request={id:'fin-recheck',heatW:heat,index:row.index};
        if (three) request.threeGrids=true;
        void runNative('/api/cooling/run',request,data=>{
          const {scene,snapshot}=readFinGrid(data,JSON.parse(bundle.source),row,three?'study':'fine');
          const {peak,flow}=snapshot.cht, delta=peak-row.peak;
          const change=row.reason?'1 mm grid refused this design.':
            '1 mm grid · '+row.peak.toFixed(2)+' K · '+(row.feasible?'met limit':'over limit')+
            ' · change '+(delta>0?'+':'')+delta.toFixed(3)+' K.';
          const caption='0.5 mm grid · '+describe({...row,peak,flow})+' · '+(peak<=limit?'Meets limit':'Over limit')+
            ' at '+limit+' K. '+change+' The 1 mm ranking is unchanged.';
          addRun(snapshot,'Local engine',{coolingFiles:{scene,field:data.field,fins:{caption,open,limit}}});
          if (three) showGridStudy(data.report,snapshot.cht.study,true,limit);
          notify('Finer grid ready. Inspect the chip section or return to the original comparison.');
        });
      };
      recheck.onclick=()=>solve(false);
      compare.onclick=()=>solve(true);
      box.append(label,pick,recheck,compare,element('p','Compare 1, ⅔ and 0.5 mm for one point without changing the ranking. For a refused point, use 0.5 mm alone.','small'));
    }
    const csv=['fins,inlet_m_s,chip_w,limit_k,peak_k,inflow_m3_s,outcome',
      ...rows.map(r=>[r.count,r.inlet,heat,limit,r.peak,r.flow,outcome(r)].join(','))].join('\n')+'\n';
    const actions=element('div',null,'fin-actions');
    for(const [suffix,label,data] of [['fields.json','Save study with fields',bundle.grids && JSON.stringify(bundle)],
      ['comparison.csv','Comparison CSV',csv],['request.json','CLI input',bundle.source],['report.json','CLI report',bundle.report]]) {
      if (!data) continue;
      const save=element('button',label,'small-button');
      save.onclick=()=>download(data,suffix.endsWith('csv')?'text/csv':'application/json','fin-'+suffix);
      actions.append(save);
    }
    box.append(actions);
  };
  $('cooling-last-fins').hidden=false;
  $('cooling-last-fins').onclick=open;
  open();
  notify(local ? 'Fin comparison ready. Your selected run is unchanged.'
    : 'Imported fin comparison opened. Source claims remain unverified.');
}
async function runCooling() {
  if (job || importing || systemLoading) return;
  await status();
  if (!engine.system_ready) return notify('The local frankensim CLI is unavailable.', true);
  const input = {id:$('cooling-case').value};
  if (input.id === 'compact-board') {
    input.load = $('board-load').value;
    input.drive = $('board-drive').value;
  }
  if (input.id === 'fin-airflow') {
    if (!$('fin-airflow-limit').reportValidity()) return;
    input.heatW = Number($('fin-airflow-power').value);
    input.limitK = $('fin-airflow-limit').valueAsNumber;
  }
  if (input.id === 'heatsink-duct') {
    input.heatW = Number($('duct-heat').value);
    input.inletSpeed = Number($('duct-speed').value);
  }
  if (input.id === 'heated-wake') {
    input.heatW = Number($('wake-heat').value);
    input.model = $('wake-model').value;
    if ($('wake-output').value === 'playback') input.playback = true;
  }
  if (['pulse-peak','pulse-amplitude'].includes(input.id) && $('cooling-adjoint').value === 'adjoint')
    input.adjoint = true;
  if (Object.hasOwn(RADIATING_PLATES,input.id)) {
    if (!$('cooling-reservoir').reportValidity()) return;
    input.reservoirK = $('cooling-reservoir').valueAsNumber;
  }
  if (input.id === 'heatsink-compliance') {
    if ($('cooling-target').value === 'full') Object.assign(input,{target:80,limit:32});
    else input.target = Number($('cooling-target').value);
  }
  if (input.id === 'heatsink-fan' || input.id === 'heatsink-natural') input.fidelity = $('cooling-fidelity').value;
  if (input.id === 'heatsink-fan') {
    if (!$('cooling-heat').reportValidity() || !$('cooling-inlet').reportValidity()) return;
    input.heatW = $('cooling-heat').valueAsNumber;
    input.inletK = $('cooling-inlet').valueAsNumber;
    input.projectVersion = steadyProjectVersion;
  }
  if (input.id === 'heatsink-fan-chip') input.placement = $('cooling-placement').value;
  if (input.id === 'heatsink-fan' || input.placement || fanPulse(input.id)) {
    if (!$('cooling-speed').reportValidity()) return;
    input.speedPercent = $('cooling-speed').valueAsNumber;
  }
  return runNative('/api/cooling/run', input);
}
async function runNative(path, input, onRecheck) {
  if (job || importing || systemLoading) return;
  stopAudio(); const controller = new AbortController(); job = controller;
  const cooling = path === '/api/cooling/run';
  $('cancel-cooling').hidden = !cooling; $('run-cooling').hidden = cooling;
  syncRunControls(); $('cancel').hidden = cooling; $('parameters').disabled = true; document.body.classList.add('busy'); library();
  const start = performance.now(); const ticker = setInterval(() => {$('activity').textContent = `Native solver running · ${((performance.now() - start) / 1000).toFixed(1)} s elapsed · no partial result published`;}, 250);
  const timeout = setTimeout(() => controller.abort('client-timeout'), 65000);
  try {
    const res = await fetch(path, {method:'POST', headers:{'Content-Type':'application/json', 'x-observatory-token':engine.token}, body:JSON.stringify(input), signal:controller.signal});
    const data = await res.json();
    if (!res.ok && cooling && input.speedPercent != null && data.error?.includes('cli-solve-conduction-airflow-card-domain'))
      throw new Error('Fan speed outside the heat-transfer model’s flow range. Try 70% or 90%. Previous result retained. (cli-solve-conduction-airflow-card-domain)');
    if (!res.ok) throw new Error(data.error || 'Native execution failed.');
    controller.signal.throwIfAborted();
    if (cooling && input.id==='cooling-sensitivity' && !input.trialRun) {
      const study=readPlateSensitivity(JSON.parse(data.report));
      if(!data.source || study.report.samples_planned!==16 || study.paused!==Boolean(data.resume))
        throw new Error('No matching plate study was returned.');
      showSensitivity(data.report,study,data.source,data.resume);
      return notify(study.paused?'Eight solves retained. Continue to estimate both effects.':'Plate study ready to review.');
    }
    if (cooling && input.id === 'fin-recheck') {
      job = null;
      return onRecheck(data);
    }
    if (cooling && input.id === 'fin-airflow') {
      const study=readFinBundle(data);
      if (study.heat!==input.heatW || study.limit!==input.limitK)
        throw new Error('Fin study did not match the requested power and temperature limit.');
      showFinStudy(data,study,true);
      return;
    }
    if (cooling && !input.trialRun && ['pulse-amplitude','pulse-peak'].includes(input.id)) {
      const peak = JSON.parse(data.peak);
      const pair = readStartupPair(peak, JSON.parse(data.final), input.id);
      if (Boolean(input.adjoint) !== Boolean(pair.control)) throw new Error('Missing or unexpected startup adjoint.');
      showStartup(data, pair, input.id, peak);
      return notify('Peak comparison available. Your selected run is unchanged.');
    }
    if (cooling && !input.trialRun && input.id === 'heatsink-compliance') {
      const study = readProbabilityStudy(JSON.parse(data.report));
      if (!data.source || study.report.compliance.required_probability !== input.target / 100 ||
          study.report.samples_planned !== (input.limit ?? 8) || Boolean(data.resume) !== study.paused)
        throw new Error('No matching probability study was returned.');
      showProbability(data.report, study, data.source, data.resume);
      if (study.paused) return notify('Study paused. Review the interval or continue sampling.');
      return notify('Study available for review. Your selected run is unchanged.');
    }
    if (cooling && ['heatsink-duct','heated-wake','compact-board'].includes(input.id)) {
      const run = prepareRun(data.snapshot,'Local engine',{coolingFiles:data.files});
      const {duct,cht} = run.snapshot;
      const matches = input.id === 'compact-board'
        ? cht?.junctions?.length===2 && run.snapshot.title==='board-'+input.load+'-'+input.drive+'.vtr'
        : input.id === 'heated-wake'
        ? cht?.model === input.model && cht.history?.time_s.length === 40 && Math.abs(cht.heat-input.heatW)<1e-9 &&
          run.snapshot.mesh.time_s.length === (input.playback ? 40 : 1)
        : duct?.inlet === input.inletSpeed && duct.heat === input.heatW;
      if (!matches || !data.files?.scene || !data.files.field)
        throw new Error('No matching airflow result was returned.');
      job = null;
      showRun(run);
      if (cht?.junctions) return notify('Board solved. Choose U1 or U2 to inspect its heat paths.');
      if (cht?.frames) return notify('40 grids ready. Press Play or tap the chart. Export the snapshot to keep all fields.');
      if (cht) return notify('Wake solved. Inspect the history or probe the final grid.');
      return notify('Duct solved. Export the snapshot before reloading. This grid exceeds browser storage.');
    }
    if (cooling) {
      const filename = coolingProjectName(input);
      if (!data.snapshot?.cooling_report || data.snapshot.source?.model !== filename || !data.files?.project ||
          (input.trialRun && data.snapshot.cooling?.run !== input.trialRun) ||
          Boolean(data.snapshot.cooling_design) !== (!input.trialRun && ['fan-case-design','power-design','pulse-design'].includes(input.id)))
        throw new Error('No matching cooling result was returned.');
    }
    job = null; addRun(data.snapshot, 'Local engine', {coolingFiles:cooling ? data.files : undefined});
    notify(`Accepted native result · ${((performance.now() - start) / 1000).toFixed(2)} s wall time. Previous runs are retained.`);
  } catch (error) {
    notify(controller.signal.aborted ? (controller.signal.reason === 'client-timeout' ? 'Execution timed out. Previous result retained.' : 'Experiment cancelled. Previous result retained.') : error.message, true);
  } finally {
    clearTimeout(timeout); clearInterval(ticker); job = null; $('cancel').hidden = true; $('parameters').disabled = false;
    $('cancel-cooling').hidden = true; $('run-cooling').hidden = false;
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
// Keep edits to each example separate from the file editor and the completed run.
function switchSystemDraft(id, name, text) {
  sceneDrafts.set(systemDraft.id, {name:systemDraft.name, text:systemDraft.text});
  Object.assign(systemDraft, {id,name,text,notice:'',error:false});
  if (text.trim()) describeSystemDraft();
}
async function openSystemExample(id) {
  if (job || importing || systemLoading || id === systemDraft.id) return;
  systemLoading = true; syncRunControls();
  try {
    const saved = sceneDrafts.get(id);
    if (saved) return switchSystemDraft(id, saved.name, saved.text);
    const response = await fetch('/api/system/examples/' + id);
    const {source,error} = await response.json();
    if (!response.ok) throw new Error(error || 'Could not open this scene.');
    readSystemScene(source);
    switchSystemDraft(id, id + '.json', source);
  } catch (error) {
    systemDraft.notice = error.message; systemDraft.error = true; notify(error.message, true);
  } finally {systemLoading = false; syncRunControls();}
}
function refreshSystemDialog() {
  const editor = $('system-scene-text'); if (!editor) return;
  const blocked = !!job || importing || systemLoading, completed = systemDraft.completed;
  if (editor.value !== systemDraft.text) editor.value = systemDraft.text;
  editor.disabled = blocked;
  $('system-scene-name').textContent = systemDraft.name;
  $('system-example').disabled = blocked;
  $('system-example').value = systemDraft.id;
  $('system-save-draft').disabled = blocked || !systemDraft.text.trim();
  $('system-file-button').disabled = blocked; $('system-file-input').disabled = blocked;
  $('system-run').disabled = blocked || !engine.system_ready || !systemDraft.text.trim();
  $('system-cancel').hidden = !job;
  $('system-engine-state').textContent = job ? 'An experiment is running. You can close this dialog and return while it completes.'
    : engine.system_ready ? 'Local system engine ready.' : 'Build the system engine to run scenes. You can prepare a draft now.';
  $('system-setup').hidden = !!engine.system_ready;
  $('system-notice').textContent = systemDraft.notice || 'Choose an example, open a file or paste scene JSON.';
  $('system-notice').classList.toggle('error-text', systemDraft.error);
  $('system-completed').hidden = !completed;
  $('system-completed-name').textContent = completed ? `${completed.name} · ${completed.scene === systemDraft.text ? 'matches the current draft' : 'current draft differs from this result'}` : '';
  $('system-select-channels').disabled = blocked || !completed;
  $('system-export-report').disabled = !completed;
}
function systemSceneDialog() {
  if (importing || systemLoading) return notify('Finish reading or selecting the current file first.');
  const box = modal('Run system scene');
  const exampleLabel = element('label', 'System example'); exampleLabel.htmlFor = 'system-example';
  const examples = element('select'); examples.id = 'system-example';
  examples.append(new Option('My scene · file or pasted JSON', ''));
  for (const [id,title] of Object.entries(SYSTEM_EXAMPLES)) examples.append(new Option(title, id));
  examples.addEventListener('change', () => openSystemExample(examples.value));
  box.append(exampleLabel, examples, element('p', 'Each example keeps its own edits while this page is open.', 'small muted'));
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
      switchSystemDraft('', selected.name.slice(0, 190) || 'Native system scene', text);
    } catch (error) {systemDraft.notice = error.message; systemDraft.error = true; notify(error.message, true);}
    finally {systemLoading = false; syncRunControls();}
  });
  const save = element('button', 'Save draft', 'button secondary'); save.id = 'system-save-draft';
  save.addEventListener('click', () => download(systemDraft.text, 'application/json', 'scene.json'));
  controls.append(pick, save, name, file);
  const label = element('label', 'Scene JSON'); label.htmlFor = 'system-scene-text';
  const editor = element('textarea'); editor.id = 'system-scene-text'; editor.rows = 12; editor.spellcheck = false;
  editor.maxLength = SYSTEM_LIMITS.bytes;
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
  const select = element('button', 'Choose recorded channels', 'button secondary'); select.id = 'system-select-channels'; select.addEventListener('click', () => selectSystemChannels());
  const exportReport = element('button', 'Export full native report', 'button secondary'); exportReport.id = 'system-export-report';
  exportReport.addEventListener('click', () => {const result = systemDraft.completed; if (result) downloadSystemReport(result.report, result.name);});
  const reportActions = element('div', null, 'system-file-row'); reportActions.append(select, exportReport);
  completed.append(element('h3', 'Completed native report'), completedName,
    element('p', 'The full report includes the native ledger, final states and every reported channel. It stays available here if you dismiss channel selection. Export it to keep a durable copy.'), reportActions);
  const details = element('details', null, 'system-support'); details.append(element('summary', 'Supported scenes and local limits'),
    element('p', 'Use self-contained mechanical, electrical, thermal, control or scalar hydraulic elements. Tracked canonical .fsim gallery assemblies run directly via Run assembly; arbitrary external material packs and custom CLI workflows use the native CLI separately.'),
    element('p', 'Examples come from examples/system. Download scene JSON to keep the exact input for a plotted local run.'),
    element('p', `Limits: 1 MiB scene, ${SYSTEM_LIMITS.elements} elements, ${SYSTEM_LIMITS.connections} connections, ${SYSTEM_LIMITS.steps.toLocaleString()} planned steps, ${SYSTEM_LIMITS.samples.toLocaleString()} samples and ${SYSTEM_LIMITS.sampledValues.toLocaleString()} recorded values. Execution is limited to 60 seconds. Set sample_every in v1 or sample_every_s in v0 to control recorded output.`),
    element('p', 'Supported element kinds:'), element('code', SYSTEM_KINDS.join(', ')),
    element('p', 'The native kernel checks the physical model. Scene parameters and recorded times are never adjusted by the viewer. Drafts and unselected reports remain available for this page session.'));
  box.append(controls, label, editor, notice, engineState, setup, run, cancel, completed, details);
  refreshSystemDialog(); void status();
}
const uncertaintyResults = new Map(), geometryResults = new Map();
function geometryLength(study, metres) {
  return study.field === 'blade-thickness' ? format(metres * 1e6, 9) + ' µm' : format(metres * 1000, 9) + ' mm';
}
function refreshFinStudies(box, entry, modified, blocked) {
  box.hidden = assemblyDraft.analysis !== 'transient';
  if (box.dataset.model !== entry.id) {
    box.dataset.model = entry.id;
    box.replaceChildren(element('h3', 'Fin spacing at 20 s'),
      element('p', 'Search channel half-widths from 0.70 to 1.10 mm. The half-pitch stays at 1.36 mm, so wider channels leave thinner fins.'),
      element('p', 'Both goals use the final sample. Base heat includes energy stored during warm-up. Small differences depend on grid resolution. Pressure drop and fan power are outside this comparison.'),
      element('p', 'Reset the assembly to compare the tracked fin designs.', 'small muted'));
    for (const [objective, study] of FIN_STUDIES) {
      const button = element('button', study.title, 'button secondary');
      button.id = 'size-' + objective;
      button.onclick = () => runAssemblyGallery(false, {objective});
      const out = element('div'); out.id = 'result-' + objective; out.setAttribute('aria-live', 'polite');
      box.append(button, out);
    }
  }
  box.querySelector('.muted').hidden = !modified;
  for (const [objective, study] of FIN_STUDIES) {
    $('size-' + objective).disabled = blocked || modified || !engine.system_ready;
    const out = $('result-' + objective), last = geometryResults.get(objective);
    out.hidden = modified;
    out.inert = blocked;
    if (last && out.rendered !== last) {
      renderGeometry(out, study, last);
      out.rendered = last;
    }
  }
}
function refreshGalleryStudy(entry, modified, blocked, kind) {
  const design = kind === 'geometry', key = design ? 'target' : 'limit';
  const study = (design ? GEOMETRY_STUDIES : UNCERTAINTY_STUDIES).get(entry.id);
  const box = $('assembly-' + kind);
  if (design && entry.id === FIN_STUDIES.get('base_power').model)
    return refreshFinStudies(box, entry, modified, blocked);
  box.hidden = !study || study.analysis !== assemblyDraft.analysis;
  if (box.hidden) return;
  const last = (design ? geometryResults : uncertaintyResults).get(entry.id);
  const previous = design ? last?.receipt.objective_target : last?.receipt.requirement_limit;
  const slab = !design && entry.id === 'srm1453_slab';
  const fieldId = kind + '-' + key;
  if (box.dataset.model !== entry.id) {
    box.dataset.model = entry.id;
    const field = element('input'); field.id = fieldId;
    field.type = 'number'; field.step = 'any'; field.required = true;
    field.value = (design ? assemblyDraft.studyTarget : assemblyDraft.studyLimit) ?? previous ?? study[key];
    const label = element('label', (design ? study.objective + ' target' : 'Upper limit') + ' (' + study.unit + ')');
    label.htmlFor = field.id;
    const run = element('button', design ? 'Size and replay' : 'Estimate probability', 'button secondary');
    run.id = kind + '-run';
    field.oninput = () => {
      if (design) assemblyDraft.studyTarget = field.value;
      else assemblyDraft.studyLimit = field.value;
      refreshAssemblyDialog();
    };
    run.onclick = () => runAssemblyGallery(false, {[key]:{value:field.valueAsNumber, unit:study.unit}});
    const output = element('div'); output.id = kind + '-result'; output.setAttribute('aria-live', 'polite');
    const hint = element('p', '', 'small muted'); hint.id = kind + '-hint';
    const inputs = design ? `Search from ${geometryLength(study, study.lower)} to ${geometryLength(study, study.upper)}. Replay the selected geometry in a new native solve.` : study.inputs;
    const actions = element('div', null, 'system-file-row');
    actions.append(run);
    box.replaceChildren(element('h3', study.title + ' · ' + kind), element('p', inputs),
      label, field, actions, hint, output);
    if (slab) {
      const compare = element('button', 'Compare selected board', 'button secondary');
      compare.id = 'slab-compare';
      compare.onclick = () => runAssemblyGallery(false, {limit:{value:field.valueAsNumber, unit:study.unit},
        thickness_m:geometryResults.get(entry.id).receipt.best_design.x[0]});
      run.after(compare);
    }
  }
  const field = $(fieldId);
  field.disabled = blocked || modified;
  $(kind + '-run').disabled = field.disabled || !engine.system_ready || !(field.valueAsNumber > 0);
  $(kind + '-hint').textContent = modified ? `Reset the assembly to use its tracked ${kind} study.`
    : !(field.valueAsNumber > 0) ? `Enter a positive ${key} in ${study.unit}.`
    : last && previous !== field.valueAsNumber
      ? `The last estimate below used a different ${key}. Run again to evaluate the new one.`
    : `This ${key} applies only to the study. The assembly and its requirements stay unchanged.`;
  const out = $(kind + '-result');
  out.hidden = modified;
  out.inert = blocked;
  if (last && out.rendered !== last) {
    out.rendered = last;
    if (design) renderGeometry(out, study, last);
    else renderUncertainty(out, study, last);
  }
  if (slab) {
    const r = geometryResults.get(entry.id)?.receipt, x = r?.best_design.x[0];
    const compare = $('slab-compare');
    compare.hidden = modified || !r || r.objective_target !== $('geometry-target').valueAsNumber;
    compare.disabled = compare.hidden || $('uncertainty-run').disabled || !coveredSlab(x);
    if (!compare.hidden && !coveredSlab(x))
      $('uncertainty-hint').textContent = 'The selected board’s ±0.25 mm tolerance extends outside 12.86–13.88 mm. Only the original board can be sampled.';
    if ($('slab-selected')) $('slab-selected').hidden = compare.hidden
      || previous !== field.valueAsNumber || last.comparison.thickness_m !== x;
  }
}
function renderGeometry(out, study, last) {
  const {receipt:r, snapshot, achieved} = last, x = r.best_design.x[0];
  const atBound = x === study.lower ? ' · lower bound' : x === study.upper ? ' · upper bound' : '';
  const fin = FIN_STUDIES.has(study.probe);
  const req = snapshot.budget?.requirements.find(q => q.probe === (fin ? 'fin_peak_temp' : study.probe));
  const method = r.solver_used === 'fs-dfo-nelder-mead' ? 'Nelder–Mead' : 'Adjoint';
  const stop = {'dfo-evaluation-limit':'Evaluation limit reached', 'dfo-simplex-small':'Search interval narrowed to tolerance',
    'kkt-converged':'Optimality tolerance met'}[r.stop_reason] ?? r.stop_reason;
  const row = element('div', null, 'system-file-row');
  const view = element('button', 'View replay', 'small-button');
  view.onclick = () => { addRun(snapshot, 'Local engine'); $('dialog').close(); };
  const save = element('button', 'Download selected .fsim', 'small-button');
  const basename = fin ? study.name + '-' + study.probe : study.name;
  save.onclick = () => download(last.source, 'text/plain', basename + '-selected.fsim');
  const spec = element('button', 'Download study', 'small-button');
  spec.onclick = () => download(last.study, 'text/plain', basename + '.fsim');
  const receipt = element('button', 'Download design receipt', 'small-button');
  receipt.onclick = () => download(last.report, 'application/json', basename + '.json');
  row.append(view, save, spec, receipt);
  out.replaceChildren(element('h3', `${fin ? 'Channel half-width' : 'Last estimate'} · ${geometryLength(study, x)}${atBound}`));
  if (fin) {
    const final = name => snapshot.analysis.probes.find(p => p.name === name).final;
    out.append(element('p', `At 20 s · hottest cell ${format(final('fin_peak_temp'), 8)} K · base heat ${format(final('base_power'), 7)} W per half-pitch`));
  } else {
    out.append(element('p', `Target ${r.objective_target} ${study.unit} · replay ${format(achieved, 10)} ${study.unit} · absolute gap ${format(Math.abs(achieved - r.objective_target), 5)} ${study.unit}`));
  }
  if (study.stat === 'beat-frequency')
    out.append(element('p', `About ${Math.round(achieved * 7200)} beats per hour, counting two beats per cycle of the free balance. The replay shows the angle in radians.`));
  out.append(
    element('p', `${method} · ${r.evaluations_used}/${study.evaluations} evaluations · ${stop}`),
    element('p', req ? `Assembly requirement · ${req.id} · ${req.relation} ${req.limit} ${req.unit} · ${req.outcome}`
      : 'Assembly requirement unavailable.'), row);
}
function renderUncertainty(out, study, last) {
  const r = last.receipt, cs = r.anytime_cs;
  const pct = p => (100 * p).toFixed(2) + '%';
  const downloads = element('div', null, 'system-file-row');
  for (const [title, data, type, suffix] of [
    ['Download study', last.study, 'text/plain', '.fsim'],
    ['Download receipt', last.report, 'application/json', '.json'],
  ]) {
    if (!data) continue;
    const button = element('button', title, 'small-button');
    button.onclick = () => download(data, type, study.name + suffix);
    downloads.append(button);
  }
  function probabilityScale(receipt) {
    const scale = element('div', null, 'probability-scale'), band = receipt.anytime_cs;
    scale.setAttribute('aria-hidden', 'true');
    const track = element('div'), mark = element('span');
    if (band) {
      const interval = element('span');
      interval.style.left = pct(band.lo);
      interval.style.width = pct(band.hi - band.lo);
      track.append(interval);
    }
    mark.style.left = pct(receipt.compliance_prob);
    track.append(mark);
    scale.append('0%', track, '100%');
    return scale;
  }
  const label = !last.study ? 'Unverified import · Reported estimate'
    : cs ? 'Original board · 13.43 mm' : 'Last estimate';
  out.replaceChildren(element('h3', `${label} · ${pct(r.compliance_prob)} at or below ${r.requirement_limit}\u00a0${r.unit}`), probabilityScale(r),
    element('p', cs
      ? `${Math.round(cs.n * cs.mean)} of ${cs.n} samples met the limit. The band shows the 95% anytime confidence interval for the pass probability, ${pct(cs.lo)} to ${pct(cs.hi)}. Sampling stopped at the requested precision.`
      : `First-order estimate around ${r.nominal_value.toFixed(3)} K. The receipt reports a passed derivative check. No sampling confidence interval. The limit applies only at the final instant.`));
  if (last.comparison) {
    const selected = element('div'), {thickness_m, receipt} = last.comparison;
    const band = receipt.anytime_cs;
    selected.id = 'slab-selected';
    selected.append(element('h3', `Selected board · ${format(thickness_m * 1000, 9)} mm · ${pct(band.mean)} at or below ${r.requirement_limit} W`),
      probabilityScale(receipt),
      element('p', `${Math.round(band.n * band.mean)} of ${band.n} samples met the limit. Mean heat flow ${receipt.mean.toFixed(4)} W.`),
      element('p', `95% anytime confidence interval for this board · ${pct(band.lo)} to ${pct(band.hi)}. Each interval covers one board. The difference has no confidence interval here.`));
    out.append(selected);
    out.append(element('h3', 'Original board statistics and files'));
  }
  out.append(element('p', `Mean ${r.mean.toFixed(4)} ${r.unit} · standard deviation ${r.std_dev.toFixed(4)} ${r.unit}`),
    element('p', `5th, 50th and 95th percentiles (${r.unit}) · ${[r.q05, r.q50, r.q95].map(v => v.toFixed(4)).join(' · ')}`), downloads);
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
  $('assembly-open').disabled = blocked || assemblyDraft.loading;
  $('assembly-save').disabled = editor.disabled || !assemblyDraft.source.trim();
  for (const button of document.querySelectorAll('[data-assembly-edit]')) {
    button.hidden = entry.id !== button.dataset.assemblyEdit;
    button.disabled = editor.disabled || modified;
  }
  const replay = $('otis-open');
  replay.hidden = entry.id !== 'elevator';
  replay.disabled = editor.disabled || !engine.wasm_ready || (modified && !assemblyDraft.editLabel);
  $('assembly-reset').disabled = blocked || assemblyDraft.loading || !modified;
  $('assembly-edit-state').textContent = assemblyDraft.loading ? 'Loading tracked .fsim source…'
    : modified ? 'Edited local copy · runs with this entry’s pinned tracked card packs'
      : assemblyDraft.loadedId === entry.id ? 'Matches tracked gallery file'
        : 'Ready to run tracked gallery file';
  $('assembly-run').disabled = editor.disabled || !engine.system_ready;
  refreshGalleryStudy(entry, modified, editor.disabled, 'geometry');
  refreshGalleryStudy(entry, modified, editor.disabled, 'uncertainty');
  $('assembly-browser').disabled = editor.disabled || !engine.wasm_ready || assemblyDraft.analysis !== 'transient';
  const preferBrowser = !engine.system_ready && engine.wasm_ready && assemblyDraft.analysis === 'transient';
  $('assembly-browser').className = preferBrowser ? 'button primary' : 'button secondary';
  $('assembly-run').className = preferBrowser ? 'button secondary' : 'button primary';
  $('assembly-cancel').hidden = !job;
  $('assembly-engine-state').textContent = job ? 'An experiment is running. You can close this dialog and return while it completes.'
    : assemblyDraft.analysis !== 'transient' ? 'This mode requires the native CLI.'
    : engine.wasm_ready ? 'Browser solver available for supported fixed-step models.' : 'Browser solver unavailable. See the WASM build steps in apps/observatory/README.md.';
  $('assembly-setup').hidden = !!engine.system_ready && !!engine.wasm_ready;
  $('assembly-build').hidden = !!engine.system_ready;
  $('assembly-notice').textContent = assemblyDraft.notice || 'Choose any tracked gallery assembly and analysis mode. Edit the .fsim text to test counterfactuals without changing files on disk.';
  $('assembly-notice').classList.toggle('error-text', assemblyDraft.error);
}
async function loadAssemblySource(id, savedSource, editLabel = '', {studyLimit, studyTarget, studyObjective} = {}) {
  const entry = galleryEntry(id); if (!entry) return;
  const seq = ++assemblyDraft.seq;
  assemblyDraft.studyLimit = studyLimit;
  assemblyDraft.studyTarget = studyTarget;
  assemblyDraft.loading = true; assemblyDraft.editLabel = editLabel; assemblyDraft.notice = ''; assemblyDraft.error = false;
  refreshAssemblyDialog();
  try {
    const res = await fetch('/api/assemblies/' + encodeURIComponent(entry.id));
    const data = await res.json();
    if (seq !== assemblyDraft.seq) return;
    if (!res.ok) throw new Error(data.error || 'Could not load tracked gallery source.');
    assemblyDraft.baseSource = data.source;
    assemblyDraft.source = savedSource ?? data.source;
    assemblyDraft.loadedId = entry.id;
    if (savedSource != null) assemblyDraft.notice = 'Source opened. Review the pinned packs and choose a run mode.';
    if (studyLimit != null) assemblyDraft.notice = 'Study opened. Review the upper limit and choose Estimate probability to run it.';
    if (studyTarget != null) assemblyDraft.notice = 'Study opened. Review the target and choose Size and replay to run it.';
    if (studyObjective) assemblyDraft.notice = `Study opened. Choose “${FIN_STUDIES.get(studyObjective).title}” to run it.`;
  } catch (error) {
    if (seq !== assemblyDraft.seq) return;
    assemblyDraft.baseSource = ''; assemblyDraft.source = savedSource ?? ''; assemblyDraft.loadedId = null;
    assemblyDraft.notice = error.message; assemblyDraft.error = true;
  } finally {
    if (seq === assemblyDraft.seq) {
      assemblyDraft.loading = false;
      syncRunControls();
      if (!assemblyDraft.error) {
        if (studyLimit != null) $('uncertainty-limit')?.focus();
        if (studyTarget != null) $('geometry-target')?.focus();
        if (studyObjective) $('size-' + studyObjective)?.focus();
      }
    }
  }
}
function selectSource() {
  const input = current.controls[$('source-input').selectedIndex];
  $('source-label').textContent = 'New value (' + input.unit + ') · currently ' + input.value;
  $('source-value').value = input.value;
}
function refreshSourceTime() {
  if (!current?.controls?.length) return;
  const t = current.snapshot.traces.time_s, at = t[cursorIndex];
  const last = cursorIndex === t.length - 1;
  $('source-time').textContent = last ? 'Move the chart cursor before the final sample.'
    : at === 0 ? 'Change the whole run, or move the chart cursor to insert a step.'
    : 'Switch at ' + at + ' s. Move the chart cursor to adjust.';
  $('source-review').disabled = last || $('assembly-reopen').disabled;
}
function reviewSourceChange() {
  const {source} = current.snapshot.assembly;
  const input = current.controls[$('source-input').selectedIndex];
  const t = current.snapshot.traces.time_s, at = t[cursorIndex];
  if (cursorIndex >= t.length - 1 || !$('source-value').reportValidity()) return;
  try {
    const value = $('source-value').valueAsNumber;
    const edit = changeInput(source, input, at, value);
    const label = input.name.slice(0, 28) + ' → ' + value + ' ' + input.unit + ' at ' + format(at, 6) + ' s';
    reviewVariant(edit, label);
  } catch (error) { notify(error.message, true); }
}
function reviewVariant(edit, label) {
  const {id, source} = current.snapshot.assembly;
  readAssemblyRequest({id, source:edit, analysis:'transient'});
  if (openAssemblyDraft(id, edit, 'transient', {previous:source, label})) {
    baseline = current;
    updateView();
  }
}
function openAssemblyDraft(id, source, analysis, {previous, label, ...study} = {}) {
  if (assemblyDraft.source !== assemblyDraft.baseSource && assemblyDraft.source !== source &&
      assemblyDraft.source !== previous) {
    assemblyDialog();
    assemblyDraft.notice = 'There are pending edits. Save if needed, then reset the draft before opening a different source.';
    assemblyDraft.error = true;
    refreshAssemblyDialog();
    return;
  }
  assemblyDraft.id = id;
  assemblyDraft.analysis = analysis;
  // Otis uses its edit label to allow replay of the two tracked variants only.
  void loadAssemblySource(id, source, id === 'elevator' ? '' : label, study);
  assemblyDialog();
  return true;
}
function assemblyDialog() {
  if (importing || systemLoading) return notify('Finish reading or selecting the current file first.');
  const box = modal('Run canonical .fsim assembly');
  box.append(element('p', 'Run a transient in your browser for timestamped probes. Use the native CLI for analysis reports and requirement verdicts. Both use the same pinned card packs.'));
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
  const file = element('input'); file.type = 'file'; file.accept = '.fsim'; file.id = 'assembly-file'; file.hidden = true;
  const open = element('button', 'Open .fsim…', 'small-button'); open.id = 'assembly-open';
  open.onclick = () => file.click();
  file.onchange = () => {importSelected(file.files); file.value = '';};
  const save = element('button', 'Save draft .fsim', 'small-button'); save.id = 'assembly-save';
  save.onclick = () => {
    const {id, source, analysis} = assemblyDraft;
    try {
      readAssemblyRequest({id, source, analysis});
      download(source, 'text/plain', id + '.fsim');
    } catch (error) {
      assemblyDraft.notice = error.message; assemblyDraft.error = true;
      refreshAssemblyDialog();
    }
  };
  row.append(open, file, save);
  const reset = element('button', 'Reset to tracked file', 'small-button'); reset.id = 'assembly-reset';
  const editState = element('span', '', 'small muted'); editState.id = 'assembly-edit-state';
  function addEdit(id, title, label, notice, edit) {
    const button = element('button', title, 'small-button');
    button.type = 'button'; button.dataset.assemblyEdit = id;
    button.addEventListener('click', () => {
      try {
        assemblyDraft.source = edit(assemblyDraft.baseSource);
        assemblyDraft.editLabel = label;
        assemblyDraft.notice = notice;
        assemblyDraft.error = false;
      } catch (error) {
        assemblyDraft.notice = error.message; assemblyDraft.error = true;
      }
      refreshAssemblyDialog();
    });
    row.append(button);
    return button;
  }
  for (const [variant, part, change] of [
    ['no-leaf', 'leaf spring', 'Removed the leaf spring. The pawl can still rotate.'],
    ['no-pawl', 'pawl', 'Removed the pawl and tied the rope directly to the platform.'],
  ]) {
    addEdit('elevator', 'Remove ' + part, 'without ' + part,
      change + ' Run the edited assembly to measure the fall.',
      source => elevatorVariant(source, variant)).dataset.elevatorEdit = variant;
  }
  addEdit('srm1453_slab', 'Fix face temperatures', 'fixed faces',
    'The faces stay at 307.15 K and 287.15 K. Only the ambient temperature varies by ±0.05 K. Run to compare this assumption.',
    fixedFaceSlab).id = 'slab-fixed';
  const replay = element('button', '3D catch replay', 'button secondary'); replay.id = 'otis-open';
  replay.type = 'button';
  replay.addEventListener('click', () => {
    const title = assemblyDraft.editLabel || 'intact';
    const view = modal('Otis safety catch · ' + title);
    const session = otisReplay(assemblyDraft.source);
    const back = element('button', '← Back to assembly', 'text-button');
    const dialog = $('dialog');
    dialog.addEventListener('close', session.close, {once:true});
    back.onclick = () => {
      dialog.removeEventListener('close', session.close);
      session.close();
      assemblyDialog();
    };
    view.append(back, session.panel,
      element('p', 'Slow-motion replay of accepted solver steps. The cutaway shows the pin and contact tip. Plate forces are step reactions. The editor keeps your assembly unchanged.', 'small muted'));
  });
  row.prepend(replay);
  row.append(reset, editState);
  const srcLabel = element('label', 'Assembly source (.fsim)'); srcLabel.htmlFor = 'assembly-source';
  const editor = element('textarea'); editor.id = 'assembly-source'; editor.rows = 12; editor.spellcheck = false;
  editor.setAttribute('aria-describedby', 'assembly-notice');
  const notice = element('p'); notice.id = 'assembly-notice'; notice.setAttribute('role', 'status');
  const engineState = element('p'); engineState.id = 'assembly-engine-state'; engineState.setAttribute('role', 'status');
  const setup = element('div', null, 'setup'); setup.id = 'assembly-setup';
  const refresh = element('button', 'Refresh engine status', 'text-button'); refresh.addEventListener('click', () => status(true));
  const build = element('div'); build.id = 'assembly-build';
  build.append(element('strong', 'Enable native analysis'), element('code', SYSTEM_BUILD));
  setup.append(build, refresh);
  const run = element('button', 'Run native analysis', 'button primary'); run.id = 'assembly-run'; run.addEventListener('click', () => runAssemblyGallery(false));
  const browser = element('button', 'Run in browser', 'button secondary'); browser.id = 'assembly-browser'; browser.addEventListener('click', () => runAssemblyGallery(true));
  const cancel = element('button', 'Cancel experiment', 'button danger'); cancel.id = 'assembly-cancel'; cancel.addEventListener('click', () => job?.abort());
  const details = element('details', null, 'system-support');
  details.append(element('summary', 'Execution contract & security boundary'),
    element('p', `Each gallery entry uses a server-pinned list of tracked material/interface packs from examples/assemblies/ and crates/fs-vkplate/packs/. Local edits stay in an isolated temporary directory and never modify files in the repository. Source limit: ${ASSEMBLY_LIMITS.bytes / 1024} KiB; report limit: 8 MiB; wall budget: 60 seconds.`),
    element('p', 'Browser solves stay in a worker. Use fixed SI steps, one uniform probe rate, at most 50,000 steps and 32,768 samples. Exported snapshots include your exact source. External packs and custom flags require the CLI.'));
  select.addEventListener('change', () => {
    const entry = galleryEntry(select.value); if (!entry) return;
    assemblyDraft.id = entry.id; assemblyDraft.analysis = entry.defaultAnalysis;
    void loadAssemblySource(entry.id);
  });
  analysisSelect.addEventListener('change', () => {
    assemblyDraft.analysis = analysisSelect.value; refreshAssemblyDialog();
  });
  editor.addEventListener('input', () => {
    assemblyDraft.editLabel = '';
    assemblyDraft.source = editor.value; assemblyDraft.notice = ''; assemblyDraft.error = false;
    refreshAssemblyDialog();
  });
  reset.addEventListener('click', () => {
    assemblyDraft.editLabel = '';
    assemblyDraft.source = assemblyDraft.baseSource; assemblyDraft.notice = 'Restored tracked gallery file.'; assemblyDraft.error = false;
    refreshAssemblyDialog();
  });
  const actions = element('div', null, 'system-file-row');
  actions.append(browser, run, cancel);
  const uncertainty = element('section', null, 'system-completed'); uncertainty.id = 'assembly-uncertainty';
  const geometry = element('section', null, 'system-completed'); geometry.id = 'assembly-geometry';
  box.append(grid, summary, row, srcLabel, editor, notice, engineState, actions, setup, geometry, uncertainty, details);
  refreshAssemblyDialog(); void status();
  if (assemblyDraft.loadedId !== assemblyDraft.id && !assemblyDraft.loading) void loadAssemblySource(assemblyDraft.id);
}
async function solveInBrowser(request, signal, onProgress) {
  const worker = new Worker('./assembly-worker.mjs', {type:'module'});
  try {
    return await new Promise((resolve, reject) => {
      signal.addEventListener('abort', () => reject(signal.reason), {once:true});
      worker.onerror = () => reject(new Error('The assembly worker could not start.'));
      worker.onmessage = ({data}) => {
        if (data.error) return reject(new Error(data.error + ' Try native analysis for unsupported models.'));
        if (data.progress != null) {
          if (onProgress) return onProgress(data.progress);
          const state = $('assembly-engine-state');
          if (state) state.textContent = 'Solving in browser · ' + Math.floor(100 * data.progress) + '%';
        } else resolve(data);
      };
      worker.postMessage(request);
    });
  } finally { worker.terminate(); }
}

// Reuse only a complete group still present in the local run library.
function trialGroup(run) {
  const group = run.trials?.rows.map(row => runs.find(r => r.id === row.id && r.trials === run.trials));
  return group?.every(Boolean) ? group : null;
}

function showStudy({report, design, replay}) {
  const r = readSourceDesign(report, design), best = r.best_design, c = r.constraints[0];
  const box = $('study-result'), save = element('button', 'Download study receipt', 'small-button');
  save.id = 'study-download';
  save.onclick = () => download(report, 'application/json', 'source-study.json');
  box.append(element('strong', 'Selected ' + design.input + ' = ' + format(best.x[0], 8) + ' ' + design.inputUnit),
    element('p', `Searched ${design.lower} to ${design.upper} ${design.inputUnit} · ${r.solver_used} · ${r.evaluations_used} evaluations · ${r.stop_reason}`),
    element('p', `${design.probe} target ${design.target} ${design.unit} · native ${format(best.raw_objective_qoi, 8)} · browser ${format(replay.value, 8)} ${design.unit}`));
  if (c) box.append(element('p', `${c.probe} ≤ ${c.limit} ${c.unit} · native ${format(c.value, 8)} · browser ${format(replay.reading, 8)} ${c.unit}`),
    element('strong', `Nominally ${c.nominal_compliant ? 'within' : 'over'} limit · robustness ${c.robust_status}`));
  if (c && c.nominal_compliant !== replay.within) box.append(element('p', 'The browser replay is on the opposite side of the limit.'));
  box.append(element('p', 'Final samples only. The selected design is an estimate. The receipt is available during this session.'), save);
}

function showTrials(run) {
  const group = trialGroup(run), base = group?.[0] ?? run;
  const panel = $('trial-panel'), box = $('trial-results');
  box.replaceChildren();
  $('study-result').replaceChildren();
  panel.hidden = !base.controls?.length;
  if (panel.hidden) return;
  $('trial-form').reset();
  $('trial-source').replaceChildren(...base.controls.map(c => new Option(c.name + ' · ' + c.value + ' ' + c.unit)));
  const names = base.snapshot.traces.series.map(p => p.label + ' (' + p.unit + ')');
  $('trial-probe').replaceChildren(...names.map(n => new Option(n)));
  $('trial-cap-probe').replaceChildren(new Option('No limit'), ...names.map(n => new Option(n)));
  $('trial-cap').disabled = $('trial-cap-field').hidden = true;
  if (!group && !run.study) return;
  panel.open = true;
  if (run.study) showStudy(run.study);
  const {rows, closest, goal, input, unit, time} = group ? run.trials : run.study;
  $('trial-source').selectedIndex = base.controls.findIndex(c => c.name === input);
  $('trial-values').value = group ? rows.slice(1).map(row => row.x).join(', ') : run.study.bounds.join(', ');
  $('trial-probe').selectedIndex = goal.probe;
  $('trial-target').value = goal.target;
  if (goal.limit) {
    $('trial-cap-probe').selectedIndex = goal.capProbe + 1;
    $('trial-cap').disabled = $('trial-cap-field').hidden = false;
    $('trial-cap').value = goal.cap;
  }
  if (!group) return;
  const limit = goal.limit ? ' · ' + goal.limit + ' ≤ ' + goal.cap : '';
  box.append(element('p', 'At ' + time + ' s · ' + goal.name + ' target ' + goal.target + limit),
    element('strong', closest == null ? 'No trial meets the limit.'
      : 'Closest' + (goal.limit ? ' within limit' : '') + ' · ' + input + ' = ' + rows[closest].x + ' ' + unit));
  for (const [i, row] of rows.entries()) {
    const match = group[i];
    const button = element('button', null, 'small-button');
    button.setAttribute('aria-pressed', String(match === run));
    button.append(element('strong', row.x + ' ' + unit + (row === rows[0] ? ' · original' : '')),
      element('span', format(row.value, 7) + ' ' + goal.unit + ' · gap ' + format(row.distance, 5) + ' ' + goal.unit));
    if (goal.limit) button.append(element('span', format(row.reading, 7) + ' ' + goal.capUnit + (row.within ? ' · within limit' : ' · over limit')));
    button.addEventListener('click', () => selectRun(match));
    box.append(button);
  }
  box.append(element('p', 'Select a trial to inspect it. Change just the target or limit to reuse these final samples. Ties retain the first value.'));
}

function trialPlan(run) {
  const input = run.controls[$('trial-source').selectedIndex];
  const values = trialValues($('trial-values').value, input.value);
  const probe = $('trial-probe').selectedIndex, capProbe = $('trial-cap-probe').selectedIndex - 1;
  const {series} = run.snapshot.traces;
  const goal = {probe, name:$('trial-probe').value, unit:series[probe].unit, target:$('trial-target').valueAsNumber,
    ...(capProbe >= 0 ? {capProbe, limit:$('trial-cap-probe').value, capUnit:series[capProbe].unit, cap:$('trial-cap').valueAsNumber} : {})};
  return {input, values:[input.value, ...values], goal};
}

async function optimizeInput(original, {input, values, goal}, signal, button) {
  const {id, source} = original.snapshot.assembly, {series} = original.snapshot.traces;
  const design = {input:input.name, inputUnit:input.unit, initial:input.value,
    lower:Math.min(...values), upper:Math.max(...values),
    probe:series[goal.probe].label, unit:goal.unit, target:goal.target,
    ...(goal.limit ? {capProbe:series[goal.capProbe].label, capUnit:goal.capUnit, cap:goal.cap} : {})};
  button.textContent = 'Optimizing with the native CLI…';
  const res = await fetch('/api/assembly/study', {method:'POST', signal,
    headers:{'Content-Type':'application/json', 'x-observatory-token':engine.token},
    body:JSON.stringify({model:{id, analysis:'transient', source}, design})});
  const {report, error} = await res.json();
  if (!res.ok) throw new Error(error || 'Native study failed.');
  const [value] = readSourceDesign(report, design).best_design.x;
  signal.throwIfAborted();
  // Replay even an unchanged selection, without reusing a cached trial.
  const selected = value === input.value ? source : changeInput(source, input, 0, value);
  const title = galleryEntry(id).title + ' · study · ' + input.name + ' = ' + value + ' ' + input.unit;
  const progress = f => { button.textContent = 'Replaying ' + Math.floor(f * 100) + '%'; };
  progress(0);
  const {snapshot, controls} = await solveInBrowser({id, source:selected, title}, signal, progress);
  signal.throwIfAborted();
  if (!controls.some(c => c.name === input.name && c.unit === input.unit && c.value === value))
    throw new Error('The browser solver did not confirm the selected input.');
  const run = prepareRun(snapshot, 'Local WASM', {controls});
  const replay = finalTrials([original.snapshot, run.snapshot], goal).rows[1];
  const bounds = [design.lower, design.upper].filter(x => x !== value);
  run.study = {report, design, replay, goal, input:input.name, bounds};
  return run;
}

async function compareRuns(mode) {
  if (job || importing || systemLoading || !engine.wasm_ready || current?.origin !== 'Local WASM') return;
  const study = mode === 'study', trials = mode !== 'step';
  if (study && !engine.system_ready) return;
  const previous = trials ? trialGroup(current) : null;
  const original = previous?.[0] ?? current, {id} = original.snapshot.assembly;
  const button = $(study ? 'run-study' : trials ? 'run-trials' : 'check-step'), label = button.textContent;
  const action = study ? 'Design study' : trials ? 'Trial comparison' : 'Step check';
  const controller = new AbortController();
  stopAudio(); job = controller;
  $('cancel').hidden = false; document.body.classList.add('busy'); syncRunControls(); library();
  const timeout = setTimeout(() => controller.abort('client-timeout'), 60000);
  try {
    const plan = trials ? trialPlan(original) : null;
    if (study) {
      const selected = await optimizeInput(original, plan, controller.signal, button);
      runs = [selected, original, ...runs.filter(r => r !== original)].slice(0, 8);
      baseline = original; job = null;
      selectRun(selected); persist();
      notify('Study complete. Showing the browser replay against the original.');
      return;
    }
    const variants = plan ? plan.values.slice(1).map(value => ({
      source:changeInput(original.snapshot.assembly.source, plan.input, 0, value),
      label:plan.input.name + ' = ' + value + ' ' + plan.input.unit,
    })) : refinedSources(original.snapshot);
    for (const {source} of variants) readAssemblyRequest({id, source, analysis:'transient'});
    const results = [];
    for (const [index, {source, dt, label}] of variants.entries()) {
      const held = previous?.find(r => r.snapshot.assembly.source === source);
      if (held) { results.push(held); continue; }
      const title = galleryEntry(id).title + ' · ' + (label ?? 'dt = ' + dt + ' s');
      const progress = fraction => {
        button.textContent = 'Solving ' + (results.length + 1) + ' of ' + variants.length + ' · ' + Math.floor(fraction * 100) + '%';
      };
      progress(0);
      const {snapshot, controls} = await solveInBrowser({id, source, title}, controller.signal, progress);
      controller.signal.throwIfAborted();
      if (plan && !controls.some(c => c.name === plan.input.name && c.unit === plan.input.unit && c.value === plan.values[index + 1]))
        throw new Error('The solver did not confirm the requested source value.');
      results.push(prepareRun(snapshot, 'Local WASM', {controls}));
    }
    if (plan) {
      const group = [original, ...results], {input, values, goal} = plan;
      const {rows, closest} = finalTrials(group.map(r => r.snapshot), goal);
      const summary = {input:input.name, unit:input.unit, goal, closest, time:original.snapshot.traces.time_s.at(-1),
        rows:rows.map((row, i) => ({...row, id:group[i].id, x:values[i]}))};
      // Store IDs only so old groups cannot retain evicted traces.
      for (const run of group) run.trials = summary;
      const selected = group[closest ?? 0];
      runs = [selected, ...group.filter(r => r !== selected), ...runs.filter(r => !group.includes(r))].slice(0, 8);
      baseline = original; job = null;
      selectRun(selected); persist();
      notify(closest == null ? 'No trial meets the limit. Showing the original.' : 'Showing the closest qualifying trial.');
      return;
    }
    const [half, fine] = results;
    const rows = stepDifferences(original.snapshot, half.snapshot, fine.snapshot);
    fine.refinement = {steps:[variants[0].dt * 2, variants[0].dt, variants[1].dt], rows};
    runs = [fine, half, original, ...runs.filter(r => r !== original)].slice(0, 8);
    baseline = half; job = null;
    selectRun(fine); persist();
    notify('Step check complete. Showing the quarter step against the pinned half step.');
  } catch (error) {
    const message = controller.signal.aborted
      ? action + (controller.signal.reason === 'client-timeout' ? ' timed out.' : ' cancelled.')
      : error.message;
    notify(message + ' Previous runs and draft retained.', true);
  } finally {
    clearTimeout(timeout); job = null; button.textContent = label;
    $('cancel').hidden = true; document.body.classList.remove('busy'); syncRunControls(); library();
  }
}

async function runAssemblyGallery(browser, study = null) {
  if (job || importing || systemLoading || assemblyDraft.loading) return;
  const {id, analysis, source, loadedId, baseSource} = assemblyDraft;
  const modified = loadedId === id && source !== baseSource;
  if (study && modified) return;
  if (loadedId !== id || (browser && (analysis !== 'transient' || !engine.wasm_ready))) return;
  if (!browser && !engine.system_ready) return;
  const payload = browser || modified ? {id, analysis, source} : {id, analysis};
  let entry;
  try { entry = readAssemblyRequest(payload).entry; }
  catch (error) { assemblyDraft.notice = error.message; assemblyDraft.error = true; refreshAssemblyDialog(); return; }
  const edit = modified ? ` (${assemblyDraft.editLabel || 'edited'})` : '';
  const title = `${entry.title} · ${analysis}${edit}`;
  const origin = browser ? 'Local WASM' : 'Local engine';
  assemblyDraft.notice = ''; assemblyDraft.error = false;
  stopAudio(); const controller = new AbortController(); job = controller;
  $('cancel').hidden = false; $('parameters').disabled = true; document.body.classList.add('busy'); syncRunControls(); library();
  const start = performance.now();
  const ticker = setInterval(() => {$('activity').textContent = `${origin} (${entry.id} · ${analysis}) running · ${((performance.now() - start) / 1000).toFixed(1)} s elapsed`;}, 250);
  const timeout = setTimeout(() => controller.abort('client-timeout'), browser ? 60000 : 65000);
  try {
    let snapshot, controls;
    if (study) {
      const res = await fetch('/api/assembly/study', {method:'POST', signal:controller.signal,
        headers:{'Content-Type':'application/json', 'x-observatory-token':engine.token},
        body:JSON.stringify({model:payload, ...study})});
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Native study failed.');
      controller.signal.throwIfAborted();
      let receipt;
      if (study.target || study.objective) {
        receipt = JSON.parse(data.report).receipt;
        const preset = study.objective ? FIN_STUDIES.get(study.objective) : GEOMETRY_STUDIES.get(id);
        const length = geometryLength(preset, receipt.best_design.x[0]);
        snapshot = readAnalysisReport(data.replay, `${title} · ${length}`);
        geometryResults.set(study.objective ?? id, {...data, receipt, snapshot});
      } else {
        receipt = readGalleryUncertainty(data.report, UNCERTAINTY_STUDIES.get(id), study.limit.value);
        if (study.thickness_m != null) {
          if (data.comparison?.thickness_m !== study.thickness_m) throw new Error('Missing selected slab result.');
          data.comparison.receipt = readGalleryUncertainty(data.comparison.report, SELECTED_SLAB_UQ, study.limit.value);
        }
        uncertaintyResults.set(id, {...data, receipt});
      }
      assemblyDraft.notice = data.comparison ? 'Completed both board estimates at the same heat limit.'
        : `Completed ${receipt.name} in ${receipt.evaluations_used} evaluations.`;
      notify(assemblyDraft.notice);
      return;
    }
    if (browser) {
      ({snapshot, controls} = await solveInBrowser({id, source, title}, controller.signal));
    } else {
      const res = await fetch('/api/assembly/run', {method: 'POST', headers: {'Content-Type': 'application/json', 'x-observatory-token': engine.token},
        body: JSON.stringify(payload), signal: controller.signal});
      const data = await res.json(); if (!res.ok) throw new Error(data.error || 'Native assembly execution failed.');
      snapshot = readAnalysisReport(data.report, title);
    }
    controller.signal.throwIfAborted();
    job = null;
    addRun(snapshot, origin, {controls});
    assemblyDraft.notice = `Completed ${entry.id} (${analysis}) in ${((performance.now() - start) / 1000).toFixed(2)} s wall time.`;
    assemblyDraft.error = false;
    if ($('assembly-select')) $('dialog').close();
    notify(`${origin} · ${assemblyDraft.notice}`);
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
async function selectSystemChannels(run = null) {
  const result = run ? {report:run.systemReport, scene:run.systemScene, name:run.snapshot.title} : systemDraft.completed;
  if (!result || job || importing || systemLoading) return;
  const origin = run?.origin ?? 'Local engine', native = origin === 'Local engine';
  importing = true; syncRunControls();
  try {
    readSystemReport(result.report);
    const file = {name: 'native-system-report.json', size: new TextEncoder().encode(result.report).length, text: async () => result.report};
    const snapshot = await readImport([file], {chooseChannels: channels => chooseChannels(channels, {native})});
    if (snapshot == null) {
      if (run) return;
      systemDraft.notice = 'Completed report retained. Reopen Run system scene to choose channels or export the full native report.';
      systemDraft.error = false; notify(systemDraft.notice); return;
    }
    snapshot.title = result.name;
    if (native) snapshot.source.material = 'Authored parameters from the submitted system scene.';
    addRun(snapshot, origin, {systemReport:result.report, systemScene:result.scene});
    if (run) {
      $('dialog').close();
      return notify('Showing a new selection from the same report. No simulation was run.');
    }
    systemDraft.notice = 'Native channels accepted. The complete native report remains available for export or another channel selection.';
    systemDraft.error = false; $('dialog').close(); notify(systemDraft.notice);
  } catch (error) {
    if (run) return notify(error.message, true);
    systemDraft.notice = `Signal view unavailable: ${error.message} The completed native report is retained; reopen Run system scene to export it.`;
    systemDraft.error = true; notify(systemDraft.notice, true);
  } finally {importing = false; syncRunControls();}
}
function downloadSystemReport(report, title) {
  const name = (title || 'native-system').replace(/\.json$/i, '').replace(/[^a-z0-9_-]+/gi, '-').slice(0, 70);
  download(report, 'application/json', name + '.native-report.json');
}
function exportNativeReport() {
  if (current?.snapshot.cht) return download(current.snapshot.cht_report,'application/json',nameFor('cht-report.json'));
  if (current?.snapshot.duct) return download(current.snapshot.duct_report,'application/json',nameFor('duct-report.json'));
  if (current?.snapshot.cooling) return download(current.snapshot.cooling_report, 'application/json', current.snapshot.cooling.run+'.report.json');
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
  box.append(element('h3', 'Run a canonical .fsim assembly'), element('code', SYSTEM_BUILD), element('p', 'Choose Run assembly to edit a gallery model. Run in browser plots timestamped transient probes when the WASM bundle supports the model. Native analysis opens the CLI report and requirement verdicts.'));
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
    ['Canonical .fsim gallery runs', 'Core solve via fs-runtime-wasm in a worker or fs-cli run + explain locally, both with server-pinned gallery card packs (assembly-runtime.mjs, server.mjs)'],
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
  if (current.origin !== 'Local engine' && current.origin !== 'Local WASM') box.append(element('p', 'This data was imported or restored. Its stated source is not authenticated, even when it names a native solver.'));
  if (s.inputs) {
    box.append(element('h3', 'Inputs attached to this result')); const t = element('table', null, 'evidence-table');
    for (const [k, v] of Object.entries(s.inputs)) {const r = element('tr'); r.append(element('th', k), element('td', String(v))); t.append(r);} box.append(t);
  }
  if (s.duct || (s.cht && current.coolingFiles)) {
    const fins=current.coolingFiles?.fins;
    const board=s.cht?.junctions;
    box.append(element('h3',fins?'Plate fins · minimum total inflow':board?'Board and package junctions':s.cht?'Heated obstacle · 20 ms startup':'Steady airflow and heat transfer'),
      element('p',fins?fins.caption+' Open the design table to download all 12 outcomes.':
        board?'Each junction exchanges heat through two resistances. The arrows show heat flow at the reported temperature. The board and case paths can carry heat into an idle chip.':
        s.cht?.frames?'The scene, VTR and source report below describe the full run ending at 20 ms. Export the snapshot to keep every grid and its report.':
        s.cht?'Only the final grid was saved. The two examples use different grids and subgrid models. Compare power on the same grid.':
        'One 1 mm grid. Export the snapshot to reopen these fields and the report together. The comparison is an estimate without a mesh convergence study.'));
    if (current.coolingFiles) {
      const {scene,field} = current.coolingFiles;
      const sceneName=fins?'heatsink.json':board?s.title.replace(/\.vtr$/i,'.json'):s.cht?'wake.json':'duct.json';
      for (const [id,label,data,name] of [['scene','Download scene JSON',scene,sceneName],['grid',s.cht?.frames?'Download final VTR field':'Download VTR field',field,s.cht?s.title:'duct.vtr']]) {
        const save = element('button',label,'button secondary');
        save.id = 'duct-'+id;
        save.onclick = () => download(data,'application/octet-stream',name);
        box.append(save);
      }
    }
  }
  if (s.cooling) {
    const d = s.cooling.design;
    const study = d && (d.pulse ? 'pulse-design' : d.fan ? 'fan-case-design' : 'power-design');
    if (d) {
      const save = element('button','Download sizing report','small-button');
      save.id = 'cooling-design-report';
      save.onclick = () => download(s.cooling_design,'application/json',d.id+'.json');
      const scroll = element('div',null,'evidence-scroll'), table = element('table',null,'evidence-table');
      table.id = 'cooling-candidates';
      table.style.whiteSpace = d.pulse ? 'pre' : 'nowrap';
      const header = element('tr');
      const columns = d.pulse ? ['Scale', 'Inlet (K)', 'Peak (K)', 'Final (K)']
        : [d.fan ? 'Fan %' : 'Heat (W)', ...(d.fan ? ['Case'] : []), 'Peak (K)', 'Nominal'];
      for (const title of columns)
        header.append(element('th',title));
      table.append(header);
      for (const {run,value,temperature,caseName,selected,time,final,inlet} of d.rows) {
        const row = element('tr');
        const verdict = temperature > d.limit ? 'Above' : 'Within';
        if (d.pulse) {
          row.append(element('th',value+'×\n'+(selected ? 'Selected' : verdict)),element('td',inlet),
            element('td',temperature.toFixed(6)+'\nat '+time+' s'),element('td',final.toFixed(6)+'\nat 2 s'));
        } else {
          row.append(element('th',d.fan ? value*100 : value));
          if (d.fan) {
            const name = element('td',caseName);
            // Let the case name wrap at a hyphen before splitting a number.
            name.style.whiteSpace = name.style.overflowWrap = 'normal';
            row.append(name);
          }
          row.append(element('td',temperature.toFixed(6)),element('td',selected ? 'Selected' : verdict+(d.fan ? '' : ' limit')));
        }
        if (current.coolingFiles && !selected) {
          const inspect = element('button','Inspect','small-button');
          inspect.setAttribute('aria-label','Inspect field for '+(d.pulse ? value+'×' : d.fan ? value*100+'%' : value+' W')+
            (caseName ? ' '+caseName : ''));
          inspect.disabled = Boolean(job || importing || systemLoading);
          inspect.onclick = () => {
            $('dialog').close();
            void runNative('/api/cooling/run',{id:study,studyId:d.id,trialRun:run});
          };
          row.firstChild.append(element('br'),inspect);
        }
        table.append(row);
      }
      scroll.append(table);
      box.append(element('h3','Nominal sizing · '+d.rows.length+' evaluations'),
        element('p','The search uses a '+d.limit+' K limit after the required margin. It excludes engineering uncertainty. ' +
          (d.pulse ? (current.coolingFiles ? 'At 1× the heater delivers 20 W for 0.25 s, then turns off. ' : 'The scale multiplies the original startup pulse. ') +
            'The search assumes a larger pulse cannot lower the peak. Peaks include the initial sample. Temperatures between samples and other inlet conditions remain unchecked.'
            : d.fan ? 'Only the two declared cases were evaluated. The search assumes faster fans cannot raise the peak.'
            : 'The search assumes greater delivered power cannot lower the peak. The final bracket spans '+d.width+' W.')),
        element('p',current.coolingFiles ? 'Inspect solves one trial and adds its field to the run library. Pin the selected field first to compare them.'
          : 'Unverified saved data. The selected run and reported receipts agree with the engineering report.'),
        save,scroll);
    }
    if (current.coolingFiles) {
      const files = current.coolingFiles;
      if (d) {
        const link = element('a','Download current sizing study .fsim','small-button');
        link.id = 'cooling-design-input';
        link.href = '/runtime/study/' + study;
        link.download = study + '.fsim';
        box.append(element('p','Open the study to repeat the search. The solved project below contains just the selected case.'),link);
      }
      if (files.project.includes('(metadata :name "heatsink-fan-reference" ')) {
        const edit = element('button','Edit operating point','button secondary');
        edit.id = 'cooling-edit';
        edit.onclick = () => importSelected([new File([files.project], 'heatsink-fan.fsim')]);
        box.append(edit);
      }
      box.append(element('h3', 'Original solver files'),
        element('p', 'Save these files before reloading. The package root matches the CLI receipt. This comparison does not certify the model.'),
        element('code', files.root));
      for (const [id, label, contents, filename] of [
        ['download', 'Download solved project', files.project, s.source.model],
        ['field', 'Download VTU field', files.field, s.cooling.run + '.field.vtu'],
        ['html', 'Download HTML report', files.html, s.cooling.run + '.report.html'],
        ['evidence', 'Download evidence package', files.evidence, s.cooling.run + '.fspkg'],
      ]) {
        const save = element('button', label, 'button secondary');
        save.id = 'cooling-' + id;
        save.onclick = () => download(contents, 'application/octet-stream', filename);
        box.append(save);
      }
    }
    const table = element('table', null, 'evidence-table');
    table.id = 'cooling-budget';
    box.append(element('h3', 'Reported temperature uncertainty · Estimated'),
      element('code', s.cooling.run),
      element('p', 'The mesh counts and temperature extrema agree with the report. This does not verify file identity, region membership or compliance. Export source report preserves the original JSON text.'), table);
    for (const {kind,state,value,reason} of s.cooling.terms) {
      const row = element('tr'), cell = element('td');
      const amount = value === null ? 'Unmeasured' : state === 'negligible' ? 'Negligible' : '±'+value+' K';
      const detail = element('details');
      detail.append(element('summary', amount), element('p', reason || 'No reason supplied.'));
      cell.append(detail); row.append(element('th', kind), cell); table.append(row);
    }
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
  const compact=current.snapshot.assembly || current.snapshot.duct || current.snapshot.cht;
  download(JSON.stringify(retainedSnapshot(current.snapshot), null, compact ? 0 : 2) + '\n', 'application/json', nameFor('json'));
}
function pin() {if (!current) return notify('Load a run before pinning a baseline.'); baseline = current; updateView(); notify(current.snapshot.analysis ? 'Baseline pinned. Matching assembly probes compare by recorded index; time, frequency and physical mode alignment are not established.' : 'Baseline pinned. Matching channel names and declared units compare with dashed lines; mesh probes require matching source geometry.');}
async function importSelected(files) {
  const selected = Array.from(files); if (!selected.length) return;
  if (job) return notify('Cancel the experiment before importing another run.');
  if (importing || systemLoading) return notify('Finish reading or selecting the current file before selecting another run.');
  importing = true; syncRunControls();
  try {
    if (selected.length === 1 && /\.fsim$/i.test(selected[0].name)) {
      if (assemblyDraft.loading) throw new Error('Wait for the gallery source to finish loading.');
      const {entry, source, analysis, coolingTarget, coolingPreset, coolingProject, ...study} = await readAssemblyFile(selected[0]);
      importing = false;
      if (coolingProject || coolingPreset || coolingTarget != null) {
        $('cooling-case').value = coolingProject?.id || coolingPreset || 'heatsink-compliance';
        if (coolingPreset) $('cooling-adjoint').value = study.adjoint ? 'adjoint' : 'samples';
        if (coolingProject?.speedPercent != null) $('cooling-speed').value = coolingProject.speedPercent;
        if (coolingProject?.id === 'heatsink-fan') {
          steadyProjectVersion = coolingProject.projectVersion;
          $('cooling-heat').value = coolingProject.heatW;
          $('cooling-inlet').value = coolingProject.inletK;
        }
        if (coolingProject?.reservoirK != null) $('cooling-reservoir').value = coolingProject.reservoirK;
        if (coolingProject?.fidelity) $('cooling-fidelity').value = coolingProject.fidelity;
        if (coolingProject?.placement) $('cooling-placement').value = coolingProject.placement;
        if (coolingTarget != null) $('cooling-target').value = study.limit === 32 ? 'full' : coolingTarget;
        if ($('dialog').open) $('dialog').close();
        syncRunControls();
        if (coolingProject || coolingPreset) {
          $('cooling-case').focus();
          return notify(coolingProject ? 'Cooling project restored. Review the controls in Run library before running it.'
            : 'Cooling study selected. Review the inputs in Run library before running it.');
        }
        $('cooling-target').focus();
        return notify(`Heatsink study opened at ${coolingTarget}%. Review the target and choose ${$('run-cooling').textContent} to run it.`);
      }
      return openAssemblyDraft(entry.id, source, analysis, study);
    }
    const kind = importKind(selected);
    const units = kind === 'signal' || kind === 'json-pair' ? {} : await coordinateUnits(kind === 'collection', kind === 'cooling' || kind === 'cht');
    if (units == null) return;
    notify(kind === 'collection' ? 'Reading the recorded collection…' : 'Reading the selected result…');
    let systemReport;
    const snapshot = await readImport(selected, {...units, chooseChannels, onSystemReport:text => {systemReport = text;},
      onFinStudy:(bundle,study)=>showFinStudy(bundle,study,false),
      onGridStudy:(text,study)=>{
        showGridStudy(text,study);
        notify('Imported grid comparison opened. Source claims remain unverified.');
      },
      onGalleryStudy:(report, study, receipt) => {
        const box = modal(receipt.probe + ' · saved uncertainty study');
        renderUncertainty(box, study, {report, receipt});
        box.append(element('p', 'The source, inputs and results in this file have not been independently checked. Open the study .fsim to run the current gallery model.'));
      },
      onStartup:(files, study) => {
        showStartup(files, study);
        notify('Imported comparison opened. Source claims remain unverified.');
      },
      onProbability:(text, study) => {
        showProbability(text, study);
        notify('Imported study opened for review. Source claims remain unverified.');
      },
      onSensitivity:(text, study) => {
        showSensitivity(text,study);
        notify('Opened imported temperature sensitivity. Source claims remain unverified.');
      }});
    if (snapshot == null) return;
    if (job) throw new Error('An experiment started during import. Cancel it before importing.');
    addRun(snapshot, 'Imported', {systemReport}); notify(`Imported ${snapshot.title}. Source claims remain unverified.`);
  } catch (e) {
    if ($('dialog').open && $('assembly-select')) {
      assemblyDraft.notice = e.message; assemblyDraft.error = true;
    }
    notify(`Import refused: ${e.message} Previous result retained.`, true);
  }
  finally {importing = false; syncRunControls();}
}
// A close event is queued. It may belong to the previous use of this
// dialog, even after the next unit or channel picker has opened.
function cancelImportOnClose(control,resolve) {
  const dialog=$('dialog');
  const close=()=>{
    if (dialog.open && dialog.contains(control)) return;
    dialog.removeEventListener('close',close);
    resolve(null);
  };
  dialog.addEventListener('close',close);
  return close;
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
    const close = cancelImportOnClose(select,resolve);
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
function coordinateUnits(collection = false, cooling = false) {
  return new Promise(resolve => {
    const box = modal(collection ? 'Declare the recorded collection units' : 'Declare the mesh coordinate unit');
    box.append(element('p', 'VTK coordinates do not necessarily declare units. Choose the unit used by the exporter. Field Unit attributes are retained unchanged.'));
    const label = element('label', 'Coordinate unit'); label.htmlFor = 'import-length-unit';
    const select = element('select'); select.id = 'import-length-unit';
    if (cooling) box.append(element('p', 'Confirm metres for the native cooling field. The report stays attached to the mesh as an unverified source.'));
    for (const [value, text] of [['', 'Choose explicitly…'], ['m', 'Metres (m)'], ['mm', 'Millimetres (mm)'], ['cm', 'Centimetres (cm)']]) {
      if (cooling && value && value !== 'm') continue;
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
    const close = cancelImportOnClose(select,resolve);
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
$('run-cooling').addEventListener('click', runCooling);
$('cooling-case').addEventListener('change', syncRunControls);
$('wake-output').addEventListener('change', syncRunControls);
$('cooling-target').addEventListener('change', syncRunControls);
$('cooling-fidelity').addEventListener('change', syncRunControls);
$('cooling-adjoint').addEventListener('change', syncRunControls);
$('cancel-cooling').addEventListener('click', () => job?.abort());
$('run-assembly').addEventListener('click', assemblyDialog);
$('assembly-back').addEventListener('click', () => {current = null; updateView();});
$('system-back').addEventListener('click', () => {current = null; updateView();});
$('system-reselect').addEventListener('click', () => selectSystemChannels(current));
$('system-download').addEventListener('click', () => {
  if (current?.systemScene) download(current.systemScene, 'application/json', nameFor('scene.json'));
});
$('source-input').addEventListener('change', selectSource);
$('source-review').addEventListener('click', reviewSourceChange);
$('check-step').addEventListener('click', () => compareRuns('step'));
$('trial-source').addEventListener('change', () => { $('trial-values').value = ''; });
$('trial-probe').addEventListener('change', () => { $('trial-target').value = ''; });
$('trial-cap-probe').addEventListener('change', () => {
  $('trial-cap').disabled = $('trial-cap-field').hidden = $('trial-cap-probe').selectedIndex === 0;
  $('trial-cap').value = '';
});
$('trial-form').addEventListener('submit', event => {
  event.preventDefault();
  void compareRuns(event.submitter === $('run-study') ? 'study' : 'trials');
});
$('precision-review').addEventListener('click', () => {
  const mode = $('precision-mode').value;
  try { reviewVariant(changePrecision(current.snapshot.assembly.source, mode), mode); }
  catch (error) { notify(error.message, true); }
});
$('assembly-download').addEventListener('click', () => download(current.snapshot.assembly.source, 'text/plain', nameFor('fsim')));
$('ledger-download').addEventListener('click', () => {
  const ledger = current?.snapshot.assembly?.ledger_json;
  if (ledger) download(ledger, 'application/json', nameFor('ledger.json'));
});
$('assembly-reopen').addEventListener('click', () => {
  const {id, source} = current.snapshot.assembly;
  openAssemblyDraft(id, source, 'transient');
});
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
