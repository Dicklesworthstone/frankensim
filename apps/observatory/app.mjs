import {ENERGY_TERMS, MAX_BYTES, validateSnapshot as validateSignalSnapshot, validateInputs, toCSV, audioRate, matchChannels, peakDifferences, stepDifferences, finalTrials} from './protocol.mjs';
import {refinedSources} from './assembly-runtime.mjs';
import {SectionView, drawPlot, format, palette, nearest, spectrum} from './visuals.mjs';
import {MESH_SCHEMA, validateMeshSnapshot} from './mesh-data.mjs';
import {finalReadings, importKind, readEngineering, readFinBundle, readFinGrid, readImport} from './import-files.mjs';
import {MeshWorkspace} from './mesh-ui.mjs';
import {fanCSV, fixedFan, readFanStudy} from './fan-network.mjs';
import {SECTION, LAYERS, PIPE_EXAMPLES, PIPE_WAVE, STEADY_EXAMPLES, SYSTEM_BUILD, SYSTEM_EXAMPLES, SYSTEM_LIMITS, SYSTEM_KINDS, readSystemScene, readSystemReport, readWallStudy, wallStudyPlan, wallTrial, wallExtremes, wallReplayDifferences, sourcePoint, magnetBranches, slidingPoint, setSlidingPoint, sampleCoreLoss, setSamplePower, couponRequest, couponProperties, setCouponProperties, sectionConductivity, setSectionConductivity, systemInputs, changeSystemInput} from './system-scene.mjs';
import {ASSEMBLY_GALLERY, ASSEMBLY_LIMITS, BLOCK_PRECISIONS, COOLING_STUDIES, FIN_STUDIES, GEOMETRY_STUDIES, RADIATING_PLATES, SELECTED_SLAB_UQ, UNCERTAINTY_STUDIES, changeInput, changePrecision, conditionInsulation, coolingProjectName, coveredSlab, elevatorVariant, fixedFaceSlab, galleryEntry, readAssemblyFile, readAssemblyRequest, readGalleryUncertainty, readSourceDesign, springTrial, staticTubes, trialValues} from './assembly-gallery.mjs';
import {otisReplay} from './otis-view.mjs';
import {ANALYSIS_SCHEMA, analysisSignals, readAnalysisReport, readPlateSensitivity, readProbabilityStudy, readStartupPair, validateAnalysisSnapshot} from './analysis-data.mjs';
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
let pinnedSection = null;
let pinnedBoard = null;
let wallPlan = null, wallResult = null, wallRanges;
let offeredConductivity = null;
let appliedLoss = null;
let appliedSliding = null;
let appliedCoupon = null;
const sceneDrafts = new Map();
const assemblyDraft = {
  id: ASSEMBLY_GALLERY[0].id, analysis: ASSEMBLY_GALLERY[0].defaultAnalysis,
  studyLimit: null, studyTarget: null,
  baseSource: '', source: '', editLabel: '', loadedId: null, loading: false, notice: '', error: false, seq: 0,
};
let state = 'hot', layer = 0, group = 'Pa', hidden = new Set(), cursorIndex = 0, plotLayout = null;
let xIndex = -1;
const timeChartLabel = $('trace').getAttribute('aria-label');
let audio = null, audioSource = null, audioGeneration = 0, noticeTimer, rendering = false;
const fftCache = new WeakMap();
const scene = new SectionView($('scene'), selected => {layer = selected; updateView();});
const meshWorkspace = new MeshWorkspace({notify, showGridStudy, onBack: () => {current = null; updateView();},
  exportHistory: traces => download(toCSV({traces}), 'text/csv', nameFor('history.csv')),
  exportComparison: traces => download(toCSV({traces}), 'text/csv', nameFor('comparison.csv'))});
const analysisWorkspace = new AnalysisWorkspace({notify, download, onSignals: openSignals, onBack: () => {current = null; updateView();}});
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
  const network = $('cooling-case').value === 'fan-network';
  $('network-input').hidden = !network;
  $('cooling-last-network').disabled = blocked;
  $('network-ranges').hidden = $('network-test').value==='0';
  for (const input of $('network-input').querySelectorAll('input,select')) input.disabled = blocked || !network;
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
  $('run-cooling').textContent = network ? 'Find and check fan speed' : sensitivity ? 'Start 16-solve study' : board ? 'Solve chip temperatures' : fins ? 'Compare 12 fin designs' :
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
    : network ? 'Compare your current speed to a 0.5–2× search. Recheck the result on the same chip, air channels and bypass. Illustrative fan curve.'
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
  $('system-reselect').disabled = $('system-back').disabled = $('system-finals').disabled = blocked;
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
    const kept = new Map(); let bytes = 2;
    // Give the comparison first use of the budget, then restore library order.
    for (const r of new Set([current, baseline, ...runs])) {
      if (!r || !runs.includes(r)) continue;
      const json = JSON.stringify({snapshot: retainedSnapshot(r.snapshot), added: r.added,
        ...(r === current && {selected:true}), ...(r === baseline && {pinned:true}),
        ...(r.systemReport ? {systemReport: r.systemReport} : {})});
      if (bytes + json.length + 1 > 3 * 1024 * 1024) continue;
      kept.set(r, json); bytes += json.length + 1;
    }
    const saved = runs.map(r => kept.get(r)).filter(Boolean);
    localStorage.setItem(STORE, '[' + saved.join(',') + ']');
    if (saved.length < runs.length) notify('Browser storage is bounded. Export large or older runs for durable retention.');
  } catch {notify('Browser storage is unavailable or full. Your run is still open; export it to keep a copy.');}
}
function restore() {
  try {
    const raw = localStorage.getItem(STORE); if (!raw || raw.length > 4 * 1024 * 1024) return;
    const saved = JSON.parse(raw); if (!Array.isArray(saved)) return;
    let selected;
    for (const r of saved.slice(0, 8)) {
      try {
        if (r.systemReport != null) {
          if (!r.snapshot?.traces || r.snapshot.assembly || r.snapshot.section) continue;
          readSystemReport(r.systemReport);
        }
        const run = {id: crypto.randomUUID(), snapshot: validateSnapshot(r.snapshot), origin: 'Restored',
          ...(r.systemReport != null ? {systemReport: r.systemReport} : {}),
          added: typeof r.added === 'string' ? r.added.slice(0, 50) : ''};
        runs.push(run);
        if (r.selected === true) selected ??= run;
        if (r.pinned === true) baseline ??= run;
      } catch { /* A bad entry cannot poison valid runs. */ }
    }
    if (runs.length) selectRun(selected ?? runs[0], false);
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
  runs = [r, ...runs].slice(0, 8);
  if (baseline && !runs.includes(baseline)) runs[7] = baseline;
  selectRun(r);
}
async function openSignals(report, index, time) {
  if (job || importing) return;
  try {
    const snapshot = await analysisSignals(report.snapshot, index, chooseChannels);
    if (!snapshot || current !== report || job) return;
    const run = prepareRun(snapshot, report.origin);
    // Keep the full report beside the signals even when the library is full.
    runs = [report, ...runs.filter(r => r !== report)];
    showRun(run); cursorTo(time);
    $('trace').scrollIntoView({block:'center'}); $('trace').focus({preventScroll:true});
    notify(`Opened ${snapshot.traces.series.length} of ${report.snapshot.analysis.probes.length} probes. Select the source report in the run library to return.`);
  } catch (error) {notify(error.message, true);}
}
function selectRun(run, remember = true) {
  if (job) return notify('Cancel the running experiment before switching runs.');
  stopAudio(); current = run; hidden = new Set(); cursorIndex = 0; $('cursor').value = 0; $('zoom').value = '1';
  xIndex = -1; plotLayout = null; $('trace').setAttribute('aria-label', timeChartLabel);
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
  if (remember) persist();
}
function libraryTitle({snapshot, systemReport}) {
  // Retained runs from different experiments share the same filename.
  // Identify the selected trace without relabeling the original report.
  if (systemReport && /^observatory-report(?: \(\d+\))?\.json$/i.test(snapshot.title)) {
    const {series,time_s:t} = snapshot.traces;
    const extra = series.length > 1 ? ' +' + (series.length-1) : '';
    return `${series[0].label}${extra} · ${format(t[0],5)}–${format(t.at(-1),5)} s`;
  }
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
function engineTrace({name,fuel,trace,zones,source,unavailable,catalyst},rows,reference) {
  if (unavailable!=null) return element('p',name+' · Emissions unavailable. '+unavailable);
  const details = element('details',null,'engine-trace'), plot = element('canvas');
  const cursor = element('input'), reading = element('output'), legend = element('div',null,'section-key system-file-row');
  const x = trace.map(p=>p.angle_deg), range = [x[0],x.at(-1)];
  const lines = [], colors = palette();
  function curve(title,samples,key,dashed=false) {
    const color = colors[lines.length], label = element('span',title);
    label.style.borderLeftColor=color;
    legend.append(label);
    lines.push({x:samples.map(t=>t.angle_deg),y:samples.map(t=>t[key]),color,dashed});
  }
  curve(reference?'Current NO':'NO',trace,'no_ppm_wet');
  curve('Equilibrium NO',trace,'equilibrium_no_ppm_wet',true);
  if (reference) {
    range[0] = Math.min(range[0],reference[0].angle_deg);
    range[1] = Math.max(range[1],reference.at(-1).angle_deg);
    curve('Reference NO',reference,'no_ppm_wet');
  }
  const setting = [];
  for (const [key,label,unit] of [
    ['emissions.spark_deg','Spark','°'],['emissions.equivalence_ratio','Equivalence ratio',''],
    ['emissions.egr_mass_fraction','EGR mass fraction',''],['emissions.fuel_heat_j','Mixture heat',' J'],
    ['last_cycle_fuel_heat_j','Shaft model fuel heat',' J'],
  ]) {
    const value = rows.get(JSON.stringify([name,'engine_cylinder',key]))?.value;
    if (Number.isFinite(value)) setting.push(label+' '+format(value,6)+unit);
  }
  cursor.type='range'; cursor.min='0'; cursor.max=String(trace.length-1); cursor.value=cursor.max;
  cursor.setAttribute('aria-label','Recorded crank angle for '+name);
  plot.setAttribute('aria-label','Finite-rate and equilibrium NO during expansion');
  details.append(element('summary',name+' · '+zones+'-zone NO by crank angle'),
    element('p',(fuel==='natural_gas'?'Natural gas':'Methane')+' · '+
      (source==='declared'?'declared mixture with independent heat release':'mixture inferred from shaft model fuel heat')+
      ' · mean over active burned zones, wet ppm. Ungraded, before any catalyst. Soot uncomputed.'),
    element('p',setting.join(' · ')),legend,plot,cursor,reading);
  if (catalyst) {
    const {temperature,inlet,outlet,efficiency,citation} = catalyst;
    details.append(element('strong','At the assumed exhaust opening · Pt–Rh fixed at '+format(temperature,6)+' K'),
      element('p','NOx '+format(inlet,6)+' → '+format(outlet,6)+' ppm wet · '+format(100*efficiency,4)+'% converted. '+
        'Fitted estimate. No catalyst warm-up or tailpipe measurement.'),
      element('p',citation,'small muted'));
  }
  function draw() {
    const p = trace[Number(cursor.value)];
    const {start,width} = drawPlot(plot,lines,{range,cursor:p.angle_deg,xunit:'°',yunit:'ppm',positive:true});
    plot.onclick = e=>{
      cursor.value = String(nearest(x,range[0]+(e.offsetX-start)/width*(range[1]-range[0])));
      draw();
    };
    cursor.setAttribute('aria-valuetext',format(Math.abs(p.angle_deg),6)+'° '+
      (p.angle_deg<0?'before':'after')+' top dead centre');
    reading.textContent = format(p.angle_deg,6)+'° · '+format(p.pressure_pa/1000,6)+' kPa · '+format(100*p.burned_fraction,5)
      +'% burned · NO '+format(p.no_ppm_wet,6)+' · NO₂ '+format(p.no2_ppm_wet,6)
      +' · Equilibrium NO '+format(p.equilibrium_no_ppm_wet,6)+' ppm wet. First to last zone · '+
      p.zone_temps_k.map(t=>t===0?'unburned':format(t,6)+' K').join(' · ');
    if (reference) {
      const match = reference.find(t=>t.angle_deg===p.angle_deg);
      reading.textContent += match ? '. Reference NO '+format(match.no_ppm_wet,6)+' ppm wet · Change '+
        format(p.no_ppm_wet-match.no_ppm_wet,6)+' ppm wet.' : '. No reference sample at this angle.';
    }
  }
  cursor.oninput = draw;
  const resize = new ResizeObserver(()=>{
    if (!plot.isConnected || !$('dialog').open) resize.disconnect();
    else if (plot.clientWidth) draw();
  });
  details.ontoggle = () => details.open ? resize.observe(plot) : resize.disconnect();
  return details;
}
function showFinalReadings(now, base, query = '') {
  const box = modal('Final readings'), panel = element('section');
  panel.id = 'final-readings';
  box.append(panel);
  function source(r,role,reference) {
    const file = element('button','Save '+role.toLowerCase()+' report','small-button');
    file.onclick = () => downloadSystemReport(r.text,r.title);
    const line = element('div',null,'system-file-row');
    line.append(element('strong',role+' · '+r.title+' · '+r.time+' s'),file);
    panel.append(line);
    for (const cylinder of r.cylinders) {
      const other = reference?.cylinders.find(c=>c.name===cylinder.name);
      panel.append(engineTrace(cylinder,r.rows,other?.trace));
    }
    if (r.scope) {
      const details = element('details');
      details.append(element('summary','Model limits'),element('p',r.scope));
      panel.append(details);
    }
  }
  source(now,'Current',base);
  if (base) source(base,'Reference');
  panel.append(element('p','Reported end states · imports are unverified. '+
    (base ? 'Change is current minus reference for the same element, kind and field with a known unit. Times may differ.'
      : 'Pin another system run or open two native reports together to compare.')));
  const actions = element('div',null,'system-file-row'), search = element('input'), count = element('span');
  search.type='search'; search.value = query; search.placeholder='Find an element or field'; search.setAttribute('aria-label',search.placeholder);
  actions.append(search,count);
  if (base) {
    const swap = element('button','Swap runs','small-button');
    swap.onclick = () => showFinalReadings(base,now,search.value);
    actions.append(swap);
  }
  const list = element('div'), keys = new Set([...now.rows.keys(), ...(base?.rows.keys() ?? [])]);
  panel.append(actions,list);
  const value = x => x===undefined ? 'Absent' : x===null ? 'Unavailable' : format(x,8);
  const render = () => {
    list.replaceChildren();
    // A pasted field such as emissions.no_ppm must keep its underscores.
    const words = search.value.toLowerCase().split(/\s+/);
    let n = 0;
    for (const key of keys) {
      const a = now.rows.get(key), b = base?.rows.get(key);
      const {name,kind,field,unit} = a ?? b;
      const label = (name+' '+kind+' '+field+' '+unit).toLowerCase();
      if (!words.every(w=>label.includes(w))) continue;
      if (++n > 100) continue;
      const row = element('section'), group = element('div'), values = element('div');
      group.append(element('span',name+' · '+kind),element('strong',field),element('span',unit));
      row.append(group,values);
      const add = (title,x) => {
        const cell = element('div');
        cell.append(element('span',title),element('strong',value(x)));
        if (Number.isFinite(x)) cell.title=String(x);
        values.append(cell);
      };
      add('Current',a?.value);
      if (base) {
        add('Reference',b?.value);
        if (unit!=='unspecified' && Number.isFinite(a?.value) && Number.isFinite(b?.value) && Number.isFinite(a.value-b.value))
          add('Change',a.value-b.value);
      }
      list.append(row);
    }
    count.textContent = (n>100 ? 'First 100 of ' : '')+n+(n===1?' reading':' readings');
  };
  search.oninput = render;
  render();
}
function pipeRunName(scene,file) {
  const settings=[];
  for (const side of ['left','right']) {
    const end=scene[side];
    if (end.kind==='valve') settings.push(`${side} valve ${end.closing_time_s??0} s`);
  }
  const {left,right}=scene.initial;
  if (Number.isFinite(left?.pressure_pa) && Number.isFinite(right?.pressure_pa))
    settings.push(`${left.pressure_pa/1000} / ${right.pressure_pa/1000} kPa`);
  return [...settings,file].join(' · ');
}
function pinnedFinals() {
  if (!baseline?.systemReport || JSON.parse(baseline.systemReport).schema===PIPE_WAVE) return null;
  return finalReadings(baseline.systemReport,libraryTitle(baseline));
}
function showGasProfile(r,run,base) {
  const box=modal('Final gas profile'), chart=element('div',null,'engine-trace');
  chart.id='pipe-profile';
  const plot=element('canvas'), select=element('select'), cursor=element('input'), reading=element('output');
  const fields=[['pressure_pa','Pressure','Pa'],['density_kg_m3','Density','kg/m³'],
    ['velocity_m_s','Velocity','m/s'],['temperature_k','Temperature','K']];
  select.setAttribute('aria-label','Gas quantity');
  for (const [key,label,unit] of fields) select.add(new Option(label+' ('+unit+')',key));
  const cells=r.final_profile, x=cells.map(c=>c.x_m), range=[x[0],x.at(-1)];
  const ref=base?.final_time_s===r.final_time_s ? base.final_profile : null;
  cursor.type='range'; cursor.min=0; cursor.max=x.length-1; cursor.value=Math.floor(x.length/2);
  cursor.setAttribute('aria-label','Cell along the pipe');
  const save=element('button','Download final profile · CSV','button secondary');
  save.onclick=()=>{
    const keys=['x_m',...fields.map(f=>f[0])];
    download([keys.join(','),...cells.map(c=>keys.map(key=>c[key]).join(','))].join('\n')+'\n',
      'text/csv',nameFor('profile.csv'));
  };
  chart.append(element('p',`${libraryTitle(run)} · ${x.length} cells at ${r.final_time_s} s`),
    select,plot,cursor,reading,save);
  if (ref) chart.append(element('p','Dashed line · '+libraryTitle(baseline)+'. Differences use identical cell positions.','small'));
  if (run.origin!=='Local engine' || (ref && baseline.origin!=='Local engine'))
    chart.append(element('p','Imported or restored readings are unverified.','small'));
  box.append(chart);
  function draw() {
    const [key,label,unit]=fields[select.selectedIndex], i=Number(cursor.value), colors=palette();
    const lines=[{x,y:cells.map(c=>c[key]),color:colors[0]}];
    if (ref) lines.push({x:ref.map(c=>c.x_m),y:ref.map(c=>c[key]),color:colors[1],dashed:true});
    plot.setAttribute('aria-label',label+' along the pipe');
    const {start,width}=drawPlot(plot,lines,{range,cursor:x[i],xunit:'m',yunit:unit});
    plot.onclick=e=>{cursor.value=nearest(x,range[0]+(e.offsetX-start)/width*(range[1]-range[0])); draw();};
    reading.textContent=`Cell ${i+1} · ${x[i]} m · ${label} ${cells[i][key]} ${unit}`;
    if (ref) {
      const at=ref.find(c=>c.x_m===x[i]);
      reading.textContent+=at?' · Change '+format(cells[i][key]-at[key],7)+' '+unit:' · No pinned cell at this position.';
    }
    cursor.setAttribute('aria-valuetext',reading.textContent);
  }
  cursor.oninput=select.onchange=draw;
  const resize=new ResizeObserver(draw);
  $('dialog').addEventListener('close',()=>resize.disconnect(),{once:true});
  resize.observe(plot);
}
function showPipeReadings(r,run) {
  const box=$('pipe-readings');
  box.replaceChildren();
  box.hidden=r.schema!==PIPE_WAVE;
  if (box.hidden) return;
  const kpa=p=>format(p/1000,7)+' kPa';
  box.append(element('strong',kpa(r.peak_pressure_pa)+' peak'),
    element('p',`Whole pipe at ${format(r.peak_pressure_position_m,7)} m and ${format(r.peak_pressure_time_s,6)} s. Minimum ${kpa(r.min_pressure_pa)}.`));
  if (r.pressure_limit_pa!=null) {
    const limit=kpa(r.pressure_limit_pa);
    box.append(element('p',r.within_pressure_limit?'Peak within the '+limit+' input limit.':'Peak exceeds the '+limit+' input limit.',
      r.within_pressure_limit?'':'warning'));
  }
  if (r.phase==='liquid') box.append(r.cavitation_detected
    ? element('p','Cavitation flagged. Pressure crossed the vapour threshold. This model does not resolve cavities.','warning')
    : element('p','No cavitation flagged in this run.','small'));
  let reference;
  if (baseline && baseline!==run && baseline.systemReport) {
    const base=JSON.parse(baseline.systemReport);
    if (base.schema===PIPE_WAVE && base.solver===r.solver && base.fluid_card===r.fluid_card) {
      reference=base;
      const change=r.peak_pressure_pa-base.peak_pressure_pa;
      box.append(element('p',`Peak change ${change>0?'+':''}${kpa(change)} from ${kpa(base.peak_pressure_pa)} pinned${baseline.origin==='Local engine'?'':' (unverified)'}.`));
    }
  }
  if (r.phase==='gas') {
    const profile=element('button','Final gas profile','button secondary');
    profile.id='show-pipe-profile';
    profile.onclick=()=>showGasProfile(r,run,reference);
    box.append(profile);
  }
  const details=element('details',null,'model-details');
  details.append(element('summary','Wave speed, probes and mass balance'),
    element('p',`${r.fluid_card} · ${r.solver} · ${format(r.wave_speed_m_s,7)} m/s`),
    element('p',`Mass residual ${format(r.mass_balance.residual_kg,5)} kg.`));
  if (Number.isFinite(r.joukowsky_reference_pa))
    details.append(element('p','Joukowsky pressure rise '+kpa(r.joukowsky_reference_pa)+'.'));
  for (const [i,p] of r.probes.entries())
    details.append(element('p',`Probe ${i+1} · requested ${p.requested_x_m} m · recorded ${p.actual_x_m} m`));
  details.append(element('p','The maximum covers every computed step and position. The chart shows only recorded probe samples. These estimates do not establish a safe operating limit.'));
  box.append(details);
}
function showSystemReport(run) {
  const report = readSystemReport(run.systemReport);
  const {steps, totals, samples, elements} = report;
  showPipeReadings(report,run);
  $('system-finals').hidden = !Array.isArray(elements) || !elements.some(e=>e?.state && Object.keys(e.state).length);
  const native = run.origin === 'Local engine';
  $('system-origin').textContent = run.origin + ' · system' + (native ? '' : ' · unverified');
  $('system-title').textContent = libraryTitle(run);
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
  const audible = s?.traces.series.flatMap((channel, i) => audioRate(s, channel) ? [i] : []) ?? [];
  const rate = audible.length && audioRate(s, s.traces.series[audible[0]]);
  const compare = $('listen-compare');
  compare.parentElement.hidden = audible.length < 3;
  compare.replaceChildren(...audible.slice(1).map(i => new Option(s.traces.series[i].label, String(i))));
  const listenButton = (id, i, fallback) => {
    const button = $(id);
    button.disabled = i == null;
    button.value = i ?? '';
    button.textContent = '▷ ' + (i == null ? fallback : s.traces.series[i].label).replace(/ pressure$/i, '');
  };
  listenButton('listen-cold', audible[0], 'Cold');
  listenButton('listen-hot', audible[1], 'Heated');
  compare.onchange = () => {stopAudio(); listenButton('listen-hot', Number(compare.value), 'Heated');};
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
      if (xIndex === currentIndex) xIndex = -1;
      group = keyFor(channel); hidden.delete(currentIndex); tabs(); cursorTo(t);
      $('trace').focus();
    });
    box.append(jump);
  }
}

function tabs() {
  const box = $('plot-tabs'); box.replaceChildren(); if (!current) return;
  const {series} = current.snapshot.traces;
  const groups = new Map(series.filter((_,i) => i !== xIndex).map(s => [keyFor(s), s.unit === 'unspecified' ? s.label + ' · unspecified units' : s.unit]));
  if (!groups.has(group)) group = groups.keys().next().value;
  for (const [key, label] of groups) {
    const b = element('button', label, key === group ? 'selected' : ''); b.setAttribute('aria-pressed', String(key === group));
    b.addEventListener('click', () => {group = key; tabs(); scheduleCharts();}); box.append(b);
  }
  if (series.length < 2) return;
  const axis = element('label', 'X axis'), select = element('select');
  select.id = 'plot-x'; select.add(new Option('Time', '-1'));
  series.forEach(({label,unit},i) => select.add(new Option(`${label} (${unit})`, String(i))));
  select.value = String(xIndex);
  select.addEventListener('change', () => {
    xIndex = Number(select.value); tabs(); $('plot-x').focus(); scheduleCharts();
  });
  axis.append(select); box.append(axis);
  const x = series[xIndex];
  $('trace').setAttribute('aria-label', x
    ? `Signal against ${x.label} (${x.unit}). Tap a point or use arrows to step in time. Home and End select the first and last samples.` : timeChartLabel);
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
function chartReading({values, unit, fieldPressure}, index) {
  return `${format(values[index], fieldPressure || unit === 'm^3' ? 9 : unit === 'K' ? 7 : 5)} ${unit}`;
}
function charts() {
  if (analysisWorkspace.active) {analysisWorkspace.invalidate(); return;}
  if (meshWorkspace.active) {meshWorkspace.drawProbe(); return;}
  const s = current?.snapshot, colors = palette(), box = $('channels'); box.replaceChildren();
  if (!s) {plotLayout = null; drawPlot($('trace'), []); drawPlot($('spectrum'), [], {xunit:'Hz', positive:true}); return;}
  cursorIndex = Math.min(cursorIndex, s.traces.time_s.length - 1);
  const t = s.traces.time_s, zoom = Number($('zoom').value), span = (t.at(-1) - t[0]) / zoom, at = t[cursorIndex];
  refreshSourceTime();
  const begin = Math.max(t[0], Math.min(at - span / 2, t.at(-1) - span));
  const range = zoom === 1 ? [t[0],t.at(-1)] : [begin, Math.max(at,begin + span)];
  const x = s.traces.series[xIndex];
  if (x) box.append(element('span', `X · ${x.label}  ${chartReading(x,cursorIndex)}`, 'plot-coordinate'));
  const lines = [], frequencyLines = [];
  let yunit = '';
  s.traces.series.forEach((channel, i) => {
    if (i === xIndex || keyFor(channel) !== group) return;
    yunit = channel.unit;
    const b = element('button'); b.setAttribute('aria-pressed', String(!hidden.has(i)));
    const dot = element('i', null, 'dot channel-' + i % 6);
    b.append(dot, document.createTextNode(channel.label + ' '), element('output', chartReading(channel,cursorIndex)));
    b.addEventListener('click', () => {if (hidden.has(i)) hidden.delete(i); else hidden.add(i); scheduleCharts();}); box.append(b);
    if (hidden.has(i)) return;
    lines.push({x: t, y: channel.values, pair:x?.values, color: colors[i % colors.length]});
    const sp = spectra(s)[i]; if (sp) frequencyLines.push({...sp, color: colors[i % colors.length]});
  });
  if (baseline?.snapshot.traces && baseline !== current) {
    const bs = baseline.snapshot;
    const pairs = matchChannels(s.traces.series, bs.traces.series);
    const baseX = bs.traces.series[pairs.find(p => p.currentIndex === xIndex)?.baselineIndex];
    const matches = pairs.filter(({currentIndex:i}) => i !== xIndex && keyFor(s.traces.series[i]) === group && !hidden.has(i));
    if (x && !baseX) box.append(element('span', 'No matching baseline X channel. Only the current run is plotted here.', 'small muted'));
    for (const {currentIndex, baselineIndex} of matches) {
      const ch = bs.traces.series[baselineIndex], color = colors[currentIndex % colors.length];
      const sp = spectra(bs)[baselineIndex]; if (sp) frequencyLines.push({...sp, color, dashed:true});
      if (x && !baseX) continue;
      lines.push({x:bs.traces.time_s, y:ch.values, pair:baseX?.values, color, dashed:true});
      const covered = at >= bs.traces.time_s[0] && at <= bs.traces.time_s.at(-1);
      const index = nearest(bs.traces.time_s, at);
      const coordinate = baseX ? `X ${chartReading(baseX,index)} · ` : '';
      box.append(element('span', `┄ Baseline: ${ch.label} · ${covered ? `${coordinate}${chartReading(ch,index)} at ${format(bs.traces.time_s[index], 6)} s` : 'outside recorded time range'}`, 'small muted'));
    }
    if ((!x || baseX) && !matches.length && lines.length)
      box.append(element('span', 'No unique baseline channel has the same name and declared unit.', 'small muted'));
  }
  plotLayout = drawPlot($('trace'), lines, {range, cursor:at, xunit:x?.unit ?? (t.at(-1) < 1 ? 'ms' : 's'), yunit});
  if (x && !lines.length) plotLayout = null;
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
function showDesignRanking(box, r, loads) {
  const rows = r.doe_ranking;
  if (!rows?.length) return;
  const headings = loads ? ['#', 'Spring (N/m)', 'Gap (mm)', 'Load · speed']
    : ['#', 'Inputs (SI)', 'Result (' + r.best_design.objective_unit + ')', 'Case · limits'];
  const table = element('table', null, 'evidence-table');
  table.classList.add('design-ranking');
  const head = element('tr');
  for (const label of headings) head.append(element('th', label));
  table.append(head);
  for (const p of rows.slice(0, 100)) {
    const row = element('tr');
    const inputs = p.x.map(x => format(x, 7)).concat(p.discrete.map(i => 'card index ' + i));
    const result = loads ? format(Math.abs(p.raw_objective_qoi - r.objective_target) * 1000, 6)
      : format(p.raw_objective_qoi, 7);
    const name = loads ? loads[p.worst_scenario] + ' N' : p.worst_scenario;
    const status = !r.constraints.length ? 'No limit' : p.feasible ? 'Within' : 'Outside';
    row.append(element('td', String(p.rank)), element('td', inputs.join(', ')), element('td', result),
      element('td', [name, status].filter(Boolean).join(' · ')));
    table.append(row);
  }
  box.append(element('h3', 'Sampled designs'), table);
  if (rows.length > 100) box.append(element('p', 'Showing the first 100 of ' + rows.length + '. The receipt contains every rank.'));
  if (r.variables.length + r.card_variables.length > 1)
    box.append(element('p', 'Input order · ' + [...r.variables, ...r.card_variables].map(v => v.name).join(', ')));
  if (r.best_design.scenario_results) box.append(element('p', loads
    ? 'Gap is the larger distance from the position target. The load shown exceeded the speed limit or, when both passed, had the larger gap.'
    : 'The result uses the worst objective. A limit violation can make another case binding.', 'small muted'));
}
function showCoolingChanges(text, r, advice) {
  const box = modal('What would change the answer?'), missing = r.unmeasured_terms;
  const num = x => Number(x.toPrecision(8));
  const room = p => num(p.room)+' K remaining';
  const save = element('button','Original receipt','small-button');
  save.onclick = () => download(text,'application/json',r.run+'.changes.json');
  box.append(element('strong','Unverified import · Estimated'),
    element('h3',missing.length ? 'Decision open · unmeasured '+missing.join(', ') : 'Reported answer · '+r.answer),
    element('p',(missing.length ? 'Measured terms only · '+r.answer+' · ' : '')+room(r)+
      ' after required margins and measured uncertainty. Negative means a shortfall.'),
    element('code',r.run),save);
  if (typeof advice === 'string' && advice) box.append(element('p',advice));
  box.append(element('h3','One input at a time · '+r.solves+' solves'),
    element('p','Values keep the signs and units of the project. Expand a tested point for its run ID.'+
      (missing.length ? ' Every answer below covers measured terms only.' : '')));
  function tested(parent,p,value) {
    const row = element('details');
    row.append(element('summary','Tested '+value+' · '+p.answer+' · '+room(p)),element('code',p.run));
    parent.append(row);
  }
  for (const t of r.inputs) {
    const item = element('section'), value = x => x+' '+t.unit;
    item.style.overflowWrap = 'anywhere';
    item.append(element('h3',t.input+' · '+value(t.declared)));
    if (t.input.startsWith('heat-flux:')) item.append(element('p','Negative outward flux heats the surface.'));
    if (t.finding === 'no-effect') {
      item.append(element('p','No effect detected between '+value(t.tested[0])+' and '+value(t.tested[1])+'.'));
    } else if (t.finding === 'holds') {
      item.append(element('p','No reversal found in the tested range.'+(t.breaks ? ' Another requirement failed · '+t.breaks : '')));
      tested(item,t.last,value(t.last.value));
    } else {
      item.append(element('p',t.finding === 'limit' ? 'Estimated crossing near '+value(num(t.limit))
        : 'Only a straight-line estimate · '+value(num(t.straight_line_estimate))+'. The crossing remains unresolved.'));
      for (const p of [t.same,t.changed]) tested(item,p,value(p.value));
    }
    if (t.refused) item.append(element('p','Could not solve at '+value(t.refused.value)+'. '+t.refused.why));
    box.append(item);
  }
  if (r.zero_inputs.length) box.append(element('p','Zero inputs skipped · '+r.zero_inputs.join(', ')+'. Supply a range using --free.'));
  if (r.pair) {
    const p = r.pair;
    box.append(element('h3','Two inputs together'));
    if (p.finding === 'holds') box.append(element('p',p.inputs.map(i=>i.input).join(' + ')+' · no passing pair found · '+room(p)));
    else {
      box.append(element('p','Suggested pair · '+p.inputs.map(i=>i.input+' '+i.limit+' '+i.unit).join(' + ')));
      for (const q of [p.same,p.changed]) tested(box,q,num(q.share_of_range*100)+'% of the joint step');
    }
  }
  box.append(element('p','To estimate how often a design passes, run a joint uncertainty study over the declared ranges.'));
}
function showDesignStudy(text, r) {
  const box = element('div'), best = r.best_design;
  box.style.overflowWrap = 'anywhere';
  modal('Saved design study').append(box);
  const value = x => Number(x.toPrecision(10)).toString();
  const unit = best.objective_unit;
  const target = r.objective_sense === 'target' ? 'Target ' + value(r.objective_target) + '\u00a0' + unit
    : r.objective_sense === 'minimize' ? 'Minimize' : 'Maximize';
  const save = element('button', 'Original receipt', 'small-button');
  save.onclick = () => download(text, 'application/json', 'design-receipt.json');
  box.append(element('strong', 'Unverified import · Estimated'), element('h3', r.name),
    element('p', r.analysis + ' · ' + r.solver_used + ' · ' + r.evaluations_used + ' evaluations · ' + r.stop_reason),
    element('strong', 'Selected result ' + value(best.raw_objective_qoi) + '\u00a0' + unit + ' · ' + target));
  if (r.constraints.length)
    box.append(element('p', best.feasible ? 'Within the stated nominal limits.' : 'Outside the stated nominal limits.'));
  const guard = r.goodhart_guard;
  if (typeof guard?.status === 'string' && guard.status.length <= 64)
    box.append(element('p', 'Native optimum checks · ' + guard.status
      + (guard.escalation_required ? ' · Further evaluation required.' : '')));
  box.append(save, element('h3', 'Selected inputs'));
  // The native receipt supplies dimensions, not the original display units.
  const units = new Map([
    ['[L=1, M=0, T=0, Theta=0, I=0, N=0]', 'm'], ['[L=1, M=1, T=-2, Theta=0, I=0, N=0]', 'N'],
    ['[L=0, M=1, T=-2, Theta=0, I=0, N=0]', 'N/m'], ['[L=0, M=0, T=0, Theta=1, I=0, N=0]', 'K'],
  ]);
  for (const v of r.variables) {
    const u = units.get(v.si_dimensions) ?? 'SI ' + v.si_dimensions;
    box.append(element('p', v.name + ' · ' + v.owner + ' / ' + v.field),
      element('code', value(v.selected) + ' ' + u + ' · range ' + value(v.lower) + ' to ' + value(v.upper) + ' ' + u));
  }
  for (const v of r.card_variables)
    box.append(element('p', v.name + ' · material card on ' + v.part), element('code', v.card_hash));
  if (best.scenario_results) {
    const table = element('table', null, 'evidence-table'), head = element('tr');
    for (const h of ['Scenario', 'Result (' + unit + ')', 'Limits']) head.append(element('th', h));
    table.append(head);
    for (const c of best.scenario_results) {
      const row = element('tr'), result = element('td', value(c.raw_objective_qoi));
      result.style.whiteSpace = 'nowrap';
      row.append(element('td', c.name + (c.name === best.worst_scenario ? ' · binding' : '')),
        result, element('td', !r.constraints.length ? 'None' : c.feasible ? 'Within' : 'Outside'));
      table.append(row);
    }
    box.append(element('h3', 'Operating scenarios'), table,
      element('p', 'The solver checks only the declared cases. The largest limit violation takes precedence over the worst objective when choosing the binding case.'));
  }
  showDesignRanking(box, r);
  if (r.constraints.length) box.append(element('h3', 'Limits at the selected design'));
  for (const c of r.constraints) {
    const limit = (c.relation === 'at-most' ? ' ≤ ' : ' ≥ ') + value(c.limit) + ' ' + c.unit;
    box.append(element('p', c.name + ' · ' + c.probe + ' (' + c.stat + ')' + limit),
      element('strong', value(c.value) + ' ' + c.unit + (c.nominal_compliant ? ' · Within' : ' · Outside')
        + ' nominal limit · Robustness ' + c.robust_status));
  }
  box.append(element('p', 'Read-only estimates from the saved receipt. No model was run or independently checked.'));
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
const fanInputs={heatW:'network-power',inletK:'network-inlet',speedRatio:'network-speed',limitK:'network-limit'};
const fanRanges={inletHalfK:'network-inlet-range',powerPct:'network-power-range',requiredPct:'network-required'};
function showFanStudy(bundle,study,local) {
  const {scene,controls,current,checked,lower,missed,history,sampling}=study;
  const {heatW,inletK,limitK}=controls, name=missed?'Upper end':lower?'Checked':'Minimum';
  const margin=t=>limitK-t.temperature_k;
  const open=()=>{
    const box=modal('Chip hotspot · fan speed');
    const heading=element('h3',missed?'Both endpoints exceed the limit':
      format(checked.speed_ratio,8)+'× meets the nominal limit'+(lower?'':' at the lowest allowed speed'));
    heading.id='network-result';
    const delta=(checked.airPower/current.airPower-1)*100;
    const change=Math.abs(delta)<1e-9?'Air power is unchanged.':
      format(Math.abs(delta),4)+'% '+(delta<0?'less':'more')+' air power than at the current setting.';
    box.append(element('strong',(local?'Local CLI · nominal estimate':'Unverified import')+' · '+heatW+' W chip · '+inletK+' K inlet · '+limitK+' K limit'),
      heading,element('p',missed?'The search found no passing bracket. Interior speeds remain unresolved. Try a lower chip load or cooler inlet air.':
        change+' '+(lower?'Forward solves checked each side.':'The minimum passed on the first trial and again in a forward solve.')+
        ' The '+format(margin(checked),4)+' K margin excludes model and hardware uncertainty.'));
    const table=element('table',null,'evidence-table network-table');
    const points=lower?[current,lower,checked]:[current,checked];
    const row=(title,values,head=false)=>{
      const line=element('tr');
      line.append(element('th',title),...values.map(v=>element(head?'th':'td',v)));
      table.append(line);
    };
    row('Setting',lower?['Current',missed?'Lower end':'Over limit',name]:['Current',name],true);
    for (const [title,measure] of [
      ['Speed ×',t=>format(t.speed_ratio,9)],['Peak K',t=>format(t.temperature_k,10)],
      ['Margin K',t=>format(margin(t),5)],['Flow L/s',t=>format(t.flow_m3_s*1000,5)],
      ['Pressure Pa',t=>format(t.pressure,5)],['Air W',t=>format(t.airPower,6)],
    ]) row(title,points.map(measure));
    const actions=element('div',null,'fin-actions');
    const action=(label,id,click,group=actions)=>{
      const b=element('button',label,'small-button'); b.id=id; b.onclick=click; group.append(b);
    };
    const edit=speed=>{
      $('dialog').close(); $('cooling-case').value='fan-network';
      for (const [key,id] of Object.entries(fanInputs)) $(id).value=controls[key];
      $('network-test').value=controls.variation?.samples||0;
      if (controls.variation) for (const [key,id] of Object.entries(fanRanges)) $(id).value=controls.variation[key];
      $('network-speed').value=speed;
      syncRunControls(); $('network-power').focus();
      notify('Inputs copied to the tracked chip example. Run again to evaluate your changes.');
    };
    if (sampling?.report.selected_multiplier!=null)
      action('Use sampled choice','network-use-sampled',()=>edit(sampling.report.selected_multiplier));
    if (!missed) action(sampling?'Use nominal speed':'Use checked speed','network-use',()=>edit(checked.speed_ratio));
    action('Edit inputs','network-edit',()=>edit(current.speed_ratio));
    action('Save comparison','network-save',()=>download(JSON.stringify(bundle),'application/json','fan-comparison.json'));
    const graph=element('canvas',null,'network-plot');
    graph.setAttribute('role','img');
    graph.setAttribute('aria-label','Hotspot at each tested speed. The current setting is outlined. Exact search points are in the CSV.');
    box.append(table,element('p','Margin is limit minus peak at a mesh vertex. Air power is pressure rise times flow. Electrical input is unknown.','small'));
    if (sampling) {
      const r=sampling.report, v=controls.variation;
      const summary=element('h3',r.status==='selected'?format(r.selected_multiplier,8)+'× is the slowest tested speed to meet the pass target':
        r.status==='no-qualified-candidate'?'All tested speeds fall below the pass target':
        r.qualified_multiplier!=null?format(r.qualified_multiplier,8)+'× qualifies, but a slower speed is undecided':
        'Sampling ended without a decision');
      summary.id='network-sampling-result';
      const results=element('table',null,'evidence-table network-table');
      const labels={'meets-probability-target':'Meets','below-probability-target':'Below',indeterminate:'Undecided','not-evaluated':'Untried'};
      const header=element('tr');
      header.append(...['Speed ×','Passed','Bounds (%)','Outcome'].map(t=>element('th',t)));
      results.append(header);
      for (const c of r.candidates) {
        const tr=element('tr'), n=c.samples_evaluated;
        tr.append(element('th',format(c.multiplier,7)),
          element('td',n?Math.round(c.empirical_probability_of_compliance*n)+'/'+n:'—'),
          element('td',n?c.probability_confidence_sequence.map(x=>format(100*x,5)).join('–'):'—'),
          element('td',labels[c.decision]));
        results.append(tr);
      }
      box.append(summary,element('p',v.requiredPct+'% of draws must stay at or below '+limitK+' K. Inlet ±'+v.inletHalfK+
        ' K and power ±'+v.powerPct+'% vary independently and uniformly.'),results,
        element('p',(r.termination==='wall-time-budget'?'Time limit reached. ':r.termination==='sample-budget'?'Sample limit reached. ':'')+
          '95% simultaneous bounds for these speeds in this run. Each speed uses the same sequence of draws, seed '+r.seed+
          ', up to '+v.samples+' each. These bounds cover sampling uncertainty in the model only.','small'));
    }
    box.append(actions,element('h3',missed?'Replayed endpoints':history.length+' search '+(history.length===1?'point':'points')),
      graph,element('p','Squares show evaluated speeds. The outline marks your current setting. The dashed line marks the limit.','small'));
    const files=element('div',null,'fin-actions'), pick=element('select');
    pick.id='network-file'; pick.setAttribute('aria-label','CLI file to save');
    for (const [key,label] of [['checked',name],['current','Current'],['lower',missed?'Lower end':'Over limit'],['report','Search']]) {
      if (bundle[key]) {
        pick.add(new Option(label+' · input',key));
        pick.add(new Option(label+' · '+(missed&&key==='report'?'diagnostic':'result'),key+'-result'));
      }
    }
    if (sampling) for (const [key,title] of [['base','Sampling · 1× base'],['ranges','Sampling · ranges'],['sampling','Sampling · results']])
      pick.add(new Option(title,key));
    files.append(pick);
    action('Save JSON','network-json',()=>{
      const [key,result]=pick.value.split('-'), model={current,checked,lower}[key];
      const input=model?fixedFan(scene,model.speed_ratio):{base:sampling?.base,ranges:sampling?.plan}[key];
      const data=result||key==='sampling'?bundle[key]:input?JSON.stringify(input,null,2)+'\n':bundle.source;
      download(data,'application/json','fan-'+(key==='report'?'search':key)+(result?'.report':'')+'.json');
    },files);
    action(missed?'Endpoint CSV':'Trial CSV','network-csv',()=>download(fanCSV(study),'text/csv','fan-speeds.csv'),files);
    box.append(files,element('p','This illustrative fan drives two cooled surfaces with a bypass. Air properties stay fixed. The search gives a local result. It cannot certify a global minimum or hardware performance. Save the comparison to reopen all points with Import.','small'));
    if (sampling) {
      const command=element('code','frankensim --json '+sampling.args.join(' '));
      command.style.overflowWrap='anywhere';
      box.append(element('p','Replay with the 1× base and ranges files','small'),command);
    }
    const [cold,hot]=palette();
    const dots=(points,dashed=false)=>({x:points.map(t=>t.speed_ratio),pair:points.map(t=>t.speed_ratio),
      y:points.map(t=>t.temperature_k),scatter:true,dashed,color:cold});
    const draw=()=>drawPlot(graph,[{x:[.5,2],pair:[.5,2],y:[limitK,limitK],color:hot,dashed:true},
      dots(history),dots([current],true)],{range:[.5,2],xunit:'× base',yunit:'K'});
    const resize=new ResizeObserver(draw);
    resize.observe(graph);
    $('dialog').addEventListener('close',()=>resize.disconnect(),{once:true});
    $('dialog').scrollTop=0;
  };
  $('cooling-last-network').hidden=false;
  $('cooling-last-network').onclick=open;
  open();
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
  if (input.id==='fan-network') {
    for (const [key,id] of Object.entries(fanInputs)) {
      if (!$(id).reportValidity()) return;
      input[key]=$(id).valueAsNumber;
    }
    const samples=Number($('network-test').value);
    if (samples) {
      input.variation={samples};
      for (const [key,id] of Object.entries(fanRanges)) {
        if (!$(id).reportValidity()) return;
        input.variation[key]=$(id).valueAsNumber;
      }
    }
  }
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
    if (cooling && input.id==='fan-network') {
      showFanStudy(data,readFanStudy(data,input),true);
      return;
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
  systemDraft.recording = null;
  try {
    const {scene, summary, recording, packs, startup} = readSystemScene(systemDraft.text, {draft:true});
    systemDraft.startup = startup;
    if (scene.schema===PIPE_WAVE) {
      const tip=[scene.left,scene.right].some(e=>e.kind==='valve')
        ? 'Pin a run, then change the valve closing time. Compare peak pressure and check for cavitation.'
        : 'Probe positions use the nearest grid points. Pin a run to compare pressure histories.';
      systemDraft.notice=`${summary.cells} cells · ${summary.stations.length} pressure probes · ${summary.duration_s} s. ${tip}`;
      systemDraft.error=false; return true;
    }
    if (scene.schema === LAYERS) {
      systemDraft.notice = `DC heating · ${summary.parts} parts. Use Physical input to change current, solder or board. PC1 and PC2 assume a 283.15–303.15 K range.`;
      systemDraft.error = false; return true;
    }
    if (scene.schema === SECTION) {
      systemDraft.notice = `Steady section · ${summary.regions} regions · ${summary.probes} probes · up to ${format(1000*summary.spacing_m,6)} mm spacing. The local time limit is 60 s.`;
      systemDraft.error = false; return true;
    }
    const bundled = packs.length ? ` Bundled inputs: ${packs.map(p=>p.split('/').at(-1)).join(', ')}.` : '';
    if (recording) {
      systemDraft.recording = recording;
      systemDraft.notice = (startup
        ? 'The full drive exceeds the local step limit. Try the first 100 ms at the original step and recording interval, or save the full draft for the CLI.'
        : `This scene has no recording interval. Use its step of ${summary.step_s} s or enter a different interval in the JSON.`) + bundled;
      systemDraft.error = false;
      return false;
    }
    const count = (n,label)=>n+' '+label+(n===1?'':'s');
    systemDraft.notice = `${count(summary.elements,'element')} · ${count(summary.connections,'connection')} · duration ${summary.duration_s} s · step ${summary.step_s} s · sample interval ${summary.sample_every_s} s.` + bundled;
    systemDraft.error = false; return true;
  } catch (error) {
    systemDraft.notice = error.message; systemDraft.error = true; return false;
  }
}
// Keep edits to each example separate from the file editor and the completed run.
function switchSystemDraft(id, name, text) {
  sceneDrafts.set(systemDraft.id, {name:systemDraft.name, text:systemDraft.text});
  Object.assign(systemDraft, {id,name,text,notice:'',error:false,recording:null});
  if (text.trim()) describeSystemDraft();
}
async function openSystemExample(id) {
  if (job || importing || systemLoading || id === systemDraft.id) return;
  systemLoading = true; syncRunControls();
  try {
    const saved = sceneDrafts.get(id);
    if (saved) return switchSystemDraft(id, saved.name, saved.text);
    const response = await fetch('/api/system/examples/' + id);
    const {source,error,plan} = await response.json();
    if (!response.ok) throw new Error(error || 'Could not open this scene.');
    readSystemScene(source, {draft:true});
    if (id==='layered_wall') wallPlan = plan;
    switchSystemDraft(id, id + '.json', source);
  } catch (error) {
    systemDraft.notice = error.message; systemDraft.error = true; notify(error.message, true);
  } finally {systemLoading = false; syncRunControls();}
}
function valveComparison() {
  const box=element('details',null,'system-completed'), values=element('input'), rows=element('div');
  box.id='valve-comparison';
  const run=element('button','Compare closing times','button secondary');
  run.id='compare-valves';
  values.id='valve-times'; values.placeholder='0.5, 1, 1.5, 2';
  const label=element('label','Other closing times in seconds'); label.htmlFor=values.id;
  box.append(element('summary','Compare valve closing times'),label,values,
    element('p','Enter one to five times separated by commas. The comparison includes the current draft. Each trial uses the same observation window.','small'),
    run,rows);
  run.onclick=()=>runSystemScene('valves');
  box.refresh=(field,blocked)=>{
    box.hidden=!field;
    values.disabled=blocked;
    run.disabled=blocked || !engine.system_ready;
    const saved=systemDraft.valves;
    rows.hidden=!saved || saved.source!==systemDraft.text;
    if (!rows.hidden && rows.saved!==saved) {
      rows.saved=saved;
      values.value=saved.input;
      const limit=saved.cases[0].pressure_limit_pa;
      rows.replaceChildren(element('p',(limit==null?'No pressure limit supplied.':'Peak limit '+limit/1000+' kPa.')+
        ' Select a closing time to plot its recorded pressures.'));
      for (const trial of saved.cases) {
        const {peak_pressure_pa:peak,min_pressure_pa:low,within_pressure_limit:within,cavitation_detected:cav}=trial;
        const button=element('button',null,'button secondary valve-result');
        button.append(element('strong',trial.seconds+' s'),
          element('span',`Peak ${format(peak/1000,8)} kPa · min ${format(low/1000,8)} kPa`));
        const flags=element('span',within==null?'No limit':within?'Within limit':'Over limit',within===false?'warning':'');
        if (cav!=null) flags.append(element('span',cav?' · Cavitation flagged':' · No cavitation flag',cav?'warning':''));
        button.append(flags);
        button.onclick=()=>{systemDraft.completed=trial; selectSystemChannels();};
        rows.append(button);
      }
      const csv=element('button','Download comparison · CSV','text-button');
      csv.id='valve-csv';
      csv.onclick=()=>{
        const keys=['peak_pressure_pa','peak_pressure_time_s','peak_pressure_position_m','min_pressure_pa',
          'pressure_limit_pa','within_pressure_limit','cavitation_detected'];
        const lines=[['closing_time_s',...keys],...saved.cases.map(t=>[t.seconds,...keys.map(key=>t[key])])];
        download(lines.map(row=>row.join(',')).join('\n')+'\n','text/csv','valve-pressures.csv');
      };
      rows.append(csv,element('p','Only the listed times were tested. No safety assessment.','small'));
    }
    for (const b of rows.querySelectorAll('button')) b.disabled=blocked;
  };
  return box;
}
function refreshSystemDialog() {
  const editor = $('system-scene-text'); if (!editor) return;
  const blocked = !!job || importing || systemLoading, completed = systemDraft.completed;
  if (editor.value !== systemDraft.text) editor.value = systemDraft.text;
  editor.disabled = blocked;
  $('system-inputs').refresh(systemDraft.text, blocked);
  $('valve-comparison').refresh($('system-inputs').valve,blocked);
  $('system-quick-mesh').hidden = systemDraft.id !== 'thermal_bridge' || $('system-inputs').hidden;
  $('system-quick-mesh').disabled = blocked;
  $('system-scene-name').textContent = systemDraft.name;
  $('system-example').disabled = blocked;
  $('system-example').value = systemDraft.id;
  $('pan-note').hidden = !['refrigerated_pan','freezer_pan'].includes(systemDraft.id);
  $('trace-note').hidden = systemDraft.id!=='copper_trace';
  $('combustion-note').hidden = !systemDraft.id.startsWith('engine_methane_');
  $('system-save-draft').disabled = blocked || !systemDraft.text.trim();
  $('system-file-button').disabled = blocked; $('system-file-input').disabled = blocked;
  $('system-record').hidden = !systemDraft.recording;
  $('system-record').textContent = systemDraft.startup ? 'Use first 100 ms' : 'Use step as recording interval';
  $('system-record').disabled = blocked;
  $('system-run').disabled = blocked || !engine.system_ready || !systemDraft.text.trim() || !!systemDraft.recording;
  const wall = $('wall-study');
  wall.hidden = systemDraft.id!=='layered_wall' || !wallPlan;
  if (!wall.hidden) {
    if (wall.plan!==wallPlan || wall.result!==wallResult) showWallStudy(wall);
    wall.refresh();
  }
  $('system-cancel').hidden = !job;
  $('system-engine-state').textContent = job ? 'An experiment is running. You can close this dialog and return while it completes.'
    : engine.system_ready ? 'Local system engine ready.' : 'Build the system engine to run scenes. You can prepare a draft now.';
  $('system-setup').hidden = !!engine.system_ready;
  $('system-notice').textContent = systemDraft.notice || 'Choose an example, open a file or paste scene JSON.';
  $('system-notice').classList.toggle('error-text', systemDraft.error);
  $('system-completed').hidden = !completed;
  $('system-completed-name').textContent = completed ? `${completed.name} · ${completed.scene === systemDraft.text ? 'matches the current draft' : 'current draft differs from this result'}` : '';
  $('system-select-channels').disabled = blocked || !completed;
  const panel = $('section-result');
  const steady = completed?.section || completed?.board;
  $('system-select-channels').hidden = $('system-channel-hint').hidden = !!steady;
  panel.hidden = !steady;
  if (completed?.section && panel.result !== completed) showSectionResult(panel,completed);
  if (completed?.board && panel.result !== completed) showBoardResult(panel,completed);
  $('system-export-report').disabled = !completed;
}
function showBoardResult(panel,run) {
  const r = run.board;
  panel.result = run;
  const save = element('button','Save solved scene','text-button');
  save.onclick = () => download(run.scene,'application/json','circuit_board.json');
  panel.replaceChildren(element('strong',`${format(r.trace_temperature_k,7)} K at the trace`,'section-peak'),
    element('p',`${r.current_a} A · ${format(r.voltage_v,6)} V · ${format(r.resistance_ohm*1000,6)} mΩ`),
    element('p',`${format(r.joule_power_w,7)} W dissipated · ${format(r.sink_heat_w,7)} W to the ${r.sink_temperature_k} K sink`));
  const describe = entry => {
    const {board,scene} = entry;
    const names = systemInputs(scene).filter(f=>f.choices).map(f=>f.choices.find(c=>c[0]===f.token)?.[1]);
    return [...names,board.current_a+' A',board.sink_temperature_k+' K sink',
      format(board.footprint_area_m2*1e6,6)+' mm²'].filter(Boolean).join(' · ');
  };
  const pin = element('button',pinnedBoard===run ? 'Unpin board' : pinnedBoard ? 'Replace pinned board' : 'Pin board','button secondary');
  pin.id = 'board-pin';
  pin.onclick = () => {
    pinnedBoard = pinnedBoard===run ? null : run;
    showBoardResult(panel,run);
    $('board-pin').focus({preventScroll:true});
  };
  panel.append(element('p',describe(run),'small'),pin);
  if (pinnedBoard && pinnedBoard!==run) {
    const other = pinnedBoard.board;
    const change = n=>(n>0?'+':'')+format(n,6);
    const delta = element('p',`Trace ${change(r.trace_temperature_k-other.trace_temperature_k)} K · heat ${change((r.joule_power_w-other.joule_power_w)*1000)} mW relative to the pinned board.`);
    delta.id = 'board-change';
    panel.append(delta,element('p','Pinned · '+describe(pinnedBoard),'small'));
  }
  for (const segment of r.segments) if (Number.isFinite(segment.solidus_margin_k)) {
    panel.append(element('p',`Trace temperature is ${format(segment.solidus_margin_k,6)} K below the solidus of ${segment.name}. The model does not establish a safe current rating.`));
  }
  function table(headings, rows) {
    const t = element('table',null,'evidence-table'), head = t.createTHead().insertRow();
    head.append(...headings.map(label=>element('th',label)));
    const body = t.createTBody();
    for (const [part,...values] of rows) {
      const tr = body.insertRow();
      tr.insertCell().textContent = part.name.replaceAll('_',' ') + (part.temperature==='local' ? '' : ' (fixed)');
      for (const value of values) tr.insertCell().textContent = format(value,6);
    }
    panel.append(t);
  }
  table(['In series','mΩ','mW'], r.segments.map(s=>[s,s.resistance_ohm*1000,s.power_w*1000]));
  table(['To sink','mm','Hot (K)','Cold (K)','Drop (K)'],
    r.layers.map(l=>[l,l.thickness_m*1000,l.hot_face_k,l.cold_face_k,l.hot_face_k-l.cold_face_k]));
  panel.append(element('p',r.limits,'small'),save);
}
// The native section result has point readings and line integrals. Draw only
// the authored regions, with the selected probe or segment above them.
function showSectionResult(panel,run) {
  const scene = JSON.parse(run.scene), result = run.section;
  const layout = s => JSON.stringify([s.regions,s.probes,Object.keys(s.materials),
    Object.entries(s.segments).map(([name,e])=>[name,e.kind,e.from_m,e.to_m])]);
  const pin = pinnedSection && layout(scene)===layout(JSON.parse(pinnedSection.scene)) ? pinnedSection : null;
  const compare = pin && pin !== run, controls = element('div',null,'system-file-row');
  panel.result = run; panel.replaceChildren();
  if (run.differences) panel.append(run.differences.length
    ? element('p','Replay differs from the study for '+run.differences.join(', ')+'.','error-text')
    : element('p','All three readings match the saved trial exactly.'));
  const toggle = element('button',pin===run ? 'Unpin section' : pinnedSection ? 'Replace pinned section' : 'Pin section','button secondary');
  toggle.id = 'section-pin';
  toggle.onclick = () => {pinnedSection = pin===run ? null : run; showSectionResult(panel,run); $('section-pin').focus({preventScroll:true});};
  const edit = element('button','Edit inputs','text-button');
  edit.onclick = () => ($('system-inputs').hidden ? $('system-scene-text') : $('system-field')).focus();
  const save = element('button','Save solved scene','text-button');
  save.onclick = () => download(run.scene,'application/json','section.json');
  controls.append(toggle,edit,save);
  const largest = Object.entries(result.outward_w_m).sort((a,b)=>b[1]-a[1])[0];
  if (largest) panel.append(element('strong',`${format(largest[1],6)} W/m · ${largest[0]}`,'section-peak'),
    element('span','Largest outward flow per metre of depth'));
  panel.append(controls);
  if (compare) {
    const before = systemInputs(pin.scene);
    const changes = systemInputs(run.scene).flatMap((f,i)=>{
      const old = before[i];
      return old?.label === f.label && old.unit === f.unit && +old.token !== +f.token
        ? [`${f.material ? f.material+' conductivity' : f.label} from ${format(+old.token,9)} to ${format(+f.token,9)} ${f.unit}`] : [];
    });
    panel.append(element('p',`Change from ${pin.name} (${pin.section.input_hash.slice(0,10)}). ${changes.join(' · ')}`));
  } else if (pinnedSection) {
    panel.append(element('p',pin ? 'Pinned for this page session. Change a physical input and run again to see the differences.'
      : 'The pinned section has a different layout. Select matching regions, segments and probes to compare readings.'));
  }
  const svg = (tag,attrs) => {
    const node = document.createElementNS('http://www.w3.org/2000/svg',tag);
    for (const [k,v] of Object.entries(attrs)) node.setAttribute(k,v);
    return node;
  };
  const regions = Object.values(scene.regions), colors = palette();
  const materials = [...new Set(regions.map(r=>r.material))];
  const tint = name => colors[materials.indexOf(name)%colors.length];
  const [x0,y0] = [0,1].map(i=>Math.min(...regions.map(r=>r.min_m[i])));
  const [w,h] = [0,1].map((i)=>Math.max(...regions.map(r=>r.max_m[i]))-[x0,y0][i]);
  const fit = Math.min(510/w,158/h);
  const x = p => 270 + (p[0]-x0-w/2)*(run.sameScale?fit:510/w);
  const y = p => 94 - (p[1]-y0-h/2)*(run.sameScale?fit:158/h);
  const map = svg('svg',{viewBox:'0 0 540 188',role:'img','aria-label':'Material regions and selected reading. Positive y points upward.'});
  for (const [name,r] of Object.entries(scene.regions)) {
    const rect = svg('rect',{x:x(r.min_m),y:y(r.max_m),width:x(r.max_m)-x(r.min_m),
      height:y(r.min_m)-y(r.max_m),fill:tint(r.material),stroke:'var(--panel)','stroke-width':.6});
    const title = svg('title',{}); title.textContent = `${name} · ${r.material}`; rect.append(title); map.append(rect);
  }
  const label = element('strong',null,'section-reading');
  const legend = element('div',null,'section-key');
  for (const m of materials) {
    const item = element('span',`${m} ${format(scene.materials[m].conductivity_w_m_k,9)}`);
    item.style.borderColor = tint(m); item.title = scene.materials[m].source;
    legend.append(item);
  }
  legend.append(element('span','W/(m K)'));
  const scale = element('button',run.sameScale?'Fit each axis':'Show true proportions','text-button');
  scale.id = 'section-scale';
  scale.onclick = () => {
    run.sameScale = !run.sameScale;
    showSectionResult(panel,run);
    $('section-scale').focus({preventScroll:true});
  };
  const size = element('p',`${format(w,6)} × ${format(h,6)} m · ${run.sameScale?'Equal scale':'Axes scaled separately'} · `);
  size.append(scale);
  const notes = element('details');
  notes.append(element('summary','Conductivity sources'));
  for (const m of materials) notes.append(element('strong',m),element('p',scene.materials[m].source));
  panel.append(legend,map,label,size,notes,element('p','Select a reading to locate it.'));
  let selected, marker;
  function table(group,heading,unit) {
    if (!Object.keys(result[group]).length) return;
    const temps = group==='temperatures_k', table = element('table',null,'evidence-table');
    const head = table.createTHead().insertRow();
    for (const name of [heading,unit,...(temps?['°C']:[]),...(compare?['Δ '+unit]:[])]) head.append(element('th',name));
    const body = table.createTBody();
    for (const [name,value] of Object.entries(result[group])) {
      const row = body.insertRow(), pick = element('button',name,'text-button');
      pick.setAttribute('aria-pressed','false');
      row.insertCell().append(pick); row.insertCell().textContent = format(value,7);
      if (temps) row.insertCell().textContent = format(value-273.15,6);
      if (compare) row.insertCell().textContent = format(value-pin.section[group][name],6);
      pick.onclick = event => {
        selected?.setAttribute('aria-pressed','false'); selected = pick; pick.setAttribute('aria-pressed','true');
        const p = temps ? scene.probes[name].point_m : scene.segments[name];
        marker?.remove();
        marker = temps ? svg('circle',{cx:x(p),cy:y(p),r:7,fill:'#fff',stroke:'#111','stroke-width':3})
          : svg('line',{x1:x(p.from_m),y1:y(p.from_m),x2:x(p.to_m),y2:y(p.to_m),stroke:'var(--text)','stroke-width':5});
        map.append(marker);
        label.textContent = `${name} · ${format(value,7)} ${unit}`;
        if (event.isTrusted) map.scrollIntoView({block:'nearest'});
      };
      if (!selected || (run.highlight?.group===group && run.highlight.name===name)) pick.click();
      pick.addEventListener('click',()=>{run.highlight={name,group};});
    }
    panel.append(table);
  }
  table('temperatures_k','Probe','K');
  table('outward_w_m','Outward flow','W/m');
  table('contact_w_m','Contact flow','W/m');
  panel.append(element('p','Negative outward flow enters the section.'+(Object.keys(result.contact_w_m).length ?
    ' Positive contact flow goes toward increasing x on vertical joints and increasing y on horizontal joints. Internal flows cancel in the balance.' : '')),
    element('p',`Net outward ${format(result.balance_w_m,5)} W/m · Relative residual ${format(result.relative_residual,4)} · ${result.iterations} iterations · ${result.nodes} nodes · ${result.triangles} triangles`),
    element('code',`Input ${result.input_hash}`));
}
function showWallStudy(panel) {
  const plan = panel.plan = wallPlan, saved = panel.result = wallResult;
  const count = plan.samples*plan.replicates*(2+plan.inputs.length);
  const run = element('button','Run sensitivity study','button secondary'); run.id = 'wall-run';
  run.onclick = () => runSystemScene('study');
  const names = {insulation:'Foam conductivity', film:'Cold film resistance', position:'Sensor x'};
  const labels = {'outward_w_m.cold':'Cold face · W/m','temperatures_k.interface':'Interface · K','temperatures_k.sensor':'Sensor · K'};
  panel.replaceChildren(element('summary','What drives heat loss?'),
    element('p','Use the current wall. Independent uniform inputs replace these three settings, including any fixed foam conductivity. All other inputs stay fixed.'));
  wallRanges ??= plan.inputs.map(x=>x.uniform.slice());
  const ranges = element('div'), reset = element('button','Reset ranges','text-button');
  ranges.id = 'wall-ranges';
  ranges.append(element('span','Uniform inputs'),element('span','Lower'),element('span','Upper'));
  plan.inputs.forEach((x,i)=>{
    ranges.append(element('span',names[x.name]+' · '+x.unit));
    for (const [j,bound] of ['lower','upper'].entries()) {
      const input = element('input');
      input.id = 'wall-'+x.name+'-'+bound;
      input.type = 'number'; input.step = 'any';
      input.setAttribute('aria-label',names[x.name]+' '+bound+' in '+x.unit);
      input.value = Number.isFinite(wallRanges[i][j]) ? wallRanges[i][j] : '';
      input.oninput = ()=>{wallRanges[i][j]=input.valueAsNumber;panel.refresh();};
      ranges.append(input);
    }
  });
  reset.onclick = ()=>{
    wallRanges = undefined;
    showWallStudy(panel);
    panel.refresh();
  };
  const hint = element('div',null,'error-text'); hint.setAttribute('role','status');
  panel.append(ranges,reset,hint);
  panel.refresh = ()=>{
    ranges.inert = reset.disabled = !!job || importing || systemLoading;
    try { wallStudyPlan(plan,wallRanges); hint.textContent=''; }
    catch (e) { hint.textContent=e.message; }
    run.disabled = $('system-run').disabled || !!hint.textContent;
    if (saved) {
      replay.disabled = !!job || importing || systemLoading || !engine.system_ready || !saved.result.samples[index.valueAsNumber-1];
      const same = saved.plan.inputs.every((x,i)=>x.uniform.every((v,j)=>v===wallRanges[i][j]));
      $('wall-match').textContent = saved.scene!==systemDraft.text ? 'The draft has changed. These results use the previous wall.' :
        same ? 'These results use the current wall and ranges.' : 'Results and downloads use the previous ranges. Run again to update them.';
    }
  };
  panel.append(element('p',`Illustrative ranges · ${count.toLocaleString()} solves · ${plan.replicates} replicates · seed ${plan.seed} · ${plan.wall_s} s limit`),run);
  if (!saved) return;
  const r = saved.result;
  panel.open = true;
  const match = element('p'); match.id = 'wall-match';
  const select = element('select'); select.id = 'wall-probe'; select.setAttribute('aria-label','Sensitivity of');
  for (const p of r.probes) select.append(new Option(labels[p] || p,p));
  const answer = element('div'); answer.id = 'wall-effects'; answer.setAttribute('aria-live','polite');
  const extremes = element('div',null,'system-file-row'); extremes.id = 'wall-extremes';
  select.onchange = () => {
    const column = select.selectedIndex;
    extremes.replaceChildren(element('span','Observed in this study'));
    wallExtremes(r,column).forEach((i,end)=>{
      const value = r.samples[i].values[column];
      const unit = select.value.startsWith('outward_w_m.')?' W/m':' K';
      const go = element('button',(end?'Highest ':'Lowest ')+format(value,7)+unit+' · trial '+(i+1),'text-button');
      go.onclick = ()=>{index.value=i+1;index.oninput();index.focus();};
      extremes.append(go);
    });
    const {effects} = r.statistics[select.selectedIndex];
    if (!effects) return answer.replaceChildren(element('p','At least one replicate has no defined estimate for this probe.'));
    const ranked = [...effects].sort((a,b)=>b.total_order-a.total_order);
    const leader = ranked[0];
    const table = element('table',null,'evidence-table'), head = table.createTHead().insertRow();
    for (const name of ['Input','First order','Total']) head.append(element('th',name));
    const body = table.createTBody();
    for (const e of ranked) {
      const row = body.insertRow();
      row.append(element('th',e.input));
      for (const key of ['first_order','total_order']) {
        const cell = row.insertCell();
        cell.append(element('strong',format(e[key],4)),element('div','SE '+format(e[key+'_se'],3),'small muted'));
      }
    }
    answer.replaceChildren(element('p',`${names[leader.input]} has the largest estimated total effect (${format(100*leader.total_order,4)}%).`),table);
  };
  panel.append(match,select,extremes,answer,element('p','First order estimates the fraction of variance due to one input alone. Total includes interactions. Estimates can stray outside 0–1. SE is the standard error across replicates.'),
    element('p',r.scope,'small muted'));
  select.onchange();
  const controls = element('div',null,'system-file-row');
  const label = element('label',`Trial of ${count.toLocaleString()}`); label.htmlFor = 'wall-row';
  const index = element('input'); index.id = 'wall-row'; index.type='number'; index.min=1; index.max=count; index.value=1;
  const sample = element('div'); sample.id = 'wall-values';
  const save = element('button','Save trial scene','button secondary');
  const replay = element('button','Replay trial','button secondary'); replay.id = 'wall-replay';
  replay.onclick = () => runSystemScene('trial',{saved,index:index.valueAsNumber-1});
  index.oninput = () => {
    const row = r.samples[index.valueAsNumber-1];
    save.disabled = !row;
    panel.refresh();
    sample.replaceChildren();
    if (row) {
      r.inputs.forEach((x,i)=>sample.append(element('div',`${names[x.name]} · ${format(row.inputs[i],7)} ${x.unit}`)));
      r.probes.forEach((p,i)=>sample.append(element('div',`${labels[p] || p} · ${format(row.values[i],7)}`)));
    }
  };
  save.onclick = () => download(wallTrial(saved.scene,r,index.valueAsNumber-1),'application/json','wall-'+index.value+'.json');
  controls.append(label,index,save,replay); index.oninput();
  const files = element('div',null,'system-file-row');
  const csv = element('button','Samples CSV','text-button');
  csv.onclick = ()=>{
    const header = ['trial',...r.inputs.map(x=>x.name+' ('+x.unit+')'),...r.probes];
    const rows = r.samples.map((s,i)=>[i+1,...s.inputs,...s.values].join(','));
    download([header.join(','),...rows].join('\n')+'\n','text/csv','wall-samples.csv');
  };
  files.append(csv);
  for (const [caption,name,data] of [['All samples','wall-results',saved.report],['Study','study',JSON.stringify(saved.plan,null,2)],['Wall','wall',saved.scene]]) {
    const b = element('button',caption,'text-button');
    b.onclick = () => download(data,'application/json',name+'.json');
    files.append(b);
  }
  panel.append(controls,sample,files);
}
function systemInputControls() {
  const row = element('div', null, 'system-file-row'); row.id = 'system-inputs';
  const label = element('label', 'Physical input'); label.htmlFor = 'system-field';
  const select = element('select'); select.id = 'system-field';
  const choice = element('select'); choice.id = 'system-choice';
  const value = element('input'); value.id = 'system-value'; value.type = 'number'; value.step = 'any'; value.required = true;
  const unit = element('span', null, 'small');
  const apply = element('button', 'Apply to draft', 'button secondary'); apply.type = 'button';
  const quickMesh = element('button','Use 4 mm preview mesh','button secondary');
  quickMesh.id = 'system-quick-mesh';
  quickMesh.onclick = () => {
    if (!row.commit()) return;
    const index = fields.findIndex(f=>f.label==='Mesh · maximum spacing');
    if (index<0) return;
    select.selectedIndex = index; choose(); value.value = '0.004'; row.commit();
  };
  const lookup = element('button','Look up conductivity…','button secondary'); lookup.id = 'section-lookup';
  lookup.onclick = () => {if (row.commit()) materialDialog(true);};
  const loss = element('div',null,'setup'), details = element('details'), power = element('strong');
  const measure = element('button','Choose measured loss…','button secondary');
  measure.id='sample-lookup';
  loss.append(power,element('p','The fixture capacity and cooling link are illustrative. No temperature feedback changes the loss.'),details,measure);
  measure.onclick = () => {if (row.commit()) materialDialog('loss');};
  const sliding = element('div',null,'setup'), contact = element('details');
  const friction = element('button','Choose sliding coefficient…','button secondary');
  friction.id = 'sliding-lookup';
  friction.onclick = () => {if (row.commit()) materialDialog('sliding');};
  sliding.append(element('p','At constant slip the receiver takes all friction work as heat. The receiver is illustrative. Only kinetic friction acts. No lubricant dynamics, wear or start-up friction are modeled.'),contact,friction);
  const coupon = element('div',null,'setup'), origins = element('details');
  const pick = element('button','Choose thermal properties…','button secondary');
  pick.id = 'coupon-lookup';
  pick.onclick = () => {if (row.commit()) materialDialog('coupon');};
  coupon.append(element('p','The heater feeds x_min. Compare the rise at x_max. The solver holds both properties fixed and omits fluid motion and phase change.'),origins,pick);
  const offer = element('div',null,'setup'); offer.id = 'section-offer';
  const target = element('select'); target.id = 'section-material'; target.setAttribute('aria-label','Replace conductivity of');
  const use = element('button','Apply to material','button primary'); use.id = 'section-apply';
  target.onchange = () => {use.disabled = !target.value;};
  const dismiss = element('button','Discard','text-button');
  dismiss.onclick = () => {offeredConductivity = null; offer.hidden = true;};
  use.onclick = () => {
    if (!offeredConductivity || !target.value || !row.commit()) return;
    const choice = offeredConductivity;
    try {
      systemDraft.text = setSectionConductivity(systemDraft.text,target.value,choice.value,choice.source);
      offeredConductivity = null;
      select.selectedIndex = fields.findIndex(f=>f.material===target.value);
      describeSystemDraft();
      systemDraft.notice = `${target.value} now uses ${choice.pack} at a fixed ${format(choice.value,8)} W/(m K). Run the edited scene. `+systemDraft.notice;
      refreshSystemDialog();
    } catch (error) { notify(error.message,true); }
  };
  const actions = element('div',null,'system-file-row'); actions.append(target,use,dismiss);
  row.append(label,select,choice,value,unit,apply,quickMesh,lookup,offer,loss,coupon,sliding);
  let source, fields = [];
  function choose() {
    const field = fields[select.selectedIndex];
    if (!field) return;
    choice.hidden = !field.choices;
    unit.hidden = value.hidden = !!field.choices;
    if (field.choices) {
      choice.setAttribute('aria-label',field.label);
      choice.replaceChildren(...field.choices.map(([key,label])=>new Option(label,key)));
      choice.value = field.token;
      return;
    }
    value.value = String(Number(field.token));
    unit.textContent = field.unit;
    value.setAttribute('aria-label', field.label+' in '+field.unit);
  }
  select.addEventListener('change', choose);
  row.refresh = (text, blocked) => {
    select.disabled = value.disabled = apply.disabled = lookup.disabled = target.disabled = dismiss.disabled = blocked;
    measure.disabled = pick.disabled = choice.disabled = friction.disabled = blocked;
    sliding.hidden = systemDraft.id!=='sliding_work';
    contact.hidden = appliedSliding?.text!==text;
    if (!sliding.hidden && !contact.hidden && contact.point!==appliedSliding) {
      contact.point = appliedSliding;
      const {pack,mu,load,speed,conditions,hash,claim} = appliedSliding;
      contact.replaceChildren(element('summary',`μ = ${format(mu,7)} · ${load} N · ${speed} m/s`),
        element('code',pack),element('p',conditions),element('code','Pack '+hash),element('code','Claim '+claim));
    }
    coupon.hidden = systemDraft.id!=='thermal_coupon';
    origins.hidden = appliedCoupon?.text!==text;
    if (!coupon.hidden && !origins.hidden && origins.point!==appliedCoupon) {
      origins.point = appliedCoupon;
      const {pack,kelvin,conductivity,capacity,conditions,hash,claims} = appliedCoupon;
      origins.replaceChildren(element('summary',`${kelvin} K · ${conductivity} W/(m K) · ${capacity} J/(m³ K)`),
        element('code',pack),element('p',conditions),element('code','Pack '+hash),
        element('code','Conductivity '+claims[0]),element('code','Volume heat capacity '+claims[1]));
    }
    loss.hidden = systemDraft.id!=='steel_loss_calorimeter';
    if (!loss.hidden) {
      details.hidden = appliedLoss?.text!==text;
      power.textContent = details.hidden ? 'Constant sample power' :
        [appliedLoss.drive,format(appliedLoss.watts*1000,7)+' mW'].filter(Boolean).join(' · ');
      if (!details.hidden) {
        details.replaceChildren(element('summary','Measurement source and conditions'),element('code',appliedLoss.pack),
          element('p',appliedLoss.conditions),element('code','Pack '+appliedLoss.hash),element('code','Claim '+appliedLoss.claim));
      }
    }
    use.disabled = blocked || !target.value;
    if (source === text) return;
    source = text;
    // Incomplete JSON, ambiguous keys and unsupported scenes remain editable by hand.
    try { fields = text.trim() ? systemInputs(text) : []; } catch { fields = []; }
    const valves=fields.filter(f=>f.valve);
    row.valve=valves.length===1 ? valves[0] : null;
    row.hidden = !fields.length;
    const materials = fields.filter(f=>f.material);
    lookup.hidden = !materials.length;
    offer.hidden = lookup.hidden || !offeredConductivity;
    if (!offer.hidden) {
      const {pack,value,conditions} = offeredConductivity;
      const previous = target.value;
      target.replaceChildren(...(materials.length>1 ? [new Option('Choose a material…','')] : []),
        ...materials.map(f=>new Option(f.material+' · '+format(+f.token,7)+' W/(m K)',f.material)));
      if (materials.some(f=>f.material===previous)) target.value = previous;
      use.disabled = blocked || !target.value;
      offer.replaceChildren(element('strong',`${pack} · ${format(value,8)} W/(m K)`),
        element('p',conditions),element('p','This sets a constant for every region using the selected material. Check temperature, direction and other conditions against your scene. The solver holds the value fixed.'),actions);
    }
    const previous = select.value;
    select.replaceChildren(...fields.map(f => new Option(f.label, f.label)));
    if (fields.some(f => f.label === previous)) select.value = previous;
    else if (systemDraft.id==='copper_trace') {
      const drive = fields.findIndex(f=>f.label.startsWith('drive · current_a'));
      if (drive>=0) select.selectedIndex = drive;
    } else if (systemDraft.id.startsWith('engine_methane_')) {
      const spark = fields.findIndex(f=>f.label==='cylinder · burn_start');
      if (spark>=0) select.selectedIndex = spark;
    }
    choose();
  };
  row.commit = () => {
    const field = fields[select.selectedIndex];
    if (!field) return true;
    if (source !== systemDraft.text || (!field.choices && !value.reportValidity())) return false;
    const next = field.choices ? choice.value : value.valueAsNumber;
    if (next === (field.choices ? field.token : Number(field.token))) return true;
    let edited;
    try {
      edited = changeSystemInput(source,field,next);
      readSystemScene(edited, {draft:true});
    }
    catch (error) { notify(error.message, true); return false; }
    if (systemDraft.id==='steel_loss_calorimeter' && appliedLoss?.text===source && field.label!=='sample · power_w')
      appliedLoss.text = edited;
    if (systemDraft.id==='thermal_coupon' && appliedCoupon?.text===source && field.label.endsWith(' · heat_rate_w'))
      appliedCoupon.text = edited;
    systemDraft.text = edited;
    describeSystemDraft();
    const display = field.choices ? choice.selectedOptions[0].text : next+' '+field.unit;
    systemDraft.notice = `${field.label} set to ${display}. ${systemDraft.notice}`;
    refreshSystemDialog();
    return true;
  };
  apply.addEventListener('click', row.commit);
  value.addEventListener('keydown', e => {
    if (e.key === 'Enter') { e.preventDefault(); apply.click(); }
  });
  return row;
}
// The CLI emits coherent SI. Keep the exact result available in each row.
function materialReading(name, value, unit) {
  if (value == null) return 'No value';
  if (!Number.isFinite(Number(value))) return value+' '+unit;
  const pressure = name.includes('energy_product') ? ['kJ/m³',1e3] :
    Math.abs(value) >= 1e9 ? ['GPa',1e9] : Math.abs(value) >= 1e6 ? ['MPa',1e6] : ['Pa'];
  const [symbol,scale=1] = new Map([
    ['kg·m^2·s^-3',name==='sample-core-loss' ? ['mW',1e-3] : ['W']],
    ['kg·m^-1·s^-3',['kW/m³',1e3]],['m^2·s^-3',['W/kg']],['kg·m·s^-2·A^-2',['H/m']],
    ['kg·m^-1·s^-2',pressure],['m^-1·A',['kA/m',1e3]],['kg·s^-2·A^-1',['T']],
    ['kg·m^-3',['kg/m³']],['kg·m·s^-3·K^-1',['W/(m·K)']],['m^2·s^-2·K^-1',['J/(kg·K)']],
    ['kg·m^-1·s^-2·K^-1',['J/(m³·K)']],
    ['m^2·s^-1',['m²/s']],['K^-1',['K⁻¹']],['s^-1',['s⁻¹']],['1',['']],
  ]).get(unit) ?? [unit];
  if (unit==='K^-1' && (name==='mean-axial-expansion-coefficient' || name==='linear-thermal-expansion-coefficient'))
    return Number((value*1e6).toPrecision(7))+' µm/(m·K)';
  return (Number((value/scale).toPrecision(7))+' '+symbol).trim();
}

// Pair the native point values by wavelength, even if the request interleaves
// them differently. Unresolved or interval results keep their individual rows.
function materialSpectrum(candidate) {
  if (candidate?.status !== 'complete' || candidate.properties.length !== 18) return null;
  const samples = new Map();
  for (const p of candidate.properties) {
    const match = /^optical_(eta|k)_(\d+)nm$/.exec(p.name);
    if (!match || p.status !== 'supported' || p.upper_si != null || !Number.isFinite(p.lower_si)) return null;
    const [,key,nm] = match;
    if (!samples.has(nm)) samples.set(nm,{});
    samples.get(nm)[key] = p.lower_si;
  }
  if (samples.size !== 9 || [...samples.values()].some(p=>p.eta == null || p.k == null)) return null;
  const table = element('table',null,'material-spectrum');
  table.createCaption().textContent = 'Optical constants at the selected surface';
  const header = table.createTHead().insertRow();
  for (const title of ['λ (nm)','n · refraction','k · extinction']) header.append(element('th',title));
  const body = table.createTBody();
  for (const [nm,{eta,k}] of [...samples].sort(([a],[b])=>a-b)) {
    const row = body.insertRow();
    row.append(element('th',nm),element('td',String(eta)),element('td',String(k)));
  }
  return table;
}

function reflectionTable(report,comparison) {
  const panel = element('div'), angle = element('select');
  angle.id = 'reflection-angle';
  const label = element('label','Angle from the surface normal'); label.htmlFor = angle.id;
  for (const a of report.angles_deg) angle.append(new Option(a+'°',a));
  if (report.angles_deg.includes(comparison.angle)) angle.value = comparison.angle;
  const pin = element('button',null,'text-button'), note = element('p');
  pin.id = 'reflection-pin';
  pin.onclick = () => {
    comparison.pinned = comparison.pinned ? null : report;
    angle.onchange();
  };
  const table = element('table',null,'material-spectrum');
  const caption = table.createCaption();
  const header = table.createTHead().insertRow();
  const body = table.createTBody();
  angle.onchange = () => {
    comparison.angle = Number(angle.value);
    const ref = comparison.pinned;
    const compare = ref && ref.pack_hash!==report.pack_hash;
    const j = compare && ref.incident_index===report.incident_index && ref.scope===report.scope
      ? ref.angles_deg.indexOf(comparison.angle) : -1;
    pin.textContent = ref ? 'Unpin spectrum' : 'Pin spectrum';
    note.hidden = !ref;
    if (ref) note.textContent = 'Pinned · '+ref.pack_id+'. '+(compare
      ? 'Change is current minus pinned in percentage points (pp).'
      : 'Choose another surface in Materials and compute its reflectance to compare.');
    const headings = compare ? ['λ (nm)','Now (%)','Pinned (%)','Δ (pp)'] : ['λ (nm)','Reflected power','Fraction (%)'];
    header.replaceChildren(...headings.map(h=>element('th',h)));
    body.replaceChildren();
    caption.textContent = 'Unpolarized reflectance at '+angle.value+'°';
    for (const s of report.samples) {
      const r = s.reflectance[angle.selectedIndex];
      const row = body.insertRow();
      row.append(element('th',s.wavelength_nm));
      if (compare) {
        const old = ref.samples.find(p=>p.wavelength_nm===s.wavelength_nm)?.reflectance[j];
        row.insertCell().textContent = (100*r).toFixed(4);
        row.insertCell().textContent = Number.isFinite(old) ? (100*old).toFixed(4) : '—';
        row.insertCell().textContent = Number.isFinite(old) ? (100*(r-old)).toFixed(4) : '—';
      } else {
        const bar = element('meter');
        bar.value = r; bar.setAttribute('aria-label',s.wavelength_nm+' nm');
        row.insertCell().append(bar);
        row.insertCell().textContent = (100*r).toFixed(4);
      }
    }
  };
  angle.onchange();
  panel.append(label,angle,pin,note,table,element('p',report.scope));
  return panel;
}

function showMaterialCurves(output, source, usePoint) {
  const curves = source.properties.filter(p=>p.curve?.points_si?.length);
  if (!curves.length) return;
  const units = u => ({'m^-1·A':'A/m','kg·s^-2·A^-1':'T','m^2·s^-3':'W/kg',
    'kg·m^-1·s^-3':'W/m³','kg·m^2·s^-3':'W','s^-1':'s⁻¹'})[u] ?? u;
  const label = s => s.replace(/[-_]/g,' ');
  const box = element('section'), menu = element('select'), caption = element('p');
  const plot = element('canvas'), position = element('input'), reading = element('output');
  const save = element('button','Download points · CSV','button secondary');
  const use = element('button','Use selected point','button secondary');
  const compareT = element('section');
  compareT.id='magnet-branches';
  use.id = 'material-use-point';
  box.id='material-curves'; menu.setAttribute('aria-label','Source curve');
  position.type='range'; position.min='0'; position.setAttribute('aria-label','Source sample');
  const details = element('details'), conditions = element('p');
  details.append(element('summary','Curve conditions'),conditions);
  const actions = element('div',null,'system-file-row');
  actions.append(use,save);
  box.append(menu,plot,position,reading,caption,actions,compareT,details);
  const views = [];
  // Pair field and flux only at identical source indices and conditions.
  // A static magnetization curve never supplies a return path.
  const cycle = (p,name,unit)=>p.property===name && p.unit===unit &&
    p.curve.axis==='magnetic-cycle-index' && p.curve.axis_unit==='1';
  for (const p of curves.filter(p=>cycle(p,'cycle-flux-density','kg·s^-2·A^-1'))) {
    const same = curves.filter(q=>q.conditions===p.conditions && q.source===p.source);
    const h = same.filter(q=>cycle(q,'cycle-field-strength','m^-1·A'));
    if (h.length!==1 || same.filter(q=>q.property===p.property).length!==1) continue;
    const field = h[0].curve.points_si;
    if (field.length===p.curve.points_si.length && field.every(([x],i)=>x===p.curve.points_si[i][0])) {
      const hz = p.conditions.match(/(?:^|, )frequency = ([^,]+)/)?.[1];
      views.push({p,field,paired:h[0],title:'B–H cycle'+(hz ? ' · '+hz+' Hz' : '')});
    }
  }
  for (const [i,p] of curves.entries()) {
    const setting = p.conditions.match(/(?:^|, )flux-density-setpoint = ([^,]+)/)?.[1];
    const temp = p.lookup?.axes.find(a=>a.name==='temperature' && a.kind==='absolute-temperature'
      && a.unit==='K' && a.lower_si===a.upper_si);
    const at = temp ? Number(temp.lower_si.toPrecision(12))+' K · ' : '';
    views.push({p,title:(i+1)+' · '+at+label(p.property)+(setting ? ' · '+setting+' T' : '')});
  }
  views.forEach(({title},i)=>menu.add(new Option(title,i)));
  let redraw, previous;
  menu.onchange = () => {
    const {p,field,paired,title} = views[menu.selectedIndex], {points_si:points,axis,axis_unit,interpolation} = p.curve;
    const xunit = field ? 'A/m' : units(axis_unit), yunit = units(p.unit);
    const magnet = axis==='magnetic-field-strength' && xunit==='A/m' && yunit==='T';
    const derived = p.property==='derived-demagnetization-flux-density';
    const demag = magnet && (derived || p.property==='model-demagnetization-flux-density');
    const line = {x:points.map(([x])=>x),y:points.map(([,y])=>y),
      pair:field ? field.map(([,h])=>h) : points.map(([x])=>x), scatter:!field && interpolation!=='linear'};
    const range = [line.x[0],line.x.at(-1)];
    caption.textContent = field ? 'Recorded pairs in sample order' : label(p.property)+' vs '+label(axis)+' · '+interpolation;
    if (demag) {
      caption.textContent += derived ? ' · B derived from the plotted polarization and signed field.' :
        ' · Estimates from a model input graph.';
      caption.textContent += ' No recoil path. Peaks use recorded samples only.';
    } else if (magnet && p.property==='demagnetization-polarization') {
      caption.textContent += ' · Plotted polarization J. Choose derived flux density B to read the energy product.';
    }
    conditions.textContent = p.conditions;
    plot.setAttribute('aria-label',title);
    // Hold the same source coordinate across conditions only at an exact knot.
    const compare = !field && previous && (magnet || p.property===previous.property) && p.unit===previous.unit
      && axis===previous.curve.axis && axis_unit===previous.curve.axis_unit;
    const last = compare && previous.curve.points_si[Number(position.value)][0];
    const index = compare ? line.x.indexOf(last) : 0;
    const note = caption.textContent;
    if (index<0) caption.textContent += ' · No point at '+last+' '+xunit+'. Showing the first sample.';
    position.max=String(points.length-1); position.value=String(Math.max(0,index));
    previous = field ? null : p;
    compareT.replaceChildren();
    const branches = demag ? magnetBranches(source,p) : [];
    const productLabel = kj=>format(kj,5)+' kJ/m³';
    compareT.hidden = !branches.length;
    const held = element('strong');
    if (branches.length) compareT.append(held);
    const results = branches.map(({row,kelvin,peak})=>{
      const item = element('div'), value = element('span');
      const jump = element('button','Peak '+productLabel(peak.kj)+' at '+peak.h+' A/m','button secondary');
      jump.setAttribute('aria-label','Show highest recorded energy product at '+kelvin+' K');
      jump.onclick = ()=>{
        menu.selectedIndex=views.findIndex(v=>v.p===row);
        menu.onchange();
        position.value=String(peak.index);
        position.oninput();
        position.focus();
      };
      item.append(element('strong',kelvin+' K'),value,jump);
      compareT.append(item);
      return {value, samples:new Map(row.curve.points_si)};
    });
    redraw = () => {
      const i=Number(position.value), cursor=line.x[i];
      held.textContent = 'At '+cursor+' A/m across temperatures';
      for (const {value,samples} of results) {
        const b = samples.get(cursor);
        value.textContent = b==null ? 'No sample' : b+' T'+
          (cursor<0 && b>=0 ? ' · '+productLabel(-cursor*b/1000) : '');
      }
      const q = sourcePoint(source,p,i,paired);
      use.hidden = !q;
      use.onclick = q ? ()=>usePoint(q) : null;
      reading.textContent = (i+1)+' / '+points.length+' · '+line.pair[i]+' '+xunit+' · '+line.y[i]+' '+yunit;
      if (demag && cursor<0 && line.y[i]>=0) {
        reading.textContent += ' · −BH ≈ '+productLabel(-cursor*line.y[i]/1000);
      }
      const {pick} = drawPlot(plot,[{...line,color:palette()[0]}],{range,cursor,xunit,yunit});
      plot.onclick = e=>{position.value=String(nearest(line.x,pick(e.offsetX,e.offsetY))); position.oninput();};
    };
    save.onclick = () => {
      const csv = field ? ['sample_index,H_A_per_m,B_T',...points.map(([x,y],i)=>[x,line.pair[i],y].join(','))]
        : ['axis_si,value_si',...points.map(row=>row.join(','))];
      download(csv.join('\n')+'\n','text/csv',source.pack_id+'-curve-'+(menu.selectedIndex+1)+'.csv');
    };
    position.oninput=()=>{caption.textContent=note; redraw();};
    redraw();
  };
  output.append(box);
  menu.onchange();
  const resize = new ResizeObserver(()=>redraw());
  resize.observe(plot);
  return resize;
}

function showMagneticCycle(output, report) {
  const samples = report.samples, x = samples.map(row=>row[0]), pair = samples.map(row=>row[1]);
  const box = element('section'), plot = element('canvas'), cursor = element('input'), reading = element('output');
  box.id = 'material-curves';
  plot.setAttribute('aria-label','Measured and fitted magnetic cycles');
  cursor.type = 'range'; cursor.min='0'; cursor.max=String(x.length-1); cursor.value='0';
  cursor.setAttribute('aria-label','Recorded sample');
  const legend = element('div',null,'section-key system-file-row');
  const lines = ['Measured','Fit'].map((name,i)=>{
    const color = palette()[i], label = element('span',name);
    label.style.borderLeftColor = color; legend.append(label);
    return {x,pair,y:samples.map(row=>row[i+2]),color,scatter:!i};
  });
  const summary = element('p',report.frequency_hz+' Hz · Measured '+format(report.measured_w_m3,6)+
    ' W/m³ · Fit '+format(report.fitted_w_m3,6)+' W/m³ · RMS error '+format(report.rmse_t*1000,4)+' mT');
  summary.id = 'cycle-summary';
  box.append(summary,legend,plot,cursor,reading,element('p',report.scope));
  output.append(box);
  const draw = () => {
    const [index,h,b,fit] = samples[Number(cursor.value)];
    const {pick} = drawPlot(plot,lines,{range:[x[0],x.at(-1)],cursor:index,xunit:'A/m',yunit:'T'});
    plot.onclick=e=>{cursor.value=String(nearest(x,pick(e.offsetX,e.offsetY))); draw();};
    reading.textContent = 'Sample '+index+' · '+format(h,6)+' A/m · Measured '+format(b,6)+' T · Fit '+format(fit,6)+' T';
  };
  cursor.oninput=draw; draw();
  const resize = new ResizeObserver(draw); resize.observe(plot);
  return resize;
}

async function materialDialog(fromSection=false) {
  if (job || importing || systemLoading) return notify('Finish the current experiment or import first.');
  const box = modal('Look up a material'), dialog = $('dialog');
  const form = element('div',null,'material-lookup'), status = element('p'), output = element('div');
  status.setAttribute('role','status');
  box.append(form,status,output);
  if (fromSection===true) {
    const back = element('button','Back to section','text-button');
    back.onclick = systemSceneDialog;
    box.prepend(back,element('p','Check a single thermal conductivity at a chosen state. Try “EPS NIST” for the insulation specimen.'));
  } else if (fromSection==='sliding') {
    const back = element('button','Back to sliding work','text-button');
    back.onclick = systemSceneDialog;
    box.prepend(back,element('p','Check the dry or GL-5 pair. Each coefficient belongs to its own test at 120 N and 0.5 m/s.'));
  } else if (fromSection==='loss') {
    const back = element('button','Back to calorimeter','text-button');
    back.onclick = systemSceneDialog;
    box.prepend(back,element('p','Try 60, 100, 200, 300 or 400 Hz at a setpoint of 0.3, 0.6, 0.9 or 1.2 T. Use the power for the whole sample.'));
  } else if (fromSection==='coupon') {
    const back = element('button','Back to coupon','text-button');
    back.onclick = systemSceneDialog;
    box.prepend(back,element('p','Select both conductivity and heat capacity per unit volume at one temperature. Lloyd et al. report solid solder at 33.8 °C and melt at 194.7 and 203.4 °C.'));
  }
  const controller = new AbortController(), signal = controller.signal;
  // Jump to reuses this dialog before the palette's queued close event fires.
  dialog.addEventListener('close',()=>{
    if (!dialog.open || !form.isConnected) controller.abort();
  },{signal});
  if (!engine.system_ready) {
    status.textContent = 'This lookup needs the local FrankenSim CLI.';
    box.append(element('code',SYSTEM_BUILD)); return;
  }
  status.textContent = 'Reading available sources…';
  let sources, examples;
  try {
    const response = await fetch('/api/materials',{signal}), data = await response.json();
    if (!response.ok) throw new Error(data.error);
    ({sources,examples} = data);
  } catch (e) { status.textContent = e.message; return; }
  const search = element('input'), menu = element('select'), count = element('label');
  if (fromSection==='loss') search.value='50pn470';
  if (fromSection==='sliding') search.value='Kowalski bronze';
  if (fromSection==='coupon') search.value='sn63pb37 lloyd';
  search.type = 'search'; search.placeholder = 'Filter by name or grade, e.g. N42 or oak';
  search.id = 'material-search'; search.setAttribute('aria-label','Filter material sources');
  menu.id = 'material-choice'; count.htmlFor = menu.id;
  const inspect = element('button','View source','button secondary'), run = element('button','Check conditions','button primary');
  inspect.id = 'material-inspect'; run.id = 'material-check';
  const controls = element('div',null,'system-file-row'), editor = element('details');
  const request = element('textarea'), axis = element('select'), value = element('input');
  const points = element('select');
  points.id = 'material-points'; points.setAttribute('aria-label','Use a reported set of conditions');
  axis.id = 'material-axis'; axis.setAttribute('aria-label','Condition to edit');
  value.id = 'material-value'; value.setAttribute('aria-label','Condition value including unit');
  request.id = 'material-request'; request.setAttribute('aria-label','Discovery request JSON'); request.spellcheck = false;
  const fields = element('div',null,'system-file-row'), reset = element('button','Reset','button secondary');
  fields.append(axis,value,reset);
  editor.append(element('summary','Discovery request · JSON'),
    element('p','Use a frankensim.discovery.v1 request for “properties”, a named card (“materials”) or the ordered pair surface_a and surface_b.'),request);
  controls.append(inspect,run);
  const catalog = element('div'), own = element('details'), entry = element('form');
  catalog.append(search,count,menu,points,fields,editor,controls);
  form.append(own,catalog);
  const reflection = {angle:0,pinned:null};
  let chart, customPoint = false;
  signal.addEventListener('abort',()=>chart?.disconnect(),{once:true});
  const invalidate = () => { chart?.disconnect(); output.replaceChildren(); status.textContent=''; status.className=''; };
  own.id = 'supplier-card';
  own.append(element('summary','Use my conductivity'),
    element('p','Enter one solid at a constant conductivity. The local companion builds a private pack. Save the files below to reuse it.','small'),entry);
  const grid = element('div',null,'supplier-grid'), inputs = {};
  function field(name,label,placeholder,optional=false) {
    const item = element('label',label), input = element('input');
    inputs[name] = input; input.id = 'supplier-'+name; input.placeholder = placeholder;
    input.required = !optional;
    if (['state','citation','id'].includes(name)) {
      input.maxLength = name==='id' ? 63 : 180;
      if (name==='id') {
        input.pattern = '[a-z][a-z0-9\\-]{0,62}';
        input.title = 'Start with a lowercase letter. Use a–z, digits and hyphens.';
      }
    } else {
      input.type = 'number'; input.step = 'any'; input.min = '0';
    }
    item.append(input); grid.append(item);
  }
  field('id','Material ID','dry-board');
  field('state','Condition','Dry, as supplied');
  field('citation','Source and revision','Supplier sheet, table 2');
  field('lower','From (K)','280');
  field('upper','Through (K)','320');
  field('temperature','Check at (K)','300');
  field('value','Conductivity (W/m/K)','0.04');
  field('uncertainty','Uncertainty (± W/m/K)','Unstated',true);
  field('tolerance','Product tolerance (± W/m/K)','Unstated',true);
  const check = element('button','Build pack and check temperature','button primary');
  check.id = 'supplier-check'; check.type = 'submit';
  entry.append(grid,element('p','Leave unknown spreads blank. Measurement uncertainty and supplier tolerance are separate. Tolerance needs a CLI that reads v10 packs.','small muted'),check);
  own.ontoggle = ()=>{catalog.hidden=own.open; invalidate();};
  entry.oninput = () => {invalidate(); inputs.upper.setCustomValidity('');};
  entry.onsubmit = event => {
    event.preventDefault();
    if (inputs.lower.valueAsNumber>inputs.upper.valueAsNumber) {
      inputs.upper.setCustomValidity('Use a temperature at or above the lower endpoint.');
      inputs.upper.reportValidity(); return;
    }
    submit('supplier');
  };
  // Keep the exact SI coordinate. For example, -40 + 273.15 in binary64
  // lands one representable value below a source tabulated at 233.15 K.
  function offerTemperatures(source) {
    if (fields.hidden) return;
    const q = JSON.parse(request.value);
    const i = q.domain.axes.findIndex(a=>a.name==='temperature' && a.kind==='absolute-temperature');
    if (i<0 || q.domain.mode!=='local-state') return;
    const samples = new Set();
    for (const row of source.properties) {
      if (!q.properties.some(p=>p.name===row.property)) continue;
      const t = row.lookup?.axes.find(a=>a.name==='temperature');
      if (t && (t.kind!=='absolute-temperature' || t.lower_si!==t.upper_si)) continue;
      const kelvin = t?.lower_si ?? Number(row.conditions.match(/(?:^|, )temperature = ([^,]+)/)?.[1]);
      if (Number.isFinite(kelvin)) samples.add(kelvin);
    }
    if (!samples.size) return;
    const label = 'Change source temperature only…';
    points.setAttribute('aria-label',label);
    points.replaceChildren(new Option(label,''),...[...samples].sort((a,b)=>a-b).map(k=>
      new Option(Number((k-273.15).toFixed(6))+' °C · '+k+' K',k+'K')));
    points.hidden = false;
    points.onchange = () => {
      const chosen = points.value;
      if (!chosen) return;
      axis.selectedIndex = i; value.value = chosen; value.oninput();
      points.value = chosen; run.focus();
    };
  }
  // The CLI prints exact bounds in SI. Only offer a point if it supplies
  // every example axis and every requested property at that same point.
  function offerPoints(source) {
    if (fields.hidden || customPoint || !examples[menu.value]) return;
    const template = JSON.parse(examples[menu.value]), axes = template.domain.axes;
    const units = axes.map(a=>a.value.match(/^[+-]?[\d.]+(?:[eE][+-]?\d+)?(degC|K|MPa|Pa|N|m|s|m\/s|Hz|W|m\^3|A\/m)?$/));
    if (units.some(u=>!u)) return;
    const groups = new Map();
    for (const p of source.properties) {
      if (!Number.isFinite(Number(p.value))) continue;
      if (!groups.has(p.conditions)) groups.set(p.conditions,new Set());
      groups.get(p.conditions).add(p.property);
    }
    const rows = [];
    for (const [conditions,names] of groups) {
      if (!template.properties.every(p=>names.has(p.name))) continue;
      const pairs = conditions.split(', ').map(c=>c.split(' = '));
      if (pairs.length !== axes.length || pairs.some(([,v,...extra])=>extra.length || !v || !Number.isFinite(Number(v)))) continue;
      const bounds = new Map(pairs);
      if (axes.every(a=>bounds.has(a.name))) rows.push(axes.map(a=>bounds.get(a.name)));
    }
    if (rows.length < 2) return;
    const varying = axes.map((a,i)=>rows.some(row=>row[i]!==rows[0][i]));
    const si = units.map(([,u=''])=>u==='degC' ? 'K' : u==='MPa' ? 'Pa' : u);
    if (!varying.some(Boolean)) return;
    // A point may encode one choice as several flags. Put the distinction
    // first, so a phone never clips the sign on a water-content limit.
    const label = row => row.flatMap((v,i)=>{
      if (!varying[i]) return [];
      const key = axes[i].name;
      const at = name => row[axes.findIndex(a=>a.name===name)];
      if (key==='source-water-percent-or-limit' && at('water-upper-bound-exclusive')!=null)
        return 'Water '+(at('water-upper-bound-exclusive')==='1' ? '<' : '')+v+'%';
      if (key==='water-upper-bound-exclusive' && at('source-water-percent-or-limit')!=null) return [];
      if (key==='remolded-water-added') return v==='1' ? 'remolded' : 'molded';
      if (key==='source-molten') return v==='1' ? 'molten' : 'solid';
      if (['source-dry','source-fully-saturated','source-natural-water'].includes(key))
        return v==='1' ? key.slice(7).replaceAll('-',' ') : [];
      if (key==='core-top-depth' && at('core-bottom-depth')!=null)
        return v+'–'+at('core-bottom-depth')+' m';
      if (key==='core-bottom-depth' && at('core-top-depth')!=null) return [];
      if (key==='source-porosity-fraction') return Number((Number(v)*100).toPrecision(7))+'% pores';
      if (units[i][1]==='degC') return Number((Number(v)-273.15).toFixed(6))+' °C';
      if (units[i][1]==='MPa') return Number(v)/1e6+' MPa';
      if (si[i]) return v+' '+si[i];
      const name = axes[i].name==='source-specimen-number' ? 'specimen' : axes[i].name.replace(/[-_]/g,' ');
      return name+' '+v;
    }).join(' · ');
    rows.sort((a,b)=>a.map((v,i)=>Number(v)-Number(b[i])).find(d=>d) || 0);
    points.replaceChildren(new Option('Use reported conditions…',''),...rows.map((row,i)=>new Option(label(row),i)));
    points.setAttribute('aria-label','Use a reported set of conditions');
    if (request.value===examples[menu.value] && units.every((u,i)=>u[1]===si[i] || !u[1])) {
      const initial = rows.findIndex(row=>row.every((v,i)=>Number(v)===parseFloat(axes[i].value)));
      points.selectedIndex = initial+1;
    }
    points.hidden = false;
    points.onchange = () => {
      if (!points.value) return;
      const row = rows[points.value];
      axes.forEach((a,i)=>{a.value=row[i]+si[i];});
      request.value = JSON.stringify(template,null,2);
      axis.selectedIndex = varying.indexOf(true);
      value.value = axes[axis.selectedIndex].value;
      invalidate(); run.focus();
    };
  }
  function loadRequest(text) {
    invalidate();
    points.hidden = true;
    request.value = text;
    editor.open = false; inspect.disabled = !menu.value;
    const axes = request.value ? JSON.parse(request.value).domain.axes : [];
    axis.replaceChildren(...axes.map((a,i)=>new Option(a.name.replace(/[-_]/g,' '),i)));
    fields.hidden = !axes.length;
    value.value = axes[0]?.value ?? '';
    run.disabled = !request.value;
    return axes;
  }
  function usePoint(q) {
    customPoint = true;
    const axes = loadRequest(JSON.stringify(q,null,2));
    status.textContent = 'Ready to check '+q.properties.map(p=>p.name).join(' and ')+'. '+
      'Unselected ranges start at their lower bound. '+
      (axes.some(a=>a.kind==='legacy') ? 'Legacy coordinates retain the source’s SI numbers without a quantity type.' : '');
    (axes.length ? value : run).focus();
    controls.scrollIntoView({block:'center'});
  }
  function selectSource() {
    customPoint = false;
    const axes = loadRequest(examples[menu.value] || '');
    if (!menu.value) status.textContent = 'No matching sources. Try fewer words.';
    else if (!axes.length) status.textContent = 'Choose View source, then open a property or select a curve point to check its conditions.';
  }
  function filter() {
    const words = search.value.trim().toLowerCase().split(/\s+/);
    const matches = sources.filter(id=>words.every(w=>id.includes(w)));
    const group = (title,ids) => {
      const node = element('optgroup'); node.label = title;
      for (const id of ids) node.append(new Option(id.replaceAll('-',' '),id));
      return node;
    };
    const first = matches.filter(id=>Object.hasOwn(examples,id));
    menu.replaceChildren(group('With example requests',first),group('More sources',matches.filter(id=>!first.includes(id))));
    count.textContent = matches.length+(matches.length===1 ? ' matching source' : ' matching sources');
    selectSource();
  }
  reset.onclick = menu.onchange = selectSource;
  search.oninput = filter;
  axis.onchange = () => { value.value = JSON.parse(request.value).domain.axes[axis.value].value; };
  value.oninput = () => {
    points.value = '';
    const q = JSON.parse(request.value); q.domain.axes[axis.value].value = value.value.trim();
    request.value = JSON.stringify(q,null,2); invalidate();
  };
  request.oninput = () => { fields.hidden = points.hidden = true; run.disabled = !menu.value || !request.value.trim(); invalidate(); };
  const hold = {height_mm:0.2,area_mm2:1,duration_s:100};
  function creepControls(result) {
    const row = element('div',null,'system-file-row');
    const run = element('button','Calculate creep','button primary');
    run.id = 'material-creep';
    const save = element('button','Download hold','button secondary');
    const reading = element('output');
    reading.id = 'creep-result';
    for (const [key,label] of [['height_mm','Height (mm)'],['area_mm2','Area (mm²)'],['duration_s','Hold (s)']]) {
      const input = element('input'), field = element('label',label);
      input.type = 'number'; input.min = '0'; input.step = 'any'; input.required = true;
      input.id = 'creep-'+key; input.value = Number.isFinite(hold[key]) ? hold[key] : '';
      input.oninput = () => {
        hold[key] = input.valueAsNumber;
        reading.replaceChildren(); save.hidden = true;
        run.disabled = Object.values(hold).some(v=>!(v>0));
      };
      field.append(input); row.append(field);
    }
    run.disabled = Object.values(hold).some(v=>!(v>0));
    run.onclick = ()=>submit('creep');
    row.append(run);
    output.append(element('p','Use the measured secondary rate at fixed stress. The dimensions describe your joint. This estimate excludes rupture and interface slip.'),row);
    if (!result) return;
    const {report,raw} = result, show = n=>Number(n.toPrecision(6));
    const movement = report.property.includes('shear') ? 'slip' : 'elongation';
    reading.textContent = show(report.stress_pa/1e6)+' MPa at '+show(report.temperature_k)+' K · '+
      show(report.strain)+' strain · '+show(report.displacement_m*1e6)+' µm '+movement+' · '+
      show(report.dissipation_j*1e6)+' µJ dissipated';
    save.id = 'creep-save';
    save.onclick = ()=>download(raw,'application/json',report.pack_id+'-hold.json');
    output.append(reading,save);
    reading.tabIndex = -1; reading.focus();
  }
  async function submit(query) {
    invalidate();
    const supplier = query==='supplier';
    const input = supplier ? {conductivity:Object.fromEntries(Object.entries(inputs).map(([key,el])=>
      [key,el.type==='number' ? el.value==='' ? null : el.valueAsNumber : el.value]))} : {id:menu.value};
    if (query && !supplier) input.request = request.value;
    if (query==='reflectance' || query==='cycle') input.observer = query;
    if (query==='creep') Object.assign(input,{observer:query},hold);
    form.inert = true; status.textContent = 'Reading the local material pack…';
    try {
      const res = await fetch('/api/materials',{method:'POST',signal,
        headers:{'Content-Type':'application/json','x-observatory-token':engine.token},body:JSON.stringify(input)});
      const data = await res.json();
      if (!res.ok) throw new Error(data.error);
      const report = JSON.parse(data.report), source = query ? data.source : report;
      if (supplier) Object.assign(input,{id:data.card.id,request:data.card.request});
      if (input.observer==='creep') {
        status.textContent = 'Secondary creep · '+source.pack_id;
        const back = element('button','View selected rate','text-button');
        back.onclick = ()=>submit(true);
        creepControls({report,raw:data.report});
        output.append(back);
        return;
      }
      if (input.observer==='cycle') {
        status.textContent = 'Magnetic cycle · '+source.pack_id;
        chart = showMagneticCycle(output,report);
        const save = element('button','Download cycle','button secondary'), back = element('button','View measured loss','text-button');
        save.id = 'cycle-save'; save.onclick=()=>download(data.report,'application/json',input.id+'-cycle.json');
        const csv = element('button','Measured and fitted · CSV','button secondary');
        csv.id = 'cycle-csv';
        csv.onclick = ()=>{
          const rows = ['sample_index,H_A_per_m,measured_B_T,fitted_B_T',...report.samples.map(sample=>sample.join(','))];
          download(rows.join('\n')+'\n','text/csv',input.id+'-cycle.csv');
        };
        back.onclick=()=>submit(true); output.append(save,csv,back);
        $('cycle-summary').scrollIntoView({block:'center'});
        return;
      }
      if (input.observer==='reflectance') {
        status.textContent = 'Reflection spectrum · '+source.pack_id;
        const save = element('button','Download spectrum','button secondary');
        save.id = 'reflection-save';
        save.onclick = ()=>download(data.report,'application/json',input.id+'-reflectance.json');
        const back = element('button','View optical constants','text-button');
        back.onclick = ()=>submit(true);
        output.append(reflectionTable(report,reflection),save,back);
        $('reflection-angle').focus();
        return;
      }
      const candidate = query ? report.candidates[0] : null;
      if (!supplier && points.hidden) offerPoints(source);
      if (!supplier && points.hidden) offerTemperatures(source);
      status.textContent = query ? 'Requested conditions · '+(candidate?.status ?? 'no matching pack') :
        source.properties.length+' reported properties and conditions';
      status.className = query && candidate?.status !== 'complete' ? 'error-text' : '';
      const save = element('button','Download report','button secondary');
      save.onclick = () => download(data.report,'application/json',input.id+'-report.json');
      const buttons = element('div',null,'system-file-row'); buttons.append(save);
      if (query) {
        const saveQuery = element('button','Download request','button secondary');
        saveQuery.onclick = () => download(input.request,'application/json',input.id+'.json');
        buttons.append(saveQuery);
        const requestData = JSON.parse(input.request);
        if (!candidate && source.family==='properties' && requestData.target==='materials')
          status.textContent = 'This source supplies properties. Set "target" to "properties" in the request and check again.';
        const slide = slidingPoint(report,requestData,source);
        if (slide) {
          const send = element('button',`Use μ = ${format(slide.mu,7)} at ${slide.load} N and ${slide.speed} m/s`,'button primary');
          send.id = 'material-to-sliding';
          send.onclick = async () => {
            systemSceneDialog();
            await openSystemExample('sliding_work');
            if (systemDraft.id!=='sliding_work' || !$('system-inputs')?.isConnected) return;
            try {
              const text = setSlidingPoint(systemDraft.text,slide);
              appliedSliding = {...slide,text};
              systemDraft.text = text;
              describeSystemDraft(); refreshSystemDialog();
              $('sliding-lookup').scrollIntoView({block:'center'});
            } catch (e) {notify(e.message,true);}
          };
          buttons.append(send);
        }
        const loss = sampleCoreLoss(report,requestData,source);
        if (loss) {
          const fit = source.properties.some(p=>p.property==='fitted-background-permeability' &&
            requestData.domain.axes.every(({name,value})=>{
              const a = p.lookup?.axes.find(x=>x.name===name);
              if (!a || a.lower_si!==a.upper_si) return false;
              const unit = ({'s^-1':'Hz','kg·s^-2·A^-1':'T','1':''})[a.unit];
              return unit!=null && value.replace(/\s+/g,'')===a.lower_si+unit;
            }));
          if (fit && source.observers?.includes('cycle')) {
            const replay = element('button','Replay fitted magnetic cycle','button secondary');
            replay.id = 'material-cycle'; replay.onclick = ()=>submit('cycle');
            buttons.append(replay);
          }
          const send = element('button',`Set calorimeter to ${format(1000*loss.watts,7)} mW`,'button primary');
          send.id = 'material-to-calorimeter';
          send.onclick = async () => {
            systemSceneDialog();
            await openSystemExample('steel_loss_calorimeter');
            if (systemDraft.id!=='steel_loss_calorimeter' || !$('system-inputs')?.isConnected) return;
            try {
              const text = setSamplePower(systemDraft.text,loss.watts);
              appliedLoss = {...loss,text};
              systemDraft.text = text;
              describeSystemDraft(); refreshSystemDialog();
              const field = $('system-field');
              field.value = 'sample · power_w'; field.dispatchEvent(new Event('change'));
              $('sample-lookup').scrollIntoView({block:'center'});
            } catch (e) {notify(e.message,true);}
          };
          buttons.append(send);
        }
        const point = couponProperties(report,requestData,source);
        if (point) {
          const send = element('button',`Set coupon properties and start at ${format(point.kelvin,7)} K`,'button primary');
          send.id = 'material-to-coupon';
          send.onclick = async () => {
            systemSceneDialog();
            await openSystemExample('thermal_coupon');
            if (systemDraft.id!=='thermal_coupon' || !$('system-inputs')?.isConnected) return;
            try {
              const text = setCouponProperties(systemDraft.text,point);
              appliedCoupon = {...point,text};
              systemDraft.text = text;
              describeSystemDraft(); refreshSystemDialog();
              $('coupon-lookup').scrollIntoView({block:'center'});
            } catch (e) {notify(e.message,true);}
          };
          buttons.append(send);
        }
        const choice = sectionConductivity(report,requestData,source);
        if (choice) {
          const stage = element('button','Use in a steady section…','button primary');
          stage.id = 'material-to-section';
          stage.onclick = async () => {
            offeredConductivity = choice;
            systemSceneDialog();
            if ($('section-lookup').hidden) await openSystemExample('insulation_slab');
            $('section-offer')?.scrollIntoView({block:'center'});
          };
          buttons.prepend(stage);
        }
      }
      if (supplier) {
        const {card} = data, line = source.properties[0];
        const {lower,upper,temperature} = input.conductivity;
        status.textContent = candidate?.status==='complete'
          ? materialReading(line.property,candidate.properties[0].lower_si,line.unit)+' at '+temperature+' K'
          : 'No usable value at '+temperature+' K. Declared range '+lower+' to '+upper+' K.';
        const spread = input.conductivity.uncertainty;
        const measurement = spread==null ? 'unstated' : '±'+spread+' W/(m·K), confidence level unspecified';
        output.append(element('code',source.pack_id),element('p',source.state+' · '+line.source),
          element('p',`${lower} to ${upper} K · Source uncertainty ${measurement}`));
        for (const [key,file] of [['manifest','manifest.tsv'],['properties','properties.tsv'],['pack',input.id+'.fsmcdpk']]) {
          const link = element('button',key==='pack' ? 'Download private pack' : file,'button secondary');
          link.id = 'supplier-save-'+key;
          link.onclick = ()=>key==='pack'
            ? download(Uint8Array.from(atob(card.pack),c=>c.charCodeAt(0)),'application/octet-stream',file)
            : download(card[key],'text/tab-separated-values',file);
          buttons.append(link);
        }
      } else output.append(element('code',source.pack_id));
      output.append(buttons);
      if (source.family==='interface') {
        // Older CLI source reports omit the pair. Label the example or the
        // submitted request as such, especially when discovery found no match.
        const q = query ? JSON.parse(input.request) : JSON.parse(examples[input.id] ?? 'null');
        const pair = source.interface_target ?? q?.target;
        if (query && !candidate && q.target?.surface_a)
          status.textContent = 'No matching surface pair. Check both material states and their order.';
        if (pair?.surface_a && pair.surface_b) {
          const details = element('details');
          const title = source.interface_target ? 'Source' : query ? 'Requested' : 'Example';
          details.append(element('summary',title+' pair · '+pair.surface_a.chemistry+' → '+pair.surface_b.chemistry));
          for (const [side,texture] of [['a',source.texture_a],['b',source.texture_b]]) {
            const state = pair['surface_'+side];
            details.append(element('p',[side.toUpperCase()+' · '+state.chemistry+' rev '+state.revision,
              state.phase,state.process,texture].filter(Boolean).join(' · ')));
          }
          const context = [source.medium,source.third_body,source.environment,source.history].filter(Boolean);
          if (context.length) details.append(element('p',context.join(' · ')));
          output.append(details);
        } else {
          output.append(element('p','Rebuild the CLI to select both surface states from this source.'));
        }
        if (q?.domain?.axes?.some(a=>a.kind==='legacy'))
          output.append(element('p','Legacy coordinates use SI values. Discovery cannot verify their source units.','small muted'));
      }
      if (!query) chart = showMaterialCurves(output,source,usePoint);
      const properties = query ? candidate?.properties ?? [] : source.properties;
      if (candidate?.status==='complete' && report.domain==='local-state' && source.observers?.includes('creep') &&
          properties.length===1 && /^secondary-(shear|tensile)-creep-strain-rate$/.test(properties[0].name)) {
        creepControls();
      }
      const spectrum = materialSpectrum(candidate);
      if (spectrum) output.append(spectrum);
      if (spectrum && report.domain==='local-state' && source.observers?.includes('reflectance')) {
        const reflect = element('button','Compute reflectance by angle','button primary');
        reflect.id = 'material-reflect';
        reflect.onclick = ()=>submit('reflectance');
        spectrum.before(reflect);
      }
      function propertyRow(p) {
        const row = element('details'), label = p.name ?? p.property;
        const unit = p.unit ?? source.properties.find(s=>s.property===label)?.unit ?? 'SI';
        const raw = query ? p.lower_si : p.value;
        const reading = p.upper_si == null ? materialReading(label,raw,unit)
          : materialReading(label,raw,unit)+' – '+materialReading(label,p.upper_si,unit);
        const displayed = query && p.status !== 'supported' ? p.status : reading;
        const assumed = label === 'young-modulus' && (query
          ? JSON.parse(input.request).domain?.axes?.some(a=>a.name==='elastic-modulus-assumed' && Number(a.value)===1)
          : p.conditions.includes('elastic-modulus-assumed = 1'));
        let basis = '';
        // Ribeiro reports the minimum, the certificate and the lab tests under the same property.
        if (source.pack_id==='steel-a36-plate-12mm-ribeiro2023' && (!query || p.status==='supported')) {
          const axes = query ? JSON.parse(input.request).domain.axes : p.lookup?.axes;
          const at = key => {
            const axis = axes?.find(a=>a.name===key);
            return Number(query ? axis?.value : axis?.lower_si);
          };
          basis = at('engineering-reference-model')===1 ? 'Model' :
            new Map([[1,'Specification minimum'],[2,'Mill certificate'],[3,'Four coupons']]).get(at('source-strength-basis')) ?? '';
        }
        const title = label==='tensile-proof-stress-0p2-percent-offset' ? 'Proof stress at 0.2% offset' :
          label.replace(/[-_]/g,' ').replace(/ cov$/, ' coefficient of variation');
        const summary = element('summary',(basis ? basis+' · ' : '')+title+(assumed ? ' (assumed)' : '')+' · ');
        summary.append(element('strong',displayed));
        const variation = p.product_variation;
        const amount = v => materialReading(label,v,unit);
        if (Number.isFinite(variation?.tolerance_si)) {
          summary.append(' · supplier tolerance ±'+amount(variation.tolerance_si));
        }
        row.append(summary);
        if (raw != null) row.append(element('code',label+' · '+raw+(p.upper_si==null?'':' – '+p.upper_si)+' '+unit));
        if (!query) {
          row.append(element('p',p.conditions));
          const q = sourcePoint(source,p);
          if (q) {
            const use = element('button',p.curve ? 'Use first point' : 'Use these conditions','button secondary');
            use.onclick = ()=>usePoint(q);
            row.append(use);
            const pair = couponRequest(source,p);
            if (pair) {
              const both = element('button','Include volume heat capacity','button secondary');
              both.onclick = ()=>usePoint(pair);
              row.append(both);
            }
          }
        }
        if (p.uncertainty) row.append(element('p','Source uncertainty · '+p.uncertainty));
        if (variation === null) row.append(element('p','Product variation · not stated'));
        if (Number.isFinite(variation?.standard_deviation_si)) {
          const batches = variation.batch_scope === 'several-batches' ? 'several batches' : 'one batch';
          row.append(element('p','Standard deviation · '+amount(variation.standard_deviation_si)
            +' across '+variation.specimens+' specimens from '+batches));
        }
        if (Number.isFinite(variation?.minimum_si)) row.append(element('p','Guaranteed minimum · '+amount(variation.minimum_si)));
        if (Number.isFinite(variation?.maximum_si)) row.append(element('p','Guaranteed maximum · '+amount(variation.maximum_si)));
        if (p.detail) row.append(element('p',p.detail.includes('NoClaimInDomain')
          ? supplier ? 'Check a temperature inside the declared interval.' :
            'No data at these conditions. Choose View source to compare the reported conditions.' : p.detail));
        if (p.undeclared_axes?.length) row.append(element('p','Undeclared axes · '+p.undeclared_axes.join(', ')));
        if (p.source) row.append(element('p',p.source));
        if (p.claim) row.append(element('code',p.claim));
        return row;
      }
      const more = element('button',null,'button secondary');
      let shown = 0;
      output.append(more);
      more.onclick = () => {
        const batch = properties.slice(shown,shown+60);
        more.before(...batch.map(propertyRow));
        shown += batch.length;
        more.hidden = shown===properties.length;
        more.textContent = 'Show more · '+shown+' of '+properties.length;
      };
      more.onclick();
      if (query && report.unknown_properties?.length) output.append(element('p','Unknown properties · '+report.unknown_properties.join(', ')));
      output.append(element('p',source.terms));
    } catch (e) {status.className='error-text'; status.textContent=e.message;}
    finally {
      form.inert=false;
      if (supplier && form.isConnected) status.scrollIntoView({block:'center'});
    }
  }
  inspect.onclick = () => submit(false); run.onclick = () => submit(true);
  filter(); search.focus();
}

function systemSceneDialog() {
  if (importing || systemLoading) return notify('Finish reading or selecting the current file first.');
  const box = modal('Run system scene');
  const exampleLabel = element('label', 'System example'); exampleLabel.htmlFor = 'system-example';
  const examples = element('select'); examples.id = 'system-example';
  examples.append(new Option('My scene · file or pasted JSON', ''));
  for (const [id,{title}] of Object.entries(STEADY_EXAMPLES)) examples.append(new Option(title,id));
  for (const [id,title] of Object.entries(PIPE_EXAMPLES)) examples.append(new Option(title,id));
  for (const [id,title] of Object.entries(SYSTEM_EXAMPLES)) examples.append(new Option(title, id));
  examples.addEventListener('change', () => openSystemExample(examples.value));
  box.append(exampleLabel, examples, element('p', 'Each example keeps its own edits while this page is open.', 'small muted'));
  const pan = element('p','The model uses one eighth of a water pan. Change all three air temperatures together. Choose the interval starting at 0 s for the warmest node, or 200 s for face means and heat rates per eighth. The coldest node depends strongly on mesh size. No freezing or food safety prediction.','small');
  pan.id = 'pan-note'; box.append(pan);
  const trace = element('p','Edit the drive current at 0 s. It switches off at 2.5 s. Plot trace.temperature_k for heating and cooling. Only the copper stores heat. The PC1 board, adhesive and joint use fixed properties.','small');
  trace.id = 'trace-note'; box.append(trace);
  const combustion = element('p','Try a later spark by changing burn_start to −5°. After the run, choose View native channels, then Final readings to inspect NO by crank angle. The emissions estimate is ungraded and does not drive the shaft.','small');
  combustion.id = 'combustion-note'; box.append(combustion);
  box.append(element('p', 'Use explicit units for system v1. Use SI numbers for v0, pipe waves and steady examples.'));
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
  save.addEventListener('click', () => {
    if ($('system-inputs').commit()) download(systemDraft.text, 'application/json', 'scene.json');
  });
  controls.append(pick, save, name, file);
  const label = element('label', 'Scene JSON'); label.htmlFor = 'system-scene-text';
  const editor = element('textarea'); editor.id = 'system-scene-text'; editor.rows = 12; editor.spellcheck = false;
  editor.maxLength = SYSTEM_LIMITS.bytes;
  editor.setAttribute('aria-describedby', 'system-notice');
  editor.placeholder = 'Open or paste a system v1, v0 or plane-section.v1 JSON scene.';
  editor.addEventListener('input', () => {
    systemDraft.recording = null;
    systemDraft.text = editor.value; systemDraft.notice = 'Draft edited. Running validates the complete scene before execution.';
    systemDraft.error = false; refreshSystemDialog();
  });
  editor.addEventListener('change', () => {if (systemDraft.text.trim()) describeSystemDraft(); refreshSystemDialog();});
  const notice = element('p'); notice.id = 'system-notice'; notice.setAttribute('role', 'status');
  const record = element('button', 'Use step as recording interval', 'button secondary'); record.id = 'system-record';
  record.addEventListener('click', () => {
    if (!systemDraft.recording) return;
    systemDraft.text = systemDraft.recording;
    describeSystemDraft(); refreshSystemDialog();
    editor.focus(); editor.setSelectionRange(0,0); editor.scrollTop = 0;
  });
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
  const panel = element('div'); panel.id = 'section-result';
  const hint = element('p', 'The full report includes the native ledger, final states and every reported channel. It stays available here if you dismiss channel selection. Export it to keep a durable copy.');
  hint.id = 'system-channel-hint';
  completed.append(element('h3', 'Completed native report'), completedName, panel, hint, reportActions);
  const details = element('details', null, 'system-support'); details.append(element('summary', 'Supported scenes and local limits'),
    element('p', 'Use mechanical, electrical, thermal, control, gas or hydraulic elements. This runner includes the material, contact and nitrogen files used by the system examples. Use the native CLI for other packs.'),
    element('p', 'Steady sections allow 64 materials, 64 regions, 256 segments and 256 probes. The local limit is 32,768 cells and 5,000 iterations. For a faster draft increase the maximum mesh spacing. Review conductivity source notes after editing.'),
    element('p', 'Download scene JSON to save your input. Reopen it here to reuse the bundled files. For a standalone run, keep the referenced folders from examples/system beside your JSON.'),
    element('p', `Limits: 1 MiB scene, ${SYSTEM_LIMITS.elements} elements, ${SYSTEM_LIMITS.connections} connections, ${SYSTEM_LIMITS.steps.toLocaleString()} planned steps, ${SYSTEM_LIMITS.samples.toLocaleString()} samples and ${SYSTEM_LIMITS.sampledValues.toLocaleString()} recorded values. Execution is limited to 60 seconds. Set sample_every in v1 or sample_every_s in v0 to control recorded output.`),
    element('p', 'Supported element kinds:'), element('code', SYSTEM_KINDS.join(', ')),
    element('p', 'The native kernel checks the physical model. Only an explicit draft edit changes the recording interval. Drafts and unselected reports remain available for this page session.'));
  const wall = element('details',null,'system-completed'); wall.id = 'wall-study';
  box.append(controls, systemInputControls(), notice, record, engineState, setup, run, cancel, valveComparison(), wall, completed, label, editor, details);
  refreshSystemDialog(); void status();
}
const uncertaintyResults = new Map(), geometryResults = new Map();
function geometryLength(study, metres) {
  if (study.loads) return format(metres, 9) + ' N/m';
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
    const inputs = study.loads
      ? 'Try eight springs from 100 to 12,000 N/m at both 10 and 25 N. Keep peak velocity at or below 0.4 m/s and minimize the larger position error. Replay the selected spring at its binding load.'
      : design ? `Search from ${geometryLength(study, study.lower)} to ${geometryLength(study, study.upper)}. Replay the selected geometry in a new native solve.` : study.inputs;
    const actions = element('div', null, 'system-file-row');
    actions.append(run);
    box.replaceChildren(element('h3', study.title + ' · ' + (study.loads ? 'two loads' : kind)), element('p', inputs),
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
  const method = study.loads ? 'Latin hypercube' : r.solver_used === 'fs-dfo-nelder-mead' ? 'Nelder–Mead' : 'Adjoint';
  const stop = {'dfo-evaluation-limit':'Evaluation limit reached', 'dfo-simplex-small':'Search interval narrowed to tolerance',
    'kkt-converged':'Optimality tolerance met', 'doe-sweep-complete':'Sampling complete'}[r.stop_reason] ?? r.stop_reason;
  const row = element('div', null, 'system-file-row');
  const view = element('button', 'View replay', 'small-button');
  if (study.loads) view.textContent = `View ${study.loads[r.best_design.worst_scenario]} N replay`;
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
  } else if (!study.loads) {
    out.append(element('p', `Target ${r.objective_target} ${study.unit} · replay ${format(achieved, 10)} ${study.unit} · absolute gap ${format(Math.abs(achieved - r.objective_target), 5)} ${study.unit}`));
  }
  if (study.loads) {
    const c = r.constraints[0];
    const results = r.best_design.scenario_results.map(s =>
      `${study.loads[s.name]} N → ${format(1000*s.raw_objective_qoi, 7)} mm`);
    out.append(element('strong', `Target ${format(1000*r.objective_target, 7)} mm at 50 ms`),
      element('p', results.join(' · ')),
      element('p', `Peak velocity ${format(c.value, 6)} m/s (limit ${c.limit} m/s). Uncertainty assessment · ${c.robust_status}.`),
      element('p', 'Best of eight sampled springs. Only the two declared loads were tested.'));
  }
  if (study.stat === 'beat-frequency')
    out.append(element('p', `About ${Math.round(achieved * 7200)} beats per hour, counting two beats per cycle of the free balance. The replay shows the angle in radians.`));
  out.append(
    element('p', `${method} · ${r.evaluations_used}/${study.evaluations} evaluations · ${stop}`),
    element('p', req ? `Assembly requirement · ${req.id} · ${req.relation} ${req.limit} ${req.unit} · ${req.outcome}`
      : 'Assembly requirement unavailable.'), row);
  if (study.loads) {
    showDesignRanking(out, r, study.loads);
    const rank = element('select'); rank.id = 'spring-choice';
    for (const sample of r.doe_ranking)
      rank.add(new Option(`Rank ${sample.rank} · ${geometryLength(study, sample.x[0])}`, sample.rank));
    const pick = element('label', 'Inspect a sampled spring'); pick.htmlFor = rank.id;
    const buttons = element('div', null, 'system-file-row');
    for (const [scenario, force] of Object.entries(study.loads)) {
      const edit = element('button', `Open at ${force} N`, 'small-button');
      edit.onclick = () => {
        const p = r.doe_ranking[rank.selectedIndex];
        const source = springTrial(assemblyDraft.baseSource, p.x[0], scenario);
        openAssemblyDraft('forced_oscillator', source, 'transient',
          {label:`Rank ${p.rank} · ${force} N`, studyTarget:r.objective_target});
      };
      buttons.append(edit);
    }
    out.append(pick, rank, buttons, element('p', 'Open a trial in the assembly editor to run or save it. Reset the assembly to return to this ranking.', 'small muted'));
  }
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

const panScenes = new Map([
  ['fpt2013_tomato_sauce_3in_walkin_refrigerator','refrigerated_pan'],
  ['fpt2013_tomato_sauce_3in_walkin_freezer','freezer_pan'],
]);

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
  $('pan-cooling').hidden = !panScenes.has(entry.id);
  $('pan-cooling').disabled = blocked || assemblyDraft.loading;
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
  $('assembly-include-report').disabled = $('assembly-run').disabled;
  refreshGalleryStudy(entry, modified, editor.disabled, 'geometry');
  refreshGalleryStudy(entry, modified, editor.disabled, 'uncertainty');
  const browserAvailable = engine.wasm_ready && assemblyDraft.analysis === 'transient' && !entry.nativeReason;
  $('assembly-browser').disabled = editor.disabled || !browserAvailable;
  const preferBrowser = !engine.system_ready && browserAvailable;
  $('assembly-browser').className = preferBrowser ? 'button primary' : 'button secondary';
  $('assembly-run').className = preferBrowser ? 'button secondary' : 'button primary';
  $('assembly-cancel').hidden = !job;
  $('assembly-engine-state').textContent = job ? 'An experiment is running. You can close this dialog and return while it completes.'
    : entry.nativeReason ? entry.nativeReason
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
    updateView(); persist();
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
let lastTruss;
function trussDialog() {
  if (job || importing || systemLoading) return notify('Finish the current run or import first.');
  const box = modal('Design a cantilever truss'), status = element('p'), out = element('div');
  const row = element('form',null,'system-file-row'), load = element('input');
  const back = element('button','Back to assemblies','text-button');
  back.onclick = assemblyDialog;
  const label = element('label','Downward tip load (kN)'); label.htmlFor = 'truss-load';
  Object.assign(load,{id:label.htmlFor,type:'number',required:true,min:1,max:200,step:'any',value:lastTruss?.loadKn ?? 100});
  const pull = element('input'), extra = element('label','Separate pull (kN)');
  extra.htmlFor='truss-pull';
  Object.assign(pull,{id:extra.htmlFor,type:'number',min:0,max:200,step:'any',placeholder:'None',value:lastTruss?.pullKn || ''});
  const go = element('button','Find lightest layout','button primary'), stop = element('button','Cancel','button danger');
  go.id='truss-run'; stop.type='button'; stop.id='truss-cancel'; stop.hidden=true;
  status.setAttribute('role','status'); out.id='truss-result';
  row.append(label,load,extra,pull,go,stop);
  box.append(back,element('p','A36 steel reference · 2 m span · 1 m deep · 0.5 m grid. Both left corners are pinned. Apply 1–200 kN down at the centre of the right edge. Optionally size for a separate horizontal pull to the right, up to 200 kN at the same point.'),row,status,out);
  if (!engine.system_ready) {
    go.disabled=true; status.textContent='This study needs the local FrankenSim CLI.';
    box.append(element('code',SYSTEM_BUILD)); return;
  }
  const cases = ({loadKn,pullKn})=>loadKn+' kN down'+(pullKn ? ' or '+pullKn+' kN pull' : '');
  function show({loadKn,pullKn,data},previous) {
    const r = JSON.parse(data.report), w = r.weights, elastic = r.elastic_check;
    const mass = w.elastic_sized_mass_kg;
    const drawing = element('img');
    drawing.src = 'data:image/svg+xml;charset=utf-8,'+encodeURIComponent(data.drawing);
    const names = cases({loadKn,pullKn});
    drawing.alt = `${r.members.length} tube members at ${names}. Blue indicates tension and red compression.`;
    out.replaceChildren(element('strong',`${format(mass,6)} kg in ${r.members.length} tubes at ${names}`,'section-peak'));
    if (previous && cases(previous)!==names) {
      const old = JSON.parse(previous.data.report).weights.elastic_sized_mass_kg;
      out.append(element('p',`${mass>=old?'+':''}${format(mass-old,5)} kg from ${format(old,6)} kg at ${cases(previous)}.`));
    }
    let bounds = 'No certified floor. '+(w.proof_unproven_reason ?? '');
    if (w.proof_status==='proven' && Number.isFinite(w.proven_floor_kg)) {
      bounds = Number.isFinite(w.proven_ceiling_kg) && w.proven_ceiling_kg>=w.proven_floor_kg
        ? `Proven interval ${w.proven_floor_kg} to ${w.proven_ceiling_kg} kg.`
        : `Proven floor ${w.proven_floor_kg} kg. No verified upper bound reported.`;
    }
    out.append(element('p',`Ideal estimate ${format(w.ideal_plastic_mass_kg,6)} kg on this grid. ${bounds}`),
      element('p',`Relative force imbalance ${r.solver.plastic_eq_residual.toExponential(2)}. A numerical estimate can fall outside the proven bounds.`,'small muted'),
      drawing,element('p',`Blue in tension · red in compression. Selected from ${r.grid.candidate_bars} possible bars.`,'small'),
      element('p',`Catalogue sizes ${format(w.plastic_sized_mass_kg,6)} kg. Elastic load redistribution adds ${format(w.elastic_redistribution_mass_kg,5)} kg. Peak utilization ${format(elastic.max_stress_utilization*100,4)}% in stress and ${format(elastic.max_buckling_utilization*100,4)}% in Euler buckling.`));
    const downloads = element('div',null,'system-file-row');
    if (pullKn) {
      const peak = i=>format(Math.max(...r.members.map(m=>Math.abs(m.elastic_stresses_pa[i])))/1e6,6);
      out.append(element('p',`Peak axial stress · ${peak(0)} MPa down, ${peak(1)} MPa in pull. The arrow shows the downward case. Each bar uses the colour of its largest force magnitude. The exported frame checks the ${data.governing==='tip-down' ? 'downward' : 'pull'} case only.`));
    }
    function save(label,key,ext,mime='application/json') {
      const button = element('button',label,'button secondary');
      button.id = 'truss-save-'+key;
      const prefix = 'truss-'+loadKn+'kN'+(pullKn ? '-pull'+pullKn+'kN' : '');
      button.onclick = ()=>download(data[key],mime,`${prefix}-${key}.${ext}`);
      downloads.append(button);
    }
    if (data.replay) {
      const frame = readAnalysisReport(data.replay,'Sized cantilever');
      const peak = name=>frame.analysis.probes.find(p=>p.name===name && p.count>0);
      const pressure = p=>p.unit==='Pa' || p.unit==='kg·m^-1·s^-2' ? format(p.peak/1e6,6)+' MPa' : format(p.peak,6)+' '+p.unit;
      const combined = peak('peak-combined-stress'), motion = peak('peak-displacement');
      const check = frame.budget?.requirements.find(r=>r.id==='elastic-stress-within-limit');
      const readings = ['peak axial stress '+pressure(peak('peak-axial-stress'))];
      if (combined) readings.push('combined stress '+pressure(combined));
      if (motion?.unit==='m') readings.push('displacement '+format(motion.peak*1000,6)+' mm');
      out.append(element('p','Frame replay · '+readings.join(' · ')));
      let verdict = 'Axial stress requirement · '+(check?.outcome ?? 'no verdict')+'.';
      if (check?.unmeasured_terms.length) {
        if (check.unit==='Pa' && check.nominal_margin>0)
          verdict += ` Nominal margin ${format(check.nominal_margin/1e6,5)} MPa.`;
        verdict += ' Unmeasured terms include '+check.unmeasured_terms.map(t=>t.replaceAll('-',' ')).join(', ')+'.';
      }
      out.append(element('p',verdict));
      save('Frame report','replay','json');
    } else {
      const error = element('details');
      error.append(element('summary','Frame replay failed · show details'),element('p',data.frameError));
      out.append(error);
    }
    out.append(element('p','The mass bound excludes sizing and buckling. Bending and buckling use each tube area with a common inner-to-outer diameter ratio of 0.85. The model omits connections, self-weight, lateral bracing and local wall buckling. Scoping estimate only.','small muted'));
    save('Study','source','fsim','text/plain'); save('Report','report','json');
    save('Drawing','drawing','svg','image/svg+xml'); save('Cut list','cuts','csv','text/csv');
    save('Sized frame','assembly','fsim','text/plain');
    const table = element('table',null,'evidence-table'), head = table.createTHead().insertRow();
    head.append(...['Tube','mm','Count','kg'].map(x=>element('th',x)));
    const body = table.createTBody();
    for (const cut of r.cut_list) {
      const row = body.insertRow();
      for (const value of [cut.section,format(cut.length_m*1000,6),cut.quantity,format(cut.subtotal_mass_kg,5)])
        row.insertCell().textContent = value;
    }
    out.append(downloads,element('h3','Cut list · lengths between nodes'),table);
  }
  if (lastTruss) show(lastTruss);
  const inputs = ()=>({loadKn:load.valueAsNumber,pullKn:pull.valueAsNumber || 0});
  row.oninput = ()=>{status.textContent = lastTruss && cases(lastTruss)!==cases(inputs()) ? 'Load changed. The previous result is still shown.' : '';};
  row.onsubmit = async event=>{
    event.preventDefault(); if (job) return;
    const loads = inputs(), controller = new AbortController(), {signal} = controller;
    job=controller; load.disabled=pull.disabled=back.disabled=go.disabled=true; stop.hidden=false;
    stop.onclick = ()=>controller.abort();
    $('dialog').addEventListener('close',()=>{if (!$('dialog').open || !row.isConnected) controller.abort();},{signal});
    status.textContent = `Finding the layout and checking the sized frame at ${cases(loads)}…`;
    const timer = setTimeout(()=>controller.abort('timeout'),65000);
    try {
      const res = await fetch('/api/truss',{method:'POST',signal,body:JSON.stringify(loads),
        headers:{'Content-Type':'application/json','x-observatory-token':engine.token}});
      const data = await res.json();
      if (!res.ok) throw new Error(data.error);
      show({...loads,data},lastTruss);
      lastTruss={...loads,data}; status.textContent='';
    } catch (e) {
      status.textContent = signal.aborted ? signal.reason==='timeout' ? 'Study timed out.' : 'Study cancelled.' : e.message;
    } finally {
      clearTimeout(timer); controller.abort(); job=null; load.disabled=pull.disabled=back.disabled=go.disabled=false; stop.hidden=true;
    }
  };
}

function assemblyDialog() {
  if (importing || systemLoading) return notify('Finish reading or selecting the current file first.');
  const box = modal('Run canonical .fsim assembly');
  const truss = element('button','Design a cantilever truss…','text-button');
  truss.id='truss-open'; truss.onclick=trussDialog; box.append(truss);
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
  const pan = element('button','Open separate pan cooling scene','button secondary');
  pan.id = 'pan-cooling';
  pan.onclick = () => {
    const id = panScenes.get(assemblyDraft.id);
    if (id) {systemSceneDialog(); void openSystemExample(id);}
  };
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
  addEdit('a500_tubes','Use static equilibrium','static bending',
    'Both tubes solve equilibrium at each load. The clock now records load steps. It does not describe vibration.',
    staticTubes).id = 'tubes-static';
  addEdit('insulation_panels', 'Apply exposure tests', 'after conditioning',
    'PUR aged for 21 days at 70 °C. XPS spent 28 days immersed, then went through 300 freeze–thaw cycles. Cellulose uses the 50% RH fit at 62 kg/m³. Run to compare against the original.',
    conditionInsulation).id = 'insulation-condition';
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
  const include = element('label', null, 'assembly-report-option');
  const report = element('input'); report.type = 'checkbox'; report.id = 'assembly-include-report';
  include.append(report, 'Include engineering report with native analysis (HTML and JSON)');
  const uncertainty = element('section', null, 'system-completed'); uncertainty.id = 'assembly-uncertainty';
  const geometry = element('section', null, 'system-completed'); geometry.id = 'assembly-geometry';
  box.append(grid, summary, pan, row, srcLabel, editor, notice, engineState, include, actions, setup, geometry, uncertainty, details);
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
  const {snapshot, controls} = await solveInBrowser({id, source:selected, title, probe:design.probe}, signal, progress);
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
      selectRun(selected);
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
      const probe = original.snapshot.traces.series[0].label;
      const {snapshot, controls} = await solveInBrowser({id, source, title, probe}, controller.signal, progress);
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
      selectRun(selected);
      notify(closest == null ? 'No trial meets the limit. Showing the original.' : 'Showing the closest qualifying trial.');
      return;
    }
    const [half, fine] = results;
    const rows = stepDifferences(original.snapshot, half.snapshot, fine.snapshot);
    fine.refinement = {steps:[variants[0].dt * 2, variants[0].dt, variants[1].dt], rows};
    runs = [fine, half, original, ...runs.filter(r => r !== original)].slice(0, 8);
    baseline = half; job = null;
    selectRun(fine);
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
  if (browser && entry.nativeReason) return;
  if (!browser && !study && $('assembly-include-report')?.checked) payload.includeReport = true;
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
    let snapshot, companion, controls, engineering, exportError;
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
      ({snapshot, companion, controls} = await solveInBrowser({id, source, title}, controller.signal));
    } else {
      const res = await fetch('/api/assembly/run', {method: 'POST', headers: {'Content-Type': 'application/json', 'x-observatory-token': engine.token},
        body: JSON.stringify(payload), signal: controller.signal});
      const data = await res.json(); if (!res.ok) throw new Error(data.error || 'Native assembly execution failed.');
      snapshot = readAnalysisReport(data.report, title);
      if (payload.includeReport) {
        if (data.engineering?.run && data.engineering.run === snapshot.metadata?.run) engineering = data.engineering;
        else exportError = data.exportError || 'The local server did not supply the engineering report.';
      }
    }
    controller.signal.throwIfAborted();
    // Validate both grids before publishing either. They came from one solve.
    const primary = prepareRun(snapshot, origin, {controls});
    // Attach downloads only to this live result, never to imported JSON.
    if (engineering) primary.engineering = engineering;
    if (exportError) primary.exportError = exportError;
    const fields = companion && prepareRun(companion, origin, {controls});
    job = null;
    if (fields) runs.unshift(fields);
    showRun(primary);
    assemblyDraft.notice = `Completed ${entry.id} (${analysis}) in ${((performance.now() - start) / 1000).toFixed(2)} s wall time.`;
    if (fields) assemblyDraft.notice += ' Open Fields in the run library for the chamber readings.';
    if (engineering) assemblyDraft.notice += ' Select Engineering report to download the files.';
    if (exportError) assemblyDraft.notice += ' Report export failed. See Evidence for details.';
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
async function runSystemScene(mode,trial) {
  const study = mode==='study';
  if (job || importing || systemLoading) return;
  if (!trial && !$('system-inputs').commit()) return;
  if (!trial && !describeSystemDraft()) {refreshSystemDialog(); return notify(systemDraft.notice, true);}
  await status(); if (job || importing || systemLoading) return;
  if (!engine.system_ready) {systemDraft.notice = 'Build the native system engine, then refresh its status.'; systemDraft.error = true; refreshSystemDialog(); return;}
  // Keep the authored text intact; the companion validates and serializes its own input copy.
  if (!trial && !describeSystemDraft()) {refreshSystemDialog(); return notify(systemDraft.notice, true);}
  if (trial && (trial.saved!==wallResult || systemDraft.id!=='layered_wall')) return;
  if (study && systemDraft.id!=='layered_wall') return;
  if (study && $('wall-run')?.disabled) return;
  const plan = study ? wallStudyPlan(wallPlan,wallRanges) : null;
  const draftText = systemDraft.text;
  const sourceName = trial ? 'Wall trial '+(trial.index+1) : systemDraft.name;
  stopAudio(); const controller = new AbortController(); job = controller;
  $('cancel').hidden = false; $('parameters').disabled = true; document.body.classList.add('busy'); syncRunControls(); library();
  const start = performance.now(); let completed = false;
  const ticker = setInterval(() => {$('activity').textContent = `Native system running · ${((performance.now() - start) / 1000).toFixed(1)} s elapsed · no partial result published`;}, 250);
  const timeout = setTimeout(() => controller.abort('client-timeout'), 65000);
  try {
    const submit = async scene=>{
      const res = await fetch('/api/system/run', {method:'POST', headers:{'Content-Type':'application/json','x-observatory-token':engine.token},
        body:JSON.stringify({scene,study:study?'layered_wall':undefined,ranges:plan?.inputs.map(x=>x.uniform)}),signal:controller.signal});
      const data=await res.json();
      if (!res.ok) throw new Error(data.error || 'Native system execution failed.');
      controller.signal.throwIfAborted();
      return data;
    };
    if (mode==='valves') {
      const valve=$('system-inputs').valve, input=$('valve-times').value;
      const original=Number(valve.token), duration=JSON.parse(draftText).duration_s;
      const times=[original,...trialValues(input,original)].sort((a,b)=>a-b);
      if (times[0]<0 || times.at(-1)>duration) throw new Error(`All closures must fit within 0 to ${duration} s.`);
      const cases=[];
      for (const seconds of times) {
        const scene=seconds===original ? draftText : changeSystemInput(draftText,valve,seconds);
        const {report}=await submit(scene);
        const parsed=JSON.parse(scene), r=readSystemReport(report,parsed);
        cases.push({scene,report,seconds,name:pipeRunName(parsed,sourceName),pressure_limit_pa:r.pressure_limit_pa,
          peak_pressure_pa:r.peak_pressure_pa,peak_pressure_time_s:r.peak_pressure_time_s,peak_pressure_position_m:r.peak_pressure_position_m,
          min_pressure_pa:r.min_pressure_pa,within_pressure_limit:r.within_pressure_limit,cavitation_detected:r.cavitation_detected});
      }
      systemDraft.valves={source:draftText,input,cases};
      systemDraft.notice=`Compared ${cases.length} closing times over ${duration} s. The draft is unchanged.`;
      systemDraft.error=false;
      return;
    }
    const sourceText = trial ? wallTrial(trial.saved.scene,trial.saved.result,trial.index) : draftText;
    const data=await submit(sourceText);
    if (study) {
      const result = readWallStudy(data.report,plan);
      wallResult = {report:data.report,result,scene:sourceText,plan};
      systemDraft.notice = `Sensitivity study completed · ${result.samples_evaluated} solves. Select a probe below.`;
      systemDraft.error = false;
      return;
    }
    const scene = JSON.parse(sourceText), result = readSystemReport(data.report,scene);
    const section = scene.schema === SECTION ? result : null;
    const board = scene.schema === LAYERS ? result : null;
    const differences = trial && wallReplayDifferences(trial.saved.result,trial.index,section);
    const name=scene.schema===PIPE_WAVE ? pipeRunName(scene,sourceName) : sourceName;
    systemDraft.completed = {report:data.report,name,scene:sourceText,section,board,differences}; completed = true;
    systemDraft.notice = `Native report completed in ${((performance.now() - start) / 1000).toFixed(2)} s wall time. ` +
      (section || board ? 'Steady readings are ready below.' : 'Choose channels to inspect, or export the full report.');
    systemDraft.error = false;
  } catch (error) {
    systemDraft.notice = controller.signal.aborted ? (controller.signal.reason === 'client-timeout' ? 'Execution timed out. Previous results and draft retained.' : 'Experiment cancelled. Previous results and draft retained.')
      : `${error.message} Previous results and draft retained.`;
    systemDraft.error = true; notify(systemDraft.notice, true);
  } finally {
    clearTimeout(timeout); clearInterval(ticker); job = null; $('cancel').hidden = true; $('parameters').disabled = false;
    document.body.classList.remove('busy'); await status(); library();
    if (study && !systemDraft.error) $('wall-probe')?.focus();
  }
  if (completed && (systemDraft.completed.section || systemDraft.completed.board)) $('system-completed')?.scrollIntoView({block:'start'});
  else if (completed) await selectSystemChannels();
}
async function selectSystemChannels(run = null) {
  const result = run ? {report:run.systemReport, scene:run.systemScene, name:run.snapshot.title} : systemDraft.completed;
  if (!result || job || importing || systemLoading) return;
  const origin = run?.origin ?? 'Local engine', native = origin === 'Local engine';
  importing = true; syncRunControls();
  try {
    const report = readSystemReport(result.report);
    const file = {name: 'native-system-report.json', size: new TextEncoder().encode(result.report).length, text: async () => result.report};
    const snapshot = await readImport([file], {chooseChannels: channels => chooseChannels(channels, {native})});
    if (snapshot == null) {
      if (run) return;
      systemDraft.notice = 'Completed report retained. Reopen Run system scene to choose channels or export the full native report.';
      systemDraft.error = false; notify(systemDraft.notice); return;
    }
    snapshot.title = result.name;
    if (native && report.schema!==PIPE_WAVE) snapshot.source.material = 'Authored parameters from the submitted system scene.';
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
  box.append(element('h3', 'Inspect assembly results'), element('p', 'Run a gallery assembly or import an assembly-probe-series report or the JSON from frankensim --json explain <run-id> <ledger>. Inspect modal frequencies and damping, stationary quantities, timed probe readings and harmonic magnitude and phase. Click a plot to select a reading or use the arrow keys to step through the rows. Reports without a clock or frequencies keep their original row order. Export source report preserves the complete original input.'));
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
function showEngineering(report, local=false) {
  const box = modal('Engineering report');
  const fmt = n => Number(n.toPrecision(8)).toString();
  function outcome(r) {
    if (r.unmeasured_terms.length) return r.outcome+' · Missing '+r.unmeasured_terms.join(', ');
    const available = r.nominal_margin-r.required_margin;
    if (!Number.isFinite(available)) return r.outcome;
    if (['fail','violated'].includes(r.outcome) && available<0)
      return r.outcome+' · Short by '+fmt(-available)+' '+r.unit+' including the reserve';
    const q = report.qois.find(q=>q.name===r.qoi && q.unit===r.unit);
    if (['pass','satisfied'].includes(r.outcome) && Number.isFinite(q?.total_budget) &&
        q.total_budget>=0 && available>=q.total_budget)
      return r.outcome+' · '+fmt(available-q.total_budget)+' '+r.unit+' left after reserve and known errors';
    return r.outcome;
  }
  function section(title, headings, rows, target=box) {
    if (!rows?.length) return;
    const scroll = element('div',null,'evidence-scroll'), table = element('table',null,'evidence-table engineering-table');
    const header = table.createTHead().insertRow(), body = table.createTBody();
    for (const h of headings) header.append(element('th',h));
    for (const fields of rows) {
      const tr = body.insertRow();
      for (const [i,field] of fields.entries()) {
        const cell = element('td',field);
        cell.dataset.label = headings[i];
        tr.append(cell);
      }
    }
    scroll.append(table);
    target.append(element('h3',title),scroll);
  }
  box.append(element('p',local ? 'Local engine · Report from this analysis.'
    : 'Imported report · Unverified readings and decisions. Your active run is unchanged.'));
  if (report.schema==='frankensim.as-built-result.v1') {
    const r=report, high=r.qois[0].value;
    const verdict=r.verdict===null?'No tolerance specified':
      {fits:'Fits','does-not-fit':'Does not fit','not-decided':'Not decided'}[r.verdict];
    const scale={um:1,mm:1000,cm:10000,m:1e6,inch:1}[r.unit];
    const micro=r.unit!=='inch' && scale*Math.max(r.least_squares_largest,high,r.tolerance??0,r.uncertainty)<1000;
    const unit=micro?'µm':r.unit, distance=n=>fmt(micro?n*scale:n);
    box.append(element('h3','Point fit · '+verdict),
      element('p','Best possible largest deviation between '+distance(r.no_alignment_below)+' and '+distance(high)+' '+unit+
        '. Least squares leaves a largest deviation of '+distance(r.least_squares_largest)+' '+unit+'.'),
      element('p',(r.tolerance===null?'':'Tolerance '+distance(r.tolerance)+' '+unit+' · ')+
        (r.uncertainty?'Measurement uncertainty '+distance(r.uncertainty)+' '+unit:'Measurements treated as exact.')));
    if (r.hint) box.append(element('p',r.hint));
    box.append(element('p',r.no_claim));
    section('Deviations along the design axes, largest first',['Point','Distance · '+unit,'Δx · '+unit,'Δy · '+unit,'Δz · '+unit],
      [...r.points].sort((a,b)=>b.off_by-a.off_by).map(p=>[p.point,...[p.off_by,p.x,p.y,p.z].map(distance)]));
    section('Design to measured coordinates',['Axis','Rotation row','Shift · '+r.unit],
      r.rotation.map((row,i)=>['XYZ'[i],row.map(fmt).join(', '),fmt(r.translation[i])]));
    return;
  }
  if (report.schema==='frankensim.modes-result.v1') {
    const r=report, e=r.expected, pct=v=>v===null?'Unavailable':fmt(100*v)+'%';
    box.append(element('h3',r.modes.length+' measured modes · '+fmt(r.from_hz)+' to '+fmt(r.to_hz)+' Hz'),
      element('p',r.points.length+' points · '+r.lines+' frequency lines · Unexplained response '+pct(r.unexplained)),
      element('p',r.no_claim));
    if (r.conjugated) box.append(element('p','The solver reversed the sign of the imaginary response to match the phase convention.'));
    if (r.cut_short) box.append(element('p',r.cut_short));
    section('Measured modes',['Frequency','Damping ratio','Even and odd line spread'],
      r.modes.map(m=>[fmt(m.frequency_hz)+' Hz',pct(m.damping_ratio)+
        (m.width_in_lines!=null && m.width_in_lines<1?' · Uncertain, peak narrower than one frequency step':''),
        m.frequency_spread_hz===null?'Missing from one or both fits':fmt(m.frequency_spread_hz)+' Hz · '+pct(m.damping_spread)]));
    if (e) {
      section('Compared with the supplied reference',['Expected','Measured','Shape agreement (MAC)'],
        e.pairs.map(p=>[fmt(p.expected_hz)+' Hz',fmt(p.measured_hz)+' Hz',p.alike===null?'Unavailable':fmt(p.alike)]));
      for (const [name,values] of [['Expected only',e.not_measured_hz],['Measured only',e.not_expected_hz]])
        if (values.length) box.append(element('p',name+' (Hz) · '+values.map(fmt).join(', ')));
      if (e.outside_the_band) box.append(element('p',e.outside_the_band+' reference frequencies outside the selected band.'));
    }
    if (r.modes.length) {
      const select=element('select'), shape=element('div'), label=element('label','Inspect a mode shape');
      select.id='report-mode'; label.htmlFor=select.id;
      for (const [i,m] of r.modes.entries()) select.add(new Option((i+1)+' · '+fmt(m.frequency_hz)+' Hz',String(i)));
      select.onchange=()=>{
        const m=r.modes[select.selectedIndex];
        shape.replaceChildren();
        section('Shape at '+fmt(m.frequency_hz)+' Hz',['Point','Real','Imaginary'],
          m.shape.map(p=>[p.point,fmt(p.re),fmt(p.im)]),shape);
      };
      box.append(label,select,shape);
      select.onchange();
    }
    section('Omitted because the fit changed little',['Frequency','Damping ratio'],
      r.doubtful.map(m=>[fmt(m.frequency_hz)+' Hz',pct(m.damping_ratio)]));
    return;
  }
  if (report.schema==='frankensim.layers-result.v1') {
    const t=report.transmittance, req=report.requirements[0], studded=t.least!==undefined;
    const heat=report.qois.find(q=>q.name==='heat'), pipe=t.unit==='W/(m K)';
    const unit=pipe?'W/(m K)':'W/(m² K)';
    const temp=k=>fmt(k-273.15)+' °C';
    box.append(element('h3',(pipe?'Pipe':'Wall')+' · '+fmt(heat.value)+' W '+report.direction),
      element('p','Thermal transmittance '+fmt(t.value)+' '+unit+
        (studded?' · Limits '+fmt(t.least)+' to '+fmt(t.most)+' '+unit:'')));
    if (req) {
      const q=report.qois.find(q=>q.name===req.qoi);
      const value=v=>q.unit==='W'?fmt(v)+' W':temp(v);
      const what={'heat':'Heat flow','inner-face':'Inside surface','outer-face':'Outside surface'}[q.name];
      box.append(element('p',what+' '+value(q.value)+' · '+(req.relation==='at-most'?'At most ':'At least ')+
        value(req.effective_limit)+' · '+req.outcome),
        element('p','Nominal margin '+fmt(req.left)+' '+q.unit+' · Known error ±'+fmt(req.known_error)+' '+q.unit));
    } else box.append(element('p','No limit was specified.'));
    if (studded) box.append(element('p','These are mean face temperatures. The model does not locate cold spots beside studs.'));
    section('From inside to outside',['Layer','Inside face','Outside face','Inside minus outside'],
      report.layers.map(l=>[l.name,temp(l.inner_face.value),temp(l.outer_face.value),
        fmt(l.inner_face.value-l.outer_face.value)+' K']));
    section('Uncertainty sources',['Source','Known contribution','Missing input errors'],
      report.budget_terms.map(b=>[b.kind,fmt(b.value ?? b.stated_part)+' '+b.unit,b.unstated?.join(', ')||'—']));
    section('Effect of varying one input at a time',['Input','Change'],
      report.effects.map(e=>[e.name,fmt(e.value)+' '+e.unit]));
    box.append(element('p',report.no_claim));
    return;
  }
  box.append(element('code',report.project_name));
  const sample = s => fmt(s.value)+' at '+fmt(s.time_s)+' s';
  section('Sampled values over time',['Probe · unit','Samples','Extremes','First and last'],
    report.over_time?.map(p=>[p.name+' · '+p.unit,p.count,
      'Max '+sample(p.maximum)+' · Min '+sample(p.minimum),sample(p.first)+' to '+sample(p.last)]));
  section('Saved decisions',['Quantity · region','Outcome','Limit and margins'],
    report.requirements.map(r=>[r.qoi+' · '+r.region,outcome(r),
      'Limit '+fmt(r.effective_limit)+' '+r.unit+' · Reserve '+fmt(r.required_margin)+' '+r.unit+
        ' · Nominal margin '+fmt(r.nominal_margin)+' '+r.unit+
        (r.decision_headroom==null?'':' · After reserve and known errors '+fmt(r.decision_headroom)+' '+r.unit)]));
  section('Reported results',['Quantity','Value','Known uncertainty','Assessment'],
    report.qois.map(q=>[q.name,fmt(q.value)+' '+q.unit,
      q.known_half_width==null?'Unavailable':'±'+fmt(q.known_half_width)+' '+q.unit,q.color+' · '+q.verdict]));
  section('Uncertainty sources',['Source','Half-width','Share of known total','Notes'],
    report.budget_attribution?.map(b=>[b.group,b.half_width==null?b.state:fmt(b.half_width)+(report.qois.length===1?' '+report.qois[0].unit:''),
      b.share_of_known==null?'—':(100*b.share_of_known).toFixed(1)+'%',b.reason]));
  section('Materials and interfaces',['Region','Card and properties','Source'],
    report.materials?.map(m=>[m.region,[m.card,'Conductivity '+m.thermal_conductivity,
      'Specific heat '+m.specific_heat,'Density '+m.density,...(m.other_values ?? [])].join(' · '),m.pack]));
  section('Limits of this report',['Component','Status','Details'],
    report.no_claims?.map(c=>[c.component,c.status,c.statement]));
  box.append(element('h3','Run ID'),element('code',report.run_id));
  box.append(element('p','For probe charts, open the run explanation. For a spatial cooling view, import RUN.report.json and its original RUN.field.vtu together.'));
}
function evidence() {
  const box = modal('Evidence, not decoration'), s = current?.snapshot;
  if (!s) {
    box.append(element('p', 'No accepted result is loaded. The model is a geometry preview; the dashboard deliberately leaves numerical readouts empty.'));
    appendOriginTable(box);
    return;
  }
  box.append(element('p', `${current.origin}: ${s.source.model}`), element('p', s.source.material));
  if (current.engineering) {
    const files = current.engineering, row = element('div', null, 'system-file-row');
    const summary = element('button','View summary','button secondary');
    summary.id = 'assembly-view-report';
    summary.onclick = () => {
      try { showEngineering(readEngineering(JSON.parse(files.json)),true); }
      catch (err) { notify(err.message); }
    };
    row.append(summary);
    for (const ext of ['html', 'json']) {
      const save = element('button', 'Download ' + ext.toUpperCase(), 'button secondary');
      save.id = 'assembly-download-' + ext;
      save.onclick = () => download(files[ext], 'application/octet-stream', files.run + '.report.' + ext);
      row.append(save);
    }
    box.append(element('h3', 'Native engineering report'),
      element('p', 'These files come from the same run as the probes. Save them before reloading.'),
      row, element('p', 'Report content hash'), element('code', files.hash));
  }
  if (current.exportError) box.append(element('h3', 'Engineering report export failed'),
    element('p', 'The recorded probes are still available. You can save the source report or export the readings as CSV.'),
    element('code', current.exportError));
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
  const actions = [['Run experiment', 'R', () => $('experiment-form').requestSubmit()], ['Run canonical .fsim assembly', '', assemblyDialog], ['Run system scene', '', systemSceneDialog], ['Look up a material', '', materialDialog], ['Import a run or PVD collection', 'I', () => $('file-input').click()], ['Import a results folder', '', () => $('folder-input').click()],
    ['Design a cantilever truss', '', trussDialog],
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
function pin() {
  if (!current) return notify('Load a run before pinning a baseline.');
  baseline = current;
  if (current.systemReport) showSystemReport(current);
  updateView();
  notify(current.snapshot.analysis?.kind === 'stationary'
    ? 'Baseline pinned. Compare matching scalar probes in the reported units.'
    : current.snapshot.analysis ? 'Baseline pinned. Check the units and coordinates of each probe before comparing.'
    : 'Baseline pinned. Matching channel names and declared units compare with dashed lines. Mesh probes require matching source geometry.');
  persist();
}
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
      onEngineering:report=>{
        showEngineering(report);
        notify('Opened the saved engineering report.');
      },
      onFanStudy:(bundle,study)=>showFanStudy(bundle,study,false),
      onGridStudy:(text,study)=>{
        showGridStudy(text,study);
        notify('Imported grid comparison opened. Source claims remain unverified.');
      },
      onSystemFinal:(now,base) => {
        showFinalReadings(now,base ?? pinnedFinals());
        notify('Opened reported final readings.');
      },
      onCoolingChanges:(text, report, advice) => {
        showCoolingChanges(text,report,advice);
        notify('Opened the saved cooling search.');
      },
      onDesignStudy:(text, receipt) => {
        showDesignStudy(text, receipt);
        notify('Opened the saved design for review.');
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
      select.append(new Option(`${start_s}–${end_s} s · ${sample_count} samples · ${group.length} channel${group.length === 1 ? '' : 's'}`, key));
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
      const initial = group.length <= 12 ? group : group.filter(c => !c.constant);
      chosen = new Set(initial.length <= 12 ? initial.map(c => c.name) : []);
      list.replaceChildren(); toggles = [];
      for (const {name, unit, constant} of group) {
        const toggle = element('button', null, 'command-item');
        const mark = element('span');
        toggle.append(element('span', `${name} (${unit})${constant ? ' · constant' : ''}`), mark);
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
$('network-test').addEventListener('change', syncRunControls);
$('wake-output').addEventListener('change', syncRunControls);
$('cooling-target').addEventListener('change', syncRunControls);
$('cooling-fidelity').addEventListener('change', syncRunControls);
$('cooling-adjoint').addEventListener('change', syncRunControls);
$('cancel-cooling').addEventListener('click', () => job?.abort());
$('run-assembly').addEventListener('click', assemblyDialog);
$('assembly-back').addEventListener('click', () => {current = null; updateView();});
$('system-back').addEventListener('click', () => {current = null; updateView();});
$('system-reselect').addEventListener('click', () => selectSystemChannels(current));
$('system-finals').addEventListener('click', () => {
  try {
    showFinalReadings(finalReadings(current.systemReport,libraryTitle(current)),baseline!==current ? pinnedFinals() : null);
  } catch (error) { notify(error.message,true); }
});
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
$('materials').addEventListener('click', materialDialog);
$('cancel').addEventListener('click', () => job?.abort());
$('engine-status').addEventListener('click', () => status(true));
for (const id of ['import', 'import-nav']) $(id).addEventListener('click', () => $('file-input').click());
$('import-folder').addEventListener('click', () => $('folder-input').click());
for (const id of ['file-input', 'folder-input']) $(id).addEventListener('change', e => {importSelected(e.target.files); e.target.value = '';});
for (const id of ['help', 'footer-help']) $(id).addEventListener('click', help);
for (const id of ['show-evidence', 'evidence-nav', 'analysis-engineering']) $(id).addEventListener('click', evidence);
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
$('pin-baseline').addEventListener('click', pin);
$('clear-baseline').addEventListener('click', () => {
  baseline = null;
  if (current?.systemReport) showSystemReport(current);
  updateView(); persist();
});
const comparePickup = element('div'), pickupLabel = element('label', 'Compare with'), pickup = element('select');
pickupLabel.htmlFor = pickup.id = 'listen-compare';
comparePickup.append(pickupLabel, pickup); comparePickup.hidden = true;
$('audio-note').after(comparePickup);
for (const id of ['listen-cold', 'listen-hot']) $(id).addEventListener('click', () => listen(Number($(id).value)));
$('stop-audio').addEventListener('click', stopAudio);
$('zoom').addEventListener('change', scheduleCharts);
function cursorTo(time) {
  if (!current || analysisWorkspace.active) return;
  if (meshWorkspace.active) return meshWorkspace.cursor(time);
  const t = current.snapshot.traces.time_s; cursorIndex = nearest(t, time);
  $('cursor').value = String((t[cursorIndex] - t[0]) / (t.at(-1) - t[0]) * 1000); scheduleCharts();
}
$('cursor').addEventListener('input', () => {if (current?.snapshot.traces && !meshWorkspace.active) {const t = current.snapshot.traces.time_s; cursorTo(t[0] + Number($('cursor').value) / 1000 * (t.at(-1) - t[0]));}});
$('trace').addEventListener('pointerdown', e => {
  const plot = meshWorkspace.active ? meshWorkspace.plot : plotLayout;
  if (!plot) return;
  const rect = $('trace').getBoundingClientRect(), x = e.clientX - rect.left;
  const time = plot.pick ? plot.pick(x,e.clientY - rect.top)
    : plot.range[0] + (x - plot.start) / plot.width * (plot.range[1] - plot.range[0]);
  if (time != null) cursorTo(time);
});
$('trace').addEventListener('keydown', e => {
  if (!current || analysisWorkspace.active || e.altKey || e.metaKey || e.ctrlKey) return;
  if (!['ArrowLeft','ArrowRight','Home','End'].includes(e.key)) return;
  e.preventDefault();
  // Both the mesh history and signal cursor clamp the step to their own samples.
  const step = {ArrowLeft:-1, ArrowRight:1, Home:-Infinity, End:Infinity}[e.key];
  if (meshWorkspace.active) return meshWorkspace.step(step);
  const t = current.snapshot.traces?.time_s;
  if (t?.length) cursorTo(t[Math.max(0,Math.min(t.length-1,cursorIndex+step))]);
});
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
