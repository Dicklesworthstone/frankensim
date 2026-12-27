// Loopback-only companion. No packages, shell, network fetches, or general file API.
import http from 'node:http';
import {readFile, writeFile, mkdir, copyFile, mkdtemp, realpath, rm, access, stat, readdir} from 'node:fs/promises';
import {constants} from 'node:fs';
import {spawn} from 'node:child_process';
import {randomBytes} from 'node:crypto';
import {tmpdir} from 'node:os';
import {basename, dirname, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {MAX_BYTES, parseNative, validateInputs} from './protocol.mjs';
import {SECTION, LAYERS, STEADY_EXAMPLES, PIPE_EXAMPLES, SYSTEM_BUILD, SYSTEM_EXAMPLES, SYSTEM_LIMITS, isInterfaceTarget, readSystemScene, readSystemReport, readWallStudy, wallStudyPlan} from './system-scene.mjs';
import {readAnalysisReport, readPlateSensitivity, readProbabilityStudy, readStartupPair} from './analysis-data.mjs';
import {chtSnapshot, coolingSnapshot, ductSnapshot, joinFrames, matchesCoolingSample, matchesSizingObservation, MESH_LIMITS,
  FIN_DESIGNS, FIN_LOADS, FIN_STUDY_SCHEMA, finVariant, readFinStudy} from './mesh-data.mjs';
import {parseVTK} from './import-vtu.mjs';
import {transientPlan} from './assembly-runtime.mjs';
import {ASSEMBLY_GALLERY, ASSEMBLY_LIMITS, COOLING_PROJECTS, COOLING_STUDIES, FIN_STUDIES, GEOMETRY_STUDIES, RADIATING_PLATES, SELECTED_SLAB_UQ, UNCERTAINTY_STUDIES, balanceFrequency, coolingProjectName, coolingProjectSource, coveredSlab, galleryCatalog, galleryEntry, galleryStudySource, plateSensitivityStudy, quickHeatsinkStudy, readAssemblyRequest, readGalleryUncertainty, readSourceDesign, selectedGeometry, slabComparison, steadyFanInputs} from './assembly-gallery.mjs';
import {FAN_STUDY, FAN_SAMPLING, fanControls, fanProblem, fanSampling, fixedFan, missedFanBracket, readFanStudy} from './fan-network.mjs';
const here = dirname(fileURLToPath(import.meta.url));
export const BUILD = 'cargo build --release -p fs-couple --example heated_section_sound';
const assets = {'/': 'index.html', '/index.html': 'index.html', '/styles.css': 'styles.css',
  '/app.mjs': 'app.mjs', '/visuals.mjs': 'visuals.mjs', '/protocol.mjs': 'protocol.mjs',
  '/mesh-data.mjs': 'mesh-data.mjs', '/import-vtu.mjs': 'import-vtu.mjs', '/import-files.mjs': 'import-files.mjs',
  '/fan-network.mjs': 'fan-network.mjs',
  '/mesh-ui.mjs': 'mesh-ui.mjs', '/mesh-view.mjs': 'mesh-view.mjs', '/mesh.css': 'mesh.css', '/mesh-raster.mjs': 'mesh-raster.mjs',
  '/mesh-section.mjs': 'mesh-section.mjs', '/system-scene.mjs': 'system-scene.mjs',
  '/assembly-gallery.mjs': 'assembly-gallery.mjs', '/otis-view.mjs': 'otis-view.mjs',
  '/otis-worker.mjs': 'otis-worker.mjs',
  '/assembly-runtime.mjs': 'assembly-runtime.mjs', '/assembly-worker.mjs': 'assembly-worker.mjs',
  '/analysis-data.mjs': 'analysis-data.mjs', '/analysis-ui.mjs': 'analysis-ui.mjs', '/analysis.css': 'analysis.css',
  '/requirement-data.mjs': 'requirement-data.mjs', '/requirement-ui.mjs': 'requirement-ui.mjs'};
const types = {html: 'text/html', css: 'text/css', mjs: 'text/javascript'};
async function ready(engine) { try { await access(engine, constants.X_OK); return (await stat(engine)).isFile(); } catch { return false; } }
async function readableFile(file) { try { await access(file, constants.R_OK); return (await stat(file)).isFile(); } catch { return false; } }
// Same two-file format as examples/material-discovery/supplier-alloy.
// Only the compiler sees a folder. The client supplies values and a citation.
function conductivityCard(row) {
  const keys = ['id','state','citation','value','uncertainty','tolerance','lower','upper','temperature'];
  if (!row || typeof row!=='object' || Object.keys(row).some(key=>!keys.includes(key)) ||
      typeof row.id!=='string' || !/^[a-z][a-z0-9-]{0,62}$/.test(row.id))
    throw new Error('Give the material a short ID starting with a letter. Use a–z, digits and hyphens.');
  for (const key of ['state','citation']) {
    const text = row[key];
    if (typeof text!=='string' || !text.trim() || text.length>180 || /[\x00-\x1f\x7f\u2028\u2029]/.test(text))
      throw new Error('Enter the material condition and source on one line each, up to 180 characters.');
  }
  if (!['lower','upper','temperature','value'].every(k=>Number.isFinite(row[k]) && row[k]>0) ||
      row.lower>row.upper || ['uncertainty','tolerance'].some(k=>row[k]!=null && !(Number.isFinite(row[k]) && row[k]>=0)))
    throw new Error('Use positive conductivity and kelvin values, ordered endpoints and nonnegative spreads.');
  const {id,state,citation,value,lower,upper,uncertainty,tolerance,temperature} = row;
  const manifest = [
    'frankensim.matdb-manifest.v'+(tolerance==null ? 1 : 10),
    'pack_id\t'+id, `material\t${id}\tsolid\t${state.trim()}`,
    'redistribution\tprivate\tour own use','citation\t'+citation.trim(),
    'license\tprivate','source\tprimary\tproperties.tsv\tmaterial-tsv-v1',
  ].join('\n')+'\n';
  const properties = [
    'frankensim.matdb-source.v1',`observation\treading\t${id}\t${state.trim()}\tconstant over stated range`,
    `scalar\tk\treading\tthermal_conductivity\t${value}\tW/m/K\tconstant`,
    'uncertainty\tk\t'+(uncertainty==null ? 'unstated\t-\t-\t-\t-' : `absolute\t${uncertainty}\tW/m/K\tnot-given\t-`),
    `validity\tk\tT\t${lower}\t${upper}\tK`,
  ];
  if (tolerance!=null) properties.push(`variation\tk\ttolerance\t${tolerance}\tW/m/K\t-\t-`);
  const request = JSON.stringify({schema:'frankensim.discovery.v1',target:'materials',
    properties:[{name:'thermal_conductivity',unit:'W/m/K',kind:'dimensional'}],models:[],
    domain:{mode:'local-state',axes:[{name:'T',kind:'legacy',value:temperature+' K'}]},
    selection:'single-claim-only'},null,2);
  return {id,request,manifest,properties:properties.join('\n')+'\n'};
}

function coolingProject(raw, root) {
  if (raw?.id==='fan-network') {
    fanControls(raw);
    return {network:join(root,'examples/cooling-network/size-fan-hotspot.json')};
  }
  if (raw?.id==='compact-board') {
    if (Object.keys(raw).length!==3 || !['upstream','shared','downstream'].includes(raw.load) ||
        !['steady','startup','pulse'].includes(raw.drive))
      throw new Error('Select a board load and a steady, startup or pulse experiment.');
    return {board:join(root,'examples/cooling-cht/compact-board.json')};
  }
  if (raw?.id === 'fin-recheck') {
    const study=raw.threeGrids===true;
    if (Object.keys(raw).length!==(study?4:3) || !FIN_LOADS.includes(raw.heatW) ||
        !Number.isInteger(raw.index) || !FIN_DESIGNS[raw.index])
      throw new Error('Choose one of the 12 fin designs and a supported chip load.');
    if (study && FIN_DESIGNS[raw.index].count===5)
      throw new Error('Five fins merge on the 1 mm grid. Use the 0.5 mm solve alone.');
    return {recheck:FIN_DESIGNS[raw.index],study,finAirflow:join(root,'examples/cooling-cht/fin-study.json')};
  }
  if (raw?.id === 'fin-airflow') {
    if (Object.keys(raw).length!==3 || !FIN_LOADS.includes(raw.heatW) ||
        !Number.isFinite(raw.limitK) || raw.limitK<300 || raw.limitK>400)
      throw new Error('Choose a chip load and a temperature limit from 300 to 400 K.');
    return {finAirflow:join(root,'examples/cooling-cht/fin-study.json')};
  }
  if (raw?.id === 'heatsink-duct') {
    if (Object.keys(raw).length !== 3 || ![1,2].includes(raw.heatW) || ![0.25,0.375,0.5].includes(raw.inletSpeed))
      throw new Error('Choose a duct inlet speed and a 1 or 2 W chip.');
    return {cht:join(root,'examples/cooling-cht/heatsink-duct.json')};
  }
  if (raw?.id === 'heated-wake') {
    if (Object.keys(raw).length !== (raw.playback === true ? 4 : 3) ||
        !['wale','vreman'].includes(raw.model) || ![0.25,0.5].includes(raw.heatW))
      throw new Error('Choose a wake model and a 0.25 or 0.5 W load.');
    const example = raw.model === 'wale' ? 'sgs-heated-obstacle.json' : 'vreman-graded-obstacle.json';
    return {cht:join(root,'examples/cooling-cht',example),wake:true};
  }
  const base = join(root, 'data/reference-project');
  const pack = join(base, 'aa6061.fsmcdpk');
  const replay = raw && Object.keys(raw).length === 3 &&
    [raw.studyId,raw.trialRun].every(x => typeof x === 'string' && /^[0-9a-f]{64}$/.test(x));
  if (raw?.id==='cooling-sensitivity') {
    if (replay) return {sample:true,pack,body:join(base,'plate.stl')};
    const resume=Object.hasOwn(raw,'resume');
    if(Object.keys(raw).length!==(resume?2:1) ||
        (resume && (typeof raw.resume!=='string' || !/^study-[a-f0-9]{64}$/.test(raw.resume))))
      throw new Error('Choose the fixed plate sensitivity study or its current checkpoint.');
    return {sensitivity:base,resume:raw.resume};
  }
  if (replay && ['pulse-amplitude','pulse-peak','heatsink-compliance'].includes(raw.id))
    return {sample:true, pack, body:join(root,'examples/heatsink-fan/heatsink.stl')};
  if (['pulse-amplitude','pulse-peak'].includes(raw?.id)) {
    if (Object.keys(raw).length !== 1 && !(Object.keys(raw).length === 2 && raw.adjoint === true))
      throw new Error('Choose a tracked startup study with or without its peak adjoint.');
    const folder = join(root,'examples/native-uncertainty');
    return {folder:join(root,'examples/heatsink-fan'), pack,
      startup:join(folder,raw.id+'.fsim'),adjoint:raw.adjoint && join(folder,raw.id+'-adjoint.fsim')};
  }
  if (raw?.id === 'heatsink-compliance') {
    const full = raw.target === 80 && raw.limit === 32;
    const resume = full && Object.hasOwn(raw,'resume');
    if (![50,80].includes(raw.target) || Object.keys(raw).length !== (resume ? 4 : full ? 3 : 2) ||
        (resume && (typeof raw.resume !== 'string' || !/^study-[0-9a-f]{64}$/.test(raw.resume))))
      throw new Error('Choose a heatsink probability target of 50% or 80%.');
    return {folder:join(root, 'examples/heatsink-fan'), pack, target:raw.target / 100, full,
      resume:resume ? raw.resume : null};
  }
  const pulse = ['heatsink-fan-pulse','heatsink-fan-enthalpy'].includes(raw?.id);
  if (pulse || ['heatsink-fan','heatsink-natural','heatsink-fan-chip'].includes(raw?.id)) {
    const fan = raw.id !== 'heatsink-natural', chip = raw.id === 'heatsink-fan-chip';
    const speed = raw.speedPercent;
    if (chip) {
      if (Object.keys(raw).length !== 3 || !['center','edge','distributed'].includes(raw.placement))
        throw new Error('Choose a centered chip, an edge chip or distributed heating on the footprint mesh.');
    } else if (pulse) {
      if (Object.keys(raw).length !== 2) throw new Error('Select a fan speed for the tracked startup pulse.');
    } else if (Object.keys(raw).some(k => k !== 'id' && k !== 'fidelity' &&
        !(fan && ['speedPercent','heatW','inletK','projectVersion'].includes(k))) ||
        (Object.hasOwn(raw,'fidelity') && !['auto','adaptive'].includes(raw.fidelity)))
      throw new Error('Choose single mesh or adaptive refinement for a tracked heatsink.');
    if (fan && (!Number.isInteger(speed) || speed < 50 || speed > 200))
      throw new Error('Enter a whole fan speed from 50 to 200 percent.');
    const folder = join(root, 'examples/heatsink-fan');
    return {project:join(folder, raw.id + '.fsim'), body:join(folder, chip ? 'heatsink-chip.stl' : 'heatsink.stl'), pack, speed,
      placement:chip ? raw.placement : null, pulse,
      steady:raw.id === 'heatsink-fan' ? steadyFanInputs(raw) : null,
      adaptive:raw.fidelity === 'adaptive'};
  }
  if (['fan-case-design','power-design','pulse-design'].includes(raw?.id)) {
    if (Object.keys(raw).length !== 1 && !replay)
      throw new Error('Sizing uses only the tracked study and operating conditions.');
    const kind = raw.id === 'pulse-design' ? 'schedule-case' : raw.id === 'fan-case-design' ? 'fan-case' : 'power';
    return {study:join(root,'examples/native-uncertainty',raw.id+'.fsim'), pack,
      body:kind === 'power' ? join(base,'plate.stl') : join(root,'examples/heatsink-fan/heatsink.stl'),
      driver:'native-cooling-'+kind+'-design-v1'};
  }
  if (typeof raw?.id !== 'string' || !raw.id.startsWith('cooling-') || !Object.hasOwn(COOLING_PROJECTS,raw.id))
    throw new Error('Choose a tracked cooling example.');
  const radiation = Object.hasOwn(RADIATING_PLATES,raw.id);
  if (Object.keys(raw).length !== 1 &&
      !(radiation && Object.keys(raw).length === 2 && Number.isFinite(raw.reservoirK)))
    throw new Error('Only radiating plates accept a reservoir temperature.');
  return {project:join(base, raw.id + '.fsim'), body:join(base, 'plate.stl'), pack,
    surface:radiation ? join(base,'gray-surface.fsmcdpk') : null};
}
// Keep one closed CLI ledger in memory between requests. A resume gets
// its own copy so cancellation cannot change the last usable checkpoint.
async function keepLedger(dir) {
  const files = new Map();
  let remaining = 32 * 1024 * 1024;
  for (const name of await readdir(dir)) {
    if (!/^study\.db(?:-wal(?:-cert(?:-head)?)?|\.fsqlite-migration-state)?$/.test(name)) continue;
    const file = join(dir,name);
    remaining -= (await stat(file)).size;
    if (remaining < 0) throw new Error('Study checkpoint exceeds 32 MiB.');
    files.set(name,await readFile(file));
  }
  if (!files.has('study.db')) throw new Error('The study ledger is missing.');
  return files;
}

// Only identities come from the browser. Rebuild from the native study's
// original inputs, never from rounded table cells or imported reports.
const decimal = n => Number.isInteger(n) ? n.toFixed(1) : String(n);
function sampleTrial(saved, {id,studyId,trialRun}) {
  if (!saved || saved.study.study_id !== studyId)
    throw new Error('Run this study again to inspect its samples.');
  const observation = saved.study.observations.find(s => s.run === trialRun);
  if (!observation) throw new Error('Choose a sample from this study.');
  const [x,inlet] = observation.parameters;
  if(id==='cooling-sensitivity'){
    const source=saved.source.replace(':watts 5.0kg',':watts '+decimal(x)+'kg')
      .replace(':reference-temperature 293.15K',':reference-temperature '+decimal(inlet)+'K');
    return {source,observation,final:observation.value_k,pulse:false,
      detail:'Plate solve '+(observation.ordinal+1)+' · '+decimal(x)+' W at '+decimal(inlet)+' K ambient. Steady field.'};
  }
  const pulse = id !== 'heatsink-compliance', fan = id === 'pulse-peak';
  const watts = fan ? 20 : pulse ? 20*x : x;
  const speed = fan ? x : 0.7;
  let source = pulse ? saved.source.replace(':inlet-temperature 293.15K', ':inlet-temperature '+decimal(inlet)+'K')
    : coolingProjectSource(saved.source,{id:'heatsink-fan',heatW:watts,inletK:inlet});
  if (fan) source = source.replace(':speed-ratio 0.7 ', ':speed-ratio '+decimal(speed)+' ');
  else if (pulse) source = source.replace(':until 0.25s :watts 20.0kg', ':until 0.25s :watts '+decimal(watts)+'kg');
  const final = pulse ? saved.final.observations[observation.ordinal].value_k : observation.value_k;
  const detail = 'Sample '+(observation.ordinal+1)+' · '+Number(watts.toPrecision(6))+' W, '+
    Number((100*speed).toPrecision(6))+'% fan, '+Number(inlet.toPrecision(6))+' K inlet. '+
    (pulse ? 'Pulse off at 0.25 s. Synthetic heat capacity. Sampled peak '+observation.value_k.toFixed(6)+
      ' K. Field at 2 s, maximum '+final.toFixed(6)+' K.' : 'Steady field. Illustrative fan curve.');
  return {source,observation,final,pulse,detail};
}

function sizingTrial(saved, {studyId,trialRun}) {
  const study = saved?.study;
  if (!study || study.study_id !== studyId)
    throw new Error('Run the sizing study again to inspect its trials.');
  const evaluation = study.case_evaluations?.find(c => c.observation.run === trialRun);
  const observation = study.case_evaluations ? evaluation?.observation : study.history.find(x => x.run === trialRun);
  if (!observation || trialRun === study.selected.run)
    throw new Error('Choose another trial from this sizing study.');
  let source = saved.source;
  const inputs = study.operating_cases?.find(c => c.name === evaluation?.operating_case)?.inputs;
  if (inputs) source = source.replace(/:inlet-temperature [\d.]+K/, ':inlet-temperature '+inputs[0].value+'K');
  if (observation.power_schedule_scale != null) {
    const watts = 20*observation.power_schedule_scale;
    source = source.replace(/:until 0\.25s :watts [\d.]+kg/, ':until 0.25s :watts '+decimal(watts)+'kg');
    return {source,observation,detail:watts+' W for 0.25 s at '+inputs[0].value+' K inlet. Synthetic heat capacity. '+
      'Sampled peak '+observation.temperature_k.toFixed(6)+' K at '+observation.time_s+' s. Field at 2 s.'};
  }
  const watts = inputs ? inputs[1].value : observation.power_w;
  source = source.replace(/(\(dissipation :region "(?:metal|air)" :watts )[\d.]+kg/, (_,prefix) => prefix+decimal(watts)+'kg');
  if (inputs) source = source.replace(/:speed-ratio [\d.]+ /, ':speed-ratio '+decimal(observation.fan_speed_ratio)+' ');
  return {source,observation,detail:inputs ? watts+' W at '+inputs[0].value+' K inlet. Illustrative fan at '+
    100*observation.fan_speed_ratio+'%.' : 'AA6061 reference plate at '+watts+' W.'};
}
async function body(req, limit=4096) {
  let size = 0; const chunks = [];
  for await (const chunk of req) {
    size += chunk.length;
    if (size > limit) throw Object.assign(new Error(`Request exceeds ${limit} bytes.`), {status: 413});
    chunks.push(chunk);
  }
  return JSON.parse(Buffer.concat(chunks).toString('utf8'));
}
// Emit a single supported study shape. Assembly bytes stay in their own file.
// Only the server supplies the study grammar, pack paths and evaluation budget.
function sourceStudy(raw, {entry, source, analysis}, root) {
  if (!source || analysis !== 'transient' || Object.keys(raw).some(k => !['model', 'design'].includes(k)))
    throw new Error('A design requires a transient assembly and its exact source.');
  transientPlan(source);
  const d = raw.design;
  const fields = ['input','inputUnit','initial','lower','upper','probe','unit','target'];
  const cap = d && Object.hasOwn(d, 'capProbe');
  if (cap) fields.push('capProbe','capUnit','cap');
  if (!d || Object.keys(d).length !== fields.length || fields.some(k => !Object.hasOwn(d, k)))
    throw new Error('Expected one source, bounds, final target and optional final limit.');
  const name = value => {
    if (typeof value !== 'string' || !/^[A-Za-z0-9_.:-]{1,200}$/.test(value))
      throw new Error('Use a simple source or probe identifier for this study.');
    return JSON.stringify(value);
  };
  const qty = (value, unit) => {
    if (!Number.isFinite(value) || !['1','m','m^3','m/s','s','K','W','rad/s','rad','Hz','m/N','K/W','kg','N','N*m','J','Pa','V','A'].includes(unit))
      throw new Error('The study requires finite quantities in supported SI units.');
    return String(value) + (unit === '1' ? '' : unit);
  };
  if (!(d.lower < d.upper && d.initial >= d.lower && d.initial <= d.upper))
    throw new Error('The initial value must lie inside the study range.');
  const packs = files => files.map(file => JSON.stringify(resolve(root, file))).join(' ');
  const x = value => qty(value, d.inputUnit);
  return `(assembly-study "observatory"
    (units si) (seed 0x111201) (versions (schema 1))
    (budget (wall-time 60s) (memory 64MiB) (max-evals 60))
    (capability (allow "fs-system") (allow "fs-adjoint") (allow "fs-dfo"))
    (model :assembly "${entry.id}.fsim" :materials (${packs(entry.materials)})
      :interfaces (${packs(entry.interfaces)}) :analysis transient)
    (kind design)
    (variables (var "input" :target (source ${name(d.input)}) :initial ${x(d.initial)} :bounds (${x(d.lower)} ${x(d.upper)})))
    (objective :probe ${name(d.probe)} :stat final :sense target :target ${qty(d.target, d.unit)})
    ${cap ? `(constraint "final_cap" :probe ${name(d.capProbe)} :stat final :relation at-most :limit ${qty(d.cap, d.capUnit)})` : ''}
    (optimizer :method auto :gradient-tol 1e-4 :kkt-tol 1e-6 :max-iters 30))`;
}

export function createObservatory({engine, cli, packs = null, deadline = 60000, repoRoot, results} = {}) {
  const root = resolve(repoRoot || join(here, '../..'));
  const seeds = join(root, 'data/matdb/seed-v1');
  const materialIds = async () => (await readdir(seeds, {withFileTypes:true}))
    .filter(d => d.isDirectory() && /^[a-z0-9][a-z0-9-]*$/.test(d.name)).map(d => d.name).sort();
  const keep = results ? resolve(results) : null;
  const runtime = process.env.OBSERVATORY_WASM_DIR
    ? resolve(process.env.OBSERVATORY_WASM_DIR) : join(root, 'crates/fs-runtime-wasm/target/observatory-web');
  const glue = join(runtime, 'fs_runtime_wasm.js'), wasm = join(runtime, 'fs_runtime_wasm_bg.wasm');
  const runtimeFiles = new Map([
    ['/runtime/fs_runtime_wasm.js', [glue, 'text/javascript']],
    ['/runtime/fs_runtime_wasm_bg.wasm', [wasm, 'application/wasm']],
    ['/runtime/study/heatsink-compliance', [join(root, 'examples/heatsink-fan/heatsink-compliance.fsim'), 'text/plain; charset=utf-8']],
    ['/runtime/study/cooling-sensitivity', [join(root,'data/reference-project/cooling-sensitivity.fsim'), 'text/plain; charset=utf-8']],
    ...Object.keys(COOLING_PROJECTS).map(id =>
      ['/runtime/project/' + id, [join(root, id.startsWith('cooling-') ? 'data/reference-project' : 'examples/heatsink-fan', id + '.fsim'), 'text/plain; charset=utf-8']]),
    ...[...Object.keys(COOLING_STUDIES),'pulse-amplitude-adjoint','pulse-peak-adjoint'].map(id =>
      ['/runtime/study/' + id, [join(root, 'examples/native-uncertainty', id + '.fsim'), 'text/plain; charset=utf-8']]),
    ...[...UNCERTAINTY_STUDIES].map(([id, study]) =>
      ['/runtime/study/' + id, [join(root, 'examples/studies', study.name + '.fsim'), 'text/plain; charset=utf-8']]),
    ...Array.from(new Set([...GEOMETRY_STUDIES.values(), ...FIN_STUDIES.values()].map(study => study.name)), name =>
      ['/runtime/study/' + name, [join(root, 'examples/studies', name + '.fsim'), 'text/plain; charset=utf-8']]),
    ...ASSEMBLY_GALLERY.flatMap(entry => [...entry.materials, ...entry.interfaces].map((file, i) =>
      ['/runtime/pack/' + entry.id + '/' + i, [resolve(root, file), 'application/octet-stream']])),
  ]);
  engine = resolve(engine || join(root, 'target/release/examples/heated_section_sound' + (process.platform === 'win32' ? '.exe' : '')));
  cli = resolve(cli || join(root, 'target/release/frankensim' + (process.platform === 'win32' ? '.exe' : '')));
  const wallPlan = async () => {
    const plan = JSON.parse(await readFile(join(root,'examples/system-study/study.json'),'utf8'));
    if (plan.scene!=='wall.json' || plan.method!=='sobol' || plan.samples*plan.replicates*(2+plan.inputs.length)>2560)
      throw new Error('The wall study exceeds the local preset.');
    return {...plan,wall_s:Math.min(50,plan.wall_s)};
  };
  const token = randomBytes(32).toString('hex'); let active = null; let cancelActive = () => {};
  const liveSizing = new Map(); // Only the latest successful search for each of the three tracked studies.
  const liveSamples = new Map(); // The latest study and any resumable ledger per preset.
  const execute = (executable,args,dir,res,stdoutLimit,budgetMs=Math.min(deadline,60000),allowSampleCap=false) => new Promise((accept,reject)=>{
    if (res.destroyed) return reject(new Error('Browser disconnected before the next solver stage.'));
    if (budgetMs <= 0) return reject(new Error('Experiment exceeded its 60-second execution budget.'));
    const child=spawn(executable,args,{cwd:dir,shell:false,windowsHide:true,stdio:['ignore','pipe','pipe']});
    const stdout=[],stderr=[];let outSize=0,errSize=0,reason=null,killTimer,settled=false;
    const finish=err=>{
      if(settled)return;
      settled=true;
      clearTimeout(timer);clearTimeout(killTimer);res.off('close',disconnected);cancelActive=()=>{};
      if(err)return reject(err);
      accept({stdout:Buffer.concat(stdout).toString('utf8'),stderr:Buffer.concat(stderr).toString('utf8')});
    };
    const stop=message=>{
      if(reason||settled)return;
      reason=new Error(message);child.kill('SIGTERM');
      killTimer=setTimeout(()=>child.kill('SIGKILL'),1000);killTimer.unref();
    };
    cancelActive=()=>stop('Experiment cancelled.');
    const disconnected=()=>{if(!res.writableEnded)stop('Browser disconnected; experiment cancelled.');};
    res.once('close',disconnected);
    const timer=setTimeout(()=>stop('Experiment exceeded its 60-second execution budget.'),budgetMs);
    child.stdout.on('data',chunk=>{outSize+=chunk.length;if(outSize>stdoutLimit)stop('Native output exceeds its byte budget. Reduce the recorded sample count.');else stdout.push(chunk);});
    child.stderr.on('data',chunk=>{errSize+=chunk.length;if(errSize>256*1024)stop('Native diagnostics exceeded 256 KiB.');else stderr.push(chunk);});
    child.once('error',error=>{reason=reason||error;finish(reason);});
    child.once('close',code=>{
      if(reason)finish(reason);
      else if(code!==0){
        const out=Buffer.concat(stdout).toString('utf8'),err=Buffer.concat(stderr).toString('utf8');
        // Keep the native refusal so the viewer can show both measured endpoints.
        if (args[1]==='cooling-network' && args[2]==='search.json' && code===4) {
          try { if (missedFanBracket(JSON.parse(err))) return finish(null); } catch { /* ordinary refusal */ }
        }
        if (args[1]==='cooling-network-uq' && code===6) {
          try {
            const table=JSON.parse(out);
            if (table?.schema===FAN_SAMPLING && table.status==='inconclusive') return finish(null);
          } catch { /* ordinary refusal */ }
        }
        // fs-cli returns a full receipt on budget exhaustion, even though
        // the process exits nonzero. Do not publish its partial best point.
        if (args[1] === 'study') {
          let study;
          try { study = JSON.parse(out); } catch { /* plain diagnostic below */ }
          if (study?.receipt?.driver==='system-section-study-v1') {
            const r = study.receipt;
            return finish(new Error(study.result?.failure ||
              `Wall study stopped after ${r.samples_completed} of ${r.samples_planned} solves (${r.termination}).`));
          }
          // Exit 6 can also mean a deadline. Accept a pause only when
          // this invocation specified a count and the CLI reached it.
          if (allowSampleCap && code === 6 && study?.status === 'budget-exhausted') {
            const r = study.receipt;
            if (r?.termination === 'lifetime-sample-budget') return finish(null);
            if (r?.termination === 'invocation-sample-budget' && args.includes('--budget')) return finish(null);
            if (r?.termination === 'wall-budget' && r.samples_planned === 8 &&
                Number.isInteger(r.samples_completed) && r.samples_completed >= 0 && r.samples_completed <= 8)
              return finish(new Error(`Heatsink study reached its 50-second limit after ${r.samples_completed} of 8 samples. No probability decision. Try again when the machine is less busy.`));
          }
          if (study?.study_status === 'budget-exhausted') {
            const reason = study.receipt?.stop_reason || 'evaluation or time limit';
            return finish(new Error('Study budget exhausted (' + reason + '). No completed design. Review the bounds and limit.'));
          }
        }
        if (args[1]==='system' || args[1]==='electrothermal' || args[1]==='report') {
          let diagnostic;
          // report writes a refusal summary to stdout and its reason to stderr.
          try { diagnostic = JSON.parse(args[1]==='report' ? err : out || err); } catch { /* preserve plain diagnostics below */ }
          if (args[1]==='report' && diagnostic?.schema==='frankensim.cli.diagnostic.v1'
              && diagnostic.command==='report' && typeof diagnostic.message==='string')
            return finish(new Error(`${diagnostic.message.slice(0,2400)} (${diagnostic.code})`));
          if (args[3]==='--layers' && diagnostic?.code==='electrothermal-usage')
            return finish(new Error('This engine does not support electrothermal --layers. Rebuild fs-cli for steady results. The separate copper trace pulse and cooldown example runs with the system engine.'));
          if ((['frankensim.system.diagnostic.v0','frankensim.electrothermal.diagnostic.v1'].includes(diagnostic?.schema) ||
               (diagnostic?.status==='refused' && diagnostic.command==='system' && /^pipe-wave-/.test(diagnostic.code))) &&
              typeof diagnostic.message==='string')
            return finish(new Error(`Native solver refused the experiment. ${diagnostic.message.slice(0,2800)} (${diagnostic.code})`));
        }
        finish(new Error(`Native solver refused the experiment. ${(err||out).slice(-3000)}`));
      } else finish(null);
    });
    // A request can disconnect while its generated input file is being written.
    if(res.destroyed)stop('Browser disconnected; experiment cancelled.');
  });
  const server = http.createServer(async (req, res) => {
    const port = server.address().port;
    const hosts = [`127.0.0.1:${port}`, `localhost:${port}`];
    const send = (status, value) => { if (!res.destroyed && !res.writableEnded) {
      res.writeHead(status, {'Content-Type': 'application/json; charset=utf-8'}); res.end(JSON.stringify(value));
    }};
    res.setHeader('Cache-Control', 'no-store'); res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'no-referrer');
    res.setHeader('Content-Security-Policy', "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; connect-src 'self'; media-src 'self' blob:; base-uri 'none'; frame-ancestors 'none'; form-action 'none'");
    if (!hosts.includes(req.headers.host)) return send(403, {error: 'Only loopback hosts are accepted.'});
    if (req.headers.origin && req.headers.origin !== `http://${req.headers.host}`) return send(403, {error: 'Cross-origin requests are refused.'});
    if (req.headers['sec-fetch-site'] && !['same-origin', 'none'].includes(req.headers['sec-fetch-site'])) return send(403, {error: 'Cross-site requests are refused.'});
    const path = req.url;
    try {
      if (req.method === 'GET' && path === '/api/status') return send(200, {ready: await ready(engine),
        system_ready: await ready(cli), system_build:SYSTEM_BUILD,
        wasm_ready: await readableFile(glue) && await readableFile(wasm),
        busy: !!active, material: packs ? 'packs' : 'synthetic', token, build: BUILD});
      if (req.method === 'GET' && path === '/api/materials') {
        const sources = await materialIds(), examples = {};
        const folder = join(root,'examples/material-discovery');
        for (const f of await readdir(folder,{withFileTypes:true})) {
          if (!f.isFile() || !f.name.endsWith('.json')) continue;
          const id = f.name.slice(0,-5);
          if (sources.includes(id)) examples[id] = await readFile(join(folder,f.name),'utf8');
        }
        return send(200,{sources,examples});
      }
      if (req.method === 'GET' && path.startsWith('/api/system/examples/')) {
        const id = path.slice('/api/system/examples/'.length);
        const steady = Object.hasOwn(STEADY_EXAMPLES,id);
        const pipe = Object.hasOwn(PIPE_EXAMPLES,id);
        if (!steady && !pipe && !Object.hasOwn(SYSTEM_EXAMPLES,id)) return send(404, {error:'Unknown system example.'});
        const file = join(root, 'examples', steady ? STEADY_EXAMPLES[id].file : (pipe?'scenes/':'system/')+id+'.json');
        if (!await readableFile(file)) return send(503, {error:'Tracked system example unavailable.'});
        const source = await readFile(file, 'utf8');
        readSystemScene(source,{draft:true});
        return send(200, {source,plan:id==='layered_wall' ? await wallPlan() : undefined});
      }
      if (req.method === 'GET' && path === '/api/assemblies') return send(200, {
        ready: await ready(cli), build: SYSTEM_BUILD, assemblies: galleryCatalog()});
      if (req.method === 'GET' && path.startsWith('/api/assemblies/')) {
        const entry = galleryEntry(path.slice('/api/assemblies/'.length));
        if (!entry) return send(404, {error: 'Unknown gallery assembly.'});
        const filePath = resolve(root, entry.file);
        if (!await readableFile(filePath)) return send(503, {error: `Tracked gallery file unavailable: ${entry.file}`});
        const source = await readFile(filePath, 'utf8');
        return send(200, {id: entry.id, title: entry.title, file: entry.file, analyses: [...entry.analyses],
          defaultAnalysis: entry.defaultAnalysis, summary: entry.summary,
          packCount: entry.materials.length + entry.interfaces.length, source});
      }
      if (req.method === 'GET' && runtimeFiles.has(path)) {
        const [file, type] = runtimeFiles.get(path);
        if (!await readableFile(file)) return send(404, {error: 'Assembly runtime or tracked pack unavailable.'});
        const bytes = await readFile(file);
        res.writeHead(200, {'Content-Type': type}); return res.end(bytes);
      }
      if (req.method === 'GET' && Object.hasOwn(assets, path)) {
        if (path === '/otis-worker.mjs' || path === '/assembly-worker.mjs') {
          res.setHeader('Content-Security-Policy', "default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; connect-src 'self'");
        }
        const file = assets[path]; const bytes = await readFile(join(here, file));
        res.writeHead(200, {'Content-Type': `${types[file.split('.').at(-1)]}; charset=utf-8`}); return res.end(bytes);
      }
      const study = path === '/api/assembly/study';
      const truss = path === '/api/truss';
      const cooling = path === '/api/cooling/run';
      const material = path === '/api/materials';
      if ((!truss && !study && !cooling && !material && !['/api/run','/api/system/run','/api/assembly/run'].includes(path)) || req.method !== 'POST') return send(404, {error: 'Not found.'});
      if (req.headers['x-observatory-token'] !== token) return send(403, {error: 'Missing local session token. Reload the page.'});
      if (req.headers['content-type']?.split(';')[0] !== 'application/json') return send(415, {error: 'Use application/json.'});
      // An aborted fetch can enable the next run before the old child exits.
      // Wait for its cleanup, but never queue work behind a live experiment.
      if (active?.response.destroyed) await active.done;
      if (res.destroyed) return;
      if (active) return send(409, {error: 'Another experiment is still running. Cancel it or wait for completion.'});
      const system=path==='/api/system/run', assembly=study || path==='/api/assembly/run';
      // A JSON string can take six bytes to encode one control character.
      const bodyLimit=system?SYSTEM_LIMITS.bytes*6+64:assembly?ASSEMBLY_LIMITS.bytes*6+1024:4096;
      const raw=await body(req,material ? 64*1024 : bodyLimit);
      const includeReport = path === '/api/assembly/run' && raw && Object.hasOwn(raw, 'includeReport')
        ? raw.includeReport : false;
      if (typeof includeReport !== 'boolean') throw new Error('includeReport must be true or false.');
      if (path === '/api/assembly/run' && raw) delete raw.includeReport;
      const card = material && raw && Object.hasOwn(raw,'conductivity') && Object.keys(raw).length===1
        ? conductivityCard(raw.conductivity) : null;
      if (material && !card) {
        const hold = raw?.observer==='creep', fields = ['height_mm','area_mm2','duration_s'];
        if (!raw || typeof raw.id !== 'string' || Object.keys(raw).some(k=>k!=='id' && k!=='request' &&
            !(k==='observer' && (hold || raw.observer==='reflectance' || raw.observer==='cycle') && typeof raw.request==='string') &&
            !(hold && fields.includes(k)))
            || !(await materialIds()).includes(raw.id))
          throw new Error('Choose a material source from the local catalog.');
        if (hold && fields.some(k=>!Number.isFinite(raw[k]) || raw[k]<=0))
          throw new Error('Supply a positive joint height, area and duration.');
        if (Object.hasOwn(raw,'request')) {
          const q = typeof raw.request==='string' && JSON.parse(raw.request);
          if (q?.schema!=='frankensim.discovery.v1' || (!['properties','materials'].includes(q.target) &&
              (raw.observer || !isInterfaceTarget(q.target))))
            throw new Error('Choose a property pack, a material card or two ordered surface states. Observers require bulk data.');
        }
      }
      const sweep = system && raw?.study==='layered_wall';
      if(system&&(!raw||typeof raw!=='object'||Array.isArray(raw)||Object.keys(raw).some(k=>k!=='scene' && !(sweep && (k==='study' || k==='ranges')))))
        throw new Error('Expected one system scene; executable paths and process options are not accepted.');
      const systemScene = system ? readSystemScene(raw.scene) : null;
      const sweepPlan = sweep ? wallStudyPlan(await wallPlan(),raw.ranges) : null;
      if (sweep) {
        const s = systemScene.scene;
        if (s.schema!==SECTION || s.budget.max_cells>128 || s.budget.max_iterations>256 ||
            typeof s.materials.foam?.source!=='string' || !Number.isFinite(s.materials.foam.conductivity_w_m_k) ||
            !Number.isFinite(s.segments.cold?.resistance_m2_k_w) || !Number.isFinite(s.probes.sensor?.point_m?.[0]))
          throw new Error('The study needs the layered wall inputs and at most 128 cells and 256 iterations per solve.');
      }
      if (truss && (!Number.isFinite(raw?.loadKn) || raw.loadKn<1 || raw.loadKn>200 ||
          Object.keys(raw).some(k=>k!=='loadKn' && k!=='pullKn') ||
          ('pullKn' in raw && (!Number.isFinite(raw.pullKn) || raw.pullKn<0 || raw.pullKn>200))))
        throw new Error('Supply a 1–200 kN downward load and an optional separate 0–200 kN pull.');
      const input = truss ? raw : material ? (card ?? raw) : cooling ? coolingProject(raw, root) : system ? systemScene.scene
        : assembly ? readAssemblyRequest(study ? raw?.model : raw) : validateInputs(raw);
      const fin = study && Object.hasOwn(raw, 'objective');
      const geometry = fin || (study && Object.hasOwn(raw, 'target'));
      const tracked = geometry || (study && Object.hasOwn(raw, 'limit'));
      const preset = fin ? FIN_STUDIES.get(raw.objective)
        : tracked && (geometry ? GEOMETRY_STUDIES : UNCERTAINTY_STUDIES).get(input.entry.id);
      const quantity = tracked && (geometry ? raw.target : raw.limit);
      const compareSlab = study && Object.hasOwn(raw, 'thickness_m');
      if (compareSlab && (!tracked || geometry || input.entry.id !== 'srm1453_slab' || !coveredSlab(raw.thickness_m)))
        throw new Error('Use the slab uncertainty study with the full ±0.25 mm tolerance inside 12.86–13.88 mm.');
      if (fin && (preset?.model !== input.entry.id || input.source !== null
          || input.analysis !== preset.analysis || Object.keys(raw).length !== 2))
        throw new Error('Choose a supported fin objective on the original transient model.');
      if (tracked && !fin && (!preset || input.source !== null || input.analysis !== preset.analysis
          || Object.keys(raw).length !== (compareSlab ? 3 : 2) || quantity?.unit !== preset.unit || Object.keys(quantity).length !== 2
          || !Number.isFinite(quantity.value) || quantity.value <= 0))
        throw new Error('Use a tracked model and a positive target or upper limit in its declared unit.');
      const studySource = study && !tracked ? sourceStudy(raw, input, root) : null;
      const usesCli = system || assembly || cooling || material || truss;
      if (!usesCli && packs && input.resistivity !== 1) throw new Error('Pack materials cannot be rescaled. Set resistivity scale to 1.');
      if (!await ready(usesCli ? cli : engine)) return send(503, {error: `Native engine is unavailable. Run: ${usesCli ? SYSTEM_BUILD : BUILD}`});
      let assemblySource = null, materialPaths = null, interfacePaths = null;
      if (assembly) {
        const {entry, source} = input;
        materialPaths = entry.materials.map(rel => resolve(root, rel));
        interfacePaths = entry.interfaces.map(rel => resolve(root, rel));
        for (const packPath of [...materialPaths, ...interfacePaths]) {
          if (!await readableFile(packPath)) return send(503, {error: `Tracked material pack unavailable for ${entry.id}.`});
        }
        if (source !== null) {
          assemblySource = source;
        } else {
          const trackedPath = resolve(root, entry.file);
          if (!await readableFile(trackedPath)) return send(503, {error: `Tracked gallery file unavailable: ${entry.file}`});
          assemblySource = await readFile(trackedPath, 'utf8');
        }
      }
      if (active) return send(409, {error: 'Another experiment started while this request was being admitted.'});
      if (res.destroyed) return;
      const {promise:done, resolve:release} = Promise.withResolvers();
      active = {response:res, done};
      let dir, completed, savedStudy;
      try {
        if (keep) await mkdir(keep, {recursive:true, mode:0o700});
        dir = await mkdtemp(join(keep || tmpdir(), keep && assembly ? input.entry.id + '-' : 'frankensim-observatory-'));
        dir = await realpath(dir);
        if (res.destroyed) return;
        const budgetEnd = Date.now() + Math.min(deadline, 60000);
        const remaining = () => Math.max(0, budgetEnd - Date.now());
        const ledgerStudy = async (spec,driver,allowSampleCap=false,db='study.db',batch=0) => {
          const ledger = join(dir,db);
          const args = input.resume ? ['--resume',input.resume,ledger] : [spec,ledger];
          if (batch) args.push('--budget',String(batch));
          const start = await execute(cli, ['--json','study',...args], dir, res, 256*1024, remaining(), allowSampleCap);
          if (res.destroyed) throw new Error('Study cancelled.');
          const {command, status, run, receipt} = JSON.parse(start.stdout);
          if (command !== 'study' || typeof run !== 'string' || !/^study-[a-f0-9]{64}$/.test(run) ||
              receipt?.driver !== driver || receipt.status !== status || (truss ? receipt.failure!=null : receipt.failure!==null) ||
              (!allowSampleCap && status !== 'completed'))
            throw new Error('The native study did not finish.');
          const result = await execute(cli, ['--json','report',run,ledger], dir, res, 256*1024, remaining());
          if (res.destroyed) throw new Error('Study cancelled.');
          const exported = JSON.parse(result.stdout), path = join(dir,run+'.json');
          if (exported.command !== 'report' || exported.status !== 'ok' || exported.run !== run ||
              exported.study_status !== status || exported.verification !== 'sealed-evidence' || (await stat(path)).size > MAX_BYTES)
            throw new Error('The native study report is missing or inconsistent.');
          const report = await readFile(path,'utf8'), r = JSON.parse(report);
          if (r.driver !== driver || r.study_id !== receipt.study_id || r.status !== status || r.termination !== receipt.termination)
            throw new Error('Study report and receipt disagree.');
          return {report, r, receipt, exported, run};
        };
        let sampleSource;
        if (cooling && (input.startup || input.target != null) && !input.resume) {
          // Recreate the tracked relative paths so the downloaded spec is also
          // runnable beside the example. No file paths come from the request.
          const folder = join(dir, 'examples/heatsink-fan');
          await mkdir(folder, {recursive:true});
          const materials = join(dir, 'data/reference-project');
          await mkdir(materials, {recursive:true});
          for (const name of ['heatsink.stl', input.startup ? 'heatsink-fan-pulse.fsim' : 'heatsink-fan.fsim'])
            await copyFile(join(input.folder, name), join(folder, name));
          sampleSource = await readFile(join(folder,input.startup ? 'heatsink-fan-pulse.fsim' : 'heatsink-fan.fsim'),'utf8');
          await copyFile(input.pack, join(materials, basename(input.pack)));
        }
        const solveGrid = async (folder,json,vtk) => {
          await writeFile(join(folder,'scene.json'),json,{flag:'wx'});
          const {stdout} = await execute(cli,['--json','cooling-cht','scene.json'],folder,res,256*1024,remaining());
          if (res.destroyed) throw new Error('Airflow solve cancelled.');
          if (!vtk) return {stdout};
          const path = join(folder,vtk);
          if ((await stat(path)).size > MESH_LIMITS.bytes) throw new Error('Airflow field exceeds the viewer limit.');
          return {stdout,field:await readFile(path,'utf8')};
        };
        if (truss) {
          const template = await readFile(join(root,'examples/marquee/truss-cantilever-2d.fsim'),'utf8');
          const load = '(load :at (2.0 0.5) :fx 0.0 :fy -100000.0)';
          if (template.split(load).length!==2) throw new Error('The tracked truss tip load changed.');
          let source = input.loadKn===100 ? template : template.replace(load,load.replace('100000.0',String(input.loadKn*1000)));
          if (input.pullKn) {
            const end = '    ))\n  (catalog';
            if (template.split(end).length!==2) throw new Error('The tracked load case list changed.');
            source = source.replace(end,`      (load-case :name "tip-pull"
        :loads (
          (load :at (2.0 0.5) :fx ${input.pullKn*1000} :fy 0.0)
        ))
${end}`);
          }
          const spec = join(dir,'cantilever.fsim');
          await writeFile(spec,source,{flag:'wx'});
          const {report,r,run,exported} = await ledgerStudy(spec,'truss-layout-study-v1');
          if (!r.members?.length || r.members.length!==r.grid?.selected_bars || !r.cut_list?.length ||
              !Number.isFinite(r.weights?.elastic_sized_mass_kg) || !r.elastic_check?.all_pass)
            throw new Error('The study did not produce a complete elastically checked layout.');
          const artifact = async (key,ext) => {
            const file = join(dir,run+ext);
            if (exported[key]!==file || (await stat(file)).size>MAX_BYTES) throw new Error('Missing or oversized truss '+key);
            return readFile(file,'utf8');
          };
          const drawing = await artifact('drawing_svg','.svg'), cuts = await artifact('cut_list_csv','.csv');
          const assembly = await artifact('assembly_fsim','.fsim');
          const governing = /^; Governing load case: \x60(tip-down|tip-pull)\x60/m.exec(assembly)?.[1];
          if (!governing || r.members.some(m=>m.elastic_stresses_pa?.length!==(input.pullKn?2:1)))
            throw new Error('Truss report and exported frame must identify the load cases.');
          completed = {report,source,drawing,cuts,assembly,governing};
          // The elastic check above is internal to sizing. Replay the emitted
          // frame separately and retain the study if this CLI cannot run it.
          try {
            const pack = 'steel-a36-onlinemetals-reference.fsmcdpk', db = join(dir,'frame.db');
            await copyFile(join(root,'examples/assemblies/packs',pack),join(dir,pack));
            const {stdout} = await execute(cli,['--json','run',run+'.fsim',db,'--materials',pack],dir,res,256*1024,remaining());
            const meta = JSON.parse(stdout);
            if (meta.command!=='run' || meta.status!=='completed' || meta.checker!=='pass' || !/^[0-9a-f]{64}$/.test(meta.run))
              throw new Error('The frame checker did not confirm a completed run.');
            const out = await execute(cli,['--json','explain',meta.run,db],dir,res,MAX_BYTES,remaining());
            const frame = readAnalysisReport(out.stdout,'Sized cantilever');
            if (frame.metadata?.run!==meta.run || !frame.analysis.probes.some(p=>p.name==='peak-axial-stress' && p.count>0))
              throw new Error('The frame report lacks the matching axial stress.');
            completed.replay = out.stdout;
          } catch (e) {
            if (res.destroyed) return;
            completed.frameError = e.message;
          }
        } else if (cooling && input.network) {
          const scene=JSON.parse(await readFile(input.network,'utf8'));
          fanProblem(scene);
          const load=scene.solid.component_power;
          load.total_w=load.components[0].watts=raw.heatW;
          scene.hydraulics.fan.temperature_k=raw.inletK;
          scene.hydraulics.fan.speed_ratio=raw.speedRatio;
          scene.fan_speed_design.temperature_limit_k=raw.limitK;
          const solve=async(name,model)=>{
            const source=JSON.stringify(model,null,2)+'\n';
            await writeFile(join(dir,name+'.json'),source,{flag:'wx'});
            const {stdout,stderr}=await execute(cli,['--json','cooling-network',name+'.json'],dir,res,128*1024,remaining());
            const report=stdout||stderr;
            if (keep) await writeFile(join(dir,name+'.report.json'),report,{flag:'wx'});
            return {source,report};
          };
          const forward=async(name,speed)=>(await solve(name,fixedFan(scene,speed))).report;
          const current=await forward('current',raw.speedRatio);
          const search=await solve('search',scene), result=JSON.parse(search.report);
          const missed=missedFanBracket(result), design=result.fan_speed_design;
          const checked=await forward('checked',missed ? 2 : design?.selected_speed_ratio);
          const lowerSpeed=missed ? .5 : design?.failed_lower?.speed_ratio;
          const lower=lowerSpeed==null ? null : await forward('lower',lowerSpeed);
          completed={schema:FAN_STUDY,...search,current,checked,lower};
          if (raw.variation) {
            const {base,plan,args}=fanSampling(scene,missed?2:design.selected_speed_ratio,raw.variation);
            for (const [file,value] of [['fan-base.json',base],['fan-ranges.json',plan]]) {
              await writeFile(join(dir,file),JSON.stringify(value,null,2)+'\n',{flag:'wx'});
            }
            const {stdout}=await execute(cli,['--json',...args],dir,res,128*1024,remaining());
            completed.variation=raw.variation;
            completed.sampling=stdout;
            if (keep) await writeFile(join(dir,'fan-sampling.json'),stdout,{flag:'wx'});
          }
          readFanStudy(completed,raw);
          if (keep) await writeFile(join(dir,'fan-comparison.json'),JSON.stringify(completed),{flag:'wx'});
        } else if (cooling && input.board) {
          const scene=JSON.parse(await readFile(input.board,'utf8'));
          if (scene.voxel_m!==.001 || scene.size_m.join()!=='0.01,0.004,0.002' ||
              scene.components.map(c=>c.name).join()!=='U1,U2' || scene.transient.steps!==100 ||
              scene.transient.time_step_s!==.25 || scene.solids.some(s=>s.stl) ||
              scene.grid_convergence || scene.study || scene.limits.wall_seconds!==10)
            throw new Error('Review the changed two-package board before running it.');
          const power={upstream:[.02,0],shared:[.01,.01],downstream:[0,.02]}[raw.load];
          scene.components.forEach((part,i)=>{part.power_w=power[i];});
          if (raw.drive==='steady') delete scene.transient;
          if (raw.drive==='startup') delete scene.transient.power_schedule;
          const vtk='board-'+raw.load+'-'+raw.drive+'.vtr';
          scene.output={vtk};
          const source=JSON.stringify(scene,null,2)+'\n';
          const {stdout,field}=await solveGrid(dir,source,vtk);
          const snapshot=chtSnapshot(stdout,time=>parseVTK(field,{title:vtk,lengthUnit:'m',time}));
          const {junctions,history}=snapshot.cht;
          if (snapshot.mesh.cell_count!==80 || junctions?.length!==2 ||
              junctions.some((c,i)=>c.name!==scene.components[i].name || c.power!==(raw.drive==='pulse'?0:power[i])) ||
              (raw.drive==='steady' ? !!history : history?.time_s.length!==100 || history.time_s.at(-1)!==25))
            throw new Error('Junction results do not match the board experiment.');
          completed={snapshot,files:{scene:source,field}};
        } else if (cooling && input.recheck) {
          const scene=JSON.parse(await readFile(input.finAirflow,'utf8'));
          if (scene.voxel_m!==.001 || scene.size_m.join()!=='0.016,0.008,0.006' ||
              scene.solids.some(s=>s.stl) || scene.output || scene.transient)
            throw new Error('Review the changed fin geometry before refining it.');
          scene.sources[0].power_w=raw.heatW;
          const variant=finVariant(scene,input.recheck,input.study?'study':'fine');
          const source=JSON.stringify(variant,null,2)+'\n';
          const {stdout,field}=await solveGrid(dir,source,variant.output.vtk);
          completed={source,report:stdout,field};
        } else if (cooling && input.finAirflow) {
          const scene=JSON.parse(await readFile(input.finAirflow,'utf8'));
          if (scene.study?.parallelism!==1 || scene.limits?.wall_seconds!==4 ||
              scene.solids.some(s=>s.stl) || scene.output || scene.study.parameters.length!==2 ||
              scene.study.parameters[0].values.length!==4 || scene.study.parameters[1].values.length!==3)
            throw new Error('Review the changed fin study before solving.');
          scene.sources[0].power_w=raw.heatW;
          scene.study.constraints[0].max=raw.limitK;
          const source=JSON.stringify(scene,null,2)+'\n';
          const {stdout:report}=await solveGrid(dir,source);
          const {rows}=readFinStudy(scene,report);
          // Native study evaluations omit VTR files. Replay only completed
          // designs, serially, including those that exceeded the chip limit.
          const grids=[];
          for (const row of rows) {
            if (res.destroyed) return;
            if (row.reason) {grids.push(null); continue;}
            const variant=finVariant(scene,row), folder=join(dir,'fin-'+row.index);
            await mkdir(folder);
            const {stdout,field}=await solveGrid(folder,JSON.stringify(variant),variant.output.vtk);
            grids.push({report:stdout,field});
          }
          completed={schema:FIN_STUDY_SCHEMA,source,report,grids};
        } else if (cooling && input.cht) {
          const scene = JSON.parse(await readFile(input.cht,'utf8'));
          const inlet = scene.faces['x-'];
          if (scene.schema !== 'frankensim.cooling-cht.v1' || scene.sources.length !== 1 ||
              scene.solids.some(s => s.stl) || inlet.type !== 'inlet' || inlet.temperature_k !== 300)
            throw new Error('Review the changed airflow example before solving.');
          if (input.wake) {
            const {transient,solver} = scene;
            if (transient?.steps !== 40 || transient.time_step_s !== 0.0005 || transient.flow !== 'unsteady' ||
                transient.inlet_schedule.flat().join() !== '0,0,0.005,1' || inlet.velocity_m_s.join() !== '2,0,0' ||
                scene.sources[0].name !== 'heated-obstacle' || solver.sgs?.model !== raw.model || solver.sgs.usage !== 'exploration')
              throw new Error('Review the changed wake example before solving.');
          } else {
            if (scene.voxel_m !== 0.001 || scene.size_m.join() !== '0.06,0.02,0.014' ||
                scene.sources[0].name !== 'chip' || inlet.velocity_m_s.join() !== '0.25,0,0')
              throw new Error('Review the changed duct example before solving.');
            inlet.velocity_m_s[0] = raw.inletSpeed;
          }
          scene.sources[0].power_w = raw.heatW;
          scene.limits.wall_seconds = 50;
          const vtk = input.wake ? 'wake-'+raw.model+'-'+raw.heatW+'W.vtr' : 'duct.vtr';
          scene.output = {vtk};
          const source = JSON.stringify(scene,null,2)+'\n';
          const {stdout,field} = await solveGrid(dir,source,vtk);
          let snapshot;
          if (input.wake) {
            const readGrid = ({stdout,field}) => chtSnapshot(stdout,time=>parseVTK(field,{title:vtk,lengthUnit:'m',time}));
            snapshot = readGrid({stdout,field});
            if (snapshot.cht.model !== raw.model || snapshot.cht.history?.time_s.length !== 40 ||
                snapshot.mesh.cell_count !== (raw.model==='wale'?288:256) || Math.abs(snapshot.cht.heat-raw.heatW)>1e-9)
              throw new Error('Wake result does not match the request.');
            if (raw.playback) {
              // Same inputs, initial state and step size. Only the stopping
              // step changes. Run serially inside the original job deadline.
              const frames=[];
              for (let steps=1;steps<scene.transient.steps;steps++) {
                if (res.destroyed) return;
                const folder=join(dir,'step-'+steps);
                await mkdir(folder);
                const transient={...scene.transient,steps};
                frames.push(readGrid(await solveGrid(folder,JSON.stringify({...scene,transient}),vtk)));
              }
              frames.push(snapshot);
              snapshot=joinFrames(frames,snapshot.cht.history.time_s);
            }
          } else {
            const title = 'Duct · '+raw.heatW+' W · '+raw.inletSpeed+' m/s';
            const grid = parseVTK(field,{title,lengthUnit:'m'});
            grid.source = {model:'cooling-cht · SIMPLEC · 1 mm voxels',
              material:'Aluminium plate fins, dry air at 300 K. Heat is applied to the 100 chip cells.',
              notes:['Steady laminar flow. The CLI reports SI temperature, velocity and pressure at cell centres. Material 0 is air and 1 is aluminium.',
                'One grid resolution. No mesh convergence, hardware validation or ledger-backed compliance decision.']};
            snapshot = ductSnapshot(grid,stdout,raw.inletSpeed);
            if (snapshot.duct.heat !== raw.heatW) throw new Error('Duct heat input does not match the request.');
          }
          completed = {snapshot,files:{scene:source,field}};
        } else if (cooling && input.startup) {
          const folder = join(dir,'examples/native-uncertainty');
          await mkdir(folder);
          const source = await readFile(input.startup,'utf8');
          if (source.split(':qoi').length !== 2 || !source.includes(':qoi "temperature-peak"') ||
              !/:samples 8\s/.test(source) || !/:seed 29\s/.test(source))
            throw new Error('Review the changed startup study before comparing samples.');
          const observe = async (name, text) => {
            const spec = join(folder,name+'.fsim');
            await writeFile(spec,text,{flag:'wx'});
            const study = await ledgerStudy(spec,'native-cooling-uncertainty-v1',false,name+'.db');
            if (study.receipt.samples_completed !== 8 || study.receipt.samples_planned !== 8)
              throw new Error('Incomplete startup study receipt.');
            return study;
          };
          // The adjoint adds one nominal solve before sampling. Keep the
          // original endpoint study as an independent check on all eight runs.
          const peak = await observe('peak',input.adjoint ? await readFile(input.adjoint,'utf8') : source);
          const final = await observe('final',source.replace(':qoi "temperature-peak"',':qoi "temperature-max"'));
          const {control} = readStartupPair(peak.r,final.r,raw.id);
          if (Boolean(input.adjoint) !== Boolean(control) || (control &&
              (peak.r.mean_control.calibration.model !== peak.receipt.model || !peak.receipt.mean_control_state)))
            throw new Error('The requested startup adjoint does not match the study receipt.');
          liveSamples.set(raw.id,{study:peak.r,final:final.r,source:sampleSource});
          completed = {peak:peak.report, final:final.report};
        } else if (cooling && (input.target != null || input.sensitivity)) {
          const prior = input.resume ? liveSamples.get(raw.id) : null;
          const spec = join(dir,input.sensitivity?'study.fsim':'examples/heatsink-fan/study.fsim');
          let source;
          if (input.resume) {
            if (prior?.resume !== input.resume) throw new Error('This checkpoint is no longer active. Start the study again.');
            source = prior.studySource;
            sampleSource = prior.source;
            for (const [name,bytes] of prior.ledger) await writeFile(join(dir,name),bytes,{flag:'wx'});
          } else if(input.sensitivity) {
            source=plateSensitivityStudy(await readFile(join(input.sensitivity,'cooling-sensitivity.fsim'),'utf8'));
            for(const file of ['plate.stl','aa6061.fsmcdpk','cooling-reference.fsim'])
              await copyFile(join(input.sensitivity,file),join(dir,file));
            sampleSource=await readFile(join(dir,'cooling-reference.fsim'),'utf8');
            await writeFile(spec,source,{flag:'wx'});
          } else {
            const original = await readFile(join(input.folder,'heatsink-compliance.fsim'),'utf8');
            source = input.full ? original : quickHeatsinkStudy(original,input.target);
            await writeFile(spec,source,{flag:'wx'});
          }
          const count = prior?.study.samples_evaluated ?? 0;
          // Later draws cost more as the ledger grows. Leave time to export
          // the report inside the same 60 s deadline as the initial solve.
          const batch = input.sensitivity ? 8 : input.full ? (count === 0 ? 8 : count < 16 ? 4 : 2) : 0;
          const {report,r,receipt,run} = await ledgerStudy(spec,'native-cooling-uncertainty-v1',true,'study.db',batch);
          const {paused} = input.sensitivity ? readPlateSensitivity(r) : readProbabilityStudy(r);
          const n = r.samples_evaluated;
          if (receipt.samples_completed !== n || receipt.samples_planned !== r.samples_planned ||
              r.samples_planned !== (input.sensitivity ? 16 : input.full ? 32 : 8) || n <= count || n > count+(batch || 8) ||
              (paused && (!batch || n !== count+batch || !/^[0-9a-f]{64}$/.test(receipt.checkpoint))) ||
              (prior && (prior.study.study_id !== r.study_id || prior.study.temperature_limit_k !== r.temperature_limit_k ||
                JSON.stringify(prior.study.observations) !== JSON.stringify(r.observations.slice(0,count)))) ||
              new Set(r.observations.map(s => s.run)).size !== n)
            throw new Error('The study report does not match the requested budget or previous observations.');
          if(input.sensitivity){
            if(r.seed!=='29' || r.observations.some(({parameters:[p,t]})=>p<4 || p>6 || t<294 || t>300))
              throw new Error('The sensitivity report does not match the selected plate study.');
          } else if (r.compliance.required_probability !== input.target ||
              r.seed !== '31' || r.compliance.alpha !== 0.05 || r.compliance.min_decision_samples !== 8 ||
              r.observations.some(({parameters:p,run,project_hash,qoi_receipt}) =>
                ![run,project_hash,qoi_receipt].every(v => typeof v === 'string' && /^[0-9a-f]{64}$/.test(v)) ||
                p.length !== 2 || p[0]<2.5 || p[0]>3.5 || p[1]<293.15 || p[1]>313.15))
            throw new Error('The probability report does not match the selected heatsink study.');
          savedStudy = {study:r,source:sampleSource};
          if (paused) Object.assign(savedStudy,{resume:run,studySource:source,ledger:await keepLedger(dir)});
          completed = {report, source, resume:savedStudy.resume};
        } else if (cooling) {
          // The study exports the project from the governing observation.
          // Solve that exact source in a fresh ledger, never a rounded UI value.
          let projectFile = input.project, design, study;
          const trial = input.sample ? sampleTrial(liveSamples.get(raw.id),raw)
            : raw.trialRun ? sizingTrial(liveSizing.get(raw.id), raw) : null;
          if (input.study && !trial) {
            const {report,r,receipt,exported,run} = await ledgerStudy(input.study,input.driver);
            projectFile = join(dir,run+'.fsim');
            if (exported.selected_project !== projectFile || !receipt.selected_project ||
                receipt.evaluations_completed !== r.evaluations_completed || (await stat(projectFile)).size > 256*1024)
              throw new Error('The sizing study lacks a matching selected project.');
            design = report;
            study = r;
          }
          const source = trial ? trial.source : coolingProjectSource(await readFile(projectFile, 'utf8'),raw);
          const name = coolingProjectName(raw);
          const project = join(dir, name);
          await writeFile(project, source, {flag:'wx'});
          const ledger = join(dir, 'ledger.db');
          const invoke = async (command, args, status) => {
            const result = await execute(cli, ['--json', command, project, ...args], dir, res, 256 * 1024, remaining());
            const receipt = JSON.parse(result.stdout);
            if (receipt?.schema !== 'frankensim.cli.result.v1' || receipt.command !== command || receipt.status !== status)
              throw new Error('Cooling ' + command + ' did not complete.');
            return receipt;
          };
          await invoke('import', [input.body, ledger, '--unit', 'm', '--max-hole-edges', '0'], 'ok');
          if (res.destroyed) return;
          const materials = ['--materials',input.pack];
          if (input.surface) materials.push('--materials',input.surface);
          const {run, package_root:rootHash, checker} = await invoke('run', [ledger,...materials], 'completed');
          if (res.destroyed) return;
          if (typeof run !== 'string' || !/^[0-9a-f]{64}$/.test(run)) throw new Error('Invalid cooling run identifier.');
          const title = run + '.field.vtu';
          const field = join(dir, title), report = join(dir, run + '.report.json');
          const htmlFile = join(dir, run + '.report.html'), evidenceFile = join(dir, run + '.fspkg');
          const [jsonSize, fieldSize, htmlSize, packageSize] =
            await Promise.all([report, field, htmlFile, evidenceFile].map(async file => (await stat(file)).size));
          if (jsonSize > MAX_BYTES || jsonSize + fieldSize > MESH_LIMITS.bytes || htmlSize + packageSize > MAX_BYTES)
            throw new Error('Cooling output exceeds the report, mesh or evidence byte limit.');
          const html = await readFile(htmlFile, 'utf8'), evidence = await readFile(evidenceFile, 'utf8');
          const pkg = JSON.parse(evidence);
          if (!html.includes(run) || pkg?.format_version !== 9 || typeof rootHash !== 'string' ||
              !/^[0-9a-f]{64}$/.test(rootHash) || pkg.merkle_root !== rootHash)
            throw new Error('Cooling report or package disagrees with the native run receipt.');
          const xml = await readFile(field, 'utf8');
          const snapshot = coolingSnapshot(await readFile(report, 'utf8'), time =>
            parseVTK(xml, {title, time, lengthUnit:'m'}), design);
          if (input.adaptive && !snapshot.cooling.adaptive)
            throw new Error('The native report lacks the requested adaptive mesh comparison.');
          snapshot.source.model = name;
          if (input.sample) {
            const {field,point,endpoint} = snapshot.cooling;
            if (checker !== 'pass' || (trial.pulse ? endpoint?.time !== 2 : endpoint != null) ||
                snapshot.mesh.fields[field].values[0][point] !== trial.final ||
                !matchesCoolingSample(JSON.parse(snapshot.cooling_report),snapshot.cooling,trial.observation,trial.final))
              throw new Error('The replayed field does not match this study sample.');
            snapshot.source.material = trial.detail;
          } else if (trial) {
            if (checker !== 'pass' || (raw.id === 'pulse-design' && snapshot.cooling.endpoint?.time !== 2) ||
                !matchesSizingObservation(JSON.parse(snapshot.cooling_report),snapshot.cooling,trial.observation))
              throw new Error('The replayed field does not match this sizing trial.');
            snapshot.source.material = 'Sizing trial. '+trial.detail;
          } else if (input.study) {
            if (checker !== 'pass') throw new Error('The selected project did not pass the native package check.');
            if (snapshot.cooling.design.pulse) {
              const steps = [...source.matchAll(/\(step :until ([\d.]+)s :watts ([\d.eE+-]+)kg·m\^2·s\^-3\)/g)];
              if (steps.length !== 2 || Number(steps[0][1]) !== 0.25 || Number(steps[1][1]) !== 2 ||
                  Number(steps[0][2]) !== 20*snapshot.cooling.design.value || Number(steps[1][2]) !== 0)
                throw new Error('Selected project does not reproduce the tracked startup pulse.');
            }
            snapshot.source.material = snapshot.cooling.design.pulse
              ? 'Fan-cooled heatsink. The startup pulse uses synthetic heat capacity. The field shows the end of the governing case.'
              : snapshot.cooling.design.fan
              ? 'AA6061 heatsink. Replayed the governing case at the selected fan speed. Illustrative fan curve and efficiency.'
              : 'AA6061 reference plate. Replayed the selected delivered power under the declared steady conditions.';
            liveSizing.set(raw.id,{study,source});
          } else if (input.placement) {
            // This v8 example has no fan-efficiency declaration. Preserve its
            // temperature-only output instead of borrowing another fan's data.
            const heating = input.placement === 'distributed' ? 'distributed through the metal on the footprint mesh'
              : 'entering a 20 × 20 mm footprint at the ' + input.placement + ' of the base';
            snapshot.source.material = 'AA6061 heatsink at ' + input.speed + '% fan speed. 3 W ' + heating +
              '. Illustrative fan curve. No pressure-drop or fan-power estimates requested.';
          } else if (input.speed != null) {
            if (!snapshot.cooling.fan) throw new Error('The heatsink report lacks estimated pressure drop or fan input.');
            if (input.steady) snapshot.source.material = 'AA6061 heatsink at ' + input.speed + '% fan speed. ' +
              input.steady.heatW + ' W distributed through the metal, ' + input.steady.inletK +
              ' K inlet. Illustrative fan curve and efficiency.';
            if (input.pulse) {
              if (snapshot.cooling.endpoint?.time !== 2) throw new Error('Expected the startup field at 2 s.');
              snapshot.source.material = 'AA6061 conductivity. Illustrative fan at ' + input.speed + '%. 20 W for 0.25 s, then off. ' +
                (raw.id === 'heatsink-fan-enthalpy' ? 'Synthetic latent heat storage. Temperature alone cannot determine liquid fraction.'
                  : 'Synthetic constant volumetric heat capacity.');
            }
          } else if (raw.id === 'heatsink-natural') {
            snapshot.source.material = 'AA6061 heatsink with natural convection. No fan model.';
          } else if (input.surface) {
            const {radiation,endpoint} = snapshot.cooling;
            const pulse = raw.id.endsWith('-pulse');
            if (checker !== 'pass' || !radiation || (pulse ? endpoint?.time !== 2 : endpoint != null) ||
                Math.abs(radiation.out + radiation.convection + (radiation.storage ?? 0) - (pulse ? 0 : 5)) > 1e-7)
              throw new Error('The plate report does not reproduce the expected radiation heat balance.');
            snapshot.source.material = 'AA6061 fixture. Synthetic gray surface, emissivity 0.85. Reservoir at '+
              (raw.reservoirK ?? 293.15)+' K. '+RADIATING_PLATES[raw.id];
          } else {
            snapshot.source.material = 'Reference plate with an AA6061 fixture pack.' +
              (snapshot.cooling.endpoint ? ' Transient heat capacity is synthetic.' : '');
          }
          completed = {snapshot, files:{project:source, field:xml, html, evidence, root:rootHash}};
        } else if (tracked) {
          // Preserve the study's relative references so the download also works under examples/studies.
          const name = preset.name + '.fsim';
          const original = await readFile(join(root, 'examples/studies', name), 'utf8');
          const source = galleryStudySource(original, preset, quantity?.value);
          await mkdir(join(dir, 'studies'));
          await mkdir(join(dir, 'assemblies/packs'), {recursive:true});
          const spec = join(dir, 'studies', name);
          await writeFile(spec, source, {flag:'wx'});
          await writeFile(join(dir, 'assemblies', input.entry.id + '.fsim'), assemblySource, {flag:'wx'});
          for (const path of materialPaths) await copyFile(path, join(dir, 'assemblies/packs', basename(path)));
          const result = await execute(cli, ['--json','study',spec,join(dir,'study.db')], dir, res, 256 * 1024, remaining());
          if (res.destroyed) return;
          if (geometry) {
            assemblySource = selectedGeometry(assemblySource, result.stdout, preset, fin ? null : quantity.value);
            completed = {report:result.stdout, study:source, source:assemblySource};
          } else {
            const baseline = readGalleryUncertainty(result.stdout, preset, quantity.value);
            completed = {report:result.stdout, study:source};
            if (compareSlab) {
              const selected = slabComparison(assemblySource, source, raw.thickness_m);
              const other = join(dir, 'studies', 'selected.fsim');
              await writeFile(other, selected.study, {flag:'wx'});
              await writeFile(join(dir, 'assemblies', 'selected.fsim'), selected.assembly, {flag:'wx'});
              const trial = await execute(cli, ['--json','study',other,join(dir,'selected.db')], dir, res, 256 * 1024, remaining());
              if (res.destroyed) return;
              const r = readGalleryUncertainty(trial.stdout, SELECTED_SLAB_UQ, quantity.value);
              if (r.card_packs?.[0] !== baseline.card_packs?.[0])
                throw new Error('The selected board used a different conductivity card.');
              completed.comparison = {thickness_m:raw.thickness_m, report:trial.stdout};
            }
          }
        } else if (study) {
          const spec = join(dir, 'design.fsim');
          await writeFile(join(dir, input.entry.id + '.fsim'), assemblySource, {flag:'wx'});
          await writeFile(spec, studySource, {flag:'wx'});
          const result = await execute(cli, ['--json', 'study', spec, join(dir, 'ledger.db')], dir, res, 256 * 1024);
          if (res.destroyed) return;
          readSourceDesign(result.stdout, raw.design);
          completed = {report:result.stdout};
        }
        // Replay the selected part through the normal assembly path in the
        // same job and deadline, with a fresh ledger and the same pack set.
        if (assembly && (!study || geometry)) {
          const {entry, analysis, source} = input;
          const fsimPath = join(dir, entry.id + '.fsim');
          const ledgerPath = join(dir, 'ledger.db');
          await writeFile(fsimPath, assemblySource, {flag: 'wx'});
          if (keep && !study) {
            // Run against the saved bytes so a later card update cannot change this trial.
            const savePack = async path => {
              const saved = join(dir, basename(path));
              await copyFile(path, saved, constants.COPYFILE_EXCL);
              return saved;
            };
            materialPaths = await Promise.all(materialPaths.map(savePack));
            interfacePaths = await Promise.all(interfacePaths.map(savePack));
          }
          const runArgs = ['--json', 'run', fsimPath, ledgerPath];
          for (const pack of materialPaths) runArgs.push('--materials', pack);
          for (const pack of interfacePaths) runArgs.push('--interfaces', pack);
          runArgs.push('--analysis', analysis);
          const runOut = await execute(cli, runArgs, dir, res, 256 * 1024, remaining());
          if (keep) await writeFile(join(dir, 'run.json'), runOut.stdout, {flag:'wx'});
          if (res.destroyed) return;
          let runMeta;
          try { runMeta = JSON.parse(runOut.stdout); }
          catch { throw new Error('Native assembly runner returned invalid JSON.'); }
          if (!runMeta || runMeta.schema !== 'frankensim.cli.result.v1' || runMeta.command !== 'run'
            || runMeta.status !== 'completed' || typeof runMeta.run !== 'string'
            || !runMeta.run.trim() || runMeta.run.length > 200 || /[\s/\\]/.test(runMeta.run)) {
            throw new Error('Native assembly runner did not return a completed run identifier.');
          }
          const explainOut = await execute(cli, ['--json', 'explain', runMeta.run, ledgerPath], dir, res, MAX_BYTES, remaining());
          if (res.destroyed) return;
          const snapshot = readAnalysisReport(explainOut.stdout, entry.title);
          if (geometry) {
            if (fin) {
              const clock = transientPlan(assemblySource);
              if (clock.steps !== 10 || clock.dt !== 2 || clock.stride !== 1
                  || JSON.parse(explainOut.stdout).window_ledger?.duration_s !== 20)
                throw new Error('The fin study requires a 20 s replay in 2 s steps.');
              for (const {probe, unit} of FIN_STUDIES.values()) {
                const readings = snapshot.analysis.probes.filter(p => p.name === probe);
                if (readings.length !== 1 || readings[0].unit !== unit || readings[0].count !== 11)
                  throw new Error('The fin replay needs both temperature and base power through 20 s.');
              }
            }
            const probes = snapshot.analysis.probes.filter(p => p.name === preset.probe);
            const expected = JSON.parse(completed.report).receipt.best_design.raw_objective_qoi;
            if (snapshot.analysis.kind !== analysis || probes.length !== 1 || !probes[0].count)
              throw new Error('The replay lacks the selected geometry probe.');
            const rate = preset.stat === 'beat-frequency';
            const achieved = rate
              ? balanceFrequency(probes[0], transientPlan(assemblySource), JSON.parse(explainOut.stdout).window_ledger)
              : probes[0][preset.stat];
            // Reconstructed times use i*dt, while the native integrator advances its clock by addition.
            if (!Number.isFinite(achieved) || (rate ? Math.abs(achieved - expected) > 1e-10
                : probes[0].unit !== preset.unit || achieved !== expected))
              throw new Error('The replay did not reproduce the selected geometry objective.');
            completed.achieved = achieved;
            completed.replay = explainOut.stdout;
          } else {
            completed = {report: explainOut.stdout, run: runMeta.run, id: entry.id, analysis, modified: source !== null};
            if (includeReport) {
              // An optional export has only the time left in this job. Keep a
              // completed analysis available even if the export cannot finish.
              try {
                const {run, report_content_hash: hash} = runMeta;
                if (!/^[0-9a-f]{64}$/.test(run) || typeof hash !== 'string' || !/^[0-9a-f]{64}$/.test(hash)
                    || snapshot.metadata?.run !== run)
                  throw new Error('The run and explanation do not identify a sealed report.');
                const result = await execute(cli, ['--json', 'report', run, ledgerPath], dir, res, 256*1024, remaining());
                if (res.destroyed) return;
                const receipt = JSON.parse(result.stdout);
                if (receipt?.schema !== 'frankensim.cli.result.v1' || receipt.command !== 'report'
                    || receipt.status !== 'ok' || receipt.verification !== 'sealed-evidence'
                    || receipt.run !== run || receipt.content_hash !== hash)
                  throw new Error('The engineering report receipt disagrees with the run.');
                // Never accept a file path from the request or the CLI response.
                const htmlFile = join(dir, run+'.report.html'), jsonFile = join(dir, run+'.report.json');
                if ((await stat(htmlFile)).size + (await stat(jsonFile)).size > MAX_BYTES)
                  throw new Error('The engineering report exceeds 8 MiB.');
                const html = await readFile(htmlFile, 'utf8'), json = await readFile(jsonFile, 'utf8');
                const page = JSON.parse(json);
                if (page?.schema !== 'frankensim.report.engineering.v1' || page.run_id !== run || !html.includes(run))
                  throw new Error('The exported pages do not match the native run.');
                completed.engineering = {run, hash, html, json};
              } catch (error) {
                if (res.destroyed) return;
                completed.exportError = error.message || 'Engineering report unavailable.';
              }
            }
          }
        } else if (material) {
          const folder = card ? join(dir,'material') : join(seeds,input.id), pack = join(dir,'source.fsmcdpk');
          if (card) {
            await mkdir(folder,{mode:0o700});
            await writeFile(join(folder,'manifest.tsv'),card.manifest,{flag:'wx'});
            await writeFile(join(folder,'properties.tsv'),card.properties,{flag:'wx'});
          }
          const args = input.request ? ['compile',folder,pack] : ['check',folder];
          const check = await execute(cli,['--json','material',...args],dir,res,MAX_BYTES,remaining());
          if (res.destroyed) return;
          const source = JSON.parse(check.stdout);
          if (source.command !== 'material' || source.status !== 'ok' || !Array.isArray(source.properties))
            throw new Error('No material data in the native response.');
          if (input.request) {
            const file = join(dir,'request.json');
            await writeFile(file,input.request,{flag:'wx'});
            if (keep) await writeFile(join(dir,'material.json'),check.stdout,{flag:'wx'});
            const hold = input.observer==='creep';
            const verb = input.observer ? ['material',input.observer] : ['discover'];
            const args = hold ? [input.height_mm+'mm',input.area_mm2+'mm^2',input.duration_s+'s'] : [];
            const {stdout} = await execute(cli,['--json',...verb,file,pack,...args],dir,res,MAX_BYTES,remaining());
            const result = JSON.parse(stdout);
            if (hold) {
              if (result.schema!=='frankensim.material-creep.v1' || result.pack_hash!==source.pack_hash ||
                  result.pack_id!==source.pack_id || ![result.displacement_m,result.dissipation_j,result.strain].every(Number.isFinite))
                throw new Error('No creep response for this material in the native report.');
            } else if (input.observer==='cycle') {
              if (result.schema!=='frankensim.material-cycle.v1' || result.pack_hash!==source.pack_hash ||
                  result.pack_id!==source.pack_id || !Array.isArray(result.samples) || result.samples.length<3 ||
                  !result.samples.every(row=>Array.isArray(row) && row.length===4 && row.every(Number.isFinite)))
                throw new Error('No paired magnetic cycle for this material in the native report.');
            } else if (input.observer==='reflectance') {
              if (result.schema!=='frankensim.material-reflectance.v1' || result.pack_hash!==source.pack_hash ||
                  result.pack_id!==source.pack_id || !Array.isArray(result.samples) || !result.samples.length)
                throw new Error('No reflection spectrum for this material in the native response.');
            } else if (result.schema !== 'frankensim.discovery-result.v1' || !Array.isArray(result.candidates))
              throw new Error('No discovery results in the native response.');
            completed = {report:stdout, source};
            if (card) completed.card = {...card,pack:await readFile(pack,'base64')};
          } else completed = {report:check.stdout};
        } else if (sweep) {
          await writeFile(join(dir,'wall.json'),raw.scene,{flag:'wx'});
          await writeFile(join(dir,'study.json'),JSON.stringify(sweepPlan,null,2),{flag:'wx'});
          const {stdout} = await execute(cli,['--json','study','study.json','study.db'],dir,res,MAX_BYTES,remaining());
          if (res.destroyed) return;
          readWallStudy(stdout,sweepPlan);
          completed = {report:stdout};
        } else if(system){
          // Preserve relative paths to the bundled assembly packs inside this run.
          const sceneDir=systemScene.packs.some(p=>p.startsWith('../assemblies/packs/')) ? join(dir,'system') : dir;
          if (sceneDir !== dir) await mkdir(sceneDir,{mode:0o700});
          const scene=join(sceneDir,'scene.json');
          // fs-cli resolves packs relative to the scene. Copy only the bundled
          // names returned by the shared reader, once per experiment.
          if (systemScene.packs.length) {
            const examples = join(await realpath(root), 'examples/system');
            for (const file of systemScene.packs) {
              const from = join(examples, file), to = join(sceneDir, file);
              if (!await readableFile(from) || await realpath(from) !== from)
                return send(503, {error: `Bundled system input unavailable: ${file}.`});
              await mkdir(dirname(to), {recursive:true,mode:0o700});
              await copyFile(from, to, constants.COPYFILE_EXCL);
            }
          }
          if (res.destroyed) return;
          // Legacy v0 keeps its canonical serialization and duplicate-key policy.
          await writeFile(scene,input.schema === 'frankensim.system.v0' ? JSON.stringify(input) : raw.scene,{flag:'wx'});
          const args = input.schema===LAYERS ? ['--json','electrothermal',scene,'--layers'] : ['--json','system',scene];
          const result=await execute(cli,args,dir,res,MAX_BYTES);
          if(res.destroyed)return;
          readSystemReport(result.stdout, input);
          completed={report:result.stdout};
        } else if (!usesCli) {
          const output = join(dir, 'result');
          const args = packs ? ['--packs', ...packs, String(input.voltage), String(input.duration), '1', output]
            : ['--demo', String(input.resistivity), String(input.voltage), String(input.duration), '1', output];
          if (input.support === 'strain') args.push('--fixed-strain', String(input.strain), String(input.limit));
          const result=await execute(engine,args,dir,res,256*1024),log=result.stdout+'\n'+result.stderr;
          if (res.destroyed) return;
          if ((await stat(output + '.csv')).size > MAX_BYTES) throw new Error('Native trace exceeds 8 MiB.');
          const snapshot = parseNative(await readFile(output + '.csv', 'utf8'), log, input, Boolean(packs));
          completed={snapshot};
        }
        if (keep && typeof completed?.report === 'string')
          await writeFile(join(dir, 'observatory-report.json'), completed.report, {flag:'wx'});
        if (keep && completed?.replay)
          await writeFile(join(dir, 'observatory-replay.json'), completed.replay, {flag:'wx'});
      } finally {
        try { if (dir && !keep) await rm(dir, {recursive: true, force: true}); } // Only our uniquely created scratch directory.
        finally { active = null; release(); }
      }
      // Completion means the child has exited and its job slot is available.
      // Publish after cleanup so an immediate follow-up cannot see a stale busy
      // flag, and an old request can never clear a newer request's active flag.
      if (res.destroyed) return;
      if (savedStudy) liveSamples.set(raw.id,savedStudy);
      send(200,completed);
    } catch (error) { send(error.status || 400, {error: error.message || 'Experiment failed.'}); }
  });
  server.headersTimeout = 10000; server.requestTimeout = 15000;
  return {server, shutdown: () => {cancelActive(); server.close(); server.closeIdleConnections();}};
}
function cli() {
  const args = process.argv.slice(2); const options = {}; let port = 7070, open = false;
  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a === '--help') { console.log('node apps/observatory/server.mjs [--port 7070] [--open] [--engine PATH] [--cli PATH] [--results DIR] [--core-pack PATH --sleeve-pack PATH]'); return; }
    if (a === '--open') {open = true; continue;}
    if (!['--port', '--engine', '--cli', '--results', '--core-pack', '--sleeve-pack'].includes(a) || !args[i + 1]) throw new Error(`Unknown or incomplete option: ${a}`);
    const value = args[++i];
    if (a === '--port') port = Number(value); else options[a.slice(2)] = resolve(value);
  }
  if (!Number.isInteger(port) || port < 1024 || port > 65535) throw new Error('Port must be 1024–65535.');
  if (Boolean(options['core-pack']) !== Boolean(options['sleeve-pack'])) throw new Error('Supply both material packs.');
  const app = createObservatory({engine: options.engine, cli:options.cli || process.env.OBSERVATORY_CLI, results: options.results,
    packs: options['core-pack'] ? [options['core-pack'], options['sleeve-pack']] : null});
  app.server.on('error', error => { console.error(`Observatory: ${error.message}`); process.exitCode = 1; });
  app.server.listen(port, '127.0.0.1', () => {
    if (options.results) console.log('Keeping native job folders in', options.results);
    const url = `http://127.0.0.1:${port}`;
    console.log(`\n  FRANKENSIM / OBSERVATORY\n  ${url}\n\n  Local only. Ctrl+C to stop.\n  Native engine build: ${BUILD}\n  System engine build: ${SYSTEM_BUILD}\n`);
    if (open) {
      // URL is generated above, never supplied by a browser request.
      const command = process.platform === 'darwin' ? ['open', [url]] : process.platform === 'win32'
        ? ['rundll32.exe', ['url.dll,FileProtocolHandler', url]] : ['xdg-open', [url]];
      spawn(command[0], command[1], {stdio: 'ignore', shell: false}).on('error', () => console.log(`Open ${url} in a browser.`));
    }
  });
  process.once('SIGINT', app.shutdown); process.once('SIGTERM', app.shutdown);
}
if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try { cli(); } catch (e) {console.error(e.message); process.exitCode = 1;}
}
