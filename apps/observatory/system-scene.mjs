// Admission for the local, bounded native-system runner. Physics, units and
// connection laws are validated and executed by fs-cli, never by this module.
import {MAX_BYTES, MAX_POINTS} from './protocol.mjs';
export const SYSTEM_BUILD = 'cargo build --release -p fs-cli --bin frankensim';
export const SYSTEM_LIMITS = Object.freeze({bytes:1024*1024,elements:64,connections:256,
  steps:100000,samples:MAX_POINTS,sampledValues:200000});
// Self-contained scenes with a recording interval. The companion reads only
// these tracked names, never a path supplied by the editor.
export const SYSTEM_EXAMPLES = Object.freeze({
  phase_change_store:'Phase change · heated store',
  phase_change_conduction:'Phase change · conduction through a wall',
  radiative_exchange:'Radiation between two bodies',
  heated_body:'Heated body with cooling',
  dc_motor:'DC motor and winding heat',
  closed_loop_speed:'Motor speed control and reversal',
  parallel_rlc:'Parallel RLC circuit',
  nonlinear_rlc:'Nonlinear RLC circuit',
  signal_current_charge:'Charge from a current signal',
  controlled_sources:'Controlled electrical and mechanical sources',
  controlled_hydraulics:'Hydraulic accumulator and pump',
  quarter_car:'Quarter-car suspension',
  rack_and_pinion:'Rack and pinion',
  variable_transmission:'Variable transmission',
  thermally_softening_drag:'Temperature-dependent drag',
  driven_oscillator:'Driven oscillator',
  adaptive_oscillator:'Adaptive oscillator',
  geared_oscillator:'Geared oscillator',
  feedback_position:'Position feedback',
  sampled_pi_velocity:'Sampled PI velocity control',
  sampled_two_axis:'Two-axis sampled control',
});
export const SYSTEM_KINDS = Object.freeze([
  'mass','spring','damper','force','inertia','torsion_spring','rotary_damper','torque',
  'voltage','inductor','resistor','capacitor','node_capacitor','resistor_branch','current_source',
  'accumulator','hydraulic_resistor','flow_source','pressure','gyrator','modulated_transformer',
  'heat_capacity','heater','conductance','signal_source','affine_signal','signal_limiter',
  'controlled_effort','controlled_flow','sampled_controller',
  'enthalpy_body','layer_conductor','gray_radiation','nonlinear_capacitor','nonlinear_inductor','speed_controller',
]);
export const SYSTEM_V1 = 'frankensim.system.v1';
const RESULT_V1 = 'frankensim.system.result.v1';
export const isSystemResultSchema = schema => schema === 'frankensim.system.result.v0' || schema === RESULT_V1;
const fail=message=>{throw new Error(message);};
const object=value=>value!==null&&typeof value==='object'&&!Array.isArray(value);
const bytes=text=>new TextEncoder().encode(text).length;
function positive(value,name){
  if(!Number.isFinite(value)||value<=0)fail(`${name} must be positive and finite.`);
  return value;
}
// Only normalize the clocks used to bound this process. All physical quantities
// and the unmodified v1 source are submitted to fs-cli for native validation.
const timeUnits = new Map([['s',1],['min',60],['h',3600]]);
const timePrefixes = new Map([['p',1e-12],['n',1e-9],['u',1e-6],['µ',1e-6],['m',1e-3],
  ['c',1e-2],['d',1e-1],['k',1e3],['M',1e6],['G',1e9],['T',1e12]]);
function clockSeconds(value, name) {
  let magnitude, unit;
  if (typeof value === 'string') {
    const match = /^([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([A-Za-zµ]+)$/.exec(value.trim());
    if (match) {magnitude = Number(match[1]); unit = match[2];}
  } else if (object(value) && Object.keys(value).length === 2) {
    magnitude = value.value; unit = value.unit;
  }
  let scale = timeUnits.get(unit);
  if (scale === undefined && typeof unit === 'string' && timePrefixes.has(unit[0]) && timeUnits.has(unit.slice(1)))
    scale = timePrefixes.get(unit[0]) * timeUnits.get(unit.slice(1));
  if (typeof magnitude !== 'number' || scale === undefined)
    fail(`${name} needs an explicit time in s, min or h, optionally with an SI prefix.`);
  return positive(magnitude * scale, name);
}

// JSON.parse has already checked the grammar. Reject repeated object members
// before passing the source bytes to a second parser or identifying it by digest.
function checkDistinctKeys(source) {
  const objects = [];
  for (const match of source.matchAll(/"(?:\\[\s\S]|[^"\\])*"\s*:?|[{}]/g)) {
    const token = match[0];
    if (token === '{') objects.push(new Set());
    else if (token === '}') objects.pop();
    else if (token.endsWith(':')) {
      const key = JSON.parse(token.slice(0, -1));
      const keys = objects.at(-1);
      if (keys.has(key)) fail(`Repeated JSON member: ${key}.`);
      keys.add(key);
    }
  }
}
function width(value,name){
  if(!Array.isArray(value)||value.length>64)fail(`${name} must be an array with at most 64 entries.`);
  return value.length;
}
export function readSystemScene(text){
  if(typeof text!=='string'||bytes(text)>SYSTEM_LIMITS.bytes)fail('System scenes must be UTF-8 JSON of at most 1 MiB.');
  const scene=JSON.parse(text);
  if(!object(scene)||(scene.schema!==SYSTEM_V1 && scene.schema!=='frankensim.system.v0'))
    fail('Choose a frankensim.system.v1 or v0 JSON scene. Canonical .fsim assemblies use the native CLI separately.');
  const v1 = scene.schema === SYSTEM_V1;
  const allowed = ['schema','solver','adaptive','materials','elements','connections',
    ...(v1 ? ['units','duration','step','sample_every','card_catalog'] : ['duration_s','step_s','sample_every_s'])];
  if (v1) {
    checkDistinctKeys(text);
    if (Object.hasOwn(scene,'card_catalog')) {
      const catalog = scene.card_catalog;
      if (!object(catalog) || Object.entries(catalog).some(([key,items]) =>
        !['packs','stores'].includes(key) || !Array.isArray(items) || items.length))
        fail('External pack and store catalogs require the native CLI.');
    }
  }
  if(Object.keys(scene).some(key=>!allowed.includes(key)))fail('Unsupported system scene field. The local runner accepts self-contained system scenes only.');
  if(scene.materials!=null&&(!object(scene.materials)||Object.keys(scene.materials).length))
    fail('Material packs require the native CLI. The local runner accepts self-contained authored parameters only.');
  const duration=v1 ? clockSeconds(scene.duration,'duration') : positive(scene.duration_s,'duration_s');
  const step=v1 ? clockSeconds(scene.step,'step') : positive(scene.step_s,'step_s');
  const sampling=v1 ? clockSeconds(scene.sample_every,'sample_every') : positive(scene.sample_every_s,'sample_every_s (required for recorded channels)');
  let plannedSteps = Math.ceil(duration/step);
  const samples=Math.ceil(duration/sampling)+2;
  if(samples>SYSTEM_LIMITS.samples)fail(`Scene exceeds the ${SYSTEM_LIMITS.samples.toLocaleString('en-US')}-sample budget. Increase the sample interval.`);
  const arrayIds = v1 && Array.isArray(scene.elements);
  if (!arrayIds && !object(scene.elements)) fail('Scene elements must be a named object or a v1 array with explicit IDs.');
  const elements = arrayIds ? scene.elements.map(element => [element?.id, element]) : Object.entries(scene.elements);
  if(!elements.length||elements.length>SYSTEM_LIMITS.elements)fail('Choose a scene with 1–64 elements.');
  if(!Array.isArray(scene.connections)||scene.connections.length>SYSTEM_LIMITS.connections)fail('Scene connections must be an array with at most 256 entries.');
  let channels=0;
  const ids = new Set();
  for(const [name,element] of elements){
    if(typeof name!=='string'||!name.trim()||name.length>64)fail('Element names must contain 1–64 characters.');
    if (v1) {
      if (ids.has(name) || (object(element) && Object.hasOwn(element,'id') && element.id !== name))
        fail(`Duplicate or inconsistent element ID: ${name}.`);
      ids.add(name);
    }
    if(!object(element)||!SYSTEM_KINDS.includes(element.kind))fail(`Element ${name}: ${element?.kind??'missing kind'} is not supported by this local runner. Use the native CLI for this model.`);
    if(['material','materials','solid'].some(k=>Object.hasOwn(element,k)))fail(`Element ${name}: external material or solid references require the native CLI.`);
    // A controller event splits a physical step even when the requested
    // recording interval is much longer. Count off-grid clocks conservatively.
    if (element.kind === 'speed_controller' || element.kind === 'sampled_controller') {
      const period = v1 ? clockSeconds(element.sample_period, name+'.sample_period')
        : positive(element.sample_period_s, name+'.sample_period_s');
      if (!Number.isInteger(period / step)) plannedSteps += Math.ceil(duration/period);
    }
    // These are bounds on retained native samples, not inferred physical data.
    // Scalar kernels report at most eight values. Signal dimensions are explicit.
    let count=8;
    if(element.kind==='signal_source')count=width(element.waveforms,`${name}.waveforms`)+1;
    if(element.kind==='affine_signal')count=width(element.matrix,`${name}.matrix`);
    if(element.kind==='signal_limiter')count=width(element.lower,`${name}.lower`);
    if(element.kind==='sampled_controller')count=width(element.initial,`${name}.initial`)+width(element.d,`${name}.d`)+2;
    channels+=count;
  }
  if(plannedSteps>SYSTEM_LIMITS.steps)fail('Scene exceeds the 100,000 planned-step budget. Use the native CLI for larger runs.');
  if(samples*channels>SYSTEM_LIMITS.sampledValues)fail('Scene exceeds the 200,000 recorded-value budget. Increase the sample interval or use the native CLI.');
  return {scene,summary:{elements:elements.length,connections:scene.connections.length,
    duration_s:duration,step_s:step,sample_every_s:sampling}};
}
export function readSystemReport(text, scene = null){
  if(typeof text!=='string'||bytes(text)>MAX_BYTES)fail('Native system report exceeds the 8 MiB budget. Increase sample_every_s.');
  const report=JSON.parse(text);
  if(!object(report)||!isSystemResultSchema(report.schema))fail('Expected a native system result (v0 or v1).');
  const v1 = report.schema === RESULT_V1;
  if (scene && v1 !== (scene.schema === SYSTEM_V1)) fail('Native result schema differs from the submitted scene.');
  if (v1) {
    if (report.scene_schema !== SYSTEM_V1 || typeof report.scene_digest !== 'string' ||
        !/^[0-9a-f]{64}$/.test(report.scene_digest) || !Array.isArray(report.element_ids) || !report.element_ids.length ||
        report.element_ids.some(id => typeof id !== 'string' || !id.trim()) ||
        new Set(report.element_ids).size !== report.element_ids.length)
      fail('The v1 result is missing valid scene identity or element IDs.');
    if (scene) {
      const ids = new Set(Array.isArray(scene.elements) ? scene.elements.map(element => element.id) : Object.keys(scene.elements));
      if (ids.size !== report.element_ids.length || report.element_ids.some(id => !ids.has(id)))
        fail('Native result element IDs differ from the submitted scene.');
    }
  }
  if(!Array.isArray(report.samples)||report.samples.length<2||report.samples.length>MAX_POINTS)
    fail(`Native report requires 2–${MAX_POINTS} recorded samples. Check sample_every_s.`);
  let previous=-1;
  for(const sample of report.samples){
    if(!Number.isFinite(sample?.time_s)||sample.time_s<0||sample.time_s<=previous)
      fail('System sample times must be finite, nonnegative and strictly increasing.');
    if(!object(sample.values)) fail('A system sample is missing its values object.');
    previous=sample.time_s;
  }
  return report;
}
