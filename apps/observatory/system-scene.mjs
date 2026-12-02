// Admission for the local, bounded native-system runner. Physics, units and
// connection laws are validated and executed by fs-cli, never by this module.
import {MAX_BYTES, MAX_POINTS} from './protocol.mjs';
export const SYSTEM_BUILD = 'cargo build --release -p fs-cli --bin frankensim';
export const SYSTEM_LIMITS = Object.freeze({bytes:1024*1024,elements:64,connections:256,
  steps:100000,samples:MAX_POINTS,sampledValues:200000});
export const SYSTEM_KINDS = Object.freeze([
  'mass','spring','damper','force','inertia','torsion_spring','rotary_damper','torque',
  'voltage','inductor','resistor','capacitor','node_capacitor','resistor_branch','current_source',
  'accumulator','hydraulic_resistor','flow_source','pressure','gyrator','modulated_transformer',
  'heat_capacity','heater','conductance','signal_source','affine_signal','signal_limiter',
  'controlled_effort','controlled_flow','sampled_controller',
]);
const fail=message=>{throw new Error(message);};
const object=value=>value!==null&&typeof value==='object'&&!Array.isArray(value);
const bytes=text=>new TextEncoder().encode(text).length;
function positive(value,name){
  if(!Number.isFinite(value)||value<=0)fail(`${name} must be positive and finite.`);
  return value;
}
function width(value,name){
  if(!Array.isArray(value)||value.length>64)fail(`${name} must be an array with at most 64 entries.`);
  return value.length;
}
export function readSystemScene(text){
  if(typeof text!=='string'||bytes(text)>SYSTEM_LIMITS.bytes)fail('System scenes must be UTF-8 JSON of at most 1 MiB.');
  const scene=JSON.parse(text);
  if(!object(scene)||scene.schema!=='frankensim.system.v0')fail('Choose a frankensim.system.v0 JSON scene. Canonical .fsim assemblies use the native CLI separately.');
  const allowed=['schema','duration_s','step_s','sample_every_s','solver','adaptive','materials','elements','connections'];
  if(Object.keys(scene).some(key=>!allowed.includes(key)))fail('Unsupported system scene field. The local runner accepts self-contained system scenes only.');
  if(scene.materials!=null&&(!object(scene.materials)||Object.keys(scene.materials).length))
    fail('Material packs require the native CLI. The local runner accepts self-contained authored parameters only.');
  const duration=positive(scene.duration_s,'duration_s'),step=positive(scene.step_s,'step_s');
  const sampling=positive(scene.sample_every_s,'sample_every_s (required for recorded channels)');
  if(Math.ceil(duration/step)>SYSTEM_LIMITS.steps)fail('Scene exceeds the 100,000 planned-step budget. Use the native CLI for larger runs.');
  const samples=Math.ceil(duration/sampling)+2;
  if(samples>SYSTEM_LIMITS.samples)fail(`Scene exceeds the ${SYSTEM_LIMITS.samples.toLocaleString('en-US')}-sample budget. Increase sample_every_s.`);
  if(!object(scene.elements))fail('Scene elements must be a named object.');
  const elements=Object.entries(scene.elements);
  if(!elements.length||elements.length>SYSTEM_LIMITS.elements)fail('Choose a scene with 1–64 elements.');
  if(!Array.isArray(scene.connections)||scene.connections.length>SYSTEM_LIMITS.connections)fail('Scene connections must be an array with at most 256 entries.');
  let channels=0;
  for(const [name,element] of elements){
    if(!name.trim()||name.length>64)fail('Element names must contain 1–64 characters.');
    if(!object(element)||!SYSTEM_KINDS.includes(element.kind))fail(`Element ${name}: ${element?.kind??'missing kind'} is not supported by this local runner. Use the native CLI for this model.`);
    if(Object.hasOwn(element,'material')||Object.hasOwn(element,'solid'))fail(`Element ${name}: external material or solid references require the native CLI.`);
    // These are bounds on retained native samples, not inferred physical data.
    // Scalar kernels report at most eight values. Signal dimensions are explicit.
    let count=8;
    if(element.kind==='signal_source')count=width(element.waveforms,`${name}.waveforms`)+1;
    if(element.kind==='affine_signal')count=width(element.matrix,`${name}.matrix`);
    if(element.kind==='signal_limiter')count=width(element.lower,`${name}.lower`);
    if(element.kind==='sampled_controller')count=width(element.initial,`${name}.initial`)+width(element.d,`${name}.d`)+2;
    channels+=count;
  }
  if(samples*channels>SYSTEM_LIMITS.sampledValues)fail('Scene exceeds the 200,000 recorded-value budget. Increase sample_every_s or use the native CLI.');
  return {scene,summary:{elements:elements.length,connections:scene.connections.length,
    duration_s:duration,step_s:step,sample_every_s:sampling}};
}
export function readSystemReport(text){
  if(typeof text!=='string'||bytes(text)>MAX_BYTES)fail('Native system report exceeds the 8 MiB budget. Increase sample_every_s.');
  const report=JSON.parse(text);
  if(!object(report)||report.schema!=='frankensim.system.result.v0')fail('Native process did not return a frankensim.system.result.v0 report.');
  if(!Array.isArray(report.samples)||report.samples.length<2||report.samples.length>MAX_POINTS)
    fail(`Native report requires 2–${MAX_POINTS} recorded samples. Check sample_every_s.`);
  let previous=-1;
  for(const sample of report.samples){
    if(!Number.isFinite(sample?.time_s)||sample.time_s<0||sample.time_s<=previous||!object(sample.values))
      fail('Native report has invalid recorded sample times or values.');
    previous=sample.time_s;
  }
  return report;
}
