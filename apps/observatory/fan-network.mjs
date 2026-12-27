// The native solver owns both the speed search and each independent steady solve.
export const FAN_STUDY = 'frankensim.observatory.fan-network.v1';
export const FAN_SAMPLING = 'frankensim.cooling-network-uq.design.v1';
const between = (x,a,b) => Number.isFinite(x) && x>=a && x<=b;
const requireMatch = ok => {
  if (!ok) throw new Error('The fan study is incomplete or its operating points disagree. Check the original CLI files.');
};

export function fanControls(raw) {
  const v=raw?.variation;
  if (raw?.id!=='fan-network' || Object.keys(raw).length!==(v ? 6 : 5) ||
      !between(raw.heatW,.05,10) || !between(raw.inletK,270,340) ||
      !between(raw.speedRatio,.5,2) || !between(raw.limitK,270,380))
    throw new Error('Use 0.05–10 W, 270–340 K inlet, 0.5–2× fan speed and a 270–380 K hotspot limit.');
  if (v && (Object.keys(v).length!==4 || !between(v.inletHalfK,.01,5) || !between(v.powerPct,.1,25) ||
      !between(v.requiredPct,50,99) || ![16,96,256].includes(v.samples)))
    throw new Error('Use ±0.01–5 K, ±0.1–25% power, a 50–99% pass target and 16, 96 or 256 samples per speed.');
  return raw;
}

export function fanProblem(scene) {
  const fan=scene?.hydraulics?.fan, power=scene?.solid?.component_power, design=scene?.fan_speed_design;
  requireMatch(scene?.schema==='frankensim.cooling-network.v1' && scene.units==='SI' &&
    scene.objective?.max_solid_temperature===true && !scene.transient &&
    scene.solid?.tetrahedra?.length===12 && scene.solid.vertices_m?.length===12 &&
    scene.solid.surfaces?.length===2 && scene.solid.surfaces.every(s=>s.convection?.card==='convection.circular-duct-hausen-developing') &&
    power?.components?.length===1 && power.components[0].name==='chip' && power.components[0].watts===power.total_w &&
    fan?.source_id==='fan-hotspot-example-v1' && fan.inlet===0 && fan.outlet===2 &&
    design?.min_speed_ratio===.5 && design.max_speed_ratio===2 && design.max_evaluations===64 && scene.budgets?.wall_seconds===60);
  return fanControls({id:'fan-network',heatW:power.total_w,inletK:fan.temperature_k,
    speedRatio:fan.speed_ratio,limitK:design.temperature_limit_k});
}

// Remove the design request to exercise the forward path at exactly the reported speed.
export function fixedFan(scene,speed) {
  requireMatch(between(speed,.5,2));
  const {fan_speed_design, ...forward}=scene;
  return {...forward,hydraulics:{...forward.hydraulics,fan:{...forward.hydraulics.fan,speed_ratio:speed}}};
}

// Multipliers apply to the speed in the base file, which need not be the user's current setting.
export function fanSampling(scene,checked,v) {
  const {speedRatio,heatW,inletK,limitK}=fanProblem(scene);
  const speeds=[...new Set([speedRatio,checked,2])].sort((a,b)=>a-b);
  if (speeds.length===1) speeds.unshift(.5);
  const uniform=(target,center,width)=>({target,distribution:{kind:'uniform',lo:center-width,hi:center+width}});
  const plan={schema:'frankensim.cooling-network-uq.v1',seed:'73',samples:v.samples,wall_seconds:36,
    temperature_limit_k:limitK,correlation:{kind:'independent'},parameters:[
      uniform({kind:'inlet-temperature',index:0},inletK,v.inletHalfK),
      uniform({kind:'component-power',component:'chip'},heatW,heatW*v.powerPct/100)
    ]};
  const args=['cooling-network-uq','fan-base.json','fan-ranges.json','--fan-speed-candidates',speeds.join(','),
    '--compliance-probability',String(v.requiredPct/100),'--confidence-alpha','0.05','--min-decision-samples','8'];
  return {base:fixedFan(scene,1),plan,speeds,args};
}

function readSampling(bundle,scene,checked,v) {
  const r=parse(bundle.sampling), inputs=fanSampling(scene,checked,v), {plan,speeds}=inputs;
  requireMatch(r.schema===FAN_SAMPLING && r.authority==='estimated-model-sampling-confidence' &&
    r.control==='fan-speed-multiplier' && r.qoi?.kind==='max_solid_temperature' && r.qoi.unit==='K' &&
    r.seed===plan.seed && r.temperature_limit_k===plan.temperature_limit_k && r.correlation==='independent' &&
    r.required_probability===v.requiredPct/100 && r.family_alpha===.05 && r.min_decision_samples===8 &&
    r.samples_per_candidate===v.samples && r.total_sample_cap===v.samples*speeds.length &&
    r.candidates?.length===speeds.length && r.parameters?.length===2);
  plan.parameters.forEach(({target,distribution},i)=>{
    const p=r.parameters[i], d=p?.distribution;
    requireMatch(Object.keys(target).every(k=>p?.target?.[k]===target[k]) &&
      d?.kind==='uniform' && d.lo===distribution.lo && d.hi===distribution.hi);
  });
  let total=0, qualified=null, unresolved=false;
  for (const [i,speed] of speeds.entries()) {
    const c=r.candidates[i], n=c?.samples_evaluated, bounds=c?.probability_confidence_sequence;
    requireMatch(c?.index===i && c.multiplier===speed && Number.isInteger(n) && between(n,0,v.samples));
    total+=n;
    if (!n) {
      requireMatch(c.decision==='not-evaluated' && c.empirical_probability_of_compliance===null && bounds===null);
      if (qualified===null) unresolved=true;
      continue;
    }
    const fraction=c.empirical_probability_of_compliance;
    requireMatch(qualified===null && Array.isArray(bounds) && bounds.length===2 &&
      between(fraction,0,1) && between(bounds[0],0,fraction) && between(bounds[1],fraction,1));
    if (c.decision==='meets-probability-target') {
      requireMatch(n>=8 && bounds[0]>=r.required_probability);
      qualified=speed;
    } else if (c.decision==='below-probability-target') {
      requireMatch(n>=8 && bounds[1]<r.required_probability);
    } else {
      requireMatch(c.decision==='indeterminate' && (n<8 || (bounds[0]<r.required_probability && bounds[1]>=r.required_probability)));
      unresolved=true;
    }
  }
  requireMatch(r.samples_evaluated===total && r.qualified_multiplier===qualified &&
    r.selected_multiplier===(unresolved?null:qualified) &&
    r.status===(unresolved?'inconclusive':qualified===null?'no-qualified-candidate':'selected') &&
    (unresolved?['sample-budget','wall-time-budget'].includes(r.termination):r.termination==='candidate-family-resolved'));
  return {report:r,...inputs};
}

export const missedFanBracket = r => r?.schema==='frankensim.cooling-network.diagnostic.v1' &&
  r.code==='cooling-network-design-bracket';
const parse = text => {
  requireMatch(typeof text==='string' && text.length<=128*1024);
  return JSON.parse(text);
};

export function readFanStudy(bundle,expected) {
  requireMatch(bundle?.schema===FAN_STUDY);
  const scene=parse(bundle.source), controls=fanProblem(scene), result=parse(bundle.report);
  const {heatW,inletK,speedRatio,limitK}=controls;
  if ('variation' in bundle || 'sampling' in bundle) {
    requireMatch(bundle.variation && bundle.sampling);
    controls.variation=bundle.variation;
    fanControls(controls);
  }
  if (expected) requireMatch(Object.keys(controls).every(k=>k==='variation'||expected[k]===controls[k]) &&
    !!expected.variation===!!controls.variation &&
    Object.keys(controls.variation||{}).every(k=>controls.variation[k]===expected.variation[k]));
  const missed=missedFanBracket(result), design=missed?null:result.fan_speed_design;
  const point=(r,speed,search=false)=>{
    const f=r?.fan, o=r?.objective, field=r?.solid_temperatures_k;
    requireMatch(r?.schema==='frankensim.cooling-network.result.v1' && r.authority==='nominal-estimate' &&
      Boolean(r.fan_speed_design)===search && Number.isFinite(r.source_w) && Math.abs(r.source_w-heatW)<1e-10 &&
      r.node_temperatures_k?.[0]===inletK && f?.source_id===scene.hydraulics.fan.source_id &&
      between(speed,.5,2) && f.speed_ratio===speed && f.electrical_power_w===null &&
      [f.flow_m3_s,f.static_pressure_pa,f.air_power_w].every(n=>Number.isFinite(n)&&n>0) &&
      Math.abs(f.air_power_w-f.flow_m3_s*f.static_pressure_pa)<1e-10 &&
      o?.kind==='max_solid_temperature' && Array.isArray(field) && field.length===12 && field.every(Number.isFinite) &&
      o.value_k===Math.max(...field) && field[o.active_vertex]===o.value_k && Number.isInteger(o.active_vertex));
    return {speed_ratio:speed,temperature_k:o.value_k,flow_m3_s:f.flow_m3_s,active_vertex:o.active_vertex,
      pressure:f.static_pressure_pa,airPower:f.air_power_w};
  };
  const current=point(parse(bundle.current),speedRatio);
  const checked=point(parse(bundle.checked),missed?2:design?.selected_speed_ratio);
  const sampling=controls.variation?readSampling(bundle,scene,checked.speed_ratio,controls.variation):null;
  const lowerSpeed=missed ? .5 : design?.failed_lower?.speed_ratio;
  const lower=lowerSpeed==null?null:point(parse(bundle.lower),lowerSpeed);
  const matches=(a,b)=>['speed_ratio','temperature_k','flow_m3_s','active_vertex'].every(k=>a?.[k]===b[k]);
  if (missed) {
    requireMatch(lower.temperature_k>limitK && checked.temperature_k>limitK);
    return {scene,controls,current,checked,lower,missed,sampling,history:[lower,checked]};
  }
  const selected=point(result,checked.speed_ratio,true), history=design.history;
  requireMatch(design.temperature_limit_k===limitK && checked.temperature_k<=limitK &&
    matches(selected,checked) && selected.airPower===checked.airPower && selected.pressure===checked.pressure &&
    Array.isArray(history) && history.length===design.evaluations && between(history.length,1,64) &&
    history.every(t=>between(t.speed_ratio,.5,2) && Number.isFinite(t.temperature_k) &&
      Number.isFinite(t.flow_m3_s) && t.flow_m3_s>0 && Number.isInteger(t.active_vertex) && between(t.active_vertex,0,11)) &&
    history.some(t=>matches(t,checked)));
  if (lower) {
    requireMatch(design.status==='target-bracketed' && matches(design.failed_lower,lower) &&
      history.some(t=>matches(t,lower)) && lower.temperature_k>limitK && lower.speed_ratio<checked.speed_ratio &&
      checked.speed_ratio-lower.speed_ratio<=scene.fan_speed_design.speed_ratio_tolerance &&
      limitK-checked.temperature_k<=scene.fan_speed_design.temperature_tolerance_k);
  } else {
    requireMatch(design.status==='minimum-feasible' && checked.speed_ratio===.5 && history.length===1);
  }
  return {scene,controls,current,checked,lower,missed,sampling,history};
}

export function fanCSV({history,controls:{limitK}}) {
  return ['speed_ratio,temperature_k,limit_k,margin_k,flow_m3_s,active_vertex',
    ...history.map(t=>[t.speed_ratio,t.temperature_k,limitK,limitK-t.temperature_k,t.flow_m3_s,t.active_vertex].join(','))].join('\n')+'\n';
}
