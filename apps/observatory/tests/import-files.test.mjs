import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {MESH_LIMITS, joinFrames, probe} from '../mesh-data.mjs';
import {parsePVD, parseVTK} from '../import-vtu.mjs';
import {importKind, readImport} from '../import-files.mjs';

const vtk=value=>`<VTKFile type="UnstructuredGrid"><UnstructuredGrid><Piece NumberOfPoints="4" NumberOfCells="1">
<Points><DataArray type="Float64" NumberOfComponents="3" format="ascii">0 0 0 1 0 0 0 1 0 0 0 1</DataArray></Points>
<Cells><DataArray type="Int32" Name="connectivity" format="ascii">0 1 2 3</DataArray><DataArray type="Int32" Name="offsets" format="ascii">4</DataArray><DataArray type="UInt8" Name="types" format="ascii">10</DataArray></Cells>
<CellData><DataArray type="Float64" Name="temperature" Unit="K" format="ascii">${value}</DataArray></CellData>
</Piece></UnstructuredGrid></VTKFile>`;
const vtr=value=>`<VTKFile type="RectilinearGrid"><RectilinearGrid WholeExtent="0 1 0 1 0 1"><Piece Extent="0 1 0 1 0 1">
<CellData><DataArray type="Float64" Name="temperature" Unit="K" format="ascii">${value}</DataArray></CellData>
<Coordinates>${[0,1,2].map(()=>'<DataArray type="Float64" format="ascii">0 1</DataArray>').join('')}</Coordinates>
</Piece></RectilinearGrid></VTKFile>`;
const collection=rows=>`<?xml version="1.0"?><VTKFile type="Collection" version="0.1"><Collection>${rows}</Collection></VTKFile>`;
const entry=(time,file,extra='')=>`<DataSet timestep="${time}" file="${file}" ${extra}/>`;
const file=(name,contents,path='')=>({name,webkitRelativePath:path,size:new TextEncoder().encode(contents).length,text:async()=>contents});

test('final-only systems preserve missing readings, units and dotted element names',async()=>{
  const a = {schema:'frankensim.system.result.v0',time_s:1,samples:[],elements:[
    {name:'a.b',kind:'engine_cylinder',state:{work_j:10}},
    {name:'a',kind:'engine_cylinder',state:{'b.work_j':null}},
  ]};
  const b = {...a,schema:'frankensim.system.result.v1',scene_schema:'frankensim.system.v1',
    scene_digest:'e'.repeat(64),element_ids:['a.b'],elements:[
      {id:'a.b',name:'a.b',kind:'engine_cylinder',state:{work_j:0,'emissions.no_ppm':2}},
    ]};
  const asFile = (r,name) => file(name+'.json',JSON.stringify(r));
  const open = (...rs) => readImport(rs.map(asFile),{onSystemFinal:(now,ref)=>{
    const keys = [...now.rows.keys()];
    assert.equal(keys.length,2);
    if (ref) {
      assert.equal(ref.rows.get(keys[0]).value,10);
      assert.equal(now.rows.get(keys[0]).value,0);
      assert.equal(now.rows.get(keys[1]).unit,'ppm wet');
      assert.ok(!ref.rows.has(keys[1]));
    } else {
      assert.equal(now.rows.get(keys[1]).value,null);
      assert.equal(now.rows.get(keys[0]).unit,'J');
    }
  }});
  assert.equal(await open(a),null);
  assert.equal(await open(a,b),null);
  await assert.rejects(open({...b,element_ids:['other']}),/matching names/);
  await assert.rejects(open({...a,elements:[a.elements[0],a.elements[0]]}),/unique/);
  await assert.rejects(open({...a,elements:[]}),/Missing final/);
});

test('engine traces preserve absolute crank angles and distinguish inactive zones',async()=>{
  const sample = {angle_deg:-3,pressure_pa:2e6,burned_fraction:0.28,zone_temps_k:[2100,0,0,0],
    no_ppm_wet:32,no2_ppm_wet:0.42,equilibrium_no_ppm_wet:540};
  const last = {...sample,angle_deg:180,zone_temps_k:[1500,1490,1470,1450],burned_fraction:1};
  const open = (end,outlet) => {
    const emissions = {fuel:'natural_gas',zones:4,mixture_source:'declared',trace:[sample,end]};
    const state = {'emissions.spark_deg':-20};
    if (outlet!=null) {
      emissions.fixed_pt_rh_source='Fitted curve';
      Object.assign(state,{'emissions.pt_rh_temperature_k':650,'emissions.nox_ppm':32.42,
        'emissions.outlet_nox_ppm':outlet,'emissions.nox_conversion':.75});
    }
    const r = {schema:'frankensim.system.result.v0',time_s:0.1,samples:[],
      elements:[{name:'c',kind:'engine_cylinder',emissions,state}]};
    return readImport([file('trace.json',JSON.stringify(r))],{onSystemFinal:result=>{
      const [{catalyst,...trace}] = result.cylinders;
      assert.deepEqual(trace,{name:'c',fuel:emissions.fuel,zones:4,source:'declared',trace:[sample,last]});
      assert.equal(catalyst?.outlet,outlet);
      assert.deepEqual([...result.rows.values()].map(r=>r.unit),outlet==null?['°']:['°','K','ppm wet','ppm wet','1']);
    }});
  };
  assert.equal(await open(last),null);
  assert.equal(await open(last,8.105),null);
  await assert.rejects(open(last,32.42),/NOx conversion/);
  for (const invalid of [{angle_deg:-3},{zone_temps_k:[1000]},{burned_fraction:2},{no2_ppm_wet:null}])
    await assert.rejects(open({...last,...invalid}),/crank samples/);
});

test('cooling searches retain tested signs, unanswered terms and the exact receipt',async()=>{
  const run = 'a'.repeat(64);
  const input = {input:'heat-flux:heated',unit:'W/m^2',declared:-80000,solves:5,
    finding:'limit',limit:-146812.59,
    same:{run:'b'.repeat(64),answer:'yes',value:-146144,room:.25},
    changed:{run:'c'.repeat(64),answer:'no',value:-147481,room:-.25}};
  const r = {run,answer:'yes',room:25.03,solves:5,unmeasured_terms:['model-form'],inputs:[input],zero_inputs:[],pair:null};
  const raw = {schema:'frankensim.cli.result.v1',command:'solve',status:'completed',run,what_would_change:r};
  const open = () => {
    const text = JSON.stringify(raw,null,2)+'\n';
    return readImport([file('limits.json',text)],{onCoolingChanges:(source,changes)=>{
      assert.equal(source,text);
      assert.deepEqual(changes,r);
    }});
  };
  assert.equal(await open(),null);
  raw.command='run';
  input.changed.answer='undecided';
  assert.equal(await open(),null);
  input.changed.answer='yes';
  await assert.rejects(open(),/bracketing/);
  input.changed.answer='no'; input.limit=146812;
  await assert.rejects(open(),/bracketing/);
  raw.run='b'.repeat(64);
  await assert.rejects(open(),/same run/);
});
const options={lengthUnit:'m',timeUnit:'s'};

// G0. Actual --json study output for srm1453_slab_uq.fsim at 3.13 W.
// Inspecting a saved estimate must work on a machine without a solver.
test('offline slab receipt preserves all bytes and refuses contradictory sampling data', async () => {
  const text = await readFile(new URL('./srm1453_slab_uq.json', import.meta.url), 'utf8');
  const imports = [];
  const open = source => readImport([new File([source], 'saved.json')], {
    onGalleryStudy:(original, study, receipt) => imports.push({original, study, receipt}),
  });
  assert.equal(await open(text), null);
  const [{original, study, receipt}] = imports;
  assert.equal(original, text);
  assert.equal(study.name, 'srm1453_slab_uq');
  assert.equal(receipt.requirement_limit, 3.13);
  assert.equal(receipt.compliance_prob, 59 / 108);
  const changed = JSON.parse(text);
  changed.receipt.anytime_cs.n--;
  await assert.rejects(open(JSON.stringify(changed)), /confidence sequence/);
  assert.equal(imports.length, 1);
});

test('saved designs use the selected point and distinguish the binding constraint from the worst objective', async () => {
  const driver = 'assembly-study-v1', authority = 'Estimated';
  const point = (x,v) => ({raw_objective_qoi:x, scalar_objective:x, max_violation:v, feasible:v === 0});
  const source = {command:'study', status:'ok', study_status:'completed', driver, authority, receipt:{
    driver, authority, schema:'frankensim.cli.study-run-receipt.v1', kind:'design', status:'completed',
    name:'oscillator', analysis:'transient', solver_used:'fs-uq-lhs-doe', stop_reason:'doe-sweep-complete',
    evaluations_used:8, objective_sense:'minimize', objective_target:null, terminal_iterate:{x:[135]},
    variables:[{name:'k',owner:'spring',field:'stiffness',si_dimensions:'[L=0, M=1, T=-2, Theta=0, I=0, N=0]',
      lower:100,upper:500,selected:477}], card_variables:[],
    constraints:[{name:'cap',probe:'speed',stat:'max',relation:'at-most',limit:0.5,unit:'m/s',
      value:0.625,nominal_compliant:false,robust_status:'indeterminate'}],
    best_design:{...point(0.02,0.125),x:[477],discrete:[],objective_unit:'m',constraint_values:[0.625],
      constraint_units:['m/s'],worst_scenario:'speed',scenario_results:[
        {name:'travel',...point(0.02,0)}, {name:'speed',...point(0.01,0.125)}]},
  }};
  const opened = [], open = text => readImport([file('study.json',text)], {
    onDesignStudy:(original,r) => opened.push({original,r}),
  });
  const text = JSON.stringify(source, null, 2) + '\n';
  assert.equal(await open(text), null);
  assert.equal(opened[0].original, text);
  assert.deepEqual(opened[0].r.best_design.x, [477]);
  const ranked = structuredClone(source);
  ranked.receipt.iterations_completed = 2;
  ranked.receipt.doe_ranking = [
    {rank:1, iter:2, x:[477], discrete:[], worst_scenario:'speed', ...point(0.02,0.125)},
    {rank:2, iter:1, x:[135], discrete:[], worst_scenario:'speed', ...point(0.01,0.25)},
  ];
  await open(JSON.stringify(ranked));
  assert.equal(opened.at(-1).r.doe_ranking[1].x[0], 135);
  ranked.receipt.doe_ranking[1].max_violation = 0.05;
  await assert.rejects(open(JSON.stringify(ranked)), /ranking/);
  for (const edit of [
    r => { r.status = 'paused'; }, r => { r.authority = 'Verified'; },
    r => { r.variables[0].selected = 135; }, r => { r.constraints[0].nominal_compliant = true; },
    r => { r.best_design.worst_scenario = 'travel'; }, r => { r.best_design.scenario_results.pop(); },
    r => { r.best_design.scenario_results[0].raw_objective_qoi = null; },
  ]) {
    const changed = structuredClone(source);
    edit(changed.receipt);
    await assert.rejects(open(JSON.stringify(changed)), /design|scenarios/);
  }
  assert.equal(opened.length, 2);
});

// Small, synthetic steady export. The hottest node is not node zero.
const run='a'.repeat(64);
const field=vtk(1).replace('Name="temperature" Unit="K"','Name="region_label"')
  .replace('</Piece>','<PointData><DataArray type="Float64" Name="temperature" Unit="K" format="ascii">300 320.1234564 310 300</DataArray></PointData></Piece>');
function cooling() {
  const qoi='temperature-max';
  return {schema:'frankensim.report.engineering.v1',run_id:run,
    stages:[{stage:'conduction',summary:{vertices:'4',elements:'1',temperature_min:'300',temperature_max:'320.1234564'}}],
    qois:[{name:qoi,value:320.123456,unit:'kelvin',color:'Estimated',total_budget:null}],
    requirements:[{qoi,unit:'kelvin',region:'board',effective_limit:350,required_margin:5,nominal_margin:29.876544,
      outcome:'indeterminate',unmeasured_terms:['geometry'],decision_headroom:22.876544}],
    budget_terms:['roundoff','solver-algebraic','discretization','geometry','parameters','boundary-conditions','model-form','measurement']
      .map(kind=>({kind,qoi,...(kind==='geometry'?{state:'no-data',value:null}:kind==='parameters'
        ?{state:'interval',value:2}:{state:'negligible',value:0})}))};
}
const pair=(report=cooling(),xml=field)=>[file(run+'.report.json',JSON.stringify(report)),file(run+'.field.vtu',xml)];
test('point fits and selected mode shapes use only the unverified report view',async()=>{
  const seen=[], open=r=>readImport([file('saved.report.json',JSON.stringify(r))],{onEngineering:v=>seen.push(v)});
  const fit={schema:'frankensim.as-built-result.v1',command:'as-built',status:'ok',unit:'mm',
    qois:[{name:'largest-deviation',value:0.0009,unit:'mm'}],no_alignment_below:0.00084,least_squares_largest:0.0012,
    verdict:'fits',tolerance:0.001,uncertainty:0,hint:null,rotation:[[1,0,0],[0,1,0],[0,0,1]],translation:[0,0,0],
    points:[{point:'A',off_by:0.0009,x:0,y:0,z:-0.0009}],no_claim:'Listed points only.'};
  const mode={frequency_hz:31,damping_ratio:0.01,damping_spread:null,frequency_spread_hz:null,width_in_lines:0.6,
    shape:[{point:'edge',re:-1,im:0.15}]};
  const band={schema:'frankensim.modes-result.v1',command:'modes',status:'ok',points:['edge'],lines:101,
    from_hz:20,to_hz:60,modes:[mode],doubtful:[],unexplained:0.06,cut_short:null,conjugated:true,
    expected:{pairs:[{expected_hz:32,measured_hz:31,alike:null}],not_expected_hz:[],not_measured_hz:[],outside_the_band:1},
    no_claim:'Fitted to one plate.'};
  for (const r of [fit,band]) assert.equal(await open(r),null);
  for (const change of [{unit:'inch'},{no_alignment_below:0.001},{uncertainty:0.0005},{tolerance:null}])
    await assert.rejects(open({...fit,...change}),/alignment/);
  for (const change of [{points:['wrong']},{modes:[{...mode,shape:[]}]},{expected:null}])
    await assert.rejects(open({...band,...change}),/measured modes/);
  assert.deepEqual(seen,[fit,band]);
});

test('wall and pipe summaries keep face order, stud limits and partly known errors',async()=>{
  const face=value=>({value,unit:'K'}), layer=(name,a,b)=>({name,inner_face:face(a),outer_face:face(b)});
  const wall={schema:'frankensim.layers-result.v1',command:'layers',status:'ok',direction:'outward',
    transmittance:{value:1,least:0.8,most:1.2,unit:'W/(m2 K)'},
    qois:[{name:'heat',value:20,unit:'W'},{name:'inner-face',...face(300)},{name:'outer-face',...face(280)}],
    layers:[layer('foam',300,284),layer('brick',283,280)],
    requirements:[{qoi:'heat',effective_limit:25,left:5,relation:'at-most',outcome:'indeterminate',known_error:4.1}],
    budget_terms:[{kind:'model-form',qoi:'heat',unit:'W',value:4},
      {kind:'parameters',qoi:'heat',unit:'W',value:null,stated_part:0.1,unstated:['conductivity of brick']}],
    effects:[{name:'conductivity of foam',value:0.1,unit:'W'}],no_claim:'Mean faces only.'};
  const pipe={...wall,transmittance:{value:1,unit:'W/(m K)'},requirements:[],no_claim:'Steady flow.'};
  const seen=[], open=r=>readImport([file('layers.report.json',JSON.stringify(r))],{onEngineering:v=>seen.push(v)});
  for (const r of [wall,pipe]) assert.equal(await open(r),null);
  for (const edit of [
    {layers:[layer('bad',300,null)]},
    {transmittance:{...wall.transmittance,least:1.4}},
    {qois:[...wall.qois.slice(1),wall.qois[1]]},
    {effects:[{...wall.effects[0],unit:'K'}]},
    {requirements:[{...wall.requirements[0],outcome:'satisfied'}]},
    {budget_terms:[{...wall.budget_terms[1],unstated:[]}]},
  ]) await assert.rejects(open({...wall,...edit}),/wall or pipe report/);
  assert.deepEqual(seen,[wall,pipe]);
});

test('standalone engineering JSON opens saved extrema without constructing a mesh or replacing a run',async()=>{
  const first={index:0,time_s:0,value:297.04}, last={index:240,time_s:1200,value:341.09};
  const maximum={index:77,time_s:385,value:354.51};
  const r={...cooling(),project_name:'cabinet',qois:[{name:'cabinet.final',value:last.value,unit:'K',
    verdict:'UNASSESSED',color:'Estimated'}],requirements:[],
    over_time:[{name:'cabinet',unit:'K',first,last,minimum:first,maximum,count:241}]};
  const seen=[], open=report=>readImport([pair(report)[0]],{onEngineering:v=>seen.push(v)});
  assert.equal(await open(r),null);
  assert.deepEqual(seen,[r]);
  await assert.rejects(open({...r,run_id:'wrong'}),/run ID/);
  await assert.rejects(open({...r,qois:[{...r.qois[0],value:null}]}),/finite/);
  const probe=r.over_time[0];
  for (const change of [{maximum:null},{maximum:{...maximum,time_s:1201}},{count:240}]) {
    await assert.rejects(open({...r,over_time:[{...probe,...change}]}),/samples/);
  }
  await assert.rejects(readImport([{...pair(r)[0],size:8*1024*1024+1}],{onEngineering:v=>seen.push(v)}),/8 MiB/);
  assert.equal(seen.length,1);
});
test('cooling report follows the source mesh across either input order and snapshot restoration',async()=>{
  const files=pair();
  const result=await readImport(files,options);
  assert.deepEqual(await readImport(files.reverse(),options),result);
  assert.equal(result.cooling_report,JSON.stringify(cooling()));
  assert.equal(result.cooling.point,1);
  assert.equal(result.cooling.peakCount,1);
  // Both values round to the reported maximum. Only the second is an exact tie.
  for (const [other,count] of [['320.1234563',1],['320.1234564',2]]) {
    const trial=await readImport(pair(cooling(),field.replace(' 310 ', ' '+other+' ')),options);
    assert.equal(trial.cooling.peakCount,count);
  }
  assert.equal(probe(result.mesh,result.cooling.field,result.cooling.point).series[0].values[0],320.1234564);
  assert.equal(result.cooling.outcome,'indeterminate');
  result.cooling.outcome='satisfied';
  result.cooling.peakCount=4;
  const restore=()=>readImport([file('mesh.json',JSON.stringify(result))]);
  const restored=await restore();
  assert.equal(restored.cooling.outcome,'indeterminate');
  assert.equal(restored.cooling.peakCount,1);
  result.mesh.fields[result.cooling.field].values[0][1]+=1e-7;
  await assert.rejects(restore(),/extrema/);
});
test('G0 gray surface heat flows retain signs and require a consistent magnitude share',async()=>{
  const read=async changes=>{
    const r=cooling();
    Object.assign(r.stages[0].summary,{radiation_model:'area-mean-gray-surface-to-black-reservoir',
      radiative_out_w:'-1',convective_out_w:'3',radiative_magnitude_share:'0.25'},changes);
    return (await readImport(pair(r),options)).cooling.radiation;
  };
  assert.deepEqual(await read({}),{out:-1,convection:3,share:0.25,storage:null});
  assert.equal((await read({radiative_out_w:'0',convective_out_w:'0',radiative_magnitude_share:undefined})).share,null);
  for(const change of [{radiative_magnitude_share:'0.5'},{radiative_out_w:' '},{convective_out_w:undefined},
    {radiative_out_w:'0',convective_out_w:'0'}])
    await assert.rejects(read(change),/radiation/i);
});
test('only the matching run, original units and full-precision conduction field can accompany a report',async()=>{
  const [report,mesh]=pair();
  await assert.rejects(readImport([report]),/together/);
  await assert.rejects(readImport([report,mesh],{lengthUnit:'mm'}),/metres/);
  await assert.rejects(readImport([report,{...mesh,name:'other.field.vtu'}],options),/same run/);
  await assert.rejects(readImport([{...report,size:8388609},mesh],options),/8 MiB/);
  await assert.rejects(readImport(pair(cooling(),field.replace('Unit="K"','Unit="C"')),options),/point temperature/);
  await assert.rejects(readImport(pair(cooling(),vtk(320.1234564)),options),/point temperature/);
  await assert.rejects(readImport(pair(cooling(),field.replace('300 320','290 320')),options),/extrema/);
  for (const [change,reason] of [
    [r=>r.run_id='b'.repeat(64),/run ID/],
    [r=>r.stages[0].summary.elements='2',/mesh counts/],
    [r=>r.stages[0].summary.transient_final_time_s='2',/transient/],
    [r=>r.qois[0].value+=0.000001,/temperature-max/],
    [r=>r.qois.push(r.qois[0]),/temperature-max/],
    [r=>r.requirements[0].nominal_margin=30,/margin/],
    [r=>r.requirements[0].outcome='satisfied',/unmeasured/],
    [r=>r.requirements[0].decision_headroom=29,/headroom/],
    [r=>r.requirements[0].unmeasured_terms=[],/unmeasured/],
    [r=>r.budget_terms[3]=r.budget_terms[2],/duplicate/],
  ]) {
    const r=cooling(); change(r);
    await assert.rejects(readImport(pair(r),options),reason);
  }
});
test('fan comparison needs both unambiguous SI estimates and retains true zero power',async()=>{
  const pressure={name:'pressure-drop',value:4,unit:'pascal',color:'Estimated'};
  const power={name:'fan-power',value:0,unit:'watt',color:'Estimated'};
  const read=async extra=>{
    const report=cooling();
    report.qois.push(...extra);
    return (await readImport(pair(report),options)).cooling;
  };
  assert.deepEqual((await read([pressure,power])).fan,{pressure:4,power:0});
  for(const rows of [[power],[pressure],[pressure,power,power],[pressure,{...power,value:-1}],
    [pressure,{...power,value:null}],[power,{...pressure,unit:'bar'}],[power,{...pressure,color:'Verified'}]]){
    const c=await read(rows);
    assert.equal(c.fan,undefined);
    assert.equal(c.outcome,'indeterminate');
  }
});
test('one cooling endpoint retains its time and distinguishes unresolved temporal error from zero',async()=>{
  const r=cooling(),summary=r.stages[0].summary;
  Object.assign(summary,{transient_final_time_s:'2.5',transient_temporal_error_status:'estimated-order-one',
    transient_temporal_half_width_k:'7.5e-3'});
  const result=await readImport(pair(r),options);
  assert.deepEqual(result.cooling.endpoint,{time:2.5,halfWidth:.0075});
  assert.deepEqual(probe(result.mesh,result.cooling.field,1).time_s,[2.5]);
  assert.throws(()=>joinFrames([result,result],[0,2.5]),/single report/);
  result.mesh.time_s[0]=0;
  await assert.rejects(readImport([file('mesh.json',JSON.stringify(result))]),/Field time/);
  summary.transient_temporal_error_status='no-resolved-time-difference';
  await assert.rejects(readImport(pair(r),options),/transient temporal/);
  delete summary.transient_temporal_half_width_k;
  assert.equal((await readImport(pair(r),options)).cooling.endpoint.halfWidth,null);
  for (const time of ['0','-1','Infinity',2.5,null]) {
    summary.transient_final_time_s=time;
    await assert.rejects(readImport(pair(r),options),/final_time_s/);
  }
});
test('adaptive temperature reports distinguish an unresolved mesh from missing engineering inputs',async()=>{
  const r=cooling(), summary=r.stages[0].summary;
  const read=async()=> (await readImport(pair(r),options)).cooling;
  Object.assign(summary,{adaptive_status:'observed-tolerance-met',adaptive_stop:'enriched-maximum-comparison',
    adaptive_solved_meshes:'2',adaptive_tolerance_k:'0.01',adaptive_estimated_change_k:'0.002'});
  const term=r.budget_terms[2], q=r.qois[0], req=r.requirements[0];
  Object.assign(term,{state:'interval',value:0.004});
  q.discretization_error=0.004;
  req.decision_headroom-=0.004;
  assert.equal((await read()).adaptive.halfWidth,0.004);
  for (const change of [{adaptive_solved_meshes:'1'}, {adaptive_estimated_change_k:'0.02'},
    {adaptive_tolerance_k:'Infinity'}, {adaptive_status:'unresolved'}]) {
    const original={...summary};
    Object.assign(summary,change);
    await assert.rejects(read(),/adaptive/i);
    Object.assign(summary,original);
  }
  q.discretization_error=0.005;
  await assert.rejects(read(),/adaptive/i);
  q.discretization_error=null;
  Object.assign(term,{state:'no-data',value:null});
  req.unmeasured_terms.push(term.kind);
  req.decision_headroom+=0.004;
  Object.assign(summary,{adaptive_solved_meshes:'1',adaptive_status:'unresolved',adaptive_stop:'memory-budget'});
  delete summary.adaptive_tolerance_k;
  delete summary.adaptive_estimated_change_k;
  const unresolved=await read();
  assert.equal(unresolved.adaptive.halfWidth,null);
  assert.equal(unresolved.outcome,'indeterminate');
});

test('a fully measured budget retains only a consistent reported estimate',async()=>{
  const r=cooling();
  Object.assign(r.budget_terms[3],{state:'interval',value:1});
  r.qois[0].total_budget=3;
  const req=r.requirements[0];
  Object.assign(req,{outcome:'satisfied',unmeasured_terms:[],decision_headroom:null});
  assert.equal((await readImport(pair(r),options)).cooling.outcome,'satisfied');
  req.required_margin=35;
  await assert.rejects(readImport(pair(r),options),/decision/);
  req.outcome='violated';
  assert.equal((await readImport(pair(r),options)).cooling.outcome,'violated');
});

test('browser file boundary opens native VTR instead of treating it as JSON',async()=>{
  const selected=file('cooling.VTR',vtr(350));
  assert.equal(importKind([selected]),'mesh');
  const result=await readImport([selected],{lengthUnit:'mm'});
  assert.match(result.source.model,/VTR/);
  assert.equal(result.title,'cooling.VTR');
  assert.deepEqual(result.mesh.positions_m.at(-1),[.001,.001,.001]);
  assert.deepEqual(probe(result.mesh,0,0).series[0].values,[350]);
});
test('single VTU still requires coordinate units and preserves native fields',async()=>{
  await assert.rejects(readImport([file('a.vtu',vtk(321))]),/coordinate unit/);
  const result=await readImport([file('a.vtu',vtk(321))],options);
  assert.deepEqual(result.mesh,parseVTK(vtk(321),options).mesh);
});
test('CSV, signal JSON and mesh JSON retain their existing import paths',async()=>{
  const csv=await readImport([file('trace.csv','time_s,temperature_k\n0,300\n1,350\n')]);
  assert.deepEqual(csv.traces.series[0].values,[300,350]);
  assert.deepEqual(await readImport([file('trace.json',JSON.stringify(csv))]),csv);
  const mesh=parseVTK(vtk(320),options);
  assert.deepEqual(await readImport([file('mesh.json',JSON.stringify(mesh))]),mesh);
});
test('PVD sorts explicit times and keeps entity values without interpolation',async()=>{
  const pvd=collection(entry(20,'hot.vtu')+entry(0,'cold.vtu')+entry(5,'warm.vtu'));
  const result=await readImport([file('series.pvd',pvd),file('hot.vtu',vtk(500)),file('cold.vtu',vtk(300)),file('warm.vtu',vtk(350))],{lengthUnit:'cm',timeUnit:'ms'});
  assert.deepEqual(result.mesh.time_s,[0,.005,.02]);
  assert.deepEqual(probe(result.mesh,0,0).series[0].values,[300,350,500]);
  assert.equal(result.mesh.positions_m[1][0],.01);
  assert.ok(result.source.notes.some(n=>n.includes('ms')&&n.includes('without interpolation')));
  assert.ok(result.source.notes.every(n=>!n.startsWith('Static snapshot:')));
});
test('system reports retain step times, units and only the recorded part of a channel',async()=>{
  const report = {schema:'frankensim.system.result.v0', no_claim:'Lumped elements only.',
    samples:[{time_s:0, values:{'body.temperature_k':300,'link.heat_w':null}},
      {time_s:.01, values:{'body.temperature_k':302,'link.heat_w':-8}},
      {time_s:.013, values:{'body.temperature_k':301,'link.heat_w':2}}]};
  const imported = async chooseChannels => readImport(
    [file('scene.json',JSON.stringify(report))], {chooseChannels});
  const result = await imported(channels => {
    assert.deepEqual(channels, [
      {name:'body.temperature_k',unit:'K',start_s:0,end_s:.013,sample_count:3,issue:null},
      {name:'link.heat_w',unit:'W',start_s:.01,end_s:.013,sample_count:2,issue:null},
    ]); return ['link.heat_w'];
  });
  assert.deepEqual(result.traces.time_s,[.01,.013]);
  assert.deepEqual(result.traces.series[0],{id:'s0',label:'link.heat_w',unit:'W',values:[-8,2]});
  assert.ok(result.source.notes.includes(report.no_claim));
  assert.equal(await imported(() => null),null);
  await assert.rejects(imported(() => ['missing']),/selected channel/);
  report.samples[1].values['body.temperature_k'] = null;
  await assert.rejects(imported(() => ['body.temperature_k']),/internal gap/);
  report.samples[1].time_s = .015;
  await assert.rejects(imported(() => ['link.heat_w']),/strictly increasing/);
});
test('system channels import together with exact irregular times, values, units and selection order',async()=>{
  const input = {schema:'frankensim.system.result.v0',no_claim:'Synthetic integration fixture only.',
    samples:[0,.01,.013,.04].map((time_s,i) => ({time_s,values:{
      'hot.temperature_k':300+i, 'cold.temperature_k':280-i,
      'link.heat_w':i === 0 || i === 3 ? null : -i,
      'link.current_a':i === 0 || i === 3 ? null : i/10,
    }}))};
  const imported = names => readImport([file('coupled.json',JSON.stringify(input))],{chooseChannels:()=>names});
  const all = await imported(['cold.temperature_k','hot.temperature_k']);
  assert.deepEqual(all.traces.time_s,[0,.01,.013,.04]);
  assert.deepEqual(all.traces.series.map(c=>[c.label,c.unit,c.values]),[
    ['cold.temperature_k','K',[280,279,278,277]],['hot.temperature_k','K',[300,301,302,303]],
  ]);
  const ports = await imported(['link.heat_w','link.current_a']);
  assert.deepEqual(ports.traces.time_s,[.01,.013]);
  assert.deepEqual(ports.traces.series.map(c=>[c.unit,c.values]),[['W',[-1,-2]],['A',[.1,.2]]]);
  assert.equal(ports.schema,'frankensim.observatory/v1');
  assert.equal(ports.source.model,'FrankenSim system scene');
  assert.ok(ports.source.notes.includes(input.no_claim));
  assert.ok(ports.source.notes.some(n=>n.includes('Selected 2 of 4 channels')));
  await assert.rejects(imported(['hot.temperature_k','link.heat_w']),/different recorded intervals/);
  assert.equal(await imported(null),null);
});
test('system selection is bounded at twelve distinct known channels',async()=>{
  const names = Array.from({length:13},(_,i)=>`body${i}.temperature_k`);
  const input = {schema:'frankensim.system.result.v0',samples:[0,1].map(time_s =>
    ({time_s,values:Object.fromEntries(names.map((name,i)=>[name,300+i+time_s]))}))};
  const imported = selected => readImport([file('many.json',JSON.stringify(input))],{chooseChannels:()=>selected});
  assert.equal((await imported(names.slice(0,12))).traces.series.length,12);
  await assert.rejects(imported(names),/1–12/);
  await assert.rejects(imported([]),/1–12/);
  await assert.rejects(imported(names[0]),/1–12/);
  await assert.rejects(imported([names[0],names[0]]),/only once/);
  await assert.rejects(imported(['missing']),/selected channel/);
  await assert.rejects(readImport([file('many.json',JSON.stringify(input))]),/Choose recorded channels/);
});
test('unavailable system channels expose their reason without concealing usable channels',async()=>{
  const input = {schema:'frankensim.system.result.v0',samples:[0,1,2].map(time_s => ({time_s,values:{
    valid:time_s, gap:time_s===1?null:time_s, absent:null, bad:time_s===1?'bad':0,
  }}))};
  const imported = chooseChannels => readImport([file('partial.json',JSON.stringify(input))],{chooseChannels});
  const snapshot = await imported(channels => {
    assert.equal(channels.length,4);
    assert.equal(channels[0].issue,null);
    assert.match(channels[1].issue,/internal gap/);
    assert.match(channels[2].issue,/at least two/);
    assert.equal(channels[2].start_s,null);
    assert.match(channels[3].issue,/finite numbers/);
    return ['valid'];
  });
  assert.deepEqual(snapshot.traces.series[0].values,[0,1,2]);
  await assert.rejects(imported(()=>['valid','gap']),/internal gap/);
  await assert.rejects(imported(()=>['bad']),/finite numbers/);
  await assert.rejects(imported(()=>['absent']),/at least two/);
});
test('unknown system coordinates remain separately labelled and unsampled runs refuse',async()=>{
  const input = {schema:'frankensim.system.result.v0',samples:[0,1].map(time_s =>
    ({time_s,values:{'motor.controller_output':time_s}}))};
  const imported = () => readImport([file('unknown.json', JSON.stringify(input))]);
  assert.equal((await imported()).traces.series[0].unit,'unspecified');
  input.samples = [];
  await assert.rejects(imported(),/sample_every_s/);
});
test('folder selection resolves exact relative names including nested duplicate basenames',async()=>{
  const pvd=collection(entry(0,'cold/frame.vtr')+entry(1,'hot/frame.vtr'));
  const result=await readImport([file('series.pvd',pvd,'results/series.pvd'),
    file('frame.vtr',vtr(300),'results/cold/frame.vtr'),file('frame.vtr',vtr(400),'results/hot/frame.vtr')],options);
  assert.deepEqual(result.mesh.fields[0].values,[[300],[400]]);
  await assert.rejects(readImport([file('series.pvd',pvd),file('frame.vtr',vtr(300))],options),/Missing PVD frame: cold\/frame.vtr/);
});
test('PVD XML entities and literal percent characters resolve selected files exactly',async()=>{
  const pvd=collection(entry(0,'./hot &amp; 100%.vtu'));
  const result=await readImport([file('series.pvd',pvd),file('hot & 100%.vtu',vtk(400))],options);
  assert.equal(result.mesh.fields[0].values[0][0],400);
});
test('a repeated frame reference is read once and can have several explicit times',async()=>{
  let reads=0;
  const shared={...file('one.vtu',vtk(310)),text:async()=>{reads++;return vtk(310);}};
  const result=await readImport([file('series.pvd',collection(entry(0,'one.vtu')+entry(1,'one.vtu'))),shared],options);
  assert.equal(reads,1);assert.deepEqual(result.mesh.fields[0].values,[[310],[310]]);
});
test('PVD clock units are explicit and converted clocks must remain distinct',async()=>{
  const files=[file('series.pvd',collection(entry(0,'a.vtu'))),file('a.vtu',vtk(300))];
  await assert.rejects(readImport(files,{lengthUnit:'m'}),/timestep unit/);
  files[0]=file('series.pvd',collection(entry('1e-323','a.vtu')+entry('2e-323','a.vtu')));
  await assert.rejects(readImport(files,{lengthUnit:'m',timeUnit:'us'}),/strictly increasing/);
});
test('missing frames are refused before any frame is read',async()=>{
  let reads=0;
  const a={...file('a.vtu',vtk(300)),text:async()=>{reads++;return vtk(300);}};
  await assert.rejects(readImport([file('series.pvd',collection(entry(0,'a.vtu')+entry(1,'missing.vtu'))),a],options),/Missing PVD frame/);
  assert.equal(reads,0);
});
for (const [name,changed] of [
  ['geometry',vtk(400).replace('0 0 0 1 0 0','0 0 0 2 0 0')],
  ['field units',vtk(400).replace('Unit="K"','Unit="Pa"')],
  ['field identity',vtk(400).replace('Name="temperature"','Name="pressure"')],
]) test(`PVD refuses changed ${name} without returning a partial run`,async()=>{
  await assert.rejects(readImport([file('series.pvd',collection(entry(0,'a.vtu')+entry(1,'b.vtu'))),
    file('a.vtu',vtk(300)),file('b.vtu',changed)],options),/changed geometry, field layout or source/);
});
test('ambiguous file selections never silently import only their first file',async()=>{
  assert.throws(()=>importKind([]),/Select/);
  assert.throws(()=>importKind([file('a.vtu',''),file('b.vtu','')]),/PVD collection/);
  assert.throws(()=>importKind([file('a.pvd',''),file('b.pvd','')]),/one PVD/);
  await assert.rejects(readImport([file('series.pvd',collection(entry(0,'a.vtu'))),file('a.vtu',vtk(1)),file('a.vtu',vtk(2))],options),/Ambiguous selected path/);
});
test('aggregate size and count budgets refuse before reading files',async()=>{
  let reads=0;
  const huge={name:'a.vtu',size:MESH_LIMITS.bytes+1,text:async()=>{reads++;return vtk(300);}};
  await assert.rejects(readImport([huge],options),/aggregate 32 MiB/);
  const files=[file('series.pvd',''),...Array.from({length:513},(_,i)=>file(`f${i}.vtu`,''))];
  await assert.rejects(readImport(files,options),/512 frame files/);
  assert.equal(reads,0);
});
test('repeated frame files still spend the aggregate field-value budget',async()=>{
  const points='0 0 0 1 0 0 0 1 0 0 0 1'+Array(4996).fill(' .5 .5 .5').join('');
  const arrays=Array.from({length:20},(_,i)=>`<DataArray type="Float64" Name="f${i}" format="ascii">${Array(5000).fill(0).join(' ')}</DataArray>`).join('');
  const large=vtk(300).replace('NumberOfPoints="4"','NumberOfPoints="5000"')
    .replace('0 0 0 1 0 0 0 1 0 0 0 1',points).replace('<CellData>',`<PointData>${arrays}</PointData><CellData>`);
  let reads=0;
  const shared={...file('one.vtu',large),text:async()=>{reads++;return large;}};
  await assert.rejects(readImport([file('series.pvd',collection(Array.from({length:20},(_,i)=>entry(i,'one.vtu')).join(''))),shared],options),/2,000,000-value/);
  assert.equal(reads,1);
});
test('full 512-frame manifests fit the XML token budget',()=>{
  const frames=parsePVD(collection(Array.from({length:512},(_,i)=>entry(i,`f${i}.vtu`)).join('\n')));
  assert.equal(frames.length,512);assert.equal(frames.at(-1).time,511);
  assert.throws(()=>parsePVD(collection(Array.from({length:513},(_,i)=>entry(i,'f.vtu')).join(''))),/512/);
});
for (const [name,body,pattern] of [
  ['missing clock','<DataSet file="a.vtu"/>',/explicit finite timestep/],
  ['nonfinite clock',entry('NaN','a.vtu'),/finite/],
  ['negative clock',entry(-1,'a.vtu'),/nonnegative/],
  ['duplicate clock',entry(0,'a.vtu')+entry(0,'b.vtu'),/duplicate times/],
  ['multiple parts',entry(0,'a.vtu','part="0"')+entry(1,'b.vtu','part="1"'),/multiple parts/],
  ['multiple groups',entry(0,'a.vtu','group="a"')+entry(1,'b.vtu','group="b"'),/multiple parts or groups/],
  ['absolute path',entry(0,'/tmp/a.vtu'),/relative/],
  ['remote path',entry(0,'https://example.com/a.vtu'),/relative/],
  ['parent traversal',entry(0,'../a.vtu'),/Parent-directory/],
  ['unsupported frame',entry(0,'a.pvtu'),/VTU or VTR/],
  ['embedded content','<DataSet timestep="0" file="a.vtu"><DataArray/></DataSet>',/Unsupported content/],
]) test(`PVD refuses ${name}`,()=>assert.throws(()=>parsePVD(collection(body)),pattern));
test('PVD refuses external declarations and malformed XML',()=>{
  assert.throws(()=>parsePVD('<!DOCTYPE x [<!ENTITY x SYSTEM "file:///etc/passwd">]>'+collection(entry(0,'a.vtu'))),/DTD/);
  assert.throws(()=>parsePVD(collection(entry(0,'a.vtu')).replace('</Collection>','</Piece>')),/Mismatched/);
});
