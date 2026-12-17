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
