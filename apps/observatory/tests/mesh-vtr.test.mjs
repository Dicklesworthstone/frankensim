import {test} from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,writeFile,readFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {parseVTK,parseVTU} from '../import-vtu.mjs';
import {joinFrames,probe,validateMeshSnapshot} from '../mesh-data.mjs';
import {readImport} from '../import-files.mjs';
// Exact cooling-cht field/coordinate structure, with synthetic values. This is
// exporter compatibility evidence, not execution of the Rust cooling solver.
export function fixture({axes=[[0,1,3],[0,2,5],[0,4,9]],origin=[0,0,0],units=true}={}) {
  const extent=axes.flatMap((a,i)=>[origin[i],origin[i]+a.length-1]).join(' ');
  const cells=axes.reduce((n,a)=>n*Math.max(1,a.length-1),1),points=axes.reduce((n,a)=>n*a.length,1);
  const arr=(name,values,components=1,type='Float64',unit='')=>`<DataArray type="${type}" Name="${name}" NumberOfComponents="${components}"${units&&unit?` Unit="${unit}"`:''} format="ascii">${values.join(' ')}</DataArray>`;
  return `<?xml version="1.0"?>\n<VTKFile type="RectilinearGrid" version="0.1" byte_order="LittleEndian">
<RectilinearGrid WholeExtent="${extent}"><Piece Extent="${extent}">
<PointData>${arr('displacement',Array.from({length:points*3},(_,i)=>i*.001),3,'Float64','m')}</PointData>
<CellData Scalars="temperature_k" Vectors="velocity_m_s">
${arr('temperature_k',Array.from({length:cells},(_,i)=>300+i),1,'Float64','K')}
${arr('velocity_m_s',Array.from({length:cells*3},(_,i)=>i-7),3,'Float64','m/s')}
${arr('pressure_pa',Array.from({length:cells},(_,i)=>i*100),1,'Float64','Pa')}
${arr('material',Array.from({length:cells},(_,i)=>i%3),1,'Int32')}
</CellData><Coordinates>${axes.map((a,i)=>arr('xyz'[i],a)).join('')}</Coordinates>
</Piece></RectilinearGrid></VTKFile>`;
}
test('VTR lowers nonuniform axes to original x-fastest cells with exact associated data',()=>{
  const s=parseVTK(fixture(),{lengthUnit:'m'}),m=s.mesh;
  assert.equal(m.positions_m.length,27);assert.equal(m.cell_count,8);assert.equal(m.triangles.length,48);
  assert.deepEqual(m.positions_m[14],[3,2,4]);
  assert.deepEqual(m.source_cells[0],[0,1,4,3,9,10,13,12]);
  assert.deepEqual(m.source_cells[7],[13,14,17,16,22,23,26,25]);
  assert.deepEqual(m.fields.map(f=>[f.label,f.unit,f.association]),[
    ['displacement','m','point'],['temperature_k','K','cell'],['velocity_m_s','m/s','cell'],['pressure_pa','Pa','cell'],['material','unspecified','cell']]);
  assert.equal(probe(m,1,7).series[0].values[0],307);
  assert.equal(probe(m,2,7,'2').series[0].values[0],16);
  assert.equal(m.displacement_field,undefined); // A field name never enables deformation.
  assert.deepEqual(parseVTU(fixture(),{lengthUnit:'m'}),s); // Legacy API stays compatible.
});
test('nonzero and negative extent origins do not shift or permute coordinates',()=>{
  const a=parseVTK(fixture(),{lengthUnit:'m'}),b=parseVTK(fixture({origin:[-12,15,6]}),{lengthUnit:'m'});
  assert.deepEqual(a.mesh,b.mesh);
});
test('coordinate scaling never rescales field values or invents missing field units',()=>{
  const a=parseVTK(fixture({units:false}),{lengthUnit:'mm'}).mesh;
  assert.deepEqual(a.positions_m.at(-1),[3,5,9].map(v=>v*.001));
  assert.equal(a.fields[1].values[0][7],307);assert.equal(a.fields[1].unit,'unspecified');
  assert.throws(()=>parseVTK(fixture()),/coordinate unit/);
});
// Four synthetic cells, two tied maxima and an unused material (ID 2).
function chtPair() {
  const field = new File([`<VTKFile type="RectilinearGrid" version="0.1" byte_order="LittleEndian">
<RectilinearGrid WholeExtent="0 4 0 1 0 1"><Piece Extent="0 4 0 1 0 1">
<CellData>
  <DataArray type="Float64" Name="temperature_k" format="ascii">301 320 312 320</DataArray>
  <DataArray type="Float64" Name="pressure_pa" format="ascii">2 0 0 0</DataArray>
  <DataArray type="Float64" Name="velocity_m_s" NumberOfComponents="3" format="ascii">3 0 4 0 0 0 0 0 0 0 0 0</DataArray>
  <DataArray type="Int32" Name="material" format="ascii">0 1 3 1</DataArray>
</CellData><Coordinates>
  <DataArray type="Float64" Name="x" format="ascii">0 1 3 4 6</DataArray>
  <DataArray type="Float64" Name="y" format="ascii">0 1</DataArray>
  <DataArray type="Float64" Name="z" format="ascii">0 1</DataArray>
</Coordinates></Piece></RectilinearGrid></VTKFile>`],'model.vtr');
  const report={schema:'frankensim.cooling-cht.result.v1',status:'completed',evidence:'Estimated',
    solver:'fv-simplec',cells:4,fluid_cells:1,graded:true,voxel_m:1,vtk:'model.vtr',
    flow:{max_speed_m_s:5,inflow_m3_s:3},energy:{source_w:2,boundary_outflow_w:2,balance_relative_residual:0},
    max_solid_temperature_k:320,max_solid_at_m:[5,.5,.5],
    materials:[{name:'board',cells:2,mean_temperature_k:320,max_temperature_k:320},
      {name:'case',cells:1,mean_temperature_k:312,max_temperature_k:312}]};
  return {field,report};
}
test('G0 paired CHT import retains original cells, sparse material IDs and SI fields in either order',async()=>{
  const {field,report}=chtPair();
  const text=JSON.stringify(report,null,2)+'\n',file=new File([text],'result.json');
  const s=await readImport([file,field],{lengthUnit:'m'});
  assert.deepEqual(await readImport([field,file],{lengthUnit:'m'}),s);
  const relocated=new File([JSON.stringify({...report,vtk:'/original/run/model.vtr'})],'copy.json');
  assert.deepEqual((await readImport([relocated,field],{lengthUnit:'m'})).cht,s.cht);
  assert.equal(s.cht_report,text);
  assert.equal(s.cooling,undefined);
  assert.deepEqual(s.mesh.fields.map(f=>f.unit),['K','Pa','m/s','1']);
  assert.deepEqual(s.cht.materials.map(m=>[m.id,m.name,m.point]),[[1,'board',3],[3,'case',2]]);
  assert.equal(s.cht.point,3);
  assert.equal(s.cht.speedPoint,0);
  assert.equal(s.cht.peakSpeed,5);
  assert.deepEqual(validateMeshSnapshot({...s,cht:{peak:999}}),s);
  await assert.rejects(readImport([file]),/together/);
  await assert.rejects(readImport([file,field],{lengthUnit:'mm'}),/metres/);
  await assert.rejects(readImport([file,new File([field],'other.vtr')],{lengthUnit:'m'}),/original VTR/);
  assert.throws(()=>validateMeshSnapshot({...s,cooling_report:'{}'}),/one source/);
  for(const alter of [x=>x.mesh.fields[0].values[0][2]++,x=>x.mesh.fields[1].unit='psi',
    x=>x.mesh.fields[2].values[0][0]=0,x=>x.mesh.fields[3].values[0][3]=3,x=>x.mesh.time_s[0]=1]){
    const bad=structuredClone(s);alter(bad);
    assert.throws(()=>validateMeshSnapshot(bad),/CHT|grid|recorded time/i);
  }
});
test('G0 compact board import cross-checks the hidden cells and signed junction heat flows',async()=>{
  const {field,report}=chtPair();
  report.materials.pop();
  report.components=[{name:'U1',power_w:2,junction_temperature_k:312,case_w:2.5,board_w:-.5}];
  const open=(r=report,f=field)=>readImport([new File([JSON.stringify(r)],'result.json'),f],{lengthUnit:'m'});
  const s=await open();
  assert.deepEqual(s.cht.junctions,[{name:'U1',point:2,power:2,temperature:312,board:-.5,casing:2.5}]);
  assert.equal(s.cht.point,3); // The board itself is hotter.
  assert.deepEqual(validateMeshSnapshot({...s,cht:{junctions:[]}}).cht,s.cht);
  for(const change of [{junction_temperature_k:320},{case_w:2},{board_w:null},{power_w:3,case_w:3.5}]){
    await assert.rejects(open({...report,components:[{...report.components[0],...change}]}),/junction|board heat/i);
  }
  const tied=new File([(await field.text()).replace('0 1 3 1','0 3 3 1').replace('301 320 312','301 312 312')],'model.vtr');
  report.materials[0].cells=1;
  report.components.push({name:'U2',power_w:0,junction_temperature_k:312,case_w:.1,board_w:-.1});
  const pair=await open(report,tied);
  assert.deepEqual(pair.cht.junctions.map(c=>[c.name,c.point]),[['U1',undefined],['U2',undefined]]);
});
test('G0 three-grid CHT retains measured levels and never invents a band for oscillating values',async()=>{
  // Manufactured T(h)=320-4h² on successively halved grids.
  const {report}=chtPair();
  const splits=[1,2,4], fine={...report,cells:512,max_solid_temperature_k:319.75};
  const raw={schema:'frankensim.cooling-cht.convergence.v1',status:'completed',evidence:'Estimated',
    splits,levels:splits.map(split=>({split,cells:8*split**3})),fine_result:fine,
    quantities:[{name:'max_solid_temperature_k',values:[316,319,319.75],spread:3.75,
      convergence:'monotone',observed_order:2,order_used:2,extrapolated:320,gci:.3125}]};
  const read=async edit=>{
    const data=structuredClone(raw);
    edit?.(data,data.quantities[0]);
    let result;
    const text=JSON.stringify(data)+'\n';
    assert.equal(await readImport([new File([text],'grid.json')],{onGridStudy:(original,study)=>{
      assert.equal(original,text); result=study;
    }}),null);
    return result.quantities[0];
  };
  assert.deepEqual(await read(),{...raw.quantities[0],unit:'K'});
  const alternate=(_,q)=>Object.assign(q,{values:[316,321,319.75],spread:5,convergence:'oscillatory',
    observed_order:null,order_used:null,extrapolated:null,gci:null});
  assert.equal((await read(alternate)).gci,null);
  await assert.rejects(read((d,q)=>{alternate(d,q);q.gci=0;}),/Unexpected order or band/);
  await assert.rejects(read((_,q)=>q.gci=.1),/GCI/);
  await assert.rejects(read((_,q)=>q.observed_order=3),/GCI/);
  await assert.rejects(read((_,q)=>q.values[2]=320),/fine result/);
  await assert.rejects(read(d=>d.levels.reverse()),/cell counts/);
  await assert.rejects(read(d=>d.quantities.push(d.quantities[0])),/fine result/);
});
test('G0 CHT transient keeps one final field distinct from a hotter recorded maximum',async()=>{
  const {field,report}=chtPair();
  report.solver='fv-simplec-frozen-flow-transient';
  report.transient={steps:400,final_max_solid_temperature_k:320,records:[
    {time_s:.5,max_solid_temperature_k:340,source_energy_j:2/400,stored_energy_change_j:2/400,
      boundary_outflow_j:0,closure_j:0,radiated_w:0},
    {time_s:1,max_solid_temperature_k:320,source_energy_j:2/400,stored_energy_change_j:-3/400,
      boundary_outflow_j:5/400,closure_j:0,radiated_w:0}]};
  Object.assign(report.energy,{storage_rate_w:-3,physical_outflow_w:5});
  const open=()=>readImport([field,new File([JSON.stringify(report)],'trace.json')],{lengthUnit:'m'});
  const s=await open();
  assert.deepEqual(s.mesh.time_s,[1]);
  assert.deepEqual(s.cht.endpoint,{time:1,high:340,highTime:.5,storage:-3});
  assert.equal(s.cht.out,5);
  assert.equal(s.cht.peak,320);
  assert.deepEqual(s.cht.history.time_s,[.5,1]);
  assert.deepEqual(s.cht.history.series.map(c=>c.values),[[340,320],[.005,.005],[.005,-.0075],[0,.0125],[0,0],[0,0]]);
  s.cht.history.series[0].values[0]=0;
  assert.equal(validateMeshSnapshot(s).cht.history.series[0].values[0],340);
  const inconsistent=JSON.stringify({...report,energy:{...report.energy,source_w:0}});
  assert.throws(()=>validateMeshSnapshot({...s,cht_report:inconsistent}),/heat rates/);
  const first=report.transient.records[0];
  first.time_s=.501;
  await assert.rejects(open(),/solver clock/);
  first.time_s=.5;
  first.closure_j=1e-5;
  await assert.rejects(open(),/closure/);
  first.closure_j=0;
  report.energy.storage_rate_w=3;
  await assert.rejects(open(),/heat rates/);
  report.energy.storage_rate_w=-3;
  report.transient.records[1].max_solid_temperature_k=340;
  await assert.rejects(open(),/final field/);
  report.transient.records[1].time_s=.25;
  await assert.rejects(open(),/times must increase/);
});
for(const fixed of [0,1,2])test(`planar grid on axis ${fixed} retains all quad source cells`,()=>{
  const axes=[[0,1,3],[0,2,5],[0,4,9]];axes[fixed]=[7];
  const m=parseVTK(fixture({axes}),{lengthUnit:'cm'}).mesh;
  assert.equal(m.cell_count,4);assert.equal(m.triangles.length,8);
  assert.ok(m.source_types.every(t=>t===9));assert.ok(m.positions_m.every(p=>p[fixed]===.07));
});
test('recorded sequence keeps topology and uses supplied physical times',()=>{
  const a=parseVTK(fixture(),{lengthUnit:'m'}),b=structuredClone(a);b.mesh.fields[1].values[0][0]=900;
  const s=joinFrames([a,b],[.1,.5]);
  assert.deepEqual(probe(s.mesh,1,0).series[0].values,[300,900]);
  b.mesh.positions_m[0][0]=-.1;assert.throws(()=>joinFrames([a,b],[0,1]),/changed geometry/);
});
for(const [name,change,pattern] of [
  ['multiple pieces',s=>s.replace('</RectilinearGrid>','<Piece Extent="0 2 0 2 0 2"/></RectilinearGrid>'),/one Piece/],
  ['partial pieces',s=>s.replace('Piece Extent="0 2','Piece Extent="0 1'),/Partial/],
  ['reversed extent',s=>s.replaceAll('0 2 0 2 0 2','2 0 0 2 0 2'),/extent/],
  ['grid budget',s=>s.replaceAll('0 2 0 2 0 2','0 49999 0 49999 0 49999'),/budget/],
  ['coordinate order',s=>s.replace('>0 1 3</DataArray>','>0 3 1</DataArray>'),/strictly increasing/],
  ['duplicate axis',s=>s.replace('>0 1 3</DataArray>','>0 1 1</DataArray>'),/strictly increasing/],
  ['coordinate arity',s=>s.replace('>0 1 3</DataArray>','>0 1</DataArray>'),/expected 3/],
  ['field arity',s=>s.replace('300 301 302 303 304 305 306 307','300 301'),/expected 8/],
  ['compressed',s=>s.replace('type="RectilinearGrid"','type="RectilinearGrid" compressor="vtkZLibDataCompressor"'),/uncompressed/],
  ['binary',s=>s.replace('format="ascii"','format="binary"'),/ASCII/],
  ['nonfinite field',s=>s.replace('300 301','NaN 301'),/numeric/],
  ['external entities',s=>'<!DOCTYPE x [<!ENTITY x SYSTEM "file:///etc/passwd">]>'+s,/DTD/],
])test(`VTR refuses ${name} rather than publishing a partial mesh`,()=>assert.throws(()=>parseVTK(change(fixture()),{lengthUnit:'m'}),pattern));
test('actual converter reads VTR sequences and never overwrites an output',async()=>{
  const dir=await mkdtemp(join(tmpdir(),'observatory-vtr-')),a=join(dir,'a.vtr'),b=join(dir,'b.vtr'),out=join(dir,'sequence.json');
  await writeFile(a,fixture());await writeFile(b,fixture().replace('300 301','310 311'));
  const tool=fileURLToPath(new URL('../tools/vtu-to-observatory.mjs',import.meta.url));
  const args=[tool,'--units','m','--output',out,'--times','0,2',a,b];
  const run=spawnSync(process.execPath,args,{encoding:'utf8'});assert.equal(run.status,0,run.stderr);
  const s=JSON.parse(await readFile(out,'utf8'));assert.deepEqual(s.mesh.time_s,[0,2]);
  assert.deepEqual(probe(s.mesh,1,0).series[0].values,[300,310]);
  assert.notEqual(spawnSync(process.execPath,args).status,0);
});
