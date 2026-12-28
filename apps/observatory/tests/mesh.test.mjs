import {test} from 'node:test';
import assert from 'node:assert/strict';
import {MESH_SCHEMA,validateMeshSnapshot,frameAt,fieldRange,fieldExtrema,probe,joinFrames,compareMeshField} from '../mesh-data.mjs';
import {parseVTU,exterior} from '../import-vtu.mjs';
import {spawnSync} from 'node:child_process';
import {mkdtemp,writeFile,readFile,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';

test('G0 field extrema identify original samples, with earliest frame and lowest index winning ties', () => {
  const field = {components:3, values:[[3,4,0, -5,0,0], [-5,0,0, 0,-8,6]]};
  assert.deepEqual(fieldExtrema(field), {
    min:{value:5,frame:0,entity:0}, max:{value:10,frame:1,entity:1},
  });
  assert.deepEqual(fieldExtrema(field, '0').min, {value:-5,frame:0,entity:1});
  assert.deepEqual(fieldExtrema(field, '1', 1), {
    min:{value:-8,frame:1,entity:1}, max:{value:0,frame:1,entity:0},
  });
  assert.deepEqual(fieldRange(field, '1'), [-8,4]);
  assert.deepEqual(fieldExtrema({components:1,values:[[-2,-2],[-3,-1]]}).max,
    {value:-1,frame:1,entity:1});
});

export function fixture({type=10, points=[[0,0,0],[1,0,0],[0,1,0],[0,0,1]],cells=[[0,1,2,3]],field='310 320 330 340'}={}) {
  return `<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt64">
<UnstructuredGrid><Piece NumberOfPoints="${points.length}" NumberOfCells="${cells.length}">
<Points><DataArray type="Float64" Name="Points" NumberOfComponents="3" format="ascii">${points.flat().join(' ')}</DataArray></Points>
<Cells><DataArray type="Int64" Name="connectivity" format="ascii">${cells.flat().join(' ')}</DataArray>
<DataArray type="Int64" Name="offsets" format="ascii">${cells.map((c,i)=>cells.slice(0,i+1).reduce((n,c)=>n+c.length,0)).join(' ')}</DataArray>
<DataArray type="UInt8" Name="types" format="ascii">${cells.map(()=>type).join(' ')}</DataArray></Cells>
<PointData><DataArray type="Float64" Name="Temperature" NumberOfComponents="1" format="ascii" Unit="K">${field}</DataArray>
<DataArray type="Float64" Name="Heat &amp; flux" NumberOfComponents="3" format="ascii" Unit="W/m²">${points.map(()=>[3,4,0]).flat().join(' ')}</DataArray></PointData>
<CellData><DataArray type="Int32" Name="MaterialIndex" NumberOfComponents="1" format="ascii">${cells.map((_,i)=>i+7).join(' ')}</DataArray></CellData>
</Piece></UnstructuredGrid></VTKFile>`;
}
const imported=()=>parseVTU(fixture(),{lengthUnit:'m'});
test('G3 paired fields follow original entities, recorded times and field identity across reorderings',()=>{
  const sequence=joinFrames([imported(),imported(),imported()],[0,.1,.8]).mesh;
  const current=structuredClone(sequence);
  current.fields.reverse();
  const temperatures=current.fields[2].values;
  temperatures[1][3]-=11;
  temperatures[1][2]+=11;
  temperatures[2][0]-=11;
  assert.deepEqual(compareMeshField(current,sequence,2),{pinned:0,peak:{frame:1,entity:2,delta:11}});
  assert.deepEqual(compareMeshField(sequence,current,0).peak,{frame:1,entity:2,delta:-11});
  current.fields[1].values[2][0]=-3;
  assert.deepEqual(compareMeshField(current,sequence,1).peak,{frame:0,entity:0,delta:0});
  assert.deepEqual(compareMeshField(current,sequence,1,'0').peak,{frame:2,entity:0,delta:-6});
  current.time_s[1]=.2;
  assert.deepEqual(compareMeshField(current,sequence,2),{pinned:0,peak:null});
  assert.deepEqual(compareMeshField(current,imported().mesh,2),{pinned:0,peak:null});
});
test('G0 source geometry, cell identity, field type and declared units constrain comparisons',()=>{
  const original=imported().mesh;
  assert.equal(compareMeshField(original,imported().mesh,2),null); // Unspecified unit
  original.fields[2].unit='Pa';
  const current=structuredClone(original);
  current.fields[2].values[0][0]=3;
  assert.deepEqual(compareMeshField(current,original,2).peak,{frame:0,entity:0,delta:-4});
  const surface=structuredClone(current);
  delete surface.source_cells;delete surface.source_types;
  assert.equal(compareMeshField(surface,structuredClone(surface),2),null);
  for(const change of [
    m=>m.positions_m[0][0]=1e-13,
    m=>m.source_cells[0].reverse(),
    m=>m.fields[2].unit='kPa',
    m=>m.fields[2].label='pressure',
    m=>m.fields[2].association='point',
    m=>m.fields[2].components=3,
  ]){
    const other=structuredClone(original);change(other);
    assert.equal(compareMeshField(current,other,2),null);
  }
});
test('read native writer layout: retain units, vectors, cell ownership and exact values',()=>{
 const s=imported(); assert.equal(s.schema,MESH_SCHEMA);assert.equal(s.mesh.triangles.length,4);
 assert.deepEqual(s.mesh.triangle_cells,[0,0,0,0]); assert.deepEqual(s.mesh.fields[0].values,[[310,320,330,340]]);
 assert.equal(s.mesh.fields[1].label,'Heat & flux'); assert.equal(s.mesh.fields[1].unit,'W/m²');
 assert.equal(s.mesh.fields[2].unit,'unspecified'); assert.deepEqual(fieldRange(s.mesh.fields[1]),[5,5]);
 assert.deepEqual(probe(s.mesh,1,2,'1').series[0].values,[4]);
});
test('coordinate unit is mandatory and only coordinates are converted',()=>{
 assert.throws(()=>parseVTU(fixture()),/Declare/);
 const s=parseVTU(fixture(),{lengthUnit:'mm'});assert.equal(s.mesh.positions_m[1][0],.001);
 assert.equal(s.mesh.fields[0].values[0][0],310);
});
test('joined tetrahedra remove only their common face and retain original cell indexes',()=>{
 const points=[[0,0,0],[1,0,0],[0,1,0],[0,0,1],[0,0,-1]], cells=[[0,1,2,3],[0,2,1,4]];
 const s=parseVTU(fixture({points,cells,field:'1 2 3 4 5'}),{lengthUnit:'m'});
 assert.equal(s.mesh.triangles.length,6);assert.deepEqual(s.mesh.triangle_cells,[0,0,0,1,1,1]);
 assert.deepEqual(s.mesh.fields[2].values,[[7,8]]);
});
test('convex hexahedron and planar quad triangulate with source-cell mapping',()=>{
 const p=[[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]];
 assert.equal(exterior(p,[[0,1,2,3,4,5,6,7]],[12]).triangles.length,12);
 assert.deepEqual(exterior(p,[[0,1,2,3]],[9]).triangle_cells,[0,0]);
 const q=structuredClone(p);q[3][2]=.2;assert.throws(()=>exterior(q,[[0,1,2,3]],[9]),/Nonplanar/);
 assert.throws(()=>exterior(p,[[0,2,1,3]],[9]),/Nonconvex/);
});
// Midside points of VTK's quadratic cells, on the edges in VTK's order (docs.vtk.org, VTK cell types).
const middle=(points,edges)=>edges.map(([a,b])=>points[a].map((x,k)=>(x+points[b][k])/2));
const TET=[[0,0,0],[1,0,0],[0,1,0],[0,0,1]], TET_EDGES=[[0,1],[1,2],[2,0],[0,3],[1,3],[2,3]];
const BRICK=[[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]];
const BRICK_EDGES=[[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
test('quadratic tetrahedra and hexahedra are drawn by their corners and keep every point value',()=>{
 for (const [type,corners,edges,linear,faces] of [[24,TET,TET_EDGES,10,4],[25,BRICK,BRICK_EDGES,12,12]]) {
  const points=[...corners,...middle(corners,edges)], ids=points.map((_,i)=>i);
  const field=points.map((_,i)=>300+i).join(' ');
  const s=parseVTU(fixture({type,points,cells:[ids],field}),{lengthUnit:'m'});
  assert.deepEqual(s.mesh.source_types,[linear]);
  assert.deepEqual(s.mesh.source_cells,[ids.slice(0,corners.length)]);
  assert.equal(s.mesh.triangles.length,faces);
  assert.equal(s.mesh.positions_m.length,points.length);
  assert.deepEqual(s.mesh.fields[0].values,[points.map((_,i)=>300+i)]);
  assert.deepEqual(probe(s.mesh,0,points.length-1).series[0].values,[300+points.length-1]);
  assert.ok(s.source.notes.some(n=>n.startsWith('Quadratic tetrahedra and hexahedra are drawn by their corner points')));
 }
 const points=[...TET,...middle(TET,TET_EDGES)], ids=points.map((_,i)=>i), field=points.map(()=>1).join(' ');
 for (const [name,cells] of [['nine points',[ids.slice(0,9)]],['repeated midside',[[...ids.slice(0,9),4]]]])
  assert.throws(()=>parseVTU(fixture({type:24,points,cells,field}),{lengthUnit:'m'}),/Cell 0/,name);
 const outside=fixture({type:24,points,cells:[ids],field}).replace('>0 1 2 3 4 5 6 7 8 9<','>0 1 2 3 4 5 6 7 8 99<');
 assert.throws(()=>parseVTU(outside,{lengthUnit:'m'}),/invalid or repeated point index/);
 assert.equal(parseVTU(fixture(),{lengthUnit:'m'}).source.notes.length,4);
});
const withCellArrays=(arrays,x=fixture())=>x.replace('</CellData>',`${arrays}</CellData>`);
const stress='<DataArray type="Float64" Name="stress" NumberOfComponents="6" format="ascii" Unit="Pa">1 -2 3.5 4e1 5 6</DataArray>';
test('a six-component field is a symmetric tensor shown as six scalar fields with its values',()=>{
 const s=parseVTU(withCellArrays(stress),{lengthUnit:'m'});
 assert.deepEqual(s.mesh.fields.slice(3).map(f=>[f.label,f.unit,f.association,f.components,f.values]),
  [['stress XX','Pa','cell',1,[[1]]],['stress YY','Pa','cell',1,[[-2]]],['stress ZZ','Pa','cell',1,[[3.5]]],
   ['stress XY','Pa','cell',1,[[40]]],['stress YZ','Pa','cell',1,[[5]]],['stress XZ','Pa','cell',1,[[6]]]]);
 assert.ok(s.source.notes.some(n=>n.includes('symmetric tensor in VTK component order XX, YY, ZZ, XY, YZ, XZ')));
 // The fixture has three fields: eighteen more with the tensor's six fill the budget of 24, nineteen pass it.
 const scalars=n=>Array.from({length:n},(_,i)=>`<DataArray type="Float64" Name="s${i}" format="ascii">${i}</DataArray>`).join('');
 assert.equal(parseVTU(withCellArrays(scalars(15)+stress),{lengthUnit:'m'}).mesh.fields.length,24);
 assert.throws(()=>parseVTU(withCellArrays(scalars(16)+stress),{lengthUnit:'m'}),/field-count budget/);
 for (const [name,array] of [['nine components',stress.replace('"6"','"9"').replace('6<','6 7 8 9<')],
  ['two components',stress.replace('"6"','"2"').replace(' 3.5 4e1 5 6<','<')],['unnamed tensor',stress.replace(' Name="stress"','')],
  ['short tensor',stress.replace(' 6<','<')]])
  assert.throws(()=>parseVTU(withCellArrays(array),{lengthUnit:'m'}),undefined,name);
});
test('explicit sequence clocks retain real frame values without interpolation',()=>{
 const a=imported(),b=imported();b.mesh.fields[0].values[0][0]=400;
 const s=joinFrames([a,b],[0,.3]);assert.deepEqual(probe(s.mesh,0,0).series[0].values,[310,400]);
 assert.equal(frameAt(s.mesh.time_s,.299),0);assert.equal(frameAt(s.mesh.time_s,.3),1);
 assert.equal(frameAt(s.mesh.time_s,-1),0);assert.equal(frameAt(s.mesh.time_s,10),1);
 assert.deepEqual(fieldRange(s.mesh.fields[0]),[310,400]);assert.deepEqual(a.mesh.time_s,[0]);
 assert.throws(()=>joinFrames([a,b],[0,0]),/strictly increasing/);
 b.mesh.positions_m[1][0]=2;assert.throws(()=>joinFrames([a,b],[0,1]),/changed geometry/);
});
test('explicit source units and association gate deformation',()=>{
 const s=imported();s.mesh.displacement_field=1;assert.throws(()=>validateMeshSnapshot(s),/metres/);
 s.mesh.fields[1].unit='m';assert.equal(validateMeshSnapshot(s).mesh.displacement_field,1);
});
for (const [name, change] of [
 ['nonfinite',x=>x.replace('310 320','NaN 320')],['truncated array',x=>x.replace('310 320','310')],
 ['binary',x=>x.replace('format="ascii"','format="binary"')],['unknown entity',x=>x.replace('&amp;','&remote;')],
 ['DTD',x=>'<!DOCTYPE VTKFile [<!ENTITY remote SYSTEM "file:///etc/passwd">]>'+x],
 ['duplicate attributes',x=>x.replace('Unit="K"','Unit="K" Unit="Pa"')],['bad XML',x=>x.replace('</Cells>','</PointData>')],
 ['huge count',x=>x.replace('NumberOfPoints="4"','NumberOfPoints="900000"')],
 ['unknown cell type',x=>x.replace('format="ascii">10<','format="ascii">42<')],
 ['bad connectivity',x=>x.replace('>0 1 2 3<','>0 1 2 999<')],
 ['unsafe integer',x=>x.replace('format="ascii">7<','format="ascii">9007199254740993<')]
])test(`VTU rejects ${name} atomically`,()=>assert.throws(()=>parseVTU(change(fixture()),{lengthUnit:'m'})));
test('invalid mesh fields, indexes and recorded topology refuse rather than repair',()=>{
 for(const mutate of [s=>s.mesh.triangles[0][0]=99,s=>s.mesh.fields[0].values[0].pop(),
   s=>s.mesh.time_s.push(1),s=>s.mesh.triangles.push(s.mesh.triangles[0]),s=>s.mesh.cell_count=0]){
   const s=imported();mutate(s);assert.throws(()=>validateMeshSnapshot(s));
 }
});
test('converter runs as shipped, preserves native values and never overwrites outputs',async()=>{
 const dir=await mkdtemp(join(tmpdir(),'observatory-vtu-test-'));
 try {
  const input=join(dir,'field.vtu'),output=join(dir,'result.json');await writeFile(input,fixture());
  const command=new URL('../tools/vtu-to-observatory.mjs',import.meta.url);
  const result=spawnSync(process.execPath,[command.pathname,'--units','m','--output',output,input],{encoding:'utf8'});
  assert.equal(result.status,0,result.stderr);assert.deepEqual(JSON.parse(await readFile(output,'utf8')).mesh,imported().mesh);
  assert.notEqual(spawnSync(process.execPath,[command.pathname,'--units','m','--output',output,input]).status,0);
 }finally{await rm(dir,{recursive:true,force:true});}
});
