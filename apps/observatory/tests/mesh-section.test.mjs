import {test} from 'node:test';
import assert from 'node:assert/strict';
import {MESH_SCHEMA,boundsOf,validateMeshSnapshot,probe} from '../mesh-data.mjs';
import {exterior,parseVTU} from '../import-vtu.mjs';
import {canSection,createSectioner,sectionValue,sectionSourcePoint} from '../mesh-section.mjs';
import {MeshView,pickTriangle} from '../mesh-view.mjs';

const near=(actual,expected,tolerance=1e-12)=>assert.ok(Math.abs(actual-expected)<=tolerance,`${actual} != ${expected}`);
const cube=(x0=0,x1=1,y0=0,y1=1,z0=0,z1=1)=>[
  [x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],
  [x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1],
];
function meshFor(points,cells,types,fields=[],time_s=[0]) {
  return validateMeshSnapshot({schema:MESH_SCHEMA,title:'Section fixture',
    source:{model:'Analytic geometry',material:'Synthetic fields',notes:['No simulation result.']},
    mesh:{positions_m:points,...exterior(points,cells,types),source_cells:cells,source_types:types,
      cell_count:cells.length,time_s,fields}}).mesh;
}
function adjacentHexes(fields=[],time_s=[0]) {
  const points=[];
  for(const z of [0,1])for(const y of [0,1])for(const x of [0,1,2])points.push([x,y,z]);
  return meshFor(points,[[0,1,4,3,6,7,10,9],[1,2,5,4,7,8,11,10]],[12,12],fields,time_s);
}
function signedArea(section,triangle) {
  const [a,b,c]=triangle.map(i=>section.positions_m[i]),u=(section.axis+1)%3,v=(section.axis+2)%3;
  return ((b[u]-a[u])*(c[v]-a[v])-(b[v]-a[v])*(c[u]-a[u]))/2;
}
function viewFor(mesh,options={}) {
  const view=Object.create(MeshView.prototype);
  Object.assign(view,{options:{mesh,frame:0,fieldIndex:0,...options},bounds:boundsOf(mesh.positions_m),
    ranges:new WeakMap(),gl:null,yaw:0,pitch:0,zoom:1,pan:[0,0],
    canvas:{clientWidth:400,clientHeight:400,getBoundingClientRect:()=>({left:0,top:0,width:400,height:400})}});
  view.upload();return view;
}

test('an admitted tetrahedron cuts at the analytic plane without changing source topology',()=>{
  const snapshot=parseVTU(`<VTKFile type="UnstructuredGrid"><UnstructuredGrid><Piece NumberOfPoints="4" NumberOfCells="1">
    <Points><DataArray type="Float64" NumberOfComponents="3" format="ascii">0 0 0 2 0 0 0 3 0 0 0 4</DataArray></Points>
    <Cells><DataArray type="Int32" Name="connectivity" format="ascii">0 1 2 3</DataArray>
    <DataArray type="Int32" Name="offsets" format="ascii">4</DataArray>
    <DataArray type="UInt8" Name="types" format="ascii">10</DataArray></Cells>
    </Piece></UnstructuredGrid></VTKFile>`,{lengthUnit:'m'});
  const before=structuredClone(snapshot.mesh),section=createSectioner(snapshot.mesh)(2,1);
  assert.deepEqual([...section.positions_m].sort((a,b)=>a[0]-b[0]||a[1]-b[1]),[[0,0,1],[0,2.25,1],[1.5,0,1]]);
  assert.equal(section.triangles.length,1);assert.deepEqual(section.triangle_cells,[0]);
  near(signedArea(section,section.triangles[0]),1.6875);
  assert.deepEqual(snapshot.mesh,before);
});

test('a shared hexahedral face belongs only to the positive-side cell, including reversed declaration order',()=>{
  const original=adjacentHexes();
  for(const reverse of [false,true]) {
    const mesh=meshFor(original.positions_m,reverse?[...original.source_cells].reverse():original.source_cells,[12,12]);
    const cut=createSectioner(mesh),section=cut(0,1),right=reverse?0:1,left=reverse?1:0;
    assert.equal(section.triangles.length,2);assert.deepEqual(section.triangle_cells,[right,right]);
    near(section.triangles.reduce((sum,t)=>sum+signedArea(section,t),0),1);
    assert.deepEqual(cut(0,0).triangle_cells,[left,left]);
    assert.deepEqual(cut(0,2).triangle_cells,[right,right]);
  }
});

test('a disconnected body retains its exposed maximum face inside the global bounds',()=>{
  const points=[...cube(),...cube(0,2,3,4)],cells=[[0,1,2,3,4,5,6,7],[8,9,10,11,12,13,14,15]];
  const section=createSectioner(meshFor(points,cells,[12,12]))(0,1);
  assert.deepEqual(section.triangle_cells,[0,0,1,1]);
  near(section.triangles.reduce((sum,t)=>sum+signedArea(section,t),0),2);
});

test('polygon ordering preserves a small cell beside a far-away body without overlapping triangles',()=>{
  const points=[...cube(),...cube(0,1,1e20,1e20+1e6,1e20,1e20+1e6)];
  const cells=[[0,1,2,3,4,5,6,7],[8,9,10,11,12,13,14,15]];
  const section=createSectioner(meshFor(points,cells,[12,12]))(0,.5);
  const small=section.triangles.filter((_,i)=>section.triangle_cells[i]===0);
  assert.equal(small.length,2);
  for(const triangle of small)near(signedArea(section,triangle),.5);
  // The two probes lie in different halves of the unit square.
  const plane=section.positions_m.map(p=>[p[1],p[2],0]);
  assert.notEqual(pickTriangle(plane,small,.9,.1),null);
  assert.notEqual(pickTriangle(plane,small,.1,.9),null);
});

test('linear point scalars are reproduced at section vertices for each recorded frame',()=>{
  const points=[[0,0,0],[2,0,0],[0,3,0],[0,0,4]],linear=([x,y,z])=>100+2*x-3*y+5*z;
  const field={label:'Temperature',unit:'K',association:'point',components:1,
    values:[points.map(linear),points.map(p=>linear(p)+17)]};
  const mesh=meshFor(points,[[0,1,2,3]],[10],[field],[0,.5]),section=createSectioner(mesh)(2,1);
  section.positions_m.forEach((point,i)=>{
    for(const frame of [0,1])near(sectionValue(mesh.fields[0],frame,section.samples[i]),linear(point)+17*frame);
    assert.ok(section.samples[i].t>=0&&section.samples[i].t<=1);
  });
});

test('opposing vector components cancel before magnitude and use a zero-based section color range',()=>{
  const points=cube(),field={label:'Velocity',unit:'m/s',association:'point',components:3,
    values:[points.flatMap(([, ,z])=>[3*(1-2*z),4*(1-2*z),0])]};
  const mesh=meshFor(points,[[0,1,2,3,4,5,6,7]],[12],[field]);
  const view=viewFor(mesh,{section:{axis:2,position:.5}});
  for(const sample of view.geometry.samples) {
    assert.equal(sectionValue(field,0,sample),0);
    for(const component of ['0','1','2'])assert.equal(sectionValue(field,0,sample,component),0);
  }
  assert.deepEqual(view.range(),[0,5]);
  for(let i=3;i<view.vertices.length;i+=8)assert.equal(view.vertices[i],0);
});

test('section picking and cell colors preserve original point/cell identities and recorded probe values',()=>{
  const raw=adjacentHexes(),linear=([x,y,z])=>100+2*x-3*y+5*z;
  const fields=[{label:'Temperature',unit:'K',association:'point',components:1,
    values:[raw.positions_m.map(linear),raw.positions_m.map(p=>linear(p)+17)]},
    {label:'Material signal',unit:'1',association:'cell',components:1,values:[[13,97],[19,101]]}];
  const mesh=adjacentHexes(fields,[0,.5]),before=structuredClone(mesh);
  const view=viewFor(mesh,{section:{axis:2,position:.25}});let picked;
  view.onPick=hit=>{picked=hit;};
  view.pick({clientX:344,clientY:264}); // Reference point (1.9, .1, .25).
  assert.equal(picked.cell,1);assert.equal(picked.point,2);
  assert.equal(sectionSourcePoint(view.geometry,picked.triangle,picked.weights),2);
  assert.deepEqual(probe(mesh,0,picked.point).series[0].values,[104,121]);
  assert.deepEqual(probe(mesh,1,picked.cell).series[0].values,[97,101]);

  view.options={...view.options,fieldIndex:1,frame:1};view.upload();
  for(let triangle=0;triangle<view.geometry.triangles.length;triangle++) {
    const cell=view.geometry.triangle_cells[triangle],expected=Math.fround((fields[1].values[1][cell]-13)/(101-13));
    for(let corner=0;corner<3;corner++)assert.equal(view.vertices[(triangle*3+corner)*8+3],expected);
  }
  view.options={...view.options,fieldIndex:0,section:{axis:2,position:.75}};view.upload();
  view.pick({clientX:344,clientY:264});
  assert.equal(picked.point,8);assert.equal(picked.cell,1);
  assert.deepEqual(mesh,before);
});

test('vertex and edge tangencies produce no triangles while a face cut stays visible',()=>{
  const vertex=meshFor([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],[[0,1,2,3]],[10]);
  assert.equal(createSectioner(vertex)(0,1).triangles.length,0);
  assert.equal(createSectioner(vertex)(0,0).triangles.length,1);
  const edge=meshFor([[0,0,0],[0,1,0],[1,0,0],[1,0,1]],[[0,1,2,3]],[10]);
  assert.equal(createSectioner(edge)(0,0).triangles.length,0);
});

test('section admission validates source JSON volume geometry rather than trusting its triangulated shell',()=>{
  const mesh=meshFor(cube(),[[0,1,2,3,4,5,6,7]],[12]);
  mesh.positions_m[6][2]=1.25;
  const json=validateMeshSnapshot({schema:MESH_SCHEMA,title:'Nonplanar source',
    source:{model:'Test',material:'Test',notes:['Connectivity admission only.']},mesh});
  assert.equal(canSection(json.mesh),true);
  assert.throws(()=>createSectioner(json.mesh),/Nonplanar/);
  const surface=meshFor([[0,0,0],[1,0,0],[0,1,0]],[[0,1,2]],[5]);
  assert.equal(canSection(surface),false);
  assert.throws(()=>createSectioner(surface),/original tetrahedral or hexahedral/);
  const cut=createSectioner(adjacentHexes());
  for(const [axis,position] of [[3,.5],[.5,.5],[0,-1],[0,NaN]])assert.throws(()=>cut(axis,position),/within.*bounds/);
});
