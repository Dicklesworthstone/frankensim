// Cross-sections are display geometry. Original cells, points and field samples
// remain the authority for probes and exports; no simulation state is created.
import {boundsOf,fieldValue,MESH_LIMITS,fail} from './mesh-data.mjs';
import {exterior} from './import-vtu.mjs';

const edges={
  10:[[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]],
  12:[[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]],
};
export function canSection(mesh) {
  return !!(mesh?.source_cells?.length && mesh.source_types?.length===mesh.source_cells.length
    && mesh.source_types.every(type=>type===10||type===12));
}

// Validate source volume geometry once. Snapshot JSON checks connectivity but
// not convexity; the existing VTK reader owns that geometric admission rule.
export function createSectioner(mesh) {
  if(!canSection(mesh))fail('Cross-sections require original tetrahedral or hexahedral volume cells.');
  exterior(mesh.positions_m,mesh.source_cells,mesh.source_types);
  const bounds=boundsOf(mesh.positions_m);
  return (axis,position)=>{
    if(!Number.isInteger(axis)||axis<0||axis>2||!Number.isFinite(position)
      ||position<bounds.min[axis]||position>bounds.max[axis])fail('Section plane must lie within the reference mesh bounds.');
    const positions_m=[],samples=[],triangles=[],triangle_cells=[],vertices=new Map(),faces=new Map();
    const u=(axis+1)%3,v=(axis+2)%3;
    const vertex=sample=>{
      const {a,b,t}=sample,key=a===b?`p${a}`:`e${a}:${b}`;
      if(vertices.has(key))return vertices.get(key);
      if(samples.length>=MESH_LIMITS.triangles)fail('Cross-section exceeds the 100,000-vertex display budget.');
      const p=mesh.positions_m[a].map((x,k)=>x+(mesh.positions_m[b][k]-x)*t);
      p[axis]=position;
      const index=samples.length;positions_m.push(p);samples.push(sample);vertices.set(key,index);return index;
    };
    mesh.source_cells.forEach((cell,cellIndex)=>{
      const coordinates=cell.map(i=>mesh.positions_m[i][axis]);
      const lo=Math.min(...coordinates),hi=Math.max(...coordinates);
      if(position<lo||position>hi||lo===hi)return;
      const hits=new Set();
      for(const [i,j] of edges[mesh.source_types[cellIndex]]) {
        let a=cell[i],b=cell[j];if(a>b)[a,b]=[b,a];
        const x=mesh.positions_m[a][axis],y=mesh.positions_m[b][axis];
        if(x===position)hits.add(vertex({a,b:a,t:0}));
        if(y===position)hits.add(vertex({a:b,b,t:0}));
        if((x<position&&y>position)||(x>position&&y<position))
          hits.add(vertex({a,b,t:(position-x)/(y-x)}));
      }
      if(hits.size<3)return;
      const polygon=[...hits];
      // Only coincident source faces share ownership. A disconnected body's
      // exterior face stays visible even when it is not a global mesh bound.
      const faceKey=position===lo||position===hi?[...hits].sort((a,b)=>a-b).join(','):null;
      const previous=faces.get(faceKey);
      if(previous){
        if(position===lo&&!previous.positive){
          for(let i=previous.first;i<previous.end;i++)triangle_cells[i]=cellIndex;
          previous.positive=true;
        }
        return;
      }
      // Work in this polygon's local coordinates: a far-away part must not
      // round a small, valid cross-section's angles or area down to zero.
      const anchor=positions_m[polygon[0]];
      const scale=Math.max(...polygon.flatMap(i=>[Math.abs(positions_m[i][u]-anchor[u]),Math.abs(positions_m[i][v]-anchor[v])]));
      if(!(scale>0))return;
      const center=polygon.reduce((c,i)=>[c[0]+(positions_m[i][u]-anchor[u])/scale/polygon.length,
        c[1]+(positions_m[i][v]-anchor[v])/scale/polygon.length],[0,0]);
      const relative=i=>[(positions_m[i][u]-anchor[u])/scale-center[0],
        (positions_m[i][v]-anchor[v])/scale-center[1]];
      polygon.sort((a,b)=>{const p=relative(a),q=relative(b);return Math.atan2(p[1],p[0])-Math.atan2(q[1],q[0])||a-b;});
      const first=triangles.length;
      for(let i=1;i+1<polygon.length;i++) {
        const a=positions_m[polygon[0]],b=positions_m[polygon[i]],c=positions_m[polygon[i+1]];
        const area=(b[u]-a[u])/scale*((c[v]-a[v])/scale)
          -(b[v]-a[v])/scale*((c[u]-a[u])/scale);
        if(area===0)continue;
        if(triangles.length>=MESH_LIMITS.triangles)fail('Cross-section exceeds the 100,000-triangle display budget.');
        triangles.push([polygon[0],polygon[i],polygon[i+1]]);triangle_cells.push(cellIndex);
      }
      if(faceKey!==null)faces.set(faceKey,{first,end:triangles.length,positive:position===lo});
    });
    return {positions_m,samples,triangles,triangle_cells,axis,position};
  };
}

// Interpolate components first: opposing vector samples cancel before taking
// magnitude. Triangular color interpolation is still only a display approximation.
export function sectionValue(field,frame,{a,b,t},component='magnitude') {
  if(a===b)return fieldValue(field,frame,a,component);
  const row=field.values[frame],n=field.components;
  const value=k=>row[a*n+k]+(row[b*n+k]-row[a*n+k])*t;
  return n===1?value(0):component==='magnitude'?Math.hypot(value(0),value(1),value(2)):value(Number(component));
}

// Choose a real source point by its contribution to the clicked display point.
// Never treat a generated cut vertex as an index into the original field arrays.
export function sectionSourcePoint(section,triangle,weights) {
  const contribution=new Map();
  section.triangles[triangle].forEach((index,k)=>{
    const {a,b,t}=section.samples[index],w=Math.max(0,weights[k]);
    contribution.set(a,(contribution.get(a)||0)+w*(1-t));
    contribution.set(b,(contribution.get(b)||0)+w*t);
  });
  return [...contribution].sort((a,b)=>b[1]-a[1]||a[0]-b[0])[0][0];
}
