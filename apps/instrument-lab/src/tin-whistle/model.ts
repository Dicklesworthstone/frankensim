import * as T from "three";
import {finish,turnedMetal} from "./brass.ts";

const surface=(color:number,metalness:number,roughness:number)=>
  new T.MeshStandardMaterial({color,metalness,roughness,side:T.DoubleSide});

// Millimetres. The polar interval carved out at each axial station is the
// intersection of the drill and the cylinder, separately for ID and OD.
export function tube(g:Float32Array, section:boolean, seated=false) {
  const mm=(i:number)=>1000*g[i]!;
  const geo=new T.BufferGeometry();
  const ro=mm(10),ri=mm(9);
  // The visible polish rounds only the exterior corner. The drill at
  // the bore and the engineering section keep the exact card dimensions.
  const bevel=section?0:(ro-ri)*.36,steps=section?0:8;
  const holes=6,halves=96,sides=section?112:224,signs=section?[-1]:[-1,1];
  const ends=seated?[mm(8)]:[mm(27),mm(8)];
  const step=(section?Math.PI:2*Math.PI)/sides;
  const stations=[{x:mm(27),gap:0,dx:0,dz:0,band:0}];
  let widest=0;
  for(let i=holes-1;i>=0;i--) {
    const center=mm(28+4*i),r=mm(29+4*i);
    // Return to a straight rail at least one angular step clear of
    // both the drilled bore and its polished exterior lip.
    const band=Math.ceil(Math.asin(Math.max(r/ri,(r+bevel)/ro))/step)+1;
    widest=Math.max(widest,band);
    for(let k=0;k<=halves;k++) {
      const a=Math.PI*k/halves,dx=-Math.cos(a),dz=k===halves?0:Math.sin(a);
      stations.push({x:center+r*dx,gap:r*dz,dx,dz,band});
    }
  }
  stations.push({x:mm(8),gap:0,dx:0,dz:0,band:0});

  // Only the arc facing the drills changes along the tube. Outside it,
  // every line of constant angle is straight from one hole to the next.
  const strips=Array.from({length:widest+2},(_,j)=>stations.filter(p=>!p.gap||j<=p.band));
  const columns=Array.from({length:sides+1},(_,j)=>
    strips[Math.min(section?sides-j:Math.min(j,sides-j),widest+1)]!);
  const returns=holes*signs.length;
  let vertices=returns*(halves+1)*(steps+2)+2*ends.length*(sides+1);
  let quads=returns*halves*(steps+1)+ends.length*sides;
  for(const [j,col] of columns.entries()){
    vertices+=2*col.length;
    // One triangle per axial interval on either side, on both cylinders.
    if(j)quads+=columns[j-1]!.length+col.length-2;
  }
  // The flat section meets the same rails. Only the drilled side has
  // interruptions between the two ends of each hole.
  if(section) for(const sign of [-1,1]) {
    let adjacent=false;
    for(const {gap} of stations) {
      if(gap) { if(sign>0)adjacent=false; continue; }
      vertices+=2;
      if(adjacent) quads++;
      adjacent=true;
    }
  }
  const uv=new T.Float32BufferAttribute(vertices*2,2);
  const shades=new T.Float32BufferAttribute(vertices*3,3);
  const positions=new T.Float32BufferAttribute(vertices*3,3);
  const normals=new T.Float32BufferAttribute(vertices*3,3);
  const Index=vertices<65536?T.Uint16BufferAttribute:T.Uint32BufferAttribute;
  const index=new Index(quads*6,1),indices=index.array;
  let start=0,nextIndex=0,nextVertex=0;
  function finishSurface(material:number){
    geo.addGroup(start,nextIndex-start,material);
    start=nextIndex;
  }
  let light=.53;
  function vertex(x:number,y:number,z:number,nx:number,ny:number,nz:number,v=0) {
    normals.setXYZ(nextVertex,nx,ny,nz);
    uv.setXY(nextVertex,x/(2*Math.PI*ro),v);
    shades.setXYZ(nextVertex,light,light,light);
    positions.setXYZ(nextVertex,x,y,z);
    return nextVertex++;
  }
  function triangle(a:number,b:number,c:number,reverse:boolean) {
    indices[nextIndex++]=a;
    indices[nextIndex++]=reverse?c:b;
    indices[nextIndex++]=reverse?b:c;
  }
  function quad(a:number,b:number,c:number,d:number,reverse=false) {
    triangle(a,b,c,reverse);
    triangle(c,d,a,reverse);
  }
  for(let i=holes-1,station=1;i>=0;i--) {
    const center=mm(28+4*i),r=mm(29+4*i);
    let prev:number[]=[];
    for(let k=0;k<=halves;k++) {
      const {x,gap,dx,dz}=stations[station++]!;
      const loop=[];
      for(const sign of signs){
        light=.14;
        loop.push(vertex(x,Math.sqrt(ri*ri-gap*gap),sign*gap,-dx,0,-sign*dz));
        // Parameterise the return by a quarter circle below the curved
        // skin. Differentiating y=sqrt(ro²-z²)-b(1-sin t) gives a normal
        // tangent to the drill at t=0 and to the barrel at pi/2.
        for(let j=0;j<=steps;j++){
          const t=steps?Math.PI*j/(2*steps):0,c=Math.cos(t),s=Math.sin(t);
          const radius=r+bevel*(1-c),z=sign*dz*radius,y=Math.sqrt(ro*ro-z*z);
          const nz=s*z/y-sign*dz*c,norm=Math.hypot(dx*c,s,nz);
          light=.53+.47*s;
          loop.push(vertex(center+dx*radius,y-bevel*(1-s),z,-dx*c/norm,s/norm,nz/norm));
        }
        const last=loop.length-1;
        if(k)for(let j=last-steps-1;j<last;j++)
          quad(prev[j]!,prev[j+1]!,loop[j+1]!,loop[j]!,sign<0);
      }
      prev=loop;
    }
  }
  finishSurface(0); // Drilled returns
  const shoulder=mm(27)+mm(13);
  for(const radius of [ri,ro]) {
    // Baked occlusion inside the dark tube. The lip keeps its metal finish.
    light=radius===ri?.052:1;
    const sign=radius===ri?-1:1;
    const trim=radius===ro?bevel:0;
    let previous=0;
    for(const [j,col] of columns.entries()) {
      const first=nextVertex;
      const base=(section?Math.PI:0)+step*j;
      for(const [k,{x,gap,dx,dz,band}] of col.entries()) {
        let angle=base;
        if(gap){
          const weight=section||j>sides/2?(sides-j)/band-1:1-j/band;
          angle+=weight*Math.asin((gap+trim*dz)/radius);
        }
        const y=Math.cos(angle), z=Math.sin(angle);
        // The head mesh owns the socket wall. In the assembly the
        // tube's outside starts at the shoulder, its inside at the
        // insertion stop. Keep the full length on the section faces.
        const axial=seated&&sign>0&&k===0?shoulder:x+trim*dx;
        vertex(axial,radius*y,radius*z,0,sign*y,sign*z,angle/(2*Math.PI));
      }
      if(j){
        const left=columns[j-1]!;
        const rows=left.length>col.length?left:col;
        let a=previous,b=first;
        // The shorter column is a subset of the longer one. Advance
        // only where the station exists, fanning into the opposite rail.
        for(let k=1;k<rows.length;k++){
          const c=col[b-first+1]===rows[k]?b+1:b;
          const d=left[a-previous+1]===rows[k]?a+1:a;
          if(c!==b)triangle(a,b,c,sign<0);
          if(d!==a)triangle(c,d,a,sign<0);
          a=d;b=c;
        }
      }
      previous=first;
    }
    finishSurface(sign>0?1:2);
  }
  // The other side of the buried end ring is the head's stop face.
  for(const x of ends) for(let j=0;j<=sides;j++) {
    const a=(section?Math.PI:2*Math.PI)*j/sides;
    const y=Math.cos(a), z=(section?-1:1)*Math.sin(a);
    const v=vertex(x,ri*y,ri*z,x===mm(8)?1:-1,0,0);
    vertex(x,ro*y,ro*z,x===mm(8)?1:-1,0,0);
    if(j) quad(v-2,v-1,v+1,v,section===(x===mm(8)));
  }
  if(section) for(const sign of [-1,1]) {
    let prev=-1;
    for(const {x,gap} of stations) {
      if(gap) { if(sign>0)prev=-1; continue; }
      const v=vertex(x,sign*ri,0,0,0,1);
      vertex(x,sign*ro,0,0,0,1);
      if(prev!==-1) quad(prev,prev+1,v+1,v,sign>0);
      prev=v;
    }
  }
  finishSurface(0);
  if(nextVertex!==vertices || nextIndex!==indices.length) throw new Error("Tube mesh size mismatch");
  geo.setAttribute("uv",uv);
  geo.setAttribute("color",shades);
  geo.setAttribute("position",positions);
  geo.setAttribute("normal",normals);
  geo.setIndex(index);
  return geo;
}

function strip(count:number) {
  const geo=new T.BufferGeometry(), indices=[];
  for(let i=2;i<count*2;i+=2) indices.push(i-2,i,i-1,i-1,i,i+1);
  geo.setIndex(indices);
  const attr=()=>new T.BufferAttribute(new Float32Array(count*6),3).setUsage(T.DynamicDrawUsage);
  const pos=attr(),rgb=attr();
  geo.setAttribute("position",pos);
  geo.setAttribute("color",rgb);
  const mesh=new T.Mesh(geo,new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide}));
  mesh.frustumCulled=false;
  return {mesh,pos,rgb};
}

// Longitudinal cut through a Bickley sheet. The model resolves 25
// centreline stations and assumes the same profile across the slot.
// The front face spans -b..b, the two returns run to the far wall.
export function jetSheet(g:Float32Array){
  const depth=500*g[20]!,height=450*g[17]!,span=1000*g[19]!;
  const exit=1000*(g[25]!-g[26]!);
  const bands=11,indices:number[]=[];
  const geometry=new T.BufferGeometry();
  const position=new T.BufferAttribute(new Float32Array(25*bands*3),3).setUsage(T.DynamicDrawUsage);
  const color=new T.BufferAttribute(new Float32Array(position.array.length),3);
  for(let i=0;i<25;i++)for(let j=0;j<bands;j++){
    const k=i*bands+j;
    if(i&&j)indices.push(k-bands-1,k-1,k,k-bands-1,k,k-bands);
    const u=Math.min(1,Math.abs(j-5)/4);
    const speed=(j===0||j===10?.6:1)/Math.cosh(u)**2;
    color.setXYZ(k,.025+.07*speed,.08+.68*speed,.17+.49*speed);
  }
  geometry.setIndex(indices);geometry.setAttribute("position",position);geometry.setAttribute("color",color);
  const mesh=new T.Mesh(geometry,new T.MeshBasicMaterial({side:T.DoubleSide,
    vertexColors:true,transparent:true,opacity:.54,depthWrite:false}));
  mesh.frustumCulled=false;
  function update(row:Float32Array,scale:number){
    for(let i=0;i<25;i++){
      const t=i/24,centre=exit+1000*row[127+i]!/scale;
      const radius=height*(1-t)+t*1000*row[165]!/scale;
      for(let j=0;j<bands;j++){
        const offset=Math.max(-1,Math.min(1,(j-5)/4));
        position.setXYZ(i*bands+j,span*(t-.5),centre+offset*radius,j===0||j===10?-depth:0);
      }
    }
    position.needsUpdate=true;
    geometry.computeBoundingSphere();
  }
  return {mesh,update};
}

export type History=(age:number)=>Float32Array|undefined;

// A space-time surface above the section. x is physical distance from
// the window. The depth axis recedes 4 ms into the past. Elevation and
// colour both encode signed pressure, never displacement of the metal.
export function pressureRelief(length:number){
  const stations=111,intervals=24;
  const surface=new T.BufferGeometry(),indices:number[]=[];
  const attribute=()=>new T.BufferAttribute(new Float32Array(stations*(intervals+1)*3),3)
    .setUsage(T.DynamicDrawUsage);
  const position=attribute(),color=attribute();
  surface.setAttribute("position",position);surface.setAttribute("color",color);
  for(let t=1;t<=intervals;t++)for(let i=1;i<stations;i++){
    const k=t*stations+i;
    indices.push(k-stations-1,k-stations,k,k-stations-1,k,k-1);
  }
  surface.setIndex(indices);
  const mesh=new T.Mesh(surface,new T.MeshStandardMaterial({
    vertexColors:true,roughness:.69,metalness:.16,side:T.DoubleSide,
  }));
  mesh.visible=false;mesh.frustumCulled=false;
  function update(history?:History){
    mesh.visible=false;
    if(!history)return;
    // Never fill the start of the piece or a missing page with zeros.
    const rows=[];
    for(let t=0;t<=intervals;t++){
      const row=history(t);
      if(!row)return;
      rows.push(row);
    }
    for(const [t,row] of rows.entries()){
      for(let i=0;i<stations;i++){
        const k=t*stations+i,p=row[16+i]!/1000;
        const hot=Math.sqrt(Math.max(0,p)),cool=Math.sqrt(Math.max(0,-p));
        const rim=t%6===0?.12:0;
        position.setXYZ(k,length*i/110,.147+.275*t/intervals+.052*Math.max(-1,Math.min(1,p)),-.34*t/intervals);
        color.setXYZ(k,.018+1.4*hot+rim,.068+.53*hot+.48*cool+rim,.09+.07*hot+1.12*cool+rim);
      }
    }
    position.needsUpdate=true;color.needsUpdate=true;
    let normal=surface.getAttribute("normal");
    if(!normal||normal.count!==position.count){
      normal=new T.BufferAttribute(new Float32Array(position.count*3),3);
      surface.setAttribute("normal",normal);
    }
    const normals=normal.array as Float32Array;
    normals.fill(0);
    indexedNormals(position.array as Float32Array,surface.index!.array as Uint16Array,normals);
    normal.needsUpdate=true;
    surface.computeBoundingSphere();mesh.visible=true;
  }
  return {mesh,update};
}

export type View="whistle"|"column"|"edge"|"holes"|"radiation";

// The outside is polished, while the cut left by the mill inside the
// pocket scatters light. Index a linear material lookup using the facing
// and depth at the surface. This keeps the lip sharp even in 14K and keeps
// mirror reflections off the internal planes at grazing incidence.
function headFinish(){
  const data=new Uint8Array(256*4);
  for(let i=0;i<256;i++){
    const polish=i/255;
    data[i*4]=Math.round(255*(.12+.88*polish));
    data[i*4+1]=Math.round(255*(.84-.64*polish));
    data[i*4+2]=data[i*4+3]=255;
  }
  const lookup=new T.DataTexture(data,256,1);
  lookup.minFilter=lookup.magFilter=T.LinearFilter;
  lookup.needsUpdate=true;
  return lookup;
}

// Three r186 computeVertexNormals for packed XYZ and a zeroed normal buffer.
// Round into Float32 after each face, then normalize by reciprocal multiplication.
function indexedNormals(p:Float32Array,index:Uint32Array|Uint16Array,n:Float32Array){
  for(let i=0;i<index.length;i+=3){
    const a=3*index[i]!,b=3*index[i+1]!,c=3*index[i+2]!;
    const bx=p[b]!,by=p[b+1]!,bz=p[b+2]!;
    const cbx=p[c]!-bx,cby=p[c+1]!-by,cbz=p[c+2]!-bz;
    const abx=p[a]!-bx,aby=p[a+1]!-by,abz=p[a+2]!-bz;
    const x=cby*abz-cbz*aby,y=cbz*abx-cbx*abz,z=cbx*aby-cby*abx;
    // Read all three first in case a degenerate face repeats an index.
    const ax=n[a]!+x,ay=n[a+1]!+y,az=n[a+2]!+z;
    const nx=n[b]!+x,ny=n[b+1]!+y,nz=n[b+2]!+z;
    const cx=n[c]!+x,cy=n[c+1]!+y,cz=n[c+2]!+z;
    n[a]=ax;n[a+1]=ay;n[a+2]=az;
    n[b]=nx;n[b+1]=ny;n[b+2]=nz;
    n[c]=cx;n[c+1]=cy;n[c+2]=cz;
  }
  for(let i=0;i<n.length;i+=3){
    const x=n[i]!,y=n[i+1]!,z=n[i+2]!;
    const inv=1/(Math.sqrt(x*x+y*y+z*z)||1);
    n[i]=x*inv;n[i+1]=y*inv;n[i+2]=z*inv;
  }
}

export function model(g:Float32Array,heads:ArrayBuffer,engraved=false) {
  const mm=(i:number)=>1000*g[i]!;
  const brass=engraved?surface(0xebac4d,.955,.185):surface(0xe8af51,.96,.22);
  brass.vertexColors=true;
  const barrel=engraved?turnedMetal():brass;
  if(engraved)barrel.color.copy(brass.color);
  const lining=brass.clone();
  lining.roughness=.79;
  const finishMap=engraved?headFinish():null;
  const polymer=new T.MeshPhysicalMaterial({side:T.DoubleSide,color:engraved?0x055141:0x07503e,
    metalness:engraved?.09:.05,roughness:engraved?1:.29,clearcoat:engraved?.42:0,clearcoatRoughness:.13,
    roughnessMap:finishMap,clearcoatMap:finishMap,aoMap:finishMap});
  polymer.vertexColors=true;
  const shell=new T.Group(), section=new T.Group();
  let offset=0;
  let mouthpiece:T.Mesh|undefined;
  for(const group of [shell,section]) {
    const [v,n]=new Uint32Array(heads,offset,2);
    if(!v || !n || v%3 || n%3) throw Error("Invalid head mesh");
    const head=new T.BufferGeometry();
    const points=new Float32Array(heads,offset+8,v),indices=new Uint32Array(heads,offset+8+4*v,n);
    const position=new T.BufferAttribute(points,3);
    head.setAttribute("position",position);
    head.setIndex(new T.BufferAttribute(indices,1));
    offset+=8+4*(v+n);
    const normals=new Float32Array(v),normal=new T.BufferAttribute(normals,3);
    head.setAttribute("normal",normal);
    indexedNormals(points,indices,normals);
    normal.needsUpdate=true;
    const shade=new T.BufferAttribute(new Float32Array(v),3);
    const polish=new T.BufferAttribute(new Float32Array(2*v/3),2);
    const half=mm(19)/2,lipX=-Math.sin(g[23]!),lipY=Math.cos(g[23]!),slope=-lipX/lipY;
    // Slope of the upstream pocket floor in the Clare head-solid.
    const rise=1.05625,run=1/Math.hypot(1,rise);
    // A flat section has one lighting normal. Averaging it with the
    // sloping labium on a shared vertex produces alternating glints
    // at each grid crossing. Only snap normals on the section itself.
    for(let i=0;i<position.count;i++) {
      const y=position.getY(i),z=position.getZ(i);
      if(group===section&&Math.abs(z)<.001&&normal.getZ(i)>.95){
        normal.setXYZ(i,0,0,1);
        polish.setXY(i,.61,.5);
        shade.setXYZ(i,1.4,1.4,1.4);
        continue;
      }
      // Preserve planar reflections near seams. A few microns of
      // displacement at the ends of narrow triangles otherwise move
      // the reflected strip lights across the pocket as the camera turns.
      const x=position.getX(i),nx=normal.getX(i),ny=normal.getY(i);
      if(x>=half-.03&&x<=half+mm(22)&&Math.abs(y-mm(25)-(x-half)*slope)<.025&&
          nx*lipX+ny*lipY>.97)normal.setXYZ(i,lipX,lipY,0);
      else if(x>=-mm(24)-.03&&x<=-half+.03&&Math.abs(y+mm(9)+(x+half)*rise)<.025&&
          (nx*rise+ny)*run>.97)normal.setXYZ(i,rise*run,run,0);
      else if(Math.abs(Math.abs(z)-mm(20)/2)<.025&&Math.abs(normal.getZ(i))>.97)
        normal.setXYZ(i,0,0,Math.sign(normal.getZ(i)));
      // Fade cavity occlusion continuously over the lip. Hard thresholds
      // on the radius cut a false contour across the bevel.
      const r=Math.hypot(y,z),radial=y*normal.getY(i)+z*normal.getZ(i);
      const depth=T.MathUtils.smoothstep(r,mm(9)-1.5,mm(9)+1.5);
      const facing=T.MathUtils.smoothstep(radial,-2,2);
      const exterior=T.MathUtils.smoothstep(r,mm(10),mm(10)+1.3)*facing;
      polish.setXY(i,exterior,.5);
      const level=.22+.78*depth*facing;
      shade.setXYZ(i,level,level,level);
    }
    head.setAttribute("color",shade);
    head.setAttribute("uv",polish);
    const stock=new T.Mesh(tube(g,group===section,true),[brass,barrel,lining]);
    for(const piece of [new T.Mesh(head,polymer),stock]){
      if(group===shell&&piece.geometry===head)mouthpiece=piece;
      piece.castShadow=piece.receiveShadow=engraved;
      group.add(piece);
    }
  }
  if(offset!==heads.byteLength) throw Error("Unexpected mesh data");
  const bands=engraved?finish(shell,g):undefined;
  const bore=strip(111),jet=strip(25),sheet=jetSheet(g),relief=pressureRelief(mm(8));
  section.add(bore.mesh,jet.mesh,sheet.mesh,relief.mesh);
  const group=new T.Group();
  group.add(shell,section);
  const ports=Array.from({length:6},(_,i)=>{
    // A circular screen at the aperture is a symbol for finger coverage.
    // Clear area follows the aperture state, including the intermediate slew.
    const cap=new T.Mesh(new T.CircleGeometry(mm(29+4*i),128),
      new T.MeshStandardMaterial({color:0xa85223,roughness:.48,metalness:.3,side:T.DoubleSide}));
    cap.position.set(mm(28+4*i),mm(10)+.06,0);
    cap.rotation.x=-Math.PI/2;
    shell.add(cap);
    return cap;
  });
  for(let j=0;j<=110;j++) {
    const x=mm(8)*j/110;
    bore.pos.setXYZ(2*j,x,-mm(9),.01);
    bore.pos.setXYZ(2*j+1,x,x<mm(27)?mm(25):mm(9),.01);
  }
  function display(view:View,row:Float32Array,scale=1,width=false) {
    section.visible=view==="column" || view==="edge";
    shell.visible=!section.visible;
    bore.mesh.visible=view==="column";
    jet.mesh.visible=view==="edge" && row[5]!>1e-7;
    sheet.mesh.visible=jet.mesh.visible&&width;
    if(sheet.mesh.visible)sheet.update(row,scale);
    for(const [i,cap] of ports.entries()) {
      const coverage=1-row[152+i]!;
      cap.visible=view==="holes" && coverage>1e-5;
      cap.scale.setScalar(Math.sqrt(Math.max(0,coverage)));
    }
    if(view==="column") {
      for(let j=0;j<=110;j++) {
        const p=row[16+j]!/1000;
        const hot=Math.sqrt(Math.max(0,p)),cold=Math.sqrt(Math.max(0,-p));
        for(let k=0;k<2;k++) bore.rgb.setXYZ(2*j+k,.012+1.55*hot,.03+.45*hot+.64*cold,.047+1.22*cold);
      }
      bore.rgb.needsUpdate=true;
    }
    if(view==="edge") {
      // This is the centre line of the free jet. Its ink width is symbolic.
      for(let j=0;j<=24;j++) {
        // The mesh is in D dimensions. Deflection is measured on the
        // selected bore already, so undo its transform for this term.
        const x=mm(19)*(j/24-.5),y=mm(25)-mm(26)+row[127+j]!*1000/scale;
        for(let k=0;k<2;k++) {
          jet.pos.setXYZ(2*j+k,x,y+(k-.5)*.12,.012);
          jet.rgb.setXYZ(2*j+k,1.3,.85,.29);
        }
      }
      jet.pos.needsUpdate=jet.rgb.needsUpdate=true;
      jet.mesh.geometry.computeBoundingSphere();
    }
  }
  function material(gold:boolean){
    if(!engraved)return;
    bands?.(gold);
    brass.color.setHex(gold?0xffcf52:0xebac4d);
    brass.metalness=gold?.99:.955; brass.roughness=gold?.145:.185;
    barrel.color.copy(brass.color);barrel.metalness=brass.metalness;
    barrel.roughness=gold?.24:.29;
    lining.color.copy(brass.color);lining.metalness=brass.metalness;
    polymer.color.setHex(gold?0xffca4a:0x055141);
    polymer.clearcoat=gold?0:.42;
    polymer.metalness=gold?.975:.09; polymer.roughness=gold?.88:1;
  }
  return {group,display,material,relief,mouthpiece:mouthpiece!,
    flow:[jet.mesh.material,sheet.mesh.material]};
}
