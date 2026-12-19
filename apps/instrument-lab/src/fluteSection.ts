import * as T from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import type { Exposure, FluteGeometry } from './fluteTrace';
import type { Radiation } from './flutePlots';

// The chimney is the inner rim of the plate. The underside starts on
// the outside of that chimney, 0.45 mm along each radial ruling.
export const plateRows=36;
export const shoulderRows=32,bellyRows=96;
export function lipPlate(radius:number,wall:number){
  const top=radius+wall+5.0323-.22;
  return (angle:number,u:number,under=false)=>{
    const c=Math.cos(angle),s=Math.sin(angle),dx=c*(14+2*s*s),dz=s*(5.4+3*c*c);
    const f=under?u+(1-u)*.45/Math.hypot(dx,dz):u;
    const z=4.937*s+f*dz;
    return new T.Vector3(5.9244*c+f*dx,top-.037*z*z-.76*f*f-(under?.64:0),z);
  };
}

// One continuous cut face. The two arcs end on the corresponding
// riser walls, so no annular cap lies underneath a second flat face.
function mouthSection(radius:number,wall:number){
  const plate=lipPlate(radius,wall);
  const edge:T.Vector2[]=[];
  const arc=(r:number,z:number,sign:number)=>{
    // Match the unrolled upper sheets and the lower semicircle exactly.
    const a=Math.asin(z/r),half=Math.PI/2;
    const angles=[a,half,3*half,4*half-a];
    for(const [k,n] of [shoulderRows,bellyRows,shoulderRows].entries())for(let i=k?1:0;i<=n;i++){
      const t=T.MathUtils.lerp(angles[k]!,angles[k+1]!,i/n);
      edge.push(new T.Vector2(-sign*r*Math.sin(t),r*Math.cos(t)));
    }
  };
  for(const sign of [1,-1]){
    for(const outward of [true,false]){
      const under=outward?sign<0:sign>0;
      for(let j=0;j<=plateRows;j++){
        const f=outward?j/plateRows:1-j/plateRows;
        const p=plate(sign*Math.PI/2,f,under);
        edge.push(new T.Vector2(-p.z,p.y));
      }
    }
    if(sign>0)arc(radius+wall,5.387,1);
    else arc(radius,4.937,-1);
  }
  return new T.ShapeGeometry(new T.Shape(edge)).rotateY(Math.PI/2);
}

// All distances in this module are millimetres in fluteModel's local space.
// Both section planes follow meridians of the machined sheets. Reuse their
// attributes and change the index once, without a clipping shader per pixel.
export function sectionShell(tube:T.Group,meta:FluteGeometry,bore:(x:number)=>number,face:T.Material){
  const longitudinal=new T.Group(),transverse=new T.Group();
  for(const mesh of tube.children){
    if(!(mesh instanceof T.Mesh))continue;
    const g:T.BufferGeometry=mesh.geometry;
    const p=g.getAttribute('position'),idx=g.index!;
    for(const group of [longitudinal,transverse]){
      const axial=group===longitudinal;
      const inside=(i:number)=> (axial?p.getZ(i):p.getX(i))<1e-5;
      const indices:number[]=[];
      for(let j=0;j<idx.count;j+=3){
        const a=idx.getX(j),b=idx.getX(j+1),c=idx.getX(j+2);
        if(inside(a)&&inside(b)&&inside(c))indices.push(a,b,c);
      }
      if(!indices.length)continue;
      const half=new T.BufferGeometry();
      for(const [name,attr] of Object.entries(g.attributes))half.setAttribute(name,attr);
      half.setIndex(indices);
      group.add(new T.Mesh(half,mesh.material));
    }
  }

  // Fill the exposed wall thickness, leaving each acoustic opening clear.
  const length=1000*meta.length,wall=1000*meta.metal.gauge;
  const forms:T.BufferGeometry[]=[];
  function strip(x0:number,x1:number,side:number){
    if(x1<=x0)return;
    const n=Math.ceil((x1-x0)*meta.cells/length);
    const g=new T.PlaneGeometry(1,1,n,1);
    const p=g.getAttribute('position');
    for(let i=0;i<=n;i++){
      const x=T.MathUtils.lerp(x0,x1,i/n),r=bore(x);
      p.setXYZ(i,x,side*r,0);
      p.setXYZ(i+n+1,x,side*(r+wall),0);
    }
    g.computeVertexNormals();
    forms.push(g);
  }
  strip(-meta.stub*1000,length,-1);
  let start=-meta.stub*1000;
  for(const [at,radius,height] of [[0,.0059244,.0050323],...meta.holes]){
    const x=at!*1000,r=radius!*1000,h=height!*1000;
    strip(start,x-r-.45,1);
    for(const d of [-1,1]){
      forms.push(new T.PlaneGeometry(.45,h).translate(x+d*(r+.225),bore(x)+h/2,0));
    }
    start=x+r+.45;
  }
  strip(start,length,1);
  longitudinal.add(new T.Mesh(mergeGeometries(forms),face));
  for(const g of forms)g.dispose();

  transverse.add(new T.Mesh(mouthSection(bore(0),wall),face));
  return {longitudinal,transverse};
}

// Project the plane-wave value onto the inside of the exposed half bore.
// No transverse pressure gradient. Magnification lives on the parent
// transform so the shell and the probes can never drift apart.
export function pressureSlice(meta:FluteGeometry){
  const n=meta.cells,rows=24,g=new T.PlaneGeometry(1,1,n,rows);
  const p=g.getAttribute('position');
  const colors=new T.BufferAttribute(new Float32Array(p.count*3),3);
  for(let j=0;j<=n;j++)for(let s=0;s<=rows;s++){
    const a=Math.PI*s/rows,r=meta.bore[j]!*1000;
    // Recess the colour sheet partway into the bore. Keep its edges
    // on the machined lips, clear of the facets at every chimney.
    p.setXYZ(j+s*(n+1),meta.length*1000*j/n,r*Math.cos(a),-.62*r*Math.sin(a));
  }
  g.computeVertexNormals();
  g.setAttribute('color',colors);
  const slice=new T.Mesh(g,new T.MeshStandardMaterial({vertexColors:true,side:T.DoubleSide,roughness:.52}));
  const dusk=new T.Color(0x091627),sea=new T.Color(0x006992),ice=new T.Color(0x69e7ff);
  const sun=new T.Color(0xff8b2c),white=new T.Color(0xffebae),c=new T.Color();
  function paint(f:Exposure){
    for(let j=0;j<=n;j++){
      const p=f.jet?f.wave[j]!:f.rms[j]!;
      const u=Math.min(1,Math.abs(p)/(f.jet?420:400));
      if(f.jet)c.copy(dusk).lerp(p<0?ice:sun,Math.sqrt(u));
      else if(u<.25)c.copy(dusk).lerp(sea,4*u);
      else if(u<.8)c.copy(sea).lerp(sun,(u-.25)/.55);
      else c.copy(sun).lerp(white,(u-.8)*5);
      colors.setXYZ(j,c.r,c.g,c.b);
    }
    // Every row has the same pressure. Double the painted RGB span each copy.
    const rgb=colors.array;
    for(let filled=3*(n+1);filled<rgb.length;filled*=2)rgb.copyWithin(filled,0,filled);
    colors.needsUpdate=true;
  }
  return {slice,paint};
}

// Batch all 18 opening symbols and 33 velocity vectors. A round end means
// RMS, a pointed end means a signed measurement. No particle integration
// or guessed spatial flow field. The foot opens along +x, not +y.
export function airVectors(meta:FluteGeometry){
  const shapes=[
    new T.CylinderGeometry(.23,.23,.75,10,1,true).translate(0,.375,0),
    new T.ConeGeometry(1,.32,12).translate(0,.84,0),
  ];
  const arrow=mergeGeometries(shapes);
  for(const shape of shapes)shape.dispose();
  // Opaque standard instances use FrankenThreeD's fixed previous-position
  // streams. Transparent or unlit instances divert the entire frame.
  const arrows=new T.InstancedMesh(arrow,new T.MeshStandardMaterial({roughness:.5}),51);
  const sticks=new T.InstancedMesh(new T.CylinderGeometry(.4,1,1,16).translate(0,.5,0),
    new T.MeshStandardMaterial({color:0x23a588,emissive:0x064731,roughness:.4}),18);
  const beads=new T.InstancedMesh(new T.SphereGeometry(1,32,20),
    new T.MeshStandardMaterial({color:0xaffff0,emissive:0x64ddcd}),18);
  const group=new T.Group();
  group.add(sticks,beads,arrows);
  for(const mesh of [arrows,sticks,beads]){
    mesh.frustumCulled=false;
    mesh.instanceMatrix.setUsage(T.DynamicDrawUsage);
  }
  const tip=new T.Object3D(),tint=new T.Color();
  const sites=[[0,14,0],[meta.length*1000,0,0],...meta.holes.map(([x,r,h])=>
    [x!*1000,9.5+h!*1000,r!*1000])];
  function update(f:Exposure,mode:number,cut:boolean){
    arrows.count=sticks.count=beads.count=0;
    const micro=!!f.jet;
    const wide=mode===0||mode===3;
    function vector(x:number,y:number,z:number,foot:boolean,len:number,width:number,color:number){
      tip.position.set(x,y,z);
      tip.rotation.z=(foot?-Math.PI/2:0)+(len<0?Math.PI:0);
      tip.scale.set(width,Math.abs(len),width);
      tip.updateMatrix();
      arrows.setColorAt(arrows.count,tint.setHex(color));
      arrows.setMatrixAt(arrows.count++,tip.matrix);
    }
    for(let i=0;i<sites.length;i++){
      const a=sites[i]!,q=f.flow[i]!,foot=i===1;
      if(Math.abs(q)<1e-8)continue;
      // Lift the glyph clear of the moving cap and its rolled edge.
      const y=a[1]!+(i>1?4+4*f.keys[i-2]!:0);
      const length=(mode===0&&i===0?2.7:wide?4:1.65)*Math.sqrt(Math.abs(q)*1e6);
      const len=length/(cut&&!foot?3:1),x=a[0]!,z=a[2]!;
      const width=Math.min(wide?3.35:1.12,length*.22);
      if(micro){
        vector(x+(q<0&&foot?len:0),y+(q<0&&!foot?len:0),z,foot,
          q<0?-len:len,width,q<0?0x56aaff:0x67ffdd);
      }else{
        tip.rotation.z=foot?-Math.PI/2:0;
        tip.position.set(x,y,z);
        tip.scale.set(width,len,width);
        tip.updateMatrix();sticks.setMatrixAt(sticks.count++,tip.matrix);
        tip.position.set(x+(foot?len:0),y+(foot?0:len),z);
        tip.scale.set(width*.65,width*(cut?.23:.65),width*.65);
        tip.updateMatrix();beads.setMatrixAt(beads.count++,tip.matrix);
      }
    }
    if(cut&&f.velocity){
      for(let j=0;j<f.velocity.length;j++){
        const v=f.velocity[j]!;
        if(Math.abs(v)<.01)continue;
        const x=meta.length*1000*j/32;
        const s=Math.sign(v)*Math.min(17,14*Math.sqrt(Math.abs(v)));
        vector(x-s*.5,0,.85,true,s,Math.min(1.3,Math.abs(s)*.12),v<0?0xf2ceff:0xf5ffff);
      }
    }
    for(const mesh of [arrows,sticks,beads]){
      mesh.visible=mesh.count>0;
      if(mesh.visible)mesh.instanceMatrix.needsUpdate=true;
      else mesh.count=1; // invisible batches still get a retained render bundle
    }
    if(arrows.instanceColor)arrows.instanceColor.needsUpdate=true;
  }
  return {group,update};
}

// Relief of the horizontal direct field, in world metres. The floor is
// offset for visibility. Its height axis encodes pressure, not displacement.
// Allocate it only when the listener opens Radiation.
export function pressureRelief(field:Radiation){
  const {width:w,height:h,dx,originX,originY}=field;
  const geometry=new T.PlaneGeometry((w-1)*dx,(h-1)*dx,w-1,h-1);
  const p=geometry.getAttribute('position'),normal=geometry.getAttribute('normal');
  const color=new T.BufferAttribute(new Float32Array(p.count*3),3);
  geometry.setAttribute('color',color);
  const mesh=new T.Mesh(geometry,new T.MeshStandardMaterial({
    side:T.DoubleSide,vertexColors:true,roughness:.7,metalness:.12,
  }));
  for(let i=0;i<p.count;i++){
    p.setXYZ(i,(i%w-originX)*dx,0,(Math.floor(i/w)-originY)*dx);
  }
  geometry.boundingSphere=new T.Sphere(new T.Vector3(.23,-.24,-.84),2.2);
  const heights=new Float32Array(p.count);
  function update(f:Radiation){
    for(let y=0,i=0;y<h;y++){
      const ruled=y%12===0;
      for(let x=0;x<w;x++,i++){
        const pressure=f.values[i]!,valid=Number.isFinite(pressure);
        const u=valid?Math.min(1,Math.abs(pressure)/.6):0;
        const sign=pressure<0?-1:1;
        heights[i]=-.25+.22*sign*Math.sqrt(u);
        p.setY(i,heights[i]!);
        if(!valid){color.setXYZ(i,.032,.039,.044);continue;}
        const v=Math.sqrt(u);
        const rule=(ruled||x%12===0)?.036:0;
        color.setXYZ(i,rule+.005+v*(sign<0?.015:1.18),rule+.019+v*.36,rule+.042+v*(sign<0?.9:.01));
      }
    }
    // Grid gradients give the normal directly; no triangle adjacency walk.
    for(let y=0,i=0;y<h;y++){
      const up=y?w:0,down=y===h-1?0:w,dz=(up+down)*dx;
      for(let x=0;x<w;x++,i++){
        const lo=x?i-1:i,hi=x===w-1?i:i+1;
        const nx=(heights[lo]!-heights[hi]!)/((hi-lo)*dx);
        const nz=(heights[i-up]!-heights[i+down]!)*w/dz;
        const inv=1/Math.sqrt(1+nx*nx+nz*nz);
        normal.setXYZ(i,nx*inv,inv,nz*inv);
      }
    }
    p.needsUpdate=normal.needsUpdate=color.needsUpdate=true;
  }
  const point=(i:number)=>new T.Vector3().fromBufferAttribute(p,i);
  function pick(ray:T.Raycaster){
    const hit=ray.intersectObject(mesh,false)[0];
    if(!hit)return;
    return Math.round(hit.point.x/dx+originX)+w*Math.round(hit.point.z/dx+originY);
  }
  return {mesh,update,point,pick};
}

// fs-duct/live_duct.rs BoundaryMode::new uses mean displacement as its
// generalized coordinate. The centre moves three times as far. rho is
// distance from the centre divided by the clamped radius.
export const plateMode=(rho:number)=>3*(1-rho*rho)**2;
export const magnification=100000;
export type Covers={radius:number;silver:number;gold:number};

// Engrave the metal itself. A second mesh held microns above a polished
// face both flickers at distance and throws a false shadow in close-up.
// The vertical texture coordinate follows the material radius (1 - rho).
export function engraving(scrolls:boolean){
  const w=scrolls?2048:1,h=512;
  const rgba=new Uint8Array(4*w*h).fill(255);
  function cut(i:number,j:number,coverage:number){
    const k=4*(j*w+(i+w)%w);
    const level=Math.round(255-203*T.MathUtils.clamp(coverage,0,1));
    if(level<rgba[k]!)rgba[k]=rgba[k+1]=rgba[k+2]=level;
  }
  for(const r of scrolls?[.084,.884,.934]:[.25,.50,.75]){
    const y=(1-r)*h-.5;
    for(let j=Math.floor(y)-3;j<=y+3;j++)
      for(let i=0;i<w;i++)cut(i,j,2.2-Math.abs(j-y));
  }
  if(scrolls){
    // Four mirrored, tapering spirals. Stamp at sub-texel spacing so
    // the tangent of a turn never collapses to a zero-width triangle.
    for(let n=0;n<=4096;n++){
      const t=n/4096,a=t*3.7*Math.PI;
      const x=(.31+.38*t*Math.sin(a))*w/(2*Math.PI),y=(.47-.25*t*Math.cos(a))*h;
      for(let j=Math.floor(y)-3;j<=y+3;j++)for(let i=Math.floor(x)-3;i<=x+3;i++){
        const amount=1.35+1.55*Math.sin(t*Math.PI)-Math.hypot(i-x,j-y);
        if(amount>0)for(const axis of [0,w/2]){
          cut(axis+i,j,amount);cut(axis-i-1,j,amount);
        }
      }
    }
  }
  const map=new T.DataTexture(rgba,w,h);
  map.magFilter=T.LinearFilter;map.minFilter=T.LinearMipmapLinearFilter;
  map.wrapS=T.RepeatWrapping;
  map.anisotropy=8;
  map.generateMipmaps=map.needsUpdate=true;
  return map;
}

export function platePair(){
  const map=engraving(false);
  const group=new T.Group();
  const discs=[0xd2e2f0,0xffb948].map((color,i)=>{
    const g=new T.RingGeometry(0,1,128,48).rotateX(-Math.PI/2);
    const p=g.getAttribute('position'),normal=g.getAttribute('normal'),uv=g.getAttribute('uv');
    const radial=new Float32Array(p.count),shape=new Float32Array(p.count);
    const grad=new Float32Array(p.count);
    for(let j=0;j<p.count;j++){
      const r=radial[j]=Math.floor(j/129)/48;
      uv.setXY(j,.5,1-r);
      shape[j]=plateMode(r);
      grad[j]=-12*(1-r*r);
    }
    const face=new T.MeshStandardMaterial({color,metalness:1,roughness:.21,side:T.DoubleSide});
    const ruled=face.clone();
    ruled.map=map;
    const disc=new T.Mesh(g,ruled);
    disc.frustumCulled=false;
    const rim=new T.Mesh(new T.TorusGeometry(1.037,.037,24,128).rotateX(Math.PI/2),face);
    const frame=new T.Group();
    frame.add(disc,rim);
    group.add(frame);
    function update(c:Covers){
      const shift=(i?c.gold:c.silver)*magnification/c.radius;
      frame.scale.setScalar(c.radius);
      frame.position.x=(i?1:-1)*c.radius*1.23;
      for(let j=0;j<p.count;j++){
        const a=shift*grad[j]!;
        const inv=1/Math.hypot(1,a*radial[j]!);
        normal.setXYZ(j,-a*p.getX(j)*inv,inv,-a*p.getZ(j)*inv);
        p.setY(j,shift*shape[j]!);
      }
      p.needsUpdate=normal.needsUpdate=true;
    }
    return update;
  });
  return {group,paint:(c:Covers)=>discs.forEach(update=>update(c))};
}
