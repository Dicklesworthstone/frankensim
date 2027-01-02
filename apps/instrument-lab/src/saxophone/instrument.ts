import * as T from "three";
import {mergeGeometries} from "three/addons/utils/BufferGeometryUtils.js";
import {Vector3 as V} from "three";
import {axis, radius, ports, rad, tau, length, skin, clamp, digits, skew, width, tipGauge, deflection} from "./card";
import {sheet, socket} from "./shell";
import {nameplate, pearl, cutCane} from "./finish";

// Bake all the turned, cast and bent pieces of a rigid assembly together.
// A pad and its ferrule, arm, pearl and screw move about a common pivot.
const up=new V(0,1,0);
type Mat=T.Material;
class Parts{
  readonly batches=new Map<Mat,T.BufferGeometry[]>();
  push(m:Mat,g:T.BufferGeometry){
    if(!this.batches.has(m))this.batches.set(m,[]);
    this.batches.get(m)!.push(g);
  }
  add(g:T.BufferGeometry,m:Mat,o:V,y:V){
    g.applyQuaternion(new T.Quaternion().setFromUnitVectors(up,y));
    g.translate(o.x,o.y,o.z);
    this.push(m,g);
  }
  rod(m:Mat,a:V,b:V,r:number,r2=r,steps=12){
    const d=b.clone().sub(a),l=d.length();
    if(l>.001)this.add(new T.CylinderGeometry(r2,r,l,steps),m,a.clone().lerp(b,.5),d.normalize());
  }
  round(m:Mat,o:V,r:number,y=up,h=r,steps=16){
    this.add(new T.SphereGeometry(1,steps,Math.max(6,steps/2)).scale(r,h,r),m,o,y);
  }
  tube(m:Mat,r:number,...points:V[]){
    const curve=new T.CatmullRomCurve3(points);
    this.push(m,new T.TubeGeometry(curve,Math.max(8,points.length*3),r,8,false));
  }
  ring(m:Mat,o:V,y:V,r:number,t:number){
    this.add(new T.TorusGeometry(r,t,8,Math.max(24,Math.min(112,Math.ceil(r*4)))).rotateX(Math.PI/2),m,o,y);
  }
  fit(group:T.Group,origin=new V()){
    for(const [m,list] of this.batches){
      const g=mergeGeometries(list);
      g.translate(-origin.x,-origin.y,-origin.z);
      group.add(new T.Mesh(g,m));
    }
  }
}

const point=(p:V,d:V,s:number)=>p.clone().addScaledVector(d,s);

// Local dimensions of the facing, mm. Reconstruct the single bending
// mode between the rail and the first strap. The tip ordinate is measured
// from the hard stop, positive towards the player's lower lip.
const span=24,table=-4.72;
export const tipSeat=-4;
const mode=(s:number)=>deflection(clamp(1-s/span));
const faceAt=(s:number)=>table+(tipSeat-table)*mode(s);

function head(j:Parts,black:Mat,metal:Mat,trim:Mat,cork:Mat){
  const f=axis(0),{t,n}=f,side=f.normal(Math.PI/2);
  const pos:number[]=[],uv:number[]=[],index:number[]=[];
  // Flatten the inferior face of the beak onto the table. The air
  // chamber is visualised in section using its volume-equivalent taper.
  const profile=new T.CatmullRomCurve3([
    new V(0,5.15,-2.78),new V(.04,5.23,-2.59),new V(.19,5.31,-2.43),
    new V(.65,5.39,-2.18),new V(6,5.85,.08),new V(13,6.45,3.1),
    new V(20,7.27,6.9),new V(24,7.79,7.77)
  ]);
  const contour=profile.getPoints(64).map(({x:s,y:r,z:h})=>
    // A slight relief behind the tip keeps the moving blade free.
    [s,r,faceAt(s)+.075*Math.sin(Math.PI*s/span),h]);
  contour.push([30,8.1,table,8.1],[39,8.3,table,8.3],[42,8.3,table,8.3],
    [44,8.1,-5.2,8.1],[45,8,-7.8,8],[50,7.72,-7.7,7.72],[50.55,7.43,-7.43,7.43]);
  const count=96;
  for(const [i,[s,r,lower,high]] of contour.entries()){
    for(let k=0;k<count;k++){
      const az=k*tau/count,c=Math.cos(az);
      const y=Math.max(lower!,c>0?high!+(c-1)*Math.min(high!-lower!,r!):high!+(c-1)*r!);
      const p=point(new V(),t,s!).addScaledVector(side,r!*Math.sin(az)).addScaledVector(n,y);
      pos.push(p.x,p.y,p.z);uv.push(k/count,s!/51);
      const a=i*count+k,b=i*count+(k+1)%count;
      if(i)index.push(a-count,b-count,b,b,a,a-count);
    }
  }
  // Weld the highlight over the spine, but preserve the sharp front edge.
  const start=pos.length/3;
  pos.push(...pos.slice(0,count*3),...n.clone().multiplyScalar(-3.45).toArray());
  uv.push(...uv.slice(0,count*2),.5,0);
  for(let k=0;k<count;k++)index.push(start+count,start+(k+1)%count,start+k);
  const g=new T.BufferGeometry();
  g.setIndex(index);
  g.setAttribute("position",new T.Float32BufferAttribute(pos,3));
  g.setAttribute("uv",new T.Float32BufferAttribute(uv,2));
  g.computeVertexNormals();j.push(black,g);
  j.rod(black,point(new V(),t,49.6),point(new V(),t,50.58),7.55,7.44,36);
  j.rod(cork,point(new V(),t,50.5),point(new V(),t,60.6),6.02,5.92,36);
  for(const s of [25,38]){
    const o=point(new V(),t,s).addScaledVector(n,1.03);
    const r=7.84+(s-25)*.034;
    // Open straps grip the heel on each side of the reed.
    for(const sign of [-1,1]){
      const arc=[];
      for(let i=0;i<=15;i++){
        const a=sign*i*2.94/15;
        arc.push(o.clone().addScaledVector(n,r*Math.cos(a)).addScaledVector(side,(r+.59)*Math.sin(a)));
      }
      for(const off of [-1.55,1.55])j.tube(trim,.39,...arc.map(p=>point(p,t,off)));
      const bar=arc.at(-1)!;
      j.rod(metal,point(bar,t,-2.38),point(bar,t,2.38),1.44);
      j.tube(metal,1.5,...arc);
    }
    const hub=point(o,n,-r);
    j.rod(metal,point(hub,side,-3.7),point(hub,side,5),.68);
    j.rod(trim,point(hub,side,3.7),point(hub,side,4.9),1.08);
    const screw=point(hub,side,6);
    j.rod(metal,point(screw,n,1.86),point(screw,n,-2.48),1.07,1.38);
    j.round(trim,point(screw,n,-2.49),1.4,n,.56);
  }
  for(const sign of [-1,1])j.rod(metal,axis(25).o.addScaledVector(side,sign*9.47),
    axis(38).o.addScaledVector(side,sign*9.91),.84);
  for(const s of [44.4,46.2,49.7])j.ring(trim,axis(s).o,t,s===49.7?7.74:7.99,.29);
}

// Duplicate the edge vertices so a narrow end face can catch the light
// without rounding the two machined surfaces. In the local basis x runs
// down the beak, y points towards the upper teeth, z across the opening.
function flexure(parent:T.Group,stock:Mat){
  const xyz:number[]=[],tri:number[]=[],uv:number[]=[],layers:number[]=[];
  const cols=40,rows=24;
  function strip(nx:number,ny:number,coords:(i:number,j:number)=>[number,number,number]){
    for(let j=0;j<=ny;j++)for(let i=0;i<=nx;i++){
      const [s,w,h]=coords(i,j),k=layers.length;
      const r=width/2+.15+.69*s/span-.14*Math.abs(w)**16*Math.max(0,1-s)**2;
      xyz.push(s,0,w*r);uv.push(s/span,.5+.5*w);layers.push(h);
      if(i<nx&&j<ny)tri.push(k,k+1,k+1+nx,k+1,k+2+nx,k+1+nx);
    }
  }
  for(const h of [0,1]){
    const sign=1-2*h;
    strip(cols,rows,(i,j)=>[span*j/rows,sign*(2*i/cols-1),h]);
    strip(1,rows,(i,j)=>[span*j/rows,sign,h+sign*i]);
  }
  strip(1,cols,(i,j)=>[0,2*j/cols-1,i]);
  const blade=new T.BufferGeometry(),pos=new T.Float32BufferAttribute(xyz,3);
  blade.setIndex(tri);
  blade.setAttribute("position",pos.setUsage(T.DynamicDrawUsage));
  blade.setAttribute("uv",new T.Float32BufferAttribute(uv,2));
  const mesh=new T.Mesh(blade,stock),{t,n}=axis(0);
  mesh.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(t,n,new V(0,0,1)));
  mesh.name="Reed";parent.add(mesh);
  const shape=layers.map((h,i)=>{
    const s=pos.getX(i),z=pos.getZ(i);
    const belly=1-.35*(z/5.84)**2*Math.sin(Math.PI*s/span);
    return {h,d:mode(s),face:faceAt(s),tilt:skew*clamp(2*z/width,-1,1),taper:belly*(s/span)**1.52};
  });
  let lastGap=NaN,lastGauge=NaN;
  return function bend(gap:number,gauge:number){
    if(gap===lastGap&&gauge===lastGauge)return;
    lastGap=gap;lastGauge=gauge;
    for(let i=0;i<shape.length;i++){
      const {h,d,face,tilt,taper}=shape[i]!;
      const thickness=gauge+(1.79-gauge)*taper;
      pos.setY(i,face-d*Math.max(0,gap+tilt)-h*thickness);
    }
    pos.needsUpdate=true;
    blade.computeVertexNormals();
  };
}

// Curved, enamelled cartouche fitted along the return, just before the flare.
function plaque(group:T.Group,parts:Parts,rim:Mat){
  function spot(u:number,v:number){
    const s=679+v*15.5;
    const a=(118*rad)+u*35/radius(s);
    return axis(s).point(a,radius(s)+1.05);
  }
  const g=new T.PlaneGeometry(1,1,36,10),pos=g.getAttribute("position");
  for(let i=0;i<pos.count;i++){
    const p=spot(pos.getX(i),pos.getY(i));pos.setXYZ(i,p.x,p.y,p.z);
  }
  g.computeVertexNormals();
  const label=nameplate();label.side=T.DoubleSide;
  group.add(new T.Mesh(g,label));
  for(const v of [-.5,.5]){
    parts.tube(rim,.42,...Array.from({length:25},(_,i)=>spot(i/24-.5,v)));
    parts.rod(rim,spot(v,-.5),spot(v,.5),.45);
  }
  // Hand-cut scrolls on both sides, with a fine parallel return stroke.
  for(const orient of [0,Math.PI])for(let side=-1;side<=1;side+=2){
    function engrave(s:number,d:number){
      const a=118*rad+d*side+orient;
      return axis(s).point(a,radius(s)+skin+.05);
    }
    const path=[];
    for(let k=0;k<50;k++){
      const u=k/49,theta=2.65*Math.PI*u;
      path.push(engrave(677+Math.sin(theta)*(1-u)*24,.97-Math.cos(theta)*(1-u)*.39));
    }
    parts.tube(rim,.19,...path);
    for(let i=0;i<5;i++){
      const a=.21+i*.105;
      parts.tube(rim,.16,engrave(690,a),engrave(692+i*.58,a+.064),engrave(693,a+.22),
        engrave(691,a+.122),engrave(690,a));
    }
  }
}

export function buildInstrument(){
  const group=new T.Group(),hardware=new T.Group(),body=new T.Group(),bill=new T.Group();
  group.add(hardware,body,bill);
  const standard=(color:number,roughness:number,metalness=1)=>
    new T.MeshStandardMaterial({color,roughness,metalness});
  const brass=standard(0xffc66b,.218,.97),key=standard(0xffda8b,.18,.97),
    nickel=standard(0xe7e1ca,.235),trim=standard(0xffecb1,.19),
    black=standard(0x15111a,.245,.085),pad=standard(0x89492a,.68,.03),felt=standard(0x231819,.74,0),
    cane=cutCane(),cork=standard(0xb87a46,.8,0),
    inner=standard(0xc88a3d,.39,.86),inlay=pearl();
  inner.vertexColors=true;
  const dark=standard(0x683613,.38,.9);
  for(const m of [key,black,inner,brass])m.side=T.DoubleSide;
  const finishes=[brass,key,nickel,trim,inner,dark].map(m=>({m,base:m.color.clone(),metal:m.metalness}));
  const fixed=new Parts(),beak=new Parts();
  head(beak,black,key,trim,cork);
  beak.fit(bill);
  body.add(new T.Mesh(sheet(false),brass),new T.Mesh(sheet(true),inner));
  for(const p of ports)fixed.push(key,socket(p));
  const barrel=(s:number,extra:number,wide:number)=>{
    const f=axis(s),r=radius(s)+skin+extra;
    fixed.rod(brass,point(f.o,f.t,-wide/2),point(f.o,f.t,wide/2),r,r+wide*.031,60);
    for(const end of [-.5,.5])fixed.ring(key,point(f.o,f.t,end*wide),f.t,r+.02+end*wide*.031,.49);
  };
  barrel(62,.7,2.25);barrel(132,1.32,15.7);barrel(149,.6,3.85);
  barrel(456,.9,8);barrel(589,.8,6);
  for(const s of [126.5,129,136,138,453,454.5,457.5,587.6,590.4,666,696,698]){
    const {o,t}=axis(s);
    fixed.ring(s===696||s===129?dark:trim,o,t,radius(s)+skin+(s<146?1.35:s<600?.97:0),.256);
  }
  const end=axis(length);
  fixed.ring(key,end.o,end.t,radius(length)+.24,1.39);
  fixed.ring(trim,point(end.o,end.t,-1.01),end.t,radius(length)+.39,.59);
  plaque(hardware,fixed,trim);
  const hinge=(a:V,b:V)=>{
    fixed.rod(nickel,a,b,.83);
    for(const p of [a,b])fixed.round(trim,p,1.52);
  };
  function post(s:number,a:number,height:number,r=1.15){
    const f=axis(s),base=radius(s)+skin,b=f.point(a,base-.51),y=f.normal(a);
    const o=point(b,y,height);
    fixed.rod(key,b,o,r*1.3,r);
    fixed.rod(brass,b,point(b,y,1.29),r*2.76,r*2.38);
    fixed.ring(trim,point(b,y,1.12),y,r*2.42,r*.21);
    fixed.round(key,o,1.82*r);
    fixed.round(nickel,point(o,f.t,-1.68*r),.75*r);
    return o;
  }
  // A set of long steels carries the main stacks. Sleeves break at
  // alternate key arms. The rocker and bell guards have separate posts.
  const rails=[
    [158,320,98,7.4],[154,330,115,8.9],[209,302,-92,7.5],
    [324,462,80,8.5],[319,469,95,10],[316,451,-84,6.9],[173,379,-111,8.2],
    [192,361,158,6.6],[339,464,139,7.8],[152,207,189,6],[157,214,7,7]
  ].map(([from,to,deg,h])=>{
    const a=post(from!,deg!*rad,h!),b=post(to!,deg!*rad,h!);
    hinge(a,b);
    const n=Math.max(2,Math.floor((to!-from!)/30));
    for(let k=0;k<n;k++){
      const at=(u:number)=>a.clone().lerp(b,(k+u)/n);
      fixed.rod(k%2?key:brass,at(.05),at(.94),1.18);
      fixed.rod(trim,at(.07),at(.12),1.4);
      fixed.rod(key,at(.86),at(.93),1.4);
      const root=at(.71);
      fixed.rod(nickel,root,point(at(.25),axis(from!).normal(deg!*rad-.5),1.84),.29,.145,6);
    }
    return {from:from!,to:to!,a,b};
  });
  const touchPoints:V[]=[];
  const moving=ports.map(p=>{
    const {rim:o,out:y,t,r,pad:R,id}=p,k=new Parts(),housing=new T.Group();
    const small=id===0||id===3;
    const h=small?.46:1.21;
    const at=(d:number)=>point(o,y,d);
    // The rolled lip stays on the stationary socket.
    fixed.ring(trim,o,y,r+.23,small?.174:.296);
    k.rod(pad,at(.02),at(h),R*.938,R*.978,28);
    k.rod(nickel,at(-.13),at(.09),R*.53,R*.56,20);
    k.round(trim,at(-.14),R*.21,y,h*.35);
    k.rod(brass,at(h*.76),at(h*2),R,R-.13,36);
    k.ring(key,at(h*.86),y,R-.09,h*.285);
    k.round(key,at(h*1.9),R,y,h*1.19,32);
    k.ring(trim,at(h*2.49),y,R*.845,h*.175);
    k.round(trim,at(h*3),R*.32,y,h*.65);
    const face=at(3.11*h);
    const main=[8,10,11,13,16,17,18].includes(id);
    const pearlR=id===10?4.01:Math.min(R*.71,6.85);
    // The touch centres can be closer to one another than the chimneys.
    const reach=id===8?8.2:id===11?-3.4:id===17?-2.4:id===18?-2.6:0;
    const touch=(d:number)=>point(at(d),t,reach);
    if(main){
      if(reach)k.rod(key,face,touch(4.14),2.8);
      k.rod(brass,touch(3.66),touch(5.78),pearlR+.12,pearlR+.82,26);
      k.ring(trim,touch(5.71),y,pearlR+.31,.62);
      k.round(inlay,touch(5.83),pearlR,y,1.21,30);
    }
    touchPoints.push(touch(main?7.04:3.68*h));
    let pivot:V,shaft:V;
    if(id===0){
      pivot=post(118,Math.PI,7.58);
      shaft=new V(0,0,1);
      const a=point(pivot,shaft,-6),b=point(pivot,shaft,6);
      hinge(a,b);
      for(const end of [a,b])k.tube(key,.91,face,point(axis(84).point(Math.PI,14.8),shaft,end.z),
        point(axis(97).point(Math.PI,14),shaft,end.z),end);
      k.rod(brass,a,b,1.17);
      k.tube(key,1.21,pivot,axis(138).point(Math.PI,17.3),axis(157).point(Math.PI,17.5));
    }else{
      const railIndex=[0,10,0,9,6,0,1,10,0,2,0,0,2,0,5,3,3,3,3,5,4,4,4,4][id]!;
      const rail=rails[railIndex]!;
      if(id<19){
        shaft=rail.b.clone().sub(rail.a).normalize();
        pivot=rail.a.clone().lerp(rail.b,clamp((p.s-rail.from)/(rail.to-rail.from),.035,.96));
      }else{
        pivot=point(at(1),p.side,(id===19?-1:1)*(R+4.9));
        shaft=t.clone();
        const foot=point(pivot,shaft,-5.1);
        hinge(foot,point(pivot,shaft,5.1));
        const side=foot.clone().sub(axis(p.s).o).normalize();
        fixed.rod(key,point(foot,side,-12),foot,1.65,1.1);
      }
      const bend=face.clone().lerp(pivot,.55).addScaledVector(y,Math.min(4,R*.43));
      k.tube(key,small?.9:1.54,face,bend,pivot);
      k.rod(brass,point(pivot,shaft,-3.42),point(pivot,shaft,3.42),1.61);
      k.round(trim,pivot,1.79);
    }
    k.fit(housing,pivot);housing.position.copy(pivot);hardware.add(housing);
    const arm=o.clone().sub(pivot);
    const cross=new V().crossVectors(shaft,arm).dot(y);
    const stroke=Math.max(r*.5,1);
    return {housing,shaft,pivot,arm,stroke,cross,y};
  });

  // Bow rail, two bell guards and the bridge back to the main tube.
  for(const dir of [1,-1]){
    const ring=Array.from({length:26},(_,i)=>axis(451+i*5.6).point(dir*.126+Math.PI,radius(451+i*5.6)+1.18));
    fixed.tube(key,1.09,...ring);
  }
  for(const id of [20,22,23]){
    const p=ports[id]!,a=p.angle,m=p.s,h=radius(m)+p.h+Math.max(1,p.r*.5)+8.5;
    const lift=(u:number,d:number,r=h)=>axis(m+u).point(a+d,r);
    const feet=[post(m,a-1.05,4.8),post(m,a+1.05,4.8)];
    for(const u of [-6.9,6.9]){
      fixed.tube(key,1.48,feet[0]!,lift(u,-.55),lift(u,0),lift(u,.55),feet[1]!);
    }
    fixed.rod(key,lift(-7,0),lift(7,0),2.18);
    fixed.rod(key,lift(0,0,h-1.42),lift(0,0,h+1.88),3.24,3.8);
    fixed.round(felt,lift(0,0,h+2),2.98,p.out,1.57);
    fixed.ring(trim,lift(0,0,h+1.9),p.out,3.22,.53);
  }
  const near=post(380,rad*32,9.8),far=post(647,rad*35,5.2);
  const bridge=near.clone().lerp(far,.55);
  for(const dir of [-1,1])
    fixed.tube(brass,1.74,near,point(bridge,up,dir*9),far);
  fixed.ring(key,bridge,new V(0,0,1),6.87,1.82);
  fixed.rod(key,near,far,.79);
  const hook=post(378,Math.PI,10.78,2.23),wing=point(hook,up,-6);
  fixed.tube(key,2.46,hook,wing,point(wing,new V(-1,0,0),10),point(hook,new V(-1,0,0),12));
  const rest=point(hook,new V(-1,0,0),15);
  fixed.round(felt,point(rest,new V(1,0,0),3.65),7.25,new V(1,0,0),3.65,24);
  for(const [s,d] of [[236,180],[282,-119],[304,-122],[322,-132],[337,-139],[397,123],[420,127]] as const){
    const stem=post(s,rad*d,11.04),n=axis(s).normal(d*rad);
    fixed.rod(key,stem,point(stem,n,3),2.3,6.1);
    fixed.round(key,point(stem,n,3),6.45,n,1.57,24);
    fixed.round(s===236?black:inlay,point(stem,n,3.78),5.8,n,1.41,24);
  }
  const stem=post(258,Math.PI,5.42,2.03);
  fixed.ring(key,point(stem,new V(-1,0,0),4.61),new V(0,0,1),5.6,1.14);
  // The table, right little finger and octave rocker have their own
  // buttons, away from the cups. The rocker is upstream of the floating
  // linkage, so it follows the undivided thumb stroke.
  const remote=[[6,328,-36,30,-104],[7,462,34,34,93],[8,218,180,26,213]].map(spec=>{
    const [i,s,az,height,bearing]=spec as [number,number,number,number,number];
    const f=axis(s),a=az*rad,y=f.normal(a),pad=f.point(a,height);
    const pivot=post(s,bearing*rad,i===8?12:11),shaft=f.t,arm=pad.clone().sub(pivot);
    const cross=new V().crossVectors(shaft,arm).dot(y);
    const k=new Parts(),housing=new T.Group();
    k.rod(key,point(pivot,shaft,-4.7),point(pivot,shaft,4.7),1.85);
    k.tube(key,1.55,pivot,point(pivot.clone().lerp(pad,.44),y,2.7),point(pad,y,-2.5));
    k.round(key,point(pad,y,-1.85),7.6,y,1.76,26);
    k.round(i===8?black:inlay,point(pad,y,-1.12),6.76,y,1.12,26);
    k.ring(trim,point(pad,y,-.88),y,6.85,.53);
    const roller=point(pad,shaft,i===8?7.1:-7.8),along=f.normal(a+Math.PI/2);
    k.rod(nickel,point(roller,along,-5.5),point(roller,along,5.5),1.45,1.45,16);
    for(const d of [-5,5]){
      k.rod(key,point(roller,along,d),point(pad,along,d),.91);
      k.round(trim,point(roller,along,d),1.54);
    }
    k.fit(housing,pivot);housing.position.copy(pivot);hardware.add(housing);
    if(i===6){
      const elbow=post(443,-103*rad,11);
      hinge(pivot,elbow);
      fixed.tube(key,1.38,elbow,axis(472).point(-126*rad,29),axis(505).point(-176*rad,28),
        axis(543).point(140*rad,29),moving[22]!.pivot);
    }else if(i===7){
      fixed.tube(key,1.28,pivot,axis(478).point(96*rad,30),moving[20]!.pivot);
    }else{
      const rocker=post(171,212*rad,10);
      hinge(pivot,rocker);
      fixed.tube(key,1.26,rocker,axis(168).point(Math.PI,17.5),axis(157).point(Math.PI,17.5));
    }
    return {i,pivot,housing,arm,cross,shaft,y};
  });
  fixed.fit(hardware);
  const leaf=new T.Group(),bend=flexure(leaf,cane);
  bill.add(leaf);
  const f=axis(0),z=new V(0,0,1);
  const heel=new T.BoxGeometry(19,1.79,11.68);
  heel.applyMatrix4(new T.Matrix4().makeBasis(f.t,f.n,z))
    .translate(...point(axis(span+9.5).o,f.n,table-1.79/2).toArray());
  leaf.add(new T.Mesh(heel,cane));
  let gauge=tipGauge(false),underside=0;
  group.traverse(o=>{if(o instanceof T.Mesh){o.castShadow=true;o.receiveShadow=true;}});
  const touches=touchPoints.map(v=>v.clone());
  const buttons=digits.map(id=>({at:touches[id]!,normal:new V()}));
  for(const {i} of remote)buttons[i]!.at=new V();
  function turn(m:typeof moving[number]|typeof remote[number],distance:number){
    // Project the rigid rotation onto the normal of the seat and
    // solve for the displacement at the pad centre.
    const d=m.arm.dot(m.y)-m.shaft.dot(m.arm)*m.shaft.dot(m.y);
    const disc=m.cross*m.cross-distance*(2*d+distance);
    const a=2*Math.atan(distance/(m.cross+Math.sign(m.cross||1)*Math.sqrt(Math.max(0,disc))||1));
    m.housing.quaternion.setFromAxisAngle(m.shaft,a);
  }
  function pose(row:Float32Array,gap:number){
    for(const [i,m] of moving.entries()){
      turn(m,clamp(row[i]??0)*m.stroke);
      touches[i]!.copy(touchPoints[i]!).sub(m.pivot).applyQuaternion(m.housing.quaternion).add(m.pivot);
    }
    for(let i=0;i<6;i++){
      const m=moving[digits[i]!]!;
      buttons[i]!.normal.copy(m.y).applyQuaternion(m.housing.quaternion);
    }
    for(const m of remote){
      turn(m,-1000*row[25+5*m.i]!);
      const q=m.housing.quaternion,b=buttons[m.i]!;
      b.at.copy(m.arm).applyQuaternion(q).add(m.pivot);
      b.normal.copy(m.y).applyQuaternion(q);
    }
    underside=gauge+Math.max(0,1000*gap);
    bend(1000*gap,gauge);
  }
  function material(gold:boolean){
    gauge=tipGauge(gold);
    for(const obj of leaf.children)if(obj instanceof T.Mesh)obj.material=gold?key:cane;
    for(const {m,base,metal} of finishes){
      m.color.copy(base);m.metalness=metal;
      if(gold){m.color.lerp(new T.Color(0xffb768),m===inner?.41:.88);m.metalness=.985;}
    }
    black.color.setHex(gold?0xffb968:0x15111a);
    black.metalness=gold?.95:.085;
  }
  return {group,hardware,body,bill,moving,touches,buttons,rest,pose,material,get underside(){return underside;}};
}
