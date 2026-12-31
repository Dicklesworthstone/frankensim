// Lever and action geometry. Key dip and crown motion are two different
// observables. Once the jack leaves the roller the crown follows the free
// hammer solve, including compression, the rebound and the backcheck.
import * as T from "three";
import {assemble, bake, bar, bead, box, group, mesh, padShade, peg, section, v, type Finishes} from "./steinwayCraft";
import {black,clamp,slide,type Frame} from "./steinwayTrace";
import type {Course} from "./steinwayHarp";

export const BALANCE=.246;
export const TOUCH=.226;
export const angle=(q:number)=>Math.asin(clamp(q/TOUCH,-1,1));
export const leverTop=(key:number,z:number,q:number)=>(black(key)?.012:0)*Math.cos(angle(q))-(BALANCE-z)*q/TOUCH;

// A small number of instanced meshes instead of a scene node per screw.
export function repeat(parent:T.Group,count:number,make:(g:T.Group)=>void){
  const g=new T.Group();
  make(g);bake(g);
  const items=g.children.map(o=>{
    const p=o as T.Mesh;
    const u=new T.InstancedMesh(p.geometry,p.material,count);
    u.instanceMatrix.setUsage(T.DynamicDrawUsage);
    u.frustumCulled=false;u.castShadow=true;u.receiveShadow=true;
    parent.add(u);
    return u;
  });
  const transform=new T.Object3D();
  function put(i:number,p:T.Vector3,rx:number,light?:T.Color,yaw=0,length=1,height=1){
    transform.position.copy(p);transform.rotation.set(rx,yaw,0);
    transform.scale.set(1,height,length);
    transform.updateMatrix();
    for(const u of items){
      u.setMatrixAt(i,transform.matrix);
      if(light)u.setColorAt(i,light);
    }
  }
  function done(n=count){
    for(const u of items){
      u.visible=n>0;
      u.count=n;u.instanceMatrix.needsUpdate=true;
      if(u.instanceColor)u.instanceColor.needsUpdate=true;
    }
  }
  return {put,done,items};
}

function shoulders(keys:Course[],i:number){
  const a=keys[i-1],b=keys[i+1],c=keys[i]!;
  const x0=-.01131,x1=.01131;
  const left=a?.ebony?a.x-c.x+.006:x0, right=b?.ebony?b.x-c.x-.006:x1;
  return {x0,x1,left,right};
}

// The skin may spread beyond the played key over a stationary neighbour.
// In the shared hand's frame (mm, Z up), undo each lever's rotation and
// flatten only the protruding tissue against the nearest exposed face.
// Blend the displacement at corners. This is geometric clearance only.
export function keyClearance(keys:Course[]){
  const caps=keys.map((key,i)=>{
    const {x0,x1,left,right}=shoulders(keys,i);
    return {x:key.x*1000,sharp:key.ebony,key:key.key,
      x0:x0*1000,x1:x1*1000,left:left*1000,right:right*1000,s:0,c:1};
  });
  return (f:Frame)=>{
    for(const b of caps){
      b.s=travel(f,b.key)/TOUCH;
      b.c=Math.sqrt(1-b.s*b.s);
    }
    return (p:Float32Array|number[])=>{
      for(let i=0;i<p.length;i+=3){
        const x=p[i]!,y=p[i+1]!,z=p[i+2]!;
        if(z>13||y<0||y>165)continue;
        for(const b of caps){
          const dx=x-b.x;
          if(Math.abs(dx)>11.31)continue;
          const d=246+(y-246)*b.c+z*b.s;
          const h=(b.sharp?12:0)+(y-246)*b.s-z*b.c;
          if(h<.0001||d<(b.sharp?50:.5)||d>(b.sharp?162:163))continue;
          const l=b.sharp?-5.225:d<=48?b.x0:b.left;
          const r=b.sharp?5.225:d<=48?b.x1:b.right;
          if(dx<l||dx>r)continue;
          const side=Math.min(dx-l,r-dx);
          const front=d-(b.sharp?50:.5);
          const m=Math.min(side,front,h);
          const lift=Math.max(0,2*m-h),back=Math.max(0,2*m-front);
          p[i]=x+(dx-l<r-dx?-1:1)*Math.max(0,2*m-side);
          p[i+1]=y-back*b.c-lift*b.s;
          p[i+2]=z-back*b.s+lift*b.c;
          break;
        }
      }
    };
  };
}

// A pad can shade its neighbours over the shoulder of a natural, or
// lift out of their field of view as its own lever recedes.
export function touchShade(parent:T.Group,keys:Course[],radii:number[]){
  const shade=padShade(parent,20*keys.length);
  const caps=keys.map((key,i)=>({...shoulders(keys,i),...key}));
  return (f:Frame,hands:T.Vector3[][])=>{
    for(const k of caps){
      const roll=angle(travel(f,k.key)),s=Math.sin(roll),c=Math.cos(roll);
      for(const hand of hands)for(let j=0;j<hand.length;j++){
        const p=hand[j]!,r=.001*radii[(j+1)%5]!;
        if(Math.abs(k.x-p.x)>24*r+.012)continue;
        if(k.ebony){
          shade.patch(p,r,.012,-BALANCE,s,c,k.x-.0043,k.x+.0043,.085,.195);
        }else{
          shade.patch(p,r,0,-BALANCE,s,c,k.x+k.x0,k.x+k.x1,.198,.2455);
          shade.patch(p,r,0,-BALANCE,s,c,k.x+k.left,k.x+k.right,.083,.198);
        }
      }
    }
    shade.finish();
  };
}

function keytops(g:T.Group,m:Finishes,keys:Course[]){
  const batches=new Map<string,ReturnType<typeof repeat>>();
  const location=keys.map((c,i)=>{
    const {x0,x1,left,right}=shoulders(keys,i);
    const name=c.ebony?"sharp":[left.toFixed(5),right.toFixed(5)].join(",");
    let batch=batches.get(name);
    if(!batch){
      batch=repeat(g,c.ebony?36:52,p=>{
        if(c.ebony){
          box(p,m.maple,0,-.015,.140,.0103,.027,.113,.0006);
          box(p,m.ebony,0,.0036,.140,.01045,.0168,.112,.00145);
        }else{
          // Leave space for the ebony key through its entire travel.
          const outline=[[x0,.2455],[x1,.2455],[x1,.198]];
          if(right!==x1)outline.push([right,.198]);
          outline.push([right,.083],[left,.083],[left,.198]);
          if(left!==x0)outline.push([x0,.198]);
          section(p,m.ivory,outline,-.003,.003,.00036);
          box(p,m.maple,0,-.0146,.221,.0218,.023,.045,.0004);
          box(p,m.ivory,0,-.0118,.245,.02262,.021,.0017,.0006);
          box(p,m.maple,(left+right)/2,-.0146,.14,right-left-.00045,.023,.118);
        }
      });
      batches.set(name,batch);
    }
    return {batch,p:v(c.x,0,-BALANCE)};
  });
  const tone=new T.Color();
  function update(q:Float32Array,light:Float32Array,solo?:number){
    const n=new Map<ReturnType<typeof repeat>,number>();
    location.forEach(({batch,p},i)=>{
      if(solo!==undefined && solo!==i)return;
      const j=n.get(batch)??0;
      const heat=light[i]!;
      const k=keys[i]!.ebony?40:1;
      tone.setRGB(1+heat*k,1+heat*(k===1?-.28:17),1+heat*(k===1?-.64:4));
      batch.put(j,p,angle(q[i]!),tone);
      n.set(batch,j+1);
    });
    for(const b of batches.values())b.done(n.get(b)??0);
  }
  return {update};
}

const R=.086, H=.040;
export function crownAngle(y:number){
  return Math.asin(clamp((H+y)/Math.hypot(R,H),-1,1))-Math.atan2(H,R);
}

// Join the kinematic drive to the actual launch clearance. The solver
// starts lower when a still-vibrating string is below its rest plane.
// Keep the drive ratio at both ends of the key stroke.
function drivenHeight(q:number,launchY=-.002){
  const t=clamp(q/.0088,0,1);
  return -.047+.045*t+(launchY+.002)*t*t*(3-2*t);
}

// Use the same point for the moving label and the top of the rotating
// shank. Away from the flight record the jack and backcheck are kinematic.
function travel(f:Frame,key:number){
  if(f.touchTime!==undefined&&key===f.note.key)return f.key.get(key)!.u[2]!;
  return f.dips?.[key-21]??f.key.get(key)?.u[2]??(f.live?.get(key)?.held ? .010 : 0);
}
function sinceEscape(f:Frame,key:number){
  if(f.touchTime!==undefined&&key===f.note.key)return f.touchTime*48_000-f.note.launch;
  // MIDI timestamps let-off. Unlike the recital there is no sampled
  // approach in the live frames. Show the released jack, then let
  // the measured dip bring it back under the roller as the key rises.
  if(f.live)return Infinity;
  const press=f.key.get(key);
  return press?f.sample-press.note.launch:-Infinity;
}
function crownHeight(f:Frame,key:number,q:number,held:boolean){
  if(f.touchTime!==undefined&&key===f.note.key)return drivenHeight(q);
  // The impact solver parks a caught hammer at -20 mm, even when a
  // pedal keeps the course sounding long after the key is up.
  const height=f.live?.get(key)?.hammerPositionM;
  if(height!==undefined&&height!==Math.fround(-.020))return height;
  return f.hammer.get(key)?.u[0]??
    (held?-.047+.027*clamp(q/.007,0,1):drivenHeight(q,f.key.get(key)?.launchY));
}
export function hammerTip(f:Frame,c:Course){
  const u=f.hammer.get(c.key)?.u;
  const y=crownHeight(f,c.key,travel(f,c.key),sinceEscape(f,c.key)>=0);
  if(u)for(let i=0;i<c.count;i++){
    if(u[6+i]!>0)return c.crown.clone().add(c.pins[i]!).add(v(0,u[9+i]!));
  }
  const t=crownAngle(y);
  return c.crown.clone().add(v(slide(f),y,R*(1-Math.cos(t))+H*Math.sin(t)));
}

// The strip is pressed around a wooden core then sliced into individual
// heads. Keep the long straight cut through the cheek, turn the short
// edges in, and put the apex of the wrap exactly at the strike ordinate.
function wrap(detailed:boolean){
  const path=new T.Path();
  path.moveTo(4.8,4.1);
  path.bezierCurveTo(6.5,4.2,10.9,19.5,10.7,27.2);
  path.bezierCurveTo(10.6,34,6,40,0,40);
  path.bezierCurveTo(-6,40,-10.6,34,-10.7,27.2);
  path.bezierCurveTo(-10.9,19.5,-6.5,4.2,-4.8,4.1);
  const outline=path.getPoints(detailed?20:6),n=outline.length;
  const vertices:number[]=[],cells:number[]=[];
  function slice(x:number,k:number){
    const base=vertices.length/3;
    for(let i=0;i<n;i++){
      const p=outline[i]!;
      vertices.push(.001*x,.001*(22+(p.y-22)*k),-R+.001*p.x*k);
      if(base){
        const a=base+i,b=base+(i+1)%n;
        cells.push(a-n,a,b, a-n,b,b-n);
      }
    }
  }
  slice(-5.65,.945);slice(-5.54,.981);
  const across=detailed?88:1;
  for(let i=0;i<=across;i++)slice(5.17*(2*i/across-1),1);
  slice(5.54,.981);slice(5.65,.945);
  const end=vertices.length/3-n;
  for(const j of [0,end]){
    const centre=vertices.length/3;
    vertices.push(j?.00565:-.00565,.022,-R);
    for(let i=0;i<n;i++){
      const a=j+i,b=j+(i+1)%n;
      if(j)cells.push(centre,b,a);else cells.push(centre,a,b);
    }
  }
  const shape=new T.BufferGeometry();
  shape.setIndex(cells);
  shape.setAttribute("position",new T.Float32BufferAttribute(vertices,3));
  shape.computeVertexNormals();
  return shape;
}

// Only the measured string ordinates constrain the face. Interpolation
// between the contact lines is illustrative and never fed back.
function feltFace(parent:T.Group,m:Finishes){
  const shape=wrap(true);
  const pos=shape.getAttribute("position") as T.BufferAttribute;
  pos.setUsage(T.DynamicDrawUsage);
  const xyz=pos.clone();
  const face=mesh(parent,shape,m.crown);face.frustumCulled=false;
  function update(c:Course,pivot:T.Vector3,angle:number,shift:number,u?:Float32Array){
    face.position.copy(pivot);face.rotation.x=angle;
    const sin=Math.sin(angle),cos=Math.cos(angle);
    const r=c.radius;
    for(let i=0;i<pos.count;i++){
      const x=xyz.getX(i),z=xyz.getZ(i);
      let y=xyz.getY(i);
      if(u&&y>.032){
        const dz=R+sin*y+cos*z;
        for(let j=0;j<c.count;j++){
          const pin=c.pins[j]!;
          const d=(x+shift-pin.x)*c.lateral.x+(dz-pin.z)*c.lateral.z;
          if(Math.abs(d)>=r)continue;
          const underside=u[9+j]!+r-Math.sqrt(r*r-d*d);
          y=Math.min(y,(H+underside+sin*z)/cos);
        }
      }
      pos.setXYZ(i,x,y,z);
    }
    pos.needsUpdate=true;shape.computeVertexNormals();
  }
  return {face,update};
}

// Side profiles in millimetres, extruded across a single action centre.
function cheek(p:T.Group,m:T.Material,s:T.Shape,width:number,z=0,edge=.16,x=0){
  s.closePath();
  const geo=new T.ExtrudeGeometry(s,{depth:width-2*edge,steps:1,curveSegments:10,
    bevelThickness:edge,bevelSize:edge,bevelSegments:2});
  geo.rotateY(Math.PI/2);geo.translate(edge-width/2,0,0);
  geo.scale(.001,.001,.001);geo.translate(x,0,z);
  mesh(p,geo,m);
}
function axle(g:T.Group,mat:T.Material,y:number,z:number,half:number,r:number){
  peg(g,mat,v(-half,y,z),v(half,y,z),r,r,20);
}

function makeHammer(p:T.Group,m:Finishes){
  // At the string plane the shank is horizontal. These are the 86 mm
  // lever and 40 mm crown offset used for the reflected inertia.
  peg(p,m.maple,v(0,0,.003),v(0,0,-.092),.00365,.0029,18);
  box(p,m.maple,0,0,-.002,.007,.0078,.012,.0016);
  axle(p,m.steel,0,0,.0064,.0012);
  box(p,m.maple,0,-.002,-.022,.008,.005,.003,.0005);
  axle(p,m.crown,-.004,-.022,.0047,.0057);
  axle(p,m.walnut,-.004,-.022,.00482,.00375);
  const under=new T.Shape();
  under.moveTo(-4.4,4.6);
  under.bezierCurveTo(-5.8,11.4,-8.1,20,-7.5,25.5);
  under.bezierCurveTo(-7,30.4,-3.6,32.6,0,32.6);
  under.bezierCurveTo(5,32.6,7.4,29.6,7.4,24.2);
  under.bezierCurveTo(7.5,19,5.1,9.7,4.5,4.6);
  cheek(p,m.felt,under,11.46,-R,.07);
  const wood=new T.Shape();
  wood.moveTo(-4.5,-4.4);
  wood.bezierCurveTo(-4.7,6,-5.9,21,-5.3,24.4);
  wood.bezierCurveTo(-4.6,29.9,4.5,30.3,5.1,24.3);
  wood.bezierCurveTo(5.4,19,4.2,4.5,4.5,0);
  wood.quadraticCurveTo(4.6,-6,2.2,-12.4);
  wood.lineTo(-.2,-12.4);
  wood.quadraticCurveTo(-3.8,-9.5,-4.5,-4.4);
  cheek(p,m.maple,wood,11.64,-R,.09);
  axle(p,m.walnut,0,-R,.00593,.00299);
  axle(p,m.maple,0,-R,.006,.00267);
  // The staple goes through the folded skirt, below the playing surface.
  for(const side of [-1,1]){
    const a=v(.0037*side,.0105,-R+.0076);
    peg(p,m.bronze,a,a.clone().add(v(0,0,-.0152)),.0004);
  }
}

const rear=.055,drop=.041,whipLength=.038,jackLength=.0211,roller=.0057;
function makeWippen(p:T.Group,m:Finishes){
  // The repetition centre, heel and jack all ride on this member.
  const body=new T.Shape();
  body.moveTo(3,2.8);body.lineTo(-13,2.2);body.lineTo(-22,3.6);
  body.lineTo(-39,2.8);body.lineTo(-41,-2.6);
  body.quadraticCurveTo(-24,-3.5,3,-2.7);
  cheek(p,m.maple,body,8);
  axle(p,m.brass,0,0,.0062,.0011);
  box(p,m.maple,0,.007,.016,.0075,.012,.006,.00075);
  axle(p,m.steel,.012,.016,.0056,.001);
  // Bent repetition spring and two coils around the stem.
  for(const side of [-1,1]){
    const a=v(side*.0032,.004,.009);
    peg(p,m.bronze,a,v(side*.0032,.011,.016),.00036);
    peg(p,m.bronze,a,v(side*.0032,.007,.036),.00036);
  }
  peg(p,m.brass,v(0,.002,.008),v(0,.013,.008),.00076);
  bead(p,m.felt,v(0,.012,.008),.0023,.0014,.0025);
}
function makeRepetition(p:T.Group,m:Finishes){
  bar(p,m.maple,v(0,-.003,-.010),v(0,.004,.016),.0087,.0034,.0006);
  for(const s of [-1,1])
    bar(p,m.maple,v(.00385*s,.0038,.014),v(.00385*s,.008,.033),.0019,.0035,.00046);
  box(p,m.maple,0,.008,.033,.0095,.0036,.003,.00052);
  box(p,m.forest,0,.0054,.014,.008,.001,.005,.00028);
}
function makeJack(p:T.Group,m:Finishes){
  // The hard tip covers the end of the stem.
  box(p,m.maple,0,jackLength*.5-.0001,0,.0052,jackLength-.0002,.0042,.00065);
  axle(p,m.steel,0,0,.00565,.0011);
  box(p,m.maple,0,.0016,.0075,.0052,.0045,.019,.0008);
  box(p,m.felt,0,.0042,.015,.0054,.0015,.0044,.0005);
  box(p,m.walnut,0,jackLength-.00065,0,.00535,.0013,.00435,.00046);
}

// Close the wippen / jack triangle to the underside of the knuckle while
// it is driven. At let-off the jack toes meet the regulating buttons and
// swing clear. The roller then follows the measured free flight alone.
function underKnuckle(q:number,launchY?:number){
  const t=crownAngle(drivenHeight(q,launchY)),c=Math.cos(t),s=Math.sin(t);
  const y=drop-.004*c+.022*s,z=rear-.004*s-.022*c;
  const len=Math.hypot(y,z),reach=jackLength+roller;
  const bend=Math.atan2(y,z)-Math.acos(clamp(
    (len*len+whipLength**2-reach**2)/(2*len*whipLength),-1,1));
  return {bend,y,z};
}
const escapeBend=underKnuckle(.0088).bend,escapeTilt=angle(.0088);
const cushion=.010025,capRadius=.0022;
// Horizontal distance from the wippen pivot to the raised capstan.
// The hammer line follows the scale, so each key has a different arm.
// Seat the domed screw against the heel at rest and at escapement.
function capstan(c:Course){
  const y=c.crown.y-H-drop,z=c.crown.z+BALANCE+R-rear;
  const b=escapeBend,t=b+escapeTilt,h=cushion+capRadius;
  return ((y-h)*Math.cos(t)-y*Math.cos(b)+z*(Math.sin(b)-Math.sin(t))+h)/Math.sin(t);
}
function drive(c:Course,q:number,flightSamples:number,launchY?:number){
  const {y,z,bend:driven}=underKnuckle(q,launchY);
  const arm=capstan(c);
  const u=c.crown.y-H-drop,w=c.crown.z+BALANCE+R-rear;
  const t=angle(q),co=Math.cos(t),si=Math.sin(t),h=cushion+capRadius;
  const a=(u-h)*co-(w+arm)*si-u,b=(w+arm)*co+(u-h)*si-w;
  let bend=driven;
  if(q>.0088){
    // Past let-off the key keeps lifting the wippen under the free roller.
    const release=clamp((q-.0088)/.0012,0,1);
    bend=Math.atan2(a,b)+Math.asin(h/Math.hypot(a,b))+(driven-escapeBend)*(1-release);
  }
  const tipY=whipLength*Math.sin(bend),tipZ=whipLength*Math.cos(bend);
  const align=Math.atan2(z-tipZ,y-tipY);
  // The regulating button is a kinematic detail. Continue the toe
  // rotation for the first 1.5 ms of flight and reset as the key rises.
  const progress=clamp(flightSamples/72,0,1);
  const slip=progress*progress*(3-2*progress)*clamp((q-.003)/.0058,0,1);
  const compression=clamp(h+a*Math.cos(bend)-b*Math.sin(bend),0,.002);
  return {bend,arm,compression,tipY,tipZ,jack:align+(.64-align)*slip};
}

export function actionPoints(f:Frame,c:Course){
  const p=f.key.get(c.key);
  const q=travel(f,c.key);
  const d=drive(c,q,sinceEscape(f,c.key),p?.launchY);
  const shift=slide(f),pivot=c.crown.clone().add(v(shift,-H,R));
  const tip=pivot.clone().add(v(0,d.tipY-drop,d.tipZ-rear));
  const jack=tip.add(v(0,.017*Math.cos(d.jack),.017*Math.sin(d.jack)));
  const heel=pivot.clone().add(v(0,-drop+d.arm*Math.sin(d.bend),-rear+d.arm*Math.cos(d.bend)));
  const check=c.crown.clone().add(v(shift,-H-.044-(c.crown.z+BALANCE-.0046)*q/TOUCH,-.0046));
  return {pivot,jack,heel,check};
}
// The silent lead starts on the speaking wire's centreline, then runs
// tangent to the first turn. Aim the treble rows square to the keyboard
// and the shorter bass rows along the oblique strings. Row spacings and
// inclinations are a reconstruction constrained by adjacent pin clearance.
const pinRadius=.00335;
function lead(c:Course,i:number){
  const bass=c.count<3;
  // The rows of pins run from the left, the strings from the right.
  const row=c.count-1-i;
  // The first notes of the tenor start nearest the keyboard. Their
  // leads are shorter, so that the last pin still stands in the iron.
  const room=bass?0:Math.min(0,-.291-c.start.z);
  const distance=(bass?.017+.011*row:.054+.012*row)+room;
  const fan=bass?(c.count===1?0:.0065+.0015*row):.0019*(1-row)-.00025;
  const a=c.start.clone().add(c.pins[i]!);a.y+=c.radius;
  const travel=bass?c.along.clone().negate():v(0,0,1);
  const lateral=bass?c.lateral:v(1);
  const b=a.clone().addScaledVector(travel,distance).addScaledVector(lateral,fan);
  b.y=c.start.y-.0032;
  const normal=lateral.clone().multiplyScalar(distance).addScaledVector(travel,-fan).normalize();
  const centre=b.clone().addScaledVector(normal,-pinRadius-c.core);
  return {a,b,centre,heading:-Math.atan2(normal.z,normal.x)};
}

function bearings(bank:T.Group,levers:T.Group,m:Finishes,keys:Course[]){
  const count=keys.reduce((n,c)=>n+c.count,0);
  const pins=repeat(bank,count,p=>{
    peg(p,m.steel,v(0,-.023),v(0,.009),pinRadius,pinRadius,20);
    peg(p,m.steel,v(0,.009),v(0,.010),pinRadius,.00295,16);
    box(p,m.steel,0,.013,0,.0049,.007,.0049,.00038);
    peg(p,m.bronze,v(0,-.013),v(0,-.0118),.0049,.0045,16);
  });
  const wind=new T.CatmullRomCurve3(Array.from({length:61},(_,i)=>{
    const a=i*Math.PI/10,r=pinRadius+.0005;
    return v(r*Math.cos(a),-.00005*i,r*Math.sin(a));
  }));
  function instanced(shape:T.BufferGeometry,mat:T.Material){
    const mesh=new T.InstancedMesh(shape,mat,count);
    mesh.frustumCulled=false;mesh.castShadow=mesh.receiveShadow=true;
    bank.add(mesh);return mesh;
  }
  const turns=instanced(new T.TubeGeometry(wind,60,.0005,7),m.steel);
  const wires=instanced(new T.CylinderGeometry(1,1,1,10),m.steel);
  const part=new T.Object3D();
  const courses=keys.map(c=>c.pins.map((_,i)=>lead(c,i)));
  const capo=repeat(bank,keys.length,p=>{
    // Rounded underside touching the top of the three strings.
    axle(p,m.brass,.002,0,.0064,.002);
    box(p,m.plate,0,.006,.004,.0128,.006,.012,.0012);
    const arch=new T.Shape();
    arch.moveTo(-1.7,6);arch.lineTo(-2.6,-7);
    arch.quadraticCurveTo(-2.6,-9,-4,-11);arch.lineTo(-12,-21);
    arch.lineTo(-17,-21);arch.lineTo(-6.6,-8.6);
    arch.quadraticCurveTo(-5.4,-7,-5.4,-5);arch.lineTo(-4.7,6);
    for(const side of [-1,1])cheek(p,m.plate,arch,1.44,0,.11,.00565*side);
  });
  const agraffe=repeat(bank,keys.length,p=>{
    box(p,m.brass,0,-.002,0,.0116,.004,.0048,.0008);
    bar(p,m.brass,v(0,-.003,0),v(0,-.014,.012),.006,.006,.001);
    peg(p,m.brass,v(0,-.021,.013),v(0,-.012,.013),.0032,.0032,16);
  });
  const crown=repeat(bank,keys.length,p=>box(p,m.brass,0,.001,0,.0116,.002,.0048,.0008));
  const eyes=instanced(new T.BoxGeometry(.0011,1,.0044),m.brass);
  // Small sections of pin plate and bridge cap travel with the cutaway.
  const block=assemble(levers,p=>{
    box(p,m.maple,0,-.026,.051,.032,.006,.084,.0008);
    box(p,m.plate,0,-.0195,.051,.032,.007,.084,.0008);
  });
  const bridge=assemble(levers,p=>{
    box(p,m.maple,0,-.01295,0,.0226,.0181,.0276,.00065);
    box(p,m.walnut,0,-.002,0,.023,.0038,.028,.00054);
  });
  let previous:number|undefined=-1;
  return (solo?:number)=>{
    if(previous===solo)return;
    previous=solo;
    let n=0,edge=0,brass=0,walls=0;
    for(const [j,c] of keys.entries()){
      if(solo!==undefined&&j!==solo)continue;
      const yaw=-Math.asin(c.along.x);
      if(solo!==undefined){
        bridge.position.copy(c.end);bridge.rotation.y=yaw;
        block.position.copy(c.start);block.rotation.y=c.count<3?yaw:0;
      }
      const top=c.start.clone().add(v(0,2*c.radius));
      if(c.key>=75)capo.put(edge++,top,0,undefined,yaw);
      else{
        agraffe.put(brass,c.start,0,undefined,yaw);
        crown.put(brass++,top,0,undefined,yaw);
        for(let w=0;w<=c.count;w++){
          const x=w===0?-.0052:w===c.count?.0052:(w-c.count/2)*.00324;
          part.position.copy(c.start).addScaledVector(c.lateral,x);
          part.position.y+=c.radius;
          part.rotation.set(0,yaw,0);
          part.scale.set(1,2*c.radius+.0005,1);part.updateMatrix();
          eyes.setMatrixAt(walls++,part.matrix);
        }
      }
      for(const {a,b,centre,heading} of courses[j]!){
        pins.put(n,centre,0,undefined,heading);
        part.position.copy(centre);part.rotation.set(0,heading,0);
        const r=(pinRadius+c.core)/(pinRadius+.0005);
        part.scale.set(r,c.core/.0005,r);part.updateMatrix();
        turns.setMatrixAt(n,part.matrix);
        part.position.lerpVectors(a,b,.5);
        part.quaternion.setFromUnitVectors(v(0,1),b.clone().sub(a).normalize());
        part.scale.set(c.core,a.distanceTo(b),c.core);part.updateMatrix();
        wires.setMatrixAt(n++,part.matrix);
      }
    }
    agraffe.done(brass);crown.done(brass);capo.done(edge);pins.done(n);
    for(const batch of [turns,wires,eyes]){
      batch.count=batch===eyes?walls:n;batch.visible=batch.count>0;
      batch.instanceMatrix.needsUpdate=true;
    }
  };
}

// The underlever is behind the key stick. Its forward end bears on
// the key-end felt. The damper wire slides in a fixed guide bushing.
const flangeY=-.022, pickup=.0045, leverRatio=4/7;
function tailHeight(c:Course,q:number){
  const t=angle(q);
  return -.030*Math.cos(t)-(c.crown.z+BALANCE-.031)*Math.sin(t)+.0045;
}
function damperLink(parent:T.Group,m:Finishes){
  const all=group(parent);
  const guide=assemble(all,p=>{
    box(p,m.maple,0,0,-.005,.017,.013,.023,.0009);
    peg(p,m.forest,v(0,-.007),v(0,.007),.0024);
  });
  const block=assemble(all,p=>{
    box(p,m.walnut,0,-.006,-.005,.024,.022,.015,.0011);
    for(const s of [-1,1])box(p,m.maple,s*.0054,.0003,.005,.0026,.0106,.021,.0009);
    axle(p,m.brass,0,.011,.007,.0014);
  });
  const link=group(all);
  box(link,m.maple,0,0,.5,.008,.009,1);
  const flange=assemble(all,p=>{
    box(p,m.maple,0,.007,0,.0087,.016,.010,.0009);
    axle(p,m.steel,0,0,.00473,.0014);
    axle(p,m.brass,.010,0,.0052,.0016);
  });
  const wire=peg(all,m.steel,v(),v(0,1),.00106,.00106,16);
  const axis=v(),rod=v(),tip=v(),root=v();
  function update(c:Course,p?:T.Vector3){
    all.visible=!!p;
    if(!p)return;
    guide.position.copy(p);guide.position.y=c.start.y-.023;
    const lift=p.y-c.start.y-2*c.radius;
    rod.copy(p);rod.y=flangeY+lift;
    flange.position.copy(rod);
    wire.position.copy(p);wire.position.y=(p.y+rod.y+.012)*.5;
    wire.scale.y=p.y-rod.y+.006;
    tip.copy(c.crown);tip.z-=.031;
    tip.y=tailHeight(c,pickup)+lift/leverRatio;
    root.lerpVectors(tip,rod,1/(1-leverRatio));
    block.position.copy(root);block.position.z-=.011;
    axis.subVectors(tip,root);
    link.position.copy(root);link.scale.z=axis.length();
    link.quaternion.setFromUnitVectors(v(0,0,1),axis.normalize());
  }
  return update;
}

// Rest and key return are a kinematic drawing of the lumped transfer.
// The key, free hammer, backcheck and damper command use measured samples.
export function action(parent:T.Group,m:Finishes,keys:Course[]){
  const tops=group(parent),levers=group(parent),bank=group(parent),damper=group(parent);
  // The key frame slides with all it carries. The strings' bearings, the
  // dampers and their underlevers stay with the plate and the case.
  const frame=group(levers),stack=group(bank);
  const keyboard=keytops(tops,m,keys);
  const bear=bearings(bank,levers,m,keys),lift=damperLink(levers,m);
  const frontRail=assemble(frame,g=>{
    box(g,m.maple,0,-.049,0,.030,.017,.038,.001);
    peg(g,m.forest,v(0,-.0405),v(0,-.038),.008,.008,20);
    peg(g,m.steel,v(0,-.04),v(0,-.015),.00158);
  });
  // Keep the two bearings when sectioning the action to a single key.
  const balanceRail=assemble(frame,g=>{
    box(g,m.maple,0,-.049,0,.032,.017,.054,.002);
    box(g,m.forest,0,-.039,0,.028,.005,.018,.001);
    peg(g,m.brass,v(0,-.05),v(0,-.001),.00174);
    peg(g,m.felt,v(0,-.04),v(0,-.034),.0059);
  });
  const flange=assemble(frame,g=>{
    box(g,m.maple,0,-.006,.012,.011,.018,.018,.0014);
    for(const s of [-1,1])box(g,m.maple,s*.0049,0,.003,.0024,.009,.015,.001);
    peg(g,m.brass,v(0,.005,.014),v(0,-.011,.014),.002);
    box(g,m.walnut,0,-.018,.013,.034,.012,.022,.0015);
    peg(g,m.brass,v(0,-.012,.006),v(0,-.023,-.001),.001);
    axle(g,m.maple,-.022,-.001,.0045,.0025);
    box(g,m.felt,0,-.024,-.001,.007,.001,.005,.00036);
    for(const side of [-1,1]){
      const x=side*.00517;
      bar(g,m.maple,v(x,-.032,-rear+.011),v(x,-drop,-rear-.002),.00195,.006,.0006);
    }
    box(g,m.walnut,-.010,-.029,-rear+.011,.015,.007,.013,.0013);
    peg(g,m.brass,v(-.006,-.024,-rear+.01),v(-.006,-.034,-rear+.01),.0014);
    // Section through the bracket on the far side of the moving parts.
    bar(g,m.walnut,v(-.013,-.018,.013),v(-.013,-.029,-rear+.012),.004,.006,.0007);
  });
  // Only the section exposes a keystick. Re-use a single stick, bored
  // for the balance pin, with the backcheck and capstan seated on it.
  // A tapered dogleg runs between the key and the action centre. Form
  // that skew in the horizontal plane so the top stays level.
  const arm=group(frame),tail=group(arm);
  const fore=box(arm,m.maple,0,0,0,.010,.023,.101,.00065);
  const beam=box(arm,m.maple,0,0,0,.010,.019,.180,.00068);
  function span(part:T.Mesh,a:T.Vector3,b:T.Vector3,len:number){
    part.position.lerpVectors(a,b,.5);
    const d=b.clone().sub(a);
    part.rotation.set(-Math.atan2(d.y,Math.hypot(d.x,d.z)),Math.atan2(d.x,d.z),0,"YXZ");
    part.scale.z=d.length()/len;
  }
  assemble(arm,p=>{
    for(const s of [-1,1]){
      box(p,m.maple,.0038*s,-.010,0,.0027,.009,.028,.00048);
      box(p,m.felt,.0022*s,-.006,0,.0008,.005,.010,.00025);
      box(p,m.maple,0,-.010,.010*s,.009,.009,.008,.00065);
    }
  });
  assemble(tail,p=>{
    box(p,m.maple,0,-.043,.017,.010,.018,.112,.0006);
    box(p,m.forest,0,-.032,-.031,.010,.004,.016,.0006);
  });
  const socket=peg(tail,m.brass,v(0,-.036),v(0,-.031),.0032,.0027,18);
  const capRod=peg(tail,m.brass,v(),v(0,.01),.00185,.00185,18);
  const head=assemble(tail,p=>{
    peg(p,m.brass,v(0,-.006),v(),.00255,.0032,24);
    axle(p,m.dark,-.0038,0,.00287,.00073);
    bead(p,m.brass,v(),.0035,capRadius,capRadius,24);
  });
  const stem=peg(tail,m.steel,v(),v(0,.01),.00144,.00144,18);
  const check=assemble(tail,p=>{
    const stop=box(p,m.maple,0,0,0,.010,.014,.008,.0015);
    const pad=box(p,m.felt,0,0,.0045,.010,.013,.0025,.00065);
    stop.rotation.x=pad.rotation.x=-.505;
  });
  function seat(rod:T.Mesh,to:T.Group,y:number,z:number,from:number){
    const a=v(0,-.036,from),b=v(0,y,z);
    to.position.copy(b);
    rod.position.lerpVectors(a,b,.5);
    rod.scale.y=a.distanceTo(b)/.01;
    rod.quaternion.setFromUnitVectors(v(0,1),b.sub(a).normalize());
  }
  function setStick(c:Course,i:number){
    const a=keys[i-1],b=keys[i+1];
    const left=a?.ebony?a.x-c.x+.006:-.0113,right=b?.ebony?b.x-c.x-.006:.0113;
    const cx=c.ebony?0:(left+right)/2,dx=c.crown.x-c.x;
    const z=c.crown.z+BALANCE;
    arm.position.set(c.x,0,-BALANCE);
    tail.position.set(dx,0,z);
    span(fore,v(0,-.023,-.005),v(cx,-.016,.096),.101);
    span(beam,v(dx,-.043,z+.069),v(0,-.023,.006),.180);
    const station=R-rear+capstan(c);
    socket.position.z=station;
    seat(capRod,head,c.crown.y-H-drop-cushion-capRadius,station,station);
    seat(stem,check,c.crown.y-H-.044,-.0046,-.018);
  }
  const heads=repeat(stack,88,p=>makeHammer(p,m));
  const faces=repeat(stack,88,p=>mesh(p,wrap(false),m.crown));
  const detail=feltFace(stack,m);
  const whip=repeat(stack,1,p=>makeWippen(p,m));
  const heel=group(frame);
  box(heel,m.maple,0,-.0051,0,.0079,.0053,.012,.0007);
  const pad=box(heel,m.crown,0,-.0088,0,.0078,.00245,.013,.00075);
  const jacks=repeat(stack,1,p=>makeJack(p,m));
  const repetition=repeat(stack,1,p=>makeRepetition(p,m));
  // The wire spans the distance from its head to the underlever. The
  // bass string plane is higher, so it needs correspondingly longer wires.
  const lifts=keys.filter(c=>c.key<=88).map(c=>{
    const w=Math.min(.040,.08*c.length);
    // Bring the lighter treble heads forward with their shorter felt.
    // The wires must pass in front of the soundboard's sloping edge, and
    // between the courses. Three wound strings leave the narrowest gap.
    const position=c.start.clone().lerp(c.end,c.strike+(.033+.3*w)/c.length);
    const rod=position.clone().addScaledVector(c.along,w/2-.003).addScaledVector(c.lateral,c.count>2&&c.key<41?.0062:.005);
    return {position,rod,w,yaw:-Math.asin(c.along.x),rest:tailHeight(c,pickup)};
  });
  const caps=repeat(damper,lifts.length,p=>box(p,m.ebony,0,.013,0,.010,.012,.046,.002));
  const pads=repeat(damper,lifts.length,p=>box(p,m.crown,0,.004,0,.009,.008,.040,.0007));
  const rods=repeat(damper,lifts.length,p=>peg(p,m.steel,v(),v(0,0,1),.00106,.00106,16));
  const toes=repeat(damper,lifts.length,p=>{
    peg(p,m.brass,v(0,.007),v(0,-.004),.0023);
    box(p,m.walnut,0,.003,0,.007,.014,.009,.00065);
  });
  const pivots=keys.map(c=>c.crown.clone().add(v(0,-H,R)));
  // The crossing bass is above the treble. End every rail at the
  // break so none slopes down through the speaking wires.
  const guides=assemble(bank,g=>{
    const centres=lifts.map((s,i)=>s.rod.clone().setY(keys[i]!.start.y-.023));
    for(const [i,a] of centres.entries()){
      peg(g,m.forest,a.clone().add(v(0,-.007)),a.clone().add(v(0,.007)),.00245,.00245,16);
      if(i&&i!==20){
        const b=centres[i-1]!;
        bar(g,m.maple,a,b,.020,.013,0);
        bar(g,m.walnut,a.clone().setY(-.026),b.clone().setY(-.026),.019,.011,0);
      }
    }
  });
  const rail=assemble(stack,g=>{
    for(const [i,p] of pivots.entries()){
      const a=p.clone().add(v(0,-.018,.013));
      if(i&&i!==20)bar(g,m.walnut,a,pivots[i-1]!.clone().add(v(0,-.018,.013)),.022,.012,0);
      box(g,m.maple,p.x,p.y-.006,p.z+.012,.011,.018,.018,.0008);
      for(const s of [-1,1])
        box(g,m.maple,p.x+s*.0049,p.y,p.z+.003,.0024,.009,.015);
    }
  });
  const dip=new Float32Array(88),light=new Float32Array(88);
  const p=v();
  let sectionKey:number|undefined;
  function update(f:Frame,open:boolean,solo?:number){
    levers.visible=open;
    guides.visible=rail.visible=solo===undefined;
    const shift=slide(f);
    tops.position.x=frame.position.x=stack.position.x=shift;
    bear(solo);
    if(solo!==undefined&&solo!==sectionKey){
      const c=keys[solo]!;
      balanceRail.position.set(c.x,0,-BALANCE);
      frontRail.position.set(c.x,0,c.ebony?-.064:-.022);
      flange.position.copy(pivots[solo]!);
      setStick(c,solo);
      sectionKey=solo;
    }
    balanceRail.visible=flange.visible=solo!==undefined;
    detail.face.visible=solo!==undefined;
    let n=0,lifted=0;
    for(let i=0;i<88;i++){
      const c=keys[i]!,press=f.key.get(c.key),fly=f.hammer.get(c.key);
      const q=travel(f,c.key);
      const flight=sinceEscape(f,c.key),held=flight>=0;
      dip[i]=q;
      const live=f.live?.get(c.key);
      light[i]=live?.held?1:clamp((press?.u[4]??0)*.07,0,1);
      const h=lifts[i];
      const cut=solo!==undefined && solo!==i;
      if(h&&!cut){
        const keyLift=Math.max(0,tailHeight(c,q)-h.rest)*leverRatio;
        const travel=f.guides?.[i]??(live && !live.damped ? .010 : Math.max(.010*f.ledger[3]!,keyLift));
        h.rod.y=h.position.y=c.start.y+2*c.radius+travel;
        caps.put(lifted,h.position,0,undefined,h.yaw,(h.w+.006)/.046);
        // The loaded facing expands until it leaves the string. The
        // cap travels with the rod, even during this unloading phase.
        const recovery=f.guides?Math.min(travel,.0008):0;
        p.copy(h.position);p.y-=recovery;
        pads.put(lifted,p,0,undefined,h.yaw,h.w/.040,1+recovery/.008);
        p.copy(h.rod);p.y=flangeY+travel;
        toes.put(lifted,p,0);
        p.y+=.003;
        rods.put(lifted,p,-Math.PI/2,undefined,0,h.rod.y+.009-p.y);
        lifted++;
      }
      if(cut)continue;
      const t=crownAngle(crownHeight(f,c.key,q,held));
      const pivot=pivots[i]!;
      heads.put(n,pivot,t);
      if(solo===undefined)faces.put(n,pivot,t);
      else detail.update(c,pivot,t,shift,fly?.u);
      if(open){
        lift(c,h?.rod);
        arm.rotation.x=angle(q);
        const path=drive(c,q,flight,press?.launchY);
        p.copy(pivot).add(v(0,-drop,-rear));
        whip.put(n,p,-path.bend);
        heel.rotation.x=-path.bend;
        heel.position.copy(p).add(v(0,0,path.arm-.0015).applyQuaternion(heel.quaternion));
        // Kinematic fit of the heel cloth, separate from the solver's
        // measured felt compression at the strings.
        pad.position.y=-.0088+path.compression/2;
        pad.scale.y=1-path.compression/.00245;
        const y=p.y,z=p.z;
        p.y+=path.tipY;p.z+=path.tipZ;
        jacks.put(n,p,path.jack);
        const a=path.bend,co=Math.cos(a),si=Math.sin(a);
        p.y=y+.012*co+.016*si;p.z=z-.012*si+.016*co;
        repetition.put(n,p,-a+(held?clamp(q/.0088,0,1)*.22:0));
      }
      n++;
    }
    heads.done(n);faces.done(solo===undefined?n:0);whip.done(open?n:0);jacks.done(open?n:0);
    repetition.done(open?n:0);
    caps.done(lifted);pads.done(lifted);rods.done(open?0:lifted);toes.done(open?0:lifted);
    keyboard.update(dip,light,solo);
  }
  return {tops,bank,damper,levers,update};
}
