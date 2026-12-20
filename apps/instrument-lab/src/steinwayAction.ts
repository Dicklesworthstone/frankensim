// Lever and action geometry. Key dip and crown motion are two different
// observables. Once the jack leaves the roller the crown follows the free
// hammer solve, including compression, the rebound and the backcheck.
import * as T from "three";
import {assemble, bake, bar, bead, box, group, mesh, peg, section, v, type Finishes} from "./steinwayCraft";
import {clamp, type Frame} from "./steinwayTrace";
import type {Course} from "./steinwayHarp";

export const BALANCE=.246;
export const TOUCH=.226;
export const black=(midi:number)=>[1,3,6,8,10].includes(midi%12);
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
  function put(i:number,p:T.Vector3,rx:number,light?:T.Color,yaw=0,length=1){
    transform.position.copy(p);transform.rotation.set(rx,yaw,0);
    transform.scale.z=length;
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

function keytops(g:T.Group,m:Finishes,keys:Course[]){
  const batches=new Map<string,ReturnType<typeof repeat>>();
  const location=keys.map((c,i)=>{
    const a=keys[i-1],b=keys[i+1];
    const x0=-.01131,x1=.01131;
    const left=a?.ebony?a.x-c.x+.006:x0, right=b?.ebony?b.x-c.x-.006:x1;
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

// Use the same point for the moving label and the top of the rotating
// shank. Away from the flight record the jack and backcheck are kinematic.
function crownHeight(f:Frame,key:number,q:number,held:boolean){
  return f.live?.get(key)?.hammerPositionM??f.hammer.get(key)?.u[0]??
    (held?-.047+.027*clamp(q/.007,0,1):-.047+.045*clamp(q/.0088,0,1));
}
export function hammerTip(f:Frame,c:Course){
  const key=f.key.get(c.key),u=f.hammer.get(c.key)?.u;
  const y=crownHeight(f,c.key,key?.u[2]??0,!!key&&f.sample>=key.note.launch);
  if(u)for(let i=0;i<c.count;i++){
    if(u[6+i]!>0)return c.crown.clone().add(c.pins[i]!).add(v(0,u[9+i]!));
  }
  const t=crownAngle(y);
  return c.crown.clone().add(v(0,y,R*(1-Math.cos(t))+H*Math.sin(t)));
}

// Roll a flat-faced strip of felt around the moulding for the isolated
// hammer. Only the measured string ordinates constrain the face. The
// interpolation between contact lines is illustrative, never fed back.
function feltFace(parent:T.Group,m:Finishes){
  const shape=new T.SphereGeometry(1,80,64);
  shape.rotateZ(Math.PI/2);
  const pos=shape.getAttribute("position") as T.BufferAttribute;
  pos.setUsage(T.DynamicDrawUsage);
  const xyz=pos.clone();
  for(let i=0;i<xyz.count;i++){
    const x=xyz.getX(i),scale=1/Math.sqrt(1e-8+1-x*x);
    const edge=Math.max(0,(Math.abs(x)-.76)/.24);
    const r=scale*Math.sqrt(1-edge*edge);
    xyz.setXYZ(i,x*.00565,.022+.018*r*xyz.getY(i),-R+.0112*r*xyz.getZ(i));
  }
  const face=mesh(parent,shape,m.crown);face.frustumCulled=false;
  function update(c:Course,pivot:T.Vector3,angle:number,u?:Float32Array){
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
          const d=(x-pin.x)*c.lateral.x+(dz-pin.z)*c.lateral.z;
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

function makeHammer(p:T.Group,m:Finishes){
  // At the string plane the shank is horizontal. This is the same
  // 86 mm lever and 40 mm crown offset used for the reflected inertia.
  peg(p,m.maple,v(0,0,.004),v(0,0,-.095),.00365,.0029,14);
  peg(p,m.steel,v(-.0058,0,0),v(.0058,0,0),.0023);
  peg(p,m.maple,v(-.0049,-.004,-.022),v(.0049,-.004,-.022),.0046);
  peg(p,m.crown,v(-.0043,-.004,-.022),v(.0043,-.004,-.022),.0057,.0057,16);
  box(p,m.maple,0,.011,-R,.009,.037,.012,.0025);
  // Pear-shaped felt, with underfelt and a hardwood moulding.
  // Flat cut ends expose the underfelt and moulding on each cheek.
  for(const [finish,width,y,h,w] of [
    [m.felt,.01136,.021,.014,.00875],[m.maple,.01142,.017,.013,.0064],
  ] as const){
    const core=new T.CylinderGeometry(1,1,width,32);
    core.rotateZ(Math.PI/2);core.scale(1,h,w);core.translate(0,y,-R);
    mesh(p,core,finish);
  }
  box(p,m.walnut,0,-.006,-R,.009,.009,.011,.001);
}
function makeJack(p:T.Group,m:Finishes){
  box(p,m.maple,0,.003,-.031,.008,.006,.065,.0007);
  peg(p,m.steel,v(-.005,0,0),v(.005,0,0),.0021);
  box(p,m.maple,0,.012,-.048,.006,.014,.005);
  bar(p,m.maple,v(0,.017,-.049),v(0,.022,-.012),.008,.003);
  bead(p,m.forest,v(0,.021,-.010),.003,.002,.004);
  peg(p,m.brass,v(0,.004,-.063),v(0,.017,-.063),.00115);
  box(p,m.maple,0,.004,-.016,.008,.015,.011,.001);
  box(p,m.crown,0,-.004,-.016,.008,.005,.01,.0007);
}

// Rest and key return are a kinematic drawing of the lumped transfer.
// The key, free hammer, backcheck and damper command use measured samples.
export function action(parent:T.Group,m:Finishes,keys:Course[]){
  const tops=group(parent),levers=group(parent),bank=group(parent),damper=group(parent);
  const keyboard=keytops(tops,m,keys);
  // Keep the two bearings when sectioning the action to a single key.
  const balanceRail=assemble(levers,g=>{
    box(g,m.maple,0,-.049,0,.032,.017,.054,.002);
    box(g,m.forest,0,-.039,0,.028,.005,.018,.001);
    peg(g,m.brass,v(0,-.05),v(0,-.001),.00174);
    peg(g,m.felt,v(0,-.04),v(0,-.034),.0059);
  });
  const flange=assemble(levers,g=>{
    box(g,m.maple,0,-.006,.012,.011,.018,.018,.0014);
    for(const s of [-1,1])box(g,m.maple,s*.0049,0,.003,.0024,.009,.015,.001);
    peg(g,m.brass,v(0,.005,.014),v(0,-.011,.014),.002);
    box(g,m.walnut,0,-.018,.013,.034,.012,.022,.0015);
    box(g,m.maple,0,-.05,.005,.011,.013,.024,.001);
    bar(g,m.walnut,v(0,-.021,.019),v(0,-.05,.014),.011,.008,.001);
  });
  const sticks=keys.map((c,i)=>{
    const a=keys[i-1],b=keys[i+1];
    const left=a?.ebony?a.x-c.x+.006:-.0113, right=b?.ebony?b.x-c.x-.006:.0113;
    const cx=c.ebony?0:(left+right)/2,dx=c.crown.x-c.x;
    const z=c.crown.z+BALANCE;
    const arm=assemble(levers,p=>{
      bar(p,m.maple,v(cx,-.019,.094),v(0,-.023,0),.009,.022,.0005);
      bar(p,m.maple,v(0,-.023,.003),v(dx,-.031,z-.009),.009,.018,.0006);
      const balance=v(dx,-.021,z+.063);
      const jack=balance.clone();jack.y=c.crown.y-H-.046;
      peg(p,m.brass,balance,jack,.0023);
      bead(p,m.brass,jack,.0037,.0019,.0037,8);
      bar(p,m.steel,v(dx,-.028,z+.009),v(dx,c.crown.y-.085,z+.026),.003,.002,0);
      box(p,m.maple,dx,c.crown.y-.084,z+.026,.009,.013,.009,.0015);
      box(p,m.felt,dx,c.crown.y-.081,z+.022,.009,.009,.003,.0008);
    });
    arm.position.set(c.x,0,-BALANCE);
    return arm;
  });
  const heads=repeat(bank,88,p=>makeHammer(p,m));
  const faces=repeat(bank,88,p=>bead(p,m.crown,v(0,.022,-R),.00565,.018,.0112,20));
  const detail=feltFace(bank,m);
  const whip=repeat(bank,88,p=>makeJack(p,m));
  const jacks=repeat(bank,88,p=>{
    box(p,m.maple,0,.012,0,.0058,.026,.005,.0006);
    peg(p,m.brass,v(-.004,0,0),v(.004,0,0),.0014);
    box(p,m.maple,0,.002,.009,.005,.004,.02,.0007);
    box(p,m.felt,0,.025,0,.0055,.002,.004);
  });
  // The three parts translate together but have different lengths. Keep
  // one batch per part, with an unscaled rod at the rear edge of the felt.
  const lifts=keys.filter(c=>c.key<=88).map(c=>{
    const w=Math.min(.040,.08*c.length);
    const position=c.start.clone().lerp(c.end,Math.min(.5,c.strike+.045/c.length));
    const rod=position.clone().addScaledVector(c.along,w/2).addScaledVector(c.lateral,.005);
    return {position,rod,w,yaw:-Math.asin(c.along.x)};
  });
  const caps=repeat(damper,lifts.length,p=>box(p,m.ebony,0,.013,0,.010,.012,.046,.002));
  const pads=repeat(damper,lifts.length,p=>box(p,m.crown,0,.0046,0,.009,.008,.040,.0007));
  const rods=repeat(damper,lifts.length,p=>peg(p,m.steel,v(0,.01),v(0,-.062),.0011));
  const pivots=keys.map(c=>c.crown.clone().add(v(0,-H,R)));
  const dip=new Float32Array(88),light=new Float32Array(88);
  const p=v();
  function update(f:Frame,open:boolean,solo?:number){
    levers.visible=open;
    if(solo!==undefined){
      balanceRail.position.set(keys[solo]!.x,0,-BALANCE);
      flange.position.copy(pivots[solo]!);
    }
    balanceRail.visible=flange.visible=solo!==undefined;
    detail.face.visible=solo!==undefined;
    let n=0,lifted=0;
    for(let i=0;i<88;i++){
      const c=keys[i]!,press=f.key.get(c.key),fly=f.hammer.get(c.key);
      const q=press?.u[2]??0;
      const held=press && f.sample>=press.note.launch;
      dip[i]=q;
      const live=f.live?.get(c.key);
      light[i]=live?.held?1:clamp((press?.u[4]??0)*.07,0,1);
      const h=lifts[i];
      const cut=solo!==undefined && solo!==i;
      if(h&&!cut){
        h.rod.y=h.position.y=c.start.y+2*c.radius+.010*(live?Number(!live.damped):Math.max(f.ledger[3]!,clamp((q-.0045)/.004,0,1)));
        caps.put(lifted,h.position,0,undefined,h.yaw,(h.w+.006)/.046);
        pads.put(lifted,h.position,0,undefined,h.yaw,h.w/.040);
        rods.put(lifted,h.rod,0);
        lifted++;
      }
      const arm=sticks[i]!;
      if(open)arm.visible=!cut;
      if(cut)continue;
      const t=crownAngle(crownHeight(f,c.key,q,!!held));
      const pivot=pivots[i]!;
      heads.put(n,pivot,t);
      if(solo===undefined)faces.put(n,pivot,t);
      else detail.update(c,pivot,t,fly?.u);
      if(open){
        arm.rotation.x=angle(q);
        const bend=clamp(q/.010,0,1);
        p.copy(pivot).add(v(0,-.049,-.005));
        whip.put(n,p,bend*.18-.055);
        p.copy(pivot).add(v(0,-.045+.011*bend,-.022));
        jacks.put(n,p,held?-.42*bend:0);
      }
      n++;
    }
    heads.done(n);faces.done(solo===undefined?n:0);whip.done(open?n:0);jacks.done(open?n:0);
    caps.done(lifted);pads.done(lifted);rods.done(lifted);
    keyboard.update(dip,light,solo);
  }
  return {tops,bank,damper,levers,update};
}
