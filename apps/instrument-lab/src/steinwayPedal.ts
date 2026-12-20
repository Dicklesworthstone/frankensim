// Sustaining foot. The passive heel pivot, metatarsal travel and
// plantar compression use the same anatomical lever as concert_action.
// The leather, leg and internal bone outlines are anatomical context.
import * as T from "three";
import {assemble, bead, box, group, line, loft, material, peg, v, type Finishes} from "./steinwayCraft";
import {oxford} from "./steinwayOxford";
import {baseY,LEVER,PEDAL_AXIS,PEDAL_X} from "./steinwayCabinet";
import {clamp,type Frame} from "./steinwayTrace";
import type {Layer} from "./steinwayAnatomy";

const reach=.182,heel=baseY+.032;
const rise=PEDAL_AXIS.y+.011+.011-heel;
const rear=PEDAL_AXIS.z+LEVER+reach;

export function plantar(dip:number){
  const r=Math.hypot(rise,reach);
  return Math.asin(clamp((rise-dip)/r,-1,1))-Math.atan2(rise,reach);
}

// Unloaded foot frame. Distances along the last are measured towards
// the toes. The plantar pad sits 11 mm below the metatarsal heads.
const ball=Math.sqrt(reach**2+rise**2-.021**2);
const raised=Math.atan2(rise,reach)+Math.atan2(.021,ball);
const ankle=v(0,.038,-.023),lateral=v(1),vertical=v(0,1);

function footBones(foot:T.Group){
  const bone=material(0xead7b0,.51),joint=material(0xa9cfca,.57);
  const strap=material(0xd7a85c),fascia=material(0xf0d2a6);
  const extension=material(0x65b7b4),flexion=material(0xcf6948);
  const skeleton=group(foot),soft=group(skeleton);
  // Metatarsal axes diverge in the transverse arch. The first ray
  // bears two sesamoids and has only two phalanges.
  const rays=[[-.025,.009,.112,-.032,-.009,.194,.0086,.034,.026],
              [-.009,.012,.108,-.01,-.010,ball,.0063,.027,.016,.012],
              [.006,.008,.108,.008,-.010,.195,.0059,.025,.015,.011],
              [.019,.004,.101,.024,-.011,.187,.0057,.023,.013,.011],
              [.032,-.002,.092,.038,-.011,.176,.0054,.020,.011,.01]] as const;
  function shaft(g:T.Group,a:T.Vector3,b:T.Vector3,r:number,h:number){
    const axis=b.clone().sub(a).normalize();
    const normal=axis.clone().cross(lateral).normalize(),side=normal.clone().cross(axis);
    const profile=[[0,.17],[.02,1.04],[.075,1.21],[.155,1.06],[.26,.85],
      [.58,.69],[.78,.74],[.88,1.01],[.94,1.14],[.982,.96],[1,.18]] as const;
    const link=loft(g,bone,profile.length,28);
    profile.forEach(([q,w],j)=>{
      const p=a.clone().lerp(b,q);
      p.y+=h*Math.sin(Math.PI*q);
      link.ring(j,p,side,normal,r*w,r*w*1.08);
    });
    link.finish();
    bead(g,joint,b,r*.98,r,.00185,20);
  }
  const toes=rays.map(([x,y,z,tx,ty,tz,r,...lengths])=>{
    const tail=v(x,y,-z),head=v(tx,ty,-tz);
    const points=[head];let u=tz;
    for(const length of lengths){
      u+=length+.0015;
      points.push(v(tx-.09*(u-tz),ty+.035*(u-tz),-u));
    }
    return {tail,head,r,points};
  });
  assemble(skeleton,g=>{
    // Articular blocks. The talar dome sits under the tibial plafond,
    // the calcaneal tuber projects back to the Achilles insertion.
    function block(x:number,h:number,z:number,w:number,b:number,d:number,pitch:number,yaw=0){
      const o=box(g,bone,x,h,-z,w,b,d,Math.min(w,b,d)*.36);
      o.rotation.set(pitch,yaw,0);return o;
    }
    block(.003,.004,.012,.038,.037,.072,.18,.055); // calcaneus
    block(-.003,.023,.039,.04,.031,.049,-.27,.20); // talus
    bead(g,joint,ankle,.019,.0046,.017,24);
    block(-.012,.014,.068,.042,.025,.021,-.19,.17); // navicular
    block(.022,.003,.067,.026,.023,.042,.09,-.235); // cuboid
    for(const [x,y,z,w] of [[-.025,.01,.093,.019],[-.008,.016,.09,.014],[.007,.012,.092,.016]] as const)
      block(x,y,z,w,.022,.026,-.12,x*5); // three cuneiforms
    for(const {tail,head,r,points} of toes){
      shaft(g,tail,head,r,.005);
      for(let i=1;i<points.length;i++){
        const a=points[i-1]!.clone().add(v(0,0,-.002));
        shaft(g,a,points[i]!,r*(.86-.07*i),.00065);
      }
    }
    for(const dx of [-.004,.004])bead(g,bone,v(-.032+dx,-.018,-.187),.0038,.0034,.006,16);
  });
  assemble(soft,g=>{
    for(const sign of [-1,1]){
      const side=.017*sign;
      line(g,strap,[v(side,.039,-.03),v(side*1.29,.023,-.041),v(side,.009,-.057)],.00235);
      line(g,strap,[v(side,.039,-.03),v(side*1.28,.016,-.022),v(side,.004,-.012)],.00255);
    }
    for(const [j,{tail,head,r,points}] of toes.entries()){
      const top=points.map(p=>p.clone().add(v(0,r*1.12)));
      const under=points.map(p=>p.clone().add(v(0,-r)));
      const base=v(.006,-.009,.011);
      line(g,fascia,[base,tail.clone().add(v(0,-.015)),under[0]!],.0024);
      line(g,extension,[v(.002,.049,-.059),tail.clone().add(v(0,.016)),...top],.00135);
      line(g,flexion,[v(-.023,.016,-.028),tail.clone().add(v(0,-.011)),...under],.00146);
      if(j)line(g,strap,[head,toes[j-1]!.head],.0026);
      for(const p of points.slice(0,-1))for(const k of [-1,1]){
        const f=p.clone().add(v(1.06*k*r));
        line(g,strap,[f.clone().add(v(0,0,.007)),f,f.clone().add(v(0,0,-.006))],.0013,6);
      }
    }
  });
  return {skeleton,soft,bone,joint,toes};
}

// Outline the foot in the same calcaneus frame as the skeleton. The
// medial longitudinal arch lifts the sole locally, the transverse arch
// raises the instep. Keep the individual nails on the distal phalanges.
function surface(foot:T.Group,leg:T.Group,toes:ReturnType<typeof footBones>["toes"]){
  const flesh=material(0xd59376,.59),nail=material(0xeeb29d,.35),edge=material(0xf7d0b5,.44);
  const fore=assemble(foot,g=>{
    for(const [j,{head,points}] of toes.entries()){
      const end=points[points.length-1]!;
      const r=[.0124,.0092,.0084,.0078,.0072][j]!;
      const run=end.clone().sub(head);
      const axis=run.clone().normalize(),x=vertical.clone().cross(axis).normalize(),y=axis.clone().cross(x);
      const q=[[0,.37],[.12,.85],[.34,.97],[.49,.86],[.58,.98],[.66,.92],
        [.72,.87],[.8,.94],[.89,1],[.96,.97],[1.04,.84],[1.095,.56],[1.12,.21],[1.124,.01]] as const;
      const toe=loft(g,flesh,q.length,32);
      for(const [i,[s,w]] of q.entries()){
        const p=head.clone().addScaledVector(run,s);
        p.y+=.002*Math.sin(Math.PI*s)-.001;
        toe.ring(i,p,x,y,r*w,1.06*r*w);
      }
      toe.finish();
      const p=head.clone().addScaledVector(run,.925).addScaledVector(y,r*.908);
      const nailPlate=bead(g,nail,p,r*.67,.00175,r*.68,24);
      nailPlate.rotation.set(-.103,.089,0);
      const margin=bead(g,edge,p.clone().addScaledVector(axis,r*.59).addScaledVector(y,-.00065),
        r*.53,.0012,r*.102,24);
      margin.rotation.y=.089;
    }
  });
  // One continuous envelope around shin, heel and instep. A section
  // connects its posterior (plantar) and anterior (dorsal) limits. Sweep
  // it around the ankle instead of joining two intersecting tubes.
  const shaft=[
    [460,2,2,6],[452,34,30,4],[430,47,47,0],[405,51,54,-2],[370,48,51,2],
    [320,43,47,3],[280,44,53,7],[246,47,58,12],[216,46,56,14],[178,43,53,12],
    [128,37,43,9],[84,31,35,6],[50,27,33,5],[40,26,32,4],[32,25.5,32,3]
  ] as const;
  // heel-to-toe coordinate and height at each limit, then centre
  // offset and half-width. Units here are mm.
  const steps=[
    [-23,41,57,62,0,26],[-25,32,62,59,0,27],[-27,24,66,56,0,29],
    [-30,15,70,53,0,30],[-32,7,75,50,0,30],[-32,-3,79,48,0,29],
    [-30,-12,83,46,0,28],[-26,-19,87,44,0,28],[-19,-26,91,42,1,29],
    [-10,-30.4,96,40,2,29],[0,-32,101,38,3,30],[12,-31,106,36,4,31],
    [29,-26,112,34,5,31],[49,-22,118,32,6,32],[72,-19,124,30,7,33],
    [91,-17,130,27,7,34],[109,-18,136,25,7,36],[126,-21,143,23,6,39],
    [143,-25,151,21,5,42],[158,-29,161,19,4,45],[172,-31,173,17,3,48],
    [184,-32,184,15,1,49],[194,-31.5,194,13,0,49],[202,-29,202,10,-1,47],
    [209,-25,209,6,-3,42],[214,-21,214,2,-5,35],[218,-18,218,-3,-8,27],
    [221,-15,221,-6,-10,17],[222,-11,222,-10,-12,.3]
  ] as const;
  const count=shaft.length+steps.length,n=64;
  const shell=loft(foot,flesh,count,n);
  const points=shell.item.geometry.getAttribute("position");
  const stations=Array.from({length:count},()=>({back:v(),front:v(),x:0,w:0}));
  const transform=new T.Matrix4(),up=v(),across=v(),p=v(),down=v(),centre=v();
  let lastAngle=NaN,lastDepth=NaN;
  return (show:boolean,depth:number)=>{
    fore.visible=shell.item.visible=show;
    if(!show||(lastAngle===foot.rotation.x&&lastDepth===depth))return;
    lastAngle=foot.rotation.x;lastDepth=depth;
    leg.updateWorldMatrix(true,false);foot.updateWorldMatrix(true,false);
    transform.copy(foot.matrixWorld).invert().multiply(leg.matrixWorld);
    shaft.forEach(([height,width,r,z],i)=>{
      const a=stations[i]!;
      a.back.set(0,height,z+r).multiplyScalar(.001).applyMatrix4(transform);
      a.front.set(0,height,z-r).multiplyScalar(.001).applyMatrix4(transform);
      a.x=0;a.w=.001*width;
    });
    steps.forEach(([z0,h0,z1,h1,x,w],i)=>{
      const a=stations[i+shaft.length]!,t=stations[shaft.length-1]!;
      a.back.set(0,h0,-z0).multiplyScalar(.001);
      a.front.set(0,h1,-z1).multiplyScalar(.001);
      // Blend the malleoli into the current tibial frame as the forefoot
      // rotates. The lower heel stays entirely in the foot frame.
      a.back.lerp(t.back,.74*(1-T.MathUtils.smoothstep(i,-1,6)));
      a.front.lerp(t.front,.60*(1-T.MathUtils.smoothstep(i,-1,7)));
      a.w=w*.001;a.x=x*.001;
    });
    for(let j=0;j<count;j++){
      const a=stations[j]!,s=j-shaft.length;
      const f=stations[Math.min(j+1,count-1)]!,b=stations[Math.max(0,j-1)]!;
      up.subVectors(a.front,a.back).multiplyScalar(.5);
      down.addVectors(f.front,f.back).sub(b.front).sub(b.back);
      across.crossVectors(up,down).normalize();
      centre.copy(a.front).lerp(a.back,.5);
      centre.x+=a.x;
      for(let i=0;i<n;i++){
        const t=2*Math.PI*i/n,c=Math.cos(t),d=Math.sin(t);
        const medial=c>0;
        const malleolus=Math.exp(-(((s-(medial?2:4))/1.72)**2+(d/.42)**2));
        const achilles=Math.exp(-(((s+1)/3.7)**2))*Math.max(0,-d)**3;
        const shape=1-.19*achilles+.15*malleolus;
        const widening=1+c*c*.34*T.MathUtils.smoothstep(s,9,18);
        p.copy(centre).addScaledVector(across,a.w*c*shape).addScaledVector(up,d*widening);
        const z=-p.z;
        if(s>0){
          const arch=Math.exp(-(((z-.092)/.044)**2))*T.MathUtils.smoothstep(s,0,10);
          p.y+=.019*arch*Math.max(c,0)**1.25*(1-d)*.67;
          const tendon=Math.exp(-(((z-.139)/.058)**2))*Math.max(0,d)**2*T.MathUtils.smoothstep(s,0,9);
          p.y+=.00094*tendon*Math.cos(330*p.x+7*z);
          const w=T.MathUtils.smoothstep(-p.y,.012,.029)*(1-T.MathUtils.smoothstep(Math.abs(z-ball),.01,.051));
          p.y+=w*depth;
        }
        points.setXYZ(j*n+i,p.x,p.y,p.z);
      }
    }
    shell.finish();
  };
}

function lowerLeg(parent:T.Group,side:number,knee:T.Vector3){
  const leg=group(parent);
  const cloth=material(0x131e2e,.84),sock=material(0x181519,.81);
  const outfit=assemble(leg,g=>{
    const stations=[
      [-.031,.021,.025],[-.013,.026,.033],[.006,.027,.037],[.034,.028,.035],[.069,.033,.037],[.126,.042,.044]
    ];
    const cuff=[
      [.066,.044,.05],[.064,.059,.063],[.066,.061,.064],[.07,.061,.064],[.073,.059,.062],
      [.092,.058,.063],[.107,.06,.067],[.111,.061,.064],[.116,.059,.063],[.143,.06,.068],
      [.184,.062,.069],[.238,.067,.077],[.311,.063,.068],[.357,.064,.069],[.393,.071,.079],
      [.418,.077,.077],[.441,.071,.072],[.462,.06,.052],[.475,.038,.032],[.479,.002,.002]
    ];
    for(const [shape,mat] of [[stations,sock],[cuff,cloth]] as const){
      const tube=loft(g,mat,shape.length,56);
      shape.forEach(([h,w,d],i)=>{
        const shift=mat===cloth?.008*Math.sin(h!*24+.6):.011*(1-T.MathUtils.smoothstep(h!,0,.05));
        tube.ring(i,v(0,h,shift),lateral,v(0,0,-1),w!,d!);
      });
      tube.finish();
    }
    // Pressed side seam and the hem at the trouser break.
    line(g,cloth,cuff.slice(2,-2).map(([h,w])=>v(w!*side,h,.008*Math.sin(24*h!+.6))),.0012,6);
    const centre=v(0,.069,.006);
    line(g,cloth,Array.from({length:57},(_,i)=>centre.clone().add(v(.061*Math.cos(i*Math.PI/28),
      .003*Math.sin(i*Math.PI/14),.064*Math.sin(i*Math.PI/28)))),.001,6,1);
  });
  function pose(point:T.Vector3){
    const dir=knee.clone().sub(point);
    leg.position.copy(point);leg.scale.y=dir.length()/.423;
    leg.quaternion.setFromUnitVectors(vertical,dir.normalize());
  }
  return {leg,outfit,pose};
}

export function pedalFoot(parent:T.Group,m:Finishes){
  const leg=group(parent),foot=group(leg);
  foot.position.set(PEDAL_X,heel,rear);
  const knee=v(.129,-.256,.077);
  const shin=lowerLeg(leg,1,knee);
  const shoe=group(foot),compress=oxford(shoe,m,1);
  const {skeleton,soft,bone,joint,toes}=footBones(foot);
  const bare=surface(foot,shin.leg,toes);
  const calf=assemble(shin.leg,g=>{
    for(const s of [-1,1]){
      const tibia=s<0;
      const a=v(tibia?-.004:.023,tibia?.005:-.006,tibia?-.001:.006);
      const b=v(tibia?-.006:.023,.413,tibia?0:.017);
      const w=tibia?.013:.006;
      peg(g,bone,a,b,w,w*1.17,28);
      const head=box(g,bone,a.x,a.y+.01,a.z,w*2.79,.042,w*2.3,w*.79);
      head.rotation.z=.08*s;
      bead(g,bone,v(.023*s,tibia?0:-.009,.001),.005,.012,.008,18);
      bead(g,joint,b,w*2.1,.012,w*2);
    }
  });
  // The left foot is at rest on the stage. No fictitious action
  // channel drives it or the two unused pedals.
  const left=group(leg),rest=group(left);
  rest.position.set(-.157,heel,.084);
  rest.rotation.y=.27;
  oxford(rest,m,-1);
  lowerLeg(left,-1,v(-.178,-.258,.161)).pose(ankle.clone().applyQuaternion(rest.quaternion).add(rest.position));
  const tendonLayer=group(leg);
  const muscle=material(0xc55038),extensor=material(0x409e9b),pad=material(0xe39941);
  const achilles=loft(tendonLayer,muscle,33,28),tibialis=loft(tendonLayer,extensor,33,28);
  const pulp=bead(tendonLayer,pad,v(),.024,.004,.022,32);
  const skin=bead(tendonLayer,material(0xd18b70),v(),.023,.001,.019,32);
  const toWorld=(p:T.Vector3)=>p.applyQuaternion(foot.quaternion).add(foot.position);
  function tendon(tube:ReturnType<typeof loft>,mat:T.MeshStandardMaterial,a:T.Vector3,b:T.Vector3,back:number,load:number){
    const insertion=toWorld(a);
    const turn=toWorld(b);
    const belly=shin.leg.localToWorld(v(back>0?0:-.014,.238,back));
    // Work in the common root frame, even when the whole piano is turned.
    leg.worldToLocal(belly);
    const path=new T.CatmullRomCurve3([insertion,turn,turn.clone().lerp(belly,.5),belly,
      shin.leg.localToWorld(v(0,.378,back*.35))]);
    leg.worldToLocal(path.points[4]!);
    const profile=back>0?[.005,.004,.0036,.005,.01,.019,.027,.023,.005]:[.0026,.0028,.003,.004,.007,.013,.016,.011,.004];
    for(let i=0;i<=32;i++){
      const dir=path.getTangent(i/32);
      const z=dir.clone().cross(lateral).normalize(),x=z.clone().cross(dir);
      const j=Math.min(7,Math.floor(i/4));
      const width=T.MathUtils.lerp(profile[j]!,profile[j+1]!,i/4-j);
      tube.ring(i,path.getPoint(i/32),x,z,width,width*.76);
    }
    tube.finish();mat.emissive.copy(mat.color).multiplyScalar(load/(load+45));
  }
  function update(f:Frame,l:Layer,show:boolean,barefoot=false){
    leg.visible=show;
    if(!show)return;
    const u=f.foot;
    left.visible=shoe.visible=shin.outfit.visible=l==="skin"&&!barefoot;
    skeleton.visible=calf.visible=l!=="skin";
    soft.visible=tendonLayer.visible=l==="tendons";
    foot.rotation.x=raised+plantar(u[0]!);
    shin.pose(toWorld(ankle.clone()));
    const depth=(u[5]!+u[6]!)/Math.cos(foot.rotation.x);
    if(shoe.visible)compress(depth);
    bare(l==="skin"&&barefoot,depth);
    if(!tendonLayer.visible)return;
    tendon(achilles,muscle,v(0,.006,.021),v(0,.055,.008),.042,u[8]!);
    tendon(tibialis,extensor,v(-.023,.012,-.112),v(-.011,.055,-.051),-.03,u[9]!);
    const phalanx=toWorld(v(0,-.021,-ball));
    const h=.009-u[6]!,d=.002-u[5]!;
    pulp.position.copy(phalanx);pulp.position.y-=h/2;
    skin.position.copy(phalanx);skin.position.y-=h+d/2;
    pulp.scale.y=h*.5;skin.scale.y=d*.5;
    skin.scale.z=.019+u[6]!;
    pulp.scale.z=.018+u[6]!;
  }
  function landmarks(){
    if(!leg.visible)return;
    return {heel:toWorld(v(0,.006,.018)),ankle:toWorld(ankle.clone()),
      ball:toWorld(v(0,-.021,-ball)),achilles:toWorld(v(0,.055,.008)),
      tibialis:toWorld(v(-.011,.055,-.051)),hallux:toWorld(toes[0]!.points[1]!.clone())};
  }
  return {leg,update,landmarks};
}
