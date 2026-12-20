// Sustaining foot. The passive heel pivot, metatarsal travel and
// plantar compression use the same anatomical lever as concert_action.
// The leather, leg and internal bone outlines are anatomical context.
import * as T from "three";
import {assemble, bar, bead, box, group, line, loft, material, peg, v, type Finishes} from "./steinwayCraft";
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

export function pedalFoot(parent:T.Group,m:Finishes){
  const leg=group(parent);
  const foot=group(leg);
  foot.position.set(PEDAL_X,heel,rear);
  const leather=material(0x2e180f,.32,.04), welt=material(0x4a2313,.48);
  const calf=material(0x171419,.83),slacks=material(0x162032,.89);
  const bone=material(0xffeed0),joint=material(0xb7e3dc),strap=material(0xe6b57e);
  const heelcord=material(0xd85036),front=material(0x56c5bd),pad=material(0xe9a343);
  const knee=v(.122,-.274,.122);
  const ankle=v(0,.044,-.009);
  const ankleWorld=ankle.clone().add(foot.position);
  const shoe=group(foot);
  const sock=assemble(leg,g=>{
    peg(g,calf,ankleWorld.clone().add(v(0,-.037)),ankleWorld.clone().lerp(knee,.4),.037,.048,22);
  });
  const fabric=assemble(leg,g=>{
    const points=[.155,.161,.179,.273,.32,.38,.46,.68,.76,.91,1,1.064];
    const radii=[.063,.071,.071,.065,.068,.065,.071,.076,.073,.079,.085,.043];
    const thigh=loft(g,slacks,points.length,32);
    const side=v(1,0,0);
    const back=knee.clone().sub(ankleWorld).cross(side).normalize();
    points.forEach((x,i)=>{
      const p=ankleWorld.clone().lerp(knee,x);
      p.z+=.012*Math.sin(Math.PI*x);
      const r=radii[i]!;
      thigh.ring(i,p,side,back,r,r*1.11);
    });
    thigh.finish();
  });
  const last=assemble(shoe,g=>{
    // Lengthwise stations in the last, in the raised resting pose.
    const shape=[
      [-.044,.025,.002,.002,0],[-.04,.021,.023,.03,0],[-.026,.022,.035,.044,.001],
      [0,.022,.038,.047,.002],[.029,.034,.038,.047,.003],[.069,.058,.039,.041,.002],
      [.101,.072,.043,.034,.001],[.133,.086,.047,.03,0],
      [.156,.095,.049,.028,0],[.17,.097,.049,.026,0],
      [reach,rise-.011+.003+.025,.049,.025,0],
      [.201,.098,.046,.024,-.002],
      [.221,.102,.043,.022,-.005],[.24,.106,.037,.019,-.009],
      [.253,.109,.027,.014,-.012],[.26,.11,.014,.01,-.013],[.262,.11,.001,.001,-.013]
    ] as const;
    const oxford=loft(g,leather,shape.length,40);
    const sole=loft(g,m.dark,shape.length,40);
    const seam=loft(g,welt,shape.length,40);
    const cross=v(-1,0,0),up=v(0,1,0);
    shape.forEach(([z,y,w,h,x],i)=>{
      const xp=v(x,y,-z);
      oxford.ring(i,xp,cross,up,w,h);
      const flat=y-h;
      sole.ring(i,v(x,flat+.001,-z),cross,up,w+.0016,.004);
      seam.ring(i,v(x,flat+.003,-z),cross,up,w+.00185,.0016);
    });
    oxford.finish();sole.finish();seam.finish();
    box(g,m.dark,0,-.026,-.001,.063,.011,.059,.005);
    for(let j=0;j<5;j++){
      const z=.036+.013*j;
      const rise=.085+.0008*j;
      for(const s of [-1,1]){
        const a=v(s*.014,rise,-z);
        bead(g,welt,a,.003,.0017,.0023);
        line(g,m.dark,[a,v(0,rise+.005,-z-.004),v(-s*.014,rise+.001,-z-.009)],.0014);
      }
    }
    for(const z of [.166,.169]){
      const path=Array.from({length:17},(_,j)=>{
        const t=(j-8)*.155;
        return v(.049*Math.sin(t),.098+.0257*Math.cos(t),-z+.003*Math.sin(t));
      });
      line(g,welt,path,.00068,6);
    }
  });

  // Shorten the sole under the ball by the two tissue compressions.
  // The heel and upper keep their shape in the rotating frame.
  const forefoot=last.children.map(o=>{
    const pos=(o as T.Mesh).geometry.getAttribute("position") as T.BufferAttribute;
    const vertices=[];
    for(let i=0;i<pos.count;i++){
      const y=pos.getY(i);
      const weight=clamp((.098-y)/.026,0,1)*clamp(2-Math.abs(pos.getZ(i)+reach)/.035,0,1);
      if(weight>0)vertices.push({i,y,weight});
    }
    return {pos,vertices};
  }).filter(a=>a.vertices.length);
  let compressed=0;
  const crural=assemble(leg,g=>{
    for(const s of [-1,1]){
      const inner=s===-1;
      const a=ankleWorld.clone().add(v(s*.021,.003,0));
      const b=knee.clone().add(v(s*.023,0,.017));
      const w=inner?.014:.008;
      peg(g,bone,a,b,w,w*1.28,18);
      bead(g,joint,a,w*1.2,.021,w*1.25);
    }
  });
  const skeleton=assemble(foot,g=>{
    bead(g,bone,v(0,.004,.002),.028,.021,.035,18);
    bead(g,bone,v(0,.034,-.009),.023,.018,.026,18);
    bead(g,joint,ankle,.024,.008,.018,16);
    bead(g,bone,v(-.011,.043,-.048),.021,.015,.02);
    bead(g,bone,v(.017,.029,-.043),.016,.013,.025);
    for(let j=-1;j<2;j++){
      bead(g,bone,v(j*.015-.009,.042,-.072),.009,.012,.016);
    }
    function shaft(a:T.Vector3,b:T.Vector3,w:number){
      peg(g,bone,a,b,w*.84,w*.67,14);
      bead(g,bone,a,w*1.12,w,w,12);
      bead(g,bone,b,w*1.18,w*1.23,w,12);
      bead(g,joint,b.clone().lerp(a,-.054),w,w,w*.71);
      for(const s of [-1,1]){
        const side=v(w*s,0,0);
        bar(g,strap,b.clone().lerp(a,.23).add(side),b.clone().lerp(a,-.134).add(side),.0017,.0022,0);
      }
    }
    for(let j=0;j<5;j++){
      const x=(j-2)*.016;
      let a=v(x*.76,.042,-.083);
      let b=v(x,rise-.006*Math.abs(j-1),-reach+.006*Math.max(0,j-1));
      shaft(a,b,j?.0054:.007);
      for(const r of j?[.026,.015,.012]:[.035,.025]){
        a=b.clone().add(v(0,.0012,-.004));
        b=a.clone().add(v(-.001,.51*r,-r));
        shaft(a,b,j?.0045:.0064);
      }
    }
    for(const s of [-1,1]){
      const x=.022*s;
      line(g,strap,[v(x,.052,-.008),v(x,.023,-.022),v(x,.027,-.062)],.0027);
      line(g,strap,[v(x,.048,-.009),v(x,.032,.004),v(x,.006,.015)],.0029);
    }
  });
  const layer=group(leg);
  const achilles=peg(layer,heelcord,v(),v(0,1,0),.005,.008,18);
  const tibialis=peg(layer,front,v(),v(0,1,0),.003,.006,16);
  const pulp=bead(layer,pad,v(),.02,.006,.018,24);
  const skin=bead(layer,material(0xd18b70),v(),.02,.001,.019,24);
  const radial=v(1,0,0);
  function tendon(o:T.Mesh,local:T.Vector3,top:T.Vector3,load:number){
    const a=local.applyQuaternion(foot.quaternion).add(foot.position);
    o.position.copy(a).lerp(top,.5);
    const axis=top.sub(a);
    o.scale.y=axis.length();
    o.quaternion.setFromUnitVectors(v(0,1,0),axis.normalize());
    const mat=o.material as T.MeshStandardMaterial;
    mat.emissive.copy(mat.color).multiplyScalar(load/(load+45));
  }
  function update(f:Frame,l:Layer,show:boolean){
    leg.visible=show;
    if(!show)return;
    const u=f.foot;
    shoe.visible=sock.visible=l==="skin";
    fabric.visible=l==="skin";
    skeleton.visible=crural.visible=l!=="skin";
    layer.visible=l==="tendons";
    foot.rotation.x=plantar(u[0]!);
    const depth=u[5]!+u[6]!;
    if(shoe.visible&&depth!==compressed){
      for(const {pos,vertices} of forefoot){
        for(const {i,y,weight} of vertices)pos.setY(i,y+depth*weight);
        pos.needsUpdate=true;
      }
      compressed=depth;
    }
    if(layer.visible){
      tendon(achilles,v(0,.004,.026),ankleWorld.clone().lerp(knee,.55).add(v(0,0,.043)),u[8]!);
      tendon(tibialis,v(-.015,.045,-.068),ankleWorld.clone().lerp(knee,.49).add(v(-.021,0,-.03)),u[9]!);
      const phalanx=v(0,rise,-reach).applyAxisAngle(radial,foot.rotation.x).add(foot.position);
      const h=.009-u[6]!,d=.002-u[5]!;
      pulp.position.copy(phalanx);pulp.position.y-=h/2;
      skin.position.copy(phalanx);skin.position.y-=h+d/2;
      pulp.scale.y=h*.5;skin.scale.y=d*.5;
      skin.scale.z=.019+u[6]!;
      pulp.scale.z=.018+u[6]!;
    }
  }
  return {leg,update};
}
