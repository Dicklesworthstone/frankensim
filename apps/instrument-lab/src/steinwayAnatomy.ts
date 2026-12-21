// Anonymous pianist. The prescribed free motion and the loaded poses use
// the same rigid links and palm frame as steinway_posture.py. Dimensions
// of the hand are carried in the recital, not inferred from the note name.
import * as T from "three";
import {Surface,sleeve,anatomyLayer,type Layer} from "./celloHands";
import {armPose} from "./anatomy/arm.js";
import {makeHandView} from "./anatomy/hand.js";
import human from "../../../data/anatomy/human/hand.json" with {type:"json"};
import fingernails from "../../../data/anatomy/human/fingernails.json" with {type:"json"};
import {handTendons,type Bearing} from "./steinwaySkin";
import type {Hand, DigitChain} from "./celloAnatomy";
import {v} from "./steinwayCraft";
import {angle,black,keyClearance,leverTop,touchShade} from "./steinwayAction";
import type {Course} from "./steinwayHarp";
import {clamp,type Frame,type Model} from "./steinwayTrace";

export type {Layer};
type Palette=Model["meta"];
const rad=Math.PI/180;

// At a loaded pad follow the 2 kHz contact sample, even between two
// frames of the free-hand trajectory. Invert the PIP/DIP coupling on
// the shortening branch so the motion cannot lengthen a bone.
function close(a:number,b:number,c:number,ratio:number,max:number,x:number,h:number,z:number){
  const length=Math.hypot(x,h,z);
  let lo=0,hi=max,theta=0,dx=0,dy=0;
  for(let k=0;k<20;k++){
    theta=(lo+hi)*.5;
    const last=theta*(1+ratio);
    dx=a+b*Math.cos(theta)+c*Math.cos(last);
    dy=b*Math.sin(theta)+c*Math.sin(last);
    if(Math.hypot(dx,dy)>length)lo=theta;else hi=theta;
  }
  return [Math.atan2(x,z),Math.atan2(h,Math.hypot(x,z))-Math.atan2(dy,dx),theta] as const;
}

export const pitch=(digit:number)=>["thumb","index","middle","ring","little"][Math.abs(digit)-1]!;
export const handName=(digit:number)=>(digit<0?"Left ":"Right ")+pitch(digit);

function palm(meta:Palette,f:Frame,hand:number){
  const s=hand===0?-1:1;
  const a=f.palm[hand*4]!,h=f.palm[hand*4+1]!,b=f.palm[hand*4+2]!;
  const r=f.palm[hand*4+3]!/meta.wristArc,c=Math.cos(r),d=Math.sin(r);
  function move(x:number,y:number,z:number){
    return v(.001*s*(a+x*c+z*d),.001*(h+y),-.001*(b+z*c-x*d));
  }
  const wrist=move(0,-2,-78);
  function joint(k:number){
    const digit=s*(k+1),index=15*hand+k*3;
    const anchor=meta.root[k]!;
    const root=move(anchor[0]!,anchor[1]!,anchor[2]!);
    const lengths=meta.length[k]!,ratio=meta.bend[k]!,pad=meta.pulp[k]!;
    const press=f.contacting.get(digit);
    let yaw=f.angles[index]!,p=f.angles[index+1]!,q=f.angles[index+2]!;
    let depth=0;
    const normal=v(0,-1,0);
    const edge=press?undefined:f.edge.get(digit);
    const target=press??edge;
    if(target){
      const {u,note}=target;
      // Solve the endpoint in its own wrist frame before interpolating
      // the free joint angles. The wrist may already be moving away.
      const base=edge?.palm??f.palm,offset=hand*4;
      const turn=base[offset+3]!/meta.wristArc,cos=Math.cos(turn),sin=Math.sin(turn);
      const x=note.x*s-base[offset]!;
      const roll=angle(u[2]!);
      const z=note.z+(246-note.z)*(1-Math.cos(roll))-(black(note.key)?12:0)*Math.sin(roll)-base[offset+2]!;
      const y=(black(note.key)?12:0)+pad-1000*u[0]!;
      [yaw,p,q]=close(lengths[0]!,lengths[1]!,lengths[2]!,ratio,rad*(k?105:72),
        x*cos-z*sin-anchor[0]!,base[offset+1]!+anchor[1]!-y,x*sin+z*cos-anchor[2]!);
      if(edge){
        yaw+=edge.mix*(edge.free[0]!-yaw);
        p+=edge.mix*(edge.free[1]!-p);
        q+=edge.mix*(edge.free[2]!-q);
      }else{
        depth=u[5]!+u[6]!;
        normal.applyAxisAngle(v(1,0,0),roll);
      }
    }
    const along=v(s*Math.sin(r+yaw),0,-Math.cos(r+yaw));
    const side=v(s*Math.cos(r+yaw),0,Math.sin(r+yaw));
    const angles:[number,number,number]=[p,q,q*ratio];
    const turn=[p,p+q,p+q*(1+ratio)];
    const points=[root];
    for(let i=0;i<3;i++){
      const r=.001*lengths[i]!;
      const x=points[i]!.clone().addScaledVector(along,r*Math.cos(turn[i]!));
      x.y-=r*Math.sin(turn[i]!);points.push(x);
    }
    const pip=points[1]!,dip=points[2]!,centre=points[3]!;
    if(!k){
      // Opposition rotates the thumb about the saddle-to-pad line.
      // The z reflection between mm and stage coordinates reverses roll.
      const axis=centre.clone().sub(root).normalize();
      const roll=-s*clamp(.60+.54*(yaw+.65),.18,.98);
      for(const x of [pip,dip])x.sub(root).applyAxisAngle(axis,roll).add(root);
      side.applyAxisAngle(axis,roll);
    }
    // The last link ends at the inner face of the pulp. The shared
    // skin surface ends one pad radius beyond that bony landmark.
    const tip=centre.clone().addScaledVector(centre.clone().sub(dip).normalize(),.001*pad);
    const contact=centre.clone().addScaledVector(normal,.001*pad-depth);
    if(press&&press.u[4]!>0){
      contact.x=.001*press.note.x;
      const z=.001*press.note.z;
      contact.y=leverTop(press.note.key,z,press.u[2]!);
      contact.z=-.246+(.246-z)*Math.cos(angle(press.u[2]!))+(black(press.note.key)?.012:0)*Math.sin(angle(press.u[2]!));
    }
    const u=press?.u;
    const chain:DigitChain={
      origin:root,pip,dip,tip,contact,normal,across:side,radius:.001*meta.radii[k]![1]!,
      probe:{angles,depth,force:u?.[4]??0,pulls:[u?.[8]??0,0,u?.[9]??0,0],
             yaw,travel:u?.[0]??0,mask:(u?.[4]??0)>0?1:0}
    };
    // The press solves area, not outline. Represent the loaded patch by
    // an equal-area ellipse in the key plane, narrower on the raised keys.
    // Keep the two layers separate even when the area has saturated.
    let bearing:Bearing|undefined;
    if(press&&u&&u[4]!>0&&u[7]!>0){
      const area=u[7]!/Math.PI;
      const width=Math.min(Math.sqrt(area),black(press.note.key)?.005225:.01131);
      bearing={width,length:area/width,skin:u[5]!,pulp:u[6]!};
    }
    return {chain,centre,bearing};
  }
  const rays=[1,2,3,4,0].map(joint);
  return {wrist,axis:v(s*d,0,-c),digits:rays.map(x=>x.chain),centres:rays.map(x=>x.centre),
    bearings:rays.map(x=>x.bearing),saddle:rays[4]!.chain.origin};
}

// Kinematic shoulders share a lateral weight shift. The shared adult
// arm uses millimetres, with the elbow guided down and out to the side.
function arm(p:ReturnType<typeof palm>,shoulder:T.Vector3,s:number):Hand{
  const {wrist,digits,saddle}=p;
  const anchor=wrist.clone().multiplyScalar(1000);
  const guide=anchor.clone().addScaledVector(p.axis,-267).add(v(s*55,-180,0));
  const {elbow}=armPose(anchor,shoulder.clone().multiplyScalar(1000),guide);
  elbow.multiplyScalar(.001);
  return {digits,saddle,wrist,elbow,shoulder};
}

export function playerPose(meta:Palette,f:Frame){
  const a=palm(meta,f,0),b=palm(meta,f,1);
  const shift=(a.wrist.x+b.wrist.x)*.35;
  const z=.395;
  const left=arm(a,v(shift-.182,.306,z),-1),right=arm(b,v(shift+.182,.306,z),1);
  return {left,right,centres:[a.centres,b.centres],bearings:[a.bearings,b.bearings]};
}

export function pianist(parent:T.Group,meta:Palette,keys:Course[]) {
  const group=new T.Group();
  group.name="Pianist";
  parent.add(group);
  const inside=new T.Group();
  group.add(inside);
  const tissue=new Surface(inside,.56),nails=new Surface(inside,.31);
  const cloth=new Surface(inside,.91,true);
  // Light the dissection from within the action. The hands still shade
  // the keys and one can see the contact patch under each loaded pad.
  inside.traverse(o=>o.receiveShadow=false);
  // The shared skin's frame is millimetres with Z up. It expects the
  // thumb first. Use the same joint centres as the two cutaway layers.
  const shared=new T.Group();
  const draw=makeHandView(shared);
  const clearance=keyClearance(keys);
  const shades=new T.Group();group.add(shades);
  const shadow=touchShade(shades,keys,meta.pulp);
  group.add(shared);
  shared.scale.setScalar(.001);
  shared.rotation.x=-Math.PI/2;
  shared.traverse(o=>{if(o instanceof T.Mesh&&o.material.transparent)o.castShadow=false;});
  const bones=meta.length.map((links,d)=>{
    const bone=links.map(mm=>mm*.001);
    bone[15]=human.digits[d]!.nail_mm.thickness*.001;
    bone[17]=meta.pulp[d]!*.001;
    bone[18]=bone[19]=human.callus_m.right;
    return bone;
  });
  const contours=meta.radii.map((radii,i)=>({radii,nail:fingernails.digits[i]!}));
  function place(pose:ReturnType<typeof playerPose>,f:Frame){
    const mm=(p:T.Vector3)=>v(1000*p.x,-1000*p.z,1000*p.y);
    const hands=[pose.left,pose.right];
    const arms=hands.map(h=>({shoulder:mm(h.shoulder),wrist:mm(h.wrist),elbow:mm(h.elbow)}));
    const poses=hands.flatMap(({digits},index)=>[4,0,1,2,3].map((k,d)=>{
      const left=index===0;
      const c=digits[k]!,n=c.normal;
      const tip=mm(c.tip);
      const axis=tip.clone().sub(mm(c.dip)).normalize();
      const side=mm(c.across).normalize().multiplyScalar(left?1:-1);
      const depth=1000*c.probe.depth;
      const active=c.probe.mask!==0;
      const support=active?(x:number,y:number)=>1000*c.contact.y-((x-1000*c.contact.x)*n.x-(y+1000*c.contact.z)*n.z)/n.y:undefined;
      const patch=pose.bearings[index]![k];
      // A quadratic cap has area proportional to indentation, as in
      // Layered::area. Match the rim on the moving face and blend out
      // toward the side folds. The shared skin flattens the inside.
      const pulp=patch&&support?(x:number,y:number,z:number,volar:number)=>{
        const dx=(.001*x-c.contact.x)/patch.width;
        const dy=(.001*y+c.contact.z)/(patch.length*n.y);
        const r2=dx*dx+dy*dy;
        const weight=T.MathUtils.smoothstep(volar,0,.55)*(1-T.MathUtils.smoothstep(r2,1,2.25));
        const surface=support(x,y);
        const face=surface+(1-r2)*depth/n.y;
        return z+(face-z)*weight*(1-T.MathUtils.smoothstep(z-surface,2,6));
      }:undefined;
      return {id:index*5+d,d,bone:bones[d]!,left,shortNail:true,opposed:false,palmDown:true,active,pressure:c.probe.force,
        contour:contours[d]!,
        nailRoll:d?0:(left?.52:-.52),indent:depth,support,pulp,deep:c.probe.pulls[0],shallow:0,ligament:0,nailBend:0,
        joints:[mm(c.origin),mm(c.pip),mm(c.dip),tip].map(x=>x.toArray()),
        along:axis.toArray(),bend:axis.clone().cross(side).toArray()};
    }));
    draw({poses,arms,conform:clearance(f)},false);
    shadow(f,pose.centres);
  }
  let sample=-1,mode:Layer|undefined;
  let pose:ReturnType<typeof playerPose>|undefined;
  function update(f:Frame,layer:Layer,visible:boolean){
    group.visible=visible;
    if(!visible||(f.sample===sample && layer===mode))return;
    sample=f.sample;mode=layer;
    pose=playerPose(meta,f);
    shared.visible=shades.visible=layer==="skin";
    inside.visible=!shared.visible;
    if(shared.visible){place(pose,f);return;}
    tissue.begin();nails.begin();cloth.begin();
    for(const [i,hand] of [pose.left,pose.right].entries()){
      const centres=pose.centres[i]!;
      anatomyLayer(tissue,hand,false,hand.digits.map((c,j)=>({side:c.across,end:centres[j]!})));
      if(layer==="tendons")handTendons(nails,hand,centres,i?1:-1,meta.radii,meta.pulp,pose.bearings[i]!);
      sleeve(cloth,hand);
    }
    tissue.finish();nails.finish();cloth.finish();
  }
  function digit(which:number){
    if(!pose||!group.visible)return;
    const hand=which<0?pose.left:pose.right;
    return hand.digits[(Math.abs(which)+3)%5];
  }
  return {update,digit};
}
