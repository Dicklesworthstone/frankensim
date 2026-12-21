// Anonymous pianist. The prescribed free motion and the loaded poses use
// the same rigid links and palm frame as steinway_posture.py. Dimensions
// of the hand are carried in the recital, not inferred from the note name.
import * as T from "three";
import {Surface,sleeve,anatomyLayer,type Layer} from "./celloHands";
import {handTendons,keyHand} from "./steinwaySkin";
import type {Hand, DigitChain} from "./celloAnatomy";
import {v} from "./steinwayCraft";
import {angle,black,leverTop} from "./steinwayAction";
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
      const roll=-s*clamp(1.24*(yaw+38*rad),0,62*rad);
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
    return {chain,centre};
  }
  const rays=[1,2,3,4,0].map(joint);
  return {wrist,axis:v(s*d,0,-c),digits:rays.map(x=>x.chain),centres:rays.map(x=>x.centre),saddle:rays[4]!.chain.origin};
}

// Project the forearm towards a relaxed, slightly outboard elbow on the
// intersection circle of the two bone lengths. The two shoulders share
// the same trunk translation. These proximal joints are kinematic.
function arm(p:ReturnType<typeof palm>,shoulder:T.Vector3,s:number):Hand{
  const upper=.312,lower=.267;
  const {wrist,digits,saddle}=p;
  const axis=wrist.clone().sub(shoulder),span=axis.length();
  axis.normalize();
  const trace=(upper*upper-lower*lower+span*span)/(2*span);
  const radius=Math.sqrt(Math.max(0,upper*upper-trace*trace));
  const centre=shoulder.clone().addScaledVector(axis,trace);
  const pole=wrist.clone().addScaledVector(p.axis,-lower).sub(centre);
  pole.x+=.055*s;pole.y-=.18;
  pole.addScaledVector(axis,-pole.dot(axis)).normalize();
  const elbow=centre.addScaledVector(pole,radius);
  return {digits,saddle,wrist,elbow,shoulder};
}

export function playerPose(meta:Palette,f:Frame){
  const a=palm(meta,f,0),b=palm(meta,f,1);
  const shift=(a.wrist.x+b.wrist.x)*.35;
  let z=.395;
  for(const [p,x] of [[a,shift-.182],[b,shift+.182]] as const){
    const depth=Math.sqrt(Math.max(.01,.561**2-(p.wrist.x-x)**2-(.306-p.wrist.y)**2));
    z=Math.min(z,p.wrist.z+depth);
  }
  const left=arm(a,v(shift-.182,.306,z),-1),right=arm(b,v(shift+.182,.306,z),1);
  return {left,right,centres:[a.centres,b.centres]};
}

export function pianist(parent:T.Group,meta:Palette) {
  const group=new T.Group();
  group.name="Pianist";
  parent.add(group);
  const tissue=new Surface(group,.56),nails=new Surface(group,.31);
  const cloth=new Surface(group,.91,true);
  let sample=-1,mode:Layer|undefined;
  let pose:ReturnType<typeof playerPose>|undefined;
  function update(f:Frame,layer:Layer,visible:boolean){
    group.visible=visible;
    if(!visible||(f.sample===sample && layer===mode))return;
    sample=f.sample;mode=layer;
    pose=playerPose(meta,f);
    tissue.begin();nails.begin();cloth.begin();
    for(const [i,hand] of [pose.left,pose.right].entries()){
      const centres=pose.centres[i]!;
      if(layer==="skin")keyHand(tissue,nails,hand,centres,i?1:-1,meta.radii,meta.pulp);
      else{
        anatomyLayer(tissue,hand,false,hand.digits.map((c,j)=>({side:c.across,end:centres[j]!})));
        if(layer==="tendons")handTendons(nails,hand,centres,i?1:-1,meta.radii,meta.pulp);
      }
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
