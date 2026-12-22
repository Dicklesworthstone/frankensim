// A two-handed grip on moving buttons. The caller describes the two
// wrists and the contact geometry in millimetres, +Z up. These are
// kinematics for display. Reaction, tension and torque come from the
// mechanics, independently of the camera and of the rendering rate.
import { Group, Vector3 } from 'three';
import human from '../../../../data/anatomy/human/hand.json' with {type:'json'};
import nails from '../../../../data/anatomy/human/fingernails.json' with {type:'json'};
import { armPose } from './arm.js';
import { articulate } from './digit.js';
import { makeHandView } from './hand.js';

const bones=human.digits.map((digit,d)=>{
  const bone=digit.link_mm.map(x=>x/1000);
  bone[15]=digit.nail_mm.thickness/1000;
  bone[17]=digit.pad_mm/1000;
  bone[18]=d?human.callus_m.left_finger:human.callus_m.left_thumb;
  bone[19]=human.callus_m.right;
  return bone;
});

// Use the same cropped plates and soft-tissue proportions as the
// bowed and plucked grips. The measurements are not the player's.
const contours=nails.digits.map(nail=>{
  const r=nail.jointWidth/2;
  return {radii:[1.05*r,r,.82*r,.71*r],nail};
});

export function buttonGrip(palms){
  const arms=palms.map(p=>armPose(...[p.wrist,p.shoulder,p.elbow].map(x=>new Vector3(...x))));
  // CMC of thumb then four MCPs. The bases stay fixed even as a pad
  // compresses, its spring moves, or its finger lifts clear.
  const bases=palms.flatMap(p=>p.origins.map(x=>x.map((u,k)=>p.wrist[k]+u)));
  return contacts=>{
    const poses=contacts.map(({at,advance,stroke,force,tension,resistance,tilt},id)=>{
      const d=id%5,left=id<5,p=palms[left?0:1];
      const delta=1000*(advance-stroke);
      const angle=tilt??0,sense=d?1:-1;
      const c=Math.cos(angle),s=Math.sin(angle);
      const tip=[at[0],at[1]+sense*delta*s,at[2]-sense*delta*c];
      // A turning button tilts under the pad. Flatten the loaded skin
      // on its local tangent and keep the solved gap on release. Limit
      // the plane to the fingertip so it cannot displace the whole hand.
      const support=tilt===undefined?undefined:(x,y)=>{
        const across=y-at[1],over=Math.max(0,(x-at[0])**2+across**2-36);
        return at[2]+(across*s+sense*Math.max(0,-delta))/c-sense*.035*over;
      };
      const bone=bones[d];
      const ray=articulate(bases[id],tip,d,left,bone,p.twists[d]);
      if(!(ray.error<.001))throw RangeError('Button beyond digit '+id+' reach');
      return {...ray,id,bone,slope:0,opposed:d===0,shortNail:true,support,
        contour:tilt===undefined?undefined:contours[d],
        active:delta>0,pressure:force,indent:Math.max(0,delta),
        nailBend:0,deep:tension,shallow:0,ligament:Math.abs(resistance)};
    });
    return {arms,poses};
  };
}

// The grip card measures the last link to the loaded *surface*. The
// subdivision cage uses the tuft centre. Its crown lies a pad radius
// farther along the contact normal. This radius includes the bone,
// unlike hand.json's thickness of soft tissue over the tuft.
const pulp=nails.digits.map(n=>n.jointWidth*.40);
function surfaceRay(p,angle){
  const [a,b,c,end]=p.joints.map(q=>new Vector3(...q));
  const normal=new Vector3(0,Math.sin(angle),-Math.cos(angle));
  if(p.opposed)normal.negate();
  const pad=pulp[p.d];
  const centre=end.addScaledVector(normal,-pad);
  const across=p.opposed
    ?new Vector3(-.21,0,-1).cross(centre.clone().sub(c))
    :new Vector3(...p.bend).cross(new Vector3(...p.along));
  across.normalize().multiplyScalar(p.left?1:-1);
  // Stop the outer pulp at the inclined button face. Excess advance
  // compresses the pulp, while a lifted finger keeps its full air gap.
  const fit=p.support?(x,y,z)=>p.opposed?Math.min(z,p.support(x,y)):Math.max(z,p.support(x,y)):undefined;
  return {joints:[a,b,c,centre],across,pad,normal,pulp:fit};
}

export function drawButtons(group,palms,envelope){
  const solve=buttonGrip(palms);
  const anatomy=envelope?new Group():group;
  const draw=makeHandView(anatomy);
  const skin=new Group();
  const bind=envelope?[envelope(skin,true,pulp),envelope(skin,false,pulp)]:[];
  if(envelope)group.add(anatomy,skin);
  // The sleeve fades to transparent near the shoulder. The opaque
  // depth pass would otherwise throw a hard shadow from the fade.
  for(const mesh of [...anatomy.children])if(mesh.material?.transparent){
    mesh.castShadow=false;
    if(envelope)group.add(mesh);
  }
  let last,cut;
  return (contacts,section)=>{
    // During holds, sub-micron movements and tiny residual changes of
    // tendon load need no new mesh. Always compare to the last draw.
    if(last&&cut===section&&contacts.every((p,i)=>{
      const q=last[i];
      return Math.abs((p.tilt??0)-(q.tilt??0))<.001&&
        Math.abs(p.force-q.force)<.002&&Math.abs(p.tension-q.tension)<.05&&
        Math.abs(p.resistance-q.resistance)<.0001&&
        Math.abs(p.advance-q.advance)<.00001&&Math.abs(p.stroke-q.stroke)<.00001&&
        p.at.every((x,k)=>Math.abs(x-q.at[k])<.01);
    }))return;
    const grip=solve(contacts);
    if(!envelope)draw(grip,section);
    else {
      // The arm and carpus are fixed. Build the sleeves once, then
      // update only the displayed surface when a finger moves.
      anatomy.visible=section;
      skin.visible=!section;
      if(!last||section)draw(grip,true);
      if(!section)for(const [i,{wrist,elbow}] of grip.arms.entries()){
        const start=i*5;
        const rays=grip.poses.slice(start,start+5).map((p,d)=>surfaceRay(p,contacts[start+d].tilt??0));
        bind[i](wrist,elbow,rays,()=>{});
      }
    }
    last=contacts;
    cut=section;
  };
}
