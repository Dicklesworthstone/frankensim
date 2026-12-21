import * as T from "three";
import { KEYS, WIDTH, type Geometry } from "./engine";
import type { instrument } from "./instrument";
import { carpus, closedCrest, forearm, grasp, indexBanks, indexRoll, radii, registerTouch, ringFace, seatRing, seatThumb,
  sideFace, thumbRoll, tissue, type Contact } from "./toscaHand";
import { airwayAnatomy, reedBack } from "./airwayAnatomy";
import { perimeter } from "./toscaLive.worklet.js";
import banks from "../../../../data/instruments/descriptions/clarinet/paddles.json";

const v=(x=0,y=0,z=0)=>new T.Vector3(x,y,z);
const up=v(0,1,0);
const bone=0xffe6bb,cartilage=0xa1ccc2,ligament=0xa4784e;
const pulp=0xf2b54f;
const flexor=0xe25639,extensor=0x4bb7bc,silver=0xe6e3d6;

// All parts share the instrument's local millimetre frame. This is a
// reconstruction from the reduced coordinates, never an input to the voice.
export function performer(model:ReturnType<typeof instrument>,p:Geometry){
  const group=new T.Group();
  model.group.add(group);
  const section=new T.Group();
  group.add(section);
  let airway:ReturnType<typeof airwayAnatomy>|undefined;
  const pose=new T.Object3D(),direction=v(),tint=new T.Color();
  const material=new T.MeshStandardMaterial({roughness:.57,metalness:.03});
  // A second subdivision quadruples the changing vertex stream. Choose
  // the topology once at mount to keep camera changes allocation-free.
  const surface=tissue(group,globalThis.devicePixelRatio>1.5 && !matchMedia("(pointer: coarse)").matches);
  const lip=new T.Mesh(new T.SphereGeometry(1,32,24),
    new T.MeshStandardMaterial({color:0xb85a59,roughness:.46}));
  lip.layers.set(1);lip.frustumCulled=false;
  group.add(lip);
  const rest=lip.geometry.getAttribute("position").clone();
  function batch(geometry:T.BufferGeometry,capacity:number){
    const mesh=new T.InstancedMesh(geometry,material,capacity);
    mesh.frustumCulled=false;
    mesh.castShadow=mesh.receiveShadow=true;
    mesh.instanceMatrix.setUsage(T.DynamicDrawUsage);
    mesh.layers.set(1);
    group.add(mesh);
    return mesh;
  }
  const joints=batch(new T.SphereGeometry(1,20,14),174);
  // Per long digit, 32 main links, five for the digital slips and
  // eight for A2/A4. The register lever and fourteen bent shafts add 43.
  const shafts=batch(new T.LatheGeometry([
    new T.Vector2(0,-.5),new T.Vector2(.74,-.46),new T.Vector2(.92,-.36),
    new T.Vector2(1,.12),new T.Vector2(.97,.39),new T.Vector2(.78,.46),new T.Vector2(0,.5)
  ],18),2*(4*45+25+2)+43+4);
  function place(mesh:T.InstancedMesh,c:number,x:number,y:number,z:number){
    pose.scale.set(x,y,z);
    pose.updateMatrix();
    mesh.setMatrixAt(mesh.count,pose.matrix);
    mesh.setColorAt(mesh.count++,tint.setHex(c));
  }
  function oval(at:T.Vector3,c:number,x:number,y=x,z=x,axis=up){
    pose.position.copy(at);
    pose.quaternion.setFromUnitVectors(up,axis);
    place(joints,c,x,y,z);
  }
  function link(a:T.Vector3,b:T.Vector3,c:number,r:number,extra=0){
    direction.subVectors(b,a);
    const length=direction.length();
    if(length<.01)return;
    pose.position.lerpVectors(a,b,.5);
    pose.quaternion.setFromUnitVectors(up,direction.multiplyScalar(1/length));
    place(shafts,c,r,length+extra,r);
  }
  const offset=1000*p.barrelSpan-28.9;
  // Duplicate or extended paddles put the low levers under the little
  // fingers and the side keys under the index rolls. Route to the moving
  // touch, not to the acoustic hole (up to 15 cm away).
  const at=(xyz:number[])=>new T.Vector3().fromArray(xyz);
  const paddles=new Map<number,T.Vector3>([
    [10,at(banks.left[10])],
    ...Object.entries(banks.right).map(([id,xyz])=>[+id,at(xyz)] as const),
    [12,v(281,-23,13)],[17,v(269,-23,13)],
    [20,v(145,23,13)],[21,v(146,16,21)]
  ]);
  // The left duplicate shares a shaft and its entire travel with the
  // corresponding right paddle. Identify targets by hand as well as key.
  const leftBank=Object.values(banks.left).map(at);
  const landings=new Map<number,T.Vector3>();
  // Crossing a curved bank along its chord would push the fingertip
  // through the key tops. Keep the interpolated radial clearance.
  function transfer(from:number,to:number,t:number,left:boolean){
    if(left && from<=4)from+=24;
    if(left && to<=4)to+=24;
    const a=landings.get(from)!,b=landings.get(to)!;
    const point=a.clone().lerp(b,t);
    if(t>0 && t<1 && from!==to){
      const radius=T.MathUtils.lerp(Math.hypot(a.y,a.z),Math.hypot(b.y,b.z),t);
      const scale=radius/Math.hypot(point.y,point.z);
      point.y*=scale;point.z*=scale;
    }
    return point;
  }
  const normal=p.holes.map(h=>v(0,Math.sin(h.azimuth),Math.cos(h.azimuth)));
  // Rounded side touches. The inward flat is the same plane used by
  // the distal skin fit. Its long axis follows the index's radial lift.
  const outline=new T.Shape();
  outline.moveTo(-4,-5);outline.lineTo(-4,5);
  outline.quadraticCurveTo(-4,8,0,8);outline.quadraticCurveTo(4,8,4,5);
  outline.lineTo(4,-5);
  outline.quadraticCurveTo(4,-8,0,-8);outline.quadraticCurveTo(-4,-8,-4,-5);
  const plate=new T.ExtrudeGeometry(outline,{depth:1,bevelThickness:.3,bevelSize:.3,bevelSegments:3});
  plate.translate(0,0,-.5);plate.rotateY(Math.PI/2);
  const sides=batch(plate,4);
  // A rigid ellipsoid would hover above the wire on a loaded ring.
  const gold=new T.MeshStandardMaterial({color:pulp,roughness:.57});
  const cushions=new Map([0,1,2,3,4,5,6].map(id=>{
    const pad=new T.Mesh(new T.SphereGeometry(1,32,24),gold);
    pad.name="Ring cushion "+id;
    pad.layers.set(1);pad.frustumCulled=false;
    pad.castShadow=pad.receiveShadow=true;
    group.add(pad);
    return [id,pad] as const;
  }));
  const reference=cushions.get(0)!.geometry.getAttribute("position").clone();
  const offsets=Array.from({length:reference.count},(_,i)=>3*i);
  function keywork(row:Float32Array){
    for(const [id,{arm,point}] of model.touches){
      const touch=point.clone().applyQuaternion(arm.quaternion).add(arm.position);
      const home=paddles.get(id);
      const lift=row[KEYS+id-1]!;
      if(id===24){
        const tip=registerTouch(offset,lift);
        link(touch,tip,silver,1.2);
        oval(tip,silver,5,2.2,4.1,normal[17]!);
        landings.set(id,tip);
        continue;
      }
      if(!home){landings.set(id,touch);continue;}
      function linkage(at:T.Vector3){
        const tip=at.clone();
        tip.x+=offset;
        tip.addScaledVector(v(0,tip.y,tip.z).normalize(),-2.2*(id===1||id===3?1-lift:lift));
        // Offset the shaft so it stays outside the body across the joint.
        const shaft=v(touch.x,tip.y,tip.z);
        link(shaft,tip,silver,.93);
        const corner=v(touch.x,tip.y,touch.z);
        link(shaft,corner,silver,.93);
        link(corner,touch,silver,.93);
        return tip;
      }
      const tip=linkage(home);
      if(id<=4){
        const second=linkage(leftBank[id-1]!);
        oval(second,silver,5,2.2,4.1,v(0,second.y,second.z).normalize());
        landings.set(24+id,second);
      }
      const bank=indexBanks.find(b=>b.minus===id||b.plus===id);
      if(bank){
        const n=normal[bank.hole-1]!;
        const center=model.centers[bank.hole-1]!.clone().addScaledVector(n,closedCrest+radii[0]+4.5);
        center.x+=(id===bank.minus?-1:1)*(sideFace(lift)+.8);
        link(tip,center.clone().addScaledVector(n,-6),silver,1.12,1);
        pose.position.copy(center);
        pose.quaternion.setFromAxisAngle(v(1),Math.atan2(n.z,n.y));
        place(sides,silver,1,1,1);
      }else{
        oval(tip,silver,5,2.2,4.1,v(0,tip.y,tip.z).normalize());
        landings.set(id,tip);
      }
    }
  }
  function hand(row:Float32Array,left:boolean,cut:boolean){
    const contacts:Contact[]=[];
    for(const i of left?[1,2,3,7,0]:[4,5,6,8,-1]){
      const columns=i>=0 && i<7 && row.length>=perimeter+24*(i+1)
        ?row.subarray(perimeter+24*i,perimeter+24*(i+1)):undefined;
      if(i===0){
        const thumb=thumbRoll(model.centers[17]!,landings.get(24)!,1000*p.holes[17]!.radius,
          row.subarray(WIDTH),ringFace(model.touches.get(18)!));
        thumb.columns=columns;
        contacts.push(thumb);
        continue;
      }
      const little=i===7||i===8;
      const k=WIDTH+12*i;
      const probe=(j:number)=>i<0?0:row[k+j]!;
      const id=probe(8);
      let compression=1000*(probe(6)+probe(7));
      const radius=radii[contacts.length]!;
      let axis:T.Vector3,point:T.Vector3,ring:Contact["ring"];
      if(i<0){
        // The rod ends 22 mm below the bore. Model the static support
        // with one millimetre of squash, independent of key effort.
        point=v(258+offset,-3,-22);axis=v(0,0,-1);compression=1;
      }else if(little){
        point=transfer(probe(9),id,probe(10),left);
        axis=v(0,point.y,point.z).normalize();
        // A neighbouring key can already have lowered the seat.
        const gap=row[WIDTH+145+10*i]!;
        point.addScaledVector(axis,(paddles.has(id)?2.2:1.4)+1000*gap);
      }else{
        axis=normal[id-1]!.clone();
        const gap=1000*row[WIDTH+145+i*10]!;
        const center=model.centers[id-1]!,rim=p.holes[id-1]!.radius*1000;
        ring=id===11?{center,axis,rim,gap,bare:true}
          :{...ringFace(model.touches.get(id)!),rim,gap};
        point=center.clone().addScaledVector(axis,(ring.bare?-.12:closedCrest)+gap);
      }
      // Keep the primary stroke while the side of the index works a
      // second lever. The lateral coordinate is a displacement, not a
      // fraction of the distance to the far end of the linkage.
      const bank=indexBanks.find(b=>b.digit===i);
      const flanks=bank?indexRoll(bank,row.subarray(WIDTH),row.subarray(KEYS)):undefined;
      if(flanks)point.x+=flanks.shift;
      const depth=radius-compression;
      const bulge=i<0?0:1000*row[WIDTH+144+i*10]!;
      contacts.push({center:point.addScaledVector(axis,depth),normal:axis,depth,bulge,id:i,flanks,ring,columns});
    }
    const palm=grasp(left,offset,contacts,row.subarray(WIDTH));
    if(!cut){surface.hand(palm);return;}
    const {side,wrist,across,long,back}=palm;
    const shift=(a:T.Vector3,b:T.Vector3,f:number)=>a.clone().addScaledVector(b,f);
    // Two staggered carpal rows and the ends of radius and ulna.
    const frame=forearm(palm);
    for(const sign of [-1,1]){
      const at=v(sign*11,0,0).applyMatrix4(frame);
      link(v(sign*11,-52,-10).applyMatrix4(frame),at,bone,sign<0?8:6,5);
      oval(at,bone,sign<0?11:8,8,8,long);
    }
    for(let i=0;i<8;i++){
      const at=shift(shift(shift(wrist,across,(i%4-1.5)*11),long,i<4?10:20),back,i<4?-7:-10);
      oval(at,bone,6.3,5.6,7,long);
    }
    for(const [j,digit] of palm.digits.entries()){
      const {bones,width,radius,touch}=digit;
      const path=bones.slice();
      if(j<4)path.unshift(carpus(palm,j));
      const end=path.at(-1)!;
      const lateral=touch.flanks?Math.min(radius,touch.flanks.minus,touch.flanks.plus):radius*.85+touch.bulge;
      const cushion=cushions.get(touch.id);
      if(cushion){
        const points=cushion.geometry.getAttribute("position") as T.BufferAttribute;
        pose.position.copy(end);
        pose.quaternion.setFromUnitVectors(up,touch.normal);
        pose.scale.set(touch.thumb?radius+touch.bulge:lateral,touch.depth,
          (touch.thumb?radius:radius*.86)+touch.bulge);
        pose.updateMatrix();
        points.copyArray(reference.array);
        points.applyMatrix4(pose.matrix);
        if(touch.thumb)seatThumb(points.array as Float32Array,offsets,touch);
        else seatRing(points.array as Float32Array,offsets,digit);
        points.needsUpdate=true;
        cushion.geometry.computeVertexNormals();
      }else oval(end,pulp,lateral,touch.depth,radius*.86+touch.bulge,touch.normal);
      // The opposed thumb takes the radial side of the wrist. Keep the
      // two runs on opposite faces as they round the carpal arch.
      const laneX=j===4?-14:(j-1.5)*5;
      const route=[v(laneX,-33,-16).applyMatrix4(frame),v(laneX,-33,3).applyMatrix4(frame)];
      for(const [lane,sign] of [-1,1].entries()){
        const at=v(laneX,0,sign*10).applyMatrix4(frame);
        link(route[lane]!,at,sign<0?flexor:extensor,.9,1.2);
        route[lane]=at;
      }
      let lastNormal=back;
      for(let k=0;k<path.length;k++){
        const a=path[k]!,b=path[k+1],prev=path[k-1];
        const r=radius*(.28+.036*(path.length-k-1));
        if(b)link(a,b,bone,r,r*1.5);
        const tangent=(b??a).clone().sub(prev??a).normalize();
        const normal=k===0?back:v().crossVectors(tangent,width).normalize().multiplyScalar(side);
        oval(a,bone,r*1.36,r*1.28,r*1.36,tangent);
        if(b&&prev){
          for(const sign of [-1,1]){
            const condyle=shift(a,width,sign*r*.73);
            oval(condyle,cartilage,r*.94,r*1.04,r*.93,tangent);
            link(shift(a.clone().lerp(prev,.17),width,sign*r),
              shift(a.clone().lerp(b,.2),width,sign*r*.94),ligament,.76);
          }
        }
        for(const [lane,sign] of [-1,1].entries()){
          const load=touch.id<0?0:row[WIDTH+12*touch.id+(sign<0?2:11)]!;
          // Deep flexor and terminal extensor anchor on opposite sides
          // of the base of the distal phalanx, short of the cushion.
          const next=b?shift(a,normal,sign*(r*1.48+1)):
            shift(prev!.clone().lerp(a,.21),normal,sign*r*.91);
          const start=route[lane]!;
          const mid=start.clone().lerp(next,.5);
          if(prev)mid.addScaledVector(lastNormal,sign*.58);
          const color=sign<0?flexor:extensor,size=.74+.095*Math.min(6,load);
          link(start,mid,color,size,1.4);link(mid,next,color,size,1.4);
          if(j<4 && k===2){
            // At the PIP the superficial flexor divides around the
            // deep tendon, attaching to the middle phalanx on both
            // sides. The central slip ends dorsally at its base.
            const dorsal=v().crossVectors(b!.clone().sub(a),width).normalize().multiplyScalar(side);
            if(sign<0){
              for(const s of [-1,1]){
                const branch=shift(next,width,s*1.1*r);
                const sideSeat=shift(a.clone().lerp(b!,.38),width,s*.87*r);
                link(mid,branch,flexor,.68,1);
                link(branch,sideSeat,flexor,.68,1);
              }
            }else link(next,shift(a.clone().lerp(b!,.19),dorsal,.88*r),extensor,.84,1);
          }
          if(j<4 && sign<0 && (k===2 || k===3)){
            // A2 and A4 wrap from the phalanx over the flexor bundle.
            const center=prev!.clone().lerp(a,.5);
            const apex=shift(mid,lastNormal,-size);
            for(const s of [-1,1]){
              const shoulder=shift(apex,width,s*1.12*r);
              link(shift(center,width,s*r*.83),shoulder,ligament,.91,1);
              link(shoulder,apex,ligament,.91,1);
            }
          }
          route[lane]=next;
        }
        lastNormal=normal;
      }
    }
  }
  // Orbit, zoom, labelling and reed changes can all redraw an identical
  // pose. Retain a copy because a worklet may reuse the probe buffer.
  const saved=new Float32Array(264+24);
  const clearance=new Float32Array(7*8);
  let lastMode=-1;
  return (row:Float32Array,view:string,mode:number,detail:string)=>{
    group.visible=mode!==0 && (view==="body"||view==="keys"||view==="tip");
    if(!group.visible)return;
    for(const seal of model.seals)seal.visible=false;
    section.visible=view==="body" && (detail==="mouth" || detail==="chest");
    if(section.visible){
      airway??=airwayAnatomy(section,model.tip,p);
      airway(row,detail==="chest");
    }
    const current=view==="tip"||section.visible?0:mode;
    const measured=row.length>=perimeter+3*clearance.length;
    if(current!==lastMode || !saved.every((x,i)=>x===row[i<264?WIDTH+i:KEYS+i-264]) ||
      measured && clearance.some((x,i)=>x!==row[perimeter+3*i+2])){
      joints.count=shafts.count=sides.count=0;
      if(current){
        keywork(row);
        hand(row,true,mode===2);hand(row,false,mode===2);
      }
      surface.update(current===1);
      for(const pad of cushions.values())pad.visible=current===2;
      saved.set(row.subarray(WIDTH,WIDTH+264));saved.set(row.subarray(KEYS,KEYS+24),264);
      if(measured)for(let i=0;i<clearance.length;i++)clearance[i]=row[perimeter+3*i+2]!;
      lastMode=current;
      for(const m of [joints,shafts,sides]){
        m.visible=m.count>0;
        if(!m.visible)continue;
        m.instanceMatrix.needsUpdate=m.instanceColor!.needsUpdate=true;
        m.computeBoundingSphere();
      }
    }
    // The anatomical section already shows the folded lip on the cane.
    lip.visible=!section.visible;
    if(!lip.visible)return;
    // Section through the lower lip. Follow the same moving underside
    // and magnification as bend(), spanning the solver's support patch.
    const center=500*(p.lipStart+p.lipEnd),half=500*(p.lipEnd-p.lipStart);
    const depth=6-1000*row[WIDTH+265]!,pos=lip.geometry.getAttribute("position");
    for(let i=0;i<pos.count;i++){
      const dx=rest.getY(i)*7,x=center+dx;
      const z=-rest.getZ(i)*(10+1000*row[WIDTH+266]!); // preserve outward winding
      const face=reedBack(row,p,x,z,view==="tip"?6:1);
      const free=depth*(rest.getX(i)-.63)+.19*dx;
      const patch=-.085*Math.max(0,Math.abs(dx)-half)**2-.035*z*z;
      pos.setXYZ(i,model.tip+x,face+Math.min(free,patch),z);
    }
    pos.needsUpdate=true;
    lip.geometry.computeVertexNormals();lip.geometry.computeBoundingSphere();
  };
}
