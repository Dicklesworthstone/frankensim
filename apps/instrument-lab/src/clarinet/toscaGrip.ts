import * as T from "three";
import { KEYS, LIP, WIDTH, gapAt, type Geometry } from "./engine";
import type { instrument } from "./instrument";

const v=(x=0,y=0,z=0)=>new T.Vector3(x,y,z);
const up=v(0,1,0),axial=v(1);
const clamp=T.MathUtils.clamp;
const bone=0xffe6bb,cartilage=0xa1ccc2,ligament=0xa4784e;
const skin=0xbc7655,nail=0xe9a78a,pulp=0xf2b54f;
const flexor=0xe25639,extensor=0x4bb7bc,silver=0xe6e3d6;

// Loft all ten digits in one dynamic buffer. Cross-sections stay normal
// to the bone centreline. Flatten the pulp against the actual seat.
function envelope(group:T.Group){
  const around=16,cap=5,steps=8,rings=cap+4*steps+1;
  const geometry=new T.BufferGeometry(),indices:number[]=[];
  const pos=new T.BufferAttribute(new Float32Array(10*rings*around*3),3);
  for(let d=0;d<10;d++)for(let j=0;j<rings-1;j++)for(let k=0;k<around;k++){
    const a=(d*rings+j)*around+k,b=(d*rings+j)*around+(k+1)%around;
    indices.push(a,b,a+around,b,b+around,a+around);
  }
  geometry.setIndex(indices);geometry.setAttribute("position",pos);
  const mesh=new T.Mesh(geometry,new T.MeshStandardMaterial({color:skin,roughness:.56}));
  mesh.layers.set(1);mesh.frustumCulled=false;
  mesh.castShadow=mesh.receiveShadow=true;
  group.add(mesh);
  const path=new T.CatmullRomCurve3(),t=v(),u=v(),w=v(),mid=v(),a=v();
  const cos=Array.from({length:around},(_,i)=>Math.cos(2*Math.PI*i/around));
  const sin=Array.from({length:around},(_,i)=>Math.sin(2*Math.PI*i/around));
  function digit(id:number,bones:T.Vector3[],normal:T.Vector3,r:number,depth:number){
    path.points=bones;
    for(let j=-cap;j<=4*steps;j++){
      const f=Math.max(0,j)/(4*steps);
      path.getPoint(f,mid);path.getTangent(f,t);
      u.crossVectors(t,axial).normalize();w.crossVectors(t,u);
      const bend=j/steps;
      const theta=Math.min(0,j)*Math.PI/(2*cap);
      mid.addScaledVector(t,r*Math.sin(theta));
      const joint=Math.exp(-15*(bend-1)**2)+Math.exp(-12*(bend-2)**2);
      const knuckle=.18*Math.exp(-9*(bend-3)**2);
      const width=r*Math.cos(theta)*(.96+.26*f+.08*joint+knuckle)*Math.min(1,(4*steps-j)/2);
      for(let i=0;i<around;i++){
        a.copy(mid).addScaledVector(u,width*cos[i]!).addScaledVector(w,width*sin[i]!);
        if(j<steps){
          const gap=depth+a.dot(normal)-bones[0]!.dot(normal);
          if(gap<0)a.addScaledVector(normal,-gap);
        }
        pos.setXYZ((id*rings+j+cap)*around+i,a.x,a.y,a.z);
      }
    }
  }
  function update(visible:boolean){
    mesh.visible=visible;
    if(!visible)return;
    pos.needsUpdate=true;
    geometry.computeVertexNormals();
    geometry.computeBoundingSphere();
  }
  return {digit,update};
}

// All parts share the instrument's local millimetre frame. This is a
// reconstruction from the reduced coordinates, never an input to the voice.
export function performer(model:ReturnType<typeof instrument>,p:Geometry){
  const group=new T.Group();
  model.group.add(group);
  const pose=new T.Object3D(),direction=v(),tint=new T.Color();
  const material=new T.MeshStandardMaterial({roughness:.57,metalness:.03});
  const surface=envelope(group);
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
  const joints=batch(new T.SphereGeometry(1,20,14),158);
  // Anatomy uses up to 19 shafts per digit, three per duplicate
  // paddle and one for the thumb roll. Include all ten digits.
  const shafts=batch(new T.LatheGeometry([
    new T.Vector2(0,-.5),new T.Vector2(.74,-.46),new T.Vector2(.92,-.36),
    new T.Vector2(1,.12),new T.Vector2(.97,.39),new T.Vector2(.78,.46),new T.Vector2(0,.5)
  ],18),10*19+7*3+1);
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
  const paddles=new Map<number,T.Vector3>([
    [3,v(247,23,12)],[10,v(234,22,15)],[7,v(335,-20,16)],
    [12,v(281,-23,13)],[17,v(269,-23,13)],
    [20,v(145,23,13)],[21,v(146,16,21)]
  ]);
  const landings=new Map<number,T.Vector3>();
  const normal=p.holes.map(h=>v(0,Math.sin(h.azimuth),Math.cos(h.azimuth)));
  function keywork(row:Float32Array){
    for(const [id,{arm,point}] of model.touches){
      const touch=point.clone().applyQuaternion(arm.quaternion).add(arm.position);
      const home=paddles.get(id);
      if(!home){landings.set(id,touch);continue;}
      const lift=row[KEYS+id-1]!;
      const tip=home.clone();
      tip.x+=offset;
      tip.addScaledVector(v(0,tip.y,tip.z).normalize(),-2.2*(id===3?1-lift:lift));
      // Offset the shaft so it stays outside the body across the joint.
      const shaft=v(touch.x,tip.y,tip.z);
      link(shaft,tip,silver,.93);
      const corner=v(touch.x,tip.y,touch.z);
      link(shaft,corner,silver,.93);
      link(corner,touch,silver,.93);
      oval(tip,silver,5,2.2,4.1,v(0,tip.y,tip.z).normalize());
      landings.set(id,tip);
    }
  }
  function hand(row:Float32Array,left:boolean,cut:boolean){
    const side=left?1:-1;
    const wrist=v((left?207:316)+offset,side*94,-16);
    const bases:T.Vector3[]=[];
    for(const i of left?[1,2,3,7,0]:[4,5,6,8,-1]){
      const thumb=i<=0,little=i===7||i===8;
      const k=WIDTH+12*i;
      const probe=(j:number)=>i<0?0:row[k+j]!;
      const id=probe(8);
      const compression=1000*(probe(6)+probe(7));
      const radius=thumb?9:little?6.1:7.35;
      let axis:T.Vector3,point:T.Vector3;
      if(i<0){
        point=v(258+offset,-3,-21);axis=v(0,0,-1);
      }else if(little){
        point=landings.get(probe(9))!.clone().lerp(landings.get(id)!,probe(10));
        axis=v(0,point.y,point.z).normalize();
        point.addScaledVector(axis,1.65+Math.max(0,-1000*probe(0)));
      }else{
        axis=normal[id-1]!.clone();
        point=model.centers[id-1]!.clone().addScaledVector(axis,Math.max(0,-1000*probe(0)));
      }
      // A thumb can rock onto the vent while the primary hole stays
      // closed. The two index rolls instead move onto their side banks.
      const roll=i===0?9:i===1?10:i===4?11:-1;
      if(roll>=0){
        const j=WIDTH+12*roll;
        const u=clamp((row[j]!+.0014)/.0036,0,1);
        if(u>.001){
          const key=landings.get(row[j+8]!)!;
          const n=v(0,key.y,key.z).normalize();
          const seat=key.clone().addScaledVector(n,2);
          if(thumb){
            const contact=seat.clone().addScaledVector(n,3.5);
            const start=point.clone().addScaledVector(axis,5);
            link(start,start.clone().lerp(contact,u),cut?pulp:skin,4.7,5);
          }else{
            point.lerp(seat,u);axis.lerp(n,u).normalize();
          }
        }
      }
      const thickness=radius-compression;
      const tip=point.clone().addScaledVector(axis,thickness);
      // Reconstruct the three links from the reported angular excursions.
      // Small lateral splay brings the metacarpals together at the palm.
      const spread=clamp((wrist.x-tip.x)*.005,-.28,.28);
      const baseAngle=-.60+probe(3);
      const middle=baseAngle+.88+probe(4);
      const distal=middle+.58+probe(5);
      const length=thumb?62:little?68:i===2||i===5?94:i===3||i===6?87:90;
      const path=[tip];
      function extend(angle:number,fraction:number){
        const d=v(spread,side*Math.cos(angle),(thumb?-1:1)*Math.sin(angle)).normalize();
        path.push(path.at(-1)!.clone().addScaledVector(d,length*fraction));
      }
      extend(distal,.20);extend(middle,.31);extend(baseAngle,.49);
      const mcp=path[3]!;
      bases.push(mcp);
      const root=wrist.clone().lerp(mcp,thumb?.12:.36);
      path.push(root);
      if(!cut){
        surface.digit(i<0?9:i,path,axis,radius,thickness);
        const along=path[1]!.clone().sub(tip).normalize();
        const dorsal=axis.clone().addScaledVector(along,-axis.dot(along)).normalize();
        oval(tip.clone().addScaledVector(along,radius*.38).addScaledVector(dorsal,radius*.91),
          nail,radius*.66,1.35,radius*.81,dorsal);
      }else{
        oval(tip,pulp,radius*.89,thickness,radius,axis);
        for(let j=1;j<path.length;j++){
          const a=path[j-1]!,b=path[j]!;
          const r=radius*(.29+.027*j);
          link(a,b,bone,r,r);
          oval(b,cartilage,r*1.49);
          // Paired collateral ligaments run either side of each joint.
          if(j<4)for(const sign of [-1,1]){
            const shift=sign*r*1.26;
            link(b.clone().lerp(a,.19).addScaledVector(axial,shift),
              b.clone().lerp(path[j+1]!,.15).addScaledVector(axial,shift),ligament,.72);
          }
          for(const sign of [-1,1]){
            const tendon=sign<0?flexor:extensor,load=probe(sign<0?2:11);
            link(a.clone().addScaledVector(axis,sign*(r+2)),
              b.clone().addScaledVector(axis,sign*(r+2)),tendon,.68+.095*Math.min(6,load),1);
          }
        }
      }
    }
    if(!cut){
      const palm=wrist.clone().lerp(bases[1]!,.50);
      const long=v(0,side,-.91).normalize();
      palm.x=(bases[0]!.x+bases[3]!.x)*.5;
      oval(palm,skin,39,29,15,long);
      const thumb=bases[4]!;
      const heel=palm.clone().lerp(thumb,.5);
      const muscle=thumb.clone().sub(heel);
      oval(heel,skin,12,muscle.length(),11,muscle.normalize());
      oval(wrist,skin,28,17,15,long);
      // A dark cuff gives the isolated hand study a clean cut plane.
      oval(wrist.clone().addScaledVector(long,6),0xe5dccb,30,8,17,long);
      oval(wrist.clone().addScaledVector(long,12),0x283045,32,10,19,long);
    }else for(const a of bases)link(a.clone().lerp(wrist,.64),wrist,bone,4);
  }
  return (row:Float32Array,view:string,mode:number)=>{
    group.visible=mode!==0 && (view==="body"||view==="keys"||view==="tip");
    if(!group.visible)return;
    joints.count=shafts.count=0;
    for(const seal of model.seals)seal.visible=false;
    if(view!=="tip"){
      keywork(row);
      hand(row,true,mode===2);hand(row,false,mode===2);
    }
    surface.update(view!=="tip" && mode===1);
    // Section through the lower lip. Follow the same moving underside
    // and magnification as bend(), spanning the solver's support patch.
    const center=500*(p.lipStart+p.lipEnd),half=500*(p.lipEnd-p.lipStart);
    const depth=clamp(5.7-.28*row[LIP]!,3.4,5.7),pos=lip.geometry.getAttribute("position");
    const edge=(i:number)=>{
      const blade=p.blade[i]!;
      return -8.3+1000*(blade.lay-blade.thickness[0]!-gapAt(row,p,i)*(view==="tip"?6:1));
    };
    for(let i=0;i<pos.count;i++){
      const dx=rest.getY(i)*7,x=center+dx,j=Math.floor(2*x);
      const face=T.MathUtils.lerp(edge(j),edge(j+1),2*x-j);
      const z=-rest.getZ(i)*10; // swap x/y and preserve outward winding
      const free=depth*(rest.getX(i)-.63)+.19*dx;
      const patch=-.085*Math.max(0,Math.abs(dx)-half)**2-.035*z*z;
      pos.setXYZ(i,model.tip+x,face+Math.min(free,patch),z);
    }
    pos.needsUpdate=true;
    lip.geometry.computeVertexNormals();lip.geometry.computeBoundingSphere();
    for(const m of [joints,shafts]){
      m.visible=m.count>0;
      if(!m.visible)continue;
      m.instanceMatrix.needsUpdate=m.instanceColor!.needsUpdate=true;
      m.computeBoundingSphere();
    }
  };
}
