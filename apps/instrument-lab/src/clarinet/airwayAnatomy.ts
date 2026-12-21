import * as T from "three";
import { AIRWAY, WIDTH, gapAt, type Geometry } from "./engine";
import adult from "../../../../data/anatomy/human/airway.json" with {type:"json"};
import { chest as buildChest } from "../windAnatomy";
import { oral } from "./toscaLive.worklet.js";
import { beakHeight } from "./instrument";

// Sagittal section at the blade. Millimetres, +x towards the bell, +y
// towards the palate, +z towards the player's right. Anatomical landmarks
// are estimates. The inputs to the moving surfaces are live solver probes.
type Point=[number,number,number];
const lever=adult.mandible_lever_m*1000;
const resting=adult.diaphragm_fraction*adult.resting_m3/adult.diaphragm_area_m2;

export function lungPose(row:Float32Array){
  // Shared chest uses millilitres above residual and millimetres of
  // central tendon travel from rest. The player reports SI from residual.
  const left=1e6*row[oral+8]!,right=1e6*row[oral+9]!;
  const descent=1000*(row[WIDTH+271]!-resting);
  return {left,right,descent};
}
const v=(x:number,y:number,z=0)=>new T.Vector3(x,y,z);
const material=(color:number,roughness=.57)=>new T.MeshStandardMaterial({color,roughness,side:T.DoubleSide});
const ivory=material(0xf7e6bf,.33),bone=material(0xd2b58c),muscle=material(0x9f3941),
  lining=material(0xd37569,.42),lip=material(0xab4147,.35),gum=material(0xd98479),
  airway=material(0x67b9ae),cartilage=material(0xbbd2c3),fibre=material(0xf2a482);

function part(parent:T.Group,geometry:T.BufferGeometry,mat:T.Material){
  const mesh=new T.Mesh(geometry,mat);
  mesh.layers.set(1);
  mesh.castShadow=mesh.receiveShadow=true;
  parent.add(mesh);
  return mesh;
}
function tube(parent:T.Group,path:Point[],r:number,mat:T.Material){
  const curve=new T.CatmullRomCurve3(path.map(p=>v(...p)));
  return part(parent,new T.TubeGeometry(curve,path.length*4,r,10,false),mat);
}
// A bevelled, sectioned solid with a smooth boundary through landmarks.
function section(parent:T.Group,profile:number[][],depth:number,z:number,mat:T.Material,steps=1){
  const curve=new T.CatmullRomCurve3(profile.map(([x,y])=>v(x!,y!)),true);
  const poly=new T.Shape(curve.getPoints(profile.length*6).map(p=>new T.Vector2(p.x,p.y)));
  const mesh=part(parent,new T.ExtrudeGeometry(poly,{depth,steps,bevelSegments:4,bevelSize:.38,bevelThickness:.5}),mat);
  mesh.position.z=z-depth;
  return mesh;
}

// Interpolate the moving blade's half-millimetre stations and the
// transverse scrape. Beyond the cane, continue at its edge thickness.
export function reedBack(row:Float32Array,p:Geometry,x:number,z=0,scale=1){
  const sample=(i:number)=>{
    const b=p.blade[i]!,u=Math.min(8,Math.abs(z)*.008/b.radius),j=Math.min(7,Math.floor(u));
    const depth=T.MathUtils.lerp(b.thickness[j]!,b.thickness[j+1]!,u-j);
    return -8.3+1000*(b.lay-depth-gapAt(row,p,i)*scale);
  };
  const i=Math.floor(2*x);
  return T.MathUtils.lerp(sample(i),sample(i+1),2*x-i);
}

export function airwayAnatomy(parent:T.Group,tip:number,profile:Geometry){
  const head=new T.Group(),thorax=new T.Group(),jaw=new T.Group(),upper=new T.Group();
  jaw.name="Mandible";
  head.position.x=tip;head.add(jaw,thorax);parent.add(head);
  head.add(upper);
  // The far buccal wall closes the cavity behind the section plane.
  section(head,[[-102,23],[-80,15],[-52,18],[-24,32],[14,23],[17,-18],
    [5,-39],[-52,-57],[-68,-96],[-82,-92],[-96,-52]],8,-36,material(0x4e1927));
  // Alveolar ridge, hard and soft palate, uvula and posterior wall.
  section(head,[[-81,8],[-60,15],[-38,24],[-18,24],[-3,17],[9,16],[12,23],
    [5,34],[-23,39],[-55,32],[-76,19]],15,-1,lining);
  section(head,[[-62,20],[-33,27],[-12,25],[6,21],[5,30],[-14,35],[-43,31]],10,0,bone);
  section(head,[[-83,5],[-75,14],[-65,16],[-51,17],[-67,10],[-76,4],[-80,-3]],8,.4,lip);
  section(head,[[-108,32],[-95,18],[-94,-6],[-93,-50],[-80,-90],
    [-76,-109],[-85,-108],[-104,-62],[-110,-20]],15,-4,lining);
  section(jaw,[[-82,-18],[-65,-45],[-28,-47],[4,-35],[10,-26],[16,-32],[16,-45],
    [3,-57],[-59,-63],[-81,-55],[-88,-26]],12,-4,bone);
  section(jaw,[[-56,-43],[-32,-32],[1,-28],[9,-20],[13,-25],[7,-37],[-20,-47]],11,-2,gum);
  // Cut through the dental arch. Incisor edges make the upper stop.
  // The lower incisors support the folded lip, clear of the cane.
  for(const side of [-1,1]){
    const root=side===1?head:jaw;
    for(let i=0;i<6;i++){
      const x=9-2.28*i-1.39*i*i,z=-4-5.6*i;
      const y=side===1?3+1.9*i:-19-1.58*i;
      const crown=section(root,[[-2.4,1],[-1.6,0],[1.8,0],[2.5,1],[3.2,7],
        [2.8,11],[.2,21],[-2.1,13],[-3.5,9]],7,3.5,ivory);
      crown.position.x=x;crown.position.y=y;crown.position.z+=z;
      crown.rotation.y=-.21*i;crown.scale.y=side*(i<2?1:.8);
      if(i>1)crown.scale.x=1.45;
      if(side===1 && i===0){
        crown.name="Upper incisor";
        // Seat the rigid incisal edge as a whole, including the bevel.
        const edge=crown.geometry.getAttribute("position");
        let stop=-Infinity;
        for(let j=0;j<edge.count;j++){
          const h=beakHeight(profile,x+edge.getX(j),crown.position.z+edge.getZ(j));
          stop=Math.max(stop,h-edge.getY(j));
        }
        crown.position.y=stop;
      }
    }
  }
  const seal=section(upper,[[12,14],[13,2.3],[16,3.6],[23,7],[24,12],[21,17],[19,25],[15,26]],20,0,lining,20);
  const border=section(upper,[[15,3.2],[19,4.3],[23,6],[24,10],[22,13],[19,9],[15,8]],20,1,lip,20);
  seal.name="Upper lip";
  section(upper,[[16,10],[20,11],[21,16],[18,21],[15,17]],6,.5,muscle);
  section(head,[[14,24],[21,16],[23,20],[24,26],[34,32],[32,37],[25,38],[15,34]],
    13,0,material(0xd89774));
  section(jaw,[[1,-25],[4,-19],[7,-18],[12,-19],[19,-14],[22,-17],[19,-26],[15,-34],[11,-30]],10,-1,lining);
  section(jaw,[[14,-18],[19,-13],[22,-15],[23,-20],[17,-24],[15,-23]],9,1,lip);
  const fold=section(head,[[4,-18],[5,-13],[8,-9],[11,-8],[15,-8.5],[19,-10],[22,-14],
    [20,-19],[15,-21],[11,-19],[8,-19]],20,.35,lining,20);
  fold.name="Rolled lip";
  section(jaw,[[18,-23],[21,-20],[22,-27],[24,-34],[20,-45],[10,-50],
    [-15,-54],[7,-43],[15,-33]],10,-.5,material(0xd89774));
  // Geniohyoid and mylohyoid sling under the tongue.
  for(let j=0;j<4;j++)tube(jaw,[[-60,-50-j,1],[-38,-42-j*2,1],
    [-15,-39-j*2,1],[3,-33-j*2,1]],.84,j===0?fibre:lip);
  section(head,[[-78,-53],[-72,-47],[-69,-61],[-62,-78],[-69,-82],[-75,-70]],9,0,cartilage);
  // The tongue is a muscular solid with one surface following the area
  // function and a flexible blade following the tip contact coordinate.
  const tongue=section(head,[[-71,-61],[-74,-34],[-74,-12],[-62,1],[-43,9],[-27,8],
    [-10,-6],[.6,-10],[2,-12],[-4,-16],[-19,-19],[-33,-31],[-52,-45],[-57,-63]],15,1,muscle);
  tongue.name="Tongue";
  const pos=tongue.geometry.getAttribute("position");
  const rest=pos.clone();
  tongue.geometry.computeBoundingBox();
  // The section's bevel extends past its landmarks. Sample the same
  // half-millimetre midline as the underside of the rendered reed.
  const underside=new Float64Array(2+Math.floor(2*tongue.geometry.boundingBox!.max.x));
  const arcs=Array.from({length:7},(_,j)=>{
    const t=j/6;
    const arc=tube(head,[[-56,-37,1.7],[-53+t*11,-25,1.7],[-62+36*t,-14,1.7],
      [-65+52*t,-6+8*Math.sin(Math.PI*t)-6*t,1.7]],.34,fibre);
    return {geometry:arc.geometry,rest:arc.geometry.getAttribute("position").clone()};
  });
  const inlet=section(head,[[-85,-88],[-78,-75],[-69,-76],[-57,-70],[-53,-86],
    [-57,-106],[-70,-113],[-81,-107]],13,-3,cartilage);
  tube(head,[[-85,-60,-5],[-79,-77,-5],[-70,-90,-5],[-69,-110,-5]],5,airway);
  // Keep the bronchi, five lobes, ribs and diaphragm of the shared
  // player in the tube's millimetre frame. Build only on first use.
  const respiration=new Float32Array(134);
  let lungs:ReturnType<typeof buildChest>|undefined;
  // The beak is fixed. Bake the transverse contour once and let the
  // lip corners separate beside it, leaving the centre seal in place.
  const ease=T.MathUtils.smoothstep;
  const corner=(z:number)=>ease(Math.abs(z),10,13);
  const commissure=-4; // estimated meeting height beside the mouthpiece
  const lips=[seal,border].map(mesh=>{
    const p=mesh.geometry.getAttribute("position");
    const closed=new Float32Array(p.count),weight=new Float32Array(p.count);
    const flesh=new Float32Array(p.count);
    for(let i=0;i<p.count;i++){
      const x=p.getX(i),y=p.getY(i),z=p.getZ(i)+mesh.position.z;
      const top=beakHeight(profile,x,0),side=corner(z);
      const face=T.MathUtils.lerp(beakHeight(profile,x,z),commissure,side);
      const mobile=1-ease(y-top,1,14);
      closed[i]=Math.max(face,y+(face-top)*mobile);
      weight[i]=side*mobile;
      // Shorten the 6 mm strip over the beak. Keep the seated face
      // fixed and taper the displacement into the immobile maxilla.
      const depth=closed[i]!-face;
      flesh[i]=(1-side)*Math.min(depth/6,1)*(1-ease(depth,6,15));
    }
    return {mesh,p,closed,weight,flesh};
  });
  const pad=fold.geometry.getAttribute("position"),padRest=pad.clone();
  const start=1000*profile.lipStart,end=1000*profile.lipEnd;
  const hinge=v(9-lever,-22);
  let seen=NaN,open=NaN,previousIntake=NaN,previousTop=NaN;
  return (row:Float32Array,chest:boolean)=>{
    thorax.visible=chest;inlet.visible=chest;
    if(chest){
      if(!lungs){
        lungs=buildChest();
        lungs.root.position.set(-69,-108,0);
        lungs.root.rotation.z=0;
        lungs.root.traverse(part=>part.layers.set(1));
        thorax.add(lungs.root);
      }
      const {left,right,descent}=lungPose(row);
      respiration[128]=left;respiration[129]=right;respiration[133]=descent;
      lungs.pose(respiration);
    }
    // Pivot about the condyle. The lower incisors are rigidly
    // attached to the mandible. The folded lip can deform separately.
    jaw.rotation.z=row[oral+1]!;
    const lift=lever*Math.sin(jaw.rotation.z);
    jaw.position.copy(hinge).applyQuaternion(jaw.quaternion).negate().add(hinge);
    // Scale the illustrative corner opening against the solver's intake
    // capacity (two 10 x 5 mm slots, 0.65 contraction, 1500 Pa).
    const capacity=.65*2*.010*.005*Math.sqrt(2*1500/1.204);
    const halfGap=2.5*T.MathUtils.clamp(row.at(-3)!/capacity,0,1);
    const top=1000*row[oral+4]!,bottom=1000*row[oral+5]!;
    if(halfGap!==previousIntake || top!==previousTop){
      for(const {mesh,p,closed,weight,flesh} of lips){
        for(let i=0;i<p.count;i++)p.setY(i,closed[i]!+halfGap*weight[i]!-top*flesh[i]!);
        p.needsUpdate=true;mesh.geometry.computeVertexNormals();
      }
      previousIntake=halfGap;previousTop=top;
    }
    // Roll the lower lip over the incisors. The deep face follows the
    // jaw while the shallow face yields against the moving reed.
    const depth=1000*row[WIDTH+265]!,spread=1000*row[WIDTH+266]!;
    for(let i=0;i<pad.count;i++){
      const x=padRest.getX(i),y=padRest.getY(i),mobile=ease(y,-19,-10);
      const z=(padRest.getZ(i)+fold.position.z)*(1+mobile*spread/10);
      const side=corner(z);
      const distance=Math.max(0,start-x,x-end);
      const back=reedBack(row,profile,x,z)-.085*distance*distance;
      const face=T.MathUtils.lerp(back,commissure-halfGap,side);
      const pinch=4*mobile*(1-mobile)*bottom*(1-side);
      const free=y+(1-mobile)*lift+mobile*(face+9.3-depth)+pinch;
      pad.setY(i,Math.min(face,free));
      pad.setZ(i,z-fold.position.z);
    }
    pad.needsUpdate=true;fold.geometry.computeVertexNormals();
    const n=row[AIRWAY+2]!;
    const area=(u:number)=>n?row[AIRWAY+3+Math.round((n-1)*u)]!*1e6:200;
    const height=T.MathUtils.clamp((200-area(.74))/25,-9,7);
    const clearance=row[oral]!*1000;
    let changed=seen!==height || open!==clearance;
    for(let i=0;i<underside.length;i++){
      const blade=profile.blade[i]!;
      const y=-8.3+1000*(blade.lay-blade.thickness[0]!-gapAt(row,profile,i));
      changed ||= underside[i]!==y;
      underside[i]=y;
    }
    if(!changed)return;
    seen=height;open=clearance;
    const deform=(x:number,y:number)=>{
      const tip=T.MathUtils.smoothstep(x,-18,.2)*T.MathUtils.smoothstep(y,-20,-10);
      const free=y+height*Math.exp(-((x+37)**2)/370)*T.MathUtils.smoothstep(y,-27,4)
        +tip*(underside[0]!-clearance+10);
      if(x < -2)return free;
      const u=Math.max(0,2*x),i=Math.floor(u);
      const face=T.MathUtils.lerp(underside[i]!,underside[i+1]!,u-i);
      // Round away ahead of the tip, keeping the compressed surface
      // tangent to the cane while the contact coordinate is loaded.
      return Math.min(free,face-clearance+Math.min(0,x)**2);
    };
    for(let i=0;i<pos.count;i++)pos.setY(i,deform(rest.getX(i),rest.getY(i)));
    pos.needsUpdate=true;tongue.geometry.computeVertexNormals();
    for(const arc of arcs){
      const q=arc.geometry.getAttribute("position");
      for(let i=0;i<q.count;i++)q.setY(i,deform(arc.rest.getX(i),arc.rest.getY(i)));
      q.needsUpdate=true;
    }
  };
}
