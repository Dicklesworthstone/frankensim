import * as T from "three";
import { AIRWAY, LIP, WIDTH, gapAt, type Geometry } from "./engine";
import { beakHeight } from "./instrument";

// Sagittal section at the blade. Millimetres, +x towards the bell, +y
// towards the palate, +z towards the player's right. Anatomical landmarks
// are estimates. The inputs to the moving surfaces are live solver probes.
type Point=[number,number,number];
// Keep the apex at +56 mm above the full-inspiration carina. The
// diaphragm apex is at -136 mm at full inflation. Anchor the top and
// distribute the remaining volume change across the two radial axes.
export function lungPose(row:Float32Array){
  const reserve=1000*row[WIDTH+267]!;
  const excursion=1000*row[WIDTH+271]!;
  const length=(92+excursion)/192;
  const radial=Math.sqrt((1.2+reserve)/(6.2*length));
  const carina=-227+56*(1-length);
  return {reserve,length,radial,carina};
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
  // Tracheal rings lead down to an asymmetric carina. Cut away the
  // anterior wall of each lung to expose the lobar bronchial tree.
  const trachea=new T.Group();
  thorax.add(trachea);trachea.position.set(-69,-108,0);
  tube(trachea,[[0,0,0],[-2,-55,0],[0,-119,0]],8.2,airway);
  for(let j=0;j<18;j++){
    const ring=part(trachea,new T.TorusGeometry(8.35,.95,8,32,5.21),cartilage);
    ring.rotation.set(Math.PI/2,0,-2.6);
    ring.position.set(-2*Math.sin(j*Math.PI/17),-4-6.42*j,0);
  }
  const lungs=new T.Group();thorax.add(lungs);
  const red=material(0xae5353),pink=material(0xc56660),dark=material(0x8c3e41);
  for(const s of [-1,1]){
    const right=s>0;
    // Parametric sections of each lobe. The mediastinal face is concave
    // and the apex narrower than the costal margin. The oblique fissure
    // slopes down towards the anterior chest.
    const lobes=right?3:2;
    for(let k=0;k<lobes;k++){
      const xyz:number[]=[],idx:number[]=[];
      const m=44,n=18;
      for(let j=0;j<=n;j++)for(let i=0;i<=m;i++){
        const theta=Math.PI*.5+Math.PI*i/m;
        const x=Math.cos(theta),z=Math.sin(theta);
        const seam=.60+.16*x;
        const edges=right?[.001,.38+.035*x,seam,.999]:[.001,seam,.999];
        const t=T.MathUtils.lerp(edges[k]!,edges[k+1]!,j/n);
        const r=Math.pow(Math.max(0,Math.sin(Math.PI*t*.72)),.53);
        const d=(x+1)*r;
        const notch=right?0:18*Math.exp(-((t-.68)**2)/.02)*(1-z)*d;
        xyz.push(4+87*r*x-8*t,56-218*t+32*t**5*(1-z*z)+6*x-k*1.7,
          s*(59+9*t+49*r*z+notch));
        if(i&&j){
          const b=xyz.length/3-1;
          idx.push(b-m-2,b-1,b,b,b-m-1,b-m-2);
        }
        if(i===m && j){
          // Seal the anterior cut with a section, leaving the
          // bronchi visible from the same direction as the mouth.
          const a=j*(m+1)+i,b=j*(m+1)+m-i;
          idx.push(a,a-m-1,b,b,a-m-1,b-m-1);
        }
      }
      const g=new T.BufferGeometry();
      g.setAttribute("position",new T.Float32BufferAttribute(xyz,3));g.setIndex(idx);g.computeVertexNormals();
      part(lungs,g,[pink,red,dark][k]!);
    }
    const y=right?-35:-24;
    tube(lungs,[[0,5,0],[0,-7,s*9],[7,y,s*42],[7,-67,s*62],[7,-113,s*77]],5.5,airway);
    for(let i=0;i<5;i++){
      const a:Point=[7,y-12*i,s*(42+6*i)],b:Point=[12,19-33*i,s*(62+i*7)];
      tube(lungs,[a,[10,(a[1]+b[1])/2,b[2]-8*s],b],3.5,cartilage);
      for(const dir of [-1,1])tube(lungs,[b,[14,b[1]+7,b[2]+7*s*dir],
        [16,b[1]+14-i*6,b[2]+14*s*dir]],1.45,cartilage);
    }
  }
  const diaphragm=new T.Group();lungs.add(diaphragm);
  for(const s of [-1,1]){
    const dome=part(diaphragm,new T.SphereGeometry(1,48,24,0,Math.PI*2,0,Math.PI/2),muscle);
    dome.position.set(-4,-176,57*s);dome.scale.set(98,40,66);
    for(let j=0;j<9;j++){
      const a=j*Math.PI/9;
      tube(diaphragm,Array.from({length:11},(_,i)=>{
        const b=.32+i*.119;
        return [-4+99*Math.sin(b)*Math.sin(a),-176+41*Math.cos(b),s*(57+67*Math.sin(b)*Math.cos(a))] as Point;
      }),.74,fibre);
    }
  }
  // The beak is fixed. Bake the transverse contour once and let the
  // lip corners separate beside it, leaving the centre seal in place.
  const ease=T.MathUtils.smoothstep;
  const corner=(z:number)=>ease(Math.abs(z),10,13);
  const commissure=-4; // estimated meeting height beside the mouthpiece
  const lips=[seal,border].map(mesh=>{
    const p=mesh.geometry.getAttribute("position");
    const closed=new Float32Array(p.count),weight=new Float32Array(p.count);
    for(let i=0;i<p.count;i++){
      const x=p.getX(i),y=p.getY(i),z=p.getZ(i)+mesh.position.z;
      const top=beakHeight(profile,x,0),side=corner(z);
      const face=T.MathUtils.lerp(beakHeight(profile,x,z),commissure,side);
      const mobile=1-ease(y-top,1,14);
      closed[i]=Math.max(face,y+(face-top)*mobile);
      weight[i]=side*mobile;
    }
    return {mesh,p,closed,weight};
  });
  const pad=fold.geometry.getAttribute("position"),padRest=pad.clone();
  const start=1000*profile.lipStart,end=1000*profile.lipEnd;
  const hinge=v(-76,-22);
  let seen=NaN,open=NaN,previousIntake=NaN;
  return (row:Float32Array,chest:boolean)=>{
    thorax.visible=chest;inlet.visible=chest;
    const {length,radial,carina}=lungPose(row);
    trachea.scale.y=(-108-carina)/119;
    lungs.position.set(-69,carina,0);
    lungs.scale.set(radial,length,radial);
    // Pivot about the condyle. The 85 mm arm reaches the incisor at
    // x=9. Applying a second translation would move the hinge too.
    const lift=.47-row[LIP+1]!*1000;
    jaw.rotation.z=lift/85;
    jaw.position.copy(hinge).applyQuaternion(jaw.quaternion).negate().add(hinge);
    // Scale the illustrative corner opening against the solver's intake
    // capacity (two 10 x 5 mm slots, 0.65 contraction, 1500 Pa).
    const capacity=.65*2*.010*.005*Math.sqrt(2*1500/1.204);
    const halfGap=2.5*T.MathUtils.clamp(row[WIDTH+276]!/capacity,0,1);
    if(halfGap!==previousIntake){
      for(const {mesh,p,closed,weight} of lips){
        for(let i=0;i<p.count;i++)p.setY(i,closed[i]!+halfGap*weight[i]!);
        p.needsUpdate=true;mesh.geometry.computeVertexNormals();
      }
      previousIntake=halfGap;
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
      const free=y+(1-mobile)*lift+mobile*(face+9.3-depth);
      pad.setY(i,Math.min(face,free));
      pad.setZ(i,z-fold.position.z);
    }
    pad.needsUpdate=true;fold.geometry.computeVertexNormals();
    const n=row[AIRWAY+2]!;
    const area=(u:number)=>n?row[AIRWAY+3+Math.round((n-1)*u)]!*1e6:200;
    const height=T.MathUtils.clamp((200-area(.74))/25,-9,7);
    const clearance=Math.max(0,2-row[WIDTH+272]!*1000);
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
