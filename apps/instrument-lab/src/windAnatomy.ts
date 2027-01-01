// Millimetres. X downstream, Y up through the drills, Z to the player's
// right. The surfaces illustrate the reduced anatomical coordinates. There
// is no second animation clock, motion capture, or pitch input here.
import * as T from "three";
import {mergeGeometries} from "three/examples/jsm/utils/BufferGeometryUtils.js";
import {hands} from "./dudukHands.ts";
import {contactForce,digitAt} from "./windContacts.ts";
import {spreading} from "./anatomy/softNormals.ts";
export {contactForce,digitAt};
import adult from "../../../data/anatomy/human/airway.json" with {type:"json"};
export { Part, chest, dentition };

export type Region="grip"|"joints"|"pad"|"mouth"|"seal"|"chest"|"player"|"balance";
export type Gesture={rig:number[][];pose:Float32Array;region:Region;hole:number;labels:boolean};
const {PI,sin,cos,sqrt,pow,abs,exp}=Math;
const V=T.Vector3,clamp=T.MathUtils.clamp;
type XYZ=[number,number,number];
type XY=[number,number];
const pearl=0xffefcc,cartilage=0x95b5ac,bone=0xe6bc83,coral=0xc4564f;
const flesh=0xd38c70,blood=0x792d34,rose=0xe68972;
const lean=24*PI/180;
const material=new T.MeshStandardMaterial({vertexColors:true,roughness:.56,side:T.DoubleSide});
const bell=(x:number)=>exp(-x*x);
function polish<M extends T.Mesh>(mesh:M){
  mesh.castShadow=mesh.receiveShadow=true;
  return mesh;
}

// One draw per rigid or deforming anatomical part. The cut surfaces have
// a rolled edge so orbiting the section shows the actual depth of a wall.
class Part {
  /** `fine`: points along a drawn outline for each one of the usual five. A close view of the cut needs four times as many. */
  readonly fine:number;
  pieces:T.BufferGeometry[]=[];
  constructor(fine=1){this.fine=fine;}
  add(geometry:T.BufferGeometry,colour:number){
    const g=geometry.index?geometry:geometry.setIndex(Array.from({length:geometry.attributes.position!.count},(_,i)=>i));
    const a=g.attributes.position!,v=new Float32Array(a.count*3),c=new T.Color(colour);
    for(let i=0;i<a.count;i++)c.toArray(v,3*i);
    g.setAttribute("color",new T.BufferAttribute(v,3));
    g.deleteAttribute("uv");
    this.pieces.push(g);
  }
  cord(points:XYZ[],r:number,colour:number,steps=14){
    const path=new T.CatmullRomCurve3(points.map(p=>new V(...p)));
    this.add(new T.TubeGeometry(path,steps,r,10,false),colour);
  }
  /** `cuts` divides the depth, for a wall that will bend along it. */
  section(pts:XY[],colour:number,z=0,depth=12,edge=.45,steps=5,cuts=1){
    const curve=new T.CatmullRomCurve3(pts.map(([x,y])=>new V(x,y,0)),true);
    const shape=new T.Shape(curve.getSpacedPoints(pts.length*steps*this.fine).map(v=>new T.Vector2(v.x,v.y)));
    const g=new T.ExtrudeGeometry(shape,{depth,steps:cuts,bevelSize:edge,bevelThickness:edge,bevelSegments:3});
    this.add(g.translate(0,0,z-depth-edge),colour);
  }
  oval(x:number,y:number,z:number,a:number,b:number,c:number,colour:number,angle=0){
    // Submillimetre papillae occupy only a few pixels, even in Mouth.
    const fine=Math.max(a,b,c)<.5;
    this.add(new T.SphereGeometry(1,fine?10:22,fine?7:14).scale(a,b,c).rotateZ(angle).translate(x,y,z),colour);
  }
  spindle(a:T.Vector3,b:T.Vector3,r:number,s:number,colour:number){
    const m=a.clone().lerp(b,.5),axis=b.clone().sub(a);
    const q=new T.Quaternion().setFromUnitVectors(new V(0,1,0),axis.clone().normalize());
    const g=new T.SphereGeometry(1,28,24).scale(r,axis.length()/2,s);
    this.add(g.applyQuaternion(q).translate(m.x,m.y,m.z),colour);
  }
  /** A muscle along `path`, each point with the way out from the bone under it, so that the belly lies flat on the bone.
   *  It is red from `red[0]` to `red[1]` of its length, `wide` and `thick` across at the fullest place, and tendon beyond. */
  muscle(path:[T.Vector3,T.Vector3][],wide:number,thick:number,red:[number,number],colour:number,tendon=2.4){
    const line=new T.CatmullRomCurve3(path.map(([p])=>p),false,"centripetal"),n=52,m=36,last=path.length-1;
    const g=new T.CylinderGeometry(1,1,1,m,n,true),p=g.attributes.position!,rgb=new Float32Array(3*p.count);
    const flesh=new T.Color(colour),cord=new T.Color(pearl),tone=new T.Color();
    for(let i=0;i<=n;i++){
      const t=i/n,q=line.getPoint(t),along=line.getTangent(t),k=Math.min(last-1,Math.floor(t*last));
      const out=path[k]![1].clone().lerp(path[k+1]![1],t*last-k).projectOnPlane(along).normalize(),side=along.clone().cross(out);
      const x=clamp((t-red[0])/(red[1]-red[0]),0,1),belly=pow(Math.sin(Math.PI*pow(x,.88)),.8);
      for(let j=0;j<=m;j++){
        // Fibres run in bundles, a little askew to the length, and the red ends in fingers on the tendon.
        const a=2*Math.PI*j/m,grain=Math.cos(12*a+7*t)*.6+Math.cos(5*a-4*t)*.4;
        const a1=(tendon*1.35+(wide-tendon*1.35)*belly)*(1+.022*grain*belly),b1=(tendon*.8+(thick-tendon*.8)*belly)*(1+.022*grain*belly);
        const at=i*(m+1)+j,u=a1*Math.cos(a),w=b1*Math.sin(a);
        p.setXYZ(at,q.x+side.x*u+out.x*w,q.y+side.y*u+out.y*w,q.z+side.z*u+out.z*w);
        const ends=Math.min(x,1-x)+.035*Math.cos(6*a+1.3);
        tone.copy(cord).lerp(flesh,T.MathUtils.smoothstep(ends,.03,.17)).multiplyScalar(1+.11*grain*belly).toArray(rgb,3*at);
      }
    }
    g.computeVertexNormals();
    // The seam along the back is one surface.
    const way=g.attributes.normal!,first=new V(),other=new V();
    for(let i=0;i<=n;i++){
      const a=i*(m+1),b=a+m;
      first.fromBufferAttribute(way,a).add(other.fromBufferAttribute(way,b)).normalize();
      way.setXYZ(a,first.x,first.y,first.z);way.setXYZ(b,first.x,first.y,first.z);
    }
    this.add(g,colour);
    g.setAttribute("color",new T.BufferAttribute(rgb,3));
  }
  build(parent:T.Group){
    const g=mergeGeometries(this.pieces);
    const m=polish(new T.Mesh(g,material));
    parent.add(m);
    this.pieces.length=0;
    return m;
  }
}

// A regular surface with separate seam vertices only for open sections.
function grid(rows:number,cols:number,closed=true){
  const n=cols+(closed?0:1),count=(rows+1)*n;
  const g=new T.BufferGeometry(),index:number[]=[];
  const xyz=new T.BufferAttribute(new Float32Array(3*count),3);
  const rgb=new T.BufferAttribute(new Float32Array(3*count),3);
  for(let j=0;j<rows;j++)for(let k=0;k<cols;k++){
    const a=j*n+k,b=j*n+(k+1)%n;
    index.push(a,b,a+n,b,b+n,a+n);
  }
  g.setIndex(index);
  g.setAttribute("position",xyz);g.setAttribute("color",rgb);
  function finish(repaint=false){
    xyz.needsUpdate=true;
    if(repaint)rgb.needsUpdate=true;
    g.computeVertexNormals();g.computeBoundingSphere();
  }
  return {g,xyz,rgb,finish};
}
// Shade a closed tube as one surface. Its last column of points lies on the
// first, and the faces take the first, or the shading would break there.
function rounded(g:T.BufferGeometry,sides:number){
  const index=g.index!;
  for(let i=0;i<index.count;i++)if(index.getX(i)%(sides+1)===sides)index.setX(i,index.getX(i)-sides);
  g.computeVertexNormals();
  return g;
}
function deform(mesh:T.Mesh){
  const g=mesh.geometry,p=g.attributes.position as T.BufferAttribute,start=p.array.slice();
  p.setUsage(T.DynamicDrawUsage);
  return (warp:(x:number,y:number,z:number,i:number)=>void)=>{
    for(let i=0;i<p.count;i++)warp(start[3*i]!,start[3*i+1]!,start[3*i+2]!,i);
    p.needsUpdate=true;
    g.computeVertexNormals();g.computeBoundingSphere();
  };
}

// One hemiarch. Individual incisor edges, canine cusp, paired posterior
// cusps and roots. Leave the midline open in the sagittal view.
function dentition(part:Part,up:number){
  const arch:XYZ[]=[[-9,4.1,4],[-12,11.2,3.3],[-17.2,16.5,3.7],[-23.6,19,3.7],
    [-30.7,20.5,3.8],[-39.5,22,5.1],[-49.8,23.1,5],[-59.3,23,4.4]];
  const edge=up*4.5;
  const root:XYZ[]=[];
  arch.forEach(([front,off,r],i)=>{
    const x=front-(up<0?2.2:0),z=-off;
    const height=i<3?10.4:i<5?8.5:7.3;
    const y=edge+up*(height+.5);
    root.push([x,y,z]);
    const a=i<2?2.65:r*.93,b=i<3?r:r*1.04;
    part.oval(x,y+up*2,z,a*.76,8.9,b*.75,bone,-.13*up);
    // One continuous crown from the cutting edge to the neck. The
    // anterior teeth flatten towards the edge. Premolars and molars
    // have an occlusal groove between the buccal and lingual cusps.
    const cols=i<2?56:32, rows=i<2?40:24;
    const crown=new T.SphereGeometry(1,cols,rows);
    part.add(crown,pearl);
    const p=crown.getAttribute("position"), c=crown.getAttribute("color");
    const neck=new T.Color(0xe9c399), enamel=new T.Color(0xfff6e4), gum=new T.Color(0xd99785);
    const tone=new T.Color();
    for(let j=0;j<p.count;j++){
      const t=(1+up*p.getY(j))/2;
      const curve=(v:number,n:number)=>Math.sign(v)*pow(abs(v),n);
      const cut=i<2;
      const u=curve(p.getX(j),cut?.46:.56),v=curve(p.getZ(j),cut?.46:.57);
      const depth=cut ? .63+.37*T.MathUtils.smoothstep(t,0,.38) : 1;
      const labial=cut ? (1-t)*(.65-.25*v*v) : 0;
      const groove=i<2 ? .32*v*v : i===2 ? .82*(u*u+v*v) :
        .9*bell(v/.26)+(i>=5?.42*bell(u/.24):0);
      const h=height*(cut?t**1.18:t)+groove*(1-T.MathUtils.smoothstep(t,.06,.29));
      p.setXYZ(j,x+labial+a*u*depth,edge+up*h,z+b*v*(1.01-.12*t));
      tone.copy(enamel).lerp(neck,T.MathUtils.smoothstep(t,.28,.93));
      // Less light between crowns, warmer reflected light near the gum.
      const interproximal=cut?v*v:u*u;
      tone.multiplyScalar(1-.29*interproximal**3-.19*T.MathUtils.smoothstep(t,.18,.66));
      tone.lerp(gum,.24*T.MathUtils.smoothstep(t,.21,.75));
      c.setXYZ(j,tone.r,tone.g,tone.b);
    }
    crown.computeVertexNormals();
    // Both sides of the parametric seam describe the same enamel.
    const normals=crown.getAttribute("normal"), normal=new V(), other=new V();
    for(let q=0;q<=rows;q++){
      const first=q*(cols+1), last=first+cols;
      normal.fromBufferAttribute(normals,first).add(other.fromBufferAttribute(normals,last)).normalize();
      normals.setXYZ(first,normal.x,normal.y,normal.z);
      normals.setXYZ(last,normal.x,normal.y,normal.z);
    }
  });
  part.cord(root,5.45,coral,36);
  // Join the gingival margin to the palate (or the mandibular body)
  // across the alveolar ridge. Leave the actual cusps exposed.
  part.section([[-65,10],[-60,8],[-53,8.8],[-44,8.3],[-34,9.1],[-24,9],
    [-16,11],[-14,19],[-39,21],[-62,19]].map(([x,y])=>[x!-(up<0?2.2:0),up*y!]),
    0xb75148,-13,13,.45);
}

function tongue(root:T.Group,fine=1){
  const f=new Part(fine);
  // The top of the mobile blade is 5.5 mm below the ridge at rest.
  // Fan-shaped genioglossus, longitudinal muscle and the thinner mucosa.
  f.section([[-14,1],[-19,5.22],[-30,4.8],[-46,5],[-60,3],[-72,-3],[-78,-13],
    [-78,-26],[-70,-37],[-55,-35],[-32,-25],[-18,-19],[-22,-9],[-20,-5]],0xa74148,-.7,16,.27);
  f.section([[-20,-22],[-30,-10],[-47,-3],[-63,-5],[-73,-16],[-68,-29],[-50,-31]],
    0xd0655b,-.22,4,.16);
  // Spread the fan over its mandibular attachment. A single shared
  // vertex makes the fibres overlap throughout their anterior third.
  for(let j=0;j<9;j++){
    const t=j/8,a=PI*(.10+.49*t);
    f.cord([[-22-t,-20-4*t,.12],[-35-6*sin(a),-18+9*cos(1.4*a),.11],
      [-42-25*sin(a),-18+13*cos(1.5*a),.07]],.24,0xe78469,12);
  }
  f.cord([[-14.4,1,-.69],[-19,4.93,-.69],[-31,4.55,-.65],[-47,4.7,-.65],[-62,2,-.7],
    [-75,-7.1,-.7],[-78,-22,-.8]],.56,0xf49b87,42);
  // The papillae stand for the rough back at a distance. Close to the cut they would be a row of beads.
  if(fine===1)for(let j=0;j<47;j++){
    const x=-17-j*1.14;
    const y=4.37+.25*sin(j*.45)-.13*Math.max(0,-x-46)-.017*pow(Math.max(0,-x-55),2);
    f.oval(x,y,-.35,.35,.46,.40,0xe77e73);
  }
  const m=f.build(root),warp=deform(m),a=m.geometry.attributes.position!;
  // Cache shape weights. The mandible carries the muscle origin while
  // the blade is free to lift independently all the way to the palate.
  const weights=new Float32Array(a.count*2);
  for(let i=0;i<a.count;i++){
    const x=a.getX(i),y=a.getY(i);
    weights[2*i]=bell((x+19)/(x< -19?17:6))*T.MathUtils.smoothstep(y,-20,3);
    weights[2*i+1]=T.MathUtils.smoothstep(x,-80,-18)*(1-.72*T.MathUtils.smoothstep(y,-23,3));
  }
  // When the target is the underside of a valve instead of the ridge,
  // the blade starts below it. Locate the actual mucosal surface once.
  let top=-Infinity,front=0;
  for(let i=0;i<a.count;i++)if(a.getX(i)>-24&&a.getY(i)>top){
    top=a.getY(i);front=a.getX(i);
  }
  return (gap:number,drop:number,underside?:number,seal=0)=>{
    if(underside!==undefined){
      const tip=underside-gap;
      warp((x,y,z,i)=>{
        const dorsal=bell((x+75)/10)*T.MathUtils.smoothstep(y,-36,-4);
        const free=y+seal*12*dorsal-drop*T.MathUtils.smoothstep(x,-75,-23);
        const weight=T.MathUtils.smoothstep(x,-51,front)*T.MathUtils.smoothstep(y,-21,1);
        // At the apex the support has already moved with the jaw.
        // A negative drop closes it. Do not apply its motion twice.
        const height=free+weight*(tip-top+drop);
        a.setXYZ(i,x,x>=front?Math.min(height,tip-.055*(x-front)**2):height,z);
      });
      return front;
    }
    const rise=1000*adult.tongue_rest_gap_m+.28*drop-gap;
    warp((x,y,z,i)=>{
      // Only the blade is constrained at the alveolar ridge. Clipping
      // the entire dorsum to its height flattens the tongue on intake.
      const cap=11-gap+.115*(x+19)**2;
      a.setXYZ(i,x,Math.min(cap,y+rise*weights[2*i]!-drop*weights[2*i+1]!),z);
    });
  };
}

/** Half the width of a mouth open for a breath, mm. */
export const MOUTH=21;
/** The solver opens an area for a breath, told as a height at the two corners of the mouth, mm. Up to 3 mm the picture shows
 *  just that. No mouth can open its corners further and keep its lips on the tube: the rest of the area is a gap between
 *  the lips, a parabola from corner to corner, and the jaw takes the lower lip down with it. The area is the solver's, the
 *  shape is drawn. */
export function parted(height:number){
  const corners=height<=3?height:Math.max(0,6-height);
  return{corners,fall:1500*adult.corner_width_m/MOUTH*(height-corners)};
}

// Two smooth ramps and the flat region between them integrate to the
// corner width on the airway card. The jaw can still be coming up after
// the orbicularis has closed the corners.
function cornerGap(h:number,radius:number){
  const ramp=25-radius-1000*adult.corner_width_m;
  return T.MathUtils.smoothstep(h,radius,radius+ramp)*(1-T.MathUtils.smoothstep(h,25-ramp,25));
}
function margin(h:number,up:number,radius:number,roof:number,opening:number){
  const turn=1-T.MathUtils.smoothstep(h,radius,radius+4);
  return -up*roof*turn+cornerGap(h,radius)*opening*(up>0?.16:.84);
}

// The free margins wrap the beak. At each transverse station intersect
// its two planes with the stock cylinder, then keep the tissue outside.
// The corners part independently of the central contact.
function lips(root:T.Group,up:number,radius:number,inlet:number,roof:number){
  const n=80,steps=72,{g,xyz,rgb,finish}=grid(n,steps);
  const m=polish(new T.Mesh(g,material));
  root.add(m);
  const light=new T.Color(flesh),dark=new T.Color(0xac4142),rim=new T.Color(0xe67665),tone=new T.Color();
  const body=radius+1.5;
  // The two dissections use different transverse samples. Within either
  // view, only height changes with compression and corner opening.
  let cut:boolean|undefined;
  const base=new Float64Array(xyz.count),pad=new Float64Array(xyz.count);
  return (half:boolean,depth:number,opening:number)=>{
    const rebuild=cut!==half;
    for(let j=0;j<=n;j++){
      const v=half?j/n-1:2*j/n-1;
      const z=v*25,h=abs(z),end=sqrt(Math.max(.0001,1-v*v));
      const edge=margin(h,up,radius,roof,opening);
      const bound=sqrt(Math.max(0,radius*radius-z*z));
      const tip=3.8-12*v*v;
      const swell=1+.11*bell((h-4)/3)-.05*bell(h/1.8);
      const flatten=depth*T.MathUtils.smoothstep(bound,0,2);
      for(let k=0;k<steps;k++){
        const i=j*steps+k;
        if(rebuild){
          const angle=2*PI*k/steps,c=cos(angle),s=sin(angle);
          const x=tip+body*.94*c*end;
          const line=radius+up*(up>0?.09385:-.3705)*(Math.max(0,x)-inlet);
          base[i]=Math.min(line,bound);
          pad[i]=(up>0?6.55*swell:7.22)*end*(1+s);
          xyz.setXYZ(i,x,0,z);
          const crease=.96+.04*cos(z*3.1+.4*c)*cos(z*1.53);
          tone.copy(dark).lerp(rim,.5+.5*c).lerp(light,T.MathUtils.smoothstep(s,-.1,.86));
          tone.multiplyScalar((1-.35*T.MathUtils.smoothstep(-s,.55,1))*crease);
          rgb.setXYZ(i,tone.r,tone.g,tone.b);
        }
        xyz.setY(i,up*(edge+base[i]!+Math.max(0,pad[i]!-flatten)));
      }
    }
    cut=half;
    finish(rebuild);
  };
}

// External dissection. Blend the lips into a continuous pair of cheeks,
// carrying the chin with the mandible and keeping the maxilla fixed.
function cheeks(root:T.Group,radius:number,roof:number){
  const skin=new T.Group(),lining=new Part();
  root.add(skin);
  lining.oval(-14,-3,0,5,22,30,0x391921);
  for(const side of [-1,1])lining.oval(10.9,25.1,side*6.4,2.45,1.08,3.3,0x672c2b,.1);
  lining.build(skin);
  const light=new T.Color(0xe7ac89),blush=new T.Color(0xbd6452),tone=new T.Color();
  const surfaces=[1,-1].map(up=>{
    const rows=48,cols=128,{g,xyz,rgb,finish}=grid(rows,cols,false);
    skin.add(polish(new T.Mesh(g,material)));
    return (opening:number,drop:number)=>{
      for(let k=0;k<=cols;k++){
        const z=108*(k/cols-.5),h=abs(z);
        const end=sqrt(Math.max(0,1-(h/25)**2));
        const start=margin(h,up,radius,roof,opening)+6.2*end;
        const anchor=3.8-.0192*z*z;
        for(let j=0;j<=rows;j++){
          const i=j*(cols+1)+k,t=j/rows;
          const y=start+(55-start)*t;
          const jaw=up<0?T.MathUtils.smoothstep(t,0,.49)*drop:0;
          const fold=bell((h-17-.27*(24-y*up))/2.3)*bell((y*up-9)/18);
          const cheek=bell((h-31)/16)*bell((up*y-5)/27);
          let x=anchor+7*cheek+.0025*z*z-1.2*fold;
          if(up>0){
            x+=11*bell((y-31)/12)*bell(h/10)+6*bell((h-10)/5)*bell((y-28)/5);
            x+=1.25*bell((h-3.7)/2)*bell((y-17)/7)-1.9*bell((y-22)/4)*bell(h/7);
            x-=3*bell((y-51)/11);
          }else{
            x+=5*bell(h/19)*bell((y-33)/10)-1.2*bell((y-19)/5);
            x-=16*T.MathUtils.smoothstep(y,38,55);
          }
          const join=end*(1-T.MathUtils.smoothstep(t,0,.17));
          xyz.setXYZ(i,x+(anchor-x)*join-.31*jaw,up*(y+jaw),z);
          tone.copy(light).lerp(blush,.29+.28*cheek+.13*fold+.15*join);
          rgb.setXYZ(i,tone.r,tone.g,tone.b);
        }
      }
      finish(true);
    };
  });
  return {skin,pose:(opening:number,drop:number)=>surfaces.forEach(f=>f(opening,drop))};
}

// A median section supplies the missing cranial and cervical landmarks
// around the airway in the overview. Hold the head steady at the beak.
function headSection(parent:T.Group){
  const f=new Part();
  f.section([[-17,46],[-5,50],[-4,70],[-8,103],[-28,132],[-64,151],
    [-115,152],[-157,132],[-185,90],[-184,50],[-165,22],[-135,7],
    [-108,1],[-95,5],[-92,35],[-75,43],[-37,47]],flesh,-2,28);
  f.section([[-101,15],[-136,16],[-167,39],[-180,77],[-156,126],[-116,144],
    [-68,144],[-31,128],[-12,97],[-14,72],[-27,69],[-61,60],[-75,48],[-94,46]],bone,-1,17);
  f.section([[-89,53],[-64,69],[-28,80],[-24,102],[-46,125],[-78,138],
    [-122,133],[-150,116],[-166,85],[-150,60],[-122,59],[-111,22],[-102,19]],
    0xbe7761,-.3,13);
  f.oval(-138,48,-4,24,18,5,0xd98369,.33);
  f.cord([[-110,79,.5],[-110,91,.5],[-78,97,.5],[-63,82,.5],[-75,76,.5]],4.2,0xf3c4a1);
  f.section([[-68,52],[-61,61],[-34,69],[-22,64],[-21,53],[-49,48]],0x823d39,-2,17);
  f.section([[-136,28],[-161,26],[-182,-2],[-197,-61],[-205,-127],[-174,-150],
    [-139,-114],[-109,-44],[-103,-2],[-110,10]],0x9f4942,-10,36);
  f.cord([[-110,29,-2],[-120,-10,-2],[-140,-64,-2],[-174,-140,-2]],5.8,cartilage,26);
  // Seven cervical levels join to the fixed first thoracic vertebra.
  for(let i=0;i<7;i++){
    const t=i/7,x=-122-52*t,y=-8-132*t;
    f.oval(x,y,-1,12,8,11,bone,-.38);
    f.oval(x-3.2,y-8.7,-2,10,2.6,9,cartilage,-.38);
    f.oval(x-15,y+3,-2,11,4,7,bone,.01);
  }
  f.cord([[-97,16,-22],[-117,-28,-22],[-114,-73,-22],[-47,-110,-22]],9.5,coral,28);
  f.oval(-85,-56,-3,13,10,16,cartilage,-.42);
  return f.build(parent);
}

// Median section in mm. The caller places the incisors and lip surfaces
// relative to its own aperture and supplies the tongue gap and jaw drop.
export function oralFrame(fine=1){
  const root=new T.Group(),maxilla=new Part(fine),mandible=new Part(fine);
  // A posterior wall gives depth behind the open median section.
  maxilla.section([[-2,20],[-40,33],[-90,32],[-103,-36],[-95,-56],
    [-58,-47],[-7,-30]],0x4c2028,-32,6);
  maxilla.section([[-104,47],[-94,43],[-94,17],[-96,-5],[-90,-37],[-93,-64],[-106,-60]],
    0xa74f47,-1,20);
  maxilla.section([[-88,37],[-63,51],[-14,48],[5,39],[12,30],[4,22],[-13,21],
    [-62,24],[-79,15],[-84,-1],[-88,-33],[-94,-44],[-95,16]],0x692c30,-19,10);
  for(let j=0;j<3;j++){
    const y=27+j*7;
    maxilla.section([[-78,y-1],[-71,y+2],[-50,y+3],[-21-j*5,y],[-37,y-2],[-65,y-2]],
      j===0?0xb6544d:0x9c4642,-9-j*.65,10,.4);
  }
  maxilla.section([[-19,11.4],[-36,17],[-63,18.6],[-71,21],[-60,24],[-19,24],
    [-8,20],[-7,15],[-11,12]],bone,-.92,15,.35);
  maxilla.cord([[-8,12.3,-.3],[-14,11,-.3],[-19,11.75,-.3],[-28,15.4,-.3],
    [-43,17.7,-.3],[-60,18.4,-.3]],.75,rose,36);
  maxilla.section([[-63,23],[-73,21],[-81,13],[-84,4],[-80,2],[-76,10],[-70,14],[-62,17]],
    0xb8494b,-.48,16);
  maxilla.section([[-6,14],[-18,24],[-13,46],[-2,51],[6,42],[14,31],[12,25],
    [5,23],[4,19],[7,13],[2,8]],flesh,-1,17);
  maxilla.oval(5,26.4,-.45,4.9,1.56,1.12,0x692d2a,.2);
  maxilla.cord([[-77,-24,-.45],[-80,-33,-.45],[-76,-46,-.45]],1.6,cartilage);
  maxilla.section([[-81,-44],[-74,-37],[-64,-43],[-64,-62],[-78,-66]],0xa95d51,-1,17);
  maxilla.cord([[-82,-51,-.4],[-77,-56,-.4],[-78,-65,-.4]],1.8,cartilage);
  mandible.section([[-110,19],[-103,22],[-99,7],[-88,-8],[-75,-20],[-46,-22],[-14,-18],
    [-7,-21],[-7,-32],[-17,-39],[-49,-44],[-88,-42],[-101,-34]],bone,-27,10);
  mandible.section([[-25,-18],[-12,-13],[-6,-15],[-1,-28],[-6,-39],[-17,-39],[-21,-32]],
    bone,-.47,18);
  mandible.section([[-58,-38],[-30,-32],[-14,-41],[-1,-33],[-3,-16],[1,-8],[6,-13],
    [5,-22],[10,-31],[6,-42],[-18,-49],[-46,-55]],flesh,-2,15);
  mandible.oval(-104,18,-25,6,5,6,cartilage);
  dentition(maxilla,1);dentition(mandible,-1);
  const upper=maxilla.build(root);
  const jaw=new T.Group(),lower=mandible.build(jaw);
  jaw.position.set(-104,18,0);lower.position.set(104,-18,0);root.add(jaw);
  return {root,upper,jaw,blade:tongue(root,fine)};
}

function oralSection(g:Float32Array){
  const {root,upper,jaw,blade}=oralFrame();
  const origin=-1000*(g[18]!+g[19]!/2),roof=1000*(g[25]!-g[26]!);
  root.position.set(origin,roof,0);
  const radius=8.5*g[8]!/.2673;
  const upperLip=lips(root,1,radius,1000*g[18]!,roof);
  const lowerLip=lips(root,-1,radius,1000*g[18]!,roof);
  let outer:ReturnType<typeof cheeks>|undefined;
  let head:T.Mesh|undefined;
  let key="",lastGap=NaN,lastDrop=NaN,lastOpening=NaN;
  function pose(p:Float32Array,region:Region){
    const half=region!=="seal";
    const next=[region,p[83],p[84],p[87],p[81],p[89]].join(",");
    if(key===next)return false;
    key=next;
    jaw.rotation.z=-p[84]!;
    const drop=1000*adult.mandible_lever_m*sin(p[84]!);
    const opening=p[87]!/(2000*adult.corner_width_m);
    upper.visible=jaw.visible=half;
    if(region==="player")head??=headSection(root);
    if(head)head.visible=region==="player";
    if(!half&&(!outer||opening!==lastOpening||drop!==lastDrop)){
      outer??=cheeks(root,radius,roof);
      outer.pose(opening,drop);
    }
    if(outer)outer.skin.visible=!half;
    const gap=p[83]!/(1000*adult.tongue_width_m);
    // Coalesce sub-micron relaxation on the mesh alone. Always resolve a
    // change of contact, even when the visible separation is microscopic.
    if(!Number.isFinite(lastGap)||(gap===0)!==(lastGap===0)||abs(gap-lastGap)>.0001||abs(drop-lastDrop)>.0001){
      blade(gap,drop);
      lastGap=gap;lastDrop=drop;
    }
    lastOpening=half?NaN:opening;
    upperLip(half,p[89]!,opening);
    lowerLip(half,p[81]!,opening);
    return true;
  }
  return {root,pose};
}

// Keep the carina and spine fixed. The two main bronchi bend on their
// way to the hila. Parametric fissures split the right lung three ways
// and the left two. An anterior cutaway exposes the bronchial tree.
const posterior=-98;
const expand=(x:number,span:number)=>posterior+(x-posterior)*span;
function diaphragmHeight(x:number,z:number,delta:number){
  // The costal attachment rises towards the xiphoid. The right dome
  // sits higher. Join the domes through a continuous central tendon.
  const anterior=T.MathUtils.smoothstep(x,-58,65);
  const dome=pow(Math.max(0,1-((x+30)/95)**2),.64)
    * Math.max(0,1-pow((Math.hypot(z,12)-55)/79,2));
  const tendon=1-T.MathUtils.smoothstep(Math.hypot(x+23,z*.5),32,73);
  return -281+45*anterior+(58+7*T.MathUtils.smoothstep(z,-32,32))*dome
    -delta*(.36+.64*Math.max(dome,tendon));
}
// Where a label for the diaphragm can stand: on the drawn front edge, in
// full view below the lungs. In the frame of the chest that holds it.
const edgeName="diaphragm edge";
export const diaphragmEdge=(player:T.Object3D)=>player.getObjectByName(edgeName)?.position;
// Show the bronchi in situ through the anterior pleura. Segmental
// territories are anatomical landmarks, not separate air reservoirs.
// One moving shell still encloses each of the two solved volumes.
function bronchialTree(tree:Part,right:boolean){
  const side=right?1:-1;
  const point=(x:number,y:number,z:number):XYZ=>[x,y,z*side];
  const tube=(points:XYZ[],r0:number,r1:number,colour:number,rings=0)=>{
    const path=new T.CatmullRomCurve3(points.map(p=>new V(...p)));
    // Six steps draw a cartilage ring as a wave, two would draw it as teeth.
    const steps=Math.max(7,Math.ceil(path.getLength()/3),6*rings),sides=r0>3?16:10;
    const g=new T.TubeGeometry(path,steps,1,sides,false);
    const p=g.attributes.position!,v=new V();
    for(let j=0;j<=steps;j++){
      const t=j/steps,c=path.getPointAt(t),r=r0+(r1-r0)*t;
      const band=rings ? .055*cos(2*PI*rings*t) : 0;
      for(let i=0;i<=sides;i++){
        const k=j*(sides+1)+i;
        v.fromBufferAttribute(p,k).sub(c).multiplyScalar(r*(1+band)).add(c);
        p.setXYZ(k,v.x,v.y,v.z);
      }
    }
    const tip=new T.SphereGeometry(r1,sides,sides/2).translate(...points.at(-1)!);
    for(const q of [g,tip])tree.add(rounded(q,sides),colour);
  };
  // The right main bronchus is shorter, broader and more vertical.
  // On the left, the lingula belongs to the superior lobe.
  const root=point(0,0,0),hilum=right?point(-9,-23,24):point(-12,-20,41);
  const upper=point(-15,right?-2:-7,49);
  const middle=point(-2,right?-43:-46,49);
  const lower=point(-26,-68,57);
  const split=point(-18,-43,right?39:50);
  tube([root,point(-6,right?-9:-13,right?12:21),hilum],right?7.2:6.4,right?6.4:5.9,0xd8c0a7,6);
  tube([hilum,split,lower],5.5,3.7,0xb09b8b,9);
  tube([hilum,upper],4.6,3.4,0xe6c9a8,4);
  tube([right?split:upper,middle],3.7,2.7,0xd9b38f,4);
  // One generation of subsegmental divisions follows each segment.
  function segment(from:XYZ,to:XYZ){
    const mid=from.map((n,i)=>.45*n+.55*to[i]!) as XYZ;
    mid[0]+=4;
    tube([from,mid,to],2.65,1.72,0xe6c29c);
    const z=side*to[2];
    for(const s of [-1,1]){
      const y=to[1]+clamp((to[1]-from[1])*.37,-12,10);
      const end=point(to[0]-4+s*6,y+4*s,z+s*9);
      tube([to,end],1.61,.94,0xd4af91);
      for(const d of [-1,1])
        tube([end,point(end[0]+3*d,end[1]+5*d,side*end[2]+s*6)],.87,.46,0xc99e85);
    }
  }
  segment(upper,point(-22,37,49));
  if(right)segment(upper,point(-46,16,53));
  segment(upper,point(-7,8,56));
  segment(middle,point(1,-47,72));
  segment(middle,point(-1,-71,right?43:56));
  segment(split,point(-58,-41,66));
  if(right)segment(lower,point(-48,-94,32));
  segment(lower,point(-11,-101,74));
  segment(lower,point(-32,-111,81));
  segment(lower,point(-54,-119,60));
}
function lung(parent:T.Group,side:number){
  const right=side>0,rows=right?150:132,cols=112;
  const root=new T.Group();
  parent.add(root);
  const tint=new T.Color(),light=new T.Color(0xf1a28c),dark=new T.Color(0x782937);
  const {g,xyz,rgb,finish}=grid(rows,cols);
  const wash=new T.BufferAttribute(new Float32Array(xyz.count*4),4);
  const seam=67/rows;
  for(let j=0;j<=rows;j++){
    const row=j/rows,carry=T.MathUtils.smoothstep(row<seam?row/seam:(1-row)/(1-seam),0,1);
    for(let k=0;k<cols;k++){
      const a=2*PI*k/cols,u=sin(a),v=cos(a),i=j*cols+k;
      // The oblique fissure falls anteriorly, and one row of the mesh runs
      // along its bottom. On the right, another follows the horizontal
      // fissure and stays above the oblique one where that fissure ends.
      // The rows lie closer together towards the round top.
      const oblique=.51+.265*v-.035*u,level=.42+.034*v,upper=Math.min(level,1.2*oblique-.112);
      const t=!right?row+(oblique-seam)*carry
        :j<42?upper*j/42*(1-.65*(1-j/42)**2):j<76?upper+(oblique-upper)*(j-42)/34:oblique+(1-oblique)*(j-76)/74;
      // A rounded apex above the first rib and a flared costal surface
      // ending in a narrow rim. The inferior border is lowest posteriorly.
      // The radius starts as a square root, which makes the top round.
      const rise=sin(PI/2*Math.min(1,t/.8)),radial=t<.8 ? sqrt(rise)*pow((rise+.1)/1.1,.08)
        : sqrt(Math.max(0,1-((t-.8)/.2)**2));
      // The horizontal fissure only runs as far back as its junction
      // with the oblique one.
      const fissure=bell((t-oblique)/.014);
      const minor=right?bell((t-level)/.014)*T.MathUtils.smoothstep(oblique,.4,.44):0;
      const joint=1-(1-fissure)*(1-minor);
      const w=radial*(1-.066*joint);
      const medial=clamp(.22-.68*u+.55*v,0,1);
      // Indent the left anterior margin above the lingula. Preserve
      // space for the pericardium without cutting the posterior hilum.
      const notch=right?0:w*medial*(22*bell((t-.61)/.13)-4*bell((t-.765)/.052));
      const z=side*(50+9*t+w*(right?53:49)*(u<0?u*(1+.20*(1+u)):u)+notch);
      const x=-25+w*(v>0?59*v:70*v)-.66*notch;
      const base=diaphragmHeight(x,z,0)+102;
      // Round the costophrenic angle back in toward the dome. The
      // diaphragm and both lungs share the same moving contact surface.
      // Keep a small pleural interval between the triangles of the
      // curved base and the coarser moving diaphragm.
      const edge=Math.min(1,t/.81);
      const y=72+(base+.65-72)*edge+6*bell((t-.78)/.045);
      xyz.setXYZ(i,x,y,z);
      const grain=.064*sin(27*a+11*t)*sin(57*t+6*a)+.058*cos(11*a-41*t);
      const lobule=sin(42*a+7*sin(26*t))*cos(141*t+4*cos(17*a))+sin(51*a-89*t);
      tint.copy(dark).lerp(light,.41+.18*v+.12*u+w*(grain+.046*lobule))
        .multiplyScalar(1-.78*joint*radial);
      rgb.setXYZ(i,tint.r,tint.g,tint.b);
      const front=T.MathUtils.smoothstep(v,-.03,.82);
      const window=front*T.MathUtils.smoothstep(t,.015,.16)*(1-T.MathUtils.smoothstep(t,.69,.86));
      wash.setXYZW(i,tint.r,tint.g,tint.b,1-.58*window*(1-.98*joint));
    }
  }
  g.setAttribute("color",wash);
  // With a translucent anterior wall, draw just the facing surface.
  if(!right){
    const ix=g.index!.array;
    for(let i=0;i<ix.length;i+=3){
      const j=ix[i]!;ix[i]=ix[i+1]!;ix[i+1]=j;
    }
  }
  finish();
  const surface=new T.MeshStandardMaterial({
    vertexColors:true,transparent:true,depthWrite:false,roughness:.47
  });
  const envelope=polish(new T.Mesh(g,surface));
  // Show the intrapulmonary branches against the far wall of the
  // same deforming mesh. Keep the spine and posterior ribs outside.
  envelope.castShadow=false;
  root.add(new T.Mesh(g,new T.MeshStandardMaterial({
    vertexColors:true,side:T.BackSide,color:0xb57772,roughness:.68
  })));
  envelope.name=right?"Right lung":"Left lung";
  root.add(envelope);
  // Enclose the air in each compartment, including its residual share.
  // Before transverse expansion the displacement is vertical and linear
  // in diaphragm travel. Integrate height over each oriented projection
  // onto XZ once. The two coefficients give mL and mL/mm respectively.
  const dy=Float64Array.from({length:xyz.count},(_,i)=>{
    const x=xyz.getX(i),z=xyz.getZ(i),floor=diaphragmHeight(x,z,0);
    return (diaphragmHeight(x,z,1)-floor)*T.MathUtils.smoothstep(xyz.getY(i)/(floor+102),0,1);
  });
  let resting=0,perMm=0;
  const index=g.index!;
  for(let j=0;j<index.count;j+=3){
    const a=index.getX(j),b=index.getX(j+1),c=index.getX(j+2);
    const x=xyz.getX(a),z=xyz.getZ(a);
    const projected=((xyz.getZ(b)-z)*(xyz.getX(c)-x)-(xyz.getX(b)-x)*(xyz.getZ(c)-z))/6000;
    resting+=projected*(xyz.getY(a)+xyz.getY(b)+xyz.getY(c));
    perMm+=projected*(dy[a]!+dy[b]!+dy[c]!);
  }
  const tree=new Part();
  bronchialTree(tree,right);
  const branches=tree.build(root),b=branches.geometry.attributes.position!;
  const travel=Float32Array.from({length:b.count},(_,i)=>{
    const x=b.getX(i),z=b.getZ(i);
    return (diaphragmHeight(x,z,1)-diaphragmHeight(x,z,0))*T.MathUtils.smoothstep(-b.getY(i),0,152);
  });
  // The main bronchi hold still at the carina and go with the lung from its root on.
  const carry=Float64Array.from({length:b.count},(_,i)=>T.MathUtils.smoothstep(abs(b.getZ(i)),6,37));
  // The basal segments fan over the domes. Map their last divisions into
  // the local depth below the hila, keeping both bifurcations and tips
  // above the pleura even at the end of expiration.
  for(let i=0;i<b.count;i++){
    const floor=diaphragmHeight(b.getX(i),b.getZ(i),0)+102;
    b.setY(i,b.getY(i)+Math.max(0,-b.getY(i)-40)/112*(floor+152));
  }
  const fill=spreading(g,posterior,dy),bend=spreading(branches.geometry,posterior,travel,carry);
  return (ml:number,descent:number)=>{
    const portion=right?1-adult.left_fraction:adult.left_fraction;
    const volume=ml+portion*adult.residual_m3*1e6;
    const span=sqrt(volume/abs(resting+perMm*descent));
    fill(span-1,descent);bend(span-1,descent);
    return span;
  };
}

/** The chest with its lungs open to the airways. `cage`: also build the removable front, `front`, which starts hidden. */
function chest(cage=false,larynx=true){
  const root=new T.Group(),wall=new Part();
  root.rotation.z=lean;
  root.position.set(-80,-62,0);
  // The superior thyroid cartilage, cricoid, C-shaped hyaline rings,
  // and membranous posterior wall follow one continuous centreline. Both
  // ends of the tube stay inside the cartilage, and no ring cuts into it.
  wall.cord([[0,larynx?0:3,0],[0,-40,0],[-1,-81,0],[1.5,-105,0]],8.7,0xb96955);
  if(larynx)wall.oval(-.4,-4,0,11,11,13,cartilage);
  wall.oval(2,-102,0,10,10,12,cartilage);
  for(let j=0;j<16;j++){
    const y=-12-j*5.35;
    wall.cord(Array.from({length:12},(_,i)=>[9.2*cos((i/11-.5)*5.21),y,
      9.3*sin((i/11-.5)*5.21)] as XYZ),1.81,0xe2cdb1,22);
  }
  wall.build(root);
  const spine=new Part(),ribs:{joint:T.Group;axis:T.Vector3}[]=[];
  // A removable anterior wall. The first seven cartilage pairs meet the
  // breastbone. The next three join the arch above them. The last two
  // float. Landmarks in mm are illustrative (OpenStax A&P, section 7.4).
  const front=new T.Group(),links:((rise:number)=>void)[]=[];
  const margins=new Map<number,{at:T.Vector3;shift:T.Vector3}>();
  if(cage){
    root.add(front);
    const plate=new Part();
    plate.section([[61,-40],[69,-37],[79,-80],[88,-154],[88,-184],[83,-188],
      [77,-159],[69,-83]],bone,10,20,2,12);
    plate.oval(69,-56,0,8,22,21,bone,-.22);
    plate.oval(74,-79,0,6.4,3.3,14,0xb7b8a2);
    plate.oval(86,-193,0,4,17,6,cartilage,.17);
    for(const s of [-1,1]){
      plate.oval(66,-42,s*14,8,8,9,bone);
      plate.cord([[68,-40,s*16],[79,-36,s*41],[74,-29,s*76],
        [43,-18,s*113],[38,-22,s*145]],6.5,bone,44);
      plate.oval(38,-22,s*145,10,5.4,9,bone);
    }
    const breast=plate.build(front);
    links.push(rise=>breast.position.y=rise);
    front.visible=false;
  }
  for(let j=0;j<12;j++){
    const r=[76,91,106,117,126,133,138,140,139,135,134,120][j]!;
    const top=-33-20*j;
    // The floating ribs follow the posterolateral wall. The shortest
    // ends by the flank, well behind the anterior costal arch.
    const arc=j<9?2.27:[2.05,1.53,.81][j-9]!;
    const forward=j<10?112:j===10?91:75;
    // The last two pairs have short, free anterior ends. Carrying
    // the full drop to the tip would put them below the costal margin.
    const drop=(34+3*Math.min(j,8))*arc/2.27;
    for(const s of [-1,1]){
      const rib=new Part(),joint=new T.Group();
      joint.position.set(-124,top,s*14);
      root.add(joint);
      const line=Array.from({length:14},(_,k)=>{
        const a=k/13*arc;
        return [forward*(1-cos(a)),-drop*pow(k/13,1.39),s*r*sin(a)] as XYZ;
      });
      // A narrow neck behind the tubercle, then a curved, flattened
      // shaft. The broad face of the first rib lies almost horizontal.
      const path=new T.CatmullRomCurve3(line.map(p=>new V(...p)));
      const shaft=new T.TubeGeometry(path,48,4.5,16,false);
      const pos=shaft.attributes.position!;
      for(let k=0;k<=48;k++){
        const t=k/48,centre=path.getPointAt(t);
        const neck=1-.24*bell((t-.095)/.07);
        const flat=T.MathUtils.smoothstep(t,.06,.34);
        const broad=neck*(1+.46*flat),thin=neck*(1-.35*flat);
        for(let h=0;h<=16;h++){
          const i=k*17+h,v=new V().fromBufferAttribute(pos,i).sub(centre);
          v.multiply(j===0 ? new V(broad,thin,broad) : new V(thin,broad,thin));
          pos.setXYZ(i,...v.add(centre).toArray());
        }
      }
      // The tip closes the flattened shaft from its last ring of points on, with the same three half axes.
      const tip=new T.SphereGeometry(1,16,6,0,2*PI,0,PI/2),cap=tip.attributes.position!,way=tip.attributes.normal!;
      const axes=j?new V(.65,1.46,.65):new V(1.46,.65,1.46),end=path.getPointAt(1),ahead=path.getTangentAt(1).multiply(axes).multiplyScalar(4.5);
      for(let k=0;k<=6;k++)for(let h=0;h<=16;h++){
        const v=new V().fromBufferAttribute(pos,48*17+16-h).sub(end).multiplyScalar(sin(k*PI/12)).addScaledVector(ahead,cos(k*PI/12));
        cap.setXYZ(k*17+h,v.x+end.x,v.y+end.y,v.z+end.z);
        v.divide(axes).divide(axes).normalize();way.setXYZ(k*17+h,v.x,v.y,v.z);
      }
      rib.add(rounded(shaft,16),bone);
      rib.oval(0,0,0,6,5.4,6.3,bone);
      rib.oval(...line[2]!,5.2,5.4,5.2,bone);
      rib.add(tip,j<10?cartilage:bone);
      rib.build(joint);
      // Upper ribs lift anteriorly. Lower ones swing laterally. Each
      // rotation preserves the length of the rib and its spinal joint.
      ribs.push({joint,axis:new V(-s*(.24+j/15),0,1-j/16).normalize()});
      if(cage&&j<10){
        const cap=new V(...line.at(-1)!),at=cap.clone().add(joint.position);
        const rim=new Part();
        // Each false rib joins the preceding cartilage at a knot on
        // its curve. Carry that knot's actual displacement into the
        // next strip, in order from the sternum out to the margin.
        const previous=j>=7 ? margins.get(s)! : undefined;
        const end=previous?.at??new V(69+3*j,[-53,-79,-102,-126,-146,-164,-181][j]!,s*(j?10:17));
        const knee=new V(end.x+(j>=7?-4:3),at.y+(j<3?2:-4),end.z+.48*(at.z-end.z));
        const shift=new V();
        margins.set(s,{at:knee,shift});
        rim.cord([at.toArray(),[at.x+10,at.y-3,s*(abs(at.z)-9)],
          knee.toArray(),end.toArray()],4.45,0xc6d2c3,32);
        // Round the strip off where it meets the flatter end of the bone.
        rim.oval(at.x,at.y,at.z,4.56,4.56,4.56,0xc6d2c3);
        const strap=rim.build(front),warp=deform(strap);
        const pos=strap.geometry.getAttribute("position"),d=new V(),base=new V();
        const span=at.clone().sub(end);
        const blend=(x:number,y:number,z:number)=>T.MathUtils.smoothstep(
          (x-end.x)*span.x+(y-end.y)*span.y+(z-end.z)*span.z,0,span.lengthSq());
        links.push(rise=>{
          d.copy(cap).applyQuaternion(joint.quaternion).sub(cap);
          if(previous)base.copy(previous.shift);
          else base.set(0,rise,0);
          shift.copy(base).lerp(d,blend(knee.x,knee.y,knee.z));
          d.sub(base);
          warp((x,y,z,i)=>{
            const w=blend(x,y,z);
            pos.setXYZ(i,x+base.x+w*d.x,y+base.y+w*d.y,z+base.z+w*d.z);
          });
        });
      }
    }
    spine.oval(-118,top,0,15,9.7,20,bone);
    spine.oval(-116,top-9.8,0,12,2,16,cartilage);
  }
  spine.build(root);
  const hilum=new T.Group();hilum.position.y=-102;root.add(hilum);
  const left=lung(hilum,-1),right=lung(hilum,1);
  const {g,xyz,rgb,finish}=grid(56,96,false);
  const diaphragm=polish(new T.Mesh(g,material));
  const edge=new T.Object3D();edge.name=edgeName;
  root.add(diaphragm,edge);
  const a=new T.Color(0x75202b),b=new T.Color(0xe58b70),c=new T.Color(0xf2d4ab),d=new T.Color();
  for(let j=0;j<=56;j++)for(let k=0;k<=96;k++){
    const i=j*97+k,x=j/28-1,z=k/48-1;
    // Fit the outer margin inside the costal arch. Round the posterior
    // recesses around the spine. Fibres converge on three tendon leaves.
    const pz=118*z*pow(1-.999*abs(x)**2.5,1/2.5);
    const px=85*x-25+12*bell(pz/24)*T.MathUtils.smoothstep(-x,.66,1);
    xyz.setXYZ(i,px,diaphragmHeight(px,pz,0),pz);
    const leaf=Math.min(Math.hypot((px-5)/23,pz/41),Math.hypot((px+24)/27,(abs(pz)-35)/32));
    const phi=Math.atan2(pz,px+17);
    d.copy(a).lerp(b,.43+.13*cos(71*phi+3*x)+.085*sin(38*phi))
      .lerp(c,1-T.MathUtils.smoothstep(leaf,.83,1.07));
    rgb.setXYZ(i,d.r,d.g,d.b);
  }
  // At each point: its place at rest, how far it sinks with each mm of the
  // central tendon, and how much of the right half's widening it takes.
  const rest=Array.from({length:xyz.count},(_,i)=>{
    const x=xyz.getX(i),z=xyz.getZ(i),y=diaphragmHeight(x,z,0);
    return {x,y,z,sinks:diaphragmHeight(x,z,1)-y,half:T.MathUtils.smoothstep(z,-12,12)};
  });
  let lastLeft=NaN,lastRight=NaN,lastDescent=NaN;
  // Air above residual in mL, central tendon descent from rest in mm.
  function poseMl(leftMl:number,rightMl:number,delta:number){
    // The two compartments redistribute even at constant total volume.
    if(abs(lastLeft-leftMl)<.25&&abs(lastRight-rightMl)<.25&&abs(lastDescent-delta)<.01)return false;
    lastLeft=leftMl;lastRight=rightMl;lastDescent=delta;
    const l=left(lastLeft,delta),r=right(lastRight,delta);
    const stroke=(1-adult.diaphragm_fraction)*(lastLeft+lastRight-adult.resting_m3*1e6)
      *1e-3/adult.diaphragm_area_m2;
    const swing=Math.atan2(stroke,230);
    for(const {joint,axis} of ribs)joint.quaternion.setFromAxisAngle(axis,swing);
    for(const move of links)move(190*sin(swing));
    // The solver reports displacement of the central tendon. The ribs
    // move outward, the domes flatten and the attachments move less.
    for(let i=0;i<rest.length;i++){
      const {x,y,z,sinks,half}=rest[i]!,flare=l+(r-l)*half;
      xyz.setXYZ(i,expand(x,flare),y+delta*sinks,z*flare);
    }
    edge.position.fromBufferAttribute(xyz,54*97+58);
    finish();
    return true;
  }
  return {root,front,poseMl,pose:(p:Float32Array)=>poseMl(p[128]!,p[129]!,p[133]!)};
}

// Clavicle, scapula, the bones of one arm and the muscles that move it, in
// the frame of the chest: +X anterior, +Y up, +Z to the player's right [mm].
// `along` runs from the radius to the ulna at the wrist. A picture of the
// supporting limb. It makes no shoulder torque estimate.
export function armStudy(frame:Part,s:number,shoulder:T.Vector3,elbow:T.Vector3,wrist:T.Vector3,along:T.Vector3){
  const line=(a:T.Vector3,b:T.Vector3,r:number,tint:number)=>{
    frame.cord([a.toArray(),b.toArray()],r,tint,3);
  };
  const ball=(a:T.Vector3,r:number,tint:number)=>frame.oval(a.x,a.y,a.z,r,r,r,tint);
  {
    const up=elbow.clone().sub(shoulder).normalize(),fore=wrist.clone().sub(elbow).normalize();
    const medial=up.clone().cross(fore).normalize().multiplyScalar(-s);
    const front=fore.clone().projectOnPlane(up).normalize();
    const flex=up.clone().negate().projectOnPlane(fore).normalize();
    const humerus=(t:number,f=0,k=0)=>shoulder.clone().lerp(elbow,t)
      .addScaledVector(front,f).addScaledVector(medial,k);
    const forearm=(t:number,f=0,k=0)=>elbow.clone().lerp(wrist,t)
      .addScaledVector(flex,f).addScaledVector(medial,k);
    // Anterior clavicle, acromial arch, glenoid and humeral head.
    frame.cord([[50,-57,s*13],[38,-50,s*71],[-2,-44,s*119],
      [-37,-32,s*156],[-46,-34,s*176]],7.6,bone,24);
    frame.spindle(new V(-95,-137,s*94),new V(-63,-36,s*154),25,9,bone);
    frame.cord([[-94,-95,s*113],[-76,-56,s*141],[-55,-36,s*167],[-32,-33,s*185]],8.5,bone);
    ball(new V(-43,-55,s*166),19,cartilage);
    ball(shoulder,22,pearl);line(humerus(.04),elbow,12,bone);
    frame.spindle(humerus(.2),humerus(.58),14.5,14,bone);
    frame.spindle(humerus(.95,0,-29),humerus(.95,0,29),21,18,bone);
    for(const k of [-12,12])ball(humerus(.98,0,k),14,cartilage);
    // Round the forearm, 0 is the side of the thumb and a quarter turn on is the back of the hand. At the elbow that side
    // looks outwards. The hand's own turn, palm down or up, is shared out between there and the wrist, as the radius rolls
    // over the ulna.
    const radial=along.clone().negate(),roll=Math.atan2(radial.dot(flex),-radial.dot(medial));
    const about=(t:number,angle:number,r:number):[T.Vector3,T.Vector3]=>{
      const a=angle*Math.PI/180-roll*T.MathUtils.smoothstep(t,.05,.95);
      const out=medial.clone().multiplyScalar(-Math.cos(a)).addScaledVector(flex,-Math.sin(a));
      return[elbow.clone().lerp(wrist,t).addScaledVector(out,r),out];
    };
    const on=(...points:[T.Vector3,T.Vector3][])=>points.map(([p])=>p.toArray());
    const point=elbow.clone().addScaledVector(fore,-15).addScaledVector(medial,5);
    frame.cord([point.toArray(),...on(about(.1,176,10),about(.45,172,13),about(.8,176,12),about(1,180,13))],7.2,bone,30);
    frame.cord(on(about(.045,0,13),about(.16,4,12),about(.5,2,17),about(.85,0,13),about(1,0,12)),7,bone,30);
    frame.spindle(point.clone().addScaledVector(fore,-9),about(.17,174,11)[0],11,10,bone);ball(about(.035,0,13)[0],10.5,cartilage);
    ball(about(1,180,13)[0],8.5,cartilage);ball(about(1,0,12)[0],12,cartilage);

    // Superficial muscles from origin to insertion: deltoid, biceps, brachialis, triceps and the forearm's two groups. Where each
    // begins and ends is common textbook anatomy, set by eye on these bones. No specimen was measured, and girths are illustrative.
    const upper=(t:number,f:number,k:number):[T.Vector3,T.Vector3]=>
      [humerus(t,f,k),front.clone().multiplyScalar(f).addScaledVector(medial,k).normalize()];
    const heel:[T.Vector3,T.Vector3]=[point,front.clone().negate()];
    const girdle=(x:number,y:number,z:number,f:number,k:number):[T.Vector3,T.Vector3]=>[new V(x,y,s*z),upper(0,f,k)[1]];
    const red=0xb8473f,deep=0x9d3a39,pale=0xc4584a;
    frame.muscle([upper(.42,9,-13),upper(.6,17,-10),upper(.8,18,-4),upper(.95,13,3),about(.09,190,9)],19,10,[-.05,.86],deep);
    frame.muscle([upper(-.02,-12,15),upper(.16,-24,16),upper(.4,-30,12),upper(.72,-23,6),heel],15,14,[.08,.74],deep);
    frame.muscle([upper(.12,-15,-10),upper(.3,-26,-14),upper(.52,-26,-12),upper(.78,-20,-3),heel],15,13,[-.02,.78],red);
    frame.muscle([upper(-.05,10,20),upper(.14,22,14),upper(.42,31,9),upper(.74,27,4),about(.1,60,8)],13,16,[.14,.8],red);
    frame.muscle([upper(-.06,13,-4),upper(.14,24,-6),upper(.42,32,-7),upper(.74,27,0),about(.1,60,8)],14,16,[.14,.8],pale);
    // The three parts of the deltoid close over the joint and meet half-way down the outside of the arm.
    const cap=upper(.47,3,-16);
    frame.muscle([girdle(-68,-50,146,-1,-.3),upper(.06,-29,-15),upper(.22,-20,-27),cap],25,11,[-.12,.95],deep);
    frame.muscle([girdle(-14,-40,140,1,-.1),upper(.05,28,-12),upper(.22,20,-26),cap],26,11,[-.12,.95],pale);
    frame.muscle([girdle(-45,-31,180,0,-1),upper(.05,-1,-35),upper(.22,1,-34),cap],25,12,[-.12,.95],red);
    // From the outer side of the elbow: the brachioradialis, and the extensors of the wrist and the fingers.
    frame.muscle([upper(.74,3,-17),upper(.93,9,-23),about(.16,-22,27),about(.5,-14,21),about(.98,0,16)],12,13,[-.02,.6],pale);
    frame.muscle([upper(.88,-5,-22),about(.05,18,29),about(.24,24,27),about(.55,26,20),about(1.05,38,16)],12,12,[.0,.58],red);
    frame.muscle([upper(.96,-9,-25),about(.1,58,27),about(.3,66,25),about(.62,80,19),about(1.06,88,14)],13,11,[.02,.64],deep);
    frame.muscle([upper(.97,-13,-23),about(.12,98,24),about(.34,118,23),about(.66,132,18),about(1.03,142,16)],12,10,[.02,.68],red);
    // From the inner side: the flexors of the wrist and the fingers.
    frame.muscle([upper(.95,1,27),about(.1,238,27),about(.3,262,25),about(.62,296,18),about(1.04,318,15)],12,12,[.02,.6],red);
    frame.muscle([upper(.96,-2,28),about(.12,214,28),about(.34,240,25),about(.64,262,18),about(1.05,270,13)],13,12,[.02,.64],pale);
    frame.muscle([upper(.97,-7,26),about(.12,190,27),about(.36,208,25),about(.68,216,18),about(1.02,216,16)],12,11,[.02,.72],deep);
  }
}

// The tube and wrist frames are held fixed. Solve the elbow circle once
// for each grasp. The free swivel is chosen down and out from the ribs.
function support(base:T.Vector3,rig:number[][]){
  const root=new T.Group(),frame=new Part();
  root.position.copy(base);root.rotation.z=lean;
  const along=new V(1,0,0).applyAxisAngle(new V(0,0,1),-lean);
  for(const s of [-1,1]){
    const shoulder=new V(-32,-56,s*179);
    const wrist=new V(rig[s<0?1:5]![0]!*1000+30,-56,s*124)
      .sub(base).applyAxisAngle(new V(0,0,1),-lean);
    const axis=wrist.clone().sub(shoulder),reach=axis.length();
    axis.normalize();
    const distal=255,proximal=300;
    const u=(proximal**2+reach**2-distal**2)/(2*reach);
    const gravity=new V(0,-1,s*.48).projectOnPlane(axis).normalize();
    const elbow=shoulder.clone().addScaledVector(axis,u)
      .addScaledVector(gravity,sqrt(Math.max(0,proximal**2-u*u)));
    armStudy(frame,s,shoulder,elbow,wrist,along);
  }
  frame.build(root);
  return root;
}

export function anatomy(g:Float32Array,rig:number[][]){
  const vents=new Map(digitAt.map((digit,i)=>{
    const at=28+4*(5-i);
    return [digit,{x:1000*g[at]!,radius:1000*g[at+1]!}];
  }));
  const root=new T.Group(),grip=hands(rig,undefined,1000*g[10]!,vents);
  grip.group.rotation.x=-PI/2;
  root.add(grip.group);
  let face:ReturnType<typeof oralSection>|undefined,thorax:ReturnType<typeof chest>|undefined;
  const head=new V(-1000*(g[18]!+g[19]!/2),1000*(g[25]!-g[26]!),0);
  const base=head.clone().add(new V(-80,-62,0));
  let arms:T.Group|undefined;
  let isolate=-1;
  function pose({region,pose:p,hole}:Gesture){
    const oral=region==="mouth"||region==="seal"||region==="player";
    const breath=region==="chest"||region==="player";
    grip.group.visible=(!oral&&!breath)||region==="player";
    const selected=region==="pad"?digitAt[hole-1]!:-1;
    let changed=grip.group.visible&&grip.pose(p,region==="joints"||region==="pad",selected);
    if(selected!==isolate){
      grip.group.traverse(node=>{
        if(node.userData.digit!==undefined)node.visible=selected<0||node.userData.digit===selected;
      });
      changed=true;isolate=selected;
    }
    if(oral&&!face){face=oralSection(g);root.add(face.root);}
    if(region==="player"&&!arms){arms=support(base,rig);root.add(arms);}
    if(arms)arms.visible=region==="player";
    if(breath&&!thorax){thorax=chest();thorax.root.position.copy(base);root.add(thorax.root);}
    if(face)face.root.visible=oral;
    if(thorax)thorax.root.visible=breath;
    if(oral&&face!.pose(p,region))changed=true;
    if(breath&&thorax!.pose(p))changed=true;
    return changed;
  }
  function framing({region,hole}:Gesture){
    const x=1000*g[28+4*(6-hole)]!,middle=500*(g[28]!+g[48]!);
    const centre=(x:number,y:number)=>head.clone().add(new V(x,y,0));
    const at=(x:number,y:number,z:number)=>new V(x,y,z).applyAxisAngle(new V(0,0,1),lean).add(base);
    switch(region){
      case "player":return [at(60,-64,0),740,720,.13,-.56,-lean] as const;
      case "mouth":return [centre(-44,-6),174,124,.01,.018,0] as const;
      case "seal":return [centre(6,0),87,69,.06,-1.04,-.13] as const;
      case "chest":return [at(-15,-177,0),530,465,.08,-1.39,-lean] as const;
      case "pad":return [new V(x,12,0),54,38,.08,hole<=3?1.16:-1.16,-.13] as const;
      case "joints":return [new V(middle,7,0),265,230,.72,.43,-.25] as const;
      case "balance":return [new V(middle,-6,0),283,239,-1.08,.26,.08] as const;
      case "grip":return [new V(middle,1,0),258,226,.97,-.53,-.19] as const;
    }
  }
  // Coordinates of the contact sectors in Linkage::rim. The grip's
  // local +Y points toward world -Z after the quarter turn above.
  function rim(digit:number,phi:number){
    const {x,radius}=vents.get(digit)!;
    const z=-radius*sin(phi),tube=1000*g[10]!;
    return new V(x+radius*cos(phi),sqrt(tube*tube-z*z),z);
  }
  return {root,pose,framing,head,base,grip,rim};
}

type Project=(x:number,y:number,z:number)=>readonly [number,number];
export function anatomyLabels(ink:CanvasRenderingContext2D,p:Project,w:number,h:number,
    display:ReturnType<typeof anatomy>,{region,pose:b,hole}:Gesture){
  const small=w<555;
  const {head,base,grip}=display;
  const face=(x:number,y:number,z=0)=>new V(x+head.x,y+head.y,z);
  const body=(x:number,y:number,z:number)=>new V(x,y,z).applyAxisAngle(new V(0,0,1),lean).add(base);
  const digit=(j:number)=>{const v=grip.tip(j);return new V(v.x,v.z,-v.y);};
  ink.save();
  const mint="#a0f4dd",gold="#ffdf9f",pink="#ffae98";
  ink.font=(small?10:12)+"px Inter, sans-serif";
  // The instrument overlays use centred captions on this same canvas.
  ink.textAlign="left";ink.textBaseline="middle";
  ink.lineWidth=1;
  function mark(target:T.Vector3,text:string,t:number,right=false,colour=mint){
    const [x,y]=p(target.x,target.y,target.z);
    if(!(x>1&&x<w-1&&y>1&&y<h-1))return;
    const length=ink.measureText(text).width+14;
    const r=right?w-length-10:10,v=52+(h-(small?103:90))*t;
    const anchor=r+(right?0:length);
    ink.strokeStyle=colour+"a6";
    ink.beginPath();ink.moveTo(x,y);ink.lineTo(anchor+(right?-10:10),v);
    ink.lineTo(anchor,v);ink.stroke();
    ink.fillStyle="#08171ee8";ink.beginPath();ink.roundRect(r,v-10,length,20,4);ink.fill();
    ink.fillStyle=colour;
    ink.beginPath();ink.arc(x,y,2.35,0,2*PI);ink.fill();
    ink.fillText(text,r+7,v+.4);
  }
  const gap=b[83]!/(1000*adult.tongue_width_m);
  if(region==="mouth"){
    mark(face(-43,19),"Hard palate",0,false,gold);
    if(!small)mark(face(-75,13),"Soft palate",.27,false,pink);
    mark(face(-54,-7),"Tongue",.63,false,pink);
    mark(face(-18.8,11-gap),b[86]!>0?"Contact":gap>0&&gap<.1?"<0.1 mm gap":gap.toFixed(1)+" mm gap",.26,true);
    mark(face(-9,8,-4),"Incisors",0,true,gold);
    mark(face(5,3.1),"Lip seal",.48,true,pink);
    mark(face(-11,-28-1000*adult.mandible_lever_m*sin(b[84]!)),"Mandible",.91,true,gold);
  }else if(region==="seal"){
    mark(face(5,9,1),"Upper lip",.09,false,pink);
    mark(face(3,-10,1),"Lower lip",.94,false,pink);
    mark(face(2,-.34*b[87]!/(2000*adult.corner_width_m),15),
      b[87]!<=0?"Corners shut":(b[87]!<1?"<1":Math.round(b[87]!))+" mm² open",.65,false);
    if(!small)mark(face(2,0,0),"Beak",.23,true,gold);
  }else if(region==="chest"){
    mark(body(0,-62,0),"Trachea",0,false);
    mark(body(9,-121,-25),"Bronchi",.21,true);
    mark(body(8,-183,74),"Right · 3 lobes",.45,false,pink);
    mark(body(8,-197,-71),"Left · 2 lobes",.55,true,pink);
    const edge=diaphragmEdge(display.root);
    if(edge)mark(body(edge.x,edge.y,edge.z),"Diaphragm",.96,false,gold);
  }else if(region==="balance"){
    mark(digit(0),"Left · "+b[3]!.toFixed(2)+" N",.72,false);
    mark(digit(9),"Right · "+b[75]!.toFixed(2)+" N",.21,true,gold);
    mark(digit(8),"Brace",.91,true,pink);
  }else if(region==="player"){
    mark(face(-17,3),"Oral cavity",.08);
    mark(body(0,-82,0),"Trachea",.4);
    mark(body(10,-184,53),"Lungs",.74,false,pink);
    mark(digit(6),"Right hand",.46,true,gold);
    mark(digit(2),"Left hand",.21,true,gold);
  }else{
    const i=digitAt[hole-1]!,tip=digit(i);
    if(region==="pad"){
      mark(tip,"Distal phalanx",.1,false,gold);
      mark(tip.clone().add(new V(0,-3.7+.35*b[8*i+1]!,0)),"Fat lobules",.74,false,gold);
      mark(tip.clone().add(new V(0,-6.9+b[8*i+1]!,0)),"Dermis",.29,true,pink);
      // Show which parts of the rim touch even when the pad hides the
      // metal. A seated fraction and an effective vent area are different.
      const mask=b[99+2*i]!;
      let right=-Infinity,anchor=tip;
      ink.lineCap="round";
      for(let j=0;j<12;j++){
        const u=display.rim(i,j*PI/6),[x,y]=p(u.x,u.y,u.z);
        if(x>right&&(!mask||(mask&(1<<j)))){right=x;anchor=u;}
        ink.beginPath();ink.arc(x,y,small?1.5:2,0,2*PI);
        ink.strokeStyle="#08171edb";ink.lineWidth=1.3;ink.stroke();
        ink.fillStyle=mask&(1<<j)?mint:"#836c51";ink.fill();
      }
      ink.lineWidth=1;
      mark(anchor,Math.round(12*b[8*i+2]!)+"/12 seated",.80,true,mask?mint:gold);
    }else{
      mark(digit(1),"Left index",.09);
      // From the upper side only the left thumb clears the projected
      // fingers. Both supporting pads are visible from Balance.
      const right=hole>3;
      mark(digit(0),"Left thumb",.49,false,gold);
      mark(digit(7),"Right ring",.09,true);
      mark(tip,contactForce(b[8*i+3]!),.86,right,pink);
    }
  }
  ink.restore();
}
