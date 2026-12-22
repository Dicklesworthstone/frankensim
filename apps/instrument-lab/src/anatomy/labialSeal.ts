// A pair of lips supported by a rigid rim. Millimetres in the frame of
// the upper incisors. +X is anterior and Z is transverse. The geometry is
// illustrative. The jaw, compression and open area come from fs-biomech.
import * as T from "three";
import adult from "../../../../data/anatomy/human/airway.json" with {type:"json"};

type Side=1|-1;
export type Rim={
  radius:number; centre:number;
  back:number; front:number;
  height:(side:Side,x:number,z:number)=>number;
};
const {sin,cos,PI,abs,exp}=Math;
const {smoothstep:step,lerp}=T.MathUtils;
const bell=(x:number)=>exp(-x*x);
const cubic=(a:number,b:number,c:number,d:number,t:number)=>{
  const s=1-t;
  return s*s*(s*a+3*t*b)+t*t*(3*s*c+t*d);
};
const angleSteps=32,wing=40,sideSteps=32;
const halfSpan=25,edge=angleSteps+wing;
const inside=12,contact=5,red=22,skin=64;
const material=new T.MeshStandardMaterial({vertexColors:true,roughness:.58,side:T.DoubleSide});
const warm=new T.Color(0xe8ac8b),blush=new T.Color(0xbd6958),roll=new T.Color(0xffcfa3);
const wet=new T.Color(0x922f3e),vermilion=new T.Color(0xd7746e),depth=new T.Color(0x35131b);

// Continuous from the white roll to the cheeks. Put the philtral columns
// over the two peaks of the upper border and the labiomental fold beneath
// the lower one. The vestibules are recesses in the alae, not decals.
// Landmarks and terminology: https://pmc.ncbi.nlm.nih.gov/articles/PMC2884873/
function face(h:number,y:number,tone:T.Color){
  const malar=bell((h-34)/17)*bell((y-13)/22);
  const dimple=bell((h-24.5)/5)*bell((y+2)/8);
  const fold=bell((h-16+.41*(y-20))/2.3)*bell((y-11)/15);
  const chin=bell(h/19)*bell((y+34)/11);
  const masseter=bell((h-48)/12)*bell((y+4)/30);
  let x=5.6-.0156*h*h+6*malar+4.8*chin-1.5*fold-2.6*dimple+3.3*masseter;
  x-=1.85*bell(h/19)*bell((y+19)/3.9);
  // The lower border curls away under the chin and back along the
  // mandibular body. Do not end it in a flat plane across the cheeks.
  x-=19*step(-y+.22*h,37,58)+5*bell((h-39)/14)*step(-y,10,44);
  tone.copy(warm).lerp(blush,.20+.32*malar+.20*fold+.24*dimple);
  const nasal=step(y,10,21);
  if(y>0){
    const columns=bell((h-4+.08*(y-14))/1.65);
    x+=bell((y-15.7)/6)*(.76*columns-.53*bell(h/2.7));
    const bridge=bell(h/6.8)*step(y,22,35);
    const wing=bell((h-11.2)/5.5)*bell((y-27.8)/6.1);
    const ala=bell((h-16.2+.12*(y-26))/1.5)*bell((y-27.4)/5.1);
    const root=bell((y-21.5)/2.7)*bell(h/11);
    const flare=(h-7.9)/4.4;
    const under=1-flare*flare-((y-25.8+1.26*flare)/2.36)**2;
    const hollow=step(under,-.32,.8);
    x+=9.2*bridge+11.8*bell(h/8.3)*bell((y-30.7)/5.5)+7.6*wing-1.65*ala;
    x+=3.7*bell(h/2.7)*bell((y-25)/4.1)-3.0*root-4.1*hollow+.23*bell((under+.51)/.43);
    x-=5*step(y,40,58);
    tone.lerp(blush,.17*nasal*wing+.28*root+.21*ala).lerp(depth,step(under,-.18,.45));
  }
  return x;
}

// One row across the cutaneous surface per station on the lip profile.
// Store the three displacements once. Neither tessellation nor normals
// require a second model of the motion.
function surface(parent:T.Group,rim:Rim,up:Side,section:boolean,finish:T.MeshStandardMaterial){
  const band=inside+contact,border=band+red;
  const rows=border+(section?0:skin)+1;
  const extent=section?edge:edge+sideSteps,columns=section?edge+1:2*extent+1;
  const n=rows*columns;
  const xyz=new Float32Array(3*n),rgb=new Float32Array(3*n);
  const uv=finish.map?new Float32Array(2*n):undefined;
  const jaw=new Float32Array(n),gap=new Float32Array(n),squash=new Float32Array(n);
  const indices:number[]=[];
  const tone=new T.Color();
  const {radius,centre,front,back}=rim;
  // At the throat each opening is an elliptical segment. Integrate the
  // actual triangles, so the area follows the airway, even on coarse LODs.
  const length=halfSpan-radius;
  if(length<=0)throw Error("Rim does not fit the mouth");
  const amplitude=4000*adult.corner_width_m/(length*wing*sin(PI/wing));

  for(let j=0;j<columns;j++){
    const p=j-extent,a=abs(p),b=a-angleSteps;
    // Angular samples approach the sides of both apertures tangentially.
    const h=b<=0?radius*sin(PI*.5*a/angleSteps):
      b<=wing?radius+.5*length*(1-cos(PI*b/wing)):
      halfSpan+34*((a-edge)/sideSteps)**1.35;
    const z=p<0?-h:h;
    const soft=step(halfSpan-h,0,8);
    const corner=b>0&&b<wing?amplitude*sin(PI*b/wing):0;
    const part=(up>0?.16:-.84)*corner;
    const seat=centre*(1-step(h,radius,17))+.18*bell((h-17)/4)*step(h,radius,15)*soft;
    const tip=face(h,0,tone);
    const line=(x:number)=>b<=0?rim.height(up,x,z):seat;
    const anchor=lerp(tip,front,1-step(h,radius,halfSpan));
    const drive=1-step(h,radius-2,radius+4);
    const bow=bell((h-4.4)/2.8);
    const plump=up>0?bell(h/3.7):bell((h-5.5)/4.1);
    const high=up>0?10.1+1.4*bow-.68*plump:12.7+.68*plump;
    const seam=h>=halfSpan?0:up*high*cos(h*PI/(2*halfSpan))**.85;
    const rimX=face(h,seam,tone)+1.05*soft;
    // Keep the cut continuous beyond the commissure. There is only
    // cheek there and both halves share one cheek equator.
    const arch=Math.sqrt(Math.max(0,1-(h/halfSpan)**2));
    const retract=up<0?.68*arch:0;
    const peel=(up>0?.27:-.95)*arch*step(h,13,halfSpan);
    function add(k:number,x:number,y:number,air:number,lower:number,press=0){
      const i=j*rows+k;
      xyz[3*i]=x;xyz[3*i+1]=y;xyz[3*i+2]=z;
      // Pigment travels with the tissue during opening and compression.
      if(uv){
        uv[2*i]=z*(1+.00016*z*z)/69;
        uv[2*i+1]=(y+.29*x)/69;
      }
      tone.toArray(rgb,3*i);
      gap[i]=air;jaw[i]=lower;squash[i]=press;
      if(!j||!k||(Math.max(a,abs(p-1))>edge&&k<=border))return;
      const u=i-rows-1,v=i-rows;
      if(up>0)indices.push(u,v,i,i-1,u,i);
      else indices.push(u,i,v,i-1,i,u);
    }
    if(a<=edge){
      const start=anchor-(front-back)*soft;
      const rear=line(back);
      for(let k=0;k<inside;k++){
        const t=k/inside;
        // The wet face continues back into the oral vestibule.
        tone.copy(depth).lerp(wet,.61*t);
        const x=start-(11.7-1.2*plump)*soft*(1-t);
        const y=rear+up*(up>0?8.5:9.7)*soft*(1-t)**2;
        add(k,x,y,part*t,up<0?.75*(1-t)*soft:0);
      }
      for(let k=0;k<=contact;k++){
        const t=k/contact;
        tone.copy(wet).lerp(depth,.5-.13*t);
        add(inside+k,lerp(start,anchor,t),line(lerp(back,front,t)),part,0);
      }
      const bearing=line(front);
      const fullness=(5.15+1.1*plump)*soft;
      // The outward roll clears the seat before blending into the cheek.
      // Smooth only the external contour, never the edge of the aperture.
      const shoulder=up>0?Math.max(bearing,3.05*drive):Math.min(bearing,-5.6*drive);
      const reach=lerp(anchor,Math.max(anchor,rimX)+fullness,soft);
      for(let k=1;k<=red;k++){
        const t=k/red;
        const grooves=(.5+.5*sin(z*3.1+.55*sin(z*1.75)+1.25*t))**6*bell((t-.61)/.31)*soft;
        const x=cubic(anchor,reach,rimX+4.9*soft,rimX,t)-.095*grooves;
        const y=cubic(bearing,shoulder+up*fullness*(up>0?.15:.40),seam-up*1.56*soft,seam,t);
        tone.copy(wet).lerp(vermilion,.65*step(t,0,.5)+.17*plump);
        tone.lerp(warm,step(t,.90,1)).lerp(roll,.16*bell((t-.99)/.045));
        tone.lerp(depth,.52*(1-step(t,.02,.39))+.11*grooves+.29*(1-soft));
        add(band+k,x,y,lerp(part,peel,step(t,.09,1)),retract*t*t,drive*t*t*(1-t)*7.2);
      }
    }else{
      add(border,tip,0,0,0);
    }
    if(!section)for(let k=1;k<=skin;k++){
      const t=k/skin,d=(58-up*seam)*t;
      const y=seam+up*d;
      const x=face(h,y,tone)+soft*(1.05*bell(d/1.16)-.25*bell((d-2)/1.58));
      tone.lerp(roll,.14*soft*bell(d/.76)).lerp(blush,.29*soft*bell((d-1.4)/1.6));
      const drop=up<0?lerp(retract,1,step(-y,Math.max(0,-seam),25)):0;
      add(border+k,x,y,peel*(1-step(d,0,14)),drop);
    }
  }
  const geometry=new T.BufferGeometry(),position=new T.BufferAttribute(xyz.slice(),3);
  geometry.setIndex(indices);
  geometry.setAttribute("position",position);
  geometry.setAttribute("color",new T.BufferAttribute(rgb,3));
  if(uv)geometry.setAttribute("uv",new T.BufferAttribute(uv,2));
  const mesh=new T.Mesh(geometry,finish);
  mesh.name=up>0?"Upper lip":"Lower lip";
  mesh.castShadow=mesh.receiveShadow=true;
  parent.add(mesh);
  // Cut the median plane through the cushion. Follow the actual profile
  // through deformation, with an inner ring for orbicularis oris.
  const cap=section?median(parent,rows,up):undefined;
  const point=(columns-1)*rows;
  let lastAir=NaN,lastJaw=NaN,lastPress=NaN;
  return (opening:number,drop:number,compression:number)=>{
    if(opening===lastAir&&drop===lastJaw&&compression===lastPress)return;
    lastAir=opening;lastJaw=drop;lastPress=compression;
    const out=position.array;
    for(let i=0;i<n;i++){
      const d=drop*jaw[i]!,press=compression*squash[i]!;
      out[3*i]=xyz[3*i]!-.31*d+.43*press;
      out[3*i+1]=xyz[3*i+1]!+opening*gap[i]!-d-up*.28*press;
    }
    position.needsUpdate=true;
    geometry.computeVertexNormals();
    geometry.computeBoundingSphere();
    cap?.(position,point);
  };
}

function median(parent:T.Group,n:number,up:Side){
  const g=new T.BufferGeometry(),index:number[]=[];
  const pos=new T.BufferAttribute(new Float32Array(n*12+3),3);
  const rgb=new Float32Array(pos.array.length);
  const radii=[1,.83,.61,.52];
  const layers=[0xc26958,0xf0a57b,0xe99e72,0xa44340];
  for(let j=0;j<4;j++){
    const tone=new T.Color(layers[j]!);
    for(let k=0;k<n;k++){
      const a=j*n+k,b=j*n+(k+1)%n;
      tone.toArray(rgb,3*a);
      if(j===3)index.push(a,b,4*n);
      else index.push(a,b,a+n,b,b+n,a+n);
    }
  }
  new T.Color(0xce6156).toArray(rgb,n*12);
  g.setIndex(index);
  g.setAttribute("position",pos);g.setAttribute("color",new T.BufferAttribute(rgb,3));
  const cap=new T.Mesh(g,material);
  parent.add(cap);
  return (edge:T.BufferAttribute,start:number)=>{
    const x=2.7,y=up>0?7.25:-10;
    pos.setXYZ(4*n,x,y,0);
    for(let k=0;k<n;k++){
      const a=edge.getX(start+k),b=edge.getY(start+k);
      for(let j=0;j<4;j++){
        const r=radii[j]!;
        pos.setXYZ(j*n+k,lerp(x,a,r),lerp(y,b,r),0);
      }
    }
    pos.needsUpdate=true;
    g.computeVertexNormals();g.computeBoundingSphere();
  };
}

export function labialSeal(parent:T.Group,rim:Rim,texture?:()=>T.Texture){
  function build(half:boolean){
    const group=new T.Group();
    parent.add(group);
    const finish=half||!texture?material:material.clone();
    if(!half&&texture)finish.map=texture();
    const upper=surface(group,rim,1,half,finish),lower=surface(group,rim,-1,half,finish);
    if(!half){
      const recess=new T.Mesh(new T.SphereGeometry(1,32,18),new T.MeshStandardMaterial({color:0x35111b}));
      recess.position.set(-18,-3,0);recess.scale.set(10,24,31);
      group.add(recess);
    }
    return {group,upper,lower};
  }
  let full:ReturnType<typeof build>|undefined,cut:typeof full;
  return (half:boolean,upperMm:number,lowerMm:number,openingMm:number,dropMm:number)=>{
    const current=half?(cut??=build(true)):(full??=build(false));
    if(full)full.group.visible=!half;
    if(cut)cut.group.visible=half;
    current.upper(openingMm,0,upperMm);
    current.lower(openingMm,dropMm,lowerMm);
  };
}
