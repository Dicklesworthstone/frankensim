// One set, one camera, one frame at a time. The stage draws what it is given and never
// touches the audio: changing a view or losing the graphics device cannot stop a take.
import * as T from "three";
import {assemble,box,grain,group,drawing,material,mesh,tau,v} from "../steinwayCraft";
import {buildSet,places,RINGS,SPOKES,type DrumSet,type Piece,type Surface} from "./set";
import type {Station} from "./technique";

type Renderer=Pick<T.WebGLRenderer,"render"|"setDrawingBufferSize"|"shadowMap"|"dispose"|"toneMapping"|"toneMappingExposure">;
type Device=Renderer&{
  onDeviceLost:(info:{message:string})=>void;
  init():Promise<void>;renderAsync(s:T.Scene,c:T.Camera):Promise<void>;
  setRenderScale:(scale:number)=>number;getRenderScale:()=>number;
};
type Source={
  createWebGPURendererClass(three:typeof import("three/webgpu"),options:{
    visualPreset:"studio";forwardStudio:true;visualStaging:"none";autoIbl:"none";
    maxDraws:number;firstAdapter:{gpu:unknown;adapter:unknown};
  }):new(opts:T.WebGLRendererParameters)=>Device;
};
const [loadRenderer]=Object.values(import.meta.glob<Source>("../../../../../franken_threed/tools/ingest/three_renderer.mjs"));

export type Framing="set"|"kit"|"seat"|"snare"|"wires"|"kick"|"toms"|"hihat"|"pedal"|"cymbals"|"timpani"|"bongos"|
  "batter"|"tom-12"|"tom-14"|"kettle-low"|"kettle-high"|"bongo-macho"|"bongo-hembra"|
  "drummer"|"timpanist"|"bongosero"|"hands"|"mallets"|"palms"|"left"|"right"|"fingers"|"thumb"|"foot"|"hat";
type Shot={focus:T.Vector3;span:number;width:number;yaw:number;tilt:number;angle:number};
const shot=(x:number,y:number,z:number,span:number,width:number,yaw:number,tilt:number,angle=30):Shot=>({focus:v(x,y,z),span,width,yaw,tilt,angle});
const head=(p:Piece,span:number,yaw:number,tilt:number):Shot=>({focus:places[p].at.clone(),span,width:span*1.35,yaw,tilt,angle:28});
const shots:Record<Framing,Shot>={
  set:shot(-.28,.45,-.12,1.66,4.40,2.86,.235,27),
  kit:shot(.05,.585,-.24,1.50,2.12,2.72,.27,28),
  // Leave room for all four cymbals to be struck from the seat.
  seat:shot(.028,.75,-.34,1.48,2.04,-.03,.97,38),
  snare:shot(-.17,.625,.05,.34,.52,.42,.62,26),
  wires:shot(-.17,.515,.06,.27,.46,-.62,-.62,28),
  kick:shot(.10,.26,-.52,.62,.92,2.60,.13,28),
  batter:head("kick",.50,.73,.14),
  "tom-12":head("tom-12",.38,.28,.72),
  "tom-14":head("tom-14",.43,.36,.72),
  "kettle-low":head("kettle-low",.72,2.82,.62),
  "kettle-high":head("kettle-high",.65,3.45,.62),
  "bongo-macho":head("bongo-macho",.22,2.86,.65),
  "bongo-hembra":head("bongo-hembra",.26,3.42,.65),
  toms:shot(.18,.66,-.17,.76,1.02,.52,.66,28),
  hihat:shot(-.555,.84,-.05,.30,.52,.55,.22,25),
  // Look through the gap at rim height so a real 2 mm opening is visible.
  pedal:{...head("hihat",.24,.14,0),width:.44},
  cymbals:shot(.08,1.05,-.45,.74,1.52,.10,.86,30),
  timpani:shot(-1.70,.52,-.02,1.06,1.82,2.70,.50,28),
  bongos:shot(1.425,.855,.02,.36,.58,2.62,.45,27),
  drummer:shot(0,.625,-.06,2.13,2.29,2.36,.42,31),
  timpanist:shot(-1.69,.82,.22,2.14,2.03,3.65,.20,32),
  bongosero:shot(1.42,.85,.23,2.04,1.20,2.60,.17,32),
  hands:shot(-.15,.83,.025,.92,1.16,-.12,1.30,32),
  mallets:shot(-1.70,.96,.30,.69,1.38,3.04,.92,32),
  palms:shot(1.42,1.005,.093,.34,.55,-.20,1.13,32),
  left:shot(-.26,.78,.18,.285,.37,-2.04,.84,28),
  right:shot(-.08,.91,.12,.285,.37,2.04,.84,28),
  thumb:shot(1.32,.997,.011,.265,.365,1.04,.87,28),
  fingers:shot(1.47,.997,.011,.265,.365,-1.04,.87,28),
  foot:shot(.10,.161,-.174,.41,.56,1.64,.24,30),
  hat:shot(-.555,.135,.127,.36,.52,-1.12,.38,32),
};

// The room, shared by what is drawn and by what the metal mirrors.
const hall={w:8.4,d:6.6,h:3.5,centre:v(-.28,0,-.2)};
const carpet={w:2.5,d:1.95,x:.06,z:-.06};

/** What polished metal sees from the middle of the kit: the lit floor with the rug and the shadows on it, slats and
 *  lamp strips on dark walls, softboxes overhead, and the dark bodies of the other drums around. A plain gradient
 *  would leave every upright tube grey, because seen from above it mirrors the floor. */
/** How the same room is lit for what is made of gold: the floor as bright as it is drawn, and lamps that the tone curve does not bleach. */
const forGold={floor:2.4,lamps:.4};

function surroundingLight(gold?:typeof forGold){
  const w=gold?512:1024,h=w/2,a=new Uint16Array(w*h*4);
  const lamps:[number,number,number,number,number,number,number][]=[ // azimuth, elevation, half widths, r g b
    [.35,1.02,1.15,.17,10,9.1,7.9],[-2.4,.92,.85,.12,6.8,6.7,6.8],[1.75,.42,.15,.46,4.4,5.0,6.0],
    [-1.35,.40,.18,.50,7.2,5.6,4.0],[2.95,.36,.34,.10,3.4,2.8,2.2],[-.25,.30,.26,.09,2.9,2.6,2.2]];
  const bodies:[number,number,number,number,number,number,number][]=[ // the same for what stands around, radiance r g b
    [-.35,-.42,.20,.30,.020,.010,.011],[.55,-.30,.09,.42,.012,.012,.014],[1.25,-.38,.24,.26,.034,.014,.014],
    [2.25,-.26,.13,.38,.010,.011,.014],[-1.05,-.24,.07,.50,.014,.014,.016],[-1.75,-.40,.22,.24,.030,.013,.013],[-2.75,-.30,.12,.40,.010,.010,.012]];
  const inside=(q:number)=>Math.exp(-(q**8)),{w:rw,d:rd,h:rh,centre}=hall,height=.62;
  // Each patch is a factor along the azimuth times one along the elevation, so its edge is worked out once a column and once a row.
  const patches=(list:typeof lamps)=>list.map(([c,l,q,t,...lit])=>({lit,
    across:Float64Array.from({length:w},(_,x)=>{const az=(x/w-.5)*tau;return inside(Math.atan2(Math.sin(az-c),Math.cos(az-c))/q);}),
    up:Float64Array.from({length:h},(_,y)=>inside(((y/h-.5)*Math.PI-l)/t))}));
  const dark=patches(bodies),bright=patches(lamps);
  for(let y=0;y<h;y++){
    const el=(y/h-.5)*Math.PI,dy=Math.sin(el),flat=Math.cos(el);
    for(let x=0;x<w;x++){
      const az=(x/w-.5)*tau,dx=Math.cos(az)*flat,dz=Math.sin(az)*flat;
      const wallX=(Math.sign(dx)*rw/2+centre.x)/(dx||1e-9),wallZ=(Math.sign(dz)*rd/2+centre.z)/(dz||1e-9),wall=Math.min(wallX,wallZ);
      const level=dy<0?-height/dy:dy>0?(rh-height)/dy:1e9;
      let r=.012,g=.013,b=.017;
      if(level<wall&&dy<0){
        const px=dx*level,pz=dz*level,far=Math.hypot(px,pz),u=Math.abs(px-carpet.x)/(carpet.w/2),t=Math.abs(pz-carpet.z)/(carpet.d/2);
        const pool=gold?.floor??.30+1.15*Math.exp(-((far/1.9)**2)),shade=1-.78*Math.exp(-(((px-.12)/.42)**2+((pz+.12)/.40)**2));
        if(Math.max(u,t)<1){
          const rim=Math.min((1-u)*carpet.w/2,(1-t)*carpet.d/2),yellow=Math.abs(rim-.058)<.007||Math.abs(rim-.29)<.008;
          // The medallion breaks up what a drum over the middle mirrors. Reds are held back: one picture serves the
          // kettles too, and those stand on bare boards.
          // Its outline is soft: a hard one would stand on a close shell as if it were painted there.
          const petal=far/(.50+.035*Math.cos(12*Math.atan2(pz,px))),q=petal<1.2?.5+.5*Math.cos(2.5*Math.PI*petal):0;
          [r,g,b]=yellow?[.32,.23,.11]:rim<.29?[.030,.045,.072]:petal<1.2?[.060+.20*q,.062+.14*q,.074+.08*q]:[.150,.092,.080];
        }else{
          const seam=Math.abs((pz/.115)%1)<.05?.35:1;
          r=.27*seam;g=.165*seam;b=.105*seam;
        }
        const f=pool*shade;r*=f;g*=f;b*=f;
      }else if(level<wall){r=.018;g=.018;b=.021;}
      else{
        const up=height+dy*wall,along=wallX<wallZ?dz*wall:dx*wall;
        const slat=up>.34&&up<3.1&&Math.abs((along/.105)%1)<.5&&Math.floor(Math.abs(along)/.84)%3!==1;
        if(slat){const f=.55+.6*up/3;r=.115*f;g=.060*f;b=.034*f;}
        if(Math.abs(up-3.18)<.05&&Math.abs((along/2.52)%1)<.44){r=8;g=5.9;b=3.7;}
      }
      for(const {lit,across,up} of dark){
        const k=across[x]!*up[y]!;
        r+=(lit[0]!-r)*k;g+=(lit[1]!-g)*k;b+=(lit[2]!-b)*k;
      }
      for(const {lit,across,up} of bright){
        const k=(gold?.lamps??1)*across[x]!*up[y]!;
        r+=lit[0]!*k;g+=lit[1]!*k;b+=lit[2]!*k;
      }
      const i=4*(x+w*y);
      a[i]=T.DataUtils.toHalfFloat(r);a[i+1]=T.DataUtils.toHalfFloat(g);a[i+2]=T.DataUtils.toHalfFloat(b);a[i+3]=T.DataUtils.toHalfFloat(1);
    }
  }
  const t=new T.DataTexture(a,w,h,T.RGBAFormat,T.HalfFloatType);
  t.mapping=T.EquirectangularReflectionMapping;t.magFilter=t.minFilter=T.LinearFilter;t.needsUpdate=true;
  return t;
}

/** A quiet live room: planks, a rug, slatted walls that open towards the camera. */
function room(parent:T.Group){
  const {w,d,h,centre}=hall;
  const reach=2.6,planks=grain(0x46290f,7*reach,5*reach,.68,true),slat=material(0x5b3a24,.5),wall=material(0x141a22,.86),dark=material(0x0c1015,.92);
  planks.envMapIntensity=.32;
  // The boards run on past the walls that stand open, so a tall window never sees their end.
  const floor=mesh(parent,new T.PlaneGeometry(w*reach,d*reach),planks,false);
  floor.rotation.x=-Math.PI/2;floor.position.copy(centre);
  // A worn hand-knotted rug: a madder field, an indigo border, medallions; colours stay close together.
  const pile=drawing(1536,1200,p=>{
    p.fillStyle="#1d2734";p.fillRect(0,0,1536,1200);
    const frame=(i:number,c:string,t:number)=>{p.strokeStyle=c;p.lineWidth=t;p.strokeRect(i,i,1536-2*i,1200-2*i);};
    p.fillStyle="#4b1a1e";p.fillRect(190,190,1156,820);
    frame(30,"#7c653a",6);frame(48,"#381418",16);frame(178,"#7c653a",5);frame(196,"#1a222d",12);
    const petal=(x:number,y:number,r:number,n:number,c:string)=>{
      p.fillStyle=c;
      for(let i=0;i<n;i++){p.save();p.translate(x,y);p.rotate(tau*i/n);p.beginPath();p.moveTo(0,0);p.quadraticCurveTo(r*.34,-r*.55,0,-r);p.quadraticCurveTo(-r*.34,-r*.55,0,0);p.fill();p.restore();}
    };
    for(let i=0;i<18;i++)for(const y of [113,1087]){const x=113+i*77;petal(x,y,i%2?30:21,8,i%2?"#66502c":"#5c2023");petal(x,y,9,6,"#8b7749");}
    for(let i=1;i<13;i++)for(const x of [113,1423]){const y=113+i*75;petal(x,y,i%2?30:21,8,i%2?"#66502c":"#5c2023");petal(x,y,9,6,"#8b7749");}
    for(let i=0;i<10;i++)for(let j=0;j<7;j++){const x=262+i*112,y=258+j*114;petal(x,y,(i+j)%2?27:17,6,(i+j)%2?"#23303f":"#6b5630");}
    for(const [r,n,c] of [[236,16,"#1f2b39"],[196,16,"#6b5630"],[164,12,"#5c2023"],[112,12,"#23303f"],[62,8,"#7c653a"]] as const)petal(768,600,r,n,c);
    const n=p.getImageData(0,0,1536,1200);
    for(let y=0;y<1200;y++)for(let x=0;x<1536;x++){
      const i=4*(y*1536+x),knot=((Math.imul(x+y*7919,0x2c1b3c6d)>>>9)%997)/997,f=.80+.20*knot+.10*Math.sin(y*2.1);
      for(let k=0;k<3;k++)n.data[i+k]!*=f;
    }
    p.putImageData(n,0,0);
  });
  const rug=mesh(parent,new T.BoxGeometry(carpet.w,.008,carpet.d),[dark,dark,new T.MeshStandardMaterial({map:pile,roughness:.97}),dark,dark,dark] as unknown as T.Material,false);
  rug.position.set(carpet.x,.0045,carpet.z);
  const ceiling=mesh(parent,new T.PlaneGeometry(w,d),dark,false);
  ceiling.rotation.x=Math.PI/2;ceiling.position.copy(centre);ceiling.position.y=h;
  const lamp=new T.MeshBasicMaterial({color:0xffd9a6});
  const side=(angle:number,width:number,depth:number)=>{
    const normal=v(Math.sin(angle),0,Math.cos(angle));
    const g=assemble(parent,q=>{
      box(q,wall,0,h/2,-.05,width,h,.1);
      box(q,dark,0,.07,.012,width,.14,.024);
      const n=Math.floor(width/.105);
      for(let i=0;i<n;i++){
        // Bays of thin battens, with the lining bare between them: the room is solved with each wall as one plane.
        const x=(i+.5-n/2)*.105,bay=Math.floor(i/8)%3,deep=.022;
        if(bay!==1)box(q,slat,x,1.72,deep/2,.052,2.75,deep);
      }
      for(let k=0;k<Math.floor(width/2.5);k++){
        const x=(k+.5-Math.floor(width/2.5)/2)*2.52;
        box(q,lamp,x,3.18,.10,1.1,.026,.03);box(q,dark,x,3.205,.095,1.16,.025,.08);
      }
    });
    g.position.copy(centre).addScaledVector(normal,-depth/2);g.rotation.y=angle;
    // A wall at the eye's back is not seen. The key light comes in through it, so it must not darken the floor either.
    let casts=true;
    return(eye:T.Vector3,light:T.Vector3)=>{
      g.visible=normal.dot(eye)-normal.dot(g.position)>.12;
      const now=normal.dot(light)<=0;
      if(now!==casts){casts=now;g.traverse(o=>{o.castShadow=now;});}
    };
  };
  const walls=[side(0,w,d),side(Math.PI,w,d),side(Math.PI/2,d,w),side(-Math.PI/2,d,w)];
  // Contact shading under the feet: soft, and only as dark as a lamp-lit rug would be.
  const shade=drawing(256,256,p=>{
    const g=p.createRadialGradient(128,128,1,128,128,128);
    g.addColorStop(0,"#0009");g.addColorStop(.6,"#0005");g.addColorStop(1,"#0000");p.fillStyle=g;p.fillRect(0,0,256,256);
  });
  const occlude=(x:number,z:number,sx:number,sz:number,y:number)=>{
    const m=mesh(parent,new T.PlaneGeometry(sx,sz),new T.MeshBasicMaterial({map:shade,transparent:true,depthWrite:false}),false);
    m.rotation.x=-Math.PI/2;m.position.set(x,y,z);m.receiveShadow=false;
  };
  const k=places.kick.at,t=places["tom-14"].at;
  occlude(k.x,k.z-.23,.9,1.0,.0105);occlude(t.x,t.z,.8,.8,.0112);occlude(places.snare.at.x,places.snare.at.z,.7,.7,.0119);
  for(const p of ["kettle-low","kettle-high"] as const)occlude(places[p].at.x,places[p].at.z,1.25,1.25,.0021);
  occlude(1.42,.02,.75,.75,.0021);
  /** `light`: the way the key light travels. */
  return(eye:T.Vector3,light:T.Vector3)=>{for(const show of walls)show(eye,light);};
}

/** `sectioned` names the vessel that is cut open towards the camera. */
export type Look={framing:Framing;gold:Station|false;zoom:number;sectioned:Piece|null;follow?:()=>T.Vector3|undefined};
type Field={face:Surface;grid?:boolean;speed?:Float32Array;scale?:number;tip?:{points:{x:number;y:number}[];fraction:number}};
export type Presentation={caption:()=>void;field?:Field};
type Draw=(set:DrumSet,eye:T.Camera)=>void|Presentation;

/** Project the actual displayed samples, including their enlarged lift.
 * The field and camera remain fixed until this frame has been presented. */
function overlay(host:HTMLElement,eye:T.Camera){
  const ns="http://www.w3.org/2000/svg",svg=document.createElementNS(ns,"svg");
  svg.id="vectors";svg.setAttribute("aria-hidden","true");host.append(svg);
  const path=(name:string)=>{
    const p=document.createElementNS(ns,"path");p.setAttribute("class",name);svg.append(p);return p;
  };
  const grid=path("grid"),dots=path("dots"),positive=path("out"),negative=path("in"),peak=path("peak"),load=path("force");
  const point=v(),normal=v(),world=v(),axis=v(0,1,0);
  return(field:Field|undefined,w:number,h:number)=>{
    svg.style.display=field?"":"none";
    if(!field)return;
    const {face,tip,speed}=field,{mesh,radius}=face;
    mesh.updateWorldMatrix(true,false);
    const position=mesh.geometry.getAttribute("position");
    normal.copy(axis).transformDirection(mesh.matrixWorld);
    // Do not draw through the back of a drum when the eye has orbited underneath.
    if(world.setFromMatrixPosition(mesh.matrixWorld).sub(eye.position).dot(normal)>=0){svg.style.display="none";return;}
    const project=(p:T.Vector3)=>{
      world.copy(p).applyMatrix4(mesh.matrixWorld).project(eye);
      return world.z>=-1&&world.z<=1?new T.Vector2((world.x+1)*w/2,(1-world.y)*h/2):null;
    };
    const xy=(a:T.Vector2)=>a.x.toFixed(1)+" "+a.y.toFixed(1);
    const arrow=(a:T.Vector2,b:T.Vector2)=>{
      const d=b.clone().sub(a),len=d.length();
      if(len<1)return "";
      const line="M"+xy(a)+"L"+xy(b);
      if(len<4)return line;
      d.multiplyScalar(Math.min(6,len*.45)/len);
      const c=b.clone().sub(d),wing=new T.Vector2(d.y,-d.x).multiplyScalar(.52);
      return line+"M"+xy(c.clone().add(wing))+"L"+xy(b)+" "+xy(c.sub(wing));
    };
    let net="",pins="",out="",into="",guide="",push="";
    if(field.grid){
      // A subset of the polar display grid. Do not join across the camera plane.
      const line=(first:number,n:number,step:number)=>{
        let pen=false;
        for(let i=0;i<n+(step===1?1:0);i++){
          const p=project(point.fromBufferAttribute(position,first+i%n*step));
          if(p)net+=(pen?"L":"M")+xy(p);
          pen=!!p;
        }
      };
      for(let j=2;j<RINGS;j+=3)line(j*SPOKES,SPOKES,1);
      for(let i=0;i<SPOKES;i+=3)line(i,RINGS,SPOKES);
    }
    if(speed){
      const marker=(k:number)=>{
        const a=project(point.fromBufferAttribute(position,k));
        if(!a)return;
        pins+="M"+xy(a)+"h.1";
        const amplitude=T.MathUtils.clamp(speed[k]!*field.scale!,-1,1);
        const b=project(point.addScaledVector(axis,.22*radius*amplitude));
        if(b){if(amplitude>0)out+=arrow(a,b);else into+=arrow(a,b);}
      };
      if(!face.inner)marker(RINGS*SPOKES);
      for(let j=4;j<RINGS;j+=6)for(let i=0;i<SPOKES;i+=j<10?12:j<16?6:3)marker(j*SPOKES+i);
    }
    if(tip){
      const {points,fraction}=tip;
      let x=0,y=0;
      const pad=(u:number,v:number)=>point.set(u,face.height(Math.hypot(u,v))+face.lift(u,v),-v);
      for(const p of points){
        x+=p.x;y+=p.y;
        const mark=project(pad(p.x,p.y));
        if(mark)push+="M"+xy(mark)+"m-5 0a5 5 0 1 0 10 0a5 5 0 1 0 -10 0";
      }
      // One maximum across the pads, drawn over their centre.
      const a=project(pad(x/points.length,y/points.length));
      const b=project(point.clone().addScaledVector(axis,.55*radius));
      const c=project(point.addScaledVector(axis,.55*radius*fraction));
      if(a&&b)guide="M"+xy(a)+"L"+xy(b)+"m-4 0h8";
      if(a&&c)push+=arrow(c,a);
    }
    grid.setAttribute("d",net);dots.setAttribute("d",pins);positive.setAttribute("d",out);
    negative.setAttribute("d",into);peak.setAttribute("d",guide);load.setAttribute("d",push);
  };
}

function release(root:T.Object3D){
  const done=new Set<T.Material>();
  root.traverse(o=>{
    if(o instanceof T.InstancedMesh)o.dispose();
    if(!(o instanceof T.Mesh||o instanceof T.Line))return;
    o.geometry.dispose();
    for(const m of Array.isArray(o.material)?o.material:[o.material])if(!done.has(m)){
      done.add(m);
      for(const t of Object.values(m))if(t instanceof T.Texture)t.dispose();
      m.dispose();
    }
  });
  root.removeFromParent();
}

export type Stage=Awaited<ReturnType<typeof stage>>;
/** `clear` settles once the page has asked for its other files. Building the scene holds the page, so it waits for that. */
export async function stage(host:HTMLElement,status:(s:string)=>void,preferWebGL=false,clear?:Promise<unknown>){
  let canvas=host.querySelector("canvas")!;
  const gpu=(navigator as Navigator&{gpu?:{requestAdapter():Promise<unknown>}}).gpu;
  const adapter=!preferWebGL&&loadRenderer&&gpu?.requestAdapter?.().catch(()=>null);
  const library=adapter&&adapter.then(found=>found?Promise.all([loadRenderer!(),import("three/webgpu")]):null);
  library&&library.catch(()=>{}); // told below, where the page falls back
  await clear;
  const scene=new T.Scene(),world=group(scene),surroundings=group(scene);
  const camera=new T.PerspectiveCamera(30,1,.01,30);
  const env=surroundingLight();
  scene.environment=env;scene.environmentIntensity=.62;scene.background=new T.Color(0x0b0f14);
  const openWalls=room(surroundings);
  let golden:T.Texture|undefined;
  const set=buildSet(world,()=>golden??=surroundingLight(forGold),scene.environmentIntensity);let gold:Look["gold"]=false;
  const ambience=new T.HemisphereLight(0xd8e6ff,0xc98a58,.38);
  scene.add(ambience);
  const lamp=(c:number,p:number)=>{const l=new T.DirectionalLight(c,p);scene.add(l,l.target);return l;};
  const key=lamp(0xffe2c2,2.5),fill=lamp(0xc4d3f2,.66),rim=lamp(0xffd0a0,.85);
  key.castShadow=true;key.shadow.mapSize.set(2048,2048);key.shadow.bias=-.00016;
  const target=v(),pan=v(),ray=v();
  let azimuth=0,elevation=0,scale=1,w=1,h=1,lastWidth=0,lastHeight=0;
  let look:Look={framing:"set",gold:false,zoom:1,sectioned:null},apply:Draw=()=>{};
  let from:Shot|null=null,to=shots.set,turned=0;
  let busy=false,queued=false,lost=false,destroyed=false,moving=0,live=false,slow=0,quality=1;
  let presented:Promise<void>|undefined;
  const still=window.matchMedia("(prefers-reduced-motion: reduce)");
  let renderer:Renderer,other:{renderer:Renderer;canvas:HTMLCanvasElement}|undefined;
  const vectors=overlay(host,camera);

  function size(){
    w=Math.max(1,canvas.clientWidth);h=Math.max(1,canvas.clientHeight);
    if(w===lastWidth&&h===lastHeight)return;
    lastWidth=w;lastHeight=h;
    renderer.setDrawingBufferSize(w,h,Math.min(Math.max(2,Math.min(window.devicePixelRatio,3)),Math.sqrt(2940000/(w*h))));
    camera.aspect=w/h;
  }
  const ease=(t:number)=>t*t*(3-2*t);
  function current():Shot{
    if(!from)return to;
    const t=ease(T.MathUtils.clamp((performance.now()-turned)/620,0,1));
    if(t>=1){from=null;return to;}
    const mix=(a:number,b:number)=>a+(b-a)*t;
    let dy=to.yaw-from.yaw;dy=Math.atan2(Math.sin(dy),Math.cos(dy));
    return{focus:from.focus.clone().lerp(to.focus,t),span:mix(from.span,to.span),width:mix(from.width,to.width),
      yaw:from.yaw+dy*t,tilt:mix(from.tilt,to.tilt),angle:mix(from.angle,to.angle)};
  }
  function pose(){
    const s=current(),centre=target.copy(s.focus).add(pan);
    const height=scale/look.zoom*Math.max(s.span,s.width/camera.aspect);
    const radius=height/(2*Math.tan(s.angle*Math.PI/360));
    const a=s.yaw+azimuth,b=T.MathUtils.clamp(s.tilt+elevation,-1.2,1.54);
    ray.set(Math.sin(a)*Math.cos(b),Math.sin(b),Math.cos(a)*Math.cos(b));
    camera.position.copy(centre).addScaledVector(ray,radius);
    // Looking up at the wires must not put the eye under the floor.
    if(camera.position.y<.03)camera.position.y=.03;
    camera.fov=s.angle;camera.near=Math.max(.004,.03*radius);camera.far=radius+16;
    camera.lookAt(centre);camera.updateProjectionMatrix();camera.updateMatrixWorld();
    const r=T.MathUtils.clamp(height*1.05,.42,2.7);
    // The key stays over the camera's left shoulder, high, so every rim catches it.
    const side=v(ray.z,0,-ray.x).normalize();
    key.position.copy(centre).addScaledVector(side,-1.7).addScaledVector(ray,1.5).add(v(0,3.1,0));
    fill.position.copy(centre).addScaledVector(side,2.2).addScaledVector(ray,1.2).add(v(0,1.1,0));
    rim.position.copy(centre).addScaledVector(ray,-2.4).addScaledVector(side,.8).add(v(0,1.9,0));
    for(const l of [key,fill,rim])l.target.position.copy(centre);
    openWalls(camera.position,centre.clone().sub(key.position));
    key.shadow.normalBias=.0007*r;key.shadow.radius=3;
    Object.assign(key.shadow.camera,{left:-r,right:r,bottom:-r,top:r,near:.3,far:9});
    key.shadow.camera.updateProjectionMatrix();
  }
  function configure(){
    lastWidth=lastHeight=0;renderer.shadowMap.enabled=true;renderer.shadowMap.type=T.PCFShadowMap;size();pose();
  }
  const events=new AbortController(),{signal}=events;
  function webgl(canvas:HTMLCanvasElement){
    const gl=new T.WebGLRenderer({canvas,alpha:false,antialias:true,powerPreference:"high-performance"});
    gl.toneMapping=T.AgXToneMapping;gl.toneMappingExposure=1.16;
    canvas.addEventListener("webglcontextlost",e=>{
      if(renderer!==gl){if(other?.renderer===gl){other=undefined;gl.dispose();}return;}
      e.preventDefault();lost=true;delete canvas.dataset.ready;status("Restoring the picture…");
    },{signal});
    canvas.addEventListener("webglcontextrestored",()=>{if(renderer===gl){lost=false;status("");configure();draw();}},{signal});
    canvas.dataset.renderer="WebGL 2";return gl;
  }
  function fallback(){renderer=webgl(canvas);configure();}
  function report(error:unknown){
    console.error(error);status("The 3D view stopped. The sound goes on.");
    canvas.dataset.error=String(error).slice(0,140);queued=busy=false;
  }
  function draw(){
    if(destroyed||lost)return;
    if(busy){queued=true;return;}
    try{
      if(gold!==look.gold){set.gild(look.gold);gold=look.gold;}
      size();pose();
      set.drums["tom-14"].g.visible=set.floorLegs.visible=look.framing!=="foot"&&look.framing!=="batter";
      for(const [piece,open] of Object.entries(set.vessels))open(piece===look.sectioned?camera.position:null);
      const {framing}=look,metal=gold,presentation=apply(set,camera);
      // The player was placed from this very audio sample. Track the
      // hand without clearing a visitor's orbit, pan or magnification.
      const centre=look.follow?.();
      if(centre){to={...to,focus:centre};pose();}
      const finish=()=>{
        if(destroyed||lost)return;
        if(look.framing===framing)canvas.dataset.ready=framing;
        canvas.dataset.made=metal?"gold":"";
        presentation?.caption();vectors(presentation?.field,w,h);busy=false;
        if(queued||from){queued=false;requestAnimationFrame(draw);}
      };
      if("renderAsync" in renderer){
        busy=true;
        const device=renderer as Device,turning=live||moving>0||from!==null;
        if(!turning)slow=0;
        quality=slow>5?.76:1;
        if(device.getRenderScale()!==quality)device.setRenderScale(quality);
        const start=performance.now();
        presented=device.renderAsync(scene,camera).then(()=>{
          if(renderer!==device||lost)return;
          if(turning&&slow<=5)slow=performance.now()-start>36?slow+1:Math.max(0,slow-1);
          finish();
        },e=>{if(!lost&&device===renderer)report(e);});
      }else{busy=true;renderer.render(scene,camera);finish();}
    }catch(error){report(error);}
  }
  /** A canvas that held another kind of picture cannot be used again. */
  function fresh(){
    const next=canvas.cloneNode(false) as HTMLCanvasElement;
    canvas.replaceWith(next);canvas=next;
  }
  const first=await adapter;
  if(library&&first){
    try{
      const [{createWebGPURendererClass},three]=(await library)!;
      const WebGPU=createWebGPURendererClass(three,{visualPreset:"studio",forwardStudio:true,visualStaging:"none",autoIbl:"none",
        maxDraws:512,firstAdapter:{gpu,adapter:first}});
      const init=async()=>{
        const device=new WebGPU({canvas,antialias:true,alpha:false});
        device.toneMapping=T.AgXToneMapping;device.toneMappingExposure=1.18;renderer=device;
        await device.init();configure();await device.renderAsync(scene,camera);
        canvas.dataset.renderer="FrankenThreeD · WebGPU · Studio";
        device.onDeviceLost=async info=>{
          if(other?.renderer===device){other=undefined;device.dispose();return;}
          if(renderer!==device||destroyed||lost)return;
          lost=true;busy=queued=false;delete canvas.dataset.ready;status("Restoring the picture…");
          console.warn("Lost the drums' graphics device",info.message);
          try{device.dispose();await init();lost=false;status("");draw();}
          catch(e){
            console.warn("Studio renderer did not come back",e);
            if(destroyed)return;
            try{resize.unobserve(canvas);fresh();fallback();resize.observe(canvas);lost=busy=queued=false;status("");draw();}
            catch(e){report(e);}
          }
        };
      };
      await init();
    }catch(e){
      console.warn("Studio renderer unavailable",e);
      renderer!?.dispose();
      fresh();fallback();
    }
  }else fallback();

  const pointers=new Map<number,{x:number;y:number}>();
  const reset=()=>{azimuth=elevation=0;scale=1;pan.setScalar(0);draw();};
  const zoom=(f:number)=>{scale=T.MathUtils.clamp(scale*f,.12,2.6);draw();};
  const spread=()=>{const [a,b]=[...pointers.values()];return a&&b?Math.hypot(b.x-a.x,b.y-a.y):0;};
  host.addEventListener("contextmenu",e=>e.preventDefault(),{signal});
  host.addEventListener("pointerdown",e=>{
    if(e.defaultPrevented)return; // a strike captured by the live set
    canvas.setPointerCapture(e.pointerId);pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});moving=pointers.size;
  },{signal});
  host.addEventListener("pointermove",e=>{
    const a=pointers.get(e.pointerId);if(!a)return;
    const before=spread(),dx=e.clientX-a.x,dy=e.clientY-a.y;a.x=e.clientX;a.y=e.clientY;
    if(moving>1){const after=spread();if(before>6&&after>6)zoom(before/after);return;}
    if(e.shiftKey||e.buttons===2){
      const span=2*camera.position.distanceTo(target)*Math.tan(camera.fov*Math.PI/360)/h;
      pan.add(v(-dx*span,dy*span,0).applyQuaternion(camera.quaternion));
    }else{azimuth-=dx*.0062;elevation+=dy*.0055;}
    draw();
  },{signal});
  host.addEventListener("lostpointercapture",e=>{if(pointers.delete(e.pointerId)){moving=pointers.size;if(!moving)draw();}},{signal});
  // Two quick strokes on a drum are two strokes.
  host.addEventListener("dblclick",e=>{if(!document.body.classList.contains("live")||!pick(e.clientX,e.clientY))reset();},{signal});
  // Where the picture fills the window, the wheel has to bring the rest of the page: there it zooms once the picture has
  // been pressed, until the pointer leaves it.
  let taken=false;
  host.addEventListener("pointerdown",()=>{taken=true;},{signal,capture:true});
  host.addEventListener("pointerleave",()=>{taken=false;},{signal});
  host.addEventListener("wheel",e=>{
    if(!taken&&!e.ctrlKey&&host.clientHeight>.75*innerHeight&&!document.body.classList.contains("wide"))return;
    e.preventDefault();zoom(Math.exp(T.MathUtils.clamp(e.deltaY*(e.ctrlKey?.012:.0015),-.5,.5)));
  },{signal,passive:false});
  const resize=new ResizeObserver(()=>draw());resize.observe(canvas);

  // On browsers that relay audio through the UI thread, a long Studio
  // frame can stall the mixer. The visitor can switch just the drawing,
  // keeping the orbit, picked surfaces, MIDI session and running solvers.
  async function switchView(){
    if(busy)await presented;
    if(destroyed||lost||busy||moving)return false;
    if(!other){
      if(!("renderAsync" in renderer))return false;
      const fresh=canvas.cloneNode(false) as HTMLCanvasElement;
      other={renderer:webgl(fresh),canvas:fresh};
    }
    const next=other;
    other={renderer,canvas};
    resize.unobserve(canvas);canvas.replaceWith(next.canvas);
    canvas=next.canvas;renderer=next.renderer;delete canvas.dataset.ready;
    configure();resize.observe(canvas);draw();return true;
  }

  const caster=new T.Raycaster(),mouse=new T.Vector2();
  /** The struck surface under a point of the canvas, and where on it, in units of its radius. */
  function pick(x:number,y:number){
    const b=canvas.getBoundingClientRect();
    mouse.set((x-b.left)/b.width*2-1,1-(y-b.top)/b.height*2);caster.setFromCamera(mouse,camera);
    const hit=caster.intersectObjects(Object.entries(set.faces).filter(([k])=>k!=="tom-14"||set.drums["tom-14"].g.visible).map(([,f])=>f.mesh),false)[0];
    if(!hit)return null;
    const piece=hit.object.userData.piece as Piece,p=hit.object.worldToLocal(hit.point.clone());
    return{piece,x:p.x/set.faces[piece].radius,y:-p.z/set.faces[piece].radius};
  }
  function project(p:T.Vector3){const t=p.clone().project(camera);return{x:(t.x+1)*w/2,y:(1-t.y)*h/2,z:t.z};}
  draw();
  return{get canvas(){return canvas;},draw,reset,zoom,pick,project,switchView,
    get studio(){return "renderAsync" in renderer;},
    get canSwitch(){return !!other||this.studio;},
    frame(next:Partial<Look>,playing:boolean,fn?:Draw){
      live=playing;if(fn)apply=fn;
      if(next.framing&&next.framing!==look.framing){
        from=still.matches?null:{...current()};to=shots[next.framing];turned=performance.now();
        azimuth=elevation=0;scale=1;pan.setScalar(0);delete canvas.dataset.ready;
      }
      look={...look,...next};draw();
    },
    dispose(){destroyed=true;events.abort();resize.disconnect();release(world);release(surroundings);key.shadow.dispose();env.dispose();golden?.dispose();renderer.dispose();other?.renderer.dispose();}};
}
