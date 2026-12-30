import * as T from "three";
import { film, recitalRenderer } from "../recitalRenderer";
import { byTouch, pinch } from "../handling";
import { instrument, MOVING_SLICES } from "./instrument";
import { performer } from "./toscaGrip";
import { closedCrest, indexBanks, indexRoll, primaryHoles, radii, registerTouch, ringFace,
  sideFace, wireOffset, wireRadius } from "./toscaHand";
import { lungPose, reedBack } from "./airwayAnatomy";
import { diaphragmEdge } from "../windAnatomy";
import { oral as bite } from "./toscaLive.worklet.js";
import { polish, engraving, turnedMetal } from "./toscaOptics";
import { fields } from "./toscaFields";
import { vectors } from "./toscaVectors";
import { theatre } from "./toscaHouse";
import { FLOW, KEYS, LIP, START, MOUTH, WIDTH, gapAt, type Geometry } from "./engine";

export type Surface =
  | {kind:"wave";map:Float32Array;part:string}
  | {kind:"history";rows:Float32Array[];first:number;count:number;sample:number;origin:number};

type Cinematic = {
  backend:{device:GPUDevice};
  waitForGPU():Promise<void>;
  info:{f3d:{idle?:{reason:string;converged:boolean;samples:number};
    visualPreset?:{name:string;agxLook:string;internalReversedZ:boolean;gi?:{state:string};
      specularAA?:string;continuousLaw?:{mode:string}};
    sessionDiagnostics?:{renderer?:{visualPasses:number;renderScale:number;dofActive:boolean;
      bentNormalActive:boolean;mrtFallbackReason:string|null;visualPipelineKind:string}}}};

  init():Promise<void>;
  renderAsync(scene:T.Scene,camera:T.Camera):Promise<void>;
  setDrawingBufferSize(w:number,h:number,dpr:number):void;
  onDeviceLost:(info:{message:string})=>void;
  shadowMap?:{enabled:boolean;type:number};
  dispose():void;
};
type F3D = { createWebGPURendererClass(three:typeof import("three/webgpu"), options:object):
  new (options:T.WebGLRendererParameters)=>Cinematic };
const [renderer] = Object.values(import.meta.glob<F3D>("../../../../../franken_threed/tools/ingest/three_renderer.mjs"));

// Linear radiance from long softboxes. The silverwork sees different
// reflections as it rotates under the stationary banks of lights.
function lights() {
  const w=1024,h=512,pixels=new Uint16Array(w*h*4);
  // Every latitude shares these azimuth terms. Keep full precision until RGBA packing.
  const azimuth=new Float64Array(w), balconyOffset=new Float64Array(w);
  const pillar=new Float64Array(w), lamp=new Float64Array(w), cobaltGain=new Float64Array(w);
  for(let i=0;i<w;i++){
    const a=2*Math.PI*((i+.5)/w-.5), c=Math.cos(32*a);
    azimuth[i]=a;
    balconyOffset[i]=.13*Math.cos(a*2);
    pillar[i]=Math.pow(Math.max(0,c),10);
    lamp[i]=Math.pow(Math.max(0,-c),7);
    cobaltGain[i]=Math.max(0,Math.sin(a*2));
  }
  for(let j=0;j<h;j++) for(let i=0;i<w;i++) {
    const a=azimuth[i]!, b=Math.PI*((j+.5)/h-.5);
    const strip=(x:number,y:number,l:number,r:number)=>Math.abs(x-a)<l && Math.abs(y-b)<r ? 1:0;
    const amber=3*strip(-1.6,.74,1.24,.064)+6*strip(.2,-.42,.046,.7)+9*strip(2.92,.1,.031,.84);
    const blue=4*strip(1.7,.24,1.04,.085)+8*strip(-.14,.32,.055,.52)+3*strip(-2.22,-.69,.72,.1);
    const top=1.55*strip(0,1.19,3.15,.082);
    const balcony=b+balconyOffset[i]!;
    const floor=balcony*5.3, rail=Math.abs(floor-Math.round(floor));
    const row=Math.abs(balcony)<.52;
    const lamps=row?lamp[i]!*Math.exp(-900*(rail-.35)**2):0;
    const boxes=row?.05+pillar[i]!*.15+(rail<.032?1.13:0)+lamps*13:0;
    const silk=.12+.16*Math.sin(6*a+b*2)**2;
    const rim=strip(1.07,.34,.018,.55)*7+strip(-1.92,.64,.92,.013)*10;
    const cobalt=silk*cobaltGain[i]!+.43*rim;
    const k=4*(j*w+i);
    pixels[k]=T.DataUtils.toHalfFloat(.009+amber+blue*.38+top+boxes+cobalt*.21);
    pixels[k+1]=T.DataUtils.toHalfFloat(.011+amber*.68+blue*.77+top+boxes*.39+cobalt*.65);
    pixels[k+2]=T.DataUtils.toHalfFloat(.018+amber*.36+blue+top+boxes*.105+cobalt);
    pixels[k+3]=T.DataUtils.toHalfFloat(1);
  }
  const env=new T.DataTexture(pixels,w,h,T.RGBAFormat,T.HalfFloatType);
  env.mapping=T.EquirectangularReflectionMapping;
  env.colorSpace=T.LinearSRGBColorSpace;
  env.needsUpdate=true;
  return env;
}


export async function stage(profile:Geometry,wake:()=>void,inspect:(kind:"keys"|"section"|"tip"|"flow"|"history",i:number)=>void) {
  const viewport=document.getElementById("viewport")!, label=document.getElementById("renderer")!;
  // The nearest possible point is over 0.25 m away even looking end-on
  // in a macro view. Preserve depth precision on conventional WebGL too.
  const scene=new T.Scene(), pivot=new T.Group(), camera=new T.PerspectiveCamera(29,1,.2,6);
  theatre();
  const model=instrument(profile);
  const bright=new Set<T.MeshStandardMaterial>();
  model.group.traverse(mesh=>{
    // Very little of the house light reaches the interior through the
    // small distal opening. Approximate its visible solid angle along
    // the bore, avoiding environment reflections on the inner wall.
    if(mesh instanceof T.Mesh && mesh.material.color?.getHex()===0x171411){
      const position=mesh.geometry.attributes.position;
      const colours=new Float32Array(3*position.count);
      for(let i=0;i<position.count;i++){
        const d=Math.max(0,model.bell-position.getX(i));
        const sky=(1-d/Math.hypot(d,15))*(.58-.35*position.getY(i)/36);
        const l=.0009+sky*.031;
        colours.set([l,l*.78,l*.65],3*i);
      }
      mesh.geometry.setAttribute("color",new T.BufferAttribute(colours,3));
      mesh.material=new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide});
    }
    if(mesh instanceof T.Mesh && mesh.material instanceof T.MeshStandardMaterial){
      mesh.castShadow=mesh.receiveShadow=true;
      if(mesh.material.metalness>.9){
        mesh.material.roughness=Math.max(.195,mesh.material.roughness);
        if(mesh.material.roughness<.23)bright.add(mesh.material);
        mesh.material.color.setHex(mesh.material.roughness>.23?0x8c969f:0xe8e7e3);
      }
    }
  });
  model.jacket.color.setHex(0x1c1110);
  model.jacket.roughness=.38;
  model.jacket.metalness=.035;
  const body=polish(model.jacket,model.postsOnBody,-1000*profile.socket,model.bell);
  model.group.traverse(o=>{
    if(o instanceof T.Mesh && o.material===model.jacket)o.material=body;
  });
  const extra=new T.Group();
  engraving(extra,profile,model.tip,model.bell,model.flare);
  model.group.add(extra);
  // Keep texture and vertex layouts constant across materials.
  // Both the intact jacket and the section have wood textures.
  const finishes=new Map<T.MeshStandardMaterial,[T.Color,number,number]>();
  const timber=new Map<T.MeshStandardMaterial,{grain:T.DataTexture;rough:T.Texture;gold?:T.DataTexture}>();
  const lining:{color:T.Color}[]=[];
  model.group.traverse(o=>{
    if(!(o instanceof T.Mesh))return;
    const m=o.material;
    if(m instanceof T.MeshStandardMaterial)finishes.set(m,[m.color.clone(),m.metalness,m.roughness]);
    if(m instanceof T.MeshStandardMaterial && m.map instanceof T.DataTexture && m.roughnessMap)
      timber.set(m,{grain:m.map,rough:m.roughnessMap});
    if(m instanceof T.MeshBasicMaterial && !model.live.includes(m))lining.push(m);
  });
  let revision=0;
  function material(p:Geometry,gold:boolean){
    revision++;
    container.classList.remove("lit");
    canvas.style.visibility="hidden";
    model.fitBlade(p);
    for(const [m,t] of timber){
      m.map=gold?(t.gold??=turnedMetal(t.grain)):t.grain;
      m.roughnessMap=gold?m.map:t.rough;
    }
    body.normalScale.setScalar(gold?0:1);
    body.clearcoat=gold?0:.32;
    body.envMapIntensity=gold?1:.54;
    for(const [m,[color,metalness,roughness]] of finishes){
      const polished=metalness>.75;
      if(gold){
        m.color.setHex(m===body?0xffdf83:polished?0xffdb89:0xebb04a);
        m.metalness=.96;
        m.roughness=m===body?.225:polished?.145:Math.min(.5,.16+roughness*.38);
      }else{
        m.color.copy(color);
        m.metalness=metalness;
        m.roughness=roughness;
      }
    }
    for(const m of lining)m.color.setHex(gold?0xffb846:0xffffff);
    leaf.color.setHex(gold?0xffebbf:0xe6b255);
    dirty=true;wake();
  }
  // Follow the curved barrel with short facets. A flat fan spanning a
  // whole ray cuts into the wood, making the star blink as it turns.
  const inlay=new T.Group(), leaf=new T.MeshStandardMaterial({
    color:0xe6b255,metalness:.86,roughness:.25,side:T.DoubleSide
  });
  const barrelSkin=(u:number,v:number)=>{
    const x=15+u,a=.62+v/17.5;
    const r=17.60-Math.abs(u)*.4/12;
    return new T.Vector3(x,r*Math.sin(a),r*Math.cos(a));
  };
  const vertices:number[]=[],faces:number[]=[];
  const point=(i:number,r:number)=>barrelSkin(r*Math.cos(i*Math.PI/8),r*Math.sin(i*Math.PI/8));
  const radius=(i:number)=>i%2?1.46:i%4?3.5:5.7;
  for(let i=0;i<16;i++){
    const a=i*Math.PI/8,b=(i+1)*Math.PI/8;
    const start=vertices.length/3;
    for(let j=0;j<=8;j++)for(let k=0;k<=j;k++){
      const l=radius(i)*(j-k)/8,r=radius(i+1)*k/8;
      const v=start+j*(j+1)/2+k;
      vertices.push(...barrelSkin(l*Math.cos(a)+r*Math.cos(b),l*Math.sin(a)+r*Math.sin(b)).toArray());
      if(j>k)faces.push(v-j,v,v+1);
      if(k>0&&k<j)faces.push(v-j-1,v,v-j);
    }
  }
  const star=new T.BufferGeometry();
  star.setAttribute("position",new T.Float32BufferAttribute(vertices,3));
  star.setIndex(faces);star.computeVertexNormals();
  inlay.add(new T.Mesh(star,leaf));
  for(const r of [6.5,7.1]){
    const path=new T.CatmullRomCurve3(Array.from({length:48},(_,j)=>point(j/3,r)),true);
    inlay.add(new T.Mesh(new T.TubeGeometry(path,120,.14,10,true),leaf));
  }
  model.group.add(inlay);
  camera.layers.enable(1);
  // Visual presets evaluate atmospheric depth in metres. Keep the
  // survey meshes in mm and scale once at their common parent.
  pivot.scale.setScalar(.001);
  pivot.add(model.group);
  const field=fields(pivot,profile.length);
  let surface:Surface|undefined;
  let pendingPin:string|undefined;
  const isSurface=()=>view==="wave"||view==="history";
  // FrankenThreeD's softbox stays on the fixed cinematic path. A Three
  // panorama selects native node materials, bypassing the cascades and
  // deferred indirect lighting. Use the hand-lit panorama on WebGL.
  scene.add(pivot,new T.HemisphereLight(0xd3e6ff,0x854431,.13));
  let keyLight!:T.DirectionalLight;
  for(const [x,y,z,c,p] of [[-2,4.6,2.65,0xffead6,3.7],[1,3,-3,0xffb66d,2.8],
    [1,-1,2,0x97c5ff,.54],[-3,-1,-3,0x9dcaff,2.3],[.35,-3.5,-1.3,0x80bbff,1.1]] as const){
    const light=new T.DirectionalLight(c,p);
    light.position.set(x,y,z).multiplyScalar(.17);scene.add(light);
    if(x===-2){
      keyLight=light;
      light.castShadow=true;
      light.shadow.mapSize.set(2048,2048);
      Object.assign(light.shadow.camera,{left:-.4,right:.4,top:.4,bottom:-.4,near:.001,far:1.7});
      light.shadow.camera.updateProjectionMatrix();
      light.shadow.bias=-.00008;light.shadow.normalBias=.00024;light.shadow.radius=4;
    }
  }
  const canvas=document.createElement("canvas");
  canvas.setAttribute("aria-label","Clarinet in three dimensions");
  viewport.replaceChildren(canvas);
  let target:Cinematic|T.WebGLRenderer;
  let present:ReturnType<typeof film>|undefined, density=0, rasterWidth=0;
  const container=document.querySelector<HTMLElement>(".stage")!;
  let view="body", yaw=0, roll=0, zoom=1, pan=0, rise=0, w=0,h=0, dirty=true;
  const clamp=T.MathUtils.clamp;
  let focusKey=23, station=50, detail="full", overlays=true;
  let slant=0,source=true,arrows=true;
  const handSide=()=>view!=="body"?0:detail==="left"?1:detail==="right"?-1:0;
  const oral=()=>view==="body" && detail==="mouth";
  const chest=()=>view==="body" && detail==="chest";
  let handMode=0,player:ReturnType<typeof performer>|undefined;
  const reset=()=>{
    yaw=view==="body"?(detail==="bell"?-.91:detail==="head"?-.24:-.53):view==="keys"?-.32:0;
    roll=view==="body"?.63:view==="keys"?profile.holes[focusKey]!.azimuth-.78:0;
    if(handMode && view==="body" && detail==="full"){roll=-.23;yaw=-.45;}
    // Look into the contact from the opposite side of each palm. A
    // face-on view of the right wrist crops the index and side keys.
    if(handSide()){yaw=handSide()>0?-.24:.32;roll=-1.08*handSide();}
    if(oral()){yaw=-.09;roll=-.08;}
    if(chest()){yaw=-1.24;roll=0;}
    if(handMode && view==="keys" && [4,5,7].includes(focusKey))roll=.68;
    if(handMode && view==="keys" && focusKey===17){yaw=.22;roll=4.56;}
    if(isSurface()){yaw=view==="wave"?slant:-.21;roll=view==="wave"?-.89:-.38;}
    if(view==="flow"){yaw=-.33;roll=1.12;}
    if(view==="tip"){yaw=-.19;roll=-.34;}
    pan=rise=0; zoom=1;dirty=true;wake();
  };
  reset();
  const guides:Record<string,string>={
    body:byTouch()?"Drag to turn · tap a key · pinch to zoom":"Drag to turn · tap a key · scroll to zoom",
    keys:"Pad travel follows the solved key lifts",
    wave:"Drag to orbit · tap to measure",
    history:"Drag to turn · tap to freeze",
    flow:"Area ∝ volume flow · amber out · cyan in",
    tip:"Reed travel ×6 · tap for the last contact",
    section:"Bore colour ±1.8 kPa · tap to measure",
  };
  function select(next:string,index:number,tap:number,position:string,labels:boolean,angle:number,showSource:boolean,showArrows:boolean,mode:number){
    const enter=!!mode!==!!handMode;
    if(enter)density=0;
    handMode=mode;
    const changed=view!==next || focusKey!==index || detail!==position || enter;
    if(changed){
      revision++;
      surface=undefined;pendingPin=undefined;
      canvas.style.visibility="hidden";
      container.classList.remove("lit");
    }
    if(angle!==slant && next==="wave")yaw=angle;
    slant=angle;source=showSource;arrows=showArrows;
    view=next; focusKey=index; station=tap;detail=position;overlays=labels;
    document.getElementById("guide")!.textContent=guides[view]??"";
    if(oral())document.getElementById("guide")!.textContent="Estimated section · reed motion at actual scale";
    else if(chest())document.getElementById("guide")!.textContent="Air above residual volume · estimated anatomy";
    else if(handMode===2 && (view==="body"||view==="keys"))
      document.getElementById("guide")!.textContent="Flexor in red · extensor in teal · fat pad in gold";
    container.dataset.lens=view;
    if(!isSurface())viewport.removeAttribute("aria-description");
    if(changed)reset();
    dirty=true;wake();
  }
  viewport.onkeydown=e=>{
    // The browser's own zoom and history keys.
    if(e.ctrlKey||e.metaKey||e.altKey)return;
    const dx=Number(e.key==="ArrowRight")-Number(e.key==="ArrowLeft");
    const dy=Number(e.key==="ArrowDown")-Number(e.key==="ArrowUp");
    if(e.key==="Home")reset();
    else if(e.key==="+"||e.key==="=")zoom=Math.min(6,zoom*1.2);
    else if(e.key==="-")zoom=Math.max(.75,zoom/1.2);
    else if(dx||dy){
      if(e.shiftKey){pan+=dx*.04/zoom;rise+=dy*.04/zoom;}
      else{yaw=clamp(yaw+dx*.13,-1.45,1.45);roll+=dy*.18;}
    }else return;
    e.preventDefault();dirty=true;wake();
  };
  document.getElementById("reset")!.onclick=reset;
  for(const id of ["in","out"]) document.getElementById(id)!.onclick=()=>{
    zoom=clamp(zoom*(id==="in"?1.3:1/1.3),.75,6);dirty=true;wake();
  };
  viewport.oncontextmenu=e=>e.preventDefault();
  viewport.addEventListener("wheel",e=>{
    e.preventDefault();
    zoom=clamp(zoom*Math.exp(-clamp(e.deltaY,-140,140)*.002),.75,6);
    dirty=true;wake();
  },{passive:false});
  let pressed=[0,0];
  const pinching=pinch(viewport,(scale,dx,dy)=>{
    zoom=clamp(zoom*scale,.75,6);
    pan=clamp(pan-dx/w/zoom,-4,4);
    rise=clamp(rise+dy/w/zoom,-2,2);
    // Neither finger is a tap, and the one that stays turns nothing.
    pressed=[-99,-99];viewport.onpointermove=null;
    dirty=true;wake();
  });
  viewport.onpointerup=e=>{
    if(e.button!==0 || Math.hypot(e.clientX-pressed[0]!,e.clientY-pressed[1]!)>5)return;
    const r=viewport.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;
    if(isSurface()){
      if(!surface)return;
      const k=field.hit(x/w,y/h,camera);
      if(k>=0 && view==="history")inspect("history",k);
      if(k>=0){dirty=true;wake();}
      return;
    }
    if(view==="tip"){inspect("tip",0);return;}
    const tap=view==="section";
    let best=tap?Math.max(46,h*.2):e.pointerType==="touch"?36:25, j=-1;
    for(let i=0;i<(tap?153:24);i++){
      if(tap)v.set(1000*(profile.length*i/152-profile.barrel),0,0);
      else v.copy(points[i]!);
      v.applyMatrix4(model.group.matrixWorld).project(camera);
      const d=Math.hypot(x-(1+v.x)*w/2,y-(1-v.y)*h/2);
      if(v.z<1 && d<best){best=d;j=i;}
    }
    if(j>=0)inspect(tap?"section":view==="flow"?"flow":"keys",j);
  };
  viewport.onpointerdown=e=>{
    pressed=[e.clientX,e.clientY];
    viewport.setPointerCapture(e.pointerId);
    if(pinching()){pressed=[-99,-99];viewport.onpointermove=null;return;}
    const {clientX:x,clientY:y}=e, origin=[yaw,roll,pan,rise] as const;
    viewport.onpointermove=m=>{
      const dx=m.clientX-x,dy=m.clientY-y;
      if(e.shiftKey || e.button===2 || (e.pointerType==="touch" && (zoom>1.01||view==="keys"))) {
        pan=clamp(origin[2]-dx/w/zoom,-4,4);
        rise=clamp(origin[3]+dy/w/zoom,-2,2);
      } else {
        yaw=clamp(origin[0]+dx*.006,-1.28,1.28);
        roll=origin[1]+dy*.012;
      }
      dirty=true;wake();
    };
  };
  viewport.onlostpointercapture=()=>{ viewport.onpointermove=null; };
  new ResizeObserver(()=>{ dirty=true;wake(); }).observe(viewport);
  const gpu=(navigator as Navigator & {gpu?:{requestAdapter():Promise<unknown>}}).gpu;
  const studio="FrankenThreeD · WebGPU",fast="WebGL 2 · Fast";
  const choice=recitalRenderer(canvas,label,!!(gpu&&renderer),studio);
  const shadow=keyLight.shadow,studioShadow=shadow.clone();
  let web:T.WebGLRenderer|undefined,native:Cinematic|undefined;
  let panorama:ReturnType<typeof lights>|undefined,resolve:ReturnType<typeof film>|undefined;
  let submitting:Promise<void>|undefined;
  function activate(next:T.WebGLRenderer|Cinematic) {
    const cinematic=next!==web;
    target=next;
    present=cinematic?resolve:undefined;
    keyLight.shadow=cinematic?studioShadow:shadow;
    camera.coordinateSystem=keyLight.shadow.camera.coordinateSystem=
      cinematic?T.WebGPUCoordinateSystem:T.WebGLCoordinateSystem;
    keyLight.shadow.camera.updateProjectionMatrix();
    scene.environment=cinematic?null:(panorama??=lights());
    scene.environmentIntensity=cinematic?1:.44;
    scene.environmentRotation.y=cinematic?0:.62;
    revision++;density=0;dirty=true;wake();
  }
  function fallback(reason:unknown) {
    console.warn("Clarinet WebGPU unavailable",reason);
    choice.unavailable();
    const failed=native;
    native=undefined;resolve=undefined;
    label.dataset.fallback="true";
    if(web)activate(web);
    else label.textContent="3D unavailable · audio and probes only";
    failed?.dispose();
  }
  async function install() {
    if(!gpu || !renderer)throw Error("No WebGPU");
    const [adapter,factory,three]=await Promise.all([gpu.requestAdapter(),renderer(),import("three/webgpu")]);
    if(!adapter)throw Error("No WebGPU adapter");
    const GPU=factory.createWebGPURendererClass(three,{
      firstAdapter:{gpu,adapter},visualPreset:"cinematic",visualStaging:"none",
      dof:{focusDistance:1.2,fStop:14,focalLengthMm:40,maxCocPx:2},
      renderScale:1,
      agxLook:"punchy",autoIbl:"studio-softbox",maxDraws:512,idleRefine:true,idleMaxSamples:16,
    });
    const source=document.createElement("canvas");
    const device=native=new GPU({canvas:source,antialias:true,alpha:true});
    (device as Cinematic & {toneMappingExposure:number}).toneMappingExposure=.57;
    await device.init();
    resolve=film(device.backend.device,source,choice.film);
    if(device.shadowMap){device.shadowMap.enabled=true;device.shadowMap.type=T.PCFShadowMap;}
    device.onDeviceLost=e=>{if(native===device)fallback(e);};
    return device;
  }
  try {
    web=new T.WebGLRenderer({canvas,antialias:true,alpha:true});
    // Keep the pressure sheet dark enough to read the jet and contact
    // traces over it. The silverwork still has room for specular highlights.
    web.toneMapping=T.ACESFilmicToneMapping;
    web.toneMappingExposure=.72;
    web.shadowMap.enabled=true;web.shadowMap.type=T.PCFShadowMap;
    canvas.addEventListener("webglcontextlost",e=>{
      e.preventDefault();
      if(target===web)label.textContent="Waiting for graphics…";
    });
    canvas.addEventListener("webglcontextrestored",()=>{dirty=true;wake();});
  } catch(e) { if(!gpu||!renderer)throw e; }
  if(web){
    activate(web);
    choice.bind(async cinematic=>{
      try {
        if(!cinematic)await submitting;
        activate(cinematic?native??await install():web!);
      } catch(e) { fallback(e); }
    });
  }else{
    try{activate(await install());}catch(e){fallback(e);throw e;}
  }
  const map=document.getElementById("map") as HTMLCanvasElement, g=map.getContext("2d")!;
  const points=[...model.centers,new T.Vector3(model.bell,0,0)];
  const drawVectors=vectors(model.group,profile,model.tip,points);
  const v=new T.Vector3();
  const trail:T.Vector3[]=[];
  function sweep(frames:Float32Array[],end:number,count:number){
    if(!overlays || view!=="tip"){trail.length=0;return;}
    const n=Math.min(count,15);
    for(let j=0;j<n;j++){
      const sample=frames[end-j]!;
      for(let i=0;i<=34;i++){
        const y=-8.3+profile.blade[2*i]!.lay*1000-6000*gapAt(sample,profile,i*2);
        (trail[j*35+i]??=new T.Vector3()).set(model.tip+i,y,0);
      }
    }
    trail.length=35*n;
  }
  function mark(row:Float32Array){
    if(!overlays)return;
    model.group.updateWorldMatrix(true,false);
    camera.updateMatrixWorld();
    // Project the solver mesh in the same camera as the silverwork.
    // Offset the pressure plot from the centre line in screen space.
    function trace(offset:number,scale:number){
      const project=(i:number)=>v.set((profile.length*i/152-profile.barrel)*1000,0,0)
        .applyMatrix4(model.group.matrixWorld).project(camera);
      const left=project(0).x*w,top=project(0).y*h;
      project(152);
      const angle=Math.atan2(top-v.y*h,v.x*w-left),c=Math.cos(angle),s=Math.sin(angle);
      const screen=(i:number)=>{
        project(i);return [(1+v.x)*w/2-s*offset,(1-v.y)*h/2+c*offset] as const;
      };
      g.save();g.lineJoin="round";
      const [x0,y0]=screen(0);
      g.beginPath();g.moveTo(x0,y0);g.lineTo(...screen(152));g.strokeStyle="#f8e3c553";g.stroke();
      // One continuous fill. Per-station translucent strokes used to
      // overlap in perspective, printing bars across the waveform.
      const fill=g.createLinearGradient(x0-s*60,y0+c*60,x0+s*60,y0-c*60);
      fill.addColorStop(0,"#6af5ff99");fill.addColorStop(.5,"#6af5ff38");
      fill.addColorStop(.5,"#ffbe6a38");fill.addColorStop(1,"#ffbe6a99");
      g.beginPath();
      for(let i=0;i<=152;i++){
        const [x,y]=screen(i),d=row[START+i]!*scale;
        g.lineTo(x+s*d,y-c*d);
      }
      g.lineWidth=1.7;g.strokeStyle="#fff3d8";g.stroke();
      g.lineTo(...screen(152));g.lineTo(x0,y0);g.fillStyle=fill;g.fill();
      g.restore();
    }
    function tag(p:T.Vector3,text:string,below:boolean,colour="#ffdc9e",side:-1|0|1=0){
      v.copy(p).applyMatrix4(model.group.matrixWorld).project(camera);
      if(Math.abs(v.x)>.98 || Math.abs(v.y)>.97 || v.z>1)return;
      const x=(1+v.x)*w/2,y=(1-v.y)*h/2;
      g.font="11px Jet, monospace";
      const width=g.measureText(text).width+20;
      // Two closely spaced contacts can project to the same pixel.
      // Split their captions across the lower margin even when rotated.
      const anchor=side?w/2+side*Math.min(.23*w,172):x+(x<w/2?34:-34);
      const X=clamp(anchor,width/2+10,w-width/2-10);
      const Y=below?h-71:Math.min(96,h*.24);
      g.strokeStyle=colour;g.fillStyle=colour;g.lineWidth=1;
      g.beginPath();g.arc(x,y,8,0,Math.PI*2);g.stroke();
      g.beginPath();g.arc(x,y,3,0,Math.PI*2);g.fill();
      g.beginPath();g.moveTo(x,y);g.lineTo(x,(y+Y)/2);g.lineTo(X,Y);g.stroke();
      g.fillStyle="#100f16ee";g.beginPath();g.roundRect(X-width/2,Y-14,width,28,6);g.fill();g.stroke();
      g.fillStyle=colour;g.textAlign="center";g.fillText(text,X,Y+4);
    }
    if(view==="keys"){
      const lift=profile.holes[focusKey]!.rise*row[KEYS+focusKey]!*1e3;
      const point=points[focusKey]!;
      const digit=handMode && row.length>WIDTH?primaryHoles.indexOf(focusKey+1):-1;
      if(digit===0){
        const out=new T.Vector3(0,point.y,point.z).normalize();
        const key=registerTouch(1000*profile.barrelSpan-28.9,row[KEYS+23]!);
        const face=ringFace(model.touches.get(18)!);
        tag(face.center.addScaledVector(face.axis,wireRadius),
          "Hole 18 · "+lift.toFixed(2)+" mm · "+row[WIDTH+1]!.toFixed(2)+" N",true);
        tag(key.addScaledVector(out,2.2),"Register key · "+row[WIDTH+9*12+1]!.toFixed(2)+" N",false,"#98eee3");
      }else if(digit>0){
        // One bridge can hold a ring down while this finger is lifted.
        // Keep the ring's physical travel separate from the free gap.
        const touch=model.touches.get(focusKey+1);
        const gap=1000*row[WIDTH+145+10*digit]!,force=row[WIDTH+12*digit+1]!;
        const name=["Index","Middle","Ring finger"][(digit-1)%3]!;
        const n=new T.Vector3(0,point.y,point.z).normalize();
        const pad=point.clone().addScaledVector(n,(touch?closedCrest:0)+gap);
        const bank=indexBanks.find(b=>b.digit===digit);
        if(bank)pad.x+=indexRoll(bank,row.subarray(WIDTH),row.subarray(KEYS)).shift;
        tag(pad,name+" · "+(force>=.005?force.toFixed(2)+" N":gap.toFixed(2)+" mm above seat"),false,"#98eee3");
        if(touch){
          const face=ringFace(touch);
          const rise=face.center.clone().sub(point).dot(n)-(closedCrest-wireRadius);
          const crest=face.center.addScaledVector(face.axis,wireRadius);
          crest.x+=1000*profile.holes[focusKey]!.radius+wireOffset;
          tag(crest,"Ring "+(focusKey+1)+" · "+Math.max(0,rise).toFixed(2)+" mm lift",true);
        }else tag(point,"Bare hole 11",true);
      }else tag(point,(focusKey===23?"Register":"Hole "+(focusKey+1))+" · "+lift.toFixed(2)+" mm",true);
    }else if(view==="tip"){
      // A short stack of previous centre lines from this sweep only.
      // Never join the end of one capture to the beginning of another.
      g.save();g.strokeStyle="#60ffea";
      for(let j=trail.length-35;j>=0;j-=35){
        g.lineWidth=j===0?1.8:1;
        g.globalAlpha=j===0?.94:.3*(1-j/(15*35));
        g.beginPath();
        for(let i=0;i<=34;i++){
          v.copy(trail[i+j]!).applyMatrix4(model.group.matrixWorld).project(camera);
          g.lineTo((1+v.x)*w/2,(1-v.y)*h/2);
        }
        g.stroke();
      }
      g.restore();
      const y=-8.3+profile.blade[0]!.lay*1000-6000*Math.max(0,row[2]!);
      tag(new T.Vector3(model.tip,y,0),Math.round(row[2]!*1e6)+" µm gap",true,"#ffd68a");
      tag(new T.Vector3(model.tip+19,-4,0),Math.round(row[MOUTH]!-row[1]!)+" Pa drop",false,"#8cded6");
      if(handMode && w>540)tag(new T.Vector3(model.tip+14,-14,4),"Lip · "+row[LIP]!.toFixed(2)+" N",true,"#ffb5a4");
    }else if(view==="section"){
      const x=1000*(profile.length*station/152-profile.barrel);
      tag(new T.Vector3(x,0,0),Math.round(row[START+station]!)+" Pa",true);
    }else if(view==="body" && detail==="full"){
      if(!handMode && w>560 && row[0]!>0 && zoom<=1.4){
        trace(-h*.137,h/26000);
        g.save();
        const fade=g.createRadialGradient(28,49,64,28,49,145);
        fade.addColorStop(0,"black");fade.addColorStop(1,"#0000");
        g.globalCompositeOperation="destination-out";g.fillStyle=fade;g.fillRect(0,0,175,196);
        g.restore();
      }
      const vent=profile.holes[23]!;
      tag(points[23]!,"Vent · "+(row[KEYS+23]!*vent.rise*1000).toFixed(2)+" mm",true,"#8ce6da");
      if(w>540)tag(points[24]!,"Bell · "+Math.round(row[11]!*1e6)+" mL/s",false);
    }else if(oral()){
      const gap=1000*row[bite]!,force=1000*row[WIDTH+274]!;
      const x=500*(profile.lipStart+profile.lipEnd);
      tag(new T.Vector3(model.tip,reedBack(row,profile,0)-gap,0),
        "Tongue · "+(force>0?Math.round(force)+" mN":gap.toFixed(2)+" mm clear"),true,"#ffbd9e",w>540?-1:0);
      tag(new T.Vector3(model.tip+x,reedBack(row,profile,x),0),
        "Lower lip · "+row[bite+3]!.toFixed(2)+" N",false,"#8ce6da");
      if(w>540)tag(new T.Vector3(model.tip+9,-19,0),
        "Incisor · "+Math.round(row[bite+7]!*1000)+" mN",true,"#f6e3bc",1);
    }else if(chest()){
      const {left,right,descent}=lungPose(row);
      tag(new T.Vector3(model.tip-62,-240,57),"R · "+(right/1000).toFixed(2)+" L",false,"#8ce6da");
      tag(new T.Vector3(model.tip-62,-218,-57),"L · "+(left/1000).toFixed(2)+" L",true,"#8ce6da",w>530?1:0);
      const edge=diaphragmEdge(model.group);
      if(w>530&&edge)tag(edge.clone().add(new T.Vector3(model.tip-69,-108,0)),
        "Diaphragm · "+descent.toFixed(1)+" mm",true,"#ffdc9e",-1);
    }else if(view==="body" && detail!=="full"){
      if(detail==="bell")tag(points[24]!,"Bell · "+Math.round(row[11]!*1e6)+" mL/s",false);
      else if(handSide()){
        const bank=indexBanks[handSide()>0?0:1],ring=points[bank.hole-1]!;
        const k=WIDTH+12*bank.digit,j=WIDTH+12*bank.roll;
        const contact=row[k+1]!,side=row[j+1]!;
        // A rolling index can load both surfaces at once. Display the
        // two reactions at their own contacts, never as one resultant.
        if(side<.005 || contact>=.005)
          tag(ring,"Index · "+contact.toFixed(2)+" N",handSide()<0);
        if(side>=.005){
          const id=row[j+8]!,n=new T.Vector3(0,ring.y,ring.z).normalize();
          const gap=row[WIDTH+145+bank.digit*10]!;
          const flank=ring.clone().addScaledVector(n,closedCrest+radii[0]+1000*(gap-row[k+6]!-row[k+7]!));
          flank.x+=(id===bank.minus?-1:1)*sideFace(row[KEYS+id-1]!);
          tag(flank,(bank.roll===10?"Throat key":"Side key")+" · "+side.toFixed(2)+" N",handSide()>0,"#98eee3");
        }
      }else tag(new T.Vector3(model.tip+47,11,0),"Ligature",true);
    }
  }
  function flows(row:Float32Array) {
    g.clearRect(0,0,w,h);
    if(isSurface()){
      camera.updateMatrixWorld();
      const reading=field.label(g,camera,w,h,overlays);
      if(reading)viewport.setAttribute("aria-description",reading);
      return;
    }
    if(view!=="flow"){mark(row);return;}
    model.group.updateWorldMatrix(true,false);
    camera.updateMatrixWorld();
    let largest=0, outlet=0, left=0, top=0;
    for(const [j,p] of points.entries()) {
      const u=row[j===24?11:FLOW+j]!*1e6;
      v.copy(p).applyMatrix4(model.group.matrixWorld).project(camera);
      const x=(1+v.x)*w/2,y=(1-v.y)*h/2;
      if(Math.abs(u)>Math.abs(largest)){largest=u;outlet=j;left=x;top=y;}
      const r=Math.sqrt(Math.abs(u))*Math.min(1.45,w/510);
      g.fillStyle=u>=0?"#ffd08088":"#54e5f49c";
      g.strokeStyle=u>=0?"#ffdb9d":"#88fffc";
      g.beginPath();g.arc(x,y,r,0,Math.PI*2);g.fill();if(r>.5)g.stroke();
    }
    if(!overlays)return;
    v.copy(points[focusKey]!).applyMatrix4(model.group.matrixWorld).project(camera);
    g.beginPath();g.arc((1+v.x)*w/2,(1-v.y)*h/2,11,0,Math.PI*2);
    g.strokeStyle="#fffde3";g.lineWidth=1.5;g.stroke();
    if(Math.abs(largest)<.5)return;
    const x=clamp(left,82,w-82),y=top>h/2?Math.max(96,top-83):Math.min(h-100,top+83);
    g.strokeStyle="#faf8ec";g.beginPath();g.moveTo(left,top);g.lineTo(x,y);g.stroke();
    g.fillStyle="#081119ee";g.fillRect(x-80,y-14,160,28);
    g.fillStyle=largest>=0?"#ffdb9d":"#88fffc";g.font="12px Jet";g.textAlign="center";
    g.fillText((outlet===24?"Bell":"Hole "+(outlet+1))+"  "+(largest>0?"+":"")+largest.toFixed(0)+" mL/s",x,y+4);
  }
  let retry=false,busy=false,last:Float32Array|undefined,rendered:Float32Array|undefined;
  let pixels=0,pose:{yaw:number;roll:number;span:number;pan:number;rise:number;generation:number}|undefined;
  const frustum=new T.Frustum(),projection=new T.Matrix4();
  function motion(row:Float32Array){
    if(oral()||chest())return true;
    if(isSurface() || view==="flow" || !rendered || view==="tip" || view==="section")return true;
    if(row===rendered)return false;
    if(handMode && row.length>WIDTH && (view==="body" || view==="keys")){
      // The lip and fingers settle while the bore is still oscillating.
      // Compare to the last submitted pose, so small motions accumulate.
      if(rendered.length!==row.length)return true;
      for(let k=WIDTH;k<WIDTH+144;k+=12)
        if(Math.abs(row[k]!-rendered[k]!) * 1000*pixels>.25 ||
          row[k+8]!==rendered[k+8] || row[k+10]!==rendered[k+10])return true;
    }
    for(let j=0;j<24;j++)if(row[KEYS+j]!==rendered[KEYS+j])return true;
    // Panning or looking down the bore can bring the reed into a close-up.
    if(view==="keys" || detail==="bell" || handSide()){
      projection.multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse);
      frustum.setFromProjectionMatrix(projection,camera.coordinateSystem,camera.reversedDepth);
      if(!frustum.intersectsObject(model.blade))return false;
    }
    // The tip can be stationary while the rest of the blade flexes. Compare
    // the same clamped gaps as bend(), against the last submitted geometry.
    for(let i=0;i<MOVING_SLICES;i++){
      const delta=gapAt(row,profile,i)-gapAt(rendered,profile,i);
      if(Math.abs(delta)*1000*pixels>=.25)return true;
    }
    return false;
  }
  // The fixed WebGPU pipeline needs further submissions for TAA, indirect
  // light and exposure. A cold GI volume can take hundreds of frames.
  // Cap the tail even when refinement has not converged. Never spin on
  // an idle tab, or let a hidden view keep using the GPU.
  let timer=0,active=false;
  function report(device:Cinematic){
    const {idle,visualPreset:p,sessionDiagnostics}=device.info.f3d;
    const d=sessionDiagnostics?.renderer;
    if(!p||!d)return;
    const raw=[p.name,p.agxLook,d.visualPipelineKind,d.visualPasses+" passes",
      Math.round(100*d.renderScale)+"% scale",p.internalReversedZ?"reversed Z":"",
      p.continuousLaw?.mode,p.specularAA==="kaplanyan-hill"?"specular AA":"",
      d.bentNormalActive?"bent normals":"",
      d.dofActive?"lens blur":"",p.gi?"GI "+p.gi.state:"",idle?.reason].filter(Boolean).join(" · ");
    const title=web?"Switch to "+fast+" · "+raw:raw;
    if(label.title!==title)label.title=title;
  }
  function settle(device:Cinematic,budget=active?3:16,delay=active?70:120){
    window.clearTimeout(timer);
    if(!budget||device.info.f3d.idle?.converged)return;
    const token=revision;
    timer=window.setTimeout(async()=>{
      if(busy||dirty||device!==target||token!==revision||document.hidden||viewport.hidden)return;
      busy=true;
      try{
        await (submitting=device.renderAsync(scene,camera));
        if(device===target && token===revision && !dirty)present?.("refine");
        await device.waitForGPU();
        if(device===target && token===revision){
          report(device);
          settle(device,budget-1,16);
        }
      }catch(e){if(target===device)fallback(e);}
      finally{busy=false;if(retry){retry=false;wake();}}
    },delay);
  }
  const draw=async (row:Float32Array,playing=false,next?:Surface)=>{
    if(!web&&!native)return;
    if(busy){retry=true;return;}
    const stopped=active&&!playing;
    active=playing;
    if(!dirty && !stopped && last===row && (surface===next ||
      (surface?.kind==="history" && next?.kind==="history" && surface.count===next.count)))return;
    if(!dirty && !stopped && !motion(row)){last=row;flows(row);return;}
    if(isSurface() && next?.kind!==view)return;
    window.clearTimeout(timer);
    busy=true;
    const generation=revision;
    try {
      last=row; dirty=false;
      if(w!==viewport.clientWidth || h!==viewport.clientHeight || density!==devicePixelRatio) {
        w=viewport.clientWidth;h=viewport.clientHeight;
        if(!w||!h)return;
        density=devicePixelRatio;
        pose=undefined;
        // Coverage stays the same throughout playback. Bound the complete
        // Cinematic HDR stack by area and by its longest texture dimension.
        const screen=clamp(density,1,4);
        const budget=handMode?850000:!present?2300000:w<610?3200000:5200000;
        const ratio=Math.min(handMode?screen:present?Math.max(3,2.25*screen):Math.max(1.5,screen),
          Math.sqrt(budget/(w*h)),4096/Math.max(w,h));
        const output=Math.min(screen,ratio);
        if(present){
          choice.film.width=Math.round(w*output);choice.film.height=Math.round(h*output);
        }
        target.setDrawingBufferSize(w,h,ratio);
        rasterWidth=w*ratio;
        // Canvas text and leader lines bypass the GPU resolve. Use native
        // device pixels or an exact 2:1 reduction for low-density screens.
        const ink=output<1.5?Math.min(2*output,ratio):output;
        map.width=Math.round(w*ink);map.height=Math.round(h*ink);
        g.setTransform(map.width/w,0,0,map.height/h,0,0);
      }
      const whole=view==="section" || (view==="body" && detail==="full") || view==="flow";
      const tilt=oral()||chest()?0:whole && w<610 ? -Math.atan2(h-160,w-66) : view==="tip"||view==="section"?0:whole?-Math.min(.36,(h-190)/w):-.22;
      const diagonal=w<610 && whole ? Math.hypot(w-66,h-160) : w;
      const extent=view==="wave"?Math.max(2310,1110*w/(h-135)):Math.max(824,441*w/(h-134));
      const span=(oral()?Math.max(174,135*w/h):chest()?Math.max(386,462*w/h):handSide()?Math.max(165,116*w/h):isSurface()?extent:whole?(view==="section"?760:view==="body"?(handMode?704:636):790)*w/diagonal:
        view==="body"?(detail==="bell"?Math.max(167,115*w/h):Math.max(154,66*w/h)):view==="keys"?Math.max(94,56*w/h):Math.max(72,52*w/h))/zoom;
      const focus=whole?(model.tip+model.bell)*.5:view==="body"?(detail==="bell"?model.bell-42:model.tip+63):view==="keys"?points[focusKey]!.x:model.tip+22;
      // Keep detailed views close to the physical lens's plane of focus.
      const distance=isSurface()?(view==="wave"?4550:1500):Math.max(1050,span*1.9);
      const shift=whole?-Math.sin(yaw)*((model.bell-model.tip)*.5)**2/distance:0;
      model.group.position.set(-focus-shift,0,0);
      if(handSide())model.group.position.set(-points[handSide()>0?13:5]!.x,-handSide()*56,-8);
      if(oral())model.group.position.set(34-model.tip,14,0);
      if(chest())model.group.position.set(69-model.tip,277,0);
      if(view==="keys")model.group.position.copy(points[focusKey]!).negate();
      model.group.rotation.x=0;
      model.group.visible=!isSurface();
      pivot.position.set(-pan*span*zoom*.001,-rise*span*zoom*.001,0);
      pivot.rotation.set(roll,yaw,tilt,"ZYX");
      camera.aspect=w/h;
      camera.position.z=distance*.001;
      // Fit the shadow cascades and depth reconstruction to the scene.
      // Include off-centre geometry even when looking down the bore.
      const reach=view==="wave"?1.26:view==="history"?.54:whole?.52:.78;
      camera.near=Math.max(.15,camera.position.z-reach);
      camera.far=camera.position.z+reach;
      camera.zoom=2*distance*Math.tan(29*Math.PI/360)*camera.aspect/span;
      camera.updateProjectionMatrix();
      // Look at the same part as the camera. A whole-bore shadow texel
      // spans most of the reed opening when it is inspected at full scale.
      if(target===web){
        const radius=view==="tip"?.095:view==="keys"?.16:chest()?.24:.4;
        if(shadow.camera.right!==radius){
          Object.assign(shadow.camera,{left:-radius,right:radius,bottom:-radius,top:radius});
          shadow.camera.updateProjectionMatrix();
        }
        // The softened edge reaches four texels out. Hold the round ribs
        // that far clear of their own shadow.
        shadow.normalBias=chest()?.00094:.00024;
      }
      inlay.visible=extra.visible=view!=="section";
      pixels=rasterWidth/span;
      // Broaden reflections on subpixel wires, restoring polish in macro.
      const spread=.085*(1-clamp((w/span-1)/5,0,1));
      for(const m of bright)m.roughness=(m.metalness===.96?.17:.195)+spread;
      if(next){
        pivot.position.y+=view==="history"?.023:.016*span*.001;
        if(next.kind==="wave"){
          if(next!==surface)field.room(next.map,next.part);
          // A pause can race an unfinished WebGPU submission. Search the
          // held frame after copying its pressures, never the outgoing one.
          if(pendingPin){field.listen(pendingPin);pendingPin=undefined;}
          // Survey x and z lie on the plane. Lift the source clear of
          // the pressure relief so that a crest cannot swallow the keys.
          model.group.visible=source;
          model.group.position.set(-model.bell,-175,276);
          model.group.rotation.x=-Math.PI/2;
          if(source)model.apply(row,"body",pixels);
        }else field.history(next.rows,next.first,next.count,next.sample,station,next.origin);
      }else{
        field.show();
        model.apply(row,oral()?"mouth":view,pixels);
        if(row.length>WIDTH){
          player??=performer(model,profile);
          player(row,view,handMode,detail);
        }
      }
      drawVectors(view,row,station,whole?Math.min(1,span*h/w/340):1,arrows);
      surface=next;
      if("renderAsync" in target){
        // A roll moves the rim, a yaw can move the entire length. Only
        // reuse colour for a fraction of a pixel on a rigid instrument.
        const orbit=pose && pose.generation===generation && pose.span===span &&
          pan===pose.pan && rise===pose.rise && !motion(row) &&
          (Math.abs(roll-pose.roll)*40+Math.abs(yaw-pose.yaw)*720)*choice.film.width/span<.54;
        const drawn={yaw,roll,span,pan,rise,generation};
        const device=target;
        await (submitting=device.renderAsync(scene,camera));
        if(device===target && generation===revision){
          present?.(orbit?"orbit":"fresh");
          pose=drawn;
          choice.show(true);
          if(label.textContent!==studio)label.textContent=studio;
          report(device);
          settle(device);
        }
      }else{
        target.render(scene,camera);
        choice.show(false);
        if(label.textContent!==fast)label.textContent=fast;
      }
      if(revision===generation){
        rendered=row;
        flows(row);
        canvas.style.visibility="";
        container.classList.add("lit");
      }
    } catch(e) {
      if("renderAsync" in target) fallback(e); else throw e;
    } finally { busy=false;if(retry){retry=false;wake();} }
  };
  function listen(where:string){pendingPin=where;dirty=true;wake();}
  return {select,draw,material,sweep,listen};
}
