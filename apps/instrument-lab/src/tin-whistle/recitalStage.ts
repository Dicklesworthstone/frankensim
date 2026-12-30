import * as T from "three";
import {recitalChoice} from "../recitalRenderer";
import {pinch} from "../handling.ts";
import {model,type History,type View} from "./model.ts";
import {anatomy,anatomyLabels,type Gesture} from "../windAnatomy.ts";

type Cinema = Pick<T.WebGLRenderer,"setDrawingBufferSize"|"dispose"|"shadowMap"|"toneMapping"|"toneMappingExposure"> & {
  init():Promise<void>; renderAsync(s:T.Scene,c:T.Camera):Promise<void>;
  info:{f3d:{idle?:{samples:number;converged:boolean;reason:string}}};
  onDeviceLost:(info:{message:string})=>void;
};
// Eight positions covering one render pixel. The second half is the
// reflection of the first, so a settled image never shifts the camera.
const subpixels=[[1,-3],[-1,3],[5,1],[-5,-1],[-3,-5],[3,5],[7,-7],[-7,7]] as const;
const stillSamples=subpixels.length;
// CAD, cutaway and probe coordinates are mm. Lighting uses metres.
const metresPerMm=.001;
// Give the silhouette spatial coverage even while the camera moves.
// Bound the attachments for expanded views and phones.
export function portraitScale(w:number,h:number,dpr:number){
  return Math.min(Math.max(1,dpr)*2,4,4096/Math.max(w,h),Math.sqrt(3_600_000/(w*h)));
}
type RendererModule = {
  createWebGPURendererClass(three:typeof import("three/webgpu"),
    options:Record<string,unknown>):new(opts:T.WebGLRendererParameters)=>Cinema;
};
const [load]=Object.values(import.meta.glob<RendererModule>(
  "../../../../../franken_threed/tools/ingest/three_renderer.mjs"));

// Long softboxes reflected along the bore, a narrow rim light and green bounce.
function studio() {
  const w=1024,h=512,pixels=new Uint16Array(w*h*4);
  // Each longitude repeats across all rows. Keep both top factors separate
  // in binary64 so multiplication still rounds in the same order.
  const slats=new Float64Array(w),topLight=new Float64Array(w),topMask=new Float64Array(w);
  const floorMask=new Float64Array(w),bounceLight=new Float64Array(w);
  for(let x=0;x<w;x++) {
    const longitude=Math.PI*(x/w*2-1);
    const slat=Math.pow(.5+.5*Math.cos(18*longitude+.1),12);
    slats[x]=slat;
    topLight[x]=2.4+4*Math.cos(longitude)**2;
    topMask[x]=1-.58*slat;
    floorMask[x]=1-.7*slat;
    bounceLight[x]=.8+.48*Math.sin(longitude+.4);
  }
  for(let y=0;y<h;y++) {
    const latitude=Math.PI*(y/h-.5);
    const box=(el:number,width:number)=>Math.exp(-(((latitude-el)/width)**6));
    // Soft main light, broken reflections from vertical panels and a
    // narrow line along the rolled lip. Reflections turn with the body.
    const topBand=box(.70,.235);
    const keyBase=box(.11,.058)*3.6+box(1.28,.075)*6;
    const panelBand=box(.36,.17);
    const floorBand=box(-.61,.21)*1.25;
    const rim=box(-1.3,.068)*7;
    const bounceBand=box(-.27,.118);
    for(let x=0;x<w;x++) {
      const top=topBand*topLight[x]!*topMask[x]!;
      const key=keyBase+panelBand*slats[x]!*3.5;
      const floor=floorBand*floorMask[x]!;
      const bounce=bounceBand*bounceLight[x]!;
      const i=4*(y*w+x);
      pixels[i]=T.DataUtils.toHalfFloat(.055+top+key+floor*.53+rim+bounce);
      pixels[i+1]=T.DataUtils.toHalfFloat(.07+.97*top+key+.72*floor+.65*rim+.62*bounce);
      pixels[i+2]=T.DataUtils.toHalfFloat(.095+.86*top+key+.96*floor+.4*rim+.31*bounce);
      pixels[i+3]=T.DataUtils.toHalfFloat(1);
    }
  }
  const env=new T.DataTexture(pixels,w,h,T.RGBAFormat,T.HalfFloatType);
  env.mapping=T.EquirectangularReflectionMapping;
  env.needsUpdate=true;
  return env;
}

export type Inset=(ink:CanvasRenderingContext2D,p:(x:number,y:number)=>readonly [number,number],
  w:number,h:number,view:View,row:Float32Array,home:boolean)=>void;
export async function stage(host:HTMLElement,indicator:HTMLElement,geometry:Float32Array,heads:ArrayBuffer,inset?:Inset,initialGold=false) {
  const scene=new T.Scene(), camera=new T.PerspectiveCamera(24,1,.001,3);
  scene.environment=studio();
  scene.environmentIntensity=.48;
  const soft=new T.DirectionalLight(0xffefd3,1.85);
  soft.position.set(-.2,.4,.3);
  soft.castShadow=!!inset;
  // The moving covers invalidate the shadow pass. Budget it at the
  // physical width of the portrait on a narrow display.
  const resolution=host.clientWidth<600?1024:2048;
  soft.shadow.mapSize.set(resolution,resolution);
  Object.assign(soft.shadow.camera,{left:-.19,right:.19,bottom:-.19,top:.19,near:.16,far:.92});
  soft.shadow.camera.updateProjectionMatrix();
  soft.shadow.normalBias=.08*metresPerMm;soft.shadow.bias=-.00009;soft.shadow.radius=4;
  const back=new T.DirectionalLight(0x94eeea,3);
  back.position.set(2,1,-3);
  scene.add(soft,back,new T.HemisphereLight(0xffeedb,0x608b82,.82));
  // The E-flat card uniformly scales every length of the D card. One
  // copy of the solid and the cutaway fits the renderer history budget.
  // Lay out the model and probes in the actual instrument's mm.
  const master=geometry,group=new T.Group();
  const {group:solid,display,material,relief,mouthpiece,flow}=model(master,heads,!!inset);
  const clip=new T.Matrix4(),frustum=new T.Frustum();
  group.add(solid);
  // Retain one dimensioned rig per grip. The hands, blade and thorax
  // stay adult-sized when the instrument changes size.
  const players=new Map<number,ReturnType<typeof anatomy>>();
  let player:ReturnType<typeof anatomy>|undefined,gesture:Gesture|undefined;
  // First frame only needs the intact portrait. Avoid compiling and
  // submitting the cutaway, jet, pressure strip and six caps underneath.
  material(initialGold);
  display("whistle",new Float32Array(166));
  let finish:boolean|undefined=initialGold;
  let changed=0;
  const pivot=new T.Group();
  pivot.add(group);
  const drawing=new T.Group();
  drawing.scale.setScalar(metresPerMm);
  drawing.add(pivot);
  scene.add(drawing);
  let view:View="whistle",roll=0,yaw=0,zoom=1,pose=0;
  let width=0,height=0,density=0;
  let busy=false,dirty=false,refine=0;
  let pendingPose:(()=>void)|undefined;
  let renderer:Cinema|T.WebGLRenderer;
  const canvas=document.createElement("canvas");
  const screen=canvas.getContext("2d",{alpha:true})!;
  const sum=document.createElement("canvas");
  const settings:CanvasRenderingContext2DSettings & {colorType:string}={alpha:true,colorType:"float16"};
  const mix=sum.getContext("2d",settings)!;
  const raster=document.createElement("canvas"), film=document.createElement("canvas");
  let target=raster;
  host.replaceChildren(canvas);
  const trace=document.getElementById("trace") as HTMLCanvasElement;
  const ink=trace.getContext("2d")!;
  let snapshot:Float32Array|undefined;
  function overlay(w:number,h:number) {
    const row=snapshot;
    const scale=Math.min(3,Math.max(2,devicePixelRatio));
    if(trace.width!==Math.round(w*scale) || trace.height!==Math.round(h*scale)) {
      trace.width=Math.round(w*scale); trace.height=Math.round(h*scale);
    }
    ink.setTransform(scale,0,0,scale,0,0);
    ink.clearRect(0,0,w,h);
    if(!row) return;
    group.updateWorldMatrix(true,false);
    camera.updateMatrixWorld();
    const point=(x:number,y:number,z=0)=>{
      const p=new T.Vector3(x,y,z).applyMatrix4(group.matrixWorld).project(camera);
      return [(1+p.x)*w/2,(1-p.y)*h/2] as const;
    };
    const home=!roll&&!yaw&&zoom===1&&!(view==="whistle"&&pose);
    if(gesture&&player){
      if(gesture.labels&&!roll&&!yaw&&zoom===1)anatomyLabels(ink,point,w,h,player,gesture);
      if(!gesture.labels&&gesture.region==="grip"&&inset)inset(ink,point,w,h,view,row,home);
      return;
    }
    if(home&&relief.mesh.visible){
      ink.save();
      const size=relief.mesh.scale.y*solid.scale.x;
      ink.font="10px JetBrains Mono, monospace";
      ink.fillStyle="#b6dad7";ink.strokeStyle="#98c9c6a8";ink.lineWidth=1;
      ink.textBaseline="middle";ink.textAlign="right";
      ink.beginPath();
      for(let i=0;i<=4;i++){
        const [px,y]=point(0,size*(.147+.275*i/4),-size*.34*i/4);
        const x=px-5;
        ink.lineTo(x,y);ink.lineTo(x-4,y);ink.moveTo(x,y);
        if(i===4||i===0)ink.fillText(i?"−4 ms":"Now",x-7,y);
      }
      ink.stroke();
      ink.textAlign="center";
      ink.fillText("Pressure  ·  −1 to +1 kPa",w*.5,12);
      ink.restore();
    }
    if(inset){inset(ink,point,w,h,view,row,home);return;}
    const small=w<660;
    ink.font=(small?"10":"12")+"px JetBrains Mono, monospace";
    ink.fillStyle="#e4f9ec";
    ink.lineWidth=1;
    const line=(x:number,y:number,x1:number,y1:number)=>{
      ink.beginPath(); ink.moveTo(x,y); ink.lineTo(x1,y1); ink.stroke();
    };
    if(view==="column") {
      // A spatial plot of this same instantaneous slice. Its zero line sits
      // below the brass and its abscissa follows the projected bore nodes.
      const y=h*.73;
      ink.strokeStyle="#a4e5d66b";
      line(point(0,0)[0],y,point(geometry[8]!*1000,0)[0],y);
      ink.strokeStyle="#f9eaca"; ink.lineWidth=1.65;
      ink.beginPath();
      for(let k=0;k<=110;k++) {
        const [x]=point(geometry[8]!*1000*k/110,0);
        ink.lineTo(x,y-row[16+k]!*h*.000115);
      }
      ink.stroke();
    } else if(view==="edge") {
      if(!small && !roll && !yaw && zoom===1) {
        ink.textAlign="center";
        const [inlet,top]=point(-7,5.7), [edge,wall]=point(6,4.55);
        ink.fillText("Windway",inlet,top);
        ink.fillText("Bevel",edge,wall);
      }
      const tip=row[7]!*1000;
      const [x,y]=point(geometry[19]!*500,1000*(geometry[25]!-geometry[26]!)+tip);
      if(row[5]!>1e-7) {
        ink.beginPath(); ink.arc(x,y,3,0,2*Math.PI); ink.fillStyle="#ffdb96"; ink.fill();
        ink.strokeStyle="#fde8bfaa";
        line(x,y,x+18,y-22);
        ink.textAlign="left";
        ink.fillStyle="#051b17dd"; ink.fillRect(x+16,y-38,82,24);
        ink.fillStyle="#fff1cc"; ink.fillText(tip.toFixed(2)+" mm",x+22,y-22);
      }
    } else if(view==="holes" || (view==="whistle" && row[0]!>1)) {
      for(let j=0;j<6;j++) {
        const [x,y]=point(geometry[28+j*4]!*1000,geometry[10]!*1000);
        const q=Math.round(row[158+j]!*1e6);
        ink.strokeStyle=q<0?"#7adaff":"#ffe1ac";
        ink.fillStyle=ink.strokeStyle;
        ink.textAlign="center";
        if(view==="holes") {
          const distance=small?36:64;
          line(x,y+distance,x,y+distance*.68);
          ink.fillText((q>0?"+":"")+q,x,y+distance+14);
        } else {
          const radius=small?3:4.5;
          const top=y-(small?16:36);
          ink.beginPath(); ink.arc(x,top,radius,0,2*Math.PI); ink.stroke();
          ink.beginPath(); ink.arc(x,top,radius*Math.sqrt(Math.max(0,1-row[152+j]!)),0,2*Math.PI); ink.fill();
        }
      }
    }
  }
  function frame() {
    const w=host.clientWidth,h=host.clientHeight;
    if(!w || !h) return;
    const scale=portraitScale(w,h,devicePixelRatio);
    if(width!==w || height!==h||density!==scale) {
      renderer.setDrawingBufferSize(w,h,scale);
      // The output stays visible when only the renderer changes. Allocate
      // the large float accumulator only after the player has stopped moving.
      if(canvas.width!==target.width) canvas.width=target.width;
      if(canvas.height!==target.height) canvas.height=target.height;
      width=w; height=h;density=scale;
    }
    const mm=(i:number)=>geometry[i]!*1000;
    const start=mm(27)+mm(13)-mm(14),len=mm(8)-start;
    camera.aspect=w/h;
    const edge=view==="edge",holes=view==="holes",intact=view==="whistle"||holes;
    // In the macro section light through the window. A raking shadow
    // from the roof otherwise cuts across the jet like a second blade.
    if(edge)soft.position.set(0,.4,.09);
    else soft.position.set(-.2,.4,.3);
    // WebGL's tone curve takes the shaded inside of the cut head to black.
    // Open the exposure for that view alone, so the brass keeps its contrast.
    // The jet is ink, not a lit surface. It keeps the colour it had.
    if(renderer===fast){
      const exposure=renderer.toneMappingExposure=!edge?.78:finish?1.5:2.6;
      for(const ink of flow)ink.color.setScalar(.78/exposure);
    }else for(const ink of flow)ink.color.setScalar(1);
    const map=view==="radiation";
    const close=view==="whistle"&&pose!==0;
    const span=close?[0,72,100,92][pose]!*mm(8)/267.3:
      map?Math.max(len*1.8,len*2.15*camera.aspect):edge?Math.max(14,10*camera.aspect):holes?148:len*1.11;
    const tilt=intact?-Math.min(inset?.80:.63,(holes?.31:inset?.65:.54)/camera.aspect):0;
    const fit=close?Math.max(35,span*.55):(holes?28:24)+Math.sin(-tilt)*(holes?121:len);
    if(relief.mesh.visible){
      const height=Math.max(span/camera.aspect,fit)/solid.scale.x;
      relief.mesh.scale.set(1,height,height);
    }
    const frame=gesture&&player?player.framing(gesture):undefined;
    // A portrait viewport used to fit the two palms but cut the beak
    // off the left of the frame. Leave room for its perspective on the
    // three views that show the entire grip.
    const hands=gesture?.region==="joints"||gesture?.region==="balance"||gesture?.region==="grip";
    const breadth=frame?Math.max(frame[1],hands?1.23*len:0):span;
    const distance=Math.max(breadth/camera.aspect,frame?frame[2]:edge?10:fit)/(2*Math.tan(Math.PI/15)*zoom);
    camera.position.z=distance*metresPerMm;
    const depth=gesture?.region==="player"?530:340;
    camera.near=Math.max(1,distance-depth)*metresPerMm;
    camera.far=(distance+depth)*metresPerMm;
    camera.updateProjectionMatrix();
    group.position.set(-(edge?0:holes?(mm(28)+mm(48))/2:start+len/2),edge?-mm(25):0,0);
    if(close)group.position.x=-[0,(start+mm(13)+mm(27))*.5,mm(44),mm(8)-.13*len][pose]!;
    const turn=close?[0,.48,-.48,-.76][pose]!:intact?-.13:0;
    const angle=close?Math.max(-.47,tilt):tilt;
    pivot.rotation.set((close?.84:intact||map?1.12:0)+roll,turn+yaw,angle,"ZYX");
    // Recenter between the projected ends, accounting for the nearer foot.
    const half=holes?(mm(28)-mm(48))/2:len/2;
    const foreshortening=half*Math.sin(.13)/distance;
    pivot.position.set(intact?-half*foreshortening*Math.cos(tilt):0,
      intact?-half*foreshortening*Math.sin(tilt):0,0);
    if(close)pivot.position.set(0,0,0);
    if(frame){
      group.position.copy(frame[0]).negate();
      if(hands)group.position.x=-(start+len*(gesture?.region==="grip"?.62:.53));
      pivot.position.set(0,0,0);
      // Rotate the tilted instrument into playing posture before turning
      // the thorax towards the viewer.
      pivot.rotation.set(frame[3]+roll,frame[4]+yaw,frame[5],"YXZ");
      soft.position.set(-.32,.41,.39);
    }
    if(inset){
      // Fit the shadow map to the dissection. Reusing the instrument
      // frustum cuts off an arm and loses the tooth and finger shadows.
      const radius=frame?Math.max(frame[1],frame[2])*.00068:.19;
      const c=soft.shadow.camera;
      if(c.right!==radius){
        Object.assign(c,{left:-radius,right:radius,top:radius,bottom:-radius,
          near:frame?.045:.16,far:frame?1.34:.92});
        c.updateProjectionMatrix();
      }
    }
    // The head has over a million triangles. Exclude it from both
    // passes when the camera only sees the moving fingers or the foot.
    // Check the transformed bounds again after every orbit and zoom.
    mouthpiece.visible=true;
    if(holes||close){
      camera.updateMatrixWorld();
      mouthpiece.updateWorldMatrix(true,false);
      clip.multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse);
      mouthpiece.visible=frustum.setFromProjectionMatrix(clip,camera.coordinateSystem).intersectsObject(mouthpiece);
    }
  }
  const gpu=(navigator as Navigator & {gpu?:{requestAdapter():Promise<unknown>}}).gpu;
  const quick="WebGL 2 · Fast",cinematic="FrankenThreeD · WebGPU";
  const choice=recitalChoice(indicator,!!(gpu&&load),cinematic);
  const filmShadow=soft.shadow, fastShadow=filmShadow.clone();
  let fast:T.WebGLRenderer|undefined,native:Cinema|undefined;
  let nextStudio:boolean|undefined,lost=false;
  function activate(studio:boolean) {
    renderer=studio?native!:fast!;
    target=studio?film:raster;
    soft.shadow=studio?filmShadow:fastShadow;
    camera.coordinateSystem=soft.shadow.camera.coordinateSystem=
      studio?T.WebGPUCoordinateSystem:T.WebGLCoordinateSystem;
    soft.shadow.camera.updateProjectionMatrix();
    scene.environmentIntensity=studio?.48:.35;
    density=0;
    delete canvas.dataset.samples;
    delete canvas.dataset.refinement;
  }
  async function install() {
    const adapter=await gpu?.requestAdapter();
    if(!load || !adapter) throw Error("WebGPU unavailable");
    const [f3d,three]=await Promise.all([load(),import("three/webgpu")]);
    // Keep the dark bore and the polished returns under the same
    // authored softboxes. The projected stills below handle anti-aliasing.
    const Render=f3d.createWebGPURendererClass(three,{
      firstAdapter:{gpu,adapter},visualPreset:"studio",visualStaging:"none",autoIbl:"none",
      forwardStudio:true,skinScattering:true,maxDraws:96,
      // Both cut and intact heads remain resident across changes of
      // view. The two adult rigs add 12.4 MiB each including indices.
      scene:{maxGeometryBytes:160*1024*1024},
    });
    const r=new Render({canvas:film,antialias:true,alpha:true});
    r.toneMapping=T.AgXToneMapping;r.toneMappingExposure=1.1;
    r.shadowMap.enabled=!!inset;r.shadowMap.type=T.PCFShadowMap;
    try { await r.init(); } catch(error) { r.dispose(); throw error; }
    r.onDeviceLost=info=>{if(native===r)recover(info.message);};
    native=r;
  }
  function recover(reason:unknown) {
    canvas.dataset.reason=String(reason);
    choice.unavailable();
    const failed=native;
    native=undefined;
    if(!fast)indicator.textContent="3D unavailable · audio and measurements remain active";
    else if(renderer===failed || nextStudio) {
      nextStudio=false;
      request();
    }
    failed?.dispose();
  }
  const context=raster.getContext("webgl2",{alpha:true,antialias:true});
  if(context) {
    fast=new T.WebGLRenderer({canvas:raster,context,alpha:true,antialias:true});
    fast.shadowMap.enabled=!!inset;fast.shadowMap.type=T.PCFShadowMap;
    fast.toneMapping=T.ACESFilmicToneMapping;fast.toneMappingExposure=.78;
    activate(false);
    raster.addEventListener("webglcontextlost",e=>{
      e.preventDefault();lost=true;
      if(renderer===fast)indicator.textContent="Restoring WebGL…";
    });
    raster.addEventListener("webglcontextrestored",()=>{lost=false;request();});
    choice.bind(async studio=>{
      try {
        if(studio&&!native)await install();
        nextStudio=studio;
        request();
      } catch(error){ recover(error); }
    });
  }else{
    await install();
    activate(true);
  }
  let queued=false;
  function enqueue(){
    if(queued||busy)return;
    queued=true;
    requestAnimationFrame(()=>{
      const latest=pendingPose;
      pendingPose=undefined;
      try{latest?.();}
      finally{queued=false;}
      void draw();
    });
  }
  // Resolve the same bounded set of projections on either backend.
  // Average premultiplied colour and coverage, including transparent edges.
  function present(i:number){
    if(i>=0){
      if(sum.width!==target.width)sum.width=target.width;
      if(sum.height!==target.height)sum.height=target.height;
      // Running mean keeps all eight bits on canvases without float16.
      // Scale the destination separately from source alpha so translucent
      // pixels get the same sample weights as the metal.
      if(i){
        mix.globalCompositeOperation="destination-out";
        mix.globalAlpha=1/(i+1);
        mix.fillRect(0,0,sum.width,sum.height);
      }
      mix.globalCompositeOperation=i?"lighter":"copy";
      mix.globalAlpha=1/(i+1);
      mix.drawImage(target,0,0);
      if(i+1<stillSamples)return;
    }
    screen.globalCompositeOperation="copy";
    screen.drawImage(i<0?target:sum,0,0);
    const studio=renderer===native;
    choice.show(studio);
    const label=studio?cinematic:quick;
    if(indicator.textContent!==label)indicator.textContent=label;
    const backend=studio?"franken_threed":"webgl2";
    if(canvas.dataset.renderer!==backend)canvas.dataset.renderer=backend;
    // Publish the labels with the completed pose. A finger change can
    // otherwise leave joints labelled on empty space during a GPU draw.
    camera.updateProjectionMatrix();
    overlay(width,height);
    canvas.dataset.camera=view;
    canvas.dataset.region=gesture?.region??"";
    canvas.dataset.hole=gesture?String(gesture.hole):"";
    canvas.dataset.coverage=String(i<0?1:stillSamples);
    canvas.style.visibility="";
  }
  async function draw() {
    // A resize or a queued refinement may outlive its view. The next
    // show() will schedule a frame once the new probes are available.
    if(busy || !snapshot || (!dirty && refine<=0)) return;
    if(nextStudio!==undefined) {
      activate(nextStudio);
      nextStudio=undefined;
    }
    if(renderer===fast?lost:!native)return;
    busy=true;
    const generation=changed,buffer=target;
    const i=stillSamples-refine;
    dirty=false;
    try {
      frame();
      const offset=subpixels[i];
      if(offset){
        camera.projectionMatrix.elements[8]!+=offset[0]/(8*target.width);
        camera.projectionMatrix.elements[9]!+=offset[1]/(8*target.height);
        camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
      }
      if("renderAsync" in renderer){
        const current=renderer;
        await current.renderAsync(scene,camera);
        const idle=current.info.f3d.idle;
        if(current===renderer&&!dirty){
          canvas.dataset.samples=String(idle?.samples??0);
          canvas.dataset.refinement=idle?.reason??"inactive";
        }
      }
      else renderer.render(scene,camera);
      // A moving player can have a new pose queued by the time every
      // GPU submission finishes. Show the completed frame and draw the
      // next pose on the next callback. Only stills accumulate projections,
      // and a change of view, model or renderer invalidates either kind.
      if(nextStudio===undefined&&(i<0||!dirty)&&generation===changed&&buffer===target&&target.width&&target.height)present(i);
    } catch(e) {
      if(renderer===fast) {
        lost=true;
        indicator.textContent="3D unavailable · audio and measurements remain active";
      } else recover(e);
    } finally {
      camera.updateProjectionMatrix();
      busy=false;
      if(dirty || pendingPose || (refine>0 && --refine>0))enqueue();
    }
  }
  function request() {
    // Present the centred frame immediately. Only the next eight
    // exposures enter the stationary image.
    refine=stillSamples+1;
    canvas.dataset.coverage="0";
    dirty=true;
    enqueue();
  }
  const observer=new ResizeObserver(request);
  observer.observe(host);
  window.addEventListener("resize",request);
  let drag:{x:number;y:number;id:number}|undefined;
  // The finger that stays after a pinch does not turn the whistle.
  const pinching=pinch(host,factor=>{adjust(factor);drag=undefined;});
  host.onpointerdown=e=>{
    host.setPointerCapture(e.pointerId);
    if(pinching())return;
    drag={x:e.clientX,y:e.clientY,id:e.pointerId};
  };
  host.onpointermove=e=>{
    if(!drag || drag.id!==e.pointerId) return;
    roll+=(e.clientY-drag.y)*.012;
    yaw+=(e.clientX-drag.x)*.008;
    drag.x=e.clientX; drag.y=e.clientY;
    request();
  };
  host.onlostpointercapture=()=>{drag=undefined;};
  function adjust(factor:number) {
    if(!factor) { roll=0; yaw=0; zoom=1; }
    else zoom=T.MathUtils.clamp(zoom*factor,.55,3);
    request();
  }
  host.ondblclick=()=>adjust(0);
  function invalidate(){
    changed++;
    pendingPose=undefined;
    canvas.style.visibility="hidden";
    canvas.dataset.coverage="0";
    ink.clearRect(0,0,width,height);
    snapshot=undefined;
    gesture=undefined;
    if(player)player.root.visible=false;
  }
  host.onkeydown=e=>{
    if(!["ArrowUp","ArrowDown","ArrowLeft","ArrowRight"].includes(e.key)) return;
    e.preventDefault();
    if(e.key==="ArrowUp" || e.key==="ArrowDown") roll+=e.key==="ArrowUp"?.1:-.1;
    else yaw+=e.key==="ArrowRight"?.1:-.1;
    request();
  };
  return {adjust,invalidate,frameAt(index:number){pose=index;adjust(0);},resizeBody(next:Float32Array){
    const scale=next[8]!/master[8]!;
    // Entries 0–7 are device metadata, entry 23 is the bevel angle.
    if(!(scale>0)||next.length!==master.length||!master.every((v,i)=>
      Math.abs(next[i]!-v*(i<8||i===23?1:scale))<1e-7))
      throw Error("The selected whistle needs its own drawing");
    if(geometry[8]!==next[8])invalidate();
    geometry=next;
    solid.scale.setScalar(scale);
    snapshot=undefined;request();
  },metal(gold:boolean){
    if(finish===gold)return;
    finish=gold;
    invalidate();
    material(gold);request();
  },show};
  function show(next:View,row:Float32Array,showWidth=false,history?:History,body?:Gesture) {
    const switched=next!==view||gesture?.region!==body?.region||gesture?.hole!==body?.hole;
    const same=!switched&&!!snapshot;
    // Do not rewrite the anatomy buffers under an in-flight draw. Keep
    // the last requested sample, including a pause or a single step.
    if(busy&&same&&body){
      pendingPose=()=>show(next,row,showWidth,history,body);
      return;
    }
    pendingPose=undefined;
    if(switched) { invalidate(); view=next; adjust(0); }
    gesture=body;
    let moved=false;
    if(body){
      const key=geometry[8]!;
      let model=players.get(key);
      if(!model){
        model=anatomy(geometry,body.rig);
        players.set(key,model);group.add(model.root);
        if(inset)model.grip.group.traverse(mesh=>{mesh.castShadow=mesh.receiveShadow=true;});
      }
      if(player&&player!==model)player.root.visible=false;
      player=model;player.root.visible=true;
      moved=player.pose(body);
    }else if(player)player.root.visible=false;
    solid.visible=body?.region!=="chest";
    // Only the annotation layer moves here. Keep the converged WebGPU
    // surface intact until a camera, size, cover or material changes.
    const still=same&&(body?!moved&&body.region!=="mouth":view==="whistle"||view==="radiation"||
      (view==="holes"&&row.subarray(152,158).every((v,i)=>v===snapshot![152+i])));
    snapshot=row;
    if(still&&width&&height){
      if(canvas.style.visibility!=="hidden")overlay(width,height);
      return;
    }
    relief.update(next==="column"?history:undefined);
    display(body?(body.region==="mouth"||body.region==="player"?"edge":"whistle"):view,row,solid.scale.x,showWidth);
    request();
  }
}
