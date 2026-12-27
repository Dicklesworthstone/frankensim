// All views read one performance clock. Replacing a lens, the renderer
// or even the complete soundbox must not reach the audio scheduler.
import * as T from "three";
import {recitalRenderer} from "./recitalRenderer";
import {finishes,group,studio,v} from "./steinwayCraft";
import {baseY,cabinet,hall,near} from "./steinwayCabinet";
import {layout,soundbox} from "./steinwayHarp";
import {action,actionPoints,hammerTip} from "./steinwayAction";
import {tendonPoints} from "./steinwaySkin";
import {initial} from "./steinwayPlots";
import {pianist,type Layer} from "./steinwayAnatomy";
import {pedalFoot} from "./steinwayPedal";
import {clamp,slide,softPedal,type Frame,type Model} from "./steinwayTrace";

type Renderer = Pick<T.WebGLRenderer,"render"|"setDrawingBufferSize"|"shadowMap"|"dispose"|"toneMapping"|"toneMappingExposure">;
type Device = Renderer & {
  onDeviceLost:(info:{message:string})=>void;
  init():Promise<void>; renderAsync(s:T.Scene,c:T.Camera):Promise<void>;
  setRenderScale:(scale:number)=>number;getRenderScale:()=>number;
};
type Source = {
  createWebGPURendererClass(three:typeof import("three/webgpu"),options:{
    visualPreset:"studio";forwardStudio:true;visualStaging:"none";autoIbl:"none";
    maxDraws:number;firstAdapter:{gpu:unknown;adapter:unknown};
  }):new (opts:T.WebGLRendererParameters)=>Device;
};
const [loadRenderer]=Object.values(import.meta.glob<Source>("../../../../franken_threed/tools/ingest/three_renderer.mjs"));
export type Lens="grand"|"hands"|"touch"|"action"|"strings"|"board"|"pedal"|"room"|"power"|"spectrum"|"live";
export type Display={
  inspect?:"grand"|"touch"|"action"|"strings"|"pedal"; holdKey?:number;
  lens:Lens; layer:Layer; barefoot?:boolean; mode:number; mesh:boolean; open:boolean; zoom:boolean; jack?:boolean;
  gain:number; wire:number; pin?:number; finger?:number; probe:"force"|"felt"|"bridge"; labels?:boolean;
};

// Live cameras share the recital geometry, but have no access to a
// paused recital's selected note, foot pose or fingertip measurements.
const cameraView=(d:Display)=>d.lens==="live"?d.inspect??"live":d.lens;
const focusKey=(d:Display,f:Frame)=>clamp((d.lens==="live"&&d.inspect!=="touch"?
  d.holdKey??f.controls?.lastKey??60:d.pin??f.note.key)-21,0,87);

function makePiano(parent:T.Group,model:Model) {
  const g=group(parent),m=finishes();
  const keys=layout(model);
  const casework=cabinet(g,m);
  const sound=soundbox(g,m,keys,model,model.meta.kind==="gold");
  // The hands are solved on the keys, so they travel with them.
  const bench=group(g),player=pianist(bench,model.meta,keys);
  const foot=pedalFoot(g,m);
  const act=action(g,m,keys);
  function animate(d:Display,f:Frame,playing:boolean,dry:boolean,eye?:T.Vector3) {
    const lens=cameraView(d),layer=d.layer;
    const solo=lens==="action"?focusKey(d,f):undefined;
    const plate=lens==="board",mechanism=solo!==undefined;
    const keybed=lens==="hands"||lens==="touch";
    const lid=!(plate||mechanism||d.open||lens==="strings"||lens==="power"||lens==="live");
    casework.lid.visible=casework.prop.visible=lid;
    // Looking down at the ankle passes through the keybed. Keep the
    // complete pedal assembly while sectioning away the upper cabinet.
    const above=lens==="pedal"&&eye!==undefined&&eye.y>-.27;
    if(above)casework.lid.visible=casework.prop.visible=false;
    casework.shell.visible=!mechanism&&!above;
    casework.trapwork.visible=!mechanism;
    // A rear view otherwise looks straight into the solid pedal box or
    // the top of the lyre. Expose the linkage while the eye is behind it.
    casework.housing.visible=lens!=="pedal"||!eye||eye.z>-.319;
    const throughDesk=keybed&&eye!==undefined&&eye.z<-.154;
    casework.desk.visible=!mechanism&&!plate&&!above&&!throughDesk&&lens!=="strings"&&lens!=="power";
    // Switch pedals use the sustain lever's nominal throw for display.
    casework.pedals[0]!(softPedal(f));
    casework.pedals[1]!(f.controls?.middle ? .018 : 0);
    casework.pedals[2]!(f.foot[2]!);
    sound.frame.visible=!plate&&!mechanism&&!above;
    sound.braces.visible=lens!=="strings"||!d.zoom;
    sound.board.panel.visible=sound.board.beams.visible=!mechanism&&!above;
    act.damper.visible=act.bank.visible=act.tops.visible=!plate&&!above;
    if(!plate&&!above) {
      act.update(f,mechanism,solo);
      sound.wire.update(f,d.wire,lens==="strings"||lens==="live",solo);
    } else act.levers.visible=sound.wire.harp.visible=sound.wire.closeup.visible=false;
    sound.board.map(f,plate?d.mode:-2,d.mesh,d.gain,playing);
    bench.position.x=slide(f);
    player.update(f,layer,keybed&&(!f.controls||f.contacting.size>0));
    foot.update(f,layer,d.lens==="pedal"&&!dry,d.barefoot);
  }
  return {g,animate,keys,sound,player,foot};
}

function release(root:T.Object3D){
  const done=new Set<T.Material>();
  root.traverse(o=>{
    if(o instanceof T.InstancedMesh)o.dispose();
    if(!(o instanceof T.Mesh || o instanceof T.Line)) return;
    o.geometry.dispose();
    const materials=Array.isArray(o.material)?o.material:[o.material];
    for(const m of materials)if(!done.has(m)){
      done.add(m);
      for(const t of Object.values(m))if(t instanceof T.Texture)t.dispose();
      m.dispose();
    }
  });
  root.removeFromParent();
}

export type Stage=Awaited<ReturnType<typeof stage>>;
export async function stage(host:HTMLElement,model:Model,first:Frame,status:(s:string)=>void) {
  const canvas=host.querySelector("canvas")!,label=document.getElementById("renderer")!;
  const gpu=(navigator as Navigator&{gpu?:{requestAdapter():Promise<unknown>}}).gpu;
  const studioLabel="FrankenThreeD · WebGPU · Studio";
  const choice=recitalRenderer(canvas,label,!!(loadRenderer&&gpu?.requestAdapter),studioLabel);
  const scene=new T.Scene(),world=group(scene),salon=group(scene);
  const camera=new T.PerspectiveCamera(32,1,.003,22);
  const env=studio();
  scene.environment=env;scene.environmentIntensity=.44;
  scene.background=new T.Color(0x101822);
  const cutaway=hall(salon);
  let piano=makePiano(world,model);
  const ambience=new T.HemisphereLight(0xd5e9ff,0xd28a5c,.54);
  scene.add(ambience);
  function spot(x:number,y:number,z:number,c:number,p:number){
    const light=new T.DirectionalLight(c,p);
    light.position.set(x,y,z);
    scene.add(light,light.target);return light;
  }
  const keyLight=v(2.58,2.16,.64);
  const keyboardLight=v(2.86,1.97,.54);
  const sun=spot(keyLight.x,keyLight.y,keyLight.z,0xffe3c9,2.14);
  const fill=spot(-2.35,1.57,-.81,0xb3cfff,.94);
  const rim=spot(-.84,.72,2.3,0xffdbb8,.53);
  sun.castShadow=true;sun.shadow.mapSize.set(2048,2048);
  sun.shadow.bias=-.00013;sun.shadow.normalBias=.00068;
  const target=v(),pan=v(),focus=v(),ray=v();
  let azimuth=0,elevation=0,scale=1;
  let w=1,h=1,ratio=1,lastWidth=0,lastHeight=0;
  let d=initial(),f=first,playing=false;
  let selected=model,gold=false;
  let revision=0,busy=false,queued=false,lost=false,destroyed=false;
  let moving=0,quality=1,slow=0,lastTime=0;
  const reducedMotion=window.matchMedia("(prefers-reduced-motion: reduce)");
  let renderer:Renderer;
  let fast:T.WebGLRenderer|undefined,native:Device|undefined;
  const fastShadow=sun.shadow,studioShadow=sun.shadow.clone();
  let done:(d:Display,f:Frame)=>void=()=>{};
  function layout(){
    w=Math.max(1,canvas.clientWidth);h=Math.max(1,canvas.clientHeight);
    if(w===lastWidth && h===lastHeight)return;
    lastWidth=w;lastHeight=h;
    ratio=Math.min(Math.max(2,Math.min(window.devicePixelRatio,3)),Math.sqrt(2940000/(w*h)));
    renderer.setDrawingBufferSize(w,h,ratio);
    camera.aspect=w/h;
  }
  // A framing span in metres, with a separate minimum width for portrait
  // screens. Preserve the orbit and lateral pan when the page resizes.
  function pose(){
    const aspect=camera.aspect;
    const lens=cameraView(d),current=piano.keys[focusKey(d,f)]!;
    const x=(f.palm[4]!-f.palm[0]!)*.0005;
    const k=current.crown;
    let span=2.69,width=3.36,yaw=.939,tilt=.304,roll=0,angle=32;
    focus.set(-.107,-.136,-1.116);
    switch(lens){
      case "grand":
        if(d.zoom){focus.set(-.02,.048,-.347);span=.93;width=1.70;yaw=.32;tilt=.494;}
        break;
      case "hands":
        focus.set(clamp(x*.58,-.23,.23),.027,-.031);
        span=.423;width=1.044;yaw=-.052;tilt=1.393;angle=32;break;
      case "touch":{
        if(f.controls&&!f.contacting.size){
          focus.set(0,.025,-.045);
          span=.291;width=.66;yaw=-.08;tilt=1.26;angle=31;break;
        }
        const digit=d.finger!==undefined&&d.pin===undefined?d.finger:f.note.digit;
        const point=piano.player.digit(digit);
        if(d.zoom&&point){
          // The same landmark persists through compression and unloading.
          // Look from the tail so the palm cannot hide the pad.
          focus.copy(point.contact);focus.y+=.012;
          // Look inwards from the free edge of a stopped hand. During
          // a passage keep a steady angle as the selected digit changes.
          const edge=Math.abs(digit)===1?-1:Math.abs(digit)===5?1:0;
          width=playing?.133:.082;span=.057;angle=24;
          yaw=Math.PI-(playing?0:edge*Math.sign(digit)*.45);
          tilt=playing||!edge?.81:.65;
          break;
        }
        const i=f.note.digit<0?0:4;
        const cx=f.palm[i]!*(i?.001:-.001);
        if(f.controls&&f.contacting.size>1){
          let l=cx-.086,r=cx+.086;
          for(const [id,{note}] of f.contacting){
            const palm=id<0?-.001*f.palm[0]!:.001*f.palm[4]!;
            l=Math.min(l,palm-.086,.001*note.x-.028);
            r=Math.max(r,palm+.086,.001*note.x+.028);
          }
          focus.set((l+r)*.5,.026,.009);
          width=Math.max(.34,r-l+.051);span=.244;yaw=-.06;tilt=1.29;angle=32;break;
        }
        // Keep the wrist, thumb web and striking key in one frame.
        // Look down the key gaps from the front even on a handoff.
        const pad=d.finger!==undefined&&d.pin===undefined?point?.contact:undefined;
        const x=d.pin===undefined?.69*cx+.31*(pad?.x??current.x):current.x;
        const depth=d.pin===undefined?.62*f.palm[i+2]!+.38*(pad?-1000*pad.z:f.note.z):(current.ebony?72:30);
        focus.set(x,.032,-.001*depth);
        width=.334;span=.223;yaw=-2.93;tilt=1.143;angle=30;break;
      }
      case "action":
        if(d.jack){
          focus.copy(k).add(v(0,-.057,.045));
          width=.166;span=.125;yaw=1.507;tilt=.086;angle=22;
        }else if(d.zoom){
          focus.copy(hammerTip(f,current));focus.y-=.012;
          width=.068;span=.053;yaw=.846;tilt=.232;angle=30;
        }else{
          focus.set(k.x-.004,k.y-.048,k.z+.223);
          width=.682;span=.274;yaw=1.389;tilt=.254;angle=25;
        }
        break;
      case "strings":
        focus.copy(d.zoom?k:v(-.056,.07,-1.265));
        span=d.zoom?.125:1.94;width=d.zoom?.257:2.68;
        yaw=d.zoom?(k.x>0?-.88:.88):1.48;tilt=d.zoom?.83:1.29;angle=31;break;
      case "board":
        focus.set(-.144,.036,-1.458);span=1.70;width=2.68;
        yaw=1.5;tilt=1.024;angle=29;break;
      case "pedal":
        focus.set(.044,-.663,-.195);span=.331;width=.627;yaw=1.19;tilt=.207;angle=31;break;
      case "power":
        focus.set(-.027,.066,-1.09);span=1.53;width=2.91;yaw=1.32;tilt=1.34;break;
      case "room":
        // Keep both the seat at the keys and the distant row in frame.
        focus.set(1.57,.08,-1.18);span=4.4;width=6.88;
        yaw=.095;tilt=aspect<1?.95:.56;angle=65;
        if(aspect<.86){
          focus.set(1.55,.36,-1.15);yaw=1.325;tilt=1.12;
          width=4.12;span=7.45;angle=44;
        }
        break;
      case "live":
        focus.set(0,.02,-.183);span=.673;width=1.48;yaw=-.17;tilt=1.02;break;
      case "spectrum":break;
    }
    if(aspect<1.17&&(lens==="strings"&&!d.zoom||lens==="board"||lens==="power")){
      yaw=.16;tilt=1.269;roll=-.06;span=2.78;width=1.81;
    }
    if(aspect<1.14&&lens==="grand"&&!d.zoom){
      yaw=.603;tilt=.405;span=3.08;width=2.70;
    }
    // Pan a moving hand shot softly as the pianist crosses the keyboard.
    const now=performance.now();
    const dt=now-lastTime;
    if(playing&&lastTime&&dt<290&&!reducedMotion.matches&&(d.lens==="touch"||d.lens==="hands"))
      target.lerp(focus,1-Math.exp(-dt/(d.lens==="touch"?52:153)));
    else target.copy(focus);
    lastTime=now;
    if(d.lens==="touch"&&!d.zoom&&playing&&d.pin===undefined)width=Math.max(width,.449);
    const centre=focus.copy(target).add(pan);
    const height=scale*Math.max(span,width/aspect);
    const radius=height/(2*Math.tan(angle*Math.PI/360));
    const a=azimuth+yaw,b=clamp(elevation+tilt,-1.545,1.545);
    ray.set(Math.sin(a)*Math.cos(b),Math.sin(b),Math.cos(a)*Math.cos(b));
    camera.position.copy(centre).addScaledVector(ray,radius);
    camera.fov=angle;
    camera.near=Math.max(.0015,.015*radius);
    camera.far=radius+30;
    camera.lookAt(centre);camera.rotateZ(roll);
    camera.updateProjectionMatrix();camera.updateMatrixWorld();
    salon.visible=lens!=="action"&&lens!=="board"&&camera.position.y>baseY+.003;
    if(salon.visible)cutaway(camera.position);
    const r=clamp(height*.89,.3,2.45);
    // Light the foot from below the keybed so the case does not mask it.
    const hands=lens==="hands"||lens==="touch";
    // Raking light across the tendons and a soft reflection from the
    // ceiling keep the gaps between the fingers legible above ebony.
    sun.position.copy(centre).add(lens==="pedal"?v(2.6,.64,1.5):hands?keyboardLight:keyLight);
    sun.intensity=hands?3.05:2.14;
    fill.intensity=hands?.56:.94;
    rim.intensity=hands?.47:.53;
    ambience.intensity=hands?.44:.54;
    sun.shadow.radius=hands?4:1;
    scene.environmentIntensity=hands?.26:.44;
    sun.target.position.copy(centre);
    sun.shadow.normalBias=.00051*r;
    const shadow=sun.shadow.camera;
    Object.assign(shadow,{left:-r,right:r,bottom:-r,top:r,near:.45,far:7.6});
    shadow.updateProjectionMatrix();
  }
  function configure(){
    sun.shadow=renderer===fast?fastShadow:studioShadow;
    camera.coordinateSystem=sun.shadow.camera.coordinateSystem=
      renderer===fast?T.WebGLCoordinateSystem:T.WebGPUCoordinateSystem;
    lastWidth=lastHeight=0;
    renderer.shadowMap.enabled=true;
    renderer.shadowMap.type=T.PCFShadowMap;
    layout();pose();
  }
  const events=new AbortController();
  const signal=events.signal;
  function webgl(){
    const gl=new T.WebGLRenderer({canvas,alpha:false,antialias:true,powerPreference:"high-performance"});
    gl.toneMapping=T.AgXToneMapping;gl.toneMappingExposure=1.14;
    canvas.addEventListener("webglcontextlost",e=>{
      e.preventDefault();
      if(renderer!==gl)return;
      lost=true;delete canvas.dataset.ready;
      status("Restoring the picture…");
    },{signal});
    canvas.addEventListener("webglcontextrestored",()=>{
      if(renderer!==gl)return;
      lost=false;status("");configure();draw();
    },{signal});
    return gl;
  }
  function activate(next:Renderer){
    renderer=next;
    busy=queued=lost=false;slow=0;revision++;
    configure();
    draw();
  }

  function report(err:unknown) {
    console.error(err);
    status("The 3D view stopped. Audio remains available.");
    canvas.dataset.error=String(err).slice(0,140);
    queued=busy=false;
  }
  // Only the newest frame waits behind the GPU. Never modify a mesh or
  // dispose a replaced board until the preceding draw has drained.
  function draw() {
    if(destroyed||lost||d.lens==="spectrum")return;
    if(busy){queued=true;return;}
    const stamp=revision,view=d,frame=f;
    try{
      // Pedal changes share the original instrument. The live keyboard
      // always plays the standard instrument, even after exploring gold.
      const useGold=d.lens!=="live" && selected.meta.kind==="gold";
      if(gold!==useGold){
        const replacement=makePiano(world,useGold?selected:model);
        release(piano.g);piano=replacement;gold=useGold;
      }
      // The camera needs this sample's fingertip before the scene update.
      // The hand caches the pose by sample and layer.
      if(cameraView(d)==="touch"&&(d.finger!==undefined||d.zoom))
        piano.player.update(f,d.layer,!f.controls||f.contacting.size>0);
      layout();pose();
      piano.animate(d,f,playing,selected.meta.kind==="dry",camera.position);
      function finish(){
        if(returnToFast){returnToFast();returnToFast=undefined;return;}
        if(destroyed||lost)return;
        choice.show(renderer!==fast);
        const name=renderer===fast?"WebGL 2 · Fast":studioLabel;
        if(canvas.dataset.renderer!==name)canvas.dataset.renderer=label.textContent=name;
        if(stamp===revision){
          canvas.dataset.ready=view.lens;
          canvas.dataset.sample=String(frame.sample);
          done(view,frame);
        }
        busy=false;
        if(queued){queued=false;draw();}
      }
      if("renderAsync" in renderer){
        busy=true;
        const device=renderer as Device;
        const live=playing||moving>0;
        if(!live)slow=0;
        quality=slow>5?.76:1;
        if(device.getRenderScale()!==quality)device.setRenderScale(quality);
        const start=performance.now();
        device.renderAsync(scene,camera).then(()=>{
          if(renderer!==device||lost)return;
          const t=performance.now()-start;
          if(live&&slow<=5)slow=t>36?slow+1:Math.max(0,slow-1);
          finish();
        },e=>{if(!lost&&device===renderer)unavailable(e);});
      }else{
        renderer.render(scene,camera);finish();
      }
    }catch(error){report(error);}
  }
  function unavailable(error:unknown){
    returnToFast?.();returnToFast=undefined;
    console.warn("Piano Studio unavailable",error);
    choice.unavailable();
    const failed=native;native=undefined;
    if(fast)activate(fast);else report(error);
    failed?.dispose();
  }
  async function select(studio:boolean){
    if(!studio&&fast){
      // The native draw owns the scene until its promise settles.
      if(busy)await new Promise<void>(resolve=>{returnToFast=resolve;});
      if(!destroyed&&renderer!==fast)activate(fast);
      return;
    }
    if(native){activate(native);return;}
    try{
      const firstAdapter=await gpu?.requestAdapter();
      if(!firstAdapter||!loadRenderer)throw Error("No WebGPU adapter");
      const [{createWebGPURendererClass},three]=await Promise.all([loadRenderer(),import("three/webgpu")]);
      // Forward studio keeps the studio reflections in the lacquer.
      // The screen-space pass otherwise reflects the fine moving wire
      // lattice as a field of bright dots across the entire lid.
      const WebGPU=createWebGPURendererClass(three,{
        visualPreset:"studio",forwardStudio:true,visualStaging:"none",autoIbl:"none",
        maxDraws:512,firstAdapter:{gpu,adapter:firstAdapter}
      });
      const device=native=new WebGPU({canvas:choice.film,antialias:true,alpha:false});
      device.toneMapping=T.AgXToneMapping;device.toneMappingExposure=1.17;
      await device.init();
      if(destroyed){device.dispose();return;}
      device.onDeviceLost=info=>{if(!destroyed&&native===device)unavailable(info.message);};
      activate(device);
    }catch(e){
      if(!fast)throw e;
      unavailable(e);
    }
  }
  let returnToFast:(()=>void)|undefined;
  try{fast=webgl();}
  catch(error){if(!loadRenderer||!gpu)throw error;}
  if(fast){
    renderer=fast;
    configure();
    canvas.dataset.renderer="WebGL 2 · Fast";
    choice.bind(select);
  }else await select(true);
  const fingers=new Map<number,{x:number;y:number}>();
  function reset(){azimuth=elevation=lastTime=0;scale=1;pan.setScalar(0);draw();}
  function zoom(factor:number){scale=clamp(scale*factor,.157,3);draw();}
  function spread(){
    const [a,b]=Array.from(fingers.values());
    return a&&b?Math.hypot(b.x-a.x,b.y-a.y):0;
  }
  canvas.addEventListener("contextmenu",e=>e.preventDefault(),{signal});
  canvas.addEventListener("pointerdown",e=>{
    canvas.setPointerCapture(e.pointerId);
    fingers.set(e.pointerId,{x:e.clientX,y:e.clientY});moving=fingers.size;
  },{signal});
  canvas.addEventListener("pointermove",e=>{
    const a=fingers.get(e.pointerId);
    if(!a)return;
    const n=spread(),dx=e.clientX-a.x,dy=e.clientY-a.y;
    a.x=e.clientX;a.y=e.clientY;
    if(moving>1){
      const j=spread();if(j>6&&n>6)zoom(n/j);return;
    }
    if(e.shiftKey||e.buttons===2){
      const span=2*camera.position.distanceTo(focus)*Math.tan(camera.fov*Math.PI/360)/h;
      pan.add(v(-dx*span,dy*span,0).applyQuaternion(camera.quaternion));
    }else{
      azimuth-=dx*.0065;elevation+=dy*.0058;
    }
    draw();
  },{signal});
  function releasePointer(e:PointerEvent){fingers.delete(e.pointerId);moving=fingers.size;if(!moving)draw();}
  canvas.addEventListener("lostpointercapture",releasePointer,{signal});
  canvas.addEventListener("dblclick",reset,{signal});
  canvas.addEventListener("wheel",e=>{
    e.preventDefault();zoom(Math.exp(clamp(e.deltaY*(e.ctrlKey?.012:.0015),-.5,.5)));
  },{signal,passive:false});
  const resize=new ResizeObserver(()=>draw());resize.observe(canvas);
  function update(next:Display,value:Frame,live:boolean,newModel?:Model){
    const change=next.lens!==d.lens||next.inspect!==d.inspect||next.zoom!==d.zoom||next.jack!==d.jack;
    // A queued layer change must not receive the old layer's labels.
    if(next!==d||newModel){
      revision++;delete canvas.dataset.ready;
    }
    d=next;f=value;playing=live;
    if(newModel)selected=newModel;
    if(change) reset();else draw();
  }
  function project(p:T.Vector3){
    const t=p.clone().project(camera);
    return {x:(t.x+1)*w/2,y:(1-t.y)*h/2,z:t.z};
  }
  function dispose(){
    destroyed=true;events.abort();resize.disconnect();returnToFast?.();
    choice.bind(undefined);choice.show(false);
    release(world);release(salon);fastShadow.dispose();studioShadow.dispose();env.dispose();
    fast?.dispose();native?.dispose();
  }
  draw();
  return {canvas,update,project,reset,zoom,dispose,get keys(){return piano.keys;},
    landmarks:{near,v,tendonPoints,actionPoints,hammerTip},
    digit:(which:number)=>piano.player.digit(which),foot:()=>piano.foot.landmarks(),
    get field(){return piano.sound.board.field;},onPaint(fn:typeof done){done=fn;}};
}
