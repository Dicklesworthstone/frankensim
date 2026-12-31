import * as T from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { celloFilm, celloStudio, celloWebGL, loadRenderer, makeCello, type Cinematic } from "./celloStage";
import { recitalRenderer, stillSamples } from "./recitalRenderer";
import type { Gesture } from "./celloPlayer";
import { anatomy } from "./celloAnatomy";
import { seatedHands, type Layer } from "./celloHands";
import { liveHands } from "./celloLiveHands";
import { behindPlayer, cellist, UPRIGHT } from "./celloSeat";
import { hallStage, type Hall } from "./hallStage";
import { breath } from "./luthier";

export type Assembly = {
  tuning:number[]; rate:number; modes:number; samples:number; scalePa:number; hair:number;
  nut:[number,number,number][]; radii:number[];
  bridge:[number,number,number][]; grip:string; idle:number[]; slope:number;
  posture:Omit<Gesture["card"],"duration"|"step"|"stride">; board:number; spacing:number;
  wires:{length:number;offset:number;tail:number;sleeve:number;mass:number}[];
  room:string; card:string; effusivity?:number; guides?:number[];
  /** Where the two receivers of `room` heard the instrument. */
  hall:Hall;
  /** Digit card and pose of the finger that plucks, and its distance from the bridge (m). */
  pluck:{finger:number[];at:number};
};

// The lab's mesh runs D, G, C, A. The solver and the score run from the bass up.
const order=[2,1,0,3];
export async function liveStage(canvas:HTMLCanvasElement,body:Assembly) {
  const gpu=(navigator as Navigator & {gpu?:{requestAdapter():Promise<unknown>}}).gpu;
  const label=document.getElementById("renderer")!,notice=document.getElementById("picture")!;
  const filmName="FrankenThreeD · WebGPU",choice=recitalRenderer(canvas,label,!!(gpu&&loadRenderer),filmName);
  const {scene,cello,studio,polished,key}=celloStudio(false);
  const glShadow=key.shadow,filmShadow=glShadow.clone();
  const strung=(radii:number[])=>order.map((i):[number,number,number]=>{
    const {length,tail}=body.wires[i]!;
    return [length+tail,radii[i]!,length/(length+tail)];
  });
  const spans=strung(body.radii);
  const hall=hallStage(body.hall),floor=-body.hall.source[2];
  scene.add(hall);
  await breath();
  const g=body.wires[1]!;
  const model=await makeCello(cello,{
    rate:body.rate,spans,ribbon:true,nut:order.map(i=>body.nut[i]!),
    bowDistance:.059,bowStation:spans[0]![2]-.059/spans[0]![0],thumb:body.posture.thumbAt,
    weight:g.mass ? {string:1,distance:g.sleeve,mass:g.mass} : undefined,stand:-floor,
  });
  // From anywhere in the hall its farthest corner stays in the picture.
  const camera=new T.PerspectiveCamera(34,1,.02,Math.hypot(...body.hall.size));
  const orbit=new OrbitControls(camera,canvas);
  const focus=1.65;
  let fast:T.WebGLRenderer|undefined,native:Cinematic|undefined,renderer:T.WebGLRenderer|Cinematic;
  let live=false,settle=0,widthPx=1,heightPx=1;
  let frame=0, lens="body", busy=true, queued=false, resized=true;
  const shares=[0,0,0,0];
  let mount=liveHands(body);
  // Whole arms run into the coat or the shoulder girdle. Where the
  // player's back would cover a hand's close-up, only the arms are drawn.
  // A faded sleeve is kept for the thumb behind the neck.
  const dressed=seatedHands(cello,undefined,{fullSleeve:true,softWeb:true,bentElbow:true},UPRIGHT),
    bare=seatedHands(cello,undefined,{softWeb:true});
  await breath();
  const sitter=cellist(cello,floor);
  await breath();
  const idle=Float32Array.from(body.idle);
  let pending:Float32Array|undefined=idle, gesture=mount(idle), pose=anatomy(gesture);
  let layer:Layer="skin", thumb=false;
  const landmark=new T.Vector3();
  view(lens);
  function warn(message:string){
    notice.textContent=message;
    notice.hidden=false;
  }
  function recover(error:unknown){
    const failed=native;
    native=undefined;
    choice.unavailable();
    if(fast){
      renderer=fast;
      resized=true;
      schedule();
    }else warn("3D unavailable. You can still play.");
    failed?.dispose();
    console.warn("Cello WebGPU unavailable",error);
  }
  async function cinematic(){
    if(native)return native;
    const device=native=await celloFilm(choice.film,gpu,focus,16,50);
    device.onDeviceLost=info=>{if(native===device)recover(info.message);};
    return device;
  }
  try{renderer=fast=celloWebGL(canvas);}
  catch(error){
    if(!gpu||!loadRenderer)throw error;
    renderer=await cinematic();
  }
  if(fast){
    canvas.addEventListener("webglcontextlost",e=>{
      e.preventDefault();
      if(renderer===fast)warn("Restoring the 3D view…");
    });
    canvas.addEventListener("webglcontextrestored",()=>{
      if(renderer===fast){resized=true;schedule();}
    });
    choice.bind(async studio=>{
      try{
        renderer=studio?await cinematic():fast!;
        resized=true;
        schedule();
      }catch(error){recover(error);}
    });
  }
  if(fast){
    // The shaders compile beside the page, and the first picture finds them ready.
    fast.shadowMap.enabled=true;
    fast.shadowMap.type=T.PCFShadowMap;
    await fast.compileAsync(scene,camera);
  }
  await draw();
  async function draw(pass=0){
    const target=renderer;
    if(!fast&&!native)return;
    if(target===fast&&fast.getContext().isContextLost()){
      warn("Restoring the 3D view…");
      return;
    }
    if(resized){
      const w=Math.max(1,canvas.clientWidth),h=Math.max(1,canvas.clientHeight);
      widthPx=w;heightPx=h;
      // Each API owns its shadow target and depth convention. Change the
      // camera and light together, after the preceding frame completes.
      key.shadow=target===fast?glShadow:filmShadow;
      camera.coordinateSystem=key.shadow.camera.coordinateSystem=
        target===fast?T.WebGLCoordinateSystem:T.WebGPUCoordinateSystem;
      key.shadow.camera.updateProjectionMatrix();
      target.shadowMap.enabled=true;
      target.shadowMap.type=T.PCFShadowMap;
      // Thin strings and the tendons need subpixel coverage on a
      // standard display. Bound the render targets as in the recital.
      const ratio=Math.min(Math.max(2,Math.min(3,devicePixelRatio)),Math.sqrt(2850000/(w*h)));
      target.setDrawingBufferSize(w,h,ratio);
      const hand=lens==="fingers" || lens==="grip";
      // Reserve the view selector's height even on a short phone screen.
      const whole=Math.max(1.55,1.26*h/Math.max(1,h-72));
      const span=hand ? (thumb ? .16 : .22) : lens==="bridge" ? .26 : lens==="open" ? 1.02 : whole;
      const height=span*Math.max(1,(hand ? .97 : .77)*h/w);
      camera.fov=T.MathUtils.radToDeg(2*Math.atan(height/(2*focus)));
      camera.aspect=w/h;
      if(lens==="body" && h<400)camera.setViewOffset(w,h,0,-10,w,h);
      else camera.clearViewOffset();
      camera.updateProjectionMatrix();
      resized=false;
    }
    if(pending){
      move(pending);
      pending=undefined;
    }
    if(!pass){
      const player=lens==="bridge" || lens==="open" ? undefined : pose;
      hall.visible=lens!=="open" && camera.position.y>floor+.02;
      const mode=lens==="body" ? "skin" : layer;
      const span=2*camera.position.distanceTo(orbit.target)*Math.tan(camera.fov*Math.PI/360);
      const covered=mode==="skin" && lens!=="body" && span<.5 && behindPlayer(camera.position,orbit.target);
      dressed(thumb ? undefined : player,mode);
      bare(thumb ? player : undefined,mode);
      sitter(thumb || covered ? undefined : player,mode,span/heightPx);
      model.strings(span/heightPx);
    }
    if("expose" in target){
      const moving=live;
      await target.expose(scene,camera,pass);
      if(target===renderer)target.present(widthPx,heightPx,pass,moving);
    }
    else target.render(scene,camera);
    if(target!==renderer)return;
    choice.show(target!==fast);
    const name=target===fast?"WebGL 2 · Fast":filmName;
    if(label.textContent!==name)label.textContent=canvas.dataset.renderer=name;
    notice.hidden=true;
  }
  // Coalesce new packets during a draw. Only spend extra film samples
  // on the settled instrument, never between the player's live packets.
  let exposure=0;
  function schedule(next=0){
    window.clearTimeout(settle);
    if(next&&document.hidden)return;
    if(busy){queued=true;return;}
    // A live packet may arrive after a still was scheduled but before
    // its animation callback. New input always starts a fresh picture.
    exposure=next;
    if(!frame) frame=requestAnimationFrame(async()=>{
      frame=0;
      busy=true;
      queued=false;
      const target=renderer,pass=exposure;
      try{await draw(pass);}
      catch(error){
        if(target===native)recover(error);
        else if(target===renderer){
          console.error("Cello view stopped",error);
          warn("3D unavailable. You can still play.");
        }
        return;
      }finally{
        busy=false;
        if(queued)schedule();
      }
      if(!queued&&!live&&pass+1<stillSamples&&target===native&&!document.hidden)
        settle=window.setTimeout(()=>schedule(pass+1),pass?24:150);
    });
  }
  function subject(){
    if(lens!=="fingers" && lens!=="grip")return;
    const hand=lens==="grip" ? pose.right : pose.left;
    if(thumb){
      const d=hand.digits[4]!;
      return d.contact.clone().lerp(d.pip,.5).addScaledVector(pose.along,lens==="fingers"?-gesture.roll:0);
    }
    if(lens==="grip")return pose.frog.clone().addScaledVector(pose.out,.033)
      .addScaledVector(pose.stick,.016).add(new T.Vector3(0,.036,0));
    // Track position changes without panning the camera at vibrato rate.
    return hand.digits[1]!.origin.clone().lerp(hand.digits[2]!.origin,.5).addScaledVector(pose.along,-gesture.roll)
      .addScaledVector(pose.up,-.019).add(new T.Vector3(-.016,0,0));
  }
  function view(name:string,followThumb=false){
    lens=name;
    thumb=followThumb;
    resized=true;
    model.openBody(name==="open");
    const close=name==="bridge";
    orbit.target.copy(subject()??(close ? model.bowCentre : new T.Vector3(0,name==="open" ? -.18 : .073,0)));
    landmark.copy(orbit.target);
    if(name==="grip")camera.position.setFromSphericalCoords(focus,Math.PI/2-(thumb ? -.99 : -.13),thumb ? -2.17 : .28);
    else if(name==="fingers")camera.position.setFromSphericalCoords(focus,Math.PI/2-(thumb ? .1 : .18),thumb ? -3.24 : -1.28);
    else camera.position.set(close ? -.29 : -.22,close ? -.42 : .13,1).setLength(focus);
    camera.position.add(orbit.target);
    orbit.update();
    schedule();
  }
  busy=queued=false;
  new ResizeObserver(()=>{resized=true;schedule();}).observe(canvas);
  orbit.minDistance=.4;
  orbit.maxDistance=5;
  orbit.addEventListener("change",()=>schedule());
  canvas.addEventListener("keydown",e=>{
    // Alt and an arrow go back a page.
    if(e.ctrlKey||e.altKey||e.metaKey)return;
    if(e.key==="Home"){e.preventDefault();view(lens,thumb);}
    if(!e.key.startsWith("Arrow"))return;
    e.preventDefault();
    const x=e.key==="ArrowLeft"?-1:e.key==="ArrowRight"?1:0;
    const y=e.key==="ArrowUp"?-1:e.key==="ArrowDown"?1:0;
    if(e.shiftKey)orbit.pan(12*x,12*y);
    else if(x)orbit.rotateLeft(.08*x);
    else orbit.rotateUp(.08*y);
  });
  function move(p:Float32Array){
    gesture=mount(p);
    pose=anatomy(gesture);
    let total=0;
    for(let i=0;i<4;i++){
      shares[order[i]!]=p[76+i*2]!+p[77+i*2]!;
      total+=shares[order[i]!]!;
    }
    // The marks go as the hair lifts, with the last tenth of a newton.
    for(let i=0;i<4;i++)shares[i]=shares[i]!/Math.max(total,.1);
    // A string under the plucking finger goes with it.
    const drawn=order.map(i=>{
      const [along,up]=p.subarray(158+6*i,160+6*i);
      return along||up ? {at:body.pluck.at,by:pose.stick.clone().multiplyScalar(-along!)
        .addScaledVector(pose.out,up!)} : undefined;
    });
    model.perform({crossing:p[33]!,stops:[]},shares,pose,p[4],drawn);
    model.bend(p[154]!,p[155]!,p[153]!,p[152]!);
    // Follow just the hand's displacement. The listener may have
    // panned off the landmark to inspect a particular joint.
    const aim=subject();
    if(aim){
      camera.position.sub(landmark).add(aim);
      orbit.target.sub(landmark).add(aim);
      landmark.copy(aim);
    }
  }
  function update(p?:Float32Array){
    if(!p&&!live)return;
    live=!!p;
    pending=p??idle;
    schedule();
  }
  return {view,update,layer(mode:Layer){layer=mode;schedule();},finish(gold:boolean,radii:number[]){
    scene.environment=gold ? polished : studio;
    model.finish(gold,strung(radii));
    mount=liveHands({...body,radii});
    schedule();
  }};
}
