import * as T from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { celloStudio, loadRenderer, makeCello, type Cinematic, type Renderer } from "./celloStage";
import type { Gesture } from "./celloPlayer";
import { anatomy } from "./celloAnatomy";
import { seatedHands, type Layer } from "./celloHands";
import { liveHands } from "./celloLiveHands";

export type Assembly = {
  tuning:number[]; rate:number; modes:number; samples:number; scalePa:number; hair:number;
  nut:[number,number,number][]; radii:number[];
  bridge:[number,number,number][]; grip:string; idle:number[]; slope:number;
  posture:Omit<Gesture["card"],"duration"|"step"|"stride">; board:number; spacing:number;
  wires:{length:number;offset:number;tail:number;sleeve:number;mass:number}[];
  room:string; card:string; effusivity?:number; guides?:number[];
};

// The lab's mesh runs D, G, C, A. The solver and the score run from the bass up.
const order=[2,1,0,3];
export async function liveStage(canvas:HTMLCanvasElement,body:Assembly) {
  const gpu=(navigator as Navigator & {gpu?:{requestAdapter():Promise<unknown>}}).gpu;
  const adapter=loadRenderer && gpu?.requestAdapter?.().catch(()=>null);
  const {scene,cello,studio,polished}=celloStudio(false);
  const spans=order.map((i):[number,number,number]=>{
    const {length,tail}=body.wires[i]!;
    return [length+tail,body.radii[i]!,length/(length+tail)];
  });
  const g=body.wires[1]!;
  const model=makeCello(cello,{
    rate:body.rate,spans,ribbon:true,nut:order.map(i=>body.nut[i]!),
    bowDistance:.059,bowStation:spans[0]![2]-.059/spans[0]![0],
    weight:{string:1,distance:g.sleeve,mass:g.mass},
  });
  const camera=new T.PerspectiveCamera(34,1,.02,12);
  let orbit=new OrbitControls(camera,canvas);
  const focus=1.65;
  let renderer:Renderer;
  let frame=0, lens="body", busy=true, queued=false, resized=true;
  const shares=[0,0,0,0];
  const mount=liveHands(body), drawHands=seatedHands(cello);
  const idle=Float32Array.from(body.idle);
  let pending:Float32Array|undefined=idle, gesture=mount(idle), pose=anatomy(gesture);
  let layer:Layer="skin", thumb=false;
  const landmark=new T.Vector3();
  view(lens);
  const first=await adapter;
  if(loadRenderer && first) {
    try {
      const [{ createWebGPURendererClass }, three]=await Promise.all([loadRenderer(),import("three/webgpu")]);
      const GPU=createWebGPURendererClass(three,{
        firstAdapter:{gpu,adapter:first},maxDraws:512,
        visualPreset:"cinematic",visualStaging:"none",autoIbl:"none",agxLook:"punchy",
        idleRefine:true,idleMaxSamples:16,
        dof:{focusDistance:focus,fStop:16,focalLengthMm:50,maxCocPx:2},
      });
      const device=new GPU({canvas,alpha:true,antialias:true});
      await device.init();
      renderer=device;
      await draw();
      canvas.dataset.renderer="FrankenThreeD · WebGPU";
    } catch (error) {
      console.warn("Using WebGL 2 after WebGPU initialization failed",error);
      // A canvas that acquired a GPU context can't also host WebGL.
      orbit.dispose();
      const fresh=canvas.cloneNode(false) as HTMLCanvasElement;
      canvas.replaceWith(fresh);
      canvas=fresh;
      orbit=new OrbitControls(camera,canvas);
      view(lens);
      resized=true;
      await fallback();
    }
  } else await fallback();
  async function fallback() {
    const gl=new T.WebGLRenderer({canvas,alpha:true,antialias:true});
    gl.toneMapping=T.AgXToneMapping;
    gl.toneMappingExposure=1.1;
    renderer=gl;
    await draw();
    canvas.dataset.renderer="WebGL 2";
  }
  async function draw(){
    if(resized){
      const w=Math.max(1,canvas.clientWidth),h=Math.max(1,canvas.clientHeight);
      renderer.shadowMap.enabled=true;
      renderer.shadowMap.type=T.PCFShadowMap;
      // Thin strings and the tendons need subpixel coverage on a
      // standard display. Bound the render targets as in the recital.
      const ratio=Math.min(Math.max(2,Math.min(3,devicePixelRatio)),Math.sqrt(2850000/(w*h)));
      renderer.setDrawingBufferSize(w,h,ratio);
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
    drawHands(lens==="bridge" || lens==="open" ? undefined : pose,
      lens==="body" ? "skin" : layer);
    const span=2*camera.position.distanceTo(orbit.target)*Math.tan(camera.fov*Math.PI/360);
    model.strings(span/Math.max(1,canvas.clientHeight));
    if("renderAsync" in renderer)await (renderer as Cinematic).renderAsync(scene,camera);
    else renderer.render(scene,camera);
  }
  // While a GPU frame is in flight, retain only the latest pose. Resizing
  // also waits for that frame before replacing any of its render targets.
  function schedule(){
    if(busy){queued=true;return;}
    if(!frame) frame=requestAnimationFrame(async()=>{
      frame=0;
      busy=true;
      queued=false;
      try{await draw();}
      catch(error){
        console.error("Cello view stopped",error);
        const notice=document.getElementById("picture")!;
        notice.textContent="3D stopped. Reload to restore the view.";
        notice.hidden=false;
        return;
      }
      busy=false;
      if(queued)schedule();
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
  orbit.addEventListener("change",schedule);
  canvas.addEventListener("keydown",e=>{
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
    if(total>0)for(let i=0;i<4;i++)shares[i]=shares[i]!/total;
    model.perform({crossing:p[33]!,stops:[]},shares,pose,p[4]);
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
    pending=p??idle;
    schedule();
  }
  return {view,update,layer(mode:Layer){layer=mode;schedule();},renderer:canvas.dataset.renderer!,finish(gold:boolean){
    scene.environment=gold ? polished : studio;
    model.finish(gold);
    schedule();
  }};
}
