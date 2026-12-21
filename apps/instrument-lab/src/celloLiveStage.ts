import * as T from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { celloStudio, loadRenderer, makeCello, type Cinematic, type Renderer } from "./celloStage";

export type Assembly = {
  tuning:number[]; rate:number; modes:number; samples:number; scalePa:number; hair:number;
  nut:[number,number,number][]; radii:number[];
  wires:{length:number;offset:number;tail:number;sleeve:number;mass:number}[];
  room:string; card:string; effusivity?:number;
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
  view(lens);
  update();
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
      renderer.setDrawingBufferSize(w,h,Math.min(devicePixelRatio,2));
      const height=(lens==="bridge" ? .26 : lens==="open" ? .93 : 1.47)*Math.max(1,.77*h/w);
      camera.fov=T.MathUtils.radToDeg(2*Math.atan(height/(2*focus)));
      camera.aspect=w/h;
      camera.updateProjectionMatrix();
      resized=false;
    }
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
  function view(name:string){
    lens=name;
    resized=true;
    model.openBody(name==="open");
    const close=name==="bridge";
    orbit.target.copy(close ? model.bowCentre : new T.Vector3(0,name==="open" ? -.22 : .015,0));
    camera.position.set(close ? -.29 : .38,close ? -.42 : .17,1).setLength(focus).add(orbit.target);
    orbit.update();
    schedule();
  }
  busy=queued=false;
  new ResizeObserver(()=>{resized=true;schedule();}).observe(canvas);
  orbit.enablePan=false;
  orbit.minDistance=.4;
  orbit.maxDistance=5;
  orbit.addEventListener("change",schedule);
  canvas.addEventListener("keydown",e=>{
    if(e.key==="Home"){e.preventDefault();view(lens);}
  });
  function update(p?:Float32Array){
    const crossing=p?.[33]??0;
    const stops=[];
    let total=0;
    for(let i=0;i<4;i++){
      shares[order[i]!]=p ? p[76+i*2]!+p[77+i*2]! : 0;
      total+=shares[order[i]!]!;
      if(p && p[7*i]!>0 && p[7*i]!<.9999)
        stops.push({string:order[i]!,ratio:p[7*i]!});
    }
    if(total>0)for(let i=0;i<4;i++)shares[i]=shares[i]!/total;
    model.perform({crossing,stops},shares,undefined,p?.[4] || .059);
    // The wave solver measures the contact from the tip. Put the frog
    // on the seated player's right, and include each string's offset.
    const w=Math.min(2,Math.floor(crossing));
    const x=T.MathUtils.lerp(body.wires[w]!.offset,body.wires[w+1]!.offset,crossing-w);
    model.stick.scale.x=-body.hair/.65;
    model.stick.position.set((p?.[3] || .305)+x-body.hair,0,total>.001 ? -.00054 : .005);
    schedule();
  }
  return {view,update,renderer:canvas.dataset.renderer!,finish(gold:boolean){
    scene.environment=gold ? polished : studio;
    model.finish(gold);
    schedule();
  }};
}
