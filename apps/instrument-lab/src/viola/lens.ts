import * as T from "three";
import {OrbitControls} from "three/examples/jsm/controls/OrbitControls.js";
import {recitalRenderer,film} from "../recitalRenderer";
import {galleryLight} from "../violinLight";
import {program} from "../insist";
import {clamp} from "./replay";

type Cinema = Pick<T.WebGLRenderer,"setDrawingBufferSize"|"dispose"|"shadowMap"|"toneMappingExposure"> & {
  init():Promise<void>;renderAsync(s:T.Scene,c:T.Camera):Promise<void>;onDeviceLost:()=>void;
  backend:{device:GPUDevice};info:{f3d:{visualPreset:{name:string};idle?:{reason:string;samples:number}}}
};
type Studio={createWebGPURendererClass(t:typeof import("three/webgpu"),options:object):new(options:object)=>Cinema};
const [load]=Object.values(import.meta.glob<Studio>("../../../../../franken_threed/tools/ingest/three_renderer.mjs"));
const V=T.Vector3;

export function lens(canvas:HTMLCanvasElement,label:HTMLElement,scene:T.Scene,refresh:()=>void){
  const camera=new T.PerspectiveCamera(31,1,.01,7);
  const controls=new OrbitControls(camera,canvas);
  controls.minDistance=.032;
  controls.maxDistance=4.5;
  controls.zoomToCursor=true;
  controls.enableDamping=false;
  controls.addEventListener("change",refresh);
  if(matchMedia("(pointer:coarse)").matches)canvas.style.touchAction="pan-y";
  const gl=new T.WebGLRenderer({canvas,alpha:true,antialias:true,powerPreference:"high-performance"});
  gl.toneMapping=T.ACESFilmicToneMapping;
  gl.toneMappingExposure=.91;
  gl.shadowMap.enabled=true;
  gl.shadowMap.type=T.PCFShadowMap;
  const env=galleryLight();
  scene.environment=env;
  scene.environmentIntensity=.69;
  const key=new T.DirectionalLight(0xffe2be,2.35);
  key.position.set(-.76,.36,1.17);
  key.castShadow=true;
  key.shadow.mapSize.setScalar(2048);
  key.shadow.bias=-.00013;
  key.shadow.normalBias=.00041;
  key.shadow.radius=2;
  Object.assign(key.shadow.camera,{left:-.54,right:.54,top:.55,bottom:-.55,near:.32,far:2.9});
  const rim=new T.DirectionalLight(0xffbb80,2.1);
  rim.position.set(.9,.84,-.2);
  const fill=new T.DirectionalLight(0xc3e6ff,.88);
  fill.position.set(.48,-1,.64);
  scene.add(key,rim,fill,new T.HemisphereLight(0xfff8de,0xd1b99e,.44));

  let width=0,height=0,ratio=1,active=false,busy=false,pending=false,still=0,revision=0,refine=0;
  let native:Cinema|undefined,resolve:ReturnType<typeof film>|undefined,input:HTMLCanvasElement|undefined;
  const gpu=navigator.gpu;
  const name="FrankenThreeD · Cinematic";
  const choice=recitalRenderer(canvas,label,!!gpu&&!!load,name);
  const webLabel="WebGL 2 · Fast";
  label.textContent=webLabel;
  function size(){
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w||!h)return false;
    const d=Math.min(Math.max(1.35,devicePixelRatio),2.5,Math.sqrt(2320000/(w*h)));
    if(w===width&&h===height&&ratio===d)return true;
    width=w;height=h;ratio=d;
    camera.aspect=w/h;
    camera.updateProjectionMatrix();
    gl.setDrawingBufferSize(w,h,d);
    if(native){
      native.setDrawingBufferSize(w,h,d);
      choice.film.width=Math.floor(w*d);
      choice.film.height=Math.floor(h*d);
    }
    return true;
  }
  function select(on:boolean){
    revision++;
    active=on;
    scene.environment=on?null:env;
    camera.coordinateSystem=on?T.WebGPUCoordinateSystem:T.WebGLCoordinateSystem;
    camera.updateProjectionMatrix();
    width=0;
    size();
    refresh();
  }
  function fail(e:unknown){
    console.warn("Viola cinematic renderer",e);
    const lost=native;
    native=undefined;resolve=undefined;
    select(false);
    choice.show(false);
    choice.unavailable();
    label.textContent="WebGL 2 · Cinematic unavailable";
    lost?.dispose();
  }
  choice.bind(async on=>{
    try{
      if(on&&!native){
        const adapter=await gpu?.requestAdapter();
        if(!adapter||!load)throw Error("No WebGPU adapter");
        const [api,web]=await program(()=>Promise.all([load(),import("three/webgpu")]));
        const Studio=api.createWebGPURendererClass(web,{visualPreset:"cinematic",visualStaging:"none",
          autoIbl:"studio-softbox",agxLook:"punchy",idleRefine:true,idleMaxSamples:24,maxDraws:1024,
          firstAdapter:{gpu,adapter}});
        input=document.createElement("canvas");
        const next=new Studio({canvas:input,alpha:true,antialias:true});
        next.toneMappingExposure=.94;
        try{await next.init()}catch(e){next.dispose();throw e}
        next.shadowMap.enabled=true;
        next.shadowMap.type=T.PCFShadowMap;
        next.onDeviceLost=()=>{if(native===next)fail("Device lost")};
        native=next;
      }
      select(on);
    }catch(e){fail(e)}
  });
  async function draw(moving:boolean,more=false){
    if(!more){cancelAnimationFrame(refine);still=0}
    if(document.hidden||!size()||canvas.hidden)return;
    if(busy){pending=true;return}
    const distance=controls.getDistance();
    camera.near=clamp(distance*.065,.002,.06);
    camera.updateProjectionMatrix();
    busy=true;
    try{
      if(active&&native){
        const current=native,id=revision;
        await current.renderAsync(scene,camera);
        if(id!==revision||native!==current)return;
        resolve??=film(current.backend.device,input!,choice.film);
        const {idle,visualPreset}=current.info.f3d;
        if(visualPreset.name!=="cinematic")throw Error("Cinematic pass unavailable");
        if(idle?.reason!=="converged-reuse")resolve(more?"refine":"fresh");
        label.textContent=name;
        choice.show(true);
        if(!moving&&!pending&&idle&&idle.reason!=="converged-reuse"&&still++<160)
          refine=requestAnimationFrame(()=>void draw(false,true));
      }else{
        gl.render(scene,camera);
        choice.show(false);
        if(label.classList.contains("recital-choice"))label.textContent=webLabel;
      }
    }catch(e){
      if(active)fail(e);
      else throw e;
    }finally{
      busy=false;
      if(pending){pending=false;refresh()}
    }
  }
  function frame(target:T.Vector3,direction:T.Vector3,up:T.Vector3,span:number){
    size();
    // OrbitControls computes its up quaternion on update. Frame the
    // same material point before and after changing the mounting.
    camera.up.copy(up).normalize();
    controls.target.copy(target);
    camera.position.copy(target).addScaledVector(direction.normalize(),span/(2*Math.tan(camera.fov*Math.PI/360)));
    camera.lookAt(target);controls.update();
    camera.updateMatrixWorld();
    refresh();
  }
  function zoom(amount:number){
    const d=controls.getDistance();
    camera.position.lerp(controls.target,1-clamp(d*amount,.032,4.5)/d);
    controls.update();
  }
  return {camera,controls,frame,zoom,size,draw,
    occupied:()=>{if(busy)pending=true;return busy},
    get aspect(){return camera.aspect}};
}
