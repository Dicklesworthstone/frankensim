import * as T from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { fluteModel } from './fluteModel';
import type { Exposure, Metadata } from './fluteTrace';

// Reflections are essential on a cylinder. Two long warm boxes, a window
// with mullions, a dark flag and a cool horizon in linear scene radiance.
function atelier(){
  const width=768,height=384,texels=new Uint16Array(4*width*height);
  for(let y=0;y<height;y++)for(let x=0;x<width;x++){
    const u=x/width,t=y/height;
    const light=(a:number,b:number,w:number,h:number)=>
      Math.exp(-((Math.abs(u-a)/w)**8+(Math.abs(t-b)/h)**8));
    const amber=light(.72,.75,.21,.038)*5+light(.23,.31,.2,.019)*4;
    const blue=light(.2,.6,.15,.18)*(x%32<3?.16:3)+light(.77,.42,.24,.015)*2;
    const soft=.022+.22*t+.07*Math.sin(15*u)+.11*Math.cos(34*t);
    const pixels=[soft+amber+blue*.55,soft+amber*.89+blue*.8,soft*1.2+amber*.74+blue,1];
    for(let k=0;k<4;k++) texels[(y*width+x)*4+k]=T.DataUtils.toHalfFloat(Math.max(.006,pixels[k]!));
  }
  const tex=new T.DataTexture(texels,width,height,T.RGBAFormat,T.HalfFloatType);
  tex.mapping=T.EquirectangularReflectionMapping;
  tex.colorSpace=T.LinearSRGBColorSpace;
  tex.needsUpdate=true;
  return tex;
}

type Surface={
  setDrawingBufferSize(w:number,h:number,dpr:number):void;
  renderAsync(scene:T.Scene,camera:T.Camera):Promise<void>;
  init():Promise<void>;
  onDeviceLost:(info:{message:string})=>void;
};
type Module={
  createWebGPURendererClass(api:typeof import('three/webgpu'),opts:Record<string,unknown>):
    new (options:T.WebGLRendererParameters)=>Surface;
};
const [rendererFactory]=Object.values(import.meta.glob<Module>('../../../../franken_threed/tools/ingest/three_renderer.mjs'));
export async function stage(root:HTMLElement,meta:Metadata,initial:Exposure){
  const scene=new T.Scene();
  const camera=new T.PerspectiveCamera(29,1,.001,6);
  const model=fluteModel(meta);
  scene.add(model.body);
  scene.environment=atelier();
  scene.environmentIntensity=.92;
  scene.add(new T.HemisphereLight(0xfff7ed,0x29415a,.85));
  for(const [x,y,z,color,power] of [[-1,1,1,0xffe6cd,2.1],[0,1,-1,0xb7e2ff,1.7],[1,-1,.1,0xffcf91,.9]] as const){
    const lamp=new T.DirectionalLight(color,power);
    lamp.position.set(x,y,z);
    scene.add(lamp);
  }
  const label=document.querySelector<HTMLElement>('#renderer')!;
  const warning=document.querySelector<HTMLElement>('#scene-error')!;
  let gpu:Surface|undefined,gl:T.WebGLRenderer|undefined;
  let canvas=root.querySelector('canvas')!;
  let mode=0,queued=false,dirty=false;
  function size(){
    const w=root.clientWidth,h=root.clientHeight;
    camera.aspect=w/h;
    camera.updateProjectionMatrix();
    (gpu??gl)?.setDrawingBufferSize(w,h,Math.min(2,window.devicePixelRatio));
  }
  function render(){
    dirty=true;
    if(queued)return;
    queued=true;
    requestAnimationFrame(async()=>{
      dirty=false;
      try{
        if(gpu) await gpu.renderAsync(scene,camera);
        else gl?.render(scene,camera);
      }catch(e){warning.textContent=String(e);}
      finally{queued=false;if(dirty)render();}
    });
  }
  let controls:OrbitControls;
  function home(){
    const [center,extent,y,z]=([
      [.261,.747,.94,1.05],[.359,.19,1.2,.77],[0,.077,1.62,.56],[.32,.71,.06,1],
    ] as const)[mode]!;
    const focus=new T.Vector3(center,mode===2?.011:mode===3?.016:.005,0);
    const wide=camera.aspect>2;
    const maxAspect=[4.6,2.8,2.45,4.9][mode]!;
    const distance=extent/(2*Math.tan(T.MathUtils.degToRad(camera.fov)/2)*Math.min(maxAspect,camera.aspect));
    const yaw=mode===0?(wide?-.21:-.59):mode===1?.27:0;
    if(mode===0)focus.x=wide?.248:.244;
    camera.position.set(yaw,y,z).setLength(distance).add(focus);
    camera.up.set(0,1,0);
    camera.lookAt(focus);
    if(controls){controls.target.copy(focus);controls.update();}
  }
  model.update(initial,mode);
  size();
  home();
  try{
    const api=(navigator as Navigator & {gpu?:{requestAdapter():Promise<unknown>}}).gpu;
    const adapter=await api?.requestAdapter();
    if(!adapter||!rendererFactory)throw Error('WebGPU unavailable');
    const [factory,three]=await Promise.all([rendererFactory(),import('three/webgpu')]);
    const Cinematic=factory.createWebGPURendererClass(three,{
      visualPreset:'cinematic',visualStaging:'none',autoIbl:'none',agxLook:'punchy',
      firstAdapter:{gpu:api,adapter},maxDraws:384,idleRefine:true,idleMaxSamples:16,
    });
    gpu=new Cinematic({canvas,alpha:true,antialias:true});
    await gpu.init();
    size();
    await gpu.renderAsync(scene,camera);
    gpu.onDeviceLost=info=>{warning.textContent='Graphics device lost. Reload to restore. '+info.message;};
    label.textContent='FrankenThreeD · WebGPU · Cinematic';
  }catch(e){
    console.warn('Flute WebGPU path unavailable',e);
    gpu=undefined;
    const fresh=canvas.cloneNode(false) as HTMLCanvasElement;
    canvas.replaceWith(fresh);
    canvas=fresh;
    gl=new T.WebGLRenderer({canvas,alpha:true,antialias:true});
    gl.toneMapping=T.AgXToneMapping;
    gl.toneMappingExposure=1.24;
    size();
    gl.render(scene,camera);
    label.textContent='WebGL 2 · fallback';
    canvas.addEventListener('webglcontextlost',()=>warning.textContent='Graphics interrupted');
    canvas.addEventListener('webglcontextrestored',()=>{warning.textContent='';render();});
  }
  canvas.dataset.renderer=label.textContent;
  controls=new OrbitControls(camera,canvas);
  controls.minDistance=.023;
  controls.maxDistance=2.7;
  controls.addEventListener('change',render);
  new ResizeObserver(()=>{size();home();render();}).observe(root);
  return (frame:Exposure,view:number,reset=false)=>{
    if(view!==mode||reset){mode=view;home();}
    model.update(frame,mode);
    canvas.dataset.frame=String(frame.index);
    render();
  };
}
