import * as T from "three";
import { instrument } from "./instrument";
import { FLOW, type Geometry } from "./engine";

type Cinematic = {
  init():Promise<void>;
  renderAsync(scene:T.Scene,camera:T.Camera):Promise<void>;
  setDrawingBufferSize(w:number,h:number,dpr:number):void;
  onDeviceLost:(info:{message:string})=>void;
  dispose():void;
};
type F3D = { createWebGPURendererClass(three:typeof import("three/webgpu"), options:object):
  new (options:T.WebGLRendererParameters)=>Cinematic };
const [renderer] = Object.values(import.meta.glob<F3D>("../../../../../franken_threed/tools/ingest/three_renderer.mjs"));

// Linear radiance from long softboxes. The silverwork sees different
// reflections as it rotates under the stationary banks of lights.
function lights() {
  const w=1024,h=512,pixels=new Uint16Array(w*h*4);
  for(let j=0;j<h;j++) for(let i=0;i<w;i++) {
    const a=2*Math.PI*((i+.5)/w-.5), b=Math.PI*((j+.5)/h-.5);
    const strip=(x:number,y:number,l:number,r:number)=>Math.abs(x-a)<l && Math.abs(y-b)<r ? 1:0;
    const amber=7*strip(-1.6,.74,1.24,.15)+4*strip(.2,-.42,.15,.7)+9*strip(2.92,.1,.031,.84);
    const blue=6*strip(1.7,.24,1.04,.19)+8*strip(-.14,.32,.055,.52)+3*strip(-2.22,-.69,.72,.1);
    const top=2*strip(0,1.19,3.15,.082);
    const k=4*(j*w+i);
    pixels[k]=T.DataUtils.toHalfFloat(.06+amber+blue*.54+top);
    pixels[k+1]=T.DataUtils.toHalfFloat(.07+amber*.71+blue*.84+top);
    pixels[k+2]=T.DataUtils.toHalfFloat(.08+amber*.39+blue+top);
    pixels[k+3]=T.DataUtils.toHalfFloat(1);
  }
  const env=new T.DataTexture(pixels,w,h,T.RGBAFormat,T.HalfFloatType);
  env.mapping=T.EquirectangularReflectionMapping;
  env.colorSpace=T.LinearSRGBColorSpace;
  env.needsUpdate=true;
  return env;
}

// The live instrument trims the jacket in a GLSL hook. Bake those same
// well outlines into the lathe UVs for the WebGPU material path.
function openings(model:ReturnType<typeof instrument>, p:Geometry) {
  const jacket=model.jacket, grain=(jacket.map!.image as {data:Uint8Array}).data;
  const w=512,h=4096,rgba=new Uint8Array(w*h*4);
  model.group.traverse(o=>{
    if(!(o instanceof T.Mesh) || o.material!==jacket) return;
    const {position,uv}=o.geometry.attributes;
    const end=position.getX(position.count-1), start=position.getX(0);
    for(let k=0;k<uv.count;k++) uv.setY(k,(position.getX(k)-start)/(end-start));
    for(let j=0;j<h;j++) {
      const x=start+(j+.5)*(end-start)/h;
      let k=1;
      while(position.getX(k)<x) k++;
      const u=(x-position.getX(k-1))/(position.getX(k)-position.getX(k-1));
      const radius=T.MathUtils.lerp(position.getZ(k-1),position.getZ(k),u);
      const holes=p.holes.filter(q=>Math.abs(x-(q.x-p.barrel)*1000)<12);
      for(let i=0;i<w;i++){
        const dest=(j*w+i)*4,src=((j>>6)*w+i)*4;
        rgba[dest]=grain[src]!;rgba[dest+1]=grain[src+1]!;rgba[dest+2]=grain[src+2]!;
        const angle=-2*Math.PI*(i+.5)/w;
        const cut=holes.some(q=>Math.cos(angle-q.azimuth)>0 &&
          Math.hypot(x-(q.x-p.barrel)*1000,radius*Math.sin(angle-q.azimuth))<
          Math.max((q.radius+p.rim)*1000+1,q.pad*1000+1.15)-.08);
        rgba[dest+3]=cut?0:255;
      }
    }
  });
  const map=new T.DataTexture(rgba,w,h);
  map.magFilter=T.LinearFilter;
  map.minFilter=T.LinearMipmapLinearFilter;
  map.generateMipmaps=map.needsUpdate=true;
  jacket.map=jacket.roughnessMap=map;
  jacket.alphaTest=.5;
  jacket.onBeforeCompile=T.Material.prototype.onBeforeCompile;
}

export async function stage(profile:Geometry) {
  const viewport=document.getElementById("viewport")!, label=document.getElementById("renderer")!;
  const scene=new T.Scene(), pivot=new T.Group(), camera=new T.PerspectiveCamera(29,1,.5,5000);
  const model=instrument(profile);
  openings(model,profile);
  camera.layers.enable(1);
  pivot.add(model.group);
  scene.add(pivot,new T.HemisphereLight(0xe1f3ff,0x845131,.64));
  scene.environment=lights();
  scene.environmentIntensity=.48;
  for(const [x,y,z,c,p] of [[-2,4,3,0xffe5bb,2.5],[1,3,-3,0x9feaff,3.4],[1,-1,2,0xb2daf7,.82]] as const){
    const light=new T.DirectionalLight(c,p);
    light.position.set(x,y,z);scene.add(light);
  }
  let target:Cinematic|T.WebGLRenderer, canvas:HTMLCanvasElement;
  let view="body", yaw=0, roll=0, zoom=1, pan=0, rise=0, w=0,h=0, dirty=true;
  const clamp=T.MathUtils.clamp;
  const reset=()=>{
    yaw=view==="body"?-.41:view==="keys"?-.3:-.04;
    roll=view==="body"?.46:view==="tip"?-.12:view==="keys"?.27:0;
    pan=rise=0; zoom=1;dirty=true;
  };
  reset();
  const guides:Record<string,string>={
    body:"Drag to turn · right-drag to pan · scroll to zoom",
    keys:"Pad travel follows the solved key lifts",
    flow:"Area ∝ volume flow · amber out · cyan in",
    tip:"Reed travel ×6 · acoustic chamber in section",
    section:"Pressure · cyan −1.8 kPa to amber +1.8 kPa",
  };
  document.querySelectorAll<HTMLButtonElement>("[data-view]").forEach(b=>b.onclick=()=>{
    view=b.dataset.view!;
    document.querySelectorAll("[data-view]").forEach(v=>v.setAttribute("aria-pressed",String(v===b)));
    document.getElementById("guide")!.textContent=guides[view]!;
    reset();
  });
  document.getElementById("reset")!.onclick=reset;
  for(const id of ["in","out"]) document.getElementById(id)!.onclick=()=>{
    zoom=clamp(zoom*(id==="in"?1.3:1/1.3),.75,4);dirty=true;
  };
  viewport.oncontextmenu=e=>e.preventDefault();
  viewport.addEventListener("wheel",e=>{
    e.preventDefault();
    zoom=clamp(zoom*Math.exp(-clamp(e.deltaY,-140,140)*.002),.75,4);
    dirty=true;
  },{passive:false});
  viewport.onpointerdown=e=>{
    viewport.setPointerCapture(e.pointerId);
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
      dirty=true;
    };
  };
  viewport.onlostpointercapture=()=>{ viewport.onpointermove=null; };
  new ResizeObserver(()=>{ dirty=true; }).observe(viewport);
  function fresh() {
    canvas=document.createElement("canvas");
    canvas.setAttribute("aria-label","Clarinet in three dimensions");
    viewport.replaceChildren(canvas);
    w=h=0;dirty=true;
    return {canvas,antialias:true,alpha:true};
  }
  function fallback(reason:unknown) {
    console.warn("Clarinet WebGPU unavailable",reason);
    target?.dispose();
    label.dataset.fallback="true";
    label.textContent="WebGPU unavailable · WebGL 2";
    try {
      const web=new T.WebGLRenderer(fresh());
      web.toneMapping=T.ACESFilmicToneMapping;
      canvas.addEventListener("webglcontextlost",()=>{label.textContent="Graphics lost · reload to restore";});
      target=web;
    } catch(e) {
      label.textContent="3D unavailable · audio and probes only";
      throw e;
    }
  }
  try {
    const gpu=(navigator as Navigator & {gpu?:{requestAdapter():Promise<unknown>}}).gpu;
    const adapter=await gpu?.requestAdapter();
    if(!adapter || !renderer) throw Error("No WebGPU adapter");
    const GPU=(await renderer()).createWebGPURendererClass(await import("three/webgpu"),{
      firstAdapter:{gpu,adapter},visualPreset:"cinematic",visualStaging:"none",
      agxLook:"punchy",autoIbl:"none",maxDraws:512,idleRefine:true,idleMaxSamples:16,
    });
    const device=new GPU(fresh());
    target=device; await device.init();
    device.onDeviceLost=e=>{if(target===device)fallback(e);};
    label.textContent="FrankenThreeD · WebGPU";
  } catch(e) { fallback(e); }
  const map=document.getElementById("map") as HTMLCanvasElement, g=map.getContext("2d")!;
  const points=[...model.centers,new T.Vector3(model.bell,0,0)];
  const v=new T.Vector3();
  function flows(row:Float32Array) {
    g.clearRect(0,0,w,h);
    if(view!=="flow")return;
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
    if(Math.abs(largest)<.5)return;
    const x=clamp(left,82,w-82),y=top>h/2?Math.max(96,top-83):Math.min(h-100,top+83);
    g.strokeStyle="#faf8ec";g.beginPath();g.moveTo(left,top);g.lineTo(x,y);g.stroke();
    g.fillStyle="#081119ee";g.fillRect(x-80,y-14,160,28);
    g.fillStyle=largest>=0?"#ffdb9d":"#88fffc";g.font="12px Jet";g.textAlign="center";
    g.fillText((outlet===24?"Bell":"Hole "+(outlet+1))+"  "+(largest>0?"+":"")+largest.toFixed(0)+" mL/s",x,y+4);
  }
  let busy=false,last:Float32Array|undefined;
  return async (row:Float32Array)=>{
    if(busy || (!dirty && last===row))return;
    busy=true;
    try {
      last=row; dirty=false;
      if(w!==viewport.clientWidth || h!==viewport.clientHeight) {
        w=viewport.clientWidth;h=viewport.clientHeight;
        if(!w||!h)return;
        const ratio=clamp(devicePixelRatio,1.8,2.5);
        target.setDrawingBufferSize(w,h,ratio);
        map.width=Math.round(w*ratio);map.height=Math.round(h*ratio);
        g.setTransform(ratio,0,0,ratio,0,0);
      }
      const whole=view==="section" || view==="body" || view==="flow";
      const tilt=whole && w<610 ? -Math.atan2(h-160,w-66) : -Math.min(.2,(h-185)/w);
      const diagonal=w<610 && whole ? Math.hypot(w-66,h-160) : w;
      const span=(whole?(view==="section"?760:710)*w/diagonal:
        view==="keys"?Math.max(164,73*w/h):Math.max(85,51*w/h))/zoom;
      const focus=whole?(model.tip+model.bell)*.5:view==="keys"?182:model.tip+34;
      const distance=span*1.9;
      const shift=whole?-Math.sin(yaw)*((model.bell-model.tip)*.5)**2/(710*1.9):0;
      model.group.position.x=-focus-shift;
      pivot.position.set(-pan*span*zoom,-rise*span*zoom,0);
      pivot.rotation.set(roll,yaw,tilt,"ZYX");
      camera.aspect=w/h;
      camera.position.z=distance;
      camera.zoom=2*distance*Math.tan(29*Math.PI/360)*camera.aspect/span;
      camera.updateProjectionMatrix();
      model.apply(row,view,w*Math.max(1.8,devicePixelRatio)/span);
      flows(row);
      if("renderAsync" in target) await target.renderAsync(scene,camera);
      else target.render(scene,camera);
    } catch(e) {
      if("renderAsync" in target) fallback(e); else throw e;
    } finally { busy=false; }
  };
}
