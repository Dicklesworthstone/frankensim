import * as T from "three";
import {frameReader,recitalRenderer} from "../recitalRenderer";
import {buildCase} from "./joinery";
import {chapel} from "./chapel";
import {microscope,leader} from "./study";
import {colours,pitch,soundingRanks,stops,type Lens,type Display} from "./controls";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import {keyPipe,type Instrument,type Take} from "./take";

type Renderer = Pick<T.WebGLRenderer, "setDrawingBufferSize" | "render" | "dispose" | "shadowMap" | "toneMapping" | "toneMappingExposure">;
type GPU = Renderer & {
  backend:{device:GPUDevice};
  init(): Promise<void>;
  renderAsync(scene:T.Scene, camera:T.Camera):Promise<void>;
  onDeviceLost:(info:{message:string})=>void;
};
type Factory = { createWebGPURendererClass(t: typeof import("three/webgpu"),
  opts: Record<string, unknown>): new (p:T.WebGLRendererParameters)=>GPU };
const [load] = Object.values(import.meta.glob<Factory>("../../../../../franken_threed/tools/ingest/three_renderer.mjs"));
const gpu=(navigator as Navigator & {gpu?:{requestAdapter():Promise<unknown>}}).gpu;

// Resolve the multisampled colour at presentation density.
// MSAA covers silhouettes but a highlight can cross a pipe in less than
// one pixel. Integrate the display-referred colour under a separable tent
// in destination pixels, including when the source hits its pixel budget.
// Stay within this frame so orbit and pipe emission never share history.
function resolveFrame(device:GPUDevice,source:HTMLCanvasElement,display:HTMLCanvasElement){
  const src=source.getContext("webgpu") as GPUCanvasContext;
  const dst=display.getContext("webgpu") as GPUCanvasContext;
  const config=src.getConfiguration?.();
  const format=config?.format??navigator.gpu.getPreferredCanvasFormat();
  dst.configure({device,format,colorSpace:config?.colorSpace,alphaMode:"opaque"});
  const module=device.createShaderModule({code:`
    @group(0) @binding(0) var colour:texture_2d<f32>;
    @group(0) @binding(1) var bilinear:sampler;
    struct Vertex { @builtin(position) pos:vec4f, @location(0) uv:vec2f }
    @vertex fn cover(@builtin(vertex_index) i:u32)->Vertex {
      let p=vec2f(f32((i<<1u)&2u),f32(i&2u));
      return Vertex(vec4f(p*vec2f(2,-2)+vec2f(-1,1),0,1),p);
    }
    fn energy(uv:vec2f)->vec3f {
      let c=textureSampleLevel(colour,bilinear,uv,0).rgb;
      return c*c;
    }
    fn row(uv:vec2f,dx:vec2f)->vec3f {
      return energy(uv-dx)+2.0*energy(uv)+energy(uv+dx);
    }
    @fragment fn integrate(v:Vertex)->@location(0) vec4f {
      let dx=dpdx(v.uv)*0.5;
      let dy=dpdy(v.uv)*0.5;
      let sum=row(v.uv-dy,dx)+2.0*row(v.uv,dx)+row(v.uv+dy,dx);
      return vec4f(sqrt(sum/16.0),1);
    }`});
  const pipeline=device.createRenderPipeline({layout:"auto",vertex:{module,entryPoint:"cover"},
    fragment:{module,entryPoint:"integrate",targets:[{format}]}});
  const sampler=device.createSampler({minFilter:"linear",magFilter:"linear"});
  const reader=frameReader(device,src);
  return ()=>{
    const encoder=device.createCommandEncoder();
    const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
      {binding:0,resource:reader.read(encoder).createView()},{binding:1,resource:sampler}]});
    const pass=encoder.beginRenderPass({colorAttachments:[{view:dst.getCurrentTexture().createView(),
      loadOp:"clear",storeOp:"store"}]});
    pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.draw(3);pass.end();
    device.queue.submit([encoder.finish()]);
  };
}

// A small HDR reflection environment. Tall pale windows, brass bounce from
// the gallery rail and a dark ceiling give polished tin its longitudinal lines.
function gallery() {
  const data = new Float32Array(512*256*4);
  const windows=new Float64Array(512),rail=new Float64Array(512);
  for(let i=0;i<512;i++) {
    const x=i/512;
    const light = (c:number,w:number)=>Math.exp(-(((x-c)/w)**2));
    // Broad banks of light. Needle-like panes repeat once per barrel,
    // even on ranks where the entire diameter is below a screen pixel.
    windows[i]=3.7*light(.31,.072)+4.2*light(.77,.062)+1.35*light(.55,.12);
    rail[i]=2.45*light(.14,.096)+1.55*light(.93,.056);
  }
  for(let j=0;j<256;j++) {
    const y=j/256, falloff=Math.exp(-(((y-.60)/.28)**2));
    for(let i=0;i<512;i++) {
      const warm=rail[i]!*(.3+.7*falloff)+.13*(1-y), sky=.09+windows[i]!*falloff;
      const k=(j*512+i)*4;
      data[k]=sky*.77+warm;data[k+1]=sky*.92+warm*.57;data[k+2]=sky*1.16+warm*.28;data[k+3]=1;
    }
  }
  const tex = new T.DataTexture(data,512,256,T.RGBAFormat,T.FloatType);
  tex.mapping=T.EquirectangularReflectionMapping;
  tex.needsUpdate=true;
  return tex;
}

type Assembly=Instrument & Partial<Pick<Take,"stock"|"events">>;
export async function stage(canvas:HTMLCanvasElement, take:Assembly, label:HTMLElement,
                            onPick:(i:number)=>void,onStop:(i:number)=>void,wake:()=>void) {
  const studioLabel="FrankenThreeD · WebGPU";
  const choice=recitalRenderer(canvas,label,!!(gpu&&load),studioLabel);
  const scene = new T.Scene();
  scene.background=new T.Color(0x101415);
  scene.environment=gallery();
  scene.environmentIntensity=.43;
  const camera=new T.PerspectiveCamera(36,1,.04,48);
  scene.add(new T.HemisphereLight(0xc2daff,0xb07045,.26));
  const keyLight=new T.DirectionalLight(0xffe6c4,2.25);
  keyLight.position.set(-5,8,4);
  keyLight.target.position.set(0,2.4,0);
  keyLight.castShadow=true;
  const shadow=keyLight.shadow;
  shadow.mapSize.set(2048,2048);
  Object.assign(shadow.camera,{left:-4.6,right:4.6,bottom:-4.7,top:4.7,near:.2,far:17});
  shadow.camera.updateProjectionMatrix();
  shadow.normalBias=.006;
  shadow.bias=-.00028;
  shadow.radius=2;
  scene.add(keyLight,keyLight.target);
  for(const [x,y,z,p,c] of [[5,1,3,.37,0xb4dcff],[0,4,-4,1.82,0xffbc75],[-4,-1,-3,.84,0x90c7ff]] as const) {
    const light=new T.DirectionalLight(c,p);
    light.position.set(x,y,z);scene.add(light);
  }
  const bank=new T.Group(), lab=new T.Group();
  scene.add(bank,lab);
  const {tubes:pipes,keys,knobs,plaque,setPolish,bodies,illuminate,upload}=buildCase(bank,take);
  bank.traverse(child=>{
    if(child instanceof T.Mesh)child.castShadow=child.receiveShadow=true;
  });
  setPolish(take.stock==="gold",0);
  const divisions=take.keys.map(k=>Math.floor(+k/128)%3);
  const origins=pipes.map((_,i)=>keys.find(k=>+k.key===+take.keys[i]!%384)?.position);
  const ink=colours.map(c=>new T.Color(c));
  chapel(bank);
  const study=microscope(lab);
  const backdrop=new T.Color(0x0d1c29);
  const theatre=new T.Color(0x071018);
  let currentLens="organ";
  const keyboard=new Set<string>();
  const live=take.keys.map(k=>+k<384?take.events?.[keyPipe(k)]:undefined);
  const bass=take.events?.["295"],flute=take.events?.["679"];
  const retire=bass&&flute&&bass.length<flute.length?flute.at(-2)!/take.rate:Infinity;
  function downAt(events:number[],frame:number) {
    let a=0,b=events.length;
    while(a<b){
      const j=(a+b)>>>1;
      if(events[j]!<=frame)a=j+1;else b=j;
    }
    return (a&1)!==0;
  }
  const ray=new T.Raycaster();
  const mount=canvas.parentElement!;
  const contacts=new Set<number>();
  const tapRadius=5;
  let dragButtons:number|undefined; // Touch gestures can span two pointers.
  let down: {x:number;y:number;id:number}|undefined;
  mount.addEventListener("pointerdown",e=>{
    if(e.target!==canvas){down=undefined;return;}
    // OrbitControls keeps pinch positions only for touch pointers. Admit
    // one mouse/pen or up to two fingers before it sees the event. The
    // page's primary touch may already be playing the keyboard.
    if(!contacts.size)dragButtons=e.pointerType==="touch"?undefined:e.buttons;
    else if(dragButtons!==undefined||e.pointerType!=="touch"||contacts.size===2){
      down=undefined;
      e.stopPropagation();
      return;
    }
    contacts.add(e.pointerId);
    down=bank.visible && contacts.size===1 && e.button===0?
      {x:e.clientX,y:e.clientY,id:e.pointerId}:undefined;
  },true);
  mount.addEventListener("pointercancel",e=>{
    if(e.target!==canvas)return;
    if(!contacts.delete(e.pointerId))e.stopPropagation();
    down=undefined;
  },true);
  mount.addEventListener("lostpointercapture",e=>{
    // Normal releases have already removed the contact. Unexpected
    // capture loss also needs to clear OrbitControls' document listeners.
    if(!contacts.has(e.pointerId))return;
    contacts.clear();down=undefined;
    orbit.disconnect();
    orbit.connect(canvas);
  });
  // OrbitControls listens on document during a drag. Keep key slides
  // and other pointers out of it, including in the page margins.
  const page=document.documentElement;
  page.addEventListener("pointermove",e=>{
    if(!contacts.size)return;
    if(!contacts.has(e.pointerId)){e.stopPropagation();return;}
    // With another button held, lifting the one that started the drag
    // is a move. Give the next press back to the keyboard even on WebKit.
    // lostpointercapture disconnects the old drag before the next event.
    if(dragButtons!==undefined&&!(e.buttons&dragButtons)){
      down=undefined;
      canvas.releasePointerCapture(e.pointerId);
      e.stopPropagation();
      return;
    }
    if(!down)return;
    // A second mouse button arrives as a move on the original pointer.
    // Keep tap jitter out of OrbitControls until a drag actually starts.
    if((dragButtons!==undefined&&e.buttons!==1)||Math.hypot(e.clientX-down.x,e.clientY-down.y)>tapRadius)
      down=undefined;
    else e.stopPropagation();
  });
  page.addEventListener("pointerup",e=>{
    if(!contacts.size)return;
    if(!contacts.delete(e.pointerId)){e.stopPropagation();return;}
    const tap=down;
    down=undefined;
    if(!bank.visible||!tap||tap.id!==e.pointerId||e.button!==0||
        Math.hypot(e.clientX-tap.x,e.clientY-tap.y)>tapRadius)return;
    // A pipe can be narrower than the tap tolerance. Aim at the initial
    // contact for both the ray and the enlarged stops.
    const rect=canvas.getBoundingClientRect();
    const x=tap.x-rect.left,y=tap.y-rect.top;
    camera.updateMatrixWorld();
    ray.setFromCamera(new T.Vector2(x/rect.width*2-1,1-2*y/rect.height),camera);
    if(view===6){
      // Widen a small porcelain face to a finger-sized target on phones.
      let nearest=-1,distance=20;
      knobs.forEach((knob,i)=>{
        const p=knob.position.clone();p.z+=.049;p.project(camera);
        const r=Math.hypot(rect.width*(1+p.x)/2-x,rect.height*(1-p.y)/2-y);
        if(Math.abs(p.z)<1&&r<distance){nearest=i;distance=r;}
      });
      const hit=ray.intersectObjects(knobs,true)[0];
      if(hit)nearest=knobs.findIndex(k=>k===hit.object.parent);
      if(nearest>=0)onStop(nearest);
      return;
    }
    if(currentLens==="organ"&&ray.intersectObject(plaque,true).length){
      home(view===10?0:10);return;
    }
    const hit=ray.intersectObjects(bodies,false)[0];
    if(hit?.face){
      const geometry=(hit.object as T.Mesh).geometry;
      const index=Math.floor(geometry.getAttribute("uv1").getX(hit.face.a)*pipes.length);
      if(index>=0&&index<pipes.length)onPick(index);
    }
  });
  const overlay=document.createElement("canvas");
  overlay.style.cssText="position:absolute;inset:0;width:100%;height:100%;pointer-events:none";
  canvas.after(overlay);
  const paint=document.createElement("canvas");
  paint.style.cssText="position:absolute;inset:0;width:100%;height:100%;visibility:hidden;pointer-events:none";
  overlay.after(paint);
  const pen=paint.getContext("2d")!;
  const output=overlay.getContext("2d")!;
  const point=new T.Vector3();
  // Transparent cutaway in signed mode. Project the actual axial
  // sample sites through the current camera, including roll and zoom.
  function pressures(read:(i:number,col:number)=>number,concert:boolean) {
    const w=overlay.width,h=overlay.height;
    pen.clearRect(0,0,w,h);
    camera.updateMatrixWorld();
    pipes.forEach(({x,y,z,l,r,position},i)=>{
      if(read(i,7)===0)return;
      const radius=r*h/(2*Math.tan(camera.fov*Math.PI/360)*camera.position.distanceTo(position));
      if(!concert){
        // Dark backing keeps a narrow column legible on polished metal.
        pen.globalAlpha=.82;pen.strokeStyle="#08151a";pen.lineCap="round";
        pen.lineWidth=Math.max(6,radius*1.64);
        pen.beginPath();
        for(const height of [y,y+l]){
          point.set(x,height,z).project(camera);
          if(Math.abs(point.z)<=1)pen.lineTo((point.x+1)*w/2,(1-point.y)*h/2);
        }
        pen.stroke();
      }
      for(let j=0;j<=16;j++){
        point.set(x,y+j*l/16,z).project(camera);
        if(Math.abs(point.z)>1)continue;
        const p=read(i,8+j);
        pen.fillStyle=p<0?"#379aff":"#ff5138";
        pen.globalAlpha=Math.min(1,concert?Math.abs(p)/250:Math.sqrt(Math.abs(p)/110));
        pen.beginPath();
        pen.arc((point.x+1)*w/2,(1-point.y)*h/2,Math.max(concert?1.5:2.4,radius*.76),0,2*Math.PI);
        pen.fill();
      }
    });
  }
  const controlsFor=()=>{
    const control=new OrbitControls(camera,canvas);
    // Another finger can switch views while the first is still down.
    control.addEventListener("change",()=>{down=undefined;dirty=true;wake();});
    return control;
  };
  const orbit=controlsFor();
  let renderer:Renderer;
  let resolve:(()=>void)|undefined;
  let busy=false, dirty=true, view=0, missed=false;
  function resize() {
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w||!h)return;
    camera.aspect=w/h;camera.updateProjectionMatrix();
    const ceiling=Math.min(Math.sqrt(4.2e6/(w*h)),4096/Math.max(w,h));
    const density=Math.min(T.MathUtils.clamp(devicePixelRatio,1,3),ceiling);
    const ratio=Math.min(Math.max(2,density),ceiling);
    if(resolve){
      choice.film.width=Math.round(w*density);
      choice.film.height=Math.round(h*density);
    }
    const scale=resolve?Math.min(Math.max(2.5,1.5*density),ceiling):ratio;
    renderer.setDrawingBufferSize(w,h,scale);
    overlay.width=paint.width=Math.round(w*ratio);
    overlay.height=paint.height=Math.round(h*ratio);
    dirty=true;wake();
  }
  function home(next=0,lens=currentLens) {
    currentLens=lens;
    view=next;
    canvas.dataset.framing=String(view);
    document.getElementById("maker")!.setAttribute("aria-pressed",String(view===10));
    if(view===10){
      orbit.target.copy(plaque.position);orbit.target.z+=.05;
      const dist=Math.max(.91,1.74/camera.aspect)/(2*Math.tan(camera.fov*Math.PI/360));
      camera.position.copy(orbit.target).add(new T.Vector3(.058,.084,1).multiplyScalar(dist));
      orbit.update();dirty=true;wake();return;
    }
    // Negative views follow a single lip. Use the same mouth coordinates
    // as the acoustic sources, including when a resize rebuilds the shot.
    if(view<0){
      const {x,y,z,r,l}=pipes[-view-1]!;
      const span=Math.min(l*.55,9*r);
      const distance=Math.max(.18,Math.max(span,7*r/camera.aspect)/(2*Math.tan(camera.fov*Math.PI/360)));
      orbit.target.set(x,y+span*.11,z+r);
      camera.position.copy(orbit.target).add(new T.Vector3(.13,.09,1).multiplyScalar(distance));
      orbit.update();dirty=true;wake();return;
    }
    const x=[0,1.75,-1.75,0,1.75,-1.75,0,0,0,1.75][view]!;
    const y=[2.29,2.52,2.59,3.45,1.73,1.73,.815,currentLens==="work"?.18:0,3.58,2.37][view]!;
    const span=[6.36,1.46,1.57,2.2,.72,.72,1.86,currentLens==="bore"?4.6:currentLens==="jet"?4.3:3.94,2.4,.72][view]!;
    const width=[9.55,2.34,2.34,8.53,1.54,1.54,2.30,
      currentLens==="air"?4.8:currentLens==="bore"?3.6:2.76,8.53,1.98][view]!;
    const dist=Math.max(span,width/camera.aspect)/(2*Math.tan(camera.fov*Math.PI/360));
    const z=view===6?.936:view===7?0:view>=4?.32:.11;
    const angle=view===6?.29:view===7?(currentLens==="jet"?.32:0):view===0?.134:.063;
    orbit.target.set(x,y,z);
    camera.position.set(x+dist*Math.sin(angle),y+dist*(view===6?.485:view===7?.012:.09),z+dist*Math.cos(angle));
    orbit.minDistance=.17;orbit.maxDistance=34;orbit.maxPolarAngle=2.45;
    orbit.minAzimuthAngle=-1.27;orbit.maxAzimuthAngle=1.27;
    orbit.update();dirty=true;wake();
  }
  function zoom(k:number){
    camera.position.sub(orbit.target).multiplyScalar(k).add(orbit.target);
    orbit.update();dirty=true;wake();
  }
  const studioShadow=shadow.clone();
  let fast:T.WebGLRenderer|undefined,native:GPU|undefined,film:(()=>void)|undefined;
  let submitting:Promise<void>|undefined,previousFrame:Promise<void>|undefined;
  function configure(r:Renderer){
    renderer=r;
    resolve=r===fast?undefined:film;
    keyLight.shadow=r===fast?shadow:studioShadow;
    camera.coordinateSystem=keyLight.shadow.camera.coordinateSystem=
      r===fast?T.WebGLCoordinateSystem:T.WebGPUCoordinateSystem;
    keyLight.shadow.camera.updateProjectionMatrix();
    renderer.shadowMap.enabled=true;
    renderer.shadowMap.type=T.PCFShadowMap;
    resize();
  }
  function fallback(reason:unknown) {
    console.warn("Organ WebGPU unavailable",reason);
    choice.unavailable();
    const old=native;
    native=film=previousFrame=undefined;
    old?.dispose();
    if(fast)configure(fast);
    else label.textContent="3D unavailable";
  }
  async function studio(){
    if(!gpu||!load)throw Error("No WebGPU");
    const [adapter,factory,three]=await Promise.all([gpu.requestAdapter(),load(),import("three/webgpu")]);
    if (!adapter) throw Error("No WebGPU adapter");
    const Render=factory.createWebGPURendererClass(three,{
      // Forward Studio keeps 4x coverage, adds reversed floating-point
      // depth, contact shading and soft shadows without temporal reprojection.
      firstAdapter:{gpu,adapter},visualPreset:"studio",forwardStudio:true,
      visualStaging:"none",autoIbl:"none",maxDraws:192,
    });
    const source=document.createElement("canvas");
    const r = native = new Render({canvas:source,antialias:true});
    r.toneMapping=T.ACESFilmicToneMapping;
    // Non-unit exposure locks the Studio meter even while a pipe lights up.
    r.toneMappingExposure=.94;
    await r.init();
    film=resolveFrame(r.backend.device,source,choice.film);
    r.onDeviceLost=info=>{if(native===r)fallback(info.message);};
    return r;
  }
  try{
    fast=new T.WebGLRenderer({canvas,antialias:true,powerPreference:"high-performance"});
    fast.toneMapping=T.ACESFilmicToneMapping;fast.toneMappingExposure=.94;
  }catch(e){if(!gpu||!load)throw e;}
  if(fast){
    configure(fast);
    choice.bind(async useStudio=>{
      try{
        if(!useStudio)await submitting;
        configure(useStudio?native??await studio():fast!);
      }catch(e){fallback(e);}
    });
    canvas.addEventListener("webglcontextrestored",()=>{if(renderer===fast)configure(fast);});
  }else configure(await studio());
  home(view);
  const monitor = new ResizeObserver(()=>{resize();home(view);});
  monitor.observe(canvas.parentElement!);
  function submit(present?:()=>void){
    const gpu=renderer as GPU;
    busy=true;
    submitting=gpu.renderAsync(scene,camera).then(()=>{
      if(renderer!==gpu)return;
      resolve?.();
      present?.();
      // Only one renderAsync can encode at a time. Let the GPU finish
      // the previous frame during this one, then wait for that older
      // fence before encoding another. At most two frames are in flight.
      const older=previousFrame;
      previousFrame=gpu.backend.device.queue.onSubmittedWorkDone().catch(error=>{
        if(renderer===gpu)fallback(error);
      });
      return older;
    }).catch(fallback).finally(()=>{
      busy=false;
      if(missed||dirty)wake();
      missed=false;
    });
  }
  let last=-1;
  function draw(t:number,reading:(i:number,col:number)=>number,field:boolean,pinned:number,
                selected:number,lens:Lens,row:number,mic:string,active:Pick<Take,"take"|"stock">,
                moment?:Display,pressed?:ReadonlySet<string>,liveRanks?:readonly number[]) {
    if(busy){missed=true;return;}
    const keysView=lens==="keys",supply=lens==="wind";
    if(currentLens!==lens){
      currentLens=lens;
      home(moment?7:keysView?6:0);
    }
    const frame=moment?.frame??Math.floor(t*100+1e-9);
    if(!dirty&&frame===last&&canvas.getAttribute("aria-busy")!=="true"){
      return;
    }
    const version=active.take;
    last=frame;dirty=false;
    lab.visible=!!moment;bank.visible=!moment;
    scene.background=moment?backdrop:theatre;
    // Keep the depth interval tight on the facade, but still allow
    // approaching an individual lip within a few centimetres.
    const distance=orbit.getDistance();
    camera.near=T.MathUtils.clamp(distance*.06,.012,1);
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
    pen.setTransform(1,0,0,1,0,0);pen.globalAlpha=1;
    pen.clearRect(0,0,overlay.width,overlay.height);
    const w=overlay.clientWidth,h=overlay.clientHeight;
    if(!w||!h)return;
    if(moment) {
      pen.scale(overlay.width/w,overlay.height/h);
      study(moment)(moment,pen,camera);
    } else {
      const pixels=resolve?choice.film.height:canvas.height;
      setPolish(active.stock==="gold",pixels/(2*distance*Math.tan(camera.fov*Math.PI/360)));
      keyboard.clear();
      const pulled=liveRanks??soundingRanks(mic);
      knobs.forEach((knob,i)=>{
        knob.position.z=(!pulled||pulled.includes(i)) && (i!==2||t<retire) ? .978 : .905;
      });
      const best=[-1,-1,-1], power=[0,0,0];
      pipes.forEach((_,i)=>{
        const k=take.keys[i]!, amp=supply?1000*reading(i,2):reading(i,7),d=divisions[i]!;
        const events=live[i];
        if(pressed?pressed.has(k):events&&downAt(events,t*take.rate))keyboard.add(k);
        illuminate(i,ink[d]!,(supply?Math.min(1.9,amp*2):field?0:Math.min(1.9,amp/74))+(pinned===i?.48:0));
        if(Math.floor(+k/384)===(row===2&&d!==0?0:row)&&amp>power[d]!){power[d]=amp;best[d]=i;}
      });
      upload();
      keys.forEach(k=>k.press(keyboard.has(k.key)));
      if(field&&!keysView&&!supply&&view!==10)pressures(reading,!pressed);
      pen.globalAlpha=1;
      pen.scale(overlay.width/w,overlay.height/h);
      if(!keysView&&view!==10){
        if(supply){
          // Schematic key-to-mouth connections. Both endpoints belong to
          // the assembly. Only the solved wind demand sets ribbon width.
          pen.save();
          pipes.forEach(({x,y,z,r},i)=>{
            const q=1000*reading(i,2),from=origins[i];
            if(!from||q<=0)return;
            point.copy(from).project(camera);
            if(Math.abs(point.z)>1)return;
            const a=w*(1+point.x)/2,b=h*(1-point.y)/2;
            point.set(x,y,z+r).project(camera);
            if(Math.abs(point.z)>1)return;
            const u=w*(1+point.x)/2,v=h*(1-point.y)/2;
            pen.strokeStyle=pen.fillStyle=colours[divisions[i]!]!;
            pen.beginPath();pen.moveTo(a,b);
            pen.bezierCurveTo(a,b+(v-b)*.7,u,b+(v-b)*.3,u,v);
            pen.lineWidth=.75+q*4;pen.globalAlpha=.81;pen.stroke();
            pen.globalAlpha=1;
            pen.beginPath();pen.arc(u,v,2+q*2,0,2*Math.PI);pen.fill();
          });
          pen.restore();
        }else if(!field){
          // Project a halo on the speaking mouths. Area and intensity
          // follow the recorded bore pressure, including its decay.
          pipes.forEach(({x,y,z,r},i)=>{
            const p=reading(i,7);
            if(p<.5)return;
            point.set(x,y,z+r).project(camera);
            if(Math.abs(point.z)>1)return;
            const u=w*(1+point.x)/2,v=h*(1-point.y)/2;
            const a=Math.min(1,Math.sqrt(p/145)),rad=(.012+.042*a)*h;
            const ink=colours[Math.floor(+take.keys[i]!/128)%3]!;
            const glow=pen.createRadialGradient(u,v,1,u,v,rad);
            glow.addColorStop(0,"#fffde8");glow.addColorStop(.24,ink);glow.addColorStop(1,ink+"00");
            pen.fillStyle=glow;pen.globalAlpha=.36+.62*a;
            pen.fillRect(u-rad,v-rad,rad*2,rad*2);
          });
          pen.globalAlpha=1;
        }
        const drawTag=(i:number,d:number,y:number,right:boolean)=>{
          if(i<0)return;
          const {x,z,l,r,y:base}=pipes[i]!;
          point.set(x,view<0?base:base+l*.37,z+r).project(camera);
          const k=take.keys[i]!;
          const label=(pinned===i?"Pinned ":["Right ","Left ","Pedal "][d]!)+stops[Math.floor(+k/128)]!+" · "+pitch(k);
          const detail=supply?(1000*reading(i,2)).toFixed(2)+" L/s":Math.round(reading(i,7))+" Pa RMS";
          leader(pen,point,right?w-12:12,y,label,detail,colours[d]!,right);
        };
        if(pinned>=0||view!==0)drawTag(selected,Math.floor(+take.keys[selected]!/128)%3,h*.22,false);
        else if(w>525){
          drawTag(best[0]!,0,h*.18,true);
          drawTag(best[1]!,1,h*.23,false);
          const bass=best[2]!;
          if(bass>=0)drawTag(bass,2,h*.55,pipes[bass]!.x>=0);
        }
      }else if(keysView){
        if(pulled){
          for(const i of pulled){
            point.copy(knobs[i]!.position);point.z+=.05;point.project(camera);
            pen.strokeStyle=colours[i%3]!;pen.lineWidth=2;
            pen.beginPath();
            pen.arc(w*(1+point.x)/2,h*(1-point.y)/2,Math.min(24,h*.032),0,Math.PI*2);pen.stroke();
          }
        }
        for(let d=0;d<3;d++){
          const stroke=keys.find(k=>k.division===d&&keyboard.has(k.key));
          if(stroke)drawTagForKey(stroke.position,d,stroke.key);
        }
      }
      function drawTagForKey(x:T.Vector3,d:number,k:string){
        const right=d===0;
        const heights=w<500?[.02,.442,.685]:[.12,.28,.68];
        leader(pen,point.copy(x).project(camera),right?w-12:12,h*heights[d]!,
          ["Upper","Lower","Pedal"][d]!,pitch(k)+" down",colours[d]!,right);
      }
    }
    // Commit the leader lines and the corresponding GPU image together.
    // Pipeline creation on the first frame of a new lens can be slow.
    const present=()=>{
      if(canvas.dataset.take!==version||canvas.dataset.lens!==lens||
          overlay.clientWidth!==w||overlay.clientHeight!==h){dirty=true;return;}
      output.clearRect(0,0,overlay.width,overlay.height);
      output.drawImage(paint,0,0);
      canvas.dataset.ready=lens;
      canvas.dataset.shown=version;
      if(moment?.live){
        canvas.dataset.tick=String(frame);
        canvas.dataset.pipe=moment.episode.key;
      }else{
        delete canvas.dataset.tick;
        delete canvas.dataset.pipe;
      }
      choice.show(renderer!==fast);
      const title=renderer===fast?"WebGL 2 · Fast":studioLabel;
      if(label.textContent!==title)label.textContent=title;
      if(canvas.getAttribute("aria-busy")!=="false")canvas.setAttribute("aria-busy","false");
    };
    if ("renderAsync" in renderer) {
      submit(present);
    } else {renderer.render(scene,camera);present();}
  }
  return {draw,home,zoom,maker(lens=currentLens){home(view===10?0:10,lens);},
    reset(){home(view);},refresh(){dirty=true;wake();},
    framePipe(i:number,lens=currentLens){home(-1-i,lens);},
    follow(i:number){if(view<0)home(i<0?0:-1-i);}};
}
