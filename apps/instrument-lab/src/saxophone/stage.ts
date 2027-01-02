import * as T from "three";
import {film, recitalRenderer} from "../recitalRenderer";
import {pinch} from "../handling";
import {axis,rad,clamp,ports,digits} from "./card";
import {buildInstrument} from "./instrument";
import {atelier} from "./finish";

type Studio={
  backend:{device:GPUDevice};init():Promise<void>;renderAsync(scene:T.Scene,camera:T.Camera):Promise<void>;
  setDrawingBufferSize(w:number,h:number,dpr:number):void;onDeviceLost:(error:unknown)=>void;
  shadowMap:{enabled:boolean;type:number};toneMappingExposure:number;dispose():void;
  info:{f3d:{idle?:{converged:boolean}}};
};
type Factory={createWebGPURendererClass(three:typeof import("three/webgpu"),options:object):
  new (options:T.WebGLRendererParameters)=>Studio};
const [nativeRenderer]=Object.values(import.meta.glob<Factory>("../../../../../franken_threed/tools/ingest/three_renderer.mjs"));

const frames={
  portrait:[98,-235,0,534,32,17,5],
  head:[42,-28,0,117,12,-14,-12],
  tip:[-.46,-3.92,0,14,-72,25,-8],
  neck:[72,-100,0,244,-42,11,-8],
  upper:[86,-199,0,188,48,14,7],
  lower:[103,-339,0,172,38,17,4],
  bell:[153,-347,0,249,34,26,0],
  bow:[117,-414,0,153,32,-15,5],
  hands:[96,-285,0,360,46,25,-10],
  leftHand:[89,-224,-29,201,119,31,10],
  rightHand:[98,-356,26,201,38,23,-8],
  octave:[56,-171,-9,148,-106,12,7],
  body:[-20,-178,0,842,51,9,0],
  mouth:[-32,3,0,124,0,0,0],
  chest:[-59,-279,0,557,46,7,0]
} as const;
export type Frame=keyof typeof frames;
export type Study="hands"|"leftHand"|"rightHand"|"octave"|"body"|"mouth"|"chest";

export function stage(canvas:HTMLCanvasElement,label:HTMLElement,wake:()=>void,select:(id:number)=>void){
  const scene=new T.Scene(),model=buildInstrument(),camera=new T.PerspectiveCamera(29,1,.01,5);
  model.group.scale.setScalar(.001);
  scene.add(model.group);
  const soft=new T.DirectionalLight(0xffedce,2.22);
  const cool=new T.DirectionalLight(0xa8e6ff,2.23);
  const fill=new T.DirectionalLight(0xfff2e8,.88);
  const target=new T.Vector3(.1,-.23,0);
  for(const light of [soft,cool,fill]){
    scene.add(light,light.target);light.target.position.copy(target);
  }
  soft.position.set(-.29,.2,.34);
  cool.position.set(.67,.31,-.35);
  fill.position.set(.32,-.4,.4);
  const top=new T.HemisphereLight(0xfff5ee,0xbc8376,.38);scene.add(top);
  soft.castShadow=true;
  Object.assign(soft.shadow.camera,{left:-.28,right:.28,top:.28,bottom:-.28,near:.15,far:1.21});
  soft.shadow.camera.updateProjectionMatrix();
  soft.shadow.mapSize.set(1536,1536);
  soft.shadow.bias=-.000055;soft.shadow.normalBias=.00024;
  const studio="FrankenThreeD · WebGPU",fast="WebGL 2 · Fast";
  const choice=recitalRenderer(canvas,label,!!(navigator.gpu&&nativeRenderer),studio);
  let gl:T.WebGLRenderer|undefined,native:Studio|undefined,active=false,pending=false,resolve:ReturnType<typeof film>|undefined;
  let dirty=true,still=0,sized="",lost=false,animated=false;
  const shadows=[soft.shadow,soft.shadow.clone()] as const;
  let env:ReturnType<typeof atelier>|undefined;
  const refresh=()=>{dirty=true;still=0;wake();};
  function activate(gpu:boolean){
    active=gpu;sized="";
    soft.shadow=shadows[+gpu as 0|1];
    camera.coordinateSystem=soft.shadow.camera.coordinateSystem=gpu?T.WebGPUCoordinateSystem:T.WebGLCoordinateSystem;
    soft.shadow.camera.updateProjectionMatrix();
    scene.environment=gpu?null:(env??=atelier());
    scene.environmentIntensity=gpu?1:.55;
    label.textContent=gpu?"Exposing…":fast;
    refresh();
  }
  function failed(error:unknown){
    const before=native;
    native=undefined;resolve=undefined;
    console.warn("FrankenThreeD could not draw this frame",error);
    choice.unavailable();label.dataset.fallback="true";
    if(gl)activate(false);else label.textContent="3D unavailable";
    before?.dispose();
  }
  async function startGPU(){
    if(!nativeRenderer||!navigator.gpu)throw Error("WebGPU unavailable");
    const [adapter,renderer,three]=await Promise.all([navigator.gpu.requestAdapter(),nativeRenderer(),import("three/webgpu")]);
    if(!adapter)throw Error("No WebGPU adapter");
    const GPU=renderer.createWebGPURendererClass(three,{
      firstAdapter:{gpu:navigator.gpu,adapter},visualPreset:"cinematic",visualStaging:"none",agxLook:"punchy",
      autoIbl:"studio-softbox",renderScale:1,maxDraws:512,idleRefine:true,idleMaxSamples:16
    });
    const source=document.createElement("canvas");
    const engine=native=new GPU({canvas:source,alpha:true,antialias:true});
    engine.toneMappingExposure=1.06;
    await engine.init();
    resolve=film(engine.backend.device,source,choice.film);
    engine.shadowMap.enabled=true;engine.shadowMap.type=T.PCFShadowMap;
    engine.onDeviceLost=e=>{if(native===engine)failed(e);};
  }
  try{
    gl=new T.WebGLRenderer({canvas,alpha:true,antialias:true,powerPreference:"high-performance"});
    gl.shadowMap.enabled=true;gl.shadowMap.type=T.PCFShadowMap;
    gl.toneMapping=T.ACESFilmicToneMapping;gl.toneMappingExposure=.68;
    canvas.addEventListener("webglcontextlost",e=>{e.preventDefault();lost=true;if(!active)label.textContent="Restoring graphics…";});
    canvas.addEventListener("webglcontextrestored",()=>{lost=false;if(!active)activate(false);});
    activate(false);
  }catch(e){void startGPU().then(()=>activate(true),failed);}
  if(gl)choice.bind(async gpu=>{
    try{if(gpu&&!native)await startGPU();activate(gpu);}
    catch(e){failed(e);}
  });
  const aim=new T.Vector3(),side=new T.Vector3(),vertical=new T.Vector3();
  let span=500,yaw=0,pitch=0,roll=0,zoom=1,dx=0,dy=0;
  function frame(name:Frame){
    const [x,y,z,h,a,b,c]=frames[name];
    aim.set(x,y,z).multiplyScalar(.001);
    span=h;yaw=a*rad;pitch=b*rad;roll=c*rad;zoom=1;dx=0;dy=0;refresh();
  }
  frame("portrait");
  type Player=ReturnType<typeof import("./player").musician>;
  let player:Player|undefined,study:Study|undefined,section=false;
  let loading=false,serial=0;
  const showBody=()=>study==="body"||study==="mouth"||study==="chest";
  function musician(angle:Study|undefined,inside:boolean){
    if(angle&&angle===study&&inside!==section&&player&&!loading){
      section=inside;refresh();return;
    }
    study=angle;section=inside;
    const id=++serial;
    if(!angle){
      if(player)player.root.visible=false;
      loading=false;refresh();return;
    }
    frame(angle);
    loading=true;
    void import("./player").then(async({musician})=>{
      if(id!==serial)return;
      if(!player){
        player=musician(model);
        model.group.add(player.root);
      }
      if(showBody())await player.assemble();
      if(id!==serial)return;
      player.root.visible=true;
      loading=false;refresh();
    }).catch(e=>{
      console.warn("Could not prepare player anatomy",e);
      if(id===serial){loading=false;study=undefined;refresh();}
    });
  }
  function playerState(){
    return loading?"Preparing anatomy…":!study?"Anatomy unavailable":"";
  }
  let height=span;
  function move(k:number,x:number,y:number){
    zoom=clamp(zoom*k,.6,12);
    dx-=x*height/Math.max(1,canvas.clientHeight);
    dy+=y*height/Math.max(1,canvas.clientHeight);refresh();
  }
  let drag:{x:number;y:number;moved:number;pan:boolean}|undefined;
  const pair=pinch(canvas,move);
  canvas.addEventListener("pointerdown",e=>{
    canvas.setPointerCapture(e.pointerId);
    drag={x:e.clientX,y:e.clientY,moved:0,pan:e.shiftKey||e.button!==0};
  });
  canvas.addEventListener("contextmenu",e=>e.preventDefault());
  canvas.addEventListener("pointermove",e=>{
    if(!drag)return;
    const x=e.clientX-drag.x,y=e.clientY-drag.y;
    drag.moved+=Math.abs(x)+Math.abs(y);
    drag.x=e.clientX;drag.y=e.clientY;
    if(pair())return;
    if(drag.pan){move(1,x,y);return;}
    yaw-=x*.008;pitch=clamp(pitch+y*.008,-1.52,1.52);refresh();
  });
  canvas.addEventListener("lostpointercapture",()=>{drag=undefined;});
  canvas.addEventListener("wheel",e=>{e.preventDefault();move(Math.exp(-clamp(e.deltaY*.0015,-.5,.5)),0,0);},{passive:false});
  const projection=new T.Vector3();
  function project(p:T.Vector3){
    const c=projection.copy(p).multiplyScalar(.001).project(camera);
    return {x:(.5+c.x*.5)*canvas.clientWidth,y:(.5-c.y*.5)*canvas.clientHeight,z:c.z};
  }
  canvas.addEventListener("pointerup",e=>{
    if(!drag||drag.moved>6||pair())return;
    const rect=canvas.getBoundingClientRect();
    let near=28,best=-1;
    for(const p of ports){
      const digit=digits.indexOf(p.id);
      if(study&&digit===-1)continue;
      const q=project(study?model.buttons[digit]!.at:model.touches[p.id]!);
      const d=Math.hypot(q.x+rect.x-e.clientX,q.y+rect.y-e.clientY);
      if(q.z>=-1&&q.z<=1&&d<near){near=d;best=p.id;}
    }
    if(best>=0)select(best);
  });
  new ResizeObserver(refresh).observe(canvas);
  function resize(){
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w||!h)return false;
    const tag=[w,h,devicePixelRatio,animated].join("/");
    if(tag!==sized){
      const dpr=Math.min(Math.sqrt((animated?1640000:3620000)/(w*h)),Math.max(animated?1.52:2.1,devicePixelRatio));
      if(active){
        choice.film.width=w*Math.min(devicePixelRatio,2);
        choice.film.height=h*Math.min(devicePixelRatio,2);
        native!.setDrawingBufferSize(w,h,dpr);
      }else gl!.setDrawingBufferSize(w,h,dpr);
      sized=tag;
    }
    camera.aspect=w/h;
    height=span/zoom*Math.max(1,.51/camera.aspect);
    const distance=height*.0005/Math.tan(camera.fov*rad/2);
    const dir=new T.Vector3(Math.sin(yaw)*Math.cos(pitch),Math.sin(pitch),Math.cos(yaw)*Math.cos(pitch));
    vertical.set(-Math.sin(roll),Math.cos(roll),0);
    side.crossVectors(vertical,dir).normalize();vertical.crossVectors(dir,side);
    const center=aim.clone().addScaledVector(side,dx*.001).addScaledVector(vertical,dy*.001);
    camera.up.copy(vertical);camera.position.copy(center).addScaledVector(dir,distance);
    camera.near=Math.max(.002,distance-.71);camera.far=distance+.74;
    camera.lookAt(center);camera.updateProjectionMatrix();camera.updateMatrixWorld();
    return true;
  }
  let gold=false;
  function draw(row:Float32Array,gap:number,foil:boolean,running:boolean){
    if(pending){dirty=true;return;}
    if(!dirty&&!running&&animated===running)return;
    if(!active&&(!gl||lost))return;
    animated=running;
    if(!resize())return;
    dirty=false;
    if(foil!==gold){model.material(foil);gold=foil;}
    model.pose(row,gap);
    if(player&&study&&!loading){
      try{player.pose(row,section,showBody());}
      catch(e){
        console.warn("Cannot display the player at this pose",e);
        player.root.visible=false;study=undefined;
      }
    }
    if(active&&native){
      const dev=native;
      pending=true;
      void dev.renderAsync(scene,camera).then(()=>{
        if(active&&native===dev){
          resolve?.("single");choice.show(true);label.textContent=studio;
          if(!running&&still++<16&&!dev.info.f3d.idle?.converged)dirty=true;
        }
      }).catch(failed).finally(()=>{pending=false;if(dirty)wake();});
    }else{
      gl!.render(scene,camera);choice.show(false);
    }
  }
  return {frame,move,draw,refresh,model,project,axis,scene,camera,musician,playerState};
}
