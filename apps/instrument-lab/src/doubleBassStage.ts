import * as T from "three";
import { Vector3 as V } from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { celloStudio, celloWebGL, celloFilm, loadRenderer, type Cinematic } from "./celloStage";
import { recitalRenderer, stillSamples } from "./recitalRenderer";
import { hallStage } from "./hallStage";
import { breath } from "./luthier";
import { focusPass, joints, player } from "./doubleBassPlayer";
import { instrument } from "./doubleBassModel";
import type { Layer } from "./celloHands";
import type { Frame, Take } from "./doubleBassRecital";

export type Lens="full"|"body"|"scroll"|"fingers"|"frog"|"bridge"|"back"|"cut"|"contact"|"badge"|"above"|"waves"|"table"|"power"|"pluck";
export const lenses:Record<Lens,[height:number, target:V, direction:V]>={
  full:[2.39,new V(0,-.108,-.07),new V(-.26,.025,1)],
  body:[1.47,new V(0,-.319,0),new V(-.282,-.245,1)],
  scroll:[.405,new V(0,.83,-.093),new V(-1,.22,.71)],
  fingers:[.251,new V(),new V(-1.05,-.41,1)],
  frog:[.23,new V(),new V(.32,-.51,1)],
  bridge:[.254,new V(0,-.34,.093),new V(0,-1,.24)],
  back:[1.49,new V(0,-.337,-.11),new V(.2,.05,-1)],
  cut:[1.414,new V(0,-.331,-.11),new V(.37,-.08,1)],
  contact:[.232,new V(0,-.283,.16),new V(-.17,-.51,1)],
  badge:[.116,new V(0,-.58,.114),new V(.16,-.36,1)],
  table:[1.54,new V(0,-.358,0),new V(-.42,.03,1)],
  power:[1.49,new V(.02,-.27,.04),new V(-.23,.04,1)],
  pluck:[.265,new V(0,-.19,.161),new V(-.65,.25,1)],
  waves:[5.73,new V(0,-.23,2.26),new V(0,1,.68)],
  above:[5.78,new V(0,-.23,2.43),new V(0,1,.00001)]
};

export async function stage(canvas:HTMLCanvasElement,label:HTMLElement,body:Take,initial:Frame,
                            warn:(reason:unknown)=>void){
  const api=navigator.gpu;
  const filmName="FrankenThreeD · WebGPU";
  const choice=recitalRenderer(canvas,label,!!(api&&loadRenderer),filmName);
  const {scene,cello:root,key,studio,polished}=celloStudio(body.gold);
  const camera=new T.PerspectiveCamera(32,1,.016,Math.hypot(...body.hall.size));
  const control=new OrbitControls(camera,canvas);
  const focus=2.65;
  const air=()=>lens==="waves"||lens==="above";
  const centre=()=>air()?9.4:focus;
  control.minDistance=.22;
  control.maxDistance=focus*4;
  control.zoomSpeed=.78;
  control.rotateSpeed=.66;
  const hall=hallStage(body.hall);
  scene.add(hall);
  Object.assign(key.shadow.camera,{top:1.19,bottom:-1.19,left:-1.08,right:1.08});
  key.shadow.camera.updateProjectionMatrix();
  const glShadow=key.shadow,nativeShadow=glShadow.clone();
  const model=await instrument(root,body);
  await breath();
  const drawPlayer=player(root,body);
  await breath();

  let strung=joints(body),frame=initial,pose=strung(frame),pending:Frame|undefined;
  let lens:Lens="body",layer:Layer="skin",cast=false,running=false;
  let w=1,h=1,dpr=1;
  let annotate:((frame:Frame)=>void)|undefined;
  let resize=true,queued=false,busy=true,request=0,settle=0;
  let fast:T.WebGLRenderer|undefined,studioMode:Cinematic|undefined,renderer:T.WebGLRenderer|Cinematic;
  const landmark=new V();
  function subject(){
    if(lens==="pluck")return focusPass(body,frame,lenses.pluck[1]);
    if(lens==="fingers")return pose.left.digits[1]!.origin.clone().lerp(pose.left.digits[2]!.origin,.5)
      .addScaledVector(pose.along,-(frame.gesture?.roll??0)).addScaledVector(pose.up,-.025);
    if(lens==="frog")return pose.frog.clone().addScaledVector(pose.out,.026).addScaledVector(pose.stick,.016)
      .add(new V(0,.035,0));
    return lenses[lens][1];
  }
  function view(next:Lens){
    lens=next;
    model.openBody(lens==="cut");
    control.target.copy(subject());
    landmark.copy(control.target);
    camera.position.copy(lenses[lens][2]).setLength(centre()).add(control.target);
    control.update();
    resize=true;
    schedule();
  }
  function dimensions(target:T.WebGLRenderer|Cinematic){
    w=Math.max(1,canvas.clientWidth);h=Math.max(1,canvas.clientHeight);
    const height=lenses[lens][0]*Math.max(1,(air()?1.73:lens==="full"?.51:lens==="body"?.73:.9)*h/w);
    camera.fov=T.MathUtils.radToDeg(2*Math.atan(height/(2*centre())));
    camera.aspect=w/h;
    key.shadow=target===fast?glShadow:nativeShadow;
    camera.coordinateSystem=key.shadow.camera.coordinateSystem=target===fast?T.WebGLCoordinateSystem:T.WebGPUCoordinateSystem;
    key.shadow.camera.updateProjectionMatrix();
    camera.updateProjectionMatrix();
    target.shadowMap.enabled=true;
    target.shadowMap.type=T.PCFShadowMap;
    dpr=Math.min(Math.max(1.65,Math.min(3,devicePixelRatio)),Math.sqrt(2830000/(w*h)));
    target.setDrawingBufferSize(w,h,dpr);
    resize=false;
  }
  function prepare(){
    if(pending){
      frame=pending;
      pending=undefined;
      pose=strung(frame);
      if(lens==="fingers"||lens==="frog"||lens==="pluck"){
        const point=subject(),delta=point.clone().sub(landmark);
        camera.position.add(delta);
        control.target.add(delta);
        landmark.copy(point);
      }
    }
    const span=2*camera.position.distanceTo(control.target)*Math.tan(camera.fov*Math.PI/360);
    model.perform(frame,pose,span/(h*dpr));
    const visible=cast&&lens!=="cut"&&lens!=="back"&&lens!=="badge"&&lens!=="bridge";
    drawPlayer(visible?pose:undefined,layer,span>.36||camera.position.z>-.12);
    hall.visible=camera.position.y>body.pin[1]+.01&&!["table","power","cut","waves","above","bridge"].includes(lens);
  }
  async function cinematic(){
    if(studioMode)return studioMode;
    const next=studioMode=await celloFilm(choice.film,api,focus,15,50);
    next.onDeviceLost=info=>{if(next===studioMode)recover(info.message);};
    return next;
  }
  function recover(reason:unknown){
    const failed=studioMode;
    studioMode=undefined;
    choice.unavailable();
    if(!fast)return warn(reason);
    renderer=fast;
    resize=true;
    schedule();
    failed?.dispose();
    console.warn("WebGPU unavailable",reason);
  }
  async function draw(pass=0){
    const target=renderer;
    if(resize)dimensions(target);
    if(!pass)prepare();
    if("expose" in target){
      await target.expose(scene,camera,pass);
      if(target===renderer)target.present(w,h,pass,running);
    }else if(!target.getContext().isContextLost())target.render(scene,camera);
    if(target!==renderer)return;
    if(!pass)annotate?.(frame);
    choice.show(target!==fast);
    const mode=target===fast?"WebGL 2":filmName;
    if(label.textContent!==mode)label.textContent=mode;
    canvas.dataset.renderer=mode;
  }
  let exposure=0;
  function schedule(pass=0){
    clearTimeout(settle);
    if(busy){queued=true;return;}
    exposure=pass;
    if(request)return;
    request=requestAnimationFrame(async()=>{
      busy=true;
      request=0;
      queued=false;
      const n=exposure,previous=renderer;
      try{await draw(n);}
      catch(error){
        if(previous===studioMode)recover(error);
        else warn(error);
      }finally{
        busy=false;
        if(queued)schedule();
        else if(!running&&renderer===studioMode&&n+1<stillSamples&&!document.hidden){
          settle=window.setTimeout(()=>schedule(n+1),n?30:150);
        }
      }
    });
  }
  view("body");
  try{renderer=fast=celloWebGL(canvas);}
  catch(e){
    if(!api||!loadRenderer)throw e;
    renderer=await cinematic();
  }
  dimensions(renderer);
  prepare();
  if(fast){
    canvas.addEventListener("webglcontextlost",e=>e.preventDefault());
    canvas.addEventListener("webglcontextrestored",()=>{resize=true;schedule();});
    choice.bind(async enable=>{
      try{renderer=enable?await cinematic():fast!;resize=true;schedule();}
      catch(error){recover(error);}
    });
    // Build the persistent skin meshes once, while the shaders are in
    // flight. The first move into Player can then pose them like any
    // other frame, even if the piece is already sounding.
    const compiling=fast.compileAsync(scene,camera);
    await breath();
    drawPlayer(pose,"skin",true);
    drawPlayer(undefined,layer,false);
    await compiling;
  }
  await draw();
  busy=false;
  control.addEventListener("change",()=>schedule());
  new ResizeObserver(()=>{resize=true;schedule();}).observe(canvas);
  return {
    view,model,scene,camera,root,control,
    overlay(draw:(frame:Frame)=>void){annotate=draw;},
    get lens(){return lens;},
    get pose(){return pose;},
    get drawCalls(){return fast?.info.render.calls;},
    setCast(on:boolean,style:Layer){
      cast=on;layer=style;schedule();
    },
    zoom(amount:number){
      camera.position.sub(control.target).multiplyScalar(amount).add(control.target);
      control.update();
    },
    material(next:Take){
      body=next;
      strung=joints(next);
      scene.environment=next.gold?polished:studio;
      model.finish(next);
      schedule();
    },
    move(snapshot:Frame,playing:boolean){
      running=playing;pending=snapshot;schedule();
    },
    redraw(){schedule();}
  };
}
export type Stage=Awaited<ReturnType<typeof stage>>;
