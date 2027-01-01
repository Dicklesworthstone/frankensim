import * as T from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { fluteModel, type Hands } from './fluteModel';
import { contactForce } from './windContacts.ts';
import adult from '../../../data/anatomy/human/airway.json' with {type:'json'};
import { pressureRelief, platePair, magnification, plateMode, type Covers } from './fluteSection';
import type { Radiation } from './flutePlots';
import { defocus, recitalStage } from './luthier';
import { diaphragmEdge } from './windAnatomy';
import { film as resolveFilm, punchyAgx, recitalRenderer } from './recitalRenderer';
import type { Exposure, FluteGeometry } from './fluteTrace';

// Match the WebGPU softbox rig on WebGL with a linear HDR panorama.
function atelier(){
  const width=1024,height=512,texels=new Uint16Array(4*width*height);
  // The soft boxes are separable. Evaluate the same light profiles at
  // full resolution without millions of exponentiations on first paint.
  const box=(size:number,centre:number,radius:number)=>
    Float64Array.from({length:size},(_,i)=>Math.exp(-((Math.abs(i/size-centre)/radius)**8)));
  const a=box(width,.72,.21),b=box(width,.23,.2),f=box(width,.2,.15),g=box(width,.77,.24);
  const A=box(height,.75,.038),B=box(height,.31,.019),F=box(height,.6,.18),G=box(height,.42,.015);
  // Two vertical strip lights for the cylindrical risers and a long
  // grazing reflection around the rolled keys. Keep these in the HDR
  // environment so the native probe and still passes see the same room.
  const key=box(width,.38,.032),rim=box(width,.87,.023),strip=box(height,.50,.32);
  const edge=box(height,.875,.016);
  const horizon=Float64Array.from({length:height},(_,j)=>.022+.22*j/height+.11*Math.cos(34*j/height));
  const ripple=Float64Array.from({length:width},(_,i)=>.07*Math.sin(15*i/width));
  const half=(v:number)=>T.DataUtils.toHalfFloat(Math.max(.006,v));
  for(let y=0;y<height;y++)for(let x=0;x<width;x++){
    const amber=a[x]!*A[y]!*5+b[x]!*B[y]!*4+strip[y]!*key[x]!*3.8;
    const blue=f[x]!*F[y]!*2.2+g[x]!*G[y]!*2+strip[y]!*rim[x]!*5+edge[y]!*1.6;
    // Keep dark bands between the softboxes. Silver reflects the
    // room at grazing angles, including the gaps between the keys.
    const soft=.27*(horizon[y]!+ripple[x]!),i=4*(y*width+x);
    texels[i]=half(soft+amber+blue*.36);
    texels[i+1]=half(soft+amber*.76+blue*.58);
    texels[i+2]=half(soft*1.2+amber*.54+blue*.78);
    texels[i+3]=0x3c00;
  }
  const tex=new T.DataTexture(texels,width,height,T.RGBAFormat,T.HalfFloatType);
  tex.mapping=T.EquirectangularReflectionMapping;
  tex.magFilter=tex.minFilter=T.LinearFilter;
  tex.colorSpace=T.LinearSRGBColorSpace;
  tex.needsUpdate=true;
  return tex;
}

type Surface={
  backend:{device:GPUDevice};
  setDrawingBufferSize(w:number,h:number,dpr:number):void;
  setRenderScale(scale:number):number;
  getRenderScale():number;
  shadowMap:T.WebGLRenderer['shadowMap'];
  renderAsync(scene:T.Scene,camera:T.Camera):Promise<void>;
  init():Promise<void>;
  info:{f3d:{idle?:{reason:string;samples:number};visualPreset?:{
    gi?:{capturedProbes:number;probeCount:number};depthFormat?:string;shaderF16?:boolean;
    governor?:{active:boolean};
  }}};
  dispose():void;
  onDeviceLost:(info:{message:string})=>void;
};
type Module={
  createWebGPURendererClass(api:typeof import('three/webgpu'),opts:Record<string,unknown>):
    new (options:T.WebGLRendererParameters)=>Surface;
};
export type Shot={phase:number;from:number;to:number};
const [rendererFactory]=Object.values(import.meta.glob<Module>('../../../../franken_threed/tools/ingest/three_renderer.mjs'));
export async function stage(root:HTMLElement,meta:FluteGeometry,initial:Exposure){
  const api=(navigator as Navigator & {gpu?:{requestAdapter():Promise<unknown>}}).gpu;
  const scene=new T.Scene();
  const camera=new T.PerspectiveCamera(29,1,.001,24);
  // Keep submillimetre joints distinct at recital distance without
  // clipping the lip plate when orbiting a few millimetres from the cut.
  const focusPoint=new T.Vector3();
  function depthRange(){
    const distance=camera.position.distanceTo(shot?focusPoint:controls?.target??focusPoint);
    const near=T.MathUtils.clamp(distance*.065,.0001,.16);
    if(camera.near!==near){
      camera.near=near;
      camera.updateProjectionMatrix();
    }
  }
  // The studio lifts the hall's dim walls. WebGL's tone curve takes them to
  // black, so there the painted walls bypass it.
  function lightHall(){
    salon.traverse(p=>{
      if(!(p instanceof T.Mesh)||!p.material.isMeshBasicMaterial)return;
      p.material.toneMapped=!!gpu;
      if(gpu)p.material.color.setRGB(.41,.47,.58);
      else p.material.color.setRGB(1.8,2.1,3);
    });
  }
  const model=fluteModel(meta);
  const salon=recitalStage({size:[11.6,16.7,7.8],source:[4.8,4.6,1.56]});
  salon.rotation.y=.30;
  salon.traverse(obj=>{
    if(!(obj instanceof T.Mesh))return;
    if(!obj.material.isMeshBasicMaterial)obj.material.color.setRGB(.08,.13,.19);
    // A CanvasTexture is potentially live and blocks idle accumulation.
    // Both room paintings are finished. Freeze the original sRGB texels
    // once per shared material, including orientation and mip filtering.
    const paint=obj.material.map;
    if(paint instanceof T.CanvasTexture){
      const bitmap=paint.image as HTMLCanvasElement;
      const {width,height}=bitmap;
      // Defocus only the distant architecture. Overscan the painting
      // so the blur kernel has neighbours even at the room boundaries.
      const layer=document.createElement('canvas');
      layer.width=width;layer.height=height;
      const c=layer.getContext('2d')!;
      defocus(c,bitmap,obj.material.isMeshBasicMaterial?11:6,-60,-60,width+120,height+120);
      if(obj.material.isMeshBasicMaterial){
        // Warm pools around the six brass sconces in each bay.
        for(let i=0;i<6;i++){
          const x=(i+.5)*(width+120)/6-60,y=.71*(height+120)-60;
          const glow=c.createRadialGradient(x,y,0,x,y,144);
          glow.addColorStop(0,'#ffd69570');glow.addColorStop(.24,'#ff903731');
          glow.addColorStop(1,'#ff8a3100');
          c.fillStyle=glow;c.fillRect(x-144,y-144,288,288);
        }
      }
      const rgba=c.getImageData(0,0,width,height).data;
      const map=new T.DataTexture(new Uint8Array(rgba.buffer),width,height);
      map.flipY=paint.flipY;
      map.colorSpace=paint.colorSpace;
      map.anisotropy=paint.anisotropy;
      map.magFilter=paint.magFilter;
      map.minFilter=paint.minFilter;
      map.generateMipmaps=paint.generateMipmaps;
      map.needsUpdate=true;
      obj.material.map=map;
      paint.dispose();
    }
  });
  const rack=new T.Group();
  rack.add(model.body);
  scene.add(rack,salon);
  scene.environmentIntensity=1.2;
  scene.add(new T.HemisphereLight(0xfff7ed,0x29415a,.28));
  let keyLight!:T.DirectionalLight;
  for(const [x,y,z,color,power] of [[-1,1,1,0xffe6cd,2.65],[0,1,-1,0x96ceff,1.45],
    [.66,.28,1,0xffdfb2,.7]] as const){
    const lamp=new T.DirectionalLight(color,power);
    lamp.position.set(x,y,z);
    if(x===-1){
      keyLight=lamp;
      // A single solar key selects the three-cascade directional route.
      // Bound the fallback's orthographic map to the moving rack, in metres.
      lamp.castShadow=true;
      lamp.shadow.mapSize.set(2048,2048);
      Object.assign(lamp.shadow.camera,{left:-.58,right:.58,bottom:-.44,top:.44,near:.98,far:2.45});
      lamp.shadow.camera.updateProjectionMatrix();
      lamp.shadow.normalBias=.00012;
      lamp.shadow.bias=-.000055;
      lamp.shadow.radius=3;
    }
    scene.add(lamp);
  }
  const label=document.querySelector<HTMLElement>('#renderer')!;
  const warning=document.querySelector<HTMLElement>('#scene-error')!;
  let gpu:Surface|undefined,gl:T.WebGLRenderer|undefined;
  const canvas=root.querySelector('canvas')!;
  let present:ReturnType<typeof resolveFilm>|undefined;
  let mode=0,queued=false,dirty=false,active=6,frame=initial;
  let revision=0;
  let material=meta.metal.card;
  model.material(material==='gold-14k-px0314');
  let holds:number[][]|undefined;
  let field:Radiation|undefined,relief:ReturnType<typeof pressureRelief>|undefined;
  let covers:Covers|undefined,plates:ReturnType<typeof platePair>|undefined;
  const visible=()=>mode<4||!!field||!!covers;
  let shot:Shot|undefined;
  let closeup=0,showAir=true,section=true,live=false,backlog=0;
  let hands:Hands|undefined;
  let lastW=0,lastH=0,lastRatio=0,lastDpr=0,lastLive=false;
  function size(){
    const w=root.clientWidth,h=root.clientHeight;
    if(!w||!h)return;
    // Resolve the supersampled WebGPU frame to physical screen pixels.
    // Browser bilinear scaling can miss a key rim between sample points.
    // Bound the full HDR stack, including when the stage is expanded.
    const density=T.MathUtils.clamp(window.devicePixelRatio,1,4);
    const budget=w<610?2400000:3200000;
    // Keep two samples per axis in motion. On pause restore the denser
    // grid for the silver rims before accumulating the still exposures.
    const ratio=Math.min(present&&!live?Math.max(3,2*density):2*density,
      Math.sqrt(budget/(w*h)),4096/Math.max(w,h));
    lastLive=live;
    if(lastW===w&&lastH===h&&lastDpr===density&&lastRatio===ratio)return;
    if(present){
      const width=Math.round(w*Math.min(density,ratio)),height=Math.round(h*Math.min(density,ratio));
      if(choice.film.width!==width)choice.film.width=width;
      if(choice.film.height!==height)choice.film.height=height;
    }
    camera.aspect=w/h;
    camera.updateProjectionMatrix();
    if(gpu||gl){
      (gpu??gl)!.setDrawingBufferSize(w,h,ratio);
      lastW=w;lastH=h;lastDpr=density;lastRatio=ratio;
    }
  }
  const refine=document.querySelector<HTMLButtonElement>('#refine')!;
  let settle=0,extra=0;
  function endRefinement(){
    if(!extra)return;
    extra=0;
    refine.textContent='Refine still';
    label.textContent=canvas.dataset.renderer??'';
  }
  refine.onclick=()=>{
    if(extra){endRefinement();window.clearTimeout(settle);return;}
    if(!gpu||live||!visible())return;
    extra=640; // at most one grid sweep plus exposure and still accumulation
    refine.textContent='Stop refining';
    render();
  };
  const passes=64; // room probes may still be finishing before the 16 still samples
  function render(remaining=passes){
    window.clearTimeout(settle);
    if((!gl&&!gpu)||!root.clientWidth||!visible())return;
    dirty=true;
    if(queued)return;
    queued=true;
    // Playback has already sampled the audio clock in its animation
    // callback. Submit that pose before paint, coalescing synchronous
    // camera changes. Idle refinements still wait for the next frame.
    const schedule=live?queueMicrotask:requestAnimationFrame;
    schedule(async()=>{
      if(!visible()||!root.clientWidth){queued=dirty=false;return;}
      const card=material,submitted=revision,angle=mode;
      dirty=false;
      try{
        // A mode request may have arrived during a previous exposure.
        // Change the shadow projection and output only between draws.
        if(switchTo!==undefined){
          activate(switchTo);
          switchTo=undefined;
        }
        if(present&&lastLive!==live)size();
        depthRange();
        annotate();
        if(gpu){
          const device=gpu;
          // The native governor already applies its measured scale. Use
          // missed frames only when GPU timestamps are unavailable.
          const timed=device.info.f3d.visualPreset?.governor?.active;
          if(!live||timed)backlog=0;
          const current=device.getRenderScale();
          const scale=!live?1:timed?Math.max(.75,current):backlog>=6?.8:1;
          if(current!==scale)device.setRenderScale(scale);
          const started=performance.now();
          await device.renderAsync(scene,camera);
          if(device!==studio)return;
          // Cinematic owns temporal history. Resolve only this exposure
          // so fast keys and jet changes never inherit an old silhouette.
          present?.('single');
          if(live&&!timed){
            const elapsed=performance.now()-started;
            if(dirty&&elapsed>37)backlog=Math.min(12,backlog+1);
            else if(elapsed<22)backlog=Math.max(0,backlog-1);
          }
          const idle=gpu.info.f3d.idle;
          if(idle){
            const preset=gpu.info.f3d.visualPreset,gi=preset?.gi;
            canvas.dataset.scale=String(gpu.getRenderScale());
            if(preset?.depthFormat)canvas.dataset.depth=preset.depthFormat;
            if(preset?.shaderF16!==undefined)canvas.dataset.f16=String(preset.shaderF16);
            if(gi)canvas.dataset.probes=gi.capturedProbes+'/'+gi.probeCount;
            canvas.dataset.refinement=idle.reason;
            canvas.dataset.samples=String(idle.samples);
            // Key changes repeatedly invalidate the nearest probes.
            // Bound normal pauses; only sweep the entire grid on request.
            const cold=gi&&gi.capturedProbes<gi.probeCount;
            const more=['scene-changed','probe-gi-updating','auto-exposure-adapting',
              'accumulating','converging-final-sample'].includes(idle.reason);
            if(extra){
              if(!more||extra===1)endRefinement();
              else if(extra--%8===0)label.textContent=cold?'Lighting · '+canvas.dataset.probes:
                'Refining · '+idle.samples+' / 16';
            }
            if(!dirty&&!live&&more&&visible()&&(extra||remaining>(cold?passes-12:0)))
              settle=window.setTimeout(()=>render(remaining-1),remaining===passes&&!extra?100:0);
          }
        }
        else{
          if(!gl||gl.getContext().isContextLost())return;
          gl.render(scene,camera);
        }
        const name=gpu?cinematic:quick;
        if(canvas.dataset.renderer!==name)canvas.dataset.renderer=label.textContent=name;
        choice.show(!!gpu);
        // A shader can finish compiling after the next shot was selected.
        // Film capture waits for the submitted revision, not the playhead.
        if(card===material&&angle===mode){
          canvas.dataset.card=card;
          canvas.dataset.presented=String(submitted);
          canvas.style.visibility='';
        }
      }catch(e){
        endRefinement();
        // A lost session can reject a frame before onDeviceLost fires.
        if(gpu)recover(e);
        else warning.textContent=String(e);
      }
      finally{queued=false;if(dirty)render();}
    });
  }
  let controls:OrbitControls;
  // Map physical touchpieces to the corresponding inspected vent.
  // Several other cups have no separate finger. The right thumb is
  // a support and both left thumb keys share a pad.
  const vents=[3,2,5,6,7,-1,9,10,11,12];
  const project=(x:number,y:number,z:number)=>{
    const p=model.body.localToWorld(new T.Vector3(x,y,z)).project(camera);
    return [(1+p.x)*root.clientWidth/2,(1-p.y)*root.clientHeight/2];
  };
  function annotate(){
    const w=root.clientWidth,h=root.clientHeight;
    if(!w||!h)return;
    camera.updateMatrixWorld();
    rack.updateMatrixWorld();
    const overlay=document.querySelector<HTMLCanvasElement>('#overlay')!;
    const density=Math.min(3,Math.max(2,window.devicePixelRatio),Math.sqrt(4100000/(w*h)));
    const width=Math.round(w*density),height=Math.round(h*density);
    if(overlay.width!==width||overlay.height!==height){overlay.width=width;overlay.height=height;}
    const c=overlay.getContext('2d')!;
    c.setTransform(width/w,0,0,height/h,0,0);
    c.lineJoin=c.lineCap='round';
    c.clearRect(0,0,w,h);
    c.lineWidth=1;
    function tag(point:number[],label:string,right:boolean,top:boolean,tone:string){
      const [a,b]=point as [number,number];
      if(a<0||a>w||b<0||b>h)return;
      c.font='600 11px Inter';
      const tw=c.measureText(label).width+23;
      // On a narrow keyboard the player selector reaches under the
      // vent reading. Keep the whole label above the row of buttons.
      const bottom=hands?.region?85:w<480&&mode<2?72:56;
      const x=right?w-18-tw:18, y=top?(right?61:45):h-bottom;
      const joint=right?x:x+tw;
      c.strokeStyle=tone;
      c.fillStyle=tone;
      c.beginPath();c.arc(a,b,2.7,0,Math.PI*2);c.fill();
      c.beginPath();c.arc(a,b,6.4,0,Math.PI*2);c.stroke();
      c.beginPath();c.moveTo(a,b);c.lineTo((a+joint)/2,y+14);c.lineTo(joint,y+14);
      c.strokeStyle='#04101988';c.lineWidth=2.25;c.stroke();
      c.strokeStyle=tone;c.lineWidth=1;c.stroke();
      c.fillStyle='#09151dee';c.beginPath();c.roundRect(x,y,tw,28,6);c.fill();
      c.fillStyle=tone;c.fillText(label,x+11,y+18);
    }
    const hole=meta.holes[active]!;
    const opening=frame.keys[active]!;
    const amber='#ffd087',mint='#7ff1d2',blue='#9ccaff';
    const line=(x:number,y:number,a:number,b:number,color:string,width=1)=>{
      c.beginPath();c.moveTo(x,y);c.lineTo(a,b);c.strokeStyle=color;c.lineWidth=width;c.stroke();
    };
    const mono='500 '+(w<530?10:11)+'px ui-monospace, monospace';
    const text=(str:string,x:number,y:number,color:string,align:CanvasTextAlign='left')=>{
      c.font=mono;
      c.fillStyle=color;c.textAlign=align;c.fillText(str,x,y);c.textAlign='left';
    };
    if(covers){
      const radius=covers.radius;
      const screen=(x:number,y:number)=>{
        const p=new T.Vector3(x,y,0).project(camera);
        return [(1+p.x)*w/2,(1-p.y)*h/2] as const;
      };
      const left=screen(-radius,0)[0]<screen(radius,0)[0];
      for(const side of [-1,1]){
        const x=side*1.23*radius,mean=side<0?covers.silver:covers.gold;
        const color=side<0?'#bbdefa':amber;
        const [a,b]=screen(x-radius,0),[e,d]=screen(x+radius,0);
        c.setLineDash([4,4]);line(a,b,e,d,'#eff5ff9f');c.setLineDash([]);
        c.beginPath();
        for(let k=-48;k<=48;k++)c.lineTo(...screen(x+k*radius/48,mean*magnification*plateMode(k/48)));
        c.strokeStyle=color;c.lineWidth=1.8;c.stroke();
        const centre=screen(x,3*mean*magnification);
        tag([...centre],(side<0?'Silver':'14K')+'  ·  '+(3e9*mean).toFixed(2)+' nm',left===(side>0),true,color);
      }
      text('Cover '+(active+1)+'   ·   Ø '+(radius*2000).toFixed(1)+' mm    ·    centre ×100,000',w/2,h-49,mint,'center');
      return;
    }
    if(field&&relief){
      const {arrived,total,terms,point,index,isolated,ear,angles}=field;
      const screen=relief.point(index).project(camera);
      const a=(screen.x+1)*w/2,b=(1-screen.y)*h/2;
      const where=point===undefined?angles[ear]+'°':'Probe';
      const value=arrived?Math.round(total*1000)+' mPa':'Before capture';
      tag([a,b],where+'  ·  '+value,a>w/2,true,mint);
      const parts=isolated===-1?'18 openings':isolated===0?'Mouth':('Vent '+(isolated-1));
      // Signed contributions at the same retarded instant. Summing their
      // magnitudes would erase destructive interference.
      let plus=0,minus=0;
      for(const q of terms){if(q>0)plus+=q;else minus+=q;}
      const r=Math.min(166,w*.4),mid=w/2;
      if(arrived){
        const gain=r/Math.max(.05,plus,-minus);
        line(mid-r,h-47,mid+r,h-47,'#8cabb763',2);
        line(mid+gain*minus,h-47,mid,h-47,blue,4);
        line(mid,h-47,mid+gain*plus,h-47,amber,4);
        line(mid,h-52,mid,h-42,'white');
        text(Math.round(1000*minus)+' mPa',mid-r,h-58,blue);
        text(parts,mid,h-58,'white','center');
        text('+'+Math.round(1000*plus)+' mPa',mid+r,h-58,amber,'right');
      }
      return;
    }
    if(mode<2){
      if(hands?.region){
        function reading(value:string,y:number,tone:string){
          c.font=mono;
          c.fillStyle='#09151dee';c.beginPath();
          c.roundRect(10,y-17,c.measureText(value).width+16,25,6);c.fill();
          text(value,18,y,tone);
        }
        const p=hands.state,area=hands.region;
        const flow=p[56]!>0?p[56]!:p[57]!,colour=p[56]!>0?blue:mint;
        const air=(p[56]!>0?'In  ':p[57]!>0?'Out  ':'')+Math.round(flow*1e6)+' mL/s';
        const front=model.head.z,y=model.head.y,slot=model.flight(frame);
        if(area==='lungs'){
          const descent=1000*p[59]!;
          tag(project(2,-50,0),air,false,true,colour);
          const edge=diaphragmEdge(model.body);
          if(edge)tag(project(edge.x,edge.y,edge.z),'Diaphragm  '+descent.toFixed(1)+' mm',true,false,amber);
          if(w>=520){
            tag(project(14,-152,79),'Right  '+(1000*p[61]!).toFixed(2)+' L',false,false,mint);
            tag(project(14,-152,-79),'Left  '+(1000*p[60]!).toFixed(2)+' L',true,true,mint);
          }
          reading((1000*p[58]!).toFixed(2)+(w<520?' L left':' L above residual'),h-98,'#d8ecff');
        }else if(area==='mouth'){
          const gap=p[62]!*1e3/adult.tongue_width_m;
          const touch=p[54]!>0?'Contact  '+contactForce(p[54]!):'Gap  '+gap.toFixed(2)+' mm';
          tag(project(0,y+11-gap,front+19),touch,true,true,p[54]!>0?amber:mint);
          tag(project(0,slot.y,slot.z),Math.round(p[51]!)+' Pa at lips',true,false,colour);
          tag(project(0,y+9,front+66),Math.round(p[50]!)+(w<360?' Pa inside':' Pa behind tongue'),false,true,blue);
        }else{
          tag(project(0,slot.y,slot.z),'Slot  '+(1000*p[52]!).toFixed(2)+' mm',false,true,amber);
          tag(project(0,model.edge.y,model.edge.z),p[51]!>0?
            'Jet  '+frame.speed.toFixed(1)+' m/s':'Blowing edge',true,false,mint);
        }
        if(area!=='lungs'){
          // The central slit stays narrow during a deep breath. The
          // intake flows around it through the two open corners.
          if(p[56]!>0)reading('Corners  '+Math.round(p[63]!*1e6)+' mm²',h-98,blue);
          reading(air,h-67,colour);
        }
        return;
      }
      if(hands){
        const i=active===4?0:vents.indexOf(active);
        if(i>=0&&h>170){
          const {at,force,advance,stroke}=model.contacts(hands.state)[i]!;
          const digit=['L thumb','L index','L middle','L ring','L little','','R index','R middle','R ring','R little'][i]!;
          const move=hands.travel?.[i-7]??0;
          const lever=move%1?'moving':i===9?['','C♯','C','B','Gizmo'][move]:
            move?(i===7?'D trill':'D♯ trill'):'';
          const gap=1000*(advance-stroke);
          const label=force.toFixed(2)+' N'+(w<530?'':'  ·  '+Math.abs(gap).toFixed(2)+' mm '+(gap<0?'clear':'compression'));
          tag(project(at[0],at[2],-at[1]),digit+(lever?'  ·  '+lever:'')+'  ·  '+label,true,false,mint);
        }
        return;
      }
      if(shot||!showAir)return;
      // Use the projected normal so the overlays rotate with the tube.
      // The contour is a plot, never a geometric deformation.
      const end=project(meta.length*1000,0,0),start=project(0,0,0);
      const angle=Math.atan2(end[1]!-start[1]!,end[0]!-start[0]!);
      const nx=Math.sin(angle),ny=-Math.cos(angle);
      if(mode===0&&closeup===0){
        const field=frame.jet?frame.wave:frame.rms;
        const points=field.map((p,i)=>{
          const u=project(meta.length*i*1000/meta.cells,0,0);
          const height=(p<0?-1:1)*Math.min(h*.23,Math.sqrt(Math.abs(p))*h*.0046);
          return [u[0]!+nx*height,u[1]!+ny*height] as const;
        });
        c.beginPath();
        points.forEach(([a,b])=>c.lineTo(a,b));
        c.strokeStyle='#ffcd7ccc';c.lineWidth=1.55;c.stroke();
        c.lineTo(end[0]!,end[1]!);c.lineTo(start[0]!,start[1]!);
        c.closePath();c.fillStyle='#ffbc531b';c.fill();
      }
      if(mode===0)tag(project(0,14,0),frame.intake>.05?'Inhale  ·  '+frame.intake.toFixed(1)+' L/s':
        'Jet  ·  '+frame.speed.toFixed(1)+' m/s',false,true,amber);
      tag(project(hole[0]!*1000,14+opening*3,0),'Vent '+(active+1)+'  ·  '+
        (mode===1?Math.round(opening*100)+'% open':Math.round(frame.flow[active+2]!*1e6)+' mL/s'),true,false,mint);
    }
    if(mode===1){
      const flow=frame.flow[active+2]!;
      tag(project(hole[0]!*1000,10,-hole[1]!*1000),
        (frame.jet?'Flow  ':'RMS flow  ')+Math.round(flow*1e6)+' mL/s',false,true,amber);
    }
    if(mode===2){
      const slot=model.flight(frame);
      const lp=project(0,slot.y,slot.z);
      const edge=project(0,model.edge.y,model.edge.z);
      const right=lp[0]!>edge[0]!;
      // Keep opposing leaders above the section. Anchor each end to
      // its projection even after the viewer has turned the camera.
      if(w>460){
        tag(lp,'Lip slot  ·  '+(1000*frame.height).toFixed(2)+' mm',right,true,amber);
        tag(edge,'Knife edge',!right,true,blue);
      }
      if(section&&frame.speed>0&&frame.jet){
        for(let j=0;j<=12;j++){
          const point=model.flight(frame,j/12,frame.jet[j]!);
          const [a,b]=project(.042,point.y,point.z) as [number,number];
          c.beginPath();c.arc(a,b,j===12?3.4:2,0,2*Math.PI);
          c.fillStyle=j===12?amber:'#c6ffff';c.fill();
        }
      }
      const wide=Math.min(414,w-24),tall=Math.min(134,h*.33);
      const x=13,y=h-tall-12,l=x+24,r=x+wide-75,base=y+tall*.54;
      c.fillStyle='#071219ef';c.beginPath();c.roundRect(x,y,wide,tall,10);c.fill();
      c.strokeStyle='#8baab74f';c.stroke();
      const X=(k:number)=>l+(r-l)*k/12;
      // A brief attack can exceed 4 mm. Keep the entire signed trace
      // between the two rows of text, even on the smaller screen.
      const peak=frame.jet?frame.jetPeak:Math.max(...frame.eta.map(Math.abs));
      const limit=Math.max(.002,peak*1.8);
      const Y=(q:number)=>base-q*tall/(2*limit);
      const edgeY=Y(frame.offset);
      text((frame.reach*1000).toFixed(2)+' mm flight',x+11,y+17,amber);
      line(l,base,r,base,'#ffffff5a');
      c.fillStyle='#bf8a51';
      c.beginPath();c.moveTo(r,edgeY);c.lineTo(r+52,edgeY-9);c.lineTo(r+52,edgeY+14);c.fill();
      line(r,edgeY,r+52,edgeY-9,amber,1.6);
      line(l, Y(-frame.height/2),l,Y(frame.height/2),amber,3);
      const b=.4*frame.height;
      if(section&&w>645&&frame.speed>0){
        // At musical speed the slot belongs to the exposure and the
        // 80 observations are evenly spaced in time, not in z.
        let fraction=0;
        const upper=(eta:number)=>.5*(1+Math.tanh((eta-frame.offset)/b));
        if(frame.jet)fraction=upper(frame.jet[12]!);
        else for(const eta of frame.eta)fraction+=upper(eta)/frame.eta.length;
        const left=x+wide+20,right=w-24,mid=(left+right)/2,low=h-49;
        c.fillStyle='#071219ef';c.beginPath();c.roundRect(left-7,low-59,right-left+14,88,8);c.fill();
        text(frame.jet?'Air at the edge':'Mean split · 8.33 ms',mid,low-37,'#f8fbf9','center');
        const split=left+fraction*(right-left);
        line(left,low-15,split,low-15,mint,6);
        line(split,low-15,right,low-15,blue,6);
        line(split,low-22,split,low-8,'white',1);
        text(Math.round(100*fraction)+'% above',left,low+12,mint);
        text((100-Math.round(100*fraction))+'% in',right,low+12,blue,'right');
      }
      if(frame.jet){
        // Integral of the Bickley velocity across the knife edge.
        // These fractions are convective supply, not acoustic port flow.
        const pct=50*(1+Math.tanh((frame.jet[12]!-frame.offset)/b));
        text(frame.speed?pct.toFixed(0)+'% above edge':'No supply',x+wide-10,y+17,mint,'right');
        if(frame.speed){
          for(let t=-18;t<=18;t++){
            const u=t/9;
            c.strokeStyle='rgba(68,225,217,'+(.65/Math.cosh(u)**2)+')';
            c.lineWidth=Math.max(1,tall*b/.036+1);
            c.beginPath();frame.jet.forEach((q,k)=>c.lineTo(X(k),Y(q+b*u)));c.stroke();
          }
          c.strokeStyle='#bdffef';c.lineWidth=1.5;
          c.beginPath();frame.jet.forEach((q,k)=>c.lineTo(X(k),Y(q)));c.stroke();
          frame.jet.forEach((q,k)=>{
            c.fillStyle='white';c.beginPath();c.arc(X(k),Y(q),1.8,0,Math.PI*2);c.fill();
          });
        }
        text('13 stations  ·  slot height '+(frame.height*1000).toFixed(2)+' mm',x+11,y+tall-9,blue);
      }else{
        text('Peak '+(1000*peak).toFixed(2)+' mm',x+wide-10,y+17,mint,'right');
        // At musical speed the intermediate stations aren't recorded.
        // Show the complete edge trace on its own time axis.
        c.strokeStyle=mint;c.lineWidth=1.8;c.beginPath();
        frame.eta.forEach((q,k)=>c.lineTo(l+(r-l)*k/79,Y(q)));c.stroke();
        text(shot?'8.33 ms  ·  jet deflection':'8.33 ms  ·  choose '+(holds?'Capture':'Mid-note')+' to track air',x+11,y+tall-9,blue);
      }
    }
    if(mode===3){
      const signed=!!frame.jet, side=w<560;
      const left=26,right=w-26;
      const x=(s:number)=>left+(right-left)*s/meta.length;
      const bottom=h-43,top=h-Math.min(143,h*.31);
      const range=signed?Math.ceil(Math.max(420,...frame.wave.map(Math.abs))/100)*100:700;
      const y=(p:number)=>signed?(bottom+top)/2-p*(bottom-top)/(2*range):bottom-p*(bottom-top)/range;
      const curve=(data:number[],color:string,thick:number)=>{
        c.strokeStyle=color;c.lineWidth=thick;c.beginPath();
        data.forEach((p,j)=>c.lineTo(x(meta.length*j/meta.cells),y(p)));
        c.stroke();
      };
      const point=(a:number,b:number,rad:number,col:string)=>{
        c.beginPath();c.arc(a,b,rad,0,Math.PI*2);c.fillStyle=col;c.fill();
      };
      const probe=hole[0]!, live=signed?frame.wave:frame.rms;
      // The microscope records every fourth station. Probe the same
      // station as the pressure trace, even between two recorded nodes.
      const node=signed?4*Math.round(probe*32/meta.length):Math.round(probe*meta.cells/meta.length);
      if(!shot){
        const flow=frame.flow[2+active]!*1e6;
        tag(project(probe*1e3,section?12:0,0),'Vent '+(active+1)+'  ·  '+Math.round(flow)+' mL/s',false,true,mint);
        if(frame.velocity&&section){
          const velocity=frame.velocity[node/4]!;
          // Instantaneous local acoustic power, evaluated at the same
          // physical probe as u. The sign can reverse within one cycle.
          const mw=1000*live[node]!*velocity*Math.PI*meta.bore[node]!**2;
          text('@ '+Math.round(meta.length*1000*node/meta.cells)+' mm   '+velocity.toFixed(2)+' m/s    '+
            mw.toFixed(2)+' mW',w-17,side?top-31:69,blue,'right');
        }
      }
      for(let i=0;i<=6;i++){
        const u=x(.1*i);
        line(u,top,u,bottom,'#b2ced338');
        if(i%2===0)text(String(i*100),u,bottom+13,'#b6c9cc','center');
      }
      line(left,y(0),right,y(0),'#b2ced361');
      meta.holes.forEach(([pos],j)=>{
        const xx=x(pos!);
        point(xx,bottom,active===j?3.6:2.25,frame.keys[j]!>.5?mint:'#678997');
      });
      if(holds&&!signed){
        curve(holds[0]!,amber,1.4);curve(holds[1]!,mint,1.4);
        text('↑ 700 Pa',left,top-9,amber);
        text('↓ 700 Pa',left+76,top-9,mint);
      }else{
        text((signed?'±':'0–')+range+' Pa'+(signed?'':' RMS'),left,top-9,blue);
      }
      curve(live,'#f1f4f6',1.9);
      if(shot){
        text('Peak  '+Math.round(Math.max(...live))+' Pa',right,top-9,amber,'right');
      }else{
        line(x(probe),top,x(probe),bottom,'#ebfbff80');
        point(x(node*meta.length/meta.cells),y(live[node]!),3.4,amber);
        text((side?'':'Selected vent   ')+Math.round(live[node]!)+' Pa'+(signed?'':' RMS'),right,top-9,amber,'right');
      }
      if(!side)text('mm',right,bottom+13,'#b6c9cc','right');
    }
  }
  function home(){
    if(!root.clientWidth||!visible())return;
    if(hands?.region){
      salon.visible=false;
      model.body.position.set(0,0,0);
      model.body.rotation.x=rack.rotation.z=0;
      const chest=hands.region==='lungs',lips=hands.region==='lips';
      const width=chest?.44:lips?.047:.167,height=chest?.46:lips?.037:.151;
      focusPoint.set(0,chest?-.16:lips?.013:.011,chest?0:lips?.004:.057);
      const distance=Math.max(height,width/camera.aspect)/(2*Math.tan(T.MathUtils.degToRad(camera.fov)/2));
      camera.position.set(1,chest?.105:.024,chest?-.12:lips?-.08:.024).setLength(distance).add(focusPoint);
      camera.up.set(0,1,0);camera.lookAt(focusPoint);
      if(controls){controls.target.copy(focusPoint);controls.update();}
      return;
    }
    if(covers){
      salon.visible=false;
      const distance=covers.radius*5.25/(2*Math.tan(T.MathUtils.degToRad(camera.fov)/2)*Math.min(2.4,camera.aspect));
      camera.position.set(.075,.69,1).setLength(distance);
      camera.up.set(0,1,0);camera.lookAt(0,0,0);
      if(controls){controls.target.set(0,0,0);controls.update();}
      return;
    }
    if(field){
      salon.visible=false;
      model.body.position.set(0,0,0);
      model.body.rotation.x=.28;
      rack.rotation.z=0;
      const focus=new T.Vector3(.23,-.22,-.78);
      const distance=Math.max(2.04,3.42/camera.aspect)/(2*Math.tan(T.MathUtils.degToRad(camera.fov)/2));
      camera.position.set(.24,.87,1).setLength(distance).add(focus);
      camera.up.set(0,1,0);
      camera.lookAt(focus);
      if(controls){controls.target.copy(focus);controls.update();}
      return;
    }
    const cameras:[number,number,number,number,number,number][]=[
      [.299+.068*Math.min(2.6,camera.aspect),.535,.30,1.14,.79,.12],
      [meta.holes[active]![0]!, .147,.14,1,.32,.17],
      [0,.050,-.10,.78,-.57,.52],[.321,.77,0,0,0,.04],
    ];
    let [center,extent,tilt,spin,yaw,y]=cameras[mode]!;
    if(mode===0&&!shot&&closeup){
      [center,extent,tilt,spin,yaw,y]=[
        [.018,.145,.21,1.04,-.65,.24],
        [.36,.209,.18,1.09,.47,.22],
        [.565,.163,.215,.83,.38,.06],
      ][closeup-1]! as [number,number,number,number,number,number];
    }
    if(hands&&mode===0){
      center=.385;extent=Math.max(.356,.23*Math.min(2.7,camera.aspect));
      tilt=-.025;spin=.84;yaw=.47;y=.16;
    }
    if(shot){
      const u=shot.phase;
      if(mode===0){
        spin=.67+.46*u;
        tilt=.30-.095*u;
        yaw=.54-.31*u;
        center=.30+.144*yaw*Math.min(2.45,camera.aspect)/1.85;
        extent=.635+.085*u;
      }
      if(mode===1){
        center=T.MathUtils.lerp(shot.from,shot.to,u);
        extent=.165+.065*(1-u);
        spin=.79+.49*u;
        yaw=.43-.66*u;
      }
      if(mode===2){yaw=.36*u-.43;spin=.7+.27*u;extent=.058-.008*u;}
    }
    const mouth=section&&mode===2,cut=section&&mode===3;
    if(mouth){
      tilt=spin=0;extent=.023;
      yaw=.12+(.5-(shot?.phase??.5))*.26;
      y=.09;
    }
    if(cut){yaw=shot?.phase===undefined?.045:.16-.28*shot.phase;y=.12;}
    salon.visible=mode<2;
    model.body.position.set(-center,0,0);
    model.body.rotation.x=spin;
    rack.rotation.z=tilt*Math.min(2,1.94/camera.aspect);
    const focus=mouth?new T.Vector3(0,.010,-.001):
      mode===2?new T.Vector3(0,camera.aspect<1.45?.002:.006,0):mode===1?new T.Vector3(0,.005,.006):
      new T.Vector3(0,cut?-.035:mode===3?-.006:0,0);
    focusPoint.copy(focus);
    const distance=extent/(2*Math.tan(T.MathUtils.degToRad(camera.fov)/2)*Math.min(2.7,camera.aspect));
    camera.position.set(mouth?1:yaw,y,mouth?yaw:1).setLength(distance).add(focus);
    camera.up.set(0,1,0);
    camera.lookAt(focus);
    if(controls&&!shot){controls.target.copy(focus);controls.update();}
  }
  const shadows=(renderer:Surface|T.WebGLRenderer)=>{
    renderer.shadowMap.enabled=true;
    renderer.shadowMap.type=T.PCFShadowMap;
  };
  model.update(initial,mode);
  size();
  home();
  depthRange();
  const quick='WebGL 2 · Fast',cinematic='FrankenThreeD · WebGPU · Cinematic';
  const choice=recitalRenderer(canvas,label,!!(api&&rendererFactory),cinematic);
  const studioShadow=keyLight.shadow,quickShadow=studioShadow.clone();
  let studio:Surface|undefined;
  let resolve:typeof present;
  let cards:ReturnType<typeof atelier>|undefined;
  let switchTo:boolean|undefined;
  function activate(useStudio:boolean){
    endRefinement();
    gpu=useStudio?studio:undefined;
    present=gpu?resolve:undefined;
    scene.environment=gpu?null:(cards??=atelier());
    lightHall();
    keyLight.shadow=gpu?studioShadow:quickShadow;
    camera.coordinateSystem=keyLight.shadow.camera.coordinateSystem=
      gpu?T.WebGPUCoordinateSystem:T.WebGLCoordinateSystem;
    keyLight.shadow.camera.updateProjectionMatrix();
    camera.updateProjectionMatrix();
    if(!gpu){
      for(const k of ['refinement','samples','probes','depth','scale','f16'])delete canvas.dataset[k];
    }
    refine.hidden=!gpu||live||!visible()||!!shot;
    backlog=lastW=0;
    size();
  }
  async function prepareStudio(){
    if(!api||!rendererFactory)throw Error('WebGPU unavailable');
    const [adapter,factory,three]=await Promise.all([api.requestAdapter(),rendererFactory(),import('three/webgpu')]);
    if(!adapter)throw Error('WebGPU adapter unavailable');
    const Cinematic=factory.createWebGPURendererClass(three,{
      // Use FrankenThreeD's filtered lighting rig. A Three panorama selects
      // the node path for the entire scene, bypassing temporal AA and PCSS.
      visualPreset:'cinematic',visualStaging:'none',autoIbl:'studio-softbox',agxLook:'punchy',
      adaptiveGovernor:{targetFrameMs:22,minDwellFrames:48},
      firstAdapter:{gpu:api,adapter},maxDraws:384,idleRefine:true,idleMaxSamples:16,
    });
    const source=document.createElement('canvas');
    const device=new Cinematic({canvas:source,alpha:true,antialias:true});
    try{
      shadows(device);
      await device.init();
      resolve=resolveFilm(device.backend.device,source,choice.film);
      studio=device;
      device.onDeviceLost=info=>{if(studio===device)recover(info.message);};
    }catch(error){device.dispose();throw error;}
  }
  function recover(error:unknown){
    console.warn('Flute WebGPU path unavailable',error);
    choice.unavailable();
    const old=studio;
    studio=resolve=undefined;
    if(!gl){
      // No fallback surface. Stop submitting to the lost device while
      // the keyboard, plots and the playback clock keep running.
      endRefinement();
      gpu=present=undefined;
      refine.hidden=true;
      choice.show(false);
      delete canvas.dataset.renderer;
      label.textContent='';
      warning.textContent='Lost graphics device. Reload to retry.';
    }
    else if(gpu||switchTo){
      switchTo=false;
      render();
    }
    old?.dispose();
  }
  try{
    gl=new T.WebGLRenderer({canvas,alpha:true,antialias:true});
  }catch(error){
    // A WebGPU-only device resolves to the second canvas. The original
    // remains the pointer target for the same orbit and picking controls.
    if(!api||!rendererFactory)throw error;
  }
  if(gl){
    shadows(gl);
    punchyAgx();
    gl.toneMapping=T.AgXToneMapping;
    gl.toneMappingExposure=.76;
    canvas.addEventListener('webglcontextlost',e=>{
      e.preventDefault();
      if(!gpu)warning.textContent='Graphics interrupted';
    });
    canvas.addEventListener('webglcontextrestored',()=>{warning.textContent='';render();});
    choice.bind(async useStudio=>{
      try{
        if(useStudio&&!studio)await prepareStudio();
        switchTo=useStudio;
        render();
      }catch(error){recover(error);}
    });
  }else{
    await prepareStudio();
    choice.bind(undefined);
  }
  activate(!gl);
  render();
  new ResizeObserver(()=>{endRefinement();if(root.clientWidth){size();home();render();}}).observe(root);
  const ray=new T.Raycaster();
  let origin=[0,0];
  function attach(){
    controls=new OrbitControls(camera,canvas);
    controls.minDistance=.004;
    controls.maxDistance=15;
    controls.zoomToCursor=true;
    controls.addEventListener('change',()=>{endRefinement();render();});
    canvas.addEventListener('pointerdown',e=>{origin=[e.clientX,e.clientY];});
    canvas.addEventListener('pointerup',select);
  }
  attach();
  function select(e:PointerEvent){
    if(mode===2||covers||hands?.region||Math.hypot(e.clientX-origin[0]!,e.clientY-origin[1]!)>4)return;
    const box=canvas.getBoundingClientRect();
    ray.setFromCamera(new T.Vector2(2*(e.clientX-box.left)/box.width-1,1-2*(e.clientY-box.top)/box.height),camera);
    if(field&&relief){
      const index=relief.pick(ray);
      if(index!==undefined)root.dispatchEvent(new CustomEvent('listen-at',{detail:index}));
      return;
    }
    if(mode===3){
      let target=(e.clientX-box.left-26)/(box.width-52)*meta.length;
      if(e.clientY-box.top<box.height-Math.min(143,box.height*.31)-16){
        // The graph has a fixed horizontal scale. The instrument can be
        // panned, rotated and magnified independently above it.
        const axis=new T.Vector3();
        ray.ray.distanceSqToSegment(model.body.localToWorld(new T.Vector3()),
          model.body.localToWorld(new T.Vector3(meta.length*1000,0,0)),undefined,axis);
        target=model.body.worldToLocal(axis).x/1000;
      }
      const distances=meta.holes.map(p=>Math.abs(p[0]!-target));
      root.dispatchEvent(new CustomEvent('inspect',{detail:distances.indexOf(Math.min(...distances))}));
      return;
    }
    if(hands){
      // The finger can hide the cup from the pick ray. Also accept
      // a tap near the projected centre of its actual touchpiece.
      let best=21,key=-1;
      model.contacts(hands.state).forEach(({at},i)=>{
        if(vents[i]!<0)return;
        const [x,y]=project(at[0],at[2],-at[1]);
        const d=Math.hypot(x!+box.left-e.clientX,y!+box.top-e.clientY);
        if(d<best){best=d;key=vents[i]!;}
      });
      if(key>=0){root.dispatchEvent(new CustomEvent('inspect',{detail:key}));return;}
    }
    const hit=ray.intersectObjects(model.cups.map(k=>k.pivot),true)[0];
    if(hit)root.dispatchEvent(new CustomEvent('inspect',{detail:model.cups.findIndex(k=>k.pivot===hit.object.parent)}));
  }
  return (next:Exposure,view:number,key:number,reset=false,zoom=1,pair?:number[][],film?:Shot,card=meta.metal.card,focus=0,air=true,cut=true,playing=false,map?:Radiation,comparison?:Covers,grip?:Hands)=>{
    endRefinement();
    const changedHands=!!hands!==!!grip||hands?.region!==grip?.region;
    hands=grip;
    closeup=focus;showAir=air;live=playing;
    section=film?true:cut;
    frame=next;
    if(material!==card){
      material=card;
      canvas.style.visibility='hidden';
      model.material(card==='gold-14k-px0314');
    }
    const change=!!film!==!!shot;
    shot=film;
    holds=pair;
    const move=active!==key&&view===1;
    active=key;
    const switched=view!==mode||!!comparison!==!!covers||!!field!==!!map;
    mode=view;
    covers=comparison;
    if(covers){
      if(!plates){plates=platePair();scene.add(plates.group);}
      plates.paint(covers);
    }
    if(plates)plates.group.visible=!!covers;
    rack.visible=!covers;
    field=map;
    if(field){
      if(!relief){relief=pressureRelief(field);scene.add(relief.mesh);}
      relief.update(field);
    }
    if(relief)relief.mesh.visible=!!field;
    refine.hidden=!gpu||live||!visible()||!!shot;
    if(!visible())return;
    if(switched||reset||move||change)size();
    if(switched||reset||move||change||shot||changedHands)home();
    if(zoom!==1){camera.position.sub(controls.target).multiplyScalar(zoom).add(controls.target);controls.update();}
    if(switched)canvas.style.visibility='hidden';
    if(!covers)model.update(frame,mode,section,showAir&&!shot,hands);
    canvas.dataset.revision=String(++revision);
    canvas.dataset.section=String(section&&(mode===2||mode===3));
    canvas.dataset.frame=String(frame.index);
    render();
  };
}
