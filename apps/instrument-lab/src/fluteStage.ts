import * as T from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { fluteModel } from './fluteModel';
import { recitalStage } from './luthier';
import type { Exposure, Metadata } from './fluteTrace';

// Reflections are essential on a cylinder. Two long warm boxes, a window
// with mullions, a dark flag and a cool horizon in linear scene radiance.
function atelier(){
  const width=768,height=384,texels=new Uint16Array(4*width*height);
  // The soft boxes are separable. Evaluate the same light profiles at
  // full resolution without millions of exponentiations on first paint.
  const box=(size:number,centre:number,radius:number)=>
    Float64Array.from({length:size},(_,i)=>Math.exp(-((Math.abs(i/size-centre)/radius)**8)));
  const a=box(width,.72,.21),b=box(width,.23,.2),f=box(width,.2,.15),g=box(width,.77,.24);
  const A=box(height,.75,.038),B=box(height,.31,.019),F=box(height,.6,.18),G=box(height,.42,.015);
  const horizon=Float64Array.from({length:height},(_,j)=>.022+.22*j/height+.11*Math.cos(34*j/height));
  const ripple=Float64Array.from({length:width},(_,i)=>.07*Math.sin(15*i/width));
  const half=(v:number)=>T.DataUtils.toHalfFloat(Math.max(.006,v));
  for(let y=0;y<height;y++)for(let x=0;x<width;x++){
    const amber=a[x]!*A[y]!*5+b[x]!*B[y]!*4;
    const blue=f[x]!*F[y]!*(x%32<3?.16:3)+g[x]!*G[y]!*2;
    const soft=horizon[y]!+ripple[x]!,i=4*(y*width+x);
    texels[i]=half(soft+amber+blue*.55);
    texels[i+1]=half(soft+amber*.89+blue*.8);
    texels[i+2]=half(soft*1.2+amber*.74+blue);
    texels[i+3]=0x3c00;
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
  info:{f3d:{idle?:{reason:string;samples:number};visualPreset?:{gi?:{capturedProbes:number;probeCount:number}}}};
  dispose():void;
  onDeviceLost:(info:{message:string})=>void;
};
type Module={
  createWebGPURendererClass(api:typeof import('three/webgpu'),opts:Record<string,unknown>):
    new (options:T.WebGLRendererParameters)=>Surface;
};
export type Shot={phase:number;from:number;to:number};
const [rendererFactory]=Object.values(import.meta.glob<Module>('../../../../franken_threed/tools/ingest/three_renderer.mjs'));
export async function stage(root:HTMLElement,meta:Metadata,initial:Exposure){
  const api=(navigator as Navigator & {gpu?:{requestAdapter():Promise<unknown>}}).gpu;
  const pending=api?.requestAdapter().catch(()=>null);
  const scene=new T.Scene();
  const camera=new T.PerspectiveCamera(29,1,.001,24);
  const model=fluteModel(meta);
  const salon=recitalStage({size:[11.6,16.7,7.8],source:[4.8,4.6,1.56]});
  salon.rotation.y=.30;
  salon.traverse(obj=>{
    if(!(obj instanceof T.Mesh))return;
    if(obj.material.isMeshBasicMaterial)obj.material.color.setRGB(.57,.70,.94);
    // A CanvasTexture is potentially live and blocks idle accumulation.
    // Both room paintings are finished. Freeze the original sRGB texels
    // once per shared material, including orientation and mip filtering.
    const paint=obj.material.map;
    if(paint instanceof T.CanvasTexture){
      const bitmap=paint.image as HTMLCanvasElement;
      const {width,height}=bitmap;
      const rgba=bitmap.getContext('2d')!.getImageData(0,0,width,height).data;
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
  scene.environment=atelier();
  scene.environmentIntensity=1.37;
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
  let mode=0,queued=false,dirty=false,active=6,frame=initial;
  let material=meta.metal.card;
  model.material(material==='gold-14k-px0314');
  let holds:number[][]|undefined;
  let shot:Shot|undefined;
  let closeup=0,showAir=true;
  let lastW=0,lastH=0,lastDpr=0;
  function size(){
    const w=root.clientWidth,h=root.clientHeight;
    const ratio=Math.min(2,Math.max(1.35,window.devicePixelRatio));
    if(!w||!h||(lastW===w&&lastH===h&&lastDpr===ratio))return;
    camera.aspect=w/h;
    camera.updateProjectionMatrix();
    if(gpu||gl){
      (gpu??gl)!.setDrawingBufferSize(w,h,ratio);
      lastW=w;lastH=h;lastDpr=ratio;
    }
  }
  let settle=0;
  const passes=64; // room probes may still be finishing before the 16 still samples
  function render(remaining=passes){
    window.clearTimeout(settle);
    if(!root.clientWidth||mode>3)return;
    dirty=true;
    if(queued)return;
    queued=true;
    requestAnimationFrame(async()=>{
      if(mode>3||!root.clientWidth){queued=dirty=false;return;}
      const card=material;
      dirty=false;
      try{
        annotate();
        if(gpu){
          const device=gpu;
          await device.renderAsync(scene,camera);
          if(device!==gpu)return;
          const idle=gpu.info.f3d.idle;
          if(idle){
            const gi=gpu.info.f3d.visualPreset?.gi;
            if(gi)canvas.dataset.probes=gi.capturedProbes+'/'+gi.probeCount;
            canvas.dataset.refinement=idle.reason;
            canvas.dataset.samples=String(idle.samples);
            // Let playback fill a cold probe grid. Avoid spending hundreds
            // of frames on lighting at rest. Finish the temporal samples
            // once the room is stable. Interaction cancels the tail.
            const cold=gi&&gi.capturedProbes<gi.probeCount;
            if(!dirty&&remaining>(cold?passes-8:0)&&mode<=3&&['scene-changed','probe-gi-updating','auto-exposure-adapting',
              'accumulating','converging-final-sample'].includes(idle.reason))
              settle=window.setTimeout(()=>render(remaining-1),remaining===passes?100:0);
          }
        }
        else gl?.render(scene,camera);
        if(card===material){canvas.dataset.card=card;canvas.style.visibility='';}
      }catch(e){
        // A lost session can reject a frame before onDeviceLost fires.
        if((e as {code?:string})?.code==='GPU_CANVAS_DEVICE_LOST')recover();
        else warning.textContent=String(e);
      }
      finally{queued=false;if(dirty)render();}
    });
  }
  let controls:OrbitControls;
  function annotate(){
    const w=root.clientWidth,h=root.clientHeight;
    if(!w||!h)return;
    camera.updateMatrixWorld();
    rack.updateMatrixWorld();
    const project=(x:number,y:number,z:number)=>{
      const p=model.body.localToWorld(new T.Vector3(x,y,z)).project(camera);
      return [(1+p.x)*w/2,(1-p.y)*h/2];
    };
    const overlay=document.querySelector<HTMLCanvasElement>('#overlay')!;
    if(overlay.width!==w*2||overlay.height!==h*2){overlay.width=w*2;overlay.height=h*2;}
    const c=overlay.getContext('2d')!;
    c.setTransform(2,0,0,2,0,0);
    c.clearRect(0,0,w,h);
    c.lineWidth=1;
    function tag(point:number[],label:string,right:boolean,top:boolean,tone:string){
      const [a,b]=point as [number,number];
      if(a<0||a>w||b<0||b>h)return;
      c.font='600 11px Inter';
      const tw=c.measureText(label).width+23;
      const x=right?w-18-tw:18, y=top?(right?61:45):h-56;
      const joint=right?x:x+tw;
      c.strokeStyle=tone;
      c.fillStyle=tone;
      c.beginPath();c.arc(a,b,2.7,0,Math.PI*2);c.fill();
      c.beginPath();c.arc(a,b,6.4,0,Math.PI*2);c.stroke();
      c.beginPath();c.moveTo(a,b);c.lineTo((a+joint)/2,y+14);c.lineTo(joint,y+14);c.stroke();
      c.fillStyle='#09151dee';c.beginPath();c.roundRect(x,y,tw,28,6);c.fill();
      c.fillStyle=tone;c.fillText(label,x+11,y+18);
    }
    const hole=meta.holes[active]!;
    const opening=frame.keys[active]!;
    const amber='#ffd087',mint='#7ff1d2',blue='#9ccaff';
    const line=(x:number,y:number,a:number,b:number,color:string,width=1)=>{
      c.beginPath();c.moveTo(x,y);c.lineTo(a,b);c.strokeStyle=color;c.lineWidth=width;c.stroke();
    };
    const text=(str:string,x:number,y:number,color:string,align:CanvasTextAlign='left')=>{
      c.font='500 '+(w<530?10:11)+'px ui-monospace, monospace';
      c.fillStyle=color;c.textAlign=align;c.fillText(str,x,y);c.textAlign='left';
    };
    if(mode<2){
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
          const height=Math.min(h*.23,Math.sqrt(Math.abs(p))*h*.0046);
          return [u[0]!+nx*height,u[1]!+ny*height] as const;
        });
        c.beginPath();
        points.forEach(([a,b])=>c.lineTo(a,b));
        c.strokeStyle='#ffcd7ccc';c.lineWidth=1.55;c.stroke();
        c.lineTo(end[0]!,end[1]!);c.lineTo(start[0]!,start[1]!);
        c.closePath();c.fillStyle='#ffbc531b';c.fill();
      }
      for(let i=0;i<meta.holes.length;i++){
        const q=frame.flow[2+i]!;
        if(Math.abs(q)<1e-8)continue;
        const [a,b]=project(meta.holes[i]![0]!*1000,14+frame.keys[i]!*3,0) as [number,number];
        if(a<0||b<0||a>w||b>h)continue;
        const length=Math.min(h*.32,Math.sqrt(Math.abs(q)*1e6)*(mode===1?10:5));
        const color=q>0?mint:blue;
        const radius=Math.max(3,Math.min(w*.017,length*.18));
        c.save();c.translate(a,b);c.rotate(angle);
        const ramp=c.createLinearGradient(0,0,0,-length);
        ramp.addColorStop(0,color+'9e');ramp.addColorStop(1,color+'00');
        c.fillStyle=ramp;c.beginPath();c.moveTo(-2,0);
        c.quadraticCurveTo(-radius*.4,-length*.66,-radius,-length);
        c.lineTo(radius,-length);c.quadraticCurveTo(radius*.4,-length*.66,2,0);c.fill();
        line(0,0,0,-length,color+'cc',1.25);
        if(frame.jet){
          const tip=q>0?-length:0;
          for(const d of [-1,1])line(0,tip,4*d,tip+Math.sign(q)*7,color,1.6);
        }else{
          c.beginPath();c.arc(0,-length,2.25,0,Math.PI*2);c.fillStyle=color;c.fill();
        }
        c.restore();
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
      const lip=frame.reach*1000-4.937;
      const lp=project(0,13.68-.037*lip*lip-frame.offset*1000,lip);
      const edge=project(0,12.78,-4.937);
      const right=lp[0]!>edge[0]!;
      // Keep opposing leaders above the section. Anchor each end to
      // its projection even after the viewer has turned the camera.
      if(w>460){
        tag(lp,'Lip slot  ·  '+(1000*frame.height).toFixed(2)+' mm',right,true,amber);
        tag(edge,'Edge',!right,true,blue);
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
      const range=signed?Math.ceil(Math.max(1000,...frame.wave.map(Math.abs))/100)*100:700;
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
      if(!shot)tag(project(probe*1e3,0,0),'Vent '+(active+1)+'  ·  '+Math.round(probe*1e3)+' mm',false,true,mint);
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
    if(!root.clientWidth||mode>3)return;
    const cameras:[number,number,number,number,number,number][]=[
      [.299+.068*Math.min(2.6,camera.aspect),.535,.30,1.14,.79,.12],
      [meta.holes[active]![0]!, .147,.14,1,.32,.17],
      [0,.050,-.10,.78,-.57,.52],[.321,.718,0,0,0,.04],
    ];
    let [center,extent,tilt,spin,yaw,y]=cameras[mode]!;
    if(mode===0&&!shot&&closeup){
      [center,extent,tilt,spin,yaw,y]=[
        [.018,.145,.21,1.04,-.65,.24],
        [.36,.209,.18,1.09,.47,.22],
        [.565,.163,.215,.83,.38,.06],
      ][closeup-1]! as [number,number,number,number,number,number];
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
    salon.visible=mode!==3;
    model.body.position.set(-center,0,0);
    model.body.rotation.x=spin;
    rack.rotation.z=tilt*Math.min(2,1.94/camera.aspect);
    const focus=mode===2?new T.Vector3(0,camera.aspect<1.45?.002:.006,0):mode===1?new T.Vector3(0,.005,.006):
      new T.Vector3(0,mode===3?-.006:0,0);
    const distance=extent/(2*Math.tan(T.MathUtils.degToRad(camera.fov)/2)*Math.min(2.7,camera.aspect));
    camera.position.set(yaw,y,1).setLength(distance).add(focus);
    camera.up.set(0,1,0);
    camera.lookAt(focus);
    if(controls&&!shot){controls.target.copy(focus);controls.update();}
  }
  model.update(initial,mode);
  size();
  home();
  try{
    const adapter=await pending;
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
    gpu.onDeviceLost=recover;
    label.textContent='FrankenThreeD · WebGPU · Cinematic';
  }catch(e){
    console.warn('Flute WebGPU path unavailable',e);
    fallback();
  }
  function recover(){
    if(!gpu)return;
    controls.dispose();
    try{fallback();attach();render();}
    catch(e){warning.textContent='Lost graphics device. Reload to retry. '+e;}
  }
  function fallback(){
    gpu?.dispose();
    gpu=undefined;
    const fresh=canvas.cloneNode(false) as HTMLCanvasElement;
    canvas.replaceWith(fresh);
    canvas=fresh;
    lastW=0;
    gl=new T.WebGLRenderer({canvas,alpha:true,antialias:true});
    gl.toneMapping=T.AgXToneMapping;
    gl.toneMappingExposure=1.24;
    size();
    gl.render(scene,camera);
    label.textContent='WebGL 2 · fallback';
    delete canvas.dataset.refinement;
    delete canvas.dataset.samples;
    delete canvas.dataset.probes;
    delete canvas.dataset.card;
    canvas.addEventListener('webglcontextlost',()=>warning.textContent='Graphics interrupted');
    canvas.addEventListener('webglcontextrestored',()=>{warning.textContent='';render();});
  }
  new ResizeObserver(()=>{if(root.clientWidth){size();home();render();}}).observe(root);
  const ray=new T.Raycaster();
  let origin=[0,0];
  function attach(){
    canvas.dataset.renderer=label.textContent!;
    controls=new OrbitControls(camera,canvas);
    controls.minDistance=.023;
    controls.maxDistance=2.7;
    controls.zoomToCursor=true;
    controls.addEventListener('change',()=>render());
    canvas.addEventListener('pointerdown',e=>{origin=[e.clientX,e.clientY];});
    canvas.addEventListener('pointerup',select);
  }
  attach();
  function select(e:PointerEvent){
    if(mode===2||Math.hypot(e.clientX-origin[0]!,e.clientY-origin[1]!)>4)return;
    const box=canvas.getBoundingClientRect();
    if(mode===3){
      const target=(e.clientX-box.left-26)/(box.width-52)*meta.length;
      const distances=meta.holes.map(p=>Math.abs(p[0]!-target));
      root.dispatchEvent(new CustomEvent('inspect',{detail:distances.indexOf(Math.min(...distances))}));
      return;
    }
    ray.setFromCamera(new T.Vector2(2*(e.clientX-box.left)/box.width-1,1-2*(e.clientY-box.top)/box.height),camera);
    const hit=ray.intersectObjects(model.cups.map(k=>k.pivot),true)[0];
    if(hit)root.dispatchEvent(new CustomEvent('inspect',{detail:model.cups.findIndex(k=>k.pivot===hit.object.parent)}));
  }
  return (next:Exposure,view:number,key:number,reset=false,zoom=1,pair?:number[][],film?:Shot,card=meta.metal.card,focus=0,air=true)=>{
    closeup=focus;showAir=air;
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
    const switched=view!==mode;
    mode=view;
    if(view>3)return;
    if(switched||reset||move||change)size();
    if(switched||reset||move||change||shot)home();
    if(zoom!==1){camera.position.sub(controls.target).multiplyScalar(zoom).add(controls.target);controls.update();}
    model.update(frame,mode);
    canvas.dataset.frame=String(frame.index);
    render();
  };
}
