import * as T from "three";
import { instrument } from "./instrument";
import { theatre } from "./toscaHouse";
import { FLOW, KEYS, CONTACT, START, MOUTH, type Geometry } from "./engine";

type Cinematic = {
  init():Promise<void>;
  renderAsync(scene:T.Scene,camera:T.Camera):Promise<void>;
  setDrawingBufferSize(w:number,h:number,dpr:number):void;
  onDeviceLost:(info:{message:string})=>void;
  shadowMap?:{enabled:boolean;type:number};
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
    const amber=4*strip(-1.6,.74,1.24,.15)+4*strip(.2,-.42,.15,.7)+9*strip(2.92,.1,.031,.84);
    const blue=3*strip(1.7,.24,1.04,.19)+8*strip(-.14,.32,.055,.52)+3*strip(-2.22,-.69,.72,.1);
    const top=1.55*strip(0,1.19,3.15,.082);
    const boxes=(.25+.75*Math.pow(Math.max(0,Math.cos(22*a)),12))*
      Math.pow(Math.max(0,Math.cos(15*b)),22)*.45;
    const k=4*(j*w+i);
    pixels[k]=T.DataUtils.toHalfFloat(.025+amber+blue*.54+top+boxes);
    pixels[k+1]=T.DataUtils.toHalfFloat(.019+amber*.71+blue*.84+top+boxes*.42);
    pixels[k+2]=T.DataUtils.toHalfFloat(.025+amber*.39+blue+top+boxes*.18);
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
    const angles=Array.from({length:w},(_,i)=>-2*Math.PI*(i+.5)/w);
    for(let j=0;j<h;j++) {
      const x=start+(j+.5)*(end-start)/h;
      let k=1;
      while(position.getX(k)<x) k++;
      const u=(x-position.getX(k-1))/(position.getX(k)-position.getX(k-1));
      const radius=T.MathUtils.lerp(position.getZ(k-1),position.getZ(k),u);
      const holes=p.holes.filter(q=>Math.abs(x-(q.x-p.barrel)*1000)<12);
      // Most rows are unperforated. Copy the grain in one span and
      // test only actual wells. cos>0 selects the near side of the tube.
      const src=(j>>6)*w*4;
      rgba.set(grain.subarray(src,src+4*w),j*w*4);
      for(const q of holes){
        const dx=x-(q.x-p.barrel)*1000;
        const size=Math.max((q.radius+p.rim)*1000+1,q.pad*1000+1.15)-.08;
        if(Math.abs(dx)>=size)continue;
        const half=Math.asin(Math.min(1,Math.sqrt(size*size-dx*dx)/radius));
        for(let i=0;i<w;i++){
          const delta=angles[i]!-q.azimuth;
          if(Math.abs(delta-2*Math.PI*Math.round(delta/(2*Math.PI)))<half)
            rgba[(j*w+i)*4+3]=0;
        }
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

export async function stage(profile:Geometry,wake:()=>void) {
  const viewport=document.getElementById("viewport")!, label=document.getElementById("renderer")!;
  const scene=new T.Scene(), pivot=new T.Group(), camera=new T.PerspectiveCamera(29,1,.001,6);
  theatre();
  const model=instrument(profile);
  model.group.traverse(mesh=>{
    // Very little of the house light reaches the interior through the
    // small distal opening. Approximate its visible solid angle along
    // the bore, avoiding environment reflections on the inner wall.
    if(mesh instanceof T.Mesh && mesh.material.color?.getHex()===0x171411){
      const position=mesh.geometry.attributes.position;
      const colours=new Float32Array(3*position.count);
      for(let i=0;i<position.count;i++){
        const d=Math.max(0,model.bell-position.getX(i));
        const sky=(1-d/Math.hypot(d,15))*(.58-.35*position.getY(i)/36);
        const l=.0009+sky*.031;
        colours.set([l,l*.78,l*.65],3*i);
      }
      mesh.geometry.setAttribute("color",new T.BufferAttribute(colours,3));
      mesh.material=new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide});
    }
    if(mesh instanceof T.Mesh && mesh.material instanceof T.MeshStandardMaterial){
      mesh.castShadow=mesh.receiveShadow=true;
      if(mesh.material.metalness>.9){
        mesh.material.roughness=Math.max(.095,mesh.material.roughness*.8);
        mesh.material.color.setHex(0xd9d8da);
      }
    }
  });
  model.jacket.color.setHex(0x120e10);
  model.jacket.roughness=.34;
  model.jacket.metalness=.035;
  openings(model,profile);
  // Keep texture, alpha-test and vertex layouts constant across materials.
  // Changing uniforms on the already compiled passes avoids a first-swap
  // pipeline hitch, including for the separate moving keys and pads.
  const finishes=new Map<T.MeshStandardMaterial,[T.Color,number,number]>();
  const lining:{color:T.Color}[]=[];
  model.group.traverse(o=>{
    if(!(o instanceof T.Mesh))return;
    const m=o.material;
    if(m instanceof T.MeshStandardMaterial)finishes.set(m,[m.color.clone(),m.metalness,m.roughness]);
    if(m instanceof T.MeshBasicMaterial && !model.live.includes(m))lining.push(m);
  });
  let revision=0;
  function material(p:Geometry,gold:boolean){
    revision++;
    container.classList.remove("lit");
    canvas.style.visibility="hidden";
    model.fitBlade(p);
    for(const [m,[color,metalness,roughness]] of finishes){
      const polished=metalness>.75;
      if(gold){
        m.color.setHex(m===model.jacket?0xffdf83:polished?0xffdb89:0xebb04a);
        m.metalness=.96;
        m.roughness=m===model.jacket?.32:polished?.145:Math.min(.5,.16+roughness*.38);
      }else{
        m.color.copy(color);
        m.metalness=metalness;
        m.roughness=roughness;
      }
    }
    for(const m of lining)m.color.setHex(gold?0xffb846:0xffffff);
    leaf.color.setHex(gold?0xffebbf:0xe6b255);
    dirty=true;wake();
  }
  // An original decorative eight-point star on the barrel. Follow the
  // jacket profile, keeping the gold leaf tangent even around the sides.
  const inlay=new T.Group(), leaf=new T.MeshStandardMaterial({
    color:0xe6b255,metalness:.86,roughness:.25,side:T.DoubleSide
  });
  const surface=(u:number,v:number)=>{
    const x=15+u,a=.62+v/17.5;
    const r=17.53-Math.abs(u)*.4/12;
    return new T.Vector3(x,r*Math.sin(a),r*Math.cos(a));
  };
  const vertices:number[]=[];
  const point=(i:number,r:number)=>surface(r*Math.cos(i*Math.PI/8),r*Math.sin(i*Math.PI/8));
  const radius=(i:number)=>i%2?1.46:i%4?3.5:5.7;
  for(let i=0;i<16;i++){
    for(const p of [point(i,0),point(i,radius(i)),point(i+1,radius(i+1))])
      vertices.push(...p.toArray());
  }
  const star=new T.BufferGeometry();
  star.setAttribute("position",new T.Float32BufferAttribute(vertices,3));star.computeVertexNormals();
  inlay.add(new T.Mesh(star,leaf));
  for(const r of [6.5,7.1]){
    const path=new T.CatmullRomCurve3(Array.from({length:48},(_,j)=>point(j/3,r)),true);
    inlay.add(new T.Mesh(new T.TubeGeometry(path,72,.105,6,true),leaf));
  }
  model.group.add(inlay);
  camera.layers.enable(1);
  // Visual presets evaluate atmospheric depth in metres. Keep the
  // survey meshes in mm and scale once at their common parent.
  pivot.scale.setScalar(.001);
  pivot.add(model.group);
  scene.add(pivot,new T.HemisphereLight(0xd3e6ff,0x672833,.19));
  scene.environment=lights();
  scene.environmentIntensity=.58;
  for(const [x,y,z,c,p] of [[-2,4,3,0xffdfbd,2.5],[1,3,-3,0xffc598,3.1],[1,-1,2,0x97c5ff,1.2],[-3,-1,-3,0x98c9ff,2.6]] as const){
    const light=new T.DirectionalLight(c,p);
    light.position.set(x,y,z).multiplyScalar(.17);scene.add(light);
    if(x===-2){
      light.castShadow=true;
      light.shadow.mapSize.set(2048,2048);
      Object.assign(light.shadow.camera,{left:-.4,right:.4,top:.4,bottom:-.4,near:.001,far:1.7});
      light.shadow.camera.updateProjectionMatrix();
      light.shadow.bias=-.00006;light.shadow.normalBias=.00013;light.shadow.radius=3;
    }
  }
  let target:Cinematic|T.WebGLRenderer, canvas:HTMLCanvasElement;
  const container=document.querySelector<HTMLElement>(".stage")!;
  let view="body", yaw=0, roll=0, zoom=1, pan=0, rise=0, w=0,h=0, dirty=true;
  const clamp=T.MathUtils.clamp;
  let focusKey=23, station=50, detail="full", overlays=true;
  const reset=()=>{
    yaw=view==="body"?(detail==="bell"?-.91:detail==="head"?-.24:-.53):view==="keys"?-.32:0;
    roll=view==="body"?.63:view==="keys"?profile.holes[focusKey]!.azimuth-1.46:0;
    pan=rise=0; zoom=1;dirty=true;wake();
  };
  reset();
  const guides:Record<string,string>={
    body:"Drag to turn · right-drag to pan · scroll to zoom",
    keys:"Pad travel follows the solved key lifts",
    flow:"Area ∝ volume flow · amber out · cyan in",
    tip:"Reed travel ×6 · acoustic chamber in section",
    section:"Pressure · cyan −1.8 kPa to amber +1.8 kPa",
  };
  function select(next:string,index:number,tap:number,position:string,labels:boolean){
    const changed=view!==next || focusKey!==index || detail!==position;
    view=next; focusKey=index; station=tap;detail=position;overlays=labels;
    document.getElementById("guide")!.textContent=guides[view]??"";
    container.dataset.lens=view;
    if(changed)reset();
    dirty=true;wake();
  }
  viewport.onkeydown=e=>{
    const dx=Number(e.key==="ArrowRight")-Number(e.key==="ArrowLeft");
    const dy=Number(e.key==="ArrowDown")-Number(e.key==="ArrowUp");
    if(e.key==="Home")reset();
    else if(e.key==="+"||e.key==="=")zoom=Math.min(6,zoom*1.2);
    else if(e.key==="-")zoom=Math.max(.75,zoom/1.2);
    else if(dx||dy){
      if(e.shiftKey){pan+=dx*.04/zoom;rise+=dy*.04/zoom;}
      else{yaw=clamp(yaw+dx*.13,-1.45,1.45);roll+=dy*.18;}
    }else return;
    e.preventDefault();dirty=true;wake();
  };
  document.getElementById("reset")!.onclick=reset;
  for(const id of ["in","out"]) document.getElementById(id)!.onclick=()=>{
    zoom=clamp(zoom*(id==="in"?1.3:1/1.3),.75,6);dirty=true;wake();
  };
  viewport.oncontextmenu=e=>e.preventDefault();
  viewport.addEventListener("wheel",e=>{
    e.preventDefault();
    zoom=clamp(zoom*Math.exp(-clamp(e.deltaY,-140,140)*.002),.75,6);
    dirty=true;wake();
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
      dirty=true;wake();
    };
  };
  viewport.onlostpointercapture=()=>{ viewport.onpointermove=null; };
  new ResizeObserver(()=>{ dirty=true;wake(); }).observe(viewport);
  function fresh() {
    canvas=document.createElement("canvas");
    canvas.setAttribute("aria-label","Clarinet in three dimensions");
    viewport.replaceChildren(canvas);
    w=h=0;dirty=true;wake();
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
      canvas.addEventListener("webglcontextlost",e=>{e.preventDefault();label.textContent="Waiting for graphics…";});
      canvas.addEventListener("webglcontextrestored",()=>{
        label.textContent="WebGPU unavailable · WebGL 2";dirty=true;wake();
      });
      web.shadowMap.enabled=true; web.shadowMap.type=T.PCFShadowMap; target=web;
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
    (device as Cinematic & {toneMappingExposure:number}).toneMappingExposure=.74;
    target=device; await device.init();
    if(device.shadowMap){device.shadowMap.enabled=true;device.shadowMap.type=T.PCFShadowMap;}
    device.onDeviceLost=e=>{if(target===device)fallback(e);};
    label.textContent="Lighting the stage…";
  } catch(e) { fallback(e); }
  const map=document.getElementById("map") as HTMLCanvasElement, g=map.getContext("2d")!;
  const points=[...model.centers,new T.Vector3(model.bell,0,0)];
  const v=new T.Vector3();
  function mark(row:Float32Array){
    if(!overlays)return;
    model.group.updateWorldMatrix(true,false);
    camera.updateMatrixWorld();
    function tag(p:T.Vector3,text:string,below:boolean,colour="#ffdc9e"){
      v.copy(p).applyMatrix4(model.group.matrixWorld).project(camera);
      if(Math.abs(v.x)>.98 || Math.abs(v.y)>.97 || v.z>1)return;
      const x=(1+v.x)*w/2,y=(1-v.y)*h/2;
      g.font="11px Jet, monospace";
      const width=g.measureText(text).width+20;
      const X=clamp(x+(x<w/2?34:-34),width/2+10,w-width/2-10);
      const Y=below?h-71:Math.min(96,h*.24);
      g.strokeStyle=colour;g.fillStyle=colour;g.lineWidth=1;
      g.beginPath();g.arc(x,y,8,0,Math.PI*2);g.stroke();
      g.beginPath();g.arc(x,y,3,0,Math.PI*2);g.fill();
      g.beginPath();g.moveTo(x,y);g.lineTo(x,(y+Y)/2);g.lineTo(X,Y);g.stroke();
      g.fillStyle="#100f16ee";g.beginPath();g.roundRect(X-width/2,Y-14,width,28,6);g.fill();g.stroke();
      g.fillStyle=colour;g.textAlign="center";g.fillText(text,X,Y+4);
    }
    if(view==="keys"){
      const lift=profile.holes[focusKey]!.rise*row[KEYS+focusKey]!*1e3;
      tag(points[focusKey]!, (focusKey===23?"Register":"Hole "+(focusKey+1))+" · "+lift.toFixed(2)+" mm",true);
    }else if(view==="tip"){
      const y=-8.3+profile.blade[0]!.lay*1000-6000*Math.max(0,row[2]!);
      tag(new T.Vector3(model.tip,y,0),Math.round(row[2]!*1e6)+" µm gap",true,"#ffd68a");
      tag(new T.Vector3(model.tip+19,-4,0),Math.round(row[MOUTH]!-row[1]!)+" Pa drop",false,"#8cded6");
      // Reactions are distributed over the beam. A support at the heel
      // can carry load even when the tip is clear of the facing.
      for(let i=0;i<34;i++){
        const force=Math.abs(row[CONTACT+i]!);
        if(force<1e-5)continue;
        v.set(model.tip+i,-8.3+profile.blade[2*i]!.lay*1000,0)
          .applyMatrix4(model.group.matrixWorld).project(camera);
        const x=(1+v.x)*w/2,y=(1-v.y)*h/2;
        g.strokeStyle="#ffaf79";g.lineWidth=2;g.beginPath();
        g.moveTo(x,y);g.lineTo(x,y-20*Math.sqrt(force));g.stroke();
      }
    }else if(view==="section"){
      const x=1000*(profile.length*station/152-profile.barrel);
      tag(new T.Vector3(x,0,0),Math.round(row[START+station]!)+" Pa",true);
      const X=(i:number)=>1000*(profile.length*i/152-profile.barrel);
      g.beginPath();
      for(let i=0;i<=152;i++){
        v.set(X(i),0,0).applyMatrix4(model.group.matrixWorld).project(camera);
        const x=(1+v.x)*w/2,y=(1-v.y)*h/2;
        const displacement=row[START+i]!*h/12000;
        g.lineTo(x-Math.sin(pivot.rotation.z)*displacement,y-Math.cos(pivot.rotation.z)*displacement);
      }
      g.strokeStyle="#fff3d8";g.lineWidth=1.7;g.stroke();
    }else if(view==="body" && detail==="full"){
      const vent=profile.holes[23]!;
      tag(points[23]!,"Vent · "+(row[KEYS+23]!*vent.rise*1000).toFixed(2)+" mm",true,"#8ce6da");
      if(w>540)tag(points[24]!,"Bell · "+Math.round(row[11]!*1e6)+" mL/s",false);
    }else if(view==="body" && detail!=="full"){
      if(detail==="bell")tag(points[24]!,"Bell · "+Math.round(row[11]!*1e6)+" mL/s",false);
      else tag(new T.Vector3(model.tip+47,11,0),"Ligature",true);
    }
  }
  function flows(row:Float32Array) {
    g.clearRect(0,0,w,h);
    if(view!=="flow"){mark(row);return;}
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
    if(Math.abs(largest)<.5 || !overlays)return;
    const x=clamp(left,82,w-82),y=top>h/2?Math.max(96,top-83):Math.min(h-100,top+83);
    g.strokeStyle="#faf8ec";g.beginPath();g.moveTo(left,top);g.lineTo(x,y);g.stroke();
    g.fillStyle="#081119ee";g.fillRect(x-80,y-14,160,28);
    g.fillStyle=largest>=0?"#ffdb9d":"#88fffc";g.font="12px Jet";g.textAlign="center";
    g.fillText((outlet===24?"Bell":"Hole "+(outlet+1))+"  "+(largest>0?"+":"")+largest.toFixed(0)+" mL/s",x,y+4);
  }
  let retry=false,busy=false,last:Float32Array|undefined,rendered:Float32Array|undefined;
  let pixels=0;
  function motion(row:Float32Array){
    if(!rendered || view==="tip" || view==="section")return true;
    for(let j=0;j<24;j++)if(row[KEYS+j]!==rendered[KEYS+j])return true;
    if(view==="keys" || detail==="bell")return false;
    // Refresh for a change of a quarter physical pixel at the tip.
    return Math.abs(row[2]!-rendered[2]!)*1000*pixels>=.25;
  }
  const draw=async (row:Float32Array)=>{
    if(busy){retry=true;return;}
    if(!dirty && last===row)return;
    if(!dirty && !motion(row)){last=row;flows(row);return;}
    busy=true;
    const generation=revision;
    try {
      last=row; dirty=false;
      if(w!==viewport.clientWidth || h!==viewport.clientHeight) {
        w=viewport.clientWidth;h=viewport.clientHeight;
        if(!w||!h)return;
        const ratio=Math.min(clamp(devicePixelRatio,2,3),Math.sqrt(2850000/(w*h)));
        target.setDrawingBufferSize(w,h,ratio);
        map.width=Math.round(w*ratio);map.height=Math.round(h*ratio);
        g.setTransform(ratio,0,0,ratio,0,0);
      }
      const whole=view==="section" || (view==="body" && detail==="full") || view==="flow";
      const tilt=whole && w<610 ? -Math.atan2(h-160,w-66) : view==="tip"||view==="section"?0:whole?-Math.min(.39,(h-182)/w):-.22;
      const diagonal=w<610 && whole ? Math.hypot(w-66,h-160) : w;
      const span=(whole?(view==="section"?760:view==="body"?636:736)*w/diagonal:
        view==="body"?(detail==="bell"?Math.max(167,115*w/h):Math.max(154,66*w/h)):view==="keys"?Math.max(94,56*w/h):Math.max(72,52*w/h))/zoom;
      const focus=whole?(model.tip+model.bell)*.5:view==="body"?(detail==="bell"?model.bell-42:model.tip+63):view==="keys"?points[focusKey]!.x:model.tip+29;
      const distance=span*1.9;
      const shift=whole?-Math.sin(yaw)*((model.bell-model.tip)*.5)**2/(710*1.9):0;
      model.group.position.x=-focus-shift;
      pivot.position.set(-pan*span*zoom*.001,-rise*span*zoom*.001,0);
      pivot.rotation.set(roll,yaw,tilt,"ZYX");
      camera.aspect=w/h;
      camera.position.z=distance*.001;
      camera.zoom=2*distance*Math.tan(29*Math.PI/360)*camera.aspect/span;
      camera.updateProjectionMatrix();
      inlay.visible=view!=="section";
      pixels=map.width/span;
      model.apply(row,view,pixels);
      rendered=row;
      flows(row);
      if("renderAsync" in target){await target.renderAsync(scene,camera);if(!label.dataset.fallback)label.textContent="FrankenThreeD · WebGPU";}
      else target.render(scene,camera);
      if(revision===generation){
        canvas.style.visibility="";
        container.classList.add("lit");
      }
    } catch(e) {
      if("renderAsync" in target) fallback(e); else throw e;
    } finally { busy=false;if(retry){retry=false;wake();} }
  };
  return {select,draw,material};
}
