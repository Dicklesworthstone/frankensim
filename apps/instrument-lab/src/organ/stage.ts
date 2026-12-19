import * as T from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { Take } from "./take";

export const colours = ["#c2acff", "#73dfca", "#ffc677"];
type Renderer = Pick<T.WebGLRenderer, "setDrawingBufferSize" | "render" | "dispose">;
type GPU = Renderer & {
  init(): Promise<void>;
  renderAsync(scene:T.Scene, camera:T.Camera):Promise<void>;
  onDeviceLost:(info:{message:string})=>void;
};
type Factory = { createWebGPURendererClass(t: typeof import("three/webgpu"),
  opts: Record<string, unknown>): new (p:T.WebGLRendererParameters)=>GPU };
const [load] = Object.values(import.meta.glob<Factory>("../../../../../franken_threed/tools/ingest/three_renderer.mjs"));

// A small HDR reflection environment. Tall pale windows, brass bounce from
// the gallery rail and a dark ceiling give polished tin its longitudinal lines.
function gallery() {
  const data = new Float32Array(512*256*4);
  for(let j=0;j<256;j++) for(let i=0;i<512;i++) {
    const y=j/256, x=i/512;
    const light = (c:number,w:number)=>Math.exp(-(((x-c)/w)**2));
    const key= (light(.065,.023)+light(.31,.035)+light(.8,.016))*5
      + (light(.385,.006)+light(.71,.005)+light(.57,.007))*9;
    const warm = 2.7*light(.18,.066)+1.7*light(.91,.04)+.32*(1-y);
    const sky=.06+key*Math.exp(-(((y-.5)/.29)**4));
    data.set([sky*.84+warm,sky*.95+warm*.52,sky*1.1+warm*.22,1],(j*512+i)*4);
  }
  const tex = new T.DataTexture(data,512,256,T.RGBAFormat,T.FloatType);
  tex.mapping=T.EquirectangularReflectionMapping;
  tex.needsUpdate=true;
  return tex;
}

function facade(scene:T.Scene, take:Take) {
  const metal=(color:number,metalness=.15,roughness=.42)=>
    new T.MeshStandardMaterial({color,metalness,roughness});
  const walnut=metal(0x382119), shadow=metal(0x08070a), oak=metal(0x744427),
    gilt=metal(0xe8aa4f,.78,.27), brass=metal(0xb37937,.68,.36),
    inset=metal(0x041516), linen=metal(0xffe0a5,.52,.23);
  // Longitudinal grain in quarter-sawn panels and the brushed tin finish.
  function finish(tin:boolean) {
    const pixels=new Uint8Array(512*256*4);
    for(let j=0;j<256;j++)for(let i=0;i<512;i++){
      const u=i/512, v=j/256;
      const knot=Math.hypot((u-.28)*6,v-.43);
      const ring=92*u+2*Math.sin(knot*7)+.9*Math.cos(136*u+v*7);
      const fleck=Math.sin(637*u+Math.sin(v*27))*Math.cos(813*u-v*13);
      const f=tin ? .7+.21*Math.cos(u*37)+.06*fleck :
        .59+.13*Math.sin(6*ring)+.13*Math.cos(1.4*ring)+.09*fleck;
      const k=255*f;
      pixels.set([k,k,k,255],4*(j*512+i));
    }
    const tex=new T.DataTexture(pixels,512,256);
    tex.minFilter=T.LinearMipmapLinearFilter;tex.magFilter=T.LinearFilter;
    tex.generateMipmaps=true;tex.needsUpdate=true;
    return tex;
  }
  const tin=finish(true);
  oak.map=walnut.map=finish(false);
  const fixed=new Map<T.Material, T.BufferGeometry[]>();
  function place(g:T.BufferGeometry,m:T.Material,x:number,y:number,z:number) {
    const batch=fixed.get(m)??[];
    batch.push(g.translate(x,y,z)); fixed.set(m,batch);
  }
  function box(x:number,y:number,z:number,w:number,h:number,d:number,m:T.Material) {
    place(new T.BoxGeometry(w,h,d),m,x,y,z);
  }
  function rail(x:number,y:number,z:number,w:number) {
    box(x,y,z,w,.115,.21,walnut);
    for(const side of [-1,1]) {
      box(x,y+side*.055,z+.01,w+.04,.033,.23,oak);
      box(x,y+side*.073,z+.018,w+.07,.012,.24,gilt);
      box(x,y+side*.024,z+.1,w,.006,.02,brass);
    }
  }
  function column(x:number,h:number) {
    box(x,h/2,-.025,.134,h,.24,walnut);
    for(let i=-2;i<=2;i++)
      place(new T.CylinderGeometry(.01,.01,h-.2,10),i%2?oak:brass,x+i*.023,h/2,.096);
    for(const y of [.52,h-.14]) {
      for(let i=0;i<4;i++) box(x,y+i*.025,.01,.184-i*.014,.025,.28-i*.015,i%2?oak:gilt);
    }
    place(new T.SphereGeometry(.066,24,14).scale(1,1.7,1),gilt,x,h+.17,0);
  }
  // Architectural ornament only. Keep each rank's pitched pipes full size.
  // Recess the gallery behind the instrument. The warm vertical strips
  // here match the narrow windows in the tin reflection environment.
  const galleryWall=metal(0x081619,0,.93);
  const amber=metal(0xb3692c,.1,.8);
  amber.emissive.set(0xe47625);
  amber.emissiveIntensity=.46;
  box(0,2,-2.4,28,12,.2,galleryWall);
  box(0,-.125,0,22,.1,12,walnut);
  for(const side of [-1,1]) {
    for(let i=0;i<5;i++) {
      const x=side*(4.7+i*1.28);
      box(x,2,-1.9,.21,9,.61,shadow);
      box(x,2,-1.56,.13,9,.14,walnut);
      for(const dx of [.28,.53,.78]) {
        const h=dx===.53?4.65:4.13;
        const cx=x+side*dx;
        box(cx,2.8,-2.19,.215,h,.19,shadow);
        box(cx,2.8,-2.07,.104,h-.16,.03,amber);
        for(let j=-5;j<=5;j++)box(cx,2.8+.345*j,-2.03,.17,.026,.052,brass);
      }
    }
  }
  for(const [centre,w,h] of [[-2.5,1.76,2.46],[0,3.10,3.99],[2.22,1.34,2.32]] as const) {
    box(centre,h/2,-.24,w,h,.23,walnut);
    box(centre,h/2,-.12,w-.08,h,.04,shadow);
    for(let j=1;j<w/.13;j++)
      box(centre-w/2+j*.13,h/2,-.094,.012,h,.014,walnut);
    for (const s of [-1,1]) column(centre+s*w/2,h);
    rail(centre,h,0,w+.17);
    for(let i=0;i<3;i++) {
      const g=new T.TorusGeometry(w/2-.035-i*.027,i===0?.019:.008,10,96,Math.PI);
      place(g.scale(1,.29,1),i===1?oak:gilt,centre,h-.09,-.078);
    }
  }
  // A pierced wheel in the space left by the two mirrored bass wings.
  const cy=2.96;
  place(new T.CylinderGeometry(.74,.74,.04,96).rotateX(Math.PI/2),inset,0,cy,-.058);
  for (const r of [.12,.167,.615,.66,.725])
    place(new T.TorusGeometry(r,.012,10,96),gilt,0,cy,-.022);
  for(let i=0;i<36;i++) {
    const a=i*Math.PI/18;
    place(new T.SphereGeometry(1,12,10).scale(.017,.217,.012).rotateZ(-a),
      i%2?gilt:brass,.39*Math.sin(a),cy+.39*Math.cos(a),-.012);
    place(new T.SphereGeometry(.018,10,8),linen,.691*Math.sin(a),cy+.691*Math.cos(a),-.016);
  }
  place(new T.SphereGeometry(.106,24,16),gilt,0,cy,0);
  box(-.26,.26,0,6.35,.58,.58,walnut);
  for(let i=-5;i<=5;i++){
    box(i*.55-.26,.27,.291,.51,.385,.03,oak);
    box(i*.55-.26,.27,.31,.47,.341,.01,walnut);
    place(new T.BoxGeometry(.135,.135,.014).rotateZ(Math.PI/4),brass,i*.55-.26,.27,.32);
  }
  rail(-.26,.58,.18,6.38);
  rail(-.26,.04,.19,6.38);

  const bodies = take.keys.map(key=>{
    const [l,r,w,,cut,, ,wall]=take.bank[key]![0];
    const [x,z,y]=take.positions[key]!;
    const foot=y-cut/2-.61;
    const body=metal(0xb3bfca,.96,.16);
    body.map=tin;
    const group=new T.Group();
    const geom = new T.CylinderGeometry(r,r,l-cut/2,48,1,true);
    group.add(new T.Mesh(geom.translate(0,(l+cut/2)/2,0),body));
    // The mouth is an actual gap in the cylinder. Width is the chord.
    const arc=Math.asin(w/(2*r));
    group.add(new T.Mesh(new T.CylinderGeometry(r,r,cut,48,1,true,arc,2*Math.PI-2*arc),body));
    group.add(new T.Mesh(new T.CylinderGeometry(r,.28*r,foot,40,1,true).translate(0,-cut/2-foot/2,0),body));
    group.position.set(x,y,z);
    scene.add(group);
    // Each foot enters a brass socket in the chest.
    place(new T.CylinderGeometry(.48*r,.66*r,.04,24),brass,x,.666,z);
    place(new T.RingGeometry(r-wall,r,48).rotateX(-Math.PI/2),linen,x,y+l,z);
    place(new T.CylinderGeometry(r-wall,r-wall,l,36),shadow,x,y+l/2-.002,z);
    for (const level of [y-cut/2,y+cut/2+1.6*r,y+l-.10*r]) {
      place(new T.CylinderGeometry(r*1.026,r*1.026,.105*r,40,1,true),brass,x,level,z);
    }
    // Raised plate and sloping upper lip, shown as casework.
    const plate = new T.Shape();
    plate.moveTo(-w/2,0);plate.lineTo(w/2,0);plate.lineTo(w/2,.8*r);
    plate.lineTo(0,1.48*r);plate.lineTo(-w/2,.8*r);plate.closePath();
    place(new T.ExtrudeGeometry(plate,{depth:.06*r,bevelEnabled:false}),brass,x,y+cut/2,z+r);
    box(x,y+cut/2,z+1.04*r,w,.08*r,.1*r,linen);
    return {body,x,y,l,r,group};
  });
  for(const [material,parts] of fixed) {
    const batch=mergeGeometries(parts.map(g=>g.index?g.toNonIndexed():g));
    scene.add(new T.Mesh(batch,material));
  }
  return bodies;
}

export async function stage(canvas:HTMLCanvasElement, take:Take, label:HTMLElement, onPick:(i:number)=>void) {
  const scene = new T.Scene();
  scene.background=new T.Color(0x101415);
  scene.environment=gallery();
  scene.environmentIntensity=.37;
  const camera=new T.PerspectiveCamera(36,1,.015,60);
  scene.add(new T.HemisphereLight(0xfff4db,0x997055,.37));
  for(const [x,y,z,p,c] of [[-4,7,4,2.1,0xffe0b6],[5,3,3,1.1,0xc0dcff],[0,6,-2,1.8,0xffae57]] as const) {
    const light=new T.DirectionalLight(c,p);
    light.position.set(x,y,z);scene.add(light);
  }
  const pipes=facade(scene,take);
  const ray=new T.Raycaster();
  const groups=pipes.map(pipe=>pipe.group);
  const mount=canvas.parentElement!;
  let down: {x:number;y:number;id:number}|undefined;
  mount.addEventListener("pointerdown",e=>{
    down=e.isPrimary && e.target===canvas && e.button===0?
      {x:e.clientX,y:e.clientY,id:e.pointerId}:undefined;
  });
  mount.addEventListener("pointerup",e=>{
    if(!down || down.id!==e.pointerId || Math.hypot(e.clientX-down.x,e.clientY-down.y)>5)return;
    down=undefined;
    const rect=canvas.getBoundingClientRect();
    ray.setFromCamera(new T.Vector2((e.clientX-rect.left)/rect.width*2-1,
      1-2*(e.clientY-rect.top)/rect.height),camera);
    const hit=ray.intersectObjects(groups,true)[0];
    if(hit)onPick(groups.findIndex(g=>g===hit.object.parent));
  });
  const overlay=document.createElement("canvas");
  overlay.style.cssText="position:absolute;inset:0;width:100%;height:100%;pointer-events:none";
  canvas.after(overlay);
  const pen=overlay.getContext("2d")!;
  const point=new T.Vector3();
  // Transparent cutaway in signed mode. Project the actual axial
  // sample sites through the current camera, including roll and zoom.
  function pressures(read:(i:number,col:number)=>number) {
    const w=overlay.width,h=overlay.height;
    pen.clearRect(0,0,w,h);
    camera.updateMatrixWorld();
    pipes.forEach(({x,y,l,r,group},i)=>{
      if(read(i,7)===0)return;
      const z=group.position.z;
      const radius=r*h/(2*Math.tan(camera.fov*Math.PI/360)*camera.position.distanceTo(group.position));
      for(let j=0;j<=16;j++){
        point.set(x,y+j*l/16,z).project(camera);
        if(Math.abs(point.z)>1)continue;
        const p=read(i,8+j);
        pen.fillStyle=p<0?"#379aff":"#ff5138";
        pen.globalAlpha=Math.min(1,Math.abs(p)/250);
        pen.beginPath();
        pen.arc((point.x+1)*w/2,(1-point.y)*h/2,Math.max(1.5,radius*.76),0,2*Math.PI);
        pen.fill();
      }
    });
  }
  const controlsFor=()=>{
    const control=new OrbitControls(camera,canvas);
    control.addEventListener("change",()=>{dirty=true;});
    return control;
  };
  let orbit=controlsFor();
  let renderer:Renderer;
  let busy=false, dirty=true, view=0;
  function resize() {
    const w=canvas.clientWidth,h=canvas.clientHeight;
    camera.aspect=w/h; camera.updateProjectionMatrix();
    const ratio=Math.min(2,Math.max(window.devicePixelRatio,1.5));
    renderer.setDrawingBufferSize(w,h,ratio);
    overlay.width=Math.round(w*ratio);overlay.height=Math.round(h*ratio);
    dirty=true;
  }
  function home(next=0) {
    view=next;
    const x=[-.25,2.12,-2.48,0,2.12,-2.48][view]!;
    const y=[2.18,1.34,1.42,2.12,.855,.87][view]!;
    const span = [4.86,1.69,1.97,3.43,.67,.72][view]!;
    const width=[7.22,1.41,1.98,3.41,1.03,1.24][view]!;
    const dist=Math.max(span,width/camera.aspect)*1.56;
    const z=view>3?.16:0;
    orbit.target.set(x,y,z);camera.position.set(x+dist*.115,y+dist*.086,z+dist);
    orbit.minDistance=.18;orbit.maxDistance=24;orbit.maxPolarAngle=2;
    orbit.minAzimuthAngle=-1.25;orbit.maxAzimuthAngle=1.25;
    orbit.update();dirty=true;
  }
  function fallback(reason:unknown) {
    console.warn("Organ WebGPU unavailable",reason);
    orbit.dispose();
    const next=canvas.cloneNode(false) as HTMLCanvasElement;
    canvas.replaceWith(next);canvas=next;
    orbit=controlsFor();
    const gl=new T.WebGLRenderer({canvas,antialias:true});
    gl.toneMapping=T.AgXToneMapping;
    renderer=gl;
    label.textContent="WebGL 2 fallback";
    resize();home(view);
  }
  const gpu=(navigator as Navigator & {gpu?:{requestAdapter():Promise<unknown>}}).gpu;
  try {
    const adapter=await gpu?.requestAdapter();
    if (!load || !adapter) throw Error("No WebGPU adapter");
    const factory=await load();
    const Render=factory.createWebGPURendererClass(await import("three/webgpu"),{
      firstAdapter:{gpu,adapter},visualPreset:"cinematic",visualStaging:"none",
      autoIbl:"none",agxLook:"punchy",maxDraws:512,idleRefine:true,idleMaxSamples:12,
    });
    const r = new Render({canvas,antialias:true});
    await r.init();renderer=r;resize();home();
    await r.renderAsync(scene,camera);
    label.textContent="FrankenThreeD · WebGPU";
    r.onDeviceLost=info=>{if(renderer===r)fallback(info.message);};
  } catch(e) { fallback(e); }
  const monitor = new ResizeObserver(()=>{resize();home(view);});
  monitor.observe(canvas.parentElement!);
  let last=-1;
  function draw(t:number, reading:(i:number,col:number)=>number, field:boolean, pinned:number) {
    const frame=Math.floor(t*100+1e-9);
    if(busy || (!dirty && !orbit.update() && frame===last))return;
    last=frame;dirty=false;
    pipes.forEach(({body},i)=>{
      const amp=reading(i,7);
      body.emissive.set(colours[Math.floor(+take.keys[i]!/128)%3]!);
      body.emissiveIntensity=Math.min(3,amp/40);
      if(field) {
        body.emissiveIntensity=0;
      }
    });
    if(field)pressures(reading);
    else pen.clearRect(0,0,overlay.width,overlay.height);
    if(pinned>=0){
      const {x,y,l,group}=pipes[pinned]!;
      camera.updateMatrixWorld();
      point.set(x,y+l,group.position.z).project(camera);
      if(Math.abs(point.z)<=1){
        const u=(point.x+1)*overlay.width/2, v=(1-point.y)*overlay.height/2;
        pen.globalAlpha=1;pen.fillStyle="#fff3bf";pen.strokeStyle="#322308";pen.lineWidth=1.5;
        pen.beginPath();pen.moveTo(u,v-4);pen.lineTo(u-10,v-21);pen.lineTo(u+10,v-21);
        pen.closePath();pen.fill();pen.stroke();
      }
    }
    if ("renderAsync" in renderer) {
      busy=true;
      (renderer as GPU).renderAsync(scene,camera).catch(fallback).finally(()=>{busy=false;});
    } else renderer.render(scene,camera);
  }
  return {draw,home,refresh(){dirty=true;}};
}
